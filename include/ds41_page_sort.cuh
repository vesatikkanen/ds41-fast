#pragma once

// ============================================================================
// include/ds41_page_sort.cuh: the kernel and the call for ds41_page_sort.hpp
// ============================================================================

#include "ds41_page_sort.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <new>

namespace ds41::page_sort {

inline constexpr uint32_t kRowBytes = 2048; // one warp: 32 threads, 4 loads of 16 bytes

struct ReadShape {
    uint32_t warps       = 4;      // per block, one block per SM: enough for the full bandwidth, more only blur the borders
    uint32_t rows        = 1024;   // rows of a page that a test reads, a power of two up to 1,024
    uint32_t mul         = 511u;   // odd: order of the rows in a page. 511 shows the kinds twice as clearly as 1 does
    uint32_t shift       = 0u;     // the second page of a pair is this many rows ahead
};

// Reads `tests` lists of `per_test` pages back to back. pages: address / 2 MiB. Row r of all tests goes to the warp that
// takes number r.
// sum[t]: the clocks of all warps when they first took a row of test t or later.
__global__ void read_tests_kernel(const uint32_t* __restrict__ pages, uint32_t tests, uint32_t log_pages,
                                  uint32_t log_rows, uint32_t mul, uint32_t shift, uint32_t* next, unsigned long long* sum, uint32_t* sink) {
    const uint32_t lane = threadIdx.x & 31u, total = tests << (log_pages + log_rows);
    const bool     lead = lane == 0u;
    const long long c0 = clock64();
    uint32_t border = 0u, x = 0u;
    auto take = [&]() {
        uint32_t i = lead ? atomicAdd(next, 1u) : 0u;
        i = __shfl_sync(0xFFFFFFFFu, i, 0);
        if (lead) {
            const uint32_t t = i < total ? i >> (log_pages + log_rows) : tests;
            if (t > border) {
                const unsigned long long now = static_cast<unsigned long long>(clock64() - c0);
                while (border < t) atomicAdd(&sum[++border], now);
            }
        }
        return i;
    };
    uint32_t i = take();
    while (i < total) {
        const uint32_t in = i & ((1u << (log_pages + log_rows)) - 1u), k = in & ((1u << log_pages) - 1u);
        const uint32_t page = pages[((i >> (log_pages + log_rows)) << log_pages) + k];
        const uint32_t row  = ((in >> log_pages) * mul + k * shift) & 1023u;
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<size_t>(page) * kPageBytes + static_cast<size_t>(row) * kRowBytes) + lane;
        uint4 v[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) v[u] = __ldg(p + 32 * u);
        i = take(); // the next number is on its way while the rows are
        #pragma unroll
        for (int u = 0; u < 4; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (x == 0x9E3779B9u) atomicExch(&sink[lane], x); // never mind the value: the loads must not be optimized away
}

class GpuReader {
public:
    static constexpr int kWarmUp = 8; // tests in front of every launch that are not used
    ReadShape shape;

    // Page number i is base + i * 2 MiB. Numbers from n_pages on are for known pages that lie somewhere else.
    GpuReader(const void* base, size_t n_pages) : base_(reinterpret_cast<size_t>(base) / kPageBytes), n_(n_pages) {
        cudaDeviceProp prop{};
        int dev = 0;
        if (reinterpret_cast<size_t>(base) % kPageBytes != 0) err_ = cudaErrorInvalidValue;
        if (note(cudaGetDevice(&dev)) && note(cudaGetDeviceProperties(&prop, dev)) &&
            note(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)) && note(cudaEventCreate(&from_)) && note(cudaEventCreate(&to_))) blocks_ = prop.multiProcessorCount;
    }
    ~GpuReader() { close(); }
    // Gives everything back. An error of it counts like one of a kernel, so call it before error(). If broken() then, the GPU may
    // still use what this object has, host memory too: it must stay until the process ends.
    void close() noexcept {
        blocks_ = 0;
        if (broken_ || (stream_ && !wait())) return;
        if (pages_) gone(cudaFree(pages_));
        if (sum_) gone(cudaFree(sum_));
        if (from_) gone(cudaEventDestroy(from_));
        if (to_) gone(cudaEventDestroy(to_));
        if (stream_) gone(cudaStreamDestroy(stream_));
        pages_ = nullptr; sum_ = nullptr; from_ = nullptr; to_ = nullptr; stream_ = nullptr; room_ = 0;
    }
    GpuReader(const GpuReader&) = delete;
    GpuReader& operator=(const GpuReader&) = delete;

    cudaError_t error() const noexcept { return err_; }
    bool broken() const noexcept { return broken_; }

    // The number of a known page.
    uint32_t number(const uint8_t* page) {
        const size_t p = reinterpret_cast<size_t>(page);
        if (p % kPageBytes != 0) err_ = cudaErrorInvalidValue;
        if (p / kPageBytes >= base_ && p / kPageBytes < base_ + n_) return static_cast<uint32_t>(p / kPageBytes - base_);
        known_.push_back(static_cast<uint32_t>(p / kPageBytes));
        return static_cast<uint32_t>(n_ + known_.size() - 1);
    }

    bool operator()(const uint32_t* pages, int tests, int per_test, float* us) {
        for (int from = 0; from < tests; from += kPassTests)
            if (!launch(pages + static_cast<size_t>(from) * static_cast<size_t>(per_test), std::min(kPassTests, tests - from), per_test, us + from)) return false;
        return true;
    }

private:
    static uint32_t log2_of(uint32_t v) noexcept { uint32_t l = 0; while ((2u << l) <= v) ++l; return l; }
    // Keeps the first error and takes it off the thread: the caller goes on without kinds, a later check must not find it.
    bool note(cudaError_t e) noexcept {
        if (e == cudaSuccess) return true;
        if (err_ == cudaSuccess) err_ = e;
        (void)cudaGetLastError();
        return false;
    }
    bool gone(cudaError_t e) noexcept { const bool ok = note(e); broken_ = broken_ || !ok; return ok; }
    bool wait() noexcept { return gone(cudaStreamSynchronize(stream_)); }

    bool launch(const uint32_t* pages, int tests, int per_test, float* us) {
        if (err_ != cudaSuccess || blocks_ <= 0) return false;
        const int warm = per_test == 2 ? kWarmUp : 1, all = tests + warm;
        host_.resize(static_cast<size_t>(all) * static_cast<size_t>(per_test));
        for (int t = 0; t < all; ++t) { // the warm-up reads the tests that come after the first `warm` ones, the last of them first
            const int from = t < warm ? (2 * warm - 1 - t) % tests : t - warm;
            for (int k = 0; k < per_test; ++k) {
                const uint32_t p = pages[static_cast<size_t>(from) * static_cast<size_t>(per_test) + static_cast<size_t>(k)];
                host_[static_cast<size_t>(t) * static_cast<size_t>(per_test) + static_cast<size_t>(k)] = p < n_ ? static_cast<uint32_t>(base_ + p) : known_[p - n_];
            }
        }
        const size_t sums = static_cast<size_t>(kPassTests + kWarmUp + 1), need = host_.size();
        clocks_.resize(sums); // before the launch: it can throw
        if (need > room_) {
            if (pages_ && !gone(cudaFree(pages_))) return false;
            pages_ = nullptr; room_ = 0;
            if (!note(cudaMalloc(&pages_, need * sizeof(uint32_t)))) return false;
            room_ = need;
        }
        // sum_: the clocks, then the counter and the sink.
        if (!sum_ && !note(cudaMalloc(&sum_, (sums + 32) * sizeof(unsigned long long)))) return false;
        uint32_t* const next = reinterpret_cast<uint32_t*>(sum_ + sums);
        uint32_t* const sink = reinterpret_cast<uint32_t*>(sum_ + sums + 8);
        if (!note(cudaMemsetAsync(sum_, 0, (sums + 32) * sizeof(unsigned long long), stream_)) ||
            !note(cudaMemcpyAsync(pages_, host_.data(), need * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_)) ||
            !note(cudaEventRecord(from_, stream_))) return false;
        read_tests_kernel<<<blocks_, 32 * shape.warps, 0, stream_>>>(pages_, static_cast<uint32_t>(all), log2_of(static_cast<uint32_t>(per_test)),
                                                                    log2_of(per_test == 2 ? shape.rows : 1024u), shape.mul, shape.shift, next, sum_, sink);
        float whole_ms = 0.0f;
        if (!note(cudaGetLastError()) || !note(cudaEventRecord(to_, stream_)) ||
            !note(cudaMemcpyAsync(clocks_.data(), sum_, clocks_.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_)) ||
            !wait() || !note(cudaEventElapsedTime(&whole_ms, from_, to_))) return false;
        // The events give the time of the whole launch, the warps only the share of every test in it. So a warp that was held up
        // and missed borders cannot make the whole look faster than it was.
        const double cycles = static_cast<double>(clocks_[static_cast<size_t>(all)]);
        const double us_per_cycle = cycles > 0.0 ? 1e3 * static_cast<double>(whole_ms) / cycles : 0.0;
        for (int t = 0; t < tests; ++t) {
            const size_t k = static_cast<size_t>(t + warm);
            us[t] = static_cast<float>(static_cast<double>(clocks_[k + 1] - clocks_[k]) * us_per_cycle);
        }
        return us_per_cycle > 0.0;
    }

    size_t              base_, n_;
    std::vector<uint32_t> known_;
    cudaStream_t        stream_ = nullptr;
    cudaEvent_t         from_ = nullptr, to_ = nullptr; // around the kernel
    bool                broken_ = false;
    cudaError_t         err_    = cudaSuccess;
    int                 blocks_ = 0;
    uint32_t*           pages_  = nullptr;
    unsigned long long* sum_    = nullptr;
    size_t              room_   = 0;
    std::vector<uint32_t>           host_;
    std::vector<unsigned long long> clocks_;
};

// Kind of each of the n_pages pages of 2 MiB at `base`: 1, 2 or kUnknown. The pages are mapped, in any order, and are only read.
//   true                       sorted. With `known` the kinds have the numbers of those pages, else any
//   true, report->one_kind     practically all pages are of one kind: all are 1, nothing has to be done
//   false                      cannot tell (disturbed, no two kinds, out of time) or an error: all are kUnknown
// report->broken: the GPU did not answer any more and may still read the pages. Leave them mapped and end the process.
// `go_on` is asked between the launches, false ends the sorting as if the time was over.
// Takes the whole memory bandwidth for 0.5 s (16 GiB) to 3 s (100 GiB): nothing else should read meanwhile. Below 1 MiB of GPU
// memory and 20 MiB of host memory of its own, freed at the end. Prints one line.
inline bool sort_pages(const void* base, size_t n_pages, double limit_ms, uint8_t* kinds, Report* report = nullptr, const Known* known = nullptr,
                       ReadShape shape = {}, bool (*go_on)(const void*) = nullptr, const void* go_on_arg = nullptr) {
    const auto start = std::chrono::steady_clock::now();
    bool stopped = false;
    const auto passed = [start]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
    auto elapsed = [&]() { stopped = stopped || (go_on && !go_on(go_on_arg)); return stopped ? 1e12 : passed(); };
    Report r;
    bool ok = false;
    cudaError_t error = cudaPeekAtLastError(); // an error from before is not ours: it stays, and nothing is read
    std::unique_ptr<GpuReader> gpu;
    if (error != cudaSuccess) r.why = "an earlier CUDA error";
    else try {
        gpu = std::make_unique<GpuReader>(base, n_pages);
        GpuReader& reader = *gpu;
        reader.shape = shape;
        std::vector<uint32_t> numbers[2];
        if (known) for (int k = 0; k < 2; ++k) for (const uint8_t* p : known->page[k]) numbers[k].push_back(reader.number(p));
        PageSorter<GpuReader, decltype(elapsed)> sorter(reader, elapsed, n_pages, limit_ms, known ? numbers : nullptr,
                                                       static_cast<uint64_t>(start.time_since_epoch().count()));
        ok = sorter.run(kinds, r);
        if (stopped) { ok = false; r.why = "stopped from outside"; }
    } catch (const std::bad_alloc&) { ok = false; r.why = "no host memory"; }
    if (gpu) {
        gpu->close();
        error = gpu->error(); // a GPU fault stays on the device, the next CUDA call of the caller reports it too
        if (error != cudaSuccess) { ok = false; r.why = "a CUDA error"; }
        r.broken = gpu->broken();
        if (r.broken) (void)gpu.release();
    }
    if (!ok) {
        std::fill(kinds, kinds + n_pages, kUnknown);
        r.pages[0] = static_cast<int>(n_pages); r.pages[1] = r.pages[2] = 0;
        r.one_kind = false;
    }
    r.call_failed = error != cudaSuccess;
    r.ms = passed();
    char line[512];
    print_line(line, sizeof line, r, ok);
    std::fprintf(stderr, "[ds41_pages] %s%s%s%s\n", line, r.pauses ? " | looked again after a pause" : "", error != cudaSuccess ? " | " : "", error != cudaSuccess ? cudaGetErrorString(error) : "");
    if (report) *report = r;
    return ok;
}

} // namespace ds41::page_sort
