#pragma once

// ============================================================================
// include/ds41_sort_memory.cuh: memory of one kind from a plain cudaMalloc
//
// The 2 MiB pages of a GB10 are of two kinds, and memory of one kind is read about 9 % faster than a mix (see
// ds41_page_sort.hpp). The driver hands out first what was given back last, roughly in that order. So take the free memory page
// by page, find the kind of each, and for every large allocation give back just as many pages of one kind and call cudaMalloc
// at once: malloc_on_pages(), for an engine that holds sorted pages itself. SortedMemory does all of it. sort_free_memory()
// gives everything back kind after kind, for who allocates later: that comes in long stretches of one kind too, but other
// users of memory in between fray them.
//
// Held pages cost 58 KiB of tables each (3 %), what comes from cudaMalloc does not. Nothing is written, no root rights, no
// files. If the process ends in the middle, the driver takes everything back. Linux gives file cache away for it, as it does
// for every large allocation.
// ============================================================================

#include "ds41_page_sort.cuh"
#include "ds41_sort_take_policy.hpp"

#include <cuda.h>

#include <algorithm>
#include <memory>
#include <random>

namespace ds41::sort_memory {

enum class Order { kOneThenTwo, kTwoThenOne, kTurns }; // kTurns: page by page in turn, only to compare with

enum class State {
    kSorted,    // done
    kNotNeeded, // practically all memory is of one kind already
    kNotDone,   // `why` says the reason. All memory is back with the driver
    kBroken,    // the GPU or the driver does not answer as it should, and memory may still be in use: end the process
};

struct Result {
    State       state = State::kNotDone;
    const char* why = "";
    bool        call_failed = false; // kNotDone because a call failed. Else the memory was too small or in use, or the kinds could not be told
    size_t      pages = 0;
    size_t      available = 0; // bytes that were free while the pages were taken
    double      take_ms = 0.0, give_ms = 0.0;
    page_sort::Report sort;
};

// MemAvailable, 0 if it cannot be read.
inline size_t available_bytes() {
    long kib = 0;
    char line[128];
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %ld", &kib) == 1) break;
        std::fclose(f);
    }
    return static_cast<size_t>(kib) << 10;
}

inline constexpr size_t kSpareBytes = size_t{1} << 30; // not taken either: the sorting itself, what others need meanwhile
inline constexpr size_t kTableBytes = 60000;             // what the driver needs for every page of its own, measured with 595 on DGX OS 7
inline constexpr size_t kLookEvery  = 64;                // pages between two looks at the free memory
inline constexpr double kTakeMs     = 15000.0;           // longest time to take the pages. 90 GiB need 2,000, but 11 of 120 starts on one and two nodes were stopped after 8,100 to
                                                         // 10,200 (the limit was 8,000) with nearly all pages taken, and gave them back unsorted

// Pages of 2 MiB, mapped one after the other in one address range. What could not be given back stays noted.
class Pages {
public:
    Pages() = default;
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;

    // Up to `most` pages, fewer if less than `floor` bytes of memory would stay available. Returns why not, or an empty text.
    const char* take(size_t most, size_t floor, double limit_ms) {
        const auto no = [this]() { failed_ = true; return "the driver did not give the pages"; };
        const auto start = std::chrono::steady_clock::now();
        const auto late = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() > limit_ms; };
        CUdevice dev = 0;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        size_t least = 0;
        if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return no();
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&least, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || least != page_sort::kPageBytes) return no();
        handles_.reserve(most);
        if (cuMemAddressReserve(&base_, most * page_sort::kPageBytes, page_sort::kPageBytes, 0, 0) != CUDA_SUCCESS) return no();
        reserved_ = most * page_sort::kPageBytes;
        TakeCliffWatch cliff;
        while (handles_.size() < most) {
            if (handles_.size() % kLookEvery == 0) { // with access given first: page and access tables cost 3 % on top
                if (!open_to_gpu(dev)) return no();
                cliff.reset_window();
                if (available_bytes() < floor + std::min(kLookEvery, most - handles_.size()) * (page_sort::kPageBytes + kTableBytes)) break;
                if (late()) { std::fprintf(stderr, "[ds41_pages] %zu of %zu pages, time limit\n", handles_.size(), most); break; } // the last pages of memory in small pieces take longest
            }
            const auto t_create = std::chrono::steady_clock::now();
            CUmemGenericAllocationHandle h = 0;
            const CUresult e = cuMemCreate(&h, page_sort::kPageBytes, &prop, 0);
            const double create_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_create).count();
            if (e == CUDA_ERROR_OUT_OF_MEMORY) { failed_ = true; break; } // nine tenths are enough, also at the limit
            if (e != CUDA_SUCCESS) return no();
            handles_.push_back(h);
            if (cuMemMap(base_ + mapped_, page_sort::kPageBytes, 0, h, 0) != CUDA_SUCCESS) return no();
            mapped_ += page_sort::kPageBytes;
            if (cliff.observe(create_ms, handles_.size(), most, static_cast<size_t>(page_sort::kMinPages))) {
                std::fprintf(stderr, "[ds41_pages] %zu of %zu pages, compaction cliff (%d slow creates, %.1f ms)\n",
                             handles_.size(), most, cliff.slow_calls, cliff.slow_ms);
                break;
            }
        }
        if (!open_to_gpu(dev)) return no();
        if (handles_.size() * 10 >= most * 9) return "";
        return late() ? kLate : "only a part of the free memory could be taken"; // sorting a part leaves the rest as it was
    }

    // No mapping any more, the pages are still held. false: something is still there, and stays until the process ends.
    bool unmap() {
        if (mapped_) { if (cuMemUnmap(base_, mapped_) != CUDA_SUCCESS) return false; mapped_ = open_ = 0; }
        if (reserved_) { if (cuMemAddressFree(base_, reserved_) != CUDA_SUCCESS) return false; reserved_ = 0; }
        return true;
    }
    // The handles belong to the caller from now on, page i is number i. After unmap().
    std::vector<CUmemGenericAllocationHandle> hand_over() { return std::move(handles_); }

    const void* base() const noexcept { return reinterpret_cast<const void*>(base_); }
    size_t size() const noexcept { return handles_.size(); }
    bool   call_failed() const noexcept { return failed_; } // take() was refused by the driver

private:
    static constexpr const char* kLate = "taking the pages took too long"; // the memory is in small pieces
    // The GPU may use what was mapped since the last call.
    bool open_to_gpu(CUdevice dev) {
        if (open_ == mapped_) return true;
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = dev;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(base_ + open_, mapped_ - open_, &access, 1) != CUDA_SUCCESS) return false;
        open_ = mapped_;
        return true;
    }
    CUdeviceptr base_ = 0;
    size_t      mapped_ = 0, open_ = 0, reserved_ = 0;
    bool        failed_ = false;
    std::vector<CUmemGenericAllocationHandle> handles_;
};

inline size_t pages_for(size_t bytes) noexcept { return (bytes + page_sort::kPageBytes - 1) / page_sort::kPageBytes; }

// A plain cudaMalloc that lands on pages of one kind: gives back the `n` pages, which are mapped nowhere, and asks for `bytes` at
// once. n: pages_for(bytes). Nobody else may allocate at this moment. `given`: how many went back. If that is less than n, the
// driver refused a handle: the start has to stop. The memory counts as free only between the two calls.
inline cudaError_t malloc_on_pages(void** p, size_t bytes, const CUmemGenericAllocationHandle* pages, size_t n, size_t* given) {
    for (*given = 0; *given < n; ++*given) if (cuMemRelease(pages[*given]) != CUDA_SUCCESS) return cudaErrorUnknown;
    return cudaMalloc(p, bytes);
}

// GB/s of three random sets of 128 pages in [p, p + bytes): 254 to 259 if they are of one kind, 235 if both are mixed. 5 ms. For
// the log: more than page_sort::kOneKind (248) counts as one kind. Not in the first seconds after pages went back, the driver
// still cleans them and everything reads slower. 0: cannot tell, always so below 256 MiB or with an earlier CUDA error, which
// stays. The GPU has to be idle. `broken`: the GPU does not answer and may still read there, the process has to end.
inline double memory_speed(const void* p, size_t bytes, bool* broken) {
    *broken = false;
    if (cudaPeekAtLastError() != cudaSuccess) return 0.0;
    const size_t first = pages_for(reinterpret_cast<size_t>(p)), end = (reinterpret_cast<size_t>(p) + bytes) / page_sort::kPageBytes;
    constexpr size_t kSets = 3, kSet = 128;
    if (end < first + kSet) return 0.0;
    try {
        auto reader = std::make_unique<page_sort::GpuReader>(reinterpret_cast<const void*>(first * page_sort::kPageBytes), end - first);
        std::mt19937 rng(static_cast<uint32_t>(first));
        std::vector<uint32_t> list(kSets * kSet);
        for (size_t i = 0; i < list.size(); ++i) { // one page of every 128th part, so that none comes twice in a set
            const size_t from = i % kSet * (end - first) / kSet, to = (i % kSet + 1) * (end - first) / kSet;
            list[i] = static_cast<uint32_t>(from + rng() % (to - from));
        }
        for (size_t k = 0; k < kSets; ++k) std::shuffle(list.begin() + static_cast<std::ptrdiff_t>(k * kSet), list.begin() + static_cast<std::ptrdiff_t>((k + 1) * kSet), rng);
        float us[kSets] = {};
        const bool ok = (*reader)(list.data(), static_cast<int>(kSets), static_cast<int>(kSet), us);
        reader->close();
        const bool fine = ok && reader->error() == cudaSuccess;
        *broken = reader->broken();
        if (*broken) (void)reader.release();
        return fine ? static_cast<double>(list.size() * page_sort::kPageBytes) / (us[0] + us[1] + us[2]) * 1e-3 : 0.0;
    } catch (const std::bad_alloc&) { return 0.0; }
}

// The free memory of a Spark, sorted by kind and held page by page. For programs of their own; an engine that counts its free
// memory for other things has to add what is held.
class SortedMemory {
public:
    SortedMemory() = default;
    SortedMemory(const SortedMemory&) = delete;
    SortedMemory& operator=(const SortedMemory&) = delete;
    ~SortedMemory() { (void)end(); }

    // Takes all free memory but `leave_bytes` and sorts it, once. The GPU has to be idle, a CUDA context current, and nobody else
    // may take memory meanwhile: if the free memory falls below `leave_bytes` anyway, everything goes back at once. About 2 s to
    // take 100 GiB and 3 s to sort. `go_on` is asked once, when the memory is taken.
    // kSorted: the pages are held until malloc() and end(). Any other state: nothing is held, malloc() is a plain cudaMalloc.
    // kBroken: the process has to end.
    Result take(size_t leave_bytes, double limit_ms, bool (*go_on)() noexcept = nullptr) {
        if (used_) { Result r; r.why = "taken before"; return result_.state == State::kBroken ? result_ : r; }
        used_ = true;
        leave_ = leave_bytes;
        const auto enough = [](const void* leave) { return available_bytes() >= *static_cast<const size_t*>(leave); };
        try {
            const size_t floor = leave_ > SIZE_MAX - kSpareBytes ? SIZE_MAX : leave_ + kSpareBytes, available = available_bytes();
            const size_t most = available > floor ? (available - floor) / (page_sort::kPageBytes + kTableBytes) : 0;
            if (most < static_cast<size_t>(page_sort::kMinPages)) return fail("too little free memory");
            std::vector<uint8_t> kinds(most, page_sort::kUnknown);
            for (auto& l : list_) l.reserve(most);
            pages_ = std::make_unique<Pages>(); // from here on only the sorting takes host memory, and it catches that itself
            const auto start = std::chrono::steady_clock::now();
            const char* why = pages_->take(most, floor, kTakeMs);
            if (!*why && go_on && !go_on()) why = "somebody else uses the GPU";
            result_.take_ms = since(start);
            result_.available = available_bytes();
            result_.pages = pages_->size();
            if (!*why && !page_sort::sort_pages(pages_->base(), pages_->size(), limit_ms, kinds.data(), &result_.sort, nullptr, {}, enough, &leave_)) why = result_.sort.why;
            result_.call_failed = pages_->call_failed() || result_.sort.call_failed;
            if (result_.sort.broken) return broken("the GPU does not answer");
            const auto done = std::chrono::steady_clock::now();
            if (!pages_->unmap()) return broken("the driver did not unmap the memory");
            result_.give_ms = since(done);
            const bool sorted = !*why && !result_.sort.one_kind;
            const std::vector<CUmemGenericAllocationHandle> all = pages_->hand_over();
            for (size_t i = 0; i < all.size(); ++i) list_[sorted ? kinds[i] : 0].push_back(all[i]);
            result_.state = sorted ? State::kSorted : !*why ? State::kNotNeeded : State::kNotDone;
            result_.why = why;
            if (!sorted) (void)end();
        } catch (const std::bad_alloc&) { return fail("no host memory"); } // only before anything is taken
        return result_;
    }

    // How much malloc() leaves available from now on.
    void leave(size_t bytes) noexcept { leave_ = bytes; }
    size_t held_bytes() const noexcept { return (list_[0].size() + list_[1].size() + list_[2].size()) * page_sort::kPageBytes; }
    const Result& result() const noexcept { return result_; }
    // Allocations that did not get all their pages from here, or only at the second try.
    int not_exchanged() const noexcept { return not_exchanged_; }

    // A plain cudaMalloc that gets memory of one kind, as long as there is enough. It stays with a kind until that is used up,
    // so in a row of allocations the kind changes once. `extra`: pages that go back on top. If the driver has no memory,
    // everything goes back and it is asked once more: this never fails where a plain cudaMalloc would not. If the free memory is
    // below `leave_bytes` afterwards, more pages go back. Not thread-safe.
    cudaError_t malloc(void** p, size_t bytes, size_t extra = 0) {
        if (result_.state == State::kBroken) return cudaErrorUnknown;
        const bool   holding = held_bytes() > 0;
        bool         all_from_here = result_.state != State::kSorted; // else there is nothing to count
        const size_t need = pages_for(bytes) + extra;
        if (list_[kind_].size() < need && list_[3 - kind_].size() > list_[kind_].size()) kind_ = 3 - kind_;
        auto& l = list_[kind_];
        const size_t n = std::min(need, l.size());
        all_from_here = all_from_here || n == need;
        size_t left = need - n;
        for (const int k : {0, 3 - kind_}) if (!release(k, left)) return cudaErrorUnknown;
        size_t given = 0;
        cudaError_t e = malloc_on_pages(p, bytes, l.data() + (l.size() - n), n, &given);
        if (given < n) { (void)broken("the driver did not take a page back"); return e; }
        l.resize(l.size() - n);
        if (e == cudaErrorMemoryAllocation && holding) {
            all_from_here = false;
            (void)cudaGetLastError();
            if (end().state == State::kBroken) return e;
            e = cudaMalloc(p, bytes);
        }
        not_exchanged_ += !all_from_here;
        while (held_bytes() > 0 && available_bytes() < leave_) { size_t some = kLookEvery; for (const int k : {0, 3 - kind_, kind_}) if (!release(k, some)) return cudaErrorUnknown; }
        return e;
    }

    // Gives back what is left, kind after kind (the unknown pages between them) or in turn: then in the same proportion
    // everywhere, so that no stretch of one kind remains, and the unknown pages first.
    Result end(Order order = Order::kOneThenTwo) {
        if (!pages_ || result_.state == State::kBroken) return result_;
        const auto start = std::chrono::steady_clock::now();
        const int first = order == Order::kTwoThenOne ? 2 : 1;
        bool ok = true;
        if (order == Order::kTurns) {
            size_t unknown = list_[0].size();
            ok = release(0, unknown);
            const size_t n1 = list_[1].size(), n = n1 + list_[2].size();
            for (size_t i = 0; ok && i < n; ++i) { size_t one = 1; ok = release((i + 1) * n1 / n > i * n1 / n ? 1 : 2, one); }
        }
        for (const int k : {first, 0, 3 - first}) { size_t all = list_[k].size(); ok = ok && release(k, all); }
        if (!ok) return result_;
        result_.give_ms += since(start); // with the unmapping
        pages_.reset();
        static const char* const text[] = {"sorted", "left as it is, one kind", "not sorted"};
        std::fprintf(stderr, "[ds41_pages] free memory %s: %zu MiB taken in %.2f s (pages of the two kinds: %d and %d, unknown: %d), %zu MiB left meanwhile, rest given back in %.2f s%s%s\n", text[static_cast<int>(result_.state)],
                     result_.pages * (page_sort::kPageBytes >> 20), result_.take_ms * 1e-3, result_.sort.pages[1], result_.sort.pages[2], result_.sort.pages[0], result_.available >> 20, result_.give_ms * 1e-3, *result_.why ? " | " : "", result_.why);
        return result_;
    }

private:
    static double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
    Result fail(const char* why) { result_.state = State::kNotDone; result_.why = why; std::fprintf(stderr, "[ds41_pages] free memory not sorted: %s\n", why); return result_; }
    Result broken(const char* why) {
        result_.state = State::kBroken; result_.why = why;
        for (auto& l : list_) l.clear();
        (void)pages_.release(); // the driver takes all of it back when the process ends
        std::fprintf(stderr, "[ds41_pages] free memory NOT GIVEN BACK, this process has to end: %s\n", why);
        return result_;
    }
    // Up to `count` pages of a kind back to the driver, count is what is missing then.
    bool release(int kind, size_t& count) {
        auto& l = list_[kind];
        for (; count > 0 && !l.empty(); --count) {
            const CUmemGenericAllocationHandle h = l.back();
            l.pop_back();
            if (cuMemRelease(h) != CUDA_SUCCESS) { (void)broken("the driver did not take a page back"); return false; }
        }
        return true;
    }

    std::unique_ptr<Pages> pages_;   // there from take() to end()
    std::vector<CUmemGenericAllocationHandle> list_[3]; // held: unknown, kind 1, kind 2
    size_t leave_ = 0;
    int    kind_ = 1, not_exchanged_ = 0;
    bool   used_ = false;
    Result result_;
};

// Puts all free memory but `leave_bytes` in order for whoever allocates next: see SortedMemory::take.
inline Result sort_free_memory(size_t leave_bytes, double limit_ms, Order order, bool (*go_on)() noexcept = nullptr) {
    SortedMemory memory;
    const Result r = memory.take(leave_bytes, limit_ms, go_on);
    return r.state == State::kSorted ? memory.end(order) : r;
}

} // namespace ds41::sort_memory
