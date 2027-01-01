// tests/test_page_kinds_gpu.cu — memory pages of one kind for each layer (DS41_PAGE_KINDS) on one GB10
//
// Needs 60 GiB of free memory, all of it for some seconds.
//  1. All memory goes back: after a slab that does not fit, and when any of the calls that take or map memory fails.
//  2. Host copies that cross the borders of pages arrive, and a kernel reads the same bytes at the same places.
//  3. Random pages of one half of the layers read faster than those of both halves, and so do pages for take().
//  4. After a call that fails to give memory back nothing is tried again.
// The engine may decline to sort, for example if something else reads memory at the same time. Then the steps behind it cannot be
// tested, and the end says INCONCLUSIVE (exit code 3).
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>

namespace pk = ds41::page_kinds;
static int g_fail = 0;
static int g_declined = 0; // the sorting said no, the log tells why
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

__host__ __device__ static uint32_t word_at(size_t i) { return static_cast<uint32_t>(i * 2654435761ull ^ (i >> 32)); }
__global__ void fill_words(uint32_t* p, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) p[i] = word_at(i);
}
__global__ void any_wrong(const uint32_t* p, size_t n, uint32_t* wrong) {
    bool bad = false; // a count could come out as a multiple of 2^32
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) bad |= p[i] != word_at(i);
    if (bad) atomicExch(wrong, 1u);
}
// Reads the 128 pages at `page` once, their rows of 4 KiB mixed.
constexpr int kSet = 128;
__global__ void read_set(const uint8_t* const* page, uint32_t* sink) {
    uint32_t x = 0u;
    for (uint32_t i = blockIdx.x; i < kSet * 512u; i += 4u * gridDim.x) {
        uint4 v[4];
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t j = i + u * gridDim.x, r = (j * 40503u) & (kSet * 512u - 1u);
            v[u] = j < kSet * 512u ? __ldg(reinterpret_cast<const uint4*>(page[r >> 9] + static_cast<size_t>(r & 511u) * 4096u) + threadIdx.x) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (x == 0x9E3779B9u) atomicExch(sink, x);
}
// GB/s of random sets of `pages`, the mean of 40. As many go before them: after a pause the GPU needs some time to reach its clock.
static double set_speed(std::vector<const uint8_t*> pages) {
    std::mt19937    rng(5); // the same pages in every call
    const uint8_t** d_page = nullptr;
    constexpr int   kWarm = 40, kAll = kWarm + 41;
    cudaEvent_t     ev[kAll];
    uint32_t*       d_sink = nullptr;
    CK(cudaMalloc(&d_page, kAll * kSet * sizeof(void*)));
    CK(cudaMalloc(&d_sink, 4));
    std::vector<const uint8_t*> sets;
    for (int i = 0; i < kAll; ++i) {
        std::shuffle(pages.begin(), pages.end(), rng);
        sets.insert(sets.end(), pages.begin(), pages.begin() + kSet);
        CK(cudaEventCreate(&ev[i]));
    }
    CK(cudaMemcpy(d_page, sets.data(), sets.size() * sizeof(void*), cudaMemcpyHostToDevice));
    for (int i = 0; i < kAll; ++i) {
        read_set<<<192, 256>>>(d_page + i * kSet, d_sink);
        CK(cudaGetLastError());
        CK(cudaEventRecord(ev[i]));
    }
    CK(cudaDeviceSynchronize());
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev[kWarm], ev[kAll - 1]));
    for (auto& e : ev) CK(cudaEventDestroy(e));
    CK(cudaFree(d_page));
    CK(cudaFree(d_sink));
    return 40.0 * kSet * static_cast<double>(pk::kPageBytes) / ms * 1e-6;
}
static bool declined(const pk::Slab& s) { const bool no = s.p == nullptr && s.declined && !s.lost && !s.full; g_declined += no; return no; }
// Memory may be held or read after such a failure: no step after it.
static void go(bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::_Exit(2); } }
static uint64_t free_mib() { uint64_t m = 0u; CHECK(ds41::kv_vmm::read_proc_memavailable_mib_noalloc(m)); return m; }
// Where the memory is, in MiB. lists: free pages that the kernel keeps for each CPU, MemAvailable leaves them out.
static void where(const char* when) {
    std::printf("%s, MiB:", when);
    char line[256], name[64];
    unsigned long long kb = 0u, lists = 0u, n = 0u;
    if (std::FILE* const f = std::fopen("/proc/meminfo", "r")) {
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "%63[^:]: %llu", name, &kb) == 2 && kb >= 65536u && std::strncmp(name, "Vmalloc", 7) != 0) std::printf(" %s %llu", name, kb >> 10);
        (void)std::fclose(f);
    }
    if (std::FILE* const f = std::fopen("/proc/zoneinfo", "r")) {
        while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, " count: %llu", &n) == 1) lists += n;
        (void)std::fclose(f);
    }
    std::printf(" lists %llu\n", lists * static_cast<unsigned long long>(::sysconf(_SC_PAGESIZE)) >> 20);
}
// hold_free(), and how many MiB of pages stayed unclear. Only the log says that, so it goes through a file.
static bool hold_free(uint64_t keep_free_mib, size_t& unclear_mib) {
    std::FILE* const log = std::tmpfile();
    const int        err = log != nullptr ? ::dup(2) : -1;
    if (err >= 0) (void)::dup2(::fileno(log), 2);
    const bool ok = pk::hold_free(keep_free_mib, 0);
    if (err >= 0) { (void)::dup2(err, 2); (void)::close(err); }
    unclear_mib = 0u;
    char line[1024];
    if (log != nullptr) for (std::rewind(log); std::fgets(line, sizeof line, log);) {
        std::fputs(line, stderr);
        size_t pages = 0u;
        const char* const at = std::strstr(line, " of kind 2, ");
        if (at != nullptr && std::sscanf(at, " of kind 2, %zu unknown", &pages) == 1) unclear_mib = pages * pk::kPageBytes >> 20;
    }
    if (log != nullptr) (void)std::fclose(log);
    return ok;
}
// What went back is seen some seconds later.
static bool sees(uint64_t mib) {
    uint64_t m = 0u;
    for (int i = 0; i < 200 && (m = free_mib()) <= mib; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (m <= mib) std::fprintf(stderr, "only %llu MiB are free, not %llu\n", static_cast<unsigned long long>(m), static_cast<unsigned long long>(mib));
    return m > mib;
}
static std::vector<const uint8_t*> pages_of(const void* p, size_t from, size_t n) {
    std::vector<const uint8_t*> v;
    for (size_t i = 0; i < n; ++i) v.push_back(static_cast<const uint8_t*>(p) + (from + i) * pk::kPageBytes);
    return v;
}
static std::vector<const uint8_t*> both(std::vector<const uint8_t*> a, const std::vector<const uint8_t*>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

// Host copies in the first 3 GiB, kernels in all of it.
static void check_bytes(void* p, size_t bytes, uint32_t* d_wrong) {
    const size_t step = (size_t{64} << 20) - 4096u; // so that copies cross the borders
    const size_t probe = std::min(bytes, size_t{3} << 30);
    std::vector<uint32_t> buf(step / 4u), back(step / 4u);
    for (size_t at = 0; at < probe; at += step) {
        const size_t m = std::min(step, probe - at) & ~size_t{3};
        for (size_t i = 0; i < m / 4u; ++i) buf[i] = word_at(at / 4u + i);
        CK(cudaMemcpy(static_cast<uint8_t*>(p) + at, buf.data(), m, cudaMemcpyHostToDevice));
    }
    uint32_t wrong = 1u;
    CK(cudaMemset(d_wrong, 0, 4));
    any_wrong<<<192, 256>>>(static_cast<const uint32_t*>(p), probe / 4u, d_wrong);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&wrong, d_wrong, 4, cudaMemcpyDeviceToHost));
    CHECK(wrong == 0u);
    fill_words<<<192, 256>>>(static_cast<uint32_t*>(p), bytes / 4u); // finds two places on one page of memory
    CK(cudaGetLastError());
    any_wrong<<<192, 256>>>(static_cast<const uint32_t*>(p), bytes / 4u, d_wrong);
    CK(cudaGetLastError());
    CK(cudaMemcpy(&wrong, d_wrong, 4, cudaMemcpyDeviceToHost));
    CHECK(wrong == 0u);
    for (size_t at = 0; at < probe; at += step) {
        const size_t m = std::min(step, probe - at) & ~size_t{3};
        CK(cudaMemcpy(back.data(), static_cast<uint8_t*>(p) + at, m, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < m / 4u; ++i) wrong += back[i] != word_at(at / 4u + i);
    }
    CHECK(wrong == 0u);
}

// 40 layers that do not end with a page, 300 pages that nobody reads behind layer 19 and some at the end.
struct Layout {
    static constexpr size_t cold = 300u * pk::kPageBytes;
    size_t per_layer, bytes, pages, ten, hot_end;
    std::vector<pk::Span> spans;
    explicit Layout(size_t all) : per_layer(all / 40u + 77'777u), bytes(40u * per_layer + 2u * cold), pages(pk::pages_for(bytes)),
                                  ten(10u * per_layer / pk::kPageBytes), hot_end((40u * per_layer + cold) / pk::kPageBytes) {
        for (int l = 0; l < 40; ++l) spans.push_back({static_cast<size_t>(l) * per_layer + (l < 20 ? 0u : cold), per_layer, l});
    }
};

// Leave more pages of kind 1 by putting a large expert block in the last layer.
static int postload(uint32_t* d_wrong) {
    constexpr size_t draft = size_t{256} << 20, experts = size_t{12} << 30;
    constexpr size_t head = 32320u * 2880u;
    const std::vector<pk::Span> spans{{0, draft, pk::kDraft}, {draft, experts, 39 + pk::kBlock}};
    std::vector<uint32_t> ref(head / 4u), got(ref.size());
    for (const char* mode : {"2", "1"}) {
        go(setenv("DS41_PAGE_KINDS_POSTLOAD", mode, 1) == 0, "setenv");
        const auto slab = pk::alloc(draft + experts, spans, {}, 4096u, 0);
        if (declined(slab)) return 3;
        go(slab.p && !slab.lost && !pk::held_mib(), "slab without stock");
        auto* src = static_cast<uint32_t*>(slab.p);
        fill_words<<<192, 256>>>(src, draft / 4u);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::seconds(3));
        uint32_t* dst = nullptr;
        CK(cudaMalloc(&dst, head));
        CK(cudaMemcpy(dst, src, head, cudaMemcpyDeviceToDevice));
        const auto wrong = [&]() {
            uint32_t bad = 0u;
            CK(cudaMemset(d_wrong, 0, 4));
            any_wrong<<<192, 256>>>(dst, head / 4u, d_wrong);
            CK(cudaGetLastError());
            CK(cudaMemcpy(&bad, d_wrong, 4, cudaMemcpyDeviceToHost));
            return bad;
        };
        CHECK(!wrong());
        CK(cudaMemcpy(got.data(), dst, head, cudaMemcpyDeviceToHost));
        if (*mode == '2') ref = got;
        else CHECK(got == ref);
        const auto pages = pages_of(dst, 0u, head / pk::kPageBytes);
        std::printf("postload=%s draft with head %.1f GB/s\n", mode,
                    set_speed(both(pages, pages_of(src, 0u, kSet - pages.size()))));
        CK(cudaMemset(dst, 1, 1));
        CHECK(wrong() == 1u);
        CK(cudaFree(dst));
        pk::release(src);
        CHECK(!pk::slabs_held() && !pk::held_mib());
    }
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    constexpr uint64_t kKeepMiB = 4096u;
    CK(cudaSetDevice(0));
    uint32_t* d_wrong = nullptr;
    CK(cudaMalloc(&d_wrong, 4));
    // cudaMalloc does not refuse memory that is not there: Linux would end processes instead.
    if (free_mib() < 60u << 10) { std::fprintf(stderr, "too little free memory\n"); return 2; }
    if (argc == 2 && std::strcmp(argv[1], "--postload") == 0) {
        const int rc = postload(d_wrong);
        CK(cudaFree(d_wrong));
        return rc;
    }
    const Layout w(size_t{5} << 30);
    void* plain = nullptr;
    CK(cudaMalloc(&plain, w.bytes));
    CK(cudaMemset(plain, 1, w.bytes));
    const double plain_gb_s = set_speed(pages_of(plain, 0u, w.pages - 1u));
    CK(cudaFree(plain));

    pk::LayerBytes nothing{}, later{};
    for (int l = 0; l < 40; ++l) later[static_cast<size_t>(l)] = size_t{60} << 20;
    const uint64_t before = free_mib();
    const auto refused = [](pk::Slab slab) { return slab.p == nullptr && !slab.lost && !slab.full && pk::slabs_held() == 0u; };
    {
        const pk::Slab slab = pk::alloc(size_t{1} << 40, {{0u, size_t{1} << 40, 0}}, nothing, kKeepMiB, 0);
        CHECK(slab.p == nullptr && !slab.lost && slab.full && pk::slabs_held() == 0u);
        // Every step can fail: a page, the addresses, a mapping, the access, each of it for the sorting and for the slab.
        const size_t          small = size_t{4} << 30, half = size_t{1} << 30;
        const int             pool = static_cast<int>(pk::kPoolPages), hot = 1024; // pages of 1 GiB twice, one large piece behind them
        std::vector<pk::Span> two{{0u, half, 0}, {half, half, 39}};
        const int             enough = 2 * pool + hot + 6;
        for (const int steps : {0, 1, 700, pool, pool + 1, pool + 500, 2 * pool + 1, 2 * pool + 2, 2 * pool + 3, 2 * pool + 4, 2 * pool + 500, enough - 2, enough - 1}) {
            pk::fail_after(steps);
            const pk::Slab none = pk::alloc(small, two, later, kKeepMiB, 0);
            CHECK(refused(none));
            CHECK(pk::failed() ? !none.declined : declined(none)); // the sorting may say no before this step
            unsigned long long h = 0u;
            CHECK(!pk::take(0, h));
        }
        pk::fail_after(enough);
        const pk::Slab ok = pk::alloc(small, two, nothing, kKeepMiB, 0);
        CHECK(ok.p != nullptr || (!pk::failed() && declined(ok)));
        pk::release(ok.p);
        // A start that fails after the slab: with it the pages for take() go back.
        pk::fail_after(-1);
        const pk::Slab whole = pk::alloc(small, two, later, kKeepMiB, 0);
        CHECK(whole.p != nullptr || declined(whole));
        pk::release(whole.p);
        unsigned long long h = 0u;
        CHECK(!pk::take(0, h));
    }
    std::printf("free memory after the refused slabs: %+lld MiB\n", static_cast<long long>(free_mib()) - static_cast<long long>(before));
    CHECK(free_mib() + 256u > before);

    double halfway = 245.0; // GB/s, between one kind and both. Lower on a machine where one kind reads slower
    bool   one_kind = false; // practically all of the free memory: then nothing can be compared
    const pk::Slab slab_p = pk::alloc(w.bytes, w.spans, later, kKeepMiB, 0);
    void* const    p      = slab_p.p;
    CHECK(p != nullptr || declined(slab_p));
    if (p != nullptr) {
        check_bytes(p, w.bytes, d_wrong);
        const auto   one = pages_of(p, 0u, w.ten), two = pages_of(p, w.hot_end - w.ten, w.ten);
        const double a = set_speed(one), b = set_speed(two), mixed = set_speed(both(one, two));
        std::printf("random sets of 128 pages, GB/s: first ten layers %.1f, last ten layers %.1f, both %.1f, from cudaMalloc %.1f\n", a, b, mixed, plain_gb_s);
        one_kind = mixed > 248.0;
        if (!one_kind) halfway = std::min(halfway, 0.5 * (std::min(a, b) + mixed));
        CHECK(one_kind || std::min(a, b) > 1.05 * mixed);
        go(pk::log_speed(p, w.bytes, 0, "weights"), "log_speed");

        // For information: what the memory allocated next is like, for the 4-bit LM head and the draft vocabulary. Nothing sorts it.
        void* next = nullptr;
        CK(cudaMalloc(&next, size_t{514} << 20));
        const size_t whole = (reinterpret_cast<size_t>(next) + pk::kPageBytes - 1u) / pk::kPageBytes * pk::kPageBytes;
        const double after = set_speed(pages_of(reinterpret_cast<const void*>(whole), 0u, 256u));
        std::printf("the next cudaMalloc: %.1f GB/s\n", after);
        CK(cudaFree(next));

        // Pages from the stock: 128 for layer 0 and 128 for layer 39.
        CUmemGenericAllocationHandle h[256] = {};
        int                          got    = 0;
        while (got < 256 && pk::take(got < 128 ? 0 : 39, h[got])) ++got;
        CHECK(got == 256);
        go(pk::give_back_rest(), "give_back_rest");
        unsigned long long none = 0u;
        CHECK(!pk::take(0, none));
        // At whole pages, as the engine maps them, and at the addresses that the driver picks if nobody asks for an alignment.
        double same = 0.0, other = 0.0;
        for (const size_t alignment : {size_t{0}, pk::kPageBytes}) {
            constexpr size_t all = 256u * pk::kPageBytes, half = all / 2u;
            CUdeviceptr      at = 0u;
            CUmemAccessDesc  access{};
            access.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
            access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            bool readable = got == 256 && cuMemAddressReserve(&at, all, alignment, 0u, 0u) == CUDA_SUCCESS;
            for (int i = 0; readable && i < got; ++i) readable = cuMemMap(at + static_cast<size_t>(i) * pk::kPageBytes, pk::kPageBytes, 0u, h[i], 0u) == CUDA_SUCCESS;
            readable = readable && cuMemSetAccess(at, all, &access, 1u) == CUDA_SUCCESS;
            if (!readable) { std::fprintf(stderr, "FAIL: the pages of the stock could not be mapped\n"); std::_Exit(2); }
            const void* const q = reinterpret_cast<const void*>(at);
            same  = set_speed(both(pages_of(q, 0u, 128u), pages_of(p, 0u, 128u)));
            other = set_speed(both(pages_of(q, 128u, 128u), pages_of(p, 0u, 128u)));
            std::printf("stock, range starts %zu KiB behind a whole page, GB/s: layer 0 alone %.1f, with the first layers %.1f, pages for layer 39 with the first layers %.1f\n",
                        static_cast<size_t>(at) % pk::kPageBytes >> 10, set_speed(pages_of(q, 0u, 128u)), same, other);
            if (at % pk::kPageBytes == 0u) go(pk::log_speed({{static_cast<size_t>(at), half, 0}, {static_cast<size_t>(at) + half, half, 39}}, 0, "stock"), "log_speed");
            CK(cudaDeviceSynchronize());
            if (cuMemUnmap(at, all) != CUDA_SUCCESS || cuMemAddressFree(at, all) != CUDA_SUCCESS) { std::fprintf(stderr, "cuMemUnmap failed\n"); std::_Exit(2); }
        }
        CHECK(one_kind || same > 1.04 * other);
        for (int i = 0; i < got; ++i) if (cuMemRelease(h[i]) != CUDA_SUCCESS) { std::fprintf(stderr, "cuMemRelease failed\n"); std::_Exit(2); }
    }

    pk::release(p);
    CHECK(pk::slabs_held() == 0u);
    std::printf("free memory: %llu MiB before, %llu after\n", static_cast<unsigned long long>(before), static_cast<unsigned long long>(free_mib()));
    CHECK(free_mib() + 512u > before);

    // The expert slots: plain cudaMalloc slabs on pages that went back right before. As in the server only 4 GiB stay free
    // meanwhile. With more, cudaMalloc takes other pages too. The slabs need nearly all of it, and cost more than their size, so
    // the limit does not hold at the end. Every slab has to come all the same.
    {
        constexpr size_t    kSlab = size_t{2300} << 20;
        const uint64_t      was   = free_mib();
        go(was >= uint64_t{60} << 10, "enough free memory");
        const size_t        all   = static_cast<size_t>(was - kKeepMiB - 512u) << 20, whole_slabs = all / kSlab - 1u;
        std::vector<size_t> size(whole_slabs, kSlab);
        size.push_back(all - whole_slabs * kSlab);
        where("before the expert slabs");
        size_t unclear = 0u;
        go(hold_free(kKeepMiB, unclear), "hold_free");
        const size_t held   = pk::held_mib();
        const bool   sorted = held != 0u;
        CHECK(sorted || pk::one_kind() || pk::hold_declined());
        g_declined += pk::hold_declined();
        one_kind = one_kind || pk::one_kind();
        std::vector<void*> slab(size.size(), nullptr);
        std::vector<bool>  on_sorted(size.size());
        size_t             on_sorted_mib = 0u;
        for (size_t i = 0; i < slab.size(); ++i) {
            go(free_mib() + pk::held_mib() >= (size[i] >> 20) + 2048u, "enough memory for the next slab"); // cudaMalloc does not look
            const int so_far = pk::sorted_mallocs();
            go(pk::device_malloc(&slab[i], size[i]), "device_malloc");
            on_sorted[i] = pk::sorted_mallocs() > so_far;
            if (on_sorted[i]) on_sorted_mib += size[i] >> 20;
        }
        go(pk::give_back_rest(), "give_back_rest");
        std::printf("%zu expert slabs of %zu MiB, %d on sorted pages, %llu MiB were free, now %llu\n", slab.size(), all >> 20, pk::sorted_mallocs(),
                    static_cast<unsigned long long>(was), static_cast<unsigned long long>(free_mib()));
        // What the pages of both kinds are enough for, without a rest of each.
        CHECK(unclear <= held);
        CHECK(sorted ? static_cast<size_t>(pk::sorted_mallocs()) + 3u >= (held - unclear) / (kSlab >> 20) : pk::sorted_mallocs() == 0);
        for (size_t i = 0; i < slab.size(); ++i) check_bytes(slab[i], size[i], d_wrong);
        std::this_thread::sleep_for(std::chrono::seconds(10)); // the driver still cleans what went back
        where("with them");
        CHECK(sees(was - (all >> 20) - on_sorted_mib / 64u - 512u)); // they take about 1.3 % more than their size
        int fast = 0, tested = 0;
        for (size_t i = 0; i < whole_slabs; ++i) {
            const size_t whole = (reinterpret_cast<size_t>(slab[i]) + pk::kPageBytes - 1u) / pk::kPageBytes * pk::kPageBytes;
            const double v     = set_speed(pages_of(reinterpret_cast<const void*>(whole), 0u, kSlab / pk::kPageBytes - 1u));
            std::printf("%s%.1f", i == 0u ? "expert slabs, GB/s: " : i % 20u == 0u ? "\n  " : " ", v);
            tested += on_sorted[i];
            fast += on_sorted[i] && v > halfway;
        }
        std::printf("\n%d of %d on sorted pages are fast\n", fast, tested);
        CHECK(!sorted || (tested > 0 && fast * 4 >= tested * 3)); // the free memory that was not held gets into some of them
        for (void* q : slab) CK(cudaFree(q));
        CHECK(sees(was - 512u));
        where("without them");
        void* plain = nullptr; // nothing is held any more
        CHECK(pk::device_malloc(&plain, size_t{64} << 20));
        CK(cudaFree(plain));
    }

    // Weights and experts of 40 layers in one slab, as with three and four nodes: a piece of 864 MiB for the experts of each.
    {
        constexpr size_t kHot = (size_t{160} << 20) + 4096u, kExperts = size_t{864} << 20, kLayer = kHot + kExperts;
        const uint64_t   was  = free_mib();
        std::vector<pk::Span> spans;
        for (int l = 0; l < 40; ++l) {
            spans.push_back({static_cast<size_t>(l) * kLayer, kHot, l});
            spans.push_back({static_cast<size_t>(l) * kLayer + kHot, kExperts, l + pk::kBlock});
        }
        const pk::Slab slab_q = pk::alloc(40u * kLayer, spans, nothing, kKeepMiB, 0);
        void* const    q      = slab_q.p;
        go(q != nullptr || declined(slab_q), "slab with experts");
        if (q != nullptr) {
        check_bytes(q, 40u * kLayer, d_wrong);
        std::this_thread::sleep_for(std::chrono::seconds(10)); // the driver still cleans what went back
        const auto some = [&](int l, size_t from, size_t bytes) { // 64 whole pages, spread over this part of a layer
            std::vector<const uint8_t*> v;
            const size_t first = (static_cast<size_t>(l) * kLayer + from) / pk::kPageBytes + 1u, n = bytes / pk::kPageBytes - 1u;
            for (size_t i = 0; i < 64u; ++i) v.push_back(static_cast<const uint8_t*>(q) + (first + i * n / 64u) * pk::kPageBytes);
            return v;
        };
        int mixed = 0;
        for (int l = 0; l < 40; ++l) { // half of the pages from the weights, half from the experts
            const double v = set_speed(both(some(l, 0u, kHot), some(l, kHot, kExperts)));
            std::printf("%s%.1f", l == 0 ? "weights with the experts of each layer, GB/s: " : l % 20 == 0 ? "\n  " : " ", v);
            mixed += v < halfway;
        }
        const double wrong = set_speed(both(some(0, 0u, kHot), some(39, kHot, kExperts)));
        std::printf("\n%d layers have both kinds, weights of the first with the experts of the last layer: %.1f GB/s\n", mixed, wrong);
        CHECK(one_kind || (mixed <= 2 && wrong < halfway)); // the one at the border, and other free memory may get into the first piece
        pk::release(q);
        }
        CHECK(free_mib() + 512u > was);
    }
    CK(cudaFree(d_wrong));
    // At the end, because nothing comes from here any more after it: one call that gives memory back fails after the sorting.
    const uint64_t free_now = free_mib();
    const std::vector<pk::Span> all{{0u, size_t{4} << 30, 0}};
    pk::fail_unmap();
    const pk::Slab stays = pk::alloc(size_t{4} << 30, all, nothing, kKeepMiB, 0);
    if (pk::failed()) {
        CHECK(stays.lost);
        CHECK(free_mib() + 3500u < free_now); // no second try: the pages are still held
        CHECK(pk::alloc(size_t{4} << 30, all, nothing, kKeepMiB, 0).lost);
        CHECK(!pk::give_back_rest());
    } else {
        CHECK(stays.p == nullptr && declined(stays));
    }
    std::printf("%s test_page_kinds_gpu\n", g_fail != 0 ? "FAIL" : one_kind ? "INCONCLUSIVE, the free memory was not of two kinds:" :
                g_declined != 0 ? "INCONCLUSIVE, the engine declined to sort:" : "PASS");
    return g_fail != 0 ? 1 : one_kind || g_declined != 0 ? 3 : 0;
}
