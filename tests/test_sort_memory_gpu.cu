// tests/test_sort_memory_gpu.cu: large allocations of one kind with a plain cudaMalloc (include/ds41_sort_memory.cuh). One GB10
// without another GPU process, at least 40 GiB available. About 15 s, takes all free memory but 8 GiB for a moment.
//
// 1. malloc_on_pages with page handles of the caller, as an engine does it
// 2. SortedMemory: slabs of both kinds, what is asked for beyond the held pages, everything back at the end
// 3. the kinds in turn read slow: the counter-check of memory_speed
// 4. nothing is held after a refused sorting, and allocating goes on as without it

#include "ds41_sort_memory.cuh"

#include <cstdlib>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); std::fflush(nullptr); std::_Exit(1); } } while (0)

int main() {
    using namespace ds41::sort_memory;
    constexpr size_t kGib = size_t{1} << 30, kPage = ds41::page_sort::kPageBytes;
    const auto settle = []() { std::this_thread::sleep_for(std::chrono::seconds(3)); }; // the driver still cleans what went back
    CHECK(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess);
    const size_t before = available_bytes();
    CHECK(before >= 40 * kGib);

    { // 1. every handle goes back, the slab is there, the free memory is what it has to be
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        const size_t bytes = 2 * kGib + 12345, n = pages_for(bytes);
        CHECK(n == 1025 && pages_for(1) == 1 && pages_for(kPage) == 1 && pages_for(0) == 0);
        std::vector<CUmemGenericAllocationHandle> h(n);
        for (auto& x : h) CHECK(cuMemCreate(&x, kPage, &prop, 0) == CUDA_SUCCESS);
        void* p = nullptr;
        size_t given = 0;
        CHECK(malloc_on_pages(&p, bytes, h.data(), n, &given) == cudaSuccess && given == n && p);
        CHECK(cudaMemset(p, 7, bytes) == cudaSuccess && cudaFree(p) == cudaSuccess);
        CHECK(malloc_on_pages(&p, kPage, h.data(), 0, &given) == cudaSuccess && given == 0 && cudaFree(p) == cudaSuccess); // without pages: a plain cudaMalloc
        std::printf("1. exchange of %zu pages of the caller: ok\n", n);
    }
    std::vector<void*> all;
    { // 2.
        SortedMemory m;
        const Result r = m.take(8 * kGib, 3500.0);
        CHECK(r.state != State::kBroken && !r.call_failed);
        CHECK(m.take(8 * kGib, 3500.0).state == State::kNotDone && m.held_bytes() > 0 == (r.state == State::kSorted)); // only once, and it changes nothing
        if (r.state != State::kSorted) { std::printf("2. cannot tell here (%s), run it again\n", r.why); return 3; }
        const size_t slab = 3 * kGib, held = m.held_bytes(), count = held / slab;
        for (size_t i = 0; i < count; ++i) { void* p = nullptr; CHECK(m.malloc(&p, slab) == cudaSuccess); all.push_back(p); CHECK(available_bytes() >= 8 * kGib - 64 * kPage); }
        CHECK(m.held_bytes() + count * slab == held);
        settle();
        int one_kind = 0; double lowest = 1e9;
        for (void* p : all) { bool broken = false; const double g = memory_speed(p, slab, &broken); CHECK(g > 0.0 && !broken); one_kind += g >= ds41::page_sort::kOneKind; lowest = std::min(lowest, g); }
        std::printf("2. %zu slabs of 3 GiB, %d of them read like one kind, the slowest at %.1f GB/s\n", count, one_kind, lowest);
        CHECK(static_cast<size_t>(one_kind) + 3 >= count); // the first ones may get unsorted memory, one is at the border
        void* p = nullptr;
        CHECK(m.malloc(&p, m.held_bytes() + kGib) == cudaSuccess); // more than what is held: the driver fills up
        all.push_back(p);
        CHECK(m.held_bytes() == 0 && m.not_exchanged() >= 1 && m.end().state == State::kSorted);
        CHECK(m.malloc(&p, kGib) == cudaSuccess); // afterwards it is a plain cudaMalloc
        all.push_back(p);
    }
    for (void* p : all) CHECK(cudaFree(p) == cudaSuccess);
    CHECK(all.size() >= 8);
    settle();
    { // 3.
        Result r;
        for (int go = 0; go < 3 && r.state != State::kSorted; ++go) { // taking what was just freed can last too long
            if (go > 0) std::this_thread::sleep_for(std::chrono::seconds(8));
            r = sort_free_memory(8 * kGib, 3500.0, Order::kTurns);
            CHECK(r.state != State::kBroken && !r.call_failed);
        }
        if (r.state != State::kSorted) { std::printf("3. cannot tell here (%s), run it again\n", r.why); return 3; }
        settle();
        double highest = 0.0;
        for (void*& p : all) p = nullptr;
        for (size_t i = 0; i < 8; ++i) CHECK(cudaMalloc(&all[i], 3 * kGib) == cudaSuccess);
        for (size_t i = 4; i < 8; ++i) { bool broken = false; const double g = memory_speed(all[i], 3 * kGib, &broken); CHECK(g > 0.0 && !broken); highest = std::max(highest, g); } // the first ones may get unsorted memory
        const double share = static_cast<double>(std::min(r.sort.pages[1], r.sort.pages[2])) / static_cast<double>(r.pages);
        std::printf("3. kinds in turn, %.0f %% of the rarer one: the fastest of four slabs reads at %.1f GB/s\n", share * 100.0, highest);
        if (share < 0.3) { std::printf("3. cannot tell here, too few pages of one kind\n"); return 3; }
        CHECK(highest < ds41::page_sort::kOneKind);
        for (size_t i = 0; i < 8; ++i) CHECK(cudaFree(all[i]) == cudaSuccess);
    }
    settle();
    { // 4. too little memory for it, and a limit that nobody can keep
        SortedMemory m, late;
        const Result full = m.take(before, 3500.0);
        CHECK(full.state == State::kNotDone && !full.call_failed && m.held_bytes() == 0);
        const Result slow = late.take(before - 20 * kGib, 0.0);
        CHECK(slow.state == State::kNotDone && !slow.call_failed && late.held_bytes() == 0);
        void* p = nullptr;
        CHECK(m.malloc(&p, kGib) == cudaSuccess && late.malloc(&all[0], kGib) == cudaSuccess && m.not_exchanged() == 0);
        CHECK(cudaFree(p) == cudaSuccess && cudaFree(all[0]) == cudaSuccess);
    }
    settle();
    const size_t after = available_bytes();
    std::printf("4. refused sortings: ok. %zu MiB available before, %zu after\n", before >> 20, after >> 20);
    CHECK(after + kGib > before);
    std::printf("PASS plain cudaMalloc on pages of one kind\n");
    return 0;
}
