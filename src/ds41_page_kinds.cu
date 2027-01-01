// GPU side of ds41_page_kinds.hpp: takes the pages, has them sorted (ds41_page_sort.cuh) and maps the slab.
#include "ds41_kv_vmm.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_page_sort.cuh"
#include "ds41_sort_memory.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <thread>

namespace ds41::page_kinds {
namespace {

constexpr double kSortMs     = 8000.0; // 90 GiB take 2.5 s, 5.5 s where a page read lately is faster

std::atomic<int>  g_steps_left{-1};
std::atomic<bool> g_fail_unmap{false}; // for tests: the next one fails
std::atomic<bool> g_lost{false}; // something could not be given back: no more memory from here
bool step() noexcept { return g_steps_left.load() < 0 || g_steps_left.fetch_sub(1) > 0; }

// Physical memory and the one address range it is mapped at. Owns both. What cannot be given back is left alone: it belongs to
// the process until that ends, and g_lost stops the start. After the first call that fails there is no second one.
class Pages {
public:
    explicit Pages(const CUmemAllocationProp& prop) : prop_(prop) {}
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;
    ~Pages() { (void)close(); }

    uint8_t* base() const noexcept { return reinterpret_cast<uint8_t*>(base_); }

    bool take(size_t bytes) {
        handles_.push_back({0u, 0u, kNowhere}); // first the room: a handle without an owner would be lost
        if (!step() || cuMemCreate(&handles_.back().handle, bytes, &prop_, 0u) != CUDA_SUCCESS) { handles_.pop_back(); return false; }
        handles_.back().bytes = bytes;
        return true;
    }
    // Maps handle i at at[i] pages from the start. Together they fill the range.
    bool map(const std::vector<size_t>& at) noexcept {
        size_t all = 0u;
        for (const Handle& h : handles_) all += h.bytes;
        if (!step() || cuMemAddressReserve(&base_, all, kPageBytes, 0u, 0u) != CUDA_SUCCESS) { base_ = 0u; return false; }
        reserved_ = all;
        for (size_t i = 0; i < handles_.size(); ++i) {
            if (!step() || cuMemMap(base_ + at[i] * kPageBytes, handles_[i].bytes, 0u, handles_[i].handle, 0u) != CUDA_SUCCESS) return false;
            handles_[i].at = at[i] * kPageBytes;
        }
        CUmemAccessDesc access{};
        access.location = prop_.location;
        access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        full_ = true;
        return step() && cuMemSetAccess(base_, all, &access, 1u) == CUDA_SUCCESS;
    }
    // The memory stays, without an address. False: some of it still has one.
    bool unmap() noexcept {
        if (left_ || base_ == 0u) return !left_;
        // cudaFree waits for the GPU, cuMemUnmap does not. A sorting that stopped with an error may still read.
        if (cudaDeviceSynchronize() != cudaSuccess || g_fail_unmap.exchange(false)) return leave();
        if (full_ && cuMemUnmap(base_, reserved_) != CUDA_SUCCESS) return leave();
        for (Handle& h : handles_) {
            if (!full_ && h.at != kNowhere && cuMemUnmap(base_ + h.at, h.bytes) != CUDA_SUCCESS) return leave();
            h.at = kNowhere;
        }
        full_ = false;
        if (cuMemAddressFree(base_, reserved_) != CUDA_SUCCESS) return leave();
        base_ = 0u;
        return true;
    }
    bool give_back(size_t i) noexcept { // only without an address
        if (left_) return false;
        if (handles_[i].bytes != 0u && cuMemRelease(handles_[i].handle) != CUDA_SUCCESS) return leave();
        handles_[i].bytes = 0u;
        return true;
    }
    bool close() noexcept {
        if (!unmap()) return false;
        while (!handles_.empty() && give_back(handles_.size() - 1u)) handles_.pop_back();
        return handles_.empty();
    }
    void abandon() noexcept { (void)leave(); }
    void adopt(Pages& from, size_t i) {
        handles_.push_back(from.handles_[i]);
        (void)from.hand_over(i);
    }
    // The caller owns this one from now on. Only without addresses.
    CUmemGenericAllocationHandle hand_over(size_t i) noexcept {
        handles_[i].bytes = 0u;
        return handles_[i].handle;
    }

private:
    bool leave() noexcept {
        left_ = true;
        g_lost.store(true);
        return false;
    }
    static constexpr size_t kNowhere = ~size_t{0};
    struct Handle { CUmemGenericAllocationHandle handle; size_t bytes; size_t at; }; // at: bytes from base_
    CUmemAllocationProp prop_;
    std::vector<Handle> handles_;
    CUdeviceptr         base_     = 0u;
    size_t              reserved_ = 0u;
    bool                full_     = false; // the whole range is mapped
    bool                left_     = false; // something could not be given back
};

struct Store {
    std::mutex                          lock;
    std::vector<std::unique_ptr<Pages>> slabs;
    std::unique_ptr<Pages>              stock; // sorted pages for take()
    Piles                               piles; // of the stock
    std::unique_ptr<sort_memory::SortedMemory> held; // from hold_free() to give_back_rest()
    int                                 from_held = 0; // allocations right after enough pages of one kind went back from there
    bool                                one_kind = false, declined = false; // what hold_free() has found
};
// Never destroyed: at the end of the process the GPU may still read. In static memory, because take() must not throw.
Store& store() noexcept {
    alignas(Store) static unsigned char room[sizeof(Store)];
    static Store* const s = new (room) Store;
    return *s;
}

struct Failed { const char* why; bool declined; }; // declined: nothing went wrong, but the pages stay unsorted
void need(bool ok, const char* why, bool declined = false) { if (!ok) throw Failed{why, declined}; }

uint64_t free_now() {
    uint64_t mib = 0u;
    need(ds41::kv_vmm::read_proc_memavailable_mib_noalloc(mib), "the free memory is not known");
    return mib;
}

// cuMemCreate does not refuse memory that is not there: Linux would end processes instead.
void room_for(size_t pages, size_t handles, uint64_t keep_free_mib) {
    need(free_now() >= keep_free_mib + ((pages * kPageBytes + handles * kHandleBytes) >> 20), "not enough free memory", true);
}

CUmemAllocationProp on_this_gpu() {
    CUdevice dev = 0;
    // cudaFree(nullptr) makes the CUDA context of this thread, if it has none.
    need(cudaFree(nullptr) == cudaSuccess && cuCtxGetDevice(&dev) == CUDA_SUCCESS, "no device");
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    return prop;
}

// The most pages with a handle each that fit beside `later` other pages.
size_t room(size_t later, uint64_t keep_free_mib) {
    const uint64_t free_mib = free_now(), taken = keep_free_mib + (later * kPageBytes >> 20);
    return free_mib <= taken ? 0u : static_cast<size_t>(((free_mib - taken) << 20) / (kPageBytes + kHandleBytes));
}

// Takes up to n pages with a handle each and finds their kinds. `min_pages`: fewest pages needed for hot weights and the stock
// for take(). `later`: pages that the caller takes afterwards.
std::vector<uint8_t> sorted_pages(Pages& mem, size_t n, size_t min_pages, size_t later, uint64_t keep_free_mib, page_sort::Report& r) {
    const size_t floor_pages = std::max(min_pages, static_cast<size_t>(page_sort::kMinPages));
    need(n >= floor_pages, "too few pages to sort", true);
    const bool exact = g_steps_left.load() >= 0; // fault-injection tests count exact take steps
    const auto start = std::chrono::steady_clock::now();
    const auto late  = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() > sort_memory::kTakeMs;
    };
    sort_memory::TakeCliffWatch cliff;
    size_t taken = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (i % sort_memory::kLookEvery == 0u) {
            cliff.reset_window();
            if (!exact && late()) {
                if (i >= floor_pages && i * 10u >= n * 9u) {
                    std::fprintf(stderr, "[ds41_pages] weights: %zu of %zu pages, time limit\n", i, n);
                    break;
                }
                need(false, "taking the pages took too long", true);
            }
            if (!exact && i >= floor_pages && i * 10u >= n * 9u) {
                const size_t step_n = std::min(sort_memory::kLookEvery, n - i);
                const uint64_t need_mib = keep_free_mib + (((step_n + later) * kPageBytes + step_n * kHandleBytes) >> 20);
                if (free_now() < need_mib) {
                    std::fprintf(stderr, "[ds41_pages] weights: %zu of %zu pages, free memory limit\n", i, n);
                    break;
                }
            } else {
                room_for(n - i + later, n - i, keep_free_mib);
            }
        }
        const auto t_create = std::chrono::steady_clock::now();
        need(mem.take(kPageBytes), "no memory");
        const double create_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_create).count();
        taken = i + 1u;
        if (!exact && taken < n && cliff.observe(create_ms, taken, n, floor_pages)) {
            std::fprintf(stderr, "[ds41_pages] weights: %zu of %zu pages, compaction cliff (%d slow creates, %.1f ms)\n",
                         taken, n, cliff.slow_calls, cliff.slow_ms);
            break;
        }
        if (!exact && taken < n && create_ms >= sort_memory::TakeCliffWatch::kSlowCreateMs && late()) {
            if (taken >= floor_pages && taken * 10u >= n * 9u) {
                std::fprintf(stderr, "[ds41_pages] weights: %zu of %zu pages, time limit\n", taken, n);
                break;
            }
            need(false, "taking the pages took too long", true);
        }
    }
    std::vector<size_t> at(taken);
    std::iota(at.begin(), at.end(), size_t{0});
    need(mem.map(at), "no mapping");
    std::vector<uint8_t> kind(taken);
    const bool ok = page_sort::sort_pages(mem.base(), taken, kSortMs, kind.data(), &r);
    if (r.broken) mem.abandon(); // the GPU may still read
    need(mem.unmap(), "no way back");
    need(ok, r.why && *r.why ? r.why : "two kinds could not be shown", !r.call_failed);
    return kind;
}

size_t sum(const LayerBytes& b) noexcept { return std::accumulate(b.begin(), b.end(), size_t{0}); }
double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

// One large piece for each stretch of places that nobody reads. Their places go to `at`.
void take_cold(Pages& slab, const std::vector<int>& layer, uint64_t keep_free_mib, std::vector<size_t>& at) {
    for (size_t p = 0, end = 0; p < layer.size(); p = end) {
        end = p + 1u;
        if (layer[p] != kCold) continue;
        while (end < layer.size() && layer[end] == kCold) ++end;
        room_for(end - p, 0u, keep_free_mib);
        need(slab.take((end - p) * kPageBytes), "no memory");
        at.push_back(p);
    }
}

// One piece for each stretch of experts of a layer. As many sorted pages of its kind go back right before, and the driver hands
// out first what came back last. Returns for how many no page of their kind was left.
size_t take_blocks(Pages& slab, const std::vector<int>& layer, Pages& pool, Piles& piles, uint64_t keep_free_mib, std::vector<size_t>& at) {
    size_t other = 0u;
    for (size_t p = 0, end = 0; p < layer.size(); p = end) {
        end = p + 1u;
        if (layer[p] < kBlock) continue;
        while (end < layer.size() && layer[end] == layer[p]) ++end;
        const auto& mine = piles.page[piles.kind_for(layer[p] - kBlock)];
        other += end - p - std::min(end - p, mine.size());
        for (size_t i = p; i < end; ++i) {
            uint32_t page = 0u;
            if (!piles.pick(layer[p] - kBlock, page)) break; // the rest comes from what was free anyway
            need(pool.give_back(page), "no way back");
        }
        room_for(end - p, 0u, keep_free_mib);
        need(slab.take((end - p) * kPageBytes), "no memory");
        at.push_back(p);
    }
    return other;
}

// The weights. Sorts many more pages than it needs, gives each place that decode reads a page of the kind of its layer, keeps
// pages for `later` bytes for take(), and gives the rest back.
void build(Pages& slab, const std::vector<int>& layer, const LayerBytes& later, uint64_t keep_free_mib, int rank, Store& s) {
    const auto     start  = std::chrono::steady_clock::now();
    const uint64_t before = free_now();
    LayerBytes wanted = later;
    size_t     hot = 0u, blocks = 0u;
    for (const int l : layer) if (l != kCold) { wanted[static_cast<size_t>(l % kBlock)] += kPageBytes; ++(l < kBlock ? hot : blocks); }
    const size_t raw  = pages_for(sum(later)), least = hot + raw;
    const size_t rest = layer.size() - hot - blocks + raw; // taken while the stock is still held
    const size_t n    = std::max(least, blocks != 0u ? room(rest + kSparePages, keep_free_mib) : std::min(kPoolPages, room(rest, keep_free_mib)));
    s.stock.reset();
    auto pool = std::make_unique<Pages>(on_this_gpu());
    page_sort::Report          r;
    const std::vector<uint8_t> kind = sorted_pages(*pool, n, least, rest, keep_free_mib, r);
    Piles                      piles(kind, wanted);
    need(piles.enough(wanted), "too few pages of a known kind", true);

    std::vector<size_t>               at;
    std::array<unsigned, kLayers + 1> seen{};
    for (size_t p = 0; p < layer.size(); ++p) {
        uint32_t page = 0u;
        if (layer[p] == kCold || layer[p] >= kBlock) continue;
        need(piles.pick(layer[p], page), "too few pages");
        slab.adopt(*pool, page);
        at.push_back(p);
        seen[static_cast<size_t>(layer[p])] |= kind[page];
    }
    if (blocks != 0u) take_cold(slab, layer, keep_free_mib, at); // first, so that little of the unsorted memory is left for the blocks
    const size_t          other = take_blocks(slab, layer, *pool, piles, keep_free_mib, at);
    std::array<size_t, 3> keep{};
    for (int l = 0; l < kLayers; ++l) keep[piles.kind_for(l)] += later[static_cast<size_t>(l)];
    size_t stock = 0u, stay[3] = {};
    for (size_t k = 1; k < 3u; ++k) {
        stay[k] = keep[k] == 0u ? 0u : pages_for(keep[k]) + 8u; // a page on the border of two blobs may be of either
        stay[0] += stay[k] - std::min(stay[k], piles.page[k].size()); // rather an unclear page than one of the other kind
    }
    const int mode = blocks && !raw ? postload_mode(std::getenv("DS41_PAGE_KINDS_POSTLOAD")) : 0;
    const auto order = return_order(piles, mode);
    if (mode) std::fprintf(stderr, "[ds41_memory] rank=%d postload=%d draft=%zu spare pages=%zu/%zu unclear=%zu return order=0,%zu,%zu\n",
                           rank, mode, piles.draft, piles.page[1].size(), piles.page[2].size(), piles.page[0].size(), order[1], order[2]);
    for (const size_t k : order) {
        for (; piles.page[k].size() > stay[k]; piles.page[k].pop_back()) need(pool->give_back(piles.page[k].back()), "no way back");
        stock += piles.page[k].size();
    }
    if (blocks == 0u) take_cold(slab, layer, keep_free_mib, at);
    need(slab.map(at), "no mapping");
    uint64_t   after = 0u;
    const bool known = ds41::kv_vmm::read_proc_memavailable_mib_noalloc(after); // only for the log
    std::fprintf(stderr, "[ds41_memory] rank=%d weights: %zu MiB, %zu MiB of it sorted by the kind of the memory page, layers below %d have the first "
                 "kind, %d have both | %zu MiB of experts, for %zu MiB of them no page of their kind was left | %d and %d pages were found, %d unclear, %zu wait for the packed weights | "
                 "about %lld MiB for %zu handles | %.2f s\n", rank,
                 layer.size() * kPageBytes >> 20, hot * kPageBytes >> 20, piles.border, static_cast<int>(std::count(seen.begin(), seen.end(), 3u)),
                 blocks * kPageBytes >> 20, other * kPageBytes >> 20,
                 r.pages[1], r.pages[2], r.pages[0], stock,
                 known ? static_cast<long long>(before - after) - static_cast<long long>((layer.size() + stock) * kPageBytes >> 20) : 0,
                 at.size() + stock, seconds_since(start));
    if (stock == 0u) return;
    s.stock = std::move(pool);
    s.piles = std::move(piles);
}

// Runs `make` on new pages. Null if anything failed.
template <class Make>
std::unique_ptr<Pages> made(Store& s, int rank, bool& declined, const Make& make) {
    const char*            why = "no host memory";
    std::unique_ptr<Pages> mem;
    try {
        s.slabs.reserve(s.slabs.size() + 1u); // room for what comes out
        mem = std::make_unique<Pages>(on_this_gpu());
        make(*mem);
        return mem;
    } catch (const Failed& f) {
        why      = f.why;
        declined = f.declined;
    } catch (const std::exception&) {
    }
    mem.reset();
    std::fprintf(stderr, "[ds41_memory] rank=%d weights: memory pages are not sorted by kind: %s%s\n", rank, why,
                 g_lost.load() ? ", and some of the memory could not be given back" : "");
    return nullptr;
}

} // namespace

Slab alloc(size_t bytes, const std::vector<Span>& spans, const LayerBytes& later, uint64_t keep_free_mib, int rank) {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    Slab out;
    if (g_lost.load()) return {nullptr, true, false, false};
    const uint64_t keep = keep_free_mib + (sum(later) != 0u ? kStartMiB : 0u);
    if (auto slab = made(s, rank, out.declined, [&](Pages& mem) { build(mem, layers_of(bytes, spans), later, keep, rank, s); })) {
        out.p = slab->base();
        s.slabs.push_back(std::move(slab)); // made() has reserved the room
    }
    out.lost = g_lost.load();
    // Is there enough for the caller's cudaMalloc, which does not look? What has just gone back is seen some seconds later.
    uint64_t     free_mib = 0u;
    const size_t mib      = (bytes + sum(later)) >> 20;
    const auto   full     = [&] { return !(ds41::kv_vmm::read_proc_memavailable_mib_noalloc(free_mib) && free_mib >= keep_free_mib + mib); };
    out.full = out.p == nullptr && !out.lost && full();
    for (int i = 0; i < 100 && out.full; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        out.full = full();
    }
    if (out.full) std::fprintf(stderr, "[ds41_memory] rank=%d weights: %zu MiB do not fit, %llu MiB are free\n", rank, mib, static_cast<unsigned long long>(free_mib));
    return out;
}

bool take(int layer, unsigned long long& handle) noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    uint32_t page = 0u;
    if (!s.stock || !s.piles.pick(layer, page)) return false;
    handle = s.stock->hand_over(page);
    return true;
}

// The driver did not take memory back or the GPU did not answer: what is held stays until the process ends.
bool held_well(Store& s) noexcept {
    if (s.held && s.held->result().state == sort_memory::State::kBroken) {
        (void)s.held.release();
        g_lost.store(true);
    }
    return !g_lost.load();
}

void not_given_back() noexcept {
    std::fprintf(stderr, "[ds41_memory] some of the memory of the packed weights could not be given back, it stays until the process ends\n");
    g_lost.store(true);
}

bool give_back_rest() noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    s.stock.reset();
    if (s.held) (void)s.held->end();
    if (held_well(s)) s.held.reset();
    return !g_lost.load();
}

bool hold_free(uint64_t keep_free_mib, int rank) noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    if (g_lost.load()) return false;
    s.from_held     = 0;
    s.one_kind      = false;
    s.declined      = false;
    s.held.reset(new (std::nothrow) sort_memory::SortedMemory);
    if (!s.held) return true;
    using sort_memory::State;
    const sort_memory::Result r = s.held->take(static_cast<size_t>(keep_free_mib) << 20, kSortMs);
    const char* why = r.why; // the sorting knows at least half of the pages or says no. The slots take the unclear ones last
    s.one_kind = r.state == State::kNotNeeded;
    s.declined = *why && r.state != State::kBroken && !r.call_failed;
    std::fprintf(stderr, "[ds41_memory] rank=%d expert slots: %zu MiB of pages %s%s\n", rank, r.pages * kPageBytes >> 20,
                 r.state == State::kNotNeeded ? "are of one kind" : r.state == State::kSorted ? "sorted by kind" : "not sorted by kind: ", why);
    return held_well(s);
}

bool device_malloc(void** p, size_t bytes) noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    if (g_lost.load()) return false;
    // No look at the free memory: the caller has counted it, as without sorting. The slabs take about 1.3 % more than their size,
    // so MemAvailable is lower here than the plan says.
    if (!s.held || s.held->held_bytes() == 0u) return cudaMalloc(p, bytes) == cudaSuccess;
    const int         missed = s.held->not_exchanged();
    const cudaError_t e      = s.held->malloc(p, bytes);
    s.from_held += e == cudaSuccess && s.held->not_exchanged() == missed;
    return held_well(s) && e == cudaSuccess;
}

size_t held_mib() noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    size_t bytes = s.held ? s.held->held_bytes() : 0u;
    if (s.stock) for (const auto& pages : s.piles.page) bytes += pages.size() * kPageBytes;
    return bytes >> 20;
}

bool hold_declined() noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    return s.declined;
}

bool one_kind() noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    return s.one_kind;
}

int sorted_mallocs() noexcept {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    return s.from_held;
}

void release(void* p) {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    const auto it = std::find_if(s.slabs.begin(), s.slabs.end(), [&](const auto& slab) { return p != nullptr && slab->base() == p; });
    if (it == s.slabs.end()) return;
    s.stock.reset(); // of a start that failed before give_back_rest()
    if (!(*it)->close()) std::fprintf(stderr, "[ds41_memory] memory with sorted pages could not be given back\n");
    s.slabs.erase(it);
}

bool log_speed(const std::vector<Span>& parts, int rank, const char* what) {
    constexpr size_t kSets = 9u, kPages = 128u; // the middle one of nine random sets counts
    try {
        size_t first = ~size_t{0}, last = 0u, measured = 0u; // pages, parts
        for (const Span& p : parts) first = std::min(first, p.at / kPageBytes), last = std::max(last, pages_for(p.at + p.bytes));
        std::mt19937          rng(1u);
        std::vector<uint32_t> pages, sets;
        for (const Span& part : parts) {
            pages.clear();
            for (size_t p = pages_for(part.at); (p + 1u) * kPageBytes <= part.at + part.bytes; ++p) pages.push_back(static_cast<uint32_t>(p - first));
            if (pages.size() < kPages) continue;
            ++measured;
            for (size_t s = 0; s < kSets; ++s) {
                std::shuffle(pages.begin(), pages.end(), rng);
                sets.insert(sets.end(), pages.begin(), pages.begin() + kPages);
            }
        }
        std::vector<float> us(measured * kSets);
        bool               ok = measured != 0u;
        if (ok) {
            auto read = std::make_unique<page_sort::GpuReader>(reinterpret_cast<const void*>(first * kPageBytes), last - first);
            ok = (*read)(sets.data(), static_cast<int>(us.size()), static_cast<int>(kPages), us.data());
            read->close();
            ok = ok && read->error() == cudaSuccess && *std::min_element(us.begin(), us.end()) > 0.f;
            if (read->broken()) {
                (void)read.release(); // the GPU may still use it
                g_lost.store(true);
            }
        }
        if (!ok) {
            std::fprintf(stderr, "[ds41_memory] rank=%d %s: the speed of the memory could not be measured\n", rank, what);
            return !g_lost.load();
        }
        double total = 0.0, slowest = 1e9, fastest = 0.0;
        for (auto at = us.begin(); at != us.end(); at += kSets) {
            std::nth_element(at, at + kSets / 2u, at + kSets);
            const double v = static_cast<double>(kPages * kPageBytes) / at[kSets / 2u] * 1e-3;
            total += v, slowest = std::min(slowest, v), fastest = std::max(fastest, v);
        }
        std::fprintf(stderr, "[ds41_memory] rank=%d %s: random pages of one part read together at %.1f GB/s, %.1f in the slowest of %zu parts, %.1f in the fastest\n",
                     rank, what, total / static_cast<double>(measured), slowest, measured, fastest);
    } catch (const std::exception&) { // no host memory: it is only a log line
    }
    return !g_lost.load();
}

bool log_speed(const void* from, size_t bytes, int rank, const char* what) {
    const size_t      part = std::max<size_t>(256u, bytes / kPageBytes / 24u) * kPageBytes;
    std::vector<Span> parts;
    for (size_t at = 0; at + part <= bytes; at += part) parts.push_back({reinterpret_cast<size_t>(from) + at, part, kCold});
    return log_speed(parts, rank, what);
}

void   fail_after(int steps) { g_steps_left.store(steps); }
void   fail_unmap() { g_fail_unmap.store(true); }
bool   failed() { return g_steps_left.load() < 0 && !g_fail_unmap.load(); }
size_t slabs_held() {
    Store& s = store();
    const std::lock_guard<std::mutex> hold(s.lock);
    return s.slabs.size();
}

} // namespace ds41::page_kinds
