#pragma once
// ============================================================================
// Everything a layer reads in memory pages of one kind (DS41_PAGE_KINDS)
//
// The 2 MiB pages of a GB10 are of two kinds, about half each, probably the two ranks of its memory chips. Pages of one
// kind read together arrive at 257 to 259 GB/s, both kinds mixed at 234. The driver hands them out as they come, after
// some days mixed everywhere. src/ds41_page_kinds.cu takes the pages that decode steps read one by one, finds the kind of
// each and maps them so that each layer has one kind. The addresses stay contiguous, only physical pages change places, no
// byte of a weight does. The rest of a slab comes in large pieces: a handle of 2 MiB costs about 58 KiB of kernel memory.
//
// This part has no CUDA in it: which layer gets which kind.
// ============================================================================
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ds41::page_kinds {

inline constexpr size_t kPageBytes = size_t{2} << 20;
inline constexpr int    kLayers    = 40;
inline constexpr int    kDraft     = kLayers; // the draft model and the LM head
inline constexpr int    kCold      = -1;      // not read by decode, or not worth a handle for each page
inline constexpr int    kBlock     = 64;      // added to a layer: its experts, one handle for a whole stretch of them

inline constexpr size_t kHandleBytes = size_t{64} << 10; // kernel memory for one page with its own handle, 58 KiB measured
// So many pages are sorted for the weights, 40 GiB. Linux may hand out long stretches of one kind, few pages can all be equal.
inline constexpr size_t kPoolPages = 20480u;
// With the experts in the slab all free memory is sorted, but this much less, 1 GiB.
inline constexpr size_t kSparePages = 512u;
// Pages that wait for take() are held while the start takes the head, the first context memory and its buffers, about 6.5 GiB.
// So they are taken only if this much more is free. The expert slots behind them need far more anyway.
inline constexpr uint64_t kStartMiB = 8192u;

// DS41_PAGE_KINDS. 2: the dense weights and the matrices of the draft model. 1, the default: the
// experts of each layer, too, which are slots with one and two nodes and in the slab of the weights with more. 0: off.
// While it is on, the log also tells how fast the memory of the weights and experts reads.
struct Switch {
    int value = -1;
    bool weights() const noexcept { return value == 1 || value == 2; }
    bool experts() const noexcept { return value == 1; }
};
inline Switch switch_of(const char* env, int /*world_size*/) noexcept {
    return {env && env[0] ? std::atoi(env) : 1};
}
inline Switch switch_from_env(int world_size) noexcept { return switch_of(std::getenv("DS41_PAGE_KINDS"), world_size); }

// A part of a slab that decode steps read together.
struct Span {
    size_t at    = 0u;
    size_t bytes = 0u;
    int    layer = kCold; // or kDraft, or either with kBlock
};

inline size_t pages_for(size_t bytes) noexcept { return (bytes + kPageBytes - 1u) / kPageBytes; }

// For each page of the slab the layer that has the most bytes in it. The spans do not overlap.
inline std::vector<int> layers_of(size_t slab_bytes, std::vector<Span> spans) {
    std::vector<int> out(pages_for(slab_bytes), kCold);
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.at < b.at; });
    std::vector<std::pair<int, size_t>> in_page; // layer, bytes
    size_t page = 0u;
    const auto finish = [&] {
        const auto most = std::max_element(in_page.begin(), in_page.end(), [](auto& a, auto& b) { return a.second < b.second; });
        if (most != in_page.end()) out[page] = most->first;
        in_page.clear();
    };
    for (const Span& s : spans) {
        if (s.layer < 0 || s.layer % kBlock > kDraft || s.layer > kBlock + kDraft) continue;
        const size_t end = std::min(s.at + s.bytes, slab_bytes);
        for (size_t at = s.at; at < end;) {
            const size_t p = at / kPageBytes, n = std::min(end, (p + 1u) * kPageBytes) - at;
            if (p != page) { finish(); page = p; }
            const auto same = std::find_if(in_page.begin(), in_page.end(), [&](auto& x) { return x.first == s.layer; });
            if (same != in_page.end()) same->second += n; else in_page.push_back({s.layer, n});
            at += n;
        }
    }
    finish();
    return out;
}

using LayerBytes = std::array<size_t, kLayers + 1>; // the last one: kDraft

// The first layer that takes kind 2, if layers below it take kind 1. The middle, unless there is too little of one kind for its
// half: then as near to the middle as it fits, or by the share of the kinds, with one layer on both.
inline int border_of(const LayerBytes& wanted, size_t kind1, size_t kind2) noexcept {
    std::array<size_t, kLayers + 1> below{};
    for (size_t l = 0; l < static_cast<size_t>(kLayers); ++l) below[l + 1u] = below[l] + wanted[l];
    const size_t all = below[kLayers];
    for (int away = 0; away <= kLayers / 2; ++away) {
        for (const int l : {kLayers / 2 - away, kLayers / 2 + away}) {
            if (below[static_cast<size_t>(l)] <= kind1 && all - below[static_cast<size_t>(l)] <= kind2) return l;
        }
    }
    int l = 0;
    while (l < kLayers && below[static_cast<size_t>(l) + 1u] <= kind1) ++l;
    return l;
}

// Sorted pages and who gets them: the layers below `border` kind 1, the others kind 2, the draft model what has more left.
struct Piles {
    std::array<std::vector<uint32_t>, 3> page; // numbers of the pages, by kind, 0: unclear
    int    border = 0;
    size_t draft  = 1u;

    Piles() = default;
    Piles(const std::vector<uint8_t>& kind, const LayerBytes& wanted) {
        for (size_t i = kind.size(); i-- > 0u;) page[kind[i]].push_back(static_cast<uint32_t>(i));
        border = border_of(wanted, page[1].size() * kPageBytes, page[2].size() * kPageBytes);
        size_t need[3] = {};
        for (int l = 0; l < kLayers; ++l) need[kind_for(l)] += wanted[static_cast<size_t>(l)];
        draft = page[1].size() * kPageBytes + need[2] >= page[2].size() * kPageBytes + need[1] ? 1u : 2u;
    }
    // How many places get no page of their kind.
    size_t missing(const LayerBytes& wanted) const noexcept {
        size_t need[3] = {}, out = 0u;
        for (int l = 0; l <= kDraft; ++l) need[kind_for(l)] += wanted[static_cast<size_t>(l)];
        for (const size_t k : {size_t{1}, size_t{2}}) out += pages_for(need[k]) - std::min(pages_for(need[k]), page[k].size());
        return out;
    }
    // Is that worth sorting? Yes if at most 2 % of the pages are unclear, or if at most 2 % of the places get no page of their
    // kind. Some machines leave 5 % unclear, but have far more pages than places.
    bool enough(const LayerBytes& wanted) const noexcept {
        size_t places = 0u;
        for (const size_t bytes : wanted) places += bytes;
        return page[0].size() * 50u <= page[0].size() + page[1].size() + page[2].size() || missing(wanted) * 50u <= pages_for(places);
    }
    size_t kind_for(int layer) const noexcept { return layer == kDraft ? draft : layer < border ? 1u : 2u; }
    // A page of the kind of this layer, else an unclear one, else the other kind. False: none is left.
    bool pick(int layer, uint32_t& out) noexcept {
        const size_t want = kind_for(layer);
        for (const size_t k : {want, size_t{0}, 3u - want}) {
            if (page[k].empty()) continue;
            out = page[k].back();
            page[k].pop_back();
            return true;
        }
        return false;
    }
};

// Experts in the slab: the next cudaMalloc calls tend to get the last pages back first.
// Put the draft kind there if it does not shorten the run. 2 logs the old order.
inline int postload_mode(const char* v) noexcept {
    return v && *v && !v[1] && (*v == '1' || *v == '2') ? *v - '0' : 0;
}
inline std::array<size_t, 3> return_order(const Piles& p, int mode) noexcept {
    if (mode == 1 && p.draft == 1u && !p.page[2].empty() && p.page[1].size() >= p.page[2].size()) return {0, 2, 1};
    return {0, 1, 2};
}

// ---- src/ds41_page_kinds.cu ----

struct Slab {
    void* p    = nullptr; // null: take cudaMalloc
    bool  lost = false;   // memory could not be given back, now or before: do not start
    bool  full = false;   // and there is too little free memory for cudaMalloc: do not start
    bool  declined = false; // no call failed: the kinds could not be shown, or sorting needs more free memory
};

// `bytes` of device memory at one address range, mapped so that each layer of `spans` has pages of one kind. Leaves at least
// keep_free_mib of the memory free, or takes nothing. The memory goes back with release(). Sorted pages for `later` bytes stay
// for take(). As many bytes more have to fit, because the raw weights of these pages wait in host memory.
Slab alloc(size_t bytes, const std::vector<Span>& spans, const LayerBytes& later, uint64_t keep_free_mib, int rank);
void release(void* p);

// One page of 2 MiB for this layer, a CUmemGenericAllocationHandle that the caller gives back with cuMemRelease().
bool take(int layer, unsigned long long& handle) noexcept;
// Gives back what nobody took, as release() does. False: some memory could not be given back, do not start.
bool give_back_rest() noexcept;
// Pages from take() or beside them could not be given back: no start any more in this process.
void not_given_back() noexcept;

// For the large slabs of the expert slots, which one handle for each page would cost 3 % of their memory. hold_free() takes the
// free memory but keep_free_mib, sorts it and holds it until give_back_rest(). Meanwhile each device_malloc() gives back just as
// many pages of one kind and calls cudaMalloc at once, which gets them again (ds41_sort_memory.cuh). If the memory is not
// sorted, device_malloc() is a plain cudaMalloc. The GPU has to be idle, and no other thread may take device memory. False: do
// not start.
bool hold_free(uint64_t keep_free_mib, int rank) noexcept;
// False: the driver has no memory, or do not start. How much stays free is for the caller to count.
bool device_malloc(void** p, size_t bytes) noexcept;
int  sorted_mallocs() noexcept; // since hold_free(): how many came right after enough pages of one kind went back
bool one_kind() noexcept;       // hold_free() found practically no pages of the other kind and holds nothing
bool hold_declined() noexcept;  // hold_free() holds nothing for another reason, and no call failed
size_t held_mib() noexcept;     // what waits for take() or device_malloc()

// Logs how fast random pages of each part read together: Span::at is an address here. 258 GB/s: one kind, 235: both. False: the
// GPU does not answer, do not start.
bool log_speed(const std::vector<Span>& parts, int rank, const char* what);
// The same for each 512 MiB of a long range, or for 24 parts of it if it is longer than 12 GiB.
bool log_speed(const void* from, size_t bytes, int rank, const char* what);

// For tests: the next `steps` calls that take or map memory work, then one fails. Negative: none fails.
void   fail_after(int steps);
void   fail_unmap(); // the next one
bool   failed();     // what the last of these two has asked for
size_t slabs_held();

} // namespace ds41::page_kinds
