#pragma once
// ds41_kv_make_room.hpp: frees RAM on an idle server by dropping parked prompts.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ds41::kv_vmm {

enum class MakeRoom { kFatal, kShort, kEnough };

// The KV slabs that a request may map before its image: one, the headroom, and those for its own pages if they are known.
inline uint64_t spare_slabs(int headroom_slabs, int own_pages, int slab_pages) noexcept {
    return static_cast<uint64_t>(headroom_slabs) + 1u + (static_cast<uint64_t>(own_pages) + slab_pages - 1u) / slab_pages;
}

// Rank 0, no request active. Unmaps empty KV slabs, then drops parked prompts one by one, least recently used first,
// until `need_mib` + `spare_mib` of RAM are free. The spare is for KV that the request maps itself.
// When `extra_reclaimable_mib` > 0 (post-KV fallback such as opt-in Engram trim):
//   - If KV alone (`mib + reclaimable_mib >= need_mib`) covers `need_mib`, runs the normal KV loop so the
//     one-shot fallback is not burned unnecessarily.
//   - If KV alone cannot cover `need_mib` but `extra_reclaimable_mib` alone can (`mib + extra >= need_mib`),
//     returns kShort immediately with zero evictions so the caller trims the fallback while keeping parked prompts.
//   - If only KV + fallback combined can cover `need_mib`, evicts only until `mib + extra_reclaimable_mib >= need_mib`
//     (leaving the remaining deficit to the fallback and avoiding needless evictions).
//   - Drops nothing when even `mib + reclaimable_mib + extra_reclaimable_mib < need_mib`.
//   avail(uint64_t&) -> bool   reads MemAvailable; false: unknown
//   shrink() -> bool           unmaps the empty slabs on all ranks; false: fatal
//   evict_lru() -> int         1: dropped one parked prompt, 0: none left, -1: fatal
// kEnough: `need_mib` are free.
template <typename AvailFn, typename ShrinkFn, typename EvictFn>
MakeRoom make_room_idle(uint64_t need_mib, uint64_t spare_mib, uint64_t reclaimable_mib,
                        AvailFn&& avail, ShrinkFn&& shrink, EvictFn&& evict_lru,
                        uint64_t extra_reclaimable_mib = 0u) {
    uint64_t mib = 0u;
    if (!avail(mib)) return MakeRoom::kShort;
    auto sat_add = [](uint64_t a, uint64_t b) noexcept {
        return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    const bool kv_alone_enough = sat_add(mib, reclaimable_mib) >= need_mib;
    if (!kv_alone_enough) {
        if (extra_reclaimable_mib == 0u) return MakeRoom::kShort;
        if (sat_add(mib, extra_reclaimable_mib) >= need_mib) return MakeRoom::kShort; // let fallback cover without evicting KV
        if (sat_add(sat_add(mib, reclaimable_mib), extra_reclaimable_mib) < need_mib) return MakeRoom::kShort;
    }
    const uint64_t stop_mib = kv_alone_enough
        ? sat_add(need_mib, spare_mib)
        : (need_mib > extra_reclaimable_mib ? (need_mib - extra_reclaimable_mib) : 0u);
    while (mib < stop_mib) {
        if (!shrink()) return MakeRoom::kFatal;
        if (!avail(mib)) return MakeRoom::kShort;
        if (mib >= stop_mib) break;
        const int evicted = evict_lru();
        if (evicted < 0) return MakeRoom::kFatal;
        if (evicted == 0) break;
    }
    return mib >= need_mib ? MakeRoom::kEnough : MakeRoom::kShort;
}

// Rank-0 idle fallback after KV make-room returned kShort (or only one KV slab remained):
// reads current MemAvailable, computes gap = need_mib - before_mib, invokes `trim(gap_bytes)`
// only when gap > 0, and requires a fresh post-trim MemAvailable sample >= need_mib to return kEnough.
template <typename AvailFn, typename TrimFn>
MakeRoom try_engram_trim_fallback(
    uint64_t need_mib,
    AvailFn&& avail,
    TrimFn&& trim,
    uint64_t* out_before_mib = nullptr,
    uint64_t* out_after_mib = nullptr
) {
    if (need_mib == 0u) return MakeRoom::kShort;
    uint64_t before_mib = 0u;
    if (!avail(before_mib)) return MakeRoom::kShort;
    if (out_before_mib) *out_before_mib = before_mib;
    if (before_mib >= need_mib) {
        if (out_after_mib) *out_after_mib = before_mib;
        return MakeRoom::kEnough;
    }
    const uint64_t gap_mib = need_mib - before_mib;
    if (gap_mib > (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) >> 20u)) return MakeRoom::kShort;
    const size_t gap_bytes = static_cast<size_t>(gap_mib) << 20u;
    if (!trim(gap_bytes)) return MakeRoom::kShort;
    uint64_t after_mib = 0u;
    if (!avail(after_mib)) return MakeRoom::kShort;
    if (out_after_mib) *out_after_mib = after_mib;
    return after_mib >= need_mib ? MakeRoom::kEnough : MakeRoom::kShort;
}

} // namespace ds41::kv_vmm
