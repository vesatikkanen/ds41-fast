#pragma once

// ============================================================================
// include/ds41_dspark_tile.hpp — Whole-Slot Tiled DSpark Drafting (`2x64`)
//
// Splits a logical `B = 65..128` draft batch into ordered `<= 64`-slot DSpark
// tiles so each tile stays inside the verified 64-slot fast-body envelope
// (`<= 192` rows at `blk = 3`, `<= 512` draft tokens total) while preserving:
//   - per-slot seeds, depth flags, sampling params, scales, and p19c/p25b tables
//   - exact exclusive prefix offsets (`row_offset = tile.offset * K`) for tokens,
//     confidences, Top-16 pi_1 metadata, p19c step outputs, and saved logits
//   - zero resampling, zero double advancement, and immediate fail-closed abort
//     if any tile fails
//   - zero overhead / single pass when `B <= tile_cap` (including all `B <= 64`)
//
// Zero CUDA dependencies so host unit tests can verify exact tiling parity.
// ============================================================================

#include "ds41_config.h"
#include "ds41_kv_layout.hpp"
#include "ds41_predraft_compact.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ds41::dspark_tile {

struct TileRange {
    int offset     = 0; // first slot index in [0, total_b)
    int count      = 0; // number of slots in this tile, in [1, kMaxActiveRequests]
    int row_offset = 0; // exclusive prefix row offset = offset * K
};

struct TilePlan {
    int num_tiles = 0;
    int total_b   = 0;
    int k         = 0;
    int tile_cap  = 0;
    std::array<TileRange, static_cast<size_t>(ds41::kMaxSlots)> tiles{};

    bool valid() const noexcept {
        if (num_tiles <= 0 || num_tiles > ds41::kMaxSlots) return false;
        if (total_b <= 0 || total_b > ds41::kMaxSlots) return false;
        if (k <= 0 || k > ds41::kv_layout::kMaxSpecK) return false;
        if (tile_cap <= 0 || tile_cap > ds41::kMaxActiveRequests) return false;
        int acc = 0;
        for (int t = 0; t < num_tiles; ++t) {
            const auto& r = tiles[static_cast<size_t>(t)];
            if (r.offset != acc || r.count <= 0 || r.count > tile_cap || r.row_offset != acc * k) {
                return false;
            }
            acc += r.count;
        }
        return acc == total_b;
    }

    bool is_tiled() const noexcept { return num_tiles > 1; }
};

// Computes the largest safe whole-slot tile size (clamped to [1, kMaxActiveRequests])
// respecting active capacity, fast-body row budget (`body_row_cap / blk`), optional
// saved-logits row budget (`saved_logits_cap / k`), and optional slice row budget.
inline constexpr int compute_tile_cap(
    int active_cap,
    int body_row_cap,
    int blk,
    bool save_logits,
    int saved_logits_cap,
    int k,
    int slice_row_cap = 0
) noexcept {
    int cap = ds41::kMaxActiveRequests;
    if (active_cap > 0 && active_cap < cap) cap = active_cap;
    if (body_row_cap > 0 && blk > 0) {
        const int by_body = body_row_cap / blk;
        if (by_body < cap) cap = by_body;
    }
    if (save_logits && saved_logits_cap > 0 && k > 0) {
        const int by_logits = saved_logits_cap / k;
        if (by_logits < cap) cap = by_logits;
    }
    if (slice_row_cap > 0 && blk > 0) {
        const int by_slice = slice_row_cap / blk;
        if (by_slice < cap) cap = by_slice;
    }
    return (cap < 1) ? 1 : cap;
}

// Conservative regular whole-slot tile cap keeping every physical DSpark tile
// strictly inside the 192-row optimized fast-body envelope with 0 extra GPU VRAM:
//   blk <= 3 -> 64 lanes (<= 128 rows @ b=2, <= 192 rows @ b=3)
//   blk == 5 -> 32 lanes (<= 160 rows <= 192)
//   blk == 7 -> 24 lanes (<= 168 rows <= 192)
//   other    -> floor(192 / blk) clamped to [1, 64]
inline constexpr int fast_body_tile_cap(int blk) noexcept {
    if (blk <= 3) return ds41::kMaxActiveRequests;
    if (blk == 5) return 32;
    if (blk == 7) return 24;
    return compute_tile_cap(ds41::kMaxActiveRequests, ds41::kMaxVerifyRows, blk, false, 0, blk);
}

// Canonical Rank-0 + worker tile cap resolver so every rank executes the exact
// same whole-slot tile decomposition for any (B, K, physical_blk_override).
inline int resolve_dispatch_tile_cap(
    int B,
    int K,
    bool use_causal_refiner,
    int c16_blk,
    int max_batch_tokens,
    bool binv_exact_bv_step,
    bool wide_step,
    int physical_blk_override = 0
) noexcept {
    if (B <= 0 || K <= 0) return ds41::kMaxActiveRequests;
    const int eff_override = binv_exact_bv_step ? 0 : physical_blk_override;
    const int probe_b = std::min(B, ds41::kMaxActiveRequests);
    const int step_chats = wide_step
        ? std::max(probe_b, ds41::predraft_p27d::kC16ShortBlkMinBatch)
        : probe_b;
    const int short_blk = ds41::predraft_p27d::resolve_c16_short_blk(
        step_chats, c16_blk, binv_exact_bv_step);
    const int blk = ds41::predraft_p27d::resolve_dspark_body_blk(
        probe_b, K, use_causal_refiner, short_blk, max_batch_tokens, wide_step, eff_override);
    return fast_body_tile_cap(blk);
}

// Plans ordered contiguous whole-slot tiles covering [0, total_b).
inline TilePlan plan_tiles(int total_b, int k, int tile_cap) noexcept {
    TilePlan plan{};
    if (total_b <= 0 || total_b > ds41::kMaxSlots ||
        k <= 0 || k > ds41::kv_layout::kMaxSpecK ||
        tile_cap <= 0) {
        return plan;
    }
    const int eff_cap = (tile_cap > ds41::kMaxActiveRequests) ? ds41::kMaxActiveRequests : tile_cap;
    plan.total_b = total_b;
    plan.k = k;
    plan.tile_cap = eff_cap;
    int off = 0;
    while (off < total_b) {
        const int cnt = std::min(eff_cap, total_b - off);
        plan.tiles[static_cast<size_t>(plan.num_tiles++)] = TileRange{off, cnt, off * k};
        off += cnt;
    }
    return plan;
}

// Scatters a contiguous per-tile buffer `[count, stride]` into `[total_b, stride]`
// at slot offset `offset` (element offset `offset * stride`).
template <typename T>
inline void scatter_tile_slice(T* dst, int offset, int count, int stride, const T* src) noexcept {
    if (!dst || !src || offset < 0 || count <= 0 || stride <= 0) return;
    const size_t dst_off = static_cast<size_t>(offset) * static_cast<size_t>(stride);
    const size_t elems = static_cast<size_t>(count) * static_cast<size_t>(stride);
    std::memcpy(dst + dst_off, src, elems * sizeof(T));
}

// Executes `exec_tile(const TileRange&)` in strict tile order with immediate fail-closed
// abort on any failure (subsequent tiles are never executed).
template <typename TileExecFn>
inline bool run_tiled_draft(const TilePlan& plan, TileExecFn&& exec_tile) {
    if (!plan.valid()) return false;
    for (int t = 0; t < plan.num_tiles; ++t) {
        if (!exec_tile(plan.tiles[static_cast<size_t>(t)])) {
            return false;
        }
    }
    return true;
}

} // namespace ds41::dspark_tile
