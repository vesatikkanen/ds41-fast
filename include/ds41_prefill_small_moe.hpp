#pragma once

// ============================================================================
// include/ds41_prefill_small_moe.hpp — Pure P5 Decoupled Small-Expert W1/W3
//   TMA Bucket Queue Policy (M = 1024..2560)
//
// Strictly 0-ULP / BINV=1 lossless, zero new env flags, zero extra VRAM, zero
// StartupAgreement or collective changes, and zero s_aux_ shared-expert overlap.
// Pure C++17 host+device policy header (no CUDA dependency) so host unit tests
// and ASan/UBSan verify every gate and partition invariant directly.
//
//   P5 (Decoupled Small-Expert W1/W3 Bucket Queues for M = 1024..2560):
//     Enables P24D TMA sized W1/W3 queues (<=16 P13C, 17..32 M32 TMA,
//     33..64 M64 TMA, 65+ M96 TMA) with `whole_small_only = true` for medium
//     prefill passes M in [1024, 2560] — covering 2K cold prefill (M=2048),
//     L20_CKPT resume (M=2400..2519), and 8K/32K/128K L20..L38 decoder-cone
//     layers (M=1024..2541) — while keeping P24A M128 W2 untouched and never
//     firing on C=64 short prefills (M < 1024) or s_aux_ concurrent overlap.
//     With `whole_small_only = true`, multi-tile experts (`rows > 96`) stay
//     whole in the M96 queue instead of splitting their tail into M32/M64 and
//     streaming W1/W3 weights twice across two launches.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_w2_reuse_policy.hpp"

#include <cstdint>

namespace ds41::prefill_small_moe {

inline constexpr int kSmallW1W3MinM = 1024;
inline constexpr int kSmallW1W3MaxM = 2560;

// Pure P5 eligibility: strictly prefill passes in [1024, 2560] (never C=64
// short prefills M < 1024, never decode, never Wide-Verify / NVMe offload).
inline constexpr bool small_expert_sized_w1w3_eligible(
    int M,
    int layer_id,
    bool forward_is_prefill,
    bool force_prefill_kernels,
    bool sp_active,
    bool nvme_offload_active,
    bool wide_tx_active
) noexcept {
    const bool is_prefill_pass = forward_is_prefill || force_prefill_kernels || sp_active;
    return is_prefill_pass &&
           !nvme_offload_active &&
           !wide_tx_active &&
           (layer_id >= 0 && layer_id < ds41::kNumLayers) &&
           (M >= kSmallW1W3MinM && M <= kSmallW1W3MaxM);
}

// Keep multi-tile experts (`rows > 96`) whole in M96 whenever either Pure P5
// (M = 1024..2560 prefill, including L20..L38 decoder-cone layers) or
// Wide-Verify (M = 193..1024) activates sized TMA W1/W3 queues on standard
// TP4 width (`!hybrid_768`).
inline constexpr bool use_whole_small_w1w3(
    bool pure_p5,
    bool wide_sized_a4,
    bool hybrid_768
) noexcept {
    return (pure_p5 || wide_sized_a4) && !hybrid_768;
}

enum class SmallExpertBucket : uint8_t {
    kEmpty = 0,
    kP13c  = 1,
    kM32   = 2,
    kM64   = 3,
    kM96   = 4,
};

// Exact single-expert W1/W3 bucket classifier matching `CsrWork96T` when
// `whole_small_only == true`:
//   - rows <= 0                    -> kEmpty
//   - rows <= p13_rows(cutoff)     -> kP13c (mapped 16-row decode kernel)
//   - rows <= m32_rows(cutoff)     -> kM32  (whole expert in 32-row TMA queue)
//   - rows <= 64                   -> kM64  (whole expert in 64-row TMA queue)
//   - rows >= 65                   -> kM96  (whole expert in 96-row TMA queue,
//                                            never splitting rows > 96 tails!)
inline constexpr SmallExpertBucket classify_small_expert_w1w3_bucket(
    int rows,
    int sparse_cutoff,
    bool whole_small_only = true
) noexcept {
    if (rows <= 0) return SmallExpertBucket::kEmpty;
    if (rows <= ds41::p37b::p13_rows(sparse_cutoff)) return SmallExpertBucket::kP13c;
    const int shape = (whole_small_only && rows > 96)
        ? 96
        : ds41::p37b::tail_tile(rows, sparse_cutoff);
    if (shape == 32) return SmallExpertBucket::kM32;
    if (shape == 64) return SmallExpertBucket::kM64;
    return SmallExpertBucket::kM96;
}

// Exact upper bound on M96 work-item blocks when `whole_small_only == true`.
// Every expert routed to M96 has either:
//   - 1 tile for rows in [65, 96]          => tiles / rows <= 1 / 65
//   - t >= 2 tiles for rows >= 96*(t-1)+1  => tiles / rows <= 2 / 97 (max at t=2, rows=97)
// Hence sum(M96 tiles) <= floor(2 * M * kTopK / 97) across all distributions and cutoffs.
inline constexpr int small_expert_m96_blocks_bound(
    int M,
    int n_tiles,
    int limit
) noexcept {
    if (M <= 0 || n_tiles <= 0 || limit <= 0) return 0;
    const int blocks = (2 * M * ds41::kTopK / 97) * n_tiles;
    return (blocks < limit) ? blocks : limit;
}

} // namespace ds41::prefill_small_moe
