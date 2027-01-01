#pragma once
// ============================================================================
// include/ds41_prefill_router_schedule.hpp — Host/device scheduling policy &
//   geometry for standalone BF16 router GEMM (N=384, K=5120, 0-ULP exact).
//
//   Live GB10 (CUDA 13.5, 48 SMs, 0 diffs / 0 spills / 71 regs / 8 KiB SMEM):
//     - M=17..192 (kShort16x16): 23.69..58.74 us vs 70.53..73.84 us (1.26x-2.99x)
//     - M>=193    (kUnroll2_64x128): 70.74 us vs 73.70 us at M=256 (crossover ~224)
//   Covers both prefill (including SP decoder cone) and standalone decode /
//   wide-verify / CUDA Graph capture (M=49..192 via 08_linear_bf16.cuh and
//   26_moe.cuh, leaving P17E co-scheduled router+shared untouched for M=1..48).
//
//   - GO 1 (kShort16x16, 17 <= M <= 192): 16x16x64 single-warp/CTA schedule
//     (48..288 CTAs across 48 GB10 SMs, 8,192 B double-buffered SMEM/CTA).
//     Tile selection inspired by tu95/sparking (fc518ecc, MIT), adapted
//     there from blaesus/dsgx10 by Andy Shu (MIT, Copyright (c) 2026 Andy Shu).
//   - GO 2 (kUnroll2_64x128, M >= 193): 2x stage-unrolled 64x128x64 K-loop
//     (40 compile-time-stage pairs, preserving the exact 320-MMA chain).
//     Loop unrolling inspired by MiaAI-Lab, DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks
//     (a8a18b13, MIT, Copyright (c) 2026 Andy Shu).
//
// Independent ds41-fast scheduling implementation; zero new user env flags;
// strictly 0-ULP bit-exact with rt_prefill_bf16_64x128_k64_opt_kernel<false,2>.
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define DS41_PRS_HD __host__ __device__ __forceinline__
#else
#define DS41_PRS_HD inline
#endif

namespace ds41::prefill_router_schedule {

enum class RouterBf16Schedule : uint8_t {
    kBaseline64x128 = 0, // Existing 64x128x64 256T 2-CTA/SM kernel (M <= 16 or non-router shape)
    kShort16x16     = 1, // 16x16x64 32T (1 warp/CTA), 8 KiB SMEM, 17 <= M <= 192
    kUnroll2_64x128 = 2, // 64x128x64 256T 2-CTA/SM with 2x stage-unrolled K-loop, M >= 193
};

inline constexpr int kShort16MinM    = 17;
inline constexpr int kShort16MaxM    = 192;
inline constexpr int kUnroll2MinM    = 193;
inline constexpr int kShort16BM      = 16;
inline constexpr int kShort16BN      = 16;
inline constexpr int kRouterBK       = 64;
inline constexpr int kRouterN        = kNumRoutedExperts; // 384
inline constexpr int kRouterK        = kHiddenSize;       // 5120
inline constexpr int kShort16Threads = 32;
inline constexpr int kShort16Stages  = 2;
inline constexpr int kShort16RowU4   = kRouterBK / 8; // 8 uint4 (128 B = 64 BF16) per row
inline constexpr size_t kShort16SmemBytes =
    static_cast<size_t>(kShort16Stages) *
    (static_cast<size_t>(kShort16BM) + static_cast<size_t>(kShort16BN)) *
    static_cast<size_t>(kShort16RowU4) * 16u;

static_assert(kRouterN == 384 && (kRouterN % kShort16BN) == 0);
static_assert(kRouterK == 5120 && (kRouterK % (2 * kRouterBK)) == 0);
static_assert(kShort16SmemBytes == 8192u);
static_assert(kUnroll2MinM == kShort16MaxM + 1);

struct Grid2D {
    int x = 0;
    int y = 0;
};

DS41_PRS_HD constexpr RouterBf16Schedule select_router_bf16_schedule(
    int M, int N, int K, bool enabled = true
) noexcept {
    if (!enabled || M <= 0 || N != kRouterN || K != kRouterK) {
        return RouterBf16Schedule::kBaseline64x128;
    }
    if (M >= kShort16MinM && M <= kShort16MaxM) {
        return RouterBf16Schedule::kShort16x16;
    }
    if (M >= kUnroll2MinM) {
        return RouterBf16Schedule::kUnroll2_64x128;
    }
    return RouterBf16Schedule::kBaseline64x128;
}

DS41_PRS_HD constexpr Grid2D short16_grid(int M, int N) noexcept {
    return Grid2D{(N + kShort16BN - 1) / kShort16BN, (M + kShort16BM - 1) / kShort16BM};
}

DS41_PRS_HD constexpr Grid2D baseline64x128_grid(int M, int N) noexcept {
    return Grid2D{(N + 127) / 128, (M + 63) / 64};
}

} // namespace ds41::prefill_router_schedule
