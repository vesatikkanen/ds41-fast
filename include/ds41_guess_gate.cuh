#pragma once

// ============================================================================
// include/ds41_guess_gate.cuh — GPU half of the 4-bit copy of the routers, see `ds41_guess_gate.hpp`
//
//   rt_guess_gate_build_kernel   makes the copy of one layer, once at the start
//   rt_guess_gate_kernel         48 CTAs of 8 experts: scores of up to 16 rows. The last CTA to arrive makes the guess (`LAST`)
// ============================================================================

#include "ds41_guess_gate.hpp"

#ifdef __CUDACC__

#include "ds41_decode_fused.cuh"
#include "ds41_nvme_router_pred.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ds41::guess_gate {

// One thread per scale: CTA = expert, thread = group of 32 columns. `words` is zero before.
static __global__ void rt_guess_gate_build_kernel(
    const uint16_t* __restrict__ matrix, const uint16_t* __restrict__ to_norm, const uint16_t* __restrict__ from_norm,
    uint32_t* __restrict__ words, uint16_t* __restrict__ scales
) {
    const int e = static_cast<int>(blockIdx.x), c0 = static_cast<int>(threadIdx.x) * kScaleCols;
    const Group    weight{matrix + static_cast<size_t>(e) * kHiddenSize, to_norm, from_norm, c0};
    const uint16_t b = best_scale(weight);
    scales[scale_at(e, c0)] = b;
    for (int j = 0; j < kScaleCols; ++j) {
        atomicOr(words + word_at(e, c0 + j), static_cast<uint32_t>(nibble(weight(j), bf16_up(b)) + 8) << (4 * (e % kExperts)));
    }
}

inline cudaError_t launch_build(const void* matrix, const void* to_norm, const void* from_norm, uint8_t* layer, cudaStream_t stream) {
    const cudaError_t err = cudaMemsetAsync(layer, 0, kLayerBytes, stream);
    if (err != cudaSuccess) return err;
    rt_guess_gate_build_kernel<<<kNumRoutedExperts, kScales, 0, stream>>>(
        static_cast<const uint16_t*>(matrix), static_cast<const uint16_t*>(to_norm), static_cast<const uint16_t*>(from_norm),
        reinterpret_cast<uint32_t*>(layer), reinterpret_cast<uint16_t*>(layer + kWordBytes));
    return cudaPeekAtLastError();
}

inline constexpr int kThreads = 128, kRowsAtOnce = 4;
inline constexpr int kColsAtOnce = 8;                                       // of a thread: 16 bytes of the state, 32 of the weights
inline constexpr int kTurns = kHiddenSize / (kThreads * kColsAtOnce);       // 5
static_assert(kTurns * kThreads * kColsAtOnce == kHiddenSize && kRowsAtOnce * kExperts == 32);

// The weight as a float: bits 19..22 of 1.0 take the four bits, which makes 1 + v / 16, and one FMA turns that into
// (v - 8) * scale without rounding, because `scale16` = 16 * scale has 8 significant bits.
template <int EXPERT>
__device__ __forceinline__ float weight_from(uint32_t word, float scale16) {
    constexpr int kShift = 19 - 4 * EXPERT;
    uint32_t bits;
    if constexpr (kShift >= 0) bits = word << kShift;
    else bits = word >> -kShift;
    return fmaf(__uint_as_float((bits & 0x00780000u) | 0x3F800000u), scale16, -1.5f * scale16);
}

template <class LAST>
static __global__ __launch_bounds__(kThreads) void rt_guess_gate_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 5120], 16-byte aligned
    const uint32_t* __restrict__ words, const __nv_bfloat16* __restrict__ scales,
    float* __restrict__ raw_scores,      // [M, 384]
    int M, LAST last
) {
    __shared__ uint32_t smem[2 * kNumRoutedExperts]; // sums of the four warps, then what `last` needs
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5, block = static_cast<int>(blockIdx.x);
    const uint4* const w = reinterpret_cast<const uint4*>(words + static_cast<size_t>(block) * kHiddenSize);
    const uint4* const s = reinterpret_cast<const uint4*>(scales) + static_cast<size_t>(block) * kScales;
    const uint4* const x = reinterpret_cast<const uint4*>(X);

    // The weights come from DRAM, and one wait for it is enough: a turn of a thread is one sector of 32 bytes, so a word of
    // each brings all of them to L1. The store never happens, it only keeps the loads.
    uint32_t touched = 0u;
    #pragma unroll
    for (int g = 0; g < kTurns; ++g) {
        const int i = tid + g * kThreads;
        touched |= __ldg(reinterpret_cast<const uint32_t*>(w + 2 * i));
        touched |= __ldg(reinterpret_cast<const uint32_t*>(s + i * kColsAtOnce / kScaleCols));
    }
    if (M < 0) smem[tid] = touched;
    float* const sums = reinterpret_cast<float*>(smem);
    for (int r0 = 0; r0 < M; r0 += kRowsAtOnce) {
        float acc[kRowsAtOnce][kExperts];
        #pragma unroll
        for (int r = 0; r < kRowsAtOnce; ++r) {
            #pragma unroll
            for (int e = 0; e < kExperts; ++e) acc[r][e] = 0.0f;
        }
        #pragma unroll 1
        for (int g = 0; g < kTurns; ++g) {
            const int   i = tid + g * kThreads;
            const uint4 low = __ldg(w + 2 * i), high = __ldg(w + 2 * i + 1), scale = __ldg(s + i * kColsAtOnce / kScaleCols);
            uint4 xv[kRowsAtOnce];
            #pragma unroll
            for (int r = 0; r < kRowsAtOnce; ++r) {
                xv[r] = r0 + r < M ? __ldg(x + static_cast<size_t>(r0 + r) * (kHiddenSize / kColsAtOnce) + i) : make_uint4(0u, 0u, 0u, 0u);
            }
            const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&scale.x));
            const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&scale.y));
            const float2 s45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&scale.z));
            const float2 s67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&scale.w));
            const float  s16[kExperts] = {16.0f * s01.x, 16.0f * s01.y, 16.0f * s23.x, 16.0f * s23.y,
                                          16.0f * s45.x, 16.0f * s45.y, 16.0f * s67.x, 16.0f * s67.y};
            const auto column = [&](uint32_t word, float x0, float x1, float x2, float x3) {
                const auto expert = [&](auto tag) {
                    constexpr int E = decltype(tag)::value;
                    const float v = weight_from<E>(word, s16[E]);
                    acc[0][E] = fmaf(x0, v, acc[0][E]);
                    acc[1][E] = fmaf(x1, v, acc[1][E]);
                    acc[2][E] = fmaf(x2, v, acc[2][E]);
                    acc[3][E] = fmaf(x3, v, acc[3][E]);
                };
                expert(std::integral_constant<int, 0>{});
                expert(std::integral_constant<int, 1>{});
                expert(std::integral_constant<int, 2>{});
                expert(std::integral_constant<int, 3>{});
                expert(std::integral_constant<int, 4>{});
                expert(std::integral_constant<int, 5>{});
                expert(std::integral_constant<int, 6>{});
                expert(std::integral_constant<int, 7>{});
            };
            const auto two_columns = [&](uint32_t w0, uint32_t w1, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&c));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d));
                column(w0, x0.x, x1.x, x2.x, x3.x);
                column(w1, x0.y, x1.y, x2.y, x3.y);
            };
            two_columns(low.x, low.y, xv[0].x, xv[1].x, xv[2].x, xv[3].x);
            two_columns(low.z, low.w, xv[0].y, xv[1].y, xv[2].y, xv[3].y);
            two_columns(high.x, high.y, xv[0].z, xv[1].z, xv[2].z, xv[3].z);
            two_columns(high.z, high.w, xv[0].w, xv[1].w, xv[2].w, xv[3].w);
        }
        // 32 sums over 128 threads: every lane adds up one of them within its warp, then four lanes meet in shared memory.
        float mine = 0.0f;
        #pragma unroll
        for (int r = 0; r < kRowsAtOnce; ++r) {
            #pragma unroll
            for (int e = 0; e < kExperts; ++e) {
                float v = acc[r][e];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (lane == r * kExperts + e) mine = v;
            }
        }
        sums[warp * 32 + lane] = mine;
        __syncthreads();
        const int row = r0 + lane / kExperts;
        if (warp == 0 && row < M) {
            const float z = (sums[lane] + sums[32 + lane]) + (sums[64 + lane] + sums[96 + lane]);
            raw_scores[static_cast<size_t>(row) * kNumRoutedExperts + block * kExperts + lane % kExperts] = ds41::router_pred::score_of(z);
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) smem[0] = ds41::decode_fused::detail::last_arrival(last.arrive, static_cast<uint32_t>(kBlocks)) ? 1u : 0u;
    __syncthreads();
    const bool is_last = smem[0] != 0u;
    __syncthreads();
    if (is_last) last(raw_scores, M, tid, smem);
}

template <class LAST>
inline cudaError_t launch(const __nv_bfloat16* X, const uint8_t* layer, float* raw_scores, int M, cudaStream_t stream, LAST last) {
    if (M < 1 || ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(layer)) & 15u) != 0u) return cudaErrorInvalidValue;
    rt_guess_gate_kernel<<<kBlocks, kThreads, 0, stream>>>(
        X, reinterpret_cast<const uint32_t*>(layer), reinterpret_cast<const __nv_bfloat16*>(layer + kWordBytes), raw_scores, M, last);
    return cudaPeekAtLastError();
}

} // namespace ds41::guess_gate

#endif // __CUDACC__
