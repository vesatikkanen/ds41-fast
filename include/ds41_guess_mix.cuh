#pragma once

// ============================================================================
// include/ds41_guess_mix.cuh — GPU half of ds41_guess_mix.hpp: one small kernel in front of the guess, one CTA per row
// ============================================================================

#include "ds41_guess_mix.hpp"
#include "ds41_nvme_router_pred.hpp"

#ifdef __CUDACC__

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ds41::guess_mix {

inline constexpr int kThreads = 320, kVec = 4, kLoads = kHiddenSize / (kThreads * kVec), kMine = kLoads * kVec;
static_assert(kThreads % 32 == 0 && kMine * kThreads == kHiddenSize);

struct alignas(2 * kVec) Vec { __nv_bfloat16 v[kVec]; };

__device__ __forceinline__ Vec load(const __nv_bfloat16* p) { return *reinterpret_cast<const Vec*>(p); }

// Each sum over all threads of the CTA, the same value in each.
template <int N>
__device__ __forceinline__ void total(float (&sum)[N], float (*sm_part)[32]) {
    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const auto over_the_warp = [&] {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int i = 0; i < N; ++i) sum[i] += __shfl_xor_sync(0xFFFFFFFFu, sum[i], off);
        }
    };
    over_the_warp();
    #pragma unroll
    for (int i = 0; i < N; ++i) if (lane == 0) sm_part[i][warp] = sum[i];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < N; ++i) sum[i] = lane < kThreads / 32 ? sm_part[i][lane] : 0.0f;
    over_the_warp();
}

// All vector loads precede the one block barrier.
static __global__ __launch_bounds__(kThreads) void rt_guess_mix_kernel(
    const __nv_bfloat16* __restrict__ streams, const __nv_bfloat16* __restrict__ x, // [M, 4, 5120], [M, 5120]
    const __nv_bfloat16* __restrict__ norm_here, const __nv_bfloat16* __restrict__ norm_next, // [5120]
    __nv_bfloat16* __restrict__ out, Weights mix                                     // [M, 5120]
) {
    __shared__ float sm_part[4][32];
    const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    streams += static_cast<size_t>(row) * kHcMult * kHiddenSize;
    x       += static_cast<size_t>(row) * kHiddenSize;
    out     += static_cast<size_t>(row) * kHiddenSize;
    Vec   old[kLoads];
    float s[kMine], u[kMine], next[kMine]; // v = s + scale * u
    float sum[4] = {};                     // of streams^2, s^2, s * u, u^2
    #pragma unroll
    for (int l = 0; l < kLoads; ++l) {
        const int c = kVec * (tid + l * kThreads);
        Vec h[kHcMult];
        #pragma unroll
        for (int k = 0; k < kHcMult; ++k) h[k] = load(streams + k * kHiddenSize + c);
        const Vec from = load(norm_here + c), to = load(norm_next + c);
        old[l] = load(x + c);
        #pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const int i = l * kVec + j;
            s[i] = 0.0f;
            #pragma unroll
            for (int k = 0; k < kHcMult; ++k) {
                const float v = __bfloat162float(h[k].v[j]);
                s[i]   += mix.w[k] * v;
                sum[0] += v * v;
            }
            const float n = __bfloat162float(from.v[j]);
            u[i]    = fabsf(n) > kMinNorm ? __fdividef(__bfloat162float(old[l].v[j]), n) : 0.0f;
            next[i] = __bfloat162float(to.v[j]);
            sum[1] += s[i] * s[i];
            sum[2] += s[i] * u[i];
            sum[3] += u[i] * u[i];
        }
    }
    total(sum, sm_part);
    const float scale = mix.w[kHcMult] * sqrtf(sum[0] / (kHcMult * kHiddenSize));
    const float parts = sum[1] + scale * scale * sum[3], sq = parts + 2.0f * scale * sum[2]; // sq: the sum of v^2
    const float mean  = sq / kHiddenSize;
    const bool  fine  = mean > kMinMeanSquare && mean < kMaxMeanSquare && sq > kMinShare * parts;
    const float r     = rsqrtf(mean);
    #pragma unroll
    for (int l = 0; l < kLoads; ++l) {
        Vec v = old[l];
        #pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const int i = l * kVec + j;
            if (fine) v.v[j] = __float2bfloat16((s[i] + scale * u[i]) * r * next[i]);
        }
        *reinterpret_cast<Vec*>(out + kVec * (tid + l * kThreads)) = v;
    }
}

// After all partials of the widest pass that can guess.
constexpr int kPartialFloats = router_pred::kMaxRows * kTopK * kHiddenSize;
inline __nv_bfloat16* scratch(float* partials) noexcept {
    return reinterpret_cast<__nv_bfloat16*>(partials + kPartialFloats);
}

// The kernel reads four values at once.
inline bool aligned(const void* a, const void* b, const void* c, const void* d, const void* out) noexcept {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(c) |
             reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(out)) % sizeof(Vec)) == 0u;
}

// Behind layer `layer` for the guess of the next one. All inputs stay as they are until the kernel is done.
inline cudaError_t launch(const __nv_bfloat16* streams, const __nv_bfloat16* x, const void* norm_here, const void* norm_next,
                          __nv_bfloat16* out, int layer, int M, cudaStream_t stream) {
    if (M < 1 || M > router_pred::kMaxRows || layer < 0 || layer >= kNumLayers - 1 ||
        !aligned(streams, x, norm_here, norm_next, out)) return cudaErrorInvalidValue;
    rt_guess_mix_kernel<<<M, kThreads, 0, stream>>>(streams, x, static_cast<const __nv_bfloat16*>(norm_here),
                                                    static_cast<const __nv_bfloat16*>(norm_next), out, kMix[layer]);
    return cudaPeekAtLastError();
}

} // namespace ds41::guess_mix

#endif // __CUDACC__
