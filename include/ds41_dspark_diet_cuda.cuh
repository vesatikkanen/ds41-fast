#pragma once

// ============================================================================
// include/ds41_dspark_diet_cuda.cuh — DSpark Diet CUDA Kernel
//   On-Load BF16 -> Per-Row Symmetric INT8 Markov-256 Quantizer
// ============================================================================

#include "ds41_dspark_diet.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::dspark_diet_p20a::cuda {

// On-Load BF16 -> Per-Row Symmetric INT8 Markov-256 Quantizer
// Slices `[head_off .. head_off + V_local)` into contiguous `[V_local, D_mk]`
__global__ void dspark_quant_mk_head_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ mk_head_bf16, // [mk_head_rows, D_mk]
    int mk_head_rows,
    int head_off,
    int8_t* __restrict__ out_w_i8,                  // [V_local, D_mk]
    float* __restrict__ out_row_scale,              // [V_local]
    int V_local,
    int D_mk
) {
    const int warp_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                            (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= V_local) return;

    const int src_row = head_off + warp_global;
    const int n8 = D_mk >> 3;
    float amax = 0.0f;

    // Supports D_mk <= 512 (CHUNKS <= 2 passes of 256 elems/warp)
    for (int d8 = lane; d8 < n8; d8 += 32) {
        if (src_row < mk_head_rows) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        out_row_scale[warp_global] = scale;
    }

    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv_scale);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };

    for (int d8 = lane; d8 < n8; d8 += 32) {
        uint2 pk = make_uint2(0u, 0u);
        if (src_row < mk_head_rows && amax > 0.0f) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            pk.x = q8(f0.x) | (q8(f0.y) << 8) | (q8(f1.x) << 16) | (q8(f1.y) << 24);
            pk.y = q8(f2.x) | (q8(f2.y) << 8) | (q8(f3.x) << 16) | (q8(f3.y) << 24);
        }
        reinterpret_cast<uint2*>(out_w_i8 + static_cast<size_t>(warp_global) * D_mk)[d8] = pk;
    }
}

inline void launch_quant_mk_head_bf16_to_i8(
    const __nv_bfloat16* d_mk_head_bf16,
    int mk_head_rows,
    int head_off,
    int8_t* d_out_w_i8,
    float* d_out_row_scale,
    int V_local,
    int D_mk,
    cudaStream_t stream
) {
    if (V_local <= 0 || D_mk <= 0 || (D_mk & 7) != 0) return;
    constexpr int WARPS_PER_CTA = 4;
    const unsigned int grid = static_cast<unsigned int>((V_local + WARPS_PER_CTA - 1) / WARPS_PER_CTA);
    dspark_quant_mk_head_bf16_to_i8_kernel<<<grid, WARPS_PER_CTA * 32, 0, stream>>>(
        d_mk_head_bf16, mk_head_rows, head_off, d_out_w_i8, d_out_row_scale, V_local, D_mk);
}

} // namespace ds41::dspark_diet_p20a::cuda
