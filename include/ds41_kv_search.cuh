// include/ds41_kv_search.cuh — the search for the 512 old tokens of a decode step (DS41_KV_SEARCH_ASIDE)
//
// Three kernels for one to eight rows, with the bits of the longer chain in src/runtime/25_attention.cuh:
//   front   query projection, RoPE and FP4 packing. The 32 head weights run beside it in blocks of their own:
//           they read little, but one step behind the other.
//   score   lctx_mq_radix_score_rows over all pages, without a first pass and a bound
//   select  one block per row: the best 512 keys in ascending order and their places in the pool
// score and select start early (PDL): their blocks take their places while the kernel before them still ends, and wait
// for it before they read. Both need at most cand::max_keys keys in every row.
#pragma once
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_fused.cuh"

namespace ds41::kv_search {
using namespace ds41::longctx;
namespace fused = ds41::decode_fused::detail;

inline constexpr int kMaxRows = kSearchRows;
enum : unsigned { kFront = 1u, kBack = 2u };

inline constexpr int kHeadBlocks = kIndexHeads / 8, kQueryBlocks = kIndexHeads * kIndexHeadDim / 32;

// `Wide` loads only, see front_ok().
static __global__ __launch_bounds__(128, 4) void front_kernel(
    const uint8_t* __restrict__ qr, const uint8_t* __restrict__ qr_scale,   // [M, 1280], one scale per 32
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wq_scale,   // [4096, 1280], one scale per 32 x 32
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wh, // [M, 5120], [32, 5120]
    const int32_t* __restrict__ positions, const float* __restrict__ freqs32,
    PackedIndexQuery* __restrict__ packed, float* __restrict__ iw, int M
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint64_t first = fused::evict_first_pol(), last = fused::evict_last_pol();
    constexpr int kStep = 8; // blocks of 32 (query) or 16 (head weights) columns in one step
    constexpr int kStages = 4;
    __shared__ __align__(16) union {
        struct { uint4 a[2][8][2 * kStep], b[32][2 * kStep]; } q;
        struct { uint4 a[kStages][8][2 * kStep], b[kStages][8][2 * kStep]; } h;
        __nv_bfloat16 out[8][32];
    } sm;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (static_cast<int>(blockIdx.x) < kHeadBlocks) {
        // Eight heads. The sums run up in k as in rt_linear_bf16_tc_decode_kernel.
        constexpr int kSteps = kHiddenSize / (16 * kStep);
        static_assert(kHiddenSize % (16 * kStep) == 0 && kSteps >= kStages);
        const int head0 = static_cast<int>(blockIdx.x) * 8, row = tid >> 4, col = tid & 15;
        if (row >= M) {
            #pragma unroll
            for (int st = 0; st < kStages; ++st) sm.h.a[st][row][col] = make_uint4(0u, 0u, 0u, 0u);
        }
        auto issue = [&](int step) {
            const int st = step % kStages, at = (step * 2 * kStep + col) * 8;
            if (row < M) fused::cp_async_16b_pol(&sm.h.a[st][row][col ^ row], x + static_cast<size_t>(row) * kHiddenSize + at, last);
            fused::cp_async_16b_pol(&sm.h.b[st][row][col ^ row], wh + static_cast<size_t>(head0 + row) * kHiddenSize + at, first);
            fused::cp_async_commit();
        };
        #pragma unroll
        for (int step = 0; step < kStages - 1; ++step) issue(step);
        for (int step = 0; step < kSteps; ++step) {
            if (step + kStages - 1 < kSteps) {
                issue(step + kStages - 1);
                fused::cp_async_wait_n<kStages - 1>();
            } else {
                fused::cp_async_wait0();
            }
            __syncthreads();
            if (warp == 0) {
                const auto* a = reinterpret_cast<const uint32_t*>(sm.h.a[step % kStages][g]);
                const auto* b = reinterpret_cast<const uint32_t*>(sm.h.b[step % kStages][g]);
                #pragma unroll
                for (int k = 0; k < 2 * kStep; k += 2)
                    lctx_mma_m16n8k16_bf16(d0, d1, d2, d3, a[(k ^ g) * 4 + t], 0u, a[((k + 1) ^ g) * 4 + t], 0u,
                                           b[(k ^ g) * 4 + t], b[((k + 1) ^ g) * 4 + t]);
            }
            __syncthreads();
        }
        lctx_pdl_launch_dependents<true>();
        if (warp == 0 && g < M) {
            // As lctx_scale_index_weights_kernel: the BF16 result, then FP32 / 64.
            float* out = iw + g * kIndexHeads + head0 + t * 2;
            out[0] = __bfloat162float(__float2bfloat16_rn(d0)) * (1.0f / 64.0f);
            out[1] = __bfloat162float(__float2bfloat16_rn(d1)) * (1.0f / 64.0f);
        }
        return;
    }

    // 32 columns of the query, one FP4 group.
    constexpr int kSteps = kQLoraRank / (32 * kStep);
    static_assert(kQLoraRank % (32 * kStep) == 0);
    const int block = static_cast<int>(blockIdx.x) - kHeadBlocks, col0 = block * 32;
    __shared__ __align__(8) uint8_t sfa[2][8][kStep], sfb[2][kStep];
    for (int u = tid; u < (8 - M) * 2 * kStep; u += 128) {
        const int row = M + u / (2 * kStep), col = u % (2 * kStep);
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            sm.q.a[st][row][col] = make_uint4(0u, 0u, 0u, 0u);
            if (!(col & 1)) sfa[st][row][col >> 1] = 127u;
        }
    }
    fused::DenseWeightPipe<128, 32, kStep> pipe;
    auto issue = [&](int step) {
        const int st = step & 1, at = step * kStep;
        fused::dense_stage<true, true, 128, 32, kStep>(
            sm.q.b, sfb[st], wq + static_cast<size_t>(col0) * kQLoraRank + at * 32,
            wq_scale + static_cast<size_t>(block) * (kQLoraRank / 32) + at, kQLoraRank, 32, first, &pipe);
        fused::dense_stage<false, false, 128, 8, kStep>(
            sm.q.a[st], &sfa[st][0][0], qr + at * 32, qr_scale + at, kQLoraRank, M, last);
        fused::cp_async_commit();
    };
    issue(0);
    for (int step = 0; step < kSteps; ++step) {
        pipe.publish(sm.q.b);
        if (step + 1 < kSteps) {
            issue(step + 1);
            fused::cp_async_wait_n<1>();
        } else {
            fused::cp_async_wait0();
        }
        __syncthreads();
        fused::dense_mma8<true, kStep>(sm.q.a[step & 1], sm.q.b, &sfa[step & 1][0][0], sfb[step & 1], warp, d0, d1, d2, d3);
        __syncthreads();
    }
    lctx_pdl_launch_dependents<true>();
    const int col = warp * 8 + t * 2, dim = (block & 3) * 32 + col;
    __nv_bfloat162 v = __floats2bfloat162_rn(d0, d1);
    if (dim >= kIndexHeadDim - 64 && g < M) {
        float sn, cs;
        ds41::prim::sincosf_exact_nostack(
            static_cast<float>(__ldg(positions + g)) * __ldg(freqs32 + ((dim - (kIndexHeadDim - 64)) >> 1)), &sn, &cs);
        const float2 f = __bfloat1622float2(v);
        v = __floats2bfloat162_rn(__fmaf_rn(cs, f.x, -__fmul_rn(sn, f.y)), __fmaf_rn(cs, f.y, __fmul_rn(sn, f.x)));
    }
    *reinterpret_cast<__nv_bfloat162*>(&sm.out[g][col]) = v;
    __syncthreads();
    if (tid < M) {
        const auto* src = reinterpret_cast<const uint4*>(sm.out[tid]);
        const uint4 group[4] = {src[0], src[1], src[2], src[3]};
        uint32_t nibbles[4];
        uint8_t scale;
        lctx_pack_iq_group(group, nibbles, scale);
        *reinterpret_cast<uint4*>(&packed[tid].values[block >> 2][(block & 3) * 16]) =
            make_uint4(nibbles[0], nibbles[1], nibbles[2], nibbles[3]);
        packed[tid].scales[block >> 2][block & 3] = scale;
    }
}

template <int Q>
static __global__ __launch_bounds__(Q == 6 ? 192 : 256, Q == 6 ? 3 : 2) void score_kernel(
    const PackedIndexQuery* __restrict__ packed, const float* __restrict__ iw,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ tables, const PackedIndexPage* __restrict__ pool,
    uint32_t* __restrict__ scores, uint32_t* __restrict__ hist,
    int32_t* __restrict__ top, int32_t* __restrict__ top_n, int32_t* __restrict__ counts,
    int M, int layer, int source, int ratio, int pages, int stride
) {
    lctx_pdl_launch_dependents<true>();
    lctx_pdl_wait<true>();
    lctx_mq_radix_score_rows<Q, kIndexTopK, (Q > 1), false>(
        packed, iw, slots, positions, tables, pool, scores, hist, top, top_n, counts,
        0, M, layer, source, ratio, pages, blockIdx.x, gridDim.x, stride, 0, 1, 0, false, nullptr);
}

// The 512 best scores of a row, of two equal ones the older key. The histogram of the top 11 bits comes from
// score_kernel and goes back to zero here.
static __global__ __launch_bounds__(256) void select_kernel(
    const uint32_t* __restrict__ scores, int stride, uint32_t* __restrict__ row_hist, // [M, stride], [M, 2048]
    const int32_t* __restrict__ slots, const int32_t* __restrict__ positions, const int32_t* __restrict__ tables,
    int32_t* __restrict__ top, int32_t* __restrict__ top_n, int32_t* __restrict__ counts,
    int32_t* __restrict__ phys, // [M, 512] as from lctx_resolve_topk_phys_rows_kernel, or null
    int layer, int source, int ratio, int pages
) {
    static_assert(cand::threads == 256 && cand::stripes == 64 && kLctxRadixBins0 == 2048);
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (positions[m] + 1) / ratio;
    const int32_t* table = tables + (slots[m] * kNumKvSources + source) * pages;
    scores += static_cast<size_t>(m) * stride;
    row_hist += static_cast<size_t>(m) * kLctxRadixBins0;
    top += static_cast<size_t>(m) * kIndexTopK;
    if (phys) phys += static_cast<size_t>(m) * kIndexTopK;
    auto put = [&](int at, int key) {
        top[at] = key;
        if (!phys) return;
        const int page = __ldg(table + (key >> 6));
        phys[at] = page >= 0 ? (page << 6) | (key & 63) : -1;
    };

    lctx_pdl_wait<true>();
    if (tid == 0) {
        top_n[m] = min(n, kIndexTopK);
        // launch_l20_blocks() behind this kernel owns the rows with cand::max_keys keys.
        if (layer == kCandidateSourceLayer && n < cand::max_keys) counts[m] = 0;
    }
    if (n <= kIndexTopK) {
        lctx_pdl_launch_dependents<true>();
        for (int i = tid; i < kIndexTopK; i += 256) {
            if (i < n) put(i, i);
            else if (phys) phys[i] = -1;
        }
        return;
    }

    uint32_t keys[cand::stripes]; // zero ranks below every real score
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j) keys[j] = j * 256 + tid < n ? scores[j * 256 + tid] : 0u;
    __shared__ union {
        uint32_t hist[2048];
        struct { uint2 ballots[cand::groups]; uint32_t before[cand::groups]; } out;
    } sm;
    __shared__ LctxSelectState st;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        sm.hist[i] = row_hist[i];
        row_hist[i] = 0;
    }
    __syncthreads();
    uint32_t pivot = 0, need = kIndexTopK;
    lctx_select_digit<11>(sm.hist, st, 21, pivot, need);
    auto refine = [&](auto bits, int shift) {
        constexpr int B = decltype(bits)::value;
        #pragma unroll
        for (int i = tid; i < (1 << B); i += 256) sm.hist[i] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < cand::stripes; ++j)
            if (keys[j] && ((keys[j] ^ pivot) >> shift >> B) == 0)
                atomicAdd(sm.hist + ((keys[j] >> shift) & ((1u << B) - 1u)), 1u);
        __syncthreads();
        lctx_select_digit<B>(sm.hist, st, shift, pivot, need);
    };
    refine(std::integral_constant<int, 11>{}, 10);
    refine(std::integral_constant<int, 10>{}, 0);

    // Two bits per key, better than the pivot or equal to it, and a scan over them, as in lctx_cand_radix_kernel.
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j) {
        const unsigned gt = __ballot_sync(0xffffffffu, keys[j] > pivot);
        const unsigned eq = __ballot_sync(0xffffffffu, keys[j] == pivot);
        if (lane == 0) sm.out.ballots[j * 8 + warp] = make_uint2(gt, eq);
    }
    __syncthreads();
    uint32_t sum = 0;
    #pragma unroll
    for (int j = 0; j < cand::groups_per_thread; ++j) {
        const uint2 b = sm.out.ballots[tid * cand::groups_per_thread + j];
        sm.out.before[tid * cand::groups_per_thread + j] = sum;
        sum += cand::counts(__popc(b.x), __popc(b.y));
    }
    const uint32_t base = lctx_cand_scan(sum, st.totals);
    #pragma unroll
    for (int j = 0; j < cand::groups_per_thread; ++j) sm.out.before[tid * cand::groups_per_thread + j] += base;
    lctx_pdl_launch_dependents<true>();
    __syncthreads();
    const uint32_t bit = 1u << lane;
    for (int group = warp; group * 32 < n; group += 8) {
        const uint2 b = sm.out.ballots[group];
        const uint32_t before = sm.out.before[group] + cand::counts(__popc(b.x & (bit - 1u)), __popc(b.y & (bit - 1u)));
        if ((b.x & bit) || ((b.y & bit) && (before >> 16) < need)) put(cand::offset(before, need), group * 32 + lane);
    }
}

inline bool front_ok(int M, const uint8_t* qr, const uint8_t* qr_scale, const uint8_t* wq, const uint8_t* wq_scale,
                     const void* x, const void* wh) noexcept {
    using namespace ds41::decode_fused;
    return M >= 1 && M <= kMaxRows && qr && qr_scale && wq && wq_scale && x && wh &&
           dense_load_for_buffers(dense_load_mode(), M, kQLoraRank, 8, qr, qr_scale, wq, wq_scale) == DenseLoad::Wide &&
           ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wh)) & 15u) == 0;
}

inline cudaError_t launch_front(
    const uint8_t* qr, const uint8_t* qr_scale, const uint8_t* wq, const uint8_t* wq_scale,
    const __nv_bfloat16* x, const __nv_bfloat16* wh, const int32_t* positions, const float* freqs32,
    PackedIndexQuery* packed, float* iw, int M, cudaStream_t stream
) {
    front_kernel<<<kHeadBlocks + kQueryBlocks, 128, 0, stream>>>(
        qr, qr_scale, wq, wq_scale, x, wh, positions, freqs32, packed, iw, M);
    return cudaPeekAtLastError();
}

// Directly behind a kernel on `stream` (PDL). Every position of the batch, also at a later replay, must be below
// cand::max_keys. Layer 20 still needs launch_l20_blocks() behind it.
inline cudaError_t launch_back(
    const PackedIndexQuery* packed, const float* iw, const int32_t* slots, const int32_t* positions,
    const int32_t* tables, const PackedIndexPage* pool, const LctxDecodeIndexerWorkspace& ws,
    int32_t* top, int32_t* top_n, int32_t* counts, int32_t* phys,
    int M, int layer, int source, int ratio, int pages, cudaStream_t stream
) {
    auto score = [&](auto width) {
        constexpr int Q = decltype(width)::value;
        return fused::launch_pdl_kernel<true>(
            dim3(96), dim3(Q == 6 ? 192 : 256), 8704 + Q * kLctxRadixBins0 * 2, stream, score_kernel<Q>,
            packed, iw, slots, positions, tables, pool, ws.d_ord_scores, ws.d_hist0, top, top_n, counts,
            M, layer, source, ratio, pages, ws.max_c_len);
    };
    const cudaError_t scored = M == 1 ? score(std::integral_constant<int, 1>{})
                             : M == 2 ? score(std::integral_constant<int, 2>{})
                             : M <= 4 ? score(std::integral_constant<int, 4>{})
                             : M <= 6 ? score(std::integral_constant<int, 6>{})
                                      : score(std::integral_constant<int, 8>{});
    if (scored != cudaSuccess) return scored; // select_kernel needs the histogram
    return fused::launch_pdl_kernel<true>(
        dim3(M), dim3(256), 0, stream, select_kernel,
        ws.d_ord_scores, ws.max_c_len, ws.d_hist0, slots, positions, tables, top, top_n, counts, phys,
        layer, source, ratio, pages);
}

} // namespace ds41::kv_search
