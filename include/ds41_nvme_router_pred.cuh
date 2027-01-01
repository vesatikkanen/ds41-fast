#pragma once

// ============================================================================
// include/ds41_nvme_router_pred.cuh — GPU half of the next-layer expert predictor
//
// See `ds41_nvme_router_pred.hpp` for what it is for. Two launches per layer:
//   1. The router projection of layer L+1 on the normalized FFN input of layer L: the existing BINV router kernel
//      with the untouched gate weights, into a buffer of its own.
//   2. `pick_next_layer_cold` (1 CTA): top 6 of every row, value of every expert over the rows, experts that layer
//      L+1 has in RAM masked out, the best 1..6 into the lookahead line of the doorbell.
// With DS41_OFFLOAD_ROUTER_PRED_FIRST=2 the last CTA of the first launch does the second step itself.
// With DS41_OFFLOAD_ROUTER_PRED_GATE4=1 one kernel does both with a 4-bit copy of the gate (ds41_guess_gate.cuh).
// With DS41_OFFLOAD_ROUTER_PRED_LEARN=1 the second step corrects the scores first (`correct_scores`).
// With DS41_OFFLOAD_ROUTER_PRED_REACH=2 the same two launches follow for layer L+2. They add to that line.
//
// Every value that changes from step to step is read on the device, so both launches may sit in a CUDA graph.
// ============================================================================

#include "ds41_nvme_router_pred.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#ifdef __CUDACC__

#include "ds41_decode_fused.cuh"
#include "ds41_guess_gate.cuh"
#include "ds41_guess_mix.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ds41::router_pred {

static_assert(kMaxCandidates <= ds41::tp2::kTp2DoorbellLookaheadMaxK, "A guess has to fit the hint in the doorbell");

// What a pick needs besides the scores. As the LAST object of the router kernel it is the pick itself.
struct Pick {
    static constexpr bool tiled = false;
    const void*                    gate_bias;      // [384] of layer L+1
    const uint8_t* const*          hot_slot_ptrs;  // [384] of layer L+1, null = not in RAM
    const uint64_t*                d_req_seq;      // [1] request that layer L has just posted
    ds41::tp2::Tp2DoorbellAbi*     doorbell;
    const ds41::cold_shield::Rows* cold_shield;    // [1] (nullable) rows that layer L has cut do not vote
    uint32_t*                      arrive;         // [1] router CTAs that are done, 0 between two launches
    uint32_t                       bias_dtype, next_layer;
    int                            max_candidates;
    bool                           second;         // `next_layer` is L+2: keep the hint for L+1 and fill it up
    Correction*                    correction = nullptr; // null = scores as they are. Not with `second`
    const float*                   real_scores = nullptr; // [M, 384] that the router of layer L has just made
    const uint64_t*                run_key = nullptr;     // [1] of this pass, see RunKey. Null = 0
    const float*                   offset = nullptr;      // [384] fixed vector for `next_layer`, may be null

    __device__ __forceinline__ void operator()(float* raw_scores, int M, int tid, uint32_t* smem) const;
};

// Device half of `correct_host`, before the pick and in the same CTA. Its values come from other kernels or CTAs, so
// nothing is read from L1.
template <int THREADS>
__device__ __forceinline__ void correct_scores(const Pick& p, float* __restrict__ raw_scores, int M, int tid) {
    using ds41::decode_fused::detail::ld_cg_f32;
    Correction& c = *p.correction;
    const int      next = static_cast<int>(p.next_layer), own = next - 1;
    const uint64_t seq = *p.d_req_seq, key = p.run_key != nullptr ? *p.run_key : 0ull;
    const bool     update    = key != 0ull && c.guessed_seq[own] + 1ull == seq;
    const bool     known     = key != 0ull && c.error_key[next] == key;
    const bool     known_own = c.error_key[own] == key;
    for (int e = tid; e < kNumRoutedExperts; e += THREADS) {
        float z = 0.0f, r = 0.0f;
        for (int m = 0; m < M; ++m) {
            z += logit_of(ld_cg_f32(raw_scores + static_cast<size_t>(m) * kNumRoutedExperts + e));
            if (update) r += logit_of(ld_cg_f32(p.real_scores + static_cast<size_t>(m) * kNumRoutedExperts + e));
        }
        const float n     = static_cast<float>(M);
        const float fixed = p.offset != nullptr ? p.offset[e] : 0.0f;
        if (update) c.error[own][e] = next_error(ld_cg_f32(&c.error[own][e]), known_own, r / n, ld_cg_f32(&c.guessed[own][e]));
        c.guessed[next][e] = z / n + fixed;
        const float add = fixed + (known ? ld_cg_f32(&c.error[next][e]) : 0.0f);
        if (add == 0.0f) continue;
        for (int m = 0; m < M; ++m) {
            float* const s = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts + e;
            *s = score_of(logit_of(ld_cg_f32(s)) + add);
        }
    }
    __threadfence();
    __syncthreads(); // every thread has read the keys
    if (tid == 0) {
        if (update) c.error_key[own] = key;
        c.guessed_seq[next] = seq;
    }
}

// THREADS threads of one CTA: each takes 384 / THREADS experts, or each warp one row at a time. The scores may come from
// the same kernel, so they are not read from L1. No array on the stack: the router kernel may not have one.
template <int THREADS>
__device__ __forceinline__ void pick_next_layer_cold(
    const Pick& p, float* __restrict__ raw_scores, int M, int tid,
    uint32_t* __restrict__ sm_value, uint32_t* __restrict__ sm_best // [384], [kMaxCandidates] shared memory
) {
    constexpr int kWarps = kNumRoutedExperts / 32, kStep = THREADS / 32, kMine = kNumRoutedExperts / THREADS;
    static_assert(THREADS % 32 == 0 && kNumRoutedExperts % THREADS == 0 && THREADS >= static_cast<int>(kMaxCandidates));
    const int lane = tid & 31;
    if (p.correction != nullptr) correct_scores<THREADS>(p, raw_scores, M, tid);
    #pragma unroll
    for (int i = 0; i < kMine; ++i) sm_value[tid + i * THREADS] = 0u;
    if (tid < static_cast<int>(kMaxCandidates)) sm_best[tid] = 0u;
    __syncthreads();

    const int shield_rows = p.cold_shield != nullptr ? p.cold_shield->rows : 0;
    const int shield_live = p.cold_shield != nullptr ? p.cold_shield->live : 0;
    for (int m = tid >> 5; m < M; m += kStep) {
        if (ds41::cold_shield::is_cut(m, shield_rows, shield_live)) continue;
        const float* row = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float score[kWarps];
        #pragma unroll
        for (int t = 0; t < kWarps; ++t) {
            const int e = t * 32 + lane;
            score[t] = ds41::decode_fused::detail::ld_cg_f32(row + e) +
                       ds41::decode_fused::detail::load_dense_elem(p.gate_bias, p.bias_dtype, e);
        }
        uint32_t used = 0u;
        for (int k = 0; k < kTopK; ++k) {
            float   best = -1e30f;
            int32_t id   = 1 << 29;
            #pragma unroll
            for (int t = 0; t < kWarps; ++t) {
                if ((used & (1u << t)) == 0u && ranks_before(score[t], t * 32 + lane, best, id)) {
                    best = score[t];
                    id   = t * 32 + lane;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   other    = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                const int32_t other_id = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                if (ranks_before(other, other_id, best, id)) {
                    best = other;
                    id   = other_id;
                }
            }
            if (id < kNumRoutedExperts && (id & 31) == lane) {
                used |= 1u << (id >> 5);
                atomicAdd(&sm_value[id], place_value(k));
            }
        }
    }
    __syncthreads();

    uint32_t key[kMine];
    #pragma unroll
    for (int i = 0; i < kMine; ++i) {
        const int e = tid + i * THREADS;
        key[i] = pack_key(sm_value[e], e);
        if (key[i] != 0u && ds41::tp2::abi_dev_ld_acquire_sys_ptr(p.hot_slot_ptrs + e) != nullptr) key[i] = 0u;
    }
    for (int c = 0; c < static_cast<int>(kMaxCandidates) && c < p.max_candidates; ++c) {
        #pragma unroll
        for (int i = 0; i < kMine; ++i) if (key[i] != 0u) atomicMax(&sm_best[c], key[i]);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < kMine; ++i) if (sm_best[c] == key[i]) key[i] = 0u;
    }

    // Seqlock of one writer: odd while the fields change, even once they belong together.
    ds41::tp2::Tp2DoorbellAbi* const doorbell = p.doorbell;
    if (tid != 0 || sm_best[0] == 0u) return;
    if (ds41::tp2::abi_dev_ld_acquire_sys_u32(&doorbell->fault) != ds41::tp2::kTp2FaultNone) return;
    const uint64_t seq = ds41::tp2::abi_dev_ld_acquire_sys_u64(&doorbell->prefetch_seq);
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 1ull);
    ds41::tp2::abi_dev_fence_acq_rel_sys();
    uint32_t next_layer = p.next_layer; // the hint holds the layer of its bitmap
    uint32_t count = 0u;
    if (p.second) {
        const bool same = doorbell->prefetch_after_seq == *p.d_req_seq && doorbell->prefetch_layer + 1u == next_layer;
        count = same ? doorbell->prefetch_count : 0u;
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u && count < static_cast<uint32_t>(p.max_candidates); ++c) {
            doorbell->prefetch_eids[count++] = key_eid(sm_best[c]) | ds41::tp2::kTp2DoorbellLookaheadLayer2;
        }
        if (!same) {
            for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) doorbell->prefetch_bm[w] = 0ull;
        }
        next_layer -= 1u;
    } else {
        for (uint32_t c = 0u; c < kMaxCandidates && sm_best[c] != 0u; ++c) {
            doorbell->prefetch_eids[c] = key_eid(sm_best[c]);
            ++count;
        }
        for (uint32_t w = 0u; w < ds41::tp2::kTp2DoorbellBitmapWords; ++w) {
            uint64_t bits = 0ull;
            for (uint32_t c = 0u; c < count; ++c) {
                const uint32_t eid = key_eid(sm_best[c]);
                if ((eid >> 6u) == w) bits |= 1ull << (eid & 63u);
            }
            doorbell->prefetch_bm[w] = bits;
        }
    }
    doorbell->prefetch_layer     = next_layer;
    doorbell->prefetch_count     = count;
    doorbell->prefetch_after_seq = *p.d_req_seq;
    ds41::tp2::abi_dev_st_release_sys_u64(&doorbell->prefetch_seq, seq + 2ull);
}

// In the last CTA of the router kernel: 128 threads, its shared memory is free by then.
__device__ __forceinline__ void Pick::operator()(float* raw_scores, int M, int tid, uint32_t* smem) const {
    pick_next_layer_cold<128>(*this, raw_scores, M, tid, smem, smem + kNumRoutedExperts);
}

struct TilePick : Pick {
    static constexpr bool tiled = true;

    __device__ __forceinline__ void correct_tile(float* raw, int M, int first, int tid, float* z, float* r) const {
        using ds41::decode_fused::detail::ld_cg_f32;
        Correction& c = *correction;
        const int next = int(next_layer), own = next - 1, e = first + tid % 8;
        const uint64_t key = run_key != nullptr ? *run_key : 0ull;
        const bool update = key != 0ull && c.guessed_seq[own] + 1ull == *d_req_seq;
        const float fixed = offset != nullptr ? offset[e] : 0.0f;
        if (tid < M * 8) {
            const int i = (tid / 8) * kNumRoutedExperts + e;
            const float s = z[tid];
            z[tid] = logit_of(s);
            if (update) r[tid] = logit_of(ld_cg_f32(real_scores + i));
            const bool known = key != 0ull && c.error_key[next] == key;
            const float add = fixed + (known ? ld_cg_f32(&c.error[next][e]) : 0.0f);
            raw[i] = add == 0.0f ? s : score_of(z[tid] + add);
        }
        __syncthreads();
        if (tid < 8) {
            float guess = 0.0f, real = 0.0f;
            for (int m = 0; m < M; ++m) {
                guess += z[m * 8 + tid];
                if (update) real += r[m * 8 + tid];
            }
            const float n = static_cast<float>(M);
            if (update) c.error[own][e] = next_error(ld_cg_f32(&c.error[own][e]), c.error_key[own] == key,
                                                     real / n, ld_cg_f32(&c.guessed[own][e]));
            c.guessed[next][e] = guess / n + fixed;
        }
    }

    // Only the last CTA may change the keys that all tiles read.
    __device__ __forceinline__ void operator()(float* raw, int M, int tid, uint32_t* smem) const {
        if (tid == 0) {
            Correction& c = *correction;
            const int own = int(next_layer) - 1;
            const uint64_t seq = *d_req_seq, key = run_key != nullptr ? *run_key : 0ull;
            if (key != 0ull && c.guessed_seq[own] + 1ull == seq) c.error_key[own] = key;
            c.guessed_seq[next_layer] = seq;
        }
        Pick p = *this;
        p.correction = nullptr;
        p(raw, M, tid, smem);
    }
};

// As a kernel of its own, one CTA.
static __global__ void rt_nvme_predict_next_layer_cold_kernel(float* __restrict__ raw_scores, int M, Pick pick) {
    __shared__ uint32_t sm_value[kNumRoutedExperts];
    __shared__ uint32_t sm_best[kMaxCandidates];
    pick_next_layer_cold<kNumRoutedExperts>(pick, raw_scores, M, static_cast<int>(threadIdx.x), sm_value, sm_best);
}

// What the two opt-in switches add to a launch.
struct Extras {
    const uint8_t*  gate4       = nullptr; // [guess_gate::kLayerBytes] copy of the gate of `next_layer`
    Correction*     correction  = nullptr;
    const float*    real_scores = nullptr;
    const uint64_t* run_key     = nullptr;
    const float*    offset      = nullptr;
    bool            tile        = false;
};

// `next_*` are those of layer L+1. The caller has posted the request of layer L on a stream that `stream` follows,
// and keeps `d_x_norm` and `*d_req_seq` as they are until both launches are done. With `second`, `next_*` are those of
// layer L+2, and the launches for L+1 come before on the same stream.
inline cudaError_t launch_nvme_predict_next_layer_cold(
    const __nv_bfloat16* d_x_norm,          // [M, 5120] normalized FFN input of layer L
    const __nv_bfloat16* next_gate_weight,  // [384, 5120]
    const void* next_gate_bias, uint32_t next_bias_dtype,
    const uint8_t* const* next_hot_slot_ptrs,
    const uint64_t* d_req_seq,
    ds41::tp2::Tp2DoorbellAbi* doorbell,
    float* d_raw,                           // [raw_bytes()] scratch, zero before the first launch
    int next_layer, int M, int I_shared, uint32_t max_candidates, cudaStream_t stream,
    const ds41::cold_shield::Rows* d_cold_shield = nullptr,
    bool second = false,
    bool fused = false,                     // the last CTA of the router kernel picks, no second launch
    const Extras& extras = {}
) {
    if (M < 1 || M > kMaxRows) return cudaErrorInvalidValue;
    const Pick pick{next_gate_bias, next_hot_slot_ptrs, d_req_seq, doorbell, d_cold_shield,
                    reinterpret_cast<uint32_t*>(d_raw + static_cast<size_t>(kMaxRows) * kNumRoutedExperts),
                    next_bias_dtype, static_cast<uint32_t>(next_layer), static_cast<int>(max_candidates), second,
                    second ? nullptr : extras.correction, extras.real_scores, extras.run_key, extras.offset};
    if (extras.gate4 != nullptr) return ds41::guess_gate::launch(d_x_norm, extras.gate4, d_raw, M, stream, pick);
    // No PDL: a dependent start would tie the kernel to whatever this stream ran before it.
    if (fused) {
        const auto launch = [&](auto last) {
            return ds41::decode_fused::launch_binv_router_only_gemv_p17e(
                d_x_norm, next_gate_weight, d_raw, M, I_shared, kHiddenSize, stream, /*pdl_override=*/0,
                /*one_wave_override=*/-1, /*m32_pdl=*/0u, last);
        };
        if (extras.tile && pick.correction != nullptr) return launch(TilePick{pick});
        return launch(pick);
    }
    const cudaError_t err = ds41::decode_fused::launch_binv_router_only_gemv_p17e(
        d_x_norm, next_gate_weight, d_raw, M, I_shared, kHiddenSize, stream, /*pdl_override=*/0);
    if (err != cudaSuccess) return err;
    rt_nvme_predict_next_layer_cold_kernel<<<1, kNumRoutedExperts, 0, stream>>>(d_raw, M, pick);
    return cudaPeekAtLastError();
}

} // namespace ds41::router_pred

#endif // __CUDACC__
