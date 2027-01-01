// include/ds41_wide_verify_cuda.cuh — Stage A2/A3 CUDA kernels for wide speculative verification
// (staged SWA commit, read-only 2:1 carry pairing, staged even capture, deferred carry commit,
// and all-row dense LM-head strip argmax merge).
#ifndef DS41_WIDE_VERIFY_CUDA_CUH
#define DS41_WIDE_VERIFY_CUDA_CUH

#include "ds41_config.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_wide_verify.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ds41::runtime {

// Commit accepted SWA tail rows from stage[L][row][512] -> win_ring[slot][L][ring_pos][512].
// Launch: grid=(128, num_layers, C), block=256 (each thread copies 2 BF16 elements = 512 total).
// Collision-free across tail_idx=0..127; writes nothing when run.keep == 0.
static __global__ void rt_wide_swa_commit_kernel(
    const __nv_bfloat16* __restrict__ swa_stage,        // [num_layers, wide_row_cap, 512]
    const ds41::wide_verify::WideRun* __restrict__ runs,// [C]
    __nv_bfloat16* __restrict__ win_ring,               // [max_slots, num_layers, 128, 512]
    int num_layers,
    int wide_row_cap,
    int num_runs
) {
    const int tail_idx = static_cast<int>(blockIdx.x);
    const int layer_id = static_cast<int>(blockIdx.y);
    const int run_idx  = static_cast<int>(blockIdx.z);
    if (layer_id >= num_layers || run_idx >= num_runs) return;

    const ds41::wide_verify::WideRun run = runs[run_idx];
    int32_t stage_row = -1;
    int32_t ring_pos  = -1;
    if (!ds41::wide_verify::swa_commit_tail(run, tail_idx, stage_row, ring_pos)) return;
    if (stage_row >= wide_row_cap) return;

    const int d0 = static_cast<int>(threadIdx.x) * 2;
    if (d0 + 1 >= kHeadDim) return;
    const size_t src = (static_cast<size_t>(layer_id) * static_cast<size_t>(wide_row_cap) +
                        static_cast<size_t>(stage_row)) * kHeadDim + static_cast<size_t>(d0);
    const size_t dst = (((static_cast<size_t>(run.slot) * static_cast<size_t>(num_layers) +
                          static_cast<size_t>(layer_id)) * kSwaWindow) +
                        static_cast<size_t>(ring_pos)) * kHeadDim + static_cast<size_t>(d0);
    win_ring[dst]     = swa_stage[src];
    win_ring[dst + 1] = swa_stage[src + 1];
}

// Read-only 2:1 softmax pooling for wide speculative passes: exact same FP32 exp/pool/BF16
// rounding as rt_csa2_pool_2to1_kernel, checks incoming carry tag when em < 0, and NEVER
// clears carry_pos or modifies live carry buffers before wide_finish_transaction.
static __global__ void rt_csa2_pool_2to1_readonly_kernel(
    const float* __restrict__ ckv,          // [M, 512]
    const float* __restrict__ cscore,       // [M, wgate_rows]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ pair_even_m,// [M]: batch idx of matching even token, or -1 (use incoming carry)
    const float* __restrict__ carry_ckv,    // [max_slots, 3, 512] (read-only)
    const float* __restrict__ carry_cscore, // [max_slots, 3, 512] (read-only)
    const int32_t* __restrict__ carry_pos,  // [max_slots, 3] (read-only)
    __nv_bfloat16* __restrict__ latent_out, // [M, 512] (populated for odd tokens)
    int M, int src_idx, int wgate_rows,
    uint32_t* __restrict__ slot_fault = nullptr,
    uint32_t* __restrict__ slot_fault_pos = nullptr,
    uint32_t fault_seq = 0u,
    int max_fault_slots = ds41::kMaxSlots
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;

    const int pos = positions[m];
    if ((pos & 1) == 0) return;

    const int slot = slot_ids[m];
    const int em   = pair_even_m[m];
    const int sc_d = (wgate_rows == 1) ? 0 : d;

    float v0, s0;
    if (em >= 0) {
        v0 = ckv[static_cast<size_t>(em) * kHeadDim + d];
        s0 = cscore[static_cast<size_t>(em) * wgate_rows + sc_d];
    } else {
        if (d == 0 && carry_pos[slot * 3 + src_idx] != pos - 1 &&
            slot_fault != nullptr && fault_seq != 0u &&
            slot >= 0 && slot < max_fault_slots) {
            if (slot_fault_pos != nullptr) {
                atomicMin(slot_fault_pos + slot, static_cast<uint32_t>(pos));
            }
            atomicMax(slot_fault + slot, fault_seq);
        }
        const size_t cbase = (static_cast<size_t>(slot) * 3 + src_idx) * kHeadDim;
        v0 = carry_ckv[cbase + d];
        s0 = carry_cscore[cbase + sc_d];
    }
    const float v1 = ckv[static_cast<size_t>(m) * kHeadDim + d];
    const float s1 = cscore[static_cast<size_t>(m) * wgate_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    latent_out[static_cast<size_t>(m) * kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
}

// Stage every even position's FP32 (ckv, cscore) into [3, even_cap, 512] planes for deferred commit.
// Copies only actual gate width (1 or 512) and zero-fills lanes >= wgate_rows.
static __global__ void rt_wide_stage_even_kernel(
    const float* __restrict__ ckv,                       // [M, 512]
    const float* __restrict__ cscore,                    // [M, wgate_rows]
    const ds41::wide_verify::WideRun* __restrict__ runs, // [C]
    const int32_t* __restrict__ row_run_idx,             // [M]
    float* __restrict__ stage_even_ckv,                  // [3, even_cap, 512]
    float* __restrict__ stage_even_cscore,               // [3, even_cap, 512]
    int M, int src_idx, int wgate_rows, int even_cap
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;

    const int r_idx = row_run_idx[m];
    if (r_idx < 0) return;
    const ds41::wide_verify::WideRun run = runs[r_idx];
    const int32_t j = m - run.first;
    const int32_t ev_slot = ds41::wide_verify::even_record_slot(run, j);
    if (ev_slot < 0 || ev_slot >= even_cap) return;

    const size_t dst = (static_cast<size_t>(src_idx) * static_cast<size_t>(even_cap) +
                        static_cast<size_t>(ev_slot)) * kHeadDim + static_cast<size_t>(d);
    stage_even_ckv[dst] = ckv[static_cast<size_t>(m) * kHeadDim + d];
    stage_even_cscore[dst] = (d < wgate_rows) ? cscore[static_cast<size_t>(m) * wgate_rows + d] : 0.0f;
}

// Deferred carry commit on wide_finish_transaction: grid=(3, C), block=256.
// Bit-exact match to serial 1-by-1 carry state (including dead bytes after pair consumption).
static __global__ void rt_wide_carry_commit_kernel(
    const ds41::wide_verify::WideRun* __restrict__ runs, // [C]
    const float* __restrict__ stage_even_ckv,            // [3, even_cap, 512]
    const float* __restrict__ stage_even_cscore,         // [3, even_cap, 512]
    float* __restrict__ live_carry_ckv,                  // [max_slots, 3, 512]
    float* __restrict__ live_carry_cscore,               // [max_slots, 3, 512]
    int32_t* __restrict__ live_carry_pos,                // [max_slots, 3]
    int num_runs,
    int even_cap
) {
    const int src_idx = static_cast<int>(blockIdx.x);
    const int run_idx = static_cast<int>(blockIdx.y);
    if (src_idx >= 3 || run_idx >= num_runs) return;

    const ds41::wide_verify::WideRun run = runs[run_idx];
    const ds41::wide_verify::CarryCommitAction act = ds41::wide_verify::carry_commit_action(run);
    if (act.kind == ds41::wide_verify::CarryCommitKind::kUnchanged ||
        act.kind == ds41::wide_verify::CarryCommitKind::kInvalid) {
        return;
    }

    if (act.copy_payload && act.stage_even_slot >= 0 && act.stage_even_slot < even_cap) {
        const size_t sbase = (static_cast<size_t>(src_idx) * static_cast<size_t>(even_cap) +
                              static_cast<size_t>(act.stage_even_slot)) * kHeadDim;
        const size_t cbase = (static_cast<size_t>(run.slot) * 3u + static_cast<size_t>(src_idx)) * kHeadDim;
        const int d0 = static_cast<int>(threadIdx.x);
        const int d1 = d0 + 256;
        live_carry_ckv[cbase + d0]    = stage_even_ckv[sbase + d0];
        live_carry_ckv[cbase + d1]    = stage_even_ckv[sbase + d1];
        live_carry_cscore[cbase + d0] = stage_even_cscore[sbase + d0];
        live_carry_cscore[cbase + d1] = stage_even_cscore[sbase + d1];
    }
    __syncthreads();
    if (threadIdx.x == 0 && act.write_tag) {
        live_carry_pos[run.slot * 3 + src_idx] = act.new_carry_pos;
    }
}

// Batched scatter of last accepted hidden state (and optionally DSpark tap vectors) on
// wide_finish_transaction: grid=(blocks, C), block=256. Replaces up to 256 small per-slot
// cudaMemcpyAsync D2D calls with a single coalesced uint4 launch using the already-uploaded
// `runs` device buffer. Writes nothing when `run.keep <= 0`.
static __global__ void rt_wide_commit_slot_taps_hidden_kernel(
    const ds41::wide_verify::WideRun* __restrict__ runs, // [C]
    const __nv_bfloat16* __restrict__ batch_last_hidden, // [M, H]
    __nv_bfloat16* __restrict__ slot_last_hidden,        // [max_slots, H]
    const __nv_bfloat16* __restrict__ batch_taps,        // [max_tap_rows, tap_elems] (nullable)
    __nv_bfloat16* __restrict__ slot_taps,               // [max_slots, tap_elems] (nullable)
    int num_runs,
    int max_slots,
    int H,
    int tap_elems,                                       // 0 when tap copy disabled
    int max_tap_rows
) {
    const int run_idx = static_cast<int>(blockIdx.y);
    if (run_idx >= num_runs) return;
    const ds41::wide_verify::WideRun run = runs[run_idx];
    if (run.keep <= 0 || run.slot < 0 || run.slot >= max_slots) return;
    const int32_t last_row = run.first + run.keep - 1;
    if (last_row < 0) return;

    const int vec_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int hidden_v8 = H >> 3;
    if (vec_idx < hidden_v8 && batch_last_hidden != nullptr && slot_last_hidden != nullptr) {
        reinterpret_cast<uint4*>(
            slot_last_hidden + static_cast<size_t>(run.slot) * static_cast<size_t>(H))[vec_idx] =
            reinterpret_cast<const uint4*>(
                batch_last_hidden + static_cast<size_t>(last_row) * static_cast<size_t>(H))[vec_idx];
    }
    const int tap_v8 = tap_elems >> 3;
    if (tap_elems > 0 && vec_idx < tap_v8 && last_row < max_tap_rows &&
        batch_taps != nullptr && slot_taps != nullptr) {
        reinterpret_cast<uint4*>(
            slot_taps + static_cast<size_t>(run.slot) * static_cast<size_t>(tap_elems))[vec_idx] =
            reinterpret_cast<const uint4*>(
                batch_taps + static_cast<size_t>(last_row) * static_cast<size_t>(tap_elems))[vec_idx];
    }
}

// Strip merge for all-row tiled dense BF16 LM head: merges per-strip local argmax
// into running 16-byte candidate[M], preserving fault sentinels across strips.
template <typename CandT>
__global__ void rt_lm_head_merge_strip_kernel(
    const double* __restrict__ strip_scores,  // [M]
    const int32_t* __restrict__ strip_ids,    // [M]
    CandT* __restrict__ running,              // [M]
    int M,
    int is_first_strip
) {
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    const double cur_s  = strip_scores[m];
    const int32_t cur_id = strip_ids[m];
    if (is_first_strip != 0) {
        running[m].score    = cur_s;
        running[m].token_id = cur_id;
        running[m].pad      = 0;
        return;
    }
    const double prev_s  = running[m].score;
    const int32_t prev_id = running[m].token_id;
    const bool prev_bad = ds41::numeric_guard::score_faulted(prev_s);
    const bool cur_bad  = ds41::numeric_guard::score_faulted(cur_s);
    if (prev_bad) {
        running[m].score = ds41::numeric_guard::fault_score();
        return;
    }
    if (cur_bad) {
        running[m].score    = ds41::numeric_guard::fault_score();
        running[m].token_id = cur_id;
        running[m].pad      = 0;
        return;
    }
    if (cur_s > prev_s || (cur_s == prev_s && cur_id < prev_id)) {
        running[m].score    = cur_s;
        running[m].token_id = cur_id;
        running[m].pad      = 0;
    }
}

} // namespace ds41::runtime

#endif // DS41_WIDE_VERIFY_CUDA_CUH
