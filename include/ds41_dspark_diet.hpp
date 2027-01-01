#pragma once

// ============================================================================
// include/ds41_dspark_diet.hpp — DSpark Diet Policy, Env Gates,
//   Per-Row Symmetric INT8 Markov-256 Quantizer, and Direct-MR Body Gating
//
// Strictly 100% lossless (`TVD = 0.0`, `BINV = 1`):
//   - Target verification (BlockVerify / Shared-Gumbel) guarantees exact target
//     distribution for ANY causal drafter distribution as long as BlockVerify's
//     saved `d_draft_logits_local_` matches the exact drafter distribution.
//   - Independently env-gated:
//       1. `DS41_DSPARK_MK_INT8`:
//            unset -> ON for Gumbel / greedy / Gumbel-Top8 (`!save_draft_logits`),
//                     OFF for BlockVerify (`save_draft_logits`)
//            =1    -> ON for both Gumbel AND BlockVerify (with exact-matched
//                     `draft_logits_out`; still disabled when `p19c_online_moments`
//                     requires raw BF16 `M_v`)
//            =0    -> OFF everywhere
//       2. `DS41_DSPARK_DIRECT_MR`:
//            default ON (`1`) when ring Direct-MR is active. Wires Direct-MR QKV
//            AllGather + Direct-MR 1-Wave `wo_b` and MoE W2 into
//            `run_dspark_body_eager` (0-ULP bit-exact to legacy staging!).
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace ds41::dspark_diet_p20a {

#ifdef __CUDACC__
#define DS41_P20A_HD __host__ __device__ __forceinline__
#else
#define DS41_P20A_HD inline
#endif

// ----------------------------------------------------------------------------
// 1. Env Gates (all BINV=1 deterministic, independently toggleable)
// ----------------------------------------------------------------------------

// Returns: -1 if unset, 0 if explicitly disabled ("0"), 1 if explicitly enabled (!= "0")
inline int env_tristate(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}

inline bool env_bool_default(const char* name, bool def_val) noexcept {
    const int s = env_tristate(name);
    if (s < 0) return def_val;
    return s != 0;
}

// L2-resident INT8 Markov-256 head
//   - unset: ON for Gumbel/greedy/Gumbel-Top8 (!save_draft_logits), OFF for BlockVerify
//   - =1: ON for both Gumbel AND BlockVerify (exact-matched draft_logits_out),
//         cleanly disabled whenever p19c_online_eff needs raw BF16 M_v
//   - =0: OFF everywhere
inline bool should_use_dspark_mk_int8(
    bool save_draft_logits,
    bool p19c_online_eff,
    int env_override = -2
) noexcept {
    if (p19c_online_eff) return false;
    const int st = (env_override >= -1) ? env_override : env_tristate("DS41_DSPARK_MK_INT8");
    if (st == 0) return false;
    if (st == 1) return true;
    return !save_draft_logits;
}

// Direct-MR QKV AG + Direct-MR 1-Wave `wo_b` / MoE W2 in `run_dspark_body_eager`
inline bool env_dspark_direct_mr() noexcept {
    return env_bool_default("DS41_DSPARK_DIRECT_MR", true);
}

inline bool can_use_dspark_direct_mr_qkv(
    bool env_enabled,
    int world_size,
    bool decode_direct_mr_enabled,
    bool ring_ctrl_ready,
    bool ring_ds_ready,
    bool wave_sync_ready,
    bool finish_ag_hook_ready,
    size_t elems_per_rank,
    size_t slot_rx_bytes
) noexcept {
    return env_enabled &&
           ds41::tp::tp_feature_policy(world_size).direct_mr &&
           decode_direct_mr_enabled &&
           ring_ctrl_ready &&
           ring_ds_ready &&
           wave_sync_ready &&
           finish_ag_hook_ready &&
           (elems_per_rank > 0u) &&
           (elems_per_rank * sizeof(uint16_t) <= slot_rx_bytes);
}

inline bool can_use_dspark_direct_mr_1wave(
    bool env_enabled,
    int world_size,
    bool decode_direct_mr_enabled,
    bool ring_ctrl_ready,
    bool ring_ds_ready,
    bool wave_sync_ready,
    bool select_op_hook_ready,
    bool finish_ar_hook_ready,
    int M,
    int H
) noexcept {
    return env_enabled &&
           ds41::tp::tp_feature_policy(world_size).direct_mr &&
           decode_direct_mr_enabled &&
           ring_ctrl_ready &&
           ring_ds_ready &&
           wave_sync_ready &&
           select_op_hook_ready &&
           finish_ar_hook_ready &&
           (M >= 1 && M <= ds41::kMaxVerifyRows) &&
           (H == ds41::kHiddenSize);
}

// ----------------------------------------------------------------------------
// 2. Canonical Views
// ----------------------------------------------------------------------------

// Per-row symmetric INT8 quantized Markov-256 head `[V_local, D_mk]`
struct DsparkMkInt8HeadView {
    const int8_t* w_int8      = nullptr; // [vocab_local, d_mk] row-major, 16B aligned
    const float*  row_scale   = nullptr; // [vocab_local] FP32 symmetric scale = amax / 127.0f
    int           vocab_local = 0;
    int           d_mk        = 0;

    bool valid() const noexcept {
        return w_int8 != nullptr && row_scale != nullptr && vocab_local > 0 &&
               d_mk > 0 && ((d_mk & 7) == 0);
    }
};

// ----------------------------------------------------------------------------
// 3. Per-Row Symmetric INT8 Markov-256 Quantizer (Host & Device Bit-Identical)
// ----------------------------------------------------------------------------

DS41_P20A_HD float quantize_row_sym_int8_p20a(
    const float* row_in,
    int D_mk,
    int8_t* row_out
) noexcept {
    float amax = 0.0f;
    for (int d = 0; d < D_mk; ++d) {
        const float a = (row_in[d] < 0.0f) ? -row_in[d] : row_in[d];
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        for (int d = 0; d < D_mk; ++d) row_out[d] = 0;
        return 0.0f;
    }
    const float scale = amax / 127.0f;
    const float inv_scale = 127.0f / amax;
    for (int d = 0; d < D_mk; ++d) {
        const float scaled = row_in[d] * inv_scale;
        int qi = static_cast<int>(std::lrintf(scaled));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        row_out[d] = static_cast<int8_t>(qi);
    }
    return scale;
}

#undef DS41_P20A_HD

} // namespace ds41::dspark_diet_p20a
