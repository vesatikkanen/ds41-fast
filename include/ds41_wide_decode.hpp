#pragma once

// ============================================================================
// include/ds41_wide_decode.hpp — Active-128 Wide Decode Classification & Policy
//
// Decouples legal eager decode capacity (M = 193..512 when effective max_active_reqs > 64)
// from CUDA Graph capture capacity (kDecodeGraphMaxM = 192) and prompt/prefill classification:
//
//   - At default max_slots <= 64 (or explicit DS41_MAX_ACTIVE_REQUESTS <= 64):
//       * classify_forward() matches the legacy M <= 192 / M > 192 split bit-for-bit.
//       * wormhole_high_m_limit() stays strictly 192 (kMaxVerifyRows).
//       * fold_wide_decode_startup_agreement() is a strict no-op (bit-identical digest).
//   - When effective max_active_reqs > 64 (e.g. DS41_MAX_SLOTS=128 without a <=64 override) and decode_max_m > 192:
//       * M = 193..decode_max_m decode steps (no prompt length, no last-row/slice-tail/skip-head,
//         no vision chunk, no forced prefill class) classify as `wide_decode = true`,
//         `is_prefill_for_win = false`, `force_eager_decode = true` so they NEVER misclassify
//         into SP prefill or CED prefill, while keeping graph capture strictly at M <= 192.
//       * wormhole_high_m_limit() rises to min(decode_max_m, 512) for 4-wave Wormhole exactness.
//       * fold_wide_decode_startup_agreement() folds decode_max_m into StartupAgreement so all
//         ranks fail-closed on any decode_max_m mismatch.
//
// Zero CUDA-only dependencies so host unit tests can include this header directly.
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_m192_fast.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::wide_decode {

inline constexpr int kWideDecodeMaxM = 512;
static_assert(kWideDecodeMaxM >= kMaxVerifyRows && kWideDecodeMaxM <= 512,
              "kWideDecodeMaxM must cover [kMaxVerifyRows, 512]");
inline constexpr int kWideVerifyFastMaxM = 2048;
static_assert(kWideVerifyFastMaxM >= kWideDecodeMaxM && kWideVerifyFastMaxM <= 2048,
              "kWideVerifyFastMaxM must cover [kWideDecodeMaxM, 2048]");

// Active-128 extended CUDA Graph capture/replay for ordinary decode M = 193..512
// (`DS41_ACTIVE128_GRAPH`, default 1 on W == 4, 0 on W < 4; explicit "0" disables).
// Activates only when max_active_reqs > 64 and decode_max_m > 192 (0 B delta at <= 64 active).
inline bool parse_active128_graph(const char* v, bool by_default = false) noexcept {
    if (v == nullptr || v[0] == '\0') return by_default;
    return std::strcmp(v, "1") == 0;
}

inline bool env_active128_graph(int world_size = kWorldSize) noexcept {
    return parse_active128_graph(std::getenv("DS41_ACTIVE128_GRAPH"), world_size == kWorldSize);
}

// Negotiated Active-128 extended decode graph row ceiling. Returns min(decode_max_m, 512)
// ONLY when opt-in DS41_ACTIVE128_GRAPH=1 is active on an Active-128 TP4 BINV non-offload
// cluster with decode_max_m > 192; otherwise strictly returns kMaxVerifyRows (192).
inline constexpr int resolve_active_graph_max_m(
    bool active128_graph_env,
    int decode_max_m,
    int max_active_reqs,
    int world_size,
    bool binv_exact,
    bool nvme_offload
) noexcept {
    if (!active128_graph_env ||
        max_active_reqs <= kMaxActiveRequests ||
        decode_max_m <= kMaxVerifyRows ||
        world_size != kWorldSize ||
        !binv_exact ||
        nvme_offload) {
        return kMaxVerifyRows;
    }
    return std::min(decode_max_m, kWideDecodeMaxM);
}

struct ForwardClassInput {
    int      M                      = 0;
    int      graph_max_m            = kMaxVerifyRows;
    int      decode_max_m           = kMaxVerifyRows;
    int      max_active_reqs        = kMaxActiveRequests;
    uint32_t prompt_total_len       = 0u;
    bool     skip_head              = false;
    bool     last_only_head         = false;
    bool     slice_tails_head       = false;
    bool     vis_chunk_active       = false;
    bool     micro_forced_class     = false;
    bool     contiguous_single_slot = false;
    bool     explicit_wide_decode   = false;
    bool     allow_extended_graph   = false; // opt-in Active-128 extended graph (M = 193..512)
};

struct ForwardClass {
    bool short_scoring           = false;
    bool wide_decode             = false;
    bool is_prefill_for_win      = false;
    bool is_prefill_graph_gate   = false;
    bool graph_eligible_m        = false;
    bool extended_graph_eligible = false;
    bool force_eager_decode      = false;
};

inline constexpr ForwardClass classify_forward(const ForwardClassInput& in) noexcept {
    ForwardClass out{};
    const int graph_cap = (in.graph_max_m > 0) ? in.graph_max_m : kMaxVerifyRows;
    out.short_scoring =
        in.skip_head && (in.prompt_total_len == 0u) && (in.M <= graph_cap) &&
        (in.M == 1 || in.contiguous_single_slot);

    const bool has_prompt_markers =
        (in.prompt_total_len > 0u) || in.last_only_head || in.slice_tails_head ||
        out.short_scoring || in.vis_chunk_active || in.micro_forced_class;

    const int eff_decode_cap = std::min(in.decode_max_m, kWideDecodeMaxM);
    const bool wide_cap_active =
        (in.max_active_reqs > kMaxActiveRequests) && (eff_decode_cap > graph_cap);

    // Wide decode (M = 193..512) requires effective max_active_reqs > 64, decode_max_m > 192,
    // zero prompt/prefill markers, and either explicit engine wide-decode marking or a
    // multi-slot batch (so standalone single-slot contiguous raw-prefill tests still
    // classify as prefill unless explicitly marked wide_decode).
    out.wide_decode =
        wide_cap_active && !has_prompt_markers && !in.skip_head &&
        (in.M > graph_cap) && (in.M <= eff_decode_cap) &&
        (in.explicit_wide_decode || !in.contiguous_single_slot);

    out.is_prefill_for_win =
        (in.prompt_total_len > 0u) || in.last_only_head || in.slice_tails_head ||
        out.short_scoring || ((in.M > graph_cap) && !out.wide_decode);

    out.is_prefill_graph_gate =
        (in.prompt_total_len > 0u) || in.last_only_head || in.slice_tails_head ||
        out.short_scoring;

    out.graph_eligible_m = (in.M >= 1 && in.M <= graph_cap);
    // Keep wide_decode classification strictly at M > 192 so scoring/prompt behavior is unchanged;
    // extended_graph_eligible unlocks M = 193..512 graph capture only for multi-slot ordinary wide
    // decode when explicitly negotiated via DS41_ACTIVE128_GRAPH=1.
    out.extended_graph_eligible =
        in.allow_extended_graph && out.wide_decode && !in.contiguous_single_slot &&
        (in.M > graph_cap) && (in.M <= eff_decode_cap);
    out.force_eager_decode = out.wide_decode && !out.extended_graph_eligible;
    return out;
}

inline constexpr int wormhole_high_m_limit(int decode_max_m, int max_active_reqs) noexcept {
    if (max_active_reqs <= kMaxActiveRequests || decode_max_m <= kMaxVerifyRows) {
        return kMaxVerifyRows;
    }
    return std::min(decode_max_m, kWideDecodeMaxM);
}

// Negotiated ceiling for wide decode and Wide-Verify mHC-behind-AR overlap and 1-CTA fused
// Ring-mHC epilogue (M = 193..512). Returns min(decode_max_m, 512) for TP4 BINV decode/wide-verify
// (not forced prefill, not SP) when Active-128 widens decode_max_m > 192; otherwise strictly returns
// kMaxVerifyRows (192).
inline constexpr int wide_mhc_max_m_limit(
    int decode_max_m,
    int max_active_reqs,
    bool wide_mhc_policy,
    bool binv_exact,
    bool /*wide_tx_active*/,
    bool force_prefill_kernels,
    bool sp_active
) noexcept {
    if (!wide_mhc_policy || !binv_exact ||
        force_prefill_kernels || sp_active) {
        return kMaxVerifyRows;
    }
    return wormhole_high_m_limit(decode_max_m, max_active_reqs);
}

inline constexpr int g16_parts_max_rows(int base_g16_parts_max, int decode_max_m, int max_active_reqs) noexcept {
    if (base_g16_parts_max <= 0 || max_active_reqs <= kMaxActiveRequests || decode_max_m <= kMaxVerifyRows) {
        return base_g16_parts_max;
    }
    return std::max(base_g16_parts_max, std::min(decode_max_m, kWideDecodeMaxM));
}

inline constexpr uint64_t fold_wide_decode_startup_agreement(
    uint64_t digest, uint32_t max_active_reqs, int decode_max_m
) noexcept {
    if (max_active_reqs <= static_cast<uint32_t>(kMaxActiveRequests)) {
        return digest;
    }
    const uint64_t tag = 0x5749444544454300ULL |
                         (static_cast<uint64_t>(std::max(0, std::min(decode_max_m, kWideDecodeMaxM))) & 0x3FFULL);
    return (digest ^ tag) * 1099511628211ULL;
}

// Folds opt-in Active-128 extended graph cap into StartupAgreement. Strict no-op when
// active_graph_max_m <= kMaxVerifyRows (192), so default StartupAgreement digests are unchanged.
inline constexpr uint64_t fold_active128_graph_startup_agreement(
    uint64_t digest, int active_graph_max_m
) noexcept {
    if (active_graph_max_m <= kMaxVerifyRows) {
        return digest;
    }
    const uint64_t tag = 0x4131323847525000ULL |
                         (static_cast<uint64_t>(std::min(active_graph_max_m, kWideDecodeMaxM)) & 0x3FFULL);
    return (digest ^ tag) * 1099511628211ULL;
}

// Predicate for overlapping the generic 128-row shared expert (W1/W3+SwiGLU+quant + prequant W2)
// on auxiliary stream `s_aux_` during ordinary BINV TP4 wide decode (`M = 193..512`).
// Decouples side-stream scheduling from the `<= 192` decode fused-shared arithmetic cutoff so
// `M <= 192` is untouched and `M = 193..512` executes the exact same shared kernels on `s_aux_`
// (zero alias with routed W1/W3, zero `DenseRaw` staging, CUDA Graph fork/join safe).
struct WideSharedOverlapInput {
    int  M                     = 0;
    int  world_size            = 0;
    bool binv_exact            = false;
    bool sp_active             = false;
    bool force_prefill_kernels = false;
    bool nvme_offload_active   = false;
    bool wide_tx_active        = false; // exclude wide_verify transaction passes
    bool forward_is_prefill    = false; // ordinary decode only
    bool share_part_active     = false; // d_shared_out_ must not alias d_moe_out
    bool run_shared            = false;
    bool wide_sh_enabled       = false;
    bool aux_stream_ready      = false; // s_aux_ && ev_moe_in_ready_ && ev_shared_done_
    bool use_p13c_decode_moe   = false;
    bool prefill_sh_shape_ok   = false; // aligned generic 128-row shared W1/W3+SwiGLU+quant
    bool p13d_sh_ok            = false; // must be false so generic 128-row kernel runs
    bool dense_raw_needed      = false; // must be false so DenseRaw needs no shared staging
    bool scratch_ready         = false; // dedicated d_shared_act_fp8_/sc_ & non-aliasing d_shared_out_
};

inline constexpr bool wide_shared_side_stream_eligible(const WideSharedOverlapInput& in) noexcept {
    return (in.M > kMaxVerifyRows && in.M <= kWideDecodeMaxM) &&
           (in.world_size == kWorldSize) &&
           in.binv_exact &&
           !in.sp_active &&
           !in.force_prefill_kernels &&
           !in.nvme_offload_active &&
           !in.wide_tx_active &&
           !in.forward_is_prefill &&
           !in.share_part_active &&
           in.run_shared &&
           in.wide_sh_enabled &&
           in.aux_stream_ready &&
           in.use_p13c_decode_moe &&
           in.prefill_sh_shape_ok &&
           !in.p13d_sh_ok &&
           !in.dense_raw_needed &&
           in.scratch_ready;
}

// Exact tight upper bound on total dense expert tiles emitted by
// `rt_moe_split_sparse_dense_w1w3_kernel(sparse_cutoff, tile_m, max_tiles)`.
// Every dense expert has count n >= sparse_cutoff + 1 and emits t = ceil(n / tile_m) tiles:
//   - t = 1  => n >= sparse_cutoff + 1
//   - t >= 2 => n >= (t - 1) * tile_m + 1  => n / t >= (tile_m + 1) / 2
// Whenever 2 * (sparse_cutoff + 1) <= tile_m + 1 (e.g. cutoff=16, tile=128 => 34 <= 129),
// every dense expert satisfies n >= (sparse_cutoff + 1) * t, so summing over all dense experts
// yields sum(t) <= floor((M * topk) / (sparse_cutoff + 1)). For larger cutoffs, dividing by
// min(sparse_cutoff + 1, (tile_m + 1) / 2) remains a strict mathematical upper bound.
inline constexpr int dense_expert_tile_upper_bound(
    int M,
    int topk = kTopK,
    int sparse_cutoff = 16,
    int tile_m = 128,
    int max_tiles = 4096
) noexcept {
    if (M <= 0 || topk <= 0 || tile_m <= 0 || max_tiles <= 0) return 1;
    const int min_dense_n = (sparse_cutoff >= 0) ? (sparse_cutoff + 1) : 1;
    const int min_per_tile_multi = std::max(1, (tile_m + 1) / 2);
    const int denom = (min_dense_n <= min_per_tile_multi) ? min_dense_n : min_per_tile_multi;
    const int64_t total_pairs = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    const int64_t bound = total_pairs / static_cast<int64_t>(denom);
    return (bound < 1) ? 1 : static_cast<int>(std::min<int64_t>(bound, max_tiles));
}

// Ordinary wide decode (`M = 193..512`) and Wide-Verify (`M = 193..min(wide_row_cap, 2048)`)
// local (unsharded) fused QKV-A + post-norms + 128x128 fused wq_b+RoPE gate. Explicitly keeps
// QKV row-sharding capped at <= 192 (wire overhead exceeds DRAM savings at M > 192), honors
// DS41_DECODE_M192_FAST kQkv, and requires BINV=1, prefill_attn_opt, non-prefill, non-SP,
// non-forced-prefill, and a negotiated cap > 192.
inline constexpr bool wide_local_qkv_eligible(
    unsigned m192_mask,
    int M,
    int decode_max_m,
    bool forward_is_prefill,
    bool force_prefill_kernels,
    bool sp_active,
    bool binv_exact,
    bool prefill_attn_opt,
    bool wide_forward_active = false,
    int wide_row_cap = 0
) noexcept {
    const int cap = wide_forward_active
        ? std::min(wide_row_cap, kWideVerifyFastMaxM)
        : std::min(decode_max_m, kWideDecodeMaxM);
    return ((m192_mask & ds41::m192_fast::kQkv) != 0u) &&
           !forward_is_prefill &&
           !force_prefill_kernels &&
           !sp_active &&
           binv_exact &&
           prefill_attn_opt &&
           (M > kMaxVerifyRows) &&
           (M <= cap);
}

// Ordinary wide decode (`M = 193..512`) and Wide-Verify (`M = 193..min(wide_row_cap, 2048)`)
// optimized BF16 router gate projection gate (`launch_prefill_bf16_opt<false, 2>` / `unroll2`,
// 64x128x64 ascending-K MMA — bit-identical to M = 33..192 and launch_linear_dense<false, 2>).
// Single-CTA TopK+CSR stays <= 192 so M > 192 continues using the wide tiled CSR path.
inline constexpr bool wide_router_bf16_opt_eligible(
    unsigned m192_mask,
    int M,
    int decode_max_m,
    bool forward_is_prefill,
    bool force_prefill_kernels,
    bool sp_active,
    bool binv_exact,
    bool tc_decode_gemv,
    bool prefill_attn_opt,
    bool wide_forward_active = false,
    int wide_row_cap = 0
) noexcept {
    const int cap = wide_forward_active
        ? std::min(wide_row_cap, kWideVerifyFastMaxM)
        : std::min(decode_max_m, kWideDecodeMaxM);
    return ((m192_mask & ds41::m192_fast::kRouter) != 0u) &&
           tc_decode_gemv &&
           prefill_attn_opt &&
           !forward_is_prefill &&
           !force_prefill_kernels &&
           !sp_active &&
           binv_exact &&
           (M > kMaxVerifyRows) &&
           (M <= cap);
}

// Wide-Verify BF16 router 2x stage-unrolled K-loop selector (`M > 192`, N=384, K=5120,
// 0-ULP bit-exact with baseline 64x128x64). Leaves ordinary decode and prefill schedules unchanged.
inline constexpr bool wide_router_use_unroll2(
    bool wide_forward_active,
    int M_router,
    int N,
    int K
) noexcept {
    return wide_forward_active &&
           (M_router > kMaxVerifyRows) &&
           (N == kNumRoutedExperts) &&
           (K == kHiddenSize);
}

// Wide-Verify sized TMA W1/W3 bucket queue gate (`<=16 P13C`, `17..32 M32 TMA`, `33..64 M64 TMA`,
// `65+ M96 TMA` with `whole_small_only=true`). Strictly scoped to eager `wide_forward_in_progress_`
// passes (`M = 193..min(wide_row_cap, 2048)`), leaving ordinary decode and prefill untouched.
inline constexpr bool wide_verify_sized_w1w3_eligible(
    int M,
    int wide_row_cap,
    int layer_id,
    bool wide_forward_active,
    bool nvme_offload_active
) noexcept {
    const int cap = std::min(wide_row_cap, kWideVerifyFastMaxM);
    return wide_forward_active &&
           !nvme_offload_active &&
           (layer_id >= 0 && layer_id < kNumLayers) &&
           (M > kMaxVerifyRows) &&
           (M <= cap);
}

// Wide-Verify certified tiled G16 LM-head cap: keep certified tiled G16 active across
// M_head = 1..1024 (16 x 64-row G16 passes, matching silicon timing), while M_head = 1025..2048
// uses single-read BF16 Tensor Core `run_wide_dense_lm_head` (4,096-row strips inside existing
// d_logits_local_, zero extra VRAM, 0-ULP bit-identical).
inline constexpr int kWideVerifyG16MaxM = 1024;
static_assert(kWideVerifyG16MaxM >= kWideDecodeMaxM && kWideVerifyG16MaxM <= kWideVerifyFastMaxM,
              "kWideVerifyG16MaxM must lie in [kWideDecodeMaxM, kWideVerifyFastMaxM]");

inline constexpr bool wide_verify_g16_eligible(
    int M_head,
    int wide_row_cap
) noexcept {
    const int cap = std::min(wide_row_cap, kWideVerifyG16MaxM);
    return (M_head >= 1) && (M_head <= cap);
}

// Ordinary eager target-head argmax packed candidate transfer (`d_lm_arg_local_` ->
// pinned `h_lm_arg_out_`), avoiding two pageable host vectors and host repacking for
// M_head = 193..lm_arg_cap_ (up to 512 when Active-128 decode_max_m > 192).
inline constexpr bool eager_packed_lm_arg_eligible(
    int M_head,
    int lm_arg_cap,
    bool has_lm_arg_local,
    bool has_lm_arg_out
) noexcept {
    return has_lm_arg_local && has_lm_arg_out && (M_head >= 1) && (M_head <= lm_arg_cap);
}

} // namespace ds41::wide_decode
