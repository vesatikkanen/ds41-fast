#pragma once
// ============================================================================
// include/ds41_plan_before_draft.hpp — Pre-Draft Subset & Block Planner
//   (DS41_PLAN_BEFORE_DRAFT, opt-in default 0, 100% Lossless / TVD=0 / BINV=1)
//
// "Plan twice, pay for one launch":
//   Before launching DSpark on a concurrent decode wave (B = 2..64), decides
//   WHICH subset of N slots enters neural drafting and WHICH body block size
//   b in {2, 3, 5, 7} (or N = 0 roots/copy-only) maximizes expected throughput
//
//     (sum_i w_i + sum_{i,j} w_i * S_{i,j}) / (t_body(N, b) + t_target(M, ctx))
//
//   using per-slot right-censored survival priors shrunk toward pooled rates
//   (32 prior observations, per-step exponential decay, monotone non-increasing,
//   zero workload labels), a 2% improvement margin + 2-step hysteresis on (N, b),
//   and a bounded fairness bonus so no slot starves.
//
// Replaces the hard B = 17..31 -> 64 pre-draft clamp with measured-cost bucket
// evaluation across {48, 56, 64, 80, 96, 128, 160, 192} and legal roots.
// Only selected slots commit to neural drafting; unselected slots retain their
// mandatory root (and any free copy) with zero DSpark body rows paid. Post-draft
// confidence pruning still runs over the already-paid prefixes.
//
// Safety Invariants:
//   - Rank 0 owns the plan; workers consume the exact same ordered draft/verify
//     commands with zero wire protocol changes.
//   - Target sampler remains sole authority (0-ULP / TVD=0 under Shared-Gumbel
//     and greedy verification; bypassed in exact Block/Token BINV=1 mode).
//   - Strictly causal: never reads wall clocks or future target draws.
// ============================================================================

#include "ds41_config.h"
#include "ds41_dspark_tile.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::plan_before_draft {

inline constexpr int   kMaxDepth              = 7;      // DSpark depths 1..7 (kLongBlk)
inline constexpr int   kMaxBatch              = ds41::kMaxSlots; // 128
inline constexpr float kPriorWeight           = 32.0f;  // shrinkage weight toward pooled conditional rates
inline constexpr float kSlotDecay             = 0.90f;  // per-step exponential decay on per-slot counts
inline constexpr float kPooledDecay           = 0.995f; // slow decay on pooled cluster-wide counts
inline constexpr float kDefaultSwitchMargin   = 0.02f;  // 2% improvement required to switch (N, b)
inline constexpr int   kDefaultHysteresis     = 2;      // 2 consecutive steps required to commit switch
inline constexpr float kFairnessPerSkip          = 0.03f;  // bounded additive survival bonus per skipped step
inline constexpr float kMaxFairnessBonus         = 0.18f;  // hard cap so fairness never starves high-value slots
inline constexpr int   kFairnessForceProbeAge    = 16;     // periodic re-probe age so a recovering slot is re-measured
inline constexpr uint16_t kZeroDraftProbeInterval = 16u;   // break absorbing N=0 after 16 consecutive zero-draft steps
inline constexpr int   kZeroDraftProbeMaxSlots   = 16;     // rotating probe width (<= 48 body rows @ b=3)
inline constexpr int   kZeroDraftProbeMaxK       = 3;      // K<=3 stays inside short block (no bit-31 override needed)

// Default neutral pooled conditional acceptance priors by depth 0..6 (zero workload labels).
inline constexpr std::array<float, kMaxDepth> kDefaultCondPrior = {
    0.76f, 0.72f, 0.68f, 0.64f, 0.60f, 0.56f, 0.52f
};

// DS41_PLAN_BEFORE_DRAFT (default 0, opt-in, rank 0):
//   unset / "" / "0"  off (100% unchanged legacy pre-draft planning)
//   "1"               on  (pre-draft subset & block planner)
//   anything else     off, with a warning on stderr
inline bool parse_enabled(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}

inline bool enabled_from_env() noexcept {
    const char* v = std::getenv("DS41_PLAN_BEFORE_DRAFT");
    if (!value_recognised(v)) {
        std::fprintf(stderr, "[ds41_engine] DS41_PLAN_BEFORE_DRAFT is neither 0 nor 1, the default stays\n");
        return false;
    }
    return parse_enabled(v);
}

// ============================================================================
// Pooled & Per-Slot Right-Censored Survival Priors
// ============================================================================

struct PooledPrior {
    std::array<float, kMaxDepth> hits{};
    std::array<float, kMaxDepth> risk{};

    PooledPrior() noexcept { reset(); }

    void reset() noexcept {
        for (int d = 0; d < kMaxDepth; ++d) {
            risk[static_cast<size_t>(d)] = kPriorWeight;
            hits[static_cast<size_t>(d)] = kPriorWeight * kDefaultCondPrior[static_cast<size_t>(d)];
        }
    }

    // Strictly right-censored update: accepted < verified records 1 failure at depth `accepted`;
    // accepted == verified (capped success) leaves depths >= verified untouched!
    void observe(int verified, int accepted) noexcept {
        const int v = std::clamp(verified, 0, kMaxDepth);
        const int a = std::clamp(accepted, 0, v);
        if (v <= 0) return;
        for (int d = 0; d < v; ++d) {
            if (d > a) break;
            const size_t idx = static_cast<size_t>(d);
            risk[idx] = std::max(kPriorWeight * 0.5f, risk[idx] * kPooledDecay) + 1.0f;
            hits[idx] = std::min(risk[idx], hits[idx] * kPooledDecay + (d < a ? 1.0f : 0.0f));
        }
    }

    float cond_rate(int depth_0based) const noexcept {
        const int d = std::clamp(depth_0based, 0, kMaxDepth - 1);
        const size_t idx = static_cast<size_t>(d);
        if (risk[idx] <= 1e-6f) return kDefaultCondPrior[idx];
        return std::clamp(hits[idx] / risk[idx], 0.0f, 1.0f);
    }
};

struct SlotSurvivalPrior {
    std::array<float, kMaxDepth> hits{};
    std::array<float, kMaxDepth> risk{};
    uint16_t skipped_steps = 0u;

    void reset() noexcept {
        hits.fill(0.0f);
        risk.fill(0.0f);
        skipped_steps = 0u;
    }

    // Strictly right-censored per-slot observation:
    //   - Depths 0 .. accepted-1: reached and accepted (hits += 1, risk += 1)
    //   - Depth `accepted` (ONLY if accepted < verified): reached and rejected (risk += 1)
    //   - Depths > accepted or >= verified (capped successes!): NEVER penalized as failures!
    void observe(int verified, int accepted) noexcept {
        const int v = std::clamp(verified, 0, kMaxDepth);
        const int a = std::clamp(accepted, 0, v);
        if (v <= 0) return;
        for (int d = 0; d < kMaxDepth; ++d) {
            const size_t idx = static_cast<size_t>(d);
            hits[idx] *= kSlotDecay;
            risk[idx] *= kSlotDecay;
        }
        for (int d = 0; d < a; ++d) {
            const size_t idx = static_cast<size_t>(d);
            hits[idx] += 1.0f;
            risk[idx] += 1.0f;
        }
        if (a < v) {
            risk[static_cast<size_t>(a)] += 1.0f;
        }
        skipped_steps = 0u;
    }

    void note_skipped() noexcept {
        if (skipped_steps < 65000u) ++skipped_steps;
    }

    void note_drafted() noexcept {
        skipped_steps = 0u;
    }

    // Fill monotone non-increasing joint survival S[d] = Pr(first d+1 proposals all accepted),
    // shrunk toward `pooled` with `prior_weight` virtual observations.
    void fill_joint_survival(float out[kMaxDepth], const PooledPrior& pooled,
                             float prior_weight = kPriorWeight) const noexcept {
        const float pw = std::max(1e-3f, prior_weight);
        float prod = 1.0f;
        for (int d = 0; d < kMaxDepth; ++d) {
            const size_t idx = static_cast<size_t>(d);
            const float p0 = pooled.cond_rate(d);
            const float pc = std::clamp((pw * p0 + hits[idx]) / (pw + risk[idx]), 0.0f, 1.0f);
            prod = std::clamp(prod * pc, 0.0f, prod);
            out[d] = prod;
        }
    }

    // Bounded fairness bonus for slots skipped from neural drafting.
    float fairness_bonus() const noexcept {
        return std::min(kMaxFairnessBonus, kFairnessPerSkip * static_cast<float>(skipped_steps));
    }
};

// ============================================================================
// Pure Pre-Draft Planner Input / Output / Hysteresis State
// ============================================================================

struct SlotInput {
    int      max_k              = 0;     // hard K cap (remaining tokens / context / explicit K)
    int      free_copy_k        = 0;     // length of already-available free copy (0 = none)
    float    free_copy_expected = 0.0f;  // expected extra tokens from free copy (0 = root-only)
    float    finish_weight      = 1.0f;  // positive token weight (finish_weights or 1.0)
    float    fairness_bonus     = 0.0f;  // bounded additive bonus for skipped slots
    uint16_t skipped_steps      = 0u;    // consecutive skipped steps (triggers re-probe at kFairnessForceProbeAge)
    bool     allow_neural       = true;  // false if slot cannot enter neural draft (probe/copy-only/etc.)
    float    joint_surv[kMaxDepth]{};    // monotone non-increasing S_{i, 1..kMaxDepth}
};

struct PlanLimits {
    int   max_verify_rows    = ds41::profiled_budget::kExtMaxRows; // hard verify M cap (e.g. 192)
    int   max_body_rows      = ds41::kDsparkRouterRows;            // hard DSpark body D = N * b cap (e.g. 192..256)
    int   max_draft_k        = kMaxDepth;                          // engine draft_max_k (e.g. 5 or 7)
    int   configured_c16_blk = ds41::conc_unify::kUnifyC16ShortBlk;// DS41_DSPARK_C16_BLK (0, 2, or 3)
    bool  use_causal_refiner = false;
    bool  wide_step_by_chats = false; // DS41_DSPARK_BLK_BY_CHATS
    bool  allow_b2           = false; // true only when b=2 short block is configured/allowed
    bool  allow_b3           = true;
    bool  allow_b5           = true;
    bool  allow_b7           = true;
    float mean_ctx           = 0.0f;
    float switch_margin      = kDefaultSwitchMargin;   // 2% margin over incumbent (N, b)
    int   hysteresis_steps   = kDefaultHysteresis;     // 2 consecutive steps to switch (N, b)
};

struct HysteresisState {
    int      last_b            = 0;  // batch size B of last step
    int      last_n            = -1; // incumbent neural subset size N (-1 = unset)
    int      last_blk          = 0;  // incumbent body block b
    int      pending_n         = -1;
    int      pending_blk       = 0;
    int      pending_streak    = 0;
    uint16_t zero_draft_streak = 0u; // consecutive N=0 steps with uncovered neural-eligible slots
    uint16_t zero_probe_cursor = 0u; // rotating start slot for periodic N=0 recovery probes

    void reset() noexcept {
        last_b = 0;
        last_n = -1;
        last_blk = 0;
        pending_n = -1;
        pending_blk = 0;
        pending_streak = 0;
        zero_draft_streak = 0u;
        zero_probe_cursor = 0u;
    }
};

struct PreDraftPlan {
    int              chosen_n              = 0;    // selected neural subset size N
    int              chosen_blk            = 0;    // selected body block b in {0, 2, 3, 5, 7}
    int              actual_body_blk       = 0;    // exact GPU DSpark body block resolved for (N, max_k)
    int              chosen_m              = 0;    // planned verify rows M
    int              body_rows_d           = 0;    // D = sum(tile_n * tile_blk) across executed tiles
    int              step_c16_blk          = 0;    // short-block cap to pass to compaction/draft (0 = lifted)
    int              physical_blk_override = 0;    // 2 when genuine physical block-2 wire override applies, else 0
    float            expected_tokens       = 0.0f; // B_weighted + expected draft tokens
    float            step_ms               = 0.0f; // modeled total step ms (body + rollout + verify + host)
    float            expected_tps          = 0.0f; // 1000 * expected_tokens / step_ms
    bool             switched_regime       = false;// true when (N, b) changed from incumbent
    std::vector<int> slot_k;                       // per-slot neural K cap (0 => skip neural, keep root/copy!)
};

// Exact modeled step time given exact tiled DSpark body rows `body_rows_d`.
// Matches CostTable::step_ms(M, B, B, mean_ctx) identically at (body_rows_d = B * 5).
inline float modeled_step_ms_for_body(
    int body_rows_d,
    int m_rows,
    int batch_b,
    float mean_ctx,
    const ds41::profiled_budget::CostTable& cost
) noexcept {
    const float ctx = std::isfinite(mean_ctx)
        ? std::max(0.0f, std::min(mean_ctx, cost.ctx_max_tokens))
        : 0.0f;
    const float fwd_ms = cost.forward_ms(m_rows, batch_b);
    const float ctx_ms = cost.ctx_ms_per_1k * ctx / 1000.0f;
    const float draft_ms = (body_rows_d > 0)
        ? (cost.overhead_per_draft_ms *
           (static_cast<float>(body_rows_d) / static_cast<float>(ds41::kDsparkBlockSize)))
        : 0.0f;
    return std::max(1.0f, fwd_ms + cost.overhead_ms + draft_ms + ctx_ms);
}

// Exact modeled step time for (N neural slots, actual_blk body block, M verify rows, B roots).
// Matches CostTable::step_ms(M, B, B, mean_ctx) identically at (N = B, actual_blk = 5).
inline float modeled_step_ms(
    int n_neural,
    int actual_body_blk,
    int m_rows,
    int batch_b,
    float mean_ctx,
    const ds41::profiled_budget::CostTable& cost
) noexcept {
    const int body_d = (n_neural > 0 && actual_body_blk > 0) ? (n_neural * actual_body_blk) : 0;
    return modeled_step_ms_for_body(body_d, m_rows, batch_b, mean_ctx, cost);
}

// Exact runtime GPU DSpark body block for a single <= 64-lane tile, matching
// `src/runtime/32_dspark_draft.cuh:252-258` verbatim:
//   `dspark_cfg_.c16_blk` (`configured_c16_blk`) is fixed at boot, so a tile of
//   >= 8 lanes with `max_k <= configured_c16_blk` runs `configured_c16_blk` (2 or 3)
//   and NEVER models a 2-row body when `configured_c16_blk` is 3 (or 0 -> 5).
inline int runtime_tile_dspark_body_blk(
    int tile_n,
    int max_k,
    bool use_causal_refiner,
    int configured_c16_blk,
    int max_body_rows,
    bool wide_step,
    int physical_blk_override = 0
) noexcept {
    if (tile_n <= 0 || max_k <= 0) return 0;
    const int step_chats = wide_step
        ? std::max(tile_n, ds41::predraft_p27d::kC16ShortBlkMinBatch)
        : tile_n;
    const int short_blk = ds41::predraft_p27d::resolve_c16_short_blk(
        step_chats, configured_c16_blk, /*binv_exact_bv_step=*/false);
    return ds41::predraft_p27d::resolve_dspark_body_blk(
        tile_n, max_k, use_causal_refiner, short_blk, max_body_rows, wide_step, physical_blk_override);
}

// Exact tiled DSpark body rows across fast-body-bounded tiles (<= 64 lanes @ b=2/3,
// <= 32 lanes @ b=5, <= 24 lanes @ b=7; every tile <= 192 body rows).
inline int tiled_dspark_body_rows(
    int n_slots,
    int max_k,
    bool use_causal_refiner,
    int configured_c16_blk,
    int max_body_rows,
    bool wide_mark,
    int* out_primary_blk = nullptr,
    int physical_blk_override = 0
) noexcept {
    if (n_slots <= 0 || max_k <= 0) {
        if (out_primary_blk) *out_primary_blk = 0;
        return 0;
    }
    const int tile_cap = ds41::dspark_tile::resolve_dispatch_tile_cap(
        n_slots, max_k, use_causal_refiner, configured_c16_blk, max_body_rows,
        /*binv_exact_bv_step=*/false, wide_mark, physical_blk_override);
    int total_d = 0;
    int primary_blk = 0;
    int rem = n_slots;
    while (rem > 0) {
        const int tile_n = std::min(rem, tile_cap);
        const int tile_blk = runtime_tile_dspark_body_blk(
            tile_n, max_k, use_causal_refiner, configured_c16_blk, max_body_rows,
            wide_mark, physical_blk_override);
        if (primary_blk == 0) primary_blk = tile_blk;
        total_d += tile_n * tile_blk;
        rem -= tile_n;
    }
    if (out_primary_blk) *out_primary_blk = primary_blk;
    return total_d;
}

// Resolve explicit operator per-slot draft depth cap for plan_before_draft so explicit low
// DS41_SPEC_K (< 5) or explicit DS41_B18_MAX_K_C4/C8/C16 / DS41_B18_BUDGET_C4/C8/C16 overrides
// are always respected, while default DS41_SPEC_K=5 (with draft_max_k=7 and no explicit B18
// override) preserves full depth exploration up to `draft_max_k` across B=2..128.
inline int resolve_operator_k_cap(
    int batch_size,
    int base_spec_k_cap,
    int draft_max_k,
    int explicit_b18_max_k,    // < 0 when unset
    int explicit_b18_budget    // < 0 when unset
) noexcept {
    int cap = std::min(draft_max_k, kMaxDepth);
    if (base_spec_k_cap < ds41::kDsparkBlockSize) {
        cap = std::min(cap, std::max(0, base_spec_k_cap));
    }
    if (explicit_b18_max_k >= 0) {
        cap = std::min(cap, explicit_b18_max_k);
    }
    if (explicit_b18_budget >= 0 && batch_size > 0) {
        cap = std::min(cap, std::max(0, explicit_b18_budget - batch_size));
    }
    return std::max(0, cap);
}

inline int parse_optional_ranged_env(const char* name, int min_val, int max_val = 256) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return -1;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw) return -1;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' || v < static_cast<long>(min_val) || v > static_cast<long>(max_val)) return -1;
    return static_cast<int>(v);
}

inline int explicit_b18_max_k_from_env(int batch_size) noexcept {
    if (batch_size >= 12) return parse_optional_ranged_env("DS41_B18_MAX_K_C16", 0, 256);
    if (batch_size >= 6)  return parse_optional_ranged_env("DS41_B18_MAX_K_C8", 0, 256);
    if (batch_size >= 3)  return parse_optional_ranged_env("DS41_B18_MAX_K_C4", 0, 256);
    return -1;
}

// Mirrors GlobalScoredPrefixBudget::row_budget() interpolation/extrapolation and [min_val, 256]
// validation for DS41_B18_BUDGET_C2/C4/C8/C16, returning -1 ONLY when no anchor applicable to
// `batch_size` is explicitly and validly set.
inline int explicit_b18_budget_from_env(int batch_size, int verify_rows_cap = ds41::profiled_budget::kWideMaxRows) noexcept {
    if (batch_size < 2) return -1;
    if (batch_size == 2) return parse_optional_ranged_env("DS41_B18_BUDGET_C2", 2, 256);
    if (batch_size < 4) {
        const int b2 = parse_optional_ranged_env("DS41_B18_BUDGET_C2", 2, 256);
        const int b4 = parse_optional_ranged_env("DS41_B18_BUDGET_C4", 4, 256);
        if (b2 < 0 && b4 < 0) return -1;
        const int eb2 = (b2 >= 0) ? b2 : 12;
        const int eb4 = (b4 >= 0) ? b4 : 20;
        return std::max(batch_size, eb2 + ((batch_size - 2) * (eb4 - eb2) + 1) / 2);
    }
    if (batch_size == 4) return parse_optional_ranged_env("DS41_B18_BUDGET_C4", 4, 256);
    if (batch_size == 8) return parse_optional_ranged_env("DS41_B18_BUDGET_C8", 8, 256);
    if (batch_size < 8) {
        const int b4 = parse_optional_ranged_env("DS41_B18_BUDGET_C4", 4, 256);
        const int b8 = parse_optional_ranged_env("DS41_B18_BUDGET_C8", 8, 256);
        if (b4 < 0 && b8 < 0) return -1;
        const int eb4 = (b4 >= 0) ? b4 : 20;
        const int eb8 = (b8 >= 0) ? b8 : 24;
        return std::max(batch_size, eb4 + ((batch_size - 4) * (eb8 - eb4) + 2) / 4);
    }
    if (batch_size == 16) return parse_optional_ranged_env("DS41_B18_BUDGET_C16", 16, 256);
    const int b8  = parse_optional_ranged_env("DS41_B18_BUDGET_C8",  8, 256);
    const int b16 = parse_optional_ranged_env("DS41_B18_BUDGET_C16", 16, 256);
    if (b8 < 0 && b16 < 0) return -1;
    const int eb8  = (b8  >= 0) ? b8  : 24;
    const int eb16 = (b16 >= 0) ? b16 : 64;
    if (batch_size < 16) {
        return std::max(batch_size, eb8 + ((batch_size - 8) * (eb16 - eb8) + 4) / 8);
    }
    const int tail_slope = std::max(1, (eb16 - eb8 + 4) / 8);
    return std::min(verify_rows_cap, std::max(batch_size, eb16 + tail_slope * (batch_size - 16)));
}

namespace detail {

struct CandidateEval {
    bool             valid                 = false;
    int              n                     = 0;
    int              actual_n              = 0;
    int              blk                   = 0;
    int              actual_body_blk       = 0;
    int              physical_blk_override = 0;
    int              m                     = 0;
    int              body_d                = 0;
    float            expected              = 0.0f;
    float            step_ms               = 0.0f;
    float            rate_tok_per_ms       = 0.0f;
    std::vector<int> slot_k;
};

// Largest feasible row count <= min(rows, verify_cap) (or B itself) so copy-only plans never
// credit rows that profiled_budget::plan will snap away.
inline int largest_feasible_rows_le(int rows, int B, int verify_cap) noexcept {
    const int hi = std::min(rows, verify_cap);
    for (int m = hi; m >= B; --m) {
        if (m == B || ds41::profiled_budget::feasible_rows_ext(m, verify_cap)) return m;
    }
    return B;
}

// Strict weak ordering for finite descending values with deterministic rotation tie-break.
inline bool descending_finite_better(double a_val, int a_rot, double b_val, int b_rot) noexcept {
    if (a_val != b_val) return a_val > b_val;
    return a_rot < b_rot;
}

// Accumulates free-copy rows and expected credit across unselected slots within
// `free_budget = max(0, verify_cap - B)`, prioritizing highest expected tokens per row
// (strict weak ordering with rotating tie-break) so clipped rows NEVER retain unclipped credit.
inline void accumulate_bounded_free_copies(
    const SlotInput* slots,
    const bool* selected,
    int B,
    int free_budget,
    int rot,
    int& out_rows,
    double& out_expected
) noexcept {
    out_rows = 0;
    out_expected = 0.0;
    if (free_budget <= 0 || B <= 0) return;
    struct FreeItem {
        int    fk;
        double clamped_exp;
        double rate;
        int    rot_order;
    };
    FreeItem items[kMaxBatch];
    int n_items = 0;
    int total_fk = 0;
    for (int i = 0; i < B && n_items < kMaxBatch; ++i) {
        if (selected && selected[i]) continue;
        const int fk = slots[i].free_copy_k;
        if (fk <= 0) continue;
        const float w = (std::isfinite(slots[i].finish_weight) && slots[i].finish_weight > 0.0f)
            ? slots[i].finish_weight : 1.0f;
        const double raw_exp = std::isfinite(slots[i].free_copy_expected)
            ? static_cast<double>(slots[i].free_copy_expected) : 0.0;
        const double clamped = std::clamp(raw_exp, 0.0, static_cast<double>(fk));
        const double w_exp   = static_cast<double>(w) * clamped;
        items[n_items++] = {fk, w_exp, w_exp / static_cast<double>(fk), (i - rot + B) % B};
        total_fk += fk;
    }
    if (n_items == 0) return;
    if (total_fk <= free_budget) {
        for (int k = 0; k < n_items; ++k) {
            out_rows     += items[k].fk;
            out_expected += items[k].clamped_exp;
        }
        return;
    }
    std::sort(items, items + n_items, [](const FreeItem& a, const FreeItem& b) {
        return descending_finite_better(a.rate, a.rot_order, b.rate, b.rot_order);
    });
    int rem = free_budget;
    for (int k = 0; k < n_items && rem > 0; ++k) {
        const int take = std::min(items[k].fk, rem);
        out_rows     += take;
        out_expected += items[k].clamped_exp * (static_cast<double>(take) / static_cast<double>(items[k].fk));
        rem -= take;
    }
}

// Evaluate one candidate (N, b): select top-N neural slots by incremental survival over their free
// alternative (+ bounded fairness bonus), then run exact monotone greedy verify-row allocation
// across every feasible verify bucket M <= verify_cap!
inline CandidateEval eval_candidate(
    const SlotInput* slots,
    int B,
    int cand_n,
    int cand_blk,
    const PlanLimits& lim,
    const ds41::profiled_budget::CostTable& cost,
    uint64_t epoch
) {
    CandidateEval out{};
    out.n = cand_n;
    out.blk = cand_blk;
    out.slot_k.assign(static_cast<size_t>(B), 0);

    const int cost_row_cap = cost.allow_wide_rows
        ? ds41::profiled_budget::kWideMaxRows
        : ds41::profiled_budget::kExtMaxRows;
    const int verify_cap = std::max(B, std::min(lim.max_verify_rows, cost_row_cap));
    const int rot = static_cast<int>(epoch % static_cast<uint64_t>(B));

    // Base expected tokens (all B roots + bounded free copies for non-neural slots).
    double root_expected = 0.0;
    for (int i = 0; i < B; ++i) {
        const float w = (std::isfinite(slots[i].finish_weight) && slots[i].finish_weight > 0.0f)
            ? slots[i].finish_weight : 1.0f;
        root_expected += static_cast<double>(w);
    }

    // N == 0: roots-only / copy-only (zero DSpark launch!).
    // Snap total rows to the largest feasible verify bucket <= min(B + raw_free, verify_cap)
    // so copy-only plans never take phantom credit for rows that profiled_budget snaps away.
    if (cand_n == 0) {
        int raw_free_rows = 0;
        for (int i = 0; i < B; ++i) {
            if (slots[i].free_copy_k > 0) raw_free_rows += slots[i].free_copy_k;
        }
        const int feasible_target = largest_feasible_rows_le(B + raw_free_rows, B, verify_cap);
        int base_free_rows = 0;
        double base_free_exp = 0.0;
        accumulate_bounded_free_copies(
            slots, /*selected=*/nullptr, B, std::max(0, feasible_target - B), rot,
            base_free_rows, base_free_exp);
        const int base_rows = B + base_free_rows;
        const double base_expected = root_expected + base_free_exp;
        const float ms = modeled_step_ms_for_body(0, base_rows, B, lim.mean_ctx, cost);
        out.valid           = true;
        out.actual_body_blk = 0;
        out.m               = base_rows;
        out.body_d          = 0;
        out.expected        = static_cast<float>(base_expected);
        out.step_ms         = ms;
        out.rate_tok_per_ms = static_cast<float>(base_expected / static_cast<double>(ms));
        return out;
    }

    if (cand_blk <= 0 || cand_blk > lim.max_draft_k) return out;

    // Rank neural-eligible slots by incremental survival up to min(cand_blk, max_k) over free alternative.
    struct RankItem {
        int   idx;
        float score;
        int   rot_order;
    };
    RankItem ranked[kMaxBatch];
    int n_rank = 0;
    for (int i = 0; i < B && n_rank < kMaxBatch; ++i) {
        const SlotInput& s = slots[i];
        if (!s.allow_neural) continue;
        const int cap_i = std::min({cand_blk, s.max_k, kMaxDepth});
        if (cap_i <= 0) continue;
        const float w = (std::isfinite(s.finish_weight) && s.finish_weight > 0.0f) ? s.finish_weight : 1.0f;
        float neural_exp = 0.0f;
        float prev_s = 1.0f;
        for (int d = 0; d < cap_i; ++d) {
            const float raw = std::isfinite(s.joint_surv[d]) ? s.joint_surv[d] : 0.0f;
            const float sj  = std::clamp(raw, 0.0f, prev_s);
            prev_s = sj;
            neural_exp += sj;
        }
        const float free_exp = (s.free_copy_k > 0 && std::isfinite(s.free_copy_expected))
            ? std::clamp(s.free_copy_expected, 0.0f, static_cast<float>(s.free_copy_k))
            : 0.0f;
        const float fair = std::clamp(s.fairness_bonus, 0.0f, kMaxFairnessBonus) +
                           (s.skipped_steps >= kFairnessForceProbeAge ? 0.50f : 0.0f);
        const float inc = w * (neural_exp - free_exp) + fair;
        const int r_ord = (i - rot + B) % B;
        ranked[n_rank++] = {i, inc, r_ord};
    }
    if (n_rank < cand_n) return out;

    std::sort(ranked, ranked + n_rank, [](const RankItem& a, const RankItem& b) {
        return descending_finite_better(static_cast<double>(a.score), a.rot_order,
                                        static_cast<double>(b.score), b.rot_order);
    });

    // Mark the selected top-N subset and compute max_k inside the subset.
    bool selected[kMaxBatch]{};
    int  sub_cap[kMaxBatch]{};
    int  sub_max_k = 0;
    int  avail_rows = B;
    for (int r = 0; r < cand_n; ++r) {
        const int idx = ranked[r].idx;
        selected[idx] = true;
        sub_cap[idx] = std::min({cand_blk, slots[idx].max_k, kMaxDepth});
        sub_max_k = std::max(sub_max_k, sub_cap[idx]);
        avail_rows += sub_cap[idx];
    }
    if (sub_max_k <= 0) return out;

    // Unselected slots keep their bounded free copy rows/expected tokens within verify_cap.
    int free_rows = 0;
    double free_expected = 0.0;
    accumulate_bounded_free_copies(
        slots, selected, B, std::max(0, verify_cap - B), rot, free_rows, free_expected);
    double cur_expected = root_expected + free_expected;

    // Resolve the ACTUAL tiled GPU DSpark body rows for the realized positive-depth subset
    // (eff_n, eff_max_k) at every feasible M so pruned subsets/depths are priced consistently
    // with what will actually execute (no stale cand_n/sub_max_k body pricing!).
    const int cfg_short = (lim.configured_c16_blk == 2 || lim.configured_c16_blk == 3)
        ? lim.configured_c16_blk : 0;
    const bool cand_allow_b2 = (cand_blk == 2 && lim.allow_b2 && !lim.use_causal_refiner);

    const int start_rows = std::min(verify_cap, B + free_rows);
    const int row_cap    = std::min(verify_cap, start_rows + (avail_rows - B));

    // Exact greedy max-prefix row allocation over the selected N neural slots across all feasible M.
    int   cur_k[kMaxBatch]{};
    float prev_s[kMaxBatch];
    for (int i = 0; i < B; ++i) prev_s[i] = 1.0f;
    int eff_n = 0;
    int eff_max_k = 0;

    auto consider = [&](int rows, double exp_tok, const int* ks, int cur_eff_n, int cur_eff_max_k) {
        const int eff_override = (cand_allow_b2 && cur_eff_n > 0 && cur_eff_max_k > 0 && cur_eff_max_k <= 2) ? 2 : 0;
        const int step_short = (eff_override == 2)
            ? 2
            : ((cfg_short > 0 && cur_eff_max_k > 0 && cur_eff_max_k <= cfg_short) ? cfg_short : 0);
        const bool wide_mark = (cur_eff_n > 0) && ds41::predraft_p27d::wide_step_mark(
            lim.wide_step_by_chats, B, cur_eff_n, cur_eff_max_k, step_short, /*binv_exact_bv_step=*/false);
        int eff_actual_blk = 0;
        const int eff_body_d = (cur_eff_n > 0 && cur_eff_max_k > 0)
            ? tiled_dspark_body_rows(
                  cur_eff_n, cur_eff_max_k, lim.use_causal_refiner, cfg_short,
                  lim.max_body_rows, wide_mark, &eff_actual_blk, eff_override)
            : 0;
        if (lim.max_body_rows > 0 && eff_body_d > lim.max_body_rows) return;

        const float ms = modeled_step_ms_for_body(eff_body_d, rows, B, lim.mean_ctx, cost);
        const float rate = static_cast<float>(exp_tok / static_cast<double>(ms));
        if (!out.valid ||
            rate > out.rate_tok_per_ms + 1e-7f ||
            (std::fabs(rate - out.rate_tok_per_ms) <= 1e-7f && eff_body_d < out.body_d)) {
            out.valid                 = true;
            out.actual_n              = cur_eff_n;
            out.actual_body_blk       = eff_actual_blk;
            out.physical_blk_override = eff_override;
            out.m                     = rows;
            out.body_d                = eff_body_d;
            out.expected              = static_cast<float>(exp_tok);
            out.step_ms               = ms;
            out.rate_tok_per_ms       = rate;
            for (int i = 0; i < B; ++i) out.slot_k[static_cast<size_t>(i)] = ks[i];
        }
    };

    if (start_rows == B || ds41::profiled_budget::feasible_rows_ext(start_rows, row_cap)) {
        consider(start_rows, cur_expected, cur_k, eff_n, eff_max_k);
    }

    for (int rows = start_rows + 1; rows <= row_cap; ++rows) {
        int   win = -1;
        float win_p = 0.0f;
        float win_val = -1.0f;
        for (int off = 0; off < B; ++off) {
            const int i = (rot + off) % B;
            if (!selected[i]) continue;
            const int d = cur_k[i];
            if (d >= sub_cap[i]) continue;
            const float raw = std::isfinite(slots[i].joint_surv[d]) ? slots[i].joint_surv[d] : 0.0f;
            const float sj  = std::clamp(raw, 0.0f, prev_s[i]);
            const float w   = (std::isfinite(slots[i].finish_weight) && slots[i].finish_weight > 0.0f)
                ? slots[i].finish_weight : 1.0f;
            const float bonus = (d == 0) ? std::clamp(slots[i].fairness_bonus, 0.0f, kMaxFairnessBonus) : 0.0f;
            const float val = w * sj + bonus;
            if (win < 0 || val > win_val || (val == win_val && d < cur_k[win])) {
                win     = i;
                win_p   = sj;
                win_val = val;
            }
        }
        if (win < 0 || win_p <= 0.0f) break;
        if (cur_k[win] == 0) ++eff_n;
        ++cur_k[win];
        if (cur_k[win] > eff_max_k) eff_max_k = cur_k[win];
        prev_s[win] = win_p;
        const float w = (std::isfinite(slots[win].finish_weight) && slots[win].finish_weight > 0.0f)
            ? slots[win].finish_weight : 1.0f;
        cur_expected += static_cast<double>(w) * static_cast<double>(win_p);

        if (rows == B || ds41::profiled_budget::feasible_rows_ext(rows, row_cap)) {
            consider(rows, cur_expected, cur_k, eff_n, eff_max_k);
        }
    }
    return out;
}

// Prevents N=0 (roots-only) from becoming a permanent absorbing state when no slot
// drafts and survival priors stop updating (e.g. workload shift from hard Prose to Code,
// or cold start at B=128). After kZeroDraftProbeInterval consecutive zero-draft steps
// with uncovered neural-eligible slots, forces a small rotating probe (<=16 slots, K<=3)
// so observe() refreshes per-slot and pooled priors while costing ~1-2% when N=0 is right.
struct ZeroDraftProbeResult {
    bool             triggered       = false;
    int              actual_n        = 0;
    int              actual_max_k    = 0;
    int              chosen_m        = 0;
    int              body_rows_d     = 0;
    int              actual_body_blk = 0;
    int              step_c16_blk    = 0;
    float            expected_tokens = 0.0f;
    float            step_ms         = 0.0f;
    float            expected_tps    = 0.0f;
    std::vector<int> slot_k;
};

inline ZeroDraftProbeResult maybe_apply_zero_draft_probe(
    const SlotInput* slots,
    int n_b,
    int verify_cap,
    int max_body_rows,
    int max_draft_k,
    bool use_causal_refiner,
    int configured_c16_blk,
    bool wide_step_by_chats,
    float mean_ctx,
    const ds41::profiled_budget::CostTable& cost,
    HysteresisState& hyst
) {
    ZeroDraftProbeResult pr{};
    if (!slots || n_b <= 0 || n_b > kMaxBatch) return pr;

    int neural_no_copy = 0;
    for (int i = 0; i < n_b; ++i) {
        const auto& s = slots[i];
        if (s.allow_neural && s.max_k > 0 && s.free_copy_k <= 0) {
            ++neural_no_copy;
        }
    }
    if (neural_no_copy <= 0) {
        hyst.zero_draft_streak = 0u;
        return pr;
    }
    if (hyst.zero_draft_streak < 65000u) ++hyst.zero_draft_streak;
    if (hyst.zero_draft_streak < kZeroDraftProbeInterval) return pr;

    const int spare_rows = std::max(0, verify_cap - n_b);
    const int k_cap = std::min(kZeroDraftProbeMaxK, std::max(0, max_draft_k));
    if (spare_rows <= 0 || k_cap <= 0) return pr;

    const int start = static_cast<int>(hyst.zero_probe_cursor % static_cast<uint16_t>(n_b));
    int picked[kZeroDraftProbeMaxSlots]{};
    int n_picked = 0;
    const int max_slots = std::min({kZeroDraftProbeMaxSlots, neural_no_copy, spare_rows});
    for (int off = 0; off < n_b && n_picked < max_slots; ++off) {
        const int idx = (start + off) % n_b;
        const auto& s = slots[idx];
        if (s.allow_neural && s.max_k > 0 && s.free_copy_k <= 0) {
            picked[n_picked++] = idx;
        }
    }
    if (n_picked <= 0) return pr;

    const int cfg_short = (configured_c16_blk == 2 || configured_c16_blk == 3)
        ? configured_c16_blk : 0;

    int probe_n = n_picked;
    int probe_k[kZeroDraftProbeMaxSlots]{};
    int probe_max_k = 0;
    int sum_k = 0;
    int primary_blk = 0;
    int body_d = 0;
    int step_short = 0;
    while (probe_n > 0) {
        probe_max_k = 0;
        sum_k = 0;
        for (int p = 0; p < probe_n; ++p) {
            probe_k[p] = 1;
            sum_k += 1;
            probe_max_k = 1;
        }
        for (int d = 2; d <= k_cap && sum_k < spare_rows; ++d) {
            for (int p = 0; p < probe_n && sum_k < spare_rows; ++p) {
                if (slots[picked[p]].max_k >= d) {
                    probe_k[p] = d;
                    ++sum_k;
                    if (d > probe_max_k) probe_max_k = d;
                }
            }
        }
        step_short = (cfg_short > 0 && probe_max_k <= cfg_short) ? cfg_short : 0;
        const bool wmark = ds41::predraft_p27d::wide_step_mark(
            wide_step_by_chats, n_b, probe_n, probe_max_k, step_short, /*binv_exact_bv_step=*/false);
        body_d = tiled_dspark_body_rows(
            probe_n, probe_max_k, use_causal_refiner, cfg_short,
            max_body_rows, wmark, &primary_blk, /*physical_blk_override=*/0);
        if (max_body_rows <= 0 || body_d <= max_body_rows) break;
        --probe_n;
    }
    if (probe_n <= 0 || sum_k <= 0) return pr;

    pr.slot_k.assign(static_cast<size_t>(n_b), 0);
    bool selected[kMaxBatch]{};
    double exp_tok = 0.0;
    for (int i = 0; i < n_b; ++i) {
        const float w = (std::isfinite(slots[i].finish_weight) && slots[i].finish_weight > 0.0f)
            ? slots[i].finish_weight : 1.0f;
        exp_tok += static_cast<double>(w);
    }
    for (int p = 0; p < probe_n; ++p) {
        const int idx = picked[p];
        const int kp = probe_k[p];
        pr.slot_k[static_cast<size_t>(idx)] = kp;
        selected[idx] = true;
        const float w = (std::isfinite(slots[idx].finish_weight) && slots[idx].finish_weight > 0.0f)
            ? slots[idx].finish_weight : 1.0f;
        float prev_s = 1.0f;
        for (int d = 0; d < kp; ++d) {
            const float raw = std::isfinite(slots[idx].joint_surv[d]) ? slots[idx].joint_surv[d] : 0.0f;
            const float sj = std::clamp(raw, 0.0f, prev_s);
            prev_s = sj;
            exp_tok += static_cast<double>(w) * static_cast<double>(sj);
        }
    }
    int free_rows = 0;
    double free_expected = 0.0;
    accumulate_bounded_free_copies(
        slots, selected, n_b, std::max(0, verify_cap - n_b - sum_k), start, free_rows, free_expected);
    exp_tok += free_expected;

    const int min_m = std::min(verify_cap, n_b + sum_k + free_rows);
    int chosen_m = verify_cap;
    for (int m = min_m; m <= verify_cap; ++m) {
        if (m == n_b || ds41::profiled_budget::feasible_rows_ext(m, verify_cap)) {
            chosen_m = m;
            break;
        }
    }
    const float ms = modeled_step_ms_for_body(body_d, chosen_m, n_b, mean_ctx, cost);

    hyst.zero_draft_streak = 0u;
    hyst.zero_probe_cursor = static_cast<uint16_t>((start + probe_n) % n_b);

    pr.triggered       = true;
    pr.actual_n        = probe_n;
    pr.actual_max_k    = probe_max_k;
    pr.chosen_m        = chosen_m;
    pr.body_rows_d     = body_d;
    pr.actual_body_blk = primary_blk;
    pr.step_c16_blk    = step_short;
    pr.expected_tokens = static_cast<float>(exp_tok);
    pr.step_ms         = ms;
    pr.expected_tps    = (pr.expected_tokens / ms) * 1000.0f;
    return pr;
}

} // namespace detail

// Pure pre-draft planner entry point.
// Enumerates candidate neural subset sizes N and legal body blocks b, ranks slots by
// incremental survival over their best free alternative, evaluates all feasible verify
// buckets M (no arbitrary B=17..31 -> 64 clamp!), and applies 2% margin + 2-step hysteresis.
inline PreDraftPlan plan(
    const SlotInput* slots,
    int B,
    const PlanLimits& lim,
    const ds41::profiled_budget::CostTable& cost,
    HysteresisState& hyst,
    uint64_t epoch
) {
    PreDraftPlan result{};
    if (!slots || B <= 0) return result;
    const int n_b = std::min(B, kMaxBatch);
    result.slot_k.assign(static_cast<size_t>(n_b), 0);

    int num_neural_elig = 0;
    int num_neural_no_copy = 0;
    for (int i = 0; i < n_b; ++i) {
        if (slots[i].allow_neural && slots[i].max_k > 0) {
            ++num_neural_elig;
            if (slots[i].free_copy_k <= 0) ++num_neural_no_copy;
        }
    }

    // Build candidate subset sizes N:
    //   - Always evaluate N = 0 (roots/copy-only).
    //   - For B <= 16, evaluate every N in 0..elig (exact small-B search!).
    //   - Keep legacy {8, 16, 24, 32, 48, 64} unchanged when !cost.allow_wide_rows;
    //     widen to {8, 16, 24, 32, 48, 56, 64, 72, 80, 96, 112, 128} when cost.allow_wide_rows.
    //   - Always include `num_neural_elig`, `num_neural_no_copy` (exact non-copy neural subset),
    //     and incumbent `hyst.last_n` if valid.
    int cand_ns[kMaxBatch + 2];
    int n_cand_ns = 0;
    auto push_n = [&](int nv) {
        if (nv < 0 || nv > num_neural_elig) return;
        for (int k = 0; k < n_cand_ns; ++k) if (cand_ns[k] == nv) return;
        if (n_cand_ns < kMaxBatch + 2) cand_ns[n_cand_ns++] = nv;
    };
    push_n(0);
    if (n_b <= 16) {
        for (int nv = 1; nv <= num_neural_elig; ++nv) push_n(nv);
    } else if (cost.allow_wide_rows) {
        constexpr int kWideGrid[] = {8, 16, 24, 32, 48, 56, 64, 72, 80, 96, 112, 128};
        for (int g : kWideGrid) {
            if (g <= num_neural_elig) push_n(g);
        }
        push_n(num_neural_no_copy);
        push_n(num_neural_elig);
    } else {
        constexpr int kLegacyGrid[] = {8, 16, 24, 32, 48, 64};
        for (int g : kLegacyGrid) {
            if (g <= num_neural_elig) push_n(g);
        }
        push_n(num_neural_no_copy);
        push_n(num_neural_elig);
    }
    if (hyst.last_b == n_b && hyst.last_n >= 0 && hyst.last_n <= num_neural_elig) {
        push_n(hyst.last_n);
    }

    // Build legal candidate depths b (body cost always comes from runtime_tile_dspark_body_blk).
    int cand_blks[5];
    int n_cand_blks = 0;
    auto push_blk = [&](int b) {
        if (b <= 0 || b > lim.max_draft_k) return;
        for (int k = 0; k < n_cand_blks; ++k) if (cand_blks[k] == b) return;
        if (n_cand_blks < 5) cand_blks[n_cand_blks++] = b;
    };
    if (lim.use_causal_refiner) {
        // Causal refiner always executes a 5-row body, but may cap proposed depth to max_draft_k < 5.
        push_blk(std::min(ds41::kDsparkBlockSize, lim.max_draft_k));
    } else {
        if (lim.allow_b2) push_blk(2);
        if (lim.allow_b3) push_blk(3);
        if (lim.allow_b5) push_blk(5);
        if (lim.allow_b7) push_blk(7);
        if (lim.max_draft_k > 0 && lim.max_draft_k < ds41::kDsparkBlockSize) {
            push_blk(lim.max_draft_k);
        } else if (n_cand_blks == 0 && lim.max_draft_k > 0) {
            push_blk(std::min(lim.max_draft_k, ds41::kDsparkBlockSize));
        }
    }

    detail::CandidateEval best{};
    detail::CandidateEval incumbent{};

    // Evaluate N = 0 first.
    {
        auto ev0 = detail::eval_candidate(slots, n_b, 0, 0, lim, cost, epoch);
        if (ev0.valid) {
            best = ev0;
            if (hyst.last_b == n_b && hyst.last_n == 0) incumbent = ev0;
        }
    }

    // Evaluate all (N > 0, b) pairs.
    for (int ni = 0; ni < n_cand_ns; ++ni) {
        const int nv = cand_ns[ni];
        if (nv == 0) continue;
        for (int bi = 0; bi < n_cand_blks; ++bi) {
            const int bv = cand_blks[bi];
            auto ev = detail::eval_candidate(slots, n_b, nv, bv, lim, cost, epoch);
            if (!ev.valid) continue;
            if (hyst.last_b == n_b && hyst.last_n == nv && hyst.last_blk == bv) {
                incumbent = ev;
            }
            if (!best.valid ||
                ev.rate_tok_per_ms > best.rate_tok_per_ms + 1e-7f ||
                (std::fabs(ev.rate_tok_per_ms - best.rate_tok_per_ms) <= 1e-7f && ev.body_d < best.body_d)) {
                best = std::move(ev);
            }
        }
    }

    if (!best.valid) return result;

    // Apply 2% improvement margin + 2-step hysteresis on (N, b) regime switches.
    detail::CandidateEval chosen = best;
    const float margin = std::max(0.0f, lim.switch_margin);
    const int   req_hyst = std::max(1, lim.hysteresis_steps);

    if (incumbent.valid) {
        const bool same_regime = (best.actual_n == incumbent.actual_n &&
                                  best.actual_body_blk == incumbent.actual_body_blk);
        if (same_regime) {
            hyst.pending_n = -1;
            hyst.pending_blk = 0;
            hyst.pending_streak = 0;
            chosen = best;
        } else if (best.rate_tok_per_ms > incumbent.rate_tok_per_ms * (1.0f + margin)) {
            if (hyst.pending_n == best.actual_n && hyst.pending_blk == best.blk) {
                ++hyst.pending_streak;
            } else {
                hyst.pending_n = best.actual_n;
                hyst.pending_blk = best.blk;
                hyst.pending_streak = 1;
            }
            if (hyst.pending_streak >= req_hyst) {
                chosen = best;
                result.switched_regime = true;
                hyst.last_n = chosen.actual_n;
                hyst.last_blk = (chosen.actual_n > 0) ? chosen.blk : 0;
                hyst.pending_n = -1;
                hyst.pending_blk = 0;
                hyst.pending_streak = 0;
            } else {
                chosen = incumbent;
            }
        } else {
            hyst.pending_n = -1;
            hyst.pending_blk = 0;
            hyst.pending_streak = 0;
            chosen = incumbent;
        }
    } else {
        hyst.last_b = n_b;
        hyst.last_n = chosen.actual_n;
        hyst.last_blk = (chosen.actual_n > 0) ? chosen.blk : 0;
        hyst.pending_n = -1;
        hyst.pending_blk = 0;
        hyst.pending_streak = 0;
    }

    // Compact: count actual slots that received slot_k > 0 so N, body_rows_d, step_ms,
    // and expected_tps are 100% mutually consistent with the executed tiles.
    int actual_n = 0;
    int actual_max_k = 0;
    for (int i = 0; i < n_b; ++i) {
        if (chosen.slot_k[static_cast<size_t>(i)] > 0) {
            ++actual_n;
            actual_max_k = std::max(actual_max_k, chosen.slot_k[static_cast<size_t>(i)]);
        }
    }
    // Keep hysteresis anchored to the realized active subset so a pruned candidate
    // cannot masquerade as a larger incumbent subset on subsequent steps.
    hyst.last_b = n_b;
    hyst.last_n = actual_n;
    hyst.last_blk = (actual_n > 0) ? chosen.blk : 0;

    if (actual_n > 0) {
        hyst.zero_draft_streak = 0u;
    } else {
        const int cost_row_cap = cost.allow_wide_rows
            ? ds41::profiled_budget::kWideMaxRows
            : ds41::profiled_budget::kExtMaxRows;
        const int probe_verify_cap = std::max(n_b, std::min(lim.max_verify_rows, cost_row_cap));
        const auto probe = detail::maybe_apply_zero_draft_probe(
            slots, n_b, probe_verify_cap, lim.max_body_rows, lim.max_draft_k,
            lim.use_causal_refiner, lim.configured_c16_blk, lim.wide_step_by_chats,
            lim.mean_ctx, cost, hyst);
        if (probe.triggered) {
            result.chosen_n              = probe.actual_n;
            result.chosen_blk            = probe.actual_body_blk;
            result.actual_body_blk       = probe.actual_body_blk;
            result.chosen_m              = probe.chosen_m;
            result.body_rows_d           = probe.body_rows_d;
            result.step_c16_blk          = probe.step_c16_blk;
            result.physical_blk_override = 0;
            result.expected_tokens       = probe.expected_tokens;
            result.step_ms               = probe.step_ms;
            result.expected_tps          = probe.expected_tps;
            result.slot_k                = std::move(probe.slot_k);
            return result;
        }
    }

    const int res_cfg_short = (lim.configured_c16_blk == 2 || lim.configured_c16_blk == 3)
        ? lim.configured_c16_blk : 0;
    const int res_blk_override = (actual_n > 0 && actual_max_k > 0 && actual_max_k <= 2 &&
                                  chosen.physical_blk_override == 2 && !lim.use_causal_refiner)
        ? 2 : 0;
    const int res_step_short = (res_blk_override == 2)
        ? 2
        : ((actual_n > 0 && res_cfg_short > 0 && actual_max_k <= res_cfg_short) ? res_cfg_short : 0);
    const bool res_wide_mark = (actual_n > 0) && ds41::predraft_p27d::wide_step_mark(
        lim.wide_step_by_chats, n_b, actual_n, actual_max_k, res_step_short, /*binv_exact_bv_step=*/false);
    int res_primary_blk = 0;
    const int res_body_d = (actual_n > 0)
        ? tiled_dspark_body_rows(actual_n, actual_max_k, lim.use_causal_refiner, res_cfg_short,
                                 lim.max_body_rows, res_wide_mark, &res_primary_blk, res_blk_override)
        : 0;
    const float res_step_ms = modeled_step_ms_for_body(res_body_d, chosen.m, n_b, lim.mean_ctx, cost);

    result.chosen_n              = actual_n;
    result.chosen_blk            = (actual_n > 0) ? chosen.blk : 0;
    result.actual_body_blk       = (actual_n > 0) ? res_primary_blk : 0;
    result.chosen_m              = chosen.m;
    result.body_rows_d           = res_body_d;
    result.step_c16_blk          = res_step_short;
    result.physical_blk_override = res_blk_override;
    result.expected_tokens       = chosen.expected;
    result.step_ms               = res_step_ms;
    result.expected_tps          = (chosen.expected / res_step_ms) * 1000.0f;
    result.slot_k                = std::move(chosen.slot_k);
    return result;
}

} // namespace ds41::plan_before_draft
