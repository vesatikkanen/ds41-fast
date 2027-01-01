#pragma once
// ============================================================================
// include/ds41_step_forecast.hpp — Strictly-Causal Request-Local Overlapping
//   Step-to-Step Forecast & Top-2 Log-Odds Margin Feature (`0-ULP / TVD=0 / BINV=1`)
//
// Host-only, zero GPU work, zero extra VRAM, zero new env flags:
//   1. Smooth top-2 log-odds margin `clamp(log(p1 / max(p2, 1e-6)), min, max)`
//      jointly calibrated with a frozen logit intercept on uncalibrated sampled
//      (`T > 0`) paths (`!sampled_plan && !c2t_applied_step && !(b2_step && policy.calibrate)`),
//      correcting raw DSpark overconfidence while preserving `0-ULP / TVD=0 / BINV=1` parity.
//   2. `StepForecastState` caches overlapping draft tokens and stale-prefix
//      target-winner tokens from step `t - 1` strictly post-verify, keyed by
//      `(base_pos, seed, temperature, top_p, top_k)`. Frozen once at draft
//      start (`RequestSpecState::freeze_for_draft`) and mixed into
//      `RequestSpecState::state_hash_u64()` for `BINV=1` determinism.
//   3. All weights are frozen offline constants (no online calibrator). After
//      a rejection (`!clean_prefix`), neither stale prior draft disagreement
//      nor stale prior target disagreement is penalized because the rejected
//      token legitimately changed the suffix. On `T <= 0`, default weights are
//      strictly zero so calibrated `kOptTreeWeights` remain undisturbed.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ds41::c1 {

struct ForecastMarginWeights {
    double w_q0                   = 0.0;  // frozen logit intercept on primary survival q[d]
    double w_margin_q             = 0.0;  // centered log(p1 / max(p2, 1e-6)) slope on logit(q)
    double w_s0                   = 0.0;  // frozen logit intercept on conditional sibling s_cond[d]
    double w_margin_s             = 0.0;  // centered log(p1 / max(p2, 1e-6)) slope on logit(s_cond)
    double margin_neutral         = 0.0;  // centering point for log(p1 / max(p2, 1e-6))
    double margin_min             = -2.0;
    double margin_max             = 4.0;
    double w_target_agree_q       = 0.0;  // fresh primary == prior target winner at same pos
    double w_target_disagree_q    = 0.0;  // fresh primary != prior target winner (0.0 for stale prefixes)
    double w_draft_agree_clean    = 0.0;  // clean-prefix prior draft agrees with fresh primary
    double w_draft_disagree_clean = 0.0;  // clean-prefix prior draft disagrees (high-entropy drift)
    double w_draft_agree_stale    = 0.0;  // post-rejection prior draft still agrees (0 penalty on mismatch)
    double w_sib_target_agree     = 0.0;  // runner-up matches prior target winner at same pos
    double max_delta_q_neg        = -0.65;
    double max_delta_q_pos        = 0.55;
    double max_delta_s_neg        = -0.65;
    double max_delta_s_pos        = 0.55;

    constexpr bool is_zero() const noexcept {
        return w_q0 == 0.0 && w_margin_q == 0.0 &&
               w_s0 == 0.0 && w_margin_s == 0.0 &&
               w_target_agree_q == 0.0 && w_target_disagree_q == 0.0 &&
               w_draft_agree_clean == 0.0 && w_draft_disagree_clean == 0.0 &&
               w_draft_agree_stale == 0.0 && w_sib_target_agree == 0.0;
    }
};

// Default T <= 0 weights: strictly zero so calibrated kOptTreeWeights remain
// undisturbed on greedy decode (recorded T=0 traces show no cross-domain margin gain).
inline constexpr ForecastMarginWeights kDefaultT0ForecastMarginWeights{};

// Default T > 0 weights for uncalibrated sampled paths
// (!sampled_plan && !c2t_applied_step && !(b2_step && policy.calibrate)).
// In-sample fit on 7 independent recorded forced-root T > 0 suites
// (T in {0.70, 0.80, 0.85, 1.00}, prose/code/thinking/long); stale prior-target
// disagreement is never penalized (w_target_disagree_q = 0.0).
inline constexpr ForecastMarginWeights kDefaultTposForecastMarginWeights{
    -0.20, // w_q0
    -0.05, // w_margin_q
    -0.35, // w_s0
     0.08, // w_margin_s
     0.0,  // margin_neutral
    -2.0,  // margin_min
     4.0,  // margin_max
     0.12, // w_target_agree_q
     0.0,  // w_target_disagree_q (never penalize stale target mismatch)
     0.12, // w_draft_agree_clean
    -0.12, // w_draft_disagree_clean
     0.0,  // w_draft_agree_stale
     0.18, // w_sib_target_agree
    -0.65, // max_delta_q_neg
     0.55, // max_delta_q_pos
    -0.65, // max_delta_s_neg
     0.55  // max_delta_s_pos
};

// Alias kept for clarity: default sampled (T > 0) weights.
inline constexpr ForecastMarginWeights kDefaultForecastMarginWeights = kDefaultTposForecastMarginWeights;

struct StepForecastState {
    static constexpr int kMaxOverlap = 8;

    bool     valid        = false;
    bool     clean_prefix = false; // true iff prior draft conditioned on identical committed prefix
    int32_t  base_pos     = -1;    // expected step-t base_pos for overlap index 0
    uint64_t seed         = 0ULL;
    float    temperature  = 0.0f;
    float    top_p        = 1.0f;
    int32_t  top_k        = 0;
    int32_t  num_draft    = 0;
    int32_t  num_target   = 0;
    int32_t  prev_draft[kMaxOverlap]{};
    int32_t  prev_target[kMaxOverlap]{};

    void clear() noexcept {
        valid        = false;
        clean_prefix = false;
        base_pos     = -1;
        seed         = 0ULL;
        temperature  = 0.0f;
        top_p        = 1.0f;
        top_k        = 0;
        num_draft    = 0;
        num_target   = 0;
        for (int i = 0; i < kMaxOverlap; ++i) {
            prev_draft[i]  = -1;
            prev_target[i] = -1;
        }
    }

    bool active() const noexcept {
        return valid && (num_draft > 0 || num_target > 0);
    }

    bool matches(int32_t pos, uint64_t req_seed, float temp, float tp, int32_t tk) const noexcept {
        return active() && base_pos == pos && seed == req_seed &&
               temperature == temp && top_p == tp && top_k == tk;
    }

    void record(
        int32_t next_base_pos,
        bool is_clean_prefix,
        const int32_t* draft_tail, int32_t draft_n,
        const int32_t* target_tail, int32_t target_n,
        uint64_t req_seed, float temp, float tp, int32_t tk
    ) noexcept {
        clear();
        if (next_base_pos < 0 || !std::isfinite(temp) || !std::isfinite(tp)) return;
        const int32_t dn = (draft_tail && draft_n > 0) ? std::min<int32_t>(draft_n, kMaxOverlap) : 0;
        const int32_t tn = (target_tail && target_n > 0) ? std::min<int32_t>(target_n, kMaxOverlap) : 0;
        if (dn == 0 && tn == 0) return;
        valid        = true;
        clean_prefix = is_clean_prefix;
        base_pos     = next_base_pos;
        seed         = req_seed;
        temperature  = temp;
        top_p        = tp;
        top_k        = tk;
        num_draft    = dn;
        num_target   = tn;
        for (int32_t i = 0; i < dn; ++i) prev_draft[i]  = draft_tail[i];
        for (int32_t i = 0; i < tn; ++i) prev_target[i] = target_tail[i];
    }

    // Deterministic FNV-1a digest for BINV=1 state_hash_u64() (0 when inactive).
    uint64_t digest_u64() const noexcept {
        if (!active()) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&h](const void* ptr, size_t n) noexcept {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
        };
        constexpr uint64_t kTag = 0x5935464353543031ULL; // "Y5FCST01"
        const uint8_t cp = clean_prefix ? 1u : 0u;
        mix_bytes(&kTag, sizeof(kTag));
        mix_bytes(&cp, sizeof(cp));
        mix_bytes(&base_pos, sizeof(base_pos));
        mix_bytes(&seed, sizeof(seed));
        mix_bytes(&temperature, sizeof(temperature));
        mix_bytes(&top_p, sizeof(top_p));
        mix_bytes(&top_k, sizeof(top_k));
        mix_bytes(&num_draft, sizeof(num_draft));
        mix_bytes(&num_target, sizeof(num_target));
        if (num_draft > 0) mix_bytes(prev_draft, static_cast<size_t>(num_draft) * sizeof(int32_t));
        if (num_target > 0) mix_bytes(prev_target, static_cast<size_t>(num_target) * sizeof(int32_t));
        return h;
    }
};

struct PostVerifyForecastInput {
    bool           eligible         = false;
    int32_t        emitted          = 0;
    int32_t        base_pos         = -1;
    int32_t        k_slot           = 0;
    int32_t        slot_live        = 0;
    int32_t        accepted_primary = 0;
    bool           sam_chain_empty  = true;
    const int32_t* draft_toks       = nullptr; // slot's neural draft slice [drafted_n]
    int32_t        drafted_n        = 0;
    const int32_t* step_emit_toks   = nullptr; // committed step tokens [step_emit_n]
    int32_t        step_emit_n      = 0;
    uint64_t       seed             = 0ULL;
    float          temperature      = 0.0f;
    float          top_p            = 1.0f;
    int32_t        top_k            = 0;
};

// Pure host-testable post-verify overlapping forecast extractor.
// `target_tok_at(j)` returns the verified target token at slot-local row `j`
// (for `j in [start_j .. min(k_slot, slot_live - 1)]`), or `< 0` when faulted/unavailable.
template <typename TargetTokFn>
inline void record_step_forecast_post_verify(
    StepForecastState& state,
    const PostVerifyForecastInput& in,
    TargetTokFn&& target_tok_at
) noexcept {
    state.clear();
    if (!in.eligible || in.emitted <= 0 || in.base_pos < 0 || in.k_slot < 0 ||
        in.accepted_primary < 0 || in.slot_live <= 0) {
        return;
    }
    const bool draft_ok = (in.draft_toks != nullptr && in.drafted_n > 0);
    const int32_t next_bp = in.base_pos + in.emitted;
    int32_t d_tail[StepForecastState::kMaxOverlap]{};
    int32_t d_n = 0;
    int32_t t_tail[StepForecastState::kMaxOverlap]{};
    int32_t t_n = 0;
    bool clean_prefix = false;

    if (in.accepted_primary < in.k_slot && in.accepted_primary < in.slot_live - 1 &&
        in.emitted == in.accepted_primary + 1) {
        const int32_t start_j = in.accepted_primary + 1;
        clean_prefix = false;
        if (draft_ok) {
            for (int32_t j = start_j;
                 j < in.drafted_n && d_n < StepForecastState::kMaxOverlap; ++j) {
                d_tail[d_n++] = in.draft_toks[j];
            }
        }
        const int32_t max_t_j = std::min(in.k_slot, in.slot_live - 1);
        for (int32_t j = start_j;
             j <= max_t_j && t_n < StepForecastState::kMaxOverlap; ++j) {
            const int32_t tok = target_tok_at(j);
            if (tok >= 0) {
                t_tail[t_n++] = tok;
            } else {
                break;
            }
        }
    } else if (in.accepted_primary == in.k_slot && in.sam_chain_empty &&
               in.emitted == in.k_slot + 1 && draft_ok &&
               in.drafted_n > in.k_slot + 1 &&
               in.step_emit_toks != nullptr && in.k_slot < in.step_emit_n) {
        const int32_t y_bonus = in.step_emit_toks[in.k_slot];
        clean_prefix = (y_bonus >= 0 && y_bonus == in.draft_toks[in.k_slot]);
        for (int32_t j = in.k_slot + 1;
             j < in.drafted_n && d_n < StepForecastState::kMaxOverlap; ++j) {
            d_tail[d_n++] = in.draft_toks[j];
        }
    }

    if (d_n > 0 || t_n > 0) {
        state.record(
            next_bp, clean_prefix, d_tail, d_n, t_tail, t_n,
            in.seed, in.temperature, in.top_p, in.top_k);
    }
}

struct ForecastMarginInput {
    const int32_t*           prim_toks        = nullptr; // [k_avail]
    const int32_t*           sib1_toks        = nullptr; // [k_avail] (nullable)
    const StepForecastState* prev             = nullptr; // frozen prior-step state (nullable)
    int32_t                  base_pos         = -1;
    uint64_t                 seed             = 0ULL;
    float                    temperature      = 0.0f;
    float                    top_p            = 1.0f;
    int32_t                  top_k            = 0;
    bool                     use_target_agree = true;    // set false when WPR already consumed prev_target
    uint8_t                  skip_depth_mask  = 0u;      // bit d set for depths rewritten by WPR / WPR v2
    ForecastMarginWeights    weights          = kDefaultTposForecastMarginWeights;
};

struct ForecastMarginDelta {
    double dq = 0.0; // additive logit delta on primary survival q[d]
    double ds = 0.0; // additive logit delta on conditional sibling recovery s_cond[d]
};

inline ForecastMarginDelta eval_forecast_margin_delta(
    int d,
    double p1_d,
    double p2_d,
    const ForecastMarginInput* fm
) noexcept {
    ForecastMarginDelta out{};
    if (!fm || d < 0) return out;
    if (d < 8 && (fm->skip_depth_mask & static_cast<uint8_t>(1u << d)) != 0u) return out;
    const auto& w = fm->weights;
    if (w.is_zero()) return out;

    double dq = 0.0;
    double ds = 0.0;

    // (1) Smooth top-2 log-odds margin log(p1 / max(p2, 1e-6)) + frozen intercepts.
    // Continuous across p2 -> 0 (no jump at p2 == 1e-6).
    if (std::isfinite(p1_d) && p1_d > 1e-6) {
        const double p2_eff = (std::isfinite(p2_d) && p2_d > 0.0) ? std::max(p2_d, 1e-6) : 1e-6;
        const double raw_m  = std::clamp(std::log(p1_d / p2_eff), w.margin_min, w.margin_max);
        const double cm     = raw_m - w.margin_neutral;
        dq += w.w_q0 + w.w_margin_q * cm;
        ds += w.w_s0 + w.w_margin_s * cm;
    }

    // (2) Strictly-causal overlapping prior-step forecast & target-winner agreement at base_pos + d.
    if (fm->prev && fm->prev->matches(fm->base_pos, fm->seed, fm->temperature, fm->top_p, fm->top_k) &&
        fm->prim_toks && d < StepForecastState::kMaxOverlap) {
        const int32_t prim = fm->prim_toks[d];
        if (prim >= 0) {
            if (fm->use_target_agree && d < fm->prev->num_target && fm->prev->prev_target[d] >= 0) {
                if (prim == fm->prev->prev_target[d]) {
                    dq += w.w_target_agree_q;
                } else {
                    dq += w.w_target_disagree_q;
                    if (fm->sib1_toks && fm->sib1_toks[d] >= 0 &&
                        fm->sib1_toks[d] == fm->prev->prev_target[d]) {
                        ds += w.w_sib_target_agree;
                    }
                }
            }
            if (d < fm->prev->num_draft && fm->prev->prev_draft[d] >= 0) {
                if (prim == fm->prev->prev_draft[d]) {
                    dq += fm->prev->clean_prefix ? w.w_draft_agree_clean : w.w_draft_agree_stale;
                } else if (fm->prev->clean_prefix) {
                    dq += w.w_draft_disagree_clean;
                }
            }
        }
    }

    out.dq = std::clamp(dq, w.max_delta_q_neg, w.max_delta_q_pos);
    out.ds = std::clamp(ds, w.max_delta_s_neg, w.max_delta_s_pos);
    return out;
}

// Applies frozen ForecastMarginDelta to sampled (T > 0) unconditional tree probabilities
// `(p1, p2, p3)` in-place while strictly preserving exact 0.0 sentinels and `p1 + p2 + p3 <= 1.0`.
inline void apply_forecast_margin_to_sampled_probs(
    int k_avail,
    double* p1,
    double* p2,
    double* p3,
    const ForecastMarginInput& fm
) noexcept {
    if (k_avail <= 0 || !p1 || fm.weights.is_zero()) return;
    auto logit = [](double p) noexcept {
        const double c = std::clamp(p, 1e-5, 1.0 - 1e-5);
        return std::log(c / (1.0 - c));
    };
    auto sigmoid = [](double z) noexcept {
        const double zc = std::clamp(z, -20.0, 20.0);
        return 1.0 / (1.0 + std::exp(-zc));
    };

    for (int d = 0; d < k_avail; ++d) {
        const double raw_p1 = p1[d];
        const double raw_p2 = p2 ? p2[d] : 0.0;
        const double raw_p3 = p3 ? p3[d] : 0.0;
        if (!std::isfinite(raw_p1) || raw_p1 <= 1e-6 || raw_p1 >= 1.0 - 1e-6) continue;

        const auto delta = eval_forecast_margin_delta(d, raw_p1, raw_p2, &fm);
        if (delta.dq == 0.0 && delta.ds == 0.0) continue;

        const double old_left = std::max(1e-6, 1.0 - raw_p1);
        const double new_p1   = (delta.dq != 0.0) ? sigmoid(logit(raw_p1) + delta.dq) : raw_p1;
        const double new_left = std::max(0.0, 1.0 - new_p1);
        const double scale    = new_left / old_left;

        double new_p2 = (p2 && std::isfinite(raw_p2) && raw_p2 > 0.0)
            ? ((delta.ds != 0.0)
                   ? (new_left * sigmoid(logit(std::clamp(raw_p2 / old_left, 1e-5, 1.0 - 1e-5)) + delta.ds))
                   : (raw_p2 * scale))
            : 0.0;
        double new_p3 = (p3 && std::isfinite(raw_p3) && raw_p3 > 0.0) ? (raw_p3 * scale) : 0.0;

        const double fsum = new_p2 + new_p3;
        if (fsum > new_left) {
            const double sc = (fsum > 0.0) ? (new_left / fsum) : 0.0;
            new_p2 *= sc;
            new_p3 *= sc;
        }
        p1[d] = new_p1;
        if (p2 && std::isfinite(raw_p2) && raw_p2 > 0.0) p2[d] = new_p2;
        if (p3 && std::isfinite(raw_p3) && raw_p3 > 0.0) p3[d] = new_p3;
    }
}

} // namespace ds41::c1
