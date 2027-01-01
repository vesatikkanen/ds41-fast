#pragma once
// ============================================================================
// include/ds41_copy_compete.hpp — Pure Copy-Candidate Competition Planner
//   (DS41_COPY_COMPETE, opt-in default 0, 100% Lossless / TVD=0 / BINV=1 Safe)
//
// Replaces "first hit wins" copy cascades (where a short 2-token EditCopy hit
// suppresses a 12-token PLD match, or an attempted PLD miss suppresses legacy
// / TAGE bypasses) with pure read-only candidate collection, identical-prefix
// deduplication, and exact expected net-value ranking:
//
//   1. Front-of-step direct copy bypass:
//        score(k) = (1 + sum_{i=1..k} P(prefix holds through i))
//                   - lambda * (t_lookup + t_target(k, ctx) + t_commit)
//                   - margin
//      compared against the neural incumbent (net = 0.0, ties prefer incumbent).
//
//   2. Post-neural incremental tail extension:
//        delta_score(a) = prefix_reach * (sum_{i=1..a} P(tail holds through i))
//                         - lambda * (t_target(k_neural + a, ctx) - t_target(k_neural, ctx)
//                                     + t_lookup + t_commit)
//                         - displaced_value
//      NEVER subtracts draft time again (draft is already paid), respects
//      no-fork and row/SWA limits, and compares incremental tokens conditional
//      on reaching the tail.
//
// Safety Invariants:
//   - Target sampler remains sole authority (0-ULP / TVD=0 under Shared-Gumbel
//     and greedy verification).
//   - All source-specific sampler vetoes (exact Gumbel, T==0 vs T>0 stochastic
//     PLD gate, top_p==1 && top_k==0, BINV SpecMemory ban) are enforced before
//     a candidate is marked eligible.
//   - Zero state mutation of losing candidates: cursor/history/sampler updates
//     stay strictly on the winning path / committed verification boundary.
//   - Deterministic tie-breaking preferring the incumbent (Neural/NoTail on
//     score <= 0, then lower incumbent_rank, then shorter length, then index).
//   - Fixed bounded arrays on the stack; zero hot-path heap allocations.
// ============================================================================

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_staged_swa.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ds41::copy_compete {

inline constexpr int    kMaxCandidates = 8;
inline constexpr int    kMaxCandTokens = ds41::staged_swa::kMaxCopyKLong; // 191
inline constexpr double kTieEps        = 1e-9;

// DS41_COPY_COMPETE (default 0, opt-in, rank 0):
//   unset / "" / "0"  off (100% unchanged legacy cascade)
//   "1"               on  (pure front-of-step + post-neural candidate competition)
//   anything else     off, with a warning on stderr
inline bool parse_enabled(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}

inline bool enabled_from_env() noexcept {
    const char* v = std::getenv("DS41_COPY_COMPETE");
    if (!value_recognised(v)) {
        std::fprintf(stderr, "[ds41_engine] DS41_COPY_COMPETE is neither 0 nor 1, the default stays\n");
        return false;
    }
    return parse_enabled(v);
}

enum class Source : uint8_t {
    Neural       = 0u, // Front-of-step incumbent (or NoTail in post-neural competition)
    EditCopy     = 1u,
    PLD          = 2u,
    LegacyCopy   = 3u,
    SAM          = 4u,
    SpecMemory   = 5u,
    TageRas      = 6u,
    CorpusSuffix = 7u,
};

// Pure read-only candidate descriptor. Populated before mutating any slot state.
struct Candidate {
    Source   source          = Source::Neural;
    int      len             = 0;        // available tokens in [0..kMaxCandTokens]
    int      min_len         = ds41::edit_copy::kMinCopyK;
    int      max_len         = 0;        // optional upper cap (0 => use len)
    int      match_len       = 0;        // evidence / suffix match length
    uint8_t  incumbent_rank  = 255u;     // lower rank wins exact ties
    bool     eligible        = false;    // source-specific sampler/cooldown/mode gates passed
    bool     long_snappable  = false;    // snap k > kMaxCopyK via snap_long_copy_k when long copy active
    bool     needs_pointmass = false;    // true when T>0 exact-BV point-mass specs are required on selection
    double   lookup_ms       = 0.0;      // optional lookup time charge in ms
    double   commit_ms       = 0.0;      // optional commit overhead charge in ms
    double   front_margin    = 0.0;      // required net token surplus above neural incumbent
    int32_t  tokens[kMaxCandTokens]{};
    float    cond_p[kMaxCandTokens]{};   // P(token[i] holds | prefix[0..i-1] held) in [0, 1]
};

struct FrontDecision {
    int    winner_idx           = -1; // -1 => Neural incumbent wins
    Source winner_source        = Source::Neural;
    int    chosen_k             = 0;
    double winner_net_tokens    = 0.0;
    double winner_expected_emit = 0.0;
    double winner_step_ms       = 0.0;
    int    candidates_eligible  = 0;
    int    candidates_evaluated = 0;
    int    duplicates_deduped   = 0;
};

struct TailDecision {
    int    winner_idx           = -1; // -1 => NoTail wins
    Source winner_source        = Source::Neural;
    int    added_k              = 0;
    double winner_net_tokens    = 0.0;
    double winner_inc_emit      = 0.0;
    double winner_delta_ms      = 0.0;
    int    candidates_eligible  = 0;
    int    candidates_evaluated = 0;
    int    duplicates_deduped   = 0;
};

// --- Per-source conditional probability helpers (strictly read-only / causal) ---

inline void populate_edit_copy(
    Candidate& c,
    const ds41::edit_copy::Draft& d,
    int max_len,
    bool long_snappable = false,
    double front_margin = ds41::edit_copy::kFrontMargin,
    uint8_t incumbent_rank = 1u
) noexcept {
    c = Candidate{};
    c.source         = Source::EditCopy;
    c.min_len        = ds41::edit_copy::kMinCopyK;
    c.incumbent_rank = incumbent_rank;
    c.long_snappable = long_snappable;
    c.front_margin   = front_margin;
    const int n = std::min({d.n, max_len, kMaxCandTokens});
    if (n < c.min_len) return;
    c.len      = n;
    c.max_len  = n;
    c.eligible = true;
    for (int i = 0; i < n; ++i) {
        c.tokens[i] = d.token[i];
        c.cond_p[i] = std::clamp(d.p[i], 0.0f, 1.0f);
    }
}

inline double pld_prior_for_match(int match_len, float temperature) noexcept {
    const int match_bonus = std::clamp(match_len - 4, 0, 10);
    double prior_p = std::clamp(0.84 + 0.01 * static_cast<double>(match_bonus), 0.84, 0.94);
    // Modest conservative shrinkage for stochastic T > 0 on short matches (shrinks toward prior).
    if (std::isfinite(temperature) && temperature > 0.0f && match_len < 12) {
        const double temp_damp = std::clamp(static_cast<double>(temperature) * 0.03, 0.0, 0.04);
        prior_p = std::clamp(prior_p - temp_damp, 0.78, 0.94);
    }
    return prior_p;
}

inline void populate_pld(
    Candidate& c,
    const int32_t* toks,
    int n_toks,
    int match_len,
    const ds41::c1::CensoredSurvivalWindow& pld_surv,
    float temperature,
    int min_len = ds41::edit_copy::kMinCopyK,
    bool long_snappable = false,
    double front_margin = ds41::edit_copy::kFrontMargin,
    uint8_t incumbent_rank = 2u
) noexcept {
    c = Candidate{};
    c.source         = Source::PLD;
    c.min_len        = std::max(1, min_len);
    c.match_len      = std::max(0, match_len);
    c.incumbent_rank = incumbent_rank;
    c.long_snappable = long_snappable;
    c.front_margin   = front_margin;
    const int n = (toks != nullptr) ? std::min(n_toks, kMaxCandTokens) : 0;
    if (n < c.min_len) return;
    c.len      = n;
    c.max_len  = n;
    c.eligible = true;

    const double prior_p = pld_prior_for_match(match_len, temperature);
    double prev_surv = 1.0;
    for (int i = 0; i < n; ++i) {
        c.tokens[i] = toks[i];
        const int depth = i + 1;
        double p_cond = prior_p;
        if (depth <= ds41::c1::CensoredSurvivalWindow::kMaxDepth) {
            const double cur_surv = pld_surv.blended_survival(
                depth, prior_p, ds41::c1::C1AdaptiveDepthState::kPriorWeight);
            p_cond = (prev_surv > 1e-9) ? std::clamp(cur_surv / prev_surv, 0.0, 1.0) : 0.0;
            prev_surv = cur_surv;
        } else {
            prev_surv *= prior_p;
        }
        c.cond_p[i] = static_cast<float>(p_cond);
    }
}

template <typename SurvFn>
inline void populate_from_survival_fn(
    Candidate& c,
    Source src,
    const int32_t* toks,
    int n_toks,
    int match_len,
    int min_len,
    double front_margin,
    uint8_t incumbent_rank,
    bool needs_pointmass,
    SurvFn&& cum_survival_at_depth
) noexcept {
    c = Candidate{};
    c.source          = src;
    c.min_len         = std::max(1, min_len);
    c.match_len       = std::max(0, match_len);
    c.incumbent_rank  = incumbent_rank;
    c.front_margin    = front_margin;
    c.needs_pointmass = needs_pointmass;
    const int n = (toks != nullptr) ? std::min(n_toks, kMaxCandTokens) : 0;
    if (n < c.min_len) return;
    c.len      = n;
    c.max_len  = n;
    c.eligible = true;

    double prev_surv = 1.0;
    for (int i = 0; i < n; ++i) {
        c.tokens[i] = toks[i];
        const double cur_surv = std::clamp(static_cast<double>(cum_survival_at_depth(i + 1)), 0.0, prev_surv);
        const double p_cond = (prev_surv > 1e-9) ? std::clamp(cur_surv / prev_surv, 0.0, 1.0) : 0.0;
        c.cond_p[i] = static_cast<float>(p_cond);
        prev_surv = cur_surv;
    }
}

inline void populate_constant_prob(
    Candidate& c,
    Source src,
    const int32_t* toks,
    int n_toks,
    float p_each,
    int match_len,
    int min_len,
    double front_margin,
    uint8_t incumbent_rank,
    bool needs_pointmass = false
) noexcept {
    c = Candidate{};
    c.source          = src;
    c.min_len         = std::max(1, min_len);
    c.match_len       = std::max(0, match_len);
    c.incumbent_rank  = incumbent_rank;
    c.front_margin    = front_margin;
    c.needs_pointmass = needs_pointmass;
    const int n = (toks != nullptr) ? std::min(n_toks, kMaxCandTokens) : 0;
    if (n < c.min_len) return;
    c.len      = n;
    c.max_len  = n;
    c.eligible = true;
    const float pc = std::clamp(p_each, 0.0f, 1.0f);
    for (int i = 0; i < n; ++i) {
        c.tokens[i] = toks[i];
        c.cond_p[i] = pc;
    }
}

inline void populate_per_pos_prob(
    Candidate& c,
    Source src,
    const int32_t* toks,
    const float* probs,
    int n_toks,
    int match_len,
    int min_len,
    double front_margin,
    uint8_t incumbent_rank,
    bool needs_pointmass = false
) noexcept {
    c = Candidate{};
    c.source          = src;
    c.min_len         = std::max(1, min_len);
    c.match_len       = std::max(0, match_len);
    c.incumbent_rank  = incumbent_rank;
    c.front_margin    = front_margin;
    c.needs_pointmass = needs_pointmass;
    const int n = (toks != nullptr && probs != nullptr) ? std::min(n_toks, kMaxCandTokens) : 0;
    if (n < c.min_len) return;
    c.len      = n;
    c.max_len  = n;
    c.eligible = true;
    for (int i = 0; i < n; ++i) {
        c.tokens[i] = toks[i];
        c.cond_p[i] = std::clamp(probs[i], 0.0f, 1.0f);
    }
}

namespace detail {

inline bool same_prefix(const int32_t* a, const int32_t* b, int k) noexcept {
    if (k <= 0) return true;
    return std::memcmp(a, b, static_cast<size_t>(k) * sizeof(int32_t)) == 0;
}

inline bool beats_candidate(
    double net_a, uint8_t rank_a, int k_a, int idx_a,
    double net_b, uint8_t rank_b, int k_b, int idx_b
) noexcept {
    if (net_a > net_b + kTieEps) return true;
    if (net_b > net_a + kTieEps) return false;
    if (rank_a != rank_b) return rank_a < rank_b;
    if (k_a != k_b) return k_a < k_b;
    return idx_a < idx_b;
}

} // namespace detail

// ============================================================================
// 1. Front-of-Step Pure Candidate Competition
//
// Evaluates every eligible candidate across all legal prefix lengths,
// deduplicates identical optimal prefixes, and ranks each candidate's net
// expected token surplus over the neural incumbent (`neural_rate` tok/ms):
//   net(k) = (1 + sum_{j=1..k} prod_{i=0..j-1} cond_p[i])
//            - neural_rate * (target_step_ms(k) + lookup_ms + commit_ms)
//            - front_margin
//
// Neural incumbent sits at net = 0.0 and wins all ties (net <= kTieEps).
// ============================================================================
template <typename StepMsFn>
inline FrontDecision plan_front_competition(
    const Candidate* cands,
    int num_cands,
    double neural_rate,
    StepMsFn&& target_step_ms,
    int long_snap_cap = 0
) noexcept {
    FrontDecision dec{};
    if (!cands || num_cands <= 0 || !std::isfinite(neural_rate) || neural_rate <= 0.0) {
        return dec;
    }

    const int n_in = std::min(num_cands, kMaxCandidates);

    struct Eval {
        bool    valid  = false;
        int     idx    = -1;
        int     k      = 0;
        double  net    = 0.0;
        double  emit   = 0.0;
        double  ms     = 0.0;
        uint8_t rank   = 255u;
    };
    Eval evals[kMaxCandidates]{};
    int n_eval = 0;

    for (int i = 0; i < n_in; ++i) {
        const Candidate& c = cands[i];
        if (!c.eligible || c.source == Source::Neural) continue;
        const int eff_min = std::max(1, c.min_len);
        const int raw_max = (c.max_len > 0) ? std::min(c.len, c.max_len) : c.len;
        const int eff_max = std::min(raw_max, kMaxCandTokens);
        if (eff_max < eff_min) continue;

        ++dec.candidates_eligible;

        const double overhead_ms = std::max(0.0, c.lookup_ms) + std::max(0.0, c.commit_ms);
        const double margin      = std::max(0.0, c.front_margin);

        double cum_surv   = 1.0;
        double exp_emit   = 1.0; // guaranteed target root/bonus token
        int    best_k     = 0;
        double best_net   = -1e300;
        double best_emit  = 0.0;
        double best_ms    = 0.0;

        for (int k = 1; k <= eff_max; ++k) {
            cum_surv *= std::clamp(static_cast<double>(c.cond_p[k - 1]), 0.0, 1.0);
            exp_emit += cum_surv;
            if (k < eff_min) continue;
            const double raw_ms = static_cast<double>(target_step_ms(k));
            if (!std::isfinite(raw_ms)) continue;
            const double t_ms = std::max(5.0, raw_ms + overhead_ms);
            const double net  = exp_emit - neural_rate * t_ms - margin;
            if (best_k == 0 || net > best_net + kTieEps) {
                best_k    = k;
                best_net  = net;
                best_emit = exp_emit;
                best_ms   = t_ms;
            }
        }
        if (best_k <= 0) continue;

        // Optional staged-SWA canonical snapping when DS41_EDIT_COPY_LONG is active.
        if (c.long_snappable && best_k > ds41::kv_layout::kMaxCopyK && long_snap_cap > ds41::kv_layout::kMaxCopyK) {
            const int snap_hi = std::min(eff_max, long_snap_cap);
            const int snapped = ds41::staged_swa::snap_long_copy_k(best_k, snap_hi);
            if (snapped >= eff_min && snapped <= eff_max && snapped != best_k) {
                double s_cum  = 1.0;
                double s_emit = 1.0;
                for (int k = 1; k <= snapped; ++k) {
                    s_cum *= std::clamp(static_cast<double>(c.cond_p[k - 1]), 0.0, 1.0);
                    s_emit += s_cum;
                }
                const double raw_ms = static_cast<double>(target_step_ms(snapped));
                if (std::isfinite(raw_ms)) {
                    const double s_ms = std::max(5.0, raw_ms + overhead_ms);
                    best_k    = snapped;
                    best_emit = s_emit;
                    best_ms   = s_ms;
                    best_net  = s_emit - neural_rate * s_ms - margin;
                }
            }
        }

        ++dec.candidates_evaluated;
        Eval cur{true, i, best_k, best_net, best_emit, best_ms, c.incumbent_rank};

        // Deduplicate identical optimal prefixes deterministically (incumbent rank breaks ties).
        bool merged = false;
        for (int j = 0; j < n_eval; ++j) {
            if (!evals[j].valid || evals[j].k != cur.k) continue;
            if (!detail::same_prefix(cands[evals[j].idx].tokens, c.tokens, cur.k)) continue;
            ++dec.duplicates_deduped;
            if (detail::beats_candidate(cur.net, cur.rank, cur.k, cur.idx,
                                        evals[j].net, evals[j].rank, evals[j].k, evals[j].idx)) {
                evals[j] = cur;
            }
            merged = true;
            break;
        }
        if (!merged && n_eval < kMaxCandidates) {
            evals[n_eval++] = cur;
        }
    }

    // Select global winner against Neural incumbent (net = 0.0; ties stay with Neural).
    int best_slot = -1;
    for (int j = 0; j < n_eval; ++j) {
        if (!evals[j].valid) continue;
        if (evals[j].net <= kTieEps) continue;
        if (best_slot < 0 ||
            detail::beats_candidate(evals[j].net, evals[j].rank, evals[j].k, evals[j].idx,
                                    evals[best_slot].net, evals[best_slot].rank,
                                    evals[best_slot].k, evals[best_slot].idx)) {
            best_slot = j;
        }
    }

    if (best_slot >= 0) {
        const Eval& w = evals[best_slot];
        dec.winner_idx           = w.idx;
        dec.winner_source        = cands[w.idx].source;
        dec.chosen_k             = w.k;
        dec.winner_net_tokens    = w.net;
        dec.winner_expected_emit = w.emit;
        dec.winner_step_ms       = w.ms;
    }
    return dec;
}

// ============================================================================
// 2. Post-Neural Incremental Tail Competition
//
// Compares incremental expected tokens conditional on reaching the tail
// (`prefix_reach`) against incremental target verify time ONLY (NEVER
// subtracting draft time again!), accounting for any displaced deeper neural
// alternative (`displaced_value`, `min_displace_len`, `required_first_token`).
// ============================================================================
template <typename TotalTargetMsFn>
inline TailDecision plan_tail_competition(
    const Candidate* cands,
    int num_cands,
    int k_neural,
    double prefix_reach,
    double neural_rate,
    double base_target_ms,
    TotalTargetMsFn&& total_target_ms,
    double displaced_value = 0.0,
    int min_displace_len = 0,
    int32_t required_first_token = -1,
    int long_snap_cap = 0
) noexcept {
    TailDecision dec{};
    if (!cands || num_cands <= 0 || k_neural < 1 ||
        !std::isfinite(prefix_reach) || prefix_reach <= 0.0 ||
        !std::isfinite(neural_rate) || neural_rate <= 0.0 ||
        !std::isfinite(base_target_ms) || base_target_ms <= 0.0) {
        return dec;
    }

    const int n_in = std::min(num_cands, kMaxCandidates);
    const double reach     = std::clamp(prefix_reach, 0.0, 1.0);
    const double disp_val  = std::max(0.0, std::isfinite(displaced_value) ? displaced_value : 0.0);

    struct Eval {
        bool    valid  = false;
        int     idx    = -1;
        int     add    = 0;
        double  net    = 0.0;
        double  emit   = 0.0;
        double  dms    = 0.0;
        uint8_t rank   = 255u;
    };
    Eval evals[kMaxCandidates]{};
    int n_eval = 0;

    for (int i = 0; i < n_in; ++i) {
        const Candidate& c = cands[i];
        if (!c.eligible || c.source == Source::Neural) continue;
        // Preserve long-draft token agreement check for non-EditCopy tails.
        if (min_displace_len > 0 && c.source != Source::EditCopy &&
            required_first_token >= 0 && (c.len <= 0 || c.tokens[0] != required_first_token)) {
            continue;
        }
        const int eff_min = std::max({1, c.min_len, (c.source == Source::EditCopy ? min_displace_len : 0)});
        const int raw_max = (c.max_len > 0) ? std::min(c.len, c.max_len) : c.len;
        const int eff_max = std::min(raw_max, kMaxCandTokens);
        if (eff_max < eff_min) continue;

        ++dec.candidates_eligible;

        const double overhead_ms = std::max(0.0, c.lookup_ms) + std::max(0.0, c.commit_ms);
        const double margin      = std::max(0.0, c.front_margin);

        double cum_surv  = 1.0;
        double inc_emit  = 0.0;
        int    best_add  = 0;
        double best_net  = -1e300;
        double best_emit = 0.0;
        double best_dms  = 0.0;

        for (int a = 1; a <= eff_max; ++a) {
            cum_surv *= std::clamp(static_cast<double>(c.cond_p[a - 1]), 0.0, 1.0);
            inc_emit += reach * cum_surv;
            if (a < eff_min) continue;
            const double tot_ms = static_cast<double>(total_target_ms(a));
            if (!std::isfinite(tot_ms)) continue;
            // Strictly incremental target time (never negative, never subtracts draft cost!).
            const double dms = std::max(0.0, tot_ms - base_target_ms) + overhead_ms;
            const double net = inc_emit - neural_rate * dms - disp_val - margin;
            if (best_add == 0 || net > best_net + kTieEps) {
                best_add  = a;
                best_net  = net;
                best_emit = inc_emit;
                best_dms  = dms;
            }
        }
        if (best_add <= 0) continue;

        if (c.long_snappable && k_neural + best_add > ds41::kv_layout::kMaxCopyK &&
            long_snap_cap > ds41::kv_layout::kMaxCopyK) {
            const int snap_hi = std::min(k_neural + eff_max, long_snap_cap);
            const int snapped_total = ds41::staged_swa::snap_long_copy_k(k_neural + best_add, snap_hi);
            const int snapped_add   = snapped_total - k_neural;
            if (snapped_add >= eff_min && snapped_add <= eff_max && snapped_add != best_add) {
                double s_cum  = 1.0;
                double s_emit = 0.0;
                for (int a = 1; a <= snapped_add; ++a) {
                    s_cum *= std::clamp(static_cast<double>(c.cond_p[a - 1]), 0.0, 1.0);
                    s_emit += reach * s_cum;
                }
                const double tot_ms = static_cast<double>(total_target_ms(snapped_add));
                if (std::isfinite(tot_ms)) {
                    const double s_dms = std::max(0.0, tot_ms - base_target_ms) + overhead_ms;
                    best_add  = snapped_add;
                    best_emit = s_emit;
                    best_dms  = s_dms;
                    best_net  = s_emit - neural_rate * s_dms - disp_val - margin;
                }
            }
        }

        ++dec.candidates_evaluated;
        Eval cur{true, i, best_add, best_net, best_emit, best_dms, c.incumbent_rank};

        bool merged = false;
        for (int j = 0; j < n_eval; ++j) {
            if (!evals[j].valid || evals[j].add != cur.add) continue;
            if (!detail::same_prefix(cands[evals[j].idx].tokens, c.tokens, cur.add)) continue;
            ++dec.duplicates_deduped;
            if (detail::beats_candidate(cur.net, cur.rank, cur.add, cur.idx,
                                        evals[j].net, evals[j].rank, evals[j].add, evals[j].idx)) {
                evals[j] = cur;
            }
            merged = true;
            break;
        }
        if (!merged && n_eval < kMaxCandidates) {
            evals[n_eval++] = cur;
        }
    }

    int best_slot = -1;
    for (int j = 0; j < n_eval; ++j) {
        if (!evals[j].valid) continue;
        if (evals[j].net <= kTieEps) continue;
        if (best_slot < 0 ||
            detail::beats_candidate(evals[j].net, evals[j].rank, evals[j].add, evals[j].idx,
                                    evals[best_slot].net, evals[best_slot].rank,
                                    evals[best_slot].add, evals[best_slot].idx)) {
            best_slot = j;
        }
    }

    if (best_slot >= 0) {
        const Eval& w = evals[best_slot];
        dec.winner_idx        = w.idx;
        dec.winner_source     = cands[w.idx].source;
        dec.added_k           = w.add;
        dec.winner_net_tokens = w.net;
        dec.winner_inc_emit   = w.emit;
        dec.winner_delta_ms   = w.dms;
    }
    return dec;
}

} // namespace ds41::copy_compete
