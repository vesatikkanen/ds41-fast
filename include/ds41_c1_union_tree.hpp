#pragma once
// ============================================================================
// include/ds41_c1_union_tree.hpp — Multi-Source Parallel Union Tree Planner
//   (DSpark + EditCopy / PLD Co-Verification in 1 Target Pass within M <= 16)
//
// Strictly 0-ULP lossless (`TVD = 0.0` for both `T = 0` greedy and `T > 0`
// Shared-Gumbel verification; `BINV = 1` deterministic, zero new env flags,
// zero heap allocations, O(1) fast-skip on pure prose).
//
// Motivation:
//   Single-chain copy competition (`choose_c1_multisplit`, `DS41_COPY_COMPETE`)
//   forces a winner-take-all gamble at edit-vs-copy boundaries: either verify
//   the neural DSpark stem OR splice a single copy chain (discarding the neural
//   continuation). When DSpark predicts a 1-2 token edit while EditCopy/PLD
//   locks onto a verbatim continuation at depth j in {0..4} (or behind alt_0),
//   co-verifying BOTH the neural primary stem AND the diverging copy branch in
//   the SAME target forward pass (`M <= 16`) via COW fork slot 0 captures both
//   outcomes with zero custom attention masks.
//
// Invariants:
//   1. Strictly read-only on `const EditCopy*` and `const PromptLookup*`:
//      never calls catch_up(), never mutates cursors/history/RNG, swallows any
//      exception cleanly.
//   2. O(1) zero-overhead prose fast-path: skips EditCopy completely whenever
//      `!ec || !ec->is_caught_up() || !ec->has_live_cursor()`.
//   3. Exact shared-prefix deduplication & sibling uniqueness:
//      - Walks the shared prefix against `prim_toks` to find the exact
//        divergence depth `d_div` (`alt_tok != prim_toks[d_div]`).
//      - Never turns an identical-to-primary or behind-all linear tail into a
//        duplicate sibling.
//      - Never places duplicate `(depth, alt_tok)` siblings in the tree; when a
//        copy branch starts with an existing neural fork `(d_div, alt_tok)`, it
//        extends that fork node in place.
//   4. Coherent probability simplex at every depth `d`:
//      `q[d] + sum_{forks at d} p_hit <= 1.0`.
//   5. Honest Dinkelbach tok/s dominance:
//      Selects a union tree ONLY when it strictly beats BOTH the incumbent plan
//      (on both `E - lambda * T + margin` AND `E / T`) AND the priced linear
//      alternatives (single-chain splices, behind-all probe tails within
//      `max_m`, and optional uncapped behind-all / `LONG` EditCopy passed via
//      `best_linear_alt_val`), leaving `Wide-Verify` and `LONG=127` staged-SWA
//      untouched when pure long copy wins.
//   6. Exact runtime bounds: `M <= min(16, max_m)`, `d_div <= 7` (matches
//      8-CTA `rt_fork_sync_prefix_comp_kv_kernel`), `fork_len[0] <= 15`
//      (matches `kMaxWireForkLen` & `kMaxSpecEvenSlots = 8`).
// ============================================================================

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_config.h"
#include "ds41_copy_compete.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_prompt_lookup.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ds41::c1_union {

inline constexpr int    kMaxUnionM         = 16;
inline constexpr int    kMaxPrimaryK       = ds41::kv_layout::kMaxSpecK;        // 8
inline constexpr int    kMaxProbeDepth     = 4;                                 // probe j = 0..4 (+ behind alt_0)
inline constexpr int    kMaxForkDepth      = ds41::kv_layout::kMaxSpecK - 1;    // 7 (8-CTA sync_prefix_comp_kv)
inline constexpr int    kMaxBranchLen      = ds41::ctrl::kMaxWireForkLen;       // 15
inline constexpr int    kMaxBranchCont     = ds41::ctrl::kMaxWireForkCont;      // 14
inline constexpr int    kMaxUnionForks     = ds41::ctrl::kMaxWireForkBranches;  // 4
inline constexpr int    kMaxRawCandidates  = 16;
inline constexpr size_t kQueryHistTail     = 64u;
inline constexpr double kMinBranchReach    = 0.20;
inline constexpr double kUnionMinMargin    = 0.05;
inline constexpr double kUnionMinRatioGain = 1e-4;
inline constexpr double kTieEps            = 1e-9;

static_assert(kMaxBranchLen == ds41::kv_layout::kMaxForkBranchLen);
static_assert(kMaxBranchCont == kMaxBranchLen - 1);
static_assert(kMaxForkDepth == 7);

enum class BranchSource : uint8_t {
    None     = 0u,
    EditCopy = 1u,
    PLD      = 2u,
};

struct CopyProbe {
    BranchSource source      = BranchSource::None;
    int32_t      probe_depth = 0;      // 0..4
    bool         behind_alt0 = false;  // true => tokens follow alt0_tok at depth 0
    int32_t      alt0_tok    = -1;
    int32_t      len         = 0;      // in [0..kMaxBranchLen]
    int32_t      tokens[kMaxBranchLen]{};
    float        cond_p[kMaxBranchLen]{};
};

struct ExistingFork {
    int32_t depth    = -1;
    int32_t alt_tok  = -1;
    int32_t fork_len = 1;
    double  p_hit    = 0.0; // P(target == alt_tok at depth | prefix held)
    double  cont_ev  = 0.0; // extra expected tokens from existing fork_len > 1
};

struct UnionTreeInput {
    int32_t k_orig              = 0;
    int32_t k_inc               = 0;
    int32_t max_m               = kMaxUnionM;
    int32_t max_forks           = 1;
    int32_t max_gen_rem         = 1024; // r.params.max_tokens - r.generated
    int32_t max_pos_rem         = 1024; // (max_model_len - 1) - r.next_pos
    const int32_t* prim_toks    = nullptr;
    const double*  q            = nullptr; // [k_orig] calibrated P(prim[d] holds | prefix held)
    const int32_t* sib1_toks    = nullptr; // optional [k_orig]
    const double*  s1           = nullptr; // optional [k_orig] P(sib1[d] | prefix held)
    const int32_t* sib2_toks    = nullptr; // optional [k_orig]
    const double*  s2           = nullptr; // optional [k_orig] P(sib2[d] | prefix held)
    const uint8_t* pure_neural  = nullptr; // optional [k_orig]: 1 => depth allows fork
    int32_t num_inc_forks       = 0;
    ExistingFork inc_forks[kMaxUnionForks]{};
    double  inc_expected_emit   = 0.0;
    double  inc_expected_ms     = 0.0;
    double  best_linear_alt_val = -1e300; // Optional Dinkelbach value of uncapped behind-all / >15 long copy
    double  hurdle_tps          = 100.0;
    double  kv_ms               = 0.0;
    const double* plant_t_ms    = nullptr;
    ds41::c1::TreeCostV2Config cost{};
    int32_t eos_token_id        = ds41::kEosTokenId;
    bool    ignore_eos          = false;
    bool    allow_single_tok_branch = false;
};

struct UnionTreePlan {
    bool         use_union     = false;
    BranchSource branch_source = BranchSource::None;
    bool         extended_alt0 = false;
    int32_t      k_primary     = 0;
    int32_t      num_forks     = 0;
    int32_t      fork_depth[kMaxUnionForks] = {-1, -1, -1, -1};
    int32_t      fork_alt[kMaxUnionForks]   = {-1, -1, -1, -1};
    int32_t      fork_len[kMaxUnionForks]   = {1, 1, 1, 1};
    int32_t      fork0_cont[kMaxBranchCont] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
    int32_t      total_m       = 0;
    double       expected_emit = 0.0;
    double       expected_ms   = 0.0;
    double       inc_emit      = 0.0;
    double       inc_ms        = 0.0;
    double       net_gain      = 0.0;
};

namespace detail {

inline double clamp01(double x) noexcept {
    return std::isfinite(x) ? std::clamp(x, 0.0, 1.0) : 0.0;
}

inline bool valid_vocab_tok(int32_t tok) noexcept {
    return tok >= 0 && tok < ds41::kVocabSize;
}

inline void populate_pld_probe(
    CopyProbe& dst,
    int32_t probe_depth,
    bool behind_alt0,
    int32_t alt0_tok,
    const ds41::pld::PldResult& res,
    const ds41::c1::CensoredSurvivalWindow* pld_surv,
    float temperature,
    int32_t cap
) noexcept {
    dst = CopyProbe{};
    const int n = std::min<int>({static_cast<int>(res.count), cap, kMaxBranchLen});
    if (n <= 0) return;
    dst.source      = BranchSource::PLD;
    dst.probe_depth = probe_depth;
    dst.behind_alt0 = behind_alt0;
    dst.alt0_tok    = alt0_tok;
    dst.len         = n;

    const double prior_p = ds41::copy_compete::pld_prior_for_match(
        static_cast<int>(res.match_len), temperature);
    double prev_surv = 1.0;
    for (int i = 0; i < n; ++i) {
        dst.tokens[i] = res.tokens[i];
        const int depth = i + 1;
        double p_cond = prior_p;
        if (pld_surv && depth <= ds41::c1::CensoredSurvivalWindow::kMaxDepth) {
            const double cur_surv = pld_surv->blended_survival(
                depth, prior_p, ds41::c1::C1AdaptiveDepthState::kPriorWeight);
            p_cond = (prev_surv > 1e-9) ? std::clamp(cur_surv / prev_surv, 0.0, 1.0) : 0.0;
            prev_surv = cur_surv;
        } else {
            prev_surv *= prior_p;
        }
        dst.cond_p[i] = static_cast<float>(p_cond);
    }
}

inline void populate_ec_probe(
    CopyProbe& dst,
    int32_t probe_depth,
    bool behind_alt0,
    int32_t alt0_tok,
    const ds41::edit_copy::Draft& d,
    int32_t cap
) noexcept {
    dst = CopyProbe{};
    const int n = std::min<int>({d.n, cap, kMaxBranchLen});
    if (n <= 0) return;
    dst.source      = BranchSource::EditCopy;
    dst.probe_depth = probe_depth;
    dst.behind_alt0 = behind_alt0;
    dst.alt0_tok    = alt0_tok;
    dst.len         = n;
    for (int i = 0; i < n; ++i) {
        dst.tokens[i] = d.token[i];
        dst.cond_p[i] = static_cast<float>(clamp01(static_cast<double>(d.p[i])));
    }
}

// Calibrated root hit probability for a copy branch token `alt_tok` at depth `d`,
// respecting DSpark's top-3 simplex (`q[d]`, optional `s1[d]`, `s2[d]`):
//   - If `alt_tok == sib1`: max(s1, (1 - q) * p_copy_0)
//   - If `alt_tok == sib2`: max(s2, max(0, 1 - q - s1) * p_copy_0)
//   - If `alt_tok` is outside DSpark's top-3: bounded by remaining tail mass
//     `1 - q - s1 - s2` (with a modest 0.25 * (1 - q) floor only for proven
//     verbatim copies `p_copy_0 >= 0.90` where DSpark missed a long-range token).
inline double estimate_branch_root_p(
    int32_t d,
    int32_t alt_tok,
    double q_d,
    double p_copy_0,
    const int32_t* prim_toks,
    const int32_t* sib1_toks,
    const double* s1,
    const int32_t* sib2_toks,
    const double* s2
) noexcept {
    const double max_rem_d = std::max(0.0, 1.0 - q_d);
    if (max_rem_d <= 0.0) return 0.0;
    const double pc = clamp01(p_copy_0);
    const int32_t prim_tok = prim_toks ? prim_toks[d] : -1;

    const bool has_s1 = (sib1_toks != nullptr && s1 != nullptr &&
                         sib1_toks[d] >= 0 && sib1_toks[d] != prim_tok);
    const double p_s1 = has_s1 ? std::min(max_rem_d, clamp01(s1[d])) : 0.0;
    if (has_s1 && sib1_toks[d] == alt_tok) {
        return std::min(max_rem_d, std::max(p_s1, max_rem_d * pc));
    }

    const bool has_s2 = (sib2_toks != nullptr && s2 != nullptr &&
                         sib2_toks[d] >= 0 && sib2_toks[d] != prim_tok &&
                         (!has_s1 || sib2_toks[d] != sib1_toks[d]));
    const double rem_after_s1 = std::max(0.0, max_rem_d - p_s1);
    const double p_s2 = has_s2 ? std::min(rem_after_s1, clamp01(s2[d])) : 0.0;
    if (has_s2 && sib2_toks[d] == alt_tok) {
        return std::min(max_rem_d, std::max(p_s2, rem_after_s1 * pc));
    }

    if (!has_s1 && !has_s2) {
        return std::min(max_rem_d, max_rem_d * pc);
    }
    const double rem_outside = std::max(0.0, rem_after_s1 - p_s2);
    const double eff_rem = (pc >= 0.90)
        ? std::min(max_rem_d, std::max(rem_outside, 0.25 * max_rem_d))
        : rem_outside;
    return std::min(max_rem_d, eff_rem * pc);
}

} // namespace detail

// Honest step time model for a C=1 union tree with primary depth `k_prim`,
// branch-0 length `branch0_len` (>= 1), and `other_1row_forks` additional 1-row forks.
// Matches TreeCostV2Config::step_us() for M <= 8, honestly prices the M=8->9 cliff
// when present in `cost.step_ms[9]`, and automatically becomes cliff-free as soon as
// `cost.step_ms[9]` reflects a cliff-free M=9..16 kernel path.
inline double union_step_ms(
    int32_t k_prim,
    int32_t branch0_len,
    int32_t other_1row_forks,
    double kv_ms,
    const ds41::c1::TreeCostV2Config& cost,
    const double* plant_t_ms = nullptr
) noexcept {
    const int32_t m_prim = 1 + std::max<int32_t>(0, k_prim);
    const int32_t b_len  = std::max<int32_t>(1, branch0_len);
    const int32_t f_oth  = std::max<int32_t>(0, other_1row_forks);
    const int32_t f_tot  = 1 + f_oth;
    const int32_t cont   = b_len - 1;
    const int32_t m_tot  = m_prim + b_len + f_oth;

    const double kv = (std::isfinite(kv_ms) && kv_ms > 0.0) ? kv_ms : 0.0;
    double ms = cost.primary_ms(k_prim, plant_t_ms)
              + kv
              + static_cast<double>(f_tot) * cost.sibling_ms
              + static_cast<double>(cont) * cost.cont_ms;
    if (m_tot > 8 && m_prim <= 8) {
        const double m9_step = cost.primary_ms(8, plant_t_ms) - cost.primary_ms(7, plant_t_ms);
        if (std::isfinite(m9_step) && m9_step > cost.cont_ms) {
            ms += (m9_step - cost.cont_ms);
        }
    }
    return std::max(1.0, ms);
}

// Pure const zero-mutation multi-depth probing across EditCopy and PLD.
// Fast-skips EditCopy in O(1) whenever no live caught-up cursor exists (pure prose).
inline int collect_copy_probes(
    const ds41::edit_copy::EditCopy* ec,
    const ds41::pld::PromptLookup* pld,
    const int32_t* hist_tail,
    size_t hist_tail_len,
    int32_t last_token,
    const ds41::c1::CensoredSurvivalWindow* pld_surv,
    float temperature,
    int32_t k_orig,
    const int32_t* prim_toks,
    const double* q,
    int32_t alt0_tok,
    int32_t max_branch_cap,
    CopyProbe (&out)[kMaxRawCandidates]
) noexcept {
    if (!prim_toks || k_orig < 1 || max_branch_cap < 1) return 0;

    const bool ec_live = ec && ec->is_caught_up() && ec->has_live_cursor();
    const bool pld_on  = (pld != nullptr);
    if (!ec_live && !pld_on) return 0;

    const int32_t cap = std::min<int32_t>(max_branch_cap, kMaxBranchLen);
    const int32_t k_n = std::min<int32_t>(k_orig, kMaxPrimaryK);
    const int32_t max_j = std::min<int32_t>(kMaxProbeDepth, k_n - 1);

    // Zero-allocation stack query buffer for PLD probes.
    int32_t qbuf[kQueryHistTail + 1u + kMaxPrimaryK]{};
    size_t base_qlen = 0u;
    if (pld_on) {
        if (hist_tail && hist_tail_len > 0u) {
            const size_t take = std::min<size_t>(hist_tail_len, kQueryHistTail);
            const size_t off  = hist_tail_len - take;
            std::memcpy(qbuf, hist_tail + off, take * sizeof(int32_t));
            base_qlen = take;
        }
        qbuf[base_qlen++] = last_token;
    }

    int count = 0;
    double reach = 1.0;
    for (int32_t j = 0; j <= max_j && count < kMaxRawCandidates; ++j) {
        if (j > 0) {
            const double q_prev = q ? detail::clamp01(q[j - 1]) : 0.70;
            reach *= q_prev;
            if (reach < kMinBranchReach) break;
            if (pld_on) qbuf[base_qlen + static_cast<size_t>(j - 1)] = prim_toks[j - 1];
        }

        if (ec_live && count < kMaxRawCandidates) {
            ds41::edit_copy::Draft d{};
            try {
                d = ec->propose(cap, (j > 0) ? prim_toks : nullptr, j);
            } catch (...) {
                d = {};
            }
            if (d.n > 0) {
                detail::populate_ec_probe(out[count], j, false, -1, d, cap);
                if (out[count].len > 0) ++count;
            }
        }
        if (pld_on && count < kMaxRawCandidates) {
            const auto pres = pld->propose_for_tail(qbuf, base_qlen + static_cast<size_t>(j), cap);
            if (pres.count > 0u) {
                detail::populate_pld_probe(out[count], j, false, -1, pres, pld_surv, temperature, cap);
                if (out[count].len > 0) ++count;
            }
        }
    }

    // Also probe behind existing depth-0 runner-up `alt0_tok` (if any) to turn a 1-row
    // neural fork at d=0 into a multi-token verbatim copy continuation!
    if (alt0_tok >= 0 && alt0_tok != prim_toks[0] && cap >= 2 && count < kMaxRawCandidates) {
        const int32_t cont_cap = cap - 1;
        if (ec_live && count < kMaxRawCandidates) {
            ds41::edit_copy::Draft d{};
            try {
                d = ec->propose(cont_cap, &alt0_tok, 1);
            } catch (...) {
                d = {};
            }
            if (d.n > 0) {
                detail::populate_ec_probe(out[count], 0, true, alt0_tok, d, cont_cap);
                if (out[count].len > 0) ++count;
            }
        }
        if (pld_on && count < kMaxRawCandidates) {
            qbuf[base_qlen] = alt0_tok;
            const auto pres = pld->propose_for_tail(qbuf, base_qlen + 1u, cont_cap);
            if (pres.count > 0u) {
                detail::populate_pld_probe(out[count], 0, true, alt0_tok, pres, pld_surv, temperature, cont_cap);
                if (out[count].len > 0) ++count;
            }
        }
    }

    return count;
}

// Joint Dinkelbach optimizer for Multi-Source Parallel Union Tree (`M <= 16`).
// Compares every valid `(k_prim, copy_branch, branch_len, kept_neural_forks)`
// against BOTH the incumbent plan AND the best single linear copy splice,
// deduplicating shared prefixes and prohibiting duplicate siblings.
inline UnionTreePlan plan_c1_union_tree(
    const UnionTreeInput& in,
    const CopyProbe* probes,
    int num_probes
) noexcept {
    UnionTreePlan best{};
    if (!probes || num_probes <= 0 || !in.prim_toks || !in.q) return best;
    if (in.k_orig < 1 || in.max_forks < 1 || in.max_m < 3) return best;
    if (!std::isfinite(in.hurdle_tps) || in.hurdle_tps <= 0.0) return best;

    const int32_t k_orig    = std::min<int32_t>(in.k_orig, kMaxPrimaryK);
    const int32_t k_inc     = std::clamp<int32_t>(in.k_inc, 0, k_orig);
    const int32_t max_m     = std::min<int32_t>(in.max_m, kMaxUnionM);
    const int32_t max_forks = std::clamp<int32_t>(in.max_forks, 1, kMaxUnionForks);
    const int32_t n_probes  = std::min<int32_t>(num_probes, kMaxRawCandidates);
    const double  lambda    = in.hurdle_tps * 0.001;
    const double  kv_ms     = (std::isfinite(in.kv_ms) && in.kv_ms > 0.0) ? in.kv_ms : 0.0;

    // Precompute sanitized primary probabilities q[d], reach S_pre[d], and cumulative primary emit.
    double q_s[kMaxPrimaryK]{};
    double s_pre[kMaxPrimaryK + 1]{};
    double cum_prim[kMaxPrimaryK + 1]{};
    s_pre[0] = 1.0;
    cum_prim[0] = 1.0; // guaranteed root/bonus token
    for (int32_t d = 0; d < k_orig; ++d) {
        q_s[d] = detail::clamp01(in.q[d]);
        s_pre[d + 1] = s_pre[d] * q_s[d];
        cum_prim[d + 1] = cum_prim[d] + s_pre[d + 1];
    }

    // Sanitize incumbent forks (deduplicated, valid depth/token, and full per-depth simplex).
    ExistingFork inc_f[kMaxUnionForks]{};
    int32_t n_inc_f = 0;
    int32_t inc_fork_rows = 0;
    double inc_used_at_d[kMaxPrimaryK]{};
    const int32_t raw_nf = std::clamp<int32_t>(in.num_inc_forks, 0, kMaxUnionForks);
    for (int32_t i = 0; i < raw_nf; ++i) {
        const auto& ef = in.inc_forks[i];
        if (ef.depth < 0 || ef.depth >= k_inc || ef.depth > kMaxForkDepth) continue;
        if (!detail::valid_vocab_tok(ef.alt_tok) || ef.alt_tok == in.prim_toks[ef.depth]) continue;
        bool dup = false;
        for (int32_t g = 0; g < n_inc_f; ++g) {
            if (inc_f[g].depth == ef.depth && inc_f[g].alt_tok == ef.alt_tok) { dup = true; break; }
        }
        if (dup) continue;
        ExistingFork clean = ef;
        clean.fork_len = std::clamp<int32_t>(ef.fork_len, 1, kMaxBranchLen);
        const double rem_d = std::max(0.0, 1.0 - q_s[ef.depth] - inc_used_at_d[ef.depth]);
        clean.p_hit    = std::min(detail::clamp01(ef.p_hit), rem_d);
        inc_used_at_d[ef.depth] += clean.p_hit;
        clean.cont_ev  = (std::isfinite(ef.cont_ev) && ef.cont_ev > 0.0) ? ef.cont_ev : 0.0;
        inc_f[n_inc_f++] = clean;
        inc_fork_rows += clean.fork_len;
    }

    // Compute exact incumbent expected emit & ms if not supplied.
    double inc_emit = in.inc_expected_emit;
    if (!std::isfinite(inc_emit) || inc_emit <= 0.0) {
        inc_emit = cum_prim[k_inc];
        for (int32_t i = 0; i < n_inc_f; ++i) {
            inc_emit += s_pre[inc_f[i].depth] * inc_f[i].p_hit + inc_f[i].cont_ev;
        }
    }
    double inc_ms = in.inc_expected_ms;
    if (!std::isfinite(inc_ms) || inc_ms <= 0.0) {
        const int32_t inc_cont = std::max<int32_t>(0, inc_fork_rows - n_inc_f);
        inc_ms = in.cost.primary_ms(k_inc, in.plant_t_ms)
               + kv_ms
               + static_cast<double>(n_inc_f) * in.cost.sibling_ms
               + static_cast<double>(inc_cont) * in.cost.cont_ms;
        inc_ms = std::max(1.0, inc_ms);
    }
    const double inc_val = inc_emit - lambda * inc_ms;
    const double inc_tps = inc_emit / inc_ms;

    // Normalize every raw probe into a deduplicated diverging branch anchored at exact (d_div, alt_tok),
    // while also pricing any behind-all linear tail (probes agreeing with the full primary stem)
    // into `best_linear_splice_val` so a union tree can NEVER displace a superior linear tail!
    double best_linear_splice_val = inc_val;
    if (std::isfinite(in.best_linear_alt_val) && in.best_linear_alt_val > best_linear_splice_val) {
        best_linear_splice_val = in.best_linear_alt_val;
    }
    struct NormBranch {
        BranchSource source        = BranchSource::None;
        int32_t      d_div         = -1;
        int32_t      alt_tok       = -1;
        bool         extends_inc   = false;
        int32_t      inc_fork_idx  = -1;
        int32_t      len           = 0; // total tokens in branch including alt_tok (>= 1)
        int32_t      toks[kMaxBranchLen]{};
        double       cond_p[kMaxBranchLen]{};
        double       p_copy_0      = 0.0;
    };
    NormBranch branches[kMaxRawCandidates]{};
    int32_t n_branches = 0;

    for (int32_t pi = 0; pi < n_probes; ++pi) {
        const CopyProbe& pr = probes[pi];
        if (pr.source == BranchSource::None || pr.len <= 0) continue;

        NormBranch nb{};
        nb.source = pr.source;
        if (pr.behind_alt0) {
            if (!detail::valid_vocab_tok(pr.alt0_tok) || pr.alt0_tok == in.prim_toks[0]) continue;
            if (in.pure_neural && in.pure_neural[0] == 0u) continue;
            nb.d_div   = 0;
            nb.alt_tok = pr.alt0_tok;
            nb.toks[0] = pr.alt0_tok;
            nb.cond_p[0] = 1.0;
            nb.p_copy_0 = 0.0;
            int32_t blen = 1;
            const bool alt0_is_eos = (!in.ignore_eos && pr.alt0_tok == in.eos_token_id);
            if (!alt0_is_eos) {
                for (int32_t t = 0; t < pr.len && blen < kMaxBranchLen; ++t) {
                    const int32_t tk = pr.tokens[t];
                    if (!detail::valid_vocab_tok(tk)) break;
                    nb.toks[blen]   = tk;
                    nb.cond_p[blen] = detail::clamp01(static_cast<double>(pr.cond_p[t]));
                    ++blen;
                    if (!in.ignore_eos && tk == in.eos_token_id) break;
                }
            }
            if (blen < 2) continue; // behind_alt0 needs at least 1 continuation token
            nb.len = blen;
        } else {
            const int32_t j = pr.probe_depth;
            if (j < 0 || j >= k_orig) continue;
            // Walk shared prefix against primary neural stem to exact divergence point!
            int32_t m = 0;
            while (m < pr.len && (j + m) < k_orig && pr.tokens[m] == in.prim_toks[j + m]) {
                ++m;
            }
            // Identical to primary or behind-all linear tail -> NOT a diverging fork!
            // If the probe extends past k_orig, price that behind-all linear tail honestly into
            // best_linear_splice_val before skipping fork creation.
            if ((j + m) >= k_orig && m < pr.len) {
                const int32_t max_tail_l = std::min<int32_t>({
                    pr.len - m,
                    max_m - 1 - k_orig,
                    in.max_gen_rem - k_orig - 1,
                    in.max_pos_rem - k_orig
                });
                if (max_tail_l >= ds41::edit_copy::kMinCopyK) {
                    double t_chain = 1.0;
                    double t_sum = 0.0;
                    for (int32_t tl = 1; tl <= max_tail_l; ++tl) {
                        t_chain *= detail::clamp01(static_cast<double>(pr.cond_p[m + tl - 1]));
                        t_sum += t_chain;
                        if (tl < ds41::edit_copy::kMinCopyK) continue;
                        const double tail_emit = cum_prim[k_orig] + s_pre[k_orig] * t_sum;
                        const double tail_ms   = std::max(1.0, in.cost.primary_ms(k_orig + tl, in.plant_t_ms) + kv_ms);
                        const double tail_val  = tail_emit - lambda * tail_ms;
                        if (tail_val > best_linear_splice_val) {
                            best_linear_splice_val = tail_val;
                        }
                    }
                }
                continue;
            }
            if (m >= pr.len || (j + m) >= k_orig) continue;
            const int32_t d_div = j + m;
            if (d_div > kMaxForkDepth) continue;
            if (in.pure_neural && in.pure_neural[d_div] == 0u) continue;
            const int32_t alt = pr.tokens[m];
            if (!detail::valid_vocab_tok(alt) || alt == in.prim_toks[d_div]) continue;

            nb.d_div    = d_div;
            nb.alt_tok  = alt;
            nb.p_copy_0 = detail::clamp01(static_cast<double>(pr.cond_p[m]));
            int32_t blen = 0;
            for (int32_t t = m; t < pr.len && blen < kMaxBranchLen; ++t) {
                const int32_t tk = pr.tokens[t];
                if (!detail::valid_vocab_tok(tk)) break;
                nb.toks[blen]   = tk;
                nb.cond_p[blen] = detail::clamp01(static_cast<double>(pr.cond_p[t]));
                ++blen;
                if (!in.ignore_eos && tk == in.eos_token_id) break;
            }
            if (blen < 1) continue;
            nb.len = blen;
        }

        // Match against incumbent forks (prevents duplicate siblings!).
        for (int32_t fi = 0; fi < n_inc_f; ++fi) {
            if (inc_f[fi].depth == nb.d_div && inc_f[fi].alt_tok == nb.alt_tok) {
                nb.extends_inc  = true;
                nb.inc_fork_idx = fi;
                break;
            }
        }
        const int32_t min_len = nb.extends_inc ? 2 : (in.allow_single_tok_branch ? 1 : 2);
        if (nb.len < min_len) continue;

        // Deduplicate identical normalized branches (keep higher first-2-token expected value).
        bool merged = false;
        for (int32_t bi = 0; bi < n_branches; ++bi) {
            if (branches[bi].d_div != nb.d_div || branches[bi].len != nb.len) continue;
            if (std::memcmp(branches[bi].toks, nb.toks, static_cast<size_t>(nb.len) * sizeof(int32_t)) != 0) {
                continue;
            }
            if (nb.p_copy_0 > branches[bi].p_copy_0 + kTieEps) {
                branches[bi] = nb;
            }
            merged = true;
            break;
        }
        if (!merged && n_branches < kMaxRawCandidates) {
            branches[n_branches++] = nb;
        }
    }

    if (n_branches == 0) return best;

    // Also compute the best single-chain linear splice (`prim[0..d_div-1] + branch[0..L-1]`, no neural tail)
    // so the union tree only activates when co-verifying BOTH branches beats EVERY single linear chain!
    for (int32_t bi = 0; bi < n_branches; ++bi) {
        const auto& br = branches[bi];
        if (br.extends_inc && br.p_copy_0 <= 0.0) continue; // pure behind_alt0 has no unconditional copy prob
        const int32_t max_lin_l = std::min<int32_t>({
            br.len,
            max_m - 1 - br.d_div,
            in.max_gen_rem - br.d_div - 1,
            in.max_pos_rem - br.d_div
        });
        if (max_lin_l < ds41::edit_copy::kMinCopyK) continue;
        // Match exact root hit probability used by the union branch below so linear vs union
        // is strictly apples-to-apples on the identical simplex.
        const double p0_lin = detail::estimate_branch_root_p(
            br.d_div, br.alt_tok, q_s[br.d_div], br.p_copy_0,
            in.prim_toks, in.sib1_toks, in.s1, in.sib2_toks, in.s2);
        double chain = p0_lin;
        double copy_sum = 0.0;
        for (int32_t l = 1; l <= max_lin_l; ++l) {
            if (l > 1) chain *= br.cond_p[l - 1];
            copy_sum += chain;
            if (l < ds41::edit_copy::kMinCopyK) continue;
            const int32_t tot_k = br.d_div + l;
            const double lin_emit = cum_prim[br.d_div] + s_pre[br.d_div] * copy_sum;
            const double lin_ms   = std::max(1.0, in.cost.primary_ms(tot_k, in.plant_t_ms) + kv_ms);
            const double lin_val  = lin_emit - lambda * lin_ms;
            if (lin_val > best_linear_splice_val) {
                best_linear_splice_val = lin_val;
            }
        }
    }

    // Joint search over (branch bi, primary depth k_prim, branch length L, kept 1-row neural forks).
    double best_val = inc_val;
    bool   found    = false;

    for (int32_t bi = 0; bi < n_branches; ++bi) {
        const auto& br = branches[bi];
        const int32_t min_len = br.extends_inc ? 2 : (in.allow_single_tok_branch ? 1 : 2);
        const int32_t min_k_prim = std::max<int32_t>(1, br.d_div + 1);
        const int32_t max_k_prim = std::min<int32_t>({k_orig, max_m - 1 - min_len, in.max_pos_rem, in.max_gen_rem - 1});
        if (max_k_prim < min_k_prim) continue;

        // Determine branch 0's root hit probability given prefix held (strictly bounded by top-3 simplex).
        double base_p_hit0 = 0.0;
        const double max_rem_d = std::max(0.0, 1.0 - q_s[br.d_div]);
        if (br.extends_inc && br.inc_fork_idx >= 0) {
            base_p_hit0 = inc_f[br.inc_fork_idx].p_hit;
            if (br.p_copy_0 > 0.0) {
                const double copy_est = detail::estimate_branch_root_p(
                    br.d_div, br.alt_tok, q_s[br.d_div], br.p_copy_0,
                    in.prim_toks, in.sib1_toks, in.s1, in.sib2_toks, in.s2);
                base_p_hit0 = std::min(max_rem_d, std::max(base_p_hit0, copy_est));
            }
        } else {
            base_p_hit0 = detail::estimate_branch_root_p(
                br.d_div, br.alt_tok, q_s[br.d_div], br.p_copy_0,
                in.prim_toks, in.sib1_toks, in.s1, in.sib2_toks, in.s2);
        }
        if (base_p_hit0 <= 1e-6) continue;

        // Precompute continuation multiplier:
        //   mult[L] = 1 + sum_{t=1}^{L-1} prod_{r=1}^{t} cond_p[r]
        // Exact: hitting alt_tok yields +1 bonus token (row 0), and matching cont[0..t-1] yields +t more!
        double mult[kMaxBranchLen + 1]{};
        double c_prod = 1.0;
        mult[1] = 1.0;
        for (int32_t l = 2; l <= br.len; ++l) {
            c_prod *= br.cond_p[l - 1];
            mult[l] = mult[l - 1] + c_prod;
        }

        // Remaining token/position budget along branch 0:
        // emitted on full branch win = (d_div + 1) + L <= max_gen_rem
        // max position on branch 0 = base_pos + d_div + L <= max_model_len - 1 => d_div + L <= max_pos_rem
        const int32_t hard_branch_cap = std::min<int32_t>({
            br.len,
            in.max_gen_rem - br.d_div - 1,
            in.max_pos_rem - br.d_div
        });
        if (hard_branch_cap < min_len) continue;

        for (int32_t k_prim = min_k_prim; k_prim <= max_k_prim; ++k_prim) {
            const int32_t max_l_here = std::min<int32_t>(hard_branch_cap, max_m - 1 - k_prim);
            if (max_l_here < min_len) continue;

            // Collect non-conflicting existing 1-row neural forks eligible to ride alongside branch 0,
            // sorted descending by expected gain.
            struct OtherFork {
                int32_t depth   = -1;
                int32_t alt_tok = -1;
                double  p_hit   = 0.0;
                double  ev      = 0.0;
            };
            OtherFork oth[kMaxUnionForks]{};
            int32_t n_oth = 0;
            for (int32_t fi = 0; fi < n_inc_f; ++fi) {
                const auto& ef = inc_f[fi];
                if (ef.depth >= k_prim) continue;
                if (ef.depth == br.d_div && ef.alt_tok == br.alt_tok) continue; // same node as branch 0!
                const double ev = s_pre[ef.depth] * ef.p_hit;
                if (ev <= lambda * in.cost.sibling_ms) continue;
                oth[n_oth++] = {ef.depth, ef.alt_tok, ef.p_hit, ev};
            }
            // Insertion sort descending by ev.
            for (int32_t i = 1; i < n_oth; ++i) {
                const OtherFork key = oth[i];
                int32_t j = i - 1;
                while (j >= 0 && oth[j].ev < key.ev) { oth[j + 1] = oth[j]; --j; }
                oth[j + 1] = key;
            }

            for (int32_t l = min_len; l <= max_l_here; ++l) {
                const int32_t max_oth_fit = std::min<int32_t>({
                    n_oth,
                    max_forks - 1,
                    max_m - 1 - k_prim - l
                });

                // Try keeping 0..max_oth_fit other 1-row forks (enforcing full per-depth simplex!).
                for (int32_t keep_o = 0; keep_o <= max_oth_fit; ++keep_o) {
                    double used_at_d[kMaxPrimaryK]{};
                    double oth_ev_sum = 0.0;
                    for (int32_t oi = 0; oi < keep_o; ++oi) {
                        const int32_t od = oth[oi].depth;
                        const double rem_od = std::max(0.0, 1.0 - q_s[od] - used_at_d[od]);
                        const double eff_op = std::min(oth[oi].p_hit, rem_od);
                        used_at_d[od] += eff_op;
                        oth_ev_sum += s_pre[od] * eff_op;
                    }
                    const double cap_p0 = std::max(0.0, 1.0 - q_s[br.d_div] - used_at_d[br.d_div]);
                    const double eff_p0 = std::min(base_p_hit0, cap_p0);
                    if (eff_p0 <= 1e-6) continue;

                    const double branch_ev  = s_pre[br.d_div] * eff_p0 * mult[l];
                    const double total_emit = cum_prim[k_prim] + branch_ev + oth_ev_sum;
                    const double total_ms   = union_step_ms(k_prim, l, keep_o, kv_ms, in.cost, in.plant_t_ms);
                    const double val        = total_emit - lambda * total_ms;
                    const double tps        = total_emit / total_ms;

                    // Require strict dominance over BOTH incumbent AND best single linear splice!
                    const double min_req_val = std::max(inc_val + kUnionMinMargin, best_linear_splice_val + kTieEps);
                    if (val <= min_req_val) continue;
                    if (tps <= inc_tps + kUnionMinRatioGain) continue;

                    const int32_t total_m = 1 + k_prim + l + keep_o;
                    const bool better = !found ||
                        (val > best_val + kTieEps) ||
                        (std::fabs(val - best_val) <= kTieEps && total_m < best.total_m);
                    if (better) {
                        found = true;
                        best_val = val;
                        best = UnionTreePlan{};
                        best.use_union     = true;
                        best.branch_source = br.source;
                        best.extended_alt0 = br.extends_inc || (br.p_copy_0 <= 0.0);
                        best.k_primary     = k_prim;
                        best.num_forks     = 1 + keep_o;
                        best.fork_depth[0] = br.d_div;
                        best.fork_alt[0]   = br.alt_tok;
                        best.fork_len[0]   = l;
                        for (int32_t c = 0; c < l - 1; ++c) {
                            best.fork0_cont[c] = br.toks[c + 1];
                        }
                        for (int32_t oi = 0; oi < keep_o; ++oi) {
                            best.fork_depth[1 + oi] = oth[oi].depth;
                            best.fork_alt[1 + oi]   = oth[oi].alt_tok;
                            best.fork_len[1 + oi]   = 1;
                        }
                        best.total_m       = total_m;
                        best.expected_emit = total_emit;
                        best.expected_ms   = total_ms;
                        best.inc_emit      = inc_emit;
                        best.inc_ms        = inc_ms;
                        best.net_gain      = val - inc_val;
                    }
                }
            }
        }
    }

    return best;
}

// ============================================================================
// Exact Lossless Union-Tree Step Verifier (mirrors 12_step_tp4.cuh verbatim)
//   Works for ANY M <= 16, F <= 4, fork_len[0] <= 15 at BOTH T = 0 and T > 0
//   (Shared-Gumbel, TVD = 0.0, 0-ULP). Used by host unit & simulation tests.
// ============================================================================
struct UnionVerifyResult {
    int32_t accepted_primary = 0;
    bool    took_sibling     = false;
    int32_t hit_fork_idx     = -1;
    int32_t win_fork_kv_len  = 0;
    int32_t emitted_count    = 0;
    int32_t emitted_tokens[kMaxUnionM + kMaxPrimaryK]{};
};

inline UnionVerifyResult verify_union_tree_from_sampled(
    const int32_t* sampled_row_tokens,
    int32_t total_rows,
    int32_t k_primary,
    const int32_t* primary_drafts,
    int32_t num_forks,
    const int32_t* fork_depths,
    const int32_t* fork_alts,
    const int32_t* fork_lens,
    const int32_t* fork_row_offsets,
    const int32_t* fork0_cont_toks,
    int32_t remaining_tokens,
    int32_t eos_token_id = ds41::kEosTokenId
) noexcept {
    UnionVerifyResult r{};
    if (!sampled_row_tokens || total_rows < 1 || remaining_tokens <= 0) return r;
    const int32_t safe_rows = std::min<int32_t>(total_rows, kMaxUnionM);

    const int32_t k_eff = std::clamp<int32_t>(k_primary, 0, safe_rows - 1);
    int32_t a = 0;
    while (a < k_eff && primary_drafts && sampled_row_tokens[a] == primary_drafts[a]) {
        ++a;
    }
    r.accepted_primary = a;

    constexpr int32_t kRawCap = kMaxUnionM + kMaxPrimaryK;
    int32_t raw_toks[kRawCap]{};
    int32_t raw_n = 0;
    for (int32_t j = 0; j <= a && j < safe_rows && raw_n < kRawCap; ++j) {
        raw_toks[raw_n++] = sampled_row_tokens[j];
    }

    if (num_forks > 0 && fork_depths && fork_alts && fork_lens && fork_row_offsets) {
        for (int32_t fi = 0; fi < num_forks; ++fi) {
            if (a == fork_depths[fi] && raw_toks[a] == fork_alts[fi]) {
                const int32_t flen = (fi == 0 && fork_lens[0] >= 1)
                    ? std::min<int32_t>(fork_lens[0], kMaxBranchLen)
                    : 1;
                const int32_t row0 = fork_row_offsets[fi];
                if (row0 >= 0 && row0 + flen <= safe_rows) {
                    r.took_sibling = true;
                    r.hit_fork_idx = fi;
                    for (int32_t fj = 0; fj < flen && raw_n < kRawCap; ++fj) {
                        const int32_t y_f = sampled_row_tokens[row0 + fj];
                        raw_toks[raw_n++] = y_f;
                        if (fj + 1 >= flen) break;
                        if (!fork0_cont_toks || y_f != fork0_cont_toks[fj]) break;
                    }
                    break;
                }
            }
        }
    }

    const int32_t cap = std::min<int32_t>(raw_n, remaining_tokens);
    for (int32_t j = 0; j < cap; ++j) {
        r.emitted_tokens[r.emitted_count++] = raw_toks[j];
        if (eos_token_id >= 0 && raw_toks[j] == eos_token_id) break;
    }

    if (r.took_sibling) {
        r.win_fork_kv_len = std::max<int32_t>(0, r.emitted_count - (r.accepted_primary + 1));
        if (r.win_fork_kv_len <= 0) {
            r.took_sibling = false;
            r.hit_fork_idx = -1;
        }
    }
    return r;
}

} // namespace ds41::c1_union
