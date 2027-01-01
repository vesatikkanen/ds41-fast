#pragma once
// ============================================================================
// include/ds41_c1_opt_tree.hpp — Joint depth + sibling planner for greedy C=1
//   DS41_C1_OPT_TREE (default 1 since v0.13.0; 0 = the v0.12.0 planner, unchanged)
//
// T > 0 already plans depth and siblings together (routing::Planner). T = 0 does
// not: it picks the primary depth K as if no sibling existed, then a fixed gate
// (p1 < 0.60 && p2 > 0.22) may add one sibling. This planner makes both choices
// at once for T = 0 and prices every row with the measured TreeCostV2 curve.
//
//   maximise  E(tree) - lambda * T(tree)
//     E = 1 + sum_{d<K} prod_{i<=d} q_i + sum_{forks at d<K} prod_{i<d} q_i * s_d
//     T = step_ms[1 + K] + F * sibling_ms + kv_ms
//     q_d = P(primary token d is the target's | prefix accepted)
//     s_d = P(the draft's runner-up is the target's, primary is not | prefix accepted)
//   lambda is the request's own renewal rate (TreeRenewalState), in tokens per ms.
//
// For a fixed K the value of a sibling does not depend on the other siblings, so
// taking the best ones above the row price is exact, and scanning K covers every
// admissible (K, forks) pair. tests/test_c1_opt_tree_host.cpp checks this against
// enumeration.
//
// Below, "shipped" is the v0.12.0 planner, which this one falls back to.
//
// Confident long chains keep the shipped plan: the shipped depth rule verifies
// kKeepShippedFromK or more drafted tokens and the confidence head expects all of
// them to be accepted with probability >= kKeepShippedReach. On recorded greedy
// steps this planner added a sibling to 9-20 % of those chains and gained nothing
// from it (-0.5..+0.1 % on them, by cohort); below that probability it still gains.
// Leaving them alone also keeps what follows the depth choice unchanged on repetitive
// output such as JSON: the copied rows appended after a full draft, and the
// K = 5 -> 7 width ladder, which needs five accepted tokens.
//
// q and s come from two small frozen logistic models of the confidence head and
// the draft's top-2 probabilities. The raw probabilities are not good enough: in
// offline replay the same planner loses its whole gain without them.
//
// Lossless: at T = 0 every emitted token is the target argmax on an accepted
// prefix, so the tree only decides how many tokens a step yields. The plan is a
// pure function of request-local inputs and frozen tables (no clock, no
// cross-request state), as BINV=1 requires.
// ============================================================================

#include "ds41_c1_decode.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::c1 {

struct OptTreeWeights {
    // logit q = primary[0] + primary[1] * logit(conf) + primary[2] * logit(p1)
    //           + (depth >= kDeepFrom ? deep : 0)
    double primary[3];
    double deep;
    // logit P(runner-up hits | primary missed)
    //   = sibling[0] + sibling[1] * logit(p2 / (1 - p1)) + sibling[2] * logit(conf)
    double sibling[3];
};

// primary/sibling: fitted on 79,712 TRC3 steps (C=8, K <= 5, code/thinking/prose).
// deep: fitted on greedy C=1 capture x2, where positions 6 and 7 are accepted less
// often than the model says; confirmed on capture x1s.
inline constexpr OptTreeWeights kOptTreeWeights{
    {-0.4152, 0.6650, 0.4123}, -1.055, {-0.6747, 0.5876, 0.4436}};

// The shipped plan is kept as is from this shipped depth and full-acceptance probability.
inline constexpr int    kKeepShippedFromK = 5;
inline constexpr double kKeepShippedReach = 0.4;

// DS41_GREEDY_TREE_V2 (default 1 on W in {2, 3, 4}, default 0 on W == 1; explicit "0"/"1" overrides):
// Full E - lambda * T greedy tree search with 1st+2nd runner-up forks, route-union
// unique-expert cost (~753 us/expert), head-to-head comparison against confident
// linear chains (with structured-output margin guard), and W in {3, 4} greedy extension
// of already-generated unconsumed primaries.
inline constexpr bool parse_greedy_tree_v2(const char* v, bool by_default = false) noexcept {
    if (v == nullptr || v[0] == '\0') return by_default;
    return v[0] == '1' && v[1] == '\0';
}
inline bool env_greedy_tree_v2(int world_size = 4) noexcept {
    return parse_greedy_tree_v2(
        std::getenv("DS41_GREEDY_TREE_V2"), ds41::tp::tp_feature_policy(world_size).default_greedy_tree_v2);
}

struct OptTreeConfig {
    bool enabled = true; // DS41_C1_OPT_TREE (unset, empty or "1" = on, anything else = off)
    bool long_drafts = false; // DS41_GREEDY_LONG_DRAFTS (unset, empty or "1" = on), one and two ranks: extend_full_draft() below
    bool greedy_tree_v2 = false; // DS41_GREEDY_TREE_V2 (default 1 on W in {2, 3, 4}, 0 on W == 1)
    bool w4_long_drafts = false; // W in {3, 4} greedy unconsumed-primary extension when DS41_GREEDY_TREE_V2=1 (never mutates W1-2)

    static OptTreeConfig from_env(int world_size = 4) noexcept {
        OptTreeConfig cfg{};
        const bool resident_ring = (world_size == 3 || world_size == 4);
        cfg.enabled = default_on(std::getenv("DS41_C1_OPT_TREE"));
        cfg.long_drafts = cfg.enabled && world_size <= 2 && default_on(std::getenv("DS41_GREEDY_LONG_DRAFTS"));
        cfg.greedy_tree_v2 =
            cfg.enabled && parse_greedy_tree_v2(
                               std::getenv("DS41_GREEDY_TREE_V2"),
                               ds41::tp::tp_feature_policy(world_size).default_greedy_tree_v2);
        cfg.w4_long_drafts = cfg.greedy_tree_v2 && resident_ring;
        return cfg;
    }

    // Startup agreement tag over the weights and the limits; 0 when off, so the v0.12.0 digest is unchanged.
    uint64_t digest_u64() const noexcept {
        if (!enabled) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        const auto mix = [&h](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        const auto mix_w = [&mix](double w) noexcept {
            mix(static_cast<uint64_t>(std::llround(w * 10000.0)));
        };
        mix(0x4F50545452454532ULL); // "OPTTREE2"
        for (const double w : kOptTreeWeights.primary) mix_w(w);
        mix_w(kOptTreeWeights.deep);
        for (const double w : kOptTreeWeights.sibling) mix_w(w);
        mix(static_cast<uint64_t>(kKeepShippedFromK));
        mix_w(kKeepShippedReach);
        if (long_drafts) mix(0x4C4F4E4744524654ULL); // "LONGDRFT"
        if (greedy_tree_v2) mix(0x4754524545563231ULL); // "GTREEV21"
        return h;
    }
};

struct OptTreePlan {
    static constexpr int kMaxK         = 8; // draft positions scored
    static constexpr int kMaxTreeK     = 7; // M = 1 + K + total_fork_rows <= 8 (specialised C1 MoE rows)
    static constexpr int kMaxM         = 8;
    static constexpr int kMaxForks     = 4;
    static constexpr int kMaxContSteps = 2; // in-graph d=0 alt1 continuation rows (L_fork0 in 1..3)

    bool   valid = false;          // false: confident long chain or unusable inputs, keep the shipped planner
    bool   probs_valid = false;    // true once q[], s[], and s2[] were computed from valid inputs (even on keep-shipped bailout)
    int    k = 0;
    int    num_forks = 0;
    int    total_fork_rows = 0;    // sum_{i < num_forks} fork_len[i] (1 + k + total_fork_rows <= kMaxM)
    int    fork_depth[kMaxForks] = {-1, -1, -1, -1}; // best first (fork 0 pinned to d=0 alt1 when fork_len[0] > 1)
    int    fork_rank[kMaxForks]  = {1, 1, 1, 1};     // 1 = 1st runner-up (p2), 2 = 2nd alternative (p3)
    int    fork_len[kMaxForks]   = {0, 0, 0, 0};     // 1..3 for fork 0, 1 for forks 1..3, 0 unused
    double expected_emit = 1.0;
    double expected_ms = 0.0;
    double q[kMaxK]{};             // P(primary d accepted | prefix accepted)
    double s[kMaxK]{};             // P(1st runner-up d accepted | prefix accepted), 0 = not allowed
    double s2[kMaxK]{};            // P(2nd alternative d accepted | prefix accepted), 0 = not allowed
    double q_cont[kMaxContSteps]{}; // P(in-graph cont_c accepted | alt1 and prior conts accepted), 0 if unavailable
};

// In-graph 2-history (BC_TILE=2) continuation features rooted at depth 0, 1st runner-up (alt1).
// Populated from DSpark's paired_rollout output (zero extra layers, zero extra RoCE barriers).
struct OptTreeYContInput {
    int    count = 0;                                   // 0..2 available continuation steps
    float  conf[OptTreePlan::kMaxContSteps]{};          // stock 3L DSpark confidence head on history 1
    double p1[OptTreePlan::kMaxContSteps]{};            // softmax p_top1 on history 1
    const ds41::routing::Routes* routes[OptTreePlan::kMaxContSteps]{}; // optional committed route history (v2)
};

namespace opt_tree_detail {
inline double logit(double p) noexcept {
    const double c = std::clamp(p, 1e-5, 1.0 - 1e-5);
    return std::log(c / (1.0 - c));
}
inline double sigmoid(double z) noexcept { return 1.0 / (1.0 + std::exp(-z)); }
inline bool is_prob(double p) noexcept { return std::isfinite(p) && p >= 0.0 && p <= 1.0 + 1e-6; }

inline int compute_ycont_probs(
    const OptTreeYContInput* ycont,
    const OptTreeWeights& w,
    double out_q_cont[OptTreePlan::kMaxContSteps]
) noexcept {
    out_q_cont[0] = 0.0;
    out_q_cont[1] = 0.0;
    if (!ycont || ycont->count <= 0) return 0;
    const int n = std::min(ycont->count, OptTreePlan::kMaxContSteps);
    int valid_n = 0;
    for (int c = 0; c < n; ++c) {
        if (!is_prob(ycont->conf[c]) || !is_prob(ycont->p1[c])) break;
        out_q_cont[c] = sigmoid(w.primary[0] + w.primary[1] * logit(ycont->conf[c]) +
                                w.primary[2] * logit(ycont->p1[c]));
        ++valid_n;
    }
    return valid_n;
}
} // namespace opt_tree_detail

// conf, p1, p2: k_avail entries. sibling_ok[d] = the runner-up at d is a usable token.
// hurdle_tps: TreeRenewalState::current_hurdle_tps().
// shipped_k: depth the shipped rule picks for this draft (0 = no limit, for tests).
inline OptTreePlan plan_opt_tree(
    int k_avail, const float* conf, const double* p1, const double* p2, const bool* sibling_ok,
    int max_forks, int max_rows, double hurdle_tps, const TreeCostV2Config& cost,
    double kv_ms = 0.0, const double* plant_t_ms = nullptr,
    const OptTreeWeights& w = kOptTreeWeights, int shipped_k = 0,
    const OptTreeYContInput* ycont = nullptr) noexcept {
    using namespace opt_tree_detail;
    constexpr int kDeepFrom = 5; // zero-based: sixth draft position onwards
    OptTreePlan plan{};
    if (k_avail < 1 || !conf || !p1 || !p2 || max_rows < 1 ||
        !std::isfinite(hurdle_tps) || hurdle_tps <= 0.0) {
        return plan;
    }
    const int n = std::min(k_avail, OptTreePlan::kMaxK);
    for (int d = 0; d < n; ++d) {
        if (!is_prob(conf[d]) || !is_prob(p1[d]) || !is_prob(p2[d])) return plan;
        const double lc = logit(conf[d]);
        plan.q[d] = sigmoid(w.primary[0] + w.primary[1] * lc + w.primary[2] * logit(p1[d]) +
                            (d >= kDeepFrom ? w.deep : 0.0));
        if (sibling_ok && sibling_ok[d] && p2[d] > 0.0) {
            const double share = p2[d] / std::max(1e-5, 1.0 - p1[d]);
            plan.s[d] = (1.0 - plan.q[d]) *
                sigmoid(w.sibling[0] + w.sibling[1] * logit(share) + w.sibling[2] * lc);
        }
    }
    const int n_cont = compute_ycont_probs(ycont, w, plan.q_cont);
    plan.probs_valid = true;

    if (shipped_k >= kKeepShippedFromK && shipped_k <= n) {
        double all = 1.0; // P(the whole shipped chain is accepted), by the confidence head
        for (int d = 0; d < shipped_k; ++d) all *= conf[d];
        if (all >= kKeepShippedReach) return plan;
    }

    const double lambda = hurdle_tps * 0.001;
    const double kv = (std::isfinite(kv_ms) && kv_ms > 0.0) ? kv_ms : 0.0;
    const double row_price = lambda * cost.sibling_ms;
    const int row_cap = std::min(max_rows, OptTreePlan::kMaxM);
    const int fork_cap = std::clamp(max_forks, 0, OptTreePlan::kMaxForks);
    const int k_cap = std::min({n, OptTreePlan::kMaxTreeK, row_cap - 1});

    double top_gain[OptTreePlan::kMaxForks]{}; // best siblings so far, descending
    int    top_depth[OptTreePlan::kMaxForks]{};
    int    top_n = 0;
    double top_no0_gain[OptTreePlan::kMaxForks]{}; // best siblings for d >= 1, descending
    int    top_no0_depth[OptTreePlan::kMaxForks]{};
    int    top_no0_n = 0;
    auto insert_top = [&](double gain, int d, double* g_arr, int* d_arr, int& cnt) noexcept {
        if (gain <= row_price || fork_cap <= 0) return;
        int at = cnt;
        while (at > 0 && gain > g_arr[at - 1]) --at;
        if (at < fork_cap) {
            cnt = std::min(cnt + 1, fork_cap);
            for (int i = cnt - 1; i > at; --i) {
                g_arr[i] = g_arr[i - 1];
                d_arr[i] = d_arr[i - 1];
            }
            g_arr[at] = gain;
            d_arr[at] = d;
        }
    };
    double reach = 1.0, emit = 1.0, best = 0.0;
    for (int k = 0; k <= k_cap; ++k) {
        if (k > 0) {
            const int d = k - 1;
            const double gain = reach * plan.s[d];
            insert_top(gain, d, top_gain, top_depth, top_n);
            if (d >= 1) insert_top(gain, d, top_no0_gain, top_no0_depth, top_no0_n);
            reach *= plan.q[d];
            emit += reach;
        }
        const int room = row_cap - 1 - k;
        const int f = std::min(top_n, room);
        double e = emit;
        for (int i = 0; i < f; ++i) e += top_gain[i];
        const double ms = cost.primary_ms(k, plant_t_ms) + kv + f * cost.sibling_ms;
        const double value = e - lambda * ms;
        if (k == 0 || value > best) { // ties keep the smaller tree
            best = value;
            plan.k = k;
            plan.num_forks = f;
            plan.total_fork_rows = f;
            plan.expected_emit = e;
            plan.expected_ms = ms;
            for (int i = 0; i < OptTreePlan::kMaxForks; ++i) {
                plan.fork_depth[i] = i < f ? top_depth[i] : -1;
                plan.fork_rank[i]  = 1;
                plan.fork_len[i]   = i < f ? 1 : 0;
            }
        }
        // In-graph d=0 alt1 continuation (L_fork0 in {2, 3}), strictly within M <= row_cap <= 8.
        if (k >= 1 && n_cont > 0 && fork_cap >= 1 && plan.s[0] > 0.0 && room >= 2) {
            double hit = plan.s[0];
            double f0_gain = hit;
            for (int c = 1; c <= n_cont && (1 + c) <= room; ++c) {
                hit *= plan.q_cont[c - 1];
                f0_gain += hit;
                const int rem_f = std::min({top_no0_n, fork_cap - 1, room - (1 + c)});
                double e_y = emit + f0_gain;
                for (int i = 0; i < rem_f; ++i) e_y += top_no0_gain[i];
                const double ms_y = cost.primary_ms(k, plant_t_ms) + kv +
                                    (1 + rem_f) * cost.sibling_ms + c * cost.cont_ms;
                const double val_y = e_y - lambda * ms_y;
                if (val_y > best) {
                    best = val_y;
                    plan.k = k;
                    plan.num_forks = 1 + rem_f;
                    plan.total_fork_rows = 1 + c + rem_f;
                    plan.expected_emit = e_y;
                    plan.expected_ms = ms_y;
                    plan.fork_depth[0] = 0;
                    plan.fork_rank[0]  = 1;
                    plan.fork_len[0]   = 1 + c;
                    for (int i = 1; i < OptTreePlan::kMaxForks; ++i) {
                        const bool use = (i - 1) < rem_f;
                        plan.fork_depth[i] = use ? top_no0_depth[i - 1] : -1;
                        plan.fork_rank[i]  = 1;
                        plan.fork_len[i]   = use ? 1 : 0;
                    }
                }
            }
        }
    }
    plan.valid = true;
    return plan;
}

// DS41_GREEDY_TREE_V2 options for full E - lambda * T greedy tree search:
//   - evaluates K = 0..7, disjoint 1-row forks from 1st (p2) and optional 2nd (p3)
//     alternatives, and optional in-graph d=0 alt1 continuations (L_fork0 in 1..3)
//     up to min(max_rows, 8) total rows
//   - prices route-union unique experts (~753 us/expert) from committed route history
//   - compares head-to-head against confident linear chains (K >= 5, conf_prod >= 0.4)
//     instead of bailing out, with a structured-output fork margin guard
struct OptTreeV2Options {
    const double* p3 = nullptr;
    const bool*   alt2_ok = nullptr;
    const ds41::routing::Routes* const* chain_routes = nullptr; // k_avail + 1 entries: [0]=root, [1..k]=primaries
    const ds41::routing::Routes* const* alt1_routes  = nullptr; // k_avail entries
    const ds41::routing::Routes* const* alt2_routes  = nullptr; // k_avail entries
    const OptTreeYContInput* ycont = nullptr;                   // optional in-graph d=0 alt1 continuation
    double us_per_expert         = ds41::routing::expert_us;
    double route_shrink          = 0.25;
    double high_conf_fork_margin = 0.05;
};

inline OptTreePlan plan_opt_tree_v2(
    int k_avail, const float* conf, const double* p1, const double* p2, const bool* sibling_ok,
    int max_forks, int max_rows, double hurdle_tps, const TreeCostV2Config& cost,
    double kv_ms = 0.0, const double* plant_t_ms = nullptr,
    const OptTreeWeights& w = kOptTreeWeights, int shipped_k = 0,
    const OptTreeV2Options& opt = {}) noexcept {
    using namespace opt_tree_detail;
    constexpr int kDeepFrom = 5;
    OptTreePlan plan{};
    if (k_avail < 1 || !conf || !p1 || !p2 || max_rows < 1 ||
        !std::isfinite(hurdle_tps) || hurdle_tps <= 0.0) {
        return plan;
    }
    const int n = std::min(k_avail, OptTreePlan::kMaxK);
    for (int d = 0; d < n; ++d) {
        if (!is_prob(conf[d]) || !is_prob(p1[d]) || !is_prob(p2[d])) return plan;
        if (opt.p3 && !is_prob(opt.p3[d])) return plan;
        const double lc = logit(conf[d]);
        plan.q[d] = sigmoid(w.primary[0] + w.primary[1] * lc + w.primary[2] * logit(p1[d]) +
                            (d >= kDeepFrom ? w.deep : 0.0));
        const double rem_p = std::max(1e-5, 1.0 - p1[d]);
        if (sibling_ok && sibling_ok[d] && p2[d] > 0.0) {
            const double share1 = p2[d] / rem_p;
            plan.s[d] = (1.0 - plan.q[d]) *
                sigmoid(w.sibling[0] + w.sibling[1] * logit(share1) + w.sibling[2] * lc);
        }
        if (opt.p3 && opt.alt2_ok && opt.alt2_ok[d] && opt.p3[d] > 0.0) {
            const double share2 = opt.p3[d] / rem_p;
            const double raw_s2 = (1.0 - plan.q[d]) *
                sigmoid(w.sibling[0] + w.sibling[1] * logit(share2) + w.sibling[2] * lc);
            const double room_prob = std::max(0.0, (1.0 - plan.q[d]) - plan.s[d]);
            plan.s2[d] = std::min(raw_s2, room_prob);
        }
    }
    const int n_cont = compute_ycont_probs(opt.ycont, w, plan.q_cont);
    plan.probs_valid = true;

    const double lambda = hurdle_tps * 0.001;
    const double kv = (std::isfinite(kv_ms) && kv_ms > 0.0) ? kv_ms : 0.0;
    const int row_cap = std::min(max_rows, OptTreePlan::kMaxM);
    const int fork_cap = std::clamp(max_forks, 0, OptTreePlan::kMaxForks);
    const int k_cap = std::min({n, OptTreePlan::kMaxTreeK, row_cap - 1});

    const double us_per_exp = (std::isfinite(opt.us_per_expert) && opt.us_per_expert > 0.0)
        ? opt.us_per_expert : ds41::routing::expert_us;
    const double shrink = std::isfinite(opt.route_shrink) ? std::clamp(opt.route_shrink, 0.0, 1.0) : 0.25;
    const double sib_exp_eff = (us_per_exp > 0.0)
        ? (cost.sibling_ms * 1000.0 / us_per_exp)
        : c1::ExpertTreeCost::sibling;
    const double margin = (std::isfinite(opt.high_conf_fork_margin) && opt.high_conf_fork_margin >= 0.0)
        ? opt.high_conf_fork_margin : 0.05;

    auto eval_ms = [&](int k, int f, int c, const ds41::routing::Union& u) noexcept -> double {
        const double base_ms = cost.primary_ms(k, plant_t_ms) + kv + f * cost.sibling_ms + c * cost.cont_ms;
        double delta_ms = 0.0;
        if (shrink > 0.0 && u.known >= 2) {
            // Union::correction() includes a fixed 0.25 shrinkage; scale to opt.route_shrink.
            delta_ms = (us_per_exp * 0.001) * (shrink * 4.0) * u.correction(sib_exp_eff);
        }
        return std::max(1e-3, base_ms + delta_ms);
    };

    const bool has_shipped_k = (shipped_k >= kKeepShippedFromK && shipped_k <= n);
    double conf_prod = 1.0;
    if (has_shipped_k) {
        for (int d = 0; d < shipped_k; ++d) conf_prod *= conf[d];
    }
    const bool is_high_conf_long = has_shipped_k && conf_prod >= kKeepShippedReach;
    const int k_lin = has_shipped_k ? std::min(shipped_k, k_cap) : -1;

    struct Cand {
        int    depth = -1;
        int    rank  = 1;
        double gain  = 0.0;
        const ds41::routing::Routes* route = nullptr;
    };

    OptTreePlan best_any = plan;
    double best_any_val = -1e300;
    bool   have_best_any = false;

    OptTreePlan linear_shipped = plan;
    double linear_shipped_val = -1e300;
    bool   have_linear_shipped = false;

    ds41::routing::Union prefix{};
    if (opt.chain_routes && opt.chain_routes[0]) prefix.add(opt.chain_routes[0]);

    double reach = 1.0;
    double emit  = 1.0;
    Cand   cands[2 * OptTreePlan::kMaxTreeK]{};
    int    ncands = 0;

    for (int k = 0; k <= k_cap; ++k) {
        if (k > 0) {
            const int d = k - 1;
            const double g1 = reach * plan.s[d];
            if (g1 > 0.0) {
                cands[ncands++] = {d, 1, g1, opt.alt1_routes ? opt.alt1_routes[d] : nullptr};
            }
            const double g2 = reach * plan.s2[d];
            if (g2 > 0.0) {
                cands[ncands++] = {d, 2, g2, opt.alt2_routes ? opt.alt2_routes[d] : nullptr};
            }
            if (opt.chain_routes && opt.chain_routes[k]) prefix.add(opt.chain_routes[k]);
            reach *= plan.q[d];
            emit  += reach;
        }

        if (k == k_lin) {
            const double ms_lin = eval_ms(k, 0, 0, prefix);
            linear_shipped.valid = true;
            linear_shipped.k = k;
            linear_shipped.num_forks = 0;
            linear_shipped.total_fork_rows = 0;
            for (int i = 0; i < OptTreePlan::kMaxForks; ++i) {
                linear_shipped.fork_depth[i] = -1;
                linear_shipped.fork_rank[i]  = 1;
                linear_shipped.fork_len[i]   = 0;
            }
            linear_shipped.expected_emit = emit;
            linear_shipped.expected_ms   = ms_lin;
            linear_shipped_val = emit - lambda * ms_lin;
            have_linear_shipped = true;
        }

        const int room = row_cap - 1 - k;
        int chosen[OptTreePlan::kMaxForks]{};

        auto search = [&](auto&& self, int first, int f, int c, double extra_emit, const ds41::routing::Union& u) noexcept -> void {
            const int nf = std::clamp(f, 0, OptTreePlan::kMaxForks);
            const double ms = eval_ms(k, nf, c, u);
            const double total_emit = emit + extra_emit;
            const double val = total_emit - lambda * ms;
            if (!have_best_any || val > best_any_val + 1e-12) {
                have_best_any = true;
                best_any_val  = val;
                best_any.valid = true;
                best_any.k = k;
                best_any.num_forks = nf;
                best_any.total_fork_rows = nf + c;
                best_any.expected_emit = total_emit;
                best_any.expected_ms   = ms;
                // Order selected forks by descending gain (ties: smaller depth, then rank 1 before rank 2).
                // When c > 0, fork 0 is pinned to d=0 alt1 (fork_len[0] = 1 + c) and forks 1..nf-1 are sorted.
                int order[OptTreePlan::kMaxForks]{};
                for (int i = 0; i < nf; ++i) order[i] = chosen[i];
                const int sort_start = (c > 0) ? 1 : 0;
                for (int i = sort_start + 1; i < nf; ++i) {
                    const int key = order[i];
                    int j = i - 1;
                    while (j >= sort_start &&
                           (cands[key].gain > cands[order[j]].gain + 1e-12 ||
                            (std::fabs(cands[key].gain - cands[order[j]].gain) <= 1e-12 &&
                             (cands[key].depth < cands[order[j]].depth ||
                              (cands[key].depth == cands[order[j]].depth && cands[key].rank < cands[order[j]].rank))))) {
                        order[j + 1] = order[j];
                        --j;
                    }
                    order[j + 1] = key;
                }
                for (int i = 0; i < OptTreePlan::kMaxForks; ++i) {
                    best_any.fork_depth[i] = i < nf ? cands[order[i]].depth : -1;
                    best_any.fork_rank[i]  = i < nf ? cands[order[i]].rank  : 1;
                    best_any.fork_len[i]   = i < nf ? ((i == 0 && c > 0) ? (1 + c) : 1) : 0;
                }
            }
            if (nf >= fork_cap || (nf + c) >= room || nf >= OptTreePlan::kMaxForks) return;
            for (int i = first; i < ncands; ++i) {
                chosen[nf] = i;
                if (cands[i].route) {
                    ds41::routing::Union next_u = u;
                    next_u.add(cands[i].route, true);
                    self(self, i + 1, nf + 1, c, extra_emit + cands[i].gain, next_u);
                } else {
                    self(self, i + 1, nf + 1, c, extra_emit + cands[i].gain, u);
                }
            }
        };
        search(search, 0, 0, 0, 0.0, prefix);
        if (k >= 1 && n_cont > 0 && fork_cap >= 1 && room >= 2 &&
            ncands > 0 && cands[0].depth == 0 && cands[0].rank == 1 && cands[0].gain > 0.0) {
            chosen[0] = 0;
            ds41::routing::Union branch = prefix;
            if (cands[0].route) branch.add(cands[0].route, true);
            double hit = cands[0].gain;
            double extra = hit;
            for (int c = 1; c <= n_cont && (1 + c) <= room; ++c) {
                if (opt.ycont && opt.ycont->routes[c - 1]) branch.add(opt.ycont->routes[c - 1], false);
                hit *= plan.q_cont[c - 1];
                extra += hit;
                search(search, 1, 1, c, extra, branch);
            }
        }
    }

    if (!have_best_any) return plan;

    if (is_high_conf_long && have_linear_shipped) {
        if (best_any.num_forks == 0 && best_any.k >= k_lin) {
            return best_any;
        }
        if (best_any_val > linear_shipped_val + margin) {
            return best_any;
        }
        return linear_shipped;
    }
    return best_any;
}

// DS41_GREEDY_LONG_DRAFTS: how many more drafts to verify behind a plan that takes a whole block of the drafter, when the
// text offers no copy to put there or one that starts with another token. A longer draft starts with the same tokens and
// the same confidences as a block of kDsparkBlockSize, so the plan of the first ones does not change. The drafter was not
// trained on longer blocks. Their confidences are used as they are, and each draft must be worth its row at the prices of
// this step.
struct LongDraft {
    int    add  = 0;
    double emit = 0.0; // expected tokens and time of the added rows
    double ms   = 0.0;
};

// `reach`: probability that the first `planned` drafts all hold. `conf`: confidences of all `drafted` ones.
inline LongDraft extend_full_draft(
    int planned, int drafted, int room, const float* conf, double reach, double hurdle_tps,
    const TreeCostV2Config& cost, const double* plant_t_ms = nullptr) noexcept {
    LongDraft best{};
    if (!conf || planned < 0 || !(reach > 0.0) || !std::isfinite(hurdle_tps) || hurdle_tps <= 0.0) return best;
    const double lambda = hurdle_tps * 0.001;
    const int k_max = std::min({drafted, planned + std::max(0, room), OptTreePlan::kMaxK});
    double emit = 0.0, top = 0.0;
    for (int d = planned; d < k_max; ++d) {
        if (!opt_tree_detail::is_prob(conf[d])) break;
        reach *= conf[d];
        emit += reach;
        const double ms = cost.primary_ms(d + 1, plant_t_ms) - cost.primary_ms(planned, plant_t_ms);
        if (emit - lambda * ms > top) {
            top  = emit - lambda * ms;
            best = {d + 1 - planned, emit, ms};
        }
    }
    return best;
}

} // namespace ds41::c1
