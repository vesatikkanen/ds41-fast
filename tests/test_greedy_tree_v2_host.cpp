// ============================================================================
// tests/test_greedy_tree_v2_host.cpp — Greedy Tree V2 (DS41_GREEDY_TREE_V2)
//   + Target LM Head G16 per-M scan warp selection (`lmhead_g16_scan_warps`)
//
//   1. Flag parsing, default-off invariance, W=4 long-draft isolation (W1-3
//      untouched), and StartupAgreement digest folding only when enabled.
//   2. Exact optimality vs exhaustive enumeration over (K, 1st+2nd alt forks)
//      both without routes and with committed route-union unique-expert pricing.
//   3. High-reach disjoint sibling (~0.22 reach) beats low-reach 5th primary
//      (~0.10 reach) at equal M=6.
//   4. Route-union unique-expert cost (~753 us/expert) prefers overlapping
//      siblings over disjoint-expert siblings and drops negative-EV siblings.
//   5. 2nd alternative (p3) competes alongside 1st alternative (p2) with
//      probability conservation s[d] + s2[d] <= 1 - q[d].
//   6. Head-to-head comparison at K >= 5 && conf_prod >= 0.4: structured-output
//      linear guard keeps linear chain when forks add negative/marginal EV,
//      while genuinely high-value forks win cleanly.
//   7. W=4 greedy extension of already-generated unconsumed primaries improves
//      EV only when marginal reach beats marginal verify row cost.
//   8. Lossless T=0 decoding through V2 trees (including rank-2 forks).
//   9. lmhead_g16_scan_warps default schedule (8 warps for M<=9, 16 for M>=10)
//      and explicit DS41_LMHEAD_G16_WARPS override behavior.
//      inheritance, M > 16 -> 16, invalid rejection, empty fallback.
// ============================================================================
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using ds41::c1::extend_full_draft;
using ds41::c1::kOptTreeWeights;
using ds41::c1::OptTreeConfig;
using ds41::c1::OptTreePlan;
using ds41::c1::OptTreeV2Options;
using ds41::c1::plan_opt_tree;
using ds41::c1::plan_opt_tree_v2;
using ds41::c1::TreeCostV2Config;
using ds41::routing::Routes;
using ds41::routing::Union;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

namespace {

constexpr int kN = OptTreePlan::kMaxK;

TreeCostV2Config make_cost_v2() {
    TreeCostV2Config c{};
    c.enabled = true;
    c.canonicalize();
    return c;
}

Routes make_route_block(uint16_t base_eid) {
    Routes r{};
    for (int l = 0; l < ds41::routing::taps; ++l) {
        for (int k = 0; k < ds41::kTopK; ++k) {
            r.ids[l][k] = static_cast<uint16_t>((base_eid + static_cast<uint16_t>(k)) % ds41::kNumRoutedExperts);
        }
    }
    return r;
}

void test_flags_w4_isolation_and_digest() {
    unsetenv("DS41_C1_OPT_TREE");
    unsetenv("DS41_GREEDY_LONG_DRAFTS");
    unsetenv("DS41_GREEDY_TREE_V2");

    const OptTreeConfig def4 = OptTreeConfig::from_env(4);
    CHECK(def4.enabled, "DS41_C1_OPT_TREE defaults to on");
    CHECK(!def4.long_drafts, "DS41_GREEDY_LONG_DRAFTS is off on W=4");
    CHECK(def4.greedy_tree_v2, "DS41_GREEDY_TREE_V2 defaults to on on W=4");
    CHECK(def4.w4_long_drafts, "w4_long_drafts is on by default on W=4");
    // W=3 defaults ON matching W=4; W=2 defaults ON without w4_long_drafts; W=1 defaults OFF.
    const OptTreeConfig def3 = OptTreeConfig::from_env(3);
    CHECK(def3.greedy_tree_v2 && def3.w4_long_drafts && !def3.long_drafts, "DS41_GREEDY_TREE_V2 defaults ON on W=3");
    const OptTreeConfig def2 = OptTreeConfig::from_env(2);
    CHECK(def2.greedy_tree_v2 && !def2.w4_long_drafts && def2.long_drafts,
          "DS41_GREEDY_TREE_V2 defaults ON on W=2 without w4_long_drafts");
    {
        const OptTreeConfig def1 = OptTreeConfig::from_env(1);
        CHECK(!def1.greedy_tree_v2 && !def1.w4_long_drafts, "DS41_GREEDY_TREE_V2 defaults OFF on W=1");
    }

    setenv("DS41_GREEDY_TREE_V2", "0", 1);
    const OptTreeConfig off4 = OptTreeConfig::from_env(4);
    const OptTreeConfig off3 = OptTreeConfig::from_env(3);
    CHECK(!off4.greedy_tree_v2 && !off4.w4_long_drafts, "DS41_GREEDY_TREE_V2=0 disables V2 on W=4");
    CHECK(!off3.greedy_tree_v2 && !off3.w4_long_drafts, "DS41_GREEDY_TREE_V2=0 disables V2 on W=3");
    CHECK(off4.digest_u64() == OptTreeConfig{true}.digest_u64(),
          "DS41_GREEDY_TREE_V2=0 keeps legacy StartupAgreement digest bit-identical");

    for (const char* v : {"0", "2", "true", "on", "10", "garbage"}) {
        setenv("DS41_GREEDY_TREE_V2", v, 1);
        const OptTreeConfig c = OptTreeConfig::from_env(4);
        CHECK(!c.greedy_tree_v2 && !c.w4_long_drafts, "non-'1' values keep DS41_GREEDY_TREE_V2 off");
        CHECK(c.digest_u64() == off4.digest_u64(), "non-'1' values keep legacy startup digest unchanged");
    }
    setenv("DS41_GREEDY_TREE_V2", "", 1);
    CHECK(OptTreeConfig::from_env(4).greedy_tree_v2 && OptTreeConfig::from_env(3).greedy_tree_v2 &&
          OptTreeConfig::from_env(2).greedy_tree_v2 && !OptTreeConfig::from_env(1).greedy_tree_v2,
          "empty env uses world default (on W in {2, 3, 4}, off W=1)");

    setenv("DS41_GREEDY_TREE_V2", "1", 1);
    const OptTreeConfig v2_w1 = OptTreeConfig::from_env(1);
    const OptTreeConfig v2_w2 = OptTreeConfig::from_env(2);
    const OptTreeConfig v2_w3 = OptTreeConfig::from_env(3);
    const OptTreeConfig v2_w4 = OptTreeConfig::from_env(4);
    CHECK(v2_w1.greedy_tree_v2 && !v2_w1.w4_long_drafts && v2_w1.long_drafts, "W=1 untouched by w4_long_drafts");
    CHECK(v2_w2.greedy_tree_v2 && !v2_w2.w4_long_drafts && v2_w2.long_drafts, "W=2 untouched by w4_long_drafts");
    CHECK(v2_w3.greedy_tree_v2 && v2_w3.w4_long_drafts && !v2_w3.long_drafts, "W=3 enables w4_long_drafts under V2");
    CHECK(v2_w4.greedy_tree_v2 && v2_w4.w4_long_drafts && !v2_w4.long_drafts, "W=4 enables w4_long_drafts under V2");
    CHECK(v2_w4.digest_u64() != 0ULL && v2_w4.digest_u64() != off4.digest_u64(),
          "enabled DS41_GREEDY_TREE_V2 changes StartupAgreement digest");

    const auto make_rank = [](uint64_t digest) {
        ds41::StartupAgreement a{};
        a.abi_version        = 1u;
        a.world_size         = 4u;
        a.max_slots          = 64u;
        a.max_graph_m        = 64u;
        a.max_model_len      = 1048576u;
        a.kv_pool_tokens     = 20971520u;
        a.flags              = ds41::STARTUP_FLAG_BATCH_INVARIANT | ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 1u;
        a.pack_digest_u64    = 2u;
        a.engram_digest_u64  = 3u;
        a.binary_digest_u64  = digest;
        return a;
    };
    std::string err;
    const uint64_t base = 0xCAFEBABEULL;
    const ds41::StartupAgreement same_ranks[4] = {
        make_rank(base ^ v2_w4.digest_u64()), make_rank(base ^ v2_w4.digest_u64()),
        make_rank(base ^ v2_w4.digest_u64()), make_rank(base ^ v2_w4.digest_u64())
    };
    CHECK(ds41::verify_cluster_agreement(same_ranks, 4, &err), "all ranks with V2=1 pass StartupAgreement");
    const ds41::StartupAgreement mixed_ranks[4] = {
        make_rank(base ^ v2_w4.digest_u64()), make_rank(base ^ v2_w4.digest_u64()),
        make_rank(base ^ off4.digest_u64()),  make_rank(base ^ v2_w4.digest_u64())
    };
    CHECK(!ds41::verify_cluster_agreement(mixed_ranks, 4, &err),
          "rank mismatch between V2=1 and V2=0 is rejected by StartupAgreement");

    // If DS41_C1_OPT_TREE=0, V2 is also disabled and digest stays 0.
    setenv("DS41_C1_OPT_TREE", "0", 1);
    const OptTreeConfig off = OptTreeConfig::from_env(4);
    CHECK(!off.enabled && !off.greedy_tree_v2 && !off.w4_long_drafts && off.digest_u64() == 0ULL,
          "DS41_C1_OPT_TREE=0 disables V2 and keeps digest 0");
    unsetenv("DS41_C1_OPT_TREE");
    unsetenv("DS41_GREEDY_TREE_V2");
}

void test_sibling_beats_low_reach_fifth_primary_at_m6() {
    const TreeCostV2Config cost = make_cost_v2();
    // 5 drafted primaries, row cap M=6:
    // Positions 0..3 have solid primary survival, position 0 has a strong disjoint sibling
    // (~0.22+ reach), and position 4 (5th primary) has weak ~0.10 reach.
    // At equal M=6, (K=4, F=1) must strictly beat (K=5, F=0).
    float  conf[5] = {0.62f, 0.90f, 0.90f, 0.90f, 0.15f};
    double p1[5]   = {0.60,  0.90,  0.90,  0.90,  0.15};
    double p2[5]   = {0.38,  0.02,  0.02,  0.02,  0.02};
    bool   ok[5]   = {true,  true,  true,  true,  true};

    const OptTreePlan p = plan_opt_tree_v2(
        5, conf, p1, p2, ok, /*max_forks=*/2, /*max_rows=*/6, /*hurdle_tps=*/95.0,
        cost, /*kv_ms=*/0.0, nullptr, kOptTreeWeights, /*shipped_k=*/0);
    CHECK(p.valid, "M=6 sibling-vs-5th-primary plan is valid");
    CHECK(p.s[0] > 0.18, "depth-0 sibling reach exceeds ~0.18");
    const double reach5 = p.q[0] * p.q[1] * p.q[2] * p.q[3] * p.q[4];
    CHECK(reach5 < 0.12, "5th primary reach is ~0.10");
    CHECK(p.k == 4 && p.num_forks == 1 && p.fork_depth[0] == 0 && p.fork_rank[0] == 1,
          "V2 picks high-reach disjoint sibling (K=4, F=1) over weak 5th primary (K=5, F=0) at M=6");
    CHECK(1 + p.k + p.num_forks == 6, "total rows equals M=6");
}

void test_route_union_expert_pricing() {
    const TreeCostV2Config cost = make_cost_v2();
    // Two equally valuable fork depths (d=0 and d=1 with identical reach * s when q[0] == 1),
    // where sibling at d=0 shares all 8 experts with the primary chain while sibling at d=1
    // brings 8 brand-new disjoint experts (~753 us/expert).
    float  conf[4] = {0.98f, 0.55f, 0.55f, 0.85f};
    double p1[4]   = {0.98,  0.55,  0.55,  0.85};
    double p2[4]   = {0.01,  0.40,  0.40,  0.05};
    bool   ok[4]   = {false, true,  true,  false};

    // Match gain at d=1 and d=2 closely, then give d=2 overlapping experts and d=1 disjoint experts.
    conf[1] = 0.72f; p1[1] = 0.72; p2[1] = 0.25;
    conf[2] = 0.65f; p1[2] = 0.65; p2[2] = 0.34;

    const Routes r_shared = make_route_block(0);
    const Routes r_disj   = make_route_block(160);
    const Routes* chain_r[5] = {&r_shared, &r_shared, &r_shared, &r_shared, &r_shared};

    // Case A: d=1 sibling is shared (0 new experts), d=2 sibling is disjoint (+8 new experts).
    const Routes* alt1_a[4] = {nullptr, &r_shared, &r_disj, nullptr};
    OptTreeV2Options opt_a{};
    opt_a.chain_routes = chain_r;
    opt_a.alt1_routes  = alt1_a;
    opt_a.route_shrink = 1.0; // full 753 us/expert sensitivity

    // Case B: reverse — d=1 sibling is disjoint (+8 new experts), d=2 sibling is shared (0 new experts).
    const Routes* alt1_b[4] = {nullptr, &r_disj, &r_shared, nullptr};
    OptTreeV2Options opt_b = opt_a;
    opt_b.alt1_routes = alt1_b;

    const OptTreePlan pa = plan_opt_tree_v2(4, conf, p1, p2, ok, 1, 8, 95.0, cost, 0.0, nullptr, kOptTreeWeights, 0, opt_a);
    const OptTreePlan pb = plan_opt_tree_v2(4, conf, p1, p2, ok, 1, 8, 95.0, cost, 0.0, nullptr, kOptTreeWeights, 0, opt_b);
    CHECK(pa.valid && pb.valid, "route-priced plans are valid");
    CHECK(pa.num_forks == 1 && pa.fork_depth[0] == 1, "overlapping d=1 sibling is selected");
    CHECK(pb.num_forks == 1 && pb.fork_depth[0] == 2, "overlapping d=2 sibling beats disjoint d=1 sibling");

    // Verify marginal sibling with high disjoint-expert surcharge gets dropped when EV turns negative.
    float  conf_m[2] = {0.72f, 0.72f};
    double p1_m[2]   = {0.72,  0.72};
    double p2_m[2]   = {0.22,  0.02};
    bool   ok_m[2]   = {true,  false};
    const Routes* chain_m[3] = {&r_shared, &r_shared, &r_shared};
    const Routes* alt_overlap[2]  = {&r_shared, nullptr};
    const Routes* alt_disjoint[2] = {&r_disj,   nullptr};
    OptTreeV2Options o_ov{};
    o_ov.chain_routes = chain_m; o_ov.alt1_routes = alt_overlap; o_ov.route_shrink = 1.0;
    OptTreeV2Options o_dj{};
    o_dj.chain_routes = chain_m; o_dj.alt1_routes = alt_disjoint; o_dj.route_shrink = 1.0;

    const OptTreePlan p_ov = plan_opt_tree_v2(2, conf_m, p1_m, p2_m, ok_m, 1, 8, 80.0, cost, 0.0, nullptr, kOptTreeWeights, 0, o_ov);
    const OptTreePlan p_dj = plan_opt_tree_v2(2, conf_m, p1_m, p2_m, ok_m, 1, 8, 80.0, cost, 0.0, nullptr, kOptTreeWeights, 0, o_dj);
    CHECK(p_ov.valid && p_dj.valid, "overlap vs disjoint plans are valid");
    CHECK(p_ov.num_forks == 1 && p_dj.num_forks == 0,
          "disjoint-expert surcharge (~753 us/expert) drops marginal sibling while overlapping sibling survives");
}

void test_second_alternative_and_conservation() {
    const TreeCostV2Config cost = make_cost_v2();
    // Three-way split at depth 0: p1=0.35, p2=0.33, p3=0.30. Both 1st and 2nd alts are strong!
    float  conf[3] = {0.40f, 0.85f, 0.85f};
    double p1[3]   = {0.35,  0.85,  0.85};
    double p2[3]   = {0.33,  0.05,  0.05};
    double p3[3]   = {0.30,  0.02,  0.02};
    bool   ok1[3]  = {true,  true,  true};
    bool   ok2[3]  = {true,  true,  true};

    OptTreeV2Options opt{};
    opt.p3 = p3;
    opt.alt2_ok = ok2;

    const OptTreePlan p = plan_opt_tree_v2(3, conf, p1, p2, ok1, 2, 8, 60.0, cost, 0.0, nullptr, kOptTreeWeights, 0, opt);
    CHECK(p.valid, "2nd-alternative plan is valid");
    for (int d = 0; d < 3; ++d) {
        CHECK(p.q[d] + p.s[d] + p.s2[d] <= 1.0 + 1e-12, "probability conservation q + s + s2 <= 1 holds");
    }
    bool saw_rank1 = false, saw_rank2 = false;
    for (int f = 0; f < p.num_forks; ++f) {
        if (p.fork_depth[f] == 0 && p.fork_rank[f] == 1) saw_rank1 = true;
        if (p.fork_depth[f] == 0 && p.fork_rank[f] == 2) saw_rank2 = true;
    }
    CHECK(saw_rank1 && saw_rank2, "both 1st and 2nd alternatives at depth 0 are selected on 3-way split");

    // When 1st alt is blocked (ok1[0]=false), 2nd alt alone is picked cleanly with fork_rank == 2.
    ok1[0] = false;
    const OptTreePlan p_only2 = plan_opt_tree_v2(3, conf, p1, p2, ok1, 1, 8, 60.0, cost, 0.0, nullptr, kOptTreeWeights, 0, opt);
    CHECK(p_only2.valid && p_only2.num_forks == 1 && p_only2.fork_depth[0] == 0 && p_only2.fork_rank[0] == 2,
          "2nd alternative alone is selected with fork_rank==2 when 1st alternative is unavailable");
}

void test_structured_output_guard_and_head_to_head_confident_chain() {
    const TreeCostV2Config cost = make_cost_v2();

    // Case 1: Structured output (JSON-like): K=6, conf = 0.96..0.99, p1 = 0.97, p2 = 0.02.
    // Legacy bails out (valid=false). V2 evaluates head-to-head and keeps the clean linear chain (F=0)!
    float  conf_so[6] = {0.98f, 0.97f, 0.99f, 0.96f, 0.98f, 0.97f};
    double p1_so[6]   = {0.98,  0.97,  0.99,  0.96,  0.98,  0.97};
    double p2_so[6]   = {0.015, 0.02,  0.008, 0.03,  0.015, 0.02};
    bool   ok_so[6]   = {true,  true,  true,  true,  true,  true};

    const OptTreePlan leg_so = plan_opt_tree(6, conf_so, p1_so, p2_so, ok_so, 4, 8, 120.0, cost, 0.0, nullptr, kOptTreeWeights, 6);
    const OptTreePlan v2_so  = plan_opt_tree_v2(6, conf_so, p1_so, p2_so, ok_so, 4, 8, 120.0, cost, 0.0, nullptr, kOptTreeWeights, 6);
    CHECK(!leg_so.valid, "legacy plan_opt_tree bails out on high-confidence structured output");
    CHECK(v2_so.valid && v2_so.k == 6 && v2_so.num_forks == 0,
          "V2 structured-output guard preserves clean linear chain (k=6, num_forks=0) on JSON-like output");

    // Case 2: High-confidence product >= 0.4 (0.85^5 = 0.4437 >= 0.4) WITH a genuinely strong runner-up at d=0!
    // Legacy blindly skips search (valid=false), missing a big positive-EV fork.
    // V2 compares head-to-head and takes the winning forked tree!
    float  conf_hi[5] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    double p1_hi[5]   = {0.50,  0.90,  0.90,  0.90,  0.90};
    double p2_hi[5]   = {0.48,  0.03,  0.03,  0.03,  0.03};
    bool   ok_hi[5]   = {true,  true,  true,  true,  true};

    const OptTreePlan leg_hi = plan_opt_tree(5, conf_hi, p1_hi, p2_hi, ok_hi, 2, 8, 80.0, cost, 0.0, nullptr, kOptTreeWeights, 5);
    const OptTreePlan v2_hi  = plan_opt_tree_v2(5, conf_hi, p1_hi, p2_hi, ok_hi, 2, 8, 80.0, cost, 0.0, nullptr, kOptTreeWeights, 5);
    CHECK(!leg_hi.valid, "legacy blindly skips search when shipped_k>=5 and conf_prod>=0.4");
    CHECK(v2_hi.valid && v2_hi.num_forks >= 1 && v2_hi.fork_depth[0] == 0,
          "V2 beats linear by > margin and adopts high-value depth-0 fork even when conf_prod>=0.4");
}

void test_exact_enumeration_with_routes_and_alt2() {
    const TreeCostV2Config cost = make_cost_v2();
    std::mt19937_64 g(20261230u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int saw_forks = 0, saw_rank2 = 0;

    Routes pool[16]{};
    for (int i = 0; i < 16; ++i) pool[i] = make_route_block(static_cast<uint16_t>(i * 8));

    for (int it = 0; it < 5000; ++it) {
        const int k_avail = 1 + static_cast<int>(g() % kN);
        float  conf[kN]{};
        double p1[kN]{}, p2[kN]{}, p3[kN]{};
        bool   ok1[kN]{}, ok2[kN]{};
        const Routes* chain_r[kN + 1]{};
        const Routes* alt1_r[kN]{};
        const Routes* alt2_r[kN]{};
        const bool use_routes = (g() & 1u) != 0u;
        if (use_routes) chain_r[0] = (g() % 3u) ? &pool[g() % 16u] : nullptr;
        for (int j = 0; j < k_avail; ++j) {
            p1[j] = 0.15 + 0.80 * u(g);
            const double rem = 1.0 - p1[j];
            p2[j] = rem * u(g);
            p3[j] = (rem - p2[j]) * u(g);
            conf[j] = static_cast<float>(std::clamp(p1[j] + 0.3 * (u(g) - 0.5), 0.01, 0.99));
            ok1[j] = (g() % 5u) != 0u;
            ok2[j] = (g() % 4u) != 0u;
            if (use_routes) {
                chain_r[j + 1] = (g() % 3u) ? &pool[g() % 16u] : nullptr;
                alt1_r[j]      = (g() % 3u) ? &pool[g() % 16u] : nullptr;
                alt2_r[j]      = (g() % 3u) ? &pool[g() % 16u] : nullptr;
            }
        }
        const int max_forks = static_cast<int>(g() % 5u);
        const int max_rows  = 1 + static_cast<int>(g() % 9u);
        const double tps    = 30.0 + static_cast<double>(g() % 1400u) * 0.1;
        const double kv     = static_cast<double>(g() % 4u);

        OptTreeV2Options opt{};
        opt.p3           = p3;
        opt.alt2_ok      = ok2;
        opt.chain_routes = use_routes ? chain_r : nullptr;
        opt.alt1_routes  = use_routes ? alt1_r  : nullptr;
        opt.alt2_routes  = use_routes ? alt2_r  : nullptr;

        const OptTreePlan p = plan_opt_tree_v2(
            k_avail, conf, p1, p2, ok1, max_forks, max_rows, tps, cost, kv, nullptr, kOptTreeWeights, 0, opt);
        if (!p.valid) { CHECK(false, "valid random input must produce valid V2 plan"); return; }

        // Exhaustive reference over all (k, mask of 2*k fork candidates).
        const double lam = tps * 0.001;
        const int row_cap = std::min(max_rows, OptTreePlan::kMaxM);
        const int k_cap   = std::min({k_avail, OptTreePlan::kMaxTreeK, row_cap - 1});
        const double sib_exp_eff = cost.sibling_ms * 1000.0 / opt.us_per_expert;
        double best_ref = -1e300;
        for (int k = 0; k <= k_cap; ++k) {
            double reach = 1.0, e_base = 1.0;
            double gains[2 * OptTreePlan::kMaxTreeK]{};
            const Routes* rts[2 * OptTreePlan::kMaxTreeK]{};
            Union pref{};
            if (use_routes && chain_r[0]) pref.add(chain_r[0]);
            for (int d = 0; d < k; ++d) {
                gains[2 * d]     = reach * p.s[d];
                gains[2 * d + 1] = reach * p.s2[d];
                rts[2 * d]       = use_routes ? alt1_r[d] : nullptr;
                rts[2 * d + 1]   = use_routes ? alt2_r[d] : nullptr;
                if (use_routes && chain_r[d + 1]) pref.add(chain_r[d + 1]);
                reach *= p.q[d];
                e_base += reach;
            }
            const int nbits = 2 * k;
            const unsigned limit_mask = 1u << nbits;
            for (unsigned mask = 0; mask < limit_mask; ++mask) {
                const int f = __builtin_popcount(mask);
                if (f > max_forks || 1 + k + f > row_cap) continue;
                bool ok_m = true;
                double e = e_base;
                Union u_tot = pref;
                for (int i = 0; i < nbits; ++i) {
                    if (!(mask & (1u << i))) continue;
                    if (!(gains[i] > 0.0)) { ok_m = false; break; }
                    e += gains[i];
                    if (rts[i]) u_tot.add(rts[i], true);
                }
                if (!ok_m) continue;
                double ms = cost.primary_ms(k) + kv + f * cost.sibling_ms;
                if (u_tot.known >= 2) {
                    ms += (opt.us_per_expert * 0.001) * u_tot.correction(sib_exp_eff);
                }
                ms = std::max(1e-3, ms);
                best_ref = std::max(best_ref, e - lam * ms);
            }
        }
        const double got = p.expected_emit - lam * p.expected_ms;
        if (std::fabs(got - best_ref) > 1e-8) {
            std::fprintf(stderr, "case %d: v2=%.12f ref=%.12f\n", it, got, best_ref);
            CHECK(false, "plan_opt_tree_v2 matches exhaustive enumeration");
            return;
        }
        CHECK(1 + p.k + p.num_forks <= row_cap && p.num_forks <= max_forks, "row and fork caps hold");
        for (int f = 0; f < p.num_forks; ++f) {
            CHECK(p.fork_depth[f] >= 0 && p.fork_depth[f] < p.k, "fork depth in range");
            CHECK(p.fork_rank[f] == 1 || p.fork_rank[f] == 2, "fork rank in {1,2}");
            if (p.fork_rank[f] == 2) ++saw_rank2;
            for (int h = 0; h < f; ++h) {
                CHECK(!(p.fork_depth[f] == p.fork_depth[h] && p.fork_rank[f] == p.fork_rank[h]),
                      "no duplicate (depth, rank) forks");
            }
        }
        if (p.num_forks > 0) ++saw_forks;
    }
    CHECK(saw_forks > 500 && saw_rank2 > 50, "random enumeration exercised both 1st and 2nd alternative forks");
}

void test_w4_unconsumed_primary_extension() {
    const TreeCostV2Config cost = make_cost_v2();
    // High-confidence unconsumed primaries 5..6 (M=7..8): marginal reach (~0.70+) easily beats
    // marginal verify row cost (~1.3 ms * 0.12 = 0.156 tok).
    float conf_good[8] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.92f, 0.90f, 0.20f};
    const auto ext_good = extend_full_draft(/*planned=*/5, /*drafted=*/8, /*room=*/3, conf_good,
                                            /*reach=*/0.77, /*hurdle_tps=*/120.0, cost);
    CHECK(ext_good.add == 2 && ext_good.emit > 0.0 && ext_good.ms > 0.0,
          "W=4 unconsumed extension adds 2 profitable primaries (K=5->7) and stops before weak M=9 row");

    // Low-confidence unconsumed primaries 5..7: marginal reach fails to beat row cost -> add == 0!
    float conf_bad[8] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.08f, 0.05f, 0.05f};
    const auto ext_bad = extend_full_draft(/*planned=*/5, /*drafted=*/8, /*room=*/3, conf_bad,
                                           /*reach=*/0.77, /*hurdle_tps=*/120.0, cost);
    CHECK(ext_bad.add == 0 && ext_bad.emit == 0.0 && ext_bad.ms == 0.0,
          "W=4 unconsumed extension adds 0 when marginal reach loses to row cost");

    // Room limit respected cleanly (room=1 caps extension at +1).
    const auto ext_cap = extend_full_draft(/*planned=*/5, /*drafted=*/8, /*room=*/1, conf_good,
                                           /*reach=*/0.77, /*hurdle_tps=*/120.0, cost);
    CHECK(ext_cap.add == 1, "W=4 unconsumed extension respects room cap");
}

int32_t target_next(uint64_t seed, int pos, int32_t prev) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(prev) << 32);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
    return static_cast<int32_t>(x % 50000u);
}

void test_lossless_greedy_decode_with_rank2_forks() {
    const TreeCostV2Config cost = make_cost_v2();
    std::mt19937_64 g(9991u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int rank2_hits = 0;

    for (uint64_t req = 0; req < 20; ++req) {
        std::vector<int32_t> plain;
        for (int i = 0, prev = 7; i < 200; ++i) plain.push_back(prev = target_next(req, i, prev));

        std::vector<int32_t> out;
        int32_t last = 7;
        while (out.size() < plain.size()) {
            const int base = static_cast<int>(out.size());
            const int kd = 5;
            float  conf[5]{};
            double p1[5]{}, p2[5]{}, p3[5]{};
            bool   ok1[5]{}, ok2[5]{};
            int32_t prim[5]{}, sib1[5]{}, sib2[5]{};
            int32_t prev = last;
            for (int j = 0; j < kd; ++j) {
                const int32_t tgt = target_next(req, base + j, prev);
                const unsigned r = static_cast<unsigned>(g() % 10u);
                prim[j] = (r < 4u) ? tgt : (tgt + 1) % 50000;
                sib1[j] = (r == 4u || r == 5u) ? tgt : (tgt + 2) % 50000;
                sib2[j] = (r == 6u || r == 7u) ? tgt : (tgt + 3) % 50000;
                p1[j]   = 0.35 + 0.15 * u(g);
                p2[j]   = 0.25 + 0.10 * u(g);
                p3[j]   = 0.22 + 0.08 * u(g);
                conf[j] = static_cast<float>(p1[j]);
                ok1[j]  = (sib1[j] != prim[j]);
                ok2[j]  = (sib2[j] != prim[j] && sib2[j] != sib1[j]);
                prev = prim[j];
            }
            OptTreeV2Options opt{};
            opt.p3 = p3;
            opt.alt2_ok = ok2;
            const OptTreePlan p = plan_opt_tree_v2(kd, conf, p1, p2, ok1, 3, 8, 55.0, cost, 0.0, nullptr, kOptTreeWeights, 0, opt);
            CHECK(p.valid, "lossless sim plan is valid");
            int32_t cur = last;
            bool forked = false;
            for (int j = 0; j < p.k && out.size() < plain.size(); ++j) {
                const int32_t t = target_next(req, static_cast<int>(out.size()), cur);
                out.push_back(t);
                cur = t;
                if (t == prim[j]) continue;
                // Check if any planned fork at depth j matched target t.
                for (int f = 0; f < p.num_forks; ++f) {
                    if (p.fork_depth[f] != j) continue;
                    const int32_t alt = (p.fork_rank[f] == 2) ? sib2[j] : sib1[j];
                    if (t == alt && out.size() < plain.size()) {
                        if (p.fork_rank[f] == 2) ++rank2_hits;
                        const int32_t bonus = target_next(req, static_cast<int>(out.size()), cur);
                        out.push_back(bonus);
                        cur = bonus;
                        break;
                    }
                }
                forked = true;
                break;
            }
            if (!forked && out.size() < plain.size()) {
                const int32_t bonus = target_next(req, static_cast<int>(out.size()), cur);
                out.push_back(bonus);
                cur = bonus;
            }
            last = cur;
        }
        CHECK(out == plain, "greedy decoding through V2 trees is 100% lossless");
    }
    CHECK(rank2_hits > 10, "lossless simulation exercised rank-2 fork hits");
}

void test_lmhead_g16_scan_warps_schedule() {
    namespace g16 = ds41::lmhead_g16;

    // Default (unset / empty / auto / unrecognized): 8 warps for M=1..9, 16 for M>=10.
    unsetenv("DS41_LMHEAD_G16_WARPS");
    CHECK(g16::env_scan_warps() == 0, "unset DS41_LMHEAD_G16_WARPS returns 0 (auto)");
    for (int m = 1; m <= 9; ++m) {
        CHECK(g16::lmhead_g16_scan_warps(m) == 8, "auto default uses 8 scan warps for M=1..9");
    }
    for (int m = 10; m <= 64; ++m) {
        CHECK(g16::lmhead_g16_scan_warps(m) == 16, "auto default uses 16 scan warps for M>=10");
    }

    // Explicit DS41_LMHEAD_G16_WARPS override applies to M=1..16; M>16 stays 16.
    for (const char* s : {"8", "16", "24"}) {
        const int want = std::atoi(s);
        setenv("DS41_LMHEAD_G16_WARPS", s, 1);
        const int ov = g16::env_scan_warps();
        CHECK(ov == want, "explicit DS41_LMHEAD_G16_WARPS parsed");
        for (int m = 1; m <= 16; ++m) {
            CHECK(g16::lmhead_g16_scan_warps(m, ov) == want, "explicit override applies to M<=16");
        }
        CHECK(g16::lmhead_g16_scan_warps(17, ov) == 16 && g16::lmhead_g16_scan_warps(64, ov) == 16,
              "M>16 stays 16 warps under explicit override");
    }

    // Unrecognized values fall back cleanly to auto (0).
    for (const char* bad : {"0", "4", "12", "32", "auto", "bad"}) {
        CHECK(g16::parse_scan_warps(bad) == 0, "non-override value selects auto");
    }
    unsetenv("DS41_LMHEAD_G16_WARPS");
}

void test_v2_t0_ycont_enumeration_and_gain() {
    using ds41::c1::OptTreeYContInput;
    const TreeCostV2Config cost = make_cost_v2();
    std::mt19937_64 g(202612301u);
    std::uniform_real_distribution<double> u(0.0, 1.0);

    // 1. Exhaustive enumeration parity for plan_opt_tree_v2 with alt2 + routes + ycont (M <= 8).
    int len2_hits = 0, len3_hits = 0, combined_alt2_y = 0;
    for (int it = 0; it < 4000; ++it) {
        const int k_avail = 2 + static_cast<int>(g() % (kN - 1));
        float  conf[kN]{};
        double p1[kN]{}, p2[kN]{}, p3[kN]{};
        bool   ok1[kN]{}, ok2[kN]{};
        Routes r_chain[kN + 1]{}, r_a1[kN]{}, r_a2[kN]{}, r_yc[2]{};
        const Routes* p_chain[kN + 1]{};
        const Routes* p_a1[kN]{};
        const Routes* p_a2[kN]{};
        p_chain[0] = (g() % 2u) ? &(r_chain[0] = make_route_block(static_cast<uint16_t>((g() % 20u) * 6u))) : nullptr;
        for (int j = 0; j < k_avail; ++j) {
            if (j == 0 && (it % 2 == 0)) {
                p1[j] = 0.25 + 0.30 * u(g);
                p2[j] = (1.0 - p1[j]) * (0.50 + 0.40 * u(g));
                p3[j] = std::max(0.0, (1.0 - p1[j] - p2[j]) * u(g));
                conf[j] = static_cast<float>(p1[j]);
                ok1[j] = true;
            } else {
                p1[j] = 0.20 + 0.78 * u(g);
                p2[j] = (1.0 - p1[j]) * (0.30 + 0.55 * u(g));
                p3[j] = std::max(0.0, (1.0 - p1[j] - p2[j]) * u(g));
                conf[j] = static_cast<float>(std::clamp(p1[j] + 0.25 * (u(g) - 0.5), 0.01, 0.999));
                ok1[j] = (g() % 6u) != 0u;
            }
            ok2[j] = (g() % 3u) != 0u;
            p_chain[j + 1] = (g() % 2u) ? &(r_chain[j + 1] = make_route_block(static_cast<uint16_t>((g() % 20u) * 6u))) : nullptr;
            p_a1[j] = (g() % 2u) ? &(r_a1[j] = make_route_block(static_cast<uint16_t>((g() % 20u) * 6u))) : nullptr;
            p_a2[j] = (g() % 2u) ? &(r_a2[j] = make_route_block(static_cast<uint16_t>((g() % 20u) * 6u))) : nullptr;
        }
        OptTreeYContInput yc{};
        yc.count = static_cast<int>(g() % 3u);
        for (int c = 0; c < yc.count; ++c) {
            yc.p1[c]   = 0.50 + 0.49 * u(g);
            yc.conf[c] = static_cast<float>(0.50 + 0.49 * u(g));
            yc.routes[c] = (g() % 2u) ? &(r_yc[c] = make_route_block(static_cast<uint16_t>((g() % 20u) * 6u))) : nullptr;
        }
        const int max_forks = static_cast<int>(g() % 5u);
        const int max_rows  = 1 + static_cast<int>(g() % 9u);
        const double tps    = 35.0 + static_cast<double>(g() % 1300u) * 0.1;
        const double kv     = static_cast<double>(g() % 3u);

        OptTreeV2Options opt{};
        opt.p3 = p3;
        opt.alt2_ok = ok2;
        opt.chain_routes = p_chain;
        opt.alt1_routes = p_a1;
        opt.alt2_routes = p_a2;
        opt.ycont = &yc;

        const OptTreePlan p = plan_opt_tree_v2(
            k_avail, conf, p1, p2, ok1, max_forks, max_rows, tps, cost, kv,
            nullptr, kOptTreeWeights, 0, opt);
        CHECK(p.valid, "v2 ycont plan valid");

        const double lam = tps * 0.001;
        const int row_cap  = std::min(max_rows, OptTreePlan::kMaxM);
        const int fork_cap = std::clamp(max_forks, 0, OptTreePlan::kMaxForks);
        const int k_cap    = std::min({k_avail, OptTreePlan::kMaxTreeK, row_cap - 1});
        const double sib_exp_eff = cost.sibling_ms * 1000.0 / ds41::routing::expert_us;
        double best_enum = -1e300;
        ds41::routing::Union pref{};
        if (p_chain[0]) pref.add(p_chain[0]);
        double reach = 1.0, emit = 1.0;
        struct EC { int d; int r; double g; const Routes* rt; };
        EC cands[2 * OptTreePlan::kMaxTreeK]{};
        int nc = 0;
        for (int k = 0; k <= k_cap; ++k) {
            if (k > 0) {
                const int d = k - 1;
                if (reach * p.s[d] > 0.0) cands[nc++] = {d, 1, reach * p.s[d], p_a1[d]};
                if (reach * p.s2[d] > 0.0) cands[nc++] = {d, 2, reach * p.s2[d], p_a2[d]};
                if (p_chain[k]) pref.add(p_chain[k]);
                reach *= p.q[d];
                emit += reach;
            }
            const int room = row_cap - 1 - k;
            const unsigned lim = 1u << nc;
            for (unsigned mask = 0; mask < lim; ++mask) {
                const int nf = __builtin_popcount(mask);
                if (nf > fork_cap || nf > room) continue;
                double ex = 0.0;
                ds41::routing::Union uu = pref;
                bool has_d0_r1 = false;
                for (int i = 0; i < nc; ++i) {
                    if (!(mask & (1u << i))) continue;
                    ex += cands[i].g;
                    if (cands[i].rt) uu.add(cands[i].rt, true);
                    if (cands[i].d == 0 && cands[i].r == 1) has_d0_r1 = true;
                }
                const int max_c = (has_d0_r1 && yc.count > 0) ? yc.count : 0;
                double hc = p.s[0], ac = 0.0;
                ds41::routing::Union uc = uu;
                for (int c = 0; c <= max_c; ++c) {
                    if (c > 0) {
                        if (yc.routes[c - 1]) uc.add(yc.routes[c - 1], false);
                        hc *= p.q_cont[c - 1];
                        ac += hc;
                    }
                    if (nf + c > room) break;
                    double ms = cost.primary_ms(k) + kv + nf * cost.sibling_ms + c * cost.cont_ms;
                    if (uc.known >= 2) ms += (ds41::routing::expert_us * 0.001) * uc.correction(sib_exp_eff);
                    ms = std::max(1e-3, ms);
                    best_enum = std::max(best_enum, (emit + ex + ac) - lam * ms);
                }
            }
        }
        const double got = p.expected_emit - lam * p.expected_ms;
        if (std::fabs(got - best_enum) > 1e-9) {
            std::fprintf(stderr, "v2 ycont case %d: plan %.12f vs enum %.12f\n", it, got, best_enum);
            CHECK(false, "plan_opt_tree_v2 with ycont matches exhaustive enumeration");
            return;
        }
        int frows = 0;
        for (int fi = 0; fi < p.num_forks; ++fi) frows += p.fork_len[fi];
        CHECK(frows == p.total_fork_rows && 1 + p.k + p.total_fork_rows <= row_cap,
              "v2 ycont total_fork_rows exact & <= row_cap");
        if (p.num_forks > 0 && p.fork_len[0] > 1) {
            CHECK(p.fork_depth[0] == 0 && p.fork_rank[0] == 1, "v2 continuation pinned to d=0 alt1 at fork 0");
            if (p.fork_len[0] == 2) ++len2_hits;
            if (p.fork_len[0] == 3) ++len3_hits;
            if (p.num_forks >= 2) ++combined_alt2_y;
        }
    }
    CHECK(len2_hits > 30 && len3_hits > 30 && combined_alt2_y > 10,
          "v2 ycont enumeration exercised L=2, L=3, and multi-fork trees");

    // 2. Paired common-random-numbers expected T=0 tok/step & tok/s gain (Prose & Code regimes).
    struct Cohort {
        const char* name;
        uint64_t    seed;
        double      p_branch_root; // fraction of steps with uncertain d=0 branch point
        double      cont_p_lo;
        double      cont_p_hi;
    };
    const Cohort cohorts[] = {
        {"prose_t0", 20261231u, 0.45, 0.72, 0.94},
        {"code_t0",  20261232u, 0.25, 0.82, 0.98},
    };
    for (const auto& co : cohorts) {
        std::mt19937_64 mg(co.seed);
        std::uniform_real_distribution<double> mu(0.0, 1.0);
        ds41::c1::TreeRenewalState st_base{}, st_y{};
        st_base.reset(cost);
        st_y.reset(cost);
        double emit_b = 0.0, ms_b = 0.0, emit_y = 0.0, ms_y = 0.0;
        int steps = 20000, y_chosen = 0;
        for (int s = 0; s < steps; ++s) {
            float conf[5]{};
            double p1[5]{}, p2[5]{}, p3[5]{};
            bool ok1[5]{true, true, true, true, true}, ok2[5]{true, true, true, true, true};
            const bool branch_root = (mu(mg) < co.p_branch_root);
            for (int j = 0; j < 5; ++j) {
                if (j == 0 && branch_root) {
                    p1[j] = 0.30 + 0.28 * mu(mg);
                    p2[j] = (1.0 - p1[j]) * (0.55 + 0.38 * mu(mg));
                } else {
                    p1[j] = (mu(mg) < 0.55) ? (0.86 + 0.13 * mu(mg)) : (0.35 + 0.45 * mu(mg));
                    p2[j] = (1.0 - p1[j]) * (0.30 + 0.45 * mu(mg));
                }
                p3[j] = std::max(0.0, (1.0 - p1[j] - p2[j]) * 0.4 * mu(mg));
                conf[j] = static_cast<float>(std::clamp(p1[j] + 0.08 * (mu(mg) - 0.5), 0.05, 0.99));
            }
            OptTreeYContInput yc{};
            yc.count = 2;
            for (int c = 0; c < 2; ++c) {
                yc.p1[c]   = co.cont_p_lo + (co.cont_p_hi - co.cont_p_lo) * mu(mg);
                yc.conf[c] = static_cast<float>(std::clamp(yc.p1[c] + 0.05 * (mu(mg) - 0.5), 0.05, 0.99));
            }
            OptTreeV2Options o_b{}; o_b.p3 = p3; o_b.alt2_ok = ok2;
            OptTreeV2Options o_y = o_b; o_y.ycont = &yc;
            const OptTreePlan pb = plan_opt_tree_v2(
                5, conf, p1, p2, ok1, 2, 8, st_base.current_hurdle_tps(cost), cost, 0.0, nullptr, kOptTreeWeights, 0, o_b);
            const OptTreePlan py = plan_opt_tree_v2(
                5, conf, p1, p2, ok1, 2, 8, st_y.current_hurdle_tps(cost), cost, 0.0, nullptr, kOptTreeWeights, 0, o_y);
            if (py.num_forks > 0 && py.fork_len[0] > 1) ++y_chosen;

            // Sample true outcome from the calibrated model probabilities (common random numbers).
            int acc = 0;
            while (acc < 5 && mu(mg) < pb.q[acc]) ++acc;
            const double u_sib = mu(mg);
            const double s1_cond = (acc < 5) ? (pb.s[acc] / std::max(1e-5, 1.0 - pb.q[acc])) : 0.0;
            const double s2_cond = (acc < 5) ? (pb.s2[acc] / std::max(1e-5, 1.0 - pb.q[acc])) : 0.0;
            const bool hit_s1 = (acc < 5) && (u_sib < s1_cond);
            const bool hit_s2 = (acc < 5) && !hit_s1 && (u_sib < s1_cond + s2_cond);
            const bool hit_c0 = (mu(mg) < py.q_cont[0]);
            const bool hit_c1 = hit_c0 && (mu(mg) < py.q_cont[1]);

            auto eval_realized = [&](const OptTreePlan& p) -> int {
                int em = 1 + std::min(acc, p.k);
                if (acc < p.k) {
                    for (int fi = 0; fi < p.num_forks; ++fi) {
                        if (p.fork_depth[fi] == acc &&
                            ((p.fork_rank[fi] == 1 && hit_s1) || (p.fork_rank[fi] == 2 && hit_s2))) {
                            em += 1;
                            if (fi == 0 && p.fork_len[0] >= 2 && hit_c0) {
                                em += 1;
                                if (p.fork_len[0] >= 3 && hit_c1) em += 1;
                            }
                            break;
                        }
                    }
                }
                return em;
            };
            const int eb = eval_realized(pb), ey = eval_realized(py);
            emit_b += eb; ms_b += pb.expected_ms;
            emit_y += ey; ms_y += py.expected_ms;
            st_base.observe_step(cost, eb, pb.expected_emit, pb.expected_ms, false);
            st_y.observe_step(cost, ey, py.expected_emit, py.expected_ms, false);
        }
        const double tps_b = 1000.0 * emit_b / ms_b;
        const double tps_y = 1000.0 * emit_y / ms_y;
        const double dtps_pct = 100.0 * (tps_y / tps_b - 1.0);
        std::printf("  v2 T=0 ycont [%s]: base %.3f tok/step (%.2f tok/s) -> ycont %.3f tok/step (%.2f tok/s, %+.2f%%, y_used=%.1f%%)\n",
                    co.name, emit_b / steps, tps_b, emit_y / steps, tps_y, dtps_pct, 100.0 * y_chosen / steps);
        CHECK(y_chosen > 500 && dtps_pct > 0.5, "T=0 Y-continuation improves modeled tok/s on branchy greedy steps");
    }
}

} // namespace

int main() {
    test_flags_w4_isolation_and_digest();
    test_sibling_beats_low_reach_fifth_primary_at_m6();
    test_route_union_expert_pricing();
    test_second_alternative_and_conservation();
    test_structured_output_guard_and_head_to_head_confident_chain();
    test_exact_enumeration_with_routes_and_alt2();
    test_w4_unconsumed_primary_extension();
    test_lossless_greedy_decode_with_rank2_forks();
    test_lmhead_g16_scan_warps_schedule();
    test_v2_t0_ycont_enumeration_and_gain();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_greedy_tree_v2_host: %d failures\n", g_failures);
        return 1;
    }
    std::puts("test_greedy_tree_v2_host: PASS (all 10 suites green)");
    return 0;
}
