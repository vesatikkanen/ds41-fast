// tests/test_c1_union_tree_host.cpp — Host + ASan/UBSan + Closed-Loop Simulation
// tests for Multi-Source Parallel Union Tree (`include/ds41_c1_union_tree.hpp`):
//   1. Pure const zero-mutation probes + O(1) zero-allocation prose fast-skip
//   2. Shared-prefix deduplication & zero-duplicate-sibling invariant
//   3. 25,000-case randomized fuzzing across all M <= 16, F <= 4 topologies
//   4. Exact 0-ULP & TVD=0.0 tree verification parity at BOTH T=0 and T=1.0
//      (root branch, mid-stem j=1..4 splice, behind-alt_0 continuation, EOS)
//   5. Closed-loop C=1 simulation: single-chain choose_c1_multisplit vs Union Tree
//      across Prose (0% regression!), Code, Edit-Boundary, and JSON workloads
//   6. TP4 drafter_ms(4, k) calibration check
//   7. Source-wiring contract & negative-control mutants on 12_step_tp4.cuh,
//      10_step_common.cuh, 06_cluster_mesh.cuh, and 21_kv_pool.cuh
#include "../include/ds41_c1_union_tree.hpp"
#include "../include/ds41_edit_copy_multisplit.hpp"
#include "../include/ds41_sampler.hpp"
#include "edit_copy_toy.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::c1_union;
using ds41::c1::TreeCostV2Config;
using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;

static uint64_t g_alloc_count = 0u;
static bool     g_count_allocs = false;

} // namespace

void* operator new(std::size_t n) {
    if (g_count_allocs) ++g_alloc_count;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

struct EcSnapshot {
    bool live = false, caught_up = false, cur_on = false, cur_open = false;
    uint32_t cur_h = 0, cur_lit = 0, cur_agreed = 0, sz = 0;
    size_t n_ev = 0, n_ed = 0;
    Draft d{};

    static EcSnapshot take(const EditCopy& ec) {
        EcSnapshot s{};
        s.live       = ec.has_live_cursor();
        s.caught_up  = ec.is_caught_up();
        s.cur_on     = ec.cursor().on;
        s.cur_open   = ec.cursor().open;
        s.cur_h      = ec.cursor().h;
        s.cur_lit    = ec.cursor().lit;
        s.cur_agreed = ec.cursor().agreed;
        s.sz         = ec.size();
        s.n_ev       = ec.events().size();
        s.n_ed       = ec.edits().size();
        s.d          = ec.propose(15);
        return s;
    }
    bool equal_to(const EcSnapshot& o) const {
        return live == o.live && caught_up == o.caught_up && cur_on == o.cur_on &&
               cur_open == o.cur_open && cur_h == o.cur_h && cur_lit == o.cur_lit &&
               cur_agreed == o.cur_agreed && sz == o.sz && n_ev == o.n_ev && n_ed == o.n_ed &&
               d.n == o.d.n && std::equal(d.token, d.token + d.n, o.d.token);
    }
};

void assert_plan_invariants(const UnionTreePlan& plan, const UnionTreeInput& in) {
    if (!plan.use_union) return;
    assert(plan.k_primary >= 1 && plan.k_primary <= in.k_orig);
    assert(plan.num_forks >= 1 && plan.num_forks <= std::min(in.max_forks, kMaxUnionForks));
    assert(plan.total_m <= std::min(in.max_m, kMaxUnionM));
    assert(plan.fork_len[0] >= 1 && plan.fork_len[0] <= kMaxBranchLen);

    int32_t sum_f = 0;
    for (int32_t f = 0; f < plan.num_forks; ++f) {
        const int32_t d = plan.fork_depth[f];
        const int32_t a = plan.fork_alt[f];
        const int32_t l = plan.fork_len[f];
        assert(d >= 0 && d < plan.k_primary && d <= kMaxForkDepth);
        assert(a >= 0 && a < ds41::kVocabSize && a != in.prim_toks[d]);
        if (f > 0) assert(l == 1);
        assert(d + 1 + l <= in.max_gen_rem);
        assert(d + l <= in.max_pos_rem);
        for (int32_t g = 0; g < f; ++g) {
            assert(!(plan.fork_depth[g] == d && plan.fork_alt[g] == a)); // ZERO duplicate siblings!
        }
        sum_f += l;
    }
    for (int32_t c = 0; c < plan.fork_len[0] - 1; ++c) {
        assert(plan.fork0_cont[c] >= 0 && plan.fork0_cont[c] < ds41::kVocabSize);
    }
    assert(plan.total_m == 1 + plan.k_primary + sum_f);
    assert(plan.net_gain > kUnionMinMargin);
    assert(plan.expected_emit / plan.expected_ms > plan.inc_emit / plan.inc_ms + kUnionMinRatioGain);
}

// 1. O(1) pure-prose fast-skip (zero probes, zero heap allocations) + pure const EditCopy immutability.
void test_prose_fast_skip_and_const_purity() {
    Toy toy;
    const auto p_ids = toy.encode("Explain how tidal forces shape ocean currents across continents.");
    const auto a_ids = toy.encode("Gravitational pull from the moon creates periodic bulges in water.");
    EditCopy ec(tokenizer(toy));
    ec.store_prompt(p_ids.data(), p_ids.size());
    for (int32_t id : a_ids) ec.store(id);
    ec.catch_up();
    assert(!ec.has_live_cursor());

    const EcSnapshot before = EcSnapshot::take(ec);
    const int32_t prim[5] = {10, 11, 12, 13, 14};
    const double  q[5]    = {0.75, 0.72, 0.70, 0.68, 0.65};
    CopyProbe probes[kMaxRawCandidates]{};

    g_alloc_count = 0u;
    g_count_allocs = true;
    const int n = collect_copy_probes(&ec, nullptr, nullptr, 0, a_ids.back(), nullptr, 0.0f, 5, prim, q, 15, 10, probes);
    g_count_allocs = false;
    assert(n == 0);
    assert(g_alloc_count == 0u);
    assert(before.equal_to(EcSnapshot::take(ec)));

    // Now test live-cursor EditCopy (code editing) — must remain strictly const/immutable after probing!
    const std::string code_prompt =
        "void compute_stats(const int* data, int count) {\n"
        "    int total = 0;\n"
        "    for (int i = 0; i < count; ++i) {\n"
        "        total += data[i] * 2;\n"
        "    }\n"
        "    return;\n"
        "}\n";
    const auto cp_ids = toy.encode(code_prompt);
    EditCopy ec_code(tokenizer(toy));
    ec_code.store_prompt(cp_ids.data(), cp_ids.size());
    for (size_t i = 0; i < 12u && i < cp_ids.size(); ++i) ec_code.store(cp_ids[i]);
    ec_code.catch_up();
    assert(ec_code.has_live_cursor());

    const EcSnapshot before_code = EcSnapshot::take(ec_code);
    const auto alt_ids = toy.encode("alpha beta gamma delta epsilon");
    assert(alt_ids.size() >= 5u);
    int32_t alt_prim[5] = {alt_ids[0], alt_ids[1], alt_ids[2], alt_ids[3], alt_ids[4]};
    const int n_code = collect_copy_probes(&ec_code, nullptr, nullptr, 0, cp_ids[11], nullptr, 0.0f,
                                           5, alt_prim, q, cp_ids[12], 12, probes);
    assert(n_code >= 1);
    assert(before_code.equal_to(EcSnapshot::take(ec_code)));
}

// 2. Shared-prefix deduplication, behind-alt_0 extension, and duplicate-sibling prohibition.
void test_dedup_and_sibling_uniqueness() {
    const TreeCostV2Config cost = TreeCostV2Config::from_env({}, 4);
    const int32_t prim[5] = {100, 101, 102, 103, 104};
    const double  q[5]    = {0.90, 0.90, 0.45, 0.85, 0.85};

    // Case A: Copy identical to primary stem [100..104] -> MUST NOT fork!
    {
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 5;
        for (int i = 0; i < 5; ++i) { pr[0].tokens[i] = prim[i]; pr[0].cond_p[i] = 0.98f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q; in.hurdle_tps = 110.0; in.cost = cost;
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert(!plan.use_union);
    }

    // Case B: Copy matches ENTIRE primary stem [100..104] + extends [200..204] -> linear tail, NOT a fork!
    {
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 10;
        for (int i = 0; i < 5; ++i) { pr[0].tokens[i] = prim[i]; pr[0].cond_p[i] = 0.98f; }
        for (int i = 0; i < 5; ++i) { pr[0].tokens[5 + i] = 200 + i; pr[0].cond_p[5 + i] = 0.98f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q; in.hurdle_tps = 110.0; in.cost = cost;
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert(!plan.use_union);
    }

    // Case C: Copy probed at j=0 shares prefix [100, 101] then diverges at d=2 with [300..307]!
    // Must normalize to d_div=2, alt_tok=300 != prim[2]=102, co-verifying BOTH prim[2..4] AND [300..307]!
    {
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 10;
        pr[0].tokens[0] = 100; pr[0].cond_p[0] = 0.95f;
        pr[0].tokens[1] = 101; pr[0].cond_p[1] = 0.95f;
        for (int i = 0; i < 8; ++i) { pr[0].tokens[2 + i] = 300 + i; pr[0].cond_p[2 + i] = 0.97f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q; in.hurdle_tps = 110.0; in.cost = cost;
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert_plan_invariants(plan, in);
        assert(plan.use_union);
        assert(plan.fork_depth[0] == 2);
        assert(plan.fork_alt[0] == 300);
        assert(plan.fork_len[0] >= 5);
        assert(plan.k_primary == 5);
        assert(plan.fork0_cont[0] == 301);
    }

    // Case D: Existing neural fork at (d=0, alt=500) + copy probe starting with 500 AND behind_alt0!
    // Must extend (d=0, alt=500) in place with ZERO duplicate (0, 500) sibling!
    {
        const double q_unc[5] = {0.48, 0.88, 0.88, 0.88, 0.85};
        CopyProbe pr[2]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 7;
        pr[0].tokens[0] = 500; pr[0].cond_p[0] = 0.95f;
        for (int i = 1; i < 7; ++i) { pr[0].tokens[i] = 500 + i; pr[0].cond_p[i] = 0.97f; }

        pr[1].source = BranchSource::PLD;
        pr[1].probe_depth = 0;
        pr[1].behind_alt0 = true;
        pr[1].alt0_tok = 500;
        pr[1].len = 6;
        for (int i = 0; i < 6; ++i) { pr[1].tokens[i] = 501 + i; pr[1].cond_p[i] = 0.96f; }

        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 3;
        in.prim_toks = prim; in.q = q_unc; in.hurdle_tps = 110.0; in.cost = cost;
        in.num_inc_forks = 2;
        in.inc_forks[0] = {0, 500, 1, 0.42, 0.0};
        in.inc_forks[1] = {1, 600, 1, 0.30, 0.0};
        const auto plan = plan_c1_union_tree(in, pr, 2);
        assert_plan_invariants(plan, in);
        assert(plan.use_union);
        assert(plan.extended_alt0);
        assert(plan.fork_depth[0] == 0 && plan.fork_alt[0] == 500);
        assert(plan.fork_len[0] >= 5);
        for (int f = 1; f < plan.num_forks; ++f) {
            assert(!(plan.fork_depth[f] == 0 && plan.fork_alt[f] == 500));
        }
    }

    // Case E: Dead neural tail (q[0] = 0.02) + strong 10-token copy -> single linear copy chain
    // beats co-verifying useless neural tail, so union tree declines cleanly!
    {
        const double q_dead[5] = {0.02, 0.20, 0.20, 0.20, 0.20};
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 10;
        for (int i = 0; i < 10; ++i) { pr[0].tokens[i] = 700 + i; pr[0].cond_p[i] = 0.98f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q_dead; in.hurdle_tps = 110.0; in.cost = cost;
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert(!plan.use_union);
    }

    // Case F: EditCopy agrees with full primary stem (q=0.85) + 10-token tail,
    // while behind-alt0 ALSO returns a 10-token continuation (p_alt0=0.12). Linear behind-all
    // tail (~7.5 tok) strictly dominates union (~5.1 tok), so Union Tree MUST decline!
    {
        const double q85[5] = {0.85, 0.85, 0.85, 0.85, 0.85};
        CopyProbe pr[2]{};
        // Probe 0: agrees with all 5 primary drafts + 10 tail tokens at 0.95
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 15;
        for (int i = 0; i < 5; ++i) { pr[0].tokens[i] = prim[i]; pr[0].cond_p[i] = 0.95f; }
        for (int i = 0; i < 10; ++i) { pr[0].tokens[5 + i] = 800 + i; pr[0].cond_p[5 + i] = 0.95f; }
        // Probe 1: behind alt0=500 with 10 tokens at 0.95
        pr[1].source = BranchSource::EditCopy;
        pr[1].probe_depth = 0;
        pr[1].behind_alt0 = true;
        pr[1].alt0_tok = 500;
        pr[1].len = 10;
        for (int i = 0; i < 10; ++i) { pr[1].tokens[i] = 900 + i; pr[1].cond_p[i] = 0.95f; }

        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q85; in.hurdle_tps = 100.0; in.cost = cost;
        in.num_inc_forks = 1;
        in.inc_forks[0] = {0, 500, 1, 0.12, 0.0};
        const auto plan = plan_c1_union_tree(in, pr, 2);
        assert(!plan.use_union);
    }

    // Case G: Uncapped >15-token long copy (passed via best_linear_alt_val)
    // beats a diverging union branch -> Union Tree MUST decline to let LONG=127 win!
    {
        const double q_unc[5] = {0.50, 0.85, 0.85, 0.85, 0.85};
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 6;
        for (int i = 0; i < 6; ++i) { pr[0].tokens[i] = 600 + i; pr[0].cond_p[i] = 0.95f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q_unc; in.hurdle_tps = 100.0; in.cost = cost;
        // First confirm union wins without a stronger >15 linear alternative:
        const auto plan_win = plan_c1_union_tree(in, pr, 1);
        assert(plan_win.use_union);
        // Now supply a superior >15-token behind-all long copy Dinkelbach value:
        in.best_linear_alt_val = (plan_win.expected_emit - 0.100 * plan_win.expected_ms) + 1.5;
        const auto plan_defer = plan_c1_union_tree(in, pr, 1);
        assert(!plan_defer.use_union);
    }

    // Case H: Full per-depth simplex conservation at non-d_div depth!
    // Two incumbent forks at d=1 with p_hit=0.35 each when q[1]=0.60 -> sum 0.70 > 1 - 0.60 = 0.40;
    // second fork must be clamped to 0.05 so expected_emit cannot exceed simplex bound!
    {
        const double q_sx[5] = {0.45, 0.60, 0.85, 0.85, 0.85};
        CopyProbe pr[1]{};
        pr[0].source = BranchSource::EditCopy;
        pr[0].probe_depth = 0;
        pr[0].len = 6;
        for (int i = 0; i < 6; ++i) { pr[0].tokens[i] = 750 + i; pr[0].cond_p[i] = 0.96f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 3;
        in.prim_toks = prim; in.q = q_sx; in.hurdle_tps = 90.0; in.cost = cost;
        in.num_inc_forks = 2;
        in.inc_forks[0] = {1, 610, 1, 0.35, 0.0};
        in.inc_forks[1] = {1, 611, 1, 0.35, 0.0}; // exceeds 1 - q[1] = 0.40 by 0.30!
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert_plan_invariants(plan, in);
        // Upper bound on d=1 fork contribution is S_pre[1] * (1 - q[1]) = 0.45 * 0.40 = 0.18.
        if (plan.use_union) {
            // Confirm branch 0 + primary + clamped d=1 forks never exceeds exact simplex upper bound.
            double s_pre_d = 1.0, prim_e = 1.0;
            for (int d = 0; d < plan.k_primary; ++d) { s_pre_d *= q_sx[d]; prim_e += s_pre_d; }
            double mult_b = 1.0, cp = 1.0;
            for (int l = 2; l <= plan.fork_len[0]; ++l) { cp *= 0.96; mult_b += cp; }
            const double max_possible = prim_e + (1.0 - q_sx[0]) * 0.96 * mult_b + q_sx[0] * (1.0 - q_sx[1]);
            assert(plan.expected_emit <= max_possible + 1e-9);
        }
    }

    // Case I: behind_alt0 probe winning with NO incumbent fork (`num_inc_forks == 0`,
    // `sib1_toks[0] == alt0`) must still mark `extended_alt0 == true` so the neural runner-up alt0 is
    // never misattributed as a copy token!
    {
        const double q_unc[5] = {0.48, 0.85, 0.85, 0.85, 0.85};
        const int32_t sib1[5] = {555, 556, 557, 558, 559};
        const double  s1[5]   = {0.40, 0.05, 0.05, 0.05, 0.05};
        CopyProbe pr[1]{};
        pr[0].source      = BranchSource::PLD;
        pr[0].probe_depth = 0;
        pr[0].behind_alt0 = true;
        pr[0].alt0_tok    = 555;
        pr[0].len         = 7;
        for (int i = 0; i < 7; ++i) { pr[0].tokens[i] = 700 + i; pr[0].cond_p[i] = 0.96f; }
        UnionTreeInput in{};
        in.k_orig = 5; in.k_inc = 5; in.max_m = 16; in.max_forks = 2;
        in.prim_toks = prim; in.q = q_unc; in.sib1_toks = sib1; in.s1 = s1;
        in.num_inc_forks = 0; // NOT an incumbent fork!
        in.hurdle_tps = 100.0; in.cost = cost;
        const auto plan = plan_c1_union_tree(in, pr, 1);
        assert_plan_invariants(plan, in);
        assert(plan.use_union);
        assert(plan.fork_depth[0] == 0 && plan.fork_alt[0] == 555);
        assert(plan.extended_alt0);
    }
}

// 3. 25,000-case randomized fuzzing verifying every structural, simplex, and Dinkelbach invariant.
void test_fuzz_25k_union_trees() {
    std::mt19937 rng(20261230u);
    const TreeCostV2Config cost_stock = TreeCostV2Config::from_env({}, 4);
    TreeCostV2Config cost_cliff_free = cost_stock;
    cost_cliff_free.step_ms[9] = 36.10; // simulated Winner #1 cliff-free M=9

    int union_hits = 0;
    for (int iter = 0; iter < 25000; ++iter) {
        const int32_t k_orig = 1 + static_cast<int32_t>(rng() % 8u);
        const int32_t k_inc  = static_cast<int32_t>(rng() % static_cast<uint32_t>(k_orig + 1));
        int32_t prim[kMaxPrimaryK]{};
        double  q[kMaxPrimaryK]{};
        int32_t sib1[kMaxPrimaryK]{};
        double  s1[kMaxPrimaryK]{};
        for (int d = 0; d < k_orig; ++d) {
            prim[d] = 10 + static_cast<int32_t>(rng() % 40u);
            q[d]    = 0.10 + 0.85 * (static_cast<double>(rng() % 1000u) / 1000.0);
            sib1[d] = 10 + static_cast<int32_t>(rng() % 40u);
            if (sib1[d] == prim[d]) sib1[d] = prim[d] + 1;
            s1[d]   = (1.0 - q[d]) * 0.5 * (static_cast<double>(rng() % 1000u) / 1000.0);
        }

        UnionTreeInput in{};
        in.k_orig      = k_orig;
        in.k_inc       = k_inc;
        in.max_m       = 4 + static_cast<int32_t>(rng() % 13u); // 4..16
        in.max_forks   = 1 + static_cast<int32_t>(rng() % 4u);  // 1..4
        in.max_gen_rem = 2 + static_cast<int32_t>(rng() % 20u);
        in.max_pos_rem = 2 + static_cast<int32_t>(rng() % 20u);
        in.prim_toks   = prim;
        in.q           = q;
        in.sib1_toks   = sib1;
        in.s1          = s1;
        in.hurdle_tps  = 70.0 + static_cast<double>(rng() % 80u);
        in.kv_ms       = 0.05 * static_cast<double>(rng() % 20u);
        in.cost        = (iter & 1) ? cost_cliff_free : cost_stock;
        in.num_inc_forks = static_cast<int32_t>(rng() % 3u);
        for (int f = 0; f < in.num_inc_forks; ++f) {
            const int fd = (k_inc > 0) ? static_cast<int>(rng() % static_cast<uint32_t>(k_inc)) : 0;
            in.inc_forks[f] = {fd, sib1[fd], 1, s1[fd], 0.0};
        }

        CopyProbe probes[kMaxRawCandidates]{};
        const int np = 1 + static_cast<int>(rng() % 6u);
        for (int p = 0; p < np; ++p) {
            probes[p].source      = (rng() & 1) ? BranchSource::EditCopy : BranchSource::PLD;
            probes[p].behind_alt0 = (p == np - 1 && (rng() % 3u == 0u));
            probes[p].probe_depth = probes[p].behind_alt0 ? 0 : static_cast<int32_t>(rng() % static_cast<uint32_t>(k_orig));
            probes[p].alt0_tok    = probes[p].behind_alt0 ? sib1[0] : -1;
            probes[p].len         = 1 + static_cast<int32_t>(rng() % static_cast<uint32_t>(kMaxBranchLen));
            for (int t = 0; t < probes[p].len; ++t) {
                probes[p].tokens[t] = (rng() % 4u == 0u && probes[p].probe_depth + t < k_orig)
                    ? prim[probes[p].probe_depth + t]
                    : (10 + static_cast<int32_t>(rng() % 50u));
                probes[p].cond_p[t] = 0.50f + 0.49f * (static_cast<float>(rng() % 1000u) / 1000.0f);
            }
        }

        const auto plan = plan_c1_union_tree(in, probes, np);
        assert_plan_invariants(plan, in);
        if (plan.use_union) ++union_hits;
    }
    assert(union_hits > 500);
    std::printf("[PASS] fuzz 25k union trees: %d valid union plans verified\n", union_hits);
}

// 4. Exact 0-ULP & TVD=0.0 tree verification parity at BOTH T=0 and T=1.0 across all M<=16 topologies.
void test_exact_0ulp_tvd0_parity_t0_and_t1() {
    constexpr int V = 12;
    auto target_draw = [&](int32_t prev_tok, int32_t pos, uint64_t seed, float temp) -> int32_t {
        float logits[V]{};
        for (int v = 0; v < V; ++v) {
            const uint32_t h = static_cast<uint32_t>((prev_tok * 31 + pos * 17 + v * 13) & 255);
            logits[v] = -1.0f + 0.002f * static_cast<float>(h);
        }
        const bool prefer_alt = (((prev_tok + pos) % 5) == 0);
        logits[(prev_tok + 1) % V] += prefer_alt ? 1.5f : 2.3f;
        logits[(prev_tok + 3) % V] += prefer_alt ? 2.3f : 1.5f;
        return ds41::sample_token_exact(logits, V, pos, {seed, temp, 1.0f, 0});
    };

    for (float temp : {0.0f, 1.0f}) {
        int hist_seq[V]{}, hist_tree[V]{};
        int root_hits = 0, mid_hits = 0, cont_multi_hits = 0, eos_hits = 0;

        for (uint64_t seed = 0; seed < 4096; ++seed) {
            const int32_t base_pos = 125 + static_cast<int32_t>(seed % 8u);
            const int32_t k_prim   = 3 + static_cast<int32_t>(seed % 4u);    // 3..6
            const int32_t d_div    = static_cast<int32_t>(seed % static_cast<uint64_t>(std::min(5, k_prim))); // 0..4
            const int32_t flen     = 2 + static_cast<int32_t>((seed / 7u) % 9u); // 2..10
            const int32_t f_extra  = (1 + k_prim + flen + 1 <= kMaxUnionM) ? static_cast<int32_t>((seed / 13u) % 2u) : 0;
            const int32_t total_m  = 1 + k_prim + flen + f_extra;
            if (total_m > kMaxUnionM) continue;

            const int32_t root_tok = static_cast<int32_t>(seed % V);
            int32_t prim[kMaxPrimaryK]{};
            int32_t prev = root_tok;
            for (int j = 0; j < k_prim; ++j) {
                prim[j] = (prev + 1) % V;
                prev = prim[j];
            }
            const int32_t anchor_at_d = (d_div == 0) ? root_tok : prim[d_div - 1];
            const int32_t alt0 = (anchor_at_d + 3) % V;
            assert(alt0 != prim[d_div]);

            int32_t cont[kMaxBranchCont]{};
            int32_t cprev = alt0;
            for (int c = 0; c < flen - 1; ++c) {
                cont[c] = (cprev + 1) % V;
                cprev = cont[c];
            }

            int32_t num_forks = 1 + f_extra;
            int32_t f_depths[kMaxUnionForks] = {d_div, 0, -1, -1};
            int32_t f_alts[kMaxUnionForks]   = {alt0, (root_tok + 5) % V, -1, -1};
            int32_t f_lens[kMaxUnionForks]   = {flen, 1, 1, 1};
            int32_t f_rows[kMaxUnionForks]   = {1 + k_prim, 1 + k_prim + flen, -1, -1};
            if (f_extra == 1 && ((f_depths[1] == f_depths[0] && f_alts[1] == f_alts[0]) || f_alts[1] == prim[0])) {
                num_forks = 1;
            }
            const int32_t eff_m = 1 + k_prim + flen + (num_forks - 1);

            // Simulate target forward pass: each row sees its EXACT causal prefix input!
            int32_t sampled[kMaxUnionM]{};
            sampled[0] = target_draw(root_tok, base_pos, seed, temp);
            for (int j = 0; j < k_prim; ++j) {
                sampled[1 + j] = target_draw(prim[j], base_pos + 1 + j, seed, temp);
            }
            for (int fj = 0; fj < flen; ++fj) {
                const int32_t ftok = (fj == 0) ? alt0 : cont[fj - 1];
                sampled[f_rows[0] + fj] = target_draw(ftok, base_pos + d_div + 1 + fj, seed, temp);
            }
            if (num_forks == 2) {
                sampled[f_rows[1]] = target_draw(f_alts[1], base_pos + f_depths[1] + 1, seed, temp);
            }

            const int32_t eos_tok = (seed % 11u == 0u) ? ((alt0 + 1) % V) : -1;
            const int32_t rem_cap = 1 + static_cast<int32_t>(seed % 12u);
            const auto vr = verify_union_tree_from_sampled(
                sampled, eff_m, k_prim, prim, num_forks, f_depths, f_alts, f_lens, f_rows, cont, rem_cap, eos_tok);

            // Independent sequential target reference!
            int32_t seq_prev = root_tok;
            assert(vr.emitted_count >= 1 && vr.emitted_count <= rem_cap);
            for (int i = 0; i < vr.emitted_count; ++i) {
                const int32_t y_seq = target_draw(seq_prev, base_pos + i, seed, temp);
                assert(y_seq == vr.emitted_tokens[i]); // STRICT 0-ULP BIT-EXACT PARITY!
                ++hist_seq[y_seq];
                ++hist_tree[vr.emitted_tokens[i]];
                seq_prev = y_seq;
                if (eos_tok >= 0 && y_seq == eos_tok) {
                    assert(i + 1 == vr.emitted_count);
                    ++eos_hits;
                    break;
                }
            }
            if (vr.took_sibling && vr.hit_fork_idx == 0) {
                if (d_div == 0) ++root_hits;
                else ++mid_hits;
                if (vr.win_fork_kv_len >= 3) ++cont_multi_hits;
            }
        }
        int diff = 0, total = 0;
        for (int v = 0; v < V; ++v) {
            diff += std::abs(hist_seq[v] - hist_tree[v]);
            total += hist_seq[v];
        }
        const double tvd = static_cast<double>(diff) / (2.0 * static_cast<double>(total));
        std::printf("[PASS] T=%.1f 0-ULP union tree verify: %d tok, root_hits=%d mid_hits=%d multi_cont=%d eos=%d TVD=%.1f\n",
                    temp, total, root_hits, mid_hits, cont_multi_hits, eos_hits, tvd);
        assert(tvd == 0.0);
        assert(root_hits > 50 && mid_hits > 50 && cont_multi_hits > 20 && eos_hits > 10);
    }
}

// 5. Closed-loop C=1 simulation: single-chain choose_c1_multisplit vs Multi-Source Union Tree
//    on Prose, Code, Edit-Boundary, and JSON workloads (both stock and cliff-free M=9..16 curves).
struct SimStats {
    double tok_s = 0.0;
    double avg_emit = 0.0;
    double avg_ms = 0.0;
    int    union_steps = 0;
    int    total_steps = 0;
};

struct WorkloadCfg {
    const char* name;
    double p_copy_avail;      // probability EditCopy/PLD has a live copy candidate
    double p_copy_hits_d0;    // probability target takes the copy branch when diverging
    double p_neural_d0;       // probability target takes neural primary at divergence point
    double p_neural_tail;     // continuation acceptance along neural stem
    double p_copy_cont;       // continuation acceptance along copy branch
    int    div_depth_lo;      // min divergence depth
    int    div_depth_hi;      // max divergence depth
    int    copy_len_lo;       // min copy branch length
    int    copy_len_hi;       // max copy branch length
    bool   is_prose;
};

SimStats run_c1_sim(const WorkloadCfg& wl, bool use_union, const TreeCostV2Config& cost, int steps) {
    std::mt19937 rng(98765u);
    auto uni01 = [&]() { return static_cast<double>(rng() % 1000000u) / 1000000.0; };

    double total_toks = 0.0;
    double total_ms   = 0.0;
    int union_cnt = 0;
    double ema_emit = 2.8, ema_ms = 31.8;

    for (int st = 0; st < steps; ++st) {
        const double hurdle_tps = std::clamp(1000.0 * ema_emit / std::max(1.0, ema_ms), 40.0, 220.0);
        const double rate = hurdle_tps * 0.001;
        constexpr int K = 5;
        int32_t prim[K] = {10, 11, 12, 13, 14};
        double  q[K]{};
        float   confs[K]{};

        const bool has_copy = (!wl.is_prose) && (uni01() < wl.p_copy_avail);
        const int d_div = has_copy
            ? (wl.div_depth_lo + static_cast<int>(rng() % static_cast<uint32_t>(wl.div_depth_hi - wl.div_depth_lo + 1)))
            : 0;
        const int clen = has_copy
            ? (wl.copy_len_lo + static_cast<int>(rng() % static_cast<uint32_t>(wl.copy_len_hi - wl.copy_len_lo + 1)))
            : 0;

        for (int j = 0; j < K; ++j) {
            if (has_copy && j < d_div) {
                q[j] = 0.90;
            } else if (has_copy && j == d_div) {
                q[j] = wl.p_neural_d0;
            } else {
                q[j] = wl.p_neural_tail;
            }
            confs[j] = static_cast<float>(q[j]);
        }

        // Draw ground-truth outcome at each position (identical RNG stream for both policies!).
        // Outcomes along primary prefix 0..d_div-1:
        bool prim_ok[K]{};
        bool copy_hit0 = false;
        bool copy_cont_ok[kMaxBranchLen]{};
        for (int j = 0; j < K; ++j) {
            if (has_copy && j == d_div) {
                const double u = uni01();
                if (u < q[j]) {
                    prim_ok[j] = true;
                } else if (u < q[j] + (1.0 - q[j]) * wl.p_copy_hits_d0) {
                    copy_hit0 = true;
                }
            } else {
                prim_ok[j] = (uni01() < q[j]);
            }
        }
        for (int c = 1; c < kMaxBranchLen; ++c) {
            copy_cont_ok[c] = (uni01() < wl.p_copy_cont);
        }

        // Build copy probe if available.
        CopyProbe pr[1]{};
        int np = 0;
        if (has_copy) {
            pr[0].source      = BranchSource::EditCopy;
            pr[0].probe_depth = d_div;
            pr[0].len         = clen;
            for (int c = 0; c < clen; ++c) {
                pr[0].tokens[c] = 500 + c;
                pr[0].cond_p[c] = static_cast<float>(c == 0 ? wl.p_copy_hits_d0 : wl.p_copy_cont);
            }
            np = 1;
        }

        // Policy evaluation.
        int emit = 0;
        double ms = 0.0;

        UnionTreePlan uplan{};
        if (use_union && np > 0) {
            UnionTreeInput uin{};
            uin.k_orig = K; uin.k_inc = K; uin.max_m = kMaxUnionM; uin.max_forks = 2;
            uin.prim_toks = prim; uin.q = q; uin.hurdle_tps = hurdle_tps; uin.cost = cost;
            uplan = plan_c1_union_tree(uin, pr, np);
        }

        if (uplan.use_union) {
            ++union_cnt;
            ms = uplan.expected_ms;
            int a = 0;
            while (a < uplan.k_primary && prim_ok[a]) ++a;
            emit = a + 1;
            if (a == uplan.fork_depth[0] && copy_hit0) {
                // Row 0 of branch yields +1 bonus token, then each matching continuation yields +1!
                emit += 1;
                for (int c = 1; c < uplan.fork_len[0]; ++c) {
                    if (!copy_cont_ok[c]) break;
                    emit += 1;
                }
            }
        } else {
            // Single-chain incumbent: best of pure neural K=5 vs single linear splice at d_div (choose_c1_multisplit).
            double best_lin_val = 0.0;
            int chosen_splice_len = 0;
            double reach = 1.0, cum_prim = 1.0;
            for (int j = 0; j < K; ++j) { reach *= q[j]; cum_prim += reach; }
            const double base_ms = cost.primary_ms(K);
            best_lin_val = cum_prim - rate * base_ms;

            if (has_copy && d_div >= 1) {
                double r_d = 1.0, c_d = 1.0;
                for (int j = 0; j < d_div; ++j) { r_d *= q[j]; c_d += r_d; }
                const double p0 = (1.0 - q[d_div]) * wl.p_copy_hits_d0;
                double cc = p0, csum = 0.0;
                for (int l = 1; l <= clen && d_div + l <= 15; ++l) {
                    if (l > 1) cc *= wl.p_copy_cont;
                    csum += cc;
                    if (l < ds41::edit_copy::kMinCopyK) continue;
                    const double tot_e = c_d + r_d * csum;
                    const double tot_t = cost.primary_ms(d_div + l);
                    const double val   = tot_e - rate * tot_t;
                    if (val > best_lin_val + ds41::edit_copy_ms::kSwitchMinGain) {
                        best_lin_val = val;
                        chosen_splice_len = l;
                    }
                }
            }

            if (chosen_splice_len > 0) {
                ms = cost.primary_ms(d_div + chosen_splice_len);
                int a = 0;
                while (a < d_div && prim_ok[a]) ++a;
                if (a < d_div) {
                    emit = a + 1;
                } else if (!copy_hit0) {
                    emit = d_div + 1;
                } else {
                    emit = d_div + 2;
                    for (int c = 1; c < chosen_splice_len; ++c) {
                        if (!copy_cont_ok[c]) break;
                        emit += 1;
                    }
                }
            } else {
                ms = base_ms;
                int a = 0;
                while (a < K && prim_ok[a]) ++a;
                emit = a + 1;
            }
        }

        total_toks += static_cast<double>(emit);
        total_ms   += ms;
        ema_emit = 0.90 * ema_emit + 0.10 * static_cast<double>(emit);
        ema_ms   = 0.90 * ema_ms   + 0.10 * ms;
    }

    SimStats s{};
    s.tok_s       = 1000.0 * total_toks / std::max(1.0, total_ms);
    s.avg_emit    = total_toks / static_cast<double>(steps);
    s.avg_ms      = total_ms / static_cast<double>(steps);
    s.union_steps = union_cnt;
    s.total_steps = steps;
    return s;
}

void test_closed_loop_simulations() {
    const TreeCostV2Config cost_stock = TreeCostV2Config::from_env({}, 4);
    TreeCostV2Config cost_cf = cost_stock;
    cost_cf.step_ms[9] = 36.10; // Cliff-free M=9..16 curve (Winner #1 + Winner #3)
    cost_cf.sibling_ms = 1.45;
    cost_cf.cont_ms    = 1.45;

    const WorkloadCfg workloads[] = {
        // Pure prose: 0 copy hits -> MUST have 0.00% regression and 0 union activations!
        {"Prose",         0.00, 0.00, 0.65, 0.62, 0.00, 0, 0, 0, 0, true},
        // Code refactoring: frequent edits + verbatim continuations at d=0..3
        {"Code",          0.55, 0.88, 0.48, 0.82, 0.95, 0, 3, 5, 10, false},
        // Edit-Boundary heavy: 48% neural edit vs 46% copy at d=0..2
        {"Edit-Boundary", 0.80, 0.92, 0.48, 0.86, 0.96, 0, 2, 6, 10, false},
        // JSON / structured schema records: high-confidence repeating structure
        {"JSON",          0.70, 0.90, 0.45, 0.84, 0.97, 0, 3, 6, 10, false},
    };

    for (const bool cliff_free : {false, true}) {
        const auto& cfg = cliff_free ? cost_cf : cost_stock;
        std::printf("--- Closed-loop C=1 simulation (%s) ---\n",
                    cliff_free ? "cliff-free M=9..16" : "stock TreeCostV2");
        for (const auto& wl : workloads) {
            const auto base  = run_c1_sim(wl, false, cfg, 2000);
            const auto ures  = run_c1_sim(wl, true,  cfg, 2000);
            const double pct = 100.0 * (ures.tok_s - base.tok_s) / base.tok_s;
            std::printf("  %-14s: single=%.2f tok/s (E=%.2f T=%.2f) -> union=%.2f tok/s (E=%.2f T=%.2f) [%+.2f%%, union=%d/%d]\n",
                        wl.name, base.tok_s, base.avg_emit, base.avg_ms,
                        ures.tok_s, ures.avg_emit, ures.avg_ms, pct, ures.union_steps, ures.total_steps);
            if (wl.is_prose) {
                assert(ures.union_steps == 0);
                assert(std::fabs(ures.tok_s - base.tok_s) < 1e-9);
            } else {
                assert(ures.union_steps > 200);
                assert(ures.tok_s > base.tok_s * (cliff_free ? 1.04 : 1.015));
            }
        }
    }
}

// 6. TP4 drafter_ms(4, k) calibration check (W=1,2,3 preserved).
void test_drafter_ms_calibration() {
    assert(std::fabs(ds41::edit_copy::drafter_ms(1, 5) - 6.6) < 1e-9);
    assert(std::fabs(ds41::edit_copy::drafter_ms(2, 5) - 4.0) < 1e-9);
    assert(std::fabs(ds41::edit_copy::drafter_ms(3, 5) - 3.35) < 1e-9);
    assert(std::fabs(ds41::edit_copy::drafter_ms(4, 5) - 2.30) < 1e-9);
    assert(std::fabs(ds41::edit_copy::drafter_ms(4, 7) - 2.50) < 1e-9);

    // Oversized total_rows passed to verify_union_tree_from_sampled must clamp safely without overrun.
    int32_t big_sampled[32]{};
    int32_t big_prim[32]{};
    for (int i = 0; i < 32; ++i) { big_sampled[i] = i + 1; big_prim[i] = i + 1; }
    const auto vr = verify_union_tree_from_sampled(
        big_sampled, 32, 31, big_prim, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 32, -1);
    assert(vr.emitted_count == kMaxUnionM);
}

// 7. Source-wiring contract + negative-control mutants.
std::string read_repo_file(const char* rel_path) {
    const std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? std::string("..") : here.substr(0, slash) + "/..";
    std::ifstream f(base + "/" + rel_path);
    assert(f.good());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string strip_comments_and_ws(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false, in_chr = false;
    for (size_t i = 0; i < src.size(); ) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '"') in_str = false;
            ++i; continue;
        }
        if (in_chr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '\'') in_chr = false;
            ++i; continue;
        }
        if (c == '/' && next == '/') { i += 2; while (i < src.size() && src[i] != '\n') ++i; continue; }
        if (c == '/' && next == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            i = std::min(src.size(), i + 2);
            continue;
        }
        if (c == '"') { in_str = true; out.push_back(c); ++i; continue; }
        if (c == '\'') { in_chr = true; out.push_back(c); ++i; continue; }
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
        ++i;
    }
    return out;
}

bool check_union_wiring(const std::string& s12, const std::string& s10,
                        const std::string& s06, const std::string& s21) {
    if (s12.find("ds41::c1_union::collect_copy_probes(") == std::string::npos) return false;
    if (s12.find("ds41::c1_union::plan_c1_union_tree(") == std::string::npos) return false;
    if (s12.find("planned_fork0_is_union=true;") == std::string::npos) return false;
    if (s12.find("fork0_is_union_copy=planned_fork0_is_union&&(fc.num_forks>0)&&") == std::string::npos) return false;
    if (s12.find("fd>=ds41::kv_layout::kMaxSpecK") == std::string::npos) return false;
    if (s10.find("fc.fork_len[0]<=ds41::ctrl::kMaxWireForkLen") == std::string::npos) return false;
    if (s10.find("fc.win_fork_kv_len<=ds41::ctrl::kMaxWireForkLen") == std::string::npos) return false;
    if (s06.find("fc.fork_len[0]>ds41::ctrl::kMaxWireForkLen") == std::string::npos) return false;
    if (s21.find("flen>ds41::kv_layout::kMaxForkBranchLen") == std::string::npos) return false;
    return true;
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    return s;
}

void test_runtime_wiring_contract() {
    const std::string s12 = strip_comments_and_ws(read_repo_file("src/engine/12_step_tp4.cuh"));
    const std::string s10 = strip_comments_and_ws(read_repo_file("src/engine/10_step_common.cuh"));
    const std::string s06 = strip_comments_and_ws(read_repo_file("src/engine/06_cluster_mesh.cuh"));
    const std::string s21 = strip_comments_and_ws(read_repo_file("src/runtime/21_kv_pool.cuh"));
    assert(check_union_wiring(s12, s10, s06, s21));
    // Negative-control mutants must fail!
    assert(!check_union_wiring(replace_once(s12, "ds41::c1_union::plan_c1_union_tree(", "0;("), s10, s06, s21));
    assert(!check_union_wiring(replace_once(s12, "fork0_is_union_copy=planned_fork0_is_union&&(fc.num_forks>0)&&", "false;"), s10, s06, s21));
    assert(!check_union_wiring(s12, replace_once(s10, "fc.fork_len[0]<=ds41::ctrl::kMaxWireForkLen", "true"), s06, s21));
    assert(!check_union_wiring(s12, s10, replace_once(s06, "fc.fork_len[0]>ds41::ctrl::kMaxWireForkLen", "false"), s21));
    assert(!check_union_wiring(s12, s10, s06, replace_once(s21, "flen>ds41::kv_layout::kMaxForkBranchLen", "false")));
    std::printf("[PASS] runtime wiring contract + 5 negative-control mutants\n");
}

void test_top3_simplex_root_bound() {
    const int32_t prim[1] = {10};
    const int32_t sib1[1] = {20};
    const int32_t sib2[1] = {30};
    const double s1[1] = {0.22};
    const double s2[1] = {0.10};
    const double q0 = 0.60; // residual outside top-3 = 1 - 0.60 - 0.22 - 0.10 = 0.08

    // 1. Weak copy outside top-3 (tok=99, p_copy=0.60) MUST be bounded by 0.08 * 0.60 = 0.048!
    const double p_weak_out = detail::estimate_branch_root_p(0, 99, q0, 0.60, prim, sib1, s1, sib2, s2);
    assert(std::fabs(p_weak_out - 0.048) < 1e-9);

    // 2. Proven verbatim copy outside top-3 (tok=99, p_copy=0.95) gets modest 0.25*(1-q)=0.10 floor -> 0.095.
    const double p_strong_out = detail::estimate_branch_root_p(0, 99, q0, 0.95, prim, sib1, s1, sib2, s2);
    assert(std::fabs(p_strong_out - 0.095) < 1e-9);

    // 3. Copy matching sib1 (tok=20) uses full (1-q) mass: max(0.22, 0.40 * 0.85) = 0.34.
    const double p_s1 = detail::estimate_branch_root_p(0, 20, q0, 0.85, prim, sib1, s1, sib2, s2);
    assert(std::fabs(p_s1 - 0.34) < 1e-9);

    // 4. Copy matching sib2 (tok=30) uses (1-q-s1) mass: max(0.10, 0.18 * 0.85) = 0.153.
    const double p_s2 = detail::estimate_branch_root_p(0, 30, q0, 0.85, prim, sib1, s1, sib2, s2);
    assert(std::fabs(p_s2 - 0.153) < 1e-9);

    // 5. All estimates strictly respect q0 + p <= 1.0.
    assert(q0 + p_weak_out <= 1.0 + 1e-12);
    assert(q0 + p_strong_out <= 1.0 + 1e-12);
    assert(q0 + p_s1 <= 1.0 + 1e-12);
    assert(q0 + p_s2 <= 1.0 + 1e-12);
    std::printf("[PASS] top-3 simplex residual-mass bound\n");
}

} // namespace

int main() {
    test_prose_fast_skip_and_const_purity();
    test_dedup_and_sibling_uniqueness();
    test_fuzz_25k_union_trees();
    test_exact_0ulp_tvd0_parity_t0_and_t1();
    test_closed_loop_simulations();
    test_drafter_ms_calibration();
    test_top3_simplex_root_bound();
    test_runtime_wiring_contract();
    std::printf("[ALL PASS] test_c1_union_tree_host\n");
    return 0;
}
