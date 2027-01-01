// tests/test_plan_before_draft_host.cpp — Host + Replay + ASan/UBSan verification
// for DS41_PLAN_BEFORE_DRAFT (include/ds41_plan_before_draft.hpp).
#include "ds41_plan_before_draft.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_spec.hpp"
#include "ds41_staged_swa.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::plan_before_draft;

SlotInput make_slot(float p_geom, int max_k = 7, float free_copy_exp = 0.0f, int free_copy_k = 0) {
    SlotInput s{};
    s.max_k              = max_k;
    s.free_copy_k        = free_copy_k;
    s.free_copy_expected = free_copy_exp;
    s.finish_weight      = 1.0f;
    s.allow_neural       = (max_k > 0);
    float prod = 1.0f;
    for (int d = 0; d < kMaxDepth; ++d) {
        prod *= std::clamp(p_geom, 0.0f, 1.0f);
        s.joint_surv[d] = prod;
    }
    return s;
}

void test_env_parser_and_default_off() {
    ::unsetenv("DS41_PLAN_BEFORE_DRAFT");
    assert(!enabled_from_env());
    assert(!parse_enabled(nullptr));
    assert(!parse_enabled(""));
    assert(!parse_enabled("0"));
    assert(parse_enabled("1"));
    assert(!parse_enabled("2"));
    assert(!parse_enabled("on"));
    assert(value_recognised(nullptr));
    assert(value_recognised(""));
    assert(value_recognised("0"));
    assert(value_recognised("1"));
    assert(!value_recognised("2"));
    assert(!value_recognised("true"));

    ::setenv("DS41_PLAN_BEFORE_DRAFT", "0", 1);
    assert(!enabled_from_env());
    ::setenv("DS41_PLAN_BEFORE_DRAFT", "1", 1);
    assert(enabled_from_env());
    ::unsetenv("DS41_PLAN_BEFORE_DRAFT");
    assert(!enabled_from_env());
}

void test_right_censored_survival_priors() {
    PooledPrior pooled;
    SlotSurvivalPrior slot;

    float s_init[kMaxDepth];
    slot.fill_joint_survival(s_init, pooled);
    for (int d = 0; d < kMaxDepth; ++d) {
        assert(s_init[d] >= 0.0f && s_init[d] <= 1.0f);
        if (d > 0) assert(s_init[d] <= s_init[d - 1] + 1e-6f);
    }

    // 20 capped successes at verified=3, accepted=3 MUST raise S_0..S_2 and NEVER touch risk[3..6]!
    for (int step = 0; step < 20; ++step) {
        slot.observe(/*verified=*/3, /*accepted=*/3);
    }
    assert(slot.hits[0] > 5.0f && slot.hits[1] > 5.0f && slot.hits[2] > 5.0f);
    for (int d = 3; d < kMaxDepth; ++d) {
        assert(slot.risk[static_cast<size_t>(d)] == 0.0f);
        assert(slot.hits[static_cast<size_t>(d)] == 0.0f);
    }
    float s_high[kMaxDepth];
    slot.fill_joint_survival(s_high, pooled);
    assert(s_high[0] > s_init[0] && s_high[1] > s_init[1] && s_high[2] > s_init[2]);
    // Untested depths inherit higher prefix S[2] and stay strictly monotone non-increasing.
    for (int d = 1; d < kMaxDepth; ++d) {
        assert(s_high[d] <= s_high[d - 1] + 1e-6f);
    }

    // Repeated failures at depth 0 (verified=3, accepted=0) drop S[0] sharply while leaving risk[1..6] untouched!
    SlotSurvivalPrior bad;
    for (int step = 0; step < 20; ++step) {
        bad.observe(/*verified=*/3, /*accepted=*/0);
    }
    assert(bad.hits[0] == 0.0f && bad.risk[0] > 5.0f);
    for (int d = 1; d < kMaxDepth; ++d) {
        assert(bad.risk[static_cast<size_t>(d)] == 0.0f);
    }
    float s_bad[kMaxDepth];
    bad.fill_joint_survival(s_bad, pooled);
    assert(s_bad[0] < s_init[0] - 0.10f);
}

// Exhaustive exact brute-force oracle for small B (B=4, 8): checks ALL 2^B subsets x ALL legal blocks x ALL feasible M!
void test_exhaustive_small_b_exactness() {
    ds41::profiled_budget::CostTable cost;
    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> pdist(0.15f, 0.96f);

    for (int B : {4, 8}) {
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<SlotInput> slots(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) {
                slots[static_cast<size_t>(i)] = make_slot(pdist(rng), 7);
            }
            PlanLimits lim{};
            lim.max_verify_rows    = 64;
            lim.max_body_rows      = 128;
            lim.max_draft_k        = 7;
            lim.configured_c16_blk = 3;
            lim.allow_b2           = false;
            lim.allow_b3           = true;
            lim.allow_b5           = true;
            lim.allow_b7           = true;
            lim.mean_ctx           = 2000.0f;
            lim.switch_margin      = 0.0f;
            lim.hysteresis_steps   = 1;

            HysteresisState hyst{};
            const auto got = plan(slots.data(), B, lim, cost, hyst, static_cast<uint64_t>(trial));

            // Brute-force all 2^B subsets x blocks {0, 3, 5, 7} x feasible M!
            float brute_best_rate = 0.0f;
            const int blks[] = {3, 5, 7};
            for (int mask = 0; mask < (1 << B); ++mask) {
                const int n_sel = __builtin_popcount(static_cast<unsigned>(mask));
                if (n_sel == 0) {
                    const float ms = modeled_step_ms(0, 0, B, B, lim.mean_ctx, cost);
                    brute_best_rate = std::max(brute_best_rate, static_cast<float>(B) / ms);
                    continue;
                }
                for (int blk : blks) {
                    // Collect all draft survivals in this subset and sort descending (exact monotone greedy!),
                    // pricing the realized (eff_n, eff_max_k) tiled body rows matching runtime execution.
                    struct Item { float s; int i; int d; };
                    std::vector<Item> survs;
                    survs.reserve(static_cast<size_t>(n_sel * blk));
                    for (int i = 0; i < B; ++i) {
                        if (!(mask & (1 << i))) continue;
                        for (int d = 0; d < blk; ++d) {
                            survs.push_back({slots[static_cast<size_t>(i)].joint_surv[d], i, d});
                        }
                    }
                    std::sort(survs.begin(), survs.end(), [](const Item& a, const Item& b) {
                        if (a.s != b.s) return a.s > b.s;
                        return a.d < b.d;
                    });
                    double exp_tok = static_cast<double>(B);
                    const int cap = std::min(lim.max_verify_rows, B + static_cast<int>(survs.size()));
                    std::vector<int> ks(static_cast<size_t>(B), 0);
                    int eff_n = 0;
                    int eff_max_k = 0;
                    for (int rows = B; rows <= cap; ++rows) {
                        if (rows > B) {
                            const auto& it = survs[static_cast<size_t>(rows - B - 1)];
                            exp_tok += static_cast<double>(it.s);
                            if (ks[static_cast<size_t>(it.i)] == 0) ++eff_n;
                            ++ks[static_cast<size_t>(it.i)];
                            eff_max_k = std::max(eff_max_k, ks[static_cast<size_t>(it.i)]);
                        }
                        if (rows == B || ds41::profiled_budget::feasible_rows_ext(rows, cap)) {
                            const int body_d = (eff_n > 0 && eff_max_k > 0)
                                ? tiled_dspark_body_rows(eff_n, eff_max_k, false, lim.configured_c16_blk,
                                                         lim.max_body_rows, false)
                                : 0;
                            if (body_d > lim.max_body_rows) continue;
                            const float ms = modeled_step_ms_for_body(body_d, rows, B, lim.mean_ctx, cost);
                            brute_best_rate = std::max(brute_best_rate, static_cast<float>(exp_tok / ms));
                        }
                    }
                }
            }
            const float got_rate = got.expected_tps / 1000.0f;
            // Exact small-B search MUST match brute-force 2^B optimum!
            assert(std::fabs(got_rate - brute_best_rate) <= brute_best_rate * 1e-4f + 1e-5f);
        }
    }

    // Also verify B=12, 16 stay valid, monotone, and strictly beat or tie roots-only.
    for (int B : {12, 16}) {
        std::vector<SlotInput> slots(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) slots[static_cast<size_t>(i)] = make_slot(pdist(rng), 7);
        PlanLimits lim{};
        lim.max_verify_rows = 128;
        lim.max_body_rows   = 128;
        lim.mean_ctx        = 2000.0f;
        lim.switch_margin   = 0.0f;
        lim.hysteresis_steps = 1;
        HysteresisState hyst{};
        const auto got = plan(slots.data(), B, lim, cost, hyst, 0u);
        const float roots_tps = 1000.0f * static_cast<float>(B) / modeled_step_ms(0, 0, B, B, lim.mean_ctx, cost);
        assert(got.chosen_m >= B && got.chosen_m <= lim.max_verify_rows);
        assert(got.body_rows_d <= lim.max_body_rows);
        assert(got.expected_tps >= roots_tps - 1e-3f);
    }
}

void test_mid_conc_b17_to_31_lifts_64_clamp() {
    ds41::profiled_budget::CostTable cost;

    // Legacy unify rule hard-clamps B=24 from raw 104 down to 64 rows!
    assert(ds41::conc_unify::resolve_conc_b18_row_cap(24, true, 104) == 64);

    // High-survival B=24 batch: plan_before_draft evaluates {48,56,64,80,96,128} and lifts above 64!
    {
        std::vector<SlotInput> slots(24);
        for (int i = 0; i < 24; ++i) slots[static_cast<size_t>(i)] = make_slot(0.92f, 5);
        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.mean_ctx           = 2000.0f;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 24, lim, cost, hyst, 0u);
        assert(p.chosen_m > 64);

        // Compare against clamped M <= 64: lifted plan MUST achieve strictly higher tok/s!
        PlanLimits clamped_lim = lim;
        clamped_lim.max_verify_rows = 64;
        HysteresisState hyst_c{};
        const auto p_clamped = plan(slots.data(), 24, clamped_lim, cost, hyst_c, 0u);
        assert(p_clamped.chosen_m <= 64);
        assert(p.expected_tps > p_clamped.expected_tps * 1.15f);
    }

    // Very low-survival B=24 batch: plan_before_draft skips DSpark completely (N=0, roots-only)!
    {
        std::vector<SlotInput> slots(24);
        for (int i = 0; i < 24; ++i) slots[static_cast<size_t>(i)] = make_slot(0.10f, 5);
        PlanLimits lim{};
        lim.max_verify_rows = 192;
        lim.max_body_rows   = 256;
        lim.mean_ctx        = 2000.0f;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 24, lim, cost, hyst, 0u);
        assert(p.chosen_n == 0 && p.body_rows_d == 0 && p.chosen_m == 24);
    }
}

void test_heterogeneous_c16_and_c64_mixed_batches() {
    ds41::profiled_budget::CostTable cost;

    // 1. C=16 mixed: 8 hard prose (p=0.20) + 8 easy code (p=0.94)
    {
        std::vector<SlotInput> slots(16);
        for (int i = 0; i < 8; ++i)  slots[static_cast<size_t>(i)] = make_slot(0.20f, 7);
        for (int i = 8; i < 16; ++i) slots[static_cast<size_t>(i)] = make_slot(0.94f, 7);

        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 128;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.mean_ctx           = 2000.0f;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 16, lim, cost, hyst, 0u);

        // MUST skip the 8 hard prose slots and draft ONLY the 8 easy code slots deeply!
        assert(p.chosen_n == 8);
        for (int i = 0; i < 8; ++i)  assert(p.slot_k[static_cast<size_t>(i)] == 0);
        for (int i = 8; i < 16; ++i) assert(p.slot_k[static_cast<size_t>(i)] >= 5);

        // Compare against uniform all-16 launch (N=16, b=7 or b=5): subset plan MUST beat uniform!
        const auto uniform_b5 = detail::eval_candidate(slots.data(), 16, 16, 5, lim, cost, 0u);
        const auto uniform_b3 = detail::eval_candidate(slots.data(), 16, 16, 3, lim, cost, 0u);
        assert(p.expected_tps > uniform_b5.rate_tok_per_ms * 1000.0f);
        assert(p.expected_tps > uniform_b3.rate_tok_per_ms * 1000.0f);
        assert(p.body_rows_d < 16 * 5);
        assert(uniform_b5.body_d == 8 * 5); // post-pruning cost reflects realized 8 active slots, not stale 16!
        std::printf("  C=16 mixed: plan_before_draft N=%d b=%d D=%d M=%d (%.1f tok/s) vs uniform b3=%.1f b5=%.1f\n",
                    p.chosen_n, p.chosen_blk, p.body_rows_d, p.chosen_m, p.expected_tps,
                    uniform_b3.rate_tok_per_ms * 1000.0f, uniform_b5.rate_tok_per_ms * 1000.0f);
    }

    // 2. C=64 mixed: 32 hard prose (p=0.18) + 32 easy code (p=0.93)
    {
        std::vector<SlotInput> slots(64);
        for (int i = 0; i < 32; ++i) slots[static_cast<size_t>(i)] = make_slot(0.18f, 7);
        for (int i = 32; i < 64; ++i) slots[static_cast<size_t>(i)] = make_slot(0.93f, 7);

        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.mean_ctx           = 2000.0f;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 64, lim, cost, hyst, 0u);

        // MUST skip the 32 hard prose slots (N <= 32) and allocate deeper K to the 32 code slots!
        assert(p.chosen_n <= 32 && p.chosen_n >= 16);
        int hard_drafted = 0, easy_drafted = 0;
        for (int i = 0; i < 32; ++i)  hard_drafted += (p.slot_k[static_cast<size_t>(i)] > 0);
        for (int i = 32; i < 64; ++i) easy_drafted += (p.slot_k[static_cast<size_t>(i)] > 0);
        assert(hard_drafted == 0 && easy_drafted == p.chosen_n);

        // Compare against uniform C=64 b=3 (D=192) AND real legacy C=64 predraft_slot_cap (K=2 per slot, D=192):
        const auto uniform64 = detail::eval_candidate(slots.data(), 64, 64, 3, lim, cost, 0u);
        std::vector<SlotInput> legacy_k2_slots = slots;
        for (auto& s : legacy_k2_slots) s.max_k = 2;
        const auto legacy64_k2 = detail::eval_candidate(legacy_k2_slots.data(), 64, 64, 3, lim, cost, 0u);
        std::printf("  C=64 mixed: plan_before_draft N=%d b=%d D=%d M=%d (%.1f tok/s) vs legacy64_K2=%.1f uniform64_b3=%.1f (D=%d)\n",
                    p.chosen_n, p.chosen_blk, p.body_rows_d, p.chosen_m, p.expected_tps,
                    legacy64_k2.rate_tok_per_ms * 1000.0f, uniform64.rate_tok_per_ms * 1000.0f, uniform64.body_d);
        assert(p.expected_tps > uniform64.rate_tok_per_ms * 1000.0f);
        assert(p.expected_tps > legacy64_k2.rate_tok_per_ms * 1000.0f * 1.05f);
        assert(p.body_rows_d < 64 * 3);
        assert(uniform64.body_d == 32 * 3); // post-pruning cost reflects realized 32 active slots, not stale 64!
    }

    // 3. Closed-loop C=64 causal replay (zero workload labels! Starts all 64 slots identical)
    {
        constexpr int B = 64;
        PooledPrior pooled;
        std::vector<SlotSurvivalPrior> priors(B);
        HysteresisState hyst{};
        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.mean_ctx           = 2000.0f;

        std::mt19937 rng(42u), rng_leg(42u);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        double total_toks = 0.0, total_ms = 0.0;
        double leg_toks = 0.0, leg_ms = 0.0;
        const float leg_step_ms = modeled_step_ms(64, 3, 192, 64, lim.mean_ctx, cost);
        int late_hard_drafted = 0, late_easy_drafted = 0;

        for (int step = 0; step < 60; ++step) {
            std::vector<SlotInput> in(B);
            for (int i = 0; i < B; ++i) {
                in[static_cast<size_t>(i)].max_k = 7;
                in[static_cast<size_t>(i)].allow_neural = true;
                in[static_cast<size_t>(i)].fairness_bonus = priors[static_cast<size_t>(i)].fairness_bonus();
                in[static_cast<size_t>(i)].skipped_steps  = priors[static_cast<size_t>(i)].skipped_steps;
                priors[static_cast<size_t>(i)].fill_joint_survival(in[static_cast<size_t>(i)].joint_surv, pooled);
            }
            const auto p = plan(in.data(), B, lim, cost, hyst, static_cast<uint64_t>(step));
            int step_toks = B;
            int step_leg  = B;
            for (int i = 0; i < B; ++i) {
                const int k = p.slot_k[static_cast<size_t>(i)];
                const float true_p = (i < 32) ? 0.15f : 0.94f;
                if (k > 0) {
                    int acc = 0;
                    while (acc < k && u(rng) < true_p) ++acc;
                    step_toks += acc;
                    priors[static_cast<size_t>(i)].observe(k, acc);
                    pooled.observe(k, acc);
                    if (step >= 35) {
                        if (i < 32) ++late_hard_drafted;
                        else ++late_easy_drafted;
                    }
                } else {
                    priors[static_cast<size_t>(i)].note_skipped();
                }
                int lacc = 0;
                while (lacc < 2 && u(rng_leg) < true_p) ++lacc;
                step_leg += lacc;
            }
            total_toks += static_cast<double>(step_toks);
            total_ms   += static_cast<double>(p.step_ms);
            leg_toks   += static_cast<double>(step_leg);
            leg_ms     += static_cast<double>(leg_step_ms);
        }
        const double pbd_tps = total_toks / (total_ms / 1000.0);
        const double leg_tps = leg_toks / (leg_ms / 1000.0);
        std::printf("  C=64 closed-loop causal replay (60 steps): plan_before_draft=%.1f tok/s vs legacy64_K2=%.1f tok/s, late easy=%d vs hard=%d\n",
                    pbd_tps, leg_tps, late_easy_drafted, late_hard_drafted);
        // After warm-up (steps 35..59), causal priors MUST concentrate neural drafting heavily on easy slots
        // and beat legacy uniform C=64 K=2 head-to-head!
        assert(late_easy_drafted > late_hard_drafted * 3);
        assert(pbd_tps > leg_tps);
    }
}

void test_hysteresis_and_switch_margin() {
    ds41::profiled_budget::CostTable cost;
    PlanLimits lim{};
    lim.max_verify_rows    = 192;
    lim.max_body_rows      = 128;
    lim.max_draft_k        = 7;
    lim.configured_c16_blk = 3;
    lim.mean_ctx           = 2000.0f;
    lim.switch_margin      = 0.02f;
    lim.hysteresis_steps   = 2;

    HysteresisState hyst{};
    // Step 0: establish incumbent on all-low prose batch (N=0 or small block)
    std::vector<SlotInput> low(16, make_slot(0.15f, 7));
    const auto p0 = plan(low.data(), 16, lim, cost, hyst, 0u);
    assert(p0.chosen_n == 0 && hyst.last_n == 0);

    // Step 1: sudden jump to high-survival batch (> 2% better!) -> held by 2-step hysteresis on step 1!
    std::vector<SlotInput> high(16, make_slot(0.95f, 7));
    const auto p1 = plan(high.data(), 16, lim, cost, hyst, 1u);
    assert(!p1.switched_regime && p1.chosen_n == 0 && hyst.pending_streak == 1);

    // Transient spike check: if step 2 drops back to low, pending_streak resets without ever switching!
    const auto p_back = plan(low.data(), 16, lim, cost, hyst, 2u);
    assert(!p_back.switched_regime && p_back.chosen_n == 0 && hyst.pending_streak == 0);

    // Two consecutive high steps: step 3 pending (1), step 4 commits switch!
    const auto p3 = plan(high.data(), 16, lim, cost, hyst, 3u);
    assert(!p3.switched_regime && hyst.pending_streak == 1);
    const auto p4 = plan(high.data(), 16, lim, cost, hyst, 4u);
    assert(p4.switched_regime && p4.chosen_n == 16 && p4.chosen_blk >= 5 && hyst.pending_streak == 0);
}

void test_fairness_anti_starvation_and_free_copy() {
    ds41::profiled_budget::CostTable cost;
    PlanLimits lim{};
    lim.max_verify_rows    = 192;
    lim.max_body_rows      = 128;
    lim.max_draft_k        = 7;
    lim.configured_c16_blk = 3;
    lim.mean_ctx           = 2000.0f;
    lim.switch_margin      = 0.0f;
    lim.hysteresis_steps   = 1;

    // 1. Fairness anti-starvation: a slot skipped kFairnessForceProbeAge times gets re-probed!
    {
        std::vector<SlotInput> slots(16);
        for (int i = 0; i < 8; ++i)  slots[static_cast<size_t>(i)] = make_slot(0.20f, 7);
        for (int i = 8; i < 16; ++i) slots[static_cast<size_t>(i)] = make_slot(0.85f, 7);
        // Slot 0 has been skipped kFairnessForceProbeAge times (e.g., recovered from hard prose to code)
        slots[0].skipped_steps  = kFairnessForceProbeAge;
        slots[0].fairness_bonus = kMaxFairnessBonus;
        slots[0].joint_surv[0]  = 0.72f;
        slots[0].joint_surv[1]  = 0.65f;
        slots[0].joint_surv[2]  = 0.58f;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 16, lim, cost, hyst, 0u);
        assert(p.slot_k[0] > 0); // slot 0 is NOT starved!
    }

    // 2. Free copy beats redundant neural draft: slots 0..7 already have a 6-token free copy
    //    (expected 5.2 extra tokens), so neural slots go to peers 8..15 instead of wasting DSpark on 0..7!
    {
        std::vector<SlotInput> slots(16);
        for (int i = 0; i < 8; ++i)  slots[static_cast<size_t>(i)] = make_slot(0.88f, 7, /*free_copy_exp=*/5.2f, /*free_copy_k=*/6);
        for (int i = 8; i < 16; ++i) slots[static_cast<size_t>(i)] = make_slot(0.88f, 7, 0.0f, 0);
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 16, lim, cost, hyst, 0u);
        assert(p.chosen_n == 8);
        for (int i = 0; i < 8; ++i)  assert(p.slot_k[static_cast<size_t>(i)] == 0);
        for (int i = 8; i < 16; ++i) assert(p.slot_k[static_cast<size_t>(i)] > 0);
    }
}

void test_active128_wide_caps_tile2_grid_and_free_copy_clipping() {
    // 1. Exact B=64 and B=128 Active-128 regression fixture:
    //    With allow_wide_rows=true and max_verify_rows=max_body_rows=512:
    //      B=64, max_k=3, joint_surv={1,1,1} -> reaches M=256 (matches profiled_budget::plan!)
    //      B=128, max_k=3, joint_surv={1,1,1} -> reaches M=512 (matches profiled_budget::plan!)
    //    With legacy allow_wide_rows=false (or max_verify_rows=192): stays <= 192!
    for (int B : {64, 128}) {
        std::vector<SlotInput> slots(static_cast<size_t>(B));
        std::vector<std::vector<float>> surv(static_cast<size_t>(B), {1.0f, 1.0f, 1.0f});
        for (int i = 0; i < B; ++i) {
            slots[static_cast<size_t>(i)].max_k = 3;
            slots[static_cast<size_t>(i)].allow_neural = true;
            slots[static_cast<size_t>(i)].joint_surv[0] = 1.0f;
            slots[static_cast<size_t>(i)].joint_surv[1] = 1.0f;
            slots[static_cast<size_t>(i)].joint_surv[2] = 1.0f;
        }
        ds41::profiled_budget::CostTable wide_cost;
        wide_cost.wide = true;
        wide_cost.allow_wide_rows = true;

        PlanLimits lim{};
        lim.max_verify_rows    = 512;
        lim.max_body_rows      = 512;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        lim.allow_b3           = true;
        lim.allow_b5           = false;
        lim.allow_b7           = false;
        lim.mean_ctx           = 0.0f;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;

        HysteresisState hyst{};
        const auto p = plan(slots.data(), B, lim, wide_cost, hyst, 0u);
        const auto prof = ds41::profiled_budget::plan(
            surv, 3, 512, 0.0f, 0u, wide_cost, false, nullptr, 512);
        const int want_m = (B == 64) ? 256 : 512;
        assert(prof.rows == want_m);
        assert(p.chosen_n == B && p.chosen_m == want_m);
        std::printf("  Active-128 wide fixture B=%d: preplan N=%d M=%d (profiled M=%d)\n",
                    B, p.chosen_n, p.chosen_m, prof.rows);

        // Legacy 192 cap (either allow_wide_rows=false or lim.max_verify_rows=192) stays <= 192!
        ds41::profiled_budget::CostTable leg_cost = wide_cost;
        leg_cost.allow_wide_rows = false;
        HysteresisState hyst_leg{};
        const auto p_leg = plan(slots.data(), B, lim, leg_cost, hyst_leg, 0u);
        assert(p_leg.chosen_m <= 192);

        PlanLimits lim192 = lim;
        lim192.max_verify_rows = 192;
        HysteresisState hyst_192{};
        const auto p_192 = plan(slots.data(), B, lim192, wide_cost, hyst_192, 0u);
        assert(p_192.chosen_m <= 192);

        // Zero survival: must NOT force large M (chooses N=0, M=B).
        std::vector<SlotInput> zero_slots(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            zero_slots[static_cast<size_t>(i)].max_k = 3;
            zero_slots[static_cast<size_t>(i)].allow_neural = true;
        }
        HysteresisState hyst_z{};
        const auto p_zero = plan(zero_slots.data(), B, lim, wide_cost, hyst_z, 0u);
        assert(p_zero.chosen_n == 0 && p_zero.chosen_m == B);

        // End-of-request room: half of slots have max_k=1, half have max_k=3 -> respects per-slot room!
        std::vector<SlotInput> room_slots = slots;
        for (int i = 0; i < B / 2; ++i) room_slots[static_cast<size_t>(i)].max_k = 1;
        HysteresisState hyst_r{};
        const auto p_room = plan(room_slots.data(), B, lim, wide_cost, hyst_r, 0u);
        for (int i = 0; i < B; ++i) {
            assert(p_room.slot_k[static_cast<size_t>(i)] <= room_slots[static_cast<size_t>(i)].max_k);
        }
        assert(p_room.chosen_m <= B + (B / 2) * 1 + (B / 2) * 3);
    }

    // 2. Tile-2 intermediate grid coverage (B=128 skew: 96 easy code + 32 hard prose -> picks N=96, NOT 64 or 128!).
    {
        std::vector<SlotInput> slots(128);
        for (int i = 0; i < 32; ++i)  slots[static_cast<size_t>(i)] = make_slot(0.10f, 3);
        for (int i = 32; i < 128; ++i) slots[static_cast<size_t>(i)] = make_slot(0.98f, 3);
        ds41::profiled_budget::CostTable wide_cost;
        wide_cost.wide = true;
        wide_cost.allow_wide_rows = true;
        PlanLimits lim{};
        lim.max_verify_rows    = 512;
        lim.max_body_rows      = 512;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        lim.allow_b3           = true;
        lim.allow_b5           = false;
        lim.allow_b7           = false;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 128, lim, wide_cost, hyst, 0u);
        assert(p.chosen_n == 96);
        for (int i = 0; i < 32; ++i)  assert(p.slot_k[static_cast<size_t>(i)] == 0);
        for (int i = 32; i < 128; ++i) assert(p.slot_k[static_cast<size_t>(i)] > 0);
        assert(p.chosen_m > 192 && p.chosen_m <= 128 + 96 * 3);
        std::printf("  Active-128 skew (96 easy + 32 hard): preplan N=%d M=%d\n", p.chosen_n, p.chosen_m);
    }

    // 3. Clipped free-copy credit invariance (both N==0 and N>0):
    //    64 slots each advertising free_copy_k=10 (640 copy rows > verify_cap-B = 128):
    //    expected_tokens MUST NEVER exceed B + free_budget (no unclipped ghost credit!).
    {
        constexpr int B = 64;
        std::vector<SlotInput> slots(B);
        for (int i = 0; i < B; ++i) {
            slots[static_cast<size_t>(i)] = make_slot(0.90f, 3, /*free_copy_exp=*/9.0f, /*free_copy_k=*/10);
        }
        ds41::profiled_budget::CostTable cost;
        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        const auto ev0 = detail::eval_candidate(slots.data(), B, 0, 0, lim, cost, 0u);
        assert(ev0.valid && ev0.m == 192);
        // 128 free copy rows @ 0.90 tok/row = 115.2 + 64 roots = 179.2 (strictly <= 192.0, NOT 64 + 576 = 640!)
        assert(ev0.expected <= 179.25f && ev0.expected >= 179.15f);

        const auto ev16 = detail::eval_candidate(slots.data(), B, 16, 3, lim, cost, 0u);
        assert(ev16.valid && ev16.m == 192);
        assert(ev16.expected <= 192.01f);
    }

    // 4. HIGH #3: Feasible row-bucket snapping for copy-only plans (no phantom credit for 131 -> 128!).
    {
        constexpr int B = 128;
        std::vector<SlotInput> slots(B);
        for (int i = 0; i < B; ++i) {
            slots[static_cast<size_t>(i)] = make_slot(0.0f, 3);
        }
        // Only 3 free copy rows total -> B + 3 = 131 (infeasible between 128 and 160 -> snaps to 128, 0 copy credit!).
        slots[0].free_copy_k = 3;
        slots[0].free_copy_expected = 2.9f;
        ds41::profiled_budget::CostTable wide_cost;
        wide_cost.wide = true;
        wide_cost.allow_wide_rows = true;
        PlanLimits lim{};
        lim.max_verify_rows = 512;
        lim.max_body_rows   = 512;
        lim.max_draft_k     = 3;
        const auto ev_infeas = detail::eval_candidate(slots.data(), B, 0, 0, lim, wide_cost, 0u);
        assert(ev_infeas.valid && ev_infeas.m == 128);
        assert(std::fabs(ev_infeas.expected - 128.0f) < 1e-4f);

        // 32 free copy rows -> B + 32 = 160 (feasible bucket! All 32 credited accurately).
        for (int i = 0; i < 16; ++i) {
            slots[static_cast<size_t>(i)].free_copy_k = 2;
            slots[static_cast<size_t>(i)].free_copy_expected = 1.8f;
        }
        const auto ev_feas = detail::eval_candidate(slots.data(), B, 0, 0, lim, wide_cost, 0u);
        assert(ev_feas.valid && ev_feas.m == 160);
        assert(std::fabs(ev_feas.expected - (128.0f + 16.0f * 1.8f)) < 1e-3f);
    }

    // 5. HIGH #4: Legacy allow_wide_rows == false preserves exact original N grid!
    //    B=64 (56 easy + 8 hard):
    //      - max_k=2, allow_wide_rows=false -> stays N=48 / M=160 (does NOT add N=56!)
    //      - max_k=3, allow_wide_rows=false -> stays N=48 / M=192
    //      - max_k=3, allow_wide_rows=true  -> widens grid and picks N=56 / M=224!
    {
        std::vector<SlotInput> slots_k2(64);
        std::vector<SlotInput> slots_k3(64);
        for (int i = 0; i < 8; ++i) {
            slots_k2[static_cast<size_t>(i)] = make_slot(0.0f, 2);
            slots_k3[static_cast<size_t>(i)] = make_slot(0.10f, 3);
        }
        for (int i = 8; i < 64; ++i) {
            slots_k2[static_cast<size_t>(i)] = make_slot(0.95f, 2);
            slots_k3[static_cast<size_t>(i)] = make_slot(0.95f, 3);
        }

        ds41::profiled_budget::CostTable leg_cost;
        leg_cost.wide = true;
        leg_cost.allow_wide_rows = false;
        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        lim.allow_b3           = true;
        lim.allow_b5           = false;
        lim.allow_b7           = false;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;
        HysteresisState hyst_k2{}, hyst_k3{};
        const auto p_leg_k2 = plan(slots_k2.data(), 64, lim, leg_cost, hyst_k2, 0u);
        assert(p_leg_k2.chosen_n == 48 && p_leg_k2.chosen_m == 160);
        const auto p_leg_k3 = plan(slots_k3.data(), 64, lim, leg_cost, hyst_k3, 0u);
        assert(p_leg_k3.chosen_n == 48 && p_leg_k3.chosen_m == 192);

        ds41::profiled_budget::CostTable wide_cost = leg_cost;
        wide_cost.allow_wide_rows = true;
        PlanLimits lim_wide = lim;
        lim_wide.max_verify_rows = 512;
        lim_wide.max_body_rows   = 512;
        HysteresisState hyst_wide{};
        const auto p_wide = plan(slots_k3.data(), 64, lim_wide, wide_cost, hyst_wide, 0u);
        assert(p_wide.chosen_n == 56 && p_wide.chosen_m == 224);
    }

    // 6. MEDIUM #5: Strict weak ordering verification on descending_finite_better (K=102,101,100 & ties).
    {
        struct Item { double rate; int rot; };
        std::vector<Item> items;
        items.push_back({101.0 / 102.0, 2});
        items.push_back({100.0 / 101.0, 1});
        items.push_back({99.0  / 100.0, 0});
        items.push_back({0.9000000002, 5});
        items.push_back({0.9000000001, 4});
        items.push_back({0.9000000000, 3});
        items.push_back({0.9000000000, 6});
        items.push_back({0.9000000000, 1});
        auto cmp = [](const Item& a, const Item& b) {
            return detail::descending_finite_better(a.rate, a.rot, b.rate, b.rot);
        };
        const size_t n = items.size();
        for (size_t i = 0; i < n; ++i) {
            assert(!cmp(items[i], items[i])); // irreflexive
            for (size_t j = 0; j < n; ++j) {
                if (cmp(items[i], items[j])) assert(!cmp(items[j], items[i])); // asymmetric
                for (size_t k = 0; k < n; ++k) {
                    if (cmp(items[i], items[j]) && cmp(items[j], items[k])) {
                        assert(cmp(items[i], items[k])); // transitive
                    }
                    if (!cmp(items[i], items[j]) && !cmp(items[j], items[i]) &&
                        !cmp(items[j], items[k]) && !cmp(items[k], items[j])) {
                        assert(!cmp(items[i], items[k]) && !cmp(items[k], items[i])); // equivalence transitive
                    }
                }
            }
        }
        std::sort(items.begin(), items.end(), cmp);
        for (size_t i = 1; i < n; ++i) assert(!cmp(items[i], items[i - 1]));
    }

    // 7. MEDIUM #6: Per-tile residual block modeling for N > 64 (e.g., N=65 -> 64*3 + 1*5 = 197!).
    {
        int pblk = 0;
        assert(tiled_dspark_body_rows(64, 3, false, 3, 512, false, &pblk) == 192 && pblk == 3);
        assert(tiled_dspark_body_rows(65, 3, false, 3, 512, false, &pblk) == 197 && pblk == 3);
        assert(tiled_dspark_body_rows(71, 3, false, 3, 512, false, &pblk) == 64 * 3 + 7 * 5);
        assert(tiled_dspark_body_rows(72, 3, false, 3, 512, false, &pblk) == 64 * 3 + 8 * 3);
        assert(tiled_dspark_body_rows(128, 3, false, 3, 512, false, &pblk) == 384 && pblk == 3);

        std::vector<SlotInput> slots(65);
        for (int i = 0; i < 65; ++i) slots[static_cast<size_t>(i)] = make_slot(0.99f, 3);
        ds41::profiled_budget::CostTable wide_cost;
        wide_cost.wide = true;
        wide_cost.allow_wide_rows = true;
        PlanLimits lim{};
        lim.max_verify_rows    = 512;
        lim.max_body_rows      = 512;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        lim.allow_b3           = true;
        lim.allow_b5           = false;
        lim.allow_b7           = false;
        const auto ev65 = detail::eval_candidate(slots.data(), 65, 65, 3, lim, wide_cost, 0u);
        assert(ev65.valid && ev65.body_d == 197);
    }

    // 8. BLOCKING #1: Wide-decode Engram prefetch force_replicated=true loads ALL M rows (not M/4)
    //    and is wired across rank 0 (12_step_tp4.cuh), workers (11_worker_step.cuh), and runtime (29_decode_forward.cuh)!
    {
        for (int M : {256, 384, 512}) {
            assert(ds41::engram_dpf::can_use_compact_roce_m(M, /*sp_min_m=*/256, /*force_replicated=*/true));
            assert(!ds41::engram_dpf::can_use_compact_roce_m(M, /*sp_min_m=*/256, /*force_replicated=*/false));
            const auto rep = ds41::runtime::plan_sp_engram_chunk(0, M, /*sp_active=*/false, 0, M / 4);
            assert(!rep.skip && rep.run_lo == 0 && rep.run_hi == M && rep.run_mc == M);
            const auto sp = ds41::runtime::plan_sp_engram_chunk(0, M, /*sp_active=*/true, 0, M / 4);
            assert(!sp.skip && sp.run_mc == M / 4);
        }
        auto slurp = [](const char* path) {
            std::ifstream ifs(path);
            assert(ifs.good());
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        };
        const std::string s12 = slurp("src/engine/12_step_tp4.cuh");
        const std::string s11 = slurp("src/engine/11_worker_step.cuh");
        const std::string s29 = slurp("src/runtime/29_decode_forward.cuh");
        const std::string s07 = slurp("src/engine/07_engram_store.cuh");
        assert(s12.find("/*force_replicated=*/k0_wide_decode") != std::string::npos);
        assert(s12.find("/*force_replicated=*/step_wide_decode") != std::string::npos);
        assert(s11.find("/*force_replicated=*/worker_wide_decode") != std::string::npos);
        assert(s29.find("const bool force_replicated_engram = wide_decode || wide_forward_in_progress_;") != std::string::npos);
        assert(s07.find("/*only_li=*/-1, force_replicated") != std::string::npos);
        assert(s12.find("ds41::edit_copy::preview_front_draft(rq.edit_copy.get(), fc_room, /*prior_phase_only=*/active_decode >= 2)") != std::string::npos);
        assert(s12.find("ds41::edit_copy::evaluate_zero_neural_copy(") != std::string::npos);
        assert(s12.find("post_commit_edit_copy_catchup_locked(engine, r);") != std::string::npos);
        assert(s12.find("pbd::resolve_operator_k_cap(") != std::string::npos);
        assert(s12.find("pcfg.cost.with_sunk_draft_body_rows(actual_dspark_body_rows)") != std::string::npos);
        assert(s12.find("calibrated_accept_probability(") != std::string::npos);
        assert(s12.find("const int pbd_v = ended_on_draft_obs ? neural_acc : k_neural_checked;") != std::string::npos);
        assert(s12.find("const bool ordinary_copy_preview_step =") != std::string::npos);
        assert(s12.find("ds41::staged_swa::materialize_unselected_copy_previews(") != std::string::npos);
        assert(s12.find("ds41::edit_copy::catch_up_budgeted(") != std::string::npos);
    }
}

void test_runtime_body_block_and_operator_caps() {
    // 1. Exact runtime body-block matching (32_dspark_draft.cuh:252-258):
    //    When configured_c16_blk == 3, requesting cand_blk=2 MUST still price blk=3 on tiles >= 8
    //    and blk=5 on tiles < 8 (NEVER modeling a 2-row body that executes as 3 or 5!).
    assert(runtime_tile_dspark_body_blk(16, 2, false, 3, 512, false) == 3);
    assert(runtime_tile_dspark_body_blk(7,  2, false, 3, 512, false) == 5);
    assert(runtime_tile_dspark_body_blk(7,  2, false, 3, 512, true)  == 3);
    assert(runtime_tile_dspark_body_blk(16, 2, false, 2, 512, false) == 2);
    assert(runtime_tile_dspark_body_blk(16, 2, false, 0, 512, false) == 5);
    assert(runtime_tile_dspark_body_blk(16, 3, false, 2, 512, false) == 5); // K=3 > short_blk=2 -> standard 5!
    assert(runtime_tile_dspark_body_blk(16, 5, false, 3, 512, false) == 5);
    assert(runtime_tile_dspark_body_blk(16, 7, false, 3, 512, false) == 7);

    // Multi-tile N = 64, 65, 96, 128 under configured_c16_blk == 3 with K=2:
    assert(tiled_dspark_body_rows(64,  2, false, 3, 1024, false) == 64 * 3);
    assert(tiled_dspark_body_rows(65,  2, false, 3, 1024, false) == 64 * 3 + 1 * 5);
    assert(tiled_dspark_body_rows(96,  2, false, 3, 1024, false) == 64 * 3 + 32 * 3);
    assert(tiled_dspark_body_rows(128, 2, false, 3, 1024, false) == 128 * 3);

    // eval_candidate with allow_b2=true uses genuine physical b=2 override (16*2 = 32), while
    // allow_b2=false under configured_c16_blk=3 still prices actual_body_blk=3 (16*3 = 48)!
    {
        std::vector<SlotInput> slots(16);
        for (int i = 0; i < 16; ++i) slots[static_cast<size_t>(i)] = make_slot(0.90f, 5);
        ds41::profiled_budget::CostTable cost;
        PlanLimits lim{};
        lim.max_verify_rows    = 192;
        lim.max_body_rows      = 256;
        lim.max_draft_k        = 5;
        lim.configured_c16_blk = 3;
        lim.allow_b2           = true;
        lim.allow_b3           = true;
        lim.allow_b5           = true;
        const auto ev2_phys = detail::eval_candidate(slots.data(), 16, 16, 2, lim, cost, 0u);
        assert(ev2_phys.valid && ev2_phys.physical_blk_override == 2 &&
               ev2_phys.actual_body_blk == 2 && ev2_phys.body_d == 32);

        lim.allow_b2 = false;
        const auto ev2_no_ov = detail::eval_candidate(slots.data(), 16, 16, 2, lim, cost, 0u);
        assert(ev2_no_ov.valid && ev2_no_ov.physical_blk_override == 0 &&
               ev2_no_ov.actual_body_blk == 3 && ev2_no_ov.body_d == 48);
        lim.allow_b2 = true;

        // Conversely, if every slot only has room max_k=3 and cand_blk=5 under configured_c16_blk=3,
        // runtime executes short_blk=3 -> eval_candidate must price actual_body_blk=3 (48), NOT 5 (80)!
        for (int i = 0; i < 16; ++i) slots[static_cast<size_t>(i)].max_k = 3;
        const auto ev5_room3 = detail::eval_candidate(slots.data(), 16, 16, 5, lim, cost, 0u);
        assert(ev5_room3.valid && ev5_room3.actual_body_blk == 3 && ev5_room3.body_d == 48);
    }

    // 2. Explicit operator caps: low DS41_SPEC_K (< 5), DS41_B18_MAX_K_C*, DS41_B18_BUDGET_C*.
    assert(resolve_operator_k_cap(16, 5, 7, -1, -1) == 7); // default SPEC_K=5 preserves K=7 exploration
    assert(resolve_operator_k_cap(64, 5, 7, -1, -1) == 7); // default SPEC_K=5 preserves B=64/128 exploration
    assert(resolve_operator_k_cap(16, 2, 7, -1, -1) == 2); // explicit low SPEC_K=2 stays in force
    assert(resolve_operator_k_cap(16, 0, 7, -1, -1) == 0); // explicit SPEC_K=0 -> 0 drafts
    assert(resolve_operator_k_cap(16, 5, 7,  2, -1) == 2); // explicit B18_MAX_K_C16=2
    assert(resolve_operator_k_cap(16, 5, 7, -1, 16) == 0); // explicit B18_BUDGET_C16=16 -> 0 drafts
    assert(resolve_operator_k_cap(16, 5, 7, -1, 18) == 2); // explicit B18_BUDGET_C16=18 -> <= 2 drafts/slot

    for (const char* k : {"DS41_B18_MAX_K_C4", "DS41_B18_MAX_K_C8", "DS41_B18_MAX_K_C16",
                          "DS41_B18_BUDGET_C2", "DS41_B18_BUDGET_C4", "DS41_B18_BUDGET_C8", "DS41_B18_BUDGET_C16"}) {
        ::unsetenv(k);
    }
    for (int B : {2, 3, 4, 6, 8, 12, 15, 16, 17, 64, 128}) {
        assert(explicit_b18_max_k_from_env(B) == -1);
        assert(explicit_b18_budget_from_env(B, 512) == -1);
    }
    ::setenv("DS41_B18_MAX_K_C16", "2", 1);
    ::setenv("DS41_B18_BUDGET_C16", "24", 1);
    assert(explicit_b18_max_k_from_env(16) == 2);
    assert(explicit_b18_max_k_from_env(8) == -1);
    assert(explicit_b18_budget_from_env(16, 512) == 24);
    ::unsetenv("DS41_B18_MAX_K_C16");

    // 3. Interpolated & extrapolated explicit B18 budgets across B = 2..128
    //    must match GlobalScoredPrefixBudget::row_budget() identically!
    ::setenv("DS41_B18_BUDGET_C16", "16", 1);
    for (int B : {9, 12, 15, 16, 17, 32, 64, 128}) {
        const int want = ds41::GlobalScoredPrefixBudget::row_budget(
            B, ds41::GlobalScoredPrefixBudget::kPolicyScored, 512);
        assert(explicit_b18_budget_from_env(B, 512) == want);
    }
    assert(resolve_operator_k_cap(15, 5, 7, -1, explicit_b18_budget_from_env(15, 512)) == 3); // 18 - 15 = 3
    assert(resolve_operator_k_cap(16, 5, 7, -1, explicit_b18_budget_from_env(16, 512)) == 0);
    assert(resolve_operator_k_cap(17, 5, 7, -1, explicit_b18_budget_from_env(17, 512)) == 0);
    assert(resolve_operator_k_cap(128, 5, 7, -1, explicit_b18_budget_from_env(128, 512)) == 0);

    // All four budgets = roots-only -> every B in 2..128 matches row_budget() and resolves to K=0!
    ::setenv("DS41_B18_BUDGET_C2", "2", 1);
    ::setenv("DS41_B18_BUDGET_C4", "4", 1);
    ::setenv("DS41_B18_BUDGET_C8", "8", 1);
    ::setenv("DS41_B18_BUDGET_C16", "16", 1);
    for (int B = 2; B <= 128; ++B) {
        const int eb = explicit_b18_budget_from_env(B, 512);
        const int want = ds41::GlobalScoredPrefixBudget::row_budget(
            B, ds41::GlobalScoredPrefixBudget::kPolicyScored, 512);
        assert(eb == want && eb == B);
        assert(resolve_operator_k_cap(B, 5, 7, -1, eb) == 0);
    }

    // Out-of-range budgets (< anchor batch or > 256) MUST be ignored (return -1), NOT stop drafting!
    ::unsetenv("DS41_B18_BUDGET_C2");
    ::unsetenv("DS41_B18_BUDGET_C4");
    ::unsetenv("DS41_B18_BUDGET_C8");
    for (const char* bad : {"0", "8", "15", "257", "abc"}) {
        ::setenv("DS41_B18_BUDGET_C16", bad, 1);
        assert(explicit_b18_budget_from_env(16, 512) == -1);
        assert(explicit_b18_budget_from_env(15, 512) == -1);
        assert(explicit_b18_budget_from_env(17, 512) == -1);
    }
    ::unsetenv("DS41_B18_BUDGET_C16");

    // 4. Causal refiner + low max_draft_k (< 5) MUST still draft up to max_draft_k (while pricing 5-row body)!
    {
        std::vector<SlotInput> slots(8);
        for (int i = 0; i < 8; ++i) slots[static_cast<size_t>(i)] = make_slot(0.95f, 3);
        ds41::profiled_budget::CostTable cost;
        PlanLimits lim{};
        lim.max_verify_rows    = 64;
        lim.max_body_rows      = 128;
        lim.max_draft_k        = 3;
        lim.configured_c16_blk = 3;
        lim.use_causal_refiner = true;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 8, lim, cost, hyst, 0u);
        assert(p.chosen_n == 8 && p.chosen_blk == 3 && p.actual_body_blk == 5 && p.body_rows_d == 40);
        for (int i = 0; i < 8; ++i) assert(p.slot_k[static_cast<size_t>(i)] == 3);
    }

    // 5. Non-refiner cap of 4 with c16_blk=3 (or cap of 3 with c16_blk=2) can fully use max_draft_k!
    {
        std::vector<SlotInput> slots(8);
        for (int i = 0; i < 8; ++i) slots[static_cast<size_t>(i)] = make_slot(0.98f, 4);
        ds41::profiled_budget::CostTable cost;
        PlanLimits lim{};
        lim.max_verify_rows    = 64;
        lim.max_body_rows      = 128;
        lim.max_draft_k        = 4;
        lim.configured_c16_blk = 3;
        lim.allow_b3           = true;
        lim.allow_b5           = true;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;
        HysteresisState hyst{};
        const auto p = plan(slots.data(), 8, lim, cost, hyst, 0u);
        assert(p.chosen_n == 8 && p.chosen_blk == 4 && p.actual_body_blk == 5 && p.body_rows_d == 40);
        for (int i = 0; i < 8; ++i) assert(p.slot_k[static_cast<size_t>(i)] == 4);
    }
}

static void test_ordinary_copy_preview_c16_c64_c128_tile_elimination() {
    using namespace ds41::plan_before_draft;
    using ds41::edit_copy::Draft;
    using ds41::staged_swa::FrontCopyCandidate;
    using ds41::staged_swa::FrontCopyDecision;

    auto make_copy_preview = [](int len, float p_tok) {
        Draft d{};
        d.n = len;
        for (int j = 0; j < len; ++j) {
            d.token[j] = 1000 + j;
            d.p[j] = p_tok;
            d.why[j] = 0;
        }
        return d;
    };

    // 1. C=16 ordinary mode (allow_wide_rows=false, verify_limit=192):
    //    - 8 strong copy slots (K=12, p=0.99) + 8 neural slots (alpha=0.72):
    //      plan_before_draft shrinks N from 16 -> 8 and materializes all 8 copies (<=15 each).
    //    - 16 all-copy slots: plan_before_draft picks N=0 (zero DSpark launch!), all 16 bypass!
    {
        auto cost = ds41::profiled_budget::CostTable{};
        assert(!cost.allow_wide_rows);
        PlanLimits lim{};
        lim.max_verify_rows = 192;
        lim.max_body_rows   = 192;
        lim.max_draft_k     = 7;
        lim.configured_c16_blk = 3;
        lim.allow_b3 = true;
        lim.allow_b5 = true;
        lim.allow_b7 = true;
        lim.mean_ctx = 2048.0f;

        std::vector<SlotInput> mixed(16);
        std::vector<FrontCopyCandidate> previews(16);
        for (int i = 0; i < 16; ++i) {
            mixed[static_cast<size_t>(i)] = make_slot(0.72f, 7);
            if (i < 8) {
                const Draft d = make_copy_preview(12, 0.99f);
                const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, /*long_enabled=*/false);
                assert(pv.eligible && pv.good_k == 12);
                mixed[static_cast<size_t>(i)].free_copy_k = pv.good_k;
                mixed[static_cast<size_t>(i)].free_copy_expected = pv.useful_exp;
                auto& fc = previews[static_cast<size_t>(i)];
                fc.eligible = true;
                fc.room = pv.good_k;
                fc.tokens.assign(d.token, d.token + pv.good_k);
                fc.cum_survival.resize(static_cast<size_t>(pv.good_k));
                float cum = 1.0f;
                for (int j = 0; j < pv.good_k; ++j) { cum *= d.p[j]; fc.cum_survival[static_cast<size_t>(j)] = cum; }
            }
        }
        HysteresisState hyst{};
        const auto p_mix = plan(mixed.data(), 16, lim, cost, hyst, 0ULL);
        assert(p_mix.chosen_n <= 8);
        std::vector<FrontCopyDecision> decs;
        const auto sum_mix = ds41::staged_swa::materialize_unselected_copy_previews(
            previews, p_mix.slot_k, 192, ds41::edit_copy::kMinCopyK, ds41::edit_copy::kRowWorth, 0ULL, decs);
        assert(sum_mix.winners == 8);
        int used_rows = 16;
        for (int i = 0; i < 16; ++i) {
            assert(p_mix.slot_k[static_cast<size_t>(i)] == 0 || !decs[static_cast<size_t>(i)].bypass_neural);
            used_rows += decs[static_cast<size_t>(i)].bypass_neural
                ? decs[static_cast<size_t>(i)].chosen_k : p_mix.slot_k[static_cast<size_t>(i)];
            if (decs[static_cast<size_t>(i)].bypass_neural) {
                assert(decs[static_cast<size_t>(i)].chosen_k <= ds41::kv_layout::kMaxCopyK);
            }
        }
        assert(used_rows <= 192);

        // All-16 copy -> N=0 (DSpark eliminated completely!)
        std::vector<SlotInput> all16(16);
        std::vector<FrontCopyCandidate> prev16(16);
        for (int i = 0; i < 16; ++i) {
            all16[static_cast<size_t>(i)] = make_slot(0.80f, 7);
            const Draft d = make_copy_preview(10, 0.99f);
            const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, false);
            assert(pv.eligible);
            all16[static_cast<size_t>(i)].free_copy_k = pv.good_k;
            all16[static_cast<size_t>(i)].free_copy_expected = pv.useful_exp;
            prev16[static_cast<size_t>(i)].eligible = true;
            prev16[static_cast<size_t>(i)].room = pv.good_k;
            prev16[static_cast<size_t>(i)].tokens.assign(d.token, d.token + pv.good_k);
            prev16[static_cast<size_t>(i)].cum_survival.resize(static_cast<size_t>(pv.good_k));
            float cum = 1.0f;
            for (int j = 0; j < pv.good_k; ++j) { cum *= d.p[j]; prev16[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)] = cum; }
        }
        HysteresisState hyst16{};
        const auto p_all16 = plan(all16.data(), 16, lim, cost, hyst16, 0ULL);
        assert(p_all16.chosen_n == 0);
        const auto sum16 = ds41::staged_swa::materialize_unselected_copy_previews(
            prev16, p_all16.slot_k, 192, ds41::edit_copy::kMinCopyK, ds41::edit_copy::kRowWorth, 0ULL, decs);
        assert(sum16.all_slots_bypass && sum16.winners == 16 && sum16.total_copy_rows == 160);
    }

    // 2. False-positive / weak copy rejection: shaky p=[0.60, 0.90] MUST fail ordinary preview filter!
    {
        Draft weak{};
        weak.n = 2;
        weak.token[0] = 42; weak.p[0] = 0.60f;
        weak.token[1] = 43; weak.p[1] = 0.90f; // cum = [0.60, 0.54], margin = 0.14 <= 0.20
        const auto pv_weak = ds41::edit_copy::evaluate_zero_neural_copy(weak, /*long_enabled=*/false);
        assert(!pv_weak.eligible);
    }

    // 3. C=64 and C=128 Active-128 wide waves (verify_limit=512):
    //    - C=128 with 64 copy + 64 neural -> eliminates at least one 64-slot DSpark tile (N <= 64).
    //    - C=128 all-copy -> N=0 (both 64-slot DSpark tiles eliminated!), M=512 with 128 x K=3 copies.
    //    - C=128 with 50 copy + 78 high-alpha neural -> exact num_neural_no_copy=78 candidate available.
    {
        auto cost = ds41::profiled_budget::CostTable{};
        cost.allow_wide_rows = true;
        PlanLimits lim{};
        lim.max_verify_rows = 512;
        lim.max_body_rows   = 1024;
        lim.max_draft_k     = 7;
        lim.configured_c16_blk = 3;
        lim.allow_b3 = true;
        lim.allow_b5 = true;
        lim.allow_b7 = true;
        lim.mean_ctx = 4096.0f;

        // C=64 mixed (32 copy + 32 neural)
        std::vector<SlotInput> c64(64);
        std::vector<FrontCopyCandidate> p64(64);
        for (int i = 0; i < 64; ++i) {
            c64[static_cast<size_t>(i)] = make_slot(0.82f, 7);
            if (i < 32) {
                const Draft d = make_copy_preview(6, 0.99f);
                const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, false);
                assert(pv.eligible);
                c64[static_cast<size_t>(i)].free_copy_k = pv.good_k;
                c64[static_cast<size_t>(i)].free_copy_expected = pv.useful_exp;
                p64[static_cast<size_t>(i)].eligible = true;
                p64[static_cast<size_t>(i)].room = pv.good_k;
                p64[static_cast<size_t>(i)].tokens.assign(d.token, d.token + pv.good_k);
                p64[static_cast<size_t>(i)].cum_survival.resize(static_cast<size_t>(pv.good_k));
                float cum = 1.0f;
                for (int j = 0; j < pv.good_k; ++j) { cum *= d.p[j]; p64[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)] = cum; }
            }
        }
        HysteresisState h64{};
        const auto pl64 = plan(c64.data(), 64, lim, cost, h64, 0ULL);
        assert(pl64.chosen_n <= 32);
        std::vector<FrontCopyDecision> dec64;
        const auto sm64 = ds41::staged_swa::materialize_unselected_copy_previews(
            p64, pl64.slot_k, 512, 2, 0.5f, 0ULL, dec64);
        assert(sm64.winners == 32);

        // C=128 mixed (64 copy + 64 neural) -> N <= 64 (eliminates 2nd DSpark tile!)
        std::vector<SlotInput> c128_mix(128);
        std::vector<FrontCopyCandidate> p128_mix(128);
        for (int i = 0; i < 128; ++i) {
            c128_mix[static_cast<size_t>(i)] = make_slot(0.82f, 7);
            if (i < 64) {
                const Draft d = make_copy_preview(4, 0.99f);
                const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, false);
                c128_mix[static_cast<size_t>(i)].free_copy_k = pv.good_k;
                c128_mix[static_cast<size_t>(i)].free_copy_expected = pv.useful_exp;
                p128_mix[static_cast<size_t>(i)].eligible = true;
                p128_mix[static_cast<size_t>(i)].room = pv.good_k;
                p128_mix[static_cast<size_t>(i)].tokens.assign(d.token, d.token + pv.good_k);
                p128_mix[static_cast<size_t>(i)].cum_survival.resize(static_cast<size_t>(pv.good_k));
                float cum = 1.0f;
                for (int j = 0; j < pv.good_k; ++j) { cum *= d.p[j]; p128_mix[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)] = cum; }
            }
        }
        HysteresisState h128m{};
        const auto pl128m = plan(c128_mix.data(), 128, lim, cost, h128m, 0ULL);
        assert(pl128m.chosen_n <= 64);
        std::vector<FrontCopyDecision> dec128m;
        const auto sm128m = ds41::staged_swa::materialize_unselected_copy_previews(
            p128_mix, pl128m.slot_k, 512, 2, 0.5f, 0ULL, dec128m);
        assert(sm128m.winners == 64);
        int rows128m = 128;
        for (int i = 0; i < 128; ++i) {
            rows128m += dec128m[static_cast<size_t>(i)].bypass_neural
                ? dec128m[static_cast<size_t>(i)].chosen_k : pl128m.slot_k[static_cast<size_t>(i)];
        }
        assert(rows128m <= 512);

        // C=128 all-copy -> N=0 (BOTH 64-slot DSpark tiles eliminated!), 128 x K=3 = 384 copy rows, M=512!
        std::vector<SlotInput> c128_all(128);
        std::vector<FrontCopyCandidate> p128_all(128);
        for (int i = 0; i < 128; ++i) {
            c128_all[static_cast<size_t>(i)] = make_slot(0.82f, 7);
            const Draft d = make_copy_preview(10, 0.99f);
            const auto pv = ds41::edit_copy::evaluate_zero_neural_copy(d, false);
            c128_all[static_cast<size_t>(i)].free_copy_k = pv.good_k;
            c128_all[static_cast<size_t>(i)].free_copy_expected = pv.useful_exp;
            p128_all[static_cast<size_t>(i)].eligible = true;
            p128_all[static_cast<size_t>(i)].room = pv.good_k;
            p128_all[static_cast<size_t>(i)].tokens.assign(d.token, d.token + pv.good_k);
            p128_all[static_cast<size_t>(i)].cum_survival.resize(static_cast<size_t>(pv.good_k));
            float cum = 1.0f;
            for (int j = 0; j < pv.good_k; ++j) { cum *= d.p[j]; p128_all[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)] = cum; }
        }
        HysteresisState h128a{};
        const auto pl128a = plan(c128_all.data(), 128, lim, cost, h128a, 0ULL);
        assert(pl128a.chosen_n == 0);
        std::vector<FrontCopyDecision> dec128a;
        const auto sm128a = ds41::staged_swa::materialize_unselected_copy_previews(
            p128_all, pl128a.slot_k, 512, 2, 0.5f, 0ULL, dec128a);
        assert(sm128a.all_slots_bypass && sm128a.winners == 128 && sm128a.total_copy_rows == 384);
    }
    std::printf("  ordinary copy preview C=16/C=64/C=128 tile elimination & coherence: OK\n");
}

void test_post_pruning_cost_consistency_and_physical_b2() {
    using namespace ds41::plan_before_draft;
    auto cost = ds41::profiled_budget::CostTable{};
    cost.allow_wide_rows = true;

    // 1. Post-pruning cost consistency: when greedy row pruning leaves actual_n < cand_n or
    //    actual_max_k < cand_blk, step_ms and expected_tps MUST match the realized body_rows_d.
    {
        PlanLimits lim{};
        lim.max_verify_rows    = 96;
        lim.max_body_rows      = 512;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.allow_b2           = true;
        lim.allow_b3           = true;
        lim.allow_b5           = true;
        lim.allow_b7           = true;
        lim.mean_ctx           = 4096.0f;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;

        // 40 slots, 12 easy (p=0.95), 28 weak (p=0.15), tight verify_rows=96 so many candidate
        // subsets get pruned below cand_n or cand_blk.
        std::vector<SlotInput> slots(40);
        for (int i = 0; i < 40; ++i) {
            slots[static_cast<size_t>(i)] = make_slot(i < 12 ? 0.95f : 0.15f, 7);
        }
        HysteresisState h{};
        const auto pl = plan(slots.data(), 40, lim, cost, h, 0u);
        int actual_n = 0, actual_max_k = 0;
        for (int k : pl.slot_k) {
            if (k > 0) {
                ++actual_n;
                actual_max_k = std::max(actual_max_k, k);
            }
        }
        assert(actual_n == pl.chosen_n);
        int primary_blk = 0;
        const int ref_body = (actual_n > 0)
            ? tiled_dspark_body_rows(actual_n, actual_max_k, false, lim.configured_c16_blk,
                                     lim.max_body_rows, false, &primary_blk, pl.physical_blk_override)
            : 0;
        assert(pl.body_rows_d == ref_body);
        assert(pl.actual_body_blk == (actual_n > 0 ? primary_blk : 0));
        const float ref_ms = modeled_step_ms_for_body(pl.body_rows_d, pl.chosen_m, 40, lim.mean_ctx, cost);
        assert(std::fabs(pl.step_ms - ref_ms) <= 1e-4f);
        assert(std::fabs(pl.expected_tps - (pl.expected_tokens / ref_ms) * 1000.0f) <= 1e-2f);
    }

    // 2. Genuine physical b=2 under configured_c16_blk=3, allow_b2=true at B=64 (p=0.70) and B=128 prose (p=0.65).
    for (const auto& tc : std::array<std::pair<int, float>, 2>{{{64, 0.70f}, {128, 0.65f}}}) {
        const int B = tc.first;
        const float p = tc.second;
        PlanLimits lim{};
        lim.max_verify_rows    = (B <= 64) ? 192 : 512;
        lim.max_body_rows      = 1024;
        lim.max_draft_k        = 7;
        lim.configured_c16_blk = 3;
        lim.allow_b2           = true;
        lim.allow_b3           = true;
        lim.allow_b5           = true;
        lim.allow_b7           = true;
        lim.mean_ctx           = 4096.0f;
        lim.switch_margin      = 0.0f;
        lim.hysteresis_steps   = 1;

        std::vector<SlotInput> prose(static_cast<size_t>(B), make_slot(p, 7));
        HysteresisState h{};
        const auto pl = plan(prose.data(), B, lim, cost, h, 0u);
        assert(pl.physical_blk_override == 2);
        assert(pl.actual_body_blk == 2);
        assert(pl.body_rows_d == pl.chosen_n * 2);
        const float ref_ms = modeled_step_ms_for_body(pl.body_rows_d, pl.chosen_m, B, lim.mean_ctx, cost);
        assert(std::fabs(pl.step_ms - ref_ms) <= 1e-4f);
    }

    // 3. Closed-loop N=0 recovery probe in plan(): hard prose -> easy code at B=64 recovers cleanly.
    {
        PooledPrior pooled{};
        std::vector<SlotSurvivalPrior> priors(64);
        HysteresisState h{};
        PlanLimits lim{};
        lim.max_verify_rows = 192; lim.max_body_rows = 512; lim.max_draft_k = 7;
        lim.configured_c16_blk = 3; lim.allow_b2 = true; lim.allow_b3 = true;
        lim.allow_b5 = true; lim.allow_b7 = true; lim.mean_ctx = 4096.0f;
        std::mt19937 rng(0x50424432u);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        int late_draft = 0;
        for (int step = 0; step < 120; ++step) {
            const float p_true = (step < 45) ? 0.40f : 0.92f;
            std::vector<SlotInput> in(64);
            for (int i = 0; i < 64; ++i) {
                in[static_cast<size_t>(i)].allow_neural = true;
                in[static_cast<size_t>(i)].max_k = 7;
                in[static_cast<size_t>(i)].finish_weight = 1.0f;
                in[static_cast<size_t>(i)].fairness_bonus = priors[static_cast<size_t>(i)].fairness_bonus();
                in[static_cast<size_t>(i)].skipped_steps = priors[static_cast<size_t>(i)].skipped_steps;
                priors[static_cast<size_t>(i)].fill_joint_survival(in[static_cast<size_t>(i)].joint_surv, pooled);
            }
            const auto pl = plan(in.data(), 64, lim, cost, h, static_cast<uint64_t>(step));
            if (step >= 75 && pl.chosen_n > 0) ++late_draft;
            for (int i = 0; i < 64; ++i) {
                const int k = pl.slot_k[static_cast<size_t>(i)];
                if (k > 0) {
                    int acc = 0;
                    while (acc < k && u(rng) < p_true) ++acc;
                    priors[static_cast<size_t>(i)].observe(k, acc);
                    pooled.observe(k, acc);
                } else {
                    priors[static_cast<size_t>(i)].note_skipped();
                }
            }
        }
        assert(late_draft >= 40);
    }

    std::printf("  post-pruning cost consistency & physical b=2 override: OK\n");
}

} // namespace

int main() {
    test_env_parser_and_default_off();
    test_right_censored_survival_priors();
    test_exhaustive_small_b_exactness();
    test_mid_conc_b17_to_31_lifts_64_clamp();
    test_heterogeneous_c16_and_c64_mixed_batches();
    test_hysteresis_and_switch_margin();
    test_fairness_anti_starvation_and_free_copy();
    test_active128_wide_caps_tile2_grid_and_free_copy_clipping();
    test_runtime_body_block_and_operator_caps();
    test_ordinary_copy_preview_c16_c64_c128_tile_elimination();
    test_post_pruning_cost_consistency_and_physical_b2();
    std::printf("PASS: test_plan_before_draft_host\n");
    return 0;
}
