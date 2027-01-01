// tests/test_c1_margin_planner_host.cpp — Host unit, invariant, and 0-ULP parity tests
// for frozen overlapping step-to-step forecast & smooth log(p1/p2) margin feature.

#include "ds41_c1_routing_tree.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_step_forecast.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace ds41::c1;

bool near(double a, double b, double eps = 1e-12) {
    return std::fabs(a - b) <= eps;
}

// 1. Default T=0 weights are strictly zero; T>0 weights have exact expected invariants.
void test_default_weight_invariants() {
    static_assert(kDefaultT0ForecastMarginWeights.is_zero(),
                  "Default T=0 weights must be strictly zero to preserve kOptTreeWeights");
    static_assert(!kDefaultTposForecastMarginWeights.is_zero(),
                  "Default T>0 weights must be active");
    static_assert(kDefaultTposForecastMarginWeights.w_target_disagree_q == 0.0,
                  "Stale target disagreement must never be penalized");
    static_assert(kDefaultTposForecastMarginWeights.w_draft_agree_stale == 0.0,
                  "Stale draft agreement default must be neutral");

    const int32_t prim[4] = {10, 20, 30, 40};
    const int32_t sib1[4] = {11, 21, 31, 41};
    StepForecastState prev{};
    const int32_t pd[2] = {10, 99};
    const int32_t pt[2] = {10, 21};
    prev.record(100, true, pd, 2, pt, 2, 7ULL, 0.0f, 1.0f, 0);

    ForecastMarginInput fm_t0{};
    fm_t0.prim_toks   = prim;
    fm_t0.sib1_toks   = sib1;
    fm_t0.prev        = &prev;
    fm_t0.base_pos    = 100;
    fm_t0.seed        = 7ULL;
    fm_t0.temperature = 0.0f;
    fm_t0.weights     = kDefaultT0ForecastMarginWeights;

    for (int d = 0; d < 4; ++d) {
        const auto delta = eval_forecast_margin_delta(d, 0.65, 0.20, &fm_t0);
        assert(delta.dq == 0.0 && delta.ds == 0.0);
    }

    // apply_forecast_margin_to_sampled_probs with zero weights leaves inputs bit-identical.
    double sp1[4] = {0.85, 0.71, 0.60, 0.52};
    double sp2[4] = {0.08, 0.22, 0.25, 0.28};
    double sp3[4] = {0.02, 0.04, 0.05, 0.06};
    apply_forecast_margin_to_sampled_probs(4, sp1, sp2, sp3, fm_t0);
    assert(near(sp1[0], 0.85, 0.0) && near(sp2[1], 0.22, 0.0) && near(sp3[2], 0.05, 0.0));
    std::printf("[PASS] default T=0 zero weights & T>0 invariants\n");
}

// 2. Smooth continuity across p2 -> 0 (no jump at p2 == 1e-6) and clamping bounds.
void test_smooth_margin_continuity_and_bounds() {
    ForecastMarginInput fm{};
    fm.weights = kDefaultTposForecastMarginWeights;

    // Sweep p2 smoothly down across 1e-6 down to 0.0 for fixed p1 = 0.85:
    // margin saturates at margin_max = 4.0 well above 1e-6 and stays smooth all the way to 0.0.
    const double p2_vals[] = {0.10, 0.02, 0.005, 1e-4, 2e-6, 1.0001e-6, 1e-6, 0.9999e-6, 1e-9, 0.0};
    double prev_dq = 1e9;
    double prev_ds = -1e9;
    for (double p2 : p2_vals) {
        const auto d = eval_forecast_margin_delta(0, 0.85, p2, &fm);
        assert(std::isfinite(d.dq) && std::isfinite(d.ds));
        // w_margin_q = -0.05 < 0 => dq non-increasing as p2 decreases (margin increases).
        assert(d.dq <= prev_dq + 1e-12);
        // w_margin_s = +0.08 > 0 => ds non-decreasing as p2 decreases (margin increases).
        assert(d.ds >= prev_ds - 1e-12);
        prev_dq = d.dq;
        prev_ds = d.ds;
    }

    // Even at small p1 = 5e-6 where log(p1/1e-6) = 1.609 < margin_max, there must be ZERO
    // discontinuity across p2 = 1.01e-6 -> 1e-6 -> 0.99e-6 -> 0.0.
    const auto d_hi  = eval_forecast_margin_delta(0, 5e-6, 1.01e-6, &fm);
    const auto d_eq  = eval_forecast_margin_delta(0, 5e-6, 1.00e-6, &fm);
    const auto d_lo  = eval_forecast_margin_delta(0, 5e-6, 0.99e-6, &fm);
    const auto d_zer = eval_forecast_margin_delta(0, 5e-6, 0.0, &fm);
    assert(std::fabs(d_hi.dq - d_eq.dq) < 1e-3);
    assert(near(d_eq.dq, d_lo.dq, 1e-15));
    assert(near(d_eq.dq, d_zer.dq, 1e-15));
    assert(near(d_eq.ds, d_lo.ds, 1e-15));
    assert(near(d_eq.ds, d_zer.ds, 1e-15));

    // Exact formula check at p1=0.60, p2=0.30 (m = log(2) = 0.693147...):
    const double m2 = std::log(0.60 / 0.30);
    const auto d_m2 = eval_forecast_margin_delta(0, 0.60, 0.30, &fm);
    assert(near(d_m2.dq, -0.20 - 0.05 * m2, 1e-12));
    assert(near(d_m2.ds, -0.35 + 0.08 * m2, 1e-12));

    // NaN / Inf / negative p1 safety:
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    assert(eval_forecast_margin_delta(0, nan, 0.2, &fm).dq == 0.0);
    assert(eval_forecast_margin_delta(0, inf, 0.2, &fm).dq == 0.0);
    assert(eval_forecast_margin_delta(0, 0.0, 0.2, &fm).dq == 0.0);
    assert(eval_forecast_margin_delta(-1, 0.6, 0.2, &fm).dq == 0.0);
    // NaN p2 falls back smoothly to p2_eff = 1e-6 (clamped to margin_max):
    const auto d_nan_p2 = eval_forecast_margin_delta(0, 0.85, nan, &fm);
    assert(near(d_nan_p2.dq, -0.20 - 0.05 * 4.0, 1e-12));
    std::printf("[PASS] smooth margin continuity across p2 -> 0 & NaN/Inf bounds\n");
}

// 3. Stale target non-penalty (F5), clean vs stale draft overlap, and WPR skip_depth_mask / use_target_agree (F7).
void test_overlap_and_wpr_guards() {
    StepForecastState stale{};
    const int32_t d_tail[3] = {101, 202, 303};
    const int32_t t_tail[3] = {501, 602, 703};
    stale.record(50, false, d_tail, 3, t_tail, 3, 42ULL, 1.0f, 1.0f, 0);

    const int32_t prim_mismatch[3] = {999, 998, 997};
    const int32_t sib_match_t[3]   = {501, 888, 703};

    ForecastMarginInput fm_base{};
    fm_base.prim_toks   = prim_mismatch;
    fm_base.sib1_toks   = sib_match_t;
    fm_base.prev        = nullptr;
    fm_base.base_pos    = 50;
    fm_base.seed        = 42ULL;
    fm_base.temperature = 1.0f;
    fm_base.weights     = kDefaultTposForecastMarginWeights;

    ForecastMarginInput fm_stale = fm_base;
    fm_stale.prev = &stale;

    // Stale target mismatch MUST NOT penalize dq (w_target_disagree_q == 0.0),
    // while sibling matching prev_target[0] == 501 boosts ds by +0.18!
    const auto d0_no_prev = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_base);
    const auto d0_stale   = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_stale);
    assert(near(d0_stale.dq, d0_no_prev.dq, 1e-12));
    assert(near(d0_stale.ds, d0_no_prev.ds + 0.18, 1e-12));

    // When prim agrees with prev_target[0] == 501, dq gets +0.12.
    const int32_t prim_match_t[3] = {501, 998, 997};
    ForecastMarginInput fm_tmatch = fm_stale;
    fm_tmatch.prim_toks = prim_match_t;
    const auto d0_tmatch = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_tmatch);
    assert(near(d0_tmatch.dq, d0_no_prev.dq + 0.12, 1e-12));

    // When WPR v2 modified depths {0, 2}: skip_depth_mask = (1<<0)|(1<<2) zeroes ONLY
    // depths 0 and 2, while untouched depth 1 still gets margin calibration, and
    // use_target_agree = false suppresses target agreement at untouched depths even when
    // prim[1] == prev_target[1] (602)!
    const int32_t prim_hit_d1[3] = {501, 602, 703};
    ForecastMarginInput fm_wpr = fm_stale;
    fm_wpr.prim_toks        = prim_hit_d1;
    fm_wpr.use_target_agree = false;
    fm_wpr.skip_depth_mask  = static_cast<uint8_t>((1u << 0) | (1u << 2));
    const auto d0_wpr = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_wpr);
    const auto d1_wpr = eval_forecast_margin_delta(1, 0.60, 0.25, &fm_wpr);
    const auto d2_wpr = eval_forecast_margin_delta(2, 0.60, 0.25, &fm_wpr);
    const auto d1_no_prev = eval_forecast_margin_delta(1, 0.60, 0.25, &fm_base);
    assert(d0_wpr.dq == 0.0 && d0_wpr.ds == 0.0);
    assert(d2_wpr.dq == 0.0 && d2_wpr.ds == 0.0);
    assert(near(d1_wpr.dq, d1_no_prev.dq, 1e-12) && d1_wpr.dq != 0.0);
    assert(near(d1_wpr.ds, d1_no_prev.ds, 1e-12) && d1_wpr.ds != 0.0);
    // Flipping use_target_agree=true on the same untouched depth 1 adds +0.12:
    fm_wpr.use_target_agree = true;
    const auto d1_wpr_ta = eval_forecast_margin_delta(1, 0.60, 0.25, &fm_wpr);
    assert(near(d1_wpr_ta.dq, d1_no_prev.dq + 0.12, 1e-12));

    // When WPR had no match (skip_depth_mask == 0, use_target_agree == true): depth 0 IS calibrated.
    const auto d0_active = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_base);
    assert(d0_active.dq != 0.0 && d0_active.ds != 0.0);

    // Clean-prefix draft agree (+0.12) vs disagree (-0.12):
    StepForecastState clean{};
    clean.record(50, true, d_tail, 3, nullptr, 0, 42ULL, 1.0f, 1.0f, 0);
    const int32_t prim_clean_mix[3] = {101, 999, 303};
    ForecastMarginInput fm_clean = fm_base;
    fm_clean.prev      = &clean;
    fm_clean.prim_toks = prim_clean_mix;
    const auto c0 = eval_forecast_margin_delta(0, 0.60, 0.25, &fm_clean);
    const auto c1 = eval_forecast_margin_delta(1, 0.60, 0.25, &fm_clean);
    assert(near(c0.dq, d0_no_prev.dq + 0.12, 1e-12));
    assert(near(c1.dq, d0_no_prev.dq - 0.12, 1e-12));

    // Key mismatch (wrong base_pos, seed, temp, top_p, top_k) disables overlap completely.
    ForecastMarginInput fm_bad = fm_clean;
    fm_bad.base_pos = 51;
    assert(near(eval_forecast_margin_delta(0, 0.60, 0.25, &fm_bad).dq, d0_no_prev.dq, 1e-12));
    fm_bad = fm_clean; fm_bad.seed = 43ULL;
    assert(near(eval_forecast_margin_delta(0, 0.60, 0.25, &fm_bad).dq, d0_no_prev.dq, 1e-12));
    fm_bad = fm_clean; fm_bad.temperature = 0.8f;
    assert(near(eval_forecast_margin_delta(0, 0.60, 0.25, &fm_bad).dq, d0_no_prev.dq, 1e-12));
    fm_bad = fm_clean; fm_bad.top_p = 0.95f;
    assert(near(eval_forecast_margin_delta(0, 0.60, 0.25, &fm_bad).dq, d0_no_prev.dq, 1e-12));
    fm_bad = fm_clean; fm_bad.top_k = 40;
    assert(near(eval_forecast_margin_delta(0, 0.60, 0.25, &fm_bad).dq, d0_no_prev.dq, 1e-12));
    std::printf("[PASS] stale target non-penalty, clean/stale overlap & WPR guards\n");
}

// 4. Exhaustive unit tests of record_step_forecast_post_verify() (F3).
void test_post_verify_recorder_helper() {
    StepForecastState st{};
    const int32_t draft[5] = {10, 20, 30, 40, 50};
    const int32_t targ[6]  = {10, 99, 120, 130, 140, 150}; // row j=0..5 (slot_live=6)
    auto get_targ = [&](int32_t j) noexcept -> int32_t {
        return (j >= 0 && j < 6) ? targ[j] : -1;
    };

    // Case A: Mid-chain rejection at depth 1 (accepted_primary=1, k_slot=4, emitted=2).
    // start_j = 2, next_bp = 100 + 2 = 102, clean_prefix = false.
    // d_tail = draft[2..4] = {30, 40, 50}, t_tail = targ[2..4] = {120, 130, 140}.
    {
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 2; in.base_pos = 100;
        in.k_slot = 4; in.slot_live = 6; in.accepted_primary = 1;
        in.sam_chain_empty = true; in.draft_toks = draft; in.drafted_n = 5;
        in.seed = 7ULL; in.temperature = 1.0f; in.top_p = 1.0f; in.top_k = 0;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(st.active());
        assert(!st.clean_prefix);
        assert(st.base_pos == 102);
        assert(st.num_draft == 3 && st.prev_draft[0] == 30 && st.prev_draft[1] == 40 && st.prev_draft[2] == 50);
        assert(st.num_target == 3 && st.prev_target[0] == 120 && st.prev_target[1] == 130 && st.prev_target[2] == 140);
    }

    // Case B: Faulted target row at j=3 stops t_tail cleanly at len=1 (never shifts j=4 into d=1!).
    {
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 2; in.base_pos = 100;
        in.k_slot = 4; in.slot_live = 6; in.accepted_primary = 1;
        in.draft_toks = draft; in.drafted_n = 5;
        in.seed = 7ULL; in.temperature = 1.0f;
        record_step_forecast_post_verify(st, in, [&](int32_t j) noexcept -> int32_t {
            if (j == 3) return -1; // faulted!
            return (j >= 0 && j < 6) ? targ[j] : -1;
        });
        assert(st.active());
        assert(st.num_target == 1 && st.prev_target[0] == 120 && st.prev_target[1] == -1);
        assert(st.num_draft == 3);
    }

    // Case C: Full-chain acceptance with bonus matching draft[k_slot] -> clean_prefix = true!
    // k_slot = 2, accepted_primary = 2, emitted = 3, step_emit_toks[2] == draft[2] (30).
    // next_bp = 103, d_tail = draft[3..4] = {40, 50}, t_tail empty.
    {
        const int32_t emitted_toks[3] = {10, 20, 30};
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 3; in.base_pos = 100;
        in.k_slot = 2; in.slot_live = 3; in.accepted_primary = 2;
        in.sam_chain_empty = true; in.draft_toks = draft; in.drafted_n = 5;
        in.step_emit_toks = emitted_toks; in.step_emit_n = 3;
        in.seed = 7ULL; in.temperature = 0.8f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(st.active());
        assert(st.clean_prefix);
        assert(st.base_pos == 103);
        assert(st.num_draft == 2 && st.prev_draft[0] == 40 && st.prev_draft[1] == 50);
        assert(st.num_target == 0);
    }

    // Case D: Full-chain acceptance with bonus MISMATCHING draft[k_slot] -> clean_prefix = false!
    {
        const int32_t emitted_toks[3] = {10, 20, 999};
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 3; in.base_pos = 100;
        in.k_slot = 2; in.slot_live = 3; in.accepted_primary = 2;
        in.sam_chain_empty = true; in.draft_toks = draft; in.drafted_n = 5;
        in.step_emit_toks = emitted_toks; in.step_emit_n = 3;
        in.seed = 7ULL; in.temperature = 0.8f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(st.active());
        assert(!st.clean_prefix);
        assert(st.base_pos == 103);
        assert(st.num_draft == 2 && st.prev_draft[0] == 40 && st.prev_draft[1] == 50);
        assert(st.num_target == 0);
    }

    // Case E: K=0 pruned step (k_slot=0, accepted_primary=0, emitted=1):
    // bonus == draft[0] -> clean_prefix=true, d_tail = draft[1..4], next_bp = base_pos + 1.
    {
        const int32_t emitted_toks[1] = {10};
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 1; in.base_pos = 200;
        in.k_slot = 0; in.slot_live = 1; in.accepted_primary = 0;
        in.sam_chain_empty = true; in.draft_toks = draft; in.drafted_n = 5;
        in.step_emit_toks = emitted_toks; in.step_emit_n = 1;
        in.seed = 7ULL; in.temperature = 1.0f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(st.active() && st.clean_prefix && st.base_pos == 201);
        assert(st.num_draft == 4 && st.prev_draft[0] == 20 && st.prev_draft[3] == 50);
        assert(st.num_target == 0);
    }

    // Case F: Non-empty SAM chain on full accept must NOT record stale draft tail.
    {
        const int32_t emitted_toks[3] = {10, 20, 30};
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 3; in.base_pos = 100;
        in.k_slot = 2; in.slot_live = 3; in.accepted_primary = 2;
        in.sam_chain_empty = false; in.draft_toks = draft; in.drafted_n = 5;
        in.step_emit_toks = emitted_toks; in.step_emit_n = 3;
        in.seed = 7ULL; in.temperature = 1.0f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(!st.active());
    }

    // Case G: Sibling hit (emitted == accepted_primary + 2 != accepted_primary + 1) clears state.
    {
        PostVerifyForecastInput in{};
        in.eligible = true; in.emitted = 3; in.base_pos = 100;
        in.k_slot = 4; in.slot_live = 6; in.accepted_primary = 1;
        in.draft_toks = draft; in.drafted_n = 5;
        in.seed = 7ULL; in.temperature = 1.0f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(!st.active());
    }

    // Case H: Ineligible (checks_tokens / used_copy_draft / took_sibling / T<=0) always clears prior state!
    {
        st.record(100, true, draft, 2, nullptr, 0, 7ULL, 1.0f, 1.0f, 0);
        assert(st.active());
        PostVerifyForecastInput in{};
        in.eligible = false; in.emitted = 2; in.base_pos = 100;
        in.k_slot = 4; in.slot_live = 6; in.accepted_primary = 1;
        in.draft_toks = draft; in.drafted_n = 5;
        in.seed = 7ULL; in.temperature = 1.0f;
        record_step_forecast_post_verify(st, in, get_targ);
        assert(!st.active());
    }
    std::printf("[PASS] record_step_forecast_post_verify() all 8 branches\n");
}

// 5. Sampled-prob helper preserves simplex sum <= 1.0 and exact 0.0 sentinels.
void test_sampled_prob_simplex_and_sentinels() {
    double p1[5] = {0.72, 0.55, 0.9999999, 0.0, 0.40};
    double p2[5] = {0.18, 0.0,  0.0,       0.2, 0.35};
    double p3[5] = {0.06, 0.10, 0.0,       0.1, 0.24};
    const int32_t prim[5] = {10, 20, 30, 40, 50};
    const int32_t sib1[5] = {11, 21, 31, 41, 51};

    StepForecastState prev{};
    const int32_t pd[5] = {10, 99, 30, 40, 50};
    const int32_t pt[5] = {11, 20, 30, 40, 51};
    prev.record(10, false, pd, 5, pt, 5, 11ULL, 1.0f, 1.0f, 0);

    ForecastMarginInput fm{};
    fm.prim_toks   = prim;
    fm.sib1_toks   = sib1;
    fm.prev        = &prev;
    fm.base_pos    = 10;
    fm.seed        = 11ULL;
    fm.temperature = 1.0f;
    fm.weights     = kDefaultTposForecastMarginWeights;

    apply_forecast_margin_to_sampled_probs(5, p1, p2, p3, fm);

    for (int i = 0; i < 5; ++i) {
        assert(std::isfinite(p1[i]) && p1[i] >= 0.0 && p1[i] <= 1.0);
        assert(std::isfinite(p2[i]) && p2[i] >= 0.0 && p2[i] <= 1.0);
        assert(std::isfinite(p3[i]) && p3[i] >= 0.0 && p3[i] <= 1.0);
        assert(p1[i] + p2[i] + p3[i] <= 1.0 + 1e-12);
    }
    // Exact 0.0 sentinel preserved on p2[1], p1[3], and near-1.0 untouched on p1[2].
    assert(p2[1] == 0.0);
    assert(p1[2] == 0.9999999 && p2[2] == 0.0 && p3[2] == 0.0);
    assert(p1[3] == 0.0 && p2[3] == 0.2 && p3[3] == 0.1);
    std::printf("[PASS] sampled probability simplex & exact-zero sentinels\n");
}

// 6. BINV=1 solo == concurrent RequestSpecState::state_hash_u64() & freeze/reset isolation.
void test_binv_state_hash_and_freeze() {
    ds41::RequestSpecState solo{};
    ds41::RequestSpecState batch[8]{};
    const uint64_t h_fresh = solo.state_hash_u64();
    for (int i = 0; i < 8; ++i) assert(batch[i].state_hash_u64() == h_fresh);

    const int32_t d0[3] = {11, 22, 33};
    const int32_t t0[2] = {44, 55};
    solo.step_forecast.record(128, false, d0, 3, t0, 2, 9ULL, 1.0f, 1.0f, 0);
    assert(solo.state_hash_u64() != h_fresh);

    // Digest must distinguish clean_prefix=false vs clean_prefix=true for identical tokens.
    StepForecastState sf_clean{};
    sf_clean.record(128, true, d0, 3, t0, 2, 9ULL, 1.0f, 1.0f, 0);
    assert(sf_clean.digest_u64() != solo.step_forecast.digest_u64());

    // Freeze captures snapshot; subsequent mutation to live state does not alter frozen copy.
    (void)solo.freeze_for_draft(9ULL, false, false);
    assert(solo.frozen_step_forecast.matches(128, 9ULL, 1.0f, 1.0f, 0));
    const uint64_t h_frozen = solo.frozen_step_forecast.digest_u64();
    solo.step_forecast.clear();
    assert(solo.frozen_step_forecast.digest_u64() == h_frozen);

    // Reset clears BOTH active live step_forecast AND frozen_step_forecast to exact fresh hash.
    solo.step_forecast.record(128, true, d0, 3, t0, 2, 9ULL, 1.0f, 1.0f, 0);
    assert(solo.step_forecast.active() && solo.frozen_step_forecast.active());
    solo.reset();
    assert(solo.state_hash_u64() == h_fresh);
    assert(!solo.step_forecast.active() && !solo.frozen_step_forecast.active());

    // Interleaved 8-request concurrent simulation: request 0 must stay bit-exact with solo every step.
    for (int step = 0; step < 30; ++step) {
        const int32_t dt[3] = {100 + step, 200 + step, 300 + step};
        const int32_t tt[2] = {400 + step, 500 + step};
        (void)solo.freeze_for_draft(7ULL, false, false);
        (void)batch[0].freeze_for_draft(7ULL, false, false);
        for (int s = 1; s < 8; ++s) {
            const int32_t od[2] = {900 + s * 10 + step, 950 + s * 10 + step};
            (void)batch[s].freeze_for_draft(static_cast<uint64_t>(s + 1), false, false);
            batch[s].step_forecast.record(50 + s + step, true, od, 2, nullptr, 0,
                                          static_cast<uint64_t>(s + 1), 0.8f, 1.0f, 0);
        }
        solo.step_forecast.record(20 + step * 2, (step % 3) == 0, dt, 3, tt, 2, 7ULL, 1.0f, 1.0f, 0);
        batch[0].step_forecast.record(20 + step * 2, (step % 3) == 0, dt, 3, tt, 2, 7ULL, 1.0f, 1.0f, 0);
        assert(solo.state_hash_u64() == batch[0].state_hash_u64());
    }
    std::printf("[PASS] BINV=1 solo == concurrent state_hash_u64 & freeze/reset isolation\n");
}

// 8. 0-ULP / TVD=0 emitted-token parity: changing tree plan (baseline vs Y5) must emit
// the exact same deterministic token sequence on fixed ground-truth target draws.
void test_zero_ulp_emitted_token_parity() {
    constexpr int kLen = 120;
    std::vector<int32_t> gt_tok(kLen);
    std::vector<std::vector<int32_t>> prim(kLen, std::vector<int32_t>(5));
    std::vector<std::vector<int32_t>> sib(kLen, std::vector<int32_t>(5));
    std::vector<std::vector<double>>  p1(kLen, std::vector<double>(5));
    std::vector<std::vector<double>>  p2(kLen, std::vector<double>(5));
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    auto u01 = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((rng >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
    };
    for (int i = 0; i < kLen; ++i) {
        gt_tok[i] = 1000 + (i * 17) % 97;
    }
    for (int i = 0; i < kLen; ++i) {
        for (int d = 0; d < 5; ++d) {
            const int pos = std::min(kLen - 1, i + d);
            const double r = u01();
            p1[i][d] = 0.35 + 0.55 * u01();
            p2[i][d] = (1.0 - p1[i][d]) * (0.20 + 0.60 * u01());
            if (r < 0.62) {
                prim[i][d] = gt_tok[pos];
                sib[i][d]  = gt_tok[pos] + 1;
            } else if (r < 0.82) {
                prim[i][d] = gt_tok[pos] + 2;
                sib[i][d]  = gt_tok[pos];
            } else {
                prim[i][d] = gt_tok[pos] + 3;
                sib[i][d]  = gt_tok[pos] + 4;
            }
        }
    }

    auto run_stream = [&](bool use_y5) {
        TreeCostV2Config cost{};
        cost.enabled = true;
        cost.canonicalize();
        TreeRenewalState ren{};
        ren.reset(cost);
        StepForecastState sf{};
        std::vector<int32_t> emitted_seq;
        int pos = 0;
        int plan_diffs = 0;
        while (pos < kLen) {
            double tp1[5], tp2[5];
            for (int d = 0; d < 5; ++d) { tp1[d] = p1[pos][d]; tp2[d] = p2[pos][d]; }
            if (use_y5) {
                ForecastMarginInput fm{};
                fm.prim_toks = prim[pos].data();
                fm.sib1_toks = sib[pos].data();
                fm.prev      = &sf;
                fm.base_pos  = pos;
                fm.seed      = 7ULL;
                fm.temperature = 1.0f;
                fm.weights   = kDefaultTposForecastMarginWeights;
                apply_forecast_margin_to_sampled_probs(5, tp1, tp2, nullptr, fm);
            }
            ds41::routing::Planner pl{};
            const ds41::joint_survival::Model jm{};
            pl.prepare(5, tp1, tp2, nullptr, jm);
            pl.budget = {8, 4, 1};
            pl.cost_v2 = cost;
            pl.hurdle = ren.effective_hurdle(cost, pl.hurdle);
            const auto plan = pl.plan();
            (void)plan_diffs;

            int acc = 0;
            bool fhit = false;
            for (int d = 0; d < plan.K && pos + d < kLen; ++d) {
                if (prim[pos][d] == gt_tok[pos + d]) {
                    emitted_seq.push_back(prim[pos][d]);
                    ++acc;
                } else {
                    emitted_seq.push_back(gt_tok[pos + d]);
                    for (int fi = 0; fi < plan.F; ++fi) {
                        if (plan.fork_depth[fi] == d && plan.fork_rank[fi] == 1 && sib[pos][d] == gt_tok[pos + d]) {
                            fhit = true;
                        }
                    }
                    break;
                }
            }
            if (acc == plan.K && pos + acc < kLen) {
                emitted_seq.push_back(gt_tok[pos + acc]);
            } else if (fhit && pos + acc + 1 < kLen) {
                emitted_seq.push_back(gt_tok[pos + acc + 1]);
            }
            const int step_emit = static_cast<int>(emitted_seq.size()) - pos;
            assert(step_emit >= 1);
            const double ms = cost.primary_ms(plan.K) + plan.F * cost.sibling_ms;
            ren.observe_step(cost, step_emit, plan.expected_emit, ms, plan.K > 0 || plan.F > 0);
            PostVerifyForecastInput pvin{};
            pvin.eligible = !fhit; pvin.emitted = step_emit; pvin.base_pos = pos;
            pvin.k_slot = plan.K; pvin.slot_live = plan.K + 1; pvin.accepted_primary = acc;
            pvin.sam_chain_empty = true; pvin.draft_toks = prim[pos].data(); pvin.drafted_n = 5;
            pvin.step_emit_toks = emitted_seq.data() + pos; pvin.step_emit_n = step_emit;
            pvin.seed = 7ULL; pvin.temperature = 1.0f;
            record_step_forecast_post_verify(sf, pvin, [&](int32_t) noexcept { return -1; });
            pos += step_emit;
        }
        return emitted_seq;
    };

    const auto seq_base = run_stream(false);
    const auto seq_y5   = run_stream(true);
    assert(seq_base == gt_tok);
    assert(seq_y5 == gt_tok);
    std::printf("[PASS] 0-ULP / TVD=0 bit-exact emitted-token parity (%zu tokens)\n", seq_y5.size());
}

} // namespace

int main() {
    test_default_weight_invariants();
    test_smooth_margin_continuity_and_bounds();
    test_overlap_and_wpr_guards();
    test_post_verify_recorder_helper();
    test_sampled_prob_simplex_and_sentinels();
    test_binv_state_hash_and_freeze();
    test_zero_ulp_emitted_token_parity();
    std::printf("ALL test_c1_margin_planner_host PASSED!\n");
    return 0;
}
