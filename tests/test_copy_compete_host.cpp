// tests/test_copy_compete_host.cpp — Host + ASan/UBSan verification for
// DS41_COPY_COMPETE (include/ds41_copy_compete.hpp): pure front-of-step &
// post-neural copy candidate competition (0-ULP / TVD=0 / BINV=1).
#include "ds41_copy_compete.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_spec.hpp"
#include "edit_copy_toy.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ds41::copy_compete;

void test_env_parser_and_default_off() {
    ::unsetenv("DS41_COPY_COMPETE");
    assert(!enabled_from_env());
    assert(!parse_enabled(nullptr));
    assert(!parse_enabled(""));
    assert(!parse_enabled("0"));
    assert(parse_enabled("1"));
    assert(!parse_enabled("2"));
    assert(!parse_enabled("on"));
    assert(!parse_enabled("1 "));
    assert(value_recognised(nullptr));
    assert(value_recognised(""));
    assert(value_recognised("0"));
    assert(value_recognised("1"));
    assert(!value_recognised("2"));
    assert(!value_recognised("true"));

    ::setenv("DS41_COPY_COMPETE", "0", 1);
    assert(!enabled_from_env());
    ::setenv("DS41_COPY_COMPETE", "1", 1);
    assert(enabled_from_env());
    ::unsetenv("DS41_COPY_COMPETE");
    assert(!enabled_from_env());
}

void test_short_edit_copy_vs_long_pld() {
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const double neural_rate = 0.105; // ~105 tok/s
    const double draft_saved = ds41::edit_copy::drafter_ms(4, 5); // 3.35 ms

    // Short 2-token EditCopy hit (legacy first-hit-wins stops here!)
    ds41::edit_copy::Draft ec_draft{};
    ec_draft.n = 2;
    ec_draft.token[0] = 101; ec_draft.p[0] = 0.95f;
    ec_draft.token[1] = 102; ec_draft.p[1] = 0.95f;

    // Long 12-token PLD hit with strong match_len = 24
    int32_t pld_toks[12];
    for (int i = 0; i < 12; ++i) pld_toks[i] = 200 + i;
    ds41::c1::CensoredSurvivalWindow pld_surv{};
    for (int s = 0; s < 6; ++s) pld_surv.observe(8, 8);

    Candidate cands[2];
    populate_edit_copy(cands[0], ec_draft, 15, /*long_snappable=*/false, ds41::edit_copy::kFrontMargin, 1u);
    populate_pld(cands[1], pld_toks, 12, /*match_len=*/24, pld_surv, /*temp=*/0.0f,
                 /*min_len=*/2, /*long_snappable=*/false, ds41::edit_copy::kFrontMargin, 2u);

    auto step_ms = [&](int k) {
        return ds41::staged_swa::long_copy_step_ms(cost, k, 0.0, draft_saved);
    };

    // Confirm legacy EditCopy alone would have fired (net > 0 -> legacy stopped at k=2)
    const auto ec_only = plan_front_competition(&cands[0], 1, neural_rate, step_ms);
    assert(ec_only.winner_idx == 0 && ec_only.winner_source == Source::EditCopy && ec_only.chosen_k == 2);

    // Competition across both picks the 12-token PLD with far higher net value!
    const auto both = plan_front_competition(cands, 2, neural_rate, step_ms);
    assert(both.winner_idx == 1);
    assert(both.winner_source == Source::PLD);
    assert(both.chosen_k == 12);
    assert(both.winner_net_tokens > ec_only.winner_net_tokens + 2.0);
    assert(both.candidates_eligible == 2 && both.candidates_evaluated == 2 && both.duplicates_deduped == 0);
}

void test_pld_miss_does_not_suppress_legacy_and_tage() {
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const double neural_rate = 0.120;
    const double draft_saved = ds41::edit_copy::drafter_ms(4, 5);
    auto step_ms = [&](int k) { return std::max(5.0, cost.primary_ms(k) - draft_saved); };

    // PLD missed (empty/ineligible); LegacyCopy and TAGE still enter and compete cleanly!
    Candidate cands[3];
    ds41::c1::CensoredSurvivalWindow pld_surv{};
    populate_pld(cands[0], nullptr, 0, 0, pld_surv, 0.0f);
    assert(!cands[0].eligible);

    int32_t leg_toks[4] = {301, 302, 303, 304};
    ds41::AdaptiveWideCopyPolicy wide_pol;
    for (int i = 0; i < 4; ++i) wide_pol.observe_wide(4, 4);
    populate_from_survival_fn(cands[1], Source::LegacyCopy, leg_toks, 4, 8, 2,
                              ds41::edit_copy::kFrontMargin, 3u, false,
                              [&](int d) { return wide_pol.blended_survival(d, 1024); });

    int32_t tage_toks[6] = {401, 402, 403, 404, 405, 406};
    float   tage_conf[6] = {0.96f, 0.96f, 0.96f, 0.96f, 0.96f, 0.96f};
    populate_per_pos_prob(cands[2], Source::TageRas, tage_toks, tage_conf, 6, 13, 2,
                          ds41::edit_copy::kFrontMargin, 5u, false);

    // Both LegacyCopy and TAGE are eligible despite PLD miss; stronger 6-token TAGE wins!
    const auto dec = plan_front_competition(cands, 3, neural_rate, step_ms);
    assert(dec.candidates_eligible == 2);
    assert(dec.winner_idx == 2 && dec.winner_source == Source::TageRas && dec.chosen_k == 6);

    // If TAGE is ineligible, LegacyCopy wins cleanly (never suppressed by PLD miss!)
    cands[2].eligible = false;
    const auto dec_leg = plan_front_competition(cands, 3, neural_rate, step_ms);
    assert(dec_leg.winner_idx == 1 && dec_leg.winner_source == Source::LegacyCopy && dec_leg.chosen_k == 4);
}

void test_dedup_and_incumbent_tie_breaking() {
    const double neural_rate = 0.10;
    auto linear_ms = [](int k) { return 18.0 + 2.0 * static_cast<double>(k); };

    // 1. Identical prefix & identical survival -> deduplicated, lower incumbent_rank wins
    int32_t same_toks[5] = {10, 20, 30, 40, 50};
    Candidate cands[2];
    populate_constant_prob(cands[0], Source::PLD, same_toks, 5, 0.92f, 10, 2, 0.20, /*rank=*/2u);
    populate_constant_prob(cands[1], Source::EditCopy, same_toks, 5, 0.92f, 10, 2, 0.20, /*rank=*/1u);

    const auto dec1 = plan_front_competition(cands, 2, neural_rate, linear_ms);
    assert(dec1.duplicates_deduped == 1);
    assert(dec1.winner_idx == 1 && dec1.winner_source == Source::EditCopy && dec1.chosen_k == 5);

    // 2. Identical prefix where higher-rank candidate has strictly better calibrated probability -> wins!
    populate_constant_prob(cands[0], Source::PLD, same_toks, 5, 0.96f, 20, 2, 0.20, /*rank=*/2u);
    populate_constant_prob(cands[1], Source::EditCopy, same_toks, 5, 0.85f, 10, 2, 0.20, /*rank=*/1u);
    const auto dec2 = plan_front_competition(cands, 2, neural_rate, linear_ms);
    assert(dec2.duplicates_deduped == 1);
    assert(dec2.winner_idx == 0 && dec2.winner_source == Source::PLD);

    // 3. Exact tie with Neural incumbent (net == 0.0) -> Neural incumbent wins!
    // At k=2, p=1.0 -> exp_emit = 3.0; linear_ms(2) = 22.0; rate=0.10 -> rate*ms = 2.20; margin = 0.80 -> net = 0.0!
    Candidate tie_neural{};
    populate_constant_prob(tie_neural, Source::EditCopy, same_toks, 2, 1.0f, 8, 2, /*front_margin=*/0.80, 1u);
    const auto dec3 = plan_front_competition(&tie_neural, 1, neural_rate, linear_ms);
    assert(dec3.winner_idx == -1 && dec3.winner_source == Source::Neural && dec3.chosen_k == 0);

    // 4. Slightly above Neural tie -> Copy wins!
    tie_neural.front_margin = 0.79;
    const auto dec4 = plan_front_competition(&tie_neural, 1, neural_rate, linear_ms);
    assert(dec4.winner_idx == 0 && dec4.winner_source == Source::EditCopy && dec4.chosen_k == 2);
}

void test_sampler_veto_and_zero_state_mutation() {
    using ds41::bverify::SpecVerifyPolicy;
    // Exact Gumbel T=0 -> allowed
    assert(ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.0f, 1.0f, 0));
    // Exact Gumbel T>0 with top_p=1, top_k=0, stochastic=1 -> allowed
    assert(ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.8f, 1.0f, 0));
    // Vetoes: top_p < 1.0, top_k > 0, stochastic=0, non-Gumbel, non-BINV -> MUST veto!
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.8f, 0.95f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.8f, 1.0f, 40));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.8f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Block, true, 0.0f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(false, SpecVerifyPolicy::Gumbel, true, 0.0f, 1.0f, 0));

    // Zero mutation of losing candidates' state: verify PromptLookup & CensoredSurvivalWindow are untouched.
    ds41::pld::PromptLookup pld{};
    const int32_t seq[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6};
    pld.append_batch(seq, 16);
    const uint32_t end_before = pld.end;

    ds41::c1::CensoredSurvivalWindow surv{};
    surv.observe(5, 4);
    const ds41::c1::CensoredSurvivalWindow surv_before = surv;

    const auto res = pld.propose(8);
    assert(res.count == 8 && res.tokens[0] == 7 && res.tokens[3] == 10);
    Candidate cands[2];
    populate_pld(cands[0], res.tokens, res.count, res.match_len, surv, 0.0f, 2, false, 0.20, 2u);
    int32_t ec_toks[12] = {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61};
    populate_constant_prob(cands[1], Source::EditCopy, ec_toks, 12, 0.96f, 20, 2, 0.20, 1u);

    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const auto dec = plan_front_competition(cands, 2, 0.125, [&](int k) {
        return std::max(5.0, cost.primary_ms(k) - 3.35);
    });
    assert(dec.winner_source == Source::EditCopy);
    // PLD lost: its index and survival window MUST remain byte-identical!
    assert(pld.end == end_before);
    assert(std::memcmp(&surv, &surv_before, sizeof(surv)) == 0);
}

void test_real_escaped_json_tool_edits_divergent_and_decoys() {
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const double neural_rate = 0.105;
    const double draft_saved = ds41::edit_copy::drafter_ms(4, 5);
    auto step_ms = [&](int k) { return ds41::staged_swa::long_copy_step_ms(cost, k, 0.0, draft_saved); };

    // (a) Escaped JSON tool-call edit: prompt has raw source lines; answer emits JSON-escaped string.
    //     Token-level PLD misses because "\n" escapes differ from raw newlines, while EditCopy (json_escape=1)
    //     matches and wins cleanly!
    {
        Toy toy;
        const std::string raw_code =
            "def compute(items):\n"
            "    msg = \"hello\\n\" + items[0]\n"
            "    if len(items) > 1:\n"
            "        return msg + \"\\t\" + items[1]\n"
            "    return msg\n";
        const std::string json_val =
            "def compute(items):\\n"
            "    msg = \\\"hello\\\\n\\\" + items[0]\\n"
            "    if len(items) > 1:\\n"
            "        return msg + \\\"\\\\t\\\" + items[1]\\n"
            "    return msg\\n";
        const std::string full_answer = "{\"tool\":\"edit\",\"new_string\":\"" + json_val + "\"}";
        const auto ptoks = toy.encode("<file>\n" + raw_code + "</file>\n");
        const auto all_atoks = toy.encode(full_answer);
        // Feed committed prefix up through "def compute(items):\n    msg"
        size_t prefix_n = 0;
        size_t bytes_seen = 0;
        const size_t cut_byte = full_answer.find("msg = ") + 3;
        while (prefix_n < all_atoks.size() && bytes_seen < cut_byte) {
            bytes_seen += toy.tok[static_cast<size_t>(all_atoks[prefix_n])].size();
            ++prefix_n;
        }
        std::vector<int32_t> atoks(all_atoks.begin(), all_atoks.begin() + static_cast<ptrdiff_t>(prefix_n));

        ds41::edit_copy::Params par{};
        par.json_escape = true;
        auto ec = std::make_unique<ds41::edit_copy::EditCopy>(tokenizer(toy), par);
        ec->store_prompt(ptoks.data(), ptoks.size());
        ec->catch_up();
        for (int32_t t : atoks) ec->append(t);

        ds41::pld::PromptLookup pld{};
        pld.append_batch(ptoks.data(), ptoks.size());
        pld.append_batch(atoks.data(), atoks.size());

        const auto ec_d = ds41::edit_copy::draft(ec, 15);
        const auto pld_r = pld.propose(8);
        ds41::c1::CensoredSurvivalWindow pld_surv{};

        Candidate cands[2];
        populate_edit_copy(cands[0], ec_d, 15, false, ds41::edit_copy::kFrontMargin, 1u);
        if (pld_r.count >= 2 && pld_r.match_len >= 6) {
            populate_pld(cands[1], pld_r.tokens, pld_r.count, pld_r.match_len, pld_surv, 0.0f, 2, false,
                         ds41::edit_copy::kFrontMargin, 2u);
        }
        const auto dec = plan_front_competition(cands, 2, neural_rate, step_ms);
        assert(ec_d.n >= 4);
        assert(dec.winner_idx == 0 && dec.winner_source == Source::EditCopy && dec.chosen_k >= 4);
    }

    // (b) Divergent first edit -> neural wins during divergence; after committed re-alignment, copy wins!
    {
        Toy toy;
        const std::string prompt_str =
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi\n";
        const std::string div_answer = "completely fresh opening words that do not match anything yet ";
        const auto ptoks = toy.encode(prompt_str);
        const auto dtoks = toy.encode(div_answer);

        auto ec = std::make_unique<ds41::edit_copy::EditCopy>(tokenizer(toy));
        ec->store_prompt(ptoks.data(), ptoks.size());
        ec->catch_up();
        for (int32_t t : dtoks) ec->append(t);
        ds41::pld::PromptLookup pld{};
        pld.append_batch(ptoks.data(), ptoks.size());
        pld.append_batch(dtoks.data(), dtoks.size());

        // During divergence: neither EditCopy nor PLD matches -> Neural wins!
        {
            const auto ec_d = ds41::edit_copy::draft(ec, 15);
            const auto pld_r = pld.propose(8);
            ds41::c1::CensoredSurvivalWindow pld_surv{};
            Candidate cands[2];
            populate_edit_copy(cands[0], ec_d, 15, false, ds41::edit_copy::kFrontMargin, 1u);
            if (pld_r.count >= 2 && pld_r.match_len >= 6) {
                populate_pld(cands[1], pld_r.tokens, pld_r.count, pld_r.match_len, pld_surv, 0.0f);
            }
            const auto dec = plan_front_competition(cands, 2, neural_rate, step_ms);
            assert(dec.winner_idx == -1 && dec.winner_source == Source::Neural);
        }

        // After committed tokens realign with prompt text -> copy wins cleanly!
        const auto align_toks = toy.encode("alpha beta gamma delta epsilon zeta");
        for (int32_t t : align_toks) {
            ec->append(t);
            pld.append(t);
        }
        {
            const auto ec_d = ds41::edit_copy::draft(ec, 15);
            const auto pld_r = pld.propose(8);
            ds41::c1::CensoredSurvivalWindow pld_surv{};
            Candidate cands[2];
            populate_edit_copy(cands[0], ec_d, 15, false, ds41::edit_copy::kFrontMargin, 1u);
            if (pld_r.count >= 2 && pld_r.match_len >= 6) {
                populate_pld(cands[1], pld_r.tokens, pld_r.count, pld_r.match_len, pld_surv, 0.0f);
            }
            const auto dec = plan_front_competition(cands, 2, neural_rate, step_ms);
            assert(dec.winner_idx >= 0 && dec.chosen_k >= 4);
        }
    }

    // (c) Repeated decoys (ambiguous twins / low survival) & no repeated text -> Neural wins!
    {
        Candidate decoy{};
        int32_t dtoks[4] = {901, 902, 903, 904};
        populate_constant_prob(decoy, Source::LegacyCopy, dtoks, 4, /*p=*/0.40f, 4, 2,
                               ds41::edit_copy::kFrontMargin, 3u);
        const auto dec = plan_front_competition(&decoy, 1, neural_rate, step_ms);
        assert(dec.winner_idx == -1 && dec.winner_source == Source::Neural);
    }
    {
        const auto dec_none = plan_front_competition(nullptr, 0, neural_rate, step_ms);
        assert(dec_none.winner_idx == -1 && dec_none.winner_source == Source::Neural);
    }
}

void test_post_neural_incremental_tail_competition() {
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const int k_neural = 5;
    const double base_ms = cost.primary_ms(k_neural); // 31.77 ms
    const double neural_rate = 0.145; // 145 tok/s
    auto total_ms = [&](int added) { return cost.primary_ms(k_neural + added); };

    // 1. NEVER double-count draft time!
    // At k_neural=5, adding 2 rows costs 34.87 - 31.77 = 3.10 ms => hurdle = 0.145 * 3.10 = 0.4495 tokens.
    // With prefix_reach = 0.40 and p = 0.60, 0.60 => inc_emit = 0.40 * (0.60 + 0.36) = 0.384 < 0.4495 -> MUST REJECT!
    // (If draft time 3.35 ms had been wrongly subtracted, delta_ms would be 0 and it would falsely accept!)
    {
        Candidate marginal{};
        int32_t mtoks[2] = {700, 701};
        populate_constant_prob(marginal, Source::PLD, mtoks, 2, 0.60f, 8, 2, 0.0, 2u);
        const auto dec = plan_tail_competition(&marginal, 1, k_neural, /*prefix_reach=*/0.40,
                                               neural_rate, base_ms, total_ms);
        assert(dec.winner_idx == -1 && dec.added_k == 0);
    }

    // 2. Same tail with high prefix_reach = 0.90 and strong survival p = 0.92:
    //    inc_emit = 0.90 * (0.92 + 0.8464) = 1.5898 > 0.4495 -> ACCEPTS cleanly!
    {
        Candidate strong{};
        int32_t stoks[2] = {700, 701};
        populate_constant_prob(strong, Source::PLD, stoks, 2, 0.92f, 16, 2, 0.0, 2u);
        const auto dec = plan_tail_competition(&strong, 1, k_neural, /*prefix_reach=*/0.90,
                                               neural_rate, base_ms, total_ms);
        assert(dec.winner_idx == 0 && dec.winner_source == Source::PLD && dec.added_k == 2);
        assert(std::fabs(dec.winner_delta_ms - (cost.primary_ms(7) - cost.primary_ms(5))) < 1e-9);
    }

    // 3. Short 2-token EditCopy tail vs longer 6-token PLD tail (long-copy linear slope):
    //    Competition selects the higher-net-value 6-token PLD tail instead of stopping at 2-token EditCopy!
    {
        auto long_total_ms = [&](int added) {
            return ds41::staged_swa::long_copy_step_ms(cost, k_neural + added, 0.0, 0.0);
        };
        const double long_base_ms = ds41::staged_swa::long_copy_step_ms(cost, k_neural, 0.0, 0.0);
        Candidate tcands[2];
        ds41::edit_copy::Draft short_ec{};
        short_ec.n = 2;
        short_ec.token[0] = 801; short_ec.p[0] = 0.90f;
        short_ec.token[1] = 802; short_ec.p[1] = 0.90f;
        populate_edit_copy(tcands[0], short_ec, 15, true, 0.0, 1u);

        int32_t long_pld[6] = {810, 811, 812, 813, 814, 815};
        populate_constant_prob(tcands[1], Source::PLD, long_pld, 6, 0.94f, 20, 2, 0.0, 2u);

        const auto dec = plan_tail_competition(tcands, 2, k_neural, /*prefix_reach=*/0.92,
                                               neural_rate, long_base_ms, long_total_ms);
        assert(dec.winner_idx == 1 && dec.winner_source == Source::PLD && dec.added_k == 6);
    }

    // 4. Long-draft protection: non-EditCopy tail disagreeing on first token is rejected;
    //    EditCopy shorter than min_displace_len is rejected.
    {
        Candidate tcands[2];
        ds41::edit_copy::Draft ec2{};
        ec2.n = 2; ec2.token[0] = 900; ec2.p[0] = 0.95f; ec2.token[1] = 901; ec2.p[1] = 0.95f;
        populate_edit_copy(tcands[0], ec2, 15, false, 0.0, 1u);

        int32_t pld3[3] = {999, 998, 997}; // disagrees with required_first_token = 777
        populate_constant_prob(tcands[1], Source::PLD, pld3, 3, 0.95f, 16, 2, 0.0, 2u);

        const auto dec = plan_tail_competition(tcands, 2, k_neural, 0.95, neural_rate,
                                               base_ms, total_ms, 0.0, /*min_displace_len=*/3,
                                               /*required_first_token=*/777);
        assert(dec.winner_idx == -1 && dec.added_k == 0);
    }
}

void test_long_copy_snapping_in_competition() {
    const ds41::c1::TreeCostV2Config cost = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const double neural_rate = 0.125;
    const double draft_saved = ds41::edit_copy::drafter_ms(4, 5);

    int32_t toks[40];
    for (int i = 0; i < 40; ++i) toks[i] = 1000 + i;
    Candidate long_c{};
    populate_constant_prob(long_c, Source::EditCopy, toks, 40, 0.97f, 32, 2,
                           ds41::edit_copy::kFrontMargin, 1u);
    long_c.long_snappable = true;

    const auto dec = plan_front_competition(
        &long_c, 1, neural_rate,
        [&](int k) { return ds41::staged_swa::long_copy_step_ms(cost, k, 0.0, draft_saved); },
        /*long_snap_cap=*/127);
    assert(dec.winner_idx == 0);
    assert(dec.chosen_k > ds41::kv_layout::kMaxCopyK);
    // Snapped length MUST equal snap_long_copy_k(chosen_k, 40) (canonical staged-SWA shape)
    assert(dec.chosen_k == ds41::staged_swa::snap_long_copy_k(dec.chosen_k, 40));
}

} // namespace

int main() {
    test_env_parser_and_default_off();
    test_short_edit_copy_vs_long_pld();
    test_pld_miss_does_not_suppress_legacy_and_tage();
    test_dedup_and_incumbent_tie_breaking();
    test_sampler_veto_and_zero_state_mutation();
    test_real_escaped_json_tool_edits_divergent_and_decoys();
    test_post_neural_incremental_tail_competition();
    test_long_copy_snapping_in_competition();
    std::printf("PASS: test_copy_compete_host\n");
    return 0;
}
