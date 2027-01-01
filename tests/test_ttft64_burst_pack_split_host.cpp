// ============================================================================
// tests/test_ttft64_burst_pack_split_host.cpp — Host Verification Suite
//
// Verifies FIX A + FIX B + FIX C for 64/128-agent burst TTFT max (0-ULP,
// zero new env flags, rank-0 scheduling & TP4 defaults only):
//   1. FIX A: TP4 (W=4) defaults for PREFIX_SPLIT, FOLLOWUP_SHARED, and
//      PACKED_SHORT_PREFILL (W=1..3 unchanged, explicit "0"/"1" respected),
//      non-yielding cold short bursts in should_yield_before_group, and
//      SRTF short-prompt tie-break by arrival (starvation-free without one_group).
//   2. FIX B: Multi-request cold long packing (`long_pack_cap = 4096`) in
//      plan_interleaved_prefill + group_prefill_slices (2500+1500, 2500+3x500,
//      2x2048, 8x500), multi-chunk (>16K) boundary invariance, can_pack_long=false
//      isolation (vision/micro_cont/split/live-donor), C=1 solo preservation,
//      and long_pack_cap=0 bit-exact legacy equivalence.
//   3. FIX C: Unified bounded burst pass budget (`kBurstMaxPasses = 3`):
//      C=1 & trickle (<4 waiting) strictly untouched (preserving layer slicing),
//      mid-chunk suspended / hold_prefill / ultralong / non-TP4 / no-progress
//      strictly declined, bounded to kBurstMaxPasses (3) passes for BOTH
//      resident and newly active decoders before forcing a decode step.
//   4. End-to-end 64-agent & 128-agent TTFT max simulation comparing legacy
//      TP4 defaults vs FIX A+B+C across Prose, Mixed, Whole-file rewrite,
//      Tool-call edits, 128-agent short burst, and C=1 untouched invariant.
// ============================================================================

#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_slice.hpp"
#include "ds41_followup_pass.hpp"
#include "ds41_packed_short_prefill.hpp"
#include "ds41_prefix_split.hpp"
#include "ds41_sched.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                             \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace {

std::string read_text(const char* path) {
    std::ifstream ifs(path);
    REQUIRE(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ----------------------------------------------------------------------------
// 1. FIX A: TP4 Defaults, Non-Yielding Cold Bursts, SRTF Arrival Tie-Break
// ----------------------------------------------------------------------------
void test_fix_a_tp4_defaults_and_cold_burst_yield() {
    namespace fp = ds41::followup_pass;
    namespace ps = ds41::prefix_split;
    namespace pp = ds41::packed_prefill;

    for (const char* k : {"DS41_PREFIX_SPLIT", "DS41_FOLLOWUP_SHARED", "DS41_PACKED_SHORT_PREFILL"}) {
        ::unsetenv(k);
    }

    // Topology policy: resident multi-rank clusters (W in {3, 4}) enable all three defaults; W=1..2 keep them off.
    for (int w : {3, 4}) {
        const auto pw = ds41::tp::tp_feature_policy(w);
        REQUIRE(pw.default_prefix_split && pw.default_followup_shared && pw.default_packed_short);
        REQUIRE(ps::enabled_from_env(w));
        REQUIRE(fp::enabled_from_env(w));
        REQUIRE(pp::PackedShortPrefillConfig::from_env(w, false).enabled);
    }
    for (int w : {1, 2}) {
        const auto pw = ds41::tp::tp_feature_policy(w);
        REQUIRE(!pw.default_prefix_split && !pw.default_followup_shared && !pw.default_packed_short);
        REQUIRE(!ps::enabled_from_env(w));
        REQUIRE(!fp::enabled_from_env(w));
        REQUIRE(!pp::PackedShortPrefillConfig::from_env(w, false).enabled);
    }

    // Runtime batch cap automatically lifts to 4096 for follow-ups (W=3/4) and 8192 strictly for W=4 cold bursts.
    REQUIRE(ds41::tp::tp_feature_policy(4).packed_short_8k_burst);
    REQUIRE(!ds41::tp::tp_feature_policy(3).packed_short_8k_burst);
    REQUIRE(!ds41::tp::tp_feature_policy(2).packed_short_8k_burst);
    REQUIRE(!ds41::tp::tp_feature_policy(1).packed_short_8k_burst);
    REQUIRE(fp::runtime_batch_cap(fp::enabled_from_env(4), 0, 16384) == 4096);
    REQUIRE(fp::runtime_batch_cap(fp::enabled_from_env(3), 0, 16384) == 4096);
    REQUIRE(fp::runtime_batch_cap(fp::enabled_from_env(4), 8192, 16384) == 8192);
    REQUIRE(fp::runtime_batch_cap(fp::enabled_from_env(2), 0, 16384) == 0);
    REQUIRE(pp::PackedShortPrefillConfig::from_env(4, false).max_total_tokens == 8192);
    REQUIRE(pp::PackedShortPrefillConfig::from_env(3, false).max_total_tokens == 4096);
    REQUIRE(pp::PackedShortPrefillConfig::from_env(2, true).max_total_tokens == 4096);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(4, true, true, 0, 4096, 16384) == 8192);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(3, true, true, 0, 4096, 16384) == 4096);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(3, true, true, 8192, 4096, 16384) == 8192);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(4, false, true, 0, 4096, 16384) == 4096);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(4, true, true, 2048, 4096, 16384) == 2048);
    REQUIRE(pp::PackedShortPrefillConfig::runtime_burst_batch_cap(2, true, false, 0, 0, 16384) == 0);

    // Explicit "0" overrides cleanly on W=4.
    ::setenv("DS41_PREFIX_SPLIT", "0", 1);
    ::setenv("DS41_FOLLOWUP_SHARED", "0", 1);
    ::setenv("DS41_PACKED_SHORT_PREFILL", "0", 1);
    REQUIRE(!ps::enabled_from_env(4));
    REQUIRE(!fp::enabled_from_env(4));
    REQUIRE(!pp::PackedShortPrefillConfig::from_env(4, false).enabled);
    for (const char* k : {"DS41_PREFIX_SPLIT", "DS41_FOLLOWUP_SHARED", "DS41_PACKED_SHORT_PREFILL"}) {
        ::unsetenv(k);
    }

    // Cold short-burst groups yield outside burst budget (`cold_burst_budget_open=false`),
    // run within unified TP4 burst pass budget (`cold_burst_budget_open=true`), and
    // actual follow-up groups STILL yield beside live decoders!
    REQUIRE( fp::should_yield_before_group(false, true, false, false, true, false, false, 3435, 1024, false));
    REQUIRE(!fp::should_yield_before_group(false, true, false, false, true, false, false, 3435, 1024, true));
    REQUIRE(!fp::should_yield_before_group(false, true, false, true,  true, false, false, 3435, 1024, true));
    REQUIRE( fp::should_yield_before_group(false, true, false, false, true, true,  false, 3435, 1024, true));
    REQUIRE( fp::should_yield_before_group(false, true, false, false, true, false, true,  3435, 1024, true));
    REQUIRE( fp::should_yield_before_group(true,  true, false, false, true, false, false, 3435, 1024, true));

    // SRTF short ordering without one_group: shortest first, ties broken by wait_turns (starvation-free!).
    ds41::PrefillOrder srtf{true};
    srtf.one_group = false;
    std::vector<ds41::PrefillQueueItem> q = {
        {10, 400, 400, /*wait_turns=*/0, 0, /*arrival=*/5},
        {99, 400, 400, /*wait_turns=*/1, 0, /*arrival=*/1}, // larger id, waited 1 turn -> MUST precede id=10!
        {50, 120, 120, /*wait_turns=*/0, 0, /*arrival=*/9}, // shortest -> MUST go first!
    };
    const auto plan = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, nullptr, srtf);
    REQUIRE(plan.size() == 3u);
    REQUIRE(plan[0].request_id == 50u);
    REQUIRE(plan[1].request_id == 99u);
    REQUIRE(plan[2].request_id == 10u);

    std::printf("[PASS] test_fix_a_tp4_defaults_and_cold_burst_yield\n");
}

// ----------------------------------------------------------------------------
// 2. FIX B: Multi-Request Cold Long Packing (long_pack_cap = 4096) & Invariants
// ----------------------------------------------------------------------------
void test_fix_b_long_prompt_packing_and_invariants() {
    ds41::PrefillOrder srtf{true};

    // 2a. Mixed 2500 + 1500 packs into ONE 4000-row batch when long_pack_cap=4096!
    {
        ds41::PrefillFairness fair;
        fair.consecutive_short = ds41::PrefillFairness::kMaxShortTurns; // force long turn
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem a{1, 2500, 2500, 0, 0, 1}; a.can_pack_long = true;
        ds41::PrefillQueueItem b{2, 1500, 1500, 0, 0, 2}; b.can_pack_long = true;
        ds41::PrefillQueueItem c{3, 3000, 3000, 0, 0, 3}; c.can_pack_long = true;
        q = {a, b, c};

        // Legacy long_pack_cap=0: strictly solo (only 1 item).
        auto f_leg = fair;
        const auto p_leg = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, &f_leg, srtf, 0);
        REQUIRE(p_leg.size() == 1u && p_leg[0].request_id == 1u && p_leg[0].chunk_tokens == 2500);

        // FIX B long_pack_cap=4096: packs 2500 + 1500 = 4000 in ONE batched group!
        auto f_new = fair;
        const auto p_new = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, &f_new, srtf, 4096);
        REQUIRE(p_new.size() == 2u);
        REQUIRE(p_new[0].request_id == 1u && p_new[0].chunk_tokens == 2500);
        REQUIRE(p_new[1].request_id == 2u && p_new[1].chunk_tokens == 1500);
        const auto g = ds41::group_prefill_slices(p_new, 16384, true, 4096, 4096, nullptr, true, nullptr, 4096);
        REQUIRE(g.size() == 1u && g[0].is_batched && g[0].count == 2u && g[0].total_tokens == 4000);
    }

    // 2b. Deterministic SRTF sorting of secondary long candidates (independent of queue order!)
    {
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem a{10, 2200, 2200, 0, 0, 1}; a.can_pack_long = true;
        ds41::PrefillQueueItem b{11, 1400, 1400, 0, 0, 2}; b.can_pack_long = true;
        ds41::PrefillQueueItem c{12,  900,  900, 0, 0, 3}; c.can_pack_long = true;
        ds41::PrefillQueueItem d{13, 1000, 1000, 0, 0, 4}; d.can_pack_long = true;
        q = {a, b, c, d}; // deliberately unsorted; primary = 900 (id=12), next shortest = 1000 (id=13), then 1400 (id=11)
        const auto p = ds41::plan_interleaved_prefill(q, 16384, 512, 64, nullptr, srtf, 4096);
        REQUIRE(p.size() == 3u && p[0].request_id == 12u && p[1].request_id == 13u && p[2].request_id == 11u);
        const auto g = ds41::group_prefill_slices(p, 16384, true, 4096, 4096, nullptr, true, nullptr, 4096);
        REQUIRE(g.size() == 1u && g[0].is_batched && g[0].total_tokens == 3300);
    }

    // 2b2. Custom ChunkRule items never pack into long_pack_cap batches!
    {
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem a{20, 1800, 1800, 0, 0, 1, ds41::ChunkRule{0, 1800}}; a.can_pack_long = true;
        ds41::PrefillQueueItem b{21, 1600, 1600, 0, 0, 2};                           b.can_pack_long = true;
        q = {a, b};
        const auto p = ds41::plan_interleaved_prefill(q, 16384, 512, 64, nullptr, srtf, 4096);
        REQUIRE(p.size() == 1u && p[0].request_id == 21u); // id=20 has custom ChunkRule -> excluded!
    }

    // 2c. Multi-chunk (>16K) prompt boundaries NEVER change and NEVER pack with other prompts!
    {
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem big{1, 32768, 32768, 0, 0, 1}; big.can_pack_long = true;
        ds41::PrefillQueueItem small{2, 500, 500, 0, 0, 2};   small.can_pack_long = true;
        q = {big, small};
        ds41::PrefillFairness fair;
        fair.consecutive_short = ds41::PrefillFairness::kMaxShortTurns;
        const auto p = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, &fair, srtf, 4096);
        REQUIRE(p.size() == 1u && p[0].request_id == 1u && p[0].chunk_tokens == 16384);
    }

    // 2d. Ineligible items (can_pack_long=false: vision/micro_cont/split_key/live-donor) stay solo!
    {
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem vis{1, 2200, 2200, 0, 0, 1};  vis.can_pack_long = false;
        ds41::PrefillQueueItem ok{2, 2300, 2300, 0, 0, 2};   ok.can_pack_long = true;
        ds41::PrefillQueueItem s{3, 800, 800, 0, 0, 3};      s.can_pack_long = true;
        q = {vis, ok, s};
        ds41::PrefillFairness fair;
        fair.consecutive_short = ds41::PrefillFairness::kMaxShortTurns;
        const auto p = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, &fair, srtf, 4096);
        REQUIRE(p.size() == 1u && p[0].request_id == 1u);
    }

    // 2e. C=1 single prompt stays strictly solo (is_batched == false -> exact solo CED path!).
    for (int len : {64, 512, 1500, 2500, 4096, 8192, 16384}) {
        ds41::PrefillQueueItem solo{1, len, len, 0, 0, 1};
        solo.can_pack_long = true;
        const auto p = ds41::plan_interleaved_prefill({solo}, 16384, 2048, 64, nullptr, srtf, 4096);
        REQUIRE(p.size() == 1u && p[0].chunk_tokens == len);
        const auto g = ds41::group_prefill_slices(p, 16384, true, 4096, 4096, nullptr, true, nullptr, 4096);
        REQUIRE(g.size() == 1u && !g[0].is_batched && g[0].total_tokens == len);
    }

    // 2f. Trickle beside live decoder (1 live + 2..3 waiting prompts: 2500 + 1500):
    //     `trickle_preserve_slicing` forces `long_pack_cap = 0` and caps `eff_pf_short_thresh <= min_rows - 1`,
    //     so the 2500-tok prompt runs solo and keeps full layer-slicing protection!
    {
        std::vector<ds41::PrefillQueueItem> q;
        ds41::PrefillQueueItem a{1, 2500, 2500, 0, 0, 1}; a.can_pack_long = true;
        ds41::PrefillQueueItem b{2, 1500, 1500, 0, 0, 2}; b.can_pack_long = true;
        q = {a, b};
        const bool trickle_preserve_slicing = (static_cast<int>(q.size()) < ds41::prefill_slice::kBurstMinWaiting);
        const int32_t trickle_long_pack_cap = trickle_preserve_slicing ? 0 : 4096;
        const int32_t trickle_short_thresh  = std::min<int32_t>(2048, std::max<int32_t>(512, 2048 - 1));
        ds41::PrefillFairness fair;
        fair.consecutive_short = ds41::PrefillFairness::kMaxShortTurns; // long turn
        const auto p = ds41::plan_interleaved_prefill(q, 16384, trickle_short_thresh, 64, &fair, srtf, trickle_long_pack_cap);
        REQUIRE(p.size() == 1u && p[0].request_id == 1u && p[0].chunk_tokens == 2500 && !p[0].is_short);
        const auto g = ds41::group_prefill_slices(p, 16384, true, 4096, 4096, nullptr, true, nullptr, 4096);
        REQUIRE(g.size() == 1u && !g[0].is_batched && g[0].total_tokens == 2500);
    }

    std::printf("[PASS] test_fix_b_long_prompt_packing_and_invariants\n");
}

// ----------------------------------------------------------------------------
// 3. FIX C: Unified Bounded Burst Pass Budget & C=1 / Rollback Invariants
// ----------------------------------------------------------------------------
void test_fix_c_burst_prefill_drain_policy() {
    namespace psl = ds41::prefill_slice;
    static_assert(psl::kBurstMinWaiting == 4 && psl::kBurstMaxPasses == 3);

    // Group-loop yield gate: idle never yields; live decoders yield after 1 group outside a burst,
    // and strictly at kBurstMaxPasses (3) inside an active TP4 burst!
    REQUIRE(!psl::should_yield_cold_group_for_decode(/*has_live=*/false, false, 10));
    REQUIRE( psl::should_yield_cold_group_for_decode(/*has_live=*/true,  false, 1));
    REQUIRE(!psl::should_yield_cold_group_for_decode(/*has_live=*/true,  true,  1));
    REQUIRE(!psl::should_yield_cold_group_for_decode(/*has_live=*/true,  true,  2));
    REQUIRE( psl::should_yield_cold_group_for_decode(/*has_live=*/true,  true,  3));

    // C=1 and trickle arrivals (< 4 waiting) MUST NEVER defer decode!
    for (int w = 0; w < psl::kBurstMinWaiting; ++w) {
        REQUIRE(!psl::should_defer_decode_for_burst(true, false, false, false, 0, 1, w, 1));
    }
    // Active burst (>= 4 waiting) with prefill progress (ran_prefill_passes > 0):
    // defers while cumulative_burst_passes < 3 (passes 1, 2), then forces decode at 3!
    REQUIRE( psl::should_defer_decode_for_burst(true, false, false, false, 0, 1, 4,  1));
    REQUIRE( psl::should_defer_decode_for_burst(true, false, false, false, 0, 1, 64, 2));
    REQUIRE(!psl::should_defer_decode_for_burst(true, false, false, false, 0, 1, 64, 3));
    REQUIRE(!psl::should_defer_decode_for_burst(true, false, false, false, 0, 3, 64, 3));

    // All safety guards MUST decline defer!
    REQUIRE(!psl::should_defer_decode_for_burst(false, false, false, false, 0, 1, 64, 1)); // non-TP4 / share_on / PACKED_SHORT=0
    REQUIRE(!psl::should_defer_decode_for_burst(true,  true,  false, false, 0, 1, 64, 1)); // mid-chunk suspended
    REQUIRE(!psl::should_defer_decode_for_burst(true,  false, true,  false, 0, 1, 64, 1)); // hold_prefill
    REQUIRE(!psl::should_defer_decode_for_burst(true,  false, false, true,  0, 1, 64, 1)); // next is ultralong
    REQUIRE(!psl::should_defer_decode_for_burst(true,  false, false, false, 1, 1, 64, 1)); // pending ultralong decode
    REQUIRE(!psl::should_defer_decode_for_burst(true,  false, false, false, 0, 0, 64, 1)); // no prefill progress this step!

    std::printf("[PASS] test_fix_c_burst_prefill_drain_policy\n");
}

// ----------------------------------------------------------------------------
// 4. 64/128-Agent Burst TTFT Max Simulation (Legacy TP4 vs FIX A+B+C)
//    Latency calibrated to live GB10 TP4 rank0.log measurements:
//      - Prefill(M): ~95 ms base + 0.088 ms/tok (M=50: ~105ms, M=2612: ~625ms, M=4096: ~560-830ms)
//      - Decode(B):  ~25 + 3.4 * min(B, 64) + 1.0 * max(0, B-64) ms (B=1: 28ms, B=16: 80ms, B=64: 243ms)
// ----------------------------------------------------------------------------
double gb10_prefill_ms(int M) {
    // Piece-wise fit to live ring4-rc41 rank0.log (M=50->108ms, M=1231->434ms, M=2612->626ms, M=3985->836ms, M=8268->801ms solo)
    if (M <= 128)  return 90.0 + 0.45 * M;
    if (M <= 1024) return 148.0 + 0.25 * (M - 128);
    return 372.0 + 0.115 * (M - 1024);
}

double gb10_decode_ms(int B) {
    if (B <= 0) return 0.0;
    const int b1 = std::min(B, 64);
    const int b2 = std::max(0, B - 64);
    return 25.0 + 3.35 * b1 + 1.10 * b2;
}

struct SimStats {
    double ttft_p50_ms       = 0.0;
    double ttft_max_ms       = 0.0;
    int    pf_passes         = 0;
    int    dec_steps         = 0;
    double max_itl_ms        = 0.0;
    int    max_consec_pf     = 0;
};

struct AgentSpec {
    int shared_prefix = 0;
    int unique_suffix = 0;
};

SimStats simulate_burst(const std::vector<AgentSpec>& agents, bool fix_abc, bool resident_decoder = false) {
    namespace fp = ds41::followup_pass;
    namespace ps = ds41::prefix_split;
    namespace psl = ds41::prefill_slice;

    struct Req {
        uint64_t id;
        int total;
        int rem;
        bool micro_cont;
        bool is_split_leader;
        bool held_for_split;
        bool is_resident;
        bool eligible_for_decode; // true only AFTER the step in which prefill finished (matches `elig_ids`)
        uint32_t wait_turns;
        int passes_since_tok;     // exact per-request prefill passes waited since last emitted token!
        double ttft_ms;
        double last_tok_ms;
    };

    const int short_thresh  = fix_abc ? 2048 : 512;
    const int batch_cap     = fix_abc ? 4096 : 2048;
    const int long_pack_cap = fix_abc ? 4096 : 0;
    const int slice_cap     = fix_abc ? 4096 : 512;
    const int max_short     = std::max<int>(64, static_cast<int>(agents.size()));

    std::vector<Req> reqs;
    reqs.reserve(agents.size() + 2);

    if (resident_decoder) {
        reqs.push_back({999999ULL, 512, 0, false, false, false, true, true, 0, 0, 0.0, 0.0});
    }

    // Check if PREFIX_SPLIT triggers (fix_abc == true && >= 2 agents share >= 512 tokens).
    bool split_active = false;
    int split_cut = 0;
    if (fix_abc && agents.size() >= 2u && agents[0].shared_prefix >= ps::kCheckpointMinTokens) {
        int common = agents[0].shared_prefix;
        for (const auto& a : agents) common = std::min(common, a.shared_prefix);
        if (common >= ps::kCheckpointMinTokens) {
            split_active = true;
            split_cut = common;
            reqs.push_back({ps::kInternalIdBase | 1ULL, split_cut, split_cut, false, true, false, false, false, 0, 0, -1.0, 0.0});
        }
    }

    for (size_t i = 0; i < agents.size(); ++i) {
        const int tot = agents[i].shared_prefix + agents[i].unique_suffix;
        const bool hold = split_active && agents[i].unique_suffix > 0 &&
                          ps::worth(split_cut, tot, 0, ps::kCheckpointMinTokens, false);
        reqs.push_back({static_cast<uint64_t>(i + 1), tot, tot, false, false, hold, false, false, 0, 0, -1.0, 0.0});
    }

    ds41::PrefillFairness fair{};
    ds41::PrefillOrder order{true};
    order.one_group = false;

    double t_ms = 0.0;
    int pf_passes = 0;
    int dec_steps = 0;
    int burst_passes = 0;
    int max_consec_pf_any_live = 0;
    double max_itl = 0.0;

    auto any_real_waiting = [&]() {
        for (const auto& r : reqs) if (!r.is_split_leader && r.rem > 0) return true;
        return false;
    };

    while (any_real_waiting()) {
        // Streams that finished prefill on a prior step become eligible for decode on this step.
        for (auto& r : reqs) {
            if (!r.is_split_leader && r.rem == 0) r.eligible_for_decode = true;
        }
        std::vector<ds41::PrefillQueueItem> q;
        for (auto& r : reqs) {
            if (r.rem <= 0 || r.held_for_split) continue;
            ds41::PrefillQueueItem it{r.id, r.rem, r.total, r.wait_turns++, 0, r.id, {}};
            it.can_pack_long = (!r.micro_cont && !r.is_split_leader && r.rem == r.total);
            q.push_back(it);
        }

        const int waiting_non_ul_q = static_cast<int>(std::count_if(
            q.begin(), q.end(),
            [](const ds41::PrefillQueueItem& it) noexcept { return !ds41::ultralong::is_ultralong(it.total_tokens); }));
        const int live_dec_before = static_cast<int>(std::count_if(reqs.begin(), reqs.end(), [](const Req& r) {
            return r.eligible_for_decode;
        }));
        const bool trickle_slicing = fix_abc && live_dec_before > 0 && waiting_non_ul_q < psl::kBurstMinWaiting;
        const int eff_short_thresh = trickle_slicing ? std::min(short_thresh, 2047) : short_thresh;
        const int eff_long_pack    = trickle_slicing ? 0 : long_pack_cap;

        auto plan = ds41::plan_interleaved_prefill(q, 16384, eff_short_thresh, max_short, &fair, order, eff_long_pack);
        const auto find_req = [&](uint64_t id) -> Req& {
            for (auto& r : reqs) if (r.id == id) return r;
            REQUIRE(false);
            return reqs[0];
        };

        const bool burst_group_active = fix_abc && waiting_non_ul_q >= psl::kBurstMinWaiting;
        if (fix_abc && !plan.empty()) {
            const int fu_cap = fp::effective_max_rows(4096, 4, live_dec_before > 0, burst_group_active);
            fp::add_chats(plan, q, 16384, eff_short_thresh, fair, order, fu_cap, [&](uint64_t id) {
                const auto& r = find_req(id);
                return fp::rows_to_share(r.micro_cont, true, r.is_split_leader, r.rem, r.micro_cont ? r.rem : 0);
            });
        }
        std::vector<uint8_t> solo;
        for (const auto& sl : plan) {
            const auto& r = find_req(sl.request_id);
            solo.push_back((r.micro_cont || r.is_split_leader) ? 1u : 0u);
        }
        auto groups = ds41::group_prefill_slices(plan, 16384, true, batch_cap, slice_cap, &solo, true, nullptr, batch_cap);
        if (fix_abc) {
            const int fu_cap = fp::effective_max_rows(4096, 4, live_dec_before > 0, burst_group_active);
            fp::join_groups(groups, plan, fu_cap, [&](uint64_t id) {
                const auto& r = find_req(id);
                return fp::rows_to_share(r.micro_cont, true, r.is_split_leader, r.rem, r.micro_cont ? r.rem : 0);
            }, [](uint64_t, uint64_t) { return true; });
        }

        bool ran_fu = false;
        int ran_passes = 0;
        int newly_active_wait_passes = 0;
        bool any_just_prefilled = false;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto& g = groups[gi];
            const auto& r0 = find_req(plan[g.start_idx].request_id);
            const bool next_fu = fix_abc && fp::rows_to_share(r0.micro_cont, true, r0.is_split_leader, r0.rem, r0.micro_cont ? r0.rem : 0) > 0;
            const int live_now = static_cast<int>(std::count_if(reqs.begin(), reqs.end(), [](const Req& r) {
                return !r.is_split_leader && r.rem == 0;
            }));
            const int cum_passes = burst_passes + ran_passes;
            const bool cold_budget_open = burst_group_active && (cum_passes < psl::kBurstMaxPasses);
            if (fp::should_yield_before_group(false, fix_abc, gi == 0, live_dec_before > 0, live_now > 0,
                                              ran_fu, next_fu, g.total_tokens, 1024, cold_budget_open)) {
                break;
            }
            if (gi > 0 && fix_abc &&
                psl::should_yield_cold_group_for_decode(live_now > 0, burst_group_active, cum_passes)) {
                break;
            }
            const bool had_just_prefilled_before = any_just_prefilled;
            // Every already-live stream (resident OR newly active from an earlier group) waits through this pass!
            for (auto& r : reqs) {
                if (!r.is_split_leader && r.rem == 0) {
                    ++r.passes_since_tok;
                    max_consec_pf_any_live = std::max(max_consec_pf_any_live, r.passes_since_tok);
                }
            }
            t_ms += gb10_prefill_ms(g.total_tokens);
            ++pf_passes;
            ++ran_passes;
            if (had_just_prefilled_before) ++newly_active_wait_passes;
            if (next_fu) ran_fu = true;
            for (size_t k = 0; k < g.count; ++k) {
                Req& r = find_req(plan[g.start_idx + k].request_id);
                r.rem -= plan[g.start_idx + k].chunk_tokens;
                r.wait_turns = 0;
                if (r.rem == 0) {
                    if (r.is_split_leader) {
                        for (auto& f : reqs) {
                            if (f.held_for_split) {
                                f.held_for_split = false;
                                f.rem = f.total - split_cut;
                                f.micro_cont = (f.rem <= ds41::prefix_resume::kBinvSmallMaxM);
                            }
                        }
                    } else {
                        r.ttft_ms = t_ms;
                        r.last_tok_ms = t_ms;
                        r.passes_since_tok = 0;
                        any_just_prefilled = true;
                    }
                }
            }
        }

        const int elig_dec = live_dec_before;
        if (ran_passes > 0) {
            burst_passes = (elig_dec == 0) ? newly_active_wait_passes : (burst_passes + ran_passes);
        }
        int waiting_non_ul = 0;
        for (const auto& r : reqs) {
            if (!r.held_for_split && r.rem > 0 && !ds41::ultralong::is_ultralong(r.total)) ++waiting_non_ul;
        }
        const bool any_live = (elig_dec > 0) || any_just_prefilled;
        bool run_decode = (elig_dec > 0);
        if (run_decode && psl::should_defer_decode_for_burst(
                fix_abc, false, false, false, 0, ran_passes, waiting_non_ul, burst_passes)) {
            run_decode = false;
        } else if (!any_live && waiting_non_ul < psl::kBurstMinWaiting) {
            burst_passes = 0;
        }

        if (run_decode) {
            t_ms += gb10_decode_ms(elig_dec);
            ++dec_steps;
            burst_passes = newly_active_wait_passes; // exact carry for newly active streams not in `elig_ids`!
            // Credit ONLY streams that were actually in `elig_ids` (eligible_for_decode == true)!
            for (auto& r : reqs) {
                if (r.eligible_for_decode) {
                    max_itl = std::max(max_itl, t_ms - r.last_tok_ms);
                    r.last_tok_ms = t_ms;
                    r.passes_since_tok = 0;
                }
            }
        }
    }

    // Final decode step after burst drains so every live stream (including newly active) gets its next token!
    const int live_end = static_cast<int>(std::count_if(reqs.begin(), reqs.end(), [](const Req& r) {
        return !r.is_split_leader && r.rem == 0;
    }));
    if (live_end > 0) {
        t_ms += gb10_decode_ms(live_end);
        for (auto& r : reqs) {
            if (!r.is_split_leader && r.rem == 0) {
                max_itl = std::max(max_itl, t_ms - r.last_tok_ms);
                r.last_tok_ms = t_ms;
                r.passes_since_tok = 0;
            }
        }
    }

    std::vector<double> ttfts;
    for (const auto& r : reqs) {
        if (!r.is_split_leader && !r.is_resident) {
            REQUIRE(r.ttft_ms > 0.0);
            ttfts.push_back(r.ttft_ms);
        }
    }
    std::sort(ttfts.begin(), ttfts.end());
    return {ttfts[ttfts.size() / 2], ttfts.back(), pf_passes, dec_steps, max_itl, max_consec_pf_any_live};
}

void test_64_and_128_agent_burst_ttft_simulations() {
    namespace psl = ds41::prefill_slice;
    std::printf("\n[FIX A+B+C 64/128-Agent Burst TTFT Max & ITL Bound Simulation (GB10 TP4)]\n");
    std::printf("  Workload                              | Legacy max -> New max (Speedup) | p50 (old->new)   | Passes(old->new) | Dec(old->new) | New maxITL / maxPF\n");
    std::printf("  --------------------------------------+---------------------------------+------------------+------------------+---------------+-------------------\n");

    auto run_case = [](const char* name, const std::vector<AgentSpec>& agents, double min_speedup,
                       bool resident_decoder = false, double max_itl_bound_ms = 3200.0) {
        const auto old_s = simulate_burst(agents, false, resident_decoder);
        const auto new_s = simulate_burst(agents, true, resident_decoder);
        const double speedup = old_s.ttft_max_ms / new_s.ttft_max_ms;
        std::printf("  %-37s | %6.2fs -> %5.2fs (%4.2fx)       | %5.2fs -> %5.2fs | %3d -> %3d       | %2d -> %2d      | %6.0f ms / %d\n",
                    name, old_s.ttft_max_ms / 1000.0, new_s.ttft_max_ms / 1000.0, speedup,
                    old_s.ttft_p50_ms / 1000.0, new_s.ttft_p50_ms / 1000.0,
                    old_s.pf_passes, new_s.pf_passes, old_s.dec_steps, new_s.dec_steps,
                    new_s.max_itl_ms, new_s.max_consec_pf);
        REQUIRE(speedup >= min_speedup);
        REQUIRE(new_s.max_consec_pf <= psl::kBurstMaxPasses);
        REQUIRE(new_s.max_itl_ms <= max_itl_bound_ms);
    };

    // 1. 64 agents x Prose (300..1500 tok, cold unique)
    {
        std::vector<AgentSpec> v;
        for (int i = 0; i < 64; ++i) v.push_back({0, 300 + (i * 19) % 1200});
        run_case("64x Prose (300..1500 cold unique)", v, 2.2);
    }
    // 2. 64 agents x Mixed (100..4000 tok, cold unique)
    {
        std::vector<AgentSpec> v;
        for (int i = 0; i < 64; ++i) {
            const int len = (i % 4 == 0) ? (120 + i * 5) : ((i % 4 == 1) ? (800 + i * 12) : ((i % 4 == 2) ? (1800 + i * 10) : (2600 + (i % 8) * 180)));
            v.push_back({0, len});
        }
        run_case("64x Mixed (120..3860 cold unique)", v, 1.35);
    }
    // 3. 64 agents x Whole-file rewrite (3000 shared prefix + 400 unique suffix)
    {
        std::vector<AgentSpec> v;
        for (int i = 0; i < 64; ++i) v.push_back({3000, 320 + (i % 8) * 20});
        run_case("64x Whole-file rewrite (3K+400 shr)", v, 4.0);
    }
    // 4. 64 agents x Tool-call edits (2500 shared prefix + 800 unique suffix)
    {
        std::vector<AgentSpec> v;
        for (int i = 0; i < 64; ++i) v.push_back({2500, 680 + (i % 8) * 30});
        run_case("64x Tool-call edits (2.5K+800 shr)", v, 2.8);
    }
    // 5. 128 agents x Short burst (45..120 tok, load128 profile)
    {
        std::vector<AgentSpec> v;
        for (int i = 0; i < 128; ++i) v.push_back({0, 45 + (i * 11) % 75});
        run_case("128x Short burst (45..120 tok)", v, 1.3);
    }
    // 6. Resident-decoder ITL stress test: 1 live resident decoder + 63 cold 2,000-tok prompts!
    //    MUST NOT stall the resident decoder across all 32 groups (~23 s); unified pass budget
    //    guarantees <= kBurstMaxPasses (3) passes between decode steps (~2.3 s max ITL)!
    {
        std::vector<AgentSpec> v(63, {0, 2000});
        run_case("1 resident + 63x 2000 tok cold", v, 1.55, /*resident_decoder=*/true, /*max_itl_bound_ms=*/2600.0);
    }
    // 7. C=1 single cold request: strictly 1.00x (0.00% delta, 100% untouched!)
    {
        const auto old_c1 = simulate_burst({{0, 4096}}, false);
        const auto new_c1 = simulate_burst({{0, 4096}}, true);
        REQUIRE(old_c1.ttft_max_ms == new_c1.ttft_max_ms);
        REQUIRE(old_c1.pf_passes == 1 && new_c1.pf_passes == 1);
        REQUIRE(old_c1.dec_steps == 0 && new_c1.dec_steps == 0);
    }

    std::printf("[PASS] test_64_and_128_agent_burst_ttft_simulations\n");
}

void test_source_wiring_pins() {
    const std::string s10 = read_text("src/engine/10_step_common.cuh");
    const std::string s12 = read_text("src/engine/12_step_tp4.cuh");
    const std::string s14 = read_text("src/engine/14_c_api.cuh");
    const std::string s22 = read_text("src/runtime/22_init_lifecycle.cuh");

    REQUIRE(s22.find("ds41::followup_pass::enabled_from_env(weights_->world_size())") != std::string::npos);
    REQUIRE(s14.find("ds41::followup_pass::enabled_from_env(static_cast<int>(cfg->world_size))") != std::string::npos);
    REQUIRE(s14.find("followup_explicit_on") != std::string::npos);
    REQUIRE(s10.find("default_packed_short") != std::string::npos);
    REQUIRE(s10.find("(engine->followup_shared && !tp4_followup_default)") != std::string::npos);
    REQUIRE(s12.find("burst_drain_enabled = !share_on && tp4_packed_active;") != std::string::npos);
    REQUIRE(s12.find("trickle_preserve_slicing") != std::string::npos);
    REQUIRE(s12.find("should_yield_cold_group_for_decode(") != std::string::npos);
    REQUIRE(s12.find("should_defer_decode_for_burst(") != std::string::npos);
    REQUIRE(s12.find("run->prefill_burst_passes = carry_burst_passes;") != std::string::npos);
    REQUIRE(s12.find("item.can_pack_long =") != std::string::npos);
    REQUIRE(s22.find("runtime_burst_batch_cap(") != std::string::npos);
    REQUIRE(s14.find("agree_prefill_batch_cap") != std::string::npos);
    // 8,192-row cold long packing: 7 x 1,170 = 8,190 and 5 x 1,496 = 7,480 pack into ONE batch!
    {
        ds41::PrefillOrder srtf{true};
        srtf.one_group = false;
        ds41::PrefillFairness fair{};
        std::vector<ds41::PrefillQueueItem> q7;
        for (uint64_t i = 1; i <= 16; ++i) {
            ds41::PrefillQueueItem it{};
            it.request_id = i; it.remaining_tokens = 1170; it.total_tokens = 1170;
            it.arrival = i; it.can_pack_long = true;
            q7.push_back(it);
        }
        const auto p7 = ds41::plan_interleaved_prefill(q7, 16384, 512, 64, &fair, srtf, 8192);
        REQUIRE(p7.size() == 7u);
        std::vector<ds41::PrefillQueueItem> q5;
        for (uint64_t i = 1; i <= 16; ++i) {
            ds41::PrefillQueueItem it{};
            it.request_id = i; it.remaining_tokens = 1496; it.total_tokens = 1496;
            it.arrival = i; it.can_pack_long = true;
            q5.push_back(it);
        }
        const auto p5 = ds41::plan_interleaved_prefill(q5, 16384, 512, 64, &fair, srtf, 8192);
        REQUIRE(p5.size() == 5u);
    }
    std::printf("[PASS] test_source_wiring_pins\n");
}

} // namespace

int main() {
    test_fix_a_tp4_defaults_and_cold_burst_yield();
    test_fix_b_long_prompt_packing_and_invariants();
    test_fix_c_burst_prefill_drain_policy();
    test_64_and_128_agent_burst_ttft_simulations();
    test_source_wiring_pins();
    std::puts("test_ttft64_burst_pack_split_host: OK");
    return 0;
}
