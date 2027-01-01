// ============================================================================
// tests/test_ttft64_batch_sched_host.cpp — Host Unit Tests for 64-Agent TTFT
//   1. Opt-in DS41_PREFILL_BATCH_CAP parsing, tap sizing (0 extra VRAM when 0),
//      effective batch cap, and StartupAgreement folding
//   2. plan_interleaved_prefill remaining-tokens awareness (short-remaining
//      continuations + shortest-remaining-first short ordering + aging)
//   3. Early per-group first-token emission bit-exact ordering invariants
//   4. 64-agent Mixed and Cached-Tail workload simulations (max TTFT + p50)
//   5. Edge cases: mid-prefill cancel, prefix-share followers, chunked prefill
//      boundaries, single-slot / 1-Spark / 4-Spark, source-order pins
// ============================================================================
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif

#include "ds41_early_publish.hpp"
#include "ds41_fast.h"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

void test_prefill_batch_cap_env_and_startup_agree() {
    namespace pbc = ds41::prefill_batch_cap;

    // Default / off values -> 0 (unchanged legacy behavior, zero extra VRAM)
    CHECK(pbc::parse_env(nullptr) == 0, "null must parse as 0");
    CHECK(pbc::parse_env("") == 0, "empty must parse as 0");
    CHECK(pbc::parse_env("0") == 0, "0 must parse as 0");
    CHECK(pbc::parse_env("off") == 0, "off must parse as 0");
    CHECK(pbc::parse_env("false") == 0, "false must parse as 0");
    CHECK(pbc::parse_env("-128") == 0, "negative must parse as 0");
    CHECK(pbc::parse_env("bogus") == 0, "invalid string must parse as 0");
    CHECK(pbc::parse_env("4096abc") == 0, "trailing garbage must parse as 0");

    // Valid values clamp cleanly into [256, 8192]
    CHECK(pbc::parse_env("1") == pbc::kMinRows, "small positive clamps to 256");
    CHECK(pbc::parse_env("256") == 256, "256 exact");
    CHECK(pbc::parse_env("1024") == 1024, "1024 exact");
    CHECK(pbc::parse_env("4096") == 4096, "4096 exact");
    CHECK(pbc::parse_env("8192") == 8192, "8192 exact");
    CHECK(pbc::parse_env("16384") == pbc::kMaxRows, "above 8192 clamps to 8192");

    // Environment round-trip
    unsetenv("DS41_PREFILL_BATCH_CAP");
    CHECK(pbc::from_env() == 0, "unset DS41_PREFILL_BATCH_CAP must default to 0");
    setenv("DS41_PREFILL_BATCH_CAP", "4096", 1);
    CHECK(pbc::from_env() == 4096, "DS41_PREFILL_BATCH_CAP=4096");
    setenv("DS41_PREFILL_BATCH_CAP", "8192", 1);
    CHECK(pbc::from_env() == 8192, "DS41_PREFILL_BATCH_CAP=8192");
    unsetenv("DS41_PREFILL_BATCH_CAP");

    // Runtime tap sizing: strictly zero extra VRAM when 0 or <= 2048
    CHECK(pbc::runtime_tap_cap(0, 16384) == 2048, "default cap=0 keeps 2048 tap rows");
    CHECK(pbc::runtime_tap_cap(1024, 16384) == 2048, "cap<2048 keeps 2048 tap rows");
    CHECK(pbc::runtime_tap_cap(4096, 16384) == 4096, "cap=4096 scales tap rows to 4096");
    CHECK(pbc::runtime_tap_cap(8192, 16384) == 8192, "cap=8192 scales tap rows to 8192");
    CHECK(pbc::runtime_tap_cap(8192, 4096) == 4096, "tap rows never exceed max_M");

    // Effective batch cap: 0 preserves base_cap verbatim; > 0 honors chunk and tap limits
    CHECK(pbc::effective_batch_cap(0, 2048, 16384, 2048, true) == 2048, "env=0 keeps base_cap");
    CHECK(pbc::effective_batch_cap(0, 1024, 16384, 2048, true) == 1024, "env=0 keeps custom base_cap");
    CHECK(pbc::effective_batch_cap(4096, 2048, 16384, 4096, true) == 4096, "env=4096 lifts to 4096");
    CHECK(pbc::effective_batch_cap(8192, 2048, 16384, 8192, true) == 8192, "env=8192 lifts to 8192");
    CHECK(pbc::effective_batch_cap(8192, 2048, 16384, 4096, true) == 4096, "dspark tap cap still bounds");
    CHECK(pbc::effective_batch_cap(8192, 2048, 4096, 8192, false) == 4096, "max_prefill_chunk still bounds");
    CHECK(pbc::effective_batch_cap(1024, 2048, 16384, 2048, true) == 1024, "env=1024 caps downward");

    // Startup agreement folding: bit-identical when 0, distinct when non-zero
    const uint64_t base = 0xCAFEBABE12345678ULL;
    CHECK(ds41::fold_prefill_batch_cap_startup_agreement(base, 0) == base, "cap=0 must not alter startup digest");
    const uint64_t d4k = ds41::fold_prefill_batch_cap_startup_agreement(base, 4096);
    const uint64_t d8k = ds41::fold_prefill_batch_cap_startup_agreement(base, 8192);
    CHECK(d4k != base && d8k != base && d4k != d8k, "distinct non-zero caps must produce distinct digests");

    std::printf("[PASS] test_prefill_batch_cap_env_and_startup_agree\n");
}

void test_legacy_zero_cap_and_non_srtf_exact_equivalence() {
    // Verify DS41_PREFILL_BATCH_CAP=0 keeps legacy 2048 BINV split in group_prefill_slices
    std::vector<ds41::PrefillSlicePlan> full;
    for (uint64_t id = 1; id <= 64; ++id) full.push_back({id, 300, true});
    const auto g_legacy = ds41::group_prefill_slices(full, 16384, true, 2048, 512, nullptr, true);
    CHECK(g_legacy.size() == 11u, "64x300 at legacy 2048 cap must split into 11 groups");
    for (size_t i = 0; i < 10u; ++i) {
        CHECK(g_legacy[i].count == 6u && g_legacy[i].total_tokens == 1800 && g_legacy[i].is_batched,
              "legacy groups 0..9 must be 6x300=1800");
    }
    CHECK(g_legacy[10].count == 4u && g_legacy[10].total_tokens == 1200 && g_legacy[10].is_batched,
          "legacy group 10 must be 4x300=1200");

    // Verify opt-in 4096 and 8192 cut sweeps to 5 and 3 respectively under BINV=1
    const auto g_4k = ds41::group_prefill_slices(full, 16384, true, 4096, 512, nullptr, true, nullptr, 4096);
    CHECK(g_4k.size() == 5u, "64x300 at cap=4096 must pack into 5 groups");
    CHECK(g_4k[0].count == 13u && g_4k[0].total_tokens == 3900, "4K group 0 = 13x300");
    CHECK(g_4k[4].count == 12u && g_4k[4].total_tokens == 3600, "4K group 4 = 12x300");

    const auto g_8k = ds41::group_prefill_slices(full, 16384, true, 8192, 512, nullptr, true, nullptr, 8192);
    CHECK(g_8k.size() == 3u, "64x300 at cap=8192 must pack into 3 groups");
    CHECK(g_8k[0].count == 27u && g_8k[0].total_tokens == 8100, "8K group 0 = 27x300");
    CHECK(g_8k[1].count == 27u && g_8k[1].total_tokens == 8100, "8K group 1 = 27x300");
    CHECK(g_8k[2].count == 10u && g_8k[2].total_tokens == 3000, "8K group 2 = 10x300");

    // Verify non-SRTF (round-robin) ignores short_tail_ok and preserves legacy short order
    ds41::PrefillOrder rr{false};
    std::vector<ds41::PrefillQueueItem> q;
    ds41::PrefillQueueItem tail{1, 200, 32200, 0, 0, 1};
    tail.short_tail_ok = true;
    q.push_back(tail);
    q.push_back({2, 400, 400, 0, 0, 2});
    q.push_back({3, 100, 100, 0, 0, 3});
    const auto p_rr = ds41::plan_interleaved_prefill(q, 16384, 512, 64, nullptr, rr);
    CHECK(p_rr.size() == 2u && p_rr[0].request_id == 2u && p_rr[1].request_id == 3u,
          "non-SRTF must ignore short_tail_ok and keep request_id order");

    std::printf("[PASS] test_legacy_zero_cap_and_non_srtf_exact_equivalence\n");
}

void test_remaining_tokens_awareness_and_starvation_freedom() {
    const ds41::PrefillOrder srtf{true};

    // 1. Eligible short-remaining continuations (short_tail_ok=true) pack into shorts under SRTF;
    //    ineligible continuations (short_tail_ok=false, e.g. micro_cont/vision) stay in longs.
    std::vector<ds41::PrefillQueueItem> q;
    ds41::PrefillQueueItem tail_ok{10, 180, 32180, 0, 0, 1};
    tail_ok.short_tail_ok = true;
    ds41::PrefillQueueItem tail_no{11, 150, 32150, 0, 0, 2};
    tail_no.short_tail_ok = false;
    q.push_back(tail_ok);
    q.push_back(tail_no);
    q.push_back({12, 400, 400, 0, 0, 3});
    q.push_back({13, 90, 90, 0, 0, 4});
    q.push_back({14, 16384, 32768, 0, 0, 5});

    // Permutation invariance: every input permutation yields the exact same deterministic plan!
    std::vector<ds41::PrefillQueueItem> perm = q;
    std::sort(perm.begin(), perm.end(), [](const auto& a, const auto& b) { return a.request_id < b.request_id; });
    do {
        const auto plan = ds41::plan_interleaved_prefill(perm, 16384, 512, 64, nullptr, srtf);
        CHECK(plan.size() == 3u, "short cold + short_tail_ok must be admitted together");
        CHECK(plan[0].request_id == 13u && plan[0].chunk_tokens == 90, "shortest remaining (90) goes first");
        CHECK(plan[1].request_id == 10u && plan[1].chunk_tokens == 180, "short_tail_ok (180) goes second");
        CHECK(plan[2].request_id == 12u && plan[2].chunk_tokens == 400, "longer short (400) goes third");
    } while (std::next_permutation(perm.begin(), perm.end(),
                                   [](const auto& a, const auto& b) { return a.request_id < b.request_id; }));

    // 2. Aging prevents starvation of longer short prompts under SRTF
    std::vector<ds41::PrefillQueueItem> aged_q;
    aged_q.push_back({20, 500, 500, ds41::PrefillOrder::kMaxWaitTurns, 0, 1});
    aged_q.push_back({21, 50, 50, 0, 0, 2});
    const auto aged_plan = ds41::plan_interleaved_prefill(aged_q, 16384, 512, 64, nullptr, srtf);
    CHECK(aged_plan.size() == 2u && aged_plan[0].request_id == 20u && aged_plan[1].request_id == 21u,
          "aged short prompt must jump ahead of fresh shorter prompt");

    // 3. prefill_must_yield_after_chunk yields at 16K boundary for waiting short_tail_ok continuation
    std::vector<ds41::PrefillQueueItem> yield_q;
    yield_q.push_back({1, 65536, 65536, 0, 0, 1});
    yield_q.push_back(tail_ok);
    CHECK(ds41::prefill_must_yield_after_chunk(yield_q, 1u, 512, srtf, 16384),
          "paired 32K must yield at 16K boundary for waiting short_tail_ok continuation");

    std::printf("[PASS] test_remaining_tokens_awareness_and_starvation_freedom\n");
}

// Modeled 4-Spark GB10 forward time (ms) for M rows (base sweep + linear compute)
static double model_forward_ms(int rows, bool is_prefill_batch) {
    if (!is_prefill_batch) {
        // Single-slot long chunk: ~150 ms base + ~0.049 ms/row (~950 ms at 16K, ~250 ms at 2K)
        return 145.0 + 0.049 * static_cast<double>(rows);
    }
    // Batched multi-request prefill pass: ~145 ms weight sweep + ~0.025 ms/row
    return 145.0 + 0.025 * static_cast<double>(rows);
}

struct SimAgent {
    uint64_t id = 0;
    int32_t  total = 0;
    int32_t  remaining = 0;
    bool     cached_tail = false;
    uint32_t wait_turns = 0;
    double   ttft_ms = -1.0;
};

struct SimMetrics {
    double p50_ms = 0.0;
    double max_ms = 0.0;
    int    steps  = 0;
    int    groups = 0;
};

static SimMetrics run_64_agent_sim(
    std::vector<SimAgent> agents,
    int batch_cap,
    bool remaining_aware,
    bool early_per_group_emit
) {
    const int kChunk = 16384;
    const int kShort = 512;
    const int kMaxShort = 64;
    const double kDecodeStepMs = 30.0;
    ds41::PrefillFairness fairness{};
    ds41::PrefillOrder order{true};

    double clock_ms = 0.0;
    int steps = 0;
    int total_groups = 0;
    int active_decoders = 0;

    for (;;) {
        std::vector<ds41::PrefillQueueItem> q;
        for (const auto& a : agents) {
            if (a.remaining <= 0) continue;
            ds41::PrefillQueueItem item{a.id, a.remaining, a.total, a.wait_turns, 0, a.id};
            item.short_tail_ok = remaining_aware && a.cached_tail && a.remaining <= kShort;
            q.push_back(item);
        }
        if (q.empty()) break;

        ++steps;
        for (auto& a : agents) {
            if (a.remaining > 0) ++a.wait_turns;
        }

        // Legacy baseline disables short-queue SRTF reordering (sorts by request_id)
        std::vector<ds41::PrefillSlicePlan> plan;
        if (remaining_aware) {
            plan = ds41::plan_interleaved_prefill(q, kChunk, kShort, kMaxShort, &fairness, order);
        } else {
            // Legacy: total_tokens <= 512 by id; longs by SRTF
            std::vector<ds41::PrefillQueueItem> shorts, longs;
            for (const auto& item : q) {
                (item.total_tokens <= kShort ? shorts : longs).push_back(item);
            }
            std::sort(shorts.begin(), shorts.end(), [](const auto& a, const auto& b) { return a.request_id < b.request_id; });
            std::sort(longs.begin(), longs.end(), [&](const auto& a, const auto& b) {
                const bool aa = order.aged(a), ab = order.aged(b);
                if (aa != ab) return aa;
                if (!aa && a.remaining_tokens != b.remaining_tokens) return a.remaining_tokens < b.remaining_tokens;
                if (a.wait_turns != b.wait_turns) return a.wait_turns > b.wait_turns;
                return a.request_id < b.request_id;
            });
            if (longs.empty()) fairness.consecutive_short = 0;
            if (!shorts.empty() && fairness.consecutive_short < ds41::PrefillFairness::kMaxShortTurns) {
                if (!longs.empty()) ++fairness.consecutive_short;
                for (const auto& s : shorts) plan.push_back({s.request_id, s.remaining_tokens, true});
            } else if (!longs.empty()) {
                fairness.consecutive_short = 0;
                plan.push_back({longs[0].request_id, std::min(kChunk, longs[0].remaining_tokens), false});
            }
        }

        for (const auto& sl : plan) agents[sl.request_id - 1].wait_turns = 0;
        const auto groups = ds41::group_prefill_slices(
            plan, kChunk, /*batch_prefill_enabled=*/true,
            batch_cap, /*max_slice_tokens=*/kShort, nullptr, /*batch_invariant=*/true, nullptr, batch_cap);

        std::vector<uint64_t> step_completed;
        for (const auto& grp : groups) {
            ++total_groups;
            clock_ms += model_forward_ms(grp.total_tokens, grp.is_batched);
            for (size_t k = 0; k < grp.count; ++k) {
                const auto& sl = plan[grp.start_idx + k];
                auto& a = agents[sl.request_id - 1];
                a.remaining -= sl.chunk_tokens;
                if (a.remaining <= 0) {
                    a.remaining = 0;
                    if (early_per_group_emit) {
                        a.ttft_ms = clock_ms;
                    } else {
                        step_completed.push_back(a.id);
                    }
                }
            }
        }
        if (active_decoders > 0) {
            clock_ms += kDecodeStepMs;
        }
        if (!early_per_group_emit) {
            for (uint64_t id : step_completed) {
                agents[id - 1].ttft_ms = clock_ms;
            }
        }
        active_decoders = 0;
        for (const auto& a : agents) {
            if (a.remaining == 0) ++active_decoders;
        }
    }

    std::vector<double> ttfts;
    ttfts.reserve(agents.size());
    for (const auto& a : agents) {
        CHECK(a.ttft_ms > 0.0, "every agent must complete prefill");
        ttfts.push_back(a.ttft_ms);
    }
    std::sort(ttfts.begin(), ttfts.end());
    const size_t n = ttfts.size();
    const double p50 = 0.5 * (ttfts[(n - 1) / 2] + ttfts[n / 2]);
    return {p50, ttfts.back(), steps, total_groups};
}

void test_64_agent_mixed_and_cached_tail_simulation() {
    // Workload A: 64-agent Mixed burst (short + cached-tail + medium + long)
    std::vector<SimAgent> mixed;
    for (uint64_t i = 1; i <= 64; ++i) {
        if (i <= 24) {
            // Interleaved longer-first IDs (480 down to 64) to stress head-of-line blocking
            const int32_t tok = (i % 2 == 1) ? 480 : 96;
            mixed.push_back({i, tok, tok, false});
        } else if (i <= 44) {
            // 20 cached-prefix follow-ups (32K prefix, 140..360 remaining tokens)
            const int32_t rem = 140 + static_cast<int32_t>((i - 25) * 11);
            mixed.push_back({i, 32768 + rem, rem, true});
        } else if (i <= 56) {
            // 12 medium prompts (1K..2K)
            const int32_t tok = 1024 + static_cast<int32_t>((i - 45) * 96);
            mixed.push_back({i, tok, tok, false});
        } else {
            // 8 long prompts (4K..12K)
            const int32_t tok = 4096 + static_cast<int32_t>((i - 57) * 1024);
            mixed.push_back({i, tok, tok, false});
        }
    }

    const auto base_m = run_64_agent_sim(mixed, 2048, /*remaining_aware=*/false, /*early_emit=*/false);
    const auto cand_4k = run_64_agent_sim(mixed, 4096, /*remaining_aware=*/true, /*early_emit=*/true);
    const auto cand_8k = run_64_agent_sim(mixed, 8192, /*remaining_aware=*/true, /*early_emit=*/true);

    std::printf("  [64-agent Mixed] base(2048): p50=%.1fms max=%.1fms (groups=%d) | "
                "cand(4096): p50=%.1fms max=%.1fms (groups=%d) | "
                "cand(8192): p50=%.1fms max=%.1fms (groups=%d)\n",
                base_m.p50_ms, base_m.max_ms, base_m.groups,
                cand_4k.p50_ms, cand_4k.max_ms, cand_4k.groups,
                cand_8k.p50_ms, cand_8k.max_ms, cand_8k.groups);
    CHECK(cand_4k.max_ms < base_m.max_ms * 0.70, "cap=4096 must slash 64-agent Mixed max TTFT by >30%");
    CHECK(cand_8k.max_ms < base_m.max_ms * 0.68 && cand_8k.max_ms < cand_4k.max_ms,
          "cap=8192 must slash 64-agent Mixed max TTFT by >32% and beat cap=4096");
    CHECK(cand_4k.p50_ms <= base_m.p50_ms && cand_4k.p50_ms <= 810.0, "cap=4096 must keep Mixed 64 p50 <= 810ms");
    CHECK(cand_8k.p50_ms <= base_m.p50_ms && cand_8k.p50_ms <= 810.0, "cap=8192 must keep Mixed 64 p50 <= 810ms");

    // Workload B: 64-agent Cached-Prefix Follow-up burst (64 x 300 remaining on 32K cached prefix)
    std::vector<SimAgent> cached64;
    for (uint64_t i = 1; i <= 64; ++i) cached64.push_back({i, 32768 + 300, 300, true});
    const auto c64_base = run_64_agent_sim(cached64, 2048, false, false);
    const auto c64_2k = run_64_agent_sim(cached64, 2048, true, true);
    const auto c64_4k = run_64_agent_sim(cached64, 4096, true, true);
    const auto c64_8k = run_64_agent_sim(cached64, 8192, true, true);

    std::printf("  [64-agent Cached-Tail 64x300] base(64 solo): p50=%.1fms max=%.1fms (groups=%d) | "
                "2048: p50=%.1fms max=%.1fms (groups=%d) | 4096: p50=%.1fms max=%.1fms (groups=%d) | "
                "8192: p50=%.1fms max=%.1fms (groups=%d)\n",
                c64_base.p50_ms, c64_base.max_ms, c64_base.groups,
                c64_2k.p50_ms, c64_2k.max_ms, c64_2k.groups,
                c64_4k.p50_ms, c64_4k.max_ms, c64_4k.groups,
                c64_8k.p50_ms, c64_8k.max_ms, c64_8k.groups);
    CHECK(c64_base.groups == 64 && c64_2k.groups == 11 && c64_4k.groups == 5 && c64_8k.groups == 3,
          "64x300 sweep reduction must be 64 -> 11 -> 5 -> 3");
    CHECK(c64_8k.max_ms < c64_base.max_ms * 0.15, "8192 cached-tail max TTFT must drop by >85% vs 64 solo");

    // Workload C: 64-agent Mixed short burst (32 x 512 followed by 32 x 64)
    std::vector<SimAgent> short64;
    for (uint64_t i = 1; i <= 32; ++i) short64.push_back({i, 512, 512, false});
    for (uint64_t i = 33; i <= 64; ++i) short64.push_back({i, 64, 64, false});
    const auto s64_base = run_64_agent_sim(short64, 2048, false, false);
    const auto s64_4k = run_64_agent_sim(short64, 4096, true, true);
    const auto s64_8k = run_64_agent_sim(short64, 8192, true, true);
    std::printf("  [64-agent Short 32x512+32x64] base: p50=%.1fms max=%.1fms | "
                "4096: p50=%.1fms max=%.1fms | 8192: p50=%.1fms max=%.1fms\n",
                s64_base.p50_ms, s64_base.max_ms,
                s64_4k.p50_ms, s64_4k.max_ms,
                s64_8k.p50_ms, s64_8k.max_ms);
    CHECK(s64_4k.p50_ms < s64_base.p50_ms * 0.30, "SRTF short ordering must slash p50 on mixed short burst");
    CHECK(s64_8k.max_ms < s64_base.max_ms * 0.60, "cap=8192 must cut mixed short max TTFT by >40%");

    std::printf("[PASS] test_64_agent_mixed_and_cached_tail_simulation\n");
}

void test_early_per_group_emission_bit_exact_invariants() {
    namespace ep = ds41::early_publish;
    using Tok = ds41_step_token_t;

    std::mt19937 rng(6401u);
    for (int trial = 0; trial < 2000; ++trial) {
        const int num_groups = 2 + static_cast<int>(rng() % 10u);
        std::vector<Tok> reference;
        std::vector<Tok> produced;
        std::vector<Tok> early_buf;
        std::map<uint64_t, std::vector<int32_t>> got, want;
        std::map<uint64_t, int> emit_group;
        std::map<uint64_t, bool> finished;
        uint64_t next_req = 1;

        for (int g = 0; g < num_groups; ++g) {
            const int batch_n = 1 + static_cast<int>(rng() % 8u);
            for (int k = 0; k < batch_n; ++k) {
                const uint64_t id = next_req++;
                const bool fin = (rng() % 5u) == 0u; // covers max_tokens==1 & EOS
                const Tok t{id, static_cast<int32_t>(rng() % 129280u),
                            static_cast<uint8_t>(fin ? 1 : 0), static_cast<uint8_t>(fin ? 2 : 0), 0, 0};
                reference.push_back(t);
                produced.push_back(t);
                finished[id] = fin;
            }
            // Per-group early publish immediately at end of group g (before group g+1 starts!)
            const size_t n_early = ep::take_publishable(produced, early_buf);
            CHECK(n_early == early_buf.size(), "take_publishable count matches early_buf size");
            for (const Tok& t : early_buf) {
                CHECK(t.is_finished == 0u, "terminal tokens must stay until step release");
                CHECK(emit_group.find(t.request_id) == emit_group.end(), "no duplicate early emit");
                emit_group[t.request_id] = g;
                got[t.request_id].push_back(t.token_id);
            }
        }
        // Final step return drains remaining (terminal) tokens
        for (const Tok& t : produced) {
            CHECK(t.is_finished != 0u, "every non-terminal token must have been published per-group");
            got[t.request_id].push_back(t.token_id);
        }
        for (const Tok& t : reference) {
            want[t.request_id].push_back(t.token_id);
        }
        CHECK(got == want, "early per-group emission must be 100% bit-identical to end-of-step emission");
    }

    std::printf("[PASS] test_early_per_group_emission_bit_exact_invariants\n");
}

void test_edge_cases_cancel_prefix_share_chunk_boundaries_1spark_4spark() {
    const ds41::PrefillOrder srtf{true};

    // 1. Mid-prefill cancellation: cancelling a slot mid-burst leaves remaining slots intact
    //    with exact chunk boundaries.
    std::vector<ds41::PrefillQueueItem> q;
    for (uint64_t id = 1; id <= 8; ++id) {
        q.push_back({id, 32768, 32768, 0, 0, id});
    }
    // Cancel request 1 after its first 16K chunk
    q[0].remaining_tokens = 0; // cancelled / removed
    const auto p_after_cancel = ds41::plan_interleaved_prefill(q, 16384, 512, 64, nullptr, srtf);
    CHECK(p_after_cancel.size() == 1u && p_after_cancel[0].request_id == 2u &&
              p_after_cancel[0].chunk_tokens == 16384,
          "cancelled request must be skipped without perturbing remaining 16K boundaries");

    // 2. Prefix-share followers (unblock_tokens): leader takes priority over non-leaders
    std::vector<ds41::PrefillQueueItem> ps_q;
    ps_q.push_back({1, 65536, 65536, 0, /*unblock_tokens=*/16384, 1});
    ps_q.push_back({2, 2048, 2048, 5, /*unblock_tokens=*/0, 2});
    const auto p_lead = ds41::plan_interleaved_prefill(ps_q, 16384, 512, 64, nullptr, srtf);
    CHECK(p_lead.size() == 1u && p_lead[0].request_id == 1u && p_lead[0].chunk_tokens == 16384,
          "prefix-share leader must keep priority over non-leaders");

    // 3. Chunked prefill boundaries are 100% invariant to DS41_PREFILL_BATCH_CAP (0, 1024, 4096, 8192)
    for (int cap : {0, 1024, 2048, 4096, 8192}) {
        const int eff = cap > 0 ? cap : ds41::kPrefillBatchMaxRows;
        std::vector<ds41::PrefillQueueItem> long_q{{99, 50000, 50000, 0, 0, 1}};
        int32_t done = 0;
        std::vector<int32_t> chunks;
        while (long_q[0].remaining_tokens > 0) {
            const auto pl = ds41::plan_interleaved_prefill(long_q, 16384, 512, 64, nullptr, srtf);
            const auto grps = ds41::group_prefill_slices(pl, 16384, true, eff, 512, nullptr, true, nullptr, eff);
            CHECK(grps.size() == 1u && !grps[0].is_batched, "long chunk must stay single-slot");
            chunks.push_back(grps[0].total_tokens);
            done += grps[0].total_tokens;
            long_q[0].remaining_tokens -= grps[0].total_tokens;
        }
        CHECK(done == 50000 && chunks == std::vector<int32_t>({16384, 16384, 16384, 848}),
              "long prompt chunk boundaries must be invariant to DS41_PREFILL_BATCH_CAP");
    }

    // 4. Single-slot / 1-Spark (`one_group = true` preserves arrival order; `micro_cont` stays solo)
    ds41::PrefillOrder one_spark{true};
    one_spark.one_group = true;
    std::vector<ds41::PrefillQueueItem> s1_q;
    s1_q.push_back({10, 400, 400, 0, 0, /*arrival=*/1});
    s1_q.push_back({20, 64, 64, 0, 0, /*arrival=*/2});
    const auto p_1s = ds41::plan_interleaved_prefill(s1_q, 16384, 512, 64, nullptr, one_spark);
    CHECK(p_1s.size() == 2u && p_1s[0].request_id == 10u && p_1s[1].request_id == 20u,
          "1-Spark one_group must preserve arrival order to avoid starving older short prompts");

    // Solo micro_cont next to packable cold shorts stays solo even with cap=8192
    std::vector<ds41::PrefillSlicePlan> mix_plan{{1, 300, true}, {2, 300, true}, {3, 300, true}, {4, 300, true}};
    const std::vector<uint8_t> solo_mask{0, 1, 0, 0};
    const auto g_solo = ds41::group_prefill_slices(mix_plan, 16384, true, 8192, 512, &solo_mask, true, nullptr, 8192);
    CHECK(g_solo.size() == 3u && !g_solo[1].is_batched && g_solo[1].start_idx == 1u &&
              g_solo[2].is_batched && g_solo[2].count == 2u,
          "micro_cont solo slice must never batch even under cap=8192");

    // 5. Multi-turn prompt-end prefix provenance preservation (default cap=0 AND opt-in cap>0)
    {
        namespace pr = ds41::prefix_resume;
        constexpr int32_t kChunk = 16384;
        const pr::DispatchThresholds th{};
        auto short_tail_gate = [&](int cap, int32_t prefill_done, int32_t total, int32_t rem) -> bool {
            return (cap > 0 && prefill_done > 0 && total <= 2 * ds41::kIndexTopK && rem > 0 && rem <= 512);
        };

        // Case A: Default (DS41_PREFILL_BATCH_CAP=0): >16K prompt tail (16,384 + 200 = 16,584)
        // stays solo (`short_tail_ok == false`), preserves solo indexer kernels, and records full
        // prompt-end provenance (`relaxed_end == 16,584`) instead of stopping at 16,384!
        CHECK(!short_tail_gate(/*cap=*/0, /*prefill_done=*/16384, /*total=*/16584, /*rem=*/200),
              "default cap=0 must keep >16K prompt tails solo");
        CHECK(!short_tail_gate(/*cap=*/4096, /*prefill_done=*/16384, /*total=*/16584, /*rem=*/200),
              "even with cap=4096, >1024-token tails must stay solo for indexer parity & provenance");
        pr::Provenance pv_long{};
        pv_long.observe_prefill_chunk(0, 16384, 16584, kChunk, th, /*small_prefill_class=*/true);
        pv_long.observe_prefill_chunk(16384, 200, 16584, kChunk, th, /*small_prefill_class=*/true);
        CHECK(pv_long.relaxed_end == 16584,
              "solo >16K tail must advance relaxed_end to full prompt_len (16584), not stall at 16384");

        // Case B: Opt-in cap=4096 batched short prompt (500 tokens) and <=1024 continuation
        // (600 + 300 = 900) pack cleanly AND record exact prompt-end provenance in the batched loop!
        CHECK(short_tail_gate(/*cap=*/4096, /*prefill_done=*/600, /*total=*/900, /*rem=*/300),
              "cap>0 allows <=1024 short-context continuation to pack");
        CHECK(!short_tail_gate(/*cap=*/0, /*prefill_done=*/600, /*total=*/900, /*rem=*/300),
              "default cap=0 keeps all continuations on legacy solo path");
        pr::Provenance pv_batched{};
        pv_batched.observe_prefill_chunk(0, 600, 900, kChunk, th, /*small_prefill_class=*/true);
        pv_batched.observe_prefill_chunk(600, 300, 900, kChunk, th, /*small_prefill_class=*/true);
        CHECK(pv_batched.relaxed_end == 900,
              "batched cap>0 continuation must advance relaxed_end to full prompt_len (900)");
    }

    // 6. Source-level pins verifying engine & runtime wiring
    auto slurp = [](const char* path) -> std::string {
        std::ifstream in(path);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::string step = slurp("src/engine/12_step_tp4.cuh");
    const std::string fwd = slurp("src/runtime/29_decode_forward.cuh");
    const std::string api = slurp("src/engine/14_c_api.cuh");
    CHECK(step.find("item.short_tail_ok = (engine->prefill_batch_cap > 0 &&") != std::string::npos,
          "12_step_tp4.cuh must gate short_tail_ok behind prefill_batch_cap > 0");
    CHECK(step.find("total <= 2 * ds41::kIndexTopK") != std::string::npos,
          "12_step_tp4.cuh must restrict short_tail_ok to <= 2*kIndexTopK");
    const size_t prov_pos = step.find("ds41::prefix_resume::packed_batch_records_provenance(");
    CHECK(prov_pos != std::string::npos &&
              step.find("binv_batch_cap))", prov_pos) != std::string::npos,
          "12_step_tp4.cuh must record batched provenance using binv_batch_cap");
    CHECK(step.find("Emit completed first tokens of this prefill group immediately") != std::string::npos,
          "12_step_tp4.cuh must flush per-group early publish");
    CHECK(fwd.find("(!contiguous_single_slot && M <= prefill_batch_max_tokens_)") != std::string::npos,
          "29_decode_forward.cuh must extend binv_batch_sized only for multi-slot up to prefill_batch_max_tokens_");
    CHECK(api.find("fold_prefill_batch_cap_startup_agreement(") != std::string::npos,
          "14_c_api.cuh must fold DS41_PREFILL_BATCH_CAP into StartupAgreement");

    std::printf("[PASS] test_edge_cases_cancel_prefix_share_chunk_boundaries_1spark_4spark\n");
}

} // namespace

int main() {
    test_prefill_batch_cap_env_and_startup_agree();
    test_legacy_zero_cap_and_non_srtf_exact_equivalence();
    test_remaining_tokens_awareness_and_starvation_freedom();
    test_64_agent_mixed_and_cached_tail_simulation();
    test_early_per_group_emission_bit_exact_invariants();
    test_edge_cases_cancel_prefix_share_chunk_boundaries_1spark_4spark();
    std::printf("[ALL PASS] test_ttft64_batch_sched_host (%d checks)\n", g_checks);
    return 0;
}
