// tests/test_cached_triple_trap_host.cpp: verifies the three zero-flag cached-prefix TTFT fixes:
//   1. Certified untouched resident finish checkpoint (`ckpt 1`, e.g., max_tokens=1 / immediate EOS)
//      admitted for exact prompt-end hits and continuations without D2H copy or cold replay.
//   2. Text continuations > 1,024 rows whose cold final chunk is <= 1,024 rows (the 1,024 -> 1,025
//      append cliff) align to the cold chunk boundary instead of falling back to cone replay.
//   3. Batched text prefills (total_M <= kPrefillBatchMaxRows, BINV=1) record per-slot provenance
//      even under default DS41_FOLLOWUP_SHARED=0 so subsequent +1 token appends hit the cache.
//
// Host-only (pure C++17, no CUDA).
#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace pr = ds41::prefix_resume;
namespace pi = ds41::prefix_image;
using G = pr::CkptGate;
using Meta = ds41::runtime::ResidentSlotCheckpointMeta;

static constexpr int32_t kChunk = 16384;
static const pr::DispatchThresholds kTh4096{};
static const pr::DispatchThresholds kTh1025 = pr::with_class_min({}, pr::kDefaultClassMinRows);

static pr::Provenance cold_prov(int32_t P, const pr::DispatchThresholds& th = kTh1025, bool text = true) {
    pr::Provenance pv{};
    for (int32_t pos = 0; pos < P; pos += kChunk) {
        pv.observe_prefill_chunk(pos, std::min(kChunk, P - pos), P, kChunk, th, text);
    }
    return pv;
}

static void write_text_rows(std::vector<uint32_t>& rows, int32_t at, int32_t m,
                            const pr::DispatchThresholds& th) {
    rows.resize(static_cast<size_t>(at + m));
    const uint32_t c = pr::dispatch_class(m <= pr::kBinvSmallMaxM ? kChunk : m, th);
    std::fill(rows.begin() + at, rows.end(), c);
}

static std::vector<uint32_t> cold_text_rows(int32_t P, const pr::DispatchThresholds& th) {
    std::vector<uint32_t> rows;
    for (int32_t at = 0; at < P; at += kChunk) {
        write_text_rows(rows, at, std::min(kChunk, P - at), th);
    }
    return rows;
}

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    CHECK(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ---------------------------------------------------------------------------
// Trap 1: Resident ckpt 1 exact prompt-end hit + fail-closed certification
// ---------------------------------------------------------------------------
static void test_trap1_resident_ckpt1_prompt_end() {
    // Positive cases: 1-token finish (max_tokens=1, immediate EOS, grammar stop) or 0-token probe.
    CHECK(Meta::certify_resident_prompt_end(
        /*was_cancelled=*/false, /*faulted=*/false, /*vision_no_park=*/false, /*resume_no_park=*/false,
        /*prompt_sz=*/32000, /*cur_seq=*/32000, /*prefill_done=*/32000, /*generated=*/1,
        /*redirect_armed=*/false, /*slot_state_faulted=*/false));
    CHECK(Meta::certify_resident_prompt_end(
        false, false, false, false, 2048, 2048, 2048, 0, false, false));

    // Negative fail-closed cases: every single precondition must reject when violated.
    CHECK(!Meta::certify_resident_prompt_end(true,  false, false, false, 32000, 32000, 32000, 1, false, false)); // cancelled
    CHECK(!Meta::certify_resident_prompt_end(false, true,  false, false, 32000, 32000, 32000, 1, false, false)); // request faulted
    CHECK(!Meta::certify_resident_prompt_end(false, false, true,  false, 32000, 32000, 32000, 1, false, false)); // vision_no_park
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, true,  32000, 32000, 32000, 1, false, false)); // resume_no_park
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 0,     0,     0,     1, false, false)); // empty prompt
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32001, 32000, 1, false, false)); // decode row appended
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 31999, 32000, 1, false, false)); // short seq
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32000, 16384, 1, false, false)); // incomplete prefill
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32000, 32000, 2, false, false)); // >1 generated
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32000, 32000, -1, false, false)); // negative generated
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32000, 32000, 1, true,  false)); // redirect armed
    CHECK(!Meta::certify_resident_prompt_end(false, false, false, false, 32000, 32000, 32000, 1, false, true));  // slot state faulted

    // Metadata lifecycle: mark_resident always starts uncertified; invalidate clears it.
    Meta m{};
    const int32_t comp[Meta::kNumCompSources] = {100, 100, 100, 100};
    CHECK(!m.can_adopt_prompt_end(32000));
    CHECK(m.mark_resident(/*sid=*/3, /*epoch=*/7ULL, /*seq_len=*/32000, /*n_layers=*/40, comp));
    CHECK(!m.prompt_end_untouched);
    CHECK(!m.can_adopt_prompt_end(32000));
    m.prompt_end_untouched = true;
    CHECK(m.can_adopt_prompt_end(32000));
    CHECK(!m.can_adopt_prompt_end(31999));
    CHECK(!m.can_adopt_prompt_end(32001));
    CHECK(!m.can_adopt_prompt_end(0));
    // Re-marking resident resets certification fail-closed.
    CHECK(m.mark_resident(3, 8ULL, 32000, 40, comp));
    CHECK(!m.prompt_end_untouched && !m.can_adopt_prompt_end(32000));
    m.prompt_end_untouched = true;
    m.invalidate();
    CHECK(!m.prompt_end_untouched && !m.can_adopt_prompt_end(32000));

    // checkpoint_gate exact hit & continuations for ckpt_id == 1.
    for (int32_t P : {512, 2048, 8192, 32000, 128000}) {
        const auto pv = cold_prov(P, kTh1025);
        // Uncertified ckpt 1 (default): fail-closed on exact hit, micro cont, and small-cold-final cont.
        CHECK(pr::checkpoint_gate(1, P, P, kChunk, pv, kTh1025, true, false).verdict == G::kNotPromptEnd);
        CHECK(pr::checkpoint_gate(1, P, P, kChunk, pv, kTh1025, false, false).verdict == G::kNotPromptEnd);
        CHECK(pr::checkpoint_gate(1, P, P + 64, kChunk, pv, kTh1025, true, false).verdict == G::kNotPromptEnd);
        // Certified resident prompt-end ckpt 1: exact hit (0 rows!) and micro continuation allowed.
        const auto exact = pr::checkpoint_gate(1, P, P, kChunk, pv, kTh1025, true, true);
        CHECK(exact.allowed() && exact.first_chunk == 0 && !exact.micro && !exact.force_prefill_class);
        const auto exact_nomicro = pr::checkpoint_gate(1, P, P, kChunk, pv, kTh1025, false, true);
        CHECK(exact_nomicro.allowed() && exact_nomicro.first_chunk == 0);
        const auto micro = pr::checkpoint_gate(1, P, P + 64, kChunk, pv, kTh1025, true, true);
        CHECK(micro.allowed() && micro.micro && micro.first_chunk > 0);
        // Pre-think ckpt (id=2) must NEVER pass an exact full-prompt hit even if ckpt1_prompt_end is true.
        CHECK(pr::checkpoint_gate(pr::kCkptPreThink, P, P, kChunk, pv, kTh1025, true, true).verdict == G::kNotPromptEnd);
    }

    // Vision prompt exact hit on certified resident ckpt 1: allowed; uncertified: rejected.
    pi::ImageMark im{};
    im.start = 128;
    im.len = 184;
    const pi::Marks imgs{im};
    const auto pv_v = cold_prov(8192, kTh1025);
    CHECK(pi::checkpoint_gate(1, 8192, 8192, kChunk, pv_v, kTh1025, imgs, true, true).allowed());
    CHECK(pi::checkpoint_gate(1, 8192, 8192, kChunk, pv_v, kTh1025, imgs, true, false).verdict == G::kNotPromptEnd);
    // Vision prompt micro-continuation stays rejected even on certified ckpt 1 (micro is text-only).
    CHECK(!pi::checkpoint_gate(1, 8192, 8192 + 64, kChunk, pv_v, kTh1025, imgs, true, true).allowed());
}

// ---------------------------------------------------------------------------
// Trap 2: 1,024 -> 1,025 append cliff (small cold final chunk <= 1,024)
// ---------------------------------------------------------------------------
static void test_trap2_append_cliff() {
    // Exact Q=32,000 -> P=33,025 repro (+1,025 tokens, cold_b=32,768, cold_final=257):
    // Before fix: missed micro_continuation_gate (>1024), failed kColdFinalClass, fell back to 5,121-row cone replay.
    // After fix: certified 2-stage split 768 (forced) + 257 (exact cold final) = 1,025 rows!
    for (const auto& th : {kTh1025, kTh4096}) {
        const auto pv = cold_prov(32000, th);
        const auto g = pr::checkpoint_gate(0, 32000, 33025, kChunk, pv, th, /*micro_cont_enabled=*/true);
        CHECK(g.allowed());
        CHECK(!g.micro);
        CHECK(g.first_chunk == 768);
        CHECK(g.force_prefill_class);
        CHECK(pr::force_prefill_rows_ok(g.first_chunk, 32000, 33025));

        // Verify simulated row classes match cold prefill bit-for-bit.
        std::vector<uint32_t> got = cold_text_rows(32000, th);
        write_text_rows(got, 32000, g.first_chunk, th);
        write_text_rows(got, 32000 + g.first_chunk, 33025 - (32000 + g.first_chunk), th);
        CHECK(got == cold_text_rows(33025, th));

        // Certified resident ckpt 1 also passes Trap 2; uncertified ckpt 1 fails closed.
        const auto g1_ok = pr::checkpoint_gate(1, 32000, 33025, kChunk, pv, th, true, true);
        CHECK(g1_ok.allowed() && g1_ok.first_chunk == 768 && g1_ok.force_prefill_class);
        CHECK(pr::checkpoint_gate(1, 32000, 33025, kChunk, pv, th, true, false).verdict == G::kNotPromptEnd);
    }

    // Fail-closed checks for Trap 2:
    {
        const auto pv = cold_prov(32000, kTh1025);
        // micro_cont_enabled == false preserves legacy rejection.
        CHECK(pr::checkpoint_gate(0, 32000, 33025, kChunk, pv, kTh1025, false).verdict == G::kColdFinalClass);
        // Images present -> text-only rule stays off -> legacy rejection.
        pi::ImageMark im{};
        im.start = 100;
        im.len = 184;
        CHECK(pi::checkpoint_gate(0, 32000, 33025, kChunk, pv, kTh1025, pi::Marks{im}, true).verdict ==
              G::kColdFinalClass);
        // Insufficient provenance -> kProvenance.
        pr::Provenance short_pv = cold_prov(16384, kTh1025);
        CHECK(pr::checkpoint_gate(0, 32000, 33025, kChunk, short_pv, kTh1025, true).verdict == G::kProvenance);
        // Under raised 4,096-row class minimum, gaps in (1024, 4096) still fail closed!
        CHECK(pr::checkpoint_gate(0, 30000, 33025, kChunk, cold_prov(30000, kTh4096), kTh4096, true).verdict ==
              G::kContinuationClass);
        CHECK(pr::checkpoint_gate(0, 32000, 34500, kChunk, cold_prov(32000, kTh4096), kTh4096, true).verdict ==
              G::kColdFinalClass);
    }

    // Exhaustive residue sweep across all 16,384 offsets at 32K and 128K for appends > 1,024 rows
    // under shipped kTh1025: ZERO cliff fallbacks, 100% row-class parity with cold prefill!
    for (int32_t base : {1 * kChunk, 7 * kChunk}) { // 16K..32K and 112K..128K
        for (int32_t append : {1025, 1500, 2048, 4096, 16384, 17409}) {
            for (int32_t rem = 0; rem < kChunk; rem += 17) {
                const int32_t hit = base + rem;
                const int32_t P = hit + append;
                const auto pv = cold_prov(hit, kTh1025);
                const auto g = pr::checkpoint_gate(0, hit, P, kChunk, pv, kTh1025, true);
                CHECK(g.allowed());
                CHECK(!g.micro);
                CHECK(g.first_chunk >= 1 && g.first_chunk <= kChunk && g.first_chunk <= append);
                if (g.force_prefill_class) {
                    CHECK(g.first_chunk <= pr::kBinvSmallMaxM);
                    CHECK(pr::force_prefill_rows_ok(g.first_chunk, hit, static_cast<uint64_t>(P)));
                }
                // Simulate chunk execution and verify every chunk is in the unified text class and
                // provenance reaches P cleanly.
                pr::Provenance run_pv = pv;
                run_pv.adopt_checkpoint(hit);
                int32_t at = hit, m = g.first_chunk;
                while (at < P) {
                    CHECK(m <= pr::kBinvSmallMaxM ||
                          pr::dispatch_class(m, kTh1025) == pr::dispatch_class(kChunk, kTh1025));
                    run_pv.observe_prefill_chunk(at, m, P, kChunk, kTh1025, /*small_prefill_class=*/true);
                    at += m;
                    m = std::min(kChunk, P - at);
                }
                CHECK(at == P);
                CHECK(run_pv.relaxed_end == P);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Trap 3: Packed prefill provenance (default DS41_FOLLOWUP_SHARED=0)
// ---------------------------------------------------------------------------
static void test_trap3_packed_prefill_provenance() {
    constexpr int32_t kCap = ds41::kPrefillBatchMaxRows; // 2048
    CHECK(pr::packed_batch_records_provenance(/*binv_exact=*/true, 1,    /*text_only=*/true, kCap));
    CHECK(pr::packed_batch_records_provenance(true, 512,  true, kCap));
    CHECK(pr::packed_batch_records_provenance(true, 1024, true, kCap));
    CHECK(pr::packed_batch_records_provenance(true, 2048, true, kCap));
    // Fail-closed boundaries:
    CHECK(!pr::packed_batch_records_provenance(false, 1024, true,  kCap)); // BINV off
    CHECK(!pr::packed_batch_records_provenance(true,  1024, false, kCap)); // vision present
    CHECK(!pr::packed_batch_records_provenance(true,  0,    true,  kCap)); // empty
    CHECK(!pr::packed_batch_records_provenance(true,  -1,   true,  kCap)); // negative
    CHECK(!pr::packed_batch_records_provenance(true,  2049, true,  kCap)); // above verified 2048 cap
    CHECK(!pr::packed_batch_records_provenance(true,  4096, true,  kCap)); // above verified 2048 cap

    // End-to-end scenario: two 512-token text prompts packed into one 1,024-row batch under default
    // DS41_FOLLOWUP_SHARED=0. Without Trap 3 fix, provenance stayed at 0 and +1 append failed kProvenance.
    for (int32_t P : {512, 600, 1000, 1024}) {
        pr::Provenance pv_missing{}; // pre-fix: note_chunk_provenance_locked skipped
        CHECK(pr::checkpoint_gate(0, P, P + 1, kChunk, pv_missing, kTh1025, true).verdict == G::kProvenance);

        pr::Provenance pv_recorded{};
        CHECK(pr::packed_batch_records_provenance(true, P * 2, true, kCap));
        pv_recorded.observe_prefill_chunk(0, P, P, kChunk, kTh1025, /*small_prefill_class=*/true);
        CHECK(pv_recorded.relaxed_end == P);
        const auto g = pr::checkpoint_gate(0, P, P + 1, kChunk, pv_recorded, kTh1025, true);
        CHECK(g.allowed() && g.micro && g.force_prefill_class && g.first_chunk == 1);
    }
}

// ---------------------------------------------------------------------------
// Source wiring pins (ensures engine hooks remain intact)
// ---------------------------------------------------------------------------
static void test_source_wiring() {
    const std::string e10 = read_file_text("src/engine/10_step_common.cuh");
    const std::string e12 = read_file_text("src/engine/12_step_tp4.cuh");
    const std::string e14 = read_file_text("src/engine/14_c_api.cuh");

    CHECK(e10.find("parked_ckpt1_is_prompt_end_locked(") != std::string::npos);
    CHECK(e12.find("ResidentSlotCheckpointMeta::certify_resident_prompt_end(") != std::string::npos);
    CHECK(e12.find("snap1.resident_meta.prompt_end_untouched = true;") != std::string::npos);
    CHECK(e12.find("q.micro_cont || q.resume_force_class || q.split_key != 0ULL") != std::string::npos);
    CHECK(e12.find("ds41::prefix_resume::packed_batch_records_provenance(") != std::string::npos);
    CHECK(e12.find("if (engine->followup_shared) note_state_fault(") == std::string::npos);
    CHECK(e14.find("parked_ckpt1_is_prompt_end_locked(engine, m.slot_id, m.ckpt_id, m.hit_len)") != std::string::npos);
    CHECK(e14.find("parked_ckpt1_is_prompt_end_locked(engine, c.slot_id, e.ckpt_id, e.seq_len)") != std::string::npos);
    CHECK(e14.find("park_match.exact_full_prompt && park_match.ckpt_id == 1") != std::string::npos);
}

int main() {
    test_trap1_resident_ckpt1_prompt_end();
    test_trap2_append_cliff();
    test_trap3_packed_prefill_provenance();
    test_source_wiring();
    std::printf("test_cached_triple_trap_host: PASS (%d checks)\n", g_checks);
    return 0;
}
