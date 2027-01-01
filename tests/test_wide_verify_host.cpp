// tests/test_wide_verify_host.cpp — Exhaustive host verification for wide speculative verification
// (ds41_wide_verify.hpp + EditCopy::propose_wide).
#include "ds41_wide_verify.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_staged_swa.hpp"
#include "edit_copy_toy.hpp"

static_assert(ds41::wide_verify::kWideWhyInside == ds41::edit_copy::kInside);
static_assert(ds41::wide_verify::kWideWhyLiteralMed == ds41::edit_copy::kLiteral + 2);
static_assert(ds41::wide_verify::kWideWhyLiteralHigh == ds41::edit_copy::kLiteral + 3);
static_assert(ds41::wide_verify::kWideWhyEditHigh == ds41::edit_copy::kEdit + 2);

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::wide_verify;
using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s — ", __FILE__, __LINE__, #cond);               \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

// ============================================================================
// 1. Env config parser (DS41_WIDE_VERIFY_MAX_M)
// ============================================================================

void test_env_config() {
    ::unsetenv("DS41_WIDE_VERIFY_MAX_M");
    {
        const auto c4 = WideVerifyConfig::from_env(false, 4);
        CHECK(c4.max_m == 2048 && c4.enabled(), "W=4 unset must default to 2048");
        const auto c3 = WideVerifyConfig::from_env(false, 3);
        CHECK(c3.max_m == 1024 && c3.enabled(), "W=3 unset must default to 1024");
        for (int w : {1, 2}) {
            const auto cw = WideVerifyConfig::from_env(false, w);
            CHECK(cw.max_m == 0 && !cw.enabled(), "W=%d unset must default to 0", w);
        }
    }
    CHECK(WideVerifyConfig::parse(nullptr, false, 4).max_m == 2048, "W=4 null -> 2048");
    CHECK(WideVerifyConfig::parse("", false, 4).max_m == 2048, "W=4 empty -> 2048");
    CHECK(WideVerifyConfig::parse(nullptr, false, 3).max_m == 1024, "W=3 null -> 1024");
    CHECK(WideVerifyConfig::parse("", false, 3).max_m == 1024, "W=3 empty -> 1024");
    CHECK(WideVerifyConfig::parse(nullptr, false, 2).max_m == 0, "W=2 null -> 0");
    CHECK(WideVerifyConfig::parse("", false, 2).max_m == 0, "W=2 empty -> 0");

    const int32_t valid[] = {0, 256, 384, 512, 768, 1024, 1536, 2048};
    const uint64_t base_digest = 0xCBF29CE484222325ULL;
    std::vector<uint64_t> digests;
    for (int32_t v : valid) {
        const std::string s = std::to_string(v);
        ::setenv("DS41_WIDE_VERIFY_MAX_M", s.c_str(), 1);
        const auto c = WideVerifyConfig::from_env();
        CHECK(c.max_m == v && c.enabled() == (v > 0), "valid value %d", v);
        const uint64_t d = c.fold_startup_agreement(base_digest);
        if (v == 0) {
            CHECK(d == base_digest, "off must leave startup digest unchanged");
        } else {
            CHECK(d != base_digest, "enabled %d must fold into startup digest", v);
            for (uint64_t prev : digests) CHECK(d != prev, "distinct startup digest for %d", v);
            digests.push_back(d);
        }
    }

    const char* invalid[] = {
        "-1", "-512", "1", "64", "128", "192", "193", "255", "257", "383", "385",
        "511", "513", "767", "769", "1023", "1025", "1535", "1537", "2047", "2049", "4096", "999999999999",
        "512x", " 512", "512 ", "+512", "on", "off", "true", "false", "abc", "0x200",
    };
    for (const char* bad : invalid) {
        const auto c4 = WideVerifyConfig::parse(bad, /*warn=*/false, 4);
        CHECK(c4.max_m == 2048 && c4.enabled(), "W=4 invalid '%s' must keep default 2048", bad);
        const auto c3 = WideVerifyConfig::parse(bad, /*warn=*/false, 3);
        CHECK(c3.max_m == 1024 && c3.enabled(), "W=3 invalid '%s' must keep default 1024", bad);
        const auto c2 = WideVerifyConfig::parse(bad, /*warn=*/false, 2);
        CHECK(c2.max_m == 0 && !c2.enabled(), "W=2 invalid '%s' must keep default 0", bad);
    }

    // Exercise warning path once via from_env() and restore clean env.
    ::setenv("DS41_WIDE_VERIFY_MAX_M", "999", 1);
    CHECK(WideVerifyConfig::from_env(/*warn=*/false, 4).max_m == 2048, "W=4 from_env invalid -> 2048");
    CHECK(WideVerifyConfig::from_env(/*warn=*/false, 3).max_m == 1024, "W=3 from_env invalid -> 1024");
    CHECK(WideVerifyConfig::from_env(/*warn=*/false, 2).max_m == 0, "W=2 from_env invalid -> 0");
    ::unsetenv("DS41_WIDE_VERIFY_MAX_M");
}

// ============================================================================
// 2. POD invariants, payload sizing, and KV page math
// ============================================================================

void test_pod_and_sizing() {
    CHECK(sizeof(WideRun) == 24u && alignof(WideRun) == 4u, "WideRun size/align");
    CHECK(sizeof(WideJournalEntry) == 48u && alignof(WideJournalEntry) == 8u, "WideJournalEntry size/align");
    CHECK(sizeof(WideWireSampleParams) == 24u, "WideWireSampleParams size");
    CHECK(sizeof(WideFinishItem) == 8u, "WideFinishItem size");

    CHECK(device_payload_bytes(256u, 1u) == 12058648u, "device payload (256,1)");
    CHECK(device_payload_bytes(512u, 1u) == 24117272u, "device payload (512,1)");
    CHECK(device_payload_bytes(1024u, 64u) == 40960u * 1024u + 12288u * 544u + 24u * 64u, "device payload (1024,64)");
    CHECK(device_payload_bytes(1024u, 128u) == 49024000u, "device payload (1024,128)");
    CHECK(device_payload_bytes(2048u, 128u) == 97258496u, "device payload (2048,128)");
    CHECK(device_payload_bytes(0u, 1u) == 0u && device_payload_bytes(1u, 0u) == 0u, "zero dims rejected");
    CHECK(device_payload_bytes(2049u, 1u) == 0u && device_payload_bytes(512u, 129u) == 0u, "oversize dims rejected");

    CHECK(host_payload_bytes(512u, 1u, false) == 72u, "worker host payload (512,1)");
    CHECK(host_payload_bytes(512u, 1u, true) == 6728u, "leader host payload (512,1)");
    CHECK(host_payload_bytes(1024u, 128u, false) == 9216u, "worker host payload (1024,128)");
    CHECK(host_payload_bytes(1024u, 128u, true) == 22528u, "leader host payload (1024,128)");
    CHECK(host_payload_bytes(2048u, 128u, true) == 35840u, "leader host payload (2048,128)");

    // Page-aligned 512-input and 1024-input passes across the 4 KV sources (ratios 2,2,2,1).
    int32_t pages_512 = 0, pages_1024 = 0;
    for (int s = 0; s < kWideNumKvSources; ++s) {
        const int r = ds41::kKvCompressRatios[s];
        pages_512  += kv_incremental_pages(0, 0, 512, r);
        pages_1024 += kv_incremental_pages(0, 0, 1024, r);
    }
    CHECK(pages_512 == 20, "512-input pass needs 20 pages, got %d", pages_512);
    CHECK(pages_1024 == 40, "1024-input pass needs 40 pages, got %d", pages_1024);

    // Partial page retention on rollback: never shrinks into a surviving partial page.
    CHECK(kv_keep_pages(0, 1) == 0 && kv_keep_pages(1, 1) == 1 && kv_keep_pages(64, 1) == 1 && kv_keep_pages(65, 1) == 2,
          "ratio-1 keep pages");
    CHECK(kv_keep_pages(0, 2) == 0 && kv_keep_pages(1, 2) == 0 && kv_keep_pages(2, 2) == 1 &&
              kv_keep_pages(128, 2) == 1 && kv_keep_pages(129, 2) == 1 && kv_keep_pages(130, 2) == 2,
          "ratio-2 keep pages");
    CHECK(kv_reserve_end(127, 1, 2) == 64 && kv_reserve_end(127, 2, 2) == 64 && kv_reserve_end(127, 3, 2) == 65,
          "ratio-2 odd-base reserve_end");
    CHECK(kv_reserve_end(INT32_MAX, 1, 1) == -1 && kv_reserve_end(0, 1, 3) == -1 && kv_keep_pages(-1, 1) == -1,
          "invalid/overflow KV math rejected");
}

// ============================================================================
// 3. Exhaustive staged-SWA & deferred-carry verification
//    All n = 1..512, all keep = 0..n at bases {0, 1, 63, 64, 127, 128, 129, 256, 257}
// ============================================================================

void test_staged_swa_and_carry_exhaustive() {
    const int32_t bases[] = {0, 1, 63, 64, 127, 128, 129, 256, 257};
    constexpr uint32_t kPrefixTag = 0x10000000u;
    constexpr uint32_t kStageTag  = 0x20000000u;
    constexpr uint32_t kDeadTag   = 0xDEADBEEFu;

    uint64_t total_cases = 0;

    for (int32_t base : bases) {
        // Initialize committed prefix ring (positions < base) and incoming carry.
        std::array<uint32_t, kWideSwaWindow> init_ring{};
        init_ring.fill(0xFFFFFFFFu);
        for (int32_t p = 0; p < base; ++p) {
            init_ring[static_cast<size_t>(swa_ring_slot(p))] = kPrefixTag | static_cast<uint32_t>(p);
        }
        const int32_t  init_carry_pos     = (base & 1) ? (base - 1) : -1;
        const uint32_t init_carry_payload = (base & 1)
                                                ? (kPrefixTag | static_cast<uint32_t>(base - 1))
                                                : (base >= 2 ? (kPrefixTag | static_cast<uint32_t>(base - 2)) : kDeadTag);

        // Precompute unique staged values for all 512 possible rows starting at base.
        constexpr int32_t kMaxN = 512;
        constexpr int32_t kFirstOffset = 17;
        constexpr int32_t kEvenOffset  = 11;
        std::vector<uint32_t> stage_swa(static_cast<size_t>(kFirstOffset + kMaxN), 0xBAD00000u);
        std::vector<uint32_t> stage_even(static_cast<size_t>(kEvenOffset + kMaxN), 0xBAD10000u);

        for (int32_t n = 1; n <= kMaxN; ++n) {
            const int32_t e_cnt = even_count_for_run(base, n);
            WideRun run{3, base, kFirstOffset, n, kEvenOffset, 0};

            // Stage SWA and even records for this n.
            int32_t actual_evens = 0;
            for (int32_t j = 0; j < n; ++j) {
                const int32_t pos = base + j;
                stage_swa[static_cast<size_t>(run.first + j)] = kStageTag | static_cast<uint32_t>(pos);
                const int32_t ev_slot = even_record_slot(run, j);
                if ((pos & 1) == 0) {
                    const int32_t expected_slot = run.even_first + actual_evens;
                    if (ev_slot != expected_slot) {
                        CHECK(false, "even_record_slot mismatch base=%d n=%d j=%d got=%d want=%d",
                              base, n, j, ev_slot, expected_slot);
                        return;
                    }
                    stage_even[static_cast<size_t>(ev_slot)] = kStageTag | static_cast<uint32_t>(pos);
                    ++actual_evens;
                } else if (ev_slot != -1) {
                    CHECK(false, "odd pos got non -1 even slot base=%d j=%d", base, j);
                    return;
                }
            }
            if (actual_evens != e_cnt) {
                CHECK(false, "even count mismatch base=%d n=%d got=%d want=%d", base, n, actual_evens, e_cnt);
                return;
            }

            // Spot-check causal SWA window lookup on boundary queries for representative n values.
            if (n == 1 || n == 2 || n == 64 || n == 127 || n == 128 || n == 129 || n == 256 || n == 512) {
                const int32_t probe_js[] = {0, 1, 63, 64, 127, 128, n - 1};
                for (int32_t pj : probe_js) {
                    if (pj >= n) continue;
                    const int32_t q = base + pj;
                    const int32_t win_lo = swa_window_begin(q);
                    CHECK(swa_window_lookup(base, run.first, q, q + 1) == kSwaLookupInvalid,
                          "future token must be invalid");
                    if (win_lo > 0) {
                        CHECK(swa_window_lookup(base, run.first, q, win_lo - 1) == kSwaLookupInvalid,
                              "pre-window token must be invalid");
                    }
                    for (int32_t t = win_lo; t <= q; ++t) {
                        const int32_t idx = swa_window_lookup(base, run.first, q, t);
                        if (t < base) {
                            CHECK(idx == kSwaLookupRing, "prefix token must map to ring");
                            CHECK(init_ring[static_cast<size_t>(swa_ring_slot(t))] ==
                                      (kPrefixTag | static_cast<uint32_t>(t)),
                                  "prefix ring must hold untouched token %d", t);
                        } else {
                            CHECK(idx == run.first + (t - base), "staged token must map to stage row");
                            CHECK(stage_swa[static_cast<size_t>(idx)] == (kStageTag | static_cast<uint32_t>(t)),
                                  "stage must hold exact token %d", t);
                        }
                    }
                }
            }

            // Incremental serial oracle across keep = 0..n.
            auto serial_ring = init_ring;
            int32_t  serial_carry_pos     = init_carry_pos;
            uint32_t serial_carry_payload = init_carry_payload;
            int32_t  serial_comp_r2       = base / 2;
            int32_t  serial_comp_r1       = base;

            for (int32_t keep = 0; keep <= n; ++keep) {
                if (keep > 0) {
                    const int32_t pos = base + keep - 1;
                    const uint32_t val = kStageTag | static_cast<uint32_t>(pos);
                    serial_ring[static_cast<size_t>(pos & kWideSwaMask)] = val;
                    if ((pos & 1) == 0) {
                        serial_carry_pos     = pos;
                        serial_carry_payload = val;
                    } else {
                        if (serial_carry_pos != pos - 1) {
                            CHECK(false, "serial carry tag broken at base=%d pos=%d", base, pos);
                            return;
                        }
                        serial_carry_pos = -1; // dead bytes in serial_carry_payload preserved
                        ++serial_comp_r2;
                    }
                    ++serial_comp_r1;
                }

                run.keep = keep;

                // 1. Staged SWA tail commit onto untouched init_ring.
                auto commit_ring = init_ring;
                uint64_t touched[2]{0u, 0u};
                int32_t writes = 0;
                for (int32_t tid = 0; tid < kWideSwaWindow; ++tid) {
                    int32_t srow = -1, rpos = -1;
                    if (swa_commit_tail(run, tid, srow, rpos)) {
                        const uint32_t w = static_cast<uint32_t>(rpos) >> 6;
                        const uint64_t b = uint64_t{1} << (static_cast<uint32_t>(rpos) & 63u);
                        if ((touched[w] & b) != 0u) {
                            CHECK(false, "SWA commit collision base=%d n=%d keep=%d rpos=%d", base, n, keep, rpos);
                            return;
                        }
                        touched[w] |= b;
                        commit_ring[static_cast<size_t>(rpos)] = stage_swa[static_cast<size_t>(srow)];
                        ++writes;
                    }
                }
                const int32_t expected_writes = std::min(keep, kWideSwaWindow);
                if (writes != expected_writes ||
                    std::memcmp(commit_ring.data(), serial_ring.data(), sizeof(commit_ring)) != 0) {
                    CHECK(false, "SWA commit mismatch base=%d n=%d keep=%d writes=%d/%d",
                          base, n, keep, writes, expected_writes);
                    return;
                }

                // 2. Deferred carry commit onto untouched (init_carry_payload, init_carry_pos).
                const CarryCommitAction act = carry_commit_action(run);
                if (act.kind == CarryCommitKind::kInvalid) {
                    CHECK(false, "carry_commit_action invalid base=%d n=%d keep=%d", base, n, keep);
                    return;
                }
                int32_t  commit_carry_pos     = init_carry_pos;
                uint32_t commit_carry_payload = init_carry_payload;
                if (act.copy_payload) {
                    commit_carry_payload = stage_even[static_cast<size_t>(act.stage_even_slot)];
                }
                if (act.write_tag) {
                    commit_carry_pos = act.new_carry_pos;
                }
                if (commit_carry_pos != serial_carry_pos || commit_carry_payload != serial_carry_payload) {
                    CHECK(false, "carry mismatch base=%d n=%d keep=%d pos=%d/%d payload=0x%x/0x%x",
                          base, n, keep, commit_carry_pos, serial_carry_pos,
                          commit_carry_payload, serial_carry_payload);
                    return;
                }

                // 3. Compressed KV entry & page counts on rollback.
                const int32_t new_len = base + keep;
                if (kv_keep_entries(new_len, 2) != serial_comp_r2 ||
                    kv_keep_entries(new_len, 1) != serial_comp_r1 ||
                    kv_keep_pages(new_len, 2) != (serial_comp_r2 + 63) / 64 ||
                    kv_keep_pages(new_len, 1) != (serial_comp_r1 + 63) / 64) {
                    CHECK(false, "KV keep math mismatch base=%d n=%d keep=%d", base, n, keep);
                    return;
                }

                ++total_cases;
            }
        }
    }

    // Extended n = 1024 boundary check (bases 0, 1, 256, 257).
    for (int32_t base : {0, 1, 256, 257}) {
        constexpr int32_t n = 1024;
        std::array<uint32_t, kWideSwaWindow> init_ring{};
        init_ring.fill(0xFFFFFFFFu);
        for (int32_t p = 0; p < base; ++p) init_ring[static_cast<size_t>(p & 127)] = kPrefixTag | static_cast<uint32_t>(p);
        std::vector<uint32_t> stage_swa(static_cast<size_t>(n));
        std::vector<uint32_t> stage_even(static_cast<size_t>(even_count_for_run(base, n)));
        WideRun run{0, base, 0, n, 0, 0};
        for (int32_t j = 0; j < n; ++j) {
            stage_swa[static_cast<size_t>(j)] = kStageTag | static_cast<uint32_t>(base + j);
            const int32_t ev = even_record_slot(run, j);
            if (ev >= 0) stage_even[static_cast<size_t>(ev)] = stage_swa[static_cast<size_t>(j)];
        }
        for (int32_t keep : {0, 1, 2, 127, 128, 129, 255, 256, 511, 512, 1023, 1024}) {
            auto serial_ring = init_ring;
            int32_t s_cpos = (base & 1) ? (base - 1) : -1;
            uint32_t s_cpay = (base & 1) ? (kPrefixTag | static_cast<uint32_t>(base - 1)) : kDeadTag;
            for (int32_t j = 0; j < keep; ++j) {
                const int32_t pos = base + j;
                const uint32_t v = kStageTag | static_cast<uint32_t>(pos);
                serial_ring[static_cast<size_t>(pos & 127)] = v;
                if ((pos & 1) == 0) { s_cpos = pos; s_cpay = v; } else { s_cpos = -1; }
            }
            run.keep = keep;
            auto c_ring = init_ring;
            for (int32_t tid = 0; tid < kWideSwaWindow; ++tid) {
                int32_t sr = -1, rp = -1;
                if (swa_commit_tail(run, tid, sr, rp)) c_ring[static_cast<size_t>(rp)] = stage_swa[static_cast<size_t>(sr)];
            }
            CHECK(std::memcmp(c_ring.data(), serial_ring.data(), sizeof(c_ring)) == 0, "n=1024 SWA base=%d keep=%d", base, keep);
            const auto act = carry_commit_action(run);
            int32_t c_pos = (base & 1) ? (base - 1) : -1;
            uint32_t c_pay = (base & 1) ? (kPrefixTag | static_cast<uint32_t>(base - 1)) : kDeadTag;
            if (act.copy_payload) c_pay = stage_even[static_cast<size_t>(act.stage_even_slot)];
            if (act.write_tag) c_pos = act.new_carry_pos;
            CHECK(c_pos == s_cpos && c_pay == s_cpay, "n=1024 carry base=%d keep=%d", base, keep);
            ++total_cases;
        }
    }

    CHECK(total_cases == 9ULL * 512ULL * 515ULL / 2ULL + 4ULL * 12ULL,
          "unexpected total SWA/carry cases: %" PRIu64, total_cases);
}

// ============================================================================
// 4. Multi-run WidePlan builder & strict validator
// ============================================================================

WidePlanCandidate make_cand(int32_t slot, int32_t base, int32_t k, const std::vector<int32_t>& props) {
    WidePlanCandidate c{};
    c.slot = slot;
    c.base = base;
    c.last_token = 100 + slot;
    c.model_len = ds41::kMaxCtx;
    c.max_tokens = 4096;
    c.generated = 10;
    c.reset_epoch = 1000u + static_cast<uint64_t>(slot);
    c.proposals = props.empty() ? nullptr : props.data();
    c.proposed_k = k;
    c.sample_params = {42u + static_cast<uint64_t>(slot), 0.7f, 0.95f, 0, 0};
    return c;
}

void test_wide_plan_multi_run() {
    std::vector<int32_t> props(1024);
    for (int i = 0; i < 1024; ++i) props[static_cast<size_t>(i)] = 500 + i;

    WidePlanLimits lim{};
    lim.wide_cap = 1024;
    lim.max_batch_tokens = 1024;
    lim.max_runs = 128;
    lim.max_slots = 128;

    // Test C = 1, 2, 16, 63, 64, 65, 127, 128 (ragged, mixed even/odd bases, including high slot IDs up to 127).
    const int32_t counts[] = {1, 2, 16, 63, 64, 65, 127, 128};
    for (int32_t c : counts) {
        std::vector<WidePlanCandidate> cands;
        cands.reserve(static_cast<size_t>(c));
        const int32_t max_k_each = std::min<int32_t>(511, (1024 / c) - 1);
        for (int32_t i = 0; i < c; ++i) {
            // Permuted input order; builder sorts into slot-major order.
            const int32_t slot = (c == 128) ? (127 - i) : ((i * 19 + 7) % 128);
            // Ensure unique slot for arbitrary c.
            const int32_t uniq_slot = (c == 1) ? 0 : (c == 128 ? (127 - i) : (i == c - 1 ? 127 : i));
            (void)slot;
            const int32_t base = (i & 1) ? (127 + i * 2) : (64 + i * 2);
            const int32_t k = (i % 3 == 0) ? max_k_each : (i % 3 == 1 ? 0 : max_k_each / 2);
            cands.push_back(make_cand(uniq_slot, base, k, props));
        }
        WidePlan plan;
        std::string err;
        CHECK(build_wide_plan(cands, lim, plan, &err), "build C=%d failed: %s", c, err.c_str());
        CHECK(static_cast<int32_t>(plan.runs.size()) == c, "C=%d run count", c);
        CHECK(plan.total_even_records <= static_cast<int32_t>(even_capacity_bound(
                                             static_cast<uint64_t>(plan.total_rows), static_cast<uint64_t>(c))),
              "C=%d even capacity bound", c);
        // Verify slot-major ascending order.
        for (int32_t i = 1; i < c; ++i) {
            CHECK(plan.runs[static_cast<size_t>(i - 1)].slot < plan.runs[static_cast<size_t>(i)].slot,
                  "slot-major order C=%d", c);
        }
        // Also test permuted (unsorted) validation directly.
        WidePlan perm;
        CHECK(build_wide_plan(cands, lim, perm, &err, /*sort_slot_major=*/false),
              "unsorted build C=%d failed: %s", c, err.c_str());
    }

    // Worst-case even capacity: C=128 runs, all even bases, all odd count=7 (total M=896, E=(896+128)/2=512).
    {
        std::vector<WidePlanCandidate> cands;
        for (int32_t s = 0; s < 128; ++s) cands.push_back(make_cand(s, 2 * s, 6, props));
        WidePlan plan;
        std::string err;
        CHECK(build_wide_plan(cands, lim, plan, &err), "tight even bound build failed: %s", err.c_str());
        CHECK(plan.total_rows == 896 && plan.total_even_records == 512,
              "exact even capacity: M=%d E=%d", plan.total_rows, plan.total_even_records);
    }

    // EOS trimming vs ignore_eos.
    {
        std::vector<int32_t> eos_props = {10, 20, ds41::kEosTokenId, 40, 50};
        auto c = make_cand(0, 10, 5, eos_props);
        c.ignore_eos = false;
        WidePlan p1, p2;
        CHECK(build_wide_plan({c}, lim, p1), "build with EOS trim");
        CHECK(p1.total_rows == 3 && p1.runs[0].count == 3, "EOS trim stops before EOS (root + 2 proposals)");
        c.ignore_eos = true;
        CHECK(build_wide_plan({c}, lim, p2), "build with ignore_eos");
        CHECK(p2.total_rows == 6 && p2.runs[0].count == 6, "ignore_eos keeps all 5 proposals");
    }

    // Room capping: K <= room - 1 for both max_tokens and model_len.
    {
        auto c = make_cand(0, 10, 100, props);
        c.max_tokens = 15;
        c.generated = 10; // room = 5 => K <= 4, count = 5
        WidePlan p;
        CHECK(build_wide_plan({c}, lim, p) && p.runs[0].count == 5, "max_tokens room cap");

        auto c2 = make_cand(0, ds41::kMaxCtx - 3, 100, props);
        c2.max_tokens = 1000;
        c2.generated = 0; // ctx room = 3 => K <= 2, count = 3
        CHECK(build_wide_plan({c2}, lim, p) && p.runs[0].count == 3, "model_len room cap");

        auto c3 = make_cand(0, ds41::kMaxCtx, 0, props);
        CHECK(!build_wide_plan({c3}, lim, p), "room == 0 at model_len rejected");

        auto c4 = make_cand(0, 10, 0, props);
        c4.max_tokens = 10;
        c4.generated = 10;
        CHECK(!build_wide_plan({c4}, lim, p), "room == 0 at max_tokens rejected");
    }

    // Reject C = 129.
    {
        std::vector<WidePlanCandidate> cands;
        for (int32_t s = 0; s < 129; ++s) cands.push_back(make_cand(s % 128, 0, 0, props));
        WidePlan p;
        CHECK(!build_wide_plan(cands, lim, p), "C=129 must be rejected");
    }

    // Reject duplicate slots.
    {
        std::vector<WidePlanCandidate> cands = {make_cand(5, 0, 3, props), make_cand(5, 10, 3, props)};
        WidePlan p;
        CHECK(!build_wide_plan(cands, lim, p), "duplicate slot must be rejected");
    }

    // Reject M = 1025 (sum(1+K) > wide_cap).
    {
        std::vector<WidePlanCandidate> cands = {
            make_cand(0, 0, 512, props), // 513 rows
            make_cand(1, 0, 511, props), // 512 rows => total 1025
        };
        WidePlan p;
        CHECK(!build_wide_plan(cands, lim, p), "M=1025 must be rejected");
    }

    // Reject max_batch_tokens < wide_cap overflow.
    {
        WidePlanLimits tight = lim;
        tight.wide_cap = 512;
        tight.max_batch_tokens = 300;
        WidePlan p;
        CHECK(!build_wide_plan({make_cand(0, 0, 300, props)}, tight, p), "sum > max_batch_tokens rejected");
        CHECK(build_wide_plan({make_cand(0, 0, 299, props)}, tight, p), "sum == max_batch_tokens accepted");
    }

    // Hand-crafted invalid WidePlans rejected by validate_wide_plan.
    {
        WidePlan good;
        CHECK(build_wide_plan({make_cand(0, 0, 7, props), make_cand(1, 5, 3, props)}, lim, good), "good baseline");
        {
            WidePlan bad = good;
            bad.runs[1].first = 9; // broken prefix sum
            CHECK(!validate_wide_plan(bad, lim), "broken run.first rejected");
        }
        {
            WidePlan bad = good;
            bad.runs[1].even_first = 99; // broken even_first
            CHECK(!validate_wide_plan(bad, lim), "broken even_first rejected");
        }
        {
            WidePlan bad = good;
            bad.runs[0].base = INT32_MAX - 2; // overflow
            CHECK(!validate_wide_plan(bad, lim), "int32 overflow rejected");
        }
        {
            WidePlan bad = good;
            bad.runs[1].slot = 0; // duplicate slot
            for (int32_t j = 0; j < bad.runs[1].count; ++j) bad.row_slots[static_cast<size_t>(bad.runs[1].first + j)] = 0;
            CHECK(!validate_wide_plan(bad, lim), "duplicate slot in validate rejected");
        }
        {
            WidePlan bad = good;
            bad.row_tokens[2] = ds41::kVocabSize;
            CHECK(!validate_wide_plan(bad, lim), "out-of-vocab token rejected");
        }
        {
            WidePlan bad = good;
            bad.row_sample_params[0].draft_k = 1;
            CHECK(!validate_wide_plan(bad, lim), "non-zero draft_k rejected");
        }
    }
}

// ============================================================================
// 5. Wire codec round-trip + truncation + corruption + fuzz tests
// ============================================================================

void test_wire_codec_and_fuzz() {
    std::vector<int32_t> props(1024);
    for (int i = 0; i < 1024; ++i) props[static_cast<size_t>(i)] = 1000 + i;

    WidePlanLimits lim{};
    lim.wide_cap = 1024;
    lim.max_batch_tokens = 1024;
    lim.max_runs = 128;
    lim.max_slots = 128;

    // CMD_WIDE_FORWARD round-trip across M = 1..1024 (including C=1 and multi-run shapes).
    const int32_t ms[] = {1, 2, 15, 16, 64, 128, 192, 193, 256, 384, 512, 640, 768, 1023, 1024};
    uint64_t seq = 100u;
    for (int32_t m : ms) {
        std::vector<WidePlanCandidate> cands;
        if (m >= 128 && (m % 128 == 0)) {
            const int32_t c = std::min<int32_t>(128, m / 2);
            const int32_t per = m / c;
            const int32_t rem = m % c;
            for (int32_t i = 0; i < c; ++i) {
                const int32_t cnt = per + (i < rem ? 1 : 0);
                cands.push_back(make_cand(i, i * 3 + 1, cnt - 1, props));
            }
        } else {
            cands.push_back(make_cand(0, 17, m - 1, props));
        }

        WidePlan plan;
        CHECK(build_wide_plan(cands, lim, plan) && plan.total_rows == m, "build M=%d", m);

        const uint32_t flags = kWideFwdFlagHasSampleParams |
                               ((m >= 640) ? kWideFwdFlagBlockSp : 0u) |
                               ((m & 1) ? kWideFwdFlagCaptureTaps : 0u) |
                               ((m % 3 == 0) ? kWideFwdFlagGlpDisable : 0u);
        std::vector<uint8_t> pkt;
        CHECK(encode_wide_forward(plan, ++seq, flags, pkt), "encode forward M=%d", m);
        CHECK(pkt.size() == wide_forward_wire_bytes(static_cast<size_t>(m)), "exact wire bytes M=%d", m);
        CHECK(pkt.size() == 28u + 36u * static_cast<size_t>(m), "28+36*M formula M=%d", m);

        WideForwardHeader hdr{};
        WidePlan decoded;
        std::string err;
        CHECK(decode_wide_forward(pkt.data(), pkt.size(), lim, hdr, decoded, seq,
                                  /*require_exact_seq=*/true, /*reject_stale_seq=*/false, &err),
              "decode forward M=%d failed: %s", m, err.c_str());
        CHECK(hdr.magic == kWideCtrlMagic && hdr.op == kCmdWideForward && hdr.count == static_cast<uint32_t>(m) &&
                  hdr.flags == flags && hdr.prompt_total_len == 0u && hdr.seq == seq,
              "header round-trip M=%d", m);
        CHECK(decoded.total_rows == plan.total_rows && decoded.total_even_records == plan.total_even_records &&
                  decoded.runs.size() == plan.runs.size(),
              "plan totals round-trip M=%d", m);
        for (size_t i = 0; i < plan.runs.size(); ++i) {
            CHECK(std::memcmp(&decoded.runs[i], &plan.runs[i], sizeof(WideRun)) == 0, "run[%zu] M=%d", i, m);
        }
        CHECK(decoded.row_slots == plan.row_slots && decoded.row_positions == plan.row_positions &&
                  decoded.row_tokens == plan.row_tokens,
              "row arrays round-trip M=%d", m);
        for (size_t i = 0; i < static_cast<size_t>(m); ++i) {
            CHECK(std::memcmp(&decoded.row_sample_params[i], &plan.row_sample_params[i],
                              sizeof(WideWireSampleParams)) == 0,
                  "sample_params[%zu] M=%d", i, m);
        }

        // Stale sequence rejection.
        CHECK(!decode_wide_forward(pkt.data(), pkt.size(), lim, hdr, decoded, seq,
                                   /*require_exact_seq=*/false, /*reject_stale_seq=*/true),
              "stale seq == last must be rejected");
        CHECK(!decode_wide_forward(pkt.data(), pkt.size(), lim, hdr, decoded, seq + 1,
                                   /*require_exact_seq=*/true, /*reject_stale_seq=*/false),
              "mismatched exact seq must be rejected");
    }

    // CMD_WIDE_FINISH round-trip across C = 1..128 (normal & abort).
    const int32_t cs[] = {1, 2, 16, 63, 64, 65, 127, 128};
    for (int32_t c : cs) {
        std::vector<WidePlanCandidate> cands;
        std::vector<WideFinishItem> items;
        std::vector<WideFinishItem> abort_items;
        for (int32_t i = 0; i < c; ++i) {
            const int32_t k = std::min<int32_t>(5, (1024 / c) - 1);
            cands.push_back(make_cand(i, 10 + i, k, props));
            items.push_back({i, (i % (k + 2))}); // includes 0 and full count
            abort_items.push_back({i, 0});
        }
        WidePlan plan;
        CHECK(build_wide_plan(cands, lim, plan), "finish baseline plan C=%d", c);

        std::vector<uint8_t> pkt;
        CHECK(encode_wide_finish(++seq, 0u, items.data(), items.size(), pkt), "encode finish C=%d", c);
        CHECK(pkt.size() == 28u + 8u * static_cast<size_t>(c), "exact finish wire bytes C=%d", c);

        WideFinishHeader fhdr{};
        std::vector<WideFinishItem> dec_items;
        std::string err;
        CHECK(decode_wide_finish(pkt.data(), pkt.size(), fhdr, dec_items, &plan, seq, true, &err),
              "decode finish C=%d failed: %s", c, err.c_str());
        CHECK(fhdr.seq == seq && fhdr.flags == 0u && dec_items.size() == items.size(), "finish header C=%d", c);
        for (size_t i = 0; i < items.size(); ++i) {
            CHECK(dec_items[i].slot == items[i].slot && dec_items[i].accepted_inputs == items[i].accepted_inputs,
                  "finish item[%zu] C=%d", i, c);
        }

        // Abort finish: succeeds when all keeps == 0, fails if any keep > 0.
        std::vector<uint8_t> apkt;
        CHECK(encode_wide_finish(seq, kWideFinishFlagAbort, abort_items.data(), abort_items.size(), apkt),
              "encode abort finish C=%d", c);
        CHECK(decode_wide_finish(apkt.data(), apkt.size(), fhdr, dec_items, &plan, seq, true),
              "decode abort finish C=%d", c);
        CHECK((fhdr.flags & kWideFinishFlagAbort) != 0u, "abort flag preserved");

        abort_items[0].accepted_inputs = 1;
        CHECK(!encode_wide_finish(seq, kWideFinishFlagAbort, abort_items.data(), abort_items.size(), apkt),
              "abort with non-zero keep must fail encode");
    }

    // Exhaustive truncation & trailing-byte tests for both forward and finish.
    {
        WidePlan plan;
        CHECK(build_wide_plan({make_cand(0, 0, 3, props), make_cand(7, 20, 2, props)}, lim, plan), "trunc plan");
        std::vector<uint8_t> fpkt;
        CHECK(encode_wide_forward(plan, 777u, kWideFwdFlagHasSampleParams, fpkt), "encode trunc forward");
        for (size_t len = 0; len < fpkt.size(); ++len) {
            WideForwardHeader h{};
            WidePlan dp;
            CHECK(!decode_wide_forward(fpkt.data(), len, lim, h, dp), "truncated forward len=%zu rejected", len);
        }
        fpkt.push_back(0u);
        {
            WideForwardHeader h{};
            WidePlan dp;
            CHECK(!decode_wide_forward(fpkt.data(), fpkt.size(), lim, h, dp), "oversized forward rejected");
        }
        fpkt.pop_back();

        // Corrupt specific header fields.
        auto test_corrupt_fwd = [&](size_t offset, uint32_t val, const char* label) {
            auto bad = fpkt;
            std::memcpy(bad.data() + offset, &val, sizeof(val));
            WideForwardHeader h{};
            WidePlan dp;
            CHECK(!decode_wide_forward(bad.data(), bad.size(), lim, h, dp), "corrupt forward: %s", label);
        };
        test_corrupt_fwd(0u, 0xDEADBEEFu, "bad magic");
        test_corrupt_fwd(4u, 1u, "legacy CMD_FORWARD opcode");
        test_corrupt_fwd(8u, 0u, "count == 0");
        test_corrupt_fwd(8u, 1025u, "count == 1025");
        test_corrupt_fwd(12u, 0u, "missing bit 0 HasSampleParams");
        test_corrupt_fwd(12u, kWideFwdFlagHasSampleParams | (1u << 3), "unknown flag bit 3");
        test_corrupt_fwd(16u, 1u, "non-zero prompt_total_len");

        // Finish truncation & corruption.
        std::vector<WideFinishItem> fitems = {{0, 2}, {7, 3}};
        std::vector<uint8_t> finpkt;
        CHECK(encode_wide_finish(777u, 0u, fitems.data(), fitems.size(), finpkt), "encode trunc finish");
        for (size_t len = 0; len < finpkt.size(); ++len) {
            WideFinishHeader h{};
            std::vector<WideFinishItem> di;
            CHECK(!decode_wide_finish(finpkt.data(), len, h, di, &plan, 777u, true),
                  "truncated finish len=%zu rejected", len);
        }
        finpkt.push_back(0u);
        {
            WideFinishHeader h{};
            std::vector<WideFinishItem> di;
            CHECK(!decode_wide_finish(finpkt.data(), finpkt.size(), h, di, &plan, 777u, true),
                  "oversized finish rejected");
        }
        finpkt.pop_back();

        // Out-of-range accepted_inputs against pending_plan.
        {
            std::vector<WideFinishItem> over = {{0, 5}, {7, 0}}; // run 0 has count=4
            std::vector<uint8_t> opkt;
            CHECK(encode_wide_finish(777u, 0u, over.data(), over.size(), opkt), "encode raw over-count");
            WideFinishHeader h{};
            std::vector<WideFinishItem> di;
            CHECK(!decode_wide_finish(opkt.data(), opkt.size(), h, di, &plan, 777u, true),
                  "keep > run.count rejected against pending plan");
        }
        // Wrong slot order against pending_plan.
        {
            std::vector<WideFinishItem> swapped = {{7, 1}, {0, 1}};
            std::vector<uint8_t> spkt;
            CHECK(encode_wide_finish(777u, 0u, swapped.data(), swapped.size(), spkt), "encode swapped");
            WideFinishHeader h{};
            std::vector<WideFinishItem> di;
            CHECK(!decode_wide_finish(spkt.data(), spkt.size(), h, di, &plan, 777u, true),
                  "swapped slot order rejected against pending plan");
        }

        // Deterministic fuzzing: mutate random bytes across 2,000 packets, ensuring zero UB/crash and
        // validating every packet that happens to decode satisfies full WidePlan invariants.
        std::mt19937 rng(0x51A7E1u);
        for (int iter = 0; iter < 2000; ++iter) {
            auto mut = (iter & 1) ? fpkt : finpkt;
            const size_t flips = 1u + (rng() % 4u);
            for (size_t f = 0; f < flips; ++f) {
                const size_t pos = rng() % mut.size();
                mut[pos] ^= static_cast<uint8_t>(1u << (rng() % 8u));
            }
            if (iter & 1) {
                WideForwardHeader h{};
                WidePlan dp;
                if (decode_wide_forward(mut.data(), mut.size(), lim, h, dp)) {
                    CHECK(validate_wide_plan(dp, lim), "fuzzed decoded forward must still satisfy WidePlan");
                }
            } else {
                WideFinishHeader h{};
                std::vector<WideFinishItem> di;
                if (decode_wide_finish(mut.data(), mut.size(), h, di, &plan, 777u, true)) {
                    CHECK(di.size() == plan.runs.size(), "fuzzed decoded finish must match plan runs");
                }
            }
        }
    }
}

// ============================================================================
// 6. Linear acceptance + unreachable faults + EOS + bonus + cancellation
// ============================================================================

void test_linear_acceptance() {
    // 6a. Mismatch at j=0, middle, last proposal, and full-match bonus.
    {
        const std::vector<int32_t> props = {10, 20, 30, 40};
        const std::vector<int32_t> d0    = {99, 20, 30, 40, 50}; // mismatch at 0
        WideAcceptInput in{};
        in.base = 100; in.count = 5; in.generated = 0; in.max_tokens = 100;
        in.proposals = props.data(); in.draws = d0.data();
        const auto r0 = evaluate_wide_acceptance(in);
        CHECK(r0.keep == 1 && r0.matched_proposals == 0 && r0.next_root == 99 && r0.next_seq_len == 101 &&
                  !r0.stopped && !r0.all_matched_bonus && r0.emitted == std::vector<int32_t>({99}),
              "mismatch at 0");

        const std::vector<int32_t> d2 = {10, 20, 88, 40, 50}; // mismatch at 2
        in.draws = d2.data();
        const auto r2 = evaluate_wide_acceptance(in);
        CHECK(r2.keep == 3 && r2.matched_proposals == 2 && r2.next_root == 88 && r2.next_seq_len == 103 &&
                  !r2.stopped && !r2.all_matched_bonus && r2.emitted == std::vector<int32_t>({10, 20, 88}),
              "mismatch at 2");

        const std::vector<int32_t> dfull = {10, 20, 30, 40, 55}; // all match + bonus 55
        in.draws = dfull.data();
        const auto rf = evaluate_wide_acceptance(in);
        CHECK(rf.keep == 5 && rf.matched_proposals == 4 && rf.next_root == 55 && rf.next_seq_len == 105 &&
                  !rf.stopped && rf.all_matched_bonus && rf.emitted == std::vector<int32_t>({10, 20, 30, 40, 55}),
              "full match + bonus");
    }

    // 6b. Unreachable faults MUST NEVER fault the request.
    {
        const std::vector<int32_t> props = {10, 20, 30, 40};
        std::vector<uint8_t> faults = {0, 0, 1, 1, 1};

        // Mismatch at j=1 makes rows 2..4 unreachable.
        std::vector<int32_t> draws = {10, 99, 30, 40, 50};
        WideAcceptInput in{};
        in.base = 50; in.count = 5; in.generated = 0; in.max_tokens = 100;
        in.proposals = props.data(); in.draws = draws.data(); in.row_faulted = faults.data();
        auto r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stop_reason == WideStopReason::kNone,
              "unreachable fault after mismatch ignored");

        // EOS at j=1 (even though draws[1] == props[1] if props[1] were EOS!) makes row 2 unreachable.
        std::vector<int32_t> props_eos = {10, ds41::kEosTokenId, 30, 40};
        std::vector<int32_t> draws_eos = {10, ds41::kEosTokenId, 30, 40, 50};
        in.proposals = props_eos.data(); in.draws = draws_eos.data();
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stopped && r.stop_reason == WideStopReason::kEos,
              "unreachable fault after EOS ignored");

        // With ignore_eos=true, row 2 IS reached and therefore faults/quarantines!
        in.ignore_eos = true;
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == 2 && r.keep == 0 && r.emitted.empty() && r.stopped && r.stop_reason == WideStopReason::kFault,
              "reachable fault with ignore_eos quarantines");
        in.ignore_eos = false;

        // Grammar done at j=1 makes row 2 unreachable.
        std::vector<uint8_t> gdone = {0, 1, 0, 0, 0};
        in.proposals = props.data();
        draws = {10, 20, 30, 40, 50};
        in.draws = draws.data();
        in.row_grammar_done = gdone.data();
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stopped && r.stop_reason == WideStopReason::kGrammar,
              "unreachable fault after grammar done ignored");
        in.row_grammar_done = nullptr;

        // Stop sequence at j=1 makes row 2 unreachable.
        std::vector<uint8_t> stop_hit = {0, 1, 0, 0, 0};
        in.row_stop_hit = stop_hit.data();
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stopped && r.stop_reason == WideStopReason::kStopSequence,
              "unreachable fault after stop sequence ignored");
        in.row_stop_hit = nullptr;

        // max_tokens reached at j=1 makes row 2 unreachable.
        in.generated = 8; in.max_tokens = 10;
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stopped && r.stop_reason == WideStopReason::kMaxTokens,
              "unreachable fault after max_tokens ignored");
        in.generated = 0; in.max_tokens = 100;

        // model_len reached at j=1 makes row 2 unreachable.
        in.model_len = 52;
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 2 && r.stopped && r.stop_reason == WideStopReason::kModelLen,
              "unreachable fault after model_len ignored");
        in.model_len = ds41::kMaxCtx;

        // Cancellation before step ignores fault on row 0.
        faults[0] = 1;
        in.cancelled = true;
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == -1 && r.keep == 0 && r.emitted.empty() && r.stopped &&
                  r.stop_reason == WideStopReason::kCancelled,
              "pre-step cancellation ignores row-0 fault");

        // Reachable row-0 fault quarantines cleanly.
        in.cancelled = false;
        r = evaluate_wide_acceptance(in);
        CHECK(r.fault_row == 0 && r.keep == 0 && r.emitted.empty() && r.stopped &&
                  r.stop_reason == WideStopReason::kFault && r.next_seq_len == in.base,
              "reachable row-0 fault quarantines");
    }
}

// ============================================================================
// 7. EditCopy::propose_wide tests (plain + JSON-escaped reaching K=255, 383, 511)
// ============================================================================

std::string make_realistic_file(int lines) {
    std::string out;
    out.reserve(static_cast<size_t>(lines) * 64u);
    for (int i = 0; i < lines; ++i) {
        out += "    int value_" + std::to_string(i) + " = compute_metric(items[" + std::to_string(i) +
               "], \"label_" + std::to_string(i) + "\\t\" + suffix);\n";
    }
    return out;
}

std::string json_escape_str(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() * 2u);
    for (char c : raw) {
        switch (c) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

void test_edit_copy_propose_wide() {
    const std::string file_body = make_realistic_file(80); // ~1,300+ tokens in Toy tokenizer

    // 7a. Plain repeated file span: reach K = 255, 383, 511 and verify K <= 15 matches propose() identically.
    {
        Toy toy;
        const std::string prompt = "<file path=\"src/metric.cc\">\n" + file_body + "</file>\n";
        const std::string answer = "Here is the updated file:\n" + file_body;
        const auto pids = toy.encode(prompt);
        const auto aids = toy.encode(answer);

        EditCopy ec(tokenizer(toy));
        ec.store_prompt(pids.data(), pids.size());
        ec.catch_up();

        // Feed the preamble + first 25 tokens of the copied file so the cursor locks cleanly.
        const size_t body_byte = answer.find("    int value_0");
        size_t pos = 0, feed_end = 0;
        for (; feed_end < aids.size() && pos < body_byte + 120u; ++feed_end) {
            pos += toy.tok[static_cast<size_t>(aids[feed_end])].size();
            ec.append(aids[feed_end]);
        }
        CHECK(aids.size() > feed_end + 520u, "test file must have > 520 remaining tokens, has %zu",
              aids.size() - feed_end);

        // Exact identity with propose() for cap = 1..15 and 32.
        for (int cap : {1, 2, 5, 8, 15, 32}) {
            const Draft ref = ec.propose(cap);
            std::vector<int32_t> wt(static_cast<size_t>(cap), -1);
            std::vector<float> wp(static_cast<size_t>(cap), -1.f);
            std::vector<int8_t> ww(static_cast<size_t>(cap), 99);
            const int wn = ec.propose_wide(wt.data(), wp.data(), cap, ww.data());
            CHECK(wn == ref.n && wn > 0, "plain propose_wide(cap=%d) count %d == %d", cap, wn, ref.n);
            for (int j = 0; j < wn; ++j) {
                CHECK(wt[static_cast<size_t>(j)] == ref.token[j] &&
                          wp[static_cast<size_t>(j)] == ref.p[j] &&
                          ww[static_cast<size_t>(j)] == ref.why[j],
                      "plain bit-exact match cap=%d j=%d", cap, j);
            }
        }

        // Wide spans: K = 255, 383, 511 (and cap=1000 clamped to 511).
        for (int target_k : {255, 383, 511}) {
            std::vector<int32_t> wt(static_cast<size_t>(target_k), -1);
            std::vector<float> wp(static_cast<size_t>(target_k), -1.f);
            const int wn = ec.propose_wide(wt.data(), wp.data(), target_k);
            CHECK(wn == target_k, "plain propose_wide reached K=%d (got %d)", target_k, wn);
            for (int j = 0; j < wn; ++j) {
                CHECK(wt[static_cast<size_t>(j)] == aids[feed_end + static_cast<size_t>(j)],
                      "plain token mismatch at j=%d (K=%d)", j, target_k);
                CHECK(wp[static_cast<size_t>(j)] > 0.0f && wp[static_cast<size_t>(j)] <= 1.0f,
                      "valid probability at j=%d", j);
            }
        }

        // Cap clamping above kWideMaxCap=2047 (canary guard against buffer overrun).
        {
            constexpr size_t kCap = static_cast<size_t>(EditCopy::kWideMaxCap);
            std::vector<int32_t> wt(kCap + 1u, 0x5A5A5A5A);
            std::vector<float> wp(kCap + 1u, -9.0f);
            const int wn = ec.propose_wide(wt.data(), wp.data(), 2500);
            CHECK(wn <= EditCopy::kWideMaxCap && wn > 511 &&
                      wt[kCap] == 0x5A5A5A5A && wp[kCap] == -9.0f,
                  "cap > kWideMaxCap clamped safely without canary overwrite (wn=%d)", wn);
        }

        // Null optional buffers & invalid caps.
        {
            std::vector<int32_t> wt(64, -1);
            CHECK(ec.propose_wide(wt.data(), nullptr, 64) == 64, "null out_probs supported");
            CHECK(ec.propose_wide(nullptr, nullptr, 64) == 0, "null out_toks -> 0");
            CHECK(ec.propose_wide(wt.data(), nullptr, 0) == 0, "cap=0 -> 0");
            CHECK(ec.propose_wide(wt.data(), nullptr, -5) == 0, "cap<0 -> 0");
            CHECK(ec.propose_wide(wt.data(), nullptr, 16, nullptr, nullptr, 2) == 0, "null ahead with n_ahead>0 -> 0");
        }

        // draft_wide noexcept wrapper.
        {
            auto ptr = std::make_unique<EditCopy>(tokenizer(toy));
            ptr->store_prompt(pids.data(), pids.size());
            for (size_t i = 0; i < feed_end; ++i) ptr->store(aids[i]);
            std::vector<int32_t> wt(511, -1);
            std::vector<float> wp(511, -1.f);
            const int wn = ds41::edit_copy::draft_wide(ptr, wt.data(), wp.data(), 511);
            CHECK(wn == 511, "draft_wide reached K=511 (got %d)", wn);
            std::unique_ptr<EditCopy> empty;
            CHECK(ds41::edit_copy::draft_wide(empty, wt.data(), wp.data(), 511) == 0, "draft_wide null -> 0");
        }
    }

    // 7b. JSON-escaped repeated file span (DS41_EDIT_COPY_JSON=1): reach K = 255, 383, 511 AND match propose() <= 15.
    {
        Toy toy;
        const std::string prompt = "<file>\n" + file_body + "</file>\n";
        const std::string answer = "{\"tool\":\"write_file\",\"content\":\"" + json_escape_str(file_body) + "\"}";
        const auto pids = toy.encode(prompt);
        const auto aids = toy.encode(answer);

        ds41::edit_copy::Params par{};
        par.json_escape = true;
        EditCopy ec(tokenizer(toy), par);
        ec.store_prompt(pids.data(), pids.size());
        ec.catch_up();

        // Feed past the first escaped newline + quote so jsaw_esc_ is true and jcur_ is locked.
        const size_t body_byte = answer.find("    int value_0");
        size_t pos = 0, feed_end = 0;
        for (; feed_end < aids.size() && pos < body_byte + 180u; ++feed_end) {
            pos += toy.tok[static_cast<size_t>(aids[feed_end])].size();
            ec.append(aids[feed_end]);
        }
        CHECK(aids.size() > feed_end + 520u, "json test file has > 520 remaining tokens, has %zu",
              aids.size() - feed_end);

        // Bit-identical with propose() for cap = 1..15.
        for (int cap : {1, 5, 15, 32}) {
            const Draft ref = ec.propose(cap);
            std::vector<int32_t> wt(static_cast<size_t>(cap), -1);
            std::vector<float> wp(static_cast<size_t>(cap), -1.f);
            std::vector<int8_t> ww(static_cast<size_t>(cap), 99);
            const int wn = ec.propose_wide(wt.data(), wp.data(), cap, ww.data());
            CHECK(wn == ref.n && wn > 0, "json propose_wide(cap=%d) count %d == %d", cap, wn, ref.n);
            for (int j = 0; j < wn; ++j) {
                CHECK(wt[static_cast<size_t>(j)] == ref.token[j] &&
                          wp[static_cast<size_t>(j)] == ref.p[j] &&
                          ww[static_cast<size_t>(j)] == ref.why[j],
                      "json bit-exact match cap=%d j=%d", cap, j);
            }
        }

        // Wide JSON-escaped spans reaching K = 255, 383, 511!
        for (int target_k : {255, 383, 511}) {
            std::vector<int32_t> wt(static_cast<size_t>(target_k), -1);
            std::vector<float> wp(static_cast<size_t>(target_k), -1.f);
            const int wn = ec.propose_wide(wt.data(), wp.data(), target_k);
            CHECK(wn == target_k, "json propose_wide reached K=%d (got %d)", target_k, wn);
            for (int j = 0; j < wn; ++j) {
                CHECK(wt[static_cast<size_t>(j)] == aids[feed_end + static_cast<size_t>(j)],
                      "json token mismatch at j=%d (K=%d)", j, target_k);
            }
        }
    }

    // 7c. Numbered gutter in prompt + JSON-escaped stripped answer + ahead-token parity.
    {
        Toy toy;
        std::string numbered_prompt = "<file>\n";
        for (int i = 0; i < 80; ++i) {
            numbered_prompt += std::to_string(100 + i) + "\t"
                "    int value_" + std::to_string(i) + " = compute_metric(items[" + std::to_string(i) +
                "], \"label_" + std::to_string(i) + "\\t\" + suffix);\n";
        }
        numbered_prompt += "</file>\n";
        const std::string answer = "{\"tool\":\"write_file\",\"content\":\"" + json_escape_str(file_body) + "\"}";
        const auto pids = toy.encode(numbered_prompt);
        const auto aids = toy.encode(answer);

        ds41::edit_copy::Params par{};
        par.gutter = true;
        par.json_escape = true;
        EditCopy ec(tokenizer(toy), par);
        ec.store_prompt(pids.data(), pids.size());
        ec.catch_up();

        const size_t body_byte = answer.find("    int value_0");
        size_t pos = 0, feed_end = 0;
        for (; feed_end < aids.size() && pos < body_byte + 220u; ++feed_end) {
            pos += toy.tok[static_cast<size_t>(aids[feed_end])].size();
            ec.append(aids[feed_end]);
        }
        std::vector<int32_t> wt(511, -1);
        std::vector<float> wp(511, -1.f);
        const int wn = ec.propose_wide(wt.data(), wp.data(), 511);
        CHECK(wn == 511, "json+gutter propose_wide reached K=511 (got %d)", wn);
        for (int j = 0; j < wn; ++j) {
            CHECK(wt[static_cast<size_t>(j)] == aids[feed_end + static_cast<size_t>(j)],
                  "json+gutter token mismatch at j=%d", j);
        }

        // Ahead-prefix parity between propose() and propose_wide().
        const int n_ahead = 3;
        const Draft ref = ec.propose(15, aids.data() + feed_end, n_ahead);
        std::vector<int32_t> at(15, -1);
        std::vector<float> ap(15, -1.f);
        std::vector<int8_t> aw(15, 99);
        const int an = ec.propose_wide(at.data(), ap.data(), 15, aw.data(), aids.data() + feed_end, n_ahead);
        CHECK(an == ref.n && an > 0, "ahead parity count %d == %d", an, ref.n);
        for (int j = 0; j < an; ++j) {
            CHECK(at[static_cast<size_t>(j)] == ref.token[j] &&
                      ap[static_cast<size_t>(j)] == ref.p[j] &&
                      aw[static_cast<size_t>(j)] == ref.why[j],
                  "ahead parity j=%d", j);
        }
    }

    // Stage B+: verify EditCopy::kWideMaxCap == 2047 reaches K=2047 cleanly on a large repeated file.
    {
        static_assert(EditCopy::kWideMaxCap == 2047, "kWideMaxCap must be 2047");
        Toy toy;
        std::string file;
        file.reserve(32768);
        for (int i = 0; i < 420; ++i) {
            file += "    int value_" + std::to_string(i) + " = compute_metric(row_" +
                    std::to_string(i) + ", scale_" + std::to_string(i % 7) + ");\n";
        }
        std::string prompt = "Rewrite:\n" + file + "\nAnswer:\n";
        const auto pids = toy.encode(prompt);
        const auto aids = toy.encode(file);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(pids.data(), pids.size());
        ec.catch_up();
        const int feed_n = 24;
        for (int i = 0; i < feed_n; ++i) ec.append(aids[static_cast<size_t>(i)]);
        std::vector<int32_t> wt(2047, -1);
        std::vector<float> wp(2047, -1.f);
        const int wn = ec.propose_wide(wt.data(), wp.data(), 2047);
        CHECK(wn == 2047, "Stage B+ plain propose_wide reached K=2047 (got %d)", wn);
        for (int j = 0; j < wn; ++j) {
            CHECK(wt[static_cast<size_t>(j)] == aids[static_cast<size_t>(feed_n + j)],
                  "Stage B+ K=2047 token mismatch j=%d", j);
        }
    }
}

// ============================================================================
// 8. Stage B: Multi-slot water-filling budget, heterogeneous batch acceptance,
//    per-slot SWA/carry isolation (B=2,16,64; M=512,768,1024), and memory/digest
// ============================================================================

void test_stage_b_waterfill_budget() {
    // 16 x 64 = 1,024 (16 agents copying 200 tokens each)
    {
        std::vector<int32_t> raw(16, 200), room(16, 400), out;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 1024, out, &tot_rows, &tot_drafts), "16x64 budget ok");
        CHECK(tot_rows == 1024 && tot_drafts == 1008 && out.size() == 16u, "16x64 exact 1024 rows");
        for (size_t i = 0; i < 16u; ++i) {
            CHECK(out[i] == 63, "slot %zu got K=63 (got %d)", i, out[i]);
        }
    }
    // 64 x 16 = 1,024 (64 agents copying 100 tokens each)
    {
        std::vector<int32_t> raw(64, 100), room(64, 256), out;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 1024, out, &tot_rows, &tot_drafts), "64x16 budget ok");
        CHECK(tot_rows == 1024 && tot_drafts == 960 && out.size() == 64u, "64x16 exact 1024 rows");
        for (size_t i = 0; i < 64u; ++i) {
            CHECK(out[i] == 15, "slot %zu got K=15 (got %d)", i, out[i]);
        }
    }
    // 16 x 32 = 512 (DS41_WIDE_VERIFY_MAX_M=512 multi-slot)
    {
        std::vector<int32_t> raw(16, 200), room(16, 200), out;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 512, out, &tot_rows, &tot_drafts), "16x32 budget ok");
        CHECK(tot_rows == 512 && tot_drafts == 496, "16x32 exact 512 rows");
        for (size_t i = 0; i < 16u; ++i) CHECK(out[i] == 31, "slot %zu got K=31", i);
    }
    // Heterogeneous: 4 short edits (K=10) + 12 whole-file rewrites (K=200) @ 1024 -> 0 wasted rows
    {
        std::vector<int32_t> raw(16, 200), room(16, 500), out;
        for (size_t i = 0; i < 4u; ++i) raw[i] = 10;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 1024, out, &tot_rows, &tot_drafts), "hetero budget ok");
        CHECK(tot_rows == 1024 && tot_drafts == 1008, "hetero exact 1024 rows");
        for (size_t i = 0; i < 4u; ++i) CHECK(out[i] == 10, "short slot %zu kept K=10", i);
        // Remaining 968 drafts across 12 slots -> 8 slots get 81, 4 slots get 80 (8*81 + 4*80 = 648 + 320 = 968)
        for (size_t i = 4; i < 12u; ++i) CHECK(out[i] == 81, "long slot %zu got K=81 (got %d)", i, out[i]);
        for (size_t i = 12; i < 16u; ++i) CHECK(out[i] == 80, "long slot %zu got K=80 (got %d)", i, out[i]);
    }
    // Mixed copying (8 slots K=200) + non-copying roots (8 slots K=0) @ 1024
    {
        std::vector<int32_t> raw(16, 0), room(16, 500), out;
        for (size_t i = 0; i < 8u; ++i) raw[i * 2u] = 200;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 1024, out, &tot_rows, &tot_drafts), "mixed copy+root ok");
        CHECK(tot_rows == 1024 && tot_drafts == 1008, "mixed exact 1024 rows");
        for (size_t i = 0; i < 8u; ++i) {
            CHECK(out[i * 2u] == 126 && out[i * 2u + 1u] == 0, "mixed pair %zu", i);
        }
    }
    // Below kWideMinProdRows (193) should be cleanly detectable before planning
    {
        std::vector<int32_t> raw(16, 5), room(16, 100), out;
        int32_t tot_rows = 0, tot_drafts = 0;
        CHECK(allocate_wide_draft_budget(raw, room, 1024, out, &tot_rows, &tot_drafts), "small ok");
        CHECK(tot_rows == 96 && tot_rows < kWideMinProdRows, "small batch stays < 193");
    }
}

void test_stage_b_multislot_batch_acceptance() {
    auto run_case = [&](int C, int rows_per_slot, bool inject_single_fault, bool inject_all_fault) {
        const int M = C * rows_per_slot;
        const int K = rows_per_slot - 1;
        std::vector<std::vector<int32_t>> props(static_cast<size_t>(C), std::vector<int32_t>(static_cast<size_t>(K)));
        std::vector<WidePlanCandidate> cands(static_cast<size_t>(C));
        std::vector<WideBatchSlotMeta> meta(static_cast<size_t>(C));

        for (int i = 0; i < C; ++i) {
            for (int j = 0; j < K; ++j) {
                props[static_cast<size_t>(i)][static_cast<size_t>(j)] = 100 + ((i * 73 + j * 11) % 4000);
            }
            auto& c = cands[static_cast<size_t>(i)];
            c.slot          = i;
            c.base          = 120 + i * 3;
            c.last_token    = 42 + i;
            c.model_len     = 32768;
            c.max_tokens    = 500;
            c.generated     = 10;
            c.reset_epoch   = static_cast<uint64_t>(i + 1);
            c.proposals     = (K > 0) ? props[static_cast<size_t>(i)].data() : nullptr;
            c.proposed_k    = K;
            c.sample_params = {static_cast<uint64_t>(1000 + i), 0.0f, 1.0f, 0, 0};
            c.ignore_eos    = false;
            c.eos_token     = ds41::kEosTokenId;

            meta[static_cast<size_t>(i)] = {10, 500, 32768, ds41::kVocabSize, ds41::kEosTokenId, false, false};
        }

        WidePlanLimits lim{};
        lim.wide_cap = 1024;
        lim.max_batch_tokens = 1024;
        lim.max_runs = 128;
        lim.max_slots = 128;
        lim.min_rows = 193;

        WidePlan plan{};
        std::string err;
        CHECK(build_wide_plan(cands, lim, plan, &err), "build %dx%d plan: %s", C, rows_per_slot, err.c_str());
        CHECK(plan.total_rows == M && static_cast<int>(plan.runs.size()) == C, "plan dims %dx%d", C, rows_per_slot);

        // Verify wire round-trip for this full multi-slot plan.
        std::vector<uint8_t> pkt;
        CHECK(encode_wide_forward(plan, 777u, kWideFwdFlagHasSampleParams, pkt), "encode %dx%d", C, rows_per_slot);
        CHECK(pkt.size() == wide_forward_wire_bytes(static_cast<size_t>(M)), "wire fwd size %dx%d", C, rows_per_slot);
        CHECK(pkt.size() <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes, "fits RDMA ctrl slot");
        WideForwardHeader fh{};
        WidePlan decoded{};
        CHECK(decode_wide_forward(pkt.data(), pkt.size(), lim, fh, decoded, 0u, false, true, &err),
              "decode %dx%d: %s", C, rows_per_slot, err.c_str());
        CHECK(decoded.runs.size() == plan.runs.size() && decoded.total_even_records == plan.total_even_records,
              "decoded runs match %dx%d", C, rows_per_slot);

        std::vector<int32_t> draws(static_cast<size_t>(M), 0);
        std::vector<uint8_t> faults(static_cast<size_t>(M), 0u);
        std::vector<int32_t> want_keep(static_cast<size_t>(C), 0);

        for (int i = 0; i < C; ++i) {
            const WideRun& run = plan.runs[static_cast<size_t>(i)];
            // Default: all proposals match + bonus token 9999.
            for (int j = 0; j < K; ++j) draws[static_cast<size_t>(run.first + j)] = props[static_cast<size_t>(i)][static_cast<size_t>(j)];
            draws[static_cast<size_t>(run.first + K)] = 9999;

            if (inject_all_fault) {
                faults[static_cast<size_t>(run.first)] = 1u;
                want_keep[static_cast<size_t>(i)] = 0;
            } else if (inject_single_fault && i == 5) {
                // Reachable fault on slot 5 at row 2 (after matching 2 proposals).
                faults[static_cast<size_t>(run.first + 2)] = 1u;
                want_keep[static_cast<size_t>(i)] = 0;
            } else if (i % 5 == 0) {
                // Reject at proposal 0 (emit 1 correction token) + unreachable fault at row K!
                draws[static_cast<size_t>(run.first)] = 8888;
                if (K >= 2) faults[static_cast<size_t>(run.first + K)] = 1u;
                want_keep[static_cast<size_t>(i)] = 1;
            } else if (i % 5 == 1) {
                // Full accept + bonus token!
                want_keep[static_cast<size_t>(i)] = rows_per_slot;
            } else if (i % 5 == 2) {
                // Mid-chain EOS at row min(3, K-1) + unreachable fault behind EOS!
                const int eos_j = std::min(3, std::max(0, K - 1));
                draws[static_cast<size_t>(run.first + eos_j)] = ds41::kEosTokenId;
                if (eos_j + 1 < rows_per_slot) faults[static_cast<size_t>(run.first + eos_j + 1)] = 1u;
                want_keep[static_cast<size_t>(i)] = eos_j + 1;
            } else if (i % 5 == 3) {
                // Partial mismatch at j = min(i + 2, K - 1).
                const int mm = std::min(i + 2, std::max(0, K - 1));
                draws[static_cast<size_t>(run.first + mm)] = 7777;
                want_keep[static_cast<size_t>(i)] = mm + 1;
            } else {
                // max_tokens stop at 4 emitted tokens.
                meta[static_cast<size_t>(i)].max_tokens = 14; // generated=10 -> room 4
                want_keep[static_cast<size_t>(i)] = std::min(4, rows_per_slot);
            }
        }

        const auto bacc = evaluate_wide_batch_acceptance(plan, meta, draws.data(), faults.data());
        CHECK(bacc.results.size() == static_cast<size_t>(C) && bacc.finish_items.size() == static_cast<size_t>(C),
              "bacc size %dx%d", C, rows_per_slot);
        CHECK(bacc.batch_all_abort == inject_all_fault, "batch_all_abort=%d want=%d",
              bacc.batch_all_abort ? 1 : 0, inject_all_fault ? 1 : 0);
        if (inject_single_fault && !inject_all_fault) {
            CHECK(bacc.faulted_runs == 1 && bacc.results[5].stop_reason == WideStopReason::kFault &&
                      bacc.finish_items[5].accepted_inputs == 0,
                  "only slot 5 faulted & rolled back");
        }
        for (int i = 0; i < C; ++i) {
            CHECK(bacc.finish_items[static_cast<size_t>(i)].slot == i, "finish item slot %d", i);
            CHECK(bacc.finish_items[static_cast<size_t>(i)].accepted_inputs == want_keep[static_cast<size_t>(i)],
                  "slot %d keep=%d want=%d", i, bacc.finish_items[static_cast<size_t>(i)].accepted_inputs,
                  want_keep[static_cast<size_t>(i)]);
        }

        // Encode & decode CMD_WIDE_FINISH for this batch.
        std::vector<uint8_t> fpkt;
        const uint32_t fflags = bacc.batch_all_abort ? kWideFinishFlagAbort : 0u;
        CHECK(encode_wide_finish(777u, fflags, bacc.finish_items.data(), bacc.finish_items.size(), fpkt),
              "encode finish %dx%d", C, rows_per_slot);
        CHECK(fpkt.size() == wide_finish_wire_bytes(static_cast<size_t>(C)), "finish wire bytes");
        WideFinishHeader fin_h{};
        std::vector<WideFinishItem> fin_dec;
        CHECK(decode_wide_finish(fpkt.data(), fpkt.size(), fin_h, fin_dec, &plan, 777u, true, &err),
              "decode finish %dx%d: %s", C, rows_per_slot, err.c_str());
        CHECK(fin_dec.size() == static_cast<size_t>(C), "finish item count %d", C);
    };

    run_case(16, 64, /*single_fault=*/false, /*all_fault=*/false); // 16 x 64 = 1,024 healthy + unreachable faults
    run_case(16, 64, /*single_fault=*/true,  /*all_fault=*/false); // 16 x 64 = 1,024 with 1 faulted slot, 15 healthy
    run_case(16, 64, /*single_fault=*/false, /*all_fault=*/true);  // 16 x 64 = 1,024 all fault -> batch abort
    run_case(64, 16, /*single_fault=*/false, /*all_fault=*/false); // 64 x 16 = 1,024 healthy + unreachable faults
    run_case(64, 16, /*single_fault=*/true,  /*all_fault=*/false); // 64 x 16 = 1,024 with 1 faulted slot, 63 healthy
}

void test_stage_b_multislot_swa_carry_isolation() {
    struct Shape { int B; int M; };
    const Shape shapes[] = {{2, 512}, {2, 768}, {2, 1024}, {16, 512}, {16, 768}, {16, 1024}, {64, 512}, {64, 768}, {64, 1024}};

    for (const Shape sh : shapes) {
        const int num_slots = sh.B + 2; // slot 0 and slot sh.B+1 are untouched canaries
        const int base_per  = sh.M / sh.B;
        const int rem       = sh.M % sh.B;

        std::vector<WideRun> runs(static_cast<size_t>(sh.B));
        int32_t row_off = 0;
        int32_t ev_off  = 0;
        for (int i = 0; i < sh.B; ++i) {
            const int cnt  = base_per + (i < rem ? 1 : 0);
            const int base = (i % 2 == 0) ? (128 + i * 2) : (129 + i * 2); // mix of even & odd bases
            // Heterogeneous keeps covering 0, 1, 2, partial, 128-wrap, full
            int keep = (i % 6 == 0) ? 0 : (i % 6 == 1) ? 1 : (i % 6 == 2) ? cnt : (cnt / 2 + (i % 3));
            if (keep > cnt) keep = cnt;
            runs[static_cast<size_t>(i)] = {i + 1, base, row_off, cnt, ev_off, keep};
            row_off += cnt;
            ev_off  += even_count_for_run(base, cnt);
        }
        CHECK(row_off == sh.M, "row_off == M");
        CHECK(static_cast<uint64_t>(ev_off) <= even_capacity_bound(static_cast<uint64_t>(sh.M), static_cast<uint64_t>(sh.B)),
              "even_cap bound B=%d M=%d", sh.B, sh.M);

        // Initial per-slot SWA ring [num_slots][128] and live carry [num_slots]
        constexpr int32_t kCanary = 0x5A5A0001;
        std::vector<std::array<int32_t, 128>> init_ring(static_cast<size_t>(num_slots));
        std::vector<int32_t> init_carry_pos(static_cast<size_t>(num_slots), -1);
        std::vector<int32_t> init_carry_val(static_cast<size_t>(num_slots), kCanary);
        for (int s = 0; s < num_slots; ++s) init_ring[static_cast<size_t>(s)].fill(kCanary);
        for (const auto& run : runs) {
            for (int p = 0; p < run.base; ++p) {
                init_ring[static_cast<size_t>(run.slot)][static_cast<size_t>(p & 127)] = (run.slot << 16) | p;
            }
            if (run.base & 1) {
                init_carry_pos[static_cast<size_t>(run.slot)] = run.base - 1;
                init_carry_val[static_cast<size_t>(run.slot)] = (run.slot << 16) | (run.base - 1);
            }
        }

        // Populate flat staged SWA [M] and staged even [ev_off]
        std::vector<int32_t> stage_swa(static_cast<size_t>(sh.M), -1);
        std::vector<int32_t> stage_even(static_cast<size_t>(ev_off), -1);
        for (const auto& run : runs) {
            for (int j = 0; j < run.count; ++j) {
                const int val = (run.slot << 16) | (run.base + j);
                stage_swa[static_cast<size_t>(run.first + j)] = val;
                const int ev = even_record_slot(run, j);
                if (ev >= 0) stage_even[static_cast<size_t>(ev)] = val;
            }
        }

        // Apply staged SWA & deferred carry commit across all B runs.
        auto wide_ring      = init_ring;
        auto wide_carry_pos = init_carry_pos;
        auto wide_carry_val = init_carry_val;
        for (const auto& run : runs) {
            for (int tail = 0; tail < 128; ++tail) {
                int32_t srow = -1, rpos = -1;
                if (swa_commit_tail(run, tail, srow, rpos)) {
                    wide_ring[static_cast<size_t>(run.slot)][static_cast<size_t>(rpos)] =
                        stage_swa[static_cast<size_t>(srow)];
                }
            }
            const CarryCommitAction act = carry_commit_action(run);
            if (act.copy_payload) {
                wide_carry_val[static_cast<size_t>(run.slot)] = stage_even[static_cast<size_t>(act.stage_even_slot)];
            }
            if (act.write_tag) {
                wide_carry_pos[static_cast<size_t>(run.slot)] = act.new_carry_pos;
            }
        }

        // Independent solo serial 1-by-1 reference per slot.
        auto ref_ring      = init_ring;
        auto ref_carry_pos = init_carry_pos;
        auto ref_carry_val = init_carry_val;
        for (const auto& run : runs) {
            for (int j = 0; j < run.keep; ++j) {
                const int pos = run.base + j;
                const int val = (run.slot << 16) | pos;
                ref_ring[static_cast<size_t>(run.slot)][static_cast<size_t>(pos & 127)] = val;
                if ((pos & 1) == 0) {
                    ref_carry_pos[static_cast<size_t>(run.slot)] = pos;
                    ref_carry_val[static_cast<size_t>(run.slot)] = val;
                } else {
                    ref_carry_pos[static_cast<size_t>(run.slot)] = -1;
                }
            }
        }

        CHECK(wide_ring == ref_ring, "multi-slot SWA mismatch B=%d M=%d", sh.B, sh.M);
        CHECK(wide_carry_pos == ref_carry_pos && wide_carry_val == ref_carry_val,
              "multi-slot carry mismatch B=%d M=%d", sh.B, sh.M);
    }
}

void test_stage_b_memory_and_agreement() {
    CHECK(device_payload_bytes(1024, 128) == 49024000ULL, "M=1024 C=128 == 49,024,000 B (~46.75 MiB)");
    CHECK(device_payload_bytes(1024, 64)  == 48629248ULL, "M=1024 C=64  == 48,629,248 B (~46.38 MiB)");
    CHECK(device_payload_bytes(512, 1)    == 24117272ULL, "M=512  C=1   == 24,117,272 B (~23.00 MiB)");
    CHECK(device_payload_bytes(0, 0)      == 0ULL,        "OFF == 0 B");
    CHECK(wide_forward_wire_bytes(1024)   == 36892u &&
              wide_forward_wire_bytes(1024) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes,
          "M=1024 wire fwd 36,892 B << 327,664 B");
    CHECK(wide_finish_wire_bytes(64) == 540u &&
              wide_finish_wire_bytes(128) == 1052u,
          "finish wire bytes C=64/128");

    const uint64_t seed = 0x123456789ABCDEF0ULL;
    WideVerifyConfig off{0}, st_a{512}, st_b{1024};
    CHECK(off.fold_startup_agreement(seed) == seed, "OFF leaves StartupAgreement digest identical");
    CHECK(st_a.fold_startup_agreement(seed) != seed, "M=512 folds StartupAgreement");
    CHECK(st_b.fold_startup_agreement(seed) != seed, "M=1024 folds StartupAgreement");
    CHECK(st_a.fold_startup_agreement(seed) != st_b.fold_startup_agreement(seed),
          "M=512 and M=1024 produce distinct StartupAgreement digests");

    // Replicated wide-verify Engram compact RoCE eligibility across M=193..1024
    // even when sp_min_m=256 (kSp256) or sp_min_m=640 (TP4 default).
    for (int m : {193, 256, 384, 512, 640, 768, 1024}) {
        CHECK(ds41::engram_dpf::can_use_compact_roce_m(m, 256, /*force_replicated=*/true),
              "replicated wide verify M=%d must stay on compact RoCE even at sp_min_m=256", m);
        CHECK(ds41::engram_dpf::can_use_compact_roce_m(m, 640, /*force_replicated=*/true),
              "replicated wide verify M=%d must stay on compact RoCE even at sp_min_m=640", m);
    }
    CHECK(!ds41::engram_dpf::can_use_compact_roce_m(1025, 256, /*force_replicated=*/true),
          "M=1025 exceeds kCompactRoceMaxM even when force_replicated=true");
    CHECK(!ds41::engram_dpf::can_use_compact_roce_m(256, 256, /*force_replicated=*/false),
          "default non-replicated M=256 at sp_min_m=256 unchanged");

    // Verify 128-slot IDs (64..127) work seamlessly in WidePlan for DS41_MAX_SLOTS=128.
    WidePlanLimits lim128{};
    lim128.wide_cap = 1024;
    lim128.max_batch_tokens = 1024;
    lim128.max_runs = 128;
    lim128.max_slots = 128;
    std::vector<WidePlanCandidate> hi_cands(16);
    std::vector<std::vector<int32_t>> hi_props(16, std::vector<int32_t>(63, 77));
    for (int i = 0; i < 16; ++i) {
        auto& c = hi_cands[static_cast<size_t>(i)];
        c.slot       = 112 + i; // slots 112..127
        c.base       = 200 + i;
        c.last_token = 10 + i;
        c.model_len  = 4096;
        c.max_tokens = 1000;
        c.generated  = 0;
        c.proposals  = hi_props[static_cast<size_t>(i)].data();
        c.proposed_k = 63;
    }
    WidePlan hi_plan;
    CHECK(build_wide_plan(hi_cands, lim128, hi_plan) && hi_plan.total_rows == 1024 &&
              hi_plan.runs.back().slot == 127,
          "16x64=1024 WidePlan with slots 112..127 valid");
}

static void test_rc2_selective_wide_admission() {
    auto verify_partition = [&](size_t B, const WideAdmissionPlan& p, const char* tag) {
        std::vector<uint8_t> seen(B, 0u);
        for (size_t k = 0; k < p.wide_indices.size(); ++k) {
            const size_t idx = p.wide_indices[k];
            CHECK(idx < B && seen[idx] == 0u, "%s: valid unique wide idx", tag);
            if (k > 0) CHECK(p.wide_indices[k - 1] < idx, "%s: ascending wide idx", tag);
            seen[idx] = 1u;
        }
        for (size_t k = 0; k < p.ordinary_indices.size(); ++k) {
            const size_t idx = p.ordinary_indices[k];
            CHECK(idx < B && seen[idx] == 0u, "%s: valid unique ordinary idx", tag);
            if (k > 0) CHECK(p.ordinary_indices[k - 1] < idx, "%s: ascending ordinary idx", tag);
            seen[idx] = 1u;
        }
        for (size_t i = 0; i < B; ++i) {
            CHECK(seen[i] == 1u, "%s: slot %zu must not be dropped/starved", tag, i);
        }
        CHECK(p.alloc_k.size() == p.wide_indices.size(), "%s: alloc_k matches wide_indices", tag);
    };

    // 1. Solo whole-file edit (B=1, raw_k=500) -> 1-pass wide; short copy (raw_k=10) -> ordinary.
    {
        WideAdmissionInput in{1024, 128, 192, {1u}, {500}, {1000}, {}, 0, 0};
        const auto p = plan_selective_wide_admission(in);
        CHECK(p.use_wide && p.wide_indices.size() == 1u && p.ordinary_indices.empty() &&
                  p.planned_rows == 501 && p.alloc_k[0] == 500,
              "B=1 whole-file enters wide");
        verify_partition(1u, p, "B=1 wide");

        WideAdmissionInput in_short{1024, 128, 192, {1u}, {10}, {1000}, {}, 0, 0};
        CHECK(!plan_selective_wide_admission(in_short).use_wide, "B=1 short stays ordinary");
    }

    // 2. Homogeneous 64-agent and 128-agent copy waves -> 1-pass wide (M=1024).
    {
        WideAdmissionInput in64{1024, 128, 192, std::vector<uint8_t>(64, 1u),
                                std::vector<int32_t>(64, 100), std::vector<int32_t>(64, 500), {}, 0, 0};
        const auto p64 = plan_selective_wide_admission(in64);
        CHECK(p64.use_wide && p64.wide_indices.size() == 64u && p64.ordinary_indices.empty() &&
                  p64.planned_rows == 1024 && p64.net_extra_drafts == 832,
              "64x100 enters 1-pass wide M=1024");
        verify_partition(64u, p64, "64x100");

        WideAdmissionInput in128{1024, 128, 512, std::vector<uint8_t>(128, 1u),
                                 std::vector<int32_t>(128, 10), std::vector<int32_t>(128, 500), {}, 0, 0};
        const auto p128 = plan_selective_wide_admission(in128);
        CHECK(p128.use_wide && p128.wide_indices.size() == 128u && p128.ordinary_indices.empty() &&
                  p128.planned_rows == 1024 && p128.net_extra_drafts == 512,
              "128x10 enters 1-pass wide M=1024");
        verify_partition(128u, p128, "128x10");
    }

    // 3. Weak copy waves stay ordinary (NO transaction takeover!).
    {
        // 1 weak 70-token match among 128 prose slots: must NOT hijack the 127 DSpark neural slots!
        WideAdmissionInput in_weak{1024, 128, 512, std::vector<uint8_t>(128, 1u),
                                   std::vector<int32_t>(128, 0), std::vector<int32_t>(128, 500), {}, 0, 0};
        in_weak.raw_k[17] = 70;
        CHECK(!plan_selective_wide_admission(in_weak).use_wide,
              "128-agent 1x70 weak match stays ordinary");

        // 128 slots each with K=1 (128 drafts <= 384 ordinary draft cap): net_extra == 0 -> stays ordinary!
        WideAdmissionInput in_k1{1024, 128, 512, std::vector<uint8_t>(128, 1u),
                                 std::vector<int32_t>(128, 1), std::vector<int32_t>(128, 500), {}, 0, 0};
        CHECK(!plan_selective_wide_admission(in_k1).use_wide,
              "128x1 covered by ordinary decode stays ordinary");
    }

    // 4. Mixed eligible + ineligible waves (64 & 128): ineligible slots NEVER veto eligible copy winners
    //    and NEVER starve (they stay in ordinary_indices to run in the same step!).
    {
        WideAdmissionInput in64_mix{1024, 128, 192, std::vector<uint8_t>(64, 1u),
                                    std::vector<int32_t>(64, 100), std::vector<int32_t>(64, 500), {}, 0, 0};
        for (size_t bad : {size_t(3), size_t(19), size_t(41), size_t(63)}) {
            in64_mix.eligible[bad] = 0u;
            in64_mix.raw_k[bad]    = 0;
            in64_mix.room_k[bad]   = 0;
        }
        const auto p = plan_selective_wide_admission(in64_mix);
        CHECK(p.use_wide && p.wide_indices.size() == 60u && p.ordinary_indices.size() == 4u &&
                  p.planned_rows == 1024,
              "60 copy + 4 ineligible splits cleanly without veto");
        CHECK(p.ordinary_indices == std::vector<size_t>({3u, 19u, 41u, 63u}),
              "exact 4 ineligible slots preserved for same-step ordinary decode");
        verify_partition(64u, p, "60+4 mix");

        WideAdmissionInput in128_one_bad{1024, 128, 512, std::vector<uint8_t>(128, 1u),
                                         std::vector<int32_t>(128, 20), std::vector<int32_t>(128, 500), {}, 0, 0};
        in128_one_bad.eligible[127] = 0u;
        in128_one_bad.raw_k[127]    = 0;
        const auto p127 = plan_selective_wide_admission(in128_one_bad);
        CHECK(p127.use_wide && p127.wide_indices.size() == 127u &&
                  p127.ordinary_indices == std::vector<size_t>({127u}) &&
                  p127.planned_rows == 1024,
              "127 copy + 1 ineligible does not veto wave");
        verify_partition(128u, p127, "127+1 mix");
    }

    // 5. Mixed copy + prose/code wave (32 copy + 96 non-copy): routes ONLY the 32 copy winners to wide
    //    (full K=31 each!) while keeping the 96 prose/code slots on ordinary DSpark neural drafting!
    {
        WideAdmissionInput in_mix{1024, 128, 512, std::vector<uint8_t>(128, 1u),
                                  std::vector<int32_t>(128, 0), std::vector<int32_t>(128, 500), {}, 0, 0};
        for (size_t i = 0; i < 32; ++i) in_mix.raw_k[i * 4u] = 64;
        const auto p = plan_selective_wide_admission(in_mix);
        CHECK(p.use_wide && p.wide_indices.size() == 32u && p.ordinary_indices.size() == 96u &&
                  p.planned_rows == 1024 && p.alloc_k[0] == 31,
              "32 copy + 96 prose splits 32 wide (K=31) + 96 ordinary DSpark");
        verify_partition(128u, p, "32+96 split");
    }

    // 6. Copy-dominant wave (62 copy + 2 non-copy): folds 2 non-copy slots into 1-pass wide.
    {
        WideAdmissionInput in_dom{1024, 128, 192, std::vector<uint8_t>(64, 1u),
                                  std::vector<int32_t>(64, 100), std::vector<int32_t>(64, 500), {}, 0, 0};
        in_dom.raw_k[10] = 0;
        in_dom.raw_k[50] = 0;
        const auto p = plan_selective_wide_admission(in_dom);
        CHECK(p.use_wide && p.wide_indices.size() == 64u && p.ordinary_indices.empty() &&
                  p.planned_rows == 1024 && p.alloc_k[10] == 0 && p.alloc_k[50] == 0,
              "62 copy + 2 non-copy folds into 1-pass wide");
        verify_partition(64u, p, "62+2 fold");
    }

    // 7. B > wide_run_cap (128 active, wide_run_cap=64, 80 copy winners): selects top-64 copy winners cleanly.
    {
        WideAdmissionInput in_cap{1024, 64, 192, std::vector<uint8_t>(128, 1u),
                                  std::vector<int32_t>(128, 0), std::vector<int32_t>(128, 500), {}, 0, 0};
        for (size_t i = 0; i < 80; ++i) in_cap.raw_k[i] = 20 + static_cast<int32_t>(i);
        const auto p = plan_selective_wide_admission(in_cap);
        CHECK(p.use_wide && p.wide_indices.size() == 64u && p.ordinary_indices.size() == 64u &&
                  p.wide_indices.front() == 16u && p.wide_indices.back() == 79u,
              "B=128 with wide_run_cap=64 selects top-64 copy winners in ascending order");
        verify_partition(128u, p, "cap64 topk");
    }

    // 8. Suspended prefill slice cap (`slice_row_cap = kForeignRows = 640`): keeps wide admission <= 640
    //    even when DS41_WIDE_VERIFY_MAX_M=1024 so forward_tokens never rejects a wide pass during slicing.
    {
        constexpr int32_t kSuspendedCap = 640;
        WideAdmissionInput in_susp{kSuspendedCap, 128, 192, std::vector<uint8_t>(64, 1u),
                                   std::vector<int32_t>(64, 100), std::vector<int32_t>(64, 500), {}, 0, 0};
        in_susp.eligible[63] = 0u;
        in_susp.raw_k[63]    = 0;
        in_susp.room_k[63]   = 0;
        const auto p = plan_selective_wide_admission(in_susp);
        CHECK(p.use_wide && p.wide_indices.size() == 63u &&
                  p.ordinary_indices == std::vector<size_t>({63u}) &&
                  p.planned_rows == kSuspendedCap && p.planned_rows <= kSuspendedCap,
              "suspended prefill slice clamps wide_max_m to kForeignRows=640");
        verify_partition(64u, p, "suspended 640");
    }

    // 9. Source-wiring pins in 12_step_tp4.cuh and 29_decode_forward.cuh.
    {
        auto read_src = [](const char* path) {
            std::ifstream ifs(path);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        };
        const std::string step = read_src("src/engine/12_step_tp4.cuh");
        const std::string dec  = read_src("src/runtime/29_decode_forward.cuh");
        CHECK(step.find("ds41::prefill_slice::kForeignRows") != std::string::npos,
              "12_step_tp4.cuh caps wide_max_m to kForeignRows when slice active");
        CHECK(step.find("engine->metrics.emitted_tokens_total += static_cast<uint64_t>(bacc.total_emitted);") != std::string::npos,
              "12_step_tp4.cuh updates emitted_tokens_total on wide path");
        CHECK(step.find("publish_early_locked(engine, produced);") != std::string::npos,
              "12_step_tp4.cuh publishes early between wide and ordinary subwaves");
        CHECK(dec.find("rt_wide_commit_slot_taps_hidden_kernel") != std::string::npos,
              "29_decode_forward.cuh launches batched tap/hidden scatter kernel");
        CHECK(dec.find("build_wide_dspark_window_batch") != std::string::npos,
              "29_decode_forward.cuh builds single batched DSpark window commit");
    }
}

static void test_rc2_batched_dspark_window_commit() {
    constexpr int32_t kWin = ds41::kSwaWindow; // 128

    // Model both serial per-slot commit and batched `build_wide_dspark_window_batch` commit
    // into a [128 slots x 128 ring] window state, verifying 100% bit-exact equivalence + rollback safety.
    struct SimWin {
        std::vector<std::vector<int32_t>> ring_row; // [128][128]: stored batch_row tag (-1 = sentinel)
        std::vector<int32_t> last_pos;
        std::vector<int32_t> valid_cnt;
        SimWin() : ring_row(128, std::vector<int32_t>(ds41::kSwaWindow, -1)), last_pos(128, 50), valid_cnt(128, 51) {
            for (int s = 0; s < 128; ++s) {
                for (int p = 0; p <= 50; ++p) ring_row[static_cast<size_t>(s)][static_cast<size_t>(p)] = -(s * 1000 + p + 1);
            }
        }
        void trunc(int32_t slot, int32_t len) {
            const size_t s = static_cast<size_t>(slot);
            if (len <= 0) { last_pos[s] = -1; valid_cnt[s] = 0; return; }
            if (last_pos[s] >= len) {
                const int32_t drop = last_pos[s] - (len - 1);
                last_pos[s] = len - 1;
                valid_cnt[s] = std::max(0, valid_cnt[s] - drop);
            }
        }
        void commit_batch(const int32_t* slots, const int32_t* rows, const int32_t* pos, int32_t n) {
            for (int32_t i = 0; i < n; ++i) {
                const size_t s = static_cast<size_t>(slots[i]);
                ring_row[s][static_cast<size_t>(pos[i] % ds41::kSwaWindow)] = rows[i];
                if (last_pos[s] >= 0 && pos[i] == last_pos[s] + 1) {
                    last_pos[s] = pos[i];
                    valid_cnt[s] = std::min<int32_t>(ds41::kSwaWindow, valid_cnt[s] + 1);
                } else {
                    last_pos[s] = pos[i];
                    valid_cnt[s] = 1;
                }
            }
        }
    };

    // Build a 128-run mixed-keep batch (keep=0 aborted, keep=1, 7, 127, 128, 129, 200 across slots 0..127).
    std::vector<WideRun> runs;
    int32_t cur_first = 0;
    const int32_t keep_pat[7] = {0, 1, 7, 12, 0, 5, 16};
    for (int s = 0; s < 128; ++s) {
        WideRun r{};
        r.slot  = s;
        r.base  = 51 + (s % 5);
        r.first = cur_first;
        r.count = 8 + (s % 9);
        r.keep  = std::min(r.count, keep_pat[s % 7]);
        cur_first += r.count;
        runs.push_back(r);
    }
    // Also test a solo long run (keep=512 > kWin=128) separately.
    std::vector<WideRun> solo_runs(1);
    solo_runs[0].slot  = 7;
    solo_runs[0].base  = 100;
    solo_runs[0].first = 0;
    solo_runs[0].count = 512;
    solo_runs[0].keep  = 512;

    auto verify_runs = [&](const std::vector<WideRun>& test_runs, const char* tag) {
        SimWin serial{}, batched{};
        int serial_calls = 0;
        for (const auto& run : test_runs) {
            if (run.keep <= 0) continue;
            serial.trunc(run.slot, run.keep >= kWin ? 0 : run.base);
            const int32_t n_win = std::min(run.keep, kWin);
            const int32_t j0 = run.keep - n_win;
            std::vector<int32_t> sl(static_cast<size_t>(n_win)), rw(static_cast<size_t>(n_win)), ps(static_cast<size_t>(n_win));
            for (int32_t k = 0; k < n_win; ++k) {
                sl[static_cast<size_t>(k)] = run.slot;
                rw[static_cast<size_t>(k)] = run.first + j0 + k;
                ps[static_cast<size_t>(k)] = run.base + j0 + k;
            }
            serial.commit_batch(sl.data(), rw.data(), ps.data(), n_win);
            ++serial_calls;
        }

        // Batched path: truncate all kept runs, build ONE concatenated batch, commit in <=128-row chunks.
        for (const auto& run : test_runs) {
            if (run.keep <= 0) continue;
            batched.trunc(run.slot, run.keep >= kWin ? 0 : run.base);
        }
        const auto wb = build_wide_dspark_window_batch(test_runs, kWin);
        int batched_chunks = 0;
        for (size_t c0 = 0; c0 < wb.win_slots.size(); c0 += static_cast<size_t>(kWin)) {
            const int32_t nc = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(kWin), wb.win_slots.size() - c0));
            batched.commit_batch(wb.win_slots.data() + c0, wb.win_rows.data() + c0, wb.win_pos.data() + c0, nc);
            ++batched_chunks;
        }

        CHECK(batched.ring_row == serial.ring_row, "%s: batched ring_row bit-exact vs serial", tag);
        CHECK(batched.last_pos == serial.last_pos, "%s: batched last_pos bit-exact vs serial", tag);
        CHECK(batched.valid_cnt == serial.valid_cnt, "%s: batched valid_cnt bit-exact vs serial", tag);
        // Zero-keep runs must keep their untouched pre-existing ring entries.
        for (const auto& run : test_runs) {
            if (run.keep == 0) {
                CHECK(batched.last_pos[static_cast<size_t>(run.slot)] == 50,
                      "%s: zero-keep slot %d preserved", tag, run.slot);
            }
        }
        if (serial_calls > 16) {
            CHECK(batched_chunks * 8 <= serial_calls,
                  "%s: batched chunks (%d) drastically fewer than serial calls (%d)",
                  tag, batched_chunks, serial_calls);
        }
    };

    verify_runs(runs, "128-slot mixed batch");
    verify_runs(solo_runs, "solo keep=512 > 128");
}

static void test_multislot_req_slot_alignment_and_prefix_share() {
    // Reproduces the live C=16 multi-slot failure where non-monotone req_id -> slot_id mapping
    // (e.g. warmup freeing slot 0, parked C=1 holding slot 1, and an exact=1 prefix-shared request
    // landing on slot 6 at pos=1150 while earlier req_ids hold higher slots at different positions)
    // caused build_wide_plan(..., sort_slot_major=true) to permute wplan.runs relative to req_ids.
    constexpr size_t B = 16u;
    const int32_t slots[B] = {15, 14, 13, 12, 11, 10, 6, 9, 8, 7, 5, 4, 3, 2, 0, 16};
    const int32_t init_pos[B] = {
        1100, 1104, 1108, 1112, 1116, 1120, 1150, 1124,
        1128, 1132, 1136, 1140, 1144, 1148, 1096, 1152
    };

    struct SimReq {
        uint64_t req_id = 0;
        int32_t slot = 0;
        int32_t next_pos = 0;
        int32_t last_token = 0;
        int32_t generated = 0;
        std::vector<int32_t> target_stream;
        std::vector<int32_t> emitted;
    };

    std::vector<SimReq> reqs(B);
    std::vector<int32_t> kv_slot_seq_len(32, 0);
    for (size_t i = 0; i < B; ++i) {
        reqs[i].req_id     = 1001ULL + i;
        reqs[i].slot       = slots[i];
        reqs[i].next_pos   = init_pos[i];
        reqs[i].last_token = 500 + static_cast<int32_t>(i);
        reqs[i].generated  = 1;
        kv_slot_seq_len[static_cast<size_t>(slots[i])] = init_pos[i];
        reqs[i].target_stream.resize(256);
        for (size_t t = 0; t < reqs[i].target_stream.size(); ++t) {
            reqs[i].target_stream[t] = 10000 + static_cast<int32_t>(i) * 1000 + static_cast<int32_t>(t);
        }
    }

    WidePlanLimits lim{};
    lim.wide_cap         = 1024;
    lim.max_batch_tokens = 1024;
    lim.max_runs         = 64;
    lim.max_slots        = 32;
    lim.vocab_size       = 131072;
    lim.model_len        = 8192;
    lim.min_rows         = kWideMinProdRows;

    for (int step = 0; step < 5; ++step) {
        std::vector<uint64_t> raw_ids(B);
        std::vector<int32_t>  raw_slots(B);
        std::vector<std::vector<int32_t>> props(B);
        std::vector<WidePlanCandidate> cands(B);

        for (size_t i = 0; i < B; ++i) {
            CHECK(kv_slot_seq_len[static_cast<size_t>(reqs[i].slot)] == reqs[i].next_pos,
                  "step %d req %zu: kv_slot_seq_len must match req.next_pos before wide_begin", step, i);
            raw_ids[i]   = reqs[i].req_id;
            raw_slots[i] = reqs[i].slot;
            const int32_t k_prop = 31;
            props[i].resize(static_cast<size_t>(k_prop));
            // Give each request a distinct mismatch index so next_seq_len diverges across slots.
            const int32_t diverge_at = static_cast<int32_t>((i * 3u + static_cast<size_t>(step) * 5u) % 24u);
            for (int32_t j = 0; j < k_prop; ++j) {
                const int32_t want = reqs[i].target_stream[reqs[i].emitted.size() + static_cast<size_t>(j)];
                props[i][static_cast<size_t>(j)] = (j == diverge_at) ? (want + 777) : want;
            }
            cands[i].slot       = reqs[i].slot;
            cands[i].base       = reqs[i].next_pos;
            cands[i].last_token = reqs[i].last_token;
            cands[i].model_len  = 8192;
            cands[i].max_tokens = 256;
            cands[i].generated  = reqs[i].generated;
            cands[i].proposals  = props[i].data();
            cands[i].proposed_k = k_prop;
            cands[i].eos_token  = 2;
        }

        WidePlan plan{};
        std::vector<uint64_t> aligned_ids;
        std::string err;
        CHECK(build_wide_plan(cands, lim, plan, &err, /*sort_slot_major=*/true),
              "step %d build_wide_plan ok: %s", step, err.c_str());
        CHECK(align_wide_req_ids_to_plan(raw_ids, raw_slots, plan, aligned_ids),
              "step %d align_wide_req_ids_to_plan ok", step);
        CHECK(aligned_ids.size() == B && aligned_ids != raw_ids,
              "step %d aligned_ids permutes non-monotone raw_ids to match slot-major runs", step);

        // Simulate target draws per row using each run's true owning request.
        std::vector<int32_t> draws(static_cast<size_t>(plan.total_rows), 0);
        std::vector<uint8_t> faults(static_cast<size_t>(plan.total_rows), 0u);
        std::vector<WideBatchSlotMeta> meta(B);
        for (size_t k = 0; k < B; ++k) {
            const size_t ridx = static_cast<size_t>(aligned_ids[k] - 1001ULL);
            const auto& r = reqs[ridx];
            CHECK(r.slot == plan.runs[k].slot, "step %d run %zu slot matches aligned req", step, k);
            meta[k] = {r.generated, 256, 8192, 131072, 2, false, false};
            for (int32_t j = 0; j < plan.runs[k].count; ++j) {
                const size_t t_idx = r.emitted.size() + static_cast<size_t>(j);
                draws[static_cast<size_t>(plan.runs[k].first + j)] =
                    (t_idx < r.target_stream.size()) ? r.target_stream[t_idx] : 2;
            }
        }

        const auto bacc = evaluate_wide_batch_acceptance(plan, meta, draws.data(), faults.data());
        for (size_t k = 0; k < B; ++k) {
            const size_t ridx = static_cast<size_t>(aligned_ids[k] - 1001ULL);
            auto& r = reqs[ridx];
            const auto& acc = bacc.results[k];
            const auto& fin = bacc.finish_items[k];
            CHECK(fin.slot == r.slot, "step %d finish slot matches aligned req", step);
            kv_slot_seq_len[static_cast<size_t>(fin.slot)] = plan.runs[k].base + fin.accepted_inputs;
            for (int32_t tok : acc.emitted) {
                const int32_t expect = r.target_stream[r.emitted.size()];
                CHECK(tok == expect, "step %d req %zu emitted token bit-exact (got %d want %d)",
                      step, ridx, tok, expect);
                r.emitted.push_back(tok);
                r.generated++;
            }
            r.next_pos   = acc.next_seq_len;
            r.last_token = acc.next_root;
            CHECK(kv_slot_seq_len[static_cast<size_t>(r.slot)] == r.next_pos,
                  "step %d req %zu post-commit kv_slot_seq_len == next_pos", step, ridx);
        }
    }

    // Fail-closed validation checks for align_wide_req_ids_to_plan.
    {
        WidePlan p{};
        WideRun r0{}; r0.slot = 2;
        WideRun r1{}; r1.slot = 6;
        p.runs = {r0, r1};
        std::vector<uint64_t> out;
        CHECK(!align_wide_req_ids_to_plan({10ULL}, {2}, p, out) && out.empty(), "reject size mismatch");
        CHECK(!align_wide_req_ids_to_plan({10ULL, 20ULL}, {2, 2}, p, out) && out.empty(), "reject dup slot");
        CHECK(!align_wide_req_ids_to_plan({10ULL, 20ULL}, {2, 7}, p, out) && out.empty(), "reject missing slot");
        CHECK(align_wide_req_ids_to_plan({10ULL, 20ULL}, {6, 2}, p, out) &&
                  out == std::vector<uint64_t>({20ULL, 10ULL}),
              "exact 2-slot swap alignment");
    }
}

static void test_survival_trim_and_solo_streak() {
    // 1. Survival-probability trimming of wide copy proposals.
    {
        CHECK(trim_wide_proposal_by_survival(nullptr, 0) == 0, "zero raw_k");
        CHECK(trim_wide_proposal_by_survival(nullptr, 128) == 128, "null probs keeps raw_k");
        std::vector<float> high(511, 0.999f);
        CHECK(trim_wide_proposal_by_survival(high.data(), 511) == 511,
              "high-confidence 511-token span preserved (0.999^511 ~= 0.60 > 0.05)");
        const float sharp[5] = {0.99f, 0.98f, 0.01f, 0.99f, 0.99f};
        CHECK(trim_wide_proposal_by_survival(sharp, 5) == 2,
              "sharp confidence cliff trims immediately before uncertain token");
        std::vector<float> decay(40, 0.8f); // 0.8^13 = 0.05497 >= 0.05, 0.8^14 = 0.04398 < 0.05
        CHECK(trim_wide_proposal_by_survival(decay.data(), 40) == 13,
              "geometric 0.8 decay trims at exact cumulative survival threshold 0.05");
        const float nan_p[3] = {0.9f, std::numeric_limits<float>::quiet_NaN(), 0.9f};
        CHECK(trim_wide_proposal_by_survival(nan_p, 3) == 1, "NaN prob treated as 0");
    }

    // 2. WideSoloStreak driven by real Config::from_env() + snap_long_copy_k across ALL valid
    //    DS41_EDIT_COPY_LONG and decode_max_m settings (verifying zero lockouts!).
    {
        auto env_cfg = [](const char* long_val) {
            setenv("DS41_EDIT_COPY", "1", 1);
            if (long_val) setenv("DS41_EDIT_COPY_LONG", long_val, 1);
            else unsetenv("DS41_EDIT_COPY_LONG");
            auto cfg = ds41::edit_copy::Config::from_env(4);
            unsetenv("DS41_EDIT_COPY");
            unsetenv("DS41_EDIT_COPY_LONG");
            return cfg;
        };

        struct MatrixCase {
            const char* long_env;
            int32_t decode_max_m;
            bool c1_long_ok;
            int32_t expect_reach;
            int32_t expect_init_cap;
        };
        const MatrixCase cases[] = {
            {"0",   192, false, 15,  255},
            {"1",   192, true,  127, 0  },
            {"128", 192, true,  127, 0  },
            {"144", 192, true,  127, 0  },
            {"159", 192, true,  159, 0  },
            {"191", 96,  true,  95,  0  },
            {"191", 128, true,  127, 0  },
            {"191", 160, true,  159, 0  },
            {"191", 192, true,  191, 0  },
            {"191", 192, false, 15,  255}, // e.g. C1 GPU pipeline active -> ordinary long copy disabled
        };
        for (const auto& tc : cases) {
            const auto cfg = env_cfg(tc.long_env);
            int32_t reach = ds41::kv_layout::kMaxCopyK;
            if (tc.c1_long_ok && cfg.long_enabled()) {
                const int32_t raw_cap = std::min(cfg.max_k, tc.decode_max_m - 1);
                reach = ds41::staged_swa::snap_long_copy_k(raw_cap, raw_cap);
            }
            CHECK(reach == tc.expect_reach,
                  "LONG=%s max_m=%d c1=%d: reachable_ordinary_k=%d want=%d",
                  tc.long_env, tc.decode_max_m, tc.c1_long_ok ? 1 : 0, reach, tc.expect_reach);

            WideSoloStreak s{};
            CHECK(s.effective_solo_cap(1024, reach, /*any_prefill_pending=*/false) == tc.expect_init_cap,
                  "LONG=%s max_m=%d c1=%d: initial solo cap", tc.long_env, tc.decode_max_m, tc.c1_long_ok ? 1 : 0);
            CHECK(s.effective_solo_cap(1024, reach, /*any_prefill_pending=*/true) == 0,
                  "LONG=%s max_m=%d c1=%d: any_prefill_pending yields solo wide",
                  tc.long_env, tc.decode_max_m, tc.c1_long_ok ? 1 : 0);

            if (tc.expect_init_cap == 0) {
                // Early edit mismatch (below confirm threshold, <75% accept) stays on fast M<=192
                // AND latches direct_denied so rewrite workloads never misfire a direct M=512 probe.
                if (reach >= 127) {
                    s.observe_ordinary_copy(reach, 57, reach, /*edit_transformed=*/false);
                    CHECK(s.effective_solo_cap(1024, reach, false) == 0 && !s.may_try_direct(1024, false),
                          "LONG=%s max_m=%d: early mismatch at 57 stays on M<=192 and latches direct_denied",
                          tc.long_env, tc.decode_max_m);
                }
                // Full accepted ordinary copy at `reach`:
                //   - reach < 127 (95) unlocks K=511
                //   - reach >= 127 untransformed full match unlocks K=1023 directly!
                s.observe_ordinary_copy(reach, reach, reach, /*edit_transformed=*/false);
                const int32_t want_cap = (reach >= WideSoloStreak::kConfirmAcceptThreshold) ? 1023 : 511;
                CHECK(s.effective_solo_cap(1024, reach, false) == want_cap,
                      "LONG=%s max_m=%d: full accept at reach=%d unlocks K=%d (got %d)",
                      tc.long_env, tc.decode_max_m, reach, want_cap, s.effective_solo_cap(1024, reach, false));
                // Transformed full match caps conservatively at K=511.
                WideSoloStreak s_xf{};
                s_xf.observe_ordinary_copy(reach, reach, reach, /*edit_transformed=*/true);
                CHECK(s_xf.effective_solo_cap(1024, reach, false) == 511,
                      "LONG=%s max_m=%d: transformed full accept unlocks K=511",
                      tc.long_env, tc.decode_max_m);
            } else {
                // Short ordinary copy ramps from 255 -> 511 at >= 75%% wide accept.
                s.observe_wide_outcome(255, 220);
                CHECK(s.effective_solo_cap(1024, reach, false) == 511,
                      "LONG=%s max_m=%d c1=%d: ramps 255 -> 511 at >=75%% accept",
                      tc.long_env, tc.decode_max_m, tc.c1_long_ok ? 1 : 0);
            }
            const int32_t cap_before_short = s.effective_solo_cap(1024, reach, false);
            // A short fully-accepted multi-slot wide run (e.g. K=31, acc=31) must NOT reset cap.
            s.observe_wide_outcome(31, 31);
            CHECK(s.effective_solo_cap(1024, reach, false) == cap_before_short,
                  "LONG=%s max_m=%d: short fully-accepted multi-slot run retains cap=%d",
                  tc.long_env, tc.decode_max_m, cap_before_short);
            // Low wide acceptance on a long solo step resets streak cleanly.
            s.observe_wide_outcome(511, 42);
            CHECK(s.effective_solo_cap(1024, reach, false) == tc.expect_init_cap,
                  "LONG=%s max_m=%d: low wide acceptance resets streak", tc.long_env, tc.decode_max_m);
        }

        // Verify wide_max_m - 1 clamps cleanly for smaller wide caps (256, 384).
        WideSoloStreak s_clamp{};
        CHECK(s_clamp.effective_solo_cap(256, 15, false) == 255, "clamps to wide_max_m - 1 at 256");
        s_clamp.observe_wide_outcome(255, 220);
        CHECK(s_clamp.effective_solo_cap(384, 15, false) == 383, "clamps to wide_max_m - 1 at 384");

        // Verify direct deep entry guard (yields to fast staged-SWA long probe when reachable >= 95),
        // direct_denied guard, partial 511 -> 1023 ramp, and full-verbatim 127/127 direct 1023 unlock.
        WideSoloStreak s_dir{};
        CHECK(s_dir.may_try_direct(1024, false, /*edit_transformed=*/false, /*reachable=*/15),
              "fresh untransformed streak with short ordinary copy may try direct deep entry");
        CHECK(!s_dir.may_try_direct(1024, false, /*edit_transformed=*/false, /*reachable=*/95) &&
                  !s_dir.may_try_direct(1024, false, /*edit_transformed=*/false, /*reachable=*/127),
              "staged-SWA long probe (reachable >= 95) vetoes unverified direct M=512 probe");
        CHECK(!s_dir.may_try_direct(1024, false, /*edit_transformed=*/true),
              "active transform vetoes unverified direct deep entry");
        CHECK(!s_dir.may_try_direct(1024, true), "pending prefill vetoes direct deep entry");
        CHECK(s_dir.effective_solo_cap(1024, 127, false, /*strong_unique_anchor=*/false) == 0,
              "no strong anchor stays on fast M<=192 probe");
        CHECK(s_dir.effective_solo_cap(1024, 127, false, /*strong_unique_anchor=*/true) == 511,
              "strong unique anchor enters directly at K=511 when caller enables direct probe");
        CHECK(s_dir.effective_solo_cap(1024, 127, /*any_prefill_pending=*/true, true) == 0,
              "pending prefill still yields even with strong anchor");
        s_dir.observe_wide_outcome(511, 60);
        CHECK(!s_dir.may_try_direct(1024, false), "early wide mismatch latches direct_denied");
        CHECK(s_dir.effective_solo_cap(1024, 127, false, true) == 0,
              "direct_denied forces ordinary probe even with strong anchor");
        // Partial ordinary confirmation (127 of 159) unlocks K=511 first, then >=511 wide pass promotes to 1023.
        s_dir.observe_ordinary_copy(159, 127, 159);
        CHECK(s_dir.effective_solo_cap(1024, 159, false, false) == 511,
              "partial ordinary confirmation unlocks K=511 and clears direct_denied");
        s_dir.observe_wide_outcome(511, 440);
        CHECK(s_dir.effective_solo_cap(1024, 159, false, false) == 1023,
              "confirmed >=511 wide pass promotes solo cap to 1023");
        CHECK(s_dir.effective_solo_cap(512, 159, false, false) == 511,
              "deep solo cap still respects wide_max_m - 1");
        // Full 100% untransformed 127/127 ordinary confirmation recovers from a prior wide miss and unlocks K=1023 directly.
        s_dir.observe_wide_outcome(511, 60);
        CHECK(s_dir.effective_solo_cap(1024, 127, false, false) == 0 && !s_dir.may_try_direct(1024, false),
              "prior wide miss resets solo cap before tail recovery");
        s_dir.observe_ordinary_copy(127, 127, 127, /*edit_transformed=*/false);
        CHECK(s_dir.effective_solo_cap(1024, 127, false, false) == 1023,
              "full 127/127 untransformed verbatim confirmation recovers from prior miss and unlocks K=1023 directly");

        // Early ordinary-copy mismatch at prop=40 (>=32), acc=25 (62.5% < 75%) clears cap and latches direct_denied.
        WideSoloStreak s_early{};
        s_early.observe_ordinary_copy(127, 127, 127, /*edit_transformed=*/false);
        CHECK(s_early.effective_solo_cap(1024, 127, false, false) == 1023,
              "127/127 untransformed full match unlocks K=1023 directly");
        s_early.observe_ordinary_copy(40, 25, 127, /*edit_transformed=*/false);
        CHECK(s_early.effective_solo_cap(1024, 127, false, true) == 0 &&
                  !s_early.may_try_direct(1024, false, false),
              "early ordinary mismatch (40, 25) resets cap and latches direct_denied");
    }

    // 2b. Calibrated survival trimming, EditCopy vs PLD EV ranking, and 4-case EC / EC+PLD replay.
    {
        std::vector<float> lit_p(1023, 0.98f);
        std::vector<int8_t> lit_w(1023, kWideWhyLiteralHigh);
        double ev_cal = 0.0;
        const int32_t k_uncal = trim_wide_proposal_by_survival(lit_p.data(), 1023);
        const int32_t k_cal = trim_wide_proposal_by_survival(lit_p.data(), lit_w.data(), 1023, true, 0.05f, &ev_cal);
        CHECK(k_uncal == 148, "uncalibrated 0.98^148 trims at 148 (got %d)", k_uncal);
        CHECK(k_cal == 1023 && ev_cal > 400.0,
              "calibrated confirmed verbatim copy preserves 1023 (got %d, ev=%.1f)", k_cal, ev_cal);
        CHECK(trim_wide_proposal_by_survival(lit_p.data(), lit_w.data(), 1023, false, 0.05f, nullptr) == 148,
              "unconfirmed copy uses full geometric decay");
        lit_p[20] = 0.01f;
        CHECK(trim_wide_proposal_by_survival(lit_p.data(), lit_w.data(), 1023, true, 0.05f, nullptr) == 20,
              "sharp cliff still trims immediately in calibrated mode");

        // Confirmed repeated word-rename tokens (kWideWhyWordHigh = kWord + 2 = 16, p = 0.97)
        // must use clustered block survival so whole-file identifier rewrites keep full 500..1023 spans.
        static_assert(kWideWhyWordHigh == static_cast<int8_t>(ds41::edit_copy::kWord + 2));
        std::vector<float> word_p(1023, 0.97f);
        std::vector<int8_t> word_w(1023, kWideWhyWordHigh);
        double ev_word = 0.0;
        const int32_t k_word_unconf = trim_wide_proposal_by_survival(
            word_p.data(), word_w.data(), 1023, /*confirmed_copy=*/false, 0.05f, nullptr);
        const int32_t k_word_conf = trim_wide_proposal_by_survival(
            word_p.data(), word_w.data(), 1023, /*confirmed_copy=*/true, 0.05f, &ev_word);
        CHECK(k_word_unconf == 98, "unconfirmed 0.97 word rename still trims at 98 (got %d)", k_word_unconf);
        CHECK(k_word_conf >= 990 && ev_word > 300.0,
              "confirmed kWideWhyWordHigh preserves ~1000-token span (got %d, ev=%.1f)", k_word_conf, ev_word);
        word_p[120] = 0.02f;
        CHECK(trim_wide_proposal_by_survival(word_p.data(), word_w.data(), 1023, true, 0.05f, nullptr) == 120,
              "sharp cliff inside confirmed word-rename span still trims immediately");

        const float weak_p[10] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int8_t weak_w[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        const auto c_pld = select_wide_proposal(weak_p, weak_w, 10, false, false, 200, 10);
        CHECK(c_pld.source == WideProposalSource::kPld && c_pld.prop_k == 200,
              "strong PLD beats weak short EditCopy");
        std::vector<float> xf_p(400, 0.98f);
        std::vector<int8_t> xf_w(400, kWideWhyLiteralHigh);
        const auto c_xf = select_wide_proposal(xf_p.data(), xf_w.data(), 400, true, /*transformed=*/true, 500, 8);
        CHECK(c_xf.source == WideProposalSource::kEditCopy && c_xf.prop_k == 400,
              "transformed EditCopy resists weaker-anchor raw PLD override");
        // Verify exact transformed PLD override boundary: pld_match_len >= 24 AND pld_ev > ec_ev * 1.25.
        std::vector<float> xf_short_p(80, 0.99f);
        std::vector<int8_t> xf_short_w(80, kWideWhyLiteralHigh);
        // At pld_match_len = 23 (< 24), even huge pld_k=500 must NOT override transformed EditCopy.
        const auto c_xf_23 = select_wide_proposal(
            xf_short_p.data(), xf_short_w.data(), 20, true, /*transformed=*/true, 500, 23);
        CHECK(c_xf_23.source == WideProposalSource::kEditCopy,
              "transformed EditCopy blocks raw PLD override at pld_match_len=23");
        // At pld_match_len = 24, pld_k=500 has discounted EV ~94.05; against ec_ev ~76.8 (ratio ~1.22 < 1.25)
        // EditCopy still wins, while against ec_ev ~58.2 (ratio ~1.62 > 1.25) deep PLD wins.
        const auto c_xf_24_close = select_wide_proposal(
            xf_short_p.data(), xf_short_w.data(), 80, true, /*transformed=*/true, 500, 24);
        CHECK(c_xf_24_close.source == WideProposalSource::kEditCopy,
              "transformed EditCopy wins at pld_match_len=24 when pld_ev <= 1.25 * ec_ev");
        const auto c_xf_24_far = select_wide_proposal(
            xf_short_p.data(), xf_short_w.data(), 60, true, /*transformed=*/true, 500, 24);
        CHECK(c_xf_24_far.source == WideProposalSource::kPld && c_xf_24_far.prop_k > 0,
              "transformed EditCopy yields to pld_match_len=24 when pld_ev > 1.25 * ec_ev");
        // When EditCopy is transforming and intentionally stops at a cliff (ec_k == 0),
        // raw literal PLD with <16-token anchor must NOT hijack the step into Wide-Verify.
        const auto c_xf_stop_short = select_wide_proposal(nullptr, nullptr, 0, false, /*transformed=*/true, 320, 12);
        CHECK(c_xf_stop_short.source == WideProposalSource::kNone && c_xf_stop_short.prop_k == 0,
              "transformed EditCopy stop blocks 12-token raw PLD takeover");
        const auto c_xf_stop_deep = select_wide_proposal(nullptr, nullptr, 0, false, /*transformed=*/true, 320, 24);
        CHECK(c_xf_stop_deep.source == WideProposalSource::kPld && c_xf_stop_deep.prop_k > 0 &&
                  c_xf_stop_deep.prop_k < 320,
              "transformed EditCopy stop admits deep 24-token PLD only with discounted survival trim");
        // Rate-aware multi-slot admission under graphed Active-128 (ordinary_graph_max_m=512):
        //   - Staggered C=64 tool_edit (40 copy @ exp=10 + 24 non-copy) stays on unified graphed M<=512
        //     instead of paying split Wide + Ordinary passes.
        //   - All-64 low-K JSON copy (64 @ raw_k=10, exp=9) stays on graphed M=512 when ordinary_copy_cap=15,
        //     but enters Wide-Verify when ordinary_copy_cap=0 (default DS41_EDIT_COPY_CHATS=0) or when
        //     ordinary_graph_max_m <= 192 (DS41_ACTIVE128_GRAPH=0 or W!=4).
        //   - Ineligible slots (eligible=0, room_k=0) are still priced with neural drafts in both
        //     unified and split baselines, blocking unprofitable 55-ineligible + 2-copy splits while
        //     admitting profitable 15-copy + 1-ineligible splits.
        //   - High-yield C=16 (raw_k=63/200), C=64 (raw_k=15/60), and C=128 (raw_k=7/15) enter M=1024.
        {
            WideAdmissionInput in_tool64_split{
                1024, 128, 512,
                std::vector<uint8_t>(64, 1u),
                std::vector<int32_t>(64, 0),
                std::vector<int32_t>(64, 500),
                std::vector<double>(64, 0.0),
                512, 15
            };
            for (size_t i = 0; i < 40; ++i) {
                in_tool64_split.raw_k[i] = 15;
                in_tool64_split.expected_k[i] = 10.0;
            }
            CHECK(!plan_selective_wide_admission(in_tool64_split).use_wide,
                  "staggered C=64 tool_edit (40 copy + 24 non-copy) avoids unprofitable split wide");

            WideAdmissionInput in_tool64_lowk{
                1024, 128, 512,
                std::vector<uint8_t>(64, 1u),
                std::vector<int32_t>(64, 10),
                std::vector<int32_t>(64, 500),
                std::vector<double>(64, 9.0),
                512, 15
            };
            CHECK(!plan_selective_wide_admission(in_tool64_lowk).use_wide,
                  "C=64 low-K JSON copy (exp=9) stays on graphed Active-128 M=512 with ordinary copies");

            // Bypass when Active-128 graphs are off (ordinary_graph_max_m=192) or ordinary_row_cap=192.
            WideAdmissionInput in_tool64_nograph = in_tool64_lowk;
            in_tool64_nograph.ordinary_graph_max_m = 192;
            CHECK(plan_selective_wide_admission(in_tool64_nograph).use_wide,
                  "C=64 low-K admits when Active-128 graphs are off (ordinary_graph_max_m=192)");
            WideAdmissionInput in_tool64_cap192 = in_tool64_lowk;
            in_tool64_cap192.ordinary_row_cap = 192;
            CHECK(plan_selective_wide_admission(in_tool64_cap192).use_wide,
                  "C=64 low-K admits when ordinary_row_cap=192");

            // When multi-chat ordinary EditCopy is off (ordinary_copy_cap=0), neural-only baseline admits C=64 exp=9 and C=16 exp=20.
            WideAdmissionInput in_tool64_nocopy = in_tool64_lowk;
            in_tool64_nocopy.ordinary_copy_cap = 0;
            CHECK(plan_selective_wide_admission(in_tool64_nocopy).use_wide,
                  "C=64 exp=9 admits against neural-only baseline when ordinary_copy_cap=0");
            WideAdmissionInput in_c16_nocopy{
                1024, 128, 512,
                std::vector<uint8_t>(16, 1u),
                std::vector<int32_t>(16, 20),
                std::vector<int32_t>(16, 500),
                std::vector<double>(16, 20.0),
                512, 0
            };
            CHECK(plan_selective_wide_admission(in_c16_nocopy).use_wide,
                  "C=16 exp=20 admits against neural-only baseline when ordinary_copy_cap=0");

            // Ineligible slots (room_k=0) still receive neural drafts: B=57 (2 copy @ 119 + 55 ineligible)
            // has split rate ~0.86x vs unified ordinary and MUST be rejected, while 15 copy @ 63 + 1 ineligible
            // has split rate ~1.75x and MUST be admitted.
            WideAdmissionInput in_55_inelig{
                1024, 128, 512,
                std::vector<uint8_t>(57, 0u),
                std::vector<int32_t>(57, 0),
                std::vector<int32_t>(57, 0),
                std::vector<double>(57, 0.0),
                512, 15
            };
            for (size_t i = 0; i < 2; ++i) {
                in_55_inelig.eligible[i]   = 1u;
                in_55_inelig.raw_k[i]      = 119;
                in_55_inelig.room_k[i]     = 500;
                in_55_inelig.expected_k[i] = 119.0;
            }
            CHECK(!plan_selective_wide_admission(in_55_inelig).use_wide,
                  "B=57 (2 copy + 55 ineligible with room_k=0) rejects unprofitable split");
            WideAdmissionInput in_15_1_inelig{
                1024, 128, 512,
                std::vector<uint8_t>(16, 1u),
                std::vector<int32_t>(16, 63),
                std::vector<int32_t>(16, 500),
                std::vector<double>(16, 63.0),
                512, 15
            };
            in_15_1_inelig.eligible[15]   = 0u;
            in_15_1_inelig.raw_k[15]      = 0;
            in_15_1_inelig.room_k[15]     = 0;
            in_15_1_inelig.expected_k[15] = 0.0;
            const auto p_15_1 = plan_selective_wide_admission(in_15_1_inelig);
            CHECK(p_15_1.use_wide && p_15_1.wide_indices.size() == 15u && p_15_1.ordinary_indices.size() == 1u,
                  "15 copy @ 63 + 1 ineligible (room_k=0) admits profitable split");

            // Marginal split test (~1.01x total split rate, >1.35x wide-only rate if remainder time omitted):
            // kills both missing-split-remainder-cost and loosened-0.90-margin mutations.
            WideAdmissionInput in_marginal_split{
                1024, 128, 512,
                std::vector<uint8_t>(64, 1u),
                std::vector<int32_t>(64, 0),
                std::vector<int32_t>(64, 500),
                std::vector<double>(64, 0.0),
                512, 15
            };
            for (size_t i = 0; i < 16; ++i) {
                in_marginal_split.raw_k[i]      = 31;
                in_marginal_split.expected_k[i] = 31.0;
            }
            CHECK(!plan_selective_wide_admission(in_marginal_split).use_wide,
                  "marginal split (~1.01x) stays below 1.08 split margin and charges remainder subwave time");

            // NaN / +inf expected_k degrades conservatively to 0 (rejects wide).
            WideAdmissionInput in_nan = in_15_1_inelig;
            in_nan.expected_k.assign(16, std::numeric_limits<double>::quiet_NaN());
            CHECK(!plan_selective_wide_admission(in_nan).use_wide,
                  "NaN expected_k fails closed in rate gate");

            WideAdmissionInput in_single16{
                1024, 128, 512,
                std::vector<uint8_t>(16, 1u),
                std::vector<int32_t>(16, 63),
                std::vector<int32_t>(16, 500),
                std::vector<double>(16, 58.0),
                512, 15
            };
            const auto p_s16 = plan_selective_wide_admission(in_single16);
            CHECK(p_s16.use_wide && p_s16.wide_indices.size() == 16u && p_s16.planned_rows == 1024,
                  "C=16 high-yield single_edit (raw_k=63, exp=58) enters 1-pass Wide-Verify M=1024");

            WideAdmissionInput in_rw64{
                1024, 128, 512,
                std::vector<uint8_t>(64, 1u),
                std::vector<int32_t>(64, 15),
                std::vector<int32_t>(64, 500),
                std::vector<double>(64, 15.0),
                512, 15
            };
            const auto p_rw64 = plan_selective_wide_admission(in_rw64);
            CHECK(p_rw64.use_wide && p_rw64.wide_indices.size() == 64u && p_rw64.planned_rows == 1024,
                  "C=64 verbatim copy (raw_k=15, exp=15) enters 1-pass Wide-Verify M=1024");

            WideAdmissionInput in_rw64_word = in_rw64;
            in_rw64_word.expected_k.assign(64, 14.0);
            const auto p_rw64_w = plan_selective_wide_admission(in_rw64_word);
            CHECK(p_rw64_w.use_wide && p_rw64_w.wide_indices.size() == 64u && p_rw64_w.planned_rows == 1024,
                  "C=64 confirmed word-rename rewrite (raw_k=15, exp=14) admits Wide-Verify M=1024");

            WideAdmissionInput in_tool128{
                1024, 128, 512,
                std::vector<uint8_t>(128, 1u),
                std::vector<int32_t>(128, 7),
                std::vector<int32_t>(128, 500),
                std::vector<double>(128, 7.0),
                512, 15
            };
            const auto p_t128 = plan_selective_wide_admission(in_tool128);
            CHECK(p_t128.use_wide && p_t128.wide_indices.size() == 128u && p_t128.planned_rows == 1024,
                  "C=128 high-yield copy (raw_k=7, exp=7) enters 1-pass Wide-Verify M=1024");
        }

        auto json_esc = [](const std::string& s) {
            std::string o = "{\"new_string\":\"";
            for (char c : s) {
                if (c == '"') o += "\\\"";
                else if (c == '\\') o += "\\\\";
                else if (c == '\n') o += "\\n";
                else o += c;
            }
            o += "\"}";
            return o;
        };
        std::string raw_p, raw_a, gut_p, sp_a;
        for (int i = 100; i <= 199; ++i) {
            const std::string line = "const item" + std::to_string(i) + " = read(\"file" + std::to_string(i) + "\");\n";
            const std::string aline = (i == 150)
                ? ("const item" + std::to_string(i) + " = save(\"file" + std::to_string(i) + "\");\n") : line;
            raw_p += line; raw_a += aline; gut_p += std::to_string(i) + "\t" + line; sp_a += " " + aline;
        }
        struct ReplayStats { int rounds; int max_trim; int discarded; };
        auto run_replay = [](const std::string& prompt_s, const std::string& ans_s, bool with_pld) {
            Toy toy;
            const auto ptoks = toy.encode(prompt_s);
            const auto atoks = toy.encode(ans_s);
            ds41::edit_copy::Params par{}; par.gutter = true; par.json_escape = true;
            ds41::edit_copy::EditCopy ec(tokenizer(toy), par);
            ds41::pld::PromptLookup pld;
            for (int32_t t : ptoks) { ec.store(t); pld.append(t); }
            ec.begin_answer();
            std::vector<int32_t> toks(1023), pbuf(1023);
            std::vector<float> probs(1023);
            std::vector<int8_t> whys(1023);
            size_t pos = 0;
            ReplayStats st{0, 0, 0};
            while (pos < atoks.size()) {
                ++st.rounds;
                const int raw_k = ec.propose_wide(toks.data(), probs.data(), 1023, whys.data());
                int pk = 0, pmlen = 0;
                if (with_pld) pk = pld.propose_long(pbuf.data(), 1023, pmlen);
                const auto ch = select_wide_proposal(
                    probs.data(), whys.data(), raw_k,
                    ec.has_confirmed_wide_copy(), ec.has_active_transform(), pk, pmlen);
                if (ch.source == WideProposalSource::kEditCopy && ch.prop_k > st.max_trim) st.max_trim = ch.prop_k;
                const int32_t* ptr = (ch.source == WideProposalSource::kPld) ? pbuf.data() : toks.data();
                int matched = 0;
                while (matched < ch.prop_k && pos + static_cast<size_t>(matched) < atoks.size() &&
                       ptr[matched] == atoks[pos + static_cast<size_t>(matched)]) {
                    ++matched;
                }
                st.discarded += (ch.prop_k - matched);
                const int emit = std::min<int>(matched + 1, static_cast<int>(atoks.size() - pos));
                for (int i = 0; i < emit; ++i) {
                    ec.append(atoks[pos + static_cast<size_t>(i)]);
                    pld.append(atoks[pos + static_cast<size_t>(i)]);
                }
                pos += static_cast<size_t>(emit);
            }
            return st;
        };
        const auto raw_ec  = run_replay(raw_p, raw_a, false);
        const auto raw_pld = run_replay(raw_p, raw_a, true);
        const auto js_ec   = run_replay(raw_p, json_esc(raw_a), false);
        const auto gj_ec   = run_replay(gut_p, json_esc(raw_a), false);
        const auto sp_ec   = run_replay(raw_p, sp_a, false);
        const auto sp_pld  = run_replay(raw_p, sp_a, true);
        // Word-rename rewrite replay (systematic identifier rename `item_id` -> `task_id` across 100 lines).
        std::string rw_p, rw_a;
        for (int i = 100; i <= 199; ++i) {
            const std::string line = "def handle_" + std::to_string(i) + "(item_id): return cache[item_id]\n";
            const std::string rline = "def handle_" + std::to_string(i) + "(task_id): return cache[task_id]\n";
            rw_p += line; rw_a += rline;
        }
        const auto rw_ec = run_replay(rw_p, rw_a, false);
        // Shortening prefix rename (`foobar` -> `foo`) after an unexplained difference must NOT
        // double-count or resurrect stale `c.kept` agreement when `put_all` never opens the cursor.
        std::string sh_p, sh_a;
        for (int i = 100; i <= 139; ++i) {
            const std::string line = "def fn_" + std::to_string(i) + "(foobar): return table[foobar]\n";
            const std::string rline = (i == 105)
                ? ("def fn_" + std::to_string(i) + "(foo): return other_map[foo]\n")
                : ("def fn_" + std::to_string(i) + "(foo): return table[foo]\n");
            sh_p += line; sh_a += rline;
        }
        const auto sh_ec = run_replay(sh_p, sh_a, false);
        CHECK(raw_ec.rounds <= 12 && raw_ec.max_trim >= 500,
              "Raw EC replay: rounds=%d max_trim=%d", raw_ec.rounds, raw_ec.max_trim);
        CHECK(raw_pld.rounds <= 10, "Raw EC+PLD replay: rounds=%d", raw_pld.rounds);
        CHECK(js_ec.rounds <= 20 && js_ec.max_trim >= 800,
              "JSON EC replay: rounds=%d max_trim=%d", js_ec.rounds, js_ec.max_trim);
        CHECK(gj_ec.rounds <= 20 && gj_ec.max_trim >= 800,
              "Gutter->JSON EC replay: rounds=%d max_trim=%d", gj_ec.rounds, gj_ec.max_trim);
        CHECK(sp_ec.rounds <= 15 && sp_pld.rounds <= 15 && sp_pld.discarded < 1600,
              "LeadingSpace replay: ec=%d pld=%d disc=%d", sp_ec.rounds, sp_pld.rounds, sp_pld.discarded);
        CHECK(rw_ec.rounds <= 22 && rw_ec.max_trim >= 900,
              "Word-rename rewrite EC replay: rounds=%d max_trim=%d", rw_ec.rounds, rw_ec.max_trim);
        CHECK(sh_ec.rounds <= 24 && sh_ec.max_trim >= 300,
              "Shortening prefix rename EC replay: rounds=%d max_trim=%d", sh_ec.rounds, sh_ec.max_trim);
    }

    // 3. Source-contract pins for Issues #1, #2, #3.
    {
        auto read_src = [](const char* path) {
            std::ifstream ifs(path);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        };
        const std::string step = read_src("src/engine/12_step_tp4.cuh");
        const std::string wrk  = read_src("src/engine/11_worker_step.cuh");
        const std::string dec  = read_src("src/runtime/29_decode_forward.cuh");
        CHECK(step.find("align_wide_req_ids_to_plan(raw_wide_ids, raw_wide_slots, wplan, wide_ids)") != std::string::npos,
              "12_step_tp4.cuh aligns wide_ids to slot-major wplan.runs");
        CHECK(step.find("select_wide_proposal") != std::string::npos,
              "12_step_tp4.cuh ranks wide copy proposals via select_wide_proposal");
        CHECK(step.find("wide_solo_streak.effective_solo_cap") != std::string::npos,
              "12_step_tp4.cuh uses WideSoloStreak adaptive solo cap");
        const size_t direct_cu  = step.find("ds41::edit_copy::catch_up_bounded(");
        const size_t direct_xf  = step.find("const bool ec_xform_pre = ds41::edit_copy::has_active_transform(r.edit_copy);");
        CHECK(direct_cu != std::string::npos && direct_xf != std::string::npos && direct_cu < direct_xf,
              "12_step_tp4.cuh catches up EditCopy before probing active transforms in direct_probe");
        CHECK(step.find("if (wide_max_m >= ds41::wide_verify::kWideMinProdRows && !any_prefill_pending)") != std::string::npos,
              "12_step_tp4.cuh defers eager Wide-Verify while any prefill is pending across all B");
        CHECK(step.find("wide_c1_copy_sampler_ok") != std::string::npos &&
                  step.find("ds41::c1::is_pld_sampler_eligible(") != std::string::npos,
              "12_step_tp4.cuh includes copy sampler eligibility in wide_c1_long_copy_eligible");
        CHECK(step.find("wadmit.ordinary_graph_max_m = engine->active_graph_max_m;") != std::string::npos &&
                  step.find("engine->edit_copy_cfg.ordinary_preview_eligible(static_cast<int>(B))") != std::string::npos &&
                  step.find("wadmit.ordinary_copy_cap    =") != std::string::npos &&
                  step.find("wadmit.expected_k.assign(B, 0.0);") != std::string::npos &&
                  step.find("wadmit.expected_k[i] = choice.expected_useful;") != std::string::npos,
              "12_step_tp4.cuh passes graph cap, ordinary copy cap (incl. ordinary_preview_eligible), and calibrated expected_useful into admission");
        CHECK(step.find("may_try_direct(\n                                       wide_max_m, any_prefill_pending, ec_xform_pre, reachable_ordinary_k)") != std::string::npos &&
                  step.find("kDirectMinExpectedUseful") != std::string::npos,
              "12_step_tp4.cuh gates direct solo probe on reachable_ordinary_k + confirmed untransformed copy + expected_useful");
        CHECK(step.find("r.wide_solo_streak.observe_ordinary_copy(\n                            sds.k_slot, accepted_drafts, ord_reach_k,\n                            ds41::edit_copy::has_active_transform(r.edit_copy));") != std::string::npos,
              "12_step_tp4.cuh propagates edit_transformed into observe_ordinary_copy");
        CHECK(step.find("start_wide_engram_prefetch_locked(engine, wplan);") != std::string::npos,
              "12_step_tp4.cuh starts wide engram prefetch before wide forward");
        CHECK(wrk.find("start_wide_engram_prefetch_locked(engine, plan);") != std::string::npos,
              "11_worker_step.cuh starts wide engram prefetch before wide forward");
        CHECK(dec.find("if (use_wide_g16)") != std::string::npos &&
                  dec.find("run_lmhead_g16(M_head, /*exchange=*/false, err_out)") != std::string::npos,
              "29_decode_forward.cuh enables certified tiled G16 LM-head for wide verify");
        // M=2048 BINV parity & single-edit re-entry source-contract pins.
        const std::string att = read_src("src/runtime/25_attention.cuh");
        const std::string moe = read_src("src/runtime/26_moe.cuh");
        const std::string lyr = read_src("src/runtime/27_layer_forward.cuh");
        const std::string ini = read_src("src/runtime/22_init_lifecycle.cuh");
        const std::string api = read_src("src/engine/14_c_api.cuh");
        CHECK(att.find("wide_forward_in_progress_ && M >= 1 && M <= wide_row_cap_") != std::string::npos,
              "25_attention.cuh keeps lctx_flash_binv exact through wide_row_cap_ (M<=2048)");
        CHECK(moe.find("(M > 1024 && !wide_forward_in_progress_)") != std::string::npos,
              "26_moe.cuh keeps BINV=1 decode-exact MoE kernels through wide_row_cap_");
        CHECK(lyr.find("(M <= 1024 || wide_forward_in_progress_)") != std::string::npos,
              "27_layer_forward.cuh keeps BINV=1 split40 mHC through wide_row_cap_");
        CHECK(dec.find("(cur_M_q <= 1024 || wide_forward_in_progress_)") != std::string::npos,
              "29_decode_forward.cuh keeps small-M mHC regime through wide_row_cap_");
        CHECK(step.find("may_reenter_after_edit(") != std::string::npos &&
                  step.find("has_prior_confirmed_copy(r.edit_copy)") != std::string::npos,
              "12_step_tp4.cuh wires edit-resilient solo re-entry and PLD false-anchor guard");
        CHECK(ini.find("runtime_burst_batch_cap(") != std::string::npos &&
                  api.find("agree_prefill_batch_cap") != std::string::npos,
              "22_init_lifecycle.cuh and 14_c_api.cuh agree on TP4 8,192 cold burst batch cap");
    }

    // 4. M=2048 wire/plan round-trip, PLD false-anchor guard, post-single-edit fast recovery,
    //    and WideSoloStreak edit-resilient re-entry.
    {
        // 4a. M=2048 plan + CMD_WIDE_FORWARD wire round-trip (C=16x127, C=64x31, C=128x15).
        WidePlanLimits lim2048{};
        lim2048.wide_cap         = 2048;
        lim2048.max_batch_tokens = 2048;
        lim2048.max_runs         = 128;
        lim2048.max_slots        = 128;
        lim2048.vocab_size       = ds41::kVocabSize;
        lim2048.model_len        = 8192;
        lim2048.min_rows         = kWideMinProdRows;
        std::vector<int32_t> p2048(2047);
        for (int i = 0; i < 2047; ++i) p2048[static_cast<size_t>(i)] = 100 + i;
        for (int32_t B : {1, 16, 64, 128}) {
            const int32_t k_each = (2048 / B) - 1;
            std::vector<WidePlanCandidate> cands(static_cast<size_t>(B));
            for (int32_t i = 0; i < B; ++i) {
                cands[static_cast<size_t>(i)].slot       = i;
                cands[static_cast<size_t>(i)].base       = 1200 + i;
                cands[static_cast<size_t>(i)].last_token = 42;
                cands[static_cast<size_t>(i)].model_len  = 8192;
                cands[static_cast<size_t>(i)].max_tokens = 4096;
                cands[static_cast<size_t>(i)].generated  = 1;
                cands[static_cast<size_t>(i)].proposals  = p2048.data();
                cands[static_cast<size_t>(i)].proposed_k = k_each;
            }
            WidePlan plan{};
            std::string err;
            CHECK(build_wide_plan(cands, lim2048, plan, &err) && plan.total_rows == 2048,
                  "M=2048 B=%d build_wide_plan ok (rows=%d, err=%s)", B, plan.total_rows, err.c_str());
            std::vector<uint8_t> wire;
            CHECK(encode_wide_forward(plan, 777ULL, kWideFwdFlagHasSampleParams, wire) &&
                      wire.size() == wide_forward_wire_bytes(2048u),
                  "M=2048 B=%d encode_wide_forward 73,756 B", B);
            WideForwardHeader hdr{};
            WidePlan dec_plan{};
            CHECK(decode_wide_forward(wire.data(), wire.size(), lim2048, hdr, dec_plan, 777ULL, true, false, &err) &&
                      dec_plan.total_rows == 2048 && dec_plan.runs.size() == static_cast<size_t>(B),
                  "M=2048 B=%d decode_wide_forward round-trip exact", B);
        }

        // 4b. PLD false-anchor guard when EditCopy previously confirmed a copy and just diverged.
        const auto pld_blocked = select_wide_proposal(
            nullptr, nullptr, /*raw_edit_k=*/0, /*edit_confirmed=*/false, /*edit_transformed=*/false,
            /*pld_k=*/511, /*pld_match_len=*/9, 0.05f, /*edit_had_confirmed_copy=*/true);
        CHECK(pld_blocked.source == WideProposalSource::kNone && pld_blocked.prop_k == 0,
              "short PLD match (len=9) blocked after EditCopy divergence (prevents instruction false anchor)");
        const auto pld_deep_ok = select_wide_proposal(
            nullptr, nullptr, /*raw_edit_k=*/0, /*edit_confirmed=*/false, /*edit_transformed=*/false,
            /*pld_k=*/511, /*pld_match_len=*/16, 0.05f, /*edit_had_confirmed_copy=*/true);
        CHECK(pld_deep_ok.source == WideProposalSource::kPld && pld_deep_ok.prop_k == 511,
              "deep PLD match (len>=16) still permitted after EditCopy divergence");
        const auto pld_no_prior = select_wide_proposal(
            nullptr, nullptr, /*raw_edit_k=*/0, /*edit_confirmed=*/false, /*edit_transformed=*/false,
            /*pld_k=*/511, /*pld_match_len=*/9, 0.05f, /*edit_had_confirmed_copy=*/false);
        CHECK(pld_no_prior.source == WideProposalSource::kPld && pld_no_prior.prop_k == 511,
              "without prior EditCopy confirmation, PLD len=9 remains eligible");
        // When EditCopy previously confirmed a copy and intentionally stops short (e.g. ec_k=8
        // right before a second edit), a short PLD match (len < 16) must NOT hijack ec_k > 0!
        std::vector<float> short_ec_p(8, 0.99f);
        std::vector<int8_t> short_ec_w(8, kWideWhyLiteralHigh);
        const auto pld_short_hijack = select_wide_proposal(
            short_ec_p.data(), short_ec_w.data(), /*raw_edit_k=*/8, /*edit_confirmed=*/true,
            /*edit_transformed=*/false, /*pld_k=*/255, /*pld_match_len=*/9, 0.05f,
            /*edit_had_confirmed_copy=*/true);
        CHECK(pld_short_hijack.source == WideProposalSource::kEditCopy && pld_short_hijack.prop_k == 8,
              "short PLD (len=9) blocked from hijacking short confirmed EditCopy stop before edit");
        const auto pld_deep_override = select_wide_proposal(
            short_ec_p.data(), short_ec_w.data(), /*raw_edit_k=*/8, /*edit_confirmed=*/true,
            /*edit_transformed=*/false, /*pld_k=*/255, /*pld_match_len=*/16, 0.05f,
            /*edit_had_confirmed_copy=*/true);
        CHECK(pld_deep_override.source == WideProposalSource::kPld && pld_deep_override.prop_k == 255,
              "deep PLD (len>=16) still allowed to override short non-transformed EditCopy");

        // 4c. WideSoloStreak edit-resilient re-entry:
        //     - Early partial ordinary probes (< thresh, e.g. 52/127 hitting edit #1 on a rewrite)
        //       MUST NOT arm had_confirmed_run or blind K=2047 re-entry.
        //     - Once a full >=127 span confirms, an isolated edit miss arms direct deep re-entry
        //       (2047) on clean re-anchor, capped at consecutive_wide_misses <= 1 so sparse mid-file
        //       edits re-enter cleanly without looping while consecutive misses fall back cleanly.
        WideSoloStreak sr{};
        CHECK(!sr.may_reenter_after_edit(2048, false, false), "fresh streak cannot re-enter");
        sr.observe_ordinary_copy(127, 52, 127, false);
        CHECK(!sr.had_confirmed_run && !sr.may_reenter_after_edit(2048, false, false) && sr.cap == 0,
              "early partial probe 52/127 must NOT arm blind K=2047 re-entry");
        sr.observe_ordinary_copy(108, 37, 127, false);
        CHECK(!sr.had_confirmed_run && !sr.may_reenter_after_edit(2048, false, false),
              "early partial probe 37/108 must NOT arm blind re-entry");
        // Now confirm a genuine 127/127 span, then hit an isolated ordinary-probe edit miss.
        sr.observe_ordinary_copy(127, 127, 127, false);
        CHECK(sr.had_confirmed_run && sr.cap == 1023, "full 127/127 confirms run and sets cap=1023");
        sr.observe_ordinary_copy(127, 60, 127, false);
        CHECK(sr.cap == 0 && sr.had_confirmed_run && sr.consecutive_wide_misses == 0u &&
                  sr.may_reenter_after_edit(2048, false, false),
              "isolated ordinary edit miss after confirmed 127/127 arms edit-resilient re-entry");
        CHECK(sr.effective_solo_cap(2048, 127, false, false, true) == 2047,
              "edit-resilient re-entry unlocks full K=2047");
        CHECK(!sr.may_reenter_after_edit(2048, true, false), "pending prefill vetoes re-entry");
        CHECK(!sr.may_reenter_after_edit(2048, false, true), "active transform vetoes re-entry");
        // First wide miss after a confirmed run still allows one re-entry (avoids sparse-edit
        // 127->miss loops); second consecutive wide miss disables re-entry to prevent thrashing.
        sr.observe_wide_outcome(511, 40);
        CHECK(sr.consecutive_wide_misses == 1u && sr.cap == 0 &&
                  sr.may_reenter_after_edit(2048, false, false) &&
                  sr.effective_solo_cap(2048, 127, false, false, true) == 2047,
              "1st wide miss after confirmed run still allows one edit-resilient re-entry");
        sr.observe_wide_outcome(511, 10);
        CHECK(sr.consecutive_wide_misses == 2u && !sr.may_reenter_after_edit(2048, false, false) &&
                  sr.effective_solo_cap(2048, 127, false, false, true) == 0,
              "2nd consecutive wide miss disables re-entry to prevent multi-edit thrashing");

        // 4d. Single-edit prompt-instruction false-anchor end-to-end replay: verifies EditCopy
        //     fast 4-byte post-edit recovery + PLD guard produce ZERO 0-hit wide misfires!
        {
            Toy toy;
            std::string file;
            file += "class WorkItem:\n    item_id: str\n    priority: int\n    retries: int = 0\n    max_retries: int = 3\n\n";
            for (int i = 0; i < 90; ++i) {
                file += "def worker_fn_" + std::to_string(i) + "(self, key: str) -> int:\n    return self._store.get(key, " + std::to_string(i) + ")\n";
            }
            const std::string prompt_s =
                "Output ONLY the updated file: change default `max_retries: int = 3` to `max_retries: int = 5` and keep every other line identical.\n\n" + file;
            std::string target_s = file;
            const size_t ep = target_s.find("max_retries: int = 3");
            CHECK(ep != std::string::npos, "found edit target");
            target_s.replace(ep, 20u, "max_retries: int = 5");
            const auto ptoks = toy.encode(prompt_s);
            const auto atoks = toy.encode(target_s);
            ds41::edit_copy::Params par{}; par.gutter = true; par.json_escape = true;
            ds41::edit_copy::EditCopy ec(tokenizer(toy), par);
            ds41::pld::PromptLookup pld;
            for (int32_t t : ptoks) { ec.store(t); pld.append(t); }
            ec.begin_answer();
            std::vector<int32_t> wt(2047), pt(2047);
            std::vector<float> wp(2047);
            std::vector<int8_t> ww(2047);
            size_t pos = 0;
            int zero_hit_wide = 0;
            int rounds = 0;
            while (pos < atoks.size() && rounds < 120) {
                ++rounds;
                const int raw_k = ec.propose_wide(wt.data(), wp.data(), 2047, ww.data());
                int pk = 0, pmlen = 0;
                pk = pld.propose_long(pt.data(), 2047, pmlen);
                const auto ch = select_wide_proposal(
                    wp.data(), ww.data(), raw_k,
                    ec.has_confirmed_wide_copy(), ec.has_active_transform(),
                    pk, pmlen, 0.05f, ec.has_prior_confirmed_copy());
                const int32_t* ptr = (ch.source == WideProposalSource::kPld) ? pt.data() : wt.data();
                int matched = 0;
                while (matched < ch.prop_k && pos + static_cast<size_t>(matched) < atoks.size() &&
                       ptr[matched] == atoks[pos + static_cast<size_t>(matched)]) {
                    ++matched;
                }
                if (ch.prop_k >= 64 && matched == 0) ++zero_hit_wide;
                const int emit = std::min<int>(matched + 1, static_cast<int>(atoks.size() - pos));
                for (int i = 0; i < emit; ++i) {
                    ec.append(atoks[pos + static_cast<size_t>(i)]);
                    pld.append(atoks[pos + static_cast<size_t>(i)]);
                }
                pos += static_cast<size_t>(emit);
            }
            CHECK(pos == atoks.size() && zero_hit_wide == 0 && rounds <= 16,
                  "single-edit instruction replay: pos=%zu/%zu zero_hit_wide=%d rounds=%d",
                  pos, atoks.size(), zero_hit_wide, rounds);
        }
    }
}

// ============================================================================
// 9. GREEN #5: Deep Copy K > 127..2047 (C=1 ramp, C=16x127=2048, KV & W<4 guards)
// ============================================================================

static void test_green5_deep_copy_2048() {
    // 9a. Full geometric solo ramp ladder (ordinary 63/127 -> wide 255 -> 511 -> 1023 -> 2047),
    //     zero lockout for LONG=64..94 and C=32x63->solo, full step-down across proposed_k>=255
    //     (including 255..510), confirmed edit_transformed deep ramp, and W<4 safe cap.
    {
        CHECK(WideSoloStreak::next_ramp_cap(0) == 255 &&
                  WideSoloStreak::next_ramp_cap(63) == 255 &&
                  WideSoloStreak::next_ramp_cap(127) == 255 &&
                  WideSoloStreak::next_ramp_cap(255) == 511 &&
                  WideSoloStreak::next_ramp_cap(511) == 1023 &&
                  WideSoloStreak::next_ramp_cap(1023) == 2047 &&
                  WideSoloStreak::next_ramp_cap(2047) == 2047,
              "next_ramp_cap exact 255->511->1023->2047 ladder (always >= kWideMinProdRows - 1)");

        // Engine-level sequence test: confirmed 63/63 (e.g. LONG=64 or 80) MUST unlock cap=255
        // (>= 192), never trapping solo Wide-Verify below kWideMinProdRows (193).
        for (int32_t long_k : {63, 64, 80, 94}) {
            WideSoloStreak s_long{};
            const int32_t reach = ds41::staged_swa::snap_long_copy_k(long_k, long_k);
            s_long.observe_ordinary_copy(reach, reach, reach, false);
            const int32_t cap1 = s_long.effective_solo_cap(2048, reach, false);
            CHECK(cap1 >= kWideMinProdRows - 1 && cap1 == 255,
                  "LONG=%d (reach=%d) full ordinary hit unlocks cap=255 (got %d)", long_k, reach, cap1);
            // Verify solo admission at this cap actually enters Wide-Verify (M=256 >= 193).
            WideAdmissionInput in_s{2048, 128, 192, {1u}, {cap1}, {cap1}, {230.0}, 512, 0};
            const auto adm_s = plan_selective_wide_admission(in_s);
            CHECK(adm_s.use_wide && adm_s.planned_rows == 256,
                  "LONG=%d enters solo Wide-Verify M=256 cleanly", long_k);
            s_long.observe_wide_outcome(255, 220);
            CHECK(s_long.effective_solo_cap(2048, reach, false) == 511, "LONG=%d ramps 255->511", long_k);
            s_long.observe_wide_outcome(511, 450);
            CHECK(s_long.effective_solo_cap(2048, reach, false) == 1023, "LONG=%d ramps 511->1023", long_k);
            s_long.observe_wide_outcome(1023, 900);
            CHECK(s_long.effective_solo_cap(2048, reach, false) == 2047, "LONG=%d ramps 1023->2047", long_k);
        }

        // Multi-slot C=32 x K=63 wide outcome followed by solo step must unlock 255 (never lock at 127).
        {
            WideSoloStreak s_ms{};
            s_ms.observe_wide_outcome(63, 63);
            CHECK(s_ms.cap == 255 && s_ms.effective_solo_cap(2048, 127, false) == 255,
                  "C=32 x K=63 wide hit unlocks solo cap=255 without lockout");
        }

        // Partial ordinary hit (e.g. 110/127) WITHOUT a prior confirmed span stays on fast
        // graphed ordinary decode (cap=0, no blind re-entry). Once a prior >=127 span has
        // confirmed, an isolated 110/127 or 60/127 edit hit keeps cap=0 and arms K=2047 re-entry.
        {
            WideSoloStreak s_pe{};
            s_pe.observe_ordinary_copy(127, 110, 127, false);
            CHECK(s_pe.cap == 0 && !s_pe.had_confirmed_run &&
                      !s_pe.may_reenter_after_edit(2048, false, false),
                  "unconfirmed partial ordinary hit 110/127 does not arm blind re-entry");
            s_pe.observe_ordinary_copy(127, 127, 127, false);
            s_pe.observe_ordinary_copy(127, 60, 127, false);
            CHECK(s_pe.cap == 0 && s_pe.had_confirmed_run &&
                      s_pe.may_reenter_after_edit(2048, false, false) &&
                      s_pe.effective_solo_cap(2048, 127, false, false, true) == 2047,
                  "post-confirmed isolated ordinary edit miss keeps cap=0 and arms K=2047 re-entry");
        }

        // Voluntarily truncated 63/63 stop when K=127 IS reachable (e.g. EditCopy stopping right
        // before edit #2 on a multi-edit rewrite) MUST NOT promote cap=255 or invite PLD misfires!
        {
            WideSoloStreak s_trunc{};
            s_trunc.observe_ordinary_copy(63, 63, /*reachable_ordinary_k=*/127, false);
            CHECK(s_trunc.cap == 0 && !s_trunc.had_confirmed_run &&
                      s_trunc.effective_solo_cap(2048, 127, false) == 0,
                  "truncated 63/63 stop when reach=127 stays on ordinary decode (cap=0)");
        }

        // Full ramp from 63/63 (when ordinary ceiling < 95, e.g. multi-slot/LONG=64) ->
        // 255 -> 511 -> 1023 -> 2047 + partial step-down across ALL proposed_k>=255.
        WideSoloStreak s{};
        s.observe_ordinary_copy(63, 63, /*reachable_ordinary_k=*/63, false);
        CHECK(s.cap == 255 && s.had_confirmed_run && s.effective_solo_cap(2048, 127, false) == 255,
              "63/63 ordinary confirmation (reach<95) advances directly to 255");
        s.observe_wide_outcome(255, 220);
        CHECK(s.cap == 511 && s.effective_solo_cap(2048, 127, false) == 511,
              "255 high-hit advances to 511");
        s.observe_wide_outcome(511, 450);
        CHECK(s.cap == 1023 && s.effective_solo_cap(2048, 127, false) == 1023,
              "511 high-hit advances to 1023");
        s.observe_wide_outcome(1023, 900);
        CHECK(s.cap == 2047 && s.effective_solo_cap(2048, 127, false) == 2047,
              "1023 high-hit advances to 2047");
        s.observe_wide_outcome(2047, 1900);
        CHECK(s.cap == 2047 && s.effective_solo_cap(2048, 127, false) == 2047,
              "2047 high-hit stays at 2047");

        // Substantial partial match inside K=2047 (single mid-file edit at token 600):
        // steps down smoothly to 1023 (NOT 0!) and preserves zero consecutive misses.
        s.observe_wide_outcome(2047, 600);
        CHECK(s.cap == 1023 && !s.direct_denied && s.consecutive_wide_misses == 0u &&
                  s.effective_solo_cap(2048, 127, false) == 1023,
              "mid-file edit at 600/2047 steps down smoothly to 1023 without resetting to 0");
        // Verify proposed_k in 255..510 (e.g. 150/510 and 140/300) also steps down cleanly (no hole!).
        s.observe_wide_outcome(510, 150);
        CHECK(s.cap == 255 && !s.direct_denied && s.consecutive_wide_misses == 0u,
              "partial hit 150/510 steps down smoothly from 1023 to 255");
        s.observe_wide_outcome(255, 240);
        s.observe_wide_outcome(511, 480);
        CHECK(s.cap == 1023, "re-ramps cleanly to 1023");
        s.observe_wide_outcome(1023, 300);
        CHECK(s.cap == 511 && s.consecutive_wide_misses == 0u, "300/1023 steps down to 511");
        s.observe_wide_outcome(300, 140);
        CHECK(s.cap == 255 && s.consecutive_wide_misses == 0u, "140/300 steps down to 255");
        s.observe_wide_outcome(255, 127);
        CHECK(s.cap == 255 && s.consecutive_wide_misses == 0u, "127/255 holds at 255");
        // Genuine low hit (<127) resets cleanly to 0 and increments consecutive_wide_misses.
        s.observe_wide_outcome(255, 126);
        CHECK(s.cap == 0 && s.direct_denied && s.consecutive_wide_misses == 1u,
              "genuine low hit 126/255 resets cap=0 and counts miss");

        // Confirmed transformed run (e.g. systematic rename/JSON) ramps 127 -> 511 -> 1023 -> 2047.
        WideSoloStreak s_xf{};
        s_xf.observe_ordinary_copy(127, 127, 127, /*edit_transformed=*/true);
        CHECK(s_xf.effective_solo_cap(2048, 127, false) == 511, "transformed 127/127 starts at 511");
        s_xf.observe_wide_outcome(511, 480);
        CHECK(s_xf.effective_solo_cap(2048, 127, false) == 1023, "transformed 511 high-hit ramps to 1023");
        s_xf.observe_wide_outcome(1023, 980);
        CHECK(s_xf.effective_solo_cap(2048, 127, false) == 2047, "transformed 1023 high-hit ramps to 2047");

        // W < 3 safe cap: wide_max_m == 0 disables solo wide cap, admission, and device payload.
        for (int w : {1, 2}) {
            const auto cw = WideVerifyConfig::from_env(false, w);
            CHECK(cw.max_m == 0 && !cw.enabled(), "W=%d WideVerifyConfig off by default", w);
            CHECK(s_xf.effective_solo_cap(cw.max_m, 127, false, true, true) == 0,
                  "W=%d effective_solo_cap == 0", w);
            WideAdmissionInput in_w{cw.max_m, 128, 192, {1u}, {2047}, {2047}, {2000.0}, 192, 0};
            CHECK(!plan_selective_wide_admission(in_w).use_wide, "W=%d admission disabled", w);
        }
        {
            const auto c3 = WideVerifyConfig::from_env(false, 3);
            CHECK(c3.max_m == 1024 && c3.enabled(), "W=3 WideVerifyConfig defaults to 1024");
            const auto c4 = WideVerifyConfig::from_env(false, 4);
            CHECK(c4.max_m == 2048 && c4.enabled(), "W=4 WideVerifyConfig defaults to 2048");
        }
        CHECK(device_payload_bytes(0u, 0u) == 0u, "W<3 allocates 0 B wide device payload");
    }

    // 9b. Calibrated survival trimming preserves full K=2047 on confirmed verbatim (p>=0.98) spans,
    //     keeps 0.10x hazard EV parity with deep PLD (0.998/token) and direct EV gate (>=220),
    //     and trims moderate/sharp cliffs and unconfirmed spans immediately.
    {
        for (const auto& tc : std::array<std::pair<float, int8_t>, 2>{{
                 {0.985f, kWideWhyInside},
                 {0.98f,  kWideWhyLiteralHigh},
             }}) {
            std::vector<float> ps(2047, tc.first);
            std::vector<int8_t> ws(2047, tc.second);
            double ev = 0.0;
            const int32_t k_conf = trim_wide_proposal_by_survival(ps.data(), ws.data(), 2047, true, 0.05f, &ev);
            CHECK(k_conf == 2047 && ev > 480.0 && ev < 650.0,
                  "confirmed verbatim p=%.3f why=%d preserves full K=2047 with calibrated EV (got %d, ev=%.1f)",
                  tc.first, static_cast<int>(tc.second), k_conf, ev);
            const int32_t k_unconf = trim_wide_proposal_by_survival(ps.data(), ws.data(), 2047, false, 0.05f, nullptr);
            CHECK(k_unconf < 210, "unconfirmed p=%.3f still trims tightly (got %d)", tc.first, k_unconf);
            // Sharp cliff and moderate uncertainty cliff at j=1500 both enforce base 0.05 floor and trim!
            ps[1500] = 0.01f;
            CHECK(trim_wide_proposal_by_survival(ps.data(), ws.data(), 2047, true, 0.05f, nullptr) == 1500,
                  "sharp cliff at j=1500 inside K=2047 trims immediately");
            ps[1500] = 0.40f;
            CHECK(trim_wide_proposal_by_survival(ps.data(), ws.data(), 2047, true, 0.05f, nullptr) == 1500,
                  "moderate cliff (p=0.40) at j=1500 trims immediately under base 0.05 floor");
        }
        // Preserve direct-entry EV gate discipline for p=0.95 (kWideWhyEditHigh stays < 220 EV)
        // and exact EditCopy-vs-PLD 0.998 pricing parity (K=600 EditCopy loses to K=2047 PLD len=16).
        {
            std::vector<float> p95(2047, 0.95f);
            std::vector<int8_t> w95(2047, kWideWhyEditHigh);
            double ev95 = 0.0;
            const int32_t k95 = trim_wide_proposal_by_survival(p95.data(), w95.data(), 2047, true, 0.05f, &ev95);
            CHECK(k95 == 597 && ev95 < WideSoloStreak::kDirectMinExpectedUseful,
                  "p=0.95 edit-high stays below direct EV gate 220 (k=%d ev=%.1f)", k95, ev95);

            std::vector<float> p98_600(600, 0.98f);
            std::vector<int8_t> w98_600(600, kWideWhyLiteralHigh);
            const auto ch_pld = select_wide_proposal(
                p98_600.data(), w98_600.data(), 600, true, false, /*pld_k=*/2047, /*pld_match_len=*/16);
            CHECK(ch_pld.source == WideProposalSource::kPld && ch_pld.prop_k == 2047,
                  "K=600 EditCopy (p=0.98, EV~349) does not beat exact K=2047 PLD (len=16, EV~491)");

            std::vector<float> p98_2047(2047, 0.98f);
            std::vector<int8_t> w98_2047(2047, kWideWhyLiteralHigh);
            const auto ch_ec = select_wide_proposal(
                p98_2047.data(), w98_2047.data(), 2047, true, false, /*pld_k=*/2047, /*pld_match_len=*/16);
            CHECK(ch_ec.source == WideProposalSource::kEditCopy && ch_ec.prop_k == 2047,
                  "K=2047 confirmed verbatim EditCopy (p=0.98) ties PLD at 0.998/tok and keeps full 2047");
        }
    }

    // 9c. Mid-streak mismatch truncation, EOS mid-copy, stop-sequence mid-copy, max_tokens/model_len
    //     clamp, full bonus, and SWA+carry commit oracle at K=2047 (M=2048).
    {
        std::vector<int32_t> props(2047);
        std::vector<int32_t> draws(2048);
        for (int i = 0; i < 2047; ++i) {
            props[static_cast<size_t>(i)] = 200 + (i % 4000);
            draws[static_cast<size_t>(i)] = props[static_cast<size_t>(i)];
        }
        draws[2047] = 9876; // bonus token

        // Full match + bonus at K=2047 (keep=2048).
        {
            WideAcceptInput in{};
            in.base = 1025; in.count = 2048; in.generated = 10; in.max_tokens = 4096;
            in.model_len = ds41::kMaxCtx; in.proposals = props.data(); in.draws = draws.data();
            const auto r = evaluate_wide_acceptance(in);
            CHECK(r.keep == 2048 && r.matched_proposals == 2047 && r.all_matched_bonus &&
                      r.next_root == 9876 && r.next_seq_len == 3073 && !r.stopped &&
                      r.emitted.size() == 2048u,
                  "K=2047 full match + bonus emits 2048 tokens");
        }
        // Mid-streak mismatch at j=1234 + unreachable fault at j=1500.
        {
            auto d = draws;
            d[1234] = 55555;
            std::vector<uint8_t> faults(2048, 0u);
            faults[1500] = 1u;
            WideAcceptInput in{};
            in.base = 500; in.count = 2048; in.generated = 0; in.max_tokens = 4096;
            in.proposals = props.data(); in.draws = d.data(); in.row_faulted = faults.data();
            const auto r = evaluate_wide_acceptance(in);
            CHECK(r.keep == 1235 && r.matched_proposals == 1234 && r.next_root == 55555 &&
                      r.next_seq_len == 1735 && r.fault_row == -1 && !r.stopped &&
                      r.emitted.size() == 1235u && r.emitted.back() == 55555,
                  "K=2047 mid-streak mismatch at 1234 truncates cleanly and ignores unreachable fault");
        }
        // EOS mid-copy at j=800 (respecting ignore_eos=false vs ignore_eos=true).
        {
            auto d = draws;
            auto p = props;
            d[800] = ds41::kEosTokenId;
            p[800] = ds41::kEosTokenId;
            WideAcceptInput in{};
            in.base = 200; in.count = 2048; in.generated = 5; in.max_tokens = 4096;
            in.proposals = p.data(); in.draws = d.data();
            const auto r_stop = evaluate_wide_acceptance(in);
            CHECK(r_stop.keep == 801 && r_stop.stopped && r_stop.stop_reason == WideStopReason::kEos &&
                      r_stop.emitted.size() == 801u && r_stop.emitted.back() == ds41::kEosTokenId,
                  "K=2047 EOS mid-copy stops cleanly at 801");
            in.ignore_eos = true;
            const auto r_cont = evaluate_wide_acceptance(in);
            CHECK(r_cont.keep == 2048 && !r_cont.stopped && r_cont.all_matched_bonus,
                  "K=2047 ignore_eos=true continues past EOS to full 2048");
        }
        // Stop sequence mid-copy at j=900.
        {
            std::vector<uint8_t> stop_hit(2048, 0u);
            stop_hit[900] = 1u;
            WideAcceptInput in{};
            in.base = 100; in.count = 2048; in.generated = 0; in.max_tokens = 4096;
            in.proposals = props.data(); in.draws = draws.data(); in.row_stop_hit = stop_hit.data();
            const auto r = evaluate_wide_acceptance(in);
            CHECK(r.keep == 901 && r.stopped && r.stop_reason == WideStopReason::kStopSequence &&
                      r.emitted.size() == 901u,
                  "K=2047 stop-sequence mid-copy stops cleanly at 901");
        }
        // max_tokens and model_len clamps in both build_wide_plan and evaluate_wide_acceptance.
        {
            WidePlanLimits lim{};
            lim.wide_cap = 2048; lim.max_batch_tokens = 2048; lim.max_runs = 128; lim.max_slots = 128;
            WidePlanCandidate c{};
            c.slot = 0; c.base = 512; c.last_token = 42; c.model_len = 8192;
            c.max_tokens = 600; c.generated = 100; // room = 500 -> count = 500 (K=499)
            c.proposals = props.data(); c.proposed_k = 2047;
            WidePlan plan{};
            CHECK(build_wide_plan({c}, lim, plan) && plan.total_rows == 500 && plan.runs[0].count == 500,
                  "K=2047 clamped by max_tokens room=500 in build_wide_plan");

            c.max_tokens = 4096; c.generated = 0; c.base = 8192 - 300; // ctx room = 300
            CHECK(build_wide_plan({c}, lim, plan) && plan.total_rows == 300 && plan.runs[0].count == 300,
                  "K=2047 clamped by model_len room=300 in build_wide_plan");

            WideAcceptInput in{};
            in.base = 512; in.count = 2048; in.generated = 100; in.max_tokens = 600;
            in.model_len = 8192; in.proposals = props.data(); in.draws = draws.data();
            const auto r_mt = evaluate_wide_acceptance(in);
            CHECK(r_mt.keep == 500 && r_mt.stopped && r_mt.stop_reason == WideStopReason::kMaxTokens,
                  "K=2047 max_tokens clamp in evaluate_wide_acceptance");
        }
        // SWA ring + deferred carry commit bit-exact vs serial oracle at n=2048 across even/odd bases.
        for (int32_t base : {0, 1, 512, 513}) {
            constexpr int32_t n = 2048;
            std::array<uint32_t, kWideSwaWindow> init_ring{};
            init_ring.fill(0xFFFFFFFFu);
            for (int32_t p = 0; p < base; ++p) init_ring[static_cast<size_t>(p & 127)] = 0x10000000u | static_cast<uint32_t>(p);
            std::vector<uint32_t> stage_swa(static_cast<size_t>(n));
            std::vector<uint32_t> stage_even(static_cast<size_t>(even_count_for_run(base, n)));
            WideRun run{0, base, 0, n, 0, 0};
            for (int32_t j = 0; j < n; ++j) {
                stage_swa[static_cast<size_t>(j)] = 0x20000000u | static_cast<uint32_t>(base + j);
                const int32_t ev = even_record_slot(run, j);
                if (ev >= 0) stage_even[static_cast<size_t>(ev)] = stage_swa[static_cast<size_t>(j)];
            }
            for (int32_t keep : {0, 1, 127, 128, 1235, 2047, 2048}) {
                auto serial_ring = init_ring;
                int32_t s_cpos = (base & 1) ? (base - 1) : -1;
                uint32_t s_cpay = (base & 1) ? (0x10000000u | static_cast<uint32_t>(base - 1)) : 0xDEADBEEFu;
                for (int32_t j = 0; j < keep; ++j) {
                    const int32_t pos = base + j;
                    const uint32_t v = 0x20000000u | static_cast<uint32_t>(pos);
                    serial_ring[static_cast<size_t>(pos & 127)] = v;
                    if ((pos & 1) == 0) { s_cpos = pos; s_cpay = v; } else { s_cpos = -1; }
                }
                run.keep = keep;
                auto c_ring = init_ring;
                for (int32_t tid = 0; tid < kWideSwaWindow; ++tid) {
                    int32_t sr = -1, rp = -1;
                    if (swa_commit_tail(run, tid, sr, rp)) c_ring[static_cast<size_t>(rp)] = stage_swa[static_cast<size_t>(sr)];
                }
                CHECK(c_ring == serial_ring, "n=2048 SWA commit exact base=%d keep=%d", base, keep);
                const auto act = carry_commit_action(run);
                int32_t c_pos = (base & 1) ? (base - 1) : -1;
                uint32_t c_pay = (base & 1) ? (0x10000000u | static_cast<uint32_t>(base - 1)) : 0xDEADBEEFu;
                if (act.copy_payload) c_pay = stage_even[static_cast<size_t>(act.stage_even_slot)];
                if (act.write_tag) c_pos = act.new_carry_pos;
                CHECK(c_pos == s_cpos && c_pay == s_cpay, "n=2048 carry commit exact base=%d keep=%d", base, keep);
            }
        }
    }

    // 9d. KV free-page budget helpers: exact 4-source demand, tight VMM mapped < total clamp,
    //     and per-slot exact COW allowance.
    {
        const int32_t zero_pages[kWideNumKvSources] = {0, 0, 0, 0};
        // Aligned 2048 tokens from base=0: 3*(1024/64) + (2048/64) = 48 + 32 = 80 pages.
        CHECK(kv_run_incremental_pages(0, 2048, zero_pages) == 80,
              "base=0 count=2048 needs exactly 80 compressed KV pages");
        CHECK(max_wide_k_for_free_kv_pages(0, 2047, zero_pages, 80) == 2047,
              "80 free mapped pages allows full K=2047");
        // VMM case: total_free=200 > need=80, but free_mapped_pages=40 < 80 -> MUST clamp to 1023!
        const int32_t vmm_free_mapped = 40;
        CHECK(max_wide_k_for_free_kv_pages(0, 2047, zero_pages, vmm_free_mapped) == 1023,
              "VMM free_mapped_pages=40 (< total_free) clamps K=2047 cleanly to K=1023");
        CHECK(max_wide_k_for_free_kv_pages(0, 2047, zero_pages, 0) == -1,
              "0 free mapped pages at base=0 rejects even count=1");
        // In-page headroom (base=10, cur_pages={1,1,1,1}): 0 free pages still allows up to pos=64 (count=54, K=53).
        const int32_t one_page[kWideNumKvSources] = {1, 1, 1, 1};
        CHECK(max_wide_k_for_free_kv_pages(10, 2047, one_page, 0) == 53,
              "in-page headroom at base=10 with 0 free pages allows K=53 (pos 10..63)");
        // Invalid inputs fail closed.
        const int32_t neg_pages[kWideNumKvSources] = {-1, 0, 0, 0};
        CHECK(kv_run_incremental_pages(0, 10, neg_pages) == -1, "negative cur_pages rejected");
        CHECK(max_wide_k_for_free_kv_pages(0, INT32_MAX, zero_pages, 100) == -1, "INT32_MAX max_k rejected");
    }

    // 9e. C=16 x K=127 = 2048 full admission, plan, wire round-trip, exact KV+COW gate,
    //     batch acceptance, and batched DSpark window commit (2048 rows across 16x128 chunks).
    {
        WideAdmissionInput in16{
            2048, 128, 512,
            std::vector<uint8_t>(16, 1u),
            std::vector<int32_t>(16, 500),
            std::vector<int32_t>(16, 2047),
            std::vector<double>(16, 450.0),
            512, 15
        };
        const auto adm = plan_selective_wide_admission(in16);
        CHECK(adm.use_wide && adm.wide_indices.size() == 16u && adm.ordinary_indices.empty() &&
                  adm.planned_rows == 2048 && adm.planned_drafts == 16 * 127,
              "C=16 confirmed copy admits 1-pass M=2048 (16 x K=127)");
        for (size_t i = 0; i < 16u; ++i) {
            CHECK(adm.alloc_k[i] == 127, "C=16 slot %zu allocated full K=127 (got %d)", i, adm.alloc_k[i]);
        }

        std::vector<std::vector<int32_t>> props(16, std::vector<int32_t>(127));
        std::vector<WidePlanCandidate> cands(16);
        std::vector<WideBatchSlotMeta> meta(16);
        std::vector<int32_t> cur_pages_flat(16u * static_cast<size_t>(kWideNumKvSources), 0);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 127; ++j) props[static_cast<size_t>(i)][static_cast<size_t>(j)] = 300 + i * 200 + j;
            const int32_t base = 128 + i * 4;
            cands[static_cast<size_t>(i)].slot       = i;
            cands[static_cast<size_t>(i)].base       = base;
            cands[static_cast<size_t>(i)].last_token = 50 + i;
            cands[static_cast<size_t>(i)].model_len  = 16384;
            cands[static_cast<size_t>(i)].max_tokens = 2048;
            cands[static_cast<size_t>(i)].generated  = 10;
            cands[static_cast<size_t>(i)].proposals  = props[static_cast<size_t>(i)].data();
            cands[static_cast<size_t>(i)].proposed_k = 127;
            cands[static_cast<size_t>(i)].eos_token  = ds41::kEosTokenId;
            meta[static_cast<size_t>(i)] = {10, 2048, 16384, ds41::kVocabSize, ds41::kEosTokenId, false, false};
            for (int s = 0; s < kWideNumKvSources; ++s) {
                cur_pages_flat[static_cast<size_t>(i) * kWideNumKvSources + static_cast<size_t>(s)] =
                    kv_keep_pages(base, ds41::kKvCompressRatios[s]);
            }
        }
        WidePlanLimits lim{};
        lim.wide_cap = 2048; lim.max_batch_tokens = 2048; lim.max_runs = 128; lim.max_slots = 128;
        lim.model_len = 16384; lim.min_rows = kWideMinProdRows;
        WidePlan plan{};
        std::string err;
        CHECK(build_wide_plan(cands, lim, plan, &err) && plan.total_rows == 2048,
              "C=16 x K=127 build_wide_plan ok: %s", err.c_str());

        // Exact KV page demand: each of 16 runs advances by 128 tokens = 3*1 + 2 = 5 pages -> 80 pages.
        // With 0 shared tails (private): exactly 80 pages (healthy C=16/128 waves never get overcharged!).
        // With 3 runs having shared tails (cow = {4, 2, 1}): exactly 87 pages.
        // With flat worst-case cow=4/run: exactly 144 pages.
        int32_t needed_priv = 0, needed_mix = 0, needed_all_cow = 0;
        std::vector<int32_t> priv_cow(16, 0);
        std::vector<int32_t> mix_cow(16, 0);
        mix_cow[0] = 4; mix_cow[5] = 2; mix_cow[11] = 1;
        CHECK(wide_plan_fits_free_kv_pages(plan, cur_pages_flat.data(), 80, 0, &needed_priv, priv_cow.data()) &&
                  needed_priv == 80,
              "C=16 x K=127 private tails need exactly 80 pages (got %d)", needed_priv);
        CHECK(!wide_plan_fits_free_kv_pages(plan, cur_pages_flat.data(), 79, 0, nullptr, priv_cow.data()),
              "C=16 x K=127 private fails closed at 79 mapped pages");
        CHECK(wide_plan_fits_free_kv_pages(plan, cur_pages_flat.data(), 87, 0, &needed_mix, mix_cow.data()) &&
                  needed_mix == 87,
              "C=16 x K=127 mixed shared tails need exactly 87 pages (got %d)", needed_mix);
        CHECK(!wide_plan_fits_free_kv_pages(plan, cur_pages_flat.data(), 86, 0, nullptr, mix_cow.data()),
              "C=16 x K=127 mixed shared tails fail closed at 86 mapped pages (VMM mapped < total)");
        CHECK(wide_plan_fits_free_kv_pages(plan, cur_pages_flat.data(), 144, kWideNumKvSources, &needed_all_cow) &&
                  needed_all_cow == 144,
              "C=16 x K=127 flat cow=4 needs exactly 144 pages (got %d)", needed_all_cow);

        // Heterogeneous acceptance across all 16 slots at K=127 + batched DSpark window commit (up to 2048 rows).
        std::vector<int32_t> draws(2048, 0);
        std::vector<uint8_t> faults(2048, 0u);
        for (int i = 0; i < 16; ++i) {
            const auto& run = plan.runs[static_cast<size_t>(i)];
            for (int j = 0; j < 127; ++j) draws[static_cast<size_t>(run.first + j)] = props[static_cast<size_t>(i)][static_cast<size_t>(j)];
            draws[static_cast<size_t>(run.first + 127)] = 9999;
            if (i == 3) draws[static_cast<size_t>(run.first + 70)] = 7777; // mid-copy mismatch
            if (i == 7) draws[static_cast<size_t>(run.first + 95)] = ds41::kEosTokenId; // mid-copy EOS
            if (i == 11) faults[static_cast<size_t>(run.first + 5)] = 1u; // isolated fault
        }
        const auto bacc = evaluate_wide_batch_acceptance(plan, meta, draws.data(), faults.data());
        CHECK(!bacc.batch_all_abort && bacc.faulted_runs == 1 &&
                  bacc.finish_items[0].accepted_inputs == 128 &&
                  bacc.finish_items[3].accepted_inputs == 71 &&
                  bacc.finish_items[7].accepted_inputs == 96 &&
                  bacc.finish_items[11].accepted_inputs == 0 &&
                  bacc.finish_items[15].accepted_inputs == 128,
              "C=16 x K=127 heterogeneous acceptance exact");

        std::vector<WideRun> committed_runs = plan.runs;
        for (size_t i = 0; i < 16u; ++i) committed_runs[i].keep = bacc.finish_items[i].accepted_inputs;
        const auto wb = build_wide_dspark_window_batch(committed_runs, ds41::kSwaWindow);
        const size_t expect_win_rows = 13u * 128u + 71u + 96u + 0u;
        CHECK(wb.kept_runs == 15 && wb.win_slots.size() == expect_win_rows &&
                  wb.win_rows.size() == expect_win_rows && wb.win_pos.size() == expect_win_rows,
              "C=16 x K=127 DSpark window batch exact (%zu == %zu)", wb.win_slots.size(), expect_win_rows);
        for (size_t k = 0; k < wb.win_rows.size(); ++k) {
            CHECK(wb.win_rows[k] >= 0 && wb.win_rows[k] < 2048, "DSpark window row in [0, 2048)");
        }
    }

    // 9f. Source-contract pins for free_mapped_pages(), exact COW tail pages, & DSpark tap guard.
    {
        auto read_src = [](const char* path) {
            std::ifstream ifs(path);
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        };
        const std::string step = read_src("src/engine/12_step_tp4.cuh");
        const std::string dec  = read_src("src/runtime/29_decode_forward.cuh");
        const std::string rt   = read_src("include/ds41_tp4_runtime.hpp");
        CHECK(step.find("dspark_tap_cap") != std::string::npos &&
                  step.find("wide_kv_pool.free_mapped_pages()") != std::string::npos &&
                  step.find("wide_kv_pool.slot_cow_tail_pages(") != std::string::npos &&
                  step.find("max_wide_k_for_free_kv_pages(") != std::string::npos &&
                  step.find("wide_plan_fits_free_kv_pages(") != std::string::npos,
              "12_step_tp4.cuh wires DSpark tap cap, free_mapped_pages, and exact COW tail guard");
        CHECK(rt.find("int slot_cow_tail_pages(int slot_id) const noexcept") != std::string::npos,
              "ds41_tp4_runtime.hpp exposes exact slot_cow_tail_pages");
        CHECK(dec.find("plan.total_rows > dspark_max_tap_rows_") != std::string::npos,
              "29_decode_forward.cuh validates plan.total_rows <= dspark_max_tap_rows_ pre-flight");
    }

    // 9g. Multi-edit solo rewrite replay (item_id -> task_id + trailing method):
    //     Verifies early partial ordinary hits (~52/127) and truncated 63/63 stops when reach=127
    //     do NOT arm premature wide passes or allow short PLD hijacks into edit #2 (zero low-hit
    //     wide misfires), while still reaching deep Wide-Verify once the rename is learned!
    {
        Toy toy;
        std::string file;
        file += "\"\"\"Cache and task scheduler module for distributed worker pool.\"\"\"\n"
                "import collections\nimport dataclasses\nimport hashlib\nimport threading\nimport time\n"
                "from typing import Dict, List, Optional, Tuple\n\n"
                "@dataclasses.dataclass\nclass WorkItem:\n"
                "    item_id: str\n    priority: int\n    payload: bytes\n    created_at: float\n"
                "    retries: int = 0\n    max_retries: int = 3\n    tags: Tuple[str, ...] = ()\n\n"
                "    def digest(self) -> str:\n"
                "        h = hashlib.sha256()\n"
                "        h.update(self.item_id.encode(\"utf-8\"))\n"
                "        h.update(self.payload)\n"
                "        return h.hexdigest()[:16]\n\n";
        for (int i = 0; i < 40; ++i) {
            file += "class WorkerCache_" + std::to_string(i) + ":\n"
                    "    def get(self, key: str) -> Optional[bytes]:\n"
                    "        return self._store.get(key)\n\n";
        }
        for (int i = 0; i < 6; ++i) {
            file += "    def handle_" + std::to_string(i) + "(self, item_id: str) -> None:\n"
                    "        self._done[item_id] = time.monotonic()\n\n";
        }
        auto replace_all_str = [](std::string s, const std::string& from, const std::string& to) {
            size_t p = 0;
            while ((p = s.find(from, p)) != std::string::npos) {
                s.replace(p, from.size(), to);
                p += to.size();
            }
            return s;
        };
        const std::string prompt_s =
            "Rewrite the complete Python file below verbatim, renaming `item_id` to `task_id` "
            "and adding `def pending_count(self) -> int:` at the end.\n\n```python\n" + file + "```";
        const std::string target_s =
            "```python\n" + replace_all_str(file, "item_id", "task_id") +
            "    def pending_count(self) -> int:\n        return len(self._queue)\n```";
        const auto ptoks = toy.encode(prompt_s);
        const auto atoks = toy.encode(target_s);
        ds41::edit_copy::Params par{}; par.gutter = true; par.json_escape = true;
        auto ec = std::make_unique<ds41::edit_copy::EditCopy>(tokenizer(toy), par);
        ds41::pld::PromptLookup pld;
        for (int32_t t : ptoks) { ec->store(t); pld.append(t); }
        ec->begin_answer();
        ec->append(atoks[0]);
        pld.append(atoks[0]);

        WideSoloStreak st{};
        constexpr int32_t kOrdReach = 127;
        std::vector<int32_t> wt(2047), pt(2047);
        std::vector<float> wp(2047);
        std::vector<int8_t> ww(2047);
        size_t pos = 1;
        int low_hit_wide_misfires = 0;
        int wide_passes = 0;
        int steps = 0;
        while (pos < atoks.size() && steps < 400) {
            ++steps;
            const int32_t room = static_cast<int32_t>(atoks.size() - pos);
            const int32_t base_cap = st.effective_solo_cap(2048, kOrdReach, false, false);
            const bool can_re = (base_cap == 0) && st.may_reenter_after_edit(2048, false, false);
            if (can_re) ds41::edit_copy::catch_up_bounded(ec, ds41::edit_copy::kChatsLearnMost);
            const bool xf_pre = ds41::edit_copy::has_active_transform(ec);
            int32_t rk = std::min(room - 1, 2047);
            bool re_p = false;
            if (base_cap > 0) rk = std::min(rk, base_cap);
            else if (st.may_reenter_after_edit(2048, false, xf_pre)) {
                re_p = true;
                rk = std::min(rk, st.effective_solo_cap(2048, kOrdReach, false, false, true));
            } else {
                rk = 0;
            }
            bool did_wide = false;
            if (rk > 0) {
                int pml = 0;
                const int pk = pld.propose_long(pt.data(), rk, pml);
                const int ek = ds41::edit_copy::draft_wide(ec, wt.data(), wp.data(), rk, ww.data());
                const bool econf = ds41::edit_copy::has_confirmed_wide_copy(ec);
                const bool ehad  = ds41::edit_copy::has_prior_confirmed_copy(ec);
                const bool exfm  = ds41::edit_copy::has_active_transform(ec);
                auto ch = select_wide_proposal(wp.data(), ww.data(), ek, econf, exfm, pk, pml, 0.05f, ehad);
                if (re_p && (!econf || exfm || ch.prop_k < WideSoloStreak::kDirectMinPropK ||
                             ch.expected_useful < WideSoloStreak::kDirectMinExpectedUseful)) {
                    ch = {};
                }
                if (ch.prop_k + 1 >= kWideMinProdRows) {
                    did_wide = true;
                    ++wide_passes;
                    const int32_t* ptr = (ch.source == WideProposalSource::kPld) ? pt.data() : wt.data();
                    int acc = 0;
                    while (acc < ch.prop_k && pos + static_cast<size_t>(acc) < atoks.size() &&
                           ptr[acc] == atoks[pos + static_cast<size_t>(acc)]) {
                        ++acc;
                    }
                    if (ch.prop_k >= 192 && acc < 127) ++low_hit_wide_misfires;
                    st.observe_wide_outcome(ch.prop_k, acc);
                    const int emit = std::min<int>(acc + 1, static_cast<int>(atoks.size() - pos));
                    for (int j = 0; j < emit; ++j) {
                        ec->append(atoks[pos + static_cast<size_t>(j)]);
                        pld.append(atoks[pos + static_cast<size_t>(j)]);
                    }
                    pos += static_cast<size_t>(emit);
                }
            }
            if (!did_wide) {
                const auto d = ec->propose(std::min(kOrdReach, std::max(0, room - 1)));
                const int k = ds41::staged_swa::snap_long_copy_k(d.n, kOrdReach);
                if (k >= 16) {
                    int acc = 0;
                    while (acc < k && pos + static_cast<size_t>(acc) < atoks.size() &&
                           d.token[acc] == atoks[pos + static_cast<size_t>(acc)]) {
                        ++acc;
                    }
                    st.observe_ordinary_copy(k, acc, kOrdReach, ds41::edit_copy::has_active_transform(ec));
                    const int emit = std::min<int>(acc + 1, static_cast<int>(atoks.size() - pos));
                    for (int j = 0; j < emit; ++j) {
                        ec->append(atoks[pos + static_cast<size_t>(j)]);
                        pld.append(atoks[pos + static_cast<size_t>(j)]);
                    }
                    pos += static_cast<size_t>(emit);
                } else {
                    const int emit = std::min<int>(4, static_cast<int>(atoks.size() - pos));
                    for (int j = 0; j < emit; ++j) {
                        ec->append(atoks[pos + static_cast<size_t>(j)]);
                        pld.append(atoks[pos + static_cast<size_t>(j)]);
                    }
                    pos += static_cast<size_t>(emit);
                }
            }
        }
        CHECK(pos == atoks.size() && wide_passes >= 1 && low_hit_wide_misfires == 0,
              "multi-edit rewrite replay: pos=%zu/%zu wide_passes=%d low_hit_wide_misfires=%d",
              pos, atoks.size(), wide_passes, low_hit_wide_misfires);
    }

    // 9h. Sparse-edit loop prevention (edits ~220 tokens apart across a long file):
    //     With `consecutive_wide_misses <= 1`, after the initial 127/127 confirms and hits the
    //     first edit at <127 tokens inside wide verify, re-entry aligns immediately after the edit
    //     and steps down smoothly along the ladder instead of repeating 127 -> wide-miss loops.
    {
        WideSoloStreak st{};
        // Simulate 12 consecutive ~220-token verbatim spans separated by 4-token edits.
        int wide_misses = 0;
        int wide_hits   = 0;
        for (int span = 0; span < 12; ++span) {
            int rem = 220;
            while (rem > 0) {
                const int32_t base_cap = st.effective_solo_cap(2048, 127, false, false);
                int32_t rk = 0;
                if (base_cap > 0) {
                    rk = base_cap;
                } else if (st.may_reenter_after_edit(2048, false, false)) {
                    rk = st.effective_solo_cap(2048, 127, false, false, true);
                }
                if (rk >= kWideMinProdRows - 1) {
                    const int acc = std::min<int>(rk, rem);
                    if (acc < 127) ++wide_misses; else ++wide_hits;
                    st.observe_wide_outcome(rk, acc);
                    rem -= (acc + 1);
                } else {
                    const int prop = 127;
                    const int acc = std::min(prop, rem);
                    st.observe_ordinary_copy(prop, acc, 127, false);
                    rem -= (acc + 1);
                }
            }
        }
        CHECK(wide_hits >= 10 && wide_misses <= 1,
              "sparse-edit ~220-tok spans avoid 127->wide-miss loop (hits=%d misses=%d)",
              wide_hits, wide_misses);
    }
}

void test_wide_multi_backoff() {
    // 1. PLD short miss (proposed=127, accepted=28, from_edit_copy=false):
    //    immediate cooldown 8 -> 16 -> 32 -> 32 (capped), ticking down 1 step per multi step.
    {
        WideMultiBackoff b{};
        CHECK(!b.consume_cooldown_on_multi_step(), "fresh WideMultiBackoff has no cooldown");

        // Proposals below kMinProposedK (24) do not mutate backoff state.
        b.record_multi_outcome(23, 0, false);
        CHECK(b.short_misses == 0 && b.cooldown_steps == 0,
              "proposed_k < 24 leaves WideMultiBackoff untouched");

        // 1st PLD short miss -> cooldown 8.
        b.record_multi_outcome(127, 28, false);
        CHECK(b.short_misses == 1 && b.cooldown_steps == 8,
              "1st PLD short miss arms cooldown=8 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);
        for (int s = 0; s < 8; ++s) {
            CHECK(b.consume_cooldown_on_multi_step(), "PLD cooldown step %d suppresses wide", s);
        }
        CHECK(!b.consume_cooldown_on_multi_step(), "PLD cooldown expires after 8 steps");

        // 2nd PLD short miss -> cooldown 16.
        b.record_multi_outcome(127, 28, false);
        CHECK(b.short_misses == 2 && b.cooldown_steps == 16,
              "2nd PLD short miss escalates cooldown=16 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);
        for (int s = 0; s < 16; ++s) {
            CHECK(b.consume_cooldown_on_multi_step(), "PLD 2nd cooldown step %d", s);
        }
        CHECK(!b.consume_cooldown_on_multi_step(), "PLD 2nd cooldown expires after 16 steps");

        // 3rd and 4th PLD short misses -> cooldown 32 (capped at kMaxCooldown).
        b.record_multi_outcome(127, 28, false);
        CHECK(b.short_misses == 3 && b.cooldown_steps == 32,
              "3rd PLD short miss escalates cooldown=32 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);
        b.record_multi_outcome(127, 10, false);
        CHECK(b.short_misses == 4 && b.cooldown_steps == 32,
              "4th PLD short miss stays capped at 32 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);

        b.reset();
        CHECK(b.short_misses == 0 && b.cooldown_steps == 0, "reset clears WideMultiBackoff");
    }

    // 2. EditCopy single short miss (proposed=127, accepted=28, from_edit_copy=true):
    //    zero cooldown on the 1st miss (protects single-edit rewrite/tool_edit),
    //    only the 2nd consecutive short miss arms cooldown 8 -> 16 -> 32.
    {
        WideMultiBackoff b{};
        b.record_multi_outcome(127, 28, true);
        CHECK(b.short_misses == 1 && b.cooldown_steps == 0,
              "1st EditCopy short miss keeps cooldown=0 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);
        CHECK(!b.consume_cooldown_on_multi_step(), "1st EditCopy short miss does not suppress next step");

        b.record_multi_outcome(127, 28, true);
        CHECK(b.short_misses == 2 && b.cooldown_steps == 8,
              "2nd EditCopy short miss arms cooldown=8 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);

        b.record_multi_outcome(127, 28, true);
        CHECK(b.short_misses == 3 && b.cooldown_steps == 16,
              "3rd EditCopy short miss arms cooldown=16 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);

        b.record_multi_outcome(127, 28, true);
        CHECK(b.short_misses == 4 && b.cooldown_steps == 32,
              "4th EditCopy short miss arms cooldown=32 (got misses=%d cd=%d)", b.short_misses, b.cooldown_steps);
    }

    // 3. Good hits immediately reset both short_misses and cooldown_steps:
    //    accepted >= 40, OR accepted * 2 >= proposed, OR accepted >= proposed.
    {
        WideMultiBackoff b{};
        b.record_multi_outcome(127, 28, false);
        CHECK(b.short_misses == 1 && b.cooldown_steps == 8, "setup miss before floor-40 hit");
        b.record_multi_outcome(127, 40, false);
        CHECK(b.short_misses == 0 && b.cooldown_steps == 0,
              "accepted=40 resets WideMultiBackoff even when < proposed/2");

        b.record_multi_outcome(64, 12, false);
        CHECK(b.short_misses == 1 && b.cooldown_steps == 8, "setup miss before half-proposed hit");
        b.record_multi_outcome(40, 20, true);
        CHECK(b.short_misses == 0 && b.cooldown_steps == 0,
              "accepted >= proposed/2 (20/40) resets WideMultiBackoff");

        b.record_multi_outcome(48, 10, false);
        CHECK(b.short_misses == 1 && b.cooldown_steps == 8, "setup miss before full-proposed hit");
        b.record_multi_outcome(24, 24, false);
        CHECK(b.short_misses == 0 && b.cooldown_steps == 0,
              "accepted == proposed (24/24) resets WideMultiBackoff");
    }

    // 4. Source-contract pin: 12_step_tp4.cuh consumes cooldown on B>=2 and records outcomes.
    {
        std::ifstream ifs("src/engine/12_step_tp4.cuh");
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string step = oss.str();
        CHECK(step.find("B >= 2u && r.wide_multi_backoff.consume_cooldown_on_multi_step()") != std::string::npos,
              "12_step_tp4.cuh ticks and enforces WideMultiBackoff on B>=2");
        CHECK(step.find("r.wide_multi_backoff.record_multi_outcome(") != std::string::npos,
              "12_step_tp4.cuh records B>=2 wide-verify outcomes into WideMultiBackoff");
    }
}

} // namespace

int main() {
    test_env_config();
    test_pod_and_sizing();
    test_staged_swa_and_carry_exhaustive();
    test_wide_plan_multi_run();
    test_wire_codec_and_fuzz();
    test_linear_acceptance();
    test_edit_copy_propose_wide();
    test_stage_b_waterfill_budget();
    test_stage_b_multislot_batch_acceptance();
    test_stage_b_multislot_swa_carry_isolation();
    test_stage_b_memory_and_agreement();
    test_rc2_selective_wide_admission();
    test_rc2_batched_dspark_window_commit();
    test_multislot_req_slot_alignment_and_prefix_share();
    test_survival_trim_and_solo_streak();
    test_green5_deep_copy_2048();
    test_wide_multi_backoff();
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: test_wide_verify_host (%d failures out of %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_wide_verify_host (%d checks)\n", g_checks);
    return 0;
}
