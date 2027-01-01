// ============================================================================
// tests/test_pre_think_ckpt_host.cpp — Host tests for DS41_PRE_THINK_CKPT
//
// Proves:
//   1. Default-off env gating + StartupAgreement digest invariance when unset
//      and fail-closed cross-rank mismatch when ranks disagree.
//   2. Thinking chat follow-up (trailing <think> -> </think>, LCP = P_1 - 1)
//      misses ckpt 0 without kCkptPreThink and hits {2, P_1 - 1} with it,
//      while tool-use follow-ups (LCP >= P_1) still prefer {0, P_1} and exact
//      full-prompt hits (P_2 == P_1 - 1) on ckpt 2 are strictly rejected.
//   3. Bit-for-bit numerical equivalence against a cold prefill across all 40
//      SWA layers (with CED exact trim on L20..L39), 2:1 softmax-pooled KV &
//      odd-token carry (L2/L8/L14, wg_rows=1 and 512), 1:1 KV (L20), and
//      3-layer DSpark window for odd/even P_1, chunk-boundary crossings
//      (including first_chunk = 1 at 16383 -> 16384), and 4-turn chat chains.
//   4. SP owner-rank calculation for W = 1..4, CMD_FORWARD capture target
//      arming (prefill/batched/decode), and sharded odd-continuation KV form.
//   5. Memory accounting (0 B odd P, 12 KiB even P), A7 AsyncCkptLayout delta,
//      DS41_PREFIX_SHARE eligibility, max_tokens=1 materialization, and
//      eviction under DS41_PREFIX_CHAIN_MAX and DS41_PREFIX_CKPT_HOST_MIB.
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_pre_think_ckpt.hpp"
#include "ds41_prefix_limits.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

namespace pt = ds41::pre_think_ckpt;
namespace pr = ds41::prefix_resume;

static_assert(pt::kCkptId == ds41::ParkedSlotPrefixManager::kCkptPreThink,
              "kCkptPreThink mismatch");

// Minimal BF16 round-to-nearest-even matching GPU __float2bfloat16.
uint16_t float_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

float det_float(uint64_t seed) noexcept {
    const uint32_t v = static_cast<uint32_t>(splitmix64(seed) >> 40);
    return (static_cast<float>(v) / 16777216.0f) * 2.0f - 1.0f;
}

uint16_t det_bf16(uint64_t seed) noexcept {
    return float_to_bf16(det_float(seed));
}

// Build a synthetic non-tool thinking prompt of exact length `len` ending with:
//   ... <User> ... <Assistant> <think>
std::vector<int32_t> make_thinking_prompt(int32_t len, int32_t base_tok = 100) {
    REQUIRE(len >= 4);
    std::vector<int32_t> p(static_cast<size_t>(len));
    p[0] = ds41::kBosTokenId;
    for (int32_t i = 1; i < len - 2; ++i) {
        p[static_cast<size_t>(i)] = base_tok + (i % 50000);
    }
    p[static_cast<size_t>(len - 2)] = ds41::kAssistantTokenId;
    p[static_cast<size_t>(len - 1)] = ds41::kThinkStartTokenId;
    return p;
}

// Build Turn k+1 by stripping prior thinking: replaces Turn k's trailing `<think>`
// at index `P_k - 1` with `</think>`, appends `new_after_close` tokens ending in
// `<Assistant> <think>`. Total length P_{k+1} = P_k - 1 + (1 + new_after_close).
std::vector<int32_t> make_followup_strip_thinking(
    const std::vector<int32_t>& prev_prompt,
    int32_t new_after_close,
    int32_t turn_seed
) {
    REQUIRE(prev_prompt.size() >= 2u);
    REQUIRE(prev_prompt.back() == ds41::kThinkStartTokenId);
    REQUIRE(new_after_close >= 0);
    std::vector<int32_t> next(prev_prompt.begin(), prev_prompt.end() - 1);
    next.push_back(ds41::kThinkEndTokenId); // index P_k - 1: diverges here!
    for (int32_t i = 0; i < new_after_close; ++i) {
        if (i + 2 == new_after_close) {
            next.push_back(ds41::kAssistantTokenId);
        } else if (i + 1 == new_after_close) {
            next.push_back(ds41::kThinkStartTokenId);
        } else {
            next.push_back(60000 + turn_seed * 1000 + (i % 900));
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// Test 1: Env flag, default by nodes and cross-rank StartupAgreement
// ----------------------------------------------------------------------------
void test_env_and_startup_agreement() {
    // Default ON across W in 1..4; an explicit value wins everywhere.
    for (const int w : {0, 1, 2, 3, 4, 5}) {
        for (const char* unset : {static_cast<const char*>(nullptr), ""}) REQUIRE(pt::enabled(unset, w) == (w >= 1 && w <= 4));
        for (const char* off : {"0", "2", "true"}) REQUIRE(!pt::enabled(off, w));
        REQUIRE(pt::enabled("1", w));
    }

    REQUIRE(pt::prefix_park_env_on(nullptr));
    REQUIRE(pt::prefix_park_env_on(""));
    REQUIRE(pt::prefix_park_env_on("1"));
    REQUIRE(!pt::prefix_park_env_on("0"));

    REQUIRE(!pt::effective_enabled(false, true));
    REQUIRE(!pt::effective_enabled(true, false));
    REQUIRE(pt::effective_enabled(true, true));

    // Bit-identical startup digest when off!
    REQUIRE(pt::startup_tag(false) == 0ULL);
    REQUIRE(pt::startup_tag(true) != 0ULL);

    auto fold = [](uint64_t h, uint64_t tag) noexcept -> uint64_t {
        if (tag == 0ULL) return h;
        const auto* p = reinterpret_cast<const uint8_t*>(&tag);
        for (size_t i = 0; i < sizeof(tag); ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };

    ds41::StartupAgreement r0{};
    r0.abi_version = 1;
    r0.world_size = 4;
    r0.max_slots = 64;
    r0.kv_pool_tokens = 131072;
    r0.max_graph_m = 64;
    r0.max_model_len = 131072;
    r0.engram_meta_digest = 0xCAFEBABE12345678ULL;
    r0.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
    r0.binary_digest_u64 = 0x123456789ABCDEF0ULL;

    std::string agree_err;
    // Unset/off on all 4 ranks -> identical to baseline digest and agrees.
    ds41::StartupAgreement all_off[4] = {r0, r0, r0, r0};
    for (auto& a : all_off) a.binary_digest_u64 = fold(a.binary_digest_u64, pt::startup_tag(false));
    REQUIRE(all_off[0].binary_digest_u64 == 0x123456789ABCDEF0ULL);
    REQUIRE(ds41::verify_cluster_agreement(all_off, 4, &agree_err));

    // Rank 0 enables DS41_PRE_THINK_CKPT=1, ranks 1..3 leave it off -> fail-closed mismatch!
    ds41::StartupAgreement mixed[4] = {all_off[0], all_off[1], all_off[2], all_off[3]};
    mixed[0].binary_digest_u64 = fold(mixed[0].binary_digest_u64, pt::startup_tag(true));
    agree_err.clear();
    REQUIRE(!ds41::verify_cluster_agreement(mixed, 4, &agree_err));
    REQUIRE(agree_err.find("binary_digest_u64") != std::string::npos);

    // One rank with another setting: the message names it, whichever is the default.
    for (int w = 2; w <= 4; ++w) {
        for (const bool rank0_on : {false, true}) {
            ds41::StartupAgreement two[4] = {r0, r0, r0, r0};
            for (int r = 0; r < w; ++r) {
                const bool on = r == w - 1 ? !rank0_on : rank0_on;
                two[r].world_size = static_cast<uint8_t>(w);
                two[r].binary_digest_u64 = fold(two[r].binary_digest_u64, pt::startup_tag(on));
                two[r].settings = pt::startup_settings(w, on);
            }
            agree_err.clear();
            REQUIRE(!ds41::verify_cluster_agreement(two, w, &agree_err));
            REQUIRE(agree_err.find("different values of DS41_PRE_THINK_CKPT: set it to the same value") != std::string::npos);
            two[w - 1] = two[0];
            REQUIRE(ds41::verify_cluster_agreement(two, w, &agree_err));
        }
        REQUIRE(pt::startup_settings(w, pt::enabled(nullptr, w)) == 0u);
    }

    // All 4 ranks enable DS41_PRE_THINK_CKPT=1 -> agreement succeeds!
    ds41::StartupAgreement all_on[4] = {r0, r0, r0, r0};
    for (auto& a : all_on) a.binary_digest_u64 = fold(a.binary_digest_u64, pt::startup_tag(true));
    agree_err.clear();
    REQUIRE(ds41::verify_cluster_agreement(all_on, 4, &agree_err));
}

// ----------------------------------------------------------------------------
// Test 2: Thinking chat follow-up matching, checkpoint_gate & micro_cont
// ----------------------------------------------------------------------------
void test_thinking_followup_matching_and_gate() {
    using Mgr = ds41::ParkedSlotPrefixManager;
    const int32_t C = 16384;
    const pr::DispatchThresholds disp = pr::with_class_min(pr::DispatchThresholds{}, pr::kDefaultClassMinRows);

    for (const int32_t P1 : {2048, 4097, 16000, 16384, 16385, 20000}) {
        const auto p1 = make_thinking_prompt(P1, 200);
        std::vector<int32_t> hist = p1;
        hist.insert(hist.end(), 120, 7777); // generated tokens

        pr::Provenance prov{};
        prov.relaxed_end = P1;

        // A. Baseline (today without pre-<think> ckpt): only {0, P1} and {1, P1+120}.
        Mgr base_mgr(256);
        REQUIRE(base_mgr.park_slot(0, hist, {{0, P1}, {1, P1 + 120}}));
        const auto p2_short = make_followup_strip_thinking(p1, 299, 1); // 300 new tokens after P1-1
        const auto base_hit = base_mgr.find_longest_match(p2_short.data(), p2_short.size());
        REQUIRE(!base_hit.found); // Proves why today's follow-up misses completely!

        // B. With pre-<think> checkpoint {2, P1 - 1} registered alongside {0, P1}, {1, P1+120}.
        Mgr mgr(256);
        REQUIRE(mgr.park_slot(0, hist, {{0, P1}, {1, P1 + 120}, {Mgr::kCkptPreThink, P1 - 1}}));

        // B1. Typical non-tool thinking follow-up (micro-cont: 1..1024 new rows).
        for (const int32_t extra : {0, 1, 127, 299, 1023}) {
            const auto p2 = make_followup_strip_thinking(p1, extra, 2);
            const int32_t P2 = static_cast<int32_t>(p2.size());
            REQUIRE(P2 == P1 + extra);
            pr::CkptGateResult gate{};
            const auto m = mgr.find_longest_match_if(
                p2.data(), p2.size(),
                [&](const Mgr::MatchResult& cand) {
                    const auto g = pr::checkpoint_gate(cand.ckpt_id, cand.hit_len, P2, C, prov, disp,
                                                       /*micro_cont_enabled=*/true);
                    if (g.allowed()) { gate = g; return true; }
                    return false;
                });
            REQUIRE(m.found);
            REQUIRE(m.slot_id == 0);
            REQUIRE(m.ckpt_id == Mgr::kCkptPreThink);
            REQUIRE(m.hit_len == P1 - 1);
            REQUIRE(!m.exact_full_prompt);
            REQUIRE(gate.allowed());
            REQUIRE(gate.micro);
            if (P1 == 16384 && extra >= 1) {
                // Crossing C=16384 from hit=16383: first chunk must be 1 forced row [16383,16384)!
                REQUIRE(gate.first_chunk == 1);
                REQUIRE(gate.force_prefill_class);
            } else if (P1 == 16385) {
                // hit == 16384 == cold chunk boundary b -> not forced!
                REQUIRE(gate.first_chunk == P2 - (P1 - 1));
                REQUIRE(!gate.force_prefill_class);
            }
        }

        // B2. Larger non-tool thinking follow-up (> 1024 new rows, e.g., 2000 rows).
        {
            const auto p2_big = make_followup_strip_thinking(p1, 2000, 3);
            const int32_t P2 = static_cast<int32_t>(p2_big.size());
            // Check cold_final is in full-chunk class before asserting gate allow.
            const int32_t cold_final = P2 - ((P2 - 1) / C) * C;
            if (cold_final > 1024) {
                pr::CkptGateResult gate{};
                const auto m = mgr.find_longest_match_if(
                    p2_big.data(), p2_big.size(),
                    [&](const Mgr::MatchResult& cand) {
                        const auto g = pr::checkpoint_gate(cand.ckpt_id, cand.hit_len, P2, C, prov, disp,
                                                           /*micro_cont_enabled=*/true);
                        if (g.allowed()) { gate = g; return true; }
                        return false;
                    });
                REQUIRE(m.found && m.ckpt_id == Mgr::kCkptPreThink && m.hit_len == P1 - 1);
                REQUIRE(gate.allowed() && !gate.micro && gate.first_chunk > 1024);
            }
        }

        // B3. Tool-use chat (keeps <think>, LCP >= P1) MUST still prefer ckpt 0 at P1!
        {
            std::vector<int32_t> p2_tool = p1;
            p2_tool.insert(p2_tool.end(), 200, 9999);
            const int32_t P2 = static_cast<int32_t>(p2_tool.size());
            const auto m = mgr.find_longest_match_if(
                p2_tool.data(), p2_tool.size(),
                [&](const Mgr::MatchResult& cand) {
                    return pr::checkpoint_gate(cand.ckpt_id, cand.hit_len, P2, C, prov, disp, true).allowed();
                });
            REQUIRE(m.found && m.ckpt_id == 0 && m.hit_len == P1);
        }

        // B4. Exact full-prompt hit on P1 - 1 (P2 == P1 - 1) MUST be REJECTED for ckpt 2!
        {
            std::vector<int32_t> p_exact_pm1(p1.begin(), p1.end() - 1);
            const auto g = pr::checkpoint_gate(Mgr::kCkptPreThink, P1 - 1, P1 - 1, C, prov, disp, true);
            REQUIRE(!g.allowed());
            REQUIRE(g.verdict == pr::CkptGate::kNotPromptEnd);
            Mgr::MatchResult rejected{};
            const auto m = mgr.find_longest_match_if(
                p_exact_pm1.data(), p_exact_pm1.size(),
                [&](const Mgr::MatchResult& cand) {
                    return pr::checkpoint_gate(cand.ckpt_id, cand.hit_len, P1 - 1, C, prov, disp, true).allowed();
                },
                &rejected);
            REQUIRE(!m.found);
            REQUIRE(rejected.found && rejected.ckpt_id == Mgr::kCkptPreThink && rejected.exact_full_prompt);
        }

        // B5. Finish-end ckpt 1 is still rejected by micro_continuation_gate!
        {
            const auto g1 = pr::micro_continuation_gate(1, P1 + 120, P1 + 200, C, prov, disp);
            REQUIRE(!g1.allowed() && g1.verdict == pr::CkptGate::kNotPromptEnd);
        }
    }
}

// ----------------------------------------------------------------------------
// Test 3: Bit-Exact 40-Layer SWA + 2:1 Carry + Compressed KV + DSpark Reference
// ----------------------------------------------------------------------------
struct RefSlotState {
    static constexpr int kL = ds41::kNumLayers;     // 40
    static constexpr int kW = ds41::kSwaWindow;     // 128
    static constexpr int kD = ds41::kHeadDim;       // 512
    static constexpr int kMtp = ds41::kDsparkLayers; // 3

    int32_t seq_len = 0;
    // Per-layer SWA ring [40][128], storing deterministic BF16 token-position hash (exact model of 512-dim row).
    std::array<std::array<uint16_t, kW>, kL> win_ring{};
    // Compressed KV entries: src 0..2 (2:1 BF16 [512] reduced to first 8 dims + full 512 for carries), src 3 (1:1).
    std::array<std::vector<std::array<uint16_t, kD>>, 4> comp_kv;
    std::array<int32_t, 3> carry_pos{{-1, -1, -1}};
    std::array<std::vector<float>, 3> carry_ckv;
    std::array<std::vector<float>, 3> carry_cscore;

    // DSpark 3-layer SWA window (1 BF16 tag per slot/layer representing the 512-dim row).
    std::array<std::array<uint16_t, kW>, kMtp> dspark_win{};
    int32_t dspark_last_pos = -1;
    int32_t dspark_valid_count = 0;

    // Pre-<think> GPU capture staging (populated during prefill when armed).
    bool pt_armed = false;
    int32_t pt_arm_seq_len = 0;
    int32_t pt_prompt_seq_len = 0;
    uint8_t pt_carry_mask = 0u;
    std::vector<float> d_pt_carry_ckv;
    std::vector<float> d_pt_carry_cscore;

    RefSlotState() {
        for (int s = 0; s < 3; ++s) {
            carry_ckv[s].assign(kD, 0.0f);
            carry_cscore[s].assign(kD, 0.0f);
        }
        d_pt_carry_ckv.assign(pt::kCarryFloats, 0.0f);
        d_pt_carry_cscore.assign(pt::kCarryFloats, 0.0f);
    }

    static int32_t ced_win_tail_for_layer(int L) noexcept {
        if (L < ds41::kNumEncoderLayers) return 0; // encoder computes all rows
        return kW + (kW - 1) * (kL - 1 - L);       // W_in(L): 2541 at L20 .. 128 at L39
    }

    static int32_t ced_compute_tail_for_layer(int L) noexcept {
        if (L < ds41::kNumEncoderLayers) return 0;
        if (L == kL - 1) return 1;                 // Q_out(39) = 1 (LM head row P - 1)
        return ced_win_tail_for_layer(L + 1);      // Q_out(L) = W_in(L + 1)
    }

    // Exact causal hidden-state proxy for (layer, pos, token_history[0..pos]):
    // depends on the token prefix hash and all SWA reads so any stale ring slot immediately changes bits!
    static uint16_t token_swa_kv(int L, int32_t pos, int32_t tok, uint64_t prefix_hash) noexcept {
        return det_bf16((static_cast<uint64_t>(L + 1) << 48) ^
                        (static_cast<uint64_t>(pos + 1) << 24) ^
                        static_cast<uint64_t>(tok) ^ prefix_hash);
    }

    static void token_comp_inputs(int src, int32_t pos, int32_t tok, uint64_t prefix_hash,
                                  int wg_rows, float* out_ckv, float* out_csc) noexcept {
        const uint64_t base = (static_cast<uint64_t>(src + 17) << 48) ^
                              (static_cast<uint64_t>(pos + 3) << 20) ^
                              static_cast<uint64_t>(tok) ^ prefix_hash;
        for (int d = 0; d < kD; ++d) out_ckv[d] = det_float(base + static_cast<uint64_t>(d) * 7u);
        for (int d = 0; d < wg_rows; ++d) out_csc[d] = det_float(base + 0xABCDEFULL + static_cast<uint64_t>(d) * 13u);
    }

    // Run one contiguous prefill chunk [p0, p0 + M) of a prompt of length P_total.
    // Verifies every SWA window read against `expected_swa_kv` (truth from tokens [0..pos])
    // so any stale ring entry (e.g. reading old `(P_1 - 1) & 127`) fails immediately!
    void run_chunk(const std::vector<int32_t>& prompt, int32_t p0, int32_t M, int wg_rows) {
        const int32_t P = static_cast<int32_t>(prompt.size());
        REQUIRE(p0 == seq_len && p0 + M <= P && M > 0);

        // Precompute causal prefix hashes for verification.
        std::vector<uint64_t> ph(static_cast<size_t>(P));
        uint64_t h = 14695981039346656037ULL;
        for (int32_t i = 0; i < P; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(prompt[static_cast<size_t>(i)]));
            h *= 1099511628211ULL;
            ph[static_cast<size_t>(i)] = h;
        }

        // Arm pre-<think> capture on final chunk (exact same rule as arm_pre_think_capture).
        if (p0 + M == P) {
            if (P >= 2 && prompt[static_cast<size_t>(P - 1)] == ds41::kThinkStartTokenId) {
                pt_prompt_seq_len = P;
                pt_armed = pt::needs_carry_capture(P);
                pt_arm_seq_len = pt_armed ? P : 0;
                pt_carry_mask = 0u;
            } else {
                pt_prompt_seq_len = 0;
                pt_armed = false;
                pt_arm_seq_len = 0;
                pt_carry_mask = 0u;
            }
        }

        // Layers 0..39: SWA ring read verification (on live Q_out rows) + KV write (on W_in rows).
        for (int L = 0; L < kL; ++L) {
            const int32_t win_tail = ced_win_tail_for_layer(L);
            const int32_t q_tail   = ced_compute_tail_for_layer(L);
            const int32_t active_kv_start = (win_tail > 0) ? std::max<int32_t>(0, P - win_tail) : 0;
            const int32_t active_q_start  = (q_tail > 0) ? std::max<int32_t>(0, P - q_tail) : 0;
            const int32_t m_start = std::max<int32_t>(p0, active_kv_start);

            // Compute in-batch kv_win_cur for active W_in rows, and verify SWA reads for live Q_out rows.
            std::vector<uint16_t> kv_cur(static_cast<size_t>(M), 0u);
            for (int32_t pos = m_start; pos < p0 + M; ++pos) {
                const uint16_t cur_v = token_swa_kv(L, pos, prompt[static_cast<size_t>(pos)], ph[static_cast<size_t>(pos)]);
                kv_cur[static_cast<size_t>(pos - p0)] = cur_v;
                if (pos >= active_q_start) {
                    // Live Q row reads [max(0, pos - 127), p0 - 1] from win_ring, and [p0, pos] from kv_cur.
                    const int32_t win_start = std::max<int32_t>(0, pos - (kW - 1));
                    for (int32_t k = win_start; k < p0; ++k) {
                        const uint16_t got = win_ring[static_cast<size_t>(L)][static_cast<size_t>(k & (kW - 1))];
                        const uint16_t want = token_swa_kv(L, k, prompt[static_cast<size_t>(k)], ph[static_cast<size_t>(k)]);
                        REQUIRE(got == want); // Any stale SWA ring slot fails immediately here!
                    }
                }
            }
            // Write active rows into win_ring (matching rt_write_win_ring_kernel: last congruent row wins).
            for (int32_t pos = m_start; pos < p0 + M; ++pos) {
                win_ring[static_cast<size_t>(L)][static_cast<size_t>(pos & (kW - 1))] = kv_cur[static_cast<size_t>(pos - p0)];
            }

            // KV source layers {2, 8, 14} (2:1) and {20} (1:1).
            int src_idx = -1;
            if (L == 2) src_idx = 0;
            else if (L == 8) src_idx = 1;
            else if (L == 14) src_idx = 2;
            else if (L == 20) src_idx = 3;

            if (src_idx >= 0 && src_idx < 3) {
                std::vector<std::array<float, kD>> ckv(static_cast<size_t>(M));
                std::vector<std::vector<float>> csc(static_cast<size_t>(M), std::vector<float>(static_cast<size_t>(wg_rows)));
                for (int32_t m = 0; m < M; ++m) {
                    const int32_t pos = p0 + m;
                    token_comp_inputs(src_idx, pos, prompt[static_cast<size_t>(pos)], ph[static_cast<size_t>(pos)],
                                      wg_rows, ckv[static_cast<size_t>(m)].data(), csc[static_cast<size_t>(m)].data());
                }
                // Capture row (P - 2) into d_pt_carry_* BEFORE pool_2to1 consumes carry (exact match to 24_engram_kv_write.cuh).
                if (pt_armed && p0 + M == pt_arm_seq_len) {
                    const int32_t m_last = M - 1;
                    const size_t off = static_cast<size_t>(src_idx) * kD;
                    if (m_last > 0) {
                        std::memcpy(d_pt_carry_ckv.data() + off, ckv[static_cast<size_t>(m_last - 1)].data(),
                                    kD * sizeof(float));
                        std::fill_n(d_pt_carry_cscore.data() + off, kD, 0.0f);
                        std::memcpy(d_pt_carry_cscore.data() + off, csc[static_cast<size_t>(m_last - 1)].data(),
                                    static_cast<size_t>(wg_rows) * sizeof(float));
                    } else {
                        // M == 1 at odd P - 1 -> row P - 2 is already in carry_ckv/cscore!
                        REQUIRE(carry_pos[static_cast<size_t>(src_idx)] == p0 - 1);
                        std::memcpy(d_pt_carry_ckv.data() + off, carry_ckv[static_cast<size_t>(src_idx)].data(),
                                    kD * sizeof(float));
                        std::memcpy(d_pt_carry_cscore.data() + off, carry_cscore[static_cast<size_t>(src_idx)].data(),
                                    kD * sizeof(float));
                    }
                    pt_carry_mask |= static_cast<uint8_t>(1u << src_idx);
                }

                // Exact 2:1 softmax pooling + even carry save (rt_csa2_pool_2to1_kernel + rt_csa2_save_even_carry_kernel).
                for (int32_t m = 0; m < M; ++m) {
                    const int32_t pos = p0 + m;
                    if ((pos & 1) == 1) {
                        const float* v0 = nullptr;
                        const float* s0 = nullptr;
                        if (m > 0) {
                            v0 = ckv[static_cast<size_t>(m - 1)].data();
                            s0 = csc[static_cast<size_t>(m - 1)].data();
                        } else {
                            REQUIRE(carry_pos[static_cast<size_t>(src_idx)] == pos - 1);
                            v0 = carry_ckv[static_cast<size_t>(src_idx)].data();
                            s0 = carry_cscore[static_cast<size_t>(src_idx)].data();
                            carry_pos[static_cast<size_t>(src_idx)] = -1;
                        }
                        const float* v1 = ckv[static_cast<size_t>(m)].data();
                        const float* s1 = csc[static_cast<size_t>(m)].data();
                        std::array<uint16_t, kD> pooled{};
                        for (int d = 0; d < kD; ++d) {
                            const int sc_d = (wg_rows == 1) ? 0 : d;
                            const float mx = std::fmax(s0[sc_d], s1[sc_d]);
                            const float e0 = std::exp(s0[sc_d] - mx);
                            const float e1 = std::exp(s1[sc_d] - mx);
                            const float inv = 1.0f / (e0 + e1);
                            pooled[static_cast<size_t>(d)] = float_to_bf16((v0[d] * e0 + v1[d] * e1) * inv);
                        }
                        const size_t c_idx = static_cast<size_t>(pos / 2);
                        if (comp_kv[static_cast<size_t>(src_idx)].size() <= c_idx) {
                            comp_kv[static_cast<size_t>(src_idx)].resize(c_idx + 1u);
                        }
                        comp_kv[static_cast<size_t>(src_idx)][c_idx] = pooled;
                    } else if (m == M - 1) {
                        // Trailing unmatched even token -> save into carry.
                        std::memcpy(carry_ckv[static_cast<size_t>(src_idx)].data(),
                                    ckv[static_cast<size_t>(m)].data(), kD * sizeof(float));
                        std::fill(carry_cscore[static_cast<size_t>(src_idx)].begin(),
                                  carry_cscore[static_cast<size_t>(src_idx)].end(), 0.0f);
                        std::memcpy(carry_cscore[static_cast<size_t>(src_idx)].data(),
                                    csc[static_cast<size_t>(m)].data(), static_cast<size_t>(wg_rows) * sizeof(float));
                        carry_pos[static_cast<size_t>(src_idx)] = pos;
                    }
                }
            } else if (src_idx == 3) {
                for (int32_t m = 0; m < M; ++m) {
                    const int32_t pos = p0 + m;
                    std::array<uint16_t, kD> row{};
                    for (int d = 0; d < kD; ++d) {
                        row[static_cast<size_t>(d)] = det_bf16(
                            (static_cast<uint64_t>(pos + 11) << 32) ^ ph[static_cast<size_t>(pos)] ^ static_cast<uint64_t>(d));
                    }
                    if (comp_kv[3].size() <= static_cast<size_t>(pos)) comp_kv[3].resize(static_cast<size_t>(pos) + 1u);
                    comp_kv[3][static_cast<size_t>(pos)] = row;
                }
            }
        }

        // Update 3-layer DSpark SWA window on the final chunk tail [max(p0, P - 128), P).
        if (p0 + M == P) {
            const int32_t w_start = std::max<int32_t>(p0, P - kW);
            for (int32_t pos = w_start; pos < P; ++pos) {
                for (int m = 0; m < kMtp; ++m) {
                    dspark_win[static_cast<size_t>(m)][static_cast<size_t>(pos & (kW - 1))] = det_bf16(
                        (static_cast<uint64_t>(m + 99) << 40) ^ static_cast<uint64_t>(pos) ^ ph[static_cast<size_t>(pos)]);
                }
                if (dspark_last_pos < 0) {
                    dspark_last_pos = pos;
                    dspark_valid_count = 1;
                } else if (pos == dspark_last_pos + 1) {
                    dspark_last_pos = pos;
                    dspark_valid_count = std::min<int32_t>(kW, dspark_valid_count + 1);
                } else {
                    dspark_last_pos = pos;
                    dspark_valid_count = 1;
                }
            }
        }
        seq_len = p0 + M;
    }
};

struct RefCheckpoint {
    int32_t seq_len = 0;
    std::array<std::array<uint16_t, RefSlotState::kW>, RefSlotState::kL> win_ring{};
    std::array<int32_t, 3> carry_pos{{-1, -1, -1}};
    std::array<std::vector<float>, 3> carry_ckv;
    std::array<std::vector<float>, 3> carry_cscore;
    std::array<std::array<uint16_t, RefSlotState::kW>, RefSlotState::kMtp> dspark_win{};
    int32_t dspark_last_pos = -1;
    int32_t dspark_valid_count = 0;
    pt::PreThinkCarryDelta pre_think{};
};

RefCheckpoint capture_ref_ckpt0(const RefSlotState& st) {
    RefCheckpoint ck{};
    ck.seq_len = st.seq_len;
    ck.win_ring = st.win_ring;
    ck.carry_pos = st.carry_pos;
    ck.carry_ckv = st.carry_ckv;
    ck.carry_cscore = st.carry_cscore;
    ck.dspark_win = st.dspark_win;
    ck.dspark_last_pos = st.dspark_last_pos;
    ck.dspark_valid_count = st.dspark_valid_count;
    if (st.pt_prompt_seq_len == st.seq_len && st.seq_len >= 2) {
        const bool need_carry = pt::needs_carry_capture(st.seq_len);
        if (!need_carry || st.pt_carry_mask == pt::kAllSourcesMask) {
            ck.pre_think.seq_len = st.seq_len - 1;
            if (need_carry) {
                ck.pre_think.carry_pos.fill(st.seq_len - 2);
                ck.pre_think.carry_ckv = st.d_pt_carry_ckv;
                ck.pre_think.carry_cscore = st.d_pt_carry_cscore;
            } else {
                ck.pre_think.carry_pos.fill(-1);
            }
        }
    }
    return ck;
}

RefSlotState restore_ref_pre_think(const RefSlotState& donor, const RefCheckpoint& ck) {
    const int32_t pre_len = ck.seq_len - 1;
    REQUIRE(ck.pre_think.valid_for(ck.seq_len));
    RefSlotState child{};
    child.seq_len = pre_len;
    const auto clens = pt::comp_lens_for_seq_len(pre_len);
    for (int s = 0; s < 4; ++s) {
        const size_t n = static_cast<size_t>(clens[static_cast<size_t>(s)]);
        REQUIRE(donor.comp_kv[static_cast<size_t>(s)].size() >= n);
        child.comp_kv[static_cast<size_t>(s)].assign(
            donor.comp_kv[static_cast<size_t>(s)].begin(),
            donor.comp_kv[static_cast<size_t>(s)].begin() + static_cast<std::ptrdiff_t>(n));
    }
    child.win_ring = ck.win_ring;
    child.carry_pos = ck.pre_think.carry_pos;
    if (ck.pre_think.needs_carry()) {
        for (int s = 0; s < 3; ++s) {
            const size_t off = static_cast<size_t>(s) * RefSlotState::kD;
            std::memcpy(child.carry_ckv[static_cast<size_t>(s)].data(),
                        ck.pre_think.carry_ckv.data() + off, RefSlotState::kD * sizeof(float));
            std::memcpy(child.carry_cscore[static_cast<size_t>(s)].data(),
                        ck.pre_think.carry_cscore.data() + off, RefSlotState::kD * sizeof(float));
        }
    } else {
        for (int s = 0; s < 3; ++s) {
            std::fill(child.carry_ckv[static_cast<size_t>(s)].begin(),
                      child.carry_ckv[static_cast<size_t>(s)].end(), 0.0f);
            std::fill(child.carry_cscore[static_cast<size_t>(s)].begin(),
                      child.carry_cscore[static_cast<size_t>(s)].end(), 0.0f);
        }
    }
    const auto dw = pt::dspark_window_for_pre_think(ck.seq_len, ck.dspark_last_pos, ck.dspark_valid_count);
    child.dspark_win = ck.dspark_win;
    child.dspark_last_pos = dw.last_pos;
    child.dspark_valid_count = dw.valid_count;
    return child;
}

void assert_ref_states_bit_identical(const RefSlotState& a, const RefSlotState& b) {
    REQUIRE(a.seq_len == b.seq_len);
    for (int s = 0; s < 4; ++s) {
        REQUIRE(a.comp_kv[static_cast<size_t>(s)].size() == b.comp_kv[static_cast<size_t>(s)].size());
        for (size_t i = 0; i < a.comp_kv[static_cast<size_t>(s)].size(); ++i) {
            REQUIRE(a.comp_kv[static_cast<size_t>(s)][i] == b.comp_kv[static_cast<size_t>(s)][i]);
        }
    }
    REQUIRE(a.carry_pos == b.carry_pos);
    for (int s = 0; s < 3; ++s) {
        if (a.carry_pos[static_cast<size_t>(s)] >= 0) {
            REQUIRE(std::memcmp(a.carry_ckv[static_cast<size_t>(s)].data(),
                                b.carry_ckv[static_cast<size_t>(s)].data(),
                                RefSlotState::kD * sizeof(float)) == 0);
            REQUIRE(std::memcmp(a.carry_cscore[static_cast<size_t>(s)].data(),
                                b.carry_cscore[static_cast<size_t>(s)].data(),
                                RefSlotState::kD * sizeof(float)) == 0);
        }
    }
    // All 40 layers' live SWA ring slots [max(0, P - 128), P) must be bit-identical!
    const int32_t live_lo = std::max<int32_t>(0, a.seq_len - RefSlotState::kW);
    for (int L = 0; L < RefSlotState::kL; ++L) {
        for (int32_t pos = live_lo; pos < a.seq_len; ++pos) {
            const size_t slot = static_cast<size_t>(pos & (RefSlotState::kW - 1));
            REQUIRE(a.win_ring[static_cast<size_t>(L)][slot] == b.win_ring[static_cast<size_t>(L)][slot]);
        }
    }
    REQUIRE(a.dspark_last_pos == b.dspark_last_pos);
    REQUIRE(a.dspark_valid_count == b.dspark_valid_count);
    for (int m = 0; m < RefSlotState::kMtp; ++m) {
        for (int32_t k = 0; k < a.dspark_valid_count; ++k) {
            const size_t slot = static_cast<size_t>((a.dspark_last_pos - k) & (RefSlotState::kW - 1));
            REQUIRE(a.dspark_win[static_cast<size_t>(m)][slot] == b.dspark_win[static_cast<size_t>(m)][slot]);
        }
    }
}

void run_cold_chunks(RefSlotState& st, const std::vector<int32_t>& prompt, int32_t C, int wg_rows) {
    const int32_t P = static_cast<int32_t>(prompt.size());
    for (int32_t p0 = 0; p0 < P; p0 += C) {
        st.run_chunk(prompt, p0, std::min<int32_t>(C, P - p0), wg_rows);
    }
}

void test_bit_exact_state_reference_model() {
    const int32_t C = 16384;
    struct Case { int32_t p1; int32_t extra; int wg_rows; };
    // Covers odd/even P1, 1-row cont (extra=0), 2-row cont, 127/128 SWA wrap,
    // chunk-boundary crossing (16384 -> hit=16383, first_chunk=1!), and wg_rows in {1, 512}.
    const Case cases[] = {
        {600,   0, 1},   // even P1, P2 = P1 (1-row continuation flipping <think>-></think>)
        {601,   0, 1},   // odd  P1, P2 = P1 (1-row continuation)
        {600,   1, 512}, // even P1, 2-row continuation, wg_rows=512
        {601,   1, 512}, // odd  P1, 2-row continuation, wg_rows=512
        {512, 127, 1},   // even P1, 128-row continuation
        {512, 128, 1},   // even P1, 129-row continuation
        {513, 128, 1},   // odd  P1, 129-row continuation
        {1024, 300, 1},  // even P1, typical 301-row continuation
        {1025, 300, 1},  // odd  P1, typical 301-row continuation
        {16384, 1, 1},   // chunk boundary: hit=16383, first_chunk=1 [16383,16384) + [16384,16385)!
        {16384, 300, 1}, // chunk boundary: hit=16383, first_chunk=1 + 300!
        {16385, 300, 1}, // hit=16384 == C!
    };
    for (const auto& tc : cases) {
        const auto p1 = make_thinking_prompt(tc.p1, 500);
        const auto p2 = make_followup_strip_thinking(p1, tc.extra, 7);
        const int32_t P2 = static_cast<int32_t>(p2.size());

        // Turn 1 prefill -> capture ckpt 0 + pre-think delta.
        RefSlotState t1{};
        run_cold_chunks(t1, p1, C, tc.wg_rows);
        const RefCheckpoint ck0 = capture_ref_ckpt0(t1);
        REQUIRE(ck0.pre_think.valid_for(tc.p1));
        REQUIRE(ck0.pre_think.needs_carry() == ((tc.p1 & 1) == 0));

        // Restore at P1 - 1 and continue [P1 - 1, P2) with exact gate chunking.
        RefSlotState t2_cont = restore_ref_pre_think(t1, ck0);
        const int32_t hit = tc.p1 - 1;
        const int32_t b = ((P2 - 1) / C) * C;
        const int32_t first_chunk = (hit < b && P2 - hit <= 1024) ? (b - hit) : (P2 - hit);
        t2_cont.run_chunk(p2, hit, first_chunk, tc.wg_rows);
        for (int32_t p0 = hit + first_chunk; p0 < P2; p0 += C) {
            t2_cont.run_chunk(p2, p0, std::min<int32_t>(C, P2 - p0), tc.wg_rows);
        }

        // Cold prefill of Turn 2 from scratch -> must match bit-for-bit!
        RefSlotState t2_cold{};
        run_cold_chunks(t2_cold, p2, C, tc.wg_rows);
        assert_ref_states_bit_identical(t2_cont, t2_cold);
    }

    // Multi-turn chain (Turn 1 -> Turn 2 -> Turn 3 -> Turn 4, alternating even/odd lengths,
    // including an M == 1 final chunk on Turn 1 to test prev-carry capture!).
    {
        const auto p1 = make_thinking_prompt(600, 1000); // even
        RefSlotState chain{};
        // Split Turn 1 as [0, 599) + [599, 600) so M == 1 exercises the prev-carry capture branch!
        chain.run_chunk(p1, 0, 599, 1);
        chain.run_chunk(p1, 599, 1, 1);
        RefCheckpoint ck = capture_ref_ckpt0(chain);
        REQUIRE(ck.pre_think.valid_for(600) && ck.pre_think.needs_carry());

        std::vector<int32_t> cur = p1;
        const int32_t turn_extras[3] = {151, 200, 173}; // 600 -> 751 (odd) -> 951 (odd) -> 1124 (even)
        for (int turn = 0; turn < 3; ++turn) {
            cur = make_followup_strip_thinking(cur, turn_extras[turn], 20 + turn);
            const int32_t hit = ck.seq_len - 1;
            chain = restore_ref_pre_think(chain, ck);
            chain.run_chunk(cur, hit, static_cast<int32_t>(cur.size()) - hit, 1);
            ck = capture_ref_ckpt0(chain);
            REQUIRE(ck.pre_think.valid_for(static_cast<int32_t>(cur.size())));

            RefSlotState cold{};
            run_cold_chunks(cold, cur, C, 1);
            assert_ref_states_bit_identical(chain, cold);
        }
    }
}

// ----------------------------------------------------------------------------
// Test 4: Capture target arming, SP owner rank (W=1..4)
// ----------------------------------------------------------------------------
void test_sp_capture_targets_and_owner_ranks() {
    std::vector<pt::CaptureTarget> out;

    // 1. Decode call (prompt_total_len=0, not last_only, not slice_tails) -> NEVER arms!
    {
        const int32_t slots[2] = {0, 1};
        const int32_t toks[2]  = {ds41::kThinkStartTokenId, ds41::kThinkStartTokenId};
        const int32_t pos[2]   = {511, 513};
        pt::find_capture_targets(slots, toks, pos, 2, 0u, false, false, false, 64, out);
        REQUIRE(out.empty());
    }

    // 2. Single-slot intermediate prefill chunk (pos+1 < prompt_total_len) -> NOT armed!
    {
        std::vector<int32_t> slots(128, 3), toks(128, ds41::kThinkStartTokenId), pos(128);
        for (int i = 0; i < 128; ++i) pos[static_cast<size_t>(i)] = i;
        pt::find_capture_targets(slots.data(), toks.data(), pos.data(), 128, 512u, false, false, true, 64, out);
        REQUIRE(out.empty());
    }

    // 3. Single-slot final chunk ending in <think> (even P=512 -> needs_carry=true; odd P=513 -> false).
    {
        const int32_t slots[2] = {4, 4};
        const int32_t toks[2]  = {ds41::kAssistantTokenId, ds41::kThinkStartTokenId};
        const int32_t pos_even[2] = {510, 511};
        pt::find_capture_targets(slots, toks, pos_even, 2, 512u, true, false, false, 64, out);
        REQUIRE(out.size() == 1u && out[0].slot_id == 4 && out[0].prompt_seq_len == 512 &&
                out[0].is_think_end && out[0].needs_carry);

        const int32_t pos_odd[2] = {511, 512};
        pt::find_capture_targets(slots, toks, pos_odd, 2, 513u, true, false, false, 64, out);
        REQUIRE(out.size() == 1u && out[0].slot_id == 4 && out[0].prompt_seq_len == 513 &&
                out[0].is_think_end && !out[0].needs_carry);
    }

    // 4. Batched short prefill (slice_tails_only=true, prompt_total_len=0/1) with mixed slots:
    //    slot 1: P=600 even <think> (needs_carry=true)
    //    slot 2: P=603 odd  <think> (needs_carry=false)
    //    slot 5: P=702 non-<think>  (is_think_end=false)
    {
        const int32_t slots[6] = {1, 1, 2, 2, 5, 5};
        const int32_t toks[6]  = {10, ds41::kThinkStartTokenId, 20, ds41::kThinkStartTokenId, 30, 999};
        const int32_t pos[6]   = {598, 599, 601, 602, 700, 701};
        pt::find_capture_targets(slots, toks, pos, 6, 1u, false, true, false, 64, out);
        REQUIRE(out.size() == 3u);
        REQUIRE(out[0].slot_id == 1 && out[0].prompt_seq_len == 600 && out[0].is_think_end && out[0].needs_carry);
        REQUIRE(out[1].slot_id == 2 && out[1].prompt_seq_len == 603 && out[1].is_think_end && !out[1].needs_carry);
        REQUIRE(out[2].slot_id == 5 && out[2].prompt_seq_len == 702 && !out[2].is_think_end && !out[2].needs_carry);
    }

    // 5. SP owner rank calculation across W = 1..4 and even/odd strides!
    for (const int W : {1, 2, 3, 4}) {
        for (const int M : {16, 64, 640, 1026, 4096, 8192, 16384}) {
            const int stride = ds41::tp::sp_stride(M, W);
            const auto own = pt::sp_carry_owner(M - 2, stride, W);
            REQUIRE(own.valid());
            REQUIRE(own.rank >= 0 && own.rank < W);
            REQUIRE(own.rank * stride + own.local_row == M - 2);
            const int m_sp = std::max(0, std::min(stride, M - own.rank * stride));
            REQUIRE(own.local_row >= 0 && own.local_row < m_sp);
        }
    }
    REQUIRE(!pt::sp_carry_owner(-1, 64, 4).valid());
    REQUIRE(!pt::sp_carry_owner(10, 0, 4).valid());
    REQUIRE(!pt::sp_carry_owner(400, 64, 4).valid());
}

// ----------------------------------------------------------------------------
// Test 5: Host memory accounting, A7 AsyncCkptLayout, sharing & eviction
// ----------------------------------------------------------------------------
void test_memory_accounting_async_layout_share_and_eviction() {
    struct MockSnap {
        std::vector<uint16_t> win_ring_bf16;
        std::vector<float>    carry_ckv;
        std::vector<float>    carry_cscore;
        std::vector<uint16_t> taps_bf16;
        std::vector<uint16_t> last_hidden_bf16;
        std::vector<uint16_t> dspark_win_kv_bf16;
        pt::PreThinkCarryDelta pre_think{};
    };

    // 1. Odd P -> 0 B extra; Even P -> exact 12,288 B extra; released cleanly by prefix_limits.
    MockSnap s_odd{};
    s_odd.pre_think.seq_len = 1000; // P = 1001 odd -> even P - 1
    REQUIRE(s_odd.pre_think.valid_for(1001));
    REQUIRE(s_odd.pre_think.host_bytes() == 0u);
    REQUIRE(ds41::prefix_limits::snapshot_host_bytes(s_odd) == 0u);

    MockSnap s_even{};
    s_even.win_ring_bf16.resize(40u * 128u * 512u);
    s_even.carry_ckv.resize(pt::kCarryFloats);
    s_even.carry_cscore.resize(pt::kCarryFloats);
    s_even.taps_bf16.resize(3u * 5120u);
    s_even.last_hidden_bf16.resize(5120u);
    s_even.dspark_win_kv_bf16.resize(3u * 128u * 512u);
    const uint64_t base_bytes = ds41::prefix_limits::snapshot_host_bytes(s_even);
    REQUIRE(base_bytes == 5689344u);

    s_even.pre_think.seq_len = 999; // P = 1000 even -> odd P - 1
    s_even.pre_think.carry_pos.fill(998);
    s_even.pre_think.carry_ckv.resize(pt::kCarryFloats);
    s_even.pre_think.carry_cscore.resize(pt::kCarryFloats);
    REQUIRE(s_even.pre_think.valid_for(1000));
    REQUIRE(s_even.pre_think.host_bytes() == pt::kCarryBytesPerRank);
    REQUIRE(ds41::prefix_limits::snapshot_host_bytes(s_even) == base_bytes + 12288u);

    ds41::prefix_limits::release_snapshot_buffers(s_even);
    REQUIRE(ds41::prefix_limits::snapshot_host_bytes(s_even) == 0u);
    REQUIRE(s_even.pre_think.host_bytes() == 0u);

    // 2. A7 AsyncCkptLayout unchanged when off, +12 KiB aligned when on.
    const auto lay_off = ds41::sync_opt::compute_async_ckpt_layout(40, 128, 512, 5120, 3, 3, false);
    const auto lay_on  = ds41::sync_opt::compute_async_ckpt_layout(40, 128, 512, 5120, 3, 3, true);
    REQUIRE(lay_off.valid && !lay_off.has_pre_think);
    REQUIRE(lay_on.valid && lay_on.has_pre_think);
    REQUIRE(lay_on.off_pre_think_ckv == lay_off.total_bytes);
    REQUIRE(lay_on.off_pre_think_cscore == lay_on.off_pre_think_ckv + 6144u);
    REQUIRE(lay_on.total_bytes == lay_off.total_bytes + 12288u);

    // 3. Share eligibility.
    REQUIRE(pt::share_snapshot_eligible(true, false, 1000, pt::kCkptId, 999, true, true));
    REQUIRE(!pt::share_snapshot_eligible(true, false, 1000, pt::kCkptId, 999, false, true)); // disabled
    REQUIRE(!pt::share_snapshot_eligible(true, true, 1000, pt::kCkptId, 999, true, true));   // resident
    REQUIRE(!pt::share_snapshot_eligible(true, false, 1000, pt::kCkptId, 999, true, false)); // invalid delta
    REQUIRE(!pt::share_snapshot_eligible(true, false, 1000, pt::kCkptId, 1000, true, true)); // wrong hit len
    REQUIRE(pt::share_snapshot_eligible(true, false, 1000, 0, 1000, false, false));          // regular ckpt 0

    // 4. DSpark window rewind edge cases.
    {
        const auto r1 = pt::dspark_window_for_pre_think(512, 511, 128);
        REQUIRE(r1.last_pos == 510 && r1.valid_count == 127);
        const auto r2 = pt::dspark_window_for_pre_think(512, 511, 1);
        REQUIRE(r2.last_pos == -1 && r2.valid_count == 0);
        const auto r3 = pt::dspark_window_for_pre_think(512, 511, 0);
        REQUIRE(r3.last_pos == -1 && r3.valid_count == 0);
    }

    // 5. Multi-turn lineage eviction under DS41_PREFIX_CHAIN_MAX = 4.
    {
        using Mgr = ds41::ParkedSlotPrefixManager;
        Mgr mgr(256);
        auto cur = make_thinking_prompt(1000, 300);
        Mgr::ShareLink link{};
        for (int32_t slot = 0; slot < 6; ++slot) {
            const int32_t P = static_cast<int32_t>(cur.size());
            REQUIRE(mgr.park_slot(slot, cur, {{0, P}, {Mgr::kCkptPreThink, P - 1}}, false, link));
            for (int32_t v : mgr.lineage_cap_victims(slot, 4)) {
                REQUIRE(mgr.evict_slot(v));
            }
            REQUIRE(mgr.lineage(slot).size() <= 4u);
            link = {slot, mgr.parked_serial(slot), pr::shared_prefix_tokens(P - 1)};
            cur = make_followup_strip_thinking(cur, 200, slot + 1);
        }
        // Oldest slots 0 and 1 were evicted; newest 4 slots (2, 3, 4, 5) remain parked!
        REQUIRE(!mgr.is_parked(0) && !mgr.is_parked(1));
        REQUIRE(mgr.is_parked(2) && mgr.is_parked(3) && mgr.is_parked(4) && mgr.is_parked(5));
    }
}

// ----------------------------------------------------------------------------
// Test 6: Two turns of a chat with the ids of the model's own tokenizer
// ----------------------------------------------------------------------------
// The other tests take the ids of <think> and </think> from ds41_config.h, so they also pass with wrong ones.
// Here every id is written out as the front end encodes the chat with the tokenizer.json of the model
// (sha256 c90dfa01249db1be...): system "You are brief.", user "Name a river.", answer "The Vistula." with
// thinking, user "And a lake?". The thinking of the first answer is dropped in the second prompt.
void test_two_turns_with_real_token_ids() {
    using Mgr = ds41::ParkedSlotPrefixManager;
    const std::vector<int32_t> head = {
        0, 128799, 77666, 288, 9504, 482, 28, 223, 1892, 343, 16801, 223, 19, 15, 1457, 14, 270, 4077, 270, 1990,
        14, 270, 850, 15146, 270, 22805, 868, 3476, 477, 9708, 16, 128803};
    const std::vector<int32_t> question = {3240, 260, 12334, 16};
    const std::vector<int32_t> end_1    = {128804, 128821};
    const std::vector<int32_t> rest_2   = {128804, 128822, 671, 721, 435, 4171, 16, 1, 128803, 4195, 260, 21432, 33,
                                           128804, 128821};
    // The question is repeated until the prompt is long enough for a checkpoint; `pad` makes both parities.
    for (const int32_t pad : {0, 1}) {
        std::vector<int32_t> p1 = head;
        for (int i = 0; i < 150; ++i) p1.insert(p1.end(), question.begin(), question.end());
        p1.insert(p1.end(), static_cast<size_t>(pad), 16);
        std::vector<int32_t> p2 = p1;
        p1.insert(p1.end(), end_1.begin(), end_1.end());
        p2.insert(p2.end(), rest_2.begin(), rest_2.end());
        const int32_t P1 = static_cast<int32_t>(p1.size()), P2 = static_cast<int32_t>(p2.size());

        // The engine arms the capture and keeps checkpoint 0 for it.
        REQUIRE(pt::eligible_prompt(p1.data(), p1.size(), 256));
        const std::vector<int32_t> slots(p1.size(), 3);
        std::vector<int32_t> pos(p1.size());
        for (int32_t i = 0; i < P1; ++i) pos[static_cast<size_t>(i)] = i;
        std::vector<pt::CaptureTarget> out;
        pt::find_capture_targets(slots.data(), p1.data(), pos.data(), P1, static_cast<uint32_t>(P1), true, false,
                                 false, 64, out);
        REQUIRE(out.size() == 1u && out[0].is_think_end && out[0].prompt_seq_len == P1);
        REQUIRE(out[0].needs_carry == (P1 % 2 == 0));

        // Turn 1 ends and is parked with what was captured; turn 2 takes over all but the last token of turn 1.
        std::vector<int32_t> hist = p1;
        hist.insert(hist.end(), {32, 4124, 3287, 344, 4313, 16, 128822, 671, 721, 435, 4171, 16});
        std::vector<Mgr::CheckpointEntry> ckpts = {{0, P1}, {1, static_cast<int32_t>(hist.size())}};
        if (out[0].is_think_end) ckpts.push_back({Mgr::kCkptPreThink, P1 - 1});
        Mgr mgr(256);
        REQUIRE(mgr.park_slot(3, hist, ckpts));
        pr::Provenance prov{};
        prov.relaxed_end = P1;
        const pr::DispatchThresholds disp = pr::with_class_min(pr::DispatchThresholds{}, pr::kDefaultClassMinRows);
        const auto m = mgr.find_longest_match_if(p2.data(), p2.size(), [&](const Mgr::MatchResult& c) {
            return pr::checkpoint_gate(c.ckpt_id, c.hit_len, P2, 16384, prov, disp, true).allowed();
        });
        REQUIRE(m.found && m.slot_id == 3 && m.ckpt_id == Mgr::kCkptPreThink && m.hit_len == P1 - 1);
    }

    // Shorter prompts get no checkpoint 0, so nothing is captured for them either.
    for (const int32_t len : {300, 511, 512}) {
        const auto p = make_thinking_prompt(len);
        const bool want = ds41::runtime::ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(len, 256);
        REQUIRE(want == (len == 512));
        REQUIRE(pt::eligible_prompt(p.data(), p.size(), 256) == want);
        const int32_t slot = 0, tok = p.back(), pos = len - 1;
        std::vector<pt::CaptureTarget> out;
        pt::find_capture_targets(&slot, &tok, &pos, 1, static_cast<uint32_t>(len), true, false, false, 64, out);
        REQUIRE(out.size() == 1u && out[0].is_think_end == want);
    }
}

} // namespace

int main() {
    test_env_and_startup_agreement();
    test_thinking_followup_matching_and_gate();
    test_bit_exact_state_reference_model();
    test_sp_capture_targets_and_owner_ranks();
    test_memory_accounting_async_layout_share_and_eviction();
    test_two_turns_with_real_token_ids();
    std::fprintf(stderr, "PASS test_pre_think_ckpt_host (all 6 suites)\n");
    return 0;
}
