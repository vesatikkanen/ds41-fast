// ============================================================================
// tests/test_p2_tail_absorb_host.cpp — Host + ASan/UBSan verification for
//   Flexible Final-Chunk Tail Absorption on Paired-32K Prefill
//   (C1 = 16,384 + r, r <= 256, r % 4 == 0 on TP4; zero new user env flags)
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "ds41_sched.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_tp_layout.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace p32k = ds41::paired_32k;
namespace pp   = ds41::pingpong;
namespace p24d = ds41::prefill_w1w3_p24d;
namespace wg   = ds41::w2_group;

namespace {

p32k::Paired32kPlanInput make_input(
    int32_t prompt_len,
    int32_t prefill_done,
    int32_t max_batch = p32k::kMaxChunk1Tokens,
    int32_t world = 4
) {
    p32k::Paired32kPlanInput in{};
    in.feature_enabled       = true;
    in.cluster_agreed_ready  = true;
    in.world_size            = world;
    in.sp_prefill_enabled    = true;
    in.max_prefill_chunk     = p32k::kFullChunkTokens;
    in.max_batch_tokens      = max_batch;
    in.resident_decoders     = 0;
    in.slice_active          = false;
    in.has_vision_chunk0     = false;
    in.has_vision_chunk1     = false;
    in.is_resume_first_chunk = false;
    in.prefill_done          = prefill_done;
    in.prompt_len            = prompt_len;
    in.first_chunk_planned   = std::min<int32_t>(
        p32k::kFullChunkTokens, std::max<int32_t>(0, prompt_len - prefill_done));
    in.pingpong_min_rows     = pp::kAutoPingPongMinTokens;
    in.hybrid_min_rows       = p32k::kMinSecondChunkTokens;
    in.ced_prefill_enabled   = true;
    in.cdfp16_enabled        = false;
    in.mode4_allowed         = true;
    in.batch_prefill_multi   = false;
    in.other_prefill_queued  = false;
    return in;
}

struct SimSummary {
    int32_t paired_forwards     = 0;
    int32_t standalone_forwards = 0;
    int32_t last_c1             = 0;
    int32_t last_tail_absorbed  = 0;
};

SimSummary simulate_prompt(int32_t prompt_len, int32_t max_batch = p32k::kMaxChunk1Tokens, int32_t world = 4) {
    SimSummary s{};
    int32_t done = 0;
    while (done < prompt_len) {
        const auto plan = p32k::plan_paired_32k(make_input(prompt_len, done, max_batch, world));
        if (plan.eligible) {
            ++s.paired_forwards;
            s.last_c1 = plan.chunk1_tokens;
            s.last_tail_absorbed = plan.tail_absorbed;
            assert(plan.chunk0_tokens == p32k::kFullChunkTokens);
            assert(plan.total_tokens == plan.chunk0_tokens + plan.chunk1_tokens);
            assert(plan.chunk1_is_final == (done + plan.total_tokens >= prompt_len));
            if (plan.tail_absorbed > 0) {
                assert(plan.chunk1_is_final);
                assert(done + plan.total_tokens == prompt_len);
            }
            done += plan.total_tokens;
        } else {
            const int32_t step = std::min<int32_t>(p32k::kFullChunkTokens, prompt_len - done);
            assert(step > 0);
            ++s.standalone_forwards;
            done += step;
        }
    }
    assert(done == prompt_len);
    return s;
}

void test_planner_exact_cases() {
    // 131,072 = 8 * 16,384: 4 paired forwards, 0 standalone, 0 absorbed.
    {
        const auto s = simulate_prompt(131072);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16384 && s.last_tail_absorbed == 0);
    }
    // 131,073 = 8 * 16,384 + 1: r=1 not divisible by 4 -> must NOT absorb!
    {
        const auto s = simulate_prompt(131073);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 1);
        assert(s.last_c1 == 16384 && s.last_tail_absorbed == 0);
    }
    // 131,124 = 8 * 16,384 + 52: absorbed into final pair -> 4 paired forwards, 0 standalone!
    {
        const auto s = simulate_prompt(131124);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16436 && s.last_tail_absorbed == 52);
    }
    // 131,128 = 8 * 16,384 + 56: absorbed -> 16,440.
    {
        const auto s = simulate_prompt(131128);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16440 && s.last_tail_absorbed == 56);
    }
    // 131,200 = 8 * 16,384 + 128: absorbed -> 16,512.
    {
        const auto s = simulate_prompt(131200);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16512 && s.last_tail_absorbed == 128);
    }
    // 131,328 = 8 * 16,384 + 256: exact max absorption -> 16,640 (total 33,024).
    {
        const auto s = simulate_prompt(131328);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16640 && s.last_tail_absorbed == 256);
    }
    // 131,329 = 8 * 16,384 + 257: MUST NOT over-absorb!
    {
        const auto s = simulate_prompt(131329);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 1);
        assert(s.last_c1 == 16384 && s.last_tail_absorbed == 0);
    }
    // 131,332 = 8 * 16,384 + 260 (multiple of 4, > 256): MUST NOT over-absorb!
    {
        const auto s = simulate_prompt(131332);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 1);
        assert(s.last_c1 == 16384 && s.last_tail_absorbed == 0);
    }
    // 32,768 + 52 = 32,820: single pair absorbs +52.
    {
        const auto s = simulate_prompt(32768 + 52);
        assert(s.paired_forwards == 1 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16436 && s.last_tail_absorbed == 52);
    }
    // 32,700: unchanged (c1 = 16,316).
    {
        const auto s = simulate_prompt(32700);
        assert(s.paired_forwards == 1 && s.standalone_forwards == 0);
        assert(s.last_c1 == 16316 && s.last_tail_absorbed == 0);
    }
    // 65,536 + 52: Pair 0 is exact 32,768, Pair 1 absorbs +52.
    {
        const auto p0 = p32k::plan_paired_32k(make_input(65536 + 52, 0));
        assert(p0.eligible && p0.chunk1_tokens == 16384 && p0.tail_absorbed == 0 && !p0.chunk1_is_final);
        const auto p1 = p32k::plan_paired_32k(make_input(65536 + 52, 32768));
        assert(p1.eligible && p1.chunk1_tokens == 16436 && p1.tail_absorbed == 52 && p1.chunk1_is_final);
    }
    // Vision in absorbed tail rejects pairing cleanly.
    {
        auto in = make_input(131124, 98304);
        in.has_vision_chunk1 = true;
        const auto p = p32k::plan_paired_32k(in);
        assert(!p.eligible && std::strcmp(p.reject_reason, "vision_chunk") == 0);
    }
    // Tight-RAM cluster (max_batch = 16384) NEVER absorbs.
    {
        const auto s = simulate_prompt(131124, p32k::kFullChunkTokens, 4);
        assert(s.paired_forwards == 4 && s.standalone_forwards == 1);
        assert(s.last_c1 == 16384 && s.last_tail_absorbed == 0);
    }
    // Non-TP4 worlds (W=1, 2, 3) NEVER absorb.
    for (int32_t w : {1, 2, 3}) {
        assert(p32k::tail_absorb_cap(p32k::kMaxChunk1Tokens, w) == 0);
        assert(p32k::max_chunk1_tokens(p32k::kMaxChunk1Tokens, w) == p32k::kFullChunkTokens);
    }
    {
        const auto s3 = simulate_prompt(131124, p32k::kMaxChunk1Tokens, 3);
        assert(s3.paired_forwards == 4 && s3.standalone_forwards == 1);
        assert(s3.last_c1 == 16384 && s3.last_tail_absorbed == 0);
    }
    // Exhaustive r in [1..300] sweep on TP4.
    for (int32_t r = 1; r <= 300; ++r) {
        const auto p = p32k::plan_paired_32k(make_input(131072 + r, 98304));
        assert(p.eligible);
        const bool expect_absorb = (r <= p32k::kMaxTailAbsorbTokens) && ((r % 4) == 0);
        if (expect_absorb) {
            assert(p.chunk1_tokens == 16384 + r);
            assert(p.tail_absorbed == r);
            assert(p.chunk1_is_final);
        } else {
            assert(p.chunk1_tokens == 16384);
            assert(p.tail_absorbed == 0);
            assert(!p.chunk1_is_final);
        }
    }
    std::printf("  [PASS] planner exact cases + exhaustive r=1..300 + W=1..4 sweep\n");
}

void test_kernel_geometry_and_alignment() {
    constexpr int32_t kWorkCapTp4 = 4096 * (ds41::kMoeInterPerRank / 96); // 24,576
    constexpr size_t  kMaxQBytes  = 12u * 1024u * 1024u;
    constexpr int32_t kMaxBatch   = p32k::kMaxChunk1Tokens; // 16,640

    for (int32_t r = 4; r <= p32k::kMaxTailAbsorbTokens; r += 4) {
        const int32_t m1 = p32k::kFullChunkTokens;
        const int32_t m2 = p32k::kFullChunkTokens + r;
        const int32_t m_pair = m1 + m2;

        // 1. Ping-pong Mode 4 selection pins Ma2 = 9,216 (Ma2_sp = 2,304) and puts tail in B2.
        pp::PingPongConfig cfg{};
        cfg.total_tokens = m2;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.runtime_checks_scratch = true;
        cfg.worst_rank_free_mib = 32768;
        const auto sel = pp::select_pingpong_mode(cfg);
        assert(sel.selected_mode == pp::PingPongMode::kHybrid16kW1W3);
        assert(sel.split.valid);
        assert(sel.split.a_tokens == 9216);
        assert(sel.split.b_tokens == 7168 + r);
        assert(sel.split.a_tokens % 128 == 0);
        assert(sel.split.b_tokens % 4 == 0);

        const int32_t ma2 = sel.split.a_tokens;
        const int32_t mb2 = sel.split.b_tokens;
        const int32_t ma2_sp = static_cast<int32_t>(ds41::tp::sp_stride(ma2, 4));
        const int32_t mb2_sp = static_cast<int32_t>(ds41::tp::sp_stride(mb2, 4));
        assert(ma2_sp == 2304);
        assert(mb2_sp == 1792 + r / 4);
        assert(ma2_sp + mb2_sp == static_cast<int32_t>(ds41::tp::sp_stride(m2, 4)));
        assert(ma2_sp + mb2_sp <= static_cast<int32_t>(ds41::tp::sp_stride(kMaxBatch, 4)));

        // 2. Direct-MR W2 bands: zero padding, 10 bands x 512 cols.
        const auto wb2 = ds41::prefill_p16b::plan_w2_direct_mr_bands(
            mb2, ds41::kHiddenSize, kMaxQBytes, 0, 0, 0, -1, 4);
        assert(wb2.valid);
        assert(wb2.pad_rank_mask == 0u);
        assert(wb2.q_rows == mb2_sp);
        assert(wb2.tiles_per_band == wg::kBandTiles);
        assert(wb2.sub_nt == wg::kBandTiles);

        // 3. W2_GROUP quarters layout & d_sub_out_ fit.
        const auto ql = wg::quarters({9216, 7168, ma2, mb2}, 4);
        assert(ql.world == 4);
        assert(ql.rows == m_pair);
        assert(ql.own == 8192 + r / 4);
        assert(wg::swap_span(ql) == 2304);
        const size_t kept = static_cast<size_t>(ql.own);
        const size_t row_bytes = static_cast<size_t>(ds41::kHiddenSize) * sizeof(float);
        const size_t need_sub = kept * row_bytes + 4u * kept * static_cast<size_t>(576 + 576 / 32);
        assert(need_sub <= static_cast<size_t>(kMaxBatch) * row_bytes);

        // 4. Disjoint quarter-packed local-Q layout inside d_sub_out_.
        const auto lq = p32k::plan_disjoint_local_q_layout(9216, 7168, ma2, mb2, kMaxBatch, 4);
        assert(lq.valid);
        assert(lq.total_rows == static_cast<size_t>(8192 + r / 4));

        // 5. CQSP-64 scratch fits with zero extra VRAM over max_batch = 16,640.
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(ma2_sp, ma2_sp, kMaxBatch, 4));
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(mb2_sp, mb2_sp, kMaxBatch, 4));

        // 6. LocalPairAnyMPlan supports both even & odd Mb2_sp (e.g., r=52 -> Mb2_sp=1805!).
        const size_t ckv_cap = static_cast<size_t>(mb2_sp) * 4u * ds41::kHeadDim * sizeof(float);
        const size_t lat_cap = static_cast<size_t>(mb2_sp) * 4u * ds41::kHeadDim * 2u;
        const auto lp = ds41::prefill_cqsp64::LocalPairAnyMPlan::build(mb2, mb2_sp, 2, ckv_cap, lat_cap);
        assert(lp.valid);
        assert(!lp.m_odd);
        assert(lp.s_odd == ((mb2_sp & 1) != 0));
        assert(lp.pairs_total == mb2 / 2);

        // 7. Joint P43A / W1W3_PIPE eligibility & work-item cap.
        assert(p24d::use_p43a(m_pair, ds41::kHiddenSize, ds41::kMoeInterPerRank, false, 1, -1));
        assert(p24d::can_use_w1w3_p24d(
            m_pair, ds41::kHiddenSize, ds41::kMoeInterPerRank, true, false, -1, 0x1000u, 0x2000u, true, kWorkCapTp4));
        assert(p24d::use_w1w3_pipe(m_pair, true, false, true, true, kWorkCapTp4, 48, ds41::kMoeInterPerRank));

        // 8. Paired32kEngramSplit validation with cap 16,640 vs stock 16,384.
        const p32k::Paired32kEngramSplit es{m1, 9216, m2, ma2, 4};
        assert(es.valid(kMaxBatch));
        assert(!es.valid(p32k::kFullChunkTokens));
        assert(es.sp_rows_for_rank(3) == 4096 + ma2_sp + mb2_sp);
    }

    // Over-cap rejection on P43A & EngramSplit.
    assert(!p24d::use_p43a(p32k::kMaxPairedTokensWithTail + 1, ds41::kHiddenSize, ds41::kMoeInterPerRank, false, 1, -1));
    assert(!(p32k::Paired32kEngramSplit{16384, 9216, 16385, 9216, 4}.valid(kMaxBatch)));
    assert(!(p32k::Paired32kEngramSplit{16384, 9216, 16644, 9216, 4}.valid(kMaxBatch)));
    assert(!(p32k::Paired32kEngramSplit{16384, 9216, 16436, 9216, 3}.valid(kMaxBatch)));

    std::printf("  [PASS] kernel geometry, Direct-MR, W2_GROUP, CQSP-64, LocalPairAnyM, P43A/PIPE across r=4..256\n");
}

void test_scratch_budget_and_boot_gate() {
    const auto sb16k  = p32k::compute_scratch_bytes(p32k::kFullChunkTokens, ds41::kMoeInterPerRank, ds41::kMoeInterPerRank, 4);
    const auto sb_cap = p32k::compute_scratch_bytes(p32k::kMaxChunk1Tokens, ds41::kMoeInterPerRank, ds41::kMoeInterPerRank, 4);
    assert(sb16k.within_hard_cap());
    assert(sb_cap.within_hard_cap());
    assert(sb_cap.total_mib() <= p32k::kMaxExtraScratchBudgetMiB);
    assert(sb_cap.total_with_host_bytes > sb16k.total_with_host_bytes);
    const double delta_p32k_mib =
        static_cast<double>(sb_cap.total_with_host_bytes - sb16k.total_with_host_bytes) / (1024.0 * 1024.0);
    assert(delta_p32k_mib < 4.0); // Exact: ~2.63 MiB
    assert(p32k::pre_mix_a_alloc_rows(p32k::kMaxChunk1Tokens, 4) ==
           static_cast<size_t>(ds41::tp::sp_alloc_rows(p32k::kMaxChunk1Tokens, 4)));

    // Engram startup buffer delta for 16,640 vs 16,384 (2 layers, TP4 sparse raw + double_buf).
    auto make_engram_in = [](int32_t chunk) {
        ds41::engram_p32k_dbuf::StartupBufsInput in{};
        in.max_prefill_chunk = chunk;
        in.world_size   = 4;
        in.padded_rows  = static_cast<size_t>(chunk);
        in.compact_rows = 128u;
        in.sparse       = true;
        in.own_rows     = false;
        in.gpu_dequant  = true;
        in.direct       = true;
        in.double_buf   = true;
        in.fit          = false;
        return in;
    };
    const size_t eg_16k = 2u * ds41::engram_p32k_dbuf::startup_bytes(make_engram_in(p32k::kFullChunkTokens));
    const size_t eg_cap = 2u * ds41::engram_p32k_dbuf::startup_bytes(make_engram_in(p32k::kMaxChunk1Tokens));
    const double delta_eg_mib = static_cast<double>(eg_cap - eg_16k) / (1024.0 * 1024.0);
    assert(delta_eg_mib > 0.0 && delta_eg_mib < 8.0);

    // Boot gate helper checks.
    const size_t tail_need_mib = ds41::chunk_start_mib(4, p32k::kMaxChunk1Tokens);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, true, true, true, true, 65536, 3072, tail_need_mib) ==
           p32k::kMaxChunk1Tokens);
    // Rejections: non-TP4, non-16K chunk, TP2 long_rows, short max_model_len, partial layers, SP off, p32k off, unknown/tight RAM.
    assert(p32k::tail_absorb_boot_rows(3, 16384, 0, 131072, true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(2, 16384, 0, 131072, true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(1, 16384, 0, 131072, true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 8192,  0, 131072, true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 18432, 131072, true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 16384,  true, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, false, true, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, true, false, true, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, true, true, false, true, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, true, true, true, false, 65536, 3072, tail_need_mib) == 0);
    assert(p32k::tail_absorb_boot_rows(4, 16384, 0, 131072, true, true, true, true, 3072 + tail_need_mib - 1, 3072, tail_need_mib) == 0);

    std::printf("  [PASS] scratch budget (p32k +%.2f MiB -> %llu MiB <= 200 MiB, engram +%.2f MiB) & boot gate\n",
                delta_p32k_mib, static_cast<unsigned long long>(sb_cap.total_mib()), delta_eg_mib);
}

struct BufReader {
    const uint8_t* p = nullptr;
    size_t         rem = 0;
    bool read_exact(void* dst, size_t n) noexcept {
        if (n > rem) return false;
        std::memcpy(dst, p, n);
        p += n;
        rem -= n;
        return true;
    }
};

struct TestSp {
    uint64_t seed = 0;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    int32_t  top_k = 0;
};

void test_pair_run_and_startup_agreement() {
    // 1. Full 128K pair_run Sender/Receiver round-trip for 131,124 (+52) and 131,328 (+256).
    for (int32_t prompt_len : {131124, 131328}) {
        std::vector<int32_t> prompt(static_cast<size_t>(prompt_len));
        for (int32_t i = 0; i < prompt_len; ++i) prompt[static_cast<size_t>(i)] = (i * 131 + 7) % 128000;

        ds41::prefill_run::Source src{42ULL, prompt.data(), prompt_len};
        ds41::prefill_run::Sender tx{};
        ds41::prefill_run::Receiver rx{};
        const ds41::prefill_run::PathLimits lim{64u, 327664u, 1048576u};

        int32_t done = 0;
        int32_t pairs = 0;
        while (done < prompt_len) {
            const auto plan = p32k::plan_paired_32k(make_input(prompt_len, done));
            assert(plan.eligible);
            const int32_t rows = plan.total_tokens;
            const int32_t la_rows = plan.chunk1_is_final ? 0 : std::min<int32_t>(p32k::kFullChunkTokens, prompt_len - (done + rows));
            assert(ds41::prefill_run::matches_prompt(
                src, done, prompt.data() + done, rows,
                done + rows, la_rows > 0 ? (prompt.data() + done + rows) : nullptr, la_rows));

            const auto txp = tx.plan(src, /*slot=*/3, done, rows, la_rows, lim);
            std::vector<uint8_t> wire(sizeof(ds41::prefill_run::RunHead) + sizeof(TestSp) +
                                      static_cast<size_t>(txp.tok_count) * sizeof(int32_t));
            uint8_t* w = wire.data();
            const ds41::prefill_run::RunHead head{txp.generation, 3, done, txp.tok_from, txp.tok_count};
            const TestSp sp{777ULL, 0.6f, 0.95f, 40};
            std::memcpy(w, &head, sizeof(head)); w += sizeof(head);
            std::memcpy(w, &sp, sizeof(sp));     w += sizeof(sp);
            if (txp.tok_count > 0) {
                std::memcpy(w, prompt.data() + txp.tok_from, static_cast<size_t>(txp.tok_count) * sizeof(int32_t));
            }
            tx.commit(src, 3, done + rows, txp);

            BufReader reader{wire.data(), wire.size()};
            std::vector<int32_t> slots, toks, pos;
            std::vector<TestSp> sps;
            assert(rx.read_rows<TestSp>(reader, static_cast<uint32_t>(rows), true,
                                        static_cast<uint32_t>(prompt_len), slots, toks, pos, sps));
            assert(reader.rem == 0u);
            assert(static_cast<int32_t>(toks.size()) == rows);
            assert(std::memcmp(toks.data(), prompt.data() + done, static_cast<size_t>(rows) * sizeof(int32_t)) == 0);
            assert(pos.front() == done && pos.back() == done + rows - 1);
            assert(slots.front() == 3 && slots.back() == 3);

            if (la_rows > 0) {
                std::vector<int32_t> la_copy;
                assert(rx.copy(done + rows, la_rows, la_copy));
                assert(std::memcmp(la_copy.data(), prompt.data() + done + rows,
                                   static_cast<size_t>(la_rows) * sizeof(int32_t)) == 0);
            }
            done += rows;
            ++pairs;
        }
        assert(done == prompt_len && pairs == 4);
    }

    // 2. StartupAgreement fails closed when max_batch_tokens differs (16384 vs 16640),
    //    while preserving kStartupProtocolRev == 32 (qspark fork: 31 upstream + 1) and kStartupProtoTag v3.
    static_assert(ds41::kStartupProtocolRev == 32ULL);
    static_assert(p32k::kStartupProtoTag == 0x5033324B00000003ULL);
    const uint64_t d_16384 = ds41::startup_runtime_config_digest_u64(
        true, true, true, 16, 0.0, true, true, true, /*max_batch_tokens=*/16384);
    const uint64_t d_16640 = ds41::startup_runtime_config_digest_u64(
        true, true, true, 16, 0.0, true, true, true, /*max_batch_tokens=*/16640);
    assert(d_16384 != d_16640);

    std::printf("  [PASS] pair_run 128K (+52/+256) round-trip & StartupAgreement fail-closed check\n");
}

} // namespace

int main() {
    std::printf("Running P2 flexible tail absorption host tests...\n");
    test_planner_exact_cases();
    test_kernel_geometry_and_alignment();
    test_scratch_budget_and_boot_gate();
    test_pair_run_and_startup_agreement();
    std::printf("ALL P2 TAIL ABSORPTION HOST TESTS PASSED.\n");
    return 0;
}
