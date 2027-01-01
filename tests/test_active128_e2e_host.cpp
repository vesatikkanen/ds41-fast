// tests/test_active128_e2e_host.cpp — Host + ASan/UBSan end-to-end verification
// for active-128 decode (B = 65..128 active roots -> M = 193..512 ONE target forward):
//   1. Profiled budget + B18 planner widening (default <=64 unchanged; active-128 reaches M=512).
//   2. 128 distinct physical slot IDs (0..127, explicitly checking 64 & 127) through
//      CMD_DRAFT_PART_V2 wire codec, 2x64 DSpark whole-slot tiling, and M=128..512 forward batch.
//   3. Deterministic 2-stage wide router CSR (M = 193, 256, 384, 512) 0-diff vs serial oracle.
//   4. Decode dispatch classifier (wide_decode vs SP/CED prefill, graph cap <=192, startup digest).
//   5. 4-wave Wormhole & balanced G16 LM-head tiling bounds for M = 193..512.
//   6. embed_nvme_cache single-batch staging of 512 distinct token IDs.

#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_dspark_tile.hpp"
#include "ds41_embed_nvme_cache.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_sampler.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_wide_csr.cuh"
#include "ds41_wide_decode.hpp"
#include "ds41_wide_verify.hpp"
#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg);\
        }                                                                      \
    } while (0)

namespace {

static void test_decode_max_m_and_profiled_budget() {
    namespace cu = ds41::conc_unify;
    namespace pb = ds41::profiled_budget;
    using RB = ds41::GlobalScoredPrefixBudget;

    // 1. Default active cap <= 64 stays 100% identical to shipped behavior.
    CHECK(cu::resolve_decode_max_m(nullptr, 64u) == 192, "default active=64 decode_max_m == 192");
    CHECK(cu::resolve_decode_max_m("96", 64u) == 96, "active=64 honors DS41_DECODE_MAX_M=96");
    CHECK(cu::resolve_decode_max_m("512", 64u) == 192, "active=64 ignores wide 512");

    // 2. Active cap > 64 widens default decode_max_m to 512 and honors documented explicit buckets
    //    {96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512} clamped >= effective_max_active.
    CHECK(cu::resolve_decode_max_m(nullptr, 128u) == 512, "active=128 default decode_max_m == 512");
    CHECK(cu::resolve_decode_max_m("384", 128u) == 384, "active=128 honors DS41_DECODE_MAX_M=384");
    CHECK(cu::resolve_decode_max_m("256", 128u) == 256, "active=128 honors DS41_DECODE_MAX_M=256");
    CHECK(cu::resolve_decode_max_m("192", 128u) == 192, "active=128 honors DS41_DECODE_MAX_M=192");
    CHECK(cu::resolve_decode_max_m("160", 128u) == 160, "active=128 honors DS41_DECODE_MAX_M=160");
    CHECK(cu::resolve_decode_max_m("128", 128u) == 128, "active=128 honors DS41_DECODE_MAX_M=128");
    CHECK(cu::resolve_decode_max_m("96", 128u) == 128, "active=128 clamps DS41_DECODE_MAX_M=96 up to 128");
    CHECK(cu::resolve_decode_max_m("96", 96u) == 96, "active=96 honors DS41_DECODE_MAX_M=96");
    CHECK(cu::resolve_decode_max_m("192", 96u) == 192, "active=96 honors 192");
    CHECK(cu::resolve_decode_max_m("bad", 128u) == 512, "active=128 falls back to 512 on malformed value");

    // 3. Default Config::widen_for_active_reqs is a strict no-op at <= 64.
    pb::Config c64{};
    c64.enabled   = true;
    c64.max_batch = 64;
    c64.max_rows  = 192;
    const uint64_t dig64_before = c64.table_digest();
    c64.widen_for_active_reqs(64u, 192);
    CHECK(c64.max_batch == 64 && c64.max_rows == 192 && !c64.cost.allow_wide_rows,
          "widen_for_active_reqs(64) is a strict no-op");
    CHECK(c64.table_digest() == dig64_before && dig64_before == 0ULL,
          "table_digest unchanged at default");
    CHECK(c64.cost.forward_ms(193, 64) == c64.cost.forward_ms(192, 64),
          "default CostTable clamps >192 unchanged");

    // 4. Widened Config at active=128 unlocks B=65..128 and M=224..512.
    pb::Config c128 = c64;
    c128.widen_for_active_reqs(128u, 512);
    CHECK(c128.max_batch == 128 && c128.max_rows == 512 && c128.cost.allow_wide_rows,
          "widen_for_active_reqs(128, 512) widens max_batch/max_rows/allow_wide_rows");
    CHECK(c128.applies(65) && c128.applies(96) && c128.applies(128) && !c128.applies(129),
          "widened Config::applies covers 2..128");
    CHECK(c128.table_digest() == 0ULL, "widened default CostTable keeps canonical 0 table_digest");
    CHECK(c128.cost.forward_ms(512, 128) > c128.cost.forward_ms(384, 128) &&
          c128.cost.forward_ms(384, 128) > c128.cost.forward_ms(256, 128) &&
          c128.cost.forward_ms(256, 128) > c128.cost.forward_ms(192, 128),
          "widened CostTable strictly monotonic across 192 < 256 < 384 < 512");

    // Explicit lower DS41_PROFILED_BUDGET_MAX_M (e.g. 160 < 192) is preserved (clamped >= active).
    pb::Config c128_low_m = c64;
    c128_low_m.max_rows = 160;
    c128_low_m.widen_for_active_reqs(128u, 512);
    CHECK(c128_low_m.max_rows == 160 && !c128_low_m.cost.allow_wide_rows,
          "explicit max_rows=160 is preserved instead of silently widened to 512");
    pb::Config c128_very_low_m = c64;
    c128_very_low_m.max_rows = 96;
    c128_very_low_m.widen_for_active_reqs(128u, 512);
    CHECK(c128_very_low_m.max_rows == 128 && !c128_very_low_m.cost.allow_wide_rows,
          "explicit max_rows=96 clamps up to active=128 (never 512)");

    // Calibrated Ring4 wide slope (0.36 ms/row) applies strictly above M=192 in both linear & wide-knot modes.
    CHECK(std::fabs((c128.cost.above_64_ms(256) - c128.cost.above_64_ms(192)) -
                    c128.cost.wide_tail_ms_per_row * 64.0f) < 1e-3f,
          "linear CostTable uses calibrated wide_tail_ms_per_row above 192");
    CHECK(std::fabs((c128.cost.above_64_ms(192) - c128.cost.above_64_ms(128)) -
                    c128.cost.tail_ms_per_row * 64.0f) < 1e-3f,
          "linear CostTable keeps 0.80 ms/row tail_ms_per_row at M<=192");
    pb::CostTable wt = c128.cost;
    wt.wide = true;
    CHECK(std::fabs((wt.above_64_ms(256) - wt.above_64_ms(192)) - wt.wide_tail_ms_per_row * 64.0f) < 1e-3f,
          "wide-knot table extrapolates linearly with calibrated wide_tail_ms_per_row above 192");

    // 5. feasible_rows_ext stays unchanged at <=192 and enables wide buckets at 512.
    for (int m : {224, 256, 288, 320, 352, 384, 448, 512}) {
        CHECK(!pb::feasible_rows_ext(m, 192), "wide bucket rejected at max_rows=192");
        CHECK(pb::feasible_rows_ext(m, 512), "wide bucket accepted at max_rows=512");
    }
    CHECK(!pb::feasible_rows_ext(513, 512), "513 rejected at max_rows=512");

    // 6. Roots-only B works for EVERY B in 1..128.
    bool roots_ok = true;
    for (int B = 1; B <= 128; ++B) {
        std::vector<std::vector<float>> zero_surv(static_cast<size_t>(B), {0.0f, 0.0f, 0.0f});
        const auto p = pb::plan(zero_surv, 3, 512, 512.0f, static_cast<uint64_t>(B),
                                c128.cost, false, nullptr, 512);
        if (p.rows != B || static_cast<int>(p.drafts.size()) != B) {
            roots_ok = false;
            break;
        }
        for (int k : p.drafts) {
            if (k != 0) roots_ok = false;
        }
    }
    CHECK(roots_ok, "roots-only B works cleanly for every B in 1..128");

    // 7. High-survival B=128, K=3 reaches M=512 in ONE target forward.
    std::vector<std::vector<float>> high_surv(128, {0.98f, 0.96f, 0.94f});
    const auto p512 = pb::plan(high_surv, 3, 512, 1024.0f, 7ULL, c128.cost, false, nullptr, 512);
    CHECK(p512.rows == 512, "high-survival B=128 K=3 plans M=512 in one forward");
    int sum_k = 0;
    for (int k : p512.drafts) sum_k += k;
    CHECK(sum_k == 384, "B=128 M=512 allocates 384 drafts (128 roots + 384 drafts)");

    // Sweep mode at B=128 visits M=128, 224, 256, 288, 320, 352, 384, 448, 512 cleanly.
    bool seen_128 = false, seen_256 = false, seen_384 = false, seen_512 = false;
    for (uint64_t ep = 0; ep < 16; ++ep) {
        const auto sp = pb::plan(high_surv, 3, 512, 512.0f, ep, c128.cost, true, nullptr, 512);
        CHECK(sp.rows >= 128 && sp.rows <= 512, "sweep rows in [128, 512]");
        if (sp.rows == 128) seen_128 = true;
        if (sp.rows == 256) seen_256 = true;
        if (sp.rows == 384) seen_384 = true;
        if (sp.rows == 512) seen_512 = true;
    }
    CHECK(seen_128 && seen_256 && seen_384 && seen_512,
          "sweep visits roots-only 128 and wide buckets 256/384/512");

    // 8. GlobalScoredPrefixBudget wide cap vs default cap.
    CHECK(RB::row_budget(128, RB::kPolicyScored) == 192, "default row_budget(128) stays 192");
    CHECK(RB::row_budget(128, RB::kPolicyScored, 512) == 512, "widened row_budget(128, 512) == 512");
    CHECK(RB::max_proposals_per_slot(128, RB::kPolicyScored, 512) == 3,
          "widened max_proposals_per_slot(128, 512) == 3");
    bool predraft_k3_ok = true;
    for (int i = 0; i < 128; ++i) {
        if (RB::predraft_slot_cap(128, i, 3, 512, 5ULL, 512) != 3) predraft_k3_ok = false;
    }
    CHECK(predraft_k3_ok, "predraft_slot_cap gives every slot K=3 at B=128 cap=512");
}

static void test_128_slots_wire_tiling_and_forward_batch() {
    namespace ctrl = ds41::ctrl;
    namespace tile = ds41::dspark_tile;

    constexpr int B = 128;
    constexpr int K = 3;

    // 128 distinct physical slot IDs: 0..127 (explicitly includes slots 64 and 127).
    std::array<int32_t, B> slot_ids{};
    std::array<int32_t, B> prev_tokens{};
    std::array<int32_t, B> positions{};
    std::array<int32_t, B> k_caps{};
    std::array<ds41::SampleParams, B> sps{};
    for (int i = 0; i < B; ++i) {
        slot_ids[static_cast<size_t>(i)]    = i;
        prev_tokens[static_cast<size_t>(i)] = 1000 + i;
        positions[static_cast<size_t>(i)]   = 256 + i * 2;
        k_caps[static_cast<size_t>(i)]      = K;
        sps[static_cast<size_t>(i)].seed    = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(i);
        sps[static_cast<size_t>(i)].temperature = (i & 1) ? 0.6f : 0.0f;
    }
    CHECK(slot_ids[0] == 0 && slot_ids[63] == 63 && slot_ids[64] == 64 && slot_ids[127] == 127,
          "128 distinct physical slots include 0, 63, 64, 127");

    // 1. CMD_DRAFT_PART_V2 2-packet wire round-trip for B=128 full body (> 327,664 B).
    const size_t body_bytes = 594064u;
    std::vector<uint8_t> body(body_bytes);
    for (size_t i = 0; i < body_bytes; ++i) {
        body[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    // Embed the 128 slot_ids into the front of the payload and verify exact recovery.
    std::memcpy(body.data(), slot_ids.data(), sizeof(slot_ids));
    CHECK(ctrl::needs_draft_part_v2(ctrl::kDraftPartV2HdrBytes + body_bytes),
          "594,064 B B=128 draft body requires v2 frag");
    CHECK(!ctrl::needs_draft_part_v2(ctrl::kDraftPartV2HdrBytes + 297040u),
          "B=64 draft body stays single-packet");

    constexpr uint32_t kMagic = 0x44533431u;
    constexpr uint32_t kDepthMask = 0xFFu;
    const uint32_t wire_flags = static_cast<uint32_t>(K) & kDepthMask;
    std::vector<uint8_t> pkt0, pkt1;
    CHECK(ctrl::build_draft_part_v2_packet(kMagic, B, wire_flags, 0u, 42ULL, body.data(), body.size(), 0u, pkt0),
          "build_draft_part_v2_packet part 0");
    CHECK(ctrl::build_draft_part_v2_packet(kMagic, B, wire_flags, 0u, 42ULL, body.data(), body.size(), 1u, pkt1),
          "build_draft_part_v2_packet part 1");
    CHECK(pkt0.size() <= ctrl::kRdmaCtrlMaxPayloadBytes && pkt1.size() <= ctrl::kRdmaCtrlMaxPayloadBytes,
          "both v2 packets fit inside 327,664 B RDMA ring slot");

    struct SliceReader {
        const uint8_t* ptr = nullptr;
        size_t len = 0u;
        size_t off = 0u;
        bool read_exact(void* dst, size_t n) noexcept {
            if (n > len - off) return false;
            std::memcpy(dst, ptr + off, n);
            off += n;
            return true;
        }
        bool exhausted() const noexcept { return off == len; }
    };

    ctrl::DraftPartV2Reassembler rx;
    SliceReader r0{pkt0.data() + ctrl::kDraftPartV2HdrBytes, pkt0.size() - ctrl::kDraftPartV2HdrBytes, 0u};
    SliceReader r1{pkt1.data() + ctrl::kDraftPartV2HdrBytes, pkt1.size() - ctrl::kDraftPartV2HdrBytes, 0u};
    CHECK(rx.accept_part(B, wire_flags, 0u, B, ds41::kv_layout::kMaxSpecK, kDepthMask, r0, true) ==
              ctrl::DraftPartV2Reassembler::Status::NeedSecondPart,
          "rx accepts part 0 (NeedSecondPart)");
    CHECK(rx.accept_part(B, wire_flags, 0u, B, ds41::kv_layout::kMaxSpecK, kDepthMask, r1, true) ==
              ctrl::DraftPartV2Reassembler::Status::Complete,
          "rx completes on part 1 (Complete)");
    CHECK(rx.completed_body().size() == body_bytes &&
              std::memcmp(rx.completed_body().data(), body.data(), body_bytes) == 0,
          "reassembled 594,064 B body is byte-for-byte identical");
    std::array<int32_t, B> rx_slots{};
    std::memcpy(rx_slots.data(), rx.completed_body().data(), sizeof(rx_slots));
    CHECK(rx_slots[64] == 64 && rx_slots[127] == 127, "slots 64 and 127 preserved across v2 wire");

    // 2. Whole-slot 2x64 DSpark tiling -> build ONE M=512 target forward batch (128 roots + 384 drafts).
    const int tile_cap = tile::compute_tile_cap(64, 192, K, /*save_logits=*/false, 0, K);
    const auto plan = tile::plan_tiles(B, K, tile_cap);
    CHECK(plan.valid() && plan.is_tiled() && plan.num_tiles == 2 &&
          plan.tiles[0].offset == 0 && plan.tiles[0].count == 64 && plan.tiles[0].row_offset == 0 &&
          plan.tiles[1].offset == 64 && plan.tiles[1].count == 64 && plan.tiles[1].row_offset == 64 * K,
          "plan_tiles(128, 3, 64) splits cleanly into [0,64) and [64,128) with exact row offsets");

    std::vector<int32_t> fwd_slots;
    std::vector<int32_t> fwd_tokens;
    std::vector<int32_t> fwd_positions;
    std::vector<ds41::SampleParams> fwd_sps;
    fwd_slots.reserve(512);
    fwd_tokens.reserve(512);
    fwd_positions.reserve(512);
    fwd_sps.reserve(512);

    std::array<int32_t, B> merged_draft_k{};
    std::array<int32_t, B * K> merged_draft_toks{};
    for (int t = 0; t < plan.num_tiles; ++t) {
        const auto r = plan.tiles[static_cast<size_t>(t)];
        std::vector<int32_t> tile_k(static_cast<size_t>(r.count), K);
        std::vector<int32_t> tile_toks(static_cast<size_t>(r.count * K), 0);
        for (int i = 0; i < r.count; ++i) {
            const int g = r.offset + i;
            for (int d = 0; d < K; ++d) {
                tile_toks[static_cast<size_t>(i * K + d)] = 10000 + g * 8 + d;
            }
        }
        std::memcpy(merged_draft_k.data() + r.offset, tile_k.data(),
                    static_cast<size_t>(r.count) * sizeof(int32_t));
        std::memcpy(merged_draft_toks.data() + r.row_offset, tile_toks.data(),
                    static_cast<size_t>(r.count * K) * sizeof(int32_t));
    }
    for (int b = 0; b < B; ++b) {
        const int32_t s = slot_ids[static_cast<size_t>(b)];
        const int32_t p = positions[static_cast<size_t>(b)];
        // Root row
        fwd_slots.push_back(s);
        fwd_tokens.push_back(prev_tokens[static_cast<size_t>(b)]);
        fwd_positions.push_back(p);
        fwd_sps.push_back(sps[static_cast<size_t>(b)]);
        // K draft rows
        for (int d = 0; d < merged_draft_k[static_cast<size_t>(b)]; ++d) {
            fwd_slots.push_back(s);
            fwd_tokens.push_back(merged_draft_toks[static_cast<size_t>(b * K + d)]);
            fwd_positions.push_back(p + 1 + d);
            fwd_sps.push_back(sps[static_cast<size_t>(b)]);
        }
    }
    CHECK(static_cast<int>(fwd_slots.size()) == 512, "assembled ONE M=512 target forward batch");
    CHECK(fwd_slots[0] == 0 && fwd_slots[64 * 4] == 64 && fwd_slots[127 * 4] == 127 &&
          fwd_slots[511] == 127,
          "slots 0, 64, 127 present at exact root & tail positions in M=512 forward batch");

    // 3. CMD_FORWARD wire payload fits comfortably in ONE RDMA ring slot at M = 128, 256, 384, 512.
    for (int M : {128, 256, 384, 512}) {
        const size_t fwd_payload_bytes =
            static_cast<size_t>(M) * (3u * sizeof(int32_t) + sizeof(ds41::SampleParams));
        CHECK(fwd_payload_bytes <= ctrl::kRdmaCtrlMaxPayloadBytes,
              "CMD_FORWARD payload fits inside one 327,664 B RDMA slot for M<=512");
    }
}

static void test_wide_csr_oracle_at_active128_sizes() {
    namespace wc = ds41::wide_csr;

    // Eligibility gate: active for M = 193..512 when non-SP, non-VL, buffer allocated; off for <=192.
    CHECK(!wc::eligible(192, false, false, true), "wide CSR off at M=192");
    CHECK(wc::eligible(193, false, false, true), "wide CSR active at M=193");
    CHECK(wc::eligible(256, false, false, true), "wide CSR active at M=256");
    CHECK(wc::eligible(384, false, false, true), "wide CSR active at M=384");
    CHECK(wc::eligible(512, false, false, true), "wide CSR active at M=512");
    CHECK(!wc::eligible(256, true, false, true), "wide CSR off when sp_active");
    CHECK(!wc::eligible(256, false, true, true), "wide CSR off when vl_bias");
    CHECK(!wc::eligible(256, false, false, false), "wide CSR off when buffer unallocated");

    // Bit-exact verification: 2-stage wide CSR vs single-pass canonical reference across M = 193, 256, 384, 512.
    std::vector<float> bias(static_cast<size_t>(wc::kWideCsrNumExperts), 0.0f);
    for (int e = 0; e < wc::kWideCsrNumExperts; ++e) {
        bias[static_cast<size_t>(e)] = 0.005f * static_cast<float>((e * 29) % 37 - 18);
    }

    for (int M : {193, 256, 384, 512}) {
        std::vector<float> raw(static_cast<size_t>(M) * wc::kWideCsrNumExperts, 0.0f);
        uint32_t rng = 0x51a7128u ^ static_cast<uint32_t>(M * 997);
        auto next_u32 = [&]() noexcept -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = -3.0f + 6.0f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
        }

        const size_t pairs = static_cast<size_t>(M) * wc::kWideCsrTopK;
        std::vector<int32_t> r_ids(pairs), w_ids(pairs);
        std::vector<float>   r_w(pairs),   w_w(pairs);
        std::vector<int32_t> r_act(wc::kWideCsrNumExperts),     w_act(wc::kWideCsrNumExperts);
        std::vector<int32_t> r_off(wc::kWideCsrNumExperts + 1), w_off(wc::kWideCsrNumExperts + 1);
        std::vector<int32_t> r_rows(pairs),  w_rows(pairs);
        std::vector<float>   r_prw(pairs),   w_prw(pairs);
        std::vector<int32_t> r_t2p(pairs),   w_t2p(pairs);
        std::vector<uint8_t> r_psl(pairs),   w_psl(pairs);
        std::vector<int32_t> tc_scratch(wc::kWideCsrTileCountsElems, 0);
        int32_t r_nact = 0, w_nact = 0;

        wc::wide_router_topk6_csr_host_ref(
            raw.data(), bias.data(), M,
            r_ids.data(), r_w.data(), r_act.data(), r_off.data(),
            r_rows.data(), r_prw.data(), r_t2p.data(), r_psl.data(), &r_nact);
        wc::wide_router_topk6_csr_two_stage_host(
            raw.data(), bias.data(), M,
            w_ids.data(), w_w.data(), tc_scratch.data(), w_act.data(), w_off.data(),
            w_rows.data(), w_prw.data(), w_t2p.data(), w_psl.data(), &w_nact);

        CHECK(w_nact == r_nact && w_nact > 0, "wide CSR num_active exact");
        CHECK(w_ids == r_ids, "wide CSR out_ids exact");
        CHECK(w_w == r_w, "wide CSR out_weights bit-exact");
        CHECK(w_act == r_act, "wide CSR active_exp exact");
        CHECK(w_off == r_off, "wide CSR expert_offs exact");
        CHECK(w_rows == r_rows, "wide CSR expert_rows exact");
        CHECK(w_prw == r_prw, "wide CSR pair_rw bit-exact");
        CHECK(w_t2p == r_t2p, "wide CSR tok_to_pairs exact");
        CHECK(w_psl == r_psl, "wide CSR pair_slot exact");
    }
}

static void test_wide_decode_classification_and_invariants() {
    namespace wd = ds41::wide_decode;

    // 1. Default max_active_reqs=64: M <= 192 decode, M > 192 prefill; ZERO change!
    {
        wd::ForwardClassInput in{};
        in.M = 192;
        in.decode_max_m = 192;
        in.max_active_reqs = 64;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && !c.is_prefill_for_win && !c.is_prefill_graph_gate && c.graph_eligible_m,
              "default M=192 is normal graph-eligible decode");
    }
    {
        wd::ForwardClassInput in{};
        in.M = 256;
        in.decode_max_m = 192;
        in.max_active_reqs = 64;
        in.explicit_wide_decode = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win && !c.graph_eligible_m,
              "default max_active_reqs=64 NEVER activates wide_decode");
    }

    // 2. Active-128 eager wide decode: M = 193, 256, 384, 512 NEVER misclassify as SP/CED prefill!
    for (int M : {193, 224, 256, 320, 384, 448, 512}) {
        wd::ForwardClassInput in{};
        in.M = M;
        in.decode_max_m = 512;
        in.max_active_reqs = 128;
        in.contiguous_single_slot = false;
        in.explicit_wide_decode = true;
        const auto c = wd::classify_forward(in);
        CHECK(c.wide_decode && !c.is_prefill_for_win && !c.is_prefill_graph_gate &&
              !c.graph_eligible_m && c.force_eager_decode,
              "active-128 wide decode classifies as eager decode (NOT prefill, NOT graph)");
    }

    // 3. M <= 192 under active-128 stays normal graph-eligible decode (0 diff on <=192).
    for (int M : {1, 64, 128, 192}) {
        wd::ForwardClassInput in{};
        in.M = M;
        in.decode_max_m = 512;
        in.max_active_reqs = 128;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && !c.is_prefill_for_win && c.graph_eligible_m && !c.force_eager_decode,
              "M<=192 under active-128 stays normal graph-eligible decode");
    }

    // 4. Prefill / scoring / vision / forced-class / single-slot raw chunks at M = 256..512
    //    MUST still classify as prefill even when active-128 is enabled!
    auto make_base = [](int M) {
        wd::ForwardClassInput in{};
        in.M = M;
        in.decode_max_m = 512;
        in.max_active_reqs = 128;
        return in;
    };
    {
        auto in = make_base(256);
        in.prompt_total_len = 2048u;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win && c.is_prefill_graph_gate,
              "prompt_total_len>0 at M=256 stays prefill");
    }
    {
        auto in = make_base(256);
        in.last_only_head = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "last_only_head stays prefill");
    }
    {
        auto in = make_base(384);
        in.slice_tails_head = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "slice_tails_head stays prefill");
    }
    {
        auto in = make_base(512);
        in.skip_head = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "skip_head (prompt scoring) stays prefill");
    }
    {
        auto in = make_base(256);
        in.vis_chunk_active = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "vision chunk stays prefill");
    }
    {
        auto in = make_base(256);
        in.micro_forced_class = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "micro_forced_class stays prefill");
    }
    {
        auto in = make_base(256);
        in.contiguous_single_slot = true;
        in.explicit_wide_decode = false;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win,
              "unmarked contiguous single-slot M=256 stays prefill");
    }
    {
        auto in = make_base(513);
        in.explicit_wide_decode = true;
        const auto c = wd::classify_forward(in);
        CHECK(!c.wide_decode && c.is_prefill_for_win, "M > decode_max_m (513) stays prefill");
    }

    // 5. Wormhole & G16 LM-head bounds + StartupAgreement digest invariance.
    CHECK(wd::wormhole_high_m_limit(192, 64) == 192, "default Wormhole cap stays 192");
    CHECK(wd::wormhole_high_m_limit(512, 64) == 192, "Wormhole cap stays 192 unless active>64");
    CHECK(wd::wormhole_high_m_limit(512, 128) == 512, "active-128 Wormhole cap reaches 512");
    CHECK(wd::wormhole_high_m_limit(512, 128) <= ds41::wormhole::kWormholeHighMMaxM,
          "Wormhole cap <= kWormholeHighMMaxM (512)");
    CHECK(static_cast<size_t>(512) * ds41::comm::kRingWormholeHiddenSize * sizeof(float) <=
              ds41::comm::kRingSlotTxBytes,
          "512-row Wormhole AllReduce fits in ring TX slot");

    CHECK(wd::g16_parts_max_rows(192, 192, 64) == 192, "default G16 parts cap stays 192");
    CHECK(wd::g16_parts_max_rows(0, 512, 128) == 0, "G16 disabled stays 0 even at active-128");
    CHECK(wd::g16_parts_max_rows(192, 512, 128) == 512, "active-128 widens G16 parts cap to 512");
    for (int M : {193, 256, 384, 512}) {
        const int part = ds41::m192_fast::head_part_rows(M, 64);
        CHECK(part >= 1 && part <= 64, "balanced G16 head part stays <= 64 rows for M<=512");
    }

    constexpr uint64_t kSeed = 0x123456789abcdef0ULL;
    CHECK(wd::fold_wide_decode_startup_agreement(kSeed, 64u, 192) == kSeed,
          "StartupAgreement fold is strict no-op at active=64");
    const uint64_t d384 = wd::fold_wide_decode_startup_agreement(kSeed, 128u, 384);
    const uint64_t d512 = wd::fold_wide_decode_startup_agreement(kSeed, 128u, 512);
    CHECK(d384 != kSeed && d512 != kSeed && d384 != d512,
          "StartupAgreement differentiates active-128 decode_max_m=384 vs 512");
}

static void test_embed_nvme_cache_512_rows() {
    namespace eo = ds41::embed_offload;
    CHECK(eo::kStageRows == 512, "embed_nvme_cache::kStageRows == 512");

    std::array<int32_t, 512> toks{};
    for (int i = 0; i < 512; ++i) {
        toks[static_cast<size_t>(i)] = 50000 + i * 7;
    }
    std::array<int32_t, eo::kStageRows> uniq{};
    std::array<int32_t, 512> row_of{};
    const auto b = eo::plan_stage_batch(toks.data(), 512, uniq.data(), row_of.data());
    CHECK(b.tokens == 512 && b.rows == 512, "512 distinct token IDs fit in one staged batch");
    bool map_ok = true;
    for (int i = 0; i < 512; ++i) {
        const int32_t r = row_of[static_cast<size_t>(i)];
        if (r < 0 || r >= b.rows || uniq[static_cast<size_t>(r)] != toks[static_cast<size_t>(i)]) {
            map_ok = false;
            break;
        }
    }
    CHECK(map_ok, "512-row embed stage batch maps every token id bijectively");

    // 513 distinct token IDs cleanly break at 512.
    std::array<int32_t, 513> toks513{};
    for (int i = 0; i < 513; ++i) toks513[static_cast<size_t>(i)] = 1000 + i;
    std::array<int32_t, 513> row_of513{};
    const auto b513 = eo::plan_stage_batch(toks513.data(), 513, uniq.data(), row_of513.data());
    CHECK(b513.tokens == 512 && b513.rows == 512, "513th distinct token starts next stage batch");
}

static void test_sparknet_ctrl_burst_active128_and_wide() {
    namespace pc = ds41::prefill_ctrl;
    namespace wv = ds41::wide_verify;
    namespace so = ds41::sync_opt;

    // SparkNet's RDMA control ring uses 4 KiB slots -> 4,080 B max payload per single slot.
    constexpr size_t kSparknetSlot = 4080u;
    constexpr size_t kHdrBytes = 20u;
    constexpr size_t kDraftRowBytes = 3u * sizeof(int32_t) + 24u; // slot + tok + pos + WireSampleParams

    // Exact SparkNet 1-slot cliff for CMD_DRAFT_DSPARK:
    //   Bare draft:
    //     B = 112 -> 20 + 112*36 = 4,052 B <= 4,080 B (1 RDMA slot)
    //     B = 113 -> 20 + 113*36 = 4,088 B >  4,080 B (2-frame RDMA burst, NOT TCP fallback!)
    //     B = 128 -> 20 + 128*36 = 4,628 B >  4,080 B (2-frame RDMA burst)
    //   Draft with coalesced inline truncate trailer (4 B hdr + 20 B per slot):
    //     B = 72  -> 20 + 4 + 72*(36 + 20) = 4,056 B <= 4,080 B (1 RDMA slot)
    //     B = 73  -> 20 + 4 + 73*(36 + 20) = 4,112 B >  4,080 B (2-frame RDMA burst)
    const size_t draft_112 = kHdrBytes + 112u * kDraftRowBytes;
    const size_t draft_113 = kHdrBytes + 113u * kDraftRowBytes;
    const size_t draft_128 = kHdrBytes + 128u * kDraftRowBytes;
    const size_t draft_trunc_72 = kHdrBytes + 4u + 72u * (kDraftRowBytes + 20u);
    const size_t draft_trunc_73 = kHdrBytes + 4u + 73u * (kDraftRowBytes + 20u);
    CHECK(draft_112 == 4052u && draft_113 == 4088u && draft_128 == 4628u,
          "bare CMD_DRAFT_DSPARK crosses SparkNet 4,080 B slot between B=112 and B=113");
    CHECK(draft_trunc_72 == 4056u && draft_trunc_73 == 4112u,
          "coalesced-truncate CMD_DRAFT_DSPARK crosses SparkNet 4,080 B slot between B=72 and B=73");
    CHECK(pc::plan_burst(true, true, false, false, draft_112, kSparknetSlot, 1u) == 0u,
          "B=112 bare CMD_DRAFT_DSPARK fits in 1 SparkNet RDMA ctrl slot");
    CHECK(pc::plan_burst(true, true, false, false, draft_113, kSparknetSlot, 1u) == 2u,
          "B=113 bare CMD_DRAFT_DSPARK uses 2-frame RDMA burst on SparkNet");
    CHECK(pc::plan_burst(true, true, false, false, draft_128, kSparknetSlot, 1u) == 2u,
          "B=128 bare CMD_DRAFT_DSPARK uses 2-frame RDMA burst on SparkNet");
    CHECK(pc::plan_burst(true, true, false, false, draft_trunc_72, kSparknetSlot, 0u) == 0u,
          "B=72 coalesced-truncate CMD_DRAFT_DSPARK fits in 1 SparkNet slot");
    CHECK(pc::plan_burst(true, true, false, false, draft_trunc_73, kSparknetSlot, 0u) == 2u,
          "B=73 coalesced-truncate CMD_DRAFT_DSPARK uses 2-frame RDMA burst on SparkNet");
    CHECK(pc::plan_burst(false, true, false, false, draft_128, kSparknetSlot, 0u) == 0u,
          "allow_burst=false / disabled falls back cleanly to non-burst path");
    CHECK(pc::plan_burst(true, true, false, true, draft_128, kSparknetSlot, 0u) == 0u,
          "unread TCP barrier blocks burst cleanly");

    // CMD_WIDE_FORWARD (M=193..1024) always exceeds 4,080 B and bursts in 2..10 frames on SparkNet.
    const size_t wide_193  = wv::wide_forward_wire_bytes(193u);
    const size_t wide_512  = wv::wide_forward_wire_bytes(512u);
    const size_t wide_1024 = wv::wide_forward_wire_bytes(1024u);
    CHECK(pc::plan_burst(true, true, false, false, wide_193, kSparknetSlot, 0u) == 2u,
          "M=193 CMD_WIDE_FORWARD bursts in 2 SparkNet RDMA frames");
    CHECK(pc::plan_burst(true, true, false, false, wide_512, kSparknetSlot, 0u) == 5u,
          "M=512 CMD_WIDE_FORWARD bursts in 5 SparkNet RDMA frames");
    CHECK(pc::plan_burst(true, true, false, false, wide_1024, kSparknetSlot, 0u) == 10u,
          "M=1024 CMD_WIDE_FORWARD bursts in 10 SparkNet RDMA frames");

    // CMD_SAMPLE_FROM_HIDDEN_BATCH at B=128 (4,116 B > 4,080 B) bursts in 2 frames on SparkNet.
    const size_t sample_126 = kHdrBytes + so::batch_prefix_sample_payload_bytes(126u);
    const size_t sample_127 = kHdrBytes + so::batch_prefix_sample_payload_bytes(127u);
    const size_t sample_128 = kHdrBytes + so::batch_prefix_sample_payload_bytes(128u);
    CHECK(sample_126 == 4052u && sample_127 == 4084u && sample_128 == 4116u,
          "CMD_SAMPLE_FROM_HIDDEN_BATCH crosses 4,080 B between B=126 and B=127");
    CHECK(pc::plan_burst(true, true, false, false, sample_126, kSparknetSlot, 0u) == 0u,
          "B=126 CMD_SAMPLE_FROM_HIDDEN_BATCH fits in 1 SparkNet slot");
    CHECK(pc::plan_burst(true, true, false, false, sample_128, kSparknetSlot, 0u) == 2u,
          "B=128 CMD_SAMPLE_FROM_HIDDEN_BATCH bursts in 2 SparkNet frames");

    // Round-trip every Active-128 & Wide-Verify command size byte-for-byte through send_burst + recv_burst.
    for (const size_t len : {draft_113, draft_128, sample_128, wide_193, wide_512, wide_1024}) {
        std::vector<uint8_t> msg(len);
        for (size_t i = 0; i < len; ++i) {
            msg[i] = static_cast<uint8_t>((i * 131u + len * 17u + 3u) & 0xFFu);
        }
        std::vector<std::vector<uint8_t>> wire_frames;
        std::vector<uint8_t> scratch;
        const uint32_t seq0 = 42u;
        const bool sent = pc::send_burst(msg.data(), msg.size(), kSparknetSlot, seq0, scratch,
                                         [&](const void* f, size_t n) {
                                             const auto* b = static_cast<const uint8_t*>(f);
                                             wire_frames.emplace_back(b, b + n);
                                             return n <= kSparknetSlot;
                                         });
        CHECK(sent && wire_frames.size() == pc::burst_frames(len, kSparknetSlot),
              "send_burst emits exact frame count within SparkNet 4,080 B slot");
        CHECK(!wire_frames.empty() && pc::is_burst_frame(wire_frames[0].data(), wire_frames[0].size()),
              "first burst frame carries kBurstMagic");

        pc::BurstAssembler rx;
        size_t next_idx = 1u;
        uint32_t consumed_seq = seq0;
        const bool got = pc::recv_burst(
            rx, seq0, wire_frames[0].data(), wire_frames[0].size(), kSparknetSlot,
            [&](const uint8_t** out_pkt, size_t* out_len) -> int {
                if (next_idx >= wire_frames.size()) return -1;
                *out_pkt = wire_frames[next_idx].data();
                *out_len = wire_frames[next_idx].size();
                ++next_idx;
                return 1;
            },
            [&]() {
                ++consumed_seq;
                return true;
            },
            []() { return false; });
        CHECK(got && rx.size() == msg.size() &&
              std::memcmp(rx.data(), msg.data(), msg.size()) == 0 &&
              consumed_seq == seq0 + wire_frames.size(),
              "recv_burst reconstructs Active-128 / Wide-Verify payload bit-for-bit");
    }

    // Source-level wiring check: all multi-slot decode/wide/verify broadcasts in ClusterMesh
    // must enable RDMA control bursts so SparkNet 4,080 B slots never silently fall back to TCP.
    std::ifstream mf("src/engine/06_cluster_mesh.cuh");
    CHECK(mf.good(), "opened src/engine/06_cluster_mesh.cuh for burst wiring audit");
    if (mf.good()) {
        std::ostringstream oss;
        oss << mf.rdbuf();
        const std::string src = oss.str();
        auto fn_body_has_burst = [&](const char* sig, const char* next_sig) -> bool {
            const size_t p0 = src.find(sig);
            if (p0 == std::string::npos) return false;
            const size_t p1 = src.find(next_sig, p0 + 1u);
            if (p1 == std::string::npos || p1 <= p0) return false;
            const std::string body = src.substr(p0, p1 - p0);
            size_t pos = 0u;
            int calls = 0;
            while ((pos = body.find("broadcast_ctrl_packet(", pos)) != std::string::npos) {
                ++calls;
                const size_t semi = body.find(';', pos);
                if (semi == std::string::npos) return false;
                if (body.substr(pos, semi - pos).find("/*allow_burst=*/true") == std::string::npos) {
                    return false;
                }
                pos = semi + 1u;
            }
            return calls > 0;
        };
        CHECK(fn_body_has_burst("bool broadcast_draft_dspark(", "bool broadcast_truncate_slots("),
              "broadcast_draft_dspark passes /*allow_burst=*/true on every broadcast_ctrl_packet call");
        CHECK(fn_body_has_burst("bool broadcast_truncate_slots_immediate(", "void set_max_paired_chunk1("),
              "broadcast_truncate_slots_immediate passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_wide_forward(", "bool broadcast_wide_finish("),
              "broadcast_wide_forward passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_wide_finish(", "bool broadcast_checkpoint_slot("),
              "broadcast_wide_finish passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_sample_from_hidden_batch(", "static constexpr uint32_t kBvFlagHasSparseFork"),
              "broadcast_sample_from_hidden_batch passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_eval_dspark_probs(", "bool broadcast_dspark_fork_cont("),
              "broadcast_eval_dspark_probs passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_trace_gather_top32(", "bool broadcast_prompt_logprobs("),
              "broadcast_trace_gather_top32 passes /*allow_burst=*/true");
        CHECK(fn_body_has_burst("bool broadcast_block_verify(", "bool broadcast_vision_chunk("),
              "broadcast_block_verify passes /*allow_burst=*/true");
    }
}

static void test_tiled_dspark_profile_accumulation() {
    ds41::runtime::DsparkStepProfile tile0{};
    tile0.prep_ms  = 0.05;
    tile0.body_ms  = 10.20;
    tile0.attn_ms  = 1.90;
    tile0.moe_ms   = 5.50;
    tile0.ar_ms    = 2.80;
    tile0.head_ms  = 1.65;
    tile0.roll_ms  = 1.40;
    tile0.hits     = 1u;
    tile0.chunks   = 1u;
    tile0.batch    = 64u;
    tile0.blk      = 3u;
    tile0.depth    = 3u;

    ds41::runtime::DsparkStepProfile tile1{};
    tile1.prep_ms  = 0.04;
    tile1.body_ms  = 9.88;
    tile1.attn_ms  = 1.85;
    tile1.moe_ms   = 5.32;
    tile1.ar_ms    = 2.71;
    tile1.head_ms  = 1.60;
    tile1.roll_ms  = 1.35;
    tile1.captures = 1u;
    tile1.chunks   = 1u;
    tile1.batch    = 60u;
    tile1.blk      = 3u;
    tile1.depth    = 3u;

    // A copy-only tile resets its profile to zero so it never double-counts a prior tile.
    const ds41::runtime::DsparkStepProfile zero_tile{};

    ds41::runtime::DsparkStepProfile merged{};
    merged.add(tile0);
    merged.add(tile1);
    merged.add(zero_tile);

    CHECK(std::fabs(merged.prep_ms - 0.09) < 1e-9, "merged prep_ms sums both tiles");
    CHECK(std::fabs(merged.body_ms - 20.08) < 1e-9, "merged body_ms sums both tiles");
    CHECK(std::fabs(merged.attn_ms - 3.75) < 1e-9, "merged attn_ms sums both tiles");
    CHECK(std::fabs(merged.moe_ms  - 10.82) < 1e-9, "merged moe_ms sums both tiles");
    CHECK(std::fabs(merged.ar_ms   - 5.51) < 1e-9, "merged ar_ms sums both tiles");
    CHECK(std::fabs(merged.head_ms - 3.25) < 1e-9, "merged head_ms sums both tiles");
    CHECK(std::fabs(merged.roll_ms - 2.75) < 1e-9, "merged roll_ms sums both tiles");
    CHECK(merged.hits == 1u && merged.captures == 1u && merged.eager == 0u && merged.chunks == 2u,
          "merged graph hit/capture/chunk counters preserve Tile 0 alongside Tile 1");
    const double drafts = static_cast<double>(merged.hits + merged.captures + merged.eager);
    CHECK(drafts == 2.0 &&
          std::fabs(static_cast<double>(merged.blk) / drafts - 3.0) < 1e-9 &&
          std::fabs(static_cast<double>(merged.depth) / drafts - 3.0) < 1e-9 &&
          std::fabs(static_cast<double>(merged.batch) / drafts - 62.0) < 1e-9,
          "merged per-tile averages keep exact blk/depth and average tile batch");
}

} // namespace

int main() {
    test_decode_max_m_and_profiled_budget();
    test_128_slots_wire_tiling_and_forward_batch();
    test_wide_csr_oracle_at_active128_sizes();
    test_wide_decode_classification_and_invariants();
    test_embed_nvme_cache_512_rows();
    test_sparknet_ctrl_burst_active128_and_wide();
    test_tiled_dspark_profile_accumulation();

    std::printf("test_active128_e2e_host: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
