// ============================================================================
// tests/test_vision_host.cpp — Host Unit Tests for v0.7 Native Vision
//                                  (Grid Planner, Injection Planner, CPU Ref,
//                                   and Fail-Closed DS41PACK Vision Verifier)
// ============================================================================

#include "ds41_vision_inject.hpp"
#include "ds41_engram_dedup.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_startup_agree.hpp"
#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ds41::vision;

static void test_grid_planner_1214() {
    struct Case {
        uint32_t w, h;
    };
    const Case cases[] = {
        {1, 1}, {16, 16}, {32, 32}, {544, 544}, {640, 480},
        {1024, 1024}, {1920, 1080}, {3840, 2160}, {100, 8000}, {8000, 100},
    };
    for (const auto& tc : cases) {
        ImageGridPlan plan{};
        const bool ok = plan_image_grid_1214(tc.w, tc.h, plan);
        assert(ok);
        assert(plan.n_vit_h >= 1u && plan.n_vit_w >= 1u);
        assert(plan.best_height == plan.n_vit_h * kVisionPatchSize);
        assert(plan.best_width == plan.n_vit_w * kVisionPatchSize);
        assert(plan.n_llm_h == ceil_div_u32(plan.n_vit_h, kVisionDownsampleRatio));
        assert(plan.n_llm_w == ceil_div_u32(plan.n_vit_w, kVisionDownsampleRatio));
        assert(plan.span_tokens == num_image_tokens(plan.n_llm_h, plan.n_llm_w));
        assert(plan.span_tokens <= kVisionMaxTokens);

        const auto types = build_image_token_types(plan.n_llm_h, plan.n_llm_w);
        assert(types.size() == plan.span_tokens);
        assert(types.front() == ImageTokenType::ImageStart);
        assert(types.back() == ImageTokenType::ImageEnd);
        uint32_t n_img = 0u, n_nl = 0u;
        for (auto t : types) {
            if (t == ImageTokenType::Image) ++n_img;
            if (t == ImageTokenType::ImageNewline) ++n_nl;
        }
        assert(n_img == plan.n_llm_h * plan.n_llm_w);
        assert(n_nl == plan.n_llm_h);
    }

    // Degenerate zero dimensions fail closed
    ImageGridPlan bad{};
    assert(!plan_image_grid_1214(0, 100, bad));
    assert(!plan_image_grid_1214(100, 0, bad));

    // Exact check for 544x544 -> ceil(544/14)*14 = 39*14 = 546, n_llm = ceil(39/3) = 13, span = 13*14+2 = 184
    ImageGridPlan sq{};
    assert(plan_image_grid_1214(544, 544, sq));
    assert(sq.n_vit_h == 39u && sq.n_vit_w == 39u);
    assert(sq.n_llm_h == 13u && sq.n_llm_w == 13u);
    assert(sq.span_tokens == 184u);

    std::printf("[PASS] test_grid_planner_1214 (10 aspect ratios + 544x544 exact = 184 tokens)\n");
}

static void test_span_validator_and_chunk_injection() {
    // 1. Text-only (num_embeds == 0): strict O(1) no-op
    const int32_t text_toks[4] = {0, 10, 20, 30};
    const int32_t text_pos[4]  = {0, 1, 2, 3};
    VisionInjectDesc empty_desc{};
    assert(!chunk_needs_vision_injection(empty_desc, text_pos, 4));
    ChunkVisionPlan empty_plan{};
    assert(plan_chunk_vision_injection(text_toks, text_pos, 4, empty_desc, true, empty_plan));
    assert(empty_plan.empty());
    assert(empty_plan.row_image_mask.empty());

    // 2. Two images with chunk boundary splitting right through image #0!
    // Image 0: n_vit=4x5 -> n_llm=2x2 -> span_len = 2*(2+1)+2 = 8 at pos 10..17
    // Image 1: n_vit=3x3 -> n_llm=1x1 -> span_len = 1*(1+1)+2 = 4 at pos 24..27
    std::vector<int32_t> prompt(32, 42);
    for (int p = 10; p < 18; ++p) prompt[static_cast<size_t>(p)] = ds41::kImageTokenId;
    for (int p = 24; p < 28; ++p) prompt[static_cast<size_t>(p)] = ds41::kImageTokenId;

    const ImageSpanMeta spans[2] = {
        {4u, 5u, 2u, 2u, 10u, 8u},
        {3u, 3u, 1u, 1u, 24u, 4u},
    };
    std::string err;
    assert(validate_vl_image_spans(prompt.data(), prompt.size(), spans, 2u, &err));

    // Fail-closed span checks
    ImageSpanMeta bad_spans[2] = {spans[0], spans[1]};
    bad_spans[0].span_len = 7u;
    assert(!validate_vl_image_spans(prompt.data(), prompt.size(), bad_spans, 2u, &err));
    bad_spans[0] = spans[0];
    bad_spans[1].span_start = 15u; // overlaps span 0
    assert(!validate_vl_image_spans(prompt.data(), prompt.size(), bad_spans, 2u, &err));
    prompt[12] = 99; // corrupted token inside image span
    assert(!validate_vl_image_spans(prompt.data(), prompt.size(), spans, 2u, &err));
    prompt[12] = ds41::kImageTokenId;

    // Build flat h_positions [10..17, 24..27]
    std::vector<uint32_t> h_pos;
    for (uint32_t p = 10u; p < 18u; ++p) h_pos.push_back(p);
    for (uint32_t p = 24u; p < 28u; ++p) h_pos.push_back(p);
    int dummy_dev = 0;
    VisionInjectDesc desc{};
    desc.d_embeds_bf16 = &dummy_dev;
    desc.h_positions   = h_pos.data();
    desc.num_embeds    = static_cast<uint32_t>(h_pos.size());

    // Chunk 0: pos [0..14) -> overlaps pos 10,11,12,13 (embed indices 0,1,2,3)
    std::vector<int32_t> pos0(14);
    for (int i = 0; i < 14; ++i) pos0[static_cast<size_t>(i)] = i;
    assert(chunk_needs_vision_injection(desc, pos0.data(), 14));
    ChunkVisionPlan plan0{};
    assert(plan_chunk_vision_injection(prompt.data(), pos0.data(), 14, desc, true, plan0, &err));
    assert(plan0.chunk_rows.size() == 4u);
    assert(plan0.chunk_rows[0] == 10u && plan0.embed_indices[0] == 0u);
    assert(plan0.chunk_rows[3] == 13u && plan0.embed_indices[3] == 3u);
    assert(plan0.row_image_mask.size() == 14u);
    assert(plan0.row_image_mask[9] == 0u && plan0.row_image_mask[10] == 1u && plan0.row_image_mask[13] == 1u);

    // Chunk 1: pos [14..32) -> overlaps pos 14..17 (eidx 4..7) + 24..27 (eidx 8..11)
    std::vector<int32_t> pos1(18);
    for (int i = 0; i < 18; ++i) pos1[static_cast<size_t>(i)] = 14 + i;
    ChunkVisionPlan plan1{};
    assert(plan_chunk_vision_injection(prompt.data() + 14, pos1.data(), 18, desc, true, plan1, &err));
    assert(plan1.chunk_rows.size() == 8u);
    assert(plan1.chunk_rows[0] == 0u && plan1.embed_indices[0] == 4u);
    assert(plan1.chunk_rows[4] == 10u && plan1.embed_indices[4] == 8u);
    assert(plan1.chunk_rows[7] == 13u && plan1.embed_indices[7] == 11u);
    assert(plan1.row_image_mask[0] == 1u && plan1.row_image_mask[4] == 0u && plan1.row_image_mask[10] == 1u);

    // Unsorted positions fail closed
    std::vector<uint32_t> bad_pos = h_pos;
    std::swap(bad_pos[2], bad_pos[3]);
    VisionInjectDesc bad_desc = desc;
    bad_desc.h_positions = bad_pos.data();
    assert(!plan_chunk_vision_injection(prompt.data(), pos0.data(), 14, bad_desc, true, plan0, &err));

    // Missing device pointer fails closed when required
    VisionInjectDesc null_dev = desc;
    null_dev.d_embeds_bf16 = nullptr;
    assert(!plan_chunk_vision_injection(prompt.data(), pos0.data(), 14, null_dev, true, plan0, &err));

    std::printf("[PASS] test_span_validator_and_chunk_injection (text-only no-op, cross-chunk split, fail-closed)\n");
}

static void test_cpu_ref_ops() {
    // 1. 2D split-half RoPE orthogonality and (h, w) separation
    std::vector<float> cos_t, sin_t;
    cpu_ref::rope_cos_sin_2d(4u, 5u, 32u, 10000.0f, cos_t, sin_t);
    assert(cos_t.size() == 20u * 32u);
    // Patch (0, 0) must have cos=1, sin=0 everywhere
    for (uint32_t j = 0u; j < 32u; ++j) {
        assert(std::fabs(cos_t[j] - 1.0f) < 1e-6f);
        assert(std::fabs(sin_t[j]) < 1e-6f);
    }
    // Patch (0, 3): h=0 -> first 16 freqs are 0 (cos=1, sin=0); w=3 -> second 16 freqs non-zero
    for (uint32_t j = 0u; j < 16u; ++j) {
        assert(std::fabs(cos_t[3u * 32u + j] - 1.0f) < 1e-6f);
        assert(std::fabs(sin_t[3u * 32u + j]) < 1e-6f);
    }
    assert(std::fabs(cos_t[3u * 32u + 16u] - std::cos(3.0f)) < 1e-6f);
    assert(std::fabs(sin_t[3u * 32u + 16u] - std::sin(3.0f)) < 1e-6f);

    // Norm preservation of split-half rotary
    std::vector<float> q(20u * 2u * 64u);
    for (size_t i = 0u; i < q.size(); ++i) q[i] = cpu_ref::r_bf16(std::sin(static_cast<float>(i) * 0.17f));
    double norm_before = 0.0;
    for (float v : q) norm_before += double(v) * double(v);
    cpu_ref::apply_rotary_split_half(q, 20u, 2u, 64u, cos_t, sin_t);
    double norm_after = 0.0;
    for (float v : q) norm_after += double(v) * double(v);
    assert(std::fabs(norm_after - norm_before) / norm_before < 1e-2);

    // 2. 3x3 zero-padded aligner unfold on non-multiple-of-3 grid (4x5, C=4 -> 2x2 tiles, cols=36)
    const uint32_t nh = 4u, nw = 5u, C = 4u;
    std::vector<float> feat(nh * nw * C);
    for (uint32_t r = 0u; r < nh; ++r) {
        for (uint32_t c = 0u; c < nw; ++c) {
            for (uint32_t ch = 0u; ch < C; ++ch) {
                feat[(r * nw + c) * C + ch] = float((r + 1u) * 100u + (c + 1u) * 10u + ch + 1u);
            }
        }
    }
    std::vector<float> unfolded;
    cpu_ref::aligner_unfold(feat, unfolded, nh, nw, C, 3u);
    assert(unfolded.size() == 4u * 36u);
    // Tile (1, 1) covers sr in {3,4(pad),5(pad)}, sc in {3,4,5(pad)}:
    // Only (dr=0, dc=0 -> sr=3,sc=3) and (dr=0, dc=1 -> sr=3,sc=4) are non-zero!
    const float* t11 = unfolded.data() + 3u * 36u;
    for (uint32_t ch = 0u; ch < C; ++ch) {
        assert(t11[ch * 9u + 0u] == float(4u * 100u + 4u * 10u + ch + 1u));
        assert(t11[ch * 9u + 1u] == float(4u * 100u + 5u * 10u + ch + 1u));
        for (uint32_t k = 2u; k < 9u; ++k) {
            assert(t11[ch * 9u + k] == 0.0f);
        }
    }

    // 3. Span assembly: [image_start] + ([row] * w + [image_newline]) * h + [image_end]
    const uint32_t D = 8u;
    std::vector<float> aligner_rows(4u * D);
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t d = 0u; d < D; ++d) aligner_rows[i * D + d] = float(10u + i);
    }
    std::vector<float> s_emb(D, 1.0f), nl_emb(D, 2.0f), e_emb(D, 3.0f), span;
    cpu_ref::assemble_image_span(aligner_rows, s_emb, nl_emb, e_emb, span, 2u, 2u, D);
    assert(span.size() == 8u * D);
    const float expected_row_vals[8] = {1.0f, 10.0f, 11.0f, 2.0f, 12.0f, 13.0f, 2.0f, 3.0f};
    for (uint32_t r = 0u; r < 8u; ++r) {
        assert(span[r * D] == expected_row_vals[r]);
    }

    // 4. Verify fail-closed pack verifier on missing file
    std::string err;
    VisionPackSummary sum{};
    assert(!verify_vision_pack_host("/nonexistent/vision_1214.ds41", &sum, &err));
    assert(!err.empty());
    static_assert(VisionConfig1214::kExpectedTensors == 266u);
    static_assert(VisionConfig1214::kExpectedBytes == 970536960ULL);

    std::printf("[PASS] test_cpu_ref_ops (2D RoPE, 3x3 padded unfold, span assembly, fail-closed verifier)\n");
}

static void test_engram_image_boundary_masking() {
    // Prompt: [10, 20, 30, 129264, 129264, 129264, 40, 50, 60, 70]
    constexpr int32_t IMG = ds41::kImageTokenId;
    constexpr int64_t PAD = ds41::kEngramPadTokenId;
    const std::vector<int32_t> toks = {10, 20, 30, IMG, IMG, IMG, 40, 50, 60, 70};
    const int M = static_cast<int>(toks.size());

    auto eval = [&](int m, bool mask_vision_boundary, int64_t out[4]) {
        build_engram_toks4_with_image_boundary(
            static_cast<int64_t>(toks[static_cast<size_t>(m)]),
            [&](int sh) noexcept -> int64_t {
                const int p = m - sh;
                return (p >= 0) ? static_cast<int64_t>(toks[static_cast<size_t>(p)]) : PAD;
            },
            out,
            mask_vision_boundary);
    };

    int64_t t4[4]{};
    // --- A. Stock text-only (`mask_vision_boundary = false`): 129264 is an ordinary token (0-ULP v0.6.0)! ---
    eval(2, false, t4);
    assert(t4[0] == 30 && t4[1] == 20 && t4[2] == 10 && t4[3] == PAD);
    eval(3, false, t4);
    assert(t4[0] == IMG && t4[1] == 30 && t4[2] == 20 && t4[3] == 10);
    eval(5, false, t4);
    assert(t4[0] == IMG && t4[1] == IMG && t4[2] == IMG && t4[3] == 30);
    eval(6, false, t4);
    assert(t4[0] == 40 && t4[1] == IMG && t4[2] == IMG && t4[3] == IMG);
    eval(7, false, t4);
    assert(t4[0] == 50 && t4[1] == 40 && t4[2] == IMG && t4[3] == IMG);

    // --- B. Vision enabled (`mask_vision_boundary = true`): stop lookback at 129264 ---
    eval(2, true, t4);
    assert(t4[0] == 30 && t4[1] == 20 && t4[2] == 10 && t4[3] == PAD);
    // Image rows: all lookbacks padded
    for (int m = 3; m <= 5; ++m) {
        eval(m, true, t4);
        assert(t4[0] == IMG && t4[1] == PAD && t4[2] == PAD && t4[3] == PAD);
    }
    // Text immediately after image (pos 6): sh=1 hits IMG -> sh=1,2,3 ALL padded!
    eval(6, true, t4);
    assert(t4[0] == 40 && t4[1] == PAD && t4[2] == PAD && t4[3] == PAD);
    // Text 2 steps after image (pos 7): sh=1 is 40, sh=2 hits IMG -> sh=2,3 padded!
    eval(7, true, t4);
    assert(t4[0] == 50 && t4[1] == 40 && t4[2] == PAD && t4[3] == PAD);
    // Text 3 steps after image (pos 8): sh=1 is 50, sh=2 is 40, sh=3 hits IMG -> sh=3 padded!
    eval(8, true, t4);
    assert(t4[0] == 60 && t4[1] == 50 && t4[2] == 40 && t4[3] == PAD);
    // Text 4 steps after image (pos 9): full 4-gram of text tokens (no image in window)
    eval(9, true, t4);
    assert(t4[0] == 70 && t4[1] == 60 && t4[2] == 50 && t4[3] == 40);

    // Draft-prefetch incremental builder: stock (false) preserves IMG; vision (true) stops at IMG!
    const int64_t hist_img[3] = {IMG, 30, 20}; // raw history where pos-1 is IMG
    const int64_t hist_pad[3] = {PAD, PAD, PAD}; // already stopped at IMG during snapshot
    const int32_t draft_toks[3] = {50, 60, 70};
    int64_t inc[4]{};
    // Stock (false):
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, -1, inc, false);
    assert(inc[0] == 40 && inc[1] == IMG && inc[2] == 30 && inc[3] == 20);
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, 0, inc, false);
    assert(inc[0] == 50 && inc[1] == 40 && inc[2] == IMG && inc[3] == 30);
    // Vision (true):
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, -1, inc, true);
    assert(inc[0] == 40 && inc[1] == PAD && inc[2] == PAD && inc[3] == PAD);
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, 0, inc, true);
    assert(inc[0] == 50 && inc[1] == 40 && inc[2] == PAD && inc[3] == PAD);
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, 1, inc, true);
    assert(inc[0] == 60 && inc[1] == 50 && inc[2] == 40 && inc[3] == PAD);
    ds41::engram_dpf::build_incremental_toks4(hist_pad, 40, draft_toks, 1, 0, 1, inc, true);
    assert(inc[0] == 60 && inc[1] == 50 && inc[2] == 40 && inc[3] == PAD);
    ds41::engram_dpf::build_incremental_toks4(hist_img, 40, draft_toks, 1, 0, 2, inc, true);
    assert(inc[0] == 70 && inc[1] == 60 && inc[2] == 50 && inc[3] == 40);

    // Exact 4-gram dedup plan: stock (false) distinguishes different prefixes before IMG;
    // vision (true) merges image-boundary-padded identical suffixes!
    std::vector<int32_t> slots(128, 0), pos(128), batch(128, 99);
    for (int i = 0; i < 128; ++i) pos[static_cast<size_t>(i)] = i;
    // Different prefixes before two image boundaries, identical token 40 right after IMG:
    batch[2] = 11; batch[3] = 22; batch[4] = 33; batch[5] = IMG; batch[6] = 40;
    batch[12] = 77; batch[13] = 88; batch[14] = 91; batch[15] = IMG; batch[16] = 40;
    ds41::engram_dedup_p24d::EngramDedupPlan dedup_stock{};
    ds41::engram_dedup_p24d::build_exact_4gram_dedup_plan(
        slots.data(), batch.data(), pos.data(), 128, 0, 128, /*env_mode=*/1, false, dedup_stock,
        ds41::engram_dedup_p24d::EngramDedupConfig{}, /*mask_vision_boundary=*/false);
    assert(dedup_stock.active);
    // Stock: pos 6 has [40, IMG, 33, 22] != pos 16 [40, IMG, 91, 88] -> MUST NOT merge!
    assert(dedup_stock.row_to_unique[6] != dedup_stock.row_to_unique[16]);
    assert(dedup_stock.row_to_unique[5] != dedup_stock.row_to_unique[15]);

    ds41::engram_dedup_p24d::EngramDedupPlan dedup_vis{};
    ds41::engram_dedup_p24d::build_exact_4gram_dedup_plan(
        slots.data(), batch.data(), pos.data(), 128, 0, 128, /*env_mode=*/1, false, dedup_vis,
        ds41::engram_dedup_p24d::EngramDedupConfig{}, /*mask_vision_boundary=*/true);
    assert(dedup_vis.active);
    // Vision: both pos 6 and pos 16 follow IMG with token 40 -> identical [40, PAD, PAD, PAD] 4-gram!
    assert(dedup_vis.row_to_unique[6] == dedup_vis.row_to_unique[16]);
    // Both pos 5 and pos 15 are IMG -> identical [IMG, PAD, PAD, PAD]
    assert(dedup_vis.row_to_unique[5] == dedup_vis.row_to_unique[15]);
    (void)M;

    std::printf("[PASS] test_engram_image_boundary_masking (stock=false + vision=true across prefill, lookahead, draft-prefetch, dedup)\n");
}

static void test_bias_vl_row_mapping_4000_ced_and_cyclic4() {
    // 4,000-token prompt with an early image (pos 100..283) AND a late image (pos 3600..3783).
    constexpr int M_orig = 4000;
    std::vector<uint8_t> mask(M_orig, 0u);
    for (int i = 100; i < 284; ++i) mask[static_cast<size_t>(i)] = 1u;
    for (int i = 3600; i < 3784; ++i) mask[static_cast<size_t>(i)] = 1u;

    auto ced_win_tail = [](int L) noexcept -> int {
        return 128 + 127 * (39 - L);
    };
    auto ced_compute_tail = [&](int L) noexcept -> int {
        return (L == 39) ? 1 : ced_win_tail(L + 1);
    };

    int total_checked = 0;
    for (int L = 20; L < 40; ++L) {
        const int M_in = std::min(M_orig, ced_win_tail(L));
        const int cur_off = M_orig - M_in;
        const int M_q = std::min(M_in, ced_compute_tail(L));
        const int c4_q_off = cur_off + (M_in - M_q);

        // 1. Contiguous CED-trimmed (non-SP) + terminal L39 moe_first
        {
            const int moe_first = (L == 39) ? (M_q - 1) : 0;
            const int moe_rows = M_q - moe_first;
            const auto mp = compute_vision_router_mask_map(
                /*sp_active=*/false, /*sp_cyclic4=*/false, c4_q_off, moe_first, /*sp_ro=*/0, /*rank=*/0);
            for (int m = 0; m < moe_rows; ++m) {
                const int orig = mp.orig_row(m);
                const int expected = c4_q_off + moe_first + m;
                assert(orig == expected);
                assert(orig >= 0 && orig < M_orig);
                const uint8_t expected_vl = ((orig >= 100 && orig < 284) || (orig >= 3600 && orig < 3784)) ? 1u : 0u;
                assert(mask[static_cast<size_t>(orig)] == expected_vl);
                ++total_checked;
            }
        }

        // 2. Cyclic-4 SP across all 4 ranks (verifies exact partition & zero mis-classifications!)
        {
            std::vector<int> seen(M_orig, 0);
            for (int R = 0; R < 4; ++R) {
                const int l_start = vision_c4_l_start(c4_q_off, R);
                const int l_end   = (M_orig <= R) ? 0 : ((M_orig - R + 3) >> 2);
                const int m_sp    = std::max(0, l_end - l_start);
                const auto mp = compute_vision_router_mask_map(
                    /*sp_active=*/true, /*sp_cyclic4=*/true, c4_q_off, /*activation_row=*/0, /*sp_ro=*/0, R);
                for (int m = 0; m < m_sp; ++m) {
                    const int orig = mp.orig_row(m);
                    assert(orig == 4 * (l_start + m) + R);
                    assert((orig & 3) == R);
                    assert(orig >= c4_q_off && orig < M_orig);
                    const uint8_t expected_vl = ((orig >= 100 && orig < 284) || (orig >= 3600 && orig < 3784)) ? 1u : 0u;
                    assert(mask[static_cast<size_t>(orig)] == expected_vl);
                    seen[static_cast<size_t>(orig)]++;
                    ++total_checked;
                }
            }
            for (int row = 0; row < M_orig; ++row) {
                assert(seen[static_cast<size_t>(row)] == (row >= c4_q_off ? 1 : 0));
            }
        }
    }
    std::printf("[PASS] test_bias_vl_row_mapping_4000_ced_and_cyclic4 (L20..L39, %d router rows exact)\n", total_checked);
}

static void test_narrow_grids_caps_checkpoint_and_agreement() {
    // 1. Narrow landscape & portrait grids MUST pass BOTH planner AND span validator!
    const std::pair<uint32_t, uint32_t> narrow[] = {
        {8000u, 100u}, {100u, 8000u}, {16384u, 1u}, {1u, 16384u},
    };
    for (const auto& [w, h] : narrow) {
        ImageGridPlan plan{};
        assert(plan_image_grid_1214(w, h, plan));
        VisionGrid1214 g{plan.n_vit_h, plan.n_vit_w};
        assert(g.valid());
        std::vector<int32_t> prompt(plan.span_tokens + 4u, 10);
        for (uint32_t k = 0u; k < plan.span_tokens; ++k) prompt[2u + k] = ds41::kImageTokenId;
        ImageSpanMeta span{plan.n_vit_h, plan.n_vit_w, plan.n_llm_h, plan.n_llm_w, 2u, plan.span_tokens};
        std::string err;
        assert(validate_vl_image_spans(prompt.data(), prompt.size(), &span, 1u, &err));
    }

    // 2. Limits of a request: 1,024 images. Their tokens do not count here, because most of them may lie in the reused prefix.
    //    What a request brings itself: 128 images with 26,214 tokens, whose rows fill the slab cap (28 x 968 is above), and
    //    256 MiB of pixels.
    {
        ImageGridPlan plan{};
        assert(plan_image_grid_1214(3840u, 2160u, plan));
        const uint32_t s = plan.span_tokens; // ~1000 tokens
        const size_t n_imgs = (kVisionMaxTokensPerReq / s) + 1u;
        assert(kVisionMaxTokensPerReq == 26214u && n_imgs == 28u && n_imgs <= kVisionMaxImagesPerReq);
        const uint64_t patches = uint64_t(plan.n_vit_h) * plan.n_vit_w;
        const auto fit = [](uint64_t images, uint64_t rows, uint64_t pixels, uint32_t mib = 0u) { return NewImages{images, rows, pixels, 1u}.fit_at_once(mib); };
        assert(fit(27u, 27u * s, 0u) && !fit(28u, 28u * s, 0u));
        assert(fit(26u, 26214u, 0u) && !fit(26u, 26215u, 0u) && fit(128u, 128u * 184u, 0u) && !fit(129u, 129u * 184u, 0u));
        assert(fit(27u, 27u * s, 13u * patches) && !fit(27u, 27u * s, 14u * patches));
        assert((NewImages{27u, 27u * s, 14u * patches}.allowed()));
        // More RAM free after the start: 60 full HD images with 58,080 tokens, up to 216 of them, and never less than before.
        assert(vision_row_limit(0u) == kVisionMinRowLimitBytes && vision_row_limit(2559u) == kVisionMinRowLimitBytes);
        assert(vision_row_limit(2560u) == 5u * kVisionRowLimitUnitBytes && vision_row_limit(23000u) == kVisionMaxRowLimitBytes);
        for (uint64_t mib = 2048u; mib <= 40000u; mib += 61u) assert(5u * vision_row_limit(mib) <= (mib << 20)); // four times for the submit, once for the server
        assert(vision_tokens_in(vision_row_limit(23000u)) == 209715u && vision_tokens_in(vision_row_limit(4736u)) >= 60u * 968u);
        assert(NewImages({60u, 60u * 968u, 0u, 60u}).fit_at_once(256u, 209715u) && !NewImages({60u, 60u * 968u, 0u, 60u}).fit_at_once(256u));
        assert(!NewImages({129u, 129u * 184u, 0u, 0u}).allowed(209715u));
        // A server that was told to take more: 27 full HD images at once with 512 MiB. The other limits stay.
        ImageGridPlan full{};
        assert(plan_image_grid_1214(1920u, 1080u, full) && full.span_tokens == 968u);
        const uint64_t hd = uint64_t(full.n_vit_h) * full.n_vit_w;
        assert(fit(13u, 13u * 968u, 13u * hd, 256u) && !fit(14u, 14u * 968u, 14u * hd, 256u) && !fit(14u, 14u * 968u, 14u * hd));
        assert(fit(27u, 27u * 968u, 27u * hd, 512u) && !fit(27u, 27u * 968u, 27u * hd, 500u));
        assert(!fit(28u, 28u * 968u, 0u, 1024u));
        assert((NewImages{26u, 26u * 968u, 26u * hd, 0u}.fit_at_once(256u))); // it has them all already
        // Pre-admission gate rejects pixel-cap violations before live-RAM eviction (400 instead of evicting parked chats),
        // including deferred cache verification in async mode while keeping ordinary async encoder jobs exempt.
        assert(precheck_new_images(NewImages{14u, 14u * 968u, 14u * hd, 14u}, 256u) == AdmitPrecheck::kPixelsExceedCap);
        assert(precheck_new_images(NewImages{13u, 13u * 968u, 13u * hd, 13u}, 256u) == AdmitPrecheck::kOk);
        assert(precheck_new_images(NewImages{14u, 14u * 968u, 14u * hd, 0u}, 256u) == AdmitPrecheck::kOk);
        assert(precheck_new_images(NewImages{129u, 129u * 184u, 0u, 129u}, 256u) == AdmitPrecheck::kTooManyOrRows);
        assert(!image_counts_toward_host_pixels(/*has_patches=*/false, /*has_features=*/false, /*async=*/true, /*verify=*/false));
        assert(image_counts_toward_host_pixels(/*has_patches=*/false, /*has_features=*/false, /*async=*/true, /*verify=*/true));
        assert(image_counts_toward_host_pixels(/*has_patches=*/false, /*has_features=*/false, /*async=*/false, /*verify=*/false));
        assert(!image_counts_toward_host_pixels(/*has_patches=*/false, /*has_features=*/true, /*async=*/true, /*verify=*/true));
        assert(image_counts_toward_host_pixels(/*has_patches=*/true, /*has_features=*/true, /*async=*/true, /*verify=*/true));
        // Simulate 76 cached 544x544 images with verify=true in async mode (260 MiB > 256 MiB cap):
        // precheck MUST reject before any RAM eviction!
        {
            const uint64_t p544 = 39u * 39u;
            NewImages async_verify{};
            NewImages async_plain{};
            for (int i = 0; i < 76; ++i) {
                ++async_verify.images; async_verify.rows += 184u; ++async_verify.missing;
                if (image_counts_toward_host_pixels(false, false, true, true)) async_verify.patches += p544;
                ++async_plain.images; async_plain.rows += 184u; ++async_plain.missing;
                if (image_counts_toward_host_pixels(false, false, true, false)) async_plain.patches += p544;
            }
            assert(precheck_new_images(async_verify, 256u) == AdmitPrecheck::kPixelsExceedCap);
            assert(precheck_new_images(async_plain, 256u) == AdmitPrecheck::kOk);
        }
        std::vector<int32_t> prompt(n_imgs * s + 16u, ds41::kImageTokenId);
        std::vector<ImageSpanMeta> spans;
        for (size_t i = 0u; i < n_imgs; ++i) {
            spans.push_back({plan.n_vit_h, plan.n_vit_w, plan.n_llm_h, plan.n_llm_w,
                             static_cast<uint32_t>(i * s), s});
        }
        std::string err;
        assert(validate_vl_image_spans(prompt.data(), prompt.size(), spans.data(), spans.size(), &err));

        const VisionGrid1214 small{39u, 39u}; // 184 tokens
        const uint32_t len = num_image_tokens(13u, 13u);
        prompt.assign((kVisionMaxImagesPerReq + 1u) * len, ds41::kImageTokenId);
        spans.clear();
        for (uint32_t i = 0u; i <= kVisionMaxImagesPerReq; ++i) spans.push_back({small.n_vit_h, small.n_vit_w, 13u, 13u, i * len, len});
        assert(!validate_vl_image_spans(prompt.data(), prompt.size(), spans.data(), spans.size(), &err));
        assert(validate_vl_image_spans(prompt.data(), prompt.size(), spans.data(), kVisionMaxImagesPerReq, &err));
    }

    // 3. Checkpoint SHA-256 verification (matching passes; mismatch & synthetic fail closed)
    {
        uint8_t lm_sha[32]{};
        uint8_t vis_sha[32]{};
        uint8_t zero_sha[32]{};
        for (int i = 0; i < 32; ++i) { lm_sha[i] = static_cast<uint8_t>(i + 1); vis_sha[i] = lm_sha[i]; }
        std::string err;
        assert(verify_vision_checkpoint_match(vis_sha, lm_sha, false, &err));
        vis_sha[0] ^= 0xFFu;
        assert(!verify_vision_checkpoint_match(vis_sha, lm_sha, false, &err));
        assert(!verify_vision_checkpoint_match(zero_sha, zero_sha, false, &err));
        assert(verify_vision_checkpoint_match(zero_sha, lm_sha, /*allow_synthetic=*/true, &err));
    }

    // 4. StartupAgreement vision folding distinguishes (vision_enabled, has_bias_vl)
    {
        const uint64_t base = 0x123456789ABCDEF0ULL;
        const uint64_t d00 = ds41::fold_vision_startup_agreement(base, false, false);
        const uint64_t d01 = ds41::fold_vision_startup_agreement(base, false, true);
        const uint64_t d10 = ds41::fold_vision_startup_agreement(base, true,  false);
        const uint64_t d11 = ds41::fold_vision_startup_agreement(base, true,  true);
        assert(d00 != d01 && d00 != d10 && d00 != d11 && d01 != d10 && d01 != d11 && d10 != d11);
    }

    std::printf("[PASS] test_narrow_grids_caps_checkpoint_and_agreement\n");
}

static void test_cublas_library_choice() {
    const std::vector<std::string> usual = {
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
    };
    assert(cublas_library_candidates(nullptr) == usual);
    assert(cublas_library_candidates("") == usual);
    // The folder of DS41_CUDA_LIB_DIR comes first, the usual places stay behind it.
    auto with_dir = usual;
    with_dir.insert(with_dir.begin(), "/opt/cuda-13.5/lib64/libcublas.so.13");
    assert(cublas_library_candidates("/opt/cuda-13.5/lib64") == with_dir);

    // Same version, in one folder or two: nothing to say.
    assert(cublas_pair_warning("/a/libcublas.so.13.1.1.3", "/a/libcublasLt.so.13.1.1.3", 130101u).empty());
    assert(cublas_pair_warning("/a/libcublas.so.13.1.1.3", "/b/libcublasLt.so.13", 130101u).empty());
    assert(cublas_pair_warning("/a/libcublas.so.13.11.0.59", "/a/libcublasLt.so.13.11.0.59", 131100u).empty());
    // Copies without the numbers in one folder, or nothing known: no guess.
    assert(cublas_pair_warning("/a/libcublas.so.13", "/a/libcublasLt.so.13", 131100u).empty());
    assert(cublas_pair_warning("", "/a/libcublasLt.so.13", 130101u).empty());
    assert(cublas_pair_warning("/a/libcublas.so.13.0.2.14", "", 130101u).empty());
    assert(cublas_pair_warning("/a/libcublas.so.13.0.2.14", "/a/libcublasLt.so.13", 0u).empty());
    // Different versions, also in one folder: both files and the way out are named.
    for (const char* lt : {"/a/libcublasLt.so.13.1.1.3", "/b/libcublasLt.so.13"}) {
        const std::string w = cublas_pair_warning("/a/libcublas.so.13.0.2.14", lt, 130101u);
        for (const std::string part : {"/a/libcublas.so.13.0.2.14", lt, "130101", " have different versions", "DS41_CUDA_LIB_DIR"})
            assert(w.find(part) != std::string::npos);
    }
    assert(!cublas_pair_warning("/a/libcublas.so.13.1.1.3", "/b/libcublasLt.so.13.11.0.59", 131100u).empty());
    assert(cublas_pair_warning("/a/libcublas.so.13", "/b/libcublasLt.so.13", 130101u).find(" may have different versions") != std::string::npos);

    // Which one is taken. Fake libraries by path; as with dlopen, a bare name returns a library of that name that is open already.
    struct Fake { std::string file; bool complete; };
    const auto pick = [](const char* dir, const std::map<std::string, Fake>& disk, std::string* warning) {
        std::vector<std::string> open_now, tried;
        void* const lib = choose_cublas(dir, [&](const std::string& path, std::string* w) -> void* {
            tried.push_back(path);
            const auto it = disk.find(path);
            std::string file = it == disk.end() ? "" : it->second.file;
            if (path == "libcublas.so.13" && !open_now.empty()) file = open_now.back();
            if (file.empty() || (it != disk.end() && !it->second.complete)) return nullptr;
            *w = cublas_pair_warning(file, "/lt/libcublasLt.so.13.1.1.3", file.find(".so.12") == std::string::npos ? 130101u : 120900u);
            open_now.push_back(file);
            return &open_now;
        }, [&](void*) { open_now.pop_back(); }, warning);
        assert(open_now.size() == (lib ? 1u : 0u)); // nothing stays open behind the chosen one
        assert(!lib || warning->empty() == (open_now[0].find("13.0.2") == std::string::npos && open_now[0].find("13.11") == std::string::npos));
        return lib ? open_now[0] : std::string();
    };
    const char* const dir = "/f";
    const std::string in_dir = "/f/libcublas.so.13", bare = "libcublas.so.13", far = "/usr/local/cuda/lib64/libcublas.so.13";
    const Fake good_dir{"/f/libcublas.so.13.1.1.3", true}, old_dir{"/f/libcublas.so.13.0.2.14", true}, broken{"/f/libcublasLt.so.13", false};
    const Fake good_sys{"/s/libcublas.so.13.1.1.3", true}, old_sys{"/s/libcublas.so.13.0.2.14", true}, new_far{"/u/libcublas.so.13.11.0.59", true}, good_far{"/u/libcublas.so.13.1.1.3", true};
    const Fake twelve{"/s/libcublas.so.12.9.0.13", true};
    std::string w;
    assert(pick(dir, {{in_dir, good_dir}, {bare, good_sys}}, &w) == good_dir.file);
    assert(pick(dir, {{in_dir, good_dir}, {bare, old_sys}}, &w) == good_dir.file);
    assert(pick(dir, {{in_dir, old_dir}, {bare, good_sys}}, &w) == good_sys.file);
    assert(pick(dir, {{in_dir, old_dir}, {far, good_far}}, &w) == good_far.file);
    assert(pick(dir, {{in_dir, broken}, {bare, good_sys}}, &w) == good_sys.file);
    assert(pick(dir, {{bare, good_sys}}, &w) == good_sys.file);
    // Only wrong ones: what the usual places give, the folder's without any other.
    assert(pick(dir, {{in_dir, old_dir}, {bare, old_sys}, {far, new_far}}, &w) == old_sys.file && !w.empty());
    assert(pick(dir, {{in_dir, old_dir}, {far, new_far}}, &w) == new_far.file && !w.empty());
    assert(pick(dir, {{in_dir, old_dir}}, &w) == old_dir.file && !w.empty());
    // Version 12 never replaces a 13 that is there.
    assert(pick(dir, {{in_dir, old_dir}, {bare, old_sys}, {"libcublas.so.12", twelve}}, &w) == old_sys.file);
    assert(pick(dir, {{in_dir, old_dir}, {"libcublas.so.12", twelve}}, &w) == twelve.file);
    // Without the folder: the usual order.
    assert(pick(nullptr, {{in_dir, good_dir}, {bare, good_sys}, {far, good_far}}, &w) == good_sys.file);
    assert(pick("", {{far, good_far}, {"libcublas.so.12", twelve}}, &w) == twelve.file);
    assert(pick(nullptr, {{bare, old_sys}}, &w) == old_sys.file && !w.empty());
    assert(pick(nullptr, {}, &w).empty() && w.empty());
    assert(pick(dir, {{in_dir, broken}}, &w).empty() && w.empty());

    // Side by side with the order before DS41_CUDA_LIB_DIR counted here (the first usual one that opens, or nothing if that
    // one lacks a function), for every mix of missing, fitting, wrong and broken files.
    const auto before = [&](const std::map<std::string, Fake>& disk) {
        for (const auto& path : usual)
            if (const auto it = disk.find(path); it != disk.end()) return it->second.complete ? it->second.file : std::string();
        return std::string();
    };
    const auto fits = [](const std::string& file) { return file.find("13.0.2") == std::string::npos; };
    const auto is12 = [](const std::string& file) { return file.find(".so.12") != std::string::npos; };
    std::vector<std::string> paths = usual;
    paths.push_back(in_dir);
    std::vector<int> state(paths.size(), 0); // 0 missing, 1 broken, 2 fits, 3 version 13 that does not fit; plain .so also 4 = version 12
    size_t mixes = 0u, better = 0u;
    for (bool more = true; more;) {
        std::map<std::string, Fake> disk;
        for (size_t i = 0u; i < paths.size(); ++i) {
            const std::string at = "/" + std::to_string(i);
            const bool twelve_only = paths[i].find(".so.12") != std::string::npos;
            if (state[i] == 1) disk[paths[i]] = {at + "/broken", false};
            if (state[i] == 2) disk[paths[i]] = {at + (twelve_only ? "/libcublas.so.12.9.0.13" : "/libcublas.so.13.1.1.3"), true};
            if (state[i] == 3) disk[paths[i]] = {at + "/libcublas.so.13.0.2.14", true};
            if (state[i] == 4) disk[paths[i]] = {at + "/libcublas.so.12.9.0.13", true};
        }
        const std::string was = before(disk), unset = pick(nullptr, disk, &w), set = pick(dir, disk, &w);
        const std::string folder = state.back() == 2 ? disk[in_dir].file : std::string();
        for (const std::string& now : {unset, set}) {
            if (was.empty()) continue;                           // nothing worked before
            assert(!now.empty());
            if (now == was) continue;
            assert(fits(now) && (!is12(now) || is12(was)));      // another one only if it fits, version 12 never instead of a 13
        }
        if (!was.empty() && fits(was)) assert(unset == was && set == (folder.empty() ? was : folder));
        if (!was.empty() && !fits(was) && fits(set)) ++better;
        ++mixes;
        more = false;
        for (size_t i = 0u; i < state.size() && !more; ++i) {
            const size_t n = paths[i].size();
            const int kinds = paths[i].compare(n - 3u, 3u, ".12") == 0 ? 3 : paths[i].compare(n - 3u, 3u, ".so") == 0 ? 5 : 4;
            state[i] = (state[i] + 1) % kinds;
            more = state[i] != 0;
        }
    }
    assert(mixes == 14400u && better > 0u);

    std::printf("[PASS] test_cublas_library_choice\n");
}

int main() {
    test_grid_planner_1214();
    test_span_validator_and_chunk_injection();
    test_cpu_ref_ops();
    test_engram_image_boundary_masking();
    test_bias_vl_row_mapping_4000_ced_and_cyclic4();
    test_narrow_grids_caps_checkpoint_and_agreement();
    test_cublas_library_choice();
    std::printf("ALL v0.7 Native Vision host tests PASSED!\n");
    return 0;
}
