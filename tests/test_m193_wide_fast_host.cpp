// tests/test_m193_wide_fast_host.cpp — Host verification for M = 193..512 ordinary-decode
// local fused QKV-A/post-norms/wq_b+RoPE, BF16 router gate opt, and eager packed target-head
// candidate transfer (0-ULP / BINV=1 lossless, zero new env flags).
#include "ds41_config.h"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_tp_layout.hpp"
#include "ds41_wide_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::wide_decode;
namespace m192 = ds41::m192_fast;

int g_checks = 0;
int g_fail   = 0;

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

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static void test_wide_local_qkv_predicate() {
    // 1. Exact M range across decode_max_m caps (192, 256, 384, 512, 1024).
    for (int cap : {192, 256, 384, 512, 1024}) {
        const int eff_cap = std::min(cap, kWideDecodeMaxM);
        for (int m = 0; m <= 600; ++m) {
            const bool want = (m >= 193 && m <= eff_cap);
            CHECK(wide_local_qkv_eligible(m192::kDefaultMask, m, cap,
                                          /*forward_is_prefill=*/false,
                                          /*force_prefill_kernels=*/false,
                                          /*sp_active=*/false,
                                          /*binv_exact=*/true,
                                          /*prefill_attn_opt=*/true) == want,
                  "cap=%d M=%d wide_local_qkv_eligible mismatch", cap, m);
        }
    }

    // 2. Explicit boundary points M = 192, 193, 256, 384, 512, 513.
    CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, 192, 512, false, false, false, true, true),
          "M=192 must stay on legacy <=192 path");
    for (int m : {193, 256, 384, 512}) {
        CHECK(wide_local_qkv_eligible(m192::kDefaultMask, m, 512, false, false, false, true, true),
              "M=%d must be eligible at decode_max_m=512", m);
    }
    CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, 513, 1024, false, false, false, true, true),
          "M=513 must never be eligible for ordinary decode");

    // 2b. Wide-Verify transaction mode (`wide_forward_active = true`): unlocks M = 193..min(wide_row_cap, 2048)
    //     even when legacy decode_max_m = 192, while strictly capping at 2048.
    for (int wcap : {0, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096}) {
        const int eff_wcap = std::min(wcap, kWideVerifyFastMaxM);
        for (int m : {0, 1, 192, 193, 256, 384, 512, 513, 768, 769, 1024, 1025, 1536, 2048, 2049}) {
            const bool want = (m >= 193 && m <= eff_wcap);
            CHECK(wide_local_qkv_eligible(m192::kDefaultMask, m, /*decode_max_m=*/192,
                                          false, false, false, true, true,
                                          /*wide_forward_active=*/true, wcap) == want,
                  "wide_verify wcap=%d M=%d wide_local_qkv_eligible mismatch", wcap, m);
        }
    }
    for (int m : {513, 768, 1024}) {
        CHECK(!wide_local_qkv_eligible(0u, m, 192, false, false, false, true, true, true, 1024),
              "wide_verify M=%d m192=0 veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask & ~m192::kQkv, m, 192, false, false, false, true, true, true, 1024),
              "wide_verify M=%d ~kQkv veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 192, true, false, false, true, true, true, 1024),
              "wide_verify M=%d forward_is_prefill veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 192, false, true, false, true, true, true, 1024),
              "wide_verify M=%d force_prefill veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 192, false, false, true, true, true, true, 1024),
              "wide_verify M=%d sp_active veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 192, false, false, false, false, true, true, 1024),
              "wide_verify M=%d BINV=0 veto", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 192, false, false, false, true, false, true, 1024),
              "wide_verify M=%d prefill_attn_opt=false veto", m);
    }

    // 3. Every safety/kill-switch veto independently disables wide local QKV.
    for (int m : {193, 256, 384, 512}) {
        CHECK(!wide_local_qkv_eligible(0u, m, 512, false, false, false, true, true),
              "DS41_DECODE_M192_FAST=0 must disable wide local QKV at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask & ~m192::kQkv, m, 512, false, false, false, true, true),
              "clearing kQkv must disable wide local QKV at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 512, true, false, false, true, true),
              "forward_is_prefill must veto at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 512, false, true, false, true, true),
              "force_prefill_kernels must veto at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 512, false, false, true, true, true),
              "sp_active must veto at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 512, false, false, false, false, true),
              "BINV=0 must veto at M=%d", m);
        CHECK(!wide_local_qkv_eligible(m192::kDefaultMask, m, 512, false, false, false, true, false),
              "prefill_attn_opt=false must veto at M=%d", m);
    }

    // 4. QKV row-sharding must remain strictly <= 192 across all W = 1..4 (never sharded at M = 193..512).
    for (int w : {1, 2, 3, 4}) {
        for (int m : {193, 256, 384, 512}) {
            CHECK(!ds41::sharded::should_shard_qkv(w, m, ds41::kQLoraRank, ds41::kHeadDim,
                                                   /*has_allgather=*/true, /*ring_ag=*/true,
                                                   /*sp_active=*/false, /*wide=*/true),
                  "W=%d M=%d QKV sharding must remain OFF above 192", w, m);
        }
    }

    // 5. Verify TP head geometry alignment for 128x128 fused wq_b+RoPE across W = 1..4 and all ranks.
    static_assert((ds41::kQLoraRank & 127) == 0 && (ds41::kHeadDim & 127) == 0 &&
                  (ds41::kHiddenSize & 63) == 0 && ds41::kHeadDim == 512);
    for (int w : {1, 2, 3, 4}) {
        for (int r = 0; r < w; ++r) {
            const auto sh = ds41::tp::attn_shard(r, w);
            const int n_local = sh.heads * ds41::kHeadDim;
            const int wqb_off_unsharded = sh.wq_b_off(false);
            const int wqb_off_sharded   = sh.wq_b_off(true);
            CHECK(sh.heads > 0 && ((n_local & 127) == 0) && ((n_local & 511) == 0),
                  "W=%d R=%d local wq_b columns=%d must be 512-aligned", w, r, n_local);
            CHECK(((wqb_off_unsharded & 511) == 0) && ((wqb_off_sharded & 511) == 0),
                  "W=%d R=%d wq_b_off must be 512-aligned for tail-64 RoPE tile alignment", w, r);
        }
    }
}

static void test_wide_router_bf16_opt_predicate() {
    for (int cap : {192, 256, 384, 512, 1024}) {
        const int eff_cap = std::min(cap, kWideDecodeMaxM);
        for (int m = 0; m <= 600; ++m) {
            const bool want = (m >= 193 && m <= eff_cap);
            CHECK(wide_router_bf16_opt_eligible(m192::kDefaultMask, m, cap,
                                                /*forward_is_prefill=*/false,
                                                /*force_prefill_kernels=*/false,
                                                /*sp_active=*/false,
                                                /*binv_exact=*/true,
                                                /*tc_decode_gemv=*/true,
                                                /*prefill_attn_opt=*/true) == want,
                  "cap=%d M=%d wide_router_bf16_opt_eligible mismatch", cap, m);
        }
    }

    for (int m : {193, 256, 384, 512}) {
        CHECK(!wide_router_bf16_opt_eligible(0u, m, 512, false, false, false, true, true, true),
              "DS41_DECODE_M192_FAST=0 must disable wide router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask & ~m192::kRouter, m, 512, false, false, false, true, true, true),
              "clearing kRouter must disable wide router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, true, false, false, true, true, true),
              "forward_is_prefill must veto router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, false, true, false, true, true, true),
              "force_prefill_kernels must veto router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, false, false, true, true, true, true),
              "sp_active must veto router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, false, false, false, false, true, true),
              "BINV=0 must veto router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, false, false, false, true, false, true),
              "tc_decode_gemv=false must veto router opt at M=%d", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 512, false, false, false, true, true, false),
              "prefill_attn_opt=false must veto router opt at M=%d", m);
    }

    // Wide-Verify M=193..1024 BF16 router eligibility + 2x stage-unrolled K-loop selector.
    for (int wcap : {0, 192, 256, 384, 512, 768, 1024, 2048}) {
        const int eff_wcap = std::min(wcap, kWideVerifyFastMaxM);
        for (int m : {0, 1, 192, 193, 256, 512, 513, 768, 769, 1024, 1025}) {
            const bool want = (m >= 193 && m <= eff_wcap);
            CHECK(wide_router_bf16_opt_eligible(m192::kDefaultMask, m, /*decode_max_m=*/192,
                                                false, false, false, true, true, true,
                                                /*wide_forward_active=*/true, wcap) == want,
                  "wide_verify wcap=%d M=%d wide_router_bf16_opt_eligible mismatch", wcap, m);
        }
    }
    for (int m : {513, 768, 1024}) {
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask & ~m192::kRouter, m, 192, false, false, false, true, true, true, true, 1024),
              "wide_verify M=%d ~kRouter veto", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 192, false, false, false, false, true, true, true, 1024),
              "wide_verify M=%d BINV=0 router veto", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 192, false, false, false, true, false, true, true, 1024),
              "wide_verify M=%d tc_decode_gemv=false router veto", m);
        CHECK(!wide_router_bf16_opt_eligible(m192::kDefaultMask, m, 192, false, false, false, true, true, false, true, 1024),
              "wide_verify M=%d prefill_attn_opt=false router veto", m);
    }
    CHECK(!wide_router_use_unroll2(false, 512, ds41::kNumRoutedExperts, ds41::kHiddenSize),
          "ordinary decode/prefill must not take wide_router_use_unroll2");
    CHECK(!wide_router_use_unroll2(true, 192, ds41::kNumRoutedExperts, ds41::kHiddenSize),
          "wide_router_use_unroll2 requires M > 192");
    for (int m : {193, 256, 512, 768, 1024}) {
        CHECK(wide_router_use_unroll2(true, m, ds41::kNumRoutedExperts, ds41::kHiddenSize),
              "wide_verify M=%d must select unroll2 BF16 router", m);
    }
    CHECK(!wide_router_use_unroll2(true, 512, ds41::kNumRoutedExperts - 1, ds41::kHiddenSize),
          "non-canonical N vetoes unroll2");
    CHECK(!wide_router_use_unroll2(true, 512, ds41::kNumRoutedExperts, ds41::kHiddenSize - 64),
          "non-canonical K vetoes unroll2");

    // Wide-Verify sized TMA W1/W3 gate (strictly wide_forward_active && !nvme_offload).
    for (int wcap : {0, 192, 256, 512, 768, 1024, 2048}) {
        const int eff_wcap = std::min(wcap, kWideVerifyFastMaxM);
        for (int m : {0, 160, 192, 193, 256, 512, 768, 769, 1024, 1025}) {
            const bool want = (m >= 193 && m <= eff_wcap);
            CHECK(wide_verify_sized_w1w3_eligible(m, wcap, 0, true, false) == want,
                  "wide_verify wcap=%d M=%d sized_w1w3 mismatch", wcap, m);
        }
    }
    CHECK(!wide_verify_sized_w1w3_eligible(512, 1024, 0, false, false),
          "ordinary decode/prefill must never enter wide_verify_sized_w1w3_eligible");
    CHECK(!wide_verify_sized_w1w3_eligible(1024, 1024, 0, true, true),
          "nvme_offload must veto wide_verify_sized_w1w3_eligible");
    CHECK(!wide_verify_sized_w1w3_eligible(1024, 1024, -1, true, false) &&
              !wide_verify_sized_w1w3_eligible(1024, 1024, ds41::kNumLayers, true, false),
          "out-of-range layer_id must veto wide_verify_sized_w1w3_eligible");

    // 64x128x64 BF16 router geometry invariants across M = 193..1024.
    static_assert((ds41::kHiddenSize & 63) == 0 && (ds41::kNumRoutedExperts & 1) == 0);
    for (int m : {193, 256, 384, 512, 768, 1024}) {
        const int gx = (ds41::kNumRoutedExperts + 127) / 128;
        const int gy = (m + 63) / 64;
        CHECK(gx == 3 && gy >= 4 && gy <= 16,
              "M=%d router 64x128 grid (%d,%d) out of expected range", m, gx, gy);
    }
}

static void test_wide_verify_g16_predicate() {
    static_assert(kWideVerifyG16MaxM == 1024);
    for (int wcap : {0, 64, 192, 256, 512, 1024, 2048}) {
        const int eff_cap = std::min(wcap, kWideVerifyG16MaxM);
        for (int m : {-1, 0, 1, 64, 192, 193, 256, 257, 512, 768, 1024, 1025}) {
            const bool want = (m >= 1 && m <= eff_cap);
            CHECK(wide_verify_g16_eligible(m, wcap) == want,
                  "wcap=%d M_head=%d wide_verify_g16_eligible mismatch", wcap, m);
        }
    }
    // At wide_row_cap=1024, M=193..1024 stays on certified tiled G16, while M>1024
    // (or non-G16 fallback) hands off to single-read BF16 Tensor Core run_wide_dense_lm_head.
    CHECK(wide_verify_g16_eligible(193, 1024) && wide_verify_g16_eligible(256, 1024) &&
              wide_verify_g16_eligible(512, 1024) && wide_verify_g16_eligible(1024, 1024),
          "M=193..1024 must keep certified tiled G16");
    CHECK(!wide_verify_g16_eligible(1025, 2048),
          "M>1024 must hand off to single-read BF16 run_wide_dense_lm_head");
}

static void test_eager_packed_lm_arg_predicate() {
    // Legacy 64-active: lm_arg_cap = 192.
    const int cap64 = std::max(ds41::kMaxVerifyRows, wormhole_high_m_limit(192, 64));
    CHECK(cap64 == 192, "legacy 64-active lm_arg_cap must be 192, got %d", cap64);
    for (int m = 0; m <= 600; ++m) {
        const bool want = (m >= 1 && m <= 192);
        CHECK(eager_packed_lm_arg_eligible(m, cap64, true, true) == want,
              "legacy cap=192 M_head=%d mismatch", m);
    }

    // Active-128: lm_arg_cap = 512.
    const int cap128 = std::max(ds41::kMaxVerifyRows, wormhole_high_m_limit(512, 128));
    CHECK(cap128 == 512, "Active-128 lm_arg_cap must be 512, got %d", cap128);
    for (int m = 0; m <= 600; ++m) {
        const bool want = (m >= 1 && m <= 512);
        CHECK(eager_packed_lm_arg_eligible(m, cap128, true, true) == want,
              "Active-128 cap=512 M_head=%d mismatch", m);
    }

    // Null buffer vetoes fail closed.
    for (int m : {1, 192, 193, 256, 384, 512}) {
        CHECK(!eager_packed_lm_arg_eligible(m, cap128, false, true),
              "null d_lm_arg_local_ must veto at M_head=%d", m);
        CHECK(!eager_packed_lm_arg_eligible(m, cap128, true, false),
              "null h_lm_arg_out_ must veto at M_head=%d", m);
    }
    CHECK(!eager_packed_lm_arg_eligible(0, cap128, true, true), "M_head=0 must veto");
    CHECK(!eager_packed_lm_arg_eligible(-1, cap128, true, true), "negative M_head must veto");
}

static void test_graph_and_eager_classification_invariance() {
    // Verify wide_decode classification and StartupAgreement remain strictly invariant
    // across M = 192, 193, 256, 384, 512 for both eager (active128_graph=false) and
    // extended-graph (active128_graph=true) modes.
    for (bool ext_graph : {false, true}) {
        for (int m : {192, 193, 256, 384, 512}) {
            ForwardClassInput in{};
            in.M = m;
            in.graph_max_m = ds41::kMaxVerifyRows;
            in.decode_max_m = 512;
            in.max_active_reqs = 128;
            in.contiguous_single_slot = false;
            in.explicit_wide_decode = (m > 192);
            in.allow_extended_graph = ext_graph;
            const ForwardClass fc = classify_forward(in);
            CHECK(!fc.is_prefill_for_win, "M=%d ext_graph=%d must stay decode", m, ext_graph ? 1 : 0);
            CHECK(fc.wide_decode == (m > 192), "M=%d wide_decode mismatch", m);
            CHECK(fc.extended_graph_eligible == (ext_graph && m > 192),
                  "M=%d extended_graph_eligible mismatch", m);
            CHECK(fc.force_eager_decode == (!ext_graph && m > 192),
                  "M=%d force_eager_decode mismatch", m);
        }
    }

    // Legacy StartupAgreement digest is untouched by these output-neutral kernel fast paths.
    constexpr uint64_t kSeed = 0x123456789ABCDEF0ULL;
    CHECK(fold_wide_decode_startup_agreement(kSeed, 64u, 192) == kSeed,
          "legacy 64-active digest must stay unchanged");
    CHECK(fold_active128_graph_startup_agreement(kSeed, 192) == kSeed,
          "legacy graph=192 digest must stay unchanged");
}

static void test_scratch_arena_buffers_for_m512() {
    // Confirm QKV/router scratch buffers in ScratchArena are 16B+ aligned and disjoint
    // across W = 1..4 for M = 512 and M = 1024 (Wide-Verify).
    for (size_t max_m : {size_t(512), size_t(1024)}) {
    for (int w : {1, 2, 3, 4}) {
        const auto dims = ds41::scratch_arena::make_runtime_scratch_dims(
            max_m, /*max_slots=*/128u, static_cast<size_t>(ds41::kMaxCtx),
            static_cast<size_t>(w));
        ds41::scratch_arena::ScratchArena arena{};
        ds41::scratch_arena::RuntimeScratchPtrs<uint16_t, uint8_t> ptrs{};
        auto dummy_alloc = [](auto**, size_t, const char*) { return true; };
        CHECK(ds41::scratch_arena::bind_runtime_scratch_arena(arena, dims, ptrs, dummy_alloc),
              "W=%d ScratchArena measure failed", w);
        std::vector<uint8_t> backing(arena.peak + ds41::scratch_arena::kAlign, 0u);
        const uintptr_t aligned = (reinterpret_cast<uintptr_t>(backing.data()) +
                                   ds41::scratch_arena::kAlign - 1u) &
                                  ~(ds41::scratch_arena::kAlign - 1u);
        CHECK(arena.begin_bind(reinterpret_cast<uint8_t*>(aligned)) &&
                  ds41::scratch_arena::bind_runtime_scratch_arena(arena, dims, ptrs, dummy_alloc),
              "W=%d ScratchArena bind failed", w);

        CHECK((reinterpret_cast<uintptr_t>(ptrs.qr) & 15u) == 0u, "W=%d qr 16B align", w);
        CHECK((reinterpret_cast<uintptr_t>(ptrs.kv_win_cur) & 15u) == 0u, "W=%d kv_win_cur 16B align", w);
        CHECK((reinterpret_cast<uintptr_t>(ptrs.q_local) & 15u) == 0u, "W=%d q_local 16B align", w);

        const uintptr_t qr_lo = reinterpret_cast<uintptr_t>(ptrs.qr);
        const uintptr_t qr_hi = qr_lo + dims.max_m * dims.q_lora_rank * sizeof(uint16_t);
        const uintptr_t kv_lo = reinterpret_cast<uintptr_t>(ptrs.kv_win_cur);
        const uintptr_t kv_hi = kv_lo + dims.max_m * dims.head_dim * sizeof(uint16_t);
        const uintptr_t ql_lo = reinterpret_cast<uintptr_t>(ptrs.q_local);
        const uintptr_t ql_hi = ql_lo + dims.max_m * dims.heads_local * dims.head_dim * sizeof(uint16_t);
        CHECK(qr_hi <= kv_lo || kv_hi <= qr_lo, "W=%d qr/kv_win_cur must be disjoint", w);
        CHECK(qr_hi <= ql_lo || ql_hi <= qr_lo, "W=%d qr/q_local must be disjoint", w);
        CHECK(kv_hi <= ql_lo || ql_hi <= kv_lo, "W=%d kv_win_cur/q_local must be disjoint", w);
    }
    }
}

static void test_runtime_wiring_invariants() {
    const std::string attn  = read_file_text("src/runtime/25_attention.cuh");
    const std::string moe   = read_file_text("src/runtime/26_moe.cuh");
    const std::string fwd   = read_file_text("src/runtime/29_decode_forward.cuh");
    const std::string init  = read_file_text("src/runtime/22_init_lifecycle.cuh");
    const std::string tiled = read_file_text("include/ds41_prefill_w1w3_tiled.cuh");
    CHECK(!attn.empty() && !moe.empty() && !fwd.empty() && !init.empty() && !tiled.empty(),
          "failed to read runtime source files");

    // 1. Attention local wide QKV-A + post-norms + wq_b+RoPE wiring (with TMA/narrow disabled for graph safety).
    CHECK(attn.find("ds41::wide_decode::wide_local_qkv_eligible(") != std::string::npos &&
              attn.find("wide_forward_in_progress_, wide_row_cap_);") != std::string::npos,
          "25_attention.cuh must pass wide_forward_in_progress_, wide_row_cap_ into wide_local_qkv_eligible");
    CHECK(attn.find("launch_prefill_wq_a_wkv_fused (wide decode)") != std::string::npos,
          "25_attention.cuh must wire wide decode fused wq_a+wkv");
    CHECK(attn.find("launch_prefill_wq_b_rope_fused (wide decode)") != std::string::npos,
          "25_attention.cuh must wire wide decode fused wq_b+RoPE");
    CHECK(attn.find("/*allow_tma=*/false, /*allow_narrow=*/false") != std::string::npos,
          "25_attention.cuh wide decode wq_a+wkv must disable TMA/narrow for graph safety");
    CHECK(attn.find("stream_, /*allow_tma=*/false),\n                            \"launch_prefill_wq_b_rope_fused (wide decode)\"") != std::string::npos,
          "25_attention.cuh wide decode wq_b+RoPE must disable TMA for graph safety");

    // 2. Router BF16 opt + unroll2 wiring (while preserving single-CTA CSR <= 192 cap).
    CHECK(moe.find("ds41::wide_decode::wide_router_bf16_opt_eligible(") != std::string::npos &&
              moe.find("env_batch_invariant_exact() > 0, tc_dec, env_prefill_attn_opt(),\n            wide_forward_in_progress_, wide_row_cap_);") != std::string::npos,
          "26_moe.cuh must pass wide_forward_in_progress_, wide_row_cap_ into wide_router_bf16_opt_eligible");
    CHECK(moe.find("ds41::wide_decode::wide_router_use_unroll2(") != std::string::npos &&
              moe.find("rsched == prs::RouterBf16Schedule::kUnroll2_64x128 || use_wide_unroll2") != std::string::npos,
          "26_moe.cuh must wire wide_router_use_unroll2 for Wide-Verify BF16 router");
    CHECK(moe.find("(router192 && tc_dec) || wide_router_opt)") != std::string::npos,
          "26_moe.cuh p13d_router_ok must include wide_router_opt");
    CHECK(moe.find("M <= m192::max_m(router192)") != std::string::npos,
          "26_moe.cuh must keep single-CTA CSR capped at <= 192");

    // 3. Wide-Verify sized TMA W1/W3 queues (whole_small_only=true) on A4/C4 & P13C, and NO s_aux_ overlap.
    CHECK(moe.find("const bool wide_sized_a4 = ds41::wide_decode::wide_verify_sized_w1w3_eligible(") != std::string::npos &&
              moe.find("const bool wide_sized_p13c = ds41::wide_decode::wide_verify_sized_w1w3_eligible(") != std::string::npos &&
              moe.find("const bool sized_p13c = wide_sized_p13c && p24d_smem_ok_") != std::string::npos,
          "26_moe.cuh must wire wide_verify_sized_w1w3_eligible with p24d_smem_ok_ into A4/C4 and P13C");
    CHECK(moe.find("wide_tx_active_ || wide_forward_in_progress_,") != std::string::npos,
          "26_moe.cuh must keep s_aux_ wide_sh overlap disabled during wide_forward_in_progress_");
    CHECK(tiled.find("(p43a || whole_small_only) && rows > 96") != std::string::npos &&
              tiled.find("(p43a || whole_small_only) ? p43a_sized_blocks(") != std::string::npos,
          "ds41_prefill_w1w3_tiled.cuh must support whole_small_only=true without altering default callers");

    // 4. Eager packed target-head candidates wired to lm_arg_cap_ (512 on Active-128)
    //    and Wide-Verify G16 cap (<=1024) with single-read BF16 run_wide_dense_lm_head fallback.
    CHECK(fwd.find("ds41::wide_decode::wide_verify_g16_eligible(M_head, wide_row_cap_)") != std::string::npos &&
              fwd.find("wide_dense_head_ready") != std::string::npos,
          "29_decode_forward.cuh must gate Wide-Verify G16 via wide_verify_g16_eligible with dense head fallback");
    CHECK(fwd.find("ds41::wide_decode::eager_packed_lm_arg_eligible(") != std::string::npos,
          "29_decode_forward.cuh must call eager_packed_lm_arg_eligible");
    CHECK(fwd.find("const bool packed = use_wide_winners || (M_head <= kDecodeGraphMaxM);") == std::string::npos,
          "29_decode_forward.cuh must not hard-clamp eager packed candidates to kDecodeGraphMaxM");
    CHECK(init.find("lm_arg_cap_ = std::max(kDecodeGraphMaxM, wide_decode_cap);") != std::string::npos,
          "22_init_lifecycle.cuh must size lm_arg_cap_ to wide_decode_cap");
}

} // namespace

int main() {
    test_wide_local_qkv_predicate();
    test_wide_router_bf16_opt_predicate();
    test_wide_verify_g16_predicate();
    test_eager_packed_lm_arg_predicate();
    test_graph_and_eager_classification_invariance();
    test_scratch_arena_buffers_for_m512();
    test_runtime_wiring_invariants();

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: test_m193_wide_fast_host (%d failures / %d checks)\n",
                     g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_m193_wide_fast_host (%d checks)\n", g_checks);
    return 0;
}
