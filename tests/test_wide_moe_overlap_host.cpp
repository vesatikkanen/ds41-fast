// tests/test_wide_moe_overlap_host.cpp — Host verification for M=193..512 shared-expert
// side-stream overlap, tight dense-expert A4 y-grid bound, and wide-CSR counter memset elision.
#include "ds41_config.h"
#include "ds41_scratch_arena.hpp"
#include "ds41_wide_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::wide_decode;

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

static WideSharedOverlapInput make_valid_overlap_input(int M) {
    WideSharedOverlapInput in{};
    in.M                     = M;
    in.world_size            = ds41::kWorldSize;
    in.binv_exact            = true;
    in.sp_active             = false;
    in.force_prefill_kernels = false;
    in.nvme_offload_active   = false;
    in.wide_tx_active        = false;
    in.forward_is_prefill    = false;
    in.share_part_active     = false;
    in.run_shared            = true;
    in.wide_sh_enabled       = true;
    in.aux_stream_ready      = true;
    in.use_p13c_decode_moe   = true;
    in.prefill_sh_shape_ok   = true;
    in.p13d_sh_ok            = false;
    in.dense_raw_needed      = false;
    in.scratch_ready         = true;
    return in;
}

static void test_wide_shared_side_stream_predicate() {
    // 1. Exact M range: ordinary decode strictly M = 193..512; Wide-Verify excluded (avoids GB10
    //    s_aux_ prio=-5 L2 contention with routed MoE during M=193..768 wide verify passes).
    for (int m = 0; m <= 1024; ++m) {
        const bool want_ord = (m >= 193 && m <= 512);
        CHECK(wide_shared_side_stream_eligible(make_valid_overlap_input(m)) == want_ord,
              "M=%d ordinary wide_shared_side_stream_eligible must be %d", m, want_ord ? 1 : 0);
        auto wv = make_valid_overlap_input(m);
        wv.wide_tx_active = true;
        CHECK(!wide_shared_side_stream_eligible(wv),
              "M=%d wide_tx wide_shared_side_stream_eligible must be 0", m);
    }

    // 1b. wide_mhc_max_m_limit: active for both ordinary wide decode and Wide-Verify up to 512 on TP4 BINV.
    CHECK(wide_mhc_max_m_limit(512, 128, true, true, false, false, false) == 512,
          "ordinary wide decode mhc_behind_ar limit = 512");
    CHECK(wide_mhc_max_m_limit(512, 128, true, true, true, false, false) == 512,
          "wide_tx mhc_behind_ar limit = 512");
    CHECK(wide_mhc_max_m_limit(512, 64, true, true, true, false, false) == 192,
          "wide_tx at <=64 active reqs stays 192");
    CHECK(wide_mhc_max_m_limit(512, 128, true, false, true, false, false) == 192,
          "wide_tx without BINV stays 192");

    // 2. Every single safety guard independently vetoes overlap (fail-closed).
    auto check_veto = [](const char* name, auto mutate) {
        WideSharedOverlapInput in = make_valid_overlap_input(512);
        mutate(in);
        CHECK(!wide_shared_side_stream_eligible(in), "veto check failed for %s", name);
    };
    check_veto("world_size=1",          [](auto& x) { x.world_size = 1; });
    check_veto("world_size=2",          [](auto& x) { x.world_size = 2; });
    check_veto("world_size=3",          [](auto& x) { x.world_size = 3; });
    check_veto("binv_exact=false",      [](auto& x) { x.binv_exact = false; });
    check_veto("sp_active=true",        [](auto& x) { x.sp_active = true; });
    check_veto("force_prefill=true",    [](auto& x) { x.force_prefill_kernels = true; });
    check_veto("nvme_offload=true",     [](auto& x) { x.nvme_offload_active = true; });
    check_veto("wide_tx_active=true",   [](auto& x) { x.wide_tx_active = true; });
    check_veto("forward_is_prefill",    [](auto& x) { x.forward_is_prefill = true; });
    check_veto("share_part_active",     [](auto& x) { x.share_part_active = true; });
    check_veto("run_shared=false",      [](auto& x) { x.run_shared = false; });
    check_veto("wide_sh_enabled=false", [](auto& x) { x.wide_sh_enabled = false; });
    check_veto("aux_stream_ready=false",[](auto& x) { x.aux_stream_ready = false; });
    check_veto("use_p13c=false",        [](auto& x) { x.use_p13c_decode_moe = false; });
    check_veto("prefill_sh_shape_ok",   [](auto& x) { x.prefill_sh_shape_ok = false; });
    check_veto("p13d_sh_ok=true",       [](auto& x) { x.p13d_sh_ok = true; });
    check_veto("dense_raw_needed=true", [](auto& x) { x.dense_raw_needed = true; });
    check_veto("scratch_ready=false",   [](auto& x) { x.scratch_ready = false; });
}

static void test_scratch_arena_shared_out_non_aliasing() {
    // Prove d_shared_out_ is strictly disjoint from d_moe_pair_out_ and d_moe_out_band_
    // in the real ScratchArena layout across Active-128 TP4 geometries.
    for (size_t max_m : {size_t(512), size_t(1024), size_t(4096), size_t(16384)}) {
        const auto dims = ds41::scratch_arena::make_runtime_scratch_dims(
            max_m, /*max_slots=*/128u, static_cast<size_t>(ds41::kMaxCtx),
            static_cast<size_t>(ds41::kWorldSize));
        ds41::scratch_arena::ScratchArena arena{};
        ds41::scratch_arena::RuntimeScratchPtrs<uint16_t, uint8_t> ptrs{};
        auto dummy_alloc = [](auto**, size_t, const char*) { return true; };
        CHECK(ds41::scratch_arena::bind_runtime_scratch_arena(arena, dims, ptrs, dummy_alloc),
              "ScratchArena measure pass max_m=%zu", max_m);
        std::vector<uint8_t> backing(arena.peak + ds41::scratch_arena::kAlign, 0u);
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(backing.data());
        uintptr_t aligned_addr = (base_addr + ds41::scratch_arena::kAlign - 1u) &
                                 ~(ds41::scratch_arena::kAlign - 1u);
        uint8_t* aligned_base = reinterpret_cast<uint8_t*>(aligned_addr);
        CHECK(arena.begin_bind(aligned_base) &&
                  ds41::scratch_arena::bind_runtime_scratch_arena(arena, dims, ptrs, dummy_alloc),
              "ScratchArena bind pass max_m=%zu", max_m);

        const uintptr_t sh_lo = reinterpret_cast<uintptr_t>(ptrs.shared_out);
        const uintptr_t sh_hi = sh_lo + dims.max_m_pad4 * dims.hidden_size * sizeof(float);
        const uintptr_t mp_lo = reinterpret_cast<uintptr_t>(ptrs.moe_pair_out);
        const uintptr_t mp_hi = mp_lo + dims.moe_pair_out_rows * dims.hidden_size * sizeof(float);
        const uintptr_t mb_lo = reinterpret_cast<uintptr_t>(ptrs.moe_out_band);
        const uintptr_t mb_hi = mb_lo + dims.max_m * 1024u * sizeof(float);

        CHECK(sh_hi <= mp_lo || mp_hi <= sh_lo,
              "max_m=%zu: d_shared_out_ must not alias d_moe_pair_out_", max_m);
        CHECK(sh_hi <= mb_lo || mb_hi <= sh_lo,
              "max_m=%zu: d_shared_out_ must not alias d_moe_out_band_", max_m);
    }
}

static void test_dense_expert_tile_upper_bound() {
    // 1. Exact closed-form checks on key Active-128 & prefill shapes.
    CHECK(dense_expert_tile_upper_bound(0)    == 1,    "M=0 clamps to 1");
    CHECK(dense_expert_tile_upper_bound(1)    == 1,    "M=1 clamps to 1");
    CHECK(dense_expert_tile_upper_bound(2)    == 1,    "M=2 clamps to 1");
    CHECK(dense_expert_tile_upper_bound(3)    == 1,    "M=3 => floor(18/17)=1");
    CHECK(dense_expert_tile_upper_bound(160)  == 56,   "M=160 => floor(960/17)=56");
    CHECK(dense_expert_tile_upper_bound(192)  == 67,   "M=192 => floor(1152/17)=67");
    CHECK(dense_expert_tile_upper_bound(256)  == 90,   "M=256 => floor(1536/17)=90");
    CHECK(dense_expert_tile_upper_bound(384)  == 135,  "M=384 => floor(2304/17)=135");
    CHECK(dense_expert_tile_upper_bound(512)  == 180,  "M=512 => floor(3072/17)=180 (saves 32*6*40=7680 CTAs)");
    CHECK(dense_expert_tile_upper_bound(768)  == 271,  "M=768 => floor(4608/17)=271");
    CHECK(dense_expert_tile_upper_bound(1024) == 361,  "M=1024 => floor(6144/17)=361");
    CHECK(dense_expert_tile_upper_bound(2048) == 722,  "M=2048 => floor(12288/17)=722");
    CHECK(dense_expert_tile_upper_bound(16384)== 4096, "M=16384 clamps to max_tiles=4096");

    // 2. Exhaustive adversarial routing verification across M = 1..2048 and cutoffs {0, 16, 32, 64, 96}.
    auto actual_dense_tiles = [](const std::vector<int>& counts, int cutoff, int tile_m, int max_tiles) {
        int total = 0;
        for (int c : counts) {
            if (c > cutoff) total += (c + tile_m - 1) / tile_m;
        }
        return std::min(total, max_tiles);
    };

    std::mt19937 rng(0x51A7D26Cu);
    for (int cutoff : {0, 16, 32, 64, 96}) {
        const int min_d = cutoff + 1;
        for (int M = 1; M <= 2048; ++M) {
            const int pairs = M * ds41::kTopK;
            const int bound = dense_expert_tile_upper_bound(M, ds41::kTopK, cutoff, 128, 4096);
            CHECK(bound >= 1 && bound <= 4096, "valid grid bound M=%d cutoff=%d", M, cutoff);

            // Adversarial A: maximize 1-tile dense experts (each with exactly cutoff+1 tokens).
            {
                const int n_exp = std::min(ds41::kNumRoutedExperts, pairs / min_d);
                std::vector<int> c(static_cast<size_t>(n_exp), min_d);
                const int rem = pairs - n_exp * min_d;
                if (rem > 0 && n_exp > 0) c[0] += rem;
                const int tiles = actual_dense_tiles(c, cutoff, 128, 4096);
                CHECK(tiles <= bound, "Adv-A M=%d cutoff=%d tiles=%d > bound=%d", M, cutoff, tiles, bound);
            }
            // Adversarial B: maximize 2-tile dense experts (each with exactly 129 tokens).
            {
                const int n_exp = std::min(ds41::kNumRoutedExperts, pairs / 129);
                std::vector<int> c(static_cast<size_t>(n_exp), 129);
                const int rem = pairs - n_exp * 129;
                if (rem > 0) c.push_back(rem);
                const int tiles = actual_dense_tiles(c, cutoff, 128, 4096);
                CHECK(tiles <= bound, "Adv-B M=%d cutoff=%d tiles=%d > bound=%d", M, cutoff, tiles, bound);
            }
            // Adversarial C: all-hot single expert + boundary sparse (cutoff) experts.
            {
                std::vector<int> c;
                c.push_back(pairs);
                const int tiles = actual_dense_tiles(c, cutoff, 128, 4096);
                CHECK(tiles <= bound, "Adv-C M=%d cutoff=%d tiles=%d > bound=%d", M, cutoff, tiles, bound);
            }
            // Adversarial D: randomized skewed distributions at representative M values.
            if (M <= 64 || (M % 32 == 0) || M == 193 || M == 511) {
                std::vector<int> c(ds41::kNumRoutedExperts, 0);
                int left = pairs;
                for (int e = 0; e < ds41::kNumRoutedExperts && left > 0; ++e) {
                    const int pick = (e % 3 == 0)
                        ? std::min(left, min_d + static_cast<int>(rng() % 5u))
                        : ((e % 3 == 1) ? std::min(left, 129) : std::min(left, std::max(1, cutoff)));
                    c[static_cast<size_t>(e)] = pick;
                    left -= pick;
                }
                if (left > 0) c[0] += left;
                const int tiles = actual_dense_tiles(c, cutoff, 128, 4096);
                CHECK(tiles <= bound, "Adv-D M=%d cutoff=%d tiles=%d > bound=%d", M, cutoff, tiles, bound);
            }
        }
    }
}

static void test_source_contracts() {
    auto read_src = [](const char* path) {
        std::ifstream ifs(path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    };
    const std::string moe  = read_src("src/runtime/26_moe.cuh");
    const std::string wcsr = read_src("include/ds41_wide_csr.cuh");

    // 1. Shared-expert overlap split & event ordering invariants.
    CHECK(moe.find("wide_shared_side_stream_eligible({") != std::string::npos,
          "26_moe.cuh delegates M=193..512 shared overlap to wide_shared_side_stream_eligible");
    CHECK(moe.find("const bool can_fuse_sh_dec_outer =\n        (M >= 1 && M <= sh_max_m)") != std::string::npos,
          "26_moe.cuh keeps can_fuse_sh_dec_outer strictly bounded by sh_max_m (<= 192)");
    CHECK(moe.find("cudaEventRecord(ev_moe_in_ready_, stream_)") != std::string::npos &&
              moe.find("cudaStreamWaitEvent(s_aux_, ev_moe_in_ready_, 0)") != std::string::npos &&
              moe.find("cudaEventRecord(ev_shared_done_, s_aux_)") != std::string::npos &&
              moe.find("cudaStreamWaitEvent(stream_, ev_shared_done_, 0)") != std::string::npos,
          "26_moe.cuh preserves full ev_moe_in_ready_ -> s_aux_ -> ev_shared_done_ -> stream_ ordering");

    // 2. Dense-expert A4 y-grid uses exact bound with zero +32 slack.
    CHECK(moe.find("dense_expert_tile_upper_bound(M, kTopK, 16, 128, 4096)") != std::string::npos,
          "26_moe.cuh wires dense_expert_tile_upper_bound into P13C hybrid A4 launch");
    CHECK(moe.find("dense_expert_tile_upper_bound(M, kTopK, mapped, 128, 4096)") != std::string::npos,
          "26_moe.cuh wires dense_expert_tile_upper_bound into prefill hybrid A4 launch");
    CHECK(moe.find("/ 17 + 32") == std::string::npos &&
              moe.find("/ (mapped + 1) + 32") == std::string::npos,
          "26_moe.cuh removed old +32 dense-tile slack");

    // 3. Wide CSR scan zeroes both d_moe_work_ctr_[0..1] and P13C elides redundant memset only when zeroed.
    CHECK(wcsr.find("out_work_ctr[0] = 0u;\n        out_work_ctr[1] = 0u;") != std::string::npos,
          "ds41_wide_csr.cuh scan kernel zeroes out_work_ctr[0..1]");
    const size_t wcsr_pos = moe.find("launch_wide_router_topk6_csr(");
    const size_t zero_pos = moe.find("work_ctr_zeroed = (d_moe_work_ctr_ != nullptr);");
    const size_t mset_pos = moe.find("if (M >= 128 && !work_ctr_zeroed)");
    CHECK(wcsr_pos != std::string::npos && zero_pos != std::string::npos &&
              mset_pos != std::string::npos && zero_pos > wcsr_pos && mset_pos > zero_pos,
          "26_moe.cuh propagates work_ctr_zeroed strictly from wide_csr to P13C memset guard");
}

} // namespace

int main() {
    test_wide_shared_side_stream_predicate();
    test_scratch_arena_shared_out_non_aliasing();
    test_dense_expert_tile_upper_bound();
    test_source_contracts();
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: test_wide_moe_overlap_host (%d failures out of %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_wide_moe_overlap_host (%d checks)\n", g_checks);
    return 0;
}
