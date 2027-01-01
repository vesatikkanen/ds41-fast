// ============================================================================
// tests/test_tp12_wave2_green_host.cpp
//
// Host unit tests for TP1/TP2 Wave 2 GREEN lossless (0-ULP / TVD=0) bundle:
//   1. W2-7: Permanent 384/384 full-resident layer zero-offload bypass
//      - verify_perm_full_layer() startup verification (fixed_cap, base_cap,
//        resident_count, all 384 non-null hot_slot_ptrs, zero DriveCells rotation)
//      - first_offload_layer() + tp2_advance_dev_step_id() when L=0 is full
//      - tp2_perm_full_prep_host() canonical ascending order & fail-closed null check
//      - Tp2EwmaTracker exclusion of perm_full layers via active_offload_layers
//      - Source-level invariants: prefill borrow exclusion & router_pred skip
//   2. W2-8: Warm-body parity (sharded_mhc_m9 on W=2, DS41_TP2_CUDA_GRAPH=1
//      binary default, DS41_TP2_ENGRAM_IN_WAIT=1 gated on compact_engram,
//      and READ_AHEAD_TAIL kept OFF on W=2)
//   3. W2-1 Phase 1: DS41_VISION=0 headroom reclaim (9728->8704 TP2, 8704->7680 TP1;
//      DS41_VISION=1 untouched; no double-reclaim on TP2)
//   4. W2-3: DS41_OFFLOAD_READ_WINDOW=1 default-on ("0" override honored) +
//      W13 2 MiB / W2 4 MiB refill watermark boundary checks
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_early_work.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_tp2_nvme_uring.hpp"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp4_runtime.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#define W2_CHECK(cond, msg)                                                                           \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);          \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

std::string slurp(const char* path) {
    std::ifstream f(path);
    W2_CHECK(f.good(), path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void test_w2_7_perm_full_bypass() {
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace sp = ds41::tp2_split_moe;
    using ds41::tp2::kNumExperts;
    using ds41::tp2::kNumLayers;
    using ds41::tp2::Tp2SplitSlotTable;

    auto tbl = std::make_unique<Tp2SplitSlotTable>();
    std::memset(tbl.get(), 0, sizeof(Tp2SplitSlotTable));
    uint8_t dummy[kNumExperts]{};
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        tbl->hot_slot_ptrs[0][e] = &dummy[e];
        tbl->hot_slot_ptrs[5][e] = &dummy[e];
    }

    // Valid full layer with all 384 non-null pointers and zero DriveCells rotation
    W2_CHECK(sa::verify_perm_full_layer(0u, kNumExperts, kNumExperts, kNumExperts, *tbl, 0u),
             "verify_perm_full_layer accepts verified 384/384 layer");
    W2_CHECK(sa::verify_perm_full_layer(5u, kNumExperts, kNumExperts, kNumExperts, *tbl, 0u),
             "verify_perm_full_layer accepts layer 5");

    // Rejects invalid layer, DriveCells rotation, or any cap/count < 384
    W2_CHECK(!sa::verify_perm_full_layer(kNumLayers, kNumExperts, kNumExperts, kNumExperts, *tbl, 0u),
             "out-of-range layer rejected");
    W2_CHECK(!sa::verify_perm_full_layer(0u, kNumExperts, kNumExperts, kNumExperts, *tbl, 8u),
             "DriveCells rotate_slots > 0 rejected");
    W2_CHECK(!sa::verify_perm_full_layer(0u, kNumExperts - 1u, kNumExperts, kNumExperts, *tbl, 0u),
             "fixed_cap < 384 rejected (loan slots must not count)");
    W2_CHECK(!sa::verify_perm_full_layer(0u, kNumExperts, kNumExperts - 1u, kNumExperts, *tbl, 0u),
             "base_cap < 384 rejected");
    W2_CHECK(!sa::verify_perm_full_layer(0u, kNumExperts, kNumExperts, kNumExperts - 1u, *tbl, 0u),
             "unloaded resident_count < 384 rejected");

    // Every single one of the 384 pointers must be non-null
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        tbl->hot_slot_ptrs[0][e] = nullptr;
        W2_CHECK(!sa::verify_perm_full_layer(0u, kNumExperts, kNumExperts, kNumExperts, *tbl, 0u),
                 "single null hot_slot_ptr rejected");
        tbl->hot_slot_ptrs[0][e] = &dummy[e];
    }

    // first_offload_layer + tp2_advance_dev_step_id when L=0..3 are perm_full
    std::array<bool, kNumLayers> perm{};
    W2_CHECK(sa::first_offload_layer(perm) == 0u, "first_offload_layer is 0 when none full");
    perm[0] = perm[1] = perm[2] = perm[3] = true;
    const uint32_t first_off = sa::first_offload_layer(perm);
    W2_CHECK(first_off == 4u, "first_offload_layer skips perm_full L0..L3");

    uint64_t dev_step = 0ull;
    for (uint64_t step = 1ull; step <= 5ull; ++step) {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (perm[l]) continue; // perm_full layers skip split_hot_cold_csr!
            const uint64_t sid = sp::tp2_advance_dev_step_id(dev_step, l, /*frozen graph arg=*/1ull, first_off);
            W2_CHECK(sid == step, "d_step_id_dev advances strictly once per step even when L=0 is perm_full");
        }
    }

    // When cold_shield disables the perm_full bypass, L0..L39 all run split_hot_cold_csr with advance_layer=0
    uint64_t shield_step = 0ull;
    for (uint64_t step = 1ull; step <= 5ull; ++step) {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint64_t sid = sp::tp2_advance_dev_step_id(shield_step, l, /*frozen graph arg=*/1ull, 0u);
            W2_CHECK(sid == step, "cold_shield path keeps all 40 layers on one step_id when advance_layer=start_layer");
        }
    }

    // All 40 layers full -> first_offload_layer returns end_layer (40)
    perm.fill(true);
    W2_CHECK(sa::first_offload_layer(perm) == kNumLayers, "all-full returns kNumLayers");

    // tp2_perm_full_prep_host preserves exact ascending order and fails closed on null/bad eid
    const int32_t active[] = {3, 17, 42, 128, 383};
    const auto prep = sp::tp2_perm_full_prep_host(active, 5, tbl->hot_slot_ptrs[0]);
    W2_CHECK(prep.fault == ds41::tp2::kTp2FaultNone && prep.num_hot == 5, "prep succeeds for valid full layer");
    for (int i = 0; i < 5; ++i) {
        W2_CHECK(prep.hot_ei_map[static_cast<size_t>(i)] == i, "canonical ascending ei order preserved");
        W2_CHECK(prep.hot_active_ptrs[static_cast<size_t>(active[i])] == &dummy[active[i]],
                 "hot_active_ptrs populated exactly");
    }

    // Parity against split_hot_cold_schedule_host when all 384 experts are hot
    bool all_hot[kNumExperts];
    std::fill_n(all_hot, kNumExperts, true);
    const int32_t offs[] = {0, 1, 2, 3, 4, 5};
    const int32_t rows[] = {0, 0, 0, 0, 0};
    const uint8_t slots[] = {0, 1, 2, 3, 4};
    const auto split = sp::split_hot_cold_schedule_host(
        1, 5, active, offs, rows, slots, all_hot, nullptr);
    W2_CHECK(split.num_nvme_misses == 0 && split.cold_ei_map.empty(), "split has 0 cold on full layer");
    W2_CHECK(split.hot_ei_map == prep.hot_ei_map, "perm_full prep matches split_hot_cold_schedule_host hot_ei_map 1:1");

    // Fail closed on null slot pointer or invalid expert id
    tbl->hot_slot_ptrs[0][42] = nullptr;
    const auto bad_ptr = sp::tp2_perm_full_prep_host(active, 5, tbl->hot_slot_ptrs[0]);
    W2_CHECK((bad_ptr.fault & ds41::tp2::kTp2FaultIoError) != 0u, "null pointer latches kTp2FaultIoError");
    tbl->hot_slot_ptrs[0][42] = &dummy[42];

    const int32_t bad_active[] = {3, 999};
    const auto bad_eid = sp::tp2_perm_full_prep_host(bad_active, 2, tbl->hot_slot_ptrs[0]);
    W2_CHECK((bad_eid.fault & ds41::tp2::kTp2FaultIoError) != 0u, "bad expert id latches kTp2FaultIoError");

    // Tp2EwmaTracker excludes perm_full layers via active_offload_layers cap
    sa::Tp2EwmaTracker ewma{};
    ewma.update(1ull, 100ull, 35ull, /*decoded=*/true, 7ull, 0.2f, /*max_missing=*/30ull);
    W2_CHECK(ewma.missing == 30.0f, "EWMA missing capped to active (non-perm-full) offload layers");
    W2_CHECK(ewma.named > 5.9f && ewma.named < 6.1f, "EWMA named scales proportionally with active cap");

    // Source-level invariants for permanent-full layer borrowing, router_pred skip, and step_id progression
    const std::string lm = slurp("src/runtime/28c_tp1_layer_major.cuh");
    W2_CHECK(lm.find("tp2_layer_perm_full_[i]") != std::string::npos,
             "tp1_lm_lendable must forbid borrowing slots from perm_full layers");
    const std::string moe = slurp("src/runtime/26_moe.cuh");
    W2_CHECK(moe.find("tp2_layer_perm_full_[static_cast<size_t>(target)]") != std::string::npos,
             "guesses_layer must skip router_pred targeting perm_full layers");
    W2_CHECK(moe.find("launch_tp2_perm_full_prep(") != std::string::npos &&
             moe.find("cold_shield_cfg_.enabled ? static_cast<uint32_t>(std::max(cfg_.start_layer, 0))") != std::string::npos &&
             moe.find("tp2_first_offload_layer_") != std::string::npos,
             "run_nvme_offload_moe_routed must dispatch perm_full_prep and guard step_advance_layer with cold_shield");
}

void test_w2_8_warm_body_parity() {
    namespace tp = ds41::tp;
    namespace sh = ds41::mhc_sharded;
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace ew = ds41::early_work;

    // sharded_mhc_m9 enabled on W=2 and W=4; OFF on W=1 and W=3
    W2_CHECK(!tp::tp_feature_policy(1).sharded_mhc_m9, "W=1 sharded_mhc_m9 off");
    W2_CHECK(tp::tp_feature_policy(2).sharded_mhc_m9, "W=2 sharded_mhc_m9 on");
    W2_CHECK(!tp::tp_feature_policy(3).sharded_mhc_m9, "W=3 sharded_mhc_m9 off");
    W2_CHECK(tp::tp_feature_policy(4).sharded_mhc_m9, "W=4 sharded_mhc_m9 on");

    // Hardware constraint: READ_AHEAD_TAIL stays OFF on W=2 (live-rejected)
    W2_CHECK(tp::tp_feature_policy(1).read_ahead_tail, "W=1 read_ahead_tail unchanged on");
    W2_CHECK(!tp::tp_feature_policy(2).read_ahead_tail, "W=2 read_ahead_tail strictly off");

    // W=2 sharded mHC M=1..16 eligibility, M=17 reject, M9=0 rollback, and startup digest
    ::unsetenv("DS41_MHC_SHARDED");
    ::unsetenv("DS41_MHC_SHARDED_M9");
    ::unsetenv("DS41_MHC_BEHIND_AR");
    W2_CHECK(sh::env_mhc_sharded_m9(2) && sh::env_mhc_sharded_m9(4), "M9 defaults ON for W=2 and W=4");
    sh::ShardPolicyInput pin{};
    pin.enabled = pin.binv = pin.deferred = pin.onthefly_f32 = pin.paired = pin.transport_ok = true;
    pin.hidden = ds41::kHiddenSize;
    pin.world = 2;
    pin.m9_enabled = true;
    for (int m = 1; m <= sh::kMaxRowsTp4; ++m) {
        pin.rows = m;
        W2_CHECK(sh::can_shard(pin), "W=2 sharded mHC accepts M=1..16");
    }
    pin.rows = sh::kMaxRowsTp4 + 1;
    W2_CHECK(!sh::can_shard(pin), "W=2 sharded mHC rejects M=17");
    pin.m9_enabled = false;
    pin.rows = 9;
    W2_CHECK(!sh::can_shard(pin), "W=2 sharded mHC M=9 blocked when m9_enabled=false");
    pin.rows = 8;
    W2_CHECK(sh::can_shard(pin), "W=2 sharded mHC M=8 still allowed when m9_enabled=false");

    const auto ag2_on = sh::env_shard_agreement(2);
    W2_CHECK(ag2_on.enabled && ag2_on.m9_enabled, "W=2 agreement has m9_enabled=true by default");
    ::setenv("DS41_MHC_SHARDED_M9", "0", 1);
    const auto ag2_off = sh::env_shard_agreement(2);
    W2_CHECK(ag2_off.enabled && !ag2_off.m9_enabled, "DS41_MHC_SHARDED_M9=0 rolls back W=2 agreement");
    W2_CHECK(sh::fold_startup_agreement(0x1234ULL, ag2_on) != sh::fold_startup_agreement(0x1234ULL, ag2_off),
             "W=2 M<=16 and M<=8 agreements have distinct startup digests");
    ::unsetenv("DS41_MHC_SHARDED_M9");

    // Verify W=2 M=16 kernel instantiation exists in ds41_mhc_sharded.cuh
    const std::string mhc_cu = slurp("include/ds41_mhc_sharded.cuh");
    W2_CHECK(mhc_cu.find("rt_mhc_shard3_tx_dmr_kernel<sh::kTp2Sums, true>") != std::string::npos,
             "W=2 M=9..16 kernel instantiation present in ds41_mhc_sharded.cuh");

    // DS41_TP2_CUDA_GRAPH binary default ON ("0" forces eager)
    W2_CHECK(sa::effective_cuda_graph_enabled(true, true, nullptr), "binary default ON when unset");
    W2_CHECK(sa::effective_cuda_graph_enabled(true, true, ""), "binary default ON when empty");
    W2_CHECK(!sa::effective_cuda_graph_enabled(true, true, "0"), "explicit 0 forces eager");
    W2_CHECK(sa::effective_cuda_graph_enabled(true, true, "1"), "explicit 1 enables");
    W2_CHECK(!sa::effective_cuda_graph_enabled(false, true, nullptr), "base_enabled=false stays off");

    // DS41_TP2_ENGRAM_IN_WAIT=1 on W=2 strictly gated on compact_engram (enabled on W=2 by L5b)
    W2_CHECK(tp::tp_feature_policy(2).compact_engram, "W=2 compact_engram enabled by L5b");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, nullptr, false) == 0,
             "W=2 engram_in_wait stays 0 when compact_engram=false");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, "", false) == 0,
             "W=2 engram_in_wait stays 0 on empty env when compact_engram=false");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, nullptr, true) == 1,
             "W=2 engram_in_wait auto-activates to 1 when compact_engram=true");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, "", true) == 1,
             "W=2 engram_in_wait auto-activates on empty env when compact_engram=true");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, "0", true) == 0,
             "W=2 explicit DS41_TP2_ENGRAM_IN_WAIT=0 disables even with compact_engram=true");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll, "1", false) == 1,
             "W=2 explicit DS41_TP2_ENGRAM_IN_WAIT=1 still works as opt-in");
    W2_CHECK(ew::engram_in_wait_level(2, ew::kAll & ~ew::kEngramL14, nullptr, true) == 0,
             "W=2 engram_in_wait requires kEngramL14 bit");
    W2_CHECK(ew::engram_in_wait_level(1, ew::kAll, nullptr, false) == 2,
             "W=1 engram_in_wait unchanged at 2");
}

void test_w2_1_phase1_vision0_headroom() {
    namespace sa = ds41::runtime::tp2_stage_a;

    // DS41_VISION=1 untouched
    W2_CHECK(sa::auto_headroom_mib(2, false, true) == 9728ULL, "TP2 vision=1 stays 9728 MiB");
    W2_CHECK(sa::auto_headroom_mib(2, true, true) == 9728ULL, "TP2 sorted vision=1 stays 9728 MiB");
    W2_CHECK(sa::auto_headroom_mib(1, false, true) == 8704ULL, "TP1 vision=1 stays 8704 MiB");
    W2_CHECK(sa::auto_headroom_mib(1, true, true) == 8832ULL, "TP1 sorted vision=1 stays 8832 MiB");

    // DS41_VISION=0 reclaims exactly 1024 MiB (never double-subtracted on TP2!)
    W2_CHECK(sa::auto_headroom_mib(2, false, false) == 8704ULL, "TP2 vision=0 reclaims 9728->8704 MiB");
    W2_CHECK(sa::auto_headroom_mib(2, true, false) == 8704ULL, "TP2 sorted vision=0 stays 8704 MiB");
    W2_CHECK(sa::auto_headroom_mib(1, false, false) == 7680ULL, "TP1 vision=0 reclaims 8704->7680 MiB");
    W2_CHECK(sa::auto_headroom_mib(1, true, false) == 7808ULL, "TP1 sorted vision=0 preserves +128 MiB");
    W2_CHECK(sa::auto_headroom_mib(4, false, false) == 8704ULL, "W=4 unchanged");

    // Confirm real slot gain on compact slot sizes: +118 slots on TP2, +59 slots on TP1
    const uint64_t tp2_slot = 9048064ULL;  // 8.629 MiB compact
    const uint64_t tp1_slot = 18100224ULL; // 17.262 MiB compact
    const uint32_t tp2_vis1 = sa::solve_auto_total_slots(106000ULL, 3584ULL, 1024ULL << 20, 0ULL, tp2_slot, 128u, 267u,
                                                         ds41::tp2_budget::CapProfile::Routed, sa::auto_headroom_mib(2, false, true));
    const uint32_t tp2_vis0 = sa::solve_auto_total_slots(106000ULL, 3584ULL, 1024ULL << 20, 0ULL, tp2_slot, 128u, 267u,
                                                         ds41::tp2_budget::CapProfile::Routed, sa::auto_headroom_mib(2, false, false));
    W2_CHECK(tp2_vis0 - tp2_vis1 >= 118u && tp2_vis0 - tp2_vis1 <= 119u, "TP2 DS41_VISION=0 gains +118 permanent experts/rank");

    const uint32_t tp1_vis1 = sa::solve_auto_total_slots(106000ULL, 3584ULL, 1024ULL << 20, 0ULL, tp1_slot, 64u, 130u,
                                                         ds41::tp2_budget::CapProfile::Routed, sa::auto_headroom_mib(1, false, true));
    const uint32_t tp1_vis0 = sa::solve_auto_total_slots(106000ULL, 3584ULL, 1024ULL << 20, 0ULL, tp1_slot, 64u, 130u,
                                                         ds41::tp2_budget::CapProfile::Routed, sa::auto_headroom_mib(1, false, false));
    W2_CHECK(tp1_vis0 - tp1_vis1 >= 59u && tp1_vis0 - tp1_vis1 <= 60u, "TP1 DS41_VISION=0 gains +59 permanent experts");

    // Verify engine wires fcfg.vision_enabled BEFORE tp4_runtime.init()
    const std::string capi = slurp("src/engine/14_c_api.cuh");
    const size_t pos_set = capi.find("fcfg.vision_enabled = eng->vision_enabled;");
    const size_t pos_init = capi.find("eng->tp4_runtime.init(");
    W2_CHECK(pos_set != std::string::npos && pos_init != std::string::npos && pos_set < pos_init,
             "fcfg.vision_enabled must be set before tp4_runtime.init()");
}

void test_w2_3_read_window_and_watermark() {
    using namespace ds41::tp2;

    // Default ON, explicit "0" override honored
    ::unsetenv("DS41_OFFLOAD_READ_WINDOW");
    W2_CHECK(resolve_read_window(nullptr), "unset defaults ON");
    W2_CHECK(resolve_read_window(""), "empty defaults ON");
    W2_CHECK(resolve_read_window("1"), "explicit 1 ON");
    W2_CHECK(!resolve_read_window("0"), "explicit 0 OFF");
    W2_CHECK(!resolve_read_window("10"), "malformed 10 OFF");
    W2_CHECK(Tp2NvmeEngineConfig{}.read_window, "Tp2NvmeEngineConfig defaults read_window=true");

    // Refill watermark boundaries: 2 MiB during W13, 4 MiB during W2
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kCeil = kBlkMqMaxInflightBytes; // 96 MiB

    // W13 phase (sent < w13_real, not final W13 SQE): 2 MiB watermark for small chunks
    W2_CHECK(!should_refill_read_window(4u, 20u, 40u, kCeil - 1536ULL * 1024ULL, 512ULL * 1024ULL, 8u),
             "W13 holds off refill at 1.5 MiB free for 512 KiB SQE");
    W2_CHECK(should_refill_read_window(4u, 20u, 40u, kCeil - 2u * kMiB, 512ULL * 1024ULL, 8u),
             "W13 refills at 2.0 MiB free");
    // Final W13 SQE goes out immediately as soon as it fits (zero W13 tail delay)
    W2_CHECK(should_refill_read_window(19u, 20u, 40u, kCeil - 512ULL * 1024ULL, 512ULL * 1024ULL, 8u),
             "final W13 SQE dispatches immediately at 512 KiB free");

    // W2 phase (sent >= w13_real): 4 MiB watermark for small chunks
    W2_CHECK(!should_refill_read_window(22u, 20u, 40u, kCeil - 3584ULL * 1024ULL, 512ULL * 1024ULL, 8u),
             "W2 holds off refill at 3.5 MiB free for 512 KiB SQE");
    W2_CHECK(should_refill_read_window(22u, 20u, 40u, kCeil - 4u * kMiB, 512ULL * 1024ULL, 8u),
             "W2 refills at 4.0 MiB free");

    // Large single SQE (>= watermark) dispatches as soon as it fits
    W2_CHECK(should_refill_read_window(22u, 20u, 40u, kCeil - 6u * kMiB, 6u * kMiB, 8u),
             "large SQE >= watermark dispatches immediately when it fits");
    W2_CHECK(!should_refill_read_window(22u, 20u, 40u, kCeil - 5u * kMiB, 6u * kMiB, 8u),
             "SQE larger than free space does not trigger futile submit");

    // Zero inflight reads ALWAYS refills (zero starvation / deadlock)
    W2_CHECK(should_refill_read_window(22u, 20u, 40u, kCeil - 512ULL * 1024ULL, 512ULL * 1024ULL, 0u),
             "zero inflight always refills");
    W2_CHECK(should_refill_read_window(40u, 20u, 40u, kCeil, 0ULL, 1u),
             "trailing pads always dispatch");
}

} // namespace

int main() {
    test_w2_7_perm_full_bypass();
    test_w2_8_warm_body_parity();
    test_w2_1_phase1_vision0_headroom();
    test_w2_3_read_window_and_watermark();
    std::printf("PASS test_tp12_wave2_green_host (W2-7, W2-8, W2-1 Phase 1, W2-3)\n");
    return 0;
}
