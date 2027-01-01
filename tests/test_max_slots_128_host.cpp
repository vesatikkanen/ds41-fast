// Host + ASan/UBSan test suite for opt-in DS41_MAX_SLOTS=128:
//   1. Frozen FaultSink layout (784 B, 64 slots) & opt-in FaultSinkExt (1536 B, 128 slots).
//   2. Slot fault isolation across {0, 1, 62, 63, 64, 65, 126, 127} (zero low-6-bit aliasing),
//      sticky committed faults vs rolled-back suffix faults, fail-closed bounds checks.
//   3. KV pool layout & capacity bounds for 64 vs 128 slots (and rejecting 0 / 129).
//   4. TageRasPredictor lazy overflow slots (<= 3.5 MiB static footprint + slots 64..127 parity).
//   5. Engram stall log ResponseSteps & multislot snapshot plan for slot IDs up to 127.
//   6. Mock engine C API: accepts max_slots=128, rejects 0/129, caps running requests at 64
//      while parking > 64 conversations up to 128 with prefix reuse.
#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_engram_stall_log.hpp"
#include "ds41_fast.h"
#include "ds41_hfd_fastweights.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_multislot_sync.hpp"
#include "ds41_router_guard.cuh"
#include "ds41_startup_agree.hpp"
#include "ds41_tage_ras.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

static_assert(ds41::kMaxActiveRequests == 64);
static_assert(ds41::kMaxSlots == 128);
static_assert(ds41::hfd::kMaxSlots == ds41::kMaxSlots);
static_assert(ds41::engram_stall::kMaxSlotIds == ds41::kMaxSlots);
static_assert(ds41::multislot_sync::kMaxBatchSnapSlots == ds41::kMaxActiveRequests);
static_assert(sizeof(ds41::router_guard::FaultSink) == 784u);
static_assert(sizeof(ds41::router_guard::FaultSinkExt) == 1536u);
static_assert(sizeof(ds41::tage_ras::TageRasPredictor) <= ds41::tage_ras::kMaxFootprintBytes);

void test_fault_sink_low_bank_frozen() {
    using namespace ds41::router_guard;
    FaultSink low{};
    for (int i = 0; i < ds41::kMaxActiveRequests; ++i) low.slot_fault_pos[i] = UINT32_MAX;
    uint32_t cleared[ds41::kMaxActiveRequests]{};
    uint32_t fault_seq = 1u;

    CHECK(fault_slot_cap(nullptr) == 64);
    CHECK(fault_slot_arr(&low, nullptr) == low.slot_fault);
    CHECK(fault_slot_pos_arr(&low, nullptr) == low.slot_fault_pos);
    CHECK(fault_slot_cleared_arr(&low, nullptr) == low.slot_cleared);

    // Fault slot 0 at pos 10 and slot 63 at pos 20.
    low.slot_fault_pos[0] = 10u;
    low.slot_fault[0] = 2u;
    low.slot_fault_pos[63] = 20u;
    low.slot_fault[63] = 2u;
    fault_seq = 2u;

    CHECK(slot_faulted(&low, nullptr, cleared, 0));
    CHECK(slot_faulted_at(&low, nullptr, cleared, 0, 10));
    CHECK(!slot_faulted_at(&low, nullptr, cleared, 0, 9));
    CHECK(slot_faulted(&low, nullptr, cleared, 63));
    CHECK(!slot_faulted(&low, nullptr, cleared, 1));

    // Out-of-range slots fail closed with zero OOB reads/writes when ext == nullptr.
    for (int bad : {-1, 64, 65, 127, 128}) {
        CHECK(!slot_faulted(&low, nullptr, cleared, bad));
        CHECK(!slot_faulted_at(&low, nullptr, cleared, bad, 100));
        CHECK(!clear_rolled_back_slot_fault(&low, nullptr, cleared, bad, 0, fault_seq));
        clear_slot_fault(&low, nullptr, cleared, bad, fault_seq);
        record_host_slot_fault(&low, nullptr, fault_seq, bad);
    }
    CHECK(fault_seq == 2u); // out-of-range host fault did not advance seq

    // Suffix rollback at new_len=10 clears slot 0 (fpos=10 >= 10), while new_len=21 preserves slot 63 (fpos=20 < 21).
    CHECK(clear_rolled_back_slot_fault(&low, nullptr, cleared, 0, 10, fault_seq));
    CHECK(!slot_faulted(&low, nullptr, cleared, 0));
    CHECK(low.slot_fault_pos[0] == UINT32_MAX && low.slot_cleared[0] == fault_seq);
    CHECK(!clear_rolled_back_slot_fault(&low, nullptr, cleared, 63, 21, fault_seq));
    CHECK(slot_faulted(&low, nullptr, cleared, 63));
    clear_slot_fault(&low, nullptr, cleared, 63, fault_seq);
    CHECK(!slot_faulted(&low, nullptr, cleared, 63));
    std::puts("[PASS] test_fault_sink_low_bank_frozen");
}

void test_fault_sink_ext_128_isolation() {
    using namespace ds41::router_guard;
    FaultSink low{};
    FaultSinkExt ext{};
    for (int i = 0; i < ds41::kMaxActiveRequests; ++i) low.slot_fault_pos[i] = UINT32_MAX;
    for (int i = 0; i < ds41::kMaxSlots; ++i) ext.slot_fault_pos[i] = UINT32_MAX;
    uint32_t cleared[ds41::kMaxSlots]{};
    uint32_t fault_seq = 1u;

    CHECK(fault_slot_cap(&ext) == 128);
    CHECK(fault_slot_arr(&low, &ext) == ext.slot_fault);
    CHECK(fault_slot_pos_arr(&low, &ext) == ext.slot_fault_pos);
    CHECK(fault_slot_cleared_arr(&low, &ext) == ext.slot_cleared);

    // Fault high slots 64 and 127 (same low 6 bits as 0 and 63) and verify zero aliasing.
    const int watched[] = {0, 1, 62, 63, 64, 65, 126, 127};
    ext.slot_fault_pos[64] = 42u;
    ext.slot_fault[64] = 3u;
    ext.slot_fault_pos[127] = 100u;
    ext.slot_fault[127] = 3u;
    fault_seq = 3u;

    for (int s : watched) {
        const bool expected = (s == 64 || s == 127);
        CHECK(slot_faulted(&low, &ext, cleared, s) == expected);
    }
    CHECK(!slot_faulted(&low, &ext, cleared, 0));
    CHECK(!slot_faulted(&low, &ext, cleared, 63));
    CHECK(slot_faulted_at(&low, &ext, cleared, 64, 42));
    CHECK(!slot_faulted_at(&low, &ext, cleared, 64, 41));
    CHECK(slot_faulted_at(&low, &ext, cleared, 127, 100));
    CHECK(!slot_faulted_at(&low, &ext, cleared, 127, 99));

    // Rollback suffix-only fault on slot 127 (new_len=100 <= fpos=100) clears 127 without touching 64.
    CHECK(clear_rolled_back_slot_fault(&low, &ext, cleared, 127, 100, fault_seq));
    CHECK(!slot_faulted(&low, &ext, cleared, 127));
    CHECK(ext.slot_fault_pos[127] == UINT32_MAX && ext.slot_cleared[127] == fault_seq);
    CHECK(slot_faulted(&low, &ext, cleared, 64));

    // Sticky committed fault on slot 64 (new_len=43 > fpos=42) must stay sticky.
    CHECK(!clear_rolled_back_slot_fault(&low, &ext, cleared, 64, 43, fault_seq));
    CHECK(slot_faulted(&low, &ext, cleared, 64));

    // Host-recorded fault on slot 65 advances fault_seq and isolates cleanly from slot 1.
    record_host_slot_fault(&low, &ext, fault_seq, 65);
    CHECK(fault_seq == 4u);
    CHECK(slot_faulted(&low, &ext, cleared, 65));
    CHECK(!slot_faulted(&low, &ext, cleared, 1));

    // Out-of-bounds slots fail closed.
    for (int bad : {-1, 128, 255}) {
        CHECK(!slot_faulted(&low, &ext, cleared, bad));
        record_host_slot_fault(&low, &ext, fault_seq, bad);
    }
    CHECK(fault_seq == 4u);

    // Bulk clear across all 128 slots leaves everything clean and low FaultSink untouched.
    for (int s = 0; s < ds41::kMaxSlots; ++s) {
        clear_slot_fault(&low, &ext, cleared, s, fault_seq);
        CHECK(!slot_faulted(&low, &ext, cleared, s));
    }
    for (int s = 0; s < ds41::kMaxActiveRequests; ++s) {
        CHECK(low.slot_fault[s] == 0u && low.slot_cleared[s] == 0u);
    }
    std::puts("[PASS] test_fault_sink_ext_128_isolation");
}

void test_kv_layout_and_memory_delta() {
    using namespace ds41::kv_layout;
    CHECK(!kv_valid_capacity(0, 524288, ds41::kMaxCtx));
    CHECK(kv_valid_capacity(64, 20971520, ds41::kMaxCtx));
    CHECK(kv_valid_capacity(65, 20971520, ds41::kMaxCtx));
    CHECK(kv_valid_capacity(128, 20971520, ds41::kMaxCtx));
    CHECK(!kv_valid_capacity(129, 20971520, ds41::kMaxCtx));

    KvPoolLayout l64{}, l128{};
    CHECK(kv_pool_layout_checked(64, 20971520, ds41::kNumLayers, ds41::kMaxCtx, true, l64));
    CHECK(kv_pool_layout_checked(128, 20971520, ds41::kNumLayers, ds41::kMaxCtx, true, l128));
    CHECK(l128.bytes() > l64.bytes());
    const size_t delta_bytes = l128.bytes() - l64.bytes();
    // 64 extra slots: SWA ring (320 MiB) + 16-row snapshot (40 MiB) + even/carry (~7.5 MiB)
    // + per-slot page tables (16 MiB) + 256 guard pages (~5.8 MiB) ~= 389 MiB.
    const double delta_mib = static_cast<double>(delta_bytes) / (1024.0 * 1024.0);
    CHECK(delta_mib > 350.0 && delta_mib < 430.0);
    std::printf("[PASS] test_kv_layout_and_memory_delta (KV pool delta 64->128 = %.2f MiB)\n", delta_mib);
}

void test_tage_ras_and_engram_stall_and_snapshot_128() {
    // 1. TAGE-RAS lazy overflow slots 64..127.
    ds41::tage_ras::TageRasConfig cfg{};
    cfg.enabled = true;
    auto pred = std::make_unique<ds41::tage_ras::TageRasPredictor>(cfg);
    const int32_t seq_lo[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    const int32_t seq_hi[8] = {100, 200, 300, 400, 500, 600, 700, 800};
    pred->on_tokens_committed(0, seq_lo, 8);
    pred->on_tokens_committed(63, seq_lo, 8);
    pred->on_tokens_committed(64, seq_hi, 8);
    pred->on_tokens_committed(127, seq_hi, 8);
    CHECK(pred->slot_length(0) == 8u && pred->slot_length(63) == 8u);
    CHECK(pred->slot_length(64) == 8u && pred->slot_length(127) == 8u);
    CHECK(pred->slot_length(65) == 0u && pred->slot_length(128) == 0u);
    pred->rollback_slot(127, 3u);
    CHECK(pred->slot_length(127) == 5u && pred->slot_length(63) == 8u);
    pred->reset_slot(64);
    CHECK(pred->slot_length(64) == 0u && pred->slot_length(0) == 8u);
    pred->reset_all();
    CHECK(pred->slot_length(127) == 0u && pred->slot_length(0) == 0u);

    // 2. Engram stall ResponseSteps for high slots 64..127.
    ds41::engram_stall::ResponseSteps rs{};
    const int32_t pf_slots[4] = {0, 63, 64, 127};
    rs.prefill(pf_slots, 4);
    const int32_t hi_only[2] = {64, 127};
    const auto p0 = rs.decode(hi_only, 2);
    CHECK(p0.step == 0 && p0.slot == 64);
    const auto p1 = rs.decode(hi_only, 2);
    CHECK(p1.step == 1 && p1.slot == 64);
    const int32_t lo_only[1] = {0};
    const auto p_lo = rs.decode(lo_only, 1);
    CHECK(p_lo.step == 0 && p_lo.slot == 0); // slot 0 untouched by slot 64

    // 3. Multislot snapshot fixed planner handles slot IDs up to 127 and rejects 128.
    int seq_lens[ds41::kMaxSlots]{};
    seq_lens[0] = 100; seq_lens[63] = 200; seq_lens[64] = 300; seq_lens[127] = 400;
    const int32_t snap_slots[4] = {0, 63, 64, 127};
    const int32_t snap_ks[4]    = {5, 3, 5, 2};
    ds41::multislot_sync::SpecSnapshotSlotPlan plan[ds41::kMaxSlots]{};
    int plan_cnt = 0;
    CHECK(ds41::multislot_sync::pack_spec_snapshot_plan_fixed(
        snap_slots, snap_ks, 4, ds41::kMaxSlots, seq_lens, plan, ds41::kMaxSlots, plan_cnt));
    CHECK(plan_cnt == 4);
    CHECK(plan[2].slot_id == 64 && plan[2].base_pos == 300 && plan[3].slot_id == 127 && plan[3].base_pos == 400);
    const int32_t bad_slot[1] = {128};
    const int32_t bad_k[1]    = {1};
    CHECK(!ds41::multislot_sync::pack_spec_snapshot_plan_fixed(
        bad_slot, bad_k, 1, ds41::kMaxSlots, seq_lens, plan, ds41::kMaxSlots, plan_cnt));

    // 4. Conc-unify copy-only planner supports up to kMaxSlots (128) and rejects 129.
    int k_out[ds41::kMaxSlots]{};
    ds41::conc_unify::CopyOnlySlot in[ds41::kMaxSlots]{};
    in[0] = {32, 4};
    CHECK(ds41::conc_unify::plan_copy_only_drafts(in, 64, 96, k_out) == 4);
    CHECK(ds41::conc_unify::plan_copy_only_drafts(in, 128, 192, k_out) == 4);
    CHECK(ds41::conc_unify::plan_copy_only_drafts(in, 129, 192, k_out) == 0);
    std::puts("[PASS] test_tage_ras_and_engram_stall_and_snapshot_128");
}

void test_mock_engine_128_slots_and_active_cap() {
    auto make_cfg = [](uint32_t max_slots) {
        ds41_init_cfg_t cfg{};
        cfg.abi_version    = DS41_ABI_VERSION;
        cfg.rank           = 0;
        cfg.world_size     = 4;
        cfg.max_model_len  = 4096;
        cfg.kv_pool_tokens = 65536;
        cfg.max_slots      = max_slots;
        cfg.reuse_exact    = 1;
        return cfg;
    };

    // Reject 0 and 129.
    for (uint32_t bad : {0u, 129u}) {
        ds41_init_cfg_t cfg = make_cfg(bad);
        ds41_engine_t* eng = nullptr;
        CHECK(ds41_engine_create(&cfg, &eng) == DS41_ERR_INVALID_ARG);
        CHECK(eng == nullptr);
    }

    // Accept 128 and report info.max_slots == 128.
    ds41_init_cfg_t cfg = make_cfg(128u);
    ds41_engine_t* eng = nullptr;
    CHECK(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);
    ds41_engine_info_t info{};
    CHECK(ds41_engine_info(eng, &info) == DS41_OK);
    CHECK(info.max_slots == 128u);

    // 1. Default (DS41_MAX_ACTIVE_REQUESTS unset) with max_slots=128 admits all 128 active requests;
    //    the 129th fails with DS41_ERR_ADMISSION.
    ::unsetenv("DS41_MAX_ACTIVE_REQUESTS");
    for (uint64_t id = 1; id <= 128; ++id) {
        ds41_req_params_t p{};
        p.request_id = id;
        p.max_tokens = 2;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        const int32_t prompt[4] = {0, static_cast<int32_t>(100 + id), 42, 43};
        CHECK(ds41_engine_submit(eng, &p, prompt, 4) == DS41_OK);
    }
    {
        ds41_req_params_t p{};
        p.request_id = 129;
        p.max_tokens = 2;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        const int32_t prompt[4] = {0, 300, 42, 43};
        CHECK(ds41_engine_submit(eng, &p, prompt, 4) == DS41_ERR_ADMISSION);
    }

    auto drain = [&]() {
        std::vector<ds41_step_token_t> toks(256);
        for (int iter = 0; iter < 64; ++iter) {
            size_t n = 0;
            CHECK(ds41_engine_step(eng, toks.data(), toks.size(), &n) == DS41_OK);
            ds41_metrics_t m{};
            CHECK(ds41_engine_metrics(eng, &m) == DS41_OK);
            if (m.active_slots == 0u) break;
        }
        ds41_metrics_t m{};
        CHECK(ds41_engine_metrics(eng, &m) == DS41_OK);
        CHECK(m.active_slots == 0u);
    };
    drain();

    // 2. Explicit DS41_MAX_ACTIVE_REQUESTS=64 caps concurrency at 64 while keeping 128 parked slots.
    ::setenv("DS41_MAX_ACTIVE_REQUESTS", "64", 1);
    for (uint64_t id = 201; id <= 264; ++id) {
        ds41_req_params_t p{};
        p.request_id = id;
        p.max_tokens = 2;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        const int32_t prompt[4] = {0, static_cast<int32_t>(100 + id), 42, 43};
        CHECK(ds41_engine_submit(eng, &p, prompt, 4) == DS41_OK);
    }
    {
        ds41_req_params_t p{};
        p.request_id = 265;
        p.max_tokens = 2;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        const int32_t prompt[4] = {0, 400, 42, 43};
        CHECK(ds41_engine_submit(eng, &p, prompt, 4) == DS41_ERR_ADMISSION);
    }
    ::unsetenv("DS41_MAX_ACTIVE_REQUESTS");
    drain();

    // 2b. Single-rank (world_size=1, max_slots=16): default active cap couples to max_slots (16),
    //     while explicit DS41_MAX_ACTIVE_REQUESTS=4 still caps active requests below max_slots.
    {
        ds41_init_cfg_t cfg1{};
        cfg1.abi_version    = DS41_ABI_VERSION;
        cfg1.rank           = 0u;
        cfg1.world_size     = 1u;
        cfg1.max_model_len  = 4096u;
        cfg1.kv_pool_tokens = 32768u;
        cfg1.max_slots      = 16u;
        cfg1.reuse_exact    = 1u;
        ds41_engine_t* eng1 = nullptr;
        CHECK(ds41_engine_create(&cfg1, &eng1) == DS41_OK && eng1 != nullptr);
        for (uint64_t id = 1; id <= 16; ++id) {
            ds41_req_params_t p{};
            p.request_id = id;
            p.max_tokens = 2;
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            const int32_t prompt[4] = {0, static_cast<int32_t>(50 + id), 42, 43};
            CHECK(ds41_engine_submit(eng1, &p, prompt, 4) == DS41_OK);
        }
        {
            ds41_req_params_t p{};
            p.request_id = 17;
            p.max_tokens = 2;
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            const int32_t prompt[4] = {0, 67, 42, 43};
            CHECK(ds41_engine_submit(eng1, &p, prompt, 4) == DS41_ERR_ADMISSION);
        }
        ds41_engine_destroy(eng1);

        ::setenv("DS41_MAX_ACTIVE_REQUESTS", "4", 1);
        eng1 = nullptr;
        CHECK(ds41_engine_create(&cfg1, &eng1) == DS41_OK && eng1 != nullptr);
        for (uint64_t id = 1; id <= 4; ++id) {
            ds41_req_params_t p{};
            p.request_id = id;
            p.max_tokens = 2;
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            const int32_t prompt[4] = {0, static_cast<int32_t>(50 + id), 42, 43};
            CHECK(ds41_engine_submit(eng1, &p, prompt, 4) == DS41_OK);
        }
        {
            ds41_req_params_t p{};
            p.request_id = 5;
            p.max_tokens = 2;
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            const int32_t prompt[4] = {0, 55, 42, 43};
            CHECK(ds41_engine_submit(eng1, &p, prompt, 4) == DS41_ERR_ADMISSION);
        }
        ::unsetenv("DS41_MAX_ACTIVE_REQUESTS");
        ds41_engine_destroy(eng1);
    }

    // Park 128 distinct salt conversations (64 in wave 1 + 64 in wave 2).
    // Submit 100 distinct salted prompts across 2 waves, then verify prompt #1 is STILL cached!
    for (uint64_t wave = 0; wave < 2; ++wave) {
        for (uint64_t i = 0; i < 50; ++i) {
            const uint64_t idx = wave * 50 + i + 1;
            ds41_req_params_t p{};
            p.request_id = 1000 + idx;
            p.max_tokens = 1;
            p.temperature = 0.0f;
            p.top_p = 1.0f;
            ds41_submit_opts_t opts{};
            opts.cache_salt_hash = idx;
            const int32_t prompt[6] = {0, 7, 8, 9, static_cast<int32_t>(idx), 11};
            uint32_t cached = 0u;
            CHECK(ds41_engine_submit_ex(eng, &p, prompt, 6, &opts, &cached) == DS41_OK);
        }
        drain();
    }
    // Re-submit salted prompt #1 (would have been evicted at 64-entry park cap, retained at 128!).
    {
        ds41_req_params_t p{};
        p.request_id = 2001;
        p.max_tokens = 1;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        ds41_submit_opts_t opts{};
        opts.cache_salt_hash = 1;
        const int32_t prompt[6] = {0, 7, 8, 9, 1, 11};
        uint32_t cached = 0u;
        CHECK(ds41_engine_submit_ex(eng, &p, prompt, 6, &opts, &cached) == DS41_OK);
        CHECK(cached == 6u);
    }

    ds41_engine_destroy(eng);
    std::puts("[PASS] test_mock_engine_128_slots_and_active_cap");
}

} // namespace

int main() {
    test_fault_sink_low_bank_frozen();
    test_fault_sink_ext_128_isolation();
    test_kv_layout_and_memory_delta();
    test_tage_ras_and_engram_stall_and_snapshot_128();
    test_mock_engine_128_slots_and_active_cap();
    std::puts("ALL max_slots=128 host tests PASSED");
    return 0;
}
