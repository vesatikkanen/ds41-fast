// ============================================================================
// tests/test_tp2_stage_a_runtime_host.cpp — Host Verification Suite for
//   WORLD=2 Stage A Bring-Up MVP Runtime Integration
//
// Coverage:
//   1. `ds41_startup_agree.hpp`: `sizeof(StartupAgreement) == 64` preserved,
//      `tp2_residency_digest_u64` folds strictly when `world_size == 2`,
//      `W=1`/`W=3`/`W=4` startup digests remain 100% bit-identical, and any
//      1-bit cross-rank residency mismatch fails closed on `W=2`.
//   2. `is_nvme_offload()` / missing routed experts / Stage A eager CUDA graph
//      gates (`DS41_TP2_CUDA_GRAPH=1` opt-in; `W=3`/`W=4` untouched) and
//      `resolve_tp2_experts_bin_path` sibling + env-override resolution.
//   3. Mode B (`DirectHostNumaVmm`) VMM residency initialization contract:
//      - `validate_expb_for_tp2_runtime` geometry & rank enforcement
//      - `compute_stage_a_layer_caps` bounded Hamilton water-filling
//      - `build_mode_b_registered_buffers` 162-slot <= 1 GiB fixed buffers
//      - `preload_mode_b_residency_from_expb` 2-rank lockstep preload via
//        `SimUringBackend`, exact payload byte verification, `Tp2SplitSlotTable`
//        population, identical `tp2_residency_digest_u64` across ranks, and
//        fail-closed detection of single-layer cap or order divergence.
//   4. Runtime engine contract helpers: `Tp2EwmaTracker` miss-rate updates,
//      `check_tp2_faulted()` across all 4 fault sources (proxy, decode uring,
//      prefill uring, pinned doorbell), and `NvmeArbiter` decode-active gating.
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_dspark_head_g16.hpp"
#include "ds41_pack.h"
#include "ds41_startup_agree.hpp"
#include "ds41_tp4_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

static int g_checks = 0;

#define REQ_CHECK(cond)                                                                         \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static ds41::StartupAgreement make_base_agreement(uint8_t world_size) {
    ds41::StartupAgreement a{};
    a.abi_version        = 1u;
    a.world_size         = world_size;
    a.max_slots          = 16u;
    a.max_graph_m        = 64u;
    a.max_model_len      = 32768u;
    a.kv_pool_tokens     = 32768u;
    a.settings           = 0u;
    a.flags              = ds41::STARTUP_FLAG_REUSE_EXACT | ds41::STARTUP_FLAG_EMBED_REPLICATED;
    a.engram_meta_digest = 0x1122334455667788ULL;
    a.pack_digest_u64    = 0x2233445566778899ULL;
    a.glp_digest_u64     = 0ULL;
    a.binary_digest_u64  = 0xCAFEBABEDEADBEEFULL;
    a.engram_digest_u64  = 0x33445566778899AAULL;
    return a;
}

static ds41::tp2::Ds41ExpbIndex make_synthetic_expb_index(
    uint32_t rank,
    uint32_t world_size,
    uint64_t slot_bytes,
    bool reverse_layer0 = false
) {
    ds41::tp2::Ds41ExpbIndex idx{};
    std::memcpy(idx.hdr.magic, ds41::tp2::kExpbMagic, sizeof(idx.hdr.magic));
    idx.hdr.version           = ds41::tp2::kExpbVersion;
    idx.hdr.rank              = rank;
    idx.hdr.world_size        = world_size;
    idx.hdr.flags             = ds41::tp2::kExpbFlagSorted | ds41::tp2::kExpbFlagRoleMajor;
    idx.hdr.num_layers        = ds41::tp2::kNumLayers;
    idx.hdr.experts_per_layer = ds41::tp2::kNumExperts;
    idx.hdr.hidden_size       = 5120u;
    idx.hdr.inter_rank        = 1152u;
    idx.hdr.blob_stride_bytes = slot_bytes;
    idx.hdr.payload_bytes     = (slot_bytes == ds41::tp2::kExpbTp2BlobStrideBytes)
                                    ? ds41::tp2::kExpbTp2PayloadBytes
                                    : slot_bytes;
    idx.hdr.off_w1_weight     = ds41::tp2::kExpbTp2OffW1Weight;
    idx.hdr.off_w3_weight     = ds41::tp2::kExpbTp2OffW3Weight;
    idx.hdr.off_w2_weight     = ds41::tp2::kExpbTp2OffW2Weight;
    idx.hdr.off_w1_scale      = ds41::tp2::kExpbTp2OffW1Scale;
    idx.hdr.off_w3_scale      = ds41::tp2::kExpbTp2OffW3Scale;
    idx.hdr.off_w2_scale      = ds41::tp2::kExpbTp2OffW2Scale;
    idx.hdr.table_offset      = ds41::tp2::kExpbHeaderBytes;
    idx.hdr.data_offset       = ds41::tp2::kTmaAlignBytes;
    idx.hdr.total_file_bytes  = idx.hdr.data_offset +
        static_cast<uint64_t>(ds41::tp2::kNumLayers) * ds41::tp2::kNumExperts * slot_bytes;
    for (uint32_t i = 0u; i < 32u; ++i) {
        idx.hdr.checkpoint_sha256[i] = static_cast<uint8_t>(0xA0u + i);
        idx.hdr.order_sha256[i]      = static_cast<uint8_t>(0x50u + i);
    }

    idx.layer_ids.reserve(ds41::tp2::kNumLayers);
    idx.entries.reserve(static_cast<size_t>(ds41::tp2::kNumLayers) * ds41::tp2::kNumExperts);

    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        idx.layer_ids.push_back(l);
        idx.has_layer[l]        = true;
        idx.entry_index_base[l] = l * ds41::tp2::kNumExperts;
        for (uint32_t s = 0u; s < ds41::tp2::kNumExperts; ++s) {
            // Deterministic non-identity hotset permutation per layer
            uint16_t eid = static_cast<uint16_t>((s + l * 7u) % ds41::tp2::kNumExperts);
            if (reverse_layer0 && l == 0u) {
                eid = static_cast<uint16_t>((ds41::tp2::kNumExperts - 1u - s) % ds41::tp2::kNumExperts);
            }
            const uint64_t gidx = static_cast<uint64_t>(l) * ds41::tp2::kNumExperts + s;
            const uint64_t off  = idx.hdr.data_offset + gidx * slot_bytes;

            ds41::tp2::Ds41ExpbEntry ent{};
            ent.layer_id      = l;
            ent.expert_id     = eid;
            ent.disk_slot     = s;
            ent.flags         = 0u;
            ent.byte_offset   = off;
            ent.payload_bytes = slot_bytes;
            idx.entries.push_back(ent);

            idx.disk_slot_of[l][eid]   = static_cast<uint16_t>(s);
            idx.eid_of_disk_slot[l][s] = eid;
            idx.byte_offset_of[l][eid] = off;
        }
    }
    return idx;
}

static void test_startup_agreement_w2_and_w3_w4_bit_identity() {
    static_assert(sizeof(ds41::StartupAgreement) == 64, "StartupAgreement wire size must remain 64 B");

    ds41::Tp2ResidencyStartupAgreement tp2_cfg{};
    REQ_CHECK(tp2_cfg.tp2_residency_digest_u64 == 0ULL);

    const uint64_t sample_res_digest = 0x123456789ABCDEF0ULL;
    tp2_cfg.tp2_residency_digest_u64 = sample_res_digest;

    // 1. W=1, W=3, W=4 MUST be 100% bit-identical even if a non-zero tp2_residency_digest_u64 is passed!
    for (uint8_t w : {uint8_t(1u), uint8_t(3u), uint8_t(4u)}) {
        const ds41::StartupAgreement base = make_base_agreement(w);
        ds41::StartupAgreement folded = base;
        ds41::apply_tp2_residency_startup_agreement(folded, sample_res_digest);

        REQ_CHECK(folded.binary_digest_u64 == base.binary_digest_u64);
        REQ_CHECK(ds41::startup_agreement_digest_u64(folded) ==
                  ds41::startup_agreement_digest_u64(base));
        REQ_CHECK(ds41::fold_tp2_residency_startup_agreement(base.binary_digest_u64, w, tp2_cfg) ==
                  base.binary_digest_u64);
    }

    // 2. W=2 with digest == 0 leaves binary_digest_u64 unchanged
    {
        const ds41::StartupAgreement base = make_base_agreement(2u);
        ds41::StartupAgreement folded = base;
        ds41::apply_tp2_residency_startup_agreement(folded, 0ULL);
        REQ_CHECK(folded.binary_digest_u64 == base.binary_digest_u64);
    }

    // 3. W=2 with non-zero digest strictly changes binary_digest_u64 and enforces cross-rank equality
    {
        ds41::StartupAgreement r0 = make_base_agreement(2u);
        ds41::StartupAgreement r1 = make_base_agreement(2u);
        const uint64_t orig_bin = r0.binary_digest_u64;

        ds41::apply_tp2_residency_startup_agreement(r0, sample_res_digest);
        ds41::apply_tp2_residency_startup_agreement(r1, sample_res_digest);
        REQ_CHECK(r0.binary_digest_u64 != orig_bin);
        REQ_CHECK(r0.binary_digest_u64 == r1.binary_digest_u64);

        ds41::StartupAgreement cluster[2] = {r0, r1};
        std::string err;
        REQ_CHECK(ds41::verify_cluster_agreement(cluster, 2, &err));

        // 1-bit flip in Rank 1 residency digest MUST fail closed!
        ds41::StartupAgreement r1_bad = make_base_agreement(2u);
        ds41::apply_tp2_residency_startup_agreement(r1_bad, sample_res_digest ^ 1ULL);
        REQ_CHECK(r1_bad.binary_digest_u64 != r0.binary_digest_u64);
        cluster[1] = r1_bad;
        REQ_CHECK(!ds41::verify_cluster_agreement(cluster, 2, &err));
        REQ_CHECK(!err.empty());
    }
}

static void test_stage_a_gates_and_env_resolution() {
    namespace sa = ds41::runtime::tp2_stage_a;

    // Sibling path resolution & env override
    REQ_CHECK(sa::resolve_tp2_experts_bin_path("/models/rank0.ds41", nullptr) ==
              "/models/rank0.experts.bin");
    REQ_CHECK(sa::resolve_tp2_experts_bin_path("/models/rank0.bin", nullptr) ==
              "/models/rank0.bin.experts.bin");
    REQ_CHECK(sa::resolve_tp2_experts_bin_path("/models/rank0.ds41", "/override/custom.experts.bin") ==
              "/override/custom.experts.bin");
    REQ_CHECK(sa::resolve_tp2_experts_bin_path("", nullptr).empty());

    // Experts in the pack itself, starting at any layer. Those of the drafter don't count.
    std::vector<ds41::pack::TensorEntry> table(2);
    std::strcpy(table[0].name, "mtp.0.ffn.experts.0.w1.weight");
    std::strcpy(table[1].name, "layers.3.ffn.shared_experts.w1.weight");
    REQ_CHECK(!sa::pack_has_routed_experts(table));
    std::strcpy(table[1].name, "layers.3.ffn.experts.255.w2.scale");
    REQ_CHECK(sa::pack_has_routed_experts(table));

    // Missing in-pack routed experts gate: ONLY NVMe-offload worlds (W <= 2) + offload_active
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(1, false));
    REQ_CHECK(sa::allow_missing_pack_routed_experts(1, true));
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(2, false));
    REQ_CHECK(sa::allow_missing_pack_routed_experts(2, true));
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(3, false));
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(3, true));
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(4, false));
    REQ_CHECK(!sa::allow_missing_pack_routed_experts(4, true));

    // Stage A CUDA graph gate: W=3/W=4 untouched, W<=2 offload CUDA Graph on by default ("0" forces eager)
    REQ_CHECK(sa::effective_cuda_graph_enabled(true, false, nullptr));
    REQ_CHECK(!sa::effective_cuda_graph_enabled(false, false, "1"));
    REQ_CHECK(sa::effective_cuda_graph_enabled(true, true, nullptr));
    REQ_CHECK(sa::effective_cuda_graph_enabled(true, true, ""));
    REQ_CHECK(!sa::effective_cuda_graph_enabled(true, true, "0"));
    REQ_CHECK(sa::effective_cuda_graph_enabled(true, true, "1"));
    REQ_CHECK(!sa::effective_cuda_graph_enabled(false, true, nullptr));
    REQ_CHECK(!sa::effective_cuda_graph_enabled(false, true, "1"));

    // Defaults and clamping
    REQ_CHECK(sa::resolve_tp2_avg_cap(nullptr) == 267u);
    REQ_CHECK(sa::resolve_tp2_avg_cap("auto") == 267u);
    REQ_CHECK(sa::is_tp2_avg_cap_auto("auto"));
    REQ_CHECK(sa::is_tp2_avg_cap_auto("AUTO"));
    REQ_CHECK(!sa::is_tp2_avg_cap_auto("252"));
    REQ_CHECK(!sa::is_tp2_avg_cap_auto(nullptr));
    REQ_CHECK(sa::resolve_tp2_avg_cap("252") == 252u);
    REQ_CHECK(sa::resolve_tp2_avg_cap("0") == 1u);
    REQ_CHECK(sa::resolve_tp2_avg_cap("999") == 384u);
    REQ_CHECK(sa::resolve_tp2_avg_cap("240") == 240u);
    REQ_CHECK(sa::resolve_tp2_avg_cap("notanumber") == 267u);

    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "auto", nullptr) == 0u);
    for (const char* raw : {"", "0", "-1", " -1", "2048MiB"}) {
        REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "auto", raw) == 0u);
    }
    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "AUTO", "2048") == 2048u);
    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "auto", "8192") == 8192u);
    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "auto", "8193") == 8192u);
    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, "252", "2048") == 0u);
    REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(2, nullptr, "2048") == 0u);
    for (int world : {1, 3, 4}) REQ_CHECK(sa::resolve_tp2_extra_headroom_mib(world, "auto", "2048") == 0u);

    // Pool mode selector: Mode A (`HybridCudaMallocHostNuma`) default ON, Mode B clean fallback
    REQ_CHECK(sa::resolve_tp2_pool_mode(nullptr) == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);
    REQ_CHECK(sa::resolve_tp2_pool_mode("") == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);
    REQ_CHECK(sa::resolve_tp2_pool_mode("cuda_malloc") == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);
    REQ_CHECK(sa::resolve_tp2_pool_mode("mode_a") == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);
    REQ_CHECK(sa::resolve_tp2_pool_mode("host_numa") == ds41::tp2::PoolBackingMode::DirectHostNumaVmm);
    REQ_CHECK(sa::resolve_tp2_pool_mode("mode_b") == ds41::tp2::PoolBackingMode::DirectHostNumaVmm);
    REQ_CHECK(sa::resolve_tp2_pool_mode("direct_vmm") == ds41::tp2::PoolBackingMode::DirectHostNumaVmm);

    // Mode A staging default 64 slots (576 MiB, covers M<=10 worst-case 60 misses), clamped [8, 96]
    REQ_CHECK(sa::resolve_tp2_staging_slots(nullptr) == 64u);
    REQ_CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma, nullptr) == 64u);
    REQ_CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma, "2") == 8u);
    REQ_CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma, "32") == 32u);
    REQ_CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma, "128") == 96u);
    REQ_CHECK(sa::resolve_tp2_staging_slots_for_mode(
                  ds41::tp2::PoolBackingMode::DirectHostNumaVmm, nullptr) == 1u);
    REQ_CHECK(sa::resolve_tp2_staging_slots(nullptr, sa::kDefaultModeBStagingSlots) == 1u);
    REQ_CHECK(sa::resolve_tp2_staging_slots("16", sa::kDefaultModeBStagingSlots) == 16u);
    REQ_CHECK(sa::resolve_tp2_staging_slots("500") == ds41::tp2::kMaxInlinePromotions);

    // DSpark G16 proposal head unified across W=1 (129,280), W=2 (64,640), W=3 (43,104/43,072), W=4 (32,320)
    REQ_CHECK(ds41::lmhead_g16::shard_supported(129280));
    REQ_CHECK(ds41::lmhead_g16::shard_supported(64640));
    REQ_CHECK(ds41::lmhead_g16::shard_supported(43104));
    REQ_CHECK(ds41::lmhead_g16::shard_supported(43072));
    REQ_CHECK(ds41::lmhead_g16::shard_supported(32320));
    REQ_CHECK(!ds41::lmhead_g16::shard_supported(16384));
    REQ_CHECK(ds41::dspark_g16::can_launch(8, 129280, 5120));
    REQ_CHECK(ds41::dspark_g16::can_launch(8, 64640, 5120));
    REQ_CHECK(ds41::dspark_g16::can_launch(56, 64640, 5120));

    // RAM pre-check against MemAvailable + >=3072 MiB hard floor (fail-closed with exact recommended avg_cap)
    // plus GB10 Display Carve-Out subtraction and DS41_TP2_AVG_CAP=auto headroom solver!
    {
        const uint64_t slot_b = ds41::tp2::kExpbTp2BlobStrideBytes;
        const uint64_t res_267_b = 267ULL * 40ULL * slot_b; // 96,120 MiB
        const uint64_t aux_b = (24ULL + 16ULL) * slot_b + (8ULL << 20); // 24 staging + 2x8 prefill + 8 MiB
        uint32_t rec = 0u;
        std::string berr;
        // Plenty of RAM -> passes
        REQ_CHECK(sa::check_tp2_mem_budget(110000ULL, 3072ULL, res_267_b, aux_b, slot_b, 267u, &rec, &berr));
        REQ_CHECK(rec == 267u);
        // Tight host (e.g. 90,000 MiB available) -> fails closed & recommends exact fitting avg_cap!
        REQ_CHECK(!sa::check_tp2_mem_budget(90000ULL, 3072ULL, res_267_b, aux_b, slot_b, 267u, &rec, &berr));
        REQ_CHECK(rec > 200u && rec < 267u);
        REQ_CHECK(berr.find("DS41_TP2_AVG_CAP=" + std::to_string(rec)) != std::string::npos);
        // Confirm recommended avg_cap actually fits within the same MemAvailable!
        const uint64_t res_rec_b = static_cast<uint64_t>(rec) * 40ULL * slot_b;
        REQ_CHECK(sa::check_tp2_mem_budget(90000ULL, 3072ULL, res_rec_b, aux_b, slot_b, rec, nullptr, &berr));
        // With +1,968 MiB display carve-out backing resident bytes, a tight host that failed without
        // carve-out succeeds cleanly without breaching Linux MemAvailable floor!
        const uint64_t carveout_b = 1968ULL << 20;
        const uint64_t tight_for_267_mib = 98000ULL; // < 96,120 + 368 + 3,072 = 99,560 MiB
        REQ_CHECK(!sa::check_tp2_mem_budget(tight_for_267_mib, 3072ULL, res_267_b, aux_b, slot_b, 267u, &rec, &berr, 0ULL));
        // DS41_TP2_HOLD_MIB: the hold never goes below the floor, on a tight setting it is smaller or nothing
        REQ_CHECK(sa::hold_bytes_above_floor(97019ULL, 3584ULL, 90000ULL << 20, 1761ULL << 20, 4000ULL << 20) == 4000ULL << 20);
        REQ_CHECK(sa::hold_bytes_above_floor(97019ULL, 3584ULL, 92000ULL << 20, 0ULL, 4000ULL << 20) == 1434ULL << 20);
        REQ_CHECK(sa::hold_bytes_above_floor(97019ULL, 1024ULL, 92000ULL << 20, 0ULL, 4000ULL << 20) == 1946ULL << 20);
        REQ_CHECK(sa::hold_bytes_above_floor(97019ULL, 3584ULL, 94000ULL << 20, 0ULL, 4000ULL << 20) == 0ULL);
        REQ_CHECK(sa::hold_bytes_above_floor(0ULL, 3584ULL, 1ULL << 20, 2ULL << 20, 4000ULL << 20) == 0ULL);
        REQ_CHECK(sa::check_tp2_mem_budget(tight_for_267_mib, 3072ULL, res_267_b, aux_b, slot_b, 267u, &rec, &berr, carveout_b));

        // DS41_TP2_AVG_CAP=auto leaves 8.5 GiB (8,704 MiB) before KV, Engram and the graphs: 255 on 101,000 MiB.
        const uint32_t auto_cap = sa::compute_auto_tp2_avg_cap(101000ULL, 3072ULL, aux_b, 0ULL, slot_b);
        REQ_CHECK(auto_cap == 255u);
        static_assert(sa::auto_headroom_mib(1) == 8704ULL && sa::auto_headroom_mib(2) == 9728ULL);
        static_assert(sa::auto_headroom_mib(1, true) == 8832ULL && sa::auto_headroom_mib(2, true) == 9728ULL && sa::auto_headroom_mib(4, true) == 8704ULL);
        static_assert(sa::auto_headroom_mib(2, false, false) == 8704ULL && sa::auto_headroom_mib(2, true, false) == 8704ULL);
        static_assert(sa::auto_headroom_mib(1, false, false) == 7680ULL && sa::auto_headroom_mib(1, true, false) == 7808ULL);
        static_assert(sa::auto_headroom_mib(4, false, false) == 8704ULL);
        // Two nodes leave 1 GiB more: three places of 9 MiB per layer fewer.
        REQ_CHECK(auto_cap - sa::compute_auto_tp2_avg_cap(101000ULL, 3072ULL, aux_b, 0ULL, slot_b, sa::auto_headroom_mib(2)) <= 3u);
        const uint64_t auto_res_b = static_cast<uint64_t>(auto_cap) * 40ULL * slot_b;
        REQ_CHECK(sa::check_tp2_mem_budget(101000ULL, 8704ULL, auto_res_b, aux_b, slot_b, auto_cap, nullptr, &berr, 0ULL));
        // Auto-cap with carveout adds capacity cleanly (+5 avg_cap for 1,968 MiB!)
        const uint32_t auto_cap_co = sa::compute_auto_tp2_avg_cap(101000ULL, 3072ULL, aux_b, carveout_b, slot_b);
        REQ_CHECK(auto_cap_co >= auto_cap + 5u);
        // /proc/meminfo unavailable (0) -> fallback default 267 & does not spuriously fail
        REQ_CHECK(sa::compute_auto_tp2_avg_cap(0ULL, 3072ULL, aux_b, 0ULL, slot_b) == 267u);
        REQ_CHECK(sa::check_tp2_mem_budget(0ULL, 3072ULL, res_267_b, aux_b, slot_b, 267u, &rec, &berr));

        // plan_carveout_resident_bytes simulation checks
        std::array<uint32_t, ds41::tp2::kNumLayers> small_caps{};
        small_caps.fill(100u); // 100 * 9 MiB = 900 MiB/layer -> 2 layers fit in 1,968 MiB
        const uint64_t planned_co = sa::plan_carveout_resident_bytes(small_caps, slot_b, carveout_b);
        REQ_CHECK(planned_co == 2ULL * 100ULL * slot_b);
    }

    REQ_CHECK(sa::resolve_tp2_prefill_bank_slots(nullptr) == 16u);
    REQ_CHECK(sa::resolve_tp2_prefill_bank_slots("32") == 32u);
    REQ_CHECK(sa::resolve_tp2_prefill_bank_slots("200") == ds41::tp2::kSlabSplitSlots);

    // Nonuniform layer caps at default 267 (~69.5% residency)
    std::array<uint32_t, ds41::tp2::kNumLayers> caps{};
    uint32_t min_c = 0u, max_c = 0u;
    REQ_CHECK(sa::compute_stage_a_layer_caps(267u, caps, min_c, max_c));
    uint64_t sum = 0ULL;
    for (uint32_t c : caps) sum += c;
    REQ_CHECK(sum == 267ULL * 40ULL);
    REQ_CHECK(min_c >= ds41::tp2_budget::kTp2MinLayerCap);
    REQ_CHECK(max_c <= ds41::tp2::kNumExperts);
    // Early high-entropy layers L0..L3 receive higher residency than sharp middle layer L16
    REQ_CHECK(caps[0] > caps[16]);
    REQ_CHECK(caps[1] > caps[16]);

    // Bring-up low cap (e.g. DS41_TP2_AVG_CAP=2) works cleanly too
    std::array<uint32_t, ds41::tp2::kNumLayers> low_caps{};
    uint32_t low_min = 0u, low_max = 0u;
    REQ_CHECK(sa::compute_stage_a_layer_caps(2u, low_caps, low_min, low_max));
    REQ_CHECK(low_min == 2u && low_max == 2u);
}

// DS41_TP2_CAP_PROFILE: names, layer caps and the startup agreement of the two ranks.
static void test_cap_profile() {
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace bud = ds41::tp2_budget;
    namespace tp2 = ds41::tp2;
    using Caps = std::array<uint32_t, tp2::kNumLayers>;

    bud::CapProfile p = bud::CapProfile::Tail;
    for (const int world : {1, 2, 3, 4}) {
        const bud::CapProfile def = world <= 2 ? bud::CapProfile::Routed : bud::CapProfile::Entropy;
        for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
            p = bud::CapProfile::Tail;
            REQ_CHECK(bud::parse_cap_profile(unset, world, p) && p == def);
        }
        for (const bud::CapProfile named : {bud::CapProfile::Entropy, bud::CapProfile::Routed, bud::CapProfile::Tail}) {
            REQ_CHECK(bud::parse_cap_profile(bud::cap_profile_name(named), world, p) && p == named);
        }
        REQ_CHECK(!bud::parse_cap_profile("Tail", world, p) && !bud::parse_cap_profile("1", world, p));
    }

    const auto caps_of = [](uint32_t avg, bud::CapProfile profile) {
        Caps caps{};
        uint32_t lo = 0u, hi = 0u;
        REQ_CHECK(sa::compute_stage_a_layer_caps(avg, caps, lo, hi, /*min_layer_cap=*/192u, profile));
        REQ_CHECK(lo == *std::min_element(caps.begin(), caps.end()));
        REQ_CHECK(hi == *std::max_element(caps.begin(), caps.end()));
        return caps;
    };
    const auto sum = [](const Caps& c, uint32_t a, uint32_t b) {
        uint32_t s = 0u;
        for (uint32_t l = a; l < b; ++l) s += c[l];
        return s;
    };
    const auto digest_of = [](const Caps& caps) {
        tp2::Tp2ExpertCacheConfig cfg{};
        cfg.has_explicit_layer_caps = true;
        cfg.explicit_layer_caps     = caps;
        tp2::Tp2ExpertCacheDir dir;
        REQ_CHECK(dir.init(cfg));
        return dir.startup_digest_u64();
    };
    for (uint32_t avg : {226u, 240u, 252u, 267u, 300u}) {
        const Caps entropy = caps_of(avg, bud::CapProfile::Entropy);
        const Caps tail    = caps_of(avg, bud::CapProfile::Tail);
        REQ_CHECK(sum(tail, 0u, 40u) == avg * 40u && sum(entropy, 0u, 40u) == avg * 40u);
        REQ_CHECK(tail[0] == tp2::kNumExperts);
        REQ_CHECK(*std::min_element(tail.begin(), tail.end()) >= 192u);
        REQ_CHECK(sum(tail, 20u, 40u) > sum(entropy, 20u, 40u));
        REQ_CHECK(sum(tail, 1u, 20u) < sum(entropy, 1u, 20u));
        REQ_CHECK(tail == caps_of(avg, bud::CapProfile::Tail));
        const Caps routed = caps_of(avg, bud::CapProfile::Routed);
        REQ_CHECK(sum(routed, 0u, 40u) == avg * 40u && routed != entropy);
        REQ_CHECK(*std::min_element(routed.begin(), routed.end()) >= 192u);
        // Both ranks must start with the same profile.
        const uint64_t d = digest_of(tail);
        REQ_CHECK(d == digest_of(tail) && d != digest_of(entropy));
        ds41::StartupAgreement pair[2] = {make_base_agreement(2u), make_base_agreement(2u)};
        ds41::apply_tp2_residency_startup_agreement(pair[0], d);
        ds41::apply_tp2_residency_startup_agreement(pair[1], d);
        std::string err;
        REQ_CHECK(ds41::verify_cluster_agreement(pair, 2, &err));
        pair[1] = make_base_agreement(2u);
        ds41::apply_tp2_residency_startup_agreement(pair[1], digest_of(entropy));
        REQ_CHECK(!ds41::verify_cluster_agreement(pair, 2, &err));
    }
    // One Spark: the smallest layer limits the rows of a step, so `routed` must not make it smaller.
    const auto smallest = [](uint32_t total, bud::CapProfile profile) {
        Caps caps{};
        uint32_t lo = 0u, hi = 0u;
        REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(total, caps, lo, hi, /*min_layer_cap=*/72u, profile));
        return lo;
    };
    for (uint32_t total = 4500u; total <= 5800u; total += 100u) {
        REQ_CHECK(smallest(total, bud::CapProfile::Routed) >= smallest(total, bud::CapProfile::Entropy));
    }
}

// Two nodes with different values of DS41_TP2_CAP_PROFILE or DS41_TP2_EVICTION must not start. 7,680 slots are the smallest
// total: every layer has the minimum there, so only the loan's split tells the profiles apart. 7,681, 7,682 and 7,718 are
// the same for two of the three profiles.
static void test_mixed_cache_settings_are_refused() {
    namespace sa  = ds41::runtime::tp2_stage_a;
    namespace bud = ds41::tp2_budget;
    namespace tp2 = ds41::tp2;
    using Caps = std::array<uint32_t, tp2::kNumLayers>;
    constexpr uint32_t kLoan = 375u, kMinCap = 192u;
    for (const uint32_t total : {7680u, 7681u, 7682u, 7718u, 10080u, 10720u, 12000u}) {
        std::vector<ds41::StartupAgreement> all;
        std::vector<uint64_t> without_loan;
        for (const auto profile : {bud::CapProfile::Entropy, bud::CapProfile::Routed, bud::CapProfile::Tail}) {
            Caps caps{}, target{};
            uint32_t lo = 0u, hi = 0u;
            REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(total, caps, lo, hi, kMinCap, profile));
            REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(total + kLoan, target, lo, hi, kMinCap, profile));
            const Caps loan = ds41::tp2_ws::split_loan(caps, target, kLoan, tp2::kNumExperts);
            for (const char* rule : {"lfu", "corouted", "corouted-next"}) {
                tp2::Tp2ExpertCacheConfig cfg{};
                cfg.has_explicit_layer_caps = true;
                cfg.explicit_layer_caps     = caps;
                REQ_CHECK(tp2::parse_eviction_policy(rule, /*world_size=*/2, cfg.policy));
                tp2::Tp2ExpertCacheDir dir;
                REQ_CHECK(dir.init(cfg));
                all.push_back(make_base_agreement(2u));
                without_loan.push_back(dir.startup_digest_u64());
                ds41::apply_tp2_residency_startup_agreement(all.back(),
                                                            ds41::tp2_ws::fold_split(dir.startup_digest_u64(), loan));
                REQ_CHECK(ds41::tp2_ws::fold_split(dir.startup_digest_u64(), Caps{}) == dir.startup_digest_u64());
            }
        }
        for (size_t a = 0u; a < all.size(); ++a) {
            for (size_t b = 0u; b < all.size(); ++b) {
                const ds41::StartupAgreement pair[2] = {all[a], all[b]};
                std::string err;
                REQ_CHECK(ds41::verify_cluster_agreement(pair, 2, &err) == (a == b));
            }
        }
        if (total == 7680u) REQ_CHECK(without_loan[0] == without_loan[3]); // entropy and routed, both lfu
    }
}

// DS41_TP2_AVG_CAP=auto plans single slots instead of multiples of 40.
static void test_exact_total_slot_residency() {
    namespace sa  = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;
    using Caps = std::array<uint32_t, tp2::kNumLayers>;
    const auto weights = ds41::tp2_budget::default_1214_entropy_weights();
    std::array<uint32_t, tp2::kNumLayers> order{};
    for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) order[l] = l;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return weights[a] > weights[b]; });

    for (const int world : {1, 2}) {
        const auto     spec = ds41::tp::NvmeOffloadSpec::for_world(world);
        const uint32_t floor_cap = spec.min_layer_cap;
        for (uint32_t avg = 1u; avg <= tp2::kNumExperts; ++avg) {
            // A multiple of 40 gives the caps of the average cap, which the old formula computed like this.
            Caps old_caps{};
            REQ_CHECK(ds41::tp2_budget::compute_nonuniform_layer_caps(
                avg * tp2::kNumLayers, weights, old_caps, std::min(avg, floor_cap)));
            Caps base{};
            uint32_t base_min = 0u, base_max = 0u;
            REQ_CHECK(sa::compute_stage_a_layer_caps(avg, base, base_min, base_max, floor_cap));
            REQ_CHECK(base == old_caps);
            if (avg == tp2::kNumExperts) break;

            for (const uint32_t extra : {1u, 7u, 39u}) {
                Caps caps{};
                uint32_t mn = 0u, mx = 0u;
                REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(
                    avg * tp2::kNumLayers + extra, caps, mn, mx, floor_cap));
                uint32_t sum = 0u;
                for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
                    sum += caps[l];
                    REQ_CHECK(caps[l] >= base[l] && caps[l] <= tp2::kNumExperts);
                    REQ_CHECK(caps[l] >= mn && caps[l] <= mx);
                }
                REQ_CHECK(sum == avg * tp2::kNumLayers + extra);
                REQ_CHECK(mn >= base_min);
                // Heaviest layer first, the lower id on a tie, and full layers are skipped.
                uint32_t left = extra;
                Caps want = base;
                while (left > 0u) {
                    for (const uint32_t l : order) {
                        if (left > 0u && want[l] < tp2::kNumExperts) { ++want[l]; --left; }
                    }
                }
                REQ_CHECK(caps == want);
            }
        }
    }
    Caps caps{};
    uint32_t mn = 0u, mx = 0u;
    REQ_CHECK(!sa::compute_stage_a_layer_caps_for_total(39u, caps, mn, mx));
    REQ_CHECK(!sa::compute_stage_a_layer_caps_for_total(15361u, caps, mn, mx));
    REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(15360u, caps, mn, mx) && mn == 384u);

    // The solver uses the RAM up to less than one slot, and never less than the average cap did.
    for (const int world : {1, 2}) {
        const auto     spec   = ds41::tp::NvmeOffloadSpec::for_world(world);
        const uint64_t slot_b = spec.slot_bytes;
        const uint64_t aux_b  = 600ULL << 20;
        uint32_t       best_gain = 0u;
        for (uint64_t avail = 60000ULL; avail < 110000ULL; avail += 137ULL) {
            const uint64_t budget_b = (avail - sa::kDefaultAutoHeadroomMiB - 600ULL) << 20;
            const uint32_t total    = sa::solve_auto_total_slots(
                avail, 3072ULL, aux_b, 0ULL, slot_b, spec.min_layer_cap, spec.default_avg_cap);
            REQ_CHECK(total * slot_b <= budget_b && (total + 1u) * slot_b > budget_b);
            const uint32_t avg = sa::compute_auto_tp2_avg_cap(avail, 3072ULL, aux_b, 0ULL, slot_b);
            REQ_CHECK(total / tp2::kNumLayers == avg);
            best_gain = std::max(best_gain, total - avg * tp2::kNumLayers);

            // With a carve-out the plan for exactly these caps fits, and one more slot does not.
            const uint64_t co_b = 6000ULL << 20;
            const auto fits = [&](uint32_t t) {
                Caps c{};
                uint32_t lo = 0u, hi = 0u;
                REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(t, c, lo, hi, spec.min_layer_cap));
                return t * slot_b - sa::plan_carveout_resident_bytes(c, slot_b, co_b) <= budget_b;
            };
            const uint32_t with_co = sa::solve_auto_total_slots(
                avail, 3072ULL, aux_b, co_b, slot_b, spec.min_layer_cap, spec.default_avg_cap);
            REQ_CHECK(with_co >= total);
            REQ_CHECK(fits(with_co));
            REQ_CHECK(!fits(with_co + 1u));
        }
        REQ_CHECK(best_gain >= 38u);
        REQ_CHECK(sa::solve_auto_total_slots(0ULL, 3072ULL, aux_b, 0ULL, slot_b, spec.min_layer_cap,
                                             spec.default_avg_cap) == spec.default_avg_cap * tp2::kNumLayers);
        REQ_CHECK(sa::solve_auto_total_slots(5000ULL, 3072ULL, aux_b, 0ULL, slot_b, spec.min_layer_cap,
                                             spec.default_avg_cap) == 0u);
    }

    // Fewer slots can need more RAM: the caps change, and other layers fit into the carve-out. With 2,176 MiB of
    // carve-out and 88,602 MiB of RAM 10,520 compact slots fit, 10,519 do not.
    const auto budget_of = [](uint64_t ram_mib, uint64_t carveout_mib, uint64_t slot_b, uint32_t min_cap) {
        sa::AutoSlotBudget b{};
        b.avail_mib                = ram_mib + sa::kDefaultAutoHeadroomMiB;
        b.carveout_remaining_bytes = carveout_mib << 20;
        b.slot_bytes               = slot_b;
        b.min_layer_cap            = min_cap;
        b.fallback_avg_cap         = 252u;
        return b;
    };
    const auto own_total = [](const sa::AutoSlotBudget& b) { return sa::solve_common_auto_total_slots(&b, 1); };
    const auto entropy   = ds41::tp2_budget::CapProfile::Entropy;
    const uint64_t compact_b = tp2::compact_slot_layout(1152u).stride_bytes;
    const uint32_t min_cap2  = ds41::tp::NvmeOffloadSpec::for_world(2).min_layer_cap;
    const auto     uneven    = budget_of(88602ULL, 2176ULL, compact_b, min_cap2);
    const auto     peer      = budget_of((10519ULL * compact_b + (1ULL << 20) - 1ULL) >> 20, 0ULL, compact_b, min_cap2);
    REQ_CHECK(uneven.fits(10520u, entropy) && !uneven.fits(10519u, entropy));
    REQ_CHECK(own_total(uneven) >= 10520u && own_total(peer) == 10519u);
    const std::array<sa::AutoSlotBudget, 2> pair{uneven, peer};
    const uint32_t common = sa::solve_common_auto_total_slots(pair.data(), 2);
    REQ_CHECK(common == sa::solve_common_auto_total_slots(pair.data(), 2, entropy, 8u));
    REQ_CHECK(common == sa::solve_common_auto_total_slots(std::array<sa::AutoSlotBudget, 2>{peer, uneven}.data(), 2));
    REQ_CHECK(common < 10519u && uneven.fits(common, entropy) && peer.fits(common, entropy));
    for (uint32_t t = common + 1u; t <= 10519u; ++t) REQ_CHECK(!uneven.fits(t, entropy) || !peer.fits(t, entropy));

    // In general the common total is the largest one that every rank accepts, in any rank order. One rank alone gets
    // what it got before.
    for (const int world : {1, 2}) {
        const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world);
        for (const uint64_t slot_b : {spec.slot_bytes, world == 2 ? compact_b : tp2::compact_slot_layout(2304u).stride_bytes}) {
            for (uint32_t i = 0u; i < 60u; ++i) {
                const auto a = budget_of(70000ULL + 331ULL * i, (i * 977ULL) % 6500ULL, slot_b, spec.min_layer_cap);
                const auto b = budget_of(70000ULL + 331ULL * i + (i * 613ULL) % 1500ULL, (i * 1409ULL) % 6500ULL,
                                         slot_b, spec.min_layer_cap);
                const uint32_t ta = own_total(a), tb = own_total(b);
                REQ_CHECK(ta == sa::solve_auto_total_slots(a.avail_mib, 0ULL, 0ULL, a.carveout_remaining_bytes, slot_b,
                                                           a.min_layer_cap, a.fallback_avg_cap));
                const std::array<sa::AutoSlotBudget, 2> ab{a, b}, ba{b, a};
                const uint32_t t = sa::solve_common_auto_total_slots(ab.data(), 2);
                REQ_CHECK(t == sa::solve_common_auto_total_slots(ba.data(), 2) && t <= std::min(ta, tb));
                REQ_CHECK(a.fits(t, entropy) && b.fits(t, entropy));
                for (uint32_t u = t + 1u; u <= std::min(ta, tb); ++u) {
                    REQ_CHECK(!a.fits(u, entropy) || !b.fits(u, entropy));
                }
            }
        }
    }
    // DS41_TP1_ROTATE_SLOTS: 8 slots of each layer are not in its slab. The carve-out holds the shorter slabs, and the total is the
    // largest one for which these and all other slots fit. Counted as whole slabs, some totals would need more RAM than there is.
    for (const auto profile : {ds41::tp2_budget::CapProfile::Routed, entropy}) { // the shipped one and the other
        const auto     spec   = ds41::tp::NvmeOffloadSpec::for_world(1);
        const uint64_t slot_b = tp2::compact_slot_layout(2304u).stride_bytes;
        uint32_t       wrong  = 0u;
        for (uint32_t i = 0u; i < 200u; ++i) {
            auto b = budget_of(34000ULL + 337ULL * i, 200ULL + (i * 977ULL) % 6500ULL, slot_b, spec.min_layer_cap);
            const uint32_t whole = sa::solve_common_auto_total_slots(&b, 1, profile);
            const uint32_t total = sa::solve_common_auto_total_slots(&b, 1, profile, 8u);
            const uint64_t ram = (34000ULL + 337ULL * i) << 20;
            const auto fits = [&](uint32_t n) { // as the start allocates it, to the byte
                std::array<uint32_t, tp2::kNumLayers> caps{};
                uint32_t least = 0u, most = 0u;
                REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(n, caps, least, most, b.min_layer_cap, profile));
                if (least >= 16u) for (uint32_t& c : caps) c -= 8u;
                return n * slot_b <= ram + sa::plan_carveout_resident_bytes(caps, slot_b, b.carveout_remaining_bytes);
            };
            REQ_CHECK(fits(total));
            for (uint32_t n = total + 1u; n <= (ram + b.carveout_remaining_bytes) / slot_b; ++n) REQ_CHECK(!fits(n));
            wrong += fits(whole) ? 0u : 1u;
        }
        REQ_CHECK(wrong > 0u);
    }
    // A rank without /proc/meminfo takes part with its fallback cap, one without RAM stops everybody.
    std::array<sa::AutoSlotBudget, 2> odd{uneven, sa::AutoSlotBudget{}};
    odd[1].slot_bytes       = compact_b;
    odd[1].min_layer_cap    = min_cap2;
    odd[1].fallback_avg_cap = 252u;
    REQ_CHECK(sa::solve_common_auto_total_slots(odd.data(), 2) <= 252u * 40u);
    odd[1].avail_mib = 5000ULL;
    REQ_CHECK(sa::solve_common_auto_total_slots(odd.data(), 2) == 0u);

    // Both ranks compare all 40 caps at startup, so one slot more on one rank is refused.
    tp2::Tp2ExpertCacheConfig cfg{};
    cfg.has_explicit_layer_caps = true;
    tp2::Tp2ExpertCacheDir a, b;
    REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(252u * 40u + 13u, cfg.explicit_layer_caps, mn, mx));
    REQ_CHECK(a.init(cfg));
    REQ_CHECK(a.residency_agreement().avg_cap == 252u);
    REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(252u * 40u + 14u, cfg.explicit_layer_caps, mn, mx));
    REQ_CHECK(b.init(cfg));
    REQ_CHECK(a.startup_digest_u64() != b.startup_digest_u64());
}

// The memory check before the experts load counts the Engram buffers that the start takes later. A start it refuses is told a
// setting that ends well, and every automatic plan passes it.
static void test_budget_counts_engram_buffers() {
    namespace sa  = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;
    constexpr uint64_t kMiB = 1ULL << 20;
    const uint64_t whole_b = 80ULL * kMiB;
    for (const uint64_t engine_floor : {3584ULL, 5000ULL, 12000ULL}) for (const int world : {1, 2}) {
        const auto     spec    = ds41::tp::NvmeOffloadSpec::for_world(world);
        const uint64_t raw_b   = world == 1 ? 2u * tp2::kExpertSlotBytes : tp2::kExpertSlotBytes;
        const uint64_t slot_b  = tp2::compact_slot_layout(world == 1 ? 2304u : 1152u).stride_bytes;
        const uint64_t aux_b   = 920ULL * kMiB;
        // The Engram buffers and the reserve without what DS41_SCRATCH_FIT saves, both from test_engram_p32k_double_buf_host. The
        // longest passes of two nodes (18,432 rows) come only with an automatic plan.
        const uint64_t later_b = world == 1 ? 654258176ULL : 227426304ULL;
        const uint64_t head    = world == 1 ? 8704ULL : 9431ULL;
        const uint64_t start   = 2355ULL; // measured on one Spark, from the plan until it is ready: 8,704 MiB become 6.2 GiB
        struct Rows { uint64_t later_b, head; };
        const std::array<Rows, 2> rows{Rows{later_b, head}, world == 1 ? Rows{later_b, head} : Rows{255148032ULL, 9394ULL}};
        for (const uint64_t slot : {raw_b, slot_b}) {
            for (uint64_t avail = 60000ULL; avail < 110000ULL; avail += 251ULL) {
                for (const uint32_t cap : {40u * static_cast<uint32_t>(world), 110u * static_cast<uint32_t>(world), 128u * static_cast<uint32_t>(world), 150u * static_cast<uint32_t>(world)}) {
                    const uint64_t res = uint64_t{sa::residents_for_avg_cap(cap, slot)} * tp2::kNumLayers * slot;
                    uint32_t rec = 0u;
                    std::string err;
                    const bool before = sa::check_tp2_mem_budget(avail, engine_floor, res, aux_b + whole_b, slot, cap);
                    const bool now    = sa::check_tp2_mem_budget(avail, engine_floor, res, aux_b + whole_b, slot, cap, &rec, &err, 0ULL, later_b, head);
                    REQ_CHECK(before || !now);
                    REQ_CHECK(now == ((res + aux_b + whole_b + later_b + kMiB - 1ULL) / kMiB + engine_floor <= avail));
                    if (now) { REQ_CHECK(err.empty() && rec == cap); continue; }
                    // The advice, followed: it passes, and the start ends above the floor.
                    const auto at = err.find("DS41_TP2_AVG_CAP=");
                    REQ_CHECK(at != std::string::npos);
                    const uint32_t advice = static_cast<uint32_t>(std::stoul(err.substr(at + 17u)));
                    REQ_CHECK(advice > 0u && advice <= cap && err.find("smallest number that any rank names") != std::string::npos);
                    const uint64_t res2 = uint64_t{sa::residents_for_avg_cap(advice, slot)} * tp2::kNumLayers * slot;
                    REQ_CHECK(sa::check_tp2_mem_budget(avail, engine_floor, res2, aux_b + whole_b, slot, advice, nullptr, nullptr, 0ULL, later_b, head));
                    REQ_CHECK((res2 + aux_b) / kMiB + 1ULL + start + engine_floor <= avail);
                }
                // Automatic plans, also with a high DS41_MIN_FREE_MIB and with memory that MemAvailable does not show.
                for (const Rows& r : rows) for (const uint64_t floor : {3584ULL, 6000ULL, 8704ULL, 12000ULL}) {
                    for (const uint64_t hidden : {0ULL, 276ULL, 9000ULL}) {
                        sa::AutoSlotBudget b{avail, floor, aux_b, 0ULL, slot, r.head, spec.min_layer_cap, spec.default_avg_cap};
                        b.reserve_startup(whole_b + r.later_b, hidden);
                        const uint32_t total = sa::solve_common_auto_total_slots(&b, 1, ds41::tp2_budget::CapProfile::Routed);
                        REQ_CHECK(sa::check_tp2_mem_budget(avail, floor, uint64_t{total} * slot, aux_b + whole_b, slot,
                                                           total / tp2::kNumLayers, nullptr, nullptr, 0ULL, r.later_b, r.head));
                        // Raising the floor leaves the same room above it, including the same share of hidden memory.
                        const uint64_t normal = 3584ULL + sa::mib_up(whole_b + r.later_b);
                        const uint64_t unseen = std::min<uint64_t>(hidden, r.head > normal ? r.head - normal : 0ULL);
                        REQ_CHECK(b.target_headroom_mib == r.head + (floor - 3584ULL));
                        REQ_CHECK(b.avail_mib == avail + unseen);
                        REQ_CHECK(sa::mib_up(uint64_t{total} * slot + aux_b) + floor + (r.head - 3584ULL) <= avail + unseen);
                        // With the default floor the buffers change nothing in the plan of real servers.
                        if (floor == 3584ULL && hidden <= 276ULL) {
                            REQ_CHECK(total == sa::solve_auto_total_slots(avail + hidden, floor + whole_b / kMiB, aux_b, 0ULL, slot, spec.min_layer_cap,
                                                                          spec.default_avg_cap, ds41::tp2_budget::CapProfile::Routed, r.head));
                        }
                    }
                }
            }
        }
    }
    // At the launcher's 3072 + 512 MiB floor the exact common total must stay the same, also with rotation or a retry without it.
    for (const int world : {1, 2}) for (const uint32_t writable : {0u, 8u}) {
        if (world == 2 && writable) continue;
        const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world);
        const uint64_t slot = tp2::compact_slot_layout(spec.blob_offsets()).stride_bytes;
        const uint64_t head = sa::auto_headroom_mib(world, true) - (world == 2 ? 334ULL : 0ULL); // two nodes with long chunks
        const uint64_t later = whole_b + tp2::writable_slab_count(writable, slot) * 2ULL * kMiB +
                               (world == 1 ? 654258176ULL : 255148032ULL);
        const auto profile = ds41::tp2_budget::CapProfile::Routed;
        std::array<sa::AutoSlotBudget, 2> old{}, now{}, raised{};
        for (int rank = 0; rank < world; ++rank) {
            const uint64_t hidden = rank ? 0ULL : 276ULL, avail = rank ? 96000ULL : 95000ULL;
            const uint64_t display = (rank ? 831ULL : 2500ULL) * kMiB;
            const uint64_t floor = 3584ULL + (later + kMiB - 1) / kMiB;
            const uint64_t unseen = std::min<uint64_t>(hidden, head > floor ? head - floor : 0ULL);
            old[rank] = {avail + unseen, floor, 920ULL * kMiB, display, slot, head, spec.min_layer_cap, spec.default_avg_cap};
            now[rank] = {avail, 3584ULL, 920ULL * kMiB, display, slot, head, spec.min_layer_cap, spec.default_avg_cap};
            raised[rank] = now[rank];
            raised[rank].min_free_ram_mib += 1024;
            raised[rank].reserve_startup(later, hidden);
            now[rank].reserve_startup(later, hidden);
        }
        const auto total = sa::solve_common_auto_total_slots(now.data(), world, profile, writable);
        REQ_CHECK(total == sa::solve_common_auto_total_slots(old.data(), world, profile, writable));
        REQ_CHECK(total > sa::solve_common_auto_total_slots(raised.data(), world, profile, writable));

        // With the same admission floor, only the two-node plan gives up slots for extra headroom.
        auto extra = now;
        for (int rank = 0; rank < world; ++rank) {
            extra[rank].target_headroom_mib += sa::resolve_tp2_extra_headroom_mib(world, "auto", "2048");
        }
        const auto fewer = sa::solve_common_auto_total_slots(extra.data(), world, profile, writable);
        REQ_CHECK(world == 2 ? fewer > 0u && fewer < total : fewer == total);
        if (world == 2) REQ_CHECK(extra[0].fits(fewer, profile) && extra[1].fits(fewer, profile));
    }
    // With DS41_TP1_ROTATE_SLOTS, 8 slots of each layer lie in slabs of their own. The slabs of the layers are shorter, so others of them
    // fit into the display memory. An automatic plan knows that. A fixed cap that starts without these slots may not start with them:
    // then the runtime plans again without them.
    {
        const auto     spec    = ds41::tp::NvmeOffloadSpec::for_world(1);
        const uint64_t slot    = tp2::compact_slot_layout(2304u).stride_bytes;
        const uint64_t aux_8   = 920ULL * kMiB, later_b = 654258176ULL, page = 2ULL * kMiB; // 8 places for prompts
        const uint64_t aux_20  = aux_8 + 2ULL * (sa::large_prefill_bank_slots(1) - sa::kDefaultModeBPrefillBankSlots) * slot;
        const uint64_t floor   = 3584ULL;
        const auto     profile = ds41::tp2_budget::CapProfile::Routed;
        const auto     pages   = [&](uint32_t writable) { return whole_b + tp2::writable_slab_count(writable, slot) * page; };
        const auto     up      = [&](uint64_t bytes) { return (bytes + page - 1ULL) / page * page; };
        REQ_CHECK(tp2::writable_slab_count(0u, slot) == 0u && tp2::writable_slab_count(8u, slot) == 6u && tp2::writable_slots_in_slab(slot) == 59u);
        const auto needs = [&](uint32_t total, uint64_t display, uint64_t aux_b, uint32_t writable) -> uint64_t { // the least MemAvailable
            std::array<uint32_t, tp2::kNumLayers> caps{};
            uint32_t least = 0u, most = 0u;
            REQ_CHECK(sa::compute_stage_a_layer_caps_for_total(total, caps, least, most, spec.min_layer_cap, profile));
            if (!tp2::rotate_slots_fit(writable, least)) return 0ULL; // the server runs without them
            for (uint32_t& n : caps) n -= writable;
            const uint64_t inside = sa::plan_carveout_resident_bytes(caps, slot, display);
            // What the slabs take, in whole pages, is not more than what is counted for them.
            std::array<uint32_t, tp2::kNumLayers> so_far{};
            uint64_t taken = 0ULL, in_display = 0ULL;
            for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
                so_far[l] = caps[l];
                const uint64_t before = std::exchange(in_display, sa::plan_carveout_resident_bytes(so_far, slot, display));
                if (in_display == before) taken += up(caps[l] * slot);
            }
            for (uint32_t left = tp2::kNumLayers * writable, n = 0u; left > 0u; left -= n) {
                n = std::min(left, tp2::writable_slots_in_slab(slot));
                taken += up(n * slot);
            }
            const uint64_t resident = uint64_t{total} * slot;
            REQ_CHECK(in_display == inside && taken <= resident - inside + pages(writable));
            const uint64_t edge = floor + sa::mib_up(resident - inside + aux_b + pages(writable) + later_b);
            for (const uint64_t avail : {edge, edge - uint64_t{1}}) {
                REQ_CHECK((avail == edge) == sa::check_tp2_mem_budget(avail, floor, resident, aux_b + pages(writable), slot, 0u, nullptr, nullptr, inside, later_b));
            }
            return edge;
        };
        const auto plan = [&](uint64_t avail, uint64_t display, uint64_t aux_b, uint64_t head, uint32_t writable) {
            const sa::AutoSlotBudget b{avail, floor + sa::mib_up(pages(writable) + later_b), aux_b, display, slot, head, spec.min_layer_cap, spec.default_avg_cap};
            return sa::solve_common_auto_total_slots(&b, 1, profile, writable);
        };
        uint32_t planned = 0u, again = 0u;
        for (const uint64_t aux_b : {aux_8, aux_20}) for (const uint64_t display : {0ULL, 1ULL * kMiB, 831ULL * kMiB, 2500ULL * kMiB, 6400ULL * kMiB}) {
            for (uint64_t avail = 60000ULL; avail < 110000ULL; avail += 397ULL) for (const uint64_t head : {sa::auto_headroom_mib(1), sa::auto_headroom_mib(1, true), floor}) {
                for (const uint32_t writable : {0u, 8u}) {
                    const uint64_t edge = needs(plan(avail, display, aux_b, head, writable), display, aux_b, writable);
                    REQ_CHECK(edge <= avail);
                    planned += edge > 0ULL ? 1u : 0u;
                }
            }
            for (uint32_t cap = 16u; cap <= 160u; ++cap) { // DS41_TP2_AVG_CAP
                const uint32_t total = tp2::kNumLayers * sa::residents_for_avg_cap(cap, slot);
                const uint64_t with = needs(total, display, aux_b, 8u), without = needs(total, display, aux_b, 0u);
                REQ_CHECK(display > 1ULL * kMiB || with <= without + 13ULL); // the six slabs
                again += with > without + 13ULL ? 1u : 0u;
                if (cap == 40u && display == 831ULL * kMiB) REQ_CHECK(with >= without + 138ULL);
            }
        }
        REQ_CHECK(planned > 6000u && again > 20u);
        // One Spark as shipped with 4M tokens of context, measured on 26 December: 100871 MiB available, 1 MiB of display memory left for
        // experts. The larger prompt buffers and the reserve for sorted slots cost about 33 places, the slots that the drive can write one more at most.
        const uint32_t before = plan(100871ULL, 1ULL * kMiB, aux_8, sa::auto_headroom_mib(1), 0u), now = plan(100871ULL, 1ULL * kMiB, aux_20, sa::auto_headroom_mib(1, true), 0u),
                       with = plan(100871ULL, 1ULL * kMiB, aux_20, sa::auto_headroom_mib(1, true), 8u);
        const uint64_t edge = needs(with, 1ULL * kMiB, aux_20, 8u);
        std::printf("  one Spark, 4M tokens: %u places before, %u now, %u with 8 of each layer for the drive, that start needs %llu MiB of 100871\n", before, now, with, static_cast<unsigned long long>(edge));
        REQ_CHECK(before - now >= 30u && before - now <= 36u && now - with <= 1u && edge + 4096ULL <= 100871ULL);
    }
    // Two ranks with different free memory name different numbers. The smaller one passes on both.
    {
        const uint64_t slot = tp2::kExpertSlotBytes, aux_b = 1000ULL * kMiB, res = 250ULL * 40ULL * slot;
        uint32_t a = 0u, b = 0u;
        REQ_CHECK(!sa::check_tp2_mem_budget(92000ULL, 3584ULL, res, aux_b, slot, 250u, &a, nullptr, 0ULL, 227426304ULL, 9431ULL));
        REQ_CHECK(!sa::check_tp2_mem_budget(88000ULL, 3584ULL, res, aux_b, slot, 250u, &b, nullptr, 0ULL, 227426304ULL, 9431ULL));
        REQ_CHECK(b < a);
        for (const uint64_t avail : {92000ULL, 88000ULL}) {
            REQ_CHECK(sa::check_tp2_mem_budget(avail, 3584ULL, uint64_t{b} * 40ULL * slot, aux_b, slot, b, nullptr, nullptr, 0ULL, 227426304ULL, 9431ULL));
        }
        // No room for one expert per layer: no setting is named, because 0 is none.
        std::string err;
        REQ_CHECK(!sa::check_tp2_mem_budget(8000ULL, 3584ULL, res, aux_b, slot, 250u, &a, &err, 0ULL, 227426304ULL, 9431ULL));
        REQ_CHECK(a == 0u && err.find("DS41_TP2_AVG_CAP") == std::string::npos && err.find("too little free RAM") != std::string::npos);
        // Display memory for the experts does not help a start that has no RAM for the rest.
        REQ_CHECK(!sa::check_tp2_mem_budget(4584ULL, 3584ULL, 80ULL * slot, aux_b, slot, 2u, &a, &err, 80ULL * slot, 28ULL * kMiB, 9431ULL));
        REQ_CHECK(a == 0u && err.find("too little free RAM") != std::string::npos);
    }
    // The advice of before: a setting that passed and ended about 620 MiB too low.
    {
        const uint64_t slot = 2u * tp2::kExpertSlotBytes, aux_b = 1000ULL * kMiB, avail = 100000ULL;
        uint32_t rec = 0u;
        REQ_CHECK(!sa::check_tp2_mem_budget(avail, 3584ULL, 150ULL * 40ULL * slot, aux_b, slot, 150u, &rec));
        const uint64_t left = avail - uint64_t{rec} * 40ULL * 18ULL - 1000ULL;
        REQ_CHECK(rec == 132u && left >= 3584ULL && left - 624ULL < 3584ULL);
        REQ_CHECK(!sa::check_tp2_mem_budget(avail, 3584ULL, 150ULL * 40ULL * slot, aux_b, slot, 150u, &rec, nullptr, 0ULL, 654258176ULL, 8704ULL));
        REQ_CHECK(rec == 125u);
    }
}

static void test_expb_validation_and_mode_b_residency_bootstrap() {
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;

    // 1. Validate strict 9.000 MiB production geometry & reject mismatches
    {
        auto idx0 = make_synthetic_expb_index(0u, 2u, tp2::kExpertSlotBytes);
        std::string err;
        REQ_CHECK(sa::validate_expb_for_tp2_runtime(idx0, 0, &err));
        REQ_CHECK(!sa::validate_expb_for_tp2_runtime(idx0, 1, &err)); // rank mismatch

        auto idx_w4 = make_synthetic_expb_index(0u, 4u, tp2::kExpertSlotBytes);
        REQ_CHECK(!sa::validate_expb_for_tp2_runtime(idx_w4, 0, &err)); // world_size != 2

        auto idx_bad_i = idx0;
        idx_bad_i.hdr.inter_rank = 576u;
        REQ_CHECK(!sa::validate_expb_for_tp2_runtime(idx_bad_i, 0, &err));

        auto idx_bad_stride = make_synthetic_expb_index(0u, 2u, 65536ULL);
        REQ_CHECK(!sa::validate_expb_for_tp2_runtime(idx_bad_stride, 0, &err));

        // Canonical W=1 (18 MiB, I=2304) EXPB offload validation
        const auto w1_spec = ds41::tp::NvmeOffloadSpec::for_world(1);
        auto idx_w1 = make_synthetic_expb_index(0u, 1u, w1_spec.slot_bytes);
        idx_w1.hdr.inter_rank = static_cast<uint32_t>(w1_spec.inter_per_rank);
        idx_w1.hdr.payload_bytes = w1_spec.payload_bytes;
        REQ_CHECK(sa::validate_expb_for_offload_runtime(idx_w1, 1, 0, &err));
        REQ_CHECK(!sa::validate_expb_for_offload_runtime(idx_w1, 2, 0, &err));
        REQ_CHECK(!sa::validate_expb_for_offload_runtime(idx_w1, 1, 1, &err));
        REQ_CHECK(!sa::validate_expb_for_offload_runtime(idx_w1, 4, 0, &err));
    }

    // 2. End-to-end Mode B VMM residency initialization on 2 independent ranks (compact 64 KiB slots for fast ASan)
    constexpr uint64_t kTestSlotBytes = 65536ULL;
    auto run_rank_bootstrap = [&](uint32_t rank,
                                  const std::array<uint32_t, tp2::kNumLayers>& caps,
                                  bool reverse_l0,
                                  uint64_t& out_digest) {
        const auto expb_idx = make_synthetic_expb_index(rank, 2u, kTestSlotBytes, reverse_l0);

        std::array<std::array<uint64_t, tp2::kSlabsPerLayer>, tp2::kNumLayers> slab_bytes{};
        uint32_t active_slabs = 0u;
        REQ_CHECK(tp2::plan_mode_b_layer_slab_sizes(caps, kTestSlotBytes, slab_bytes, &active_slabs));
        REQ_CHECK(active_slabs == tp2::kNumLayers);

        std::array<std::array<tp2::Tp2HostNumaSlab, tp2::kSlabsPerLayer>, tp2::kNumLayers> res_slabs{};
        for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
            for (uint32_t k = 0u; k < tp2::kSlabsPerLayer; ++k) {
                if (slab_bytes[l][k] > 0ULL) {
                    REQ_CHECK(res_slabs[l][k].alloc(static_cast<size_t>(slab_bytes[l][k]), false, true));
                }
            }
        }
        tp2::Tp2HostNumaSlab staging_slab{};
        tp2::Tp2HostNumaSlab pad_slab{};
        REQ_CHECK(staging_slab.alloc(static_cast<size_t>(4u * kTestSlotBytes), false, true));
        REQ_CHECK(pad_slab.alloc(tp2::kPageBytes, true, true));

        std::vector<tp2::RegisteredBufDesc> bufs;
        REQ_CHECK(sa::build_mode_b_registered_buffers(res_slabs, staging_slab, pad_slab, kTestSlotBytes, bufs));
        REQ_CHECK(bufs.size() == static_cast<size_t>(sa::kModeBPadBufIdx) + 1u);
        REQ_CHECK(bufs.size() == 162u);

        // Deterministic synthetic NVMe backing: stamps (layer, disk_slot) signature into each 64 KiB slot
        auto sim_read = [&](uint64_t file_offset, void* dst, uint32_t len) -> bool {
            if (file_offset < expb_idx.hdr.data_offset) return false;
            const uint64_t rel = file_offset - expb_idx.hdr.data_offset;
            const uint64_t gidx = rel / kTestSlotBytes;
            const uint32_t l = static_cast<uint32_t>(gidx / tp2::kNumExperts);
            const uint32_t s = static_cast<uint32_t>(gidx % tp2::kNumExperts);
            const uint8_t tag = static_cast<uint8_t>(((l * 31u) ^ (s * 17u) ^ 0x5Au) & 0xFFu);
            std::memset(dst, tag, len);
            return true;
        };

        tp2::Tp2NvmeUringEngine uring{};
        tp2::Tp2NvmeEngineConfig ucfg{};
        ucfg.enable_apst_keepalive = false;
        REQ_CHECK(uring.init(ucfg,
                             std::make_unique<tp2::SimUringBackend>(sim_read),
                             bufs,
                             sa::kModeBPadBufIdx,
                             pad_slab.data()));

        tp2::Tp2PoolBacking backing{};
        backing.mode                   = tp2::PoolBackingMode::DirectHostNumaVmm;
        backing.slot_bytes             = kTestSlotBytes;
        backing.file_data_offset       = expb_idx.hdr.data_offset;
        backing.demand_staging_base    = staging_slab.bytes_ptr();
        backing.demand_staging_slots   = 4u;
        backing.demand_staging_buf_idx = sa::kModeBStagingBufIdx;
        backing.resident_is_device_mem = false;
        for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
            for (uint32_t k = 0u; k < tp2::kSlabsPerLayer; ++k) {
                backing.direct_vmm_slabs[l][k] = res_slabs[l][k] ? res_slabs[l][k].bytes_ptr() : nullptr;
            }
        }

        auto split_table = std::make_unique<tp2::Tp2SplitSlotTable>();
        tp2::Tp2ExpertCacheDir cache_dir{};
        std::string err;
        REQ_CHECK(sa::preload_mode_b_residency_from_expb(
            expb_idx, caps, 4096u, uring, backing, *split_table, cache_dir, out_digest, &err));
        REQ_CHECK(out_digest != 0ULL);
        REQ_CHECK(cache_dir.min_layer_cap() == caps[0]);

        // Verify hot_slot_ptrs population and exact NVMe payload bytes for every layer!
        for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
            uint32_t hot_cnt = 0u;
            for (uint16_t e = 0u; e < tp2::kNumExperts; ++e) {
                const uint8_t* hp = split_table->load_hot_ptr_acquire(l, e);
                const uint8_t* cp = split_table->load_cold_staging_ptr_acquire(l, e);
                REQ_CHECK(cp == nullptr);
                const uint16_t ds = expb_idx.disk_slot_of[l][e];
                if (ds < caps[l]) {
                    REQ_CHECK(hp != nullptr);
                    REQ_CHECK(hp == backing.resident_slot_ptr(l, ds));
                    const uint8_t expected_tag = static_cast<uint8_t>(((l * 31u) ^ (ds * 17u) ^ 0x5Au) & 0xFFu);
                    REQ_CHECK(hp[0] == expected_tag && hp[kTestSlotBytes - 1u] == expected_tag);
                    ++hot_cnt;
                } else {
                    REQ_CHECK(hp == nullptr);
                }
            }
            REQ_CHECK(hot_cnt == caps[l]);
        }

        uring.shutdown();
    };

    std::array<uint32_t, tp2::kNumLayers> caps_a{};
    caps_a.fill(3u);

    uint64_t digest_r0 = 0ULL;
    uint64_t digest_r1 = 0ULL;
    run_rank_bootstrap(0u, caps_a, false, digest_r0);
    run_rank_bootstrap(1u, caps_a, false, digest_r1);
    REQ_CHECK(digest_r0 == digest_r1);

    // Verify StartupAgreement passes with identical Mode B residency digests
    ds41::StartupAgreement sa_pair[2] = {make_base_agreement(2u), make_base_agreement(2u)};
    ds41::apply_tp2_residency_startup_agreement(sa_pair[0], digest_r0);
    ds41::apply_tp2_residency_startup_agreement(sa_pair[1], digest_r1);
    std::string agree_err;
    REQ_CHECK(ds41::verify_cluster_agreement(sa_pair, 2, &agree_err));

    // Mutate order on Rank 1 -> residency digest MUST diverge and fail cluster agreement!
    uint64_t digest_r1_rev = 0ULL;
    run_rank_bootstrap(1u, caps_a, true, digest_r1_rev);
    REQ_CHECK(digest_r1_rev != digest_r0);
    sa_pair[1] = make_base_agreement(2u);
    ds41::apply_tp2_residency_startup_agreement(sa_pair[1], digest_r1_rev);
    REQ_CHECK(!ds41::verify_cluster_agreement(sa_pair, 2, &agree_err));
}

static void test_mode_a_cuda_malloc_residency_bootstrap() {
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;

    constexpr uint64_t kTestSlotBytes = 65536ULL;
    auto run_mode_a_rank = [&](uint32_t rank,
                               const std::array<uint32_t, tp2::kNumLayers>& caps,
                               bool reverse_l0,
                               uint64_t& out_digest,
                               std::array<uint32_t, 2> loan = {}) { // loan slots of layers 0 and 1
        const auto expb_idx = make_synthetic_expb_index(rank, 2u, kTestSlotBytes, reverse_l0);

        // Mode A registers ONLY {staging_slab, pad_slab} (2 buffers: idx 0 & idx 1).
        tp2::Tp2HostNumaSlab staging_slab{};
        tp2::Tp2HostNumaSlab pad_slab{};
        constexpr uint32_t kTestStagingSlots = 8u;
        REQ_CHECK(staging_slab.alloc(static_cast<size_t>(kTestStagingSlots * kTestSlotBytes), false, true));
        REQ_CHECK(pad_slab.alloc(tp2::kPageBytes, true, true));

        std::vector<tp2::RegisteredBufDesc> bufs;
        REQ_CHECK(sa::build_mode_a_registered_buffers(staging_slab, pad_slab, bufs));
        REQ_CHECK(bufs.size() == 2u);
        REQ_CHECK(sa::kModeAStagingBufIdx == 0u && sa::kModeAPadBufIdx == 1u);

        // Allocate contiguous per-layer resident slabs (simulating cudaMalloc + Display Carve-Out)
        std::array<std::vector<uint8_t>, tp2::kNumLayers> res_mem{};
        tp2::Tp2PoolBacking backing{};
        backing.mode                   = tp2::PoolBackingMode::HybridCudaMallocHostNuma;
        backing.slot_bytes             = kTestSlotBytes;
        backing.file_data_offset       = expb_idx.hdr.data_offset;
        backing.demand_staging_base    = staging_slab.bytes_ptr();
        backing.demand_staging_slots   = kTestStagingSlots;
        backing.demand_staging_buf_idx = sa::kModeAStagingBufIdx;
        backing.resident_is_device_mem = false; // Host simulation memory
        for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
            res_mem[l].assign(static_cast<size_t>(caps[l]) * static_cast<size_t>(kTestSlotBytes), 0u);
            backing.resident_layer_bases[l] = res_mem[l].data();
        }
        backing.loan_begin    = caps;
        backing.loan_count[0] = loan[0];
        backing.loan_count[1] = loan[1];

        auto sim_read = [&](uint64_t file_offset, void* dst, uint32_t len) -> bool {
            if (file_offset < expb_idx.hdr.data_offset) return false;
            const uint64_t rel = file_offset - expb_idx.hdr.data_offset;
            const uint64_t gidx = rel / kTestSlotBytes;
            const uint32_t l = static_cast<uint32_t>(gidx / tp2::kNumExperts);
            const uint32_t s = static_cast<uint32_t>(gidx % tp2::kNumExperts);
            const uint8_t tag = static_cast<uint8_t>(((l * 29u) ^ (s * 13u) ^ 0xA5u) & 0xFFu);
            std::memset(dst, tag, len);
            return true;
        };

        tp2::Tp2NvmeUringEngine uring{};
        tp2::Tp2NvmeEngineConfig ucfg{};
        ucfg.enable_apst_keepalive = false;
        REQ_CHECK(uring.init(ucfg,
                             std::make_unique<tp2::SimUringBackend>(sim_read),
                             bufs,
                             sa::kModeAPadBufIdx,
                             pad_slab.data()));

        auto split_table = std::make_unique<tp2::Tp2SplitSlotTable>();
        tp2::Tp2ExpertCacheDir cache_dir{};
        std::string err;
        uint64_t copy_calls = 0ULL;
        REQ_CHECK(sa::preload_mode_a_residency_from_expb(
            expb_idx, caps, 4096u, uring, backing, *split_table, cache_dir, out_digest,
            [&](uint8_t* dst, const uint8_t* src, size_t n) -> bool {
                std::memcpy(dst, src, n);
                ++copy_calls;
                return true;
            },
            &err));
        REQ_CHECK(out_digest != 0ULL);
        uint64_t expected_copies = 0ULL;
        for (uint32_t c : caps) expected_copies += c;
        REQ_CHECK(copy_calls == expected_copies);

        // Verify hot_slot_ptrs population and exact payload bytes copied into every Mode A resident slot!
        for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
            uint32_t hot_cnt = 0u;
            for (uint16_t e = 0u; e < tp2::kNumExperts; ++e) {
                const uint8_t* hp = split_table->load_hot_ptr_acquire(l, e);
                const uint8_t* cp = split_table->load_cold_staging_ptr_acquire(l, e);
                REQ_CHECK(cp == nullptr);
                const uint16_t ds = expb_idx.disk_slot_of[l][e];
                if (ds < caps[l]) {
                    REQ_CHECK(hp == backing.resident_slot_ptr(l, ds));
                    const uint8_t expected_tag = static_cast<uint8_t>(((l * 29u) ^ (ds * 13u) ^ 0xA5u) & 0xFFu);
                    REQ_CHECK(hp[0] == expected_tag && hp[kTestSlotBytes - 1u] == expected_tag);
                    ++hot_cnt;
                } else {
                    REQ_CHECK(hp == nullptr);
                }
            }
            REQ_CHECK(hot_cnt == caps[l]);
        }
        uring.shutdown();
    };

    // Exercise multi-batch preload (> kTestStagingSlots = 8) across all 40 layers
    std::array<uint32_t, tp2::kNumLayers> caps_a{};
    caps_a.fill(11u);
    uint64_t dig_r0 = 0ULL, dig_r1 = 0ULL, dig_r1_rev = 0ULL;
    run_mode_a_rank(0u, caps_a, false, dig_r0);
    run_mode_a_rank(1u, caps_a, false, dig_r1);
    REQ_CHECK(dig_r0 == dig_r1);

    ds41::StartupAgreement sa_pair[2] = {make_base_agreement(2u), make_base_agreement(2u)};
    ds41::apply_tp2_residency_startup_agreement(sa_pair[0], dig_r0);
    ds41::apply_tp2_residency_startup_agreement(sa_pair[1], dig_r1);
    std::string agree_err;
    REQ_CHECK(ds41::verify_cluster_agreement(sa_pair, 2, &agree_err));

    // The same number of loan slots shared out differently among the layers is a different start state.
    uint64_t dig_loan = 0ULL, dig_same_loan = 0ULL, dig_other_loan = 0ULL;
    run_mode_a_rank(0u, caps_a, false, dig_loan, {3u, 1u});
    run_mode_a_rank(1u, caps_a, false, dig_same_loan, {3u, 1u});
    run_mode_a_rank(1u, caps_a, false, dig_other_loan, {1u, 3u});
    REQ_CHECK(dig_loan == dig_same_loan && dig_loan != dig_other_loan && dig_loan != dig_r0);

    run_mode_a_rank(1u, caps_a, true, dig_r1_rev);
    REQ_CHECK(dig_r1_rev != dig_r0);
    sa_pair[1] = make_base_agreement(2u);
    ds41::apply_tp2_residency_startup_agreement(sa_pair[1], dig_r1_rev);
    REQ_CHECK(!ds41::verify_cluster_agreement(sa_pair, 2, &agree_err));

    // Verify pipelined ping-pong Mode A preload matches non-pipelined Mode A bit-for-bit,
    // enforces wait-before-reuse across halves, handles 1-slot fallback, and always drains on error.
    {
        auto run_pipelined = [&](uint32_t staging_slots, uint32_t fail_on_copy_call) {
            constexpr uint64_t kSlotBytes = 65536ULL;
            const auto idx = make_synthetic_expb_index(0u, 2u, kSlotBytes, false);
            std::array<uint32_t, tp2::kNumLayers> caps{};
            for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) caps[l] = (l % 3u == 0u) ? 13u : 7u;

            tp2::Tp2HostNumaSlab stg_ref{}, stg_pipe{}, pad_slab{};
            REQ_CHECK(stg_ref.alloc(static_cast<size_t>(staging_slots * kSlotBytes), false, true));
            REQ_CHECK(stg_pipe.alloc(static_cast<size_t>(staging_slots * kSlotBytes), false, true));
            REQ_CHECK(pad_slab.alloc(tp2::kPageBytes, true, true));

            std::array<std::vector<uint8_t>, tp2::kNumLayers> res_ref{}, res_pipe{};
            auto make_backing = [&](std::array<std::vector<uint8_t>, tp2::kNumLayers>& res,
                                    tp2::Tp2HostNumaSlab& stg) {
                tp2::Tp2PoolBacking b{};
                b.mode                   = tp2::PoolBackingMode::HybridCudaMallocHostNuma;
                b.slot_bytes             = kSlotBytes;
                b.file_data_offset       = idx.hdr.data_offset;
                b.demand_staging_base    = stg.bytes_ptr();
                b.demand_staging_slots   = staging_slots;
                b.demand_staging_buf_idx = sa::kModeAStagingBufIdx;
                b.resident_is_device_mem = false;
                for (uint32_t l = 0u; l < tp2::kNumLayers; ++l) {
                    res[l].assign(static_cast<size_t>(caps[l]) * static_cast<size_t>(kSlotBytes), 0u);
                    b.resident_layer_bases[l] = res[l].data();
                }
                return b;
            };

            auto sim_read = [&](uint64_t file_off, void* dst, uint32_t len) -> bool {
                REQ_CHECK(len == kSlotBytes);
                const uint64_t rel = (file_off - idx.hdr.data_offset) / kSlotBytes;
                const uint32_t l = static_cast<uint32_t>(rel / tp2::kNumExperts);
                const uint32_t ds = static_cast<uint32_t>(rel % tp2::kNumExperts);
                const uint8_t tag = static_cast<uint8_t>(((l * 29u) ^ (ds * 13u) ^ 0x5Au) & 0xFFu);
                std::memset(dst, tag, len);
                return true;
            };

            auto init_uring = [&](tp2::Tp2NvmeUringEngine& u, tp2::Tp2HostNumaSlab& stg) {
                std::vector<tp2::RegisteredBufDesc> bufs;
                REQ_CHECK(sa::build_mode_a_registered_buffers(stg, pad_slab, bufs));
                tp2::Tp2NvmeEngineConfig ucfg{};
                ucfg.enable_apst_keepalive = false;
                REQ_CHECK(u.init(ucfg, std::make_unique<tp2::SimUringBackend>(sim_read),
                                 bufs, sa::kModeAPadBufIdx, pad_slab.data()));
            };

            tp2::Tp2PoolBacking b_ref = make_backing(res_ref, stg_ref);
            tp2::Tp2PoolBacking b_pipe = make_backing(res_pipe, stg_pipe);
            tp2::Tp2NvmeUringEngine u_ref{}, u_pipe{};
            init_uring(u_ref, stg_ref);
            init_uring(u_pipe, stg_pipe);

            auto st_ref = std::make_unique<tp2::Tp2SplitSlotTable>();
            auto st_pipe = std::make_unique<tp2::Tp2SplitSlotTable>();
            tp2::Tp2ExpertCacheDir cd_ref{}, cd_pipe{};
            uint64_t dig_ref = 0ULL, dig_pipe = 0ULL;
            std::string err;

            REQ_CHECK(sa::preload_mode_a_residency_from_expb(
                idx, caps, 4096u, u_ref, b_ref, *st_ref, cd_ref, dig_ref,
                [](uint8_t* dst, const uint8_t* src, size_t n) -> bool {
                    std::memcpy(dst, src, n);
                    return true;
                },
                &err));

            const uint32_t halves = staging_slots >= 2u ? 2u : 1u;
            const uint32_t half_slots = std::min<uint32_t>(staging_slots, 16u) / halves;
            bool busy[2] = {false, false};
            std::vector<uint32_t> marked_halves;
            uint32_t waits = 0u, drains = 0u, copies = 0u;

            const bool ok = sa::preload_mode_a_residency_from_expb_pipelined(
                idx, caps, 4096u, u_pipe, b_pipe, *st_pipe, cd_pipe, dig_pipe,
                [&](uint8_t* dst, const uint8_t* src, size_t n) -> bool {
                    ++copies;
                    if (fail_on_copy_call != 0u && copies == fail_on_copy_call) return false;
                    // Verify `src` belongs to a half that is NOT currently busy (wait ran before overwrite).
                    const uintptr_t off = static_cast<uintptr_t>(src - stg_pipe.bytes_ptr());
                    const uint32_t slot_idx = static_cast<uint32_t>(off / kSlotBytes);
                    const uint32_t h = slot_idx / half_slots;
                    REQ_CHECK(h < halves && !busy[h]);
                    std::memcpy(dst, src, n);
                    return true;
                },
                [&](uint32_t h) -> bool {
                    REQ_CHECK(h < halves && busy[h]);
                    busy[h] = false;
                    ++waits;
                    return true;
                },
                [&](uint32_t h) -> bool {
                    REQ_CHECK(h < halves && !busy[h]);
                    busy[h] = true;
                    marked_halves.push_back(h);
                    return true;
                },
                [&]() -> bool {
                    REQ_CHECK(!busy[0] && !busy[1]);
                    ++drains;
                    return true;
                },
                &err);

            if (fail_on_copy_call == 0u) {
                REQ_CHECK(ok && dig_pipe == dig_ref && res_pipe == res_ref);
                REQ_CHECK(drains == 1u && waits == marked_halves.size());
                if (halves == 2u) {
                    REQ_CHECK(marked_halves.size() >= 4u);
                    for (size_t i = 0u; i < marked_halves.size(); ++i) {
                        REQ_CHECK(marked_halves[i] == static_cast<uint32_t>(i & 1u));
                    }
                }
            } else {
                REQ_CHECK(!ok && dig_pipe == 0ULL);
                // Even on mid-stream error, any previously marked half must be waited and drained!
                REQ_CHECK(!busy[0] && !busy[1] && drains == 1u);
            }
            u_ref.shutdown();
            u_pipe.shutdown();
        };

        run_pipelined(16u, 0u);  // standard 16-slot staging -> 2 x 8 ping-pong
        run_pipelined(8u, 0u);   // 8-slot staging -> 2 x 4 ping-pong
        run_pipelined(1u, 0u);   // degenerate 1-slot staging -> 1 x 1 fallback
        run_pipelined(16u, 15u); // injected mid-stream failure after half 0 marked -> must drain!
    }
}

static void test_compact_votes_and_split_row_limit() {
    namespace sa = ds41::runtime::tp2_stage_a;
    // Compact residents: every rank has to agree, and several ranks without a way to vote fail closed.
    const uint64_t all[2] = {1u, 1u}, one[2] = {1u, 0u};
    REQ_CHECK(sa::compact_slots_agreed(true, 1, nullptr) && !sa::compact_slots_agreed(false, 1, nullptr));
    REQ_CHECK(!sa::compact_slots_agreed(true, 2, nullptr) && !sa::compact_slots_agreed(false, 2, nullptr));
    REQ_CHECK(sa::compact_slots_agreed(true, 2, all) && !sa::compact_slots_agreed(true, 2, one));
    REQ_CHECK(!sa::compact_slots_agreed(false, 2, all));
    const uint64_t loan[2] = {(377ULL << 16) | 1ULL, 377ULL << 16}; // the other bits are the loan slots (DS41_TP2_WS_LOAN)
    REQ_CHECK(!sa::compact_slots_agreed(true, 2, loan));

    // The row limit accepts exactly the batches whose worst case fits the cache and, in Mode A, the staging slots.
    for (uint32_t cap : {6u, 60u, 192u, 234u, 280u, 300u, 304u, 330u, 383u, 384u}) {
        for (uint32_t stage : {8u, 16u, 24u, 64u, 80u, 96u, 112u}) {
            for (const bool mode_a : {false, true}) {
                const uint32_t limit = sa::split_decode_row_limit(cap, 64u, mode_a, stage);
                for (uint32_t m = 1u; m <= 100u; ++m) {
                    const uint32_t picks = m * ds41::tp2::kTopK;
                    const bool fits = m <= 64u && picks <= cap &&
                                      (!mode_a || std::min(picks, ds41::tp2::kNumExperts - cap) <= stage);
                    REQ_CHECK((m <= limit) == fits);
                }
                // Free slots in a layer: as many misses as there are experts outside of RAM.
                uint32_t last = 0u;
                for (uint32_t residents = 0u; residents <= ds41::tp2::kNumExperts; residents += 8u) {
                    const uint32_t rows = sa::split_decode_row_limit(cap, 64u, mode_a, stage, residents);
                    const uint32_t cold = ds41::tp2::kNumExperts - std::min(cap, residents);
                    REQ_CHECK(!mode_a || std::min(rows * ds41::tp2::kTopK, cold) <= stage);
                    REQ_CHECK(rows >= last && rows <= limit && (residents < cap || rows == limit));
                    last = rows;
                }
            }
        }
    }
}

static void test_ewma_fault_propagation_and_arbiter() {
    namespace sa = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;

    // 1. EWMA cold miss rate tracker (step-1 prior guard via observed_rate_or_neg1)
    sa::Tp2EwmaTracker ewma{};
    REQ_CHECK(!ewma.is_initialized());
    REQ_CHECK(ewma.rate() == 0.0f);
    REQ_CHECK(ewma.observed_rate_or_neg1() < 0.0f);
    ewma.update(1ULL, 10ULL, 2ULL); // 0.20 (initializes directly)
    REQ_CHECK(ewma.is_initialized());
    REQ_CHECK(std::fabs(ewma.rate() - 0.20f) < 1e-6f);
    REQ_CHECK(std::fabs(ewma.observed_rate_or_neg1() - 0.20f) < 1e-6f);
    ewma.update(2ULL, 20ULL, 2ULL); // delta 0/10 = 0.0 -> 0.8*0.20 + 0.2*0.0 = 0.16
    REQ_CHECK(std::fabs(ewma.rate() - 0.16f) < 1e-6f);
    ewma.update(3ULL, 20ULL, 2ULL); // zero lookups -> unchanged
    REQ_CHECK(std::fabs(ewma.rate() - 0.16f) < 1e-6f);
    ewma.update(4ULL, 30ULL, 7ULL); // delta 5/10 = 0.5 -> 0.8*0.16 + 0.2*0.5 = 0.228
    REQ_CHECK(std::fabs(ewma.rate() - 0.228f) < 1e-6f);
    REQ_CHECK(!ewma.missing_known); // no decode pass so far
    // Missing experts per step. One rank reads the count before the last four layers of a pass are in it, all hits: the
    // samples are the same.
    sa::Tp2EwmaTracker early{}, late{};
    const uint64_t pass[4][2] = {{440u, 6u}, {460u, 1u}, {240u, 0u}, {800u, 500u}};
    uint64_t lookups = 0u, misses = 0u, step = 0u;
    float want = 0.0f;
    for (const auto& p : pass) {
        lookups += p[0];
        misses += p[1];
        early.update(++step, lookups - 120u, misses, true);
        late.update(step, lookups, misses, true);
        const float now = p[1] > 40u ? 40.0f : static_cast<float>(p[1]);
        want = step == 1u ? now : 0.8f * want + 0.2f * now;
        REQ_CHECK(early.missing == late.missing && std::fabs(early.missing - want) < 1e-5f);
        misses += 9u; // a prompt: the rest comes in, and what it misses itself is no decode pass
        early.update(++step, lookups, misses);
        late.update(step, lookups, misses);
        REQ_CHECK(early.missing == late.missing);
        --step;
    }
    REQ_CHECK(late.named == 0.0f);
    late.reset();
    REQ_CHECK(late.missing == 0.0f && !late.missing_known && !late.is_initialized());
    // `named` goes the same way: only steps with a decode pass, the same weight.
    late.update(1ULL, 440ULL, 10ULL, true, 4ULL);
    REQ_CHECK(late.missing == 10.0f && late.named == 4.0f);
    late.update(2ULL, 880ULL, 30ULL, false, 9ULL);
    late.update(3ULL, 1320ULL, 40ULL, true, 9ULL);
    REQ_CHECK(std::fabs(late.missing - 10.0f) < 1e-5f && std::fabs(late.named - 3.2f) < 1e-5f);
    late.reset();
    late.update(1ULL, 440ULL, 80ULL, true, 4ULL); // the limit of 40 per step does not change the share: 4 of 80
    REQ_CHECK(late.missing == 40.0f && late.named == 2.0f);
    late.reset();
    REQ_CHECK(late.named == 0.0f && late.prev_named == 0ULL);

    // 2. check_tp2_faulted covers proxy, decode uring, prefill uring, pinned doorbell, AND mapped GPU fault latch
    tp2::Tp2DoorbellAbi db{};
    uint32_t gpu_fault_latch = tp2::kTp2FaultNone;
    REQ_CHECK(!sa::check_tp2_faulted(false, false, false, &db, &gpu_fault_latch));
    REQ_CHECK(sa::check_tp2_faulted(true, false, false, &db, &gpu_fault_latch));
    REQ_CHECK(sa::check_tp2_faulted(false, true, false, &db, &gpu_fault_latch));
    REQ_CHECK(sa::check_tp2_faulted(false, false, true, &db, &gpu_fault_latch));
    gpu_fault_latch = tp2::kTp2FaultTimeout;
    REQ_CHECK(sa::check_tp2_faulted(false, false, false, &db, &gpu_fault_latch));
    gpu_fault_latch = tp2::kTp2FaultNone;
    db.store_fault_release(tp2::kTp2FaultTimeout);
    REQ_CHECK(sa::check_tp2_faulted(false, false, false, &db, &gpu_fault_latch));

    // 3. NvmeArbiter decode-active write-pause gate for KV NVMe L2 co-tenancy
    tp2::NvmeArbiter arb{};
    REQ_CHECK(arb.kv_l2_writes_allowed());
    arb.enter_active_decode();
    REQ_CHECK(!arb.kv_l2_writes_allowed());
    arb.exit_active_decode();
    REQ_CHECK(arb.kv_l2_writes_allowed());
}

// With DS41_TP1_ROTATE_SLOTS=0, the memory plan and page hold at the
// read-ahead refusal threshold must match the release on both 1 and 2 Sparks.
static void test_rotation_off_read_ahead_threshold() {
    namespace sa  = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;
    constexpr uint64_t kMiB      = 1ULL << 20;
    constexpr uint64_t kPage     = 2ULL << 20; // ds41::page_kinds::kPageBytes
    constexpr uint64_t kHandle   = 64ULL << 10; // ds41::page_kinds::kHandleBytes
    constexpr uint64_t kWhole    = tp2::kNumLayers * kPage;
    constexpr uint64_t kFloor    = 3584ULL;
    constexpr uint64_t kFirstUse = uint64_t{sa::kDefaultHoldMiB} << 20;

    for (const int world : {1, 2}) {
        for (const char* env : {static_cast<const char*>(nullptr), "", "0"}) {
            REQ_CHECK(tp2::rotate_slots_from_env(world, env) == (world == 1 && (!env || !env[0]) ? 8u : 0u)); // unset: on with one node
        }
        const uint64_t slot        = tp2::compact_slot_layout(world == 1 ? 2304u : 1152u).stride_bytes;
        const uint32_t avg_cap     = world == 1 ? 110u : 250u;
        const uint64_t resident    = uint64_t{tp2::kNumLayers} * avg_cap * slot;
        const uint64_t aux_slots   = world == 1 ? 72ULL : 128ULL;
        const uint64_t aux_bytes   = aux_slots * slot + (128ULL << 20);
        const uint64_t later_bytes = world == 1 ? 654258176ULL : 227426304ULL;
        const uint64_t ahead_bytes = 16ULL * slot; // read-ahead slab + predictor extras
        const uint64_t fit_edge    = kFloor + sa::mib_up(resident + aux_bytes + kWhole + later_bytes);
        const uint64_t ahead_edge  = kFloor + sa::mib_up(resident + aux_bytes + kWhole + ahead_bytes + later_bytes);
        REQ_CHECK(ahead_edge > fit_edge + 100ULL);
        // At avail in [fit_edge, ahead_edge - 1], residents fit but read-ahead is refused.
        const uint64_t avail_tight = fit_edge;
        const uint64_t avail_loose = ahead_edge - 1ULL;
        for (const uint64_t avail : {avail_tight, avail_loose}) {
            REQ_CHECK(sa::check_tp2_mem_budget(avail, kFloor, resident, aux_bytes + kWhole, slot, avg_cap,
                                               nullptr, nullptr, 0ULL, later_bytes));
            REQ_CHECK(!sa::check_tp2_mem_budget(avail, kFloor, resident, aux_bytes + kWhole + ahead_bytes, slot, avg_cap,
                                                nullptr, nullptr, 0ULL, later_bytes));
        }
        const auto calc_hold = [&](uint64_t avail, uint64_t kv, uint64_t first_use, bool sort_slots, uint64_t kept_ahead) {
            const uint64_t wanted = kv + aux_slots * slot + kept_ahead + first_use;
            const uint64_t extra  = kWhole + (sort_slots ? (1ULL << 30) : 0ULL) + (wanted / kPage) * kHandle;
            return sa::hold_bytes_above_floor(avail, kFloor, resident + extra, 0ULL, wanted);
        };
        // Clearing ahead_bytes changes the hold in BOTH directions on 1 and 2 Sparks depending on whether the floor limits it:
        // floor-limited (default sort_slots=true on both 1 and 2 Sparks): smaller handle overhead increases held bytes;
        // wanted-limited (sort_slots=false, kv=0, 128 MiB hold): smaller wanted strictly decreases held bytes.
        const uint64_t rel_tight = calc_hold(avail_tight, 4096ULL * kMiB, kFirstUse, /*sort_slots=*/true, ahead_bytes);
        const uint64_t bug_tight = calc_hold(avail_tight, 4096ULL * kMiB, kFirstUse, /*sort_slots=*/true, 0ULL);
        REQ_CHECK(bug_tight > rel_tight);
        const uint64_t rel_loose = calc_hold(avail_loose, 0ULL, 128ULL * kMiB, /*sort_slots=*/false, ahead_bytes);
        const uint64_t bug_loose = calc_hold(avail_loose, 0ULL, 128ULL * kMiB, /*sort_slots=*/false, 0ULL);
        REQ_CHECK(rel_loose > bug_loose);
        // With rotation off, writable_slab_count(0, slot) == 0 leaves whole_pages and caps identical to release.
        REQ_CHECK(tp2::writable_slab_count(0u, slot) == 0u);
    }

    // Verify src/runtime/22_init_lifecycle.cuh preserves const ahead_bytes across read-ahead refusal.
    std::ifstream ifs("src/runtime/22_init_lifecycle.cuh");
    REQ_CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();
    const size_t decl = src.find("const uint64_t ahead_bytes = ahead_slab_bytes + tp2_router_pred_.extra_bytes();");
    REQ_CHECK(decl != std::string::npos);
    const size_t refuse = src.find("next-layer read-ahead off: no room for its", decl);
    REQ_CHECK(refuse != std::string::npos);
    const size_t hold = src.find("vmm_hold_pages(", refuse);
    REQ_CHECK(hold != std::string::npos && src.substr(refuse, hold - refuse).find("ahead_bytes = 0") == std::string::npos);
    std::printf("  rotation-off read-ahead threshold: 1 and 2 Sparks match release hold calculation\n");
}

// Failed slab cleanup must quarantine without discarding handles, stop startup naming DS41_TP1_ROTATE_SLOTS,
// and clean fallback must refresh MemAvailable before retrying.
static void test_writable_slab_fallback_and_cleanup() {
    namespace sa  = ds41::runtime::tp2_stage_a;
    namespace tp2 = ds41::tp2;
    // 1. Tp2HostNumaSlab clean vs quarantined free() semantics.
    {
        void* leaked_raw = nullptr;
        {
            tp2::Tp2HostNumaSlab slab;
            REQ_CHECK(slab.alloc(tp2::kPageBytes, true, true));
            REQ_CHECK(static_cast<bool>(slab));
            REQ_CHECK(slab.free() && !static_cast<bool>(slab) && !slab.is_quarantined());
            REQ_CHECK(slab.free()); // empty slab is cleanly freed
            REQ_CHECK(slab.alloc(tp2::kPageBytes, true, true));
            leaked_raw = slab.data();
            slab.quarantine();
            REQ_CHECK(!static_cast<bool>(slab) && slab.is_quarantined());
            REQ_CHECK(!slab.free());
            REQ_CHECK(slab.is_quarantined());
            REQ_CHECK(!slab.alloc(tp2::kPageBytes, true, true)); // refuses to overwrite quarantined slab
        }
        // ~Tp2HostNumaSlab() must not free a quarantined pointer; touch and release it here for LSan/ASan cleanliness.
        REQ_CHECK(leaked_raw != nullptr);
        static_cast<uint8_t*>(leaked_raw)[0] = 0x5Au;
        std::free(leaked_raw);
    }
    // 2. Checked VMM slab alloc/free state machine across every failure mode.
    struct MockVmm {
        bool ready_ok = true, addr_res_ok = true, create_ok = true, map_ok = true, set_acc_ok = true;
        bool unmap_ok = true, release_ok = true, addr_free_ok = true;
        uint64_t next_dptr = 0x100000ULL, next_handle = 100ULL;
        int unmaps = 0, releases = 0, addr_frees = 0;
        bool ready() const noexcept { return ready_ok; }
        bool addr_res(uint64_t* out, size_t, size_t) noexcept {
            if (!addr_res_ok) return false;
            *out = next_dptr;
            next_dptr += 0x100000ULL;
            return true;
        }
        bool create(uint64_t* out, size_t) noexcept {
            if (!create_ok) return false;
            *out = next_handle++;
            return true;
        }
        bool map(uint64_t, size_t, uint64_t) noexcept { return map_ok; }
        bool set_acc(uint64_t, size_t) noexcept { return set_acc_ok; }
        bool unmap(uint64_t, size_t) noexcept { ++unmaps; return unmap_ok; }
        bool release(uint64_t) noexcept { ++releases; return release_ok; }
        bool addr_free(uint64_t, size_t) noexcept { ++addr_frees; return addr_free_ok; }
    };
    {
        // Clean alloc + clean free
        MockVmm m;
        tp2::VmmSlabState st{};
        REQ_CHECK(tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        REQ_CHECK(st.dptr != 0ULL && st.handle != 0ULL && st.mapped && !st.quarantined);
        REQ_CHECK(tp2::vmm_slab_free(st, m));
        REQ_CHECK(st.dptr == 0ULL && st.handle == 0ULL && !st.mapped && !st.quarantined);
        REQ_CHECK(m.unmaps == 1 && m.releases == 1 && m.addr_frees == 1);
    }
    {
        // unmap failure preserves dptr, handle, mapped, marks quarantined, and skips release/addr_free
        MockVmm m;
        tp2::VmmSlabState st{};
        REQ_CHECK(tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        const uint64_t dptr = st.dptr, handle = st.handle;
        m.unmap_ok = false;
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
        REQ_CHECK(st.quarantined && st.dptr == dptr && st.handle == handle && st.mapped);
        REQ_CHECK(m.unmaps == 1 && m.releases == 0 && m.addr_frees == 0);
        REQ_CHECK(!tp2::vmm_slab_free(st, m) && m.unmaps == 1); // idempotent once quarantined
    }
    {
        // release failure preserves handle & dptr, marks quarantined, skips addr_free
        MockVmm m;
        tp2::VmmSlabState st{};
        REQ_CHECK(tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        const uint64_t dptr = st.dptr, handle = st.handle;
        m.release_ok = false;
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
        REQ_CHECK(st.quarantined && st.dptr == dptr && st.handle == handle && !st.mapped);
        REQ_CHECK(m.unmaps == 1 && m.releases == 1 && m.addr_frees == 0);
    }
    {
        // addr_free failure preserves dptr, marks quarantined
        MockVmm m;
        tp2::VmmSlabState st{};
        REQ_CHECK(tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        const uint64_t dptr = st.dptr;
        m.addr_free_ok = false;
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
        REQ_CHECK(st.quarantined && st.dptr == dptr && st.handle == 0ULL && !st.mapped);
    }
    {
        // !ready() preserves handles and marks quarantined
        MockVmm m;
        tp2::VmmSlabState st{};
        REQ_CHECK(tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        m.ready_ok = false;
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
        REQ_CHECK(st.quarantined && st.dptr != 0ULL && st.handle != 0ULL && st.mapped);
    }
    {
        // set_acc failure + unmap failure during alloc leaves slab quarantined so free() returns false
        MockVmm m;
        m.set_acc_ok = false;
        m.unmap_ok   = false;
        tp2::VmmSlabState st{};
        REQ_CHECK(!tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        REQ_CHECK(st.quarantined && st.dptr != 0ULL && st.handle != 0ULL && st.mapped);
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
    }
    {
        // map failure + release failure during alloc leaves handle preserved and quarantined
        MockVmm m;
        m.map_ok     = false;
        m.release_ok = false;
        tp2::VmmSlabState st{};
        REQ_CHECK(!tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        REQ_CHECK(st.quarantined && st.handle != 0ULL && !st.mapped);
        REQ_CHECK(!tp2::vmm_slab_free(st, m));
    }
    {
        // create failure + clean addr_free leaves slab clean
        MockVmm m;
        m.create_ok = false;
        tp2::VmmSlabState st{};
        REQ_CHECK(!tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, m));
        REQ_CHECK(!st.quarantined && st.dptr == 0ULL && st.handle == 0ULL);
        REQ_CHECK(tp2::vmm_slab_free(st, m));
    }
    // 3. Fallback orchestration: refresh MemAvailable on clean drop; stop + quarantine on cleanup or refresh failure.
    struct MockSlab {
        MockVmm*          vmm = nullptr;
        tp2::VmmSlabState st{};
        bool alloc() noexcept { return tp2::vmm_slab_alloc(st, 2u << 20, 2u << 20, *vmm); }
        bool free() noexcept { return tp2::vmm_slab_free(st, *vmm); }
        void quarantine() noexcept { st.quarantined = true; }
    };
    {
        // Clean cleanup refreshes MemAvailable so retry sees the reduced free memory.
        MockVmm m;
        std::vector<MockSlab> slabs(4);
        for (auto& s : slabs) s.vmm = &m;
        REQ_CHECK(slabs[0].alloc() && slabs[1].alloc() && slabs[2].alloc());
        m.create_ok = false;
        REQ_CHECK(!slabs[3].alloc()); // 4th slab fails cleanly
        uint64_t avail_mib = 90000ULL;
        const auto fb = tp2::drop_writable_slabs_and_refresh_mem(slabs, avail_mib, [] { return 72000ULL; });
        REQ_CHECK(fb == tp2::WritableFallbackStatus::Ok && slabs.empty() && avail_mib == 72000ULL);
        const uint64_t slot = tp2::compact_slot_layout(2304u).stride_bytes;
        const uint64_t res  = 40ULL * 110ULL * slot; // ~76 GiB: fits 90000 MiB, exceeds refreshed 72000 MiB
        REQ_CHECK(sa::check_tp2_mem_budget(90000ULL, 3584ULL, res, 1024ULL << 20, slot, 110u));
        REQ_CHECK(!sa::check_tp2_mem_budget(avail_mib, 3584ULL, res, 1024ULL << 20, slot, 110u));
    }
    {
        // Failed unmap during cleanup -> CleanupFailed, slabs retained and quarantined, avail_mib untouched.
        MockVmm m;
        std::vector<MockSlab> slabs(3);
        for (auto& s : slabs) s.vmm = &m;
        REQ_CHECK(slabs[0].alloc() && slabs[1].alloc() && slabs[2].alloc());
        m.unmap_ok = false;
        uint64_t avail_mib = 90000ULL;
        int mem_reads = 0;
        const auto fb = tp2::drop_writable_slabs_and_refresh_mem(slabs, avail_mib, [&] { ++mem_reads; return 70000ULL; });
        REQ_CHECK(fb == tp2::WritableFallbackStatus::CleanupFailed && !slabs.empty() && mem_reads == 0 && avail_mib == 90000ULL);
        for (const auto& s : slabs) REQ_CHECK(s.st.quarantined && s.st.handle != 0ULL);
    }
    {
        // Dirty alloc failure on 4th slab -> CleanupFailed.
        MockVmm m;
        std::vector<MockSlab> slabs(4);
        for (auto& s : slabs) s.vmm = &m;
        REQ_CHECK(slabs[0].alloc() && slabs[1].alloc() && slabs[2].alloc());
        m.set_acc_ok = false;
        m.unmap_ok   = false;
        REQ_CHECK(!slabs[3].alloc());
        m.unmap_ok = true; // earlier slabs free cleanly, but 4th slab is already dirty/quarantined
        uint64_t avail_mib = 90000ULL;
        const auto fb = tp2::drop_writable_slabs_and_refresh_mem(slabs, avail_mib, [] { return 72000ULL; });
        REQ_CHECK(fb == tp2::WritableFallbackStatus::CleanupFailed && slabs[3].st.quarantined && slabs[3].st.handle != 0ULL);
    }
    {
        // Clean drop but MemAvailable refresh returns 0 -> MemRefreshFailed.
        MockVmm m;
        std::vector<MockSlab> slabs(2);
        for (auto& s : slabs) s.vmm = &m;
        REQ_CHECK(slabs[0].alloc() && slabs[1].alloc());
        uint64_t avail_mib = 90000ULL;
        const auto fb = tp2::drop_writable_slabs_and_refresh_mem(slabs, avail_mib, [] { return 0ULL; });
        REQ_CHECK(fb == tp2::WritableFallbackStatus::MemRefreshFailed && slabs.empty() && avail_mib == 90000ULL);
    }
    // 4. Verify src/tp2_expert_offload.cpp checks VMM cleanup and 22_init_lifecycle.cuh wires checked fallback + refresh.
    auto read_all = [](const char* path) {
        std::ifstream f(path);
        REQ_CHECK(f.is_open());
        std::ostringstream s;
        s << f.rdbuf();
        return s.str();
    };
    const std::string offload_src = read_all("src/tp2_expert_offload.cpp");
    REQ_CHECK(offload_src.find("(void)api.unmap") == std::string::npos);
    REQ_CHECK(offload_src.find("(void)api.release") == std::string::npos);
    REQ_CHECK(offload_src.find("(void)api.addr_free") == std::string::npos);
    REQ_CHECK(offload_src.find("vmm_slab_alloc(") != std::string::npos);
    REQ_CHECK(offload_src.find("vmm_slab_free(") != std::string::npos);
    const std::string init_src = read_all("src/runtime/22_init_lifecycle.cuh");
    const size_t alloc_call = init_src.find("alloc_writable_slabs(writable, slot_bytes)");
    REQ_CHECK(alloc_call != std::string::npos);
    const std::string after_alloc = init_src.substr(alloc_call, 1200u);
    REQ_CHECK(after_alloc.find("drop_writable_slabs_and_refresh_mem") != std::string::npos);
    REQ_CHECK(after_alloc.find("mark_teardown_quarantined()") != std::string::npos);
    REQ_CHECK(after_alloc.find("DS41_TP1_ROTATE_SLOTS") != std::string::npos);
    std::printf("  writable slab fallback: checked VMM cleanup, quarantine on error, fresh MemAvailable on retry\n");
}

} // namespace

int main() {
    test_startup_agreement_w2_and_w3_w4_bit_identity();
    test_stage_a_gates_and_env_resolution();
    test_cap_profile();
    test_mixed_cache_settings_are_refused();
    test_exact_total_slot_residency();
    test_budget_counts_engram_buffers();
    test_rotation_off_read_ahead_threshold();
    test_writable_slab_fallback_and_cleanup();
    test_expb_validation_and_mode_b_residency_bootstrap();
    test_mode_a_cuda_malloc_residency_bootstrap();
    test_ewma_fault_propagation_and_arbiter();
    test_compact_votes_and_split_row_limit();
    std::printf("[ALL PASS] test_tp2_stage_a_runtime_host (%d checks)\n", g_checks);
    return 0;
}
