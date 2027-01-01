// tests/test_rdma_ro_host.cpp — Host + ASan/UBSan tests for:
//   1. Opt-in `DS41_RDMA_RELAXED_ORDERING` MR policy, flag builder, strict
//      in-band-flag slab exclusion (`slab_mr`), and EINVAL/EOPNOTSUPP fallback.
//   2. Opt-in `DS41_RING_1CTA_MAX_BYTES` 1-CTA vs multi-CTA ring crossover
//      policy and exact shipped-default invariance (32 KiB byte AG, 40 KiB
//      FP32 AR & BF16 AG; 64 KiB stays multi-CTA by default).

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_rdma_relaxed_ordering.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fails;                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
        }                                                                                 \
    } while (0)

void test_rdma_ro_parser() {
    using namespace ds41::comm;
    bool valid = false;

    CHECK(parse_rdma_relaxed_ordering_str(nullptr, &valid) == 0u && valid, "nullptr -> 0");
    CHECK(parse_rdma_relaxed_ordering_str("", &valid) == 0u && valid, "empty -> 0");
    CHECK(parse_rdma_relaxed_ordering_str("  ", &valid) == 0u && valid, "spaces -> 0");
    CHECK(parse_rdma_relaxed_ordering_str("0", &valid) == 0u && valid, "0 -> 0");
    CHECK(parse_rdma_relaxed_ordering_str("off", &valid) == 0u && valid, "off -> 0");
    CHECK(parse_rdma_relaxed_ordering_str("FALSE", &valid) == 0u && valid, "FALSE -> 0");

    CHECK(parse_rdma_relaxed_ordering_str("1", &valid) == kRdmaRoTxOnly && valid, "1 -> tx");
    CHECK(parse_rdma_relaxed_ordering_str(" tx ", &valid) == kRdmaRoTxOnly && valid, "tx -> tx");
    CHECK(parse_rdma_relaxed_ordering_str("2", &valid) == kRdmaRoCqeOrderedRx && valid, "2 -> rx");
    CHECK(parse_rdma_relaxed_ordering_str("RX", &valid) == kRdmaRoCqeOrderedRx && valid, "RX -> rx");
    CHECK(parse_rdma_relaxed_ordering_str("3", &valid) == kRdmaRoSafeAll && valid, "3 -> all");
    CHECK(parse_rdma_relaxed_ordering_str("all", &valid) == kRdmaRoSafeAll && valid, "all -> all");
    CHECK(parse_rdma_relaxed_ordering_str("both", &valid) == kRdmaRoSafeAll && valid, "both -> all");

    // Invalid values must return safe default 0 and flag valid=false
    CHECK(parse_rdma_relaxed_ordering_str("4", &valid) == 0u && !valid, "4 -> invalid 0");
    CHECK(parse_rdma_relaxed_ordering_str("-1", &valid) == 0u && !valid, "-1 -> invalid 0");
    CHECK(parse_rdma_relaxed_ordering_str("slab", &valid) == 0u && !valid, "slab -> invalid 0");
    CHECK(parse_rdma_relaxed_ordering_str("1x", &valid) == 0u && !valid, "1x -> invalid 0");

    ::unsetenv("DS41_RDMA_RELAXED_ORDERING");
    CHECK(rdma_relaxed_ordering_mask_from_env(4) == kRdmaRoSafeAll, "default W=4 env is 3");
    CHECK(rdma_relaxed_ordering_mask_from_env(3) == kRdmaRoSafeAll, "default W=3 env is 3");
    CHECK(rdma_relaxed_ordering_mask_from_env(2) == kRdmaRoSafeAll, "default W=2 env is 3");
    CHECK(rdma_relaxed_ordering_mask_from_env(1) == 0u, "default W=1 env is 0");
    ::setenv("DS41_RDMA_RELAXED_ORDERING", "0", 1);
    CHECK(rdma_relaxed_ordering_mask_from_env(4) == 0u, "explicit 0 disables on W=4");
    CHECK(rdma_relaxed_ordering_mask_from_env(3) == 0u, "explicit 0 disables on W=3");
    CHECK(rdma_relaxed_ordering_mask_from_env(2) == 0u, "explicit 0 disables on W=2");
    ::unsetenv("DS41_RDMA_RELAXED_ORDERING");
}

void test_rdma_ro_flag_builder_and_slab_exclusion() {
    using namespace ds41::comm;
    constexpr int kLocal  = 0x01;
    constexpr int kRemote = 0x02;
    constexpr int kRoBit  = 0x100;

    // Mask 0: every MR keeps exact base flags
    for (auto kind : {RdmaMrKind::kTxPayload, RdmaMrKind::kCtrlTx,
                      RdmaMrKind::kCqeRxPayload, RdmaMrKind::kCtrlCqeRx,
                      RdmaMrKind::kInBandFlagSlab}) {
        CHECK(build_rdma_mr_access_flags(kLocal | kRemote, kind, kRdmaRoOff, kRoBit) == (kLocal | kRemote),
              "mask=0 leaves base flags unchanged");
    }

    // Mask 1 (TX only): TX MRs get RO, RX MRs and slab do NOT
    CHECK(build_rdma_mr_access_flags(kLocal, RdmaMrKind::kTxPayload, kRdmaRoTxOnly, kRoBit) == (kLocal | kRoBit),
          "mask=1 enables RO on tx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal, RdmaMrKind::kCtrlTx, kRdmaRoTxOnly, kRoBit) == (kLocal | kRoBit),
          "mask=1 enables RO on ctrl_tx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kCqeRxPayload, kRdmaRoTxOnly, kRoBit) == (kLocal | kRemote),
          "mask=1 leaves rx_mr without RO");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kCtrlCqeRx, kRdmaRoTxOnly, kRoBit) == (kLocal | kRemote),
          "mask=1 leaves ctrl_rx_mr without RO");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kInBandFlagSlab, kRdmaRoTxOnly, kRoBit) == (kLocal | kRemote),
          "mask=1 never sets RO on slab_mr");

    // Mask 2 (CQE-ordered RX only): RX MRs get RO, TX MRs and slab do NOT
    CHECK(build_rdma_mr_access_flags(kLocal, RdmaMrKind::kTxPayload, kRdmaRoCqeOrderedRx, kRoBit) == kLocal,
          "mask=2 leaves tx_mr without RO");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kCqeRxPayload, kRdmaRoCqeOrderedRx, kRoBit) == (kLocal | kRemote | kRoBit),
          "mask=2 enables RO on rx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kCtrlCqeRx, kRdmaRoCqeOrderedRx, kRoBit) == (kLocal | kRemote | kRoBit),
          "mask=2 enables RO on ctrl_rx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kInBandFlagSlab, kRdmaRoCqeOrderedRx, kRoBit) == (kLocal | kRemote),
          "mask=2 never sets RO on slab_mr");

    // Mask 3 (all safe): TX + CQE-ordered RX get RO, slab_mr STILL strictly excluded!
    CHECK(build_rdma_mr_access_flags(kLocal, RdmaMrKind::kTxPayload, kRdmaRoSafeAll, kRoBit) == (kLocal | kRoBit),
          "mask=3 enables RO on tx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kCqeRxPayload, kRdmaRoSafeAll, kRoBit) == (kLocal | kRemote | kRoBit),
          "mask=3 enables RO on rx_mr");
    CHECK(build_rdma_mr_access_flags(kLocal | kRemote, RdmaMrKind::kInBandFlagSlab, 0xFFFFFFFFu, kRoBit) == (kLocal | kRemote),
          "slab_mr NEVER receives RO regardless of mask bits");

    // Compile-time absent RO bit (ro_flag_bit == 0): exact base flags
    CHECK(build_rdma_mr_access_flags(kLocal, RdmaMrKind::kTxPayload, kRdmaRoSafeAll, 0) == kLocal,
          "ro_flag_bit=0 preserves base flags");
}

void test_rdma_ro_fallback_simulation() {
    using namespace ds41::comm;
    constexpr int kLocal = 0x01;
    constexpr int kRoBit = 0x100;
    int fake_mr = 42;

    // 1. RO supported on first try
    {
        std::vector<int> seen_flags;
        bool granted = false;
        int fb_err = -1;
        void* mr = register_mr_with_ro_fallback(
            [&](int fl) -> void* {
                seen_flags.push_back(fl);
                return &fake_mr;
            },
            kLocal, RdmaMrKind::kTxPayload, kRdmaRoTxOnly, kRoBit, &granted, &fb_err);
        CHECK(mr == &fake_mr && granted && fb_err == 0 && seen_flags.size() == 1u && seen_flags[0] == (kLocal | kRoBit),
              "RO granted on first attempt");
    }

    // 2. HCA returns EINVAL / EOPNOTSUPP -> graceful fallback to plain base_flags
    for (int sim_err : {EINVAL, EOPNOTSUPP}) {
        std::vector<int> seen_flags;
        bool granted = true;
        int fb_err = 0;
        void* mr = register_mr_with_ro_fallback(
            [&](int fl) -> void* {
                seen_flags.push_back(fl);
                if ((fl & kRoBit) != 0) {
                    errno = sim_err;
                    return nullptr;
                }
                return &fake_mr;
            },
            kLocal, RdmaMrKind::kCqeRxPayload, kRdmaRoSafeAll, kRoBit, &granted, &fb_err);
        CHECK(mr == &fake_mr && !granted && fb_err == sim_err &&
                  seen_flags.size() == 2u && seen_flags[0] == (kLocal | kRoBit) && seen_flags[1] == kLocal,
              "EINVAL/EOPNOTSUPP falls back cleanly to plain MR flags");
    }

    // 3. Fatal ENOMEM must NOT silently retry
    {
        std::vector<int> seen_flags;
        bool granted = true;
        int fb_err = -1;
        void* mr = register_mr_with_ro_fallback(
            [&](int fl) -> void* {
                seen_flags.push_back(fl);
                errno = ENOMEM;
                return nullptr;
            },
            kLocal, RdmaMrKind::kTxPayload, kRdmaRoTxOnly, kRoBit, &granted, &fb_err);
        CHECK(mr == nullptr && !granted && fb_err == 0 && seen_flags.size() == 1u,
              "ENOMEM propagates without masking");
    }

    // 4. Mask 0 invokes reg_fn exactly once with base_flags
    {
        std::vector<int> seen_flags;
        bool granted = true;
        int fb_err = -1;
        void* mr = register_mr_with_ro_fallback(
            [&](int fl) -> void* {
                seen_flags.push_back(fl);
                return &fake_mr;
            },
            kLocal, RdmaMrKind::kTxPayload, kRdmaRoOff, kRoBit, &granted, &fb_err);
        CHECK(mr == &fake_mr && !granted && fb_err == 0 && seen_flags.size() == 1u && seen_flags[0] == kLocal,
              "mask=0 calls reg_fn once with base_flags");
    }
}

void test_ring_1cta_crossover_policy() {
    using namespace ds41::comm;
    bool valid = false;

    // 1. Default policy preserves exact shipped per-op caps:
    //    - byte AG: <= 32 KiB (32,768 B)
    //    - FP32 AR: <= 10,240 floats (40 KiB, M <= 2 @ H=5120)
    //    - BF16 AG: <= 20,480 BF16 (40 KiB/rank)
    //    - 64 KiB is multi-CTA across ALL ops!
    ::unsetenv("DS41_RING_1CTA_MAX_BYTES");
    const Ring1CtaPolicy def_pol = ring_1cta_policy_from_env();
    CHECK(!def_pol.override_active && def_pol.max_bytes == 0u, "default 1-CTA policy has override_active=false");

    CHECK(!ring_use_1cta_bytes_fastpath(0u, def_pol), "byte AG 0 B -> false");
    CHECK(ring_use_1cta_bytes_fastpath(256u, def_pol), "byte AG 256 B -> 1-CTA");
    CHECK(ring_use_1cta_bytes_fastpath(6144u, def_pol), "byte AG 6 KiB (BV) -> 1-CTA");
    CHECK(ring_use_1cta_bytes_fastpath(24576u, def_pol), "byte AG 24 KiB (Indexer) -> 1-CTA");
    CHECK(ring_use_1cta_bytes_fastpath(32768u, def_pol), "byte AG 32 KiB -> 1-CTA");
    CHECK(!ring_use_1cta_bytes_fastpath(32769u, def_pol), "byte AG 32 KiB+1 -> multi-CTA");
    CHECK(!ring_use_1cta_bytes_fastpath(65536u, def_pol), "byte AG 64 KiB -> multi-CTA");

    CHECK(!ring_use_1cta_f32_reduce(0u, def_pol), "FP32 AR 0 elems -> false");
    CHECK(ring_use_1cta_f32_reduce(5120u, def_pol), "FP32 AR M=1 (20 KiB) -> 1-CTA");
    CHECK(ring_use_1cta_f32_reduce(10240u, def_pol), "FP32 AR M=2 (40 KiB) -> 1-CTA");
    CHECK(!ring_use_1cta_f32_reduce(10241u, def_pol), "FP32 AR >40 KiB -> multi-CTA");
    CHECK(!ring_use_1cta_f32_reduce(15360u, def_pol), "FP32 AR M=3 (60 KiB) -> multi-CTA");
    CHECK(!ring_use_1cta_f32_reduce(16384u, def_pol), "FP32 AR 64 KiB -> multi-CTA");

    CHECK(!ring_use_1cta_bf16_ag(0u, def_pol), "BF16 AG 0 elems -> false");
    CHECK(ring_use_1cta_bf16_ag(20480u, def_pol), "BF16 AG 40 KiB -> 1-CTA");
    CHECK(!ring_use_1cta_bf16_ag(20481u, def_pol), "BF16 AG >40 KiB -> multi-CTA");
    CHECK(!ring_use_1cta_bf16_ag(32768u, def_pol), "BF16 AG 64 KiB -> multi-CTA");

    // 2. Parser edge cases: "0", "off", "16384", "65536", invalid values
    const auto p0 = parse_ring_1cta_max_bytes_str("0", &valid);
    CHECK(valid && !p0.override_active, "0 keeps shipped defaults");

    const auto poff = parse_ring_1cta_max_bytes_str("off", &valid);
    CHECK(valid && poff.override_active && poff.max_bytes == 0u, "off disables 1-CTA everywhere");
    CHECK(!ring_use_1cta_bytes_fastpath(64u, poff), "off -> byte AG multi-CTA");
    CHECK(!ring_use_1cta_f32_reduce(5120u, poff), "off -> FP32 AR multi-CTA");
    CHECK(!ring_use_1cta_bf16_ag(1024u, poff), "off -> BF16 AG multi-CTA");

    const auto p16k = parse_ring_1cta_max_bytes_str("16384", &valid);
    CHECK(valid && p16k.override_active && p16k.max_bytes == 16384u, "16384 -> 16 KiB cap");
    CHECK(ring_use_1cta_bytes_fastpath(16384u, p16k) && !ring_use_1cta_bytes_fastpath(16385u, p16k),
          "16 KiB byte AG boundary");
    CHECK(ring_use_1cta_f32_reduce(4096u, p16k) && !ring_use_1cta_f32_reduce(5120u, p16k),
          "16 KiB FP32 AR boundary (M=1 20 KiB becomes multi-CTA)");
    CHECK(ring_use_1cta_bf16_ag(8192u, p16k) && !ring_use_1cta_bf16_ag(8193u, p16k),
          "16 KiB BF16 AG boundary");

    const auto p64k = parse_ring_1cta_max_bytes_str(" 65536 ", &valid);
    CHECK(valid && p64k.override_active && p64k.max_bytes == 65536u, "65536 -> 64 KiB cap");
    CHECK(ring_use_1cta_bytes_fastpath(65536u, p64k) && !ring_use_1cta_bytes_fastpath(65537u, p64k),
          "64 KiB override boundary");
    CHECK(ring_use_1cta_f32_reduce(16384u, p64k) && !ring_use_1cta_f32_reduce(16385u, p64k),
          "64 KiB FP32 AR override boundary");

    // Invalid inputs -> valid=false, shipped default preserved
    CHECK(!parse_ring_1cta_max_bytes_str("65537", &valid).override_active && !valid, ">65536 rejected");
    CHECK(!parse_ring_1cta_max_bytes_str("-1", &valid).override_active && !valid, "negative rejected");
    CHECK(!parse_ring_1cta_max_bytes_str("abc", &valid).override_active && !valid, "non-numeric rejected");
    CHECK(!parse_ring_1cta_max_bytes_str("16384k", &valid).override_active && !valid, "suffix rejected");

    // Thread counts for 1-CTA byte fast-path
    CHECK(ring_1cta_bytes_threads(512u) == 32u, "<=512 B uses 32 threads");
    CHECK(ring_1cta_bytes_threads(4096u) == 256u, "<=4 KiB uses 256 threads");
    CHECK(ring_1cta_bytes_threads(32768u) == 512u, ">4 KiB uses 512 threads");
}

} // namespace

int main() {
    test_rdma_ro_parser();
    test_rdma_ro_flag_builder_and_slab_exclusion();
    test_rdma_ro_fallback_simulation();
    test_ring_1cta_crossover_policy();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: test_rdma_ro_host (%d failures / %d checks)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: test_rdma_ro_host (%d checks)\n", g_checks);
    return 0;
}
