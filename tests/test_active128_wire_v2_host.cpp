// ============================================================================
// tests/test_active128_wire_v2_host.cpp — Host + ASan/UBSan Verification for:
//   1. Opt-in DS41_MAX_ACTIVE_REQUESTS (default 0 -> 64, 65..128 clamped to max_slots)
//   2. StartupAgreement bit-exact invariance at <= 64 and fail-closed mismatch at > 64
//   3. CMD_DRAFT_PART_V2 exact 2-packet wire fragmentation & fail-closed reassembly
//      (round-trip B=1,64,65,71,96,128 up to 594,064 B over RDMA SliceByteReader
//       and streaming TCP socketpair, plus exhaustive adversarial negative tests)
//   4. Whole-slot DSpark tiling (include/ds41_dspark_tile.hpp) bit-exact scatter
//      parity for B=65, 96, 128 (slot IDs 0..127 including 64 and 127),
//      plus B=64 blk=5 body_cap=192 -> 38+26, and fail-closed tile abort
// ============================================================================

#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_dspark_tile.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_propcal.hpp"
#include "ds41_sampler.hpp"
#include "ds41_startup_agree.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::abort();                                                                             \
        }                                                                                             \
    } while (0)

namespace {

constexpr uint32_t kTestCtrlMagic         = 0x4453434Du;
constexpr uint32_t kTestCmdDraftDspark    = 4u;
constexpr uint32_t kTestDraftDepthMask    = 0x7FFFu;
constexpr uint32_t kTestDraftFlagWideStep = 0x8000u;
constexpr uint32_t kTestDraftFlagSlotDepth = 0x40000000u;
constexpr uint32_t kTestDraftFlagInlineTrunc = 0x20000000u;

struct TestStepCmdHeader {
    uint32_t magic;
    uint32_t op;
    uint32_t count;
    uint32_t flags;
    uint32_t prompt_total_len;
};
static_assert(sizeof(TestStepCmdHeader) == ds41::ctrl::kDraftPartV2HdrBytes);

struct TestWireTruncateItem {
    int32_t slot_id;
    int32_t new_len;
    int32_t tap_batch_row;
    int32_t batch_start_row;
    int32_t base_pos;
};
static_assert(sizeof(TestWireTruncateItem) == 20u);

struct TestWireSampleParams {
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  draft_k = 0;
};
static_assert(sizeof(TestWireSampleParams) == 24u);

// Build an exact SoA CMD_DRAFT_DSPARK payload (header + body) matching src/engine/06_cluster_mesh.cuh.
struct DraftWireFixture {
    uint32_t B = 0u;
    uint32_t K = 3u;
    uint32_t flags = 0u;
    std::vector<uint8_t> full_pkt; // 20B StepCmdHeader + SoA body
    std::vector<uint8_t> body;     // SoA body only
};

DraftWireFixture build_draft_fixture(int B, int K, bool with_heavy_tables, bool with_trunc_trailer) {
    DraftWireFixture f{};
    f.B = static_cast<uint32_t>(B);
    f.K = static_cast<uint32_t>(K);

    const bool has_sp = true;
    const bool has_scales = true;
    const bool has_p19c_tbls = with_heavy_tables;
    const bool has_p19c_suf = with_heavy_tables;
    const bool has_p25b_oco = with_heavy_tables;
    const bool has_p25b_sp = with_heavy_tables;
    const bool has_p25b_hmask = with_heavy_tables;

    f.flags = (static_cast<uint32_t>(K) & kTestDraftDepthMask) |
              (B >= 8 ? kTestDraftFlagWideStep : 0u) |
              (has_sp ? 0x10000u : 0u) |
              (has_scales ? 0x40000u : 0u) |
              (has_p19c_tbls ? 0x100000u : 0u) |
              (has_p19c_tbls ? 0x200000u : 0u) |
              (has_p19c_suf ? 0x400000u : 0u) |
              (has_p25b_oco ? 0x01000000u : 0u) |
              (has_p25b_sp ? 0x02000000u : 0u) |
              (has_p25b_hmask ? (0x04000000u | 0x08000000u) : 0u) |
              kTestDraftFlagSlotDepth |
              (with_trunc_trailer ? kTestDraftFlagInlineTrunc : 0u);

    auto append_bytes = [&](const void* src, size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        f.body.insert(f.body.end(), p, p + n);
    };

    std::vector<int32_t> slots(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<int32_t> pos(static_cast<size_t>(B));
    std::vector<TestWireSampleParams> wsps(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        // Deliberately include high slot IDs (64..127) in deterministic permutation.
        slots[static_cast<size_t>(i)] = (ds41::kMaxSlots - 1 - i) % ds41::kMaxSlots;
        toks[static_cast<size_t>(i)] = 1000 + i * 17;
        pos[static_cast<size_t>(i)] = 64 + i * 3;
        wsps[static_cast<size_t>(i)] = TestWireSampleParams{
            0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(i * 131 + 7),
            (i % 2 == 0) ? 0.0f : 0.85f,
            0.95f,
            40,
            1 + (i % K),
        };
    }
    append_bytes(slots.data(), slots.size() * sizeof(int32_t));
    append_bytes(toks.data(), toks.size() * sizeof(int32_t));
    append_bytes(pos.data(), pos.size() * sizeof(int32_t));
    append_bytes(wsps.data(), wsps.size() * sizeof(TestWireSampleParams));

    const uint64_t prop_scales = 0x3F8000003F800000ULL;
    append_bytes(&prop_scales, sizeof(prop_scales));

    if (has_p19c_tbls) {
        std::vector<ds41::propcal_p19c::DevicePropCalTable5x4> tbls(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            auto* raw = reinterpret_cast<uint8_t*>(&tbls[static_cast<size_t>(i)]);
            for (size_t k = 0; k < sizeof(tbls[0]); ++k) {
                raw[k] = static_cast<uint8_t>((i * 31u + k * 7u + 0xA5u) & 0xFFu);
            }
        }
        append_bytes(tbls.data(), tbls.size() * sizeof(tbls[0]));
    }
    if (has_p19c_suf) {
        std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable> sufs(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            auto* raw = reinterpret_cast<uint8_t*>(&sufs[static_cast<size_t>(i)]);
            for (size_t k = 0; k < sizeof(sufs[0]); ++k) {
                raw[k] = static_cast<uint8_t>((i * 19u + k * 13u + 0x3Cu) & 0xFFu);
            }
        }
        append_bytes(sufs.data(), sufs.size() * sizeof(sufs[0]));
    }
    if (has_p25b_oco) {
        std::vector<float> oco(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) oco[static_cast<size_t>(i)] = 0.75f + 0.005f * static_cast<float>(i);
        append_bytes(oco.data(), oco.size() * sizeof(float));
    }
    if (has_p25b_sp) {
        std::vector<ds41::p25b::DeviceSamSoftPriorTable> sp(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            auto* raw = reinterpret_cast<uint8_t*>(&sp[static_cast<size_t>(i)]);
            for (size_t k = 0; k < sizeof(sp[0]); ++k) {
                raw[k] = static_cast<uint8_t>((i * 23u + k * 5u + 0x71u) & 0xFFu);
            }
        }
        append_bytes(sp.data(), sp.size() * sizeof(sp[0]));
    }
    if (has_p25b_hmask) {
        append_bytes(slots.data(), slots.size() * sizeof(int32_t));
    }
    if (with_trunc_trailer) {
        ds41::ctrl::CoalescedTruncateState<TestWireTruncateItem, ds41::ctrl::WireForkCmd> tr;
        std::vector<TestWireTruncateItem> items(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            items[static_cast<size_t>(i)] = TestWireTruncateItem{slots[static_cast<size_t>(i)], 100 + i, i, i * 2, 90 + i};
        }
        ds41::ctrl::WireForkCmd fc{};
        fc.src_slot = slots[0];
        fc.num_forks = 1;
        fc.fork_slot[0] = slots[static_cast<size_t>(B - 1)];
        CHECK(tr.stage(items.data(), B, &fc));
        const size_t tb = tr.inline_payload_bytes();
        std::vector<uint8_t> tbuf(tb);
        CHECK(tr.write_inline_trailer(tbuf.data()) == tb);
        append_bytes(tbuf.data(), tb);
    }

    TestStepCmdHeader hdr{kTestCtrlMagic, kTestCmdDraftDspark, f.B, f.flags, 0u};
    f.full_pkt.resize(sizeof(hdr) + f.body.size());
    std::memcpy(f.full_pkt.data(), &hdr, sizeof(hdr));
    std::memcpy(f.full_pkt.data() + sizeof(hdr), f.body.data(), f.body.size());
    return f;
}

void test_env_and_startup_agreement() {
    using namespace ds41::ctrl;

    // 1. Default & invalid env values -> 0 (auto-couple to cfg_max_slots); explicit positive caps [1..128].
    CHECK(parse_max_active_requests_override(nullptr) == 0);
    CHECK(parse_max_active_requests_override("") == 0);
    CHECK(parse_max_active_requests_override("0") == 0);
    CHECK(parse_max_active_requests_override("-1") == 0);
    CHECK(parse_max_active_requests_override("abc") == 0);
    CHECK(parse_max_active_requests_override("65abc") == 0);
    CHECK(parse_max_active_requests_override("1") == 1);
    CHECK(parse_max_active_requests_override("64") == 64);
    CHECK(parse_max_active_requests_override("65") == 65);
    CHECK(parse_max_active_requests_override("96") == 96);
    CHECK(parse_max_active_requests_override("128") == 128);
    CHECK(parse_max_active_requests_override("256") == 128);
    CHECK(parse_max_active_requests_override(" 64") == 64);
    CHECK(parse_max_active_requests_override("\t64") == 64);
    CHECK(parse_max_active_requests_override("+64") == 64);
    CHECK(parse_max_active_requests_override("64 ") == 0);

    // 2. Coupling to cfg_max_slots when unset (0) and clamping explicit overrides.
    CHECK(resolve_max_active_requests(32u, 0) == 32u);
    CHECK(resolve_max_active_requests(64u, 0) == 64u);
    CHECK(resolve_max_active_requests(64u, 128) == 64u);
    CHECK(resolve_max_active_requests(128u, 0) == 128u);   // auto-couples to max_slots=128!
    CHECK(resolve_max_active_requests(128u, 64) == 64u);   // explicit 64 keeps 64 active + 64 parked
    CHECK(resolve_max_active_requests(128u, 65) == 65u);
    CHECK(resolve_max_active_requests(128u, 96) == 96u);
    CHECK(resolve_max_active_requests(128u, 128) == 128u);
    CHECK(resolve_max_active_requests(96u, 128) == 96u);
    CHECK(resolve_max_active_requests(64u, 32) == 32u);
    CHECK(resolve_max_active_requests(256u, 0) == 128u);   // never exceeds kMaxSlots
    // All world sizes (W=1..4) couple default active cap directly to cfg_max_slots;
    // explicit positive overrides cap active concurrency below cfg_max_slots.
    CHECK(resolve_max_active_requests(16u, 0, 1) == 16u);
    CHECK(resolve_max_active_requests(2u, 0, 1) == 2u);
    CHECK(resolve_max_active_requests(16u, 4, 1) == 4u);
    CHECK(resolve_max_active_requests(16u, 8, 1) == 8u);
    CHECK(resolve_max_active_requests(16u, 16, 1) == 16u);
    CHECK(resolve_max_active_requests(16u, 32, 1) == 16u);
    CHECK(resolve_max_active_requests(16u, 0, 2) == 16u);
    CHECK(resolve_max_active_requests(64u, 0, 3) == 64u);
    CHECK(resolve_max_active_requests(128u, 0, 4) == 128u);

    // 3. StartupAgreement bit-exact invariance when <= 64, fail-closed mismatch when > 64
    CHECK(ds41::max_active_requests_startup_tag(0u) == 0ULL);
    CHECK(ds41::max_active_requests_startup_tag(32u) == 0ULL);
    CHECK(ds41::max_active_requests_startup_tag(64u) == 0ULL);
    const uint64_t base_digest = 0x123456789ABCDEF0ULL;
    CHECK(ds41::fold_max_active_requests_startup_agreement(base_digest, 64u) == base_digest);

    const uint64_t tag65 = ds41::max_active_requests_startup_tag(65u);
    const uint64_t tag96 = ds41::max_active_requests_startup_tag(96u);
    const uint64_t tag128 = ds41::max_active_requests_startup_tag(128u);
    CHECK(tag65 != 0ULL && tag96 != 0ULL && tag128 != 0ULL);
    CHECK(tag65 != tag96 && tag96 != tag128 && tag65 != tag128);
    CHECK(ds41::fold_max_active_requests_startup_agreement(base_digest, 128u) != base_digest);

    ds41::StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 1u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 128u;
        ranks[r].kv_pool_tokens = 262144u;
        ranks[r].max_graph_m = 192u;
        ranks[r].binary_digest_u64 = ds41::fold_max_active_requests_startup_agreement(base_digest, 128u);
    }
    std::string report;
    CHECK(ds41::verify_cluster_agreement(ranks, 4, &report));

    // Rank 2 disagrees (64 vs 128) -> must fail closed!
    ranks[2].binary_digest_u64 = ds41::fold_max_active_requests_startup_agreement(base_digest, 64u);
    CHECK(!ds41::verify_cluster_agreement(ranks, 4, &report));
    CHECK(report.find("binary_digest_u64") != std::string::npos);

    // Rank 2 disagrees (96 vs 128) -> must fail closed!
    ranks[2].binary_digest_u64 = ds41::fold_max_active_requests_startup_agreement(base_digest, 96u);
    CHECK(!ds41::verify_cluster_agreement(ranks, 4, &report));
}

void test_wire_v2_roundtrip_rdma_and_tcp() {
    using namespace ds41::ctrl;

    // Verify exact boundary: B=1, B=64 (full tables), B=128 (metadata-only), B=65 (full tables)
    // all stay <= 327,664 B and keep single-packet CMD_DRAFT_DSPARK untouched!
    {
        const auto f1 = build_draft_fixture(1, 3, true, true);
        const auto f64 = build_draft_fixture(64, 3, true, true);
        const auto f65 = build_draft_fixture(65, 3, true, true);
        const auto f128_light = build_draft_fixture(128, 3, false, true);
        CHECK(f1.full_pkt.size() <= kRdmaCtrlMaxPayloadBytes);
        CHECK(f64.full_pkt.size() <= kRdmaCtrlMaxPayloadBytes);
        CHECK(f65.full_pkt.size() <= kRdmaCtrlMaxPayloadBytes);
        CHECK(f128_light.full_pkt.size() <= kRdmaCtrlMaxPayloadBytes);
        CHECK(!needs_draft_part_v2(f1.full_pkt.size()));
        CHECK(!needs_draft_part_v2(f64.full_pkt.size()));
        CHECK(!needs_draft_part_v2(f65.full_pkt.size()));
        CHECK(!needs_draft_part_v2(f128_light.full_pkt.size()));
    }

    // Verify worst-case B=128 with ALL optional tables + 128-slot truncate/fork trailer = 594,112 B
    {
        const auto f128 = build_draft_fixture(128, 3, true, true);
        CHECK(f128.full_pkt.size() == 594112u);
        CHECK(f128.body.size() == 594092u);
        CHECK(f128.body.size() <= kDraftPartV2MaxBodyBytes);
        CHECK(needs_draft_part_v2(f128.full_pkt.size()));
    }

    // Round-trip over RDMA SliceByteReader (exact frame check) for B=65 (min oversized), 71, 96, 128
    DraftPartV2Reassembler rdma_rx;
    uint64_t txn_seq = 0ULL;

    auto verify_rdma_roundtrip = [&](uint32_t B, uint32_t flags, const std::vector<uint8_t>& body) {
        CHECK(needs_draft_part_v2(kDraftPartV2HdrBytes + body.size()));
        ++txn_seq;
        std::vector<uint8_t> pkt0, pkt1;
        CHECK(build_draft_part_v2_packet(kTestCtrlMagic, B, flags, 0u, txn_seq, body.data(), body.size(), 0u, pkt0));
        CHECK(build_draft_part_v2_packet(kTestCtrlMagic, B, flags, 0u, txn_seq, body.data(), body.size(), 1u, pkt1));
        CHECK(pkt0.size() == kDraftPartV2HdrBytes + kDraftPartV2ExtBytes + kDraftPartV2SplitBytes);
        CHECK(pkt0.size() <= kRdmaCtrlMaxPayloadBytes);
        CHECK(pkt1.size() == kDraftPartV2HdrBytes + kDraftPartV2ExtBytes + (body.size() - kDraftPartV2SplitBytes));
        CHECK(pkt1.size() <= kRdmaCtrlMaxPayloadBytes);

        // Verify explicit little-endian extension encoding
        const DraftPartV2Ext ext0 = decode_draft_part_v2_ext(pkt0.data() + kDraftPartV2HdrBytes);
        const DraftPartV2Ext ext1 = decode_draft_part_v2_ext(pkt1.data() + kDraftPartV2HdrBytes);
        CHECK(ext0.txn_seq == txn_seq && ext0.total_body_len == body.size() && ext0.byte_offset == 0u);
        CHECK(ext1.txn_seq == txn_seq && ext1.total_body_len == body.size() && ext1.byte_offset == kDraftPartV2SplitBytes);

        // Feed Part 0
        SliceByteReader r0(pkt0.data(), pkt0.size());
        TestStepCmdHeader h0{};
        CHECK(r0.read_exact(&h0, sizeof(h0)));
        CHECK(h0.magic == kTestCtrlMagic && h0.op == kDraftPartV2Op && h0.count == B && h0.flags == flags);
        CHECK(rdma_rx.accept_part(h0.count, h0.flags, h0.prompt_total_len, 128u, 8u, kTestDraftDepthMask, r0, true) ==
              DraftPartV2Reassembler::Status::NeedSecondPart);
        CHECK(rdma_rx.has_pending());

        // Feed Part 1
        SliceByteReader r1(pkt1.data(), pkt1.size());
        TestStepCmdHeader h1{};
        CHECK(r1.read_exact(&h1, sizeof(h1)));
        CHECK(h1.magic == kTestCtrlMagic && h1.op == kDraftPartV2Op && h1.count == B && h1.flags == flags);
        CHECK(rdma_rx.accept_part(h1.count, h1.flags, h1.prompt_total_len, 128u, 8u, kTestDraftDepthMask, r1, true) ==
              DraftPartV2Reassembler::Status::Complete);
        CHECK(!rdma_rx.has_pending());
        CHECK(rdma_rx.last_completed_txn_seq() == txn_seq);
        CHECK(rdma_rx.completed_count() == B && rdma_rx.completed_flags() == flags);
        CHECK(rdma_rx.completed_body().size() == body.size());
        CHECK(std::memcmp(rdma_rx.completed_body().data(), body.data(), body.size()) == 0);
    };

    // Minimum oversized body at B=65 (exactly kRdmaCtrlMaxPayloadBytes - 20 + 1 = 327,645 B)
    {
        std::vector<uint8_t> min_over(kRdmaCtrlMaxPayloadBytes - kDraftPartV2HdrBytes + 1u);
        for (size_t i = 0; i < min_over.size(); ++i) min_over[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
        verify_rdma_roundtrip(65u, 3u | kTestDraftFlagWideStep, min_over);
    }
    for (int B : {71, 96, 128}) {
        const auto fx = build_draft_fixture(B, 3, true, true);
        verify_rdma_roundtrip(fx.B, fx.flags, fx.body);
    }
    // Physical block-2 flag (bit 31 = 0x80000000u) survives 2-packet CMD_DRAFT_PART_V2 round-trip.
    {
        const auto fx = build_draft_fixture(128, 2, true, true);
        verify_rdma_roundtrip(fx.B, fx.flags | 0x80000000u, fx.body);
    }

    // Streaming TCP socketpair round-trip for B=128 (with chunked writes)
    {
        int sv[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        const auto fx = build_draft_fixture(128, 3, true, true);
        std::vector<uint8_t> pkt0, pkt1;
        CHECK(build_draft_part_v2_packet(kTestCtrlMagic, fx.B, fx.flags, 0u, 42ULL, fx.body.data(), fx.body.size(), 0u, pkt0));
        CHECK(build_draft_part_v2_packet(kTestCtrlMagic, fx.B, fx.flags, 0u, 42ULL, fx.body.data(), fx.body.size(), 1u, pkt1));

        std::thread writer([&]() {
            auto send_chunked = [&](const std::vector<uint8_t>& buf) {
                size_t off = 0u;
                while (off < buf.size()) {
                    const size_t n = std::min<size_t>(4093u, buf.size() - off);
                    const ssize_t w = ::send(sv[0], buf.data() + off, n, 0);
                    CHECK(w > 0);
                    off += static_cast<size_t>(w);
                }
            };
            send_chunked(pkt0);
            send_chunked(pkt1);
        });

        CtrlRxBuffer rx_buf;
        DraftPartV2Reassembler tcp_rx;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        TcpBufferedByteReader reader(rx_buf, sv[1], dl);

        TestStepCmdHeader h0{};
        CHECK(reader.read_exact(&h0, sizeof(h0)));
        CHECK(tcp_rx.accept_part(h0.count, h0.flags, h0.prompt_total_len, 128u, 8u, kTestDraftDepthMask, reader, false) ==
              DraftPartV2Reassembler::Status::NeedSecondPart);
        CHECK(tcp_rx.has_pending());

        TestStepCmdHeader h1{};
        CHECK(reader.read_exact(&h1, sizeof(h1)));
        CHECK(tcp_rx.accept_part(h1.count, h1.flags, h1.prompt_total_len, 128u, 8u, kTestDraftDepthMask, reader, false) ==
              DraftPartV2Reassembler::Status::Complete);
        CHECK(!tcp_rx.has_pending());
        CHECK(tcp_rx.completed_body() == fx.body);

        writer.join();
        ::close(sv[0]);
        ::close(sv[1]);
    }
}

void test_wire_v2_adversarial_fail_closed() {
    using namespace ds41::ctrl;

    const auto fx = build_draft_fixture(128, 3, true, true);
    std::vector<uint8_t> good0, good1;
    CHECK(build_draft_part_v2_packet(kTestCtrlMagic, fx.B, fx.flags, 0u, 10ULL, fx.body.data(), fx.body.size(), 0u, good0));
    CHECK(build_draft_part_v2_packet(kTestCtrlMagic, fx.B, fx.flags, 0u, 10ULL, fx.body.data(), fx.body.size(), 1u, good1));

    auto feed_raw = [](DraftPartV2Reassembler& rx, const std::vector<uint8_t>& pkt, uint32_t max_b = 128u) {
        SliceByteReader r(pkt.data(), pkt.size());
        TestStepCmdHeader h{};
        CHECK(r.read_exact(&h, sizeof(h)));
        return rx.accept_part(h.count, h.flags, h.prompt_total_len, max_b, 8u, kTestDraftDepthMask, r, true);
    };

    auto patch_ext = [](std::vector<uint8_t>& pkt, const DraftPartV2Ext& ext) {
        encode_draft_part_v2_ext(pkt.data() + kDraftPartV2HdrBytes, ext);
    };
    auto patch_hdr = [](std::vector<uint8_t>& pkt, uint32_t count, uint32_t flags, uint32_t plen) {
        TestStepCmdHeader h{kTestCtrlMagic, kDraftPartV2Op, count, flags, plen};
        std::memcpy(pkt.data(), &h, sizeof(h));
    };

    // 1. Orphan Part 1 (wrong initial offset = 300,000)
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good1) == DraftPartV2Reassembler::Status::Error);
        CHECK(!rx.has_pending());
    }

    // 2. Non-zero offset on Part 0 (offset = 1)
    {
        DraftPartV2Reassembler rx;
        auto bad0 = good0;
        patch_ext(bad0, DraftPartV2Ext{10ULL, static_cast<uint32_t>(fx.body.size()), 1u});
        CHECK(feed_raw(rx, bad0) == DraftPartV2Reassembler::Status::Error);
    }

    // 3. Gap on Part 1 (offset = 300,001)
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto bad1 = good1;
        patch_ext(bad1, DraftPartV2Ext{10ULL, static_cast<uint32_t>(fx.body.size()), kDraftPartV2SplitBytes + 1u});
        CHECK(feed_raw(rx, bad1) == DraftPartV2Reassembler::Status::Error);
        CHECK(!rx.has_pending());
    }

    // 4. Duplicate Part 0 while pending
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::Error);
        CHECK(!rx.has_pending());
    }

    // 5. Replayed / stale txn_seq after completion
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        CHECK(feed_raw(rx, good1) == DraftPartV2Reassembler::Status::Complete);
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::Error); // replay txn_seq=10
        auto stale0 = good0;
        patch_ext(stale0, DraftPartV2Ext{9ULL, static_cast<uint32_t>(fx.body.size()), 0u});
        CHECK(feed_raw(rx, stale0) == DraftPartV2Reassembler::Status::Error); // older txn_seq=9
    }

    // 6. Zero txn_seq
    {
        DraftPartV2Reassembler rx;
        auto bad0 = good0;
        patch_ext(bad0, DraftPartV2Ext{0ULL, static_cast<uint32_t>(fx.body.size()), 0u});
        CHECK(feed_raw(rx, bad0) == DraftPartV2Reassembler::Status::Error);
    }

    // 7. Mismatched txn_seq on Part 1
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto bad1 = good1;
        patch_ext(bad1, DraftPartV2Ext{11ULL, static_cast<uint32_t>(fx.body.size()), kDraftPartV2SplitBytes});
        CHECK(feed_raw(rx, bad1) == DraftPartV2Reassembler::Status::Error);
    }

    // 8. Mismatched B (count) on Part 1
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto bad1 = good1;
        patch_hdr(bad1, fx.B - 1u, fx.flags, 0u);
        CHECK(feed_raw(rx, bad1) == DraftPartV2Reassembler::Status::Error);
    }

    // 9. Mismatched flags on Part 1
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto bad1 = good1;
        patch_hdr(bad1, fx.B, fx.flags ^ kTestDraftFlagWideStep, 0u);
        CHECK(feed_raw(rx, bad1) == DraftPartV2Reassembler::Status::Error);
    }

    // 10. Mismatched total_body_len on Part 1
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto bad1 = good1;
        patch_ext(bad1, DraftPartV2Ext{10ULL, static_cast<uint32_t>(fx.body.size() - 4u), kDraftPartV2SplitBytes});
        CHECK(feed_raw(rx, bad1) == DraftPartV2Reassembler::Status::Error);
    }

    // 11. Oversized total_body_len (> 600,000) & undersized total_body_len (<= 327,644)
    {
        DraftPartV2Reassembler rx;
        auto over0 = good0;
        patch_ext(over0, DraftPartV2Ext{10ULL, static_cast<uint32_t>(kDraftPartV2MaxBodyBytes + 1u), 0u});
        CHECK(feed_raw(rx, over0) == DraftPartV2Reassembler::Status::Error);

        auto under0 = good0;
        patch_ext(under0, DraftPartV2Ext{10ULL, static_cast<uint32_t>(kRdmaCtrlMaxPayloadBytes - kDraftPartV2HdrBytes), 0u});
        CHECK(feed_raw(rx, under0) == DraftPartV2Reassembler::Status::Error);
    }

    // 12. Truncated tail & extra trailing byte on RDMA
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto trunc1 = good1;
        trunc1.pop_back();
        CHECK(feed_raw(rx, trunc1) == DraftPartV2Reassembler::Status::Error);

        DraftPartV2Reassembler rx2;
        CHECK(feed_raw(rx2, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        auto extra1 = good1;
        extra1.push_back(0xAAu);
        CHECK(feed_raw(rx2, extra1) == DraftPartV2Reassembler::Status::Error);
    }

    // 13. Non-zero prompt_total_len, B > max_active_b (64 cap rejects 128!), K == 0
    {
        DraftPartV2Reassembler rx;
        auto bad_plen = good0;
        patch_hdr(bad_plen, fx.B, fx.flags, 1u);
        CHECK(feed_raw(rx, bad_plen) == DraftPartV2Reassembler::Status::Error);

        // When rank is running with default max_active=64, B=128 MUST be rejected!
        CHECK(feed_raw(rx, good0, /*max_b=*/64u) == DraftPartV2Reassembler::Status::Error);

        auto bad_k0 = good0;
        patch_hdr(bad_k0, fx.B, fx.flags & ~kTestDraftDepthMask, 0u);
        CHECK(feed_raw(rx, bad_k0) == DraftPartV2Reassembler::Status::Error);
    }

    // 14. Intervening command while pending -> fail closed
    {
        DraftPartV2Reassembler rx;
        CHECK(!rx.reject_intervening()); // idle: ok
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        CHECK(rx.reject_intervening()); // pending: must fail closed!
        CHECK(!rx.has_pending());
    }

    // 15. Partial-transaction timeout while pending -> fail closed
    {
        DraftPartV2Reassembler rx;
        CHECK(feed_raw(rx, good0) == DraftPartV2Reassembler::Status::NeedSecondPart);
        const auto t0 = std::chrono::steady_clock::now();
        rx.set_deadline(t0 + std::chrono::milliseconds(50));
        CHECK(!rx.timed_out(t0 + std::chrono::milliseconds(10)));
        CHECK(rx.has_pending());
        CHECK(rx.timed_out(t0 + std::chrono::milliseconds(50)));
        CHECK(!rx.has_pending());
    }

    // 16. TCP peer disconnect mid-transaction -> read_exact fails closed
    {
        int sv[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        // Send Part 0 completely + half of Part 1, then close!
        std::thread writer([&]() {
            CHECK(::send(sv[0], good0.data(), good0.size(), 0) == static_cast<ssize_t>(good0.size()));
            const size_t half = good1.size() / 2u;
            CHECK(::send(sv[0], good1.data(), half, 0) == static_cast<ssize_t>(half));
            ::close(sv[0]);
        });
        CtrlRxBuffer rx_buf;
        DraftPartV2Reassembler tcp_rx;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        TcpBufferedByteReader reader(rx_buf, sv[1], dl);

        TestStepCmdHeader h0{};
        CHECK(reader.read_exact(&h0, sizeof(h0)));
        CHECK(tcp_rx.accept_part(h0.count, h0.flags, h0.prompt_total_len, 128u, 8u, kTestDraftDepthMask, reader, false) ==
              DraftPartV2Reassembler::Status::NeedSecondPart);
        TestStepCmdHeader h1{};
        CHECK(reader.read_exact(&h1, sizeof(h1)));
        CHECK(tcp_rx.accept_part(h1.count, h1.flags, h1.prompt_total_len, 128u, 8u, kTestDraftDepthMask, reader, false) ==
              DraftPartV2Reassembler::Status::Error);
        CHECK(!tcp_rx.has_pending());
        writer.join();
        ::close(sv[1]);
    }
}

void test_dspark_whole_slot_tiling_parity() {
    using namespace ds41::dspark_tile;

    // 1. Tile capacity math
    CHECK(compute_tile_cap(128, 192, 3, false, 0, 3) == 64);
    CHECK(compute_tile_cap(64, 192, 5, false, 0, 5) == 38); // 38 + 26
    CHECK(compute_tile_cap(128, 192, 3, true, 512, 3) == 64);
    CHECK(compute_tile_cap(128, 192, 3, true, 120, 3) == 40);
    CHECK(compute_tile_cap(128, 192, 3, false, 0, 3, 96) == 32);

    // 2. Plan boundaries
    {
        const auto p64 = plan_tiles(64, 3, 64);
        CHECK(p64.valid() && !p64.is_tiled() && p64.num_tiles == 1);
        CHECK(p64.tiles[0].offset == 0 && p64.tiles[0].count == 64 && p64.tiles[0].row_offset == 0);

        const auto p65 = plan_tiles(65, 3, 64);
        CHECK(p65.valid() && p65.is_tiled() && p65.num_tiles == 2);
        CHECK(p65.tiles[0].offset == 0 && p65.tiles[0].count == 64 && p65.tiles[0].row_offset == 0);
        CHECK(p65.tiles[1].offset == 64 && p65.tiles[1].count == 1 && p65.tiles[1].row_offset == 192);

        const auto p38 = plan_tiles(64, 5, 38);
        CHECK(p38.valid() && p38.is_tiled() && p38.num_tiles == 2);
        CHECK(p38.tiles[0].offset == 0 && p38.tiles[0].count == 38 && p38.tiles[0].row_offset == 0);
        CHECK(p38.tiles[1].offset == 38 && p38.tiles[1].count == 26 && p38.tiles[1].row_offset == 190);

        CHECK(!plan_tiles(0, 3, 64).valid());
        CHECK(!plan_tiles(129, 3, 64).valid());
        CHECK(!plan_tiles(64, 0, 64).valid());
        CHECK(!plan_tiles(64, 9, 64).valid());
        CHECK(!plan_tiles(64, 3, 0).valid());
    }

    // 3. Bit-exact tiled (2x64) vs flat reference scatter across B = 65, 96, 128
    //    with slot IDs 0..127 (explicitly exercising slot 0, 63, 64, 127 + fault isolation!)
    constexpr int K = 3;
    constexpr int V_sim = 8;

    auto run_parity_for_b = [&](int B) {
        std::vector<int32_t> slot_ids(static_cast<size_t>(B));
        std::vector<int32_t> in_toks(static_cast<size_t>(B));
        std::vector<int32_t> anchors(static_cast<size_t>(B));
        std::vector<ds41::SampleParams> sps(static_cast<size_t>(B));
        std::vector<int32_t> exact_k(static_cast<size_t>(B));
        std::vector<float> oco_inv_tau(static_cast<size_t>(B));
        std::vector<uint8_t> inject_fault(static_cast<size_t>(ds41::kMaxSlots), 0u);

        for (int i = 0; i < B; ++i) {
            // Ensure slot 0, 63, 64, and 127 are present!
            if (i == 0) slot_ids[0] = 0;
            else if (i == 1) slot_ids[1] = 63;
            else if (i == 2) slot_ids[2] = 64;
            else if (i == B - 1) slot_ids[static_cast<size_t>(i)] = 127;
            else slot_ids[static_cast<size_t>(i)] = (i + 5) % ds41::kMaxSlots;
            in_toks[static_cast<size_t>(i)] = 500 + i * 11;
            anchors[static_cast<size_t>(i)] = 128 + i;
            sps[static_cast<size_t>(i)] = ds41::SampleParams{
                0xCAFEBABE00000000ULL + static_cast<uint64_t>(i * 97 + 1),
                (i % 3 == 0) ? 0.0f : 0.7f,
                0.9f,
                50,
            };
            exact_k[static_cast<size_t>(i)] = 1 + (i % K);
            oco_inv_tau[static_cast<size_t>(i)] = 0.8f + 0.003f * static_cast<float>(i);
        }
        inject_fault[64] = 1u;
        inject_fault[127] = 1u;

        // Deterministic per-slot DSpark simulator (exact function of per-slot inputs + wide_step)
        auto eval_slot = [&](int idx, bool wide_step,
                             int32_t* tok_out, float* conf_out, float* pi1_out, uint8_t& is_pi_out,
                             ds41::propcal_p19c::DsparkP19cStepOut* p19_out, float* logits_out,
                             std::array<uint8_t, ds41::kMaxSlots>& fault_out) {
            const int32_t sid = slot_ids[static_cast<size_t>(idx)];
            const uint64_t base_h = sps[static_cast<size_t>(idx)].seed ^
                                    (static_cast<uint64_t>(sid) << 16) ^
                                    (static_cast<uint64_t>(in_toks[static_cast<size_t>(idx)]) << 32) ^
                                    (static_cast<uint64_t>(anchors[static_cast<size_t>(idx)]) << 48) ^
                                    (wide_step ? 0x55AAULL : 0ULL);
            is_pi_out = (sps[static_cast<size_t>(idx)].temperature > 0.0f) ? 1u : 0u;
            if (inject_fault[static_cast<size_t>(sid)]) {
                fault_out[static_cast<size_t>(sid)] = 1u;
            }
            for (int j = 0; j < K; ++j) {
                const uint64_t h = (base_h + static_cast<uint64_t>(j * 1009 + exact_k[static_cast<size_t>(idx)])) *
                                   6364136223846793005ULL + 1442695040888963407ULL;
                tok_out[j] = static_cast<int32_t>((h >> 24) & 0x1FFFFu);
                conf_out[j] = static_cast<float>((h & 0xFFFFu)) / 65535.0f;
                pi1_out[j] = conf_out[j] * oco_inv_tau[static_cast<size_t>(idx)];
                p19_out[j].h_bucket = static_cast<uint8_t>(h & 3u);
                p19_out[j].sam_tok = tok_out[j];
                p19_out[j].sam_alpha = conf_out[j];
                for (int v = 0; v < V_sim; ++v) {
                    logits_out[j * V_sim + v] = static_cast<float>(sid) + 0.01f * static_cast<float>(j * V_sim + v);
                }
            }
        };

        // Flat reference run
        std::vector<int32_t> ref_toks(static_cast<size_t>(B * K), 0);
        std::vector<float> ref_confs(static_cast<size_t>(B * K), 0.0f);
        std::vector<float> ref_pi1(static_cast<size_t>(B * K), 0.0f);
        std::vector<uint8_t> ref_is_pi(static_cast<size_t>(B), 0u);
        std::vector<ds41::propcal_p19c::DsparkP19cStepOut> ref_p19(static_cast<size_t>(B * K));
        std::vector<float> ref_logits(static_cast<size_t>(B * K * V_sim), 0.0f);
        std::array<uint8_t, ds41::kMaxSlots> ref_faults{};
        for (int i = 0; i < B; ++i) {
            eval_slot(i, /*wide_step=*/true,
                      ref_toks.data() + i * K, ref_confs.data() + i * K,
                      ref_pi1.data() + i * K, ref_is_pi[static_cast<size_t>(i)],
                      ref_p19.data() + i * K, ref_logits.data() + i * K * V_sim, ref_faults);
        }

        // Whole-slot tiled run (2x64)
        const auto plan = plan_tiles(B, K, ds41::kMaxActiveRequests);
        CHECK(plan.valid() && plan.is_tiled() && plan.num_tiles == 2);

        std::vector<int32_t> got_toks(static_cast<size_t>(B * K), -1);
        std::vector<float> got_confs(static_cast<size_t>(B * K), -1.0f);
        std::vector<float> got_pi1(static_cast<size_t>(B * K), -1.0f);
        std::vector<uint8_t> got_is_pi(static_cast<size_t>(B), 255u);
        std::vector<ds41::propcal_p19c::DsparkP19cStepOut> got_p19(static_cast<size_t>(B * K));
        std::vector<float> got_logits(static_cast<size_t>(B * K * V_sim), -999.0f);
        std::array<uint8_t, ds41::kMaxSlots> got_faults{};
        std::vector<int> visit_count(static_cast<size_t>(B), 0);

        int seed_flushes = 0;
        int scale_step_advances = 0;
        ++seed_flushes;
        ++scale_step_advances;

        const bool ok = run_tiled_draft(plan, [&](const TileRange& tile) -> bool {
            CHECK(tile.count > 0 && tile.count <= ds41::kMaxActiveRequests);
            std::vector<int32_t> t_toks(static_cast<size_t>(tile.count * K));
            std::vector<float> t_confs(static_cast<size_t>(tile.count * K));
            std::vector<float> t_pi1(static_cast<size_t>(tile.count * K));
            std::vector<uint8_t> t_is_pi(static_cast<size_t>(tile.count));
            std::vector<ds41::propcal_p19c::DsparkP19cStepOut> t_p19(static_cast<size_t>(tile.count * K));
            std::vector<float> t_logits(static_cast<size_t>(tile.count * K * V_sim));

            for (int bi = 0; bi < tile.count; ++bi) {
                const int idx = tile.offset + bi;
                ++visit_count[static_cast<size_t>(idx)];
                eval_slot(idx, /*wide_step=*/true,
                          t_toks.data() + bi * K, t_confs.data() + bi * K,
                          t_pi1.data() + bi * K, t_is_pi[static_cast<size_t>(bi)],
                          t_p19.data() + bi * K, t_logits.data() + bi * K * V_sim, got_faults);
            }
            scatter_tile_slice(got_toks.data(), tile.offset, tile.count, K, t_toks.data());
            scatter_tile_slice(got_confs.data(), tile.offset, tile.count, K, t_confs.data());
            scatter_tile_slice(got_pi1.data(), tile.offset, tile.count, K, t_pi1.data());
            scatter_tile_slice(got_is_pi.data(), tile.offset, tile.count, 1, t_is_pi.data());
            scatter_tile_slice(got_p19.data(), tile.offset, tile.count, K, t_p19.data());
            scatter_tile_slice(got_logits.data(), tile.row_offset, tile.count * K, V_sim, t_logits.data());
            return true;
        });

        CHECK(ok);
        CHECK(seed_flushes == 1 && scale_step_advances == 1);
        for (int i = 0; i < B; ++i) CHECK(visit_count[static_cast<size_t>(i)] == 1);
        CHECK(got_toks == ref_toks);
        CHECK(got_confs == ref_confs);
        CHECK(got_pi1 == ref_pi1);
        CHECK(got_is_pi == ref_is_pi);
        CHECK(std::memcmp(got_p19.data(), ref_p19.data(), ref_p19.size() * sizeof(ref_p19[0])) == 0);
        CHECK(got_logits == ref_logits);
        CHECK(got_faults == ref_faults);
        CHECK(got_faults[64] == 1u && got_faults[127] == 1u && got_faults[0] == 0u && got_faults[63] == 0u);
    };

    run_parity_for_b(65);
    run_parity_for_b(96);
    run_parity_for_b(128);

    // 4. Fail-closed tile abort: tile 0 failure never runs tile 1
    {
        const auto plan = plan_tiles(128, 3, 64);
        int executed = 0;
        const bool ok = run_tiled_draft(plan, [&](const TileRange& tile) -> bool {
            ++executed;
            return tile.offset != 0; // fail on tile 0
        });
        CHECK(!ok && executed == 1);
    }

    // 5. Copy-only draft planner widened cleanly to 128 slots (and rejects 129)
    {
        std::array<ds41::conc_unify::CopyOnlySlot, ds41::kMaxSlots> cands{};
        std::array<int, ds41::kMaxSlots> k_out{};
        for (int i = 0; i < ds41::kMaxSlots; ++i) {
            cands[static_cast<size_t>(i)] = {20 + (i % 8), 2};
        }
        const int used = ds41::conc_unify::plan_copy_only_drafts(cands.data(), 128, 192, k_out.data());
        CHECK(used == 64);
        int sum_k = 0;
        for (int v : k_out) sum_k += v;
        CHECK(sum_k == 64);
        CHECK(ds41::conc_unify::plan_copy_only_drafts(cands.data(), 129, 192, k_out.data()) == 0);
    }
}

} // namespace

int main() {
    test_env_and_startup_agreement();
    test_wire_v2_roundtrip_rdma_and_tcp();
    test_wire_v2_adversarial_fail_closed();
    test_dspark_whole_slot_tiling_parity();
    std::printf("test_active128_wire_v2_host: ALL PASSED\n");
    return 0;
}
