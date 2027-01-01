// ============================================================================
// tests/test_cold_ctrl_pp_host.cpp — Host + ASan/UBSan Verification for:
//   1. Compact contiguous CMD_FORWARD wire format (include/ds41_prefill_ctrl.hpp):
//      - Exact reconstruction of slot_ids, positions, sample_params, token_ids,
//        and trailers across M in {1, 2, 128, 2048, 8192, 16384}
//      - RDMA ring slot fit (<= 327,664 B) at M = 16,384 (65,588 B vs 589,844 B)
//      - Fail-closed rejection on overflow pos0 + M, invalid slot >= kMaxSlots,
//        bad M, and truncated wire buffers
//   2. Ping-Pong `/proc/meminfo` + cross-rank gather short-circuit invariance
//      (include/ds41_prefill_pingpong.hpp):
//      - Exhaustive Cartesian proof that `needs_cluster_mem_probe` /
//        `select_pingpong_mode_lazy_probe` produces the exact same mode & split
//        as eager probing while executing 0 probes whenever M < min_m,
//        vis_chunk_active, GLP-blocked, non-SP, or DS41_PREFILL_PINGPONG=0
//      - Exact `can_select_hybrid_16k` proof for Paired-32K pre-probe gating
// ============================================================================

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::abort();                                                                             \
        }                                                                                             \
    } while (0)

namespace {

struct TestWireSampleParams {
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  draft_k = 0;
};
static_assert(sizeof(TestWireSampleParams) == 24u);

constexpr size_t kStepCmdHdrBytes = 20u;

void test_compact_forward_roundtrip_and_rdma_fit() {
    namespace pc = ds41::prefill_ctrl;

    // 1. M = 1 uses non-compact path (rows_uniform returns false); M >= 2 uses compact path.
    {
        const int32_t s[1] = {0};
        const int32_t p[1] = {0};
        const ds41::SampleParams sp[1] = {{42ULL, 0.0f, 1.0f, 0}};
        CHECK(!pc::rows_uniform<TestWireSampleParams>(s, p, sp, 1));
    }

    // 2. Round-trip reconstruction across M in {2, 128, 2048, 8192, 16384} with slots in 0..127
    //    and a 16-byte sentinel trailer preserved verbatim after compact rows.
    const int test_ms[] = {2, 128, 2048, 8192, 16384};
    const int32_t test_slots[] = {0, 63, 64, 127, 127};
    const int32_t test_pos0[] = {0, 128, 4096, 16384, 65536};
    const uint8_t trailer_magic[16] = {
        0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44,
        0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC,
    };

    for (size_t idx = 0u; idx < sizeof(test_ms) / sizeof(test_ms[0]); ++idx) {
        const int M = test_ms[idx];
        const int32_t sid = test_slots[idx];
        const int32_t pos0 = test_pos0[idx];
        const ds41::SampleParams sp0{0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(M), 0.75f, 0.95f, 50};

        std::vector<int32_t> slots(static_cast<size_t>(M), sid);
        std::vector<int32_t> positions(static_cast<size_t>(M));
        std::vector<int32_t> tokens(static_cast<size_t>(M));
        std::vector<ds41::SampleParams> sps(static_cast<size_t>(M), sp0);
        for (int i = 0; i < M; ++i) {
            positions[static_cast<size_t>(i)] = pos0 + i;
            tokens[static_cast<size_t>(i)] = (i * 131 + 7) & 0x1FFFF;
        }

        for (bool has_sp : {false, true}) {
            CHECK(pc::rows_uniform<TestWireSampleParams>(
                slots.data(), positions.data(), has_sp ? sps.data() : nullptr, M));

            const size_t row_bytes = pc::compact_rows_bytes<TestWireSampleParams>(M, has_sp);
            const size_t pkt_bytes = kStepCmdHdrBytes + row_bytes;
            // Even M = 16,384 fits comfortably in one 327,664 B RDMA ctrl ring slot!
            CHECK(pkt_bytes <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
            if (M == 16384 && has_sp) {
                CHECK(pkt_bytes == 65588u);
                // With 16,384 Engram lookahead tokens (24 B hdr + 65,536 B), still fits 1 RDMA slot!
                CHECK(pkt_bytes + 24u + 16384u * sizeof(int32_t) == 131148u);
                CHECK(pkt_bytes + 24u + 16384u * sizeof(int32_t) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes);
            }

            std::vector<uint8_t> wire(row_bytes + sizeof(trailer_magic), 0u);
            uint8_t* end_p = pc::write_compact_rows<TestWireSampleParams>(
                wire.data(), slots.data(), tokens.data(), positions.data(),
                has_sp ? sps.data() : nullptr, M);
            CHECK(static_cast<size_t>(end_p - wire.data()) == row_bytes);
            std::memcpy(end_p, trailer_magic, sizeof(trailer_magic));

            ds41::ctrl::SliceByteReader reader(wire.data(), wire.size());
            std::vector<int32_t> out_slots, out_tokens, out_positions;
            std::vector<ds41::SampleParams> out_sps;
            CHECK(pc::read_compact_rows<TestWireSampleParams>(
                reader, static_cast<uint32_t>(M), has_sp, out_slots, out_tokens, out_positions, out_sps));
            CHECK(out_slots == slots);
            CHECK(out_tokens == tokens);
            CHECK(out_positions == positions);
            if (has_sp) {
                CHECK(out_sps.size() == static_cast<size_t>(M));
                for (int i = 0; i < M; ++i) {
                    CHECK(out_sps[static_cast<size_t>(i)].seed == sp0.seed);
                    CHECK(out_sps[static_cast<size_t>(i)].temperature == sp0.temperature);
                    CHECK(out_sps[static_cast<size_t>(i)].top_p == sp0.top_p);
                    CHECK(out_sps[static_cast<size_t>(i)].top_k == sp0.top_k);
                }
            } else {
                CHECK(out_sps.empty());
            }
            // Verify trailing bytes survived untouched and reader is exhausted afterwards.
            uint8_t got_trailer[16]{};
            CHECK(reader.read_exact(got_trailer, sizeof(got_trailer)));
            CHECK(std::memcmp(got_trailer, trailer_magic, sizeof(trailer_magic)) == 0);
            CHECK(reader.exhausted());
        }
    }

    // 3. Non-uniform inputs MUST NOT use compact encoding.
    {
        std::vector<int32_t> slots(8, 5);
        std::vector<int32_t> pos = {10, 11, 12, 13, 14, 15, 16, 17};
        std::vector<ds41::SampleParams> sps(8, {1ULL, 0.0f, 1.0f, 0});
        CHECK(pc::rows_uniform<TestWireSampleParams>(slots.data(), pos.data(), sps.data(), 8));

        auto slots_diff = slots;
        slots_diff[7] = 6;
        CHECK(!pc::rows_uniform<TestWireSampleParams>(slots_diff.data(), pos.data(), sps.data(), 8));

        auto pos_gap = pos;
        pos_gap[4] = 15;
        CHECK(!pc::rows_uniform<TestWireSampleParams>(slots.data(), pos_gap.data(), sps.data(), 8));

        auto sps_neg_zero = sps;
        sps_neg_zero[3].temperature = -0.0f;
        CHECK(!pc::rows_uniform<TestWireSampleParams>(slots.data(), pos.data(), sps_neg_zero.data(), 8));
    }
}

void test_compact_forward_fail_closed() {
    namespace pc = ds41::prefill_ctrl;

    // 1. Header validation: bad M, negative slot, slot >= kMaxSlots (128), negative pos0, pos0 + M overflow.
    CHECK(!pc::compact_head_ok(0, 0, 0));
    CHECK(!pc::compact_head_ok(0, 0, 1));
    CHECK(!pc::compact_head_ok(-1, 0, 4));
    CHECK(!pc::compact_head_ok(ds41::kMaxSlots, 0, 4));
    CHECK(!pc::compact_head_ok(ds41::kMaxSlots + 10, 0, 4));
    CHECK(pc::compact_head_ok(ds41::kMaxSlots - 1, 0, 4));
    CHECK(!pc::compact_head_ok(0, -1, 4));
    CHECK(!pc::compact_head_ok(0, std::numeric_limits<int32_t>::max() - 2, 4));
    CHECK(pc::compact_head_ok(0, std::numeric_limits<int32_t>::max() - 3, 4));

    // 2. Malformed wire buffers fail closed in read_compact_rows.
    auto try_read = [](const std::vector<uint8_t>& buf, uint32_t rows, bool has_sp) -> bool {
        ds41::ctrl::SliceByteReader r(buf.data(), buf.size());
        std::vector<int32_t> s, t, p;
        std::vector<ds41::SampleParams> sp;
        return pc::read_compact_rows<TestWireSampleParams>(r, rows, has_sp, s, t, p, sp);
    };

    // Valid baseline for M = 4, has_sp = true
    const int M = 4;
    const std::vector<int32_t> slots(M, 127);
    const std::vector<int32_t> pos = {10, 11, 12, 13};
    const std::vector<int32_t> toks = {1, 2, 3, 4};
    const std::vector<ds41::SampleParams> sps(M, {7ULL, 0.5f, 0.9f, 20});
    std::vector<uint8_t> good(pc::compact_rows_bytes<TestWireSampleParams>(M, true));
    pc::write_compact_rows<TestWireSampleParams>(good.data(), slots.data(), toks.data(), pos.data(), sps.data(), M);
    CHECK(try_read(good, M, true));

    // Truncated at every byte boundary [0 .. good.size() - 1]
    for (size_t cut = 0u; cut < good.size(); ++cut) {
        std::vector<uint8_t> trunc(good.begin(), good.begin() + static_cast<ptrdiff_t>(cut));
        CHECK(!try_read(trunc, M, true));
    }

    // Corrupt slot = 128 (>= kMaxSlots)
    {
        auto bad = good;
        const pc::CompactRowsHead h{ds41::kMaxSlots, 10};
        std::memcpy(bad.data(), &h, sizeof(h));
        CHECK(!try_read(bad, M, true));
    }

    // Corrupt pos0 overflow
    {
        auto bad = good;
        const pc::CompactRowsHead h{0, std::numeric_limits<int32_t>::max() - 1};
        std::memcpy(bad.data(), &h, sizeof(h));
        CHECK(!try_read(bad, M, true));
    }

    // Bad M = 0 and M = 1
    CHECK(!try_read(good, 0u, true));
    CHECK(!try_read(good, 1u, true));
}

void test_pingpong_short_circuit_invariance() {
    using namespace ds41::pingpong;

    const int32_t test_ms[] = {
        64, 512, 640, 1024, 2048, 3583, 3584, 4096, 6144, 7167, 7168, 8192, 8193, 12288, 16384
    };
    const PingPongMode test_modes[] = {
        PingPongMode::kSingleBatch,
        PingPongMode::kAttnPingPongUnifiedMoe,
        PingPongMode::kFullPingPong,
        PingPongMode::kAuto,
        PingPongMode::kHybrid16kW1W3,
    };
    const int32_t test_worlds[] = {1, 2, 3, 4};
    const uint64_t test_free_mibs[] = {0ULL, 4096ULL, 8192ULL, 16384ULL, 65536ULL};
    const int32_t test_range_mins[] = {
        kMinPingPongChunkTokens,
        kAutoPingPongMinTokens,
        std::numeric_limits<int32_t>::max(), // GLP-blocked PP range
    };
    const char* test_min_envs[] = {nullptr, "2048", "3584", "7168"};

    uint64_t total_cases = 0ULL;
    uint64_t short_circuited = 0ULL;

    for (int32_t M : test_ms) {
        for (PingPongMode req_mode : test_modes) {
            for (int32_t W : test_worlds) {
                for (uint64_t free_mib : test_free_mibs) {
                    for (bool vis : {false, true}) {
                        for (int32_t pp_end : {0, 20}) {
                            for (int32_t range_min : test_range_mins) {
                                for (const char* min_env : test_min_envs) {
                                    ++total_cases;

                                    PingPongConfig cfg_eager{};
                                    cfg_eager.total_tokens = M;
                                    cfg_eager.world_size = W;
                                    cfg_eager.sp_active = true;
                                    cfg_eager.requested_mode = req_mode;
                                    cfg_eager.runtime_checks_scratch = true;
                                    cfg_eager.hard_ram_floor_mib = ds41::kHardMinFreeRamMiB;
                                    apply_runtime_min_tokens(cfg_eager, min_env);

                                    // Reference eager path (always probes before select_pingpong_mode)
                                    cfg_eager.worst_rank_free_mib = free_mib;
                                    cfg_eager.preallocated_scratch_mb = 8192;
                                    const auto eager_sel = select_pingpong_mode(cfg_eager);
                                    const bool eager_runs_pp =
                                        !vis && (pp_end > 0) && (M >= range_min) &&
                                        (eager_sel.selected_mode != PingPongMode::kSingleBatch) &&
                                        eager_sel.split.valid;

                                    // Lazy-probe short-circuit path
                                    PingPongConfig cfg_lazy{};
                                    cfg_lazy.total_tokens = M;
                                    cfg_lazy.world_size = W;
                                    cfg_lazy.sp_active = true;
                                    cfg_lazy.requested_mode = req_mode;
                                    cfg_lazy.runtime_checks_scratch = true;
                                    cfg_lazy.hard_ram_floor_mib = ds41::kHardMinFreeRamMiB;
                                    apply_runtime_min_tokens(cfg_lazy, min_env);

                                    int probe_calls = 0;
                                    const auto lazy_sel = select_pingpong_mode_lazy_probe(
                                        cfg_lazy, vis, 0, pp_end, range_min,
                                        [&](uint64_t& out_free, int32_t& out_pp_mb) {
                                            ++probe_calls;
                                            out_free = free_mib;
                                            out_pp_mb = 8192;
                                        });
                                    const bool lazy_runs_pp =
                                        !vis && (pp_end > 0) && (M >= range_min) &&
                                        (lazy_sel.selected_mode != PingPongMode::kSingleBatch) &&
                                        lazy_sel.split.valid;

                                    // Exact invariance across every single case!
                                    CHECK(lazy_runs_pp == eager_runs_pp);
                                    if (eager_runs_pp) {
                                        CHECK(probe_calls == 1);
                                        CHECK(lazy_sel.selected_mode == eager_sel.selected_mode);
                                        CHECK(lazy_sel.split.a_tokens == eager_sel.split.a_tokens);
                                        CHECK(lazy_sel.split.b_tokens == eager_sel.split.b_tokens);
                                        CHECK(lazy_sel.split.valid == eager_sel.split.valid);
                                    }
                                    if (probe_calls == 0) {
                                        ++short_circuited;
                                    }

                                    // Explicit guarantees: zero probes on 2K/4K/6K cold prefill in default kAuto,
                                    // vision chunks, kSingleBatch, or GLP-blocked ranges.
                                    if (vis || pp_end <= 0 || req_mode == PingPongMode::kSingleBatch ||
                                        M < range_min || !ds41::tp::sp_capable(W) ||
                                        (req_mode == PingPongMode::kAuto && min_env == nullptr && M < kAutoPingPongMinTokens)) {
                                        CHECK(probe_calls == 0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(total_cases > 50000ULL && short_circuited > 30000ULL);

    // Explicitly verify default 2K / 4K / 6K cold prefill (W=4, kAuto) takes 0 probes,
    // while 8K / 16K takes 1 probe.
    for (int32_t cold_m : {640, 1024, 2048, 4096, 6144, 7167}) {
        PingPongConfig cfg{};
        cfg.total_tokens = cold_m;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.requested_mode = PingPongMode::kAuto;
        apply_runtime_min_tokens(cfg, nullptr);
        CHECK(!needs_cluster_mem_probe(cfg, false, 0, 20, kAutoPingPongMinTokens));
    }
    for (int32_t big_m : {7168, 8192, 16384}) {
        PingPongConfig cfg{};
        cfg.total_tokens = big_m;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.requested_mode = PingPongMode::kAuto;
        apply_runtime_min_tokens(cfg, nullptr);
        CHECK(needs_cluster_mem_probe(cfg, false, 0, 20, kAutoPingPongMinTokens));
    }

    // Verify can_select_hybrid_16k has 0 false negatives across all modes & chunk sizes.
    for (int32_t m : {4096, 7168, 8192, 8193, 12288, 16384}) {
        for (PingPongMode req_mode : test_modes) {
            for (bool h16_en : {false, true}) {
                for (int32_t W : test_worlds) {
                    PingPongConfig cfg{};
                    cfg.total_tokens = m;
                    cfg.world_size = W;
                    cfg.sp_active = true;
                    cfg.requested_mode = req_mode;
                    cfg.hybrid_16k_w1w3 = h16_en;
                    cfg.worst_rank_free_mib = 65536ULL;
                    cfg.preallocated_scratch_mb = 8192;
                    apply_runtime_min_tokens(cfg, nullptr);

                    const bool can = can_select_hybrid_16k(cfg, m);
                    const auto sel = select_pingpong_mode(cfg);
                    if (sel.selected_mode == PingPongMode::kHybrid16kW1W3) {
                        CHECK(can);
                    }
                    if (req_mode == PingPongMode::kSingleBatch ||
                        req_mode == PingPongMode::kAttnPingPongUnifiedMoe ||
                        req_mode == PingPongMode::kFullPingPong ||
                        (req_mode == PingPongMode::kAuto && !h16_en) ||
                        !ds41::tp::sp_capable(W)) {
                        CHECK(!can);
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_pingpong_short_circuit_invariance (%llu cases, %llu short-circuited)\n",
                static_cast<unsigned long long>(total_cases),
                static_cast<unsigned long long>(short_circuited));
}

} // namespace

int main() {
    test_compact_forward_roundtrip_and_rdma_fit();
    test_compact_forward_fail_closed();
    test_pingpong_short_circuit_invariance();
    std::printf("test_cold_ctrl_pp_host: ALL PASSED\n");
    return 0;
}
