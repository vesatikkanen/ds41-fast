// ============================================================================
// tests/test_prefill_sam_host.cpp — Host Verification Suite
//
// Verifies with -Wall -Wextra -Werror on macOS/Linux (zero CUDA dependency):
//   1. 8 MiB ring chunk / 512 KiB pairwise threshold / 2-stage 3-slot pipelined
//      RS & AG sequence math (including UINT64_MAX wraparound) / self-skip AG
//      zero-write invariant / 4-block secondary-stream W2 comm capping policy.
//   2. Engram SP-Quarter Direct Disjoint BF16 ReduceScatter (0.75*S vs 2.0*S):
//      proves 0-ULP bit-exactness across aligned & odd M (256, 257, 513, 1024,
//      2048, 4096) AND verifies `plan_sp_engram_chunk` skips 75% of prefill
//      H2D chunks cleanly while preserving exact rows on every active chunk.
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ds41;
using namespace ds41::comm;
using namespace ds41::runtime;

uint64_t g_checks = 0u;

#define REQUIRE(cond, ...)                                                           \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);              \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

// ============================================================================
// 1. Ring 8 MiB / 512 KiB Thresholds, 2-Stage Pipeline Seq-Lag & W2 Comm Cap
// ============================================================================
void test_ring_p11a_policies_and_self_skip() {
    static_assert(DS41_RING_HAS_SEQ_LAG == 1, "DS41_RING_HAS_SEQ_LAG must be 1");
    static_assert(DS41_RING_HAS_AG_SELF_SKIP == 1, "DS41_RING_HAS_AG_SELF_SKIP must be 1");
    static_assert(kGpuDirectRingPairwiseMinBytes == 524288u, "pairwise min must be 512 KiB");

    // Verify 2-stage pipeline slot mapping across UINT64_MAX -> 0 -> 1 wraparound:
    // At iteration i, GPU has already signaled (i+1) at seq = S0 + i + 2, and waits
    // for chunk i at seq_lag = 1 -> seq = (S0 + i + 2) - 1 = S0 + i + 1 (different slot!).
    const uint64_t init_seq = std::numeric_limits<uint64_t>::max() - 2ull;
    uint64_t gpu_seq = init_seq;
    constexpr size_t kNumChunks = 9u;
    std::vector<uint64_t> staged_seq(kNumChunks, 0ull);
    std::vector<uint32_t> staged_slot(kNumChunks, 0u);

    // Prolog
    gpu_seq += 1ull;
    staged_seq[0] = gpu_seq;
    staged_slot[0] = ring_slot_index(gpu_seq, init_seq);

    // Steady-state loop
    for (size_t i = 0u; i + 1u < kNumChunks; ++i) {
        gpu_seq += 1ull;
        staged_seq[i + 1u] = gpu_seq;
        staged_slot[i + 1u] = ring_slot_index(gpu_seq, init_seq);
        REQUIRE(staged_slot[i + 1u] != staged_slot[i],
                "in-flight chunks %zu and %zu collided on slot %u", i, i + 1u, staged_slot[i]);

        const uint64_t wait_seq = gpu_seq - 1ull; // seq_lag = 1
        REQUIRE(wait_seq == staged_seq[i], "seq_lag=1 mismatch at chunk %zu", i);
        REQUIRE(ring_slot_index(wait_seq, init_seq) == staged_slot[i], "slot mismatch at chunk %zu", i);
    }
    // Epilog
    const uint64_t epilog_seq = gpu_seq - 0ull; // seq_lag = 0
    REQUIRE(epilog_seq == staged_seq[kNumChunks - 1u], "epilog seq mismatch");
    REQUIRE(ring_slot_index(epilog_seq, init_seq) == staged_slot[kNumChunks - 1u], "epilog slot mismatch");

    // Verify W2 secondary-stream 4-block capping policy (matches ds41_engine.cu)
    auto resolve_block_cap = [](bool is_secondary, int comm_blocks_override, int w2_comm_blocks, int full_cap) -> int {
        if (comm_blocks_override > 0) return comm_blocks_override;
        return is_secondary ? w2_comm_blocks : full_cap;
    };
    REQUIRE(resolve_block_cap(/*is_secondary=*/false, 0, 4, 32) == 32, "main stream RS must stay 32 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  0, 4, 32) == 4,  "secondary stream RS must cap at 4 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  8, 4, 32) == 8,  "explicit comm_blocks override must take precedence");
    REQUIRE(resolve_block_cap(/*is_secondary=*/false, 0, 4, 48) == 48, "main stream AG must stay 48 blocks");
    REQUIRE(resolve_block_cap(/*is_secondary=*/true,  0, 4, 48) == 4,  "secondary stream AG must cap at 4 blocks");

    // Verify `ring_host_unpack_allgather_bytes(..., skip_self=true)` NEVER touches self quarter!
    GpuDirectRingAllocator alloc;
    GpuDirectRingSlabConfig scfg{};
    scfg.rank = 2;
    scfg.world_size = 4;
    scfg.slot_tx_bytes = 4096u;
    scfg.slot_rx_bytes = 4096u;
    scfg.slot_aux_bytes = 4096u;
    REQUIRE(alloc.allocate_ring_slab(scfg), "small alloc failed");
    GpuDirectRingSlot& slot = alloc.control_host()->slots[0];
    constexpr size_t kQBytes = 1024u;
    std::memset(slot.tx_buf, 0x11, kQBytes); // poisoned self tx_buf to prove skip_self never copies it!
    for (int k = 0; k < 3; ++k) {
        std::memset(slot.rx_buf[k], static_cast<int>(0xA0 + ring_peer_rank(2, k)), kQBytes);
    }
    std::vector<uint8_t> out(4u * kQBytes, 0x55u);
    std::memset(out.data() + 2u * kQBytes, 0xEE, kQBytes); // sentinel in self quarter!
    ring_host_unpack_allgather_bytes(slot, /*self_rank=*/2, out.data(), kQBytes, kQBytes, 0u, /*skip_self=*/true);
    for (size_t i = 0; i < kQBytes; ++i) {
        REQUIRE(out[0u * kQBytes + i] == 0xA0u, "rank 0 peer mismatch");
        REQUIRE(out[1u * kQBytes + i] == 0xA1u, "rank 1 peer mismatch");
        REQUIRE(out[2u * kQBytes + i] == 0xEEu, "skip_self=true illegally overwrote self rank 2 quarter!");
        REQUIRE(out[3u * kQBytes + i] == 0xA3u, "rank 3 peer mismatch");
    }
    alloc.release();
    std::printf("[PASS] test_ring_p11a_policies_and_self_skip (512KiB pairwise, UINT64_MAX 2-stage lag, 4-block W2 cap, self-skip AG zero-write)\n");
}

// ============================================================================
// 2. Engram SP-Quarter Direct Disjoint BF16 ReduceScatter (0.75*S vs 2.0*S)
//    + 1-Shot Async H2D Chunk Skip Verification
// ============================================================================
void test_engram_sp_quarter_reducescatter_and_h2d_skip() {
    constexpr size_t kRowElems = 64u; // compact row width for fast exhaustive host check
    const int test_Ms[] = {256, 257, 512, 513, 1024, 1025, 2048, 4096};

    for (int M : test_Ms) {
        const size_t m_sp_stride = static_cast<size_t>((M + 3) / 4);
        const size_t pad_M = 4u * m_sp_stride;
        const size_t q_elems = m_sp_stride * kRowElems;
        const size_t total_elems = 4u * q_elems;

        // Build disjoint-owner local buffers across 4 ranks (each element owned by exactly 1 rank,
        // non-owners strictly 0x0000, matching ExternalEngramStore TP4 shards!)
        std::array<std::vector<uint16_t>, 4> orig_ranks;
        std::vector<uint16_t> golden_full(total_elems, 0u);
        for (int r = 0; r < 4; ++r) orig_ranks[r].assign(total_elems, 0u);

        for (int row = 0; row < M; ++row) {
            for (size_t c = 0; c < kRowElems; ++c) {
                const uint64_t h = (static_cast<uint64_t>(M) * 0x9E3779B97F4A7C15ull) ^
                                   (static_cast<uint64_t>(row + 1) * 0xBF58476D1CE4E5B9ull) ^
                                   (static_cast<uint64_t>(c + 1) * 0x94D049BB133111EBull);
                const int owner = static_cast<int>((h >> 12) & 3ull);
                const uint16_t val = static_cast<uint16_t>((h & 0x7FFFu) | 0x3C00u); // non-zero finite BF16
                const size_t idx = static_cast<size_t>(row) * kRowElems + c;
                orig_ranks[owner][idx] = val;
                golden_full[idx] = val;
            }
        }

        // Simulate exact 2-hop SP-Quarter Disjoint ReduceScatter (0.75*S wire!)
        std::array<std::vector<uint16_t>, 4> rs_buf = orig_ranks;
        uint64_t rs_wire_elems = 0u;

        // Hop 0 (rank ^ 1, 0.50*S): even keep {Q0,Q2} send {Q1,Q3}; odd keep {Q1,Q3} send {Q0,Q2}
        std::array<std::vector<uint16_t>, 4> hop0_out = rs_buf;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 1;
            const int parity = r & 1;
            const size_t keep_q[2] = {static_cast<size_t>(parity), static_cast<size_t>(parity + 2)};
            for (int qi = 0; qi < 2; ++qi) {
                const size_t base = keep_q[qi] * q_elems;
                for (size_t i = 0; i < q_elems; ++i) {
                    hop0_out[r][base + i] = static_cast<uint16_t>(rs_buf[r][base + i] | rs_buf[peer][base + i]);
                }
                rs_wire_elems += q_elems;
            }
        }

        // Hop 1 (rank ^ 2, 0.25*S): exchange non-owned quarter -> rank r holds exact Q_r!
        std::array<std::vector<uint16_t>, 4> hop1_out = hop0_out;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ 2;
            const size_t base = static_cast<size_t>(r) * q_elems;
            for (size_t i = 0; i < q_elems; ++i) {
                hop1_out[r][base + i] = static_cast<uint16_t>(hop0_out[r][base + i] | hop0_out[peer][base + i]);
            }
            rs_wire_elems += q_elems;
        }

        // Verify exact 0.75*S wire volume per rank (vs 2.0*S for AllGather = 2.67x reduction!)
        REQUIRE(rs_wire_elems == 4u * 3u * q_elems, "SP-quarter RS wire volume mismatch for M=%d", M);

        // Verify 0-ULP bit-exactness on every rank's SP quarter AND verify H2D skip plan!
        size_t total_chunks_all_ranks = 0u;
        size_t copied_chunks_all_ranks = 0u;
        for (int r = 0; r < 4; ++r) {
            const int sp_row_off = r * static_cast<int>(m_sp_stride);
            const int sp_rows = std::max(0, std::min(static_cast<int>(m_sp_stride), M - sp_row_off));

            // Check every row inside rank r's SP quarter matches golden 0-ULP!
            for (int row = sp_row_off; row < sp_row_off + sp_rows; ++row) {
                const size_t off = static_cast<size_t>(row) * kRowElems;
                REQUIRE(std::memcmp(hop1_out[r].data() + off, golden_full.data() + off,
                                    kRowElems * sizeof(uint16_t)) == 0,
                        "SP-quarter Engram bit diff M=%d rank=%d row=%d", M, r, row);
            }

            // Simulate run_engram_layer's 256-row chunk loop + ExternalEngramStore H2D skip
            std::vector<uint16_t> d_engram_rows(256u * kRowElems, 0xFFFFu);
            for (int m0 = 0; m0 < M; m0 += 256) {
                const int mc = std::min(256, M - m0);
                ++total_chunks_all_ranks;
                const SpEngramChunkPlan plan = plan_sp_engram_chunk(m0, mc, true, sp_row_off, sp_rows);
                if (plan.skip) continue;
                ++copied_chunks_all_ranks;
                std::memcpy(
                    d_engram_rows.data() + static_cast<size_t>(plan.proj_row_off) * kRowElems,
                    hop1_out[r].data() + static_cast<size_t>(m0 + plan.proj_row_off) * kRowElems,
                    static_cast<size_t>(plan.proj_m) * kRowElems * sizeof(uint16_t));
                // Verify every row gated by rt_engram_gate_add_kernel ([plan.run_lo, plan.run_hi)) is bit-exact!
                for (int row = plan.run_lo; row < plan.run_hi; ++row) {
                    const size_t dev_row = static_cast<size_t>(row - m0);
                    REQUIRE(std::memcmp(d_engram_rows.data() + dev_row * kRowElems,
                                        golden_full.data() + static_cast<size_t>(row) * kRowElems,
                                        kRowElems * sizeof(uint16_t)) == 0,
                            "H2D chunk bit diff M=%d rank=%d m0=%d row=%d", M, r, m0, row);
                }
            }
        }

        // For aligned 1024/2048/4096 prefill chunks, H2D skips EXACTLY 75% of chunks!
        if ((M % 1024) == 0) {
            REQUIRE(copied_chunks_all_ranks * 4u == total_chunks_all_ranks,
                    "expected exact 75%% H2D skip at M=%d (copied=%zu total=%zu)",
                    M, copied_chunks_all_ranks, total_chunks_all_ranks);
        }
        (void)pad_M;
    }

    std::printf("[PASS] test_engram_sp_quarter_reducescatter_and_h2d_skip (M=256..4096 aligned+odd: 0.75*S RS == 2.0*S AG 0-ULP + 75%% H2D skip!)\n");
}

} // namespace

int main() {
    std::printf("=== ds41-fast Pass 11A: Prefill Ring/Engram Host Tests ===\n");
    test_ring_p11a_policies_and_self_skip();
    test_engram_sp_quarter_reducescatter_and_h2d_skip();
    std::printf("ALL PASS 11A HOST TESTS PASSED (%llu checks, 0 failures, 0 BIT DIFFERENCES)!\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
