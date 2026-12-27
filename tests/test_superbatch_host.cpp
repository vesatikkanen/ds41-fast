// Host helpers of include/ds41_prefill_superbatch.cuh, which the prefill uses: where cuBLASLt 13.1 and 13.11 split
// the rows, the byte offset into the packed activation scales, and which rank owns a row after a prompt is trimmed.
#include "ds41_prefill_superbatch.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

void test_superbatch_host_helpers() {
    using namespace ds41::prefill_sb;

    // GB10-calibrated ROW_SPLIT policy checks
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "shared_w1w3@8192 must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "idx_wq_b@8192 must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 576, 4096, 8192, 5120, 5120, false, RowSplitPolicy::kGb10CublasLtAuto) == 4096,
               "shared_w2@8192 FP32-out must split at 4096");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto) == 8192,
               "wq_a+wkv@8192 stays unsplit on cuBLASLt (182 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kForceMinK) == 4096,
               "kForceMinK splits wq_a+wkv@8192 at 4096");
    // CUDA 13.5 libcublasLt 13.11.0.59+ (131100) calibrated ROW_SPLIT policy checks
    CHECK_TRUE(select_row_split_size(16384, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: idx_wq_b@16384 stays unsplit (161 TF)");
    CHECK_TRUE(select_row_split_size(16384, 576, 4096, 8192, 5120, 5120, false, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: shared_w2@16384 FP32-out stays unsplit");
    CHECK_TRUE(select_row_split_size(16384, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: shared_w1w3@16384 stays unsplit (166 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1152, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 4096,
               "13.11.0.59: shared_w1w3@8192 splits at 4096 (162 TF vs 130 TF)");
    CHECK_TRUE(select_row_split_size(8192, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 4096,
               "13.11.0.59: wq_a+wkv@8192 splits at 4096");
    CHECK_TRUE(select_row_split_size(16384, 5120, 4096, 8192, 5120, 1792, true, RowSplitPolicy::kGb10CublasLtAuto, 131100u) == 16384,
               "13.11.0.59: wq_a+wkv@16384 stays unsplit (181 TF)");
    CHECK_TRUE(select_row_split_size(8192, 1280, 4096, 8192, 5120, 4096, true, RowSplitPolicy::kGb10CublasLtAuto, 130101u) == 4096,
               "13.1.1.3 (130101): idx_wq_b@8192 preserves CUDA 13.0 split");

    // 128x4 swizzled SFA byte offset check
    // K=5120 -> k_blks=160 -> k_tiles=40 -> 4096 rows = 32 tiles * 40 * 512 = 655,360 B
    CHECK_TRUE(swizzled_sfa_byte_offset(4096, 5120) == 655360u, "swizzled SFA offset at r0=4096, K=5120");

    // SuperbatchPlan16K exact coverage + RAM floor guard
    auto p131 = SuperbatchPlan16K::build(131072, 0, /*worst_free_mib=*/16384);
    CHECK_TRUE(p131.used_16k_superbatch && p131.chunks.size() == 8u && p131.moe_weight_gb_saved > 300.0,
               "131K prompt with 16 GiB free uses 8 x 16K chunks and saves >300 GB cold MoE reads/rank");
    {
        const uint64_t floor = p131.extra_ram_mib_vs_8k + 8192u; // the smallest free memory for 16K chunks
        for (const bool enough : {true, false}) {
            const auto p = SuperbatchPlan16K::build(131072, 0, floor - (enough ? 0u : 1u), 8192u);
            CHECK_TRUE(p.used_16k_superbatch == enough && p.chunks.size() == (enough ? 8u : 16u),
                       "one MiB below the floor the chunks are 8K");
        }
    }

    // Cyclic-4 CED invariants on M = 3769, 4096, 8192 for every arbitrary trim_off
    for (int M : {3769, 4096, 8192}) {
        std::array<CedCyclic4View, 4> views{};
        for (int r = 0; r < 4; ++r) {
            views[static_cast<size_t>(r)] = {r, M, 0};
        }
        for (int trim_off : {0, 1, 3, 127, 1228, 2541, 3000, M - 1, M}) {
            if (trim_off > M) continue;
            int sum = 0, mn = M, mx = 0;
            for (int r = 0; r < 4; ++r) {
                views[static_cast<size_t>(r)].advance_trim(trim_off);
                const int cnt = views[static_cast<size_t>(r)].local_rows();
                sum += cnt;
                mn = std::min(mn, cnt);
                mx = std::max(mx, cnt);
                // Bijection check: every local row maps back to a unique global row in [trim_off, M)
                for (int s = 0; s < cnt; ++s) {
                    const int ls = views[static_cast<size_t>(r)].l_start() + s;
                    const int gm = ced_cyclic4_global_row(r, ls);
                    CHECK_TRUE(gm >= trim_off && gm < M, "global row in active range");
                    CHECK_TRUE(ced_cyclic4_owner(gm) == r, "owner bijection");
                    CHECK_TRUE(ced_cyclic4_active_slot(gm, trim_off) == s, "active slot bijection");
                }
            }
            CHECK_TRUE(sum == M - trim_off, "sum of rank counts equals M - trim_off");
            CHECK_TRUE(mx - mn <= 1, "Cyclic-4 load imbalance <= 1 row for ALL trim offsets");
        }
    }
}

} // namespace

int main() {
    test_superbatch_host_helpers();
    std::printf("[ALL PASS] test_superbatch_host\n");
    return 0;
}
