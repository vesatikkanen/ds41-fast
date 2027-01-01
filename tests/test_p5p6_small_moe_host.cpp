// tests/test_p5p6_small_moe_host.cpp — Host verification for Pure P5 (decoupled
// small-expert W1/W3 TMA bucket queues strictly for M=1024..2560 with whole
// multi-tile experts, ZERO P6 s_aux_ overlap, and P1 paired_cluster reverted).
// Strictly 0-ULP / BINV=1 lossless, zero new env flags, zero extra VRAM.
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_config.h"
#include "ds41_prefill_compact_queues.hpp"
#include "ds41_prefill_small_moe.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_reuse_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ds41::prefill_small_moe;
namespace p24d = ds41::prefill_w1w3_p24d;
namespace p37b = ds41::p37b;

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

// Pure-host mirror of `CsrWork96T` (`whole_small_only`) + `P13C` mapped list.
struct PartitionResult {
    int p13c_experts = 0;
    int m32_items    = 0;
    int m64_items    = 0;
    int m96_items    = 0;
    std::vector<int> expert_launches;
    std::vector<int> row_visits;
};

static PartitionResult simulate_p5_partition(
    const std::vector<int>& expert_counts,
    int n_tiles,
    int sparse_cutoff,
    int group,
    bool whole_small_only
) {
    PartitionResult res{};
    const int n_act = static_cast<int>(expert_counts.size());
    res.expert_launches.assign(static_cast<size_t>(n_act), 0);
    int total_pairs = 0;
    std::vector<int> offs(static_cast<size_t>(n_act + 1), 0);
    for (int ei = 0; ei < n_act; ++ei) {
        offs[static_cast<size_t>(ei)] = total_pairs;
        total_pairs += expert_counts[static_cast<size_t>(ei)];
    }
    offs[static_cast<size_t>(n_act)] = total_pairs;
    res.row_visits.assign(static_cast<size_t>(total_pairs), 0);

    for (int ei = 0; ei < n_act; ++ei) {
        const int orig_rows = expert_counts[static_cast<size_t>(ei)];
        if (orig_rows <= 0) continue;
        const int base = offs[static_cast<size_t>(ei)];

        if (orig_rows <= p37b::p13_rows(sparse_cutoff)) {
            ++res.p13c_experts;
            ++res.expert_launches[static_cast<size_t>(ei)];
            for (int r = 0; r < orig_rows; ++r) {
                res.row_visits[static_cast<size_t>(base + r)] += n_tiles;
            }
            continue;
        }

        const int shape = (whole_small_only && orig_rows > 96)
            ? 96
            : p37b::tail_tile(orig_rows, sparse_cutoff);
        const int off = ((orig_rows - 1) / 96) * 96;
        int rem_rows = orig_rows;
        if (shape == 32) {
            res.m32_items += n_tiles;
            ++res.expert_launches[static_cast<size_t>(ei)];
            for (int r = off; r < orig_rows; ++r) {
                res.row_visits[static_cast<size_t>(base + r)] += n_tiles;
            }
            rem_rows = off;
        } else if (shape == 64) {
            res.m64_items += n_tiles;
            ++res.expert_launches[static_cast<size_t>(ei)];
            for (int r = off; r < orig_rows; ++r) {
                res.row_visits[static_cast<size_t>(base + r)] += n_tiles;
            }
            rem_rows = off;
        }

        if (rem_rows > 0) {
            const int cnt = p24d::work_count_96(rem_rows, n_tiles, false, group);
            res.m96_items += cnt;
            ++res.expert_launches[static_cast<size_t>(ei)];
            const int m_stride = 96 * group;
            const int m_tiles = (rem_rows + m_stride - 1) / m_stride;
            for (int t = 0; t < m_tiles; ++t) {
                const int m0 = t * m_stride;
                const int m1 = std::min(rem_rows, m0 + m_stride);
                for (int r = m0; r < m1; ++r) {
                    res.row_visits[static_cast<size_t>(base + r)] += n_tiles;
                }
            }
        }
    }
    return res;
}

void test_pure_p5_eligibility_window() {
    CHECK(kSmallW1W3MinM == 1024 && kSmallW1W3MaxM == 2560, "Pure P5 bounds must be [1024, 2560]");

    // Strictly OFF below 1024 (protects C=64 short prefills and decode M <= 1023).
    for (int m : {1, 16, 64, 128, 160, 192, 256, 512, 768, 1023}) {
        CHECK(!small_expert_sized_w1w3_eligible(m, 0, true, false, true, false, false),
              "M=%d < 1024 must stay excluded from Pure P5", m);
        CHECK(!small_expert_sized_w1w3_eligible(m, 25, true, true, true, false, false),
              "M=%d < 1024 on L25 must stay excluded from Pure P5", m);
    }

    // Strictly OFF above 2560 (keeps paired-32K / large prefill untouched).
    for (int m : {2561, 3072, 4096, 8192, 16384}) {
        CHECK(!small_expert_sized_w1w3_eligible(m, 0, true, false, true, false, false),
              "M=%d > 2560 must stay excluded from Pure P5", m);
    }

    // Strictly ON for M in [1024, 2560] prefill passes:
    //   - 2K cold prefill (M=2048, L0..L39)
    //   - L20_CKPT resume (M=2400..2519, L20..L38)
    //   - 8K/32K/128K decoder-cone layers (M=1024..2541, L20..L38)
    for (int m : {1024, 1536, 2048, 2400, 2519, 2541, 2560}) {
        for (int lid : {0, 1, 19, 20, 38, 39}) {
            CHECK(small_expert_sized_w1w3_eligible(m, lid, true, false, false, false, false),
                  "forward_is_prefill M=%d L=%d must be eligible", m, lid);
            CHECK(small_expert_sized_w1w3_eligible(m, lid, false, true, false, false, false),
                  "force_prefill_kernels M=%d L=%d must be eligible", m, lid);
            CHECK(small_expert_sized_w1w3_eligible(m, lid, false, false, true, false, false),
                  "sp_active M=%d L=%d must be eligible", m, lid);
        }
    }

    // Vetoes: non-prefill decode, NVMe offload, wide_tx / wide_forward_in_progress_, invalid layer.
    CHECK(!small_expert_sized_w1w3_eligible(2048, 10, false, false, false, false, false),
          "non-prefill pass must be vetoed");
    CHECK(!small_expert_sized_w1w3_eligible(2048, 10, true, false, true, true, false),
          "nvme_offload_active must veto Pure P5");
    CHECK(!small_expert_sized_w1w3_eligible(2048, 10, true, false, true, false, true),
          "wide_tx / wide_forward_in_progress_ must veto Pure P5");
    CHECK(!small_expert_sized_w1w3_eligible(2048, -1, true, false, true, false, false),
          "negative layer_id must be vetoed");
    CHECK(!small_expert_sized_w1w3_eligible(2048, ds41::kNumLayers, true, false, true, false, false),
          "layer_id >= kNumLayers must be vetoed");

    // use_whole_small_w1w3 helper: active for Pure P5 (including CED L20..L38 M=1024..2541)
    // and Wide-Verify (M=193..1024), always off for TP3 hybrid_768.
    CHECK(use_whole_small_w1w3(true, false, false), "Pure P5 enables whole_small_only");
    CHECK(use_whole_small_w1w3(false, true, false), "Wide-Verify keeps whole_small_only");
    CHECK(!use_whole_small_w1w3(false, false, false), "Legacy CED M < 1024 keeps whole_small_only=false");
    CHECK(!use_whole_small_w1w3(true, false, true), "hybrid_768 disables whole_small_only");
    CHECK(!use_whole_small_w1w3(false, true, true), "hybrid_768 disables whole_small_only for wide");
}

void test_p5_partition_bijection_and_tight_bounds() {
    constexpr int I_rank = 576;
    const int n_tiles = p24d::compute_n_tiles_192(I_rank); // 3
    CHECK(n_tiles == 3, "TP4 n_tiles must be 3");

    // Classifier checks across boundary row counts.
    for (int cutoff : {-1, 0, 16, 32}) {
        CHECK(classify_small_expert_w1w3_bucket(0, cutoff, true) == SmallExpertBucket::kEmpty, "rows=0");
        const int p13 = p37b::p13_rows(cutoff);
        const int m32 = p37b::m32_rows(cutoff);
        if (p13 > 0) {
            CHECK(classify_small_expert_w1w3_bucket(p13, cutoff, true) == SmallExpertBucket::kP13c, "p13");
        }
        if (m32 > p13) {
            CHECK(classify_small_expert_w1w3_bucket(p13 + 1, cutoff, true) == SmallExpertBucket::kM32, "m32 lo");
            CHECK(classify_small_expert_w1w3_bucket(m32, cutoff, true) == SmallExpertBucket::kM32, "m32 hi");
        }
        CHECK(classify_small_expert_w1w3_bucket(std::max(1, m32 + 1), cutoff, true) == SmallExpertBucket::kM64, "m64 lo");
        CHECK(classify_small_expert_w1w3_bucket(64, cutoff, true) == SmallExpertBucket::kM64, "m64 hi");
        for (int r : {65, 96, 97, 100, 128, 129, 160, 192, 193, 256}) {
            CHECK(classify_small_expert_w1w3_bucket(r, cutoff, true) == SmallExpertBucket::kM96,
                  "rows=%d with whole_small_only=true must stay whole in M96", r);
        }
    }

    std::mt19937 rng(0x50351024u);
    const int test_ms[] = {1024, 1536, 2048, 2400, 2541, 2560};
    for (int M : test_ms) {
        const int total_pairs = M * ds41::kTopK;
        for (int group : {1, 2}) {
            const int limit = p24d::compute_max_work_items(M, I_rank, ds41::kNumRoutedExperts, group);
            const int bound_ref = small_expert_m96_blocks_bound(M, n_tiles, limit);
            const int bound_tma = p24d::p43a_sized_blocks(M, n_tiles, limit);
            CHECK(bound_ref == bound_tma, "small_expert_m96_blocks_bound must equal p43a_sized_blocks");

            // Build adversarial + realistic routing distributions:
            //   0: worst-case 97-row experts (maximizes M96 tile/row ratio 2/97)
            //   1: uniform across all 384 experts
            //   2: Zipf heavy-tail skew (mix of <=16, 17..32, 33..64, 65..96, >96)
            //   3: hot single-expert spike + random sparse tail
            for (int dist = 0; dist < 4; ++dist) {
                std::vector<int> counts(ds41::kNumRoutedExperts, 0);
                if (dist == 0) {
                    int rem = total_pairs;
                    for (int e = 0; e < ds41::kNumRoutedExperts && rem > 0; ++e) {
                        const int take = std::min(rem, 97);
                        counts[static_cast<size_t>(e)] = take;
                        rem -= take;
                    }
                } else if (dist == 1) {
                    for (int p = 0; p < total_pairs; ++p) {
                        ++counts[static_cast<size_t>(p % ds41::kNumRoutedExperts)];
                    }
                } else if (dist == 2) {
                    int rem = total_pairs;
                    for (int e = 0; e < ds41::kNumRoutedExperts && rem > 0; ++e) {
                        const int want = (e < 16) ? 140 : ((e < 64) ? 55 : ((e < 160) ? 24 : 8));
                        const int take = std::min(rem, want);
                        counts[static_cast<size_t>(e)] = take;
                        rem -= take;
                    }
                    counts[0] += rem;
                } else {
                    counts[0] = total_pairs / 2;
                    int rem = total_pairs - counts[0];
                    while (rem > 0) {
                        const int e = 1 + static_cast<int>(rng() % static_cast<uint32_t>(ds41::kNumRoutedExperts - 1));
                        ++counts[static_cast<size_t>(e)];
                        --rem;
                    }
                }

                for (int cutoff : {-1, 0, 16, 32}) {
                    const auto pr = simulate_p5_partition(counts, n_tiles, cutoff, group, /*whole_small_only=*/true);
                    // 1. Exact row bijection: every routed pair visited exactly n_tiles times.
                    for (int v : pr.row_visits) {
                        if (v != n_tiles) {
                            CHECK(false, "bijection broken M=%d dist=%d cutoff=%d visit=%d", M, dist, cutoff, v);
                            break;
                        }
                    }
                    // 2. Zero multi-launch expert splits: every active expert visited by exactly 1 queue!
                    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
                        const int want = (counts[static_cast<size_t>(e)] > 0) ? 1 : 0;
                        if (pr.expert_launches[static_cast<size_t>(e)] != want) {
                            CHECK(false, "expert %d split across %d launches (M=%d cutoff=%d)",
                                  e, pr.expert_launches[static_cast<size_t>(e)], M, cutoff);
                            break;
                        }
                    }
                    // 3. Exact tight grid bounds for M96, M32, and M64 queues.
                    CHECK(pr.m96_items <= bound_tma,
                          "M96 items %d exceeded p43a_sized_blocks %d (M=%d dist=%d group=%d)",
                          pr.m96_items, bound_tma, M, dist, group);
                    const int stride = p37b::tail_stride(n_tiles);
                    const int m32_cap = p37b::ced_grid_blocks(M, n_tiles, 32, cutoff, stride - 1);
                    const int m64_cap = p37b::ced_grid_blocks(M, n_tiles, 64, cutoff, stride - 1);
                    CHECK(pr.m32_items <= m32_cap, "M32 items %d > cap %d", pr.m32_items, m32_cap);
                    CHECK(pr.m64_items <= m64_cap, "M64 items %d > cap %d", pr.m64_items, m64_cap);
                }
            }
        }
    }
}

void test_source_wiring_pure_p5_no_p6_no_p1() {
    const std::string moe   = read_file_text("src/runtime/26_moe.cuh");
    const std::string p32k  = read_file_text("src/runtime/28b_prefill_paired_32k.cuh");
    const std::string tiled = read_file_text("include/ds41_prefill_w1w3_tiled.cuh");
    CHECK(!moe.empty() && !p32k.empty() && !tiled.empty(), "failed to read runtime source files");

    // 1. Pure P5 wired cleanly with p24d_smem_ok_ and use_whole_small_w1w3.
    CHECK(moe.find("const bool pure_p5_a4 = ds41::prefill_small_moe::small_expert_sized_w1w3_eligible(") != std::string::npos,
          "26_moe.cuh must wire pure_p5_a4 via small_expert_sized_w1w3_eligible");
    CHECK(moe.find("(wide_sized_a4 || pure_p5_a4) && p24d_smem_ok_") != std::string::npos,
          "26_moe.cuh must gate Pure P5 and Wide-Verify sized queues on p24d_smem_ok_");
    CHECK(moe.find("ds41::prefill_small_moe::use_whole_small_w1w3(") != std::string::npos,
          "26_moe.cuh must compute whole_small_a4 via use_whole_small_w1w3");

    // 2. ZERO P6 s_aux_ shared-expert overlap in 26_moe.cuh.
    CHECK(moe.find("p6_shared") == std::string::npos &&
          moe.find("prefill_shared_w1w3_overlap_eligible") == std::string::npos,
          "26_moe.cuh must NOT contain P6 s_aux_ shared-expert overlap");

    // 3. P1 Paired-32K W1/W3 tile clustering cleanly reverted.
    CHECK(p32k.find("paired_cluster") == std::string::npos &&
          tiled.find("paired_cluster") == std::string::npos &&
          tiled.find("emit_p43a_paired") == std::string::npos,
          "P1 paired_cluster must be cleanly reverted from 28b_prefill_paired_32k.cuh and ds41_prefill_w1w3_tiled.cuh");
}

} // namespace

int main() {
    test_pure_p5_eligibility_window();
    test_p5_partition_bijection_and_tight_bounds();
    test_source_wiring_pure_p5_no_p6_no_p1();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL: test_p5p6_small_moe_host (%d/%d checks failed)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_p5p6_small_moe_host (%d checks passed)\n", g_checks);
    return 0;
}
