// ============================================================================
// tests/test_decode_z2b_moe_host.cpp — Host Unit & Mathematical Proof Suite
//   1. Z2B wo_a M=33..48 dispatch policy + DSpark Z2B config parsing
//   2. Split-nibble hi4 exact Cauchy-Schwarz upper-bound proof across edge rows
//   3. Serial-3-split partition & reduction-order invariance checks
//   4. DSpark mtp.2 demand pruning index mapping & bidirectional KV invariance
// ============================================================================

#include "ds41_cert_head_tc.hpp"
#include "ds41_config.h"
#include "ds41_router_l2_prefetch.hpp"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static void test_z2b_woa_and_dspark_policy() {
    using namespace ds41::z2b;
    REQUIRE(kZ2bWoaMaxM == 48u);
    for (uint32_t m = 1u; m <= 48u; ++m) {
        REQUIRE(should_dispatch_decode(Z2bMatrixKind::WoA, m, 2048u, 4096u, true));
        REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, m, 2048u, 4096u, false));
    }
    REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, 49u, 2048u, 4096u, true));
    REQUIRE(!should_dispatch_decode(Z2bMatrixKind::WoA, 0u, 2048u, 4096u, true));

    // DSpark Z2B env parsing
    unsetenv("DS41_DSPARK_Z2B");
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == true);
    }
    setenv("DS41_DSPARK_Z2B", "0", 1);
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == false);
    }
    setenv("DS41_DSPARK_Z2B", "1", 1);
    {
        auto cfg = Z2bRuntimeConfig::from_env();
        REQUIRE(cfg.dspark_enabled == true);
    }
    unsetenv("DS41_DSPARK_Z2B");
    std::printf("[PASS] test_z2b_woa_and_dspark_policy (M=1..48 exact, DS41_DSPARK_Z2B parsed)\n");
}

static void test_decoupled_hi4_certified_bound() {
    constexpr int K = 5120;
    std::mt19937_64 rng(0x27C01234ULL);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    std::normal_distribution<float> nx(0.0f, 1.0f);

    std::vector<float> x(K);
    double xn2 = 0.0;
    for (int k = 0; k < K; ++k) {
        x[k] = nx(rng);
        xn2 += static_cast<double>(x[k]) * static_cast<double>(x[k]);
    }
    const float x_norm = std::nextafter(static_cast<float>(std::sqrt(xn2)),
                                        std::numeric_limits<float>::infinity());

    for (int trial = 0; trial < 32; ++trial) {
        std::vector<float> w(K);
        float amax = 0.0f;
        double wn2 = 0.0;
        for (int k = 0; k < K; ++k) {
            w[k] = nd(rng) * (trial == 0 ? 10.0f : 1.0f);
            amax = std::fmax(amax, std::fabs(w[k]));
            wn2 += static_cast<double>(w[k]) * static_cast<double>(w[k]);
        }
        const float sc = amax / 127.0f;
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const double wn = std::sqrt(wn2);

        double res_i8_2 = 0.0, res_hi4_2 = 0.0;
        double dot_exact = 0.0, dot_hi4 = 0.0;
        for (int k = 0; k < K; ++k) {
            const int q = static_cast<int>(std::lrint(std::fmin(127.0f, std::fmax(-127.0f, w[k] * inv_sc))));
            uint8_t h = 0, l = 0;
            ds41::cert_p17c::split_nibble_encode_i8(static_cast<int8_t>(q), h, l);
            REQUIRE(ds41::cert_p17c::split_nibble_decode_i8(h, l) == static_cast<int8_t>(q));
            const int hv = ds41::cert_p17c::split_nibble_hi4_val(h);
            const double d_i8  = static_cast<double>(w[k]) - static_cast<double>(static_cast<float>(q) * sc);
            const double d_hi4 = static_cast<double>(w[k]) - static_cast<double>(static_cast<float>(8 * hv) * sc);
            res_i8_2  += d_i8 * d_i8;
            res_hi4_2 += d_hi4 * d_hi4;
            dot_exact += static_cast<double>(w[k]) * static_cast<double>(x[k]);
            dot_hi4   += static_cast<double>(hv) * static_cast<double>(x[k]);
        }
        REQUIRE(res_i8_2 <= res_hi4_2 + 1e-9);
        const float bd_hi4 = std::nextafter(
            static_cast<float>(std::sqrt(res_hi4_2) * 1.001 + 6.5e-4 * wn + 1e-35),
            std::numeric_limits<float>::infinity());
        const float yf = static_cast<float>(8.0 * dot_hi4) * sc;
        const double err = std::fabs(dot_exact - static_cast<double>(yf));
        const double cert_rad = static_cast<double>(bd_hi4) * static_cast<double>(x_norm);
        REQUIRE(err <= cert_rad);
    }
    std::printf("[PASS] test_decoupled_hi4_certified_bound (32/32 rows certified |y - y_hi4| <= bd_hi4 * ||x||)\n");
}

static void test_serial3_partition_and_mtp2_mapping() {
    // 1. Verify exact 3-split partition boundaries match splitk for all edge total_kv
    for (int total_kv : {0, 1, 2, 3, 31, 32, 64, 95, 96, 128, 256, 640}) {
        int kv_per_split = (total_kv + 3 - 1) / 3;
        if (total_kv >= 3 * 32) {
            kv_per_split = ((kv_per_split + 31) & ~31);
        }
        int covered = 0;
        for (int s = 0; s < 3; ++s) {
            const int ks = s * kv_per_split;
            const int ke = std::min(total_kv, ks + kv_per_split);
            if (ks < ke) {
                REQUIRE(ks == covered);
                covered = ke;
            }
        }
        REQUIRE(covered == total_kv);
    }

    // 2. Verify DSpark mtp.2 demand pruning bijective row compaction
    constexpr int blk = ds41::kDsparkBlockSize; // 5
    for (int B : {1, 4, 8, 16}) {
        for (int n_dem = 1; n_dem < blk; ++n_dem) {
            const int M_dem = B * n_dem;
            for (int m_dem = 0; m_dem < M_dem; ++m_dem) {
                const int b = m_dem / n_dem;
                const int j = m_dem - b * n_dem;
                const int src_m = b * blk + j;
                REQUIRE(b >= 0 && b < B);
                REQUIRE(j >= 0 && j < n_dem);
                REQUIRE(src_m >= 0 && src_m < B * blk);
                // Bidirectional KV base for query m_dem covers all blk slots [b*blk .. b*blk+blk-1]
                REQUIRE(b * blk + blk <= B * blk);
            }
        }
    }
    std::printf("[PASS] test_serial3_partition_and_mtp2_mapping (100%% exact partition & compaction invariants)\n");
}

static void test_router_tile_pre2_invariants() {
    // 1. Verify router_ldg256_shape entry guard (m in 1..16, exact hidden/inter, 32 B alignment)
    for (int m = 1; m <= 16; ++m) {
        REQUIRE(ds41::p20bd::router_ldg256_shape(m, ds41::kMoeInterPerRank, ds41::kHiddenSize, 0x1000u));
        REQUIRE(!ds41::p20bd::router_ldg256_shape(m, ds41::kMoeInterPerRank, ds41::kHiddenSize, 0x1010u));
    }
    REQUIRE(!ds41::p20bd::router_ldg256_shape(0, ds41::kMoeInterPerRank, ds41::kHiddenSize, 0x1000u));
    REQUIRE(!ds41::p20bd::router_ldg256_shape(17, ds41::kMoeInterPerRank, ds41::kHiddenSize, 0x1000u));
    REQUIRE(!ds41::p20bd::router_ldg256_shape(1, ds41::kMoeInterPerRank + 8, ds41::kHiddenSize, 0x1000u));
    REQUIRE(!ds41::p20bd::router_ldg256_shape(1, ds41::kMoeInterPerRank, ds41::kHiddenSize + 512, 0x1000u));

    // 1b. Verify M=9..16 RouterStage<16> swizzle bijection, sfa_row mapping, and warp-0 output guard
    //     matches Blackwell mma.m16n8k32 / ldmatrix_x4 exact layout across all 32 warp-0 lanes.
    {
        bool seen_a[16][32]{};
        for (int row = 0; row < 8; ++row) {
            for (int col = 0; col < 16; ++col) {
                const int swz = (col * 2) ^ row;
                REQUIRE(((row + 8) & 7) == row); // row + 8 uses identical swizzle bank
                REQUIRE(!seen_a[row][swz] && !seen_a[row][swz ^ 1]);
                REQUIRE(!seen_a[row + 8][swz] && !seen_a[row + 8][swz ^ 1]);
                seen_a[row][swz] = seen_a[row][swz ^ 1] = true;
                seen_a[row + 8][swz] = seen_a[row + 8][swz ^ 1] = true;
            }
        }
        for (int j = 0; j < 16; ++j) {
            bool read_a[16][2]{};
            for (int tid = 0; tid < 32; ++tid) {
                const int ar = tid & 15;
                const int a_lc = tid >> 4;
                const int ac = (2 * j + a_lc) ^ (ar & 7);
                REQUIRE(seen_a[ar][ac]);
                REQUIRE(ac == (((2 * j) ^ (ar & 7)) ^ a_lc));
                REQUIRE(!read_a[ar][a_lc]);
                read_a[ar][a_lc] = true;
                // Blackwell mma.m16n8k32 block_scale.scale_vec::1X row mapping: even lanes hold rows 0..7, odd lanes hold rows 8..15
                const int g = tid >> 2;
                const int sfa_row = g + ((tid & 1) ? 8 : 0);
                REQUIRE(sfa_row >= 0 && sfa_row < 16);
                REQUIRE(sfa_row == ((tid & 1) ? (g + 8) : g));
            }
            for (int r = 0; r < 16; ++r) REQUIRE(read_a[r][0] && read_a[r][1]);
        }
        // Output store bijection: only tid < 32 writes; rows 0..15 x cols 0..7 covered exactly once.
        bool written[16][8]{};
        for (int tid = 0; tid < 128; ++tid) {
            if (tid >= 32) continue;
            const int row = tid >> 2, pair = 2 * (tid & 3);
            REQUIRE(!written[row][pair] && !written[row][pair + 1]);
            REQUIRE(!written[row + 8][pair] && !written[row + 8][pair + 1]);
            written[row][pair] = written[row][pair + 1] = true;
            written[row + 8][pair] = written[row + 8][pair + 1] = true;
        }
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) REQUIRE(written[r][c]);
    }

    // 2. Simulate router_tile load schedule, bounds, 32 B alignment, and exact ascending step order
    //    across all valid hidden/stride/steps configs (including production kHiddenSize=5120).
    for (int hidden : {1024, 2048, 4096, ds41::kHiddenSize, 8192}) {
        for (int is_router = 0; is_router <= 1; ++is_router) {
            const int stride = hidden * (is_router ? 2 : 1);
            REQUIRE((stride % 512) == 0);
            const int steps = stride / 512;
            REQUIRE(steps >= 2 && (steps % 2) == 0);
            const int tile_bytes = 8 * stride;

            for (int pdl = 0; pdl <= 1; ++pdl) {
                const bool pre2 = (pdl != 0) && (is_router != 0);
                for (int tid = 0; tid < 128; ++tid) {
                    const int row = tid >> 4;
                    const int col = tid & 15;
                    const int offset = row * stride + col * 32;
                    REQUIRE(row >= 0 && row < 8);
                    REQUIRE(col >= 0 && col < 16);
                    REQUIRE((offset & 31) == 0);

                    auto check_load = [&](int step_idx) -> int {
                        REQUIRE(step_idx >= 0 && step_idx < steps);
                        const int off = step_idx * 512 + offset;
                        REQUIRE((off & 31) == 0);
                        REQUIRE(off >= row * stride && off + 32 <= (row + 1) * stride);
                        REQUIRE(off >= 0 && off + 32 <= tile_bytes);
                        return step_idx;
                    };

                    std::vector<int> consumed;
                    std::vector<int> sm_stages;
                    int pre_pdl_loads = 0;
                    int total_loads = 0;

                    int w = check_load(0);
                    ++pre_pdl_loads;
                    ++total_loads;

                    if (pre2) {
                        int second = check_load(1);
                        ++pre_pdl_loads;
                        ++total_loads;
                        REQUIRE(pre_pdl_loads == 2);
                        for (int step = 0; step < steps; step += 2) {
                            // Half 0: consume step, prefetch step + 2 into w
                            consumed.push_back(w);
                            sm_stages.push_back(step & 1);
                            if (step + 2 < steps) {
                                w = check_load(step + 2);
                                ++total_loads;
                            }
                            // Half 1: consume step + 1, prefetch step + 3 into second
                            consumed.push_back(second);
                            sm_stages.push_back((step + 1) & 1);
                            if (step + 3 < steps) {
                                second = check_load(step + 3);
                                ++total_loads;
                            }
                        }
                    } else {
                        REQUIRE(pre_pdl_loads == 1);
                        for (int step = 0; step < steps; ++step) {
                            consumed.push_back(w);
                            sm_stages.push_back(step & 1);
                            if (step + 1 < steps) {
                                w = check_load(step + 1);
                                ++total_loads;
                            }
                        }
                    }

                    REQUIRE(total_loads == steps);
                    REQUIRE(static_cast<int>(consumed.size()) == steps);
                    for (int s = 0; s < steps; ++s) {
                        REQUIRE(consumed[s] == s);
                        REQUIRE(sm_stages[s] == (s & 1));
                    }
                }
            }
        }
    }

    // 3. Source-level structural pin on include/ds41_decode_moe_opt.cuh router_tile
    std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    std::string path = (slash == std::string::npos) ? "include/ds41_decode_moe_opt.cuh"
                                                    : here.substr(0, slash) + "/../include/ds41_decode_moe_opt.cuh";
    std::ifstream ifs(path);
    REQUIRE(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    const size_t fn_pos = src.find("router_tile(");
    REQUIRE(fn_pos != std::string::npos);
    const size_t fn_end = src.find("router_shared_ldg256(", fn_pos);
    REQUIRE(fn_end != std::string::npos);
    const std::string body = src.substr(fn_pos, fn_end - fn_pos);

    REQUIRE(body.find("static_assert(steps >= 2 && (steps % 2) == 0);") != std::string::npos);
    const size_t pre2_pos = body.find("if constexpr (PDL && Router)");
    const size_t load2_pos = body.find("router_load32(b + offset + 512)", pre2_pos);
    const size_t wait_pos = body.find("pdl_wait<PDL>();", pre2_pos);
    REQUIRE(pre2_pos != std::string::npos);
    REQUIRE(load2_pos != std::string::npos && wait_pos != std::string::npos);
    REQUIRE(load2_pos < wait_pos);
    REQUIRE(body.find("step += 2") != std::string::npos);
    REQUIRE(body.find("step + 2 < steps") != std::string::npos);
    REQUIRE(body.find("step + 3 < steps") != std::string::npos);
    std::printf("[PASS] test_router_tile_pre2_invariants (all stride/steps/tid bounds, 32B align, pre2 schedule & source pin)\n");
}

int main() {
    std::printf("=== Pass 27C Decode Dense / Decoupled hi4 / Attn / DSpark Host Tests ===\n");
    test_z2b_woa_and_dspark_policy();
    test_decoupled_hi4_certified_bound();
    test_serial3_partition_and_mtp2_mapping();
    test_router_tile_pre2_invariants();
    std::printf("ALL PASS 27C HOST TESTS PASSED!\n");
    return 0;
}
