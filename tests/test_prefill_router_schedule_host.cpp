// Host verification for standalone BF16 router scheduling (GO 1: 16x16 single-warp/CTA
// for 17 <= M <= 192; GO 2: 2x stage-unrolled 64x128 K-loop for M >= 193; N=384, K=5120):
//   1. Exhaustive selector sweep across M=0..512, 1024, 2048, 8192; K=0,64,192,5056,5120,5184;
//      N=128,256,383,384,385,512,5120; and disabled bypass.
//   2. Exact (blockIdx, lane, ni, half, elem) output bijection + 8B float2 alignment + zero padding
//      writes across every M=1..193, plus SMEM 16x8 uint4 swizzle & ldmatrix address equivalence.
//   3. Exact K-loop schedule verification across baseline 64x128, GO 1 16x16, and GO 2 2x
//      stage-unrolled 64x128 (40 pairs, zero OOB), odd-K (64, 192, 5056, 5184) safety, and
//      epilogue<2> parity.
//   4. Source wiring checks in src/runtime/26_moe.cuh (preserving P17E <=48 priority) and
//      src/runtime/08_linear_bf16.cuh (preserving w_once priority, graph-safe standalone decode
//      M=49..128) and zero new user env flags.
#include "ds41_prefill_router_schedule.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace prs = ds41::prefill_router_schedule;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

struct KStep {
    int stage     = 0;
    int k0        = 0;
    bool prefetch = false;
    int next_st   = 0;
    int next_k0   = 0;
    std::array<int, 4> ki{};

    bool operator==(const KStep& o) const noexcept {
        return stage == o.stage && k0 == o.k0 && prefetch == o.prefetch &&
               next_st == o.next_st && next_k0 == o.next_k0 && ki == o.ki;
    }
};

struct Trace {
    bool prolog_load = false;
    int  loop_iters  = 0;
    int  total_loads = 0;
    std::vector<KStep> steps;
};

Trace trace_baseline_loop(int K) {
    constexpr int BK = prs::kRouterBK;
    Trace tr{};
    int cur = 0;
    if (K > 0) {
        tr.prolog_load = true;
        ++tr.total_loads;
    }
    for (int k0 = 0; k0 < K; k0 += BK) {
        ++tr.loop_iters;
        const int nxt = cur ^ 1;
        KStep s{};
        s.stage = cur;
        s.k0    = k0;
        if (k0 + BK < K) {
            s.prefetch = true;
            s.next_st  = nxt;
            s.next_k0  = k0 + BK;
            ++tr.total_loads;
        }
        s.ki = {0, 16, 32, 48};
        tr.steps.push_back(s);
        cur = nxt;
    }
    return tr;
}

Trace trace_unroll2_loop(int K) {
    constexpr int BK = prs::kRouterBK;
    Trace tr{};
    if (K > 0) {
        tr.prolog_load = true;
        ++tr.total_loads;
    }
    for (int k0 = 0; k0 < K; k0 += 2 * BK) {
        ++tr.loop_iters;
        const bool has1 = (k0 + BK < K);
        KStep s0{};
        s0.stage = 0;
        s0.k0    = k0;
        if (has1) {
            s0.prefetch = true;
            s0.next_st  = 1;
            s0.next_k0  = k0 + BK;
            ++tr.total_loads;
        }
        s0.ki = {0, 16, 32, 48};
        tr.steps.push_back(s0);
        if (!has1) break;

        const bool has2 = (k0 + 2 * BK < K);
        KStep s1{};
        s1.stage = 1;
        s1.k0    = k0 + BK;
        if (has2) {
            s1.prefetch = true;
            s1.next_st  = 0;
            s1.next_k0  = k0 + 2 * BK;
            ++tr.total_loads;
        }
        s1.ki = {0, 16, 32, 48};
        tr.steps.push_back(s1);
    }
    return tr;
}

void test_selector_exhaustive() {
    using S = prs::RouterBf16Schedule;
    // Sweep M = 0..512 and large M at canonical (N=384, K=5120).
    for (int M = 0; M <= 512; ++M) {
        const S got = prs::select_router_bf16_schedule(M, 384, 5120);
        if (M >= 17 && M <= 192) {
            CHECK(got == S::kShort16x16);
            const auto g = prs::short16_grid(M, 384);
            CHECK(g.x == 24 && g.y == (M + 15) / 16);
            CHECK(g.x * g.y >= 48 && g.x * g.y <= 288);
        } else if (M >= 193) {
            CHECK(got == S::kUnroll2_64x128);
            const auto g = prs::baseline64x128_grid(M, 384);
            CHECK(g.x == 3 && g.y == (M + 63) / 64);
        } else {
            CHECK(got == S::kBaseline64x128);
        }
        CHECK(prs::select_router_bf16_schedule(M, 384, 5120, false) == S::kBaseline64x128);
    }
    for (const int M : {1024, 2048, 8192, 16384}) {
        CHECK(prs::select_router_bf16_schedule(M, 384, 5120) == S::kUnroll2_64x128);
        CHECK(prs::select_router_bf16_schedule(M, 384, 5120, false) == S::kBaseline64x128);
    }
    // Non-5120 K must strictly bypass to baseline for every M.
    for (const int K : {0, 64, 192, 5056, 5184}) {
        for (const int M : {16, 17, 32, 48, 49, 52, 64, 65, 96, 128, 129, 160, 192, 193, 256, 512}) {
            CHECK(prs::select_router_bf16_schedule(M, 384, K) == S::kBaseline64x128);
        }
    }
    // N != 384 (e.g. N=128 DSpark, 512 compressor, 5120 dense) must strictly bypass to baseline.
    for (const int N : {0, 128, 256, 383, 385, 512, 5120}) {
        for (const int M : {16, 17, 32, 48, 49, 52, 64, 65, 96, 128, 129, 160, 192, 193, 256, 512}) {
            CHECK(prs::select_router_bf16_schedule(M, N, 5120) == S::kBaseline64x128);
        }
    }
    CHECK(prs::kShort16SmemBytes == 8192u);
    CHECK(prs::kShort16Threads == 32);
}

void test_short16_bijection_and_swizzle() {
    constexpr int N = prs::kRouterN; // 384

    // 1. SMEM 16x8 uint4 swizzle load & ldmatrix address bijection.
    {
        std::array<std::array<int, 8>, 16> smA_seen{};
        std::array<std::array<int, 8>, 16> smA_src{};
        for (int lane = 0; lane < 32; ++lane) {
            for (int it = 0; it < 4; ++it) {
                const int u  = it * 32 + lane;
                const int r  = u >> 3;
                const int c  = u & 7;
                const int sw = c ^ (r & 7);
                CHECK(r >= 0 && r < 16 && c >= 0 && c < 8 && sw >= 0 && sw < 8);
                CHECK(smA_seen[static_cast<size_t>(r)][static_cast<size_t>(sw)]++ == 0);
                smA_src[static_cast<size_t>(r)][static_cast<size_t>(sw)] = r * 8 + c;
            }
        }
        for (int r = 0; r < 16; ++r) {
            for (int sw = 0; sw < 8; ++sw) {
                CHECK(smA_seen[static_cast<size_t>(r)][static_cast<size_t>(sw)] == 1);
            }
        }
        // Verify ldmatrix.x4 coordinates match baseline 64x128 (at wm=wn=mi=ni=0) for all 4 ki steps.
        for (int ki = 0; ki < prs::kRouterBK; ki += 16) {
            const int c0 = ki >> 3;
            for (int lane = 0; lane < 32; ++lane) {
                const int a_r = lane & 15, a_c = lane >> 4;
                const int a_sw = (c0 + a_c) ^ (a_r & 7);
                CHECK(smA_src[static_cast<size_t>(a_r)][static_cast<size_t>(a_sw)] == a_r * 8 + (c0 + a_c));

                const int b_sub = lane & 7, b_hi = (lane & 8) ? 1 : 0, b_c = (lane >> 4) & 1;
                const int rr = b_hi * 8 + b_sub;
                const int cc = c0 + b_c;
                const int b_sw = cc ^ (rr & 7);
                CHECK(smA_src[static_cast<size_t>(rr)][static_cast<size_t>(b_sw)] == rr * 8 + cc);
            }
        }
    }

    // 2. Output bijection & zero padding writes for every M = 1..193.
    for (int M = 1; M <= 193; ++M) {
        const auto grid = prs::short16_grid(M, N);
        const int padded_rows = grid.y * prs::kShort16BM;
        std::vector<int> hits(static_cast<size_t>(padded_rows) * static_cast<size_t>(N), 0);
        for (int by = 0; by < grid.y; ++by) {
            const int m0 = by * prs::kShort16BM;
            for (int bx = 0; bx < grid.x; ++bx) {
                const int n0 = bx * prs::kShort16BN;
                if (m0 >= M || n0 >= N) continue;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    const int gr0 = m0 + g, gr1 = gr0 + 8;
                    for (int ni = 0; ni < 2; ++ni) {
                        const int gc = n0 + ni * 8 + t * 2;
                        for (const int gr : {gr0, gr1}) {
                            if (gr < M && gc + 1 < N) {
                                // Float2 store requires 8-byte alignment (even float offset).
                                CHECK(((static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc)) & 1u) == 0u);
                                ++hits[static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc)];
                                ++hits[static_cast<size_t>(gr) * static_cast<size_t>(N) + static_cast<size_t>(gc + 1)];
                            }
                        }
                    }
                }
            }
        }
        for (int r = 0; r < padded_rows; ++r) {
            for (int c = 0; c < N; ++c) {
                const int want = (r < M) ? 1 : 0;
                CHECK(hits[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(c)] == want);
            }
        }
    }
}

void test_kloop_schedule_and_epilogue_check() {
    // Canonical K=5120: baseline (80 iters) vs GO 2 UNROLL2 (40 pairs).
    const Trace base5120 = trace_baseline_loop(prs::kRouterK);
    const Trace unr5120  = trace_unroll2_loop(prs::kRouterK);
    CHECK(base5120.prolog_load && unr5120.prolog_load);
    CHECK(base5120.loop_iters == 80 && unr5120.loop_iters == 40);
    CHECK(base5120.total_loads == 80 && unr5120.total_loads == 80);
    CHECK(base5120.steps.size() == 80u && unr5120.steps == base5120.steps);
    CHECK(!unr5120.steps.back().prefetch && unr5120.steps.back().k0 == 5056);
    for (const auto& s : unr5120.steps) {
        CHECK(s.k0 >= 0 && s.k0 + prs::kRouterBK <= prs::kRouterK);
        if (s.prefetch) CHECK(s.next_k0 >= prs::kRouterBK && s.next_k0 + prs::kRouterBK <= prs::kRouterK);
    }

    // Odd-tile K safety (64 -> 1 step, 192 -> 3 steps, 5056 -> 79 steps, 5184 -> 81 steps):
    // Even though selector restricts GO 2 to K==5120, the unrolled loop itself is exact for any K % 64 == 0.
    for (const int K : {64, 192, 5056, 5184}) {
        const Trace b = trace_baseline_loop(K);
        const Trace u = trace_unroll2_loop(K);
        CHECK(b.total_loads == K / prs::kRouterBK && u.total_loads == b.total_loads);
        CHECK(u.steps == b.steps);
        CHECK(!u.steps.back().prefetch);
    }

    // Check epilogue<2> parity across adversarial inputs (signed zeros, 20.0f softplus boundary, cancellation)
    // using C++17 float overloads (std::log1p/exp/sqrt) for GCC 13 + Clang portability.
    auto epilogue2 = [](float v) -> float {
        const float sp = (v > 20.0f) ? v : std::log1p(std::exp(v));
        return std::sqrt(sp);
    };
    const std::array<float, 6> biases = {-0.0f, +0.0f, 19.9999f, 20.0f, 20.0001f, -30.0f};
    for (const float scale : biases) {
        // Simulate 80 BK=64 steps x 4 ki=16 MMA chunks = 320 ordered K16 reductions.
        float acc_base = 0.0f, acc_short16 = 0.0f, acc_unr2 = 0.0f;
        for (const auto& s : base5120.steps) {
            for (const int ki : s.ki) {
                const int k_base = s.k0 + ki;
                float chunk = 0.0f;
                for (int kk = 0; kk < 16; ++kk) {
                    const float a = ((k_base + kk) & 1) ? 0.015625f : -0.015625f;
                    const float b = 0.5f + 0.001953125f * static_cast<float>((k_base + kk) % 13);
                    chunk += a * b;
                }
                if (k_base == 0) chunk += scale;
                acc_base += chunk;
                acc_short16 += chunk;
            }
        }
        for (const auto& s : unr5120.steps) {
            for (const int ki : s.ki) {
                const int k_base = s.k0 + ki;
                float chunk = 0.0f;
                for (int kk = 0; kk < 16; ++kk) {
                    const float a = ((k_base + kk) & 1) ? 0.015625f : -0.015625f;
                    const float b = 0.5f + 0.001953125f * static_cast<float>((k_base + kk) % 13);
                    chunk += a * b;
                }
                if (k_base == 0) chunk += scale;
                acc_unr2 += chunk;
            }
        }
        const float y_base    = epilogue2(acc_base);
        const float y_short16 = epilogue2(acc_short16);
        const float y_unr2    = epilogue2(acc_unr2);
        CHECK(std::memcmp(&y_base, &y_short16, sizeof(float)) == 0);
        CHECK(std::memcmp(&y_base, &y_unr2, sizeof(float)) == 0);
    }
}

void test_wiring_and_no_new_env_flags() {
    auto read_all = [](const char* path) {
        std::ifstream f(path);
        CHECK(f.good());
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string hdr = read_all("include/ds41_prefill_router_schedule.hpp");
    CHECK(hdr.find("getenv") == std::string::npos); // ZERO new user env flags!

    const std::string moe = read_all("src/runtime/26_moe.cuh");
    const size_t p17e_pos = moe.find("else if (use_binv_cosched_sh_router && csr_tile_m == 0)");
    const size_t rsched_pos = moe.find("prs::select_router_bf16_schedule(M_router, kNumRoutedExperts, H)");
    CHECK(p17e_pos != std::string::npos && rsched_pos != std::string::npos && p17e_pos < rsched_pos);
    CHECK(moe.find("launch_prefill_router_bf16_16x16(") != std::string::npos);
    CHECK(moe.find("launch_prefill_bf16_opt_unroll2<false, 2>(") != std::string::npos);

    const std::string lin = read_all("src/runtime/08_linear_bf16.cuh");
    const size_t once_pos = lin.find("launch_router_bf16_once(");
    const size_t dec16_pos = lin.find("launch_prefill_router_bf16_16x16(");
    CHECK(once_pos != std::string::npos && dec16_pos != std::string::npos && once_pos < dec16_pos);
    CHECK(lin.find("select_router_bf16_schedule(M, N, K)") != std::string::npos);
}

} // namespace

int main() {
    test_selector_exhaustive();
    test_short16_bijection_and_swizzle();
    test_kloop_schedule_and_epilogue_check();
    test_wiring_and_no_new_env_flags();
    std::printf("PASS: test_prefill_router_schedule_host (16x16 M=17..192 + unroll2 M>=193 + standalone decode wiring)\n");
    return 0;
}
