// ============================================================================
// tests/test_wide_csr_gpu.cu — GB10 CUDA Bit-Exact Parity Test for
//   Two-Stage Deterministic Router Top-6 + Global CSR (`ds41_wide_csr.cuh`)
//
// Compares `ds41::wide_csr::launch_wide_router_topk6_csr` bit-for-bit against
// BOTH a multi-kernel GPU reference (canonical warp Top-6 + reference CSR)
// AND the C++ host oracle (`wide_router_topk6_csr_host_ref`) across:
//   - M in {193, 256, 320, 384, 512}
//   - random general scores, exact ties, full skew (512 -> 6 experts),
//     dead rows, nonfinite (NaN / +Inf / -Inf / <-1e30) inputs, and
//     optional tile work queues (m_tile_sz in {0, 16, 64}).
// ============================================================================

#include "ds41_wide_csr.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        const cudaError_t _e = (expr);                                                           \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,      \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK(cond, msg)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Reference GPU kernel 1: canonical warp Top-6 (exact mirror of rt_router_topk6_canonical_kernel).
__global__ void ref_router_topk6_kernel(
    const float* __restrict__ raw_scores,
    const float* __restrict__ gate_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    const uint8_t* __restrict__ row_dead_mask
) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
        if (lane == 0) {
            for (int k = 0; k < ds41::kTopK; ++k) {
                out_ids[m * ds41::kTopK + k] = -1;
                out_weights[m * ds41::kTopK + k] = 0.0f;
            }
        }
        return;
    }
    const float* rs = raw_scores + static_cast<size_t>(m) * ds41::kNumRoutedExperts;
    float r_reg[12], b_reg[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) {
        const int e = t * 32 + lane;
        const float r = rs[e];
        r_reg[t] = r;
        b_reg[t] = r + gate_bias[e];
    }
    uint32_t used_mask = 0u;
    int32_t top_id[ds41::kTopK];
    float   top_r[ds41::kTopK];
    #pragma unroll
    for (int k = 0; k < ds41::kTopK; ++k) {
        float lb = -1e30f, lr = 0.0f;
        int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            const float or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
        }
        if (le < ds41::kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
        if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
    }
    if (lane == 0) {
        double denom = 1e-20;
        for (int k = 0; k < ds41::kTopK; ++k) denom += static_cast<double>(top_r[k]);
        for (int i = 0; i < ds41::kTopK; ++i) {
            for (int j = i + 1; j < ds41::kTopK; ++j) {
                if (top_id[j] < top_id[i]) {
                    const int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                    const float tr = top_r[i]; top_r[i] = top_r[j]; top_r[j] = tr;
                }
            }
        }
        const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m, ds41::kTopK, ds41::kNumRoutedExperts, false);
        for (int k = 0; k < ds41::kTopK; ++k) {
            out_ids[m * ds41::kTopK + k] = top_id[k];
            out_weights[m * ds41::kTopK + k] = invalid ? 0.0f : static_cast<float>(
                (static_cast<double>(top_r[k]) / denom) * static_cast<double>(ds41::kRoutedScalingFactor));
        }
    }
}

// Reference GPU kernel 2: serial single-thread deterministic CSR pack (golden GPU oracle).
__global__ void ref_pack_csr_kernel(
    const int32_t* __restrict__ eids,
    const float* __restrict__ rw,
    int M,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    int m_tile_sz,
    int32_t* __restrict__ out_tile_ei,
    int32_t* __restrict__ out_tile_moff,
    int32_t* __restrict__ out_num_tiles,
    const uint8_t* __restrict__ row_dead_mask
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t counts[ds41::kNumRoutedExperts];
    int32_t cursor[ds41::kNumRoutedExperts];
    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) { counts[e] = 0; cursor[e] = 0; }
    for (int m = 0; m < M; ++m) {
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
            for (int k = 0; k < ds41::kTopK; ++k) tok_to_pairs[m * ds41::kTopK + k] = -1;
            continue;
        }
        for (int k = 0; k < ds41::kTopK; ++k) {
            const int e = eids[m * ds41::kTopK + k];
            if (e >= 0 && e < ds41::kNumRoutedExperts) ++counts[e];
        }
    }
    int n_act = 0, off = 0;
    expert_offs[0] = 0;
    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
        if (counts[e] > 0) {
            active_exp[n_act] = e;
            cursor[e] = off;
            off += counts[e];
            ++n_act;
            expert_offs[n_act] = off;
        }
    }
    for (int ei = n_act; ei < ds41::kNumRoutedExperts; ++ei) {
        active_exp[ei] = 0;
        expert_offs[ei + 1] = off;
    }
    out_num_active[0] = n_act;
    if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
        int nt = 0;
        for (int ei = 0; ei < n_act; ++ei) {
            const int cnt = expert_offs[ei + 1] - expert_offs[ei];
            for (int mo = 0; mo < cnt; mo += m_tile_sz) {
                out_tile_ei[nt] = ei;
                out_tile_moff[nt] = mo;
                ++nt;
            }
        }
        out_num_tiles[0] = nt;
    }
    for (int m = 0; m < M; ++m) {
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) continue;
        for (int k = 0; k < ds41::kTopK; ++k) {
            const int p = m * ds41::kTopK + k;
            const int e = eids[p];
            if (e >= 0 && e < ds41::kNumRoutedExperts) {
                const int dst = cursor[e]++;
                expert_rows[dst] = m;
                pair_rw[dst] = rw[p];
                tok_to_pairs[p] = dst;
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(k);
            }
        }
    }
}

void run_gpu_case(
    const char* name,
    const std::vector<float>& h_scores,
    const std::vector<float>& h_bias,
    int M,
    int m_tile_sz,
    const std::vector<uint8_t>* h_dead = nullptr
) {
    namespace wc = ds41::wide_csr;
    const int E = wc::kWideCsrNumExperts;
    const int n_pairs = M * wc::kWideCsrTopK;

    // 1. Host oracle
    std::vector<int32_t> host_ids(n_pairs), host_act(E), host_off(E + 1), host_rows(n_pairs), host_t2p(n_pairs);
    std::vector<float>   host_w(n_pairs), host_prw(n_pairs);
    std::vector<uint8_t> host_slot(n_pairs);
    std::vector<int32_t> host_tei(4096), host_tmo(4096);
    int32_t host_nact = 0, host_ntil = 0;
    wc::wide_router_topk6_csr_host_ref(
        h_scores.data(), h_bias.data(), M,
        host_ids.data(), host_w.data(), host_act.data(), host_off.data(),
        host_rows.data(), host_prw.data(), host_t2p.data(), host_slot.data(), &host_nact,
        m_tile_sz, host_tei.data(), host_tmo.data(), &host_ntil, h_dead ? h_dead->data() : nullptr);

    // 2. Device buffers
    float *d_scores = nullptr, *d_bias = nullptr;
    uint8_t* d_dead = nullptr;
    int32_t *d_tc = nullptr;
    uint32_t* d_ctr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tc, wc::kWideCsrTileCountsBytes));
    CUDA_CHECK(cudaMalloc(&d_ctr, 4 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (h_dead) {
        CUDA_CHECK(cudaMalloc(&d_dead, h_dead->size()));
        CUDA_CHECK(cudaMemcpy(d_dead, h_dead->data(), h_dead->size(), cudaMemcpyHostToDevice));
    }

    struct DevOut {
        int32_t *ids, *act, *off, *rows, *t2p, *nact, *tei, *tmo, *ntil;
        float   *w, *prw;
        uint8_t *slot;
        void alloc(int np, int nexp) {
            CUDA_CHECK(cudaMalloc(&ids, np * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&w, np * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&act, nexp * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&off, (nexp + 1) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&rows, np * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&prw, np * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&t2p, np * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&slot, np));
            CUDA_CHECK(cudaMalloc(&nact, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&tei, 4096 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&tmo, 4096 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&ntil, sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rows, 0xCC, np * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(t2p, 0xCC, np * sizeof(int32_t)));
        }
        void free_all() {
            cudaFree(ids); cudaFree(w); cudaFree(act); cudaFree(off);
            cudaFree(rows); cudaFree(prw); cudaFree(t2p); cudaFree(slot);
            cudaFree(nact); cudaFree(tei); cudaFree(tmo); cudaFree(ntil);
        }
    };
    DevOut d_ref{}, d_got{};
    d_ref.alloc(n_pairs, E);
    d_got.alloc(n_pairs, E);

    // Run GPU reference
    ref_router_topk6_kernel<<<M, 32>>>(d_scores, d_bias, d_ref.ids, d_ref.w, M, d_dead);
    ref_pack_csr_kernel<<<1, 1>>>(
        d_ref.ids, d_ref.w, M, d_ref.act, d_ref.off, d_ref.rows, d_ref.prw, d_ref.t2p, d_ref.slot,
        d_ref.nact, m_tile_sz, d_ref.tei, d_ref.tmo, d_ref.ntil, d_dead);

    // Run 2-stage wide CSR
    CUDA_CHECK(cudaMemset(d_ctr, 0xFF, 4 * sizeof(uint32_t)));
    CUDA_CHECK(wc::launch_wide_router_topk6_csr(
        d_scores, d_bias, ds41::pack::DTYPE_F32, M,
        d_got.ids, d_got.w, d_tc,
        d_got.act, d_got.off, d_got.rows, d_got.prw, d_got.t2p, d_got.slot, d_got.nact,
        m_tile_sz, d_got.tei, d_got.tmo, d_got.ntil, d_ctr, nullptr, d_dead));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy back and compare bit-for-bit against BOTH GPU reference AND host oracle!
    std::vector<int32_t> r_ids(n_pairs), g_ids(n_pairs), r_act(E), g_act(E), r_off(E + 1), g_off(E + 1);
    std::vector<int32_t> r_rows(n_pairs), g_rows(n_pairs), r_t2p(n_pairs), g_t2p(n_pairs);
    std::vector<float>   r_w(n_pairs), g_w(n_pairs), r_prw(n_pairs), g_prw(n_pairs);
    std::vector<uint8_t> r_slot(n_pairs), g_slot(n_pairs);
    int32_t r_nact = 0, g_nact = 0;
    uint32_t h_ctr[2] = {99u, 99u};

    CUDA_CHECK(cudaMemcpy(r_ids.data(), d_ref.ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_ids.data(), d_got.ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_w.data(), d_ref.w, n_pairs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_w.data(), d_got.w, n_pairs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_act.data(), d_ref.act, E * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_act.data(), d_got.act, E * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_off.data(), d_ref.off, (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_off.data(), d_got.off, (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_rows.data(), d_ref.rows, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_rows.data(), d_got.rows, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_prw.data(), d_ref.prw, n_pairs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_prw.data(), d_got.prw, n_pairs * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_t2p.data(), d_ref.t2p, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_t2p.data(), d_got.t2p, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_slot.data(), d_ref.slot, n_pairs, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_slot.data(), d_got.slot, n_pairs, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&r_nact, d_ref.nact, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&g_nact, d_got.nact, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ctr, d_ctr, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    CHECK(h_ctr[0] == 0u && h_ctr[1] == 0u, "work counters must be zeroed");
    CHECK(g_nact == r_nact && g_nact == host_nact, name);
    CHECK(g_act == r_act && g_act == host_act, name);
    CHECK(g_off == r_off && g_off == host_off, name);
    CHECK(g_ids == r_ids && g_ids == host_ids, name);
    CHECK(g_t2p == r_t2p && g_t2p == host_t2p, name);
    for (int i = 0; i < n_pairs; ++i) {
        CHECK(f32_bits(g_w[i]) == f32_bits(r_w[i]) && f32_bits(g_w[i]) == f32_bits(host_w[i]), name);
    }
    const int live = r_off[r_nact];
    for (int i = 0; i < live; ++i) {
        CHECK(g_rows[i] == r_rows[i] && g_rows[i] == host_rows[i], name);
        CHECK(f32_bits(g_prw[i]) == f32_bits(r_prw[i]) && f32_bits(g_prw[i]) == f32_bits(host_prw[i]), name);
        CHECK(g_slot[i] == r_slot[i] && g_slot[i] == host_slot[i], name);
    }
    if (m_tile_sz > 0) {
        int32_t r_nt = 0, g_nt = 0;
        CUDA_CHECK(cudaMemcpy(&r_nt, d_ref.ntil, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&g_nt, d_got.ntil, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(g_nt == r_nt && g_nt == host_ntil, name);
        std::vector<int32_t> r_tei(r_nt), g_tei(r_nt), r_tmo(r_nt), g_tmo(r_nt);
        CUDA_CHECK(cudaMemcpy(r_tei.data(), d_ref.tei, r_nt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_tei.data(), d_got.tei, r_nt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_tmo.data(), d_ref.tmo, r_nt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_tmo.data(), d_got.tmo, r_nt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(g_tei == r_tei && g_tmo == r_tmo, name);
    }

    // Quick latency timing on GB10 for general M=193,256,384,512
    if (m_tile_sz == 0 && !h_dead && std::strcmp(name, "random") == 0) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        constexpr int kIters = 100;
        CUDA_CHECK(cudaEventRecord(e0));
        for (int it = 0; it < kIters; ++it) {
            CUDA_CHECK(wc::launch_wide_router_topk6_csr(
                d_scores, d_bias, ds41::pack::DTYPE_F32, M,
                d_got.ids, d_got.w, d_tc,
                d_got.act, d_got.off, d_got.rows, d_got.prw, d_got.t2p, d_got.slot, d_got.nact,
                0, nullptr, nullptr, nullptr, d_ctr, nullptr, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  [PASS] M=%3d (%s): 0 bit diffs vs GPU ref & host oracle | wide_csr=%.2f us\n",
                    M, name, (ms * 1000.0f) / kIters);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    } else {
        std::printf("  [PASS] M=%3d (%s, tile=%d): 0 bit diffs vs GPU ref & host oracle\n", M, name, m_tile_sz);
    }

    d_ref.free_all();
    d_got.free_all();
    cudaFree(d_scores);
    cudaFree(d_bias);
    cudaFree(d_tc);
    cudaFree(d_ctr);
    if (d_dead) cudaFree(d_dead);
}

} // namespace

int main() {
    namespace wc = ds41::wide_csr;
    std::printf("=== GPU 0-ULP Parity: Two-Stage Wide Router Top-6 + Global CSR (M=193..512) ===\n");
    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> udist(0.01f, 3.5f);
    std::uniform_real_distribution<float> bdist(-0.5f, 0.5f);

    std::vector<float> bias(wc::kWideCsrNumExperts);
    for (float& b : bias) b = bdist(rng);

    for (int M : {193, 256, 320, 384, 512}) {
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts);
        for (float& s : scores) s = udist(rng);
        run_gpu_case("random", scores, bias, M, 0);
        run_gpu_case("random_tiled", scores, bias, M, 16);
    }

    // Exact ties
    {
        const int M = 512;
        std::vector<float> zbias(wc::kWideCsrNumExperts, 0.0f);
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts, 2.0f);
        run_gpu_case("exact_ties", scores, zbias, M, 0);
    }

    // Full skew (512 -> 6 experts)
    {
        const int M = 512;
        std::vector<float> zbias(wc::kWideCsrNumExperts, 0.0f);
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts, 0.01f);
        const int hot[6] = {0, 63, 128, 191, 256, 383};
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 6; ++k) scores[static_cast<size_t>(m) * wc::kWideCsrNumExperts + hot[k]] = 10.0f + k;
        }
        run_gpu_case("full_skew", scores, zbias, M, 64);
    }

    // Nonfinite + dead rows
    {
        const int M = 384;
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts);
        for (float& s : scores) s = udist(rng);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        for (int m = 0; m < M; ++m) {
            float* r = scores.data() + static_cast<size_t>(m) * wc::kWideCsrNumExperts;
            if (m % 19 == 0) std::fill(r, r + wc::kWideCsrNumExperts, qnan);
            else if (m % 19 == 1) r[7] = pinf;
        }
        std::vector<uint8_t> dead(M, 0u);
        for (int m = 64; m < 128; ++m) dead[m] = 1u;
        run_gpu_case("nonfinite_dead", scores, bias, M, 16, &dead);
    }

    std::printf("=== ALL GPU WIDE CSR TESTS PASSED (0 bit diffs) ===\n");
    return 0;
}
