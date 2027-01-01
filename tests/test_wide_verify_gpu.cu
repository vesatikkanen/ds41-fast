// tests/test_wide_verify_gpu.cu — Standalone GB10 GPU verification for Stage A2/A3 wide
// speculative verification transaction kernels (staged SWA, read-only 2:1 carry pairing,
// staged even capture, deferred carry commit, and dense LM-head strip merge).
#include "ds41_config.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_wide_verify.hpp"
#include "ds41_wide_verify_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace ds41::wide_verify;
using ds41::kHeadDim;
using ds41::kSwaWindow;

int g_fail = 0;
int g_checks = 0;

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

#define CUDA_OK(call)                                                                           \
    do {                                                                                        \
        cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,              \
                         #call, cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static inline uint16_t encode_unique_bf16(int layer, int pos, int d) noexcept {
    // Deterministic unique non-NaN BF16 pattern per (layer, pos, d).
    const uint32_t h = (static_cast<uint32_t>(layer + 1) * 2654435761u) ^
                       (static_cast<uint32_t>(pos + 17) * 2246822519u) ^
                       (static_cast<uint32_t>(d + 3) * 3266489917u);
    // Keep exponent in [0x38..0x47] so every value is finite and distinct.
    const uint16_t exp  = static_cast<uint16_t>(0x38u + ((h >> 7) & 0x0Fu));
    const uint16_t mant = static_cast<uint16_t>(h & 0x7Fu);
    const uint16_t sign = static_cast<uint16_t>((h >> 15) & 1u);
    return static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
}

static inline float unique_f32(int tag, int pos, int d) noexcept {
    const uint32_t h = (static_cast<uint32_t>(tag + 7) * 2654435761u) ^
                       (static_cast<uint32_t>(pos + 31) * 2246822519u) ^
                       (static_cast<uint32_t>(d + 11) * 3266489917u);
    return static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) * (1.0f / 8192.0f);
}

static inline uint16_t f32_to_bf16_bits(float v) noexcept {
    __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

static inline int32_t bf16_ordered_key(uint16_t bits) noexcept {
    return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu)
                            : static_cast<int32_t>(bits);
}

static inline int32_t bf16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    const int32_t d = bf16_ordered_key(a) - bf16_ordered_key(b);
    return (d < 0) ? -d : d;
}

// Mirror of production rt_csa2_pool_2to1_kernel (src/runtime/09_engram_csa2_kv.cuh)
// used to assert 0-ULP bit-exact GPU parity against rt_csa2_pool_2to1_readonly_kernel.
__global__ void ref_csa2_pool_2to1_prod_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ cscore,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ pair_even_m,
    const float* __restrict__ carry_ckv,
    const float* __restrict__ carry_cscore,
    int32_t* __restrict__ carry_pos,
    __nv_bfloat16* __restrict__ latent_out,
    int M, int src_idx, int wgate_rows
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;
    const int pos = positions[m];
    if ((pos & 1) == 0) return;
    const int slot = slot_ids[m];
    const int em   = pair_even_m[m];
    const int sc_d = (wgate_rows == 1) ? 0 : d;
    float v0, s0;
    if (em >= 0) {
        v0 = ckv[static_cast<size_t>(em) * kHeadDim + d];
        s0 = cscore[static_cast<size_t>(em) * wgate_rows + sc_d];
    } else {
        const size_t cbase = (static_cast<size_t>(slot) * 3 + src_idx) * kHeadDim;
        v0 = carry_ckv[cbase + d];
        s0 = carry_cscore[cbase + sc_d];
    }
    const float v1 = ckv[static_cast<size_t>(m) * kHeadDim + d];
    const float s1 = cscore[static_cast<size_t>(m) * wgate_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    latent_out[static_cast<size_t>(m) * kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
    if (d == 0 && em < 0) {
        carry_pos[slot * 3 + src_idx] = -1;
    }
}

// ============================================================================
// 1. Staged SWA commit test across all boundary n, base, and keep values
// ============================================================================

void test_gpu_staged_swa() {
    constexpr int kLayers   = ds41::kNumLayers; // 40
    constexpr int kSlots    = 4;                // slot 0 & 2 are untouched canaries; slot 1 is target
    constexpr int kRowCap   = 512;
    constexpr int kTargetSl = 1;
    constexpr uint16_t kCanary = 0x3F80u;       // 1.0 in BF16

    const size_t stage_elems = static_cast<size_t>(kLayers) * kRowCap * kHeadDim;
    const size_t ring_elems  = static_cast<size_t>(kSlots) * kLayers * kSwaWindow * kHeadDim;

    __nv_bfloat16* d_stage = nullptr;
    __nv_bfloat16* d_ring  = nullptr;
    WideRun*       d_runs  = nullptr;
    CUDA_OK(cudaMalloc(&d_stage, stage_elems * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_ring,  ring_elems  * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_runs,  sizeof(WideRun)));

    std::vector<uint16_t> h_stage(stage_elems);
    std::vector<uint16_t> h_init_ring(ring_elems, kCanary);
    std::vector<uint16_t> h_gpu_ring(ring_elems);
    std::vector<uint16_t> h_ref_ring(ring_elems);

    const int ns[]    = {15, 16, 17, 127, 128, 129, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512};
    const int bases[] = {0, 1, 63, 64, 127, 128, 129, 256, 257};

    for (int base : bases) {
        // Initialize committed prefix in slot 1; slots 0, 2, 3 remain kCanary.
        std::fill(h_init_ring.begin(), h_init_ring.end(), kCanary);
        for (int L = 0; L < kLayers; ++L) {
            for (int p = 0; p < base; ++p) {
                const size_t off = (((static_cast<size_t>(kTargetSl) * kLayers + L) * kSwaWindow) +
                                    static_cast<size_t>(p & 127)) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    h_init_ring[off + d] = encode_unique_bf16(L, p, d);
                }
            }
            for (int j = 0; j < kRowCap; ++j) {
                const size_t soff = (static_cast<size_t>(L) * kRowCap + j) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    h_stage[soff + d] = encode_unique_bf16(L, base + j, d);
                }
            }
        }
        CUDA_OK(cudaMemcpy(d_stage, h_stage.data(), stage_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));

        for (int n : ns) {
            std::vector<int> keeps = {0, 1, 2, 15, 16, 17, 63, 64, 127, 128, 129, 255, 256, 257, n - 2, n - 1, n};
            std::sort(keeps.begin(), keeps.end());
            keeps.erase(std::unique(keeps.begin(), keeps.end()), keeps.end());
            for (int keep : keeps) {
                if (keep < 0 || keep > n) continue;
                CUDA_OK(cudaMemcpy(d_ring, h_init_ring.data(), ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                WideRun run{kTargetSl, base, 0, n, 0, keep};
                CUDA_OK(cudaMemcpy(d_runs, &run, sizeof(WideRun), cudaMemcpyHostToDevice));

                ds41::runtime::rt_wide_swa_commit_kernel<<<dim3(kSwaWindow, kLayers, 1), 256>>>(
                    d_stage, d_runs, d_ring, kLayers, kRowCap, 1);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaDeviceSynchronize());
                CUDA_OK(cudaMemcpy(h_gpu_ring.data(), d_ring, ring_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                // Serial 1-by-1 ring reference.
                h_ref_ring = h_init_ring;
                for (int L = 0; L < kLayers; ++L) {
                    for (int j = 0; j < keep; ++j) {
                        const size_t dst = (((static_cast<size_t>(kTargetSl) * kLayers + L) * kSwaWindow) +
                                            static_cast<size_t>((base + j) & 127)) * kHeadDim;
                        const size_t src = (static_cast<size_t>(L) * kRowCap + j) * kHeadDim;
                        std::memcpy(&h_ref_ring[dst], &h_stage[src], kHeadDim * sizeof(uint16_t));
                    }
                }
                CHECK(std::memcmp(h_gpu_ring.data(), h_ref_ring.data(), ring_elems * sizeof(uint16_t)) == 0,
                      "GPU SWA mismatch base=%d n=%d keep=%d", base, n, keep);
            }
        }
    }

    CUDA_OK(cudaFree(d_stage));
    CUDA_OK(cudaFree(d_ring));
    CUDA_OK(cudaFree(d_runs));
}

// ============================================================================
// 2. Read-only 2:1 carry pairing + staged even capture + deferred carry commit
//    (both scalar gate wgate_rows=1 and vector gate wgate_rows=512)
// ============================================================================

void test_gpu_carry_transaction() {
    constexpr int kSlots   = 3;
    constexpr int kTarget  = 1;
    constexpr int kRowCap  = 512;
    constexpr int kEvenCap = 257;

    float*         d_ckv          = nullptr;
    float*         d_cscore       = nullptr;
    int32_t*       d_slots        = nullptr;
    int32_t*       d_pos          = nullptr;
    int32_t*       d_pair_even    = nullptr;
    int32_t*       d_row_run_idx  = nullptr;
    WideRun*       d_runs         = nullptr;
    float*         d_live_ckv     = nullptr;
    float*         d_live_cscore  = nullptr;
    int32_t*       d_live_pos     = nullptr;
    float*         d_stage_ckv    = nullptr;
    float*         d_stage_cscore = nullptr;
    __nv_bfloat16* d_latent_out   = nullptr;
    __nv_bfloat16* d_ref_latent   = nullptr;
    int32_t*       d_ref_pos      = nullptr;
    uint32_t*      d_fault        = nullptr;
    uint32_t*      d_fault_pos    = nullptr;

    CUDA_OK(cudaMalloc(&d_ckv,          static_cast<size_t>(kRowCap) * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_cscore,       static_cast<size_t>(kRowCap) * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_slots,        static_cast<size_t>(kRowCap) * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_pos,          static_cast<size_t>(kRowCap) * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_pair_even,    static_cast<size_t>(kRowCap) * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_row_run_idx,  static_cast<size_t>(kRowCap) * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_runs,         sizeof(WideRun)));
    CUDA_OK(cudaMalloc(&d_live_ckv,     static_cast<size_t>(kSlots) * 3u * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_live_cscore,  static_cast<size_t>(kSlots) * 3u * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_live_pos,     static_cast<size_t>(kSlots) * 3u * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_stage_ckv,    3u * static_cast<size_t>(kEvenCap) * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_stage_cscore, 3u * static_cast<size_t>(kEvenCap) * kHeadDim * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_latent_out,   static_cast<size_t>(kRowCap) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_ref_latent,   static_cast<size_t>(kRowCap) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_ref_pos,      static_cast<size_t>(kSlots) * 3u * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_fault,        static_cast<size_t>(kSlots) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_fault_pos,    static_cast<size_t>(kSlots) * sizeof(uint32_t)));

    const int ns[]     = {15, 16, 17, 127, 128, 129, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512};
    const int bases[]  = {0, 1, 63, 64, 127, 128, 129, 256, 257};
    const int gates[]  = {1, kHeadDim};

    for (int wg_rows : gates) {
        for (int base : bases) {
            std::vector<float>   h_init_ckv(static_cast<size_t>(kSlots) * 3u * kHeadDim, 77.5f);
            std::vector<float>   h_init_csc(static_cast<size_t>(kSlots) * 3u * kHeadDim, -33.25f);
            std::vector<int32_t> h_init_pos(static_cast<size_t>(kSlots) * 3u, -1);
            for (int src = 0; src < 3; ++src) {
                const size_t cbase = (static_cast<size_t>(kTarget) * 3u + src) * kHeadDim;
                if (base & 1) {
                    h_init_pos[static_cast<size_t>(kTarget) * 3u + src] = base - 1;
                    for (int d = 0; d < kHeadDim; ++d) {
                        h_init_ckv[cbase + d] = unique_f32(10 + src, base - 1, d);
                        h_init_csc[cbase + d] = (d < wg_rows) ? unique_f32(20 + src, base - 1, d) : 0.0f;
                    }
                } else {
                    h_init_pos[static_cast<size_t>(kTarget) * 3u + src] = -1;
                    for (int d = 0; d < kHeadDim; ++d) {
                        h_init_ckv[cbase + d] = unique_f32(30 + src, base, d);
                        h_init_csc[cbase + d] = (d < wg_rows) ? unique_f32(40 + src, base, d) : 0.0f;
                    }
                }
            }

            for (int n : ns) {
                std::vector<int32_t> h_slots(static_cast<size_t>(n), kTarget);
                std::vector<int32_t> h_pos(static_cast<size_t>(n));
                std::vector<int32_t> h_pair(static_cast<size_t>(n), -1);
                std::vector<int32_t> h_ridx(static_cast<size_t>(n), 0);
                for (int j = 0; j < n; ++j) {
                    h_pos[static_cast<size_t>(j)] = base + j;
                    if (((base + j) & 1) == 1) h_pair[static_cast<size_t>(j)] = (j > 0) ? (j - 1) : -1;
                }
                CUDA_OK(cudaMemcpy(d_slots,       h_slots.data(), static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_pos,         h_pos.data(),   static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_pair_even,   h_pair.data(),  static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_row_run_idx, h_ridx.data(),  static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice));

                WideRun run{kTarget, base, 0, n, 0, 0};
                CUDA_OK(cudaMemcpy(d_runs, &run, sizeof(WideRun), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_live_ckv,    h_init_ckv.data(), h_init_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_live_cscore, h_init_csc.data(), h_init_csc.size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_live_pos,    h_init_pos.data(), h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemset(d_fault, 0, static_cast<size_t>(kSlots) * sizeof(uint32_t)));
                CUDA_OK(cudaMemset(d_fault_pos, 0xFF, static_cast<size_t>(kSlots) * sizeof(uint32_t)));

                std::vector<std::vector<float>> src_ckv(3), src_csc(3);
                for (int src = 0; src < 3; ++src) {
                    src_ckv[src].resize(static_cast<size_t>(n) * kHeadDim);
                    src_csc[src].resize(static_cast<size_t>(n) * static_cast<size_t>(wg_rows));
                    for (int j = 0; j < n; ++j) {
                        for (int d = 0; d < kHeadDim; ++d) {
                            src_ckv[src][static_cast<size_t>(j) * kHeadDim + d] = unique_f32(100 + src, base + j, d);
                        }
                        for (int d = 0; d < wg_rows; ++d) {
                            src_csc[src][static_cast<size_t>(j) * wg_rows + d] = unique_f32(200 + src, base + j, d);
                        }
                    }
                    CUDA_OK(cudaMemcpy(d_ckv,    src_ckv[src].data(), src_ckv[src].size() * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(d_cscore, src_csc[src].data(), src_csc[src].size() * sizeof(float), cudaMemcpyHostToDevice));

                    ds41::runtime::rt_csa2_pool_2to1_readonly_kernel<<<dim3((kHeadDim + 255) / 256, n), 256>>>(
                        d_ckv, d_cscore, d_slots, d_pos, d_pair_even,
                        d_live_ckv, d_live_cscore, d_live_pos,
                        d_latent_out, n, src, wg_rows, d_fault, d_fault_pos, 1u);
                    ds41::runtime::rt_wide_stage_even_kernel<<<dim3((kHeadDim + 255) / 256, n), 256>>>(
                        d_ckv, d_cscore, d_runs, d_row_run_idx,
                        d_stage_ckv, d_stage_cscore, n, src, wg_rows, kEvenCap);
                    CUDA_OK(cudaGetLastError());
                    CUDA_OK(cudaDeviceSynchronize());

                    // Check pooled BF16 outputs for odd positions:
                    //  1) 0-ULP bit-exact parity against production GPU rt_csa2_pool_2to1_kernel arithmetic
                    //  2) <= 1 BF16 ULP cross-check against CPU std::exp / non-FMA reference
                    if (src == 0 && (n == 17 || n == 129 || n == 512)) {
                        CUDA_OK(cudaMemcpy(d_ref_pos, h_init_pos.data(), h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                        ref_csa2_pool_2to1_prod_kernel<<<dim3((kHeadDim + 255) / 256, n), 256>>>(
                            d_ckv, d_cscore, d_slots, d_pos, d_pair_even,
                            d_live_ckv, d_live_cscore, d_ref_pos,
                            d_ref_latent, n, src, wg_rows);
                        CUDA_OK(cudaGetLastError());
                        CUDA_OK(cudaDeviceSynchronize());

                        std::vector<uint16_t> h_lat(static_cast<size_t>(n) * kHeadDim);
                        std::vector<uint16_t> h_ref_lat(static_cast<size_t>(n) * kHeadDim);
                        CUDA_OK(cudaMemcpy(h_lat.data(),     d_latent_out, h_lat.size()     * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        CUDA_OK(cudaMemcpy(h_ref_lat.data(), d_ref_latent, h_ref_lat.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        const size_t cbase = (static_cast<size_t>(kTarget) * 3u + src) * kHeadDim;
                        for (int j = 0; j < n; ++j) {
                            if (((base + j) & 1) == 0) continue;
                            for (int d = 0; d < kHeadDim; ++d) {
                                const size_t idx = static_cast<size_t>(j) * kHeadDim + d;
                                CHECK(h_lat[idx] == h_ref_lat[idx],
                                      "GPU prod 2:1 parity mismatch wg=%d base=%d n=%d j=%d d=%d got=0x%04x prod=0x%04x",
                                      wg_rows, base, n, j, d, h_lat[idx], h_ref_lat[idx]);
                                const int sc_d = (wg_rows == 1) ? 0 : d;
                                const float v0 = (j > 0) ? src_ckv[src][static_cast<size_t>(j - 1) * kHeadDim + d] : h_init_ckv[cbase + d];
                                const float s0 = (j > 0) ? src_csc[src][static_cast<size_t>(j - 1) * wg_rows + sc_d] : h_init_csc[cbase + sc_d];
                                const float v1 = src_ckv[src][static_cast<size_t>(j) * kHeadDim + d];
                                const float s1 = src_csc[src][static_cast<size_t>(j) * wg_rows + sc_d];
                                const float mx = std::fmax(s0, s1);
                                const float e0 = std::exp(s0 - mx);
                                const float e1 = std::exp(s1 - mx);
                                const float inv = 1.0f / (e0 + e1);
                                const uint16_t want = f32_to_bf16_bits((v0 * e0 + v1 * e1) * inv);
                                CHECK(bf16_ulp_dist(h_lat[idx], want) <= 1,
                                      "CPU ref >1 BF16 ULP wg=%d base=%d n=%d j=%d d=%d got=0x%04x cpu=0x%04x",
                                      wg_rows, base, n, j, d, h_lat[idx], want);
                            }
                        }
                    }
                }

                // Live carry MUST be 100% untouched before rt_wide_carry_commit_kernel!
                std::vector<float>   h_chk_ckv(h_init_ckv.size());
                std::vector<float>   h_chk_csc(h_init_csc.size());
                std::vector<int32_t> h_chk_pos(h_init_pos.size());
                std::vector<uint32_t> h_flt(static_cast<size_t>(kSlots));
                CUDA_OK(cudaMemcpy(h_chk_ckv.data(), d_live_ckv,    h_chk_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_chk_csc.data(), d_live_cscore, h_chk_csc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_chk_pos.data(), d_live_pos,    h_chk_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_flt.data(),     d_fault,       h_flt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CHECK(h_flt[kTarget] == 0u, "healthy carry must not fault");
                CHECK(h_chk_ckv == h_init_ckv && h_chk_csc == h_init_csc && h_chk_pos == h_init_pos,
                      "live carry modified before commit! wg=%d base=%d n=%d", wg_rows, base, n);

                // Commit across boundary keeps and compare bit-for-bit to serial 1-by-1 carry state.
                std::vector<int> keeps = {0, 1, 2, 15, 16, 17, 127, 128, 129, n - 2, n - 1, n};
                std::sort(keeps.begin(), keeps.end());
                keeps.erase(std::unique(keeps.begin(), keeps.end()), keeps.end());
                for (int keep : keeps) {
                    if (keep < 0 || keep > n) continue;
                    CUDA_OK(cudaMemcpy(d_live_ckv,    h_init_ckv.data(), h_init_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(d_live_cscore, h_init_csc.data(), h_init_csc.size() * sizeof(float), cudaMemcpyHostToDevice));
                    CUDA_OK(cudaMemcpy(d_live_pos,    h_init_pos.data(), h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                    run.keep = keep;
                    CUDA_OK(cudaMemcpy(d_runs, &run, sizeof(WideRun), cudaMemcpyHostToDevice));
                    ds41::runtime::rt_wide_carry_commit_kernel<<<dim3(3, 1), 256>>>(
                        d_runs, d_stage_ckv, d_stage_cscore,
                        d_live_ckv, d_live_cscore, d_live_pos, 1, kEvenCap);
                    CUDA_OK(cudaGetLastError());
                    CUDA_OK(cudaDeviceSynchronize());

                    CUDA_OK(cudaMemcpy(h_chk_ckv.data(), d_live_ckv,    h_chk_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_OK(cudaMemcpy(h_chk_csc.data(), d_live_cscore, h_chk_csc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_OK(cudaMemcpy(h_chk_pos.data(), d_live_pos,    h_chk_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

                    // Serial reference.
                    auto ref_ckv = h_init_ckv;
                    auto ref_csc = h_init_csc;
                    auto ref_pos = h_init_pos;
                    for (int src = 0; src < 3; ++src) {
                        const size_t cbase = (static_cast<size_t>(kTarget) * 3u + src) * kHeadDim;
                        for (int j = 0; j < keep; ++j) {
                            const int pos = base + j;
                            if ((pos & 1) == 0) {
                                ref_pos[static_cast<size_t>(kTarget) * 3u + src] = pos;
                                for (int d = 0; d < kHeadDim; ++d) {
                                    ref_ckv[cbase + d] = src_ckv[src][static_cast<size_t>(j) * kHeadDim + d];
                                    ref_csc[cbase + d] = (d < wg_rows) ? src_csc[src][static_cast<size_t>(j) * wg_rows + d] : 0.0f;
                                }
                            } else {
                                ref_pos[static_cast<size_t>(kTarget) * 3u + src] = -1;
                            }
                        }
                    }
                    CHECK(std::memcmp(h_chk_pos.data(), ref_pos.data(), ref_pos.size() * sizeof(int32_t)) == 0,
                          "carry_pos mismatch wg=%d base=%d n=%d keep=%d", wg_rows, base, n, keep);
                    CHECK(std::memcmp(h_chk_ckv.data(), ref_ckv.data(), ref_ckv.size() * sizeof(float)) == 0,
                          "carry_ckv mismatch wg=%d base=%d n=%d keep=%d", wg_rows, base, n, keep);
                    CHECK(std::memcmp(h_chk_csc.data(), ref_csc.data(), ref_csc.size() * sizeof(float)) == 0,
                          "carry_cscore mismatch wg=%d base=%d n=%d keep=%d", wg_rows, base, n, keep);
                }
            }
        }
    }

    CUDA_OK(cudaFree(d_ckv));
    CUDA_OK(cudaFree(d_cscore));
    CUDA_OK(cudaFree(d_slots));
    CUDA_OK(cudaFree(d_pos));
    CUDA_OK(cudaFree(d_pair_even));
    CUDA_OK(cudaFree(d_row_run_idx));
    CUDA_OK(cudaFree(d_runs));
    CUDA_OK(cudaFree(d_live_ckv));
    CUDA_OK(cudaFree(d_live_cscore));
    CUDA_OK(cudaFree(d_live_pos));
    CUDA_OK(cudaFree(d_stage_ckv));
    CUDA_OK(cudaFree(d_stage_cscore));
    CUDA_OK(cudaFree(d_latent_out));
    CUDA_OK(cudaFree(d_ref_latent));
    CUDA_OK(cudaFree(d_ref_pos));
    CUDA_OK(cudaFree(d_fault));
    CUDA_OK(cudaFree(d_fault_pos));
}

// ============================================================================
// 3. Tiled LM-head strip merge kernel test (M=512, 8 strips, ties + faults)
// ============================================================================

struct TestCand {
    double  score;
    int32_t token_id;
    int32_t pad;
};

void test_gpu_lm_head_strip_merge() {
    constexpr int M = 512;
    constexpr int kStrips = 8;

    double*   d_s   = nullptr;
    int32_t*  d_id  = nullptr;
    TestCand* d_run = nullptr;
    CUDA_OK(cudaMalloc(&d_s,   M * sizeof(double)));
    CUDA_OK(cudaMalloc(&d_id,  M * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_run, M * sizeof(TestCand)));

    std::vector<TestCand> ref(M);
    for (int st = 0; st < kStrips; ++st) {
        std::vector<double>  hs(M);
        std::vector<int32_t> hid(M);
        for (int m = 0; m < M; ++m) {
            // Exercise ties (row 7), early fault (row 13 strip 1), late fault (row 19 strip 7), normal max.
            if (m == 7) {
                hs[m]  = 12.5;
                hid[m] = (st == 3) ? 100 : (4096 * st + 200);
            } else if (m == 13 && st == 1) {
                hs[m]  = ds41::numeric_guard::fault_score();
                hid[m] = 4096 * st;
            } else if (m == 19 && st == 7) {
                hs[m]  = ds41::numeric_guard::fault_score();
                hid[m] = 4096 * st;
            } else {
                hs[m]  = static_cast<double>(((m * 37 + st * 13) % 97) - 50) * 0.25;
                hid[m] = 4096 * st + (m % 128);
            }
            if (st == 0) {
                ref[m] = {hs[m], hid[m], 0};
            } else if (ds41::numeric_guard::score_faulted(ref[m].score)) {
                ref[m].score = ds41::numeric_guard::fault_score();
            } else if (ds41::numeric_guard::score_faulted(hs[m])) {
                ref[m] = {ds41::numeric_guard::fault_score(), hid[m], 0};
            } else if (hs[m] > ref[m].score || (hs[m] == ref[m].score && hid[m] < ref[m].token_id)) {
                ref[m] = {hs[m], hid[m], 0};
            }
        }
        CUDA_OK(cudaMemcpy(d_s,  hs.data(),  M * sizeof(double),  cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_id, hid.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        ds41::runtime::rt_lm_head_merge_strip_kernel<<<(M + 255) / 256, 256>>>(
            d_s, d_id, d_run, M, st == 0 ? 1 : 0);
        CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<TestCand> got(M);
    CUDA_OK(cudaMemcpy(got.data(), d_run, M * sizeof(TestCand), cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        if (ds41::numeric_guard::score_faulted(ref[m].score)) {
            CHECK(ds41::numeric_guard::score_faulted(got[m].score), "fault preserved at m=%d", m);
        } else {
            CHECK(got[m].score == ref[m].score && got[m].token_id == ref[m].token_id,
                  "strip merge mismatch m=%d got=(%.6f,%d) want=(%.6f,%d)",
                  m, got[m].score, got[m].token_id, ref[m].score, ref[m].token_id);
        }
    }
    CHECK(got[7].token_id == 100, "tie broke by ascending global token_id");
    CHECK(ds41::numeric_guard::score_faulted(got[13].score) &&
              ds41::numeric_guard::score_faulted(got[19].score),
          "early and late faults preserved");

    CUDA_OK(cudaFree(d_s));
    CUDA_OK(cudaFree(d_id));
    CUDA_OK(cudaFree(d_run));
}

// ============================================================================
// 4. Stage B Multi-Slot M=1,024 GPU Kernel Parity Tests:
//    - 16 x 64 = 1,024 & 64 x 16 = 1,024 staged SWA commit (0-ULP vs serial)
//    - 16 x 64 = 1,024 & 64 x 16 = 1,024 read-only 2:1 carry + staged even +
//      deferred carry commit (0-ULP vs production GPU kernel & serial carry)
//    - M = 1,024 tiled 4096-col dense BF16 LM-head strip merge (8 strips)
// ============================================================================

void test_gpu_stage_b_multislot_1024_case(int C, int rows_per_slot) {
    constexpr int kLayers = ds41::kNumLayers; // 40
    const int M           = C * rows_per_slot; // 1024
    const int num_slots   = C + 2;             // slot 0 and slot C+1 are untouched canaries
    const int even_cap    = static_cast<int>(even_capacity_bound(static_cast<uint64_t>(M), static_cast<uint64_t>(C)));
    constexpr uint16_t kCanary = 0x3F80u;

    std::vector<WideRun> h_runs(static_cast<size_t>(C));
    std::vector<int32_t> h_slots(static_cast<size_t>(M));
    std::vector<int32_t> h_pos(static_cast<size_t>(M));
    std::vector<int32_t> h_pair(static_cast<size_t>(M), -1);
    std::vector<int32_t> h_ridx(static_cast<size_t>(M), -1);

    int32_t row_off = 0;
    int32_t ev_off  = 0;
    for (int i = 0; i < C; ++i) {
        const int slot = i + 1;
        const int base = (i % 2 == 0) ? (120 + i * 2) : (121 + i * 2);
        // Heterogeneous keeps covering 0, 1, 2, partial, and full acceptance.
        int keep = (i % 5 == 0) ? 0
                 : (i % 5 == 1) ? 1
                 : (i % 5 == 2) ? rows_per_slot
                 : (i % 5 == 3) ? (rows_per_slot / 2)
                                : (rows_per_slot - 1);
        if (keep > rows_per_slot) keep = rows_per_slot;
        h_runs[static_cast<size_t>(i)] = {slot, base, row_off, rows_per_slot, ev_off, keep};
        for (int j = 0; j < rows_per_slot; ++j) {
            const int m = row_off + j;
            h_slots[static_cast<size_t>(m)] = slot;
            h_pos[static_cast<size_t>(m)]   = base + j;
            h_ridx[static_cast<size_t>(m)]  = i;
            if (((base + j) & 1) == 1) {
                h_pair[static_cast<size_t>(m)] = (j > 0) ? (m - 1) : -1;
            }
        }
        row_off += rows_per_slot;
        ev_off  += even_count_for_run(base, rows_per_slot);
    }

    // 4a. Multi-slot staged SWA commit at M=1,024 across all 40 layers.
    {
        const size_t stage_elems = static_cast<size_t>(kLayers) * static_cast<size_t>(M) * kHeadDim;
        const size_t ring_elems  = static_cast<size_t>(num_slots) * kLayers * kSwaWindow * kHeadDim;
        __nv_bfloat16* d_stage = nullptr;
        __nv_bfloat16* d_ring  = nullptr;
        WideRun*       d_runs  = nullptr;
        CUDA_OK(cudaMalloc(&d_stage, stage_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_ring,  ring_elems  * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_runs,  static_cast<size_t>(C) * sizeof(WideRun)));

        std::vector<uint16_t> h_stage(stage_elems);
        std::vector<uint16_t> h_init_ring(ring_elems, kCanary);
        std::vector<uint16_t> h_gpu_ring(ring_elems);
        std::vector<uint16_t> h_ref_ring(ring_elems);

        for (int L = 0; L < kLayers; ++L) {
            for (const auto& run : h_runs) {
                for (int p = std::max(0, run.base - kSwaWindow); p < run.base; ++p) {
                    const size_t off = (((static_cast<size_t>(run.slot) * kLayers + L) * kSwaWindow) +
                                        static_cast<size_t>(p & 127)) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) {
                        h_init_ring[off + d] = encode_unique_bf16(L, (run.slot << 12) | p, d);
                    }
                }
                for (int j = 0; j < run.count; ++j) {
                    const size_t soff = (static_cast<size_t>(L) * M + static_cast<size_t>(run.first + j)) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) {
                        h_stage[soff + d] = encode_unique_bf16(L, (run.slot << 12) | (run.base + j), d);
                    }
                }
            }
        }
        CUDA_OK(cudaMemcpy(d_stage, h_stage.data(),     stage_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_ring,  h_init_ring.data(), ring_elems  * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_runs,  h_runs.data(),      static_cast<size_t>(C) * sizeof(WideRun), cudaMemcpyHostToDevice));

        ds41::runtime::rt_wide_swa_commit_kernel<<<dim3(kSwaWindow, kLayers, static_cast<unsigned int>(C)), 256>>>(
            d_stage, d_runs, d_ring, kLayers, M, C);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(h_gpu_ring.data(), d_ring, ring_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        h_ref_ring = h_init_ring;
        for (int L = 0; L < kLayers; ++L) {
            for (const auto& run : h_runs) {
                for (int j = 0; j < run.keep; ++j) {
                    const size_t dst = (((static_cast<size_t>(run.slot) * kLayers + L) * kSwaWindow) +
                                        static_cast<size_t>((run.base + j) & 127)) * kHeadDim;
                    const size_t src = (static_cast<size_t>(L) * M + static_cast<size_t>(run.first + j)) * kHeadDim;
                    std::memcpy(&h_ref_ring[dst], &h_stage[src], kHeadDim * sizeof(uint16_t));
                }
            }
        }
        CHECK(std::memcmp(h_gpu_ring.data(), h_ref_ring.data(), ring_elems * sizeof(uint16_t)) == 0,
              "Stage B GPU multi-slot SWA mismatch C=%d rows=%d", C, rows_per_slot);

        CUDA_OK(cudaFree(d_stage));
        CUDA_OK(cudaFree(d_ring));
        CUDA_OK(cudaFree(d_runs));
    }

    // 4b. Multi-slot read-only 2:1 carry pairing + staged even + deferred carry commit at M=1,024.
    {
        float*         d_ckv          = nullptr;
        float*         d_cscore       = nullptr;
        int32_t*       d_slots        = nullptr;
        int32_t*       d_pos          = nullptr;
        int32_t*       d_pair_even    = nullptr;
        int32_t*       d_row_run_idx  = nullptr;
        WideRun*       d_runs         = nullptr;
        float*         d_live_ckv     = nullptr;
        float*         d_live_cscore  = nullptr;
        int32_t*       d_live_pos     = nullptr;
        int32_t*       d_ref_pos      = nullptr;
        float*         d_stage_ckv    = nullptr;
        float*         d_stage_cscore = nullptr;
        __nv_bfloat16* d_latent_out   = nullptr;
        __nv_bfloat16* d_ref_latent   = nullptr;
        uint32_t*      d_fault        = nullptr;
        uint32_t*      d_fault_pos    = nullptr;

        CUDA_OK(cudaMalloc(&d_ckv,          static_cast<size_t>(M) * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_cscore,       static_cast<size_t>(M) * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_slots,        static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_pos,          static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_pair_even,    static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_row_run_idx,  static_cast<size_t>(M) * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_runs,         static_cast<size_t>(C) * sizeof(WideRun)));
        CUDA_OK(cudaMalloc(&d_live_ckv,     static_cast<size_t>(num_slots) * 3u * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_live_cscore,  static_cast<size_t>(num_slots) * 3u * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_live_pos,     static_cast<size_t>(num_slots) * 3u * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_ref_pos,      static_cast<size_t>(num_slots) * 3u * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_stage_ckv,    3u * static_cast<size_t>(even_cap) * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_stage_cscore, 3u * static_cast<size_t>(even_cap) * kHeadDim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_latent_out,   static_cast<size_t>(M) * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_ref_latent,   static_cast<size_t>(M) * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_fault,        static_cast<size_t>(num_slots) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_fault_pos,    static_cast<size_t>(num_slots) * sizeof(uint32_t)));

        CUDA_OK(cudaMemcpy(d_slots,       h_slots.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_pos,         h_pos.data(),   static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_pair_even,   h_pair.data(),  static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_row_run_idx, h_ridx.data(),  static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int gates[] = {1, kHeadDim};
        for (int wg_rows : gates) {
            std::vector<float>   h_init_ckv(static_cast<size_t>(num_slots) * 3u * kHeadDim, 91.25f);
            std::vector<float>   h_init_csc(static_cast<size_t>(num_slots) * 3u * kHeadDim, -17.5f);
            std::vector<int32_t> h_init_pos(static_cast<size_t>(num_slots) * 3u, -1);
            for (const auto& run : h_runs) {
                for (int src = 0; src < 3; ++src) {
                    const size_t cbase = (static_cast<size_t>(run.slot) * 3u + src) * kHeadDim;
                    if (run.base & 1) {
                        h_init_pos[static_cast<size_t>(run.slot) * 3u + src] = run.base - 1;
                        for (int d = 0; d < kHeadDim; ++d) {
                            h_init_ckv[cbase + d] = unique_f32(10 + src + run.slot, run.base - 1, d);
                            h_init_csc[cbase + d] = (d < wg_rows) ? unique_f32(20 + src + run.slot, run.base - 1, d) : 0.0f;
                        }
                    } else {
                        h_init_pos[static_cast<size_t>(run.slot) * 3u + src] = -1;
                        for (int d = 0; d < kHeadDim; ++d) {
                            h_init_ckv[cbase + d] = unique_f32(30 + src + run.slot, run.base, d);
                            h_init_csc[cbase + d] = (d < wg_rows) ? unique_f32(40 + src + run.slot, run.base, d) : 0.0f;
                        }
                    }
                }
            }

            CUDA_OK(cudaMemcpy(d_runs,        h_runs.data(),     static_cast<size_t>(C) * sizeof(WideRun), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_live_ckv,    h_init_ckv.data(), h_init_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_live_cscore, h_init_csc.data(), h_init_csc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_live_pos,    h_init_pos.data(), h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemset(d_fault,       0,                 static_cast<size_t>(num_slots) * sizeof(uint32_t)));
            CUDA_OK(cudaMemset(d_fault_pos,   0xFF,              static_cast<size_t>(num_slots) * sizeof(uint32_t)));

            std::vector<std::vector<float>> src_ckv(3), src_csc(3);
            for (int src = 0; src < 3; ++src) {
                src_ckv[src].resize(static_cast<size_t>(M) * kHeadDim);
                src_csc[src].resize(static_cast<size_t>(M) * static_cast<size_t>(wg_rows));
                for (int m = 0; m < M; ++m) {
                    const int tag = 100 + src + h_slots[static_cast<size_t>(m)] * 7;
                    for (int d = 0; d < kHeadDim; ++d) {
                        src_ckv[src][static_cast<size_t>(m) * kHeadDim + d] = unique_f32(tag, h_pos[static_cast<size_t>(m)], d);
                    }
                    for (int d = 0; d < wg_rows; ++d) {
                        src_csc[src][static_cast<size_t>(m) * wg_rows + d] = unique_f32(tag + 50, h_pos[static_cast<size_t>(m)], d);
                    }
                }
                CUDA_OK(cudaMemcpy(d_ckv,     src_ckv[src].data(), src_ckv[src].size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_cscore,  src_csc[src].data(), src_csc[src].size() * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_ref_pos, h_init_pos.data(),   h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                ds41::runtime::rt_csa2_pool_2to1_readonly_kernel<<<dim3((kHeadDim + 255) / 256, M), 256>>>(
                    d_ckv, d_cscore, d_slots, d_pos, d_pair_even,
                    d_live_ckv, d_live_cscore, d_live_pos,
                    d_latent_out, M, src, wg_rows, d_fault, d_fault_pos, 1u);
                ds41::runtime::rt_wide_stage_even_kernel<<<dim3((kHeadDim + 255) / 256, M), 256>>>(
                    d_ckv, d_cscore, d_runs, d_row_run_idx,
                    d_stage_ckv, d_stage_cscore, M, src, wg_rows, even_cap);
                ref_csa2_pool_2to1_prod_kernel<<<dim3((kHeadDim + 255) / 256, M), 256>>>(
                    d_ckv, d_cscore, d_slots, d_pos, d_pair_even,
                    d_live_ckv, d_live_cscore, d_ref_pos,
                    d_ref_latent, M, src, wg_rows);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<uint16_t> h_lat(static_cast<size_t>(M) * kHeadDim);
                std::vector<uint16_t> h_ref_lat(static_cast<size_t>(M) * kHeadDim);
                CUDA_OK(cudaMemcpy(h_lat.data(),     d_latent_out, h_lat.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(h_ref_lat.data(), d_ref_latent, h_ref_lat.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int m = 0; m < M; ++m) {
                    if ((h_pos[static_cast<size_t>(m)] & 1) == 0) continue;
                    const size_t off = static_cast<size_t>(m) * kHeadDim;
                    CHECK(std::memcmp(&h_lat[off], &h_ref_lat[off], kHeadDim * sizeof(uint16_t)) == 0,
                          "Stage B 0-ULP 2:1 pool mismatch C=%d wg=%d src=%d m=%d", C, wg_rows, src, m);
                }
            }

            // Live carry must be untouched before commit across ALL C+2 slots.
            std::vector<float>    h_chk_ckv(h_init_ckv.size());
            std::vector<float>    h_chk_csc(h_init_csc.size());
            std::vector<int32_t>  h_chk_pos(h_init_pos.size());
            std::vector<uint32_t> h_flt(static_cast<size_t>(num_slots));
            CUDA_OK(cudaMemcpy(h_chk_ckv.data(), d_live_ckv,    h_chk_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_chk_csc.data(), d_live_cscore, h_chk_csc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_chk_pos.data(), d_live_pos,    h_chk_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_flt.data(),     d_fault,       h_flt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int s = 0; s < num_slots; ++s) CHECK(h_flt[static_cast<size_t>(s)] == 0u, "no fault slot %d", s);
            CHECK(h_chk_ckv == h_init_ckv && h_chk_csc == h_init_csc && h_chk_pos == h_init_pos,
                  "Stage B live carry modified before commit C=%d wg=%d", C, wg_rows);

            // Commit heterogeneous keeps across all C slots in one kernel launch.
            ds41::runtime::rt_wide_carry_commit_kernel<<<dim3(3, static_cast<unsigned int>(C)), 256>>>(
                d_runs, d_stage_ckv, d_stage_cscore,
                d_live_ckv, d_live_cscore, d_live_pos, C, even_cap);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());

            CUDA_OK(cudaMemcpy(h_chk_ckv.data(), d_live_ckv,    h_chk_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_chk_csc.data(), d_live_cscore, h_chk_csc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_chk_pos.data(), d_live_pos,    h_chk_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            auto ref_ckv = h_init_ckv;
            auto ref_csc = h_init_csc;
            auto ref_pos = h_init_pos;
            for (const auto& run : h_runs) {
                for (int src = 0; src < 3; ++src) {
                    const size_t cbase = (static_cast<size_t>(run.slot) * 3u + src) * kHeadDim;
                    for (int j = 0; j < run.keep; ++j) {
                        const int pos = run.base + j;
                        const int m   = run.first + j;
                        if ((pos & 1) == 0) {
                            ref_pos[static_cast<size_t>(run.slot) * 3u + src] = pos;
                            for (int d = 0; d < kHeadDim; ++d) {
                                ref_ckv[cbase + d] = src_ckv[src][static_cast<size_t>(m) * kHeadDim + d];
                                ref_csc[cbase + d] = (d < wg_rows) ? src_csc[src][static_cast<size_t>(m) * wg_rows + d] : 0.0f;
                            }
                        } else {
                            ref_pos[static_cast<size_t>(run.slot) * 3u + src] = -1;
                        }
                    }
                }
            }
            CHECK(std::memcmp(h_chk_pos.data(), ref_pos.data(), ref_pos.size() * sizeof(int32_t)) == 0,
                  "Stage B carry_pos mismatch C=%d wg=%d", C, wg_rows);
            CHECK(std::memcmp(h_chk_ckv.data(), ref_ckv.data(), ref_ckv.size() * sizeof(float)) == 0,
                  "Stage B carry_ckv mismatch C=%d wg=%d", C, wg_rows);
            CHECK(std::memcmp(h_chk_csc.data(), ref_csc.data(), ref_csc.size() * sizeof(float)) == 0,
                  "Stage B carry_cscore mismatch C=%d wg=%d", C, wg_rows);
        }

        CUDA_OK(cudaFree(d_ckv));
        CUDA_OK(cudaFree(d_cscore));
        CUDA_OK(cudaFree(d_slots));
        CUDA_OK(cudaFree(d_pos));
        CUDA_OK(cudaFree(d_pair_even));
        CUDA_OK(cudaFree(d_row_run_idx));
        CUDA_OK(cudaFree(d_runs));
        CUDA_OK(cudaFree(d_live_ckv));
        CUDA_OK(cudaFree(d_live_cscore));
        CUDA_OK(cudaFree(d_live_pos));
        CUDA_OK(cudaFree(d_ref_pos));
        CUDA_OK(cudaFree(d_stage_ckv));
        CUDA_OK(cudaFree(d_stage_cscore));
        CUDA_OK(cudaFree(d_latent_out));
        CUDA_OK(cudaFree(d_ref_latent));
        CUDA_OK(cudaFree(d_fault));
        CUDA_OK(cudaFree(d_fault_pos));
    }
}

void test_gpu_lm_head_strip_merge_m1024() {
    constexpr int M = 1024;
    constexpr int kStrips = 8; // 8 x 4096 covers 32,320 local vocab
    double*   d_s   = nullptr;
    int32_t*  d_id  = nullptr;
    TestCand* d_run = nullptr;
    CUDA_OK(cudaMalloc(&d_s,   M * sizeof(double)));
    CUDA_OK(cudaMalloc(&d_id,  M * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_run, M * sizeof(TestCand)));

    std::vector<TestCand> ref(M);
    for (int st = 0; st < kStrips; ++st) {
        std::vector<double>  hs(M);
        std::vector<int32_t> hid(M);
        for (int m = 0; m < M; ++m) {
            if (m == 777) {
                hs[m]  = 21.25;
                hid[m] = (st == 5) ? 55 : (4096 * st + 123);
            } else if (m == 640 && st == 2) {
                hs[m]  = ds41::numeric_guard::fault_score();
                hid[m] = 4096 * st;
            } else if (m == 1023 && st == 7) {
                hs[m]  = ds41::numeric_guard::fault_score();
                hid[m] = 4096 * st;
            } else {
                hs[m]  = static_cast<double>(((m * 53 + st * 19) % 113) - 56) * 0.25;
                hid[m] = 4096 * st + (m % 256);
            }
            if (st == 0) {
                ref[m] = {hs[m], hid[m], 0};
            } else if (ds41::numeric_guard::score_faulted(ref[m].score)) {
                ref[m].score = ds41::numeric_guard::fault_score();
            } else if (ds41::numeric_guard::score_faulted(hs[m])) {
                ref[m] = {ds41::numeric_guard::fault_score(), hid[m], 0};
            } else if (hs[m] > ref[m].score || (hs[m] == ref[m].score && hid[m] < ref[m].token_id)) {
                ref[m] = {hs[m], hid[m], 0};
            }
        }
        CUDA_OK(cudaMemcpy(d_s,  hs.data(),  M * sizeof(double),  cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_id, hid.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        ds41::runtime::rt_lm_head_merge_strip_kernel<<<(M + 255) / 256, 256>>>(
            d_s, d_id, d_run, M, st == 0 ? 1 : 0);
        CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<TestCand> got(M);
    CUDA_OK(cudaMemcpy(got.data(), d_run, M * sizeof(TestCand), cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        if (ds41::numeric_guard::score_faulted(ref[m].score)) {
            CHECK(ds41::numeric_guard::score_faulted(got[m].score), "M=1024 fault preserved m=%d", m);
        } else {
            CHECK(got[m].score == ref[m].score && got[m].token_id == ref[m].token_id,
                  "M=1024 strip merge mismatch m=%d", m);
        }
    }
    CHECK(got[777].token_id == 55, "M=1024 tie broke by ascending global token_id");
    CHECK(ds41::numeric_guard::score_faulted(got[640].score) &&
              ds41::numeric_guard::score_faulted(got[1023].score),
          "M=1024 early and late faults preserved");

    CUDA_OK(cudaFree(d_s));
    CUDA_OK(cudaFree(d_id));
    CUDA_OK(cudaFree(d_run));
}

} // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA GPU available for test_wide_verify_gpu\n");
        return 1;
    }
    test_gpu_staged_swa();
    test_gpu_carry_transaction();
    test_gpu_lm_head_strip_merge();
    test_gpu_stage_b_multislot_1024_case(16, 64);
    test_gpu_stage_b_multislot_1024_case(64, 16);
    test_gpu_lm_head_strip_merge_m1024();
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: test_wide_verify_gpu (%d failures out of %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_wide_verify_gpu (%d checks)\n", g_checks);
    return 0;
}
