#pragma once

// ============================================================================
// include/ds41_wide_csr.cuh — Deterministic Two-Stage Router Top-6 + Global
//   CSR Builder for Wide Verification Batches (M = 193..512, 0-ULP Bit-Exact)
//
// Stage 1 (`rt_wide_router_topk6_tile_counts_kernel`):
//   Each 64-row tile runs the exact canonical Top-6 selection, normalization,
//   tie-breaking, nonfinite repair (`ds41::router_guard::repair_sorted`), and
//   ascending expert ID sort, emitting per-row `(out_ids, out_weights)` and
//   `tile_counts[tile][384]` (at most 8 * 384 * 4 = 12,288 bytes at M = 512).
//
// Stage 2a (`rt_wide_router_csr_scan_tiles_kernel`):
//   Single 384-thread CTA deterministically scans `tile_counts` in ascending
//   `(expert, tile)` order to emit `active_exp[384]`, `expert_offs[385]`,
//   `out_num_active[1]`, optional tile work queue `(out_tile_ei, out_tile_moff,
//   out_num_tiles)`, zeroed `out_work_ctr[0..1]`, and in-place exclusive global
//   start offsets `tile_offsets[tile][384]`.
//
// Stage 2b (`rt_wide_router_csr_scatter_tiles_kernel`):
//   Each 64-row tile CTA builds an exact 64-bit per-expert presence bitmask in
//   shared memory (`sm_row_mask[384]`) and scatters every pair lock-free via
//   `__popcll(mask & ((1ULL << r) - 1ULL))` in exact ascending
//   `(expert, global_row, original_topk_ordinal)` order (`<= 3,072` pairs).
//
// Opt-in via `DS41_WIDE_CSR=1` (default 0; zero extra VRAM and zero dispatch
// change for `M <= 192`). Includes pure C++ host reference and host two-stage
// mirror for exhaustive deterministic verification.
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_router_guard.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ds41::wide_csr {

inline constexpr int    kWideCsrMinM            = 193;
inline constexpr int    kWideCsrMaxM            = 512;
inline constexpr int    kWideCsrTileRows        = 64;
inline constexpr int    kWideCsrMaxTiles        = kWideCsrMaxM / kWideCsrTileRows; // 8
inline constexpr int    kWideCsrNumExperts      = ds41::kNumRoutedExperts;         // 384
inline constexpr int    kWideCsrTopK            = ds41::kTopK;                     // 6
inline constexpr int    kWideCsrTileCountsElems = kWideCsrMaxTiles * kWideCsrNumExperts; // 3,072
inline constexpr size_t kWideCsrTileCountsBytes =
    static_cast<size_t>(kWideCsrTileCountsElems) * sizeof(int32_t); // 12,288 B
inline constexpr int    kWideCsrMaxPairs        = kWideCsrMaxM * kWideCsrTopK;     // 3,072

static_assert(kWideCsrMaxM == kWideCsrMaxTiles * kWideCsrTileRows,
              "kWideCsrMaxM must divide evenly into 64-row tiles");
static_assert(kWideCsrTileRows == 64,
              "Stage 2b lock-free scatter bitmask requires 64-row tiles");
static_assert(kWideCsrTileCountsBytes == 12288u,
              "tile_counts[8][384] must be exactly 12,288 bytes");
static_assert(kWideCsrMaxPairs == 3072,
              "M=512 * top-6 must be 3,072 pairs");

// Opt-in DS41_WIDE_CSR (default 0): enables 2-stage deterministic router CSR for M=193..512.
inline bool parse_env(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
           ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N'));
}

inline bool env_enabled() noexcept {
    return parse_env(std::getenv("DS41_WIDE_CSR"));
}

inline constexpr bool eligible(
    int M,
    bool sp_active,
    bool vl_bias_active,
    bool enabled
) noexcept {
    return enabled && !sp_active && !vl_bias_active && M >= kWideCsrMinM && M <= kWideCsrMaxM;
}

// ============================================================================
// Pure C++ Host Reference & Two-Stage Mirror (0-ULP bit-exact with GPU kernels)
// ============================================================================
namespace detail {

// Exact host mirror of `ds41::router_guard::repair_sorted`.
inline bool host_repair_sorted(
    int32_t (&id)[kWideCsrTopK],
    double denom,
    int n_experts = kWideCsrNumExperts
) noexcept {
    if (id[kWideCsrTopK - 1] < n_experts && denom < 1e300) return false;
    uint32_t used = 0u;
    int valid = 0;
    for (int i = 0; i < kWideCsrTopK; ++i) {
        if (id[i] >= n_experts) continue;
        ++valid;
        if (id[i] < 32) used |= (1u << id[i]);
    }
    for (int i = valid; i < kWideCsrTopK; ++i) {
        int e = 0;
        while (e < 32 && ((used >> e) & 1u) != 0u) ++e;
        used |= (1u << e);
        int at = i;
        for (; at > 0 && id[at - 1] > e; --at) id[at] = id[at - 1];
        id[at] = e;
    }
    return true;
}

inline void host_select_row_topk6(
    const float* rs,
    const float* bias,
    int32_t* out_id6,
    float* out_w6
) noexcept {
    bool used[kWideCsrNumExperts]{};
    int32_t top_id[kWideCsrTopK];
    float   top_r[kWideCsrTopK];

    for (int k = 0; k < kWideCsrTopK; ++k) {
        float   lb = -1e30f;
        float   lr = 0.0f;
        int32_t le = (1 << 29);
        for (int e = 0; e < kWideCsrNumExperts; ++e) {
            if (used[e]) continue;
            const float r = rs[e];
            const float cb = r + bias[e];
            if (cb > lb || (cb == lb && e < le)) {
                lb = cb;
                lr = r;
                le = e;
            }
        }
        if (le < kWideCsrNumExperts) used[le] = true;
        top_id[k] = le;
        top_r[k]  = lr;
    }

    double denom = 1e-20;
    for (int k = 0; k < kWideCsrTopK; ++k) denom += static_cast<double>(top_r[k]);
    for (int i = 0; i < kWideCsrTopK; ++i) {
        for (int j = i + 1; j < kWideCsrTopK; ++j) {
            if (top_id[j] < top_id[i]) {
                const int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                const float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
            }
        }
    }
    const bool invalid = host_repair_sorted(top_id, denom);
    for (int k = 0; k < kWideCsrTopK; ++k) {
        out_id6[k] = top_id[k];
        out_w6[k]  = invalid ? 0.0f : static_cast<float>(
            (static_cast<double>(top_r[k]) / denom) * static_cast<double>(ds41::kRoutedScalingFactor));
    }
}

inline int host_popcount64(uint64_t x) noexcept {
    int c = 0;
    while (x != 0ull) {
        x &= (x - 1ull);
        ++c;
    }
    return c;
}

} // namespace detail

// Reference single-pass router Top-6 + canonical CSR (mirrors rt_router_topk6_canonical + rt_moe_pack_csr).
inline void wide_router_topk6_csr_host_ref(
    const float* raw_scores,       // [M, 384]
    const float* gate_bias,        // [384]
    int M,
    int32_t* out_ids,              // [M * 6]
    float* out_weights,            // [M * 6]
    int32_t* active_exp,           // [384]
    int32_t* expert_offs,          // [385]
    int32_t* expert_rows,          // [M * 6]
    float* pair_rw,                // [M * 6]
    int32_t* tok_to_pairs,         // [M * 6]
    uint8_t* pair_slot,            // [M * 6] (nullable)
    int32_t* out_num_active,       // [1]
    int m_tile_sz = 0,
    int32_t* out_tile_ei = nullptr,
    int32_t* out_tile_moff = nullptr,
    int32_t* out_num_tiles = nullptr,
    const uint8_t* row_dead_mask = nullptr
) noexcept {
    int32_t counts[kWideCsrNumExperts]{};
    int32_t cursor[kWideCsrNumExperts]{};

    for (int m = 0; m < M; ++m) {
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
            for (int k = 0; k < kWideCsrTopK; ++k) {
                const int p = m * kWideCsrTopK + k;
                out_ids[p]      = -1;
                out_weights[p]  = 0.0f;
                tok_to_pairs[p] = -1;
            }
            continue;
        }
        detail::host_select_row_topk6(
            raw_scores + static_cast<size_t>(m) * kWideCsrNumExperts,
            gate_bias,
            out_ids + m * kWideCsrTopK,
            out_weights + m * kWideCsrTopK);
        for (int k = 0; k < kWideCsrTopK; ++k) {
            const int e = out_ids[m * kWideCsrTopK + k];
            if (e >= 0 && e < kWideCsrNumExperts) ++counts[e];
        }
    }

    int n_act = 0;
    int off = 0;
    expert_offs[0] = 0;
    for (int e = 0; e < kWideCsrNumExperts; ++e) {
        if (counts[e] > 0) {
            active_exp[n_act] = e;
            cursor[e] = off;
            off += counts[e];
            ++n_act;
            expert_offs[n_act] = off;
        }
    }
    for (int ei = n_act; ei < kWideCsrNumExperts; ++ei) {
        active_exp[ei]      = 0;
        expert_offs[ei + 1] = off;
    }
    out_num_active[0] = n_act;

    if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
        int nt = 0;
        for (int ei = 0; ei < n_act; ++ei) {
            const int cnt = expert_offs[ei + 1] - expert_offs[ei];
            for (int mo = 0; mo < cnt; mo += m_tile_sz) {
                out_tile_ei[nt]   = ei;
                out_tile_moff[nt] = mo;
                ++nt;
            }
        }
        out_num_tiles[0] = nt;
    }

    for (int m = 0; m < M; ++m) {
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) continue;
        for (int k = 0; k < kWideCsrTopK; ++k) {
            const int p = m * kWideCsrTopK + k;
            const int e = out_ids[p];
            if (e >= 0 && e < kWideCsrNumExperts) {
                const int dst = cursor[e]++;
                expert_rows[dst] = m;
                pair_rw[dst]     = out_weights[p];
                tok_to_pairs[p]  = dst;
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(k);
            }
        }
    }
}

// Host two-stage deterministic mirror (exact algorithmic mirror of the 3 GPU stage kernels).
inline void wide_router_topk6_csr_two_stage_host(
    const float* raw_scores,       // [M, 384]
    const float* gate_bias,        // [384]
    int M,
    int32_t* out_ids,              // [M * 6]
    float* out_weights,            // [M * 6]
    int32_t* tile_counts_scratch,  // [kWideCsrTileCountsElems] (12,288 B)
    int32_t* active_exp,           // [384]
    int32_t* expert_offs,          // [385]
    int32_t* expert_rows,          // [M * 6]
    float* pair_rw,                // [M * 6]
    int32_t* tok_to_pairs,         // [M * 6]
    uint8_t* pair_slot,            // [M * 6] (nullable)
    int32_t* out_num_active,       // [1]
    int m_tile_sz = 0,
    int32_t* out_tile_ei = nullptr,
    int32_t* out_tile_moff = nullptr,
    int32_t* out_num_tiles = nullptr,
    const uint8_t* row_dead_mask = nullptr
) noexcept {
    if (M <= 0 || M > kWideCsrMaxM) return;
    const int num_tiles = (M + kWideCsrTileRows - 1) / kWideCsrTileRows;

    // Stage 1: Per-tile (64 rows) Top-6 selection + tile_counts[tile][384]
    for (int t = 0; t < num_tiles; ++t) {
        int32_t* tc = tile_counts_scratch + t * kWideCsrNumExperts;
        std::memset(tc, 0, sizeof(int32_t) * kWideCsrNumExperts);
        const int m0 = t * kWideCsrTileRows;
        const int m1 = (m0 + kWideCsrTileRows < M) ? (m0 + kWideCsrTileRows) : M;
        for (int m = m0; m < m1; ++m) {
            if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
                for (int k = 0; k < kWideCsrTopK; ++k) {
                    const int p = m * kWideCsrTopK + k;
                    out_ids[p]     = -1;
                    out_weights[p] = 0.0f;
                }
                continue;
            }
            detail::host_select_row_topk6(
                raw_scores + static_cast<size_t>(m) * kWideCsrNumExperts,
                gate_bias,
                out_ids + m * kWideCsrTopK,
                out_weights + m * kWideCsrTopK);
            for (int k = 0; k < kWideCsrTopK; ++k) {
                const int e = out_ids[m * kWideCsrTopK + k];
                if (e >= 0 && e < kWideCsrNumExperts) ++tc[e];
            }
        }
    }

    // Stage 2a: Deterministic prefix scan of tile_counts in ascending (expert, tile) order
    int n_act = 0;
    int global_off = 0;
    int nt_tot = 0;
    expert_offs[0] = 0;
    for (int e = 0; e < kWideCsrNumExperts; ++e) {
        int e_sum = 0;
        for (int t = 0; t < num_tiles; ++t) {
            const int c = tile_counts_scratch[t * kWideCsrNumExperts + e];
            tile_counts_scratch[t * kWideCsrNumExperts + e] = global_off + e_sum;
            e_sum += c;
        }
        if (e_sum > 0) {
            const int act_idx = n_act++;
            active_exp[act_idx]      = e;
            global_off              += e_sum;
            expert_offs[act_idx + 1] = global_off;
            if (m_tile_sz > 0 && out_tile_ei && out_tile_moff) {
                for (int mo = 0; mo < e_sum; mo += m_tile_sz) {
                    out_tile_ei[nt_tot]   = act_idx;
                    out_tile_moff[nt_tot] = mo;
                    ++nt_tot;
                }
            }
        }
    }
    for (int ei = n_act; ei < kWideCsrNumExperts; ++ei) {
        active_exp[ei]      = 0;
        expert_offs[ei + 1] = global_off;
    }
    out_num_active[0] = n_act;
    if (m_tile_sz > 0 && out_num_tiles) out_num_tiles[0] = nt_tot;

    // Stage 2b: Tile-parallel deterministic lock-free bitmask popcount scatter
    for (int t = 0; t < num_tiles; ++t) {
        uint64_t row_mask[kWideCsrNumExperts]{};
        const int m0 = t * kWideCsrTileRows;
        const int tile_m = ((m0 + kWideCsrTileRows < M) ? (m0 + kWideCsrTileRows) : M) - m0;
        for (int r = 0; r < tile_m; ++r) {
            const int m = m0 + r;
            for (int k = 0; k < kWideCsrTopK; ++k) {
                const int e = out_ids[m * kWideCsrTopK + k];
                if (e >= 0 && e < kWideCsrNumExperts) {
                    row_mask[e] |= (1ull << r);
                }
            }
        }
        const int32_t* tile_offs = tile_counts_scratch + t * kWideCsrNumExperts;
        for (int r = 0; r < tile_m; ++r) {
            const int m = m0 + r;
            const uint64_t lower_mask = (1ull << r) - 1ull;
            for (int k = 0; k < kWideCsrTopK; ++k) {
                const int p = m * kWideCsrTopK + k;
                const int e = out_ids[p];
                if (e >= 0 && e < kWideCsrNumExperts) {
                    const int local_rank = detail::host_popcount64(row_mask[e] & lower_mask);
                    const int dst = tile_offs[e] + local_rank;
                    expert_rows[dst] = m;
                    pair_rw[dst]     = out_weights[p];
                    tok_to_pairs[p]  = dst;
                    if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(k);
                } else {
                    tok_to_pairs[p] = -1;
                }
            }
        }
    }
}

#ifdef __CUDACC__

namespace detail {

__device__ __forceinline__ float load_bias_elem(
    const void* __restrict__ data,
    uint32_t dtype,
    int idx
) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

} // namespace detail

// Stage 1: Per-tile (64 rows, 8 warps = 256 threads) canonical Top-6 + local expert histogram.
__global__ __launch_bounds__(256, 2) void rt_wide_router_topk6_tile_counts_kernel(
    const float* __restrict__ raw_scores,    // [M, 384]
    const void* __restrict__ gate_bias,      // [384]
    uint32_t bias_dtype,
    int M,
    int32_t* __restrict__ out_ids,           // [M, 6]
    float* __restrict__ out_weights,         // [M, 6]
    int32_t* __restrict__ tile_counts,       // [num_tiles, 384]
    const uint8_t* __restrict__ row_dead_mask = nullptr
) {
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int m0 = tile * kWideCsrTileRows;
    if (m0 >= M) return;
    const int tile_m = ((m0 + kWideCsrTileRows) < M) ? kWideCsrTileRows : (M - m0);

    __shared__ int32_t sm_counts[kWideCsrNumExperts];
    for (int e = tid; e < kWideCsrNumExperts; e += 256) sm_counts[e] = 0;
    __syncthreads();

    for (int r = warp; r < tile_m; r += 8) {
        const int m = m0 + r;
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < kWideCsrTopK; ++k) {
                    const int p = m * kWideCsrTopK + k;
                    out_ids[p]     = -1;
                    out_weights[p] = 0.0f;
                }
            }
            continue;
        }

        const float* rs = raw_scores + static_cast<size_t>(m) * kWideCsrNumExperts;
        float r_reg[12];
        float b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float rv = rs[e];
            r_reg[t] = rv;
            b_reg[t] = rv + detail::load_bias_elem(gate_bias, bias_dtype, e);
        }

        uint32_t used_mask = 0u;
        int32_t top_id[kWideCsrTopK];
        float   top_r[kWideCsrTopK];

        #pragma unroll
        for (int k = 0; k < kWideCsrTopK; ++k) {
            float   lb = -1e30f;
            float   lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t];
                    const int32_t ce = t * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) {
                        lb = cb;
                        lr = r_reg[t];
                        le = ce;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) {
                    lb = ob;
                    lr = or_;
                    le = oe;
                }
            }
            if (le < kWideCsrNumExperts && (le & 31) == lane) {
                used_mask |= (1u << (le >> 5));
            }
            if (lane == 0) {
                top_id[k] = le;
                top_r[k]  = lr;
            }
        }

        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < kWideCsrTopK; ++k) denom += static_cast<double>(top_r[k]);
            #pragma unroll
            for (int i = 0; i < kWideCsrTopK; ++i) {
                for (int j = i + 1; j < kWideCsrTopK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        const int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        const float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
            #pragma unroll
            for (int k = 0; k < kWideCsrTopK; ++k) {
                const int32_t e = top_id[k];
                const float wv = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(ds41::kRoutedScalingFactor));
                const int p = m * kWideCsrTopK + k;
                out_ids[p]     = e;
                out_weights[p] = wv;
                if (e >= 0 && e < kWideCsrNumExperts) atomicAdd(&sm_counts[e], 1);
            }
        }
    }
    __syncthreads();

    int32_t* dst = tile_counts + tile * kWideCsrNumExperts;
    for (int e = tid; e < kWideCsrNumExperts; e += 256) {
        dst[e] = sm_counts[e];
    }
}

// Stage 2a: Single 384-thread CTA deterministic (expert, tile) prefix scan.
// Rewrites `tile_counts` in-place with exclusive global CSR offsets `tile_offsets[tile][e]`.
__global__ __launch_bounds__(384, 1) void rt_wide_router_csr_scan_tiles_kernel(
    int32_t* __restrict__ tile_counts_inout, // [num_tiles, 384] -> in-place tile_offsets[tile][384]
    int num_tiles,
    int32_t* __restrict__ active_exp,        // [384]
    int32_t* __restrict__ expert_offs,       // [385]
    int32_t* __restrict__ out_num_active,    // [1]
    int m_tile_sz,
    int32_t* __restrict__ out_tile_ei,       // [2048] (nullable)
    int32_t* __restrict__ out_tile_moff,     // [2048] (nullable)
    int32_t* __restrict__ out_num_tiles,     // [1]    (nullable)
    uint32_t* __restrict__ out_work_ctr      // [2]    (nullable)
) {
    if (blockIdx.x != 0) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..383 == expert id
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sm_w_act[12];
    __shared__ int32_t sm_w_off[12];
    __shared__ int32_t sm_w_til[12];
    __shared__ int32_t sm_n_act;
    __shared__ int32_t sm_total_off;

    if (tid == 0 && out_work_ctr != nullptr) {
        out_work_ctr[0] = 0u;
        out_work_ctr[1] = 0u;
    }

    int32_t local_t_off[kWideCsrMaxTiles];
    int cnt = 0;
    for (int t = 0; t < num_tiles; ++t) {
        local_t_off[t] = cnt;
        cnt += tile_counts_inout[t * kWideCsrNumExperts + tid];
    }

    const int is_act = (cnt > 0) ? 1 : 0;
    const int n_til  = (m_tile_sz > 0 && cnt > 0) ? ((cnt + m_tile_sz - 1) / m_tile_sz) : 0;

    int p_act = is_act, p_off = cnt, p_til = n_til;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
        const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
        const int vt = __shfl_up_sync(0xFFFFFFFFu, p_til, s);
        if (lane >= s) { p_act += va; p_off += vo; p_til += vt; }
    }
    if (lane == 31) {
        sm_w_act[warp] = p_act;
        sm_w_off[warp] = p_off;
        sm_w_til[warp] = p_til;
    }
    __syncthreads();

    if (warp == 0) {
        int wa = (lane < 12) ? sm_w_act[lane] : 0;
        int wo = (lane < 12) ? sm_w_off[lane] : 0;
        int wt = (lane < 12) ? sm_w_til[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, wt, s);
            if (lane >= s) { wa += va; wo += vo; wt += vt; }
        }
        if (lane < 12) {
            sm_w_act[lane] = wa;
            sm_w_off[lane] = wo;
            sm_w_til[lane] = wt;
        }
        if (lane == 11) {
            sm_n_act         = wa;
            sm_total_off     = wo;
            expert_offs[0]   = 0;
            out_num_active[0] = wa;
            if (m_tile_sz > 0 && out_num_tiles) out_num_tiles[0] = wt;
        }
    }
    __syncthreads();

    const int ba = (warp > 0) ? sm_w_act[warp - 1] : 0;
    const int bo = (warp > 0) ? sm_w_off[warp - 1] : 0;
    const int bt = (warp > 0) ? sm_w_til[warp - 1] : 0;
    const int act_idx   = ba + p_act - is_act;
    const int excl_off  = bo + p_off - cnt;
    const int excl_til  = bt + p_til - n_til;
    const int n_act     = sm_n_act;
    const int total_off = sm_total_off;

    if (is_act) {
        active_exp[act_idx]      = tid;
        expert_offs[act_idx + 1] = excl_off + cnt;
        if (m_tile_sz > 0 && out_tile_ei && out_tile_moff) {
            for (int t = 0; t < n_til; ++t) {
                out_tile_ei[excl_til + t]   = act_idx;
                out_tile_moff[excl_til + t] = t * m_tile_sz;
            }
        }
    }
    if (tid >= n_act) {
        active_exp[tid]      = 0;
        expert_offs[tid + 1] = total_off;
    }

    for (int t = 0; t < num_tiles; ++t) {
        tile_counts_inout[t * kWideCsrNumExperts + tid] = excl_off + local_t_off[t];
    }
}

// Stage 2b: Tile-parallel deterministic lock-free scatter via 64-bit shared presence bitmasks.
__global__ __launch_bounds__(256, 2) void rt_wide_router_csr_scatter_tiles_kernel(
    const int32_t* __restrict__ eids,        // [M, 6]
    const float* __restrict__ rw,            // [M, 6]
    const int32_t* __restrict__ tile_offsets,// [num_tiles, 384]
    int M,
    int32_t* __restrict__ expert_rows,       // [M * 6]
    float* __restrict__ pair_rw,             // [M * 6]
    int32_t* __restrict__ tok_to_pairs,      // [M * 6]
    uint8_t* __restrict__ pair_slot          // [M * 6] (nullable)
) {
    const int tile = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int m0 = tile * kWideCsrTileRows;
    if (m0 >= M) return;
    const int tile_m = ((m0 + kWideCsrTileRows) < M) ? kWideCsrTileRows : (M - m0);
    const int tile_pairs = tile_m * kWideCsrTopK;

    __shared__ unsigned long long sm_row_mask[kWideCsrNumExperts]; // 3,072 B
    __shared__ int32_t sm_tile_off[kWideCsrNumExperts];            // 1,536 B

    const int32_t* g_tile_off = tile_offsets + tile * kWideCsrNumExperts;
    for (int e = tid; e < kWideCsrNumExperts; e += 256) {
        sm_row_mask[e] = 0ULL;
        sm_tile_off[e] = g_tile_off[e];
    }
    __syncthreads();

    // Pass 1: Record presence bit `r` for each pair in this tile (distinct ascending IDs per row).
    for (int tp = tid; tp < tile_pairs; tp += 256) {
        const int r = tp / kWideCsrTopK;
        const int g_p = (m0 + r) * kWideCsrTopK + (tp - r * kWideCsrTopK);
        const int e = eids[g_p];
        if (e >= 0 && e < kWideCsrNumExperts) {
            atomicOr(&sm_row_mask[e], 1ULL << r);
        }
    }
    __syncthreads();

    // Pass 2: Deterministic O(1) scatter via exact lower-bit popcount!
    for (int tp = tid; tp < tile_pairs; tp += 256) {
        const int r = tp / kWideCsrTopK;
        const int k = tp - r * kWideCsrTopK;
        const int m = m0 + r;
        const int g_p = m * kWideCsrTopK + k;
        const int e = eids[g_p];
        if (e >= 0 && e < kWideCsrNumExperts) {
            const unsigned long long lower_mask = (1ULL << r) - 1ULL;
            const int local_rank = __popcll(sm_row_mask[e] & lower_mask);
            const int dst = sm_tile_off[e] + local_rank;
            expert_rows[dst]  = m;
            pair_rw[dst]      = rw[g_p];
            tok_to_pairs[g_p] = dst;
            if (pair_slot != nullptr) pair_slot[dst] = static_cast<uint8_t>(k);
        } else {
            tok_to_pairs[g_p] = -1;
        }
    }
}

inline cudaError_t launch_wide_router_topk6_csr(
    const float* raw_scores,
    const void* gate_bias,
    uint32_t bias_dtype,
    int M,
    int32_t* out_ids,
    float* out_weights,
    int32_t* tile_counts_scratch, // >= kWideCsrTileCountsElems (3,072 int32 = 12,288 B)
    int32_t* active_exp,
    int32_t* expert_offs,
    int32_t* expert_rows,
    float* pair_rw,
    int32_t* tok_to_pairs,
    uint8_t* pair_slot,
    int32_t* out_num_active,
    int m_tile_sz,
    int32_t* out_tile_ei,
    int32_t* out_tile_moff,
    int32_t* out_num_tiles,
    uint32_t* out_work_ctr,
    cudaStream_t stream,
    const uint8_t* row_dead_mask = nullptr
) {
    if (M <= 0 || M > kWideCsrMaxM || !raw_scores || !gate_bias || !tile_counts_scratch ||
        !out_ids || !out_weights || !active_exp || !expert_offs || !expert_rows ||
        !pair_rw || !tok_to_pairs || !out_num_active) {
        return cudaErrorInvalidValue;
    }
    const int num_tiles = (M + kWideCsrTileRows - 1) / kWideCsrTileRows;
    rt_wide_router_topk6_tile_counts_kernel<<<num_tiles, 256, 0, stream>>>(
        raw_scores, gate_bias, bias_dtype, M, out_ids, out_weights, tile_counts_scratch, row_dead_mask);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    rt_wide_router_csr_scan_tiles_kernel<<<1, kWideCsrNumExperts, 0, stream>>>(
        tile_counts_scratch, num_tiles, active_exp, expert_offs, out_num_active,
        m_tile_sz, out_tile_ei, out_tile_moff, out_num_tiles, out_work_ctr);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    rt_wide_router_csr_scatter_tiles_kernel<<<num_tiles, 256, 0, stream>>>(
        out_ids, out_weights, tile_counts_scratch, M, expert_rows, pair_rw, tok_to_pairs, pair_slot);
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace ds41::wide_csr
