// tests/test_kv_search_gpu.cu — the search for the 512 old tokens in a decode step, on one GB10
// (no NIC, no model pack, 0.6 GB)
//
//   make test-kv-search-gpu
//   build/test_kv_search_gpu [--time | --check]
//
// The eight index layers (2, 8, 14 with every second token, 20, 24, 28, 32 and 36 with every token) run one after
// the other with their own weights, as in a step of 1 to 8 rows.
//   check  include/ds41_kv_search.cuh against the chain of src/runtime/25_attention.cuh, bit by bit: queries, head
//          weights, lists, counts, pool places and blocks, with a zero histogram afterwards. One pair of graphs for
//          all lengths below 16,384 tokens, one for the lengths above. Random keys, many ties, equal keys, NaN and
//          infinite scales, cold pages, and several slots with common first pages.
//   time   whole graphs of both chains, and graphs cut behind each kernel. The differences between cut graphs are
//          what a kernel adds to the graph, not its own time.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_dense_one_copy.cuh"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_kv_search.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cublasLt.h>
#include <dlfcn.h>
#include <sstream>
#define DS41_TP4_RUNTIME_TU 1
namespace ds41::runtime {
namespace {
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
inline bool prefill_cublaslt_allowed() { return false; } // part 04, for wide prompts
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/08_linear_bf16.cuh"
} // namespace
} // namespace ds41::runtime

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace ds41::runtime {
namespace {
using BF = __nv_bfloat16;
using namespace ds41::longctx;
constexpr auto& kLayers = kIndexSourceLayers;
constexpr int L = kNumIndexSources, Mmax = 8, Slots = 8, MaxLen = 1 << 20, MaxPages = MaxLen / 64, PoolPages = 24576;
constexpr int N = kIndexHeads * kIndexHeadDim, K = kQLoraRank, H = kHiddenSize;
constexpr int Samples = 41, Warmup = 3;
constexpr int Chains = 5; // today, new front, both, today without the page bound, new back
int ratio_of(int l) { return compress_ratio_for_layer(kLayers[l]); }
int source_of(int l) { return kv_source_index_for_layer(kLayers[l]); }

template<class T> T* alloc(size_t n) {
    void* p{};
    GPU(cudaMalloc(&p, n * sizeof(T)));
    GPU(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template<class T> void put(T* p, const std::vector<T>& v) { GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
// kind 0: any byte (FP4 pairs). 1: finite E4M3. 2: UE8M0 near one. 3/4: BF16 of 0.5 to 2, signed/positive.
__global__ void fill(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed), y = mix(uint32_t(i >> 1) ^ seed);
        const uint32_t half = (kind == 4 ? 0u : (y & 0x8000u)) | (0x3f00u + (y >> 16) % 256u);
        p[i] = kind == 0 ? uint8_t(x >> 9) : kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127))
             : kind == 2 ? uint8_t(119 + x % 9) : uint8_t(half >> (i & 1 ? 8 : 0));
    }
}
void fill_bytes(void* p, size_t n, uint32_t seed, int kind) {
    fill<<<2048, 256>>>(static_cast<uint8_t*>(p), n, seed, kind);
    GPU(cudaGetLastError());
}
enum Keys { Random, Ties, Equal, Special, Cold, KeyKinds };
const char* kKeys[KeyKinds] = {"random", "ties", "equal", "special", "cold"};
// Any FP4 value, scales near one. Ties: seven different keys. Special: also NaN scales, the largest scale and zero
// keys. Cold: the upper half of the pool has tiny scales, so that the bound of today's chain leaves it out.
__global__ void fill_keys(PackedIndexPage* pool, int pages, int kind) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= pages * 64) return;
    const uint32_t id = kind == Ties ? i % 7 : kind == Equal ? 0 : i, r = mix(i * 77u + 5u) % 100u;
    auto* v = reinterpret_cast<uint32_t*>(pool[i >> 6].values[i & 63]);
    for (int j = 0; j < 16; ++j) v[j] = kind == Special && r < 20 ? 0u : mix(mix(id ^ 77u) + j * 0x9e3779b9u);
    const uint32_t s = mix(id * 31u + 77u);
    for (int j = 0; j < 4; ++j)
        pool[i >> 6].scales[i & 63][j] = kind == Special && r >= 90 ? uint8_t(r < 95 ? 255 : 254)
            : kind == Cold && i >= pages * 32 ? uint8_t(104) : uint8_t(121 + ((s >> (8 * j)) & 255u) % 5);
}

// lctx_pack_iq_bf16_to_mxf4_kernel as in v0.19.0, before the new front shared its code.
__global__ void v019_pack_kernel(
    const __nv_bfloat16* __restrict__ iq_bf16, // [M, 32, 128]
    PackedIndexQuery* __restrict__ iq_packed,  // [M]
    __nv_bfloat16* __restrict__ iq_qdq_out,    // [M, 32, 128] (nullable)
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int h   = tid >> 2; // 0..31
    const int blk = tid & 3;  // 0..3

    const __nv_bfloat16* src = iq_bf16 + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
#if DS41_HAS_PTX92_DEQUANT
    // Contract: iq_bf16 / iq_qdq_out are 16B-aligned [M, 32, 128] BF16 buffers (offset blk*32 = 64B multiple);
    // PackedIndexQuery is alignas(16) (offset blk*16 = 16B multiple).
    const uint4 v0 = ds41::prim::ld_global_nc_u4(src + 0);
    const uint4 v1 = ds41::prim::ld_global_nc_u4(src + 8);
    const uint4 v2 = ds41::prim::ld_global_nc_u4(src + 16);
    const uint4 v3 = ds41::prim::ld_global_nc_u4(src + 24);
    const uint32_t bw[16] = {
        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
    };
    __nv_bfloat162 amax_b2 = ds41::prim::u32_to_bf16x2(0u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax_b2 = __hmax2(amax_b2, __habs2(ds41::prim::u32_to_bf16x2(bw[i])));
    }
    const float2 af = __bfloat1622float2(amax_b2);
    const uint8_t sc_u8 = ds41::prim::ue8m0_from_amax_fp4(fmaxf(af.x, af.y));
    const float inv_sc = lctx_ue8m0_to_inv_float(sc_u8);
    uint32_t pk_w[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float2 f0 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 0]));
        const float2 f1 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 1]));
        const float2 f2 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 2]));
        const float2 f3 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 3]));
        pk_w[g] = ds41::prim::float8_to_fp4_e2m1x8_u32(
            f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc,
            f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
    }
    ds41::prim::st_global_u4(&iq_packed[m].values[h][blk * 16],
                             make_uint4(pk_w[0], pk_w[1], pk_w[2], pk_w[3]));
    iq_packed[m].scales[h][blk] = sc_u8;

    if (iq_qdq_out != nullptr) {
        __nv_bfloat16* dst = iq_qdq_out + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
        ds41::prim::st_global_u4(dst + 0,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[0], sc_u8));
        ds41::prim::st_global_u4(dst + 8,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[1], sc_u8));
        ds41::prim::st_global_u4(dst + 16, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[2], sc_u8));
        ds41::prim::st_global_u4(dst + 24, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[3], sc_u8));
    }
#else
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(src[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint8_t sc_u8 = lctx_ue8m0_from_amax_fp4(amax);
    const float inv_sc  = lctx_ue8m0_to_inv_float(sc_u8);
    const float sc      = lctx_ue8m0_to_float(sc_u8);

    uint8_t pk16[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t n0 = lctx_encode_fp4_e2m1_nibble(vals[2 * i + 0] * inv_sc);
        const uint8_t n1 = lctx_encode_fp4_e2m1_nibble(vals[2 * i + 1] * inv_sc);
        pk16[i] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
    *reinterpret_cast<uint4*>(&iq_packed[m].values[h][blk * 16]) = *reinterpret_cast<const uint4*>(pk16);
    iq_packed[m].scales[h][blk] = sc_u8;

    if (iq_qdq_out != nullptr) {
        __nv_bfloat16* dst = iq_qdq_out + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[2 * i + 0] = __float2bfloat16(lctx_decode_fp4_e2m1_nibble(pk16[i] & 0xFu) * sc);
            dst[2 * i + 1] = __float2bfloat16(lctx_decode_fp4_e2m1_nibble(pk16[i] >> 4) * sc);
        }
    }
#endif
}

struct Data {
    uint8_t *q, *qs, *w[L], *ws[L];
    BF *x, *hw[L];
    float *freqs;
    PackedIndexPage* pool;
    int32_t *tables, *slots, *positions;
    BF* iq;
    PackedIndexQuery* packed;
    float* iw;
    int32_t *top, *top_n, *blocks, *counts, *phys, *split;
    LctxDecodeIndexerWorkspace ws_;

    Data() {
        q = alloc<uint8_t>(Mmax * K);
        qs = alloc<uint8_t>(Mmax * K / 32);
        x = alloc<BF>(Mmax * H);
        fill_bytes(q, Mmax * K, 11, 1);
        fill_bytes(qs, Mmax * K / 32, 12, 2);
        for (int l = 0; l < L; ++l) {
            w[l] = alloc<uint8_t>(size_t(N) * K);
            ws[l] = alloc<uint8_t>(size_t(N) / 32 * K / 32);
            hw[l] = alloc<BF>(kIndexHeads * H);
            fill_bytes(w[l], size_t(N) * K, 100 + l, 1);
            fill_bytes(ws[l], size_t(N) / 32 * K / 32, 200 + l, 2);
        }
        std::vector<float> f(32);
        for (int i = 0; i < 32; ++i) { // the second table of compute_rope_freqs_host()
            const double lb = std::log(double(kRopeThetaCompress)), f1 = std::exp(-lb * 2 * i / 64);
            auto dim = [&](double rot) { return 64 * std::log(kRopeOrigMaxPos / (rot * 2 * M_PI)) / (2 * lb); };
            const double low = std::max(std::floor(dim(kRopeYarnBetaFast)), 0.0);
            const double high = std::min(std::ceil(dim(kRopeYarnBetaSlow)), 63.0);
            const double smooth = 1 - std::min(1.0, std::max(0.0, (i - low) / std::max(high - low, 1e-3)));
            f[i] = float(f1 / kRopeYarnFactor * (1 - smooth) + f1 * smooth);
        }
        freqs = alloc<float>(32);
        put(freqs, f);
        pool = alloc<PackedIndexPage>(PoolPages);
        tables = alloc<int32_t>(size_t(Slots) * kNumKvSources * MaxPages);
        keys(Random);
        slots = alloc<int32_t>(Mmax);
        positions = alloc<int32_t>(Mmax);
        iq = alloc<BF>(Mmax * N);
        packed = alloc<PackedIndexQuery>(Mmax);
        iw = alloc<float>(Mmax * kIndexHeads);
        top = alloc<int32_t>(Mmax * kIndexTopK);
        top_n = alloc<int32_t>(Mmax);
        blocks = alloc<int32_t>(Chains * Mmax * kCandidateTopKBlocks);
        counts = alloc<int32_t>(Chains * Mmax);
        split = alloc<int32_t>(2 * cand::plane_words);
        phys = alloc<int32_t>(Mmax * kIndexTopK);
        ws_.max_M = Mmax;
        ws_.max_c_len = MaxLen;
        ws_.d_ord_scores = alloc<uint32_t>(size_t(Mmax) * MaxLen);
        ws_.d_hist0 = alloc<uint32_t>(Mmax * kLctxRadixBins0);
        ws_.d_hist1 = alloc<uint32_t>(Mmax * kLctxRadixBins1);
        ws_.d_piv_ord = alloc<uint32_t>(Mmax * kLctxMaxPivCand);
        ws_.d_piv_idx = alloc<int32_t>(Mmax * kLctxMaxPivCand);
        ws_.d_out_cnt = alloc<int32_t>(Mmax);
        ws_.d_piv_cnt = alloc<int32_t>(Mmax);
        ws_.d_blk_max = alloc<uint32_t>(size_t(Mmax) * MaxLen / 8);
    }
    // Checks interleave the graphs one layer at a time. Only layer 20's
    // lists must survive another chain's replay. Timed graphs run all eight at once.
    Data chain(int v) const {
        Data d = *this;
        d.blocks += v * Mmax * kCandidateTopKBlocks;
        d.counts += v * Mmax;
        return d;
    }
    // Slot s shares its first 10 s pages with slot 0.
    void keys(int kind) const {
        // Positive head weights give the cold case a positive seed cutoff.
        fill_bytes(x, Mmax * H * 2, 13, kind == Cold ? 4 : 3);
        for (int l = 0; l < L; ++l)
            fill_bytes(hw[l], size_t(kIndexHeads) * H * 2, 300 + l, kind == Cold ? 4 : 3);
        fill_keys<<<PoolPages / 4, 256>>>(pool, PoolPages, kind);
        GPU(cudaGetLastError());
        std::vector<int32_t> t(size_t(Slots) * kNumKvSources * MaxPages);
        for (int s = 0; s < Slots; ++s) for (int k = 0; k < kNumKvSources; ++k) for (int p = 0; p < MaxPages; ++p) {
            const uint32_t x = uint32_t(p) * 7u + (p < 10 * s ? 0 : s) * 2999u + k * 6007u;
            t[(size_t(s) * kNumKvSources + k) * MaxPages + p] =
                kind != Cold ? x % PoolPages : x % (PoolPages / 2) + (p < kDecodeSeedKeys / 64 ? 0 : PoolPages / 2);
        }
        put(tables, t);
    }
};

// Parts of today's chain in order. `parts` cuts it.
enum Part { Query, Pack, Heads, Scale, Select, Rows, Parts };
const char* kPart[Parts] = {"query projection", "query to 4 bits", "head weights", "head weights / 64",
                            "scores and selection", "row lookup"};
void old_chain(const Data& d, int l, int M, int max_len, int parts, cudaStream_t s, int from = 0, bool bound = true) {
    const int layer = kLayers[l], ratio = ratio_of(l), src = source_of(l);
    if (parts > Query && from <= Query)
        decode_fused::rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, kIndexHeadDim>
            <<<dim3(N / 32, 1, 1), 128, 0, s>>>(d.q, d.qs, d.w[l], d.ws[l], d.iq, M, N, K, 0, 0, K, K, 0, N, 0, 0,
                                                d.positions, d.freqs);
    if (parts > Pack && from <= Pack) lctx_pack_iq_bf16_to_mxf4_kernel<<<M, 128, 0, s>>>(d.iq, d.packed, nullptr, M);
    if (parts > Heads && from <= Heads)
        rt_linear_bf16_tc_decode_kernel<false, 0, 1><<<dim3((kIndexHeads + 7) / 8, 1), 128, 0, s>>>(
            d.x, d.hw[l], d.iw, M, kIndexHeads, H, 1.0f, nullptr);
    if (parts > Scale && from <= Scale) launch_scale_index_weights(d.iw, M, s);
    if (parts > Select && layer > kCandidateSourceLayer && max_len > cand::max_keys)
        launch_cand_indexer_mxf4(d.packed, d.iw, d.slots, d.positions, d.tables, d.pool, d.blocks, d.counts,
                                 nullptr, d.split, nullptr, d.split + cand::plane_words, d.top, d.top_n,
                                 M, src, ratio, MaxPages, s);
    else if (parts > Select)
        launch_decode_indexer_mxf4_radix(d.packed, d.iw, d.slots, d.positions, d.tables, d.pool, d.ws_, d.top, d.top_n,
                                         d.blocks, d.counts, M, max_len / ratio, layer, src, ratio, MaxPages, 0, 1,
                                         nullptr, nullptr, s, true, true, pick_lctx_decode_target_qgrp(M), true,
                                         bound && csa2_cert_layer(layer));
    if (parts > Rows) launch_resolve_topk_phys_rows(d.top, d.top_n, d.slots, d.tables, d.phys, M, src, MaxPages, s, true);
    GPU(cudaGetLastError());
}

// Probe the first complete cold page in the longest row outside the timer.
// The screen writes ordinal zero for skipped keys. Even -inf scores above zero.
void check_pruning(const Data& d, int M, int len, cudaStream_t s) {
    auto* page = d.ws_.d_ord_scores + size_t(M - 1) * MaxLen + kDecodeSeedKeys;
    for (int l = 0; l < L; ++l) {
        if (!csa2_cert_layer(kLayers[l]) || len / ratio_of(l) < kDecodeSeedKeys + 64) continue;
        GPU(cudaMemsetAsync(page, 0xff, 64 * sizeof(uint32_t), s));
        old_chain(d, l, M, len, Parts, s);
        GPU(cudaStreamSynchronize(s));
        uint32_t scores[64];
        GPU(cudaMemcpy(scores, page, sizeof(scores), cudaMemcpyDeviceToHost));
        if (std::all_of(scores, scores + 64, [](uint32_t x) { return x == 0; })) return;
    }
    std::fprintf(stderr, "FAIL no cold page pruned at %d tokens, %d rows\n", len, M);
    std::exit(1);
}

// The new chain. mask: kv_search::kFront and kBack. parts: 1 front, 2 score and select, 3 blocks of layer 20.
void new_chain(const Data& d, int l, int M, int max_len, unsigned mask, int parts, cudaStream_t s) {
    const int layer = kLayers[l], ratio = ratio_of(l), src = source_of(l);
    if (!(mask & kv_search::kFront)) old_chain(d, l, M, max_len, Select, s);
    else if (parts > 0) {
        if (!kv_search::front_ok(M, d.q, d.qs, d.w[l], d.ws[l], d.x, d.hw[l])) { std::puts("FAIL front_ok"); std::exit(1); }
        GPU(kv_search::launch_front(d.q, d.qs, d.w[l], d.ws[l], d.x, d.hw[l], d.positions, d.freqs, d.packed, d.iw, M, s));
    }
    if (parts > 1) {
        if (mask & kv_search::kBack)
            GPU(kv_search::launch_back(d.packed, d.iw, d.slots, d.positions, d.tables, d.pool, d.ws_, d.top, d.top_n,
                                       d.counts, d.phys, M, layer, src, ratio, MaxPages, s));
        else old_chain(d, l, M, max_len, Parts, s, Select);
    }
    if (parts > 2 && (mask & kv_search::kBack)) launch_l20_blocks(d.ws_, d.positions, d.blocks, d.counts, M, layer, ratio, s);
    GPU(cudaGetLastError());
}

// Medians of graphs of the eight layers, one graph per variant, in rotation.
template<class F> std::vector<double> time_graphs(cudaStream_t s, int variants, F launch) {
    std::vector<cudaGraphExec_t> exec(variants);
    for (int v = 0; v < variants; ++v) {
        cudaGraph_t g{};
        GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        launch(v);
        GPU(cudaStreamEndCapture(s, &g));
        GPU(cudaGraphInstantiate(&exec[v], g, 0));
        GPU(cudaGraphDestroy(g));
    }
    cudaEvent_t a{}, b{};
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
    std::vector<std::vector<double>> t(variants);
    for (int i = -Warmup; i < Samples; ++i) for (int j = 0; j < variants; ++j) {
        const int v = (i + Warmup + j) % variants;
        float ms = 0;
        GPU(cudaEventRecord(a, s));
        GPU(cudaGraphLaunch(exec[v], s));
        GPU(cudaEventRecord(b, s));
        GPU(cudaEventSynchronize(b));
        GPU(cudaEventElapsedTime(&ms, a, b));
        if (i >= 0) t[v].push_back(ms * 1000.0);
    }
    std::vector<double> m;
    for (auto& x : t) { std::sort(x.begin(), x.end()); m.push_back(x[x.size() / 2]); }
    for (auto e : exec) GPU(cudaGraphExecDestroy(e));
    GPU(cudaEventDestroy(a));
    GPU(cudaEventDestroy(b));
    return m;
}

// Consecutive positions, the last one `last`. Several slots: runs of rows. `spread`: every other slot is much shorter.
void set_rows(const Data& d, int M, int last, int slots, bool spread = false) {
    std::vector<int32_t> s(Mmax), p(Mmax);
    for (int m = 0; m < Mmax; ++m) {
        s[m] = std::min(m, M - 1) * slots / M;
        p[m] = std::max(0, (spread && s[m] & 1 ? last / 3 : last) - (M - 1) + m);
    }
    put(d.slots, s);
    put(d.positions, p);
}

// The result of one layer: everything that a later kernel reads.
struct Result {
    std::vector<uint8_t> packed;
    std::vector<uint32_t> iw, hist;
    std::vector<int32_t> top, top_n, blocks, counts, phys;
    Result(const Data& d, int l, int M) {
        auto get = [](auto& v, const void* p, size_t n) { v.resize(n); GPU(cudaMemcpy(v.data(), p, n * sizeof(v[0]), cudaMemcpyDeviceToHost)); };
        get(packed, d.packed, M * sizeof(PackedIndexQuery));
        get(iw, d.iw, M * kIndexHeads);
        get(hist, d.ws_.d_hist0, Mmax * kLctxRadixBins0);
        get(top, d.top, M * kIndexTopK);
        get(top_n, d.top_n, M);
        get(phys, d.phys, M * kIndexTopK);
        if (kLayers[l] == kCandidateSourceLayer) {
            get(counts, d.counts, M);
            get(blocks, d.blocks, M * kCandidateTopKBlocks);
        }
        // Behind the end of a list any value may stand.
        for (int m = 0; m < M; ++m) {
            for (int i = std::max(0, std::min(top_n[m], kIndexTopK)); i < kIndexTopK; ++i) top[m * kIndexTopK + i] = 0;
            if (!counts.empty()) for (int i = std::max(0, std::min(counts[m], int(kCandidateTopKBlocks))); i < kCandidateTopKBlocks; ++i) blocks[m * kCandidateTopKBlocks + i] = 0;
        }
    }
    const char* differs(const Result& o) const {
        return packed != o.packed ? "query" : iw != o.iw ? "head weights" : top_n != o.top_n ? "list length" : top != o.top ? "list"
             : phys != o.phys ? "pool places" : counts != o.counts ? "block count" : blocks != o.blocks ? "blocks" : hist != o.hist ? "histogram" : nullptr;
    }
};

// Every BF16 value once, random bits, usual values, and a query of the projection.
int check_packer(const Data& d, cudaStream_t s) {
    auto* packed = alloc<PackedIndexQuery>(2 * Mmax);
    auto* back = alloc<BF>(2 * Mmax * N);
    int bad = 0;
    for (int round = 0; round < 40; ++round) {
        if (round < 2) {
            std::vector<uint16_t> all(Mmax * N);
            static_assert(Mmax * N == 32768);
            for (int i = 0; i < Mmax * N; ++i) all[i] = uint16_t(round * 32768 + i);
            GPU(cudaMemcpy(d.iq, all.data(), all.size() * 2, cudaMemcpyHostToDevice));
        } else if (round < 39) fill_bytes(d.iq, Mmax * N * 2, 900 + round, round < 20 ? 0 : 3);
        else old_chain(d, 0, Mmax, 1100, Pack, s);
        lctx_pack_iq_bf16_to_mxf4_kernel<<<Mmax, 128, 0, s>>>(d.iq, packed, back, Mmax);
        v019_pack_kernel<<<Mmax, 128, 0, s>>>(d.iq, packed + Mmax, back + Mmax * N, Mmax);
        GPU(cudaStreamSynchronize(s));
        std::vector<uint8_t> a(2 * Mmax * sizeof(PackedIndexQuery)), b(size_t(2) * Mmax * N * 2);
        GPU(cudaMemcpy(a.data(), packed, a.size(), cudaMemcpyDeviceToHost));
        GPU(cudaMemcpy(b.data(), back, b.size(), cudaMemcpyDeviceToHost));
        bad += !std::equal(a.begin(), a.begin() + a.size() / 2, a.begin() + a.size() / 2) ||
               !std::equal(b.begin(), b.begin() + b.size() / 2, b.begin() + b.size() / 2);
    }
    GPU(cudaFree(packed));
    GPU(cudaFree(back));
    std::printf("packer against v0.19.0: %d of 40 rounds differ\n", bad);
    return bad;
}

int check(Data& d, cudaStream_t s) {
    int bad = check_packer(d, s), cases = 0, long_rows = 0;
    for (const bool behind : {false, true}) {
        std::vector<int> ends;
        auto range = [&](int a, int b) { for (int i = a; i <= b; ++i) ends.push_back(i); };
        if (behind) { range(16384, 16390); range(65530, 65537); range(262143, 262144); range(999990, 1000000); range(MaxLen - 1, MaxLen - 1); }
        else { range(505, 520); range(1015, 1030); range(4090, 4100); range(8191, 8193); range(16376, 16383); ends.push_back(0); }
        for (int M = 1; M <= Mmax; ++M) {
            // One graph per layer and chain. The first length of the range is the one it is captured at.
            cudaGraphExec_t exec[L][Chains];
            const unsigned masks[Chains] = {0, kv_search::kFront, behind ? kv_search::kFront : kv_search::kFront | kv_search::kBack,
                                              0, behind ? kv_search::kFront : kv_search::kBack};
            set_rows(d, M, ends[0], 1);
            for (int l = 0; l < L; ++l) for (int v = 0; v < Chains; ++v) {
                cudaGraph_t g{};
                GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                if (masks[v]) new_chain(d.chain(v), l, M, ends[0] + 1, masks[v], 3, s);
                else old_chain(d.chain(v), l, M, ends[0] + 1, Parts, s, 0, v == 0);
                GPU(cudaStreamEndCapture(s, &g));
                GPU(cudaGraphInstantiate(&exec[l][v], g, 0));
                GPU(cudaGraphDestroy(g));
            }
            for (int kind = 0; kind < KeyKinds; ++kind) {
                d.keys(kind);
                for (const int end : ends) for (const int slots : {1, 3}) {
                    if (slots > M || (behind && slots > 1 && end % 3)) continue;
                    set_rows(d, M, end, slots, kind == Ties);
                    if (kind == Cold && end == 8191 && M == 3 && slots == 1) check_pruning(d, M, end + 1, s);
                    std::vector<int32_t> last_blocks;
                    for (int l = 0; l < L; ++l) {
                        std::vector<Result> r;
                        for (int v = 0; v < Chains; ++v) for (int replay = 0; replay < 2; ++replay) {
                            // Stale values must not matter: a kernel that forgets an output is found here.
                            for (void* p : {(void*)d.top, (void*)d.phys}) GPU(cudaMemsetAsync(p, 0x5a, M * kIndexTopK * 4, s));
                            GPU(cudaMemsetAsync(d.top_n, 0x01, M * 4, s));
                            if (kLayers[l] == kCandidateSourceLayer) {
                                GPU(cudaMemsetAsync(d.chain(v).counts, 0x01, M * 4, s));
                                GPU(cudaMemsetAsync(d.chain(v).blocks, 0x5a, M * kCandidateTopKBlocks * 4, s));
                            }
                            GPU(cudaMemsetAsync(d.packed, 0x33, M * sizeof(PackedIndexQuery), s));
                            GPU(cudaMemsetAsync(d.iw, 0x3c, M * kIndexHeads * 4, s));
                            GPU(cudaMemset2DAsync(d.ws_.d_ord_scores, size_t(MaxLen) * 4, 0xfe, 16384 * 4, M, s));
                            GPU(cudaGraphLaunch(exec[l][v], s));
                            GPU(cudaStreamSynchronize(s));
                            r.emplace_back(d.chain(v), l, M);
                            if (const char* w = r.size() == 1 ? nullptr : r[0].differs(r.back())) {
                                if (bad++ < 20) std::printf("FAIL %s: %s, layer %d, last position %d, %d rows, %d slots, chain %d, replay %d\n",
                                                            w, kKeys[kind], kLayers[l], end, M, slots, v, replay);
                            }
                        }
                        if (*std::max_element(r[0].hist.begin(), r[0].hist.end())) { std::puts("FAIL today's histogram is not zero"); ++bad; }
                        // The longest row ends at 'end'. Check the producer and its four consumers
                        // independently of agreement between chains (both could scan all keys).
                        if (behind && kLayers[l] == kCandidateSourceLayer) {
                            const int n = r[0].counts.back();
                            if (n <= 0 || n > kCandidateTopKBlocks) { std::puts("FAIL layer 20 block count"); return 1; }
                            const auto first = r[0].blocks.begin() + (M - 1) * kCandidateTopKBlocks;
                            last_blocks.assign(first, first + n);
                            if (!std::is_sorted(last_blocks.begin(), last_blocks.end()) || last_blocks.back() != end / kCandidateBlockSize) {
                                std::puts("FAIL layer 20 block order or last block"); return 1;
                            }
                        } else if (behind && kLayers[l] > kCandidateSourceLayer) {
                            const int n = r[0].top_n.back();
                            if (n != std::min(kIndexTopK, cand::visible(int(last_blocks.size()), end + 1))) {
                                std::puts("FAIL candidate list length"); return 1;
                            }
                            for (int i = 0; i < n; ++i) {
                                const int key = r[0].top[(M - 1) * kIndexTopK + i];
                                if (key < 0 || key > end || !std::binary_search(last_blocks.begin(), last_blocks.end(), key / kCandidateBlockSize)) {
                                    std::puts("FAIL key outside layer 20 blocks"); return 1;
                                }
                            }
                        }
                        for (int n : r[0].top_n) long_rows += n == kIndexTopK;
                        ++cases;
                    }
                }
            }
            for (int l = 0; l < L; ++l) for (auto e : exec[l]) GPU(cudaGraphExecDestroy(e));
        }
        std::printf("%s 16,384 tokens: %d cases so far, %d rows with 512 keys, %d differences\n", behind ? "behind" : "below", cases, long_rows, bad);
    }
    d.keys(Random);
    return bad;
}

void time_all(Data& d, cudaStream_t s) {
    const struct { int len, rows, kind; } cases[] = {
        {1100, 1, 0}, {1100, 3, 0}, {4096, 1, 0}, {4096, 3, 0}, {4096, 6, 0}, {8192, 3, Cold}, {16000, 1, 0}, {16000, 3, 0},
        {16000, 3, Cold}, {16000, 6, 0}, {16384, 3, 0}, {65536, 3, 0}, {65536, 3, Cold}, {1000000, 3, 0}, {1000000, 3, Cold}};
    std::printf("us per layer, median of %d replays over all eight layers. Above 16,384 tokens layers 24 to 36 use layer 20's blocks.\n"
                "Raw weights, as on one and two Sparks.\n%-34s", Samples, "tokens/rows (c: cold pages)");
    constexpr int V = Parts + 1 + 3 + 3; // old cut, new cut, old without the page bound, front only, back only
    std::vector<std::vector<double>> all;
    for (const auto& c : cases) {
        std::printf("%8d/%d%s", c.len, c.rows, c.kind ? "c" : " ");
        d.keys(c.kind);
        const bool behind = c.len > cand::max_keys;
        const int capture = behind ? c.len : 1100;
        set_rows(d, c.rows, c.len - 1, 1);
        if (c.kind == Cold) check_pruning(d, c.rows, c.len, s);
        const unsigned both = behind ? kv_search::kFront : kv_search::kFront | kv_search::kBack;
        auto t = time_graphs(s, V, [&](int v) {
            for (int l = 0; l < L; ++l) {
                if (v <= Parts) old_chain(d, l, c.rows, capture, v, s);
                else if (v <= Parts + 3) new_chain(d, l, c.rows, capture, both, v - Parts, s);
                else if (v == V - 3) old_chain(d, l, c.rows, capture, Parts, s, 0, false);
                else new_chain(d, l, c.rows, capture, v == V - 2 || behind ? kv_search::kFront : kv_search::kBack, 3, s);
            }
        });
        for (auto& x : t) x /= L;
        all.push_back(t);
    }
    std::puts("");
    auto line = [&](const char* name, auto f, bool below_only = false) {
        std::printf("%-34s", name);
        for (size_t i = 0; i < all.size(); ++i) {
            const bool behind = cases[i].len > cand::max_keys;
            if (behind && below_only) std::printf("%10s ", "-");
            else std::printf("%10.1f ", f(all[i]));
        }
        std::puts("");
    };
    using T = const std::vector<double>&;
    line("today, whole graph", [](T t) { return t[Parts]; });
    line("  without DS41_LONGCTX_CERT_PRUNE", [](T t) { return t[V - 3]; });
    line("new, whole graph", [](T t) { return t[Parts + 3]; });
    line("new front, today's back", [](T t) { return t[V - 2]; });
    line("today's front, new back", [](T t) { return t[V - 1]; }, true);
    line("empty graph", [](T t) { return t[0]; });
    std::puts("what each kernel adds to a cut graph");
    for (int p = 0; p < Parts; ++p) line(kPart[p], [p](T t) { return t[p + 1] - t[p]; });
    const char* part[] = {"new: front", "new: scores, selection, places", "new: blocks of layer 20, one of 8"};
    for (int p = 0; p < 3; ++p) line(part[p], [p](T t) { return t[Parts + 1 + p] - (p ? t[Parts + p] : t[0]); }, p > 0);
    d.keys(Random);
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) {
    using namespace ds41::runtime;
    const std::string only = argc > 1 ? argv[1] : "";
    ds41::longctx::init_longctx_mxf4_attributes();
    cudaStream_t s{};
    GPU(cudaStreamCreate(&s));
    Data d;
    GPU(cudaDeviceSynchronize());
    int bad = 0;
    if (only != "--time") bad = check(d, s);
    if (only != "--check") time_all(d, s);
    GPU(cudaDeviceSynchronize());
    std::puts(bad ? "FAIL" : only == "--time" ? "timed, not compared" : "PASS");
    return bad ? 1 : 0;
}
