// make test-draft-vocab-gpu on one GB10. The smaller draft vocabulary (DS41_DRAFT_VOCAB) at the shard sizes of one,
// two, three and four nodes, with the shipped kernels: LM head over a plane in another order (src/runtime/16b_lm_head_g16.cuh), draft head
// (16c_dspark_head_g16.cuh), copy of the Markov rows (16d_draft_vocab.cuh) and rollout (include/ds41_dspark_fast_body.cuh).
// Synthetic weights, no model needed, about 4 GB.
//
// The reference is the plane in the order of the ids. For the drafter it reads all rows, and the scores of the dropped
// rows are set to NaN, which both the selection and the rollout leave out. Must hold (exit 1):
//   target    the eight best tokens of the LM head and all logits of its first scan have the same bits and ids
//   head      the same for the logits of the draft head, all rows and kept rows, before and after the refinement
//   rollout   the best candidates of every step have the same ids and the same bits, the drafted tokens are the same, and
//             the mass of the rest differs by rounding only (another split of the sum over the CTAs). With more nodes all
//             shards run here and the reducer merges their packets, with the kept rows on some of them and on all
//   packed    three and four nodes: the copies of the kept rows of the INT8 draft head. Above 8 draft rows, and with Packed7
//             alone, the logits have the same bits as those of the whole INT8 head. With Packed5 in front the drafter
//             refines the best four of each 256 rows, so another cut of the rows refines others. Every logit must have the
//             bits of the scan of its own row or of the INT8 head. The rollout then runs on these copies and must hold as
//             above. Four nodes have this form only: the 4-bit kernels for their shard refuse a plane in another order
//   control   with the ids left in the order of the plane the comparison must fail
// Then times with a cold L2, order a b b a: LM head by the order of the plane, draft head and rollout by the rows.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_dspark_diet_cuda.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/04_prefill_wire_philox.cuh"
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/16_lm_head.cuh"
#include "../src/runtime/16b_lm_head_g16.cuh"
#include "../src/runtime/16c_dspark_head_g16.cuh"
#include "../src/runtime/16d_draft_vocab.cuh"

namespace dv = ds41::draft_vocab;
namespace g16 = ds41::lmhead_g16;
namespace p17 = ds41::dspark_p17f;
namespace gt8 = ds41::gumbel_top8;
using Cand = gt8::RankTop12LseCand;
using Out = gt8::DsparkTop8Out;

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fflush(stdout); \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int H = g16d::K, D = 256, kDepth = 5, kMaxRows = 20, kVocab = dv::kIds;
constexpr int kFlushU4 = 4 << 20; // 64 MiB
int g_bad = 0;

__device__ float noise(uint64_t stream, uint64_t a, uint32_t b) { // unit variance, sum of four uniforms
    const uint64_t u = ds41::cert_p17c::philox_bits52(stream, a, b);
    const int sum = static_cast<int>(u & 8191u) + static_cast<int>((u >> 13) & 8191u) +
                    static_cast<int>((u >> 26) & 8191u) + static_cast<int>((u >> 39) & 8191u);
    return (static_cast<float>(sum) / 8192.0f - 2.0f) * 1.7320508f;
}
__global__ void synth_kernel(__nv_bfloat16* out, int cols, float sd, uint64_t stream) { // one row per CTA
    for (int k = threadIdx.x; k < cols; k += blockDim.x) {
        out[static_cast<size_t>(blockIdx.x) * cols + k] = __float2bfloat16_rn(sd * noise(stream, blockIdx.x, k));
    }
}
// Scores of the rows that are not in `kept_row` become NaN.
__global__ void mask_kernel(float* y, const uint8_t* kept_row, int V, int rows) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(V) * rows; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (!kept_row[i % V]) y[i] = CUDART_NAN_F;
    }
}
__global__ void flush_l2_kernel(uint4* buf) { // the L2 then holds clean lines of something else
    uint32_t sum = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) sum += buf[i].x;
    if (sum == 0xFFFFFFFFu) buf[0].x = sum;
}
struct Inputs { int32_t prev[kMaxRows]; float temp[kMaxRows], top_p[kMaxRows], conf[kMaxRows]; uint64_t seed[kMaxRows], pos[kMaxRows]; };
__global__ void seed_y_kernel(const Out* root, Inputs* in) { // rt_dspark_seed_y_kernel of the engine
    in->prev[1] = root->fork_alt_id >= 0 ? root->fork_alt_id : root->primary_id;
    in->seed[1] = in->seed[0]; in->pos[1] = in->pos[0]; in->temp[1] = in->temp[0]; in->top_p[1] = in->top_p[0];
}

cudaStream_t S;
int g_sms = 48;
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CUDA(cudaMalloc(&p, n * sizeof(T)));
    CUDA(cudaMemsetAsync(p, 0, n * sizeof(T), S)); // everything goes through one stream
    return static_cast<T*>(p);
}
template <class T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void sync() { CUDA(cudaPeekAtLastError()); CUDA(cudaStreamSynchronize(S)); }
void need(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++g_bad; } }

enum Arm { kAll, kSmall, kReference }; // all rows, the kept rows, all rows without the scores of the dropped ones
constexpr int kMaxNodes = 4;
struct Shard {
    int rank, world;
    bool packed; // Form::Packed: no 4-bit plane, copies of the INT8 head instead
    int V, first, ctas;
    int kept_rows = 0;
    std::vector<int32_t> order; // row of the shard behind each row of the plane
    int32_t* ids;
    LmHeadG16View natural{}, plane{};
    dv::Tables small{};
    p17::DsparkHostState whole[2]{}; // packed form: the head of the drafter and the copies of its kept rows, [with Packed5]
    dv::Tables kept_table[2]{};
    dv::PackedTables kept_head[2]{};
    int8_t* raw = nullptr;
    int five = 0; // the comparison reads exact logits, the times need Packed5 in front
    const __nv_bfloat16 *head, *embed;
    uint8_t* kept_row;
    float *row_scale, *mk_sc;
    int8_t* mk_w;
    int32_t* cand = dev<int32_t>(g16d::dg::kCandBytes / 4);
    Cand* part = dev<Cand>(static_cast<size_t>(kMaxRows) * 64);
    float* y[3]; // logits, see Arm

    Shard(int r, int w, bool form_packed, const __nv_bfloat16* all_head, const __nv_bfloat16* all_embed, const __nv_bfloat16* all_mk)
        : rank(r), world(w), packed(form_packed), V(static_cast<int>(tp::vocab_range(r, w).size())), first(static_cast<int>(tp::vocab_range(r, w).first)), ctas(std::min(64, g_sms)), order(dv::shard_order(first, V, kept_rows, form_packed ? dv::kHeadTile : dv::kTile)),
          head(all_head + static_cast<size_t>(first) * H), embed(all_embed) {
        for (float*& p : y) p = dev<float>(static_cast<size_t>(g16d::dg::kMaxRows) * V);
        ids = dev<int32_t>(V);
        CUDA(cudaMemcpyAsync(ids, order.data(), order.size() * sizeof(int32_t), cudaMemcpyHostToDevice, S));
        if (!packed) for (LmHeadG16View* h : {&natural, &plane}) {
            const size_t bytes = static_cast<size_t>(V) * g16::kRowBytes;
            auto *coarse = dev<uint8_t>(bytes), *residual = dev<uint8_t>(bytes);
            auto *b1 = dev<float>(V), *b2 = dev<float>(V);
            h->vocab_local = V; h->vocab_offset = first;
            if (h == &plane) { h->row_ids = ids; h->draft_rows = kept_rows; }
            g16rt::g16_build_kernel<<<V, g16::kBlocks, 0, S>>>(head, coarse, residual, b1, b2, h->row_ids);
            h->coarse = coarse; h->residual = residual; h->bound1 = b1; h->bound2 = b2;
        }
        auto *wn = dev<float>(V), *bd = dev<float>(V);
        auto* w8 = dev<int8_t>(static_cast<size_t>(V) * H);
        row_scale = dev<float>(V); mk_sc = dev<float>(V); mk_w = dev<int8_t>(static_cast<size_t>(V) * D);
        rt_cert_int8_build_kernel<<<V, 256, 0, S>>>(head, w8, row_scale, wn, bd, V, H);
        ds41::dspark_diet_p20a::cuda::launch_quant_mk_head_bf16_to_i8(all_mk, kVocab, first, mk_w, mk_sc, V, D, S);
        sync();
        for (void* p : {static_cast<void*>(wn), static_cast<void*>(bd)}) CUDA(cudaFree(p));
        if (packed) {
            raw = w8;
            for (const int f : {0, 1}) {
                CUDA(p17::prepare_packed7(whole[f], raw, row_scale, V, H, f != 0));
                CUDA(dvoc::build_packed(kept_table[f], kept_head[f], order, kept_rows, raw, row_scale, H, mk_w, mk_sc, D, f != 0, S));
            }
            small = kept_table[0]; // the Markov rows of both are the same
        } else {
            CUDA(cudaFree(w8));
            CUDA(dvoc::build(small, kept_rows, ids, mk_w, mk_sc, row_scale, D, S));
        }
        std::vector<uint8_t> k(static_cast<size_t>(V));
        for (int p = 0; p < kept_rows; ++p) k[static_cast<size_t>(order[static_cast<size_t>(p)])] = 1;
        kept_row = dev<uint8_t>(V);
        CUDA(cudaMemcpyAsync(kept_row, k.data(), k.size(), cudaMemcpyHostToDevice, S));
        sync();
        if (packed) return;
        CUDA(g16d::configure(V));
        CUDA(g16rt::configure(g16::kMaxWideRows, V));
    }
    void release() {
        for (const int f : {0, 1}) { dvoc::release(kept_table[f], kept_head[f]); whole[f].release_packed7(); }
        if (packed) { small = {}; CUDA(cudaFree(raw)); }
        for (const void* p : {static_cast<const void*>(natural.coarse), static_cast<const void*>(natural.residual), static_cast<const void*>(plane.coarse),
                              static_cast<const void*>(plane.residual), static_cast<const void*>(small.block), static_cast<const void*>(mk_w),
                              static_cast<const void*>(y[0]), static_cast<const void*>(y[1]), static_cast<const void*>(y[2])}) CUDA(cudaFree(const_cast<void*>(p)));
    }
    int rows_of(bool kept) const { return kept ? small.rows : V; }

    g16d::Head view(bool kept, bool in_order = false) const { // in_order: the plane of the reference
        g16d::Head h;
        h.coarse = in_order ? natural.coarse : plane.coarse;
        h.bf16 = head;
        h.row_scale = kept ? small.row_scale : row_scale;
        if (!in_order) (kept ? h.row_ids : h.plane_order) = ids;
        h.vocab_local = rows_of(kept);
        h.cand = cand;
        h.sms = g_sms;
        return h;
    }
    void scan(bool kept, const __nv_bfloat16* x, float* y, int m, int cap = -1) const {
        if (!packed) { CUDA(g16d::launch(view(kept), x, y, m, S, cap)); return; }
        const bool ok = kept ? dvoc::launch_head(kept_table[five], kept_head[five], x, y, m, H, S)
            : m <= 8 ? dspark_int8::launch_head_5120<7>(x, nullptr, row_scale, y, m, V, S, whole[five].packed7)
                     : dspark_int8::launch_dspark_int8_head(x, raw, row_scale, y, m, V, H, S);
        CUDA(ok ? cudaPeekAtLastError() : cudaErrorInvalidValue);
    }
    // All rows, but the dropped ones never enter the selection.
    void reference(const __nv_bfloat16* x, float* y, int m) const {
        if (packed) { scan(false, x, y, m); mask_kernel<<<1024, 256, 0, S>>>(y, kept_row, V, m); return; }
        CUDA(g16d::launch(view(false, true), x, y, m, S, 0));
        mask_kernel<<<1024, 256, 0, S>>>(y, kept_row, V, m);
        const int cap = g16d::dg::refine_cap(m);
        g16d::g16d_select_kernel<int><<<m, 512, 0, S>>>(y, cand, cap, V);
        CUDA(g16d::launch_refine(view(false, true), reinterpret_cast<g16d::HeadBf16>(head), x, y, m, S, cap, V));
    }

    // Logits of m rows for all three arms.
    void heads(const __nv_bfloat16* x, int m) const { scan(false, x, y[kAll], m); scan(true, x, y[kSmall], m); reference(x, y[kReference], m); }
    // One step of the chain on this node: `rows` histories of draft position j into d.
    void step(const Inputs* in, Arm arm, int j, int rows, bool two, Cand* d, bool map_ids) const {
        const int k_local = gt8::asym_rank_k_local(rank, world), n = rows_of(arm == kSmall);
        const bool kept = arm == kSmall;
        const p17::RowMap map{ids, first};
        p17::launch_dspark_markov_asym_p17f_part(
            y[arm], in->prev, embed, kVocab, embed, kVocab, in->temp, part, rows, kDepth, j, n, kept ? 0 : first, D, ctas, k_local, S,
            nullptr, 1.0f, 1.0f, two ? 0 : -1, -1, nullptr, nullptr, nullptr, nullptr, kept ? small.mk_w : mk_w,
            kept ? small.mk_sc : mk_sc, nullptr, in->seed, in->pos, 0, p17::mk_keep_rows(n, D, ctas, p17::kDefaultMkL2KeepMib));
        p17::launch_dspark_asym_lse_final_pack_p17f(part, d, rows, ctas, 0, k_local, S, in->seed, in->pos, in->temp, j, 0,
                                                   kept && map_ids ? &map : nullptr);
    }
};

// The chain of the engine over the shards of all nodes: each token is drafted from the one before.
struct Chain {
    std::vector<const Shard*> nodes;
    Cand* packets = dev<Cand>(static_cast<size_t>(kMaxNodes) * kDepth * kMaxRows); // [draft position][node][history]
    Out* out = dev<Out>((kDepth + 1) * kMaxRows);
    Inputs *in = dev<Inputs>(1), h_in{};

    Cand* at(int j, int node, int rows) const { return packets + j * kMaxNodes * kMaxRows + node * rows; }
    void draw(std::mt19937_64& rng) {
        const float temps[] = {0.0f, 0.3f, 0.6f, 1.0f, 1.0f, 1.3f}, top_ps[] = {1.0f, 0.95f, 0.8f};
        for (int b = 0; b < kMaxRows; ++b) {
            h_in.prev[b] = static_cast<int32_t>(rng() % kVocab); h_in.temp[b] = temps[rng() % 6]; h_in.top_p[b] = top_ps[rng() % 3];
            h_in.conf[b] = static_cast<float>(rng() % 1000) * 1e-3f; h_in.seed[b] = rng(); h_in.pos[b] = rng() % 320000;
        }
    }
    void upload() { CUDA(cudaMemcpyAsync(in, &h_in, sizeof(Inputs), cudaMemcpyHostToDevice, S)); }
    void run(const Arm* arms, int chats, int paired, bool map_ids = true) {
        const gt8::Top8SwitchConfig cfg;
        const int world = static_cast<int>(nodes.size());
        for (int j = 0; j < kDepth; ++j) {
            const bool two = j > 0 && j <= paired;
            const int r = two ? 2 : chats;
            if (j == 1 && two) seed_y_kernel<<<1, 1, 0, S>>>(out, in);
            for (int w = 0; w < world; ++w) nodes[static_cast<size_t>(w)]->step(in, arms[w], j, r, two, at(j, w, r), map_ids);
            p17::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<r, 32, 0, S>>>(
                at(j, 0, r), world, in->seed, in->pos, in->temp, in->top_p, in->conf, cfg, j, out, j + 1 < kDepth ? in->prev : nullptr, r,
                j * chats, nullptr, nullptr, nullptr, 0, two ? kDepth + j - 1 : -1);
        }
        CUDA(cudaGetLastError());
    }
};

bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// Form::Packed of DS41_DRAFT_VOCAB: head of the drafter over copies of the kept rows, from the raw INT8 table and from Packed7.
void check_packed(const Shard& s, const __nv_bfloat16* x, uint4* flush, int reps) {
    const size_t V = static_cast<size_t>(s.V);
    auto *raw = dev<int8_t>(V * H);
    auto *wn = dev<float>(V), *bd = dev<float>(V), *sc = dev<float>(V);
    rt_cert_int8_build_kernel<<<s.V, 256, 0, S>>>(s.head, raw, sc, wn, bd, s.V, H);
    sync();
    int n = 0;
    const std::vector<int32_t> ids = dv::shard_order(s.first, s.V, n, dv::kHeadTile);
    p17::DsparkHostState whole{};
    CUDA(p17::prepare_packed7(whole, raw, sc, s.V, H, true));
    const int8_t* unpacked = nullptr; // as on a node where the drafter dropped its raw table
    CUDA(p17::restore_raw_head(whole.packed7, unpacked, S));
    dv::Tables t[2]; dv::PackedTables p[2]; // [with Packed5]
    for (const int five : {0, 1}) CUDA(dvoc::build_packed(t[five], p[five], ids, n, five ? unpacked : raw, sc, H, s.mk_w, s.mk_sc, D, five != 0, S));
    CUDA(cudaFree(const_cast<int8_t*>(unpacked)));
    need(p[0].valid() && p[1].valid() && t[0].rows == n && !p[0].packed7.draft5 && p[1].packed7.draft5 && whole.packed7.draft5, "a copy of the kept rows is missing");
    need(p[1].packed_scale == t[1].row_scale, "the packed rows have the scales of the whole head");

    const auto same_table = [&](const void* a, const void* b, size_t row, const char* what) {
        const auto all = down(static_cast<const uint8_t*>(a), V * row), some = down(static_cast<const uint8_t*>(b), static_cast<size_t>(n) * row);
        long bad = 0;
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) bad += std::memcmp(all.data() + static_cast<size_t>(ids[i]) * row, some.data() + i * row, row) != 0;
        need(bad == 0, what);
    };
    same_table(raw, p[1].w_int8, H, "the copied INT8 rows differ");
    same_table(s.mk_w, t[1].mk_w, D, "the copied Markov rows differ");
    same_table(s.mk_sc, t[1].mk_sc, 4, "the copied Markov scales differ");
    same_table(sc, t[1].row_scale, 4, "the copied scales differ");

    long bad = 0, bad_five = 0, refined = 0, whole_refined = 0, compared = 0;
    for (const int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 20, 33, 40, 56}) {
        const size_t rows = static_cast<size_t>(m), k = static_cast<size_t>(n);
        need(dspark_int8::launch_dspark_int8_head(x, raw, sc, s.y[kReference], m, s.V, H, S), "the INT8 head did not start"); sync();
        const auto exact = down(s.y[kReference], rows * V);
        std::vector<float> all;
        if (m <= 8) {
            need(dspark_int8::launch_head_5120<7>(x, nullptr, sc, s.y[kAll], m, s.V, S, whole.packed7), "the packed head did not start"); sync();
            all = down(s.y[kAll], rows * V);
        }
        for (const int five : {0, 1}) {
            need(dvoc::launch_head(t[five], p[five], x, s.y[kSmall], m, H, S), "the head of the kept rows did not start"); sync();
            const auto y = down(s.y[kSmall], rows * k);
            for (size_t r = 0; r < rows; ++r) for (size_t i = 0; i < k; ++i) {
                const size_t at = r * V + static_cast<size_t>(ids[i]);
                const bool is_exact = same(y[r * k + i], exact[at]);
                ++compared;
                if (!five || m > 8) { bad += !is_exact; continue; }
                refined += is_exact;
                whole_refined += same(all[at], exact[at]);
                bad_five += !is_exact && !same(y[r * k + i], all[at]) && !same(all[at], exact[at]);
            }
        }
    }
    std::printf("packed head, node %d of %d: %d of %d rows kept, %.1f MB of packed copies, %ld logits compared, other bits %ld, with Packed5 %ld; "
                "exact with Packed5: %ld of the kept rows, %ld before\n", s.rank, s.world, n, s.V,
                static_cast<double>(p[1].packed7_bytes + p[1].draft5_bytes) * 1e-6, compared, bad, bad_five, refined, whole_refined);
    need(bad == 0, "the logits of the copied rows have other bits");
    need(bad_five == 0, "a logit is neither the scan of its row nor exact");

    cudaEvent_t e0, e1;
    CUDA(cudaEventCreate(&e0)); CUDA(cudaEventCreate(&e1));
    for (const int m : {5, 8, 20, 40}) {
        std::vector<double> us[2];
        for (int r = -2; r < reps; ++r) for (const int a : {0, 1, 1, 0}) {
            flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(flush);
            CUDA(cudaEventRecord(e0, S));
            if (a) (void)dvoc::launch_head(t[1], p[1], x, s.y[kSmall], m, H, S);
            else if (m <= 8) (void)dspark_int8::launch_head_5120<7>(x, nullptr, sc, s.y[kAll], m, s.V, S, whole.packed7);
            else (void)dspark_int8::launch_dspark_int8_head(x, raw, sc, s.y[kAll], m, s.V, H, S);
            CUDA(cudaEventRecord(e1, S)); sync();
            float ms = 0.0f;
            CUDA(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 0) us[a].push_back(ms * 1e3);
        }
        for (auto& v : us) std::sort(v.begin(), v.end());
        std::printf("time, us: node %d of %d, packed or INT8 draft head at %d rows: %7.1f -> %7.1f\n", s.rank, s.world, m, us[0][us[0].size() / 2], us[1][us[1].size() / 2]);
    }
    for (const int five : {0, 1}) dvoc::release(t[five], p[five]);
    need(!p[0].valid() && t[0].rows == 0, "release leaves a view behind");
    whole.release_packed7();
    for (void* q : {static_cast<void*>(raw), static_cast<void*>(wn), static_cast<void*>(bd), static_cast<void*>(sc)}) CUDA(cudaFree(q));
}

void check_head(const Shard& s, const __nv_bfloat16* x) {
    long bad_scan = 0, bad_ref = 0, bad_all = 0, refined = 0;
    const int counts[] = {1, 3, 5, 8, 9, 16, 20, 33, 56};
    const size_t V = static_cast<size_t>(s.V), n = static_cast<size_t>(s.kept_rows);
    for (const int m : counts) {
        const size_t rows = static_cast<size_t>(m);
        std::vector<float> b[2];
        for (const int cap : {0, -1}) { // scan only, then as shipped
            CUDA(g16d::launch(s.view(false, true), x, s.y[kReference], m, S, cap)); s.scan(false, x, s.y[kAll], m, cap); sync();
            const auto in_order = down(s.y[kReference], rows * V), all = down(s.y[kAll], rows * V);
            for (size_t i = 0; i < all.size(); ++i) bad_all += !same(in_order[i], all[i]);
            if (cap != 0) s.reference(x, s.y[kReference], m);
            s.scan(true, x, s.y[kSmall], m, cap); sync();
            const auto a = down(s.y[kReference], rows * V);
            auto& c = b[cap != 0] = down(s.y[kSmall], rows * n);
            for (size_t r = 0; r < rows; ++r) for (size_t i = 0; i < n; ++i) {
                (cap ? bad_ref : bad_scan) += !same(a[r * V + static_cast<size_t>(s.order[i])], c[r * n + i]);
            }
        }
        for (size_t i = 0; i < b[0].size(); ++i) refined += !same(b[0][i], b[1][i]);
    }
    std::printf("draft head, node %d of %d: %d of %d rows kept, other bits in all rows %ld, in the kept rows %ld after the scan and %ld after the "
                "refinement of %ld\n", s.rank, s.world, s.kept_rows, s.V, bad_all, bad_scan, bad_ref, refined);
    need(bad_all == 0, "the order of the plane changes the logits of the drafter");
    need(bad_scan == 0, "the kept rows have other scores");
    need(bad_ref == 0, "the refined logits differ from the reference");
    need(refined > 100L * static_cast<long>(std::size(counts)), "hardly any logit was refined: the test proves nothing");
}

// The LM head of the main model over the plane in both orders. The exchange of thresholds between nodes does not see the order.
struct Target {
    static constexpr int kTop = 8, kRows = g16::kMaxWideRows;
    const Shard& s;
    struct Buffers {
        size_t scratch_bytes, survivor_bytes;
        void* scratch; int32_t* survivors;
        float *x_norms = dev<float>(kRows), *temps = dev<float>(kRows), *wire = dev<float>(kRows), *gathered = dev<float>(4 * kRows);
        uint64_t *seeds = dev<uint64_t>(kRows), *pos = dev<uint64_t>(kRows);
        unsigned long long *best_lb = dev<unsigned long long>(kRows), *seed_v = dev<unsigned long long>(kRows);
        int32_t *n_surv = dev<int32_t>(kRows), *out_id = dev<int32_t>(kRows * kTop);
        double* out_s = dev<double>(kRows * kTop);
        Buffers() {
            const g16::WideLayout w = g16::wide_layout(kVocab, g_sms);
            scratch_bytes = std::max(g16::scratch_layout(kVocab, g_sms).bytes, w.scratch_bytes);
            survivor_bytes = std::max(g16::survivor_ints(kVocab) * sizeof(int32_t), w.survivor_bytes);
            scratch = dev<uint8_t>(scratch_bytes);
            survivors = reinterpret_cast<int32_t*>(dev<uint8_t>(survivor_bytes));
        }
    };
    static Buffers& buffers() { static Buffers b; return b; }

    g16rt::Pass pass(bool ordered, const __nv_bfloat16* x, int m) const {
        Buffers& b = buffers();
        g16rt::Pass p;
        p.x = x; p.seeds = b.seeds; p.pos = b.pos; p.temps = b.temps; p.head = s.head;
        p.planes = ordered ? s.plane : s.natural; p.ranks = s.world;
        p.x_norms = b.x_norms; p.best_lb = b.best_lb; p.seed_v = b.seed_v; p.n_surv = b.n_surv;
        p.sms = g_sms; // the places in the scratch depend on it
        p.bind_scratch(b.scratch, b.survivors, m);
        p.wire = b.wire; p.gathered = b.gathered; p.out_s = b.out_s; p.out_id = b.out_id; p.out_stride = kTop;
        p.scan_warps = 16; p.stream = S;
        return p;
    }
    void draw(std::mt19937_64& rng, bool sampled) const {
        Buffers& b = buffers();
        const float temps[] = {0.0f, 1.0f, 0.6f, 0.3f};
        std::vector<float> t(kRows); std::vector<uint64_t> sd(kRows), ps(kRows);
        for (int i = 0; i < kRows; ++i) { t[static_cast<size_t>(i)] = sampled ? temps[rng() % 4] : 0.0f; sd[static_cast<size_t>(i)] = rng(); ps[static_cast<size_t>(i)] = rng() % 320000; }
        CUDA(cudaMemcpyAsync(b.temps, t.data(), kRows * sizeof(float), cudaMemcpyHostToDevice, S));
        CUDA(cudaMemcpyAsync(b.seeds, sd.data(), kRows * sizeof(uint64_t), cudaMemcpyHostToDevice, S));
        CUDA(cudaMemcpyAsync(b.pos, ps.data(), kRows * sizeof(uint64_t), cudaMemcpyHostToDevice, S));
        sync();
    }
    void check(const __nv_bfloat16* x) const {
        std::mt19937_64 rng(11);
        Buffers& b = buffers();
        long scans = 0, tokens = 0, compared = 0, moved = 0;
        for (const int m : {1, 2, 3, 5, 6, 8, 9, 13, 16, 17, 24, 32, 40, 48, 56, 64}) for (const bool sampled : {false, true}) for (const int topk : {1, kTop}) {
            draw(rng, sampled);
            std::vector<float> y[2]; std::vector<double> v[2]; std::vector<int32_t> id[2];
            for (const int a : {0, 1}) {
                g16rt::Pass p = pass(a, x, m);
                CUDA(cudaMemsetAsync(b.out_s, 0, sizeof(double) * kRows * kTop, S)); CUDA(cudaMemsetAsync(b.out_id, 0xFF, sizeof(int32_t) * kRows * kTop, S));
                CUDA(g16rt::launch(p, m, topk, nullptr, g16rt::Upto::kScan)); sync();
                y[a] = down(p.y1, static_cast<size_t>(m) * s.V); // the exact scores of a wide pass take its place later
                CUDA(g16rt::launch(p, m, topk, nullptr)); sync();
                v[a] = down(b.out_s, static_cast<size_t>(kRows) * kTop); id[a] = down(b.out_id, static_cast<size_t>(kRows) * kTop);
            }
            const size_t V = static_cast<size_t>(s.V);
            for (size_t i = 0; i < y[0].size(); ++i) scans += !same(y[0][i / V * V + static_cast<size_t>(s.order[i % V])], y[1][i]);
            for (int r = 0; r < m; ++r) for (int k = 0; k < topk; ++k) {
                const size_t i = static_cast<size_t>(r * kTop + k);
                ++compared;
                tokens += id[0][i] != id[1][i] || std::memcmp(&v[0][i], &v[1][i], sizeof(double)) != 0 || id[0][i] < s.first || id[0][i] >= s.first + s.V;
                moved += id[0][i] >= s.first && id[0][i] < s.first + s.V && s.order[static_cast<size_t>(id[0][i] - s.first)] != id[0][i] - s.first;
            }
        }
        std::printf("target, node %d of %d: %ld best tokens compared, %ld other, %ld logits with other bits, %ld of the tokens lie elsewhere in the plane\n",
                    s.rank, s.world, compared, tokens, scans, moved);
        need(tokens == 0 && scans == 0, "the order of the plane changes the LM head");
        need(moved > compared / 2, "hardly any token moved: the test proves nothing");
    }
    void time(const __nv_bfloat16* x, uint4* flush, int reps) const {
        std::mt19937_64 rng(5);
        draw(rng, true);
        cudaEvent_t e0, e1;
        CUDA(cudaEventCreate(&e0)); CUDA(cudaEventCreate(&e1));
        for (const int m : {1, 3, 5, 8, 12, 16, 24, 32, 48, 64}) {
            std::vector<double> t[2];
            for (int r = -2; r < reps; ++r) for (const int a : {0, 1, 1, 0}) {
                flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(flush);
                CUDA(cudaEventRecord(e0, S)); CUDA(g16rt::launch(pass(a, x, m), m, 1, nullptr, g16rt::Upto::kScan)); CUDA(cudaEventRecord(e1, S)); sync();
                float ms = 0.0f;
                CUDA(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= 0) t[a].push_back(ms * 1e3);
            }
            for (auto& v : t) std::sort(v.begin(), v.end());
            std::printf("time, us: node %d of %d, norms and scan of the LM head at %d rows: %7.1f -> %7.1f with the kept rows in front\n", s.rank, s.world, m,
                        t[0][t[0].size() / 2], t[1][t[1].size() / 2]);
        }
    }
};

// Rows of the head with the same weights: the smaller id must win a tie, across the nodes and against the order of the plane.
struct Ties {
    int id[2][2]; // [row of x][two equal rows of the head]
    static int first(int from, bool kept) { while (dv::kept(from) != kept) ++from; return from; }
    Ties() : id{{first(1000, true), first(70000, false)}, {first(20000, false), first(30000, true)}} {}
    void plant(__nv_bfloat16* head, __nv_bfloat16* x) const {
        for (int r = 0; r < 2; ++r) for (__nv_bfloat16* to : {head + static_cast<size_t>(id[r][1]) * H, x + static_cast<size_t>(r) * H}) {
            CUDA(cudaMemcpyAsync(to, head + static_cast<size_t>(id[r][0]) * H, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, S));
        }
    }
};

// Both nodes with the thresholds of each other, as in the engine: the best tokens of the cluster must not depend on the order.
void check_cluster(const std::vector<std::unique_ptr<Shard>>& shards, const Ties& ties, const __nv_bfloat16* x) {
    constexpr int kTop = Target::kTop, kRows = Target::kRows;
    using Best = std::pair<double, int32_t>;
    std::mt19937_64 rng(13);
    Target::Buffers& b = Target::buffers();
    const size_t world = shards.size();
    long compared = 0, other = 0, wrong_tie = 0, empty = 0;
    for (const int m : {1, 2, 3, 5, 8, 11, 16, 17, 32, 48, 64}) for (const bool sampled : {false, true}) for (const int topk : {1, kTop}) {
        Target{*shards[0]}.draw(rng, sampled);
        const size_t rows = static_cast<size_t>(m), top = static_cast<size_t>(topk);
        std::vector<std::vector<Best>> best[2];
        for (const int a : {0, 1}) {
            best[a].resize(rows);
            std::vector<float> wires;
            for (const auto& s : shards) {
                CUDA(g16rt::launch(Target{*s}.pass(a, x, m), m, topk, nullptr, g16rt::Upto::kSeeds)); sync();
                const auto one = down(b.wire, rows);
                wires.insert(wires.end(), one.begin(), one.end());
            }
            const auto exchange = [&](const float*, float* gathered, size_t bytes) {
                return bytes == rows * sizeof(float) && cudaMemcpyAsync(gathered, wires.data(), world * bytes, cudaMemcpyHostToDevice, S) == cudaSuccess;
            };
            for (const auto& s : shards) {
                g16rt::Pass p = Target{*s}.pass(a, x, m);
                if (world == 1) CUDA(g16rt::launch(p, m, topk, nullptr)); else CUDA(g16rt::launch(p, m, topk, exchange));
                sync();
                const auto v = down(b.out_s, static_cast<size_t>(kRows) * kTop); const auto id = down(b.out_id, static_cast<size_t>(kRows) * kTop);
                for (size_t r = 0; r < rows; ++r) for (size_t k = 0; k < top; ++k) {
                    if (v[r * kTop + k] > g16rt::kNone) best[a][r].push_back({v[r * kTop + k], id[r * kTop + k]});
                    else empty += k == 0;
                }
            }
            for (auto& q : best[a]) {
                std::sort(q.begin(), q.end(), [](const Best& i, const Best& j) { return i.first != j.first ? i.first > j.first : i.second < j.second; });
                need(q.size() >= top, "the cluster lost candidates");
                q.resize(top);
            }
        }
        for (size_t r = 0; r < rows; ++r) for (size_t k = 0; k < top; ++k) { ++compared; other += best[0][r][k] != best[1][r][k]; }
        if (!sampled) for (size_t r = 0; r < std::min<size_t>(rows, 2); ++r) wrong_tie += best[1][r][0].second != std::min(ties.id[r][0], ties.id[r][1]);
    }
    std::printf("target, %zu nodes together: %ld best tokens compared, %ld other, %ld ties lost, %ld times a node had no candidate\n", world, compared, other, wrong_tie, empty);
    need(other == 0, "the order of the plane changes the output of the cluster");
    need(wrong_tie == 0, "a tie does not go to the smaller id");
    need(world == 1 || empty > 0, "no node was ever without a candidate: that case is not tested");
}

void check_rollout(Chain& c, const __nv_bfloat16* x, int rounds) {
    const int world = static_cast<int>(c.nodes.size());
    std::mt19937_64 rng(20261226 + world);
    long steps = 0, other_ids = 0, other_bits = 0, other_token = 0, not_finite = 0, control = 0, controls = 0;
    double worst = 0.0;
    const int shapes[][2] = {{1, 0}, {1, 2}, {1, 4}, {2, 0}, {4, 0}, {8, 0}, {11, 0}};
    for (const auto& sh : shapes) {
        for (const Shard* s : c.nodes) s->heads(x, sh[0] * kDepth);
        for (int round = 0; round < rounds; ++round) for (int copies = 1; copies < 1 << world; ++copies) { // bit w: node w reads the kept rows only
            c.draw(rng);
            Arm test[kMaxNodes], ref[kMaxNodes];
            for (int w = 0; w < world; ++w) { test[w] = copies >> w & 1 ? kSmall : kAll; ref[w] = copies >> w & 1 ? kReference : kAll; }
            std::vector<Cand> t[3]; std::vector<Out> o[3];
            for (int a = 0; a < 3; ++a) { // reference, kept rows, the same with rows of the plane instead of ids
                CUDA(cudaMemsetAsync(c.packets, 0, sizeof(Cand) * kMaxNodes * kDepth * kMaxRows, S)); CUDA(cudaMemsetAsync(c.out, 0, sizeof(Out) * (kDepth + 1) * kMaxRows, S));
                c.upload(); c.run(a ? test : ref, sh[0], sh[1], a != 2); sync();
                t[a] = down(c.packets, kMaxNodes * kDepth * kMaxRows); o[a] = down(c.out, (kDepth + 1) * kMaxRows);
            }
            bool wrong = false;
            for (int j = 0; j < kDepth; ++j) for (int w = 0; w < world; ++w) {
                const Shard& s = *c.nodes[static_cast<size_t>(w)];
                const int rows = j > 0 && j <= sh[1] ? 2 : sh[0], k_local = gt8::asym_rank_k_local(w, world);
                for (int r = 0; r < rows; ++r) {
                    const ptrdiff_t i = c.at(j, w, rows) + r - c.packets;
                    const Cand &a = t[0][static_cast<size_t>(i)], &b = t[1][static_cast<size_t>(i)];
                    ++steps;
                    for (int k = 0; k < static_cast<int>(std::size(a.id)); ++k) { // a rank sends k_local candidates, the rest is empty
                        other_ids += a.id[k] != b.id[k] || (k < k_local ? a.id[k] < s.first || a.id[k] >= s.first + s.V : a.id[k] >= 0);
                        other_bits += !same(a.v[k], b.v[k]);
                    }
                    if (std::isfinite(a.res_lse) && std::isfinite(b.res_lse)) worst = std::max(worst, static_cast<double>(std::fabs(a.res_lse - b.res_lse)));
                    else ++not_finite;
                    wrong |= std::memcmp(a.id, t[2][static_cast<size_t>(i)].id, sizeof(int32_t) * static_cast<size_t>(k_local)) != 0;
                }
            }
            for (int i = 0; i < kDepth * sh[0] + sh[1]; ++i) other_token += o[0][static_cast<size_t>(i)].primary_id != o[1][static_cast<size_t>(i)].primary_id;
            control += wrong; ++controls;
        }
    }
    std::printf("rollout, %d nodes%s: %ld steps, other candidates %ld, other candidate bits %ld, other drafts %ld, rest of the mass within %.1e "
                "(log), not finite %ld, control failed %ld of %ld times\n", world, c.nodes[0]->packed ? ", packed head" : "", steps, other_ids, other_bits, other_token, worst, not_finite, control, controls);
    need(other_ids == 0 && other_bits == 0, "the rollout finds other candidates");
    need(other_token == 0, "the rollout drafts other tokens");
    need(not_finite == 0 && worst < 2e-4, "the mass of the rest differs by more than rounding");
    need(control == controls, "the comparison does not notice wrong ids");
}

// One node of the cluster alone, without the exchange. Cache hints as in the engine: the whole table of one node asks for them, the kept rows fit.
void timing(Shard& s, const __nv_bfloat16* x, uint4* flush, int reps) {
    s.five = 1;
    Chain c;
    c.nodes = {&s};
    cudaEvent_t ev[3];
    for (auto& e : ev) CUDA(cudaEventCreate(&e));
    std::mt19937_64 rng(7);
    c.draw(rng);
    for (float& t : c.h_in.temp) t = 1.0f;
    const int shapes[][2] = {{1, 0}, {1, 2}, {2, 0}, {4, 0}, {8, 0}};
    for (const auto& [chats, paired] : shapes) {
        std::vector<double> t[2][3]; // [arm][head, rollout, both]
        for (int r = -2; r < reps; ++r) for (const Arm arm : {kAll, kSmall, kSmall, kAll}) {
            c.upload();
            flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(flush);
            CUDA(cudaEventRecord(ev[0], S)); s.scan(arm == kSmall, x, s.y[arm], kDepth * chats);
            CUDA(cudaEventRecord(ev[1], S)); c.run(&arm, chats, paired);
            CUDA(cudaEventRecord(ev[2], S)); sync();
            for (int i = 0; i < 3; ++i) {
                float ms = 0.0f;
                CUDA(cudaEventElapsedTime(&ms, ev[i % 2], ev[i ? 2 : 1]));
                if (r >= 0) t[arm][i].push_back(ms * 1e3);
            }
        }
        double med[2][3];
        for (int a = 0; a < 2; ++a) for (int i = 0; i < 3; ++i) { std::sort(t[a][i].begin(), t[a][i].end()); med[a][i] = t[a][i][t[a][i].size() / 2]; }
        std::printf("time, us: rows of node %d of %d, reducer of one node, %d draft rows, %d paired: head %7.1f -> %7.1f, rollout %6.1f -> %6.1f, both %7.1f -> %7.1f (%.1f)\n", s.rank,
                    s.world, kDepth * chats, paired, med[0][0], med[1][0], med[0][1], med[1][1], med[0][2], med[1][2], med[1][2] - med[0][2]);
    }
}

int run(int argc, char** argv) { // [rounds of comparisons] [repetitions of a time]
    const int rounds = std::max(1, argc > 1 ? std::atoi(argv[1]) : 12), reps = std::max(1, argc > 2 ? std::atoi(argv[2]) : 40);
    CUDA(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    auto* head = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * H);
    auto *embed = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * D), *mk = dev<__nv_bfloat16>(static_cast<size_t>(kVocab) * D);
    auto* x = dev<__nv_bfloat16>(static_cast<size_t>(Target::kRows) * H);
    auto* flush = dev<uint4>(kFlushU4);
    synth_kernel<<<kVocab, 256, 0, S>>>(head, H, 0.01f, 1u);
    synth_kernel<<<kVocab, 256, 0, S>>>(embed, D, 0.3f, 2u);
    synth_kernel<<<kVocab, 256, 0, S>>>(mk, D, 0.3f, 3u);
    synth_kernel<<<Target::kRows, 256, 0, S>>>(x, H, 3.0f, 4u);
    const Ties ties;
    ties.plant(head, x);
    sync();
    constexpr std::pair<int, bool> kForms[] = {{1, false}, {2, false}, {3, false}, {3, true}, {4, true}}; // [nodes, packed head]
    for (const auto& [world, packed] : kForms) {
        std::vector<std::unique_ptr<Shard>> shards;
        Chain c;
        for (int r = 0; r < world; ++r) { shards.push_back(std::make_unique<Shard>(r, world, packed, head, embed, mk)); c.nodes.push_back(shards.back().get()); }
        if (packed) for (const auto& s : shards) check_packed(*s, x, flush, reps);
        else {
            for (const auto& s : shards) { Target{*s}.check(x); check_head(*s, x); }
            check_cluster(shards, ties, x);
        }
        check_rollout(c, x, rounds);
        for (const auto& s : shards) { if (!packed) Target{*s}.time(x, flush, reps); timing(*s, x, flush, reps); }
        for (const auto& s : shards) s->release();
        std::fflush(stdout);
    }
    std::printf("%s\n", g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}

} // namespace
int draft_vocab_test(int argc, char** argv) { return run(argc, argv); }
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::draft_vocab_test(argc, argv); }
