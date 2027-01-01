// tests/test_early_work_gpu.cu — DS41_EARLY_WORK against the serial order, bit for bit, and its timing
//
// One rank of a TP4 world runs the single-stream loop (verify M rows, accept a prefix, commit, draft
// K=5) through the real runtime and its captured graphs. The collectives are mocks: they wait as long
// as the network would and give each "peer" slot the local bytes with its low bits changed, the same way
// on the GPU ring and on the host links, so a wrong slot, layout or carrier shows up in the bits.
// One exchange gets the true parts of the peers: main_proj of the drafter. A park computes the pending window
// entries with the whole matrix on one rank, so there the shards must give the bits of the whole (checked first).
// The numbers are not model output.
//
//   test_early_work_gpu PACK            every mask against mask 0 (exit 1 on any difference)
//   test_early_work_gpu PACK poison     only the checks that a rolled-back window entry is never read
//   test_early_work_gpu PACK masks 2,31 only these masks, layer 1 rows late (the whole test takes minutes)
//   test_early_work_gpu PACK main_proj  only main_proj, whole against shards
//   test_early_work_gpu l14_wait        both TP2 shards, synthetic weights, no pack
//   EARLY_WORK_BREAK=1 ...              positive control: masks 1 and 15 must fail, the others pass
//   EARLY_WORK_BREAK=2 ...              positive control: wrong peer parts of main_proj too, every mask with bit 2 must fail
//   test_early_work_gpu PACK bench M LATE_US [REPS]   ms/step per mask only, interleaved A..F F..A
//
// With DS41_DSPARK_PREP_FAST=1 the comparison also covers passes of 17 to 63 rows in up to seven slots,
// and `bench` times the wide staged seed (masks +16) as well.
//
// PACK: a rank 0 pack with DSpark (`MINI` packs whose layers alias a few experts are enough).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#define private public // project_dspark_seed_main and its buffers
#include "ds41_tp4_runtime.hpp"
#undef private
#include "ds41_early_work.hpp"
#include "ds41_tp_layout.hpp"

using namespace ds41::runtime;
using ds41::kHiddenSize;
using Clock = std::chrono::steady_clock;

#define DIE(...) do { std::printf(__VA_ARGS__); std::printf("\n"); std::fflush(stdout); std::_Exit(2); } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) DIE("%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(e_)); } while (0)

static double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
static void spin_us(double us) { auto t = Clock::now(); while (us_since(t) < us) {} }
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

__device__ void wait_ns(unsigned ns) {
    unsigned long long a, b;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); } while (b - a < ns);
}
__global__ void net_wait_k(unsigned ns) { wait_ns(ns); }
// Sum of four "ranks": an exact scaling, so the residual stream stays in range.
__global__ void ar_k(float* d, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) d[i] *= 2.0f;
}
__global__ void ag16_k(const uint16_t* in, uint16_t* out, size_t n, unsigned flip) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < 4 * n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = in[i % n] ^ (flip ? uint16_t(i / n) : uint16_t(0));
}

struct Step { // everything the engine can see after a step
    std::vector<int32_t> tok, draft;
    std::vector<double> score;
    std::vector<float> conf;
    uint64_t window = 0;
    // Bits: 1 tokens, 2 scores, 4 drafts, 8 draft confidences, 16 window KV.
    int diff(const Step& o) const {
        return (tok != o.tok) | (score.size() != o.score.size() || std::memcmp(score.data(), o.score.data(), score.size() * 8)) << 1 |
               (draft != o.draft) << 2 | (std::memcmp(conf.data(), o.conf.data(), conf.size() * 4) != 0) << 3 | (window != o.window) << 4;
    }
};

enum Event {
    kNone, kFinishAndPark, kCancelAfterVerify, kCancelBeforeVerify,
    kInvalidate, // the DSpark graphs are dropped while the seed graph runs, before the commit
    kFork,       // the last row is a fork sibling of row 1 (same position) and wins
    kRollback    // one committed row is taken back (a stop string)
};

struct Rig {
    ds41::pack::PackVmmLoader loader;
    Ds41ModelWeights w;
    Ds41Tp4Runtime rt;
    __nv_bfloat16* h_rows[2]{};
    cudaEvent_t ev[2]{};
    cudaStream_t l14_stream = nullptr;
    int host_gathers = 0, ring_gathers = 0, full_rollbacks = 0;
    const int breaks = std::getenv("EARLY_WORK_BREAK") ? std::atoi(std::getenv("EARLY_WORK_BREAK")) : 0;
    const bool broken = breaks == 1; // positive control: one wrong peer slot
    int fwd_rows = 0;                // rows of the running forward, 0 outside
    int true_parts = 0;              // exchanges of main_proj that got the true parts
    int poison = 0; // before the draft after a rollback, overwrite: 1 the rolled-back row's ring entry, 2 a live one
                    // (12 positions back: the rows of this step are still pending in the off arm and would be written again)
    double l1_ready_us = 0, seam_accept_us = 0, seam_plan_us = 0;
    Clock::time_point fwd_t0;

    explicit Rig(const char* pack) {
        std::string err;
        if (!loader.load_file(pack, true)) DIE("load %s", pack);
        if (!w.bind_from_pack(loader, 0, 4, true, &err)) DIE("bind: %s", err.c_str());
        for (int i = 0; i < 2; ++i) { CU(cudaHostAlloc(&h_rows[i], 64 * kEngramFlatDim * 2, 0)); CU(cudaEventCreate(&ev[i])); }
        EngramRuntimeProvider ep;
        ep.fetch_rows = [this](int layer, const int32_t*, const int32_t* tok, const int32_t* pos, int M, __nv_bfloat16* d, cudaStream_t s) {
            const int li = layer == ds41::kEngramLayers[0] ? 0 : 1;
            CU(cudaEventSynchronize(ev[li]));
            if (li == 1) l14_stream = s;
            for (int m = 0; m < M; ++m) {
                uint64_t x = layer * 99991ull + uint64_t(tok[m]) * 131ull + uint64_t(pos[m]) * 17ull + 1;
                for (int i = 0; i < kEngramFlatDim; i += 4) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    for (int j = 0; j < 4; ++j) h_rows[li][size_t(m) * kEngramFlatDim + i + j] = __float2bfloat16((int((x >> (j * 12)) % 2001) - 1000) * 1e-3f);
                }
            }
            if (li == 0) while (us_since(fwd_t0) < l1_ready_us) {}
            CU(cudaMemcpyAsync(d, h_rows[li], size_t(M) * kEngramFlatDim * 2, cudaMemcpyHostToDevice, s));
            CU(cudaEventRecord(ev[li], s));
            return EngramFetchStatus::READY;
        };
        Tp4CommHooks h;
        auto ar = [](float* d, size_t n, cudaStream_t s, uint32_t) {
            net_wait_k<<<1, 1, 0, s>>>(8000 + unsigned(n / 5));  // about 12 us at M=4
            ar_k<<<32, 256, 0, s>>>(d, n);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allreduce_f32 = ar;
        h.allreduce_f32_bf16ag = ar;
        h.allgather_bf16 = [this](const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t s, uint32_t) {
            ++ring_gathers;
            net_wait_k<<<1, 1, 0, s>>>(4000 + unsigned(n / 4));
            // main_proj: 1280 columns a row. A forward also gathers 448 (Q, KV) and 6400 (Engram) for each of its rows,
            // the drafter 448 for each of at most nine, which is no multiple of 1280.
            constexpr size_t kPart = kHiddenSize / 4;
            if (breaks != 2 && (fwd_rows ? n == kPart * size_t(fwd_rows) : n % kPart == 0)) {
                ++true_parts;
                CU(cudaMemcpyAsync(out, in, n * 2, cudaMemcpyDeviceToDevice, s));
                return peer_parts(out, int(n / kPart), s);
            }
            ag16_k<<<32, 256, 0, s>>>(reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out), n, 1u);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allgather_host_small = [this](const void* in, void* out, size_t bytes, uint32_t) {
            ++host_gathers;
            for (int r = 0; r < 4; ++r)
                for (size_t i = 0; i < bytes / 2; ++i)
                    static_cast<uint16_t*>(out)[size_t(r) * (bytes / 2) + i] = static_cast<const uint16_t*>(in)[i] ^ uint16_t(broken && r == 3 ? 2 : r);
            spin_us(15);
            return true;
        };
        h.allgather_decode_bytes = [](const void* in, void* out, size_t bytes, cudaStream_t s) {
            net_wait_k<<<1, 1, 0, s>>>(5000);
            ag16_k<<<4, 256, 0, s>>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), bytes / 2, 0u);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allgather_decode_bytes_graph_capturable = true;
        h.decode_direct_mr_enabled = true; // the flag only: without control pointers the Direct-MR kernels stay off
        h.allreduce_argmax = [](DistributedArgmaxCandidate*, int, uint32_t) { return true; };
        h.is_graph_capturable = true;
        h.graph_max_allreduce_elems = size_t(1) << 22;
        ForwardConfig cfg{};
        cfg.max_slots = 8; cfg.kv_pool_tokens = 16384; cfg.max_batch_tokens = 256;
        if (!rt.init(&w, cfg, h, ep, &err)) DIE("init: %s", err.c_str());
        if (!rt.has_dspark()) DIE("the pack has no DSpark weights");
    }

    // What ranks 1 to 3 would send of main_proj: the same kernel on their rows, from the inputs this rank has just quantised.
    bool peer_parts(__nv_bfloat16* out, int rows, cudaStream_t s) {
        const auto& mp = w.dspark().main_proj;
        for (int r = 1; r < 4; ++r)
            if (debug_linear_fp8_prequant(rt.d_dspark_seed_act_fp8_, rt.d_dspark_seed_act_sc_, mp, out + size_t(r) * rows * (kHiddenSize / 4), true,
                                          rows, kHiddenSize / 4, mp.cols, r * (kHiddenSize / 4), 0, s) != cudaSuccess) return false;
        return true;
    }

    // main_proj whole on one rank against its shards put together: 1 to 64 rows (a verify pass) and 96, 128 (the largest
    // commit), for the shards of 2, 3 and 4 ranks, then the engine's own two paths with everything up to the quantised
    // input of the three KV projections. The weights are plain MXFP8 in every pack: the compressed copies hold other matrices.
    int check_main_proj() {
        const auto& mp = w.dspark().main_proj;
        const int H = kHiddenSize, tap = mp.cols;
        if (mp.packed_only || !mp.weight || mp.rows != H) DIE("main_proj is not a plain matrix");
        __nv_bfloat16 *x, *part; uint8_t *fp8, *sc;
        CU(cudaMalloc(&x, size_t(128) * tap * 2)); CU(cudaMalloc(&part, size_t(128) * H * 2));
        CU(cudaMalloc(&fp8, size_t(128) * tap)); CU(cudaMalloc(&sc, size_t(128) * tap / 32));
        std::vector<uint16_t> hx(size_t(128) * tap), whole, got, piece;
        uint64_t z = 88172645463325252ull;
        for (size_t i = 0; i < hx.size(); ++i) { // all sizes from 2^-8 to 2^7, so that the order of a sum shows
            z ^= z << 13; z ^= z >> 7; z ^= z << 17;
            hx[i] = uint16_t((z & 0x807Fu) | ((119u + unsigned((z >> 20) % 16)) << 7));
        }
        CU(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        const auto read = [&](const void* d, size_t bytes, std::vector<uint16_t>& to) {
            to.resize(bytes / 2); CU(cudaStreamSynchronize(rt.stream())); CU(cudaMemcpy(to.data(), d, bytes, cudaMemcpyDeviceToHost));
        };
        size_t bad[4] = {}, zero = 0, values = 0; int sizes = 0, engine_sizes = 0;
        for (int M = 1; M <= 128; M = M < 64 ? M + 1 : M + 32) {
            ++sizes;
            debug_act_quant_mxfp8(x, fp8, sc, M, tap, rt.stream());
            CU(debug_linear_fp8_prequant(fp8, sc, mp, part, true, M, H, tap, 0, 0, rt.stream()));
            read(part, size_t(M) * H * 2, whole);
            for (uint16_t v : whole) zero += (v & 0x7FFFu) == 0;
            values += whole.size();
            for (int W = 2; W <= 4; ++W)
                for (int r = 0; r < W; ++r) {
                    const auto c = ds41::tp::split_blocks(H, ds41::tp::kScaleBlock, r, W);
                    const int n = int(c.size()), first = int(c.begin());
                    CU(debug_linear_fp8_prequant(fp8, sc, mp, part, true, M, n, tap, first, 0, rt.stream()));
                    read(part, size_t(M) * n * 2, piece);
                    for (int m = 0; m < M; ++m)
                        for (int i = 0; i < n; ++i) bad[W - 2] += piece[size_t(m) * n + i] != whole[size_t(m) * H + first + i];
                }
            const bool sharded = rt.should_shard_dspark_main_proj(M); // above its limit both paths are the same
            if (M <= 64 && !sharded) DIE("main_proj is not split at %d rows", M);
            engine_sizes += sharded;
            // The engine: alone (a park) and over the all-gather (everything else).
            std::string err;
            std::vector<uint16_t> a[3], b[3];
            for (int alone = 1; alone >= 0; --alone) {
                auto& to = alone ? a : b;
                const int before = true_parts;
                if (!rt.project_dspark_seed_main(x, M, &err, alone != 0)) DIE("main_proj: %s", err.c_str());
                read(rt.d_dspark_seed_x_, size_t(M) * H * 2, to[0]);
                read(rt.d_dspark_seed_act_fp8_, size_t(M) * H, to[1]);
                read(rt.d_dspark_seed_act_sc_, size_t(M) * H / 32, to[2]);
                if (breaks != 2 && true_parts - before != int(!alone && sharded)) DIE("main_proj, %d rows: the path is not the expected one", M);
            }
            for (int k = 0; k < 3; ++k) for (size_t i = 0; i < a[k].size(); ++i) bad[3] += a[k][i] != b[k][i];
        }
        CU(cudaFree(x)); CU(cudaFree(part)); CU(cudaFree(fp8)); CU(cudaFree(sc));
        const bool ok = !bad[0] && !bad[1] && !bad[2] && (bad[3] == 0) == (breaks != 2) && zero < values / 100;
        std::printf("main_proj whole against shards, %d row counts, %zu values (%zu zero): 2 ranks %zu differ, 3 ranks %zu, 4 ranks %zu; the engine's two paths, %d row counts, %zu%s %s\n",
                    sizes, values, zero, bad[0], bad[1], bad[2], engine_sizes, bad[3], breaks == 2 ? " (must differ)" : "", ok ? "ok" : "FAIL");
        std::fflush(stdout);
        return !ok;
    }

    // Decode steps after a 40-token prompt. rows[i] verify rows: up to 9 (K = 8) in slot 0, of which
    // acc[i] are kept, the rest in the side slots, up to 9 each, of which about half are kept. Only
    // slot 0 is drafted. Slot 2 is left to the fork siblings.
    static constexpr int kSideSlots[6] = {1, 3, 4, 5, 6, 7};
    static constexpr int kMaxTestRows = 9 * 7;
    std::vector<Step> run(unsigned mask, const std::vector<int>& rows, const std::vector<int>& acc, const std::vector<int>& events,
                          bool state, double* ms) {
        std::string err;
        rt.debug_set_early_work(mask);
        auto prefill = [&](int slot, int n, int salt) {
            std::vector<int32_t> s(n, slot), t(n), p(n);
            for (int i = 0; i < n; ++i) { t[i] = (i * 7919 + 13 + salt) % 120000; p[i] = i; }
            if (!rt.kv_pool().reset_slot(slot)) DIE("reset");
            rt.reset_dspark_window_slot(slot);
            ForwardOutput fo{};
            fo.lm_head_last_row_only = true;
            fwd_rows = n;
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), n, nullptr, &fo, nullptr, nullptr, &err, uint32_t(n))) DIE("prefill: %s", err.c_str());
            fwd_rows = 0;
        };
        // A slot reset leaves old entries in the window rings. The drafter never reads them, but the hash does.
        for (int l = 0; l < ds41::kDsparkLayers; ++l)
            CU(cudaMemset(const_cast<__nv_bfloat16*>(rt.d_dspark_win_kv(l)), 0, 2 * size_t(ds41::kSwaWindow) * ds41::kHeadDim * 2));
        const int n_side = std::max(1, (*std::max_element(rows.begin(), rows.end()) - 9 + 8) / 9);
        if (n_side > 6) DIE("at most %d rows", kMaxTestRows);
        for (int i = 0; i < n_side; ++i) prefill(kSideSlots[i], 40, 0);
        prefill(0, 40, 0);
        int32_t last = 17, base = 40, base1[6] = {40, 40, 40, 40, 40, 40};
        // Live window entries per slot, as Ds41Tp4Runtime counts them: the last `live` positions. A rolled-back
        // row leaves the window, and with it the 128 positions older entry its ring slot held before.
        int live = 40, live1[6] = {40, 40, 40, 40, 40, 40};
        constexpr int K = 5;
        int32_t draft[16]{}; float conf[16]{};
        ds41::SampleParams sp{1234u, 0.0f, 1.0f, 0};
        auto do_draft = [&]() {
            const int32_t slot = 0, anchor = base - 1;
            if (!rt.draft_dspark_block(&slot, &last, &anchor, 1, K, &sp, 0.0, draft, &err, conf)) DIE("draft: %s", err.c_str());
        };
        auto observe = [&](const ForwardOutput& f) {
            Step st;
            for (auto& x : f.sampled) { st.tok.push_back(x.token_id); st.score.push_back(x.best_score); }
            st.draft.assign(draft, draft + K); st.conf.assign(conf, conf + K);
            CU(cudaDeviceSynchronize());
            constexpr int W = ds41::kSwaWindow, H = ds41::kHeadDim;
            std::vector<uint16_t> win(8 * size_t(W) * H); // all slots
            for (int l = 0; l < ds41::kDsparkLayers; ++l) {
                CU(cudaMemcpy(win.data(), rt.d_dspark_win_kv(l), win.size() * 2, cudaMemcpyDeviceToHost));
                for (int i = -1; i < n_side; ++i) {
                    const int slot = i < 0 ? 0 : kSideSlots[i], end = i < 0 ? base : base1[i];
                    for (int q = end - (i < 0 ? live : live1[i]); q < end; ++q)
                        st.window = fnv(win.data() + (size_t(slot) * W + q % W) * H, H * 2, st.window + 1);
                }
            }
            return st;
        };
        do_draft();
        std::vector<Step> out;
        auto t0 = Clock::now();
        int timed = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            const int M = rows[i], m0 = std::min(M, 9), keep = std::min(acc[i], m0), n_used = (M - m0 + 8) / 9;
            const auto side_rows = [&](int j) { return std::min(9, M - m0 - 9 * j); }; // j < n_used
            if (ms && i == 2) { CU(cudaDeviceSynchronize()); t0 = Clock::now(); }
            if (ms && i >= 2) ++timed;
            std::vector<int32_t> vs(M, 0), vt(M), vp(M);
            std::vector<ds41::SampleParams> vsp(M, sp);
            for (int m = 0; m < M; ++m) {
                const int j = (m - m0) / 9;
                vs[m] = m < m0 ? 0 : kSideSlots[j];
                vp[m] = m < m0 ? base + m : base1[j] + (m - m0) % 9;
                vt[m] = m == 0 ? last : (m <= std::min(K, m0 - 1) ? draft[m - 1] : (vp[m] * 31 + m * 977) % 120000);
            }
            const int ev = events.empty() ? kNone : events[i];
            if (ev == kCancelBeforeVerify) { // the draft is thrown away while its seam prefetch may still run
                prefill(0, 43, 5 + int(i));
                base = live = 43; last = 21;
                do_draft();
                for (int m = 0; m < m0; ++m) { vp[m] = base + m; vt[m] = m == 0 ? last : (m <= K ? draft[m - 1] : (vp[m] * 31 + m * 977) % 120000); }
            }
            const bool fork = ev == kFork && M >= 3 && M <= 9;
            if (fork) {
                const int fslot = 2, j = 0, len = 1;
                vs[M - 1] = fslot; vp[M - 1] = base + 1; vt[M - 1] = (vt[1] + 7) % 120000;
                if (!rt.kv_pool().prepare_fork_slots(0, 1, &fslot, base, &j, rt.stream(), &len)) DIE("prepare fork");
            }
            spin_us(seam_plan_us);
            if (!rt.kv_pool().snapshot_slot_for_spec(0, m0 - 1 - int(fork), rt.stream())) DIE("snapshot");
            for (int j = 0; j < n_used; ++j)
                if (!rt.kv_pool().snapshot_slot_for_spec(kSideSlots[j], side_rows(j) - 1, rt.stream())) DIE("snapshot");
            ForwardOutput f{};
            fwd_t0 = Clock::now(); fwd_rows = M;
            if (!rt.forward_tokens(vs.data(), vt.data(), vp.data(), M, vsp.data(), &f, nullptr, nullptr, &err)) DIE("verify M=%d: %s", M, err.c_str());
            fwd_rows = 0;
            if (ev == kInvalidate) rt.debug_invalidate_dspark_graphs();
            spin_us(seam_accept_us);
            if (fork) { // as exec_finish_fork_locked: primary row 0, then the sibling row
                if (!rt.kv_pool().finish_fork_slots(0, 0, rt.stream(), 1) || !rt.commit_slot_tap_from_batch(0, M - 1, &err)) DIE("finish fork: %s", err.c_str());
                rt.truncate_dspark_window_slot(0, base + 1);
                const int32_t fs[2] = {0, 0}, fr[2] = {0, M - 1}, fp[2] = {base, base + 1};
                if (!rt.commit_dspark_window_from_batch(fs, fr, fp, 2, &err, true)) DIE("fork commit: %s", err.c_str());
                rt.reset_dspark_window_slot(2);
                base += 2; live = std::min(live + 2, ds41::kSwaWindow);
                last = f.sampled[M - 1].token_id;
                do_draft();
                if (state) out.push_back(observe(f));
                continue;
            }
            if (ev == kCancelAfterVerify) { // nothing is committed: the staged seed must not leak into the next request
                prefill(0, 41, 9 + int(i));
                base = live = 41; last = 33;
                for (int j = 0; j < n_used; ++j) prefill(kSideSlots[j], 40, 3), base1[j] = live1[j] = 40;
                do_draft();
                if (state) out.push_back(observe(f));
                continue;
            }
            std::vector<int32_t> cr, cp, cs;
            auto finish = [&](int slot, int first, int b0, int n) {
                if (!rt.commit_slot_tap_from_batch(slot, first + n - 1, &err) || !rt.kv_pool().truncate_slot(slot, b0 + n, rt.stream()))
                    DIE("truncate: %s", err.c_str());
                rt.truncate_dspark_window_slot(slot, b0 + n);
                for (int k = 0; k < n; ++k) { cs.push_back(slot); cr.push_back(first + k); cp.push_back(b0 + k); }
            };
            finish(0, 0, base, keep);
            for (int j = 0; j < n_used; ++j) finish(kSideSlots[j], m0 + 9 * j, base1[j], (side_rows(j) + 1) / 2);
            if (!rt.commit_dspark_window_from_batch(cs.data(), cr.data(), cp.data(), int(cs.size()), &err, true)) DIE("commit: %s", err.c_str());
            for (int j = 0; j < n_used; ++j) {
                const int n = (side_rows(j) + 1) / 2;
                base1[j] += n; live1[j] = std::min(live1[j] + n, ds41::kSwaWindow);
            }
            base += keep; live = std::min(live + keep, ds41::kSwaWindow);
            last = f.sampled[keep - 1].token_id;
            if (ev == kRollback && keep >= 2) {
                if (!rt.commit_slot_tap_from_batch(0, keep - 2, &err) || !rt.kv_pool().truncate_slot(0, base - 1, rt.stream())) DIE("rollback: %s", err.c_str());
                rt.truncate_dspark_window_slot(0, base - 1);
                --base; --live;
                if (live == ds41::kSwaWindow - 1) ++full_rollbacks;
                if (poison) {
                    CU(cudaStreamSynchronize(rt.stream()));
                    for (int l = 0; l < ds41::kDsparkLayers; ++l)
                        CU(cudaMemset(const_cast<__nv_bfloat16*>(rt.d_dspark_win_kv(l)) + size_t((base - (poison == 2 ? 12 : 0)) % ds41::kSwaWindow) * ds41::kHeadDim, 0x45, ds41::kHeadDim * 2));
                }
                last = f.sampled[keep - 2].token_id;
            }
            if (ev == kFinishAndPark) { // the request ends here, is parked, and a follow-up restores it
                SlotStateCheckpoint snap;
                if (!rt.checkpoint_slot_state(0, snap, &err) || !rt.restore_slot_state(0, snap, &err)) DIE("park: %s", err.c_str());
            }
            do_draft();
            if (state) out.push_back(observe(f));
        }
        if (ms) { CU(cudaDeviceSynchronize()); *ms = us_since(t0) / 1000.0 / timed; }
        return out;
    }
};

// Real projection and join with a mock peer. A graph stands in for B and publishes a proxy hint.
__global__ void fill_wkv(uint8_t* w, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        w[i] = 0x20 + ((i ^ (i >> 12) ^ (i >> 21)) & 31);
}

static void check_l14(int rank) {
    constexpr int N = kEngramKvOutDim, K = kEngramFlatDim;
    uint8_t *w, *sc;
    CU(cudaMalloc(&w, N * K)); CU(cudaMalloc(&sc, N * K / 1024));
    fill_wkv<<<512, 256>>>(w, N * K);
    CU(cudaMemset(sc, 121, N * K / 1024));
    CU(cudaDeviceSynchronize());
    Ds41ModelWeights weights;
    weights.set_manual_global(rank, 2, {}, {}, {}, 0);
    LayerWeights lw{};
    lw.engram.wkv = {w, sc, N, K};
    weights.set_manual_layer(14, lw);
    Ds41Tp4Runtime rt;
    rt.weights_ = &weights;
    rt.tp_policy_ = ds41::tp::tp_feature_policy(weights.world_size());
    CU(cudaStreamCreateWithFlags(&rt.stream_, cudaStreamNonBlocking));
    std::string err;
    if (!rt.init_early_work(&err)) DIE("init: %s", err.c_str());
    rt.sharded_max_m_ = 16;
    CU(cudaMalloc(&rt.d_engram_rows_l14_, 16 * K * 2));
    CU(cudaMalloc(&rt.d_sharded_ag_tx_, 16 * N));
    CU(cudaMalloc(&rt.d_sharded_ag_buf_, 16 * N * 2));
    rt.comm_.decode_direct_mr_enabled = true;
    rt.comm_.allgather_bf16 = [](const __nv_bfloat16*, __nv_bfloat16*, size_t, cudaStream_t, uint32_t) { return false; };
    bool corrupt = false;
    uint32_t next = rt.comm_seq_;
    rt.comm_.allgather_host_small = [&](const void* src, void* dst, size_t bytes, uint32_t seq) {
        if (seq != next++) return false;
        auto* p = static_cast<uint16_t*>(dst);
        std::memcpy(p + rank * (bytes / 2), src, bytes);
        for (size_t i = 0; i < bytes / 2; ++i)
            p[(1 - rank) * (bytes / 2) + i] = static_cast<const uint16_t*>(src)[i] ^ 1u;
        if (corrupt) p[(1 - rank) * (bytes / 2)] ^= 1u;
        return true;
    };
    struct Hint { std::atomic<uint64_t>* word; uint64_t value; } hint{&rt.tp2_proxy_.opened_, 0};
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CU(cudaStreamBeginCapture(rt.stream_, cudaStreamCaptureModeThreadLocal));
    net_wait_k<<<1, 1, 0, rt.stream_>>>(200000);
    CU(cudaLaunchHostFunc(rt.stream_, [](void* arg) {
        const auto& h = *static_cast<Hint*>(arg);
        h.word->store(h.value, std::memory_order_release);
    }, &hint));
    net_wait_k<<<1, 1, 0, rt.stream_>>>(300000);
    CU(cudaStreamEndCapture(rt.stream_, &graph));
    CU(cudaGraphInstantiate(&exec, graph, 0));
    for (int M : {1, 3, 5, 9, 16}) {
        if (!rt.early_l14_active(M, true)) DIE("L14 inactive");
        const auto run = [&](uint32_t layer, bool flip) {
            corrupt = flip;
            const uint32_t seq = next;
            hint.value = (uint64_t{seq} << 32) | (layer << 16) | (layer < 11);
            CU(cudaMemsetAsync(rt.d_engram_kv_l14_, 0xa5, M * N * 2, rt.stream_));
            CU(cudaEventRecord(rt.ev_early_fork_, rt.stream_));
            CU(cudaStreamWaitEvent(rt.s_early_, rt.ev_early_fork_, 0));
            CU(cudaGraphLaunch(exec, rt.stream_));
            for (int m = 0; m < M; ++m)
                CU(cudaMemsetAsync(rt.d_engram_rows_l14_ + m * K, 0x30 + m, K * 2, rt.s_early_));
            if (!rt.run_engram_l14_early(M, layer != 0, seq - 1, &err) || next != seq + 1) DIE("L14: %s", err.c_str());
            CU(cudaMemcpyAsync(rt.d_sharded_ag_buf_, rt.d_engram_kv_l14_, M * N * 2, cudaMemcpyDeviceToDevice, rt.stream_));
            CU(cudaStreamSynchronize(rt.stream_));
            std::vector<uint16_t> out(M * N);
            CU(cudaMemcpy(out.data(), rt.d_sharded_ag_buf_, M * N * 2, cudaMemcpyDeviceToHost));
            return out;
        };
        const auto ref = run(0, false);
        const uint16_t local = ref[rank * (N / 2)];
        if (!local || local == 0xa5a5 || (local & 0x7f80u) == 0x7f80u) DIE("invalid reference");
        if (run(3, false) != ref || run(11, false) != ref || run(8, true) == ref) DIE("L14 rank=%d M=%d", rank, M);
    }
    const auto& s = rt.early_work_stats();
    if (s.l14 != 20 || s.l14_miss != 10 || s.l14_deadline != 5 || s.l14_aborted) DIE("L14 counters");
    CU(cudaGraphExecDestroy(exec)); CU(cudaGraphDestroy(graph));
    CU(cudaFree(sc)); CU(cudaFree(w));
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "l14_wait")) {
        check_l14(0); check_l14(1);
        std::puts("L14 wait PASS");
        return 0;
    }
    if (argc < 2) { std::printf("usage: %s PACK [bench M LATE_US [REPS]]\n", argv[0]); return 2; }
    Rig rig(argv[1]);
    int bad = 0;
    const bool wide = (ds41::early_work::mask() & ds41::early_work::kSeedWide) != 0u; // DS41_DSPARK_PREP_FAST=1
    const bool bench = argc > 4 && !std::strcmp(argv[2], "bench");
    if (!bench) {
    bad += rig.check_main_proj();
    const auto arg = [&](const char* name) { return argc > 2 && !std::strcmp(argv[2], name); };
    if (arg("main_proj")) { std::printf("%s\n", bad ? "FAILED" : "PASSED"); std::fflush(stdout); std::_Exit(bad ? 1 : 0); }
    const bool some_masks = arg("masks") && argc > 3;
    const int parts0 = rig.true_parts;
    const bool poison_only = arg("poison");
    // Every M = 1..16 with one row kept, about half, and all; then 17 and 18 (above the limit). The
    // other passes repeat it with one of the six events on every third step.
    std::vector<int> rows, acc, events;
    for (int pass = 0; pass < 4; ++pass)
        for (int M = 1; M <= 18; ++M)
            for (int k = 0; k < 3; ++k) {
                const int m0 = std::min(M, 9);
                rows.push_back(M); acc.push_back(k == 0 ? 1 : (k == 1 ? (m0 + 1) / 2 : m0));
                events.push_back(pass && k == (M + pass) % 3 ? 1 + (M + 2 * pass) % 6 : 0);
            }
    // Then one long request without a cancel: rollbacks with a full 128-entry window.
    rows.push_back(9); acc.push_back(9); events.push_back(kCancelAfterVerify);
    for (int i = 0; i < 60; ++i) { rows.push_back(3 + i % 7); acc.push_back(3 + i % 7); events.push_back(i % 3 == 2 ? kRollback : kNone); }
    if (wide) { // every bucket of the draft prologue above 16 rows, with and without events
        int i = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int M : {17, 20, 24, 28, 31, 32, 33, 40, 48, 56, 63})
                for (int keep : {1, 5, 9}) {
                    rows.push_back(M); acc.push_back(keep);
                    events.push_back(pass && ++i % 3 == 0 ? (i % 2 ? kCancelAfterVerify : kInvalidate) : kNone);
                }
    }
    const auto ref = rig.run(0u, rows, acc, events, true, nullptr);
    std::printf("%d rollbacks with a full window\n", rig.full_rollbacks);
    if (rig.full_rollbacks < 5) { std::printf("too few rollbacks with a full window\n"); ++bad; }
    for (int what : {1, 2}) {
        if (some_masks) break;
        rig.poison = what;
        const auto got = rig.run(0u, rows, acc, events, true, nullptr);
        int n = 0; // scores, drafts and confidences only: the hash would see the overwritten live entry itself
        for (size_t i = 0; i < ref.size(); ++i) n += (got[i].diff(ref[i]) & 15) != 0;
        const bool ok = what == 1 ? n == 0 : n > 0;
        std::printf("mask 0, %s entry overwritten: output of %d of %zu steps differs, expected %s %s\n",
                    what == 1 ? "rolled-back" : "live", n, ref.size(), what == 1 ? "none" : "some", ok ? "ok" : "FAIL");
        bad += !ok;
    }
    rig.poison = 0;
    int finite = 0;
    for (auto& s : ref) for (double v : s.score) finite += std::isfinite(v);
    std::printf("reference: %zu steps, %d finite scores, tokens of step 5:", ref.size(), finite);
    for (int t : ref[5].tok) std::printf(" %d", t);
    std::printf("\n"); std::fflush(stdout);
    // Mask 0 comes first: it is the control. If it differs, the loop itself does not repeat.
    std::vector<unsigned> masks = {0u, 1u, 2u, 4u, 8u, 15u};
    if (wide) masks.insert(masks.end(), {18u, 31u});
    if (some_masks) {
        masks.clear();
        for (const char* q = argv[3]; *q; q += *q == ',') { char* e; masks.push_back(unsigned(std::strtoul(q, &e, 10))); if (e == q) DIE("masks: %s", argv[3]); q = e; }
    }
    for (unsigned mask : masks) {
        if (poison_only) break;
        for (double late : {0.0, 900.0}) {
            if (some_masks && late == 0.0) continue;
            rig.host_gathers = 0; rig.l1_ready_us = late;
            const auto s0 = rig.rt.early_work_stats();
            const auto got = rig.run(mask, rows, acc, events, true, nullptr);
            int diff = 0, first = -1, what = 0;
            for (size_t i = 0; i < ref.size(); ++i) if (const int d = got[i].diff(ref[i])) { if (!diff++) first = int(i); what |= d; }
            const auto& s1 = rig.rt.early_work_stats();
            uint64_t l14 = 0, seeds = 0, commits = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const bool seed = rows[i] >= 2 && rows[i] <= ds41::early_work::seed_row_limit(mask);
                l14 += (mask & 1u) && rows[i] <= ds41::early_work::kMaxRows;
                seeds += seed;
                commits += seed && events[i] != kCancelAfterVerify;
            }
            const bool path = s1.l14 - s0.l14 >= l14 && s1.seeds - s0.seeds == seeds && s1.staged_commits - s0.staged_commits == commits &&
                              ((s1.prefetches != s0.prefetches) == ((mask & 12u) != 0u)) && (rig.host_gathers != 0) == ((mask & 1u) != 0u);
            std::printf("mask %2u, layer 1 rows at %4.0f us: %d of %zu steps differ%s | ran: L14 %llu/%llu, seeds %llu/%llu, staged commits %llu/%llu, prefetches %llu %s\n",
                        mask, late, diff, ref.size(),
                        diff ? (" (first " + std::to_string(first) + ", fields " + std::to_string(what) + ")").c_str() : "",
                        (unsigned long long)(s1.l14 - s0.l14), (unsigned long long)l14, (unsigned long long)(s1.seeds - s0.seeds), (unsigned long long)seeds,
                        (unsigned long long)(s1.staged_commits - s0.staged_commits), (unsigned long long)commits,
                        (unsigned long long)(s1.prefetches - s0.prefetches), (diff || !path) ? "FAIL" : "ok");
            std::fflush(stdout);
            bad += diff != 0 || !path;
        }
    }
    // A graph calls the exchange once, when it is captured: at least one per row count of the staged seed.
    std::printf("%d exchanges of main_proj got the true parts\n", rig.true_parts - parts0);
    if (rig.breaks != 2 && rig.true_parts - parts0 < 16) { std::printf("too few FAIL\n"); ++bad; }
    }
    if (bench) {
        std::vector<unsigned> masks = {0, 1, 2, 4, 8, 15};
        if (wide) masks.insert(masks.end(), {18, 31});
        const size_t N = masks.size();
        const int M = std::atoi(argv[3]), reps = argc > 5 ? std::atoi(argv[5]) : 8;
        rig.l1_ready_us = std::atof(argv[4]); rig.seam_accept_us = 60; rig.seam_plan_us = 60;
        const std::vector<int> r(40, M), a(40, std::max(1, M / 2));
        std::vector<std::vector<double>> v(N);
        for (int rep = 0; rep <= reps; ++rep)
            for (size_t k = 0; k < N; ++k) {
                const size_t j = rep & 1 ? N - 1 - k : k;
                double ms = 0; rig.run(masks[j], r, a, {}, false, &ms);
                if (rep) v[j].push_back(ms); // rep 0 captures the graphs
            }
        for (auto& x : v) std::sort(x.begin(), x.end());
        const double b = v[0][v[0].size() / 2];
        std::printf("M=%d layer 1 rows at %.0f us, %d reps of 38 steps\n", M, rig.l1_ready_us, reps);
        for (size_t j = 0; j < N; ++j) {
            const auto& x = v[j];
            std::printf("  mask %2u  %.3f ms  %+.3f  (iqr %.3f, min %.3f)\n", masks[j], x[x.size() / 2], x[x.size() / 2] - b,
                        x[x.size() * 3 / 4] - x[x.size() / 4], x[0]);
        }
        std::fflush(stdout);
        std::_Exit(0);
    }
    std::printf("%s\n", bad ? "FAILED" : "PASSED: every mask gives the bits of the serial order");
    std::fflush(stdout);
    std::_Exit(bad ? 1 : 0);
}
