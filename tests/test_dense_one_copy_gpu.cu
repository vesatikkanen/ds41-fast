// tests/test_dense_one_copy_gpu.cu: the packed dense matrices for prefill (DS41_DENSE_ONE_COPY) on one GB10
//
//   test_dense_one_copy_gpu --weights dense8.bin [--copies 8]
//
//   unpack   every byte of a matrix that is packed and unpacked again, without gaps and with a longer row (one half of
//            wo_b next to the other). Nothing outside of the rows changes.
//   rows     the packed kernels of a decode step against the prefill kernels, for the 1 to 48 rows of one call and with the
//            flags that prefill uses. They must give the same bytes, or prefill may not use them.
//   order    a recorded graph that unpacks three layers is replayed again and again. In between another stream and the same
//            one unpack and read other layers. Every reader must find its own layer.
//   start    a matrix that fails its check stops the start, also if the draft model packs afterwards. If one half of a
//            matrix does not pack, the other half does not stay packed either.
//
// The first two with the whole matrices of one node and with the half that each of two nodes reads.
// dense8.bin holds, layer after layer, wq_b, wo_a, wo_b and shared W2, weights then scales, in the shape of one node.
// The launchers are the shipped ones: the test compiles the part of the runtime that has them.
// Exit code: 0 all bytes equal, 1 a difference, 2 a CUDA error, 3 no weights.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_dense_one_copy.cuh"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"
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
} // namespace
} // namespace ds41::runtime

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace ds41::runtime::one_copy_test {
namespace one = ds41::dense_one;
namespace z2b = ds41::z2b;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

using BF    = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
constexpr int H = kHiddenSize, Q = kQLoraRank, OR = kOLoraRank, GK = 4096, MaxM = 48;
cudaStream_t s{};
int bad = 0;

template <class T> struct Buf {
    T* p{}; size_t n;
    explicit Buf(size_t c) : n(c) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
};

// Random activations: E4M3 without NaN, block scales over nine powers of two.
__global__ void fill(uint8_t* p, size_t n, unsigned seed, bool scales) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = scales ? uint8_t(119 + x % 9) : uint8_t((x & 128) | ((x >> 8) % 127));
    }
}

struct Matrix {
    int rows, cols;
    Bytes hw, hs;
    Buf<uint8_t> w, sw;
    z2b::Z2bDeviceTensor z{};
    Matrix(int r, int c) : rows(r), cols(c), hw(size_t(r) * c), hs(hw.size() / 1024), w(hw.size()), sw(hs.size()) {}
    ~Matrix() { z2b::free_z2b_tensor(z); }
    void read(FILE* f) {
        if (std::fread(hw.data(), 1, hw.size(), f) != hw.size() || std::fread(hs.data(), 1, hs.size(), f) != hs.size()) {
            std::fprintf(stderr, "short weights file\n"); std::exit(3);
        }
        place();
    }
    void cut(const Matrix& from, int row, int col) {
        for (int r = 0; r < rows; ++r) std::memcpy(&hw[size_t(r) * cols], &from.hw[size_t(row + r) * from.cols + col], cols);
        for (int r = 0; r < rows / 32; ++r) std::memcpy(&hs[size_t(r) * cols / 32], &from.hs[size_t(row / 32 + r) * from.cols / 32 + col / 32], cols / 32);
        place();
    }
    void place() {
        GPU(cudaMemcpy(w.p, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(sw.p, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        z2b::free_z2b_tensor(z);
        z2b::Z2bBlob b;
        if (!z2b::encode_mxfp8(hw.data(), hs.data(), rows, cols, z2b::ScaleMode::Block32x32Raw8, z2b::Z2bEncodeOptions{}, b) || !b.compressed) {
            std::fprintf(stderr, "a matrix does not pack\n"); std::exit(3);
        }
        GPU(z2b::upload_z2b_tensor(b, z));
        GPU(cudaDeviceSynchronize()); // the kernels run on another stream
    }
    Fp8WeightView raw() const {
        Fp8WeightView v{};
        v.weight = w.p; v.scale = sw.p; v.rows = rows; v.cols = cols;
        return v;
    }
};

void unpack(const char* name, int copy, const Matrix& m) {
    for (const int gap : {0, 64, m.cols}) {
        const size_t stride = size_t(m.cols) + gap, bytes = stride * m.rows + 4096;
        Buf<uint8_t> out(bytes);
        GPU(cudaMemsetAsync(out.p, 0x5a, bytes, s));
        GPU(one::launch_unpack(m.z.view, out.p + 2048, uint32_t(stride), s));
        GPU(cudaStreamSynchronize(s));
        Bytes got(bytes);
        GPU(cudaMemcpy(got.data(), out.p, bytes, cudaMemcpyDeviceToHost));
        size_t wrong = 0, outside = 0;
        for (size_t i = 0; i < bytes; ++i) {
            const size_t at = i - 2048, r = at / stride, c = at % stride;
            const bool in = i >= 2048 && at < stride * m.rows && c < size_t(m.cols);
            wrong   += in && got[i] != m.hw[r * m.cols + c];
            outside += !in && got[i] != 0x5a;
        }
        if (wrong || outside) { ++bad; std::printf("[FAIL] unpack %s copy %d gap %d: %zu bytes differ, %zu outside\n", name, copy, gap, wrong, outside); }
    }
}

struct Out { void* p; size_t row; };
Bytes read(const std::vector<Out>& outs, int m) {
    GPU(cudaStreamSynchronize(s));
    Bytes all;
    for (const auto& o : outs) {
        const size_t at = all.size();
        all.resize(at + o.row * m);
        GPU(cudaMemcpy(all.data() + at, o.p, o.row * m, cudaMemcpyDeviceToHost));
    }
    return all;
}

struct Four { Matrix qb, oa, ob, w2; };

int compared = 0;

// `heads`: 64 on one node, 32 on each of two.
void rows(int layer, int heads, const Four& f) {
    static Buf<uint8_t> aq(size_t(MaxM) * Q), saq(aq.n / 32), ao(size_t(MaxM) * 8 * GK), sao(ao.n / 32), ab(size_t(MaxM) * 8 * OR), sab(ab.n / 32),
                        a2(size_t(MaxM) * kMoeInterSize), sa2(a2.n / 32), om(size_t(MaxM) * 8 * OR), som(om.n / 32);
    static Buf<BF> oq(size_t(MaxM) * 64 * kHeadDim), scratch(size_t(MaxM) * 8 * OR);
    static Buf<uint32_t> ctr(8 * OR / 32);
    static Buf<float> fo(size_t(MaxM) * H), freq(32);
    static Buf<int32_t> pos(MaxM);
    std::vector<int32_t> hp(MaxM);
    std::vector<float> hf(32);
    for (int i = 0; i < MaxM; ++i) hp[i] = 4711 + i;
    for (int i = 0; i < 32; ++i) hf[i] = float(std::pow(10000., -i / 32.));
    GPU(cudaMemcpy(pos.p, hp.data(), pos.n * 4, cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(freq.p, hf.data(), freq.n * 4, cudaMemcpyHostToDevice));
    GPU(cudaMemsetAsync(ctr.p, 0, ctr.n * 4, s));
    unsigned seed = 41u + 100u * unsigned(layer);
    for (auto* b : {&aq, &ao, &ab, &a2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, false);
    for (auto* b : {&saq, &sao, &sab, &sa2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, true);
    const int groups = heads / 8;
    GPU(cudaDeviceSynchronize()); // the copies above are on another stream
    for (int m = 1; m <= MaxM; ++m) {
        const auto compare = [&](const char* name, const std::vector<Out>& outs, auto prefill, auto packed) {
            for (const auto& o : outs) GPU(cudaMemsetAsync(o.p, 0x5a, o.row * m, s));
            GPU(prefill());
            const Bytes ref = read(outs, m);
            for (const auto& o : outs) GPU(cudaMemsetAsync(o.p, 0xa5, o.row * m, s));
            if (const cudaError_t e = packed(); e != cudaSuccess) {
                if (e != cudaErrorNotSupported) GPU(e);
                (void)cudaGetLastError();
                ++bad;
                std::printf("[FAIL] %s, %d heads, layer %d, %d rows: no packed kernel takes it\n", name, heads, layer, m);
                return;
            }
            const Bytes got = read(outs, m);
            size_t d = 0;
            for (size_t i = 0; i < got.size(); ++i) d += got[i] != ref[i];
            ++compared;
            if (d) { ++bad; std::printf("[FAIL] %s, %d heads, layer %d, %d rows: %zu of %zu bytes differ from prefill\n", name, heads, layer, m, d, got.size()); }
        };
        constexpr bool pdl = false; // as packed_prefill
        compare("wq_b", {{oq.p, size_t(heads) * kHeadDim * 2}},
            [&] { return ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(aq.p, saq.p, f.qb.w.p, f.qb.sw.p, oq.p, pos.p, freq.p, m, heads * kHeadDim, Q, 0, s); },
            [&] { return z2b::launch_z2b_rope_bf16_decode<kHeadDim>(aq.p, saq.p, f.qb.z.view, oq.p, m, pos.p, freq.p, pdl, true, s); });
        compare("wo_a", {{om.p, size_t(groups) * OR}, {som.p, size_t(groups) * OR / 32}},
            [&] { return ds41::prefill_attn_opt::launch_prefill_wo_a_quant(ao.p, sao.p, f.oa.w.p, f.oa.sw.p, om.p, som.p, m, OR, GK, groups, groups * GK, GK, groups * OR, OR, 0, OR, s); },
            [&] { return z2b::launch_z2b_wo_a_fp8_decode(ao.p, sao.p, f.oa.z.view, scratch.p, ctr.p, om.p, som.p, m, OR, groups, pdl, s); });
        compare("wo_b", {{fo.p, size_t(H) * 4}},
            [&] { return launch_linear_fp8_prequant(ab.p, sab.p, f.ob.raw(), fo.p, false, m, H, groups * OR, 0, 0, s, 1, 0, 0, 0, 0, 0, nullptr, nullptr, false, true); },
            [&] { z2b::Z2bDecodeLaunchConfig cfg{}; cfg.enable_pdl = pdl; return z2b::launch_linear_z2b_mxfp8_decode(ab.p, sab.p, f.ob.z.view, fo.p, m, cfg, s); });
        compare("shared W2", {{fo.p, size_t(H) * 4}},
            [&] { return launch_linear_fp8_prequant(a2.p, sa2.p, f.w2.raw(), fo.p, false, m, H, f.w2.cols, 0, 0, s, 1, 0, 0, 0, 0, 0, nullptr, nullptr, false, true); },
            [&] { return z2b::launch_z2b_shared_w2_decode(a2.p, sa2.p, f.w2.z.view, fo.p, m, pdl, ds41::decode_fused::decode_tide_enabled(), nullptr, nullptr, {}, s); });
    }
}

// ---- order ---------------------------------------------------------------------------------------------------------
// Holds the stream back, so that a kernel on another one overtakes it if nothing makes that one wait.
__global__ void spin(uint32_t us) {
    const uint64_t end = clock64() + uint64_t(us) * 2000u;
    while (clock64() < end) {}
}

void order(const Four& a, const Four& b, const Four& b0, const Four& b1) {
    const auto kinds = [](const Four& f) { return std::array<const Matrix*, one::kKinds>{&f.qb, &f.oa, &f.ob, &f.w2}; };
    one::Layout l{};
    for (int k = 0; k < one::kKinds; ++k) { l.at[size_t(k)] = l.bytes; l.bytes += kinds(a)[size_t(k)]->hw.size(); }
    one::Unpacker u;
    GPU(u.init(l));
    std::array<std::array<const uint8_t*, one::kKinds>, 3> want{}; // layer 0: a. Layer 1: b. Layer 2: b from two halves.
    for (int k = 0; k < one::kKinds; ++k) {
        const size_t  i  = size_t(k);
        const Matrix &ma = *kinds(a)[i], &mb = *kinds(b)[i], &h0 = *kinds(b0)[i], &h1 = *kinds(b1)[i];
        const auto    whole = [](const Matrix& m) { one::Packed p{}; p.block[0].view = m.z.view; p.n = 1; p.row_bytes = uint32_t(m.cols); return p; };
        u.packed[0][i] = whole(ma);
        u.packed[1][i] = whole(mb);
        one::Packed two{};
        two.block[0].view = h0.z.view;
        two.block[1]      = {h1.z.view, h1.cols == mb.cols ? h0.hw.size() : size_t(h0.cols)};
        two.n             = 2;
        two.row_bytes     = uint32_t(mb.cols);
        u.packed[2][i]    = two;
        want[0][i] = ma.w.p;
        want[1][i] = want[2][i] = mb.w.p;
    }
    cudaStream_t side{};
    cudaEvent_t  join{};
    GPU(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    GPU(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    Buf<uint32_t> wrong(1);
    GPU(cudaMemset(wrong.p, 0, 4));
    int reads = 0;
    const auto use = [&](int layer, int group, cudaStream_t st) {
        GPU(u.need(layer, group, st));
        spin<<<1, 1, 0, st>>>(700);
        for (int k = 0; k < one::kKinds; ++k) {
            if (one::group_of(k) != group) continue;
            const Matrix& m = *kinds(a)[size_t(k)];
            one::count_differences_kernel<<<1024, 256, 0, st>>>(reinterpret_cast<const uint4*>(u.place(k)), uint32_t(m.cols) / 16u,
                reinterpret_cast<const uint4*>(want[size_t(layer)][size_t(k)]), uint32_t(m.cols) / 16u, uint32_t(m.rows), wrong.p);
        }
        GPU(cudaGetLastError());
        u.launched(group, st);
        ++reads;
    };
    cudaGraph_t     g{};
    cudaGraphExec_t e{};
    GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int L = 0; L < 3; ++L) for (int group = 0; group < one::kGroups; ++group) use(L, group, s);
    GPU(cudaStreamEndCapture(s, &g));
    GPU(cudaGraphInstantiate(&e, g, 0));
    // The main stream unpacks early, as dense_ahead(), and a reader on the other stream comes before that has happened. First it
    // reads the same layer: it must not read before the unpacking. Then another one: the unpacking must not come behind it.
    int early = 0;
    const auto unpack_early = [&](int layer, uint32_t us) {
        spin<<<1, 1, 0, s>>>(us);
        GPU(cudaGetLastError());
        GPU(u.need(layer, one::kAttn, s));
        ++early;
    };
    for (int i = 0; i < 12; ++i) {
        const int layer = i & 1; // other bytes than the layer before
        use(1 - layer, one::kAttn, s);
        unpack_early(layer, i % 4 < 2 ? 3000 : 300);
        const int next = i % 4 < 2 ? layer : 1 - layer;
        use(next, one::kAttn, side);
        GPU(cudaEventRecord(join, s)); // once more when the early unpacking is over: it must not have come later
        GPU(cudaStreamWaitEvent(side, join, 0));
        use(next, one::kAttn, side);
    }
    std::mt19937 rng(2027);
    for (int round = 0; round < 80; ++round) {
        const int before = int(rng() % 4u);
        for (int i = 0; i < before; ++i) use(int(rng() % 3u), int(rng() % 2u), rng() % 2u ? side : s);
        // From round 40 on, as dense_ahead(): the main stream unpacks a layer before anybody asks for it. What comes next: a
        // reader of this or another layer on either stream, a decode pass without a graph, or the graph.
        if (round >= 40 && rng() % 4u) {
            unpack_early(int(rng() % 3u), 700);
            if (rng() % 3u == 0u) u.graph_ran(s); // also called if no graph takes the pass
            if (rng() % 2u) use(int(rng() % 3u), one::kAttn, rng() % 2u ? side : s);
        }
        GPU(cudaEventRecord(join, side)); // the runtime joins its side stream before every graph
        GPU(cudaStreamWaitEvent(s, join, 0));
        GPU(cudaGraphLaunch(e, s));
        u.graph_ran(s);
        // A decode pass in between. The replay leaves layer 2 behind, and the next reader may be on the other stream.
        use(int(rng() % 3u), int(rng() % 2u), rng() % 4u ? side : s);
    }
    GPU(cudaStreamSynchronize(s));
    GPU(cudaStreamSynchronize(side));
    uint32_t n = 0;
    GPU(cudaMemcpy(&n, wrong.p, 4, cudaMemcpyDeviceToHost));
    if (n) { ++bad; std::printf("[FAIL] order: %u words of 16 bytes differ\n", n); }
    std::printf("order: 80 replays of a graph with 6 unpackings, %d reads in between, %d times a layer was asked for early, %u wrong words\n", reads - 6, early, n);
    GPU(cudaGraphExecDestroy(e));
    GPU(cudaGraphDestroy(g));
    GPU(cudaEventDestroy(join));
    GPU(cudaStreamDestroy(side));
}

// ---- start ---------------------------------------------------------------------------------------------------------
struct Model {
    int                         world, own;
    std::array<LayerWeights, 2> layers{};
    Ds41DsparkWeights           draft{};
    int  rank() const { return own; }
    int  world_size() const { return world; }
    bool has_layer(int L) const { return L < 2; }
    bool has_dspark() const { return true; }
    const LayerWeights&      layer(int L) const { return layers[size_t(L)]; }
    const Ds41DsparkWeights& dspark() const { return draft; }
};
// The product's packer, which gets one block with a wrong bit in the last raw byte.
struct Broken final : one::Packer {
    int left; // so many blocks are good
    int drops[2][one::kKinds] = {}; // first halves that went back
    Broken(one::HostStore& s_, one::Unpacker& u, int good) : one::Packer(s_, u), left(good) {}
    bool packed(int L, z2b::Z2bMatrixKind k, uint64_t at, const z2b::Z2bView& v, const uint8_t* raw, cudaStream_t st) noexcept override {
        if (left-- == 0) {
            uint8_t* const last = const_cast<uint8_t*>(raw) + size_t(v.N) * v.K - 1u;
            uint8_t        x    = 0u;
            GPU(cudaMemcpyAsync(&x, last, 1u, cudaMemcpyDeviceToHost, st));
            GPU(cudaStreamSynchronize(st));
            GPU(cudaMemsetAsync(last, x ^ 1u, 1u, st));
        }
        return one::Packer::packed(L, k, at, v, raw, st);
    }
    void dropped(int L, z2b::Z2bMatrixKind k, const void* blob) noexcept override {
        for (int i = 0; i < one::kKinds; ++i) drops[L][i] += one::kMatrixKind[i] == k;
        one::Packer::dropped(L, k, blob);
    }
};
// One start of layers 0 and 1, from the loader's sink to the last raw matrix.
struct Start {
    Model               m;
    one::HostStore      store;
    one::Unpacker       u;
    z2b::RuntimeBridge  zb;
    std::vector<void*>  owned;
    std::vector<one::Id> ids;
    uint64_t            raw = 0u;
    uint32_t            packed = 0u;
    bool                ok = false;
    int                 drops[2][one::kKinds];
    const Four*         of[2];
    static const Matrix& matrix(const Four& f, int k) { return k == one::kWqB ? f.qb : k == one::kWoA ? f.oa : k == one::kWoB ? f.ob : f.w2; }
    static Fp8WeightView& view(LayerWeights& l, int k) { return k == one::kWqB ? l.wq_b : k == one::kWoA ? l.wo_a : k == one::kWoB ? l.wo_b : l.shared_w2; }

    Start(const Four& a, const Four& b, int world, int rank, int good, const z2b::Z2bRuntimeConfig& z) : m{world, rank}, of{&a, &b} {
        static const char* const kNames[] = {"attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w2"};
        for (int L = 0; L < 2; ++L) {
            LayerWeights& lw = m.layers[size_t(L)];
            lw.bound = true;
            for (int k = 0; k < one::kKinds; ++k) {
                const Matrix& w = matrix(*of[L], k);
                pack::TensorEntry e{};
                std::snprintf(e.name, sizeof(e.name), "layers.%d.%s.weight", L, kNames[k]);
                e.dtype = pack::DTYPE_F8_E4M3; e.ndim = 2; e.shape[0] = uint64_t(w.rows); e.shape[1] = uint64_t(w.cols); e.data_nbytes = w.hw.size();
                if (!store.wants(e) || !store.absorb(e, 0u, w.hw.data(), w.hw.size())) { std::fprintf(stderr, "the store refuses %s\n", e.name); std::exit(3); }
                Fp8WeightView& v = view(lw, k);
                v = w.raw();
                v.weight = nullptr;
                store.connect(L, k, {&v.weight, &v.packed_only});
            }
            lw.shared_w1 = of[L]->w2.raw();
            std::swap(lw.shared_w1.rows, lw.shared_w1.cols);
        }
        store.loaded();
        auto& d = m.draft.layers[0]; // the draft model packs in any case
        m.draft.bound = d.bound = true;
        m.draft.num_layers = 1;
        d.wq_b = a.qb.raw(); d.wo_a = a.oa.raw(); d.wo_b = a.ob.raw();
        owned.reserve(8); ids.reserve(8);
        GPU(u.init(one::layout_of(store)));
        Broken packer(store, u, good);
        GPU(packer.init());
        struct { int start_layer = 0, end_layer = 2; } cfg;
        ok = zb.init_from_runtime_weights(m, cfg, H, kIndexHeads * kIndexHeadDim, Q, [](int) noexcept { return false; }, s, z, &packer);
        packed = packer.matrices;
        std::memcpy(drops, packer.drops, sizeof(drops));
        ok = packer.right(ok, zb.stats().disabled_by_error);
        if (ok) GPU(one::place_rest(store, u, owned, ids, raw));
    }
    ~Start() { for (void* p : owned) cudaFree(p); }
    // Each matrix is packed as a whole, in memory and unpacks to its bytes, or it is raw with all of its bytes. -1: neither.
    int kind_of_memory(int L, int k) {
        const Matrix&        w = matrix(*of[L], k);
        const Fp8WeightView& v = view(m.layers[size_t(L)], k);
        const one::Packed&   p = u.matrix(L, k);
        const uint8_t*       at = nullptr;
        if (v.packed_only) {
            for (int i = 0; i < p.n; ++i) if (!zb.holds(L, one::kMatrixKind[k], i == 1, p.block[size_t(i)].view)) return -1;
            if (p.bytes() != w.hw.size() || one::is_set(v.weight)) return -1;
            GPU(u.need(L, one::group_of(k), s));
            u.launched(one::group_of(k), s);
            at = u.place(k);
        } else {
            if (p.n != 0 || !one::is_set(v.weight) || zb.holds_any(L, one::kMatrixKind[k])) return -1;
            at = v.weight;
        }
        Bytes got(w.hw.size());
        GPU(cudaStreamSynchronize(s));
        GPU(cudaMemcpy(got.data(), at, got.size(), cudaMemcpyDeviceToHost));
        return got == w.hw ? int(v.packed_only) : -1;
    }
};

void start(const Four& a, const Four& b) {
    z2b::Z2bRuntimeConfig z{};
    z.min_free_ram_mib = 1024u;
    const auto check = [&](bool good, const char* what, int n) {
        if (!good) { ++bad; std::printf("[FAIL] start: %s (%d)\n", what, n); }
    };
    for (const int good : {-1, 0, 3, 7}) {
        Start t(a, b, 1, 0, good, z);
        check(t.ok == (good < 0), good < 0 ? "all matrices are good, but it fails" : "a matrix differs, but the start goes on", good);
        for (int i = 0; i < 8 && t.ok; ++i) check(t.kind_of_memory(i / 4, i % 4) == 1, "a matrix is not packed", i);
        if (good < 0) check(t.packed == 8u && t.zb.dspark_active() && t.raw == 0u, "the counts are wrong", int(t.packed));
    }
    // Two nodes, and a limit between the two halves of one matrix: its first half packs, the second does not.
    int split = 0;
    for (int k = 0; k < one::kSharedW2; ++k) {
        double ratio[2];
        for (const int half : {0, 1}) {
            const Matrix& w  = Start::matrix(a, k);
            const bool    ob = k == one::kWoB;
            Matrix        x(ob ? w.rows : w.rows / 2, ob ? w.cols / 2 : w.cols);
            x.cut(w, ob ? 0 : half * x.rows, ob ? half * x.cols : 0);
            ratio[half] = double(x.z.bytes) / double(x.hw.size() + x.hs.size());
        }
        z.max_size_ratio = (ratio[0] + ratio[1]) / 2;
        Start t(a, b, 2, ratio[0] < ratio[1] ? 0 : 1, -1, z);
        check(t.ok, "one half does not pack, and the start fails", k);
        if (!t.ok) continue;
        check(t.kind_of_memory(0, k) == 0, "the matrix with one half that packs is not raw", k);
        check(t.drops[0][k] == 1, "the half that packed did not go back", t.drops[0][k]);
        uint64_t raw = 0u, small = 0u;
        uint32_t packed = 0u;
        for (int i = 0; i < 8; ++i) {
            const int how = t.kind_of_memory(i / 4, i % 4);
            check(how >= 0, "a matrix is neither packed nor raw", i);
            const Matrix& w = Start::matrix(*t.of[i / 4], i % 4);
            if (how != 1) { raw += w.hw.size(); continue; }
            ++packed;
            small += w.hw.size() + w.hs.size();
        }
        const size_t blobs = t.zb.stats().z2b_bytes_total; // a half that is not needed leaves no hole
        check(t.u.blobs.bytes() == 0u || (t.u.blobs.used() >= blobs && t.u.blobs.used() < blobs + 16u * 4096u), "the packed matrices do not lie one behind the other", k);
        t.u.blobs.give_back_rest();
        check(t.u.blobs.bytes() != 0u, "the packed matrices have no range of their own", k);
        check(!t.u.blobs.lost() && t.u.blobs.bytes() - t.u.blobs.used() < (size_t{2} << 20), "the memory of the half that went back stays", k);
        check(t.raw == raw && t.packed == packed && t.ids.size() == 8u - packed && t.zb.stats().raw_bytes_total == small, "the counts are wrong", k);
        ++split;
        std::printf("start: two nodes, limit %.5f: %u matrices packed, %u raw\n", z.max_size_ratio, packed, 8u - packed);
    }
    check(split == 3, "not every split was tested", split);
    z.max_size_ratio = 0.1; // nothing packs that well
    Start t(a, b, 1, 0, -1, z);
    check(t.ok && t.packed == 0u && t.ids.size() == 8u, "nothing packs, and the start is not right", int(t.packed));
    for (int i = 0; i < 8 && t.ok; ++i) check(t.kind_of_memory(i / 4, i % 4) == 0, "nothing packs, and a matrix is not raw", i);
}

// The address range of the packed matrices alone, with pages of the driver: what is not kept goes back, what is kept stays.
void range() {
    constexpr size_t MB = size_t{1} << 20;
    const auto check = [](bool good, const char* what, size_t n) {
        if (!good) { ++bad; std::printf("[FAIL] range: %s, %zu\n", what, n); }
    };
    one::BlobRange r;
    check(r.open(64 * MB, 8), "no addresses", 0);
    r.give_back_rest();
    check(r.bytes() == 0u, "nothing was asked for, and memory is there", r.bytes());
    // Not kept, then smaller: the pages of the large one go back.
    void* const first = r.next(0, 12 * MB);
    check(first != nullptr && r.bytes() == 12 * MB, "12 MiB", r.bytes());
    check(r.next(0, 3 * MB) == first && r.bytes() == 4 * MB, "3 MiB in place of 12", r.bytes());
    if (!first) return;
    r.keep();
    GPU(cudaMemset(first, 0x5a, 3 * MB));
    // Kept and taken back, then smaller.
    void* const second = r.next(1, 12 * MB);
    check(second == static_cast<uint8_t*>(first) + 3 * MB && r.bytes() == 16 * MB, "the second piece", r.bytes());
    r.keep();
    r.back_to(second);
    check(r.used() == 3 * MB, "taken back", r.used());
    check(r.next(1, MB / 2) == second && r.bytes() == 4 * MB, "0.5 MiB in place of 12", r.bytes());
    // A piece that got its place and was not kept, then one that gets none: keep() must not keep the first of them.
    check(r.next(1, 5 * MB) == second, "5 MiB", r.bytes());
    check(r.next(1, 80 * MB) == nullptr, "80 MiB fit into 64", r.bytes());
    r.keep();
    r.give_back_rest();
    check(r.used() == 3 * MB && r.bytes() == 4 * MB && !r.lost(), "a piece without a place was kept", r.used());
    std::vector<uint8_t> back(3 * MB);
    GPU(cudaMemcpy(back.data(), first, back.size(), cudaMemcpyDeviceToHost));
    size_t other = 0u;
    for (const uint8_t b : back) other += b != 0x5au;
    check(other == 0u, "bytes of the kept piece changed", other);
    r.back_to(first);
    r.give_back_rest();
    check(r.used() == 0u && r.bytes() == 0u && !r.lost(), "all taken back, and memory stays", r.bytes());
    check(r.next(2, MB) == first, "the range works on", r.bytes());
}

int run(int argc, char** argv) {
    const char* file = nullptr;
    int copies = 8;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string o = argv[i];
        if (o == "--weights") file = argv[i + 1]; else if (o == "--copies") copies = std::atoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown %s\n", o.c_str()); return 3; }
    }
    FILE* f = file && copies >= 2 ? std::fopen(file, "rb") : nullptr;
    if (!f) { std::fprintf(stderr, "--weights <dense8.bin> [--copies 2..8]\n"); return 3; }
    GPU(cudaStreamCreateWithFlags(&s, cudaStreamDefault)); // as the runtime has it: waits for the copies of cudaMemcpy
    range();
    Four whole{{64 * kHeadDim, Q}, {8 * OR, GK}, {H, 8 * OR}, {H, kMoeInterSize}};
    Four half{{32 * kHeadDim, Q}, {4 * OR, GK}, {H, 4 * OR}, {H, kMoeInterSize / 2}};
    const auto cut = [](Four& h, const Four& w, int n) { // the half of node n
        h.qb.cut(w.qb, n * h.qb.rows, 0);
        h.oa.cut(w.oa, n * h.oa.rows, 0);
        h.ob.cut(w.ob, 0, n * h.ob.cols);
        h.w2.cut(w.w2, 0, n * h.w2.cols);
    };
    {
        Four first{{64 * kHeadDim, Q}, {8 * OR, GK}, {H, 8 * OR}, {H, kMoeInterSize}};
        Four other{{32 * kHeadDim, Q}, {4 * OR, GK}, {H, 4 * OR}, {H, kMoeInterSize / 2}};
        for (Four* x : {&first, &whole}) for (Matrix* m : {&x->qb, &x->oa, &x->ob, &x->w2}) m->read(f);
        cut(half, whole, 0);
        cut(other, whole, 1);
        order(first, whole, half, other);
        start(first, whole);
        std::fflush(stdout);
        std::rewind(f);
    }
    for (int c = 0; c < copies; ++c) {
        for (Matrix* m : {&whole.qb, &whole.oa, &whole.ob, &whole.w2}) m->read(f);
        cut(half, whole, c & 1);
        for (const Four* x : {&whole, &half}) {
            unpack("wq_b", c, x->qb); unpack("wo_a", c, x->oa); unpack("wo_b", c, x->ob); unpack("shared W2", c, x->w2);
        }
        rows(c, 64, whole);
        rows(c, 32, half);
        std::printf("layer %d of %d done, %d differences so far\n", c + 1, copies, bad);
        std::fflush(stdout);
    }
    std::fclose(f);
    if (compared != copies * 2 * 4 * MaxM) { ++bad; std::printf("[FAIL] only %d comparisons\n", compared); }
    std::printf("%s: %d matrices unpacked in 3 ways, %d comparisons with the prefill kernels\n", bad ? "FAIL" : "PASS", copies * 8, compared);
    return bad ? 1 : 0;
}
} // namespace ds41::runtime::one_copy_test

int main(int argc, char** argv) { return ds41::runtime::one_copy_test::run(argc, argv); }
