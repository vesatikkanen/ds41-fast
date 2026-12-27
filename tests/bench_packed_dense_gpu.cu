// Dense decode kernels on the packed (Z2B) weights against the raw FP8 kernels of the engine, with real matrices and
// cold L2. One Spark holds every matrix whole, two Sparks half of it, which gives the shapes of both.
//
//   bench_packed_dense_gpu --weights dense8.bin [--copies 8] [--rows 1,2,3,4,6,12,16,17,...,56] [--sparks 1] [--reps 7] [--kinds wob,sw2,wqb,woa,chain,unpack]
//
// dense8.bin holds, layer after layer, wq_b, wo_a, wo_b and shared W2, weights then scales, in the shape of one Spark.
// Every arm must give the bytes of the raw kernel, for every copy, with and without PDL. A chain is the four matrices of
// a layer one after the other. Times are medians; the arms take turns and 40 launches of a graph go through all copies.

#include "ds41_decode_fused.cuh"
#include "ds41_z2b_mxfp8.cuh"
#include "ds41_z2b_mxfp8_cuda.cuh"
#include "ds41_cuda_primitives.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace ds41::z2b {
// The boot-time verifier with a store in place of the comparison: packed weights back to raw FP8. The scales of the
// packed form are the raw ones already.
__global__ __launch_bounds__(128) void bench_unpack_kernel(Z2bView W, uint8_t* __restrict__ out) {
    __shared__ uint32_t sm_ring[kGroupsPerRowTile][kRingWords];
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
    const uint32_t r8 = blockIdx.x, P = W.K >> 6u, grp = r8 * kGroupsPerRowTile + warp;
    const uint64_t pol = ptx::evict_first_pol();
    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);
    if (p0 >= p1) return;
    const uint32_t* rpan = W.panels + static_cast<size_t>(r8) * P * kPanelWords;
    dev::RingEscReader es;
    es.begin(sm_ring[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
    uint32_t cur = 0u;
    uint8_t* const row = out + static_cast<size_t>(r8 * 8u + g) * W.K + 4u * t;
    const auto put = [&](uint32_t q, const Words4& w) {
        *reinterpret_cast<uint32_t*>(row + q * 64u) = w.x;       *reinterpret_cast<uint32_t*>(row + q * 64u + 16u) = w.y;
        *reinterpret_cast<uint32_t*>(row + q * 64u + 32u) = w.z; *reinterpret_cast<uint32_t*>(row + q * 64u + 48u) = w.w;
    };
    for (uint32_t p = p0; p < p1; p += 2u) {
        dev::PanelPairRegs pr;
        pr.template load<true>(rpan, p, p1, P, lane, pol);
        const bool v1 = p + 1u < p1;
        Words4 w0, w1;
        pr.decode(es, cur, v1, W.t0, lane, pol, w0, w1);
        put(p, w0);
        if (v1) put(p + 1u, w1);
    }
}
} // namespace ds41::z2b

namespace {
using namespace ds41;
namespace df = ds41::decode_fused;
using BF    = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
constexpr int H = kHiddenSize, Q = kQLoraRank, OR = kOLoraRank, GK = 4096, Layers = 40, MaxM = 64;
const ds41::wormhole::WormholeEpilogueSink kNoSink{};
cudaStream_t s;
int bad = 0;

template <class T> struct Buf {
    T* p{}; size_t n;
    explicit Buf(size_t c) : n(c) { GPU(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
};

__global__ void fill(uint8_t* p, size_t n, unsigned seed, bool scales) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = unsigned(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = scales ? uint8_t(119 + x % 9) : uint8_t((x & 128) | ((x >> 8) % 127));
    }
}
__global__ void hold(unsigned long long ns) {
    unsigned long long a, b;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); } while (b < a + ns);
}

// One matrix of all copies: raw on the GPU as on one Spark, and the packed part that a Spark reads.
struct Matrix {
    int rows, cols, copies;
    Bytes hw, hs;
    Buf<uint8_t> w, sw;
    Matrix(int r, int c, int n) : rows(r), cols(c), copies(n), hw(size_t(r) * c * n), hs(hw.size() / 1024), w(hw.size()), sw(hs.size()) {}
    size_t wb() const { return size_t(rows) * cols; }
    void read(FILE* f, int copy) {
        if (std::fread(hw.data() + wb() * copy, 1, wb(), f) != wb() || std::fread(hs.data() + wb() / 1024 * copy, 1, wb() / 1024, f) != wb() / 1024) {
            std::fprintf(stderr, "short weights file\n"); std::exit(3);
        }
    }
    void up() { GPU(cudaMemcpy(w.p, hw.data(), hw.size(), cudaMemcpyHostToDevice)); GPU(cudaMemcpy(sw.p, hs.data(), hs.size(), cudaMemcpyHostToDevice)); }
    const uint8_t* W(int c) const { return w.p + wb() * c; }
    const uint8_t* S(int c) const { return sw.p + wb() / 1024 * c; }
};

// The first `rows` rows and `cols` columns of every copy: raw without gaps, and packed.
struct Part {
    int rows, cols, copies;
    Buf<uint8_t> w, sw;
    std::vector<z2b::Z2bDeviceTensor> z;
    std::string words; // per copy
    Part(const char* name, const Matrix& m, int r, int c) : rows(r), cols(c), copies(m.copies), w(size_t(r) * c * m.copies), sw(size_t(r) * c / 1024 * m.copies), z(m.copies) {
        double bits = 0;
        for (int i = 0; i < copies; ++i) {
            Bytes hw(size_t(r) * c), hs(size_t(r) * c / 1024);
            for (int y = 0; y < r; ++y) std::memcpy(&hw[size_t(y) * c], &m.hw[m.wb() * i + size_t(y) * m.cols], c);
            for (int y = 0; y < r / 32; ++y) std::memcpy(&hs[size_t(y) * (c / 32)], &m.hs[m.wb() / 1024 * i + size_t(y) * (m.cols / 32)], c / 32);
            GPU(cudaMemcpy(W(i), hw.data(), hw.size(), cudaMemcpyHostToDevice)); GPU(cudaMemcpy(S(i), hs.data(), hs.size(), cudaMemcpyHostToDevice));
            z2b::Z2bBlob b;
            if (!z2b::encode_mxfp8(hw.data(), hs.data(), r, c, z2b::ScaleMode::Block32x32Raw8, z2b::Z2bEncodeOptions{}, b) || !b.compressed) { std::printf("%s copy %d does not pack\n", name, i); std::exit(4); }
            GPU(z2b::upload_z2b_tensor(b, z[i]));
            uint32_t e = 1; GPU(z2b::verify_z2b_roundtrip_gpu(z[i].view, W(i), S(i), s, &e));
            if (e) { std::printf("%s copy %d: %u weights differ after unpacking\n", name, i, e); std::exit(4); }
            bits += b.stats.bits_per_weight / copies; words += " " + std::to_string(b.hdr.max_rowtile_words);
        }
        std::printf("%-12s %5d x %4d  %.3f bits per weight, most escape words per row tile, by copy:%s\n", name, r, c, bits, words.c_str());
    }
    ~Part() { for (auto& t : z) z2b::free_z2b_tensor(t); }
    uint8_t* W(int c) { return w.p + size_t(rows) * cols * c; }
    uint8_t* S(int c) { return sw.p + size_t(rows) * cols / 1024 * c; }
};

struct Arm { std::string name; std::function<cudaError_t(int copy, int m, bool pdl)> go; };
struct Out { void* p; size_t row; };
bool refused(cudaError_t e) { if (e != cudaErrorNotSupported && e != cudaErrorInvalidValue) return false; (void)cudaGetLastError(); return true; }

Bytes read(const std::vector<Out>& outs, int m) {
    GPU(cudaStreamSynchronize(s));
    Bytes all;
    for (auto& o : outs) { const size_t at = all.size(); all.resize(at + o.row * m); GPU(cudaMemcpy(all.data() + at, o.p, o.row * m, cudaMemcpyDeviceToHost)); }
    return all;
}
double median(std::vector<double> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; }

void suite(const std::string& title, std::vector<Arm> arms, const std::vector<Out>& outs, double mb, int copies, const std::vector<int>& ms, int reps) {
    { Arm again = arms[0]; again.name = "raw again"; arms.push_back(again); }
    std::printf("\n== %s: %.1f MB raw per launch\n", title.c_str(), mb);
    for (int m : ms) {
        // A kernel may refuse single matrices (too many escape words): the engine takes the raw one there, and so does the arm.
        const auto go = [&](const Arm* a, int copy, bool pdl) { const cudaError_t e = a->go(copy, m, pdl); return refused(e) ? arms[0].go(copy, m, pdl) : e; };
        std::vector<const Arm*> use;
        for (auto& a : arms) {
            int no = 0;
            for (int c = 0; c < copies; ++c) { const cudaError_t e = a.go(c, m, true); if (refused(e)) ++no; else GPU(e); }
            if (no < copies) use.push_back(&a);
            if (no) std::printf("M=%2d        %-22s refused for %d of %d matrices, raw there\n", m, a.name.c_str(), no, copies);
        }
        if (use.empty() || use[0] != &arms[0]) { std::printf("M=%2d raw refused\n", m); ++bad; continue; }
        GPU(cudaStreamSynchronize(s));
        for (int copy = 0; copy < copies; ++copy) for (int pdl = m > 16; pdl < 2; ++pdl) {
            Bytes ref;
            for (auto* a : use) {
                for (auto& o : outs) GPU(cudaMemsetAsync(o.p, a == use[0] ? 0x5a : 0xa5, o.row * m, s));
                GPU(go(a, copy, pdl));
                Bytes got = read(outs, m);
                if (a == use[0]) { ref = std::move(got); continue; }
                size_t d = 0; for (size_t i = 0; i < got.size(); ++i) d += got[i] != ref[i];
                if (d) { ++bad; std::printf("[FAIL] %s M=%d copy=%d pdl=%d: %zu of %zu bytes differ\n", a->name.c_str(), m, copy, pdl, d, got.size()); }
            }
        }
        for (int pdl = m > 16; pdl < 2; ++pdl) { // above 16 rows both are the same
            std::vector<cudaGraphExec_t> ex;
            for (auto* a : use) {
                cudaGraph_t g; cudaGraphExec_t e;
                GPU(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int l = 0; l < Layers; ++l) GPU(go(a, l % copies, pdl));
                GPU(cudaStreamEndCapture(s, &g)); GPU(cudaGraphInstantiate(&e, g, 0)); GPU(cudaGraphDestroy(g));
                ex.push_back(e);
            }
            cudaEvent_t t0, t1; GPU(cudaEventCreate(&t0)); GPU(cudaEventCreate(&t1));
            std::vector<std::vector<double>> t(ex.size()), gain(ex.size());
            for (int r = -2; r < reps; ++r) {
                std::vector<double> us(ex.size());
                for (size_t k = 0; k < ex.size(); ++k) {
                    const size_t i = (k + r + 2) % ex.size();
                    hold<<<1, 1, 0, s>>>(100000ull);
                    GPU(cudaEventRecord(t0, s)); GPU(cudaGraphLaunch(ex[i], s)); GPU(cudaEventRecord(t1, s)); GPU(cudaEventSynchronize(t1));
                    float f; GPU(cudaEventElapsedTime(&f, t0, t1)); us[i] = f * 1000. / Layers;
                }
                if (r >= 0) for (size_t i = 0; i < ex.size(); ++i) { t[i].push_back(us[i]); gain[i].push_back(us[0] - us[i]); }
            }
            const double base = median(t[0]);
            for (size_t i = 0; i < ex.size(); ++i) {
                std::printf("M=%2d pdl=%d %-22s %8.2f us  saves %+6.2f us %+5.1f %%  = %+5.2f ms per 40\n", m, pdl, use[i]->name.c_str(), median(t[i]),
                            median(gain[i]), 100. * median(gain[i]) / base, median(gain[i]) * 0.04);
                GPU(cudaGraphExecDestroy(ex[i]));
            }
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }
        std::fflush(stdout);
    }
}

// Up to 16 rows as asked, above as the engine does it.
int pdl_of(int m, bool pdl) { return m > 16 ? -1 : int(pdl); }

// The shared tide kernel with room for CAP escape words per warp.
template <uint32_t CAP, int OCC>
cudaError_t tide4(const uint8_t* a, const uint8_t* sa, const z2b::Z2bView& w, float* out, int m, bool pdl) {
    if (m > 16 || w.max_rowtile_words > CAP || ((w.K >> 6) & 1u)) return cudaErrorNotSupported;
    const auto go = [&](auto mt, auto p) {
        constexpr int MT = decltype(mt)::value; constexpr bool P = decltype(p)::value;
        return z2b::ptx::launch_pdl_if(P, dim3(w.N / 32), dim3(128), 0u, s,
            z2b::z2b_mxfp8_decode_tide_sma_kernel<false, 4, MT, CAP, OCC, false, 0, 512, P>,
            a, sa, w, static_cast<void*>(out), uint32_t(m), w.N, w.K, 0u, w.N, 0u, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), kNoSink);
    };
    if (m <= 8) return pdl ? go(std::integral_constant<int, 8>{}, std::true_type{}) : go(std::integral_constant<int, 8>{}, std::false_type{});
    return pdl ? go(std::integral_constant<int, 16>{}, std::true_type{}) : go(std::integral_constant<int, 16>{}, std::false_type{});
}

// The same kernel with RoPE for wq_b, with room for more escape words than the 640 of the shipped launcher.
template <uint32_t CAP, int OCC>
cudaError_t rope4(const uint8_t* a, const uint8_t* sa, const z2b::Z2bView& w, BF* out, int m, const int32_t* pos, const float* freq, bool pdl) {
    if (m > 16 || w.max_rowtile_words > CAP) return cudaErrorNotSupported;
    const auto go = [&](auto mt, auto p) {
        constexpr int MT = decltype(mt)::value; constexpr bool P = decltype(p)::value;
        return z2b::ptx::launch_pdl_if(P, dim3(w.N / 32), dim3(128), 0u, s,
            z2b::z2b_mxfp8_decode_tide_sma_kernel<true, 4, MT, CAP, OCC, false, 1, kHeadDim, P>,
            a, sa, w, static_cast<void*>(out), uint32_t(m), w.N, w.K, 0u, w.N, 0u, pos, freq, static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), kNoSink);
    };
    if (m <= 8) return pdl ? go(std::integral_constant<int, 8>{}, std::true_type{}) : go(std::integral_constant<int, 8>{}, std::false_type{});
    return pdl ? go(std::integral_constant<int, 16>{}, std::true_type{}) : go(std::integral_constant<int, 16>{}, std::false_type{});
}

// One warp per CTA, the escape words of the tile at once.
cudaError_t bulk1(const uint8_t* a, const uint8_t* sa, const z2b::Z2bView& w, float* out, int m, bool pdl) {
    if (w.max_rowtile_words > z2b::kBulkRowTileHugeWords || m > 48) return cudaErrorNotSupported;
    if (m > 16) { // four warps that share the input rows, as in the shipped kernel for these rows
        const auto wide = [&](auto t) {
            constexpr int T = decltype(t)::value;
            return z2b::ptx::launch_pdl_if(false, dim3(w.N / 32), dim3(128), 0u, s, z2b::z2b_mxfp8_decode_wide_allwarp_kernel<false, 4, T, 3, 2, false>,
                a, sa, w, static_cast<void*>(out), uint32_t(m), w.N, w.K, w.K, w.N, w.N, kNoSink, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), 0u,
                static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr));
        };
        return m <= 32 ? wide(std::integral_constant<int, 2>{}) : wide(std::integral_constant<int, 3>{});
    }
    const auto go = [&](auto small, auto p) {
        constexpr bool S8 = decltype(small)::value, P = decltype(p)::value;
        return z2b::ptx::launch_pdl_if(P, dim3(w.N / 8), dim3(32), 0u, s, z2b::z2b_mxfp8_decode_seq16_kernel<false, 1, S8, P, 3, 2>,
            a, sa, w, static_cast<void*>(out), uint32_t(m), w.N, w.K, w.K, w.N, w.N, kNoSink, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr), 0u);
    };
    if (m <= 8) return pdl ? go(std::true_type{}, std::true_type{}) : go(std::true_type{}, std::false_type{});
    return pdl ? go(std::false_type{}, std::true_type{}) : go(std::false_type{}, std::false_type{});
}

std::vector<int> ints(const char* a) { std::vector<int> v; for (const char* p = a; *p;) { v.push_back(std::atoi(p)); p += std::strcspn(p, ","); if (*p) ++p; } return v; }
} // namespace

int main(int argc, char** argv) {
    const char* file = nullptr; int copies = 8, reps = 7; std::vector<int> ms{1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 24, 32, 33, 48, 49, 56}, sparks{1}; std::string kinds = "wob,sw2,wqb,woa,chain,unpack";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string o = argv[i];
        if (o == "--weights") file = argv[i + 1]; else if (o == "--copies") copies = std::atoi(argv[i + 1]); else if (o == "--rows") ms = ints(argv[i + 1]);
        else if (o == "--sparks") sparks = ints(argv[i + 1]);
        else if (o == "--reps") reps = std::atoi(argv[i + 1]); else if (o == "--kinds") kinds = argv[i + 1]; else { std::fprintf(stderr, "unknown %s\n", o.c_str()); return 1; }
    }
    if (!file) { std::fprintf(stderr, "--weights <dense8.bin>\n"); return 1; }
    for (int m : ms) if (m < 1 || m > MaxM) { std::fprintf(stderr, "1 to %d rows\n", MaxM); return 1; }
    GPU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const auto want = [&](const char* k) { return ("," + kinds + ",").find("," + std::string(k) + ",") != std::string::npos; };
    Matrix qb(64 * kHeadDim, Q, copies), oa(8 * OR, GK, copies), ob(H, 8 * OR, copies), w2(H, kMoeInterSize, copies);
    FILE* f = std::fopen(file, "rb"); if (!f) { std::perror(file); return 3; }
    for (int c = 0; c < copies; ++c) for (Matrix* m : {&qb, &oa, &ob, &w2}) m->read(f, c);
    std::fclose(f);
    qb.up(); oa.up(); ob.up(); w2.up();

    Buf<uint8_t> aq(size_t(MaxM) * Q), saq(size_t(MaxM) * Q / 32), ao(size_t(MaxM) * 8 * GK), sao(size_t(MaxM) * 8 * GK / 32),
                 ab(size_t(MaxM) * 8 * OR), sab(size_t(MaxM) * 8 * OR / 32), a2(size_t(MaxM) * kMoeInterSize), sa2(size_t(MaxM) * kMoeInterSize / 32);
    unsigned seed = 41;
    for (auto* b : {&aq, &ao, &ab, &a2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, false);
    for (auto* b : {&saq, &sao, &sab, &sa2}) fill<<<256, 256, 0, s>>>(b->p, b->n, seed += 12, true);
    Buf<int32_t> pos(MaxM); Buf<float> freq(32);
    { std::vector<int32_t> p(MaxM); std::vector<float> q(32); for (int i = 0; i < MaxM; ++i) p[i] = 4711 + i; for (int i = 0; i < 32; ++i) q[i] = float(std::pow(10000., -i / 32.));
      GPU(cudaMemcpy(pos.p, p.data(), pos.n * 4, cudaMemcpyHostToDevice)); GPU(cudaMemcpy(freq.p, q.data(), freq.n * 4, cudaMemcpyHostToDevice)); }
    Buf<BF> oq(size_t(MaxM) * 64 * kHeadDim), scratch(size_t(MaxM) * 8 * OR); Buf<uint32_t> ctr(8 * OR / 32);
    Buf<uint8_t> om(size_t(MaxM) * 8 * OR), som(size_t(MaxM) * 8 * OR / 32); Buf<float> fb(size_t(MaxM) * H), f2(size_t(MaxM) * H);
    GPU(cudaMemsetAsync(ctr.p, 0, ctr.n * 4, s)); GPU(cudaStreamSynchronize(s));

    for (int W : sparks) {
        const std::string on = W == 1 ? ", one Spark" : ", two Sparks";
        const int nq = 64 * kHeadDim / W, grp = 8 / W, kb = 8 * OR / W, ks = kMoeInterSize / W;
        Part pq("wq_b", qb, nq, Q), pa("wo_a", oa, grp * OR, GK), pb("wo_b", ob, H, kb), p2("shared W2", w2, H, ks);
        const auto raw_q = [&](int c, int m, bool p) { return df::launch_wq_b_rope_p12(aq.p, saq.p, qb.W(c), qb.S(c), oq.p, m, nq, Q, 0, pos.p, freq.p, s, pdl_of(m, p)); };
        const auto z_q   = [&](int c, int m, bool p) { return z2b::launch_z2b_rope_bf16_decode<kHeadDim>(aq.p, saq.p, pq.z[c].view, oq.p, m, pos.p, freq.p, p, true, s); };
        const auto q_best = [&](int c, int m, bool p) { const cudaError_t e = z_q(c, m, p); return refused(e) ? rope4<1280u, 4>(aq.p, saq.p, pq.z[c].view, oq.p, m, pos.p, freq.p, p) : e; };
        const auto raw_a = [&](int c, int m, bool p) { return df::launch_wo_a_fp8_p12(ao.p, sao.p, oa.W(c), oa.S(c), om.p, som.p, m, OR, GK, grp, 0, s, pdl_of(m, p)); };
        const auto z_a   = [&](int c, int m, bool p) { return z2b::launch_z2b_wo_a_fp8_decode(ao.p, sao.p, pa.z[c].view, scratch.p, ctr.p, om.p, som.p, m, OR, grp, p, s); };
        const auto raw_b = [&](int c, int m, bool p) { return df::launch_wo_b_p12(ab.p, sab.p, ob.W(c), ob.S(c), fb.p, m, H, kb, 0, 8 * OR, s, pdl_of(m, p)); };
        const auto z_b   = [&](int c, int m, bool p) { z2b::Z2bDecodeLaunchConfig cfg{}; cfg.enable_pdl = p; return z2b::launch_linear_z2b_mxfp8_decode(ab.p, sab.p, pb.z[c].view, fb.p, m, cfg, s); };
        const auto b_bulk = [&](int c, int m, bool p) { return bulk1(ab.p, sab.p, pb.z[c].view, fb.p, m, p); };
        const auto b_tide = [&](int c, int m, bool p) { return W == 1 ? tide4<2816u, 4>(ab.p, sab.p, pb.z[c].view, fb.p, m, p) : tide4<1600u, 4>(ab.p, sab.p, pb.z[c].view, fb.p, m, p); };
        const auto b_best = [&](int c, int m, bool p) { const cudaError_t e = b_bulk(c, m, p); return refused(e) ? z_b(c, m, p) : e; };
        const auto raw_2 = [&](int c, int m, bool p) { return df::launch_shared_w2_p12(a2.p, sa2.p, p2.W(c), p2.S(c), f2.p, m, H, ks, 0, ks, s, pdl_of(m, p)); };
        const auto z_2   = [&](int c, int m, bool p) { return z2b::launch_z2b_shared_w2_decode(a2.p, sa2.p, p2.z[c].view, f2.p, m, p, true, nullptr, nullptr, kNoSink, s); };
        const auto l_2   = [&](int c, int m, bool p) { z2b::Z2bDecodeLaunchConfig cfg{}; cfg.enable_pdl = p; return z2b::launch_linear_z2b_mxfp8_decode(a2.p, sa2.p, p2.z[c].view, f2.p, m, cfg, s); };
        const auto t_2   = [&](int c, int m, bool p) { return W == 1 ? tide4<896u, 4>(a2.p, sa2.p, p2.z[c].view, f2.p, m, p) : tide4<448u, 4>(a2.p, sa2.p, p2.z[c].view, f2.p, m, p); };
        const std::vector<Out> outq{{oq.p, size_t(nq) * 2}}, outa{{om.p, size_t(grp) * OR}, {som.p, size_t(grp) * OR / 32}}, outb{{fb.p, size_t(H) * 4}}, out2{{f2.p, size_t(H) * 4}};
        const auto mb = [](double r, double c) { return r * c * (1 + 1. / 1024) / 1e6; };
        if (want("wob")) suite("wo_b" + on, {{"raw", raw_b}, {"packed, engine", z_b}, {"packed, bulk or engine", b_best}, {"packed, tide 4 warps", b_tide}}, outb, mb(H, kb), copies, ms, reps);
        if (want("sw2")) suite("shared W2" + on, {{"raw", raw_2}, {"packed, engine", z_2}, {"packed, linear", l_2}, {"packed, tide 4 warps", t_2}}, out2, mb(H, ks), copies, ms, reps);
        if (want("wqb")) suite("wq_b with RoPE" + on, {{"raw", raw_q}, {"packed, engine", z_q}, {"packed, repaired", q_best}}, outq, mb(nq, Q), copies, ms, reps);
        if (want("woa")) suite("wo_a with FP8 output" + on, {{"raw", raw_a}, {"packed", z_a}}, outa, mb(grp * OR, GK), copies, ms, reps);
        if (want("chain")) {
            const auto one = [](auto f, auto raw, int c, int m, bool p) { const cudaError_t e = f(c, m, p); return refused(e) ? raw(c, m, p) : e; };
            const auto chain = [&](auto q, auto a, auto b, auto t) { return [=](int c, int m, bool p) {
                if (const cudaError_t e = one(q, raw_q, c, m, p)) return e;
                if (const cudaError_t e = one(a, raw_a, c, m, p)) return e;
                if (const cudaError_t e = one(b, raw_b, c, m, p)) return e;
                return one(t, raw_2, c, m, p); }; };
            std::vector<Out> all; for (auto* o : {&outq, &outa, &outb, &out2}) all.insert(all.end(), o->begin(), o->end());
            suite("all four" + on, {{"raw", chain(raw_q, raw_a, raw_b, raw_2)}, {"wo_b, engine", chain(raw_q, raw_a, z_b, raw_2)}, {"wo_b and wo_a", chain(raw_q, z_a, b_best, raw_2)},
                {"all, engine", chain(z_q, z_a, z_b, z_2)}, {"all, repaired", chain(q_best, z_a, b_best, l_2)}},
                all, mb(nq, Q) + mb(grp * OR, GK) + mb(H, kb) + mb(H, ks), copies, ms, reps);
        }
    }
    if (want("unpack")) { // a prefill pass unpacks every layer into the same buffer before the raw kernels read it
        Part pq("wq_b", qb, qb.rows, qb.cols), pa("wo_a", oa, oa.rows, oa.cols), pb("wo_b", ob, ob.rows, ob.cols), p2("shared W2", w2, w2.rows, w2.cols);
        struct Item { Part* part; const Matrix* raw; size_t at; } items[] = {{&pq, &qb, 0}, {&pa, &oa, qb.wb()}, {&pb, &ob, qb.wb() + oa.wb()}, {&p2, &w2, qb.wb() + oa.wb() + ob.wb()}};
        const size_t total = qb.wb() + oa.wb() + ob.wb() + w2.wb();
        Buf<uint8_t> lent(total);
        const auto layer = [&](int c) { for (auto& i : items) { z2b::bench_unpack_kernel<<<i.part->rows / 8, 128, 0, s>>>(i.part->z[c].view, lent.p + i.at); GPU(cudaGetLastError()); } };
        Bytes got(total);
        for (int c = 0; c < copies; ++c) {
            GPU(cudaMemsetAsync(lent.p, 0xa5, total, s)); layer(c); GPU(cudaStreamSynchronize(s)); GPU(cudaMemcpy(got.data(), lent.p, total, cudaMemcpyDeviceToHost));
            for (auto& i : items) if (std::memcmp(got.data() + i.at, i.raw->hw.data() + i.raw->wb() * c, i.raw->wb())) { ++bad; std::printf("[FAIL] unpacked bytes differ, copy %d\n", c); }
        }
        cudaEvent_t t0, t1; GPU(cudaEventCreate(&t0)); GPU(cudaEventCreate(&t1));
        std::vector<double> t;
        for (int r = -2; r < reps; ++r) {
            hold<<<1, 1, 0, s>>>(100000ull);
            GPU(cudaEventRecord(t0, s)); for (int l = 0; l < Layers; ++l) layer(l % copies); GPU(cudaEventRecord(t1, s)); GPU(cudaEventSynchronize(t1));
            float f; GPU(cudaEventElapsedTime(&f, t0, t1)); if (r >= 0) t.push_back(f);
        }
        std::printf("\nunpack all four matrices of 40 layers: %.2f ms per pass, %.0f us per layer of %.1f MB raw\n", median(t), median(t) * 1000. / Layers, total / 1e6);
    }
    std::puts(bad ? "FAIL: bytes differ" : "PASS: every arm gives the bytes of the raw kernels");
    return bad ? 1 : 0;
}
