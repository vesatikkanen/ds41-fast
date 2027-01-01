// make test-attn-router-gpu on GB10. Synthetic single-layer graph replays.
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ds41;
namespace lpt = ds41::decode_moe_lpt;
constexpr int H = kHiddenSize, I = kMoeInterPerRank, E = kNumRoutedExperts, M = 6;
std::mt19937 rng(41);

#define CUDA(call) do { cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

struct Arena {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        void* p;
        CUDA(cudaMalloc(&p, sizeof(T) * n));
        ptrs.push_back(p);
        CUDA(cudaMemset(p, 0, sizeof(T) * n));
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& src) {
        T* p = alloc<T>(src.size());
        CUDA(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    uint8_t* bytes(size_t n, unsigned lo, unsigned span) {
        std::vector<uint8_t> data(n);
        for (auto& x : data) x = lo + rng() % span;
        return upload(data);
    }
    __nv_bfloat16* bf(size_t n) {
        std::vector<__nv_bfloat16> data(n);
        for (auto& x : data) x = __float2bfloat16_rn((int(rng() % 129) - 64) / 256.f);
        return upload(data);
    }
    ~Arena() { for (auto p : ptrs) CUDA(cudaFree(p)); }
};

template<class T> std::vector<T> read(T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template<class T> void compare(const std::vector<T>& ref, T* p, const char* what) {
    auto got = read(p, ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::memcmp(&got[i], &ref[i], sizeof(T))) {
            std::fprintf(stderr, "%s mismatch at %zu\n", what, i);
            std::exit(1);
        }
}

// Flush between samples outside the timed interval. Compare after repeated
// replays to catch stale scratch or counters surviving the previous launch.
template<class Launch> float bench(cudaStream_t s, Launch launch) {
    Arena a;
    constexpr size_t bytes = 48u << 20;
    auto* flush = a.alloc<uint8_t>(bytes);
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, end{};
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launch();
    CUDA(cudaGetLastError());
    CUDA(cudaStreamEndCapture(s, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    std::vector<float> times;
    for (int i = 0; i < 13; ++i) {
        CUDA(cudaMemsetAsync(flush, i, bytes, s));
        CUDA(cudaEventRecord(start, s));
        CUDA(cudaGraphLaunch(exec, s));
        CUDA(cudaEventRecord(end, s));
        CUDA(cudaEventSynchronize(end));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, start, end));
        if (i >= 2) times.push_back(ms * 1000.f);
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void attention(cudaStream_t s) {
    Arena a;
    constexpr int heads = kHeadsPerRank, size = M * heads * kHeadDim;
    auto* q = a.bf(size);
    auto* ring = a.bf(kSwaWindow * kHeadDim);
    auto* cur = a.bf(M * kHeadDim);
    auto* kv = a.bytes(kIndexTopK * kKvEntryBytes, 16, 40);
    auto* slot = a.alloc<int>(M);
    auto* sink = a.alloc<float>(heads);
    auto* freq = a.upload(std::vector<float>(32, 0.003f));
    auto* out = a.alloc<uint8_t>(size);
    auto* sc = a.alloc<uint8_t>(size / 32);
    auto* so = a.alloc<float>(size * 3);
    auto* ml = a.alloc<float>(M * heads * 6);
    auto* table = a.upload(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
    for (int n : {31, 128, 257, 511, 512}) for (int ratio : {1, 2}) {
        std::vector<int> positions(M), counts(M), keys(M * kIndexTopK);
        for (int r = 0; r < M; ++r) {
            positions[r] = n - M + r;
            counts[r] = (positions[r] + 1) / ratio;
            for (int j = 0; j < counts[r]; ++j) keys[r * kIndexTopK + j] = j;
        }
        auto* pos = a.upload(positions);
        auto* count = a.upload(counts);
        auto* top = a.upload(keys);
        auto run = [&](int hp, int m) {
            return bench(s, [&] {
                longctx::launch_flash_decode_cqsp_splitk<false>(
                    q, cur, ring, nullptr, kv, nullptr, table, top, count, ratio == 1 ? top : nullptr,
                    slot, pos, sink, pack::DTYPE_F32, freq, nullptr, out, sc, so, ml, 0.04419417f,
                    m, heads, 0, 0, 1, 0, ratio, 8, 64, 3, s, n - M, nullptr, hp);
            });
        };
        const float base = run(8, M);
        auto state = read(so, size * 3), stats = read(ml, M * heads * 6);
        auto values = read(out, size), factors = read(sc, size / 32);
        CUDA(cudaMemset(so, 0xff, size * 3 * sizeof(float)));
        CUDA(cudaMemset(ml, 0xff, M * heads * 6 * sizeof(float)));
        CUDA(cudaMemset(out, 0xff, size));
        CUDA(cudaMemset(sc, 0xff, size / 32));
        const float opt = run(0, M);
        compare(state, so, "attention split O");
        compare(stats, ml, "attention split ML");
        compare(values, out, "attention FP8");
        compare(factors, sc, "attention scales");
        run(0, 1);
        values.resize(size / M);
        factors.resize(size / (32 * M));
        compare(values, out, "attention M1");
        compare(factors, sc, "attention M1 scales");
        std::printf("attention n=%d ratio=%d M6 us 8-head %.3f auto %.3f\n", n, ratio, base, opt);
    }
}

struct Route {
    static constexpr int kMaxM = 16;
    float raw[kMaxM * E], weights[kMaxM * kTopK], rw[kMaxM * kTopK];
    int ids[kMaxM * kTopK], active[E], offsets[E + 1], rows[kMaxM * kTopK], map[kMaxM * kTopK], count;
    uint32_t ctr[32];
    uint8_t slots[kMaxM * kTopK];
};

void router(cudaStream_t s) {
    Arena a;
    constexpr int kMaxM = Route::kMaxM;
    auto* act = a.bytes(kMaxM * H, 16, 56);
    auto* sa = a.bytes(kMaxM * H / 32, 119, 5);
    auto* w1 = a.bytes(H * I, 8, 72);
    auto* w3 = a.bytes(H * I, 8, 72);
    auto* s1 = a.bytes(H * I / 1024, 119, 5);
    auto* s3 = a.bytes(H * I / 1024, 119, 5);
    auto* x = a.bf(kMaxM * H);
    auto* gate = a.bf(E * H);
    auto* bias = a.alloc<float>(E);
    auto* ctr = a.alloc<uint32_t>(I / 32);
    auto* scratch = a.alloc<float>(2 * kMaxM * I);
    auto* out = a.alloc<uint8_t>(kMaxM * I);
    auto* sc = a.alloc<uint8_t>(kMaxM * I / 32);
    auto* r = a.alloc<Route>(1);
    auto run = [&](auto input, int m, int pdl) {
        CUDA(cudaMemset(r, 0, sizeof(Route)));
        CUDA(cudaMemset(scratch, 0xff, 2 * kMaxM * I * sizeof(float)));
        CUDA(cudaMemset(out, 0xff, kMaxM * I));
        CUDA(cudaMemset(sc, 0xff, kMaxM * I / 32));
        const float us = bench(s, [&] {
            CUDA(decode_fused::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
                input, sa, w1, s1, w3, s3, scratch, ctr, out, sc, I, x, gate, r->raw, m, H, s, pdl));
            CUDA(decode_fused::launch_router_topk6_csr_p15i(
                r->raw, bias, pack::DTYPE_F32, r->ids, r->weights, r->active, r->offsets,
                r->rows, r->rw, r->map, r->slots, &r->count, r->ctr, m, s, pdl));
        });
        for (auto n : read(ctr, I / 32)) assert(n == 0);
        return us;
    };
    for (int test_m : {M, 9, 12, 16}) {
        for (int pdl : {0, 1}) {
            const float ref = run(static_cast<const uint8_t*>(act), test_m, pdl);
            auto route = read(r, 1);
            auto gu = read(scratch, 2 * test_m * I);
            auto fp = read(out, test_m * I), sf = read(sc, test_m * I / 32);
            const float opt = run(act, test_m, pdl);
            compare(route, r, "router + CSR");
            compare(gu, scratch, "shared W1W3");
            compare(fp, out, "SwiGLU bytes");
            compare(sf, sc, "SwiGLU scales");
            if (test_m == M) {
                run(act, 1, pdl);
                auto row = read(r, 1);
                assert(!std::memcmp(row[0].raw, route[0].raw, E * sizeof(float)));
                assert(!std::memcmp(row[0].ids, route[0].ids, kTopK * sizeof(int)));
                assert(!std::memcmp(row[0].weights, route[0].weights, kTopK * sizeof(float)));
                fp.resize(I);
                sf.resize(I / 32);
                compare(fp, out, "shared M1");
                compare(sf, sc, "shared M1 scales");
            }
            std::printf("router + shared W1W3 + CSR M%d PDL=%d us P17E %.3f LDG256 %.3f\n", test_m, pdl, ref, opt);
        }
    }
}

template <int K>
void w2_width(cudaStream_t s) {
    Arena a;
    constexpr int pairs = M * kTopK;
    constexpr int kBlks = K / 32;
    constexpr int kBit1Bytes = (kBlks + 7) / 8;
    constexpr int kBit2Bytes = (kBlks * 2 + 7) / 8;
    std::vector<uint8_t> blob;
    std::vector<uint32_t> offsets;
    for (int r = 0; r < H; ++r) {
        offsets.push_back(static_cast<uint32_t>(blob.size()));
        const int mode = r % 8 == 0 ? 0 : r % 8 == 1 ? 2 : 1;
        blob.push_back(static_cast<uint8_t>(mode));
        if (mode) {
            // For K=768, put an out-of-range base (< 96) on row 3 to exercise mode-1 fallback on GPU too.
            const uint8_t base = (K == 768 && r == 3) ? 80u : static_cast<uint8_t>(119 + rng() % 3);
            blob.push_back(base);
        }
        const int nbytes = mode == 0 ? kBlks : (mode == 1 ? kBit1Bytes : kBit2Bytes);
        for (int i = 0; i < nbytes; ++i)
            blob.push_back(mode == 0 ? static_cast<uint8_t>(119 + rng() % 6) : static_cast<uint8_t>(rng() & 255));
    }
    auto* data = a.upload(blob);
    auto* off = a.upload(offsets);
    std::vector<const uint8_t*> weights(E), scales(E, data);
    std::vector<const uint32_t*> tables(E, off);
    std::vector<int> active, starts, rows;
    std::vector<uint8_t> slots;
    for (int i = 0; i < kTopK; ++i) {
        const int e = i == kTopK - 1 ? E - 1 : i;
        active.push_back(e);
        starts.push_back(i * M);
        weights[e] = a.bytes(H * K / 2, 0, 256);
        for (int r = 0; r < M; ++r) {
            rows.push_back(r);
            slots.push_back(static_cast<uint8_t>(i));
        }
    }
    starts.push_back(pairs);
    scales[E - 1] = a.bytes(H * kBlks, 118, 6);
    tables[E - 1] = nullptr;
    auto* w = a.upload(weights);
    auto* sc = a.upload(scales);
    auto* tab = a.upload(tables);
    auto* x = a.bytes(pairs * K, 8, 76);
    auto* sx = a.bytes(pairs * kBlks, 118, 6);
    auto* ids = a.upload(active);
    auto* p = a.upload(starts);
    auto* n = a.upload(std::vector<int>{kTopK});
    auto* rid = a.upload(rows);
    auto* slot = a.upload(slots);
    auto* shared = a.alloc<float>(M * H);
    auto* scratch = a.alloc<float>(pairs * H);
    auto* out = a.alloc<float>(M * H);
    auto* tickets = a.alloc<uint32_t>(M * H / 64);
    auto* state = a.alloc<uint32_t>(lpt::kLptStateU32Count);
    CUDA(cudaDeviceSynchronize());

    // Lookup never builds descriptors. Prepare them before capture, as runtime init does.
    const auto cold = lpt::detail::w2_rows(sc, tab, H, K);
    if (cold.descriptors || cold.table != tab) {
        std::fprintf(stderr, "cold W2 lookup did not return the offsets table (K=%d)\n", K);
        std::exit(1);
    }
    if (!lpt::detail::prepare_w2_rows(sc, tab, H, K)) {
        std::fprintf(stderr, "W2 descriptor table preparation failed (K=%d)\n", K);
        std::exit(1);
    }
    const auto prepared = lpt::detail::w2_rows(sc, tab, H, K);
    if (!prepared.descriptors || !prepared.table || prepared.table == tab) {
        std::fprintf(stderr, "missing prepared W2 descriptor table (K=%d)\n", K);
        std::exit(1);
    }

    // Expert 0 starts with literal, two-bit and one-bit rows. The last expert is uncompressed.
    if constexpr (K == 1152) {
        const uint64_t* row_tables[E];
        CUDA(cudaMemcpy(row_tables, prepared.table, sizeof(row_tables), cudaMemcpyDeviceToHost));
        if (!row_tables[0] || row_tables[E - 1]) {
            std::fprintf(stderr, "unexpected W2 u64 expert row tables (K=%d)\n", K);
            std::exit(1);
        }
        uint64_t words[3];
        CUDA(cudaMemcpy(words, row_tables[0], sizeof(words), cudaMemcpyDeviceToHost));
        if (words[0] != (inline_w2_u64::kFallback | uint64_t(offsets[0])) ||
            words[1] != (inline_w2_u64::kFallback | uint64_t(offsets[1])) || !inline_w2_u64::is_inline(words[2])) {
            std::fprintf(stderr, "expected both fallback and inline u64 W2 descriptors (K=%d)\n", K);
            std::exit(1);
        }
    } else {
        const uint32_t* row_tables[E];
        CUDA(cudaMemcpy(row_tables, prepared.table, sizeof(row_tables), cudaMemcpyDeviceToHost));
        if (!row_tables[0] || row_tables[E - 1]) {
            std::fprintf(stderr, "unexpected W2 expert row tables (K=%d)\n", K);
            std::exit(1);
        }
        uint32_t words[4];
        CUDA(cudaMemcpy(words, row_tables[0], sizeof(words), cudaMemcpyDeviceToHost));
        constexpr uint32_t kFb = (K == 768) ? inline_w2_tp3::kFallback : inline_w2::kFallback;
        const bool w2_in = (K == 768) ? inline_w2_tp3::is_inline(words[2]) : inline_w2::is_inline(words[2]);
        if (words[0] != (kFb | offsets[0]) || words[1] != (kFb | offsets[1]) || !w2_in ||
            (K == 768 && words[3] != (kFb | offsets[3]))) {
            std::fprintf(stderr, "expected both fallback and inline W2 descriptors (K=%d)\n", K);
            std::exit(1);
        }
    }

    for (bool ticket : {false, true}) {
        auto run = [&](bool encoded) {
            CUDA(cudaMemset(out, encoded ? 0xff : 0, M * H * sizeof(float)));
            return bench(s, [&] {
                const auto view = encoded ? lpt::detail::w2_rows(sc, tab, H, K) : lpt::W2Rows(tab);
                if (view.descriptors != encoded || view.table != (encoded ? prepared.table : tab)) {
                    std::fprintf(stderr, "unexpected W2 descriptor selection during capture (K=%d)\n", K);
                    std::exit(1);
                }
                auto launch = [&](auto flag) {
                    lpt::rt_moe_decode_w2_lpt_kernel<K, false, false, decltype(flag)::value, 0>
                        <<<144, 128, 0, s>>>(x, sx, p, ids, n, w, sc, view, rid, slot, shared,
                                              scratch, out, tickets, state, H, lpt::LptDirectMrSink{});
                };
                if (ticket) launch(std::true_type{});
                else launch(std::false_type{});
            });
        };
        const float ref = run(false);
        const auto values = read(out, M * H);
        const float opt = run(true);
        compare(values, out, "inline W2 FP32");
        compare(offsets, off, "prefill offsets");
        compare(blob, data, "hybrid bytes");
        for (auto v : read(tickets, M * H / 64)) assert(!v);
        for (auto v : read(state, lpt::kLptStateU32Count)) assert(!v);
        std::printf("W2 K=%d M6 ticket=%d us offsets %.3f inline %.3f\n", K, int(ticket), ref, opt);
    }
}

void w2(cudaStream_t s) {
    w2_width<576>(s);
    w2_width<768>(s);
    w2_width<1152>(s);
}
} // namespace

int main() {
    setenv("DS41_ROUTER_SHARED_LDG256", "1", 1);
    setenv("DS41_INLINE_W2_SCALES", "1", 1);
    unsetenv("DS41_DECODE_ATTN_HEAD_SPLIT");
    cudaStream_t s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    attention(s);
    router(s);
    w2(s);
    CUDA(cudaStreamDestroy(s));
    std::puts("[PASS] P41F GPU bit comparisons");
}
