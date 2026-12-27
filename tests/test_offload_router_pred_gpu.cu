// tests/test_offload_router_pred_gpu.cu — the next-layer guesses of the GPU against their host twin
//
// `launch_nvme_predict_next_layer_cold` for layer L+1, then for L+2 on the same stream
// (DS41_OFFLOAD_ROUTER_PRED_REACH=2). After each, the hint in the doorbell must be what `predict_host` and
// `merge_hint` make of the same scores: also when one of the layers has no guess and an old hint is still there.
//
// Every other trial lets the last CTA of the router kernel pick (DS41_OFFLOAD_ROUTER_PRED_FIRST=2): same hint, same scores, and
// its counter is back at 0.
//
// DS41_OFFLOAD_ROUTER_PRED_GATE4 and _LEARN: the 4-bit copy that the GPU makes has the bits of its host twin, its scores are
// those of the twin's weights, and runs of passes leave the corrected scores, the state and the hint that the twins leave.
//
// DS41_OFFLOAD_DOORBELL_FIRST: at the expert widths of one and two nodes, the router alone and the shared expert alone
// leave the same bytes as their common grid, for 1 to 32 rows.

#include "ds41_nvme_router_pred.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace rp = ds41::router_pred;
using ds41::tp2::Tp2DoorbellAbi;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(c) CHECK((c) == cudaSuccess)

// Random finite E4M3 values, or scales 2^-7 .. 2^-4.
static uint8_t* random_bytes(size_t n, bool scales, std::mt19937& rng) {
    std::vector<uint8_t> h(n);
    for (auto& v : h) {
        const uint32_t r = uint32_t(rng());
        v = scales ? uint8_t(120u + (r & 3u)) : uint8_t((r & 0x80u) | ((4u + ((r >> 8) & 3u)) << 3) | (r & 7u));
    }
    uint8_t* d = nullptr;
    CU(cudaMalloc(&d, n));
    CU(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
    return d;
}

static void test_doorbell_first(int width, std::mt19937& rng) {
    namespace df = ds41::decode_fused;
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, K = ds41::kTopK, kMaxM = 32;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<__nv_bfloat16> hx(size_t(kMaxM) * H), hg(size_t(E) * H);
    std::vector<float> hb(E);
    for (auto& v : hx) v = __float2bfloat16(gauss(rng));
    for (auto& v : hg) v = __float2bfloat16(0.02f * gauss(rng));
    for (auto& v : hb) v = 0.05f * gauss(rng);
    __nv_bfloat16 *x, *gate;
    float* bias;
    CU(cudaMalloc(&x, hx.size() * 2));
    CU(cudaMalloc(&gate, hg.size() * 2));
    CU(cudaMalloc(&bias, hb.size() * 4));
    CU(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(gate, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    const size_t w = size_t(width) * H;
    const uint8_t *a = random_bytes(size_t(kMaxM) * H, false, rng), *sa = random_bytes(size_t(kMaxM) * H / 32, true, rng);
    const uint8_t *w1 = random_bytes(w, false, rng), *s1 = random_bytes(w / 1024, true, rng);
    const uint8_t *w3 = random_bytes(w, false, rng), *s3 = random_bytes(w / 1024, true, rng);
    uint32_t *arrive, *ctr;
    CU(cudaMalloc(&arrive, size_t(width / 32) * 4));
    CU(cudaMalloc(&ctr, 64 * 4));
    CU(cudaMemset(arrive, 0, size_t(width / 32) * 4));
    CU(cudaMemset(ctr, 0, 64 * 4));
    // Everything that is compared, one block: scores, W1/W3 sums, FP8 output, its scales, ids, weights and the CSR.
    const size_t part[] = {size_t(kMaxM) * E * 4, size_t(2 * kMaxM) * width * 4, size_t(kMaxM) * width, size_t(kMaxM) * width / 32,
                           size_t(kMaxM) * K * 4, size_t(kMaxM) * K * 4, size_t(E) * 4, size_t(E + 1) * 4, size_t(kMaxM) * K * 4,
                           size_t(kMaxM) * K * 4, size_t(kMaxM) * K * 4, size_t(kMaxM) * K, 4};
    constexpr int kParts = int(sizeof(part) / sizeof(part[0]));
    size_t at[kParts + 1] = {};
    for (int i = 0; i < kParts; ++i) at[i + 1] = (at[i] + part[i] + 255) / 256 * 256;
    uint8_t* out;
    CU(cudaMalloc(&out, at[kParts]));
    cudaStream_t s, side;
    cudaEvent_t fork, join;
    CU(cudaStreamCreate(&s));
    CU(cudaStreamCreate(&side));
    CU(cudaEventCreate(&fork));
    CU(cudaEventCreate(&join));

    const auto f32 = [&](int i) { return reinterpret_cast<float*>(out + at[i]); };
    const auto i32 = [&](int i) { return reinterpret_cast<int32_t*>(out + at[i]); };
    const auto csr = [&](int m) {
        CU(df::launch_router_topk6_csr_p15i(f32(0), bias, ds41::pack::DTYPE_F32, i32(4), f32(5), i32(6), i32(7), i32(8), f32(9),
                                            i32(10), out + at[11], i32(12), ctr, m, s));
    };
    const auto read = [&]() {
        CU(cudaStreamSynchronize(side));
        CU(cudaStreamSynchronize(s));
        std::vector<uint8_t> h(at[kParts]);
        CU(cudaMemcpy(h.data(), out, h.size(), cudaMemcpyDeviceToHost));
        CU(cudaMemsetAsync(out, 0xCC, at[kParts], s));
        CU(cudaStreamSynchronize(s));
        return h;
    };
    (void)read();
    std::vector<uint8_t> first;
    for (int m = 1; m <= kMaxM; ++m) {
        CU(df::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(a, sa, w1, s1, w3, s3, f32(1), arrive, out + at[2], out + at[3],
                                                                     width, x, gate, f32(0), m, H, s));
        csr(m);
        const auto grid = read();
        // The launch order of src/runtime/26_moe.cuh.
        CU(df::launch_binv_router_only_gemv_p17e(x, gate, f32(0), m, width, H, s));
        csr(m);
        CU(cudaEventRecord(fork, s));
        CU(cudaStreamWaitEvent(side, fork, 0));
        CU(df::launch_shared_w1w3_swiglu_quant_p12(a, sa, w1, s1, w3, s3, f32(1), arrive, out + at[2], out + at[3], m, width, H, side));
        CU(cudaEventRecord(join, side));
        CU(cudaStreamWaitEvent(s, join, 0));
        const auto split = read();
        for (int i = 0; i < kParts; ++i) {
            if (std::memcmp(grid.data() + at[i], split.data() + at[i], part[i]) == 0) continue;
            std::fprintf(stderr, "FAIL doorbell first: width %d, %d rows, output %d differs\n", width, m, i);
            std::exit(1);
        }
        if (m == 1) first = grid;
        else CHECK(std::memcmp(first.data() + at[2], grid.data() + at[2], size_t(width)) == 0); // a row does not depend on m
    }
    CHECK(size_t(std::count(first.begin() + long(at[2]), first.begin() + long(at[2]) + width, uint8_t(0xCC))) < size_t(width) / 4);
    for (void* p : {(void*)x, (void*)gate, (void*)bias, (void*)a, (void*)sa, (void*)w1, (void*)s1, (void*)w3, (void*)s3, (void*)arrive,
                    (void*)ctr, (void*)out}) CU(cudaFree(p));
    CU(cudaEventDestroy(fork));
    CU(cudaEventDestroy(join));
    CU(cudaStreamDestroy(side));
    CU(cudaStreamDestroy(s));
    std::printf("PASS doorbell first: width %d, 1 to %d rows, 0 bytes differ\n", width, kMaxM);
}

// Passes of changing requests over layers 7 and 8. In each, layer 7 guesses for 8 and layer 8 for 9, with every way to start.
static void test_small_gate_and_correction() {
    namespace gg = ds41::guess_gate;
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, kL = 7, kPasses = 256;
    const int I = ds41::tp::NvmeOffloadSpec::for_world(1).inter_per_rank;
    std::mt19937 rng(21u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<uint16_t> gate(size_t(2) * E * H), norm(size_t(3) * H), x(size_t(rp::kMaxRows) * H);
    std::vector<float> bias(size_t(2) * E), offset(E);
    for (auto& v : gate) v = gg::bf16_near(0.03f * gauss(rng));
    for (auto& v : norm) v = gg::bf16_near(0.5f + 0.1f * gauss(rng));
    for (auto& v : bias) v = 0.05f * gauss(rng);
    for (auto& v : offset) v = 0.2f * gauss(rng);
    norm[3] = 0u;
    const auto up = [](const void* h, size_t bytes) {
        void* d = nullptr;
        CU(cudaMalloc(&d, bytes));
        CU(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
        return d;
    };
    const auto* d_gate   = static_cast<const uint16_t*>(up(gate.data(), gate.size() * 2));
    const auto* d_norm   = static_cast<const uint16_t*>(up(norm.data(), norm.size() * 2));
    const auto* d_bias   = static_cast<const float*>(up(bias.data(), bias.size() * 4));
    const auto* d_offset = static_cast<const float*>(up(offset.data(), offset.size() * 4));
    cudaStream_t st;
    CU(cudaStreamCreate(&st));
    uint8_t* d_small;
    CU(cudaMalloc(&d_small, 2 * gg::kLayerBytes));
    std::vector<uint8_t> want(gg::kLayerBytes), got(gg::kLayerBytes);
    std::vector<std::vector<uint8_t>> small;
    for (int l = 0; l < 2; ++l) {
        for (const bool factors : {false, true}) { // the last one stays
            const auto part = [&](const uint16_t* p, int i) { return factors ? p + size_t(i) * H : nullptr; };
            CU(gg::launch_build(d_gate + size_t(l) * E * H, part(d_norm, l + 1), part(d_norm, l), d_small + size_t(l) * gg::kLayerBytes, st));
            CU(cudaStreamSynchronize(st));
            CU(cudaMemcpy(got.data(), d_small + size_t(l) * gg::kLayerBytes, got.size(), cudaMemcpyDeviceToHost));
            gg::build_host(gate.data() + size_t(l) * E * H, part(norm.data(), l + 1), part(norm.data(), l),
                           reinterpret_cast<uint32_t*>(want.data()), reinterpret_cast<uint16_t*>(want.data() + gg::kWordBytes));
            CHECK(want == got);
        }
        small.push_back(want);
    }

    auto host = std::make_unique<rp::Correction>();
    std::memset(static_cast<void*>(host.get()), 0, sizeof(*host));
    auto back = std::make_unique<rp::Correction>();
    auto* d_state = static_cast<rp::Correction*>(up(host.get(), sizeof(*host)));
    __nv_bfloat16* d_x;
    float *d_raw, *d_real;
    const uint8_t** d_hot;
    uint64_t *d_seq, *d_key;
    Tp2DoorbellAbi* db;
    CU(cudaMalloc(&d_x, x.size() * 2));
    CU(cudaMalloc(&d_raw, rp::raw_bytes(true)));
    CU(cudaMemset(d_raw, 0, rp::raw_bytes(true)));
    CU(cudaMalloc(&d_real, rp::raw_bytes(false)));
    CU(cudaMalloc(&d_hot, size_t(E) * 8));
    CU(cudaMalloc(&d_seq, 8));
    CU(cudaMalloc(&d_key, 8));
    CU(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    std::memset(static_cast<void*>(db), 0, sizeof(*db));

    uint64_t seq = 500u, key = 1u;
    int hints = 0, corrected = 0, ways[8] = {};
    double worst = 0.0;
    std::vector<double> z(size_t(rp::kMaxRows) * E);
    for (int pass = 0; pass < kPasses; ++pass) {
        const int  M       = 1 + int(rng() % uint32_t(rp::kMaxRows));
        const bool learn   = rng() % 8u != 0u, gate4 = pass % 4 == 0, fused = pass % 2 == 1; // the full gate in one kernel is the default
        ways[(learn ? 4 : 0) + (gate4 ? 2 : 0) + (fused ? 1 : 0)] += 1;
        const bool fixed   = learn && pass % 5 == 0;
        if (rng() % 6u == 0u) ++key;
        const uint64_t k = rng() % 7u == 0u ? 0u : key;
        CU(cudaMemcpy(d_key, &k, 8, cudaMemcpyHostToDevice));
        for (int l = 0; l < 2; ++l) {
            ++seq;
            for (int i = 0; i < M * H; ++i) x[size_t(i)] = gg::bf16_near(gauss(rng));
            std::vector<float> real(size_t(M) * E);
            for (auto& v : real) v = rp::score_of(3.0f * gauss(rng));
            std::vector<const uint8_t*> hot(E, nullptr);
            for (auto& v : hot) if (rng() % 100u < 70u) v = reinterpret_cast<const uint8_t*>(uintptr_t(4096));
            CU(cudaMemcpy(d_x, x.data(), size_t(M) * H * 2, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_real, real.data(), real.size() * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_hot, hot.data(), hot.size() * 8, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_seq, &seq, 8, cudaMemcpyHostToDevice));
            rp::Extras extras{};
            if (gate4) extras.gate4 = d_small + size_t(l) * gg::kLayerBytes;
            if (learn) {
                extras.correction  = d_state;
                extras.real_scores = d_real;
                extras.run_key     = d_key;
                extras.offset      = fixed ? d_offset : nullptr;
            }
            const uint64_t before = db->prefetch_seq;
            CU(rp::launch_nvme_predict_next_layer_cold(
                d_x, reinterpret_cast<const __nv_bfloat16*>(d_gate + size_t(l) * E * H), d_bias + size_t(l) * E,
                ds41::pack::DTYPE_F32, d_hot, d_seq, db, d_raw, kL + 1 + l, M, I, 5u, st, nullptr, false, fused, extras));
            CU(cudaStreamSynchronize(st));
            std::vector<float> raw(size_t(M) * E), twin(size_t(M) * E);
            CU(cudaMemcpy(raw.data(), d_raw, raw.size() * 4, cudaMemcpyDeviceToHost));
            uint32_t arrived = 1u;
            CU(cudaMemcpy(&arrived, d_raw + size_t(rp::kMaxRows) * E, 4, cudaMemcpyDeviceToHost));
            CHECK(arrived == 0u);

            if (gate4) {
                const uint8_t* s = small[size_t(l)].data();
                gg::logits_host(reinterpret_cast<const uint32_t*>(s), reinterpret_cast<const uint16_t*>(s + gg::kWordBytes), x.data(), M, z.data());
            } else {
                for (int m = 0; m < M; ++m) {
                    for (int e = 0; e < E; ++e) {
                        double v = 0.0;
                        for (int c = 0; c < H; ++c) {
                            v += double(gg::bf16_up(x[size_t(m) * H + size_t(c)])) * gg::bf16_up(gate[(size_t(l) * E + size_t(e)) * H + size_t(c)]);
                        }
                        z[size_t(m) * E + size_t(e)] = v;
                    }
                }
            }
            for (size_t i = 0; i < twin.size(); ++i) twin[i] = rp::score_of(float(z[i]));
            if (learn) rp::correct_host(*host, twin.data(), real.data(), M, kL + 1 + l, seq, k, fixed ? offset.data() : nullptr);
            for (size_t i = 0; i < twin.size(); ++i) worst = std::max(worst, std::fabs(double(twin[i]) - raw[i]));
            CHECK(worst < 2e-4);
            corrected += learn && k != 0u && host->error_key[kL + 1 + l] == k;

            const auto guess = rp::predict_host(raw.data(), bias.data() + size_t(l) * E, M, 5u,
                                                [&](uint16_t e) { return hot[e] != nullptr; }, ds41::cold_shield::Rows{});
            CHECK(db->prefetch_seq == before + (guess.count > 0u ? 2u : 0u));
            if (guess.count == 0u) continue;
            ++hints;
            uint32_t names[rp::kMaxCandidates]{};
            const uint32_t n = rp::merge_hint(guess, rp::Prediction{}, 5u, ds41::tp2::kTp2DoorbellLookaheadLayer2, names);
            CHECK(db->prefetch_after_seq == seq && db->prefetch_layer == uint32_t(kL + 1 + l) && db->prefetch_count == n);
            for (uint32_t i = 0u; i < n; ++i) CHECK(db->prefetch_eids[i] == names[i]);
        }
        CU(cudaMemcpy(back.get(), d_state, sizeof(*back), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(back->error_key, host->error_key, sizeof(host->error_key)) == 0);
        CHECK(std::memcmp(back->guessed_seq, host->guessed_seq, sizeof(host->guessed_seq)) == 0);
        for (int l = kL; l < kL + 3; ++l) {
            for (int e = 0; e < E; ++e) {
                CHECK(std::fabs(back->error[l][e] - host->error[l][e]) < 2e-3f && std::fabs(back->guessed[l][e] - host->guessed[l][e]) < 2e-3f);
            }
        }
    }
    CHECK(hints > kPasses && corrected > kPasses / 4 && db->fault == 0u);
    CHECK(ways[4] > 20 && ways[5] > 60 && ways[6] > 20 && ways[0] > 0 && ways[1] > 0 && ways[2] > 0); // with and without the correction
    CU(cudaStreamDestroy(st));
    for (const void* p : {(const void*)d_gate, (const void*)d_norm, (const void*)d_bias, (const void*)d_offset, (const void*)d_small,
                          (const void*)d_state, (const void*)d_x, (const void*)d_raw, (const void*)d_real, (const void*)d_hot,
                          (const void*)d_seq, (const void*)d_key}) CU(cudaFree(const_cast<void*>(p)));
    CU(cudaFreeHost(db));
    std::printf("PASS small gate and correction: %d passes, %d hints, %d corrected guesses, scores within %.1e\n", kPasses, hints, corrected, worst);
}

// Time of the guess alone, one launch at a time: the full gate in two kernels, in one, and the small gate, for 1 to 16 rows.
static void time_guesses() {
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, kLayers = 32;
    const int I = ds41::tp::NvmeOffloadSpec::for_world(1).inter_per_rank;
    __nv_bfloat16 *x, *gate;
    uint8_t *small, *zero;
    float* raw;
    uint64_t* seq; // [kLayers] following requests, so each guess is corrected and corrects the one before. Behind them the key
    Tp2DoorbellAbi* db;
    CU(cudaMalloc(&x, size_t(rp::kMaxRows) * H * 2));
    CU(cudaMalloc(&gate, size_t(kLayers) * E * H * 2)); // more than the caches hold
    CU(cudaMalloc(&small, size_t(kLayers) * ds41::guess_gate::kLayerBytes));
    CU(cudaMalloc(&zero, sizeof(rp::Correction) + 65536u));
    CU(cudaMalloc(&raw, rp::raw_bytes(true)));
    CU(cudaMalloc(&seq, (kLayers + 1) * 8));
    uint64_t numbers[kLayers + 1];
    for (int l = 0; l <= kLayers; ++l) numbers[l] = 1u + uint64_t(l);
    CU(cudaMemcpy(seq, numbers, sizeof(numbers), cudaMemcpyHostToDevice));
    CU(cudaMemset(x, 0, size_t(rp::kMaxRows) * H * 2));
    CU(cudaMemset(gate, 0, size_t(kLayers) * E * H * 2));
    CU(cudaMemset(small, 0, size_t(kLayers) * ds41::guess_gate::kLayerBytes));
    CU(cudaMemset(zero, 0, sizeof(rp::Correction) + 65536u));
    CU(cudaMemset(raw, 0, rp::raw_bytes(true)));
    CU(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    std::memset(static_cast<void*>(db), 0, sizeof(*db));
    cudaStream_t st;
    cudaEvent_t a, b;
    CU(cudaStreamCreate(&st));
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    std::vector<rp::Correction> state(1);
    for (const int M : {1, 4, 6, 8, 16}) {
        float us[5] = {};
        for (int way = 0; way < 5; ++way) { // full + pick, full fused, small, small with the correction, full fused with the correction
            CU(cudaMemset(zero + 65536u, 0, sizeof(rp::Correction)));
            std::vector<float> t;
            for (int r = 0; r < 12; ++r) {
                CU(cudaEventRecord(a, st));
                for (int l = 0; l < kLayers; ++l) {
                    rp::Extras extras{};
                    if (way == 2 || way == 3) extras.gate4 = small + size_t(l) * ds41::guess_gate::kLayerBytes;
                    if (way >= 3) {
                        extras.correction  = reinterpret_cast<rp::Correction*>(zero + 65536u);
                        extras.real_scores = reinterpret_cast<const float*>(zero);
                        extras.run_key     = seq + kLayers;
                    }
                    CU(rp::launch_nvme_predict_next_layer_cold(
                        x, gate + size_t(l) * E * H, zero, ds41::pack::DTYPE_F32, reinterpret_cast<const uint8_t* const*>(zero),
                        seq + l, db, raw, 1 + l, M, I, 5u, st, nullptr, false, way == 1 || way == 4, extras));
                }
                CU(cudaEventRecord(b, st));
                CU(cudaEventSynchronize(b));
                float ms = 0.0f;
                CU(cudaEventElapsedTime(&ms, a, b));
                t.push_back(1000.0f * ms / kLayers);
            }
            std::sort(t.begin(), t.end());
            us[way] = t[t.size() / 2];
            CU(cudaMemcpy(state.data(), zero + 65536u, sizeof(rp::Correction), cudaMemcpyDeviceToHost));
            const uint64_t key = way >= 3 ? numbers[kLayers] : 0u; // did it correct?
            CHECK(state[0].error_key[1] == key && state[0].error_key[kLayers - 1] == key);
        }
        std::printf("TIME %2d rows, us per guess: full gate + pick %.2f, in one kernel %.2f, with the correction %.2f, 4 bits %.2f, with the correction %.2f\n",
                    M, us[0], us[1], us[4], us[2], us[3]);
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    CU(cudaStreamDestroy(st));
    for (void* p : {(void*)x, (void*)gate, (void*)small, (void*)zero, (void*)raw, (void*)seq}) CU(cudaFree(p));
    CU(cudaFreeHost(db));
}

int main() {
    test_small_gate_and_correction();
    time_guesses();
    for (const int w : {1, 2}) {
        std::mt19937 rng(uint32_t(40 + w));
        test_doorbell_first(ds41::tp::NvmeOffloadSpec::for_world(w).inter_per_rank, rng);
    }
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, kL = 7;
    constexpr uint32_t kL2 = ds41::tp2::kTp2DoorbellLookaheadLayer2;
    const int I = ds41::tp::NvmeOffloadSpec::for_world(1).inter_per_rank;
    std::mt19937 rng(11u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<__nv_bfloat16> x(size_t(rp::kMaxRows) * H), gate(size_t(2) * E * H);
    std::vector<float> bias(size_t(2) * E);
    for (auto& v : gate) v = __float2bfloat16(0.02f * gauss(rng));
    for (auto& v : bias) v = 0.05f * gauss(rng);
    __nv_bfloat16 *d_x, *d_gate;
    float *d_bias, *d_raw;
    const uint8_t** d_hot;
    uint64_t* d_seq;
    ds41::cold_shield::Rows* d_shield;
    Tp2DoorbellAbi* db;
    CU(cudaMalloc(&d_x, x.size() * 2));
    CU(cudaMalloc(&d_gate, gate.size() * 2));
    CU(cudaMalloc(&d_bias, bias.size() * 4));
    CU(cudaMalloc(&d_raw, rp::raw_bytes(true)));
    CU(cudaMemset(d_raw, 0, rp::raw_bytes(true)));
    CU(cudaMalloc(&d_hot, size_t(2) * E * 8));
    CU(cudaMalloc(&d_seq, 8));
    CU(cudaMalloc(&d_shield, sizeof(*d_shield)));
    CU(cudaHostAlloc(&db, sizeof(*db), cudaHostAllocMapped));
    std::memset(static_cast<void*>(db), 0, sizeof(*db));
    CU(cudaMemcpy(d_gate, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CU(cudaStreamCreate(&st));

    // In half of the trials both guesses get the state of the correction. Only the one for the next layer may use and change it.
    rp::Correction* d_state;
    float*          d_real;
    uint64_t*       d_key;
    float*          d_plain; // scores of the second guess without the correction
    Tp2DoorbellAbi* other;
    const uint64_t  key = 5u;
    auto            state = std::make_unique<rp::Correction>(), after = std::make_unique<rp::Correction>();
    std::vector<float> real(size_t(rp::kMaxRows) * E);
    for (auto& v : real) v = rp::score_of(gauss(rng));
    CU(cudaMalloc(&d_state, sizeof(*d_state)));
    CU(cudaMalloc(&d_real, real.size() * 4));
    CU(cudaMalloc(&d_key, 8));
    CU(cudaMalloc(&d_plain, rp::raw_bytes(true)));
    CU(cudaMemset(d_plain, 0, rp::raw_bytes(true)));
    CU(cudaHostAlloc(&other, sizeof(*other), cudaHostAllocMapped));
    std::memset(static_cast<void*>(other), 0, sizeof(*other));
    CU(cudaMemcpy(d_real, real.data(), real.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(d_key, &key, 8, cudaMemcpyHostToDevice));

    int only_second = 0, only_next = 0, both = 0, none = 0, filled = 0, learned = 0, changed = 0;
    uint64_t seq = 100u, line = 0u;
    for (int trial = 0; trial < 1500; ++trial) {
        const int      M = 1 + trial % rp::kMaxRows;
        const bool     fused = (trial / rp::kMaxRows) % 2 == 1; // both ways see every row count
        const uint32_t K = 1u + uint32_t(rng() % rp::kMaxCandidates);
        for (int i = 0; i < M * H; ++i) x[size_t(i)] = __float2bfloat16(gauss(rng));
        // From no expert to every expert in RAM, for each of the two layers.
        std::vector<const uint8_t*> hot(size_t(2) * E, nullptr);
        for (int l = 0; l < 2; ++l) {
            const uint32_t share = (rng() % 4u == 0u) ? 100u : 60u + uint32_t(rng() % 40u);
            for (int e = 0; e < E; ++e) {
                if (rng() % 100u < share) hot[size_t(l) * E + size_t(e)] = reinterpret_cast<const uint8_t*>(uintptr_t(4096));
            }
        }
        ds41::cold_shield::Rows shield{};
        if (M > 1 && M <= ds41::cold_shield::kMaxRows && trial % 3 == 0) {
            shield.rows = M;
            shield.live = 1 + int(rng() % uint32_t(M));
        }
        ++seq;
        CU(cudaMemcpy(d_x, x.data(), size_t(M) * H * 2, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_hot, hot.data(), hot.size() * 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_seq, &seq, 8, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_shield, &shield, sizeof(shield), cudaMemcpyHostToDevice));

        rp::Extras extras{};
        if ((trial / (2 * rp::kMaxRows)) % 2 == 1) { // every row count, both ways to start
            ++learned;
            for (int l = kL; l <= kL + 2; ++l) {
                for (int e = 0; e < E; ++e) state->error[l][e] = 0.3f * gauss(rng), state->guessed[l][e] = gauss(rng);
                state->error_key[l]   = key;
                state->guessed_seq[l] = seq - 1u; // both guesses would find something to learn
            }
            CU(cudaMemcpy(d_state, state.get(), sizeof(*state), cudaMemcpyHostToDevice));
            extras.correction  = d_state;
            extras.real_scores = d_real;
            extras.run_key     = d_key;
        }

        rp::Prediction guess[2]{};
        for (int l = 0; l < 2; ++l) {
            const uint64_t before = db->prefetch_seq;
            CU(rp::launch_nvme_predict_next_layer_cold(d_x, d_gate + size_t(l) * E * H, d_bias + size_t(l) * E,
                                                       ds41::pack::DTYPE_F32, d_hot + size_t(l) * E, d_seq, db, d_raw,
                                                       kL + 1 + l, M, I, K, st, d_shield, /*second=*/l == 1, fused, extras));
            CU(cudaStreamSynchronize(st));
            if (extras.correction != nullptr) {
                CU(cudaMemcpy(after.get(), d_state, sizeof(*after), cudaMemcpyDeviceToHost));
                const bool same = std::memcmp(after.get(), state.get(), sizeof(*after)) == 0;
                CHECK(same == (l == 1));
                changed += !same;
                *state = *after;
            }
            std::vector<float> raw(size_t(M) * E);
            CU(cudaMemcpy(raw.data(), d_raw, raw.size() * 4, cudaMemcpyDeviceToHost));
            if (l == 1 && extras.correction != nullptr) {
                CU(rp::launch_nvme_predict_next_layer_cold(d_x, d_gate + size_t(E) * H, d_bias + E, ds41::pack::DTYPE_F32, d_hot + E, d_seq, other,
                                                           d_plain, kL + 2, M, I, K, st, d_shield, /*second=*/true, fused));
                CU(cudaStreamSynchronize(st));
                std::vector<float> plain(raw.size());
                CU(cudaMemcpy(plain.data(), d_plain, plain.size() * 4, cudaMemcpyDeviceToHost));
                CHECK(std::memcmp(plain.data(), raw.data(), raw.size() * 4) == 0);
            }
            uint32_t arrived = 1u;
            CU(cudaMemcpy(&arrived, d_raw + size_t(rp::kMaxRows) * E, 4, cudaMemcpyDeviceToHost));
            CHECK(arrived == 0u);
            guess[l] = rp::predict_host(raw.data(), bias.data() + size_t(l) * E, M, K,
                                        [&](uint16_t e) { return hot[size_t(l) * E + e] != nullptr; }, shield);
            CHECK(db->prefetch_seq == before + (guess[l].count > 0u ? 2u : 0u));

            uint32_t want[rp::kMaxCandidates]{};
            const uint32_t n = rp::merge_hint(guess[0], guess[1], K, kL2, want);
            if (n == 0u) { // nothing to say: the old hint stays, and its request number gives it away
                CHECK(db->prefetch_after_seq == line);
                continue;
            }
            line = seq;
            CHECK(db->prefetch_after_seq == seq && db->prefetch_layer == uint32_t(kL + 1) && db->prefetch_count == n);
            uint64_t bm[ds41::tp2::kTp2DoorbellBitmapWords]{};
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK(db->prefetch_eids[i] == want[i]);
                if ((want[i] & kL2) == 0u) bm[want[i] >> 6u] |= 1ULL << (want[i] & 63u);
            }
            CHECK(std::memcmp(db->prefetch_bm, bm, sizeof(bm)) == 0);
        }
        const bool a = guess[0].count > 0u, b = guess[1].count > 0u;
        ++(a ? (b ? both : only_next) : (b ? only_second : none));
        filled += a && b && guess[0].count < K;
    }
    CHECK(only_second > 20 && only_next > 20 && both > 20 && none > 20 && filled > 20);
    CHECK(db->fault == 0u && learned > 500 && changed == learned);
    std::printf("PASS test_offload_router_pred_gpu: both %d (%d share a hint), next only %d, second only %d, none %d\n",
                both, filled, only_next, only_second, none);
    return 0;
}
