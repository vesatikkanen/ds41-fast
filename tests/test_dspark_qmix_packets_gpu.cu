// test_dspark_qmix_packets_gpu.cu: the drafts of the sampled token and block checks (DS41_QMIX_ALL_DEPTHS), one GB10.
//
// Runs the pack and the reduce kernel for every depth, as a draft does, with the packets where p19c_local_packets() puts
// them. All results must be the ones of a run with a buffer for each step. Until v0.20.3 one rank wrote the packets over
// the results: the first draft became -2013235812, the lower half of the start value -1e300. The test also shows that.
#include "ds41_dspark_int8_head.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ds41::runtime::dspark_int8;
namespace p19 = ds41::propcal_p19c;

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(e) REQUIRE((e) == cudaSuccess)

namespace {
constexpr int V = 4096, kCtas = 16, kMaxK = 8, kMaxB = 16, kRanks = 4;
constexpr size_t kPacket = sizeof(ds41::gumbel_top8::RankTop12LseCand);

template <class T> T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); CU(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> void put(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> get(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

// The buffers of the runtime, with its sizes for kMaxB chats.
struct Draft {
    void* step_pack   = dev<char>(size_t(kMaxB) * (kMaxK * sizeof(DsparkStepOut) > kPacket ? kMaxK * sizeof(DsparkStepOut) : kPacket));
    void* gather_pack = dev<char>(size_t(kRanks) * kMaxB * kPacket);
    DsparkStepOut* apart = dev<DsparkStepOut>(size_t(kMaxB) * kMaxK);
    double* part_s = dev<double>(size_t(kMaxB) * kCtas);
    int32_t *part_id = dev<int32_t>(size_t(kMaxB) * kCtas), *sam_tok = dev<int32_t>(kMaxB), *sam_ord = dev<int32_t>(kMaxB);
    float *conf = dev<float>(kMaxB), *logits = dev<float>(size_t(kMaxB) * kMaxK * V), *temps = dev<float>(kMaxB), *sam_p = dev<float>(kMaxB);
    uint64_t *seeds = dev<uint64_t>(kMaxB), *pos = dev<uint64_t>(kMaxB);
    int32_t *prev = dev<int32_t>(kMaxB), *ctx = dev<int32_t>(size_t(kMaxB) * p19::kSuffixCtxLen), *ctx_len = dev<int32_t>(kMaxB);
    p19::DsparkP19cStepOut* info = dev<p19::DsparkP19cStepOut>(size_t(kMaxB) * kMaxK);

    Draft() {
        std::vector<float> l(size_t(kMaxB) * kMaxK * V), t(kMaxB);
        for (size_t i = 0; i < l.size(); ++i) l[i] = static_cast<float>((i * 2654435761u) % 1000u) * 0.01f;
        std::vector<uint64_t> s(kMaxB), p(kMaxB);
        for (int b = 0; b < kMaxB; ++b) { t[b] = 0.7f + 0.02f * b; s[b] = 1000u + b; p[b] = 77u * b; }
        put(logits, l); put(temps, t); put(seeds, s); put(pos, p);
    }

    // `copy_too`: every second chat also has a token from its own text, with which the draft is mixed.
    std::vector<DsparkStepOut> run(p19::DsparkP19cGatherPkt* packets, DsparkStepOut* results, int bc, int K, bool copy_too) {
        CU(cudaMemset(results, 0, size_t(bc) * K * sizeof(DsparkStepOut)));
        CU(cudaMemset(ctx_len, 0, kMaxB * sizeof(int32_t)));
        for (int j = 0; j < K; ++j) {
            std::vector<double> s(size_t(bc) * kCtas);
            std::vector<int32_t> id(s.size()), tok(bc), ord(bc);
            std::vector<float> c(bc), ph(bc);
            for (int b = 0; b < bc; ++b) {
                for (int g = 0; g < kCtas; ++g) { s[b * kCtas + g] = (g * 7 + j + b) % kCtas; id[b * kCtas + g] = g * (V / kCtas) + 10 * j + b; }
                const bool with = copy_too && (b & 1) == 0;
                tok[b] = with ? 3000 + 10 * j + b : -1; ph[b] = with ? 0.8f : 0.0f; ord[b] = with ? 4 : 0; c[b] = 0.5f + 0.01f * j;
            }
            put(part_s, s); put(part_id, id); put(sam_tok, tok); put(sam_p, ph); put(sam_ord, ord); put(conf, c);
            dspark_p19c_pack_qmix_kernel<><<<bc, 256>>>(part_s, part_id, conf, logits, temps, 1.0, sam_tok, sam_p, sam_ord,
                                                        packets, bc, K, j, V, 0, kCtas, 0);
            dspark_p19c_reduce_qmix_kernel<><<<bc, 1>>>(packets, nullptr, seeds, pos, temps, 1.0, nullptr, results, info,
                                                        prev, ctx, ctx_len, bc, j, 1, 0, j * bc);
            CU(cudaDeviceSynchronize());
        }
        return get(results, size_t(bc) * K);
    }
};
} // namespace

int main() {
    Draft d;
    auto* const results = static_cast<DsparkStepOut*>(d.step_pack);
    auto* const old_place = static_cast<p19::DsparkP19cGatherPkt*>(d.step_pack);
    int bad = 0, mixed = 0;
    for (const bool copy_too : {false, true}) for (const int bc : {1, 2, 4, 8, 16}) for (const int K : {1, 2, 5, 8}) {
        const auto want = d.run(static_cast<p19::DsparkP19cGatherPkt*>(d.gather_pack), d.apart, bc, K, copy_too);
        const auto info = get(d.info, want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            REQUIRE(want[i].token_id >= 0 && want[i].token_id < V && want[i].token_id == info[i].token_id);
            mixed += info[i].sam_kind != 0u;
        }
        const auto got = d.run(p19c_local_packets(/*exchanged=*/false, d.step_pack, d.gather_pack), results, bc, K, copy_too);
        for (size_t i = 0; i < want.size(); ++i) {
            if (std::memcmp(&want[i], &got[i], sizeof(want[i])) == 0) continue;
            if (++bad <= 8) std::printf("chats=%d K=%d copy=%d depth=%d chat=%d: token %d instead of %d\n", bc, K, copy_too,
                                        int(i) / bc, int(i) % bc, got[i].token_id, want[i].token_id);
        }
    }
    REQUIRE(mixed > 0);
    REQUIRE(p19c_local_packets(true, d.step_pack, d.gather_pack) == old_place); // more ranks: as before
    const auto old = d.run(old_place, results, 1, 5, false);
    std::printf("packets over the results, as until v0.20.3: drafts %d %d %d %d %d\n",
                old[0].token_id, old[1].token_id, old[2].token_id, old[3].token_id, old[4].token_id);
    REQUIRE(old[0].token_id == -2013235812);
    std::printf("dspark qmix packets gpu: %s (%d wrong results)\n", bad ? "FAIL" : "OK", bad);
    return bad ? 1 : 0;
}
