// tests/test_grammar_redraw_gpu.cu - the masked draw behind a pass equals a mask inside the pass, bit for bit, on one GB10.
//
// A pass keeps the hidden state of each row with its four streams mixed (rt_capture_last_hidden_kernel). Where a JSON schema
// refuses the winner of a row, sample_rows_masked() draws again from that state. Here with its kernels, on the vocabulary
// ranges of one to four ranks and their reduction, 16 rows per pass, greedy and at several temperatures, with equal rows in the
// head (exact ties, also between ranks):
//   1. the final norm of the stored state has the bits of the norm in the pass;
//   2. the free winner of a row, if its mask allows it, is the winner under the mask, with the same score bits;
//   3. any other row, drawn again among up to eight rows of the pass, gives the token and the score bits of the mask in the pass;
//   4. a row that is not finite or all zero is a fault in the free pass, with the mask and drawn again, whatever the mask allows;
//   5. all of this is the same for one to four ranks, and of equal scores the smallest allowed id wins, by its known number.
// That the 4-bit head gives the free winner of the dense head, ties included, is the subject of bench_lmhead_g16_2stage_gpu.
// Prints the time of the kernels of a redraw at the end (without the masks, the command, the uploads and the reduction).
#include "../src/ds41_tp4_runtime.cu"

#include <random>

namespace ds41::runtime {
namespace {
#define REQUIRE(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)
#define CU(...) REQUIRE((__VA_ARGS__) == cudaSuccess)
using BF   = __nv_bfloat16;
using Cand = DistributedArgmaxCandidate;
constexpr int H = kHiddenSize, M = 16, V = kVocabSize, kN = ds41::grammar::kMaxMaskedRows;
constexpr uint32_t kWords = ds41::grammar::vocab_words(V);

template <class T> T* dev(size_t n) { T* p = nullptr; CU(cudaMalloc(&p, n * sizeof(T))); CU(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> void put(T* d, const std::vector<T>& h) { CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> get(const T* d, size_t n) { std::vector<T> h(n); CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

// Weights around zero from a hash. Token ids that are 7 modulo 1000 repeat token 7: ties across every range.
__global__ void fill_head(BF* w) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(V) * H) return;
    size_t gid = i / H;
    const size_t k = i % H;
    if (gid % 1000u == 7u) gid = 7u;
    uint64_t x = (gid * H + k + 1u) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    w[i] = __float2bfloat16((static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.02f);
}

struct Winners { std::vector<Cand> free, masked; };
struct Draw { // the end of a pass, or a redraw
    BF *h4 = dev<BF>(size_t(M) * 4 * H), *x = dev<BF>(size_t(M) * H);
    float *mix = dev<float>(M * 4), *temps = dev<float>(M), *logits = dev<float>(size_t(M) * V);
    uint64_t *seeds = dev<uint64_t>(M), *pos = dev<uint64_t>(M);
    uint32_t* masks = dev<uint32_t>(size_t(M) * kWords);
    uint8_t*  active = dev<uint8_t>(M);
    double*   score = dev<double>(M);
    int32_t*  id = dev<int32_t>(M);
    Cand*     best = nullptr; // host memory, as in the runtime
    Draw() { CU(cudaMallocHost(&best, M * sizeof(Cand))); }
    void norm(const BF* w, int n) { rt_mhc_pre_mix_rmsnorm_kernel<<<n, 256>>>(h4, mix, w, pack::DTYPE_BF16, x, n, H, kRmsNormEps); }
    template <bool Masked> std::vector<Cand> argmax(const tp::Range& part, int n) {
        rt_lm_head_local_argmax_kernel<Masked><<<n, 256>>>(
            logits, seeds, pos, temps, score, id, n, static_cast<int>(part.size()), static_cast<int>(part.first),
            x, Masked ? masks : nullptr, Masked ? active : nullptr, Masked ? static_cast<int>(kWords) : 0);
        rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(score, id, best, n);
        CU(cudaGetLastError());
        CU(cudaDeviceSynchronize());
        return {best, best + n};
    }
    Winners winners(const BF* w, int world, int n, bool free) {
        std::vector<std::vector<Cand>> f, m;
        for (int rank = 0; rank < world; ++rank) {
            const auto part = tp::vocab_range(rank, world);
            CU(launch_linear_dense<false, 0>(x, w + size_t(part.first) * H, pack::DTYPE_BF16, logits, n, static_cast<int>(part.size()), H,
                                             1.0f, nullptr, nullptr));
            if (free) f.push_back(argmax<false>(part, n));
            m.push_back(argmax<true>(part, n));
        }
        const auto reduce = [&](const std::vector<std::vector<Cand>>& ranks) {
            std::vector<Cand> out;
            for (int i = 0; i < n && !ranks.empty(); ++i) {
                Cand g[4] = {};
                for (int rank = 0; rank < world; ++rank) g[rank] = ranks[size_t(rank)][size_t(i)];
                out.push_back(world == 1 ? g[0] : p36a::prompt_winner(g, static_cast<int>(i % world), world));
            }
            return out;
        };
        return {reduce(f), reduce(m)};
    }
};
bool same(const Cand& a, const Cand& b) { return a.token_id == b.token_id && std::memcmp(&a.score, &b.score, 8) == 0; }
bool fault(const Cand& c) { return numeric_guard::score_faulted(c.score); }

int run() {
    std::mt19937_64 rng(20u);
    auto *w = dev<BF>(size_t(V) * H), *norm_w = dev<BF>(H), *stored = dev<BF>(size_t(M) * H);
    fill_head<<<static_cast<unsigned>((size_t(V) * H + 255u) / 256u), 256>>>(w);
    CU(cudaGetLastError());
    std::vector<BF> nw(H);
    for (auto& v : nw) v = __float2bfloat16(0.5f + float(rng() % 1000u) * 1e-3f);
    put(norm_w, nw);
    const auto w7 = get(w + size_t(7) * H, H);
    Draw pass, again;
    std::vector<float> one(M * 4, 0.0f);
    for (int m = 0; m < M; ++m) one[size_t(m) * 4] = 1.0f;
    put(again.mix, one);
    put(again.active, std::vector<uint8_t>(M, 1u));
    put(pass.active, std::vector<uint8_t>(M, 1u));

    long kept[2] = {}, redrawn[2] = {}, tied = 0, moved = 0, moved_rank = 0, faults[2] = {};
    std::normal_distribution<float> gauss;
    for (int round = 0; round < 300; ++round) {
        std::vector<BF> h(size_t(M) * 4 * H);
        std::vector<float> mix(M * 4), temps(M);
        std::vector<uint64_t> seeds(M), pos(M);
        const float size = std::pow(10.0f, float(int(rng() % 5u)) - 2.0f);
        for (auto& v : h) v = __float2bfloat16(gauss(rng) * size);
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < 4; ++s) mix[size_t(m) * 4 + s] = gauss(rng) * 0.5f + 0.25f;
            temps[m] = m % 3 == 0 ? 0.0f : m % 3 == 1 ? 1.0f : 0.3f + 0.1f * float(rng() % 10u);
            seeds[m] = rng();
            pos[m]   = rng() % 1000000u;
            if (m % 4 != 0) continue; // these point at the repeated token, so that the best score is a tie
            const float sum = mix[size_t(m) * 4] + mix[size_t(m) * 4 + 1] + mix[size_t(m) * 4 + 2] + mix[size_t(m) * 4 + 3];
            for (int s = 0; s < 4; ++s) {
                for (int d = 0; d < H; ++d) {
                    auto& v = h[(size_t(m) * 4 + s) * H + d];
                    v = __float2bfloat16(__bfloat162float(v) * 0.05f + (sum > 0.0f ? 60.0f : -60.0f) * size * __bfloat162float(w7[d]));
                }
            }
        }
        const bool broken = round % 5 == 4; // row 5 all zero, row 10 with an infinity
        if (broken) {
            std::fill_n(h.begin() + size_t(5) * 4 * H, size_t(4) * H, __float2bfloat16(0.0f));
            h[size_t(10) * 4 * H + 77] = __float2bfloat16(std::numeric_limits<float>::infinity());
        }
        put(pass.h4, h); put(pass.mix, mix); put(pass.temps, temps); put(pass.seeds, seeds); put(pass.pos, pos);
        rt_capture_last_hidden_kernel<<<dim3((H + 255) / 256, M), 256>>>(pass.h4, pass.mix, nullptr, stored, nullptr, M, M, H);
        pass.norm(norm_w, M);
        const auto x_pass = get(pass.x, size_t(M) * H);

        std::vector<uint32_t> masks(size_t(M) * kWords);
        for (int m = 0; m < M; ++m) { // half of the tokens, few of them, three, all but the first ones, all
            uint32_t* mask = masks.data() + size_t(m) * kWords;
            const int kind = int(rng() % 5u), first = kind == 4 ? 0 : int(rng() % unsigned(V));
            if (kind == 0) for (uint32_t i = 0; i < kWords; ++i) mask[i] = uint32_t(rng());
            if (kind == 1) for (uint32_t i = 0; i < kWords; ++i) mask[i] = uint32_t(rng() & rng() & rng() & rng() & rng() & rng());
            if (kind == 2) for (int k = 0; k < 3; ++k) { const int t = int(rng() % unsigned(V)); mask[t >> 5] |= 1u << (t & 31); }
            if (kind >= 3) for (int t = first; t < V; ++t) mask[t >> 5] |= 1u << (t & 31);
        }
        put(pass.masks, masks);
        Winners one_rank;
        for (int world = 1; world <= 4; ++world) {
            const auto all = pass.winners(w, world, M, true);
            if (world == 1) one_rank = all;
            std::vector<int> refused;
            for (int m = 0; m < M; ++m) {
                const auto &free = all.free[size_t(m)], &want = all.masked[size_t(m)];
                const bool bad = broken && (m == 5 || m == 10);
                REQUIRE(fault(free) == bad && fault(want) == bad);
                const bool allowed = grammar::bit_allowed(masks.data() + size_t(m) * kWords, kWords, free.token_id);
                if (!allowed || bad) refused.push_back(m); // the engine stops at a fault, but its redraw would see it as well
                if (bad) { ++faults[allowed]; continue; }
                REQUIRE(same(free, one_rank.free[size_t(m)]) && same(want, one_rank.masked[size_t(m)]));
                if (temps[m] == 0.0f && free.token_id % 1000 == 7) { // every token of that kind has this score
                    int t = 7;
                    while (t < V && !grammar::bit_allowed(masks.data() + size_t(m) * kWords, kWords, t)) t += 1000;
                    REQUIRE(free.token_id == 7 && (t < V ? want.token_id == t && want.score == free.score : want.score < free.score));
                }
                if (allowed) {
                    REQUIRE(same(want, free));
                    ++kept[temps[m] > 0.0f];
                    tied += temps[m] == 0.0f && free.token_id % 1000 == 7;
                } else if (temps[m] == 0.0f && free.token_id % 1000 == 7 && want.token_id % 1000 == 7) {
                    ++moved;
                    const auto part = tp::vocab_range(0, world);
                    moved_rank += free.token_id < part.last && want.token_id >= part.last;
                }
            }
            std::shuffle(refused.begin(), refused.end(), rng);
            for (size_t off = 0; off < refused.size(); off += kN) {
                const int n = int(std::min<size_t>(kN, refused.size() - off));
                std::vector<float> t(n);
                std::vector<uint64_t> s(n), p(n);
                std::vector<uint32_t> k(size_t(n) * kWords);
                for (int i = 0; i < n; ++i) {
                    const int m = refused[off + size_t(i)];
                    CU(cudaMemcpy(again.h4 + size_t(i) * 4 * H, stored + size_t(m) * H, H * 2, cudaMemcpyDeviceToDevice));
                    t[i] = temps[m]; s[i] = seeds[m]; p[i] = pos[m];
                    std::copy_n(masks.data() + size_t(m) * kWords, kWords, k.data() + size_t(i) * kWords);
                }
                put(again.temps, t); put(again.seeds, s); put(again.pos, p); put(again.masks, k);
                again.norm(norm_w, n);
                const auto x = get(again.x, size_t(n) * H);
                const auto got = again.winners(w, world, n, false).masked;
                for (int i = 0; i < n; ++i) {
                    const int m = refused[off + size_t(i)];
                    if (broken && (m == 5 || m == 10)) { REQUIRE(fault(got[size_t(i)])); continue; }
                    REQUIRE(std::memcmp(x.data() + size_t(i) * H, x_pass.data() + size_t(m) * H, H * 2) == 0);
                    REQUIRE(same(got[size_t(i)], all.masked[size_t(m)]));
                    ++redrawn[temps[m] > 0.0f];
                }
            }
        }
    }
    { // Compare the GPU and CPU at and above the request floor, including nonzero ties.
        long rows = 0;
        for (int round = 0; round < 40; ++round) {
            std::vector<float> l(size_t(M) * V), t(M);
            std::vector<uint64_t> s(M), p(M);
            for (int m = 0; m < M; ++m) {
                const float shift = m % 3 == 0 ? -40.0f : m % 3 == 1 ? 0.0f : 12.0f, small[] = {0x1p-20f, 1e-6f, 1e-5f, 1e-4f, 0x1p-10f, 0.01f, 0.1f, 0.8f};
                t[size_t(m)] = small[(m + round) % 8]; s[size_t(m)] = rng(); p[size_t(m)] = rng() % 1000000u;
                for (int v = 0; v < V; ++v) l[size_t(m) * V + v] = gauss(rng) * 2.0f + shift;
                if (m % 4 == 3) for (int v = 0; v < V; ++v) l[size_t(m) * V + v] = v % 1000 == 7 ? 1.0f : -1.0f - std::fabs(gauss(rng));
            }
            if (round == 0) {
                SampleParams sp{3, 0x1p-110f, 1.0f, 0, 1.0f};
                take_filter(sp, V);
                s[0] = sp.seed; p[0] = 1; t[0] = sp.temperature;
                std::fill_n(l.begin(), V, 0.0f);
                l[0] = l[1] = 1.0f;
            }
            put(pass.logits, l); put(pass.temps, t); put(pass.seeds, s); put(pass.pos, p); put(pass.masks, std::vector<uint32_t>(size_t(M) * kWords, ~0u));
            put(pass.x, std::vector<BF>(size_t(M) * H, __float2bfloat16(1.0f)));
            const auto free = pass.argmax<false>(tp::vocab_range(0, 1), M), masked = pass.argmax<true>(tp::vocab_range(0, 1), M);
            for (int m = 0; m < M; ++m) {
                const auto cpu = grammar::sample_masked_token_exact(l.data() + size_t(m) * V, V, p[size_t(m)], SampleParams{s[size_t(m)], t[size_t(m)], 1.0f, 0}, nullptr, kWords);
                const auto &a = free[size_t(m)], &b = masked[size_t(m)];
                if (round == 0 && m == 0) REQUIRE(a.token_id == 1); // the larger Philox noise
                REQUIRE(same(a, b) && a.token_id == cpu.token_id && std::fabs(a.score - cpu.score) <= 1e-12 * std::max(1.0, std::fabs(cpu.score)));
                ++rows;
            }
        }
        std::printf("temperatures from 2^-20 to 0.8, the winner of the CPU: %ld rows\n", rows);
    }
    std::printf("free winner allowed, the same token and score under the mask: %ld greedy (%ld of them ties), %ld sampled\n", kept[0], tied, kept[1]);
    std::printf("drawn again, the same as with the mask in the pass: %ld greedy (%ld moved to an equal token, %ld of them on another rank), %ld sampled\n",
                redrawn[0], moved, moved_rank, redrawn[1]);
    std::printf("faults seen in all ways: %ld with an allowed winner, %ld with a refused one\n", faults[1], faults[0]);
    REQUIRE(kept[0] > 1000 && kept[1] > 1000 && redrawn[0] > 1000 && redrawn[1] > 1000 && tied > 100 && moved > 100 && moved_rank > 20);
    REQUIRE(faults[0] > 50 && faults[1] > 50);

    {
        std::vector<BF> h(size_t(M) * 4 * H, __float2bfloat16(0.0f)); // healthy rows, T=0 and T=1 in turn, half of the tokens allowed
        std::vector<uint32_t> masks(size_t(M) * kWords);
        std::vector<float> temps(M);
        for (int m = 0; m < M; ++m) for (int d = 0; d < H; ++d) h[size_t(m) * 4 * H + d] = __float2bfloat16(gauss(rng));
        for (int m = 0; m < M; ++m) temps[m] = float(m & 1);
        for (auto& v : masks) v = uint32_t(rng());
        put(again.h4, h); put(again.masks, masks); put(again.temps, temps);
    }
    for (int world = 1; world <= 4; ++world) {
        const auto part = tp::vocab_range(0, world);
        std::printf("kernels of a redraw on rank 0 of %d:", world);
        for (int n : {1, 2, 4, 8}) {
            std::vector<double> ms;
            for (int i = 0; i < 40; ++i) {
                CU(cudaDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                again.norm(norm_w, n);
                CU(launch_linear_dense<false, 0>(again.x, w, pack::DTYPE_BF16, again.logits, n, static_cast<int>(part.size()), H, 1.0f, nullptr, nullptr));
                rt_lm_head_local_argmax_kernel<true><<<n, 256>>>(again.logits, again.seeds, again.pos, again.temps, again.score, again.id,
                                                                 n, static_cast<int>(part.size()), 0, again.x, again.masks, again.active, int(kWords));
                rt_lm_head_pack_arg_cands_kernel<<<1, 32>>>(again.score, again.id, again.best, n);
                CU(cudaDeviceSynchronize());
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            std::sort(ms.begin(), ms.end());
            std::printf("  %d rows %.2f ms", n, ms[ms.size() / 2]);
        }
        std::printf("\n");
    }
    std::printf("PASS test_grammar_redraw_gpu\n");
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main() { return ds41::runtime::run(); }
