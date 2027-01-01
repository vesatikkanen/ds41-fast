#include "ds41_nvme_router_pred.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace rp = ds41::router_pred;
constexpr int E = ds41::kNumRoutedExperts, B = E / 8;
enum Fault { None, EarlyKey, ReverseRows, RoundTrip, SkipBlock, SwapNames, End };

static void test_switch() {
    const auto config = [](int world, const char* tile, const char* first = nullptr, const char* gate = nullptr,
                           const char* learn = nullptr) {
        return rp::resolve_config(world, nullptr, nullptr, nullptr, nullptr, nullptr, first, gate, learn, tile);
    };
    assert(!config(1, nullptr).tile && config(1, "1").tile);
    for (const char* off : {"", "0", "2", "11", "x"}) assert(!config(1, off).tile);
    for (int w : {2, 3, 4}) assert(!config(w, "1").tile);
    assert(!config(1, "1", "0").tile && !config(1, "1", "1").tile);
    assert(!config(1, "1", "2", "1").tile && !config(1, "1", "2", "0", "0").tile);
    assert(config(1, "1").extra_bytes() == config(1, nullptr).extra_bytes());
    setenv("DS41_OFFLOAD_ROUTER_PRED_TILE", "1", 1);
    assert(rp::config_from_env(1).tile && !rp::config_from_env(1, false).tile);
}

// One lane per score, then eight lanes fold the logits. Blocks can finish in any order.
static void tiled(rp::Correction& c, float* raw, const float* real, int rows, int next, uint64_t seq, uint64_t key,
                  const float* offset, const int (&blocks)[B], Fault fault) {
    const int own = next - 1;
    const bool update = key && c.guessed_seq[own] + 1 == seq;
    for (int b : blocks) {
        if (fault == SkipBlock && b == B - 1) continue;
        float z[128], r[128];
        for (int t = 0; t < rows * 8; ++t) {
            const int e = b * 8 + t % 8, i = (t / 8) * E + e;
            const float add = (offset ? offset[e] : 0.0f) + (key && c.error_key[next] == key ? c.error[next][e] : 0.0f);
            z[t] = rp::logit_of(raw[i]);
            if (update) r[t] = rp::logit_of(real[i]);
            if (add != 0.0f || fault == RoundTrip) raw[i] = rp::score_of(z[t] + add);
        }
        for (int t = 0; t < 8; ++t) {
            const int e = b * 8 + t;
            float guess = 0.0f, actual = 0.0f;
            for (int m = 0; m < rows; ++m) {
                const int i = (fault == ReverseRows ? rows - 1 - m : m) * 8 + t;
                guess += z[i];
                if (update) actual += r[i];
            }
            if (update) c.error[own][e] = rp::next_error(c.error[own][e], c.error_key[own] == key, actual / rows, c.guessed[own][e]);
            c.guessed[next][e] = guess / rows + (offset ? offset[e] : 0.0f);
        }
        if (fault == EarlyKey && update) c.error_key[own] = key;
    }
    if (update) c.error_key[own] = key;
    c.guessed_seq[next] = seq;
}

int main() {
    test_switch();
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> sample(-4.0f, 4.0f);
    const float edge[] = {0.0f, -0.0f, 1e-30f, 1.0f, std::sqrt(20.0f), 4.473f, 100.0f, 1e30f,
                          std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    int blocks[B], caught[End]{};
    std::iota(blocks, blocks + B, 0);
    for (int n = 0; n < 1024; ++n) {
        std::shuffle(blocks, blocks + B, rng);
        const int rows = 1 + n % rp::kMaxRows, next = 1 + n % (ds41::kNumLayers - 1), own = next - 1;
        const uint64_t key = n % 7 ? 17 : 0, seq = n % 23 ? 500 : 0;
        rp::Correction start{};
        start.guessed_seq[own] = seq - (n % 5 ? 1 : 2);
        start.error_key[own] = n % 3 ? key : 4;
        start.error_key[next] = n % 4 ? key : 4;
        std::vector<float> raw(rows * E), real(rows * E);
        float offset[E], bias[E];
        bool hot[E];
        for (int e = 0; e < E; ++e) {
            start.error[own][e] = sample(rng);
            start.guessed[own][e] = sample(rng);
            start.error[next][e] = sample(rng);
            offset[e] = e % 2 ? sample(rng) : -start.error[next][e];
            bias[e] = n % 11 ? sample(rng) : 0.0f;
            hot[e] = n % 17 == 0 || rng() % 3 == 0;
        }
        for (int i = 0; i < rows * E; ++i) {
            raw[i] = n % 11 == 0 ? 1.0f : n % 9 == 0 ? edge[rng() % 10] : rp::score_of(sample(rng));
            real[i] = n % 13 ? rp::score_of(sample(rng)) : edge[rng() % 10];
        }
        const float* fixed = n % 3 == 1 ? offset : nullptr;
        const ds41::cold_shield::Rows shield{std::min(rows, 14), n % 5 ? rows : 1};
        const auto pick = [&](const float* scores) {
            return rp::predict_host(scores, bias, rows, 1 + n % 6, [&](int e) { return hot[e]; }, shield);
        };
        auto ref = start;
        auto want = raw;
        rp::correct_host(ref, want.data(), real.data(), rows, next, seq, key, fixed);
        const auto names = pick(want.data());
        for (int f = None; f < End; ++f) {
            if (caught[f]) continue;
            auto got = start;
            auto scores = raw;
            tiled(got, scores.data(), real.data(), rows, next, seq, key, fixed, blocks, Fault(f));
            auto ids = pick(scores.data());
            if (f == SwapNames && ids.count >= 2) std::swap(ids.eids[0], ids.eids[1]);
            caught[f] = std::memcmp(&got, &ref, sizeof(ref)) || std::memcmp(scores.data(), want.data(), scores.size() * sizeof(float)) ||
                        ids.count != names.count || std::memcmp(ids.eids, names.eids, sizeof(ids.eids));
            assert(!caught[None]);
        }
    }
    for (int f = 1; f < End; ++f) assert(caught[f]);
    std::puts("PASS tiled correction, 1024 cases, 1..16 rows, scores, state and ordered names, 5 faults caught");
}
