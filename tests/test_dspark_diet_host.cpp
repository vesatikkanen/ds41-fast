// ============================================================================
// tests/test_dspark_diet_host.cpp — DSpark Diet Host Test Suite
//   Verifies:
//     1. Independent env gates (`DS41_DSPARK_MK_INT8`, `DS41_DSPARK_DIRECT_MR`)
//        + `p19c_online_eff` guard
//     2. Per-row symmetric INT8 Markov-256 quantizer accuracy (`cosine > 0.9995`,
//        top-1 agreement `>= 98%`, zero-row safety, strict BINV=1 determinism)
//     3. Direct-MR QKV & 1-Wave gating + `DsparkFullGraphKey` `p20a_flags` hashing
// ============================================================================

#include "ds41_dspark_diet.hpp"
#include "ds41_decode_graph.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fails;                                                                \
        }                                                                             \
    } while (0)

struct ScopedEnv {
    const char* name;
    bool had_old = false;
    std::string old_val;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had_old = true;
            old_val = v;
        }
    }
    void set(const char* val) const {
        if (val) setenv(name, val, 1);
        else unsetenv(name);
    }
    ~ScopedEnv() {
        if (had_old) setenv(name, old_val.c_str(), 1);
        else unsetenv(name);
    }
};

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_env_gates_and_policy() {
    using namespace ds41::dspark_diet_p20a;
    ScopedEnv e_mk("DS41_DSPARK_MK_INT8");
    ScopedEnv e_dmr("DS41_DSPARK_DIRECT_MR");

    // 1. Default (all unset):
    //    - MK_INT8: ON for Gumbel (!save_draft_logits), OFF for BlockVerify (save_draft_logits)
    //    - DIRECT_MR: ON
    e_mk.set(nullptr);
    e_dmr.set(nullptr);

    CHECK(should_use_dspark_mk_int8(/*save_draft_logits=*/false, /*p19c_online=*/false),
          "MK_INT8 default ON for Gumbel mode");
    CHECK(!should_use_dspark_mk_int8(/*save_draft_logits=*/true, /*p19c_online=*/false),
          "MK_INT8 default OFF for BlockVerify when unset");
    CHECK(!should_use_dspark_mk_int8(/*save_draft_logits=*/false, /*p19c_online=*/true),
          "MK_INT8 disabled when p19c_online_eff needs raw BF16 M_v");

    // Explicit DS41_DSPARK_MK_INT8=1 enables BOTH Gumbel and BlockVerify (except p19c_online)
    e_mk.set("1");
    CHECK(should_use_dspark_mk_int8(false, false), "MK_INT8=1 ON for Gumbel");
    CHECK(should_use_dspark_mk_int8(true, false),  "MK_INT8=1 ON for BlockVerify (exact-matched)");
    CHECK(!should_use_dspark_mk_int8(true, true),  "MK_INT8=1 still OFF for p19c_online_eff");

    // Explicit DS41_DSPARK_MK_INT8=0 disables everywhere
    e_mk.set("0");
    CHECK(!should_use_dspark_mk_int8(false, false), "MK_INT8=0 OFF for Gumbel");
    CHECK(!should_use_dspark_mk_int8(true, false),  "MK_INT8=0 OFF for BlockVerify");

    // Direct-MR defaults & toggles
    CHECK(env_dspark_direct_mr(), "DIRECT_MR default ON");
    e_dmr.set("0");
    CHECK(!env_dspark_direct_mr(), "DIRECT_MR=0 OFF");

    // Direct-MR gating guards
    CHECK(can_use_dspark_direct_mr_qkv(true, 4, true, true, true, true, true, 5 * 448, 12u * 1024 * 1024),
          "Direct-MR QKV eligible on TP4");
    CHECK(can_use_dspark_direct_mr_qkv(true, 3, true, true, true, true, true, 5 * 640, 12u * 1024 * 1024),
          "Direct-MR QKV eligible on three ranks, 640 columns per row");
    CHECK(!can_use_dspark_direct_mr_qkv(true, 3, true, false, true, true, true, 5 * 640, 12u * 1024 * 1024) &&
          !can_use_dspark_direct_mr_qkv(true, 3, false, true, true, true, true, 5 * 640, 12u * 1024 * 1024),
          "Direct-MR QKV off on three ranks without the GPU ring");
    CHECK(can_use_dspark_direct_mr_qkv(true, 2, true, true, true, true, true, 5 * 960, 12u * 1024 * 1024) &&
          can_use_dspark_direct_mr_1wave(true, 2, true, true, true, true, true, true, 80, ds41::kHiddenSize),
          "Direct-MR eligible on W=2");
    CHECK(!can_use_dspark_direct_mr_qkv(true, 5, true, true, true, true, true, 5 * 448, 12u * 1024 * 1024) &&
          !can_use_dspark_direct_mr_1wave(true, 5, true, true, true, true, true, true, 80, ds41::kHiddenSize),
          "Direct-MR disabled on W=5");
    CHECK(can_use_dspark_direct_mr_1wave(true, 3, true, true, true, true, true, true, 80, ds41::kHiddenSize),
          "Direct-MR 1-Wave eligible on three ranks");
    CHECK(!can_use_dspark_direct_mr_qkv(true, 1, true, true, true, true, true, 5 * 448, 12u * 1024 * 1024),
          "Direct-MR QKV disabled on W=1");
    CHECK(!can_use_dspark_direct_mr_qkv(true, 4, true, true, true, true, true, 7u * 1024 * 1024, 12u * 1024 * 1024),
          "Direct-MR QKV rejects payload > slot_rx_bytes");

    CHECK(can_use_dspark_direct_mr_1wave(true, 4, true, true, true, true, true, true, 80, ds41::kHiddenSize),
          "Direct-MR 1-Wave eligible for M=80 (C16)");
    CHECK(can_use_dspark_direct_mr_1wave(true, 4, true, true, true, true, true, true, 129, ds41::kHiddenSize) &&
          can_use_dspark_direct_mr_1wave(true, 4, true, true, true, true, true, true, ds41::kMaxVerifyRows, ds41::kHiddenSize),
          "Direct-MR 1-Wave eligible up to kMaxVerifyRows (M=192, B=64 blk=3)");
    CHECK(!can_use_dspark_direct_mr_1wave(true, 4, true, true, true, true, true, true, ds41::kMaxVerifyRows + 1, ds41::kHiddenSize),
          "Direct-MR 1-Wave rejects M > kMaxVerifyRows");
    CHECK(!can_use_dspark_direct_mr_1wave(true, 4, true, true, true, true, true, true, 5, 4096),
          "Direct-MR 1-Wave rejects H != 5120");

    // Graph key p20a_flags differentiation
    ds41::runtime::DsparkFullGraphKey k0{}, k1{};
    k0.B = 1; k0.K = 5; k0.blk = 5; k0.p20a_flags = 0u;
    k1 = k0; k1.p20a_flags = 0x09u;
    CHECK(!(k0 == k1), "DsparkFullGraphKey distinguishes p20a_flags");
    ds41::runtime::DsparkFullGraphKeyHash hasher;
    CHECK(hasher(k0) != hasher(k1), "DsparkFullGraphKeyHash hashes p20a_flags");
    std::printf("  [PASS] test_env_gates_and_policy\n");
}

void test_int8_markov_quantizer_and_parity() {
    using namespace ds41::dspark_diet_p20a;
    constexpr int V = 2048;
    constexpr int D = 256;
    std::mt19937 rng(20260417u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> mk_head(static_cast<size_t>(V) * D);
    for (int v = 0; v < V; ++v) {
        if (v == 17) {
            // Exact zero row edge case
            std::fill(mk_head.begin() + static_cast<size_t>(v) * D,
                      mk_head.begin() + static_cast<size_t>(v + 1) * D, 0.0f);
        } else {
            for (int d = 0; d < D; ++d) {
                float val = nd(rng);
                if (d == 0 && (v % 31 == 0)) val *= 6.0f; // heavy outlier channel
                mk_head[static_cast<size_t>(v) * D + d] = val;
            }
        }
    }

    std::vector<int8_t> w_i8_a(static_cast<size_t>(V) * D), w_i8_b(static_cast<size_t>(V) * D);
    std::vector<float> sc_a(V), sc_b(V);
    for (int v = 0; v < V; ++v) {
        sc_a[v] = quantize_row_sym_int8_p20a(&mk_head[static_cast<size_t>(v) * D], D, &w_i8_a[static_cast<size_t>(v) * D]);
        sc_b[v] = quantize_row_sym_int8_p20a(&mk_head[static_cast<size_t>(v) * D], D, &w_i8_b[static_cast<size_t>(v) * D]);
    }
    CHECK(w_i8_a == w_i8_b && sc_a == sc_b, "INT8 Markov quantizer is 100% BINV=1 deterministic");
    CHECK(sc_a[17] == 0.0f, "Zero row produces exact 0 scale");

    // Evaluate logits across 64 queries
    std::vector<float> ref_all, q_all;
    int top1_match = 0;
    constexpr int Q = 64;
    for (int qi = 0; qi < Q; ++qi) {
        std::vector<float> emb(D);
        for (int d = 0; d < D; ++d) emb[d] = nd(rng);
        // Inject realistic base logits with clear peak + close runner-ups
        std::vector<float> base(V);
        for (int v = 0; v < V; ++v) base[v] = nd(rng) * 2.0f;
        const int peak_tok = (qi * 37 + 13) % V;
        base[peak_tok] += 5.5f;

        int best_ref = 0, best_q = 0;
        float best_ref_v = -1e30f, best_q_v = -1e30f;
        for (int v = 0; v < V; ++v) {
            float d_ref = 0.0f, d_q = 0.0f;
            const float* hr = &mk_head[static_cast<size_t>(v) * D];
            const int8_t* hq = &w_i8_a[static_cast<size_t>(v) * D];
            for (int d = 0; d < D; ++d) {
                d_ref += emb[d] * hr[d];
                d_q   += emb[d] * static_cast<float>(hq[d]);
            }
            d_q *= sc_a[v];
            ref_all.push_back(d_ref);
            q_all.push_back(d_q);
            const float lr = base[v] + d_ref;
            const float lq = base[v] + d_q;
            if (lr > best_ref_v) { best_ref_v = lr; best_ref = v; }
            if (lq > best_q_v)   { best_q_v = lq;   best_q = v; }
        }
        if (best_ref == best_q) ++top1_match;
    }
    const double cos = cosine_sim(ref_all, q_all);
    const double acc = static_cast<double>(top1_match) / Q;
    std::printf("  [PASS] test_int8_markov_quantizer_and_parity: cosine=%.6f top1=%.1f%% (%d/%d)\n",
                cos, acc * 100.0, top1_match, Q);
    CHECK(cos > 0.9995, "INT8 Markov cosine > 0.9995");
    CHECK(acc >= 0.98,  "INT8 Markov top-1 agreement >= 98%");
}

} // namespace

int main() {
    std::printf("=== DSpark Diet Host Test Suite ===\n");
    test_env_gates_and_policy();
    test_int8_markov_quantizer_and_parity();
    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED with %d errors!\n", g_fails);
        return 1;
    }
    std::printf("ALL DSpark Diet host tests PASSED!\n");
    return 0;
}
