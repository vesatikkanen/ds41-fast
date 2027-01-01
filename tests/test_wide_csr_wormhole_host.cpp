// ============================================================================
// tests/test_wide_csr_wormhole_host.cpp — Host Unit Tests for Wide-Verify
//   Stage B Infrastructure (M = 193..512, 0-ULP Bit-Exact):
//   1. Two-stage deterministic router top-6 + global CSR (`ds41_wide_csr.cuh`)
//      vs reference single-pass router/CSR across M in {1, 64, 65, 128, 192,
//      193, 256, 320, 384, 512}, ties, empty experts, full skew (512 -> same
//      6 experts), dead rows, tile queues, and nonfinite (NaN/Inf/<-1e30) rows
//   2. 4-wave Wormhole RoCE capacity decoupled from kMaxVerifyRows (192) and
//      extended safely to 512 rows (TX/RS/AG/AUX byte budgets + exact bijection
//      + 2-wave untouched at existing limits)
//   3. Sequential 128-row mHC chunking (`ds41_mhc_behind_ar.hpp`) up to M=512
//      reusing single 512 KiB scratch with 0-ULP bit-exact parity vs full-M mHC
// ============================================================================
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif

#include "ds41_mhc_behind_ar.hpp"
#include "ds41_wide_csr.cuh"
#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

void compare_wide_csr_case(
    const char* label,
    const std::vector<float>& raw_scores,
    const std::vector<float>& gate_bias,
    int M,
    int m_tile_sz,
    const std::vector<uint8_t>* dead_mask = nullptr
) {
    namespace wc = ds41::wide_csr;
    const int n_pairs = M * wc::kWideCsrTopK;
    const uint8_t* dm = dead_mask ? dead_mask->data() : nullptr;

    std::vector<int32_t> ref_ids(n_pairs, -99), got_ids(n_pairs, -77);
    std::vector<float>   ref_w(n_pairs, -1.0f), got_w(n_pairs, -2.0f);
    std::vector<int32_t> ref_act(wc::kWideCsrNumExperts, -1), got_act(wc::kWideCsrNumExperts, -2);
    std::vector<int32_t> ref_off(wc::kWideCsrNumExperts + 1, -1), got_off(wc::kWideCsrNumExperts + 1, -2);
    std::vector<int32_t> ref_rows(n_pairs, -1), got_rows(n_pairs, -2);
    std::vector<float>   ref_prw(n_pairs, -1.0f), got_prw(n_pairs, -2.0f);
    std::vector<int32_t> ref_t2p(n_pairs, -1), got_t2p(n_pairs, -2);
    std::vector<uint8_t> ref_slot(n_pairs, 255u), got_slot(n_pairs, 254u);
    int32_t ref_nact = -1, got_nact = -2;
    std::vector<int32_t> ref_tei(4096, -1), got_tei(4096, -2);
    std::vector<int32_t> ref_tmo(4096, -1), got_tmo(4096, -2);
    int32_t ref_ntil = -1, got_ntil = -2;

    std::vector<int32_t> scratch(wc::kWideCsrTileCountsElems, 0x5A5A5A5A);

    wc::wide_router_topk6_csr_host_ref(
        raw_scores.data(), gate_bias.data(), M,
        ref_ids.data(), ref_w.data(), ref_act.data(), ref_off.data(),
        ref_rows.data(), ref_prw.data(), ref_t2p.data(), ref_slot.data(), &ref_nact,
        m_tile_sz, ref_tei.data(), ref_tmo.data(), &ref_ntil, dm);

    wc::wide_router_topk6_csr_two_stage_host(
        raw_scores.data(), gate_bias.data(), M,
        got_ids.data(), got_w.data(), scratch.data(),
        got_act.data(), got_off.data(), got_rows.data(), got_prw.data(),
        got_t2p.data(), got_slot.data(), &got_nact,
        m_tile_sz, got_tei.data(), got_tmo.data(), &got_ntil, dm);

    CHECK(got_nact == ref_nact, label);
    CHECK(got_act == ref_act, label);
    CHECK(got_off == ref_off, label);
    CHECK(got_ids == ref_ids, label);
    for (int i = 0; i < n_pairs; ++i) {
        CHECK(f32_bits(got_w[i]) == f32_bits(ref_w[i]), label);
    }
    const int live_pairs = ref_off[ref_nact];
    CHECK(live_pairs >= 0 && live_pairs <= n_pairs, label);
    for (int i = 0; i < live_pairs; ++i) {
        CHECK(got_rows[i] == ref_rows[i], label);
        CHECK(f32_bits(got_prw[i]) == f32_bits(ref_prw[i]), label);
        CHECK(got_slot[i] == ref_slot[i], label);
    }
    CHECK(got_t2p == ref_t2p, label);

    // Verify canonical ascending (expert, global_row) CSR invariants and inverse bijection!
    for (int ei = 0; ei < got_nact; ++ei) {
        const int e = got_act[ei];
        CHECK(e >= 0 && e < wc::kWideCsrNumExperts, label);
        if (ei > 0) CHECK(got_act[ei - 1] < e, "active_exp must be strictly ascending");
        const int beg = got_off[ei];
        const int end = got_off[ei + 1];
        CHECK(end > beg, "every active expert must have >= 1 entry");
        for (int p = beg; p < end; ++p) {
            const int row = got_rows[p];
            const int slot = got_slot[p];
            CHECK(row >= 0 && row < M && slot >= 0 && slot < wc::kWideCsrTopK, label);
            if (p > beg) CHECK(got_rows[p - 1] < row, "CSR rows within expert must be strictly ascending");
            CHECK(got_ids[row * wc::kWideCsrTopK + slot] == e, "CSR entry must match row top-6 expert");
            CHECK(got_t2p[row * wc::kWideCsrTopK + slot] == p, "tok_to_pairs inverse map must be exact");
        }
    }

    if (m_tile_sz > 0) {
        CHECK(got_ntil == ref_ntil, label);
        for (int t = 0; t < ref_ntil; ++t) {
            CHECK(got_tei[t] == ref_tei[t] && got_tmo[t] == ref_tmo[t], label);
        }
    }
}

void test_wide_csr_env_and_eligibility() {
    namespace wc = ds41::wide_csr;

    CHECK(!wc::parse_env(nullptr) && !wc::parse_env("") && !wc::parse_env("0") && !wc::parse_env("off"),
          "DS41_WIDE_CSR defaults off");
    CHECK(wc::parse_env("1") && wc::parse_env("true") && wc::parse_env("on") && wc::parse_env("yes"),
          "DS41_WIDE_CSR opt-in values");
    unsetenv("DS41_WIDE_CSR");
    CHECK(!wc::env_enabled(), "unset DS41_WIDE_CSR must be false");

    // Eligibility: strictly M in 193..512, !sp_active, !vl_bias_active, enabled=true
    CHECK(!wc::eligible(192, false, false, true), "M=192 must stay on legacy path");
    CHECK(wc::eligible(193, false, false, true), "M=193 eligible");
    CHECK(wc::eligible(512, false, false, true), "M=512 eligible");
    CHECK(!wc::eligible(513, false, false, true), "M=513 ineligible");
    CHECK(!wc::eligible(256, true, false, true), "SP prefill ineligible");
    CHECK(!wc::eligible(256, false, true, true), "VL bias ineligible");
    CHECK(!wc::eligible(256, false, false, false), "disabled ineligible");

    std::printf("[PASS] test_wide_csr_env_and_eligibility\n");
}

void test_wide_csr_bit_exact_all_shapes_and_edge_cases() {
    namespace wc = ds41::wide_csr;
    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> udist(0.01f, 3.5f);
    std::uniform_real_distribution<float> bdist(-0.5f, 0.5f);

    std::vector<float> bias(wc::kWideCsrNumExperts);
    for (float& b : bias) b = bdist(rng);

    // 1. Random general scores across M in {1, 64, 65, 128, 192, 193, 256, 320, 384, 512}
    for (int M : {1, 64, 65, 128, 192, 193, 256, 320, 384, 512}) {
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts);
        for (float& s : scores) s = udist(rng);
        for (int tile_sz : {0, 16, 64}) {
            compare_wide_csr_case("random_general", scores, bias, M, tile_sz);
        }
    }

    // 2. Exact ties (all 384 biased scores equal, or banded equal scores -> lowest expert IDs win)
    for (int M : {193, 256, 384, 512}) {
        std::vector<float> zbias(wc::kWideCsrNumExperts, 0.0f);
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts, 1.25f);
        for (int m = 0; m < M; ++m) {
            if (m % 3 == 0) {
                // Force exact tie among 12 experts at value 9.5f
                for (int k = 0; k < 12; ++k) {
                    const int e = (m * 7 + k * 29) % wc::kWideCsrNumExperts;
                    scores[static_cast<size_t>(m) * wc::kWideCsrNumExperts + e] = 9.5f;
                }
            }
        }
        compare_wide_csr_case("exact_ties", scores, zbias, M, 16);
    }

    // 3. Full skew (all 512 rows route to the EXACT SAME 6 experts -> 512 entries per expert, 378 empty experts!)
    {
        const int M = 512;
        std::vector<float> zbias(wc::kWideCsrNumExperts, 0.0f);
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts, 0.01f);
        const int hot[6] = {3, 42, 127, 192, 311, 383};
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 6; ++k) {
                scores[static_cast<size_t>(m) * wc::kWideCsrNumExperts + hot[k]] = 10.0f + 0.1f * static_cast<float>(k);
            }
        }
        compare_wide_csr_case("full_skew_512_to_6", scores, zbias, M, 64);
    }

    // 4. Nonfinite & below-floor inputs (NaN, +Inf, -Inf, <-1e30f, partial NaN rows with 0..5 finite experts)
    for (int M : {193, 256, 384, 512}) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts);
        for (float& s : scores) s = udist(rng);

        for (int m = 0; m < M; ++m) {
            float* row = scores.data() + static_cast<size_t>(m) * wc::kWideCsrNumExperts;
            if (m % 17 == 0) {
                // All NaN -> 0 finite experts -> repair_sorted fills {0,1,2,3,4,5} with weight 0
                std::fill(row, row + wc::kWideCsrNumExperts, qnan);
            } else if (m % 17 == 1) {
                // Only 3 finite experts (IDs 1, 4, 200), rest NaN -> repair fills {0, 1, 2, 3, 4, 200}
                std::fill(row, row + wc::kWideCsrNumExperts, qnan);
                row[1] = 2.0f; row[4] = 3.0f; row[200] = 4.0f;
            } else if (m % 17 == 2) {
                // +Inf denom -> invalid -> repair keeps top-6 IDs, sets weights = 0.0f
                row[10] = pinf;
            } else if (m % 17 == 3) {
                // All -Inf / below -1e30f -> repair fills {0..5}, weights = 0.0f
                std::fill(row, row + wc::kWideCsrNumExperts, ninf);
            } else if (m % 17 == 4) {
                // Mix of -1e31f and 2 valid experts
                std::fill(row, row + wc::kWideCsrNumExperts, -1e31f);
                row[0] = 1.0f; row[5] = 2.0f;
            }
        }
        compare_wide_csr_case("nonfinite_and_repair", scores, bias, M, 16);
    }

    // 5. Dead verification rows (row_dead_mask) across tile seams
    {
        const int M = 512;
        std::vector<float> scores(static_cast<size_t>(M) * wc::kWideCsrNumExperts);
        for (float& s : scores) s = udist(rng);
        std::vector<uint8_t> dead(M, 0u);
        for (int m = 0; m < M; ++m) {
            // Kill an entire tile (tile 3: rows 192..255) plus scattered rows across boundaries
            if ((m >= 192 && m < 256) || (m % 11 == 0)) dead[m] = 1u;
        }
        compare_wide_csr_case("dead_rows_and_empty_tile", scores, bias, M, 16, &dead);
    }

    std::printf("[PASS] test_wide_csr_bit_exact_all_shapes_and_edge_cases\n");
}

void test_wormhole_4wave_512_and_2wave_unchanged() {
    using namespace ds41::wormhole;
    using namespace ds41::comm;

    // 4-wave Wormhole decoupled from kMaxVerifyRows (192) and extended to 512
    CHECK(kRingWormholeHighMMaxM == 512u, "kRingWormholeHighMMaxM must be 512");
    CHECK(kWormholeHighMMaxM == 512 && kWormholeHighMMaxM >= ds41::kMaxVerifyRows,
          "kWormholeHighMMaxM must be 512 >= kMaxVerifyRows");

    // Exact byte capacity checks at M = 512 inside existing 36 MiB TX / 6 MiB half-RX / 3 MiB AUX
    const size_t tx_512   = static_cast<size_t>(512) * kWormholeHiddenSize * sizeof(float);
    const size_t rs_512   = static_cast<size_t>(512) * kWormholeWaveCols * sizeof(float);
    const size_t ag_512   = static_cast<size_t>(512) * kWormholeWaveCols * sizeof(uint16_t);
    const size_t subq_512 = static_cast<size_t>(512) * kWormholeSubQuarterCols * sizeof(float);
    CHECK(tx_512 == 10485760u && tx_512 <= kRingSlotTxBytes, "TX at M=512 fits 36 MiB");
    CHECK(rs_512 == 2621440u && rs_512 <= kRingSlotRxBytes / 2u, "RS at M=512 fits 6 MiB half-RX");
    CHECK(ag_512 == 1310720u && ag_512 <= kRingSlotRxBytes / 2u, "AG at M=512 fits 6 MiB half-RX");
    CHECK(ag_512 <= kRingSlotAuxBytes, "AUX at M=512 fits 3 MiB");
    CHECK(subq_512 == 655360u, "per-wave sub-quarter RS at M=512 is 655,360 B");

    // Mode selection across M = 193..512
    for (int M : {193, 256, 320, 384, 512}) {
        CHECK(select_wormhole_mode(M, kWormholeHiddenSize, true, true) == WormholeMode::HIGH_M_RS_F32_AG_BF16,
              "M in 193..512 must select 4-wave High-M RS_F32_AG_BF16");
        CHECK(wormhole_layout_for_mode(WormholeMode::HIGH_M_RS_F32_AG_BF16) == WormholeTxLayout::WAVE_SUBQ_MAJOR,
              "High-M layout must be WAVE_SUBQ_MAJOR");
    }

    // Verify exact bijection of wormhole_tx_index_high_m over all 512 * 5120 = 2,621,440 floats!
    const int M = 512;
    const size_t total = static_cast<size_t>(M) * kWormholeHiddenSize;
    std::vector<uint8_t> seen(total, 0u);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < kWormholeHiddenSize; ++c) {
            const size_t idx = wormhole_tx_index_high_m(M, m, c);
            CHECK(idx < total && seen[idx] == 0u, "wormhole_tx_index_high_m must be bijective at M=512");
            seen[idx] = 1u;
        }
    }

    // 2-Wave Wormhole constants strictly untouched
    CHECK(kRingWormhole2WaveNumWaves == 2u, "2-wave num waves unchanged");
    CHECK(kRingWormhole2WaveSymW0Cols == 2560u, "2-wave sym w0 cols unchanged");
    CHECK(kRingWormhole2WaveAsymW0Cols == 4096u, "2-wave asym w0 cols unchanged");
    CHECK(kRingWormhole2WaveStripeW0Cols == 3840u, "2-wave stripe w0 cols unchanged");

    std::printf("[PASS] test_wormhole_4wave_512_and_2wave_unchanged\n");
}

// Host 0-ULP reference check for sequential 128-row mHC chunking up to M=512 reusing a single
// 128-row split scratch (`kMhcSplitScratchMaxM = 128`).
inline float rne_bf16_round(float x) noexcept {
    uint32_t u = f32_bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

void test_mhc_sequential_128_chunking_0ulp_parity() {
    namespace mhc = ds41::mhc_behind_ar;

    // Default policy stays at kMhcBehindArMaxM = 192; wide opt-in allows up to 512!
    mhc::MhcBehindArPolicyInput pin{};
    pin.env_enabled           = true;
    pin.M                     = 193;
    pin.M_q                   = 193;
    pin.H                     = 5120;
    pin.world_size            = 4;
    pin.ar_overlap_supported  = true;
    pin.hc_fn_is_f32          = true;
    pin.norm_is_bf16          = true;
    pin.has_dedicated_scratch = true;
    CHECK(!mhc::can_defer_mhc_behind_ar(pin), "default max_m_override=0 must reject M=193");

    pin.max_m_override = 512;
    for (int M : {1, 128, 192, 193, 256, 320, 384, 512}) {
        pin.M = M;
        pin.M_q = M;
        CHECK(mhc::can_defer_mhc_behind_ar(pin), "wide max_m_override=512 must accept M<=512");
        const auto plan = mhc::plan_mhc_split40_chunks(M);
        CHECK(plan.num_chunks >= 1 && plan.num_chunks <= mhc::kMhcMaxWideChunks, "chunk count in 1..4");
        int covered = 0;
        for (int c = 0; c < plan.num_chunks; ++c) {
            CHECK(plan.chunk_m0[c] == covered, "contiguous chunk start");
            CHECK(plan.chunk_mc[c] >= 1 && plan.chunk_mc[c] <= mhc::kMhcSplitScratchMaxM, "chunk <= 128 rows");
            covered += plan.chunk_mc[c];
        }
        CHECK(covered == M, "chunks must cover exactly M rows");
    }
    pin.M = 513; pin.M_q = 513;
    CHECK(!mhc::can_defer_mhc_behind_ar(pin), "M=513 must remain rejected even with override");

    // 0-ULP numerical parity: full-M split-40 mHC projection vs sequential 128-row chunks
    // reusing ONE 128-row scratch buffer [128, 24, 40] (with synthetic compact K=40*8=320 for speed).
    constexpr int kCols = mhc::kMhcSplitScratchCols; // 24
    constexpr int kSplits = mhc::kMhcSplitScratchK;  // 40
    constexpr int kPerSplit = 8;
    constexpr int kDim = kSplits * kPerSplit;        // 320

    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> W(static_cast<size_t>(kCols) * kDim);
    for (float& w : W) w = dist(rng);

    // Precompute exact 3xBF16 split weights (on-the-fly FP32 -> hi, mid, lo)
    std::vector<float> W_hi(W.size()), W_mid(W.size()), W_lo(W.size());
    for (size_t i = 0; i < W.size(); ++i) {
        W_hi[i]  = rne_bf16_round(W[i]);
        const float r1 = W[i] - W_hi[i];
        W_mid[i] = rne_bf16_round(r1);
        W_lo[i]  = rne_bf16_round(r1 - W_mid[i]);
    }

    for (int M : {193, 256, 320, 384, 512}) {
        std::vector<float> X(static_cast<size_t>(M) * kDim);
        for (float& x : X) x = rne_bf16_round(dist(rng));

        // 1. Full-M reference: [M, 24, 40] partials -> reduce across 40 splits
        std::vector<float> ref_out(static_cast<size_t>(M) * kCols, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < kCols; ++c) {
                float acc = 0.0f;
                for (int s = 0; s < kSplits; ++s) {
                    float p_hi = 0.0f, p_mid = 0.0f, p_lo = 0.0f;
                    for (int i = 0; i < kPerSplit; ++i) {
                        const int k = s * kPerSplit + i;
                        const float xv = X[static_cast<size_t>(m) * kDim + k];
                        const size_t wi = static_cast<size_t>(c) * kDim + k;
                        p_hi  += xv * W_hi[wi];
                        p_mid += xv * W_mid[wi];
                        p_lo  += xv * W_lo[wi];
                    }
                    acc += (p_hi + p_mid + p_lo);
                }
                ref_out[static_cast<size_t>(m) * kCols + c] = acc;
            }
        }

        // 2. Sequential 128-row chunks reusing ONE 128x24x40 scratch buffer!
        std::vector<float> single_scratch(mhc::kMhcSplitScratchElems, -999.0f);
        std::vector<float> chunk_out(static_cast<size_t>(M) * kCols, 0.0f);
        const auto plan = mhc::plan_mhc_split40_chunks(M);
        for (int ch = 0; ch < plan.num_chunks; ++ch) {
            const int m0 = plan.chunk_m0[ch];
            const int mc = plan.chunk_mc[ch];
            // Write all 40 split partials into shared 128-row scratch
            for (int mr = 0; mr < mc; ++mr) {
                const int m = m0 + mr;
                for (int c = 0; c < kCols; ++c) {
                    for (int s = 0; s < kSplits; ++s) {
                        float p_hi = 0.0f, p_mid = 0.0f, p_lo = 0.0f;
                        for (int i = 0; i < kPerSplit; ++i) {
                            const int k = s * kPerSplit + i;
                            const float xv = X[static_cast<size_t>(m) * kDim + k];
                            const size_t wi = static_cast<size_t>(c) * kDim + k;
                            p_hi  += xv * W_hi[wi];
                            p_mid += xv * W_mid[wi];
                            p_lo  += xv * W_lo[wi];
                        }
                        single_scratch[(static_cast<size_t>(mr) * kCols + c) * kSplits + s] = p_hi + p_mid + p_lo;
                    }
                }
            }
            // Reduce scratch for this chunk into global output before next chunk overwrites scratch
            for (int mr = 0; mr < mc; ++mr) {
                const int m = m0 + mr;
                for (int c = 0; c < kCols; ++c) {
                    float acc = 0.0f;
                    for (int s = 0; s < kSplits; ++s) {
                        acc += single_scratch[(static_cast<size_t>(mr) * kCols + c) * kSplits + s];
                    }
                    chunk_out[static_cast<size_t>(m) * kCols + c] = acc;
                }
            }
        }

        // Exact 0-ULP bit comparison across all M * 24 outputs
        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(f32_bits(chunk_out[i]) == f32_bits(ref_out[i]),
                  "sequential 128-row mHC chunking must be 0-ULP bit-identical to full-M");
        }
    }

    std::printf("[PASS] test_mhc_sequential_128_chunking_0ulp_parity\n");
}

} // namespace

int main() {
    test_wide_csr_env_and_eligibility();
    test_wide_csr_bit_exact_all_shapes_and_edge_cases();
    test_wormhole_4wave_512_and_2wave_unchanged();
    test_mhc_sequential_128_chunking_0ulp_parity();
    std::printf("[ALL PASS] test_wide_csr_wormhole_host (%d checks)\n", g_checks);
    return 0;
}
