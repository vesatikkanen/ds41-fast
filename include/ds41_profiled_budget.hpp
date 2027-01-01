#pragma once

// Profiled verify budget for concurrent speculative decode (2..64 active requests).
//
// Each step verifies Q rows: one root per request plus Q - B draft rows. A draft row pays off with
// the probability that its whole prefix is accepted, so the best Q rows are the B roots and the
// Q - B largest prefix survivals. The planner evaluates every feasible graph size and picks
//
//     argmax_Q (B + sum of the top Q - B survivals) / T(Q, B, context)
//
// T is a frozen table measured offline. No wall clock enters the decision, so it is a pure function
// of the request state. Rank 0 decides and broadcasts the rows, as for every other budget policy.
// The choice only changes speed: under shared-Gumbel or greedy verify each committed token is the
// target's own draw at that position, whichever rows are computed.
//
// With DS41_BUDGET_FINISH_WEIGHT the tokens of a request count less the sooner it will finish
// (finish_weights below), so the drafts go to the request that the others would have to wait for.
//
// The graph-size objective follows DeepSeek's DeepInfer (MIT), csrc/engine/mtp_varlen.hpp. This is an
// independent implementation; DeepInfer's online latency correction is deliberately not used.

#include "ds41_conc_unify.hpp"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::profiled_budget {

inline constexpr int kMinBatch     = 2;
inline constexpr int kMaxBatch     = 16;
inline constexpr int kExtMaxBatch  = 64; // extended concurrency ceiling under DS41_CONC_UNIFY=1 / DS41_PROFILED_BUDGET_MAX_C
inline constexpr int kWideMaxBatch = kMaxSlots; // active-128 ceiling (effective max_active_reqs > 64)
inline constexpr int kMaxRows      = 64; // default certified LM head and single-CTA router limit
inline constexpr int kExtMaxRows   = kMaxVerifyRows;
inline constexpr int kWideMaxRows  = 512; // active-128 wide decode row ceiling

// Graph sizes the planner may choose: every M up to 24, then the canonical decode buckets.
inline constexpr bool feasible_rows(int m) noexcept {
    return (m >= 1 && m <= 24) || m == 28 || m == 32 || m == 36 || m == 40 || m == 48 || m == 56 || m == 64;
}

// Extended canonical decode bucket predicate for M <= 192 (and opt-in wide buckets up to 512 when max_rows > 192).
inline constexpr bool feasible_rows_ext(int m, int max_rows = kMaxRows) noexcept {
    if (m > max_rows) return false;
    return feasible_rows(m) ||
           (max_rows > kMaxRows && (m == 80 || m == 96 || m == 128 || m == 160 || m == 192)) ||
           (max_rows > kExtMaxRows && (m == 224 || m == 256 || m == 288 || m == 320 ||
                                       m == 352 || m == 384 || m == 448 || m == 512));
}

// GO #1 (C=16 intermediate buckets): fill the 8/16/32-row gaps at B=16 across the 48->49,
// 64->65, and 96->97 dispatch cliffs without changing global feasibility for other batch sizes,
// sweep calibration, or B18 canonical snapping.
inline constexpr std::array<int, 8> kC16IntermediateBuckets = {
    44, 52, 60, 72, 88, 104, 112, 120
};

inline constexpr bool is_c16_intermediate_bucket(int m, int max_rows = kExtMaxRows) noexcept {
    if (m > max_rows) return false;
    return m == 44 || m == 52 || m == 60 ||
           (max_rows > kMaxRows && (m == 72 || m == 88 || m == 104 || m == 112 || m == 120));
}

// Eligible strictly on steady-state TP4 C=16 (16 live, 16 pre-partition eligible, 16 decode slots),
// excluding sweep calibration, TP2 NVMe offload prices, and strict canonical graph-bucket mode.
// Leaves B=1, B=4, B=8, B=64, B=128, and wider-cohort drain untouched; zero new env flags.
inline constexpr bool c16_intermediate_eligible(
    int batch_b,
    int live_reqs,
    int pre_partition_elig,
    bool tp4_policy_enabled,
    bool sweep,
    bool offload_budget_prices,
    bool strict_graph_buckets
) noexcept {
    return tp4_policy_enabled &&
           !sweep &&
           !offload_budget_prices &&
           !strict_graph_buckets &&
           batch_b == kMaxBatch &&
           live_reqs == kMaxBatch &&
           pre_partition_elig == kMaxBatch;
}

// Conservative GB10 TP4 hardware dispatch cliff setup surcharges at B=16:
//   - 48->49: P17E co-sched router+shared (<=48) & selective Z2B end; front-loaded inside 49..63
//             so M=48 (99.9 ms) and M=64 (119.6 ms) keep their measured anchors.
//   - 64->65: G16 LM head splits 1->2 passes (+0.40 ms), Wide QKV/Qb/Oa end (3-tile P12 QKV,
//             2-tile P12 Qb, TC96 Oa), mHC 4->6 groups, LPT RedAsync -> 4-wave Wormhole AR.
//   - 96->97: QKV 3->4 row tiles (+0.39 ms), Oa TC96 -> TC64x2, mHC 6->8 groups, shared W13 54->72 CTAs.
inline constexpr float kC16Cliff49StepMs = 1.2f;
inline constexpr float kC16Cliff65StepMs = 2.0f;
inline constexpr float kC16Cliff97StepMs = 1.2f;

// Verify-forward milliseconds at fixed row counts, per concurrency. Linear in between.
// GB10 TP4 medians; the last concurrency anchor holds above C=16. The C=4 and C=8 rows were measured
// again on four nodes for v0.13.0, C=2 and C=16 are from the earlier sweep. The new C=8 row lies above
// the C=16 row, so between 8 and 16 streams the price of a batch falls with C.
// Rows above the last knot cost `tail_ms_per_row` each at every concurrency, or with
// DS41_DECODE_M192_FAST bit 128 what `wide_ms` says.
inline constexpr int kNumKnots   = 9;
inline constexpr int kNumAnchors = 4;
inline constexpr std::array<int, kNumKnots>   kKnotRows   = {1, 8, 9, 16, 17, 24, 32, 48, 64};
inline constexpr std::array<int, kNumAnchors> kAnchorConc = {2, 4, 8, 16};

// The graph sizes above 64 rows (feasible_rows_ext).
inline constexpr int kNumWideKnots = 5;
inline constexpr std::array<int, kNumWideKnots> kWideKnotRows = {80, 96, 128, 160, 192};
static_assert(kWideKnotRows.back() == kExtMaxRows);

struct CostTable {
    std::array<std::array<float, kNumKnots>, kNumAnchors> ms = {{
        {19.4f, 36.7f, 40.1f, 53.8f, 58.2f, 70.4f, 84.3f, 102.9f, 120.3f}, // C=2
        {21.2f, 40.0f, 44.7f, 60.8f, 65.5f, 78.5f, 88.2f, 105.1f, 122.5f}, // C=4
        {28.6f, 44.2f, 48.7f, 65.0f, 69.3f, 83.7f, 98.0f, 114.9f, 132.3f}, // C=8
        {21.9f, 37.5f, 41.9f, 57.5f, 61.9f, 72.3f, 82.9f, 99.9f, 119.6f}, // C=16
    }};
    // Cost outside the verify forward (draft pass and host work), with `drafting` proposing requests.
    float overhead_ms           = 3.4f;
    float overhead_per_draft_ms = 0.5f;
    // Additive cost of the mean context length. Measured up to 2.6K tokens, held flat above 8K.
    float ctx_ms_per_1k  = 0.27f;
    float ctx_max_tokens = 8192.0f;

    // Additional per-slot concurrency cost above the C=16 anchor (disabled pending per-concurrency sweeps).
    float extra_conc_ms_per_slot = 0.0f;

    // Marginal cost of one verify row above M=64 up to M=192. Four nodes measured 0.91 ms before
    // the M=192 fast paths (fused epilogue, mHC behind the AllReduce, 4-wave Wormhole); 0.80 allows
    // for them and is to be measured again. The M=48..64 slope (1.23 ms at C=16) does not carry over.
    float tail_ms_per_row = 0.8f;

    // Marginal cost of one verify row above M=192 when wide decode rows (M=193..512) are active.
    // Measured on live 4x DGX Spark Ring4 (DS41_PROFILE_STEP=1, Active-128): M=160 -> ~240 ms,
    // M=270 -> ~280 ms (+40 ms / +110 rows = 0.36 ms/row), with mhc_behind_ar + 1-CTA fused
    // Ring-mHC extending that flat regime across M=193..512. Strictly unused when allow_wide_rows
    // is false, so all M <= 192 (C=1..64 default) plans remain bit-for-bit identical.
    static constexpr float kDefaultWideTailMsPerRow = 0.36f;
    float wide_tail_ms_per_row = kDefaultWideTailMsPerRow;

    // DS41_DECODE_M192_FAST bit 128: the price of each graph size above 64 rows instead, in ms on top
    // of M=64, linear in between. A flat price hides that 160 rows cost far more than 128. The shape is
    // the C=64 sweep of v0.12 (+20.0, +34.1, +57.2, +96.6, +115.6 ms), scaled like the 0.8 above, so
    // 192 rows keep their price. Measured without bits 2 to 64: they lower the last two entries, which
    // "wide:" in DS41_PROFILED_BUDGET_TABLE can then replace.
    bool wide = false;
    bool allow_wide_rows = false; // true only when effective max_active_reqs > 64 widens decode_max_m > 192
    std::array<float, kNumWideKnots> wide_ms = {17.7f, 30.2f, 50.7f, 85.6f, 102.4f};

    float above_64_ms(int rows) const noexcept {
        const int cap = allow_wide_rows ? kWideMaxRows : kExtMaxRows;
        const int r = std::min(rows, cap);
        if (!wide) {
            if (r <= kExtMaxRows) {
                return tail_ms_per_row * static_cast<float>(r - kKnotRows.back());
            }
            return tail_ms_per_row * static_cast<float>(kExtMaxRows - kKnotRows.back()) +
                   wide_tail_ms_per_row * static_cast<float>(r - kExtMaxRows);
        }
        if (r > kExtMaxRows) {
            return wide_ms.back() + wide_tail_ms_per_row * static_cast<float>(r - kExtMaxRows);
        }
        int   r0 = kKnotRows.back();
        float t0 = 0.0f;
        size_t k = 0;
        while (r > kWideKnotRows[k]) { r0 = kWideKnotRows[k]; t0 = wide_ms[k]; ++k; }
        return t0 + (wide_ms[k] - t0) * static_cast<float>(r - r0) / static_cast<float>(kWideKnotRows[k] - r0);
    }

    float forward_ms(int rows, int conc) const noexcept {
        const int m_clamped = std::max(1, std::min(rows, kKnotRows.back()));
        size_t k = 1;
        while (k + 1 < kKnotRows.size() && m_clamped > kKnotRows[k]) ++k;
        const float tm = static_cast<float>(m_clamped - kKnotRows[k - 1]) /
                         static_cast<float>(kKnotRows[k] - kKnotRows[k - 1]);
        const auto at = [&](size_t a) noexcept {
            return ms[a][k - 1] + tm * (ms[a][k] - ms[a][k - 1]);
        };
        const int c_clamped = std::max(kAnchorConc.front(), std::min(conc, kAnchorConc.back()));
        size_t a = 1;
        while (a + 1 < kAnchorConc.size() && c_clamped > kAnchorConc[a]) ++a;
        const float tc = static_cast<float>(c_clamped - kAnchorConc[a - 1]) /
                         static_cast<float>(kAnchorConc[a] - kAnchorConc[a - 1]);
        float res = at(a - 1) + tc * (at(a) - at(a - 1));
        if (rows > kKnotRows.back()) res += above_64_ms(rows);
        if (conc > kAnchorConc.back()) {
            const int max_c = allow_wide_rows ? kWideMaxBatch : kExtMaxBatch;
            const int extra_c = std::min(conc, max_c) - kAnchorConc.back();
            res += extra_conc_ms_per_slot * static_cast<float>(extra_c);
        }
        return res;
    }

    float step_ms(int rows, int conc, int drafting, float mean_ctx) const noexcept {
        const float ctx = std::isfinite(mean_ctx) ? std::max(0.0f, std::min(mean_ctx, ctx_max_tokens)) : 0.0f;
        return forward_ms(rows, conc) + overhead_ms + overhead_per_draft_ms * static_cast<float>(std::max(0, drafting)) +
               ctx_ms_per_1k * ctx / 1000.0f;
    }

    // Additional C=16 TP4 hardware-cliff surcharge at 48->49, 64->65, and 96->97.
    // Preserves global CostTable anchors, parsing, digest, and strict monotonicity across M=1..192.
    float c16_cliff_delta_ms(int rows) const noexcept {
        if (rows <= 48) return 0.0f;
        if (rows < 64) {
            // Front-load the 48->49 cliff inside 49..63 while keeping M=48 and M=64 anchored.
            const float span48_64 = std::max(0.0f, ms[3][8] - ms[3][7]);
            const float step49 = std::min(kC16Cliff49StepMs, 0.5f * span48_64);
            return step49 * static_cast<float>(64 - rows) / 16.0f;
        }
        if (rows == 64) return 0.0f;
        if (!wide) {
            return (rows <= 96) ? kC16Cliff65StepMs : (kC16Cliff65StepMs + kC16Cliff97StepMs);
        }
        // Under wide knots (DS41_DECODE_M192_FAST bit 128), wide_ms[0] (M=80) and wide_ms[2] (M=128)
        // already bake in the measured 64->80 and 96->128 increments; front-load only the
        // intermediate intervals 65..79 and 97..127 without double-counting the anchors.
        if (rows < 80) {
            const float step65 = std::min(kC16Cliff65StepMs, 0.5f * std::max(0.0f, wide_ms[0]));
            return step65 * static_cast<float>(80 - rows) / 16.0f;
        }
        if (rows > 96 && rows < 128) {
            const float span96_128 = std::max(0.0f, wide_ms[2] - wide_ms[1]);
            const float step97 = std::min(kC16Cliff97StepMs, 0.5f * span96_128);
            return step97 * static_cast<float>(128 - rows) / 32.0f;
        }
        return 0.0f;
    }

    float c16_forward_ms(int rows) const noexcept {
        return forward_ms(rows, kMaxBatch) + c16_cliff_delta_ms(rows);
    }

    float c16_step_ms(int rows, int drafting, float mean_ctx) const noexcept {
        return step_ms(rows, kMaxBatch, drafting, mean_ctx) + c16_cliff_delta_ms(rows);
    }

    // Build a post-draft CostTable whose already-executed DSpark draft cost is fixed as sunk
    // overhead across ALL candidate verify sizes M (never double-charged, never refunded on trim,
    // and exact across multi-tile B_sp > 64 batches and copy-mixed steps where drafting != neural_b).
    CostTable with_sunk_draft_body_rows(int actual_body_rows) const noexcept {
        CostTable c = *this;
        if (actual_body_rows > 0) {
            c.overhead_ms += overhead_per_draft_ms *
                (static_cast<float>(actual_body_rows) / static_cast<float>(ds41::kDsparkBlockSize));
        }
        c.overhead_per_draft_ms = 0.0f;
        return c;
    }

    // The overhead stays: most of it is host work, which does not depend on the number of ranks.
    void scale(const tp3_cost::Scale& s) noexcept {
        if (!s.on()) return;
        for (auto& row : ms) {
            const float one_row = row[0];
            for (float& v : row) v = static_cast<float>(s.step(v, one_row));
        }
        for (float& v : wide_ms) v *= static_cast<float>(s.more_rows);
        tail_ms_per_row      *= static_cast<float>(s.more_rows);
        wide_tail_ms_per_row *= static_cast<float>(s.more_rows);
        ctx_ms_per_1k        *= static_cast<float>(s.context);
    }

    // Reads one non-decreasing list of positive values up to ';' or the end, and moves `s` behind it.
    template <size_t N>
    static bool parse_row(const char*& s, std::array<float, N>& row) noexcept {
        for (size_t k = 0; k < N; ++k) {
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            if (end == s || !std::isfinite(v) || v <= 0.0f || (k > 0 && v < row[k - 1])) return false;
            row[k] = v;
            const bool last = k + 1 == N;
            if (!last && *end != ',') return false;
            if (last && *end != ';' && *end != '\0') return false;
            s = (*end == '\0') ? end : end + 1;
        }
        return true;
    }

    // "C:ms,ms,...;C:...;tail:ms;wide_tail:ms" with one value per entry of kKnotRows. Replaces the
    // listed anchors, with "tail" the price of a row in M=65..192, and with "wide_tail" the price of
    // a row in M=193..512. Omitted fields keep their built-in values.
    // "wide:ms,ms,ms,ms,ms" replaces `wide_ms`. Without DS41_DECODE_M192_FAST bit 128 it is unknown.
    // All or nothing: any malformed, unknown, non-positive or decreasing entry rejects the string.
    bool parse(const char* s) noexcept {
        if (!s || !*s) return false;
        CostTable next = *this;
        while (*s) {
            char* end = nullptr;
            constexpr char kTail[] = "tail:";
            constexpr size_t kTailLen = sizeof(kTail) - 1;
            if (std::strncmp(s, kTail, kTailLen) == 0) {
                s += kTailLen;
                const float v = std::strtof(s, &end);
                if (end == s || !std::isfinite(v) || v <= 0.0f || (*end != ';' && *end != '\0')) return false;
                next.tail_ms_per_row = v;
                s = (*end == '\0') ? end : end + 1;
                continue;
            }
            constexpr char kWideTail[] = "wide_tail:";
            constexpr size_t kWideTailLen = sizeof(kWideTail) - 1;
            if (std::strncmp(s, kWideTail, kWideTailLen) == 0) {
                s += kWideTailLen;
                const float v = std::strtof(s, &end);
                if (end == s || !std::isfinite(v) || v <= 0.0f || (*end != ';' && *end != '\0')) return false;
                next.wide_tail_ms_per_row = v;
                s = (*end == '\0') ? end : end + 1;
                continue;
            }
            constexpr char kWide[] = "wide:";
            if (wide && std::strncmp(s, kWide, sizeof(kWide) - 1) == 0) {
                s += sizeof(kWide) - 1;
                if (!parse_row(s, next.wide_ms)) return false;
                continue;
            }
            const long c = std::strtol(s, &end, 10);
            const auto it = std::find(kAnchorConc.begin(), kAnchorConc.end(), static_cast<int>(c));
            if (end == s || *end != ':' || it == kAnchorConc.end()) return false;
            auto& row = next.ms[static_cast<size_t>(it - kAnchorConc.begin())];
            s = end + 1;
            if (!parse_row(s, row)) return false;
        }
        *this = next;
        return true;
    }

    bool equals(const CostTable& o) const noexcept {
        return ms == o.ms &&
               overhead_ms == o.overhead_ms &&
               overhead_per_draft_ms == o.overhead_per_draft_ms &&
               ctx_ms_per_1k == o.ctx_ms_per_1k &&
               ctx_max_tokens == o.ctx_max_tokens &&
               extra_conc_ms_per_slot == o.extra_conc_ms_per_slot &&
               tail_ms_per_row == o.tail_ms_per_row &&
               wide_tail_ms_per_row == o.wide_tail_ms_per_row &&
               wide == o.wide && (!wide || wide_ms == o.wide_ms);
    }

    uint64_t digest() const noexcept {
        uint64_t h = 0x504254424C303032ULL; // "PBTBL002"
        auto mix_f = [&](float f) noexcept {
            uint32_t bits = 0u;
            std::memcpy(&bits, &f, sizeof(bits));
            for (int i = 0; i < 4; ++i) {
                h ^= static_cast<uint64_t>((bits >> (8 * i)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        for (const auto& row : ms) {
            for (float v : row) mix_f(v);
        }
        mix_f(overhead_ms);
        mix_f(overhead_per_draft_ms);
        mix_f(ctx_ms_per_1k);
        mix_f(ctx_max_tokens);
        mix_f(extra_conc_ms_per_slot);
        mix_f(tail_ms_per_row);
        if (wide) {
            for (float v : wide_ms) mix_f(v);
        }
        if (wide_tail_ms_per_row != kDefaultWideTailMsPerRow) {
            h ^= 0x57ULL; // domain tag 'W' so custom wide_tail cannot collide with default
            h *= 1099511628211ULL;
            mix_f(wide_tail_ms_per_row);
        }
        return h ? h : 0x504254424C303032ULL;
    }
};

// DS41_BUDGET_FINISH_WEIGHT: exponent of finish_weights(). On (1.5) at three ranks, off elsewhere.
inline constexpr float kThreeRankFinishWeight = 1.5f;
inline constexpr float kMaxFinishWeight       = 3.0f;

inline float finish_weight_from_env(int world) noexcept {
    const float def = world == 3 ? kThreeRankFinishWeight : 0.0f;
    const char* v = std::getenv("DS41_BUDGET_FINISH_WEIGHT");
    if (!v || !*v) return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(x)) return def;
    return std::clamp(x, 0.0f, kMaxFinishWeight);
}

// Committed tokens per decode step of one request.
struct EmitRate {
    float value = 2.5f;
    void observe(int emitted) noexcept {
        value = std::max(1.0f, value + 0.1f * (static_cast<float>(emitted) - value));
    }
};

// What a token of each request is worth: 1 for the one with the most decode steps left, down to
// exp(-beta) for one that is about to finish. remaining = tokens up to max_tokens.
inline std::vector<float> finish_weights(const std::vector<int32_t>& remaining, const std::vector<EmitRate>& rate,
                                         float beta) {
    std::vector<float> w(remaining.size());
    float longest = 0.0f;
    for (size_t b = 0; b < w.size(); ++b) {
        w[b] = static_cast<float>(std::max<int32_t>(0, remaining[b])) / std::max(1.0f, rate[b].value);
        longest = std::max(longest, w[b]);
    }
    for (float& f : w) f = longest > 0.0f ? std::exp(beta * (f / longest - 1.0f)) : 1.0f;
    return w;
}

struct Config {
    bool      enabled        = false;     // DS41_PROFILED_BUDGET (default off; enabled by DS41_CONC_UNIFY=1)
    bool      sweep          = false;     // DS41_PROFILED_BUDGET_SWEEP (calibration only: cycles Q and logs step times)
    int       max_batch          = kMaxBatch; // DS41_PROFILED_BUDGET_MAX_C (default 16; 64 under DS41_CONC_UNIFY=1)
    int       max_rows           = kMaxRows;  // DS41_PROFILED_BUDGET_MAX_M (default 64; 192 under DS41_CONC_UNIFY=1; independent of CertINT8)
    bool      table_rejected     = false;
    bool      has_explicit_table = false;     // true iff DS41_PROFILED_BUDGET_TABLE was explicitly set and parsed
    float     finish_weight      = 0.0f;      // DS41_BUDGET_FINISH_WEIGHT (0..3; default 1.5 at three ranks, else 0 = off)
    CostTable cost{};

    // The M192 mask is the one the kernels use, read once per process (ds41_decode_m192_fast.hpp).
    static Config from_env(unsigned m192_mask = ds41::m192_fast::mask(), const tp3_cost::Scale& scale = {},
                           int world = 4) noexcept {
        Config c;
        const auto cu = ds41::conc_unify::EffectiveConfig::from_env();
        c.enabled   = cu.profiled_budget_enabled;
        c.sweep     = cu.profiled_budget_sweep;
        c.max_batch = cu.profiled_budget_max_c;
        c.max_rows  = cu.profiled_budget_max_m;
        c.cost.wide = (m192_mask & ds41::m192_fast::kCostKnots) != 0u;
        c.cost.scale(scale);
        c.finish_weight = finish_weight_from_env(world);
        if (const char* v = std::getenv("DS41_PROFILED_BUDGET_TABLE"); v && *v) {
            const bool parsed = c.cost.parse(v);
            c.table_rejected     = !parsed;
            c.has_explicit_table = parsed;
        }
        return c;
    }

    // Widen concurrency and row caps ONLY when effective_max_active > 64 (e.g. DS41_MAX_SLOTS > 64
    // without an explicit <= 64 DS41_MAX_ACTIVE_REQUESTS cap). Respects explicit lower
    // DS41_PROFILED_BUDGET_MAX_C / DS41_PROFILED_BUDGET_MAX_M overrides, clamped >= eff_c.
    // Strict no-op at default <= 64 so shipped behavior and digests stay bit-identical.
    void widen_for_active_reqs(uint32_t effective_max_active, int decode_max_m) noexcept {
        if (effective_max_active <= static_cast<uint32_t>(kMaxActiveRequests)) return;
        const int eff_c = std::min(static_cast<int>(effective_max_active), kWideMaxBatch);
        if (max_batch >= kExtMaxBatch) {
            max_batch = std::max(max_batch, eff_c);
        }
        const int target_m = (max_rows >= kExtMaxRows) ? std::max(max_rows, decode_max_m) : max_rows;
        const int eff_m = std::clamp(target_m, eff_c, kWideMaxRows);
        max_rows = eff_m;
        cost.allow_wide_rows = (max_rows > kExtMaxRows);
    }

    uint64_t table_digest() const noexcept {
        CostTable def{};
        def.allow_wide_rows = cost.allow_wide_rows;
        if (!has_explicit_table && cost.equals(def)) return 0ULL;
        uint64_t h = cost.digest();
        if (has_explicit_table) {
            // Mix an explicit-table tag so setting DS41_PROFILED_BUDGET_TABLE to default values
            // (which disables live offload RowCost) cannot collide with unset in startup agreement.
            h ^= 0x45ULL;
            h *= 1099511628211ULL;
        }
        return h ? h : 0x504254424C303032ULL;
    }

    bool applies(int active) const noexcept { return enabled && active >= kMinBatch && active <= max_batch; }
};

// P(draft at `depth` is accepted | its prefix was accepted), from the shortlist posterior `pi`, the
// DSpark confidence head `conf` (< 0: absent) and the request temperature. Logistic blend, fitted on
// 324,303 verified rows (C=1 and C=8). Out of fold it beats both inputs; alone, `pi` is overconfident
// at T=0.6-0.7 (predicted 0.82, accepted 0.73).
inline float accept_probability(float pi, float conf, float temperature, int depth) noexcept {
    const bool has_pi   = std::isfinite(pi) && pi >= 0.0f;
    const bool has_conf = std::isfinite(conf) && conf >= 0.0f;
    if (!has_pi && !has_conf) return 0.0f;
    if (!has_pi) return std::min(conf, 1.0f);
    if (!has_conf) return std::min(pi, 1.0f);
    struct W { float bias, pi, conf, first; };
    constexpr W kGreedy{-0.409f, 0.518f, 0.544f, 0.180f};
    constexpr W kMid{-0.606f, 0.572f, 0.458f, -0.155f};
    constexpr W kHigh{-0.256f, 0.760f, 0.416f, -0.065f};
    const W& w = temperature <= 0.0f ? kGreedy : (temperature < 0.85f ? kMid : kHigh);
    const auto logit = [](float p) noexcept {
        const float q = std::max(1e-4f, std::min(p, 1.0f - 1e-4f));
        return std::log(q / (1.0f - q));
    };
    const float x = w.bias + w.pi * logit(pi) + w.conf * logit(conf) + (depth == 0 ? w.first : 0.0f);
    return 1.0f / (1.0f + std::exp(-x));
}

// Per-request, strictly-causal, right-censored online logit-bias calibrator for greedy (T <= 0)
// multi-request survival prediction, split by depth bucket (d == 0 vs d >= 1).
// Corrects static kGreedy d >= 1 under-prediction on high-accept greedy streams (e.g. code / JSON)
// without perturbing T > 0 or over-allocating on hard greedy prose where E[y - q] == 0.
struct DepthCalibrator {
    static constexpr float kLearnRate = 0.15f;
    static constexpr float kPriorReg  = 0.015f;
    static constexpr float kMaxDelta  = 0.75f;

    std::array<float, 2>    delta = {0.0f, 0.0f}; // [0]: depth == 0, [1]: depth >= 1
    std::array<uint32_t, 2> obs   = {0u, 0u};

    void reset() noexcept {
        delta = {0.0f, 0.0f};
        obs   = {0u, 0u};
    }

    float apply(float q_raw, int depth) const noexcept {
        if (!std::isfinite(q_raw)) return 0.0f;
        const float q = std::clamp(q_raw, 0.0f, 1.0f);
        const size_t b = (depth <= 0) ? 0u : 1u;
        const float d = delta[b];
        if (d == 0.0f || q <= 1e-4f || q >= 1.0f - 1e-4f) return q;
        const float logit_q = std::log(q / (1.0f - q));
        return 1.0f / (1.0f + std::exp(-(logit_q + d)));
    }

    // Right-censored logistic-gradient update over actually verified neural drafts:
    //   - j < accepted: observed y = 1
    //   - j == accepted (ONLY when accepted < verified && !ended_on_draft): observed y = 0
    //   - j > accepted or >= verified: censored (never penalized)
    void observe(const float* q_pred, int pred_n, int verified, int accepted, bool ended_on_draft) noexcept {
        if (!q_pred || pred_n <= 0 || verified <= 0) return;
        const int v = std::min(pred_n, verified);
        const int a = std::clamp(accepted, 0, v);
        const int end_j = (a < v && !ended_on_draft) ? (a + 1) : a;
        for (int j = 0; j < end_j; ++j) {
            const float raw = q_pred[j];
            if (!std::isfinite(raw)) continue;
            const float q = std::clamp(raw, 1e-4f, 1.0f - 1e-4f);
            const float y = (j < a) ? 1.0f : 0.0f;
            const size_t b = (j == 0) ? 0u : 1u;
            const float next = delta[b] + kLearnRate * (y - q) - kPriorReg * delta[b];
            delta[b] = std::clamp(next, -kMaxDelta, kMaxDelta);
            if (obs[b] < UINT32_MAX) ++obs[b];
        }
    }
};

// Temperature-safe wrapper around accept_probability(): applies the per-request DepthCalibrator
// strictly for greedy requests (temperature <= 0), leaving T > 0 bit-identical to accept_probability().
inline float calibrated_accept_probability(
    float pi,
    float conf,
    float temperature,
    int depth,
    const DepthCalibrator* greedy_cal
) noexcept {
    const float q = accept_probability(pi, conf, temperature, depth);
    if (temperature <= 0.0f && greedy_cal != nullptr) {
        return greedy_cal->apply(q, depth);
    }
    return q;
}

// P(the second candidate is right | the first is wrong, all drafts before are right), from its share of what the first
// one leaves, the confidence and the temperature. The share alone compares only the few candidates of the drafter and
// promises too much: on prose at temperature 0.7 it says 0.47 where 0.31 are right. Logistic fit for temperatures of 0.5
// to 1.2, beyond them as at the nearest end: tools/fit_draft_sibling.py.
inline double sibling_probability(double share, double conf, double temperature) noexcept {
    constexpr double kSibling[4]{-0.473, 0.745, 0.307, -0.636};
    const auto logit = [](double p) noexcept {
        const double q = std::clamp(p, 1e-4, 1.0 - 1e-4);
        return std::log(q / (1.0 - q));
    };
    const double x = kSibling[0] + kSibling[1] * logit(share) + kSibling[2] * logit(conf) +
                     kSibling[3] * (1.0 / std::clamp(temperature, 0.5, 1.2) - 1.0);
    return 1.0 / (1.0 + std::exp(-x));
}

// The same estimate for the draft tree of one sampled request: p1 becomes accept_probability(), and the two runner-ups
// keep their shares of what p1 leaves. In place; a draft without a usable input stays as it is. So do the drafts behind
// the drafter's block: the fit has none of them, and there it is too sure of itself (seventh draft: 0.94, right 0.72).
// `fit_sibling` (DS41_SAMPLED_SIBLING): p2 becomes sibling_probability() of that rest, p3 keeps its ratio to p2.
// This is the last step before the planner. A change to the drafter's scores comes before p1 to p3 exist, so the numbers
// of both fits belong to those scores and have to be fitted again with it.
inline void blend_tree_probs(int k, float temperature, const float* conf, double* p1, double* p2, double* p3,
                             bool fit_sibling = false) noexcept {
    if (!conf || !p1) return;
    for (int j = 0; j < std::min(k, kDsparkBlockSize); ++j) {
        const double p = p1[j];
        if (!std::isfinite(p) || p < 0.0 || !std::isfinite(conf[j]) || conf[j] < 0.0f) continue;
        const double q    = accept_probability(static_cast<float>(p), conf[j], temperature, j);
        const double left = 1.0 - q;
        const double part = left / std::max(1e-6, 1.0 - p);
        double       s    = p2 ? std::min(left, std::max(0.0, p2[j]) * part) : 0.0;
        double       t    = p3 ? std::max(0.0, p3[j]) * part : 0.0;
        if (fit_sibling && s > 0.0) {
            const double fitted = left * sibling_probability(s / left, conf[j], temperature);
            t = fitted * (t / s);
            s = fitted;
        }
        if (p2) p2[j] = s;
        if (p3) p3[j] = std::min(left - s, t);
        p1[j] = q;
    }
}

struct Plan {
    std::vector<int> drafts;       // rows to verify per request, beyond its root
    int   rows     = 0;            // Q
    float expected = 0.0f;         // expected committed tokens, each times its request's weight if there are any
    float step_ms  = 0.0f;         // table cost of Q
};

inline float c16_cliff_surcharge_ms(const CostTable& cost, int rows) noexcept {
    return cost.c16_cliff_delta_ms(rows);
}

template <typename OtherCost>
inline float c16_cliff_surcharge_ms(const OtherCost&, int) noexcept {
    return 0.0f;
}

// `survival[b][d]`: probability that drafts 0..d of request b are all accepted. Values are clamped to
// be non-increasing in d, so the d-th row of a request is never taken before its (d-1)-th.
// `epoch` rotates ties between requests. `sweep` ignores the objective and cycles through the sizes.
// `weight`: one positive value per request (finish_weights), or null to count every token the same.
// `Cost`: CostTable, or with a part of the experts on NVMe tp2::RowCost.
// `enable_c16_intermediate`: when true on steady-state TP4 B=16 (!sweep), also evaluates
// `kC16IntermediateBuckets` ({44,52,60,72,88,104,112,120}) with exact 48->49 / 64->65 / 96->97
// cliff pricing while preserving the greedy survival merge order verbatim.
template <typename Cost>
inline Plan plan(const std::vector<std::vector<float>>& survival, int max_depth, int row_cap,
                 float mean_ctx, uint64_t epoch, const Cost& cost, bool sweep = false,
                 const std::vector<float>* weight = nullptr, int max_verify_rows = kExtMaxRows,
                 bool enable_c16_intermediate = false) {
    const int B = static_cast<int>(survival.size());
    Plan best;
    best.drafts.assign(static_cast<size_t>(B), 0);
    if (B <= 0) return best;

    int available = B;
    int drafting  = 0;
    for (const auto& s : survival) {
        const int n = std::min(static_cast<int>(s.size()), std::max(0, max_depth));
        available += n;
        drafting  += n > 0;
    }
    const int hard_cap = std::clamp(max_verify_rows, kExtMaxRows, kWideMaxRows);
    const int cap   = std::max(B, std::min({available, row_cap, hard_cap}));
    const int first = static_cast<int>(epoch % static_cast<uint64_t>(B));
    const bool c16_opt = enable_c16_intermediate && (B == kMaxBatch) && !sweep;

    double expected = B;
    if (weight) {
        expected = 0.0;
        for (const float w : *weight) expected += w;
    }
    best.rows     = B;
    best.expected = static_cast<float>(expected);
    best.step_ms  = cost.step_ms(B, B, drafting, mean_ctx) + (c16_opt ? c16_cliff_surcharge_ms(cost, B) : 0.0f);
    int target = 0;
    if (sweep) {
        int sweep_buckets[kWideMaxRows + 1];
        int n_sweep = 0;
        for (int r = B; r <= cap; ++r) {
            if (r == B || feasible_rows_ext(r, cap)) {
                sweep_buckets[n_sweep++] = r;
            }
        }
        target = (n_sweep > 0) ? sweep_buckets[epoch % static_cast<uint64_t>(n_sweep)] : B;
    }

    std::vector<int>   cur(static_cast<size_t>(B), 0);
    std::vector<float> prev(static_cast<size_t>(B), 1.0f);
    for (int rows = B + 1; rows <= cap; ++rows) {
        int   win       = -1;
        float win_p     = 0.0f;
        float win_value = 0.0f; // win_p times the request's weight
        for (int i = 0; i < B; ++i) {
            const size_t b = static_cast<size_t>((i + first) % B);
            const int    d = cur[b];
            if (d >= max_depth || d >= static_cast<int>(survival[b].size())) continue;
            const float raw = survival[b][static_cast<size_t>(d)];
            const float p   = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev[b])) : 0.0f;
            const float value = weight ? (*weight)[b] * p : p;
            if (win < 0 || value > win_value || (value == win_value && d < cur[static_cast<size_t>(win)])) {
                win       = static_cast<int>(b);
                win_p     = p;
                win_value = value;
            }
        }
        if (win < 0 || (win_value <= 0.0f && !sweep)) break;
        ++cur[static_cast<size_t>(win)];
        prev[static_cast<size_t>(win)] = win_p;
        expected += win_value;
        const bool row_feasible =
            feasible_rows_ext(rows, cap) || (c16_opt && is_c16_intermediate_bucket(rows, cap));
        if (sweep) {
            if (rows > target) break;
            if (!feasible_rows_ext(rows, cap)) continue;
        } else if (!row_feasible) {
            continue;
        }
        const float ms =
            cost.step_ms(rows, B, drafting, mean_ctx) + (c16_opt ? c16_cliff_surcharge_ms(cost, rows) : 0.0f);
        if (sweep || expected * best.step_ms > static_cast<double>(best.expected) * ms) {
            best.drafts   = cur;
            best.rows     = rows;
            best.expected = static_cast<float>(expected);
            best.step_ms  = ms;
        }
    }
    return best;
}

// DS41_PROFILED_BUDGET_SWEEP=1: logs the wall time between consecutive decisions, which is one whole
// step of the earlier one. Steps interrupted by a prefill show up as outliers; use medians.
struct SweepLog {
    std::chrono::steady_clock::time_point t0{};
    int   conc = 0, rows = 0, drafting = 0;
    float ctx  = 0.0f;

    void next(int c, int m, int d, float mean_ctx) noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (conc > 0 && conc == c) {
            std::fprintf(stderr, "[ds41_budget] C=%d M=%d drafting=%d ctx=%.0f step_ms=%.3f\n", conc, rows, drafting,
                         static_cast<double>(ctx), std::chrono::duration<double, std::milli>(now - t0).count());
        }
        t0 = now; conc = c; rows = m; drafting = d; ctx = mean_ctx;
    }
};

} // namespace ds41::profiled_budget
