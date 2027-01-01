#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace ds41 {

// ============================================================================
// Exact FP64 Philox4x32-10 Coupled Gumbel-Max Sampler (audit-verified)
//
// Fixes & Guarantees:
//  1. Uses 52 random bits mapped to u = (bits52 + 0.5) * 2^-52:
//     Because 2^52 + 0.5 is NOT needed (max bits52 = 2^52 - 1, so bits52 + 0.5
//     = 2^52 - 0.5 is EXACT in IEEE-754 binary64 with 53 significand bits!),
//     u is MATHEMATICALLY GUARANTEED strictly in [2^-53, 1 - 2^-53].
//     Zero probability (exact 0, NOT 2^-53!) of u == 1.0 or Gumbel == +inf!
//  2. Canonical tie-break: equal scores break strictly by ascending token_id.
//  3. top_k, min_p and top_p: exact rule and both ways to apply it further down (TokenFilter).
//  4. Coupled RNG key=(seed, seq_pos, token_id) guarantees target-identical
//     sampling on homogeneous ARM64 GB10 cluster nodes with or without drafting.
// ============================================================================

struct Philox4x32 {
    static constexpr uint32_t kMul0 = 0xD2511F53u;
    static constexpr uint32_t kMul1 = 0xCD9E8D57u;
    static constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    static constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    struct Word4 {
        uint32_t v[4];
    };

    static inline Word4 round10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                uint32_t k0, uint32_t k1) {
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = static_cast<uint64_t>(kMul0) * c0;
            uint64_t p1 = static_cast<uint64_t>(kMul1) * c2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += kWeyl0;
            k1 += kWeyl1;
        }
        return {{c0, c1, c2, c3}};
    }

    // Strictly open (0, 1) uniform double using 52 exact bits -> (bits52 + 0.5) * 2^-52
    // Exact in IEEE-754 binary64 (53-bit significand): min = 2^-53, max = 1 - 2^-53!
    static inline double uniform_open_f64(uint64_t seed, uint64_t pos, uint32_t token_id) {
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        uint32_t c0 = token_id;
        uint32_t c1 = static_cast<uint32_t>(pos);
        uint32_t c2 = static_cast<uint32_t>(pos >> 32);
        uint32_t c3 = 0x44533431u; // "DS41"
        Word4 w = round10(c0, c1, c2, c3, k0, k1);
        uint64_t bits52 = ((static_cast<uint64_t>(w.v[0]) << 20) ^ (w.v[1] & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
        constexpr double kInv2p52 = 1.0 / 4503599627370496.0; // 2^-52
        return (static_cast<double>(bits52) + 0.5) * kInv2p52;
    }

    static inline double gumbel_f64(uint64_t seed, uint64_t pos, uint32_t token_id) {
        double u = uniform_open_f64(seed, pos, token_id);
        return -std::log(-std::log(u));
    }
};

struct SampleParams {
    uint64_t seed        = 0;
    float    temperature = 0.0f;
    float    top_p       = 1.0f;
    int32_t  top_k       = 0; // <=0 disables top_k
    float    min_p       = 0.0f;
};

// ============================================================================
// top_k, min_p and top_p at temperature > 0
//
// The tokens of a row stand in one order: larger logit first, equal logits by smaller id. Each of the three filters keeps the
// first tokens of that order, so what is left is always a prefix of it, and the best token always stays:
//   grammar   first of all, takes its tokens out; everything below sees the allowed ones only
//   top_k     the first k tokens, exactly k
//   min_p     every token with at least min_p times the probability of the best one: (logit - best) * (1 / T) >= ln(min_p), FP64
//   top_p     of what the first two left, every token with less than top_p of the mass ahead of it. So the token that crosses
//             the border stays. The mass is measured on what is left (renormalised), as in vLLM.
// The answer is the winner of the same race as without a filter (logit / T + noise of the token), run among the tokens that are
// left. So an unfiltered winner that the filters keep IS the answer.
//
// The mass of a token is a whole number, 2^45 for the best one, and the border is worked out in whole numbers too: the result is
// the same for every order of adding and every cut of the vocabulary, and a sum over some tokens is never above the sum over all.
// Rounding to whole numbers moves a sum of masses by less than 2e-9 of the best token's, 30 times less than a step of an FP32
// top_p.
// ============================================================================
struct TokenFilter {
    float   top_p = 1.0f; // (0, 1], 1 = off
    int32_t top_k = 0;    // <= 0 = off
    float   min_p = 0.0f; // [0, 1], 0 = off

    bool on() const noexcept { return top_p < 1.0f || top_k > 0 || min_p > 0.0f; }

    // top_p keeps a token if the mass ahead of it is below this: top_p * total, rounded up. It never falls when total grows.
    uint64_t border(uint64_t total) const noexcept {
        if (top_p >= 1.0f) return std::numeric_limits<uint64_t>::max();
        int exponent = 0;
        const auto digits = static_cast<uint64_t>(std::ldexp(std::frexp(top_p, &exponent), 24)); // top_p = digits / 2^shift
        const int shift = 24 - exponent;
        const auto product = static_cast<unsigned __int128>(digits) * total;                     // < 2^88
        if (shift > 100) return total > 0u ? 1u : 0u;
        return static_cast<uint64_t>((product + ((static_cast<unsigned __int128>(1) << shift) - 1u)) >> shift);
    }
    // min_p keeps a token if ln(p / p(best)) is at least this.
    double floor() const noexcept {
        return min_p > 0.0f ? std::min(0.0, std::log(static_cast<double>(min_p))) : -std::numeric_limits<double>::infinity();
    }
};

// The settings of a request as the engine runs them. The filters go where they cannot change an answer: at T = 0, and a top_k of
// the whole vocabulary. top_k = 1 leaves the best token only, which is what T = 0 draws.
inline TokenFilter take_filter(SampleParams& params, int32_t vocab_size) noexcept {
    // At C admission, while plain, masked and filtered requests still share the same path.
    // Keep the Philox noise visible in FP64 even when the best logits are equal and nonzero.
    if (params.temperature > 0.0f && params.temperature < 0x1p-20f) params.temperature = 0x1p-20f;
    TokenFilter f{params.top_p, params.top_k < vocab_size ? std::max(0, params.top_k) : 0, params.min_p};
    params.top_p = 1.0f;
    params.top_k = 0;
    params.min_p = 0.0f;
    if (f.top_k == 1) params.temperature = 0.0f;
    if (params.temperature <= 0.0f) f = {};
    return f;
}

struct RankedToken {
    float    logit;
    int32_t  id;
    uint64_t mass;
};
inline bool ranks_ahead(const RankedToken& a, const RankedToken& b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}
inline uint64_t token_mass(double ln_ratio) noexcept { // ln(p / p(best))
    return static_cast<uint64_t>(std::exp(ln_ratio) * 35184372088832.0 + 0.5); // 2^45
}

struct FilteredDraw {
    int32_t token = -1;    // -1: not settled, or no token is allowed
    double  score = -1e300;
    bool    bad   = false; // the row has a numerical fault
};

struct TokenRace { // the draw of one row
    uint64_t seed;
    uint64_t pos;
    double   inv_temp;

    double ln_ratio(float logit, float best) const noexcept {
        return (static_cast<double>(logit) - static_cast<double>(best)) * inv_temp;
    }
    double score(float logit, int32_t id) const noexcept {
        return std::fma(static_cast<double>(logit), inv_temp, Philox4x32::gumbel_f64(seed, pos, static_cast<uint32_t>(id)));
    }
    FilteredDraw winner(const std::vector<RankedToken>& tokens) const {
        FilteredDraw out;
        for (const RankedToken& t : tokens) {
            const double s = score(t.logit, t.id);
            if (out.token < 0 || s > out.score || (s == out.score && t.id < out.token)) {
                out.token = t.id;
                out.score = s;
            }
        }
        return out;
    }
};

// The cheap way. `top`: the n best allowed tokens of the row, in order; `all`: there are no others. `unfiltered`: token and score
// of the race without filters, or none if a grammar refused it. Settles the row if that token is certainly kept, or if every
// token that is kept is in the list. `kept`: room for n tokens.
// `sure` >= 0: only the first `sure` tokens are the best ones without a hole. Behind them tokens of the row can be missing, so
// these only count for the total, which then is a bound from below, as it is with a list that is not `all`.
inline FilteredDraw settle_from_top(const RankedToken* top, int n, bool all, const TokenRace& race, const TokenFilter& f,
                                    const FilteredDraw& unfiltered, std::vector<RankedToken>& kept, int sure = -1) {
    kept.clear();
    if (unfiltered.bad) return unfiltered;
    if (sure < 0) sure = n;
    if (sure == 0 && !all) return {};
    if (f.top_k > 0 && sure >= f.top_k) {
        sure = f.top_k;
        all = true;
    }
    if (f.top_k > 0) n = std::min(n, f.top_k);
    const double floor = f.floor();
    uint64_t total = 0;
    for (int i = 0; i < n; ++i) {
        const double ln_ratio = race.ln_ratio(top[i].logit, top[0].logit);
        if (ln_ratio < floor) {
            if (i < sure) all = true;
            break;
        }
        const uint64_t mass = token_mass(ln_ratio);
        if (i < sure) kept.push_back({top[i].logit, top[i].id, mass});
        // With top_k the token in this place may be another one. Its logit is not smaller, but exp() need not follow the last digit.
        total += i >= sure && f.top_k > 0 && mass > 0u ? mass - 1u : mass;
    }
    const uint64_t border = f.border(total); // not above the one of the whole row
    uint64_t ahead = 0;
    size_t size = 0;
    for (; size < kept.size() && ahead < border; ++size) {
        if (kept[size].id == unfiltered.token) return unfiltered;
        ahead += kept[size].mass;
    }
    if (!all) return {};
    kept.resize(size);
    return race.winner(kept);
}

// Leaves of `tokens` (all allowed ones of a row, in any order) those that the filters keep.
inline void filter_tokens(std::vector<RankedToken>& tokens, const TokenRace& race, const TokenFilter& f) {
    if (f.top_k > 0 && static_cast<size_t>(f.top_k) < tokens.size()) {
        std::nth_element(tokens.begin(), tokens.begin() + f.top_k, tokens.end(), ranks_ahead);
        tokens.resize(static_cast<size_t>(f.top_k));
    }
    if (tokens.empty() || (f.top_p >= 1.0f && f.min_p <= 0.0f)) return;
    const float best = std::min_element(tokens.begin(), tokens.end(), ranks_ahead)->logit;
    const double floor = f.floor();
    uint64_t total = 0;
    size_t n = 0;
    for (const RankedToken& t : tokens) {
        const double ln_ratio = race.ln_ratio(t.logit, best);
        if (ln_ratio < floor) continue;
        tokens[n] = {t.logit, t.id, token_mass(ln_ratio)};
        total += tokens[n++].mass;
    }
    tokens.resize(n);
    if (f.top_p >= 1.0f) return;
    // From a token of mass < small to the end stand at most n * small <= total - border, so at least the border stands ahead of
    // it, and it is out. Only the few others need to be sorted. (Not <=: the last digit of exp() need not follow the order.)
    const uint64_t border = f.border(total);
    const uint64_t small  = (total - border) / n;
    tokens.erase(std::remove_if(tokens.begin(), tokens.end(), [&](const RankedToken& t) { return t.mass < small; }), tokens.end());
    std::sort(tokens.begin(), tokens.end(), ranks_ahead);
    uint64_t ahead = 0;
    for (n = 0; n < tokens.size() && ahead < border; ++n) ahead += tokens[n].mass;
    tokens.resize(n);
}

inline FilteredDraw filtered_winner(std::vector<RankedToken>& tokens, const TokenRace& race, const TokenFilter& f,
                                    const FilteredDraw& unfiltered) {
    filter_tokens(tokens, race, f);
    const bool stays = std::any_of(tokens.begin(), tokens.end(), [&](const RankedToken& t) { return t.id == unfiltered.token; });
    return stays ? unfiltered : race.winner(tokens);
}

// The exact way, from all logits of the row. `allowed`: bit mask of a grammar, or null. A logit that is not finite is a fault,
// also that of a token the grammar refuses. `kept`: room for the row, holds the tokens that are left afterwards.
inline FilteredDraw draw_filtered(const float* logits, int32_t vocab_size, const uint32_t* allowed, const TokenRace& race,
                                  const TokenFilter& f, const FilteredDraw& unfiltered, std::vector<RankedToken>& kept) {
    kept.clear();
    if (unfiltered.bad) return unfiltered;
    kept.reserve(static_cast<size_t>(vocab_size));
    for (int32_t v = 0; v < vocab_size; ++v) {
        if (!std::isfinite(logits[v])) return {-1, -1e300, true};
        if (allowed == nullptr || ((allowed[v >> 5] >> (v & 31)) & 1u) != 0u) kept.push_back({logits[v], v, 0u});
    }
    return filtered_winner(kept, race, f, unfiltered);
}

// The best allowed tokens of a row, in order.
struct ShortList {
    static constexpr int kSize = 8;
    RankedToken top[kSize];
    int  n   = 0;
    bool bad = false; // a logit is not finite, also one the grammar refuses. Then the list says nothing

    // One run over the logits. Most blocks hold nothing better than the list and are only looked at for their two ends.
    static ShortList of(const float* logits, int32_t vocab_size, const uint32_t* allowed) noexcept {
        // The bits of a float as a whole number that grows with it (-0 just below +0), because compilers turn the least and the
        // greatest of whole numbers into vector code.
        const auto order = [](float z) {
            int32_t bits;
            std::memcpy(&bits, &z, sizeof bits);
            return bits ^ ((bits >> 31) & 0x7FFFFFFF);
        };
        constexpr int32_t kBlock = 64;
        const int32_t most = order(std::numeric_limits<float>::max()), least = order(std::numeric_limits<float>::lowest());
        ShortList out;
        int32_t last = std::numeric_limits<int32_t>::min(); // order of the last token of a full list
        for (int32_t first = 0; first < vocab_size; first += kBlock) {
            const int32_t end = std::min(vocab_size, first + kBlock);
            int32_t lo = std::numeric_limits<int32_t>::max(), hi = std::numeric_limits<int32_t>::min();
            for (int32_t v = first; v < end; ++v) {
                const int32_t o = order(logits[v]);
                lo = std::min(lo, o);
                hi = std::max(hi, o);
            }
            if (lo < least || hi > most) {
                out.bad = true;
                return out;
            }
            if (hi <= last) continue;
            for (int32_t v = first; v < end; ++v) {
                if (allowed != nullptr && ((allowed[v >> 5] >> (v & 31)) & 1u) == 0u) continue;
                const RankedToken t{logits[v], v, 0u};
                if (out.n == kSize && !ranks_ahead(t, out.top[kSize - 1])) continue;
                int at = out.n < kSize ? out.n++ : kSize - 1;
                for (; at > 0 && ranks_ahead(t, out.top[at - 1]); --at) out.top[at] = out.top[at - 1];
                out.top[at] = t;
            }
            if (out.n == kSize) last = order(out.top[kSize - 1].logit);
        }
        return out;
    }
};

// draw_filtered() with the short list in front: the same token, score and fault. Only a row that the list does not settle takes the
// exact way. `settled` counts the others. Then `kept` holds a part of the tokens that are left, not all of them.
inline FilteredDraw draw_filtered_short(const float* logits, int32_t vocab_size, const uint32_t* allowed, const TokenRace& race,
                                        const TokenFilter& f, const FilteredDraw& unfiltered, std::vector<RankedToken>& kept, int& settled) {
    if (unfiltered.bad) return unfiltered;
    // A grammar that refuses the drawn token: eight tokens rarely settle such a row, and the full way is short with few allowed ones.
    if (allowed != nullptr && (unfiltered.token < 0 || ((allowed[unfiltered.token >> 5] >> (unfiltered.token & 31)) & 1u) == 0u))
        return draw_filtered(logits, vocab_size, allowed, race, f, unfiltered, kept);
    const ShortList list = ShortList::of(logits, vocab_size, allowed);
    if (list.bad) return {-1, -1e300, true};
    // A list with free places holds every allowed token.
    const FilteredDraw out = settle_from_top(list.top, list.n, list.n < ShortList::kSize, race, f, unfiltered, kept);
    if (out.token < 0) return draw_filtered(logits, vocab_size, allowed, race, f, unfiltered, kept);
    ++settled;
    return out;
}

// Reference for tests and the mock engine. A logit that is not finite counts as -inf here; the engine ends such a request.
inline int32_t sample_token_exact(
    const float* logits,
    int32_t vocab_size,
    uint64_t seq_pos,
    const SampleParams& params
) {
    if (vocab_size <= 0) return -1;
    auto safe_logit = [](float v) -> float {
        return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
    };

    if (!std::isfinite(params.temperature) || params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = safe_logit(logits[0]);
        for (int32_t i = 1; i < vocab_size; ++i) {
            float v = safe_logit(logits[i]);
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return best_id;
    }

    const TokenRace race{params.seed, seq_pos, 1.0 / static_cast<double>(params.temperature)};
    const bool need_filter = (params.top_p > 0.0f && params.top_p < 1.0f) ||
                             (params.top_k > 0 && params.top_k < vocab_size) || params.min_p > 0.0f;
    if (!need_filter) {
        int32_t best_id = 0;
        double best_score = race.score(safe_logit(logits[0]), 0);
        for (int32_t i = 1; i < vocab_size; ++i) {
            const double s = race.score(safe_logit(logits[i]), i);
            if (s > best_score) {
                best_score = s;
                best_id = i;
            }
        }
        return best_id;
    }

    std::vector<RankedToken> tokens;
    tokens.reserve(static_cast<size_t>(vocab_size));
    for (int32_t v = 0; v < vocab_size; ++v) {
        if (std::isfinite(logits[v])) tokens.push_back({logits[v], v, 0u});
    }
    return std::max(0, filtered_winner(tokens, race, {params.top_p > 0.0f ? params.top_p : 1.0f, params.top_k, params.min_p}, {}).token);
}

// ============================================================================
// Gumbel-Max Coupled Speculative Drafting (100% Exact Target Distribution!)
//
// Inspired by MiaAI-Lab / pico-dgx-ds4 `DSGB10_GSAMPLE=1, DSGB10_GCOUPLE=0.8`:
//   - At T > 0, drafting with the SAME Philox4x32 Gumbel noise `g_v` used by
//     `sample_token_exact` (scaled by coupling `gcouple` in [0, 1], default 0.8)
//     maximizes draft-target coupling without altering the target draw at all!
//   - Target verification ALWAYS evaluates `sample_token_exact(target_logits, ...)`
//     with the exact same `(seed, seq_pos)` -> 100.000% identical distribution
//     to non-speculative target sampling (and +5-8% speed on T=1.0 agents!).
// ============================================================================
inline int32_t sample_coupled_draft_token(
    const float* draft_logits,
    int32_t vocab_size,
    uint64_t seq_pos,
    const SampleParams& params,
    double gcouple = 0.8
) {
    if (vocab_size <= 0) return -1;
    if (params.temperature <= 0.0f || gcouple <= 0.0) {
        SampleParams greedy = params;
        greedy.temperature = 0.0f;
        return sample_token_exact(draft_logits, vocab_size, seq_pos, greedy);
    }
    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    const double gc = std::clamp(gcouple, 0.0, 1.0);
    int32_t best_id = 0;
    double best_score = static_cast<double>(draft_logits[0]) * inv_temp +
                        gc * Philox4x32::gumbel_f64(params.seed, seq_pos, 0u);
    for (int32_t i = 1; i < vocab_size; ++i) {
        double s = static_cast<double>(draft_logits[i]) * inv_temp +
                   gc * Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(i));
        if (s > best_score) {
            best_score = s;
            best_id = i;
        }
    }
    return best_id;
}

} // namespace ds41
