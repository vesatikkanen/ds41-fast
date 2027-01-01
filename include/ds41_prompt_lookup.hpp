#pragma once
// ============================================================================
// include/ds41_prompt_lookup.hpp — Allocation-Free Per-Request Indexed PLD
//   (4-Gram Suffix Ring Index, 100% Lossless / TVD=0 / BINV=1 Safe)
//
// Design Invariants:
//   1. Fixed-memory (~640 KiB), zero hot-path heap allocations:
//        W = 65536 ring buffer (tokens + previous links)
//        H = 32768 open hash table (head pointers, newest-first chains)
//      Allocated once per admitted request via std::unique_ptr<PromptLookup>
//      and released on cancel, completion, or request destruction.
//   2. Absolute occurrence positions with kInvalidPos = UINT32_MAX sentinel:
//      expired entries (cand < window_lo + 3) are rejected BEFORE dereferencing
//      previous[] or tokens[].
//   3. Strictly committed history only: seeded from the request's prompt on
//      admission (including prefix cache adoption) and appended ONLY on real
//      committed tokens. Never indexes rejected drafts, discarded fork rows,
//      quarantined tokens, slot_history, or cross-request data.
//   4. Deterministic integer 4-gram hash, chain walk capped at 16 newest
//      entries within window W, skips self-matches and zero-continuation
//      matches, extends backward up to 64 tokens, selects longest match with
//      latest-occurrence tie-break, and copies up to min(cap, 8) existing
//      continuation tokens strictly before committed end (no extrapolation).
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ds41::pld {

struct PldResult {
    static constexpr int kMaxDraft = 8;

    int32_t  tokens[kMaxDraft]{};
    uint8_t  count     = 0u;
    uint8_t  match_len = 0u;
    uint32_t distance  = 0u;
};

struct PromptLookup {
    static constexpr uint32_t W            = 65536u;
    static constexpr uint32_t H            = 32768u;
    static constexpr uint32_t kMask        = W - 1u;
    static constexpr uint32_t kHashMask    = H - 1u;
    static constexpr uint32_t kInvalidPos  = UINT32_MAX;
    static constexpr uint32_t kGram        = 4u;
    static constexpr int      kMaxChainWalk = 16;
    static constexpr int      kMaxBackward  = 64;
    static constexpr int      kMaxDraft     = PldResult::kMaxDraft;

    static_assert((W & (W - 1u)) == 0u, "W must be a power of two");
    static_assert((H & (H - 1u)) == 0u, "H must be a power of two");

    int32_t  tokens[W];
    uint32_t previous[W];
    uint32_t head[H];
    uint32_t end;
    uint32_t phase_boundary_;

    PromptLookup() noexcept { reset(); }

    void reset() noexcept {
        end = 0u;
        phase_boundary_ = 0u;
        std::memset(head, 0xFF, sizeof(head)); // fills every uint32_t with kInvalidPos
    }

    // Mark the end of an external/prior-phase source region (prompt end, and again immediately
    // after `</think>` in the answer) so multi-slot wide copy can distinguish prompt->answer and
    // `<think>`->answer copies from same-phase cyclic self-copy loops.
    void mark_phase_boundary() noexcept { phase_boundary_ = end; }
    uint32_t phase_boundary() const noexcept { return phase_boundary_; }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        const uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                           static_cast<uint64_t>(static_cast<uint32_t>(b));
        const uint64_t y = (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32) |
                           static_cast<uint64_t>(static_cast<uint32_t>(d));
        uint64_t h = x ^ (y * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        return static_cast<uint32_t>(h) & kHashMask;
    }

    void append(int32_t token) noexcept {
        if (end >= kInvalidPos - 1u) return;
        const uint32_t pos = end;
        const uint32_t slot = pos & kMask;
        tokens[slot] = token;
        previous[slot] = kInvalidPos;
        end = pos + 1u;
        if (end >= kGram) {
            const uint32_t b = hash4(
                tokens[(pos - 3u) & kMask],
                tokens[(pos - 2u) & kMask],
                tokens[(pos - 1u) & kMask],
                token);
            previous[slot] = head[b];
            head[b] = pos;
        }
    }

    void append_batch(const int32_t* toks, size_t n) noexcept {
        if (!toks || n == 0u) return;
        if (n > static_cast<size_t>(W)) {
            const size_t skip = n - static_cast<size_t>(W);
            if (end > 0u) {
                const uint64_t adv = static_cast<uint64_t>(end) + static_cast<uint64_t>(skip);
                end = (adv < static_cast<uint64_t>(kInvalidPos - W - 1u))
                    ? static_cast<uint32_t>(adv)
                    : static_cast<uint32_t>(kInvalidPos - W - 1u);
                std::memset(head, 0xFF, sizeof(head));
            }
            toks += skip;
            n = static_cast<size_t>(W);
        }
        for (size_t i = 0u; i < n; ++i) {
            append(toks[i]);
        }
    }

    uint32_t size() const noexcept { return end; }

    // Zero-allocation suffix lookup against the current committed tail (ending at end - 1).
    PldResult propose(int cap) const noexcept {
        PldResult out{};
        if (cap <= 0 || end <= kGram) return out;
        const int eff_cap = (cap > kMaxDraft) ? kMaxDraft : cap;

        const uint32_t tail_end = end - 1u;
        const uint32_t window_lo = (end > W) ? (end - W) : 0u;
        const uint32_t min_cand = window_lo + (kGram - 1u);

        const int32_t t0 = tokens[tail_end & kMask];
        const int32_t t1 = tokens[(tail_end - 1u) & kMask];
        const int32_t t2 = tokens[(tail_end - 2u) & kMask];
        const int32_t t3 = tokens[(tail_end - 3u) & kMask];

        uint32_t cand = head[hash4(t3, t2, t1, t0)];
        uint32_t best_cand = kInvalidPos;
        int best_len = 0;
        int walked = 0;

        while (cand != kInvalidPos && walked < kMaxChainWalk) {
            // Reject expired or out-of-range entries BEFORE dereferencing previous[] or tokens[].
            if (cand >= end || cand < min_cand) break;
            const uint32_t next_cand = previous[cand & kMask];

            // Reject self-match and zero-continuation occurrences (cand + 1 >= end).
            if (cand >= tail_end) {
                if (next_cand >= cand) break;
                cand = next_cand;
                continue;
            }
            ++walked;

            if (tokens[cand & kMask] == t0 &&
                tokens[(cand - 1u) & kMask] == t1 &&
                tokens[(cand - 2u) & kMask] == t2 &&
                tokens[(cand - 3u) & kMask] == t3) {
                const uint32_t avail_back = cand - window_lo + 1u;
                const int max_back = (avail_back < static_cast<uint32_t>(kMaxBackward))
                    ? static_cast<int>(avail_back)
                    : kMaxBackward;
                int matched = static_cast<int>(kGram);
                while (matched < max_back) {
                    const uint32_t u = static_cast<uint32_t>(matched);
                    if (tokens[(cand - u) & kMask] != tokens[(tail_end - u) & kMask]) break;
                    ++matched;
                }
                // Chain is newest-first: strict '>' selects longest match with latest-occurrence tie-break.
                if (matched > best_len) {
                    best_len = matched;
                    best_cand = cand;
                    if (best_len >= kMaxBackward) break;
                }
            }

            if (next_cand >= cand) break;
            cand = next_cand;
        }

        if (best_cand == kInvalidPos) return out;

        const uint32_t cont_start = best_cand + 1u;
        const uint32_t avail = end - cont_start;
        const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(eff_cap), avail);
        for (uint32_t j = 0u; j < take; ++j) {
            out.tokens[j] = tokens[(cont_start + j) & kMask];
        }
        out.count     = static_cast<uint8_t>(take);
        out.match_len = static_cast<uint8_t>(best_len);
        out.distance  = tail_end - best_cand;
        return out;
    }

    // Zero-allocation compatibility lookup for an arbitrary query tail (e.g. post-DSpark SAM-tail).
    // Reads strictly committed tokens before `end`; never mutates index state.
    PldResult propose_for_tail(const int32_t* tail, size_t tail_len, int cap) const noexcept {
        PldResult out{};
        if (!tail || tail_len < static_cast<size_t>(kGram) || cap <= 0 || end <= kGram) {
            return out;
        }
        const int eff_cap = (cap > kMaxDraft) ? kMaxDraft : cap;
        const uint32_t last_valid_cand = end - 2u; // requires at least 1 continuation token (< end)
        const uint32_t window_lo = (end > W) ? (end - W) : 0u;
        const uint32_t min_cand = window_lo + (kGram - 1u);

        const int32_t t0 = tail[tail_len - 1u];
        const int32_t t1 = tail[tail_len - 2u];
        const int32_t t2 = tail[tail_len - 3u];
        const int32_t t3 = tail[tail_len - 4u];

        uint32_t cand = head[hash4(t3, t2, t1, t0)];
        uint32_t best_cand = kInvalidPos;
        int best_len = 0;
        int walked = 0;
        const int tail_cap = (tail_len < static_cast<size_t>(kMaxBackward))
            ? static_cast<int>(tail_len)
            : kMaxBackward;

        while (cand != kInvalidPos && walked < kMaxChainWalk) {
            if (cand >= end || cand < min_cand) break;
            const uint32_t next_cand = previous[cand & kMask];

            if (cand > last_valid_cand) {
                if (next_cand >= cand) break;
                cand = next_cand;
                continue;
            }
            ++walked;

            if (tokens[cand & kMask] == t0 &&
                tokens[(cand - 1u) & kMask] == t1 &&
                tokens[(cand - 2u) & kMask] == t2 &&
                tokens[(cand - 3u) & kMask] == t3) {
                const uint32_t avail_back = cand - window_lo + 1u;
                const int max_back = (avail_back < static_cast<uint32_t>(tail_cap))
                    ? static_cast<int>(avail_back)
                    : tail_cap;
                int matched = static_cast<int>(kGram);
                while (matched < max_back) {
                    const uint32_t u = static_cast<uint32_t>(matched);
                    if (tokens[(cand - u) & kMask] != tail[tail_len - 1u - u]) break;
                    ++matched;
                }
                if (matched > best_len) {
                    best_len = matched;
                    best_cand = cand;
                    if (best_len >= tail_cap) break;
                }
            }

            if (next_cand >= cand) break;
            cand = next_cand;
        }

        if (best_cand == kInvalidPos) return out;

        const uint32_t cont_start = best_cand + 1u;
        const uint32_t avail = end - cont_start;
        const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(eff_cap), avail);
        for (uint32_t j = 0u; j < take; ++j) {
            out.tokens[j] = tokens[(cont_start + j) & kMask];
        }
        out.count     = static_cast<uint8_t>(take);
        out.match_len = static_cast<uint8_t>(best_len);
        out.distance  = (end - 1u) - best_cand;
        return out;
    }

    // Read-only span metadata for long-copy lookup (K > 8, up to kMaxVerifyRows - 1).
    struct SpanMatch {
        uint32_t match_end  = kInvalidPos; // absolute index of last matched token
        uint32_t avail      = 0u;          // committed continuation tokens strictly before `end`
        uint8_t  match_len  = 0u;          // backward agreement length in [kGram..kMaxBackward]
        uint32_t distance   = 0u;          // (end - 1) - match_end
        bool     found() const noexcept { return match_end != kInvalidPos && avail > 0u; }
    };

    // Read-only exact suffix match against committed history, returning full available continuation.
    SpanMatch find_span() const noexcept {
        SpanMatch out{};
        if (end <= kGram) return out;

        const uint32_t tail_end = end - 1u;
        const uint32_t window_lo = (end > W) ? (end - W) : 0u;
        const uint32_t min_cand = window_lo + (kGram - 1u);

        const int32_t t0 = tokens[tail_end & kMask];
        const int32_t t1 = tokens[(tail_end - 1u) & kMask];
        const int32_t t2 = tokens[(tail_end - 2u) & kMask];
        const int32_t t3 = tokens[(tail_end - 3u) & kMask];

        uint32_t cand = head[hash4(t3, t2, t1, t0)];
        uint32_t best_cand = kInvalidPos;
        int best_len = 0;
        int walked = 0;

        while (cand != kInvalidPos && walked < kMaxChainWalk) {
            if (cand >= end || cand < min_cand) break;
            const uint32_t next_cand = previous[cand & kMask];

            if (cand >= tail_end) {
                if (next_cand >= cand) break;
                cand = next_cand;
                continue;
            }
            ++walked;

            if (tokens[cand & kMask] == t0 &&
                tokens[(cand - 1u) & kMask] == t1 &&
                tokens[(cand - 2u) & kMask] == t2 &&
                tokens[(cand - 3u) & kMask] == t3) {
                const uint32_t avail_back = cand - window_lo + 1u;
                const int max_back = (avail_back < static_cast<uint32_t>(kMaxBackward))
                    ? static_cast<int>(avail_back)
                    : kMaxBackward;
                int matched = static_cast<int>(kGram);
                while (matched < max_back) {
                    const uint32_t u = static_cast<uint32_t>(matched);
                    if (tokens[(cand - u) & kMask] != tokens[(tail_end - u) & kMask]) break;
                    ++matched;
                }
                if (matched > best_len) {
                    best_len = matched;
                    best_cand = cand;
                    if (best_len >= kMaxBackward) break;
                }
            }

            if (next_cand >= cand) break;
            cand = next_cand;
        }

        if (best_cand == kInvalidPos) return out;
        out.match_end = best_cand;
        out.avail     = end - (best_cand + 1u);
        out.match_len = static_cast<uint8_t>(best_len);
        out.distance  = tail_end - best_cand;
        return out;
    }

    // Copy up to `cap` exact committed continuation tokens when the best (longest/newest) match
    // lies strictly before `max_cand_exclusive` (kInvalidPos = unrestricted), clamping continuation
    // at `max_cand_exclusive`. Rejects same-phase cyclic self-copy without falling back to stale
    // prompt snippets, while preserving prompt->answer and `<think>`->answer long copies.
    int propose_long_before(int32_t* out_tokens, int cap, int& out_match_len,
                            uint32_t max_cand_exclusive, uint32_t* out_distance = nullptr) const noexcept {
        out_match_len = 0;
        if (out_distance) *out_distance = 0u;
        if (!out_tokens || cap <= 0) return 0;
        const SpanMatch sp = find_span();
        if (!sp.found()) return 0;
        const uint32_t cap_end = std::min<uint32_t>(end, max_cand_exclusive);
        if (sp.match_end >= cap_end || sp.match_end + 1u >= cap_end) return 0;
        const uint32_t cont_start = sp.match_end + 1u;
        const uint32_t capped_avail = cap_end - cont_start;
        // Clamp to ring window so a stale span cannot wrap past live committed tokens.
        const uint32_t max_safe = std::min<uint32_t>(capped_avail, W);
        const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(cap), max_safe);
        const uint32_t first_off = cont_start & kMask;
        const uint32_t first_len = std::min<uint32_t>(take, W - first_off);
        std::memcpy(out_tokens, tokens + first_off, first_len * sizeof(int32_t));
        if (take > first_len) {
            std::memcpy(out_tokens + first_len, tokens, (take - first_len) * sizeof(int32_t));
        }
        out_match_len = static_cast<int>(sp.match_len);
        if (out_distance) *out_distance = sp.distance;
        return static_cast<int>(take);
    }

    // Copy up to `cap` exact committed continuation tokens (supports K > 8 across ring wrap).
    // Returns number of tokens written to `out_tokens`.
    int propose_long(int32_t* out_tokens, int cap, int& out_match_len, uint32_t* out_distance = nullptr) const noexcept {
        return propose_long_before(out_tokens, cap, out_match_len, kInvalidPos, out_distance);
    }
};

} // namespace ds41::pld
