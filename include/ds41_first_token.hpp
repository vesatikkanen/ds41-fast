// include/ds41_first_token.hpp — The first token leaves before the host bookkeeping it does not need
//
// A replayed prompt (exact prefix hit) runs no layer, yet its time to first token grew with the
// prompt. Rank 0 did work per prompt token before the sampled token could leave: the draft index of
// the last 65,536 tokens (in submit, only on three ranks) and the training of the per-request TAGE predictor on the whole
// prompt (in the step). Both only steer later drafts. With DS41_FIRST_TOKEN_FIRST=1 (default):
//   - the draft index is built when the first token is committed, not at admission;
//   - the first token goes to the ds41_engine_step_early sink before both of them;
//   - a request that ends with its first token skips them, nothing would read the result;
//   - a due KV pool or NVMe tick does not hold back a step that carries a last token. It runs after
//     the next step or in the idle tick, at most kMaxMaintDeferMs later.
//
// Rank-0 host order only: every structure sees the same calls in the same order as before, no
// command, KV write or sample changes, and workers do not know about it (no startup agreement).
#ifndef DS41_FIRST_TOKEN_HPP
#define DS41_FIRST_TOKEN_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace ds41::first_token {

// Unset or empty: on. Otherwise on iff the integer value is non-zero.
inline bool parse_env(const char* e) noexcept {
    return (!e || e[0] == '\0') ? true : std::atoi(e) != 0;
}

// Prompt tokens the draft index looks back on.
inline constexpr size_t kIndexTailTokens = 65536u;

// Prompt part of a draft index that is still to be built. It must go in before the first committed
// token, so the owner flushes it at the top of its commit hook.
struct PendingPromptIndex {
    bool armed = false;

    // The index is a hint: if memory runs out it starts empty and drafts get rarer, while the
    // request goes on.
    template <typename Index>
    void flush(Index& index, const std::vector<int32_t>& prompt) noexcept {
        if (!armed) return;
        armed = false;
        const size_t n = std::min(prompt.size(), kIndexTailTokens);
        if (n == 0u) return;
        try {
            index.append_tokens(prompt.data() + (prompt.size() - n), n);
        } catch (...) {
            index.reset();
        }
    }
};

// Deferred allocation and prompt seeding for per-request PromptLookup (~640 KiB + 65,536 4-gram
// inserts). Keeps submit O(1) under engine->mu and skips allocation/indexing entirely for
// max_tokens=1, early-cancelled, and internal split-prefix requests.
struct PendingPldPromptIndex {
    bool armed = false;

    template <typename Pld>
    static auto maybe_mark_phase_boundary(Pld* p, int) noexcept
        -> decltype(p->mark_phase_boundary(), void()) {
        p->mark_phase_boundary();
    }
    template <typename Pld>
    static void maybe_mark_phase_boundary(Pld*, long) noexcept {}

    template <typename Pld>
    void flush(std::unique_ptr<Pld>& pld_index, const std::vector<int32_t>& prompt) noexcept {
        if (!armed) return;
        armed = false;
        try {
            if (!pld_index) pld_index = std::make_unique<Pld>();
            const size_t n = std::min(prompt.size(), kIndexTailTokens);
            if (n > 0u) {
                pld_index->append_batch(prompt.data() + (prompt.size() - n), n);
            }
            maybe_mark_phase_boundary(pld_index.get(), 0);
        } catch (...) {
            pld_index.reset();
        }
    }
};

// Deferred prompt seeding for legacy CopyPredictionDrafter (when DS41_C1_PLD=0).
struct PendingCopyPromptIndex {
    bool armed = false;

    template <typename CopyDrafter>
    void flush(CopyDrafter& drafter, const std::vector<int32_t>& prompt) noexcept {
        if (!armed) return;
        armed = false;
        const size_t n = std::min(prompt.size(), kIndexTailTokens);
        if (n == 0u) return;
        try {
            drafter.add_source_tokens(prompt.data() + (prompt.size() - n), n);
        } catch (...) {
            drafter.reset();
        }
    }
};

// Fast single-compare prompt token range validation (`0 <= tok < vocab_size`).
// Safe to execute on caller input before acquiring engine->mu.
inline bool validate_prompt_tokens(const int32_t* tokens, size_t len, int32_t vocab_size) noexcept {
    if (len == 0u) return true;
    if (!tokens || vocab_size <= 0) return false;
    const uint32_t v = static_cast<uint32_t>(vocab_size);
    for (size_t i = 0u; i < len; ++i) {
        if (static_cast<uint32_t>(tokens[i]) >= v) return false;
    }
    return true;
}

// Block-accelerated exact token longest-common-prefix (1 KiB SIMD memcmp blocks + scalar tail).
inline size_t fast_token_lcp(const int32_t* a, const int32_t* b, size_t n) noexcept {
    if (!a || !b || n == 0u) return 0u;
    constexpr size_t kBlock = 256u; // 1,024 bytes per SIMD memcmp block
    size_t i = 0u;
    while (i + kBlock <= n && std::memcmp(a + i, b + i, kBlock * sizeof(int32_t)) == 0) {
        i += kBlock;
    }
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

inline constexpr int64_t kMaxMaintDeferMs = 250;

struct MaintInput {
    bool    enabled = true;        // DS41_FIRST_TOKEN_FIRST
    bool    due = false;           // at least one tick would do more than read the clock
    bool    carries_last_token = false;
    int64_t deferred_ms = 0;       // since the first step that skipped a due tick; 0 = none did
};

// True: return the tokens of this step now and leave the due ticks to the next step or idle tick.
inline bool defer_maintenance(const MaintInput& in) noexcept {
    return in.enabled && in.due && in.carries_last_token && in.deferred_ms < kMaxMaintDeferMs;
}

} // namespace ds41::first_token

#endif // DS41_FIRST_TOKEN_HPP
