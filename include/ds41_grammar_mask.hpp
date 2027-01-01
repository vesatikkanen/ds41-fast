#pragma once

#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"
#include "ds41_spec_oracle.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_token_list.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define DS41_GM_HD __host__ __device__ __forceinline__
#else
#define DS41_GM_HD inline
#endif

namespace ds41::grammar {

inline constexpr int32_t kAdvanceContinue = 0;
inline constexpr int32_t kAdvanceComplete = 1;
inline constexpr int32_t kAdvanceDeadEnd  = -1;

inline bool env_redraw_test() noexcept { const char* v = std::getenv("DS41_REDRAW_TEST"); return v && std::strcmp(v, "1") == 0; }
inline constexpr TokenFilter kRedrawTestFilters[] = {{0.95f, 0, 0.0f}, {0.9f, 0, 0.0f}, {1.0f, 20, 0.0f}, {1.0f, 0, 0.05f}, {0.8f, 40, 0.01f}};

// Rank 0 settles top_p, top_k and min_p from the eight best logits of a row where they are enough (DS41_FILTER_SHORTLIST=0: always
// from the whole row). The tokens are the same, so the ranks need not agree on it.
// On by default across W in 1..4.
inline bool env_filter_short_list(int world_size) noexcept {
    const char* v = std::getenv("DS41_FILTER_SHORTLIST");
    return v && *v ? std::strcmp(v, "0") != 0 : (world_size >= 1 && world_size <= 4);
}

// StartupAgreement::settings: every rank draws rows again and gathers their logits, so all of them or none must be able to
// (row_logits_ready).
inline constexpr uint32_t startup_settings(bool ready) noexcept { return ready ? 0u : STARTUP_SETTING_NO_ROW_LOGITS; }

// Number of uint32_t bitmask words required for `vocab_size` tokens.
DS41_GM_HD constexpr uint32_t vocab_words(int32_t vocab_size) noexcept {
    if (vocab_size <= 0) return 0u;
    const uint32_t v = static_cast<uint32_t>(vocab_size);
    return (v >> 5) + ((v & 31u) != 0u ? 1u : 0u);
}

// True iff global token ID `gid` has its bit set in `row_mask[0..words-1]`.
DS41_GM_HD bool bit_allowed(const uint32_t* row_mask, uint32_t words, int32_t gid) noexcept {
    if (!row_mask) return true;
    if (gid < 0) return false;
    const uint32_t u = static_cast<uint32_t>(gid);
    const uint32_t w = u >> 5;
    if (w >= words) return false;
    return ((row_mask[w] >> (u & 31u)) & 1u) != 0u;
}

// Count set bits within `[0, vocab_size)` and return the unique forced token ID if exactly one
// token is allowed, or -1 if 0 or >= 2 tokens are allowed.
inline int32_t find_single_forced_token(const uint32_t* row_mask, int32_t vocab_size) noexcept {
    if (!row_mask || vocab_size <= 0) return -1;
    const uint32_t words = vocab_words(vocab_size);
    int32_t forced = -1;
    for (uint32_t w = 0u; w < words; ++w) {
        uint32_t bits = row_mask[w];
        const uint32_t rem = static_cast<uint32_t>(vocab_size) - (w << 5);
        if (rem < 32u) {
            bits &= ((1u << rem) - 1u);
        }
        if (bits == 0u) continue;
        // More than one bit set in this word?
        if ((bits & (bits - 1u)) != 0u) return -1;
        // Already found a bit in an earlier word?
        if (forced >= 0) return -1;
        uint32_t tz = 0u;
        while (((bits >> tz) & 1u) == 0u) ++tz;
        forced = static_cast<int32_t>((w << 5) + tz);
    }
    return forced;
}

// Convenience wrapper connecting per-row bitmasks to CED forced-token half-depth eligibility
// (`include/ds41_spec_oracle.hpp`).
inline bool row_pair_ced_half_depth_eligible(
    const uint32_t* cur_mask,
    const uint32_t* next_mask,
    int32_t vocab_size,
    bool needs_full_logits,
    int32_t* out_cur_forced = nullptr,
    int32_t* out_next_forced = nullptr
) noexcept {
    const int32_t cur_tok  = cur_mask ? find_single_forced_token(cur_mask, vocab_size) : -1;
    const int32_t next_tok = next_mask ? find_single_forced_token(next_mask, vocab_size) : -1;
    if (out_cur_forced) *out_cur_forced = cur_tok;
    if (out_next_forced) *out_next_forced = next_tok;
    return ds41::ced_forced_token_half_depth_eligible(
        cur_mask != nullptr && next_mask != nullptr,
        cur_tok >= 0,
        next_tok >= 0,
        needs_full_logits
    );
}

// Move-only RAII owner for a request's `ds41_grammar_hooks_t` callbacks.
class GrammarController {
public:
    GrammarController() = default;
    ~GrammarController() { reset(); }

    GrammarController(const GrammarController&) = delete;
    GrammarController& operator=(const GrammarController&) = delete;

    GrammarController(GrammarController&& other) noexcept
        : hooks_(other.hooks_), first_checked_(other.first_checked_), last_token_(other.last_token_) {
        other.hooks_ = ds41_grammar_hooks_t{};
    }

    GrammarController& operator=(GrammarController&& other) noexcept {
        if (this != &other) {
            reset();
            hooks_ = other.hooks_;
            first_checked_ = other.first_checked_;
            last_token_    = other.last_token_;
            other.hooks_ = ds41_grammar_hooks_t{};
        }
        return *this;
    }

    bool active() const noexcept {
        return hooks_.build_verify_masks != nullptr && hooks_.advance_committed != nullptr;
    }

    // Whether a step of a request that has `generated` tokens needs the masks.
    bool checks(int32_t generated) const noexcept { return active() && generated >= first_checked_; }

    // This one if such a step needs the masks, else none.
    const GrammarController* at(int32_t generated) const noexcept { return checks(generated) ? this : nullptr; }

    // How many tokens a step that does not check may still commit. The next one needs a mask, except if `tokens`, the ones that
    // the step has accepted, end the hooks before.
    int32_t room(int32_t generated, const int32_t* tokens = nullptr, int32_t n = 0) const noexcept {
        constexpr int32_t kAll = std::numeric_limits<int32_t>::max();
        if (!active() || generated >= first_checked_) return kAll;
        const int32_t left = first_checked_ - generated;
        for (int32_t j = 0; last_token_ >= 0 && j < std::min(n, left); ++j) {
            if (tokens[j] == last_token_) return kAll;
        }
        return left;
    }

    void reset() noexcept {
        const ds41_grammar_hooks_t old = hooks_;
        hooks_ = ds41_grammar_hooks_t{};
        first_checked_ = 0;
        last_token_    = -1;
        if (old.destroy != nullptr) {
            try {
                old.destroy(old.user_ctx);
            } catch (...) {
                // Contain foreign C++ exceptions across the C ABI boundary.
            }
        }
    }

    // Takes ownership of `hooks`. Validates operational callbacks, requires `destroy != nullptr`
    // whenever `user_ctx != nullptr`, and rejects self-reinstallation of an already-owned context.
    // The first `first_checked` tokens are free: the engine draws them as without hooks and only reports them. The hooks go
    // once `last_token` is committed (-1: they stay).
    bool install(const ds41_grammar_hooks_t* hooks, uint32_t first_checked = 0u, int32_t last_token = -1) noexcept {
        if (hooks == nullptr) {
            reset();
            return true;
        }
        if (hooks->build_verify_masks == nullptr || hooks->advance_committed == nullptr) {
            return false;
        }
        if (hooks->user_ctx != nullptr && hooks->destroy == nullptr) {
            return false;
        }
        if (hooks->user_ctx != nullptr && hooks->user_ctx == hooks_.user_ctx) {
            return false;
        }
        reset();
        hooks_ = *hooks;
        first_checked_ = static_cast<int32_t>(std::min<uint32_t>(first_checked, std::numeric_limits<int32_t>::max()));
        last_token_    = last_token;
        return true;
    }

    bool build_verify_masks(
        const int32_t* draft_tokens,
        size_t num_drafts,
        uint32_t words,
        uint32_t* out_masks,
        uint8_t* out_row_active
    ) const noexcept {
        if (!active() || !out_masks || !out_row_active || words == 0u) return false;
        if (num_drafts > 0u && !draft_tokens) return false;
        try {
            return hooks_.build_verify_masks(
                       hooks_.user_ctx, draft_tokens, num_drafts, words, out_masks, out_row_active) == 0;
        } catch (...) {
            return false;
        }
    }

    int32_t advance_committed(const int32_t* tokens, size_t num_tokens) const noexcept {
        if (!active()) return kAdvanceContinue;
        if (num_tokens == 0u) return kAdvanceContinue;
        if (!tokens) return kAdvanceDeadEnd;
        try {
            const int32_t rc = hooks_.advance_committed(hooks_.user_ctx, tokens, num_tokens);
            // Accept ONLY continue (0) and complete (1); any other code fails closed!
            return (rc == kAdvanceContinue || rc == kAdvanceComplete) ? rc : kAdvanceDeadEnd;
        } catch (...) {
            return kAdvanceDeadEnd;
        }
    }

    // The same for one token of a request. Behind the last token of the hooks they are gone.
    int32_t commit(int32_t token) noexcept {
        const int32_t rc = advance_committed(&token, 1u);
        if (rc == kAdvanceContinue && last_token_ >= 0 && token == last_token_) reset();
        return rc;
    }

private:
    ds41_grammar_hooks_t hooks_{};
    int32_t first_checked_ = 0;
    int32_t last_token_    = -1;
};

// What a step without masks has accepted, cut to `room` tokens. If the last one left is a draft, the step ends as if the target
// had drawn that token itself: the KV rows and the state of the drafter then follow from the count, as after any refused draft.
struct AcceptedStep {
    int     tokens   = 0;     // that the step commits
    int     drafts   = 0;     // accepted in the main path
    bool    sibling  = false; // a fork goes on behind them
    int32_t fork     = -1;
    int32_t cut_hit  = 0;     // draft_end, cold_shield
    int32_t end_hit  = 0;

    void cut(int32_t room) noexcept {
        if (tokens <= room) return;
        tokens  = room;
        cut_hit = end_hit = 0;
        if (tokens <= drafts + 1) {
            drafts  = tokens - 1;
            sibling = false;
            fork    = -1;
        }
    }
};

// The pass draws every token without a mask, with the recorded graph and the 4-bit head. The noise of a token depends only on
// the seed, the position and the token id, and a mask only takes tokens out of the choice. So a winner that the grammar allows is
// also the winner under the mask, with the same score. Rank 0 checks this, and only a row whose winner is refused is drawn again
// under its mask, from the hidden state the pass has stored for it.
struct MaskedRow {
    uint64_t seed        = 0;
    int32_t  batch_row   = -1; // row of the last pass, or -1: the last token of the slot
    int32_t  slot        = -1;
    int32_t  position    = 0;
    float    temperature = 0.0f;
};
static_assert(sizeof(MaskedRow) == 24u && std::is_trivially_copyable_v<MaskedRow>, "travels as it is in CMD_GRAMMAR_MASK");
inline constexpr int kMaxMaskedRows = 8; // of one draw

// Payload of CMD_GRAMMAR_MASK: the rows, then one mask of `words` words for each. No words: the ranks do not draw, they bring
// all logits of the rows to rank 0 (FilteredRedraw).
constexpr size_t masked_rows_bytes(uint32_t rows, uint32_t words) noexcept {
    return static_cast<size_t>(rows) * (sizeof(MaskedRow) + static_cast<size_t>(words) * sizeof(uint32_t));
}

// The sampled rows of one request in one pass, in the order in which its tokens would be committed: row j + 1 counts only if
// row j drew draft j. `Sample` has token_id and faulted().
template <typename Sample>
struct SampledPath {
    uint64_t                 request  = 0;
    const GrammarController* grammar  = nullptr; // with a filter also none
    const TokenFilter*       filter   = nullptr; // only for FilteredRedraw
    Sample*                  rows     = nullptr;
    const int32_t*           drafts   = nullptr; // num_rows - 1
    int32_t                  num_rows = 0;       // that may be committed; 0 once every row is settled
    MaskedRow                first;              // rows[0]; each further one is one batch row and one position on
    int32_t                  checked  = 0;       // rows before this one hold their final token
    bool                     failed   = false;   // the grammar gave no usable mask: the request ends

    // The tokens of the rows that count as things stand now, in `tokens`.
    void reachable(std::vector<int32_t>& tokens) const {
        tokens.clear();
        for (int32_t j = 0; j < num_rows && !rows[j].faulted(); ++j) {
            tokens.push_back(rows[j].token_id);
            if (j + 1 < num_rows && tokens.back() != drafts[j]) break;
        }
    }
    MaskedRow at(int32_t row) const noexcept {
        MaskedRow r = first;
        r.position += row;
        if (r.batch_row >= 0) r.batch_row += row;
        return r;
    }
    // Row `row` has its final token. Behind a token that is not the draft no row counts.
    void settled(int32_t row) noexcept {
        checked = row + 1;
        if (rows[row].faulted() || checked >= num_rows || rows[row].token_id != drafts[row]) num_rows = 0;
    }
};

template <typename Sample>
struct MaskedRedraw {
    std::vector<int32_t>   tokens;
    std::vector<uint32_t>  path_masks, masks;
    std::vector<uint8_t>   active;
    std::vector<MaskedRow> rows;
    std::vector<int32_t>   owner;
    std::vector<Sample>    drawn;

    void reserve(int32_t vocab, size_t slots, size_t max_rows) {
        const size_t words = vocab_words(vocab);
        tokens.reserve(max_rows);
        path_masks.reserve(max_rows * words);
        active.reserve(max_rows);
        // Only the first refusal of each path goes to the draw.
        masks.reserve(slots * words);
        rows.reserve(slots);
        owner.reserve(slots);
        drawn.reserve(slots);
    }

    // Replaces each refused winner by the winner under the mask. `draw(rows, n, masks, out)` draws at most kMaxMaskedRows rows.
    // A new token that equals the draft lets the path go on, so this repeats; every round settles at least one row per path.
    // Returns false if a draw failed. `total` counts the rows drawn again.
    template <typename Draw>
    bool run(std::vector<SampledPath<Sample>>& paths, uint32_t words, Draw&& draw, int* total = nullptr) {
        for (;;) {
            rows.clear();
            masks.clear();
            owner.clear();
            for (size_t p = 0; p < paths.size(); ++p) collect(paths[p], static_cast<int32_t>(p), words);
            if (rows.empty()) return true;
            const int n = static_cast<int>(rows.size());
            drawn.assign(rows.size(), Sample{});
            for (int off = 0; off < n; off += kMaxMaskedRows) {
                if (!draw(rows.data() + off, std::min(kMaxMaskedRows, n - off), masks.data() + static_cast<size_t>(off) * words,
                          drawn.data() + off)) {
                    return false;
                }
            }
            if (total) *total += n;
            for (int i = 0; i < n; ++i) {
                auto& path = paths[static_cast<size_t>(owner[static_cast<size_t>(i)])];
                const int32_t row = rows[static_cast<size_t>(i)].position - path.first.position;
                path.rows[row] = drawn[static_cast<size_t>(i)];
                path.settled(row);
            }
        }
    }

private:
    void collect(SampledPath<Sample>& path, int32_t index, uint32_t words) {
        if (path.failed || path.num_rows <= 0) return;
        path.reachable(tokens);
        const size_t n = tokens.size();
        if (n > static_cast<size_t>(path.checked)) {
            path_masks.resize(n * words);
            active.resize(n);
            if (!path.grammar->build_verify_masks(tokens.data(), n - 1u, words, path_masks.data(), active.data())) {
                path.failed = true;
                return;
            }
            for (size_t j = static_cast<size_t>(path.checked); j < n; ++j) {
                const uint32_t* mask = path_masks.data() + j * words;
                if (active[j] == 0u || bit_allowed(mask, words, tokens[j])) continue;
                rows.push_back(path.at(static_cast<int32_t>(j)));
                masks.insert(masks.end(), mask, mask + words);
                owner.push_back(index);
                return;
            }
        }
        path.num_rows = 0;
    }
};

// Requests with top_p, top_k or min_p, with or without a grammar. The pass has drawn without the filters, and its token is the
// answer if they keep it (ds41_sampler.hpp). To know that, rank 0 looks at the lists that the pass left (ds41_token_list.hpp). For
// a row that they do not settle, or without lists, it needs the whole row. So it gets all logits of these rows, kMaxMaskedRows
// rows at a time. The rows of a path become final in their order.
template <typename Sample>
struct FilteredRedraw {
    bool   short_list = false; // DS41_FILTER_SHORTLIST
    int    settled    = 0;     // rows of the last run() that needed the eight best logits only
    int    from_pass  = 0;     // and those that needed the lists of the pass only, no gather
    double cpu_ms     = 0.0;   // and the time of all its rows on the CPU

    // The memory for a pass of `max_rows` rows, written once so that it is there before the first request needs it.
    void reserve(int32_t vocab, size_t max_rows) {
        const auto take = [](auto& v, size_t n) {
            v.assign(n, {});
            v.clear();
        };
        take(kept, static_cast<size_t>(vocab));
        take(masks, max_rows * vocab_words(vocab));
        take(path_masks, max_rows * vocab_words(vocab));
        take(todo, max_rows);
        take(active, max_rows);
        take(tokens, max_rows);
    }

    // `gather(rows, n)` gives the logits of n <= kMaxMaskedRows rows, `vocab` floats each, or nullptr if that failed; then this
    // returns false. `lists(row)` gives the lists of the pass for a row. `total` counts the rows gathered. A new token that equals
    // its draft makes more rows count, so this repeats.
    template <typename Gather, typename Lists>
    bool run(std::vector<SampledPath<Sample>>& paths, int32_t vocab, Gather&& gather, Lists&& lists, int* total = nullptr) {
        const uint32_t words = vocab_words(vocab);
        settled   = 0;
        from_pass = 0;
        cpu_ms    = 0.0;
        for (;;) {
            todo.clear();
            masks.clear();
            for (size_t p = 0; p < paths.size(); ++p) collect(paths[p], static_cast<int32_t>(p), words);
            if (todo.empty()) return true;
            auto t0 = std::chrono::steady_clock::now();
            const auto stop = [&] { cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
            for (Todo& t : todo) {
                const auto& path = paths[static_cast<size_t>(t.path)];
                const MaskedRow row = path.at(t.row);
                const Sample& s = path.rows[t.row];
                const FilteredDraw first{s.token_id, s.best_score, false}; // with a name: nvcc 13.0 cannot parse it inside of the call
                t.drawn = token_list::settle(lists(row), mask_of(t), race_of(row), *path.filter, first, kept);
            }
            for (size_t next = 0; next < todo.size();) {
                MaskedRow rows[kMaxMaskedRows];
                int n = 0;
                const size_t first = next;
                for (; next < todo.size(); ++next) {
                    Todo& t = todo[next];
                    auto& path = paths[static_cast<size_t>(t.path)];
                    if (path.num_rows == 0) continue; // an earlier row ended it
                    if (t.drawn.token >= 0) {
                        if (path.checked == t.row) apply(path, t, true); // else it waits for the row ahead of it
                        continue;
                    }
                    if (n == kMaxMaskedRows) break;
                    t.at      = n;
                    rows[n++] = path.at(t.row);
                }
                if (n == 0) break;
                stop();
                const float* logits = gather(rows, n);
                if (!logits) return false;
                if (total) *total += n;
                t0 = std::chrono::steady_clock::now();
                for (size_t k = first; k < next; ++k) {
                    Todo& t = todo[k];
                    auto& path = paths[static_cast<size_t>(t.path)];
                    if (path.num_rows == 0 || t.row < path.checked) continue;
                    const bool listed = t.drawn.token >= 0;
                    if (!listed) {
                        const Sample& s = path.rows[t.row];
                        const float* row = logits + static_cast<size_t>(t.at) * static_cast<size_t>(vocab);
                        const FilteredDraw drawn{s.token_id, s.best_score, false};
                        const TokenRace race = race_of(rows[t.at]);
                        t.drawn = short_list ? draw_filtered_short(row, vocab, mask_of(t), race, *path.filter, drawn, kept, settled)
                                             : draw_filtered(row, vocab, mask_of(t), race, *path.filter, drawn, kept);
                    }
                    apply(path, t, listed);
                }
            }
            stop();
        }
    }

private:
    struct Todo {
        int32_t   path = 0;
        int32_t   row  = 0;
        ptrdiff_t mask = -1; // place in `masks`, -1: every token is allowed
        int       at   = -1; // row of the gather
        FilteredDraw drawn{}; // token -1: not settled yet
    };
    std::vector<Todo>        todo;
    std::vector<int32_t>     tokens;
    std::vector<uint32_t>    path_masks, masks;
    std::vector<uint8_t>     active;
    std::vector<RankedToken> kept;

    const uint32_t* mask_of(const Todo& t) const noexcept { return t.mask < 0 ? nullptr : masks.data() + t.mask; }
    static TokenRace race_of(const MaskedRow& r) noexcept {
        return {r.seed, static_cast<uint64_t>(r.position), 1.0 / static_cast<double>(r.temperature)};
    }
    void apply(SampledPath<Sample>& path, const Todo& t, bool listed) {
        Sample& s = path.rows[t.row];
        s.token_id   = std::max(0, t.drawn.token);
        s.best_score = t.drawn.bad ? numeric_guard::fault_score() : t.drawn.score; // -1e300: the grammar allows no token
        path.settled(t.row);
        from_pass += listed;
    }

    void collect(SampledPath<Sample>& path, int32_t index, uint32_t words) {
        if (path.failed || path.num_rows <= 0) return;
        path.reachable(tokens);
        const size_t n = tokens.size();
        if (n <= static_cast<size_t>(path.checked)) {
            path.num_rows = 0;
            return;
        }
        active.assign(n, 0u);
        const bool masked = path.grammar && path.grammar->active();
        path_masks.resize(masked ? n * words : 0u);
        if (masked &&
            !path.grammar->build_verify_masks(tokens.data(), n - 1u, words, path_masks.data(), active.data())) {
            path.failed = true;
            return;
        }
        for (size_t j = static_cast<size_t>(path.checked); j < n; ++j) {
            Todo t{index, static_cast<int32_t>(j), -1};
            if (active[j] != 0u) {
                const uint32_t* mask = path_masks.data() + j * words;
                t.mask = static_cast<ptrdiff_t>(masks.size());
                masks.insert(masks.end(), mask, mask + words);
            }
            todo.push_back(t);
        }
    }
};

// Exact host FP64 Philox4x32 Gumbel-Max / greedy sampler matching `rt_lm_head_local_argmax_kernel`
// bit-for-bit across both single-rank (W=1) and vocab-sharded TP4 (W=4) reductions.
struct MaskedArgmaxResult {
    double  score      = -1e300;
    int32_t token_id   = 0;
    bool    has_valid  = false;
    bool    faulted    = false;
};

inline MaskedArgmaxResult sample_masked_shard_exact(
    const float* local_logits,
    int32_t v_local,
    int32_t vocab_offset,
    uint64_t seq_pos,
    const ds41::SampleParams& params,
    const uint32_t* row_mask,
    uint32_t words
) noexcept {
    MaskedArgmaxResult res{};
    res.score    = -1e300;
    res.token_id = vocab_offset;
    if (!local_logits || v_local <= 0) return res;

    const bool greedy = (!std::isfinite(params.temperature) || params.temperature <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(params.temperature));
    bool bad = false;

    for (int32_t v = 0; v < v_local; ++v) {
        const float lv = local_logits[v];
        if (!std::isfinite(lv)) {
            bad = true;
            continue;
        }
        const int32_t gid = vocab_offset + v;
        if (!bit_allowed(row_mask, words, gid)) continue;
        const double l = static_cast<double>(lv);
        const double sc = greedy
            ? l
            : std::fma(l, inv_t, ds41::Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(gid)));
        if (!res.has_valid || sc > res.score || (sc == res.score && gid < res.token_id)) {
            res.score     = sc;
            res.token_id  = gid;
            res.has_valid = true;
        }
    }
    if (bad) {
        res.score   = ds41::numeric_guard::fault_score();
        res.faulted = true;
    }
    return res;
}

inline MaskedArgmaxResult reduce_masked_shards_exact(
    const MaskedArgmaxResult* shards,
    int world_size
) noexcept {
    if (!shards || world_size <= 0) return MaskedArgmaxResult{};
    MaskedArgmaxResult best = shards[0];
    for (int r = 1; r < world_size; ++r) {
        const auto& cand = shards[r];
        if (cand.score > best.score || (cand.score == best.score && cand.token_id < best.token_id)) {
            best = cand;
        }
        best.has_valid = best.has_valid || cand.has_valid;
        best.faulted   = best.faulted || cand.faulted;
    }
    if (ds41::numeric_guard::score_faulted(best.score)) {
        best.faulted = true;
    }
    return best;
}

inline MaskedArgmaxResult sample_masked_token_exact(
    const float* logits,
    int32_t vocab_size,
    uint64_t seq_pos,
    const ds41::SampleParams& params,
    const uint32_t* row_mask,
    uint32_t words,
    int world_size = 1
) noexcept {
    if (world_size <= 1 || world_size > ds41::kWorldSize) {
        auto r = sample_masked_shard_exact(logits, vocab_size, 0, seq_pos, params, row_mask, words);
        if (ds41::numeric_guard::score_faulted(r.score)) r.faulted = true;
        return r;
    }
    MaskedArgmaxResult shards[ds41::kWorldSize]{};
    for (int r = 0; r < world_size; ++r) {
        const auto part = ds41::tp::split_blocks(vocab_size, ds41::tp::kScaleBlock, r, world_size); // as tp::vocab_range()
        shards[r] = sample_masked_shard_exact(logits + part.first, static_cast<int32_t>(part.size()), static_cast<int32_t>(part.first),
                                              seq_pos, params, row_mask, words);
    }
    return reduce_masked_shards_exact(shards, world_size);
}

// Reference speculative verify step with per-row grammar masks + exact rollback on rejection.
// Given a logits oracle `logits_fn(history_prefix, out_logits)` that computes exact target logits
// for any prefix (so row i evaluates `prefix + [drafts[0..i-1]]`), compares:
//   - Row 0..K masked target tokens against `drafts[0..K-1]`,
//   - Emits `drafts[0..a-1]` plus bonus/correction token `target[a]`,
//   - Advances `grammar` ONLY on actually emitted tokens (stopping immediately on completion/EOS/max_tokens),
//   - Never advances `grammar` on rejected drafts or trailing tokens past completion.
struct SpecVerifyStepOutcome {
    std::vector<int32_t> emitted;
    std::vector<double>  scores;               // of the emitted tokens
    int32_t              accepted_drafts = 0;
    bool                 finished        = false;
    uint8_t              finish_reason   = 0u; // 0=none, 1=eos/complete, 2=length, 4=fault
};

template <typename LogitsFn>
inline SpecVerifyStepOutcome run_spec_verify_step_reference(
    const GrammarController& grammar,
    const std::vector<int32_t>& committed_prefix,
    const std::vector<int32_t>& drafts,
    int32_t vocab_size,
    const ds41::SampleParams& sp,
    int32_t remaining_budget,
    int32_t eos_token_id,
    int world_size,
    LogitsFn&& logits_fn
) {
    SpecVerifyStepOutcome out{};
    if (remaining_budget <= 0) {
        out.finished = true;
        out.finish_reason = 2u;
        return out;
    }
    const int32_t k = static_cast<int32_t>(drafts.size());
    const int32_t m = k + 1;
    const uint32_t words = vocab_words(vocab_size);

    std::vector<uint32_t> masks(static_cast<size_t>(m) * words, 0u);
    std::vector<uint8_t>  row_active(static_cast<size_t>(m), 0u);
    if (grammar.active()) {
        if (!grammar.build_verify_masks(
                k > 0 ? drafts.data() : nullptr, static_cast<size_t>(k), words, masks.data(), row_active.data())) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            return out;
        }
    }

    std::vector<int32_t> target_toks(static_cast<size_t>(m), eos_token_id);
    std::vector<bool>    row_faulted(static_cast<size_t>(m), false);
    std::vector<double>  row_scores(static_cast<size_t>(m), 0.0);
    std::vector<float>   row_logits(static_cast<size_t>(vocab_size), 0.0f);
    std::vector<int32_t> seq = committed_prefix;
    // Production `forward_tokens` samples row `r` at anchor position `committed_prefix.size() - 1 + r`.
    const uint64_t base_pos = committed_prefix.empty()
        ? 0ULL
        : static_cast<uint64_t>(committed_prefix.size() - 1u);

    for (int32_t r = 0; r < m; ++r) {
        if (r > 0) seq.push_back(drafts[static_cast<size_t>(r - 1)]);
        logits_fn(seq, row_logits);
        const uint32_t* mask_ptr = (row_active[static_cast<size_t>(r)] != 0u) ? masks.data() + static_cast<size_t>(r) * words : nullptr;
        const auto sampled = sample_masked_token_exact(
            row_logits.data(), vocab_size, base_pos + static_cast<uint64_t>(r), sp, mask_ptr, words, world_size);
        target_toks[static_cast<size_t>(r)] = sampled.token_id;
        row_faulted[static_cast<size_t>(r)] = sampled.faulted;
        row_scores[static_cast<size_t>(r)]  = sampled.score;
    }

    int32_t a = 0;
    while (a < k && !row_faulted[static_cast<size_t>(a)] && target_toks[static_cast<size_t>(a)] == drafts[static_cast<size_t>(a)]) {
        ++a;
    }

    int32_t emitted_cnt = 0;
    for (int32_t j = 0; j <= a; ++j) {
        if (row_faulted[static_cast<size_t>(j)]) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            break;
        }
        const int32_t tok = target_toks[static_cast<size_t>(j)];
        int32_t g_rc = kAdvanceContinue;
        if (grammar.active()) {
            g_rc = grammar.advance_committed(&tok, 1u);
        }
        if (g_rc == kAdvanceDeadEnd) {
            out.finished = true;
            out.finish_reason = ds41::numeric_guard::kFinishReasonFault;
            break;
        }
        out.emitted.push_back(tok);
        out.scores.push_back(row_scores[static_cast<size_t>(j)]);
        ++emitted_cnt;
        if (j < a) out.accepted_drafts++;
        if (tok == eos_token_id || g_rc == kAdvanceComplete) {
            out.finished = true;
            out.finish_reason = 1u;
            break;
        }
        if (emitted_cnt >= remaining_budget) {
            out.finished = true;
            out.finish_reason = 2u;
            break;
        }
    }
    return out;
}

} // namespace ds41::grammar
