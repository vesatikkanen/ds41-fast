// include/ds41_edit_copy.hpp: drafts for text that repeats earlier text with changes (DS41_EDIT_COPY).
//
// Prompt lookup (ds41_prompt_lookup.hpp) copies what followed the same tokens before and stops at the first difference.
// Structured and agentic answers repeat with differences all the time: the next record of a list, a file with a name
// changed, a quotation with a number in front. This drafter keeps a cursor in the earlier text and learns, inside the
// request, what the answer does with it:
//   - The cursor stands at the place in the earlier text (prompt or answer) that corresponds to the end of the answer.
//     After a difference the two are lined up again: at the end of the word, at the next delimiter, or where eight bytes
//     agree.
//   - Differences repeat, and three kinds are learned. A field (text between delimiters) takes the value of the same
//     column or key of the next record in the source, or counts on. A word is replaced by the same other word. A piece
//     is inserted, removed or replaced at the same kind of place, for example the number in front of a line.
//   - The draft is the earlier text with the learned differences put in. It ends at the first field that nothing explains.
//   - With DS41_EDIT_COPY_GUTTER=1 the numbers that a tool writes in front of the lines of a file are left out at once, if
//     the answer copies the lines without them. A learned piece does so from the third line on, and again when the numbers
//     get longer.
//
// Works on bytes, because the same value has other tokens behind a comma than behind a quotation mark. The caller turns
// ids into bytes and bytes into ids. Everything depends on the committed tokens of the request alone. The draft decides
// how many tokens a step yields, never which.
#ifndef DS41_EDIT_COPY_HPP
#define DS41_EDIT_COPY_HPP

#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ds41::edit_copy {

// The tokenizer of the server. `text` is empty for a token without text (special tokens).
struct Tokenizer {
    void* ctx = nullptr;
    std::string_view (*text)(void* ctx, int32_t id) = nullptr;
    int (*encode)(void* ctx, const uint8_t* s, int n, int32_t* out, int cap) = nullptr; // ids written, -1: does not fit
    int32_t eos = kEosTokenId, user = kUserTokenId, assistant = kAssistantTokenId;
    int32_t think_end = kThinkEndTokenId;
};

inline bool is_digit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }
inline bool is_alpha(uint8_t c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
inline bool is_word(uint8_t c) noexcept { return is_digit(c) || is_alpha(c) || c == '_' || (c >= 0x80 && c != 0xFF); }
inline bool is_strong(uint8_t c) noexcept { // ends a field; a colon does so by its neighbours, see `ends_field`
    switch (c) {
        case '"': case '\'': case '`': case ',': case ';': case '|': case '\t': case '\n': case '<': case '>':
        case '(': case ')': case '[': case ']': case '{': case '}': case '=': case 0xFF: return true;
        default: return false;
    }
}
inline uint8_t bump(uint8_t x) noexcept { return x < 200 ? static_cast<uint8_t>(x + 1) : x; }

enum class Rule : uint8_t { kNone, kColumn, kKey };

struct Event {                // one field of the answer that stood in for a field of the earlier text
    uint32_t at = 0, len = 0; // where in the answer
    int32_t  prev = -1;       // the event of the field it stood in for
    uint32_t src = 0, src0 = 0; // where the source has the value, and where it had the one before
    Rule     rule = Rule::kNone;
    bool     has_src = false, has_src0 = false;
    uint8_t  src_ok = 0;      // how often in a row the rule was right along this chain
    uint8_t  same_ok = 0;     // how often in a row the value stayed the same
    uint8_t  count_ok = 0;    // how often in a row it counted on by `stride`
    bool     is_num = false, has_stride = false;
    int64_t  num = 0, stride = 0;
};

struct Edit {                 // a piece that is inserted, removed or replaced
    uint8_t     left = 0, right = 0;
    bool        any_right = false;
    std::string from;         // digits stand for any number
    std::string to;
    int         num_at = -1, num_len = 0; // the number in `to`
    bool        num_from_src = false, has_stride = false;
    int64_t     num = 0, stride = 1;
    uint8_t     ok = 0, bad = 0;
};

struct Cursor {
    bool     on = false;
    uint32_t h = 0;           // place in the earlier text
    uint32_t lit = 0;         // bytes that agreed since the last difference
    uint32_t agreed = 0;      // bytes that agreed since the last difference that no rule explains
    uint32_t kept = 0;        // the same in front of the difference that is open
    uint32_t lost = 0;        // differing bytes since the last 12 that agreed
    uint32_t fo = 0, ft = 0;  // start of the current field in the answer and in the earlier text
    bool     dirty = false;   // the current field differs
    bool     open = false;    // inside a difference
    uint32_t wo = 0, wt = 0;  // its start in the answer and in the earlier text
    bool     region = false;  // no 12 bytes have agreed since (ro, rt)
    uint32_t ro = 0, rt = 0;
    uint32_t tries = 0;       // how often the two were lined up again in the region
    uint32_t before = 0;      // bytes that agreed in front of the difference
    uint32_t rbefore = 0;     // the same for the region
    bool     pending = false; // [pt, pt1) became [po, po1): learned when the text behind it agrees as well
    uint32_t pt = 0, pt1 = 0, po = 0, po1 = 0;
    int32_t  edit = -1;       // the edit the answer is following
    uint32_t edit_h = 0;      // where the earlier text goes on behind it
    std::string edit_to;
    int32_t  anchor = -1;     // last event with a new value from the source
    static constexpr int kTwins = 6;
    uint32_t twin[kTwins]{};  // other places that agreed as far as `h` did when the cursor was set and still do
    uint8_t  twins = 0;
};

struct Draft {
    static constexpr int kMax     = 32;
    static constexpr int kMaxLong = kMaxVerifyRows - 1; // 191
    int     n = 0;
    int32_t token[kMaxLong]{};
    float   p[kMaxLong]{};        // chance of the token, given the ones before it
    int8_t  why[kMaxLong]{};
};

// Why a byte is in the draft. The chance of each reason starts from the table and is corrected inside the request.
enum Why : int8_t { kLiteral = 0, kSource = 4, kGuess = 7, kCount = 8, kSame = 11, kWord = 14, kEdit = 17, kWhys = 20, kSure = -1, kInside = -2 };
struct Params {
    int   min_match = 8;        // bytes that have to agree to set the cursor
    int   steal_match = 16;     // the same, if a cursor is set but lost
    float weight = 6.f;         // how many observations the table is worth
    uint32_t need = 16;         // bytes that have to agree in front of a value whose rule was never right before
    float inside = 0.985f;      // a token of a value, word or piece whose beginning was right
    float least = 0.20f;        // the draft ends where its chance falls below this
    bool  gutter = false;       // DS41_EDIT_COPY_GUTTER
    bool  json_escape = false;  // DS41_EDIT_COPY_JSON
    float p[kWhys] = {
        0.30f, 0.60f, 0.92f, 0.98f,  // copied token by agreement: < 16, < 32, < 96 bytes, more
        0.45f, 0.90f, 0.98f,         // field from the source by times the rule was right
        0.60f,                       // the same, first time
        0.30f, 0.90f, 0.98f,         // field that counts on
        0.60f, 0.75f, 0.90f,         // field that changed once and then stayed
        0.60f, 0.90f, 0.97f,         // word
        0.50f, 0.85f, 0.95f,         // piece
    };
};

class EditCopy {
public:
    explicit EditCopy(Tokenizer tk, Params p = {}) : tk_(tk), par_(p) {}

    // The prompt, then the tokens of the answer. They wait for catch_up(): not every request drafts from here.
    void store_prompt(const int32_t* ids, size_t n) { toks_.assign(ids, ids + n); prompt_ = n; }
    void store(int32_t id) { toks_.push_back(id); }
    bool has_prompt() const noexcept { return prompt_ != SIZE_MAX; }
    // Until all of them are done, propose() gives nothing. At most `most` tokens of the answer at once, or kPromptShare
    // times as many of the prompt: one of these costs that much less.
    static constexpr size_t kPromptShare = 100;
    void catch_up(size_t most = SIZE_MAX / kPromptShare) {
        size_t left = most * kPromptShare;
        if (prompt_ != SIZE_MAX && begs_.size() < prompt_) {
            const size_t pend = std::min(prompt_ - begs_.size(), left);
            reserve_for_tokens(pend);
        }
        while (true) {
            if (begs_.size() == prompt_ && answer_ == UINT32_MAX) answer_ = size();
            const size_t cost = answer_ == UINT32_MAX ? 1 : kPromptShare;
            if (begs_.size() == toks_.size() || left < cost) return;
            left -= cost;
            learn(toks_[begs_.size()]);
        }
    }
    // Advances at most `max_prompt` prompt tokens (if prompt indexing is still pending) and then
    // at most `max_answer` answer tokens. Returns the number of prompt tokens indexed.
    size_t catch_up_units(size_t max_prompt, size_t max_answer) {
        size_t prompt_done = 0u;
        size_t answer_done = 0u;
        if (prompt_ != SIZE_MAX && begs_.size() < prompt_ && max_prompt > 0u) {
            reserve_for_tokens(std::min(prompt_ - begs_.size(), max_prompt));
        }
        while (begs_.size() < toks_.size()) {
            if (begs_.size() == prompt_ && answer_ == UINT32_MAX) answer_ = size();
            if (answer_ == UINT32_MAX) {
                if (prompt_done >= max_prompt) break;
                learn(toks_[begs_.size()]);
                ++prompt_done;
            } else {
                if (answer_done >= max_answer) break;
                learn(toks_[begs_.size()]);
                ++answer_done;
            }
        }
        if (begs_.size() == prompt_ && answer_ == UINT32_MAX) answer_ = size();
        return prompt_done;
    }
    void append(int32_t id) { store(id); catch_up(); }
    // The answer starts here: what stands before may be a source of values.
    void begin_answer() { prompt_ = toks_.size(); catch_up(); }

    // Would the draft have had at least one in `n` tokens of the answer right?
    bool right_one_in(size_t n) const noexcept { return n * right_ >= begs_.size() - std::min(prompt_, begs_.size()); }

    const Cursor& cursor() const noexcept { return cur_; }
    uint32_t size() const noexcept { return static_cast<uint32_t>(text_.size()); }
    const std::vector<Event>& events() const noexcept { return ev_; }
    const std::vector<Edit>& edits() const noexcept { return edits_; }
    std::string_view view(uint32_t a, uint32_t n) const noexcept { return {reinterpret_cast<const char*>(text_.data()) + a, n}; }
    size_t prompt_tokens() const noexcept { return prompt_ == SIZE_MAX ? 0u : prompt_; }
    bool   is_caught_up() const noexcept { return begs_.size() == toks_.size(); }
    size_t pending_prompt_tokens() const noexcept {
        return (prompt_ != SIZE_MAX && begs_.size() < prompt_) ? (prompt_ - begs_.size()) : 0u;
    }
    size_t pending_answer_tokens() const noexcept {
        return (prompt_ != SIZE_MAX && begs_.size() >= prompt_ && toks_.size() > begs_.size())
            ? (toks_.size() - begs_.size()) : 0u;
    }
    size_t committed_answer_tokens() const noexcept { return begs_.size() > prompt_ ? begs_.size() - prompt_ : 0u; }

    // O(1) exact read-only precondition for propose() returning any token.
    // Returns false whenever no cursor is active (e.g. pure prose), allowing callers
    // to skip multi-split probing with zero allocations and zero cursor traversal.
    bool has_live_cursor() const noexcept {
        return (cur_.on && !(diff_hunk_ && diff_in_add_)) ||
               (par_.json_escape && jcur_.on && jst_.saw_esc) ||
               (par_.json_escape && scur_.on && !scur_.open && !src_dec_.empty());
    }

    // End of external/prior-phase copy sources:
    //   - Before `</think>` (or non-thinking): `answer_` (prompt only).
    //   - After `</think>`: `think_end_` (prompt + completed `<think>...</think>` block).
    uint32_t prior_phase_end() const noexcept {
        if (answer_ == UINT32_MAX) return 0u;
        return (think_end_ != UINT32_MAX && think_end_ > answer_) ? think_end_ : answer_;
    }

    // Minimum unbroken committed verbatim bytes from ONE contiguous prior-phase source span
    // before multi-slot (B >= 2) EditCopy / Wide-Verify may override ordinary CUDA-graph drafts.
    // Strictly above short cyclic templates (e.g. ~108 B `def clamp_NN` loops) and short
    // accidental matches, while unlocking cleanly on real file edits/rewrites and long
    // `<think>`->answer code blocks; immediately resets to 0 on any miss (`open == true`).
    static constexpr uint32_t kMultiMinLitBytes     = 128u;
    static constexpr uint32_t kMultiWideMinLitBytes = 160u;

    // O(1) read-only check: true when a live cursor is anchored in the prompt OR in a
    // completed `<think>...</think>` block (cross-phase copy), rather than self-copying
    // repetitive boilerplate inside the current generation phase.
    bool has_prior_phase_anchor() const noexcept {
        const uint32_t src_end = prior_phase_end();
        if (src_end == 0u) return false;
        if (cur_.on && !(diff_hunk_ && diff_in_add_) && cur_.h < src_end) return true;
        if (par_.json_escape && jcur_.on && jst_.saw_esc && jcur_.h < answer_) return true;
        if (par_.json_escape && scur_.on && !scur_.open && !src_dec_.empty()) return true;
        return false;
    }

    // O(1) read-only check for multi-slot (B >= 2) copy admission: requires an unbroken,
    // unambiguous (`!open && twins == 0`) committed verbatim run of at least `min_lit_bytes`
    // from a prior-phase source (prompt or completed `<think>`). Drops to false immediately
    // on any divergence so multi-slot batches return to fast CUDA-graph drafts on a miss.
    bool has_multi_confirmed_copy(uint32_t min_lit_bytes = kMultiMinLitBytes) const noexcept {
        const uint32_t src_end = prior_phase_end();
        if (src_end == 0u) return false;
        if (cur_.on && !cur_.open && cur_.twins == 0 && !(diff_hunk_ && diff_in_add_) &&
            cur_.h < src_end && cur_.lit >= min_lit_bytes) {
            return true;
        }
        if (par_.json_escape && jcur_.on && !jcur_.open && jst_.saw_esc && jcur_.twins == 0 &&
            jcur_.h < answer_ && jcur_.lit >= min_lit_bytes) {
            return true;
        }
        if (par_.json_escape && scur_.on && !scur_.open && scur_.twins == 0 &&
            !src_dec_.empty() && scur_.lit >= min_lit_bytes) {
            return true;
        }
        return false;
    }

    // O(1) read-only anchor/transform queries for wide-verify survival calibration and admission.
    bool has_strong_unique_anchor() const noexcept {
        if (cur_.on && !cur_.open && cur_.twins == 0 && cur_.lit >= 24u) return true;
        if (par_.json_escape && jcur_.on && !jcur_.open && jst_.saw_esc && jcur_.twins == 0 && jcur_.lit >= 24u) return true;
        if (par_.json_escape && scur_.on && !scur_.open && scur_.twins == 0 && scur_.lit >= 24u) return true;
        return false;
    }
    bool has_confirmed_wide_copy() const noexcept {
        if (cur_.on && !cur_.open && cur_.twins == 0 && (cur_.lit >= 32u || cur_.agreed >= 48u || right_ >= 24u)) return true;
        if (par_.json_escape && jcur_.on && !jcur_.open && jst_.saw_esc && jcur_.twins == 0 &&
            (jcur_.lit >= 32u || jcur_.agreed >= 48u || right_ >= 24u)) return true;
        if (par_.json_escape && scur_.on && !scur_.open && scur_.twins == 0 &&
            (scur_.lit >= 32u || scur_.agreed >= 48u || right_ >= 24u)) return true;
        return false;
    }
    bool has_prior_confirmed_copy() const noexcept {
        return right_ >= 24u || cur_.kept >= 48u ||
               (par_.json_escape && (jcur_.kept >= 48u || scur_.kept >= 48u)) ||
               has_confirmed_wide_copy();
    }
    bool has_active_transform() const noexcept {
        if (par_.json_escape && jcur_.on && jst_.saw_esc &&
            (!cur_.on || cur_.open || jcur_.agreed >= cur_.agreed)) return true;
        if (par_.json_escape && scur_.on && !scur_.open && (!cur_.on || cur_.open || scur_.agreed >= cur_.agreed)) return true;
        if (gutter_used_ || diff_hunk_) return true;
        for (const auto& ed : edits_) if (ed.ok >= 1u) return true;
        for (const auto& kv : subst_) if (kv.second.ok >= 1u) return true;
        return false;
    }

    // The next tokens of the answer, at most `cap`. With `ahead` they are the ones behind these tokens, if the answer
    // goes on with them.
    static constexpr int kWideMaxCap = 2047;

    Draft propose(int cap, const int32_t* ahead = nullptr, int n_ahead = 0,
                  bool prior_phase_only = false) const {
        Draft d{};
        cap = std::min(cap, Draft::kMaxLong);
        if (cap <= 0 || (begs_.size() != toks_.size() && !observing_)) return d;
        DraftSink dst{d.token, d.p, d.why, 0};
        propose_into(cap, ahead, n_ahead, dst, /*cap_weak_long=*/true, prior_phase_only);
        d.n = dst.n;
        return d;
    }

    // Bounded wide proposal adapter into caller-owned arrays (up to kWideMaxCap = 2047 tokens).
    // Reuses the exact same cursor, safe-cut, gutter, and JSON-escape matching logic as propose().
    // For cap <= Draft::kMax, produces identical tokens, probabilities, and reasons as propose().
    int propose_wide(int32_t* out_toks, float* out_probs, int cap,
                     int8_t* out_why = nullptr,
                     const int32_t* ahead = nullptr, int n_ahead = 0,
                     bool prior_phase_only = false) const {
        if (!out_toks || cap <= 0 || (begs_.size() != toks_.size() && !observing_)) return 0;
        if (n_ahead < 0 || (n_ahead > 0 && !ahead)) return 0;
        cap = std::min(cap, kWideMaxCap);
        DraftSink dst{out_toks, out_probs, out_why, 0};
        propose_into(cap, ahead, n_ahead, dst, /*cap_weak_long=*/false, prior_phase_only);
        return dst.n;
    }

private:
    struct DraftSink {
        int32_t* token = nullptr;
        float*   p     = nullptr;
        int8_t*  why   = nullptr;
        int      n     = 0;
    };

    static size_t generate_byte_limit(int cap, size_t given) noexcept {
        if (cap <= Draft::kMax) return static_cast<size_t>(cap) * 7u + 8u + given;
        return static_cast<size_t>(cap) * 12u + 16u + given;
    }
    int effective_gen_cap(const Cursor& committed_c, int cap, int n_ahead, bool cap_weak_long) const noexcept {
        const int weak = std::max(0, kv_layout::kMaxCopyK - std::max(0, n_ahead));
        if (!cap_weak_long || cap <= weak) return cap;
        // Crossing total K = n_ahead + draft > 15 enters staged-SWA (M >= 20) and exits the
        // M <= 16 fast paths. Require real committed copy evidence AFTER any control/DSML
        // framing tag (e.g. `<｜DSML｜ calls>`, `<｜DSML｜ invoke ...>`, `<｜DSML｜ parameter ...>`)
        // and BEFORE feeding unverified ahead tokens so repeated tool-call headers or
        // coincidental 8..47 B phrase/JSON matches never launch 62..131 ms misfires:
        //   1. Unbroken strong committed literal body match (>= 48 B after framing, ~12+ tokens), OR
        //   2. Established answer copy momentum (>= 16 copied tokens right + >= 24 B after framing).
        // Unproven matches stay capped at `weak` = max(0, 15 - n_ahead) on the fast M <= 16 path;
        // if that first probe succeeds, the very next step immediately unlocks full long copy.
        const uint32_t floor_pos = (answer_ != UINT32_MAX) ? std::max(answer_, framing_end_) : size();
        const uint32_t body_bytes = (size() >= floor_pos) ? (size() - floor_pos) : 0u;
        const uint32_t eff_lit = std::min(committed_c.lit, body_bytes);
        const uint32_t eff_agreed = std::min(committed_c.agreed, body_bytes);
        if (committed_c.on && !committed_c.open) {
            if (eff_lit >= 48u && eff_agreed >= 48u) return cap;
            if (right_ >= 16u && copies() && body_bytes >= 24u &&
                (eff_agreed >= 32u || (committed_c.kept >= 32u && body_bytes >= 32u) || eff_lit >= 24u)) {
                return cap;
            }
        }
        return weak;
    }
    void reserve_for_tokens(size_t n_add) {
        if (n_add == 0u) return;
        const size_t target_toks = begs_.size() + n_add;
        if (begs_.capacity() < target_toks) begs_.reserve(target_toks);
        if (prev_.capacity() < target_toks) prev_.reserve(target_toks);
        const size_t est_bytes = text_.size() + std::min<size_t>(n_add * 4u, 2u << 20);
        if (text_.capacity() < est_bytes) text_.reserve(est_bytes);
    }

    void propose_into(int cap, const int32_t* ahead, int n_ahead, DraftSink& dst,
                      bool cap_weak_long, bool prior_phase_only = false) const {
        const uint32_t src_end = prior_phase_only ? prior_phase_end() : UINT32_MAX;
        const bool raw_allowed =
            cur_.on && !(diff_hunk_ && diff_in_add_) && (!prior_phase_only || cur_.h < src_end);
        if (raw_allowed) {
            Overlay ov;
            View v{*this, &ov};
            Cursor c = cur_;
            bool ok = true;
            uint8_t esc_buf[kEscLen];
            for (int i = 0; i < n_ahead; ++i) {
                if (ahead[i] == tk_.eos) { ok = false; break; }
                const std::string_view tb = token_bytes(ahead[i], esc_buf);
                for (const char b : tb) {
                    ov.text.push_back(static_cast<uint8_t>(b)); ov.why.push_back(kSure); ov.kind.push_back(kSure);
                    feed(c, v, v.size() - 1, false);
                    if (!c.on || (prior_phase_only && c.h >= src_end)) { ok = false; break; }
                }
                if (!ok) break;
            }
            if (ok) {
                const size_t given = ov.text.size();
                const int gen_cap = effective_gen_cap(cur_, cap, n_ahead, cap_weak_long);
                if (gen_cap > 0) {
                    const size_t limit = generate_byte_limit(gen_cap, given);
                    ov.text.reserve(limit);
                    ov.why.reserve(limit);
                    ov.kind.reserve(limit);
                    generate(ov, c, limit, src_end);
                    if (ov.text.size() > given) tokenize(ov, given, ahead, n_ahead, gen_cap, dst);
                }
            }
        }
        const bool json_ready = par_.json_escape && jcur_.on && jst_.saw_esc;
        if (json_ready) {
            const bool prefer_json = !cur_.on || cur_.open || jcur_.agreed > cur_.agreed;
            if (dst.n < cap || prefer_json) {
                if (cap <= Draft::kMax) {
                    Draft jd{};
                    DraftSink jdst{jd.token, jd.p, jd.why, 0};
                    propose_json_into(cap, ahead, n_ahead, jdst, cap_weak_long);
                    if (jdst.n > dst.n || (prefer_json && jdst.n == dst.n && jdst.n > 0)) {
                        std::copy(jd.token, jd.token + jdst.n, dst.token);
                        if (dst.p) std::copy(jd.p, jd.p + jdst.n, dst.p);
                        if (dst.why) std::copy(jd.why, jd.why + jdst.n, dst.why);
                        dst.n = jdst.n;
                    }
                } else {
                    std::vector<int32_t> jtok(static_cast<size_t>(cap));
                    std::vector<float> jp(dst.p ? static_cast<size_t>(cap) : 0u);
                    std::vector<int8_t> jwhy(dst.why ? static_cast<size_t>(cap) : 0u);
                    DraftSink jdst{jtok.data(), dst.p ? jp.data() : nullptr, dst.why ? jwhy.data() : nullptr, 0};
                    propose_json_into(cap, ahead, n_ahead, jdst, cap_weak_long);
                    if (jdst.n > dst.n || (prefer_json && jdst.n == dst.n && jdst.n > 0)) {
                        std::copy(jtok.begin(), jtok.begin() + jdst.n, dst.token);
                        if (dst.p) std::copy(jp.begin(), jp.begin() + jdst.n, dst.p);
                        if (dst.why) std::copy(jwhy.begin(), jwhy.begin() + jdst.n, dst.why);
                        dst.n = jdst.n;
                    }
                }
            }
        }
        if (par_.json_escape && scur_.on && !scur_.open && !json_ready && !src_dec_.empty()) {
            const bool prefer_sdec = !cur_.on || cur_.open || scur_.agreed > cur_.agreed;
            if (dst.n < cap || prefer_sdec) {
                if (cap <= Draft::kMax) {
                    Draft sd{};
                    DraftSink sdst{sd.token, sd.p, sd.why, 0};
                    propose_src_dec_into(cap, ahead, n_ahead, sdst, cap_weak_long);
                    if (sdst.n > dst.n || (prefer_sdec && sdst.n == dst.n && sdst.n > 0)) {
                        std::copy(sd.token, sd.token + sdst.n, dst.token);
                        if (dst.p) std::copy(sd.p, sd.p + sdst.n, dst.p);
                        if (dst.why) std::copy(sd.why, sd.why + sdst.n, dst.why);
                        dst.n = sdst.n;
                    }
                } else {
                    std::vector<int32_t> stok(static_cast<size_t>(cap));
                    std::vector<float> sp(dst.p ? static_cast<size_t>(cap) : 0u);
                    std::vector<int8_t> swhy(dst.why ? static_cast<size_t>(cap) : 0u);
                    DraftSink sdst{stok.data(), dst.p ? sp.data() : nullptr, dst.why ? swhy.data() : nullptr, 0};
                    propose_src_dec_into(cap, ahead, n_ahead, sdst, cap_weak_long);
                    if (sdst.n > dst.n || (prefer_sdec && sdst.n == dst.n && sdst.n > 0)) {
                        std::copy(stok.begin(), stok.begin() + sdst.n, dst.token);
                        if (dst.p) std::copy(sp.begin(), sp.begin() + sdst.n, dst.p);
                        if (dst.why) std::copy(swhy.begin(), swhy.begin() + sdst.n, dst.why);
                        dst.n = sdst.n;
                    }
                }
            }
        }
    }
    void learn(int32_t id) { // the next token that waits
        observe(id);
        const uint32_t from = size();
        const std::string_view sv = tk_.text(tk_.ctx, id);
        if (!sv.empty()) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(sv.data());
            text_.insert(text_.end(), bytes, bytes + sv.size());
        } else {
            if (std::find(special_.begin(), special_.end(), id) == special_.end()) special_.push_back(id);
            const uint8_t esc[kEscLen] = {
                kEsc,
                static_cast<uint8_t>(0x80 | ((id >> 12) & 0x3F)),
                static_cast<uint8_t>(0x80 | ((id >> 6) & 0x3F)),
                static_cast<uint8_t>(0x80 | (id & 0x3F)),
            };
            text_.insert(text_.end(), esc, esc + kEscLen);
        }
        begs_.push_back(from);
        if (answer_ != UINT32_MAX) {
            if (id == tk_.think_end && think_end_ == UINT32_MAX) think_end_ = from;
            update_framing_boundary(from, sv.empty());
            if (diff_line_start_ == UINT32_MAX) diff_line_start_ = answer_;
            View v{*this, nullptr};
            for (uint32_t p = from; p < size(); ++p) {
                if (p == diff_line_start_ && diff_hunk_) {
                    const uint8_t b = text_[p];
                    if (b == '+') {
                        diff_in_add_ = true;
                        continue;
                    }
                    if (b == ' ' || b == '-') {
                        diff_in_add_ = false;
                        if (diff_saved_h_ > 0 && diff_saved_h_ < answer_) {
                            const uint32_t h = diff_saved_h_;
                            cur_.on = true; cur_.open = false; cur_.dirty = false; cur_.region = false;
                            cur_.lost = 0; cur_.twins = 0; cur_.edit = -1;
                            cur_.h = h; cur_.fo = p + 1; cur_.ft = h;
                            cur_.lit = std::max<uint32_t>(cur_.lit, 12u);
                            cur_.agreed = std::max<uint32_t>(cur_.agreed, 16u);
                            continue;
                        }
                    } else if (b != '\\') {
                        diff_in_add_ = false;
                    }
                }
                if (!(diff_hunk_ && diff_in_add_)) {
                    feed(cur_, v, p, true);
                }
                if (text_[p] == '\n') {
                    on_answer_line_end(diff_line_start_, p);
                    diff_line_start_ = p + 1;
                }
            }
            if (!(diff_hunk_ && diff_in_add_)) {
                maybe_set_cursor();
                if (cur_.on && !cur_.open && cur_.lit >= 4 && cur_.h <= answer_) {
                    last_good_h_ = cur_.h;
                    last_good_ans_ = size();
                } else if (last_good_h_ > 0 && (!cur_.on || (cur_.open && cur_.lost >= 2))) {
                    if (size() - last_good_ans_ <= 512u) {
                        try_local_reanchor(last_good_h_);
                    } else {
                        last_good_h_ = 0u;
                    }
                }
            }
            if (par_.json_escape) {
                learn_json(from, size());
                learn_src_dec(from, size());
            }
        }
        index_tail();
    }

    // A token without text (a special token of the chat format) is kEsc and three bytes with its number, six bits each: none of
    // them is kEsc. A word may hold that byte, too, so only an empty text tells a special token.
    static constexpr uint8_t kEsc = 0xFF;
    static constexpr size_t kEscLen = 4;
    std::string_view token_bytes(int32_t id, uint8_t (&esc)[kEscLen]) const {
        const std::string_view s = tk_.text(tk_.ctx, id);
        if (!s.empty()) return s;
        esc[0] = kEsc;
        esc[1] = static_cast<uint8_t>(0x80 | ((id >> 12) & 0x3F));
        esc[2] = static_cast<uint8_t>(0x80 | ((id >> 6) & 0x3F));
        esc[3] = static_cast<uint8_t>(0x80 | (id & 0x3F));
        return {reinterpret_cast<const char*>(esc), kEscLen};
    }
    struct Overlay {
        std::vector<uint8_t> text;
        std::vector<int8_t>  why;    // reason that starts at this byte, else kSure
        std::vector<int8_t>  kind;   // copied, by agreement so far, or kInside: the rest of a value, word or piece
        std::vector<Event>   ev;
        std::vector<std::pair<int32_t, int64_t>> num; // edits that counted on
        bool                 closed = false; // the text stops in front of a field, not in the middle of something
    };
    struct View { // the committed text and behind it the draft
        const EditCopy& e;
        Overlay* ov;
        uint32_t size() const noexcept { return e.size() + (ov ? static_cast<uint32_t>(ov->text.size()) : 0u); }
        uint8_t at(uint32_t i) const noexcept { return i < e.text_.size() ? e.text_[i] : ov->text[i - e.text_.size()]; }
        int32_t nev() const noexcept { return static_cast<int32_t>(e.ev_.size() + (ov ? ov->ev.size() : 0u)); }
        const Event& ev(int32_t i) const noexcept {
            const auto n = static_cast<int32_t>(e.ev_.size());
            return i < n ? e.ev_[static_cast<size_t>(i)] : ov->ev[static_cast<size_t>(i - n)];
        }
        int32_t event_at(uint32_t at) const noexcept { // events are in the order of their place
            int32_t lo = 0, hi = nev();
            while (lo < hi) { const int32_t m = (lo + hi) / 2; if (ev(m).at < at) lo = m + 1; else hi = m; }
            return lo < nev() && ev(lo).at == at ? lo : -1;
        }
        std::string str(uint32_t a, uint32_t b) const { std::string s; s.reserve(b - a); for (; a < b; ++a) s.push_back(static_cast<char>(at(a))); return s; }
        bool equal(uint32_t a, uint32_t b, uint32_t n) const noexcept { for (uint32_t i = 0; i < n; ++i) if (at(a + i) != at(b + i)) return false; return true; }
        bool ends_field(uint32_t p) const noexcept {
            const uint8_t c = at(p);
            return is_strong(c) || (p > 0 && ((c == ' ' && at(p - 1) == ':') || (c == ':' && is_strong(at(p - 1)))));
        }
    };

    // --- cursor ------------------------------------------------------------------------------------------------------
    // The byte at p was added to the answer.
    void feed(Cursor& c, View& v, uint32_t p, bool real) const {
        if (!c.on) return;
        follow(c, v, p, real);
        leave_number(c, v, p);
    }
    void leave_number(Cursor& c, const View& v, uint32_t p) const {
        if (!par_.gutter || v.at(p) != '\n') return;
        for (uint8_t i = 0; i < c.twins; ++i) c.twin[i] = behind_number(v, c.twin[i], p);
        const uint32_t h = behind_number(v, c.h, p);
        if (h != c.h) { c.h = c.ft = h; if (!v.ov) const_cast<EditCopy*>(this)->gutter_used_ = true; }
    }
    void follow(Cursor& c, View& v, uint32_t p, bool real) const {
        const uint8_t b = v.at(p);
        if (c.twins) follow_twins(c, v, p);
        if (!c.open) {
            if (c.h < p && v.at(c.h) == b) {
                if (real && !edits_.empty()) edits_not_followed(v, p, c.h);
                if (real && !subst_.empty() && !is_word(b) && c.lit > 0) const_cast<EditCopy*>(this)->word_kept(v, p);
                agree(c, v, p, c.h, real);
                if (c.region) realign(c, v, p, real);
                return;
            }
            if (follow_edit(c, v, p, real)) return;
            uint32_t back = 0;
            while (p - back > c.fo && is_word(v.at(p - back - 1))) ++back;
            c.open = c.dirty = true;
            c.wo = p - back; c.wt = c.h - back; c.before = c.lit - std::min(c.lit, back); c.lit = 0; c.pending = false;
            c.kept = c.agreed; c.agreed = 0; c.twins = 0;
            if (!c.region) { c.region = true; c.ro = c.wo; c.rt = c.wt; c.rbefore = c.before; c.tries = 0; }
        } else if (c.edit >= 0) {
            if (follow_edit(c, v, p, real)) return;
            c.kept = c.agreed; c.agreed = 0;
        }
        ++c.lost;
        if (p - c.wo > 400) { c.on = false; return; }
        if (!line_up(c, v, p, real)) realign(c, v, p, real);
    }
    // The text went on as some of the places did, so these are left. The cursor changes over to one if its own is not.
    static void follow_twins(Cursor& c, const View& v, uint32_t p) {
        uint8_t n = 0;
        for (uint8_t i = 0; i < c.twins; ++i) if (c.twin[i] < p && v.at(c.twin[i]) == v.at(p)) c.twin[n++] = c.twin[i];
        c.twins = n;
        if (n > 0 && !c.open && v.at(c.h) != v.at(p)) { c.ft += c.twin[0] - c.h; c.h = c.twin[0]; --c.twins; std::copy(c.twin + 1, c.twin + n, c.twin); }
        for (uint8_t i = 0; i < c.twins; ++i) ++c.twin[i];
    }
    bool twins_differ(const Cursor& c, const View& v) const {
        for (uint8_t i = 0; i < c.twins; ++i) if (c.twin[i] >= v.size() || v.at(c.twin[i]) != v.at(c.h)) return true;
        return false;
    }
    void agree(Cursor& c, View& v, uint32_t p, uint32_t h, bool real) const {
        if (p == c.fo && v.at(p) == ' ') { ++c.fo; ++c.ft; }
        else if (v.ends_field(p)) close_field(c, v, p, h, real);
        c.h = h + 1; ++c.lit; ++c.agreed;
        // Post-single-edit fast recovery (committed bytes only): when the cursor lined back up
        // after a long confirmed verbatim span (c.kept >= 64) and 4 consecutive committed bytes
        // match source verbatim, restore confirmed agreement up to 96 bytes and consume c.kept
        // so it can never be double-counted or resurrected during speculative overlay generation.
        if (real && c.kept >= 64u && c.lit == 4u && c.agreed < c.kept) {
            c.agreed = std::max(c.agreed, std::min<uint32_t>(c.kept, 96u));
            c.kept = 0u;
        }
        if (c.lit >= kAgree && c.pending) { c.pending = false; if (real) const_cast<EditCopy*>(this)->learn_difference(v, c); }
        if (c.lit >= 12) { c.region = false; c.lost = 0; }
    }
    // Line numbers of a tool: `     12\ttext`, `12: text`, `12:text`, `00012| text`.
    struct Gutter { uint32_t number = 0, text = 0; std::string_view sep; }; // where the text begins; no `sep`: no number
    static Gutter gutter(const View& v, uint32_t line, uint32_t end) noexcept {
        uint32_t i = line, n = 0;
        while (i < end && i - line < 8 && v.at(i) == ' ') ++i;
        const uint32_t digits = i;
        for (; i < end && i - digits < 9 && is_digit(v.at(i)); ++i) n = n * 10 + (v.at(i) - '0');
        if (i == digits) return {};
        for (const std::string_view sep : {"\t", "→", ":", "| ", " | "}) {
            uint32_t k = 0;
            while (k < sep.size() && i + k < end && v.at(i + k) == static_cast<uint8_t>(sep[k])) ++k;
            if (k == sep.size()) return {n, i + k, sep};
        }
        return {};
    }
    // The line of the answer ends at p, and the prompt goes on with the line `next`: behind its number, if the numbers count on
    // there and the line of the answer has none.
    uint32_t behind_number(const View& v, uint32_t next, uint32_t p) const noexcept {
        if (next == 0 || next >= answer_ || text_[next - 1] != '\n') return next;
        const Gutter b = gutter(v, next, answer_);
        if (b.sep.empty()) return next;
        const uint32_t line = line_start(next - 1);
        const Gutter a = starts_line(line) ? gutter(v, line, next) : Gutter{};
        if (a.sep != b.sep || a.number + 1 != b.number) return next;
        uint32_t own = p;
        while (own > answer_ && p - own < kLine && v.at(own - 1) != '\n') --own;
        if (gutter(v, own, p).sep == b.sep) return next;
        // `12: text`, or `12:text` with text that is indented? Then the line of the answer is indented as much.
        const auto indent = [&](uint32_t i) { uint32_t n = 0; while (i + n < v.size() && v.at(i + n) == ' ') ++n; return n; };
        const bool space = b.sep == ":" && a.text < answer_ && b.text < answer_ &&
                           v.at(a.text) == ' ' && v.at(b.text) == ' ' && indent(own) != indent(a.text);
        return b.text + (space ? 1u : 0u);
    }
    // A difference ends where the word or the field ends on both sides.
    bool line_up(Cursor& c, View& v, uint32_t p, bool real) const {
        const uint8_t b = v.at(p);
        if (is_word(b)) return false;
        uint32_t t = c.wt;
        while (t < p && is_word(v.at(t))) ++t;
        if (t < p && v.at(t) == b && (t > c.wt || p > c.wo)) {
            if (known_word(v, c.wt, t, c.wo, p)) c.agreed += c.kept;
            c.pending = c.before >= kAgree;
            c.pt = c.wt; c.pt1 = t; c.po = c.wo; c.po1 = p;
        } else {
            if (!is_strong(b)) return false;
            t = c.wt;
            while (t < p && t - c.wt < 160 && v.at(t) != b && v.at(t) != '\n') ++t;
            if (t >= p || v.at(t) != b) return false;
        }
        c.open = false; c.lit = 0; ++c.tries;
        agree(c, v, p, t, real);
        return true;
    }
    // The last eight bytes stand a little further on in the earlier text: go there and learn what was put in or left out.
    void realign(Cursor& c, View& v, uint32_t p, bool real) const {
        constexpr uint32_t kReach = 400;
        constexpr uint32_t kFirst = 6; // text that goes on right where the difference began
        const uint32_t kSame = c.open ? 8 : 12;
        if (!c.region || (!c.open && c.tries < 2) || p + 1 < c.ro + kFirst) return;
        const uint32_t end = p + 1, last = std::min(c.rt < answer_ && answer_ <= p ? answer_ : p, c.rt + kReach);
        if (c.open && c.wo == c.ro && word_begun(v, c.wt, c.wo, end)) return;
        bool word = false;
        for (uint32_t i = end - kFirst; i < end; ++i) word |= is_alpha(v.at(i));
        if (!word) return;
        const uint8_t last_b = v.at(p);
        if (!v.ov && last <= text_.size() && end <= text_.size()) {
            const uint8_t* const base = text_.data();
            const uint8_t* const needle = base + end - kFirst;
            uint32_t needle4 = 0u;
            std::memcpy(&needle4, needle + (kFirst - 4u), 4u);
            uint32_t scan = c.rt + kFirst - 1u;
            while (scan < last) {
                const void* found = std::memchr(base + scan, last_b, static_cast<size_t>(last - scan));
                if (!found) break;
                const uint32_t pos = static_cast<uint32_t>(static_cast<const uint8_t*>(found) - base);
                scan = pos + 1u;
                const uint32_t e = pos + 1u;
                uint32_t cand4 = 0u;
                std::memcpy(&cand4, base + e - 4u, 4u);
                if (cand4 != needle4) continue;
                if (std::memcmp(base + e - kFirst, needle, kFirst) != 0) continue;
                uint32_t m = kFirst;
                while (end - m > c.ro && e - m > c.rt && base[end - m - 1] == base[e - m - 1]) ++m;
                if (e - m == c.rt && end - m > c.ro && !is_word(base[end - m - 1]) ? m < (c.open ? kFirst : kSame) : m < kSame + (e - m - c.rt) / 32) continue;
                if (!c.open && e == c.h) return;
                c.pt = c.rt; c.pt1 = e - m; c.po = c.ro; c.po1 = end - m;
                const bool one = c.tries == 0 || c.pt == c.pt1 || c.po == c.po1; // a single difference explains it
                if (real && one && c.rbefore >= kAgree) const_cast<EditCopy*>(this)->learn_difference(v, c);
                put_cursor(c, v, end, e, m);
                return;
            }
            return;
        }
        for (uint32_t e = c.rt + kFirst; e <= last; ++e) {
            if (v.at(e - 1) != last_b || !v.equal(e - kFirst, end - kFirst, kFirst)) continue;
            uint32_t m = kFirst;
            while (end - m > c.ro && e - m > c.rt && v.at(end - m - 1) == v.at(e - m - 1)) ++m;
            if (e - m == c.rt && end - m > c.ro && !is_word(v.at(end - m - 1)) ? m < (c.open ? kFirst : kSame) : m < kSame + (e - m - c.rt) / 32) continue;
            if (!c.open && e == c.h) return;
            c.pt = c.rt; c.pt1 = e - m; c.po = c.ro; c.po1 = end - m;
            const bool one = c.tries == 0 || c.pt == c.pt1 || c.po == c.po1; // a single difference explains it
            if (real && one && c.rbefore >= kAgree) const_cast<EditCopy*>(this)->learn_difference(v, c);
            put_cursor(c, v, end, e, m);
            return;
        }
    }
    static void put_cursor(Cursor& c, const View& v, uint32_t end, uint32_t at, uint32_t match) {
        c.on = true; c.open = c.dirty = c.region = c.pending = false; c.lost = 0; c.edit = -1; c.twins = 0;
        c.h = at; c.lit = c.agreed = match; c.kept = 0;
        uint32_t back = 0;
        while (back < match && !v.ends_field(end - back - 1)) ++back;
        if (back > 0 && v.at(end - back) == ' ') --back;
        c.fo = end - back; c.ft = at - back;
    }

    // The field [fo, p) of the answer stood in for [ft, q) of the earlier text.
    void close_field(Cursor& c, View& v, uint32_t p, uint32_t q, bool real) const {
        const uint32_t fo = c.fo, ft = c.ft;
        const bool dirty = c.dirty;
        c.fo = p + 1; c.ft = q + 1; c.dirty = false;
        if (p <= fo || q <= ft || p - fo > 160 || q - ft > 160) return;
        const int32_t prev = v.event_at(ft);
        if (!dirty && prev < 0) return;
        Event e{};
        e.at = fo; e.len = p - fo; e.prev = prev;
        read_number(v, fo, p, e);
        Event was{}; // the field of the earlier text, which may have no event yet
        if (prev >= 0) was = v.ev(prev); else { was.at = ft; was.len = q - ft; read_number(v, ft, q, was); }
        const bool same = e.len == was.len && v.equal(e.at, was.at, e.len);
        e.same_ok = same ? bump(was.same_ok) : 0;
        if (e.is_num && was.is_num) {
            e.stride = e.num - was.num; e.has_stride = e.stride != 0;
            e.count_ok = was.has_stride && was.stride == e.stride ? bump(was.count_ok) : 0;
        }
        uint32_t s, n;
        if (was.has_src && source_of(c, v, was, s, n) && n == e.len && v.equal(s, e.at, n)) {
            e.has_src = e.has_src0 = true; e.src = s; e.src0 = was.src; e.rule = was.rule; e.src_ok = bump(was.src_ok);
        } else if (real) {
            learn_source(c, v, e, was);
        }
        if (dirty && (e.src_ok || e.count_ok || e.same_ok)) { c.agreed += c.kept; c.kept = 0; }
        if (v.ov) v.ov->ev.push_back(e); else const_cast<EditCopy*>(this)->ev_.push_back(e);
        if (e.has_src && e.has_src0 && e.src != e.src0) c.anchor = v.nev() - 1;
    }
    static bool has_word(const View& v, uint32_t a, uint32_t b) noexcept { for (; a < b; ++a) if (is_word(v.at(a))) return true; return false; }
    static void read_number(const View& v, uint32_t a, uint32_t b, Event& e) noexcept {
        if (b <= a || b - a > 12) return;
        int64_t x = 0;
        for (uint32_t i = a; i < b; ++i) { if (!is_digit(v.at(i))) return; x = x * 10 + (v.at(i) - '0'); }
        e.is_num = true; e.num = x;
    }

    // --- values from the source --------------------------------------------------------------------------------------
    struct Place { uint32_t line = 0; uint8_t delim = 0; int col = 0; uint8_t end = 0; bool ok = false; };
    // Searches stay near the last place, so a long prompt costs no more than a short one.
    static constexpr uint32_t kNear = 16000, kLine = 2000;
    uint32_t line_start(uint32_t s) const noexcept { // or a place more than kLine bytes in front
        const uint32_t stop = s > kLine + 1 ? s - kLine - 1 : 0;
        while (s > stop && text_[s - 1] != '\n' && text_[s - 1] != 0xFF) --s;
        return s;
    }
    bool starts_line(uint32_t s) const noexcept { return s == 0 || text_[s - 1] == '\n' || text_[s - 1] == 0xFF; }
    // Column of the value [s, s + n) of the source.
    Place place_of(uint32_t s, uint32_t n) const noexcept {
        Place r{};
        r.line = line_start(s);
        if (s - r.line > kLine || s + n > answer_) return r;
        const uint8_t right = s + n < answer_ ? text_[s + n] : static_cast<uint8_t>('\n');
        uint32_t l = s;
        while (l > r.line && text_[l - 1] == ' ') --l;
        if (l == r.line) r.delim = right == ' ' && s + n + 1 < answer_ && is_strong(text_[s + n + 1]) ? text_[s + n + 1] : right;
        else if (is_strong(text_[l - 1])) r.delim = text_[l - 1];
        else if (l < s) r.delim = ' ';
        else return r;
        if (r.delim == '\n') r.delim = 0; // the whole line
        for (uint32_t i = r.line; i < s; ++i) r.col += r.delim != 0 && text_[i] == r.delim;
        r.end = right;
        r.ok = true;
        return r;
    }
    // `line` comes from line_start(). Backward it stops at a line that begins further in front.
    bool move_lines(uint32_t& line, int d) const noexcept {
        const uint32_t from = line;
        for (; d > 0; --d) {
            while (line < answer_ && line - from <= kNear && text_[line] != '\n') ++line;
            if (line >= answer_ || line - from > kNear) return false;
            ++line;
        }
        for (; d < 0 && starts_line(line); ++d) { if (line == 0 || from - line > kNear) return false; line = line_start(line - 1); }
        return line < answer_;
    }
    int lines_between(uint32_t a, uint32_t b) const noexcept { // lines from the line of a to the line of b
        const bool neg = a > b;
        if (neg) std::swap(a, b);
        if (b - a > kNear) return 1 << 20;
        int n = 0;
        for (uint32_t i = a; i < b; ++i) n += text_[i] == '\n';
        return neg ? -n : n;
    }
    bool field_in_line(uint32_t line, const Place& pl, uint32_t& s, uint32_t& n) const noexcept { // n = kEnd: no such column
        const uint32_t stop_at = answer_ - line > kNear ? line + kNear : answer_; // `line` is the start of a line
        uint32_t i = line;
        for (int c = 0; c < pl.col; ++i) {
            if (i >= stop_at || text_[i] == '\n' || text_[i] == 0xFF) { n = kEnd; return false; }
            c += text_[i] == pl.delim;
        }
        while (i < stop_at && text_[i] == ' ') ++i;
        uint32_t e = i;
        const uint8_t stop = pl.end == ' ' && pl.delim != ' ' ? pl.delim : pl.end;
        while (e < stop_at && text_[e] != '\n' && text_[e] != stop && text_[e] != 0xFF) ++e;
        if (e == stop_at && stop_at < answer_) return false; // its end is not in reach
        while (e > i && text_[e - 1] == ' ') --e;
        if (e == i || e - i > 160) return false;
        s = i; n = e - i;
        return true;
    }
    // The text in front of the value that names it, for example `"city": "`.
    bool key_of(uint32_t s, uint32_t& k0) const noexcept {
        uint32_t k = s; int words = 0;
        while (k > 0 && s - k < 32) {
            const uint8_t c = text_[k - 1];
            if (c == '\n' || c == 0xFF || (words >= 2 && (c == ',' || c == '{' || c == ';' || c == '|' || c == '(' || c == '['))) break;
            words += is_word(c); --k;
        }
        k0 = k;
        return words >= 2;
    }
    bool field_at_key(uint32_t s, const Event& was, uint32_t& n) const noexcept {
        const uint32_t r = was.src + was.len;
        if (r + 1 >= answer_) return false;
        const uint8_t r0 = text_[r], r1 = text_[r + 1];
        uint32_t e = s;
        while (e < answer_ && e - s < 160 && !(text_[e] == r0 && (is_strong(r0) || (e + 1 < answer_ && text_[e + 1] == r1)))) {
            if ((text_[e] == '\n' && r0 != '\n') || text_[e] == 0xFF) return false;
            ++e;
        }
        if (e == s || e >= answer_ || e - s >= 160) return false;
        n = e - s;
        return true;
    }
    static constexpr uint32_t kEnd = UINT32_MAX; // the source has no further record
    // Where the rule of `was` finds the next value.
    bool source_of(const Cursor& c, const View& v, const Event& was, uint32_t& s, uint32_t& n) const {
        n = 0;
        if (!was.has_src || was.rule == Rule::kNone) return false;
        const Event* a = c.anchor >= 0 ? &v.ev(c.anchor) : nullptr;
        if (a && was.at + was.len > a->at) a = nullptr; // the field after the last one of a record leads the next one
        return next_source(was, a, s, n);
    }
    // `a` is a field that already changed: it went from src0 to src.
    bool next_source(const Event& was, const Event* a, uint32_t& s, uint32_t& n) const {
        if (was.rule == Rule::kColumn) {
            const Place pl = place_of(was.src, was.len);
            if (!pl.ok) return false;
            uint32_t line = pl.line; int d = 1;
            if (a) { d = lines_between(a->src0, was.src); line = line_start(a->src); if (d > 400 || d < -400) return false; }
            if (!move_lines(line, d)) { n = kEnd; return false; }
            if (!starts_line(line)) { n = 0; return false; } // no column can be counted
            return field_in_line(line, pl, s, n);
        }
        uint32_t k0;
        if (!key_of(was.src, k0)) return false;
        const uint32_t kn = was.src - k0;
        const std::string_view key = view(k0, kn);
        uint32_t from = was.src; int m = 1; bool fwd = true;
        if (a) { // as many keys away from the new place as it was from the old one
            fwd = was.src >= a->src0; m = 0;
            const uint32_t lo = std::min(was.src, a->src0), hi = std::max(was.src, a->src0);
            if (hi - lo > kNear) return false;
            const std::string_view part = view(lo >= kn ? lo - kn + 1 : 0, hi - (lo >= kn ? lo - kn + 1 : 0));
            for (size_t i = part.find(key); i != std::string_view::npos; i = part.find(key, i + 1)) ++m;
            from = a->src;
            if (!fwd) ++m;
        }
        if (m == 0) return false;
        // Forward from the first key whose value starts behind `from`, backward from `from`.
        const uint32_t lo = fwd ? (from >= kn ? from - kn + 1 : 0) : from > kNear ? from - kNear : 0;
        const std::string_view part = view(lo, fwd ? std::min(answer_ - lo, kNear + kn) : std::min(answer_, from + kn - 1) - lo);
        size_t at = fwd ? part.find(key) : part.rfind(key);
        for (int i = 1; i < m && at != std::string_view::npos; ++i) at = fwd ? part.find(key, at + 1) : at == 0 ? std::string_view::npos : part.rfind(key, at - 1);
        if (at == std::string_view::npos) { if (fwd) n = kEnd; return false; }
        s = lo + static_cast<uint32_t>(at) + kn;
        return field_at_key(s, was, n);
    }
    // Finds where the source has the value of `e`, and which rule leads there from the value before.
    void learn_source(const Cursor& c, const View& v, Event& e, const Event& was) const {
        if (answer_ == 0 || e.same_ok || !has_word(v, e.at, e.at + e.len)) return;
        // Skip expensive source-word scans on unestablished cursors that have already lost alignment.
        if (c.lost > 4u && c.kept < 8u && c.agreed < 8u && !was.has_src) return;
        const Event* a = c.anchor >= 0 ? &v.ev(c.anchor) : nullptr;
        if (a && was.at + was.len > a->at) a = nullptr;
        uint32_t s, n;
        std::vector<uint32_t> at;
        if (was.has_src) at.push_back(was.src); else occurrences(v.str(was.at, was.at + was.len), 32, at);
        for (const Rule rule : {Rule::kColumn, Rule::kKey})
            for (int with = a ? 1 : 0; with >= 0; --with)
                for (const uint32_t o : at) {
                    Event w = was; w.src = o; w.rule = rule;
                    if (!next_source(w, with ? a : nullptr, s, n) || n != e.len || !v.equal(s, e.at, n)) continue;
                    e.has_src = e.has_src0 = true; e.src = s; e.src0 = o; e.rule = rule;
                    e.src_ok = was.has_src && was.rule == rule ? bump(was.src_ok) : 1;
                    return;
                }
        if (!was.has_src) return;
        // A record was left out: the value stands further on in the same column or behind the same key.
        const Place pl = place_of(was.src, was.len);
        at.clear();
        occurrences(v.str(e.at, e.at + e.len), 64, at);
        uint32_t k0 = 0, k1;
        if (was.rule == Rule::kKey && !key_of(was.src, k0)) return;
        for (const bool fwd : {true, false})
            for (const uint32_t x : at) {
                if ((x > was.src) != fwd) continue;
                if (was.rule == Rule::kColumn) { const Place q = place_of(x, e.len); if (!q.ok || q.delim != pl.delim || q.col != pl.col) continue; }
                else if (!key_of(x, k1) || x - k1 != was.src - k0 || !v.equal(k0, k1, x - k1)) continue;
                e.has_src = e.has_src0 = true; e.src = x; e.src0 = was.src; e.rule = was.rule; e.src_ok = was.src_ok / 2;
                return;
            }
    }
    // Where the prompt has `val` as a whole word or more: the last `cap` places, in order.
    void occurrences(const std::string& val, size_t cap, std::vector<uint32_t>& out) const {
        uint32_t a = 0; // the first word of the value
        while (a < val.size() && !is_word(static_cast<uint8_t>(val[a]))) ++a;
        uint32_t b = a;
        while (b < val.size() && is_word(static_cast<uint8_t>(val[b]))) ++b;
        if (a == b) return;
        ensure_words_indexed();
        if (word_head_.empty()) return;
        int walked = 0;
        for (int32_t i = word_head_[word_hash(reinterpret_cast<const uint8_t*>(val.data()) + a, b - a) & word_mask_]; i >= 0 && walked < 256 && out.size() < cap; i = words_[static_cast<size_t>(i)].prev, ++walked) {
            const uint32_t at = words_[static_cast<size_t>(i)].at;
            if (at < a || at - a + val.size() > answer_ || std::memcmp(text_.data() + at - a, val.data(), val.size()) != 0) continue;
            const uint32_t end = at - a + static_cast<uint32_t>(val.size());
            if (end < answer_ && is_word(text_[end]) && is_word(static_cast<uint8_t>(val.back()))) continue;
            out.push_back(at - a);
        }
        std::reverse(out.begin(), out.end());
    }
    struct Word { uint32_t at; int32_t prev; };
    static constexpr uint32_t kMinWordBuckets = 1u << 8;
    static constexpr uint32_t kWordBuckets    = 1u << 16;
    static uint32_t word_hash(const uint8_t* p, uint32_t n) noexcept { uint64_t h = n; for (uint32_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ULL; return static_cast<uint32_t>((h * 0x9E3779B97F4A7C15ULL) >> 48); }
    // Lazily indexes prompt words on first occurrences() call (only triggered when a changing field seeks a source).
    void ensure_words_indexed() const {
        const uint32_t limit = (answer_ != UINT32_MAX) ? answer_ : size();
        if (limit == 0u || (!word_head_.empty() && words_read_ >= limit)) return;
        if (word_head_.empty()) {
            uint32_t nb = kMinWordBuckets;
            const uint32_t est_words = limit / 5u + 1u;
            while (nb < kWordBuckets && nb < est_words) nb <<= 1u;
            word_head_.assign(nb, -1);
            word_mask_ = nb - 1u;
        }
        for (; words_read_ < limit; ++words_read_) {
            if (is_word(text_[words_read_])) continue;
            if (words_read_ > word_from_) {
                int32_t& h = word_head_[word_hash(text_.data() + word_from_, words_read_ - word_from_) & word_mask_];
                words_.push_back({word_from_, h});
                h = static_cast<int32_t>(words_.size()) - 1;
            }
            word_from_ = words_read_ + 1;
        }
    }

    // --- what is learned from a difference between text that agrees ---------------------------------------------------
    static constexpr uint32_t kAgree = 8;
    void learn_difference(const View& v, const Cursor& c) {
        bool word = c.pt1 > c.pt && c.po1 > c.po;
        for (uint32_t i = c.po; i < c.po1 && word; ++i) word = is_word(v.at(i));
        for (uint32_t i = c.pt; i < c.pt1 && word; ++i) word = is_word(v.at(i));
        if (word) learn_word(v, c.pt, c.pt1, c.po, c.po1); else learn_edit(v, c.po, c.po1, c.pt, c.pt1);
    }
    // A word that is always replaced.
    struct Subst { std::string to; uint8_t ok = 0; };
    void learn_word(const View& v, uint32_t a, uint32_t b, uint32_t a2, uint32_t b2) {
        if (b - a > 48 || b2 - a2 > 48 || is_digit(v.at(a))) return;
        std::string to = v.str(a2, b2);
        auto& s = subst_[v.str(a, b)];
        if (s.to == to) s.ok = bump(s.ok); else { s.to = std::move(to); s.ok = 0; }
    }
    bool known_word(const View& v, uint32_t a, uint32_t b, uint32_t a2, uint32_t b2) const {
        if (subst_.empty() || b <= a || b2 <= a2) return false;
        const auto it = subst_.find(v.str(a, b));
        return it != subst_.end() && it->second.to == v.str(a2, b2);
    }
    // Is [a2, b2) the beginning of what the word at `a` is replaced by?
    const Subst* word_begun(const View& v, uint32_t a, uint32_t a2, uint32_t b2, uint32_t* word_end = nullptr) const {
        if (subst_.empty()) return nullptr;
        uint32_t e = a;
        while (e < b2 && e - a < 49 && is_word(v.at(e))) ++e;
        const auto it = subst_.find(v.str(a, e));
        if (it == subst_.end() || it->second.to.size() < b2 - a2 || it->second.to.compare(0, b2 - a2, v.str(a2, b2)) != 0) return nullptr;
        if (word_end) *word_end = e;
        return &it->second;
    }
    void word_kept(const View& v, uint32_t p) { // the word that ends in front of p was copied as it is
        uint32_t a = p;
        while (a > 0 && p - a < 49 && is_word(v.at(a - 1))) --a;
        if (a < p) subst_.erase(v.str(a, p));
    }

    // --- pieces that are put in, left out or replaced ----------------------------------------------------------------
    static bool find_number(const std::string& s, int& at, int& len, int64_t& num) {
        for (size_t i = 0; i < s.size(); ++i) {
            if (!is_digit(static_cast<uint8_t>(s[i]))) continue;
            size_t e = i; num = 0;
            while (e < s.size() && e - i < 12 && is_digit(static_cast<uint8_t>(s[e]))) num = num * 10 + (s[e++] - '0');
            at = static_cast<int>(i); len = static_cast<int>(e - i);
            return true;
        }
        return false;
    }
    static std::string shape(const std::string& s) { std::string o; for (const char c : s) { if (!is_digit(static_cast<uint8_t>(c))) o += c; else if (o.empty() || o.back() != '\x01') o += '\x01'; } return o; }
    void learn_edit(const View& v, uint32_t a2, uint32_t b2, uint32_t a, uint32_t b) { // [a, b) became [a2, b2)
        if (b - a > 40 || b2 - a2 > 40 || (a == b && a2 == b2) || a2 == 0) return;
        Edit x{};
        x.left = v.at(a2 - 1); x.right = v.at(b);
        if (is_word(x.left)) return;
        const std::string from = v.str(a, b);
        x.from = shape(from); x.to = v.str(a2, b2);
        x.any_right = !x.from.empty() || x.left == '\n';
        int at, len; int64_t n;
        if (find_number(x.to, x.num_at, x.num_len, x.num) && find_number(from, at, len, n)) x.num_from_src = n == x.num;
        for (Edit& o : edits_)
            if (o.left == x.left && o.from == x.from && (o.any_right || o.right == x.right) && shape(o.to) == shape(x.to)) {
                confirm(o, x.num);
                o.to = x.to; o.num_at = x.num_at; o.num_len = x.num_len; o.num_from_src = x.num_from_src;
                return;
            }
        if (edits_.size() >= 12) edits_.erase(edits_.begin());
        edits_.push_back(std::move(x));
        if (cur_.edit >= 0) cur_.edit = -1;
    }
    static void confirm(Edit& o, int64_t num) {
        o.ok = bump(o.ok); o.bad = 0;
        if (o.num_at >= 0 && num != o.num) { o.stride = num - o.num; o.has_stride = true; }
        o.num = num;
    }
    // Would edit x change the earlier text at h, with the answer ending in front of p? `skip` bytes make place for `to`.
    bool applies(const View& v, const Edit& x, uint32_t p, uint32_t h, uint32_t& skip, int64_t& num) const {
        if (p == 0 || h == 0 || h >= p || v.at(p - 1) != x.left || x.bad > x.ok + 1) return false;
        uint32_t i = h; bool have = false;
        num = 0;
        for (const char c : x.from) {
            if (i >= p) return false;
            if (c != '\x01') { if (v.at(i++) != static_cast<uint8_t>(c)) return false; continue; }
            if (!is_digit(v.at(i))) return false;
            int64_t n = 0;
            while (i < p && is_digit(v.at(i)) && n < (int64_t{1} << 50)) n = n * 10 + (v.at(i++) - '0');
            if (!have) { num = n; have = true; }
        }
        if (i >= p || (!x.any_right && v.at(i) != x.right)) return false;
        if (x.from.empty() && v.at(i) == '\n' && x.left == '\n') return false; // nothing to number on an empty line
        skip = i - h;
        return true;
    }
    static std::string edited(const Edit& x, int64_t last, int64_t src_num) {
        std::string to = x.to;
        if (x.num_at < 0) return to;
        std::string n = std::to_string(x.num_from_src ? src_num : last + x.stride);
        if (x.to[static_cast<size_t>(x.num_at)] == '0' && n.size() < static_cast<size_t>(x.num_len)) n.insert(0, static_cast<size_t>(x.num_len) - n.size(), '0');
        else if (x.num_at > 0 && x.to[static_cast<size_t>(x.num_at) - 1] == ' ' && n.size() > static_cast<size_t>(x.num_len)) { to.erase(static_cast<size_t>(x.num_at) - 1, 1); return to.replace(static_cast<size_t>(x.num_at) - 1, static_cast<size_t>(x.num_len), n); }
        return to.replace(static_cast<size_t>(x.num_at), static_cast<size_t>(x.num_len), n);
    }
    static constexpr int32_t kClash = -2; // two edits want different things here
    int32_t edit_at(const View& v, uint32_t p, uint32_t h, uint32_t& skip, std::string& to) const {
        int32_t found = -1;
        for (int32_t i = static_cast<int32_t>(edits_.size()) - 1; i >= 0; --i) {
            const Edit& x = edits_[static_cast<size_t>(i)];
            int64_t num, last = x.num;
            uint32_t len;
            if (!applies(v, x, p, h, len, num)) continue;
            if (v.ov) for (const auto& [k, n] : v.ov->num) if (k == i) last = n;
            std::string t = edited(x, last, num);
            if (found >= 0) { if (len != skip || t != to) return kClash; continue; }
            found = i; skip = len; to = std::move(t);
        }
        return found;
    }
    void edits_not_followed(const View& v, uint32_t p, uint32_t h) const {
        uint32_t skip; int64_t num;
        for (auto& x : const_cast<EditCopy*>(this)->edits_) if (applies(v, x, p, h, skip, num) && x.to != v.str(h, h + std::min<uint32_t>(p - h, static_cast<uint32_t>(x.to.size())))) x.bad = bump(x.bad);
    }
    // The answer left the earlier text at p. True while it does so the way an edit says.
    bool follow_edit(Cursor& c, View& v, uint32_t p, bool real) const {
        if (!c.open) {
            if (edits_.empty()) return false;
            uint32_t skip;
            const int32_t i = edit_at(v, p, c.h, skip, c.edit_to);
            if (i < 0) return false;
            c.edit = i; c.edit_h = c.h + skip; c.wo = p; c.wt = c.h;
            if (c.edit_to.empty()) { if (c.edit_h >= p || v.at(c.edit_h) != v.at(p)) { c.edit = -1; return false; } return end_edit(c, v, p, real, true); }
            if (static_cast<uint8_t>(c.edit_to[0]) != v.at(p)) { c.edit = -1; return false; }
            c.open = true; c.dirty = true; c.lit = 0;
            if (!c.region) { c.region = true; c.ro = p; c.rt = c.h; c.tries = 0; }
            if (c.edit_to.size() == 1) return end_edit(c, v, p, real, false);
            return true;
        }
        const uint32_t k = p - c.wo;
        if (k >= c.edit_to.size() || static_cast<uint8_t>(c.edit_to[k]) != v.at(p)) { c.edit = -1; return false; }
        if (k + 1 == c.edit_to.size()) return end_edit(c, v, p, real, false);
        return true;
    }
    // All of the edit is written. `at_next`: the byte at p already belongs to the text behind it.
    bool end_edit(Cursor& c, View& v, uint32_t p, bool real, bool at_next) const {
        int at, len; int64_t n = 0;
        find_number(c.edit_to, at, len, n);
        if (real) confirm(const_cast<EditCopy*>(this)->edits_[static_cast<size_t>(c.edit)], n);
        else v.ov->num.emplace_back(c.edit, n);
        c.edit = -1; c.open = c.dirty = c.region = false; c.lost = 0; c.lit = 0;
        c.h = c.edit_h;
        if (at_next) { c.fo = p; c.ft = c.h; agree(c, v, p, c.h, real); }
        else { c.fo = p + 1; c.ft = c.h; }
        return true;
    }

    // --- set the cursor ----------------------------------------------------------------------------------------------
    static constexpr uint32_t kMinBuckets = 1u << 8;
    static constexpr uint32_t kBuckets    = 1u << 15;
    static uint32_t choose_buckets(size_t n_entries) noexcept {
        uint32_t nb = kMinBuckets;
        while (nb < kBuckets && static_cast<size_t>(nb) < n_entries) nb <<= 1u;
        return nb;
    }
    static uint32_t hash8(const uint8_t* p) noexcept { uint64_t x; std::memcpy(&x, p, 8); x *= 0x9E3779B97F4A7C15ULL; return static_cast<uint32_t>(x >> 49); }
    void rehash_head(uint32_t new_buckets) {
        head_.assign(new_buckets, -1);
        head_mask_ = new_buckets - 1u;
        const size_t n_toks = begs_.size();
        for (size_t i = 0; i < n_toks; ++i) {
            const uint32_t end_i = (i + 1u < n_toks) ? begs_[i + 1u] : size();
            if (end_i < 8u) {
                prev_[i] = -1;
                continue;
            }
            const uint32_t b = hash8(text_.data() + end_i - 8u) & head_mask_;
            prev_[i] = head_[b];
            head_[b] = static_cast<int32_t>(i);
        }
    }
    void index_tail() {
        prev_.push_back(-1);
        if (size() < 8) return;
        if (head_.empty()) {
            const uint32_t init_b = choose_buckets(std::max(toks_.size(), begs_.size()));
            head_.assign(init_b, -1);
            head_mask_ = init_b - 1u;
        } else if (head_.size() < kBuckets && begs_.size() > head_.size()) {
            rehash_head(std::min<uint32_t>(kBuckets, static_cast<uint32_t>(head_.size()) << 1u));
            return;
        }
        const uint32_t b = hash8(text_.data() + size() - 8) & head_mask_;
        prev_.back() = head_[b];
        head_[b] = static_cast<int32_t>(begs_.size()) - 1;
    }
    void maybe_set_cursor() {
        if (cur_.on && cur_.lost < 24) return;
        const uint32_t end = size();
        const uint32_t ans_bytes = (answer_ != UINT32_MAX && end > answer_) ? (end - answer_) : 0u;
        if (ans_bytes < 8u || head_.empty()) return;
        uint32_t best = 0, at_best[1 + Cursor::kTwins];
        int n = 0, walked = 0; // places with the longest match
        for (int32_t i = head_[hash8(text_.data() + end - 8) & head_mask_]; i >= 0 && walked < 128; i = prev_[static_cast<size_t>(i)], ++walked) {
            const uint32_t at = i + 1 < static_cast<int32_t>(begs_.size()) ? begs_[static_cast<size_t>(i) + 1] : end;
            if (at >= end) continue;
            const uint32_t m_cap = std::min({at, ans_bytes, 200u});
            uint32_t m = 0;
            while (m < m_cap && text_[at - 1 - m] == text_[end - 1 - m]) ++m;
            if (m > best) { best = m; n = 0; }
            if (m == best && n <= Cursor::kTwins) at_best[n++] = at;
        }
        if (n > Cursor::kTwins || best < static_cast<uint32_t>(cur_.on ? par_.steal_match : par_.min_match) || (cur_.on && at_best[0] == cur_.h)) return;
        const View v{*this, nullptr};
        put_cursor(cur_, v, end, at_best[0], best);
        cur_.twins = static_cast<uint8_t>(n - 1);
        std::copy(at_best + 1, at_best + n, cur_.twin);
        leave_number(cur_, v, end - 1);
    }

    // Fast local 2-3 token (with byte-level fallback) re-anchoring within +/-2048 source bytes (~512 tokens)
    // of the last matched source offset. Prefers unique hits, forward continuity, and matching indentation;
    // records up to kTwins ambiguous hits so proposals stop before any divergence; abstains when > kTwins.
    uint32_t line_indent_at(const std::vector<uint8_t>& buf, uint32_t lo, uint32_t pos) const noexcept {
        uint32_t s = pos;
        while (s > lo && pos - s < 256u && buf[s - 1] != '\n' && buf[s - 1] != kEsc) --s;
        uint32_t ind = 0;
        while (s + ind < pos && (buf[s + ind] == ' ' || buf[s + ind] == '\t')) ++ind;
        return ind;
    }
    static bool suffix_has_signal(const uint8_t* p, uint32_t n) noexcept {
        int words = 0;
        for (uint32_t i = 0; i < n; ++i) words += is_word(p[i]) ? 1 : 0;
        return words >= 2;
    }
    void try_local_reanchor(uint32_t hint) {
        if (answer_ == UINT32_MAX || hint == 0 || hint > answer_) return;
        const uint32_t end = size();
        const uint32_t ans_bytes = end > answer_ ? end - answer_ : 0u;
        if (ans_bytes < 6u) return;
        const size_t ans_toks = begs_.size() > prompt_ ? begs_.size() - prompt_ : 0u;
        uint32_t s_len = 0;
        if (ans_toks >= 2u) {
            const uint32_t l2 = end - begs_[begs_.size() - 2u];
            if (l2 >= 6u && l2 <= 32u) s_len = l2;
        }
        if (s_len == 0u && ans_toks >= 3u) {
            const uint32_t l3 = end - begs_[begs_.size() - 3u];
            if (l3 >= 6u && l3 <= 32u) s_len = l3;
        }
        if (s_len == 0u) s_len = std::min<uint32_t>(ans_bytes, 8u);
        if (s_len < 6u || s_len > ans_bytes) return;
        const uint8_t* suf = text_.data() + end - s_len;
        if (!suffix_has_signal(suf, s_len)) return;

        const uint32_t eff_hint = (cur_.on && cur_.open && cur_.wt > 0 && cur_.wt <= answer_) ? cur_.wt : hint;
        const uint32_t win_lo = eff_hint > 2048u ? eff_hint - 2048u : 0u;
        const uint32_t win_hi = std::min<uint32_t>(answer_, eff_hint + 2048u);
        if (win_hi < win_lo + s_len) return;

        const uint8_t last_b = suf[s_len - 1u];
        uint32_t suf_tail4 = 0u;
        std::memcpy(&suf_tail4, suf + s_len - 4u, 4u);
        const uint32_t ans_ind = line_indent_at(text_, answer_, end);
        struct Hit { uint32_t e; uint32_t m; bool fwd; bool ind_eq; uint32_t dist; };
        Hit hits[1 + Cursor::kTwins]{};
        int n_hits = 0;
        uint32_t best_m = 0;
        const uint8_t* const base = text_.data();
        uint32_t scan = win_lo + s_len - 1u;
        while (scan < win_hi) {
            const void* found = std::memchr(base + scan, last_b, static_cast<size_t>(win_hi - scan));
            if (!found) break;
            const uint32_t pos = static_cast<uint32_t>(static_cast<const uint8_t*>(found) - base);
            scan = pos + 1u;
            const uint32_t e = pos + 1u;
            uint32_t cand_tail4 = 0u;
            std::memcpy(&cand_tail4, base + e - 4u, 4u);
            if (cand_tail4 != suf_tail4) continue;
            if (std::memcmp(base + e - s_len, suf, s_len) != 0) continue;
            const uint32_t m_cap = std::min({e, ans_bytes, 64u});
            uint32_t m = s_len;
            while (m < m_cap && text_[e - 1u - m] == text_[end - 1u - m]) ++m;
            if (m > best_m) { best_m = m; n_hits = 0; }
            if (m == best_m) {
                if (n_hits <= Cursor::kTwins) {
                    const bool fwd = e >= eff_hint;
                    const uint32_t dist = fwd ? (e - eff_hint) : (eff_hint - e);
                    const bool ind_eq = line_indent_at(text_, 0u, e) == ans_ind;
                    hits[n_hits++] = {e, m, fwd, ind_eq, dist};
                } else {
                    n_hits = Cursor::kTwins + 2;
                    break;
                }
            }
        }
        if (n_hits == 0 || n_hits > Cursor::kTwins) return;
        if (n_hits > 1 && best_m < 8u) return;
        std::sort(hits, hits + n_hits, [](const Hit& a, const Hit& b) {
            if (a.fwd != b.fwd) return a.fwd;
            if (a.ind_eq != b.ind_eq) return a.ind_eq;
            return a.dist < b.dist;
        });
        const uint32_t best_e = hits[0].e;
        if (cur_.on && !cur_.open && cur_.h == best_e) return;
        const View v{*this, nullptr};
        if (n_hits == 1 && cur_.region && best_e >= cur_.rt && best_e - best_m >= cur_.rt &&
            end - best_m >= cur_.ro && cur_.rbefore >= kAgree) {
            cur_.pt = cur_.rt; cur_.pt1 = best_e - best_m; cur_.po = cur_.ro; cur_.po1 = end - best_m;
            const bool one = cur_.tries == 0 || cur_.pt == cur_.pt1 || cur_.po == cur_.po1;
            if (one) learn_difference(v, cur_);
        }
        put_cursor(cur_, v, end, best_e, best_m);
        if (n_hits == 1 && right_ >= 32u && best_m >= 8u && best_e >= eff_hint && best_e - eff_hint <= 128u) {
            cur_.agreed = std::max<uint32_t>(cur_.agreed, 32u);
        }
        cur_.twins = static_cast<uint8_t>(n_hits - 1);
        for (int i = 1; i < n_hits; ++i) cur_.twin[i - 1] = hits[i].e;
        leave_number(cur_, v, end - 1u);
        last_good_h_ = cur_.h;
    }

    // Unified diff hunk header / boundary tracker (answer lines only; zero cost when inactive).
    void on_answer_line_end(uint32_t lo, uint32_t hi) noexcept {
        const uint32_t len = hi > lo ? hi - lo : 0u;
        const auto starts_with = [&](std::string_view pfx) noexcept {
            return len >= pfx.size() && std::memcmp(text_.data() + lo, pfx.data(), pfx.size()) == 0;
        };
        if (starts_with("@@ -") && len >= 5u && is_digit(text_[lo + 4u])) {
            diff_hunk_ = true; diff_in_add_ = false; diff_saved_h_ = 0u; diff_ctx_streak_ = 0;
            return;
        }
        const bool file_hdr = starts_with("diff --git ") ||
            starts_with("--- a/") || starts_with("--- /") || starts_with("--- \"") ||
            starts_with("+++ b/") || starts_with("+++ /") || starts_with("+++ \"") ||
            (!diff_hunk_ && (starts_with("--- ") || starts_with("+++ ")));
        if (file_hdr) {
            diff_hunk_ = false; diff_in_add_ = false; diff_saved_h_ = 0u; diff_ctx_streak_ = 0;
            return;
        }
        if (!diff_hunk_ || len == 0u) return;
        const uint8_t first = text_[lo];
        if (first == ' ' || first == '-') {
            if (cur_.on && !cur_.open && cur_.h <= answer_) diff_saved_h_ = cur_.h;
            diff_ctx_streak_ = (first == ' ') ? std::min(diff_ctx_streak_ + 1, 100) : 0;
        } else if (first == '+') {
            diff_ctx_streak_ = 0;
        } else if (first != '\\') {
            diff_hunk_ = false; diff_in_add_ = false; diff_saved_h_ = 0u; diff_ctx_streak_ = 0;
        }
    }

    // --- draft -------------------------------------------------------------------------------------------------------
    static int8_t why(Why w, int n) noexcept { return static_cast<int8_t>(w + std::clamp(n, 0, 2)); }
    // Long agreement alone does not say that the answer copies. Require at least 4 copied
    // tokens right AND >= 1/16 of the answer so early steps (ans_toks = 0..16 with 0..1
    // accidental hits) do not falsely escalate literal(c) to 0.92 / 0.98 on prose.
    bool copies() const noexcept { return right_ >= 4u && right_one_in(16); }
    int8_t literal(const Cursor& c) const noexcept { return static_cast<int8_t>(kLiteral + (c.agreed < 16 ? 0 : c.agreed < 32 || !copies() ? 1 : c.agreed < 96 ? 2 : 3)); }
    // Rules that have not explained this difference before. In prose they are nearly always wrong, in lists often right:
    // such a rule is only listened to once it would have been right in this answer. observe() asks it all the same.
    static bool unproven(int8_t w) noexcept { return w == kSource || w == kGuess || w == kCount || w == kSame || w == kWord || w == kEdit; }
    float chance(int8_t w) const noexcept {
        if (w < 0) return 1.f;
        const auto i = static_cast<size_t>(w);
        if (unproven(w) && !observing_ && hits_[i] < 0.5f) return 0.f;
        return (par_.p[i] * par_.weight + hits_[i]) / (par_.weight + seen_[i]);
    }
    // Was the first token of the draft right? Older answers count less.
    void observe(int32_t id) {
        const bool any_on = cur_.on || (par_.json_escape && ((jcur_.on && jst_.saw_esc) || scur_.on));
        if (answer_ == UINT32_MAX || !any_on) return;
        observing_ = true;
        const Draft d = propose(1);
        observing_ = false;
        if (d.n > 0 && d.token[0] == id) ++right_;
        if (d.n == 0 || d.why[0] < 0) return;
        const auto i = static_cast<size_t>(d.why[0]);
        hits_[i] = hits_[i] * 0.97f + (d.token[0] == id ? 1.f : 0.f);
        seen_[i] = seen_[i] * 0.97f + 1.f;
    }

    // --- JSON-escaped answer view (DS41_EDIT_COPY_JSON) --------------------------------------------------------------
    // Matches JSON-escaped string values in the answer (\n, \t, \r, \", \\, \/) against raw prompt bytes,
    // reuses the prompt's 8-byte hash index (zero extra prompt RAM), and re-escapes proposed bytes for tokenize().
    struct JsonView {
        const EditCopy& e;
        const std::vector<uint8_t>* ov;
        uint32_t size() const noexcept { return e.answer_ + static_cast<uint32_t>(e.jtext_.size() + (ov ? ov->size() : 0u)); }
        uint8_t at(uint32_t i) const noexcept {
            if (i < e.answer_) return e.text_[i];
            const uint32_t k = i - e.answer_;
            return k < e.jtext_.size() ? e.jtext_[k] : (*ov)[k - e.jtext_.size()];
        }
        bool equal(uint32_t a, uint32_t b, uint32_t n) const noexcept {
            for (uint32_t i = 0; i < n; ++i) if (at(a + i) != at(b + i)) return false;
            return true;
        }
    };
    struct JsonDecodeState {
        bool     in_esc = false;
        bool     saw_esc = false;
        bool     slash_esc = false;
        uint8_t  hex_rem = 0;
        uint16_t hex_val = 0;
        uint16_t hi_surr = 0;
        void reset() noexcept { in_esc = false; saw_esc = false; slash_esc = false; hex_rem = 0; hex_val = 0; hi_surr = 0; }
    };
    static int hex_nibble(uint8_t c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }
    static void push_utf8(uint32_t cp, std::vector<uint8_t>& dst) {
        if (cp < 0x80u) {
            dst.push_back(static_cast<uint8_t>(cp));
        } else if (cp < 0x800u) {
            dst.push_back(static_cast<uint8_t>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            dst.push_back(static_cast<uint8_t>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            dst.push_back(static_cast<uint8_t>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        }
    }
    static bool json_decode_byte(JsonDecodeState& st, uint8_t b, std::vector<uint8_t>& dst, bool& boundary) {
        boundary = false;
        if (b == kEsc) { st.reset(); boundary = true; return false; }
        if (st.hex_rem > 0) {
            const int nib = hex_nibble(b);
            if (nib < 0) { st.reset(); boundary = true; return false; }
            st.hex_val = static_cast<uint16_t>((st.hex_val << 4) | static_cast<uint16_t>(nib));
            if (--st.hex_rem > 0) return false;
            const uint16_t u = st.hex_val;
            st.hex_val = 0;
            if (st.hi_surr != 0) {
                if (u >= 0xDC00u && u <= 0xDFFFu) {
                    const uint32_t cp = 0x10000u + ((static_cast<uint32_t>(st.hi_surr - 0xD800u) << 10) |
                                                    static_cast<uint32_t>(u - 0xDC00u));
                    st.hi_surr = 0;
                    st.saw_esc = true;
                    push_utf8(cp, dst);
                    return true;
                }
                st.reset(); boundary = true; return false;
            }
            if (u >= 0xD800u && u <= 0xDBFFu) { st.hi_surr = u; return false; }
            if (u >= 0xDC00u && u <= 0xDFFFu) { st.reset(); boundary = true; return false; }
            st.saw_esc = true;
            push_utf8(u, dst);
            return true;
        }
        if (st.in_esc) {
            st.in_esc = false;
            if (st.hi_surr != 0 && b != 'u') { st.reset(); boundary = true; return false; }
            switch (b) {
                case 'n':  dst.push_back('\n'); st.saw_esc = true; return true;
                case 'r':  dst.push_back('\r'); st.saw_esc = true; return true;
                case 't':  dst.push_back('\t'); st.saw_esc = true; return true;
                case '"':  dst.push_back('"');  st.saw_esc = true; return true;
                case '\\': dst.push_back('\\'); st.saw_esc = true; return true;
                case '/':  dst.push_back('/');  st.saw_esc = true; st.slash_esc = true; return true;
                case 'b':  dst.push_back('\b'); st.saw_esc = true; return true;
                case 'f':  dst.push_back('\f'); st.saw_esc = true; return true;
                case 'u':  st.hex_rem = 4; st.hex_val = 0; return false;
                default:   st.reset(); boundary = true; return false;
            }
        }
        if (st.hi_surr != 0) {
            if (b == '\\') { st.in_esc = true; return false; }
            st.reset(); boundary = true; return false;
        }
        if (b == '\\') { st.in_esc = true; return false; }
        if (b == '"') { dst.push_back('"'); st.reset(); boundary = true; return true; }
        dst.push_back(b);
        return true;
    }
    static Gutter json_gutter(const JsonView& v, uint32_t line, uint32_t end) noexcept {
        uint32_t i = line, n = 0;
        while (i < end && i - line < 8 && v.at(i) == ' ') ++i;
        const uint32_t digits = i;
        for (; i < end && i - digits < 9 && is_digit(v.at(i)); ++i) n = n * 10 + (v.at(i) - '0');
        if (i == digits) return {};
        for (const std::string_view sep : {"\t", "→", ":", "| ", " | "}) {
            uint32_t k = 0;
            while (k < sep.size() && i + k < end && v.at(i + k) == static_cast<uint8_t>(sep[k])) ++k;
            if (k == sep.size()) return {n, i + k, sep};
        }
        return {};
    }
    uint32_t json_behind_number(const JsonView& v, uint32_t next, uint32_t p) const noexcept {
        if (next == 0 || next >= answer_ || text_[next - 1] != '\n') return next;
        const Gutter b = json_gutter(v, next, answer_);
        if (b.sep.empty()) return next;
        const uint32_t line = line_start(next - 1);
        const Gutter a = starts_line(line) ? json_gutter(v, line, next) : Gutter{};
        if (a.sep != b.sep || a.number + 1 != b.number) return next;
        uint32_t own = p;
        while (own > answer_ && p - own < kLine && v.at(own - 1) != '\n') --own;
        if (json_gutter(v, own, p).sep == b.sep) return next;
        const auto indent = [&](uint32_t i) { uint32_t n = 0; while (i + n < v.size() && v.at(i + n) == ' ') ++n; return n; };
        const bool space = b.sep == ":" && a.text < answer_ && b.text < answer_ &&
                           v.at(a.text) == ' ' && v.at(b.text) == ' ' && indent(own) != indent(a.text);
        return b.text + (space ? 1u : 0u);
    }
    void json_leave_number(Cursor& c, const JsonView& v, uint32_t p) const noexcept {
        if (!par_.gutter || v.at(p) != '\n') return;
        for (uint8_t i = 0; i < c.twins; ++i) c.twin[i] = json_behind_number(v, c.twin[i], p);
        const uint32_t h = json_behind_number(v, c.h, p);
        if (h != c.h) { c.h = c.ft = h; if (!v.ov) const_cast<EditCopy*>(this)->gutter_used_ = true; }
    }
    void json_follow(Cursor& c, const JsonView& v, uint32_t p) const noexcept {
        if (!c.on) return;
        const uint8_t b = v.at(p);
        if (c.twins) {
            uint8_t n = 0;
            for (uint8_t i = 0; i < c.twins; ++i) if (c.twin[i] < answer_ && text_[c.twin[i]] == b) c.twin[n++] = c.twin[i];
            c.twins = n;
            if (n > 0 && !c.open && (c.h >= answer_ || text_[c.h] != b)) {
                c.h = c.twin[0]; --c.twins; std::copy(c.twin + 1, c.twin + n, c.twin);
            }
            for (uint8_t i = 0; i < c.twins; ++i) ++c.twin[i];
        }
        if (!c.open) {
            if (c.h < answer_ && text_[c.h] == b) {
                ++c.h; ++c.lit; ++c.agreed;
                if (c.lit >= 12) { c.region = false; c.lost = 0; }
                json_leave_number(c, v, p);
                return;
            }
            c.open = true; c.wo = p; c.wt = c.h; c.lit = 0; c.kept = c.agreed; c.agreed = 0; c.twins = 0;
            if (!c.region) { c.region = true; c.ro = p; c.rt = c.h; }
        }
        ++c.lost;
        if (p - c.wo > 400) { c.on = false; return; }
        constexpr uint32_t kRealign = 8, kReach = 400;
        const uint32_t end = p + 1;
        if (end >= answer_ + kRealign && end >= c.ro + kRealign) {
            const uint32_t last = std::min(answer_, c.rt + kReach);
            const uint8_t* const base = text_.data();
            uint32_t scan = c.rt + kRealign - 1u;
            while (scan < last) {
                const void* found = std::memchr(base + scan, b, static_cast<size_t>(last - scan));
                if (!found) break;
                const uint32_t pos = static_cast<uint32_t>(static_cast<const uint8_t*>(found) - base);
                scan = pos + 1u;
                const uint32_t e = pos + 1u;
                if (!v.equal(e - kRealign, end - kRealign, kRealign)) continue;
                uint32_t m = kRealign;
                while (end - m > c.ro && e - m > c.rt && v.at(end - m - 1) == base[e - m - 1]) ++m;
                c.on = true; c.open = c.region = false; c.lost = 0; c.twins = 0;
                c.h = e; c.lit = c.agreed = m;
                json_leave_number(c, v, p);
                return;
            }
        }
    }
    void maybe_set_json_cursor() {
        const uint32_t jlen = static_cast<uint32_t>(jtext_.size());
        const uint32_t javail = jlen > jstr_start_ ? jlen - jstr_start_ : 0u;
        if (!jst_.saw_esc || javail < 8u || head_.empty()) return;
        const bool can_steal_open = jcur_.on && jcur_.open;
        if (jcur_.on && !can_steal_open && jcur_.lost < 24u) return;
        uint32_t best = 0, at_best[1 + Cursor::kTwins];
        int n = 0, walked = 0;
        auto consider = [&](uint32_t at) {
            if (at > answer_ || at < 8u) return;
            for (int k = 0; k < n; ++k) if (at_best[k] == at) return;
            uint32_t m = 0;
            const uint32_t cap = std::min({at, javail, 200u});
            while (m < cap && text_[at - 1u - m] == jtext_[jlen - 1u - m]) ++m;
            if (m < 8u) return;
            if (m > best) { best = m; n = 0; }
            if (m == best && n <= Cursor::kTwins) at_best[n++] = at;
        };
        // Check active raw cursor / recent raw offset first so transitioning into a JSON escape
        // inside a repetitive file inherits the exact line immediately without link-walk truncation.
        if (cur_.on && cur_.h <= answer_) consider(cur_.h);
        if (last_good_h_ > 0u && last_good_h_ <= answer_) consider(last_good_h_);
        for (int32_t i = head_[hash8(jtext_.data() + jlen - 8u) & head_mask_]; i >= 0 && walked < 128; i = prev_[static_cast<size_t>(i)], ++walked) {
            const uint32_t at = i + 1 < static_cast<int32_t>(begs_.size()) ? begs_[static_cast<size_t>(i) + 1] : size();
            consider(at);
        }
        const uint32_t min_need = static_cast<uint32_t>(jcur_.on ? (can_steal_open ? 16 : par_.steal_match) : par_.min_match);
        if (n == 0 || n > Cursor::kTwins || best < min_need || (jcur_.on && !can_steal_open && at_best[0] == jcur_.h)) return;
        if (can_steal_open && n > 1) return;
        jcur_ = Cursor{};
        jcur_.on = true; jcur_.h = at_best[0]; jcur_.lit = jcur_.agreed = best;
        jcur_.twins = static_cast<uint8_t>(n - 1);
        std::copy(at_best + 1, at_best + n, jcur_.twin);
        const JsonView jv{*this, nullptr};
        json_leave_number(jcur_, jv, answer_ + jlen - 1u);
        jlast_good_h_ = jcur_.h;
    }
    void try_json_local_reanchor(uint32_t hint) {
        if (!jst_.saw_esc || answer_ == UINT32_MAX || hint == 0 || hint > answer_) return;
        const uint32_t jlen = static_cast<uint32_t>(jtext_.size());
        if (jlen < 6u) return;
        const uint32_t s_len = std::min<uint32_t>(jlen, 8u);
        const uint8_t* suf = jtext_.data() + jlen - s_len;
        if (!suffix_has_signal(suf, s_len)) return;
        const uint32_t eff_hint = (jcur_.on && jcur_.open && jcur_.wt > 0 && jcur_.wt <= answer_) ? jcur_.wt : hint;
        const uint32_t win_lo = eff_hint > 2048u ? eff_hint - 2048u : 0u;
        const uint32_t win_hi = std::min<uint32_t>(answer_, eff_hint + 2048u);
        if (win_hi < win_lo + s_len) return;
        const uint8_t last_b = suf[s_len - 1u];
        uint32_t suf_tail4 = 0u;
        std::memcpy(&suf_tail4, suf + s_len - 4u, 4u);
        const uint32_t ans_ind = line_indent_at(jtext_, 0u, jlen);
        struct Hit { uint32_t e; uint32_t m; bool fwd; bool ind_eq; uint32_t dist; };
        Hit hits[1 + Cursor::kTwins]{};
        int n_hits = 0;
        uint32_t best_m = 0;
        const uint8_t* const base = text_.data();
        uint32_t scan = win_lo + s_len - 1u;
        while (scan < win_hi) {
            const void* found = std::memchr(base + scan, last_b, static_cast<size_t>(win_hi - scan));
            if (!found) break;
            const uint32_t pos = static_cast<uint32_t>(static_cast<const uint8_t*>(found) - base);
            scan = pos + 1u;
            const uint32_t e = pos + 1u;
            uint32_t cand_tail4 = 0u;
            std::memcpy(&cand_tail4, base + e - 4u, 4u);
            if (cand_tail4 != suf_tail4) continue;
            if (std::memcmp(base + e - s_len, suf, s_len) != 0) continue;
            const uint32_t m_cap = std::min({e, jlen, 64u});
            uint32_t m = s_len;
            while (m < m_cap && text_[e - 1u - m] == jtext_[jlen - 1u - m]) ++m;
            if (m > best_m) { best_m = m; n_hits = 0; }
            if (m == best_m) {
                if (n_hits <= Cursor::kTwins) {
                    const bool fwd = e >= eff_hint;
                    const uint32_t dist = fwd ? (e - eff_hint) : (eff_hint - e);
                    const bool ind_eq = line_indent_at(text_, 0u, e) == ans_ind;
                    hits[n_hits++] = {e, m, fwd, ind_eq, dist};
                } else {
                    n_hits = Cursor::kTwins + 2;
                    break;
                }
            }
        }
        if (n_hits == 0 || n_hits > Cursor::kTwins) return;
        if (n_hits > 1 && best_m < 8u) return;
        std::sort(hits, hits + n_hits, [](const Hit& a, const Hit& b) {
            if (a.fwd != b.fwd) return a.fwd;
            if (a.ind_eq != b.ind_eq) return a.ind_eq;
            return a.dist < b.dist;
        });
        const uint32_t best_e = hits[0].e;
        if (jcur_.on && !jcur_.open && jcur_.h == best_e) return;
        jcur_ = Cursor{};
        jcur_.on = true; jcur_.h = best_e; jcur_.lit = best_m;
        jcur_.agreed = (n_hits == 1 && right_ >= 32u && best_m >= 8u && best_e >= eff_hint && best_e - eff_hint <= 128u)
            ? std::max<uint32_t>(best_m, 32u) : best_m;
        jcur_.twins = static_cast<uint8_t>(n_hits - 1);
        for (int i = 1; i < n_hits; ++i) jcur_.twin[i - 1] = hits[i].e;
        const JsonView jv{*this, nullptr};
        json_leave_number(jcur_, jv, answer_ + jlen - 1u);
        jlast_good_h_ = jcur_.h;
    }
    static constexpr size_t kMaxAuxBytes = 2u << 20; // 2 MiB per-request auxiliary cap
    void learn_json(uint32_t from, uint32_t to) {
        if (jtext_.size() >= kMaxAuxBytes) { jcur_.on = false; return; }
        const JsonView jv{*this, nullptr};
        for (uint32_t p = from; p < to; ++p) {
            bool boundary = false;
            const size_t before = jtext_.size();
            const bool pushed = json_decode_byte(jst_, text_[p], jtext_, boundary);
            if (boundary) { jcur_.on = false; jlast_good_h_ = 0u; jstr_start_ = static_cast<uint32_t>(jtext_.size()); continue; }
            if (pushed && jcur_.on) {
                for (size_t k = before; k < jtext_.size() && jcur_.on; ++k) {
                    json_follow(jcur_, jv, answer_ + static_cast<uint32_t>(k));
                }
            }
            if (jtext_.size() >= kMaxAuxBytes) { jcur_.on = false; return; }
        }
        maybe_set_json_cursor();
        if (jcur_.on && !jcur_.open && jcur_.lit >= 4u && jcur_.h <= answer_) {
            jlast_good_h_ = jcur_.h;
            jlast_good_ans_ = static_cast<uint32_t>(jtext_.size());
        } else if (jst_.saw_esc && jlast_good_h_ > 0u && (!jcur_.on || (jcur_.open && jcur_.lost >= 2u))) {
            if (static_cast<uint32_t>(jtext_.size()) - jlast_good_ans_ <= 512u) {
                try_json_local_reanchor(jlast_good_h_);
            } else {
                jlast_good_h_ = 0u;
            }
        }
    }
    // Decoded view of escaped JSON strings in the prompt (bounded <= 256 KiB, built lazily on demand)
    // so raw code answers can copy verbatim out of JSON-escaped prompt tool outputs.
    // Scans with SIMD memchr for '\\' and decodes only escaped string segments (>= min_match bytes),
    // avoiding full-prompt decoding and large hash tables on non-JSON prompts.
    static constexpr size_t kMaxJsonSrcBytes = 256u << 10;
    static bool is_json_esc_lead(uint8_t c) noexcept {
        return c == 'n' || c == 'r' || c == 't' || c == '"' || c == '\\' ||
               c == '/' || c == 'b' || c == 'f' || c == 'u';
    }
    void maybe_build_src_dec() {
        if (src_dec_built_ || answer_ == UINT32_MAX || answer_ < 16u) return;
        src_dec_built_ = true;
        const uint32_t scan_lo = answer_ > kMaxJsonSrcBytes ? answer_ - static_cast<uint32_t>(kMaxJsonSrcBytes) : 0u;
        const uint32_t min_seg = static_cast<uint32_t>(std::max(8, par_.min_match));
        const uint8_t* base = text_.data();
        std::vector<uint8_t> seg;
        uint32_t cur_pos = scan_lo;
        while (cur_pos + 1u < answer_ && src_dec_.size() < kMaxJsonSrcBytes) {
            const void* hit = std::memchr(base + cur_pos, '\\', static_cast<size_t>(answer_ - 1u - cur_pos));
            if (!hit) break;
            const uint32_t bs = static_cast<uint32_t>(static_cast<const uint8_t*>(hit) - base);
            if (!is_json_esc_lead(base[bs + 1u])) {
                cur_pos = bs + 1u;
                continue;
            }
            // Walk back to the opening unescaped quote (RFC 8259 forbids raw '\n' inside JSON strings).
            uint32_t seg_start = bs;
            while (seg_start > cur_pos) {
                const uint8_t prev_b = base[seg_start - 1u];
                if (prev_b == kEsc || prev_b == '\n') break;
                if (prev_b == '"') {
                    uint32_t slashes = 0u;
                    uint32_t k = seg_start - 1u;
                    while (k > cur_pos && base[k - 1u] == '\\') { ++slashes; --k; }
                    if ((slashes & 1u) == 0u) break;
                }
                --seg_start;
            }
            seg.clear();
            JsonDecodeState st{};
            bool seg_saw_esc = false;
            uint32_t i = seg_start;
            const size_t budget = kMaxJsonSrcBytes - src_dec_.size();
            for (; i < answer_ && seg.size() < budget; ++i) {
                bool bnd = false;
                const bool pushed = json_decode_byte(st, base[i], seg, bnd);
                if (st.saw_esc) seg_saw_esc = true;
                if (bnd) {
                    // Drop the closing quote itself only when json_decode_byte actually appended it.
                    if (pushed && !seg.empty() && base[i] == '"') seg.pop_back();
                    ++i;
                    break;
                }
            }
            cur_pos = std::max(i, bs + 2u);
            if (seg_saw_esc && seg.size() >= min_seg) {
                if (!src_dec_.empty() && src_dec_.size() < kMaxJsonSrcBytes) src_dec_.push_back(kEsc);
                const size_t take = std::min(seg.size(), kMaxJsonSrcBytes - src_dec_.size());
                src_dec_.insert(src_dec_.end(), seg.begin(), seg.begin() + static_cast<ptrdiff_t>(take));
            }
        }
        if (src_dec_.size() < 8u) { src_dec_.clear(); return; }
        const uint32_t sb = choose_buckets(src_dec_.size());
        shead_.assign(sb, -1);
        shead_mask_ = sb - 1u;
        sprev_.assign(src_dec_.size(), -1);
        for (uint32_t i = 8u; i <= static_cast<uint32_t>(src_dec_.size()); ++i) {
            if (src_dec_[i - 1u] == kEsc) continue;
            const uint32_t b = hash8(src_dec_.data() + i - 8u) & shead_mask_;
            sprev_[i - 1u] = shead_[b];
            shead_[b] = static_cast<int32_t>(i - 1u);
        }
    }
    void learn_src_dec(uint32_t from, uint32_t to) {
        if (jst_.saw_esc) { scur_.on = false; return; }
        const uint32_t end = size();
        const uint32_t ans_bytes = end > answer_ ? end - answer_ : 0u;
        if (!src_dec_built_) {
            if (ans_bytes < static_cast<uint32_t>(std::max(8, par_.min_match))) return;
            if (cur_.on && !cur_.open) return;
            maybe_build_src_dec();
        }
        if (src_dec_.empty()) return;
        const uint32_t slen = static_cast<uint32_t>(src_dec_.size());
        for (uint32_t p = from; p < to; ++p) {
            if (!scur_.on) break;
            const uint8_t b = text_[p];
            if (scur_.h < slen && src_dec_[scur_.h] == b && b != kEsc) {
                ++scur_.h; ++scur_.lit; ++scur_.agreed;
                scur_.open = false; scur_.lost = 0;
            } else {
                scur_.open = true; ++scur_.lost; scur_.lit = 0; scur_.agreed = 0;
                if (scur_.lost > 24u) scur_.on = false;
            }
        }
        if (scur_.on && !scur_.open) return;
        if (ans_bytes < 8u) return;
        uint32_t best = 0, best_at = 0;
        int n = 0, walked = 0;
        for (int32_t i = shead_[hash8(text_.data() + end - 8u) & shead_mask_]; i >= 0 && walked < 32; i = sprev_[static_cast<size_t>(i)], ++walked) {
            const uint32_t at = static_cast<uint32_t>(i) + 1u;
            const uint32_t m_cap = std::min({at, ans_bytes, 200u});
            uint32_t m = 0;
            while (m < m_cap && src_dec_[at - 1u - m] == text_[end - 1u - m] && src_dec_[at - 1u - m] != kEsc) ++m;
            if (m > best) { best = m; best_at = at; n = 1; }
            else if (m == best) ++n;
        }
        if (n == 1 && best >= static_cast<uint32_t>(par_.min_match)) {
            scur_ = Cursor{};
            scur_.on = true; scur_.h = best_at; scur_.lit = scur_.agreed = best;
        }
    }
    void propose_src_dec_into(int cap, const int32_t* ahead, int n_ahead, DraftSink& sd, bool cap_weak_long) const {
        if (!scur_.on || scur_.open || src_dec_.empty()) return;
        Overlay ov;
        Cursor c = scur_;
        const uint32_t slen = static_cast<uint32_t>(src_dec_.size());
        uint8_t esc_buf[kEscLen];
        for (int i = 0; i < n_ahead; ++i) {
            if (ahead[i] == tk_.eos) return;
            for (const char ch : token_bytes(ahead[i], esc_buf)) {
                const uint8_t b = static_cast<uint8_t>(ch);
                if (c.h >= slen || src_dec_[c.h] != b || b == kEsc) return;
                ov.text.push_back(b); ov.why.push_back(kSure); ov.kind.push_back(kSure);
                ++c.h; ++c.lit; ++c.agreed;
            }
        }
        const size_t given = ov.text.size();
        const int gen_cap = effective_gen_cap(scur_, cap, n_ahead, cap_weak_long);
        if (gen_cap <= 0) return;
        const size_t limit = generate_byte_limit(gen_cap, given);
        ov.text.reserve(limit);
        ov.why.reserve(limit);
        ov.kind.reserve(limit);
        while (ov.text.size() < limit && c.h < slen) {
            const uint8_t rb = src_dec_[c.h];
            if (rb == kEsc) break;
            ov.text.push_back(rb); ov.why.push_back(kSure); ov.kind.push_back(literal(c));
            ++c.h; ++c.lit; ++c.agreed;
        }
        if (ov.text.size() <= given) return;
        tokenize(ov, given, ahead, n_ahead, gen_cap, sd);
    }
    void propose_json_into(int cap, const int32_t* ahead, int n_ahead, DraftSink& jd, bool cap_weak_long) const {
        Overlay ov;
        std::vector<uint8_t> jov;
        JsonView jv{*this, &jov};
        Cursor c = jcur_;
        JsonDecodeState st = jst_;
        uint8_t esc_buf[kEscLen];
        for (int i = 0; i < n_ahead; ++i) {
            if (ahead[i] == tk_.eos) return;
            for (const char ch : token_bytes(ahead[i], esc_buf)) {
                const uint8_t b = static_cast<uint8_t>(ch);
                ov.text.push_back(b); ov.why.push_back(kSure); ov.kind.push_back(kSure);
                bool boundary = false;
                const size_t before = jov.size();
                const bool pushed = json_decode_byte(st, b, jov, boundary);
                if (boundary) return;
                if (pushed) {
                    for (size_t k = before; k < jov.size() && c.on; ++k) {
                        json_follow(c, jv, answer_ + static_cast<uint32_t>(jtext_.size() + k));
                    }
                }
                if (!c.on) return;
            }
        }
        if (!c.on || !st.saw_esc || st.hex_rem > 0 || st.hi_surr != 0) return;
        const size_t given = ov.text.size();
        const int gen_cap = effective_gen_cap(jcur_, cap, n_ahead, cap_weak_long);
        if (gen_cap <= 0) return;
        const size_t limit = generate_byte_limit(gen_cap, given);
        ov.text.reserve(limit);
        ov.why.reserve(limit);
        ov.kind.reserve(limit);
        while (ov.text.size() < limit && c.on && !c.open && c.h < answer_) {
            bool twin_clash = false;
            for (uint8_t i = 0; i < c.twins; ++i) if (c.twin[i] >= answer_ || text_[c.twin[i]] != text_[c.h]) { twin_clash = true; break; }
            if (twin_clash) break;
            const uint8_t rb = text_[c.h];
            uint8_t esc[2]; int esc_n = 1;
            switch (rb) {
                case '\n': esc[0] = '\\'; esc[1] = 'n';  esc_n = 2; break;
                case '\r': esc[0] = '\\'; esc[1] = 'r';  esc_n = 2; break;
                case '\t': esc[0] = '\\'; esc[1] = 't';  esc_n = 2; break;
                case '"':  esc[0] = '\\'; esc[1] = '"';  esc_n = 2; break;
                case '\\': esc[0] = '\\'; esc[1] = '\\'; esc_n = 2; break;
                case '\b': esc[0] = '\\'; esc[1] = 'b';  esc_n = 2; break;
                case '\f': esc[0] = '\\'; esc[1] = 'f';  esc_n = 2; break;
                case '/':
                    if (st.slash_esc) { esc[0] = '\\'; esc[1] = '/'; esc_n = 2; }
                    else { esc[0] = '/'; }
                    break;
                default:
                    if (rb == kEsc || rb < 0x20) { esc_n = 0; break; }
                    esc[0] = rb; break;
            }
            if (esc_n == 0) break;
            const int8_t knd = literal(c);
            if (st.in_esc) {
                if (esc_n != 2) break;
                ov.text.push_back(esc[1]); ov.why.push_back(kSure); ov.kind.push_back(knd);
                st.in_esc = false;
            } else {
                ov.text.push_back(esc[0]); ov.why.push_back(kSure); ov.kind.push_back(knd);
                if (esc_n == 2) { ov.text.push_back(esc[1]); ov.why.push_back(kSure); ov.kind.push_back(kInside); }
            }
            jov.push_back(rb);
            json_follow(c, jv, jv.size() - 1);
            if (!c.on) break;
        }
        if (ov.text.size() <= given) return;
        tokenize(ov, given, ahead, n_ahead, gen_cap, jd);
    }
    void generate(Overlay& ov, Cursor& c, size_t limit, uint32_t stop_cap = UINT32_MAX) const {
        View v{*this, &ov};
        float all = 1.f;
        const auto put = [&](uint8_t b, int8_t w, int8_t kind = kInside) { ov.text.push_back(b); ov.why.push_back(w); ov.kind.push_back(kind); all *= chance(w); feed(c, v, v.size() - 1, false); return c.on && all >= par_.least; };
        const auto put_all = [&](const std::string& s, size_t from, int8_t w) { for (size_t i = from; i < s.size(); ++i, w = kSure) if (!put(static_cast<uint8_t>(s[i]), w)) return false; return true; };
        std::string val;
        const uint32_t begin = v.size();
        const uint32_t base_stop = c.h <= answer_ ? answer_ : UINT32_MAX; // the end of the prompt does not go on with the answer
        const uint32_t stop = std::min(base_stop, stop_cap);
        if (diff_hunk_ && !diff_in_add_ && diff_ctx_streak_ >= 1 && v.size() == diff_line_start_ &&
            c.on && !c.open && c.h < stop && ov.text.size() < limit) {
            ov.text.push_back(' '); ov.why.push_back(kSure); ov.kind.push_back(literal(c));
            c.fo = v.size(); c.ft = c.h;
        }
        while (ov.text.size() < limit && c.on) {
            const uint32_t p = v.size();
            if (c.h >= stop) { ov.closed = p == c.fo; return; }
            int8_t w = kSure;
            if (c.edit >= 0) { // in the middle of an edit
                if (!put_all(c.edit_to, p - c.wo, why(kEdit, edits_[static_cast<size_t>(c.edit)].ok))) return;
                if (c.edit >= 0) return;
                continue;
            }
            // A field that is known to change. Its beginning may be the same as before.
            if (p == c.fo || ((c.open || p == begin) && p > c.fo && p - c.fo < 160)) {
                uint32_t tend = 0;
                const int kind = field_value(c, v, val, w, tend);
                if (kind == kNoMore) { // so has the list, somewhere behind the last value
                    const size_t end = ov.ev.empty() ? 0 : ov.ev.back().at + ov.ev.back().len + 1 - size();
                    if (end < ov.text.size()) { ov.text.resize(end); ov.why.resize(end); ov.kind.resize(end); }
                    return;
                }
                if (kind < 0) { ov.closed = p == c.fo; return; }
                if (kind > 0) {
                    const uint32_t done = p - c.fo;
                    if (val.size() < done || val.compare(0, done, v.str(c.fo, p)) != 0 || tend >= p) return;
                    const uint8_t d = v.at(tend);
                    const uint32_t end = tend + 1;
                    if (!put_all(val, done, w) || !put(d, val.size() == done ? w : int8_t{kSure})) return;
                    if (c.open || c.h != end) { c.open = c.dirty = false; c.region = false; c.h = end; c.fo = v.size(); c.ft = end; c.lit = 1; } // lined up otherwise
                    continue;
                }
            }
            if (c.open && c.edit < 0) { // in the middle of a word that is always replaced
                uint32_t e;
                const Subst* sub = word_begun(v, c.wt, c.wo, p, &e);
                if (!sub || !put_all(sub->to, p - c.wo, why(kWord, sub->ok))) return;
                if (c.open) c.agreed += c.kept;
                c.kept = 0;
                c.open = false; c.dirty = false; c.h = e; c.lit = 1; c.lost = 0; c.region = false;
                continue;
            }
            if (c.open || c.h >= p) return; // inside a difference that nothing explains
            uint32_t skip;
            const int32_t x = edits_.empty() ? -1 : edit_at(v, p, c.h, skip, val);
            if (x == kClash) return;
            if (x >= 0) {
                w = why(kEdit, edits_[static_cast<size_t>(x)].ok);
                if (val.empty()) { if (c.h + skip >= std::min(p, stop) || !put(v.at(c.h + skip), w)) return; continue; }
                if (!put_all(val, 0, w)) return;
                if (c.edit >= 0 || c.open) return;
                continue;
            }
            const uint8_t b = v.at(c.h);
            if (c.twins && twins_differ(c, v)) return;
            if (!subst_.empty() && is_word(b) && !is_digit(b) && !is_word(v.at(c.h - 1)) && v.event_at(c.ft) < 0) { // a word that is always replaced
                uint32_t e = c.h;
                while (e < std::min(p, stop) && e - c.h < 49 && is_word(v.at(e))) ++e;
                const auto it = subst_.find(v.str(c.h, e));
                if (it != subst_.end()) {
                    if (!put_all(it->second.to, 0, why(kWord, it->second.ok))) return;
                    if (c.open) c.agreed += c.kept;
                    c.kept = 0;
                    c.open = false; c.dirty = false; c.h = e; c.lit = 1; c.lost = 0; c.region = false;
                    continue;
                }
            }
            if (!put(b, kSure, literal(c))) return;
            if (diff_hunk_ && b == '\n') {
                if (diff_ctx_streak_ >= 1 && ov.text.size() < limit && c.h < stop) {
                    const uint32_t saved_h = c.h;
                    ov.text.push_back(' '); ov.why.push_back(kSure); ov.kind.push_back(literal(c));
                    c.h = saved_h; c.fo = v.size(); c.ft = saved_h;
                } else {
                    return;
                }
            }
        }
    }
    static constexpr int kNoMore = -2;
    // 1: `val` is the value, 0: the field is not known to change, -1: it changes and nothing explains it, kNoMore: its
    // source has ended.
    int field_value(const Cursor& c, const View& v, std::string& val, int8_t& w, uint32_t& tend) const {
        const int32_t i = v.event_at(c.ft);
        uint32_t s, n;
        if (i < 0) {
            if (!first_value(c, v, tend, s, n)) return c.open ? -1 : 0;
            if (c.agreed < par_.need) return -1;
            w = kGuess; val = v.str(s, s + n);
            return 1;
        }
        const Event& was = v.ev(i);
        tend = was.at + was.len;
        w = kSure;
        bool clash = false; // two rules that were right before say different things
        int proven = 0;
        std::string x;
        const auto offer = [&](int8_t why, int ok) {
            if (ok == 0 && c.agreed < par_.need) return;
            if (ok > 0 && proven > 0 && x != val) clash = true;
            if (chance(why) > (w < 0 ? 0.f : chance(w)) || (ok > 0 && proven == 0)) { w = why; val.swap(x); }
            proven = std::max(proven, ok);
        };
        if (!source_of(c, v, was, s, n)) { if (n == kEnd && was.src_ok) return kNoMore; }
        else { x = v.str(s, s + n); offer(why(kSource, was.src_ok), was.src_ok); }
        if (was.has_stride && was.num + was.stride >= 0) {
            x = std::to_string(was.num + was.stride);
            if (v.at(was.at) == '0' && was.len > x.size()) x.insert(0, was.len - x.size(), '0');
            offer(why(kCount, was.count_ok), was.count_ok);
        }
        x = v.str(was.at, was.at + was.len); offer(why(kSame, was.same_ok), was.same_ok);
        if (clash) return -1;
        return w < 0 ? -1 : 1;
    }
    // The second record: a field before this one moved to another place of the source, and this value stood beside it.
    bool first_value(const Cursor& c, const View& v, uint32_t& tend, uint32_t& s, uint32_t& n) const {
        if (c.anchor < 0 || c.ft < answer_) return false;
        const Event& a = v.ev(c.anchor);
        if (a.at < c.ft || a.at > c.fo) return false;
        uint32_t t = c.ft;
        while (t < v.size() && t - c.ft < 60 && !v.ends_field(t)) ++t;
        if (t >= v.size() || t - c.ft >= 60 || !has_word(v, c.ft, t)) return false;
        const std::string old = v.str(c.ft, t);
        const uint32_t lo = line_start(a.src0);
        uint32_t hi = a.src0;
        while (hi < answer_ && text_[hi] != '\n' && hi - a.src0 < 400) ++hi;
        const std::string_view all = view(0, hi);
        for (size_t o = all.find(old, std::max(lo, a.src0 > 400 ? a.src0 - 400 : 0u)); o != std::string_view::npos; o = all.find(old, o + 1)) {
            Event w{}; w.at = c.ft; w.len = t - c.ft; w.src = static_cast<uint32_t>(o); w.has_src = true; w.rule = a.rule;
            if (o > 0 && is_word(text_[o - 1]) && is_word(text_[o])) continue;
            if (next_source(w, &a, s, n)) { tend = t; return true; }
        }
        return false;
    }

    static bool safe_cut(uint8_t a, uint8_t b) noexcept { // the tokenizer splits between a and b whatever stands around
        if (a >= 0x80 || b >= 0x80) return false;
        if (is_digit(a) != is_digit(b)) return true;
        if (is_digit(a)) return false;
        const bool sb = b == ' ' || b == '\t' || b == '\n' || b == '\r';
        if (a == '\n') return !sb;
        if (is_alpha(a)) return !is_alpha(b);
        return a > ' ' && (b == ' ' || b == '\t');
    }
    // Ids of the text; what a special token has around it is split there.
    bool encode_span(const uint8_t* data, size_t len, int32_t* out, size_t out_cap, size_t& out_n) const {
        out_n = 0u;
        for (size_t a = 0u; a < len;) {
            const void* hit = std::memchr(data + a, kEsc, len - a);
            const size_t q = hit ? static_cast<size_t>(static_cast<const uint8_t*>(hit) - data) : len;
            if (q > a) {
                const size_t seg_len = q - a;
                if (out_n + seg_len > out_cap) return false;
                const int k = tk_.encode(tk_.ctx, data + a, static_cast<int>(seg_len), out + out_n, static_cast<int>(seg_len));
                if (k <= 0) return false;
                out_n += static_cast<size_t>(k);
            }
            if (q + kEscLen > len) break;
            const int32_t id = (data[q + 1u] & 0x3F) << 12 | (data[q + 2u] & 0x3F) << 6 | (data[q + 3u] & 0x3F);
            if (std::find(special_.begin(), special_.end(), id) == special_.end()) break; // mixed up by a change
            if (out_n >= out_cap) return false;
            out[out_n++] = id;
            a = q + kEscLen;
        }
        return true;
    }
    void tokenize(const Overlay& ov, size_t given, const int32_t* ahead, int n_ahead, int cap, DraftSink& d) const {
        // Start at a token of the answer in front of which the tokenizer always splits.
        size_t t = begs_.size();
        uint32_t cut = size();
        bool found = false;
        for (int back = 0; back < 24 && t > 0; ++back) {
            if (safe_cut(text_[cut - 1], cut < size() ? text_[cut] : ov.text[0]) || text_[begs_[t - 1]] == kEsc) { found = true; break; }
            cut = begs_[--t];
        }
        if (!found) return;
        const size_t head = static_cast<size_t>(size() - cut);
        const size_t total_len = head + ov.text.size();
        constexpr size_t kStackBytes = 256u;
        uint8_t s_stack[kStackBytes];
        int32_t id_stack[kStackBytes];
        std::vector<uint8_t> s_heap;
        std::vector<int32_t> id_heap;
        uint8_t* s_ptr = s_stack;
        int32_t* id_ptr = id_stack;
        if (total_len > kStackBytes) {
            s_heap.resize(total_len);
            id_heap.resize(total_len);
            s_ptr = s_heap.data();
            id_ptr = id_heap.data();
        }
        if (head > 0u) std::memcpy(s_ptr, text_.data() + cut, head);
        if (!ov.text.empty()) std::memcpy(s_ptr + head, ov.text.data(), ov.text.size());
        size_t ids_n = 0u;
        if (!encode_span(s_ptr, total_len, id_ptr, total_len, ids_n)) return;
        const size_t own = begs_.size() - t, skip = own + static_cast<size_t>(n_ahead);
        if (ids_n <= skip) return;
        for (size_t i = 0; i < skip; ++i) if (id_ptr[i] != (i < own ? toks_[t + i] : ahead[i - own])) return;
        size_t pos = head + given;
        for (size_t i = skip; i < ids_n && d.n < cap; ++i) {
            if (id_ptr[i] == tk_.user || id_ptr[i] == tk_.assistant) break; // the next message
            const std::string_view text = tk_.text(tk_.ctx, id_ptr[i]);
            const bool special = text.empty();
            const size_t e = pos + (special ? kEscLen : text.size());
            if (e > total_len || special != (s_ptr[pos] == kEsc)) break;
            if (!special) { // may change with the text that follows
                if (e >= total_len && !(ov.closed && ends_unit(s_ptr, total_len))) break;
                if (e + 1 >= total_len && e < total_len && !ov.closed && !safe_cut(s_ptr[e - 1], s_ptr[e])) break;
            }
            float p = 1.f; int8_t w = kSure;
            for (size_t k = pos; k < e; ++k) if (const int8_t x = ov.why[k - head]; x >= 0) { p *= chance(x); if (w < 0) w = x; }
            if (w < 0) {
                w = ov.kind[pos - head];
                if (w == kLiteral && d.n > 0) ++w; // the token before was right
                p = w == kInside ? par_.inside : chance(w);
            }
            d.token[d.n] = id_ptr[i];
            if (d.p) d.p[d.n] = p;
            if (d.why) d.why[d.n] = w;
            ++d.n;
            if (id_ptr[i] == tk_.eos) break;
            pos = e;
        }
    }
    // The text stops in front of a value: is its last token complete whatever the value is?
    static bool ends_unit(const uint8_t* s, size_t n) noexcept {
        if (n < 2) return false;
        const uint8_t a = s[n - 1], b = s[n - 2];
        if (is_word(a) || a == ' ' || a == '\n') return false;
        return b == ' ' || !(is_word(b) || b == '\n');
    }

    // Track the end of control/DSML framing tags (`</think>`, `<｜DSML｜ calls>`,
    // `<｜DSML｜ invoke ...>`, `<｜DSML｜ parameter ...>`) inside the answer so verbatim
    // framing headers repeated from prior turns do not satisfy the K > 15 staged-SWA body gate.
    void update_framing_boundary(uint32_t from, bool is_special) noexcept {
        constexpr uint32_t kMaxSpecialTagBytes = 160u;
        const auto after_angle = [&](uint32_t pos) noexcept -> bool {
            return (pos > answer_ && text_[pos - 1] == '<') ||
                   (pos > answer_ + 1u && text_[pos - 2] == '<' && text_[pos - 1] == '/');
        };
        if (is_special) {
            framing_end_ = size();
            if (after_angle(from)) {
                special_tag_open_ = true;
                special_tag_start_ = size();
            } else {
                special_tag_open_ = false;
            }
            return;
        }
        // Also recognize literal UTF-8 `｜DSML｜` (10 bytes: EF BD 9C 'D' 'S' 'M' 'L' EF BD 9C)
        // immediately after `<` or `</` when a tokenizer emits it as literal text.
        static constexpr uint8_t kDsmlUtf8[10] = {
            0xEF, 0xBD, 0x9C, 'D', 'S', 'M', 'L', 0xEF, 0xBD, 0x9C
        };
        for (uint32_t p = from; p < size(); ++p) {
            if (special_tag_open_) {
                const uint8_t b = text_[p];
                if (b == '>') {
                    framing_end_ = p + 1u;
                    special_tag_open_ = false;
                } else if (b == '\n' || (p - special_tag_start_) >= kMaxSpecialTagBytes) {
                    special_tag_open_ = false;
                } else {
                    framing_end_ = p + 1u;
                }
            }
            if (!special_tag_open_ && p + 1u >= answer_ + 11u) {
                const uint32_t start = p + 1u - 10u;
                if (start >= answer_ && after_angle(start) &&
                    std::memcmp(text_.data() + start, kDsmlUtf8, sizeof(kDsmlUtf8)) == 0) {
                    special_tag_open_ = true;
                    special_tag_start_ = p + 1u;
                    framing_end_ = p + 1u;
                }
            }
        }
    }

    Tokenizer tk_;
    Params    par_;
    std::vector<uint8_t>  text_;
    std::vector<int32_t>  toks_;
    std::vector<uint32_t> begs_; // where the tokens start in `text_`; shorter than `toks_` while some wait
    std::vector<int32_t>  special_; // the tokens without text that occurred
    std::vector<int32_t>  head_, prev_;
    uint32_t              head_mask_ = 0u;
    mutable std::vector<int32_t> word_head_;
    mutable uint32_t             word_mask_ = 0u;
    mutable std::vector<Word>    words_; // of the prompt (built lazily on first occurrences() call)
    mutable uint32_t             words_read_ = 0, word_from_ = 0; // text looked at, and where its last word begins
    std::vector<Event>    ev_;
    std::vector<Edit>     edits_;
    std::unordered_map<std::string, Subst> subst_;
    float    hits_[kWhys]{}, seen_[kWhys]{};
    size_t   prompt_ = SIZE_MAX; // its tokens
    size_t   right_ = 0;         // tokens of the answer that the draft had right
    uint32_t answer_ = UINT32_MAX;
    uint32_t think_end_ = UINT32_MAX; // byte offset immediately before `</think>` in the answer
    Cursor   cur_{};
    bool     observing_ = false;
    bool     gutter_used_ = false;
    uint32_t last_good_h_ = 0u;
    uint32_t last_good_ans_ = 0u;
    std::vector<uint8_t> jtext_;
    Cursor   jcur_{};
    JsonDecodeState jst_{};
    uint32_t jstr_start_ = 0u;
    uint32_t jlast_good_h_ = 0u;
    uint32_t jlast_good_ans_ = 0u;
    bool     src_dec_built_ = false;
    std::vector<uint8_t> src_dec_;
    std::vector<int32_t> shead_, sprev_;
    uint32_t shead_mask_ = 0u;
    Cursor   scur_{};
    bool     diff_hunk_ = false;
    bool     diff_in_add_ = false;
    uint32_t diff_line_start_ = UINT32_MAX;
    uint32_t diff_saved_h_ = 0u;
    int      diff_ctx_streak_ = 0;
    uint32_t framing_end_ = 0u;
    uint32_t special_tag_start_ = 0u;
    bool     special_tag_open_ = false;
};

// What a step calls. Copies are optional: if memory runs out, `e` is gone and the request goes on without them, because an
// error in a step stops every node. Only rank 0 has an `e`, the others get its drafts.
inline void commit(std::unique_ptr<EditCopy>& e, const std::vector<int32_t>& prompt, int32_t tok) noexcept {
    if (!e) return;
    try {
        if (!e->has_prompt()) e->store_prompt(prompt.data(), prompt.size());
        e->store(tok);
    } catch (...) { e.reset(); }
}
// Works through the tokens since the last draft, at first the whole prompt, then EditCopy::propose().
inline Draft draft(std::unique_ptr<EditCopy>& e, int cap, const int32_t* ahead = nullptr, int n_ahead = 0) noexcept {
    if (!e) return {};
    try {
        e->catch_up();
        return e->propose(cap, ahead, n_ahead);
    } catch (...) { e.reset(); }
    return {};
}

// Wide counterpart of draft(): fills caller-owned buffers up to min(cap, EditCopy::kWideMaxCap).
inline int draft_wide(std::unique_ptr<EditCopy>& e, int32_t* out_toks, float* out_probs, int cap,
                      int8_t* out_why = nullptr, const int32_t* ahead = nullptr, int n_ahead = 0,
                      bool prior_phase_only = false) noexcept {
    if (!e) return 0;
    try {
        e->catch_up();
        if (prior_phase_only && !e->has_multi_confirmed_copy(EditCopy::kMultiWideMinLitBytes)) return 0;
        return e->propose_wide(out_toks, out_probs, cap, out_why, ahead, n_ahead, prior_phase_only);
    } catch (...) { e.reset(); }
    return 0;
}

inline bool has_prior_phase_anchor(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->is_caught_up() && e->has_prior_phase_anchor();
}

inline bool has_multi_confirmed_copy(const std::unique_ptr<EditCopy>& e,
                                     uint32_t min_lit_bytes = EditCopy::kMultiMinLitBytes) noexcept {
    return e && e->is_caught_up() && e->has_multi_confirmed_copy(min_lit_bytes);
}

inline bool has_strong_unique_anchor(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->has_strong_unique_anchor();
}
inline bool has_confirmed_wide_copy(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->has_confirmed_wide_copy();
}
inline bool has_prior_confirmed_copy(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->has_prior_confirmed_copy();
}
inline bool has_active_transform(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->has_active_transform();
}
inline bool has_pending_prompt(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->pending_prompt_tokens() > 0u;
}

// The first `n` tokens of the draft. False if there is no memory for them: the step goes on without the copy.
inline bool take(const Draft& d, int n, std::vector<int32_t>& out) noexcept {
    try { out.assign(d.token, d.token + n); return true; } catch (...) { return false; }
}

// How many tokens of the draft to verify: as many as yield the most above what the time costs at `rate` tokens per ms,
// the speed of the request's steps with the drafter. 0: none. `chain` is the chance that the tokens in front of the
// draft hold. The step yields `tokens` and takes `ms` without the draft, step_ms(k) with k tokens of it.
// Never one token alone: these were right too rarely to pay for their row, in prose none of them.
inline constexpr int kMinCopyK = 2;
template <typename StepMs>
int best_length(const Draft& d, double rate, double chain, double tokens, double ms, StepMs&& step_ms) {
    double best = 0.0;
    int len = 0;
    for (int k = 1; k <= d.n; ++k) {
        chain *= static_cast<double>(d.p[k - 1]);
        tokens += chain;
        const double gain = tokens - rate * (step_ms(k) - ms);
        if (gain > best) { best = gain; len = k; }
    }
    return len >= kMinCopyK ? len : 0;
}

// A draft instead of the drafter's has to promise this many tokens more: what it promises is less certain.
inline constexpr double kFrontMargin = 0.2;

// Several chats at once (DS41_EDIT_COPY_CHATS) share the rows of a pass, and the row budget picks the drafts of all of them
// by their chance. offer() decides what one chat enters with: the drafter's tokens alone, with a copy behind them, or a
// copy in their place. The drafter has run by then, so its tokens and their chances are known.
enum class Offer : uint8_t { kNoCopy, kBehind, kInstead };
// Only in an answer that copies: below one right token in four, copies earned less than the rows they took from others.
inline constexpr size_t kChatsRightOneIn = 4;
inline constexpr float  kRowWorth = 0.5f;      // a draft with a smaller chance seldom gets a row
inline constexpr size_t kChatsLearnMost = 64;  // tokens of the answer per step (catch_up): all chats wait for the one that reads

// Bounded post-commit catch-up for multi-chat requests so the next step's pure const
// preview_front_draft() sees freshly committed tokens without mutating state before
// step_committed_mutation. Swallows OOM cleanly by resetting `e`, matching commit() and front_draft().
inline void catch_up_bounded(std::unique_ptr<EditCopy>& e, size_t max_tokens = kChatsLearnMost) noexcept {
    if (!e) return;
    try {
        e->catch_up(max_tokens);
    } catch (...) { e.reset(); }
}

inline void catch_up_all(std::unique_ptr<EditCopy>& e) noexcept {
    if (!e) return;
    try {
        e->catch_up();
    } catch (...) { e.reset(); }
}

inline bool has_live_caught_up_cursor(const std::unique_ptr<EditCopy>& e) noexcept {
    return e && e->is_caught_up() && e->has_live_cursor();
}

// Step-budgeted post-commit catch-up for ordinary <=15 multi-slot read-only copy previews:
// - Enforces a per-slot prompt token ceiling (`max_prompt_tokens`, 0 = unlimited) so 128 huge
//   prompts never allocate unbounded index RAM.
// - Shares `prompt_budget_inout` across all slots in a step so prompt indexing CPU stays bounded.
// - Once a slot's prompt is indexed, consumes zero prompt budget and catches up up to
//   `max_answer_tokens` freshly committed answer tokens in O(emitted).
// Swallows OOM cleanly by resetting `e`.
inline void catch_up_budgeted(std::unique_ptr<EditCopy>& e,
                              size_t& prompt_budget_inout,
                              size_t max_answer_tokens = kChatsLearnMost,
                              size_t max_prompt_tokens = 131072u) noexcept {
    if (!e || !e->has_prompt()) return;
    if (max_prompt_tokens > 0u && e->prompt_tokens() > max_prompt_tokens) return;
    try {
        const size_t pend_p = e->pending_prompt_tokens();
        if (pend_p > 0u) {
            if (prompt_budget_inout == 0u) return;
            const size_t take_p = std::min(pend_p, prompt_budget_inout);
            const size_t done_p = e->catch_up_units(take_p, max_answer_tokens);
            prompt_budget_inout = (done_p >= prompt_budget_inout) ? 0u : (prompt_budget_inout - done_p);
        } else if (e->pending_answer_tokens() > 0u) {
            (void)e->catch_up_units(0u, max_answer_tokens);
        }
    } catch (...) { e.reset(); }
}

// Pure read-only preview for pre-draft planning BEFORE step_committed_mutation:
// NEVER calls catch_up(), NEVER mutates EditCopy state, and NEVER destroys the index on exception.
// Returns an empty Draft if `ec` is null, not caught up, or fails right_one_in(kChatsRightOneIn).
inline Draft preview_front_draft(const EditCopy* ec, int cap, bool prior_phase_only = false) noexcept {
    if (!ec || cap < kMinCopyK) return {};
    try {
        if (!ec->right_one_in(kChatsRightOneIn)) return {};
        if (prior_phase_only && !ec->has_multi_confirmed_copy(EditCopy::kMultiMinLitBytes)) return {};
        return ec->propose(cap, nullptr, 0, prior_phase_only);
    } catch (...) {}
    return {};
}

struct FreeCopyPreview {
    int   good_k     = 0;
    float useful_exp = 0.0f;
    bool  eligible   = false;
};

// Exact zero-neural copy eligibility shared between pre-draft preview and execution.
inline FreeCopyPreview evaluate_zero_neural_copy(const Draft& d, bool long_enabled) noexcept {
    FreeCopyPreview out{};
    if (d.n < kMinCopyK) return out;
    float cum = 1.0f;
    double useful = 0.0;
    double margin = 0.0;
    int good = 0;
    for (int j = 0; j < d.n; ++j) {
        cum *= d.p[j];
        if (cum < kRowWorth) break;
        useful += static_cast<double>(cum);
        margin += static_cast<double>(cum - kRowWorth);
        ++good;
    }
    if (good < kMinCopyK) return out;
    const bool ok = long_enabled
        ? (useful >= static_cast<double>(kMinCopyK - 1) + kFrontMargin)
        : (margin > kFrontMargin);
    if (!ok) return out;
    out.good_k     = good;
    out.useful_exp = static_cast<float>(useful);
    out.eligible   = true;
    return out;
}

// Bounded catch_up + right_one_in check + propose for front-of-step multi-slot copy planning.
// Swallows OOM cleanly by resetting `e`, matching draft() and offer().
inline Draft front_draft(std::unique_ptr<EditCopy>& e, int cap) noexcept {
    if (!e || cap < kMinCopyK) return {};
    try {
        e->catch_up(kChatsLearnMost);
        if (!e->right_one_in(kChatsRightOneIn)) return {};
        return e->propose(cap);
    } catch (...) { e.reset(); }
    return {};
}

// `survival` has the chance of each of the `drafted` tokens to be reached and right, and gets those of the chosen drafts.
// `copy` gets the copied tokens, at least kMinCopyK. All drafts together are at most `cap`.
inline Offer offer(std::unique_ptr<EditCopy>& e, int cap, const int32_t* drafted, std::vector<float>& survival,
                   std::vector<int32_t>& copy) noexcept {
    if (!e) return Offer::kNoCopy;
    try {
        e->catch_up(kChatsLearnMost);
        if (!e->right_one_in(kChatsRightOneIn)) return Offer::kNoCopy;
        const int k = static_cast<int>(survival.size());
        const auto chain = [](std::vector<float> s, const Draft& d) {
            float all = s.empty() ? 1.f : s.back();
            for (int j = 0; j < d.n && d.n >= kMinCopyK; ++j) s.push_back(all *= d.p[j]);
            return s;
        };
        const auto worth = [](const std::vector<float>& s) {
            double sum = 0.0;
            for (const float p : s) sum += std::max(0.f, p - kRowWorth);
            return sum;
        };
        const Draft alone = e->propose(cap), behind = k > 0 ? e->propose(cap - k, drafted, k) : Draft{};
        auto a = chain({}, alone), b = chain(survival, behind);
        const bool instead = worth(a) > worth(b) + kFrontMargin;
        if (!instead && static_cast<int>(b.size()) == k) return Offer::kNoCopy;
        const Draft& d = instead ? alone : behind;
        copy.assign(d.token, d.token + d.n);
        survival.swap(instead ? a : b);
        return instead ? Offer::kInstead : Offer::kBehind;
    } catch (...) { e.reset(); }
    return Offer::kNoCopy;
}

// What a step saves when the drafter does not run:
//   W=1: 6.6 ms, W=2: 4.0 ms (v0.19.0 offload budget), W=3: 2.10 + 0.25*k ms,
//   W=4: 1.80 + 0.10*k ms (~2.30 ms at K=5, ~2.50 ms at K=7; matches live TP4 P17F+DRAFT_VOCAB=1 profile).
inline double drafter_ms(int world_size, int k) noexcept {
    return world_size == 1 ? 6.6 : world_size == 2 ? 4.0 : world_size == 3 ? (2.10 + 0.25 * k) : (1.80 + 0.10 * k);
}

// DS41_EDIT_COPY_CHATS and DS41_COPY_DRAFT_CHATS: a number of chats at once. Anything else counts as not set, with a line
// in the log: it must not pass for 0, which switches the one off and the other on for any number.
inline int chats_from_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (*end == '\0' && n >= 0 && n <= 1024) return static_cast<int>(n);
    std::fprintf(stderr, "[ds41_engine] %s is not a number of chats, the default stays\n", name);
    return 0;
}

// DS41_COPY_DRAFT_CHATS: does the word-for-word lookup run in front of the drafter with `chats` at once? 0: with any number.
inline constexpr bool lookup_runs(int most, int chats) noexcept { return most == 0 || chats <= most; }

// DS41_EDIT_COPY: 0 = off (disables all single- and multi-chat edit-copy paths), 1 = on (default),
// 2 to 15 = on with at most this many tokens (up to DS41_EDIT_COPY_LONG when enabled).
// Also enables bounded ordinary <=15 read-only front-of-step copy previews across B=2..128 profiled chats.
// Read by rank 0, which drafts for all. One node has room for 11 tokens (kOneNodePrefillBankSlots).
// DS41_EDIT_COPY_CHATS: post-draft offer() path with 2 to this many chats at once, at most 8 (up to 128 when
// DS41_EDIT_COPY_LONG is enabled). Default 0 = post-draft offer() off (front-of-step ordinary <=15 previews
// remain controlled by DS41_EDIT_COPY).
// DS41_EDIT_COPY_GUTTER: 1 = line numbers of a tool are left out at once where the answer copies the lines without them.
// DS41_EDIT_COPY_JSON: 1 = match JSON-escaped string values in the answer against raw prompt text.
// DS41_EDIT_COPY_LONG: 0 = off (default, K <= 15 legacy in-place snapshot), 1 = lossless staged-SWA long copy up to 127,
// 16..191 = explicit long-copy ceiling up to kMaxVerifyRows - 1 (191). Also enables long >15 multi-slot copy bypass.
struct Config {
    static constexpr int    kMostChats                    = 8;
    static constexpr int    kMostChatsLong                = kMaxSlots;
    static constexpr int    kDefaultLongCopyK             = 127;
    static constexpr int    kMaxLongCopyK                 = kMaxVerifyRows - 1;
    // Ordinary <=15 read-only multi-slot copy preview policy (separate from DS41_EDIT_COPY_LONG
    // staged-SWA >15 and post-draft DS41_EDIT_COPY_CHATS offer()). Active whenever DS41_EDIT_COPY != 0.
    static constexpr int    kOrdinaryPreviewMaxK          = kv_layout::kMaxCopyK; // 15
    static constexpr int    kOrdinaryPreviewMaxChats      = kMaxSlots;            // 128
    static constexpr size_t kOrdinaryPreviewMaxPromptToks = 131072u;              // 128K RAM guard (~3.1 MiB/slot)
    static constexpr size_t kOrdinaryPreviewStepPromptWork = 8192u;               // bounded prompt-indexing CPU/step
    int  max_k       = 0;
    int  max_chats   = 0;
    bool gutter      = false;
    bool json_escape = false;
    int  long_max_k  = 0; // 0 = disabled (shipped default); > 0 = staged-SWA long-copy ceiling in [16..191]
    bool long_enabled() const noexcept { return max_k > 0 && long_max_k > 0; }
    bool several(int chats) const noexcept { return max_k > 0 && chats >= 2 && chats <= max_chats; }
    int  ordinary_preview_max_k() const noexcept {
        return max_k > 0 ? std::min(max_k, kOrdinaryPreviewMaxK) : 0;
    }
    bool ordinary_preview_eligible(int chats) const noexcept {
        return max_k >= kMinCopyK && chats >= 2 && chats <= kOrdinaryPreviewMaxChats;
    }
    static int long_max_k_from_env(int world_size = kWorldSize) noexcept {
        const int def = (world_size == 3 || world_size == kWorldSize) ? kDefaultLongCopyK : 0;
        const char* lv = std::getenv("DS41_EDIT_COPY_LONG");
        if (!lv || !*lv) return def;
        char* end = nullptr;
        const long n = std::strtol(lv, &end, 10);
        if (end == lv || *end != '\0' || n < 0) {
            std::fprintf(stderr, "[ds41_engine] DS41_EDIT_COPY_LONG is not a valid setting, the default stays\n");
            return def;
        }
        if (n == 0) return 0;
        if (n == 1) return kDefaultLongCopyK;
        if (n <= kv_layout::kMaxCopyK) return kv_layout::kMaxCopyK + 1;
        return static_cast<int>(std::min<long>(n, kMaxLongCopyK));
    }
    static Config from_env(int world_size) noexcept {
        const bool resident_ring = (world_size == 3 || world_size == kWorldSize);
        const int long_cap = long_max_k_from_env(world_size);
        const int chats_cap = long_cap > 0 ? kMostChatsLong : kMostChats;
        const int chats = std::min(chats_from_env("DS41_EDIT_COPY_CHATS"), chats_cap);
        const char* g = std::getenv("DS41_EDIT_COPY_GUTTER");
        bool gutter = resident_ring;
        if (g && *g) {
            if (std::strcmp(g, "1") == 0) gutter = true;
            else if (std::strcmp(g, "0") == 0) gutter = false;
            else std::fprintf(stderr, "[ds41_engine] DS41_EDIT_COPY_GUTTER is neither 0 nor 1, the default stays\n");
        }
        const char* j = std::getenv("DS41_EDIT_COPY_JSON");
        bool json_escape = resident_ring;
        if (j && *j) {
            if (std::strcmp(j, "1") == 0) json_escape = true;
            else if (std::strcmp(j, "0") == 0) json_escape = false;
            else std::fprintf(stderr, "[ds41_engine] DS41_EDIT_COPY_JSON is neither 0 nor 1, the default stays\n");
        }
        const int hard_cap = long_cap > 0 ? long_cap : kv_layout::kMaxCopyK;
        const char* v = std::getenv("DS41_EDIT_COPY");
        if (!v || !*v) return {hard_cap, chats, gutter, json_escape, long_cap};
        char* end = nullptr;
        const long k = std::strtol(v, &end, 10);
        if (*end != '\0' || k <= 0) return {};
        const int eff_k = k == 1 ? hard_cap : static_cast<int>(std::min<long>(k, hard_cap));
        return {eff_k, chats, gutter, json_escape, long_cap};
    }
};

} // namespace ds41::edit_copy

#endif // DS41_EDIT_COPY_HPP
