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
//
// Works on bytes, because the same value has other tokens behind a comma than behind a quotation mark. The caller turns
// ids into bytes and bytes into ids. Everything depends on the committed tokens of the request alone. The draft decides
// how many tokens a step yields, never which.
#ifndef DS41_EDIT_COPY_HPP
#define DS41_EDIT_COPY_HPP

#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cstdint>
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
    static constexpr int kMax = 32;
    int     n = 0;
    int32_t token[kMax]{};
    float   p[kMax]{};        // chance of the token, given the ones before it
    int8_t  why[kMax]{};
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

    // The prompt, then the tokens of the answer. They wait for catch_up(): only a request that runs alone drafts from
    // here, and a long prompt takes a while.
    void store_prompt(const int32_t* ids, size_t n) { toks_.assign(ids, ids + n); prompt_ = n; }
    void store(int32_t id) { toks_.push_back(id); }
    bool has_prompt() const noexcept { return prompt_ != SIZE_MAX; }
    // Until it has run, propose() gives nothing.
    void catch_up() {
        while (true) {
            if (begs_.size() == prompt_ && answer_ == UINT32_MAX) { answer_ = size(); index_words(); }
            if (begs_.size() == toks_.size()) return;
            learn(toks_[begs_.size()]);
        }
    }
    void append(int32_t id) { store(id); catch_up(); }
    // The answer starts here: what stands before may be a source of values.
    void begin_answer() { prompt_ = toks_.size(); catch_up(); }

    const Cursor& cursor() const noexcept { return cur_; }
    uint32_t size() const noexcept { return static_cast<uint32_t>(text_.size()); }
    const std::vector<Event>& events() const noexcept { return ev_; }
    const std::vector<Edit>& edits() const noexcept { return edits_; }
    std::string_view view(uint32_t a, uint32_t n) const noexcept { return {reinterpret_cast<const char*>(text_.data()) + a, n}; }

    // The next tokens of the answer, at most `cap`. With `ahead` they are the ones behind these tokens, if the answer
    // goes on with them.
    Draft propose(int cap, const int32_t* ahead = nullptr, int n_ahead = 0) const {
        Draft d{};
        cap = std::min(cap, Draft::kMax);
        if (cap <= 0 || !cur_.on || (begs_.size() != toks_.size() && !observing_)) return d;
        Overlay ov;
        View v{*this, &ov};
        Cursor c = cur_;
        for (int i = 0; i < n_ahead; ++i) {
            if (ahead[i] == tk_.eos) return d;
            for (const char b : bytes_of(ahead[i])) {
                ov.text.push_back(static_cast<uint8_t>(b)); ov.why.push_back(kSure); ov.kind.push_back(kSure);
                feed(c, v, v.size() - 1, false);
                if (!c.on) return d;
            }
        }
        const size_t given = ov.text.size();
        generate(ov, c, static_cast<size_t>(cap) * 7u + 8u + given);
        if (ov.text.size() <= given) return d;
        tokenize(ov, given, ahead, n_ahead, cap, d);
        return d;
    }

private:
    void learn(int32_t id) { // the next token that waits
        observe(id);
        const uint32_t from = size();
        const std::string s = bytes_of(id);
        if (static_cast<uint8_t>(s[0]) == kEsc && std::find(special_.begin(), special_.end(), id) == special_.end()) special_.push_back(id);
        text_.insert(text_.end(), s.begin(), s.end());
        begs_.push_back(from);
        if (answer_ != UINT32_MAX) {
            View v{*this, nullptr};
            for (uint32_t p = from; p < size(); ++p) feed(cur_, v, p, true);
            maybe_set_cursor();
        }
        index_tail();
    }

    // A token without text (a special token of the chat format) is kEsc and three bytes with its number.
    static constexpr uint8_t kEsc = 0xFF;
    static constexpr size_t kEscLen = 4;
    std::string bytes_of(int32_t id) const {
        const std::string_view s = tk_.text(tk_.ctx, id);
        if (!s.empty()) return std::string(s);
        const auto part = [&](int shift) { return static_cast<char>(0x80 | (id >> shift & 0x7F)); };
        return {static_cast<char>(kEsc), part(14), part(7), part(0)};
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
        if (c.lit >= kAgree && c.pending) { c.pending = false; if (real) const_cast<EditCopy*>(this)->learn_difference(v, c); }
        if (c.lit >= 12) { c.region = false; c.lost = 0; }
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
        for (uint32_t e = c.rt + kFirst; e <= last; ++e) {
            if (v.at(e - 1) != v.at(p) || !v.equal(e - kFirst, end - kFirst, kFirst)) continue;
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
    bool move_lines(uint32_t& line, int d) const noexcept {
        const uint32_t from = line;
        for (; d > 0; --d) {
            while (line < answer_ && line - from <= kNear && text_[line] != '\n') ++line;
            if (line >= answer_ || line - from > kNear) return false;
            ++line;
        }
        for (; d < 0; ++d) { if (line == 0 || from - line > kNear) return false; line = line_start(line - 1); }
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
        uint32_t i = line;
        for (int c = 0; c < pl.col; ++i) { if (i >= answer_ || text_[i] == '\n' || text_[i] == 0xFF) { n = kEnd; return false; } c += text_[i] == pl.delim; }
        while (i < answer_ && text_[i] == ' ') ++i;
        uint32_t e = i;
        const uint8_t stop = pl.end == ' ' && pl.delim != ' ' ? pl.delim : pl.end;
        while (e < answer_ && text_[e] != '\n' && text_[e] != stop && text_[e] != 0xFF) ++e;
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
        if (a == b || word_head_.empty()) return;
        int walked = 0;
        for (int32_t i = word_head_[word_hash(reinterpret_cast<const uint8_t*>(val.data()) + a, b - a)]; i >= 0 && walked < 256 && out.size() < cap; i = words_[static_cast<size_t>(i)].prev, ++walked) {
            const uint32_t at = words_[static_cast<size_t>(i)].at;
            if (at < a || at - a + val.size() > answer_ || std::memcmp(text_.data() + at - a, val.data(), val.size()) != 0) continue;
            const uint32_t end = at - a + static_cast<uint32_t>(val.size());
            if (end < answer_ && is_word(text_[end]) && is_word(static_cast<uint8_t>(val.back()))) continue;
            out.push_back(at - a);
        }
        std::reverse(out.begin(), out.end());
    }
    struct Word { uint32_t at; int32_t prev; };
    static uint32_t word_hash(const uint8_t* p, uint32_t n) noexcept { uint64_t h = n; for (uint32_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ULL; return static_cast<uint32_t>((h * 0x9E3779B97F4A7C15ULL) >> 48); }
    void index_words() {
        word_head_.assign(1u << 16, -1);
        for (uint32_t p = 0; p < answer_;) {
            if (!is_word(text_[p])) { ++p; continue; }
            const uint32_t a = p;
            while (p < answer_ && is_word(text_[p])) ++p;
            int32_t& h = word_head_[word_hash(text_.data() + a, p - a)];
            words_.push_back({a, h});
            h = static_cast<int32_t>(words_.size()) - 1;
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
    static constexpr uint32_t kBuckets = 1u << 15;
    static uint32_t hash8(const uint8_t* p) noexcept { uint64_t x; std::memcpy(&x, p, 8); x *= 0x9E3779B97F4A7C15ULL; return static_cast<uint32_t>(x >> 49); }
    void index_tail() {
        prev_.push_back(-1);
        if (size() < 8) return;
        if (head_.empty()) head_.assign(kBuckets, -1);
        const uint32_t b = hash8(text_.data() + size() - 8);
        prev_.back() = head_[b];
        head_[b] = static_cast<int32_t>(begs_.size()) - 1;
    }
    void maybe_set_cursor() {
        if (cur_.on && cur_.lost < 24) return;
        if (size() < 8 || head_.empty()) return;
        const uint32_t end = size();
        uint32_t best = 0, at_best[1 + Cursor::kTwins];
        int n = 0, walked = 0; // places with the longest match
        for (int32_t i = head_[hash8(text_.data() + end - 8)]; i >= 0 && walked < 32; i = prev_[static_cast<size_t>(i)], ++walked) {
            const uint32_t at = i + 1 < static_cast<int32_t>(begs_.size()) ? begs_[static_cast<size_t>(i) + 1] : end;
            if (at >= end) continue;
            uint32_t m = 0;
            while (m < at && m < 200 && text_[at - 1 - m] == text_[end - 1 - m]) ++m;
            if (m > best) { best = m; n = 0; }
            if (m == best && n <= Cursor::kTwins) at_best[n++] = at;
        }
        if (n > Cursor::kTwins || best < static_cast<uint32_t>(cur_.on ? par_.steal_match : par_.min_match) || (cur_.on && at_best[0] == cur_.h)) return;
        const View v{*this, nullptr};
        put_cursor(cur_, v, end, at_best[0], best);
        cur_.twins = static_cast<uint8_t>(n - 1);
        std::copy(at_best + 1, at_best + n, cur_.twin);
    }

    // --- draft -------------------------------------------------------------------------------------------------------
    static int8_t why(Why w, int n) noexcept { return static_cast<int8_t>(w + std::clamp(n, 0, 2)); }
    // Long agreement alone does not say that the answer copies. As long as less than a sixteenth of it was copied right,
    // it counts no more than a shorter one: a sentence may only begin like an earlier one.
    bool copies() const noexcept { return 16u * right_ >= begs_.size() - std::min(prompt_, begs_.size()); }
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
        if (answer_ == UINT32_MAX || !cur_.on) return;
        observing_ = true;
        const Draft d = propose(1);
        observing_ = false;
        if (d.n > 0 && d.token[0] == id) ++right_;
        if (d.n == 0 || d.why[0] < 0) return;
        const auto i = static_cast<size_t>(d.why[0]);
        hits_[i] = hits_[i] * 0.97f + (d.token[0] == id ? 1.f : 0.f);
        seen_[i] = seen_[i] * 0.97f + 1.f;
    }
    void generate(Overlay& ov, Cursor& c, size_t limit) const {
        View v{*this, &ov};
        float all = 1.f;
        const auto put = [&](uint8_t b, int8_t w, int8_t kind = kInside) { ov.text.push_back(b); ov.why.push_back(w); ov.kind.push_back(kind); all *= chance(w); feed(c, v, v.size() - 1, false); return c.on && all >= par_.least; };
        const auto put_all = [&](const std::string& s, size_t from, int8_t w) { for (size_t i = from; i < s.size(); ++i, w = kSure) if (!put(static_cast<uint8_t>(s[i]), w)) return false; return true; };
        std::string val;
        const uint32_t begin = v.size();
        const uint32_t stop = c.h <= answer_ ? answer_ : UINT32_MAX; // the end of the prompt does not go on with the answer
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
                c.open = false; c.h = e; c.lit = 1; c.region = false;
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
                    c.open = false; c.h = e; c.lit = 1; c.region = false;
                    continue;
                }
            }
            if (!put(b, kSure, literal(c))) return;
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
    bool encode(const std::vector<uint8_t>& s, std::vector<int32_t>& ids) const {
        for (size_t a = 0; a < s.size();) {
            const size_t q = static_cast<size_t>(std::find(s.begin() + static_cast<std::ptrdiff_t>(a), s.end(), kEsc) - s.begin());
            if (q > a) {
                const size_t n = ids.size();
                ids.resize(n + q - a);
                const int k = tk_.encode(tk_.ctx, s.data() + a, static_cast<int>(q - a), ids.data() + n, static_cast<int>(q - a));
                if (k <= 0) return false;
                ids.resize(n + static_cast<size_t>(k));
            }
            if (q + kEscLen > s.size()) break;
            const int32_t id = (s[q + 1] & 0x7F) << 14 | (s[q + 2] & 0x7F) << 7 | (s[q + 3] & 0x7F);
            if (std::find(special_.begin(), special_.end(), id) == special_.end()) break; // mixed up by a change
            ids.push_back(id);
            a = q + kEscLen;
        }
        return true;
    }
    void tokenize(const Overlay& ov, size_t given, const int32_t* ahead, int n_ahead, int cap, Draft& d) const {
        // Start at a token of the answer in front of which the tokenizer always splits.
        size_t t = begs_.size();
        uint32_t cut = size();
        bool found = false;
        for (int back = 0; back < 24 && t > 0; ++back) {
            if (safe_cut(text_[cut - 1], cut < size() ? text_[cut] : ov.text[0]) || text_[begs_[t - 1]] == kEsc) { found = true; break; }
            cut = begs_[--t];
        }
        if (!found) return;
        std::vector<uint8_t> s(text_.begin() + cut, text_.end());
        const size_t head = s.size();
        s.insert(s.end(), ov.text.begin(), ov.text.end());
        std::vector<int32_t> ids;
        if (!encode(s, ids)) return;
        const size_t own = begs_.size() - t, skip = own + static_cast<size_t>(n_ahead);
        if (ids.size() <= skip) return;
        for (size_t i = 0; i < skip; ++i) if (ids[i] != (i < own ? toks_[t + i] : ahead[i - own])) return;
        size_t pos = head + given;
        for (size_t i = skip; i < ids.size() && d.n < cap; ++i) {
            if (ids[i] == tk_.user || ids[i] == tk_.assistant) break; // the next message
            const bool special = s[pos] == kEsc;
            const size_t e = pos + (special ? kEscLen : tk_.text(tk_.ctx, ids[i]).size());
            if (e == pos) break;
            if (!special) { // may change with the text that follows
                if (e >= s.size() && !(ov.closed && ends_unit(s))) break;
                if (e + 1 >= s.size() && e < s.size() && !ov.closed && !safe_cut(s[e - 1], s[e])) break;
            }
            float p = 1.f; int8_t w = kSure;
            for (size_t k = pos; k < e; ++k) if (const int8_t x = ov.why[k - head]; x >= 0) { p *= chance(x); if (w < 0) w = x; }
            if (w < 0) {
                w = ov.kind[pos - head];
                if (w == kLiteral && d.n > 0) ++w; // the token before was right
                p = w == kInside ? par_.inside : chance(w);
            }
            d.token[d.n] = ids[i]; d.p[d.n] = p; d.why[d.n] = w; ++d.n;
            if (ids[i] == tk_.eos) break;
            pos = e;
        }
    }
    // The text stops in front of a value: is its last token complete whatever the value is?
    static bool ends_unit(const std::vector<uint8_t>& s) noexcept {
        const size_t n = s.size();
        if (n < 2) return false;
        const uint8_t a = s[n - 1], b = s[n - 2];
        if (is_word(a) || a == ' ' || a == '\n') return false;
        return b == ' ' || !(is_word(b) || b == '\n');
    }

    Tokenizer tk_;
    Params    par_;
    std::vector<uint8_t>  text_;
    std::vector<int32_t>  toks_;
    std::vector<uint32_t> begs_; // where the tokens start in `text_`; shorter than `toks_` while some wait
    std::vector<int32_t>  special_; // the tokens without text that occurred
    std::vector<int32_t>  head_, prev_;
    std::vector<int32_t>  word_head_;
    std::vector<Word>     words_; // of the prompt
    std::vector<Event>    ev_;
    std::vector<Edit>     edits_;
    std::unordered_map<std::string, Subst> subst_;
    float    hits_[kWhys]{}, seen_[kWhys]{};
    size_t   prompt_ = SIZE_MAX; // its tokens
    size_t   right_ = 0;         // tokens of the answer that the draft had right
    uint32_t answer_ = UINT32_MAX;
    Cursor   cur_{};
    bool     observing_ = false;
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

// What a step saves when the drafter does not run, measured on one and two Sparks (budget of v0.19.0).
inline double drafter_ms(int world_size, int k) noexcept {
    return world_size == 1 ? 6.6 : world_size == 2 ? 4.0 : 2.10 + 0.25 * k;
}

// DS41_EDIT_COPY: 0 = off, 1 = on, 2 to 15 = on with at most this many tokens. Read by rank 0, which drafts for all.
// On by default. One node has room for 11 tokens (kOneNodePrefillBankSlots).
struct Config {
    int max_k = 0;
    static Config from_env(int /*world_size*/) noexcept {
        const char* v = std::getenv("DS41_EDIT_COPY");
        if (!v || !*v) return {kv_layout::kMaxCopyK};
        char* end = nullptr;
        const long k = std::strtol(v, &end, 10);
        if (*end != '\0' || k <= 0) return {};
        return {k == 1 ? kv_layout::kMaxCopyK : static_cast<int>(std::min<long>(k, kv_layout::kMaxCopyK))};
    }
};

} // namespace ds41::edit_copy

#endif // DS41_EDIT_COPY_HPP
