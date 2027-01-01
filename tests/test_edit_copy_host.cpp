// Host tests of include/ds41_edit_copy.hpp: what the edit cursor learns, when it says nothing, and that no input breaks it.
#include "../include/ds41_edit_copy.hpp"
#include "../include/ds41_fast.h"
#include "edit_copy_toy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

static long g_room = -1; // so many more allocations succeed; negative: all
static bool g_ran_out = false;
void* operator new(std::size_t n) {
    if (g_room == 0) { g_ran_out = true; throw std::bad_alloc(); }
    if (g_room > 0) --g_room;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
// Keep the free behind the replacement delete boundary. GCC 13 can otherwise
// inline it into a vector destructor and diagnose a mismatched new/delete.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline))
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }

using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Walk { int tokens = 0, steps = 0, wrong = 0; double covered() const { return tokens ? 1.0 - double(steps) / tokens : 0; } };
// Writes `answer` step by step with drafts of the cursor, counted from byte `from`.
static Walk walk(Toy& toy, const std::string& prompt, const std::string& answer, size_t from, int cap = 15) {
    EditCopy e(tokenizer(toy));
    for (const int32_t t : toy.encode(prompt)) e.append(t);
    e.begin_answer();
    e.append(0);
    const auto ids = toy.encode(answer);
    Walk w; size_t at = 0;
    for (size_t i = 0; i < ids.size();) {
        const Draft d = e.propose(cap), again = e.propose(cap);
        CHECK(d.n == again.n && std::equal(d.token, d.token + d.n, again.token), "a draft must not change the state");
        size_t a = 0;
        while (a < static_cast<size_t>(d.n) && i + a < ids.size() && d.token[a] == ids[i + a]) ++a;
        const size_t take = std::min(a + 1, ids.size() - i);
        if (at >= from) { w.tokens += static_cast<int>(take); ++w.steps; w.wrong += d.n - static_cast<int>(a); }
        for (size_t j = 0; j < take; ++j, ++i) { at += toy.tok[static_cast<size_t>(ids[i])].size(); e.append(ids[i]); }
    }
    return w;
}

static const char* kNames[] = {"Aldona", "Bernard", "Celina", "Dorian", "Edyta", "Feliks", "Grazyna", "Hubert", "Irena", "Jakub"};
static const char* kTowns[] = {"Gdynia", "Opole", "Krosno", "Zamosc", "Leszno", "Elblag", "Tarnow", "Kielce", "Radom", "Sopot"};

// CSV in, JSON with other names of the keys and another order out. `behind`: other tables with the same values in front.
static void test_records(int behind) {
    std::string p, a = "[\n";
    for (int i = 0; i < behind; ++i) p += std::string(kTowns[i * 7 % 10]) + ";" + std::to_string(i * 13 % 997) + ";" + kNames[i * 3 % 10] + "\n";
    p += "id,name,town,sum\n";
    for (int i = 0; i < 10; ++i) {
        p += std::to_string(4100 + i * 37) + "," + kNames[i] + "," + kTowns[i] + "," + std::to_string(17 * i + 230) + "\n";
        a += "  {\n    \"town\": \"" + std::string(kTowns[i]) + "\",\n    \"customer\": \"" + kNames[i] + "\",\n    \"number\": " + std::to_string(4100 + i * 37) +
             ",\n    \"total\": " + std::to_string(17 * i + 230) + "\n  }" + (i < 9 ? ",\n" : "\n]\n");
    }
    Toy toy; size_t third = 0;
    for (int i = 0; i < 3; ++i) third = a.find("  {\n", third + 1);
    const Walk w = walk(toy, p, a, third);
    CHECK(w.covered() > 0.85, "records behind %d lines: covered %.2f, %d tokens in %d steps", behind, w.covered(), w.tokens, w.steps);
    CHECK(w.wrong * 20 < w.tokens, "records: %d wrong of %d", w.wrong, w.tokens);
}
static void test_numbered_lines() {
    std::string p, a;
    for (int i = 0; i < 9; ++i) { const std::string l = std::string(kNames[i]) + " went to " + kTowns[9 - i] + " and came back with " + kNames[(i + 3) % 10] + ".\n"; p += l; a += std::to_string(i + 1) + ". " + l; }
    Toy toy;
    const Walk w = walk(toy, p, a, a.find("3. "));
    CHECK(w.covered() > 0.85, "numbered lines: covered %.2f", w.covered());
}
// DS41_EDIT_COPY_GUTTER: an answer copies lines of a file that a tool showed with a number in front of each.
struct Pair { // the same request with the rule off and on
    Toy toy;
    std::unique_ptr<EditCopy> e[2];
    std::vector<int32_t> ids;
    Pair(const std::string& prompt, const std::string& answer) {
        const auto p = toy.encode(prompt); ids = toy.encode(answer);
        for (const int on : {0, 1}) { ds41::edit_copy::Params q; q.gutter = on; e[on] = std::make_unique<EditCopy>(tokenizer(toy), q); e[on]->store_prompt(p.data(), p.size()); e[on]->catch_up(); }
    }
    void append(int32_t t) { for (auto& x : e) x->append(t); }
    std::string text(const Draft& d) const { std::string s; for (int i = 0; i < d.n; ++i) s += toy.tok[static_cast<size_t>(d.token[i])]; return s; }
};
static bool same(const Draft& a, const Draft& b) { return a.n == b.n && std::equal(a.token, a.token + a.n, b.token) && std::equal(a.p, a.p + a.n, b.p) && std::equal(a.why, a.why + a.n, b.why); }
static const std::vector<std::string> kCode{"def first(value):", "    return longer_name(value)", "    # change the bound here", "", "if enabled:", "\tprint(first(value))", "", "", "else:",
                                            "    return empty_result()", "class Second(First):", "    def last(self):", "        self.closed = True"};
static std::string numbered(const std::vector<std::string>& lines, int from, const std::string& sep, size_t width, char fill, const std::string& nl) {
    std::string p;
    for (const auto& l : lines) { std::string n = std::to_string(from++); if (n.size() < width) n.insert(0, width - n.size(), fill); p += n + sep + l + nl; }
    return p;
}
static void test_line_numbers() {
    struct Form { const char* sep; size_t width; char fill; };
    for (const Form f : {Form{"\t", 0, ' '}, {"\t", 6, ' '}, {"→", 6, ' '}, {"→", 0, ' '}, {": ", 0, ' '}, {":", 0, ' '}, {"| ", 5, '0'}, {" | ", 0, ' '}}) for (const std::string nl : {"\n", "\r\n"}) for (const int from : {1, 95, 999994}) {
        const std::string p = "<file>\n" + numbered(kCode, from, f.sep, f.width, f.fill, nl);
        std::string a;
        for (const auto& l : kCode) a += l + nl;
        // Behind the first line break the next line is drafted as it stands behind its number, wherever a step begins.
        Pair q(p, a);
        std::vector<size_t> at{0}; // where the tokens begin
        for (const int32_t t : q.ids) at.push_back(at.back() + q.toy.tok[static_cast<size_t>(t)].size());
        for (size_t i = 0; i < q.ids.size(); ++i) {
            if (at[i] == kCode[0].size() + nl.size()) { // without the switch the number comes first here
                const std::string number = numbered({""}, from + 1, f.sep, f.width, f.fill, ""), x = q.text(q.e[0]->propose(15));
                CHECK(!x.empty() && x.compare(0, std::min(x.size(), number.size()), number, 0, std::min(x.size(), number.size())) == 0, "'%s' from %d, off: '%s'", f.sep, from, x.c_str());
            }
            for (const int ahead : {0, 1, 2}) {
                const size_t j = i + static_cast<size_t>(ahead);
                if (at[i] < kCode[0].size() + nl.size() || j >= q.ids.size()) continue;
                const Draft d = q.e[1]->propose(15, q.ids.data() + i, ahead);
                const std::string x = q.text(d), rest = a.substr(at[j]);
                CHECK(rest.compare(0, x.size(), x) == 0, "'%s' from %d, token %zu + %d: '%s' instead of '%.40s'", f.sep, from, i, ahead, x.c_str(), rest.c_str());
                CHECK(d.n >= std::min<int>(8, static_cast<int>(q.ids.size() - j) - 2), "'%s' from %d, token %zu + %d: only %d tokens", f.sep, from, i, ahead, d.n);
            }
            q.append(q.ids[i]);
        }
        // An answer that keeps the numbers gets the drafts it got before.
        Pair k(p, p);
        for (const int32_t t : k.ids) { CHECK(same(k.e[0]->propose(15), k.e[1]->propose(15)), "'%s' from %d: another draft for a line with its number", f.sep, from); k.append(t); }
    }
}
// What the draft goes on with once the answer has ended a line. `off`: the drafts are the ones without the rule.
static void test_line_numbers_kept() {
    const std::string a = "watch the first request finish\n", b = "check the second response time\n", c = "look at the third one as well\n";
    const auto next = [&](const std::string& p, const std::string& answer, bool* off = nullptr) {
        Pair q(p, answer);
        if (off) *off = true;
        for (const int32_t t : q.ids) { q.append(t); if (off) *off &= same(q.e[0]->propose(15), q.e[1]->propose(15)); }
        return q.text(q.e[1]->propose(15));
    };
    const auto starts = [](const std::string& s, const std::string& with) { return !with.empty() && s.compare(0, with.size(), with) == 0; };
    CHECK(starts(next("7\t" + a + "8\t" + b, a), "check the second"), "the first line is enough");
    CHECK(starts(next("7\t" + a + "8\t" + b, "x = \"" + a.substr(6)), "check the second"), "a line copied from its middle on");
    CHECK(starts(next("7\t" + a + "8\t        " + b, a), "        check"), "the spaces behind the number belong to the text");
    CHECK(starts(next("7\t8080: the first port\n8\t" + b, "8080: the first port\n"), "check the second"), "a number of the text with another separator");
    { // the cursor is set by the token with the line break itself
        int seen = 0;
        for (size_t n = 4; n < a.size(); ++n) {
            const std::string line = a.substr(a.size() - n), p = "7\t" + line + "8\t" + b;
            Pair q(p, line);
            for (size_t i = 0; i + 1 < q.ids.size(); ++i) q.append(q.ids[i]);
            if (q.ids.empty() || q.e[1]->cursor().on) continue;
            q.append(q.ids.back());
            if (q.e[1]->cursor().on) { ++seen; CHECK(q.e[1]->cursor().h == p.find("check") && q.e[1]->cursor().ft == p.find("check"), "set at the line break of '%s': at %u", line.c_str(), q.e[1]->cursor().h); }
        }
        CHECK(seen > 0, "no line sets the cursor with its last token");
    }
    // Is the space behind a colon one of the text? The first line of an answer often stands behind other text: `12: text` then.
    CHECK(starts(next("7:    " + a + "8:    " + b, "    " + a), "    check"), "the number and a colon, indented text");
    CHECK(starts(next("7:     " + a + "8:     " + b, "    " + a), "    check"), "the number, a colon and a space, indented text");
    CHECK(starts(next("7:     " + a + "8:     " + b, "    changed: " + a), "    check"), "the same behind a longer line");
    CHECK(starts(next("7:    " + a + "8: " + b, "    changed: " + a), " check"), "an indented line behind a longer one");
    CHECK(starts(next("7: " + a + "8: " + b, "x = \"" + a), "check"), "a first line behind other text");
    CHECK(starts(next("7:" + a + "8:    " + b, a), "    check"), "only the next line is indented");
    CHECK(starts(next("7:    " + a + "8:" + b, "    " + a), "check"), "the next line is not indented");
    CHECK(starts(next("7:    " + a + "8:" + b, "x = \"" + a), "check"), "the same behind other text");
    CHECK(starts(next("7:" + a + "8:    " + b, "    " + a), "    check"), "only the next line is indented, and the answer more");
    CHECK(starts(next("7: " + a + "8: " + b, "    " + a), "check"), "the answer is indented more");
    // The file was read twice, and an earlier edit has the text without numbers.
    CHECK(starts(next("7\t" + a + "8\t" + b + "9\t" + c + "again\n7\t" + a + "8\t" + b + "9\t" + c, a), "check the second"), "two places with numbers");
    CHECK(starts(next("7\t" + a + "8\t" + b + "9\t" + c + "edit\n" + a + b + c, a), "check the second"), "one place with numbers, one without");
    CHECK(next("7\t" + a + "8\t" + b + "again\n7\t" + a + "8\t" + c, a).empty(), "two places that go on differently behind the numbers");
    { // the field of the earlier text begins behind the number, too
        const std::string p = "7\t" + a + "8\t" + b;
        Pair q(p, a);
        for (const int32_t t : q.ids) q.append(t);
        CHECK(q.e[1]->cursor().h == p.find("check") && q.e[1]->cursor().ft == p.find("check"), "at %u, field at %u", q.e[1]->cursor().h, q.e[1]->cursor().ft);
    }
    bool off = false;
    std::string far; // too long to look for its start, whichever byte the search ends at
    for (int i = 0; i < 1500; ++i) far += "7\t";
    (void)next("Copy it.\n", "7\t" + a + "8\t" + b + a, &off); CHECK(off, "numbers of the answer itself");
    for (const std::string& p : {"7\t" + far + "x" + a + "8\t" + b, "7\t" + a + "9\t" + b, "7\t" + a + "7\t" + b, "7\t" + a + "8: " + b, "7\t" + a + b, a + "8\t" + b, "7. " + a + "8. " + b, "7," + a + "8," + b, "07:14:58 " + a + "07:14:59 " + b,
                                 "7\t" + a + "0000000008\t" + b, "7-" + a + "8-" + b, "7\t" + far + " " + a + "8\t" + b}) {
        (void)next(p, a + b, &off); CHECK(off, "no numbers of a tool: %.30s", p.c_str());
        (void)next(p, p, &off); CHECK(off, "the same, with the numbers: %.30s", p.c_str());
    }
    // Numbers that belong to the text and stay in the answer, also where the line was changed or left its beginning out.
    for (const std::string sep : {": ", " | ", "\t"}) {
        const std::string log = "1" + sep + a + "2" + sep + b + "3" + sep + c;
        (void)next(log, log, &off); CHECK(off, "a log with its numbers");
        (void)next(log, "1" + sep + "changed: " + a + "2" + sep + b, &off); CHECK(off, "a changed line with its number");
        (void)next(log, "4" + sep + a + "5" + sep + b, &off); CHECK(off, "lines with other numbers");
    }
}
static void test_line_numbers_switch() {
    using ds41::edit_copy::Config;
    const auto at = [](const char* v) { v ? setenv("DS41_EDIT_COPY_GUTTER", v, 1) : unsetenv("DS41_EDIT_COPY_GUTTER"); bool on = true; for (int w = 1; w <= 4; ++w) on &= Config::from_env(w).gutter; unsetenv("DS41_EDIT_COPY_GUTTER"); return on; };
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "2", "yes"}) CHECK(!at(v), "off: %s", v ? v : "unset");
    CHECK(at("1") && !ds41::edit_copy::Params{}.gutter, "on with 1 only");
    const auto logged = [&](const char* v) { // what the log says about a value
        std::FILE* f = std::tmpfile(); std::fflush(stderr);
        const int old = dup(2); dup2(fileno(f), 2); at(v); std::fflush(stderr); dup2(old, 2); close(old);
        std::rewind(f); char s[4096]; const size_t n = std::fread(s, 1, sizeof s, f); std::fclose(f);
        return std::string(s, n).find("DS41_EDIT_COPY_GUTTER is neither 0 nor 1") != std::string::npos;
    };
    CHECK(logged("2") && logged("yes") && logged("1 "), "a wrong value is not in the log");
    CHECK(!logged(nullptr) && !logged("") && !logged("0") && !logged("1"), "a line in the log for a good value");
    setenv("DS41_EDIT_COPY", "12", 1); CHECK(at("1") && !at("0"), "with a number of tokens"); unsetenv("DS41_EDIT_COPY");
    std::ifstream f("src/engine/14_c_api.cuh");
    const std::string api((std::istreambuf_iterator<char>(f)), {});
    CHECK(api.find("copies.gutter = engine->edit_copy_cfg.gutter;") != std::string::npos && api.find("}}, copies);") != std::string::npos, "a request gets the switch");
}
// The next value of a column is looked for in the first 16,000 bytes of its line, so a line of several MB costs nothing.
static void test_long_line() {
    for (const size_t len : {size_t{100}, size_t{15000}, size_t{20000}}) {
        std::string p = "id,name,town,sum\n", a = "[\n", name = "Elblag";
        while (name.size() < len) name += " x";
        for (int i = 0; i < 6; ++i) {
            p += std::to_string(4100 + i * 37) + "," + (i == 5 ? name : kNames[i]) + "," + kTowns[i] + "," + std::to_string(17 * i + 230) + "\n";
            a += "  {\n    \"town\": \"" + (i == 5 ? std::string() : std::string(kTowns[i]) + "\",\n    \"number\": " + std::to_string(4100 + i * 37) + "\n  },\n");
        }
        Toy toy;
        EditCopy e(tokenizer(toy));
        for (const int32_t t : toy.encode(p)) e.append(t);
        e.begin_answer();
        e.append(0);
        for (const int32_t t : toy.encode(a)) e.append(t);
        const Draft d = e.propose(8);
        const bool found = d.n > 0 && toy.tok[static_cast<size_t>(d.token[0])] == kTowns[5];
        CHECK(found == (len < 16000), "a value behind %zu bytes of its line: %s", len, found ? "found" : "not found");
        CHECK(found || d.n == 0, "no guess instead of a value that is too far away");
    }
}
// The value begins `at` bytes behind the start of its line: it is drafted as a whole or not at all, also where the limit
// cuts it or one of its letters.
static void test_cut_at_the_limit() {
    for (const std::string town : {"Sopot", "Pozna\xC5\x84", "Kyoto \xE4\xBA\xAC"})
        for (const std::string fill : {"x", "\xC5\xBC"}) // the letters in front of it, one and two bytes long
            for (size_t at = 15970; at <= 16012; ++at) {
                std::string p = "id,name,town,sum\n", a = "[\n", name;
                while (name.size() + 6 + fill.size() <= at) name += fill;
                name.resize(at - 6, ' '); // behind "4285," and in front of ","
                for (int i = 0; i < 6; ++i) {
                    p += std::to_string(4100 + i * 37) + "," + (i == 5 ? name : kNames[i]) + "," + (i == 5 ? town : kTowns[i]) + "," + std::to_string(17 * i + 230) + "\n";
                    a += "  {\n    \"town\": \"" + (i == 5 ? std::string() : std::string(kTowns[i]) + "\",\n    \"number\": " + std::to_string(4100 + i * 37) + "\n  },\n");
                }
                Toy toy;
                EditCopy e(tokenizer(toy));
                for (const int32_t t : toy.encode(p)) e.append(t);
                e.begin_answer();
                e.append(0);
                for (const int32_t t : toy.encode(a)) e.append(t);
                const Draft d = e.propose(8);
                std::string text;
                for (int i = 0; i < d.n; ++i) text += toy.tok[static_cast<size_t>(d.token[i])];
                const bool whole = at + town.size() < 16000; // the comma behind it is in reach
                CHECK(whole ? text.compare(0, town.size(), town) == 0 : text.empty(), "%zu bytes at %zu: '%s'", town.size(), at, text.c_str());
            }
}
// Columns are counted from the start of a line. The town stands so far inside its line that this start is not looked for,
// so it gives no place for the name behind it, above all not the one of another column.
static void test_no_start_of_line() {
    for (const size_t len : {size_t{100}, size_t{3000}}) {
        std::string p = "id,note,town,name,rank,sum\n", a = "[\n", note = "short";
        for (int i = 0; i < 6; ++i) {
            if (i == 5) while (note.size() < len) note += " x";
            p += std::to_string(4100 + i * 37) + "," + note + "," + kTowns[i] + "," + kNames[i] + "," + "rank" + kTowns[9 - i] + "," + std::to_string(17 * i + 230) + "\n";
            a += "  {\n    \"town\": \"" + std::string(kTowns[i]) + "\",\n    \"name\": \"" + (i == 5 ? std::string() : std::string(kNames[i]) + "\"\n  },\n");
        }
        Toy toy;
        EditCopy e(tokenizer(toy));
        for (const int32_t t : toy.encode(p)) e.append(t);
        e.begin_answer();
        e.append(0);
        for (const int32_t t : toy.encode(a)) e.append(t);
        const Draft d = e.propose(8);
        std::string text;
        for (int i = 0; i < d.n; ++i) text += toy.tok[static_cast<size_t>(d.token[i])];
        CHECK(len == 100 ? text.compare(0, 6, "Feliks") == 0 : text.empty(), "behind %zu bytes: '%s'", len, text.c_str());
    }
}
static void test_renamed_word() {
    std::string p = "def load(path):\n", a;
    for (int i = 0; i < 9; ++i) p += "    " + std::string(kNames[i]) + " = parse(path, " + kTowns[i] + ")\n";
    a = p; for (size_t i; (i = a.find("path")) != std::string::npos;) a.replace(i, 4, "source_file");
    Toy toy;
    const Walk w = walk(toy, p, a, a.find(kNames[2]));
    CHECK(w.covered() > 0.85, "renamed word: covered %.2f", w.covered());
}
static void test_special_tokens() { // the tags of a call are special tokens: they are drafted like the text around them
    Toy toy;
    std::vector<int32_t> call;
    const auto text = [&](const char* s) { for (const int32_t t : toy.encode(s)) call.push_back(t); };
    text("<"); call.push_back(0); text("invoke name=\"move\">\n<"); call.push_back(0); text("parameter name=\"from\">Gdynia</"); call.push_back(0); text("parameter>\n");
    EditCopy e(tokenizer(toy));
    for (const int32_t t : toy.encode("Earlier call:\n")) e.append(t);
    for (const int32_t t : call) e.append(t);
    e.begin_answer();
    for (const int32_t t : toy.encode("Now the same again.\n")) e.append(t);
    for (int i = 0; i < 4; ++i) e.append(call[static_cast<size_t>(i)]);
    const int left = static_cast<int>(call.size()) - 4, tag = static_cast<int>(std::find(call.begin() + 4, call.end(), 0) - call.begin()) - 4;
    const Draft d = e.propose(left - 1);
    CHECK(tag < left - 2 && d.n == left - 1 && std::equal(d.token, d.token + d.n, call.begin() + 4), "%d of %d tokens", d.n, left);
    const Draft t = e.propose(left - tag - 2, call.data() + 4, tag + 1); // behind tokens of the drafter, the last one a tag
    CHECK(t.n == left - tag - 2 && std::equal(t.token, t.token + t.n, call.begin() + 5 + tag), "%d of %d tokens", t.n, left - tag - 2);
}
// The same agreement of more than 32 bytes promises more in an answer that has been copying than behind 200 new words.
static void test_first_copy() {
    const std::string line = "Concurrency is about the structure of a program that is organized so that many tasks can make progress.\n";
    const std::string start = "Concurrency is about the structure of a program";
    std::string fresh;
    for (int i = 0; i < 200; ++i) { fresh += " n"; for (int x = i + 1; x > 0; x /= 26) fresh += static_cast<char>('a' + x % 26); }
    float p[2]{}; int why[2]{};
    for (const int copying : {0, 1}) {
        Toy toy;
        EditCopy e(tokenizer(toy));
        for (const int32_t t : toy.encode("Two notes.\n" + line)) e.append(t);
        e.begin_answer();
        if (copying) for (const int32_t t : toy.encode(line)) e.append(t);
        else for (const int32_t t : toy.encode(fresh + ".\n")) e.append(t);
        for (const int32_t t : toy.encode(start)) e.append(t);
        const Draft d = e.propose(8);
        CHECK(d.n > 0, "no draft"); p[copying] = d.p[0]; why[copying] = d.why[0];
    }
    CHECK(p[0] < p[1] - 0.1f && why[0] == 1 && why[1] >= 2, "chance %.2f (%d) behind new words, %.2f (%d) in a copy", p[0], why[0], p[1], why[1]);
}
static void test_disagreement() {
    Toy toy;
    EditCopy e(tokenizer(toy));
    for (const int32_t t : toy.encode("The gate of the garden is open today.\nThe gate of the garden is shut today.\n")) e.append(t);
    e.begin_answer();
    for (const int32_t t : toy.encode("So the answer. The gate of the garden is")) e.append(t);
    CHECK(e.propose(8).n == 0, "two places that go on differently must give nothing");
    CHECK(e.propose(0).n == 0, "no room, no draft");
}
// The answer copies the last lines in front of it to their end and past it.
static void test_end_of_prompt() {
    const std::string p = "The keys are in the drawer.\nThe lamp belongs to the neighbour of my aunt.\nPlease water the roses on Friday";
    const std::string a = "The lamp belongs to the neighbour of my aunt.\nPlease water the roses on Friday";
    Toy toy;
    const auto prompt = toy.encode(p), answer = toy.encode(a);
    EditCopy e(tokenizer(toy));
    CHECK(e.propose(8).n == 0, "no text");
    for (const int32_t t : prompt) e.append(t);
    CHECK(e.propose(8).n == 0, "no answer yet");
    e.begin_answer();
    CHECK(e.propose(8).n == 0, "nothing answered yet");
    int longest = 0;
    for (size_t i = 0; i < answer.size(); ++i) {
        for (int cap = 1; cap <= Draft::kMax; ++cap) {
            const Draft d = e.propose(cap);
            CHECK(d.n <= cap, "%d tokens, room for %d", d.n, cap);
            for (int j = 0; j < d.n && i + static_cast<size_t>(j) < answer.size(); ++j) CHECK(d.token[j] == answer[i + static_cast<size_t>(j)], "token %d at %zu", j, i);
            longest = std::max(longest, d.n);
        }
        for (size_t n = 1; i + n <= answer.size(); ++n) { // behind drafted tokens that reach the end
            const Draft d = e.propose(Draft::kMax, answer.data() + i, static_cast<int>(n));
            for (int j = 0; j < d.n && i + n + static_cast<size_t>(j) < answer.size(); ++j) CHECK(d.token[j] == answer[i + n + static_cast<size_t>(j)], "token %d behind %zu", j, n);
        }
        e.append(answer[i]);
    }
    CHECK(longest > 4, "only %d tokens", longest);
    (void)e.propose(Draft::kMax);
    for (const size_t n : {size_t{0}, size_t{1}}) { // a prompt of no or one token
        EditCopy s(tokenizer(toy));
        for (size_t i = 0; i < n; ++i) s.append(prompt[i]);
        s.begin_answer();
        for (const int32_t t : answer) { (void)s.propose(Draft::kMax); s.append(t); }
    }
}
// The answer copies whole messages of the conversation. A draft ends with the token that ends an answer, and never holds
// the beginning of the next message.
static void test_end_of_message(int32_t next) { // `next`: starts the message behind the answer
    Toy toy;
    const auto question = toy.encode("The keys are in the drawer.\nThe lamp belongs to the neighbour of my aunt.\nPlease water the roses on Friday.\n");
    auto call = toy.encode("The table is in the cellar and the ladder stands behind the garage.\n<");
    call.push_back(0);
    for (const int32_t t : toy.encode("move name=\"ladder\">\n")) call.push_back(t);
    std::vector<int32_t> prompt{Toy::kUser};
    const auto put = [&](const std::vector<int32_t>& v) { prompt.insert(prompt.end(), v.begin(), v.end()); };
    put(question); prompt.push_back(Toy::kAssistant);
    put(call); prompt.push_back(Toy::kEnd); prompt.push_back(next);
    put(toy.encode("Now write the whole letter once more and change nothing at all.\n")); prompt.push_back(Toy::kAssistant);
    call.push_back(Toy::kEnd);
    for (const auto& answer : {question, call}) {
        EditCopy e(tokenizer(toy));
        e.store_prompt(prompt.data(), prompt.size());
        int tags = 0, whole = 0;
        for (size_t i = 0; i < answer.size(); ++i) {
            e.catch_up();
            const int left = static_cast<int>(answer.size() - i);
            const Draft d = e.propose(Draft::kMax);
            const bool right = std::equal(d.token, d.token + std::min(d.n, left), answer.begin() + static_cast<std::ptrdiff_t>(i));
            CHECK(!right || d.n <= left, "%d tokens, %d left", d.n, left);
            for (int k = 0; k < d.n; ++k) CHECK(d.token[k] != Toy::kUser && d.token[k] != Toy::kAssistant && (d.token[k] != Toy::kEnd || k == d.n - 1), "token %d of the next message", k);
            tags += static_cast<int>(std::count(d.token, d.token + d.n, 0)); whole += right && d.n == left;
            for (int n = 1; n <= left; ++n) {
                const Draft t = e.propose(Draft::kMax, answer.data() + i, n);
                CHECK(t.n <= left - n, "%d tokens behind %d, %d left", t.n, n, left);
                CHECK(t.n == 0 || answer[i + static_cast<size_t>(n) - 1] != Toy::kEnd, "a draft behind the end of the answer");
            }
            e.store(answer[i]);
        }
        CHECK(whole > 0, "no draft reaches the end of the message");
        CHECK(answer.back() != Toy::kEnd || tags > 0, "the tag of the call is not drafted");
    }
}
// Requests come and go in a few slots, some continue a prompt or a whole earlier turn that another request still holds,
// and some are dropped in the middle. Each one has words and special tokens of its own: a draft may only hold those that
// its request has seen, and is the one a request alone on the machine would get.
static void test_slots_and_forks(uint32_t seed) {
    std::mt19937 g(seed);
    const auto r = [&](int n) { return static_cast<int>(g() % static_cast<uint32_t>(n)); };
    Toy toy;
    constexpr int kSpecials = 127; // tokens 1 to 126 have no text either
    toy.tok.resize(kSpecials);
    struct Request { std::unique_ptr<EditCopy> copy; std::vector<int32_t> seen; size_t prompt = 0; int words = 0; std::vector<Draft> drafts; };
    std::vector<Request> slot(3), gone;
    int born = 0, drafted = 0, tags = 0, forks = 0;
    const auto word = [&](int who, int i) { std::string s = "w"; for (int x = who * 8 + i; x > 0; x /= 26) s += static_cast<char>('a' + x % 26); return s; };
    const auto line = [&](int who) { return "- " + word(who, r(8)) + " meets " + word(who, r(8)) + " at " + word(who, r(8)) + " for " + std::to_string(10 + r(90)) + " days.\n"; };
    const auto special = [&](int who) { return 1 + (who * 6 + r(6)) % (kSpecials - 1); };
    const auto start = [&](std::vector<int32_t> prompt) {
        Request q;
        q.copy = std::make_unique<EditCopy>(tokenizer(toy));
        q.copy->store_prompt(prompt.data(), prompt.size());
        q.prompt = prompt.size(); q.seen = std::move(prompt); q.words = ++born;
        return q;
    };
    for (int step = 0; step < 90; ++step) {
        Request& q = slot[static_cast<size_t>(r(3))];
        const Request& other = slot[static_cast<size_t>(r(3))];
        if (!q.copy || r(8) == 0) { // the slot is given to a new request, whatever the old one was doing
            std::vector<int32_t> prompt;
            if (other.copy && r(2)) { prompt.assign(other.seen.begin(), other.seen.begin() + static_cast<std::ptrdiff_t>(r(2) ? other.seen.size() : other.prompt / 2)); ++forks; }
            std::string own;
            for (int i = 0; i < 5; ++i) own += line(born + 1);
            for (const int32_t t : toy.encode(own)) { prompt.push_back(t); if (r(6) == 0) prompt.push_back(special(born + 1)); }
            if (q.copy) { q.copy.reset(); gone.push_back(std::move(q)); }
            q = start(std::move(prompt));
        }
        std::vector<int32_t> more;
        if (r(4)) { const size_t at = static_cast<size_t>(r(static_cast<int>(q.seen.size()))); more.assign(q.seen.begin() + static_cast<std::ptrdiff_t>(at), q.seen.begin() + static_cast<std::ptrdiff_t>(std::min(at + 30, q.seen.size()))); }
        else more = toy.encode(line(q.words));
        if (r(2)) for (int i = 1 + r(3); i > 0; --i) { // small changes, also right at a special token
            const auto at = more.begin() + r(static_cast<int>(more.size()));
            if (const int kind = r(3); kind == 0) *at = special(q.words); else if (kind == 1) more.insert(at, special(q.words)); else if (more.size() > 1) more.erase(at);
        }
        for (const int32_t t : more) {
            q.copy->catch_up();
            const Draft d = q.copy->propose(15);
            for (int i = 0; i < d.n; ++i) {
                const std::string& s = toy.tok[static_cast<size_t>(d.token[i])];
                if (!s.empty() && s.find('w') == std::string::npos) continue;
                ++(s.empty() ? tags : drafted);
                CHECK(std::find(q.seen.begin(), q.seen.end(), d.token[i]) != q.seen.end(), "token %d '%s' of another request", d.token[i], s.c_str());
            }
            q.copy->store(t); q.seen.push_back(t); q.drafts.push_back(d);
        }
    }
    for (auto& q : slot) if (q.copy) { q.copy.reset(); gone.push_back(std::move(q)); }
    for (const Request& q : gone) { // each request again, with nobody beside it
        EditCopy alone(tokenizer(toy));
        for (size_t i = 0; i < q.prompt; ++i) alone.append(q.seen[i]);
        alone.begin_answer();
        for (size_t i = q.prompt; i < q.seen.size(); ++i) {
            const Draft x = alone.propose(15); const Draft& y = q.drafts[i - q.prompt];
            CHECK(x.n == y.n && std::equal(x.token, x.token + x.n, y.token) && std::equal(x.p, x.p + x.n, y.p), "request %d, token %zu: not the draft of the request alone", q.words, i - q.prompt);
            alone.append(q.seen[i]);
        }
    }
    CHECK(drafted > 0 && tags > 0 && forks > 0, "%d words and %d special tokens drafted, %d forks", drafted, tags, forks);
}
// Special tokens with numbers up to the last one of the model come out as they went in.
static void test_special_numbers() {
    Toy toy;
    toy.tok.resize(static_cast<size_t>(ds41::kVocabSize));
    for (int32_t id : {4, 63, 64, 127, 128, 4095, 4096, 128127, 128255, 128895, ds41::kVocabSize - 1}) {
        std::vector<int32_t> line = toy.encode("The sign on the gate says ");
        const size_t at = line.size();
        line.push_back(id);
        for (const int32_t t : toy.encode("and there is nothing else.\n")) line.push_back(t);
        EditCopy e(tokenizer(toy));
        for (const int32_t t : line) e.append(t);
        e.begin_answer();
        for (size_t i = 0; i < at; ++i) e.append(line[i]);
        const Draft d = e.propose(Draft::kMax);
        CHECK(d.n > 1 && d.token[0] == id && d.token[1] == line[at + 1], "special token %d: %d drafts, the first %d", id, d.n, d.n ? d.token[0] : -1);
    }
}
// A word may hold the byte 0xFF, which marks a special token in the text. Here a word and the two bytes behind it spell the
// mark of a special token with the number of the word. It is none, and nothing behind the end of the text is read.
static void test_word_like_a_mark() {
    struct Bytes { // every byte is a token, and one word has two
        int32_t word; std::string text; std::vector<std::string> byte;
    };
    const auto text = [](void* c, int32_t id) -> std::string_view {
        const auto& v = *static_cast<Bytes*>(c);
        return id == v.word ? std::string_view(v.text) : id >= 4 && id < 260 ? std::string_view(v.byte[static_cast<size_t>(id - 4)]) : std::string_view();
    };
    const auto encode = [](void*, const uint8_t* s, int n, int32_t* out, int cap) { for (int i = 0; i < n && n <= cap; ++i) out[i] = s[i] + 4; return n <= cap ? n : -1; };
    for (const int bits : {6, 7}) {
        const int32_t low = (1 << bits) - 1, word = bits == 6 ? 1 << 12 | 1 << 6 | 2 : low << 7 | low; // 7: both bytes behind it are 0xFF
        const int32_t first = word >> 2 * bits, b1 = 0x80 | (word >> bits & low), b2 = 0x80 | (word & low);
        Bytes v{word, {static_cast<char>(0xFF), static_cast<char>(0x80 | first)}, {}};
        for (int i = 0; i < 256; ++i) v.byte.emplace_back(1, static_cast<char>(i));
        EditCopy e({&v, text, encode, Toy::kEnd, Toy::kUser, Toy::kAssistant});
        const std::string before = "match_prefix_01 ";
        for (const char c : before) e.append(static_cast<uint8_t>(c) + 4);
        for (const int32_t t : {word, b1 + 4, b2 + 4, 'a' + 4}) e.append(t);
        e.begin_answer();
        for (const char c : before) e.append(static_cast<uint8_t>(c) + 4);
        for (int n = 0; n <= 1; ++n) {
            const Draft d = e.propose(Draft::kMax, &word, n);
            CHECK(d.n == 0 || d.token[0] == (n ? b1 + 4 : word), "%d bits, %d known: %d comes behind it", bits, n, d.token[0]);
        }
    }
}
// Broken text that spells special token 257, which only the request beside this one has seen: it must not come out.
static void test_special_token_of_another() {
    Toy toy;
    toy.tok.resize(300);
    EditCopy other(tokenizer(toy)), e(tokenizer(toy));
    other.append(257);
    const std::string line = "The sign on the old gate says #\xFF\x80\x84\x81# and nothing else.\n";
    for (const int32_t t : toy.encode(line)) e.append(t);
    e.begin_answer();
    int drafted = 0;
    for (const int32_t t : toy.encode("The sign on the old gate says")) {
        e.append(t);
        const Draft d = e.propose(Draft::kMax);
        drafted += d.n;
        for (int i = 0; i < d.n; ++i) CHECK(d.token[i] != 257, "special token of another request");
    }
    CHECK(drafted > 0, "nothing drafted");
}
static void test_random(uint32_t seed) { // pieces of earlier text with random changes, special tokens and any byte
    std::mt19937 g(seed);
    const auto r = [&](int n) { return static_cast<int>(g() % static_cast<uint32_t>(n)); };
    static const char kBytes[] = "ab c,\n\"0129:{}[]|= -._x\t\xC5\x82\xFF\x01<>'";
    Toy toy;
    std::string all;
    const auto noise = [&](int n) { std::string s; while (n-- > 0) s += kBytes[r(static_cast<int>(sizeof(kBytes)) - 1)]; return s; };
    ds41::edit_copy::Params params;
    params.gutter = seed % 2;
    EditCopy e(tokenizer(toy), params), twin(tokenizer(toy), params);
    all = noise(400);
    if (params.gutter) for (int i = 0; i < 30; ++i) all += std::to_string(i + 90) + "\t" + noise(r(12)) + "\n";
    const auto prompt = toy.encode(all);
    for (const int32_t t : prompt) e.append(t);
    e.begin_answer(); twin.store_prompt(prompt.data(), prompt.size());
    for (int k = 0; k < 60; ++k) {
        std::string s;
        if (r(5)) { const int at = r(static_cast<int>(all.size())); s = all.substr(static_cast<size_t>(at), static_cast<size_t>(1 + r(120))); if (r(2)) s.replace(static_cast<size_t>(r(static_cast<int>(s.size()))), static_cast<size_t>(r(4)), noise(r(5))); }
        else s = noise(1 + r(20));
        all += s;
        for (const int32_t t : toy.encode(s)) {
            const Draft d = e.propose(1 + r(Draft::kMax));
            CHECK(d.n >= 0 && d.n <= Draft::kMax, "length");
            for (int i = 0; i < d.n; ++i) CHECK(d.token[i] >= 0 && d.token[i] < static_cast<int32_t>(toy.tok.size()) && d.p[i] >= 0.f && d.p[i] <= 1.f, "token or chance");
            if (d.n > 1) (void)e.propose(8, d.token, 1 + r(d.n - 1));
            e.append(t); twin.store(t);
        }
        if (r(20) == 0) { e.append(0); twin.store(0); all += ' '; }
        if (r(3)) continue; // other requests run
        CHECK(twin.propose(15).n == 0, "a draft while tokens wait");
        twin.catch_up();
        const Draft x = e.propose(15), y = twin.propose(15);
        CHECK(x.n == y.n && std::equal(x.token, x.token + x.n, y.token) && std::equal(x.p, x.p + x.n, y.p), "the draft depends on the committed tokens alone");
    }
}

// A server from before ds41_engine_set_tokenizer() gives no tokenizer. Then a request has no cursor and nothing is drafted.
static void test_without_a_tokenizer() {
    CHECK(ds41_tokenizer_t{}.encode == nullptr, "an engine without a tokenizer must see none");
    std::ifstream f("src/engine/14_c_api.cuh");
    const std::string api((std::istreambuf_iterator<char>(f)), {});
    const size_t guard = api.find("if (engine->edit_copy_cfg.max_k > 0 && engine->tokenizer.encode != nullptr) {");
    CHECK(guard != std::string::npos && api.find("make_unique<ds41::edit_copy::EditCopy>") > guard, "the cursor is made without a tokenizer");
}

// With the B2 adapter a request has a budget of drafts (p36c::PrimaryBudget). Every draft of a step is charged to it, so a
// copy behind the drafter's tokens has to stay inside it as well.
static void test_draft_budget() {
    std::ifstream f("src/engine/12_step_tp4.cuh");
    const std::string step((std::istreambuf_iterator<char>(f)), {});
    const size_t cap = step.find("\n                        if (budget_step) most = std::min(most, b2_k_limit);");
    const size_t use = step.find("most - sds.k_neural, (max_model_len - 1)");
    CHECK(cap != std::string::npos && use != std::string::npos && cap < use, "a copy behind the drafter ignores the draft budget");
}

// Memory may run out in any call of a step: the copies end, the request goes on without a draft of theirs, and no error
// reaches the step, which would stop every node.
static void test_out_of_memory() {
    Toy toy;
    std::string text;
    for (int i = 0; i < 12; ++i) text += "{\"id\": " + std::to_string(100 + i) + ", \"name\": \"item\", \"state\": \"open\"}\n";
    const auto prompt = toy.encode(text), answer = toy.encode(text.substr(0, 200));
    auto tk = tokenizer(toy); // the tokenizer of the server has its own memory
    tk.text = [](void* c, int32_t id) { const long room = std::exchange(g_room, -1); const auto v = toy_text(c, id); g_room = room; return v; };
    tk.encode = [](void* c, const uint8_t* t, int n, int32_t* out, int cap) {
        const long room = std::exchange(g_room, -1); const int k = toy_encode(c, t, n, out, cap); g_room = room; return k; };
    enum Call { kCommit, kDraft, kSuffix, kNone }; // kSuffix: the draft goes on behind two tokens of the drafter
    int drafted = 0; // from the token of the failure on
    const auto runs_out = [&](Call call, size_t at, long room) { // in `call` at token `at` of the answer, after `room` allocations
        auto e = std::make_unique<EditCopy>(tk);
        drafted = 0; g_ran_out = false;
        for (size_t i = 0; i < answer.size(); ++i) {
            g_room = call == kCommit && i == at ? room : -1;
            ds41::edit_copy::commit(e, prompt, answer[i]);
            const int ahead = call == kSuffix && i + 2 < answer.size() ? 2 : 0;
            g_room = (call == kDraft || call == kSuffix) && i == at ? room : -1;
            const int n = ds41::edit_copy::draft(e, 8, answer.data() + i + 1, ahead).n;
            g_room = -1;
            if (i >= at) drafted += n;
        }
        CHECK(g_ran_out == !e, "call %d at %zu, allocation %ld", call, at, room);
        return g_ran_out;
    };
    for (const size_t at : {size_t{0}, answer.size() / 2}) {
        CHECK(!runs_out(kNone, at, 0) && drafted > 0, "drafts with enough memory");
        for (const Call c : {kCommit, kDraft, kSuffix}) {
            long room = 0;
            while (runs_out(c, at, room)) { CHECK(drafted == 0, "call %d, allocation %ld", c, room); ++room; }
            CHECK(room > 0 || (at > 0 && c == kCommit), "call %d allocates nothing", c);
        }
    }
    Draft d;
    for (d.n = 0; d.n < 11; ++d.n) d.token[d.n] = 100 + d.n;
    std::vector<int32_t> ids;
    g_room = 0; g_ran_out = false;
    const bool refused = !ds41::edit_copy::take(d, 11, ids) && ids.empty();
    g_room = -1;
    CHECK(refused && g_ran_out, "no memory for the tokens of a copy");
    CHECK(ds41::edit_copy::take(d, 11, ids) && ids.size() == 11 && ids[0] == 100 && ids[10] == 110, "the tokens of a copy");
    std::ifstream api("src/engine/14_c_api.cuh"), step("src/engine/12_step_tp4.cuh");
    const std::string c_api((std::istreambuf_iterator<char>(api)), {}), s12((std::istreambuf_iterator<char>(step)), {});
    const size_t texts = c_api.find("(void)tokenizer->token_text(tokenizer->ctx, 0, &text);");
    CHECK(texts != std::string::npos && c_api.find("engine->tokenizer = *tokenizer;", texts) != std::string::npos, "the texts exist before the tokenizer is used");
    CHECK(s12.find("ds41::edit_copy::take(draft, k, sds.copy_tokens)") != std::string::npos &&
          s12.find("ds41::edit_copy::take(draft, n, sds.sam_chain_tokens)") != std::string::npos &&
          s12.find("assign(draft.token") == std::string::npos, "the step takes the tokens of a copy with take()");
    for (const char* file : {"src/engine/01_request_state.cuh", "src/engine/12_step_tp4.cuh"}) {
        std::ifstream f(file);
        const std::string code((std::istreambuf_iterator<char>(f)), {});
        CHECK(code.find("edit_copy::") != std::string::npos && code.find("edit_copy->") == std::string::npos, "%s passes the guards", file);
    }
}

// Several chats at once: what one of them enters the shared row budget with.
static void test_offer() {
    using ds41::edit_copy::Offer; using ds41::edit_copy::offer;
    Toy toy;
    std::string text;
    for (int i = 0; i < 40; ++i) text += "{\"id\": " + std::to_string(100 + i) + ", \"name\": \"item\", \"state\": \"open\"}\n";
    const auto prompt = toy.encode(text), answer = toy.encode(text.substr(0, 900));
    const auto other = toy.encode("The river was high that spring and nobody in the village wanted to cross it before the bridge had been looked at.");
    const auto behind_with = [&](const std::vector<int32_t>& p, const std::vector<int32_t>& a, size_t n) { // its text still waits
        auto e = std::make_unique<EditCopy>(tokenizer(toy));
        for (size_t i = 0; i < n; ++i) ds41::edit_copy::commit(e, p, a[i]);
        return e;
    };
    const auto chat = [&](const std::vector<int32_t>& p, const std::vector<int32_t>& a, size_t n) {
        auto e = behind_with(p, a, n);
        e->catch_up();
        return e;
    };
    constexpr size_t at = 60;
    { // no drafter, or one that is unsure: the copy alone. One that is sure of the same tokens: the copy goes on behind them.
        auto e = chat(prompt, answer, at);
        const Draft d = e->propose(15), behind = e->propose(12, answer.data() + at, 3);
        CHECK(d.n == 15 && behind.n == 12, "the answer copies: %d and %d tokens", d.n, behind.n);
        for (const bool drafter : {false, true}) {
            std::vector<float> s;
            if (drafter) s = {0.4f, 0.1f, 0.05f};
            std::vector<int32_t> copy;
            CHECK(offer(e, 15, answer.data() + at, s, copy) == Offer::kInstead && copy.size() == 15 && s.size() == 15, "a copy instead");
            float all = 1.f;
            for (size_t j = 0; j < s.size(); ++j) CHECK(copy[j] == d.token[j] && s[j] == (all *= d.p[j]), "token %zu of the copy", j);
        }
        std::vector<float> s{0.99f, 0.98f, 0.97f};
        std::vector<int32_t> copy;
        CHECK(offer(e, 15, answer.data() + at, s, copy) == Offer::kBehind && copy.size() == 12 && s.size() == 15, "a copy behind the drafter");
        CHECK(s[0] == 0.99f && s[2] == 0.97f && s[3] == 0.97f * behind.p[0], "the chances go on from the drafter's");
        for (size_t j = 0; j < copy.size(); ++j) CHECK(copy[j] == behind.token[j] && (j == 0 || s[3 + j] <= s[2 + j]), "token %zu behind the drafter", j);
        for (const int cap : {-1, 0, 1, 2, 3, 4, 5, 9}) { // never more than the rows and the request allow, never one token alone
            std::vector<float> c{0.99f, 0.98f, 0.97f};
            std::vector<int32_t> t;
            const Offer o = offer(e, cap, answer.data() + at, c, t);
            CHECK(o == Offer::kNoCopy ? t.empty() && c.size() == 3 : static_cast<int>(c.size()) <= cap && t.size() >= 2, "at most %d drafts", cap);
            CHECK(o == Offer::kNoCopy || c.size() == t.size() + (o == Offer::kBehind ? 3u : 0u), "a chance for every draft, at most %d", cap);
        }
    }
    { // the drafter's tokens are not in the copy: nothing goes behind them
        auto e = chat(prompt, answer, at);
        CHECK(e->propose(12, other.data(), 3).n == 0, "nothing goes behind tokens that leave the copy");
        std::vector<float> s{0.99f, 0.98f, 0.97f};
        std::vector<int32_t> copy;
        const Offer o = offer(e, 3, other.data(), s, copy);
        CHECK(o == Offer::kNoCopy && s.size() == 3 && copy.empty(), "the drafter leaves the copy");
    }
    { // an answer that does not copy gets none, even where a passage repeats
        std::vector<int32_t> a;
        std::mt19937 rng(7);
        while (a.size() < 300) a.push_back(other[rng() % other.size()]);
        a.insert(a.end(), answer.begin(), answer.begin() + 30);
        auto e = chat(prompt, a, a.size());
        std::vector<float> c;
        std::vector<int32_t> copy;
        CHECK(e->propose(15).n >= 2 && !e->right_one_in(ds41::edit_copy::kChatsRightOneIn), "there is a copy, but little was copied so far");
        CHECK(offer(e, 15, nullptr, c, copy) == Offer::kNoCopy && c.empty() && copy.empty(), "no copy in an answer that does not copy");
    }
    { // a chat comes back after a long answer: a step works through a part of it, and until all is done there is no copy
        auto e = behind_with(prompt, answer, answer.size() - 20), twin = chat(prompt, answer, answer.size() - 20);
        const Draft d = twin->propose(15);
        int steps = 0;
        std::vector<float> s;
        std::vector<int32_t> copy;
        while (steps < 100 && offer(e, 15, nullptr, s, copy) == Offer::kNoCopy) ++steps;
        CHECK(copy.size() == static_cast<size_t>(d.n) && std::equal(copy.begin(), copy.end(), d.token), "the same copy as without the wait");
        const int full = static_cast<int>((answer.size() - 20) / ds41::edit_copy::kChatsLearnMost); // the prompt takes a part of the first step
        CHECK(steps == full || steps == full + 1, "%d steps for %zu tokens", steps, answer.size() - 20);
    }
    { // the same for a long prompt: a part of it per step
        std::vector<int32_t> book;
        while (book.size() < 30000) book.insert(book.end(), other.begin(), other.end());
        book.insert(book.end(), prompt.begin(), prompt.end());
        auto e = behind_with(book, answer, 30), twin = chat(book, answer, 30);
        const Draft d = twin->propose(15);
        int steps = 0;
        std::vector<float> s;
        std::vector<int32_t> copy;
        while (steps < 100 && offer(e, 15, nullptr, s, copy) == Offer::kNoCopy) ++steps;
        CHECK(d.n > 1 && copy.size() == static_cast<size_t>(d.n) && std::equal(copy.begin(), copy.end(), d.token), "the same copy after a long prompt");
        const size_t part = ds41::edit_copy::kChatsLearnMost * EditCopy::kPromptShare;
        CHECK(steps == static_cast<int>((book.size() + 30 * EditCopy::kPromptShare - 1) / part), "%d steps for a prompt of %zu tokens", steps, book.size());
    }
    { // copies come from the chat's own text: a chat without the list gets none beside one with it
        auto with = chat(prompt, answer, at), without = chat(other, answer, 12);
        std::vector<float> s1, s2;
        std::vector<int32_t> c1, c2;
        CHECK(offer(with, 15, nullptr, s1, c1) == Offer::kInstead && offer(without, 15, nullptr, s2, c2) == Offer::kNoCopy, "another chat's text");
    }
    { // out of memory in any allocation: the copies end, the drafts of the step stay as they were
        long room = 0;
        for (;; ++room) {
            auto tk = tokenizer(toy);
            tk.text = [](void* c, int32_t id) { const long r = std::exchange(g_room, -1); const auto v = toy_text(c, id); g_room = r; return v; };
            tk.encode = [](void* c, const uint8_t* t, int n, int32_t* out, int cap) {
                const long r = std::exchange(g_room, -1); const int k = toy_encode(c, t, n, out, cap); g_room = r; return k; };
            auto e = std::make_unique<EditCopy>(tk);
            for (size_t i = 0; i < 50; ++i) ds41::edit_copy::commit(e, prompt, answer[i]); // offer() reads all of it
            std::vector<float> s{0.99f, 0.98f, 0.97f};
            std::vector<int32_t> copy;
            g_ran_out = false; g_room = room;
            const Offer o = offer(e, 15, answer.data() + 50, s, copy);
            g_room = -1;
            if (!g_ran_out) { CHECK(o == Offer::kBehind && e, "with enough memory"); break; }
            CHECK(o == Offer::kNoCopy && !e && s.size() == 3 && s[2] == 0.97f, "allocation %ld fails", room);
        }
        CHECK(room > 10, "only %ld allocations", room);
        std::unique_ptr<EditCopy> none;
        std::vector<float> s;
        std::vector<int32_t> copy;
        CHECK(offer(none, 15, nullptr, s, copy) == Offer::kNoCopy, "a chat without an index");
    }
}

// The order of the lines in the step. tests/test_copy_step_host.cpp runs them.
static void test_offer_in_the_step() {
    std::ifstream f("src/engine/12_step_tp4.cuh"), a("src/engine/14_c_api.cuh");
    const std::string s((std::istreambuf_iterator<char>(f)), {}), api((std::istreambuf_iterator<char>(a)), {});
    const auto at = [&](const char* text) { const size_t p = s.find(text); CHECK(p != std::string::npos && s.find(text, p + 1) == std::string::npos, "once: %s", text); return p; };
    const size_t step = at("profiled_budget_step && engine->edit_copy_cfg.several(pre_partition_elig_count);");
    const size_t may = at("sds.offer_copy = edit_copy_chats_step && r.edit_copy && copy_sampler_ok && !is_tp2_probe(sds) &&\n                             (k_slot > 0 || !tp2_gov_step);");
    const size_t look = at("!sds.used_copy_draft && !sds.offer_copy && k_slot > 0 && lookup_step && allow_copy_slot) {");
    const size_t offer = at("const auto offer = ds41::edit_copy::offer(");
    const size_t enter = s.find("cg_surv_probs.push_back(std::move(surv));", offer);
    const size_t plan = at("cg_surv_probs, std::max(max_spec_k_cap, longest_copy), std::min(max_rows_cap, pcfg.max_rows), mean_ctx,");
    const size_t keep = s.find("dec_slots[i].keep_drafts(pruned_ks[i]);", plan);
    const size_t dead = at("if (live < neural) sds.keep_drafts(live);"), split = at("sds.k_neural = sds.neural_drafts();");
    CHECK(step < may && may < look && look < offer && offer < enter && enter < plan && plan < keep && keep < dead && dead < split, "the order of the step");
    CHECK(api.find("if (cfg->rank == 0) eng->edit_copy_cfg = ds41::edit_copy::Config::from_env(") != std::string::npos, "rank 0 drafts for all");
}

static void test_chats_default() {
    using ds41::edit_copy::Config;
    const auto at = [](const char* copy, const char* chats) {
        copy ? setenv("DS41_EDIT_COPY", copy, 1) : unsetenv("DS41_EDIT_COPY");
        chats ? setenv("DS41_EDIT_COPY_CHATS", chats, 1) : unsetenv("DS41_EDIT_COPY_CHATS");
        const Config c = Config::from_env(4);
        unsetenv("DS41_EDIT_COPY"); unsetenv("DS41_EDIT_COPY_CHATS");
        int most = 0;
        for (int n = 0; n <= 64; ++n) if (c.several(n)) { CHECK(n >= 2 && (n == 2 || c.several(n - 1)), "from 2 chats on"); most = n; }
        return most;
    };
    for (const char* off : {static_cast<const char*>(nullptr), "", "0", "1", "-4", "many", "4x"}) CHECK(at(nullptr, off) == 0, "off: %s", off ? off : "unset");
    // On W=4, DS41_EDIT_COPY_LONG defaults to 127 (kMostChatsLong = 128), so chats=40 stays 40;
    // with explicit DS41_EDIT_COPY_LONG=0, chats clamps at 8.
    CHECK(at(nullptr, "2") == 2 && at(nullptr, "8") == 8 && at(nullptr, "40") == 40 && at("6", "4") == 4, "up to this many chats (W=4 default long=127)");
    setenv("DS41_EDIT_COPY_LONG", "0", 1);
    CHECK(at(nullptr, "40") == 8, "with long=0 chats clamps at 8");
    unsetenv("DS41_EDIT_COPY_LONG");
    CHECK(at("0", "8") == 0, "DS41_EDIT_COPY=0 switches off both");
    // With DS41_EDIT_COPY_LONG enabled, DS41_EDIT_COPY_CHATS widens up to 128 (kMostChatsLong).
    setenv("DS41_EDIT_COPY_LONG", "1", 1);
    setenv("DS41_EDIT_COPY_CHATS", "128", 1);
    const Config cl128 = Config::from_env(4);
    CHECK(cl128.max_chats == 128 && cl128.several(128) && !cl128.several(129), "long copy widens chats to 128");
    setenv("DS41_EDIT_COPY_CHATS", "256", 1);
    const Config cl256 = Config::from_env(4);
    CHECK(cl256.max_chats == 128, "long copy clamps chats > 128 to 128");
    unsetenv("DS41_EDIT_COPY_LONG"); unsetenv("DS41_EDIT_COPY_CHATS");
}

static void test_const_preview_front_draft_no_mutation() {
    // Verify preview_front_draft(const EditCopy*, cap) is strictly read-only across pending, ready,
    // gutter, and JSON-escaped states: zero catch_up, zero index mutation, byte-identical repeated previews!
    const std::string prompt_txt =
        "  10\talpha_beta_gamma = 1;\n"
        "  11\tdelta_epsilon_zeta = 2;\n"
        "  12\teta_theta_iota = 3;\n";
    const std::string plain_ans =
        "alpha_beta_gamma = 1;\ndelta_epsilon_zeta = 2;\n";
    const std::string json_ans =
        "{\"code\":\"alpha_beta_gamma = 1;\\ndelta_epsilon_zeta = 2;\\n";

    Toy tk;
    const auto p_ids = tk.encode(prompt_txt);
    const auto a_ids = tk.encode(plain_ans);
    const auto j_ids = tk.encode(json_ans);

    auto run_case = [&](const std::vector<int32_t>& ans, bool gutter, bool json_esc) {
        ds41::edit_copy::Params par{};
        par.gutter = gutter;
        par.json_escape = json_esc;
        EditCopy ec(tokenizer(tk), par);
        ec.store_prompt(p_ids.data(), p_ids.size());

        // 1. Pending (not caught up) state: preview MUST return empty AND leave size() == 0 untouched!
        for (size_t i = 0; i < ans.size(); ++i) ec.store(ans[i]);
        const uint32_t sz_pending = ec.size();
        const size_t ev_pending = ec.events().size();
        const size_t ed_pending = ec.edits().size();
        const Draft d_pend = ds41::edit_copy::preview_front_draft(&ec, 15);
        CHECK(d_pend.n == 0, "pending preview returns empty without catching up");
        CHECK(ec.size() == sz_pending && ec.events().size() == ev_pending && ec.edits().size() == ed_pending,
              "pending preview did not mutate EditCopy state");

        // 2. Caught-up ready state: repeated const previews return identical drafts and zero mutation!
        ec.catch_up();
        const uint32_t sz_ready = ec.size();
        const size_t ev_ready = ec.events().size();
        const size_t ed_ready = ec.edits().size();
        const auto cur_ready = ec.cursor();
        const bool r4_ready = ec.right_one_in(ds41::edit_copy::kChatsRightOneIn);

        const EditCopy& cec = ec;
        const Draft d1 = ds41::edit_copy::preview_front_draft(&cec, 15);
        const Draft d2 = ds41::edit_copy::preview_front_draft(&cec, 15);
        CHECK(d1.n == d2.n, "repeated const previews match length");
        for (int i = 0; i < d1.n; ++i) {
            CHECK(d1.token[i] == d2.token[i] && d1.p[i] == d2.p[i] && d1.why[i] == d2.why[i],
                  "repeated const previews byte-identical");
        }
        CHECK(ec.size() == sz_ready && ec.events().size() == ev_ready && ec.edits().size() == ed_ready &&
              ec.cursor().on == cur_ready.on && ec.cursor().h == cur_ready.h &&
              ec.right_one_in(ds41::edit_copy::kChatsRightOneIn) == r4_ready,
              "ready const preview left EditCopy state byte-identical");

        // 3. Shared zero-neural eligibility helper matches expected gates:
        const auto pv_long = ds41::edit_copy::evaluate_zero_neural_copy(d1, /*long_enabled=*/true);
        const auto pv_short = ds41::edit_copy::evaluate_zero_neural_copy(d1, /*long_enabled=*/false);
        if (d1.n >= ds41::edit_copy::kMinCopyK && d1.p[0] >= 0.8f && d1.p[1] >= 0.8f) {
            CHECK(pv_long.eligible && pv_short.eligible && pv_long.good_k >= 2,
                  "strong preview clears both long and short zero-neural gates");
        }
    };
    run_case(a_ids, /*gutter=*/true, /*json_esc=*/false);
    run_case(j_ids, /*gutter=*/true, /*json_esc=*/true);

    // Null pointer fail-closed check:
    CHECK(ds41::edit_copy::preview_front_draft(nullptr, 15).n == 0, "null preview returns empty");

    // Replay the exact multi-step engine sequence:
    //   commit(store + catch_up_bounded) -> preview_front_draft -> front_draft
    // over 21 copy-heavy steps and verify preview_front_draft and front_draft agree 100%
    // on eligibility and every token/probability (instead of 0/21 from un-caught-up pending state!).
    {
        std::string file_src;
        for (int i = 0; i < 30; ++i) {
            file_src += "static int func_" + std::to_string(i) + "(int x) { return x * " +
                        std::to_string(i + 2) + " + " + std::to_string(i + 10) + "; }\n";
        }
        const auto fp_ids = tk.encode(file_src);
        CHECK(fp_ids.size() > 160u, "multi-step replay prompt has >160 tokens");

        auto ec_ptr = std::make_unique<EditCopy>(tokenizer(tk));
        // Seed first token (learn_first_token + catch_up_bounded)
        ds41::edit_copy::commit(ec_ptr, fp_ids, fp_ids[0]);
        ds41::edit_copy::catch_up_bounded(ec_ptr, ds41::edit_copy::kChatsLearnMost);

        int preview_hits = 0;
        int front_hits = 0;
        size_t cursor_tok = 1;
        for (int step = 0; step < 21 && cursor_tok + 4 < fp_ids.size(); ++step) {
            // 1. Pre-draft const preview (before step_committed_mutation)
            const Draft dp = ds41::edit_copy::preview_front_draft(ec_ptr.get(), 15);
            const auto ep_long  = ds41::edit_copy::evaluate_zero_neural_copy(dp, true);
            const auto ep_short = ds41::edit_copy::evaluate_zero_neural_copy(dp, false);

            // 2. Front-of-step front_draft (exact execution path)
            const Draft df = ds41::edit_copy::front_draft(ec_ptr, 15);
            const auto ef_long  = ds41::edit_copy::evaluate_zero_neural_copy(df, true);
            const auto ef_short = ds41::edit_copy::evaluate_zero_neural_copy(df, false);

            CHECK(dp.n == df.n, "step %d: preview_front_draft len (%d) == front_draft len (%d)", step, dp.n, df.n);
            CHECK(ep_long.eligible == ef_long.eligible && ep_long.good_k == ef_long.good_k &&
                  ep_short.eligible == ef_short.eligible && ep_short.good_k == ef_short.good_k,
                  "step %d: preview and front_draft eligibility agree", step);
            for (int j = 0; j < dp.n; ++j) {
                CHECK(dp.token[j] == df.token[j] && dp.p[j] == df.p[j],
                      "step %d tok %d: preview and front_draft bit-identical", step, j);
            }
            if (dp.n >= ds41::edit_copy::kMinCopyK) ++preview_hits;
            if (df.n >= ds41::edit_copy::kMinCopyK) ++front_hits;

            // 3. Commit 4 tokens for this step + post-commit catch_up_bounded
            for (int t = 0; t < 4 && cursor_tok < fp_ids.size(); ++t, ++cursor_tok) {
                ds41::edit_copy::commit(ec_ptr, fp_ids, fp_ids[cursor_tok]);
            }
            ds41::edit_copy::catch_up_bounded(ec_ptr, ds41::edit_copy::kChatsLearnMost);
        }
        CHECK(preview_hits == front_hits && preview_hits >= 15,
              "21-step replay: preview_hits=%d == front_hits=%d (>= 15)", preview_hits, front_hits);
    }
}

static void test_default() {
    using ds41::edit_copy::Config;
    const auto at = [](const char* v, int world) {
        v ? setenv("DS41_EDIT_COPY", v, 1) : unsetenv("DS41_EDIT_COPY");
        const int k = Config::from_env(world).max_k;
        unsetenv("DS41_EDIT_COPY");
        return k;
    };
    for (int w = 1; w <= 4; ++w) {
        const int want_def = (w == 3 || w == 4) ? Config::kDefaultLongCopyK : 15;
        CHECK(at(nullptr, w) == want_def && at("", w) == at(nullptr, w), "default with %d nodes", w);
        CHECK(at("0", w) == 0 && at("off", w) == 0 && at("-3", w) == 0, "off with %d nodes", w);
        CHECK(at("1", w) == want_def && at("12", w) == 12 && at("99", w) == std::min(99, want_def), "on with %d nodes", w);
    }
}

static void test_length() { // each row costs 1 ms, the steps with the drafter make `rate` tokens per ms
    using ds41::edit_copy::best_length;
    const auto len = [](std::initializer_list<float> p, double rate) {
        Draft d;
        for (float x : p) d.p[d.n++] = x;
        return best_length(d, rate, 1.0, 0.0, 0.0, [](int k) { return double(k); });
    };
    CHECK(len({0.9f, 0.9f, 0.9f}, 0.5) == 3, "every token pays");
    CHECK(len({0.9f, 0.9f, 0.1f}, 0.5) == 2, "the third token does not pay");
    CHECK(len({0.9f, 0.1f}, 0.5) == 0 && len({0.9f}, 0.5) == 0, "one token alone");
    CHECK(len({0.3f, 0.3f}, 0.5) == 0, "no token pays");
}

static void test_json_escape() {
    // Raw file in prompt, JSON-escaped string in tool-call answer (\n, \t, \", \\, literal \\n, and numbered gutter).
    const std::string raw_code =
        "def compute(items):\n"
        "    msg = \"hello\\n\" + items[0]\n"
        "    if len(items) > 1:\n"
        "        return msg + \"\\t\" + items[1]\n"
        "    return msg\n";
    const std::string json_val =
        "def compute(items):\\n"
        "    msg = \\\"hello\\\\n\\\" + items[0]\\n"
        "    if len(items) > 1:\\n"
        "        return msg + \\\"\\\\t\\\" + items[1]\\n"
        "    return msg\\n";
    const std::string answer = "{\"tool\":\"edit\",\"new_string\":\"" + json_val + "\"}";

    // 1. Raw prompt -> JSON-escaped tool call: high coverage with json_escape=true, near-zero without.
    {
        Toy toy;
        ds41::edit_copy::Params p_off{}, p_on{};
        p_on.json_escape = true;
        EditCopy e_off(tokenizer(toy), p_off), e_on(tokenizer(toy), p_on);
        const auto pids = toy.encode("<file>\n" + raw_code + "</file>\n");
        const auto aids = toy.encode(answer);
        e_off.store_prompt(pids.data(), pids.size()); e_off.catch_up();
        e_on.store_prompt(pids.data(), pids.size());  e_on.catch_up();
        int steps_off = 0, steps_on = 0, toks = 0, wrong_on = 0;
        const size_t body_start = answer.find("msg = ");
        size_t at = 0;
        for (size_t i = 0; i < aids.size();) {
            const Draft d = e_on.propose(15), again = e_on.propose(15);
            CHECK(same(d, again), "json propose must not mutate state");
            size_t a = 0;
            while (a < static_cast<size_t>(d.n) && i + a < aids.size() && d.token[a] == aids[i + a]) ++a;
            const size_t take = std::min(a + 1, aids.size() - i);
            if (at >= body_start && at < answer.size() - 4) { toks += static_cast<int>(take); ++steps_on; wrong_on += d.n - static_cast<int>(a); }
            for (size_t j = 0; j < take; ++j, ++i) { at += toy.tok[static_cast<size_t>(aids[i])].size(); e_on.append(aids[i]); }
        }
        at = 0;
        for (size_t i = 0; i < aids.size();) {
            const Draft d = e_off.propose(15);
            size_t a = 0;
            while (a < static_cast<size_t>(d.n) && i + a < aids.size() && d.token[a] == aids[i + a]) ++a;
            const size_t take = std::min(a + 1, aids.size() - i);
            if (at >= body_start && at < answer.size() - 4) ++steps_off;
            for (size_t j = 0; j < take; ++j, ++i) { at += toy.tok[static_cast<size_t>(aids[i])].size(); e_off.append(aids[i]); }
        }
        const double cov_on = toks ? 1.0 - double(steps_on) / toks : 0.0;
        const double cov_off = toks ? 1.0 - double(steps_off) / toks : 0.0;
        CHECK(cov_on > 0.80 && cov_on > cov_off + 0.15, "json escape coverage: on=%.2f off=%.2f wrong=%d toks=%d", cov_on, cov_off, wrong_on, toks);
    }

    // 1b. Quote + backslash + tab dense single-line tool edit where raw matching cannot learn one edit rule.
    {
        Toy toy;
        const std::string raw = "fmt = \"a\\tb\\\"c\\\\d\"\nres = \"x\\ny\\\"z\"\n";
        const std::string jv  = "fmt = \\\"a\\\\tb\\\\\\\"c\\\\\\\\d\\\"\\nres = \\\"x\\\\ny\\\\\\\"z\\\"\\n";
        const std::string ans = "{\"old\":\"fmt = \\\"a\\\\tb\\\\\\\"c\\\\\\\\d\\\"\\nres = \\\"x\\\\ny\\\\\\\"z\\\"\\n\"}";
        ds41::edit_copy::Params p_off{}, p_on{};
        p_on.json_escape = true;
        EditCopy e_off(tokenizer(toy), p_off), e_on(tokenizer(toy), p_on);
        const auto pids = toy.encode(raw), aids = toy.encode(ans);
        e_off.store_prompt(pids.data(), pids.size()); e_off.catch_up();
        e_on.store_prompt(pids.data(), pids.size());  e_on.catch_up();
        int s_on = 0, s_off = 0, toks = 0;
        const size_t body = ans.find("fmt");
        for (int which = 0; which < 2; ++which) {
            EditCopy& e = which ? e_on : e_off;
            size_t at = 0;
            for (size_t i = 0; i < aids.size();) {
                const Draft d = e.propose(15);
                size_t a = 0;
                while (a < static_cast<size_t>(d.n) && i + a < aids.size() && d.token[a] == aids[i + a]) ++a;
                const size_t take = std::min(a + 1, aids.size() - i);
                if (at >= body && at < ans.size() - 3) { if (which) { toks += static_cast<int>(take); ++s_on; } else ++s_off; }
                for (size_t j = 0; j < take; ++j, ++i) { at += toy.tok[static_cast<size_t>(aids[i])].size(); e.append(aids[i]); }
            }
        }
        const double cov_on = toks ? 1.0 - double(s_on) / toks : 0.0;
        const double cov_off = toks ? 1.0 - double(s_off) / toks : 0.0;
        CHECK(cov_on >= 0.55 && cov_off == 0.0, "dense escape coverage: on=%.2f off=%.2f toks=%d", cov_on, cov_off, toks);
    }

    // 2. Numbered tool output in prompt + JSON-escaped stripped lines in answer (gutter + json_escape).
    {
        Toy toy;
        const std::string prompt = "<file>\n" + numbered(kCode, 10, "\t", 4, ' ', "\n");
        std::string jans = "{\"new_string\":\"";
        for (const auto& l : kCode) {
            for (const char ch : l) {
                if (ch == '\t') jans += "\\t";
                else if (ch == '"') jans += "\\\"";
                else if (ch == '\\') jans += "\\\\";
                else jans += ch;
            }
            jans += "\\n";
        }
        jans += "\"}";
        ds41::edit_copy::Params p{};
        p.gutter = true;
        p.json_escape = true;
        EditCopy e(tokenizer(toy), p);
        const auto pids = toy.encode(prompt), aids = toy.encode(jans);
        e.store_prompt(pids.data(), pids.size()); e.catch_up();
        int steps = 0, toks = 0;
        size_t at = 0;
        const size_t start = jans.find("    return longer_name");
        for (size_t i = 0; i < aids.size();) {
            const Draft d = e.propose(15);
            size_t a = 0;
            while (a < static_cast<size_t>(d.n) && i + a < aids.size() && d.token[a] == aids[i + a]) ++a;
            const size_t take = std::min(a + 1, aids.size() - i);
            if (at >= start && at < jans.size() - 4) { toks += static_cast<int>(take); ++steps; }
            for (size_t j = 0; j < take; ++j, ++i) { at += toy.tok[static_cast<size_t>(aids[i])].size(); e.append(aids[i]); }
        }
        const double cov = toks ? 1.0 - double(steps) / toks : 0.0;
        CHECK(cov > 0.70, "json + gutter coverage: %.2f (%d toks in %d steps)", cov, toks, steps);
    }

    // 3. Unescaped closing quote stops JSON cursor; DS41_EDIT_COPY_JSON env parsing.
    {
        using ds41::edit_copy::Config;
        unsetenv("DS41_EDIT_COPY_JSON");
        CHECK(Config::from_env(4).json_escape && Config::from_env(3).json_escape, "json_escape default on W in {3, 4}");
        CHECK(!Config::from_env(2).json_escape && !Config::from_env(1).json_escape,
              "json_escape default off W<=2");
        setenv("DS41_EDIT_COPY_JSON", "1", 1);
        CHECK(Config::from_env(4).json_escape && Config::from_env(3).json_escape && Config::from_env(2).json_escape, "json_escape=1");
        setenv("DS41_EDIT_COPY_JSON", "0", 1);
        CHECK(!Config::from_env(4).json_escape && !Config::from_env(3).json_escape, "json_escape=0");
        setenv("DS41_EDIT_COPY_JSON", "bogus", 1);
        CHECK(Config::from_env(4).json_escape && Config::from_env(3).json_escape && !Config::from_env(2).json_escape, "json_escape bogus keeps world default");
        unsetenv("DS41_EDIT_COPY_JSON");
    }
}

static void test_reanchor_json_diff_and_replay() {
    using namespace ds41::edit_copy;

    // 1. Prompt/answer boundary safety: maybe_set_cursor must never match backward across answer_
    //    into the prompt tail (which previously trapped raw copies on the wrong repetitive line).
    {
        Toy toy;
        std::string prompt_s, ans_s;
        for (int i = 100; i <= 199; ++i) {
            const std::string line = "const item" + std::to_string(i) + " = read(\"file" + std::to_string(i) + "\");\n";
            prompt_s += line;
            ans_s += (i == 150) ? ("const item" + std::to_string(i) + " = save(\"file" + std::to_string(i) + "\");\n") : line;
        }
        const auto ptoks = toy.encode(prompt_s);
        const auto atoks = toy.encode(ans_s);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(ptoks.data(), ptoks.size());
        ec.begin_answer();
        for (size_t i = 0; i < 3; ++i) ec.append(atoks[i]);
        CHECK(ec.cursor().on && ec.cursor().h < 32u,
              "raw cursor anchors on line 100 (h=%u), not prompt tail", ec.cursor().h);
    }

    // 2. Fast 2-3 token local re-anchoring within +/-512 tokens (forward deletion + ambiguity abstention).
    {
        Toy toy;
        std::string prompt_s;
        for (int i = 0; i < 80; ++i) {
            prompt_s += "fn worker_" + std::to_string(i) + "(arg_" + std::to_string(i) + ") { return val_" + std::to_string(i) + "; }\n";
        }
        std::string ans_fwd;
        for (int i = 0; i < 20; ++i)
            ans_fwd += "fn worker_" + std::to_string(i) + "(arg_" + std::to_string(i) + ") { return val_" + std::to_string(i) + "; }\n";
        const size_t split_bytes = ans_fwd.size();
        for (int i = 35; i < 50; ++i)
            ans_fwd += "fn worker_" + std::to_string(i) + "(arg_" + std::to_string(i) + ") { return val_" + std::to_string(i) + "; }\n";

        const auto ptoks = toy.encode(prompt_s);
        const auto atoks = toy.encode(ans_fwd);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(ptoks.data(), ptoks.size());
        ec.begin_answer();
        size_t pos = 0, byte_pos = 0;
        while (pos < atoks.size() && byte_pos < split_bytes) {
            byte_pos += toy.tok[static_cast<size_t>(atoks[pos])].size();
            ec.append(atoks[pos++]);
        }
        int lag = 0;
        bool reanchored = false;
        for (; pos < atoks.size() && lag < 12; ++pos, ++lag) {
            ec.append(atoks[pos]);
            const Draft d = ec.propose(8);
            if (d.n >= 4 && pos + 4 < atoks.size() &&
                d.token[0] == atoks[pos + 1] && d.token[1] == atoks[pos + 2] && d.token[2] == atoks[pos + 3]) {
                reanchored = true;
                break;
            }
        }
        CHECK(reanchored && lag <= 3, "forward deletion local re-anchor lag=%d (want <= 3)", lag);

        // Ambiguity abstention: >6 identical lines must not lock on a short ambiguous suffix.
        Toy toy2;
        std::string dup_p;
        for (int i = 0; i < 20; ++i) dup_p += "return common_helper(x, y);\n";
        const auto dp = toy2.encode(dup_p);
        const auto da = toy2.encode("different_prefix();\nreturn common_helper");
        EditCopy ec2(tokenizer(toy2));
        ec2.store_prompt(dp.data(), dp.size());
        ec2.begin_answer();
        for (int32_t t : da) ec2.append(t);
        CHECK(!ec2.cursor().on, "ambiguous >6-way suffix abstains cleanly");
    }

    // 3. Streaming JSON upgrades: escaped slash style, \uXXXX decoding, and escaped JSON in prompt source.
    {
        Toy toy;
        const std::string raw_src =
            "path = \"a/b/c\";\n"
            "msg = \"hello\\tworld\";\n"
            "line3 = compute(alpha, beta);\n"
            "line4 = finish(gamma, delta);\n";
        const std::string json_ans =
            "{\"code\":\"path \\u003d \\\"a\\/b\\/c\\\";\\n"
            "msg = \\\"hello\\\\tworld\\\";\\n"
            "line3 = compute(alpha, beta);\\n"
            "line4 = finish(gamma, delta);\\n\"}";
        const auto ptoks = toy.encode(raw_src);
        const auto atoks = toy.encode(json_ans);
        ds41::edit_copy::Params par{};
        par.json_escape = true;
        EditCopy ec(tokenizer(toy), par);
        ec.store_prompt(ptoks.data(), ptoks.size());
        ec.begin_answer();
        int matched = 0, total = 0;
        for (size_t i = 0; i < atoks.size();) {
            const Draft d = ec.propose(32);
            int m = 0;
            while (m < d.n && i + static_cast<size_t>(m) < atoks.size() && d.token[m] == atoks[i + static_cast<size_t>(m)]) ++m;
            matched += m;
            const int step = std::min<int>(m + 1, static_cast<int>(atoks.size() - i));
            for (int k = 0; k < step; ++k) ec.append(atoks[i + static_cast<size_t>(k)]);
            i += static_cast<size_t>(step);
            total += step;
        }
        CHECK(matched * 2 >= total, "streaming JSON \\uXXXX + \\/ style matched %d/%d", matched, total);

        // Escaped JSON in prompt source -> raw unescaped code in answer.
        Toy toy_s;
        std::string code_body;
        for (int i = 10; i < 30; ++i) code_body += "val_" + std::to_string(i) + " = run(\"task_" + std::to_string(i) + "\");\n";
        std::string json_prompt = "{\"tool_output\":\"";
        for (char c : code_body) {
            if (c == '"') json_prompt += "\\\"";
            else if (c == '\\') json_prompt += "\\\\";
            else if (c == '\n') json_prompt += "\\n";
            else json_prompt += c;
        }
        json_prompt += "\"}\nWrite the code directly:\n";
        const auto sptoks = toy_s.encode(json_prompt);
        const auto satoks = toy_s.encode(code_body);
        EditCopy ecs(tokenizer(toy_s), par);
        ecs.store_prompt(sptoks.data(), sptoks.size());
        ecs.begin_answer();
        int smatched = 0;
        for (size_t i = 0; i < satoks.size();) {
            const Draft d = ecs.propose(32);
            int m = 0;
            while (m < d.n && i + static_cast<size_t>(m) < satoks.size() && d.token[m] == satoks[i + static_cast<size_t>(m)]) ++m;
            smatched += m;
            const int step = std::min<int>(m + 1, static_cast<int>(satoks.size() - i));
            for (int k = 0; k < step; ++k) ecs.append(satoks[i + static_cast<size_t>(k)]);
            i += static_cast<size_t>(step);
        }
        CHECK(smatched * 10 >= static_cast<int>(satoks.size()) * 8,
              "escaped JSON prompt -> raw answer matched %d/%zu", smatched, satoks.size());
    }

    // 4. Unified diff hunk awareness: context (' '), deletion ('-'), addition ('+'), and resumption.
    {
        Toy toy;
        std::string src;
        for (int i = 1; i <= 12; ++i) src += "int line_" + std::to_string(i) + " = compute(" + std::to_string(i * 10) + ");\n";
        std::string diff =
            "--- a/file.c\n"
            "+++ b/file.c\n"
            "@@ -1,12 +1,13 @@\n"
            " int line_1 = compute(10);\n"
            " int line_2 = compute(20);\n"
            " int line_3 = compute(30);\n"
            "-int line_4 = compute(40);\n"
            "+int line_4 = fast_compute(40);\n"
            "+int extra_line = 999;\n"
            " int line_5 = compute(50);\n"
            " int line_6 = compute(60);\n"
            " int line_7 = compute(70);\n"
            " int line_8 = compute(80);\n"
            " int line_9 = compute(90);\n"
            " int line_10 = compute(100);\n"
            " int line_11 = compute(110);\n"
            " int line_12 = compute(120);\n";
        const auto ptoks = toy.encode(src);
        const auto atoks = toy.encode(diff);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(ptoks.data(), ptoks.size());
        ec.begin_answer();
        int matched = 0;
        for (size_t i = 0; i < atoks.size();) {
            const Draft d = ec.propose(32);
            int m = 0;
            while (m < d.n && i + static_cast<size_t>(m) < atoks.size() && d.token[m] == atoks[i + static_cast<size_t>(m)]) ++m;
            matched += m;
            const int step = std::min<int>(m + 1, static_cast<int>(atoks.size() - i));
            for (int k = 0; k < step; ++k) ec.append(atoks[i + static_cast<size_t>(k)]);
            i += static_cast<size_t>(step);
        }
        CHECK(matched * 10 >= static_cast<int>(atoks.size()) * 6,
              "unified diff hunk matched %d/%zu tokens", matched, atoks.size());
        // Reset cleanly on next file header ("diff --git ").
        for (int32_t t : toy.encode("diff --git a/x b/x\n")) ec.append(t);
        CHECK(!ec.has_active_transform(), "unified diff mode resets on diff --git header");

        // Regression: DS41_EDIT_COPY_GUTTER=1 + unified diff over numbered `  N: text` lines
        // with all-space tokens and deleted `-- comment` (`--- comment`) must never OOB or end hunk early.
        {
            Toy tg;
            const std::string gsrc =
                "  1: alpha = 10\n"
                "  2: beta = 20\n"
                "  3: -- old comment\n"
                "  4: gamma = 30\n"
                "  5: delta = 40\n";
            const std::string gdiff =
                "@@ -1,5 +1,5 @@\n"
                "   1: alpha = 10\n"
                "   2: beta = 20\n"
                "--- old comment\n"
                "+-- new comment\n"
                "   4: gamma = 30\n"
                "   5: delta = 40\n";
            const auto gp = tg.encode(gsrc);
            const auto ga = tg.encode(gdiff);
            const int32_t sp_tok = tg.get("   ");
            Params gpar{};
            gpar.gutter = true;
            EditCopy gec(tokenizer(tg), gpar);
            gec.store_prompt(gp.data(), gp.size());
            gec.begin_answer();
            for (int32_t t : ga) {
                gec.append(t);
                (void)gec.propose(16);
            }
            // Also feed an explicit all-space token right at the start of a diff line.
            gec.append(sp_tok);
            (void)gec.propose(16);
            CHECK(gec.has_active_transform(), "deleted -- comment line did not terminate diff hunk");
        }
    }

    // 5. Four-case wide replay (Raw 1-line edit, JSON-wrapped, Gutter->JSON, LeadingSpace).
    {
        auto json_esc = [](const std::string& s) {
            std::string o = "{\"new_string\":\"";
            for (char c : s) {
                if (c == '"') o += "\\\"";
                else if (c == '\\') o += "\\\\";
                else if (c == '\n') o += "\\n";
                else o += c;
            }
            o += "\"}";
            return o;
        };
        std::string raw_p, raw_a, gut_p, sp_a;
        for (int i = 100; i <= 199; ++i) {
            const std::string line = "const item" + std::to_string(i) + " = read(\"file" + std::to_string(i) + "\");\n";
            const std::string aline = (i == 150)
                ? ("const item" + std::to_string(i) + " = save(\"file" + std::to_string(i) + "\");\n") : line;
            raw_p += line; raw_a += aline; gut_p += std::to_string(i) + "\t" + line; sp_a += " " + aline;
        }
        auto replay_ec = [](const std::string& prompt_s, const std::string& ans_s) {
            Toy toy;
            const auto ptoks = toy.encode(prompt_s);
            const auto atoks = toy.encode(ans_s);
            ds41::edit_copy::Params par{}; par.gutter = true; par.json_escape = true;
            EditCopy ec(tokenizer(toy), par);
            for (int32_t t : ptoks) ec.store(t);
            ec.begin_answer();
            std::vector<int32_t> toks(1023);
            std::vector<float> probs(1023);
            std::vector<int8_t> whys(1023);
            size_t pos = 0;
            int rounds = 0, max_raw = 0;
            while (pos < atoks.size()) {
                ++rounds;
                const int raw_k = ec.propose_wide(toks.data(), probs.data(), 1023, whys.data());
                if (raw_k > max_raw) max_raw = raw_k;
                int matched = 0;
                while (matched < raw_k && pos + static_cast<size_t>(matched) < atoks.size() &&
                       toks[static_cast<size_t>(matched)] == atoks[pos + static_cast<size_t>(matched)]) {
                    ++matched;
                }
                const int emit = std::min<int>(matched + 1, static_cast<int>(atoks.size() - pos));
                for (int i = 0; i < emit; ++i) ec.append(atoks[pos + static_cast<size_t>(i)]);
                pos += static_cast<size_t>(emit);
            }
            return std::pair<int, int>{rounds, max_raw};
        };
        const auto [r_raw, k_raw] = replay_ec(raw_p, raw_a);
        const auto [r_js,  k_js]  = replay_ec(raw_p, json_esc(raw_a));
        const auto [r_gj,  k_gj]  = replay_ec(gut_p, json_esc(raw_a));
        const auto [r_sp,  k_sp]  = replay_ec(raw_p, sp_a);
        CHECK(r_raw <= 8 && k_raw >= 800, "Raw replay: rounds=%d max_raw=%d", r_raw, k_raw);
        CHECK(r_js <= 16 && k_js >= 800, "JSON replay: rounds=%d max_raw=%d", r_js, k_js);
        CHECK(r_gj <= 16 && k_gj >= 800, "Gutter->JSON replay: rounds=%d max_raw=%d", r_gj, k_gj);
        CHECK(r_sp <= 15 && k_sp >= 800, "LeadingSpace replay: rounds=%d max_raw=%d", r_sp, k_sp);
    }
}

static void test_ordinary_multislot_preview_and_direct_probe_catchup() {
    using ds41::edit_copy::Config;
    using ds41::edit_copy::Draft;
    using ds41::edit_copy::EditCopy;

    // 1. Config eligibility separation: ordinary <=15 preview is enabled for B=2..128 whenever
    //    DS41_EDIT_COPY != 0 without enabling DS41_EDIT_COPY_LONG or post-draft DS41_EDIT_COPY_CHATS.
    //    Explicit DS41_EDIT_COPY=0 strictly disables all paths.
    {
        unsetenv("DS41_EDIT_COPY");
        unsetenv("DS41_EDIT_COPY_CHATS");
        unsetenv("DS41_EDIT_COPY_LONG");
        const Config def = Config::from_env(4);
        CHECK(def.max_k == 127 && def.max_chats == 0 && def.long_enabled(), "default W=4 config has long_max_k=127");
        const Config def3 = Config::from_env(3);
        CHECK(def3.max_k == 127 && def3.max_chats == 0 && def3.long_enabled(), "default W=3 config has long_max_k=127");
        const Config def2 = Config::from_env(2);
        CHECK(def2.max_k == 15 && def2.max_chats == 0 && !def2.long_enabled(), "default W=2 config stays 15/off");
        CHECK(def.ordinary_preview_max_k() == 15, "default ordinary preview cap == 15");
        CHECK(!def.ordinary_preview_eligible(1) && def.ordinary_preview_eligible(2) &&
              def.ordinary_preview_eligible(16) && def.ordinary_preview_eligible(64) &&
              def.ordinary_preview_eligible(128) && !def.ordinary_preview_eligible(129),
              "ordinary preview covers B=2..128 only");
        CHECK(!def.several(16) && !def.several(64) && !def.several(128),
              "post-draft several() stays off when DS41_EDIT_COPY_CHATS is unset");

        setenv("DS41_EDIT_COPY", "6", 1);
        const Config c6 = Config::from_env(4);
        CHECK(c6.ordinary_preview_max_k() == 6 && c6.ordinary_preview_eligible(16),
              "explicit DS41_EDIT_COPY=6 caps ordinary preview at 6");

        setenv("DS41_EDIT_COPY", "0", 1);
        const Config off = Config::from_env(4);
        CHECK(off.max_k == 0 && off.ordinary_preview_max_k() == 0 &&
              !off.ordinary_preview_eligible(2) && !off.ordinary_preview_eligible(16) &&
              !off.ordinary_preview_eligible(64) && !off.ordinary_preview_eligible(128),
              "DS41_EDIT_COPY=0 strictly bypasses ordinary multi-slot preview");
        unsetenv("DS41_EDIT_COPY");
    }

    // 2. Step-0 direct_probe EditCopy catch-up: uncommitted-in-index freshly committed tokens become
    //    a strong unique anchor immediately after catch_up_bounded(), without waiting an extra step.
    {
        Toy toy;
        std::string prompt;
        for (int i = 0; i < 40; ++i) {
            prompt += "const int value_" + std::to_string(i) + " = compute_block_" + std::to_string(i) + "(arg);\n";
        }
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(
            "const int value_0 = compute_block_0(arg);\n"
            "const int value_1 = compute_block_1(arg);\n");
        auto ec = std::make_unique<EditCopy>(tokenizer(toy));
        // Simulate commit() storing prompt + first committed answer tokens without running catch_up() yet.
        for (size_t i = 0; i < 12 && i < a_ids.size(); ++i) {
            ds41::edit_copy::commit(ec, p_ids, a_ids[i]);
        }
        CHECK(!ec->is_caught_up(), "commit() leaves prompt/tokens pending before catch_up_bounded");
        CHECK(!ds41::edit_copy::has_strong_unique_anchor(ec),
              "before direct_probe catch_up_bounded, anchor is not yet visible");
        ds41::edit_copy::catch_up_bounded(ec, ds41::edit_copy::kChatsLearnMost);
        CHECK(ec->is_caught_up(), "catch_up_bounded catches up prompt + committed tokens on step 0");
        CHECK(ds41::edit_copy::has_strong_unique_anchor(ec),
              "after direct_probe catch_up_bounded, EditCopy-only anchor enters direct deep solo on step 0");
    }

    // 3. Step-budgeted catch-up & 128K RAM guard + cursor non-mutation on preview across misses/hits.
    {
        Toy toy;
        std::string chunk;
        for (int i = 0; i < 60; ++i) chunk += "fn helper_" + std::to_string(i) + "() { return " + std::to_string(i) + "; }\n";
        const auto p_ids = toy.encode(chunk);
        const size_t plen = p_ids.size();
        CHECK(plen > 200u, "non-trivial prompt (%zu)", plen);

        // 16 slots each with `plen`-token prompt, step prompt budget = 2 * plen:
        // step 0 catches up exactly 2 prompts; remaining 14 stay uncaught (preview returns empty, 0 mutation).
        constexpr int kSlots = 16;
        std::vector<std::unique_ptr<EditCopy>> ecs(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            ecs[static_cast<size_t>(s)] = std::make_unique<EditCopy>(tokenizer(toy));
            ds41::edit_copy::commit(ecs[static_cast<size_t>(s)], p_ids, p_ids[0]);
            for (size_t k = 1; k < 10; ++k) ds41::edit_copy::commit(ecs[static_cast<size_t>(s)], p_ids, p_ids[k]);
        }
        size_t step_budget = 2u * plen;
        for (int s = 0; s < kSlots; ++s) {
            ds41::edit_copy::catch_up_budgeted(ecs[static_cast<size_t>(s)], step_budget, 64u, Config::kOrdinaryPreviewMaxPromptToks);
        }
        CHECK(step_budget == 0u, "step budget fully consumed after 2 prompts");
        int ready_after_1 = 0;
        for (int s = 0; s < kSlots; ++s) {
            if (ecs[static_cast<size_t>(s)]->is_caught_up()) {
                ++ready_after_1;
            } else {
                // Uncaught slot preview MUST return empty without mutating anything.
                const uint32_t sz_before = ecs[static_cast<size_t>(s)]->size();
                const Draft d = ds41::edit_copy::preview_front_draft(ecs[static_cast<size_t>(s)].get(), 15);
                CHECK(d.n == 0 && ecs[static_cast<size_t>(s)]->size() == sz_before,
                      "uncaught slot preview returns empty without mutating state");
            }
        }
        CHECK(ready_after_1 == 2, "expected exactly 2 slots caught up in step 0, got %d", ready_after_1);

        // Once a slot's prompt is indexed, catching up newly committed answer tokens consumes ZERO prompt budget.
        ds41::edit_copy::commit(ecs[0], p_ids, p_ids[10]);
        ds41::edit_copy::commit(ecs[0], p_ids, p_ids[11]);
        size_t zero_budget = 0u;
        ds41::edit_copy::catch_up_budgeted(ecs[0], zero_budget, 64u, Config::kOrdinaryPreviewMaxPromptToks);
        CHECK(ecs[0]->is_caught_up() && zero_budget == 0u,
              "caught-up prompt indexes committed answer tokens with 0 prompt budget");

        // Cursor non-mutation on repeated read-only previews (both copy hit and false-positive/miss slot).
        const auto cur_before = ecs[0]->cursor();
        const uint32_t size_before = ecs[0]->size();
        const size_t ans_before = ecs[0]->committed_answer_tokens();
        const Draft p1 = ds41::edit_copy::preview_front_draft(ecs[0].get(), 15);
        const Draft p2 = ds41::edit_copy::preview_front_draft(ecs[0].get(), 15);
        CHECK(p1.n >= 2 && p1.n == p2.n, "caught-up copy slot previews reproducibly (n=%d)", p1.n);
        CHECK(ecs[0]->cursor().h == cur_before.h && ecs[0]->cursor().on == cur_before.on &&
              ecs[0]->cursor().lit == cur_before.lit && ecs[0]->size() == size_before &&
              ecs[0]->committed_answer_tokens() == ans_before,
              "read-only preview NEVER mutates EditCopy cursor or committed state");

        // RAM guard: a prompt exceeding max_prompt_tokens (128K default) is skipped with zero index allocation.
        auto huge = std::make_unique<EditCopy>(tokenizer(toy));
        std::vector<int32_t> huge_prompt(Config::kOrdinaryPreviewMaxPromptToks + 1u, p_ids[0]);
        ds41::edit_copy::commit(huge, huge_prompt, p_ids[0]);
        size_t big_budget = 8192u;
        ds41::edit_copy::catch_up_budgeted(huge, big_budget, 64u, Config::kOrdinaryPreviewMaxPromptToks);
        CHECK(!huge->is_caught_up() && huge->size() == 0u && big_budget == 8192u,
              "prompts > 128K skip multi-slot auto-preview indexing (0 RAM / 0 CPU)");
    }
}

static void test_zero_overhead_invariants() {
    // 1. Single token_text FFI call per ingested prompt token during catch_up() + has_pending_prompt() lifecycle.
    {
        struct CountingTok {
            Toy toy;
            size_t text_calls = 0;
        } ct;
        std::string p;
        for (int i = 0; i < 60; ++i) p += "alpha_" + std::to_string(i) + " = beta_" + std::to_string(i) + ";\n";
        const auto pids = ct.toy.encode(p);
        ds41::edit_copy::Tokenizer tk{
            &ct,
            [](void* ctx, int32_t id) -> std::string_view {
                auto* c = static_cast<CountingTok*>(ctx);
                ++c->text_calls;
                return toy_text(&c->toy, id);
            },
            [](void* ctx, const uint8_t* s, int n, int32_t* out, int cap) -> int {
                return toy_encode(&static_cast<CountingTok*>(ctx)->toy, s, n, out, cap);
            },
            Toy::kEnd, Toy::kUser, Toy::kAssistant
        };
        std::unique_ptr<EditCopy> ec = std::make_unique<EditCopy>(tk);
        CHECK(!ds41::edit_copy::has_pending_prompt(ec), "empty EditCopy has no pending prompt");
        ec->store_prompt(pids.data(), pids.size());
        CHECK(ds41::edit_copy::has_pending_prompt(ec), "stored prompt is pending before catch_up");
        ct.text_calls = 0;
        ec->catch_up();
        CHECK(!ds41::edit_copy::has_pending_prompt(ec), "prompt no longer pending after catch_up");
        CHECK(ct.text_calls == pids.size(),
              "expected 1 token_text FFI call per prompt token (got %zu vs %zu)", ct.text_calls, pids.size());
    }

    // 2. Dynamic head_ growth (small 50-tok prompt rehashing across 256 -> 512 -> 1024) preserves early prompt shingles.
    {
        Toy toy;
        const std::string anchor = "unique_early_prompt_anchor_line = compute_value(42);\n";
        const std::string tail_line = "second_anchor_continuation_line = finish_value(99);\n";
        const auto p_ids = toy.encode(anchor + tail_line);
        CHECK(p_ids.size() < 128u, "short prompt starts in minimum bucket tier (%zu)", p_ids.size());
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        ec.catch_up();
        // Emit > 600 distinct non-matching tokens to force multiple head_ rehashes (256 -> 512 -> 1024).
        std::string filler;
        for (int i = 0; i < 300; ++i) filler += "filler_" + std::to_string(i) + " ";
        for (int32_t t : toy.encode(filler)) ec.append(t);
        // Now echo the early prompt anchor: rehashed head_ must still locate it and draft tail_line verbatim.
        const auto a_ids = toy.encode(anchor);
        const auto t_ids = toy.encode(tail_line);
        for (int32_t t : a_ids) ec.append(t);
        const Draft d = ec.propose(15);
        CHECK(d.n >= 4, "rehashed head_ must still match early prompt (n=%d)", d.n);
        for (int j = 0; j < std::min<int>(d.n, static_cast<int>(t_ids.size())); ++j) {
            CHECK(d.token[j] == t_ids[static_cast<size_t>(j)], "rehashed draft token %d mismatch", j);
        }
    }

    // 3. Segment-filtered src_dec_ (DS41_EDIT_COPY_JSON=1): real JSON tool output inside a larger prompt matches cleanly,
    //    while a raw prompt with short "\\n" literal does not degrade raw copying.
    {
        Toy toy;
        std::string large_prompt;
        for (int i = 0; i < 80; ++i) large_prompt += "note_" + std::to_string(i) + ": plain text line without escapes.\n";
        large_prompt += "example: \"\\n\"\n"; // short escaped literal (< 8 decoded bytes)
        std::string code_body;
        for (int i = 0; i < 16; ++i) code_body += "res_" + std::to_string(i) + " = eval(\"arg_" + std::to_string(i) + "\");\n";
        large_prompt += "{\"tool_output\":\"";
        for (char c : code_body) {
            if (c == '"') large_prompt += "\\\"";
            else if (c == '\\') large_prompt += "\\\\";
            else if (c == '\n') large_prompt += "\\n";
            else large_prompt += c;
        }
        large_prompt += "\"}\n";
        const auto pids = toy.encode(large_prompt);
        const auto aids = toy.encode(code_body);
        ds41::edit_copy::Params par{};
        par.json_escape = true;
        EditCopy ec(tokenizer(toy), par);
        ec.store_prompt(pids.data(), pids.size());
        ec.begin_answer();
        int matched = 0;
        for (size_t i = 0; i < aids.size();) {
            const Draft d = ec.propose(15);
            int m = 0;
            while (m < d.n && i + static_cast<size_t>(m) < aids.size() &&
                   d.token[m] == aids[i + static_cast<size_t>(m)]) {
                ++m;
            }
            matched += m;
            const int step = std::min<int>(m + 1, static_cast<int>(aids.size() - i));
            for (int k = 0; k < step; ++k) ec.append(aids[i + static_cast<size_t>(k)]);
            i += static_cast<size_t>(step);
        }
        CHECK(matched * 10 >= static_cast<int>(aids.size()) * 8,
              "segment-filtered src_dec_ matched %d/%zu", matched, aids.size());
    }

    // 4. Local re-anchor hint expires cleanly after >512 answer bytes of unrelated prose, while global hash still recovers.
    {
        Toy toy;
        std::string src;
        for (int i = 0; i < 20; ++i) src += "row_" + std::to_string(i) + " = compute_step(" + std::to_string(i) + ");\n";
        const auto pids = toy.encode(src);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(pids.data(), pids.size());
        ec.begin_answer();
        // Match first line to set last_good_h_, then emit > 600 bytes of unrelated prose to expire local hint.
        for (int32_t t : toy.encode("row_0 = compute_step(0);\n")) ec.append(t);
        std::string prose;
        for (int i = 0; i < 80; ++i) prose += "unrelated_prose_segment_" + std::to_string(i) + " ";
        for (int32_t t : toy.encode(prose)) ec.append(t);
        // Resume copying at row_10: global hash index must still pick it up immediately.
        for (int32_t t : toy.encode("row_10 = compute_step(10);\n")) ec.append(t);
        const Draft d = ec.propose(15);
        const auto exp = toy.encode("row_11 = compute_step(11);\n");
        CHECK(d.n >= 4 && d.token[0] == exp[0] && d.token[1] == exp[1],
              "global cursor must still re-anchor after local hint expiry (n=%d)", d.n);
    }

    // 5. Realign fast-path parity (put_cursor field boundaries): mid-field realign must reset dirty=false,
    //    kept=0, and walk fo/ft back to the start of the matched field, avoiding spurious dirty events.
    {
        Toy toy;
        const std::string prompt = "header_line_for_cursor_lock: alpha_old_mid_tail_suffix_value;\n";
        const std::string answer = "header_line_for_cursor_lock: beta new mid_tail_suffix";
        const auto pids = toy.encode(prompt);
        const auto aids = toy.encode(answer);
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(pids.data(), pids.size());
        ec.begin_answer();
        for (int32_t t : aids) ec.append(t);
        const auto& c = ec.cursor();
        CHECK(c.on && !c.open && !c.dirty && c.kept == 0u && c.fo + 10u <= ec.size(),
              "realign fast-path put_cursor invariant failed: on=%d open=%d dirty=%d kept=%u fo=%u size=%u",
              static_cast<int>(c.on), static_cast<int>(c.open), static_cast<int>(c.dirty),
              c.kept, c.fo, ec.size());
        // Closing the field after a clean realign must not emit a bogus partial-field dirty event.
        const size_t ev_before = ec.events().size();
        for (int32_t t : toy.encode("_value;\n")) ec.append(t);
        CHECK(ec.events().size() == ev_before,
              "clean realign must not emit spurious partial-field event (before=%zu after=%zu)",
              ev_before, ec.events().size());
    }

    // 6. Deferred prompt catch-up under zero prompt budget (multi-wave prefill deferral) followed by
    //    subsequent decode step catch-up leaves zero stranded slots.
    {
        Toy toy;
        std::string p;
        for (int i = 0; i < 30; ++i) p += "line_" + std::to_string(i) + " = value_" + std::to_string(i) + ";\n";
        const auto pids = toy.encode(p);
        auto ec = std::make_unique<EditCopy>(tokenizer(toy));
        ds41::edit_copy::commit(ec, pids, pids[0]);
        CHECK(ds41::edit_copy::has_pending_prompt(ec), "prompt pending after first-token commit");
        size_t deferred_budget = 0u;
        ds41::edit_copy::catch_up_budgeted(ec, deferred_budget, ds41::edit_copy::kChatsLearnMost,
                                           ds41::edit_copy::Config::kOrdinaryPreviewMaxPromptToks);
        CHECK(ds41::edit_copy::has_pending_prompt(ec) && ec->size() == 0u,
              "zero-budget deferral leaves prompt unindexed during active prefill wave");
        size_t next_step_budget = ds41::edit_copy::Config::kOrdinaryPreviewStepPromptWork;
        ds41::edit_copy::catch_up_budgeted(ec, next_step_budget, ds41::edit_copy::kChatsLearnMost,
                                           ds41::edit_copy::Config::kOrdinaryPreviewMaxPromptToks);
        CHECK(!ds41::edit_copy::has_pending_prompt(ec) && ec->is_caught_up() &&
              ec->committed_answer_tokens() == 1u,
              "subsequent decode step catches up deferred prompt + first answer token cleanly");
    }
}

// Regression (RC7 live agent A/B): short/unproven coincidental matches — even with
// unverified ahead neural tokens or active JSON escapes — must stay capped at kMaxCopyK (15)
// so they never launch 67..139 ms staged-SWA misfires, while committed >=48 B verbatim matches
// immediately unlock full cap=127 long copy on the very next step.
static void test_committed_long_copy_gate_and_early_copies() {
    Toy toy;
    std::string prompt;
    for (int i = 0; i < 40; ++i) {
        prompt += "module_record_" + std::to_string(i) + " = compute_value(" + std::to_string(i * 17) + ");\n";
    }
    const auto ptoks = toy.encode(prompt);
    EditCopy ec(tokenizer(toy));
    ec.store_prompt(ptoks.data(), ptoks.size());
    ec.begin_answer();

    // 1. Short (~16 B) coincidental committed prefix + 5 unverified ahead tokens:
    //    total (n_ahead + draft) must stay capped at <= kMaxCopyK (15), and early right_ < 4
    //    must NOT escalate p to 0.92.
    size_t short_n = 0;
    size_t short_bytes = 0;
    while (short_n < ptoks.size() && short_bytes < 16u) {
        ec.append(ptoks[short_n]);
        short_bytes += toy.tok[static_cast<size_t>(ptoks[short_n])].size();
        ++short_n;
    }
    const Draft d_short = ec.propose(127);
    CHECK(d_short.n > 0 && d_short.n <= ds41::kv_layout::kMaxCopyK,
          "short committed prefix (%zu B) must stay capped at <=15, got %d", short_bytes, d_short.n);
    // Feeding 5 unverified ahead tokens must NOT push total K = 5 + d.n above kMaxCopyK (15)!
    const Draft d_ahead = ec.propose(127, ptoks.data() + short_n, 5);
    CHECK(d_ahead.n > 0 && 5 + d_ahead.n <= ds41::kv_layout::kMaxCopyK,
          "unverified ahead tokens must keep total K=5+%d <= 15", d_ahead.n);
    CHECK(d_short.p[0] < 0.85f,
          "early-step right_ < 4 must not escalate literal confidence to 0.92 (got %.3f)", d_short.p[0]);

    // 2. Once >= 48 B verbatim are committed (e.g. after 1 successful K=15 probe), cap=127 unlocks immediately!
    while (short_n < ptoks.size() && short_bytes < 64u) {
        ec.append(ptoks[short_n]);
        short_bytes += toy.tok[static_cast<size_t>(ptoks[short_n])].size();
        ++short_n;
    }
    const Draft d_long = ec.propose(127);
    CHECK(d_long.n >= 64, "committed >=64 B verbatim match must immediately unlock long copy, got %d", d_long.n);
    CHECK(d_long.p[0] >= 0.85f, "established copy momentum must restore high literal confidence (got %.3f)", d_long.p[0]);

    // 3. Duplicated source in prompt (agreeing twins >= 1, e.g. agent read same file twice):
    //    committed >= 48 B verbatim match must STILL unlock full cap=127 long copy!
    {
        const std::string dup_prompt = prompt + "\n--- second read ---\n" + prompt;
        const auto dptoks = toy.encode(dup_prompt);
        EditCopy dec(tokenizer(toy));
        dec.store_prompt(dptoks.data(), dptoks.size());
        dec.begin_answer();
        size_t dn = 0, dbytes = 0;
        while (dn < ptoks.size() && dbytes < 64u) {
            dec.append(ptoks[dn]);
            dbytes += toy.tok[static_cast<size_t>(ptoks[dn])].size();
            ++dn;
        }
        CHECK(dec.cursor().twins >= 1u, "duplicated source should retain agreeing twin");
        const Draft d_dup = dec.propose(127);
        CHECK(d_dup.n >= 64, "duplicated source with agreeing twins must still unlock long copy, got %d", d_dup.n);
    }

    // 4. Same gate applies to JSON-escaped cursor (DS41_EDIT_COPY_JSON=1):
    //    short escaped match stays capped at <= 15 (and > 0), then unlocks > 15 once >= 48 B committed!
    {
        ds41::edit_copy::Params jpar{};
        jpar.json_escape = true;
        EditCopy jec(tokenizer(toy), jpar);
        jec.store_prompt(ptoks.data(), ptoks.size());
        jec.begin_answer();
        const std::string jprefix = "{\"code\":\"module_record_0 = compute_value(0);\\nmodule";
        const std::string jfull =
            "{\"code\":\"module_record_0 = compute_value(0);\\n"
            "module_record_1 = compute_value(17);\\n"
            "module_record_2 = compute_value(34);\\nmodule_record_3";
        const auto jshort_toks = toy.encode(jprefix);
        for (int32_t t : jshort_toks) jec.append(t);
        const Draft jd_short = jec.propose(127);
        CHECK(jd_short.n > 0 && jd_short.n <= ds41::kv_layout::kMaxCopyK,
              "short JSON-escaped fragment must be >0 and capped at <=15, got %d", jd_short.n);
        EditCopy jec2(tokenizer(toy), jpar);
        jec2.store_prompt(ptoks.data(), ptoks.size());
        jec2.begin_answer();
        for (int32_t t : toy.encode(jfull)) jec2.append(t);
        const Draft jd_long = jec2.propose(127);
        CHECK(jd_long.n >= 48,
              "committed >=48 B JSON-escaped match must unlock long copy, got %d", jd_long.n);
    }

    // 5. DSML tool-call header framing (special token `<[DSML] calls>...<parameter ...>`):
    //    even when >90 B of framing verbatim-matches a prior turn in the prompt, `K > 15`
    //    staged-SWA MUST stay gated until >=48 B of real parameter body is committed after `>`.
    {
        Toy dtoy;
        const int32_t tok_dsml  = static_cast<int32_t>(dtoy.tok.size());
        dtoy.tok.push_back(""); // special token (empty text -> kEsc, matching tokenizer_token_text)
        const int32_t tok_think_end = static_cast<int32_t>(dtoy.tok.size());
        dtoy.tok.push_back(""); // special `</think>` token (NOT preceded by '<')

        auto enc_dsml_header = [&](const std::string& tool, const std::string& param) {
            std::vector<int32_t> out;
            auto push_s = [&](const std::string& s) {
                auto v = dtoy.encode(s);
                out.insert(out.end(), v.begin(), v.end());
            };
            push_s("<"); out.push_back(tok_dsml); push_s(" calls>\n");
            push_s("<"); out.push_back(tok_dsml); push_s(" invoke name=\"" + tool + "\">\n");
            push_s("<"); out.push_back(tok_dsml); push_s(" parameter name=\"" + param + "\" string=\"true\">");
            return out;
        };

        std::string body;
        for (int i = 0; i < 30; ++i) {
            body += "line_" + std::to_string(i) + "_payload = transform_item(" + std::to_string(i * 11) + ");\n";
        }
        const auto hdr_toks = enc_dsml_header("edit_file", "old_str");
        const auto body_toks = dtoy.encode(body);
        std::vector<int32_t> full_prompt;
        full_prompt.insert(full_prompt.end(), hdr_toks.begin(), hdr_toks.end());
        full_prompt.insert(full_prompt.end(), body_toks.begin(), body_toks.end());

        EditCopy ec_dsml(tokenizer(dtoy));
        ec_dsml.store_prompt(full_prompt.data(), full_prompt.size());
        ec_dsml.begin_answer();
        // Commit full ~95 B DSML header + 1 short body token (~5 B): must stay <= 15!
        for (int32_t t : hdr_toks) ec_dsml.append(t);
        ec_dsml.append(body_toks[0]);
        CHECK(ec_dsml.cursor().on && !ec_dsml.cursor().open && ec_dsml.cursor().lit >= 64u,
              "DSML header should have >=64 B literal match before framing gate (lit=%u)", ec_dsml.cursor().lit);
        const Draft d_hdr = ec_dsml.propose(127);
        CHECK(d_hdr.n > 0 && d_hdr.n <= ds41::kv_layout::kMaxCopyK,
              "DSML tool-call header alone must NOT unlock staged-SWA >15 (got %d)", d_hdr.n);
        const Draft d_hdr_ahead = ec_dsml.propose(127, body_toks.data() + 1, 5);
        CHECK(d_hdr_ahead.n > 0 && 5 + d_hdr_ahead.n <= ds41::kv_layout::kMaxCopyK,
              "DSML header + 5 unverified ahead tokens must stay <=15 (got 5+%d)", d_hdr_ahead.n);

        // Once >= 48 B of real parameter body is committed after `>`, cap=127 unlocks immediately!
        size_t body_idx = 1u;
        size_t body_bytes = dtoy.tok[static_cast<size_t>(body_toks[0])].size();
        while (body_idx < body_toks.size() && body_bytes < 56u) {
            ec_dsml.append(body_toks[body_idx]);
            body_bytes += dtoy.tok[static_cast<size_t>(body_toks[body_idx])].size();
            ++body_idx;
        }
        const Draft d_body = ec_dsml.propose(127);
        CHECK(d_body.n >= 64,
              "committed >=56 B parameter body after DSML tag must immediately unlock long copy (got %d)", d_body.n);

        // 6. `</think>` special token (NOT preceded by '<') must NOT eat subsequent body text
        //    even without a newline or `>`: >=48 B of body right after `</think>` unlocks long copy!
        EditCopy ec_think(tokenizer(dtoy));
        ec_think.store_prompt(body_toks.data(), body_toks.size());
        ec_think.begin_answer();
        for (int32_t t : dtoy.encode("thinking prefix ")) ec_think.append(t);
        ec_think.append(tok_think_end);
        size_t ti = 0u, tb = 0u;
        while (ti < body_toks.size() && tb < 56u) {
            ec_think.append(body_toks[ti]);
            tb += dtoy.tok[static_cast<size_t>(body_toks[ti])].size();
            ++ti;
        }
        const Draft d_after_think = ec_think.propose(127);
        CHECK(d_after_think.n >= 64,
              "answer body right after </think> must immediately unlock long copy without waiting for '>' (got %d)",
              d_after_think.n);
    }
}

static void test_prior_phase_anchor_and_think_copy() {
    Toy toy;
    auto tk = tokenizer(toy);
    // Use special token id 0 as `</think>` in Toy so it has empty text (special escape).
    tk.think_end = 0;

    // 1) Same-phase repetitive boilerplate (`clamp_00..clamp_02`) must be rejected under
    //    `prior_phase_only=true` (B>=2) while staying active under `prior_phase_only=false` (B==1).
    {
        EditCopy e(tk);
        const std::string prompt = "Write clamp_00 through clamp_05 in Python.\n";
        for (int32_t t : toy.encode(prompt)) e.append(t);
        e.begin_answer();
        const std::string body0 = "def clamp_00(x, lo=0, hi=1):\n    if x < lo:\n        return lo\n    return x\n\n";
        const std::string body1 = "def clamp_01(x, lo=0, hi=1):\n    if x < lo:\n        return lo\n    return x\n\n";
        const std::string head2 = "def clamp_02(x, lo=0, hi=1):\n    if x < lo:\n";
        for (int32_t t : toy.encode(body0 + body1 + head2)) e.append(t);
        CHECK(e.has_live_cursor(), "same-phase boilerplate should have live cursor");
        CHECK(!e.has_prior_phase_anchor(), "same-phase boilerplate must NOT be a prior-phase anchor");
        const Draft d_b1 = e.propose(15, nullptr, 0, /*prior_phase_only=*/false);
        const Draft d_b2 = e.propose(15, nullptr, 0, /*prior_phase_only=*/true);
        CHECK(d_b1.n >= 2, "B==1 (prior_phase_only=false) must keep proposing");
        CHECK(d_b2.n == 0, "B>=2 (prior_phase_only=true) must block same-phase self-copy");
        int32_t wtoks[32]{};
        float wprobs[32]{};
        CHECK(e.propose_wide(wtoks, wprobs, 32, nullptr, nullptr, 0, true) == 0,
              "propose_wide prior_phase_only must block same-phase self-copy");
    }

    // 2) `<think>...</think>` -> final answer verbatim code copy MUST be preserved under
    //    `prior_phase_only=true` AND stop cleanly before `</think>`, while same-phase loops
    //    after `</think>` remain blocked.
    {
        EditCopy e(tk);
        const std::string prompt = "Draft a cache class in thinking, then output it verbatim.\n";
        for (int32_t t : toy.encode(prompt)) e.append(t);
        e.begin_answer();
        const std::string think_code =
            "class MiniCache:\n"
            "    def __init__(self, cap):\n"
            "        self.cap = cap\n"
            "        self.data = {}\n"
            "    def get(self, key):\n"
            "        return self.data.get(key)\n";
        for (int32_t t : toy.encode("Thinking plan:\n" + think_code)) e.append(t);
        e.append(tk.think_end); // </think>
        const std::string ans_prefix = "class MiniCache:\n    def __init__(self, cap):\n";
        for (int32_t t : toy.encode(ans_prefix)) e.append(t);
        CHECK(e.has_prior_phase_anchor(), "copy from <think> after </think> must be a prior-phase anchor");
        const Draft d_b2 = e.propose(15, nullptr, 0, /*prior_phase_only=*/true);
        CHECK(d_b2.n >= 4, "<think>->answer copy must keep proposing under prior_phase_only=true (got %d)", d_b2.n);
        int32_t wtoks[64]{};
        float wprobs[64]{};
        const int wn = e.propose_wide(wtoks, wprobs, 64, nullptr, nullptr, 0, true);
        CHECK(wn >= 4, "propose_wide prior_phase_only must preserve <think>->answer copy (got %d)", wn);
        for (int j = 0; j < wn; ++j) {
            CHECK(wtoks[j] != tk.think_end, "propose_wide must not bleed </think> into final answer");
        }
    }

    // 3) Prompt-anchored edit/rewrite MUST stay allowed under `prior_phase_only=true`.
    {
        EditCopy e(tk);
        const std::string prompt =
            "def compute_total(items, tax_rate):\n"
            "    subtotal = sum(items)\n"
            "    return subtotal * (1 + tax_rate)\n";
        for (int32_t t : toy.encode(prompt)) e.append(t);
        e.begin_answer();
        for (int32_t t : toy.encode("def compute_total(items, tax_rate):\n")) e.append(t);
        CHECK(e.has_prior_phase_anchor(), "prompt copy must be a prior-phase anchor");
        const Draft d_b2 = e.propose(15, nullptr, 0, /*prior_phase_only=*/true);
        CHECK(d_b2.n >= 4, "prompt copy must keep proposing under prior_phase_only=true (got %d)", d_b2.n);
    }
    // 4) Short prompt template loop (~108 B `def clamp_NN`) must NOT satisfy
    //    `has_multi_confirmed_copy(128u)`, whereas a long unbroken >=160 B copy from
    //    prompt or `<think>` unlocks BOTH ordinary (`128u`) and wide (`160u`) multi-slot
    //    copy, and immediately drops back to false on any single-character miss.
    {
        EditCopy e(tk);
        const std::string tpl =
            "Write clamp_00 through clamp_49:\n"
            "def clamp_NN(x, lo=0, hi=1):\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n";
        for (int32_t t : toy.encode(tpl)) e.append(t);
        e.begin_answer();
        const std::string ans_tpl =
            "def clamp_00(x, lo=0, hi=1):\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n";
        for (int32_t t : toy.encode(ans_tpl)) e.append(t);
        CHECK(!e.has_multi_confirmed_copy(EditCopy::kMultiMinLitBytes),
              "short 108B prompt template must NOT unlock B>=2 EditCopy");
        CHECK(!e.has_multi_confirmed_copy(EditCopy::kMultiWideMinLitBytes),
              "short 108B prompt template must NOT unlock B>=2 Wide-Verify");
    }
    {
        EditCopy e(tk);
        const std::string long_src =
            "class BoundedLruCache:\n"
            "    def __init__(self, capacity: int = 1024) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError(\"capacity must be positive\")\n"
            "        self._capacity = capacity\n"
            "        self._store = {}\n"
            "        self.hits = 0\n"
            "        self.misses = 0\n"
            "    def clear(self) -> None:\n"
            "        self._store.clear()\n";
        for (int32_t t : toy.encode(long_src)) e.append(t);
        e.begin_answer();
        const std::string prefix_180 =
            "class BoundedLruCache:\n"
            "    def __init__(self, capacity: int = 1024) -> None:\n"
            "        if capacity <= 0:\n"
            "            raise ValueError(\"capacity must be positive\")\n"
            "        self._capacity = capacity\n";
        for (int32_t t : toy.encode(prefix_180)) e.append(t);
        CHECK(e.has_multi_confirmed_copy(EditCopy::kMultiMinLitBytes),
              "long >=128B unbroken prompt copy must unlock B>=2 EditCopy");
        CHECK(e.has_multi_confirmed_copy(EditCopy::kMultiWideMinLitBytes),
              "long >=160B unbroken prompt copy must unlock B>=2 Wide-Verify");
        // Any divergence immediately drops back to ordinary drafts.
        for (int32_t t : toy.encode("        self._extra = 999\n")) e.append(t);
        CHECK(!e.has_multi_confirmed_copy(EditCopy::kMultiMinLitBytes),
              "miss must immediately revoke B>=2 multi-confirmed copy");
    }
}

int main() {
    test_default();
    test_length();
    test_json_escape();
    test_reanchor_json_diff_and_replay();
    test_ordinary_multislot_preview_and_direct_probe_catchup();
    test_committed_long_copy_gate_and_early_copies();
    test_zero_overhead_invariants();
    test_offer();
    test_offer_in_the_step();
    test_chats_default();
    test_const_preview_front_draft_no_mutation();
    test_prior_phase_anchor_and_think_copy();
    test_without_a_tokenizer();
    test_draft_budget();
    test_out_of_memory();
    test_records(0);
    test_records(3000);
    test_numbered_lines();
    test_line_numbers();
    test_line_numbers_kept();
    test_line_numbers_switch();
    test_long_line();
    test_cut_at_the_limit();
    test_no_start_of_line();
    test_renamed_word();
    test_special_tokens();
    test_first_copy();
    test_disagreement();
    test_end_of_prompt();
    test_end_of_message(Toy::kUser);
    test_end_of_message(0);
    test_special_token_of_another();
    test_special_numbers();
    test_word_like_a_mark();
    for (uint32_t s = 1; s <= 40; ++s) test_slots_and_forks(s);
    for (uint32_t s = 1; s <= 200; ++s) test_random(s);
    std::printf(g_fail ? "%d checks failed\n" : "edit copy: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
