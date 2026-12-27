// Host tests of include/ds41_edit_copy.hpp: what the edit cursor learns, when it says nothing, and that no input breaks it.
#include "../include/ds41_edit_copy.hpp"
#include "../include/ds41_fast.h"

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

static long g_room = -1; // so many more allocations succeed; negative: all
static bool g_ran_out = false;
void* operator new(std::size_t n) {
    if (g_room == 0) { g_ran_out = true; throw std::bad_alloc(); }
    if (g_room > 0) --g_room;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Splits as the real tokenizer does at the places the cursor relies on: a word with the space in front of it, up to
// three digits, a run of other characters.
struct Toy {
    std::unordered_map<std::string, int32_t> id;
    std::vector<std::string> tok{"", "", "", ""}; // special tokens: a tag of tool calls, and the three below
    static constexpr int32_t kEnd = 1, kUser = 2, kAssistant = 3;
    int32_t get(const std::string& s) { auto [it, isnew] = id.emplace(s, static_cast<int32_t>(tok.size())); if (isnew) tok.push_back(s); return it->second; }
    std::vector<int32_t> encode(const std::string& s) {
        std::vector<int32_t> out;
        const auto alpha = [](char c) { return ds41::edit_copy::is_alpha(static_cast<uint8_t>(c)); };
        const auto digit = [](char c) { return ds41::edit_copy::is_digit(static_cast<uint8_t>(c)); };
        for (size_t i = 0; i < s.size();) {
            size_t e = i;
            if (alpha(s[i]) || (s[i] == ' ' && i + 1 < s.size() && alpha(s[i + 1]))) { ++e; while (e < s.size() && alpha(s[e])) ++e; }
            else if (digit(s[i])) while (e < s.size() && digit(s[e]) && e - i < 3) ++e;
            else { ++e; while (e < s.size() && !alpha(s[e]) && !digit(s[e]) && s[e] != ' ' && s[e - 1] != '\n') ++e; }
            out.push_back(get(s.substr(i, e - i)));
            i = e;
        }
        return out;
    }
};
static std::string_view toy_text(void* c, int32_t id) { return static_cast<Toy*>(c)->tok[static_cast<size_t>(id)]; }
static int toy_encode(void* c, const uint8_t* s, int n, int32_t* out, int cap) {
    const auto v = static_cast<Toy*>(c)->encode(std::string(reinterpret_cast<const char*>(s), static_cast<size_t>(n)));
    if (static_cast<int>(v.size()) > cap) return -1;
    std::copy(v.begin(), v.end(), out);
    return static_cast<int>(v.size());
}
static ds41::edit_copy::Tokenizer tokenizer(Toy& toy) { return {&toy, toy_text, toy_encode, Toy::kEnd, Toy::kUser, Toy::kAssistant}; }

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
// Broken text that spells special token 257, which only the request beside this one has seen: it must not come out.
static void test_special_token_of_another() {
    Toy toy;
    toy.tok.resize(300);
    EditCopy other(tokenizer(toy)), e(tokenizer(toy));
    other.append(257);
    const std::string line = "The sign on the old gate says #\xFF\x80\x82\x81# and nothing else.\n";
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
    EditCopy e(tokenizer(toy)), twin(tokenizer(toy));
    all = noise(400);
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
    CHECK(c_api.find("engine->tokenizer = *tokenizer;\n        const uint8_t* text = nullptr;") != std::string::npos &&
          c_api.find("(void)tokenizer->token_text(tokenizer->ctx, 0, &text);") != std::string::npos, "the texts exist before the first answer");
    CHECK(s12.find("ds41::edit_copy::take(draft, k, sds.copy_tokens)") != std::string::npos &&
          s12.find("ds41::edit_copy::take(draft, n, sds.sam_chain_tokens)") != std::string::npos &&
          s12.find("assign(draft.token") == std::string::npos, "the step takes the tokens of a copy with take()");
    for (const char* file : {"src/engine/01_request_state.cuh", "src/engine/12_step_tp4.cuh"}) {
        std::ifstream f(file);
        const std::string code((std::istreambuf_iterator<char>(f)), {});
        CHECK(code.find("edit_copy::") != std::string::npos && code.find("edit_copy->") == std::string::npos, "%s passes the guards", file);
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
        CHECK(at(nullptr, w) == 15 && at("", w) == at(nullptr, w), "default with %d nodes", w);
        CHECK(at("0", w) == 0 && at("off", w) == 0 && at("-3", w) == 0, "off with %d nodes", w);
        CHECK(at("1", w) == 15 && at("12", w) == 12 && at("99", w) == 15, "on with %d nodes", w);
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

int main() {
    test_default();
    test_length();
    test_without_a_tokenizer();
    test_draft_budget();
    test_out_of_memory();
    test_records(0);
    test_records(3000);
    test_numbered_lines();
    test_renamed_word();
    test_special_tokens();
    test_first_copy();
    test_disagreement();
    test_end_of_prompt();
    test_end_of_message(Toy::kUser);
    test_end_of_message(0);
    test_special_token_of_another();
    for (uint32_t s = 1; s <= 40; ++s) test_slots_and_forks(s);
    for (uint32_t s = 1; s <= 200; ++s) test_random(s);
    std::printf(g_fail ? "%d checks failed\n" : "edit copy: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
