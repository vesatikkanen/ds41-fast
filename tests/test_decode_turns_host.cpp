// Host tests for DS41_DECODE_TURNS (ds41_decode_turns.hpp): who decodes when more chats run than a step on one Spark holds.
#include "ds41_decode_turns.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <random>

#define CHECK(c) do { ++checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace dt = ds41::decode_turns;
using Ids = std::vector<uint64_t>;
static long checks = 0;
static constexpr uint32_t kSplit = 12u; // rows of the split path on one Spark

static Ids range(uint64_t a, uint64_t b) { Ids v; for (; a <= b; ++a) v.push_back(a); return v; }
static Ids pick(dt::Turns& t, Ids v, bool prompts = false, uint32_t split = kSplit) { t.pick(v, split, prompts, [](uint64_t id) { return id; }); return v; }

static void settings() {
    CHECK(dt::chats(1, nullptr) == 0 && dt::chats(1, "") == 0 && dt::chats(1, "0") == 0 && dt::chats(1, "x") == 0);
    CHECK(dt::chats(1, "8x") == 0 && dt::chats(1, "-3") == 0 && dt::chats(1, "8") == 8 && dt::chats(1, "999") == dt::kMaxChats);
    for (int world : {2, 3, 4}) CHECK(dt::chats(world, "8") == 0);
    CHECK(dt::turn_ms(nullptr) == 0 && dt::turn_ms("1500") == 1500 && dt::turn_ms("99999") == dt::kMaxTurnMs);
}

// Off, or no more chats than the split path has rows: the same chats in the same order.
static void unchanged() {
    dt::Turns off, on(8, 1500);
    for (uint64_t n = 0; n <= 64; ++n) CHECK(pick(off, range(1, n)) == range(1, n));
    for (uint64_t n = 0; n <= kSplit; ++n)
        for (int s = 0; s < 4; ++s) { CHECK(pick(on, range(1, n)) == range(1, n)); on.note_step(900.0); }
    CHECK(pick(on, range(1, 40), false, 0u) == range(1, 40)); // no split path
    CHECK(pick(on, range(1, 16)).size() == 8u);
    CHECK(pick(on, range(1, 12)) == range(1, 12)); // down to 12 again, and the queue is forgotten
    CHECK(pick(on, range(1, 16)) == range(1, 8)); on.note_step(1500.0);
    CHECK(pick(on, range(1, 16)) == range(9, 16));
    CHECK(pick(on, range(1, 12)) == range(1, 12));
    CHECK(pick(on, range(1, 16)) == range(1, 8));
    dt::Turns wide(20, 0); // never more than the split path has rows
    CHECK(pick(wide, range(1, 16)) == range(1, 12));
}

static void order() {
    dt::Turns t(8, 1500);
    for (int round = 0; round < 5; ++round) { // 500 ms per step: turns of three steps
        for (int s = 0; s < 3; ++s) { CHECK(pick(t, range(1, 16)) == range(1, 8)); t.note_step(500.0); }
        for (int s = 0; s < 3; ++s) { CHECK(pick(t, range(1, 16)) == range(9, 16)); t.note_step(500.0); }
    }
    dt::Turns p(8, 1500); // prompts wait: half of it, two steps
    for (int s = 0; s < 2; ++s) { CHECK(pick(p, range(1, 16), true) == range(1, 8)); p.note_step(500.0); }
    CHECK(pick(p, range(1, 16), true) == range(9, 16));
    CHECK(pick(p, range(1, 16), true) == range(9, 16)); // no step has run: nobody loses the turn

    dt::Turns q(12, 0); // one step per turn: those who have waited always go first
    CHECK(pick(q, range(1, 16)) == range(1, 12));
    CHECK(pick(q, range(1, 16)) == range(1, 12)); q.note_step(700.0); // here, too, a turn has at least one step
    CHECK((pick(q, range(1, 16)) == Ids{1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16})); q.note_step(700.0);
    CHECK((pick(q, range(1, 16)) == Ids{1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16})); q.note_step(700.0);

    dt::Turns e(8, 1500);
    CHECK(pick(e, range(1, 16)) == range(1, 8)); e.note_step(500.0);
    Ids v = range(1, 16); v.erase(v.begin() + 2); // 3 ends or is cancelled: 9 moves up at once, the others go on
    CHECK((pick(e, v) == Ids{1, 2, 4, 5, 6, 7, 8, 9})); e.note_step(500.0);
    v.erase(std::find(v.begin(), v.end(), 10)); // 10 is cancelled while it waits
    v.push_back(17);                            // a new one: behind those that wait, in front of those that ran
    CHECK((pick(e, v) == Ids{1, 2, 4, 5, 6, 7, 8, 9})); e.note_step(500.0);
    CHECK((pick(e, v) == Ids{9, 11, 12, 13, 14, 15, 16, 17})); e.note_step(500.0); // 9 came a step later and stays
    CHECK((pick(e, v) == Ids{1, 11, 12, 13, 14, 15, 16, 17})); // until it has had three steps, too
}

// The caller uses the id of a chat that has ended again, for example while the other kind of chats had its step.
static void reused_id() {
    std::map<uint64_t, uint64_t> serial;
    for (uint64_t id = 1; id <= 16; ++id) serial[id] = 100 + id;
    dt::Turns t(8, 1500);
    auto next = [&] { Ids v = range(1, 16); t.pick(v, kSplit, false, [&](uint64_t id) { return serial.at(id); }); return v; };
    CHECK(next() == range(1, 8)); t.note_step(500.0);
    serial[1] = 200; // another chat: it stands behind 9 to 16, and 9 moves up
    CHECK(next() == range(2, 9)); t.note_step(1000.0);
    CHECK(next() == range(9, 16)); t.note_step(1500.0);
    CHECK(next() == range(1, 8));
}

// Chats come, end and are cancelled at random. Everybody gets a step within the promised time, and equal shares of them.
static void random_loads() {
    std::mt19937 g(5);
    auto real = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(g); };
    double longest = 0.0;
    for (int run = 0; run < 400; ++run) {
        const int limit = 1 + int(g() % 12), ms = std::vector<int>{0, 500, 1500, 3000}[g() % 4], most = 13 + int(g() % 20);
        dt::Turns t(limit, ms);
        struct Chat { int left; double waited; int ahead; };
        std::map<uint64_t, Chat> all;
        uint64_t next = 1;
        for (int step = 0; step < 400; ++step) {
            while (int(all.size()) < most && g() % 3 != 0) all[next++] = {1 + int(g() % 60), 0.0, -1};
            for (auto it = all.begin(); it != all.end();) it = g() % 100 == 0 ? all.erase(it) : std::next(it);
            Ids ids;
            for (auto& [id, c] : all) ids.push_back(id);
            const bool prompts = g() % 4 == 0;
            const Ids now = pick(t, ids, prompts);
            CHECK(std::is_sorted(now.begin(), now.end()) && std::adjacent_find(now.begin(), now.end()) == now.end());
            CHECK(std::includes(ids.begin(), ids.end(), now.begin(), now.end()));
            CHECK(now.size() == (ids.size() <= kSplit ? ids.size() : size_t(limit)));
            const double took = real(200.0, 700.0);
            t.note_step(took);
            for (auto& [id, c] : all) {
                if (!std::binary_search(now.begin(), now.end(), id)) {
                    c.waited += took;
                    if (c.ahead < 0) c.ahead = int(all.size()) - 1; // at most all the others
                    CHECK(c.waited <= std::ceil(double(most) / limit) * (ms + 700.0));
                    longest = std::max(longest, c.waited);
                } else { c.waited = 0.0; c.ahead = -1; --c.left; }
            }
            for (uint64_t id : now) if (all.at(id).left <= 0) all.erase(id);
        }
    }
    CHECK(longest > 1000.0);

    for (int n : {13, 14, 16, 24, 40}) // the same chats all the time
        for (int limit : {8, 12})
            for (int ms : {0, 1500}) {
                dt::Turns t(limit, ms);
                std::map<uint64_t, int> steps;
                for (int s = 0; s < 6000; ++s) { for (uint64_t id : pick(t, range(1, uint64_t(n)))) ++steps[id]; t.note_step(450.0); }
                CHECK(int(steps.size()) == n);
                for (auto& [id, k] : steps) CHECK(std::abs(k - 6000 * limit / n) <= 8);
            }
}

int main() {
    settings();
    unchanged();
    order();
    reused_id();
    random_loads();
    std::printf("PASS test_decode_turns_host: %ld checks\n", checks);
}
