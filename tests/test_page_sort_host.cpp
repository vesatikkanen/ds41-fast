// tests/test_page_sort_host.cpp: PageSorter (include/ds41_page_sort.hpp) on simulated memory, no GPU.
//
// The memory: every page has a hidden kind. As measured on a GB10, a pair of equal pages takes 16.1 us and a different one 17.1,
// 8 % of the tests are up to 1 us slower by chance, a part of every test falls into its neighbours, sets follow the measured
// curve. On top: an offset of every page, drift, and stretches where one test in four takes far longer.
#include "ds41_page_sort.hpp"

#include <cstdlib>
#include <random>

namespace pk = ds41::page_sort;

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Memory {
    std::vector<int> kind;
    std::mt19937 rng{7};
    double noise = 0.16, offset = 0.05, drift = 0.3, gap = 1.4, tail = 0.08, fail_after = 1e30, whole = 1.0; // whole: slower everywhere
    double now_ms = 0.0;
    std::vector<float> own;
    Memory(size_t n, double share, double keep) : kind(n), own(n) { // keep: how often a neighbour is equal beyond chance
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::normal_distribution<double> g;
        for (size_t i = 0; i < n; ++i) kind[i] = i && u(rng) < keep ? kind[i - 1] : u(rng) < share;
        for (auto& x : own) x = static_cast<float>(g(rng));
    }
    bool operator()(const uint32_t* pages, int tests, int per, float* us) {
        std::normal_distribution<double> g;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::vector<double> d(static_cast<size_t>(tests) + 2, 0.0);
        for (int t = 0; t < tests; ++t) {
            int ones = 0; double extra = 0.0;
            for (int k = 0; k < per; ++k) { REQUIRE(pages[t * per + k] < kind.size()); ones += kind[pages[t * per + k]]; extra += offset * own[pages[t * per + k]]; }
            const double q = static_cast<double>(ones) / per, mixed = 1.0 - std::pow(std::fabs(2.0 * q - 1.0), 3.0);
            const double slow = 8.15 * per * (1.0 + gap / 16.3 * mixed), delta = slow - 8.15 * per + (whole - 1.0) * 8.15 * per;
            us[t] = static_cast<float>(8.15 * per + (per == 2 ? extra : 0.0) + noise * g(rng) * std::sqrt(per / 2.0) +
                                       (per == 2 && u(rng) < tail ? 1.1 * u(rng) : 0.0) + drift * std::sin(now_ms / 300.0) * per / 2.0 + (u(rng) < (t % 1500 < 128 ? 0.25 : 0.001) ? 3.0 + 27.0 * u(rng) : 0.0));
            d[static_cast<size_t>(t) + 1] = delta;
            now_ms += (us[t] + delta) * 1e-3;
        }
        for (int t = 0; t < tests; ++t) {
            const double* q = &d[static_cast<size_t>(t)];
            us[t] += static_cast<float>(per == 2 ? 0.22 * q[0] + 0.66 * q[1] + 0.12 * q[2] : q[1]);
        }
        return now_ms < fail_after;
    }
};

struct Result { bool ok; double right, known; pk::Report r; };

static Result run(Memory& m, double limit) {
    auto elapsed = [&m]() { return m.now_ms; };
    std::vector<uint8_t> k(m.kind.size(), 9);
    Result x{};
    pk::PageSorter<Memory, decltype(elapsed)> s(m, elapsed, k.size(), limit);
    x.ok = s.run(k.data(), x.r);
    size_t same = 0, known = 0;
    for (size_t i = 0; i < k.size(); ++i) { REQUIRE(k[i] <= 2); if (k[i]) { ++known; same += (k[i] == 1) == (m.kind[i] == 1); } }
    x.known = static_cast<double>(known) / static_cast<double>(k.size());
    x.right = known ? static_cast<double>(std::max(same, known - same)) / static_cast<double>(known) : 0.0;
    char line[512]; pk::print_line(line, sizeof line, x.r, x.ok);
    std::printf("%s\n    right %.2f %% of %.2f %% known, %d tests, %d again\n", line, 100 * x.right, 100 * x.known, x.r.tests, x.r.again);
    REQUIRE(x.ok || known == 0);
    REQUIRE(x.ok == (x.r.why[0] == 0));
    return x;
}

int main() {
    { Memory m(51200, 0.5, 0.15); const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.99 && x.known > 0.99 && x.r.ms < 3200); }
    { Memory m(36864, 0.5, 0.0); m.noise = 0.35; const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.99 && x.known > 0.95 && x.r.ms < 3200); }
    { Memory m(51200, 0.8, 0.0); const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.985); }
    { Memory m(51200, 0.25, 0.5); const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.99); }
    { Memory m(51200, 0.08, 0.5); const auto x = run(m, 3000); REQUIRE(!x.ok || x.right > (x.r.one_kind ? 0.9 : 0.99)); } // few of one kind: no answer is right
    { // The driver hands out sorted memory: long rows of one kind.
        Memory m(36864, 0.5, 0.0);
        for (size_t i = 0; i < m.kind.size(); ++i) m.kind[i] = (i / 12000) & 1;
        const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.995 && x.known > 0.99);
    }
    { Memory m(5120, 0.5, 0.0); const auto x = run(m, 1500); REQUIRE(x.ok && x.right > 0.995 && x.known > 0.99 && x.r.ms < 700); }
    // One kind only, or no difference between the kinds, at full speed: "one kind", quickly. The same memory, but slower
    // everywhere: cannot tell.
    for (const double whole : {1.0, 1.09}) for (const double gap : {0.0, 1.4}) {
        Memory m(51200, gap > 0.0 ? 1.0 : 0.5, 0.0); m.gap = gap; m.whole = whole;
        const auto x = run(m, 3000);
        REQUIRE(x.r.ms < 120 && x.ok == (whole == 1.0) && x.r.one_kind == x.ok && x.r.pages[x.ok ? 1 : 0] == 51200);
    }
    { Memory m(8192, 0.03, 0.0); const auto x = run(m, 3000); REQUIRE(x.ok && x.right > 0.95); } // 3 % of the other kind: either answer is fine
    for (int seed = 0; seed < 200; ++seed) { // never two kinds out of noise
        Memory m(4096, 0.5, 0.0); m.gap = 0.0; m.rng.seed(static_cast<unsigned>(1000 + seed)); m.noise = 0.05 + 0.01 * seed;
        auto elapsed = [&m]() { return m.now_ms; };
        std::vector<uint8_t> k(m.kind.size()); pk::Report r;
        pk::PageSorter<Memory, decltype(elapsed)> s(m, elapsed, k.size(), 3000);
        REQUIRE((!s.run(k.data(), r) || r.one_kind) && r.ms < 250);
    }
    { // Known pages of an earlier call: the same numbers, not any.
        Memory m(20480 + 80, 0.5, 0.0);
        // The last 80 pages: 40 of each kind.
        for (int i = 0; i < 80; ++i) m.kind[static_cast<size_t>(20480 + i)] = i >= 40;
        auto elapsed = [&m]() { return m.now_ms; };
        std::vector<uint8_t> k(20480); pk::Report r;
        std::vector<uint32_t> ref[2];
        for (uint32_t i = 0; i < 80; ++i) ref[(i >= 40) != (i % 40 == 3 || i % 40 == 19)].push_back(20480 + i); // four of them are wrong
        pk::PageSorter<Memory, decltype(elapsed)> s(m, elapsed, k.size(), 3000, ref);
        REQUIRE(s.run(k.data(), r));
        size_t same = 0; for (size_t i = 0; i < k.size(); ++i) same += k[i] == (m.kind[i] ? 2 : 1);
        REQUIRE(same > k.size() * 99 / 100);
        for (const int only : {0, 1}) { // the range holds one kind only, the known pages tell which
            Memory o(8192 + 80, only, 0.0);
            std::vector<uint32_t> good[2];
            for (uint32_t i = 0; i < 80; ++i) { o.kind[8192 + i] = i >= 40; good[i >= 40].push_back(8192 + i); }
            auto e3 = [&o]() { return o.now_ms; };
            std::vector<uint8_t> q(8192);
            pk::PageSorter<Memory, decltype(e3)> s3(o, e3, q.size(), 3000, good);
            REQUIRE(s3.run(q.data(), r) && r.pages[only + 1] > 8192 * 99 / 100 && r.pages[2 - only] == 0);
        }
        Memory a(20480 + 80, 1.0, 0.0); // all pages alike
        auto e2 = [&a]() { return a.now_ms; };
        pk::PageSorter<Memory, decltype(e2)> s2(a, e2, k.size(), 3000, ref);
        REQUIRE(!s2.run(k.data(), r) && r.ms < 150);
    }
    // Too much noise: no answer is right, a wrong one with a good conscience is not.
    { Memory m(51200, 0.5, 0.0); m.noise = 3.0; const auto x = run(m, 3000); REQUIRE(!x.ok || x.right > 0.9); }
    // Short of time, one reading for less than half of the pages: no answer is right, a wrong one is not.
    { Memory m(51200, 0.5, 0.0); const auto x = run(m, 480); REQUIRE((!x.ok || x.right > 0.99) && x.r.ms < 600); }
    { Memory m(51200, 0.5, 0.0); const auto x = run(m, 0); REQUIRE(!x.ok); }
    { Memory m(51200, 1.0, 0.0); m.now_ms = 1.0; const auto x = run(m, 0); REQUIRE(!x.ok && x.r.tests == 0); } // no time: not even a look
    { Memory m(1151, 0.0, 0.0); for (size_t i = 1024; i < 1151; ++i) m.kind[i] = 1; const auto x = run(m, 3000); REQUIRE(!x.r.one_kind); } // the last pages count too
    // An error of the reader, few pages.
    { Memory m(51200, 0.5, 0.0); m.fail_after = 300; const auto x = run(m, 3000); REQUIRE(!x.ok); }
    { Memory m(500, 0.5, 0.0); const auto x = run(m, 3000); REQUIRE(!x.ok && x.r.tests == 0); }
    // Later readings are delayed (found by a review): 12 of 100 by 3 us, and 30 of 100 by one gap.
    for (const double delay : {3.0, 1.0}) {
        Memory m(5120, 0.5, 0.0);
        int calls = 0;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        auto busy = [&](const uint32_t* pages, int tests, int per, float* us) {
            const bool ok = m(pages, tests, per, us);
            if (per == 2 && ++calls > 3) for (int t = 0; t < tests; ++t) if (u(m.rng) < (delay > 2.0 ? 0.12 : 0.30)) us[t] += static_cast<float>(delay);
            return ok;
        };
        auto elapsed = [&]() { return m.now_ms; };
        std::vector<uint8_t> k(5120); pk::Report r;
        pk::PageSorter<decltype(busy), decltype(elapsed)> s(busy, elapsed, k.size(), 1500);
        const bool ok = s.run(k.data(), r);
        size_t known = 0, same = 0;
        for (size_t i = 0; i < k.size(); ++i) if (k[i]) { ++known; same += (k[i] == 1) == (m.kind[i] == 1); }
        same = std::max(same, known - same);
        std::printf("delayed by %.0f us: %d, %zu of %zu known pages wrong, %d unknown, %.0f ms\n", delay, ok, known - same, known, r.pages[0], r.ms);
        REQUIRE(ok ? !r.one_kind && known - same <= known / 100 : known == 0);
    }
    // A lying memory (found by a review): pairs show kinds that do not exist, and the proof must not believe them although one set
    // of every round, always at the same place, takes longer. slow_place 3: only one set in all.
    for (int slow_place = 0; slow_place < 4; ++slow_place) {
        int sets = 0;
        auto liar = [&](const uint32_t* pages, int tests, int per, float* us) {
            for (int t = 0; t < tests; ++t) {
                if (per == 2) us[t] = ((pages[2 * t] ^ pages[2 * t + 1]) & 1u ? 17.0f : 16.0f) + 0.01f * static_cast<float>(t % 7);
                else { us[t] = (slow_place < 3 ? sets % 3 == slow_place : sets == 2) ? 1430.0f : 1100.0f; ++sets; }
            }
            return true;
        };
        auto elapsed = []() { return 0.0; };
        std::vector<uint8_t> k(1024); pk::Report r;
        pk::PageSorter<decltype(liar), decltype(elapsed)> s(liar, elapsed, k.size(), 3000);
        REQUIRE(!s.run(k.data(), r) && sets == 48); // the proof and the look for one kind
        for (const uint8_t q : k) REQUIRE(q == 0);
    }
    { // Outliers on both sides in the first launch must not end the sorting (found by a review).
        std::vector<float> us;
        for (int i = 0; i < 4096; ++i) us.push_back((i % 8 == 0 ? 13.0f : i % 8 == 7 ? 20.0f : i % 2 ? 16.0f : 17.0f) + 0.02f * static_cast<float>(i % 11));
        REQUIRE(pk::fit_two_humps(pk::undisturbed(us)).apart() > 5.0);
    }
    for (int stop = 0; stop < 60; ++stop) { // the time runs out between any two looks at the clock
        Memory m(8192, 0.5, 0.0);
        int looks = 0;
        auto elapsed = [&]() { return looks++ < stop ? 0.0 : 1e6; };
        std::vector<uint8_t> k(8192, 9); pk::Report r;
        pk::PageSorter<Memory, decltype(elapsed)> s(m, elapsed, k.size(), 3000);
        const bool ok = s.run(k.data(), r);
        size_t known = 0, same = 0;
        for (size_t i = 0; i < k.size(); ++i) if (k[i]) { ++known; same += (k[i] == 1) == (m.kind[i] == 1); }
        REQUIRE(ok ? std::max(same, known - same) > known * 95 / 100 : known == 0);
    }
    std::printf("PASS page sorting on simulated memory\n");
}
