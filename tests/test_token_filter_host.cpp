// tests/test_token_filter_host.cpp - top_p, top_k and min_p at temperature > 0 (TokenFilter in ds41_sampler.hpp).
//
// Plays a row for one to four Sparks: each races its cut of the vocabulary without filters and names its eight largest logits.
// Rank 0 settles the row from the merged list or, if that is not enough, from all logits. The engine gathers all logits and takes
// draw_filtered_short(), which looks for the eight best itself, or with DS41_FILTER_SHORTLIST=0 draw_filtered().
// tests/test_checked_tokens_host.cpp runs the engine's own code.
//   1. pointwise: token, score bits and the set of kept tokens equal a brute-force version that follows the rule token by token
//      with its own exact comparison at the border, for one to four Sparks, with and without a grammar, with equal logits also
//      across Sparks and at every border;
//   2. the set equals the one of a plain floating-point version (min_p, top_k, softmax, top_p as in vLLM), unless the border is
//      closer than the rounding of the masses;
//   3. the distribution: a fixed number of draws against the target (chi-square), no token outside the set;
//   4. negative controls: eight wrong rules fail the pointwise check, and the three that bend the distribution fail that check.
//   5. after reserve() a step takes no memory;
//   6. draw_filtered_short() gives the bits of draw_filtered() in all of this, and on rows made to be hard for its list.
// Prints how often the list was enough and the time of the exact way on a full vocabulary (made-up logits).
#include "ds41_grammar_mask.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_sampler.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

// Use the vector sizes and the reservations of the engine itself.
namespace ds41::runtime {
constexpr int kMaxSpecK = 8;
struct TokenSampleOutput {
    int32_t token_id = 0;
    double best_score = 0.0;
    bool faulted() const { return numeric_guard::score_faulted(best_score); }
};
}
struct WireTruncateItem { int32_t fields[5]; };
struct ds41_engine_t {
    ds41_init_cfg_t cfg{};
    int decode_max_m = 192, adaptive_max_rows = 64;
#include "decode_scratch.inc"
    decode_scratch;
};

static long g_allocations = 0;
void* operator new(size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace {
using namespace ds41;
#define REQUIRE(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

struct Row {
    std::vector<float> logits;
    std::vector<uint32_t> mask; // empty: no grammar
    SampleParams sp;            // seed and temperature
    TokenFilter f;
    uint64_t pos = 0;
    int V() const { return static_cast<int>(logits.size()); }
    bool ok(int v) const { return mask.empty() || ((mask[static_cast<size_t>(v >> 5)] >> (v & 31)) & 1u) != 0u; }
    TokenRace race() const { return {sp.seed, pos, 1.0 / static_cast<double>(sp.temperature)}; }
};

enum class Wrong {
    None, BorderTokenOut, NotRenormalised, LargerIdFirst, MinPLast, GrammarLast, // another rule
    ListIsEnough,       // any free winner among the eight is taken
    EachSparkItsOwnSet, // every Spark filters its cut alone
    BestIfRefused,      // the best token instead of a new race
};

// Is ahead < p * total, exactly? Compares the binary digits of ahead / total with those of p.
bool below(uint64_t ahead, double p, uint64_t total) {
    if (p >= 1.0) return true;
    if (ahead >= total) return false;
    while (p > 0.0) {
        ahead *= 2u;
        p *= 2.0;
        const bool a = ahead >= total, b = p >= 1.0;
        if (a != b) return b;
        if (a) ahead -= total;
        if (b) p -= 1.0;
    }
    return false;
}

bool ahead(const Row& r, int a, int b, Wrong wrong) { // is a in front of b?
    const float x = r.logits[static_cast<size_t>(a)], y = r.logits[static_cast<size_t>(b)];
    return x > y || (x == y && (wrong == Wrong::LargerIdFirst ? a > b : a < b));
}

// The rule, token by token, on the tokens [lo, hi).
std::vector<int> kept_tokens(const Row& r, Wrong wrong = Wrong::None, int lo = 0, int hi = -1) {
    if (hi < 0) hi = r.V();
    const double inv_t = 1.0 / static_cast<double>(r.sp.temperature);
    const auto may = [&](int v) { return wrong == Wrong::GrammarLast || r.ok(v); };
    int best = -1;
    for (int v = lo; v < hi; ++v) if (may(v) && (best < 0 || ahead(r, v, best, wrong))) best = v;
    if (best < 0) return {};
    const auto ratio = [&](int v) {
        return std::exp((static_cast<double>(r.logits[static_cast<size_t>(v)]) - static_cast<double>(r.logits[static_cast<size_t>(best)])) * inv_t);
    };
    const auto mass = [&](int v) { return static_cast<uint64_t>(std::floor(std::ldexp(ratio(v), 45) + 0.5)); };
    const auto by_min_p = [&](int v) { // p(v) >= min_p * p(best)
        const double gap = static_cast<double>(r.logits[static_cast<size_t>(best)]) - static_cast<double>(r.logits[static_cast<size_t>(v)]);
        return r.f.min_p <= 0.0f || gap * inv_t <= -std::log(static_cast<double>(r.f.min_p));
    };
    std::vector<int> left; // of top_k and min_p
    uint64_t total = 0, everything = 0;
    for (int v = lo; v < hi; ++v) {
        if (!may(v)) continue;
        int rank = 0;
        for (int u = lo; u < hi; ++u) rank += may(u) && ahead(r, u, v, wrong);
        everything += mass(v);
        if (r.f.top_k > 0 && rank >= r.f.top_k) continue;
        if (wrong != Wrong::MinPLast && !by_min_p(v)) continue;
        left.push_back(v);
        total += mass(v);
    }
    if (wrong == Wrong::NotRenormalised) total = everything;
    std::vector<int> out;
    for (int v : left) {
        uint64_t before = wrong == Wrong::BorderTokenOut ? mass(v) : 0u;
        for (int u : left) if (ahead(r, u, v, wrong)) before += mass(u);
        if ((below(before, static_cast<double>(r.f.top_p), total) || v == best) && r.ok(v) && by_min_p(v)) out.push_back(v);
    }
    return out;
}

double score_of(const Row& r, int v) {
    return std::fma(static_cast<double>(r.logits[static_cast<size_t>(v)]), 1.0 / static_cast<double>(r.sp.temperature),
                    Philox4x32::gumbel_f64(r.sp.seed, r.pos, static_cast<uint32_t>(v)));
}
FilteredDraw best_of(const Row& r, const std::vector<int>& tokens) {
    FilteredDraw out;
    for (int v : tokens) {
        const double s = score_of(r, v);
        if (out.token < 0 || s > out.score || (s == out.score && v < out.token)) out = {v, s, false};
    }
    return out;
}

FilteredDraw brute_force(const Row& r, Wrong wrong = Wrong::None, int sparks = 2) {
    std::vector<int> everybody;
    for (int v = 0; v < r.V(); ++v) everybody.push_back(v);
    std::vector<int> set = kept_tokens(r, wrong);
    if (wrong == Wrong::EachSparkItsOwnSet) {
        set.clear();
        for (int s = 0; s < sparks; ++s) {
            const auto cut = tp::split_blocks(r.V(), tp::kScaleBlock, s, sparks);
            const auto own = kept_tokens(r, Wrong::None, static_cast<int>(cut.first), static_cast<int>(cut.last));
            set.insert(set.end(), own.begin(), own.end());
        }
    }
    const FilteredDraw unfiltered = best_of(r, everybody);
    if (wrong == Wrong::BestIfRefused && std::find(set.begin(), set.end(), unfiltered.token) == set.end()) {
        std::sort(set.begin(), set.end(), [&](int a, int b) { return ahead(r, a, b, Wrong::None); });
        set.resize(std::min<size_t>(set.size(), 1u));
    }
    if (wrong == Wrong::ListIsEnough && r.ok(unfiltered.token)) {
        int rank = 0;
        for (int v = 0; v < r.V(); ++v) rank += r.ok(v) && ahead(r, v, unfiltered.token, Wrong::None);
        if (rank < 8) return unfiltered;
    }
    return best_of(r, set);
}

struct Stats { long rows = 0, by_list = 0, unfiltered_kept = 0; };

bool same(const FilteredDraw& a, const FilteredDraw& b) {
    return a.token == b.token && a.bad == b.bad && std::memcmp(&a.score, &b.score, sizeof(double)) == 0;
}

// draw_filtered(), and draw_filtered_short() must give the same bits.
FilteredDraw both_ways(const float* logits, int V, const uint32_t* mask, const TokenRace& race, const TokenFilter& f, const FilteredDraw& unfiltered,
                       std::vector<RankedToken>& kept, int* settled = nullptr) {
    int by_list = 0;
    const FilteredDraw quick = draw_filtered_short(logits, V, mask, race, f, unfiltered, kept, by_list);
    const FilteredDraw full  = draw_filtered(logits, V, mask, race, f, unfiltered, kept);
    REQUIRE(same(quick, full));
    if (settled) *settled += by_list;
    return full;
}

// The row as the engine will play it on `sparks` Sparks. Leaves the kept tokens in `kept`. `fault`: of the pass, not seen in the logits.
FilteredDraw play(const Row& r, int sparks, std::vector<RankedToken>& kept, Stats* stats = nullptr, bool fault = false) {
    const auto pass = grammar::sample_masked_token_exact(r.logits.data(), r.V(), r.pos, r.sp, nullptr, 0u, sparks);
    FilteredDraw unfiltered{pass.token_id, pass.score, fault || pass.faulted};
    if (!unfiltered.bad && !r.ok(unfiltered.token)) unfiltered = {};
    std::vector<RankedToken> top;
    for (int s = 0; s < sparks && !unfiltered.bad; ++s) { // a row with a fault has no order
        const auto cut = tp::split_blocks(r.V(), tp::kScaleBlock, s, sparks);
        std::vector<RankedToken> own;
        for (int64_t v = cut.first; v < cut.last; ++v) own.push_back({r.logits[static_cast<size_t>(v)], static_cast<int32_t>(v), 0u});
        const size_t n = std::min<size_t>(own.size(), 8u);
        std::partial_sort(own.begin(), own.begin() + static_cast<ptrdiff_t>(n), own.end(), ranks_ahead);
        own.resize(n);
        top.insert(top.end(), own.begin(), own.end());
    }
    std::sort(top.begin(), top.end(), ranks_ahead);
    top.resize(std::min<size_t>(top.size(), 8u));
    top.erase(std::remove_if(top.begin(), top.end(), [&](const RankedToken& t) { return !r.ok(t.id); }), top.end());

    FilteredDraw out = settle_from_top(top.data(), static_cast<int>(top.size()), /*all=*/r.V() <= 8, r.race(), r.f, unfiltered, kept);
    if (stats) { ++stats->rows; stats->by_list += out.token >= 0; }
    const FilteredDraw exact = both_ways(r.logits.data(), r.V(), r.mask.empty() ? nullptr : r.mask.data(), r.race(), r.f, unfiltered, kept);
    REQUIRE(out.bad == unfiltered.bad && (exact.bad || !unfiltered.bad));
    if (unfiltered.bad) return exact;
    if (stats) stats->unfiltered_kept += exact.token >= 0 && exact.token == unfiltered.token;
    REQUIRE(out.token < 0 || (out.token == exact.token && std::memcmp(&out.score, &exact.score, sizeof(double)) == 0));
    const FilteredDraw fresh = both_ways(r.logits.data(), r.V(), r.mask.empty() ? nullptr : r.mask.data(), r.race(), r.f, {}, kept);
    REQUIRE(fresh.token == exact.token && std::memcmp(&fresh.score, &exact.score, sizeof(double)) == 0);
    return exact;
}

template <class T, size_t N> T pick(std::mt19937_64& rng, const T (&of)[N]) { return of[rng() % N]; }

Row random_row(std::mt19937_64& rng) {
    Row r;
    const int V = pick(rng, {128, 160, 224, 256});
    std::normal_distribution<float> gauss;
    const float spread = pick(rng, {0.0f, 0.3f, 1.0f, 3.0f, 12.0f});
    const int kind = static_cast<int>(rng() % 4u);
    for (int v = 0; v < V; ++v) {
        float z = gauss(rng) * spread;
        if (kind == 1) z = std::round(z);                                        // many equal logits, zeros of both signs
        if (kind == 2) z = -std::log(1.0f + static_cast<float>(rng() % 1000u));  // long tail
        r.logits.push_back(z);
    }
    if (kind == 3) for (int i = 0; i < 6; ++i) r.logits[rng() % static_cast<size_t>(V)] = 4.0f + spread; // equal bests, on several Sparks
    if (rng() % 2u) r.logits[rng() % static_cast<size_t>(V)] += 6.0f;
    r.sp.seed = rng();
    r.pos = rng() % 1000000u;
    r.sp.temperature = pick(rng, {0.05f, 0.3f, 0.6f, 1.0f, 1.0f, 1.7f, 0.8f, 0x1p-20f, 1e7f, 3e38f});
    r.f.top_p = pick(rng, {1.0f, 0.95f, 0.95f, 0.9f, 0.5f, 0.05f, 0.99999994f, 1e-30f});
    r.f.top_k = pick(rng, {0, 0, 1, 2, 7, 8, 9, 40, 127, 128, 100000, -1});
    r.f.min_p = pick(rng, {0.0f, 0.0f, 0.0f, 0.05f, 0.5f, 1.0f, 1e-20f});
    if (rng() % 3u == 0u) {
        const int few = static_cast<int>(rng() % 3u);
        for (int w = 0; w < V / 32; ++w) r.mask.push_back(static_cast<uint32_t>(few == 0 ? rng() : few == 1 ? rng() & rng() & rng() & rng() : 0u));
        r.mask[rng() % r.mask.size()] |= 1u << (rng() % 32u);
    }
    return r;
}

void pointwise(int rows) {
    std::mt19937_64 rng(4041u);
    std::vector<RankedToken> kept;
    constexpr Wrong kWrong[] = {Wrong::BorderTokenOut, Wrong::NotRenormalised, Wrong::LargerIdFirst, Wrong::MinPLast,
                                Wrong::GrammarLast, Wrong::ListIsEnough, Wrong::EachSparkItsOwnSet, Wrong::BestIfRefused};
    const char* const names[] = {"token at the border left out", "top_p of the whole mass", "larger id first", "min_p after top_p",
                                 "grammar after the filters", "any of the eight best is taken", "each Spark filters alone",
                                 "best token if refused"};
    long caught[8] = {}, tied = 0, near = 0;
    Stats stats;
    for (int i = 0; i < rows; ++i) {
        const Row r = random_row(rng);
        const FilteredDraw want = brute_force(r);
        REQUIRE(want.token >= 0);
        for (int sparks = 1; sparks <= 4; ++sparks) {
            const FilteredDraw got = play(r, sparks, kept, sparks == 1 ? &stats : nullptr);
            REQUIRE(got.token == want.token && std::memcmp(&got.score, &want.score, sizeof(double)) == 0 && !got.bad);
        }
        const auto set = kept_tokens(r);
        std::sort(kept.begin(), kept.end(), [](const RankedToken& a, const RankedToken& b) { return a.id < b.id; });
        REQUIRE(kept.size() == set.size() && std::equal(set.begin(), set.end(), kept.begin(), [](int v, const RankedToken& t) { return v == t.id; }));
        for (int w = 0; w < 8; ++w) caught[w] += brute_force(r, kWrong[w]).token != want.token;

        // The same filters in plain floating point: min_p, then top_k with every token as good as the k-th, then top_p.
        const double inv_t = 1.0 / static_cast<double>(r.sp.temperature);
        std::vector<int> order;
        for (int v = 0; v < r.V(); ++v) if (r.ok(v)) order.push_back(v);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return ahead(r, a, b, Wrong::None); });
        const auto z = [&](int v) { return static_cast<double>(r.logits[static_cast<size_t>(v)]); };
        std::vector<double> p;
        double sum = 0.0;
        bool close = false; // to a border
        for (int v : order) {
            const double q = std::exp((z(v) - z(order[0])) * inv_t);
            const size_t n = p.size();
            close |= z(v) != z(order[0]) && std::fabs(q - static_cast<double>(r.f.min_p)) < 1e-12 * static_cast<double>(r.f.min_p);
            if (q < static_cast<double>(r.f.min_p)) break;
            if (r.f.top_k > 0 && n >= static_cast<size_t>(r.f.top_k) && z(v) < z(order[static_cast<size_t>(r.f.top_k) - 1u])) break;
            p.push_back(q);
            sum += q;
        }
        const bool tie_at_k = r.f.top_k > 0 && p.size() > static_cast<size_t>(r.f.top_k);
        size_t n = 0;
        double before = 0.0;
        for (; n < p.size(); ++n) {
            const double gap = before - static_cast<double>(r.f.top_p) * sum;
            if (r.f.top_p < 1.0f && n > 0) close |= std::fabs(gap) < 2e-9 * std::max(1.0, sum);
            if (r.f.top_p < 1.0f && gap >= 0.0) break;
            before += p[n];
        }
        if (tie_at_k) { ++tied; continue; }  // vLLM and transformers keep all of these, we keep exactly k
        if (close) { ++near; continue; }
        REQUIRE(n == set.size());
        std::sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(n));
        REQUIRE(std::equal(set.begin(), set.end(), order.begin()));
    }
    std::printf("pointwise: %d rows x 1 to 4 Sparks equal to the brute force; a merged list of 8 is enough in %.1f %%, unfiltered winner kept in %.1f %%\n",
                rows, 100.0 * static_cast<double>(stats.by_list) / static_cast<double>(stats.rows),
                100.0 * static_cast<double>(stats.unfiltered_kept) / static_cast<double>(stats.rows));
    std::printf("same set as the floating-point version, except %ld rows with equal logits at the top_k border and %ld with a border within rounding\n", tied, near);
    REQUIRE(tied + near < rows / 4);
    for (int w = 0; w < 8; ++w) {
        std::printf("  wrong on purpose, %-31s %5ld rows differ\n", names[w], caught[w]);
        REQUIRE(caught[w] > 0);
    }
}

// Chi-square of `draws` tokens at consecutive positions against the target, as a z value (Wilson-Hilferty). A token outside the
// set counts as a failure of its own.
struct Fit { double z; long outside; };
template <class Draw> Fit fit(Row r, long draws, Draw&& draw) {
    const auto set = kept_tokens(r);
    std::vector<double> p(r.logits.size(), 0.0);
    double sum = 0.0;
    for (int v : set) sum += p[static_cast<size_t>(v)] = std::exp(static_cast<double>(r.logits[static_cast<size_t>(v)]) / static_cast<double>(r.sp.temperature));
    std::vector<long> n(r.logits.size(), 0);
    for (long i = 0; i < draws; ++i) {
        r.pos = static_cast<uint64_t>(i);
        ++n[static_cast<size_t>(draw(r))];
    }
    double chi = 0.0, rest_p = 0.0, rest_n = 0.0;
    int cells = 0;
    long outside = 0;
    for (size_t v = 0; v < p.size(); ++v) {
        const double want = p[v] / sum * static_cast<double>(draws);
        if (want == 0.0) { outside += n[v]; continue; }
        if (want < 10.0) { rest_p += want; rest_n += static_cast<double>(n[v]); continue; }
        chi += (static_cast<double>(n[v]) - want) * (static_cast<double>(n[v]) - want) / want;
        ++cells;
    }
    if (rest_p >= 10.0) { chi += (rest_n - rest_p) * (rest_n - rest_p) / rest_p; ++cells; }
    const double k = std::max(1, cells - 1), c = 2.0 / (9.0 * k);
    return {(std::cbrt(chi / k) - (1.0 - c)) / std::sqrt(c), outside};
}

void distribution(long draws) {
    struct Case { const char* name; float t; TokenFilter f; bool mask; };
    const Case cases[] = {
        {"top_p 0.95", 1.0f, {0.95f, 0, 0.0f}, false},          {"top_p 0.9, T 0.6", 0.6f, {0.9f, 0, 0.0f}, false},
        {"top_k 20", 1.0f, {1.0f, 20, 0.0f}, false},            {"top_k 20, top_p 0.8", 1.0f, {0.8f, 20, 0.0f}, false},
        {"min_p 0.05, top_p 0.95", 1.3f, {0.95f, 0, 0.05f}, false}, {"top_p 0.9 with a grammar", 1.0f, {0.9f, 0, 0.0f}, true},
    };
    std::vector<RankedToken> scratch;
    std::printf("distribution: %ld draws a case, limit |z| < 4 (z is 0 +- 1 if the draws follow the target)\n", draws);
    for (const Case& c : cases) {
        std::mt19937_64 rng(77u);
        Row r;
        for (int v = 0; v < 128; ++v) r.logits.push_back(-1.1f * std::log(1.0f + static_cast<float>((v * 37) % 128)));
        r.sp.seed = 20261226u;
        r.sp.temperature = c.t;
        r.f = c.f;
        if (c.mask) r.mask = {0x5A5A5A5Au, 0xFFFF0000u, 0x0F0F0F0Fu, 0x33333333u};
        int sparks = 0;
        const Fit good = fit(r, draws, [&](const Row& row) { return play(row, 1 + sparks++ % 4, scratch).token; });
        const auto set = kept_tokens(r), set_out = kept_tokens(r, Wrong::BorderTokenOut), set_whole = kept_tokens(r, Wrong::NotRenormalised);
        std::vector<int> everybody;
        for (int v = 0; v < r.V(); ++v) if (r.ok(v)) everybody.push_back(v);
        const int best = *std::min_element(set.begin(), set.end(), [&](int a, int b) { return ahead(r, a, b, Wrong::None); });
        const Fit out    = fit(r, draws, [&](const Row& row) { return best_of(row, set_out).token; });
        const Fit whole  = fit(r, draws, [&](const Row& row) { return best_of(row, set_whole).token; });
        const Fit greedy = fit(r, draws, [&](const Row& row) {
            const int free = best_of(row, everybody).token;
            return std::find(set.begin(), set.end(), free) != set.end() ? free : best;
        });
        std::printf("  %-25s %3zu tokens kept: z %5.2f, %ld outside | border token out: z %6.1f | best if refused: z %6.1f | whole mass: z %6.1f, %ld outside\n",
                    c.name, set.size(), good.z, good.outside, out.z, greedy.z, whole.z, whole.outside);
        REQUIRE(std::fabs(good.z) < 4.0 && good.outside == 0);
        REQUIRE(greedy.z > 8.0);
        if (c.f.top_p < 1.0f) REQUIRE(out.z > 8.0);
        if (c.f.top_p < 1.0f && (c.f.top_k > 0 || c.f.min_p > 0.0f)) REQUIRE(whole.outside > 0);
    }
}

// A full vocabulary with made-up logits: equal for 1 to 4 Sparks, and the time of the exact way on one CPU core.
void full_vocabulary() {
    std::mt19937_64 rng(9u);
    std::vector<RankedToken> scratch;
    std::normal_distribution<float> gauss;
    const TokenFilter filters[] = {{0.95f, 0, 0.0f}, {1.0f, 40, 0.0f}, {0.95f, 40, 0.0f}, {1.0f, 0, 0.05f}, {0.999999f, 0, 0.0f}, {1.0f, 50000, 0.0f}};
    for (const TokenFilter& f : filters) {
        double ms = 0.0, worst = 0.0, ms_short = 0.0;
        int n = 0, settled = 0;
        for (int i = 0; i < 6; ++i) {
            Row r;
            r.logits.resize(kVocabSize);
            for (float& z : r.logits) z = gauss(rng) * 2.5f;
            for (int k = 0; k < 200; ++k) r.logits[rng() % kVocabSize] = 20.0f - 2.0f * std::log(1.0f + static_cast<float>(k)) + gauss(rng);
            r.sp.seed = rng();
            r.pos = rng() % 100000u;
            r.sp.temperature = i % 2 ? 1.0f : 0.6f;
            r.f = f;
            FilteredDraw first;
            for (int sparks = 1; sparks <= 4; ++sparks) {
                const FilteredDraw got = play(r, sparks, scratch);
                if (sparks == 1) first = got;
                REQUIRE(got.token == first.token && got.score == first.score);
            }
            const auto any = ds41::grammar::sample_masked_token_exact(r.logits.data(), kVocabSize, r.pos,
                ds41::SampleParams{r.sp.seed, r.sp.temperature, 1.0f, 0}, nullptr, ds41::grammar::vocab_words(kVocabSize));
            const FilteredDraw drawn{any.token_id, any.score, false}; // by the GPU
            const auto t0 = std::chrono::steady_clock::now();
            const FilteredDraw timed = draw_filtered(r.logits.data(), kVocabSize, nullptr, r.race(), f, drawn, scratch);
            const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            REQUIRE(timed.token == first.token);
            const auto t1 = std::chrono::steady_clock::now();
            const FilteredDraw quick = draw_filtered_short(r.logits.data(), kVocabSize, nullptr, r.race(), f, drawn, scratch, settled);
            ms_short += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            REQUIRE(same(quick, timed));
            ms += t;
            worst = std::max(worst, t);
            ++n;
        }
        std::printf("full vocabulary, top_p %g top_k %d min_p %g: %.2f ms a row, worst %.2f; short list first %.3f ms, it settled %d of %d\n", static_cast<double>(f.top_p), f.top_k,
                    static_cast<double>(f.min_p), ms / n, worst, ms_short / n, settled, n);
    }
}

void edges() {
    std::vector<RankedToken> scratch;
    Row r;
    // The worked example of renormalisation: 0.75, 0.15, 0.10 with top_k 2 and top_p 0.8. Of 0.90 the first token has 0.833, so
    // it stays alone. Measured on the whole mass the second one would stay too.
    r.logits.assign(128, -100.0f);
    r.logits[5] = std::log(0.75f); r.logits[70] = std::log(0.15f); r.logits[100] = std::log(0.10f);
    r.sp = {1u, 1.0f, 1.0f, 0};
    r.f = {0.8f, 2, 0.0f};
    REQUIRE(kept_tokens(r) == std::vector<int>{5});
    REQUIRE((kept_tokens(r, Wrong::NotRenormalised) == std::vector<int>{5, 70}));
    // The masses are whole numbers, 2^45 for the best token. One of e^-33 counts as nothing, so the first of two equal tokens has
    // all of the half that top_p 0.5 asks for. Sums in floating point may keep the second one.
    r.logits.assign(128, -100.0f);
    r.logits[0] = 0.0f; r.logits[1] = 0.0f; r.logits[2] = -33.0f;
    r.f = {0.5f, 3, 0.0f};
    r.sp.seed = 3u;
    r.pos = 0u;
    for (int sparks = 1; sparks <= 4; ++sparks) REQUIRE(play(r, sparks, scratch).token == 0);
    r.f = {0.500001f, 3, 0.0f};
    REQUIRE(kept_tokens(r).size() == 2u);
    r.logits.assign(128, -100.0f);
    r.logits[5] = std::log(0.75f); r.logits[70] = std::log(0.15f); r.logits[100] = std::log(0.10f);
    // top_k 1 is the greedy token at every seed, also among equal bests: the smallest id.
    r.logits[6] = r.logits[5];
    r.f = {1.0f, 1, 0.0f};
    for (uint64_t s = 0; s < 200; ++s) { r.sp.seed = s; REQUIRE(play(r, 1 + static_cast<int>(s % 4u), scratch).token == 5); }
    // min_p 1 keeps all equal bests, -0 and +0 are equal.
    r.f = {1.0f, 0, 1.0f};
    REQUIRE((kept_tokens(r) == std::vector<int>{5, 6}));
    r.logits.assign(128, -1.0f);
    r.logits[3] = -0.0f; r.logits[90] = 0.0f;
    r.f = {1.0f, 1, 0.0f};
    for (uint64_t s = 0; s < 50; ++s) { r.sp.seed = s; REQUIRE(play(r, 3, scratch).token == 3); }
    // At admission even an unfiltered row gets the same floor. Compare a nonzero tie with
    // the noise alone, before and after the CPU redraw. Seed 3 at position 1 picks token 1.
    constexpr float floor = 0x1p-20f;
    for (float t : {std::numeric_limits<float>::denorm_min(), 0x1p-110f, std::nextafter(floor, 0.0f), floor,
                    std::nextafter(floor, 1.0f), 0.01f, 1.0f}) {
        for (float min_p : {0.0f, 1.0f}) {
            SampleParams sp{3u, t, 1.0f, 0, min_p};
            const auto filter = take_filter(sp, kVocabSize);
            REQUIRE(filter.on() == (min_p > 0) && sp.temperature == std::max(t, floor));
            if (t > floor) continue;
            const float row[] = {1, 1, 0};
            const uint32_t mask = 3u;
            for (uint64_t seed = 0; seed < 64; ++seed) {
                sp.seed = seed;
                const int winner = Philox4x32::gumbel_f64(seed, 1, 1) > Philox4x32::gumbel_f64(seed, 1, 0);
                REQUIRE(seed != 3 || winner == 1);
                REQUIRE(sample_token_exact(row, 3, 1, sp) == winner);
                REQUIRE(grammar::sample_masked_token_exact(row, 3, 1, sp, &mask, 1).token_id == winner);
                REQUIRE(both_ways(row, 3, nullptr, {seed, 1, 1.0 / sp.temperature}, filter, {}, scratch).token == winner);
            }
        }
    }
    SampleParams greedy{3u, 0.0f, 0.5f, 2, 1.0f};
    REQUIRE(!take_filter(greedy, kVocabSize).on() && greedy.temperature == 0.0f);
    // No token allowed is no fault. A logit that is not finite is one, also if the grammar refuses its token, and so is a fault
    // of the pass.
    r.mask.assign(4, 0u);
    FilteredDraw none = both_ways(r.logits.data(), 128, r.mask.data(), r.race(), r.f, {}, scratch);
    REQUIRE(none.token == -1 && !none.bad);
    r.mask[0] = 1u;
    r.logits[40] = std::nanf("");
    none = both_ways(r.logits.data(), 128, r.mask.data(), r.race(), r.f, {}, scratch);
    REQUIRE(none.token == -1 && none.bad);

    // A fault of the pass ends the row on both ways, also with sound logits, a grammar that refuses the token, or a list that
    // does not show the logit.
    r.mask.assign(4, 1u);
    REQUIRE(play(r, 2, scratch).bad);
    r.logits[40] = -1.0f;
    REQUIRE(!play(r, 2, scratch).bad && play(r, 2, scratch, nullptr, /*fault=*/true).bad);
    r.mask.clear();
    REQUIRE(play(r, 4, scratch, nullptr, /*fault=*/true).bad);

    // 256 equal bests and one token of mass 1 behind them: 2^53 + 1 in all. top_p 0.5 keeps the 129th, whose 2^52 ahead are less
    // than half of it. A border in FP64 loses the last 1.
    Row big;
    big.logits.assign(kVocabSize, -100.0f);
    std::fill_n(big.logits.begin(), 256, 0.0f);
    big.logits[256] = -31.0f;
    big.sp = {147u, 1.0f, 1.0f, 0};
    big.f = {0.5f, 0, 0.0f};
    for (int sparks = 1; sparks <= 4; ++sparks) {
        REQUIRE(play(big, sparks, scratch).token == 128);
        REQUIRE(scratch.size() == 129u);
    }
    // min_p 1 keeps equal logits only, however close the next one is and however high the temperature.
    Row close;
    close.logits.assign(128, -50.0f);
    close.logits[0] = 0.0f;
    close.logits[1] = -1e-20f;
    close.sp = {3u, 1.0f, 1.0f, 0};
    close.f = {1.0f, 0, 1.0f};
    REQUIRE(play(close, 2, scratch).token == 0 && scratch.size() == 1u);
    close.sp.temperature = 3e38f;
    REQUIRE(play(close, 2, scratch).token == 0 && scratch.size() == 1u);
    // At the border of min_p the product with 1 / T decides, as in the race: here it is ln(0.5) exactly, and the token stays.
    close.logits[0] = 0x1.ecdc80p-2f;
    close.logits[1] = 0x1.ceb8bap-28f;
    close.sp.temperature = 0x1.638638p-1f;
    close.f = {1.0f, 0, 0.5f};
    REQUIRE((kept_tokens(close) == std::vector<int>{0, 1}));
    REQUIRE(play(close, 2, scratch).token == 1 && scratch.size() == 2u);
    close.logits[0] = 0x1.63c922p-2f; // and here a division by T would lose it
    close.logits[1] = 0x1.3e5f3cp-28f;
    close.sp.temperature = 0x1.00a526p-1f;
    REQUIRE((kept_tokens(close) == std::vector<int>{0, 1}));
    (void)play(close, 2, scratch);
    REQUIRE(scratch.size() == 2u);
    REQUIRE(TokenFilter{1e-30f, 0, 0.0f}.border(0u) == 0u && TokenFilter{1e-30f, 0, 0.0f}.border(5u) == 1u);
    // Both races add with one rounding: with and without a filter the same token.
    const float pair[3] = {1.5f, 1.5f, -1.0f};
    // It is the one of the GPU, which also rounds once: two roundings would make the scores equal and give token 0.
    REQUIRE(sample_token_exact(pair, 3, 0u, {16u, 1e-15f, 1.0f, 0}) == 1 && sample_token_exact(pair, 3, 0u, {16u, 1e-15f, 1.0f, 2}) == 1);
    // A list says nothing about a token it does not have, nor when the mass it knows is too small.
    const RankedToken top[2] = {{0.0f, 10, 0u}, {-0.1f, 11, 0u}};
    const TokenRace race{1u, 1u, 1.0};
    REQUIRE(settle_from_top(top, 2, false, race, {0.95f, 0, 0.0f}, {99, 1.0, false}, scratch).token == -1);
    REQUIRE(settle_from_top(top, 2, false, race, {0.5f, 0, 0.0f}, {11, 1.0, false}, scratch).token == -1); // 1 / 1.905 of the known mass
    REQUIRE(settle_from_top(top, 2, false, race, {0.6f, 0, 0.0f}, {11, 1.0, false}, scratch).token == 11);
    REQUIRE(settle_from_top(top, 0, false, race, {0.95f, 0, 0.0f}, {10, 1.0, false}, scratch).token == -1);
    // The k best tokens are all there is with top_k = k, wherever the unfiltered winner stands. A fault stays a fault.
    REQUIRE(settle_from_top(top, 2, false, race, {1.0f, 2, 0.0f}, {99, 1.0, false}, scratch).token >= 10);
    REQUIRE(settle_from_top(top, 2, false, race, {1.0f, 2, 0.0f}, {10, 1.0, true}, scratch).bad);
    std::puts("edges: ok");
}

// The list against a sort, and both ways of the filter, on rows that are hard for a run in blocks: every size, everything equal, zeros of both
// signs, neighbouring floats, rows that rise or fall, the best tokens at the ends of blocks, the largest and smallest floats, few or no allowed tokens, and
// a logit that is not finite at any place, also one that is refused.
void short_list(int rows) {
    std::mt19937_64 rng(1228u);
    std::vector<RankedToken> kept, want;
    long settled = 0, drawn = 0, faults = 0, empty = 0, single = 0, partial = 0;
    for (int i = 0; i < rows; ++i) {
        const int V = i % 50 == 0 ? kVocabSize : 1 + static_cast<int>(rng() % 400u), kind = static_cast<int>(rng() % 10u);
        std::vector<float> l(static_cast<size_t>(V));
        std::normal_distribution<float> gauss;
        for (int v = 0; v < V; ++v) {
            float& z = l[static_cast<size_t>(v)];
            const float x = static_cast<float>(v);
            z = kind == 0 ? 1.5f : kind == 1 ? (rng() % 2u ? 0.0f : -0.0f) : kind == 2 ? x * 0.01f : kind == 3 ? -x * 0.01f
              : kind == 4 ? (v % 64 == 0 || v % 64 == 63 ? 8.0f + 0.5f * static_cast<float>(rng() % 3u) : gauss(rng))
              : kind == 5 ? pick(rng, {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(), 0.0f, -0.0f,
                                       std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(), 1.0f, -1.0f})
              : kind == 9 ? 9.0f + 0x1p-20f * static_cast<float>(rng() % 40u) // neighbouring floats
              : kind == 6 ? std::round(gauss(rng) * 3.0f) : kind == 7 ? -20.0f - gauss(rng) : gauss(rng) * 2.5f;
            if (kind == 7 && rng() % 997u == 0u) z = 15.0f;
        }
        std::vector<uint32_t> mask;
        const int grammar = static_cast<int>(rng() % 6u); // none, none, half, few, one, nothing allowed
        if (grammar > 1) {
            mask.assign(static_cast<size_t>((V + 31) / 32), 0u);
            const auto allow = [&](size_t v) { mask[v >> 5] |= 1u << (v & 31u); };
            if (grammar == 2) for (size_t v = 0; v < l.size(); ++v) if (rng() % 2u) allow(v);
            if (grammar == 3) for (size_t n = 1u + rng() % 12u; n > 0u; --n) allow(rng() % l.size());
            if (grammar == 4) allow(rng() % l.size());
        }
        const uint32_t* allowed = mask.empty() ? nullptr : mask.data();
        want.clear();
        for (int v = 0; v < V; ++v) if (!allowed || ((mask[static_cast<size_t>(v >> 5)] >> (v & 31)) & 1u)) want.push_back({l[static_cast<size_t>(v)], v, 0u});
        const size_t n = std::min<size_t>(want.size(), 8u);
        std::partial_sort(want.begin(), want.begin() + static_cast<ptrdiff_t>(n), want.end(), ranks_ahead);
        const ShortList list = ShortList::of(l.data(), V, allowed);
        REQUIRE(!list.bad && list.n == static_cast<int>(n));
        for (size_t k = 0; k < n; ++k) REQUIRE(list.top[k].id == want[k].id && std::memcmp(&list.top[k].logit, &want[k].logit, sizeof(float)) == 0);
        empty += want.empty();
        single += want.size() == 1u;
        partial += want.size() == 8u;

        SampleParams sp{rng(), pick(rng, {0x1p-20f, 0.1f, 0.7f, 1.0f, 1.6f, 1e7f}), 1.0f, 0, 0.0f};
        const uint64_t pos = rng() % 100000u;
        const TokenRace race{sp.seed, pos, 1.0 / static_cast<double>(sp.temperature)};
        const auto pass = grammar::sample_masked_token_exact(l.data(), V, pos, sp, nullptr, 0u);
        const TokenFilter filters[] = {{0.95f, 0, 0.0f}, {1.0f, 1, 0.0f}, {1.0f, 8, 0.0f}, {1.0f, 9, 0.0f}, {1.0f, 0, 1.0f}, {0.9f, 0, 0.05f}, {0.7f, 40, 0.0f},
                                       {1e-30f, 0, 0.0f}, {0.99999994f, 7, 1e-30f}};
        for (const TokenFilter& f : filters) for (const FilteredDraw& u : {FilteredDraw{pass.token_id, pass.score, false}, FilteredDraw{}}) {
            int by_list = 0;
            const FilteredDraw d = both_ways(l.data(), V, allowed, race, f, u, kept, &by_list);
            const bool refused = allowed && !grammar::bit_allowed(allowed, static_cast<uint32_t>(mask.size()), u.token);
            REQUIRE(!d.bad && (d.token < 0) == want.empty() && !(refused && by_list)); // a refused token goes the full way at once
            settled += by_list;
            drawn += !refused;
        }
        // Not finite, anywhere.
        l[rng() % l.size()] = pick(rng, {std::nanf(""), -std::nanf(""), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()});
        REQUIRE(ShortList::of(l.data(), V, allowed).bad);
        REQUIRE(both_ways(l.data(), V, allowed, race, filters[rng() % std::size(filters)], {pass.token_id, pass.score, false}, kept).bad);
        ++faults;
    }
    REQUIRE(empty > 10 && single > 10 && partial > 10 && settled > drawn / 4 && settled < drawn);
    std::printf("short list: %d rows equal to a sort, the same bits as the full filter, %ld draws of an allowed token (%ld settled by the list), %ld rows with a fault seen, "
                "%ld with one allowed token, %ld with none\n", rows, drawn, settled, faults, single, empty);
}

// Every draft is right, so all rows go to rank 0. Count from filling the pass to the last draw.
// The grammar itself and the forward pass are outside the count.
void memory(int kPaths, int kEach) {
    using Sample = runtime::TokenSampleOutput;
    constexpr int V = kVocabSize;
    const int kRows = kPaths * kEach;
    std::vector<float> logits(static_cast<size_t>(grammar::kMaxMaskedRows) * V);
    std::mt19937_64 rng(3u);
    for (auto& l : logits) l = static_cast<float>(rng() % 4096u) * 0.004f;
    for (int i = 0; i < grammar::kMaxMaskedRows; ++i) logits[static_cast<size_t>(i) * V + 777u] = 40.0f; // drawn in every row
    const ds41_grammar_hooks_t hooks{&logits, [](void*, const int32_t*, size_t n, uint32_t words, uint32_t* masks, uint8_t* active) -> int32_t {
        std::fill_n(masks, (n + 1u) * words, 0xAAAAAAAAu);
        std::fill_n(active, n + 1u, uint8_t{1});
        return 0;
    }, [](void*, const int32_t*, size_t) -> int32_t { return 0; }, [](void*) {}};
    grammar::GrammarController controller;
    REQUIRE(controller.install(&hooks));
    const TokenFilter f{0.9f, 0, 0.0f};
    std::vector<Sample> rows(kRows);
    for (auto& r : rows) r.token_id = 777;
    for (const bool quick : {false, true}) for (const int reserved : {kRows, 0}) {
        ds41_engine_t engine;
        engine.cfg.world_size = 4;
        engine.cfg.max_slots = kPaths;
        auto& d = engine.decode_scratch;
        if (reserved) d.reserve_for(engine);
        d.filter_redraw.short_list = quick;
        for (auto& r : rows) r.token_id = 777;
        g_allocations = 0;
        for (int i = 0; i < kRows; ++i) {
            d.v_tokens.push_back(i % kEach == 0 ? 123 : 777);
            d.v_positions.push_back(100 + i % kEach);
            d.v_slots.push_back(i / kEach);
            d.v_sps.push_back({5u, 1.0f, 1.0f, 0});
            d.test_rows.push_back({5u, i, i / kEach, 100 + i % kEach, 1.0f});
            d.test_want.push_back(rows.data() + i);
        }
        for (int p = 0; p < kPaths; ++p) {
            const int off = p * kEach;
            d.filter_paths.push_back({static_cast<uint64_t>(p), &controller, &f, rows.data() + off,
                                     d.v_tokens.data() + off + 1, kEach, {5u, off, p, 100, 1.0f}, 0, false});
        }
        int gathered = 0;
        REQUIRE(d.filter_redraw.run(d.filter_paths, V, [&](const grammar::MaskedRow*, int) { return logits.data(); },
                                    [](const grammar::MaskedRow&) { return token_list::View{}; }, &gathered));
        REQUIRE(d.filter_redraw.settled == (quick ? kRows : 0));
        REQUIRE(gathered == kRows && std::all_of(rows.begin(), rows.end(), [](const Sample& r) { return r.token_id == 777; }));
        // A second pass with schemas alone. Each refuses the first token.
        for (auto path : d.filter_paths) {
            path.checked = 0;
            path.num_rows = kEach;
            path.rows[0].token_id = 778;
            d.grammar_paths.push_back(path);
        }
        int drawn = 0;
        REQUIRE(d.grammar_redraw.run(d.grammar_paths, grammar::vocab_words(V), [](const auto*, int n, const auto*, Sample* out) {
            for (int i = 0; i < n; ++i) out[i].token_id = 777;
            return true;
        }, &drawn));
        const long taken = g_allocations;
        REQUIRE(drawn == kPaths && std::all_of(rows.begin(), rows.end(), [](const Sample& r) { return r.token_id == 777; }));
        REQUIRE(reserved ? taken == 0 : taken > 0);
    }
    std::printf("memory: pass vectors and checks of %d rows take none after reserve()\n", kRows);
}
} // namespace

int main() {
    edges();
    pointwise(4000);
    distribution(200000);
    full_vocabulary();
    short_list(6000);
    memory(6, 16);
    memory(16, 9);
    std::puts("test_token_filter_host: PASS");
}
