// tests/test_token_list_host.cpp - what the lists of the pass settle (DS41_FILTER_PASS_LIST, ds41_token_list.hpp).
//
// Plays a row for one to four Sparks. Each leaves the list that the GPU kernel would leave (token_list_model.hpp), with bounds
// that are exact or loose. Then, for every filter, with and without a grammar:
//   1. what the lists settle has the token, the score bits and the fault of draw_filtered() on all logits;
//   2. every token ahead of the winner is listed, in order and without a hole;
//   3. lists that may lack such a token settle nothing: not ok, full before the winner, winner missing or with another score,
//      a faulted row.
// tests/test_checked_tokens_host.cpp runs the engine's own code with such lists.
#include "ds41_sampler.hpp"
#include "ds41_grammar_mask.hpp"
#include "ds41_tp_layout.hpp"
#include "token_list_model.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
using namespace ds41;
using token_list::List;
using token_list::View;
#define REQUIRE(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

struct Case {
    std::vector<float> logits;
    TokenRace    race{};
    FilteredDraw winner;
    std::vector<List> lists;
    int ranks = 1;
    View view() const { return {lists.data(), 1, ranks}; }
};

Case make_case(std::mt19937_64& rng, int V, int kind, float temperature, double loose, bool poor, uint64_t seed, uint64_t pos) {
    Case c;
    c.ranks = 1 + static_cast<int>(rng() % 4u);
    c.logits.resize(static_cast<size_t>(V));
    std::normal_distribution<float> gauss;
    for (int v = 0; v < V; ++v) {
        float& z = c.logits[static_cast<size_t>(v)];
        z = kind == 0 ? gauss(rng) * 2.5f : kind == 1 ? std::round(gauss(rng) * 3.0f) : kind == 2 ? 1.5f
          : kind == 3 ? -20.0f - gauss(rng) : kind == 4 ? 9.0f + 0x1p-20f * static_cast<float>(rng() % 40u) // neighbouring floats
          : kind == 5 ? (rng() % 2u ? 0.0f : -0.0f) : gauss(rng) * 2.0f + (rng() % 700u == 0u ? 12.0f : 0.0f); // like a model: few stand out
        if (kind == 3 && rng() % 997u == 0u) z = 15.0f;
    }
    const SampleParams sp{seed, temperature, 1.0f, 0, 0.0f};
    c.race = {seed, pos, 1.0 / static_cast<double>(temperature)};
    const auto pass = grammar::sample_masked_token_exact(c.logits.data(), V, pos, sp, nullptr, 0u);
    c.winner = {pass.token_id, pass.score, false};
    for (int r = 0; r < c.ranks; ++r) {
        const auto cut = V == kVocabSize ? tp::vocab_range(r, c.ranks) : tp::split_blocks(V, 1, r, c.ranks);
        c.lists.push_back(token_list_model::make(c.logits.data(), static_cast<int>(cut.first), static_cast<int>(cut.first + cut.size()), c.race, c.winner, loose, poor));
    }
    // The GPU has another logarithm: for the CPU the last digits of its score may differ.
    c.winner.score *= 1.0 + 1e-15 * static_cast<double>(static_cast<int>(rng() % 5u) - 2);
    return c;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
bool same(const FilteredDraw& a, const FilteredDraw& b) {
    return a.token == b.token && a.bad == b.bad && same_bits(a.score, b.score);
}

const TokenFilter kFilters[] = {{0.95f, 0, 0.0f}, {0.9f, 0, 0.0f}, {0.5f, 0, 0.0f}, {1e-30f, 0, 0.0f}, {1.0f, 2, 0.0f}, {1.0f, 8, 0.0f}, {1.0f, 40, 0.0f},
                                {1.0f, 0, 0.05f}, {1.0f, 0, 1.0f}, {0.9f, 20, 0.0f}, {0.7f, 40, 0.02f}, {0.99999994f, 0, 0.3f}, {0.999f, 0, 1e-30f}};

void equal_draws(int rows) {
    std::mt19937_64 rng(20261228u);
    std::vector<RankedToken> kept, room;
    long settled = 0, open = 0, thrown_out = 0, usable = 0, masked = 0, like_model = 0, like_model_usable = 0;
    for (int i = 0; i < rows; ++i) {
        const int V = i % 60 == 0 ? kVocabSize : 1 + static_cast<int>(rng() % 3000u);
        const float temps[] = {0x1p-20f, 0.1f, 0.7f, 1.0f, 1.6f, 100.0f};
        const int kind = std::min(6, static_cast<int>(rng() % 12u));
        const float temperature = temps[rng() % std::size(temps)];
        const Case c = make_case(rng, V, kind, temperature, (rng() % 3u) * 0.05, rng() % 3u == 0u, rng(), rng() % 100000u);
        std::vector<uint32_t> mask(static_cast<size_t>((V + 31) / 32), 0u);
        const int grammar = static_cast<int>(rng() % 4u); // none, half, few, nothing allowed
        for (int v = 0; v < V; ++v) if (grammar == 1 ? rng() % 2u == 0u : grammar == 2 && rng() % 50u == 0u) mask[static_cast<size_t>(v >> 5)] |= 1u << (v & 31);
        const uint32_t* allowed = grammar == 0 ? nullptr : mask.data();
        const auto may = [&](int v) { return allowed == nullptr || ((mask[static_cast<size_t>(v >> 5)] >> (v & 31)) & 1u) != 0u; };

        const token_list::Merged m(c.view(), allowed, c.race, c.winner);
        usable += m.n > 0;
        if (kind == 6 && temperature > 0.5f && temperature <= 1.0f && V > 1000 && grammar == 0) {
            ++like_model;
            like_model_usable += m.n > 0;
        }
        if (m.n > 0) {
            std::vector<RankedToken> want;
            const RankedToken w{c.logits[static_cast<size_t>(c.winner.token)], c.winner.token, 0u};
            for (int v = 0; v < V; ++v) {
                const RankedToken t{c.logits[static_cast<size_t>(v)], v, 0u};
                if (may(v) && !ranks_ahead(w, t)) want.push_back(t);
            }
            std::sort(want.begin(), want.end(), ranks_ahead);
            REQUIRE(m.sure == static_cast<int>(want.size()) && m.sure <= m.n);
            for (int k = 0; k < m.sure; ++k)
                REQUIRE(m.top[k].id == want[static_cast<size_t>(k)].id && std::memcmp(&m.top[k].logit, &want[static_cast<size_t>(k)].logit, sizeof(float)) == 0);
        }
        for (const TokenFilter& f : kFilters) {
            const FilteredDraw full = draw_filtered(c.logits.data(), V, allowed, c.race, f, c.winner, kept);
            const FilteredDraw quick = token_list::settle(c.view(), allowed, c.race, f, c.winner, room);
            if (quick.token < 0) { ++open; continue; }
            REQUIRE(same(quick, full));
            ++settled;
            thrown_out += quick.token != c.winner.token;
            masked     += allowed != nullptr;
        }
    }
    std::printf("[PASS] %d rows: %ld draws from the lists with the bits of the full filter (%ld of them not the winner of the pass, %ld with a grammar), %ld left to it, %ld rows with usable lists; of %ld like those of a model %ld\n",
                rows, settled, thrown_out, masked, open, usable, like_model, like_model_usable);
    REQUIRE(settled > rows && thrown_out > rows / 10 && masked > rows / 10 && open > rows && usable > rows / 5 && like_model > 100 && like_model_usable > like_model * 3 / 4);
}

void refused_lists() {
    std::mt19937_64 rng(5u);
    std::vector<RankedToken> room;
    int full_lists = 0, checked = 0;
    for (int i = 0; i < 400; ++i) {
        const Case c = make_case(rng, 2000, 6, 1.0f, 0.02, false, rng(), rng() % 100000u);
        if (token_list::Merged(c.view(), nullptr, c.race, c.winner).n == 0) continue;
        ++checked;
        const auto refuses = [&](const Case& bad) { REQUIRE(token_list::Merged(bad.view(), nullptr, bad.race, bad.winner).n == 0); };
        const size_t r = rng() % static_cast<size_t>(c.ranks);
        Case bad = c;
        bad.lists[r].ok = 0;
        refuses(bad);
        bad = c;
        bad.lists[r].n = token_list::kSize + 1;
        refuses(bad);
        bad = c;
        for (List& l : bad.lists) for (int k = 0; k < l.n; ++k) if (l.id[k] == c.winner.token) l.id[k] = c.winner.token == 0 ? 1 : 0;
        refuses(bad);
        bad = c;
        for (List& l : bad.lists) for (int k = 0; k < l.n; ++k) if (l.id[k] == c.winner.token) l.logit[k] += 1e-3f;
        refuses(bad);
        bad = c; // a full list with a hole just ahead of the winner: this Spark may hold more such tokens
        List& l = bad.lists[r];
        const float w = c.logits[static_cast<size_t>(c.winner.token)];
        const bool winner_here = [&] { for (int k = 0; k < l.n; ++k) if (l.id[k] == c.winner.token) return true; return false; }();
        if (!winner_here) {
            for (int k = 0; k < token_list::kSize; ++k) { l.logit[k] = std::nextafter(w, 100.0f) + static_cast<float>(token_list::kSize - k); l.id[k] = 10000 + k; }
            l.n = token_list::kSize;
            refuses(bad);
            ++full_lists;
        }
        bad = c;
        bad.winner.bad = true;
        refuses(bad);
        bad = c;
        bad.winner.score = numeric_guard::fault_score();
        refuses(bad);
        bad = c;
        bad.winner.token = -1;
        refuses(bad);
        REQUIRE(token_list::settle(View{}, nullptr, c.race, kFilters[0], c.winner, room).token < 0); // no lists at all
        // A logit that is not a number: the pass reports it, and the list of that Spark is not ok.
        bad = c;
        bad.logits[7] = std::nanf("");
        REQUIRE(token_list_model::make(bad.logits.data(), 0, 2000, c.race, c.winner).ok == 0);
    }
    REQUIRE(checked > 200 && full_lists > 50);
    std::printf("[PASS] %d rows with nine kinds of lists that must settle nothing (%d of them full before the winner)\n", checked, full_lists);
}

struct Sample {
    int32_t token_id = 0;
    double  best_score = 0.0;
    bool faulted() const { return numeric_guard::score_faulted(best_score); }
};

// FilteredRedraw::run() on drafts, where some rows are settled by the lists and others wait for all logits: each row gets what it
// gets one token at a time, no row behind the last token that counts is touched, and no settled row is asked for.
void paths(int rounds) {
    std::mt19937_64 rng(77u);
    const grammar::GrammarController none;
    std::vector<RankedToken> kept;
    long mixed = 0, asked = 0, from_lists = 0, changed = 0;
    for (int round = 0; round < rounds; ++round) {
        const TokenFilter f = kFilters[rng() % std::size(kFilters)];
        const uint64_t seed = rng();
        std::vector<Case> cases; // one per row of the pass
        std::vector<Sample> samples;
        std::vector<int32_t> drafts;
        std::vector<int> first, length;
        for (int p = 1 + static_cast<int>(rng() % 4u); p > 0; --p) {
            first.push_back(static_cast<int>(cases.size()));
            length.push_back(1 + static_cast<int>(rng() % 6u));
            for (int j = 0; j < length.back(); ++j) {
                Case& c = cases.emplace_back(make_case(rng, 300, 6, 1.0f, 0.05, rng() % 2u == 0u, seed, static_cast<uint64_t>(j)));
                if (rng() % 3u == 0u) c.lists[0].ok = 0;
                samples.push_back({c.winner.token, c.winner.score});
                // The next row counts if the filter keeps the token of the pass, or if it does not.
                drafts.push_back(rng() % 2u ? c.winner.token : draw_filtered(c.logits.data(), 300, nullptr, c.race, f, c.winner, kept).token);
            }
        }
        std::vector<grammar::SampledPath<Sample>> todo;
        for (size_t p = 0; p < first.size(); ++p)
            todo.push_back({p, &none, &f, samples.data() + first[p], drafts.data() + first[p], length[p], {seed, first[p], static_cast<int32_t>(p), 0, 1.0f}, 0, false});
        const auto own = [&](const grammar::MaskedRow& r) -> const Case& { return cases[static_cast<size_t>(r.batch_row)]; };
        const std::vector<Sample> pass = samples;
        std::vector<float> logits;
        int calls = 0;
        grammar::FilteredRedraw<Sample> redraw;
        redraw.short_list = round % 2 == 0;
        std::vector<RankedToken> room;
        REQUIRE(redraw.run(todo, 300, [&](const grammar::MaskedRow* rows, int n) {
            ++calls;
            logits.clear();
            for (int i = 0; i < n; ++i) {
                const Case& c = own(rows[i]);
                REQUIRE(token_list::settle(c.view(), nullptr, c.race, f, c.winner, room).token < 0);
                logits.insert(logits.end(), c.logits.begin(), c.logits.end());
                ++asked;
            }
            return logits.data();
        }, [&](const grammar::MaskedRow& r) { return own(r).view(); }));
        from_lists += redraw.from_pass;
        mixed += calls > 0 && redraw.from_pass > 0;
        for (size_t p = 0; p < first.size(); ++p) {
            bool counts = true;
            for (int j = 0; j < length[p]; ++j) {
                const auto i = static_cast<size_t>(first[p] + j);
                if (!counts) { REQUIRE(samples[i].token_id == pass[i].token_id && same_bits(samples[i].best_score, pass[i].best_score)); continue; }
                const Case& c = cases[i];
                const auto want = draw_filtered(c.logits.data(), 300, nullptr, c.race, f, c.winner, kept);
                REQUIRE(samples[i].token_id == want.token && same_bits(samples[i].best_score, want.score));
                changed += want.token != c.winner.token;
                counts = want.token == drafts[i];
            }
        }
    }
    std::printf("[PASS] %d passes with drafts: %ld rows settled by the lists, %ld asked for, both in %ld passes, %ld tokens changed\n", rounds, from_lists, asked, mixed, changed);
    REQUIRE(from_lists > rounds && asked > rounds && mixed > rounds / 4 && changed > rounds / 4);
}

void marks() {
    SampleParams p{1u, 1.0f, 1.0f, token_list::kWanted, 0.0f};
    REQUIRE(token_list::wanted(p));
    p.temperature = 0.0f;
    REQUIRE(!token_list::wanted(p));
    p = {1u, 1.0f, 1.0f, 0, 0.0f};
    REQUIRE(!token_list::wanted(p));
    for (const char* v : {"", "0", "1"}) { // unset or empty: default on W in {3, 4}
        ::setenv("DS41_FILTER_PASS_LIST", v, 1);
        for (int W = 1; W <= 4; ++W) REQUIRE(token_list::env_enabled(W) == (*v ? *v == '1' : (W == 3 || W == 4)));
    }
    ::unsetenv("DS41_FILTER_PASS_LIST");
    for (int W = 1; W <= 4; ++W) REQUIRE(token_list::env_enabled(W) == (W == 3 || W == 4));
    std::puts("[PASS] marks and switch");
}
} // namespace

int main() {
    marks();
    equal_draws(6000);
    refused_lists();
    paths(3000);
    std::puts("test_token_list_host: PASS");
}
