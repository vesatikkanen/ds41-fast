#include "ds41_profiled_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace pb = ds41::profiled_budget;

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

using Surv = std::vector<std::vector<float>>;

Surv random_batch(std::mt19937_64& rng, int B, int K) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    Surv s(static_cast<size_t>(B));
    for (auto& r : s) {
        const int k = static_cast<int>(rng() % static_cast<uint64_t>(K + 1));
        float cum = 1.0f;
        for (int d = 0; d < k; ++d) r.push_back(cum *= std::sqrt(u(rng)));
    }
    return s;
}

float prefix_sum(const Surv& s, const std::vector<int>& k) {
    float e = static_cast<float>(s.size());
    for (size_t b = 0; b < s.size(); ++b)
        for (int d = 0; d < k[b]; ++d) e += s[b][static_cast<size_t>(d)];
    return e;
}

// Reference: try every prefix allocation.
double best_rate(const Surv& s, const pb::CostTable& cost, int cap, float ctx) {
    int drafting = 0;
    for (const auto& r : s) drafting += !r.empty();
    const int B = static_cast<int>(s.size());
    std::vector<int> k(s.size(), 0);
    double best = 0.0;
    while (true) {
        const int rows = B + std::accumulate(k.begin(), k.end(), 0);
        if (rows == B || (rows <= cap && pb::feasible_rows(rows)))
            best = std::max(best, double(prefix_sum(s, k)) / cost.step_ms(rows, B, drafting, ctx));
        size_t b = 0;
        while (b < k.size() && k[b] == static_cast<int>(s[b].size())) k[b++] = 0;
        if (b == k.size()) return best;
        ++k[b];
    }
}

void test_matches_exhaustive_search() {
    std::mt19937_64 rng(7);
    const pb::CostTable cost;
    for (int it = 0; it < 400; ++it) {
        const int B = 2 + static_cast<int>(rng() % 4);
        const Surv s = random_batch(rng, B, 5);
        const int cap = it % 3 == 0 ? B + static_cast<int>(rng() % 12) : 64;
        const auto p = pb::plan(s, 5, cap, 1000.0f, rng(), cost);
        REQUIRE(p.rows == B + std::accumulate(p.drafts.begin(), p.drafts.end(), 0));
        REQUIRE(p.rows <= cap && pb::feasible_rows(p.rows));
        for (size_t b = 0; b < s.size(); ++b) REQUIRE(p.drafts[b] >= 0 && p.drafts[b] <= int(s[b].size()));
        REQUIRE(std::fabs(p.expected - prefix_sum(s, p.drafts)) < 1e-3f);
        REQUIRE(double(p.expected) / p.step_ms >= best_rate(s, cost, cap, 1000.0f) * (1.0 - 1e-5));
    }
}

void test_deterministic_and_fair() {
    std::mt19937_64 rng(11);
    const pb::CostTable cost;
    for (int it = 0; it < 200; ++it) {
        const Surv s = random_batch(rng, 2 + static_cast<int>(rng() % 15), 5);
        const auto a = pb::plan(s, 5, 64, 500.0f, 42, cost);
        const auto b = pb::plan(s, 5, 64, 500.0f, 42, cost);
        REQUIRE(a.drafts == b.drafts && a.rows == b.rows);
        // The rotation only breaks ties, so the chosen size and value do not depend on it.
        const auto c = pb::plan(s, 5, 64, 500.0f, 43, cost);
        REQUIRE(c.rows == a.rows && std::fabs(c.expected - a.expected) < 1e-3f);
    }
    // Equal requests that cannot all get a row take turns.
    const Surv even(8, std::vector<float>{0.9f});
    REQUIRE(pb::plan(even, 5, 9, 0.0f, 0, cost).drafts != pb::plan(even, 5, 9, 0.0f, 1, cost).drafts);
}

void test_edges() {
    const pb::CostTable cost;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(pb::plan({}, 5, 64, 0.0f, 0, cost).drafts.empty());
    REQUIRE(pb::plan(Surv(4), 5, 64, 0.0f, 3, cost).rows == 4);
    REQUIRE(pb::plan({{nan, 1.0f}, {0.0f, 1.0f}}, 5, 64, nan, 0, cost).rows == 2);
    // Roots are never dropped, even under a cap below the batch size.
    REQUIRE(pb::plan(Surv(6, {0.99f, 0.98f}), 5, 3, 0.0f, 0, cost).rows == 6);
    // Certain drafts fill every request; hopeless ones are not verified.
    const auto all = pb::plan(Surv(4, std::vector<float>(5, 1.0f)), 5, 64, 0.0f, 0, cost);
    REQUIRE(all.rows == 24);
    REQUIRE(pb::plan(Surv(4, std::vector<float>(5, 0.02f)), 5, 64, 0.0f, 0, cost).rows == 4);
    REQUIRE(pb::plan(Surv(4, std::vector<float>(5, 1.0f)), 2, 64, 0.0f, 0, cost).rows <= 12);
}

void test_step_at_17_rows() {
    // A row worth its usual ~2.2 ms is taken up to M=16 but does not pay for the M=17 step alone.
    Surv s(8, std::vector<float>{0.75f});
    s[0].push_back(0.45f);
    const pb::CostTable cost;
    REQUIRE(pb::plan(s, 5, 64, 0.0f, 0, cost).rows == 16);
    REQUIRE(cost.forward_ms(17, 8) - cost.forward_ms(16, 8) > 4.0f);
}

void test_cost_table() {
    pb::CostTable cost;
    for (int c = 2; c <= 16; ++c)
        for (int m = c; m < 64; ++m) {
            REQUIRE(cost.forward_ms(m + 1, c) > cost.forward_ms(m, c));
        }
    REQUIRE(cost.forward_ms(64, 2) == 120.3f);
    // C=4 and C=8: measured on four nodes for v0.13.0, not a blend of their neighbours.
    const std::array<float, pb::kNumKnots> c4 = {21.2f, 40.0f, 44.7f, 60.8f, 65.5f, 78.5f, 88.2f, 105.1f, 122.5f};
    const std::array<float, pb::kNumKnots> c8 = {28.6f, 44.2f, 48.7f, 65.0f, 69.3f, 83.7f, 98.0f, 114.9f, 132.3f};
    for (size_t k = 0; k < c4.size(); ++k) {
        REQUIRE(cost.forward_ms(pb::kKnotRows[k], 4) == c4[k]);
        REQUIRE(cost.forward_ms(pb::kKnotRows[k], 8) == c8[k]);
    }
    REQUIRE(cost.forward_ms(48, 16) == 99.9f);
    REQUIRE(cost.step_ms(12, 8, 8, 1e9f) == cost.step_ms(12, 8, 8, cost.ctx_max_tokens));

    REQUIRE(cost.parse("16:40,50,52,60,64,70,80,95,110"));
    REQUIRE(cost.forward_ms(16, 16) == 60.0f);
    REQUIRE(std::fabs(cost.forward_ms(16, 8) - 65.0f) < 1e-4f);
    const pb::CostTable before = cost;
    for (const char* bad : {"", "3:1,2,3,4,5,6,7,8,9", "8:1,2,3", "8:1,2,3,4,5,6,7,8,7", "8:1,2,3,4,5,6,7,8,nan",
                            "8:1,2,3,4,5,6,7,8,9,10", "8:0,2,3,4,5,6,7,8,9", "4:1,2,3,4,5,6,7,8,9;8:x"}) {
        REQUIRE(!cost.parse(bad));
        REQUIRE(cost.ms == before.ms);
    }
}

// Reference above M=64: survivals never rise within a request, so the best Q rows are the B roots and
// the Q - B largest survivals of the whole batch.
double best_rate_wide(const Surv& s, const pb::CostTable& cost, int cap) {
    int drafting = 0;
    std::vector<float> all;
    for (const auto& r : s) {
        drafting += !r.empty();
        all.insert(all.end(), r.begin(), r.end());
    }
    std::sort(all.rbegin(), all.rend());
    const int B = static_cast<int>(s.size());
    double expected = B, best = expected / cost.step_ms(B, B, drafting, 0.0f);
    for (int rows = B + 1; rows <= std::min(cap, B + static_cast<int>(all.size())); ++rows) {
        expected += all[static_cast<size_t>(rows - B - 1)];
        if (pb::feasible_rows_ext(rows, cap)) best = std::max(best, expected / cost.step_ms(rows, B, drafting, 0.0f));
    }
    return best;
}

void test_tail_slope() {
    const pb::CostTable cost;
    REQUIRE(cost.tail_ms_per_row == 0.8f);
    for (int c : {2, 4, 8, 16, 32, 48, 64}) {
        // The tail starts at the last knot, costs the same per row at every concurrency and stops at 192.
        for (int m : {65, 80, 96, 128, 160, 192}) {
            const float want = cost.forward_ms(64, c) + 0.8f * static_cast<float>(m - 64);
            REQUIRE(std::fabs(cost.forward_ms(m, c) - want) < 1e-3f);
        }
        REQUIRE(cost.forward_ms(193, c) == cost.forward_ms(192, c));
    }
    REQUIRE(std::fabs(cost.forward_ms(192, 64) - 222.0f) < 1e-2f); // 277 ms with the M=48..64 slope

    // "tail" alone, before and after an anchor, and absent.
    pb::CostTable t;
    REQUIRE(t.parse("tail:1.23125") && t.tail_ms_per_row == 1.23125f && t.ms == cost.ms);
    REQUIRE(std::fabs(t.forward_ms(192, 16) - 277.2f) < 1e-2f);
    REQUIRE(!t.equals(cost) && t.digest() != cost.digest());
    REQUIRE(t.parse("tail:0.8") && t.equals(cost) && t.digest() == cost.digest());
    REQUIRE(t.parse("tail:0.7;16:40,50,52,60,64,70,80,95,110"));
    REQUIRE(t.tail_ms_per_row == 0.7f && t.forward_ms(64, 16) == 110.0f);
    REQUIRE(t.parse("16:21.9,37.5,41.9,57.5,61.9,72.3,82.9,111.6,119.6;tail:0.6"));
    REQUIRE(t.tail_ms_per_row == 0.6f && t.forward_ms(48, 16) == 111.6f);
    pb::CostTable kept;
    REQUIRE(kept.parse("16:40,50,52,60,64,70,80,95,110") && kept.tail_ms_per_row == 0.8f);
    const pb::CostTable before = t;
    for (const char* bad : {"tail:", "tail:0", "tail:-0.5", "tail:nan", "tail:inf", "tail:0.5,0.6", "tail:0.5x",
                            "tail", "tai:0.5", "tail:0.9;8:1,2", "8:1,2,3,4,5,6,7,8,9;tail:x"}) {
        REQUIRE(!t.parse(bad));
        REQUIRE(t.equals(before));
    }
}

void test_wide_batches() {
    pb::CostTable steep;
    REQUIRE(steep.parse("tail:1.23125"));
    const pb::CostTable cost;
    std::mt19937_64 rng(64);
    int wider = 0;
    for (int it = 0; it < 300; ++it) {
        const int B = std::array<int, 3>{32, 48, 64}[static_cast<size_t>(it % 3)];
        const int cap = std::array<int, 4>{96, 128, 160, 192}[static_cast<size_t>(it % 4)];
        const Surv s = random_batch(rng, B, 7);
        const auto p = pb::plan(s, 7, cap, 0.0f, rng(), cost);
        REQUIRE(p.rows == B + std::accumulate(p.drafts.begin(), p.drafts.end(), 0));
        REQUIRE(p.rows <= cap && (p.rows == B || pb::feasible_rows_ext(p.rows, cap)));
        REQUIRE(double(p.expected) / p.step_ms >= best_rate_wide(s, cost, cap) * (1.0 - 1e-5));
        // A cheaper tail never shrinks the batch.
        const auto q = pb::plan(s, 7, cap, 0.0f, 0, steep);
        REQUIRE(p.rows >= q.rows);
        wider += p.rows > q.rows;
    }
    REQUIRE(wider > 0);
    // Prose-like drafts at C=48: the M=48..64 slope refused rows that pay at 0.8 ms.
    const Surv prose(48, std::vector<float>{0.72f, 0.50f, 0.34f});
    REQUIRE(pb::plan(prose, 3, 192, 0.0f, 0, cost).rows > pb::plan(prose, 3, 192, 0.0f, 0, steep).rows);
}

void test_accept_probability() {
    for (float t : {0.0f, 0.7f, 1.0f})
        for (int d : {0, 3}) {
            float last = 0.0f;
            for (float p = 0.0f; p <= 1.0f; p += 0.05f) {
                const float q = pb::accept_probability(p, 0.5f, t, d);
                REQUIRE(q >= last && q > 0.0f && q < 1.0f);
                last = q;
            }
        }
    REQUIRE(pb::accept_probability(0.8f, 0.6f, 0.7f, 1) < 0.75f); // pi is overconfident at T=0.7
    REQUIRE(pb::accept_probability(-1.0f, 0.6f, 0.7f, 1) == 0.6f);
    REQUIRE(pb::accept_probability(0.6f, -1.0f, 0.7f, 1) == 0.6f);
    REQUIRE(pb::accept_probability(-1.0f, -1.0f, 0.7f, 1) == 0.0f);
}

void test_sweep_covers_sizes() {
    const pb::CostTable cost;
    const Surv s(8, std::vector<float>(5, 0.01f));
    std::vector<int> seen(65, 0);
    for (uint64_t e = 0; e < 400; ++e) ++seen[static_cast<size_t>(pb::plan(s, 5, 64, 0.0f, e, cost, true).rows)];
    for (int m = 8; m <= 48; ++m) REQUIRE((seen[static_cast<size_t>(m)] > 0) == pb::feasible_rows(m));
}

void test_env() {
    for (const char* k : {"DS41_CONC_UNIFY", "DS41_PROFILED_BUDGET", "DS41_PROFILED_BUDGET_MAX_C",
                          "DS41_PROFILED_BUDGET_MAX_M", "DS41_PROFILED_BUDGET_TABLE",
                          "DS41_PROFILED_BUDGET_SWEEP"}) unsetenv(k);
    // Promoted v0.11.0 default (DS41_CONC_UNIFY defaults to 1)
    auto c = pb::Config::from_env();
    REQUIRE(c.enabled && !c.applies(1) && c.applies(2) && c.applies(8) && c.applies(64) &&
            !c.sweep && c.max_batch == 64 && c.max_rows == 192 && !c.table_rejected);

    // Explicit legacy parity fixture (DS41_CONC_UNIFY=0)
    setenv("DS41_CONC_UNIFY", "0", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.enabled && !c.applies(8) && !c.sweep && c.max_batch == 16 && c.max_rows == 64 && !c.table_rejected);
    setenv("DS41_PROFILED_BUDGET", "1", 1);
    c = pb::Config::from_env();
    REQUIRE(c.enabled && !c.applies(1) && c.applies(2) && c.applies(16) && !c.applies(17));
    setenv("DS41_PROFILED_BUDGET", "0", 1);
    setenv("DS41_PROFILED_BUDGET_MAX_M", "65", 1);
    setenv("DS41_PROFILED_BUDGET_TABLE", "8:1,2", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.enabled && !c.applies(8) && c.max_rows == 64 && c.table_rejected);
    for (const char* k : {"DS41_CONC_UNIFY", "DS41_PROFILED_BUDGET", "DS41_PROFILED_BUDGET_MAX_M"}) unsetenv(k);

    // Unset keeps digest 0; an explicit table (even equal to default values) gets a distinct non-zero digest
    // so cross-rank startup agreement detects explicit-table vs live-offload RowCost mismatches.
    unsetenv("DS41_PROFILED_BUDGET_TABLE");
    c = pb::Config::from_env();
    REQUIRE(!c.table_rejected && !c.has_explicit_table && c.table_digest() == 0u);
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0.8", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.table_rejected && c.has_explicit_table && c.table_digest() != 0u);
    const uint64_t explicit_default_dig = c.table_digest();
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0.5", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.table_rejected && c.has_explicit_table && c.cost.tail_ms_per_row == 0.5f &&
            c.table_digest() != 0u && c.table_digest() != explicit_default_dig);
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0", 1);
    c = pb::Config::from_env();
    REQUIRE(c.table_rejected && !c.has_explicit_table && c.table_digest() == 0u);
    unsetenv("DS41_PROFILED_BUDGET_TABLE");
}

// DS41_TP3_COST_SCALE: every anchor keeps its shape, and a listed measured row replaces the scaled one.
void test_three_rank_prices() {
    const auto s = ds41::tp3_cost::kThreeRanks;
    const pb::CostTable four{};
    REQUIRE(pb::Config::from_env(0u, ds41::tp3_cost::Scale{}).cost.equals(four));
    auto c = pb::Config::from_env(0u, s);
    REQUIRE(c.table_digest() != 0u);
    for (int conc : {2, 4, 8, 16}) {
        const float one = four.forward_ms(1, conc);
        for (int rows : {1, 8, 17, 48, 64, 96}) {
            const double want = one * s.first_row + (four.forward_ms(rows, conc) - one) * s.more_rows;
            REQUIRE(std::abs(c.cost.forward_ms(rows, conc) - want) < 1e-3);
        }
    }
    REQUIRE(c.cost.overhead_ms == four.overhead_ms && c.cost.ctx_ms_per_1k > four.ctx_ms_per_1k);
    setenv("DS41_PROFILED_BUDGET_TABLE", "8:30,50,60,70,80,90,100,120,140", 1);
    c = pb::Config::from_env(0u, s);
    REQUIRE(!c.table_rejected && c.cost.forward_ms(1, 8) == 30.0f && c.cost.forward_ms(64, 8) == 140.0f);
    REQUIRE(c.cost.forward_ms(64, 4) > four.forward_ms(64, 4));
    unsetenv("DS41_PROFILED_BUDGET_TABLE");
}

// pb::plan() as it was before the finish weight, kept word for word: beta = 0 must not change a bit.
pb::Plan plan_without_weights(const Surv& survival, int max_depth, int row_cap, float mean_ctx, uint64_t epoch,
                              const pb::CostTable& cost, bool sweep) {
    const int B = static_cast<int>(survival.size());
    pb::Plan best;
    best.drafts.assign(static_cast<size_t>(B), 0);
    if (B <= 0) return best;

    int available = B;
    int drafting  = 0;
    for (const auto& s : survival) {
        const int n = std::min(static_cast<int>(s.size()), std::max(0, max_depth));
        available += n;
        drafting  += n > 0;
    }
    const int cap   = std::max(B, std::min({available, row_cap, pb::kExtMaxRows}));
    const int first = static_cast<int>(epoch % static_cast<uint64_t>(B));

    best.rows     = B;
    best.expected = static_cast<float>(B);
    best.step_ms  = cost.step_ms(B, B, drafting, mean_ctx);
    int target = 0;
    if (sweep) {
        int sweep_buckets[pb::kExtMaxRows + 1];
        int n_sweep = 0;
        for (int r = B; r <= cap; ++r) {
            if (r == B || pb::feasible_rows_ext(r, cap)) {
                sweep_buckets[n_sweep++] = r;
            }
        }
        target = (n_sweep > 0) ? sweep_buckets[epoch % static_cast<uint64_t>(n_sweep)] : B;
    }

    std::vector<int>   cur(static_cast<size_t>(B), 0);
    std::vector<float> prev(static_cast<size_t>(B), 1.0f);
    double expected = B;
    for (int rows = B + 1; rows <= cap; ++rows) {
        int   win   = -1;
        float win_p = 0.0f;
        for (int i = 0; i < B; ++i) {
            const size_t b = static_cast<size_t>((i + first) % B);
            const int    d = cur[b];
            if (d >= max_depth || d >= static_cast<int>(survival[b].size())) continue;
            const float raw = survival[b][static_cast<size_t>(d)];
            const float p   = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev[b])) : 0.0f;
            if (win < 0 || p > win_p || (p == win_p && d < cur[static_cast<size_t>(win)])) {
                win   = static_cast<int>(b);
                win_p = p;
            }
        }
        if (win < 0 || (win_p <= 0.0f && !sweep)) break;
        ++cur[static_cast<size_t>(win)];
        prev[static_cast<size_t>(win)] = win_p;
        expected += win_p;
        if (sweep) {
            if (rows > target) break;
            if (!pb::feasible_rows_ext(rows, cap)) continue;
        } else if (!pb::feasible_rows_ext(rows, cap)) {
            continue;
        }
        const float ms = cost.step_ms(rows, B, drafting, mean_ctx);
        if (sweep || expected * best.step_ms > static_cast<double>(best.expected) * ms) {
            best.drafts   = cur;
            best.rows     = rows;
            best.expected = static_cast<float>(expected);
            best.step_ms  = ms;
        }
    }
    return best;
}

bool same_bits(const pb::Plan& a, const pb::Plan& b) {
    return a.drafts == b.drafts && a.rows == b.rows && std::memcmp(&a.expected, &b.expected, sizeof(float)) == 0 &&
           std::memcmp(&a.step_ms, &b.step_ms, sizeof(float)) == 0;
}

void test_no_finish_weight_is_the_old_plan() {
    std::mt19937_64 rng(2026);
    pb::CostTable steep;
    REQUIRE(steep.parse("tail:1.23125"));
    const pb::CostTable cost;
    int drafted = 0;
    for (int it = 0; it < 20000; ++it) {
        const int B = 1 + static_cast<int>(rng() % 64);
        Surv s = random_batch(rng, B, 8);
        if (it % 5 == 0) // ties
            for (auto& r : s) for (float& p : r) p = std::round(p * 4.0f) / 4.0f;
        if (it % 7 == 0 && !s[0].empty()) s[0][0] = std::numeric_limits<float>::quiet_NaN();
        if (it % 11 == 0) std::reverse(s[0].begin(), s[0].end()); // rising survival: the clamp acts
        const int   depth = static_cast<int>(rng() % 9);
        const int   cap   = static_cast<int>(rng() % 200);
        const float ctx   = static_cast<float>(rng() % 20000);
        const auto  epoch = rng();
        const bool  sweep = it % 9 == 0;
        const auto& table = it % 2 ? cost : steep;
        const auto  old   = plan_without_weights(s, depth, cap, ctx, epoch, table, sweep);
        REQUIRE(same_bits(pb::plan(s, depth, cap, ctx, epoch, table, sweep), old));
        // Equal requests all weigh 1, which is the same plan again.
        const std::vector<float> ones(static_cast<size_t>(B), 1.0f);
        REQUIRE(same_bits(pb::plan(s, depth, cap, ctx, epoch, table, sweep, &ones), old));
        drafted += old.rows > B;
    }
    REQUIRE(drafted > 10000);
}

void test_finish_weights() {
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };
    // 100, 50 and 0 steps left.
    const std::vector<int32_t> left = {200, 200, 0};
    const std::vector<pb::EmitRate> rate = {{2.0f}, {4.0f}, {3.0f}};
    for (float beta : {0.0f, 1.0f, 1.5f, 3.0f}) {
        const auto w = pb::finish_weights(left, rate, beta);
        REQUIRE(w.size() == 3 && w[0] == 1.0f && near(w[1], std::exp(-0.5f * beta)) && near(w[2], std::exp(-beta)));
    }
    // Equal requests, nothing left, a negative count and an unusable rate.
    for (float w : pb::finish_weights({64, 64}, {{2.5f}, {2.5f}}, 2.0f)) REQUIRE(w == 1.0f);
    for (float w : pb::finish_weights({0, -5}, {{2.5f}, {2.5f}}, 2.0f)) REQUIRE(w == 1.0f);
    REQUIRE(pb::finish_weights({10, 10}, {{0.0f}, {1.0f}}, 2.0f) == std::vector<float>({1.0f, 1.0f}));
    REQUIRE(pb::finish_weights({}, {}, 1.0f).empty());

    pb::EmitRate v;
    REQUIRE(v.value == 2.5f);
    v.observe(6);
    REQUIRE(near(v.value, 2.85f));
    for (int i = 0; i < 200; ++i) v.observe(1);
    REQUIRE(near(v.value, 1.0f) && v.value >= 1.0f);
    v.observe(0);
    REQUIRE(v.value == 1.0f);
}

void test_straggler_gets_the_rows() {
    const pb::CostTable cost;
    const std::vector<float> w = pb::finish_weights({30, 200}, {{2.5f}, {2.5f}}, 1.0f);
    // Equal drafts, room for one row: without weights the two take turns, with them the straggler always wins.
    const Surv even(2, std::vector<float>{0.9f, 0.8f});
    REQUIRE(pb::plan(even, 5, 3, 0.0f, 0, cost).drafts != pb::plan(even, 5, 3, 0.0f, 1, cost).drafts);
    for (uint64_t epoch : {0u, 1u}) {
        REQUIRE((pb::plan(even, 5, 3, 0.0f, epoch, cost, false, &w).drafts == std::vector<int>{0, 1}));
    }
    // Also when the leader's drafts are more likely to be accepted.
    const Surv leader_better = {{0.95f, 0.90f, 0.85f}, {0.70f, 0.60f, 0.50f}};
    REQUIRE((pb::plan(leader_better, 5, 4, 0.0f, 0, cost).drafts == std::vector<int>{2, 0}));
    REQUIRE((pb::plan(leader_better, 5, 4, 0.0f, 0, cost, false, &w).drafts == std::vector<int>{0, 2}));
    // A leader keeps its root, and its drafts where they still pay.
    const auto p = pb::plan({{0.99f, 0.98f}, {0.99f, 0.98f}}, 5, 64, 0.0f, 0, cost, false, &w);
    REQUIRE(p.rows == 6 && p.drafts[0] == 2);

    // The weight ranks rows but does not enter the clamp: the rising survival of request 0 is cut to 0.5, not to
    // 0.5 times the weight.
    pb::CostTable flat;
    REQUIRE(flat.parse("2:20,20,20,20,20,20,20,20,20"));
    const std::vector<float> half = {0.5f, 1.0f};
    const auto c = pb::plan({{0.5f, 0.9f}, {}}, 5, 64, 0.0f, 0, flat, false, &half);
    REQUIRE((c.drafts == std::vector<int>{2, 0}) && c.expected == 1.5f + 0.25f + 0.25f);
}

// Reference: every prefix allocation, with weighted tokens.
void test_weighted_plan_matches_exhaustive_search() {
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<float> u(0.05f, 1.0f);
    const pb::CostTable cost;
    int other_plan = 0;
    for (int it = 0; it < 300; ++it) {
        const int B = 2 + static_cast<int>(rng() % 3);
        const Surv s = random_batch(rng, B, 5);
        std::vector<float> w;
        for (int b = 0; b < B; ++b) w.push_back(u(rng));
        int drafting = 0;
        for (const auto& r : s) drafting += !r.empty();
        const auto value = [&](const std::vector<int>& k) {
            double e = 0.0;
            for (size_t b = 0; b < s.size(); ++b) {
                e += w[b];
                for (int d = 0; d < k[b]; ++d) e += double(w[b]) * s[b][static_cast<size_t>(d)];
            }
            return e;
        };
        double best = 0.0;
        std::vector<int> k(s.size(), 0);
        for (bool more = true; more;) {
            const int rows = B + std::accumulate(k.begin(), k.end(), 0);
            if (rows == B || pb::feasible_rows(rows)) best = std::max(best, value(k) / cost.step_ms(rows, B, drafting, 0.0f));
            size_t b = 0;
            while (b < k.size() && k[b] == static_cast<int>(s[b].size())) k[b++] = 0;
            more = b < k.size();
            if (more) ++k[b];
        }
        const auto p = pb::plan(s, 5, 64, 0.0f, rng(), cost, false, &w);
        REQUIRE(std::fabs(p.expected - value(p.drafts)) < 1e-3);
        REQUIRE(value(p.drafts) / p.step_ms >= best * (1.0 - 1e-5));
        other_plan += p.drafts != pb::plan(s, 5, 64, 0.0f, 0, cost).drafts;
    }
    REQUIRE(other_plan > 50);
}

// Streams of unequal acceptance that start together: the round is over when the last one is. Every step
// commits what the drafts are worth on average, so the result does not depend on a random draw.
double round_ms(const std::vector<float>& accept, float beta) {
    const pb::CostTable cost;
    const size_t C = accept.size();
    std::vector<double> done(C, 1.0);
    std::vector<pb::EmitRate> rate(C);
    double ms = 0.0;
    for (uint64_t step = 0; step < 4000; ++step) {
        std::vector<size_t> live;
        for (size_t c = 0; c < C; ++c) if (done[c] < 256.0) live.push_back(c);
        if (live.empty()) return ms;
        Surv s;
        std::vector<int32_t> left;
        std::vector<pb::EmitRate> live_rate;
        for (size_t c : live) {
            float cum = 1.0f;
            s.emplace_back();
            for (int d = 0; d < 5; ++d) s.back().push_back(cum *= accept[c]);
            left.push_back(static_cast<int32_t>(256.0 - done[c]));
            live_rate.push_back(rate[c]);
        }
        const auto w = pb::finish_weights(left, live_rate, beta);
        const auto p = pb::plan(s, 5, 64, 500.0f, step, cost, false, beta > 0.0f ? &w : nullptr);
        ms += p.step_ms;
        for (size_t i = 0; i < live.size(); ++i) {
            double out = 1.0;
            for (int d = 0; d < p.drafts[i]; ++d) out += s[i][static_cast<size_t>(d)];
            done[live[i]] += out;
            rate[live[i]].value += 0.1f * (static_cast<float>(out) - rate[live[i]].value);
        }
    }
    REQUIRE(false);
    return 0.0;
}

void test_uneven_round_ends_sooner() {
    const std::vector<float> four = {0.92f, 0.85f, 0.80f, 0.60f};
    const std::vector<float> eight = {0.92f, 0.90f, 0.85f, 0.85f, 0.80f, 0.75f, 0.70f, 0.60f};
    for (const auto& accept : {four, eight}) {
        const double off = round_ms(accept, 0.0f);
        for (float beta : {1.0f, 1.5f, 2.0f}) {
            const double on = round_ms(accept, beta);
            std::printf("  uneven round, C=%zu, beta=%.1f: %.0f -> %.0f ms (%+.1f%%)\n", accept.size(),
                        static_cast<double>(beta), off, on, 100.0 * (on / off - 1.0));
            REQUIRE(on < off);
        }
    }
}

void test_finish_weight_env() {
    const auto read = [](int world) { return pb::Config::from_env(0u, {}, world).finish_weight; };
    unsetenv("DS41_BUDGET_FINISH_WEIGHT");
    REQUIRE(read(3) == 1.5f && read(4) == 0.0f && read(2) == 0.0f && read(1) == 0.0f);
    REQUIRE(pb::Config::from_env().finish_weight == 0.0f && pb::Config{}.finish_weight == 0.0f);
    const std::array<std::pair<const char*, float>, 7> good = {{
        {"0", 0.0f}, {"0.0", 0.0f}, {"1.0", 1.0f}, {"1.5", 1.5f}, {"2", 2.0f}, {"9", 3.0f}, {"-1", 0.0f}}};
    for (const auto& [text, want] : good) {
        setenv("DS41_BUDGET_FINISH_WEIGHT", text, 1);
        REQUIRE(read(3) == want && read(4) == want);
        REQUIRE(pb::Config::from_env(0u, {}, 3).table_digest() == 0u); // the cost table is not touched
    }
    for (const char* bad : {"", "x", "1,5", "1.5x", "nan", "inf"}) {
        setenv("DS41_BUDGET_FINISH_WEIGHT", bad, 1);
        REQUIRE(read(3) == 1.5f && read(4) == 0.0f);
    }
    unsetenv("DS41_BUDGET_FINISH_WEIGHT");
}

void test_sunk_draft_cost_and_multitile() {
    const pb::CostTable base{};
    // 1. Single-tile blk=5 (N=16 -> 80 body rows) matches legacy step_ms bit-for-bit across all M.
    const pb::CostTable sunk_16x5 = base.with_sunk_draft_body_rows(16 * 5);
    REQUIRE(sunk_16x5.overhead_per_draft_ms == 0.0f);
    for (int m : {16, 32, 48, 64, 96, 128}) {
        REQUIRE(std::fabs(sunk_16x5.step_ms(m, 16, 16, 2000.0f) - base.step_ms(m, 16, 16, 2000.0f)) < 1e-5f);
        // Sunk draft cost is independent of `drafting` argument (never double-charged or refunded on K=0/copies).
        REQUIRE(sunk_16x5.step_ms(m, 16, 0, 2000.0f) == sunk_16x5.step_ms(m, 16, 16, 2000.0f));
    }

    // 2. Multi-tile B_sp=65 (tile 0: 64*3=192, tile 1: 1*5=5 -> total 197 body rows):
    //    Old last-tile-block bug charged 65*5=325 rows (+12.8 ms bogus overcharge!).
    pb::CostTable wide_base{};
    wide_base.allow_wide_rows = true;
    const pb::CostTable sunk_65 = wide_base.with_sunk_draft_body_rows(197);
    const float want_sunk_65 = wide_base.forward_ms(192, 65) + wide_base.overhead_ms +
                               wide_base.overhead_per_draft_ms * (197.0f / 5.0f);
    REQUIRE(std::fabs(sunk_65.step_ms(192, 65, 65, 0.0f) - want_sunk_65) < 1e-4f);
    REQUIRE(sunk_65.step_ms(192, 65, 65, 0.0f) < wide_base.step_ms(192, 65, 65, 0.0f) - 12.0f);

    // 3. Copy-only (0 neural body rows) pays 0 draft ms regardless of `drafting`.
    const pb::CostTable sunk_0 = base.with_sunk_draft_body_rows(0);
    REQUIRE(std::fabs(sunk_0.step_ms(48, 16, 16, 0.0f) - (base.forward_ms(48, 16) + base.overhead_ms)) < 1e-5f);
}

void test_greedy_depth_calibrator() {
    pb::DepthCalibrator cal{};
    const pb::CostTable cost{};

    // 1. Untouched calibrator matches accept_probability bit-for-bit at every T and depth.
    for (float t : {0.0f, 0.7f, 1.0f}) {
        for (int d : {0, 1, 3}) {
            REQUIRE(pb::calibrated_accept_probability(0.75f, 0.75f, t, d, &cal) ==
                    pb::accept_probability(0.75f, 0.75f, t, d));
        }
    }

    // 2. At identical (0.75, 0.75), b=5, C=16: static T=0 selects M=48 while T=1 selects M=80.
    auto make_c16_surv = [&](float temp, const pb::DepthCalibrator* cptr) {
        Surv s(16, std::vector<float>(5, 0.0f));
        for (int i = 0; i < 16; ++i) {
            float cum = 1.0f;
            for (int d = 0; d < 5; ++d) {
                cum *= pb::calibrated_accept_probability(0.75f, 0.75f, temp, d, cptr);
                s[static_cast<size_t>(i)][static_cast<size_t>(d)] = cum;
            }
        }
        return s;
    };
    const pb::CostTable b5_cost = cost.with_sunk_draft_body_rows(16 * 5);
    const auto p_t0_static = pb::plan(make_c16_surv(0.0f, &cal), 5, 192, 2000.0f, 0, b5_cost);
    const auto p_t1_static = pb::plan(make_c16_surv(1.0f, &cal), 5, 192, 2000.0f, 0, b5_cost);
    REQUIRE(p_t0_static.rows == 48 && p_t1_static.rows == 80);

    // 3. Feed right-censored greedy observations where true acceptance is 0.80 (exceeding static kGreedy d>=1 0.681):
    //    delta[1] climbs smoothly and lifts C=16 T=0 allocation from M=48 -> M=80!
    for (int step = 0; step < 25; ++step) {
        float q_pred[5];
        for (int d = 0; d < 5; ++d) {
            q_pred[d] = pb::calibrated_accept_probability(0.75f, 0.75f, 0.0f, d, &cal);
        }
        // Deterministic 4/5 acceptance pattern (80% per depth): 4 full-accept steps, 1 miss at depth 1.
        const int acc = (step % 5 == 4) ? 1 : 3;
        cal.observe(q_pred, 5, /*verified=*/3, acc, /*ended_on_draft=*/false);
    }
    REQUIRE(cal.delta[1] > 0.25f && cal.delta[1] <= pb::DepthCalibrator::kMaxDelta);
    const auto p_t0_cal = pb::plan(make_c16_surv(0.0f, &cal), 5, 192, 2000.0f, 0, b5_cost);
    REQUIRE(p_t0_cal.rows >= 80);

    // 4. T > 0 MUST remain 100% bit-identical regardless of DepthCalibrator state!
    for (int d : {0, 1, 2, 4}) {
        REQUIRE(pb::calibrated_accept_probability(0.75f, 0.75f, 1.0f, d, &cal) ==
                pb::accept_probability(0.75f, 0.75f, 1.0f, d));
        REQUIRE(pb::calibrated_accept_probability(0.75f, 0.75f, 0.7f, d, &cal) ==
                pb::accept_probability(0.75f, 0.75f, 0.7f, d));
    }

    // 5. Right-censoring invariant: ended_on_draft=true with accepted < verified MUST NOT record a miss!
    pb::DepthCalibrator censor_cal{};
    const float q_fixed[4] = {0.70f, 0.70f, 0.70f, 0.70f};
    censor_cal.observe(q_fixed, 4, /*verified=*/4, /*accepted=*/1, /*ended_on_draft=*/true);
    REQUIRE(censor_cal.obs[0] == 1u && censor_cal.delta[0] > 0.0f);
    REQUIRE(censor_cal.obs[1] == 0u && censor_cal.delta[1] == 0.0f);

    // 6. Hard greedy prose (all misses at d>=1): delta[1] moves negative to avoid over-allocation.
    pb::DepthCalibrator hard_cal{};
    for (int step = 0; step < 15; ++step) {
        const float q_step[3] = {
            pb::calibrated_accept_probability(0.75f, 0.75f, 0.0f, 0, &hard_cal),
            pb::calibrated_accept_probability(0.75f, 0.75f, 0.0f, 1, &hard_cal),
            pb::calibrated_accept_probability(0.75f, 0.75f, 0.0f, 2, &hard_cal),
        };
        hard_cal.observe(q_step, 3, /*verified=*/3, /*accepted=*/1, /*ended_on_draft=*/false);
    }
    REQUIRE(hard_cal.delta[1] < -0.30f);
}

// ============================================================================
// GO #1: C=16 Intermediate Buckets ({44,52,60,72,88,104,112,120}) +
//        48->49 / 64->65 / 96->97 Cliff Model + C=16 Prose/Mixed/Code Replay
// ============================================================================
double best_rate_c16_intermediate(const Surv& s, const pb::CostTable& cost, int cap, float ctx,
                                  const std::vector<float>* weight = nullptr) {
    int drafting = 0;
    std::vector<float> all;
    for (size_t b = 0; b < s.size(); ++b) {
        drafting += !s[b].empty();
        float prev = 1.0f;
        const float wb = weight ? (*weight)[b] : 1.0f;
        for (float raw : s[b]) {
            const float p = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev)) : 0.0f;
            prev = p;
            all.push_back(wb * p);
        }
    }
    std::sort(all.rbegin(), all.rend());
    const int B = static_cast<int>(s.size());
    double expected = 0.0;
    if (weight) {
        for (float w : *weight) expected += w;
    } else {
        expected = static_cast<double>(B);
    }
    double best = expected / cost.c16_step_ms(B, drafting, ctx);
    for (int rows = B + 1; rows <= std::min(cap, B + static_cast<int>(all.size())); ++rows) {
        expected += all[static_cast<size_t>(rows - B - 1)];
        if (pb::feasible_rows_ext(rows, cap) || pb::is_c16_intermediate_bucket(rows, cap)) {
            best = std::max(best, expected / cost.c16_step_ms(rows, drafting, ctx));
        }
    }
    return best;
}

void test_c16_intermediate_buckets_and_cliffs() {
    const std::array<int, 8> want = {44, 52, 60, 72, 88, 104, 112, 120};
    REQUIRE(pb::kC16IntermediateBuckets == want);

    for (int m = 0; m <= 200; ++m) {
        const bool in_want = std::find(want.begin(), want.end(), m) != want.end();
        REQUIRE(pb::is_c16_intermediate_bucket(m, 192) == in_want);
        REQUIRE(pb::is_c16_intermediate_bucket(m, 64) == (m == 44 || m == 52 || m == 60));
        // Intermediate buckets are strictly disjoint from legacy feasible_rows_ext!
        if (in_want) REQUIRE(!pb::feasible_rows_ext(m, 192));
    }

    // Strict steady-state TP4 C=16 eligibility gate: ZERO regression on B=1,4,8,64,128 or drain/sweep/offload/strict.
    REQUIRE(pb::c16_intermediate_eligible(16, 16, 16, true,  false, false, false));
    for (int b : {1, 2, 4, 8, 15, 17, 32, 64, 128}) {
        REQUIRE(!pb::c16_intermediate_eligible(b, b, b, true, false, false, false));
    }
    REQUIRE(!pb::c16_intermediate_eligible(16, 32, 16, true,  false, false, false)); // drain from wider cohort
    REQUIRE(!pb::c16_intermediate_eligible(16, 16, 24, true,  false, false, false)); // partitioned from wider cohort
    REQUIRE(!pb::c16_intermediate_eligible(16, 16, 16, false, false, false, false)); // non-TP4 (W=1,2,3)
    REQUIRE(!pb::c16_intermediate_eligible(16, 16, 16, true,  true,  false, false)); // sweep mode
    REQUIRE(!pb::c16_intermediate_eligible(16, 16, 16, true,  false, true,  false)); // TP2 offload prices
    REQUIRE(!pb::c16_intermediate_eligible(16, 16, 16, true,  false, false, true));  // strict canonical graph buckets

    // Cliff model monotonicity, anchor preservation, and explicit jumps at 48->49, 64->65, 96->97
    // under both default (!wide) and wide-knot CostTables.
    for (bool wide_mode : {false, true}) {
        pb::CostTable cost{};
        cost.wide = wide_mode;
        REQUIRE(cost.c16_cliff_delta_ms(48) == 0.0f);
        REQUIRE(cost.c16_cliff_delta_ms(64) == 0.0f);
        REQUIRE(cost.c16_forward_ms(48) == 99.9f);
        REQUIRE(cost.c16_forward_ms(64) == 119.6f);
        REQUIRE(cost.c16_cliff_delta_ms(49) > 1.0f);
        REQUIRE(cost.c16_cliff_delta_ms(65) > 1.5f);
        REQUIRE(cost.c16_forward_ms(49) - cost.c16_forward_ms(48) > 2.0f);
        REQUIRE(cost.c16_forward_ms(65) - cost.c16_forward_ms(64) > 2.5f);
        REQUIRE(cost.c16_forward_ms(97) - cost.c16_forward_ms(96) > 1.7f);
        for (int m = 1; m < 192; ++m) {
            REQUIRE(cost.c16_forward_ms(m + 1) > cost.c16_forward_ms(m));
        }
    }
    // Custom flat-segment parsed table still stays non-decreasing!
    pb::CostTable custom_flat{};
    REQUIRE(custom_flat.parse("16:20,30,35,45,50,60,70,90,90"));
    for (int m = 1; m < 192; ++m) {
        REQUIRE(custom_flat.c16_forward_ms(m + 1) >= custom_flat.c16_forward_ms(m));
    }

    // Zero regression on B != 16 and sweep=true at B=16: bit-identical to enable_c16_intermediate=false!
    {
        std::mt19937_64 rng(0xC1600001ULL);
        const pb::CostTable cost{};
        pb::CostTable wide_c128 = cost;
        wide_c128.allow_wide_rows = true;
        for (int B : {1, 2, 4, 8, 15, 17, 32, 64, 128}) {
            const int cap = (B > 64) ? 512 : 192;
            const auto& ct = (B > 64) ? wide_c128 : cost;
            for (int it = 0; it < 25; ++it) {
                const Surv s = random_batch(rng, B, 5);
                const auto a = pb::plan(s, 5, cap, 2000.0f, static_cast<uint64_t>(it), ct, false, nullptr, cap, false);
                const auto b = pb::plan(s, 5, cap, 2000.0f, static_cast<uint64_t>(it), ct, false, nullptr, cap, true);
                REQUIRE(same_bits(a, b));
            }
        }
        const Surv s16 = random_batch(rng, 16, 7);
        for (uint64_t e = 0; e < 32; ++e) {
            const auto a = pb::plan(s16, 7, 192, 1000.0f, e, cost, true, nullptr, 192, false);
            const auto b = pb::plan(s16, 7, 192, 1000.0f, e, cost, true, nullptr, 192, true);
            REQUIRE(same_bits(a, b));
        }
    }

    // 500-trial randomized B=16 optimality oracle (including ties, NaNs, finish weights, wide & flat tables).
    {
        std::mt19937_64 rng(0xC16500ULL);
        const pb::CostTable flat{};
        pb::CostTable wide{};
        wide.wide = true;
        std::array<int, 8> hit_counts{};
        for (int it = 0; it < 500; ++it) {
            const int K = (it % 2 == 0) ? 5 : 7;
            Surv s = random_batch(rng, 16, K);
            if (it % 11 == 0 && !s[0].empty()) s[0][0] = std::numeric_limits<float>::quiet_NaN();
            if (it % 13 == 0) std::reverse(s[1].begin(), s[1].end());
            const int cap = (it % 5 == 0) ? 64 : ((it % 3 == 0) ? 96 : 128);
            const auto& ct = (it % 4 == 0) ? wide : flat;
            const pb::CostTable sunk = ct.with_sunk_draft_body_rows(16 * K);
            std::vector<float> w;
            if (it % 7 == 0) {
                w.resize(16);
                for (int i = 0; i < 16; ++i) w[static_cast<size_t>(i)] = 0.4f + 0.04f * static_cast<float>(i);
            }
            const auto p = pb::plan(s, K, cap, 2000.0f, static_cast<uint64_t>(it), sunk, false,
                                    w.empty() ? nullptr : &w, 192, true);
            REQUIRE(p.rows == 16 + std::accumulate(p.drafts.begin(), p.drafts.end(), 0));
            REQUIRE(p.rows <= cap);
            REQUIRE(p.rows == 16 || pb::feasible_rows_ext(p.rows, cap) ||
                    pb::is_c16_intermediate_bucket(p.rows, cap));
            for (size_t b = 0; b < 16; ++b) {
                REQUIRE(p.drafts[b] >= 0 && p.drafts[b] <= static_cast<int>(s[b].size()));
            }
            const double oracle = best_rate_c16_intermediate(s, sunk, cap, 2000.0f, w.empty() ? nullptr : &w);
            REQUIRE(static_cast<double>(p.expected) / static_cast<double>(p.step_ms) >= oracle * (1.0 - 1e-5));
            for (size_t idx = 0; idx < want.size(); ++idx) {
                if (p.rows == want[idx]) ++hit_counts[idx];
            }
        }
        int total_inter_hits = 0;
        for (int c : hit_counts) total_inter_hits += c;
        REQUIRE(total_inter_hits > 100);
    }

    // Targeted cliff-avoidance & intermediate-bucket proofs (exact scenarios from GO #1):
    const pb::CostTable sunk5 = pb::CostTable{}.with_sunk_draft_body_rows(16 * 5);
    const pb::CostTable sunk7 = pb::CostTable{}.with_sunk_draft_body_rows(16 * 7);
    auto make_banded_c16 = [](int high_rows, float high_p, int mid_rows, float mid_p, int tail_rows, float tail_p, int K) {
        Surv s(16);
        int rem_hi = high_rows, rem_mid = mid_rows, rem_tail = tail_rows;
        for (int d = 0; d < K; ++d) {
            for (int b = 0; b < 16; ++b) {
                float p = 0.01f;
                if (rem_hi > 0) { p = high_p; --rem_hi; }
                else if (rem_mid > 0) { p = mid_p; --rem_mid; }
                else if (rem_tail > 0) { p = tail_p; --rem_tail; }
                s[static_cast<size_t>(b)].push_back(p);
            }
        }
        return s;
    };

    // 1. M=44 beats M=40/48 when rows 41..44 are strong (0.45) and 45..48 weak (0.05).
    {
        const Surv s = make_banded_c16(24, 0.85f, 4, 0.45f, 4, 0.05f, 5);
        const auto p_old = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, false);
        const auto p_new = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true);
        REQUIRE(p_old.rows == 40 || p_old.rows == 48);
        REQUIRE(p_new.rows == 44);
    }
    // 2. 48->49 cliff: 4 marginal rows (0.37) past 48 MUST stay at M=48 (refuses 48->49 cliff!).
    {
        const Surv s = make_banded_c16(32, 0.80f, 4, 0.37f, 12, 0.05f, 5);
        const auto p_new = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true);
        REQUIRE(p_new.rows == 48);
    }
    // 3. M=60 beats M=56/64 when rows 49..60 are strong (0.60) and 61..64 weak (0.05).
    {
        const Surv s = make_banded_c16(32, 0.85f, 12, 0.60f, 4, 0.05f, 5);
        const auto p_new = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true);
        REQUIRE(p_new.rows == 60);
    }
    // 4. 64->65 cliff avoidance: 8 marginal rows (0.33) past 64 stay at M=64 instead of crossing to M=72/80!
    {
        const Surv s = make_banded_c16(48, 0.78f, 8, 0.33f, 8, 0.33f, 5);
        const auto p_old = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, false);
        const auto p_new = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true);
        REQUIRE(p_old.rows == 80); // legacy linear tail blindly crossed 64->65!
        REQUIRE(p_new.rows == 64); // cliff-aware planner stays cleanly at M=64!
    }
    // 5. M=72 avoids wasting 8 junk rows at M=80 (rows 65..72 strong 0.60, rows 73..80 weak 0.08)!
    {
        const Surv s = make_banded_c16(48, 0.82f, 8, 0.60f, 8, 0.08f, 5);
        const auto p_old = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, false);
        const auto p_new = pb::plan(s, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true);
        REQUIRE(p_old.rows == 80); // legacy forced 8 junk rows at M=80!
        REQUIRE(p_new.rows == 72); // GO #1 cleanly stops at M=72!
    }
    // 6. M=88 wins in both regimes: (a) unlocks 8 strong rows (0.62) legacy left at M=80, and
    //    (b) avoids wasting 8 weak rows (0.15) legacy had to carry at M=96!
    {
        const Surv s_drop = make_banded_c16(64, 0.85f, 8, 0.62f, 8, 0.08f, 5);
        REQUIRE(pb::plan(s_drop, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, false).rows == 80);
        REQUIRE(pb::plan(s_drop, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true).rows == 88);

        const Surv s_junk = make_banded_c16(64, 0.70f, 8, 0.68f, 8, 0.12f, 5);
        REQUIRE(pb::plan(s_junk, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, false).rows == 96);
        REQUIRE(pb::plan(s_junk, 5, 192, 2000.0f, 0, sunk5, false, nullptr, 192, true).rows == 88);
    }
    // 7. 96->97 cliff avoidance vs M=104/112/120 wins at blk=7:
    {
        // Marginal rows 97..104 (0.35) stay at M=96 (refuse 96->97 cliff).
        const Surv s_hold = make_banded_c16(80, 0.82f, 8, 0.35f, 24, 0.05f, 7);
        REQUIRE(pb::plan(s_hold, 7, 192, 2000.0f, 0, sunk7, false, nullptr, 192, true).rows == 96);

        // Strong rows 97..104 (0.65), weak 105..128 (0.05) -> M=104!
        const Surv s_104 = make_banded_c16(80, 0.85f, 8, 0.65f, 24, 0.05f, 7);
        REQUIRE(pb::plan(s_104, 7, 192, 2000.0f, 0, sunk7, false, nullptr, 192, true).rows == 104);

        // Strong rows 97..112 (0.65), weak 113..128 (0.05) -> M=112!
        const Surv s_112 = make_banded_c16(80, 0.85f, 16, 0.65f, 16, 0.05f, 7);
        REQUIRE(pb::plan(s_112, 7, 192, 2000.0f, 0, sunk7, false, nullptr, 192, true).rows == 112);

        // Strong rows 97..120 (0.65), weak 121..128 (0.05) -> M=120!
        const Surv s_120 = make_banded_c16(80, 0.85f, 24, 0.65f, 8, 0.05f, 7);
        REQUIRE(pb::plan(s_120, 7, 192, 2000.0f, 0, sunk7, false, nullptr, 192, true).rows == 120);
    }
}

void test_c16_prose_and_code_replay_simulation() {
    struct Workload {
        const char* name;
        int         blk;
        float       p_lo;
        float       p_hi;
        float       step_jitter;
        uint64_t    seed;
    };
    const std::array<Workload, 4> workloads = {{
        {"C16 Prose (blk=5)",  5, 0.42f, 0.72f, 0.16f, 0x1601ULL},
        {"C16 Mixed (blk=5)",  5, 0.45f, 0.88f, 0.14f, 0x1602ULL},
        {"C16 Code  (blk=5)",  5, 0.68f, 0.90f, 0.12f, 0x1603ULL},
        {"C16 Code  (blk=7)",  7, 0.72f, 0.93f, 0.11f, 0x1604ULL},
    }};

    std::printf("\n[GO #1 C=16 Replay Simulation (500 steps, cliff-aware GB10 TP4 latency)]\n");
    std::printf("  Workload          | Old tok/s -> New tok/s (Delta)  | Avg M (old->new) | Inter%% | CliffAvoid(49/65/97)\n");
    std::printf("  ------------------+---------------------------------+------------------+--------+---------------------\n");

    for (const auto& w : workloads) {
        std::mt19937_64 rng(w.seed);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const pb::CostTable sunk = pb::CostTable{}.with_sunk_draft_body_rows(16 * w.blk);

        double old_tok = 0.0, old_ms = 0.0;
        double new_tok = 0.0, new_ms = 0.0;
        int64_t old_m_sum = 0, new_m_sum = 0;
        int inter_steps = 0;
        int avoid49 = 0, avoid65 = 0, avoid97 = 0;
        constexpr int kSteps = 500;

        for (int step = 0; step < kSteps; ++step) {
            Surv s(16);
            for (int b = 0; b < 16; ++b) {
                const float base = w.p_lo + (w.p_hi - w.p_lo) * (static_cast<float>(b) / 15.0f);
                const float jitter = (u(rng) - 0.5f) * 2.0f * w.step_jitter;
                const float p = std::clamp(base + jitter, 0.10f, 0.97f);
                float cum = 1.0f;
                for (int d = 0; d < w.blk; ++d) {
                    cum *= p;
                    s[static_cast<size_t>(b)].push_back(cum);
                }
            }
            const auto p_old = pb::plan(s, w.blk, 192, 2048.0f, static_cast<uint64_t>(step), sunk, false, nullptr, 192, false);
            const auto p_new = pb::plan(s, w.blk, 192, 2048.0f, static_cast<uint64_t>(step), sunk, false, nullptr, 192, true);

            // Evaluate BOTH plans against the exact same physical GB10 TP4 cliff step-time model!
            old_tok += static_cast<double>(p_old.expected);
            old_ms  += static_cast<double>(sunk.c16_step_ms(p_old.rows, 16, 2048.0f));
            new_tok += static_cast<double>(p_new.expected);
            new_ms  += static_cast<double>(sunk.c16_step_ms(p_new.rows, 16, 2048.0f));
            old_m_sum += p_old.rows;
            new_m_sum += p_new.rows;

            if (pb::is_c16_intermediate_bucket(p_new.rows, 192)) ++inter_steps;
            if (p_old.rows > 48 && p_new.rows <= 48) ++avoid49;
            if (p_old.rows > 64 && p_new.rows <= 64) ++avoid65;
            if (p_old.rows > 96 && p_new.rows <= 96) ++avoid97;
        }

        const double old_tps = 1000.0 * old_tok / old_ms;
        const double new_tps = 1000.0 * new_tok / new_ms;
        const double pct = 100.0 * (new_tps / old_tps - 1.0);
        std::printf("  %-17s | %7.2f -> %7.2f (%+5.2f%%)    | %5.1f -> %5.1f   | %5.1f%% | %3d / %3d / %3d\n",
                    w.name, old_tps, new_tps, pct,
                    static_cast<double>(old_m_sum) / kSteps,
                    static_cast<double>(new_m_sum) / kSteps,
                    100.0 * static_cast<double>(inter_steps) / kSteps,
                    avoid49, avoid65, avoid97);
        REQUIRE(new_tps > old_tps);
        REQUIRE(inter_steps > 0);
    }
}


void test_wide_tail_calibration_and_concurrency_simulator() {
    // 1. Default wide_tail_ms_per_row == 0.36 ms/row (live 4x DGX Spark Ring4 slope M=193..512),
    //    strictly unused when allow_wide_rows == false (M <= 192 bit-for-bit identical!).
    const pb::CostTable def{};
    REQUIRE(def.tail_ms_per_row == 0.8f);
    REQUIRE(def.wide_tail_ms_per_row == 0.36f);
    REQUIRE(!def.allow_wide_rows);

    pb::CostTable wide_c = def;
    wide_c.allow_wide_rows = true;
    for (int c : {2, 4, 8, 16, 32, 64}) {
        for (int m : {1, 8, 16, 32, 48, 64, 96, 128, 160, 192}) {
            REQUIRE(wide_c.forward_ms(m, c) == def.forward_ms(m, c));
        }
    }
    // Continuity and exact 0.36 ms/row slope across M = 192..512 (both !wide and wide-knot modes).
    for (bool wmode : {false, true}) {
        pb::CostTable ct = wide_c;
        ct.wide = wmode;
        const float f192 = ct.forward_ms(192, 128);
        REQUIRE(std::fabs(f192 - 222.0f) < 1e-2f);
        for (int m : {193, 224, 256, 288, 320, 352, 384, 448, 512}) {
            const float want = f192 + 0.36f * static_cast<float>(m - 192);
            REQUIRE(std::fabs(ct.forward_ms(m, 128) - want) < 1e-2f);
        }
        // Strictly monotonic & clamped at kWideMaxRows (512).
        REQUIRE(ct.forward_ms(513, 128) == ct.forward_ms(512, 128));
    }

    // 2. DS41_PROFILED_BUDGET_TABLE wide_tail: parsing, validation, digest & TP3 scaling.
    {
        pb::CostTable t{};
        REQUIRE(t.parse("wide_tail:0.42") && t.wide_tail_ms_per_row == 0.42f && t.tail_ms_per_row == 0.8f);
        REQUIRE(!t.equals(def) && t.digest() != def.digest());
        REQUIRE(t.parse("wide_tail:0.36") && t.equals(def) && t.digest() == def.digest());
        REQUIRE(t.parse("tail:0.75;wide_tail:0.30") && t.tail_ms_per_row == 0.75f && t.wide_tail_ms_per_row == 0.30f);
        const pb::CostTable before = t;
        for (const char* bad : {"wide_tail:", "wide_tail:0", "wide_tail:-0.2", "wide_tail:nan",
                                "wide_tail:inf", "wide_tail:0.3x", "wide_tail:0.3,0.4"}) {
            REQUIRE(!t.parse(bad));
            REQUIRE(t.equals(before));
        }

        // Config::table_digest() is 0 at default (both 64 and 128 active) and non-zero on wide_tail override.
        unsetenv("DS41_PROFILED_BUDGET_TABLE");
        auto cfg_def = pb::Config::from_env();
        REQUIRE(cfg_def.table_digest() == 0ULL);
        cfg_def.widen_for_active_reqs(128u, 512);
        REQUIRE(cfg_def.table_digest() == 0ULL);

        setenv("DS41_PROFILED_BUDGET_TABLE", "wide_tail:0.50", 1);
        auto cfg_ov = pb::Config::from_env();
        REQUIRE(!cfg_ov.table_rejected && cfg_ov.cost.wide_tail_ms_per_row == 0.50f && cfg_ov.table_digest() != 0ULL);
        unsetenv("DS41_PROFILED_BUDGET_TABLE");

        // TP3 scaling scales wide_tail_ms_per_row proportionally by s.more_rows.
        pb::CostTable tp3 = def;
        tp3.scale(ds41::tp3_cost::kThreeRanks);
        const float want_wt = 0.36f * static_cast<float>(ds41::tp3_cost::kThreeRanks.more_rows);
        REQUIRE(std::fabs(tp3.wide_tail_ms_per_row - want_wt) < 1e-5f);
    }

    // 3. Concurrency simulator across C = 1, 4, 16, 32, 64, 128:
    //    - Old steep wide_tail (0.80 ms/row) vs calibrated Ring4 wide_tail (0.36 ms/row).
    //    - True measured Ring4 step time: ~235 ms at M=192 + 0.36 ms/row above 192 + 25 ms tiled draft.
    pb::CostTable old_wide = wide_c;
    old_wide.wide_tail_ms_per_row = 0.80f;

    auto make_geom = [](int B, int K, float p) {
        Surv s(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(K), 0.0f));
        for (int i = 0; i < B; ++i) {
            float cum = 1.0f;
            for (int d = 0; d < K; ++d) {
                cum *= p;
                s[static_cast<size_t>(i)][static_cast<size_t>(d)] = cum;
            }
        }
        return s;
    };

    // 3a. C = 1, 4, 16, 32, 64 at default cap=192: calibrated table is 100% bit-identical to old table!
    for (int B : {1, 4, 16, 32, 64}) {
        const int K = (B <= 16) ? 5 : 3;
        for (float p : {0.20f, 0.55f, 0.78f, 0.90f}) {
            const Surv s = make_geom(B, K, p);
            pb::CostTable old192 = def;
            old192.wide_tail_ms_per_row = 0.80f;
            const auto p_new = pb::plan(s, K, 192, 1024.0f, 0ULL, def.with_sunk_draft_body_rows(B * K), false, nullptr, 192);
            const auto p_old = pb::plan(s, K, 192, 1024.0f, 0ULL, old192.with_sunk_draft_body_rows(B * K), false, nullptr, 192);
            REQUIRE(p_new.rows == p_old.rows && p_new.drafts == p_old.drafts && p_new.step_ms == p_old.step_ms);
        }
    }

    // 3b. C = 128 wide (cap=512, K=3): calibrated 0.36 ms/row unlocks M = 384..512 on prose/hetero/code
    //     without over-allocating on low-accept p=0.20!
    {
        const pb::CostTable sunk_new = wide_c.with_sunk_draft_body_rows(128 * 3);
        const pb::CostTable sunk_old = old_wide.with_sunk_draft_body_rows(128 * 3);
        auto true_tps = [](const pb::Plan& pl) {
            const double fwd = (pl.rows <= 192)
                ? (119.6 + 0.80 * std::max(0, pl.rows - 64) + 13.0 * (pl.rows / 192.0))
                : (235.0 + 0.36 * (pl.rows - 192));
            return 1000.0 * static_cast<double>(pl.expected) / (fwd + 25.0);
        };

        // Low-accept random (p=0.20): stays roots-only M=128 (zero over-allocation!).
        const auto r_new = pb::plan(make_geom(128, 3, 0.20f), 3, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(r_new.rows == 128);

        // Prose (p=0.68): lifts from M=256 -> M=512 with >8% true tok/s gain!
        const Surv prose128 = make_geom(128, 3, 0.68f);
        const auto pr_old = pb::plan(prose128, 3, 512, 1024.0f, 0ULL, sunk_old, false, nullptr, 512);
        const auto pr_new = pb::plan(prose128, 3, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(pr_old.rows == 256 && pr_new.rows == 512);
        REQUIRE(true_tps(pr_new) > true_tps(pr_old) * 1.08);

        // Heterogeneous spread (p in [0.40, 0.95] across 128 slots): lifts from M=288 -> M=384 (>5% gain!).
        Surv hetero128(128, std::vector<float>(3, 0.0f));
        for (int i = 0; i < 128; ++i) {
            const float p = 0.40f + 0.55f * static_cast<float>(i) / 127.0f;
            float cum = 1.0f;
            for (int d = 0; d < 3; ++d) { cum *= p; hetero128[static_cast<size_t>(i)][static_cast<size_t>(d)] = cum; }
        }
        const auto h_old = pb::plan(hetero128, 3, 512, 1024.0f, 0ULL, sunk_old, false, nullptr, 512);
        const auto h_new = pb::plan(hetero128, 3, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(h_new.rows >= 384 && h_new.rows > h_old.rows);
        REQUIRE(true_tps(h_new) > true_tps(h_old) * 1.05);

        // Code (p=0.85) & high-accept (p=0.92): reaches M=512 (~1,087..1,209 tok/s).
        const auto c_old = pb::plan(make_geom(128, 3, 0.85f), 3, 512, 1024.0f, 0ULL, sunk_old, false, nullptr, 512);
        const auto c_new = pb::plan(make_geom(128, 3, 0.85f), 3, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(c_old.rows == 384 && c_new.rows == 512);
        REQUIRE(true_tps(c_new) > true_tps(c_old) * 1.08);
        const auto hi_new = pb::plan(make_geom(128, 3, 0.92f), 3, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(hi_new.rows == 512 && true_tps(hi_new) > 1150.0);
    }

    // 3c. C = 64 wide (max_slots=128 -> decode_max_m=512, K=5): prose & code lift cleanly into M=320..384!
    {
        const pb::CostTable sunk_new = wide_c.with_sunk_draft_body_rows(64 * 5);
        const pb::CostTable sunk_old = old_wide.with_sunk_draft_body_rows(64 * 5);
        const auto c64_old = pb::plan(make_geom(64, 5, 0.85f), 5, 512, 1024.0f, 0ULL, sunk_old, false, nullptr, 512);
        const auto c64_new = pb::plan(make_geom(64, 5, 0.85f), 5, 512, 1024.0f, 0ULL, sunk_new, false, nullptr, 512);
        REQUIRE(c64_old.rows == 256 && c64_new.rows == 384);
    }
}

} // namespace

int main() {
    test_matches_exhaustive_search();
    test_deterministic_and_fair();
    test_edges();
    test_step_at_17_rows();
    test_cost_table();
    test_tail_slope();
    test_wide_batches();
    test_accept_probability();
    test_sweep_covers_sizes();
    test_env();
    test_three_rank_prices();
    test_no_finish_weight_is_the_old_plan();
    test_finish_weights();
    test_straggler_gets_the_rows();
    test_weighted_plan_matches_exhaustive_search();
    test_uneven_round_ends_sooner();
    test_finish_weight_env();
    test_sunk_draft_cost_and_multitile();
    test_greedy_depth_calibrator();
    test_c16_intermediate_buckets_and_cliffs();
    test_c16_prose_and_code_replay_simulation();
    test_wide_tail_calibration_and_concurrency_simulator();
    std::puts("test_profiled_budget_host: OK");
    return 0;
}
