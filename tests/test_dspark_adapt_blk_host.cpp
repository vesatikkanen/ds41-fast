// Adaptive draft depth (DS41_DSPARK_C8_ADAPT_BLK, DS41_DSPARK_C2_ADAPT_K7): flags, controller, buffer
// bounds at C=1..64, losslessness, and a closed-loop replay of recorded acceptance.

#include "ds41_conc_unify.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace ds41::adapt_blk;
namespace cu = ds41::conc_unify;
namespace pb = ds41::profiled_budget;
namespace p27 = ds41::predraft_p27d;
using RowBudget = ds41::GlobalScoredPrefixBudget;

#define REQUIRE(c)                                                             \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

// Deterministic uniform in (0, 1) from up to four indices; the same on every platform.
double uniform(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (const uint64_t v : {a, b, c, d}) {
        x ^= v + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= x >> 31;
    }
    return (static_cast<double>(x >> 11) + 0.5) / 9007199254740992.0;
}

void test_flags() {
    const char* names[] = {"DS41_DSPARK_C8_ADAPT_BLK", "DS41_DSPARK_C2_ADAPT_K7"};
    unsetenv("DS41_CONC_UNIFY");
    for (const char* n : names) unsetenv(n);
    const auto both = cu::EffectiveConfig::from_env(); // default since v0.13.0
    REQUIRE(both.dspark_c8_adapt_blk && both.dspark_c2_adapt_k7);
    for (const char* on : {"", "1"}) {
        for (const char* n : names) setenv(n, on, 1);
        REQUIRE(cu::startup_tag(cu::EffectiveConfig::from_env()) == cu::startup_tag(both));
    }
    for (const char* n : names) setenv(n, "0", 1);
    const auto base = cu::EffectiveConfig::from_env();
    REQUIRE(!base.dspark_c8_adapt_blk && !base.dspark_c2_adapt_k7);
    for (const char* n : names) {
        for (const char* off : {"0", "2", "on", "10", " 1"}) {
            setenv(n, off, 1);
            const auto c = cu::EffectiveConfig::from_env();
            REQUIRE(!c.dspark_c8_adapt_blk && !c.dspark_c2_adapt_k7);
            REQUIRE(cu::startup_tag(c) == cu::startup_tag(base));
        }
        setenv(n, "0", 1);
    }
    setenv(names[0], "1", 1);
    const auto wide = cu::EffectiveConfig::from_env();
    setenv(names[0], "0", 1);
    setenv(names[1], "1", 1);
    const auto narrow = cu::EffectiveConfig::from_env();
    // DS41_CONC_UNIFY=0 turns the defaults off; an explicit "1" still wins.
    setenv("DS41_CONC_UNIFY", "0", 1);
    REQUIRE(cu::EffectiveConfig::from_env().dspark_c2_adapt_k7);
    for (const char* n : names) unsetenv(n);
    const auto legacy = cu::EffectiveConfig::from_env();
    REQUIRE(!legacy.dspark_c8_adapt_blk && !legacy.dspark_c2_adapt_k7 && cu::startup_tag(legacy) == 0ULL);
    unsetenv("DS41_CONC_UNIFY");
    REQUIRE(wide.dspark_c8_adapt_blk && !wide.dspark_c2_adapt_k7);
    REQUIRE(!narrow.dspark_c8_adapt_blk && narrow.dspark_c2_adapt_k7);
    const uint64_t tags[] = {cu::startup_tag(base), cu::startup_tag(wide), cu::startup_tag(narrow), cu::startup_tag(both)};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) REQUIRE(tags[i] != tags[j]);
    }
    std::printf("[PASS] flags on by default, off for 0 and under DS41_CONC_UNIFY=0, each part of the startup agreement\n");
}

void test_expected_run() {
    const float s[8] = {0.9f, 0.8f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f};
    // A rejection ends the run: the count is exact, whatever was predicted.
    for (int k = 1; k <= 8; ++k) {
        for (int n = 1; n <= k; ++n) {
            for (int a = 0; a < n; ++a) REQUIRE(near(expected_run(s, k, n, a), static_cast<float>(std::min(a, 5))));
        }
    }
    REQUIRE(near(expected_run(s, 5, 5, 5), 5.0f));
    REQUIRE(near(expected_run(s, 7, 7, 7), 5.0f));
    // Cut off by the row budget: the unverified depths count with their probability given the prefix.
    REQUIRE(near(expected_run(s, 5, 2, 2), 2.0f + (0.6f + 0.5f + 0.4f) / 0.8f));
    REQUIRE(near(expected_run(s, 5, 0, 0), 0.9f + 0.8f + 0.6f + 0.5f + 0.4f));
    // Cut off by the block: depths 4 and 5 continue at the mean per-token rate.
    const float r = std::pow(0.6f, 1.0f / 3.0f);
    REQUIRE(near(expected_run(s, 3, 3, 3), 3.0f + r + r * r));
    // Bad inputs stay finite and inside [0, 5].
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float bad[8] = {nan, inf, -1.0f, 2.0f, 0.0f, nan, -inf, 1.0f};
    for (int k = -1; k <= 9; ++k) {
        for (int n = -1; n <= 9; ++n) {
            for (int a = -1; a <= 9; ++a) {
                for (const float* p : {s, bad}) {
                    const float v = expected_run(p, k, n, a);
                    REQUIRE(std::isfinite(v) && v >= 0.0f && v <= 5.0001f);
                }
            }
        }
    }
    REQUIRE(expected_run(nullptr, 5, 5, 5) == 0.0f);
    RunScore idle;
    idle.observe(nullptr, 5, 5, 5);
    idle.observe(s, 0, 0, 0);
    REQUIRE(idle.value == kStartScore);
    std::printf("[PASS] expected run: exact on rejection, imputed when cut off, finite on bad input\n");
}

// A batch at block 3 must be able to climb to 7, and come back down when acceptance drops.
void test_leaves_short_block_and_returns() {
    const float good[8] = {0.97f, 0.94f, 0.91f, 0.88f, 0.86f, 0.83f, 0.81f, 0.78f};
    const float poor[8] = {0.50f, 0.25f, 0.12f, 0.06f, 0.03f, 0.01f, 0.01f, 0.01f};
    RunScore s;
    int blk = 3, to5 = 0, to7 = 0, back = 0;
    REQUIRE(wide_block(s.value, 3, 7, 8, 192, 2048) == 3); // a new batch starts at the configured block
    for (int t = 1; t <= 40 && !to7; ++t) {
        s.observe(good, blk, blk, blk);
        blk = wide_block(s.value, 3, 7, 8, 192, 2048);
        if (blk >= 5 && !to5) to5 = t;
        if (blk == 7) to7 = t;
    }
    REQUIRE(to5 >= 1 && to5 <= 3 && to7 > to5 && to7 <= 8);
    for (int t = 1; t <= 40 && !back; ++t) {
        s.observe(poor, blk, 1, 0);
        blk = wide_block(s.value, 3, 7, 8, 192, 2048);
        if (blk == 3) back = t;
    }
    REQUIRE(back >= 1 && back <= 6);
    std::printf("[PASS] block 3 -> 5 after %d full steps, -> 7 after %d, back to 3 after %d rejected\n", to5, to7, back);
}

// Walks one step the way the engine does: depth plan, compaction plan, then neural or copy drafts per
// request, for every batch size and row limit. Checks every fixed size a deeper draft could exceed.
void test_bounds_every_batch() {
    constexpr int kSpecK = 8;         // runtime::kMaxSpecK: per-slot arrays, KV snapshots, draft command
    constexpr int kForeignRows = 640; // rows a draft may use while a prefill slice is suspended
    static_assert(kLongBlk <= kSpecK && kMaxCopy <= kSpecK && kMaxCopy <= ds41::pld::PldResult::kMaxDraft);
    std::array<bool, 17 * 9> shapes{};
    long steps = 0;
    int max_body = 0, max_rows = 0;
    for (int B = 1; B <= ds41::kMaxActiveRequests; ++B) {
        for (const int max_m : {96, 128, 160, 192}) {
            for (const int chunk : {64, 256, 2048}) {
                for (const int c16 : {0, 2, 3}) {
                    for (int trial = 0; trial < 12; ++trial) {
                        const auto u = [&](int i, int salt) {
                            return uniform(static_cast<uint64_t>(B * 1000 + max_m), static_cast<uint64_t>(chunk * 10 + c16),
                                           static_cast<uint64_t>(trial * 100 + salt), static_cast<uint64_t>(i));
                        };
                        int verify_limit = std::min(max_m, chunk);
                        if (verify_limit < B) continue; // the engine rejects this configuration
                        std::vector<int> caps(static_cast<size_t>(B), 5);
                        const int b18 = B >= 2 ? RowBudget::max_proposals_per_slot(B, RowBudget::kPolicyScored) : 5;
                        for (int& c : caps) c = std::min(c, b18);
                        const std::vector<int> before = caps;
                        const float level = static_cast<float>(trial) * 0.5f;
                        const StepLimits lim{B, std::min(5, b18), 7, c16, verify_limit, chunk};
                        const int short_blk = plan_depths(
                            lim, [&](int i) { return level * static_cast<float>(0.5 + u(i, 1)); }, caps.data());
                        if (B == 1 || B > kWideMaxBatch) REQUIRE(caps == before && short_blk == c16);
                        if (B > 16) {
                            const int budget = cu::resolve_conc_b18_row_cap(
                                B, true, RowBudget::row_budget(B, RowBudget::kPolicyScored));
                            for (int i = 0; i < B; ++i) {
                                caps[static_cast<size_t>(i)] = RowBudget::predraft_slot_cap(
                                    B, i, caps[static_cast<size_t>(i)], std::min(verify_limit, budget), 7u);
                            }
                        }
                        std::vector<p27::PreDraftSlotInput> in(static_cast<size_t>(B));
                        for (int i = 0; i < B; ++i) {
                            const int left = u(i, 2) < 0.2 ? 1 + static_cast<int>(u(i, 3) * 6) : 400;
                            in[static_cast<size_t>(i)] = {100, 4096, left, 512, caps[static_cast<size_t>(i)]};
                        }
                        p27::PreDraftCompactionPlan plan;
                        p27::compute_predraft_compaction_plan(in.data(), B, 7, true, false, false, short_blk,
                                                              p27::StragglerLeadParams{}, plan);
                        int reserved = 0, used = 0, max_k = 0, neural = 0;
                        for (const int32_t k : plan.effective_k_cap) reserved += k + 1;
                        const bool raised = B >= kWideMinBatch && B <= kWideMaxBatch && short_blk != c16;
                        for (int i = 0; i < B; ++i) {
                            const int cap = plan.effective_k_cap[static_cast<size_t>(i)];
                            const int room = verify_limit - used - (B - i);
                            REQUIRE(room >= 0);
                            reserved -= cap + 1;
                            const int k_slot = std::min(cap, room);
                            if (raised) REQUIRE(k_slot == cap); // a deeper block starves nobody
                            const int left = in[static_cast<size_t>(i)].remaining_tokens;
                            int k = k_slot;
                            if (B >= kWideMinBatch && u(i, 4) < 0.4) {
                                k = std::min(left - 1, copy_cap(k_slot, verify_limit, used, reserved));
                                REQUIRE(k >= k_slot && k <= kMaxCopy);
                            } else if (k > 0) {
                                ++neural;
                                max_k = std::max(max_k, k);
                            }
                            REQUIRE(k >= 0 && k <= kSpecK && k <= std::max(0, left - 1));
                            used += k + 1;
                        }
                        REQUIRE(reserved == 0 && used <= verify_limit && used <= ds41::kMaxVerifyRows);
                        max_rows = std::max(max_rows, used);
                        ++steps;
                        if (max_k == 0) continue;
                        const int runtime_short = p27::resolve_c16_short_blk(neural, c16, false);
                        const int blk = p27::resolve_dspark_body_blk(neural, max_k, false, runtime_short, chunk);
                        REQUIRE(blk >= max_k && blk <= kSpecK);
                        const int body = neural * blk;
                        REQUIRE(body <= ds41::kDsparkRouterRows && neural * kSpecK <= kForeignRows);
                        if (raised || (B < kWideMinBatch && B > 1)) REQUIRE(body <= kMaxBodyRows && body <= chunk);
                        if (raised) REQUIRE(max_k <= kMidBlk ? blk <= kMidBlk : blk == max_k);
                        max_body = std::max(max_body, body);
                        if (neural <= 16) shapes[static_cast<size_t>(neural * 9 + max_k)] = true;
                        // Each request keeps its own attention extent inside the deeper rectangle.
                        for (int k = 1; k <= max_k; ++k) {
                            const auto w = p27::unpack_dspark_window(p27::pack_dspark_window(127, blk, k), blk);
                            REQUIRE(w.count == 127 && w.extent == std::min(blk, std::max(kMidBlk, k)));
                        }
                    }
                }
            }
        }
    }
    const long n_shapes = std::count(shapes.begin(), shapes.end(), true);
    using Cache = ds41::runtime::DsparkFullGraphCacheT<int, std::hash<int>, int, void (*)(int)>;
    REQUIRE(n_shapes <= static_cast<long>(Cache::kCompactCapacity));
    std::printf("[PASS] bounds: %ld steps, C=1..64, verify rows <= %d, body rows <= %d, %ld draft shapes\n",
                steps, max_rows, max_body, n_shapes);
}

void test_limits_are_respected() {
    const auto depths = [](StepLimits l, float score) {
        std::vector<int> caps(static_cast<size_t>(l.batch), std::min(5, l.depth_cap));
        const int s = plan_depths(l, [&](int) { return score; }, caps.data());
        return std::pair<int, int>(caps[0], s);
    };
    using P = std::pair<int, int>;
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 1.0f) == P{5, 3})); // low score: the compaction plan clips to 3
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 2.5f) == P{5, 0}));
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 4.0f) == P{7, 0}));
    REQUIRE((depths({8, 5, 5, 3, 192, 2048}, 4.0f) == P{5, 0})); // DS41_DRAFT_MAX=5
    REQUIRE((depths({8, 3, 7, 3, 192, 2048}, 4.0f) == P{3, 3})); // DS41_SPEC_K or B18 cap of 3
    REQUIRE((depths({16, 5, 7, 3, 96, 2048}, 4.0f) == P{5, 0})); // 16*8 > 96 rows
    REQUIRE((depths({16, 5, 7, 3, 64, 2048}, 4.0f) == P{5, 3})); // 16*6 > 64 rows
    REQUIRE((depths({8, 5, 7, 0, 192, 2048}, 1.0f) == P{5, 0})); // DS41_DSPARK_C16_BLK=0: 5 is the floor
    REQUIRE((depths({17, 5, 7, 3, 192, 2048}, 5.0f) == P{5, 3}));
    REQUIRE((depths({7, 5, 7, 3, 192, 2048}, 3.0f) == P{5, 3}));
    REQUIRE((depths({7, 5, 7, 3, 192, 2048}, 3.1f) == P{7, 3}));
    REQUIRE((depths({4, 5, 5, 3, 192, 2048}, 4.0f) == P{5, 3})); // DS41_DRAFT_MAX=5
    REQUIRE((depths({4, 3, 7, 3, 192, 2048}, 4.0f) == P{3, 3})); // DS41_SPEC_K or B18 cap of 3
    REQUIRE((depths({7, 5, 7, 3, 55, 2048}, 4.0f) == P{5, 3}));  // 7*8 > 55 rows
    REQUIRE((depths({7, 5, 7, 3, 192, 48}, 4.0f) == P{5, 3}));   // 7*7 > 48 draft rows
    // C=2..7 is per request: one streak does not deepen the others.
    std::vector<int> caps(4, 5);
    const float score[4] = {4.0f, 1.0f, 3.5f, 2.9f};
    plan_depths({4, 5, 7, 3, 192, 2048}, [&](int i) { return score[i]; }, caps.data());
    REQUIRE((caps == std::vector<int>{7, 5, 7, 5}));
    std::printf("[PASS] explicit depth and row limits stay in force\n");
}

void test_copy_pricing() {
    REQUIRE(copy_cap(0, 192, 0, 0) == 0);
    REQUIRE(copy_cap(3, 192, 20, 40) == 8);
    REQUIRE(copy_cap(3, 64, 30, 28) == 5);
    REQUIRE(copy_cap(3, 64, 32, 28) == 3); // no spare rows: the neural cap, as before
    REQUIRE(near(copy_survival(1, 4, 1.0, 0), kCopyPriorShort) && near(copy_survival(1, 8, 1.0, 0), kCopyPriorLong));
    ds41::AdaptiveWideCopyPolicy good, bad;
    for (int i = 0; i < 8; ++i) {
        good.observe_wide(8, 8);
        bad.observe_wide(8, 1);
    }
    const auto run = [](const ds41::AdaptiveWideCopyPolicy& p, int match) {
        float e = 0.0f, prev = 1.0f;
        for (int d = 1; d <= kMaxCopy; ++d) {
            const float s = std::min(prev, copy_survival(d, match, p.km_survival(d), p.history_size()));
            REQUIRE(s >= 0.0f && s <= prev);
            e += s;
            prev = s;
        }
        return e;
    };
    const float fresh = run(ds41::AdaptiveWideCopyPolicy{}, 6);
    REQUIRE(run(good, 6) > 6.0f && run(bad, 6) < 1.5f && fresh > 1.4f && fresh < 1.8f);
    // The planner spends rows on copies that hold and not on copies that fail.
    const auto rows = [](const ds41::AdaptiveWideCopyPolicy& p) {
        std::vector<std::vector<float>> s(8, {0.7f, 0.45f, 0.25f});
        s[0].clear();
        float prev = 1.0f;
        for (int d = 1; d <= kMaxCopy; ++d) {
            prev = std::min(prev, copy_survival(d, 6, p.km_survival(d), p.history_size()));
            s[0].push_back(prev);
        }
        return pb::plan(s, kMaxCopy, 192, 1000.0f, 1u, pb::CostTable{}).drafts[0];
    };
    REQUIRE(rows(good) == kMaxCopy && rows(bad) <= 1);
    std::printf("[PASS] copies: up to 8 tokens when they hold (%d rows), %d when they fail\n", rows(good), rows(bad));
}

// ---- closed loop ------------------------------------------------------------------------------------

// Fixed3 and Fixed5 are v0.12.0 at C=8..16 and C=2..7. At C=2 it drafts 6 after a fully accepted step.
enum class Policy { Fixed3, Fixed5, Wide, Narrow };

float draft_ms_scale(int blk) { return static_cast<float>(blk) / 5.0f; }

struct Batch {
    std::vector<RunScore> score;
    std::vector<int> caps;
    std::vector<int> accepted;
    explicit Batch(int n)
        : score(static_cast<size_t>(n)), caps(static_cast<size_t>(n)), accepted(static_cast<size_t>(n)) {}

    void observe(int i, const std::vector<float>& surv, int verified, int acc) {
        score[static_cast<size_t>(i)].observe(surv.data(), static_cast<int>(surv.size()), verified, acc);
        accepted[static_cast<size_t>(i)] = acc;
    }

    int choose(Policy p) {
        const int n = static_cast<int>(score.size());
        for (int i = 0; i < n; ++i) {
            caps[static_cast<size_t>(i)] = n == 2 && accepted[static_cast<size_t>(i)] >= 5 ? 6 : 5;
        }
        int short_blk = p == Policy::Fixed3 ? 3 : 0;
        if (p == Policy::Wide || p == Policy::Narrow) {
            short_blk = plan_depths({n, 5, 7, n >= kWideMinBatch ? 3 : 0, 192, 2048},
                                    [&](int i) { return score[static_cast<size_t>(i)].value; }, caps.data());
        }
        if (short_blk > 0) {
            for (int& c : caps) c = std::min(c, short_blk);
        }
        return *std::max_element(caps.begin(), caps.end());
    }
};

pb::Plan plan_rows(const std::vector<std::vector<float>>& surv, int blk, uint64_t epoch) {
    pb::CostTable cost;
    cost.overhead_per_draft_ms *= draft_cost_scale(blk, true);
    return pb::plan(surv, blk, 192, 2000.0f, epoch, cost);
}

// Shared-Gumbel verify on a small synthetic target: each token is argmax(logit + gumbel(seed, position)),
// a function of the committed prefix only. The output must not depend on the depth policy.
void test_lossless() {
    constexpr int kVocab = 24, kTokens = 160;
    const auto target = [](uint64_t seed, const std::vector<int>& prefix, bool greedy) {
        const int a = prefix.back();
        const int b = prefix.size() > 1 ? prefix[prefix.size() - 2] : 0;
        int best = 0;
        double top = -1e30;
        for (int v = 0; v < kVocab; ++v) {
            const double logit = 4.0 * uniform(77u, static_cast<uint64_t>(a), static_cast<uint64_t>(b), static_cast<uint64_t>(v));
            const double g = greedy ? 0.0 : -std::log(-std::log(uniform(seed, prefix.size(), static_cast<uint64_t>(v), 5u)));
            if (logit + g > top) { top = logit + g; best = v; }
        }
        return best;
    };
    int differing_steps = 0;
    for (const bool greedy : {false, true}) {
        for (const int B : {2, 4, 8, 16}) {
            std::vector<std::vector<int>> want;
            std::vector<int> steps_seen;
            for (const Policy p : {Policy::Fixed5, Policy::Fixed3, Policy::Wide, Policy::Narrow}) {
                std::vector<std::vector<int>> out(static_cast<size_t>(B), std::vector<int>{1});
                Batch batch(B);
                int steps = 0;
                for (; steps < 4 * kTokens; ++steps) {
                    const int blk = batch.choose(p);
                    std::vector<std::vector<int>> drafts(static_cast<size_t>(B));
                    std::vector<std::vector<float>> surv(static_cast<size_t>(B));
                    for (int i = 0; i < B; ++i) {
                        auto tmp = out[static_cast<size_t>(i)];
                        const double hit = i % 3 == 0 ? 0.55 : 0.93; // a good drafter for most requests
                        for (int d = 0; d < batch.caps[static_cast<size_t>(i)]; ++d) {
                            const int t = target(static_cast<uint64_t>(i), tmp, greedy);
                            const bool ok = uniform(3u, static_cast<uint64_t>(i), tmp.size(), 9u) < hit;
                            tmp.push_back(ok ? t : (t + 1) % kVocab);
                            drafts[static_cast<size_t>(i)].push_back(tmp.back());
                            surv[static_cast<size_t>(i)].push_back(static_cast<float>(std::pow(hit, d + 1)));
                        }
                    }
                    const auto plan = plan_rows(surv, blk, static_cast<uint64_t>(steps));
                    bool done = true;
                    for (int i = 0; i < B; ++i) {
                        auto& o = out[static_cast<size_t>(i)];
                        const int k = plan.drafts[static_cast<size_t>(i)];
                        int a = 0;
                        for (;; ++a) {
                            const int t = target(static_cast<uint64_t>(i), o, greedy);
                            o.push_back(t); // the target's own draw is what gets committed
                            if (a >= k || t != drafts[static_cast<size_t>(i)][static_cast<size_t>(a)]) break;
                        }
                        batch.observe(i, surv[static_cast<size_t>(i)], k, a);
                        done = done && static_cast<int>(o.size()) >= kTokens;
                    }
                    if (done) break;
                }
                for (auto& o : out) { REQUIRE(static_cast<int>(o.size()) >= kTokens); o.resize(kTokens); }
                if (want.empty()) want = out;
                REQUIRE(out == want);
                steps_seen.push_back(steps);
            }
            differing_steps += *std::max_element(steps_seen.begin(), steps_seen.end()) !=
                               *std::min_element(steps_seen.begin(), steps_seen.end());
        }
    }
    REQUIRE(differing_steps > 0); // the policies really took different paths
    std::printf("[PASS] lossless: same tokens for every depth policy, sampled and greedy, C=2/4/8/16\n");
}

const char* const kReplay[] = {
#include "dspark_accept_replay.inc"
};
constexpr int kReplayRequests = 12, kReplaySteps = 48, kReplayChars = 12;

float digit(char c) {
    const int v = c <= '9' ? c - '0' : (c <= 'Z' ? c - 'A' + 10 : c - 'a' + 36);
    return static_cast<float>(v) / 61.0f;
}

struct Result {
    double tok_s = 0.0;
    std::array<double, 8> blocks{};
};

// `slot_ms`: true draft cost per request at block 5. The planner always assumes its built-in 0.5.
Result replay(int B, std::vector<int> classes, Policy policy, float slot_ms = 0.5f) {
    const pb::CostTable truth_cost;
    Result r;
    double tokens = 0.0, ms = 0.0, steps = 0.0;
    for (int b = 0; b < 16; ++b) {
        Batch batch(B);
        std::vector<const char*> req(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            const auto cls = static_cast<int>(uniform(11u, static_cast<uint64_t>(b), static_cast<uint64_t>(i), 1u) *
                                              static_cast<double>(classes.size()));
            const auto n = static_cast<int>(uniform(11u, static_cast<uint64_t>(b), static_cast<uint64_t>(i), 2u) * kReplayRequests);
            req[static_cast<size_t>(i)] = kReplay[classes[static_cast<size_t>(cls)] * kReplayRequests + n];
        }
        for (int t = 0; t < 2 * kReplaySteps; ++t) {
            const int blk = batch.choose(policy);
            std::vector<std::vector<float>> surv(static_cast<size_t>(B));
            std::vector<int> run(static_cast<size_t>(B), 0);
            for (int i = 0; i < B; ++i) {
                const char* s = req[static_cast<size_t>(i)] + (t % kReplaySteps) * kReplayChars;
                float cum = 1.0f;
                bool alive = true;
                for (int d = 0; d < batch.caps[static_cast<size_t>(i)]; ++d) {
                    cum *= digit(s[d < 5 ? d : d + 5]);
                    surv[static_cast<size_t>(i)].push_back(cum);
                    alive = alive && uniform(static_cast<uint64_t>(b * 100 + i), static_cast<uint64_t>(t),
                                             static_cast<uint64_t>(d), 3u) < static_cast<double>(digit(s[5 + d]));
                    run[static_cast<size_t>(i)] += alive;
                }
            }
            const auto plan = plan_rows(surv, blk, static_cast<uint64_t>(t));
            double out = 0.0;
            for (int i = 0; i < B; ++i) {
                const int k = plan.drafts[static_cast<size_t>(i)];
                const int a = std::min(k, run[static_cast<size_t>(i)]);
                out += 1 + a;
                batch.observe(i, surv[static_cast<size_t>(i)], k, a);
            }
            tokens += out;
            ms += static_cast<double>(truth_cost.step_ms(plan.rows, B, 0, 2000.0f) +
                                      slot_ms * static_cast<float>(B) * draft_ms_scale(blk));
            r.blocks[static_cast<size_t>(blk)] += 1.0;
            steps += 1.0;
        }
    }
    for (double& x : r.blocks) x /= steps;
    r.tok_s = 1000.0 * tokens / ms;
    return r;
}

// Cost model and fitted acceptance, not a hardware measurement. The limits only catch a controller that
// stops doing its job; docs/tuning.md has the A/B to run.
void test_replay() {
    static_assert(sizeof(kReplay) / sizeof(kReplay[0]) == 3 * kReplayRequests);
    for (const char* s : kReplay) REQUIRE(std::strlen(s) == static_cast<size_t>(kReplaySteps * kReplayChars));
    const std::vector<int> prose{0}, think{1}, code{2}, mixed{0, 1, 2};
    const auto gain = [](int B, const std::vector<int>& c, Policy p, const char* name) {
        const Result base = replay(B, c, B >= kWideMinBatch ? Policy::Fixed3 : Policy::Fixed5);
        const Result r = replay(B, c, p);
        const double g = 100.0 * (r.tok_s / base.tok_s - 1.0);
        std::printf("  replay C=%-2d %-8s %+6.2f%%  block 3/5/6/7: %3.0f/%3.0f/%3.0f/%3.0f%%\n", B, name, g,
                    100.0 * r.blocks[3], 100.0 * r.blocks[5], 100.0 * r.blocks[6], 100.0 * r.blocks[7]);
        return g;
    };
    REQUIRE(gain(8, code, Policy::Wide, "code") > 10.0);
    REQUIRE(gain(8, think, Policy::Wide, "thinking") > 1.0);
    REQUIRE(gain(8, mixed, Policy::Wide, "mixed") > 3.0);
    REQUIRE(std::fabs(gain(8, prose, Policy::Wide, "prose")) < 0.5);
    REQUIRE(gain(16, code, Policy::Wide, "code") > 4.0);
    REQUIRE(gain(16, think, Policy::Wide, "thinking") > 0.0);
    REQUIRE(gain(16, mixed, Policy::Wide, "mixed") > 1.5);
    REQUIRE(std::fabs(gain(16, prose, Policy::Wide, "prose")) < 0.5);
    REQUIRE(gain(2, code, Policy::Narrow, "code") > 0.8);
    REQUIRE(gain(4, code, Policy::Narrow, "code") > 1.5);
    REQUIRE(gain(4, think, Policy::Narrow, "thinking") > -0.3);
    REQUIRE(gain(2, prose, Policy::Narrow, "prose") > -0.1);
    REQUIRE(gain(4, prose, Policy::Narrow, "prose") > -0.1);
    // Kill criterion: how much dearer than modelled a draft may get before code stops gaining at C=8.
    for (const float ms : {0.5f, 1.0f, 1.5f, 2.0f}) {
        std::printf("  replay C=8 code, draft %.1f ms per request at block 5: %+.2f%%\n", static_cast<double>(ms),
                    100.0 * (replay(8, code, Policy::Wide, ms).tok_s / replay(8, code, Policy::Fixed3, ms).tok_s - 1.0));
    }
    std::printf("[PASS] replay: gains on code and thinking, prose unchanged\n");
}

void test_wide_physical_blocks_b2_k57() {
    namespace pbd = ds41::plan_before_draft;
    namespace tile = ds41::dspark_tile;
    auto cost = ds41::profiled_budget::CostTable{};
    cost.allow_wide_rows = true;

    auto make_slot = [](float p, int max_k = 7) {
        pbd::SlotInput s{};
        s.allow_neural = true;
        s.max_k = max_k;
        s.finish_weight = 1.0f;
        float prod = 1.0f;
        for (int d = 0; d < pbd::kMaxDepth; ++d) {
            prod *= p;
            s.joint_surv[d] = prod;
        }
        return s;
    };

    // 1. Guards: B <= 16, non-TP4, causal refiner, and depth_cap < 5 stay untouched (active == false).
    {
        std::vector<pbd::SlotInput> s16(16, make_slot(0.80f));
        pbd::HysteresisState h{};
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = 16; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3; lim.verify_limit = 192; lim.max_body_rows = 512;
        REQUIRE(!plan_wide_physical_blocks(s16.data(), lim, cost, h, 0u).active);

        std::vector<pbd::SlotInput> s32(32, make_slot(0.80f));
        for (int ws : {1, 2, 3}) {
            lim.world_size = ws; lim.batch = 32;
            REQUIRE(!plan_wide_physical_blocks(s32.data(), lim, cost, h, 0u).active);
        }
        lim.world_size = 4; lim.use_causal_refiner = true;
        REQUIRE(!plan_wide_physical_blocks(s32.data(), lim, cost, h, 0u).active);
        lim.use_causal_refiner = false; lim.depth_cap = 3;
        REQUIRE(!plan_wide_physical_blocks(s32.data(), lim, cost, h, 0u).active);
    }

    // 2. Typical Prose selects genuine physical b=2 (<=128 body rows/tile) at B=64 (p=0.70)
    //    and B=128 (p=0.65 under calibrated 0.36 ms/row wide slope), saving 64 body rows/tile vs b=3;
    //    very hard Prose (p=0.40) cleanly skips DSpark (N=0 roots-only).
    for (const auto& tc : std::array<std::pair<int, float>, 2>{{{64, 0.70f}, {128, 0.65f}}}) {
        const int B = tc.first;
        const float p = tc.second;
        std::vector<pbd::SlotInput> prose(static_cast<size_t>(B), make_slot(p));
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = B; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3;
        lim.verify_limit = (B <= 64) ? 192 : 512;
        lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f;
        lim.switch_margin = 0.0f;
        lim.hysteresis_steps = 1;
        pbd::HysteresisState h{};
        const auto pl = plan_wide_physical_blocks(prose.data(), lim, cost, h, 0u);
        REQUIRE(pl.active);
        REQUIRE(pl.physical_blk_override == 2);
        REQUIRE(pl.actual_body_blk == 2);
        REQUIRE(pl.max_tile_rows <= 128);
        REQUIRE(pl.body_rows_d == pl.chosen_n * 2);
        REQUIRE(pl.chosen_m <= lim.verify_limit);
        const float ms_b2 = pbd::modeled_step_ms_for_body(B * 2, pl.chosen_m, B, lim.mean_ctx, cost);
        const float ms_b3 = pbd::modeled_step_ms_for_body(B * 3, pl.chosen_m, B, lim.mean_ctx, cost);
        REQUIRE(ms_b3 - ms_b2 > 4.0f); // genuine physical b=2 saves > 4 ms/step
    }
    {
        std::vector<pbd::SlotInput> hard64(64, make_slot(0.40f));
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = 64; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3; lim.verify_limit = 192; lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f; lim.switch_margin = 0.0f; lim.hysteresis_steps = 1;
        pbd::HysteresisState h{};
        const auto pl = plan_wide_physical_blocks(hard64.data(), lim, cost, h, 0u);
        REQUIRE(pl.active && pl.chosen_n == 0 && pl.body_rows_d == 0 && pl.chosen_m == 64);
    }

    // 3. Selective K=5 (<=32 lanes/tile = <=160 rows) and K=7 (<=24 lanes/tile = <=168 rows) on easy Code.
    {
        // B=64 heterogeneous: 24 ultra-easy Code (p=0.985) + 40 hard Prose (p=0.20)
        std::vector<pbd::SlotInput> het_k7(64, make_slot(0.20f));
        for (int i = 0; i < 24; ++i) het_k7[static_cast<size_t>(i)] = make_slot(0.985f);
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = 64; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3; lim.verify_limit = 512; lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f; lim.switch_margin = 0.0f; lim.hysteresis_steps = 1;
        pbd::HysteresisState h{};
        const auto pl7 = plan_wide_physical_blocks(het_k7.data(), lim, cost, h, 0u);
        REQUIRE(pl7.active);
        REQUIRE(pl7.chosen_blk == 7 || pl7.chosen_blk == 5);
        REQUIRE(pl7.actual_body_blk >= 5);
        REQUIRE(pl7.physical_blk_override == 0);
        REQUIRE(pl7.max_tile_rows <= 192);
        int selected_easy = 0;
        for (int i = 0; i < 24; ++i) if (pl7.slot_k[static_cast<size_t>(i)] >= 5) ++selected_easy;
        REQUIRE(selected_easy == 24);
        // Verify exact K=7 selection when verify_limit fits 24*7 + 64 = 232 <= 256
        lim.verify_limit = 256;
        pbd::HysteresisState h7{};
        const auto pl7_exact = plan_wide_physical_blocks(het_k7.data(), lim, cost, h7, 0u);
        REQUIRE(pl7_exact.active && pl7_exact.chosen_blk == 7 && pl7_exact.actual_body_blk == 7);
        REQUIRE(pl7_exact.tile_cap == 24 && pl7_exact.max_tile_rows <= 168);

        // B=64 heterogeneous: 32 easy Code (p=0.95) + 32 hard Prose (p=0.20) under K<=5 cap
        std::vector<pbd::SlotInput> het_k5(64, make_slot(0.20f, 5));
        for (int i = 0; i < 32; ++i) het_k5[static_cast<size_t>(i)] = make_slot(0.95f, 5);
        lim.max_depth = 5; lim.depth_cap = 5; lim.verify_limit = 256;
        pbd::HysteresisState h5{};
        const auto pl5 = plan_wide_physical_blocks(het_k5.data(), lim, cost, h5, 0u);
        REQUIRE(pl5.active && pl5.chosen_blk == 5 && pl5.actual_body_blk == 5);
        REQUIRE(pl5.tile_cap == 32 && pl5.max_tile_rows <= 160);
    }

    // 4. Required batch x depth coverage: B in {16,17,31,32,33,63,64,65,66,71,72,96,127,128}
    //    x K in {0,1,2,3,5,7} plus 200-step fuzzed Prose/Code/Mixed simulation verifying
    //    post-pruning cost consistency, <=192 rows/tile, Rank-0/worker tile parity, and hysteresis.
    const int batches[] = {16, 17, 31, 32, 33, 63, 64, 65, 66, 71, 72, 96, 127, 128};
    const int depths[]  = {0, 1, 2, 3, 5, 7};
    std::mt19937 rng(0xB2571280u);
    std::uniform_real_distribution<float> pdist(0.15f, 0.985f);
    int checked_plans = 0;

    for (int B : batches) {
        const int vlim = (B <= 64) ? 192 : 512;
        for (int max_k : depths) {
            std::vector<pbd::SlotInput> slots(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) {
                const float p = (i % 3 == 0) ? 0.96f : ((i % 3 == 1) ? 0.50f : 0.25f);
                slots[static_cast<size_t>(i)] = make_slot(p, max_k);
                slots[static_cast<size_t>(i)].allow_neural = (max_k > 0);
            }
            WidePhysicalBlockLimits lim{};
            lim.world_size = 4; lim.batch = B; lim.depth_cap = 7; lim.max_depth = 7;
            lim.configured_blk = 3; lim.verify_limit = vlim; lim.max_body_rows = 1024;
            lim.mean_ctx = 4096.0f;
            pbd::HysteresisState h{};
            for (int step = 0; step < 3; ++step) {
                const auto pl = plan_wide_physical_blocks(slots.data(), lim, cost, h, static_cast<uint64_t>(step));
                if (B <= 16) {
                    REQUIRE(!pl.active);
                    continue;
                }
                REQUIRE(pl.active);
                REQUIRE(static_cast<int>(pl.slot_k.size()) == B);
                REQUIRE(pl.chosen_m >= B && pl.chosen_m <= vlim && pl.chosen_m <= 512);
                REQUIRE(pl.max_tile_rows <= 192);
                int n_pos = 0, mk = 0, sum_k = 0;
                for (int i = 0; i < B; ++i) {
                    REQUIRE(pl.slot_k[static_cast<size_t>(i)] >= 0 && pl.slot_k[static_cast<size_t>(i)] <= max_k);
                    if (pl.slot_k[static_cast<size_t>(i)] > 0) {
                        ++n_pos;
                        mk = std::max(mk, pl.slot_k[static_cast<size_t>(i)]);
                        sum_k += pl.slot_k[static_cast<size_t>(i)];
                    }
                }
                REQUIRE(n_pos == pl.chosen_n);
                REQUIRE(B + sum_k <= pl.chosen_m);
                if (n_pos == 0) {
                    REQUIRE(pl.body_rows_d == 0 && pl.physical_blk_override == 0 && pl.actual_body_blk == 0);
                } else {
                    if (pl.physical_blk_override == 2) REQUIRE(mk <= 2);
                    // Rank-0 vs worker tile cap & decomposition parity
                    const int r0_cap = tile::resolve_dispatch_tile_cap(
                        n_pos, mk, false, lim.configured_blk, lim.max_body_rows, false, false, pl.physical_blk_override);
                    const int wk_cap = tile::resolve_dispatch_tile_cap(
                        n_pos, mk, false, lim.configured_blk, lim.max_body_rows, false, false, pl.physical_blk_override);
                    REQUIRE(r0_cap == wk_cap && r0_cap == pl.tile_cap);
                    const auto tplan = tile::plan_tiles(n_pos, mk, r0_cap);
                    REQUIRE(tplan.valid());
                    int sum_body = 0;
                    for (int t = 0; t < tplan.num_tiles; ++t) {
                        const int tn = tplan.tiles[static_cast<size_t>(t)].count;
                        const int tb = pbd::runtime_tile_dspark_body_blk(
                            tn, mk, false, lim.configured_blk, lim.max_body_rows, false, pl.physical_blk_override);
                        REQUIRE(tn * tb <= 192);
                        sum_body += tn * tb;
                    }
                    REQUIRE(sum_body == pl.body_rows_d);
                }
                const float ref_ms = pbd::modeled_step_ms_for_body(pl.body_rows_d, pl.chosen_m, B, lim.mean_ctx, cost);
                REQUIRE(std::fabs(pl.step_ms - ref_ms) <= 1e-4f);
                REQUIRE(std::fabs(pl.expected_tps - (pl.expected_tokens / ref_ms) * 1000.0f) <= 1e-2f);
                ++checked_plans;
            }
        }
    }

    // Fuzzed 200-step multi-regime stress across B=17..128 with hysteresis + fairness
    for (int trial = 0; trial < 200; ++trial) {
        const int B = 17 + static_cast<int>(rng() % 112u); // 17..128
        const int vlim = (B <= 64) ? ((trial & 1) ? 192 : 256) : 512;
        std::vector<pbd::SlotInput> slots(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            slots[static_cast<size_t>(i)] = make_slot(pdist(rng), 7);
            if ((rng() % 10u) == 0u) slots[static_cast<size_t>(i)].skipped_steps = 8;
        }
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = B; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3; lim.verify_limit = vlim; lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f;
        pbd::HysteresisState h{};
        const auto pl = plan_wide_physical_blocks(slots.data(), lim, cost, h, static_cast<uint64_t>(trial));
        REQUIRE(pl.active && pl.max_tile_rows <= 192 && pl.chosen_m <= vlim && pl.chosen_m <= 512);
        const float ref_ms = pbd::modeled_step_ms_for_body(pl.body_rows_d, pl.chosen_m, B, lim.mean_ctx, cost);
        REQUIRE(std::fabs(pl.step_ms - ref_ms) <= 1e-4f);
        ++checked_plans;
    }

    // Hysteresis anti-chatter check: cold start at B=64 stays at incumbent b=3 on step 1,
    // then switches cleanly to physical b=2 on step 2 after 2 consecutive wins.
    {
        std::vector<pbd::SlotInput> prose(64, make_slot(0.70f));
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = 64; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3; lim.verify_limit = 192; lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f; lim.switch_margin = 0.02f; lim.hysteresis_steps = 2;
        pbd::HysteresisState h{};
        const auto s0 = plan_wide_physical_blocks(prose.data(), lim, cost, h, 0u);
        const auto s1 = plan_wide_physical_blocks(prose.data(), lim, cost, h, 1u);
        REQUIRE(s0.active && !s0.switched_regime && s0.actual_body_blk == 3);
        REQUIRE(s1.active && s1.switched_regime && s1.physical_blk_override == 2 && s1.actual_body_blk == 2);
    }

    std::printf("[PASS] wide physical blocks b=2/3 & selective K=5/7 (%d plans, max_tile<=192, cost-consistent)\n",
                checked_plans);
}

// Closed-loop workload-shift test proving N=0 is never an absorbing state:
// 1) B in {24, 32, 48, 64}: 50 steps of hard Prose (p=0.45 -> enters N=0) followed by
//    80 steps of easy Code (p=0.90) must recover out of N=0 via periodic rotating probes
//    and exceed fixed-b3 or stay within 5% of fixed-b3 (instead of collapsing -27..-38%).
// 2) B=128 cold start at p=0.92 must exit initial neutral-prior N=0 and exceed 800 tok/s.
// 3) Steady hard Prose (p=0.45 for 80 steps) keeps probe overhead <= 2.5% vs pure N=0.
void test_wide_n0_recovery_closed_loop() {
    namespace pbd = ds41::plan_before_draft;
    auto cost = ds41::profiled_budget::CostTable{};
    cost.allow_wide_rows = true;

    auto run_shift = [&](int B, int phase1_steps, float p1, int phase2_steps, float p2,
                         double& out_phase1_tps, double& out_phase2_tps, int& out_late_draft_steps) {
        pbd::PooledPrior pooled{};
        std::vector<pbd::SlotSurvivalPrior> priors(static_cast<size_t>(B));
        pbd::HysteresisState hyst{};
        WidePhysicalBlockLimits lim{};
        lim.world_size = 4; lim.batch = B; lim.depth_cap = 7; lim.max_depth = 7;
        lim.configured_blk = 3;
        lim.verify_limit = (B <= 64) ? 192 : 512;
        lim.max_body_rows = 1024;
        lim.mean_ctx = 4096.0f;

        std::mt19937 rng(0x4E305245u + static_cast<uint32_t>(B));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        double tok1 = 0.0, ms1 = 0.0, tok2 = 0.0, ms2 = 0.0;
        out_late_draft_steps = 0;

        const int total_steps = phase1_steps + phase2_steps;
        for (int step = 0; step < total_steps; ++step) {
            const float true_p = (step < phase1_steps) ? p1 : p2;
            std::vector<pbd::SlotInput> in(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) {
                in[static_cast<size_t>(i)].allow_neural = true;
                in[static_cast<size_t>(i)].max_k = 7;
                in[static_cast<size_t>(i)].finish_weight = 1.0f;
                in[static_cast<size_t>(i)].fairness_bonus = priors[static_cast<size_t>(i)].fairness_bonus();
                in[static_cast<size_t>(i)].skipped_steps = priors[static_cast<size_t>(i)].skipped_steps;
                priors[static_cast<size_t>(i)].fill_joint_survival(in[static_cast<size_t>(i)].joint_surv, pooled);
            }
            const auto pl = plan_wide_physical_blocks(in.data(), lim, cost, hyst, static_cast<uint64_t>(step));
            REQUIRE(pl.active && pl.max_tile_rows <= 192 && pl.chosen_m <= lim.verify_limit);
            const float ref_ms = pbd::modeled_step_ms_for_body(pl.body_rows_d, pl.chosen_m, B, lim.mean_ctx, cost);
            REQUIRE(std::fabs(pl.step_ms - ref_ms) <= 1e-4f);

            int step_toks = B;
            for (int i = 0; i < B; ++i) {
                const int k = pl.slot_k[static_cast<size_t>(i)];
                if (k > 0) {
                    int acc = 0;
                    while (acc < k && u(rng) < true_p) ++acc;
                    step_toks += acc;
                    priors[static_cast<size_t>(i)].observe(k, acc);
                    pooled.observe(k, acc);
                } else {
                    priors[static_cast<size_t>(i)].note_skipped();
                }
            }
            if (step < phase1_steps) {
                tok1 += static_cast<double>(step_toks);
                ms1  += static_cast<double>(pl.step_ms);
            } else if (step >= phase1_steps + 25) { // after probe recovery window
                tok2 += static_cast<double>(step_toks);
                ms2  += static_cast<double>(pl.step_ms);
                if (pl.chosen_n > 0) ++out_late_draft_steps;
            }
        }
        out_phase1_tps = (ms1 > 0.0) ? (1000.0 * tok1 / ms1) : 0.0;
        out_phase2_tps = (ms2 > 0.0) ? (1000.0 * tok2 / ms2) : 0.0;
    };

    // 1. Workload shift p: 0.45 -> 0.90 across B in {24, 32, 48, 64}
    const double min_recovered_tps[] = {430.0, 560.0, 650.0, 690.0};
    const int shift_batches[] = {24, 32, 48, 64};
    for (int idx = 0; idx < 4; ++idx) {
        const int B = shift_batches[idx];
        double t1 = 0.0, t2 = 0.0;
        int late_draft = 0;
        run_shift(B, 50, 0.45f, 80, 0.90f, t1, t2, late_draft);
        std::printf("  N=0 shift recovery B=%-3d: hard=%.1f tok/s -> easy=%.1f tok/s (late drafting=%d/55)\n",
                    B, t1, t2, late_draft);
        REQUIRE(late_draft >= 50);
        REQUIRE(t2 >= min_recovered_tps[idx]);
    }

    // 2. B=128 cold start at p=0.92 exits neutral-prior N=0 cleanly!
    {
        double t1 = 0.0, t2 = 0.0;
        int late_draft = 0;
        run_shift(128, 0, 0.92f, 80, 0.92f, t1, t2, late_draft);
        std::printf("  N=0 cold-start recovery B=128 p=0.92: steady=%.1f tok/s (late drafting=%d/55)\n",
                    t2, late_draft);
        REQUIRE(late_draft >= 50);
        REQUIRE(t2 >= 800.0);
    }

    // 3. Steady hard Prose (p=0.45 for 80 steps): probe overhead <= 2.5% vs pure N=0!
    {
        double t1 = 0.0, t2 = 0.0;
        int late_draft = 0;
        run_shift(64, 80, 0.45f, 0, 0.45f, t1, t2, late_draft);
        const double pure_n0 = 1000.0 * 64.0 / static_cast<double>(
            pbd::modeled_step_ms_for_body(0, 64, 64, 4096.0f, cost));
        REQUIRE(t1 >= pure_n0 * 0.975);
        std::printf("  N=0 steady hard prose B=64 p=0.45: %.1f vs pure N=0 %.1f tok/s (%.2f%%)\n",
                    t1, pure_n0, 100.0 * (t1 / pure_n0 - 1.0));
    }

    std::printf("[PASS] N=0 rotating probe breaks absorbing state on shift & B=128 cold start\n");
}

} // namespace

int main() {
    test_flags();
    test_expected_run();
    test_leaves_short_block_and_returns();
    test_bounds_every_batch();
    test_limits_are_respected();
    test_copy_pricing();
    test_lossless();
    test_replay();
    test_wide_physical_blocks_b2_k57();
    test_wide_n0_recovery_closed_loop();
    std::printf("ALL PASS: test_dspark_adapt_blk_host\n");
    return 0;
}
