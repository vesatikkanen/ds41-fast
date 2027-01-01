// ============================================================================
// tests/test_c1_opt_tree_host.cpp — joint T=0 depth + sibling planner
//   (DS41_C1_OPT_TREE, include/ds41_c1_opt_tree.hpp)
//
//   1. Flag parsing, startup digest, mismatch rejection between ranks.
//   2. Exact optimum: every plan is compared with enumeration of all (K, forks).
//   3. Row, fork and token limits; unusable inputs fall back to the shipped plan.
//   4. BINV=1: a plan is a pure function of request-local inputs, and the renewal
//      state it feeds back does not depend on other requests.
//   5. Lossless at T=0: a greedy chain decoded through the planned trees emits the
//      same tokens as plain decoding.
//   6. Monte Carlo: when outcomes follow the frozen model, the planner is faster
//      than the shipped depth rule + fixed fork gate.
//   7. Structured output: chains with p = 0.95..0.99 and K = 5..7 keep the shipped
//      plan, so they are never slower, and prose keeps its gain.
// ============================================================================
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_spec.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using ds41::c1::OptTreeConfig;
using ds41::c1::OptTreePlan;
using ds41::c1::plan_opt_tree;
using ds41::c1::TreeCostV2Config;
using ds41::c1::TreeRenewalState;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

namespace {

constexpr int kN = OptTreePlan::kMaxK;

struct Draft {
    int    k = 0;
    float  conf[kN]{};
    double p1[kN]{}, p2[kN]{};
    bool   ok[kN]{};
};

TreeCostV2Config cost_on() {
    TreeCostV2Config c{};
    c.enabled = true;
    c.canonicalize();
    return c;
}

Draft random_draft(std::mt19937_64& g) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Draft d;
    d.k = 1 + static_cast<int>(g() % kN);
    for (int j = 0; j < d.k; ++j) {
        const double r = u(g);
        d.p1[j] = r < 0.4 ? 1.0 - 0.05 * u(g) : 0.15 + 0.80 * u(g);
        d.p2[j] = (1.0 - d.p1[j]) * u(g);
        d.conf[j] = static_cast<float>(std::clamp(d.p1[j] + 0.4 * (u(g) - 0.5), 0.0, 1.0));
        d.ok[j] = g() % 8u != 0u;
    }
    return d;
}

bool same(const OptTreePlan& a, const OptTreePlan& b) {
    bool eq = a.valid == b.valid && a.k == b.k && a.num_forks == b.num_forks &&
        a.expected_emit == b.expected_emit && a.expected_ms == b.expected_ms;
    for (int i = 0; i < OptTreePlan::kMaxForks; ++i) eq = eq && a.fork_depth[i] == b.fork_depth[i];
    return eq;
}

void test_flag_and_digest() {
    unsetenv("DS41_C1_OPT_TREE");
    CHECK(OptTreeConfig::from_env().enabled, "default is on since v0.13.0");
    setenv("DS41_C1_OPT_TREE", "", 1);
    CHECK(OptTreeConfig::from_env().enabled, "empty counts as unset");
    for (const char* v : {"0", "2", "10", "true", "garbage"}) {
        setenv("DS41_C1_OPT_TREE", v, 1);
        CHECK(!OptTreeConfig::from_env().enabled, "any other value than \"1\" disables the planner");
        CHECK(OptTreeConfig::from_env().digest_u64() == 0ULL, "off leaves the startup digest unchanged");
    }
    setenv("DS41_C1_OPT_TREE", "1", 1);
    unsetenv("DS41_GREEDY_TREE_V2");
    const OptTreeConfig on = OptTreeConfig::from_env();
    unsetenv("DS41_C1_OPT_TREE");
    CHECK(on.enabled && on.greedy_tree_v2 && on.digest_u64() != 0ULL, "enabled W=4 digest is nonzero");
    const OptTreeConfig want_w4{true, false, true, true};
    CHECK(on.digest_u64() == want_w4.digest_u64(), "W=4 default digest is stable");
    setenv("DS41_GREEDY_TREE_V2", "0", 1);
    CHECK(OptTreeConfig::from_env(4).digest_u64() == OptTreeConfig{true}.digest_u64(), "V2=0 legacy digest is stable");
    unsetenv("DS41_GREEDY_TREE_V2");

    const auto rank = [](uint64_t digest) {
        ds41::StartupAgreement a{};
        a.abi_version        = 1u;
        a.world_size         = 4u;
        a.max_slots          = 64u;
        a.max_graph_m        = 64u;
        a.max_model_len      = 1048576u;
        a.kv_pool_tokens     = 20971520u;
        a.flags              = ds41::STARTUP_FLAG_BATCH_INVARIANT | ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 1u;
        a.pack_digest_u64    = 2u;
        a.engram_digest_u64  = 3u;
        a.binary_digest_u64  = digest;
        return a;
    };
    const uint64_t base = 0x1234ULL, tagged = base ^ on.digest_u64();
    std::string err;
    const ds41::StartupAgreement equal[4] = {rank(tagged), rank(tagged), rank(tagged), rank(tagged)};
    CHECK(ds41::verify_cluster_agreement(equal, 4, &err), err.c_str());
    const ds41::StartupAgreement mixed[4] = {rank(tagged), rank(tagged), rank(base), rank(tagged)};
    CHECK(!ds41::verify_cluster_agreement(mixed, 4, &err) && err.find("binary_digest") != std::string::npos,
          "one rank without the planner is rejected by the digest");
}

void test_exact_against_enumeration() {
    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(20261222u);
    int with_forks = 0, multi = 0;
    for (int it = 0; it < 20000; ++it) {
        const Draft d = random_draft(g);
        const int max_forks = static_cast<int>(g() % 5u);
        const int max_rows = 1 + static_cast<int>(g() % 9u);
        const double tps = 20.0 + static_cast<double>(g() % 1600u) * 0.1;
        const double kv = static_cast<double>(g() % 5u);
        const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, max_forks, max_rows, tps, cost, kv);
        if (!p.valid) { CHECK(false, "valid inputs give a plan"); return; }
        const double lam = tps * 0.001;
        double best = -1e300;
        const int rows = std::min(max_rows, OptTreePlan::kMaxM);
        for (int k = 0; k <= std::min(d.k, OptTreePlan::kMaxTreeK); ++k) {
            for (unsigned mask = 0; mask < (1u << k); ++mask) {
                double reach = 1.0, e = 1.0;
                int f = 0;
                bool legal = true;
                for (int j = 0; j < k; ++j) {
                    if (mask & (1u << j)) { e += reach * p.s[j]; ++f; legal = legal && d.ok[j]; }
                    reach *= p.q[j];
                    e += reach;
                }
                if (!legal || f > max_forks || 1 + k + f > rows) continue;
                best = std::max(best, e - lam * (cost.step_ms[1 + k] + kv + f * cost.sibling_ms));
            }
        }
        const double got = p.expected_emit - lam * p.expected_ms;
        if (std::fabs(got - best) > 1e-9) {
            std::fprintf(stderr, "case %d: plan %.12f, enumeration %.12f\n", it, got, best);
            CHECK(false, "plan is the enumerated optimum");
            return;
        }
        // The reported value must belong to the reported tree.
        double reach = 1.0, e = 1.0;
        for (int j = 0; j < p.k; ++j) {
            for (int f = 0; f < p.num_forks; ++f) if (p.fork_depth[f] == j) e += reach * p.s[j];
            reach *= p.q[j];
            e += reach;
        }
        CHECK(std::fabs(e - p.expected_emit) < 1e-9, "expected_emit describes the returned tree");
        CHECK(1 + p.k + p.num_forks <= rows && p.num_forks <= max_forks, "row and fork limits hold");
        for (int f = 0; f < p.num_forks; ++f) {
            CHECK(p.fork_depth[f] >= 0 && p.fork_depth[f] < p.k && d.ok[p.fork_depth[f]], "fork sits on a usable primary depth");
            for (int h = 0; h < f; ++h) CHECK(p.fork_depth[f] != p.fork_depth[h], "one sibling per depth");
        }
        with_forks += p.num_forks > 0;
        multi += p.num_forks > 1;
    }
    CHECK(with_forks > 1000 && multi > 100, "the random cases exercise single and multiple forks");
}

void test_limits_and_invalid_inputs() {
    const TreeCostV2Config cost = cost_on();
    Draft d;
    d.k = kN;
    for (int j = 0; j < kN; ++j) { d.conf[j] = 0.999f; d.p1[j] = 0.999; d.p2[j] = 0.0005; d.ok[j] = true; }
    const auto plan = [&](const Draft& x, int forks, int rows, double tps) {
        return plan_opt_tree(x.k, x.conf, x.p1, x.p2, x.ok, forks, rows, tps, cost);
    };
    CHECK(plan(d, 4, 192, 90.0).k == OptTreePlan::kMaxTreeK, "a certain chain uses all seven positions, M=8");
    CHECK(plan(d, 4, 1, 90.0).k == 0, "one row leaves only the bonus token");

    Draft flat = d; // an uncertain first token with a strong runner-up
    for (int j = 0; j < kN; ++j) { flat.conf[j] = 0.45f; flat.p1[j] = 0.50; flat.p2[j] = 0.45; }
    const OptTreePlan forked = plan(flat, 1, 8, 60.0);
    CHECK(forked.num_forks == 1 && forked.fork_depth[0] == 0, "the runner-up of an uncertain first token is verified");
    CHECK(plan(flat, 0, 8, 60.0).num_forks == 0, "no fork slot, no fork");
    CHECK(plan(flat, 1, 2, 60.0).num_forks == 0, "no row left for a sibling");
    Draft blocked = flat;
    for (bool& ok : blocked.ok) ok = false;
    CHECK(plan(blocked, 4, 8, 60.0).num_forks == 0, "unusable runner-ups are never planned");
    CHECK(!plan_opt_tree(4, flat.conf, flat.p1, flat.p2, nullptr, 4, 8, 60.0, cost).num_forks, "no mask, no forks");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double bad : {nan, inf, -0.1, 1.5}) {
        Draft x = flat; x.conf[2] = static_cast<float>(bad);
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad conf keeps the shipped planner");
        x = flat; x.p1[0] = bad;
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad p1 keeps the shipped planner");
        x = flat; x.p2[1] = bad;
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad p2 keeps the shipped planner");
    }
    for (const double bad : {nan, inf, 0.0, -5.0}) CHECK(!plan(flat, 1, 8, bad).valid, "bad hurdle keeps the shipped planner");
    CHECK(!plan(flat, 1, 0, 90.0).valid, "no rows");
    CHECK(!plan_opt_tree(0, flat.conf, flat.p1, flat.p2, flat.ok, 1, 8, 90.0, cost).valid, "no draft");
    CHECK(!plan_opt_tree(3, nullptr, flat.p1, flat.p2, flat.ok, 1, 8, 90.0, cost).valid, "no conf");
    Draft edge = flat; // exact 0 and 1 are legal probabilities
    edge.conf[0] = 1.0f; edge.p1[0] = 1.0; edge.p2[0] = 0.0; edge.conf[1] = 0.0f; edge.p1[1] = 0.0; edge.p2[1] = 1.0;
    const OptTreePlan e = plan(edge, 1, 8, 90.0);
    CHECK(e.valid && std::isfinite(e.expected_emit) && e.s[0] == 0.0, "0 and 1 stay finite");
}

// Greedy target: the next token is a hash of the position and the previous token.
int32_t target_next(uint64_t seed, int pos, int32_t prev) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(prev) << 32);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
    return static_cast<int32_t>(x % 50000u);
}

void test_lossless_and_request_local() {
    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(7u);
    int sibling_hits = 0, longest = 0;
    for (uint64_t req = 0; req < 40; ++req) {
        std::vector<int32_t> plain;
        for (int i = 0, prev = 1; i < 400; ++i) plain.push_back(prev = target_next(req, i, prev));

        TreeRenewalState st{}, twin{};
        st.reset(cost);
        twin.reset(cost);
        std::vector<int32_t> out;
        int32_t last = 1;
        while (out.size() < plain.size()) {
            Draft d = random_draft(g);
            const int base = static_cast<int>(out.size());
            int32_t prim[kN], sib[kN];
            int32_t prev = last;
            for (int j = 0; j < d.k; ++j) { // primary follows its own prefix; the runner-up is sometimes the target
                const int32_t t = target_next(req, base + j, prev);
                const unsigned r = static_cast<unsigned>(g() % 10u);
                prim[j] = r < 6u ? t : (t + 1) % 50000;
                sib[j] = r < 6u ? (t + 2) % 50000 : (r < 9u ? t : (t + 3) % 50000);
                prev = prim[j];
            }
            const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1 + static_cast<int>(req % 4u), 8,
                                                st.current_hurdle_tps(cost), cost);
            // Unrelated work between two calls must not change the plan.
            (void)plan_opt_tree(d.k, d.conf, d.p2, d.p1, d.ok, 4, 8, 150.0, cost);
            CHECK(same(p, plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1 + static_cast<int>(req % 4u), 8,
                                        twin.current_hurdle_tps(cost), cost)), "same request history, same plan");
            // Verify walk: each row's argmax depends only on its accepted prefix.
            int emitted = 0;
            bool stop = false;
            for (int j = 0; j <= p.k && !stop; ++j) {
                const int32_t t = target_next(req, base + j, last);
                out.push_back(t);
                ++emitted;
                last = t;
                stop = j == p.k || prim[j] != t;
                if (stop && j < p.k) {
                    for (int f = 0; f < p.num_forks; ++f) {
                        if (p.fork_depth[f] == j && sib[j] == t) { // sibling row yields one bonus token
                            last = target_next(req, base + j + 1, t);
                            out.push_back(last);
                            ++emitted;
                            ++sibling_hits;
                        }
                    }
                }
            }
            longest = std::max(longest, emitted);
            st.observe_step(cost, emitted, p.expected_emit, p.expected_ms, false);
            twin.observe_step(cost, emitted, p.expected_emit, p.expected_ms, false);
        }
        out.resize(plain.size());
        CHECK(out == plain, "planned trees emit the plain greedy tokens");
        CHECK(st.digest_u64() == twin.digest_u64() && st.current_bias_ratio(cost) == 1.0,
              "greedy steps leave the T>0 bias estimate alone");
    }
    CHECK(sibling_hits > 100 && longest > 4, "the walk used siblings and deep chains");
}

// DS41_GREEDY_LONG_DRAFTS: more drafts of the same block behind a plan that takes the first five.
void test_long_drafts() {
    using ds41::c1::extend_full_draft;
    unsetenv("DS41_GREEDY_TREE_V2");
    for (const int world : {1, 2, 3, 4}) {
        const bool resident = (world == 3 || world == 4);
        const OptTreeConfig base_w{true, false, world >= 2, resident};
        for (const char* v : {"", "0", "2", "true", "1"}) {
            setenv("DS41_GREEDY_LONG_DRAFTS", v, 1);
            const auto cfg = OptTreeConfig::from_env(world);
            const bool want = world <= 2 && (!*v || std::string(v) == "1");
            CHECK(cfg.long_drafts == want, "on with one and two ranks");
            CHECK((cfg.digest_u64() != base_w.digest_u64()) == want, "off leaves the startup digest unchanged");
        }
    }
    CHECK(!OptTreeConfig::from_env().long_drafts, "never without a rank count");
    setenv("DS41_C1_OPT_TREE", "0", 1);
    CHECK(!OptTreeConfig::from_env(2).long_drafts, "it needs the tree planner");
    unsetenv("DS41_C1_OPT_TREE");
    unsetenv("DS41_GREEDY_LONG_DRAFTS");

    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(26u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int sizes[4]{};
    for (int it = 0; it < 20000; ++it) {
        float conf[kN];
        for (float& c : conf) c = static_cast<float>(1.0 - 0.6 * u(g) * u(g));
        const int drafted = 5 + static_cast<int>(g() % 4u), room = static_cast<int>(g() % 5u);
        const double reach = u(g), tps = 20.0 + 100.0 * u(g);
        const auto x = extend_full_draft(5, drafted, room, conf, reach, tps, cost);
        double best = 0.0, r = reach, e = 0.0, e_at = 0.0;
        int add = 0;
        for (int d = 5; d < std::min(drafted, 5 + room); ++d) {
            r *= conf[d];
            e += r;
            const double v = e - tps * 0.001 * (cost.step_ms[d + 2] - cost.step_ms[6]);
            if (v > best) { best = v; add = d - 4; e_at = e; }
        }
        CHECK(x.add == add && std::fabs(x.emit - e_at) < 1e-12 &&
              std::fabs(x.ms - (cost.step_ms[6 + add] - cost.step_ms[6])) < 1e-12, "the best number of further drafts");
        ++sizes[x.add];
    }
    CHECK(sizes[0] > 100 && sizes[1] > 100 && sizes[2] > 100 && sizes[3] > 100, "every length occurs");
    float sure[kN];
    std::fill(sure, sure + kN, 0.999f);
    CHECK(extend_full_draft(5, 8, 4, sure, 0.99, 60.0, cost).add == 3, "a certain draft uses the whole block");
    CHECK(extend_full_draft(5, 5, 4, sure, 0.99, 60.0, cost).add == 0, "nothing was drafted behind the plan");
    CHECK(extend_full_draft(5, 8, 0, sure, 0.99, 60.0, cost).add == 0, "no room");
    CHECK(extend_full_draft(5, 8, 4, sure, 0.0, 60.0, cost).add == 0, "no plan of the tree planner");
    CHECK(extend_full_draft(5, 8, 4, nullptr, 0.99, 60.0, cost).add == 0, "no confidences");
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), 0.0, -1.0})
        CHECK(extend_full_draft(5, 8, 4, sure, 0.99, bad, cost).add == 0, "no usable rate");
    sure[6] = std::numeric_limits<float>::quiet_NaN();
    CHECK(extend_full_draft(5, 8, 4, sure, 0.99, 60.0, cost).add == 1, "stops before an unusable confidence");
}

void test_monte_carlo_gain() {
    const TreeCostV2Config cost = cost_on();
    const auto curve = ds41::MeasuredStepCurve::gb10_default(2.0f);
    std::mt19937_64 g(99u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    TreeRenewalState st{};
    st.reset(cost);
    double e_new = 0, t_new = 0, e_old = 0, t_old = 0, pred = 0;
    int steps = 0;
    for (; steps < 200000; ++steps) {
        Draft d = random_draft(g);
        d.k = std::min(d.k + 2, 5);
        for (int j = 0; j < d.k; ++j) { // prose-like: about 0.7 at the first position
            d.p1[j] = u(g) < 0.45 ? 0.90 + 0.099 * u(g) : 0.20 + 0.60 * u(g);
            d.p2[j] = (1.0 - d.p1[j]) * (0.3 + 0.6 * u(g));
            d.conf[j] = static_cast<float>(std::clamp(d.p1[j] + 0.2 * (u(g) - 0.5), 0.01, 0.999));
            d.ok[j] = true;
        }
        const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1, 8, st.current_hurdle_tps(cost), cost);
        int acc = 0;
        bool runner_up = false;
        for (; acc < d.k; ++acc) {
            const double x = u(g);
            if (x < p.q[acc]) continue;
            runner_up = x < p.q[acc] + p.s[acc];
            break;
        }
        const int got = 1 + std::min(acc, p.k) + (runner_up && p.num_forks == 1 && p.fork_depth[0] == acc && acc < p.k);
        e_new += got;
        t_new += p.expected_ms;
        pred += p.expected_emit;
        st.observe_step(cost, got, p.expected_emit, p.expected_ms, false);

        const int k = ds41::c1::select_verify_k_linear(d.k, d.conf, cost);
        ds41::spec_fork::SelectiveForkConfig gate{};
        gate.max_extra_rows = 1;
        gate.base_step_ms = curve.total_step_ms_for_batch(1 + k, 1, d.k);
        gate.extra_row1_ms = std::clamp(static_cast<double>(curve.marginal_row_ms(1 + k)) * 0.72, 0.80, 2.20);
        const auto fp = ds41::spec_fork::plan_selective_fork(d.k, d.p1, d.p2, nullptr, gate);
        const bool fork = d.k >= 2 && fp.should_fork && fp.fork_depth < k;
        e_old += 1 + std::min(acc, k) + (runner_up && fork && fp.fork_depth == acc);
        t_old += cost.step_ms[1 + k] + (fork ? cost.sibling_ms : 0.0);
    }
    const double gain = (e_new / t_new) / (e_old / t_old) - 1.0;
    std::printf("  Monte Carlo (%d steps): shipped %.2f tok/s, joint %.2f tok/s (%+.2f%%)\n",
                steps, 1e3 * e_old / t_old, 1e3 * e_new / t_new, 100.0 * gain);
    CHECK(std::fabs(pred / e_new - 1.0) < 0.01, "predicted yield matches the simulated yield");
    CHECK(gain > 0.005, "the joint plan beats depth-then-gate when its model holds");
}

// One greedy step under the shipped depth rule and the fixed fork gate.
struct Shipped { int k = 0, fork = -1; double ms = 0.0; };
Shipped shipped_plan(const Draft& d, const TreeCostV2Config& cost, const ds41::MeasuredStepCurve& curve) {
    Shipped s{};
    s.k = ds41::c1::select_verify_k_linear(d.k, d.conf, cost);
    if (s.k >= 2 && s.k + 2 <= OptTreePlan::kMaxM) {
        ds41::spec_fork::SelectiveForkConfig gate{};
        gate.max_extra_rows = 1;
        gate.base_step_ms = curve.total_step_ms_for_batch(1 + s.k, 1, s.k);
        gate.extra_row1_ms = std::clamp(static_cast<double>(curve.marginal_row_ms(1 + s.k)) * 0.72, 0.80, 2.20);
        const auto fp = ds41::spec_fork::plan_selective_fork(s.k, d.p1, d.p2, nullptr, gate);
        if (fp.should_fork) s.fork = fp.fork_depth;
    }
    s.ms = cost.step_ms[1 + s.k] + (s.fork >= 0 ? cost.sibling_ms : 0.0);
    return s;
}

struct Rate { double emit = 0, ms = 0; double tps() const { return 1e3 * emit / ms; } };

// structured: draft width 5..7, every token accepted with p = 0.95..0.99 except, in some
// drafts, one uncertain value (a number) with a strong runner-up.
// prose: width 5, drafts and outcomes as in test_monte_carlo_gain (the frozen model holds).
void run_mix(bool structured, bool keep_long, Rate& shipped, Rate& joint, int& kept, int& long_chains) {
    const TreeCostV2Config cost = cost_on();
    const auto curve = ds41::MeasuredStepCurve::gb10_default(2.0f);
    std::mt19937_64 g(structured ? 41u : 43u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    TreeRenewalState st{};
    st.reset(cost);
    for (int step = 0; step < 100000; ++step) {
        Draft d{};
        d.k = structured ? 5 + static_cast<int>(g() % 3u) : 5;
        double hit[kN]{};
        const int number = structured && u(g) < 0.4 ? static_cast<int>(g() % static_cast<unsigned>(d.k)) : -1;
        for (int j = 0; j < d.k; ++j) {
            if (structured) hit[j] = j == number ? 0.55 : 0.95 + 0.04 * u(g);
            else hit[j] = u(g) < 0.45 ? 0.90 + 0.099 * u(g) : 0.20 + 0.60 * u(g);
            d.p1[j] = hit[j];
            d.p2[j] = (1.0 - hit[j]) * (structured ? 0.8 : 0.3 + 0.6 * u(g));
            d.conf[j] = static_cast<float>(
                structured ? hit[j] : std::clamp(hit[j] + 0.2 * (u(g) - 0.5), 0.01, 0.999));
            d.ok[j] = true;
        }
        double sib[kN];
        std::fill(sib, sib + kN, 0.5);
        if (!structured) {
            const OptTreePlan model = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1, 8, 90.0, cost);
            for (int j = 0; j < d.k; ++j) {
                hit[j] = model.q[j];
                sib[j] = model.s[j] / std::max(1e-12, 1.0 - model.q[j]);
            }
        }
        int acc = 0;
        while (acc < d.k && u(g) < hit[acc]) ++acc;
        const bool runner_up = acc < d.k && u(g) < sib[acc];
        const auto yield = [&](int k, int fork) {
            return 1 + std::min(acc, k) + (runner_up && fork == acc && acc < k ? 1 : 0);
        };
        const Shipped s = shipped_plan(d, cost, curve);
        shipped.emit += yield(s.k, s.fork);
        shipped.ms += s.ms;
        const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1, 8, st.current_hurdle_tps(cost), cost,
                                            0.0, nullptr, ds41::c1::kOptTreeWeights, keep_long ? s.k : 0);
        double all = 1.0;
        for (int j = 0; j < s.k; ++j) all *= d.conf[j];
        const bool long_chain = s.k >= ds41::c1::kKeepShippedFromK && all >= ds41::c1::kKeepShippedReach;
        long_chains += long_chain;
        kept += !p.valid;
        CHECK(!keep_long || p.valid != long_chain, "the shipped plan is kept on confident long chains and only there");
        const int k = p.valid ? p.k : s.k;
        const int fork = p.valid ? (p.num_forks ? p.fork_depth[0] : -1) : s.fork;
        const double ms = p.valid ? p.expected_ms : s.ms;
        const int got = yield(k, fork);
        joint.emit += got;
        joint.ms += ms;
        st.observe_step(cost, got, p.valid ? p.expected_emit : 1.0, ms, false);
    }
}

void test_structured_keeps_shipped_plan() {
    const TreeCostV2Config cost = cost_on();
    // Uniform chains: the shipped rule verifies the whole draft, and it stays that way at any rate.
    for (int k = 5; k <= 7; ++k) {
        for (const double q : {0.95, 0.97, 0.99}) {
            Draft d{};
            d.k = k;
            for (int j = 0; j < k; ++j) {
                d.conf[j] = static_cast<float>(q);
                d.p1[j] = q;
                d.p2[j] = 0.5 * (1.0 - q);
                d.ok[j] = true;
            }
            const int shipped_k = ds41::c1::select_verify_k_linear(k, d.conf, cost);
            CHECK(shipped_k == k, "a confident chain is verified in full");
            for (double tps = 20.0; tps <= 180.0; tps += 5.0) {
                CHECK(!plan_opt_tree(k, d.conf, d.p1, d.p2, d.ok, 4, 8, tps, cost, 0.0, nullptr,
                                     ds41::c1::kOptTreeWeights, shipped_k).valid,
                      "a confident chain keeps the shipped plan");
            }
        }
    }
    CHECK(plan_opt_tree(1, std::vector<float>{0.5f}.data(), std::vector<double>{0.5}.data(),
                        std::vector<double>{0.3}.data(), nullptr, 1, 8, 90.0, cost, 0.0, nullptr,
                        ds41::c1::kOptTreeWeights, ds41::c1::kKeepShippedFromK - 1).valid,
          "below the limit the joint plan is used");

    Rate js, jn, js0, jn0, ps, pn, ps0, pn0;
    int jk = 0, jl = 0, jk0 = 0, jl0 = 0, pk = 0, pl = 0, pk0 = 0, pl0 = 0;
    run_mix(true, false, js0, jn0, jk0, jl0);
    run_mix(true, true, js, jn, jk, jl);
    run_mix(false, true, ps, pn, pk, pl);
    run_mix(false, false, ps0, pn0, pk0, pl0);
    const double structured = jn.tps() / js.tps() - 1.0;
    const double prose = pn.tps() / ps.tps() - 1.0, prose_free = pn0.tps() / ps0.tps() - 1.0;
    std::printf("  structured: shipped %.2f, joint %.2f tok/s (%+.3f%%; %+.3f%% without the limit), %.1f%% kept\n",
                js.tps(), jn.tps(), 100.0 * structured, 100.0 * (jn0.tps() / js0.tps() - 1.0), jl / 1000.0);
    std::printf("  prose: joint %+.2f%% with the limit, %+.2f%% without, %.1f%% kept\n",
                100.0 * prose, 100.0 * prose_free, pl / 1000.0);
    CHECK(jl > 90000 && jk == jl, "structured chains keep the shipped plan");
    CHECK(structured >= 0.0, "structured output is never slower than the shipped plan");
    CHECK(prose > 0.02 && prose > 0.9 * prose_free, "prose keeps at least 90% of its gain");
}

void test_v2_max_fork_boundary() {
    const TreeCostV2Config cost = cost_on();
    float  conf[kN]{};
    double p1[kN]{}, p2[kN]{}, p3[kN]{};
    bool   ok2[kN]{}, ok3[kN]{};
    for (int j = 0; j < 5; ++j) {
        conf[j] = 0.55f;
        p1[j]   = 0.55;
        p2[j]   = 0.30;
        p3[j]   = 0.12;
        ok2[j]  = true;
        ok3[j]  = true;
    }
    ds41::c1::OptTreeV2Options opt{};
    opt.p3 = p3;
    opt.alt2_ok = ok3;
    // Exercise fork_cap == kMaxForks and > kMaxForks with ample row_cap to verify safe clamping.
    for (int fcap : {0, 1, OptTreePlan::kMaxForks, OptTreePlan::kMaxForks + 4}) {
        const auto p = ds41::c1::plan_opt_tree_v2(
            5, conf, p1, p2, ok2, fcap, 12, 85.0, cost, 0.0,
            nullptr, ds41::c1::kOptTreeWeights, 0, opt);
        CHECK(p.valid, "v2 max-fork boundary produces a valid plan");
        CHECK(p.num_forks >= 0 && p.num_forks <= OptTreePlan::kMaxForks, "num_forks clamped to kMaxForks");
        CHECK(p.num_forks <= fcap, "num_forks respects fork_cap");
        for (int i = 0; i < OptTreePlan::kMaxForks; ++i) {
            if (i < p.num_forks) {
                CHECK(p.fork_depth[i] >= 0 && p.fork_depth[i] < p.k, "selected fork depth in bounds");
                CHECK(p.fork_rank[i] == 1 || p.fork_rank[i] == 2, "selected fork rank valid");
            } else {
                CHECK(p.fork_depth[i] == -1, "unused fork slot cleared");
            }
        }
    }
}

void test_t0_ycont_exact_lossless_and_topology_scaling() {
    using ds41::c1::OptTreeYContInput;
    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(20261230u);
    std::uniform_real_distribution<double> u(0.0, 1.0);

    // 1. Exhaustive enumeration parity with in-graph d=0 alt1 continuation (L_fork0 in {1,2,3}, M <= 8).
    int len2_cnt = 0, len3_cnt = 0, multi_with_y = 0;
    for (int it = 0; it < 10000; ++it) {
        Draft d = random_draft(g);
        if (d.k < 2) d.k = 2;
        if (it % 3 == 0) {
            // Stress 50/50 root branch points with confident alt1 continuations.
            d.p1[0] = 0.25 + 0.30 * u(g);
            d.p2[0] = (1.0 - d.p1[0]) * (0.55 + 0.40 * u(g));
            d.conf[0] = static_cast<float>(d.p1[0]);
            d.ok[0] = true;
        }
        OptTreeYContInput yc{};
        yc.count = static_cast<int>(g() % 3u);
        for (int c = 0; c < yc.count; ++c) {
            yc.p1[c]   = 0.45 + 0.54 * u(g);
            yc.conf[c] = static_cast<float>(0.45 + 0.54 * u(g));
        }
        const int max_forks = static_cast<int>(g() % 5u);
        const int max_rows  = 1 + static_cast<int>(g() % 9u);
        const double tps    = 25.0 + static_cast<double>(g() % 1400u) * 0.1;
        const double kv     = static_cast<double>(g() % 4u);

        const OptTreePlan p = plan_opt_tree(
            d.k, d.conf, d.p1, d.p2, d.ok, max_forks, max_rows, tps, cost, kv,
            nullptr, ds41::c1::kOptTreeWeights, 0, &yc);
        if (!p.valid) { CHECK(false, "valid ycont inputs produce a valid plan"); return; }

        const double lam = tps * 0.001;
        const int rows = std::min(max_rows, OptTreePlan::kMaxM);
        double best = -1e300;
        for (int k = 0; k <= std::min(d.k, OptTreePlan::kMaxTreeK); ++k) {
            for (unsigned mask = 0; mask < (1u << k); ++mask) {
                double reach = 1.0, e = 1.0;
                int f = 0;
                bool legal = true;
                for (int j = 0; j < k; ++j) {
                    if (mask & (1u << j)) { e += reach * p.s[j]; ++f; legal = legal && d.ok[j]; }
                    reach *= p.q[j];
                    e += reach;
                }
                if (!legal || f > max_forks) continue;
                const int max_c = ((mask & 1u) && yc.count > 0 && p.s[0] > 0.0) ? yc.count : 0;
                double hit_c = p.s[0];
                double add_c = 0.0;
                for (int c = 0; c <= max_c; ++c) {
                    if (c > 0) { hit_c *= p.q_cont[c - 1]; add_c += hit_c; }
                    if (1 + k + f + c > rows) break;
                    const double ms = cost.step_ms[1 + k] + kv + f * cost.sibling_ms + c * cost.cont_ms;
                    best = std::max(best, (e + add_c) - lam * ms);
                }
            }
        }
        const double got = p.expected_emit - lam * p.expected_ms;
        if (std::fabs(got - best) > 1e-9) {
            std::fprintf(stderr, "ycont case %d: plan %.12f, enum %.12f\n", it, got, best);
            CHECK(false, "plan_opt_tree with ycont matches exhaustive enumeration");
            return;
        }
        int frows = 0;
        for (int fi = 0; fi < p.num_forks; ++fi) {
            CHECK(p.fork_len[fi] >= 1 && p.fork_len[fi] <= (fi == 0 ? 3 : 1), "valid fork_len bounds");
            frows += p.fork_len[fi];
        }
        CHECK(frows == p.total_fork_rows && 1 + p.k + p.total_fork_rows <= rows, "total_fork_rows exact & <= M=8");
        if (p.num_forks > 0 && p.fork_len[0] > 1) {
            CHECK(p.fork_depth[0] == 0 && p.fork_rank[0] == 1, "continuation pinned to d=0 alt1 at fork 0");
            if (p.fork_len[0] == 2) ++len2_cnt;
            if (p.fork_len[0] == 3) ++len3_cnt;
            if (p.num_forks >= 2) ++multi_with_y;
        }
    }
    CHECK(len2_cnt > 50 && len3_cnt > 50 && multi_with_y > 20,
          "enumeration exercised L_fork0=2, L_fork0=3, and multi-fork + continuation");

    // 2. Empty or invalid ycont falls back bit-identically to ycont == nullptr.
    {
        Draft d = random_draft(g);
        d.k = 5;
        for (int j = 0; j < 5; ++j) { d.conf[j] = 0.55f; d.p1[j] = 0.50; d.p2[j] = 0.35; d.ok[j] = true; }
        const OptTreePlan base = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 2, 8, 80.0, cost);
        OptTreeYContInput empty{};
        const OptTreePlan p0 = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 2, 8, 80.0, cost,
                                             0.0, nullptr, ds41::c1::kOptTreeWeights, 0, &empty);
        OptTreeYContInput bad{};
        bad.count = 2;
        bad.conf[0] = -1.0f; // missing confidence head sentinel
        bad.p1[0] = 0.90;
        bad.conf[1] = 0.90f;
        bad.p1[1] = 0.90;
        const OptTreePlan pbad = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 2, 8, 80.0, cost,
                                               0.0, nullptr, ds41::c1::kOptTreeWeights, 0, &bad);
        CHECK(same(base, p0) && same(base, pbad) && pbad.fork_len[0] <= 1,
              "empty or invalid ycont is bit-identical to no continuation");
    }

    // 3. 0-ULP lossless greedy decoding simulation with fork_len[0] in {1, 2, 3}.
    {
        int cont1_hits = 0, cont2_hits = 0;
        for (uint64_t req = 100; req < 140; ++req) {
            std::vector<int32_t> plain;
            for (int i = 0, prev = 1; i < 300; ++i) plain.push_back(prev = target_next(req, i, prev));

            TreeRenewalState st{};
            st.reset(cost);
            std::vector<int32_t> out;
            int32_t last = 1;
            while (out.size() < plain.size()) {
                Draft d{};
                d.k = 5;
                int32_t prim[kN]{}, sib[kN]{}, ctok[2]{};
                int32_t prev = last;
                const int base = static_cast<int>(out.size());
                for (int j = 0; j < d.k; ++j) {
                    const int32_t t = target_next(req, base + j, prev);
                    const unsigned r = static_cast<unsigned>(g() % 10u);
                    prim[j] = (r < 4u) ? t : (t + 1) % 50000;
                    sib[j]  = (r < 4u) ? (t + 2) % 50000 : ((r < 9u) ? t : (t + 3) % 50000);
                    d.p1[j] = (j == 0) ? 0.42 : 0.65;
                    d.p2[j] = (j == 0) ? 0.46 : 0.20;
                    d.conf[j] = static_cast<float>(d.p1[j]);
                    d.ok[j] = true;
                    prev = prim[j];
                }
                // Continuation history rooted at sib[0] (d=0 alt1).
                const int32_t t_c0 = target_next(req, base + 1, sib[0]);
                ctok[0] = (g() % 10u < 9u) ? t_c0 : (t_c0 + 5) % 50000;
                const int32_t t_c1 = target_next(req, base + 2, ctok[0]);
                ctok[1] = (g() % 10u < 9u) ? t_c1 : (t_c1 + 7) % 50000;
                OptTreeYContInput yc{};
                yc.count = 2;
                yc.conf[0] = 0.94f; yc.p1[0] = 0.95;
                yc.conf[1] = 0.93f; yc.p1[1] = 0.94;

                const OptTreePlan p = plan_opt_tree(
                    d.k, d.conf, d.p1, d.p2, d.ok, 2, 8, st.current_hurdle_tps(cost), cost,
                    0.0, nullptr, ds41::c1::kOptTreeWeights, 0, &yc);
                int emitted = 0;
                bool stop = false;
                for (int j = 0; j <= p.k && !stop; ++j) {
                    const int32_t t = target_next(req, base + j, last);
                    out.push_back(t);
                    ++emitted;
                    last = t;
                    stop = (j == p.k) || (prim[j] != t);
                    if (stop && j < p.k) {
                        for (int fi = 0; fi < p.num_forks; ++fi) {
                            if (p.fork_depth[fi] == j && sib[j] == t) {
                                const int flen = (fi == 0 && p.fork_len[0] >= 1) ? p.fork_len[0] : 1;
                                for (int fj = 0; fj < flen; ++fj) {
                                    const int32_t y_f = target_next(req, base + j + 1 + fj, last);
                                    out.push_back(y_f);
                                    ++emitted;
                                    last = y_f;
                                    if (fj + 1 >= flen) break;
                                    if (y_f != ctok[fj]) break;
                                    if (fj == 0) ++cont1_hits;
                                    if (fj == 1) ++cont2_hits;
                                }
                                break;
                            }
                        }
                    }
                }
                st.observe_step(cost, emitted, p.expected_emit, p.expected_ms, false);
            }
            out.resize(plain.size());
            CHECK(out == plain, "T=0 Y-tree continuation emits bit-identical plain greedy tokens");
        }
        CHECK(cont1_hits > 100 && cont2_hits > 50, "lossless T=0 simulation exercised cont0 and cont1 hits");
    }

    // 4. Topology-aware cost.cont_ms scaling (W=1/2 NVMe offload prices continuation honestly, not 1.89 ms).
    {
        const TreeCostV2Config c_w4 = TreeCostV2Config::from_env({}, 4);
        const auto s_w2 = ds41::tp3_cost::scale_at(ds41::tp3_cost::stream_scale(2), 0.35);
        const TreeCostV2Config c_w2 = TreeCostV2Config::from_env(s_w2, 2);
        const TreeCostV2Config c_w3 = TreeCostV2Config::from_env({}, 3);
        CHECK(c_w4.cont_ms > 1.80 && c_w3.cont_ms > c_w4.cont_ms && c_w2.cont_ms > c_w3.cont_ms,
              "cost.cont_ms scales monotonically from TP4 to TP3 to TP2 offload");
    }
}

} // namespace

int main() {
    test_flag_and_digest();
    test_exact_against_enumeration();
    test_limits_and_invalid_inputs();
    test_lossless_and_request_local();
    test_long_drafts();
    test_monte_carlo_gain();
    test_structured_keeps_shipped_plan();
    test_v2_max_fork_boundary();
    test_t0_ycont_exact_lossless_and_topology_scaling();
    if (g_failures) {
        std::fprintf(stderr, "test_c1_opt_tree_host: %d FAILED\n", g_failures);
        return 1;
    }
    std::puts("test_c1_opt_tree_host: all passed");
    return 0;
}
