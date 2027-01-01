// Host tests for include/ds41_edit_copy_multisplit.hpp:
//   - Pure const EditCopy multi-split probing (zero cursor mutation, O(1) prose fast-path)
//   - Edge cases: prompt twins, exact/replaced identifier, UTF-8 token boundaries,
//     partial JSON escape, changed punctuation, repeated suffix, over-limit, stale index,
//     agreement deduplication, and OOM safety
//   - Exact fixed-M multiple-choice DP vs brute-force oracle on small batches
//   - 100,000-wave randomized fuzzing (B=1..16, fixed-M conservation, monotonicity, margin)
//   - C=1 multi-split splice selection vs behind-all and right-censored DepthCalibrator check
//   - CPU microbenchmark (B=16 worst-case 112 extra rows + pure-prose fast-path)
//   - Comment/whitespace-stripped runtime wiring contract + negative-control mutants
#include "../include/ds41_edit_copy_multisplit.hpp"
#include "../include/ds41_profiled_budget.hpp"
#include "edit_copy_toy.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;
using namespace ds41::edit_copy_ms;

static long g_alloc_budget = -1;
static bool g_alloc_failed = false;

} // namespace

void* operator new(std::size_t n) {
    if (g_alloc_budget == 0) {
        g_alloc_failed = true;
        throw std::bad_alloc();
    }
    if (g_alloc_budget > 0) --g_alloc_budget;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

bool draft_equal(const Draft& a, const Draft& b) {
    return a.n == b.n &&
           std::equal(a.token, a.token + a.n, b.token) &&
           std::equal(a.p, a.p + a.n, b.p) &&
           std::equal(a.why, a.why + a.n, b.why);
}

// Verify that probing an EditCopy never mutates cursor, events/edits, committed tokens, or proposals.
struct PuritySnapshot {
    bool     live = false;
    bool     caught_up = false;
    bool     strong_anchor = false;
    bool     confirmed_wide = false;
    bool     active_xform = false;
    bool     right_1_in_4 = false;
    uint32_t size = 0;
    size_t   n_events = 0;
    size_t   n_edits = 0;
    uint32_t cur_h = 0;
    uint32_t cur_lit = 0;
    uint32_t cur_agreed = 0;
    bool     cur_on = false;
    bool     cur_open = false;
    Draft    base_draft{};

    static PuritySnapshot take(const EditCopy& ec) {
        PuritySnapshot s{};
        s.live = ec.has_live_cursor();
        s.caught_up = ec.is_caught_up();
        s.strong_anchor = ec.has_strong_unique_anchor();
        s.confirmed_wide = ec.has_confirmed_wide_copy();
        s.active_xform = ec.has_active_transform();
        s.right_1_in_4 = ec.right_one_in(ds41::edit_copy::kChatsRightOneIn);
        s.size = ec.size();
        s.n_events = ec.events().size();
        s.n_edits = ec.edits().size();
        s.cur_h = ec.cursor().h;
        s.cur_lit = ec.cursor().lit;
        s.cur_agreed = ec.cursor().agreed;
        s.cur_on = ec.cursor().on;
        s.cur_open = ec.cursor().open;
        s.base_draft = ec.propose(15);
        return s;
    }
    bool same_as(const PuritySnapshot& o) const {
        return live == o.live && caught_up == o.caught_up &&
               strong_anchor == o.strong_anchor && confirmed_wide == o.confirmed_wide &&
               active_xform == o.active_xform && right_1_in_4 == o.right_1_in_4 &&
               size == o.size && n_events == o.n_events && n_edits == o.n_edits &&
               cur_h == o.cur_h && cur_lit == o.cur_lit && cur_agreed == o.cur_agreed &&
               cur_on == o.cur_on && cur_open == o.cur_open && draft_equal(base_draft, o.base_draft);
    }
};

void test_split_point_selection() {
    int sp[kMaxProbesPerSlot]{};
    // Sharp drop after j=2 on k=5 -> picks j_hi=5 and j_drop=2.
    const float s_drop[5] = {0.96f, 0.92f, 0.65f, 0.58f, 0.52f};
    assert(select_split_points(5, 15, s_drop, sp) == 2);
    assert(sp[0] == 5 && sp[1] == 2);

    // Drop below 0.50 after j=3 -> j_hi=3, second split j=2.
    const float s_mid[5] = {0.95f, 0.88f, 0.72f, 0.35f, 0.12f};
    assert(select_split_points(5, 15, s_mid, sp) == 2);
    assert(sp[0] == 3 && sp[1] == 2);

    // Only j=1 >= 0.50 -> 1 split.
    const float s_one[4] = {0.75f, 0.40f, 0.20f, 0.10f};
    assert(select_split_points(4, 15, s_one, sp) == 1);
    assert(sp[0] == 1);

    // None >= 0.50 -> 0 splits.
    const float s_low[3] = {0.49f, 0.30f, 0.10f};
    assert(select_split_points(3, 15, s_low, sp) == 0);

    // Tight copy_cap clamps max_j to copy_cap - 2.
    const float s_flat[5] = {0.98f, 0.96f, 0.94f, 0.92f, 0.90f};
    assert(select_split_points(5, 4, s_flat, sp) == 2);
    assert(sp[0] == 2 && sp[1] == 1);
    assert(select_split_points(5, 2, s_flat, sp) == 0);
}

// Scenario: Neural prefix aligns at j=2 (e.g. completing a renamed identifier or edited line),
// then neural tokens 2..4 diverge while EditCopy proposes a long high-probability suffix behind j=2!
void test_multisplit_linguistic_and_edge_cases() {
    // 1. Mid-prefix splice wins where behind-ALL k=5 fails (neural diverges at depth 2).
    {
        Toy toy;
        const std::string prompt =
            "def compute_metric(alpha, beta, gamma):\n"
            "    total = alpha + beta + gamma\n"
            "    if total > 100:\n"
            "        return total * 2 + alpha\n"
            "    return total - beta\n";
        // Answer repeats the first two lines (so cursor is active and right_one_in passes),
        // then we test splicing right after 2 neural tokens that match the start of line 3,
        // while neural tokens 2..4 are bogus prose words.
        const std::string full_ans =
            "def compute_metric(alpha, beta, gamma):\n"
            "    total = alpha + beta + gamma\n"
            "    if total > 100:\n"
            "        return total * 2 + alpha\n"
            "    return total - beta\n";
        const auto p_ids = toy.encode(prompt);
        const auto full_ids = toy.encode(full_ans);
        const auto bogus = toy.encode("zebra banana mango");
        assert(full_ids.size() >= 20u && bogus.size() >= 3u);
        const size_t split_at = full_ids.size() / 2u;
        const std::vector<int32_t> a_ids(full_ids.begin(), full_ids.begin() + static_cast<ptrdiff_t>(split_at));
        const std::vector<int32_t> t_ids(full_ids.begin() + static_cast<ptrdiff_t>(split_at), full_ids.end());
        assert(t_ids.size() >= 8u);

        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        assert(ec.is_caught_up() && ec.has_live_cursor() && ec.right_one_in(ds41::edit_copy::kChatsRightOneIn));

        const auto snap = PuritySnapshot::take(ec);
        // Neural drafts: first 2 tokens match prompt continuation, next 3 diverge!
        int32_t neural[5] = {t_ids[0], t_ids[1], bogus[0], bogus[1], bogus[2]};
        const float surv[5] = {0.95f, 0.90f, 0.40f, 0.25f, 0.10f};
        // Behind-ALL (j=5) fails because bogus[0..2] broke alignment:
        assert(ec.propose(10, neural, 5).n == 0);

        SlotCandidateTable tbl{};
        probe_slot_options(&ec, 15, 5, 5, 1.0, neural, surv, 5, true, tbl);
        assert(snap.same_as(PuritySnapshot::take(ec)));
        assert(tbl.has_splice);
        // At fixed length L=5, a mid-prefix splice (j in {1, 2}) MUST beat pure neural L=5
        // and produce the exact true continuation tokens t_ids[j..4]!
        assert(tbl.opt[5].is_splice);
        assert(tbl.opt[5].k_neural == 1 || tbl.opt[5].k_neural == 2);
        assert(tbl.opt[5].value > tbl.pure_neural_val[5] + kSwitchMinGain);
        const int p_idx = tbl.opt[5].probe_idx;
        assert(p_idx >= 0 && p_idx < tbl.num_probed);
        const int kn = tbl.opt[5].k_neural;
        for (int u = 0; u < 5 - kn; ++u) {
            assert(tbl.probed_draft[p_idx].token[u] == t_ids[static_cast<size_t>(kn + u)]);
        }

        // 1b. Deduplication: when neural tokens ALREADY equal the copied suffix, do NOT treat
        // agreement as independent evidence (pure neural wins at L <= k_avail!).
        int32_t exact_neural[5] = {t_ids[0], t_ids[1], t_ids[2], t_ids[3], t_ids[4]};
        SlotCandidateTable tbl_dedup{};
        probe_slot_options(&ec, 5, 5, 5, 1.0, exact_neural, surv, 5, true, tbl_dedup);
        assert(!tbl_dedup.opt[5].is_splice);
        assert(tbl_dedup.opt[5].k_neural == 5);
        assert(snap.same_as(PuritySnapshot::take(ec)));

        // 1c. Stale (uncaught-up) EditCopy: pure const probe must return zero splices and zero mutation!
        ec.store(t_ids[0]);
        assert(!ec.is_caught_up());
        const auto stale_snap = PuritySnapshot::take(ec);
        SlotCandidateTable tbl_stale{};
        probe_slot_options(&ec, 15, 5, 5, 1.0, neural, surv, 5, true, tbl_stale);
        assert(!tbl_stale.has_splice && tbl_stale.num_probed == 0);
        assert(stale_snap.same_as(PuritySnapshot::take(ec)));
    }

    // 2. Prompt twins (ambiguous continuation): EditCopy refuses to draft -> zero splices, zero mutation.
    {
        Toy toy;
        const std::string prompt =
            "The gate of the garden is open today.\n"
            "The gate of the garden is shut today.\n";
        const std::string ans = "The gate of the garden ";
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(ans);
        const auto n_ids = toy.encode("is open");
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        const auto snap = PuritySnapshot::take(ec);
        const float surv[4] = {0.95f, 0.90f, 0.85f, 0.80f};
        SlotCandidateTable tbl{};
        probe_slot_options(&ec, 15, static_cast<int>(std::min<size_t>(4, n_ids.size())), 2, 1.0,
                           n_ids.data(), surv, 4, false, tbl);
        assert(!tbl.has_splice);
        assert(snap.same_as(PuritySnapshot::take(ec)));
    }

    // 3. Replaced identifier + one changed punctuation mark + repeated suffix + UTF-8 boundaries.
    {
        Toy toy;
        const std::string prompt =
            "fn process(path: &str) -> Result<i32> {\n"
            "    let a = read(path, \"café_1\");\n"
            "    let b = read(path, \"café_2\");\n"
            "    let c = read(path, \"café_3\");\n"
            "    let d = read(path, \"café_4\");\n"
            "    Ok(a + b + c + d)\n"
            "}\n";
        std::string ans =
            "fn process(src: &str) -> Result<i32> {\n"
            "    let a = read(src, \"café_1\");\n"
            "    let b = read(src, \"café_2\");\n"
            "    let c = ";
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(ans);
        const auto true_tail = toy.encode("read(src, \"café_3\");\n    let d = read(src, \"café_4\");");
        const auto wrong = toy.encode("xyz uvw");
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        const auto snap = PuritySnapshot::take(ec);
        std::vector<int32_t> neural = {true_tail[0], true_tail[1], wrong[0], wrong[1]};
        const float surv[4] = {0.95f, 0.90f, 0.35f, 0.15f};
        SlotCandidateTable tbl{};
        probe_slot_options(&ec, 15, 4, 4, 1.0, neural.data(), surv, 4, true, tbl);
        assert(snap.same_as(PuritySnapshot::take(ec)));
        // Every proposed token must come from valid tokenizer vocabulary and stay within cap <= 15.
        for (int p = 0; p < tbl.num_probed; ++p) {
            assert(tbl.probed_j[p] + tbl.probed_draft[p].n <= 15);
            for (int t = 0; t < tbl.probed_draft[p].n; ++t) {
                assert(tbl.probed_draft[p].token[t] >= 0 &&
                       tbl.probed_draft[p].token[t] < static_cast<int32_t>(toy.tok.size()));
            }
        }
    }

    // 4. Partial JSON escape boundary (must remain pure const and never crash or corrupt).
    {
        Toy toy;
        const std::string prompt = "line one\nline two\nline three\nline four\n";
        const std::string ans = "{\"text\":\"line one\\nline two\\";
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(ans);
        const auto n_ids = toy.encode("nline three");
        ds41::edit_copy::Params par{};
        par.json_escape = true;
        EditCopy ec(tokenizer(toy), par);
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        const auto snap = PuritySnapshot::take(ec);
        const float surv[4] = {0.92f, 0.88f, 0.40f, 0.20f};
        SlotCandidateTable tbl{};
        probe_slot_options(&ec, 15, static_cast<int>(std::min<size_t>(4, n_ids.size())), 2, 1.0,
                           n_ids.data(), surv, 4, false, tbl);
        assert(snap.same_as(PuritySnapshot::take(ec)));
    }

    // 5. Pure prose O(1) fast-path: cursor off -> zero probes, zero allocations!
    {
        Toy toy;
        const std::string prompt = "Explain the history of maritime navigation in the Atlantic.";
        const std::string ans = "Early sailors relied on celestial observations and coastal landmarks.";
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(ans);
        const auto n_ids = toy.encode("Over centuries compasses improved");
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        assert(!ec.has_live_cursor());

        const float surv[4] = {0.95f, 0.90f, 0.80f, 0.70f};
        SlotCandidateTable tbl{};
        g_alloc_failed = false;
        g_alloc_budget = 0; // ZERO heap allocations allowed on pure-prose fast-path!
        probe_slot_options(&ec, 15, static_cast<int>(std::min<size_t>(4, n_ids.size())), 3, 1.0,
                           n_ids.data(), surv, 4, true, tbl);
        g_alloc_budget = -1;
        assert(!g_alloc_failed);
        assert(!tbl.has_splice && tbl.num_probed == 0);
    }

    // 6. Simulated OOM inside propose(): pure const probe catches bad_alloc, preserves EditCopy intact.
    {
        Toy toy;
        const std::string prompt =
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi\n";
        const std::string ans = "alpha beta gamma delta epsilon ";
        const auto p_ids = toy.encode(prompt);
        const auto a_ids = toy.encode(ans);
        const auto tail = toy.encode("zeta eta theta iota kappa");
        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();
        assert(ec.has_live_cursor());
        const auto snap = PuritySnapshot::take(ec);
        const float surv[4] = {0.95f, 0.90f, 0.40f, 0.20f};
        for (long budget = 0; budget <= 8; ++budget) {
            SlotCandidateTable tbl{};
            g_alloc_failed = false;
            g_alloc_budget = budget;
            probe_slot_options(&ec, 15, 4, 4, 1.0, tail.data(), surv, 4, false, tbl);
            g_alloc_budget = -1;
            // Even under OOM, EditCopy state is completely uncorrupted!
            assert(snap.same_as(PuritySnapshot::take(ec)));
        }
    }
    // (10) Differential fuzz test for has_live_cursor() exactness vs propose(15, prefix, j):
    // whenever !ec.has_live_cursor(), propose(15, prefix, j).n MUST be 0 for EVERY j in 0..8
    // across pure prose, code, diff hunks (+/-/space), JSON-escape, source-decoded JSON, and lost cursors.
    {
        Toy toy;
        const std::pair<std::string, std::string> corpora[] = {
            // Pure prose
            {"Explain photosynthesis in three sentences about green leaves and sunlight.",
             "Plants convert light energy into chemical energy inside chloroplasts each day."},
            // Unified diff hunk with '+' addition lines, '-' deletions, and context lines
            {"int compute_sum(int a, int b) {\n    int total = a + b;\n    return total;\n}\n",
             "@@ -1,4 +1,5 @@\n int compute_sum(int a, int b) {\n+    int guard = 0;\n     int total = a + b;\n     return total;\n }\n"},
            // JSON escaped string from raw source prompt
            {"def hello():\n    print(\"world\")\n    return 42\n",
             "{\"code\": \"def hello():\\n    print(\\\"world\\\")\\n    return 42\\n\"}"},
            // Source decoded from JSON-escaped prompt
            {"{\"src\": \"for (int i = 0; i < n; ++i) {\\n    acc += data[i];\\n}\\n\"}",
             "for (int i = 0; i < n; ++i) {\n    acc += data[i];\n}\n"},
            // Diverged / lost cursor then re-sync
            {"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
             "alpha beta gamma totally unrelated words here now delta epsilon zeta eta theta"},
        };
        std::mt19937 rng(0xD1FF0001u);
        int checked_dead_states = 0;
        for (const auto& [prompt, ans] : corpora) {
            const auto p_ids = toy.encode(prompt);
            const auto a_ids = toy.encode(ans);
            ds41::edit_copy::Params par{};
            par.json_escape = true;
            EditCopy ec(tokenizer(toy), par);
            ec.store_prompt(p_ids.data(), p_ids.size());
            ec.catch_up();
            for (size_t pos = 0; pos < a_ids.size(); ++pos) {
                if (!ec.has_live_cursor()) {
                    ++checked_dead_states;
                    // Test BOTH true future tokens AND random prompt/answer tokens as neural prefix!
                    int32_t pref_true[8]{};
                    const int max_j = static_cast<int>(std::min<size_t>(8u, a_ids.size() - pos));
                    for (int k = 0; k < max_j; ++k) pref_true[k] = a_ids[pos + static_cast<size_t>(k)];
                    for (int j = 0; j <= max_j; ++j) {
                        assert(ec.propose(15, pref_true, j).n == 0);
                    }
                    int32_t pref_rand[8]{};
                    for (int k = 0; k < 8; ++k) {
                        pref_rand[k] = p_ids[rng() % p_ids.size()];
                    }
                    for (int j = 1; j <= 8; ++j) {
                        assert(ec.propose(15, pref_rand, j).n == 0);
                    }
                }
                ec.store(a_ids[pos]);
                ec.catch_up();
            }
        }
        assert(checked_dead_states >= 15);
    }

    // (11) Agreement deduplication PAST k_avail: when j < k_avail agrees with EVERY remaining neural
    // token [j..k_avail-1] and j_hi == k_avail was probed, intermediate split must NOT override
    // the canonical behind-all split with inflated copy probabilities or drop calibration on [j..k_avail-1].
    {
        Toy toy;
        const std::string prompt =
            "for (int idx = 0; idx < total_rows; ++idx) { accum += weights[idx] * inputs[idx]; }";
        const auto p_ids = toy.encode(prompt);
        const auto full_ids = toy.encode(prompt);
        assert(full_ids.size() >= 16u);
        const size_t cut = 6u;
        const std::vector<int32_t> a_ids(full_ids.begin(), full_ids.begin() + static_cast<ptrdiff_t>(cut));
        const std::vector<int32_t> t_ids(full_ids.begin() + static_cast<ptrdiff_t>(cut), full_ids.end());
        assert(t_ids.size() >= 10u);

        EditCopy ec(tokenizer(toy));
        ec.store_prompt(p_ids.data(), p_ids.size());
        for (int32_t id : a_ids) ec.store(id);
        ec.catch_up();

        // Neural drafted 4 exact matching tokens; surv[3] >= 0.50 so splits[0] == k_avail == 4
        // and splits[1] == 2 (sharpest drop). Copy from j=2 matches t_ids[2..3] AND continues to t_ids[4..9].
        const float surv[4] = {0.95f, 0.92f, 0.55f, 0.52f};
        SlotCandidateTable tbl{};
        probe_slot_options(&ec, 12, 4, 4, 1.0, t_ids.data(), surv, 4, false, tbl);
        // For every L > 4 that is a splice, its k_neural MUST be canonical 4 (never 2)!
        bool found_ext = false;
        for (int L = 5; L <= 12; ++L) {
            if (tbl.valid[L] && tbl.opt[L].is_splice) {
                found_ext = true;
                assert(tbl.opt[L].k_neural == 4);
            }
        }
        assert(found_ext);
    }
}

// Exhaustive brute-force oracle for small U <= 4: returns BOTH overall optimum AND best pure-neural
// (zero-splice) allocation value so the negative branch of the oracle test is strictly non-vacuous.
struct OracleResult {
    double best_all       = -1e300;
    double best_no_splice = -1e300;
};

void brute_force_rec(
    const SlotCandidateTable* slots, int U, int rem, int idx,
    double acc, bool used_splice, OracleResult& out
) {
    if (idx == U) {
        if (rem != 0) return;
        if (acc > out.best_all) out.best_all = acc;
        if (!used_splice && acc > out.best_no_splice) out.best_no_splice = acc;
        return;
    }
    const int hi = std::min(slots[idx].cap_k, rem);
    for (int L = 0; L <= hi; ++L) {
        if (!slots[idx].valid[L]) continue;
        // Also evaluate pure-neural option separately when L <= k_avail and opt[L] is a splice.
        if (slots[idx].opt[L].is_splice) {
            brute_force_rec(slots, U, rem - L, idx + 1, acc + slots[idx].opt[L].value, true, out);
            if (L <= slots[idx].k_avail) {
                brute_force_rec(slots, U, rem - L, idx + 1, acc + slots[idx].pure_neural_val[L], used_splice, out);
            }
        } else {
            brute_force_rec(slots, U, rem - L, idx + 1, acc + slots[idx].opt[L].value, used_splice, out);
        }
    }
}

OracleResult brute_force_best(const SlotCandidateTable* slots, int U, int rem) {
    OracleResult out{};
    brute_force_rec(slots, U, rem, 0, 0.0, false, out);
    return out;
}

SlotCandidateTable make_synthetic_slot(std::mt19937& rng, int max_k_cap, bool allow_splice) {
    SlotCandidateTable t{};
    const int k_avail = 1 + static_cast<int>(rng() % 7u);
    const int copy_cap = std::min(kMaxTotalK, std::max(k_avail, max_k_cap));
    t.cap_k = copy_cap;
    t.k_avail = k_avail;
    t.k_inc = static_cast<int>(rng() % static_cast<uint32_t>(k_avail + 1));
    t.weight = 0.5 + 0.5 * static_cast<double>(rng() % 3u);

    float prev = 1.0f;
    double cum = 0.0;
    float surv[kMaxTotalK]{};
    double csum[kMaxTotalK + 1]{};
    for (int m = 0; m < k_avail; ++m) {
        const float step_p = 0.25f + 0.72f * (static_cast<float>(rng() % 1000u) / 1000.0f);
        prev *= step_p;
        surv[m] = prev;
        cum += static_cast<double>(prev);
        csum[m + 1] = cum;
    }
    for (int L = 0; L <= k_avail; ++L) {
        t.pure_neural_val[L] = t.weight * csum[L];
        t.valid[L] = true;
        t.opt[L] = SlotOption{L, L, t.pure_neural_val[L], false, -1};
    }

    if (allow_splice && (rng() % 3u == 0u)) {
        int splits[kMaxProbesPerSlot]{};
        const int ns = select_split_points(k_avail, copy_cap, surv, splits);
        for (int si = 0; si < ns; ++si) {
            const int j = splits[si];
            const int s_cap = copy_cap - j;
            if (s_cap < ds41::edit_copy::kMinCopyK) continue;
            const int dn = ds41::edit_copy::kMinCopyK +
                           static_cast<int>(rng() % static_cast<uint32_t>(s_cap - ds41::edit_copy::kMinCopyK + 1));
            const int p_idx = t.num_probed++;
            t.probed_j[p_idx] = j;
            t.probed_draft[p_idx].n = dn;
            double c = 1.0;
            double s = 0.0;
            for (int u = 1; u <= dn; ++u) {
                const float cp = 0.65f + 0.34f * (static_cast<float>(rng() % 1000u) / 1000.0f);
                t.probed_draft[p_idx].token[u - 1] = 1000 + u;
                t.probed_draft[p_idx].p[u - 1] = cp;
                c *= static_cast<double>(cp);
                s += c;
                if (u < ds41::edit_copy::kMinCopyK) continue;
                const int L = j + u;
                const double val = t.weight * (csum[j] + static_cast<double>(surv[j - 1]) * s);
                if (!t.valid[L] || val > t.opt[L].value + kTieEps) {
                    t.valid[L] = true;
                    t.opt[L] = SlotOption{j, L, val, true, static_cast<int8_t>(p_idx)};
                    t.has_splice = true;
                }
            }
        }
    }
    return t;
}

void test_dp_vs_bruteforce_oracle() {
    std::mt19937 rng(0x5EEDBEEFu);
    int improved_count = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const int U = 1 + static_cast<int>(rng() % 4u); // U = 1..4 for instant exhaustive oracle
        SlotCandidateTable slots[kMaxDpSlots]{};
        int R_free = 0;
        for (int u = 0; u < U; ++u) {
            slots[u] = make_synthetic_slot(rng, 6 + static_cast<int>(rng() % 7u), true);
            R_free += slots[u].k_inc;
        }
        if (R_free == 0) continue;
        const auto bf = brute_force_best(slots, U, R_free);
        const auto res = solve_fixed_budget_dp(slots, U, R_free, kSwitchMinGain);

        // Verify fixed-M conservation and exact optimality against brute force!
        int sum_len = 0;
        double check_val = 0.0;
        bool any_sp = false;
        for (int u = 0; u < U; ++u) {
            const int L = res.chosen_len[u];
            sum_len += L;
            assert(L >= 0 && L <= slots[u].cap_k && slots[u].valid[L]);
            if (res.chosen_probe[u] >= 0) {
                any_sp = true;
                assert(slots[u].opt[L].is_splice);
                assert(res.chosen_k_neural[u] == slots[u].opt[L].k_neural);
                check_val += slots[u].opt[L].value;
            } else {
                assert(res.chosen_k_neural[u] == L);
                check_val += slots[u].pure_neural_val[L];
            }
        }
        assert(sum_len == R_free);
        if (res.improved) {
            ++improved_count;
            assert(any_sp);
            assert(std::fabs(res.best_val - bf.best_all) <= 1e-9);
            assert(std::fabs(check_val - bf.best_all) <= 1e-9);
            assert(res.best_val > res.incumbent_val + kSwitchMinGain);
        } else {
            // Non-vacuous negative check: DP may decline ONLY when the overall optimum fails
            // the margin OR a pure-neural (zero-splice) allocation ties the optimum!
            assert(!any_sp);
            if (bf.best_all > res.incumbent_val + kSwitchMinGain + 1e-9) {
                assert(bf.best_no_splice >= bf.best_all - 1e-9);
            }
        }
    }
    assert(improved_count > 100);
}

void test_fuzz_100k_waves_and_microbench() {
    std::mt19937 rng(0x100000A5u);
    constexpr int kFuzzWaves = 100000;
    int improved_waves = 0;
    int total_spliced_slots = 0;

    // 100,000 randomized waves across B=1..16 (zero heap allocations inside DP!).
    g_alloc_failed = false;
    g_alloc_budget = 0;
    for (int w = 0; w < kFuzzWaves; ++w) {
        const int U = 1 + static_cast<int>(rng() % static_cast<uint32_t>(kMaxDpSlots));
        SlotCandidateTable slots[kMaxDpSlots]{};
        int R_free = 0;
        for (int u = 0; u < U; ++u) {
            slots[u] = make_synthetic_slot(rng, kMaxTotalK, (w & 1) == 0);
            R_free += slots[u].k_inc;
        }
        const auto res = solve_fixed_budget_dp(slots, U, R_free, kSwitchMinGain);
        int sum_len = 0;
        for (int u = 0; u < U; ++u) {
            const int L = res.chosen_len[u];
            sum_len += L;
            assert(L >= 0 && L <= slots[u].cap_k);
            assert(res.chosen_k_neural[u] >= 0 && res.chosen_k_neural[u] <= L);
            if (res.chosen_probe[u] >= 0) {
                const int copy_len = L - res.chosen_k_neural[u];
                assert(copy_len >= ds41::edit_copy::kMinCopyK);
                assert(res.chosen_probe[u] < slots[u].num_probed);
                assert(copy_len <= slots[u].probed_draft[res.chosen_probe[u]].n);
                ++total_spliced_slots;
            } else {
                assert(res.chosen_k_neural[u] == L);
            }
        }
        assert(sum_len == R_free);
        if (res.improved) {
            ++improved_waves;
            assert(res.best_val > res.incumbent_val + kSwitchMinGain);
        }
    }
    g_alloc_budget = -1;
    assert(!g_alloc_failed);
    assert(improved_waves > 10000);
    assert(total_spliced_slots > 10000);

    // CPU microbenchmark: worst-case B=16, R_free=112 (M=128) with active splices!
    SlotCandidateTable bench_slots[kMaxDpSlots]{};
    int bench_r = 0;
    for (int u = 0; u < kMaxDpSlots; ++u) {
        bench_slots[u] = make_synthetic_slot(rng, kMaxTotalK, true);
        bench_slots[u].k_avail = 7;
        bench_slots[u].k_inc = 7; // 16 * 7 = 112 extra rows (M = 128)!
        bench_slots[u].cap_k = 15;
        for (int L = 0; L <= 7; ++L) {
            bench_slots[u].valid[L] = true;
            bench_slots[u].pure_neural_val[L] = 0.7 * L;
            bench_slots[u].opt[L] = SlotOption{L, L, 0.7 * L, false, -1};
        }
        bench_slots[u].has_splice = true;
        bench_slots[u].num_probed = 1;
        bench_slots[u].probed_j[0] = 2;
        bench_slots[u].probed_draft[0].n = 10;
        for (int L = 4; L <= 12; ++L) {
            bench_slots[u].valid[L] = true;
            bench_slots[u].opt[L] = SlotOption{2, L, 0.9 * L, true, 0};
        }
        bench_r += 7;
    }
    assert(bench_r == 112);

    constexpr int kBenchIters = 1000;
    volatile double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        const auto r = solve_fixed_budget_dp(bench_slots, kMaxDpSlots, bench_r);
        sink += r.best_val;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_call =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kBenchIters);
    std::printf("DP microbench (B=16, R=112, <=28,928 transitions): %.2f us/call (fuzz=%d waves, improved=%d)\n",
                us_per_call, kFuzzWaves, improved_waves);
#if defined(__SANITIZE_ADDRESS__)
    assert(us_per_call < 2000.0);
#else
    assert(us_per_call < 500.0);
#endif
    (void)sink;
}

void test_c1_multisplit_and_right_censoring() {
    Toy toy;
    const std::string prompt =
        "struct Metric {\n"
        "    int64_t total_steps;\n"
        "    int64_t accepted_tokens;\n"
        "    double mean_latency_ms;\n"
        "};\n";
    const std::string full_ans = prompt;
    const auto p_ids = toy.encode(prompt);
    const auto full_ids = toy.encode(full_ans);
    const auto bogus = toy.encode("pineapple giraffe");
    assert(full_ids.size() >= 18u && bogus.size() >= 2u);
    const size_t split_at = full_ids.size() / 2u;
    const std::vector<int32_t> a_ids(full_ids.begin(), full_ids.begin() + static_cast<ptrdiff_t>(split_at));
    const std::vector<int32_t> t_ids(full_ids.begin() + static_cast<ptrdiff_t>(split_at), full_ids.end());
    assert(t_ids.size() >= 7u);

    EditCopy ec(tokenizer(toy));
    ec.store_prompt(p_ids.data(), p_ids.size());
    for (int32_t id : a_ids) ec.store(id);
    ec.catch_up();
    const auto snap = PuritySnapshot::take(ec);

    // Neural drafted 4 tokens: first 2 match, last 2 diverge with lower confidence.
    int32_t neural[4] = {t_ids[0], t_ids[1], bogus[0], bogus[1]};
    const float confs[4] = {0.96f, 0.94f, 0.35f, 0.30f};
    const auto step_ms = [](int k) { return 20.0 + 1.8 * static_cast<double>(k); };
    const auto snap_k = [](int raw, int cap) { return std::min(raw, cap); };

    const auto c = choose_c1_multisplit(
        &ec, 4, 15, neural, confs, /*rate=*/0.13, step_ms(4),
        /*long_draft_add=*/0, /*allow_intermediate=*/true, /*use_long_tail=*/false,
        step_ms, snap_k);
    assert(snap.same_as(PuritySnapshot::take(ec)));
    assert(c.use_copy);
    assert(c.k_neural == 2);
    assert(c.copy_len >= ds41::edit_copy::kMinCopyK);
    assert(c.draft.token[0] == t_ids[2]);
    assert(c.draft.token[1] == t_ids[3]);
    assert(c.net_gain > kSwitchMinGain);

    // With allow_intermediate=false (e.g. exact Block/Token verify), intermediate split is blocked.
    const auto c_blocked = choose_c1_multisplit(
        &ec, 4, 15, neural, confs, 0.13, step_ms(4),
        0, /*allow_intermediate=*/false, false, step_ms, snap_k);
    assert(!c_blocked.use_copy);

    // Behind-all C=1 copy (all 4 neural tokens match; Probe 1 wins and Probe 2 dedups past k_orig).
    int32_t neural_all_ok[4] = {t_ids[0], t_ids[1], t_ids[2], t_ids[3]};
    const float confs_hi[4] = {0.98f, 0.97f, 0.96f, 0.95f};
    const auto c_behind = choose_c1_multisplit(
        &ec, 4, 15, neural_all_ok, confs_hi, /*rate=*/0.10, step_ms(4),
        /*long_draft_add=*/0, /*allow_intermediate=*/true, /*use_long_tail=*/false,
        step_ms, snap_k);
    assert(c_behind.use_copy);
    assert(c_behind.k_neural == 4);
    assert(c_behind.copy_len >= ds41::edit_copy::kMinCopyK);
    assert(c_behind.draft.token[0] == t_ids[4]);

    // long_draft_add > 0 blocks intermediate split AND enforces n >= long_draft_add on behind-all.
    const auto c_ld_block = choose_c1_multisplit(
        &ec, 4, 15, neural, confs, 0.10, step_ms(4),
        /*long_draft_add=*/2, /*allow_intermediate=*/true, false, step_ms, snap_k);
    assert(!c_ld_block.use_copy);
    const auto c_ld_behind_reject = choose_c1_multisplit(
        &ec, 4, 15, neural_all_ok, confs_hi, 0.10, step_ms(4),
        /*long_draft_add=*/20, /*allow_intermediate=*/true, false, step_ms, snap_k);
    assert(!c_ld_behind_reject.use_copy);

    // Long-tail snapping callback MUST be invoked when use_long_tail=true and total > 15.
    {
        const std::string long_prompt =
            "struct LongMetricRecord {\n"
            "    int64_t total_steps;\n"
            "    int64_t accepted_tokens;\n"
            "    int64_t rejected_tokens;\n"
            "    int64_t draft_tokens;\n"
            "    int64_t verify_rows;\n"
            "    double mean_latency_ms;\n"
            "    double p95_latency_ms;\n"
            "};\n";
        const auto lp_ids = toy.encode(long_prompt);
        assert(lp_ids.size() >= 30u);
        EditCopy ec_long(tokenizer(toy));
        ec_long.store_prompt(lp_ids.data(), lp_ids.size());
        // Commit >= 48 B verbatim so EditCopy unlocks > 15 staged-SWA long-tail snapping.
        for (size_t i = 0; i < 16u; ++i) ec_long.store(lp_ids[i]);
        ec_long.catch_up();
        int32_t ln[4] = {lp_ids[16], lp_ids[17], lp_ids[18], lp_ids[19]};
        bool snap_called = false;
        const auto c_long = choose_c1_multisplit(
            &ec_long, 4, 32, ln, confs_hi, /*rate=*/0.005, 20.0,
            0, true, /*use_long_tail=*/true,
            [](int k) { return 20.0 + 0.05 * static_cast<double>(k); },
            [&](int raw, int cap) {
                snap_called = true;
                return std::min(cap, std::max(15, raw - 1));
            });
        assert(snap_called);
        assert(c_long.use_copy && c_long.k_neural == 4 && c_long.k_neural + c_long.copy_len >= 15);
    }

    // k_orig == 0 returns no copy; k_orig == 1 only uses Probe 1 (no intermediate split).
    const auto c_k0 = choose_c1_multisplit(
        &ec, 0, 15, neural_all_ok, confs_hi, 0.10, step_ms(0),
        0, true, false, step_ms, snap_k);
    assert(!c_k0.use_copy);
    const auto c_k1 = choose_c1_multisplit(
        &ec, 1, 15, neural_all_ok, confs_hi, 0.10, step_ms(1),
        0, true, false, step_ms, snap_k);
    assert(c_k1.use_copy && c_k1.k_neural == 1 && c_k1.draft.token[0] == t_ids[1]);

    // Verify right-censored DepthCalibrator: full neural prefix (j=2) accepted + copy failure at depth 2
    // must observe ONLY depths 0..1 as hits and ZERO false miss at depth 2!
    ds41::profiled_budget::DepthCalibrator cal_spliced{};
    ds41::profiled_budget::DepthCalibrator cal_pure_k2{};
    const float q_pred[4] = {0.90f, 0.85f, 0.35f, 0.30f};
    cal_spliced.observe(q_pred, 4, /*verified=k_neural=*/2, /*accepted=min(hits=2,2)=*/2, false);
    cal_pure_k2.observe(q_pred, 2, /*verified=*/2, /*accepted=*/2, false);
    for (int d = 0; d < 4; ++d) {
        assert(cal_spliced.apply(0.5f, d) == cal_pure_k2.apply(0.5f, d));
    }
    assert(cal_spliced.obs[0] == 1u && cal_spliced.obs[1] == 1u);
    assert(cal_spliced.delta[0] == cal_pure_k2.delta[0] && cal_spliced.delta[1] == cal_pure_k2.delta[1]);
}

std::string read_repo_file(const char* rel_path) {
    const std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? std::string("..") : here.substr(0, slash) + "/..";
    std::ifstream f(base + "/" + rel_path);
    assert(f.good());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string strip_comments_and_ws(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false;
    bool in_chr = false;
    for (size_t i = 0; i < src.size(); ) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '"') in_str = false;
            ++i; continue;
        }
        if (in_chr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '\'') in_chr = false;
            ++i; continue;
        }
        if (c == '/' && next == '/') { i += 2; while (i < src.size() && src[i] != '\n') ++i; continue; }
        if (c == '/' && next == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            i = std::min(src.size(), i + 2);
            continue;
        }
        if (c == '"') { in_str = true; out.push_back(c); ++i; continue; }
        if (c == '\'') { in_chr = true; out.push_back(c); ++i; continue; }
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
        ++i;
    }
    return out;
}

bool check_step_wiring(const std::string& code) {
    const size_t p_pruned = code.find("pruned_ks=std::move(budget.drafts);");
    const size_t p_tailp  = code.find("if(tail_price){", p_pruned);
    if (p_pruned == std::string::npos || p_tailp == std::string::npos || p_pruned >= p_tailp) return false;
    const std::string dp_sec = code.substr(p_pruned, p_tailp - p_pruned);

    if (dp_sec.find("ecms::probe_slot_options(") == std::string::npos) return false;
    if (dp_sec.find("ecms::solve_fixed_budget_dp(dp_tables,U,R_free)") == std::string::npos) return false;
    if (dp_sec.find("if(sum_len!=R_free)stage_ok=false;") == std::string::npos) return false;
    if (dp_sec.find("sds.k_neural=dp_res.chosen_k_neural[u];sds.sam_chain_tokens=std::move(staged_chains[static_cast<size_t>(u)]);sds.k_slot=L;") == std::string::npos) {
        return false;
    }
    if (dp_sec.find("dec_slots.size()<=static_cast<size_t>(ds41::edit_copy_ms::kMaxDpSlots)") == std::string::npos) {
        return false;
    }
    if (code.find("ds41::edit_copy_ms::choose_c1_multisplit(") == std::string::npos) return false;
    return true;
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    return s;
}

void test_runtime_wiring_contract() {
    const std::string code = strip_comments_and_ws(read_repo_file("src/engine/12_step_tp4.cuh"));
    assert(check_step_wiring(code));
    // Negative-control mutants: dropping budget check, DP call, or C1 splice must fail!
    assert(!check_step_wiring(replace_once(code, "if(sum_len!=R_free)stage_ok=false;", "")));
    assert(!check_step_wiring(replace_once(code, "ecms::solve_fixed_budget_dp(dp_tables,U,R_free)", "ecms::DpResult{}")));
    assert(!check_step_wiring(replace_once(code, "ds41::edit_copy_ms::choose_c1_multisplit(", "ds41::edit_copy::draft(")));
}

void test_c1_long_tail_prefix_reach_guard() {
    Toy toy;
    std::string text;
    for (int i = 0; i < 40; ++i) {
        text += "fn_item_" + std::to_string(i) + "(x" + std::to_string(i) + ") -> val_" + std::to_string(i) + ";\n";
    }
    const auto toks = toy.encode(text);
    ds41::edit_copy::EditCopy ec(tokenizer(toy));
    ec.store_prompt(toks.data(), toks.size());
    ec.begin_answer();
    // Commit 30 verbatim tokens so EditCopy has proven long-copy momentum (cap=127 unlocked).
    for (size_t i = 0; i < 30u; ++i) ec.append(toks[i]);

    const int k_orig = 5;
    const int total_cap = 127;
    const int32_t* neural = toks.data() + 30u;
    auto step_ms = [](int k) -> double {
        if (k <= ds41::kv_layout::kMaxCopyK) return 21.0 + 1.5 * k;
        return 21.0 + 1.5 * 15 + 10.0 + 1.2 * (k - 15);
    };
    auto snap_k = [](int raw, int cap) -> int {
        const int cl = std::min(raw, cap);
        if (cl <= ds41::kv_layout::kMaxCopyK) return cl;
        // Mirror production canonical M=20,24,28,32,... snapping so K=20 snaps to K=19 (M=20).
        const int bm = ((cl + 1) / 4) * 4;
        return (bm > ds41::kv_layout::kMaxCopyK + 1) ? (bm - 1) : ds41::kv_layout::kMaxCopyK;
    };

    // Uncertain neural prefix (holds = 0.90^5 = 0.59 < 0.65): MUST stay <= kMaxCopyK (15)!
    const float low_confs[5] = {0.90f, 0.90f, 0.90f, 0.90f, 0.90f};
    const auto c_low = choose_c1_multisplit(
        &ec, k_orig, total_cap, neural, low_confs, /*rate=*/0.12, step_ms(k_orig),
        /*long_draft_add=*/0, /*allow_intermediate=*/false, /*use_long_tail=*/true,
        step_ms, snap_k);
    assert(c_low.k_neural + c_low.copy_len <= ds41::kv_layout::kMaxCopyK);

    // Confident neural prefix (holds = 0.96^5 = 0.815 >= 0.65): unlocks long staged-SWA tail (> 15)!
    const float hi_confs[5] = {0.96f, 0.96f, 0.96f, 0.96f, 0.96f};
    const auto c_hi = choose_c1_multisplit(
        &ec, k_orig, total_cap, neural, hi_confs, /*rate=*/0.12, step_ms(k_orig),
        /*long_draft_add=*/0, /*allow_intermediate=*/false, /*use_long_tail=*/true,
        step_ms, snap_k);
    assert(c_hi.use_copy && c_hi.k_neural == k_orig && c_hi.k_neural + c_hi.copy_len > ds41::kv_layout::kMaxCopyK);

    // Confident neural prefix (0.97^5 = 0.86) + weak committed match (~36..44 B < 48 B, right_ < 16):
    // MUST stay <= kMaxCopyK (15) total (never 5 + 15 = 20 -> snapped K=19, M=20)!
    std::string word_text;
    for (int i = 0; i < 40; ++i) {
        word_text += "alpha" + std::to_string(i) + " bravo" + std::to_string(i) +
                     " charlie" + std::to_string(i) + " delta" + std::to_string(i) + "\n";
    }
    const auto wtoks = toy.encode(word_text);
    ds41::edit_copy::EditCopy ec_weak(tokenizer(toy));
    ec_weak.store_prompt(wtoks.data(), wtoks.size());
    ec_weak.begin_answer();
    size_t wn = 0, wbytes = 0;
    while (wn < wtoks.size() && wbytes < 36u) {
        ec_weak.append(wtoks[wn]);
        wbytes += toy.tok[static_cast<size_t>(wtoks[wn])].size();
        ++wn;
    }
    assert(wbytes >= 28u && wbytes < 48u && wn < 16u);
    const float vhi_confs[5] = {0.97f, 0.97f, 0.97f, 0.97f, 0.97f};
    const auto c_weak = choose_c1_multisplit(
        &ec_weak, k_orig, total_cap, wtoks.data() + wn, vhi_confs, /*rate=*/0.10, step_ms(k_orig),
        /*long_draft_add=*/0, /*allow_intermediate=*/false, /*use_long_tail=*/true,
        step_ms, snap_k);
    assert(c_weak.k_neural + c_weak.copy_len <= ds41::kv_layout::kMaxCopyK);
}

} // namespace

int main() {
    test_split_point_selection();
    test_multisplit_linguistic_and_edge_cases();
    test_dp_vs_bruteforce_oracle();
    test_fuzz_100k_waves_and_microbench();
    test_c1_multisplit_and_right_censoring();
    test_c1_long_tail_prefix_reach_guard();
    test_runtime_wiring_contract();
    std::printf("[ALL PASS] test_editcopy_multisplit_dp_host\n");
    return 0;
}
