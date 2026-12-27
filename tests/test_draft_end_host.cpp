// Host test of include/ds41_draft_end.hpp: whole answers with and without the rows behind a drafted end, also when the
// drafter is wrong about it. Text, steps, committed length and what the statistics learn must be the same, and no row may
// read the end token.
#include "ds41_draft_end.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp2_cold_shield.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {

constexpr int32_t kEnd = ds41::kEosTokenId;
constexpr int32_t kVocab = 7;

uint64_t mix(uint64_t h, uint64_t v) { h = (h ^ v) * 0x9e3779b97f4a7c15ull; return h ^ (h >> 29); }

// Stands for greedy and shared-Gumbel sampling: the token depends on the context, the seed and the position alone.
int32_t target(const std::vector<int32_t>& context, uint64_t seed) {
    uint64_t h = mix(seed, context.size());
    for (size_t i = context.size() - std::min<size_t>(context.size(), 3); i < context.size(); ++i) h = mix(h, static_cast<uint64_t>(context[i]));
    return static_cast<int32_t>((h >> 7) % kVocab);
}

struct Answer { std::vector<int32_t> text; std::vector<int> steps; // tokens of every pass
                std::vector<std::pair<int32_t, bool>> learnt;              // of every pass: drafts that hold, one was wrong
                std::vector<bool> from_draft;
                               long rows = 0, end_rows = 0; int wrong_end = 0, right_end = 0, one_row = 0; };

struct Request { uint64_t seed; int32_t max_tokens; bool ignore_eos; bool fork; bool shield; };

// One pass: the last token, the drafts, and at most one runner-up of a draft with a row of its own.
Answer decode(const Request& q, bool cut) {
    Answer out{};
    std::vector<int32_t> context{3, 4, 5};
    for (;;) {
        const int left = q.max_tokens - static_cast<int>(out.text.size());
        // The drafter knows the next token most of the time. Its tokens depend on the position, not on `cut`.
        std::mt19937_64 rng(mix(q.seed, context.size() + 1000));
        std::vector<int32_t> draft;
        auto ahead = context;
        for (int j = 0, k = static_cast<int>(rng() % 9); j < std::min(k, left - 1); ++j) {
            const int32_t t = target(ahead, q.seed);
            draft.push_back(rng() % 10 < 8 ? t : rng() % 3 == 0 ? kEnd : static_cast<int32_t>(rng() % kVocab));
            ahead.push_back(draft.back());
        }
        int32_t k = static_cast<int32_t>(draft.size()), rows = k + 1;
        int32_t fork_at = q.fork && k > 0 ? static_cast<int32_t>(rng() % static_cast<uint64_t>(k)) : -1;
        const int32_t alt = static_cast<int32_t>(rng() % kVocab);
        if (fork_at >= 0 && alt == draft[static_cast<size_t>(fork_at)]) fork_at = -1;
        const int32_t first_end = ds41::draft_end::before_end(k, [&](int32_t j) { return draft[static_cast<size_t>(j)]; });
        if (cut && !q.ignore_eos) { // as 12_step_tp4.cuh does
            if (first_end < k) { k = first_end + 1; rows = k; }
            if (fork_at >= rows - 1) fork_at = -1;
        }
        // Row j reads the context and the first j drafts.
        std::vector<int32_t> sampled;
        auto read = context;
        for (int32_t j = 0; j < rows; ++j) {
            if (j > 0) { read.push_back(draft[static_cast<size_t>(j - 1)]); out.end_rows += read.back() == kEnd; }
            sampled.push_back(target(read, q.seed));
        }
        out.rows += rows + (fork_at >= 0);
        out.end_rows += fork_at >= 0 && alt == kEnd;
        // The cold shield may leave fewer rows, in both arms the same ones.
        const int32_t live = q.shield ? 1 + static_cast<int32_t>(rng() % 9) : INT32_MAX;
        const auto walked = ds41::cold_shield::walk(k, std::min(rows, live), [&](int32_t j) { return sampled[static_cast<size_t>(j)] == draft[static_cast<size_t>(j)]; });
        const int a = walked.accepted;
        // What the statistics learn: how many drafts hold up to the end token, and whether one was wrong.
        const int32_t known = std::min(first_end + 1, static_cast<int32_t>(draft.size()));
        out.learnt.push_back({std::min(walked.hits, known), walked.hits < std::min(known, walked.checked)});
        const int32_t end_hit = ds41::draft_end::end_hit(rows == k, rows, live, walked.hits - walked.accepted);
        std::vector<int32_t> emit(sampled.begin(), sampled.begin() + a + 1);
        if (fork_at == a && live > rows && emit.back() == alt) {
            auto side = context;
            side.insert(side.end(), emit.begin(), emit.end());
            emit.push_back(target(side, q.seed));
        }
        if (rows == k && end_hit) CHECK(emit.back() == kEnd && a == first_end);
        if (first_end < static_cast<int32_t>(draft.size()) && a >= first_end) {
            ++(emit[static_cast<size_t>(first_end)] == kEnd ? out.right_end : out.wrong_end);
            out.one_row += rows == 1;
        }
        int n = 0;
        bool done = false;
        for (int32_t t : emit) {
            out.text.push_back(t);
            context.push_back(t);
            out.from_draft.push_back(n < a + end_hit);
            ++n;
            if ((!q.ignore_eos && t == kEnd) || static_cast<int32_t>(out.text.size()) >= q.max_tokens) { done = true; break; }
        }
        out.steps.push_back(n);
        if (done) return out;
    }
}

void whole_answers() {
    long saved = 0, wrong = 0, right = 0, one_row = 0, forks_differ = 0;
    std::mt19937_64 rng(20261226);
    for (int i = 0; i < 40000; ++i) {
        const Request q{rng(), static_cast<int32_t>(1 + rng() % 40), i % 5 == 0, i % 2 == 1, i % 3 == 0};
        const Answer all = decode(q, false), cut = decode(q, true);
        CHECK(all.text == cut.text);
        // A runner-up of the end token itself is not tried any more, so with one the steps may differ, never the text.
        if (!q.fork) CHECK(all.steps == cut.steps && all.learnt == cut.learnt && (all.from_draft == cut.from_draft || q.shield));
        else forks_differ += all.steps != cut.steps;
        if (q.ignore_eos) { CHECK(all.rows == cut.rows); continue; }
        if (!q.fork) CHECK(cut.end_rows == 0);
        if (!q.fork) CHECK(cut.rows <= all.rows && all.right_end == cut.right_end && all.wrong_end == cut.wrong_end);
        saved += all.rows - cut.rows;
        wrong += cut.wrong_end;
        right += cut.right_end;
        one_row += cut.one_row;
    }
    CHECK(saved > 10000 && wrong > 1000 && right > 1000 && one_row > 100);
    std::printf("  40000 answers: %ld rows saved, end drafted right %ld times and wrong %ld times, %ld passes of one row, other steps with a runner-up %ld\n",
                saved, right, wrong, one_row, forks_differ);
}

// Two tokens, the end with p = 0.2 and drafted with q = 0.5. Token verification accepts it with p / q and otherwise emits
// the other token: P(end) = 0.2. If a drafted end were not tested, the row in front would sample it from p: 0.5 * 0.2.
void exact_verification_keeps_its_drafts() {
    const double p = 0.2, q = 0.5;
    CHECK(std::abs(q * (p / q) - p) < 1e-12);
    CHECK(std::abs(q * p - p) > 0.05);
}

void counts() {
    const int32_t t[] = {5, 6, kEnd, 7, kEnd};
    const auto at = [&](int32_t j) { return t[j]; };
    CHECK(ds41::draft_end::before_end(5, at) == 2 && ds41::draft_end::before_end(3, at) == 2);
    CHECK(ds41::draft_end::before_end(2, at) == 2 && ds41::draft_end::before_end(0, at) == 0);
    CHECK(ds41::draft_end::before_end(3, [&](int32_t j) { return t[j + 2]; }) == 0);
}

// The engine cuts after the last drafter has added its tokens and before it lays out rows and snapshots.
void place_in_the_engine() {
    std::ifstream f("src/engine/12_step_tp4.cuh");
    const std::string s((std::istreambuf_iterator<char>(f)), {});
    size_t at = 0;
    for (const char* x : {"sds.sam_chain_tokens = std::move(chain_toks);", "tree_v2_planned_k += long_draft.add;", "if (!end_rows_cut || sds.use_block_verify",
                          "ds41::draft_end::before_end(", "snap_ks.push_back(sds.rows() - 1);", "total_verify_rows += sds.rows();", "fd >= dec_slots[0].rows() - 1",
                          "j < sds.rows() - 1; ++j", "v_tokens.push_back(d_tok);", "std::min(sds.rows(), live_rows)", "walk(sds.k_slot, slot_live,", "ds41::draft_end::end_hit(sds.end_draft, sds.rows(), live_rows, cut_hit)", "(j < accepted_primary + end_hit)"}) {
        at = s.find(x, at);
        CHECK(at != std::string::npos);
    }
    // Only with experts on NVMe, so never on three or four nodes.
    CHECK(s.find("const bool end_rows_cut = nvme_offload_active_locked(engine) && binv_exact &&") != std::string::npos);
    for (const int w : {1, 2, 3, 4}) CHECK(ds41::tp::uses_nvme_offload(w) == (w <= 2));
    // Why: with many requests the budget picks from these row counts, and one row less is never one of them.
    int left = 0, sizes = 0;
    for (int m = 25; m <= ds41::profiled_budget::kExtMaxRows; ++m) {
        if (!ds41::profiled_budget::feasible_rows_ext(m, ds41::profiled_budget::kExtMaxRows)) continue;
        ++sizes;
        left += !ds41::profiled_budget::feasible_rows_ext(m - 1, ds41::profiled_budget::kExtMaxRows);
    }
    CHECK(sizes == 12 && left == sizes);
}

} // namespace

int main() {
    counts();
    whole_answers();
    exact_verification_keeps_its_drafts();
    place_in_the_engine();
    std::puts("test_draft_end_host: PASS");
}
