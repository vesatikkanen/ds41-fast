// Host tests for DS41_ENGRAM_QUEUE_LOOKAHEAD: which waiting prompt a final prefill chunk may read Engram rows for,
// that the guess is the scheduler's own next turn, and what the workers accept in the lookahead header.
#include "ds41_engram_queue_lookahead.hpp"
#include "ds41_prefill_paired_32k.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace qla = ds41::engram_queue_lookahead;
using ds41::PrefillFairness;
using ds41::PrefillOrder;
using ds41::PrefillQueueItem;

constexpr int kChunk = 16384;
constexpr int kShort = 512;
constexpr PrefillOrder kRr{false};
constexpr PrefillOrder kSrtf{true};

static qla::Turn turn(int rows, bool others_decode = false, bool hot_cache = true) {
    return {/*slot_id=*/0, rows, kChunk, kShort, 16, others_decode, hot_cache};
}
static qla::Prompt fresh(uint64_t id, int tokens, int slot, uint32_t waited = 0u) {
    return {{id, tokens, tokens, waited}, slot, true};
}
static qla::Next pick(const std::vector<qla::Prompt>& w, const qla::Turn& t, const PrefillOrder& o = kSrtf, PrefillFairness f = {}) {
    return qla::pick(w, t, f, o);
}
static bool none(const qla::Next& n) { return n.rows == 0; }

static void test_env() {
    for (const char* v : {(const char*)nullptr, ""}) {
        for (int world : {3, 4}) CHECK(qla::enabled(v, world));
        for (int world : {1, 2}) CHECK(!qla::enabled(v, world));
    }
    for (int world : {3, 4}) {
        CHECK(qla::enabled("1", world) && qla::enabled("on", world));
        for (const char* v : {"0", "off", "2", "x"}) CHECK(!qla::enabled(v, world));
    }
}

static void test_choice() {
    CHECK(none(pick({}, turn(kChunk))));
    // Its first chunk, not the whole prompt.
    const auto one = pick({fresh(7, 40000, 2)}, turn(kChunk));
    CHECK(one.request_id == 7 && one.rows == kChunk);
    CHECK(pick({fresh(7, 5001, 2)}, turn(kChunk)).rows == 5001);
    // Shortest first by default, longest wait first in the other order.
    const std::vector<qla::Prompt> two{fresh(3, 30000, 1, 5), fresh(4, 9000, 2, 0)};
    CHECK(pick(two, turn(kChunk), kSrtf).request_id == 4 && pick(two, turn(kChunk), kRr).request_id == 3);
    // Short prompts go first and run as one batch: nothing to read for one slot.
    CHECK(none(pick({fresh(3, 30000, 1), fresh(4, 500, 2)}, turn(kChunk))));
    // After three short turns a long prompt gets the next one.
    CHECK(pick({fresh(3, 30000, 1), fresh(4, 500, 2)}, turn(kChunk), kSrtf, {PrefillFairness::kMaxShortTurns}).request_id == 3);
}

// With packed short prefill, prompts of up to 2,048 tokens run in the batch of the short ones. A look ahead with the old limit of
// 512 reads for a turn that never comes, and a pair of 32K chunks does not see that such a prompt waits.
static void test_limit_of_short_prompts() {
    constexpr int kPacked = 2048;
    // 1,500 and 540 tokens run as one batch: nothing to read for one slot.
    std::vector<qla::Prompt> w{fresh(3, 1500, 1), fresh(6, 540, 4), fresh(4, 30000, 2)};
    std::vector<PrefillQueueItem> q{w[0].item, w[1].item, w[2].item};
    PrefillFairness f;
    const auto both = ds41::plan_interleaved_prefill(q, kChunk, kPacked, 16, &f, kSrtf);
    const auto batch = ds41::group_prefill_slices(both, kChunk, true, kPacked, kPacked);
    CHECK(batch.size() == 1u && batch[0].is_batched && batch[0].total_tokens == 2040);
    qla::Turn t = turn(kChunk);
    CHECK(pick(w, t).request_id == 6 && pick(w, t).rows == 540); // the old limit read for one of them
    t.short_thresh = kPacked;
    CHECK(none(pick(w, t)));
    // One alone runs as a single prompt, so it is read for. Up to 512 tokens it is not, as before.
    w = {fresh(3, 1500, 1), fresh(4, 30000, 2)};
    q = {w[0].item, w[1].item};
    CHECK(pick(w, t).request_id == 3 && pick(w, t).rows == 1500);
    t.max_chunk = 1024; // DS41_PREFILL_CHUNK: no chunk is longer
    CHECK(pick(w, t).request_id == 3 && pick(w, t).rows == 1024);
    t.max_chunk = kChunk;
    for (const int limit : {kShort, kPacked}) {
        t.short_thresh = limit;
        CHECK(none(pick({fresh(3, 512, 1), fresh(4, 30000, 2)}, t)));
    }
    t.short_thresh = kPacked;
    // After three short turns the long prompt has its chunk. A pair of 32K chunks would take two turns of it.
    f = {PrefillFairness::kMaxShortTurns};
    const auto turn4 = ds41::plan_interleaved_prefill(q, kChunk, kPacked, 16, &f, kSrtf);
    CHECK(turn4.size() == 1u && turn4[0].request_id == 4 && turn4[0].chunk_tokens == kChunk);
    ds41::paired_32k::Paired32kPlanInput in{};
    in.feature_enabled = in.cluster_agreed_ready = in.sp_prefill_enabled = in.ced_prefill_enabled = in.mode4_allowed = true;
    in.world_size = 4;
    in.max_prefill_chunk = in.first_chunk_planned = turn4[0].chunk_tokens;
    in.prompt_len = 30000;
    for (const int limit : {kShort, kPacked}) {
        in.other_prefill_queued = ds41::prefill_must_yield_after_chunk(q, 4, limit, kSrtf, kChunk);
        CHECK(ds41::paired_32k::plan_paired_32k(in).eligible == (limit == kShort));
    }

    // Two prompts of 1,500 tokens do not fit into one batch: two groups in one turn. A guess made behind the first one would be about
    // the turn after both, and with the third short turn that is the long prompt.
    const std::vector<qla::Prompt> three{fresh(3, 1500, 1), fresh(5, 1500, 3), fresh(4, 30000, 2)};
    q = {three[0].item, three[1].item, three[2].item};
    f = {PrefillFairness::kMaxShortTurns - 1};
    const auto plan = ds41::plan_interleaved_prefill(q, kChunk, kPacked, 16, &f, kSrtf);
    const auto groups = ds41::group_prefill_slices(plan, kChunk, true, kPacked, kPacked);
    CHECK(plan.size() == 2u && groups.size() == 2u && !groups[0].is_batched && !groups[1].is_batched);
    CHECK(pick({three[1], three[2]}, t, kSrtf, f).request_id == 4); // but prompt 5 runs next

    std::ifstream code("src/engine/12_step_tp4.cuh");
    std::stringstream all;
    all << code.rdbuf();
    const std::string src = all.str();
    const auto has = [&](const char* s) { return src.find(s) != std::string::npos; };
    CHECK(has("qla::Turn now{r.slot_id, chunk, engine->max_prefill_chunk, eff_pf_short_thresh, pf_max_short,"));
    CHECK(has("} else if (is_final_prefill_chunk && &grp == &pf_groups.back() && engine->engram_queue_lookahead &&"));
    CHECK(has("p32k_in.other_prefill_queued  = ds41::prefill_must_yield_after_chunk(\n                pf_q, sl.request_id, eff_pf_short_thresh, pf_order, chunk);"));
}

static void test_unsafe_prompts() {
    // The prompt that runs next decides. If it cannot be used, no other one is read instead.
    for (int i = 0; i < 3; ++i) {
        std::vector<qla::Prompt> w{fresh(3, 9000, 1), fresh(4, 30000, 2)};
        if (i == 0) w[0].from_start = false; // partly prefilled, or resumes a cached prefix: needs older tokens
        if (i == 1) w[0].slot_id = -1;       // no slot yet
        if (i == 2) w[0].slot_id = 0;        // the current prompt's slot
        CHECK(none(pick(w, turn(kChunk))));
    }
    // Below the store's minimum. Only a scheduler with a tiny short-prompt limit gets here.
    qla::Turn t = turn(kChunk);
    t.short_thresh = 64;
    CHECK(none(pick({fresh(3, qla::kMinRows - 1, 1)}, t)) && pick({fresh(3, qla::kMinRows, 1)}, t).rows == qla::kMinRows);
}

static void test_decoding_streams() {
    const std::vector<qla::Prompt> w{fresh(3, kChunk, 1)};
    // A decode step in between takes the buffers: without the hot cache the reads would be lost.
    CHECK(none(pick(w, turn(kChunk, true, false))) && pick(w, turn(kChunk, true, true)).rows == kChunk);
    CHECK(pick(w, turn(kChunk, false, false)).rows == kChunk);
    // It also waits for reads that outlast a short final chunk (strict 4x bound, no integer-division slop).
    CHECK(pick(w, turn(kChunk / 4, true)).rows == kChunk && none(pick(w, turn(kChunk / 4 - 1, true))));
    CHECK(pick({fresh(3, 5000, 1)}, turn(1250, true)).rows == 5000);
    CHECK(none(pick({fresh(3, 5001, 1)}, turn(1250, true))));
    CHECK(none(pick({fresh(3, 5003, 1)}, turn(1250, true))));
    // With nobody decoding only the next prompt waits, and it needs those rows anyway.
    CHECK(pick(w, turn(1, false)).rows == kChunk);
}

// The guess is what the next step plans from the same queue, and guessing does not use up a turn.
static void test_same_as_scheduler() {
    std::mt19937 rng(54);
    int used = 0;
    for (int it = 0; it < 20000; ++it) {
        const PrefillOrder order = rng() & 1 ? kSrtf : kRr;
        const PrefillFairness fairness{int(rng() % 4)};
        std::vector<qla::Prompt> w;
        std::vector<PrefillQueueItem> q;
        const int n = 1 + rng() % 6;
        for (int i = 0; i < n; ++i) {
            const int total = 1 + rng() % (rng() % 4 ? 60000 : 600);
            const bool fresh_prompt = rng() % 4 != 0;
            const int left = fresh_prompt ? total : 1 + rng() % total;
            w.push_back({{uint64_t(i + 1), left, total, static_cast<uint32_t>(rng() % 30u), rng() % 5 ? 0 : 1 + int(rng() % 5000)}, i + 1, fresh_prompt});
            q.push_back(w.back().item);
        }
        PrefillFairness kept = fairness;
        const auto guess = qla::pick(w, turn(kChunk), kept, order);
        CHECK(kept.consecutive_short == fairness.consecutive_short);
        const auto plan = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, &kept, order);
        CHECK(!plan.empty());
        if (none(guess)) {
            CHECK(plan[0].is_short || plan[0].chunk_tokens < qla::kMinRows || !w[plan[0].request_id - 1].from_start);
            continue;
        }
        ++used;
        CHECK(plan.size() == 1u && plan[0].request_id == guess.request_id && plan[0].chunk_tokens == guess.rows);
    }
    CHECK(used > 1000);
}

// A final chunk (flag 2) of slot 0 announces rows of slot 5 from position 0.
static void test_wire() {
    const auto ok = [](int slot, int rows, int split, bool paired, uint32_t flags, int world) {
        return ds41::paired_32k::validate_lookahead_hdr(slot, 0, rows, split > 0 ? 1u : 0u, split, 0u, 64, 2 * kChunk, 1 << 20,
                                                        paired, flags, 0, 65536, 9000, 74536u, world);
    };
    for (int world : {3, 4}) {
        const int align = ds41::tp::sp_half_align(world);
        CHECK(ok(5, kChunk, 0, false, 2u, world) && ok(5, kChunk, 100 * align, false, 2u, world));
        CHECK(!ok(5, kChunk, 100 * align + 1, false, 2u, world));
        CHECK(!ok(-1, kChunk, 0, false, 2u, world) && !ok(64, kChunk, 0, false, 2u, world));
        // The workers refuse it behind a 32K pair, so the engine only sends it with a single chunk.
        CHECK(!ok(5, kChunk, 0, true, 2u, world) && !ok(5, kChunk, 0, true, 4u, world));
    }
    CHECK(qla::next_chunk_lookahead_min_rows(/*other_prompt=*/false) == 1);
    CHECK(qla::next_chunk_lookahead_min_rows(/*other_prompt=*/true) == qla::kMinRows);
}

int main() {
    test_env();
    test_choice();
    test_limit_of_short_prompts();
    test_unsafe_prompts();
    test_decoding_streams();
    test_same_as_scheduler();
    test_wire();
    std::puts("PASS DS41_ENGRAM_QUEUE_LOOKAHEAD: defaults, choice, unsafe prompts, decoding streams, scheduler agreement, header");
    return 0;
}
