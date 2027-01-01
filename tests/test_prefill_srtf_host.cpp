// Host tests for DS41_PREFILL_SRTF: order of long prompts, priority of a prompt that held requests
// wait for (DS41_PREFIX_INFLIGHT_SHARE), wait bound, 32K pairing while other prompts wait, and the
// cut cadence of adaptive slicing with a prefill queue.
//
// The last part runs the shipping planners (plan_interleaved_prefill, plan_paired_32k, in_grace,
// hold_for_decode, plan_cut) through a step loop shaped like step_locked_tp4 with a cost model
// (16K chunk 0.944 s, decode step 30 ms). Its times are modelled, not measured.
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace ps = ds41::prefill_slice;
using ds41::PrefillFairness;
using ds41::PrefillOrder;
using ds41::PrefillQueueItem;
using ds41::PrefillSlicePlan;

constexpr int kChunk = 16384;
constexpr int kShort = 512;
constexpr PrefillOrder kRr{false};
constexpr PrefillOrder kSrtf{true};
constexpr uint32_t N = PrefillOrder::kMaxWaitTurns;

static std::vector<PrefillSlicePlan> plan(const std::vector<PrefillQueueItem>& q, PrefillOrder o,
                                          PrefillFairness* f = nullptr) {
    return ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, f, o);
}
static uint64_t pick(const std::vector<PrefillQueueItem>& q, PrefillOrder o) {
    const auto p = plan(q, o);
    CHECK(p.size() == 1u && !p[0].is_short);
    return p[0].request_id;
}

static void test_env() {
    unsetenv("DS41_PREFILL_SRTF");
    CHECK(PrefillOrder::from_env().srtf && PrefillOrder::from_env().max_wait_turns == N);
    for (const char* v : {"", "1"}) { setenv("DS41_PREFILL_SRTF", v, 1); CHECK(PrefillOrder::from_env().srtf); }
    for (const char* v : {"0", "off", "2"}) { setenv("DS41_PREFILL_SRTF", v, 1); CHECK(!PrefillOrder::from_env().srtf); }
    unsetenv("DS41_PREFILL_SRTF");
    CHECK(!PrefillOrder{}.srtf); // callers that pass no order keep round-robin
}

static void test_order() {
    // A 1.5K follow-up passes 128K cold prompts that arrived earlier and waited longer.
    CHECK(pick({{1, 131072, 131072, 5}, {2, 114688, 131072, 0}, {9, 1500, 1500, 0}}, kSrtf) == 9);
    CHECK(pick({{1, 131072, 131072, 5}, {2, 114688, 131072, 0}, {9, 1500, 1500, 0}}, kRr) == 1);
    // Remaining rows decide, not the prompt's length: a 128K prompt with 1K left beats a 20K one.
    CHECK(pick({{1, 1024, 131072, 0}, {2, 20000, 20000, 9}}, kSrtf) == 1);
    // Ties: longer wait, then smaller id. The input order never matters.
    std::vector<PrefillQueueItem> q{{7, 30000, 30000, 3}, {4, 30000, 30000, 3}, {5, 30000, 30000, 4}, {2, 30001, 30001, 8}};
    std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.request_id < b.request_id; });
    do CHECK(pick(q, kSrtf) == 5);
    while (std::next_permutation(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.request_id < b.request_id; }));
    q = {{7, 30000, 30000, 3}, {4, 30000, 30000, 3}};
    CHECK(pick(q, kSrtf) == 4);
    // The wait bound: one turn below it the shortest still wins; at it the longest wait does.
    CHECK(pick({{1, 131072, 131072, N - 1}, {2, 1500, 1500, 0}}, kSrtf) == 2);
    CHECK(pick({{1, 131072, 131072, N}, {2, 1500, 1500, 0}}, kSrtf) == 1);
    CHECK(pick({{1, 131072, 131072, N}, {2, 60000, 131072, N + 2}, {3, 1500, 1500, 0}}, kSrtf) == 2);
    CHECK(pick({{3, 9000, 9000, N}, {1, 131072, 131072, N}}, kSrtf) == 1); // equal waits: id, not length
    // Short prompts keep their micro-turns, and a long one its turn out of four.
    PrefillFairness f;
    for (int turn = 0; turn < 12; ++turn) {
        const auto p = plan({{1, 131072, 131072, 0}, {2, 1500, 1500, 0}, {3, 100, 100, 0}}, kSrtf, &f);
        CHECK(p.size() == 1u && p[0].is_short == (turn % 4 != 3) && p[0].request_id == (p[0].is_short ? 3u : 2u));
    }
}

// A prompt whose prefix other requests wait for (PrefillQueueItem::unblock_tokens) goes first.
static void test_leader_priority() {
    // 100K leader against a shorter prompt nobody waits for.
    CHECK(pick({{1, 100000, 100000, 0, 60000}, {2, 20000, 20000, 9}}, kSrtf) == 1);
    CHECK(pick({{1, 100000, 100000, 0, 60000}, {2, 20000, 20000, 9}}, kRr) == 2); // round-robin: longest wait
    // Its followers are released: back to the shortest prompt.
    CHECK(pick({{1, 40000, 100000, 0, 0}, {2, 20000, 20000, 9}}, kSrtf) == 2);
    // Two leaders: the nearest release, whatever their own length; then the usual order.
    CHECK(pick({{1, 30000, 30000, 0, 25000}, {2, 90000, 90000, 0, 9000}}, kSrtf) == 2);
    CHECK(pick({{1, 30000, 30000, 0, 9000}, {2, 29000, 29000, 0, 9000}}, kSrtf) == 2);
    CHECK(pick({{5, 30000, 30000, 0, 9000}, {4, 30000, 30000, 0, 9000}}, kSrtf) == 4);
    // The wait bound holds against leaders too, and a leader ages like any other prompt.
    CHECK(pick({{1, 100000, 100000, 0, 60000}, {2, 20000, 20000, N}}, kSrtf) == 2);
    CHECK(pick({{1, 100000, 100000, N, 60000}, {2, 20000, 20000, N}}, kSrtf) == 1);
    CHECK(pick({{1, 100000, 100000, N, 60000}, {2, 20000, 20000, N + 1}}, kSrtf) == 2);
    // Short prompts keep their micro-turns.
    PrefillFairness f;
    for (int turn = 0; turn < 8; ++turn) {
        const auto p = plan({{1, 131072, 131072, 0, 90000}, {3, 100, 100, 0}}, kSrtf, &f);
        CHECK(p.size() == 1u && p[0].is_short == (turn % 4 != 3));
    }
}

// The scheduler before DS41_PREFILL_SRTF, copied.
static std::vector<PrefillSlicePlan> legacy_plan(const std::vector<PrefillQueueItem>& queue, int32_t fixed_long_chunk,
                                                 int32_t short_thresh, int32_t max_short, PrefillFairness* fairness) {
    std::vector<PrefillQueueItem> shorts, longs;
    for (const auto& q : queue) {
        if (q.remaining_tokens <= 0) continue;
        (q.total_tokens <= short_thresh ? shorts : longs).push_back(q);
    }
    auto by_id = [](const PrefillQueueItem& a, const PrefillQueueItem& b) { return a.request_id < b.request_id; };
    std::sort(shorts.begin(), shorts.end(), by_id);
    std::sort(longs.begin(), longs.end(), [&](const auto& a, const auto& b) {
        if (a.wait_turns != b.wait_turns) return a.wait_turns > b.wait_turns;
        return by_id(a, b);
    });
    std::vector<PrefillSlicePlan> out;
    if (fairness && longs.empty()) fairness->consecutive_short = 0;
    if (!shorts.empty() && max_short > 0 && (!fairness || fairness->consecutive_short < 3)) {
        if (fairness && !longs.empty()) ++fairness->consecutive_short;
        for (const auto& s : shorts) {
            if (static_cast<int32_t>(out.size()) >= max_short) break;
            out.push_back({s.request_id, s.remaining_tokens, true});
        }
        return out;
    }
    if (!longs.empty()) {
        if (fairness) fairness->consecutive_short = 0;
        out.push_back({longs[0].request_id, std::min((fixed_long_chunk / 2) * 2, longs[0].remaining_tokens), false});
    }
    return out;
}

static void test_short_queue() {
    // Without batching only four fit. Four newer IDs below 100 arrive on every turn.
    for (auto order : {kRr, kSrtf}) {
        PrefillFairness fair;
        std::vector<PrefillQueueItem> q{{200, 50000, 50000}};
        for (uint64_t i = 0; i < 13; ++i) q.push_back({100 + i, 100, 100, 0, 0, 1 + i});
        for (unsigned turn = 0; turn < 5; ++turn) {
            for (uint64_t i = 1; i <= 4; ++i) {
                const auto n = 4 * turn + i;
                q.push_back({n, 64, 64, 0, 0, 20 + n});
            }
            const auto p = ds41::plan_interleaved_prefill(q, kChunk, 256, 4, &fair, order);
            if (turn == 3) {
                CHECK(p.size() == 1 && p[0].request_id == 200 && p[0].chunk_tokens == kChunk);
                continue;
            }
            CHECK(p.size() == 4 && p[0].request_id == 100 + 4 * std::min(turn, 3u));
            for (const auto& s : p) for (auto& r : q) if (r.request_id == s.request_id) r.remaining_tokens = 0;
        }
        // All fit, so keep the old order.
        CHECK(plan({{30, 64, 64, 0, 0, 1}, {20, 64, 64, 0, 0, 2}}, order)[0].request_id == 20);
    }
}

static void test_flag_off_is_legacy() {
    std::mt19937 rng(20u);
    PrefillFairness a, b, c;
    for (int it = 0; it < 50000; ++it) {
        std::vector<PrefillQueueItem> q;
        const int n = static_cast<int>(rng() % 9);
        for (int i = 0; i < n; ++i) {
            const int32_t total = (rng() % 3) ? 513 + static_cast<int32_t>(rng() % 140000) : 1 + static_cast<int32_t>(rng() % 512);
            q.push_back({static_cast<uint64_t>(i * 3 + 1), static_cast<int32_t>(rng() % static_cast<uint32_t>(total + 1)), total,
                         static_cast<uint32_t>(rng() % 60u), rng() % 4u ? 0 : 1 + static_cast<int32_t>(rng() % 60000u)});
        }
        std::shuffle(q.begin(), q.end(), rng);
        const auto want = legacy_plan(q, kChunk, kShort, 16, &a);
        const auto off = plan(q, kRr, &b);
        const auto dflt = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, &c);
        CHECK(want.size() == off.size() && want.size() == dflt.size());
        CHECK(a.consecutive_short == b.consecutive_short && a.consecutive_short == c.consecutive_short);
        for (size_t i = 0; i < want.size(); ++i)
            for (const auto& got : {off[i], dflt[i]})
                CHECK(got.request_id == want[i].request_id && got.chunk_tokens == want[i].chunk_tokens && got.is_short == want[i].is_short);
        // Pairing without the flag: only when nobody else waits, as before, and no held request can
        // resume after the first chunk.
        size_t waiting = 0;
        for (const auto& e : q) waiting += e.remaining_tokens > 0;
        for (const auto& e : q)
            if (e.remaining_tokens > 0)
                CHECK(ds41::prefill_must_yield_after_chunk(q, e.request_id, kShort, kRr, kChunk) ==
                      (waiting > 1u || (e.unblock_tokens > 0 && e.unblock_tokens <= kChunk)));
    }
}

// Whatever the order, a prompt runs in the chunks it gets alone: same sizes, same boundaries.
static void test_chunks_do_not_depend_on_order() {
    std::mt19937 rng(7u);
    for (int trial = 0; trial < 300; ++trial) {
        const int n = 2 + static_cast<int>(rng() % 6);
        std::vector<int32_t> total;
        for (int i = 0; i < n; ++i) total.push_back(600 + static_cast<int32_t>(rng() % 140000));
        for (const PrefillOrder o : {kRr, kSrtf, PrefillOrder{true, 2u}}) {
            std::vector<PrefillQueueItem> q;
            for (int i = 0; i < n; ++i) q.push_back({static_cast<uint64_t>(i), total[size_t(i)], total[size_t(i)], 0, i % 3 ? 0 : 1 + i});
            std::vector<int32_t> done(static_cast<size_t>(n), 0);
            PrefillFairness f;
            for (;;) {
                const auto p = plan(q, o, &f);
                if (p.empty()) break;
                const size_t i = p[0].request_id;
                CHECK(done[i] % kChunk == 0 && p[0].chunk_tokens == std::min(kChunk, total[i] - done[i]));
                for (auto& e : q) ++e.wait_turns;
                done[i] += p[0].chunk_tokens;
                q[i].remaining_tokens -= p[0].chunk_tokens;
                q[i].wait_turns = 0;
            }
            CHECK(done == total);
        }
    }
}

// No starvation: shorter prompts and micro prompts arrive without end, and still no waiting prompt
// goes more than max_wait_turns + 4 * Q turns without a chunk (Q = most long prompts at once).
static void test_wait_bound() {
    std::mt19937 rng(99u);
    uint32_t worst = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const size_t Q = 2 + rng() % 11;
        std::vector<PrefillQueueItem> q{{1, 131072, 131072, 0}};
        uint64_t next_id = 2;
        PrefillFairness f;
        std::map<uint64_t, uint32_t> gap; // turns since the last chunk, counted here
        int big_chunks = 0;
        for (int turn = 0; turn < 3000 && big_chunks < 8; ++turn) {
            while (q.size() < Q) { // every third trial: the newcomers are all leaders
                const int32_t left = 513 + static_cast<int32_t>(rng() % 3000);
                q.push_back({next_id++, left, 4000, 0, trial % 3 ? 0 : left});
            }
            if (trial % 2) q.push_back({next_id++, 100, 100, 0}); // a micro prompt every turn
            const auto p = plan(q, kSrtf, &f);
            CHECK(!p.empty());
            for (auto& e : q) { ++e.wait_turns; ++gap[e.request_id]; }
            for (const auto& s : p) {
                auto it = std::find_if(q.begin(), q.end(), [&](const auto& e) { return e.request_id == s.request_id; });
                CHECK(it != q.end());
                if (!s.is_short) {
                    CHECK(gap[s.request_id] <= N + 4u * static_cast<uint32_t>(Q) + 1u);
                    worst = std::max(worst, gap[s.request_id]);
                }
                big_chunks += s.request_id == 1;
                gap[s.request_id] = 0;
                it->wait_turns = 0;
                it->remaining_tokens -= s.chunk_tokens;
                if (it->remaining_tokens <= 0) q.erase(it);
            }
        }
        CHECK(big_chunks == 8); // the 128K prompt finished
    }
    CHECK(worst > N); // the bound was exercised
    // Without the bound the same traffic starves the prompt for good.
    std::vector<PrefillQueueItem> q{{1, 131072, 131072, 0}, {2, 2000, 2000, 0}};
    for (int turn = 0; turn < 1000; ++turn) {
        CHECK(pick(q, PrefillOrder{true, UINT32_MAX}) != 1);
        ++q[0].wait_turns;
        ++q[1].request_id;
    }
    std::printf("  wait bound: longest wait %u turns (bound %u + 4 per long prompt)\n", worst, N);
}

static void test_pairing_rule() {
    const std::vector<PrefillQueueItem> four{{1, 131072, 131072, 0}, {2, 131072, 131072, 0}, {3, 131072, 131072, 0}, {4, 131072, 131072, 0}};
    CHECK(!ds41::prefill_must_yield_after_chunk(four, 1, kShort, kSrtf, kChunk));
    CHECK(ds41::prefill_must_yield_after_chunk(four, 1, kShort, kRr, kChunk));
    CHECK(!ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 40}}, 1, kShort, kSrtf, kChunk)); // alone: always
    CHECK(!ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0}}, 1, kShort, kRr, kChunk));
    // A short prompt waits.
    CHECK(ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0}, {2, 100, 100, 0}}, 1, kShort, kSrtf, kChunk));
    // Another prompt's bound expires at the next boundary; one turn earlier it does not.
    CHECK(ds41::prefill_must_yield_after_chunk({{1, 32768, 131072, 0}, {2, 131072, 131072, N - 1}}, 1, kShort, kSrtf, kChunk));
    CHECK(!ds41::prefill_must_yield_after_chunk({{1, 32768, 131072, 0}, {2, 131072, 131072, N - 2}}, 1, kShort, kSrtf, kChunk));
    // The chosen prompt runs only because of its age.
    CHECK(ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, N}, {2, 32768, 32768, 0}}, 1, kShort, kSrtf, kChunk));
    // A held request can resume after the first chunk of the pair (alone in the queue, both orders);
    // one row later it cannot. Another prompt's leader state does not matter.
    for (const PrefillOrder o : {kRr, kSrtf}) {
        CHECK(ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0, 1}}, 1, kShort, o, kChunk));
        CHECK(ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0, kChunk}}, 1, kShort, o, kChunk));
        CHECK(!ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0, kChunk + 1}}, 1, kShort, o, kChunk));
    }
    CHECK(!ds41::prefill_must_yield_after_chunk({{1, 131072, 131072, 0, 60000}, {2, 131072, 131072, 0, 9000}}, 1, kShort, kSrtf, kChunk));
}

static void test_cut_cadence() {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    ps::Config deadline = cfg;
    deadline.adaptive = false;
    const ps::CostModel cost{};
    for (int rows : {2048, 8192, 16384}) {
        for (bool last : {false, true}) {
            const ps::Chunk k{rows, false, last, last ? 0 : 60000};
            for (int at = 0; at <= 19; at = at ? at + 1 : 2) {
                for (double slack = -50.0; slack <= 2500.0; slack += 25.0) {
                    const uint32_t alone = ps::plan_cut(cfg, cost, at, k, 2, slack);
                    const uint32_t queued = ps::plan_cut(cfg, cost, at, k, 2, slack, true);
                    CHECK(alone == ps::plan_cut(cfg, cost, at, k, 2, slack, false));
                    CHECK(ps::valid_mask(queued) && (queued & (queued - 1u)) == 0u && (queued & ps::kEngramNoYieldMask) == 0u);
                    CHECK(queued == 0u || (alone != 0u && queued >= alone)); // never an earlier or an extra cut
                    const uint32_t d = ps::plan_cut(deadline, cost, at, k, 2, slack);
                    if ((d & ps::kEngramNoYieldMask) == 0u && (last || d != (1u << 20))) CHECK(queued == d);
                    CHECK(ps::plan_cut(deadline, cost, at, k, 2, slack, true) == d);
                    CHECK(ps::plan_cut(cfg, cost, at, k, 0, slack, true) == 0u); // no decoders, no cut
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step-loop model
// ---------------------------------------------------------------------------
struct Policy { PrefillOrder order; bool queue_cadence; bool pairing; };
struct Job { double at; int32_t prompt; int32_t gen; };
struct Result {
    std::vector<double> ttft;   // seconds after the prompt's arrival, by job
    std::vector<double> finish; // seconds
    double max_gap = 0.0;       // longest pause of a decoding stream, seconds
    double wall = 0.0;
    int pairs = 0;
    double mean() const { double s = 0; for (double t : ttft) s += t; return s / double(ttft.size()); }
    double median() const { auto v = ttft; std::sort(v.begin(), v.end()); return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]); }
    double last() const { return *std::max_element(ttft.begin(), ttft.end()); }
};

static Result simulate(const std::vector<Job>& jobs, const Policy& pol) {
    struct Req { int32_t left; uint32_t wait = 0; int32_t gen = 0; bool here = false; bool prefilled = false; double last_tok = 0; };
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    ps::CostModel cost{};
    cost.layer_ms_16k = 47.2 * 0.92; // 0.944 s per 16K chunk including the per-chunk rest below
    const double chunk_rest_ms = 0.08 * 944.0;
    std::vector<Req> r;
    for (const auto& j : jobs) r.push_back({j.prompt});
    Result out;
    out.ttft.assign(jobs.size(), 0.0);
    out.finish.assign(jobs.size(), 0.0);
    double t = 0.0, last_decode = -1e9, prompt_t0 = 0.0;
    PrefillFairness fair;
    int owner = -1, last_owner = -1, layer = 0, held = 0;
    ps::Chunk chunk{};
    for (int guard = 0; guard < 2000000; ++guard) {
        int decoders = 0, open = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            r[i].here = r[i].here || jobs[i].at * 1e3 <= t;
            open += r[i].left > 0 || r[i].gen > 0;
            decoders += r[i].prefilled && r[i].gen > 0;
        }
        if (!open) break;
        const double slack = std::max(last_decode, t - cfg.gap_ms) + cfg.gap_ms - t;
        std::vector<PrefillQueueItem> q;
        for (size_t i = 0; i < r.size(); ++i)
            if (r[i].here && r[i].left > 0) q.push_back({i, r[i].left, jobs[i].prompt, r[i].wait});
        auto queued = [&](int id) {
            return pol.queue_cadence && std::any_of(q.begin(), q.end(), [&](const auto& e) {
                return static_cast<int>(e.request_id) != id && e.remaining_tokens >= cfg.min_rows; });
        };
        // One piece of the chunk, from `layer` to the planned cut or its end.
        auto advance = [&]() {
            const uint32_t cut = ps::in_grace(cfg, cost, layer, chunk, t - prompt_t0)
                ? 0u : ps::plan_cut(cfg, cost, layer, chunk, decoders, slack, queued(owner));
            int to = 21;
            if (cut) for (to = 0; !((cut >> to) & 1u);) ++to;
            t += double(std::min(to, 20) - layer) * cost.layer_ms(chunk.rows) + (cut ? cost.overhead_ms : 0.0);
            layer = to;
            if (cut) return;
            t += chunk_rest_ms * double(chunk.rows) / 16384.0 + (chunk.last ? cost.tail_ms : 0.0) + (chunk.first ? cost.start_ms : 0.0);
            Req& o = r[size_t(owner)];
            o.left -= chunk.rows;
            if (o.left <= 0) {
                o.prefilled = true;
                o.gen = jobs[size_t(owner)].gen - 1;
                o.last_tok = t;
                out.ttft[size_t(owner)] = t * 1e-3 - jobs[size_t(owner)].at;
                if (o.gen <= 0) out.finish[size_t(owner)] = t * 1e-3;
            }
            owner = -1;
        };
        const int just = owner;
        bool worked = false;
        if (owner >= 0) {
            const bool hold = decoders > 0 && !ps::in_grace(cfg, cost, layer, chunk, t - prompt_t0) &&
                ps::hold_for_decode(cfg, cost, layer, chunk, slack, held, false);
            held = hold ? held + 1 : 0;
            if (!hold) { advance(); worked = true; }
        } else if (!q.empty()) {
            const auto p = plan(q, pol.order, &fair);
            for (const auto& e : q) ++r[e.request_id].wait;
            for (const auto& s : p) r[s.request_id].wait = 0;
            worked = true;
            if (p[0].is_short) {
                t += 60.0;
                for (const auto& s : p) {
                    Req& o = r[s.request_id];
                    o = {0, 0, jobs[s.request_id].gen - 1, true, true, t};
                    out.ttft[s.request_id] = t * 1e-3 - jobs[s.request_id].at;
                }
            } else {
                const int id = static_cast<int>(p[0].request_id);
                Req& o = r[size_t(id)];
                ds41::paired_32k::Paired32kPlanInput in{};
                in.feature_enabled = in.cluster_agreed_ready = true;
                in.resident_decoders = decoders;
                in.prefill_done = jobs[size_t(id)].prompt - o.left;
                in.prompt_len = jobs[size_t(id)].prompt;
                in.first_chunk_planned = p[0].chunk_tokens;
                in.other_prefill_queued = ds41::prefill_must_yield_after_chunk(q, p[0].request_id, kShort, pol.order, p[0].chunk_tokens);
                const auto pr = ds41::paired_32k::plan_paired_32k(in);
                if (last_owner != id) prompt_t0 = t;
                last_owner = owner = id;
                const int rows = pol.pairing && pr.eligible ? pr.total_tokens : p[0].chunk_tokens;
                if (rows > p[0].chunk_tokens) {
                    ++out.pairs;
                    for (const auto& e : q) if (static_cast<int>(e.request_id) != id) ++r[e.request_id].wait;
                }
                chunk = {rows, in.prefill_done == 0, rows == o.left, o.left - rows};
                layer = 0;
                advance();
            }
        }
        // One decode step for every stream that did not get its first token in this step.
        bool any = false;
        for (size_t i = 0; i < r.size(); ++i) any = any || (r[i].prefilled && r[i].gen > 0 && static_cast<int>(i) != just);
        if (any) {
            t += 30.0;
            last_decode = t;
            for (size_t i = 0; i < r.size(); ++i) {
                Req& o = r[i];
                if (!o.prefilled || o.gen <= 0 || o.last_tok >= t - 30.0) continue;
                out.max_gap = std::max(out.max_gap, (t - o.last_tok) * 1e-3);
                o.last_tok = t;
                o.gen -= std::min(o.gen, 3); // accepted drafts
                if (o.gen <= 0) out.finish[i] = t * 1e-3;
            }
        } else if (!worked) {
            t += 1.0;
        }
    }
    out.wall = t * 1e-3;
    return out;
}

static void show(const char* what, const Result& x) {
    std::printf("  %-34s ttft first %5.1f mean %5.1f median %5.1f last %5.1f s, longest pause %4.2f s, %d pairs\n", what,
                *std::min_element(x.ttft.begin(), x.ttft.end()), x.mean(), x.median(), x.last(), x.max_gap, x.pairs);
}

static void test_model() {
    const Policy before{kRr, false, true}, eager{kSrtf, false, true}, now{kSrtf, true, true};
    auto same = [](int n, int32_t prompt, double gap_s, int32_t gen) {
        std::vector<Job> j;
        for (int i = 0; i < n; ++i) j.push_back({i * gap_s, prompt, gen});
        return j;
    };
    {
        const auto jobs = same(4, 131072, 0.0, 2000);
        const auto a = simulate(jobs, before), b = simulate(jobs, eager), c = simulate(jobs, now);
        show("4 x 128K round-robin", a); show("4 x 128K shortest, cut per layer", b); show("4 x 128K shipped", c);
        CHECK(a.pairs == 0 && c.pairs == 4); // the first prompt runs in pairs, the rest beside decoders
        CHECK(c.ttft[0] < 9.0 && a.ttft[0] > 24.0);
        CHECK(c.mean() < 23.0 && c.mean() < 0.80 * a.mean() && c.mean() < b.mean());
        CHECK(c.last() < b.last() && c.last() < 1.25 * a.last());
        CHECK(c.max_gap < 0.60);
    }
    for (int n : {4, 8}) {
        const auto jobs = same(n, 100000, 0.0, 2000);
        const auto a = simulate(jobs, before), c = simulate(jobs, now);
        show(n == 4 ? "4 x 100K round-robin" : "8 x 100K round-robin", a);
        show(n == 4 ? "4 x 100K shipped" : "8 x 100K shipped", c);
        CHECK(c.mean() < 0.80 * a.mean() && c.median() < 0.80 * a.median() && c.last() < 1.30 * a.last());
    }
    {
        // Staggered C4: single-chunk prompts inside DS41_PREFILL_SLICE_GRACE_MS. Nothing may change.
        for (double gap : {0.0, 0.25, 0.5, 1.0, 2.0}) {
            const auto jobs = same(4, 15500, gap, 400);
            const auto a = simulate(jobs, before), c = simulate(jobs, now);
            if (gap == 0.5) { show("4 x 15.5K staggered, round-robin", a); show("4 x 15.5K staggered, shipped", c); }
            CHECK(a.ttft == c.ttft && a.finish == c.finish && a.wall == c.wall && a.max_gap == c.max_gap);
        }
        // Prompts of slightly different length may swap places; the total does not get worse.
        std::vector<Job> jobs{{0.0, 15600, 400}, {0.3, 15550, 400}, {0.6, 15500, 400}, {0.9, 15450, 400}};
        const auto a = simulate(jobs, before), c = simulate(jobs, now);
        CHECK(c.wall <= a.wall + 0.05 && c.mean() <= a.mean() + 0.05 && c.max_gap <= a.max_gap + 0.05);
    }
    {
        // A 1.5K follow-up arrives while three 128K prompts wait.
        const std::vector<Job> jobs{{0.0, 131072, 400}, {0.0, 131072, 400}, {0.0, 131072, 400}, {3.0, 1500, 400}};
        const auto a = simulate(jobs, before), c = simulate(jobs, now);
        std::printf("  1.5K follow-up behind 3 x 128K: %.2f s round-robin, %.2f s shipped\n", a.ttft[3], c.ttft[3]);
        CHECK(c.ttft[3] < 2.3 && c.ttft[3] < a.ttft[3]);
    }
    {
        // The wait bound must not turn shortest-first back into round-robin.
        const Policy unbounded{PrefillOrder{true, UINT32_MAX}, true, true};
        CHECK(simulate(same(4, 131072, 0.0, 2000), now).ttft == simulate(same(4, 131072, 0.0, 2000), unbounded).ttft);
        CHECK(simulate(same(8, 100000, 0.0, 2000), now).mean() < 1.08 * simulate(same(8, 100000, 0.0, 2000), unbounded).mean());
    }
}

// next_long_chunk(): the same number of chunks as without it, no short one that could have been avoided, and a border
// that is always the same for a prompt.
static void test_even_chunks() {
    constexpr int32_t C = 16384, kEven = ds41::kPrefillEvenRowsTp2;
    int64_t changed = 0;
    for (int32_t total = 1; total <= 327680; total += total < 70000 ? 1 : 37) {
        const int32_t n = (total + C - 1) / C, rest = total - (n - 1) * C;
        int32_t count = 0, shortest = C;
        for (int32_t left = total; left > 0; ++count) {
            const int32_t rows = ds41::next_long_chunk(left, C, {kEven});
            CHECK(rows > 0 && rows <= C && rows <= left);
            CHECK(rows == left || rows % 128 == 0);
            CHECK(ds41::next_long_chunk(left, C, {}) == std::min(left, C));
            ds41::PrefillQueueItem item{7, left, total};
            item.chunks.even_rows = kEven;
            const auto plan = ds41::plan_interleaved_prefill({item}, C, 512, 4);
            CHECK(plan.size() == 1u && (plan[0].is_short || plan[0].chunk_tokens == rows));
            shortest = std::min(shortest, rows);
            left -= rows;
        }
        CHECK(count == n);
        const bool can = n > 1 && rest >= 1025 && rest < kEven && (total / n + 127) / 128 * 128 >= kEven;
        CHECK(can ? shortest > rest && shortest >= kEven - 128 * n : shortest == rest);
        changed += can ? 1 : 0;
    }
    CHECK(changed > 0);
    for (const char* on : {static_cast<const char*>(nullptr), "", "1"}) {
        CHECK(ds41::prefill_even_rows(on, 2) == kEven);
        for (const int world : {1, 3, 4}) CHECK(ds41::prefill_even_rows(on, world) == 0);
    }
    CHECK(ds41::prefill_even_rows("0", 2) == 0 && ds41::prefill_even_rows("9000", 2) == 9000);
    CHECK(ds41::prefill_even_rows("9000", 4) == 0);
    // DS41_PREFIX_RESUME=1 ends the first chunk behind a cached prefix where a full one ends: no even chunks with it.
    CHECK(ds41::prefill_even_rows(nullptr, 2, /*full_only=*/true) == 0 && ds41::prefill_even_rows("10240", 2, true) == 0);
}

// DS41_PREFILL_LONG_ROWS: the last one to three chunks are longer if that makes one chunk less, all others stay as they are.
static void test_long_chunks() {
    constexpr int32_t C = 16384, L = ds41::kLongChunkRows, kEven = ds41::kPrefillEvenRowsTp2, kMore = L - C;
    const ds41::ChunkRule today{kEven}, rule{kEven, L};
    const auto cut = [&](int32_t left, const ds41::ChunkRule& r) {
        std::vector<int32_t> rows;
        for (; left > 0; left -= rows.back()) rows.push_back(ds41::next_long_chunk(left, C, r));
        return rows;
    };
    int64_t saved = 0;
    for (int32_t total = 1; total <= 327680; total += total < 90000 ? 1 : 37) {
        const int32_t n = (total + C - 1) / C, rest = total - (n - 1) * C, last = (rest + kMore - 1) / kMore;
        const bool fewer = n > 1 && last <= std::min(n - 1, 3);
        const auto rows = cut(total, rule);
        const auto count = static_cast<int32_t>(rows.size());
        CHECK(count == n - (fewer ? 1 : 0));
        if (!fewer) CHECK(rows == cut(total, today));
        int32_t left = total;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t m = rows[static_cast<size_t>(i)];
            CHECK(m > 0 && m <= L && m <= left && (m == left || m % 128 == 0));
            if (fewer) CHECK(i < count - last ? m == C : m > C); // so all chunks before the longer ones start on the grid
            if (fewer && i >= count - last) CHECK(m <= rows[static_cast<size_t>(count - last)]);
            ds41::PrefillQueueItem item{7, left, total};
            item.chunks = rule;
            const auto plan = ds41::plan_interleaved_prefill({item}, C, 512, 4);
            CHECK(plan.size() == 1u && (plan[0].is_short || plan[0].chunk_tokens == m));
            left -= m;
        }
        saved += n - count;
    }
    CHECK(saved > 0);
    using Rows = std::vector<int32_t>;
    const auto full_then = [&](size_t n, Rows end) { Rows r(n, C); r.insert(r.end(), end.begin(), end.end()); return r; };
    // The lengths of the prefill benchmark: a rest of a few rows goes into the last chunk.
    CHECK(cut(16405, rule) == Rows{16405} && cut(32786, rule) == full_then(1, {16402}) && cut(65556, rule) == full_then(3, {16404}));
    CHECK(cut(131092, rule) == full_then(7, {16404}) && cut(262161, rule) == full_then(15, {16401}));
    // Real prompts: 33K, 34K, 36.5K, 50.5K, 70K and one of 256K with a longer rest.
    CHECK(cut(32996, rule) == full_then(1, {16612}) && cut(34000, rule) == full_then(1, {17616}));
    CHECK(cut(36507, rule) == (Rows{18304, 18203}) && cut(50506, rule) == full_then(2, {17738}));
    CHECK(cut(70001, rule) == full_then(1, {17920, 17920, 17777}) && cut(267144, rule) == full_then(13, {18176, 18048, 17928}));
    // Behind a cached beginning only the rows that are left count: 70,000 tokens, of which 32,768 or 33,000 are there.
    CHECK(cut(70000 - 32768, rule) == cut(37232, today) && cut(70000 - 33000, rule) == cut(37000, today));
    CHECK(cut(70000 - 33280, rule) == (Rows{18432, 18288}) && cut(131092 - 16384, rule) == full_then(6, {16404}));
    CHECK(cut(131092 - 20000, rule) == cut(111092, today)); // 6 x 16,384 + 12,788: nothing to save
    // Behind a checkpoint the server cuts the first chunk to what checkpoint_gate() allows, and the rule sees the rest.
    const auto behind = [&](int32_t prompt, int32_t cached) {
        namespace pr = ds41::prefix_resume;
        pr::Provenance made;
        made.relaxed_end = cached;
        const auto gate = pr::checkpoint_gate(0, cached, prompt, C, made, pr::with_class_min({}, 1025)); // DS41_PREFIX_CLASS_MIN_M as shipped
        CHECK(gate.allowed() && gate.first_chunk > 0);
        Rows r{std::min(gate.first_chunk, ds41::next_long_chunk(prompt - cached, C, rule))};
        const auto rest = cut(prompt - cached - r[0], rule);
        r.insert(r.end(), rest.begin(), rest.end());
        return r;
    };
    CHECK(behind(70000, 33280) == (Rows{3952, 16384, 16384}));
    CHECK(behind(100353, 34816) == (Rows{13108, 16384, 18048, 17997})); // the last two take the rest in
    for (const char* unset : {static_cast<const char*>(nullptr), ""}) CHECK(ds41::prefill_long_rows(unset, 2, C) == L && ds41::prefill_long_rows(unset, 2, 8192) == 0);
    for (const char* off : {"0", "16384", "-1", "9000"}) CHECK(ds41::prefill_long_rows(off, 2, C) == 0);
    CHECK(ds41::prefill_long_rows("1", 2, C) == L && ds41::prefill_long_rows("99999", 2, C) == L);
    CHECK(ds41::prefill_long_rows("17500", 2, C) == 17408 && ds41::prefill_long_rows("1", 2, 8192) == 0);
    for (const int world : {1, 3, 4}) CHECK(ds41::prefill_long_rows("1", world, C) == 0 && ds41::prefill_long_rows(nullptr, world, C) == 0);
}

// What a start still takes decides between chunks of 16,384 and 8,192 rows.
static void test_start_memory() {
    constexpr int32_t C = 16384;
    for (const int world : {1, 2, 3, 4}) CHECK(ds41::chunk_start_mib(world, C) >= ds41::chunk_start_mib(world, 8192) + 1700);
    CHECK(ds41::chunk_start_mib(1, C) == 4651 && ds41::chunk_start_mib(2, C) == 3586); // as before: the rest is checked elsewhere
    // Three and four nodes: at least the sum of the known buffers (W=3 includes +640 MiB L20/wide/4K-tap reservations).
    CHECK(ds41::chunk_start_mib(3, C) >= 6350 && ds41::chunk_start_mib(4, C) >= 5377);
}

// Longer chunks need the shipped value of the settings that they rest on.
static void test_long_chunk_settings() {
    for (const auto& s : ds41::kLongChunkSettings) unsetenv(s.name);
    CHECK(ds41::long_chunk_blocker() != nullptr && std::strcmp(ds41::long_chunk_blocker(), "DS41_TP2_AVG_CAP") == 0); // unset = a fixed number
    setenv("DS41_TP2_AVG_CAP", "auto", 1); // as the launcher does
    CHECK(ds41::long_chunk_blocker() == nullptr);
    for (const auto& s : ds41::kLongChunkSettings) {
        setenv(s.name, "", 1);
        CHECK(ds41::long_chunk_blocker() == (s.unset_ok ? nullptr : s.name));
        setenv(s.name, s.shipped, 1);
        CHECK(ds41::long_chunk_blocker() == nullptr);
        for (const char* other : {"-1", "272", "2048", "yes", std::strcmp(s.shipped, "0") == 0 ? "1" : "0"}) {
            setenv(s.name, other, 1);
            CHECK(ds41::long_chunk_blocker() == s.name);
        }
        if (s.unset_ok) unsetenv(s.name);
        else setenv(s.name, s.shipped, 1);
    }
    unsetenv("DS41_TP2_AVG_CAP");
}

// Short prompts keep coming next to an answer that has little in reserve. Returns the steps in which the long prompt ran, with
// the bookkeeping of the engine or with the one before note_prefill_hold().
static std::vector<int> held_long_turns(int world, bool now, int32_t prompt, double decode_ms, double slack_ms) {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    cfg.grace_ms = ps::default_grace_ms(world);
    ps::CostModel cost{};
    cost.decode_ms = decode_ms;
    PrefillFairness fair;
    std::vector<int> ran;
    uint32_t wait = 0;
    int held = 0;
    for (int step = 0; step < 400; ++step) {
        PrefillOrder order = kSrtf;
        order.one_group = world <= 2; // the experts are on the drive
        std::vector<PrefillQueueItem> q{{1, prompt, prompt, wait}, {uint64_t(2 + step), 100, 100}};
        PrefillFairness ahead = fair; // a look ahead, not a turn
        const auto next = plan(q, order, &ahead);
        bool hold = false;
        if (!next[0].is_short) {
            const int rows = next[0].chunk_tokens;
            const ps::Chunk k{rows, true, rows == prompt, prompt - rows};
            hold = !ps::in_grace(cfg, cost, 0, k, 0.0) && ps::hold_for_decode(cfg, cost, 0, k, slack_ms, held, true);
        }
        if (now) ds41::note_prefill_hold(hold, false, held, order);
        else held = hold ? held + 1 : 0;
        if (hold) q.clear();
        else ++wait;
        const auto p = plan(q, order, &fair);
        CHECK(p.empty() == hold);
        if (!p.empty() && !p[0].is_short) { ran.push_back(step); wait = 0; }
    }
    return ran;
}

// Short prompts keep coming, and each stops `stops` times between two layers. While it goes on, nobody else is in the queue. Only
// packed short prompts are that long (DS41_PACKED_SHORT_PREFILL=1 set by hand on three and four nodes, at least 2,048 tokens,
// or any with DS41_PREFILL_SLICE_FORCE). Returns the steps in which the long prompt started a chunk.
static std::vector<int> cut_short_long_turns(int world, bool now, int stops) {
    PrefillFairness fair;
    std::vector<int> ran;
    uint32_t wait = 0;
    int held = 0, left = 0;
    for (int step = 0; step < 400; ++step) {
        PrefillOrder order = kSrtf;
        order.one_group = world <= 2;
        const bool suspended = left > 0;
        std::vector<PrefillQueueItem> q;
        if (!suspended) q = {{1, 100000, 100000, wait++}, {uint64_t(2 + step), 2048, 2048}};
        if (now) ds41::note_prefill_hold(false, suspended, held, order);
        const auto p = ds41::plan_interleaved_prefill(q, 16384, 2048, 64, &fair, order);
        CHECK(p.empty() == suspended);
        if (suspended) { --left; continue; }
        if (p[0].is_short) left = stops;
        else { ran.push_back(step); wait = 0; }
    }
    return ran;
}

static void test_held_long_prompt() {
    for (const int world : {1, 2, 3, 4}) {
        for (const int stops : {1, 3}) {
            const auto now = cut_short_long_turns(world, true, stops), before = cut_short_long_turns(world, false, stops);
            const int round = 3 * (1 + stops); // three short prompts, each with its stops, then the long one
            CHECK(now.size() == size_t(400 / (round + 1)) && now[0] == round && now[1] == 2 * round + 1);
            CHECK(world <= 2 ? before == now : before.empty()); // never, on three and four nodes
        }
    }
    for (const int32_t prompt : {30000, 100000}) {
        for (const double decode_ms : {25.0, 45.0, 60.0}) {
            for (const double slack_ms : {60.0, 100.0}) {
                for (const int world : {1, 2, 3, 4}) {
                    const auto now = held_long_turns(world, true, prompt, decode_ms, slack_ms);
                    CHECK(now.size() == 66 && now[0] == 5 && now[1] == 11); // three short ones, two steps for the answers, its chunk
                    const auto before = held_long_turns(world, false, prompt, decode_ms, slack_ms);
                    CHECK(world <= 2 ? before == now : before.empty()); // never, on three and four nodes
                }
            }
        }
    }
    CHECK(held_long_turns(4, true, 30000, 25.0, 1000.0) == held_long_turns(4, false, 30000, 25.0, 1000.0)); // no hold, nothing changes

    // The step itself needs CUDA to run: it calls the same function and gives the result to the planner.
    std::ifstream f("src/engine/12_step_tp4.cuh");
    std::stringstream s;
    s << f.rdbuf();
    const std::string src = s.str();
    const size_t mark = src.find("ds41::note_prefill_hold(hold_prefill, slice.active(), slice.held, pf_order);");
    const size_t call = src.find("auto pf_plan = ds41::plan_interleaved_prefill(", mark);
    CHECK(mark != std::string::npos && call != std::string::npos && src.find("no_turn", mark) > call);
    std::puts("  a long prompt that waits for the answers, or for short ones that stop on the way, keeps its turn");
}

int main() {
    test_env();
    test_start_memory();
    test_long_chunk_settings();
    test_held_long_prompt();
    test_even_chunks();
    test_long_chunks();
    test_order();
    test_leader_priority();
    test_short_queue();
    test_flag_off_is_legacy();
    test_chunks_do_not_depend_on_order();
    test_wait_bound();
    test_pairing_rule();
    test_cut_cadence();
    test_model();
    std::puts("test_prefill_srtf_host: OK");
    return 0;
}
