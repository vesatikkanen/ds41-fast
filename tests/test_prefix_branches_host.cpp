// tests/test_prefix_branches_host.cpp: which parked states stay when several conversations have one beginning, and when one
// question is asked again and again. The limits, the choice of the state to evict, the matcher, the checkpoint gate and the
// replay planner are the ones that ship. The votes and the pages are left out, every request gets what it asks for.
// Pool does what the engine does around them, with DS41_PREFIX_BRANCHES on except in the comparison with v0.20.3.
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_limits.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <iterator>
#include <set>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace pr = ds41::prefix_resume;
using Manager = ds41::ParkedSlotPrefixManager;
using Tokens = std::vector<int32_t>;

struct Checkpoint {
    std::vector<uint16_t> win_ring_bf16, taps_bf16, last_hidden_bf16, dspark_win_kv_bf16;
    std::vector<float> carry_ckv, carry_cscore;
    bool on = false;
    bool valid() const { return on; }
};

struct ds41_engine_t {
    struct { uint32_t max_slots = 16; } cfg;
    Manager parked_mgr;
    int32_t prefix_chain_max = ds41::prefix_limits::chain_max_from_env();
    uint64_t prefix_ckpt_host_budget = ds41::prefix_limits::ckpt_host_budget_from_env();
    std::vector<std::array<Checkpoint, 2>> slot_checkpoints;
    std::vector<uint8_t> slot_in_use;
    std::vector<int32_t> evicted;
};

static bool flush_pending_async_checkpoint_locked(ds41_engine_t*) { return true; }
static bool evict_parked_slot_lockstep_locked(ds41_engine_t* e, int32_t slot) {
    REQUIRE(e->parked_mgr.evict_slot(slot));
    e->slot_checkpoints[static_cast<size_t>(slot)] = {};
    e->slot_in_use[static_cast<size_t>(slot)] = 0u;
    e->evicted.push_back(slot);
    return true;
}
#include "parked_limits.inc"

struct Request {
    int32_t slot = -1;
    int32_t reused = 0; // tokens of the prompt that it does not read again
    Tokens text;
    Manager::ShareLink link{};
    bool repeated = false; // the whole prompt was cached
    uint64_t begun = 0;    // the newest park serial when it came in
};

// The two notes that ds41_engine_submit makes for the choice of the switch, as they ship: without one of the lines in
// src/engine/14_c_api.cuh this test does not build.
namespace submit {
struct ActiveReq {
    Manager::ShareLink share_link{};
    uint64_t begun_serial = 0;
};
static void note_begin(const ds41_engine_t* engine, ActiveReq& r) {
#include "submit_notes/begun_serial.inc"
}
static void note_repeat(const ds41_engine_t* engine, const Manager::MatchResult& park_match, ActiveReq& r) {
#include "submit_notes/whole.inc"
}
} // namespace submit

struct Pool {
    ds41_engine_t e;
    Manager& m = e.parked_mgr;
    int running = 0;
    std::vector<int32_t> wrote; // tokens of the answer in each parked state
    // Other requests hold all but `left` of the slots the whole time (0 = none do).
    explicit Pool(uint32_t slots, uint64_t mib = 256, uint32_t left = 0) {
        e.cfg.max_slots = slots;
        e.prefix_ckpt_host_budget = mib << 20;
        e.slot_checkpoints.resize(slots);
        e.slot_in_use.assign(slots, 0u);
        for (uint32_t s = left; left > 0u && s < slots; ++s) e.slot_in_use[s] = 1u;
        wrote.resize(slots);
        REQUIRE(ds41::prefix_limits::branches_refusal(true, slots) == nullptr);
        m.set_branches(true);
    }
    // As ds41_engine_submit: the longest checkpoint, or a replay from another state if that reads less.
    Request attach(const Tokens& text) {
        const int32_t P = static_cast<int32_t>(text.size()), chunk = 16384;
        const auto th = pr::with_class_min({}, pr::class_min_override_from_env());
        const auto prov = [&](int32_t s) {
            pr::Provenance p;
            p.relaxed_end = m.parked(s)->kv_tokens - wrote[static_cast<size_t>(s)];
            return p;
        };
        const auto hit = m.find_longest_match_if(text.data(), text.size(), [&](const Manager::MatchResult& c) {
            return pr::checkpoint_gate(c.ckpt_id, c.hit_len, P, chunk, prov(c.slot_id), th, true).allowed();
        });
        pr::Plan plan;
        uint64_t tick = 0;
        int32_t donor = hit.found ? hit.slot_id : -1;
        for (const auto& c : m.lcp_candidates(text.data(), text.size(), pr::kEncoderCone + pr::kGranule)) {
            const auto q = pr::plan_best(2, {c.lcp, P, c.kv_tokens, chunk, prov(c.slot_id), th});
            if (!pr::resume_beats_checkpoint(q, hit.found, hit.hit_len, hit.exact_full_prompt)) continue;
            if (plan.found && (q.replay_start < plan.replay_start || (q.replay_start == plan.replay_start && c.lru_tick <= tick))) continue;
            plan = q;
            tick = c.lru_tick;
            donor = c.slot_id;
        }
        if (std::count(e.slot_in_use.begin(), e.slot_in_use.end(), 0u) == 0) {
            const int32_t v = m.select_lru_evict_slot(donor);
            REQUIRE(v >= 0 && evict_parked_slot_lockstep_locked(&e, v));
        }
        Request r;
        submit::ActiveReq noted;
        submit::note_begin(&e, noted);
        r.begun = noted.begun_serial;
        r.slot = static_cast<int32_t>(std::find(e.slot_in_use.begin(), e.slot_in_use.end(), 0u) - e.slot_in_use.begin());
        e.slot_in_use[static_cast<size_t>(r.slot)] = 1u;
        r.text = text;
        if (donor >= 0) {
            r.reused = plan.found ? plan.replay_start : hit.hit_len;
            r.link = {donor, m.parked_serial(donor), pr::shared_prefix_tokens(plan.found ? plan.keep_len : hit.hit_len)};
            r.repeated = !plan.found && hit.exact_full_prompt;
            if (!plan.found) {
                submit::note_repeat(&e, hit, noted);
                r.link.whole = noted.share_link.whole;
            }
            if (!plan.found) m.touch(donor); // a replay does not count as a use
        }
        ++running;
        return r;
    }
    // Answers and parks: a copied checkpoint of 5.4 MB at the prompt end, one that stays in the slot at the end. The answer to a
    // repeated question has read nothing and has only the second one. With max_tokens=1 (`answer` 0) the second one stands at the
    // prompt end. Returns the chat so far.
    Tokens finish(Request r, int32_t answer = kAnswer, int drafts = 1) {
        --running;
        while (!running && std::count(e.slot_in_use.begin(), e.slot_in_use.end(), 0u) < drafts) {
            const int32_t v = m.select_lru_evict_slot(r.slot);
            REQUIRE(v >= 0 && evict_parked_slot_lockstep_locked(&e, v));
        }
        const int32_t P = static_cast<int32_t>(r.text.size());
        r.text.resize(r.text.size() + static_cast<size_t>(answer), 7);
        wrote[static_cast<size_t>(r.slot)] = answer;
        const bool own_end = !r.repeated && answer > 0;
        auto& ck = e.slot_checkpoints[static_cast<size_t>(r.slot)];
        ck[0].win_ring_bf16.reserve(2700000);
        ck[0].on = own_end;
        ck[1].on = true;
        std::vector<Manager::CheckpointEntry> at{{1, P + answer}};
        if (own_end) at.push_back({0, P});
        REQUIRE(m.park_slot(r.slot, r.text, at, false, r.link));
        m.set_begun(r.slot, r.begun);
        REQUIRE(enforce_parked_limits_locked(&e, r.slot));
        REQUIRE(m.is_parked(r.slot) && ckpt_host_bytes_total(&e) <= e.prefix_ckpt_host_budget);
        return r.text;
    }
    // Parked states whose text begins with `head`.
    size_t states(const Tokens& head) const {
        size_t n = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(e.cfg.max_slots); ++s) {
            const auto* p = m.parked(s);
            n += p != nullptr && p->tokens.size() >= head.size() && std::equal(head.begin(), head.end(), p->tokens.begin());
        }
        return n;
    }
    static constexpr int32_t kAnswer = 32;
};

static Tokens text(int32_t n, int32_t id) {
    Tokens t(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) t[static_cast<size_t>(i)] = id * 1000 + i % 997;
    return t;
}
static Tokens add(Tokens t, int32_t n, int32_t id) {
    const Tokens more = text(n, id);
    t.insert(t.end(), more.begin(), more.end());
    return t;
}

// Somebody else's chat, three turns long, before everything else. Afterwards its next turn must read only what is new.
struct OtherChat {
    Tokens next = text(20000, 9);
    explicit OtherChat(Pool& p) {
        for (int k = 0; k < 3; ++k) next = add(p.finish(p.attach(next)), 300, 10 + k);
    }
    bool kept(Pool& p) const { return p.attach(next).reused >= static_cast<int32_t>(next.size()) - 300 - Pool::kAnswer; }
};

// Helper chats with one beginning, six turns each. In turns: each one ends before the next one asks. In bursts: all ask first.
static void test_helpers(uint32_t slots, uint64_t mib, int helpers, bool burst) {
    Pool p(slots, mib);
    const OtherChat other(p);
    const Tokens root = text(60000, 1);
    p.finish(p.attach(root));
    std::vector<Tokens> chat(static_cast<size_t>(helpers));
    int misses = 0;
    size_t most = 0;
    for (int h = 0; h < helpers; ++h) chat[static_cast<size_t>(h)] = add(root, 1000, 100 + h);
    for (int turn = 0; turn < 6; ++turn) {
        std::vector<Request> run;
        for (int h = 0; h < helpers; ++h) {
            auto& c = chat[static_cast<size_t>(h)];
            run.push_back(p.attach(c));
            misses += turn > 0 && run.back().reused < static_cast<int32_t>(c.size()) - 300 - Pool::kAnswer;
            if (burst) continue;
            c = add(p.finish(run.back()), 300, 1000 * (turn + 1) + h);
            most = std::max(most, p.states(root));
        }
        for (int h = 0; burst && h < helpers; ++h) {
            chat[static_cast<size_t>(h)] = add(p.finish(run[static_cast<size_t>(h)]), 300, 1000 * (turn + 1) + h);
            most = std::max(most, p.states(root));
        }
    }
    const Request sister = p.attach(add(root, 1000, 77)); // one more helper, later
    std::printf("  %u slots, %llu MiB, %d helpers %s: %d of %d turns read their own part again, at most %zu states, a new one reads %d\n",
                slots, static_cast<unsigned long long>(mib), helpers, burst ? "in bursts" : "in turns", misses, 5 * helpers, most,
                61000 - sister.reused);
    REQUIRE(misses == 0);
    REQUIRE(sister.reused >= 55000); // from the common beginning, or a replay behind it from one of the helpers
    p.finish(sister);
    REQUIRE(other.kept(p));
}

// Few slots and little checkpoint memory: one conversation still keeps its four states.
static void test_small(uint32_t slots, uint64_t mib, uint32_t left) {
    Pool p(slots, mib, left);
    const Tokens root = text(60000, 1);
    Tokens chat = root;
    for (int turn = 0; turn < 8; ++turn) chat = add(p.finish(p.attach(chat)), 300, 100 + turn);
    REQUIRE(p.states(root) == 4);
}

// Every helper asks something else beside its next turn (a title, a retry). The side question must not cost the helper its own part.
static void test_side_questions(uint32_t slots, int helpers) {
    Pool p(slots);
    const OtherChat other(p);
    const Tokens root = text(60000, 1);
    p.finish(p.attach(root));
    std::vector<Tokens> chat;
    for (int h = 0; h < helpers; ++h) chat.push_back(add(root, 1000, 100 + h));
    for (int turn = 0; turn < 8; ++turn) {
        for (int h = 0; h < helpers; ++h) {
            auto& c = chat[static_cast<size_t>(h)];
            const Request r = p.attach(c);
            REQUIRE(turn == 0 || r.reused >= static_cast<int32_t>(c.size()) - 300 - Pool::kAnswer);
            c = p.finish(r);
            p.finish(p.attach(add(c, 200, 9000 + 100 * turn + h)));
            c = add(c, 300, 1000 * (turn + 1) + h);
        }
    }
    REQUIRE(other.kept(p));
}

// Helpers, each at its own pace: what a chat has left behind goes before the last state of a slow one.
static void test_own_pace(int helpers) {
    std::mt19937 rng(20261228);
    for (int round = 0; round < 4; ++round) {
        Pool p(16);
        const OtherChat other(p);
        const Tokens root = text(60000, 1);
        p.finish(p.attach(root));
        std::vector<Tokens> chat;
        for (int h = 0; h < helpers; ++h) chat.push_back(add(root, 1000, 100 + h));
        std::vector<int> turns(static_cast<size_t>(helpers), 0);
        for (int k = 0; k < 10 * helpers; ++k) {
            const size_t h = rng() % static_cast<size_t>(helpers);
            const Request r = p.attach(chat[h]);
            REQUIRE(turns[h] == 0 || r.reused >= static_cast<int32_t>(chat[h].size()) - 1300); // its last short message may go
            chat[h] = add(p.finish(r), 300, 1000 + 10 * k + static_cast<int>(h));
            ++turns[h];
        }
        REQUIRE(other.kept(p));
    }
}

// One chat: exactly its last four states stay, as before branches were counted by themselves.
static void test_long_chat(uint32_t slots, bool shared_once) {
    Pool p(slots);
    const OtherChat other(p);
    const Tokens root = text(60000, 1);
    Tokens chat = root;
    if (shared_once) {
        const Tokens done = p.finish(p.attach(root));
        p.finish(p.attach(add(done, 1000, 2)));
        chat = add(done, 1000, 3);
    }
    std::vector<int32_t> mine;
    for (int turn = 0; turn < 40; ++turn) {
        const Request r = p.attach(chat);
        REQUIRE(turn == 0 || r.reused >= static_cast<int32_t>(chat.size()) - 300 - Pool::kAnswer);
        const Tokens first(chat.begin(), chat.begin() + (shared_once ? 61000 : 60000));
        p.e.evicted.clear();
        mine.push_back(r.slot);
        chat = add(p.finish(r), 300, 100 + turn);
        REQUIRE(p.states(first) == static_cast<size_t>(std::min(turn + 1, 4)));
        REQUIRE(p.e.evicted == (turn < 4 ? std::vector<int32_t>{} : std::vector<int32_t>{mine[mine.size() - 5u]}));
    }
    REQUIRE(other.kept(p));
}

// The same question with other words 40 times, and a chat in which every question is asked twice.
static void test_retries(uint32_t slots, uint64_t mib) {
    for (const bool goes_on : {false, true}) {
        Pool p(slots, mib);
        const OtherChat other(p);
        const Tokens root = text(60000, 1);
        Tokens chat = p.finish(p.attach(root));
        size_t most = 0;
        for (int k = 0; k < 40; ++k) {
            const Request r = p.attach(add(chat, 300, 100 + k));
            REQUIRE(r.reused >= static_cast<int32_t>(chat.size()) - Pool::kAnswer);
            const Tokens done = p.finish(r);
            most = std::max(most, p.states(root));
            if (!goes_on) continue;
            chat = p.finish(p.attach(add(chat, 300, 200 + k)));
            most = std::max(most, p.states(root));
        }
        std::printf("  %u slots, %llu MiB, %s: at most %zu states\n", slots, static_cast<unsigned long long>(mib),
                    goes_on ? "every question asked twice" : "one question asked 40 times", most);
        REQUIRE(other.kept(p));
    }
}

// The last question once or twice more ("try again", or two answers at the same time), then other chats, then the next turn. It
// starts from the prompt end of the question, and only the state of the first answer has that one: the states of the repeated
// answers go first. The question is the first, second or third of a chat, or of a helper that has a sister and
// asks `helper` tokens behind the common beginning.
static void test_turn_behind_repeat(uint32_t slots, int before, int32_t helper, int repeats, bool together) {
    Pool p(slots);
    for (int k = 0; k < 6; ++k) p.finish(p.attach(text(6000, 500 + k))); // older chats, they go before this one
    const Tokens root = text(20000, 1);
    Tokens question = helper > 0 ? add(root, helper, 2) : root;
    if (helper > 0) {
        p.finish(p.attach(root));
        p.finish(p.attach(add(root, 1000, 3)));
    }
    for (int k = 0; k < before; ++k) question = add(p.finish(p.attach(question)), 300, 10 + k);
    Tokens chat = p.finish(p.attach(question));
    std::vector<Request> run;
    for (int k = 0; k < repeats; ++k) {
        run.push_back(p.attach(question));
        REQUIRE(run.back().repeated);
        if (!together) chat = p.finish(run.back());
    }
    for (int k = 0; together && k < repeats; ++k) chat = p.finish(run[static_cast<size_t>(k)]);
    for (int k = 0; p.e.evicted.size() < static_cast<size_t>(before + repeats); ++k) p.finish(p.attach(text(6000, 600 + k)));
    chat = add(chat, 300, 2);
    const Request next = p.attach(chat);
    const int32_t own = 300 + Pool::kAnswer, read = static_cast<int32_t>(chat.size()) - next.reused;
    std::printf("  %u slots, question %d of a %s asked %d times%s: the next turn reads %d tokens, %d are its own\n", slots, before + 1,
                helper > 0 ? "helper" : "chat", repeats + 1, together ? " together" : "", read, own);
    if (slots == 64u && helper == 512) { // here the memory for checkpoints is full. Only the short state itself makes room, and it is cheap to read again
        REQUIRE(read <= own + helper);
        return;
    }
    REQUIRE(read == own);
    REQUIRE(p.states(question) == 1);
}

// An edited last question, answered with a single token. It has read rows of its own and is no repeat: the older question goes first.
static void test_edit_with_one_token() {
    Pool p(16, 256, 4);
    const Tokens chat = text(24064, 1);
    p.finish(p.attach(add(chat, 512, 2)));
    const Tokens edit = add(chat, 512, 3);
    p.finish(p.attach(edit), 0);
    for (int k = 0; p.e.evicted.empty(); ++k) p.finish(p.attach(text(6000, 600 + k)));
    const Request next = p.attach(add(edit, 2048, 4));
    std::printf("  an edit answered with one token: the next turn reads %d tokens, 2048 are its own\n", 26624 - next.reused);
    REQUIRE(next.reused == 24576);
}

// The same with a long last message. It has no checkpoint at its prompt end either, but it is no repeat and does not go first.
static void test_long_message_with_one_token() {
    Pool p(16, 256, 5);
    p.finish(p.attach(text(6000, 5)));
    const Tokens chat = add(p.finish(p.attach(text(6000, 1))), 30000, 2);
    p.finish(p.attach(chat), 0);
    for (int k = 0; p.e.evicted.size() < 2u; ++k) p.finish(p.attach(text(6000, 600 + k)));
    REQUIRE(p.states(chat) == 1);
}

// A question, asked again, then edited. The edit replays from the newer of the two states, which has to stay for that. The other
// one is not thrown out for it: only that one can answer the question once more without reading.
static void test_edit_behind_repeat() {
    Pool p(16, 256, 6);
    for (int k = 0; k < 4; ++k) p.finish(p.attach(text(6000, 500 + k)));
    const Tokens question = text(20000, 1);
    p.finish(p.attach(question));
    p.finish(p.attach(question));
    const Tokens edit(question.begin(), question.begin() + 19000);
    const Request busy = p.attach(text(6000, 600)); // takes the last free slot
    p.e.evicted.clear();
    const Request r = p.attach(add(edit, 500, 2));
    REQUIRE(p.e.evicted.size() == 1u && r.reused > 0);
    p.finish(r);
    p.finish(busy);
    REQUIRE(p.attach(question).repeated);
}

// A chat with long answers and a side question beside an idle chat: its older states and the side question go first. The next turn
// reads the last answer itself in any case.
static void test_long_answers() {
    for (const bool side : {false, true}) {
        Pool p(16, 256, 6);
        const Tokens idle = add(p.finish(p.attach(text(20000, 1))), 300, 2);
        Tokens chat = p.finish(p.attach(text(20000, 3)), side ? 32 : 3000);
        if (side) p.finish(p.attach(add(chat, 200, 4)), 3000);
        for (int k = 0; k < (side ? 1 : 2); ++k) chat = p.finish(p.attach(add(chat, 2000, 10 + k)), 3000);
        for (int k = 0; p.e.evicted.size() < 2u; ++k) p.finish(p.attach(text(6000, 600 + k)));
        REQUIRE(p.attach(idle).reused == 20000);
    }
}

// A repeated question with a long answer gives nothing back but costs nothing either: it goes before a newer chat loses its question.
static void test_long_repeat() {
    Pool p(16, 256, 5);
    const Tokens older = text(6000, 1), newer = text(24576, 2);
    p.finish(p.attach(older));
    p.finish(p.attach(older), 1200);
    const Tokens chat = p.finish(p.attach(newer));
    p.finish(p.attach(add(chat, 2000, 3)));
    for (int k = 0; p.e.evicted.empty(); ++k) p.finish(p.attach(text(6000, 600 + k)));
    const Request next = p.attach(add(chat, 300, 4));
    std::printf("  a long repeated answer beside a newer chat: the next turn of that one reads %d tokens, 332 are its own\n", 24908 - next.reused);
    REQUIRE(next.reused == 24576);
    REQUIRE(p.states(older) == 1);
}

struct Recorded {
    int32_t from, upto, own, id, cached;
};
#include "prefix_requests.inc"

struct Hash {
    uint64_t h = 14695981039346656037ULL;
    void add(uint64_t v) {
        for (int k = 0; k < 8; ++k) h = (h ^ ((v >> (8 * k)) & 255u)) * 1099511628211ULL;
    }
};

// One recorded run again: the tokens that every request takes over, and the slots in the order in which they were evicted.
template <size_t N>
static uint64_t replay_recorded(Pool& p, const Recorded (&run)[N], size_t& other) {
    std::vector<Tokens> prompt, chat;
    for (int k = 1; k < 3; ++k) p.finish(p.attach(text(2800, k)), 64); // the warm-up of the run
    Hash order;
    other = 0u;
    for (const Recorded& q : run) {
        const Tokens before = q.upto == 0 ? Tokens{} : (q.upto == 1 ? prompt : chat).at(static_cast<size_t>(q.from));
        prompt.push_back(add(before, q.own, q.id));
        const Request r = p.attach(prompt.back());
        other += r.reused != q.cached;
        chat.push_back(p.finish(r, 24));
        std::fill(chat.back().end() - 24, chat.back().end(), 1000000 + static_cast<int32_t>(chat.size())); // unlike any other text
    }
    for (const int32_t slot : p.e.evicted) order.add(static_cast<uint64_t>(slot));
    order.add(p.e.evicted.size());
    return order.h;
}

// Random states, links, uses, take-overs and evictions: every choice of the manager.
static uint64_t random_choices(Manager& m, uint32_t seed, int32_t slots) {
    std::mt19937 rng(seed);
    const auto below = [&](int32_t n) { return static_cast<int32_t>(rng() % static_cast<uint32_t>(n)); };
    Hash h;
    for (int op = 0; op < 4000; ++op) {
        const int32_t slot = below(slots), other = below(slots);
        if (m.is_parked(slot)) {
            const int what = below(8);
            if (what < 4) m.touch(slot);
            if (what == 4) m.adopt_slot(slot);
            if (what == 5) m.evict_slot(slot);
            if (what == 6) {
                for (const int32_t v : m.lineage_cap_victims(slot, 1 + below(5))) h.add(static_cast<uint64_t>(v)), m.evict_slot(v);
            }
        } else {
            Manager::ShareLink l{};
            const int32_t n = 300 + below(4000);
            if (m.is_parked(other) && below(4) != 0) l = {other, m.parked_serial(other), std::min(n, m.parked(other)->kv_tokens) / 128 * 128};
            REQUIRE(m.park_slot(slot, Tokens(static_cast<size_t>(n), 1), {{0, n - below(200)}, {1, n}}, false, l));
        }
        const int32_t v = m.select_lru_evict_slot(below(3) == 0 ? -1 : other);
        h.add(static_cast<uint64_t>(v + 1));
        h.add(m.total_parked_kv_tokens());
        if (v >= 0 && below(6) == 0) m.evict_slot(v);
    }
    return h.h;
}

// With the switch off everything is as in v0.20.3: the cached tokens are those of the live runs, the numbers for the order of the
// evictions were made with the code of v0.20.3 and this file.
static void test_off_is_the_released_order() {
    const auto run = [](const auto& requests, bool on, size_t& other) {
        Pool p(16);
        p.m.set_branches(on);
        return replay_recorded(p, requests, other);
    };
    size_t a = 0u, b = 0u;
    const uint64_t order_a = run(kRun_a, false, a), order_b = run(kRun_b, false, b);
    std::printf("  off, %zu recorded requests: %zu take over something else than live, orders %016llx %016llx\n",
                std::size(kRun_a) + std::size(kRun_b), a + b, static_cast<unsigned long long>(order_a), static_cast<unsigned long long>(order_b));
    REQUIRE(a == 0u && b == 0u);
    REQUIRE(order_a == 0x12362479019e05f4ULL && order_b == 0xa758e21f2d1787f2ULL);
    run(kRun_a, true, a);
    run(kRun_b, true, b);
    REQUIRE(a + b > 50u); // the switch does something in these runs
    const struct { uint32_t seed; int32_t slots; uint64_t want; } random[] = {
        {1, 4, 0x9a3861f439f719d1ULL}, {2, 16, 0x35f22d6715b30be2ULL}, {3, 64, 0xc8ec8acada1b27e6ULL}, {4, 150, 0x8308db15abffcec6ULL}};
    for (const auto& c : random) {
        Manager off, on;
        on.set_branches(true);
        const uint64_t got = random_choices(off, c.seed, c.slots);
        std::printf("  off, random choices with %d slots: %016llx\n", c.slots, static_cast<unsigned long long>(got));
        REQUIRE(got == c.want && random_choices(on, c.seed, c.slots) != got);
    }
}

static void test_cancel_horizon() {
    namespace cp = ds41::prefix_cancel_park;
    for (bool fault : {false, true}) {
        Pool p(16, 256, 6);
        p.finish(p.attach(text(2048, 1)));
        const Tokens prompt = text(73728, 2);
        cp::Inputs in{};
        in.park_enabled = in.resume_enabled = true;
        in.cur_seq = in.history_len = in.prov.relaxed_end = 57344;
        in.snap[0] = {true, false, 8192};
        in.adopted_len[0] = 8192;
        const auto d = cp::decide(in);
        REQUIRE(d.ckpts.size() == 1 && d.resume_horizon == 57344);
        p.e.slot_in_use[1] = 1;
        REQUIRE(p.m.park_slot_in_namespace(1, Tokens(prompt.begin(), prompt.begin() + in.cur_seq),
                                            d.ckpts, 0, 0, false, {}, fault ? 0 : d.resume_horizon));
        p.finish(p.attach(add(Tokens(prompt.begin(), prompt.begin() + 8064), 4096, 3)));
        const int v = p.m.select_lru_evict_slot();
        REQUIRE(v == (fault ? 1 : 0));
        REQUIRE(evict_parked_slot_lockstep_locked(&p.e, v));
        REQUIRE(p.attach(prompt).reused == (fault ? 5504 : 54784));
    }
}

static void test_short_common_part(uint32_t slots, uint64_t mib, uint32_t left) {
    Pool p(slots, mib, left);
    p.finish(p.attach(text(2048, 1)));
    const Tokens chat = text(60000, 2), head(chat.begin(), chat.begin() + 8192);
    const auto next = add(p.finish(p.attach(chat)), 300, 3);
    for (int k = 0; k < 3; ++k) p.finish(p.attach(add(head, 4096, 10 + k)));
    REQUIRE(p.m.lineage(4).size() == 4);
    if (slots == 16) REQUIRE(p.m.lineage_cap_victims(4, 3).empty());
    for (int k = 0; k < 2 && p.e.evicted.empty(); ++k) p.finish(p.attach(text(6000, 100 + k)));
    REQUIRE(p.e.evicted == std::vector<int32_t>{0});
    REQUIRE(p.attach(next).reused == 60000);
}

static void test_edited_repeat() {
    for (bool fault : {false, true}) {
        Pool p(16, 256, 6);
        const Tokens q = text(24576, 1);
        const Tokens next = add(p.finish(p.attach(q)), 300, 2);
        auto retry = p.attach(q);
        REQUIRE(retry.link.whole);
        if (fault) retry.link.whole = false;
        p.finish(retry, 1200);
        const auto edit = p.attach(add(Tokens(q.begin(), q.end() - 512), 512, 3));
        REQUIRE(edit.link.donor_slot == retry.slot);
        p.finish(edit);
        const int v = p.m.select_lru_evict_slot();
        REQUIRE(v == (fault ? 0 : retry.slot));
        REQUIRE(evict_parked_slot_lockstep_locked(&p.e, v));
        REQUIRE(p.attach(next).reused == (fault ? 19712 : 24576));
    }
}

static void test_edit_with_sibling() {
    Pool p(16, 256, 6);
    const Tokens chat = text(24064, 1);
    p.finish(p.attach(add(chat, 512, 2)));
    p.finish(p.attach(add(Tokens(chat.begin(), chat.begin() + 8192), 4096, 3)));
    const Tokens edit = add(chat, 512, 4);
    p.finish(p.attach(edit), 0);
    REQUIRE(p.m.parked_children(0) == 2);
    for (int k = 0; p.e.evicted.empty(); ++k) p.finish(p.attach(text(6000, 600 + k)));
    REQUIRE(p.attach(add(edit, 2048, 5)).reused == 24576);
}

// The same requests with the switch off and on: how many tokens they read together. `chats` conversations in random order. With
// `head` they have one beginning of 20,000 tokens and send up to three tool results of 5,000 to 30,000 tokens right behind a turn.
// Otherwise every second turn is followed by a side question of 600 to 3,000 tokens.
static std::array<int64_t, 2> tokens_read(uint32_t slots, int chats, int turns, bool head, uint32_t seed) {
    std::array<int64_t, 2> sum{};
    for (const bool on : {false, true}) {
        std::mt19937 rng(seed);
        const auto size = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
        Pool p(slots);
        p.m.set_branches(on);
        int32_t id = 100;
        const auto ask = [&](const Tokens& t) {
            const Request r = p.attach(t);
            sum[on] += static_cast<int64_t>(t.size()) - r.reused;
            return p.finish(r);
        };
        std::vector<Tokens> chat;
        const Tokens root = text(20000, 1);
        for (int i = 0; i < 2 && head; ++i) chat.push_back(ask(text(size(10000, 40000), ++id))); // two others, seldom used
        const size_t others = chat.size();
        for (int i = 0; i < chats; ++i) chat.push_back(ask(head ? add(root, size(500, 2500), ++id) : text(size(3000, 8000), ++id)));
        for (int k = 0; k < turns; ++k) {
            if (head && rng() % 8u == 0u) { auto& o = chat[rng() % others]; o = ask(add(o, size(60, 600), ++id)); }
            Tokens& c = chat[others + rng() % static_cast<uint32_t>(chats)];
            c = ask(add(c, size(60, 600), ++id));
            for (int more = head ? size(1, 3) : 0; more > 0; --more) c = ask(add(c, size(5000, 30000), ++id));
            if (!head && rng() % 2u == 0u) ask(add(c, size(600, 3000), ++id));
        }
    }
    return sum;
}

// Four chats with four states each just fill 16 slots, so the switch can gain nothing there and must not lose much.
static void test_plain_chats_with_long_side_questions() {
    for (const int chats : {3, 4, 6}) {
        std::array<int64_t, 2> all{};
        for (uint32_t seed = 1; seed <= 8; ++seed) {
            const auto x = tokens_read(16, chats, 60, false, seed);
            all = {all[0] + x[0], all[1] + x[1]};
        }
        std::printf("  %d chats with long side questions read %lld tokens, %lld with the switch\n", chats, static_cast<long long>(all[0]), static_cast<long long>(all[1]));
        REQUIRE(all[1] <= all[0] + all[0] / 50);
        REQUIRE(chats < 6 || all[1] < all[0] - all[0] / 5);
    }
}

// A side question goes out together with every second turn, as coding tools ask for a title. Either of the two can end first. The
// chat goes on from the turn, so the question must leave before anything that a chat still needs. `late`: the question had to wait
// for a slot and starts after the turn has ended, still from the turn before.
static void test_side_questions_beside_the_turn() {
    for (const int chats : {2, 3, 4, 6}) {
        for (const auto& [most, late] : {std::pair<int32_t, bool>{200, false}, {3000, false}, {200, true}}) {
            std::array<int64_t, 2> all{};
            for (uint32_t seed = 1; seed <= 8; ++seed) {
                for (const bool on : {false, true}) {
                    std::mt19937 rng(seed);
                    const auto size = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
                    Pool p(16);
                    p.m.set_branches(on);
                    int32_t id = 100;
                    std::vector<Tokens> chat;
                    for (int i = 0; i < chats; ++i) chat.push_back(p.finish(p.attach(text(size(3000, 8000), ++id))));
                    for (int k = 0; k < 60; ++k) {
                        Tokens& c = chat[rng() % static_cast<uint32_t>(chats)];
                        const Tokens aside = add(c, size(most / 10, most), ++id), next = add(c, size(60, 600), ++id);
                        const bool ask = rng() % 2u == 0u, first = rng() % 2u == 0u;
                        const Request turn = p.attach(next);
                        all[on] += static_cast<int64_t>(next.size()) - turn.reused;
                        if (!ask || late) c = p.finish(turn);
                        if (!ask) continue;
                        const Request side = p.attach(aside);
                        all[on] += static_cast<int64_t>(aside.size()) - side.reused;
                        if (first || late) p.finish(side);
                        if (!late) c = p.finish(turn);
                        if (!first && !late) p.finish(side);
                    }
                }
            }
            std::printf("  %d chats with questions of up to %d tokens %s a turn read %lld tokens, %lld with the switch\n", chats, most, late ? "right after" : "beside",
                        static_cast<long long>(all[0]), static_cast<long long>(all[1]));
            // A long one leaves later than a short one. 5 % is all right only while the switch is off by default; before it becomes
            // the default, this must be 2 % again.
            REQUIRE(all[1] <= all[0] + all[0] / (most > 512 ? 20 : 50));
            REQUIRE(chats < 6 || all[1] < all[0] - all[0] / 10);
        }
    }
}

// Now and then a chat sends two helpers at once, each with 5,000 to 30,000 tokens of its own. They work on in random order, so the
// one that waits must not leave before turns that nobody needs any more.
static void test_two_long_helpers_at_once() {
    for (const int chats : {1, 3, 5}) {
        std::array<int64_t, 2> all{};
        for (uint32_t seed = 1; seed <= 8; ++seed) {
            for (const bool on : {false, true}) {
                std::mt19937 rng(seed);
                const auto size = [&](int32_t lo, int32_t hi) { return lo + static_cast<int32_t>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
                Pool p(16);
                p.m.set_branches(on);
                int32_t id = 100;
                const auto start = [&](const Tokens& t) {
                    Request r = p.attach(t);
                    all[on] += static_cast<int64_t>(t.size()) - r.reused;
                    return r;
                };
                std::vector<Tokens> chat;
                for (int i = 0; i < chats; ++i) chat.push_back(p.finish(start(text(size(8000, 30000), ++id))));
                for (int round = 0; round < 6; ++round) {
                    for (int k = 0; k < 3; ++k) {
                        Tokens& c = chat[rng() % static_cast<uint32_t>(chats)];
                        c = p.finish(start(add(c, size(60, 600), ++id)));
                    }
                    const Tokens& from = chat[rng() % static_cast<uint32_t>(chats)];
                    const Request a = start(add(from, size(5000, 30000), ++id)), b = start(add(from, size(5000, 30000), ++id));
                    std::array<Tokens, 2> helper{p.finish(a), p.finish(b)};
                    for (int k = 0; k < 5; ++k) {
                        Tokens& h = helper[rng() % 2u];
                        h = p.finish(start(add(h, size(5000, 30000), ++id)));
                    }
                }
            }
        }
        std::printf("  %d chats and two long helpers at once read %lld tokens, %lld with the switch\n", chats, static_cast<long long>(all[0]), static_cast<long long>(all[1]));
        REQUIRE(all[1] <= all[0]);
    }
}

static void test_quick_tool_results() {
    for (const int helpers : {3, 5, 9}) {
        std::array<int64_t, 2> all{};
        for (uint32_t seed = 1; seed <= 6; ++seed) {
            const auto x = tokens_read(16, helpers, 24, true, seed);
            all = {all[0] + x[0], all[1] + x[1]};
            REQUIRE(x[1] <= x[0]);
        }
        std::printf("  a chat and %d helpers with quick tool results read %lld tokens, %lld with the switch\n", helpers - 1, static_cast<long long>(all[0]), static_cast<long long>(all[1]));
        REQUIRE(all[1] < all[0] - all[0] / 5);
    }
}

static void test_controls() {
    namespace limits = ds41::prefix_limits;
    unsetenv("DS41_PREFIX_BRANCHES");
    REQUIRE(!limits::branches_from_env());
    // One, two and four nodes, from 16 slots on.
    for (const int world : {1, 2, 3, 4}) {
        const bool ported = ds41::tp::tp_feature_policy(world).prefix_branches;
        for (const uint32_t slots : {1u, 8u, 9u, 15u, 16u, 64u}) {
            REQUIRE((limits::branches_refusal(ported, slots) == nullptr) == (world != 3 && slots >= 16u));
        }
    }
    for (bool on : {false, true}) {
        REQUIRE(setenv("DS41_PREFIX_BRANCHES", on ? "1" : "0", 1) == 0);
        Pool p(16);
        p.m.set_branches(limits::branches_from_env());
        REQUIRE(p.m.branches() == on);
        const Tokens q = text(8192, 1);
        p.finish(p.attach(q));
        auto repeat = p.attach(q);
        REQUIRE(repeat.repeated && repeat.link.whole == on);
        p.finish(repeat);
        REQUIRE(p.m.parked(0)->used == on && p.m.parked(1)->share.whole == on);
        for (int k = 0; k < 8; ++k) p.finish(p.attach(text(6000, 100 + k)));
        REQUIRE(p.m.parked(9)->arrival == on);
        REQUIRE(p.m.park_slot_in_namespace(10, q, {{0, 4096}}, 0, 0, false, {}, 8192));
        REQUIRE(p.m.parked(10)->resume_end == (on ? 8192 : 0));
    }
    unsetenv("DS41_PREFIX_BRANCHES");
    REQUIRE(setenv("DS41_PREFIX_CHAIN_MAX", "0", 1) == 0);
    Pool p(16, 32);
    REQUIRE(p.e.prefix_chain_max == 0);
    for (int s = 0; s <= 5; ++s) {
        Manager::ShareLink l{};
        if (s > 1) l = {s - 1, p.m.parked_serial(s - 1), 4096};
        REQUIRE(p.m.park_slot(s, add(text(4096, s ? 1 : 0), 4096, 10 + s), {{0, 8192}}, false, l));
        REQUIRE(enforce_parked_limits_locked(&p.e, s));
    }
    REQUIRE(p.m.parked_count() == 6 && p.m.select_lru_evict_slot() == 1);
    p.m.set_tree_max(0); // planted fault: the tree preference was skipped with the chain cap
    REQUIRE(p.m.select_lru_evict_slot() == 0);
    unsetenv("DS41_PREFIX_CHAIN_MAX");
}

static void test_late_helpers() {
    Pool p(16);
    for (int k = 0; k < 14; ++k) p.finish(p.attach(text(6000, 100 + k)));
    const Tokens root = text(20000, 1);
    p.finish(p.attach(root));
    for (int k = 0; k < 5; ++k) {
        auto r = p.attach(add(root, 1500, 10 + k));
        REQUIRE(r.reused == 20000);
        p.finish(r, 700, 2);
    }
    REQUIRE(p.states(root) == 6);
}

int main() {
    unsetenv("DS41_PREFIX_CHAIN_MAX");
    unsetenv("DS41_PREFIX_CKPT_HOST_MIB");
    for (const uint32_t slots : {16u, 64u}) {
        for (const bool shared_once : {false, true}) test_long_chat(slots, shared_once);
        for (const int helpers : {1, 3, 4, 6, 8, 10, 30}) {
            if (helpers > 10 && slots == 16u) continue;
            for (const bool burst : {false, true}) {
                if (!burst || 2u * static_cast<uint32_t>(helpers) < slots) test_helpers(slots, 256, helpers, burst);
            }
        }
        test_retries(slots, 256);
        test_side_questions(slots, slots == 16u ? 6 : 20);
        test_helpers(slots, 64, 4, false); // room for 12 checkpoints
        test_retries(slots, 64);
        for (const int before : {0, 1, 2}) {
            for (const int32_t helper : {0, 512, 1000}) {
                test_turn_behind_repeat(slots, before, helper, 1, false);
                test_turn_behind_repeat(slots, before, helper, 2, false);
                test_turn_behind_repeat(slots, before, helper, 2, true);
            }
        }
    }
    for (const int helpers : {4, 8}) test_own_pace(helpers);
    test_off_is_the_released_order();
    test_controls();
    test_late_helpers();
    test_cancel_horizon();
    test_short_common_part(16, 32, 6); // slots are missing
    test_short_common_part(16, 32, 0); // checkpoint memory is missing
    test_edited_repeat();
    test_edit_with_sibling();
    test_edit_with_one_token();
    test_long_message_with_one_token();
    test_long_repeat();
    test_edit_behind_repeat();
    test_long_answers();
    test_small(16, 256, 6);
    test_small(16, 32, 0);
    test_plain_chats_with_long_side_questions();
    test_quick_tool_results();
    test_side_questions_beside_the_turn();
    test_two_long_helpers_at_once();
    std::printf("test_prefix_branches_host: OK\n");
    return 0;
}
