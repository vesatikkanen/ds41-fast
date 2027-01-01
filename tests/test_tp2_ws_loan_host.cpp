// ============================================================================
// tests/test_tp2_ws_loan_host.cpp: prefill workspace as expert slots during decode (DS41_TP2_WS_LOAN)
//   1. Switches, the tails behind the heads of the scratch buffers, the shares of the layers, who owns the memory
//   2. The arena: what is lent never overlaps a buffer of a pass with few rows
//   3. The directories of two ranks through many loans: same state, no expert twice, the busy experts stay
//   4. The running NVMe proxy: experts are read into loan slots, move home, and the tables follow
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_longctx_decode.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_tp2_ws_loan.hpp"
#include "tp2_sim_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tp2_sim;
namespace ws = ds41::tp2_ws;
namespace ar = ds41::scratch_arena;

void test_plan() {
    ws::Mode m = ws::Mode::On;
    CHECK(ws::parse_mode(nullptr, m) && m == ws::Mode::On && ws::parse_mode("", m) && m == ws::Mode::On);
    CHECK(ws::parse_mode("0", m) && m == ws::Mode::Off && ws::parse_mode("1", m) && m == ws::Mode::On);
    CHECK(ws::parse_mode("2", m) && m == ws::Mode::Check);
    for (const char* bad : {"3", "-1", "on", "11"}) CHECK(!ws::parse_mode(bad, m) && m == ws::Mode::Off);
    int rows = 0;
    CHECK(ws::parse_head_rows(nullptr, rows) && rows == ws::kHeadRows && ws::parse_head_rows("", rows) && rows == ws::kHeadRows);
    CHECK(ws::parse_head_rows("640", rows) && rows == 640 && ws::parse_head_rows("1152", rows) && rows == 1152);
    for (const char* bad : {"0", "639", "1153", "-640", "1152x", "x", "99999999999999999999"}) {
        CHECK(!ws::parse_head_rows(bad, rows) && rows == ws::kHeadRows);
    }
    const auto same = [](const std::vector<ws::Span>& a, const std::vector<ws::Span>& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const ws::Span& x, const ws::Span& y) {
            return x.begin == y.begin && x.end == y.end;
        });
    };
    CHECK(same(ws::gaps(100u, {}), {{0u, 100u}}));
    CHECK(same(ws::gaps(100u, {{40u, 60u}, {0u, 10u}, {50u, 55u}, {20u, 20u}}), {{10u, 40u}, {60u, 100u}}));
    CHECK(same(ws::gaps(100u, {{0u, 30u}, {90u, 120u}}), {{30u, 90u}}) && ws::gaps(100u, {{0u, 100u}}).empty());

    const auto cut = [](uintptr_t lo, uintptr_t hi, uint32_t n, uintptr_t first) {
        const ws::Region r = ws::slots_in(lo, hi, 8192u);
        return r.slots == n && (n == 0u || r.first == first);
    };
    CHECK(cut(1u, 4096u + 3u * 8192u, 3u, 4096u) && cut(4096u, 5u * 8192u + 100u, 4u, 8192u));
    CHECK(cut(4096u, 4096u + 8191u, 0u, 0u) && cut(5000u, 5001u, 0u, 0u));

    const std::array<uint32_t, 4> base{10u, 20u, 30u, 383u}, target{14u, 20u, 29u, 384u};
    CHECK((ws::split_loan(base, target, 5u, 384u) == std::array<uint32_t, 4>{4u, 0u, 0u, 1u}));
    CHECK((ws::split_loan(base, target, 3u, 384u) == std::array<uint32_t, 4>{3u, 0u, 0u, 0u}));
    CHECK((ws::split_loan(base, target, 9u, 384u) == std::array<uint32_t, 4>{6u, 1u, 1u, 1u}));

    // Lent after two small passes. A larger one takes all of it back, and nothing is lent while it runs or waits.
    ws::Owner o;
    const auto small = [&](bool parked = false) { return o.next(ws::kHeadRows, parked); };
    CHECK(!o.lent && small() == ws::Step::Keep && o.next(ws::kHeadRows + 1, false) == ws::Step::Keep && small() == ws::Step::Keep);
    CHECK(small() == ws::Step::Lend && o.lent && small() == ws::Step::Keep);
    CHECK(o.next(ws::kHeadRows + 1, false) == ws::Step::TakeBack && !o.lent);
    CHECK(o.next(ws::kAllRows, false) == ws::Step::Keep && small() == ws::Step::Keep && small() == ws::Step::Lend);
    // A sliced prefill of 2,048 rows with decode steps in between: parked first, then its next part, then done.
    CHECK(o.next(2048, false) == ws::Step::TakeBack);
    o.large = 1;
    for (int i = 0; i < 5; ++i) CHECK(small(/*parked=*/true) == ws::Step::Keep && !o.lent);
    for (int i = 0; i < 5; ++i) CHECK(small() == ws::Step::Keep && !o.lent);
    o.large = 0;
    for (int i = 0; i < 5; ++i) CHECK(small(/*parked=*/true) == ws::Step::Keep && !o.lent);
    CHECK(small() == ws::Step::Keep && small() == ws::Step::Lend);

    // Longer heads on one node: 1,152 rows leave the loan alone and one row more takes it back. Split and sliced prefill
    // and the resume of a prefix take it back whatever their rows are.
    ws::Owner wide;
    CHECK(wide.head_rows == ws::kHeadRows);
    wide.head_rows = 1152;
    CHECK(wide.next(1152, false) == ws::Step::Keep && wide.next(1152, false) == ws::Step::Lend && wide.lent);
    for (const int n : {1, 640, 641, 1025, 1152}) CHECK(wide.next(ws::claim_rows(n, false, false), false) == ws::Step::Keep && wide.lent);
    for (const int n : {ws::claim_rows(1153, false, false), ws::claim_rows(1152, false, true), ws::claim_rows(641, true, false), ws::kAllRows}) {
        CHECK(wide.next(n, false) == ws::Step::TakeBack && !wide.lent);
        CHECK(wide.next(1152, false) == ws::Step::Keep && wide.next(1, false) == ws::Step::Lend);
    }
    // While a sliced chunk is parked or a large pass runs, a pass with 1,152 rows gets nothing either.
    CHECK(wide.next(ws::claim_rows(1100, false, true), false) == ws::Step::TakeBack);
    for (int i = 0; i < 5; ++i) CHECK(wide.next(1152, /*parked=*/true) == ws::Step::Keep && !wide.lent);
    wide.large = 1;
    for (int i = 0; i < 5; ++i) CHECK(wide.next(1152, false) == ws::Step::Keep && !wide.lent);

    // Two buffers of 20,000 and 300 rows. No slot reaches into the first rows or behind the end.
    for (const int head : {ws::kHeadRows, 1024, ws::kMaxHeadRows}) {
        std::vector<ws::Span> tails;
        constexpr size_t kRow = 1024u, kAt = 1u << 20;
        const size_t keep = static_cast<size_t>(head + ws::kPadRows);
        ws::add_tail(tails, kAt, 20000u, kRow, head);
        ws::add_tail(tails, 1u << 30, 300u, kRow, head);
        CHECK(tails.size() == 1u);
        for (const uint64_t stride : {uint64_t{65536}, uint64_t{1000 * 4096}, uint64_t{40u << 20}}) {
            const auto regions = ws::cut_slots(tails, stride);
            const uint32_t n = ws::count_slots(regions);
            CHECK(n == (20000u - keep) * kRow / stride && regions.size() == (n > 0u ? 1u : 0u));
            for (const ws::Region& g : regions) {
                CHECK(g.first % ws::kSlotAlign == 0u && g.first >= kAt + keep * kRow && g.first + n * stride <= kAt + 20000u * kRow);
            }
        }
    }

    // One vote for the form of the slots and for the loan. A rank without slots to lend, or another pool mode, votes 0.
    const uint64_t a = ws::slot_vote(true, 377u, 361u), b = ws::slot_vote(false, 380u, 360u), none = ws::slot_vote(true, 0u, 0u);
    const auto both = [](uint64_t x, uint64_t y) { return std::array<uint64_t, 2>{x, y}; };
    CHECK(none == 1ULL && ws::slot_vote(false, 0u, 0u) == 0ULL && ws::slot_vote(true, 70000u, 0u) == ((0xFFFFULL << 16) | 1ULL));
    CHECK(ws::loan_slots_agreed(true, a, 2, both(a, b).data()) == 377u && ws::loan_slots_agreed(false, b, 2, both(a, b).data()) == 360u);
    CHECK(ws::loan_slots_agreed(true, a, 2, both(a, none).data()) == 0u && ws::loan_slots_agreed(false, b, 2, both(none, b).data()) == 0u);
    CHECK(ws::loan_slots_agreed(true, a, 1, nullptr) == 377u && ws::loan_slots_agreed(true, a, 2, nullptr) == 0u);

    // DS41_TP2_AVG_CAP=auto on one rank only is found, and the bit does not change the other parts of the vote.
    const uint64_t v = ws::slot_vote(true, 377u, 361u, true);
    CHECK(!ws::auto_cap_agreed(a, 2, both(a, v).data()) && !ws::auto_cap_agreed(v, 2, both(a, v).data()));
    CHECK(ws::auto_cap_agreed(v, 2, both(v, v).data()) && ws::auto_cap_agreed(a, 2, both(a, b).data()) && ws::auto_cap_agreed(v, 1, nullptr));
    CHECK(ws::loan_slots_agreed(true, v, 2, both(v, a).data()) == 377u && (v & 1ULL) == 1ULL);

    // The large prefill banks need the vote of every rank, and that bit does not change the rest either.
    const uint64_t big = ws::slot_vote(true, 377u, 361u, true, true);
    CHECK(ws::large_banks_agreed(2, big, both(big, big).data()) && !ws::large_banks_agreed(2, big, both(big, v).data()) &&
          !ws::large_banks_agreed(2, v, both(v, big).data()) && !ws::large_banks_agreed(2, v, both(v, v).data()) && !ws::large_banks_agreed(2, big, nullptr));
    CHECK(ws::large_banks_agreed(1, big, nullptr) && !ws::large_banks_agreed(1, v, nullptr)); // one node has only its own vote
    CHECK(ws::auto_cap_agreed(big, 2, both(big, v).data()) && ws::loan_slots_agreed(true, big, 2, both(big, v).data()) == 377u && (big & 1ULL) == 1ULL);

    const uint64_t yes = big | ws::kVoteEngramWait;
    CHECK(ws::engram_wait_agreed(2, both(yes, yes).data()) && !ws::engram_wait_agreed(2, nullptr));
    CHECK(!ws::engram_wait_agreed(2, both(big, yes).data()) && !ws::engram_wait_agreed(2, both(yes, big).data()));
    CHECK(ws::loan_slots_agreed(true, yes, 2, both(yes, yes).data()) == 377u && ws::large_banks_agreed(2, yes, both(yes, yes).data()));
}

void test_sp_scratch() {
    const auto outputs = [](int rows, uintptr_t offset) {
        const auto n = ds41::tp::sp_stride(ds41::tp::sp_alloc_rows(rows, 2), 2);
        const size_t bytes = n * ds41::kHiddenSize * 2u;
        const uintptr_t a = (1u << 28) + offset, b = 1u << 29;
        return ws::SpOutputs{{{a, a + bytes}, {b, b + bytes}}};
    };
    const auto a = outputs(18432, 0), b = outputs(18432, 256);
    const uint64_t base = ws::slot_vote(true, 446, 420, true, true);
    const auto both = base | ws::sp_vote("2", true, a);
    const auto trim = base | ws::sp_vote("1", true, b);
    CHECK(trim != base && trim == (base | ws::sp_vote("2", false, a)));
    CHECK(ws::sp_vote(nullptr, true, a) == 0u);
    for (const char* v : {"", "0", "3", "21", "on"}) CHECK(!ws::sp_vote(v, true, a));
    const auto run = [&](int ranks, const uint64_t* votes, const ws::SpOutputs& out, bool compact, int expected) {
        const auto stride = compact ? kLayoutW2.stride_bytes : kLayoutW2.raw.slot_bytes;
        std::vector<ws::Span> tails;
        uint32_t loan = 0u;
        CHECK(ws::sp_agreed(ranks, votes, out, stride, tails, loan) == (expected >= 0));
        if (expected <= 0) { CHECK(!loan && tails.empty()); return; }
        const auto regions = ws::cut_slots(tails, stride);
        CHECK(loan == uint32_t(expected) && regions.size() == 2 && ws::count_slots(regions) == loan);
        for (size_t i = 0; i < regions.size(); ++i) {
            const auto fits = [&](const ws::Region& r) {
                return r.first >= out[i].begin && r.first % ws::kSlotAlign == 0 &&
                       r.first + r.slots * stride <= out[i].end;
            };
            const auto& r = regions[i];
            CHECK(fits(r));
            CHECK(!fits({r.first + 1, r.slots}) && !fits({r.first, r.slots + 1}));
            CHECK(!fits(regions[1 - i]));
        }
    };
    uint64_t votes[] = {both, base | ws::sp_vote("2", true, b)};
    for (int w : {1, 3, 4}) run(w, votes, a, true, -1);
    run(2, nullptr, a, true, -1);
    for (bool compact : {false, true}) {
        CHECK(ws::loan_slots_agreed(compact, both, 2, votes) == (compact ? 446u : 420u));
        run(2, votes, a, compact, 20);
        run(2, votes, b, compact, 20);
    }
    votes[1] = base | ws::sp_vote("2", true, outputs(16384, 0));
    run(2, votes, a, true, 18);
    votes[1] = trim;
    run(2, votes, a, true, 0);
    votes[1] = base;
    run(2, votes, a, true, -1);
    std::swap(votes[0], votes[1]);
    run(2, votes, b, true, -1);

    ws::Owner owner;
    CHECK(owner.next(1, false) == ws::Step::Keep && owner.next(1, false) == ws::Step::Lend);
    auto faulty = owner;
    CHECK(faulty.next(ws::claim_rows(640, false, false), false) == ws::Step::Keep && faulty.lent);
    CHECK(ws::sp_conflicts_with_loan(true, faulty.lent, true));
    CHECK(!ws::sp_conflicts_with_loan(true, faulty.lent, false));
    CHECK(owner.next(ws::claim_rows(640, true, false), false) == ws::Step::TakeBack && !owner.lent);
    CHECK(!ws::sp_conflicts_with_loan(true, owner.lent, true));

    // Null or inverted SP output spans must never advertise loan pages or mutate tails/loan.
    const size_t full_bytes = a[0].end - a[0].begin;
    const ws::SpOutputs null_first{{{0u, full_bytes}, a[1]}};
    const ws::SpOutputs null_second{{a[0], {0u, full_bytes}}};
    const ws::SpOutputs inverted{{a[0], {a[1].end, a[1].begin}}};
    const ws::SpOutputs short_second{{a[0], {a[1].begin, a[1].begin + kLayoutW2.stride_bytes / 2u}}};
    for (const auto& bad : {null_first, null_second, inverted}) {
        CHECK(ws::sp_vote("2", true, bad) == (uint64_t{1u} << 48));
        uint64_t bad_votes[] = {base | ws::sp_vote("2", true, a), base | ws::sp_vote("2", true, bad)};
        std::vector<ws::Span> tails;
        uint32_t loan = 7u;
        CHECK(ws::sp_agreed(2, bad_votes, a, kLayoutW2.stride_bytes, tails, loan) && tails.empty() && loan == 7u);
    }
    // Even if votes claimed a larger span, sp_agreed must fail closed without partial mutation on bad local spans.
    {
        uint64_t hi_votes[] = {both, both};
        for (const auto& bad : {null_first, null_second, inverted, short_second}) {
            std::vector<ws::Span> tails;
            uint32_t loan = 11u;
            CHECK(!ws::sp_agreed(2, hi_votes, bad, kLayoutW2.stride_bytes, tails, loan));
            CHECK(tails.empty() && loan == 11u);
        }
    }

    // Claim vs sp_active agreement across M = 1..2048 with and without kSplit256 (M = 256..639).
    for (const bool short_split : {false, true}) {
        const int sp_min = ws::sp_claim_min_rows(640, short_split, 256);
        CHECK(sp_min == (short_split ? 256 : 640));
        for (const int m : {1, 6, 24, 96, 210, 255, 256, 274, 480, 639, 640, 960, 1466, 2048}) {
            ws::Owner o;
            CHECK(o.next(6, false) == ws::Step::Keep && o.next(6, false) == ws::Step::Lend && o.lent);
            const bool sp_active = (m >= sp_min);
            const int claimed = ws::claim_rows(m, sp_active, false);
            const ws::Step st = o.next(claimed, false);
            CHECK(st == (sp_active ? ws::Step::TakeBack : ws::Step::Keep));
            CHECK(!ws::sp_conflicts_with_loan(sp_active, o.lent, true));
            // Without short_split propagated to claim_rows, M in [256, 639] would leave lent == true while SP runs!
            if (short_split && m >= 256 && m < 640) {
                ws::Owner stale;
                CHECK(stale.next(6, false) == ws::Step::Keep && stale.next(6, false) == ws::Step::Lend);
                CHECK(stale.next(ws::claim_rows(m, m >= 640, false), false) == ws::Step::Keep);
                CHECK(ws::sp_conflicts_with_loan(sp_active, stale.lent, true));
            }
        }
    }

    // Two-rank (W=2) symmetric & asymmetric SP scratch lifetime across C=1, longctx, C=4, C=8, C=16 waves.
    for (const bool asymmetric : {false, true}) {
        const auto r0_out = outputs(18432, 0);
        const auto r1_out = asymmetric ? outputs(16384, 256) : outputs(18432, 0);
        const uint64_t r_votes[] = {
            base | ws::sp_vote("2", true, r0_out),
            base | ws::sp_vote("2", true, r1_out),
        };
        std::vector<ws::Span> tails0, tails1;
        uint32_t loan0 = 0u, loan1 = 0u;
        CHECK(ws::sp_agreed(2, r_votes, r0_out, kLayoutW2.stride_bytes, tails0, loan0));
        CHECK(ws::sp_agreed(2, r_votes, r1_out, kLayoutW2.stride_bytes, tails1, loan1));
        const uint32_t expected_loan = asymmetric ? 18u : 20u;
        CHECK(loan0 == expected_loan && loan1 == expected_loan);
        const auto reg0 = ws::cut_slots(tails0, kLayoutW2.stride_bytes);
        const auto reg1 = ws::cut_slots(tails1, kLayoutW2.stride_bytes);
        CHECK(ws::count_slots(reg0) == expected_loan && ws::count_slots(reg1) == expected_loan);
        for (size_t i = 0; i < 2; ++i) {
            CHECK(reg0[i].first >= r0_out[i].begin && reg0[i].first % ws::kSlotAlign == 0 &&
                  reg0[i].first + reg0[i].slots * kLayoutW2.stride_bytes <= r0_out[i].end);
            CHECK(reg1[i].first >= r1_out[i].begin && reg1[i].first % ws::kSlotAlign == 0 &&
                  reg1[i].first + reg1[i].slots * kLayoutW2.stride_bytes <= r1_out[i].end);
        }
        // Lockstep Owner progression across C=1, longctx (1466/1981/2736), C=4 (210, 24..6, 274), C=8 (480, 48), C=16 (960, 96).
        ws::Owner o0, o1;
        const int wave_rows[] = {
            46, 6, 6, 1466, 1, 6, 6, 1981, 1, 6, 6, 2736, 1, 6, 6,
            210, 210, 24, 24, 20, 18, 12, 6,
            274, 274, 24, 22, 16, 6,
            480, 48, 48, 32,
            960, 96, 96, 64, 640, 1, 6, 6
        };
        for (const int m : wave_rows) {
            const bool sp_on = (m >= 640);
            const int claim = ws::claim_rows(m, sp_on, false);
            const ws::Step s0 = o0.next(claim, false);
            const ws::Step s1 = o1.next(claim, false);
            CHECK(s0 == s1 && o0.lent == o1.lent);
            CHECK(!ws::sp_conflicts_with_loan(sp_on, o0.lent, true));
            CHECK(!ws::sp_conflicts_with_loan(sp_on, o1.lent, true));
        }
    }
}

void test_arena() {
    const auto no_alloc = [](auto**, size_t, const char*) { return false; };
    const auto measure = [&](const ar::RuntimeScratchDims& d, std::vector<std::pair<size_t, size_t>>& spans) {
        ar::ScratchArena a{};
        a.spans = &spans;
        ar::RuntimeScratchPtrs<uint16_t, ds41::longctx::PackedIndexQuery> p{};
        CHECK(ar::bind_runtime_scratch_arena(a, d, p, no_alloc));
        return a.peak;
    };
    // The layouts of four nodes, and those of one node with and without DS41_SCRATCH_FIT.
    struct Layout { size_t inter; bool one_node, fit; };
    for (const Layout l : {Layout{2304u, false, true}, {1152u, false, true}, {2304u, true, true}, {2304u, true, false}}) {
        const auto dims = [&](size_t rows) {
            return l.one_node ? ar::make_runtime_scratch_dims(rows, 16u, 327680u, 1u, l.inter, 2304u, ds41::kHiddenSize, l.fit)
                              : ar::make_tp4_scratch_dims(rows, 16u, 327680u, l.inter, l.inter, ds41::kHiddenSize);
        };
        const auto full = dims(16384u);
        for (const size_t rows : {static_cast<size_t>(ws::kHeadRows + ws::kPadRows), static_cast<size_t>(ws::kMaxHeadRows + ws::kPadRows), size_t{2560}}) {
            const auto few = dims(rows);
            std::vector<std::pair<size_t, size_t>> big, small;
            const size_t peak = measure(full, big);
            (void)measure(few, small);
            CHECK(big.size() == small.size());
            std::vector<ws::Span> keep;
            size_t lent = 0u;
            for (size_t i = 0; i < big.size(); ++i) {
                CHECK(small[i].second <= big[i].second);
                keep.push_back({big[i].first, big[i].first + small[i].second});
            }
            for (const ws::Span& g : ws::gaps(peak, keep)) {
                CHECK(g.begin < g.end && g.end <= peak);
                for (const ws::Span& k : keep) CHECK(g.end <= k.begin || k.end <= g.begin);
                lent += g.end - g.begin;
            }
            CHECK(lent > peak / 2u);
        }
    }
}

// What every slot of a rank really holds. A move copies it.
struct Rank {
    uint32_t          writable; // the first slots, which the GPU must not write (DS41_TP1_ROTATE_SLOTS)
    Tp2ExpertCacheDir dir;
    std::vector<std::array<uint16_t, kNumExperts>> mem{kNumLayers};

    explicit Rank(const std::array<uint32_t, kNumLayers>& caps, uint32_t w = 0u) : writable(w) {
        Tp2ExpertCacheConfig cfg{};
        cfg.world_size = 2u;
        cfg.expert_slot_bytes = 9437184ULL;
        cfg.has_explicit_layer_caps = true;
        cfg.explicit_layer_caps = caps;
        cfg.writable_slots = w;
        CHECK(dir.init(cfg));
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t s = 0u; s < kNumExperts; ++s) mem[l][s] = dir.layer(l).eid_of_slot(s);
        }
    }
    uint32_t decode(uint32_t l, const std::vector<uint16_t>& route) {
        LayerReservation res{};
        CHECK(dir.reserve_decode_batch(l, route.data(), route.size(), res, true));
        for (const auto& adm : res.admissions) {
            if (adm.ram_slot == kNotResident) continue;
            uint32_t at = static_cast<uint32_t>(adm.ram_slot);
            if (adm.mover_slot != kNotResident) mem[l][at] = std::exchange(mem[l][static_cast<uint32_t>(adm.mover_slot)], kInvalidExpert);
            if (adm.mover_slot != kNotResident) at = static_cast<uint32_t>(adm.mover_slot);
            mem[l][at] = adm.expert_id;
        }
        const uint32_t misses = static_cast<uint32_t>(res.admissions.size());
        const auto     asked  = res.admissions;
        CHECK(dir.commit_reservation(res));
        for (const auto& adm : asked) {
            if (adm.mover_slot != kNotResident) dir.layer_mut(l).exchange_slots(static_cast<uint32_t>(adm.ram_slot), static_cast<uint32_t>(adm.mover_slot));
        }
        return misses;
    }
    uint32_t residents(uint32_t l) const {
        uint32_t n = 0u;
        for (uint16_t e = 0u; e < kNumExperts; ++e) n += dir.is_expert_resident(l, e);
        return n;
    }
    void check() {
        CHECK(dir.verify_all_invariants());
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const auto& layer = dir.layer(l);
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                const int32_t s = layer.slot_of(e);
                if (s == kNotResident) continue;
                CHECK(s < static_cast<int32_t>(layer.effective_cap()) && mem[l][static_cast<uint32_t>(s)] == e);
            }
        }
    }
    void open(const std::array<uint32_t, kNumLayers>& loan) { CHECK(dir.expand_layer_caps(loan)); }
    std::pair<size_t, size_t> close() {
        std::vector<LoanMove> moves;
        std::vector<EvictedLoanSlot> gone;
        const uint64_t loaned = dir.total_loaned_slots();
        CHECK(dir.reclaim_loans_keep_hot(moves, gone));
        CHECK(moves.size() <= loaned && gone.size() <= loaned); // what it reserves before it changes anything
        for (const auto& ev : gone) CHECK(!dir.is_expert_resident(ev.layer, static_cast<uint16_t>(ev.expert_id)) && ev.ram_slot >= static_cast<int32_t>(writable));
        for (const auto& mv : moves) {
            CHECK(mem[mv.layer][static_cast<uint32_t>(mv.from)] == mv.expert_id);
            const auto cap = static_cast<int32_t>(dir.layer(mv.layer).effective_cap());
            CHECK(mv.from >= cap && mv.to < cap && mv.to >= static_cast<int32_t>(writable));
            mem[mv.layer][static_cast<uint32_t>(mv.to)] = mv.expert_id;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) { // what is behind the caps now belongs to somebody else
            for (uint32_t s = dir.layer(l).effective_cap(); s < kNumExperts; ++s) mem[l][s] = kInvalidExpert;
        }
        CHECK(dir.total_loaned_slots() == 0ULL);
        return {moves.size(), gone.size()};
    }
};

void test_directory(uint32_t writable) {
    std::array<uint32_t, kNumLayers> caps{}, loan{};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        caps[l] = 40u + l;
        loan[l] = l % 7u; // some layers get nothing
    }
    Rank a(caps, writable), b(caps, writable);
    std::mt19937 rng(7u);
    size_t moved = 0u, evicted = 0u;
    uint64_t misses_with = 0ULL, misses_without = 0ULL;
    for (int round = 0; round < 60; ++round) {
        const bool lent = round % 3 != 2;
        if (lent) {
            a.open(loan);
            b.open(loan);
        }
        for (int step = 0; step < 40; ++step) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                std::vector<uint16_t> route{static_cast<uint16_t>((l * 11u) % kNumExperts)}; // used by every step
                while (route.size() < 9u) {
                    const double u = static_cast<double>(rng()) / 4294967296.0;
                    const uint16_t e = static_cast<uint16_t>(static_cast<uint32_t>(u * u * 160.0) + (static_cast<uint32_t>(round) / 6u) * 13u);
                    if (std::find(route.begin(), route.end(), e) == route.end()) route.push_back(e);
                }
                std::sort(route.begin(), route.end());
                const uint32_t n = a.decode(l, route);
                CHECK(n == b.decode(l, route));
                (lent ? misses_with : misses_without) += n;
            }
        }
        if (lent) {
            std::vector<uint32_t> before(kNumLayers);
            for (uint32_t l = 0u; l < kNumLayers; ++l) before[l] = a.residents(l);
            const auto n = a.close();
            CHECK(n == b.close());
            moved += n.first;
            evicted += n.second;
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                CHECK(a.residents(l) == std::min(before[l], caps[l])); // no more than needed leave
                CHECK(a.dir.is_expert_resident(l, static_cast<uint16_t>((l * 11u) % kNumExperts)));
            }
        }
        a.check();
        b.check();
        CHECK(a.dir.state_digest_u64() == b.dir.state_digest_u64());
    }
    CHECK(moved > 0u && evicted > 0u);
    CHECK(misses_with < 2ULL * misses_without); // twice as many rounds had more slots

    // New loan slots are empty, so they must not raise the number of rows that decode at once. 64 + 2 x 63 staging slots
    // hold the 190 misses of 31 rows. With the loan in the count it would be 32 rows, which can miss 192 times.
    caps.fill(192u);
    loan.fill(5u);
    Rank c(caps);
    c.open(loan);
    const auto rows = [](uint32_t cap) { return sa::split_decode_row_limit(cap, 64u, true, 190u); };
    CHECK(c.dir.min_layer_cap() == 197u && c.dir.min_layer_base_cap() == 192u && rows(192u) == 31u && rows(197u) == 32u);
}

void test_proxy(bool compact, bool compact_file) {
    const Ds41ExpbIndex idx = make_full_index(kLayoutW2, compact_file);
    SimPool::Options opt{};
    opt.compact_file = compact_file;
    SimPool pool(compact, opt);
    constexpr uint32_t L = SimPool::kLayer, kCap = SimPool::kCap, kLoan = 3u;
    const size_t stride = static_cast<size_t>(pool.backing.resident_slot_stride());
    // Loan slots anywhere, in any order.
    std::vector<uint8_t> room((kLoan + 1u) * (stride + 4096u));
    uint8_t* const aligned = room.data() + (4096u - reinterpret_cast<uintptr_t>(room.data()) % 4096u) % 4096u;
    uint8_t* const slots[kLoan] = {aligned + 2u * (stride + 4096u), aligned, aligned + (stride + 4096u)};
    std::array<uint32_t, kNumLayers> caps = pool.caps();
    pool.backing.loan_begin = caps;
    pool.backing.loan_count[L] = kLoan;
    pool.backing.loan_slots[L] = slots;
    CHECK(pool.backing.resident_slot_ptr(L, kCap + kLoan) == nullptr);
    CHECK(slot_ref_address(pool.backing.resident_slot_ptr(L, kCap + 1u)) == slots[1]);

    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir cache;
    std::string err;
    uint64_t digest = 0ULL;
    CHECK(sa::preload_mode_a_residency_from_expb(idx, caps, 4096u, pool.engine, pool.backing, *table, cache, digest, host_copy, &err));
    Tp2DoorbellAbi db{};
    db.reset();
    Tp2NvmeProxyConfig cfg{};
    cfg.pin_cpu = -1;
    cfg.engram_wait_two = true;
    Tp2NvmeProxy proxy;
    CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get()));
    CHECK(proxy.start());

    uint64_t seq = 0ULL;
    // Both ranks see the same lookups. One polls only after L13. An old hint, a missed notification or an
    // all-hot lookup mistaken for a wait would give different starts.
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint64_t before = seq;
        const uint32_t start = pass == 0 ? 3u : 11u;
        for (uint32_t l = 1; l <= 13; ++l) {
            const uint16_t e = l == 3 ? 100 : 0;
            CHECK(proxy.submit_and_wait_layer(l, &e, 1, ++seq, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
            const auto o = proxy.opened_layer();
            if (l < start) CHECK(o.seq <= before);
            else CHECK(o.seq == before + start && o.layer == start && o.missing == 1u - pass);
        }
    }
    const auto read = [&](std::vector<uint16_t> eids) {
        ++seq;
        CHECK(proxy.submit_and_wait_layer(L, eids.data(), static_cast<uint32_t>(eids.size()), seq, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
    };
    const auto check_all = [&](uint32_t cap) {
        uint32_t n = 0u;
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            const uint8_t* const ref = table->load_hot_ptr_acquire(L, e);
            CHECK((ref != nullptr) == cache.layer(L).is_resident(e));
            if (!ref) continue;
            ++n;
            CHECK(cache.layer(L).slot_of(e) < static_cast<int32_t>(cap));
            CHECK(ref == pool.backing.resident_slot_ptr(L, static_cast<uint32_t>(cache.layer(L).slot_of(e))));
            CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
        }
        return n;
    };
    const auto close = [&](uint32_t& moved, uint32_t& evicted) {
        moved = 0u;
        CHECK(proxy.close_loan([&](uint8_t* dst, const uint8_t* src) {
            std::memcpy(dst, src, stride);
            ++moved;
        }, &evicted));
        for (uint32_t i = 0u; i < kLoan; ++i) std::fill_n(slots[i], stride, uint8_t{0xA5}); // the prefill writes over them
    };
    CHECK(check_all(kCap) == kCap);
    uint32_t moved = 9u, evicted = 9u;
    close(moved, evicted); // nothing is lent
    CHECK(moved == 0u && evicted == 0u);

    for (uint16_t round = 0u; round < 4u; ++round) {
        CHECK(proxy.open_loan() && check_all(kCap) == kCap);
        const uint16_t e0 = static_cast<uint16_t>(200u + 10u * round);
        read({e0, static_cast<uint16_t>(e0 + 1u)});
        CHECK(cache.layer(L).slot_of(e0) >= static_cast<int32_t>(kCap)); // the free slots come first
        CHECK(check_all(kCap + kLoan) == kCap + 2u);
        read({e0, static_cast<uint16_t>(e0 + 1u), static_cast<uint16_t>(e0 + 2u)});
        read({e0, static_cast<uint16_t>(e0 + 1u), static_cast<uint16_t>(e0 + 2u)});
        CHECK(check_all(kCap + kLoan) == kCap + kLoan);
        // The layer-major and the shared prefill borrow base slots, so they need the workspace back first, all of it.
        std::array<uint32_t, kNumLayers> borrow{};
        borrow[L] = 2u;
        CHECK(!proxy.lend_resident_slots(borrow));
        if (round % 2u == 1u) { // opened twice: nothing changes
            CHECK(proxy.open_loan() && check_all(kCap + kLoan) == kCap + kLoan);
        }
        close(moved, evicted);
        CHECK(moved == kLoan && evicted == kLoan && check_all(kCap) == kCap);
        for (uint16_t i = 0u; i < kLoan; ++i) CHECK(cache.layer(L).is_resident(static_cast<uint16_t>(e0 + i)));
        read({static_cast<uint16_t>(e0 + 5u)});
        CHECK(check_all(kCap) == kCap);
        if (round % 2u == 0u) {
            CHECK(proxy.lend_resident_slots(borrow) && check_all(kCap - 2u) == kCap - 2u);
            CHECK(!proxy.open_loan());
            proxy.return_resident_slots();
            read({static_cast<uint16_t>(e0 + 6u), static_cast<uint16_t>(e0 + 7u)});
            CHECK(check_all(kCap) == kCap);
        }
    }
    CHECK(proxy.fault_code() == NvmeFaultCode::None);
    proxy.stop();
}

} // namespace

int main() {
    test_plan();
    test_sp_scratch();
    test_arena();
    test_directory(0u);
    test_directory(8u);
    test_proxy(false, false);
    test_proxy(true, false);
    test_proxy(true, true);
    std::printf("test_tp2_ws_loan_host: %d checks passed\n", tp2_sim::g_checks);
    return 0;
}
