// DS41_TP1_ROTATE_SLOTS, the parts without a drive: the table of the cells, the boot order, and the directory that says which
// expert moves. Two directories get the same 100,000 requests, one with drive-writable slots and one without: they have to miss and
// evict the same experts, whatever slot these lie in.
#include "ds41_tp1_drive_cells.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace ds41::tp2;

namespace {
int g_checks = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

constexpr uint32_t kD = 8u;

void test_table() {
    constexpr uint32_t kMiss = 32u, kAhead = 5u, kAll = kNumLayers * kD + kMiss + kAhead;
    std::vector<uint8_t> mem(kAll);
    std::vector<DriveCell> cells(kAll);
    for (uint32_t i = 0u; i < kAll; ++i) cells[i] = {&mem[i], static_cast<uint16_t>(i / 56u), static_cast<uint16_t>(100u + i / 56u)};
    DriveCells t;
    CHECK(!t && t.slots() == 0u);
    CHECK(!t.init(kD, kMiss, kAhead + 1u, cells) && !t.init(0u, kMiss, kAhead, cells) && !t);
    auto hole = cells;
    hole[7].ptr = nullptr;
    CHECK(!t.init(kD, kMiss, kAhead, hole) && !t);
    CHECK(t.init(kD, kMiss, kAhead, cells) && t && t.is_whole());
    CHECK(t.home(0u, 0u).ptr == &mem[0] && t.home(3u, 5u).ptr == &mem[3u * kD + 5u]);
    CHECK(t.ring(DriveCells::Ring::Miss, 2u).ptr == &mem[kNumLayers * kD + 2u] && t.ring(DriveCells::Ring::Ahead, 4u).ptr == &mem[kAll - 1u]);

    // The slot gets the cell of the position with both buffer numbers, the position the old one of the slot.
    const DriveCell home = t.home(3u, 5u), ring = t.ring(DriveCells::Ring::Miss, 2u);
    t.swap(3u, 5u, DriveCells::Ring::Miss, 2u, 77u);
    CHECK(t.version() == 1u && t.is_whole());
    CHECK(t.home(3u, 5u).ptr == ring.ptr && t.home(3u, 5u).buf == ring.buf && t.home(3u, 5u).sweep_buf == ring.sweep_buf);
    CHECK(t.ring(DriveCells::Ring::Miss, 2u).ptr == home.ptr && t.ring(DriveCells::Ring::Miss, 2u).buf == home.buf);
    CHECK(t.left_in(DriveCells::Ring::Miss, 2u).layer == 3u && t.left_in(DriveCells::Ring::Miss, 2u).eid == 77u);
    t.forget_left(DriveCells::Ring::Miss, 2u);
    CHECK(t.left_in(DriveCells::Ring::Miss, 2u).eid == kInvalidExpert);

    std::mt19937 g(5);
    std::vector<const uint8_t*> want(kAll);
    const auto at = [&](uint32_t p) -> const DriveCell& {
        if (p < kNumLayers * kD) return t.home(p / kD, p % kD);
        p -= kNumLayers * kD;
        return p < kMiss ? t.ring(DriveCells::Ring::Miss, p) : t.ring(DriveCells::Ring::Ahead, p - kMiss);
    };
    for (uint32_t p = 0u; p < kAll; ++p) want[p] = at(p).ptr;
    for (int i = 0; i < 20000; ++i) {
        const uint32_t l = g() % kNumLayers, s = g() % kD, q = g() % (kMiss + kAhead);
        if (q < kMiss) t.swap(l, s, DriveCells::Ring::Miss, q);
        else t.swap(l, s, DriveCells::Ring::Ahead, q - kMiss);
        std::swap(want[l * kD + s], want[kNumLayers * kD + q]);
    }
    for (uint32_t p = 0u; p < kAll; ++p) CHECK(at(p).ptr == want[p] && at(p).buf == static_cast<uint16_t>((at(p).ptr - mem.data()) / 56));
    CHECK(t.is_whole() && t.version() == 20001u);
}

void test_boot_ranks() {
    for (const uint32_t cap : {16u, 131u, 384u}) {
        for (const uint32_t w : {0u, 1u, 8u, 16u}) {
            std::set<uint32_t> ranks;
            for (uint32_t s = 0u; s < cap; ++s) {
                const uint32_t r = boot_rank_of_slot(s, cap, w);
                CHECK(r < cap && ranks.insert(r).second && boot_slot_of_rank(r, cap, w) == s);
                CHECK(w != 0u || r == s);
                CHECK((s < w) == (r >= cap - w));
                CHECK(s < w || s == 0u || s == w || r == boot_rank_of_slot(s - 1u, cap, w) + 1u);
            }
        }
    }
}

LayerOrderTable some_order(unsigned seed) {
    LayerOrderTable o{};
    std::mt19937 g(seed);
    for (auto& layer : o) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) layer[e] = static_cast<uint16_t>(e);
        std::shuffle(layer.begin(), layer.end(), g);
    }
    return o;
}

Tp2ExpertCacheConfig config(uint32_t writable, EvictionPolicy policy, uint32_t cap) {
    Tp2ExpertCacheConfig c{};
    c.policy                  = policy;
    c.world_size              = 1u;
    c.expert_slot_bytes       = 18100224ULL;
    c.has_explicit_layer_caps = true;
    for (uint32_t l = 0u; l < kNumLayers; ++l) c.explicit_layer_caps[l] = cap + l % 5u;
    c.writable_slots = writable;
    return c;
}

std::set<uint16_t> residents(const Tp2LayerDirectory& d) {
    std::set<uint16_t> r;
    for (uint32_t s = 0u; s < d.effective_cap(); ++s) if (d.eid_of_slot(s) != kInvalidExpert) r.insert(d.eid_of_slot(s));
    return r;
}

// What the proxy does with the admissions of a request, without the bytes.
void move_out(Tp2LayerDirectory& d, const LayerReservation& res) {
    std::set<int32_t> used;
    for (const auto& a : res.admissions) {
        if (a.ram_slot == kNotResident || a.ram_slot < static_cast<int32_t>(kD)) { CHECK(a.mover_slot == kNotResident); continue; }
        if (a.mover_slot == kNotResident) continue;
        CHECK(a.mover_slot >= 0 && a.mover_slot < static_cast<int32_t>(kD) && used.insert(a.mover_slot).second);
        const uint32_t from = static_cast<uint32_t>(a.mover_slot), to = static_cast<uint32_t>(a.ram_slot);
        const uint16_t x = d.eid_of_slot(from);
        CHECK(x != kInvalidExpert && x != a.expert_id && d.eid_of_slot(to) == a.expert_id);
        CHECK(!std::binary_search(res.hot_eids.begin(), res.hot_eids.end(), x)); // this step does not use it
        for (const auto& b : res.admissions) CHECK(b.expert_id != x && b.victim_eid != static_cast<int32_t>(x));
        const uint64_t used_x = d.last_used_of_slot(from), used_e = d.last_used_of_slot(to), step_x = d.last_step_of_slot(from);
        const uint32_t score_x = d.lfu_score_of_slot(from);
        d.exchange_slots(to, from);
        CHECK(d.eid_of_slot(to) == x && d.eid_of_slot(from) == a.expert_id && d.slot_of(x) == a.ram_slot && d.slot_of(a.expert_id) == a.mover_slot);
        CHECK(d.last_used_of_slot(to) == used_x && d.last_used_of_slot(from) == used_e && d.last_step_of_slot(to) == step_x && d.lfu_score_of_slot(to) == score_x);
    }
}

void test_same_victims(EvictionPolicy policy, int requests) {
    const LayerOrderTable order = some_order(3);
    auto plain = std::make_unique<Tp2ExpertCacheDir>(), rotating = std::make_unique<Tp2ExpertCacheDir>();
    CHECK(plain->init(config(0u, policy, 40u), &order) && rotating->init(config(kD, policy, 40u), &order));
    CHECK(plain->startup_digest_u64() != rotating->startup_digest_u64());
    for (uint32_t l = 0u; l < kNumLayers; ++l) CHECK(residents(plain->layer(l)) == residents(rotating->layer(l)));
    std::mt19937 g(9);
    size_t misses = 0u, movers = 0u, swaps = 0u, copies = 0u;
    for (int i = 0; i < requests; ++i) {
        const uint32_t l = static_cast<uint32_t>(i) % 4u; // few layers, so that each one sees many
        auto &a = plain->layer_mut(l), &b = rotating->layer_mut(l);
        uint64_t bm[kBitmapWords]{};
        for (int n = 1 + static_cast<int>(g() % 11u); n > 0; --n) {
            const uint32_t e = order[l][std::min<uint32_t>(g() % kNumExperts, g() % 120u)];
            bm[e >> 6u] |= 1ULL << (e & 63u);
        }
        LayerReservation ra, rb;
        const bool admit = g() % 50u != 0u;
        CHECK(a.reserve_decode_bitmap(bm, ra, admit) && b.reserve_decode_bitmap(bm, rb, admit));
        CHECK(ra.hot_eids == rb.hot_eids && ra.cold_eids == rb.cold_eids && ra.admissions.size() == rb.admissions.size());
        for (size_t k = 0u; k < ra.admissions.size(); ++k) {
            const auto &x = ra.admissions[k], &y = rb.admissions[k];
            CHECK(x.expert_id == y.expert_id && x.victim_eid == y.victim_eid && (x.ram_slot == kNotResident) == (y.ram_slot == kNotResident));
            CHECK(x.mover_slot == kNotResident);
            misses += 1u;
            movers += y.mover_slot != kNotResident;
            swaps  += y.ram_slot >= 0 && y.ram_slot < static_cast<int32_t>(kD);
            copies += y.ram_slot >= static_cast<int32_t>(kD) && y.mover_slot == kNotResident;
        }
        if (g() % 40u == 0u) { // a request that fails in front of the read
            a.abort_reservation(ra);
            b.abort_reservation(rb);
            continue;
        }
        CHECK(a.commit_reservation(ra) && b.commit_reservation(rb));
        move_out(b, rb);
        if (g() % 400u == 0u) CHECK(residents(a) == residents(b));
    }
    for (uint32_t l = 0u; l < kNumLayers; ++l) CHECK(residents(plain->layer(l)) == residents(rotating->layer(l)));
    CHECK(movers > misses / 2u && swaps > 0u);
    std::printf("  %d requests: %zu misses, %zu in place, %zu moved another expert out, %zu copied themselves\n", requests, misses, swaps, movers, copies);
}

// Lending takes the last slots of a layer. Right after the start these have cold experts, not the hot ones.
void test_lending_after_boot() {
    const LayerOrderTable order = some_order(4);
    auto d = std::make_unique<Tp2ExpertCacheDir>();
    CHECK(d->init(config(kD, EvictionPolicy::CoRoutedNext, 40u), &order));
    Tp2LayerDirectory& l = d->layer_mut(2u);
    const uint32_t cap = l.base_cap();
    for (uint32_t s = 0u; s < kD; ++s) CHECK(l.eid_of_slot(s) == order[2][cap - kD + s]);
    std::vector<EvictedLoanSlot> gone;
    CHECK(l.lend_slots(6u, gone) && gone.size() == 6u);
    for (uint32_t r = 0u; r < kD; ++r) CHECK(l.is_resident(order[2][r]));
    for (const auto& e : gone) {
        const auto* const at = std::find(order[2].begin(), order[2].end(), static_cast<uint16_t>(e.expert_id));
        CHECK(static_cast<uint32_t>(at - order[2].begin()) >= cap - kD - 6u);
    }
}

// Seeds behind a prompt and idle load are copied by the GPU, so they take only slots that the drive does not write, also free ones.
void test_no_copy_into_writable_slots() {
    const LayerOrderTable order = some_order(6);
    for (const uint32_t w : {0u, kD}) {
        auto dirs = std::make_unique<Tp2ExpertCacheDir>();
        CHECK(dirs->init(config(w, EvictionPolicy::CoRoutedNext, 40u), &order));
        Tp2LayerDirectory& l = dirs->layer_mut(2u);
        for (const bool holes : {false, true}) {
            if (holes) { // empty slots, two of them drive-writable
                for (const int32_t s : {0, 3, 20}) CHECK(l.drop_post_prefill_entry({2u, l.eid_of_slot(static_cast<uint32_t>(s)), -1, s, 0u}));
            }
            PrefillRoutingHistogram hist;
            std::array<uint32_t, kNumExperts> value{};
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                if (l.is_resident(static_cast<uint16_t>(e))) continue;
                hist.record(2u, static_cast<uint16_t>(e), 1000u + e);
                value[e] = 1000u + e;
            }
            std::vector<PrefillAdmitEntry> seeds, idle;
            CHECK(l.plan_post_prefill_admit(hist, kNumExperts, seeds));
            l.plan_idle_load(value, kNumExperts, kNumExperts, idle);
            for (const auto* const plan : {&seeds, &idle}) {
                std::set<int32_t> slots;
                for (const auto& e : *plan) CHECK(e.ram_slot >= static_cast<int32_t>(w) && slots.insert(e.ram_slot).second);
                CHECK(slots.size() == l.base_cap() - w); // all the others
            }
        }
        // The rule holds even if somebody plans otherwise.
        const PrefillAdmitEntry into_free{2u, order[2][200], -1, 3, 0u};
        CHECK(!l.is_resident(into_free.expert_id) && l.apply_post_prefill_entry(into_free) == (w == 0u));
        // Experts in lent slots, and then a free drive-writable slot. The end of the loan leaves it free.
        const auto need = [&](std::vector<uint16_t> eids) {
            LayerReservation res{};
            CHECK(l.reserve_decode_batch(eids.data(), eids.size(), res, true) && l.commit_reservation(res));
        };
        for (uint16_t e = 0u; l.resident_count() < l.base_cap(); ++e) if (!l.is_resident(e)) need({e});
        CHECK(l.expand_loan(4u));
        for (uint16_t e = 383u; l.resident_count() < l.effective_cap(); --e) if (!l.is_resident(e)) need({e});
        CHECK(l.drop_post_prefill_entry({2u, l.eid_of_slot(1u), -1, 1, 0u}));
        std::vector<LoanMove>        moves;
        std::vector<EvictedLoanSlot> gone;
        CHECK(l.reclaim_loan_keep_hot(moves, gone) && !moves.empty());
        for (const auto& mv : moves) CHECK(mv.to >= static_cast<int32_t>(w) && mv.to < static_cast<int32_t>(l.base_cap()));
        for (const auto& ev : gone) CHECK(ev.ram_slot >= static_cast<int32_t>(w));
        CHECK(l.resident_count() == l.base_cap() - (w == 0u ? 0u : 1u));
    }
}

void test_refused_configs() {
    const LayerOrderTable order = some_order(1);
    auto d = std::make_unique<Tp2ExpertCacheDir>();
    Tp2ExpertCacheConfig c = config(kD, EvictionPolicy::CoRoutedNext, 40u);
    c.explicit_pin = 4u;
    CHECK(!d->init(c, &order)); // pinned slots are the first ones as well
    CHECK(!d->init(config(41u, EvictionPolicy::CoRoutedNext, 40u), &order));
}
} // namespace

int main() {
    test_table();
    test_boot_ranks();
    test_same_victims(EvictionPolicy::CoRoutedNext, 100000);
    test_same_victims(EvictionPolicy::CoRouted, 20000);
    test_same_victims(EvictionPolicy::DecayingLfu, 20000);
    test_same_victims(EvictionPolicy::Lru, 20000);
    test_lending_after_boot();
    test_no_copy_into_writable_slots();
    test_refused_configs();
    std::printf("PASS test_tp1_drive_cells_host, %d checks\n", g_checks);
}
