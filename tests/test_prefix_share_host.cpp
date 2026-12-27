// tests/test_prefix_share_host.cpp — host tests for DS41_PREFIX_SHARE (non-consuming checkpoint
// adoption) and shared-page safety:
//   - protocol helpers (flag, payload, startup tag), snapshot eligibility;
//   - ParkedSlotPrefixManager: a share keeps the donor parked (sequential side request and
//     concurrent same-prefix requests both hit), LRU touch, shared prefix counted once;
//   - a page-pool model with the real PageShareCounts that mirrors Ds41KvPool::clone_prefix_pages
//     and truncate_slot's copy-on-write of a shared tail page. It reproduces the hazard the COW
//     fixes (a slot truncated into a page another slot still holds, then appending into it) and
//     checks that no holder ever sees another holder's writes, with random fuzz;
//   - finish_request_tp4_locked and resolve_inflight_holds_locked as they ship, on that pool: what a numerical fault takes
//     out of the cache, and who waits for that.
#include "ds41_fast.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_limits.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace ds41;
namespace pr = ds41::prefix_resume;

static void test_protocol_helpers() {
    REQUIRE(pr::adopt_has_payload(pr::kAdoptFlagResume));
    REQUIRE(pr::adopt_has_payload(pr::kAdoptFlagShare | 1u));
    REQUIRE(!pr::adopt_has_payload(1u));
    REQUIRE(((pr::kAdoptFlagShare | 1u) & 0xFFu) == 1u);
    REQUIRE((pr::kAdoptFlagShare & pr::kAdoptFlagResume) == 0u);
    REQUIRE(pr::startup_proto_tag(0, false) == 0ULL);
    REQUIRE(pr::startup_proto_tag(0, true) != 0ULL);
    REQUIRE(pr::startup_proto_tag(2, true) != pr::startup_proto_tag(2, false));
    REQUIRE(pr::startup_proto_tag(2) == pr::startup_proto_tag(2, false));
    REQUIRE(pr::startup_proto_tag(1, true) != pr::startup_proto_tag(2, true));
    REQUIRE(pr::share_snapshot_eligible(true, false, 5000, 5000));
    REQUIRE(!pr::share_snapshot_eligible(true, true, 5000, 5000));   // resident ckpt 1
    REQUIRE(!pr::share_snapshot_eligible(true, false, 5001, 5000));  // other length
    REQUIRE(!pr::share_snapshot_eligible(false, false, 5000, 5000));
    REQUIRE(pr::shared_prefix_tokens(5000) == 4992);
    REQUIRE(pr::shared_prefix_tokens(127) == 0);
    unsetenv("DS41_PREFIX_SHARE");
    REQUIRE(pr::share_enabled_from_env());
    setenv("DS41_PREFIX_SHARE", "0", 1);
    REQUIRE(!pr::share_enabled_from_env());
    unsetenv("DS41_PREFIX_SHARE");
}

static std::vector<int32_t> seq(int n, int salt) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = (i * 31 + salt * (i > 90000 ? 7 : 0)) % 50000;
    return v;
}

// The coordinator's D cases at the manager level: the donor stays parked across a share, so a
// later main turn (sequential fork) and a concurrent same-prefix request both hit it.
static void test_share_keeps_donor_parked() {
    ParkedSlotPrefixManager m;
    const int P = 100000;
    auto conv = seq(P + 2000, 0);
    REQUIRE(m.park_slot(1, std::vector<int32_t>(conv.begin(), conv.begin() + P + 800), {{0, P}, {1, P + 800}}));
    // Side request: same history + a different suffix.
    auto side = std::vector<int32_t>(conv.begin(), conv.begin() + P);
    for (int i = 0; i < 400; ++i) side.push_back(40000 + i);
    auto hit = m.find_longest_match(side.data(), side.size());
    REQUIRE(hit.found && hit.slot_id == 1 && hit.hit_len == P);
    // Shared adoption: no adopt_slot(); the side child parks later in slot 2 with a link.
    m.touch(1);
    const uint64_t donor_serial = m.parked_serial(1);
    REQUIRE(donor_serial != 0ULL);
    // Concurrent request while the side request runs: still a hit on slot 1.
    auto conc = std::vector<int32_t>(conv.begin(), conv.begin() + P);
    conc.push_back(7);
    REQUIRE(m.find_longest_match(conc.data(), conc.size()).slot_id == 1);
    ParkedSlotPrefixManager::ShareLink link{1, donor_serial, pr::shared_prefix_tokens(P)};
    REQUIRE(m.park_slot(2, side, {{0, static_cast<int32_t>(side.size())}}, false, link));
    // Main next turn diverges inside the side request's suffix: still hits the donor at P.
    auto main_turn = std::vector<int32_t>(conv.begin(), conv.begin() + P + 2000);
    auto again = m.find_longest_match(main_turn.data(), main_turn.size());
    REQUIRE(again.found && again.slot_id == 1 && again.hit_len >= P);
    // Shared prefix counted once while both are parked.
    const uint64_t both = m.total_parked_kv_tokens();
    REQUIRE(both == static_cast<uint64_t>(P + 800) + side.size() - static_cast<uint64_t>(pr::shared_prefix_tokens(P)));
    // Donor evicted: the child's pages are its own again.
    REQUIRE(m.evict_slot(1));
    REQUIRE(m.total_parked_kv_tokens() == side.size());
    // A different slot parked under the donor's id does not revive the link.
    REQUIRE(m.park_slot(1, std::vector<int32_t>(conv.begin(), conv.begin() + 3000), {{0, 3000}}));
    REQUIRE(m.parked_serial(1) != donor_serial);
    REQUIRE(m.total_parked_kv_tokens() == side.size() + 3000u);
    // LRU: touch moves a slot to most recently used.
    REQUIRE(m.select_lru_evict_slot() == 2);
    m.touch(2);
    REQUIRE(m.select_lru_evict_slot() == 1);
}

// ---------------------------------------------------------------------------
// Page-pool model (one ratio-1 source, 64 entries per page). Each entry holds the id of the
// write that produced it; a slot's view of entry e is pages[table[e/64]][e%64].
// ---------------------------------------------------------------------------
struct ModelPool {
    static constexpr int kPage = 64;
    int total = 0;
    std::vector<std::vector<int64_t>> pages;
    std::vector<int32_t> free_list;
    pr::PageShareCounts shares;
    std::map<int, std::vector<int32_t>> tables;
    std::map<int, int> len;
    bool cow = true;

    explicit ModelPool(int n) : total(n), pages(static_cast<size_t>(n), std::vector<int64_t>(kPage, -1)) {
        for (int i = n - 1; i >= 0; --i) free_list.push_back(i);
        shares.init(n);
    }
    void release(int32_t pg) { if (shares.release(pg)) free_list.push_back(pg); }
    bool append(int slot, int n, int64_t tag) {
        auto& t = tables[slot];
        int& L = len[slot];
        for (int i = 0; i < n; ++i, ++L) {
            if (L / kPage >= static_cast<int>(t.size())) {
                if (free_list.empty()) return false;
                t.push_back(free_list.back());
                free_list.pop_back();
            }
            pages[static_cast<size_t>(t[static_cast<size_t>(L / kPage)])][static_cast<size_t>(L % kPage)] = tag * 1000000 + L;
        }
        return true;
    }
    // Ds41KvPool::truncate_slot (+ cow_shared_tail_pages_).
    bool truncate(int slot, int new_len) {
        auto& t = tables[slot];
        const int need = (new_len + kPage - 1) / kPage;
        while (static_cast<int>(t.size()) > need) { release(t.back()); t.pop_back(); }
        len[slot] = new_len;
        if (cow && new_len % kPage != 0) {
            const int idx = new_len / kPage;
            const int32_t old_pg = t[static_cast<size_t>(idx)];
            if (shares.refs(old_pg) > 0) {
                if (free_list.empty()) return false;
                const int32_t np = free_list.back();
                free_list.pop_back();
                pages[static_cast<size_t>(np)] = pages[static_cast<size_t>(old_pg)];
                t[static_cast<size_t>(idx)] = np;
                (void)shares.release(old_pg);
            }
        }
        return true;
    }
    // Ds41KvPool::clone_prefix_pages: whole pages shared, partial tail copied.
    bool clone(int dst, int src, int L) {
        const auto& st = tables[src];
        const int full = L / kPage, part = L % kPage;
        auto& dt = tables[dst];
        dt.assign(st.begin(), st.begin() + full);
        for (int32_t pg : dt) shares.add(pg);
        if (part) {
            if (free_list.empty()) return false;
            const int32_t np = free_list.back();
            free_list.pop_back();
            pages[static_cast<size_t>(np)] = pages[static_cast<size_t>(st[static_cast<size_t>(full)])];
            dt.push_back(np);
        }
        len[dst] = L;
        return true;
    }
    // Ds41KvPool::share_prefix_pages (resume): L page aligned.
    void share(int dst, int src, int L) {
        const auto& st = tables[src];
        auto& dt = tables[dst];
        dt.assign(st.begin(), st.begin() + L / kPage);
        for (int32_t pg : dt) shares.add(pg);
        len[dst] = L;
    }
    void reset(int slot) {
        for (int32_t pg : tables[slot]) release(pg);
        tables.erase(slot);
        len.erase(slot);
    }
    std::vector<int64_t> view(int slot, int n) {
        std::vector<int64_t> v;
        const auto& t = tables[slot];
        for (int e = 0; e < n; ++e) v.push_back(pages[static_cast<size_t>(t[static_cast<size_t>(e / kPage)])][static_cast<size_t>(e % kPage)]);
        return v;
    }
    bool accounting_ok() {
        std::vector<int> holders(static_cast<size_t>(total), 0);
        for (auto& kv : tables) for (int32_t pg : kv.second) holders[static_cast<size_t>(pg)]++;
        std::vector<int> in_free(static_cast<size_t>(total), 0);
        for (int32_t pg : free_list) in_free[static_cast<size_t>(pg)]++;
        for (int pg = 0; pg < total; ++pg) {
            const int h = holders[static_cast<size_t>(pg)];
            if (in_free[static_cast<size_t>(pg)] > 1) return false;
            if (h == 0 && in_free[static_cast<size_t>(pg)] != 1) return false;
            if (h > 0 && (in_free[static_cast<size_t>(pg)] != 0 || shares.refs(pg) != h - 1)) return false;
        }
        return true;
    }
};

// Hazard: a donor re-parked with a checkpoint below its resume provenance (cancel park) is used
// as a resume donor beyond that checkpoint, then adopted at the checkpoint and continued. Without
// the copy-on-write the donor's append lands in a page the child still reads.
static void test_cow_fixes_truncate_into_shared_page() {
    for (int with_cow = 0; with_cow <= 1; ++with_cow) {
        ModelPool p(64);
        p.cow = with_cow != 0;
        REQUIRE(p.append(0, 1000, 1));            // donor: ckpt at 600, prefill to 1000
        p.share(1, 0, 896);                       // resume child keeps [0, 896) (page aligned)
        const auto before = p.view(1, 896);
        REQUIRE(p.truncate(0, 600));              // donor adopted at its checkpoint 600
        REQUIRE(p.append(0, 300, 2));             // continuation writes [600, 900)
        const bool child_intact = (p.view(1, 896) == before);
        REQUIRE(child_intact == (with_cow != 0)); // corrupted without COW, intact with it
        REQUIRE(p.accounting_ok());
    }
}

static void test_clone_is_isolated() {
    ModelPool p(64);
    REQUIRE(p.append(0, 700, 1));
    REQUIRE(p.clone(1, 0, 650));                  // 10 shared pages + private copy of page 10
    REQUIRE(p.view(1, 650) == p.view(0, 650));
    const auto donor = p.view(0, 700);
    REQUIRE(p.append(1, 200, 2));                 // child continues into its private tail
    REQUIRE(p.view(0, 700) == donor);             // donor untouched
    REQUIRE(p.accounting_ok());
    p.reset(0);                                   // donor evicted first: child keeps its pages
    REQUIRE(p.accounting_ok());
    REQUIRE(p.view(1, 650).size() == 650u);
    p.reset(1);
    REQUIRE(p.accounting_ok());
    REQUIRE(static_cast<int>(p.free_list.size()) == 64);
}

static void test_fuzz_shared_pages() {
    std::mt19937 rng(424242u);
    int ops = 0;
    for (int round = 0; round < 300; ++round) {
        ModelPool p(256);
        std::map<int, std::vector<int64_t>> expect;   // what each slot must read
        int next_tag = 1;
        REQUIRE(p.append(0, 500 + static_cast<int>(rng() % 3000), next_tag++));
        expect[0] = p.view(0, p.len[0]);
        for (int step = 0; step < 40; ++step) {
            ++ops;
            std::vector<int> live;
            for (auto& kv : p.len) live.push_back(kv.first);
            const int s = live[rng() % live.size()];
            const int L = p.len[s];
            int free_slot = 0;
            while (p.len.count(free_slot)) ++free_slot;
            switch (rng() % 5) {
                case 0: { // clone (share adoption) at a random length
                    if (L == 0 || free_slot >= 12) break;
                    const int at = 1 + static_cast<int>(rng() % static_cast<uint32_t>(L));
                    if (!p.clone(free_slot, s, at)) break;
                    expect[free_slot] = std::vector<int64_t>(expect[s].begin(), expect[s].begin() + at);
                    break;
                }
                case 1: { // resume share at a page-aligned length
                    if (L < 64 || free_slot >= 12) break;
                    const int at = (1 + static_cast<int>(rng() % static_cast<uint32_t>(L / 64))) * 64;
                    p.share(free_slot, s, at);
                    expect[free_slot] = std::vector<int64_t>(expect[s].begin(), expect[s].begin() + at);
                    break;
                }
                case 2: { // truncate (checkpoint restore) then append (continuation)
                    const int to = static_cast<int>(rng() % static_cast<uint32_t>(L + 1));
                    if (!p.truncate(s, to)) break;
                    expect[s].resize(static_cast<size_t>(to));
                    const int n = static_cast<int>(rng() % 300);
                    const int tag = next_tag++;
                    if (!p.append(s, n, tag)) { expect[s] = p.view(s, p.len[s]); break; }
                    expect[s] = p.view(s, p.len[s]);
                    for (int e = to; e < to + n; ++e) REQUIRE(expect[s][static_cast<size_t>(e)] == tag * 1000000LL + e);
                    break;
                }
                case 3: { // append
                    const int n = static_cast<int>(rng() % 200);
                    const int tag = next_tag++;
                    const int before = p.len[s];
                    if (p.append(s, n, tag)) {
                        for (int e = before; e < before + n; ++e) expect[s].push_back(tag * 1000000LL + e);
                    } else {
                        expect[s] = p.view(s, p.len[s]);
                    }
                    break;
                }
                default: { // evict / reset
                    if (p.len.size() <= 1) break;
                    p.reset(s);
                    expect.erase(s);
                    break;
                }
            }
            REQUIRE(p.accounting_ok());
            for (auto& kv : expect) REQUIRE(p.view(kv.first, static_cast<int>(kv.second.size())) == kv.second);
        }
    }
    std::printf("  shared-page fuzz: %d operations, every holder reads only its own writes\n", ops);
}

// ---------------------------------------------------------------------------
// Safe adoption, eviction order and memory caps
// ---------------------------------------------------------------------------

// P1: a consuming adoption may only truncate into pages nobody else holds.
static void test_consuming_adopt_refused_below_share_horizon() {
    ModelPool p(64);
    REQUIRE(p.append(0, 1000, 1));                 // donor: checkpoint at 600, prefill to 1000
    p.share(1, 0, 896);                            // resume child holds pages [0, 896)
    pr::PageShareCounts& sc = p.shares;
    // Truncating the donor to 600 keeps page 9 (entries 576..639) and releases 10..15:
    // pages 9..13 are shared -> refused. At 896 (page 14 on) nothing is shared -> allowed.
    REQUIRE(pr::pages_shared_from(p.tables[0], 600, sc));
    REQUIRE(pr::pages_shared_from(p.tables[0], 895, sc));
    REQUIRE(!pr::pages_shared_from(p.tables[0], 896, sc));
    REQUIRE(!pr::pages_shared_from(p.tables[0], 1000, sc));
    // The old budget credited every donor page above 600 as freed by the truncation: only the
    // unshared ones are. With the refusal the credit is exact.
    const int free_before = static_cast<int>(p.free_list.size());
    REQUIRE(p.truncate(0, 896));
    REQUIRE(static_cast<int>(p.free_list.size()) == free_before + (16 - 14)); // pages 14, 15 freed
    REQUIRE(p.accounting_ok());
    // No sharing at all: never refused.
    pr::PageShareCounts empty;
    REQUIRE(!pr::pages_shared_from(p.tables[0], 0, empty));
}

// Who may have read a suspect page after a numerical fault: the page tables know it also when the donor has left, and when a
// next turn has taken over the slot of the conversation.
static void test_slots_that_share_a_page() {
    ModelPool p(256);
    const auto share = [&](int a, int b) { return pr::share_a_page(p.tables[a], p.tables[b], p.shares); };
    REQUIRE(p.append(0, 1100, 1));  // the shared beginning
    REQUIRE(p.append(9, 1100, 9));  // another conversation
    REQUIRE(!share(0, 9));
    for (int c = 1; c <= 3; ++c) {  // three conversations from its checkpoint, of different lengths
        REQUIRE(p.clone(c, 0, 1100));
        REQUIRE(p.append(c, 100 * c, 10 + c));
    }
    REQUIRE(p.clone(4, 3, 1300));   // a next turn that shares with its conversation
    REQUIRE(p.append(4, 50, 14));
    for (int a = 0; a <= 4; ++a) {
        for (int b = 0; b <= 4; ++b) REQUIRE(a == b || (share(a, b) && share(b, a)));
        REQUIRE(!share(a, 9) && !share(9, a));
    }
    p.reset(0);                     // the beginning is thrown out: its pages live on in the conversations
    REQUIRE(share(1, 2) && share(2, 4) && !share(1, 9) && !share(0, 1));
    REQUIRE(p.truncate(2, 1110));   // a consuming adoption keeps them
    REQUIRE(share(1, 2));
    for (int s : {1, 3, 4}) p.reset(s);
    REQUIRE(!share(2, 9) && p.accounting_ok());
    // Below one page nothing is shared, only copied.
    REQUIRE(p.append(5, 40, 5) && p.clone(6, 5, 40) && !share(5, 6));
    pr::PageShareCounts none;
    REQUIRE(!pr::share_a_page({1, 2}, {1, 2}, none));
    p.shares.add(7);
    REQUIRE(!pr::share_a_page({-1, 3}, {-1, 7}, p.shares) && pr::share_a_page({-1, 7}, {-1, 7, 8}, p.shares));
}

// ---------------------------------------------------------------------------
// What finish_request_tp4_locked and resolve_inflight_holds_locked (src/engine/12_step_tp4.cuh, 10_step_common.cuh, copied
// by tests/extract_methods.py) need of the engine
// ---------------------------------------------------------------------------
namespace ds41::runtime {
struct ResidentSlotCheckpointMeta {
    static bool env_enabled() { return true; }
    static bool should_copy_prompt_ckpt0(int32_t, int32_t) { return true; }
};
} // namespace ds41::runtime
struct StepProfileStats {
    bool enabled = false;
    double finish_req_ms = 0;
    int finish_req_calls = 0;
    static double ms_since(std::chrono::steady_clock::time_point) { return 0; }
};
struct ActiveReq {
    std::vector<int32_t> prompt;
    int32_t slot_id = -1, prefill_done = 0, next_pos = 0, resume_first_chunk = 0, prefix_reused = 0;
    int32_t prompt_ckpt_len = 0, adopted_ckpt_len[2] = {0, 0};
    uint32_t prefix_kind = 0;
    bool cancelled = false, pending_prompt_ckpt = false, vision_no_park = false, resume_no_park = false;
    bool live_donor_refused = false, has_vision = false;
    std::vector<uint32_t> vis_positions;
    std::shared_ptr<int> vis_embeds;
    int images = 0;
    std::chrono::steady_clock::time_point inflight_hold_t0{};
    uint64_t admit_serial = 0, split_key = 0, cache_ns_id = 0, cache_salt_id = 0, live_donor_serial = 0;
    ParkedSlotPrefixManager::ShareLink share_link{}, live_donor_parked{};
    pr::InflightHold inflight_hold{};
    numeric_guard::Fault fault = numeric_guard::Fault::kNone;
    bool faulted() const { return fault != numeric_guard::Fault::kNone; }
};
struct ds41_engine_t {
    static constexpr int kSlots = 8;
    struct Runtime {
        struct Pool : ModelPool {
            Pool() : ModelPool(512) {}
            int32_t slot_seq_len(int s) const { return len.count(s) ? len.at(s) : 0; }
            bool resume_redirect_armed(int) const { return false; }
            bool slots_share_pages(int a, int b) const {
                return tables.count(a) && tables.count(b) && pr::share_a_page(tables.at(a), tables.at(b), shares);
            }
        } pool;
        const Pool& kv_pool() const { return pool; }
        bool a7_async_ckpt_enabled() const { return false; }
        bool async_ckpt_faulted() const { return false; }
    } tp4_runtime;
    struct Checkpoint {
        int32_t seq_len = 0;
        bool resident_in_place = false;
        bool valid() const { return seq_len > 0; }
    };
    struct {
        bool is_active() const { return true; }
        bool has_pending_truncate() const { return false; }
        bool flush_pending_truncate() { return true; }
    } cluster;
    struct { uint32_t rank = 1; } cfg; // not 0: no log lines
    struct { int cancel_parks = 0, cancel_parks_resume_only = 0; } prefix_stats;
    StepProfileStats decode_prof;
    ParkedSlotPrefixManager parked_mgr;
    std::unordered_map<uint64_t, ActiveReq> reqs;
    std::vector<std::vector<int32_t>> slot_history = std::vector<std::vector<int32_t>>(kSlots);
    std::vector<std::array<Checkpoint, 2>> slot_checkpoints = std::vector<std::array<Checkpoint, 2>>(kSlots);
    std::vector<pr::Provenance> slot_resume_prov = std::vector<pr::Provenance>(kSlots);
    bool end_early_enabled = true;
    bool prefix_park_enabled = true, prefix_cancel_park_enabled = true, prefix_split_enabled = false, batch_invariant_exact = true;
    int prefix_resume_level = 2, end_early_releases = 0;
    bool prefix_inflight_share_enabled = true, kv_vmm_enabled = false, step_committed_mutation = false;
    struct { const int* suspended_part(uint64_t) const { return nullptr; } } slice;
    struct { uint64_t prefix_cache_hits = 0; } metrics;
    uint64_t prefix_resume_hits = 0, prefix_resume_saved_tokens = 0;
    std::vector<uint8_t> slot_in_use = std::vector<uint8_t>(kSlots, 1u);
    std::vector<int> slot_images = std::vector<int>(kSlots);

    // A request whose prompt is in the KV memory and that has written `answer` tokens. With `donor` its first `kept` tokens
    // come from that parked slot.
    void run(uint64_t id, int slot, std::vector<int32_t> tokens, int answer, int donor = -1, int kept = 0) {
        ActiveReq& q = reqs[id];
        q.admit_serial = id;
        q.slot_id = slot;
        q.prompt = tokens;
        q.prefill_done = q.prompt_ckpt_len = static_cast<int32_t>(tokens.size());
        if (donor >= 0) {
            q.share_link = {donor, parked_mgr.parked_serial(donor), pr::shared_prefix_tokens(kept)};
            REQUIRE(q.share_link.donor_serial != 0u && tp4_runtime.pool.clone(slot, donor, kept));
        }
        slot_checkpoints[slot][0].seq_len = q.prompt_ckpt_len;
        slot_resume_prov[slot].relaxed_end = q.prefill_done;
        tokens.resize(tokens.size() + static_cast<size_t>(answer), 7);
        REQUIRE(tp4_runtime.pool.append(slot, static_cast<int>(tokens.size()) - kept, static_cast<int64_t>(id)));
        slot_history[slot] = std::move(tokens);
    }
};
static bool flush_pending_async_checkpoint_locked(ds41_engine_t*) { return true; }
static bool enforce_parked_limits_locked(ds41_engine_t*, int32_t) { return true; }
static void note_prefix_outcome_locked(ds41_engine_t*, ActiveReq&) {}
static bool checkpoint_slot_lockstep_locked(ds41_engine_t* e, int32_t slot, int id, bool*) {
    e->slot_checkpoints[slot][id] = {e->tp4_runtime.pool.slot_seq_len(slot), id == 1};
    return true;
}
static bool reset_slot_lockstep_locked(ds41_engine_t* e, int32_t slot) {
    e->tp4_runtime.pool.reset(slot);
    e->slot_history[slot].clear();
    e->slot_checkpoints[slot] = {};
    e->slot_resume_prov[slot].reset();
    return true;
}
static bool g_evict_fails = false;
static bool evict_parked_slot_lockstep_locked(ds41_engine_t* e, int32_t slot) {
    if (g_evict_fails) throw std::bad_alloc();
    return e->parked_mgr.evict_slot(slot) && reset_slot_lockstep_locked(e, slot);
}
static void latch_kv_vmm_fatal_locked(ds41_engine_t*, const char*) {}
static bool finish_split_hold_locked(ds41_engine_t*, uint64_t, ActiveReq&) { return true; }
static void drop_stuck_holds_locked(ds41_engine_t*, const std::vector<std::pair<uint64_t, uint64_t>>&) {}
static void hold_for_leader_locked(ActiveReq&, uint64_t, const pr::InflightChoice&) {}
// The leader if it may serve others, as live_prefix_donors_locked() decides it.
static pr::InflightChoice plan_held_request_locked(ds41_engine_t* e, const ActiveReq& r) {
    pr::InflightChoice c{};
    const auto lead = e->reqs.find(r.inflight_hold.leader_id);
    if (lead == e->reqs.end() || lead->second.resume_no_park || lead->second.faulted()) return c;
    c.action = pr::InflightAction::kAttach;
    c.slot_id = lead->second.slot_id;
    c.request_id = lead->first;
    c.serial = lead->second.admit_serial;
    c.plan.found = true;
    c.plan.keep_len = 8192;
    c.plan.replay_start = 8192 - 2560;
    return c;
}
static bool resume_child_from_parked_lockstep_locked(ds41_engine_t* e, int32_t child, int32_t donor, const pr::Plan& p, bool* committed) {
    e->tp4_runtime.pool.share(child, donor, p.keep_len);
    return *committed = true;
}
#include "inflight_holds.inc"
#include "finish_request.inc"
static void refresh_slot_metrics_locked(ds41_engine_t*) {}
// What the first loop of a step does with one request. Those in `finished_ids` end with the step.
static ds41_status_t reap_ended(ds41_engine_t* engine, uint64_t id, std::vector<ds41_step_token_t>& produced,
                                std::vector<uint64_t>& finished_ids) {
    const auto it = engine->reqs.find(id);
#include "reap_ended.inc"
    return DS41_OK;
}

// Two requests continue one parked prompt and the first one ends with a numerical fault while the second one still runs. The
// donor goes at once. The second one holds the same pages, so it must not park them again, however it ends.
static void test_fault_beside_a_running_sibling() {
    using numeric_guard::Fault;
    const auto prompt = seq(8192, 0);
    const auto turn = [&](int more) {
        auto t = prompt;
        for (int i = 0; i < more; ++i) t.push_back(60000 + more);
        return t;
    };
    enum End { kDone, kCancelled, kFaulted };
    for (const bool split : {false, true}) for (const Fault fault : {Fault::kNonFinite, Fault::kGrammar}) for (const End end : {kDone, kCancelled, kFaulted}) {
        ds41_engine_t e;
        e.prefix_split_enabled = split;
        const auto finish = [&](uint64_t id) { REQUIRE(finish_request_tp4_locked(&e, id) == DS41_OK && !e.reqs.count(id)); };
        e.run(1, 0, prompt, 40);                    // the donor, with checkpoint 0 at 8,192 tokens
        finish(1);
        e.run(2, 1, std::vector<int32_t>(3000, 5), 10); // two conversations that have nothing to do with it
        finish(2);
        e.run(3, 2, std::vector<int32_t>(3000, 6), 10);
        const auto hit = e.parked_mgr.find_longest_match(turn(20).data(), turn(20).size());
        REQUIRE(hit.found && hit.slot_id == 0 && hit.hit_len == 8192 && hit.ckpt_id == 0);
        e.run(4, 3, turn(20), 16, 0, 8192);
        e.run(5, 4, turn(30), 16, 0, 8192);
        REQUIRE(e.tp4_runtime.pool.slots_share_pages(3, 4) && e.parked_mgr.is_parked(0));

        const bool suspect = fault != Fault::kGrammar; // that one says nothing about the KV state
        REQUIRE(!fault_cleanup_pending_locked(&e));
        e.reqs.at(4).fault = fault;                 // from here to the next step a new request must not use the cache
        REQUIRE(fault_cleanup_pending_locked(&e) == suspect);
        finish(4);
        REQUIRE(!fault_cleanup_pending_locked(&e));
        REQUIRE(e.parked_mgr.is_parked(0) != suspect && !e.parked_mgr.is_parked(3));
        REQUIRE(e.reqs.at(5).resume_no_park == suspect && !e.reqs.at(3).resume_no_park && e.parked_mgr.is_parked(1));

        if (end == kCancelled) e.reqs.at(5).cancelled = true;
        if (end == kFaulted) e.reqs.at(5).fault = Fault::kUncertified;
        finish(5);
        REQUIRE(e.parked_mgr.is_parked(4) == (!suspect && end != kFaulted));
        REQUIRE(e.parked_mgr.find_longest_match(turn(20).data(), turn(20).size()).found == (!suspect && end != kFaulted));
        finish(3);
        REQUIRE(e.parked_mgr.is_parked(1) && e.parked_mgr.is_parked(2) && e.tp4_runtime.pool.accounting_ok());
    }
    // The other order: the second one parks before the first one is cleaned up, also in the same step, and a third one has
    // started from it. If the donor has left, no link leads to them, only the pages.
    for (const bool donor_left : {false, true}) for (const bool same_step : {false, true}) {
        ds41_engine_t e;
        e.run(1, 0, prompt, 40);
        REQUIRE(finish_request_tp4_locked(&e, 1) == DS41_OK);
        e.run(4, 3, turn(20), 16, 0, 8192);
        e.run(5, 4, turn(30), 16, 0, 8192);
        if (donor_left) REQUIRE(evict_parked_slot_lockstep_locked(&e, 0));
        if (same_step) e.reqs.at(4).fault = Fault::kNonFinite;
        REQUIRE(finish_request_tp4_locked(&e, 5) == DS41_OK && e.parked_mgr.is_parked(4));
        REQUIRE(fault_cleanup_pending_locked(&e) == same_step);
        if (!same_step) e.run(6, 5, turn(30), 16, 4, 8222);
        e.reqs.at(4).fault = Fault::kNonFinite;
        REQUIRE(finish_request_tp4_locked(&e, 4) == DS41_OK && e.parked_mgr.parked_count() == 0u);
        if (!same_step) REQUIRE(e.reqs.at(6).resume_no_park && finish_request_tp4_locked(&e, 6) == DS41_OK);
        REQUIRE(e.parked_mgr.parked_count() == 0u && e.tp4_runtime.pool.free_list.size() == 512u);
    }
}

// A request waits for the prompt of a running one. That one has the pages of a parked prompt, and an exact hit on the same
// prompt faults in the step in which the waiting one could attach. It must wait for the cleanup and then start cold.
static void test_fault_before_a_held_request_attaches() {
    using numeric_guard::Fault;
    const auto prompt = seq(8192, 0);
    auto longer = prompt;
    longer.resize(16384, 9);
    for (const Fault fault : {Fault::kNone, Fault::kGrammar, Fault::kNonFinite}) {
        ds41_engine_t e;
        e.run(1, 0, prompt, 40);
        REQUIRE(finish_request_tp4_locked(&e, 1) == DS41_OK);
        e.run(2, 1, longer, 0, 0, 8192);    // it has just finished its prompt
        e.run(3, 2, prompt, 0, 0, 8192);    // the exact hit
        ActiveReq& held = e.reqs[4];
        held.admit_serial = 4;
        held.slot_id = 3;
        held.prompt = longer;
        held.inflight_hold = {2, 2, 8192, 16384, false};
        const std::vector<uint64_t> ids = {2, 3, 4};

        e.reqs.at(3).fault = fault;
        REQUIRE(resolve_inflight_holds_locked(&e, ids));
        const bool suspect = fault == Fault::kNonFinite;
        REQUIRE(held.inflight_hold.active() == suspect && e.tp4_runtime.pool.slots_share_pages(1, 3) == !suspect);
        if (!suspect) continue;
        REQUIRE(finish_request_tp4_locked(&e, 3) == DS41_OK && !e.parked_mgr.is_parked(0) && e.reqs.at(2).resume_no_park);
        REQUIRE(resolve_inflight_holds_locked(&e, ids));
        REQUIRE(!held.inflight_hold.active() && held.prefill_done == 0 && !e.tp4_runtime.pool.slots_share_pages(1, 3));
    }
}

// DS41_END_EARLY=0: an ended request keeps its slot until the end of the step. A numerical fault must not, or a request
// that waits for another one waits a step longer, and longer still if each step brings a new fault. If the cleanup runs out
// of memory, the donor is still parked and the fault is forgotten: the step must count as changed, which ends the engine.
static void test_fault_ends_at_once_without_end_early() {
    using numeric_guard::Fault;
    const auto prompt = seq(8192, 0);
    auto longer = prompt;
    longer.resize(16384, 9);
    for (const bool end_early : {true, false}) for (const bool out_of_memory : {false, true})
    for (const Fault fault : {Fault::kNone, Fault::kGrammar, Fault::kNonFinite, Fault::kUncertified}) {
        ds41_engine_t e;
        e.end_early_enabled = end_early;
        e.run(1, 0, prompt, 40);
        REQUIRE(finish_request_tp4_locked(&e, 1) == DS41_OK && e.parked_mgr.is_parked(0));
        e.run(2, 1, prompt, 16, 0, 8192);
        e.run(3, 2, longer, 0, 0, 8192);    // another one with the same donor, at the end of its prompt
        ActiveReq& held = e.reqs[4];        // and one that waits for it
        held.admit_serial = 4;
        held.slot_id = 3;
        held.prompt = longer;
        held.inflight_hold = {3, 3, 8192, 16384, false};
        e.reqs.at(2).cancelled = fault == Fault::kNone;
        e.reqs.at(2).fault = fault;
        const bool suspect = fault == Fault::kNonFinite || fault == Fault::kUncertified, at_once = end_early || suspect;
        std::vector<ds41_step_token_t> produced;
        std::vector<uint64_t> finished_ids;
        e.step_committed_mutation = false;
        if (out_of_memory) {
            if (!suspect) continue;
            g_evict_fails = true;
            bool thrown = false;
            try { (void)reap_ended(&e, 2, produced, finished_ids); } catch (const std::bad_alloc&) { thrown = true; }
            g_evict_fails = false;
            REQUIRE(thrown && e.parked_mgr.is_parked(0) && !fault_cleanup_pending_locked(&e) && e.step_committed_mutation);
            continue;
        }
        REQUIRE(reap_ended(&e, 2, produced, finished_ids) == DS41_OK && produced.size() == 1u);
        const ds41_step_token_t& t = produced[0];
        REQUIRE(t.request_id == 2u && t.token_id == kEosTokenId && t.is_finished == 1u && t.reserved == static_cast<uint8_t>(fault));
        REQUIRE(t.finish_reason == (fault == Fault::kNone ? 3u : numeric_guard::kFinishReasonFault));
        REQUIRE(e.reqs.count(2) == !at_once && finished_ids == (at_once ? std::vector<uint64_t>{} : std::vector<uint64_t>{2}));
        REQUIRE(!fault_cleanup_pending_locked(&e) && e.parked_mgr.is_parked(0) == !suspect);
        // The waiting one goes on in this very step: it attaches, or starts cold if its leader read suspect pages, too.
        REQUIRE(resolve_inflight_holds_locked(&e, {2, 3, 4}) && !held.inflight_hold.active());
        REQUIRE(e.tp4_runtime.pool.slots_share_pages(2, 3) == !suspect);
    }
}

// P1: parked tokens after a consuming adoption: the adopted slot leaves and links to it stop
// discounting.
static void test_budget_without_adopted_donor() {
    ParkedSlotPrefixManager m;
    REQUIRE(m.park_slot(1, std::vector<int32_t>(10000, 1), {{0, 10000}}));
    ParkedSlotPrefixManager::ShareLink link{1, m.parked_serial(1), 8192};
    REQUIRE(m.park_slot(2, std::vector<int32_t>(12000, 1), {{0, 12000}}, false, link));
    REQUIRE(m.total_parked_kv_tokens() == 10000u + 12000u - 8192u);
    REQUIRE(m.total_parked_kv_tokens_without(1) == 12000u);       // child pays its full prefix
    REQUIRE(m.total_parked_kv_tokens_without(2) == 10000u);
    REQUIRE(m.total_parked_kv_tokens_without(-1) == m.total_parked_kv_tokens());
}

// P2: after abandoning a resume plan the restored checkpoint match is shared when possible.
static void test_share_plan_recomputed_after_abandon() {
    REQUIRE(!pr::share_plan_wanted(true, true, false, true, true, true));   // resume chosen
    REQUIRE(pr::share_plan_wanted(false, true, false, true, true, true));   // resume abandoned
    REQUIRE(!pr::share_plan_wanted(false, true, true, true, true, true));   // vision
    REQUIRE(!pr::share_plan_wanted(false, true, false, false, true, true)); // disabled
    REQUIRE(!pr::share_plan_wanted(false, true, false, true, false, true)); // resident snapshot
    REQUIRE(!pr::share_plan_wanted(false, false, false, true, true, true)); // no match
}

// P2: lineage-aware LRU. A share chain is as recent as its newest member; the least recent
// lineage goes first, inside it the oldest member.
static void test_lineage_lru_and_cap() {
    ParkedSlotPrefixManager m;
    auto park = [&](int slot, int donor) {
        ParkedSlotPrefixManager::ShareLink l{};
        if (donor >= 0) l = {donor, m.parked_serial(donor), 4096};
        REQUIRE(m.park_slot(slot, std::vector<int32_t>(5000, slot), {{0, 5000}}, false, l));
    };
    park(10, -1);            // conversation X: 10 <- 11 <- 12 (chain), oldest root
    park(20, -1);            // conversation Y: single slot, parked after X's root
    park(11, 10);
    park(12, 11);
    REQUIRE(m.lineage(12) == (std::vector<int32_t>{10, 11, 12}));
    REQUIRE(m.lineage(20) == (std::vector<int32_t>{20}));
    // Plain LRU would take 10 (X's root, oldest tick) although X is the most recent lineage.
    REQUIRE(m.select_lru_evict_slot() == 20);
    REQUIRE(m.select_lru_evict_slot(20) == 10);   // then X, root first
    m.touch(20);                                  // Y becomes the most recent lineage
    REQUIRE(m.select_lru_evict_slot() == 10);
    // Lineage cap: at most 2 members of X stay; the oldest goes, never the just-parked slot.
    REQUIRE(m.lineage_cap_victims(12, 2) == (std::vector<int32_t>{10}));
    REQUIRE(m.lineage_cap_victims(12, 3).empty());
    REQUIRE(m.lineage_cap_victims(12, 0).empty());
    m.touch(10);                                  // the just-parked slot itself is never a victim
    REQUIRE(m.lineage_cap_victims(10, 1) == (std::vector<int32_t>{11, 12}));
    // Evicting a member breaks the chain into lineages that follow the live links.
    REQUIRE(m.evict_slot(11));
    REQUIRE(m.lineage(12) == (std::vector<int32_t>{12}));
    REQUIRE(m.lineage(10) == (std::vector<int32_t>{10}));
}

struct FakeSnap {
    std::vector<uint16_t> win_ring_bf16, taps_bf16, last_hidden_bf16, dspark_win_kv_bf16;
    std::vector<float> carry_ckv, carry_cscore;
};

// P2: host snapshot budget.
static void test_snapshot_budget() {
    unsetenv("DS41_PREFIX_CHAIN_MAX");
    unsetenv("DS41_PREFIX_CKPT_HOST_MIB");
    REQUIRE(ds41::prefix_limits::chain_max_from_env() == 4);
    REQUIRE(ds41::prefix_limits::ckpt_host_budget_from_env() == (256ull << 20));
    setenv("DS41_PREFIX_CHAIN_MAX", "0", 1);
    REQUIRE(ds41::prefix_limits::chain_max_from_env() == 0);
    setenv("DS41_PREFIX_CKPT_HOST_MIB", "1", 1);
    REQUIRE(ds41::prefix_limits::ckpt_host_budget_from_env() == (16ull << 20));
    unsetenv("DS41_PREFIX_CHAIN_MAX");
    unsetenv("DS41_PREFIX_CKPT_HOST_MIB");
    // A real snapshot: 40 x 128 x 512 BF16 rings + carries + 3 taps + last hidden + 1 DSpark layer.
    FakeSnap f;
    f.win_ring_bf16.resize(static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim);
    f.carry_ckv.resize(3 * kHeadDim);
    f.carry_cscore.resize(3 * kHeadDim);
    f.taps_bf16.resize(3u * kHiddenSize);
    f.last_hidden_bf16.resize(kHiddenSize);
    f.dspark_win_kv_bf16.resize(static_cast<size_t>(kSwaWindow) * kHeadDim);
    const uint64_t b = ds41::prefix_limits::snapshot_host_bytes(f);
    REQUIRE(b >= 5242880u && b < 6000000u);
    std::printf("  checkpoint snapshot: %.2f MB host per rank\n", static_cast<double>(b) / 1e6);
    ds41::prefix_limits::release_snapshot_buffers(f);
    REQUIRE(ds41::prefix_limits::snapshot_host_bytes(f) == 0u);
    // Eviction loop: evicts LRU until under budget, never the kept slot, stops without victims.
    ParkedSlotPrefixManager m;
    std::map<int, uint64_t> bytes;
    for (int sl = 0; sl < 8; ++sl) {
        REQUIRE(m.park_slot(sl, std::vector<int32_t>(1000, sl), {{0, 1000}}));
        bytes[sl] = b;
    }
    auto total = [&]() { uint64_t t = 0; for (auto& kv : bytes) t += kv.second; return t; };
    const uint64_t budget = 3 * b + 1;
    std::vector<int32_t> evicted;
    REQUIRE(ds41::prefix_limits::evict_while(
        [&]() { return total() > budget; },
        [&](int32_t keep) { return m.select_lru_evict_slot(keep); },
        [&](int32_t v) { evicted.push_back(v); bytes.erase(v); return m.evict_slot(v); },
        7));
    REQUIRE(evicted == (std::vector<int32_t>{0, 1, 2, 3, 4}));
    REQUIRE(total() <= budget && m.is_parked(7));
    // Only the kept slot left and still over: the loop ends without evicting it.
    std::vector<int32_t> none;
    REQUIRE(ds41::prefix_limits::evict_while([&]() { return true; },
        [&](int32_t keep) { return m.parked_count() == 1u ? -1 : m.select_lru_evict_slot(keep); },
        [&](int32_t v) { none.push_back(v); return m.evict_slot(v); }, 7));
    REQUIRE(m.is_parked(7));
}

static void test_startup_tag_park_vote() {
    REQUIRE(pr::startup_proto_tag(0, false, true) != 0ULL);  // consuming adoption votes too
    REQUIRE(pr::startup_proto_tag(2, true, true) != pr::startup_proto_tag(2, true, false));
    REQUIRE(pr::startup_proto_tag(0, false, false) == 0ULL);  // PARK=0: digest unchanged
}

int main() {
    test_protocol_helpers();
    test_share_keeps_donor_parked();
    test_cow_fixes_truncate_into_shared_page();
    test_clone_is_isolated();
    test_fuzz_shared_pages();
    test_consuming_adopt_refused_below_share_horizon();
    test_slots_that_share_a_page();
    test_fault_beside_a_running_sibling();
    test_fault_before_a_held_request_attaches();
    test_fault_ends_at_once_without_end_early();
    test_budget_without_adopted_donor();
    test_share_plan_recomputed_after_abandon();
    test_lineage_lru_and_cap();
    test_snapshot_budget();
    test_startup_tag_park_vote();
    std::printf("test_prefix_share_host: OK\n");
    return 0;
}
