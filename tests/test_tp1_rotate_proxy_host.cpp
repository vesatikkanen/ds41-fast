// ============================================================================
// tests/test_tp1_rotate_proxy_host.cpp: DS41_TP1_ROTATE_SLOTS in the real drive thread, over a simulated drive
//   1. Random requests with read-ahead, copies by a "GPU" that starts while the drive still reads: every pointer leads to
//      the right bytes at every moment the engine reads it, and the same experts are resident as without rotation
//   2. A copy that never arrived stops the server before anybody can read a wrong byte
//   3. A read that fails, in its first part or behind it, leaves no pointer to a wrong byte. Who was to move stays
//   4. A request that takes over a block which is still being read ahead
//   5. An expert whose own copy is still open keeps its slot
//   6. Prompts read into positions of the same ring. Between prompts these get other memory, and never while a prompt has them
//   7. Lent slots (DS41_TP2_WS_LOAN) come and go, and what they held goes to slots that the GPU may write
//   8. Copies that nobody ever reports stop the server at the next miss, and it says so
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp2_prefill_stream.hpp"
#include "tp2_sim_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <random>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tp2_sim;

constexpr uint32_t kFirst = SimPool::kLayer, kLayers = 3u, kWritable = 2u;
// How long the drive thread waits for the copies of the last request. They are made by a CPU thread here: on a machine that
// swaps they once took longer than 2 s.
constexpr uint32_t kCopiesWithinMs = 30000u;

enum class Refuses { None, Misses, Prompts }; // the ring that does not take the memory of the slots

using List = std::vector<std::pair<const void*, size_t>>; // buffers, by address and size
List named(const std::vector<RegisteredBufDesc>& bufs) {
    List out;
    for (const RegisteredBufDesc& b : bufs) out.push_back({b.base, b.bytes});
    return out;
}

// The simulated rings complete in submission order. A write owns its range until the completion,
// even though the simulator already filled it. W13 may be read beside a write to W2.
struct Owners {
    struct Range {
        uintptr_t lo, hi;
        Range(const void* p, size_t n) : lo(reinterpret_cast<uintptr_t>(p)), hi(lo + n) {}
        bool overlaps(Range r) const { return lo < r.hi && r.lo < hi; }
    };
    std::mutex mu;
    std::deque<Range> pending[2];
    std::vector<Range> gpu;
    bool readable(Range r) const {
        for (const auto& queue : pending) for (Range w : queue) if (w.overlaps(r)) return false;
        return true;
    }
    bool writable(Range r) const {
        for (Range g : gpu) if (g.overlaps(r)) return false;
        return readable(r);
    }
    void submit(int ring, const UringReadSqe* s, uint32_t n) {
        std::lock_guard<std::mutex> lk(mu);
        for (uint32_t i = 0; i < n; ++i) {
            Range w(s[i].dst, s[i].is_pad ? 0u : s[i].len);
            CHECK(writable(w));
            pending[ring].push_back(w);
        }
    }
    void complete(int ring, size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        CHECK(n <= pending[ring].size());
        while (n--) pending[ring].pop_front();
    }
};

// A drive whose completions somebody can hold back. The bytes are there, but nobody knows it yet.
struct LateDrive final : INvmeUringBackend {
    std::unique_ptr<INvmeUringBackend> to;
    Owners* owners = nullptr;
    int ring = 0;
    std::atomic<bool>&                 hold;
    std::atomic<uint64_t>*             written; // bytes that are in their slots, optional
    std::atomic<uint32_t>*             waits;   // somebody waits for a completion that is held back, optional
    size_t                             most = 1024u; // it refuses a longer list of buffers, as io_uring does without enough memory
    std::function<bool(const void*)>   never;        // the drive must not write there, optional
    std::function<void()>              before_poll;
    std::vector<List>*                 tried = nullptr; // every list that it was asked to take, optional
    LateDrive(std::unique_ptr<INvmeUringBackend> d, std::atomic<bool>& h, std::atomic<uint64_t>* w = nullptr, std::atomic<uint32_t>* n = nullptr)
        : to(std::move(d)), hold(h), written(w), waits(n) {}
    bool init(const UringBackendConfig& c, const std::vector<RegisteredBufDesc>& b, int fd) override {
        if (tried != nullptr) tried->push_back(named(b));
        return b.size() <= most && to->init(c, b, fd);
    }
    void close_ring() noexcept override { to->close_ring(); }
    bool is_open() const noexcept override { return to->is_open(); }
    bool has_registered_files() const noexcept override { return to->has_registered_files(); }
    uint32_t ring_entries() const noexcept override { return to->ring_entries(); }
    bool submit_sqes(const UringReadSqe* s, uint32_t n, NvmeFaultCode& f) override {
        for (uint32_t i = 0u; never && i < n; ++i) CHECK(s[i].is_pad || !never(s[i].dst));
        if (owners) owners->submit(ring, s, n);
        const bool ok = to->submit_sqes(s, n, f);
        for (uint32_t i = 0u; written != nullptr && ok && i < n; ++i) *written += s[i].is_pad ? 0u : s[i].len;
        return ok;
    }
    bool wait_cqes(uint32_t n, bool spin, std::vector<UringCqe>& out, NvmeFaultCode& f) override {
        if (before_poll) before_poll();
        if (hold && waits != nullptr) ++*waits;
        while (hold) std::this_thread::yield();
        const bool ok = to->wait_cqes(n, spin, out, f);
        if (owners) owners->complete(ring, out.size());
        return ok;
    }
    bool poll_cqes(uint32_t n, std::vector<UringCqe>& out, NvmeFaultCode& f) override {
        if (before_poll) before_poll();
        out.clear();
        f = NvmeFaultCode::None;
        const bool ok = hold || to->poll_cqes(n, out, f);
        if (owners && !out.empty()) owners->complete(ring, out.size());
        return ok;
    }
    void cancel_all_inflight() noexcept override { to->cancel_all_inflight(); }
};

struct Rank {
    mutable Owners owners;
    bool keep;
    std::atomic<bool>                  hold{false}; // the completions of the drive
    std::atomic<bool>                  hold_w2{false};
    std::atomic<uint64_t>              written{0u}; // by the drive, whether somebody knows it or not
    std::atomic<uint32_t>              waits{0u};   // for a completion that is held back
    std::vector<List>                  tried[2]; // the lists of buffers of the ring for misses and of the one for prompts
    SimPool                            pool;
    uint64_t                           bytes, w13;
    std::unique_ptr<Tp2SplitSlotTable> table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir                  cache;
    Tp2DoorbellAbi                     db{};
    Tp2NvmeProxy                       proxy;
    uint32_t                           gen    = 0u;
    int                                forget = -1; // this many copies of resident experts from now, one does not happen
    bool                               forgot = false;
    bool                               unreported = false; // the copies of the next request end, but nobody says so
    bool                               may_stop = false;   // the test expects a stop, no need to print why (nor with `forgot`)
    uint32_t                           copies_within_ms;
    uint32_t                           into_cells = 0u; // copies
    std::vector<Tp2PromotionRecord>    parked;
    std::vector<Tp2PromotionRecord>    moved;     // of the last request: the experts that were copied while the drive read
    std::thread                        behind; // copies that end while the next request is there already
    Tp2HostNumaSlab                    lent;
    std::vector<uint8_t*>              lent_at;

    SimPool::Options options(uint32_t writable, uint32_t ring, uint32_t overflow, Refuses refuses) {
        SimPool::Options o{};
        o.num_layers    = kLayers;
        o.layout        = kLayoutW1;
        o.num_blobs     = 0u; // unique generated bytes per layer, expert, and offset
        o.staging_slots = ring;
        o.cap           = overflow > SimPool::kCap ? ring + overflow : SimPool::kCap;
        o.probation     = true;
        o.compact_file  = true;
        o.writable      = writable;
        o.defer_ring    = writable > 0u;
        o.overflow_slots = overflow;
        o.overflow_banks = 2u;
        o.wrap_drive    = [this, refuses](std::unique_ptr<INvmeUringBackend> d) {
            auto drive   = std::make_unique<LateDrive>(std::move(d), hold, &written, &waits);
            if (keep) drive->owners = &owners;
            drive->tried = &tried[0];
            drive->before_poll = [this] {
                if (hold_w2 && db.load_w13_done_seq_acquire() > db.load_done_seq_acquire()) {
                    while (hold_w2) std::this_thread::yield();
                }
            };
            if (refuses == Refuses::Misses) drive->most = pool.bufs_without;
            drive->never = [this](const void* at) { return !pool.cells.may_swap() && in_slots(at); };
            return drive;
        };
        return o;
    }
    // The ring for prompts, over the same file. Each buffer has another number there than in the ring for misses.
    std::atomic<bool>     prompt_hold{false};
    std::atomic<uint64_t> prompt_asked{0u}; // bytes that it was asked for, they are in the slots by then
    Tp2NvmeUringEngine    prompt_engine;
    void open_rings(Refuses refuses) {
        Tp2NvmeEngineConfig c{};
        c.enable_apst_keepalive  = false;
        c.read_ahead_chunk_bytes = kStreamChunkBytes;
        c.read_ahead_chunks      = kStreamWindowBytes / kStreamChunkBytes;
        c.read_ahead_budget      = false;
        std::vector<RegisteredBufDesc> pf_bufs = pool.prompt_own;
        const size_t pf_without = pf_bufs.size();
        const auto res = open_rings_with_cells(
            pool.cells,
            pool.bufs,
            pool.bufs_without,
            pf_bufs,
            pool.prompt_memory,
            [&] { return pool.open_decode_engine(); },
            [&] {
                pool.engine.shutdown();
                return !pool.engine.buffers_quarantined();
            },
            [&] {
                auto drive = std::make_unique<LateDrive>(std::make_unique<SimUringBackend>([this](uint64_t off, void* dst, uint32_t len) {
                    const bool ok = pool.file.read(off, dst, len);
                    prompt_asked += len;
                    return ok;
                }), prompt_hold);
                if (keep) drive->owners = &owners;
                drive->ring = 1;
                drive->tried = &tried[1];
                if (refuses == Refuses::Prompts) drive->most = pf_without;
                drive->never = [this](const void* at) { return !pool.cells.may_swap() && in_slots(at); };
                return prompt_engine.init(c, std::move(drive), pf_bufs, sa::kModeAPadBufIdx + SimPool::kPromptShift, pool.pad.data());
            },
            [&] {
                prompt_engine.shutdown();
                return !prompt_engine.buffers_quarantined();
            });
        CHECK(res == RingPairResult::Ok);
    }
    // The memory that the resident slots have at the start.
    bool in_slots(const void* at) const {
        const uint8_t* const p = static_cast<const uint8_t*>(at);
        const auto in = [p](const Tp2HostNumaSlab& s) { return s.bytes_ptr() != nullptr && p >= s.bytes_ptr() && p < s.bytes_ptr() + s.requested_bytes(); };
        return in(pool.writable) || in(pool.scrap);
    }
    explicit Rank(uint32_t writable, uint32_t ring = 4u, uint32_t loan = 0u, uint64_t behind_bytes = 0u, uint32_t overflow = 0u, Refuses refuses = Refuses::None,
                  bool retain = false, bool whole = false, uint32_t within_ms = kCopiesWithinMs)
        : keep(retain), pool(true, options(writable, ring, overflow, refuses)), copies_within_ms(within_ms) {
        if (writable > 0u) {
            open_rings(refuses); // before the first experts are read, as the engine does
            CHECK(pool.cells.may_swap() == (refuses == Refuses::None));
            CHECK(pool.bufs.size() == pool.bufs_without + (refuses == Refuses::None ? 2u : 0u));
            // Which lists each of the two rings was asked to take: all of it once, and after a refusal only its own.
            // If the prompt ring refuses the extra buffers after decode accepted them, decode MUST reopen with its own list too.
            const List own    = named({pool.bufs.begin(), pool.bufs.begin() + static_cast<std::ptrdiff_t>(pool.bufs_without)}), prompts = named(pool.prompt_own);
            const auto behind = [](List l, std::initializer_list<const Tp2HostNumaSlab*> slabs) {
                for (const Tp2HostNumaSlab* s : slabs) l.push_back({s->bytes_ptr(), s->requested_bytes()});
                return l;
            };
            const List all  = behind(own, {&pool.writable, &pool.scrap}), with = behind(prompts, {&pool.writable, &pool.scrap, &pool.probation});
            CHECK(tried[0] == (refuses == Refuses::None ? std::vector<List>{all} : std::vector<List>{all, own}));
            CHECK(tried[1] == (refuses == Refuses::None ? std::vector<List>{with} : refuses == Refuses::Prompts ? std::vector<List>{with, prompts} : std::vector<List>{prompts}));
        }
        CHECK(pool.cells.may_swap() == (writable == 0u || refuses == Refuses::None));
        bytes = pool.file.form().slot_bytes;
        w13   = pool.file.form().w13_block_bytes;
        CHECK(bytes == 18100224u && w13 == kLayoutW1.off_w2 && pool.file.form().compact);
        if (loan > 0u) {
            CHECK(lent.alloc(kLayers * loan * bytes, true));
            for (uint32_t i = 0u; i < kLayers * loan; ++i) lent_at.push_back(lent.bytes_ptr() + i * bytes);
            pool.backing.loan_begin = pool.caps();
            for (uint32_t l = 0u; l < kLayers; ++l) {
                pool.backing.loan_count[kFirst + l] = loan;
                pool.backing.loan_slots[kFirst + l] = lent_at.data() + l * loan;
            }
        }
        if (const DriveCells* const c = pool.backing.cells) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) for (uint32_t s = 0u; s < c->slots(); ++s) cells.insert(c->home(l, s).ptr);
            for (uint32_t i = 0u; i < c->misses(); ++i) cells.insert(c->ring(DriveCells::Ring::Miss, i).ptr);
            for (uint32_t i = 0u; i < c->ahead(); ++i) cells.insert(c->ring(DriveCells::Ring::Ahead, i).ptr);
        }
        uint64_t    digest = 0u;
        std::string err;
        CHECK(sa::preload_mode_a_residency_from_expb(make_full_index(kLayoutW1, true, pool.file.data_offset), pool.caps(), 4096u, pool.engine, pool.backing,
                                                     *table, cache, digest,
                                                     [this](uint8_t* dst, const uint8_t* src, size_t n) {
                                                         CHECK(!is_cell(dst) || !pool.cells.may_swap()); // read in place
                                                         return host_copy(dst, src, n);
                                                     }, &err));
        db.reset();
        Tp2NvmeProxyConfig cfg{};
        cfg.pin_cpu            = -1;
        cfg.promo_wait_ms      = copies_within_ms;
        cfg.lookahead_max      = 6u;
        cfg.history_max        = 0u;
        cfg.keep_guesses       = keep;
        cfg.lookahead_whole    = whole;
        cfg.lookahead_tail     = keep && behind_bytes != 0u;
        cfg.movers_behind_bytes = behind_bytes;
        CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get(), nullptr));
        CHECK(proxy.lookahead_enabled() && proxy.residents_in_place());
        CHECK(proxy.start());
    }

    // Memory that the drive writes. The GPU must never write it. Slots change hands, but the set of cells stays.
    std::set<const uint8_t*> cells;
    bool is_cell(const uint8_t* ref) const { return cells.count(slot_ref_address(ref)) != 0u; }
    bool right(const uint8_t* ref, uint32_t layer, uint16_t eid, uint64_t n) const {
        if (!ref || !slot_ref_is_compact(ref) || n == 0u || n > bytes || (n % 8u) != 0u) return false;
        const uint8_t* const p    = slot_ref_address(ref);
        std::unique_lock<std::mutex> lk(owners.mu, std::defer_lock);
        if (keep) {
            lk.lock();
            if (!owners.readable({p, n})) return false;
        }
        const uint64_t       base = (uint64_t{layer} * kNumExperts + eid) * (kLayoutW1.stride_bytes / 8u);
        uint64_t             diff = 0ULL;
        for (uint64_t i = 0u; i < n / 8u; ++i) {
            uint64_t got = 0ULL;
            std::memcpy(&got, p + i * 8u, sizeof(got));
            diff |= got ^ SimFile::word(base + i);
        }
        return diff == 0ULL;
    }
    // Whatever the tables name holds the right bytes. `all`: every resident has a pointer, too.
    void check_layer(uint32_t layer, bool all) const {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const uint8_t* const p = table->load_hot_ptr_acquire(layer, static_cast<uint16_t>(e));
            if (all) CHECK((p != nullptr) == cache.is_expert_resident(layer, static_cast<uint16_t>(e)));
            if (p != nullptr) CHECK(right(p, layer, static_cast<uint16_t>(e), bytes));
        }
    }
    static bool is_mover(const Tp2PromotionRecord& pr) { return pr.staging_slot == kTp2PromotionOfResident; }
    // As on the GPU: the bytes first, and the pointer only when the whole request has arrived.
    void copy_bytes(const Tp2PromotionRecord& pr) {
        CHECK(right(pr.src_staging_ptr, pr.layer, pr.expert_id, bytes));
        // The GPU may write a cell only if the drive never does.
        if (is_cell(pr.dst_resident_ptr)) { CHECK(!pool.backing.cells->may_swap() && !is_mover(pr)); ++into_cells; }
        std::memcpy(slot_ref_address(pr.dst_resident_ptr), slot_ref_address(pr.src_staging_ptr), bytes);
    }
    void publish(const Tp2PromotionRecord& pr) {
        CHECK(right(pr.dst_resident_ptr, pr.layer, pr.expert_id, bytes));
        table->publish_hot(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
    }
    void copy(const Tp2PromotionRecord& pr) {
        copy_bytes(pr);
        publish(pr);
    }
    bool forgets(const Tp2PromotionRecord& pr) {
        if (!is_mover(pr) || forget < 0 || forget-- != 0) return false;
        return forgot = true;
    }

    // After a request that has failed: whoever was to move is where it was, and no expert of the request got a slot.
    void check_failed(uint32_t layer, const std::vector<uint16_t>& eids, const std::vector<const uint8_t*>& before) const {
        for (const Tp2PromotionRecord& pr : moved) {
            const uint8_t* const at = table->load_hot_ptr_acquire(pr.layer, pr.expert_id);
            const int32_t      slot = cache.ram_slot_of(pr.layer, pr.expert_id);
            CHECK(pr.layer == layer && at == pr.src_staging_ptr && is_cell(at) && right(at, layer, pr.expert_id, bytes));
            CHECK(slot >= 0 && slot < static_cast<int32_t>(kWritable) && table->hot_slot_ids[layer][pr.expert_id] == slot);
            CHECK(pool.backing.resident_slot_ptr(layer, static_cast<uint32_t>(slot)) == at);
            if (pr.victim_eid < 0) continue; // its slot has other bytes now
            const uint16_t victim = static_cast<uint16_t>(pr.victim_eid);
            CHECK(!cache.is_expert_resident(layer, victim) && table->load_hot_ptr_acquire(layer, victim) == nullptr);
        }
        for (size_t i = 0u; i < eids.size(); ++i) {
            CHECK(table->load_hot_ptr_acquire(layer, eids[i]) == before[i] && table->load_cold_staging_ptr_acquire(layer, eids[i]) == nullptr);
            CHECK(cache.is_expert_resident(layer, eids[i]) == (before[i] != nullptr));
        }
    }

    // The pointers go before the fault is set. True if it follows.
    bool took_back(uint64_t seq) const {
        while (db.load_done_seq_acquire() < seq) std::this_thread::yield();
        return db.load_fault_acquire() != kTp2FaultNone;
    }

    void catch_up() {
        if (behind.joinable()) behind.join();
    }

    // Of the waits of the drive thread only the one for the copies has a limit of its own, all others belong to the reads.
    const char* why() const {
        if (pool.engine.is_faulted()) return "a read failed";
        return proxy.fault_code() == NvmeFaultCode::Timeout ? "it waited too long for the copies of the last request"
                                                            : "it refused, no wait ran out";
    }
    bool stopped(const char* where) {
        if (may_stop || forgot) return false;
        char numbers[1024];
        proxy.fault_report(0u, /*inspect=*/true, numbers, sizeof(numbers));
        std::fprintf(stderr, "the server stopped %s: %s (%s, limit for copies %u ms). %s\n", where, why(),
                     fault_code_name(proxy.fault_code()), copies_within_ms, numbers);
        return false;
    }

    // One request as the GPU makes it. False = the server has stopped, and unless that was expected it has printed why. Nothing it
    // read until then was wrong.
    // `late_us` >= 0: it still computes and copies when this returns. `flags`: more of them.
    bool serve(uint32_t layer, const std::vector<uint16_t>& eids, bool early, int late_us = -1, uint32_t flags = 0u) {
        uint64_t seq  = 0u;
        uint32_t cold = 0u;
        moved.clear();
        if (!proxy.submit_layer_ring_slot(layer, eids.data(), eids.size(), ++gen,
                                          DOORBELL_FLAG_ROLE_MAJOR_SPLIT | flags | (early ? DOORBELL_FLAG_EARLY_PROMOTE : 0u), &seq, &cold)) {
            catch_up();
            return stopped("before the request");
        }
        const auto reads = [&](uint64_t n) {
            std::set<const uint8_t*> unique;
            for (uint16_t e : eids) {
                const uint8_t* const cold_at = table->load_cold_staging_ptr_acquire(layer, e);
                const uint8_t* const p       = cold_at != nullptr ? cold_at : table->load_hot_ptr_acquire(layer, e);
                // A request that fails behind its first part takes its pointers back, and the kernels skip an expert without one.
                if (p == nullptr) CHECK(db.load_fault_acquire() != kTp2FaultNone || took_back(seq));
                else {
                    if (keep && cold_at) {
                        std::lock_guard<std::mutex> lk(owners.mu);
                        CHECK(unique.insert(slot_ref_address(p)).second);
                        owners.gpu.emplace_back(slot_ref_address(p), n);
                    }
                    CHECK(right(p, layer, e, cold_at != nullptr ? n : bytes));
                }
            }
        };
        bool copied = false;
        if (cold > 0u) {
            // While the drive reads: the experts that only change their slot, unless the proxy leaves them for later.
            while (early && db.load_done_seq_acquire() < seq && abi_host_load_acquire_u64(&db.early_promo_seq) != seq) std::this_thread::yield();
            if (early && abi_host_load_acquire_u64(&db.early_promo_seq) == seq && db.out_movers_behind == 0u) {
                for (uint32_t i = 0u; i < db.out_num_promotions; ++i) {
                    if (!is_mover(db.out_promotions[i]) || forgets(db.out_promotions[i])) continue;
                    copy_bytes(db.out_promotions[i]);
                    moved.push_back(db.out_promotions[i]);
                }
                copied = true;
            }
            while (db.load_w13_done_seq_acquire() < seq) std::this_thread::yield();
            if (db.load_fault_acquire() == kTp2FaultNone) reads(w13);
        }
        while (db.load_done_seq_acquire() < seq) std::this_thread::yield();
        catch_up(); // a request with a miss is served only behind the copies of the last one, another one may be earlier
        if (db.load_fault_acquire() != kTp2FaultNone) return stopped("in the request");
        reads(bytes);
        if (cold == 0u) return true;
        std::vector<std::pair<uint16_t, const uint8_t*>> in_use; // the kernels keep the pointers they have
        for (uint16_t e : eids) {
            if (const uint8_t* const p = table->load_cold_staging_ptr_acquire(layer, e)) in_use.emplace_back(e, p);
        }
        auto finish = [this, layer, seq, copied, late_us, in_use, moved = moved] {
            if (late_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(late_us));
            for (const auto& [e, p] : in_use) CHECK(right(p, layer, e, bytes));
            CHECK(db.out_promo_seq == seq);
            for (uint32_t i = 0u; i < db.out_num_promotions; ++i) {
                CHECK(db.out_promotions[i].layer == layer);
                if (db.out_promotions[i].staging_slot == kTp2ParkedResident) {
                    parked.push_back(db.out_promotions[i]);
                    abi_host_store_release_u64(&db.idle_pending, parked.size());
                    continue;
                }
                if (is_mover(db.out_promotions[i]) && (copied || forgets(db.out_promotions[i]))) continue;
                copy(db.out_promotions[i]);
            }
            for (const Tp2PromotionRecord& pr : moved) publish(pr);
            std::unique_lock<std::mutex> lk(owners.mu, std::defer_lock);
            if (keep) {
                lk.lock();
                owners.gpu.clear();
            }
            if (!std::exchange(unreported, false)) proxy.release_layer_staging(layer, seq);
        };
        if (late_us < 0) finish();
        else behind = std::thread(std::move(finish));
        return true;
    }
    std::set<uint16_t> residents(uint32_t layer) const {
        std::set<uint16_t> r;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (cache.is_expert_resident(layer, static_cast<uint16_t>(e))) r.insert(static_cast<uint16_t>(e));
        }
        return r;
    }
    bool in_overflow(const uint8_t* ref) const {
        const uint8_t* const p = slot_ref_address(ref);
        return p >= pool.overflow.bytes_ptr() && p < pool.overflow.bytes_ptr() + pool.overflow.requested_bytes();
    }
    void stop() {
        catch_up();
        proxy.wait_idle();
        proxy.stop();
    }
};

// Experts 20 and 31 used to be byte-identical (11 repeating blobs). Substitute 20's pointer for 31
// leaving the slot id alone, and check layout/layer/offset uniqueness.
void test_stale_pointer() {
    Rank r(kWritable);
    CHECK(r.serve(kFirst, {20u, 31u}, true));
    r.proxy.wait_idle();
    const auto at = [&](uint16_t e) { return r.table->load_hot_ptr_acquire(kFirst, e); };
    const auto* good = at(31u);
    const int32_t slot = r.cache.ram_slot_of(kFirst, 31u);
    CHECK(slot >= 0 && good && at(20u) && at(20u) != good);
    r.table->publish_hot(kFirst, 31u, at(20u), slot);
    CHECK(!r.right(at(31u), kFirst, 31u, r.w13) && !r.right(at(31u), kFirst, 31u, r.bytes));
    r.table->publish_hot(kFirst, 31u, good, slot);
    CHECK(!r.right(at(31u), kFirst + 1u, 31u, r.bytes));
    uint8_t* const p = slot_ref_address(r.pool.backing.resident_slot_ptr(kFirst, static_cast<uint32_t>(slot)));
    for (uint64_t off : {r.w13 - 1u, r.w13, r.bytes - 1u}) {
        p[off] ^= 1u;
        CHECK(r.right(good, kFirst, 31u, r.w13) == (off >= r.w13));
        CHECK(!r.right(good, kFirst, 31u, r.bytes));
        p[off] ^= 1u;
    }
    std::swap_ranges(p, p + kPageBytes, p + kPageBytes);
    CHECK(!r.right(good, kFirst, 31u, r.w13));
    std::swap_ranges(p, p + kPageBytes, p + kPageBytes);
    CHECK(r.right(good, kFirst, 31u, r.bytes));
    CHECK(r.bytes == 18100224u && r.w13 == kLayoutW1.off_w2 && r.pool.file.form().compact);
    r.stop();
}

// Replay the same requests after the proxy with rotation has stopped. Then at most
// three threads run at once (the proxy, the copy or prompt thread, and the caller).
struct Expected {
    uint32_t layer;
    std::vector<uint16_t> request;
    bool early;
    std::set<uint16_t> residents;
};

void compare(Rank& off, const std::vector<Expected>& saved) {
    for (const auto& step : saved) {
        CHECK(off.serve(step.layer, step.request, step.early));
        CHECK(off.residents(step.layer) == step.residents);
    }
    off.stop();
}

struct Traffic {
    std::mt19937 rng;
    uint32_t     range;
    explicit Traffic(uint32_t seed, uint32_t range_) : rng(seed), range(range_) {}
    std::vector<uint16_t> next() {
        std::set<uint16_t> s;
        const uint32_t n = 1u + rng() % 3u;
        while (s.size() < n) s.insert(static_cast<uint16_t>(std::min(rng() % range, rng() % range)));
        return {s.begin(), s.end()};
    }
};

// `behind`: DS41_TP1_ROTATE_BEHIND_MIB in bytes. The first part of an expert has about 12 MiB here.
void test_same_as_without(uint32_t seed, uint32_t requests, uint32_t ring, uint64_t behind = 0u) {
    Rank    on(kWritable, ring, 0u, behind);
    std::vector<Expected> saved;
    Traffic t(seed, 9u);
    std::vector<uint16_t> now = t.next();
    for (uint32_t k = 0u; k < requests; ++k) {
        const uint32_t        layer = kFirst + k % kLayers, after = kFirst + (k + 1u) % kLayers;
        std::vector<uint16_t> next = t.next();
        if (t.rng() % 3u != 0u) { // one right and one wrong guess, while this layer is served
            const uint32_t guess[2] = {next[0], static_cast<uint32_t>(t.rng() % 9u)};
            on.proxy.publish_lookahead_hint(after, guess, 2u, on.db.load_req_seq_acquire() + 1u);
            if (t.rng() % 2u) std::this_thread::sleep_for(std::chrono::microseconds(t.rng() % 1500u));
        }
        const bool     early = t.rng() % 4u != 0u;
        const int      late  = t.rng() % 2u ? static_cast<int>(t.rng() % 2500u) : -1;
        const uint32_t flags = t.rng() % 2u ? DOORBELL_FLAG_RECORDS_TAKEN : 0u; // rotation has to ignore it
        CHECK(on.serve(layer, now, early, late, flags));
        saved.push_back({layer, now, early, on.residents(layer)});
        if (late < 0) on.check_layer(layer, true);
        if (k % 50u == 49u) {
            on.catch_up();
            on.proxy.wait_idle();
            CHECK(on.proxy.residents_in_place());
            for (uint32_t l = 0u; l < kLayers; ++l) on.check_layer(kFirst + l, true);
        }
        now = std::move(next);
    }
    on.stop();
    Rank off(0u, ring);
    compare(off, saved);
    const Tp2NvmeProxyStats a = on.proxy.stats(), b = off.proxy.stats();
    CHECK(a.total_cold_misses == b.total_cold_misses && a.fault_events == 0u && b.fault_events == 0u);
    CHECK(a.turned_in_place > 0u && a.turned_with_move > 0u && a.probation_hits > 0u && b.turned_in_place + b.turned_with_move == 0u);
    // Only what was read ahead leaves less than the bytes asked for. Without the setting nothing goes behind.
    CHECK(behind == 0u ? a.moved_behind == 0u : a.moved_behind > 0u && a.moved_behind < a.turned_with_move);
    std::printf("  ring %u: %u requests, %llu misses: %llu stayed in place, %llu moved another expert (%llu behind the read), %llu were read ahead\n", ring, requests,
                static_cast<unsigned long long>(a.total_cold_misses), static_cast<unsigned long long>(a.turned_in_place),
                static_cast<unsigned long long>(a.turned_with_move), static_cast<unsigned long long>(a.moved_behind),
                static_cast<unsigned long long>(a.probation_hits));
}

// More misses than places in the ring: the rest lies in the places of the two prompt banks, is used once and never gets a slot. The GPU
// often gives the request back late, and the next one needs the same places.
void test_overflow(uint32_t seed, uint32_t requests) {
    Rank         on(kWritable, 2u, 0u, 0u, 1u);
    std::vector<Expected> saved;
    std::mt19937 rng(seed);
    uint32_t     misses[5] = {}, stayed = 0u;
    for (uint32_t k = 0u; k < requests; ++k) {
        const uint32_t     layer = kFirst + k % kLayers;
        std::set<uint16_t> s;
        while (s.size() < 1u + k % 4u) s.insert(static_cast<uint16_t>(rng() % (rng() % 2u ? 9u : 300u)));
        const std::vector<uint16_t> eids(s.begin(), s.end());
        const int                   late = rng() % 2u ? static_cast<int>(rng() % 2500u) : -1;
        const std::set<uint16_t> before = on.residents(layer);
        const uint64_t           reads  = on.proxy.stats().total_cold_misses, kept = on.proxy.stats().turned_in_place;
        CHECK(on.serve(layer, eids, rng() % 4u != 0u, late));
        const uint64_t n = on.proxy.stats().total_cold_misses - reads;
        CHECK(n <= 4u);
        ++misses[n];
        stayed += n > 2u && on.proxy.stats().turned_in_place > kept ? 1u : 0u;
        const std::set<uint16_t> after = on.residents(layer);
        saved.push_back({layer, eids, true, after});
        uint32_t entered = 0u;
        for (const uint16_t e : after) entered += before.count(e) == 0u ? 1u : 0u;
        CHECK(entered <= 2u); // as many as the ring has
        if (late >= 0) continue;
        for (uint32_t e = 0u; e < kNumExperts; ++e) CHECK(!on.in_overflow(on.table->load_hot_ptr_acquire(layer, static_cast<uint16_t>(e))));
        on.check_layer(layer, true);
    }
    on.catch_up();
    on.proxy.wait_idle();
    CHECK(on.proxy.residents_in_place());
    for (uint32_t l = 0u; l < kLayers; ++l) on.check_layer(kFirst + l, true);
    on.stop();
    Rank off(0u, 2u, 0u, 0u, 1u);
    compare(off, saved);
    CHECK(on.proxy.stats().total_cold_misses == off.proxy.stats().total_cold_misses && on.proxy.stats().fault_events == 0u);
    CHECK(misses[3] > 20u && misses[4] > 20u && stayed > 20u && on.proxy.stats().turned_with_move > 20u);
    std::printf("  a ring of 2 and two banks of 1: %u requests with 2 misses, %u with 3, %u with 4, no expert of a bank got a slot\n", misses[2], misses[3], misses[4]);
}

// io_uring did not take the memory of the slots: they stay where they are, and every new expert is copied as without them.
void test_never_swaps(uint32_t seed, uint32_t requests, Refuses refuses) {
    Rank    on(kWritable, 3u, 0u, 0u, 0u, refuses);
    std::vector<Expected> saved;
    for (uint32_t l = 0u; l < kLayers; ++l) on.check_layer(kFirst + l, true); // as the start has loaded them
    Traffic t(seed, 9u);
    std::vector<const uint8_t*> homes;
    const DriveCells&           c = *on.pool.backing.cells;
    for (uint32_t l = 0u; l < kLayers; ++l) for (uint32_t s = 0u; s < kWritable; ++s) homes.push_back(c.home(kFirst + l, s).ptr);
    std::vector<uint16_t> now = t.next();
    for (uint32_t k = 0u; k < requests; ++k) {
        const uint32_t        layer = kFirst + k % kLayers, after = kFirst + (k + 1u) % kLayers;
        std::vector<uint16_t> next = t.next();
        if (t.rng() % 3u != 0u) {
            const uint32_t guess[2] = {next[0], static_cast<uint32_t>(t.rng() % 9u)};
            on.proxy.publish_lookahead_hint(after, guess, 2u, on.db.load_req_seq_acquire() + 1u);
            if (t.rng() % 2u) std::this_thread::sleep_for(std::chrono::microseconds(t.rng() % 1500u));
        }
        const int late = t.rng() % 2u ? static_cast<int>(t.rng() % 2500u) : -1;
        CHECK(on.serve(layer, now, t.rng() % 4u != 0u, late));
        saved.push_back({layer, now, true, on.residents(layer)});
        if (late < 0) on.check_layer(layer, true);
        now = std::move(next);
    }
    on.catch_up();
    on.proxy.wait_idle();
    CHECK(on.proxy.residents_in_place() && c.version() == 0u);
    for (uint32_t l = 0u, i = 0u; l < kLayers; ++l) for (uint32_t s = 0u; s < kWritable; ++s) CHECK(c.home(kFirst + l, s).ptr == homes[i++]);
    on.stop();
    Rank off(0u, 3u);
    compare(off, saved);
    const Tp2NvmeProxyStats a = on.proxy.stats();
    CHECK(a.turned_in_place + a.turned_with_move == 0u && a.fault_events == 0u && a.probation_hits > 0u && on.into_cells > 20u);
    CHECK(a.total_cold_misses == off.proxy.stats().total_cold_misses);
    std::printf("  memory that io_uring did not take: %u requests, no slot changed hands, %u experts copied into these slots\n", requests, on.into_cells);
}

// The two rings: the buffers of the slots come last, and only they may be left out.
void test_ring_without_the_slots() {
    std::vector<DriveCell> two;
    std::vector<uint8_t>   mem((kNumLayers + 1u) * 64u);
    append_cells(two, mem.data(), kNumLayers + 1u, 64u, 0u, 0u);
    for (int fails = 0; fails < 3; ++fails) {
        for (const size_t without : {size_t{3}, size_t{5}}) {
            DriveCells cells;
            CHECK(cells.init(1u, 1u, 0u, two) && cells.may_swap());
            std::vector<int>    bufs{0, 1, 2, 3, 4};
            std::vector<size_t> seen;
            const bool ok = open_ring_with_cells(cells, bufs, without, [&] { seen.push_back(bufs.size()); return static_cast<int>(seen.size()) > fails; });
            const bool again = fails > 0 && without < 5u;
            CHECK(ok == (fails == 0 || (fails == 1 && again)) && cells.may_swap() == !again);
            CHECK(seen == (again ? std::vector<size_t>{5u, without} : std::vector<size_t>{5u}) && bufs.size() == seen.back() && bufs.back() == static_cast<int>(bufs.size()) - 1);
        }
    }
    std::vector<int> bufs{0, 1};
    DriveCells       off; // without the setting
    CHECK(!open_ring_with_cells(off, bufs, 2u, [] { return false; }) && bufs.size() == 2u);

    // Finding 3: two-ring fallback, shared registration budget, reopen failures, and quarantine propagation.
    const auto make_cells = [&] {
        DriveCells c;
        CHECK(c.init(1u, 1u, 0u, two) && c.may_swap());
        return c;
    };
    {
        // Shared locked-buffer budget = 6: decode(all=5) succeeds, prompt(with=6) would total 11 > 6 and fails.
        // Without closing decode first, prompt(prompts=3) would STILL total 5 + 3 = 8 > 6 and fail!
        // Closing decode first drops active to 0, then decode(own=3) + prompt(prompts=3) = 6 fits cleanly.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11, 12}, extra{20, 21, 22};
        size_t active_d = 0u, active_p = 0u;
        std::vector<std::string> trace;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] {
                trace.push_back("open_d:" + std::to_string(d.size()));
                if (active_p + d.size() > 6u) return false;
                active_d = d.size();
                return true;
            },
            [&] {
                trace.push_back("close_d:" + std::to_string(active_d));
                active_d = 0u;
                return true;
            },
            [&] {
                trace.push_back("open_p:" + std::to_string(p.size()));
                if (active_d + p.size() > 6u) return false;
                active_p = p.size();
                return true;
            },
            [&] {
                trace.push_back("close_p:" + std::to_string(active_p));
                active_p = 0u;
                return true;
            });
        CHECK(res == RingPairResult::Ok && !cells.may_swap());
        CHECK(d == (std::vector<int>{0, 1, 2}) && p == (std::vector<int>{10, 11, 12}));
        CHECK(active_d == 3u && active_p == 3u);
        CHECK(trace == (std::vector<std::string>{"open_d:5", "open_p:6", "close_p:0", "close_d:5", "open_d:3", "open_p:3"}));
    }
    {
        // Decode has extra buffers while prompt has none (DS41_TP2_PREFILL_BANK_STAGING=0 with writable > 0):
        // prompt refusal under shared budget = 6 must still close & reopen decode without its extra buffers.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11, 12}, no_extra;
        size_t active_d = 0u, active_p = 0u;
        std::vector<std::string> trace;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, no_extra,
            [&] {
                trace.push_back("open_d:" + std::to_string(d.size()));
                if (active_p + d.size() > 6u) return false;
                active_d = d.size();
                return true;
            },
            [&] {
                trace.push_back("close_d:" + std::to_string(active_d));
                active_d = 0u;
                return true;
            },
            [&] {
                trace.push_back("open_p:" + std::to_string(p.size()));
                if (active_d + p.size() > 6u) return false;
                active_p = p.size();
                return true;
            },
            [&] {
                trace.push_back("close_p:" + std::to_string(active_p));
                active_p = 0u;
                return true;
            });
        CHECK(res == RingPairResult::Ok && !cells.may_swap());
        CHECK(d == (std::vector<int>{0, 1, 2}) && p == (std::vector<int>{10, 11, 12}));
        CHECK(active_d == 3u && active_p == 3u);
        CHECK(trace == (std::vector<std::string>{"open_d:5", "open_p:3", "close_p:0", "close_d:5", "open_d:3", "open_p:3"}));
    }
    {
        // Decode reopen fails after prompt refusal -> PrimaryReopenFailed, prompt not retried.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11}, extra{20};
        int d_opens = 0, p_opens = 0;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] { return ++d_opens == 1; },
            [&] { return true; },
            [&] { ++p_opens; return false; },
            [&] { return true; });
        CHECK(res == RingPairResult::PrimaryReopenFailed && d_opens == 2 && p_opens == 1 && !cells.may_swap());
    }
    {
        // Decode reopen succeeds, prompt retry fails -> decode is closed before returning SecondaryFailed.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11}, extra{20};
        int d_opens = 0, d_closes = 0, p_opens = 0;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] { ++d_opens; return true; },
            [&] { ++d_closes; return true; },
            [&] { ++p_opens; return false; },
            [&] { return true; });
        CHECK(res == RingPairResult::SecondaryFailed && d_opens == 2 && d_closes == 2 && p_opens == 2 && !cells.may_swap());
    }
    {
        // SecondaryFailed with no extra buffers must close decode and surface PrimaryQuarantined if that close fails.
        for (const bool clean_close : {true, false}) {
            DriveCells cells = make_cells();
            std::vector<int> d{0, 1, 2}, p{10, 11}, no_extra;
            int d_closes = 0;
            const auto res = open_rings_with_cells(
                cells, d, 3u, p, no_extra,
                [&] { return true; },
                [&] { ++d_closes; return clean_close; },
                [&] { return false; },
                [&] { return true; });
            CHECK(d_closes == 1);
            CHECK(res == (clean_close ? RingPairResult::SecondaryFailed : RingPairResult::PrimaryQuarantined));
        }
        // Retry SecondaryFailed must also surface PrimaryQuarantined if closing the reopened decode ring fails.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11}, extra{20};
        int d_closes = 0;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] { return true; },
            [&] { return ++d_closes == 1; },
            [&] { return false; },
            [&] { return true; });
        CHECK(d_closes == 2 && res == RingPairResult::PrimaryQuarantined);
    }
    {
        // Unclean decode close during fallback -> PrimaryQuarantined, neither ring reopened.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11}, extra{20};
        int d_opens = 0, p_opens = 0;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] { ++d_opens; return true; },
            [&] { return false; },
            [&] { ++p_opens; return false; },
            [&] { return true; });
        CHECK(res == RingPairResult::PrimaryQuarantined && d_opens == 1 && p_opens == 1);
    }
    {
        // Unclean prompt close during fallback -> SecondaryQuarantined, decode not reopened.
        DriveCells cells = make_cells();
        std::vector<int> d{0, 1, 2, 3, 4}, p{10, 11}, extra{20};
        int d_opens = 0, d_closes = 0;
        const auto res = open_rings_with_cells(
            cells, d, 3u, p, extra,
            [&] { ++d_opens; return true; },
            [&] { ++d_closes; return true; },
            [&] { return false; },
            [&] { return false; });
        CHECK(res == RingPairResult::SecondaryQuarantined && d_opens == 1 && d_closes == 0);
    }
    {
        // Tp2NvmeUringEngine preserves buffers_quarantined() across shutdown() and refuses init() once quarantined.
        struct QuarantiningBackend final : INvmeUringBackend {
            bool open_ = false, q_ = false;
            bool init(const UringBackendConfig&, const std::vector<RegisteredBufDesc>&, int) override { open_ = true; return true; }
            void close_ring() noexcept override { if (open_) { open_ = false; q_ = true; } }
            bool is_open() const noexcept override { return open_; }
            bool has_registered_files() const noexcept override { return false; }
            uint32_t ring_entries() const noexcept override { return 16u; }
            bool buffers_quarantined() const noexcept override { return q_; }
            bool submit_sqes(const UringReadSqe*, uint32_t, NvmeFaultCode&) override { return false; }
            bool wait_cqes(uint32_t, bool, std::vector<UringCqe>&, NvmeFaultCode&) override { return false; }
            bool poll_cqes(uint32_t, std::vector<UringCqe>&, NvmeFaultCode&) override { return false; }
            void cancel_all_inflight() noexcept override {}
        };
        Tp2HostNumaSlab pad;
        CHECK(pad.alloc(kPageBytes, true, true));
        Tp2NvmeEngineConfig cfg{};
        cfg.enable_apst_keepalive = false;
        Tp2NvmeUringEngine eng;
        const std::vector<RegisteredBufDesc> one = {{pad.data(), pad.requested_bytes()}};
        CHECK(eng.init(cfg, std::make_unique<QuarantiningBackend>(), one, 0u, pad.data()));
        eng.shutdown();
        CHECK(eng.buffers_quarantined());
        CHECK(!eng.init(cfg, std::make_unique<QuarantiningBackend>(), one, 0u, pad.data()));
        CHECK(eng.buffers_quarantined());
    }
}

// `audit`: the check at rest finds it at once. Otherwise the server runs on until the cell is needed again, for a miss or
// (`ahead`) for a guess.
void test_lost_copy(uint32_t rounds, bool audit, bool ahead) {
    uint32_t stopped = 0u, lost = 0u;
    uint64_t hits = 0u;
    for (uint32_t r = 0u; r < rounds; ++r) {
        Rank    on(kWritable);
        Traffic t(1000u + r, 12u);
        on.forget = static_cast<int>(t.rng() % 6u);
        bool                  ok  = true;
        std::vector<uint16_t> now = t.next();
        for (uint32_t k = 0u; k < 60u && ok; ++k) {
            std::vector<uint16_t> next = t.next();
            if (ahead) { // nearly every miss was read ahead, so the lost block lies where the next guesses go
                std::vector<uint32_t> guess(next.begin(), next.end());
                while (guess.size() < 6u) guess.push_back(20u + t.rng() % 300u);
                on.proxy.publish_lookahead_hint(kFirst + (k + 1u) % kLayers, guess.data(), 6u, on.db.load_req_seq_acquire() + 1u);
            }
            ok = on.serve(kFirst + k % kLayers, now, t.rng() % 2u != 0u);
            if (ahead) std::this_thread::sleep_for(std::chrono::milliseconds(8));
            now = std::move(next);
            if (ok && on.forgot && audit) {
                on.proxy.wait_idle();
                CHECK(!on.proxy.residents_in_place() && on.proxy.is_faulted());
                ok = false;
            }
        }
        lost += on.forgot ? 1u : 0u;
        stopped += ok ? 0u : 1u;
        CHECK(ok || (on.forgot && on.proxy.fault_code() != NvmeFaultCode::Timeout)); // the checks have found it, not a long wait
        for (uint32_t l = 0u; l < kLayers; ++l) on.check_layer(kFirst + l, false);
        on.stop();
        hits += on.proxy.stats().probation_hits;
    }
    CHECK(lost > 0u && stopped > 0u && (!audit || stopped == lost) && (!ahead || hits > 0u));
    std::printf("  a lost copy%s: %u of %u servers stopped, no wrong byte\n",
                audit ? ", check at rest" : ahead ? ", with read-ahead" : "", stopped, lost);
}

// The long limit of the other tests hides nothing: a request whose copies are never reported stops the server at the next miss.
void test_unreported_copies() {
    Rank on(kWritable, 4u, 0u, 0u, 0u, Refuses::None, false, false, 200u);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true));
    on.unreported = true;
    CHECK(on.serve(kFirst, {100u}, true) && !on.unreported);
    CHECK(on.serve(kFirst, {100u}, true)); // no miss: it needs nothing of the copies
    const std::set<uint16_t> before = on.residents(kFirst);
    const uint64_t           reads = on.written;
    on.may_stop = true;
    CHECK(!on.serve(kFirst, {200u}, true));
    CHECK(on.proxy.fault_code() == NvmeFaultCode::Timeout && !on.pool.engine.is_faulted());
    CHECK(std::strcmp(on.why(), "it waited too long for the copies of the last request") == 0);
    CHECK(on.written == reads && on.residents(kFirst) == before && !on.table->load_hot_ptr_acquire(kFirst, 200u));
    on.check_layer(kFirst, true);
    on.stop();
    std::printf("  copies that nobody reports: the server stopped at the next miss, nothing was read or moved\n");
}

// The same with a block that was read ahead: its position gets the cell of the expert whose copy is lost, and then the
// guesses come round to it.
void test_guess_after_lost_copy() {
    Rank on(kWritable);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true));
    on.proxy.wait_idle();
    const auto read_ahead = [&](uint32_t eid) {
        const uint64_t before = on.proxy.stats().lookahead_issued;
        on.proxy.publish_lookahead_hint(kFirst, &eid, 1u);
        for (int i = 0; i < 400 && on.proxy.stats().lookahead_issued == before && !on.proxy.is_faulted(); ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    };
    on.forget = 0;
    for (uint16_t e = 100u; e < 120u && !on.forgot; ++e) {
        read_ahead(e);
        CHECK(on.serve(kFirst, {e}, true) && on.db.out_probation_hits == 1u);
        on.proxy.wait_idle();
    }
    CHECK(on.forgot);
    for (uint32_t g = 200u; g < 200u + 2u * kProbationSlots && !on.proxy.is_faulted(); ++g) read_ahead(g);
    CHECK(on.proxy.is_faulted());
    on.stop();
    on.check_layer(kFirst, false);
}

// One command of the drive fails, in the first part of a request or in the second one.
void test_failed_read(uint32_t rounds, bool first_part) {
    uint32_t with_move = 0u;
    for (uint32_t r = 0u; r < rounds; ++r) {
        Rank    on(kWritable);
        Traffic t(2000u + r, 12u);
        for (uint32_t k = 0u; k < 12u; ++k) CHECK(on.serve(kFirst + k % kLayers, t.next(), true));
        on.proxy.wait_idle();
        on.may_stop = true;
        std::atomic<uint32_t> left{static_cast<uint32_t>(1u + t.rng() % 30u)}; // commands of that part until one fails
        on.pool.file.on_read = [&](uint64_t off, uint32_t) {
            if (off == 0u || left == 0u || ((off - on.pool.file.data_offset) % on.bytes < on.w13) != first_part) return;
            on.pool.file.fail = --left == 0u;
        };
        std::vector<uint16_t>       need;
        std::vector<const uint8_t*> before;
        uint32_t layer       = kFirst;
        uint64_t first_parts = 0u; // that the drive thread has handed out
        bool     ok          = true;
        for (uint32_t k = 0u; k < 200u && ok; ++k) {
            on.proxy.wait_idle();
            first_parts = on.proxy.stats().w13_early_wakeups;
            layer = kFirst + k % kLayers;
            need  = t.next();
            before.clear();
            for (uint16_t e : need) before.push_back(on.table->load_hot_ptr_acquire(layer, e));
            ok = on.serve(layer, need, true);
        }
        CHECK(!ok && on.proxy.is_faulted());
        on.stop();
        CHECK(on.proxy.stats().w13_early_wakeups == first_parts + (first_part ? 0u : 1u));
        on.check_failed(layer, need, before);
        with_move += on.moved.empty() ? 0u : 1u;
        for (uint32_t l = 0u; l < kLayers; ++l) on.check_layer(kFirst + l, false);
    }
    CHECK(with_move > rounds / 4u);
    std::printf("  a failed read %s: %u servers, %u with an expert that was just moving, it stayed\n",
                first_part ? "in the first part" : "behind the first part", rounds, with_move);
}

void test_takes_over_a_read(bool fails, bool keep = false) {
    Rank on(kWritable, 4u, 0u, 0u, 0u, Refuses::None, keep);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true)); // fill the layer
    on.proxy.wait_idle();
    const uint64_t turned = on.proxy.stats().turned_in_place + on.proxy.stats().turned_with_move;
    // The request comes when the drive has written a part of the block, and nobody knows it yet.
    const auto soon = [](const auto& there) {
        for (int i = 0; i < 20000 && !there(); ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
        return there();
    };
    on.hold               = true;
    on.may_stop           = fails;
    on.pool.file.fail     = fails;
    const uint32_t guess  = 100u;
    const uint64_t before = on.written;
    on.proxy.publish_lookahead_hint(kFirst, &guess, 1u);
    CHECK(soon([&] { return on.written > before; })); // the drive has taken the read, with its error or without
    on.pool.file.fail     = false;
    on.waits              = 0u;
    bool        took_over = false;
    std::thread later([&] {
        took_over = soon([&] { return on.waits > 0u; }); // the request waits for what the guess has asked for
        on.hold   = false;
    });
    const bool ok = on.serve(kFirst, {100u}, true);
    later.join();
    CHECK(took_over && ok == !fails);
    if (ok) {
        on.proxy.wait_idle();
        CHECK(on.db.out_probation_hits == 1u && on.proxy.stats().turned_in_place + on.proxy.stats().turned_with_move == turned + 1u);
        CHECK(on.proxy.residents_in_place());
        // Its cell is a resident slot now: more guesses than there are positions leave it alone.
        for (uint32_t g = 200u; g < 200u + 2u * kProbationSlots; ++g) {
            on.proxy.publish_lookahead_hint(kFirst, &g, 1u);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(on.proxy.residents_in_place());
    }
    on.stop();
    on.check_layer(kFirst, ok);
}

// The stream for prompts finds the same slots in the table as in the banks, and the new ones after a swap. The switch.
// The stream of the prompts on top of a Rank. Its slots are its own places and positions of the ring for misses.
struct Prompts {
    std::atomic<bool>&     hold;
    std::atomic<uint64_t>& asked;
    Tp2NvmeUringEngine&    engine;
    std::atomic<uint64_t>  gpu_done{0u};
    PrefillStream          stream;
    explicit Prompts(Rank& r) : hold(r.prompt_hold), asked(r.prompt_asked), engine(r.prompt_engine) {
        SimPool& p = r.pool;
        PrefillStream::Config s{};
        const uint32_t own = p.opt.overflow_slots, half = p.opt.staging_slots / 2u;
        s.slots.resize(2u * (own + half));
        for (uint32_t k = 0u; k < 2u * own; ++k) s.slots[k] = {p.backing.overflow_staging_bases[k % 2u] + k / 2u * r.bytes, static_cast<uint16_t>(p.backing.overflow_staging_buf_idxs[k % 2u] + SimPool::kPromptShift)};
        s.slot_bytes  = r.bytes;
        s.file_offset = [&p](uint32_t l, uint16_t e) { return p.backing.expert_file_offset(l, e); };
        s.wave_done   = [this](uint64_t w) { return w <= gpu_done.load(); };
        s.renew       = [&p, own, half, seen = ~0ULL](std::vector<PrefillStream::Slot>& slots, bool free) mutable {
            if (seen == p.cells.version()) return false;
            if (free) {
                renew_stream_slots(p.cells, own, half, slots);
                seen = p.cells.version();
            }
            return true;
        };
        s.in_use = [&r](bool on) { return r.proxy.lend_staging(on); };
        CHECK(stream.init(std::move(s), &engine));
    }
    ~Prompts() {
        hold = false;
        stream.shutdown();
        engine.shutdown();
    }
};

void test_prompts_between(uint32_t rounds, uint32_t own, Refuses refuses = Refuses::None, bool keep = false) {
    Rank         on(kWritable, 4u, 0u, keep ? 4ULL << 20 : 0u, own, refuses, keep, keep);
    Prompts      prompts(on);
    std::mt19937 rng(5u);
    Traffic      t(6u, 9u);
    uint32_t     changed = 0u, borrowed = 0u, others[2] = {}; // others: experts read into a cell that this borrowed place did not have at the start, per bank
    uint64_t     version = on.pool.cells.version();
    std::vector<const uint8_t*> first; // the cells of the ring at the start
    for (uint32_t i = 0u; i < 4u; ++i) first.push_back(on.pool.cells.ring(DriveCells::Ring::Miss, i).ptr);
    for (uint32_t k = 0u; k < rounds; ++k) {
        if (keep) {
            for (uint32_t i = 0, count = 3u + rng() % 6u; i < count; ++i) {
                const uint32_t l = kFirst + i % kLayers;
                const uint32_t g[] = {50u + uint32_t(rng() % 25u), 80u + uint32_t(rng() % 12u)};
                on.proxy.publish_lookahead_hint(l, g, 2u);
                std::this_thread::sleep_for(std::chrono::microseconds(rng() % 500u));
                std::vector<uint16_t> req;
                const size_t n = 1u + rng() % SimPool::kCap;
                for (size_t j = 0; j < n; ++j) req.push_back(uint16_t(10u + j * 5u + rng() % 5u));
                if (rng() & 1u) req.back() = uint16_t(g[0]);
                CHECK(on.serve(l, req, rng() & 1u, int(rng() % 500u), rng() % 4u ? 0u : DOORBELL_FLAG_NO_ADMIT));
                CHECK(on.pool.cells.is_whole());
            }
            on.catch_up();
            if (rng() & 1u) {
                prompts.stream.guess(kFirst, {250u, 251u});
                prompts.stream.pump();
                CHECK(prompts.stream.reset());
            }
        } else {
            for (uint32_t i = 0u; i < 4u; ++i) CHECK(on.serve(kFirst + i % kLayers, t.next(), i % 2u == 0u));
        }
        on.catch_up();
        on.proxy.wait_idle();
        const uint64_t before = std::exchange(version, on.pool.cells.version());
        changed += before != version ? 1u : 0u;
        const uint32_t              layer = kFirst + k % kLayers;
        const std::vector<uint16_t> need  = {20u, uint16_t(100u + rng() % 50u), uint16_t(150u + rng() % 50u), uint16_t(200u + rng() % 50u), uint16_t(250u + rng() % 50u),
                                             uint16_t(300u + rng() % 50u), uint16_t(350u + rng() % 34u)}; // more than both banks hold, in the order of the engine
        prompts.stream.begin_layer(static_cast<int>(layer), need);
        prompts.stream.guess(static_cast<int>(layer) + 1, {7u});
        const uint32_t both = 2u * (own + 2u);
        CHECK(both < need.size());
        for (uint32_t at = 0u; at < need.size();) {
            const uint32_t n = prompts.stream.next_wave(at, {2u, both});
            CHECK(n > 0u && at + n <= need.size());
            for (uint32_t i = at; i < at + n; ++i) {
                const uint8_t* const p = prompts.stream.slot_ref(static_cast<int>(layer), need[i]);
                CHECK(on.right(p, layer, need[i], on.bytes) && on.is_cell(p) != on.in_overflow(p));
                if (!on.is_cell(p)) continue;
                ++borrowed;
                uint32_t place = 0u; // the first half of the ring is the first bank's
                while (place < 4u && on.pool.cells.ring(DriveCells::Ring::Miss, place).ptr != slot_ref_address(p)) ++place;
                CHECK(place < 4u);
                others[place / 2u] += slot_ref_address(p) != first[place] ? 1u : 0u;
            }
            for (uint32_t l = kFirst; l < kFirst + kLayers; ++l) on.check_layer(l, true); // no resident slot was written
            const uint64_t id = prompts.stream.next_id();
            CHECK(prompts.stream.launched(id, at, n, {}, [] { return true; }));
            prompts.gpu_done = id;
            at += n;
        }
        CHECK(prompts.stream.drain());
        CHECK(on.pool.cells.version() == version);
    }
    CHECK(borrowed >= 4u * rounds);
    if (keep) {
        const auto stats = on.proxy.stats();
        CHECK(stats.probation_hits && stats.turned_with_move && changed && !stats.fault_events);
        CHECK(on.proxy.residents_in_place());
    } else CHECK(refuses == Refuses::None ? changed > rounds / 2u && std::min(others[0], others[1]) > rounds / 2u : changed + others[0] + others[1] == 0u && on.into_cells > 0u);
    on.stop();
    std::printf("  %u prompts between requests, %u with other memory than the one before, %u places of their own in a bank, %u experts in borrowed ones, %u and %u of them in cells that had been elsewhere\n", rounds, changed, own, borrowed, others[0], others[1]);
}

// The oldest guess survives a full trip around the original ring. The next one in a
// borrowed place must disappear before a prompt overwrites it.
void test_keep_guesses() {
    CHECK(!keep_guesses_from_env(1, nullptr) && !keep_guesses_from_env(1, "10"));
    for (int w = 1; w <= 4; ++w) CHECK(keep_guesses_from_env(w, "1") == (w == 1));
    for (bool whole : {false, true}) for (bool keep : {false, true}) {
        Rank r(kWritable, 4u, 0u, 0u, 0u, Refuses::None, keep, whole);
        const uint64_t prefix = whole ? r.bytes : r.w13;
        const auto guess = [&](uint32_t e) {
            const auto target = r.written + prefix;
            r.proxy.publish_lookahead_hint(kFirst, &e, 1u);
            for (int i = 0; r.written < target && i < 20000; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            CHECK(r.written == target);
        };
        for (uint32_t i = 0; i <= kProbationSlots; ++i) guess(100u + i);
        const auto before = r.written.load();
        CHECK(r.serve(kFirst, {100u}, true));
        CHECK(r.written - before == r.bytes - (keep ? prefix : 0u));
        CHECK(r.db.out_probation_hits == uint32_t(keep));
        if (keep) {
            auto* p = r.pool.cells.ring(DriveCells::Ring::Miss, 0u).ptr;
            CHECK(p == r.pool.cells.ring(DriveCells::Ring::Ahead, kProbationSlots).ptr);
            guess(180u); // refill the consumed position, then hold a chunk in the next shared position
            r.hold = true;
            const uint32_t e = 181u;
            const uint64_t start = r.written;
            r.proxy.publish_lookahead_hint(kFirst, &e, 1u);
            for (int i = 0; r.written == start && i < 20000; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            CHECK(r.written > start);
            std::thread release([&] {
                for (int i = 0; !r.waits && i < 20000; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
                r.hold = false;
            });
            CHECK(r.proxy.lend_staging(true) && !r.proxy.lend_staging(true));
            release.join();
            CHECK(r.waits && r.owners.pending[0].empty());
            const auto* ref = make_slot_ref(p, true);
            CHECK(r.right(ref, kFirst, 100u + kProbationSlots, r.w13));
            r.owners.pending[1].emplace_back(p + r.w13, 1u);
            CHECK(r.owners.readable({p, r.w13}) && !r.owners.readable({p, r.bytes}));
            CHECK(!r.owners.writable({p, r.bytes}));
            r.owners.pending[1].emplace_back(p, 1u);
            CHECK(!r.right(ref, kFirst, 100u + kProbationSlots, r.w13));
            r.owners.pending[1].clear();
            r.owners.gpu.emplace_back(p, r.bytes);
            CHECK(!r.owners.writable({p, 1u}));
            r.owners.gpu.clear();
            std::memset(p, 0xA5, r.bytes);
            CHECK(r.proxy.lend_staging(false));
            CHECK(r.serve(kFirst, {uint16_t(100u + kProbationSlots)}, true));
            CHECK(!r.db.out_probation_hits);
        }
        r.stop();
    }
    test_takes_over_a_read(false, true);
    test_takes_over_a_read(true, true);
    test_prompts_between(24u, 1u, Refuses::None, true);
    Rank wide(kWritable, 2u, 0u, 0u, 1u, Refuses::None, true);
    CHECK(wide.serve(kFirst, {100u, 101u, 102u, 103u}, true));
    CHECK(wide.residents(kFirst).count(102u) == 0u && wide.residents(kFirst).count(103u) == 0u);
    CHECK(wide.proxy.residents_in_place());
    wide.stop();

    // Every position holds a guess, and the request needs the oldest one behind its staging ring.
    Rank full(kWritable, 2u, 0u, 0u, 1u, Refuses::None, true);
    for (uint32_t i = 0; i < kProbationSlots + 2u; ++i) {
        const uint32_t e = i == 0u ? 200u : 100u + i;
        const uint64_t target = full.written + full.w13;
        full.proxy.publish_lookahead_hint(kFirst, &e, 1u);
        for (int k = 0; full.written < target && k < 20000; ++k) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(full.written == target);
    }
    const uint64_t sum = full.written;
    CHECK(full.serve(kFirst, {150u, 151u, 200u}, true));
    CHECK(full.db.out_probation_hits == 1u && full.written - sum == 3u * full.bytes - full.w13);
    CHECK(full.proxy.residents_in_place());
    full.stop();

    // All of these fit exactly: a hit that the drive still writes, a miss, and finished hits behind the staging ring, the last
    // one the oldest guess. The hit in flight has one place, not two.
    Rank exact(kWritable, 2u, 0u, 0u, kProbationSlots, Refuses::None, true);
    std::vector<uint16_t> asked{90u, 95u};
    for (uint32_t i = 0; i <= kProbationSlots; ++i) {
        const uint32_t e = i == 0u ? 200u : i == kProbationSlots ? 300u : 100u + i; // 300: nobody asks for it
        const uint64_t target = exact.written + exact.w13;
        exact.proxy.publish_lookahead_hint(kFirst, &e, 1u);
        for (int k = 0; exact.written < target && k < 20000; ++k) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(exact.written == target);
        if (i > 0u && i < kProbationSlots) asked.push_back(uint16_t(e));
    }
    asked.push_back(200u);
    exact.hold = true;
    const uint32_t flying = 90u;
    const uint64_t start = exact.written;
    exact.proxy.publish_lookahead_hint(kFirst, &flying, 1u);
    for (int k = 0; exact.written == start && k < 20000; ++k) std::this_thread::sleep_for(std::chrono::microseconds(100));
    CHECK(exact.written > start);
    const uint64_t next = exact.db.load_req_seq_acquire() + 1u;
    std::thread lands([&] { // only when every expert of the request has its place
        for (int k = 0; abi_host_load_acquire_u64(&exact.db.early_promo_seq) < next && k < 20000; ++k) std::this_thread::sleep_for(std::chrono::microseconds(100));
        exact.hold = false;
    });
    CHECK(exact.serve(kFirst, asked, true));
    lands.join();
    CHECK(exact.db.out_probation_hits == kProbationSlots + 1u);
    CHECK(exact.proxy.residents_in_place());
    exact.stop();
}

// Decoding goes on without waiting for the prompt. `when`: 0 = its reads are on the drive, 1 = they are there, 2 = the GPU
// computes with them. No demand byte can be submitted in any of these states, with or without a swap.
void test_decode_inside_a_prompt(int when, uint32_t flags, uint32_t own = 0u, Refuses refuses = Refuses::None) {
    Rank    on(kWritable, 4u, 0u, 0u, own, refuses);
    Prompts prompts(on);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true));
    on.proxy.wait_idle();
    const uint64_t              version = on.pool.cells.version();
    const std::vector<uint16_t> need    = {100u, 200u};
    const auto begin = [&] {
        prompts.hold = when == 0;
        prompts.stream.begin_layer(static_cast<int>(kFirst), need);
        while (when == 0 && prompts.asked < need.size() * on.bytes) std::this_thread::yield();
        if (when == 1 || when == 2) CHECK(prompts.stream.next_wave(0u, {2u, 2u}) == 2u);
        if (when == 2) CHECK(prompts.stream.launched(prompts.stream.next_id(), 0u, 2u, {}, [] { return true; }));
    };
    begin();
    const uint8_t* const at = when > 0 ? prompts.stream.slot_ref(static_cast<int>(kFirst), 100u) : nullptr;
    const uint64_t before   = on.written;
    on.may_stop = true;
    CHECK(!on.serve(kFirst, {60u}, true, -1, flags));
    CHECK(on.written == before && !on.table->load_cold_staging_ptr_acquire(kFirst, 60u));
    CHECK(on.db.load_fault_acquire() != kTp2FaultNone); // the server stops, and nothing has changed hands
    CHECK(on.pool.cells.version() == version);
    on.check_layer(kFirst, false);
    prompts.hold = false; // the reads land now, where they were sent to
    if (when == 0) CHECK(prompts.stream.next_wave(0u, {2u, 2u}) == 2u);
    for (uint16_t e : need) CHECK(on.right(prompts.stream.slot_ref(static_cast<int>(kFirst), e), kFirst, e, on.bytes));
    if (at) CHECK(prompts.stream.slot_ref(static_cast<int>(kFirst), 100u) == at);
    on.check_layer(kFirst, false);
    prompts.gpu_done = ~0ULL;
    on.stop();
}

// Decode wins the handoff. Hold completions, then hold W2 alone so a late fault cannot hide
// wrong bytes at W13. Even with no swap, the GPU owns staging past done_seq until release.
void test_prompt_inside_decode(uint32_t flags, uint32_t own = 0u, Refuses refuses = Refuses::None) {
    {
        Tp2NvmeProxy uninit;
        CHECK(!uninit.lend_staging(true) && !uninit.lend_staging(false));
    }
    Rank    on(kWritable, 4u, 0u, 0u, own, refuses);
    Prompts prompts(on);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true));
    on.proxy.wait_idle();
    const uint64_t       version = on.pool.cells.version(), before = on.written;
    const uint8_t* const zero    = on.pool.backing.demand_staging_ptr(0u);
    on.hold    = true;
    on.hold_w2 = true;
    uint64_t       seq    = 0u;
    const uint16_t one[1] = {60u};
    CHECK(on.proxy.submit_layer_ring_slot(kFirst, one, 1u, ++on.gen, DOORBELL_FLAG_ROLE_MAJOR_SPLIT | flags, &seq));
    while (on.written == before) std::this_thread::yield();
    const auto refused = [&](int mode) {
        if (mode == 0) prompts.stream.begin_layer(static_cast<int>(kFirst), {100u});
        else if (mode == 1) prompts.stream.guess(static_cast<int>(kFirst), {100u});
        else CHECK(!prompts.stream.start_unused_read_that_fails(static_cast<int>(kFirst), 100u));
        prompts.stream.pump();
        CHECK(prompts.stream.failed() && prompts.asked == 0u && !prompts.stream.slot_ref(static_cast<int>(kFirst), 100u));
        CHECK(prompts.stream.reset()); // a failed attempt must not give away decode's ownership
    };
    refused(0);
    on.hold = false;
    while (on.db.load_w13_done_seq_acquire() < seq) std::this_thread::yield();
    const uint8_t* const p = on.table->load_cold_staging_ptr_acquire(kFirst, 60u);
    CHECK(on.db.load_done_seq_acquire() < seq && p == zero && on.right(p, kFirst, 60u, on.w13));
    refused(1);
    refused(2);
    on.hold_w2 = false;
    on.proxy.wait_idle();
    CHECK(on.db.load_promo_done_seq_acquire() < seq && !on.proxy.is_faulted());
    refused(0);
    CHECK(on.right(p, kFirst, 60u, on.bytes) &&
          on.pool.cells.version() == version + (flags == 0u && refuses == Refuses::None ? 1u : 0u));
    for (uint32_t i = 0u; i < on.db.out_num_promotions; ++i) on.copy(on.db.out_promotions[i]);
    on.proxy.release_layer_staging(kFirst, seq);
    prompts.stream.begin_layer(static_cast<int>(kFirst), {100u});
    CHECK(prompts.stream.next_wave(0u, {1u, 1u}) == 1u && prompts.asked == on.bytes);
    CHECK(on.right(prompts.stream.slot_ref(static_cast<int>(kFirst), 100u), kFirst, 100u, on.bytes));
    CHECK(prompts.stream.drain());
    CHECK(on.serve(kFirst, {61u}, true)); // decode works again after prompt drain
    on.check_layer(kFirst, true);
    on.stop();
    on.proxy.stop_and_detach();
    CHECK(!on.proxy.lend_staging(true) && !on.proxy.lend_staging(false));
}

// DS41_TP2_WS_LOAN: more slots while the server decodes, taken back before a long prompt.
void test_lent_slots(uint32_t rounds) {
    constexpr uint32_t kLoan = 2u;
    Rank     on(kWritable, 4u, kLoan);
    Traffic  t(9u, 14u);
    uint32_t moved = 0u, gone = 0u, into = 0u;
    for (uint32_t k = 0u; k < rounds; ++k) {
        CHECK(on.proxy.open_loan());
        for (uint32_t i = 0u; i < 24u; ++i) {
            CHECK(on.serve(kFirst + i % kLayers, t.next(), i % 4u != 0u, i % 3u == 0u ? 300 : -1));
            for (const Tp2PromotionRecord& pr : on.moved) into += pr.resident_slot_id >= static_cast<int32_t>(SimPool::kCap) ? 1u : 0u;
        }
        on.catch_up();
        on.proxy.wait_idle();
        CHECK(on.proxy.residents_in_place());
        std::vector<std::pair<uint8_t*, uint8_t*>> copies;
        uint32_t                                   evicted = 0u;
        CHECK(on.proxy.close_loan([&](uint8_t* dst, uint8_t* src) { copies.push_back({dst, src}); }, &evicted));
        for (const auto& [dst, src] : copies) {
            CHECK(!on.is_cell(dst) && !on.is_cell(src));
            std::memcpy(dst, src, on.bytes);
        }
        std::memset(on.lent.bytes_ptr(), 0x5A, kLayers * kLoan * on.bytes); // the prompt
        moved += static_cast<uint32_t>(copies.size());
        gone  += evicted;
        for (uint32_t l = kFirst; l < kFirst + kLayers; ++l) {
            on.check_layer(l, true);
            CHECK(on.residents(l).size() == SimPool::kCap);
        }
        CHECK(on.proxy.residents_in_place());
    }
    CHECK(moved > rounds && gone > rounds && into > 0u);
    on.stop();
    std::printf("  lent slots: %u times taken back, %u experts kept, %u dropped, %u had moved into one, none into memory of the drive\n",
                rounds, moved, gone, into);
}

void test_stream_and_switch() {
    constexpr uint64_t bytes = 4096u;
    std::vector<uint8_t> own(2u * 3u * bytes), ring(8u * bytes), homes(kNumLayers * 2u * bytes);
    std::vector<DriveCell> cells;
    append_cells(cells, homes.data(), kNumLayers * 2u, bytes, 7u, 9u);
    append_cells(cells, ring.data(), 8u, bytes, 0u, 3u);
    DriveCells table;
    CHECK(table.init(2u, 8u, 0u, cells));
    PrefillBankConfig b{};
    b.slots_per_bank = 7u; b.borrowed_slots = 4u; b.slot_bytes = bytes; b.borrowed_buf_index = 3u;
    for (uint32_t k = 0u; k < kPrefillScratchBanks; ++k) {
        b.bank_bases[k]       = own.data() + k * 3u * bytes;
        b.bank_buf_indices[k] = static_cast<uint16_t>(k);
        b.borrowed_bases[k]   = ring.data() + k * 4u * bytes;
    }
    std::vector<PrefillStream::Slot> slots;
    for (uint32_t i = 0u; i < b.slots_per_bank; ++i) {
        for (uint32_t k = 0u; k < kPrefillScratchBanks; ++k) slots.push_back({b.slot(k, i).ptr, b.slot(k, i).buf_index});
    }
    auto now = slots;
    const auto differ = [&] {
        std::vector<size_t> d;
        for (size_t i = 0u; i < slots.size(); ++i) {
            if (now[i].ptr != slots[i].ptr || now[i].buf_index != slots[i].buf_index) d.push_back(i);
        }
        return d;
    };
    renew_stream_slots(table, 3u, 4u, now);
    CHECK(differ().empty());
    table.swap(5u, 1u, DriveCells::Ring::Miss, 6u); // the third borrowed slot of the second bank
    renew_stream_slots(table, 3u, 4u, now);
    CHECK(differ() == std::vector<size_t>{2u * (3u + 2u) + 1u} && now[11].ptr == homes.data() + 11u * bytes && now[11].buf_index == 9u);

    CHECK(rotate_slots_from_env(1, nullptr) == 8u && rotate_slots_from_env(1, "") == 8u && rotate_slots_from_env(1, "0") == 0u);
    CHECK(rotate_slots_from_env(1, "8") == 8u && rotate_slots_from_env(1, "99") == kRotateSlotsMax && rotate_slots_from_env(1, "-3") == 0u);
    CHECK(rotate_slots_from_env(1, "8x") == 0u && rotate_slots_from_env(1, " 8") == 0u);
    CHECK(rotate_slots_from_env(1, "1000000000000000000000000") == kRotateSlotsMax);
    CHECK(rotate_behind_from_env("2.0") == 0u && rotate_behind_from_env("4MiB") == 0u);
    CHECK(rotate_slots_from_env(2, "8") == 0u && rotate_slots_from_env(4, "8") == 0u && rotate_slots_from_env(2, nullptr) == 0u && rotate_slots_from_env(3, nullptr) == 0u);
    CHECK(rotate_slots_refusal(0u, false, false, false, 0u) == nullptr && rotate_slots_refusal(8u, true, true, true, 16u) == nullptr && rotate_slots_refusal(8u, true, true, true) == nullptr);
    CHECK(rotate_slots_refusal(8u, false, true, true, 16u) && rotate_slots_refusal(8u, true, false, true, 16u) && rotate_slots_refusal(8u, true, true, false, 16u));
    CHECK(rotate_slots_refusal(8u, true, true, true, 15u) && rotate_slots_fit(8u, 16u) && !rotate_slots_fit(8u, 15u) && rotate_slots_fit(0u, 0u));
    // Never a narrower step: 72 places for misses are 12 rows, and so are 72 slots in the layer with the fewest.
    CHECK(!rotate_slots_refusal(8u, true, true, true, 72u, 72u) && rotate_slots_refusal(8u, true, true, true, 71u, 72u) && !rotate_slots_refusal(8u, true, true, true, 72u, 77u));
    CHECK(rotate_slots_refusal(8u, true, true, true, 77u, 78u) && !rotate_slots_refusal(0u, true, true, true, 60u, 72u) && !rotate_slots_refusal(8u, true, true, true, 106u, 72u));
    rlimit l{};
    CHECK(getrlimit(RLIMIT_MEMLOCK, &l) == 0 && may_lock_everything() == (l.rlim_cur == RLIM_INFINITY));
    rlimit low = l;
    low.rlim_cur = std::min<rlim_t>(l.rlim_max, 8u << 20); // as services have it
    CHECK(setrlimit(RLIMIT_MEMLOCK, &low) == 0 && !may_lock_everything() && setrlimit(RLIMIT_MEMLOCK, &l) == 0);
    // DS41_TP1_ROTATE_BEHIND_MIB, and one expert moves for each with 11.6 MiB in the first part, or was read ahead in part or whole.
    const uint64_t mib = 1ULL << 20;
    CHECK(rotate_behind_from_env(nullptr) == 0u && rotate_behind_from_env("") == 0u && rotate_behind_from_env("-1") == 0u);
    CHECK(rotate_behind_from_env("4") == 4u * mib && rotate_behind_from_env("999") == kRotateBehindMibMax * mib);
    CHECK(!movers_go_behind(0u, 0u, 4u * mib) && !movers_go_behind(2u, 0u, 0u) && movers_go_behind(1u, 0u, 4u * mib));
    CHECK(!movers_go_behind(1u, 4u * mib, 4u * mib) && movers_go_behind(2u, 7u * mib, 4u * mib) && !movers_go_behind(2u, 23u * mib, 4u * mib));
}

// Every resident with a pointer to another place than its slot stands for one whose copy has not ended.
void test_idle_moves() {
    using Ring = DriveCells::Ring;
    for (uint32_t slots : {7u, 32u}) {
        Rank r(kWritable, slots);
        for (uint32_t l = kFirst; l < kFirst + kLayers; ++l) {
            for (uint16_t e = 20; e < 25; ++e) CHECK(r.serve(l, {e}, true));
        }
        const uint32_t rows = slots == 7u ? 1u : 5u;
        uint32_t full = 0;
        for (uint16_t e = 30; e < 44; ++e) {
            for (uint32_t l = kFirst; l < kFirst + kLayers; ++l) {
                CHECK(r.serve(l, {e}, true, -1, rows << kTp2IdleRowsShift));
                CHECK(r.pool.cells.is_whole() && r.parked.size() <= slots - rows * kTopK);
                full += r.parked.size() == slots - rows * kTopK;
                for (const auto& pr : r.parked) {
                    CHECK(r.table->load_hot_ptr_acquire(pr.layer, pr.expert_id) == pr.src_staging_ptr);
                    CHECK(r.right(pr.src_staging_ptr, pr.layer, pr.expert_id, r.bytes));
                    uint32_t found = 0;
                    for (uint32_t s = rows * kTopK; s < slots; ++s) {
                        if (r.pool.cells.ring(Ring::Miss, s).ptr != slot_ref_address(pr.src_staging_ptr)) continue;
                        const auto left = r.pool.cells.left_in(Ring::Miss, s);
                        CHECK(left.layer == pr.layer && left.eid == pr.expert_id);
                        ++found;
                    }
                    CHECK(found == 1u && !r.proxy.lend_staging(true));
                }
            }
            for (const auto& pr : r.parked) {
                r.copy_bytes(pr);
                auto* last = slot_ref_address(pr.dst_resident_ptr) + r.bytes - 1;
                *last ^= 1;
                CHECK(!r.right(pr.dst_resident_ptr, pr.layer, pr.expert_id, r.bytes));
                *last ^= 1;
                r.publish(pr);
            }
            r.parked.clear();
            abi_host_store_release_u64(&r.db.idle_pending, 0);
            CHECK(r.proxy.lend_staging(true) && r.proxy.lend_staging(false) && r.proxy.residents_in_place());
        }
        CHECK(full && r.proxy.stats().parked > 1u);
        CHECK(r.serve(kFirst, {45u}, true, -1, 6u << kTp2IdleRowsShift));
        CHECK(r.serve(kFirst, {46u}, false, -1, rows << kTp2IdleRowsShift));
        CHECK(r.parked.empty());
        for (uint16_t e = 50; e < 60 && r.parked.empty(); ++e) CHECK(r.serve(kFirst, {e}, true, -1, rows << kTp2IdleRowsShift));
        CHECK(!r.parked.empty());
        abi_host_store_release_u64(&r.db.idle_pending, 0); // lost publication
        CHECK(!r.proxy.residents_in_place() && r.proxy.is_faulted());
        r.stop();
    }
}

void test_open_copies() {
    Rank on(kWritable);
    for (uint16_t e = 20u; e < 28u; ++e) CHECK(on.serve(kFirst, {e}, true));
    on.proxy.wait_idle();
    const Tp2LayerDirectory& dir    = on.cache.layer(kFirst);
    const uint64_t           copies = on.proxy.stats().turned_with_move, in_place = on.proxy.stats().turned_in_place;
    // No expert in a drive-writable slot is settled: nobody moves, and a victim there does not go.
    std::set<uint16_t>   kept;
    for (uint32_t s = 0u; s < kWritable; ++s) {
        const uint16_t e = dir.eid_of_slot(s);
        CHECK(e != kInvalidExpert);
        on.table->publish_hot(kFirst, e, make_slot_ref(on.pool.scrap.bytes_ptr() + s, false), static_cast<int32_t>(s));
        kept.insert(e);
    }
    for (uint16_t e = 60u; e < 64u; ++e) {
        uint64_t       seq    = 0u;
        const uint16_t one[1] = {e};
        CHECK(on.proxy.submit_layer_ring_slot(kFirst, one, 1u, ++on.gen, DOORBELL_FLAG_ROLE_MAJOR_SPLIT, &seq));
        while (on.db.load_done_seq_acquire() < seq) std::this_thread::yield();
        CHECK(on.db.load_fault_acquire() == kTp2FaultNone && on.db.out_num_promotions <= 1u);
        if (on.db.out_num_promotions == 1u) {
            CHECK(on.db.out_promotions[0].expert_id == e && kept.count(static_cast<uint16_t>(on.db.out_promotions[0].victim_eid)) == 0u);
            on.copy(on.db.out_promotions[0]);
        }
        on.proxy.release_layer_staging(kFirst, seq);
    }
    on.proxy.wait_idle();
    for (uint16_t e : kept) CHECK(on.cache.is_expert_resident(kFirst, e));
    CHECK(on.proxy.stats().turned_with_move == copies && on.proxy.stats().turned_in_place == in_place);
    CHECK(!on.proxy.residents_in_place()); // and at rest it does not go unnoticed
    on.stop();
    std::printf("  open copies: nobody moved, no slot changed hands\n");
}

} // namespace

int main(int argc, char** argv) {
    const uint32_t scale = argc > 1 ? static_cast<uint32_t>(std::atoi(argv[1])) : 1u;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("DS41_TP1_ROTATE_SLOTS in the drive thread\n");
    test_keep_guesses();
    if (argc > 1 && std::strcmp(argv[1], "keep") == 0) {
        std::printf("PASS kept guesses (%d checks)\n", g_checks);
        return 0;
    }
    test_idle_moves();
    if (argc > 1 && std::strcmp(argv[1], "idle") == 0) {
        test_stale_pointer();
        test_prompt_inside_decode(0u);
        test_failed_read(12u, true);
        test_failed_read(12u, false);
        std::printf("idle moves PASS (%d checks)\n", g_checks);
        return 0;
    }
    test_stale_pointer();
    for (const uint32_t flags : {0u, static_cast<uint32_t>(DOORBELL_FLAG_NO_ADMIT)}) {
        test_prompt_inside_decode(flags);
        for (const int when : {0, 1, 2}) test_decode_inside_a_prompt(when, flags);
    }
    test_prompt_inside_decode(0u, 1u, Refuses::Prompts);
    test_decode_inside_a_prompt(0, 0u, 1u, Refuses::Prompts);
    std::printf("  stale pointer caught, staging exclusive through GPU release with and without a swap\n");
    for (uint32_t s = 0u; s < scale; ++s) {
        test_same_as_without(1u + s, 600u, 4u);
        test_same_as_without(100u + s, 300u, 3u); // each position comes round at once
        test_same_as_without(200u + s, 300u, 3u + s % 2u, 4ULL << 20);
    }
    test_overflow(7u, 400u * scale);
    for (const Refuses who : {Refuses::Misses, Refuses::Prompts}) test_never_swaps(9u, 400u * scale, who);
    test_ring_without_the_slots();
    test_lost_copy(12u * scale, false, false);
    test_lost_copy(12u * scale, false, true);
    test_lost_copy(8u * scale, true, false);
    test_guess_after_lost_copy();
    test_unreported_copies();
    test_failed_read(12u * scale, true);
    test_failed_read(12u * scale, false);
    test_takes_over_a_read(false);
    test_takes_over_a_read(true);
    test_open_copies();
    test_lent_slots(20u * scale);
    test_stream_and_switch();
    for (const uint32_t own : {0u, 1u}) for (const Refuses who : {Refuses::None, Refuses::Misses, Refuses::Prompts}) test_prompts_between(40u * scale, own, who);
    std::printf("PASS (%d checks)\n", g_checks);
    return 0;
}
