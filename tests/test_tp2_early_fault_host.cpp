// tests/test_tp2_early_fault_host.cpp - a read fails while the early W1/W3 work of a prefill layer runs (two nodes).
//
// Runs the code that ships, cut out of the CUDA unit: the wave sweep and its caller, the expert stream, the way a fault is latched
// and the vote behind every pass. Two ranks run in two threads. The drive, the GPU and the wire are made up here. The GPU does
// nothing until somebody waits for it or asks for an event, reads all its memory (pinned tables, slots) only when it runs, and
// checks every slot at the start and at the end of a kernel. So whoever takes memory back too early gives it wrong bytes.
//
// A command of the drive fails (EIO), is cancelled (ECANCELED), comes back short, or the ring is aborted, on one rank or on both,
// while the early work waits or runs. Then:
//   1. When the sweep returns, the GPU has nothing left to do, and no slot changed under a kernel.
//   2. No value of the damaged layer goes on: a sweep that says yes has the right bits, and both ranks stop at the same layer.
//   3. Both ranks end alike: same verdict, same number of exchanges, and none waits for the other. Both refuse the next request.
//   4. After a restart the same request and the next one have the right bits.
// planted(k) stands in the cut code (see the Makefile). It is false, except in the last part, where each planted fault must be found.
#include "ds41_config.h"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_idle_load.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_tp2_prefill_stream.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp2_ws_loan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define REQUIRE(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace ds41 {
std::atomic<int> g_planted{0};
inline bool planted(int k) noexcept { return g_planted.load(std::memory_order_relaxed) == k; }
} // namespace ds41

// --- what a run did wrong ------------------------------------------------------------------------------------------------------
std::mutex  g_found_mu;
std::string g_found; // the first one
void violation(const std::string& what) {
    std::lock_guard<std::mutex> lk(g_found_mu);
    if (g_found.empty()) g_found = what;
}

// --- the experts ---------------------------------------------------------------------------------------------------------------
constexpr int      kLayers  = 5;
constexpr int      kExperts = ds41::kNumRoutedExperts;
constexpr uint64_t kPage = 4096u, kPages = 4u, kSlot = kPage * kPages; // small ones: W1/W3 in two pages, W2 in two
constexpr uint64_t kFile = 2u << 20;
constexpr uint32_t kStreamSlots = 24u;
constexpr int      kResidents   = 200; // slots of a layer

uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t x = (a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6))) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 31)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 29);
}
uint64_t offset_of(uint32_t layer, uint32_t eid) { return kFile + (static_cast<uint64_t>(layer) * kExperts + (eid * 7u) % kExperts) * kSlot; }
uint64_t file_word(int rank, uint64_t offset) { return mix(static_cast<uint64_t>(rank) + 11u, offset); }
uint64_t weights_of(int rank, uint32_t layer, uint32_t eid, bool w2) {
    const uint64_t at = offset_of(layer, eid) + (w2 ? 2u * kPage : 0u);
    return mix(file_word(rank, at), file_word(rank, at + kPage));
}

// --- the GPU -------------------------------------------------------------------------------------------------------------------
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3;

struct FakeStream;
struct FakeOp {
    std::function<void()> start, end;
    bool                  begun = false;
    FakeStream*           wait_for = nullptr;
    uint64_t              wait_to  = 0u;
};
struct FakeStream {
    std::deque<FakeOp> ops;
    uint64_t           pushed = 0u, done = 0u;
    void push(FakeOp op) { ops.push_back(std::move(op)); ++pushed; }
    void half_step() {
        FakeOp& op = ops.front();
        if (!op.begun) {
            if (op.wait_for) op.wait_for->run_to(op.wait_to);
            op.begun = true;
            if (op.start) op.start();
            return;
        }
        if (op.end) op.end();
        ops.pop_front();
        ++done;
    }
    void run_to(uint64_t n) { while (done < n) half_step(); }
};
struct FakeEvent { FakeStream* on = nullptr; uint64_t at = 0u; };
using cudaStream_t = FakeStream*;
using cudaEvent_t  = FakeEvent*;

struct Rank; // memory, drive and runtime of one node
thread_local Rank* g_rank = nullptr;
void reads_go_on();            // the reader thread gets a turn while the sweep talks to the GPU
bool gpu_lags();               // an event that is asked for finds no progress

int cudaMemcpyAsync(void* to, const void* from, size_t n, int, cudaStream_t s) {
    s->push({nullptr, [=] { std::memcpy(to, from, n); }});
    return 0;
}
int cudaMemsetAsync(void* to, int v, size_t n, cudaStream_t s) {
    s->push({nullptr, [=] { std::memset(to, v, n); }});
    return 0;
}
int cudaStreamSynchronize(cudaStream_t s) { s->run_to(s->pushed); return 0; }
int cudaEventRecord(cudaEvent_t e, cudaStream_t s) { s->push({}); *e = {s, s->pushed}; return 0; }
int cudaEventSynchronize(cudaEvent_t e) { reads_go_on(); if (e->on) e->on->run_to(e->at); return 0; }
int cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (e->on) s->push({nullptr, nullptr, false, e->on, e->at});
    return 0;
}
int cudaEventQuery(cudaEvent_t e);
int cudaGetLastError() { return 0; }
const char* cudaGetErrorString(int) { return "a CUDA error"; }

// Launches of the cut code. They only put work on the stream.
struct Launch {
    const uint8_t* in; const int32_t *rows, *offs, *active, *map, *count; int n; const uint8_t* const* slots;
    uint8_t* act; const uint8_t* pair_slot; const float* shared; float* out; int M;
};
int put_w13(const Launch& l, cudaStream_t s);
int put_w2(const Launch& l, cudaStream_t s);
int put_copy(uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t s);
int put_discard(cudaStream_t s);

namespace ds41::tp2_split_moe {
int launch_tp2_prefill_w1w3_slots(const uint8_t* x, const uint8_t*, const int32_t* rows, const float*, const int32_t* offs, const int32_t* active,
                                  const int32_t* map, const int32_t* count, const uint8_t** slots, uint8_t* act, uint8_t*, uint32_t*, int M, int, int,
                                  int, cudaStream_t s, bool, bool, uint32_t*) {
    return put_w13({x, rows, offs, active, map, count, 0, slots, act, nullptr, nullptr, nullptr, M}, s);
}
int launch_tp2_prefill_w2_wave_accum_slots(const uint8_t* act, const uint8_t*, const int32_t* offs, const int32_t* active, int n, const uint8_t** slots,
                                           const int32_t* rows, const uint8_t* pair_slot, const float* shared, float* out, int M, int, int, int,
                                           cudaStream_t s, bool, bool, uint32_t*) {
    return put_w2({nullptr, rows, offs, active, nullptr, nullptr, n, slots, const_cast<uint8_t*>(act), pair_slot, shared, out, M}, s);
}
int launch_tp2_fill_resident_slot(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t*, uint32_t*, int, cudaStream_t s) { return put_copy(dst, src, bytes, s); }
} // namespace ds41::tp2_split_moe
namespace ds41::ptx_l2 {
int launch_discard_dead_scratch_l2(void*, size_t, cudaStream_t s) { return put_discard(s); }
} // namespace ds41::ptx_l2

// --- the drive -----------------------------------------------------------------------------------------------------------------
enum class Fault { None, Error, Cancelled, Short, Abort, Unused };
constexpr const char* kFaultName[] = {"none", "read error", "cancelled command", "short read", "aborted ring", "unused read"};

class Drive final : public ds41::tp2::INvmeUringBackend {
public:
    Drive(int rank, uint32_t seed) : rank_(rank), rng_(seed) {}
    int                   fail_in = -1; // so many more commands land well
    Fault                 kind    = Fault::None;
    std::function<void()> on_fail;

    bool init(const ds41::tp2::UringBackendConfig& cfg, const std::vector<ds41::tp2::RegisteredBufDesc>&, int) override { entries_ = cfg.ring_entries; return open_ = true; }
    void     close_ring() noexcept override { open_ = false; }
    bool     is_open() const noexcept override { return open_; }
    bool     has_registered_files() const noexcept override { return false; }
    uint32_t ring_entries() const noexcept override { return entries_; }
    bool submit_sqes(const ds41::tp2::UringReadSqe* s, uint32_t n, ds41::tp2::NvmeFaultCode& fault) override {
        fault = ds41::tp2::NvmeFaultCode::None;
        flying_.insert(flying_.end(), s, s + n);
        return true;
    }
    bool poll_cqes(uint32_t max, std::vector<ds41::tp2::UringCqe>& out, ds41::tp2::NvmeFaultCode& fault) override {
        out.clear();
        fault = ds41::tp2::NvmeFaultCode::None;
        for (uint32_t n = rng_() % 4u; n > 0u && out.size() < max && !flying_.empty(); --n) land(out);
        return true;
    }
    bool wait_cqes(uint32_t want, bool, std::vector<ds41::tp2::UringCqe>& out, ds41::tp2::NvmeFaultCode& fault) override {
        out.clear();
        fault = ds41::tp2::NvmeFaultCode::None;
        while (out.size() < want && !flying_.empty()) land(out);
        return true;
    }
    size_t in_flight() const { return flying_.size(); }

private:
    void land(std::vector<ds41::tp2::UringCqe>& out) {
        const size_t i = rng_() % flying_.size();
        const ds41::tp2::UringReadSqe s = flying_[i];
        flying_.erase(flying_.begin() + static_cast<std::ptrdiff_t>(i));
        const bool bad = fail_in >= 0 && fail_in-- == 0;
        const uint32_t good = !bad ? s.len : kind == Fault::Short ? s.len / 2u : 0u;
        for (uint32_t b = 0u; b < good; b += kPage) {
            const uint64_t v = file_word(rank_, s.file_offset + b);
            std::memcpy(static_cast<uint8_t*>(s.dst) + b, &v, sizeof(v));
        }
        if (bad) on_fail();
        out.push_back({s.user_data, !bad ? static_cast<int32_t>(s.len) : kind == Fault::Short ? static_cast<int32_t>(good) : kind == Fault::Cancelled ? -125 : -5});
    }
    int                                   rank_;
    std::mt19937                          rng_;
    std::vector<ds41::tp2::UringReadSqe>  flying_;
    uint32_t                              entries_ = 0u;
    bool                                  open_ = false;
};

// --- the wire ------------------------------------------------------------------------------------------------------------------
// Exchanges in order. Two ranks that wait for different ones, or for a rank that has gone home, would hang.
struct Wire {
    enum What : int { Nothing, Layer, Vote, Home };
    std::mutex mu;
    std::condition_variable cv;
    std::array<What, 2>     at{};
    std::array<uint64_t, 2> turn{};
    std::array<std::vector<uint64_t>, 2> data, taken;
    bool aborted = false;

    void abort() {
        std::lock_guard<std::mutex> lk(mu);
        aborted = true;
        cv.notify_all();
    }
    void go_home(int me) {
        std::lock_guard<std::mutex> lk(mu);
        at[static_cast<size_t>(me)] = Home;
        cv.notify_all();
    }
    // False: the transport was aborted, which a vote survives, or the ranks do not fit.
    bool meet(int me, What what, const std::vector<uint64_t>& mine, std::vector<uint64_t>& other) {
        std::unique_lock<std::mutex> lk(mu);
        const auto m = static_cast<size_t>(me), o = 1u - m;
        if (what == Layer && aborted) return false;
        data[m] = mine;
        at[m]   = what;
        const uint64_t t = turn[m];
        const auto finish = [&](size_t r, size_t from) { taken[r] = data[from]; at[r] = Nothing; ++turn[r]; };
        if (at[o] == what) { // the second one closes the exchange for both
            finish(m, o);
            finish(o, m);
            cv.notify_all();
        }
        while (turn[m] == t) {
            if (what == Layer && aborted) {
                at[m] = Nothing;
                return false;
            }
            if (at[o] != Nothing && at[o] != what && !(at[o] == Layer && aborted)) {
                violation("rank " + std::to_string(me) + " waits in an exchange that the other rank never enters");
                at[m] = Nothing;
                aborted = true;
                cv.notify_all();
                return false;
            }
            cv.wait(lk);
        }
        other = taken[m];
        return true;
    }
};

// --- the request ---------------------------------------------------------------------------------------------------------------
struct Routing { std::vector<int32_t> active, offs, rows; std::vector<uint8_t> slot; };
struct Request { uint64_t text = 0u; int M = 0; int pos = 0; };

// The experts of every row follow from its hidden value. A layer has favourites, so that a guess is often right.
Routing route(int layer, const std::vector<uint64_t>& x) {
    std::vector<std::vector<std::pair<int32_t, uint8_t>>> by(static_cast<size_t>(kExperts));
    for (size_t r = 0u; r < x.size(); ++r) {
        std::array<int32_t, 6> e{};
        for (size_t k = 0u, tries = 0u; k < 6u; ++tries) {
            const uint64_t h = mix(x[r], 100u * k + tries);
            const auto id = static_cast<int32_t>((h % 97u * 4u + static_cast<uint64_t>(layer) + (h >> 40) % 2u) % kExperts);
            if (std::find(e.begin(), e.begin() + static_cast<std::ptrdiff_t>(k), id) == e.begin() + static_cast<std::ptrdiff_t>(k)) e[k++] = id;
        }
        std::sort(e.begin(), e.end());
        for (uint8_t k = 0u; k < 6u; ++k) by[static_cast<size_t>(e[k])].push_back({static_cast<int32_t>(r), k});
    }
    Routing t;
    t.offs.push_back(0);
    for (int32_t e = 0; e < kExperts; ++e) {
        if (by[static_cast<size_t>(e)].empty()) continue;
        t.active.push_back(e);
        for (const auto& [row, k] : by[static_cast<size_t>(e)]) { t.rows.push_back(row); t.slot.push_back(k); }
        t.offs.push_back(static_cast<int32_t>(t.rows.size()));
    }
    return t;
}
uint64_t act_value(uint64_t in, uint64_t w13, uint32_t eid) { return mix(mix(in, w13), eid); }
uint64_t add_value(uint64_t sum, uint64_t act, uint64_t w2, uint32_t k) { return mix(mix(sum, act), w2 + k); } // the order counts
uint64_t shared_value(uint64_t in) { return mix(in, 77u); }
std::vector<uint64_t> first_hidden(const Request& q) {
    std::vector<uint64_t> x(static_cast<size_t>(q.M));
    for (size_t r = 0u; r < x.size(); ++r) x[r] = mix(q.text, r);
    return x;
}
std::vector<uint64_t> experts_of(int rank, int layer, const std::vector<uint64_t>& x) {
    const Routing t = route(layer, x);
    std::vector<uint64_t> out(x.size());
    for (size_t r = 0u; r < x.size(); ++r) out[r] = shared_value(x[r]);
    for (size_t i = 0u; i < t.active.size(); ++i) {
        const auto e = static_cast<uint32_t>(t.active[i]), l = static_cast<uint32_t>(layer);
        for (auto p = static_cast<size_t>(t.offs[i]); p < static_cast<size_t>(t.offs[i + 1u]); ++p) {
            const auto r = static_cast<size_t>(t.rows[p]);
            out[r] = add_value(out[r], act_value(x[r], weights_of(rank, l, e, false), e), weights_of(rank, l, e, true), t.slot[p]);
        }
    }
    return out;
}
std::vector<uint64_t> next_hidden(const std::vector<uint64_t>& x, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    std::vector<uint64_t> y(x.size());
    for (size_t r = 0u; r < x.size(); ++r) y[r] = mix(x[r], a[r] + b[r]);
    return y;
}
std::vector<uint64_t> answer(const Request& q) {
    auto x = first_hidden(q);
    for (int l = 0; l < kLayers; ++l) x = next_hidden(x, experts_of(0, l, x), experts_of(1, l, x));
    return x;
}

// --- the runtime ---------------------------------------------------------------------------------------------------------------
namespace ds41::tp2::cut {
using ds41::tp2::StreamWaveRule;
#include "stream.inc"
;
} // namespace ds41::tp2::cut

namespace ds41::runtime {
using ds41::planted;
namespace tp2_stage_a {
#include "check_faulted.inc"
}
#include "cuda.inc"
#include "wave_launch.inc"
;
template <class... A> void launch(A...) {}
template <class... A> void rt_moe_split_sparse_dense_w1w3_kernel(A...) { violation("a short chunk took the tensor-core path"); }
int launch_tp2_prefill_wave_tma(const Tp2WaveLaunch&, cudaStream_t) { return 1; }
int launch_tp2_wave_w1w3(const Tp2WaveLaunch&, cudaStream_t) { return 1; }
struct DistributedArgmaxCandidate { double score = 0.0; int32_t token_id = 0, pad = 0; };

struct Weights { int me = 0; int rank() const { return me; } int world_size() const { return 2; } };

// Which experts leave RAM for those that the prompt has just read. The rule is simple here, the slots and the order are as in the engine.
struct Proxy {
    tp2::Tp2SplitSlotTable* table = nullptr;
    std::array<std::array<int32_t, kNumRoutedExperts>, kLayers> slot_of{};
    uint8_t* memory = nullptr;
    bool     bad    = false;
    bool is_faulted() const noexcept { return bad; }
    uint8_t* place(uint32_t layer, int32_t slot) const { return memory + (static_cast<uint64_t>(layer) * kResidents + static_cast<uint64_t>(slot)) * kSlot; }
    void plan_prefill_seeds(uint32_t layer, const tp2::PrefillRoutingHistogram& hist, uint32_t most, const tp2::PrefillSweepOrder& order,
                            std::vector<tp2::PrefillAdmitEntry>& out, bool, bool) {
        const auto& has = slot_of[layer];
        std::vector<uint16_t> want;
        for (uint16_t e = 0u; e < kNumRoutedExperts; ++e) if (has[e] < 0 && order.active[e]) want.push_back(e);
        std::stable_sort(want.begin(), want.end(), [&](uint16_t a, uint16_t b) { return hist.count(layer, a) > hist.count(layer, b); });
        std::array<bool, kNumRoutedExperts> gone{};
        for (size_t i = 0u; i < want.size() && i < most; ++i) {
            // An active one whose wave comes no later, if there is one: then the slot is reused behind work of this layer.
            int32_t victim = -1;
            for (int32_t e = 0; e < kNumRoutedExperts; ++e) {
                const auto at = static_cast<size_t>(e);
                if (has[at] < 0 || gone[at] || (order.active[at] && order.wave_of_eid[at] > order.wave_of_eid[want[i]])) continue;
                if (victim < 0 || order.active[at]) victim = e;
                if (order.active[at]) break;
            }
            if (victim < 0) continue;
            gone[static_cast<size_t>(victim)] = true;
            out.push_back({layer, want[i], victim, has[static_cast<size_t>(victim)], hist.count(layer, want[i])});
        }
    }
    template <class Copy>
    bool admit_prefill_expert(const tp2::PrefillAdmitEntry& s, Copy&& copy) {
        uint8_t* const to = place(s.layer, s.ram_slot);
        slot_of[s.layer][static_cast<size_t>(s.victim_eid)] = -1;
        table->hot_slot_ptrs[s.layer][s.victim_eid] = nullptr;
        if (!copy(to)) return !(bad = true);
        slot_of[s.layer][s.expert_id] = s.ram_slot;
        table->hot_slot_ptrs[s.layer][s.expert_id] = to;
        return true;
    }
};

class Ds41Tp4Runtime {
public:
#include "chunk.inc"
    ;
    static constexpr int kTp2MaxPrefillChunks = 8, kTp2MaxWaveLaunches = 8;
    static constexpr int kCsrParallelBlocks = 48; // blocks of the guess
    enum class PfStage : int { Discard };
    struct Trace { std::string text; };

#include "is_faulted.inc"
    void poison_nvme_offload() noexcept;
    bool drain_tp2_pf_prestream(std::string* err_out = nullptr) noexcept;
    bool finish_tp2_prefill_reads(std::string* err_out) noexcept;
    bool tp2_start_bank_read(int layer, std::vector<uint16_t> eids, int bank, tp2::PrefillBankHandle& handle, std::string* err_out);
    std::array<bool, kNumRoutedExperts> tp2_resident_mask(int layer) const noexcept;
    bool tp2_read_chunk_csr(const int32_t* d_num_active, Tp2PrefillChunk& chunk, std::string* err_out);
    bool tp2_bind_wave(const uint8_t* const* slot_bases, int bank, bool tma, bool scalar, std::string* err_out);
    bool tp2_launch_wave(const Tp2PrefillChunk& chunk, int s, int ei_begin, int ei_count, int bank, bool cold, bool only, bool with_w2,
                         std::string* err_out, const int32_t* w13_map = nullptr, int w13_count = 0);
    bool tp2_seeds_from(int rows) const noexcept;
    void tp2_begin_seed_chunk(const int32_t* slot_ids, const int32_t* positions, int rows, bool final_chunk) noexcept;
    bool tp2_admit_seed(const tp2::PrefillAdmitEntry& seed, const uint8_t* src, uint32_t* d_pool_used, cudaStream_t to, std::string* err_out);
    void tp2_stream_guess(int layer);
    bool run_tp2_prefill_wave_sweep(int layer, int prestream_layer, bool bulk_cold, Tp2PrefillChunk* chunks, int n_chunks,
                                    const std::function<bool(int)>& bind_csr, std::string* err_out, bool one_w2 = false);
    bool join_tp2_promo(std::string* err_out) noexcept;
    bool vote_all_ranks(bool local_ok, bool* all_ok, bool work_queued = false);

    // The rest of the runtime takes no part in a short last chunk.
    bool draft_experts_ok(std::string*) const noexcept { return true; }
    bool tp2_wave_tma_ok(const Tp2PrefillChunk&, int = 0) const noexcept { return false; }
    bool tp2_can_join(const Tp2PrefillChunk*, int, int) const noexcept { return false; }
    bool tp2_join_chunks(const Tp2PrefillChunk*, int, int, const std::function<bool(int)>&, std::string*) { return false; }
    bool tp2_copy_cold(const std::vector<uint16_t>&, int, std::array<const uint8_t*, kNumRoutedExperts>&, std::string*) { return false; }
    bool tp2_keep_w2(int, int, const std::vector<uint16_t>&, std::string*) { return false; }
    bool tp2_start_prestream(int, int, std::string*) { return true; }
    bool tp2_bulk_cold(int, int) const noexcept { return false; }
    int  tp2_prestream_after(int, int) const noexcept { return -1; }
    bool dense_ahead(int, int, std::string*) { return true; }
    bool tp2_groups_for(int) const { return false; }
    bool tp2_launch_groups(int, const int32_t*, std::string*) { return false; }
    void tp2_take_groups(int, Tp2PrefillChunk&) {}
    bool tp2_w2_has_room(int, const Tp2PrefillChunk&) { return false; }
    bool tp2_w2_from_rows(const float*, int, std::string*) { return false; }
    void tp2_trace(char, int, int, int, int, bool) noexcept {}
    void tp2_trace_stage(PfStage, int) noexcept {}
    void tp2_trace_flush() noexcept {}
    int    tp2_wave_pair_cap() const noexcept { return 1 << 20; }
    int    tp2_sweep_max_rows() const noexcept { return 4096; }
    size_t tp2_ticket_words(int rows) const noexcept { return static_cast<size_t>(rows); }
    tp::NvmeOffloadSpec nvme_spec() const noexcept { return tp::NvmeOffloadSpec::for_world(2); }
    void nvme_fault_report(char* out, size_t) const noexcept { out[0] = '\0'; }
    void nvme_offload_on_step_complete(uint64_t) noexcept {}
    void mark_teardown_quarantined() noexcept { quarantined = true; }

    // The caller of the sweep: run_nvme_offload_moe_routed().
    bool run_experts(int layer_id, const uint8_t* d_act_fp8, const uint8_t* d_act_scale, float* d_moe_out, int M, const int32_t* d_num_active,
                     std::string* err_out) {
        const bool use_eid_wave = true, one_w2 = false, run_shared = true;
        const bool late_shared = late_shared_mode_, shared_beside = shared_beside_mode_;
        const int  I_rank = nvme_spec().inter_per_rank;
        const auto finish_shared = [&] { ++finish_shared_calls_; return !fail_finish_shared_; };
#include "sweep_caller.inc"
        return false;
    }

    Weights  the_weights;
    Weights* weights_ = &the_weights;
    struct {
        uint32_t* ring_fault_host = nullptr;
        std::function<void()> abort_transport, poison_ring;
        std::function<bool()> ring_healthy_probe;
        void* tp2_wave_reset = nullptr;
        std::function<bool(bool, bool*, uint32_t, bool)> vote_bool;
        std::function<bool(const void*, void*, size_t, uint32_t)> allgather_host_small;
        std::function<bool(DistributedArgmaxCandidate*, int, uint32_t)> allreduce_argmax;
    } comm_;
    uint32_t comm_seq_ = 0u;
    bool quarantined = false, forward_is_prefill_ = true;
    bool late_shared_mode_ = false, shared_beside_mode_ = false, fail_finish_shared_ = false;
    int  finish_shared_calls_ = 0;
    int  sm_count_ = 48, p16a_work_cap_ = 0;
    FakeStream    main_stream, promo_stream, aux_stream;
    cudaStream_t  stream_ = &main_stream, s_promo_ = &promo_stream, s_aux_ = &aux_stream;
    FakeEvent     bank_ev[2], promo_ev[4];
    cudaEvent_t   tp2_pf_bank_ev_[2] = {&bank_ev[0], &bank_ev[1]}, tp2_promo_ev_[4] = {&promo_ev[0], &promo_ev[1], &promo_ev[2], &promo_ev[3]};
    bool          tp2_promo_open_ = false;

    tp2::cut::PrefillStream       tp2_pf_stream_;
    tp2::Tp2NvmeUringEngine       tp2_prefill_uring_, tp2_uring_;
    tp2::PrefillColdBankController tp2_prefill_ctrl_;
    Proxy                         tp2_proxy_;
    tp2::Tp2DoorbellAbi*          tp2_doorbell_host_ = nullptr;
    std::unique_ptr<tp2::Tp2SplitSlotTable> table = std::make_unique<tp2::Tp2SplitSlotTable>();
    tp2::Tp2SplitSlotTable*       tp2_slot_table_host_ = table.get();
    struct { uint64_t slot_bytes = kSlot; } tp2_pool_backing_;
    uint32_t  gpu_fault = 0u;
    uint32_t *tp2_gpu_fault_host_ = &gpu_fault, *tp2_gpu_fault_dev_ = &gpu_fault;

    bool tp2_pf_prestream_valid_ = false;
    int  tp2_pf_prestream_layer_ = -1, tp2_pf_prestream_bank_ = 0, tp2_pf_end_layer_ = kLayers;
    tp2::PrefillBankHandle tp2_pf_prestream_handle_{};
    uint32_t tp2_prefill_bank_slots_ = kStreamSlots / 2u;
    std::shared_ptr<Trace> tp2_wave_trace_;
    int  tp2_guess_layer_ = -1, tp2_guess_chunks_ = 0;

    uint64_t tp2_early_w13_used_ = 0u, tp2_lone_id_ = 1u, tp2_wave_resets_ = 0u;
    int  tp2_early_w13_rows_ = 0, tp2_few_guesses_rows_ = 0, tp2_seed_beside_rows_ = 0, tp2_prefill_seed_rows_ = 100;
    bool tp2_early_w13_chunk_ = false, tp2_few_guesses_chunk_ = false, tp2_seed_beside_chunk_ = false, tp2_alone_ = true;
    uint32_t tp2_prefill_seed_max_ = 0u;
    tp2_idle::IdleLoad           tp2_idle_{};
    tp2::PrefillRoutingHistogram tp2_prefill_hist_{};
    tp2::NewChatRule             tp2_new_chat_{};
    tp2_ws::Owner                tp2_ws_owner_{};
    struct {
        std::array<bool, kNumRoutedExperts> hold{};
        std::vector<uint16_t>               held;
        std::vector<tp2::PrefillAdmitEntry> seeds;
        int  copies = 0;
        bool cold = false, in_rows = false;
    } tp2_w2_layer_;
    struct { bool on = false; } tp2_group_;

    bool tp2_pf_pipe_ = false, w1w3_pipe_ready_ = false, tp1_block_w2_ = false, tp2_w2_one_fence_ = false;
    tp2_prefill_tma::SlotIndex tp2_pf_slot_index_{};
    std::vector<tp2_prefill_tma::TensorMapBytes> tp2_pf_slot_maps_, tp2_pf_pipe_maps_;
    tp2_prefill_tma::WaveTable *h_tp2_pf_tma_ = nullptr, *d_tp2_pf_tma_ = nullptr;
    Tp2PrefillChunk tp2_join_{};
    std::vector<uint8_t*> tp2_copy_refs_;
    int32_t *d_tp2_join_tab_ = nullptr, *d_tp2_join_expert_rows_ = nullptr;
    float   *d_tp2_join_pair_rw_ = nullptr, *d_moe_out_band_ = nullptr;
    uint8_t *d_tp2_join_pair_slot_ = nullptr;
    int32_t *d_moe_sparse_ei_ = nullptr, *d_moe_num_sparse_ = nullptr, *d_moe_tile_ei_ = nullptr, *d_moe_tile_moff_ = nullptr, *d_moe_num_tiles_ = nullptr;
    void    *d_p16a_work_items_ = nullptr;
    int32_t *d_p16a_num_work_ = nullptr;
    uint32_t *d_tp2_pf_ticket_ = nullptr;

    // Pinned memory and memory of the GPU. The values of a row or pair are 8 bytes each.
    static constexpr size_t kMaxRows = 256u, kE = static_cast<size_t>(kNumRoutedExperts);
    std::vector<int32_t> pin_num = std::vector<int32_t>(1), pin_act = std::vector<int32_t>(kE), pin_offs = std::vector<int32_t>(kE + 1u),
        pin_map = std::vector<int32_t>(3u * kE), pin_sub = std::vector<int32_t>(2u * kTp2MaxWaveLaunches), pin_guess = std::vector<int32_t>(kE * kCsrParallelBlocks * 8u);
    std::vector<const uint8_t*> pin_slots = std::vector<const uint8_t*>(2u * kE), dev_slots = std::vector<const uint8_t*>(2u * kE);
    std::vector<int32_t> dev_num = std::vector<int32_t>(1), dev_act = std::vector<int32_t>(kE), dev_offs = std::vector<int32_t>(kE + 1u),
        dev_map = std::vector<int32_t>(2u * kE), dev_sub = std::vector<int32_t>(2), dev_rows = std::vector<int32_t>(6u * kMaxRows);
    std::vector<uint32_t> dev_ctrs = std::vector<uint32_t>(12);
    std::vector<uint8_t>  dev_pair_slot = std::vector<uint8_t>(6u * kMaxRows);
    std::vector<float>    dev_rw = std::vector<float>(6u * kMaxRows);
    std::vector<uint64_t> dev_in = std::vector<uint64_t>(kMaxRows), dev_inter = std::vector<uint64_t>(6u * kMaxRows), dev_shared = std::vector<uint64_t>(kMaxRows),
        dev_out = std::vector<uint64_t>(kMaxRows), pin_out = std::vector<uint64_t>(kMaxRows);
    int32_t *h_tp2_pf_num_active_ = pin_num.data(), *h_tp2_pf_active_exp_ = pin_act.data(), *h_tp2_pf_expert_offs_ = pin_offs.data(),
        *h_tp2_pf_ei_map_ = pin_map.data(), *h_tp2_pf_num_sub_ = pin_sub.data(), *h_tp2_guess_blk_ = pin_guess.data();
    int32_t *d_active_exp_ = dev_act.data(), *d_expert_offs_ = dev_offs.data(), *d_tp2_pf_ei_map_ = dev_map.data(), *d_tp2_pf_num_sub_ = dev_sub.data(),
        *d_expert_rows_ = dev_rows.data();
    const uint8_t **h_tp2_pf_slot_ptrs_ = pin_slots.data(), **d_tp2_pf_slot_ptrs_ = dev_slots.data();
    uint32_t *d_tp2_work_ctrs_ = dev_ctrs.data();
    uint8_t  *d_pair_slot_ = dev_pair_slot.data(), *d_moe_act_fp8_ = reinterpret_cast<uint8_t*>(dev_inter.data()), *d_moe_act_sc_ = nullptr;
    float    *d_pair_rw_ = dev_rw.data(), *d_shared_out_ = reinterpret_cast<float*>(dev_shared.data());
};
#include "runtime.inc"
#include "poison.inc"
#include "promo.inc"
#include "vote.inc"
} // namespace ds41::runtime
using ds41::runtime::Ds41Tp4Runtime;

// The vote of the cluster mesh that ships, over the wire of this test.
struct Mesh {
    int   world_size_ = 2, rank_ = 0;
    Wire* wire = nullptr;
    const uint32_t* ring_fault = nullptr;
    bool poisoned = false;
    long votes = 0;
    struct { bool direct_mr_active() const { return true; } } ring_proxy_;
    bool ar_gpu_read_pending_ = false, ar_gpu_read_unproven_ = false;
    bool ring_direct_active() const { return true; }
    bool drain_ring_pending(bool, bool) { return *ring_fault == 0u; }
    bool ring_healthy_probe() const { return *ring_fault == 0u; }
    bool retire_ar_gpu_read() { return true; }
    void mark_poisoned() { poisoned = true; }
    void abort_after_vision_fault() { poisoned = true; }
    bool is_active() const { return true; }
    void note_collective_sync() {}
    bool hypercube_allgather_host_small(const void* mine, void* all, size_t bytes, uint32_t seq, bool allow_ring_fault, bool) {
        uint64_t v = 0u;
        REQUIRE(bytes == sizeof(v) && allow_ring_fault);
        std::memcpy(&v, mine, bytes);
        std::vector<uint64_t> other;
        ++votes;
        if (!wire->meet(rank_, Wire::Vote, {v, seq}, other)) return false;
        if (other[1] != seq) violation("the ranks vote with different sequence numbers");
        static_cast<uint64_t*>(all)[rank_]     = v;
        static_cast<uint64_t*>(all)[1 - rank_] = other[0];
        return true;
    }
#include "mesh_vote.inc"
};
struct ds41_engine_t {
    struct { uint32_t rank = 0u; } cfg;
    Mesh cluster;
    Ds41Tp4Runtime tp4_runtime;
    struct {
        bool has_bg_roce_pending_or_incomplete() const noexcept { return false; }
        bool wait_bg_roce_done() noexcept { return true; }
        void request_cancel_nonblocking() noexcept {}
    } engram_store;
    bool fatal_faulted = false, terminal_fault = false;
    uint64_t nvme_offload_step_seq = 0u;
};
bool nvme_offload_active_locked(const ds41_engine_t*) { return true; }
using ds41::planted;
#include "step_vote.inc"

// --- one node ------------------------------------------------------------------------------------------------------------------
enum class Pace { Waits, Runs, Free }; // the GPU has not begun the early work when the fault comes, is in the middle of it, or goes on
struct Plan {
    uint32_t seed  = 0u;
    Fault    kind  = Fault::None;
    int      ranks = 1;  // bit per rank whose drive fails
    int      layer = 1;
    int      after = 0;  // so many commands land well first
    Pace     pace  = Pace::Free;
    bool     early = true, beside = false, few = false;
};
struct Seen { std::atomic<int> waits{0}, runs{0}, over{0}; }; // the early work when a read failed
std::array<Seen, 6> g_seen;

struct Rank {
    int   me;
    Plan  plan;
    Wire& wire;
    ds41::tp2::Tp2HostNumaSlab pool, pad;
    std::vector<uint8_t> resident_store;
    uint8_t* resident = nullptr;
    ds41_engine_t engine;
    Ds41Tp4Runtime& rt = engine.tp4_runtime;
    Drive*   drive = nullptr;
    uint32_t ring_fault = 0u;
    std::mt19937 rng;
    int      layer = 0;        // that runs
    bool     armed = false, failed_read = false;
    int      abort_in = -1;    // turns of the reader until the ring is aborted
    uint64_t early_at = 0u;    // place of the early W1/W3 on the stream, 0: none in this layer
    int      lag = 0;          // events that find no progress
    int      layers_done = 0;  // whose values both ranks have
    bool     turning = false;

    Rank(int r, const Plan& p, Wire& w) : me(r), plan(p), wire(w), rng(p.seed * 2u + static_cast<uint32_t>(r)) {
        g_rank = this;
        REQUIRE(pool.alloc(kStreamSlots * kSlot, true) && pad.alloc(kPage, true));
        auto d = std::make_unique<Drive>(r, p.seed * 7u + static_cast<uint32_t>(r));
        drive = d.get();
        drive->kind = p.kind;
        drive->on_fail = [this] { note_fault(); };
        ds41::tp2::Tp2NvmeEngineConfig c{};
        c.read_ahead_chunk_bytes = 2u * static_cast<uint32_t>(kPage);
        c.read_ahead_chunks      = 8u;
        c.read_ahead_budget      = false;
        c.align_bytes            = 0u;
        REQUIRE(rt.tp2_prefill_uring_.init(c, std::move(d), {{pool.data(), pool.alloc_bytes()}, {pad.data(), pad.alloc_bytes()}}, 1u, pad.data()));
        ds41::tp2::cut::PrefillStream::Config s{};
        for (uint32_t i = 0u; i < kStreamSlots; ++i) s.slots.push_back({pool.bytes_ptr() + i * kSlot, 0u});
        s.slot_bytes  = kSlot;
        s.file_offset = [](uint32_t l, uint16_t e) { return offset_of(l, e); };
        s.wave_done   = [this](uint64_t wave) { return cudaEventQuery(rt.tp2_pf_bank_ev_[wave & 1u]) == cudaSuccess; };
        REQUIRE(rt.tp2_pf_stream_.init(std::move(s), &rt.tp2_prefill_uring_, /*own_thread=*/false));

        resident_store.assign((static_cast<size_t>(kLayers) * kResidents + 1u) * kSlot, 0u);
        resident = resident_store.data() + (kPage - reinterpret_cast<uintptr_t>(resident_store.data()) % kPage);
        rt.tp2_proxy_.table  = rt.tp2_slot_table_host_;
        rt.tp2_proxy_.memory = resident;
        std::mt19937 same(p.seed); // both ranks hold the same experts
        for (int l = 0; l < kLayers; ++l) {
            std::array<uint16_t, kExperts> order{};
            for (size_t e = 0u; e < order.size(); ++e) order[e] = static_cast<uint16_t>(e);
            for (size_t e = order.size(); e > 1u; --e) std::swap(order[e - 1u], order[same() % e]); // the same with every library
            rt.tp2_proxy_.slot_of[static_cast<size_t>(l)].fill(-1);
            for (int i = 0; i < kResidents; ++i) {
                const uint16_t e = order[static_cast<size_t>(i)];
                uint8_t* const to = rt.tp2_proxy_.place(static_cast<uint32_t>(l), i);
                for (uint64_t b = 0u; b < kSlot; b += kPage) {
                    const uint64_t v = file_word(me, offset_of(static_cast<uint32_t>(l), e) + b);
                    std::memcpy(to + b, &v, sizeof(v));
                }
                rt.tp2_proxy_.slot_of[static_cast<size_t>(l)][e] = i;
                rt.tp2_slot_table_host_->hot_slot_ptrs[l][e] = to;
            }
        }
        rt.the_weights.me = r;
        rt.comm_.ring_fault_host = &ring_fault;
        rt.comm_.abort_transport = [this] { wire.abort(); };
        rt.comm_.vote_bool = [this](bool ok, bool* all, uint32_t seq, bool queued) { return engine.cluster.vote_bool_all_ranks(ok, all, seq, queued); };
        rt.tp2_early_w13_rows_   = p.early ? 256 : 0;
        rt.tp2_few_guesses_rows_ = p.few ? 256 : 0;
        rt.tp2_seed_beside_rows_ = p.beside ? 256 : 0;
        rt.tp2_prefill_seed_max_ = 4u;
        engine.cfg.rank = static_cast<uint32_t>(r);
        engine.cluster.rank_ = r;
        engine.cluster.wire = &wire;
        engine.cluster.ring_fault = &ring_fault;
    }

    bool mine() const { return plan.kind != Fault::None && ((plan.ranks >> me) & 1) != 0; }
    bool gpu_idle() const { return rt.main_stream.ops.empty() && rt.promo_stream.ops.empty(); }

    void note_fault() {
        failed_read = true;
        auto& seen = g_seen[static_cast<size_t>(plan.kind)];
        const FakeStream& s = rt.main_stream;
        if (early_at == 0u || s.done >= early_at) ++seen.over;
        else if (s.done + 1u == early_at && s.ops.front().begun) ++seen.runs;
        else ++seen.waits;
    }
    // The early W1/W3 is on the stream: from here on the drive goes wrong, at the pace of the plan.
    void early_launched() {
        early_at = rt.main_stream.pushed;
        if (!armed || !mine() || layer != plan.layer || plan.kind == Fault::Unused) return;
        armed = false;
        if (plan.pace == Pace::Runs) {
            rt.main_stream.run_to(early_at - 1u);
            rt.main_stream.half_step();
        }
        lag = plan.pace == Pace::Free ? 0 : 200;
        if (plan.kind == Fault::Abort) abort_in = plan.after;
        else drive->fail_in = plan.after;
    }
    void reader_turn() {
        if (abort_in >= 0 && abort_in-- == 0) {
            note_fault();
            rt.tp2_prefill_uring_.force_fault(ds41::tp2::NvmeFaultCode::Aborted);
        }
    }

    bool known(const uint8_t* p) const {
        const auto in = [p](const uint8_t* base, uint64_t n) {
            const auto a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(base);
            return a >= b && a < b + n * kSlot && (a - b) % kSlot == 0u;
        };
        return in(pool.bytes_ptr(), kStreamSlots) || in(resident, static_cast<uint64_t>(kLayers) * kResidents);
    }
    // What a kernel finds in a slot. It must be the expert that it computes.
    uint64_t read(const uint8_t* p, int l, int32_t e, bool w2, const char* when) const {
        if (e < 0 || e >= kExperts || !known(p)) {
            violation(std::string("a kernel of layer ") + std::to_string(l) + " has no slot for an expert");
            return 0u;
        }
        uint64_t v[2];
        for (uint64_t i = 0u; i < 2u; ++i) std::memcpy(&v[i], p + ((w2 ? 2u : 0u) + i) * kPage, sizeof(v[i]));
        const uint64_t h = mix(v[0], v[1]);
        if (h != weights_of(me, static_cast<uint32_t>(l), static_cast<uint32_t>(e), w2)) {
            violation(std::string("a slot holds other bytes at the ") + when + " of a kernel of layer " + std::to_string(l));
        }
        return h;
    }

    // One prompt, as forward_tokens() does it. False: no answer.
    bool forward(const Request& q, std::vector<uint64_t>& x) {
        std::string err;
        if (rt.nvme_offload_is_faulted()) return false; // "NVMe offload runtime faulted (fail-closed)"
        const std::vector<int32_t> slots(static_cast<size_t>(q.M), 3);
        std::vector<int32_t> pos(static_cast<size_t>(q.M));
        for (size_t i = 0u; i < pos.size(); ++i) pos[i] = q.pos + static_cast<int32_t>(i);
        rt.tp2_begin_seed_chunk(slots.data(), pos.data(), q.M, true);
        x = first_hidden(q);
        for (layer = 0; layer < kLayers; ++layer) {
            early_at = 0u;
            auto t = std::make_shared<Routing>(route(layer, x));
            auto in = std::make_shared<std::vector<uint64_t>>(x);
            rt.stream_->push({nullptr, [this, t, in] { // attention and router
                std::copy(in->begin(), in->end(), rt.dev_in.begin());
                for (size_t r = 0u; r < in->size(); ++r) rt.dev_shared[r] = shared_value((*in)[r]);
                std::copy(t->active.begin(), t->active.end(), rt.dev_act.begin());
                std::copy(t->offs.begin(), t->offs.end(), rt.dev_offs.begin());
                std::copy(t->rows.begin(), t->rows.end(), rt.dev_rows.begin());
                std::copy(t->slot.begin(), t->slot.end(), rt.dev_pair_slot.begin());
                rt.dev_num[0] = static_cast<int32_t>(t->active.size());
                std::fill(rt.dev_out.begin(), rt.dev_out.end(), 0xBADu);
            }});
            if (layer + 1 < kLayers) { // the guess: the routing of the same rows one layer on, half of it wrong
                auto g = std::make_shared<Routing>(route(layer + 1, x));
                rt.stream_->push({nullptr, [this, g] {
                    std::fill(rt.pin_guess.begin(), rt.pin_guess.end(), 0);
                    for (const int32_t e : g->active) rt.pin_guess[static_cast<size_t>(e)] = 4;
                }});
                rt.tp2_guess_layer_  = layer + 1;
                rt.tp2_guess_chunks_ = 1;
            }
            const bool ok = rt.run_experts(layer, reinterpret_cast<const uint8_t*>(rt.dev_in.data()), nullptr, reinterpret_cast<float*>(rt.dev_out.data()),
                                           q.M, rt.dev_num.data(), &err);
            if (!ok) {
                if (early_at != 0u && !rt.quarantined && !gpu_idle()) violation("the sweep has failed and returns while the GPU still works");
                return false;
            }
            if (!rt.join_tp2_promo(&err)) return false;
            if (armed && mine() && plan.kind == Fault::Unused && layer + 1 == kLayers) {
                armed = false;
                note_fault();
                REQUIRE(rt.tp2_pf_stream_.start_unused_read_that_fails(layer, static_cast<uint16_t>(unused(*t))));
            }
            cudaMemcpyAsync(rt.pin_out.data(), rt.dev_out.data(), static_cast<size_t>(q.M) * 8u, cudaMemcpyDeviceToHost, rt.stream_);
            cudaStreamSynchronize(rt.stream_);
            const std::vector<uint64_t> mine_out(rt.pin_out.begin(), rt.pin_out.begin() + q.M);
            if (mine_out != experts_of(me, layer, x)) violation("wrong values of a layer go on");
            std::vector<uint64_t> other;
            if (!wire.meet(me, Wire::Layer, mine_out, other)) {
                ring_fault = 1u; // the peer has closed the transport
                return false;
            }
            ++layers_done;
            x = next_hidden(x, mine_out, other);
        }
        return rt.finish_tp2_prefill_reads(&err);
    }
    static int32_t unused(const Routing& t) {
        int32_t e = 0;
        while (std::binary_search(t.active.begin(), t.active.end(), e)) ++e;
        return e;
    }
    // One step of the engine. True: the answer goes out.
    bool step(const Request& q, std::vector<uint64_t>& x) {
        if (engine.fatal_faulted) return false;
        const bool ok = forward(q, x);
        return nvme_offload_fault_vote_locked(&engine, ok);
    }
    // The end of the process. Nothing waits for the GPU here that the runtime has promised to be idle.
    ~Rank() {
        if (!rt.nvme_offload_is_faulted() || early_at == 0u) { // as the teardown of the runtime does
            cudaStreamSynchronize(rt.stream_);
            cudaStreamSynchronize(rt.s_promo_);
        }
        rt.tp2_pf_stream_.shutdown();
        if (!rt.tp2_prefill_uring_.is_faulted() && drive->in_flight() != 0u) violation("the drive still writes into slots that are given back");
        std::memset(pool.data(), 0xA5, kStreamSlots * kSlot); // somebody else has the memory now
        std::fill(resident_store.begin(), resident_store.end(), uint8_t{0xA5});
        std::fill(rt.pin_map.begin(), rt.pin_map.end(), 0x5A5A5A5A);
        cudaStreamSynchronize(rt.stream_);
        cudaStreamSynchronize(rt.s_promo_);
        g_rank = nullptr;
    }
};

void reads_go_on() {
    Rank* const r = g_rank;
    if (!r || r->turning) return;
    r->turning = true;
    r->reader_turn();
    r->rt.tp2_pf_stream_.pump();
    r->turning = false;
}
int cudaEventQuery(cudaEvent_t e) {
    if (!e->on || e->on->done >= e->at) return 0;
    Rank* const r = g_rank;
    if (r->lag > 0) { --r->lag; return 1; }
    for (uint32_t n = r->rng() % 4u; n > 0u && !e->on->ops.empty(); --n) e->on->half_step();
    return e->on->done >= e->at ? 0 : 1;
}

int put_w13(const Launch& l, cudaStream_t s) {
    Rank* const r = g_rank;
    const int layer = r->layer;
    const auto each = [=](const auto& f) {
        const int n = *l.count;
        for (int i = 0; i < n; ++i) {
            const int32_t ei = l.map ? l.map[i] : i;
            if (ei < 0 || ei >= kExperts) return violation("a wave reads a bad place of the expert map");
            const int32_t e = l.active[ei];
            f(ei, e, e >= 0 && e < kExperts ? l.slots[e] : nullptr);
        }
    };
    s->push({[=] { each([&](int32_t, int32_t e, const uint8_t* p) { (void)r->read(p, layer, e, false, "start"); }); },
             [=] {
                 each([&](int32_t ei, int32_t e, const uint8_t* p) {
                     const uint64_t w = r->read(p, layer, e, false, "end");
                     for (int32_t at = l.offs[ei]; at < l.offs[ei + 1]; ++at) {
                         const uint64_t v = act_value(reinterpret_cast<const uint64_t*>(l.in)[l.rows[at]], w, static_cast<uint32_t>(e));
                         reinterpret_cast<uint64_t*>(l.act)[at] = v;
                     }
                 });
             }});
    if (l.map == r->rt.d_tp2_pf_ei_map_ && r->early_at == 0u && r->rt.tp2_early_w13_chunk_) r->early_launched();
    reads_go_on();
    return 0;
}
int put_w2(const Launch& l, cudaStream_t s) {
    Rank* const r = g_rank;
    const int layer = r->layer;
    s->push({[=] { for (int i = 0; i < l.n; ++i) (void)r->read(l.slots[l.active[i]], layer, l.active[i], true, "start"); },
             [=] {
                 for (int i = 0; i < l.n; ++i) {
                     const uint64_t w = r->read(l.slots[l.active[i]], layer, l.active[i], true, "end");
                     for (int32_t at = l.offs[i]; at < l.offs[i + 1]; ++at) {
                         const int32_t row = l.rows[at];
                         const uint32_t k = l.pair_slot[at];
                         auto* const out = reinterpret_cast<uint64_t*>(l.out);
                         const uint64_t sum = k == 0u ? reinterpret_cast<const uint64_t*>(l.shared)[row] : out[row];
                         out[row] = add_value(sum, reinterpret_cast<const uint64_t*>(l.act)[at], w, k);
                     }
                 }
             }});
    reads_go_on();
    return 0;
}
int put_copy(uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t s) {
    auto before = std::make_shared<std::vector<uint8_t>>();
    s->push({[=] { before->assign(src, src + bytes); },
             [=] {
                 if (std::memcmp(before->data(), src, bytes) != 0) violation("a slot changed under the copy of an expert that stays");
                 std::memcpy(dst, src, bytes);
             }});
    return 0;
}
int put_discard(cudaStream_t s) {
    Rank* const r = g_rank;
    s->push({nullptr, [r] { std::fill(r->rt.dev_inter.begin(), r->rt.dev_inter.end(), 0xDEADu); }});
    return 0;
}

// --- the runs ------------------------------------------------------------------------------------------------------------------
struct End { // of one rank
    bool faulted = false, terminal = false, poisoned = false, refused = true, failed_read = false;
    std::vector<bool> answered;
    int      layers = 0;
    int      shared_calls = 0;
    uint32_t seq    = 0u;
    uint64_t early  = 0u;
};
// `fault_at`: the request in which the plan strikes, -1 for none.
std::array<End, 2> run(const Plan& p, const std::vector<Request>& requests, int fault_at,
                       bool late_shared = false, bool shared_beside = false, bool fail_shared = false) {
    Wire wire;
    std::array<End, 2> end;
    std::vector<std::vector<uint64_t>> want;
    for (const auto& q : requests) want.push_back(answer(q));
    const auto node = [&](int me) {
        {
            Rank r(me, p, wire);
            r.rt.late_shared_mode_ = late_shared;
            r.rt.shared_beside_mode_ = shared_beside;
            r.rt.fail_finish_shared_ = fail_shared;
            End& e = end[static_cast<size_t>(me)];
            for (size_t i = 0u; i < requests.size(); ++i) {
                r.armed = static_cast<int>(i) == fault_at;
                const bool     was = r.engine.fatal_faulted;
                const uint64_t ops = r.rt.main_stream.pushed;
                std::vector<uint64_t> x;
                const bool ok = r.step(requests[i], x);
                if (ok && x != want[i]) violation("a request got a wrong answer");
                if (was && (ok || r.rt.main_stream.pushed != ops)) violation("a faulted node took the next request");
                e.answered.push_back(ok);
            }
            // Below the engine the runtime of the damaged node refuses as well.
            std::vector<uint64_t> x;
            if (r.failed_read) e.refused = !r.forward(requests[0], x) && x.empty();
            e.faulted  = r.engine.fatal_faulted;
            e.terminal = r.engine.terminal_fault;
            e.poisoned = r.engine.cluster.poisoned;
            e.layers   = r.layers_done;
            e.shared_calls = r.rt.finish_shared_calls_;
            e.seq      = r.rt.comm_seq_;
            e.early    = r.rt.tp2_early_w13_used_;
            e.failed_read = r.failed_read;
        }
        wire.go_home(me);
    };
    std::thread other(node, 1);
    node(0);
    other.join();
    if (end[0].answered != end[1].answered || end[0].faulted != end[1].faulted || end[0].terminal != end[1].terminal || end[0].poisoned != end[1].poisoned ||
        end[0].layers != end[1].layers || end[0].seq != end[1].seq) {
        violation("the two ranks do not end alike");
    }
    if (!end[0].refused || !end[1].refused) violation("the runtime of a damaged node took the next request");
    if (end[0].early != end[1].early) violation("only one rank started W1/W3 early");
    return end;
}

// Request 0 is good, 1 meets the fault, 2 is refused. Then both nodes start again and answer 1 and 2. True if a read failed.
bool fault_and_restart(const Plan& p) {
    const std::vector<Request> q = {{p.seed + 1000u, 130, 4096}, {p.seed + 2000u, 100 + static_cast<int>(p.seed * 13u % 150u), 700}, {p.seed + 3000u, 160, 9000}};
    const auto end = run(p, q, 1);
    const bool hit = end[0].failed_read || end[1].failed_read;
    for (const End& e : end) {
        if (!e.answered[0]) violation("a request in front of the fault got no answer");
        if (hit && (e.answered[1] || e.answered[2] || !e.faulted || !e.terminal)) violation("a pass with a failed read gave an answer, or the node goes on");
        if (!hit && (!e.answered[1] || !e.answered[2] || e.faulted)) violation("a node stopped without a fault");
    }
    const auto again = run(p, {q[1], q[2]}, -1);
    for (const End& e : again) {
        if (!e.answered[0] || !e.answered[1] || e.faulted || (p.early && e.early == 0u)) violation("a request after the restart got no answer");
    }
    return hit;
}

std::vector<Plan> plans(uint32_t seeds) {
    std::vector<Plan> all;
    for (uint32_t s = 1u; s <= seeds; ++s) {
        for (const Fault kind : {Fault::Error, Fault::Cancelled, Fault::Short, Fault::Abort}) {
            for (const Pace pace : {Pace::Waits, Pace::Runs, Pace::Free}) {
                const uint32_t n = static_cast<uint32_t>(all.size());
                all.push_back({s * 100u + n, kind, 1 + static_cast<int>((n + s) % 3u), static_cast<int>((n / 2u + s) % kLayers), static_cast<int>(n * 5u % 11u), pace, true,
                               (n + s) % 2u != 0u, (n / 3u + s) % 2u != 0u});
            }
        }
        all.push_back({s * 100u + 77u, Fault::Unused, 1 + static_cast<int>(s % 2u), kLayers - 1, 0, Pace::Free, true, s % 2u != 0u, false});
    }
    return all;
}

int main() {
    // The vote and the runtime report every fault, hundreds of times here.
    REQUIRE(std::getenv("DS41_PREFILL_STREAM_WAVE") == nullptr);
    if (!std::getenv("EARLY_FAULT_LOUD")) REQUIRE(std::freopen("/dev/null", "w", stderr) != nullptr);
    const auto check = [](const char* what) {
        if (g_found.empty()) return;
        std::printf("FAIL %s: %s\n", what, g_found.c_str());
        std::exit(1);
    };

    // No fault: the answers are right with and without the early launch, and the switch does something.
    for (uint32_t s = 1u; s <= 8u; ++s) {
        for (const bool early : {false, true}) {
            Plan p{};
            p.seed = s; p.early = early; p.beside = s % 2u != 0u; p.few = s % 4u > 1u;
            const auto end = run(p, {{s, 100, 50}, {s + 50u, 250, 800}, {s + 90u, 170, 2000}}, -1);
            for (const End& e : end) if (e.faulted || (e.early > 0u) != early) violation("a run without a fault");
        }
    }
    check("without a fault");

    // Late shared completion (CSR-before-shared path in sweep_caller.inc): bit-exact answers and fail-closed on shared error.
    for (const bool beside : {false, true}) {
        Plan p{};
        p.seed = 42u; p.early = false; p.beside = false; p.few = false;
        const auto ok_end = run(p, {{42u, 100, 50}, {92u, 170, 800}}, -1, /*late_shared=*/true, beside, /*fail_shared=*/false);
        for (const End& e : ok_end) {
            if (e.faulted || !e.answered[0] || !e.answered[1] || e.shared_calls != 2 * kLayers) {
                violation("late_shared normal run failed or miscounted finish_shared");
            }
        }
        const auto fail_end = run(p, {{42u, 100, 50}}, -1, /*late_shared=*/true, beside, /*fail_shared=*/true);
        for (const End& e : fail_end) {
            if (e.answered[0] || e.shared_calls != 1) {
                violation("late_shared failed finish_shared did not fail closed immediately");
            }
        }
    }
    check("late_shared");

    const auto all = plans(10u);
    int hits = 0;
    for (const Plan& p : all) {
        hits += fault_and_restart(p);
        check(kFaultName[static_cast<size_t>(p.kind)]);
    }
    for (const Fault kind : {Fault::Error, Fault::Cancelled, Fault::Short, Fault::Abort}) {
        const Seen& s = g_seen[static_cast<size_t>(kind)];
        std::printf("%-18s early work waiting %d, running %d, over %d\n", kFaultName[static_cast<size_t>(kind)], s.waits.load(), s.runs.load(), s.over.load());
        if (s.waits.load() < 3 || s.runs.load() < 3) { std::printf("FAIL the fault did not meet the early work\n"); return 1; }
    }
    if (hits * 10 < static_cast<int>(all.size()) * 9) { std::printf("FAIL only %d of %zu plans had a fault\n", hits, all.size()); return 1; }

    // Faults planted in the cut code. The same runs must find every one of them.
    constexpr const char* kPlanted[] = {"", "a failed sweep does not wait for the early work", "a failed stream counts as the end of the layer",
        "a failing rank does not wake the other one", "a slot comes back when its wave starts", "a failed read counts as landed",
        "a rank trusts its own verdict only", "the early launch shares its pinned count with the next wave"};
    for (int k = 1; k < static_cast<int>(std::size(kPlanted)); ++k) {
        ds41::g_planted = k;
        size_t n = 0u;
        for (; n < all.size() && g_found.empty(); ++n) (void)fault_and_restart(all[n]);
        std::printf("planted %d, %s: %s (run %zu)\n", k, kPlanted[k], g_found.empty() ? "NOT FOUND" : g_found.c_str(), n);
        if (g_found.empty()) return 1;
        g_found.clear();
    }
    std::printf("PASS test_tp2_early_fault_host (%d of %zu faults struck)\n", hits, all.size());
    return 0;
}
