// tests/test_tp2_early_promote_gpu.cu - DS41_TP2_EARLY_PROMOTE on one GB10, for the expert widths of one and two ranks.
//
// 1. Early kernel + promotion kernel write the bytes that the promotion kernel writes alone, into raw and compact slots,
//    and from staging slots of a compact experts file.
//    The W2 block of the staging slots and both completion words arrive only after the early kernel is done. The W2
//    part of the resident slots is checked in between.
// 2. Without the word of the proxy (`early_promo_seq`) the early kernel writes nothing and the promotion writes all.
// 3. A fault keeps both from publishing, also one that comes between the wait for W2 and the promotion.
// 4. The launchers refuse the copies without one of the words they read.
// 5. The copies take their orders from the wait kernels in front of them. A graph replays the four with other orders each
//    time: how many, which experts, from where and to which slots. Without a wait for this request nothing is copied, and
//    the fault word tells.
// 6. DS41_TP2_PROMO_IN_WAIT: a layer holds its second half back. Layers without misses leave it alone, the next one with
//    misses writes the same bytes and publishes, also after the proxy has written the records of its own request. Alone
//    and in a graph. A fault in between keeps it from publishing.
// 7. The same with the next request behind it, all from graphs, as when a new batch shape finds the graph of layer 0 in the
//    cache and gets a new one for the layers behind it. Without the copies of 6 in that second graph the orders of the
//    first request are lost: its experts are never published, and the proxy is told that they are.
// 8. DS41_TP1_ROTATE_SLOTS: some records move an expert that is resident. Its kernel copies those and nothing else, before a
//    byte of the drive is there. Its old slot is overwritten afterwards: the kernels behind the waits must not copy it
//    again. Without the word of the proxy, with a fault or without that kernel they copy it with the rest.
// Then the times of the two halves, per expert, for several grids.
//
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_split_moe.cuh"
#include "tp2_quiesce.hpp"
#include "ds41_tp2_ws_loan.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace sp = ds41::tp2_split_moe;
using namespace ds41::tp2;

#define CHECK_CUDA(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

constexpr int kExperts = 5;
constexpr uint32_t kLayer = 7u;

enum class Form { kRaw, kCompactSlots, kCompactFile };

struct Rig {
    size_t           raw, slot, stride, off_w2; // raw blob, blob of the file, resident slot, second block of the blob
    CompactSlotLayout l;
    bool             compact, file;
    cudaStream_t     s{};
    uint8_t *        blobs{}, *stored{}, *staging{}, *resident{}, *cells{}; // cells: drive-writable slots, as resident ones
    Tp2DoorbellAbi*  db{};
    const uint8_t ** tables{}, **hot{}, **cold{}; // hot: the row of kLayer in `tables`, as `ids` in `id_tables`
    int32_t *        id_tables{}, *ids{}, *cold_ids{};
    uint64_t*        d_req{};
    uint32_t *       d_wait{}, *d_fault{}, *d_ctr{};
    sp::PromoOrders* d_orders{};
    int32_t *        d_eids{}, *d_nc{};

    Rig(int inter, Form form) : compact(form != Form::kRaw), file(form == Form::kCompactFile) {
        const auto g = ds41::tp::make_offload_blob_offsets(inter);
        l      = compact_slot_layout(g);
        raw    = g.slot_bytes;
        slot   = file ? l.stride_bytes : raw;
        stride = compact ? l.stride_bytes : raw;
        off_w2 = file ? l.off_w2 : g.off_w2;
        CHECK_CUDA(cudaStreamCreate(&s));
        blobs = static_cast<uint8_t*>(std::malloc(kExperts * raw));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&staging), kExperts * slot, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&resident, kExperts * stride));
        if (file) CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&cells), kExperts * stride, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&db), sizeof(*db), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&tables), (kLayer + 1) * 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&id_tables), (kLayer + 1) * 384 * 4, cudaHostAllocDefault));
        std::fill(tables, tables + (kLayer + 1) * 384, nullptr);
        std::fill(id_tables, id_tables + (kLayer + 1) * 384, -1);
        hot = tables + kLayer * 384;
        ids = id_tables + kLayer * 384;
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&cold), 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&cold_ids), 384 * 4, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_req, 8));
        CHECK_CUDA(cudaMalloc(&d_wait, 4));
        CHECK_CUDA(cudaMalloc(&d_ctr, sp::kTp2PromoCtrWords * 4));
        CHECK_CUDA(cudaMalloc(&d_orders, sizeof(*d_orders)));
        CHECK_CUDA(cudaMemset(d_orders, 0, sizeof(*d_orders)));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&d_fault), 4, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_eids, 384 * 4));
        CHECK_CUDA(cudaMalloc(&d_nc, 4));
        CHECK_CUDA(cudaMemset(d_ctr, 0, sp::kTp2PromoCtrWords * 4));
        std::mt19937_64 rng(inter);
        for (size_t i = 0; i < kExperts * raw / 8; ++i) reinterpret_cast<uint64_t*>(blobs)[i] = rng();
        // As in the real weights: most scale rows span at most 3, one in 200 is wide.
        for (int e = 0; e < kExperts; ++e) {
            for (uint32_t r = 0; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                const bool wide = rng() % 200 == 0;
                const unsigned base = 100 + rng() % 20;
                for (uint32_t k = 0; k < at.blocks; ++k) blobs[e * raw + at.raw + k] = uint8_t(base + rng() % (wide ? 12 : 4));
            }
        }
        stored = blobs;
        if (!file) return;
        stored = static_cast<uint8_t*>(std::calloc(kExperts, slot));
        for (int e = 0; e < kExperts; ++e) {
            CHECK(write_resident_slot(make_slot_ref(stored + e * slot, true), blobs + e * raw, raw,
                                      [](uint8_t* d, const uint8_t* p, size_t n) { std::memcpy(d, p, n); return true; }));
        }
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    ~Rig() {
        CHECK_CUDA(cudaStreamSynchronize(s));
        CHECK_CUDA(cudaStreamDestroy(s));
        for (void* p : {static_cast<void*>(staging), static_cast<void*>(cells), static_cast<void*>(db), static_cast<void*>(tables),
                        static_cast<void*>(id_tables), static_cast<void*>(cold), static_cast<void*>(cold_ids), static_cast<void*>(d_fault)}) {
            if (p != nullptr) CHECK_CUDA(cudaFreeHost(p));
        }
        for (void* p : {static_cast<void*>(resident), static_cast<void*>(d_req), static_cast<void*>(d_wait), static_cast<void*>(d_ctr),
                        static_cast<void*>(d_orders), static_cast<void*>(d_eids), static_cast<void*>(d_nc)}) {
            if (p != nullptr) CHECK_CUDA(cudaFree(p));
        }
        if (stored != blobs) std::free(stored);
        std::free(blobs);
    }
    uint8_t* src(int e) { return make_slot_ref(staging + e * slot, file); }
    uint8_t* ref(int e) { return make_slot_ref(resident + e * stride, compact); }
    uint8_t* cell(int e) { return make_slot_ref(cells + e * stride, compact); }
    uint32_t moving = 0u; // bit i: promotion i is a resident expert that moves from its cell
    bool moves(int i) const { return moving >> i & 1u; }

    // Promotion `i` of a request names expert `eid(i)`, takes blob `from(i)` and writes slot `to(i)`. Every `turn` differs.
    int turn = 0;
    int eid(int i) const { return 40 + 8 * turn + i; }
    int from(int i) const { return (i + turn) % kExperts; }
    int to(int i) const { return (i + 3 * turn) % kExperts; }
    // The expert that the drive reads for promotion `i`. If that one is a resident expert that moves, a second one: it stays
    // where it is read, in slot `home(i)` from then on, and the proxy publishes it, not the GPU.
    int miss(int i) const { return moves(i) ? eid(i) + 110 : eid(i); }
    int home(int i) const { return 20 + from(i); }
    int in_use = 0; // promotions of the last request
    // The blob that the drive puts into a staging slot. The second expert has another one than the expert that moves.
    int landing(int staged) const { return moves((staged + kExperts - turn % kExperts) % kExperts) ? (staged + 1) % kExperts : staged; }
    void arm(uint64_t seq, bool early_word, int n = kExperts) {
        db->reset();
        *d_fault = 0u;
        for (int e = 0; e < 384; ++e) { hot[e] = cold[e] = nullptr; ids[e] = cold_ids[e] = -1; }
        in_use = n;
        int32_t eids[kExperts];
        for (int i = 0; i < kExperts; ++i) {
            eids[i] = miss(i);
            cold[miss(i)] = src(from(i));
            cold_ids[miss(i)] = from(i);
            if (moves(i) && i < n) { hot[eid(i)] = cell(from(i)); ids[eid(i)] = home(i); }
            db->out_promotions[i] = Tp2PromotionRecord{kLayer, uint16_t(eid(i)), moves(i) ? kTp2PromotionOfResident : int16_t(from(i)), to(i), -1,
                                                       moves(i) ? cell(from(i)) : src(from(i)), ref(to(i))};
        }
        if (moving != 0u) std::memcpy(cells, stored, kExperts * stride);
        const uint32_t one = 1u;
        const int32_t  nc  = n;
        db->out_num_promotions = static_cast<uint32_t>(n);
        if (early_word) db->early_promo_seq = seq;
        db->w13_done_seq = seq; // W2 is still on its way, see w2_done()
        CHECK_CUDA(cudaMemcpy(d_req, &seq, 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wait, &one, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eids, eids, sizeof(eids), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(resident, 0xEE, kExperts * stride));
    }
    // One more request behind the last one, with the experts of the next turn: tables and slots stay as they are.
    void more(uint64_t seq, int n) {
        ++turn;
        int32_t eids[kExperts];
        for (int i = 0; i < n; ++i) {
            eids[i] = eid(i);
            cold[eid(i)] = src(from(i));
            cold_ids[eid(i)] = from(i);
            db->out_promotions[i] = Tp2PromotionRecord{kLayer, uint16_t(eid(i)), int16_t(from(i)), to(i), -1, src(from(i)), ref(to(i))};
        }
        const int32_t nc = n;
        in_use = n;
        db->out_num_promotions = static_cast<uint32_t>(n);
        db->early_promo_seq = db->w13_done_seq = seq;
        w2_done(seq);
        CHECK_CUDA(cudaMemcpy(d_req, &seq, 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eids, eids, n * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, 4, cudaMemcpyHostToDevice));
    }
    // The bytes of the first (W13) or second (W2) block of every staging slot arrive.
    void land(bool w2) {
        const size_t off = w2 ? off_w2 : 0, n = w2 ? slot - off_w2 : off_w2;
        for (int e = 0; e < kExperts; ++e) std::memcpy(staging + e * slot + off, stored + landing(e) * slot + off, n);
    }
    void w2_done(uint64_t seq) {
        for (int i = 0; i < in_use; ++i) if (moves(i)) { hot[miss(i)] = src(from(i)); ids[miss(i)] = home(i); }
        db->out_promo_seq = db->done_seq = seq;
    }
    void early(int grid, bool wait = true, bool skip_if_complete = false, bool idle = false) {
        if (wait) CHECK_CUDA(sp::launch_tp2_wait_cold_w13(db, d_req, d_wait, d_nc, d_fault, s, 1000u, nullptr, nullptr, nullptr, nullptr, d_orders, skip_if_complete));
        (idle ? sp::rt_tp2_promote_w13_early_kernel<true> : sp::rt_tp2_promote_w13_early_kernel<false>)<<<grid, 256, 0, s>>>(db, d_req, d_wait, d_orders, d_ctr, kLayer, slot);
        CHECK_CUDA(cudaGetLastError());
    }
    void movers(int grid, uint32_t max_spins = 1000u, bool idle = false) {
        (idle ? sp::rt_tp2_wait_movers_kernel<true> : sp::rt_tp2_wait_movers_kernel<false>)<<<1, 32, 0, s>>>(db, d_req, d_wait, d_fault, max_spins, d_orders);
        (idle ? sp::rt_tp2_copy_movers_kernel<true> : sp::rt_tp2_copy_movers_kernel<false>)<<<grid, 256, 0, s>>>(db, d_req, d_wait, d_orders, kLayer, slot);
        CHECK_CUDA(cudaGetLastError());
    }
    bool movers_done(uint64_t seq) {
        sp::PromoOrders o;
        CHECK_CUDA(cudaMemcpy(&o, d_orders, sizeof(o), cudaMemcpyDeviceToHost));
        CHECK(o.mover_ctas == 0u);
        return o.moved == seq;
    }
    // Slot to(i) holds its expert if `done` says so for i, else nothing was written there.
    void check_some(uint32_t done) {
        const auto got = slots();
        for (int i = 0; i < kExperts; ++i) {
            const uint8_t* const g = got.data() + to(i) * stride;
            if (done >> i & 1u) CHECK(std::memcmp(g, stored + from(i) * slot, slot) == 0);
            else CHECK(std::all_of(g, g + stride, [](uint8_t b) { return b == 0xEE; }));
        }
    }
    // The launchers refuse the copies without one of the words they need, before they launch anything.
    void check_launcher_refuses() {
        for (int missing = 0; missing < 6; ++missing) {
            const auto has = [&](int i, auto* p) { return i == missing ? nullptr : p; };
            CHECK(sp::launch_tp2_decode_phase_b_cold_pipelined(
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_nc, cold, nullptr, nullptr,
                      nullptr, nullptr, has(0, db), has(1, d_req), has(2, d_wait), has(3, d_fault), 1, 4096,
                      l.raw.inter_per_rank, 48, s, 1000u, nullptr, nullptr, nullptr,
                      {has(4, d_ctr), kLayer, slot, 16, has(5, d_orders)}) == cudaErrorInvalidValue);
            CHECK(cudaStreamQuery(s) == cudaSuccess);
        }
        CHECK(sp::launch_tp2_promote_staging_to_resident(db, d_req, d_wait, d_fault, hot, cold, d_ctr, kLayer, s, slot, 16) ==
              cudaErrorInvalidValue);
        CHECK(cudaStreamQuery(s) == cudaSuccess);
    }
    void wait_w2() {
        CHECK_CUDA(sp::launch_tp2_wait_cold(db, d_req, d_wait, d_nc, d_fault, s, 1000u, nullptr, nullptr, nullptr, nullptr, d_orders));
    }
    void promote(int grid, bool early_w13, uint32_t* fault = nullptr, bool wait = true, bool hold = false, bool idle = false) {
        if (wait) wait_w2();
        CHECK_CUDA(sp::launch_tp2_promote_staging_to_resident(db, d_req, d_wait, fault ? fault : d_fault, hot, cold, d_ctr, kLayer, s, slot,
                                                              grid, ids, cold_ids, d_eids, d_nc, nullptr, 0, nullptr, 0, early_w13, d_orders, hold, idle));
    }
    // What a layer holds back. `only_if`: at the start of a layer that misses experts if *d_wait says so, else at the end of a pass.
    void held(int grid, bool only_if) {
        CHECK_CUDA(sp::launch_tp2_promote_held(db, only_if ? d_wait : nullptr, d_fault, tables, id_tables, d_ctr, slot, grid, d_orders, s));
    }
    void set_wait(uint32_t misses) { CHECK_CUDA(cudaMemcpy(d_wait, &misses, 4, cudaMemcpyHostToDevice)); }
    bool holds() {
        sp::PromoOrders o;
        CHECK_CUDA(cudaMemcpy(&o, d_orders, sizeof(o), cudaMemcpyDeviceToHost));
        return o.held;
    }
    // The layer is done, its buffers are not released, and no split sees its experts yet.
    bool held_back(int n = kExperts) {
        return holds() && db->promo_done_seq == 0u && db->fault == 0u && std::count(tables, tables + (kLayer + 1) * 384, nullptr) == (kLayer + 1) * 384 &&
               std::count(cold, cold + 384, nullptr) == 384 - (kExperts - n) && std::all_of(cold + eid(0), cold + eid(n), [](const uint8_t* p) { return p == nullptr; });
    }
    bool ids_right(int n = kExperts) {
        for (int i = 0; i < n; ++i) if (ids[eid(i)] != to(i)) return false;
        return std::count(id_tables, id_tables + (kLayer + 1) * 384, -1) == int((kLayer + 1) * 384) - n;
    }
    std::vector<uint8_t> slots() {
        std::vector<uint8_t> v(kExperts * stride);
        CHECK_CUDA(cudaMemcpy(v.data(), resident, v.size(), cudaMemcpyDeviceToHost));
        return v;
    }
    bool counters_clear() {
        std::vector<uint32_t> v(sp::kTp2PromoCtrWords);
        CHECK_CUDA(cudaMemcpy(v.data(), d_ctr, v.size() * 4, cudaMemcpyDeviceToHost));
        for (uint32_t x : v) if (x != 0u) return false;
        return true;
    }
    bool published(uint64_t seq, int n = kExperts) {
        int movers = 0;
        for (int i = 0; i < n; ++i) {
            if (hot[eid(i)] != ref(to(i)) || ids[eid(i)] != to(i) || cold[miss(i)] != nullptr || cold_ids[miss(i)] != -1) return false;
            if (!moves(i)) continue;
            ++movers;
            if (hot[miss(i)] != src(from(i)) || ids[miss(i)] != home(i)) return false;
            if (std::memcmp(staging + from(i) * slot, stored + ((from(i) + 1) % kExperts) * slot, slot) != 0) return false;
        }
        if (std::count(hot, hot + 384, nullptr) != 384 - n - movers || std::count(ids, ids + 384, -1) != 384 - n - movers) return false;
        return db->promo_done_seq == seq && db->fault == 0u;
    }
    // After the early half: W2 and its scales are as before the launch.
    void check_w2_untouched(const std::vector<uint8_t>& got) {
        const auto same = [](const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) if (p[i] != 0xEE) return false; return true; };
        for (int e = 0; e < kExperts; ++e) {
            const uint8_t* const g = got.data() + e * stride;
            if (!compact) { CHECK(same(g + l.raw.off_w2, slot - l.raw.off_w2)); continue; }
            CHECK(same(g + l.off_w2, l.raw.w2_bytes));
            if (file) continue; // the first block brings the packed scales of W2 along
            for (uint32_t r = 2u * l.rows_w13; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                CHECK(same(g + l.off_s1 + at.packed, 1u + (at.blocks + 3u) / 4u));
            }
        }
    }
    // Reads every scale row and weight back, so that the order in which wide rows took their place does not matter.
    void check_slots(const std::vector<uint8_t>& got, int n = kExperts, bool others_empty = true) {
        for (int i = n; others_empty && i < kExperts; ++i) for (size_t k = 0; k < stride; ++k) CHECK(got[to(i) * stride + k] == 0xEE);
        for (int i = 0; i < n; ++i) {
            const int            e = from(i);
            const uint8_t* const b = blobs + e * raw;
            const uint8_t* const g = got.data() + to(i) * stride;
            if (!compact || file) CHECK(std::memcmp(g, stored + e * slot, slot) == 0);
            if (!compact) continue;
            CHECK(std::memcmp(g, b, l.off_s1) == 0);
            CHECK(std::memcmp(g + l.off_w2, b + l.raw.off_w2, l.raw.w2_bytes) == 0);
            for (uint32_t r = 0; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                const uint8_t* row = g + l.off_s1 + at.packed;
                const uint8_t* wide = row[0] == 0xFFu && row[1] != 0u ? g + l.off_wide + 4u * (row[2] | (row[3] << 8)) : nullptr;
                for (uint32_t k = 0; k < at.blocks; ++k) {
                    const unsigned v = wide ? wide[k] : row[0] + ((row[1 + k / 4] >> (2 * (k % 4))) & 3u);
                    CHECK(v == b[at.raw + k]);
                }
            }
        }
    }
};

void check_idle_moves() {
    Rig r(2304, Form::kCompactFile);
    constexpr int grid = sp::IdleMoves::kBlocks;
    r.moving = 7u;
    auto prepare = [&](uint64_t seq, bool idle) {
        r.arm(seq, true);
        r.land(false);
        r.land(true);
        r.w2_done(seq);
        if (idle) for (int i : {0, 2}) r.db->out_promotions[i].staging_slot = kTp2ParkedResident;
    };
    prepare(1, false);
    r.movers(grid);
    r.early(grid);
    r.promote(grid, true);
    CHECK_CUDA(cudaStreamSynchronize(r.s));
    CHECK(r.published(1));
    const auto want = r.slots();

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
    r.movers(grid, 1000u, true);
    r.early(grid, true, false, true);
    r.promote(grid, true, nullptr, true, false, true);
    CHECK_CUDA(cudaStreamEndCapture(r.s, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    const auto drain = [&] {
        sp::rt_tp2_drain_idle_kernel<<<grid, 256, 0, r.s>>>(r.db, r.d_fault, r.d_orders, r.slot, r.tables, r.id_tables);
        CHECK_CUDA(cudaStreamSynchronize(r.s));
    };
    for (uint64_t seq : {2u, 4u, 6u}) {
        prepare(seq, true);
        CHECK_CUDA(cudaGraphLaunch(exec, r.s));
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        CHECK(r.db->promo_done_seq == seq && r.db->idle_pending == 2);
        r.check_some(0b11010u);
        for (int i : {0, 2}) CHECK(r.hot[r.eid(i)] == r.cell(r.from(i)) && r.ids[r.eid(i)] == r.home(i));
        if (seq == 6) {
            *r.d_fault = kTp2FaultIoError;
            drain();
            CHECK(r.db->idle_pending == 2 && r.hot[r.eid(0)] == r.cell(0));
            break;
        }
        // Plant a partial first copy. Poison the finished prefix so a restart at zero fails.
        constexpr uint32_t prefix = 3u << 20;
        CHECK_CUDA(cudaMemcpy(r.resident, r.cells, prefix, cudaMemcpyHostToDevice));
        std::memset(r.cells, 0x55, prefix);
        uint32_t progress[grid];
        std::fill_n(progress, grid, prefix);
        CHECK_CUDA(cudaMemcpy(r.d_orders->idle.progress, progress, sizeof(progress), cudaMemcpyHostToDevice));
        if (seq == 2) {
            drain(); // all remaining layers hot
            CHECK(r.db->idle_drained == 2);
        } else {
            // Next request has a wait but no new records. Reuse the doorbell before the copies finish.
            r.db->out_num_promotions = 0;
            r.db->early_promo_seq = seq + 1;
            const uint64_t next = seq + 1;
            CHECK_CUDA(cudaMemcpy(r.d_req, &next, sizeof(next), cudaMemcpyHostToDevice));
            r.movers(grid, 1000u, true);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            CHECK(r.db->idle_pending == 2);
            r.db->w13_done_seq = r.db->done_seq = r.db->out_promo_seq = next;
            r.promote(grid, false, nullptr, true, false, true);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            CHECK(r.db->promo_done_seq == next);
        }
        CHECK(r.db->idle_pending == 0 && !r.db->fault && r.slots() == want);
        for (int i : {0, 2}) CHECK(r.hot[r.eid(i)] == r.ref(r.to(i)) && r.ids[r.eid(i)] == r.to(i));
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));

    // Same two movers. Time only the release behind W2, excluding copies and the pass drain.
    CHECK_CUDA(cudaMemset(r.d_orders, 0, sizeof(*r.d_orders)));
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    double us[2]{};
    for (uint64_t seq = 8; seq < 52; ++seq) {
        const bool idle = seq % 4 == 1 || seq % 4 == 2;
        r.arm(seq, true, 2);
        r.w2_done(seq);
        if (idle) for (int i : {0, 1}) r.db->out_promotions[i].staging_slot = kTp2ParkedResident;
        r.movers(grid, 1000u, idle);
        r.wait_w2();
        CHECK_CUDA(cudaEventRecord(a, r.s));
        r.promote(grid, false, nullptr, false, false, idle);
        CHECK_CUDA(cudaEventRecord(b, r.s));
        CHECK_CUDA(cudaEventSynchronize(b));
        CHECK(!r.db->fault && r.db->promo_done_seq == seq && r.db->idle_pending == (idle ? 2u : 0u));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
        if (seq >= 12) us[idle] += ms * 1000.0 / 20;
        if (idle) drain();
    }
    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));
    std::printf("idle movers PASS, release pair us: stock %.3f parked %.3f delta %+.3f\n", us[0], us[1], us[1] - us[0]);
}

void check_movers(Rig& r, int grid) {
    CHECK_CUDA(cudaMemset(r.d_orders, 0, sizeof(*r.d_orders)));
    uint64_t seq = 100;
    for (const uint32_t moving : {0b00001u, 0b01010u, 0b11111u, 0b00000u}) {
        r.moving = moving;
        ++r.turn;
        // The movers run while the drive has delivered nothing. Then their old slots are gone.
        r.arm(++seq, true);
        r.db->w13_done_seq = 0u;
        std::memset(r.staging, 0x5A, kExperts * r.slot);
        r.movers(grid);
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        CHECK(r.db->fault == 0u && *r.d_fault == 0u && r.db->promo_done_seq == 0u && r.movers_done(seq));
        r.check_some(moving);
        for (int i = 0; i < kExperts; ++i) {
            CHECK(r.hot[r.eid(i)] == (r.moves(i) ? r.cell(r.from(i)) : nullptr));
            CHECK(r.ids[r.eid(i)] == (r.moves(i) ? r.home(i) : -1) && r.cold[r.miss(i)] == r.src(r.from(i)) && r.cold_ids[r.miss(i)] == r.from(i));
            if (r.moves(i)) CHECK(r.hot[r.miss(i)] == nullptr && r.cold[r.eid(i)] == nullptr);
        }
        std::memset(r.cells, 0xA5, kExperts * r.stride);
        r.db->w13_done_seq = seq; r.land(false);
        r.early(grid);
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        r.land(true); r.w2_done(seq);
        r.promote(grid, true);
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        CHECK(r.published(seq) && r.counters_clear());
        r.check_slots(r.slots());
        // 0: that kernel does not run. 1: it runs without the word of the proxy, up to its limit. 2: only the last half
        // tells it the end of the reads. 3: the proxy says that the drive will be faster (DS41_TP1_ROTATE_BEHIND_MIB). Each time
        // the others copy the movers with the rest.
        for (const int how : {0, 1, 2, 3}) {
            r.arm(++seq, how == 0 || how == 3);
            r.db->out_movers_behind = how == 3 ? 1u : 0u;
            r.land(false); r.land(true);
            if (how == 2) r.w2_done(seq);
            if (how != 0) r.movers(grid);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            CHECK(r.db->fault == 0u && *r.d_fault == 0u && !r.movers_done(seq));
            r.check_some(0u);
            r.early(grid);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            r.w2_done(seq);
            r.promote(grid, true);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            CHECK(r.published(seq) && r.counters_clear());
            r.check_slots(r.slots());
        }
        // A read error before and behind that kernel: nothing is published, a mover stays where it was.
        for (const bool before : {true, false}) {
            r.arm(++seq, true);
            if (before) r.db->fault = kTp2FaultIoError;
            r.movers(grid);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            r.check_some(before ? 0u : moving);
            r.db->fault = kTp2FaultIoError;
            r.early(grid);
            r.promote(grid, true);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            for (int i = 0; i < kExperts; ++i) {
                CHECK(r.hot[r.eid(i)] == (r.moves(i) ? r.cell(r.from(i)) : nullptr) && r.ids[r.eid(i)] == (r.moves(i) ? r.home(i) : -1));
                CHECK(!r.moves(i) || (r.hot[r.miss(i)] == nullptr && r.ids[r.miss(i)] == -1));
            }
            for (int e = 0; e < 384; ++e) CHECK(r.cold[e] == nullptr && r.cold_ids[e] == -1);
            CHECK(r.db->promo_done_seq == 0u && r.counters_clear() && r.movers_done(seq) == !before);
        }
    }
    // One graph of all of them, with other orders each time, also of a layer without misses.
    cudaGraph_t     graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
    r.movers(grid);
    r.early(grid);
    r.promote(grid, true);
    CHECK_CUDA(cudaStreamEndCapture(r.s, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int k = 0; k < 24; ++k) {
        const int  n    = 1 + k % kExperts;
        const bool none = k % 7 == 3;
        ++r.turn;
        r.moving = (k * 11u) & 31u;
        r.arm(++seq, k % 5 != 4, n); r.land(false); r.land(true); r.w2_done(seq);
        r.db->out_movers_behind = k % 5 == 2 ? 1u : 0u;
        if (none) r.set_wait(0u);
        CHECK_CUDA(cudaGraphLaunch(exec, r.s));
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        CHECK(r.counters_clear() && r.movers_done(seq) == (!none && k % 5 != 4 && k % 5 != 2));
        if (none) { r.check_some(0u); CHECK(r.db->promo_done_seq == 0u); continue; }
        CHECK(r.published(seq, n));
        r.check_slots(r.slots(), n);
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    r.turn = 0;
    r.moving = 0u;
}

// Replay into both SP outputs, comparing every byte with ordinary resident slots.
void check_sp_scratch(Form form) {
    namespace ws = ds41::tp2_ws;
    Rig r(1152, form);
    const size_t rows = ds41::tp::sp_stride(ds41::tp::sp_alloc_rows(18432, 2), 2);
    const size_t bytes = rows * ds41::kHiddenSize * 2u, guard = 256u;
    uint8_t* mem = nullptr;
    const size_t total = 2 * bytes + 3 * guard;
    CHECK_CUDA(cudaMalloc(&mem, total));
    const uintptr_t a = reinterpret_cast<uintptr_t>(mem) + guard, b = a + bytes + guard;
    const ws::SpOutputs out{{{a, a + bytes}, {b, b + bytes}}};
    const uint64_t vote = ws::sp_vote("2", true, out), votes[] = {vote, vote};
    std::vector<ws::Span> tails;
    uint32_t loan = 0;
    CHECK(ws::sp_agreed(2, votes, out, r.stride, tails, loan) && loan == 20);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamSynchronize(r.s));
    CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
    r.promote(16, false);
    CHECK_CUDA(cudaStreamEndCapture(r.s, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    uint64_t seq = 0;
    uint8_t* const ordinary = r.resident;
    const auto run = [&](uint8_t* dst) {
        r.resident = dst;
        r.arm(++seq, false);
        r.land(false); r.land(true); r.w2_done(seq);
        if (dst == ordinary) r.promote(16, false);
        else CHECK_CUDA(cudaGraphLaunch(exec, r.s));
        CHECK_CUDA(cudaStreamSynchronize(r.s));
        CHECK(r.published(seq) && r.counters_clear());
        r.resident = ordinary;
    };
    std::vector<uint8_t> expected(total, 0xA5), got(total);
    CHECK_CUDA(cudaMemset(mem, 0xA5, total));
    for (const auto& region : ws::cut_slots(tails, r.stride)) {
        CHECK(region.slots == 2 * kExperts);
        for (int i = 0; i < 2; ++i) {
            ++r.turn;
            run(ordinary);
            const auto ref = r.slots();
            r.check_slots(ref);
            auto* p = reinterpret_cast<uint8_t*>(region.first + i * ref.size());
            run(p);
            std::memcpy(expected.data() + (p - mem), ref.data(), ref.size());
        }
    }
    CHECK_CUDA(cudaMemcpy(got.data(), mem, total, cudaMemcpyDeviceToHost));
    CHECK(got == expected);
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaFree(mem));
}

double ms(cudaEvent_t a, cudaEvent_t b) { float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, a, b)); return t; }
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--sp-scratch") == 0) {
        for (const auto form : {Form::kRaw, Form::kCompactFile}) check_sp_scratch(form);
        std::puts("PASS test-tp2-sp-scratch-gpu\nPASS");
        return 0;
    }
    check_idle_moves();
    if (argc > 1 && std::strcmp(argv[1], "idle") == 0) return 0;
    for (const int inter : {1152, 2304}) {
        for (const Form form : {Form::kRaw, Form::kCompactSlots, Form::kCompactFile}) {
            Rig r(inter, form);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            r.check_launcher_refuses();
            std::vector<uint8_t> reference;
            for (bool guard : {false, true}) {
                r.arm(4, false); r.land(false); r.land(true); r.w2_done(4);
                r.db->store_req_seq_release(4);
                r.promote(16, false);
                quiesce::Ds41Tp4Runtime rt{r.db, r.d_fault, guard};
                CHECK(rt.tp2_quiesce_decode(nullptr) && r.db->load_promo_done_seq_acquire() == 4);
                std::memset(r.staging, 0x5A, kExperts * r.slot);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(4) && r.counters_clear());
                auto got = r.slots();
                r.check_slots(got); // wide scale rows can take different places in compact slots
                if (!guard) reference.swap(got);
                else if (form != Form::kCompactSlots) CHECK(got == reference);
            }
            for (const int grid : {1, 16, 32, 48}) {
                // The whole slot in one go.
                r.arm(5, false); r.land(false); r.land(true); r.w2_done(5);
                r.promote(grid, false);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(5) && r.counters_clear());
                r.check_slots(r.slots());
                // In two halves. W2 of the staging slots is garbage while the early kernel runs.
                std::memset(r.staging, 0x5A, kExperts * r.slot);
                r.arm(6, true); r.land(false);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.db->promo_done_seq == 0u && r.hot[40] == nullptr && r.cold[40] != nullptr);
                r.check_w2_untouched(r.slots());
                // The second half must not read W13 again.
                for (int e = 0; e < kExperts; ++e) std::memset(r.staging + e * r.slot, 0xA5, r.off_w2);
                r.land(true); r.w2_done(6);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(6) && r.counters_clear());
                r.check_slots(r.slots());
                // The proxy did not announce the records: all of it stays with the promotion.
                r.arm(7, false); r.land(false); r.land(true);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                r.w2_done(7);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(7) && r.counters_clear());
                r.check_slots(r.slots());
                // A read error behind W13: nothing is published, the counters are ready for the next layer.
                r.arm(8, true);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                r.db->fault = kTp2FaultIoError;
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                // A fault of the GPU while the copy runs, after the kernel has read its orders: the fault word lies where the
                // copy writes the first weights of the last expert. Nothing is published.
                r.arm(10, false); r.land(false); r.land(true); r.w2_done(10);
                uint32_t* const under_copy = reinterpret_cast<uint32_t*>(r.resident + (kExperts - 1) * r.stride);
                CHECK_CUDA(cudaMemset(under_copy, 0, 4));
                CHECK(*reinterpret_cast<const uint32_t*>(r.stored + (kExperts - 1) * r.slot) != 0u);
                r.promote(grid, false, under_copy);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.db->fault == 0u && r.counters_clear());
                // The same word set before both halves: neither may overlook it.
                r.arm(9, true); r.land(false); r.land(true); r.w2_done(9);
                *r.d_fault = kTp2FaultTimeout;
                r.early(grid);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                // A fault behind the wait for W2: the bytes may go to the slots, which nobody sees.
                for (const bool gpu_word : {false, true}) {
                    r.arm(10, false); r.land(false); r.land(true); r.w2_done(10);
                    r.wait_w2();
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    (gpu_word ? *r.d_fault : r.db->fault) = kTp2FaultIoError;
                    r.promote(grid, false, nullptr, false);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                }
                // Orders of an older request.
                for (const bool early : {false, true}) {
                    r.arm(11, true); r.land(false); r.land(true); r.w2_done(11);
                    if (early) r.early(grid, false);
                    else       r.promote(grid, false, nullptr, false);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.db->fault == kTp2FaultInvalid);
                    for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                    CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                }
                // DS41_TP2_PROMO_IN_WAIT.
                for (const bool early : {true, false}) {
                    for (const bool pass_ends : {false, true}) {
                        r.arm(12, early); r.land(false);
                        r.early(grid);
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        r.land(true); r.w2_done(12);
                        r.promote(grid, true, nullptr, true, /*hold=*/true);
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.held_back());
                        if (early) r.check_w2_untouched(r.slots());
                        else for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                        // Two layers without misses, the kernel at the end of the second one included.
                        r.set_wait(0u);
                        r.held(grid, true);
                        r.promote(grid, true, nullptr, true, true);
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.held_back());
                        // The next request: its records replace those in host memory.
                        for (auto& pr : r.db->out_promotions) pr = Tp2PromotionRecord{kLayer + 1u, 3u, 0, 0, -1, r.src(0), r.ref(0)};
                        r.db->out_num_promotions = 1u;
                        if (!pass_ends) r.set_wait(1u);
                        r.held(grid, !pass_ends);
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.published(12) && r.ids_right() && r.counters_clear() && !r.holds());
                        r.check_slots(r.slots());
                        // Only once.
                        r.db->promo_done_seq = 0u;
                        r.held(grid, false);
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.db->promo_done_seq == 0u && r.counters_clear());
                    }
                }
                // DS41_TP2_PROMO_IN_WAIT=2: no early copy if W2 is there already, and then all of it later.
                for (const bool complete : {false, true}) {
                    r.arm(14, true); r.land(false);
                    if (complete) { r.land(true); r.w2_done(14); }
                    r.early(grid, true, true);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    const auto got = r.slots();
                    CHECK(std::all_of(got.begin(), got.end(), [](uint8_t b) { return b == 0xEE; }) == complete);
                    r.land(true); r.w2_done(14);
                    r.promote(grid, true, nullptr, true, true);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.held_back());
                    r.held(grid, true);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.published(14) && r.ids_right() && r.counters_clear());
                    r.check_slots(r.slots());
                }
                for (const bool gpu_word : {false, true}) {
                    r.arm(13, true); r.land(false); r.land(true); r.w2_done(13);
                    r.early(grid);
                    r.promote(grid, true, nullptr, true, true);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.held_back());
                    (gpu_word ? *r.d_fault : r.db->fault) = kTp2FaultIoError;
                    r.held(grid, true);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear() && !r.holds());
                }
                {
                    cudaGraph_t     g[2];
                    cudaGraphExec_t x[2];
                    for (int k = 0; k < 2; ++k) {
                        CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
                        if (k == 0) { r.early(grid); r.promote(grid, true, nullptr, true, true); }
                        else        r.held(grid, true);
                        CHECK_CUDA(cudaStreamEndCapture(r.s, &g[k]));
                        CHECK_CUDA(cudaGraphInstantiate(&x[k], g[k], 0));
                    }
                    uint64_t seq = 40;
                    for (const int n : {2, kExperts, 1, 3}) {
                        ++r.turn;
                        r.arm(++seq, seq % 3u != 0u, n); r.land(false); r.land(true); r.w2_done(seq);
                        CHECK_CUDA(cudaGraphLaunch(x[0], r.s));
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.held_back(n));
                        CHECK_CUDA(cudaGraphLaunch(x[1], r.s));
                        CHECK_CUDA(cudaStreamSynchronize(r.s));
                        CHECK(r.published(seq, n) && r.ids_right(n) && r.counters_clear());
                        r.check_slots(r.slots(), n);
                    }
                    r.turn = 0;
                    for (int k = 0; k < 2; ++k) { CHECK_CUDA(cudaGraphExecDestroy(x[k])); CHECK_CUDA(cudaGraphDestroy(g[k])); }
                }
                for (const bool flush : {true, false}) {
                    cudaGraph_t     g[2];
                    cudaGraphExec_t x[2];
                    for (int k = 0; k < 2; ++k) {
                        CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
                        if (k == 1 && flush) r.held(grid, true);
                        r.early(grid);
                        r.promote(grid, true, nullptr, true, /*hold=*/k == 0);
                        CHECK_CUDA(cudaStreamEndCapture(r.s, &g[k]));
                        CHECK_CUDA(cudaGraphInstantiate(&x[k], g[k], 0));
                    }
                    r.turn = 0;
                    r.arm(60, true, 3); r.land(false); r.land(true); r.w2_done(60);
                    CHECK_CUDA(cudaGraphLaunch(x[0], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.held_back(3));
                    r.more(61, 2);
                    CHECK_CUDA(cudaGraphLaunch(x[1], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.db->promo_done_seq == 61u && r.db->fault == 0u);
                    for (int i = 0; i < 2; ++i) CHECK(r.hot[r.eid(i)] == r.ref(r.to(i)));
                    r.check_slots(r.slots(), 2, false);
                    r.turn = 0;
                    for (int i = 0; i < 3; ++i) CHECK(r.hot[r.eid(i)] == (flush ? r.ref(r.to(i)) : nullptr));
                    if (flush) { r.check_slots(r.slots(), 3, false); CHECK(r.counters_clear()); }
                    else CHECK_CUDA(cudaMemset(r.d_ctr, 0, sp::kTp2PromoCtrWords * 4));
                    CHECK_CUDA(cudaMemset(r.d_orders, 0, sizeof(*r.d_orders)));
                    for (int k = 0; k < 2; ++k) { CHECK_CUDA(cudaGraphExecDestroy(x[k])); CHECK_CUDA(cudaGraphDestroy(g[k])); }
                }
                // A graph replays both copies with their waits.
                cudaGraph_t     graph;
                cudaGraphExec_t exec;
                CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
                r.early(grid);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamEndCapture(r.s, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
                uint64_t seq = 20;
                for (const int n : {kExperts, 2, 1, 3, kExperts, 1}) {
                    ++r.turn;
                    r.arm(++seq, seq % 3u != 0u, n); r.land(false); r.land(true); r.w2_done(seq);
                    CHECK_CUDA(cudaGraphLaunch(exec, r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.published(seq, n) && r.counters_clear());
                    r.check_slots(r.slots(), n);
                }
                r.turn = 0;
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
                if (form == Form::kCompactFile) check_movers(r, grid);
            }
            for (const int grid : {16, 32, 48, 96}) {
                cudaEvent_t ev[4];
                for (auto& e : ev) CHECK_CUDA(cudaEventCreate(&e));
                double whole = 0, early = 0, late = 0;
                constexpr int kReps = 20;
                for (int i = -2; i < kReps; ++i) {
                    r.arm(9, false); r.w2_done(9);
                    CHECK_CUDA(cudaEventRecord(ev[0], r.s));
                    r.promote(grid, false);
                    CHECK_CUDA(cudaEventRecord(ev[1], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    if (i >= 0) whole += ms(ev[0], ev[1]);
                    r.arm(9, true); r.w2_done(9);
                    CHECK_CUDA(cudaEventRecord(ev[0], r.s));
                    r.early(grid);
                    CHECK_CUDA(cudaEventRecord(ev[1], r.s));
                    r.promote(grid, true);
                    CHECK_CUDA(cudaEventRecord(ev[2], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    if (i >= 0) { early += ms(ev[0], ev[1]); late += ms(ev[1], ev[2]); }
                }
                const double n = kReps * kExperts, gb = 2.0 * double(r.stride) / 1e6; // read + write
                std::printf("width %d %s grid %2d: whole %.4f ms per expert (%.0f GB/s), early %.4f, rest %.4f\n",
                            inter, form == Form::kRaw ? "raw         " : form == Form::kCompactSlots ? "compact     " : "compact file", grid, whole / n, gb / (whole / n), early / n, late / n);
                for (auto& e : ev) CHECK_CUDA(cudaEventDestroy(e));
            }
        }
    }
    std::printf("PASS test_tp2_early_promote_gpu\nPASS\n");
    return 0;
}
