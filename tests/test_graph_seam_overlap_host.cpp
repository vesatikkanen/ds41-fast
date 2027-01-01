// tests/test_graph_seam_overlap_host.cpp
// Host unit tests for host / CUDA-Graph seam overlap primitives:
//   1. Pre-armed per-M DecodeGraphCacheT direct-indexed O(1) lookup, LRU tick preservation,
//      lane isolation (no-fork vs fork), and structural invalidation (evict/replace/clear/gen/regime).
//   2. SmallStackBuf<T, 64> inline vs heap-spill + LIFO rollback ordering.
//   3. Exact 0-ULP DecodeMetaSlab fast builder for B=1 primary + F<=4 active forks vs general builder.
//   4. Exact 0-ULP ForkHistoryOverlay vs legacy full-vector fork slot_history copy (including vision
//      image-boundary masking, out-of-vocab quarantine updates, and cancel/reset cleanup).
//   5. Concurrent DsparkStreamMailbox polling + DsparkSeamPrewarm route-history pre-warming
//      (strict ordering, blocking_sync skip, early stream-done drain, timeout cap, mismatch fallback).
//   6. DecodeGraphEnvSnapshot capture parity.

#include "ds41_decode_graph.hpp"
#include "ds41_graph_seam_overlap.hpp"
#include "ds41_vision_inject.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

struct DummyExec {
    int id = 0;
};

struct DestroyCounter {
    int* count = nullptr;
    void operator()(DummyExec* p) const noexcept {
        if (p) {
            if (count) ++(*count);
            delete p;
        }
    }
};

using TestGraphCache = ds41::runtime::DecodeGraphCacheT<DummyExec*, DestroyCounter>;

ds41::runtime::DecodeGraphKey make_base_key(int32_t M, uint8_t spec_snap, uint64_t gen = 0ULL) {
    ds41::runtime::DecodeGraphKey k{};
    k.M                 = M;
    k.short_ctx         = 1;
    k.all_same_slot     = 1;
    k.has_spec_snapshot = spec_snap;
    k.do_head           = 1;
    k.engram_mask       = 0x03u;
    k.kernel_flags      = 0x05u;
    k.segment           = ds41::runtime::kDecodeGraphSegmentFull;
    k.longctx_flags     = 0x03u;
    k.short_idx_skip    = 0x03u;
    k.generation        = gen;
    return k;
}

// ---------------------------------------------------------------------------
// 1. Pre-armed per-M DecodeGraphCacheT direct-indexed table
// ---------------------------------------------------------------------------
void test_prearmed_decode_graph_table() {
    int destroyed = 0;
    TestGraphCache cache(DestroyCounter{&destroyed}, /*max_entries=*/12u);

    auto base1 = make_base_key(/*M=*/6, /*spec_snap=*/1, cache.generation());
    auto base2 = make_base_key(/*M=*/6, /*spec_snap=*/2, cache.generation());
    const uint8_t engram_bits = 0x03u;

    const uint8_t segs[3] = {
        ds41::runtime::kDecodeGraphSegmentA,
        ds41::runtime::kDecodeGraphSegmentB,
        ds41::runtime::kDecodeGraphSegmentC
    };

    // Insert SegA/SegB/SegC for M=6, lane 0 (no-fork) and lane 1 (fork).
    for (uint8_t seg : segs) {
        const auto k1 = ds41::runtime::make_decode_graph_segment_key(base1, seg, engram_bits);
        cache.insert(k1, new DummyExec{100 + static_cast<int>(seg)});

        const auto k2 = ds41::runtime::make_decode_graph_segment_key(base2, seg, engram_bits);
        cache.insert(k2, new DummyExec{200 + static_cast<int>(seg)});
    }

    // Before arm_segment, prearm_step misses -> fallback find() hits -> arm_segment arms each segment.
    {
        auto bundle = cache.prearm_step(base1);
        assert(!bundle.valid());
        for (uint8_t seg : segs) {
            const auto sk = ds41::runtime::make_decode_graph_segment_key(base1, seg, engram_bits);
            DummyExec* hit = nullptr;
            assert(!cache.find_prearmed(bundle, seg, engram_bits, hit));
            assert(cache.find(sk, hit));
            assert(hit && hit->id == 100 + static_cast<int>(seg));
            bundle = cache.arm_segment(base1, seg, sk);
            assert(bundle.valid());
        }
    }

    // Now lane 0 (M=6, spec_snap=1) must hit O(1) directly on all 3 segments!
    {
        auto bundle = cache.prearm_step(base1);
        assert(bundle.valid());
        const uint64_t hits_before = cache.stats().hits;
        const uint64_t seam_before = cache.stats().seam_hits;
        for (uint8_t seg : segs) {
            DummyExec* hit = nullptr;
            assert(cache.find_prearmed(bundle, seg, engram_bits, hit));
            assert(hit && hit->id == 100 + static_cast<int>(seg));
        }
        assert(cache.stats().hits == hits_before + 3u);
        assert(cache.stats().seam_hits == seam_before + 3u);
    }

    // Arm lane 1 (M=6, spec_snap=2) and verify BOTH lanes coexist without thrashing!
    {
        auto b2 = cache.prearm_step(base2);
        assert(!b2.valid());
        for (uint8_t seg : segs) {
            const auto sk = ds41::runtime::make_decode_graph_segment_key(base2, seg, engram_bits);
            DummyExec* hit = nullptr;
            assert(cache.find(sk, hit));
            b2 = cache.arm_segment(base2, seg, sk);
            assert(b2.valid());
        }
        auto b1_check = cache.prearm_step(base1);
        auto b2_check = cache.prearm_step(base2);
        assert(b1_check.valid() && b2_check.valid());
        assert(b1_check.slot_idx != b2_check.slot_idx);
        for (uint8_t seg : segs) {
            DummyExec* h1 = nullptr;
            DummyExec* h2 = nullptr;
            assert(cache.find_prearmed(b1_check, seg, engram_bits, h1));
            assert(cache.find_prearmed(b2_check, seg, engram_bits, h2));
            assert(h1 && h1->id == 100 + static_cast<int>(seg));
            assert(h2 && h2->id == 200 + static_cast<int>(seg));
        }
    }

    // Engram mask / regime / generation mismatch MUST miss prearm_step / find_prearmed cleanly!
    {
        auto b1 = cache.prearm_step(base1);
        assert(b1.valid());
        DummyExec* hit = nullptr;
        // Hoisted L14 (0x42 vs 0x02) must miss SegC!
        assert(!cache.find_prearmed(b1, ds41::runtime::kDecodeGraphSegmentC, 0x42u, hit));
        // L1 absent (0x00 vs 0x01) must miss SegB!
        assert(!cache.find_prearmed(b1, ds41::runtime::kDecodeGraphSegmentB, 0x00u, hit));

        auto k_regime = base1;
        k_regime.short_ctx = 0;
        assert(!cache.prearm_step(k_regime).valid());

        auto k_glp = base1;
        k_glp.glp_active = 1;
        assert(!cache.prearm_step(k_glp).valid());

        auto k_gen = base1;
        k_gen.generation = base1.generation + 1ULL;
        assert(!cache.prearm_step(k_gen).valid());
    }

    // Multi-slot (has_spec_snapshot == 0 or 3) and M > 16 MUST bypass pre-armed table cleanly.
    {
        auto k_s0 = make_base_key(6, 0, cache.generation());
        auto k_s3 = make_base_key(6, 3, cache.generation());
        auto k_m17 = make_base_key(17, 1, cache.generation());
        auto k_m0 = make_base_key(0, 1, cache.generation());
        assert(!cache.prearm_step(k_s0).valid());
        assert(!cache.prearm_step(k_s3).valid());
        assert(!cache.prearm_step(k_m17).valid());
        assert(!cache.prearm_step(k_m0).valid());
    }

    // Key replacement MUST invalidate seam table so old destroyed pointer is NEVER returned!
    {
        const auto ka = ds41::runtime::make_decode_graph_segment_key(
            base1, ds41::runtime::kDecodeGraphSegmentA, engram_bits);
        const int destroyed_before = destroyed;
        auto b1_old = cache.prearm_step(base1);
        assert(b1_old.valid());
        cache.insert(ka, new DummyExec{999});
        assert(destroyed == destroyed_before + 1);

        DummyExec* hit = nullptr;
        // Stale bundle MUST miss due to epoch bump!
        assert(!cache.find_prearmed(b1_old, ds41::runtime::kDecodeGraphSegmentA, engram_bits, hit));
        assert(!cache.prearm_step(base1).valid());
        assert(cache.find(ka, hit));
        assert(hit && hit->id == 999);
        auto b1_new = cache.arm_segment(base1, ds41::runtime::kDecodeGraphSegmentA, ka);
        assert(b1_new.valid());
        assert(cache.find_prearmed(b1_new, ds41::runtime::kDecodeGraphSegmentA, engram_bits, hit));
        assert(hit && hit->id == 999);
    }

    // LRU tick preservation: keep M=2 SegFull hot via find_prearmed while inserting enough
    // entries to trigger small-M tier eviction; M=2 MUST survive while older cold entry evicts!
    {
        int d2 = 0;
        TestGraphCache lru_cache(DestroyCounter{&d2}, /*max_entries=*/3u);

        auto k_hot  = make_base_key(2, 1, lru_cache.generation());
        auto k_cold = make_base_key(3, 1, lru_cache.generation());
        auto k_mid  = make_base_key(4, 1, lru_cache.generation());
        auto k_new  = make_base_key(5, 1, lru_cache.generation());

        lru_cache.insert(k_hot,  new DummyExec{1});
        lru_cache.insert(k_cold, new DummyExec{2});
        lru_cache.insert(k_mid,  new DummyExec{3});

        // Arm k_hot, then touch k_hot via find_prearmed so its last_use_tick becomes NEWEST!
        auto b_hot = lru_cache.arm_segment(k_hot, ds41::runtime::kDecodeGraphSegmentFull, k_hot);
        assert(b_hot.valid());
        DummyExec* hit = nullptr;
        assert(lru_cache.find_prearmed(b_hot, ds41::runtime::kDecodeGraphSegmentFull, k_hot.engram_mask, hit));
        assert(hit && hit->id == 1);

        // Insert k_new -> triggers eviction of oldest entry (k_cold, NOT k_hot!).
        lru_cache.insert(k_new, new DummyExec{4});
        assert(d2 == 1);
        assert(!lru_cache.find(k_cold, hit)); // k_cold was evicted
        assert(lru_cache.find(k_hot, hit));   // k_hot survived!
        assert(hit && hit->id == 1);
        // Eviction bumped seam_epoch_ so pre-eviction bundle misses cleanly!
        assert(!lru_cache.find_prearmed(b_hot, ds41::runtime::kDecodeGraphSegmentFull, k_hot.engram_mask, hit));
    }

    // invalidate_all() & record_capture_failure() MUST disable / clear pre-armed lookups!
    {
        auto b1 = cache.prearm_step(base1);
        assert(b1.valid());
        DummyExec* hit = nullptr;
        assert(cache.find_prearmed(b1, ds41::runtime::kDecodeGraphSegmentA, engram_bits, hit));
        cache.invalidate_all();
        assert(!cache.find_prearmed(b1, ds41::runtime::kDecodeGraphSegmentA, engram_bits, hit));
        assert(!cache.prearm_step(base1).valid());

        auto base_new = make_base_key(/*M=*/6, /*spec_snap=*/1, cache.generation());
        const auto ka_new = ds41::runtime::make_decode_graph_segment_key(
            base_new, ds41::runtime::kDecodeGraphSegmentA, engram_bits);
        cache.insert(ka_new, new DummyExec{777});
        auto b_new = cache.arm_segment(base_new, ds41::runtime::kDecodeGraphSegmentA, ka_new);
        assert(b_new.valid());
        // Trigger global disable via kMaxConsecutiveFailures (2).
        cache.record_capture_failure();
        cache.record_capture_failure();
        assert(cache.is_disabled_by_error());
        assert(!cache.prearm_step(base_new).valid());
        assert(!cache.find_prearmed(b_new, ds41::runtime::kDecodeGraphSegmentA, engram_bits, hit));
    }

    std::printf("[PASS] test_prearmed_decode_graph_table\n");
}

// ---------------------------------------------------------------------------
// 2. SmallStackBuf<T, 64> inline vs heap spill + reverse rollback
// ---------------------------------------------------------------------------
void test_small_stack_buf() {
    struct Undo {
        int slot;
        int prev_cap;
    };
    ds41::seam_overlap::SmallStackBuf<Undo, 64u> buf;
    assert(buf.empty());
    assert(!buf.spilled());

    // Inline path up to exactly 64 elements.
    for (int i = 0; i < 64; ++i) {
        buf.push_back(Undo{i, i * 10});
    }
    assert(buf.size() == 64u);
    assert(!buf.spilled());

    int fwd_sum = 0;
    int idx = 0;
    buf.for_each([&](const Undo& u) {
        assert(u.slot == idx);
        assert(u.prev_cap == idx * 10);
        fwd_sum += u.slot;
        ++idx;
    });
    assert(idx == 64 && fwd_sum == 63 * 64 / 2);

    // Reverse LIFO rollback order.
    int rev_expected = 63;
    buf.for_each_reverse([&](const Undo& u) {
        assert(u.slot == rev_expected);
        --rev_expected;
    });
    assert(rev_expected == -1);

    // Spill past 64 into heap transparently preserving all prior elements!
    for (int i = 64; i < 200; ++i) {
        buf.push_back(Undo{i, i * 10});
    }
    assert(buf.size() == 200u);
    assert(buf.spilled());

    idx = 0;
    buf.for_each([&](const Undo& u) {
        assert(u.slot == idx);
        assert(u.prev_cap == idx * 10);
        ++idx;
    });
    assert(idx == 200);

    rev_expected = 199;
    buf.for_each_reverse([&](const Undo& u) {
        assert(u.slot == rev_expected);
        --rev_expected;
    });
    assert(rev_expected == -1);

    // Clear resets back to inline mode cleanly.
    buf.clear();
    assert(buf.empty());
    assert(!buf.spilled());
    buf.push_back(Undo{42, 420});
    assert(buf.size() == 1u && !buf.spilled());

    std::printf("[PASS] test_small_stack_buf\n");
}

// ---------------------------------------------------------------------------
// 3. Exact 0-ULP DecodeMetaSlab fast builder vs general reference builder
// ---------------------------------------------------------------------------
void build_reference_decode_meta(
    ds41::p17g::DecodeMetaSlab* out_slab,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    const int32_t* h_token_ids,
    int M,
    int max_slots,
    int32_t src_slot,
    int32_t base_pos,
    int num_forks,
    const int32_t* f_slots,
    const int32_t* f_jstars,
    bool fill_comp_pairs,
    bool fill_sample_params,
    uint64_t run_key,
    const ds41::cold_shield::Rows& cold_shield,
    const ds41::p17g::SampleSeedTemp* sample_params
) {
    auto& slab = *out_slab;
    std::memset(&slab, 0, sizeof(slab));

    for (int m = 0; m < M; ++m) {
        slab.slot_ids[m]  = h_slot_ids[m];
        slab.positions[m] = h_positions[m];
        if (h_token_ids) slab.token_ids[m] = h_token_ids[m];
    }

    // Exact copy of fill_tap_dst from src/runtime/29_decode_forward.cuh
    std::memset(slab.tap_slot_dst, 0xFF, static_cast<size_t>(M) * sizeof(int32_t));
    int32_t slot_max_pos[ds41::kMaxSlots];
    int32_t slot_max_row[ds41::kMaxSlots];
    for (int s = 0; s < max_slots; ++s) {
        slot_max_pos[s] = -1;
        slot_max_row[s] = -1;
    }
    for (int m = 0; m < M; ++m) {
        const int32_t s = h_slot_ids[m];
        if (h_positions[m] >= slot_max_pos[s]) {
            slot_max_pos[s] = h_positions[m];
            slot_max_row[s] = m;
        }
    }
    for (int s = 0; s < max_slots; ++s) {
        if (slot_max_row[s] >= 0) slab.tap_slot_dst[slot_max_row[s]] = s;
    }

    slab.cold_shield = cold_shield;
    slab.run_key     = run_key;
    slab.fork_meta.num_forks = num_forks;
    slab.fork_meta.src_slot  = src_slot;
    slab.fork_meta.base_pos  = base_pos;
    for (int f = 0; f < ds41::seam_overlap::kMaxForkBranches; ++f) {
        slab.fork_meta.fork_slot[f] = (f < num_forks) ? f_slots[f] : -1;
        slab.fork_meta.j_star[f]    = (f < num_forks) ? f_jstars[f] : -1;
    }

    // Exact copy of fill_comp_pairs from src/runtime/29_decode_forward.cuh
    if (fill_comp_pairs) {
        for (int m = 0; m < M; ++m) {
            slab.comp_pair_even[m] = -1;
            slab.comp_save_even[m] = ((h_positions[m] & 1) == 0) ? 1 : 0;
        }
        for (int m = 0; m < M; ++m) {
            if ((h_positions[m] & 1) == 1) {
                const int32_t ts = h_slot_ids[m];
                const int32_t tp = h_positions[m] - 1;
                bool found = false;
                for (int j = 0; j < M; ++j) {
                    if (h_slot_ids[j] == ts && h_positions[j] == tp) {
                        slab.comp_pair_even[m] = j;
                        slab.comp_save_even[j] = 0;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    int fi = -1;
                    for (int f = 0; f < num_forks; ++f) {
                        if (f_slots[f] == ts) { fi = f; break; }
                    }
                    if (fi >= 0 && h_positions[m] == base_pos + f_jstars[fi] + 1) {
                        for (int j = 0; j < M; ++j) {
                            if (h_slot_ids[j] == src_slot && h_positions[j] == tp) {
                                slab.comp_pair_even[m] = j;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (fill_sample_params) {
            for (int m = 0; m < M; ++m) {
                slab.sample_pos[m]   = static_cast<uint64_t>(h_positions[m]);
                slab.sample_seeds[m] = sample_params ? sample_params[m].seed : 0ULL;
                slab.sample_temps[m] = sample_params ? sample_params[m].temperature : 0.0f;
            }
        }
    }

    // Exact copy of fill_win_prev_small from src/runtime/29_decode_forward.cuh
    const size_t win_elems = static_cast<size_t>(M) * ds41::kSwaWindow;
    std::memset(slab.batch_win_prev, 0xFF, win_elems * sizeof(int32_t));
    for (int m = 0; m < M; ++m) {
        const int32_t sm = h_slot_ids[m];
        const int32_t pm = h_positions[m];
        const int32_t win_start = std::max(0, pm - ds41::kSwaWindow + 1);
        int32_t* dst_row = slab.batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow;
        for (int j = 0; j < M; ++j) {
            if (h_slot_ids[j] == sm) {
                const int32_t pj = h_positions[j];
                if (pj >= win_start && pj <= pm) {
                    dst_row[pj - win_start] = j;
                }
            }
        }
    }
    for (int f = 0; f < num_forks; ++f) {
        const int32_t f_dst = f_slots[f];
        const int32_t f_j   = f_jstars[f];
        for (int m = 0; m < M; ++m) {
            if (h_slot_ids[m] != f_dst) continue;
            const int32_t win_start = std::max(0, h_positions[m] - ds41::kSwaWindow + 1);
            const int32_t p_lo = std::max(win_start, base_pos);
            const int32_t p_hi = std::min(h_positions[m] - 1, base_pos + f_j);
            int32_t* dst_row = slab.batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow;
            for (int j = 0; j < M; ++j) {
                if (h_slot_ids[j] == src_slot) {
                    const int32_t pj = h_positions[j];
                    if (pj >= p_lo && pj <= p_hi) {
                        dst_row[pj - win_start] = j;
                    }
                }
            }
        }
    }
}

void test_b1_fork_decode_meta_exact_0ulp() {
    constexpr int kMaxFastM = ds41::p17g::kB1ContiguousFastMaxM;
    const int32_t base_positions[] = {0, 1, 2, 3, 125, 126, 127, 128, 129, 511, 512, 4096};
    const int max_slots = 32;
    int checked = 0;

    // Heap-allocate DecodeMetaSlab (it is ~100 KiB due to batch_win_prev[192*128]).
    auto ref_slab  = std::make_unique<ds41::p17g::DecodeMetaSlab>();
    auto fast_slab = std::make_unique<ds41::p17g::DecodeMetaSlab>();

    for (int32_t base_pos : base_positions) {
        for (int P = 1; P <= 8; ++P) {
            for (int F = 1; F <= 4; ++F) {
                // Test both Topology 2A (distinct j_star) and Topology 2B (duplicate j_star on f=0,1).
                for (int dup_mode = 0; dup_mode < 2; ++dup_mode) {
                    if (dup_mode == 1 && F < 2) continue;
                    for (int flen0 = 1; flen0 <= 4; ++flen0) {
                        const int M = P + flen0 + (F - 1);
                        if (M > kMaxFastM) continue;

                        const int32_t src_slot = 3;
                        int32_t f_slots[4] = {10, 11, 12, 13};
                        int32_t f_jstars[4] = {0, 0, 0, 0};
                        int32_t f_lens[4] = {flen0, 1, 1, 1};
                        for (int f = 0; f < F; ++f) {
                            if (dup_mode == 1 && f == 1) {
                                f_jstars[f] = f_jstars[0];
                            } else {
                                f_jstars[f] = (f * 2 + (base_pos & 1)) % P;
                            }
                        }

                        int32_t h_slots[kMaxFastM]{};
                        int32_t h_pos[kMaxFastM]{};
                        int32_t h_toks[kMaxFastM]{};
                        ds41::p17g::SampleSeedTemp sps[kMaxFastM]{};
                        for (int i = 0; i < P; ++i) {
                            h_slots[i] = src_slot;
                            h_pos[i]   = base_pos + i;
                            h_toks[i]  = 1000 + i;
                            sps[i]     = {static_cast<uint64_t>(700 + i), 0.6f};
                        }
                        int cursor = P;
                        for (int f = 0; f < F; ++f) {
                            const int32_t pos_s = base_pos + f_jstars[f] + 1;
                            for (int fj = 0; fj < f_lens[f]; ++fj) {
                                h_slots[cursor] = f_slots[f];
                                h_pos[cursor]   = pos_s + fj;
                                h_toks[cursor]  = 5000 + cursor;
                                sps[cursor]     = {static_cast<uint64_t>(900 + cursor), 0.7f};
                                ++cursor;
                            }
                        }
                        assert(cursor == M);

                        const auto plan = ds41::seam_overlap::analyze_b1_fork_decode_meta(
                            h_slots, h_pos, M, max_slots,
                            /*has_active_fork=*/true, F, src_slot, base_pos, f_slots, f_jstars,
                            /*wide_forward=*/false, /*csa2_grouped=*/false, /*idx_split=*/false);
                        assert(plan.eligible);
                        assert(plan.primary_rows == P);

                        ds41::cold_shield::Rows cs{};
                        cs.rows = M;
                        cs.live = M;
                        const uint64_t rkey = 0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(base_pos);

                        for (bool fill_comp : {false, true}) {
                            for (bool fill_sp : {false, true}) {
                                if (fill_sp && !fill_comp) continue;
                                std::memset(ref_slab.get(), 0, sizeof(*ref_slab));
                                std::memset(fast_slab.get(), 0, sizeof(*fast_slab));

                                build_reference_decode_meta(
                                    ref_slab.get(), h_slots, h_pos, h_toks, M, max_slots,
                                    src_slot, base_pos, F, f_slots, f_jstars,
                                    fill_comp, fill_sp, rkey, cs, sps);

                                assert(ds41::seam_overlap::build_b1_fork_decode_meta(
                                    fast_slab.get(), plan, h_slots, h_pos, h_toks, M,
                                    fill_comp, fill_sp, rkey, cs, sps));

                                // Compare EVERY active field bit-for-bit!
                                assert(std::memcmp(ref_slab->slot_ids, fast_slab->slot_ids,
                                                   static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                assert(std::memcmp(ref_slab->positions, fast_slab->positions,
                                                   static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                assert(std::memcmp(ref_slab->token_ids, fast_slab->token_ids,
                                                   static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                assert(std::memcmp(ref_slab->tap_slot_dst, fast_slab->tap_slot_dst,
                                                   static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                assert(std::memcmp(&ref_slab->fork_meta, &fast_slab->fork_meta,
                                                   sizeof(ref_slab->fork_meta)) == 0);
                                assert(ref_slab->run_key == fast_slab->run_key);
                                assert(std::memcmp(&ref_slab->cold_shield, &fast_slab->cold_shield,
                                                   sizeof(ref_slab->cold_shield)) == 0);
                                if (fill_comp) {
                                    assert(std::memcmp(ref_slab->comp_pair_even, fast_slab->comp_pair_even,
                                                       static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                    assert(std::memcmp(ref_slab->comp_save_even, fast_slab->comp_save_even,
                                                       static_cast<size_t>(M) * sizeof(int32_t)) == 0);
                                    if (fill_sp) {
                                        assert(std::memcmp(ref_slab->sample_pos, fast_slab->sample_pos,
                                                           static_cast<size_t>(M) * sizeof(uint64_t)) == 0);
                                        assert(std::memcmp(ref_slab->sample_seeds, fast_slab->sample_seeds,
                                                           static_cast<size_t>(M) * sizeof(uint64_t)) == 0);
                                        assert(std::memcmp(ref_slab->sample_temps, fast_slab->sample_temps,
                                                           static_cast<size_t>(M) * sizeof(float)) == 0);
                                    }
                                }
                                assert(std::memcmp(ref_slab->batch_win_prev, fast_slab->batch_win_prev,
                                                   static_cast<size_t>(M) * ds41::kSwaWindow * sizeof(int32_t)) == 0);
                                ++checked;
                            }
                        }
                    }
                }
            }
        }
    }
    assert(checked > 3000);

    // Negative rejection cases: must return eligible == false!
    {
        int32_t f_slots[2]  = {10, 11};
        int32_t f_jstars[2] = {1, 2};
        int32_t h_slots[6]  = {3, 3, 3, 3, 10, 11};
        int32_t h_pos[6]    = {100, 101, 102, 103, 102, 103};

        // Sanity: valid case passes.
        assert(ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars, false, false, false).eligible);

        // Mode exclusions.
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars, true, false, false).eligible);
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars, false, true, false).eligible);
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars, false, false, true).eligible);

        // has_active_fork == false, num_forks == 0, or M > 16.
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, false, 2, 3, 100, f_slots, f_jstars).eligible);
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 0, 3, 100, f_slots, f_jstars).eligible);
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 17, max_slots, true, 2, 3, 100, f_slots, f_jstars).eligible);

        // Non-contiguous primary gap.
        int32_t h_pos_gap[6] = {100, 101, 103, 104, 102, 103};
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos_gap, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars).eligible);

        // Interleaved fork row inside primary.
        int32_t h_slots_inter[6] = {3, 3, 10, 3, 3, 11};
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots_inter, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars).eligible);

        // Duplicate fork slot IDs.
        int32_t dup_slots[2] = {10, 10};
        int32_t h_slots_dup[6] = {3, 3, 3, 3, 10, 10};
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots_dup, h_pos, 6, max_slots, true, 2, 3, 100, dup_slots, f_jstars).eligible);

        // j_star >= P.
        int32_t bad_jstars[2] = {1, 4};
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos, 6, max_slots, true, 2, 3, 100, f_slots, bad_jstars).eligible);

        // Fork row wrong position.
        int32_t h_pos_badf[6] = {100, 101, 102, 103, 102, 105};
        assert(!ds41::seam_overlap::analyze_b1_fork_decode_meta(
            h_slots, h_pos_badf, 6, max_slots, true, 2, 3, 100, f_slots, f_jstars).eligible);
    }

    std::printf("[PASS] test_b1_fork_decode_meta_exact_0ulp (%d cases bit-exact)\n", checked);
}

// ---------------------------------------------------------------------------
// 4. Exact 0-ULP ForkHistoryOverlay vs legacy full-vector fork slot_history copy
// ---------------------------------------------------------------------------
void test_fork_history_overlay_exact_0ulp() {
    const int32_t base_positions[] = {0, 1, 2, 3, 4, 16, 1024, 65536};
    int checked = 0;

    for (int32_t base_pos : base_positions) {
        const int32_t src_slot = 2;
        std::vector<int32_t> src_hist(static_cast<size_t>(base_pos));
        for (int32_t p = 0; p < base_pos; ++p) {
            src_hist[static_cast<size_t>(p)] = 1000 + (p * 17) % 50000;
        }
        // Inject image boundary tokens near base_pos to test vision masking parity!
        if (base_pos >= 2) src_hist[static_cast<size_t>(base_pos - 2)] = ds41::kImageTokenId;

        for (int F = 1; F <= 4; ++F) {
            for (int flen0 = 1; flen0 <= 4; ++flen0) {
                const int P = 6;
                int32_t f_slots[4]  = {12, 13, 14, 15};
                int32_t f_jstars[4] = {0, 1, 2, 4};
                int32_t f_lens[4]   = {flen0, 1, 1, 1};
                int32_t f_alts[4]   = {9001, 9002, ds41::kImageTokenId, 9004};
                int32_t f_cont[3]   = {9101, ds41::kImageTokenId, 9103};

                // Build legacy full-copy histories for src + forks.
                std::vector<std::vector<int32_t>> legacy_hist(16);
                legacy_hist[src_slot] = src_hist;
                for (int f = 0; f < F; ++f) {
                    const int32_t pos_s = base_pos + f_jstars[f] + 1;
                    const auto& sh = legacy_hist[src_slot];
                    auto& fh = legacy_hist[f_slots[f]];
                    const size_t copy_n = std::min<size_t>(sh.size(), static_cast<size_t>(std::max(0, pos_s)));
                    fh.assign(sh.begin(), sh.begin() + static_cast<ptrdiff_t>(copy_n));
                    if (static_cast<int32_t>(fh.size()) < pos_s + f_lens[f]) {
                        fh.resize(static_cast<size_t>(pos_s + f_lens[f]), 0);
                    }
                    fh[static_cast<size_t>(pos_s)] = f_alts[f];
                    if (f == 0) {
                        for (int fj = 1; fj < f_lens[f]; ++fj) {
                            fh[static_cast<size_t>(pos_s + fj)] = f_cont[fj - 1];
                        }
                    }
                }

                // Arm overlay (zero copy!).
                ds41::seam_overlap::ForkHistoryOverlay overlay;
                assert(overlay.arm(src_slot, base_pos, F, f_slots, f_jstars, f_lens, f_alts, f_cont, 3));

                // Simulate record_slot_history_locked on primary + fork rows, including
                // out-of-vocab quarantine of one fork continuation token to 0!
                std::vector<int32_t> overlay_src_hist = src_hist;
                for (int i = 0; i < P; ++i) {
                    const int32_t p = base_pos + i;
                    const int32_t tok = (i == 1) ? ds41::kImageTokenId : (7000 + i);
                    if (static_cast<size_t>(p) >= legacy_hist[src_slot].size()) {
                        legacy_hist[src_slot].resize(static_cast<size_t>(p) + 1u, ds41::kEngramPadTokenId);
                    }
                    legacy_hist[src_slot][static_cast<size_t>(p)] = tok;

                    if (static_cast<size_t>(p) >= overlay_src_hist.size()) {
                        overlay_src_hist.resize(static_cast<size_t>(p) + 1u, ds41::kEngramPadTokenId);
                    }
                    overlay_src_hist[static_cast<size_t>(p)] = tok;
                }
                // Quarantine fork 0's alt token (or cont[0] if flen0 >= 2) to 0 on BOTH paths.
                for (int f = 0; f < F; ++f) {
                    const int32_t pos_s = base_pos + f_jstars[f] + 1;
                    for (int fj = 0; fj < f_lens[f]; ++fj) {
                        int32_t tok = (fj == 0) ? f_alts[f] : f_cont[fj - 1];
                        if (f == 0 && fj == f_lens[0] - 1) tok = 0; // quarantined!
                        legacy_hist[f_slots[f]][static_cast<size_t>(pos_s + fj)] = tok;
                        assert(overlay.update_fork_token(f_slots[f], pos_s + fj, tok));
                    }
                    // Legacy mirror loop from record_slot_history_locked.
                    const int32_t end_p = base_pos + f_jstars[f];
                    if (static_cast<int32_t>(legacy_hist[f_slots[f]].size()) <= end_p) {
                        legacy_hist[f_slots[f]].resize(static_cast<size_t>(end_p) + 1u, ds41::kEngramPadTokenId);
                    }
                    for (int32_t p = base_pos; p <= end_p; ++p) {
                        legacy_hist[f_slots[f]][static_cast<size_t>(p)] = legacy_hist[src_slot][static_cast<size_t>(p)];
                    }
                }

                // Compare snapshot_toks4 bit-for-bit on EVERY fork row (both vision=false and vision=true)!
                for (bool vis : {false, true}) {
                    for (int f = 0; f < F; ++f) {
                        const int32_t fslot = f_slots[f];
                        const int fi = overlay.find_fork_index(fslot);
                        assert(fi == f);
                        const int32_t pos_s = base_pos + f_jstars[f] + 1;
                        for (int fj = 0; fj < f_lens[f]; ++fj) {
                            const int32_t pos = pos_s + fj;
                            const int64_t t0 = legacy_hist[fslot][static_cast<size_t>(pos)];
                            int64_t t4_legacy[4]{};
                            int64_t t4_overlay[4]{};

                            ds41::vision::build_engram_toks4_with_image_boundary(
                                t0,
                                [&](int sh) noexcept -> int64_t {
                                    const int p = pos - sh;
                                    if (p >= 0 && static_cast<size_t>(p) < legacy_hist[fslot].size()) {
                                        return static_cast<int64_t>(legacy_hist[fslot][static_cast<size_t>(p)]);
                                    }
                                    return ds41::kEngramPadTokenId;
                                },
                                t4_legacy, vis);

                            ds41::vision::build_engram_toks4_with_image_boundary(
                                t0,
                                [&](int sh) noexcept -> int64_t {
                                    return overlay.resolve_token(
                                        fi, pos - sh, overlay_src_hist.data(), overlay_src_hist.size());
                                },
                                t4_overlay, vis);

                            assert(std::memcmp(t4_legacy, t4_overlay, sizeof(t4_legacy)) == 0);
                            ++checked;
                        }
                    }
                }

                // Verify clear_if_touches_slot ignores unrelated slots and clears on src or any fork slot.
                overlay.clear_if_touches_slot(99);
                assert(overlay.active);
                overlay.clear_if_touches_slot(f_slots[F - 1]);
                assert(!overlay.active);
                assert(overlay.find_fork_index(f_slots[0]) == -1);
            }
        }
    }
    assert(checked > 300);

    // Invalid arm rejections.
    {
        ds41::seam_overlap::ForkHistoryOverlay ov;
        int32_t bad_self[1] = {2};
        int32_t dup_f[2]    = {5, 5};
        int32_t ok_f[2]     = {5, 6};
        int32_t j0[2]       = {0, 1};
        int32_t l1[2]       = {1, 1};
        int32_t alts[2]     = {10, 20};
        assert(!ov.arm(2, 10, 1, bad_self, j0, l1, alts));
        assert(!ov.active);
        assert(!ov.arm(2, 10, 2, dup_f, j0, l1, alts));
        assert(!ov.active);
        assert(!ov.arm(2, -1, 2, ok_f, j0, l1, alts));
        assert(!ov.arm(2, 10, 0, ok_f, j0, l1, alts));
        assert(!ov.arm(2, 10, 5, ok_f, j0, l1, alts));
        assert(ov.arm(2, 10, 2, ok_f, j0, l1, alts));
        assert(ov.touches_slot(2) && ov.touches_slot(5) && ov.touches_slot(6) && !ov.touches_slot(7));
        ov.clear_if_touches_slot(2);
        assert(!ov.active);
    }

    std::printf("[PASS] test_fork_history_overlay_exact_0ulp (%d fork-row toks4 checks bit-exact)\n", checked);
}

// ---------------------------------------------------------------------------
// 5. Concurrent DsparkStreamMailbox polling + DsparkSeamPrewarm
// ---------------------------------------------------------------------------
void test_dspark_seam_prewarm_and_mailbox_concurrency() {
    ds41::routing::History history{};
    uint16_t eids[ds41::routing::taps][ds41::kTopK]{};
    auto seed_tok = [&](int32_t tok, uint16_t base_e) {
        for (int t = 0; t < ds41::routing::taps; ++t) {
            for (int k = 0; k < ds41::kTopK; ++k) {
                eids[t][k] = static_cast<uint16_t>((base_e + t * 7 + k) % 384);
            }
        }
        history.commit(tok, eids, static_cast<uint8_t>((1u << ds41::routing::taps) - 1u));
    };

    const int32_t root_tok = 500;
    const int K = 7;
    int32_t prim[K] = {101, 102, 103, 104, 105, 106, 107};
    int32_t alt1[K] = {201, 202, -1,  204, 205, 206, 207};
    int32_t alt2[K] = {301, -1,  303, 304, -1,  306, 307};

    seed_tok(root_tok, 10);
    for (int j = 0; j < K; ++j) {
        seed_tok(prim[j], static_cast<uint16_t>(20 + j));
        if (alt1[j] >= 0) seed_tok(alt1[j], static_cast<uint16_t>(50 + j));
        if (alt2[j] >= 0) seed_tok(alt2[j], static_cast<uint16_t>(80 + j));
    }

    // 5a. Concurrent producer thread simulating GPU mailbox publishes j = 0..K-1.
    {
        ds41::engram_dpf::DsparkStreamMailbox mb{};
        mb.arm_host(1ULL, 1, K);
        std::atomic<bool> stream_done{false};

        std::thread gpu_sim([&]() {
            for (int j = 0; j < K; ++j) {
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                mb.tokens[j]      = prim[j];
                mb.alt_tokens[j]  = alt1[j];
                mb.alt2_tokens[j] = alt2[j];
                __atomic_store_n(&mb.published_steps, static_cast<uint32_t>(j + 1), __ATOMIC_RELEASE);
            }
            stream_done.store(true, std::memory_order_release);
        });

        ds41::seam_overlap::DsparkSeamPrewarm prewarm;
        prewarm.reset();
        prewarm.prewarm_root(root_tok, &history);

        int expected_j = 0;
        const int seen = ds41::seam_overlap::poll_mailbox_and_prewarm(
            &mb, 1, K, /*blocking_sync=*/false,
            [&](int j, int32_t p, int32_t a1, int32_t a2) noexcept {
                assert(j == expected_j);
                ++expected_j;
                prewarm.record_depth(j, p, a1, a2, &history);
            },
            [&]() noexcept { return stream_done.load(std::memory_order_acquire); },
            /*max_wait_us=*/50000);

        gpu_sim.join();
        assert(seen == K);
        assert(prewarm.polled_depths == K);
        assert(prewarm.resolve_root(root_tok, &history) == history.find(root_tok));
        for (int j = 0; j < K; ++j) {
            assert(prewarm.resolve_prim(j, prim[j], &history) == history.find(prim[j]));
            if (alt1[j] >= 0) assert(prewarm.resolve_alt1(j, alt1[j], &history) == history.find(alt1[j]));
            if (alt2[j] >= 0) assert(prewarm.resolve_alt2(j, alt2[j], &history) == history.find(alt2[j]));
        }

        // Strict validation fallback when post-sync token differs from mailbox token!
        seed_tok(999, 123);
        assert(prewarm.resolve_root(999, &history) == history.find(999));
        assert(prewarm.resolve_prim(0, 999, &history) == history.find(999));
        assert(prewarm.resolve_alt1(0, 999, &history) == history.find(999));
        assert(prewarm.resolve_alt2(0, 999, &history) == history.find(999));
    }

    // 5b. blocking_sync == true MUST return 0 immediately without spinning.
    {
        ds41::engram_dpf::DsparkStreamMailbox mb{};
        mb.arm_host(2ULL, 1, K);
        int calls = 0;
        const int seen = ds41::seam_overlap::poll_mailbox_and_prewarm(
            &mb, 1, K, /*blocking_sync=*/true,
            [&](int, int32_t, int32_t, int32_t) noexcept { ++calls; },
            []() noexcept { return false; });
        assert(seen == 0 && calls == 0);
    }

    // 5c. Early stream-done drain: GPU finishes after publishing only 3 of K=7 depths -> drains 3 & exits!
    {
        ds41::engram_dpf::DsparkStreamMailbox mb{};
        mb.arm_host(3ULL, 1, K);
        for (int j = 0; j < 3; ++j) {
            mb.tokens[j]      = prim[j];
            mb.alt_tokens[j]  = alt1[j];
            mb.alt2_tokens[j] = alt2[j];
        }
        __atomic_store_n(&mb.published_steps, 3u, __ATOMIC_RELEASE);

        ds41::seam_overlap::DsparkSeamPrewarm prewarm;
        prewarm.reset();
        const int seen = ds41::seam_overlap::poll_mailbox_and_prewarm(
            &mb, 1, K, /*blocking_sync=*/false,
            [&](int j, int32_t p, int32_t a1, int32_t a2) noexcept {
                prewarm.record_depth(j, p, a1, a2, &history);
            },
            []() noexcept { return true; },
            /*max_wait_us=*/50000);
        assert(seen == 3);
        assert(prewarm.polled_depths == 3);
        // Depths 3..6 fall back seamlessly to history.find()!
        for (int j = 0; j < K; ++j) {
            assert(prewarm.resolve_prim(j, prim[j], &history) == history.find(prim[j]));
        }
    }

    // 5d. Timeout cap prevents infinite spin if mailbox never advances and stream never finishes.
    {
        ds41::engram_dpf::DsparkStreamMailbox mb{};
        mb.arm_host(4ULL, 1, K);
        const auto t0 = std::chrono::steady_clock::now();
        const int seen = ds41::seam_overlap::poll_mailbox_and_prewarm(
            &mb, 1, K, /*blocking_sync=*/false,
            [](int, int32_t, int32_t, int32_t) noexcept {},
            []() noexcept { return false; },
            /*max_wait_us=*/500);
        const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        assert(seen == 0);
        assert(dt_us >= 400 && dt_us < 100000);
    }

    std::printf("[PASS] test_dspark_seam_prewarm_and_mailbox_concurrency\n");
}

// ---------------------------------------------------------------------------
// 6. DecodeGraphEnvSnapshot capture parity
// ---------------------------------------------------------------------------
void test_decode_graph_env_snapshot() {
    ds41::seam_overlap::DecodeGraphEnvSnapshot uninit{};
    assert(!uninit.valid);

    const auto snap = ds41::seam_overlap::DecodeGraphEnvSnapshot::from_values(
        true, false, true, true, false, true, ds41::p17g::HeadSplitMode::Force8);
    assert(snap.valid);
    assert(snap.longctx_opt == true);
    assert(snap.short_idx_skip == false);
    assert(snap.l2pf == true);
    assert(snap.decode_fused == true);
    assert(snap.longctx_shared_idx == false);
    assert(snap.longctx_cert_prune == true);
    assert(snap.head_split_mode == ds41::p17g::HeadSplitMode::Force8);

    std::printf("[PASS] test_decode_graph_env_snapshot\n");
}

} // namespace

int main() {
    test_prearmed_decode_graph_table();
    test_small_stack_buf();
    test_b1_fork_decode_meta_exact_0ulp();
    test_fork_history_overlay_exact_0ulp();
    test_dspark_seam_prewarm_and_mailbox_concurrency();
    test_decode_graph_env_snapshot();
    std::printf("ALL graph_seam_overlap host tests PASSED!\n");
    return 0;
}
