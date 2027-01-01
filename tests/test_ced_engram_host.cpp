// ============================================================================
// tests/test_ced_engram_host.cpp — Host Unit & 0-ULP Parity Tests
//
// Verifies all lossless optimizations & env kill-switches:
//   1. Generalized Local-Pair 356B Comp-KV (`LocalPairAnyMPlan`) across all 4
//      (s_odd, m_odd) parity cases (including live M=16250/16161/4111!).
//   2. Cyclic-4 SP Fused Indexer AG constants/env & L35/L36 continuation bounds.
//   3. Decode Engram L14 draft prefetch & DS41_ENGRAM_ASYNC_ROCE env gates.
//   4. 8-way Parallel Sharded `EngramHotCache::resolve_batch_parallel` 0-ULP
//      bit-exact parity vs serial `resolve_batch` (100% hit, 50% hit, 0% hit,
//      Tier-1 + Tier-2 mixed, error validation).
//   5. `EngramCoalescingPlan::execute_and_scatter_ptrs` 0-ULP parity vs
//      `execute_and_scatter` with Sparse A2A 268B direct-destination layout.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefix_resume.hpp"
#include "ds41_tp_policy.hpp"

namespace ds41::runtime {
inline constexpr int kEngramRowsPerLayer = static_cast<int>(ds41::engram_p32k_dbuf::kEngramRowsPerLayer);
} // namespace ds41::runtime

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static void run_parallel_for_threads(
    size_t n,
    size_t min_chunk,
    const std::function<void(size_t, size_t)>& fn,
    size_t max_threads = 8u
) {
    if (n == 0u) return;
    const size_t mc = std::max<size_t>(1u, min_chunk);
    const size_t nt = std::min(max_threads, (n + mc - 1u) / mc);
    if (nt <= 1u) {
        fn(0u, n);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (size_t t = 0u; t < nt; ++t) {
        const size_t s = (n * t) / nt;
        const size_t e = (n * (t + 1u)) / nt;
        if (s < e) {
            threads.emplace_back([&, s, e]() { fn(s, e); });
        }
    }
    for (auto& th : threads) th.join();
}

// ----------------------------------------------------------------------------
// Test 1: Generalized Local-Pair 356B Comp-KV (`LocalPairAnyMPlan`) coverage
// ----------------------------------------------------------------------------
static void test_local_pair_any_m_plan() {
    using namespace ds41::prefill_cqsp64;

    // Live regression shapes + all 4 (s_odd, m_odd) combinations
    const int test_ms[] = {
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        127, 128, 129, 2063, 4111, 8064, 8097, 8186, 16161, 16250, 16336, 16384
    };
    const size_t max_m_alloc = 16392u;
    const size_t ckv_cap_bytes = max_m_alloc * static_cast<size_t>(ds41::kHeadDim) * sizeof(float);
    const size_t lat_cap_bytes = max_m_alloc * static_cast<size_t>(ds41::kHeadDim) * 2u;

    for (int M : test_ms) {
        const int s = (M + 3) / 4;
        std::vector<int32_t> slots(static_cast<size_t>(M), 0);
        std::vector<int32_t> pos(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) pos[static_cast<size_t>(i)] = 1024 + i;
        assert(can_use_local_pair_comp_kv_any_m(
            /*shard_kv=*/true, /*world_size=*/4, /*ratio=*/2,
            M, s, slots.data(), pos.data(), false, false));

        const LocalPairAnyMPlan plan = LocalPairAnyMPlan::build(
            M, s, /*wg_rows=*/512, ckv_cap_bytes, lat_cap_bytes);
        assert(plan.valid);
        assert(plan.M == M);
        assert(plan.M_sp_stride == s);
        assert(plan.s_odd == ((s & 1) != 0));
        assert(plan.m_odd == ((M & 1) != 0));
        assert(plan.pairs_total == M / 2);

        // Simulate all 4 ranks producing local interior pairs + trailer raw rows + straddle pairs!
        std::vector<int> pair_hits(static_cast<size_t>(M / 2), 0);
        int trailer_raw[4][2];
        for (int r = 0; r < 4; ++r) {
            trailer_raw[r][0] = -1;
            trailer_raw[r][1] = -1;
        }

        for (int r = 0; r < 4; ++r) {
            const int r_off = r * s;
            const int m_sp = std::max(0, std::min(s, M - r_off));
            assert(plan.pairs_local[r] <= plan.pairs_stride);
            for (int p = 0; p < plan.pairs_local[r]; ++p) {
                const int g0 = r_off + plan.loc_pair_row0[r] + 2 * p;
                const int g1 = g0 + 1;
                assert((g0 & 1) == 0);
                assert(g1 < M);
                assert(g0 / 2 == plan.g_pair0[r] + p);
                pair_hits[static_cast<size_t>(plan.g_pair0[r] + p)] += 1;
            }
            if (plan.s_odd && plan.bdy_local_row[r] >= 0) {
                assert(plan.bdy_local_row[r] < m_sp);
                trailer_raw[r][0] = r_off + plan.bdy_local_row[r];
            }
            if (r == 3 && plan.m_odd) {
                assert(plan.carry_local_row >= 0 && plan.carry_local_row < m_sp);
                trailer_raw[3][plan.s_odd ? 1 : 0] = r_off + plan.carry_local_row;
            }
        }

        if (plan.s_odd) {
            assert(trailer_raw[0][0] == s - 1 && trailer_raw[1][0] == s);
            assert(plan.straddle_pair0 == (s - 1) / 2);
            pair_hits[static_cast<size_t>(plan.straddle_pair0)] += 1;

            assert(trailer_raw[2][0] == 3 * s - 1 && trailer_raw[3][0] == 3 * s);
            assert(plan.straddle_pair1 == (3 * s - 1) / 2);
            pair_hits[static_cast<size_t>(plan.straddle_pair1)] += 1;
        }

        if (plan.m_odd) {
            assert(trailer_raw[3][plan.s_odd ? 1 : 0] == M - 1);
        }

        for (int p = 0; p < M / 2; ++p) {
            assert(pair_hits[static_cast<size_t>(p)] == 1);
        }
    }

    // Negative boundary checks: M < 16, odd p0, has_spec_snapshot, has_active_fork
    std::vector<int32_t> s128(128, 0), p128_even(128), p128_odd(128);
    for (int i = 0; i < 128; ++i) { p128_even[i] = i; p128_odd[i] = i + 1; }
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 15, 4, s128.data(), p128_even.data(), false, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_odd.data(), false, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_even.data(), true, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_even.data(), false, true));
    std::printf("[PASS] test_local_pair_any_m_plan (all 4 parity cases, M=16..16384)\n");
}

// ----------------------------------------------------------------------------
// Test 2: Cyclic-4 SP Fused Indexer AG & L35/L36 Continuation invariants
// ----------------------------------------------------------------------------
static void test_cyclic4_p18e_invariants() {
    using namespace ds41::cyclic4_ced;
    static_assert(kC4IdxTopkRowBytes == 2064, "kC4IdxTopkRowBytes must be 2064");
    static_assert(kC4IdxTopkRowU4 == 129, "kC4IdxTopkRowU4 must be 129");
    static_assert(kC4IdxTopkRowBytes == kC4IdxTopkRowU4 * 16, "16B uint4 alignment");

    assert(env_ced_c4_fused_idx_ag() == true);
    assert(env_ced_c4_cont_min_m() == 500);
    assert(env_ced_c4_exit_layer() == 37);

    // Exact SWA-128 cone widths at L34..L38:
    assert(ced_win_tail(34) == 763);
    assert(ced_win_tail(35) == 636);
    assert(ced_win_tail(36) == 509);
    assert(ced_win_tail(37) == 382);
    // L35 & L36 stay in Cyclic-4 SP; L37 exits cleanly right BEFORE DSpark tap 0 (L37)!
    assert(ced_win_tail(35) >= env_ced_c4_cont_min_m());
    assert(ced_win_tail(36) >= env_ced_c4_cont_min_m());
    assert(ced_win_tail(37) < env_ced_c4_cont_min_m());
    assert(env_ced_c4_exit_layer() == ds41::kDsparkTargetLayers[0]);
    std::printf("[PASS] test_cyclic4_p18e_invariants (fused idx AG + L35/L36 continuation)\n");
}

// ----------------------------------------------------------------------------
// Test 3: Decode Engram L14 draft prefetch & Async RoCE env gates
// ----------------------------------------------------------------------------
static void test_decode_engram_p18e_gates() {
    using namespace ds41::engram_dpf;
    // Explicit overrides remain opt-in for multi-slot drafts.
    // tests the single-slot automatic policy separately.
    assert(parse_engram_draft_prefetch_l14_str(nullptr) == false);
    assert(parse_engram_draft_prefetch_l14_str("") == false);
    assert(parse_engram_draft_prefetch_l14_str("1") == true);
    assert(parse_engram_draft_prefetch_l14_str("on") == true);
    assert(parse_engram_draft_prefetch_l14_str("0") == false);
    assert(parse_engram_draft_prefetch_l14_str("false") == false);
    assert(parse_engram_draft_prefetch_l14_str("off") == false);

    assert(parse_engram_async_roce_str(nullptr) == true);
    assert(parse_engram_async_roce_str("") == true);
    assert(parse_engram_async_roce_str("1") == true);
    assert(parse_engram_async_roce_str("0") == false);
    assert(parse_engram_async_roce_str("false") == false);
    assert(parse_engram_async_roce_str("off") == false);

    // Verify independent L1 & L14 StepPrefetchCache instances stay isolated
    StepPrefetchCache c_l1;
    StepPrefetchCache c_l14;
    c_l1.begin_step();
    c_l14.begin_step();
    std::array<uint8_t, kRawRowBytes> row_l1{};
    std::array<uint8_t, kRawRowBytes> row_l14{};
    std::array<uint8_t, kRawRowBytes> out{};
    for (size_t i = 0; i < kRawRowBytes; ++i) {
        row_l1[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
        row_l14[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    }
    assert(c_l1.insert(1u, 42u, row_l1.data()));
    assert(c_l14.insert(14u, 42u, row_l14.data()));
    assert(c_l1.contains(1u, 42u) && !c_l1.contains(14u, 42u));
    assert(c_l14.contains(14u, 42u) && !c_l14.contains(1u, 42u));
    assert(c_l1.lookup(1u, 42u, out.data()) && out == row_l1);
    assert(c_l14.lookup(14u, 42u, out.data()) && out == row_l14);
    std::printf("[PASS] test_decode_engram_p18e_gates (L14 draft prefetch + async RoCE gates)\n");
}

// ----------------------------------------------------------------------------
// Test 4: `EngramHotCache::resolve_batch_parallel` 0-ULP parity + speedup
// ----------------------------------------------------------------------------
static void test_engram_hot_cache_parallel_resolve() {
    using namespace ds41::engram;

    HotCacheConfig cfg{};
    cfg.entry_bytes = kPhysicalRowBytes;
    cfg.tier1_budget_bytes = 2u * 1024u * 1024u;
    cfg.tier2_budget_bytes = 32u * 1024u * 1024u;
    cfg.verify_integrity = false;
    cfg.admit_misses_to_tier2 = true;

    EngramHotCache cache_serial;
    EngramHotCache cache_par;
    assert(cache_serial.init(cfg));
    assert(cache_par.init(cfg));

    // Seed 256 Tier-1 entries + 8192 Tier-2 entries (identically into both caches)
    constexpr size_t kT1Count = 256u;
    constexpr size_t kT2Count = 8192u;
    std::vector<uint8_t> t1_payloads(kT1Count * kPhysicalRowBytes);
    std::vector<StaticZipfHotTable::EntryInput> t1_in(kT1Count);
    for (size_t i = 0; i < kT1Count; ++i) {
        uint8_t* p = t1_payloads.data() + i * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 31u + b * 17u + 3u) & 0xFFu);
        }
        t1_in[i].key = EngramKey{1u, 0u, 1u, static_cast<uint64_t>(100000u + i)};
        t1_in[i].data = p;
    }
    assert(cache_serial.build_tier1(t1_in));
    assert(cache_par.build_tier1(t1_in));

    std::vector<uint8_t> t2_payloads(kT2Count * kPhysicalRowBytes);
    std::vector<EngramMiss> seed_misses(kT2Count);
    for (size_t i = 0; i < kT2Count; ++i) {
        uint8_t* p = t2_payloads.data() + i * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 53u + b * 29u + 7u) & 0xFFu);
        }
        const uint16_t lid = (i & 1u) ? 14u : 1u;
        seed_misses[i].lookup_index = static_cast<uint32_t>(i);
        seed_misses[i].key = EngramKey{lid, 0u, 1u, static_cast<uint64_t>(i * 7u + 11u)};
        seed_misses[i].dst_buf = p;
        seed_misses[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
    }
    cache_serial.commit_misses(seed_misses);
    cache_par.commit_misses(seed_misses);

    // Helper verifying 0-ULP parity between serial and parallel resolve_batch
    auto verify_batch = [&](const std::vector<EngramKey>& keys, const char* tag) {
        const uint32_t K = static_cast<uint32_t>(keys.size());
        std::vector<uint8_t> buf_s(static_cast<size_t>(K) * kPhysicalRowBytes, 0xA5u);
        std::vector<uint8_t> buf_p(static_cast<size_t>(K) * kPhysicalRowBytes, 0xA5u);
        std::vector<EngramLookup> lk_s(K), lk_p(K);
        for (uint32_t i = 0u; i < K; ++i) {
            lk_s[i] = EngramLookup{keys[i], static_cast<uint64_t>(i) * 4096u, buf_s.data() + static_cast<size_t>(i) * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), i};
            lk_p[i] = EngramLookup{keys[i], static_cast<uint64_t>(i) * 4096u, buf_p.data() + static_cast<size_t>(i) * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), i};
        }
        ResolveBatchResult res_s, res_p;
        auto ts0 = std::chrono::steady_clock::now();
        assert(cache_serial.resolve_batch(lk_s.data(), K, res_s));
        auto ts1 = std::chrono::steady_clock::now();
        assert(cache_par.resolve_batch_parallel(lk_p.data(), K, res_p, [&](size_t n, size_t mc, auto&& fn) {
            run_parallel_for_threads(n, mc, fn, 8u);
        }));
        auto tp1 = std::chrono::steady_clock::now();

        assert(res_s.tier1_hits == res_p.tier1_hits);
        assert(res_s.tier2_hits == res_p.tier2_hits);
        assert(res_s.nvme_misses == res_p.nvme_misses);
        assert(res_s.integrity_rejections == res_p.integrity_rejections);
        assert(res_s.misses.size() == res_p.misses.size());
        assert(res_s.read_requests.size() == res_p.read_requests.size());
        for (size_t mi = 0; mi < res_s.misses.size(); ++mi) {
            assert(res_s.misses[mi].lookup_index == res_p.misses[mi].lookup_index);
            assert(res_s.misses[mi].key == res_p.misses[mi].key);
            assert(res_s.misses[mi].nvme_file_offset == res_p.misses[mi].nvme_file_offset);
            assert(res_s.read_requests[mi].file_offset == res_p.read_requests[mi].file_offset);
            assert(res_s.read_requests[mi].byte_len == res_p.read_requests[mi].byte_len);
        }
        assert(std::memcmp(buf_s.data(), buf_p.data(), buf_s.size()) == 0);
        const double ser_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        const double par_ms = std::chrono::duration<double, std::milli>(tp1 - ts1).count();
        std::printf("[PASS] resolve_batch_parallel %-14s K=%u t1=%u t2=%u miss=%u (serial=%.2fms par=%.2fms)\n",
                    tag, K, res_p.tier1_hits, res_p.tier2_hits, res_p.nvme_misses, ser_ms, par_ms);
    };

    // Case A: 100% hit (K=32768, L1 + L14 Tier-2 + Tier-1)
    {
        std::vector<EngramKey> keys(32768u);
        for (size_t i = 0; i < keys.size(); ++i) {
            if ((i & 31u) == 0u) {
                keys[i] = t1_in[i % kT1Count].key;
            } else {
                keys[i] = seed_misses[(i * 97u) % kT2Count].key;
            }
        }
        verify_batch(keys, "100%_hit_32K");
    }
    // Case B: 50% hit / 50% miss (K=16384, verifies canonical miss order!)
    {
        std::vector<EngramKey> keys(16384u);
        for (size_t i = 0; i < keys.size(); ++i) {
            if ((i & 1u) == 0u) {
                keys[i] = seed_misses[(i * 37u) % kT2Count].key;
            } else {
                keys[i] = EngramKey{1u, 0u, 1u, static_cast<uint64_t>(9000000u + i)};
            }
        }
        verify_batch(keys, "50%_hit_16K");
    }
    // Case C: 0% hit (K=4096)
    {
        std::vector<EngramKey> keys(4096u);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = EngramKey{14u, 0u, 1u, static_cast<uint64_t>(8000000u + i)};
        }
        verify_batch(keys, "0%_hit_4K");
    }
    // Case D: Error validation (null dst_buf)
    {
        std::vector<EngramLookup> bad_lks(2048u);
        std::vector<uint8_t> tmp(2048u * kPhysicalRowBytes, 0u);
        for (size_t i = 0; i < bad_lks.size(); ++i) {
            bad_lks[i] = EngramLookup{seed_misses[i % kT2Count].key, 0u, tmp.data() + i * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), static_cast<uint32_t>(i)};
        }
        bad_lks[1500].dst_buf = nullptr;
        ResolveBatchResult res_bad;
        assert(!cache_par.resolve_batch_parallel(bad_lks.data(), 2048u, res_bad, [&](size_t n, size_t mc, auto&& fn) {
            run_parallel_for_threads(n, mc, fn, 8u);
        }));
    }
}

// ----------------------------------------------------------------------------
// Test 5: `EngramCoalescingPlan::execute_and_scatter_ptrs` 0-ULP parity
// ----------------------------------------------------------------------------
static void test_coalesce_scatter_ptrs() {
    using namespace ds41::engram;

    // Create a temporary packed4k binary file (16 pages = 240 rows, 15 rows/page)
    std::string path = "/tmp/ds41_test_p18e_scatter_ptrs_" + std::to_string(::getpid()) + ".bin";
    constexpr size_t kNumPages = 16u;
    constexpr size_t kRowsTotal = kNumPages * kRowsPerPackedPage;
    std::vector<uint8_t> file_bytes(kNumPages * kPageBytes, 0u);
    for (size_t r = 0; r < kRowsTotal; ++r) {
        const uint64_t p_off = packed_page_file_offset(r);
        const uint32_t in_p  = packed_row_offset_in_page(r);
        uint8_t* dst = file_bytes.data() + p_off + in_p;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            dst[b] = static_cast<uint8_t>((r * 41u + b * 19u + 9u) & 0xFFu);
        }
    }
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(file_bytes.data(), 1u, file_bytes.size(), f) == file_bytes.size());
        std::fclose(f);
    }

    RawUringEngramReader reader;
    ReaderOptions rcfg{};
    rcfg.slab_bytes = 64u * 1024u;
    {   // A probe that runs out of time at open() must leave a working reader.
        RawUringEngramReader slow;
        ReaderOptions scfg = rcfg;
        scfg.pad_probe_timeout_ms = 0u;
        assert(slow.open(path.c_str(), scfg));
        auto slab = slow.acquire_slab_lease();
        assert(slab);
        assert(!slow.is_ring_poisoned());
        assert(slow.read_one(0u, slab.data(), static_cast<uint32_t>(kPageBytes)));
        assert(std::memcmp(slab.data(), file_bytes.data(), kPageBytes) == 0);
        std::printf("  probe timeout: o_direct=%d io_uring=%d, reader works\n",
                    int(slow.is_o_direct()), int(slow.using_io_uring()));
    }
    assert(reader.open(path.c_str(), rcfg));
    auto lease = reader.acquire_slab_lease();
    assert(lease);

    // Build 96 scattered miss tasks across the 16 pages
    constexpr size_t K = 96u;
    std::vector<CoalescedPageTask> tasks(K);
    for (size_t i = 0; i < K; ++i) {
        const uint64_t local_row = (i * 17u + 3u) % kRowsTotal;
        tasks[i] = CoalescedPageTask{
            packed_page_file_offset(local_row),
            static_cast<uint32_t>(i),
            static_cast<uint16_t>(packed_row_offset_in_page(local_row)),
            static_cast<uint16_t>(i)
        };
    }

    EngramCoalescingPlan plan;
    assert(plan.build(tasks.data(), K, reader.max_sqe_bytes(), 1u));

    // Reference: contiguous `execute_and_scatter`
    std::vector<uint8_t> ref_raw(K * kPhysicalRowBytes, 0xEEu);
    assert(plan.execute_and_scatter(
        reader, lease, ref_raw.data(), kPhysicalRowBytes,
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    // Direct-Destination: mixed `q_raw_dst` (own quarter) + `sparse_tx` (268B entries with 4B headers!)
    std::vector<uint8_t> q_raw_dst(K * kPhysicalRowBytes, 0xCCu);
    std::vector<uint8_t> sparse_tx(K * kSparseA2aEntryBytes, 0xDDu);
    std::vector<uint8_t*> dst_ptrs(K, nullptr);
    for (size_t i = 0; i < K; ++i) {
        if ((i & 1u) == 0u) {
            dst_ptrs[i] = q_raw_dst.data() + i * kPhysicalRowBytes;
        } else {
            uint8_t* ent = sparse_tx.data() + i * kSparseA2aEntryBytes;
            uint32_t hdr = 0u;
            assert(pack_sparse_a2a_header(static_cast<uint32_t>(i), static_cast<uint32_t>(i % 24u), hdr));
            std::memcpy(ent, &hdr, sizeof(hdr));
            dst_ptrs[i] = ent + kSparseA2aHeaderBytes;
        }
    }
    assert(plan.execute_and_scatter_ptrs(
        reader, lease, dst_ptrs.data(),
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    // Verify 0-ULP byte-exact parity AND intact 4-byte Sparse A2A headers!
    for (size_t i = 0; i < K; ++i) {
        const uint8_t* ref_p = ref_raw.data() + i * kPhysicalRowBytes;
        assert(std::memcmp(ref_p, dst_ptrs[i], kPhysicalRowBytes) == 0);
        if ((i & 1u) != 0u) {
            uint32_t lm = 0u, h = 0u;
            assert(read_sparse_a2a_entry_header(
                sparse_tx.data() + i * kSparseA2aEntryBytes, static_cast<uint32_t>(K), lm, h));
            assert(lm == static_cast<uint32_t>(i) && h == static_cast<uint32_t>(i % 24u));
        }
    }

    // Negative check: null pointer inside dst_ptrs fails closed BEFORE touching buffers
    dst_ptrs[50] = nullptr;
    assert(!plan.execute_and_scatter_ptrs(
        reader, lease, dst_ptrs.data(),
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    reader.close();
    ::unlink(path.c_str());
    std::printf("[PASS] test_coalesce_scatter_ptrs (0-ULP direct-dst + intact 268B headers)\n");
}

// ----------------------------------------------------------------------------
// Test 6: decode compact RoCE wire helpers, env gates, & K-cap policy
// ----------------------------------------------------------------------------
static void test_pass25a_decode_engram_helpers() {
    using namespace ds41::engram_dpf;

    // 1. Env parsers default ON and obey explicit disable/enable tokens
    assert(parse_engram_decode_compact_roce_str(nullptr) == true);
    assert(parse_engram_decode_compact_roce_str("") == true);
    assert(parse_engram_decode_compact_roce_str("1") == true);
    assert(parse_engram_decode_compact_roce_str("0") == false);
    assert(parse_engram_decode_compact_roce_str("off") == false);
    assert(parse_engram_decode_compact_roce_str("false") == false);
    assert(parse_engram_decode_compact_roce_str("no") == false);

    assert(parse_engram_pf_pin_str(nullptr) == true);
    assert(parse_engram_pf_pin_str("") == true);
    assert(parse_engram_pf_pin_str("1") == true);
    assert(parse_engram_pf_pin_str("0") == false);
    assert(parse_engram_pf_pin_str("off") == false);
    assert(parse_engram_pf_pin_str("false") == false);

    // 2. Multi-user draft prefetch K-cap policy matches live C4/C8/C16 K budgets
    assert(select_draft_pf_k_cap(1, 7) == 7);
    assert(select_draft_pf_k_cap(2, 6) == 6);
    assert(select_draft_pf_k_cap(4, 4) == 4);
    assert(select_draft_pf_k_cap(6, 5) == 3);
    assert(select_draft_pf_k_cap(8, 5) == 3);
    assert(select_draft_pf_k_cap(8, 2) == 2);
    assert(select_draft_pf_k_cap(12, 5) == 2);
    assert(select_draft_pf_k_cap(16, 4) == 2);
    assert(select_draft_pf_k_cap(16, 1) == 1);
    assert(select_draft_pf_k_cap(16, 0) == 0);

    // 3. Compact 268B wire format round-trip + fail-closed bounds check
    static_assert(kDecodeCompactHdrBytes == 4u);
    static_assert(kDecodeCompactEntryBytes == 268u);
    std::array<uint8_t, kDecodeCompactEntryBytes> entry{};
    std::array<uint8_t, kRawRowBytes> payload{};
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 23u + 11u) & 0xFFu);
    }
    write_decode_compact_entry(entry.data(), 767u, payload.data());
    uint32_t decoded_idx = 0u;
    assert(read_decode_compact_entry_idx(entry.data(), 768u, decoded_idx));
    assert(decoded_idx == 767u);
    assert(std::memcmp(entry.data() + kDecodeCompactHdrBytes, payload.data(), kRawRowBytes) == 0);

    // Fail-closed on out-of-range flat_row_idx
    uint32_t oob_idx = 123u;
    assert(!read_decode_compact_entry_idx(entry.data(), 767u, oob_idx));
    assert(!read_decode_compact_entry_idx(entry.data(), 0u, oob_idx));
    // 4. Extended non-SP compact 268B RoCE ceiling (`M <= 1024 && M < sp_min_m`)
    static_assert(kCompactRoceMaxM == 1024, "kCompactRoceMaxM must cover BINV=1 M<=1024");
    // DS41_SP_MIN_M=1025: compact AllGather up to 1,024 rows.
    assert(can_use_compact_roce_m(1, 1025) == true);
    assert(can_use_compact_roce_m(96, 1025) == true);
    assert(can_use_compact_roce_m(162, 1025) == true);
    assert(can_use_compact_roce_m(403, 1025) == true);
    assert(can_use_compact_roce_m(1024, 1025) == true);
    assert(can_use_compact_roce_m(1025, 1025) == false);
    assert(can_use_compact_roce_m(0, 1025) == false);
    // Default: from 640 rows on SP Sparse A2A instead of compact AllGather, with and without BINV=1.
    unsetenv("DS41_SP_MIN_M");
    for (const bool binv : {false, true}) {
        const int sp_min = ds41::prefix_resume::sp_min_rows_from_env(binv, 4);
        assert(can_use_compact_roce_m(639, sp_min) == true);
        assert(can_use_compact_roce_m(640, sp_min) == false);
        assert(can_use_compact_roce_m(800, sp_min) == false);
    }
    // Three ranks run SP from 256 rows, so the compact AllGather ends there.
    assert(can_use_compact_roce_m(255, ds41::prefix_resume::sp_min_rows_from_env(true, 3)));
    assert(!can_use_compact_roce_m(256, ds41::prefix_resume::sp_min_rows_from_env(true, 3)));

    // 5. Compact 268B wire round-trip at M=403 (9,672 total rows, 2.59 MiB << 16 MiB MR)
    {
        constexpr uint32_t kTotalM403 = 403u * 24u;
        static_assert(static_cast<size_t>(kTotalM403) * kDecodeCompactEntryBytes < 16u * 1024u * 1024u,
                      "M=403 compact 268B payload must fit well inside 16 MiB RoCE MR");
        std::array<uint8_t, kDecodeCompactEntryBytes> ent403{};
        assert(write_decode_compact_entry(ent403.data(), kTotalM403 - 1u, payload.data()));
        uint32_t dec403 = 0u;
        assert(read_decode_compact_entry_idx(ent403.data(), kTotalM403, dec403));
        assert(dec403 == kTotalM403 - 1u);
        assert(!read_decode_compact_entry_idx(ent403.data(), kTotalM403 - 1u, dec403));
    }
    std::printf("[PASS] test_pass25a_decode_engram_helpers (compact 268B wire M<=1024 + K-cap + env gates)\n");
}

// Simulated pairwise full-duplex RoCE link that enforces lockstep (nbytes, seq) matching
// between two peer ranks, mirroring DualRailRoceLink::exchange_full_duplex().
struct SimRocePipe {
    std::mutex mu;
    std::condition_variable cv;
    bool ready[2] = {false, false};
    bool done[2] = {false, false};
    bool aborted = false;
    size_t nbytes[2] = {0u, 0u};
    uint32_t seq[2] = {0u, 0u};
    bool rsbal[2] = {false, false};
    std::vector<uint8_t> tx[2];
    int fail_on_call[2] = {0, 0}; // 1-indexed call to fail; 0 = never fail
    int call_count[2] = {0, 0};
    uint64_t generation = 0u;
    int rsbal_true_calls = 0;
    int rsbal_false_calls = 0;

    bool exchange(int side, const uint8_t* send_buf, uint8_t* recv_buf,
                  size_t bytes, uint32_t s, bool dual_rail) {
        std::unique_lock<std::mutex> lk(mu);
        ++call_count[side];
        if (aborted || (fail_on_call[side] > 0 && call_count[side] == fail_on_call[side])) {
            aborted = true;
            cv.notify_all();
            return false;
        }
        const uint64_t my_gen = generation;
        ready[side] = true;
        done[side] = false;
        nbytes[side] = bytes;
        seq[side] = s;
        rsbal[side] = dual_rail;
        tx[side].assign(send_buf, send_buf + bytes);
        if (dual_rail) ++rsbal_true_calls;
        else           ++rsbal_false_calls;
        const int other = 1 - side;
        if (ready[other]) {
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return ready[other] || aborted || generation != my_gen; });
        }
        if (aborted) return false;
        const bool match = (nbytes[other] == bytes && seq[other] == s);
        if (match && bytes > 0u) {
            std::memcpy(recv_buf, tx[other].data(), bytes);
        }
        done[side] = true;
        if (done[other]) {
            ready[0] = ready[1] = false;
            done[0] = done[1] = false;
            nbytes[0] = nbytes[1] = 0u;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return aborted || generation != my_gen; });
        }
        return !aborted && match;
    }
};

struct SimRoceLink {
    SimRocePipe* pipe = nullptr;
    int side = 0;
    size_t cap_bytes = 16u * 1024u * 1024u;
    std::vector<uint8_t> send_buf;
    std::vector<uint8_t> recv_buf;

    SimRoceLink(SimRocePipe* p, int s, size_t cap = 16u * 1024u * 1024u)
        : pipe(p), side(s), cap_bytes(cap), send_buf(cap, 0u), recv_buf(cap, 0u) {}

    size_t direct_wire_capacity_bytes() const noexcept { return cap_bytes; }
    uint8_t* direct_wire_send_ptr() noexcept { return send_buf.data(); }
    const uint8_t* direct_wire_recv_ptr() const noexcept { return recv_buf.data(); }

    bool exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail) {
        if (!pipe || nbytes > cap_bytes) return false;
        return pipe->exchange(side, send_buf.data(), recv_buf.data(), nbytes, seq, force_dual_rail);
    }
};

// Shipped ClusterMesh::can_compact_engram_roce, can_async_prefill_engram_roce, and
// hypercube_allgather_compact_268b extracted straight from src/engine/06_cluster_mesh.cuh.
struct CompactEngramMesh {
    static constexpr size_t kRoceBufBytes = 16u * 1024u * 1024u;
    int rank_ = 0;
    int world_size_ = 2;
    ds41::tp::TpFeaturePolicy tp_policy_ = ds41::tp::tp_feature_policy(2);
    struct { bool direct_mr_active() const noexcept { return true; } } ring_proxy_;
    bool connected_ = true;
    bool poisoned_ = false;
    bool ring_direct_enabled_ = true;
    bool ring_prefill_ag_enabled_ = true;
    bool ring_prefill_rs_enabled_ = true;
    bool rsbal_enabled_ = true;
    bool ring_fault_flag_ = false;
    int drain_calls_ = 0;
    uint32_t engram_seq_ = 100u;
    std::array<std::unique_ptr<SimRoceLink>, 4> peer_links_{};

    bool ring_direct_active() const noexcept { return ring_direct_enabled_; }
    bool drain_legacy_qp_gpu_reads() noexcept { ++drain_calls_; return !poisoned_; }
    bool check_ring_fault(bool /*from_bg_thread*/) const noexcept { return !ring_fault_flag_; }

#include "engram_compact_mesh.inc"
};

void test_compact_268b_w2_and_w4() {
    using ds41::engram::kPhysicalRowBytes;
    using ds41::engram_dpf::kDecodeCompactEntryBytes;
    using ds41::engram_dpf::write_decode_compact_entry;
    constexpr size_t kRowsPerTok = ds41::runtime::kEngramRowsPerLayer; // 24

    // 1. Policy + capacity gating on W=2 (peer_links_[2] and peer_links_[3] stay nullptr!).
    {
        SimRocePipe pipe01;
        CompactEngramMesh m0;
        m0.rank_ = 0;
        m0.world_size_ = 2;
        m0.tp_policy_ = ds41::tp::tp_feature_policy(2);
        m0.peer_links_[1] = std::make_unique<SimRoceLink>(&pipe01, 0);
        // Explicitly verify peer_links_[2] == nullptr and peer_links_[3] == nullptr!
        assert(m0.peer_links_[2] == nullptr && m0.peer_links_[3] == nullptr);

        for (int M : {1, 6, 32, 96, 256, 512, 1024}) {
            assert(m0.can_compact_engram_roce(M));
        }
        assert(!m0.can_compact_engram_roce(0));
        assert(!m0.can_compact_engram_roce(1025));
        assert(m0.can_async_prefill_engram_roce());

        // Small wire cap rejects oversized M cleanly on W=2.
        m0.peer_links_[1]->cap_bytes = 24u * kDecodeCompactEntryBytes; // fits M=1 only
        assert(m0.can_compact_engram_roce(1));
        assert(!m0.can_compact_engram_roce(2));

        // Poisoned / disconnected / W=3 (compact_engram=false) all return false.
        m0.peer_links_[1]->cap_bytes = 16u * 1024u * 1024u;
        m0.poisoned_ = true;
        assert(!m0.can_compact_engram_roce(1));
        assert(!m0.can_async_prefill_engram_roce());
        m0.poisoned_ = false;
        m0.world_size_ = 3;
        m0.tp_policy_ = ds41::tp::tp_feature_policy(3);
        assert(!m0.tp_policy_.compact_engram);
        assert(!m0.can_compact_engram_roce(1));
        assert(!m0.can_async_prefill_engram_roce());
    }

    // 2. Full 2-rank (W=2) 0-ULP bit-exact scatter across M in {1, 6, 32, 96, 256, 1024}
    //    and ownership splits (0/N, N/0, 1/N-1, balanced N/2).
    auto run_w2_case = [&](int M, int split_mode, bool from_bg) {
        const size_t total_rows = static_cast<size_t>(M) * kRowsPerTok;
        std::vector<uint8_t> truth(total_rows * kPhysicalRowBytes, 0u);
        std::vector<uint8_t> tx[2];
        size_t cnt[2] = {0u, 0u};

        for (size_t idx = 0u; idx < total_rows; ++idx) {
            uint8_t* row = truth.data() + idx * kPhysicalRowBytes;
            for (size_t b = 0u; b < kPhysicalRowBytes; ++b) {
                row[b] = static_cast<uint8_t>(((idx * 131u) ^ (b * 17u) ^ static_cast<size_t>(M)) & 0xFFu);
            }
            int owner = 0;
            if (split_mode == 0)      owner = 1;                       // 0 / N
            else if (split_mode == 1) owner = 0;                       // N / 0
            else if (split_mode == 2) owner = (idx == 0u) ? 0 : 1;     // 1 / N-1
            else                      owner = static_cast<int>((idx * 7u + 3u) & 1u); // balanced

            const size_t pos = tx[owner].size();
            tx[owner].resize(pos + kDecodeCompactEntryBytes);
            assert(write_decode_compact_entry(tx[owner].data() + pos, static_cast<uint32_t>(idx), row));
            ++cnt[owner];
        }

        SimRocePipe pipe01;
        CompactEngramMesh mesh[2];
        for (int r = 0; r < 2; ++r) {
            mesh[r].rank_ = r;
            mesh[r].world_size_ = 2;
            mesh[r].tp_policy_ = ds41::tp::tp_feature_policy(2);
            mesh[r].engram_seq_ = 77u;
            mesh[r].peer_links_[r ^ 1] = std::make_unique<SimRoceLink>(&pipe01, r);
            // peer_links_[2] and peer_links_[3] remain nullptr on W=2!
            assert(mesh[r].peer_links_[2] == nullptr && mesh[r].peer_links_[3] == nullptr);
        }

        std::vector<uint8_t> dst[2];
        dst[0].assign(total_rows * kPhysicalRowBytes, 0xCCu);
        dst[1].assign(total_rows * kPhysicalRowBytes, 0xDDu);
        bool ok[2] = {false, false};

        std::thread t0([&]() {
            ok[0] = mesh[0].hypercube_allgather_compact_268b(
                cnt[0] ? tx[0].data() : nullptr, cnt[0], total_rows, dst[0].data(), from_bg);
        });
        std::thread t1([&]() {
            ok[1] = mesh[1].hypercube_allgather_compact_268b(
                cnt[1] ? tx[1].data() : nullptr, cnt[1], total_rows, dst[1].data(), from_bg);
        });
        t0.join();
        t1.join();

        assert(ok[0] && ok[1]);
        assert(mesh[0].engram_seq_ == 79u && mesh[1].engram_seq_ == 79u); // exact +2 symmetry
        assert(!mesh[0].poisoned_ && !mesh[1].poisoned_);
        assert(mesh[0].drain_calls_ == (from_bg ? 0 : 1));
        assert(std::memcmp(dst[0].data(), truth.data(), truth.size()) == 0);
        assert(std::memcmp(dst[1].data(), truth.data(), truth.size()) == 0);

        const size_t sym0_bytes = std::max(cnt[0], cnt[1]) * kDecodeCompactEntryBytes;
        if (sym0_bytes >= 16384u) {
            assert(pipe01.rsbal_true_calls == 2); // both ranks used dual-rail on data exchange
        } else {
            assert(pipe01.rsbal_true_calls == 0);
        }
    };

    for (int M : {1, 6, 32, 96, 256, 1024}) {
        run_w2_case(M, 3, /*from_bg=*/true);
    }
    run_w2_case(1, 0, /*from_bg=*/true);  // 0 / N
    run_w2_case(1, 1, /*from_bg=*/true);  // N / 0
    run_w2_case(6, 2, /*from_bg=*/false); // 1 / N-1, main-thread sync path

    // 3. Full 4-rank (W=4) parity check including (0,1) pair having sym0 == 0 (+4 seq symmetry).
    {
        constexpr int M = 8;
        const size_t total_rows = static_cast<size_t>(M) * kRowsPerTok;
        std::vector<uint8_t> truth(total_rows * kPhysicalRowBytes, 0u);
        std::vector<uint8_t> tx[4];
        size_t cnt[4] = {0u, 0u, 0u, 0u};
        for (size_t idx = 0u; idx < total_rows; ++idx) {
            uint8_t* row = truth.data() + idx * kPhysicalRowBytes;
            for (size_t b = 0u; b < kPhysicalRowBytes; ++b) {
                row[b] = static_cast<uint8_t>(((idx * 37u) + b) & 0xFFu);
            }
            // Place ALL rows on ranks 2 and 3 so pair (0,1) has sym0 == 0!
            const int owner = 2 + static_cast<int>(idx & 1u);
            const size_t pos = tx[owner].size();
            tx[owner].resize(pos + kDecodeCompactEntryBytes);
            assert(write_decode_compact_entry(tx[owner].data() + pos, static_cast<uint32_t>(idx), row));
            ++cnt[owner];
        }

        SimRocePipe p01, p23, p02, p13;
        CompactEngramMesh mesh[4];
        for (int r = 0; r < 4; ++r) {
            mesh[r].rank_ = r;
            mesh[r].world_size_ = 4;
            mesh[r].tp_policy_ = ds41::tp::tp_feature_policy(4);
            mesh[r].engram_seq_ = 40u;
        }
        mesh[0].peer_links_[1] = std::make_unique<SimRoceLink>(&p01, 0);
        mesh[1].peer_links_[0] = std::make_unique<SimRoceLink>(&p01, 1);
        mesh[2].peer_links_[3] = std::make_unique<SimRoceLink>(&p23, 0);
        mesh[3].peer_links_[2] = std::make_unique<SimRoceLink>(&p23, 1);
        mesh[0].peer_links_[2] = std::make_unique<SimRoceLink>(&p02, 0);
        mesh[2].peer_links_[0] = std::make_unique<SimRoceLink>(&p02, 1);
        mesh[1].peer_links_[3] = std::make_unique<SimRoceLink>(&p13, 0);
        mesh[3].peer_links_[1] = std::make_unique<SimRoceLink>(&p13, 1);

        std::vector<uint8_t> dst[4];
        bool ok[4] = {false, false, false, false};
        std::thread th[4];
        for (int r = 0; r < 4; ++r) {
            dst[r].assign(total_rows * kPhysicalRowBytes, 0xEEu);
            th[r] = std::thread([&, r]() {
                ok[r] = mesh[r].hypercube_allgather_compact_268b(
                    cnt[r] ? tx[r].data() : nullptr, cnt[r], total_rows, dst[r].data(), /*from_bg_thread=*/true);
            });
        }
        for (int r = 0; r < 4; ++r) th[r].join();
        for (int r = 0; r < 4; ++r) {
            assert(ok[r]);
            assert(mesh[r].engram_seq_ == 44u); // exact +4 across all 4 ranks even with sym0==0 on (0,1)
            assert(std::memcmp(dst[r].data(), truth.data(), truth.size()) == 0);
        }
    }

    // 4. Fail-closed checks on W=2: undercount, overcount, OOB idx, null local_entries,
    //    wire-cap overflow, transport failure (bg vs main poisoning), W=3 rejection.
    {
        constexpr size_t kTotal = 24u;
        std::vector<uint8_t> dst(kTotal * kPhysicalRowBytes, 0u);
        std::vector<uint8_t> valid_ent(kDecodeCompactEntryBytes, 0u);
        std::array<uint8_t, kPhysicalRowBytes> raw{};
        raw.fill(0x5Au);
        assert(write_decode_compact_entry(valid_ent.data(), 0u, raw.data()));

        // Null local_entries with local_count > 0
        {
            SimRocePipe p;
            CompactEngramMesh m;
            m.rank_ = 0; m.world_size_ = 2; m.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            assert(!m.hypercube_allgather_compact_268b(nullptr, 1u, kTotal, dst.data(), /*from_bg=*/false));
            assert(m.poisoned_);
        }
        // W=3 rejected (compact_engram == false)
        {
            CompactEngramMesh m;
            m.rank_ = 0; m.world_size_ = 3; m.tp_policy_ = ds41::tp::tp_feature_policy(3);
            assert(!m.hypercube_allgather_compact_268b(valid_ent.data(), 1u, kTotal, dst.data(), /*from_bg=*/true));
            assert(!m.poisoned_);
        }
        // Wire cap too small
        {
            SimRocePipe p;
            CompactEngramMesh m;
            m.rank_ = 0; m.world_size_ = 2; m.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0, kTotal * kDecodeCompactEntryBytes - 1u);
            assert(!m.hypercube_allgather_compact_268b(valid_ent.data(), 1u, kTotal, dst.data(), /*from_bg=*/true));
            assert(!m.poisoned_);
        }
        // Undercount on W=2 (tx0=1, rx0=1 != 24 -> MUST fail closed!)
        {
            SimRocePipe p;
            CompactEngramMesh m0, m1;
            m0.rank_ = 0; m0.world_size_ = 2; m0.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m1.rank_ = 1; m1.world_size_ = 2; m1.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m0.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            m1.peer_links_[0] = std::make_unique<SimRoceLink>(&p, 1);
            bool ok0 = true, ok1 = true;
            std::thread t0([&]() { ok0 = m0.hypercube_allgather_compact_268b(valid_ent.data(), 1u, kTotal, dst.data(), true); });
            std::thread t1([&]() { ok1 = m1.hypercube_allgather_compact_268b(valid_ent.data(), 1u, kTotal, dst.data(), false); });
            t0.join(); t1.join();
            assert(!ok0 && !ok1);
            assert(!m0.poisoned_ && m1.poisoned_); // bg thread does not poison; main thread does
        }
        // Overcount on W=2 (tx0=1, rx0=24 -> tx0+rx0 > 24 -> fail closed!)
        {
            SimRocePipe p;
            CompactEngramMesh m0, m1;
            m0.rank_ = 0; m0.world_size_ = 2; m0.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m1.rank_ = 1; m1.world_size_ = 2; m1.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m0.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            m1.peer_links_[0] = std::make_unique<SimRoceLink>(&p, 1);
            std::vector<uint8_t> ent24(kTotal * kDecodeCompactEntryBytes, 0u);
            bool ok0 = true, ok1 = true;
            std::thread t0([&]() { ok0 = m0.hypercube_allgather_compact_268b(valid_ent.data(), 1u, kTotal, dst.data(), true); });
            std::thread t1([&]() { ok1 = m1.hypercube_allgather_compact_268b(ent24.data(), kTotal, kTotal, dst.data(), true); });
            t0.join(); t1.join();
            assert(!ok0 && !ok1);
        }
        // Out-of-bounds entry index on W=2 (idx == total_expected_rows -> fail closed!)
        {
            SimRocePipe p;
            CompactEngramMesh m0, m1;
            m0.rank_ = 0; m0.world_size_ = 2; m0.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m1.rank_ = 1; m1.world_size_ = 2; m1.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m0.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            m1.peer_links_[0] = std::make_unique<SimRoceLink>(&p, 1);
            std::vector<uint8_t> bad_ent(kDecodeCompactEntryBytes, 0u);
            assert(write_decode_compact_entry(bad_ent.data(), 2u, raw.data())); // idx=2 >= total=2
            std::vector<uint8_t> dst2a(2u * kPhysicalRowBytes, 0u), dst2b(2u * kPhysicalRowBytes, 0u);
            bool ok0 = true, ok1 = true;
            std::thread t0([&]() { ok0 = m0.hypercube_allgather_compact_268b(valid_ent.data(), 1u, 2u, dst2a.data(), true); });
            std::thread t1([&]() { ok1 = m1.hypercube_allgather_compact_268b(bad_ent.data(), 1u, 2u, dst2b.data(), true); });
            t0.join(); t1.join();
            assert(!ok0 && !ok1);
        }
        // Transport failure during Hop-0 count exchange AND Hop-0 payload exchange on W=2:
        // verifies bg thread does NOT poison while main thread poisons, and peer unblocks cleanly.
        for (int fail_call : {1, 2}) {
            SimRocePipe p;
            p.fail_on_call[0] = fail_call;
            CompactEngramMesh m0, m1;
            m0.rank_ = 0; m0.world_size_ = 2; m0.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m1.rank_ = 1; m1.world_size_ = 2; m1.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m0.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            m1.peer_links_[0] = std::make_unique<SimRoceLink>(&p, 1);
            std::vector<uint8_t> ent1(kDecodeCompactEntryBytes, 0u);
            assert(write_decode_compact_entry(ent1.data(), 1u, raw.data()));
            std::vector<uint8_t> dst2a(2u * kPhysicalRowBytes, 0u), dst2b(2u * kPhysicalRowBytes, 0u);
            bool ok0 = true, ok1 = true;
            std::thread t0([&]() { ok0 = m0.hypercube_allgather_compact_268b(valid_ent.data(), 1u, 2u, dst2a.data(), /*from_bg=*/true); });
            std::thread t1([&]() { ok1 = m1.hypercube_allgather_compact_268b(ent1.data(), 1u, 2u, dst2b.data(), /*from_bg=*/false); });
            t0.join(); t1.join();
            assert(!ok0 && !ok1);
            assert(!m0.poisoned_ && m1.poisoned_);
        }
        // Ring fault detected before entering Hop-0 on bg thread (returns false without poisoning)
        {
            SimRocePipe p;
            CompactEngramMesh m;
            m.rank_ = 0; m.world_size_ = 2; m.tp_policy_ = ds41::tp::tp_feature_policy(2);
            m.peer_links_[1] = std::make_unique<SimRoceLink>(&p, 0);
            m.ring_fault_flag_ = true;
            assert(!m.hypercube_allgather_compact_268b(valid_ent.data(), 1u, 2u, dst.data(), /*from_bg=*/true));
            assert(!m.poisoned_);
        }
    }

    std::printf("[PASS] test_compact_268b_w2_and_w4 (1-hop W=2 & 2-hop W=4 0-ULP parity + fail-closed)\n");
}

// Shipped ExternalEngramStore background-RoCE state methods extracted straight from src/engine/07_engram_store.cuh,
// wired directly into the shipped nvme_offload_fault_vote_locked extracted from src/engine/10_step_common.cuh!
namespace fault_vote_test {
struct RealBgRoceStore {
    enum class PfJobMode { Batch = 0, DraftIncremental = 1 };
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    PfJobMode pf_mode_ = PfJobMode::Batch;
    bool pf_stopping_ = false;
    bool pf_async_roce_ = false;
    int  pf_prefill_roce_mode_ = -1;
    std::array<bool, 2> pf_prefill_roce_layer_{{false, false}};
    std::array<bool, 2> pf_layer_active_{{false, false}};
    bool pf_l1_roce_done_ = false;
    bool pf_l14_roce_done_ = false;
    bool p32k_c1_armed_ = false;
    bool p32k_c1_eager_mode_ = false;
    bool pf_paired_c1_active_ = false;
    bool pf_c1_l1_roce_done_ = false;
    bool pf_c1_l14_roce_done_ = false;
    std::array<bool, 2> pf_c1_layer_active_{{false, false}};
    bool bg_roce_incomplete_ = false;
    std::array<bool, 2> pf_exit_before_arm_{{false, false}};
    std::array<bool, 2> pf_c1_exit_before_arm_{{false, false}};
    std::atomic<bool> bg_roce_armed_{false};
    std::atomic<bool> pf_cancel_{false};
    std::vector<std::string>* log = nullptr;

    void request_cancel_nonblocking() noexcept {
        if (log) log->push_back("cancel_engram");
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_cancel_.store(true, std::memory_order_release);
        }
        pf_cv_.notify_all();
    }

#include "engram_bg_roce_state.inc"
};

struct ds41_engine_t {
    struct { uint32_t rank = 0u; } cfg;
    bool offload_active = true;
    bool fatal_faulted = false;
    bool terminal_fault = false;
    uint64_t nvme_offload_step_seq = 0u;
    std::vector<std::string> log;
    RealBgRoceStore engram_store;

    struct {
        bool active = true;
        std::vector<std::string>* log = nullptr;
        bool is_active() const noexcept { return active; }
        void abort_after_vision_fault() noexcept { if (log) log->push_back("abort_ctrl"); }
        void mark_poisoned() noexcept { if (log) log->push_back("mark_poisoned"); }
        void note_collective_sync() noexcept { if (log) log->push_back("note_sync"); }
    } cluster;

    struct {
        bool offload_faulted = false;
        bool vote_ret = true;
        bool vote_all_ok = true;
        std::vector<std::string>* log = nullptr;
        bool nvme_offload_is_faulted() const noexcept { return offload_faulted; }
        bool vote_all_ranks(bool local_ok, bool* all_ok, bool /*work_queued*/) noexcept {
            if (log) log->push_back(local_ok ? "vote_ok" : "vote_fault");
            if (all_ok) *all_ok = vote_all_ok;
            return vote_ret;
        }
        void nvme_fault_report(char* buf, size_t n) const noexcept { if (n > 0) buf[0] = '\0'; }
        void nvme_offload_on_step_complete(uint64_t) noexcept { if (log) log->push_back("step_complete"); }
    } tp4_runtime;

    ds41_engine_t() {
        engram_store.log = &log;
        cluster.log = &log;
        tp4_runtime.log = &log;
    }
};

inline bool nvme_offload_active_locked(const ds41_engine_t* e) noexcept { return e->offload_active; }

#include "nvme_fault_vote.inc"
} // namespace fault_vote_test

void test_nvme_fault_vote_bg_roce_isolation() {
    using fault_vote_test::ds41_engine_t;
    using fault_vote_test::nvme_offload_fault_vote_locked;

    // 1. Healthy step with bg RoCE still in flight on a real worker thread:
    //    wait_bg_roce_done() blocks until L14 finishes cleanly, then votes healthy!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_async_roce_ = true;
        eng.engram_store.pf_layer_active_ = {{false, true}};
        eng.engram_store.pf_l1_roce_done_ = true;
        eng.engram_store.pf_l14_roce_done_ = false;
        eng.engram_store.bg_roce_armed_.store(true, std::memory_order_release);

        std::atomic<bool> worker_done{false};
        std::thread worker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            {
                std::lock_guard<std::mutex> lk(eng.engram_store.pf_mu_);
                eng.engram_store.pf_l14_roce_done_ = true;
                eng.engram_store.pf_layer_active_[1] = false;
                eng.engram_store.bg_roce_armed_.store(
                    eng.engram_store.bg_roce_pending_locked() || eng.engram_store.bg_roce_incomplete_,
                    std::memory_order_release);
            }
            worker_done.store(true, std::memory_order_release);
            eng.engram_store.pf_cv_.notify_all();
        });

        assert(nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/true, /*advance=*/true, /*decode=*/true));
        worker.join();
        assert(worker_done.load(std::memory_order_acquire));
        assert(!eng.engram_store.has_bg_roce_pending_or_incomplete());
        assert(!eng.fatal_faulted && !eng.terminal_fault);
        assert(eng.nvme_offload_step_seq == 1u);
        assert(eng.log.size() == 3u &&
               eng.log[0] == "vote_ok" &&
               eng.log[1] == "note_sync" &&
               eng.log[2] == "step_complete");
    }

    // 2. Real transition tests via extracted record_bg_roce_exit_locked() & arm_async_prefill_roce_locked():
    //    (a) fail-then-arm (C0 worker exits before arm_async_prefill_roce(true)): latches incomplete on arm!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_prefill_roce_mode_ = 0;
        eng.engram_store.pf_layer_active_ = {{true, true}};
        {
            std::lock_guard<std::mutex> lk(eng.engram_store.pf_mu_);
            eng.engram_store.pf_l1_roce_done_ = true;
            eng.engram_store.pf_layer_active_[0] = false;
            eng.engram_store.record_bg_roce_exit_locked(
                0, /*is_c1=*/false, /*roce_capable=*/true, /*layer_roce_armed=*/false, /*did_bg_roce=*/false);
            assert(!eng.engram_store.bg_roce_incomplete_);
            assert(eng.engram_store.pf_exit_before_arm_[0]);
            eng.engram_store.arm_async_prefill_roce_locked(/*enable=*/true, /*l1=*/true, /*l14=*/true);
            assert(eng.engram_store.bg_roce_incomplete_);
        }
        assert(eng.engram_store.has_bg_roce_pending_or_incomplete());
        assert(!nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/false, /*advance=*/true, /*decode=*/false));
        assert(eng.fatal_faulted && eng.terminal_fault);
        assert(eng.log.size() == 3u &&
               eng.log[0] == "cancel_engram" &&
               eng.log[1] == "abort_ctrl" &&
               eng.log[2] == "mark_poisoned");
    }

    //    (b) arm-then-fail (L1 fails after armed) -> sticky across finish_batch/C1 attach -> vote still aborts!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_async_roce_ = true;
        eng.engram_store.pf_layer_active_ = {{true, true}};
        {
            std::lock_guard<std::mutex> lk(eng.engram_store.pf_mu_);
            eng.engram_store.pf_l1_roce_done_ = true;
            eng.engram_store.pf_layer_active_[0] = false;
            eng.engram_store.record_bg_roce_exit_locked(
                0, /*is_c1=*/false, /*roce_capable=*/true, /*layer_roce_armed=*/true, /*did_bg_roce=*/false);
            assert(eng.engram_store.bg_roce_incomplete_);
            // Simulate subsequent C1 attach or finish_batch clearing layer flags while keeping sticky incomplete.
            eng.engram_store.pf_l14_roce_done_ = true;
            eng.engram_store.pf_layer_active_ = {{false, false}};
            eng.engram_store.bg_roce_armed_.store(eng.engram_store.bg_roce_incomplete_, std::memory_order_release);
        }
        assert(eng.engram_store.has_bg_roce_pending_or_incomplete());
        assert(!nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/true, /*advance=*/true, /*decode=*/true));
        assert(eng.fatal_faulted && eng.terminal_fault);
        assert(eng.nvme_offload_step_seq == 0u);
        assert(eng.log.size() == 3u &&
               eng.log[0] == "cancel_engram" &&
               eng.log[1] == "abort_ctrl" &&
               eng.log[2] == "mark_poisoned");
    }

    //    (c) fail-then-arm on paired C1 (eager C1 fails before arm_async_prefill_roce(true)): latches incomplete!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_prefill_roce_mode_ = 0;
        eng.engram_store.pf_paired_c1_active_ = true;
        eng.engram_store.pf_c1_layer_active_ = {{true, true}};
        {
            std::lock_guard<std::mutex> lk(eng.engram_store.pf_mu_);
            eng.engram_store.pf_c1_l1_roce_done_ = true;
            eng.engram_store.pf_c1_layer_active_[0] = false;
            eng.engram_store.record_bg_roce_exit_locked(
                0, /*is_c1=*/true, /*roce_capable=*/true, /*layer_roce_armed=*/false, /*did_bg_roce=*/false);
            assert(eng.engram_store.pf_c1_exit_before_arm_[0]);
            eng.engram_store.arm_async_prefill_roce_locked(/*enable=*/true, /*l1=*/true, /*l14=*/true);
            assert(eng.engram_store.bg_roce_incomplete_);
        }
        assert(eng.engram_store.has_bg_roce_pending_or_incomplete());
    }

    //    (d) benign cancel AFTER all armed RoCE exchanges completed cleanly: wait_bg_roce_done() returns true!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_async_roce_ = true;
        eng.engram_store.pf_layer_active_ = {{false, true}}; // e.g., deferred commit still running after RoCE done
        eng.engram_store.pf_l1_roce_done_ = true;
        eng.engram_store.pf_l14_roce_done_ = true;
        eng.engram_store.bg_roce_armed_.store(true, std::memory_order_release); // conservative hint
        eng.engram_store.pf_cancel_.store(true, std::memory_order_release);
        assert(eng.engram_store.wait_bg_roce_done());
        assert(!eng.engram_store.has_bg_roce_pending_or_incomplete());
    }

    // 3. Faulted step while bg RoCE is STILL pending: must NEVER call vote_all_ranks on peer_links_!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_async_roce_ = true;
        eng.engram_store.pf_layer_active_ = {{false, true}};
        eng.engram_store.pf_l1_roce_done_ = true;
        eng.engram_store.pf_l14_roce_done_ = false;
        eng.engram_store.bg_roce_armed_.store(true, std::memory_order_release);

        assert(!nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/false, /*advance=*/true, /*decode=*/true));
        assert(eng.fatal_faulted && eng.terminal_fault);
        assert(eng.nvme_offload_step_seq == 0u);
        assert(eng.log.size() == 3u &&
               eng.log[0] == "cancel_engram" &&
               eng.log[1] == "abort_ctrl" &&
               eng.log[2] == "mark_poisoned");
    }

    // 4. Faulted step where local worker already exited on NVMe error BEFORE its armed RoCE
    //    (inactive, but bg_roce_incomplete_ == true -> peer may still be blocked in Hop-0 count!).
    //    MUST NOT call vote_all_ranks on peer_links_!
    {
        ds41_engine_t eng;
        eng.engram_store.pf_async_roce_ = true;
        eng.engram_store.pf_layer_active_ = {{false, false}};
        eng.engram_store.pf_l1_roce_done_ = true;
        eng.engram_store.pf_l14_roce_done_ = true;
        eng.engram_store.bg_roce_incomplete_ = true;
        eng.engram_store.bg_roce_armed_.store(true, std::memory_order_release);

        assert(eng.engram_store.has_bg_roce_pending_or_incomplete());
        assert(!nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/false, /*advance=*/true, /*decode=*/true));
        assert(eng.fatal_faulted && eng.terminal_fault);
        assert(eng.log.size() == 3u &&
               eng.log[0] == "cancel_engram" &&
               eng.log[1] == "abort_ctrl" &&
               eng.log[2] == "mark_poisoned");
    }

    // 5. Faulted step AFTER bg RoCE finished cleanly: cleanly participates in vote_all_ranks(false).
    {
        ds41_engine_t eng;
        eng.engram_store.bg_roce_armed_.store(false, std::memory_order_release);
        eng.tp4_runtime.vote_all_ok = false;
        assert(!nvme_offload_fault_vote_locked(&eng, /*fwd_ok=*/false, /*advance=*/true, /*decode=*/true));
        assert(eng.fatal_faulted && eng.terminal_fault);
        assert(eng.log.size() == 2u &&
               eng.log[0] == "vote_fault" &&
               eng.log[1] == "mark_poisoned");
    }

    // 6. Paired C1 L1/L14 RoCE completion tracking + cancel wakes wait_bg_roce_done() cleanly.
    {
        ds41_engine_t eng;
        eng.engram_store.pf_prefill_roce_mode_ = 1;
        eng.engram_store.pf_prefill_roce_layer_ = {{true, true}};
        eng.engram_store.pf_l1_roce_done_ = true;
        eng.engram_store.pf_l14_roce_done_ = true;
        eng.engram_store.pf_paired_c1_active_ = true;
        eng.engram_store.pf_c1_layer_active_ = {{true, true}};
        eng.engram_store.pf_c1_l1_roce_done_ = true;
        eng.engram_store.pf_c1_l14_roce_done_ = false;
        eng.engram_store.bg_roce_armed_.store(true, std::memory_order_release);

        assert(eng.engram_store.has_bg_roce_pending_or_incomplete());
        std::thread canceller([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            eng.engram_store.request_cancel_nonblocking();
        });
        assert(!eng.engram_store.wait_bg_roce_done());
        canceller.join();
    }

    std::printf("[PASS] test_nvme_fault_vote_bg_roce_isolation (real extracted store state + zero peer_links_ race)\n");
}

// ClusterMesh::can_async_engram_roce() as it ships, cut out of the engine. The Engram thread uses the host links behind the
// back of the main thread, so no transfer of the same chunk may use them. With DS41_SHORT_PREFILL bit 1 a chunk of 256 to
// 639 rows is split, and its transfers leave the host links only if both prefill exchanges run on the ring.
struct AsyncEngramMesh {
    ds41::tp::TpFeaturePolicy tp_policy_ = ds41::tp::tp_feature_policy(4);
    struct { bool direct_mr_active() const noexcept { return true; } } ring_proxy_;
    bool connected_ = true, poisoned_ = false, ring_direct_enabled_ = true, ring_decode_ag_enabled_ = true;
    bool sp_prefill_enabled_ = true, ring_prefill_ag_enabled_ = true, ring_prefill_rs_enabled_ = true;
    size_t ring_max_elems_ = size_t(1024) * ds41::kHiddenSize;
    bool ring_direct_active() const noexcept { return true; }
#include "prefill_ctrl_async.inc"
};

void test_async_engram_links() {
    for (int W : {2, 4}) {
        AsyncEngramMesh m;
        m.tp_policy_ = ds41::tp::tp_feature_policy(W);
        assert(m.tp_policy_.compact_engram);
        for (int rows : {1, 96, 97, 256, 400, 639, 1024}) assert(m.can_async_engram_roce(rows));
        assert(!m.can_async_engram_roce(0) && !m.can_async_engram_roce(1025));
        for (int off : {1, 2, 3}) {
            m.ring_prefill_ag_enabled_ = !(off & 1);
            m.ring_prefill_rs_enabled_ = !(off & 2);
            for (int rows : {256, 400, 639}) assert(!m.can_async_engram_roce(rows));
            assert(m.can_async_engram_roce(96)); // a decode step has no prefill exchange
            m.sp_prefill_enabled_ = false;       // no chunk is split
            for (int rows : {96, 256, 400, 639, 1024}) assert(m.can_async_engram_roce(rows));
            m.sp_prefill_enabled_ = true;
        }
    }
    // W=1 and W=3 remain strictly gated off.
    for (int W : {1, 3}) {
        AsyncEngramMesh m;
        m.tp_policy_ = ds41::tp::tp_feature_policy(W);
        assert(!m.tp_policy_.compact_engram);
        assert(!m.can_async_engram_roce(1));
    }
    std::printf("[PASS] test_async_engram_links (W=2 & W=4 isolated host links; W=1/3 gated off)\n");
}

} // namespace

int main() {
    test_local_pair_any_m_plan();
    test_cyclic4_p18e_invariants();
    test_decode_engram_p18e_gates();
    test_engram_hot_cache_parallel_resolve();
    test_coalesce_scatter_ptrs();
    test_pass25a_decode_engram_helpers();
    test_compact_268b_w2_and_w4();
    test_nvme_fault_vote_bg_roce_isolation();
    test_async_engram_links();
    std::printf("ALL Pass 18E + Pass 25A + W=2 Compact/Async Engram host unit tests PASSED (0 diffs)!\n");
    return 0;
}
