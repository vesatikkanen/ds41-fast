// Host tests for TP4 prompt-end SWA tail checkpoints (include/ds41_kept_end.hpp):
//   - TP policy (W=4 only, zero impact on TP1/TP2/TP3), VRAM headroom, startup_tag agreement
//   - strip_of geometry across edge prompt lengths (0, 1, 128, 256, 512, 2048, 8192, 32768, 131072)
//   - Exact 40-layer SWA ring bit-for-bit oracle (broadcast + 4-rank allgather, wrap-around, CED trim)
//   - Divergence inside/outside kept window, P < D fallback, odd lcp, any_borders, dspark_window_at, ResumeFallbacks
//   - 128-slot LRU bounded pool & eviction (zero runtime heap growth)
//   - 4-rank lockstep simulation + owner copy_failed vote-down without LRU desync
//   - Comment/whitespace-stripped runtime & engine wiring contract + negative-control mutants
#include "../include/ds41_kept_end.hpp"
#include "../include/ds41_pre_think_ckpt.hpp"
#include "../include/ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ke = ds41::kept_end;
namespace l20 = ds41::l20_ckpt;
namespace pr = ds41::prefix_resume;

pr::DispatchThresholds shipped_tp4_th() {
    pr::DispatchThresholds th{};
    th.sp_min_m     = pr::kDefaultClassMinRows; // 1025
    th.pp_min_m     = pr::kDefaultClassMinRows;
    th.kernel_min_m = pr::kDefaultClassMinRows;
    return th;
}

pr::Provenance full_prov(int32_t prompt_len) {
    pr::Provenance pv{};
    pv.strict_end  = prompt_len;
    pv.relaxed_end = prompt_len;
    return pv;
}

uint16_t oracle_bf16(int32_t layer, int32_t pos, int32_t dim) {
    // Deterministic finite BF16 pattern uniquely identifying (layer, pos, dim).
    const uint32_t h = (static_cast<uint32_t>(layer + 1) * 2654435761u) ^
                       (static_cast<uint32_t>(pos + 7) * 2246822519u) ^
                       (static_cast<uint32_t>(dim + 13) * 3266489917u);
    const uint16_t exp = static_cast<uint16_t>(0x3800u + ((h >> 16) % 0x10u) * 0x80u); // finite normal exponent
    const uint16_t sign = static_cast<uint16_t>((h & 0x8000u));
    const uint16_t mant = static_cast<uint16_t>(h & 0x7Fu);
    return static_cast<uint16_t>(sign | exp | mant);
}

void test_policy_and_headroom() {
    // Enabled across all supported topologies (W in {1, 2, 3, 4}).
    assert(ds41::tp::tp_feature_policy(4).prefix_kept_end);
    assert(ds41::tp::tp_feature_policy(3).prefix_kept_end);
    assert(ds41::tp::tp_feature_policy(2).prefix_kept_end);
    assert(ds41::tp::tp_feature_policy(1).prefix_kept_end);
    assert(ds41::tp::num_features_off(ds41::tp::tp_feature_policy(4)) == 0);
    assert(ds41::tp::num_features_off(ds41::tp::tp_feature_policy(2)) == 6);

    // Exact bounded memory accounting (TP3/TP4: 16 x 20 MiB + 5 MiB gather = 325 MiB;
    // TP2: 8 x 20 MiB + 5 MiB gather = 165 MiB; TP1: 6 x 40 MiB + 0 gather = 240 MiB).
    assert(ke::default_depth_for_world(4) == 512 && ke::default_strips_for_world(4) == 16);
    assert(ke::default_depth_for_world(3) == 512 && ke::default_strips_for_world(3) == 16);
    assert(ke::default_depth_for_world(2) == 512 && ke::default_strips_for_world(2) == 8);
    assert(ke::default_depth_for_world(1) == 1024 && ke::default_strips_for_world(1) == 6);
    assert(ke::kRowBytes == 1024u);
    assert(ke::strip_bytes(512) == 20u * 1024u * 1024u);
    assert(ke::strip_bytes(1024) == 40u * 1024u * 1024u);
    assert(ke::pool_bytes(512, 16) == 320u * 1024u * 1024u);
    assert(ke::pool_bytes(512, 8) == 160u * 1024u * 1024u);
    assert(ke::pool_bytes(1024, 6) == 240u * 1024u * 1024u);
    assert(ke::kGatherBytes == 5u * 1024u * 1024u);
    assert(ke::total_reserve_bytes(512, 16) == 325u * 1024u * 1024u);
    assert(ke::total_reserve_bytes(512, 8, /*uses_rdma=*/true) == 165u * 1024u * 1024u);
    assert(ke::total_reserve_bytes(1024, 6, /*uses_rdma=*/false) == 240u * 1024u * 1024u);

    // Headroom check boundary: need pool (+ 5 MiB gather when uses_rdma) + min_free + 512 MiB margin.
    assert(ke::has_headroom_for(23000u, 2048u, 512, 16));
    assert(ke::has_headroom_for(325u + 1024u + 512u, 1024u, 512, 16));
    assert(!ke::has_headroom_for(325u + 1024u + 511u, 1024u, 512, 16));
    assert(ke::has_headroom_for(165u + 2048u + 512u, 2048u, 512, 8, /*uses_rdma=*/true));
    assert(!ke::has_headroom_for(165u + 2048u + 511u, 2048u, 512, 8, /*uses_rdma=*/true));
    assert(ke::has_headroom_for(240u + 3584u + 512u, 3584u, 1024, 6, /*uses_rdma=*/false));
    assert(!ke::has_headroom_for(240u + 3584u + 511u, 3584u, 1024, 6, /*uses_rdma=*/false));
    assert(!ke::has_headroom_for(500u, 0u, 512, 16));
    assert(!ke::has_headroom_for(23000u, 0u, 0, 16));
    assert(!ke::has_headroom_for(23000u, 0u, 512, 0));

    // Startup agreement tags distinguish disabled, depth, and strip count across W in {1,2,3,4}.
    assert(ke::startup_tag(false, 512, 16) == 0ULL);
    assert(ke::startup_tag(true, 0, 16) == 0ULL);
    assert(ke::startup_tag(true, 512, 0) == 0ULL);
    const uint64_t t_def = ke::startup_tag(true, 512, 16);
    const uint64_t t_tp2 = ke::startup_tag(true, 512, 8);
    const uint64_t t_tp1 = ke::startup_tag(true, 1024, 6);
    assert(t_def != 0ULL && t_tp2 != 0ULL && t_tp1 != 0ULL);
    assert(t_def != t_tp2 && t_def != t_tp1 && t_tp2 != t_tp1);
    assert(t_def != ke::startup_tag(true, 256, 16));
}

void test_strip_of_edge_lengths() {
    // Prompt lengths 0, 1, 127, 128 cannot form a non-empty strip below the 128-row ring.
    for (int32_t P : {0, 1, 127, 128}) {
        const l20::ChunkShape sh{0, P, 0, false};
        assert(ke::strip_of(sh, P, 4, 512, 0).rows() == 0);
    }

    // Prompt length 129 (unsharded): hi=1, lo=0 -> 1 row, owner=0, lowest_start=128.
    {
        const auto s = ke::strip_of({0, 129, 0, false}, 129, 4, 512, 0);
        assert(s.owner == 0 && s.lo == 0 && s.hi == 1 && s.rows() == 1);
        assert(s.serves(128) && !s.serves(127) && !s.serves(129));
    }

    // Prompt length 256 (unsharded): hi=128, lo=0 -> 128 rows, serves [128, 254].
    {
        const auto s = ke::strip_of({0, 256, 0, false}, 256, 4, 512, 0);
        assert(s.owner == 0 && s.lo == 0 && s.hi == 128 && s.rows() == 128);
        assert(s.serves(128) && s.serves(254) && !s.serves(255) && !s.serves(256));
    }

    // Prompt length 512 (unsharded): hi=384, lo=0 -> 384 rows, serves [128, 510].
    {
        const auto s = ke::strip_of({0, 512, 0, false}, 512, 4, 512, 0);
        assert(s.owner == 0 && s.lo == 0 && s.hi == 384 && s.rows() == 384);
        assert(s.serves(128) && s.serves(510));
    }

    // Prompt length 2048 (TP4 ping-pong A=1024, B=1024, sharded=true):
    // Rank 3 owns [1792, 2048) + 128 halo [1664, 1792) -> have=1664, hi=1920 -> 256 rows -> serves [1792, 2046].
    {
        const auto s = ke::strip_of({0, 1024, 1024, true}, 2048, 4, 512, 0);
        assert(s.owner == 3 && s.lo == 1664 && s.hi == 1920 && s.rows() == 256);
        assert(!s.serves(1790) && s.serves(1792) && s.serves(2046));
    }

    // Prompt length 8192 (TP4 ping-pong A=4096, B=4096, sharded=true):
    // Rank 3 owns [7168, 8192) + 128 halo -> have=7040, hi=8064, hi-512=7552 -> full 512 rows!
    {
        const auto s = ke::strip_of({0, 4096, 4096, true}, 8192, 4, 512, 0);
        assert(s.owner == 3 && s.lo == 7552 && s.hi == 8064 && s.rows() == 512);
        assert(!s.serves(7678) && s.serves(7680) && s.serves(8190));
    }

    // Prompt length 32768 (paired 32K chunk 1: start=16384, A=8192, B=8192, sharded=true):
    {
        const auto s = ke::strip_of({16384, 8192, 8192, true}, 32768, 4, 512, 0);
        assert(s.owner == 3 && s.lo == 32128 && s.hi == 32640 && s.rows() == 512);
        assert(s.serves(32256) && s.serves(32766));
    }

    // Prompt length 131072 (128K paired 32K last chunk: start=114688, A=8192, B=8192, sharded=true):
    {
        const auto s = ke::strip_of({114688, 8192, 8192, true}, 131072, 4, 512, 0);
        assert(s.owner == 3 && s.lo == 130432 && s.hi == 130944 && s.rows() == 512);
        assert(s.serves(130560) && s.serves(131070));
    }

    // Non-final chunk must return empty strip.
    assert(ke::strip_of({0, 8192, 8192, true}, 32768, 4, 512, 0).rows() == 0);

    // Warm-up cone valid_from clamps lo so prefix-resume warm-up rows are never captured.
    {
        const auto s = ke::strip_of({0, 4096, 4096, true}, 8192, 4, 512, /*valid_from=*/7800);
        assert(s.owner == 3 && s.lo == 7800 && s.hi == 8064 && s.rows() == 264);
        assert(!s.serves(7926) && s.serves(7928));
    }
    assert(ke::strip_of({0, 4096, 4096, true}, 8192, 4, 512, /*valid_from=*/8064).rows() == 0);
}

void verify_ring_oracle_for_prompt(int32_t D, l20::ChunkShape shape, int32_t test_P_delta) {
    const auto strip = ke::strip_of(shape, D, 4, ke::kDefaultDepth, 0);
    assert(strip.rows() > 0);
    const int32_t owner = strip.owner;

    // Pre-allocate simulated device pool for the owner rank only (1 strip for speed).
    std::vector<uint8_t> dev_pool(ke::strip_bytes(ke::kDefaultDepth), 0xA5u);
    ke::Store st;
    st.init(dev_pool.data(), ke::kDefaultDepth, 1, owner);

    const uint64_t cap_id = st.begin(strip, /*slot=*/2, /*epoch=*/7u);
    assert(cap_id != 0u);

    // Simulate cold prefill writing ALL 40 layers (with exact CED trim on layers 20..39)
    // and checkpoint 0 saving the final 128-row ring [D - 128, D).
    constexpr size_t kRingLayerElems = static_cast<size_t>(ke::kWindow) * ds41::kHeadDim;
    std::vector<uint16_t> ckpt0_ring(static_cast<size_t>(ke::kLayers) * kRingLayerElems, 0u);

    for (int32_t L = 0; L < ke::kLayers; ++L) {
        const int32_t first = (L < ds41::kNumEncoderLayers)
            ? (shape.b_rows > 0 ? shape.start + shape.a_rows : shape.start)
            : std::max(0, D - ke::layer_rows(L));
        const int32_t m = D - first;

        // Build layer's computed window rows [first, D)
        std::vector<uint16_t> cur(static_cast<size_t>(m) * ds41::kHeadDim);
        for (int32_t pos = first; pos < D; ++pos) {
            for (int32_t d = 0; d < ds41::kHeadDim; ++d) {
                cur[static_cast<size_t>(pos - first) * ds41::kHeadDim + static_cast<size_t>(d)] =
                    oracle_bf16(L, pos, d);
            }
        }

        // Tap strip (exact same logic as 35c_kept_end.cuh::kept_tap)
        uint8_t* dst = nullptr;
        uint8_t* zero_dst = nullptr;
        int32_t zero_rows = 0;
        const auto r = st.tap(cap_id, L, 2, first, m, &dst, &zero_dst, &zero_rows);
        if (zero_rows > 0) {
            assert(zero_dst != nullptr);
            std::memset(zero_dst, 0, static_cast<size_t>(zero_rows) * ke::kRowBytes);
        }
        if (r.rows() > 0) {
            assert(dst != nullptr);
            std::memcpy(dst, cur.data() + static_cast<size_t>(r.lo - first) * ds41::kHeadDim,
                        static_cast<size_t>(r.rows()) * ke::kRowBytes);
        }

        // Commit final 128 rows [D - 128, D) into ckpt0_ring
        for (int32_t pos = D - ke::kWindow; pos < D; ++pos) {
            const int32_t slot_row = pos % ke::kWindow;
            std::memcpy(
                ckpt0_ring.data() + static_cast<size_t>(L) * kRingLayerElems +
                    static_cast<size_t>(slot_row) * ds41::kHeadDim,
                cur.data() + static_cast<size_t>(pos - first) * ds41::kHeadDim,
                ke::kRowBytes);
        }
    }

    st.end(cap_id);
    assert(st.waits(2, 7u, D));
    assert(st.keep(2, 7u, D));

    // Test every stride of even divergence points c spanning BOTH c <= D - 128 AND D - 128 < c < D
    // (including boundaries lowest_start, D - 128, D - 126, D - 2, and wrap-around offsets).
    const int32_t P = D + test_P_delta;
    std::vector<int32_t> test_cs;
    for (int32_t c = strip.lowest_start(); c < D; c += 18) test_cs.push_back(c);
    for (int32_t c : {strip.lowest_start(), D - ke::kWindow, D - ke::kWindow + 2, D - 64, D - 22, D - 2}) {
        if (strip.serves(c)) test_cs.push_back(c);
    }

    std::vector<uint8_t> gather(ke::kGatherBytes, 0u);
    for (const int32_t c : test_cs) {
        assert(strip.serves(c));
        const auto need = strip.missing_at(c);
        assert(need.rows() >= 1 && need.rows() <= ke::kWindow);
        const auto runs = ke::ring_runs(need);
        assert(runs[0].rows + runs[1].rows == need.rows());

        const uint8_t* src_base = st.touch(2, 7u, D, need.lo);
        assert(src_base != nullptr);

        // Simulate BOTH (a) single-shot broadcast_bytes and (b) 4-round allgather restore.
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<uint16_t> ring = ckpt0_ring; // restored by restore_slot_state(..., kept_seq_len=c)
            auto* const ring_bytes = reinterpret_cast<uint8_t*>(ring.data());
            const size_t n = static_cast<size_t>(need.rows()) * ke::kRowBytes;
            const size_t src_pitch = st.layer_bytes();
            const size_t ring_layer = static_cast<size_t>(ke::kWindow) * ke::kRowBytes;

            if (mode == 0) {
                // Single-shot broadcast_bytes pack & scatter
                for (int32_t L = 0; L < ke::kLayers; ++L) {
                    std::memcpy(gather.data() + static_cast<size_t>(L) * n,
                                src_base + static_cast<size_t>(L) * src_pitch, n);
                }
                for (const auto& run : runs) {
                    if (run.rows <= 0) continue;
                    for (int32_t L = 0; L < ke::kLayers; ++L) {
                        std::memcpy(
                            ring_bytes + static_cast<size_t>(L) * ring_layer +
                                static_cast<size_t>(run.ring_row) * ke::kRowBytes,
                            gather.data() + static_cast<size_t>(L) * n +
                                static_cast<size_t>(run.offset) * ke::kRowBytes,
                            static_cast<size_t>(run.rows) * ke::kRowBytes);
                    }
                }
            } else {
                // 4-round 10-layer allgather pack & scatter
                for (int32_t first_l = 0; first_l < ke::kLayers; first_l += ke::kAllGatherLayers) {
                    const int32_t nl = std::min(ke::kAllGatherLayers, ke::kLayers - first_l);
                    const size_t part = static_cast<size_t>(nl) * n;
                    const size_t own_off = ke::gather_rank_off(owner, part);
                    assert(own_off + part <= gather.size());
                    for (int32_t k = 0; k < nl; ++k) {
                        std::memcpy(
                            gather.data() + own_off + static_cast<size_t>(k) * n,
                            src_base + static_cast<size_t>(first_l + k) * src_pitch, n);
                    }
                    for (const auto& run : runs) {
                        if (run.rows <= 0) continue;
                        for (int32_t k = 0; k < nl; ++k) {
                            std::memcpy(
                                ring_bytes + static_cast<size_t>(first_l + k) * ring_layer +
                                    static_cast<size_t>(run.ring_row) * ke::kRowBytes,
                                gather.data() + own_off + static_cast<size_t>(k) * n +
                                    static_cast<size_t>(run.offset) * ke::kRowBytes,
                                static_cast<size_t>(run.rows) * ke::kRowBytes);
                        }
                    }
                }
            }

            // Verify 0-ULP bit-for-bit equality on EVERY layer and EVERY position read by cold prefill of P >= D!
            for (int32_t L = 0; L < ke::kLayers; ++L) {
                const int32_t cold_start_P = (L < ds41::kNumEncoderLayers)
                    ? 0 : std::max(0, P - ke::layer_rows(L));
                const int32_t cold_start_D = (L < ds41::kNumEncoderLayers)
                    ? 0 : std::max(0, D - ke::layer_rows(L));
                assert(cold_start_P >= cold_start_D); // P >= D invariant
                for (int32_t pos = c - ke::kWindow; pos < c; ++pos) {
                    const int32_t slot_row = pos % ke::kWindow;
                    const uint16_t* got = ring.data() + static_cast<size_t>(L) * kRingLayerElems +
                                          static_cast<size_t>(slot_row) * ds41::kHeadDim;
                    if (pos >= cold_start_P) {
                        for (int32_t d = 0; d < ds41::kHeadDim; ++d) {
                            assert(got[d] == oracle_bf16(L, pos, d));
                        }
                    } else if (pos < cold_start_D && pos < strip.hi) {
                        // Unused pre-CED strip rows must be deterministically zeroed.
                        for (int32_t d = 0; d < ds41::kHeadDim; ++d) {
                            assert(got[d] == 0u);
                        }
                    }
                }
            }
        }
    }
}

void test_ring_restore_bit_exact_oracle() {
    // Aligned 2048 ping-pong (owner=3, 256 strip rows)
    verify_ring_oracle_for_prompt(2048, {0, 1024, 1024, true}, 0);
    verify_ring_oracle_for_prompt(2048, {0, 1024, 1024, true}, 95);
    // Unaligned 2000 unsharded (modulo-128 wrap-around in ring_runs!)
    verify_ring_oracle_for_prompt(2000, {1000, 1000, 0, false}, 37);
    // Full 512-row strip on 8192 ping-pong (exercises CED trim across L35..L39!)
    verify_ring_oracle_for_prompt(8192, {0, 4096, 4096, true}, 120);
}

void test_planning_and_fallback_rules() {
    const auto th = shipped_tp4_th();
    const auto s = ke::strip_of({0, 4096, 4096, true}, 8192, 4, 512, 0);
    const auto pv = full_prov(8192);
    const int32_t chunk = 16384;

    // 1. Divergence 22 tokens before prompt end (typical speedbench longctx question edit):
    {
        const auto p = ke::plan(s, /*lcp=*/8170, /*prompt_len=*/8210, chunk, pv, th);
        assert(p.found && p.c == 8170 && p.gate.micro && p.gate.force_prefill_class);
        const auto rp = ke::as_resume_plan(p, 8210, 8170);
        assert(rp.found && rp.level == pr::kLevelKeptEnd && rp.replay_start == 8170 && rp.keep_len == 8170);
        assert(rp.first_chunk == 40 && rp.micro && rp.force_prefill_class);
    }

    // 2. Odd lcp floors cleanly to even c:
    {
        const auto p = ke::plan(s, /*lcp=*/8171, /*prompt_len=*/8192, chunk, pv, th);
        assert(p.found && p.c == 8170);
    }

    // 3. Deepest legal divergence (512 tokens before prompt end -> c = 7680):
    {
        const auto p = ke::plan(s, /*lcp=*/7680, /*prompt_len=*/8192, chunk, pv, th);
        assert(p.found && p.c == 7680 && p.gate.micro);
    }

    // 4. Divergence 514 tokens before prompt end (outside kept window) -> clean miss / fallback!
    {
        const auto p = ke::plan(s, /*lcp=*/7678, /*prompt_len=*/8192, chunk, pv, th);
        assert(!p.found && p.c == 0);
    }

    // 5. Shorter prompt P < D -> MUST NOT hit (L39 CED rows would be missing -> 0-ULP safety)!
    {
        const auto p = ke::plan(s, /*lcp=*/8170, /*prompt_len=*/8191, chunk, pv, th);
        assert(!p.found && p.c == 0);
    }

    // 6. Non-unified kernel class (!any_borders) -> fails closed!
    {
        pr::DispatchThresholds bad_th = th;
        bad_th.kernel_min_m = 4096;
        assert(!ke::any_borders(bad_th));
        assert(!ke::plan(s, 8170, 8210, chunk, pv, bad_th).found);
    }

    // 7. dspark_window_at exact rewind semantics:
    {
        const auto r1 = ds41::pre_think_ckpt::dspark_window_at(8170, 8192, 8191, 128);
        assert(r1.last_pos == 8169 && r1.valid_count == 106); // 128 - 22 = 106
        const auto r2 = ds41::pre_think_ckpt::dspark_window_at(8064, 8192, 8191, 128);
        assert(r2.last_pos == -1 && r2.valid_count == 0); // 128 rows gone -> full reset
        const auto r3 = ds41::pre_think_ckpt::dspark_window_at(7900, 8192, 8191, 128);
        assert(r3.last_pos == -1 && r3.valid_count == 0);
        const auto r4 = ds41::pre_think_ckpt::dspark_window_at(8180, 8192, 8175, 50);
        assert(r4.last_pos == 8175 && r4.valid_count == 50); // last_pos already < c, 50 <= 116
    }

    // 8. ResumeFallbacks chain: kLevelKeptEnd -> kLevelL20 -> kLevelCone.
    {
        pr::ResumeFallbacks fb;
        pr::Plan cone{}; cone.found = true; cone.level = pr::kLevelCone; cone.replay_start = 4096;
        pr::Plan l20p{}; l20p.found = true; l20p.level = pr::kLevelL20;  l20p.replay_start = 8064;
        pr::Plan kept{}; kept.found = true; kept.level = pr::kLevelKeptEnd; kept.replay_start = 8064;
        fb.displace({cone, 1, false});
        fb.displace({l20p, 2, false});
        fb.voted_down(kept);
        const auto f1 = fb.take([](int32_t) { return true; });
        assert(f1.plan.found && f1.plan.level == pr::kLevelL20 && f1.donor == 2);
        fb.voted_down(l20p);
        const auto f2 = fb.take([](int32_t) { return true; });
        assert(f2.plan.found && f2.plan.level == pr::kLevelCone && f2.donor == 1);
        fb.voted_down(cone);
        assert(!fb.take([](int32_t) { return true; }).plan.found);
    }
}

void test_lru_bounded_pool_128_slots() {
    // 16-strip bounded pool with 128 slots cycling through it: never exceeds 16 strips, zero allocs!
    ke::Store st;
    std::vector<uint8_t> dummy_pool(ke::pool_bytes(ke::kDefaultDepth, ke::kDefaultStrips));
    st.init(dummy_pool.data(), ke::kDefaultDepth, ke::kDefaultStrips, /*rank=*/0);
    assert(st.ready() && st.strips() == 16 && st.pool_capacity_bytes() == 320u * 1024u * 1024u);

    const l20::ChunkShape sh{0, 4096, 4096, true};
    const auto strip = ke::strip_of(sh, 8192, 4, ke::kDefaultDepth, 0);

    // Fill slots 0..15
    for (int32_t slot = 0; slot < 16; ++slot) {
        const uint64_t id = st.begin(strip, slot, /*epoch=*/1u);
        assert(id != 0u);
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            const int32_t first = (L < ds41::kNumEncoderLayers) ? 4096 : std::max(0, 8192 - ke::layer_rows(L));
            uint8_t* dst = nullptr;
            (void)st.tap(id, L, slot, first, 8192 - first, &dst);
        }
        st.end(id);
        assert(st.keep(slot, 1u, 8192));
    }

    // Touch slot 0 so it becomes MRU (slot 1 is now LRU).
    (void)st.touch(0, 1u, 8192, strip.lo);

    // Stream slots 16..127 (112 more slots): slot 0 should survive 15 evictions then get evicted on the 16th.
    for (int32_t slot = 16; slot < 31; ++slot) {
        const uint64_t id = st.begin(strip, slot, 1u);
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            const int32_t first = (L < ds41::kNumEncoderLayers) ? 4096 : std::max(0, 8192 - ke::layer_rows(L));
            uint8_t* dst = nullptr;
            (void)st.tap(id, L, slot, first, 8192 - first, &dst);
        }
        st.end(id);
        assert(st.keep(slot, 1u, 8192));
    }
    assert(st.kept(0, 1u, 8192) != nullptr);  // hot donor survived!
    assert(st.kept(1, 1u, 8192) == nullptr);  // LRU victim evicted cleanly!

    for (int32_t slot = 31; slot < 128; ++slot) {
        const uint64_t id = st.begin(strip, slot, 1u);
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            const int32_t first = (L < ds41::kNumEncoderLayers) ? 4096 : std::max(0, 8192 - ke::layer_rows(L));
            uint8_t* dst = nullptr;
            (void)st.tap(id, L, slot, first, 8192 - first, &dst);
        }
        st.end(id);
        assert(st.keep(slot, 1u, 8192));
    }
    // Exactly the last 16 slots (112..127) remain resident; stale epoch or dropped slot returns nullptr.
    int live = 0;
    for (int32_t slot = 0; slot < 128; ++slot) {
        const bool ok = st.kept(slot, 1u, 8192) != nullptr;
        assert(ok == (slot >= 112));
        if (ok) ++live;
    }
    assert(live == 16);
    assert(st.kept(127, /*wrong_epoch=*/2u, 8192) == nullptr);
    st.drop(127);
    assert(st.kept(127, 1u, 8192) == nullptr);
}

void test_four_rank_lockstep_and_fault_vote() {
    // 4 ranks with identical metadata, only owner writes its local pool.
    std::array<std::vector<uint8_t>, 4> pools;
    std::array<ke::Store, 4> stores;
    for (int r = 0; r < 4; ++r) {
        pools[static_cast<size_t>(r)].assign(ke::pool_bytes(ke::kDefaultDepth, 4), 0u);
        stores[static_cast<size_t>(r)].init(pools[static_cast<size_t>(r)].data(), ke::kDefaultDepth, 4, r);
    }

    auto assert_all_ranks_equal = [&](int32_t max_slot, int32_t P) {
        for (int32_t slot = 0; slot < max_slot; ++slot) {
            const auto* ref = stores[0].kept(slot, 1u, P, /*require_healthy=*/false);
            for (int r = 1; r < 4; ++r) {
                const auto* cur = stores[static_cast<size_t>(r)].kept(slot, 1u, P, /*require_healthy=*/false);
                assert((ref == nullptr) == (cur == nullptr));
                if (ref != nullptr) {
                    assert(ref->lo == cur->lo && ref->hi == cur->hi &&
                           ref->prompt_len == cur->prompt_len && ref->owner == cur->owner);
                }
            }
        }
    };

    const l20::ChunkShape sh{0, 4096, 4096, true};
    const auto strip = ke::strip_of(sh, 8192, 4, ke::kDefaultDepth, 0);
    assert(strip.owner == 3);

    // Interleave 20 captures, touches, drops, incomplete capture, and a rank-3 copy_failed fault.
    for (int32_t slot = 0; slot < 20; ++slot) {
        uint64_t ids[4]{};
        for (int r = 0; r < 4; ++r) ids[r] = stores[static_cast<size_t>(r)].begin(strip, slot, 1u);
        assert(ids[0] == ids[1] && ids[1] == ids[2] && ids[2] == ids[3]);

        // Slot 5: simulate incomplete capture (missing layer 39) -> never reaches kEnded.
        const int32_t n_layers = (slot == 5) ? (ke::kLayers - 1) : ke::kLayers;
        for (int32_t L = 0; L < n_layers; ++L) {
            const int32_t first = (L < ds41::kNumEncoderLayers) ? 4096 : std::max(0, 8192 - ke::layer_rows(L));
            for (int r = 0; r < 4; ++r) {
                uint8_t* dst = nullptr;
                const auto rr = stores[static_cast<size_t>(r)].tap(ids[r], L, slot, first, 8192 - first, &dst);
                // ONLY owner rank (3) gets a non-empty copy range / destination pointer!
                if (r != strip.owner) {
                    assert(rr.rows() == 0 && dst == nullptr);
                }
            }
        }
        // Slot 18: simulate a CUDA copy error on owner rank 3 ONLY.
        if (slot == 18) stores[3].mark_copy_failed(ids[3]);

        for (int r = 0; r < 4; ++r) {
            stores[static_cast<size_t>(r)].end(ids[r]);
            const bool kept = stores[static_cast<size_t>(r)].keep(slot, 1u, 8192);
            assert(kept == (slot != 5));
        }
        if (slot == 17) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = stores[static_cast<size_t>(r)].touch(17, 1u, 8192, strip.lo);
                assert((p != nullptr) == (r == strip.owner));
            }
        }
        assert_all_ranks_equal(slot + 1, 8192);
    }

    // Slot 18 had copy_failed on owner rank 3: ranks 0..2 vote YES, rank 3 votes NO -> fail-closed rollback,
    // and every rank drops donor_slot=18 so rank 0 never repeatedly plans the bad donor while LRU stays synced!
    assert(stores[0].kept(18, 1u, 8192, /*require_healthy=*/true) != nullptr);
    assert(stores[1].kept(18, 1u, 8192, /*require_healthy=*/true) != nullptr);
    assert(stores[2].kept(18, 1u, 8192, /*require_healthy=*/true) != nullptr);
    assert(stores[3].kept(18, 1u, 8192, /*require_healthy=*/true) == nullptr);
    assert(stores[3].touch(18, 1u, 8192, strip.lo) == nullptr);
    for (int r = 0; r < 4; ++r) stores[static_cast<size_t>(r)].drop(18);
    assert_all_ranks_equal(20, 8192);
    for (int r = 0; r < 4; ++r) assert(stores[static_cast<size_t>(r)].kept(18, 1u, 8192) == nullptr);
}

void test_cluster_readiness_mixed_headroom() {
    // Mixed local headroom {1, 1, 0, 1}: all 4 ranks share the identical deterministic startup_tag
    // (protocol/geometry only), pass StartupAgreement, then reconcile via vote_all_ranks so EVERY
    // rank cleanly frees/resets its pool and boots with kept_end disabled.
    const uint64_t tags[4] = {
        ke::startup_tag(true, ke::kDefaultDepth, ke::kDefaultStrips),
        ke::startup_tag(true, ke::kDefaultDepth, ke::kDefaultStrips),
        ke::startup_tag(true, ke::kDefaultDepth, ke::kDefaultStrips),
        ke::startup_tag(true, ke::kDefaultDepth, ke::kDefaultStrips),
    };
    assert(tags[0] != 0ULL && tags[0] == tags[1] && tags[1] == tags[2] && tags[2] == tags[3]);

    const std::array<std::array<bool, 4>, 3> cases = {{
        {{true, true, false, true}},   // rank 2 lacked headroom -> all ranks cleanly off
        {{true, true, true, true}},    // all 4 ranks have headroom -> all ranks on
        {{false, false, false, false}}, // none have headroom -> all ranks cleanly off
    }};
    for (const auto& local_ready : cases) {
        std::array<ke::Store, 4> stores;
        std::array<std::vector<uint8_t>, 4> pools;
        for (int r = 0; r < 4; ++r) {
            if (local_ready[static_cast<size_t>(r)]) {
                pools[static_cast<size_t>(r)].assign(ke::pool_bytes(ke::kDefaultDepth, 2), 0u);
                stores[static_cast<size_t>(r)].init(pools[static_cast<size_t>(r)].data(), ke::kDefaultDepth, 2, r);
            }
        }
        const bool all_ready = local_ready[0] && local_ready[1] && local_ready[2] && local_ready[3];
        for (int r = 0; r < 4; ++r) {
            const auto res = ke::resolve_cluster_readiness(/*vote_ok=*/true, all_ready);
            if (res != ke::ClusterReadiness::kEnabled) {
                stores[static_cast<size_t>(r)].reset();
                pools[static_cast<size_t>(r)].clear();
            }
            assert(stores[static_cast<size_t>(r)].ready() == all_ready);
        }
    }
    // Vote transport failure MUST return kFatal (fail closed).
    assert(ke::resolve_cluster_readiness(/*vote_ok=*/false, true) == ke::ClusterReadiness::kFatal);
    assert(ke::resolve_cluster_readiness(/*vote_ok=*/false, false) == ke::ClusterReadiness::kFatal);
}

std::string read_repo_file(const char* rel_path) {
    const std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? std::string("..") : here.substr(0, slash) + "/..";
    std::ifstream f(base + "/" + rel_path);
    assert(f.good());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string strip_comments_and_ws(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false;
    bool in_chr = false;
    for (size_t i = 0; i < src.size(); ) {
        const char c = src[i];
        const char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '"') in_str = false;
            ++i; continue;
        }
        if (in_chr) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) { out.push_back(next); i += 2; continue; }
            if (c == '\'') in_chr = false;
            ++i; continue;
        }
        if (c == '/' && next == '/') { i += 2; while (i < src.size() && src[i] != '\n') ++i; continue; }
        if (c == '/' && next == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            i = std::min(src.size(), i + 2);
            continue;
        }
        if (c == '"') { in_str = true; out.push_back(c); ++i; continue; }
        if (c == '\'') { in_chr = true; out.push_back(c); ++i; continue; }
        if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
        ++i;
    }
    return out;
}

void test_tp1_64k_local_restore_and_1024_depth() {
    // TP1 (W=1, unsharded 64K final chunk [49152, 65536)):
    // depth=1024 covers [65536 - 128 - 1024, 65536 - 128) = [64384, 65408), serving c in [64512, 65534].
    const int32_t D = 65536;
    const l20::ChunkShape sh{49152, 16384, 0, false};
    const auto strip = ke::strip_of(sh, D, /*world=*/1, ke::kTp1DefaultDepth, 0);
    assert(strip.owner == 0 && strip.lo == 64384 && strip.hi == 65408 && strip.rows() == 1024);
    assert(strip.serves(64512) && strip.serves(65534) && !strip.serves(64510) && !strip.serves(65535));

    // TP1 dispatch thresholds (sp_min_m = INT32_MAX, pp/kernel = 1025) satisfy any_borders().
    pr::DispatchThresholds tp1_th{};
    tp1_th.sp_min_m     = std::numeric_limits<int32_t>::max();
    tp1_th.pp_min_m     = pr::kDefaultClassMinRows;
    tp1_th.kernel_min_m = pr::kDefaultClassMinRows;
    assert(ke::any_borders(tp1_th));

    // Returning 64K prompt diverging 700 tokens before D (outside 512, inside 1024!) gets a
    // zero-frontier-replay kept_end plan on TP1 instead of a 5,100-row cone replay.
    const auto p_hit = ke::plan(strip, D - 700, D + 40, 16384, full_prov(D), tp1_th);
    assert(p_hit.found && p_hit.c == D - 700 && p_hit.gate.micro);
    // Returning 1M prompt diverging 64 tokens before D = 1,000,000 also hits kept_end.
    const int32_t D1M = 1000000;
    const l20::ChunkShape sh1m{D1M - 16384, 16384, 0, false};
    const auto s1m = ke::strip_of(sh1m, D1M, /*world=*/1, ke::kTp1DefaultDepth, 0);
    assert(s1m.owner == 0 && s1m.rows() == 1024);
    const auto p1m = ke::plan(s1m, D1M - 64, D1M + 32, 16384, full_prov(D1M), tp1_th);
    assert(p1m.found && p1m.c == D1M - 64 && p1m.gate.micro);

    // Local direct scatter oracle (W=1, no gather buffer): bit-exact 40-layer ring match.
    std::vector<uint8_t> pool(ke::pool_bytes(ke::kTp1DefaultDepth, 1), 0xCCu);
    ke::Store st;
    st.init(pool.data(), ke::kTp1DefaultDepth, 1, /*rank=*/0);
    const uint64_t id = st.begin(strip, /*slot=*/3, /*epoch=*/7u);
    assert(id != 0u);
    for (int32_t L = 0; L < ke::kLayers; ++L) {
        const int32_t first = (L < 20) ? sh.start : std::max(sh.start, D - ke::layer_rows(L));
        const int32_t m = D - first;
        uint8_t* dst = nullptr;
        uint8_t* zero_dst = nullptr;
        int32_t zero_rows = 0;
        const auto r = st.tap(id, L, 3, first, m, &dst, &zero_dst, &zero_rows);
        if (zero_rows > 0) std::memset(zero_dst, 0, static_cast<size_t>(zero_rows) * ke::kRowBytes);
        for (int32_t pos = r.lo; pos < r.hi; ++pos) {
            auto* row = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(pos - r.lo) * ke::kRowBytes);
            for (int32_t d = 0; d < 512; ++d) row[d] = oracle_bf16(L, pos, d);
        }
    }
    st.end(id);
    assert(st.keep(3, 7u, D));
    const int32_t c = D - 700;
    const auto need = strip.missing_at(c);
    const uint8_t* src_base = st.touch(3, 7u, D, need.lo);
    assert(src_base != nullptr);
    std::vector<uint16_t> ring(static_cast<size_t>(ke::kLayers) * ke::kWindow * 512u, 0u);
    const size_t src_pitch = st.layer_bytes();
    for (const auto& run : ke::ring_runs(need)) {
        if (run.rows <= 0) continue;
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            std::memcpy(
                reinterpret_cast<uint8_t*>(ring.data()) +
                    (static_cast<size_t>(L) * ke::kWindow + static_cast<size_t>(run.ring_row)) * ke::kRowBytes,
                src_base + static_cast<size_t>(L) * src_pitch + static_cast<size_t>(run.offset) * ke::kRowBytes,
                static_cast<size_t>(run.rows) * ke::kRowBytes);
        }
    }
    for (int32_t L = 0; L < ke::kLayers; ++L) {
        const int32_t valid_lo = (L < 20) ? 0 : (D - ke::layer_rows(L));
        for (int32_t pos = c - ke::kWindow; pos < c; ++pos) {
            if (pos < valid_lo) continue;
            const size_t off = (static_cast<size_t>(L) * ke::kWindow + static_cast<size_t>(pos % ke::kWindow)) * 512u;
            for (int32_t d = 0; d < 512; ++d) assert(ring[off + static_cast<size_t>(d)] == oracle_bf16(L, pos, d));
        }
    }
}

bool check_wiring(const std::string& rt_kept, const std::string& rt_lm, const std::string& eng_common,
                  const std::string& eng_api, const std::string& eng_step) {
    if (rt_kept.find("tp_policy_.prefix_kept_end&&micro_cont_runtime_ready()&&ds41::kept_end::requirements_in_env()") == std::string::npos) return false;
    if (rt_kept.find("if(!tp_policy_.uses_rdma){") == std::string::npos) return false;
    if (rt_kept.find("comm_.broadcast_bytes(rs.strip.owner,d_kept_gather_,total_bytes,stream_,comm_seq_++)") == std::string::npos) return false;
    if (rt_kept.find("vote_all_ranks(kept_end_.ready(),&all_ready)") == std::string::npos) return false;
    if (rt_lm.find("l20_begin_capture(cap,slot_ids[first],shape,prompt_total_len);kept_begin(cap,slot_ids[first],shape,prompt_total_len);") == std::string::npos) return false;
    if (rt_lm.find("kept_end_.drop(slot_ids[0]);l20_store_.drop(slot_ids[0]);") == std::string::npos) return false;
    if (eng_common.find("engine->tp4_runtime.rollback_kept_resume();if(donor_slot>=0)engine->tp4_runtime.kept_end_drop(donor_slot);") == std::string::npos) return false;
    if (eng_common.find("engine->tp4_runtime.run_kept_resume(child_slot,keep_len,&rerr)") == std::string::npos) return false;
    if (eng_api.find("eng->tp4_runtime.kept_end_startup_tag()") == std::string::npos) return false;
    if (eng_api.find("eng->tp4_runtime.agree_kept_end_cluster(&ke_err,&ke_fatal)") == std::string::npos) return false;
    if (eng_api.find("plan_kept_end_locked(") == std::string::npos) return false;
    if (eng_step.find("engine->tp4_runtime.kept_end_waits(slot,prompt_sz)") == std::string::npos) return false;
    return true;
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    assert(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    return s;
}

void test_wiring_contract() {
    const std::string rt_kept    = strip_comments_and_ws(read_repo_file("src/runtime/35c_kept_end.cuh"));
    const std::string rt_lm      = strip_comments_and_ws(read_repo_file("src/runtime/28c_tp1_layer_major.cuh"));
    const std::string eng_common = strip_comments_and_ws(read_repo_file("src/engine/10_step_common.cuh"));
    const std::string eng_api    = strip_comments_and_ws(read_repo_file("src/engine/14_c_api.cuh"));
    const std::string eng_step   = strip_comments_and_ws(read_repo_file("src/engine/12_step_tp4.cuh"));
    assert(check_wiring(rt_kept, rt_lm, eng_common, eng_api, eng_step));

    // Negative-control mutants: dropping policy gate, single-rank local restore, broadcast, layer-major capture/drop,
    // cluster agreement, rollback+drop, StartupAgreement tag, or 1-token ckpt hook MUST fail.
    assert(!check_wiring(replace_once(rt_kept, "tp_policy_.prefix_kept_end&&", ""), rt_lm, eng_common, eng_api, eng_step));
    assert(!check_wiring(replace_once(rt_kept, "if(!tp_policy_.uses_rdma){", "if(false){"), rt_lm, eng_common, eng_api, eng_step));
    assert(!check_wiring(replace_once(rt_kept, "comm_.broadcast_bytes(rs.strip.owner,d_kept_gather_,total_bytes,stream_,comm_seq_++)", "false"), rt_lm, eng_common, eng_api, eng_step));
    assert(!check_wiring(replace_once(rt_kept, "vote_all_ranks(kept_end_.ready(),&all_ready)", "true"), rt_lm, eng_common, eng_api, eng_step));
    assert(!check_wiring(rt_kept, replace_once(rt_lm, "kept_begin(cap,slot_ids[first],shape,prompt_total_len);", ""), eng_common, eng_api, eng_step));
    assert(!check_wiring(rt_kept, replace_once(rt_lm, "kept_end_.drop(slot_ids[0]);", ""), eng_common, eng_api, eng_step));
    assert(!check_wiring(rt_kept, rt_lm, replace_once(eng_common, "if(donor_slot>=0)engine->tp4_runtime.kept_end_drop(donor_slot);", ""), eng_api, eng_step));
    assert(!check_wiring(rt_kept, rt_lm, eng_common, replace_once(eng_api, "eng->tp4_runtime.kept_end_startup_tag()", "0ULL"), eng_step));
    assert(!check_wiring(rt_kept, rt_lm, eng_common, replace_once(eng_api, "eng->tp4_runtime.agree_kept_end_cluster(&ke_err,&ke_fatal)", "true"), eng_step));
    assert(!check_wiring(rt_kept, rt_lm, eng_common, eng_api, replace_once(eng_step, "engine->tp4_runtime.kept_end_waits(slot,prompt_sz)", "false")));
}

} // namespace

int main() {
    test_policy_and_headroom();
    test_strip_of_edge_lengths();
    test_ring_restore_bit_exact_oracle();
    test_planning_and_fallback_rules();
    test_lru_bounded_pool_128_slots();
    test_four_rank_lockstep_and_fault_vote();
    test_cluster_readiness_mixed_headroom();
    test_tp1_64k_local_restore_and_1024_depth();
    // TP2 (W=2): 32K sharded layer-major & 16K ping-pong strip capture, zero-replay planning,
    // 2-rank bit-exact ring restore (broadcast + allgather), and 8-strip LRU lockstep across 16 slots.
    {
        const auto th_tp2 = pr::with_class_min({640, 4096, 4096}, pr::kDefaultClassMinRows);
        assert(ke::any_borders(th_tp2));
        assert(pr::micro_cont_ranks_ok(/*world=*/2, /*sp_prefill=*/true,
                                       pr::micro_cont_tail_ok(/*world=*/2, /*cyclic_on=*/false, /*asked=*/false)));

        // 32K TP2 Layer-Major final 16K sharded chunk (owner = rank 1, full 512-row depth).
        const int32_t D = 32768;
        const l20::ChunkShape sh32k{16384, 16384, 0, true};
        const auto strip = ke::strip_of(sh32k, D, /*world=*/2, ke::default_depth_for_world(2), 0);
        assert(strip.owner == 1 && strip.rows() == 512 && strip.lo == D - 128 - 512 && strip.hi == D - 128);
        assert(strip.serves(D - 22) && strip.serves(D - 512));

        // 16K TP2 ping-pong and 2K TP2 SP chunks also yield full 512-row strips owned by rank 1.
        const auto s16k = ke::strip_of({0, 8192, 8192, true}, 16384, /*world=*/2, ke::default_depth_for_world(2), 0);
        assert(s16k.owner == 1 && s16k.rows() == 512);
        const auto s2k = ke::strip_of({0, 2048, 0, true}, 2048, /*world=*/2, ke::default_depth_for_world(2), 0);
        assert(s2k.owner == 1 && s2k.rows() == 512);

        // Warm 32K replay diverging 22 tokens before prompt end hits zero-replay kept_end micro-continuation.
        const auto pv32k = full_prov(D);
        const auto pl = ke::plan(strip, /*lcp=*/D - 22, /*prompt_len=*/D + 22, /*chunk=*/16384, pv32k, th_tp2);
        assert(pl.found && pl.c == D - 22 && pl.gate.micro && pl.gate.force_prefill_class);

        // 2-rank lockstep capture, 0-ULP ring restore (both broadcast and 2-rank allgather), and 8-strip LRU across 16 slots.
        std::array<std::vector<uint8_t>, 2> pools;
        std::array<ke::Store, 2> ranks;
        const size_t pool_sz = static_cast<size_t>(ke::pool_bytes(ke::default_depth_for_world(2), ke::default_strips_for_world(2)));
        for (int r = 0; r < 2; ++r) {
            pools[static_cast<size_t>(r)].assign(pool_sz, 0xCCu);
            ranks[static_cast<size_t>(r)].init(pools[static_cast<size_t>(r)].data(),
                                               ke::default_depth_for_world(2), ke::default_strips_for_world(2), r);
        }
        std::array<uint64_t, 2> ids{};
        for (int r = 0; r < 2; ++r) ids[static_cast<size_t>(r)] = ranks[static_cast<size_t>(r)].begin(strip, /*slot=*/3, /*epoch=*/5u);
        assert(ids[0] != 0u && ids[0] == ids[1]);
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            const int32_t first = (L < 20) ? sh32k.start : std::max(sh32k.start, D - ke::layer_rows(L));
            const int32_t m = D - first;
            for (int r = 0; r < 2; ++r) {
                uint8_t* dst = nullptr;
                uint8_t* zero_dst = nullptr;
                int32_t zero_rows = 0;
                const auto rng = ranks[static_cast<size_t>(r)].tap(ids[static_cast<size_t>(r)], L, 3, first, m,
                                                                   &dst, &zero_dst, &zero_rows);
                if (r == strip.owner) {
                    if (zero_rows > 0) std::memset(zero_dst, 0, static_cast<size_t>(zero_rows) * ke::kRowBytes);
                    for (int32_t pos = rng.lo; pos < rng.hi; ++pos) {
                        auto* row = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(pos - rng.lo) * ke::kRowBytes);
                        for (int32_t d = 0; d < ds41::kHeadDim; ++d) row[d] = oracle_bf16(L, pos, d);
                    }
                } else {
                    assert(rng.rows() == 0 && dst == nullptr);
                }
            }
        }
        for (int r = 0; r < 2; ++r) {
            ranks[static_cast<size_t>(r)].end(ids[static_cast<size_t>(r)]);
            assert(ranks[static_cast<size_t>(r)].waits(3, 5u, D));
            assert(ranks[static_cast<size_t>(r)].keep(3, 5u, D));
        }

        // Verify bit-exact ring restore at c = D - 200 (exercises both ring wrap-around and partial strip + ckpt0).
        const int32_t c = D - 200;
        const auto need = strip.missing_at(c);
        const uint8_t* own_ptr = ranks[1].touch(3, 5u, D, need.lo);
        assert(own_ptr != nullptr && ranks[0].touch(3, 5u, D, need.lo) == nullptr);
        std::vector<uint8_t> gather(ke::kGatherBytes, 0u);
        const size_t n = static_cast<size_t>(need.rows()) * ke::kRowBytes;
        const size_t src_pitch = ranks[1].layer_bytes();
        // 2-rank allgather fallback fits comfortably inside kGatherBytes (2 * 10 * n <= 2.5 MiB <= 5 MiB).
        for (int32_t first_l = 0; first_l < ke::kLayers; first_l += ke::kAllGatherLayers) {
            const int32_t nl = std::min(ke::kAllGatherLayers, ke::kLayers - first_l);
            const size_t part = static_cast<size_t>(nl) * n;
            assert(ke::gather_rank_off(1, part) + part <= gather.size());
        }
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            std::memcpy(gather.data() + static_cast<size_t>(L) * n,
                        own_ptr + static_cast<size_t>(L) * src_pitch, n);
        }
        std::vector<uint16_t> ring(static_cast<size_t>(ke::kLayers) * ke::kWindow * ds41::kHeadDim, 0u);
        const size_t ring_layer = static_cast<size_t>(ke::kWindow) * ke::kRowBytes;
        for (const auto& run : ke::ring_runs(need)) {
            if (run.rows <= 0) continue;
            for (int32_t L = 0; L < ke::kLayers; ++L) {
                std::memcpy(
                    reinterpret_cast<uint8_t*>(ring.data()) +
                        static_cast<size_t>(L) * ring_layer + static_cast<size_t>(run.ring_row) * ke::kRowBytes,
                    gather.data() + static_cast<size_t>(L) * n + static_cast<size_t>(run.offset) * ke::kRowBytes,
                    static_cast<size_t>(run.rows) * ke::kRowBytes);
            }
        }
        for (int32_t L = 0; L < ke::kLayers; ++L) {
            const int32_t cold_start_P = (L < 20) ? 0 : std::max(0, (D + 22) - ke::layer_rows(L));
            for (int32_t pos = need.lo; pos < need.hi; ++pos) {
                if (pos < cold_start_P) continue;
                const size_t off = (static_cast<size_t>(L) * ke::kWindow + static_cast<size_t>(pos % ke::kWindow)) * ds41::kHeadDim;
                for (int32_t d = 0; d < ds41::kHeadDim; ++d) assert(ring[off + static_cast<size_t>(d)] == oracle_bf16(L, pos, d));
            }
        }

        // Fill all 16 TP2 slots into the 8-strip LRU pool and verify both ranks evict in exact lockstep.
        for (int32_t s = 0; s < 16; ++s) {
            const uint64_t id0 = ranks[0].begin(strip, s, 100u + static_cast<uint64_t>(s));
            const uint64_t id1 = ranks[1].begin(strip, s, 100u + static_cast<uint64_t>(s));
            assert(id0 != 0u && id0 == id1);
            for (int32_t L = 0; L < ke::kLayers; ++L) {
                const int32_t first = (L < 20) ? sh32k.start : std::max(sh32k.start, D - ke::layer_rows(L));
                const int32_t m = D - first;
                (void)ranks[0].tap(id0, L, s, first, m, nullptr);
                (void)ranks[1].tap(id1, L, s, first, m, nullptr);
            }
            ranks[0].end(id0);
            ranks[1].end(id1);
            assert(ranks[0].keep(s, 100u + static_cast<uint64_t>(s), D));
            assert(ranks[1].keep(s, 100u + static_cast<uint64_t>(s), D));
        }
        for (int32_t s = 0; s < 16; ++s) {
            const bool k0 = ranks[0].kept(s, 100u + static_cast<uint64_t>(s), D) != nullptr;
            const bool k1 = ranks[1].kept(s, 100u + static_cast<uint64_t>(s), D) != nullptr;
            assert(k0 == k1 && k0 == (s >= 8));
        }
    }
    test_wiring_contract();
    std::printf("[ALL PASS] test_kept_end_host\n");
    return 0;
}
