// tests/test_active128_graph_host.cpp: Active-128 CUDA Graph capture/replay (M = 193..512)
// host unit tests (pure C++17, zero CUDA).
//
// Verifies:
//   1. Exact layout & alignment of DecodeMetaSlab (192 rows, 12 tiles, 107,712 B) vs
//      DecodeMetaSlab512 (512 rows, 32 tiles, 286,976 B, +179,264 B delta), and exact DMA lengths
//      proving M <= 192 graphs pay 0 extra prefix bytes.
//   2. Eligibility matrix: kMaxVerifyRows/kDecodeGraphMaxM stay 192; kActiveGraphMaxM == 512;
//      wide_decode classification is preserved intact; extended_graph_eligible & DecodeGraphGate
//      admit ONLY TP4 BINV ordinary multi-slot linear decode M = 193..512 under DS41_ACTIVE128_GRAPH=1,
//      and decline M=513, non-TP4, BINV=0, NVMe offload, scoring, vision, shared/sliced prompt,
//      single-slot raw chunks, and full-logit block verification.
//   3. O(M * W) run-sorted metadata validator & builder (`is_sorted_slot_runs_ascending` &
//      `fill_sorted_runs_decode_meta`): declines interleaving, position gaps, non-ascending positions,
//      and invalid slots; matches the general O(M^2) reference builder bit-for-bit across B=1..128,
//      M=193..512, odd/even bases, and SWA wrap boundaries 0/126/127/128/129/16384/65536.
//   4. Grouped CSA2 extension for M <= 512 (up to 32 LctxQueryGroups tiles, 96-CTA proportional
//      planner) while keeping IdxSplit strictly unchanged at M = 9..64.
//   5. DecodeGraphKey equality, hash, and Segment A/B/C normalization at M = 256, 384, 512.
//   6. Separate bounded 24-entry large-exec partition in DecodeGraphCacheT:
//        - Priority buckets {256, 384, 512} capture on 1st miss;
//        - Secondary buckets {224, 288, 320, 352, 448} & arbitrary 193..511 require 3 sightings;
//        - Churning 40+ large graphs evicts inside the 24-entry large partition (non-priority first)
//          while evicting ZERO entries from the 192-entry M <= 192 hot working set!
//   7. StartupAgreement digest folding: strict no-op at default DS41_ACTIVE128_GRAPH=0, distinct
//      digests per active cap (256/384/512) when ON, and fail-closed mismatch rejection on TP4.
//   8. Source wiring pins across 22_init_lifecycle.cuh, 29_decode_forward.cuh (incl. non-ring
//      argmax pack guard `M <= lm_arg_cap_`), and 14_c_api.cuh.

#include "ds41_config.h"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_fast.h"
#include "ds41_startup_agree.hpp"
#include "ds41_wide_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static int g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

namespace rt = ds41::runtime;
namespace wd = ds41::wide_decode;
namespace p17g = ds41::p17g;

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    CHECK(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct DestroyCounter {
    int* count = nullptr;
    void operator()(int) const noexcept {
        if (count) ++(*count);
    }
};

static void test_slab_layouts_and_dma_lengths() {
    static_assert(ds41::kMaxVerifyRows == 192, "kMaxVerifyRows must stay 192");
    static_assert(rt::kDecodeGraphMaxM == 192, "kDecodeGraphMaxM must stay 192");
    static_assert(rt::kActiveGraphMaxM == 512, "kActiveGraphMaxM must be 512");
    static_assert(rt::kLctxMaxTiles == 12, "legacy kLctxMaxTiles must stay 12");
    static_assert(rt::kActiveGraphLctxMaxTiles == 32, "kActiveGraphLctxMaxTiles must be 32");

    CHECK(sizeof(rt::LctxQueryGroups) == 67u);
    CHECK(sizeof(p17g::DecodeMetaSlab) == 107712u);
    CHECK(offsetof(p17g::DecodeMetaSlab, batch_win_prev) == 9408u);
    CHECK(sizeof(p17g::DecodeMetaSlab512) == 286976u);
    CHECK(offsetof(p17g::DecodeMetaSlab512, batch_win_prev) == 24832u);
    CHECK(sizeof(p17g::DecodeMetaSlab512) - sizeof(p17g::DecodeMetaSlab) == 179264u);

    // Small M <= 192 graphs use DecodeMetaSlab view (0 extra prefix bytes!).
    CHECK(p17g::decode_meta_slab_copy_bytes(1, true) == 9408u + 1u * 128u * 4u);
    CHECK(p17g::decode_meta_slab_copy_bytes(192, true) == sizeof(p17g::DecodeMetaSlab));
    // Extended M = 193..512 graphs derive exact DMA length from DecodeMetaSlab512.
    CHECK(p17g::decode_meta_slab_copy_bytes_t<p17g::DecodeMetaSlab512>(256, true) ==
          24832u + 256u * 128u * 4u);
    CHECK(p17g::decode_meta_slab_copy_bytes_t<p17g::DecodeMetaSlab512>(384, true) ==
          24832u + 384u * 128u * 4u);
    CHECK(p17g::decode_meta_slab_copy_bytes_t<p17g::DecodeMetaSlab512>(512, true) ==
          sizeof(p17g::DecodeMetaSlab512));
    // Clamping never overruns backing slab.
    CHECK(p17g::decode_meta_slab_copy_bytes(512, true) == sizeof(p17g::DecodeMetaSlab));
    CHECK(p17g::decode_meta_slab_copy_bytes_t<p17g::DecodeMetaSlab512>(1024, true) ==
          sizeof(p17g::DecodeMetaSlab512));
}

static void test_eligibility_matrix() {
    // 1. Env parsing: default ON on W==4, OFF on W<4; explicit "0" disables everywhere.
    CHECK(!wd::parse_active128_graph(nullptr, false));
    CHECK(wd::parse_active128_graph(nullptr, true));
    CHECK(!wd::parse_active128_graph("", false));
    CHECK(wd::parse_active128_graph("", true));
    CHECK(!wd::parse_active128_graph("0", true));
    CHECK(!wd::parse_active128_graph("true", true));
    CHECK(wd::parse_active128_graph("1", false));
    ::unsetenv("DS41_ACTIVE128_GRAPH");
    CHECK(wd::env_active128_graph(4) && wd::env_active128_graph());
    CHECK(!wd::env_active128_graph(1) && !wd::env_active128_graph(2) && !wd::env_active128_graph(3));
    ::setenv("DS41_ACTIVE128_GRAPH", "0", 1);
    CHECK(!wd::env_active128_graph(4));
    ::unsetenv("DS41_ACTIVE128_GRAPH");

    // 2. resolve_active_graph_max_m: requires env=1, active>64, decode_max_m>192, W==4, BINV, non-offload.
    CHECK(wd::resolve_active_graph_max_m(false, 512, 128, 4, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512,  64, 4, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  192, 128, 4, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 1, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 2, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 3, true, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 4, false, false) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 4, true, true) == 192);
    CHECK(wd::resolve_active_graph_max_m(true,  256, 128, 4, true, false) == 256);
    CHECK(wd::resolve_active_graph_max_m(true,  384, 128, 4, true, false) == 384);
    CHECK(wd::resolve_active_graph_max_m(true,  512, 128, 4, true, false) == 512);
    CHECK(wd::resolve_active_graph_max_m(true,  768, 128, 4, true, false) == 512); // clamped to 512

    // 3. ForwardClass: keeps wide_decode intact while exposing extended_graph_eligible.
    for (int M : {191, 192, 193, 224, 256, 288, 320, 352, 384, 448, 511, 512, 513}) {
        wd::ForwardClassInput in{};
        in.M = M;
        in.graph_max_m = 192;
        in.decode_max_m = 512;
        in.max_active_reqs = 128;
        in.explicit_wide_decode = true;

        // Negotiated OFF: identical to RC1 (force_eager_decode == wide_decode).
        in.allow_extended_graph = false;
        const auto off = wd::classify_forward(in);
        const bool is_wide = (M >= 193 && M <= 512);
        CHECK(off.wide_decode == is_wide);
        CHECK(!off.extended_graph_eligible);
        CHECK(off.force_eager_decode == is_wide);
        CHECK(off.graph_eligible_m == (M <= 192));

        // Negotiated ON: wide_decode stays identical; M=193..512 multi-slot becomes extended_graph_eligible.
        in.allow_extended_graph = true;
        const auto on = wd::classify_forward(in);
        CHECK(on.wide_decode == is_wide);
        CHECK(on.is_prefill_for_win == off.is_prefill_for_win);
        CHECK(on.is_prefill_graph_gate == off.is_prefill_graph_gate);
        CHECK(on.graph_eligible_m == (M <= 192));
        CHECK(on.extended_graph_eligible == is_wide);
        CHECK(!on.force_eager_decode);
    }

    // 4. Negative classification cases: MUST NEVER become extended_graph_eligible!
    auto base_on = [](int M) {
        wd::ForwardClassInput in{};
        in.M = M;
        in.decode_max_m = 512;
        in.max_active_reqs = 128;
        in.explicit_wide_decode = true;
        in.allow_extended_graph = true;
        return in;
    };
    {
        auto in = base_on(256);
        in.contiguous_single_slot = true;
        const auto c = wd::classify_forward(in);
        CHECK(c.wide_decode && !c.extended_graph_eligible && c.force_eager_decode);
    }
    {
        auto in = base_on(256);
        in.prompt_total_len = 4096u;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }
    {
        auto in = base_on(256);
        in.skip_head = true;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }
    {
        auto in = base_on(256);
        in.last_only_head = true;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }
    {
        auto in = base_on(384);
        in.slice_tails_head = true;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }
    {
        auto in = base_on(256);
        in.vis_chunk_active = true;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }
    {
        auto in = base_on(256);
        in.micro_forced_class = true;
        CHECK(!wd::classify_forward(in).extended_graph_eligible);
    }

    // 5. DecodeGraphGate: Arm A (allow=false), Arm B (allow=true, cuda_graph=false), Arm C (both true).
    rt::DecodeGraphGateInput g{};
    g.max_m = 512;
    g.M = 384;
    g.world_size = 4;
    g.ring_direct_active = true;
    g.ring_max_elems = 512u * 5120u;
    g.allow_extended_graph = false;
    g.cuda_graph_enabled = true;
    // Arm A: extended off -> declines M=384 even if max_m=512.
    CHECK(!rt::DecodeGraphGate::should_prestage_decode(g));
    CHECK(!rt::DecodeGraphGate::should_attempt(g));

    // Arm B: extended on + cuda_graph=false -> prestages identical segments eagerly!
    g.allow_extended_graph = true;
    g.cuda_graph_enabled = false;
    CHECK(rt::DecodeGraphGate::should_prestage_decode(g));
    CHECK(!rt::DecodeGraphGate::should_attempt(g));

    // Arm C: extended on + cuda_graph=true -> prestages AND attempts graph capture/replay!
    g.cuda_graph_enabled = true;
    CHECK(rt::DecodeGraphGate::should_prestage_decode(g));
    CHECK(rt::DecodeGraphGate::should_attempt(g));

    // Gate rejections for M > 192:
    { auto x = g; x.M = 513; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.world_size = 2; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.world_size = 3; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.world_size = 1; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.keep_full_logits = true; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.skip_target_sample = true; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.ring_max_elems = 256u * 5120u; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.profile_step = true; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.has_custom_init_state = true; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.has_host_diag_outputs = true; CHECK(!rt::DecodeGraphGate::should_prestage_decode(x)); }
    { auto x = g; x.graph_disabled_fault = true;
      CHECK(rt::DecodeGraphGate::should_prestage_decode(x));
      CHECK(!rt::DecodeGraphGate::should_attempt(x)); }
}

static void test_sorted_runs_validator_and_builder_parity() {
    // Negative validator cases: interleaving, gaps, reversed positions, out-of-range slots.
    {
        // Interleaved slot 0: [0, 1, 0]
        const int32_t s[3] = {0, 1, 0};
        const int32_t p[3] = {10, 20, 11};
        CHECK(!p17g::is_sorted_slot_runs_ascending(s, p, 3, 128));
    }
    {
        // Gap inside slot 5: pos 10 -> 12
        const int32_t s[2] = {5, 5};
        const int32_t p[2] = {10, 12};
        CHECK(!p17g::is_sorted_slot_runs_ascending(s, p, 2, 128));
    }
    {
        // Duplicate / descending position inside slot 5
        const int32_t s[2] = {5, 5};
        const int32_t p[2] = {10, 10};
        CHECK(!p17g::is_sorted_slot_runs_ascending(s, p, 2, 128));
    }
    {
        // Out-of-range slot 128 (or negative)
        const int32_t s[2] = {127, 128};
        const int32_t p[2] = {0, 0};
        CHECK(!p17g::is_sorted_slot_runs_ascending(s, p, 2, 128));
        const int32_t sneg[1] = {-1};
        CHECK(!p17g::is_sorted_slot_runs_ascending(sneg, p, 1, 128));
    }

    // Reference O(M^2) builder matching 29_decode_forward.cuh general path verbatim.
    auto run_parity = [](const std::vector<int32_t>& slots, const std::vector<int32_t>& pos) {
        const int M = static_cast<int>(slots.size());
        CHECK(p17g::is_sorted_slot_runs_ascending(slots.data(), pos.data(), M, ds41::kMaxSlots));

        std::vector<int32_t> fast_win(static_cast<size_t>(M) * ds41::kSwaWindow, 0x55);
        std::vector<int32_t> fast_tap(static_cast<size_t>(M), 0x55);
        std::vector<int32_t> fast_pair(static_cast<size_t>(M), 0x55);
        std::vector<int32_t> fast_save(static_cast<size_t>(M), 0x55);

        p17g::fill_sorted_runs_decode_meta(
            fast_win.data(), fast_tap.data(), fast_pair.data(), fast_save.data(),
            slots.data(), pos.data(), M, /*fill_comp_pairs=*/true);

        // Reference O(M^2) calculation
        std::vector<int32_t> ref_win(static_cast<size_t>(M) * ds41::kSwaWindow, -1);
        for (int m = 0; m < M; ++m) {
            const int32_t win_start = std::max(0, pos[m] - ds41::kSwaWindow + 1);
            for (int j = 0; j < M; ++j) {
                if (slots[j] == slots[m] && pos[j] >= win_start && pos[j] <= pos[m]) {
                    ref_win[static_cast<size_t>(m) * ds41::kSwaWindow + (pos[j] - win_start)] = j;
                }
            }
        }
        std::vector<int32_t> ref_tap(static_cast<size_t>(M), -1);
        for (int s = 0; s < ds41::kMaxSlots; ++s) {
            int max_p = -1, max_row = -1;
            for (int m = 0; m < M; ++m) {
                if (slots[m] == s && pos[m] >= max_p) { max_p = pos[m]; max_row = m; }
            }
            if (max_row >= 0) ref_tap[max_row] = s;
        }
        std::vector<int32_t> ref_pair(static_cast<size_t>(M), -1);
        std::vector<int32_t> ref_save(static_cast<size_t>(M), 0);
        for (int m = 0; m < M; ++m) ref_save[m] = ((pos[m] & 1) == 0) ? 1 : 0;
        for (int m = 0; m < M; ++m) {
            if ((pos[m] & 1) == 1) {
                for (int j = 0; j < M; ++j) {
                    if (slots[j] == slots[m] && pos[j] == pos[m] - 1) {
                        ref_pair[m] = j;
                        ref_save[j] = 0;
                        break;
                    }
                }
            }
        }

        CHECK(fast_win == ref_win);
        CHECK(fast_tap == ref_tap);
        CHECK(fast_pair == ref_pair);
        CHECK(fast_save == ref_save);
    };

    // Sweep B=128 waves at M=193, 256, 384, 512 with ragged K in {1,2,3,4}, high slot 127,
    // odd/even bases, and SWA/context boundaries 0, 126, 127, 128, 129, 16383, 16384, 65535, 65536.
    const int32_t bases[] = {0, 1, 2, 125, 126, 127, 128, 129, 511, 512, 16383, 16384, 65535, 65536};
    for (int target_m : {193, 256, 384, 512}) {
        std::vector<int32_t> slots, pos;
        slots.reserve(static_cast<size_t>(target_m));
        pos.reserve(static_cast<size_t>(target_m));
        int rem = target_m;
        for (int b = 0; b < 128 && rem > 0; ++b) {
            const int slots_left = 128 - b;
            int run_len = (rem + slots_left - 1) / slots_left;
            if (b % 3 == 0 && rem > slots_left) run_len = std::min(rem - (slots_left - 1), run_len + 1);
            run_len = std::max(1, std::min(run_len, rem));
            const int32_t slot = 127 - b; // non-monotonic slot order (still contiguous per slot!)
            const int32_t p0 = bases[static_cast<size_t>(b) % (sizeof(bases) / sizeof(bases[0]))];
            for (int k = 0; k < run_len; ++k) {
                slots.push_back(slot);
                pos.push_back(p0 + k);
            }
            rem -= run_len;
        }
        CHECK(static_cast<int>(slots.size()) == target_m);
        run_parity(slots, pos);
    }
}

static void test_grouped_csa2_512_and_idx_split_unchanged() {
    // Ordinary grouped CSA2: legacy 3-arg call stays <= 192; 4-arg call covers up to 512.
    CHECK(rt::csa2_shared_decode(true, false, 192));
    CHECK(!rt::csa2_shared_decode(true, false, 193));
    CHECK(rt::csa2_shared_decode(true, false, 193, rt::kActiveGraphMaxM));
    CHECK(rt::csa2_shared_decode(true, false, 512, rt::kActiveGraphMaxM));
    CHECK(!rt::csa2_shared_decode(true, false, 513, rt::kActiveGraphMaxM));
    CHECK(!rt::csa2_shared_decode(true, true, 256, rt::kActiveGraphMaxM)); // prefill declined

    // Pack 32 tiles (512 rows, capacity 16 -> 32 tiles) into DecodeMetaSlab512::csa2_groups.
    std::vector<int32_t> slots(512), pos(512);
    for (int i = 0; i < 512; ++i) {
        slots[i] = i / 4; // 128 slots x 4 rows
        pos[i] = 1024 + (slots[i] % 16) * 2048 + (i % 4);
    }
    rt::LctxQueryGroups groups[rt::kActiveGraphLctxMaxTiles]{};
    const int n16 = rt::pack_lctx_query_groups(
        slots.data(), 512, /*capacity=*/16, groups, rt::kActiveGraphLctxMaxTiles, pos.data());
    CHECK(n16 == 32);
    for (int t = 0; t < 32; ++t) {
        CHECK(groups[t].count == 4u); // 16 rows / 4 rows per slot = 4 groups
        CHECK(groups[t].prop_ctas > 0u && groups[t].prop_ctas <= rt::LctxQueryGroups::kMaxPropCtas);
        CHECK(groups[t].first[groups[t].count] == 16u);
    }
    // Capacity 32 -> 16 tiles.
    const int n32 = rt::pack_lctx_query_groups(
        slots.data(), 512, /*capacity=*/32, groups, rt::kActiveGraphLctxMaxTiles, pos.data());
    CHECK(n32 == 16);

    // IdxSplit MUST remain strictly capped at 64 rows (never widened into 193..512)!
    static_assert(rt::IdxSplit::min_rows == 9 && rt::IdxSplit::max_rows == 64,
                  "IdxSplit must stay M=9..64");
    const rt::IdxSplit sp256 = rt::plan_idx_split(slots.data(), pos.data(), 256, 4, 0);
    CHECK(!sp256.active);
    const rt::IdxSplit sp512 = rt::plan_idx_split(slots.data(), pos.data(), 512, 4, 0);
    CHECK(!sp512.active);
}

static void test_graph_key_and_abc_normalization() {
    for (int M : {256, 384, 512}) {
        rt::DecodeGraphKey base{};
        base.M = M;
        base.short_ctx = 0u;
        base.all_same_slot = 0u;
        base.has_spec_snapshot = 1u;
        base.do_head = 1u;
        base.engram_mask = 3u;
        base.kernel_flags = 0x3Fu;
        base.longctx_flags = 0x17u; // shared + cert + grouped + ratio2 > 16384
        base.short_idx_skip = 0x89u; // ring argmax + g16 + ratio2 skip
        base.generation = 7u;

        const rt::DecodeGraphKey segA = rt::make_decode_graph_segment_key(base, rt::kDecodeGraphSegmentA, 3u);
        const rt::DecodeGraphKey segB = rt::make_decode_graph_segment_key(base, rt::kDecodeGraphSegmentB, 3u);
        const rt::DecodeGraphKey segC = rt::make_decode_graph_segment_key(base, rt::kDecodeGraphSegmentC, 3u);

        CHECK(segA.M == M && segB.M == M && segC.M == M);
        CHECK(segA.segment == 1u && segB.segment == 2u && segC.segment == 3u);
        CHECK(segA.engram_mask == 0u && segB.engram_mask == 1u && segC.engram_mask == 2u);
        CHECK(segA.do_head == 0u && segB.do_head == 0u && segC.do_head == 1u);

        // Segment B MUST still distinguish L2/L8 ratio-2 >16384 and skip paths!
        rt::DecodeGraphKey base_l2_diff = base;
        base_l2_diff.longctx_flags ^= 0x10u;
        const rt::DecodeGraphKey segB2 = rt::make_decode_graph_segment_key(base_l2_diff, rt::kDecodeGraphSegmentB, 3u);
        CHECK(!(segB == segB2));
        CHECK(rt::DecodeGraphKeyHash{}(segB) != rt::DecodeGraphKeyHash{}(segB2));

        // Segment C retains L14 Engram bit and head!
        const rt::DecodeGraphKey segC_no14 = rt::make_decode_graph_segment_key(base, rt::kDecodeGraphSegmentC, 1u);
        CHECK(!(segC == segC_no14));
        CHECK(rt::DecodeGraphKeyHash{}(segC) != rt::DecodeGraphKeyHash{}(segC_no14));
    }

    // Distinct M values produce distinct keys & hashes.
    std::unordered_set<rt::DecodeGraphKey, rt::DecodeGraphKeyHash> key_set;
    for (int M : rt::kExtendedDecodeBuckets) {
        rt::DecodeGraphKey k{};
        k.M = M;
        k.do_head = 1u;
        k.generation = 1u;
        CHECK(key_set.insert(k).second);
    }
    CHECK(key_set.size() == 8u);
}

static void test_bounded_24_entry_large_cache_partition() {
    // Verify extended bucket tables.
    CHECK(rt::kExtendedDecodeBuckets.size() == 8u);
    CHECK(rt::kPriorityExtendedDecodeBuckets.size() == 3u);
    for (int b : {224, 256, 288, 320, 352, 384, 448, 512}) {
        CHECK(rt::is_extended_decode_bucket(b));
        CHECK(!rt::is_canonical_decode_bucket(b));
    }
    for (int b : {256, 384, 512}) CHECK(rt::is_priority_extended_decode_bucket(b));
    for (int b : {193, 224, 288, 320, 352, 448, 511}) CHECK(!rt::is_priority_extended_decode_bucket(b));

    int destroyed = 0;
    rt::SpeculativeDecodeGraphCacheT<int, DestroyCounter> cache(
        DestroyCounter{&destroyed},
        /*max_entries=*/192u,
        /*strict_buckets=*/false,
        /*max_large_entries=*/24u,
        /*max_capture_m=*/192);

    // 1. Default max_capture_m=192 rejects M > 192 completely.
    auto make_k = [&](int M, uint8_t seg, uint8_t kflags = 0u) {
        rt::DecodeGraphKey k{};
        k.M = M;
        k.segment = seg;
        k.kernel_flags = kflags;
        k.do_head = (seg == 3u) ? 1u : 0u;
        k.generation = cache.generation();
        return k;
    };
    CHECK(!cache.should_capture_on_miss(make_k(256, 1u)));
    CHECK(!cache.should_capture_on_miss(make_k(512, 3u)));

    // 2. Fill the hot M <= 192 working set to full 192 entries!
    std::vector<rt::DecodeGraphKey> small_keys;
    small_keys.reserve(192);
    for (int i = 0; i < 64; ++i) {
        const int M = rt::kCanonicalDecodeBuckets[static_cast<size_t>(i % 24)];
        const uint8_t kf = static_cast<uint8_t>(i / 24);
        for (uint8_t seg = 1u; seg <= 3u; ++seg) {
            auto k = make_k(M, seg, kf);
            CHECK(cache.should_capture_on_miss(k));
            cache.insert(k, 1000 + static_cast<int>(small_keys.size()));
            small_keys.push_back(k);
        }
    }
    CHECK(small_keys.size() == 192u);
    CHECK(cache.stats().cached_entries == 192u);
    CHECK(cache.stats().large_cached_entries == 0u);
    CHECK(cache.stats().evictions == 0u);

    // 3. Enable max_capture_m = 512.
    cache.set_max_capture_m(512);
    CHECK(cache.max_capture_m() == 512);
    CHECK(!cache.should_capture_on_miss(make_k(513, 1u)));

    // Priority buckets {256, 384, 512} capture on 1st miss!
    for (int M : {256, 384, 512}) {
        for (uint8_t seg = 1u; seg <= 3u; ++seg) {
            auto k = make_k(M, seg, 0u);
            CHECK(cache.should_capture_on_miss(k));
            cache.insert(k, 5000 + M * 10 + seg);
        }
    }
    CHECK(cache.stats().large_cached_entries == 9u);
    CHECK(cache.stats().cached_entries == 192u + 9u);
    CHECK(cache.stats().evictions == 0u);

    // Secondary buckets {224, 288, 320, 352, 448} and arbitrary M=271 require 3 sightings!
    for (int M : {224, 288, 320, 352, 448, 271}) {
        auto k = make_k(M, 3u, 0u);
        CHECK(!cache.should_capture_on_miss(k)); // sighting 1
        CHECK(!cache.should_capture_on_miss(k)); // sighting 2
        CHECK(cache.should_capture_on_miss(k));  // sighting 3 -> admit!
        cache.insert(k, 7000 + M);
    }
    CHECK(cache.stats().large_cached_entries == 15u);

    // 4. Churn 30 MORE large entries (M > 192): large partition caps at 24, evicts non-priority first,
    //    AND evicts ZERO entries from the 192-entry M <= 192 working set!
    for (int i = 0; i < 30; ++i) {
        const int M = 200 + i; // non-priority arbitrary shapes
        auto k = make_k(M, 1u, 1u);
        CHECK(!cache.should_capture_on_miss(k));
        CHECK(!cache.should_capture_on_miss(k));
        CHECK(cache.should_capture_on_miss(k));
        cache.insert(k, 9000 + i);
    }
    const auto st = cache.stats();
    CHECK(st.large_cached_entries == 24u);
    CHECK(st.cached_entries == 192u + 24u);
    CHECK(st.large_evictions > 0u);
    CHECK(st.evictions == st.large_evictions); // ZERO small-partition evictions!
    CHECK(destroyed == static_cast<int>(st.large_evictions));

    // Every single one of the 192 M <= 192 hot entries MUST still hit!
    for (size_t i = 0; i < small_keys.size(); ++i) {
        int h = -1;
        CHECK(cache.find(small_keys[i], h));
        CHECK(h == 1000 + static_cast<int>(i));
    }
    // All 9 priority {256, 384, 512} x 3-segment entries MUST still survive because non-priority evicted first!
    for (int M : {256, 384, 512}) {
        for (uint8_t seg = 1u; seg <= 3u; ++seg) {
            int h = -1;
            CHECK(cache.find(make_k(M, seg, 0u), h));
            CHECK(h == 5000 + M * 10 + seg);
        }
    }

    // 5. Strict buckets mode admits all 8 extended buckets and declines arbitrary M=271.
    cache.set_strict_buckets(true);
    CHECK(cache.should_capture_on_miss(make_k(224, 1u, 2u)));
    CHECK(cache.should_capture_on_miss(make_k(448, 2u, 2u)));
    CHECK(!cache.should_capture_on_miss(make_k(271, 1u, 2u)));
    cache.set_strict_buckets(false);

    // 6. invalidate_all clears both partitions cleanly (zero leaks).
    cache.invalidate_all();
    CHECK(cache.stats().cached_entries == 0u);
    CHECK(cache.stats().large_cached_entries == 0u);
    CHECK(destroyed == static_cast<int>(st.large_evictions) + 192 + 24);
}

static void test_startup_agreement_folding() {
    constexpr uint64_t kBase = 0xCAFEBABE12345678ULL;
    // Strict no-op when <= 192 (DS41_ACTIVE128_GRAPH=0 default!).
    CHECK(wd::fold_active128_graph_startup_agreement(kBase, 0) == kBase);
    CHECK(wd::fold_active128_graph_startup_agreement(kBase, 192) == kBase);

    const uint64_t d256 = wd::fold_active128_graph_startup_agreement(kBase, 256);
    const uint64_t d384 = wd::fold_active128_graph_startup_agreement(kBase, 384);
    const uint64_t d512 = wd::fold_active128_graph_startup_agreement(kBase, 512);
    CHECK(d256 != kBase && d384 != kBase && d512 != kBase);
    CHECK(d256 != d384 && d384 != d512 && d256 != d512);

    auto make_tp4 = [&](uint16_t max_graph_m, uint64_t digest) {
        std::vector<ds41::StartupAgreement> ranks(4);
        for (auto& a : ranks) {
            std::memset(&a, 0, sizeof(a));
            a.abi_version = DS41_ABI_VERSION;
            a.world_size = 4u;
            a.max_slots = 128u;
            a.max_graph_m = max_graph_m;
            a.max_model_len = a.kv_pool_tokens = 524288u;
            a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
            a.engram_meta_digest = a.pack_digest_u64 = a.engram_digest_u64 = 0xABCDEF0123456789ULL;
            a.binary_digest_u64 = digest;
        }
        return ranks;
    };

    // Homogeneous TP4 ON agrees cleanly.
    {
        auto ranks = make_tp4(512u, d512);
        std::string err;
        CHECK(ds41::verify_cluster_agreement(ranks.data(), 4, &err));
        CHECK(err.empty());
    }
    // Single rank with DS41_ACTIVE128_GRAPH=0 (192) vs others ON (512) MUST fail closed!
    {
        auto ranks = make_tp4(512u, d512);
        ranks[3].max_graph_m = 192u;
        ranks[3].binary_digest_u64 = kBase;
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(ranks.data(), 4, &err));
    }
    // Same max_graph_m but mismatched active128_graph digest MUST fail closed!
    {
        auto ranks = make_tp4(512u, d512);
        ranks[2].binary_digest_u64 = d384;
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(ranks.data(), 4, &err));
        CHECK(err.find("binary_digest_u64") != std::string::npos);
    }
}

static void test_source_wiring_pins() {
    const std::string init = read_file_text("src/runtime/22_init_lifecycle.cuh");
    const std::string fwd  = read_file_text("src/runtime/29_decode_forward.cuh");
    const std::string api  = read_file_text("src/engine/14_c_api.cuh");

    CHECK(init.find("resolve_active_graph_max_m(") != std::string::npos);
    CHECK(init.find("decode_graphs_.set_max_capture_m(active_graph_max_m_)") != std::string::npos);
    CHECK(init.find("sizeof(ds41::p17g::DecodeMetaSlab512)") != std::string::npos);
    CHECK(init.find("std::min(max_M, active_graph_max_m_)") != std::string::npos);

    // Non-ring argmax pack guard at 29_decode_forward.cuh uses allocated lm_arg_cap_, NOT kDecodeGraphMaxM!
    CHECK(fwd.find("did_local_argmax && d_lm_arg_local_ != nullptr && M <= lm_arg_cap_") != std::string::npos);
    CHECK(fwd.find("did_local_argmax && d_lm_arg_local_ != nullptr && M <= kDecodeGraphMaxM") == std::string::npos);
    CHECK(fwd.find("is_sorted_slot_runs_ascending(") != std::string::npos);
    CHECK(fwd.find("fill_sorted_runs_decode_meta(") != std::string::npos);
    CHECK(fwd.find("resume_redirect_armed(") != std::string::npos);
    CHECK(fwd.find("decode_meta_slab_copy_bytes_t<ds41::p17g::DecodeMetaSlab512>") != std::string::npos);
    CHECK(fwd.find("!use_slab_512 && idx_split_ready_") != std::string::npos);

    CHECK(api.find("fcfg.active128_graph = eng->active128_graph_requested;") != std::string::npos);
    CHECK(api.find("fold_active128_graph_startup_agreement(") != std::string::npos);

    // Wide ordinary-decode mHC-behind-AR and 1-CTA fused Ring-mHC epilogue wiring (M = 193..512, 0 B extra VRAM).
    const std::string layer = read_file_text("src/runtime/27_layer_forward.cuh");
    const std::string mesh  = read_file_text("src/engine/06_cluster_mesh.cuh");
    CHECK(layer.find("ds41::wide_decode::wide_mhc_max_m_limit(") != std::string::npos);
    CHECK(layer.find("ds41::pdl_epilogue::fused_epilogue_enabled_for_m_wide(M, wide_mhc_max_m)") != std::string::npos);
    CHECK(layer.find("ds41::pdl_epilogue::fused_epilogue_enabled_for_m(M)") == std::string::npos);
    // All 3 can_defer_mhc_behind_ar call sites in 27_layer_forward.cuh must pass wide_mhc_max_m.
    size_t pos = 0u;
    int wide_override_hits = 0;
    while ((pos = layer.find("wide_mhc_max_m,", pos)) != std::string::npos) {
        ++wide_override_hits;
        pos += 15u;
    }
    CHECK(wide_override_hits >= 3);
    CHECK(mesh.find("fused_epilogue_enabled_for_m_wide(M, fused_wide_cap)") != std::string::npos);
    CHECK(mesh.find("fused_epilogue_enabled_for_m_wide(M, ds41::pdl_epilogue::kFusedEpilogueWideMaxM)") != std::string::npos);

    // M_FIRST=true wide sharded target Qb (M=65..128) wiring & graph key pins.
    const std::string attn = read_file_text("src/runtime/25_attention.cuh");
    const std::string fused = read_file_text("include/ds41_decode_fused.cuh");
    const std::string step12 = read_file_text("src/engine/12_step_tp4.cuh");
    const size_t qb_p1 = attn.find("const bool qb_m_first = ds41::runtime::use_sharded_qb_m_first(");
    CHECK(qb_p1 != std::string::npos && attn.find("const bool qb_m_first = ds41::runtime::use_sharded_qb_m_first(", qb_p1 + 1u) == std::string::npos);
    CHECK(fwd.find("gkey_base.qb_m_first =") != std::string::npos);
    CHECK(fused.find("rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 2, 8, 2, 1, kHeadDim, false, 64, DenseLoad::P12, true>") != std::string::npos);
    CHECK(step12.find("mhc_shard_m9_active()") != std::string::npos);
}

static void test_sharded_qb_m_first_bijection_and_graph_key() {
    // 1. Exhaustive predicate check across M=1..512, N, K, sp_active, force_prefill, qtail_heads.
    for (int M = 1; M <= 512; ++M) {
        const bool expected = (M > 64 && M <= 128);
        CHECK(ds41::runtime::use_sharded_qb_m_first(M, 8192, 1280, false, false, 0) == expected);
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 8192, 1280, true,  false, 0));
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 8192, 1280, false, true,  0));
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 8192, 1280, false, false, 2));
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 16384, 1280, false, false, 0)); // TP2
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 32768, 1280, false, false, 0)); // TP1
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 11264, 1280, false, false, 0)); // TP3
        CHECK(!ds41::runtime::use_sharded_qb_m_first(M, 8192, 5120, false, false, 0));
    }

    // 2. Exact CTA-to-output bijection proof for M=65..128 (M_TILE=64, N_TILE=16, N=8192 -> 512 col tiles).
    for (int M : {65, 80, 96, 127, 128}) {
        const int my = (M + 63) / 64;
        const int n_tiles = 8192 / 16;
        CHECK(my == 2 && n_tiles == 512);
        std::vector<int> seen_col_first(static_cast<size_t>(my * n_tiles), 0);
        std::vector<int> seen_m_first(static_cast<size_t>(my * n_tiles), 0);
        // Column-first: grid = (n_tiles, my, 1), bm = by, bn = bx
        for (int by = 0; by < my; ++by) {
            for (int bx = 0; bx < n_tiles; ++bx) {
                const int bm = by, bn = bx;
                const int m_valid = std::min(64, std::max(0, M - bm * 64));
                seen_col_first[static_cast<size_t>(bm * n_tiles + bn)] = m_valid;
            }
        }
        // Row-first (M_FIRST=true): grid = (my, n_tiles, 1), bm = bx, bn = by
        for (int by = 0; by < n_tiles; ++by) {
            for (int bx = 0; bx < my; ++bx) {
                const int bm = bx, bn = by;
                const int m_valid = std::min(64, std::max(0, M - bm * 64));
                seen_m_first[static_cast<size_t>(bm * n_tiles + bn)] = m_valid;
            }
        }
        CHECK(seen_col_first == seen_m_first);
        int row_sum = 0;
        for (int bm = 0; bm < my; ++bm) row_sum += seen_m_first[static_cast<size_t>(bm * n_tiles)];
        CHECK(row_sum == M);
    }

    // 3. DecodeGraphKey::qb_m_first equality, hash separation (bit 58), and segment normalization.
    ds41::runtime::DecodeGraphKey k0{};
    k0.M = 96;
    k0.do_head = 1u;
    k0.qb_m_first = 0u;
    ds41::runtime::DecodeGraphKey k1 = k0;
    k1.qb_m_first = 1u;
    CHECK(!(k0 == k1));
    CHECK(ds41::runtime::DecodeGraphKeyHash{}(k0) != ds41::runtime::DecodeGraphKeyHash{}(k1));
    for (uint8_t seg : {ds41::runtime::kDecodeGraphSegmentFull, ds41::runtime::kDecodeGraphSegmentA,
                        ds41::runtime::kDecodeGraphSegmentB, ds41::runtime::kDecodeGraphSegmentC}) {
        const auto s0 = ds41::runtime::make_decode_graph_segment_key(k0, seg, 0x03u);
        const auto s1 = ds41::runtime::make_decode_graph_segment_key(k1, seg, 0x03u);
        CHECK(s0.qb_m_first == 0u && s1.qb_m_first == 1u);
        CHECK(!(s0 == s1));
        CHECK(ds41::runtime::DecodeGraphKeyHash{}(s0) != ds41::runtime::DecodeGraphKeyHash{}(s1));
    }
}

int main() {
    test_slab_layouts_and_dma_lengths();
    test_eligibility_matrix();
    test_sorted_runs_validator_and_builder_parity();
    test_grouped_csa2_512_and_idx_split_unchanged();
    test_graph_key_and_abc_normalization();
    test_bounded_24_entry_large_cache_partition();
    test_startup_agreement_folding();
    test_source_wiring_pins();
    test_sharded_qb_m_first_bijection_and_graph_key();
    std::printf("test_active128_graph_host: PASS (%d checks)\n", g_checks);
    return 0;
}
