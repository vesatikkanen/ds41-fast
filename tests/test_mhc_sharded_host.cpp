// tests/test_mhc_sharded_host.cpp — Host tests for DS41_MHC_SHARDED (attention-only
// 3-group quarter-sharded mHC, 288 B/row/rank, default ON) and DS41_GRAPH_NODE_PRIO
// (default ON with mid-priority main stream and stock greatest-priority side streams).
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

void test_partition_and_alignment() {
    namespace sh = ds41::mhc_sharded;
    int seen[sh::kSplits] = {};
    for (int r = 0; r < ds41::kWorldSize; ++r) {
        int rank_total = 0;
        for (int g = 0; g < sh::kGroupsPerRank; ++g) {
            const int lbeg = sh::rank_group_local_begin(r, g);
            const int lcnt = sh::rank_group_split_count(r, g);
            CHECK(lcnt == 2 || lcnt == 4, "group split count is 2 or 4");
            rank_total += lcnt;
            for (int p = 0; p < lcnt; ++p) {
                const int lsk = lbeg + p;
                CHECK(sh::rank_group_for_local_split(r, lsk) == g, "group mapping inverse matches");
                const int gsk = sh::rank_split_begin(r) + lsk;
                CHECK(gsk >= 0 && gsk < sh::kSplits, "global split in range");
                ++seen[gsk];
            }
        }
        CHECK(rank_total == sh::kSplitsPerRank, "every rank owns exactly 10 splits (zero skew)");
    }
    for (int s = 0; s < sh::kSplits; ++s) {
        CHECK(seen[s] == 1, "each split owned by exactly one rank");
    }
    for (int m = 1; m <= sh::kMaxRowsTp4; ++m) {
        const size_t row_bytes = static_cast<size_t>(m) * sh::kPayloadBytesPerRow;
        CHECK((row_bytes & 31u) == 0u, "per-rank payload bytes 32B aligned for every M=1..16");
        const size_t qkv_off = static_cast<size_t>(m) * static_cast<size_t>(ds41::kQLoraRank / 4 + ds41::kHeadDim / 4) * sizeof(uint16_t);
        CHECK((qkv_off & 31u) == 0u, "QKV payload byte offset 32B aligned for every M=1..16");
    }
    // Exact M=9 and M=16 wire payload budgets on W=4:
    //   M=9:  9  * (448 + 144) u16 = 5,328 u16 = 10,656 B/rank.
    //   M=16: 16 * (448 + 144) u16 = 9,472 u16 = 18,944 B/rank.
    const size_t m9_qkv_elems = 9u * static_cast<size_t>(ds41::kQLoraRank / 4 + ds41::kHeadDim / 4);
    const size_t m9_slot_elems = sh::shard_slot_elems(ds41::kWorldSize, 9, m9_qkv_elems);
    CHECK(m9_qkv_elems * sizeof(uint16_t) == 8064u, "M=9 QKV payload is 8,064 B/rank");
    CHECK(9u * sh::kPayloadBytesPerRow == 2592u, "M=9 mHC payload is 2,592 B/rank");
    CHECK(m9_slot_elems == 5328u && m9_slot_elems * sizeof(uint16_t) == 10656u,
          "M=9 total QKV+mHC wire slot is 10,656 B/rank");
    const size_t m16_qkv_elems = 16u * static_cast<size_t>(ds41::kQLoraRank / 4 + ds41::kHeadDim / 4);
    const size_t m16_slot_elems = sh::shard_slot_elems(ds41::kWorldSize, 16, m16_qkv_elems);
    CHECK(m16_qkv_elems * sizeof(uint16_t) == 14336u, "M=16 QKV payload is 14,336 B/rank");
    CHECK(16u * sh::kPayloadBytesPerRow == 4608u, "M=16 mHC payload is 4,608 B/rank");
    CHECK(m16_slot_elems == 9472u && m16_slot_elems * sizeof(uint16_t) == 18944u,
          "M=16 total QKV+mHC wire slot is 18,944 B/rank");
    // Scratch capacity check: M=16 sharded uses 16*24*10 floats (15,360 B) << d_mhc_split_scratch_ (480 KiB).
    CHECK(static_cast<size_t>(sh::kMaxRowsTp4) * sh::kCols * sh::kSplitsPerRank <=
              ds41::mhc_behind_ar::kMhcSplitScratchElems,
          "M=16 sharded staging fits well within kMhcSplitScratchElems");
    // Local stage & wire payload indexing for rows 8..15 never collide with rows 0..7.
    for (int r = 8; r < sh::kMaxRowsTp4; ++r) {
        CHECK(sh::local_stage_index(r, 0, 0) == static_cast<size_t>(r) * sh::kCols * sh::kSplitsPerRank,
              "M=9..16 row local_stage_index starts immediately after previous row");
        CHECK(sh::payload_index(r, 0, 0) == static_cast<size_t>(r) * sh::kGroupsPerRank * sh::kCols,
              "M=9..16 row payload_index starts immediately after previous row");
    }
}

void test_bit_exact_reduction() {
    namespace sh = ds41::mhc_sharded;
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::uniform_int_distribution<int> exp_dist(-12, 12);

    for (int trial = 0; trial < 1000; ++trial) {
        float s[sh::kSplits];
        for (int i = 0; i < sh::kSplits; ++i) {
            if (trial == 0) {
                s[i] = (i & 1) ? -0.0f : 0.0f;
            } else if (trial == 1) {
                s[i] = std::ldexp(dist(rng), exp_dist(rng));
            } else {
                s[i] = dist(rng) * std::ldexp(1.0f, (trial % 7 == 0) ? exp_dist(rng) : 0);
            }
        }

        // Reference: dev_mhc_split_sinkhorn_warp16<40, true> exact order.
        float ref = 0.0f;
        for (int k = 0; k < 10; ++k) {
            const float g = (s[4 * k + 0] + s[4 * k + 1]) + (s[4 * k + 2] + s[4 * k + 3]);
            ref += g;
        }

        // Sharded: each rank compresses its 10 splits into 3 slots.
        float r_slots[4][3] = {};
        for (int r = 0; r < 4; ++r) {
            const int base = sh::rank_split_begin(r);
            for (int g = 0; g < 3; ++g) {
                const int lb = sh::rank_group_local_begin(r, g);
                const int lc = sh::rank_group_split_count(r, g);
                const float lo = s[base + lb + 0] + s[base + lb + 1];
                if (lc == 2) {
                    r_slots[r][g] = lo;
                } else {
                    const float hi = s[base + lb + 2] + s[base + lb + 3];
                    r_slots[r][g] = lo + hi;
                }
            }
        }
        const float got = sh::reduce_rank_groups_to_f32(r_slots[0], r_slots[1], r_slots[2], r_slots[3]);
        uint32_t u_ref = 0u, u_got = 0u;
        std::memcpy(&u_ref, &ref, sizeof(u_ref));
        std::memcpy(&u_got, &got, sizeof(u_got));
        CHECK(u_ref == u_got, "3-group quarter reduction is 0-ULP bit-identical to split40");
    }

    // 16-row full staging + 3-group wire payload roundtrip (rows 0..15, all 24 cols):
    // proves rows 8..15 (second MMA half-tile row1 = row0 + 8) preserve exact pair-sum order
    // across rank boundaries (8/9+10/11 and 28/29+30/31) with zero overlap against rows 0..7.
    constexpr int M16 = sh::kMaxRowsTp4;
    std::vector<float> all_splits(static_cast<size_t>(M16) * sh::kCols * sh::kSplits, 0.0f);
    for (int row = 0; row < M16; ++row) {
        for (int col = 0; col < sh::kCols; ++col) {
            for (int sk = 0; sk < sh::kSplits; ++sk) {
                all_splits[(static_cast<size_t>(row) * sh::kCols + col) * sh::kSplits + sk] =
                    dist(rng) * std::ldexp(1.0f, ((row + col + sk) % 5 == 0) ? exp_dist(rng) : 0);
            }
        }
    }
    std::vector<float> rank_stage[4];
    std::vector<float> rank_wire[4];
    for (int r = 0; r < 4; ++r) {
        rank_stage[r].assign(static_cast<size_t>(M16) * sh::kCols * sh::kSplitsPerRank, 0.0f);
        rank_wire[r].assign(static_cast<size_t>(M16) * sh::kPayloadFloatsPerRow, 0.0f);
        const int base = sh::rank_split_begin(r);
        for (int row = 0; row < M16; ++row) {
            for (int col = 0; col < sh::kCols; ++col) {
                for (int lsk = 0; lsk < sh::kSplitsPerRank; ++lsk) {
                    rank_stage[r][sh::local_stage_index(row, col, lsk)] =
                        all_splits[(static_cast<size_t>(row) * sh::kCols + col) * sh::kSplits + base + lsk];
                }
            }
        }
        for (int row = 0; row < M16; ++row) {
            for (int g = 0; g < sh::kGroupsPerRank; ++g) {
                const int lb = sh::rank_group_local_begin(r, g);
                const int lc = sh::rank_group_split_count(r, g);
                for (int col = 0; col < sh::kCols; ++col) {
                    const float* p = rank_stage[r].data() + sh::local_stage_index(row, col, lb);
                    const float lo = p[0] + p[1];
                    rank_wire[r][sh::payload_index(row, g, col)] = (lc == 2) ? lo : (lo + (p[2] + p[3]));
                }
            }
        }
    }
    for (int row = 0; row < M16; ++row) {
        for (int col = 0; col < sh::kCols; ++col) {
            float ref = 0.0f;
            const float* sp = all_splits.data() + (static_cast<size_t>(row) * sh::kCols + col) * sh::kSplits;
            for (int k = 0; k < 10; ++k) {
                ref += (sp[4 * k + 0] + sp[4 * k + 1]) + (sp[4 * k + 2] + sp[4 * k + 3]);
            }
            float r_slots[4][3];
            for (int r = 0; r < 4; ++r) {
                for (int g = 0; g < 3; ++g) {
                    r_slots[r][g] = rank_wire[r][sh::payload_index(row, g, col)];
                }
            }
            const float got = sh::reduce_rank_groups_to_f32(r_slots[0], r_slots[1], r_slots[2], r_slots[3]);
            uint32_t u_ref = 0u, u_got = 0u;
            std::memcpy(&u_ref, &ref, sizeof(u_ref));
            std::memcpy(&u_got, &got, sizeof(u_got));
            CHECK(u_ref == u_got, "M=16 full 16x24 staged 3-group reduction is 0-ULP bit-identical to split40");
        }
    }
}

void test_env_parsers_and_priorities() {
    namespace mbar = ds41::mhc_behind_ar;
    namespace sh   = ds41::mhc_sharded;

    // DS41_GRAPH_NODE_PRIO parser (default OFF = 0 since v0.11.0, 1 opt-in, malformed = off + warning)
    CHECK(!mbar::parse_graph_node_prio(nullptr), "graph prio unset -> off");
    CHECK(!mbar::parse_graph_node_prio(""), "graph prio empty -> off");
    CHECK(mbar::parse_graph_node_prio("1"), "graph prio 1 -> on");
    CHECK(!mbar::parse_graph_node_prio("0"), "graph prio 0 -> off");
    CHECK(!mbar::parse_graph_node_prio("2"), "graph prio 2 -> off");
    CHECK(!mbar::parse_graph_node_prio("1 "), "graph prio '1 ' -> off");
    CHECK(!mbar::parse_graph_node_prio("on"), "graph prio 'on' -> off");
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1"}) {
        CHECK(mbar::graph_node_prio_value_recognised(v), "graph prio recognised value");
    }
    for (const char* v : {"2", "1 ", "on", "-1"}) {
        CHECK(!mbar::graph_node_prio_value_recognised(v), "graph prio unrecognised value warns");
    }

    // Stream priority resolution on GB10 (least=0, greatest=-5):
    // stock high side streams (s_mhc_ and s_aux_ both greatest=-5), mid main (-2) when node_prio=1.
    {
        const auto p_off = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/false, /*mhc_low=*/false);
        CHECK(p_off.main_prio == 0 && p_off.mhc_prio == -5 && p_off.aux_prio == -5,
              "node_prio=0 keeps main=0, side/aux=-5");

        const auto p_rc = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/true, /*mhc_low=*/false);
        CHECK(p_rc.main_prio == -2 && p_rc.mhc_prio == -5 && p_rc.aux_prio == -5,
              "RC config: node_prio=1 sets main=-2 strictly between -5 and 0, s_mhc_ and s_aux_ stay -5");
        CHECK(p_rc.mhc_prio < p_rc.main_prio && p_rc.aux_prio < p_rc.main_prio && p_rc.main_prio < 0,
              "high side/aux < mid main < least");

        const auto p_diag = mbar::resolve_stream_priorities(0, -5, /*node_prio=*/true, /*mhc_low=*/true);
        CHECK(p_diag.main_prio == -2 && p_diag.mhc_prio == 0 && p_diag.aux_prio == -5,
              "DS41_MHC_SIDE_STREAM_PRIO=low diagnostic lowers s_mhc_ while s_aux_ stays greatest");

        const auto p_flat = mbar::resolve_stream_priorities(0, 0, /*node_prio=*/true, /*mhc_low=*/true);
        CHECK(p_flat.main_prio == 0 && p_flat.mhc_prio == 0 && p_flat.aux_prio == 0,
              "flat priority range resolves to 0");
    }

    // DS41_MHC_SHARDED parser (default ON = 1 attention-only, 0 rollback, malformed = off + warning)
    CHECK(sh::parse_mhc_sharded(nullptr), "sharded unset -> on (attention-only)");
    CHECK(sh::parse_mhc_sharded(""), "sharded empty -> on (attention-only)");
    CHECK(sh::parse_mhc_sharded("1"), "sharded 1 -> on (attention-only)");
    CHECK(!sh::parse_mhc_sharded("0"), "sharded 0 -> off rollback");
    CHECK(!sh::parse_mhc_sharded("2"), "sharded 2 -> off (legacy mode removed)");
    CHECK(!sh::parse_mhc_sharded("3"), "sharded 3 -> off (FFN mode removed)");
    CHECK(!sh::parse_mhc_sharded("4"), "sharded 4 -> off");
    CHECK(!sh::parse_mhc_sharded("1 "), "sharded '1 ' -> off");
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1"}) {
        CHECK(sh::mhc_sharded_value_recognised(v), "sharded recognised value");
    }
    for (const char* v : {"2", "3", "4", "1 ", "on"}) {
        CHECK(!sh::mhc_sharded_value_recognised(v), "sharded unrecognised value warns");
    }

    // DS41_MHC_SHARDED_M9 parser (default ON = 1 for M <= 16 on W==4, OFF on W<4; "0" rollback to M <= 8, malformed = off + warning)
    CHECK(sh::parse_mhc_sharded_m9(nullptr), "sharded_m9 unset -> on (M <= 16)");
    CHECK(!sh::parse_mhc_sharded_m9(nullptr, false), "sharded_m9 unset (default off) -> off");
    CHECK(sh::parse_mhc_sharded_m9(""), "sharded_m9 empty -> on (M <= 16)");
    CHECK(!sh::parse_mhc_sharded_m9("", false), "sharded_m9 empty (default off) -> off");
    CHECK(!sh::parse_mhc_sharded_m9("0"), "sharded_m9 0 -> off rollback (M <= 8)");
    CHECK(sh::parse_mhc_sharded_m9("1"), "sharded_m9 1 -> on");
    CHECK(!sh::parse_mhc_sharded_m9("2"), "sharded_m9 2 -> off");
    CHECK(!sh::parse_mhc_sharded_m9("1 "), "sharded_m9 '1 ' -> off");
    CHECK(!sh::parse_mhc_sharded_m9("true"), "sharded_m9 'true' -> off");
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "1"}) {
        CHECK(sh::mhc_sharded_m9_value_recognised(v), "sharded_m9 recognised value");
    }
    for (const char* v : {"2", "1 ", "on", "-1"}) {
        CHECK(!sh::mhc_sharded_m9_value_recognised(v), "sharded_m9 unrecognised value warns");
    }
}

void test_policy_and_digest() {
    namespace sh = ds41::mhc_sharded;
    sh::ShardPolicyInput ok{};
    ok.enabled      = true;
    ok.binv         = true;
    ok.deferred     = true;
    ok.onthefly_f32 = true;
    ok.p41a_terms   = false;
    ok.paired       = true;
    ok.rows         = 2;
    ok.hidden       = ds41::kHiddenSize;
    ok.world        = ds41::kWorldSize;
    ok.transport_ok = true;
    for (int m = 1; m <= sh::kMaxRows; ++m) {
        sh::ShardPolicyInput c = ok;
        c.rows = m;
        CHECK(sh::can_shard(c), "valid decode config eligible for every M=1..8");
    }

    auto reject = [&](auto mut, const char* msg) {
        sh::ShardPolicyInput c = ok;
        mut(c);
        CHECK(!sh::can_shard(c), msg);
    };
    reject([](auto& c) { c.enabled = false; }, "disabled rejected");
    reject([](auto& c) { c.binv = false; }, "non-binv rejected");
    reject([](auto& c) { c.deferred = false; }, "non-deferred rejected");
    reject([](auto& c) { c.onthefly_f32 = false; }, "pre-split rejected");
    reject([](auto& c) { c.p41a_terms = true; }, "p41a_terms rejected");
    reject([](auto& c) { c.paired = false; }, "unpaired rejected");
    reject([](auto& c) { c.rows = 0; }, "M=0 rejected");
    reject([](auto& c) { c.rows = 9; }, "M=9 rejected when m9_enabled=false");
    reject([](auto& c) { c.rows = 17; c.m9_enabled = true; }, "M=17 rejected even with m9_enabled");
    reject([](auto& c) { c.rows = 17; c.m9_enabled = true; c.world = 2; }, "M=17 rejected on W=2");
    reject([](auto& c) { c.rows = 9; c.m9_enabled = false; c.world = 2; }, "M=9 rejected on W=2 when m9_enabled=false");
    reject([](auto& c) { c.rows = 9; c.m9_enabled = true; c.world = 3; c.rank2_balance = true; }, "M=9 rejected on W=3");
    reject([](auto& c) { c.rows = 9; c.m9_enabled = true; c.enabled = false; }, "M=9 rejected when DS41_MHC_SHARDED=0");
    for (int w : {2, 4}) {
        sh::ShardPolicyInput m16_ok = ok;
        m16_ok.world = w;
        m16_ok.m9_enabled = true;
        for (int m = 1; m <= sh::kMaxRowsTp4; ++m) {
            m16_ok.rows = m;
            CHECK(sh::can_shard(m16_ok), "M=1..16 all eligible on W=2 and W=4 with m9_enabled=true");
        }
    }
    reject([](auto& c) { c.hidden = 4096; }, "H!=5120 rejected");
    reject([](auto& c) { c.world = 1; }, "W!=4 rejected");
    reject([](auto& c) { c.transport_ok = false; }, "no transport rejected");

    // Startup agreement digest
    const uint64_t base = 0x123456789abcdef0ULL;
    const sh::ShardAgreement a_off{false, true, true, false, true, true, false};
    const sh::ShardAgreement a_off_m9{false, true, true, false, true, true, true};
    const sh::ShardAgreement a_on{true, true, true, false, true, true, false};
    const sh::ShardAgreement a_on_m9{true, true, true, false, true, true, true};
    const sh::ShardAgreement a_no_otf{true, false, true, false, true, true, false};
    const sh::ShardAgreement a_unp{true, true, false, false, true, true, false};
    const sh::ShardAgreement a_p41{true, true, true, true, true, true, false};
    const sh::ShardAgreement a_no_fused{true, true, true, false, false, true, false};
    const sh::ShardAgreement a_no_tc{true, true, true, false, true, false, false};
    const uint64_t d_off      = sh::fold_startup_agreement(base, a_off);
    const uint64_t d_off_m9   = sh::fold_startup_agreement(base, a_off_m9);
    const uint64_t d_on       = sh::fold_startup_agreement(base, a_on);
    const uint64_t d_on_m9    = sh::fold_startup_agreement(base, a_on_m9);
    const uint64_t d_no_otf   = sh::fold_startup_agreement(base, a_no_otf);
    const uint64_t d_unp      = sh::fold_startup_agreement(base, a_unp);
    const uint64_t d_p41      = sh::fold_startup_agreement(base, a_p41);
    const uint64_t d_no_fused = sh::fold_startup_agreement(base, a_no_fused);
    const uint64_t d_no_tc    = sh::fold_startup_agreement(base, a_no_tc);
    CHECK(d_off == base && d_off_m9 == base, "off leaves startup digest unchanged even with m9_enabled");
    CHECK(d_on != base, "enabled sharded attention alters digest");
    CHECK(d_on_m9 != d_on && d_on_m9 != base, "m9_enabled=true produces distinct startup digest");
    CHECK(d_on != d_no_otf && d_on != d_unp && d_on != d_p41 &&
          d_on != d_no_fused && d_on != d_no_tc,
          "every wire-eligibility flag alters startup agreement digest");

    // Distinct from legacy RC6 M9 tag {'M', '9', 1u} so M<=16 and M<=9 ranks cannot mix on the wire.
    {
        uint64_t legacy_m9 = d_on;
        for (uint8_t b : {uint8_t('M'), uint8_t('9'), uint8_t(1u)}) {
            legacy_m9 ^= static_cast<uint64_t>(b);
            legacy_m9 *= 1099511628211ULL;
        }
        CHECK(d_on_m9 != legacy_m9, "M<=16 startup digest is strictly distinct from legacy RC6 M<=9 tag");
    }

    // Env agreement: default ON (with m9 ON on W=4 -> M<=16, OFF on W<4), obeys DS41_MHC_SHARDED=0,
    // DS41_MHC_BEHIND_AR=0, and DS41_MHC_SHARDED_M9=0 rollback.
    ::unsetenv("DS41_MHC_SHARDED");
    ::unsetenv("DS41_MHC_SHARDED_M9");
    ::unsetenv("DS41_MHC_BEHIND_AR");
    ::unsetenv("DS41_MHC_ONTHEFLY_FP32");
    ::unsetenv("DS41_C1_MHC_PAIRED");
    ::unsetenv("DS41_DECODE_FUSED");
    ::unsetenv("DS41_TC_DECODE_GEMV");
    CHECK(sh::env_mhc_sharded(), "DS41_MHC_SHARDED defaults ON");
    CHECK(sh::env_mhc_sharded_m9(4) && sh::env_mhc_sharded_m9(2), "DS41_MHC_SHARDED_M9 defaults ON on W=2 and W=4");
    CHECK(!sh::env_mhc_sharded_m9(3) && !sh::env_mhc_sharded_m9(1),
          "DS41_MHC_SHARDED_M9 defaults OFF on W=1 and W=3");
    CHECK(sh::env_shard_agreement(4).enabled && sh::env_shard_agreement(4).m9_enabled,
          "default env_shard_agreement(4) has enabled=true, m9_enabled=true (M<=16)");
    CHECK(sh::env_shard_agreement(2).enabled && sh::env_shard_agreement(2).m9_enabled,
          "default env_shard_agreement(2) has enabled=true, m9_enabled=true (M<=16)");
    CHECK(sh::env_shard_agreement(3).enabled && !sh::env_shard_agreement(3).m9_enabled,
          "default env_shard_agreement(3) has m9_enabled=false (M<=8)");

    ::setenv("DS41_MHC_SHARDED_M9", "0", 1);
    CHECK(sh::env_shard_agreement(4).enabled && !sh::env_shard_agreement(4).m9_enabled,
          "DS41_MHC_SHARDED_M9=0 rolls back m9_enabled in agreement to M<=8 on W=4");
    CHECK(sh::env_shard_agreement(2).enabled && !sh::env_shard_agreement(2).m9_enabled,
          "DS41_MHC_SHARDED_M9=0 rolls back m9_enabled in agreement to M<=8 on W=2");
    ::unsetenv("DS41_MHC_SHARDED_M9");
    ::setenv("DS41_MHC_SHARDED", "0", 1);
    CHECK(!sh::env_shard_agreement(4).enabled && !sh::env_shard_agreement(4).m9_enabled,
          "DS41_MHC_SHARDED=0 disables both enabled and m9_enabled in agreement");
    ::setenv("DS41_MHC_SHARDED", "1", 1);
    ::setenv("DS41_MHC_BEHIND_AR", "0", 1);
    CHECK(!sh::env_shard_agreement().enabled, "BEHIND_AR=0 disables sharded agreement");
    ::setenv("DS41_MHC_BEHIND_AR", "1", 1);
    ::setenv("DS41_MHC_ONTHEFLY_FP32", "0", 1);
    ::setenv("DS41_C1_MHC_PAIRED", "0", 1);
    ::setenv("DS41_DECODE_FUSED", "0", 1);
    ::setenv("DS41_TC_DECODE_GEMV", "0", 1);
    {
        const auto env_a = sh::env_shard_agreement();
        CHECK(env_a.enabled &&
              !env_a.onthefly_f32 && !env_a.paired &&
              !env_a.decode_fused && !env_a.tc_decode_gemv,
              "env_shard_agreement reflects all wire-eligibility env flags");
        CHECK(!sh::env_c1_mhc_paired(), "env_c1_mhc_paired parses 0 -> false");
    }
    ::unsetenv("DS41_MHC_SHARDED");
    ::unsetenv("DS41_MHC_BEHIND_AR");
    ::unsetenv("DS41_MHC_ONTHEFLY_FP32");
    ::unsetenv("DS41_C1_MHC_PAIRED");
    ::unsetenv("DS41_DECODE_FUSED");
    ::unsetenv("DS41_TC_DECODE_GEMV");
    CHECK(sh::env_c1_mhc_paired(), "env_c1_mhc_paired unset -> true");
}

void test_attn_sharded_task_protocol() {
    namespace mbar = ds41::mhc_behind_ar;
    enum Stream { kMain = 0, kSide = 1 };
    std::vector<std::string> log;
    mbar::SideStreamOps<Stream> ops{};
    ops.side = kSide;
    ops.fork = [&](Stream m, Stream s) { log.push_back("fork:" + std::to_string(m) + "->" + std::to_string(s)); return true; };
    ops.record_join = [&](Stream s) { log.push_back("rec_join:" + std::to_string(s)); return true; };
    ops.wait_join = [&](Stream c) { log.push_back("wait_join:" + std::to_string(c)); return true; };

    // 1. Sharded attention path: TX overlaps QKV -> TX join -> QKV AG wait ->
    //    RX+Sinkhorn forks onto s_mhc_ -> AR window joins -> ensure_ran is no-op.
    {
        log.clear();
        mbar::DeferredMhcTask<Stream> attn{};
        bool taken = false;
        int rx_runs = 0, full_runs = 0;
        attn.arm_side([&](Stream s) {
            if (!taken) {
                ++full_runs;
                log.push_back("attn_full:" + std::to_string(s));
            } else {
                ++rx_runs;
                log.push_back("attn_rx_sinkhorn:" + std::to_string(s));
            }
        }, ops);
        taken = true;
        log.push_back("qkv_dmr_86cta_tx");
        log.push_back("qkv_ag_wait");
        CHECK(attn.fork_now(kMain), "attention RX fork succeeds");
        log.push_back("q_norms_wqb_core_wo");
        auto cb = attn.make_callback();
        CHECK(static_cast<bool>(cb), "AR window gets join callback");
        CHECK(cb(kMain), "AR window join callback succeeds");
        CHECK(attn.ensure_ran(kMain), "post-AR ensure_ran is idempotent true");
        CHECK(rx_runs == 1 && full_runs == 0, "sharded RX runs once, unsharded full does not run");
        CHECK(log.size() == 7 && log[0] == "qkv_dmr_86cta_tx" && log[1] == "qkv_ag_wait" &&
              log[2] == "fork:0->1" && log[3] == "attn_rx_sinkhorn:1" && log[4] == "rec_join:1" &&
              log[5] == "q_norms_wqb_core_wo" && log[6] == "wait_join:0",
              "attention sharded timeline forks RX right after AG wait and joins in AR window");
    }

    // 2. Fallback path: Direct-MR QKV not taken -> runs full unsharded projection at core fork.
    {
        log.clear();
        mbar::DeferredMhcTask<Stream> attn{};
        bool taken = false;
        int rx_runs = 0, full_runs = 0;
        attn.arm_side([&](Stream s) {
            if (!taken) {
                ++full_runs;
                log.push_back("attn_full:" + std::to_string(s));
            } else {
                ++rx_runs;
                log.push_back("attn_rx_sinkhorn:" + std::to_string(s));
            }
        }, ops);
        CHECK(attn.fork_now(kMain), "fallback core fork succeeds");
        attn.ensure_ran(kMain);
        CHECK(full_runs == 1 && rx_runs == 0, "fallback runs unsharded full projection exactly once");
    }

    // 3. Error path: early return after RX fork still joins forked stream via join_if_forked.
    {
        log.clear();
        mbar::DeferredMhcTask<Stream> attn{};
        attn.arm_side([&](Stream s) { log.push_back("attn_rx:" + std::to_string(s)); }, ops);
        CHECK(attn.fork_now(kMain), "RX fork succeeds");
        CHECK(attn.join_if_forked(kMain), "guard join succeeds");
        CHECK(attn.has_run() && log.back() == "wait_join:0", "guard joins forked RX task on error return");
    }

    // 4. Fault injection: fork dependency failure suppresses RX launch and does not mark consumed.
    {
        log.clear();
        mbar::SideStreamOps<Stream> fail_fork = ops;
        fail_fork.fork = [&](Stream, Stream) { log.push_back("fork_fail"); return false; };
        mbar::DeferredMhcTask<Stream> attn{};
        int rx_runs = 0;
        attn.arm_side([&](Stream) { ++rx_runs; log.push_back("rx_should_not_run"); }, fail_fork);
        CHECK(!attn.fork_now(kMain), "failed fork dependency returns false immediately");
        CHECK(rx_runs == 0, "RX kernel launch is suppressed when fork dependency fails");
        CHECK(!attn.is_forked() && !attn.has_run() && attn.has_failed(),
              "failed fork leaves task unforked, unconsumed, and marked failed");
        CHECK(!attn.ensure_ran(kMain) && rx_runs == 0 && !attn.has_run(),
              "ensure_ran after failed fork returns false without inline launch or marking consumed");
        CHECK(!attn.join_if_forked(kMain), "join_if_forked after failed fork reports failure without waiting");
        CHECK(log.size() == 1 && log[0] == "fork_fail", "no record_join or wait_join issued after fork failure");
    }

    // 5. Fault injection: wait_join failure aborts fused AR epilogue immediately and does NOT mark consumed.
    {
        log.clear();
        bool allow_wait = false;
        mbar::SideStreamOps<Stream> flaky_join = ops;
        flaky_join.wait_join = [&](Stream c) {
            if (!allow_wait) {
                log.push_back("wait_join_fail:" + std::to_string(c));
                return false;
            }
            log.push_back("wait_join_ok:" + std::to_string(c));
            return true;
        };
        mbar::DeferredMhcTask<Stream> attn{};
        int rx_runs = 0;
        attn.arm_side([&](Stream s) { ++rx_runs; log.push_back("attn_rx:" + std::to_string(s)); }, flaky_join);
        CHECK(attn.fork_now(kMain) && rx_runs == 1, "fork + RX + record_join succeed");

        // Simulated AR window: callback returns false -> fused epilogue MUST NOT launch!
        auto cb = attn.make_callback();
        bool epilogue_launched = false;
        if (cb && cb(kMain)) {
            epilogue_launched = true;
        }
        CHECK(!epilogue_launched, "fused AR epilogue suppressed immediately on failed join");
        CHECK(!attn.has_run() && attn.run_count() == 0 && attn.is_forked() && attn.has_failed(),
              "failed join is NOT marked consumed and preserves pending fork");
        CHECK(!attn.ensure_ran(kMain) && !attn.has_run(), "repeated failed join still not marked consumed");

        // Once cleanup join succeeds, the side stream is joined while failed_ remains sticky.
        allow_wait = true;
        CHECK(!attn.join_if_forked(kMain), "cleanup join keeps failed_ sticky while establishing join");
        CHECK(attn.has_run() && attn.run_count() == 1 && log.back() == "wait_join_ok:0",
              "cleanup join establishes dependency on retry");
    }

    // 6. Fault injection: record_join failure preserves pending cleanup join until re-established.
    {
        log.clear();
        bool allow_rec = false;
        mbar::SideStreamOps<Stream> flaky_rec = ops;
        flaky_rec.record_join = [&](Stream s) {
            if (!allow_rec) {
                log.push_back("rec_join_fail:" + std::to_string(s));
                return false;
            }
            log.push_back("rec_join_ok:" + std::to_string(s));
            return true;
        };
        mbar::DeferredMhcTask<Stream> attn{};
        int rx_runs = 0;
        attn.arm_side([&](Stream s) { ++rx_runs; log.push_back("attn_rx:" + std::to_string(s)); }, flaky_rec);
        CHECK(!attn.fork_now(kMain) && rx_runs == 1 && attn.is_forked() && attn.has_failed(),
              "record_join failure reports false while keeping forked_ true for cleanup");
        // Cleanup fails while record_join still fails (wait_join must not run without a recorded event!)
        CHECK(!attn.join_if_forked(kMain) && !attn.has_run(),
              "cleanup preserves unjoined state if record_join still fails");
        CHECK(log.back() == "rec_join_fail:1", "wait_join not called when record_join failed");
        // Cleanup retries record_join + wait_join once event recording succeeds.
        allow_rec = true;
        CHECK(!attn.join_if_forked(kMain) && attn.has_run() && log.back() == "wait_join:0",
              "cleanup records and joins once record_join succeeds");
    }
}

} // namespace

int main() {
    test_partition_and_alignment();
    test_bit_exact_reduction();
    test_env_parsers_and_priorities();
    test_policy_and_digest();
    test_attn_sharded_task_protocol();
    if (g_fail) return 1;
    std::printf("PASS: test_mhc_sharded_host\n");
    return 0;
}
