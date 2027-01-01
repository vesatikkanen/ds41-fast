#pragma once

// ============================================================================
// ds41_tp_policy.hpp: which features run at which world_size.
//
// DS41_TP_FEATURES is the only table. The runtime gates, the collective hooks, the
// start-up refusals and the three-rank boot log all read it, so the log cannot
// claim something the gates do not do. To port a feature to three ranks, change
// its `runs` column. tests/test_tp3_offsets_host.py rejects new comparisons of the
// world size with a number outside this table.
//
// The table answers "does code for this world size exist". Environment switches,
// buffer sizes and the transport still decide whether the feature is used.
// Four-rank algorithms keep their own `world_size != 4` precondition.
// Host only, no CUDA dependency.
// ============================================================================

#include "ds41_config.h"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_tp_layout.hpp"

#include <string>

namespace ds41::tp {

struct TpCapabilities {
    int world_size     = 1;
    int inter_per_rank = 0; // routed-expert width of the loaded pack. 0: an even split of the 2304 columns
};

// X(field, runs, name in the boot log, no commas). `runs` may use `valid` (W in 1..4), `four` (four ranks),
// `two` (two ranks), `even` (two or four ranks), `eq_shares` (one, two or four ranks), `ring` (two, three or four)
// and `width` (expert columns per rank).
// Three ranks use sharded_mhc only with DS41_TP3_RANK2_BALANCE=1.
#define DS41_TP_FEATURES(X)                                                                                          \
    /* four ranks, three, two, and (where single-rank-capable) one */                                                \
    X(sp_prefill,         ring,                                         "sequence-parallel prefill")                 \
    X(split_prefill,      ring && prefill_moe::has_tile_kernels(width), "ping-pong and paired 32K prefill")          \
    X(sparse_engram,      ring,                                         "sparse Engram exchange")                    \
    X(w1w3_pipe,          prefill_moe::has_tile_kernels(width),         "W1W3 pipe")                                 \
    X(gpu_ring,           ring,                                         "GPU ring collectives and graph capture")    \
    X(direct_mr,          ring,                                         "Direct-MR decode")                          \
    X(fused_mhc_epilogue, ring,                                         "AllReduce fused with the mHC epilogue")     \
    X(mhc_behind_ar,      ring,                                         "mHC projection behind the AllReduce")       \
    X(sharded_mhc,        ring,                                         "sharded attention mHC")                     \
    X(gpu_merge,          ring,                                         "candidate merge on the GPU")                \
    X(lpt_moe,            moe_w2::lpt_width(width),                     "LPT MoE")                                   \
    X(dspark_fast_moe,    moe_w2::dspark_width(width),                  "fast DSpark MoE")                           \
    X(sharded_qkv,        ring,                                         "sharded QKV projection")                    \
    X(sharded_engram,     ring,                                         "sharded Engram projection")                 \
    X(sharded_main_proj,  ring,                                         "sharded DSpark projection")                 \
    X(sharded_indexer,    ring,                                         "sharded CSA2 indexer")                      \
    X(lmhead_g16,         valid,                                        "4-bit LM head")                             \
    X(sampled_tree,       valid,                                        "routing-aware draft trees")                 \
    X(rdma_ctrl,          ring,                                         "RDMA control messages")                     \
    X(l20_ckpt,           valid,                                        "layer 20 checkpoints")                      \
    X(vision_roce_bcast,  ring,                                         "RDMA vision broadcast")                     \
    /* even world sizes (four and two): equal head and group shares */                                               \
    X(even_sp_a2a,        even,                                         "prefill all-to-all with equal shares")      \
    X(c1_t1,              eq_shares,                                    "tree policies of one stream at T=1")        \
    /* four ranks only: the boot log of three/two ranks lists these */                                               \
    X(wormhole,           four,                                         "wormhole waves")                            \
    X(compact_engram,     even,                                         "compact Engram gather in decode")           \
    X(cyclic4_tail,       four,                                         "Cyclic-4 prefill tail")                     \
    X(prefill_indexer,    four,                                         "sharded CSA2 indexer in prefill")           \
    X(cqsp64_gather,      four,                                         "CQSP-64 from packs with sharded attention") \
    X(joint_w2,           four,                                         "one W2 for both halves and CDFP16")         \
    X(vision_tp,          four,                                         "TP4 vision")

struct TpFeaturePolicy {
#define DS41_TP_FIELD(field, runs, name) bool field = false;
    DS41_TP_FEATURES(DS41_TP_FIELD)
#undef DS41_TP_FIELD

    // Topology-level mode switches (outside the TP4 reference boot-log table so W=4 keeps 0 features off).
    bool uses_rdma        = false; // W in {2, 3, 4}
    bool nvme_offload     = false; // W in {1, 2}
    bool lazy_vision      = false; // W in {1, 2}
    bool vision_rank1_owner = false; // W = 2: L5-Rebal Rank-1 primary lazy Vision owner (+1,024 MiB/rank headroom)
    bool one_w2           = false; // W = 2: one W2 pass per prefill layer over all experts (DS41_TP2_PREFILL_ONE_W2)
    bool short_last_chunk = false; // W = 2: DS41_PREFILL_EARLY_W13, DS41_PREFILL_FEW_GUESSES and DS41_PREFILL_SEED_BESIDE
    bool w2_row_table     = false; // W = 2: a reduce of the ring that stores its rows by a table (DS41_PREFILL_W2_GROUP)
    bool w2_groups        = false; // W in {2, 4}: DS41_PREFILL_W2_GROUP default on (two groups on W=2, four parts on paired 32K W=4)
    bool w2_row_parts     = false; // W = 4: the same for the four parts of a pair of chunks, each with an output of its own
    bool default_z2b_mxfp8 = false; // W in {3, 4}
    bool long_core_l2pf   = false; // W in {2, 3, 4}: 12 MB beside the attention core instead of 2 MB (DS41_ATTN_L2PF_MB)
    bool gap_l2pf_no_miss = false; // W = 1: DS41_GAP_L2PF behind the experts skips the layers with a missing expert
    bool roce_td_verbs    = false; // W = 2: thread-domain verbs without DS41_ROCE_TD_VERBS (ds41_roce_td_verbs.hpp)
    bool plan_in_range    = false; // W = 4: DS41_SAMPLED_STREAM_PLAN only at some temperatures, without thinking (TreeCostV2Config)
    bool whole_mhc        = false; // W = 1: a prefill chunk has all rows on this rank for its mHC steps (DS41_PREFILL_MHC_W1)
    bool rotate_idle      = false; // W = 1: a rotated expert is copied while the GPU waits for a later layer (DS41_TP1_ROTATE_IDLE)
    bool read_ahead_tail  = false; // W = 1: the read ahead begins behind the last bytes of a demand read (DS41_OFFLOAD_READ_AHEAD_TAIL)
    bool shared_copy      = false; // W = 1: a shared prefill pass copies cold experts to scratch memory (DS41_PREFILL_SHARED_COPY)
    bool renamed_copies   = false; // off for W in 1..4: SkeletonSamIndex costs more CPU than it brings
    bool prefix_branches  = false; // W in {1, 2, 4}: DS41_PREFIX_BRANCHES, another choice of the cached states that go first
    bool cancel_ends_now  = false; // W in {1, 2, 4}: a cancelled prompt ends in the step that saw it, not in the next one
    bool picture_defaults = false; // W in {2, 4}: images in slices by default, and more rows of new images if the RAM allows it
    bool sharded_mhc_m9   = false; // W in {2, 4}: DS41_MHC_SHARDED_M9 default-on M=9..16 sharded attention mHC
    bool paired_32k_tail_absorb = false; // W = 4: absorb short final prompt tail into chunk 1 of paired 32K
    bool wide_mhc_epilogue = false;      // W = 4: wide ordinary-decode mHC-behind-AR & 1-CTA fused Ring-mHC (M=193..512)
    bool dspark_wide_phys_blk   = false; // W = 4: cost-aware physical DSpark b=2/3 + selective K=5/7 for B > 16
    bool c16_intermediate_buckets = false; // W = 4: C=16 intermediate profiled-budget buckets ({44,52,60,72,88,104,112,120})
    bool default_prefix_split   = false; // W in {3, 4}: DS41_PREFIX_SPLIT defaults on (512+ token shared-prefix splitting)
    bool default_followup_shared = false; // W in {3, 4}: DS41_FOLLOWUP_SHARED defaults on (4,096-row shared follow-up passes)
    bool default_packed_short   = false; // W in {3, 4}: DS41_PACKED_SHORT_PREFILL defaults on (4,096-row packed bursts + burst drain)
    bool packed_short_8k_burst  = false; // W = 4 only: widen default packed-short burst cap from 4,096 to 8,192 rows
    bool prefix_kept_end  = false;       // W in {1, 2, 3, 4}: keep prompt-end SWA window strips (window_0..39) for zero-replay cached TTFT
    bool attn_l2pf_max_m16 = false;      // W = 4: DS41_ATTN_L2PF_MAX_M defaults to 16 (W != 4 keeps 12)
    bool default_rdma_ro   = false;      // W in {2, 3, 4}: DS41_RDMA_RELAXED_ORDERING defaults to 3 (TX + CQE-ordered RX; never slab_mr)
    bool default_greedy_tree_v2 = false; // W in {2, 3, 4}: DS41_GREEDY_TREE_V2 defaults on
    bool default_l20_ckpt  = false;      // W in {1, 2, 3, 4}: DS41_L20_CKPT defaults on (256 MiB graceful on W<=2, 512 MiB on W>=3)
    bool csr_before_shared = false;      // W = 1: read prefill CSR header before joining/launching shared expert
    bool greedy_ingraph_ycont = false;   // W in {1, 2}: T=0 in-graph BC_TILE=2 Y-tree continuation

    // Any projection that reads only this rank's rows and gathers the rest.
    constexpr bool sharded_reads() const noexcept { return sharded_qkv || sharded_engram || sharded_main_proj; }
};

using TpPolicy = TpFeaturePolicy;

constexpr TpFeaturePolicy tp_feature_policy(TpCapabilities c) noexcept {
    [[maybe_unused]] const bool valid     = c.world_size >= 1 && c.world_size <= kMaxWorld;
    [[maybe_unused]] const bool four      = c.world_size == 4;
    [[maybe_unused]] const bool two       = c.world_size == 2;
    [[maybe_unused]] const bool even      = four || two;
    [[maybe_unused]] const bool eq_shares = (c.world_size == 1) || even;
    [[maybe_unused]] const bool ring      = ds41::tp::ring_world(c.world_size);
    [[maybe_unused]] const bool resident_ring = (c.world_size == 3 || c.world_size == 4);
    [[maybe_unused]] const int  width     = c.inter_per_rank > 0 ? c.inter_per_rank
                                                                 : kMoeInterSize / (c.world_size > 0 ? c.world_size : 1);
    TpFeaturePolicy p{};
#define DS41_TP_SET(field, runs, name) p.field = (runs);
    DS41_TP_FEATURES(DS41_TP_SET)
#undef DS41_TP_SET
    p.uses_rdma         = ring;
    p.nvme_offload      = uses_nvme_offload(c.world_size);
    p.lazy_vision       = uses_nvme_offload(c.world_size);
    p.vision_rank1_owner = two;
    p.one_w2            = two;
    p.short_last_chunk  = two;
    p.w2_row_table      = two;
    p.w2_groups         = even;
    p.w2_row_parts      = four;
    p.default_z2b_mxfp8 = resident_ring;
    p.long_core_l2pf    = ring;
    p.gap_l2pf_no_miss  = c.world_size == 1;
    p.roce_td_verbs     = two;
    p.plan_in_range     = four;
    p.whole_mhc         = c.world_size == 1;
    p.rotate_idle       = c.world_size == 1;
    p.read_ahead_tail   = c.world_size == 1; // not measured on two
    p.shared_copy       = c.world_size == 1;
    p.renamed_copies    = false; // costs more CPU than it brings across W in 1..4
    p.prefix_branches   = eq_shares; // neither calculated nor run on three
    p.cancel_ends_now   = eq_shares; // has not run on three ranks
    p.picture_defaults  = even; // has not run on three ranks. One has too little free RAM beside chats: slices want one more copy of the rows.
                                // Requests above 32 MiB: the same sizes, default_body_bytes() in front/src/limits.rs
    p.sharded_mhc_m9    = even;
    p.paired_32k_tail_absorb = four;
    p.wide_mhc_epilogue      = four;
    p.dspark_wide_phys_blk   = four;
    p.c16_intermediate_buckets = four;
    p.default_prefix_split   = resident_ring;
    p.default_followup_shared = resident_ring;
    p.default_packed_short   = resident_ring;
    p.packed_short_8k_burst  = four;
    p.prefix_kept_end   = valid;
    p.attn_l2pf_max_m16 = four;
    p.default_rdma_ro   = (c.world_size >= 2);
    p.default_greedy_tree_v2 = (c.world_size >= 2);
    p.default_l20_ckpt  = (c.world_size >= 1 && c.world_size <= 4);
    p.csr_before_shared = (c.world_size == 1);
    p.greedy_ingraph_ycont = uses_nvme_offload(c.world_size); // W in {1, 2} only; W in {3, 4} keeps baseline T=0 greedy path
    return p;
}
constexpr TpFeaturePolicy tp_feature_policy(int world_size) noexcept { return tp_feature_policy(TpCapabilities{world_size, 0}); }

// Unified W in {1, 2, 3, 4} topology descriptor: single source of truth for sharding geometry,
// RDMA vs LocalNoOpComm mode, NVMe offload parameters, prefill chunk sizing, and engine naming.
struct TpTopologySpec {
    int             world_size            = 0;
    int             inter_per_rank        = 0;     // 2304, 1152, 768, 576
    int             heads_rank0           = 0;     // 64, 32, 24, 16
    int             o_mid_rank0           = 0;     // 8192, 4096, 3072, 2048
    int             vocab_rank0           = 0;     // 129280, 64640, 43104, 32320
    int             engram_cols_rank0     = 0;     // 24, 12, 8, 6
    bool            valid                 = false; // W in {1, 2, 3, 4}
    bool            ring_world            = false; // W in {2, 3, 4}
    bool            uses_rdma             = false; // W in {2, 3, 4}
    bool            nvme_offload          = false; // W in {1, 2}
    bool            default_lazy_vision   = false; // W in {1, 2}
    bool            default_z2b_mxfp8     = false; // W in {3, 4}
    int             default_prefill_chunk = 16384;
    const char*     engine_name           = "ds41-fast-sm121a-v0.6-tp1";
    NvmeOffloadSpec offload{};
    TpFeaturePolicy features{};

    constexpr int local_heads(int rank) const noexcept {
        return valid ? static_cast<int>(head_range(rank, world_size).size()) : 0;
    }
    constexpr int vocab_rows(int rank) const noexcept {
        return valid ? static_cast<int>(vocab_range(rank, world_size).size()) : 0;
    }
    constexpr int o_mid_cols(int rank) const noexcept {
        return valid ? static_cast<int>(o_mid_range(rank, world_size).size()) : 0;
    }
    constexpr int num_peers() const noexcept {
        return valid ? ds41::tp::num_peers(world_size) : 0;
    }

    static constexpr bool supports_width(int inter_rank) noexcept {
        return inter_rank == kInter1 || inter_rank == kInter2 ||
               inter_rank == kInter3 || inter_rank == kInter4;
    }

    static constexpr TpTopologySpec for_world(int W) noexcept {
        TpTopologySpec t{};
        t.world_size = W;
        t.offload    = NvmeOffloadSpec::for_world(W);
        t.features   = tp_feature_policy(W);
        if (W < 1 || W > kMaxWorld) {
            return t;
        }
        t.valid                 = true;
        t.inter_per_rank        = static_cast<int>(moe_inter_range(0, W).size());
        t.heads_rank0           = static_cast<int>(head_range(0, W).size());
        t.o_mid_rank0           = static_cast<int>(o_mid_range(0, W).size());
        t.vocab_rank0           = static_cast<int>(vocab_range(0, W).size());
        t.engram_cols_rank0     = kEngramHashCols / W;
        t.ring_world            = ds41::tp::ring_world(W);
        t.uses_rdma             = t.ring_world;
        t.nvme_offload          = t.features.nvme_offload;
        t.default_lazy_vision   = t.features.lazy_vision;
        t.default_z2b_mxfp8     = t.features.default_z2b_mxfp8;
        t.default_prefill_chunk = t.offload.default_prefill_chunk;
        t.engine_name           = (W == 1) ? "ds41-fast-sm121a-v0.6-tp1"
                                : (W == 2) ? "ds41-fast-sm121a-v0.6-tp2"
                                : (W == 3) ? "ds41-fast-sm121a-v0.6-tp3"
                                           : "ds41-fast-sm121a-v0.6-tp4";
        return t;
    }
};

static_assert(TpTopologySpec::for_world(1).valid && !TpTopologySpec::for_world(1).uses_rdma &&
              TpTopologySpec::for_world(1).nvme_offload && TpTopologySpec::for_world(1).inter_per_rank == kInter1 &&
              TpTopologySpec::for_world(1).local_heads(0) == kLocalHeads1 &&
              TpTopologySpec::for_world(1).vocab_rows(0) == kVocabRows1 &&
              TpTopologySpec::for_world(1).default_prefill_chunk == 16384);
static_assert(TpTopologySpec::for_world(2).valid && TpTopologySpec::for_world(2).uses_rdma &&
              TpTopologySpec::for_world(2).nvme_offload && TpTopologySpec::for_world(2).inter_per_rank == kInter2 &&
              TpTopologySpec::for_world(2).local_heads(0) == kLocalHeads2 &&
              TpTopologySpec::for_world(2).vocab_rows(0) == kVocabRows2 &&
              TpTopologySpec::for_world(2).default_prefill_chunk == 16384);
static_assert(TpTopologySpec::for_world(3).valid && TpTopologySpec::for_world(3).uses_rdma &&
              !TpTopologySpec::for_world(3).nvme_offload && TpTopologySpec::for_world(3).inter_per_rank == kInter3 &&
              TpTopologySpec::for_world(3).local_heads(0) == 24 && TpTopologySpec::for_world(3).local_heads(2) == 16);
static_assert(TpTopologySpec::for_world(4).valid && TpTopologySpec::for_world(4).uses_rdma &&
              !TpTopologySpec::for_world(4).nvme_offload && TpTopologySpec::for_world(4).inter_per_rank == kInter4 &&
              TpTopologySpec::for_world(4).local_heads(0) == kLocalHeads4 &&
              TpTopologySpec::for_world(4).vocab_rows(0) == kVocabRows4);
static_assert(TpTopologySpec::supports_width(2304) && TpTopologySpec::supports_width(1152) &&
              TpTopologySpec::supports_width(768) && TpTopologySpec::supports_width(576) &&
              !TpTopologySpec::supports_width(512));

// Most rows of an attention output whose wo_b kernel writes its partial sums straight into the ring's send slot.
// Above, a separate kernel copies them. Four ranks send larger outputs in wormhole waves and keep the old limit.
constexpr int wo_b_direct_mr_max_rows(int world_size) noexcept { return (world_size == 3 || world_size == 2) ? 64 : 32; }

constexpr int num_features_off(const TpFeaturePolicy& p) noexcept {
    int n = 0;
#define DS41_TP_COUNT(field, runs, name) n += p.field ? 0 : 1;
    DS41_TP_FEATURES(DS41_TP_COUNT)
#undef DS41_TP_COUNT
    return n;
}
// Four ranks are the reference: nothing may be off there.
static_assert(num_features_off(tp_feature_policy(4)) == 0);
// Two ranks (width 1152) enable split_prefill, w1w3_pipe, lpt_moe, dspark_fast_moe, even_sp_a2a,
// compact_engram and c1_t1; only the 6 four-rank-only features remain off.
static_assert(tp_feature_policy(2).split_prefill && tp_feature_policy(2).w1w3_pipe &&
              tp_feature_policy(2).lpt_moe && tp_feature_policy(2).dspark_fast_moe &&
              tp_feature_policy(2).compact_engram && tp_feature_policy(2).c1_t1 &&
              num_features_off(tp_feature_policy(2)) == 6);

// Comma-separated names of everything that is off, for the boot log.
inline std::string features_off(const TpFeaturePolicy& p) {
    std::string out;
    auto add = [&out](bool runs, const char* name) {
        if (runs) return;
        if (!out.empty()) out += ", ";
        out += name;
    };
#define DS41_TP_NAME(field, runs, name) add(p.field, name);
    DS41_TP_FEATURES(DS41_TP_NAME)
#undef DS41_TP_NAME
    return out;
}

// An explicit request for a feature that three ranks do not have stops the start. One and two ranks
// ignore the request, as they always did.
constexpr bool request_rejected(bool requested, bool TpFeaturePolicy::* field, int world_size) noexcept {
    return requested && world_size == 3 && !(tp_feature_policy(world_size).*field);
}

} // namespace ds41::tp
