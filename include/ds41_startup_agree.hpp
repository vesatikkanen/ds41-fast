#pragma once

#include "ds41_kv_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>

namespace ds41 {

// ============================================================================
// Fail-Closed Startup Cross-Rank Digest Agreement (v0.5.0)
//
// Packed 64-byte wire payload exchanged across all TP4 ranks at cluster boot
// before admitting any request. Any discrepancy in ABI, topology, capacity,
// numerical feature flags, weight pack, GLP steering vector, binary digest,
// or Engram table digest fails closed with an exact human-readable report.
// ============================================================================

enum StartupFlags : uint32_t {
    STARTUP_FLAG_NONE             = 0u,
    STARTUP_FLAG_REUSE_EXACT      = 1u << 0,
    // bit 1: not set any more; v0.20.4 was the last to set it
    STARTUP_FLAG_CONF_ALLOC       = 1u << 2,
    STARTUP_FLAG_PREFILL_REPL     = 1u << 3,
    STARTUP_FLAG_SHARDED_EMBED    = 1u << 4,
    STARTUP_FLAG_GLP_ENABLED      = 1u << 5,
    STARTUP_FLAG_SHARD_ENGRAM_WKV = 1u << 6,
    STARTUP_FLAG_SHARD_QKV        = 1u << 7,
    STARTUP_FLAG_SHARD_MAIN_PROJ  = 1u << 8,
    STARTUP_FLAG_SPEC_GCOUPLE     = 1u << 9,
    STARTUP_FLAG_BV_GPU_MERGE     = 1u << 10,
    STARTUP_FLAG_ENGRAM_PRIO_L1   = 1u << 11,
    STARTUP_FLAG_DRAFT_DYN           = 1u << 12,
    STARTUP_FLAG_BATCH_INVARIANT     = 1u << 13,
    STARTUP_FLAG_SP_WO_A2A           = 1u << 14,
    STARTUP_FLAG_PDL_EPILOGUE        = 1u << 15,
    STARTUP_FLAG_DSPARK_BODY_OPT     = 1u << 16,
    STARTUP_FLAG_PREFILL_SUPERBATCH  = 1u << 17,
    STARTUP_FLAG_SPEC_FORK           = 1u << 18,
    STARTUP_FLAG_PROPOSAL_CAL        = 1u << 19,
    STARTUP_FLAG_SPEC_MEM            = 1u << 20,
    STARTUP_FLAG_GSAMPLE_TOP8        = 1u << 21,
    STARTUP_FLAG_DSPARK_INT4_HEAD    = 1u << 22,
    STARTUP_FLAG_DSPARK_SVD_HEAD     = 1u << 23,
    STARTUP_FLAG_BAYES_TOP16         = 1u << 24,
    STARTUP_FLAG_C1_BAYES_TREE       = 1u << 25,
    STARTUP_FLAG_DECODE_DIRECT_MR    = 1u << 26,
    STARTUP_FLAG_LPT_WORMHOLE        = 1u << 27,
    STARTUP_FLAG_LPT_WORMHOLE_ASYM   = 1u << 28,
    STARTUP_FLAG_KV_PACKED_ONLY      = 1u << 29,
    STARTUP_FLAG_EMBED_REPLICATED    = 1u << 30,
};

// Settings that are named when the ranks differ. A bit says that the rank left the default, so zero is a rank without
// any of them, or an older one.
enum StartupSettings : uint32_t {
    STARTUP_SETTING_ATTN_DECODER_WHOLE = 1u << 0, // two ranks: DS41_SHARD_ATTN_DECODER=0
    STARTUP_SETTING_DEC_CQSP64_OFF     = 1u << 1, // DS41_DEC_CQSP64=0
    STARTUP_SETTING_DEC_CQSP64_TP2     = 1u << 2, // two ranks: DS41_DEC_CQSP64=1, there it is off by default
    STARTUP_SETTING_DENSE_RAW          = 1u << 3, // two ranks: DS41_DENSE_ONE_COPY=0
    STARTUP_SETTING_NO_ROW_LOGITS      = 1u << 4, // cannot gather the logits of a row. The switches of the ring are agreed before
    STARTUP_SETTING_DRAFT_VOCAB        = 1u << 5, // DS41_DRAFT_VOCAB=0
    STARTUP_SETTING_DRAFT_VOCAB_PICK   = 1u << 6, // DS41_DRAFT_VOCAB=2
    STARTUP_SETTING_PRE_THINK_CKPT     = 1u << 7, // DS41_PRE_THINK_CKPT=0
};
inline constexpr uint32_t kStartupSettingsValidMask =
    STARTUP_SETTING_ATTN_DECODER_WHOLE | STARTUP_SETTING_DEC_CQSP64_OFF | STARTUP_SETTING_DEC_CQSP64_TP2 | STARTUP_SETTING_DENSE_RAW |
    STARTUP_SETTING_NO_ROW_LOGITS | STARTUP_SETTING_DRAFT_VOCAB | STARTUP_SETTING_DRAFT_VOCAB_PICK |
    STARTUP_SETTING_PRE_THINK_CKPT;

inline std::string format_startup_settings(uint32_t bits) {
    std::string out;
    if (bits & STARTUP_SETTING_ATTN_DECODER_WHOLE) out = "DS41_SHARD_ATTN_DECODER";
    if (bits & (STARTUP_SETTING_DEC_CQSP64_OFF | STARTUP_SETTING_DEC_CQSP64_TP2)) {
        out += out.empty() ? "DS41_DEC_CQSP64" : ", DS41_DEC_CQSP64";
    }
    if (bits & STARTUP_SETTING_DENSE_RAW) out += out.empty() ? "DS41_DENSE_ONE_COPY" : ", DS41_DENSE_ONE_COPY";
    if (bits & STARTUP_SETTING_NO_ROW_LOGITS) {
        if (!out.empty()) out += ", ";
        out += "DS41_BATCH_INVARIANT_EXACT or DS41_TC_DECODE_GEMV";
    }
    if (bits & (STARTUP_SETTING_DRAFT_VOCAB | STARTUP_SETTING_DRAFT_VOCAB_PICK)) out += out.empty() ? "DS41_DRAFT_VOCAB" : ", DS41_DRAFT_VOCAB";
    if (bits & STARTUP_SETTING_PRE_THINK_CKPT) out += out.empty() ? "DS41_PRE_THINK_CKPT" : ", DS41_PRE_THINK_CKPT";
    return out.empty() ? "unknown" : out;
}

inline constexpr uint32_t kStartupFlagsValidMask =
    STARTUP_FLAG_REUSE_EXACT |
    STARTUP_FLAG_CONF_ALLOC |
    STARTUP_FLAG_PREFILL_REPL |
    STARTUP_FLAG_SHARDED_EMBED |
    STARTUP_FLAG_GLP_ENABLED |
    STARTUP_FLAG_SHARD_ENGRAM_WKV |
    STARTUP_FLAG_SHARD_QKV |
    STARTUP_FLAG_SHARD_MAIN_PROJ |
    STARTUP_FLAG_SPEC_GCOUPLE |
    STARTUP_FLAG_BV_GPU_MERGE |
    STARTUP_FLAG_ENGRAM_PRIO_L1 |
    STARTUP_FLAG_DRAFT_DYN |
    STARTUP_FLAG_BATCH_INVARIANT |
    STARTUP_FLAG_SP_WO_A2A |
    STARTUP_FLAG_PDL_EPILOGUE |
    STARTUP_FLAG_DSPARK_BODY_OPT |
    STARTUP_FLAG_PREFILL_SUPERBATCH |
    STARTUP_FLAG_SPEC_FORK |
    STARTUP_FLAG_PROPOSAL_CAL |
    STARTUP_FLAG_SPEC_MEM |
    STARTUP_FLAG_GSAMPLE_TOP8 |
    STARTUP_FLAG_DSPARK_INT4_HEAD |
    STARTUP_FLAG_DSPARK_SVD_HEAD |
    STARTUP_FLAG_BAYES_TOP16 |
    STARTUP_FLAG_C1_BAYES_TREE |
    STARTUP_FLAG_DECODE_DIRECT_MR |
    STARTUP_FLAG_LPT_WORMHOLE |
    STARTUP_FLAG_LPT_WORMHOLE_ASYM |
    STARTUP_FLAG_KV_PACKED_ONLY |
    STARTUP_FLAG_EMBED_REPLICATED;

// Collective protocol revision (Grand Wire: bumped 14 -> 15 for mHC/W2,
// B18 scored verify budget, PDL fused Ring-mHC epilogue, DSpark
// 3L body opt, ROW_SPLIT/cuBLASLt FP32-out/16K superbatch, selective
// fork-verify + online proposal calibration, and Engram auto-size + SpecMemory).
// 16 (v0.8.0): CMD_NVME_KV = 19, CMD_PREFILL_RESUME = 20, CMD_FORWARD bit 21 (vision class) and
// bit 22 (slice trailer). The feature branches reused 19 and bit 21 with other meanings, so a
// build of one of them must never join a v0.8.0 cluster.
// 17 (v0.9.0 Stage 1): unconditional 16-byte prefill transport agreement (PingPong + SingleBatch) and
// startup folding of transport-critical prefill W2 overrides and hardware capabilities.
// 18 (v0.9.0 Stage 2): unified opcodes CMD_KV_VMM_SYNC=21, CMD_SAMPLE_FROM_HIDDEN_BATCH=22,
// CMD_PROMPT_LOGPROBS=23, CMD_GRAMMAR_MASK=24, and split CMD_EVICT_PARKED flags.
// 19: decode batches of 97..192 rows use the Wormhole ring op instead of the RSAG op, so an
// older rank would wait for a different transfer.
// 20 (v0.14.0): by default passes of 17..64 rows exchange LM head thresholds, the MoE AllReduce of
// 33..64 rows takes two waves instead of four, small prefill chunks start W2 while it still computes,
// and the staged window seed gathers up to 64 rows.
// 21: the attention AllReduce has its own RSAG threshold (DS41_DECODE_RSAG_MIN_BYTES_ATTN), and three ranks use two
// rounds there from 16 rows. An older rank would wait for a different transfer.
// 22: while a request runs, the KV memory pressure probe uses the RDMA control channel and two ring votes. An older rank
// would wait on TCP.
// 23: so does everything else that changes the KV pool: its growth, the return of empty memory, the probe of an idle server
// and the evictions of parked prompts.
// 24: a pass may hold 15 drafts (kMaxCopyK). An older rank refuses more than 8, and takes 10 to 16 rows for a chunk of the
// prompt.
// 25: CMD_GRAMMAR_MASK holds the rows whose token a JSON schema refused, and the ranks draw them again after the pass. An older
// rank expects the masks of all rows before the pass.
// 26: CMD_GRAMMAR_MASK without masks brings the logits of the rows to rank 0. An older rank ends on it.
// 27: before a picture goes over the ring, before the forward behind it, before a shared encode and before the log
// probabilities of a prompt, all ranks vote that they have the command. An older rank would wait for the data instead.
// 28: no new command. DS41_DRAFT_VOCAB and DS41_PRE_THINK_CKPT leave no trace in the agreement while they are off, the default
// with three ranks. So an older rank would join there without a word.
// 29 (v0.20.4): the commands for pictures and for the log probabilities of a prompt take the RDMA control channel like all others,
// and the vote behind them frees its room. A mix with an older rank was never run.
// 30 (v0.21.0): the switches and defaults that came after v0.20.4 (token lists, turns, pictures in slices) are new to an older
// rank, and a mix was never run.
// 31: CMD_VISION_QUANTUM (30) for L5-Rebal Rank-1 lazy Vision on W=2, compact 268 B Engram exchange on W=2, and
// WireKvVmmCmd::flags (kKvVmmFlagProtectLazyVision) for per-rank lazy-Vision reserve enforcement during KV VMM growth.
// 32 (qspark fork): the fork's ds41_metrics_t is larger than upstream's (ABI 7 against 6), so a fork rank must not start
// together with an upstream v0.22.1 rank that reports the same protocol 31.
inline constexpr uint64_t kStartupProtocolRev = 32ULL;

// DS41_DSPARK_MOE_M3_PDL & frozen DSpark control startup agreement tag (folded into
// StartupAgreement proto_fields via FNV-1a). Unconditionally folds the requested flag and
// all collective/dispatch-critical frozen DSpark control flags (PDL, MTP2 demand prune,
// Direct-MR, body opt, fast P17F, C16 short-blk, TC GEMV,
// prefill attn opt, BINV, decode fused) even when M3 is disabled, and additionally folds
// per-layer M3 eligibility mask and expert/gate geometry digest when M3 is requested.
inline constexpr uint64_t dspark_moe_m3_pdl_startup_tag(
    bool requested,
    uint32_t control_flags = 0u,
    uint32_t eligible_layer_mask = 0u,
    uint64_t geometry_digest = 0ULL
) noexcept {
    uint64_t h = 0x44534D3350444C34ULL; // "DSM3PDL4" (unconditional frozen DSpark ctrl + M3 geom)
    auto mix = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    };
    mix(requested ? 1ULL : 0ULL);
    mix(static_cast<uint64_t>(control_flags));
    if (requested) {
        mix(static_cast<uint64_t>(eligible_layer_mask));
        mix(geometry_digest);
    }
    return h ? h : 0x44534D3350444C34ULL;
}

inline constexpr int kStartupAgreementMaxWorldSize = 64;

// Keep the TCP exchange exactly 64 bytes. World size and slots are validated
// before packing, and decode graph M is bounded by kMaxDecodeRows. A pre-40A
// peer reads the combined topology word as world_size and fails agreement.
static_assert(kStartupAgreementMaxWorldSize <= UINT8_MAX && kMaxSlots <= UINT8_MAX &&
              kMaxDecodeRows <= UINT16_MAX);

#pragma pack(push, 1)
struct StartupAgreement {
    uint32_t abi_version;        // offset  0 (4 B)
    uint8_t  world_size;         // offset  4 (1 B)
    uint8_t  max_slots;          // offset  5 (1 B)
    uint16_t max_graph_m;        // offset  6 (2 B)
    uint32_t max_model_len;      // offset  8 (4 B)
    uint32_t kv_pool_tokens;     // offset 12 (4 B)
    uint32_t settings;           // offset 16 (4 B) - bitmask of StartupSettings
    uint32_t flags;              // offset 20 (4 B) - bitmask of StartupFlags
    uint64_t engram_meta_digest; // offset 24 (8 B) - exact hash metadata SHA-256 prefix
    uint64_t pack_digest_u64;    // offset 32 (8 B)
    uint64_t glp_digest_u64;     // offset 40 (8 B)
    uint64_t binary_digest_u64;  // offset 48 (8 B)
    uint64_t engram_digest_u64;  // offset 56 (8 B)
};
#pragma pack(pop)

static_assert(sizeof(StartupAgreement) == 64, "StartupAgreement must be packed 64 bytes");
static_assert(std::is_trivially_copyable_v<StartupAgreement>, "StartupAgreement must be trivially copyable");

// Input embed.weight only. The output LM head may remain row-sharded.
constexpr bool embed_replicated(uint64_t rows, uint64_t cols) noexcept {
    return rows == kVocabSize && cols == kHiddenSize;
}

// Deterministic 64-bit FNV-1a digest over the canonical 64-byte agreement record.
inline uint64_t startup_agreement_digest_u64(const StartupAgreement& a) noexcept {
    uint8_t bytes[sizeof(StartupAgreement)];
    std::memcpy(bytes, &a, sizeof(bytes));
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Deterministic 64-bit FNV-1a digest covering all collective/numerics-critical env vars
// and protocol revision (`DS41_SHARD_ENGRAM_WKV`, `DS41_SHARD_QKV`, `DS41_SHARD_MAIN_PROJ`,
// `DS41_SHARD_QKV_MAX_M`, exact IEEE-754 `DS41_SPEC_GCOUPLE`, `DS41_CED_PREFILL`,
// `DS41_CED_EXACT_TRIM`, `DS41_DSPARK_WIN_KV`, `max_batch_tokens`, `DS41_BV_GPU_MERGE`,
// `DS41_W2_L2_BUDGET_MIB`, `DS41_ENGRAM_PRIO_L1`, `DS41_DRAFT_DYN`, `DS41_DRAFT_MAX`,
// `DS41_BATCH_INVARIANT_EXACT`, `DS41_SP_WO_A2A`, `DS41_SP_MIN_M`,
// `DS41_DECODE_RSAG_MIN_BYTES`, `DS41_DECODE_RSAG_MIN_BYTES_ATTN`, and `proto_rev`) so any cross-rank env or binary mismatch
// fails closed at cluster boot (audit Pass 7A+8B+13+14D).
inline uint64_t startup_runtime_config_digest_u64(
    bool shard_engram_wkv,
    bool shard_qkv,
    bool shard_main_proj,
    int32_t shard_qkv_max_m,
    double spec_gcouple,
    bool ced_prefill = true,
    bool ced_exact_trim = true,
    bool dspark_win_kv = true,
    int32_t max_batch_tokens = 0,
    bool bv_gpu_merge = true,
    int32_t w2_l2_budget_mib = 0,
    bool engram_prio_l1 = true,
    bool draft_dyn = true,
    int32_t draft_max_k = 7,
    int32_t batch_invariant_exact = 1,
    uint64_t proto_rev = kStartupProtocolRev,
    bool sp_wo_a2a = true,
    int32_t sp_min_m = 640,
    uint32_t decode_rsag_min_bytes = 65536u,
    bool pdl_fused_epilogue = true,
    bool dspark_body_opt = true,
    bool prefill_superbatch = true,
    bool spec_fork = true,
    bool proposal_calibrate = true,
    bool spec_mem = true,
    int32_t b18_policy = 3,
    uint64_t dspark_override_digest = 0ULL,
    bool gsample_top8 = false,
    uint64_t gsample_top8_cfg_digest = 0ULL,
    uint64_t dspark_fast_head_digest = 0ULL,
    bool bayes_top16 = true,
    bool c1_bayes_dynamic_tree = true,
    int32_t c1_tree_max_forks = 2,
    int32_t c1_tree_min_k = 1,
    bool decode_direct_mr = true,
    bool lpt_wormhole = true,
    bool lpt_wormhole_asym = false,
    uint64_t tree_cost_digest = 0ULL,
    uint32_t decode_rsag_min_bytes_attn = 65536u
) noexcept {
    // Canonicalize -0.0 -> +0.0 for bit-exact representation.
    const double gc = (spec_gcouple == 0.0) ? 0.0 : spec_gcouple;
    uint64_t gc_bits = 0ULL;
    std::memcpy(&gc_bits, &gc, sizeof(gc_bits));

    auto put_u32 = [](uint8_t* dst, uint32_t v) noexcept {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    auto put_u64 = [](uint8_t* dst, uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        }
    };

    uint8_t buf[107]{};
    buf[0] = shard_engram_wkv ? 1u : 0u;
    buf[1] = shard_qkv ? 1u : 0u;
    buf[2] = shard_main_proj ? 1u : 0u;
    buf[3] = static_cast<uint8_t>(
        0xC0u |
        (ced_prefill ? 1u : 0u) |
        (ced_exact_trim ? 2u : 0u) |
        (dspark_win_kv ? 4u : 0u) |
        (bv_gpu_merge ? 8u : 0u) |
        (engram_prio_l1 ? 16u : 0u) |
        (draft_dyn ? 32u : 0u));
    put_u32(buf + 4, static_cast<uint32_t>(shard_qkv_max_m));
    put_u64(buf + 8, gc_bits);
    put_u32(buf + 16, static_cast<uint32_t>(max_batch_tokens));
    put_u32(buf + 20, static_cast<uint32_t>(w2_l2_budget_mib));
    put_u32(buf + 24, static_cast<uint32_t>(draft_max_k));
    put_u32(buf + 28, static_cast<uint32_t>(batch_invariant_exact));
    put_u64(buf + 32, proto_rev);
    buf[40] = sp_wo_a2a ? 1u : 0u;
    buf[41] = 0x15u;
    buf[42] = 0x47u;
    buf[43] = static_cast<uint8_t>(
        (pdl_fused_epilogue ? 1u : 0u) |
        (dspark_body_opt ? 2u : 0u) |
        (prefill_superbatch ? 4u : 0u) |
        (spec_fork ? 8u : 0u) |
        (proposal_calibrate ? 16u : 0u) |
        (spec_mem ? 32u : 0u) |
        (gsample_top8 ? 64u : 0u));
    put_u32(buf + 44, static_cast<uint32_t>(sp_min_m));
    put_u32(buf + 48, decode_rsag_min_bytes);
    put_u32(buf + 52, decode_rsag_min_bytes_attn);
    put_u32(buf + 56, static_cast<uint32_t>(b18_policy));
    buf[60] = 0xA5u;
    buf[61] = 0x5Au;
    buf[62] = 0x3Cu;
    buf[63] = 0xC3u;
    buf[64] = 0x15u;
    buf[65] = 0xB5u;
    buf[66] = 0xE5u;
    buf[67] = 0xF5u;
    put_u64(buf + 68, dspark_override_digest);
    put_u64(buf + 76, gsample_top8_cfg_digest);
    put_u64(buf + 84, dspark_fast_head_digest);
    buf[92] = bayes_top16 ? 1u : 0u;
    buf[93] = c1_bayes_dynamic_tree ? 1u : 0u;
    buf[94] = static_cast<uint8_t>(c1_tree_max_forks & 0xFF);
    buf[95] = static_cast<uint8_t>(c1_tree_min_k & 0xFF);
    buf[96] = decode_direct_mr ? 1u : 0u;
    buf[97] = lpt_wormhole ? 1u : 0u;
    buf[98] = lpt_wormhole_asym ? 1u : 0u;
    put_u64(buf + 99, tree_cost_digest);

    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(buf); ++i) {
        h ^= static_cast<uint64_t>(buf[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string format_startup_flags(uint32_t flags) {
    struct NamedBit {
        uint32_t bit;
        const char* name;
    };
    static constexpr NamedBit kBits[] = {
        {STARTUP_FLAG_REUSE_EXACT,      "reuse_exact"},
        {STARTUP_FLAG_CONF_ALLOC,       "conf_alloc"},
        {STARTUP_FLAG_PREFILL_REPL,     "prefill_repl"},
        {STARTUP_FLAG_SHARDED_EMBED,    "sharded_embed"},
        {STARTUP_FLAG_GLP_ENABLED,      "glp_enabled"},
        {STARTUP_FLAG_SHARD_ENGRAM_WKV, "shard_engram_wkv"},
        {STARTUP_FLAG_SHARD_QKV,        "shard_qkv"},
        {STARTUP_FLAG_SHARD_MAIN_PROJ,  "shard_main_proj"},
        {STARTUP_FLAG_SPEC_GCOUPLE,     "spec_gcouple"},
        {STARTUP_FLAG_BV_GPU_MERGE,     "bv_gpu_merge"},
        {STARTUP_FLAG_ENGRAM_PRIO_L1,   "engram_prio_l1"},
        {STARTUP_FLAG_DRAFT_DYN,        "draft_dyn"},
        {STARTUP_FLAG_BATCH_INVARIANT,     "batch_invariant"},
        {STARTUP_FLAG_SP_WO_A2A,           "sp_wo_a2a"},
        {STARTUP_FLAG_PDL_EPILOGUE,        "pdl_epilogue"},
        {STARTUP_FLAG_DSPARK_BODY_OPT,     "dspark_body_opt"},
        {STARTUP_FLAG_PREFILL_SUPERBATCH,  "prefill_superbatch"},
        {STARTUP_FLAG_SPEC_FORK,           "spec_fork"},
        {STARTUP_FLAG_PROPOSAL_CAL,        "proposal_cal"},
        {STARTUP_FLAG_SPEC_MEM,            "spec_mem"},
        {STARTUP_FLAG_GSAMPLE_TOP8,        "gsample_top8"},
        {STARTUP_FLAG_DSPARK_INT4_HEAD,    "dspark_int4_head"},
        {STARTUP_FLAG_DSPARK_SVD_HEAD,     "dspark_svd_head"},
        {STARTUP_FLAG_BAYES_TOP16,         "bayes_top16"},
        {STARTUP_FLAG_C1_BAYES_TREE,       "c1_bayes_tree"},
        {STARTUP_FLAG_DECODE_DIRECT_MR,    "decode_direct_mr"},
        {STARTUP_FLAG_LPT_WORMHOLE,        "lpt_wormhole"},
        {STARTUP_FLAG_LPT_WORMHOLE_ASYM,   "lpt_wormhole_asym"},
        {STARTUP_FLAG_KV_PACKED_ONLY,      "kv_packed_only"},
        {STARTUP_FLAG_EMBED_REPLICATED,    "embed_replicated"},
    };
    std::string out;
    for (const auto& nb : kBits) {
        if ((flags & nb.bit) != 0u) {
            if (!out.empty()) out.push_back('|');
            out += nb.name;
        }
    }
    const uint32_t unknown = flags & ~kStartupFlagsValidMask;
    if (unknown != 0u) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "unknown(0x%08x)", unknown);
        if (!out.empty()) out.push_back('|');
        out += buf;
    }
    if (out.empty()) out = "none";
    return out;
}

namespace detail {

inline void append_err(std::string& dst, const std::string& msg) {
    if (!dst.empty()) dst += "; ";
    dst += msg;
}

inline std::string fmt_u32_mismatch(int rank, const char* field, uint32_t r0, uint32_t rr) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "rank %d %s mismatch (rank0=%u, rank%d=%u)",
                  rank, field, r0, rank, rr);
    return std::string(buf);
}

inline std::string fmt_u64_hex_mismatch(int rank, const char* field, uint64_t r0, uint64_t rr) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "rank %d %s mismatch (rank0=0x%016llx, rank%d=0x%016llx)",
                  rank, field,
                  static_cast<unsigned long long>(r0),
                  rank,
                  static_cast<unsigned long long>(rr));
    return std::string(buf);
}

} // namespace detail

// Fail-closed cross-rank agreement verifier.
// Returns true iff:
//   1) ranks != nullptr and 1 <= world_size <= kStartupAgreementMaxWorldSize,
//   2) every rank satisfies local sanity invariants (non-zero ABI/slots/KV/graph,
//      matching world_size, no unknown flag or settings bits, and
//      consistent glp_enabled <-> glp_digest_u64), and
//   3) every rank 1..world_size-1 matches rank 0 bit-for-bit across every field.
// On failure, populates *err_out (if non-null) with an exact human-readable report.
inline bool verify_cluster_agreement(const StartupAgreement* ranks, int world_size, std::string* err_out) {
    if (err_out) err_out->clear();

    if (ranks == nullptr) {
        if (err_out) *err_out = "startup agreement failed: ranks pointer is null";
        return false;
    }
    if (world_size <= 0 || world_size > kStartupAgreementMaxWorldSize) {
        if (err_out) {
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                          "startup agreement failed: invalid world_size=%d (expected 1..%d)",
                          world_size, kStartupAgreementMaxWorldSize);
            *err_out = buf;
        }
        return false;
    }

    std::string report;
    const StartupAgreement& r0 = ranks[0];

    // 1) Cross-rank field-by-field comparison against rank 0
    for (int r = 1; r < world_size; ++r) {
        const StartupAgreement& rr = ranks[r];
        bool field_diff = false;

        if (rr.abi_version != r0.abi_version) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "abi_version", r0.abi_version, rr.abi_version));
            field_diff = true;
        }
        if (rr.world_size != r0.world_size) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "world_size", r0.world_size, rr.world_size));
            field_diff = true;
        }
        if (rr.max_slots != r0.max_slots) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "max_slots", r0.max_slots, rr.max_slots));
            field_diff = true;
        }
        if (rr.max_model_len != r0.max_model_len) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "max_model_len", r0.max_model_len, rr.max_model_len));
            field_diff = true;
        }
        if (rr.engram_meta_digest != r0.engram_meta_digest) {
            detail::append_err(report, detail::fmt_u64_hex_mismatch(r, "engram_meta_digest", r0.engram_meta_digest, rr.engram_meta_digest));
            field_diff = true;
        }
        if (rr.kv_pool_tokens != r0.kv_pool_tokens) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "kv_pool_tokens", r0.kv_pool_tokens, rr.kv_pool_tokens));
            field_diff = true;
        }
        if (rr.max_graph_m != r0.max_graph_m) {
            detail::append_err(report, detail::fmt_u32_mismatch(r, "max_graph_m", r0.max_graph_m, rr.max_graph_m));
            field_diff = true;
        }
        if (rr.flags != r0.flags) {
            const uint32_t diff_bits = r0.flags ^ rr.flags;
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                          "rank %d flags mismatch (rank0=0x%08x[%s], rank%d=0x%08x[%s], diff=[%s])",
                          r,
                          r0.flags, format_startup_flags(r0.flags).c_str(),
                          r,
                          rr.flags, format_startup_flags(rr.flags).c_str(),
                          format_startup_flags(diff_bits).c_str());
            detail::append_err(report, buf);
            field_diff = true;
        }
        if (rr.settings != r0.settings) {
            detail::append_err(report, "rank " + std::to_string(r) + " and rank 0 have different values of " +
                                           format_startup_settings(r0.settings ^ rr.settings) +
                                           ": set it to the same value on every node");
            field_diff = true;
        }
        if (rr.pack_digest_u64 != r0.pack_digest_u64) {
            detail::append_err(report, detail::fmt_u64_hex_mismatch(r, "pack_digest_u64", r0.pack_digest_u64, rr.pack_digest_u64) +
                                           " (the rank packs hold different weights or were packed with different options: copy them again from one packer run)");
            field_diff = true;
        }
        if (rr.glp_digest_u64 != r0.glp_digest_u64) {
            detail::append_err(report, detail::fmt_u64_hex_mismatch(r, "glp_digest_u64", r0.glp_digest_u64, rr.glp_digest_u64));
            field_diff = true;
        }
        if (rr.binary_digest_u64 != r0.binary_digest_u64) {
            detail::append_err(
                report,
                detail::fmt_u64_hex_mismatch(r, "binary_digest_u64", r0.binary_digest_u64, rr.binary_digest_u64) +
                    " (check engine build/env parity)");
            field_diff = true;
        }
        if (rr.engram_digest_u64 != r0.engram_digest_u64) {
            detail::append_err(report, detail::fmt_u64_hex_mismatch(r, "engram_digest_u64", r0.engram_digest_u64, rr.engram_digest_u64));
            field_diff = true;
        }
        if (!field_diff && std::memcmp(&r0, &rr, sizeof(StartupAgreement)) != 0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "rank %d raw byte mismatch vs rank 0", r);
            detail::append_err(report, buf);
        }
    }

    // 2) Per-rank fail-closed invariants
    for (int r = 0; r < world_size; ++r) {
        const StartupAgreement& rr = ranks[r];
        char buf[192];

        if (rr.abi_version == 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d invalid abi_version=0", r);
            detail::append_err(report, buf);
        }
        if (rr.world_size != static_cast<uint32_t>(world_size)) {
            std::snprintf(buf, sizeof(buf), "rank %d world_size=%u does not match expected world_size=%d",
                          r, rr.world_size, world_size);
            detail::append_err(report, buf);
        }
        if (rr.max_slots == 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d invalid max_slots=0", r);
            detail::append_err(report, buf);
        }
        if (rr.kv_pool_tokens == 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d invalid kv_pool_tokens=0", r);
            detail::append_err(report, buf);
        }
        // Existing scaffold callers leave all three fields unset. Once any
        // model field is supplied, even unanimous incomplete ranks must fail.
        const bool replicated = (rr.flags & STARTUP_FLAG_EMBED_REPLICATED) != 0;
        const bool model = rr.max_model_len || rr.engram_meta_digest || replicated;
        if (!kv_layout::kv_valid_capacity(rr.max_slots, rr.kv_pool_tokens,
                                         model ? rr.max_model_len : kMaxCtx)) {
            std::snprintf(buf, sizeof(buf), "rank %d invalid KV bounds (max_slots=%u, kv_pool_tokens=%u, max_model_len=%u)",
                          r, unsigned(rr.max_slots), rr.kv_pool_tokens, rr.max_model_len);
            detail::append_err(report, buf);
        }
        if (model && (!replicated || (rr.flags & STARTUP_FLAG_SHARDED_EMBED))) {
            std::snprintf(buf, sizeof(buf), "rank %d requires embed_replicated input [129280,5120]", r);
            detail::append_err(report, buf);
        }
        if (model && !rr.engram_meta_digest) {
            std::snprintf(buf, sizeof(buf), "rank %d missing engram_meta_digest", r);
            detail::append_err(report, buf);
        }
        if (rr.max_graph_m == 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d invalid max_graph_m=0", r);
            detail::append_err(report, buf);
        }
        if ((rr.flags & ~kStartupFlagsValidMask) != 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d unknown flags bits=0x%08x",
                          r, rr.flags & ~kStartupFlagsValidMask);
            detail::append_err(report, buf);
        }
        if ((rr.settings & ~kStartupSettingsValidMask) != 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d unknown settings bits=0x%08x", r,
                          rr.settings & ~kStartupSettingsValidMask);
            detail::append_err(report, buf);
        }
        const bool glp_on = (rr.flags & STARTUP_FLAG_GLP_ENABLED) != 0u;
        if (glp_on && rr.glp_digest_u64 == 0u) {
            std::snprintf(buf, sizeof(buf), "rank %d glp_enabled flag set but glp_digest_u64=0", r);
            detail::append_err(report, buf);
        }
        if (!glp_on && rr.glp_digest_u64 != 0u) {
            std::snprintf(buf, sizeof(buf),
                          "rank %d glp_digest_u64=0x%016llx set while glp_enabled flag is clear",
                          r, static_cast<unsigned long long>(rr.glp_digest_u64));
            detail::append_err(report, buf);
        }
    }

    if (!report.empty()) {
        if (err_out) *err_out = "startup agreement failed: " + report;
        return false;
    }
    return true;
}

// DS41_GLP_FUSED: the AG part changes the attention AllReduce op (FP32 vs BF16-AG) on GLP
// layers, so every rank must run the same effective switches. Pass the EFFECTIVE values
// (after GLP-active gating). Both off leaves the digest unchanged (same as before the flag).
inline uint64_t fold_glp_fused_startup_agreement(
    uint64_t binary_digest_u64,
    bool fused_ffn_effective,
    bool fused_ag_effective
) noexcept {
    if (!fused_ffn_effective && !fused_ag_effective) return binary_digest_u64;
    const uint8_t tag[6] = {
        'G', 'L', 'F', '1',
        static_cast<uint8_t>(fused_ffn_effective ? 1u : 0u),
        static_cast<uint8_t>(fused_ag_effective ? 1u : 0u),
    };
    uint64_t h = binary_digest_u64;
    for (size_t i = 0u; i < sizeof(tag); ++i) {
        h ^= static_cast<uint64_t>(tag[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_PP_GLP: ping-pong and single-batch prefill issue different collectives, so every rank must
// take the same path for a steered chunk. Pass the EFFECTIVE value (an active hc_fold vector and
// the switch on). Off leaves the digest unchanged.
inline uint64_t fold_glp_pingpong_startup_agreement(uint64_t binary_digest_u64, bool effective) noexcept {
    if (!effective) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'G', 'L', 'P', 'P', '1'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fold_vision_startup_agreement(
    uint64_t binary_digest_u64,
    bool vision_enabled,
    bool has_bias_vl
) noexcept {
    uint8_t tag[6] = {
        'V', 'I', 'S', '1',
        static_cast<uint8_t>(vision_enabled ? 1u : 0u),
        static_cast<uint8_t>(has_bias_vl ? 1u : 0u),
    };
    uint64_t h = binary_digest_u64;
    for (size_t i = 0u; i < sizeof(tag); ++i) {
        h ^= static_cast<uint64_t>(tag[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_VISION_ROCE_BCAST: opt-in registered-buffer RoCE broadcast of Vision BF16 features
// (rank 0 -> ranks 1..3). Off leaves the startup digest completely unchanged.
inline uint64_t fold_vision_roce_bcast_startup_agreement(
    uint64_t binary_digest_u64,
    bool effective
) noexcept {
    if (!effective) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'V', 'R', 'O', 'C', '1'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_RING4_VISION_ROCE: the same broadcast on a switchless 4-ring, half of it in each direction. Ranks
// must run the same version of it, so it gets its own tag. Off leaves the digest unchanged.
inline uint64_t fold_ring4_vision_roce_startup_agreement(
    uint64_t binary_digest_u64,
    bool effective
) noexcept {
    if (!effective) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'V', 'R', '4', 'S', '1'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_TP3_VISION_ROCE: the same broadcast with three ranks, one hop to ranks 1 and 2. Off leaves the digest
// unchanged.
inline uint64_t fold_tp3_vision_roce_startup_agreement(
    uint64_t binary_digest_u64,
    bool effective
) noexcept {
    if (!effective) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'V', 'R', '3', 'H', '1'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_C1_ADAPT_DEPTH / DS41_C1_PLD: request-local C=1 adaptive depth + indexed PLD
// startup agreement fold (default ON since v0.11.0). Explicit OFF (c1_adapt_tag == 0ULL)
// leaves binary_digest_u64 unchanged.
inline uint64_t fold_c1_adapt_startup_agreement(
    uint64_t binary_digest_u64,
    uint64_t c1_adapt_tag
) noexcept {
    if (c1_adapt_tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'C', '1', 'A', 'D'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        h ^= (c1_adapt_tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// DS41_PREFILL_SRTF / DS41_C64_COPY_ONLY: only rank 0 acts on them, when it schedules a step. They are
// agreed on anyway, so ranks started from different configurations refuse to boot. Always folded.
inline uint64_t fold_scheduler_startup_agreement(
    uint64_t binary_digest_u64,
    bool prefill_srtf,
    bool c64_copy_only
) noexcept {
    const uint8_t tag[6] = {
        'S', 'C', 'H', '1',
        static_cast<uint8_t>(prefill_srtf ? 1u : 0u),
        static_cast<uint8_t>(c64_copy_only ? 1u : 0u),
    };
    uint64_t h = binary_digest_u64;
    for (const uint8_t b : tag) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

// Opt-in DS41_PREFILL_BATCH_CAP (> 0): all ranks must agree because DSpark batch tap sizing and
// multi-slot BINV batch-class range depend on it. Strictly no-op at default 0 so legacy digests
// remain bit-identical.
inline uint64_t fold_prefill_batch_cap_startup_agreement(
    uint64_t binary_digest_u64,
    int prefill_batch_cap
) noexcept {
    if (prefill_batch_cap <= 0) return binary_digest_u64;
    const uint32_t v = static_cast<uint32_t>(prefill_batch_cap);
    const uint8_t tag[8] = {
        'P', 'B', 'C', '1',
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    uint64_t h = binary_digest_u64;
    for (const uint8_t b : tag) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

// WORLD=2 NVMe expert offload residency agreement fields.
// Folded into StartupAgreement::binary_digest_u64 strictly when world_size == 2 so
// sizeof(StartupAgreement) stays 64 bytes and W=3/W=4 startup digests remain 100% bit-identical.
struct Tp2ResidencyStartupAgreement {
    uint64_t tp2_residency_digest_u64 = 0ULL;
};

inline uint64_t fold_tp2_residency_startup_agreement(
    uint64_t binary_digest_u64,
    int world_size,
    uint64_t tp2_residency_digest_u64
) noexcept {
    if (world_size != 2 || tp2_residency_digest_u64 == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (const char c : {'T', 'P', '2', 'R'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 8; ++i) {
        h ^= (tp2_residency_digest_u64 >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fold_tp2_residency_startup_agreement(
    uint64_t binary_digest_u64,
    int world_size,
    const Tp2ResidencyStartupAgreement& tp2
) noexcept {
    return fold_tp2_residency_startup_agreement(
        binary_digest_u64, world_size, tp2.tp2_residency_digest_u64);
}

inline void apply_tp2_residency_startup_agreement(
    StartupAgreement& a,
    uint64_t tp2_residency_digest_u64
) noexcept {
    a.binary_digest_u64 = fold_tp2_residency_startup_agreement(
        a.binary_digest_u64, static_cast<int>(a.world_size), tp2_residency_digest_u64);
}

// Opt-in DS41_MAX_ACTIVE_REQUESTS (> 64) startup agreement tag.
// Strictly 0ULL at the default (<= 64 active requests) so StartupAgreement::binary_digest_u64
// stays bit-for-bit identical when the override is unset or <= 64.
inline uint64_t max_active_requests_startup_tag(uint32_t effective_max_active) noexcept {
    if (effective_max_active <= static_cast<uint32_t>(kMaxActiveRequests)) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    for (const char c : {'A', 'C', 'T', '2'}) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(c));
        h *= 1099511628211ULL;
    }
    for (int i = 0; i < 4; ++i) {
        h ^= static_cast<uint64_t>((effective_max_active >> (8 * i)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return (h != 0ULL) ? h : 1ULL;
}

inline uint64_t fold_max_active_requests_startup_agreement(
    uint64_t binary_digest_u64,
    uint32_t effective_max_active
) noexcept {
    const uint64_t tag = max_active_requests_startup_tag(effective_max_active);
    if (tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (int i = 0; i < 8; ++i) {
        h ^= (tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace ds41
