// include/ds41_wide_verify.hpp — Pure C++17 host+device planner, wire codec, staged rollback math,
// and linear acceptance evaluator for wide speculative verification (DS41_WIDE_VERIFY_MAX_M).
#ifndef DS41_WIDE_VERIFY_HPP
#define DS41_WIDE_VERIFY_HPP

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define DS41_WV_HD __host__ __device__ __forceinline__
#else
#define DS41_WV_HD inline
#endif

namespace ds41::wide_verify {

// ============================================================================
// Constants and limits
// ============================================================================

inline constexpr int32_t  kWideMinProdRows         = 193;
inline constexpr int32_t  kWideStageAMaxRows       = 512;
inline constexpr int32_t  kWideMaxRows             = 2048;
inline constexpr int32_t  kWideMaxRuns             = 128;
inline constexpr int32_t  kWideSwaWindow           = ds41::kSwaWindow;     // 128
inline constexpr int32_t  kWideSwaMask             = kWideSwaWindow - 1;   // 127
inline constexpr int32_t  kWideNumLayers           = ds41::kNumLayers;     // 40
inline constexpr int32_t  kWideHeadDim             = ds41::kHeadDim;       // 512
inline constexpr int32_t  kWideNumKvSources        = ds41::kNumKvSources;  // 4
inline constexpr int32_t  kWideNumCarrySources     = 3;                    // layers 2, 8, 14 (ratio 2)
inline constexpr int32_t  kWideKvPageTokens        = ds41::kv_layout::kKvPageTokens; // 64
inline constexpr int32_t  kSwaLookupRing           = -1;
inline constexpr int32_t  kSwaLookupInvalid        = -2;

// Dedicated lockstep wire opcodes and flags
inline constexpr uint32_t kWideCtrlMagic           = 0x4453434Du; // "DSCM"
inline constexpr uint32_t kCmdWideForward          = 28u;
inline constexpr uint32_t kCmdWideFinish           = 29u;

// Forward flags (distinct opcode namespace from legacy CMD_FORWARD):
//   bit 0:  sample parameters present (required)
//   bit 1:  enable block sequence parallelism
//   bit 2:  capture DSpark batch taps
//   bit 27: GLP disable (matches kFwdFlagGlpDisable)
inline constexpr uint32_t kWideFwdFlagHasSampleParams = 1u << 0;
inline constexpr uint32_t kWideFwdFlagBlockSp         = 1u << 1;
inline constexpr uint32_t kWideFwdFlagCaptureTaps     = 1u << 2;
inline constexpr uint32_t kWideFwdFlagGlpDisable      = 1u << 27;
inline constexpr uint32_t kWideFwdAllowedFlagsMask =
    kWideFwdFlagHasSampleParams | kWideFwdFlagBlockSp |
    kWideFwdFlagCaptureTaps | kWideFwdFlagGlpDisable;

// Finish flags:
//   bit 0: abort transaction (requires every run's accepted_inputs == 0)
inline constexpr uint32_t kWideFinishFlagAbort        = 1u << 0;
inline constexpr uint32_t kWideFinishAllowedFlagsMask = kWideFinishFlagAbort;

// Exact serialized wire sizes (memcpy-based, zero struct-padding dependence)
inline constexpr size_t kWideBaseHeaderBytes  = 20u; // magic, op, count, flags, prompt_total_len
inline constexpr size_t kWideSeqBytes         = 8u;  // uint64_t seq
inline constexpr size_t kWideHeaderBytes      = kWideBaseHeaderBytes + kWideSeqBytes; // 28 B
inline constexpr size_t kWideSampleWireBytes  = 24u; // seed(8), temp(4), top_p(4), top_k(4), draft_k(4)
inline constexpr size_t kWideForwardRowBytes  = 3u * sizeof(int32_t) + kWideSampleWireBytes; // 36 B
inline constexpr size_t kWideFinishItemBytes  = 2u * sizeof(int32_t); // 8 B

inline constexpr size_t wide_forward_wire_bytes(size_t m) noexcept {
    return kWideHeaderBytes + kWideForwardRowBytes * m;
}
inline constexpr size_t wide_finish_wire_bytes(size_t c) noexcept {
    return kWideHeaderBytes + kWideFinishItemBytes * c;
}

static_assert(wide_forward_wire_bytes(512u) == 18460u, "M=512 forward packet must be 18,460 B");
static_assert(wide_forward_wire_bytes(1024u) == 36892u, "M=1024 forward packet must be 36,892 B");
static_assert(wide_forward_wire_bytes(2048u) == 73756u, "M=2048 forward packet must be 73,756 B");
static_assert(wide_finish_wire_bytes(1u) == 36u, "C=1 finish packet must be 36 B");
static_assert(wide_finish_wire_bytes(128u) == 1052u, "C=128 finish packet must be 1,052 B");
static_assert(wide_forward_wire_bytes(static_cast<size_t>(kWideMaxRows)) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes,
              "CMD_WIDE_FORWARD max payload must fit inside one RDMA control slot");
static_assert(wide_finish_wire_bytes(static_cast<size_t>(kWideMaxRuns)) <= ds41::ctrl::kRdmaCtrlMaxPayloadBytes,
              "CMD_WIDE_FINISH max payload must fit inside one RDMA control slot");

// ============================================================================
// Environment configuration: DS41_WIDE_VERIFY_MAX_M (default 0 = OFF)
// ============================================================================

inline constexpr bool is_valid_wide_max_m(int32_t v) noexcept {
    return v == 0 || v == 256 || v == 384 || v == 512 || v == 768 || v == 1024 || v == 1536 || v == 2048;
}

struct WideVerifyConfig {
    int32_t max_m = 0;

    constexpr bool enabled() const noexcept { return max_m > 0; }

    static constexpr int32_t default_max_m(int world_size) noexcept {
        return (world_size == ds41::kWorldSize) ? kWideMaxRows
             : (world_size == 3)                ? 1024
                                                : 0;
    }

    static WideVerifyConfig parse(const char* raw, bool warn = true, int world_size = ds41::kWorldSize) noexcept {
        WideVerifyConfig cfg{};
        const int32_t def = default_max_m(world_size);
        cfg.max_m = def;
        if (!raw || raw[0] == '\0') return cfg;
        // Strict decimal integer check (no leading/trailing whitespace or junk).
        const char* p = raw;
        if (*p < '0' || *p > '9') {
            if (warn) {
                std::fprintf(stderr,
                             "[ds41_engine] DS41_WIDE_VERIFY_MAX_M='%s' is invalid "
                             "(expected 0, 256, 384, 512, 768, 1024, 1536, or 2048), keeping default %d\n",
                             raw, def);
            }
            return cfg;
        }
        int64_t acc = 0;
        while (*p != '\0') {
            if (*p < '0' || *p > '9') {
                if (warn) {
                    std::fprintf(stderr,
                                 "[ds41_engine] DS41_WIDE_VERIFY_MAX_M='%s' is invalid "
                                 "(expected 0, 256, 384, 512, 768, 1024, 1536, or 2048), keeping default %d\n",
                                 raw, def);
                }
                return cfg;
            }
            acc = acc * 10 + (*p - '0');
            if (acc > kWideMaxRows) {
                if (warn) {
                    std::fprintf(stderr,
                                 "[ds41_engine] DS41_WIDE_VERIFY_MAX_M='%s' is invalid "
                                 "(expected 0, 256, 384, 512, 768, 1024, 1536, or 2048), keeping default %d\n",
                                 raw, def);
                }
                return cfg;
            }
            ++p;
        }
        const int32_t val = static_cast<int32_t>(acc);
        if (!is_valid_wide_max_m(val)) {
            if (warn) {
                std::fprintf(stderr,
                             "[ds41_engine] DS41_WIDE_VERIFY_MAX_M='%s' is invalid "
                             "(expected 0, 256, 384, 512, 768, 1024, 1536, or 2048), keeping default %d\n",
                             raw, def);
            }
            return cfg;
        }
        cfg.max_m = val;
        return cfg;
    }

    static WideVerifyConfig from_env(bool warn = true, int world_size = ds41::kWorldSize) noexcept {
        return parse(std::getenv("DS41_WIDE_VERIFY_MAX_M"), warn, world_size);
    }

    // Unchanged while off so default-OFF startup agreement digest is untouched.
    uint64_t fold_startup_agreement(uint64_t digest) const noexcept {
        if (!enabled()) return digest;
        constexpr uint64_t kFnvPrime = 1099511628211ULL;
        const uint8_t tag[4] = {'W', 'V', '1', 0};
        for (uint8_t b : tag) digest = (digest ^ b) * kFnvPrime;
        const uint32_t m = static_cast<uint32_t>(max_m);
        for (int s = 0; s < 32; s += 8) {
            digest = (digest ^ ((m >> s) & 0xFFu)) * kFnvPrime;
        }
        return digest;
    }
};

// ============================================================================
// Device + host PODs
// ============================================================================

struct WideRun {
    int32_t slot;
    int32_t base;
    int32_t first;
    int32_t count;
    int32_t even_first;
    int32_t keep;
};
static_assert(sizeof(WideRun) == 24u && alignof(WideRun) == 4u &&
              std::is_trivially_copyable_v<WideRun>,
              "WideRun must be a 24-byte 4-byte-aligned trivially copyable POD");

struct WideJournalEntry {
    uint64_t reset_epoch = 0u;
    int32_t  history_len = 0;
    int32_t  old_seq_len = 0;
    int32_t  old_page_counts[kWideNumKvSources]{};
    int32_t  old_comp_lens[kWideNumKvSources]{};
};
static_assert(sizeof(WideJournalEntry) == 48u && alignof(WideJournalEntry) == 8u &&
              std::is_trivially_copyable_v<WideJournalEntry>,
              "WideJournalEntry must be a 48-byte trivially copyable POD");

struct WideWireSampleParams {
    uint64_t seed        = 0u;
    float    temperature = 0.0f;
    float    top_p       = 1.0f;
    int32_t  top_k       = 0;
    int32_t  draft_k     = 0;
};
static_assert(sizeof(WideWireSampleParams) == kWideSampleWireBytes &&
              std::is_trivially_copyable_v<WideWireSampleParams>,
              "WideWireSampleParams must be 24 bytes");

struct WideForwardHeader {
    uint32_t magic            = kWideCtrlMagic;
    uint32_t op               = kCmdWideForward;
    uint32_t count            = 0u;
    uint32_t flags            = kWideFwdFlagHasSampleParams;
    uint32_t prompt_total_len = 0u;
    uint64_t seq              = 0u;
};

struct WideFinishHeader {
    uint32_t magic            = kWideCtrlMagic;
    uint32_t op               = kCmdWideFinish;
    uint32_t count            = 0u;
    uint32_t flags            = 0u;
    uint32_t prompt_total_len = 0u;
    uint64_t seq              = 0u;
};

struct WideFinishItem {
    int32_t slot            = -1;
    int32_t accepted_inputs = 0;
};
static_assert(sizeof(WideFinishItem) == kWideFinishItemBytes &&
              std::is_trivially_copyable_v<WideFinishItem>,
              "WideFinishItem must be 8 bytes");

// ============================================================================
// Exact payload sizing (checked 64-bit arithmetic)
// ============================================================================

DS41_WV_HD int32_t even_count_for_run(int32_t base, int32_t count) noexcept {
    if (base < 0 || count <= 0) return 0;
    const int64_t e = (static_cast<int64_t>(count) + 1 - static_cast<int64_t>(base & 1)) / 2;
    return static_cast<int32_t>(e);
}

inline constexpr uint64_t even_capacity_bound(uint64_t r, uint64_t c) noexcept {
    return (r + c) / 2u;
}

// Incremental device transaction payload per rank:
//   SWA stage:   40 * R * 512 * 2 B         = 40,960 * R
//   Even carry:  3 * E * 512 * 4 * 2 B      = 12,288 * floor((R + C) / 2)
//   WideRun POD: 24 * C B                   = 24 * C
// Returns 0 on invalid/overflowing dimensions.
inline constexpr uint64_t device_payload_bytes(uint64_t r, uint64_t c) noexcept {
    if (r == 0u || c == 0u) return 0u;
    if (r > static_cast<uint64_t>(kWideMaxRows) || c > static_cast<uint64_t>(kWideMaxRuns)) return 0u;
    constexpr uint64_t kSwaBytesPerRow   = static_cast<uint64_t>(kWideNumLayers) *
                                           static_cast<uint64_t>(kWideHeadDim) * 2u; // 40,960
    constexpr uint64_t kCarryBytesPerRec = static_cast<uint64_t>(kWideNumCarrySources) *
                                           static_cast<uint64_t>(kWideHeadDim) * 4u * 2u; // 12,288
    constexpr uint64_t kRunBytes         = sizeof(WideRun); // 24
    const uint64_t e = even_capacity_bound(r, c);
    return kSwaBytesPerRow * r + kCarryBytesPerRec * e + kRunBytes * c;
}

// Host PODs per rank: (48 + 24) * C = 72 * C.
// Leader staging arrays: (4 + 4 + 1) * R proposal + 4 * R output = 13 * R.
inline constexpr uint64_t host_run_journal_bytes(uint64_t c) noexcept {
    if (c == 0u || c > static_cast<uint64_t>(kWideMaxRuns)) return 0u;
    return (sizeof(WideJournalEntry) + sizeof(WideRun)) * c;
}

inline constexpr uint64_t leader_staging_bytes(uint64_t r) noexcept {
    if (r == 0u || r > static_cast<uint64_t>(kWideMaxRows)) return 0u;
    return (sizeof(int32_t) + sizeof(float) + sizeof(int8_t) + sizeof(int32_t)) * r; // 13 * R
}

inline constexpr uint64_t host_payload_bytes(uint64_t r, uint64_t c, bool is_leader = true) noexcept {
    if (r == 0u || c == 0u) return 0u;
    if (r > static_cast<uint64_t>(kWideMaxRows) || c > static_cast<uint64_t>(kWideMaxRuns)) return 0u;
    return host_run_journal_bytes(c) + (is_leader ? leader_staging_bytes(r) : 0u);
}

static_assert(device_payload_bytes(256u, 1u) == 12058648u);
static_assert(device_payload_bytes(512u, 1u) == 24117272u);
static_assert(device_payload_bytes(1024u, 128u) == 49024000u);
static_assert(device_payload_bytes(2048u, 128u) == 97258496u);
static_assert(host_run_journal_bytes(1u) == 72u);
static_assert(leader_staging_bytes(512u) == 6656u);
static_assert(host_payload_bytes(512u, 1u, true) == 6728u);
static_assert(host_payload_bytes(512u, 1u, false) == 72u);
static_assert(host_run_journal_bytes(128u) == 9216u);
static_assert(leader_staging_bytes(1024u) == 13312u);
static_assert(host_payload_bytes(1024u, 128u, true) == 22528u);
static_assert(leader_staging_bytes(2048u) == 26624u);
static_assert(host_payload_bytes(2048u, 128u, true) == 35840u);

// ============================================================================
// Exact staged-SWA, deferred-carry, and paged-KV rollback math (host + device)
// ============================================================================

DS41_WV_HD int32_t swa_window_begin(int32_t query_pos) noexcept {
    if (query_pos < 0) return 0;
    return query_pos >= kWideSwaWindow ? (query_pos - (kWideSwaWindow - 1)) : 0;
}

DS41_WV_HD int32_t swa_ring_slot(int32_t pos) noexcept {
    return pos & kWideSwaMask;
}

// Causal SWA window lookup for a query at `query_pos` attending to `window_tok_pos`:
//   - Returns `first + (window_tok_pos - base)` (>= 0) when `window_tok_pos >= base` (read staged row).
//   - Returns `kSwaLookupRing` (-1) when `window_tok_pos < base` (read untouched live prefix ring).
//   - Returns `kSwaLookupInvalid` (-2) if `window_tok_pos` is outside `[max(0, query_pos - 127), query_pos]`.
DS41_WV_HD int32_t swa_window_lookup(int32_t base, int32_t first,
                                     int32_t query_pos, int32_t window_tok_pos) noexcept {
    if (base < 0 || first < 0 || query_pos < base) return kSwaLookupInvalid;
    const int32_t win_lo = swa_window_begin(query_pos);
    if (window_tok_pos < win_lo || window_tok_pos > query_pos) return kSwaLookupInvalid;
    if (window_tok_pos >= base) return first + (window_tok_pos - base);
    return kSwaLookupRing;
}

// Finish kernel mapping for `grid=(128, 40, C)`:
// Each `tail_idx` in `0..127` maps to `j = run.keep - 1 - tail_idx`.
// When `j >= 0`, copies `stage[L, run.first + j]` to `ring[run.slot, L, (run.base + j) & 127]`.
// Guaranteed collision-free across `tail_idx = 0..127`; writes nothing when `run.keep == 0`.
DS41_WV_HD bool swa_commit_tail(const WideRun& run, int32_t tail_idx,
                                int32_t& stage_row_out, int32_t& ring_pos_out) noexcept {
    if (tail_idx < 0 || tail_idx >= kWideSwaWindow || run.keep <= 0 || run.keep > run.count ||
        run.base < 0 || run.first < 0) {
        return false;
    }
    const int32_t j = run.keep - 1 - tail_idx;
    if (j < 0) return false;
    stage_row_out = run.first + j;
    ring_pos_out  = (run.base + j) & kWideSwaMask;
    return true;
}

// Maps relative row offset `j` in `[0, run.count)` to its staged even-record slot when
// `run.base + j` is an even absolute position; returns -1 for odd positions or invalid `j`.
DS41_WV_HD int32_t even_record_slot(const WideRun& run, int32_t j) noexcept {
    if (j < 0 || j >= run.count || run.base < 0 || run.even_first < 0) return -1;
    if (((run.base + j) & 1) != 0) return -1;
    return run.even_first + (j >> 1);
}

enum class CarryCommitKind : uint8_t {
    kUnchanged          = 0, // keep == 0: touch neither carry payload nor carry_pos
    kPublishEven        = 1, // keep > 0, new_len odd: copy staged (new_len - 1), set carry_pos = new_len - 1
    kClearWithPayload   = 2, // keep > 0, new_len even, new_len - 2 >= base: copy staged (new_len - 2), set carry_pos = -1
    kClearRetainPayload = 3, // keep > 0, new_len even, new_len - 2 < base (keep==1, base odd): retain old payload, set carry_pos = -1
    kInvalid            = 4,
};

struct CarryCommitAction {
    CarryCommitKind kind            = CarryCommitKind::kInvalid;
    int32_t         stage_even_slot = -1;
    int32_t         new_carry_pos   = -1;
    bool            copy_payload    = false;
    bool            write_tag       = false;
};

// Exact carry-state commit action for `keep = run.keep`, `l = run.base + keep`.
// Bit-exact equivalent to serial 1-by-1 carry updates, including dead payload bytes after pair consumption.
DS41_WV_HD CarryCommitAction carry_commit_action(const WideRun& run) noexcept {
    CarryCommitAction act{};
    if (run.base < 0 || run.count <= 0 || run.keep < 0 || run.keep > run.count || run.even_first < 0) {
        return act;
    }
    if (run.keep == 0) {
        act.kind = CarryCommitKind::kUnchanged;
        return act;
    }
    const int64_t l64 = static_cast<int64_t>(run.base) + static_cast<int64_t>(run.keep);
    if (l64 > INT32_MAX) return act;
    const int32_t l = static_cast<int32_t>(l64);
    if ((l & 1) != 0) {
        // Positive odd l => l - 1 is even and >= base (since keep >= 1).
        const int32_t slot = even_record_slot(run, run.keep - 1);
        if (slot < 0) return act;
        act.kind            = CarryCommitKind::kPublishEven;
        act.stage_even_slot = slot;
        act.new_carry_pos   = l - 1;
        act.copy_payload    = true;
        act.write_tag       = true;
        return act;
    }
    // Even l => l - 1 was odd and paired with even position l - 2.
    if (run.keep >= 2) {
        // l - 2 = base + (keep - 2) >= base was produced inside this run.
        const int32_t slot = even_record_slot(run, run.keep - 2);
        if (slot < 0) return act;
        act.kind            = CarryCommitKind::kClearWithPayload;
        act.stage_even_slot = slot;
        act.new_carry_pos   = -1;
        act.copy_payload    = true;
        act.write_tag       = true;
        return act;
    }
    // keep == 1 and l is even => base is odd, so l - 2 = base - 1 was the incoming live carry.
    act.kind            = CarryCommitKind::kClearRetainPayload;
    act.stage_even_slot = -1;
    act.new_carry_pos   = -1;
    act.copy_payload    = false;
    act.write_tag       = true;
    return act;
}

DS41_WV_HD int32_t kv_reserve_start(int32_t base, int32_t ratio) noexcept {
    if (base < 0 || (ratio != 1 && ratio != 2)) return -1;
    return base / ratio;
}

// End compressed entry index: floor((base + count) / ratio), 64-bit checked.
DS41_WV_HD int32_t kv_reserve_end(int32_t base, int32_t count, int32_t ratio) noexcept {
    if (base < 0 || count < 0 || (ratio != 1 && ratio != 2)) return -1;
    const int64_t end64 = (static_cast<int64_t>(base) + static_cast<int64_t>(count)) / ratio;
    if (end64 > INT32_MAX) return -1;
    return static_cast<int32_t>(end64);
}

DS41_WV_HD int32_t kv_keep_entries(int32_t new_len, int32_t ratio) noexcept {
    if (new_len < 0 || (ratio != 1 && ratio != 2)) return -1;
    return new_len / ratio;
}

// Pages to retain on truncate_slot(slot, new_len): ceil(floor(new_len / ratio) / 64).
DS41_WV_HD int32_t kv_keep_pages(int32_t new_len, int32_t ratio) noexcept {
    if (new_len < 0 || (ratio != 1 && ratio != 2)) return -1;
    const int64_t entries = static_cast<int64_t>(new_len) / ratio;
    const int64_t pages = (entries + kWideKvPageTokens - 1) / kWideKvPageTokens;
    if (pages > INT32_MAX) return -1;
    return static_cast<int32_t>(pages);
}

DS41_WV_HD int32_t kv_incremental_pages(int32_t old_pages, int32_t base, int32_t count, int32_t ratio) noexcept {
    if (old_pages < 0) return -1;
    const int32_t end_entries = kv_reserve_end(base, count, ratio);
    if (end_entries < 0) return -1;
    const int64_t end_pages = (static_cast<int64_t>(end_entries) + kWideKvPageTokens - 1) / kWideKvPageTokens;
    if (end_pages > INT32_MAX) return -1;
    const int64_t delta = end_pages - static_cast<int64_t>(old_pages);
    return delta > 0 ? static_cast<int32_t>(delta) : 0;
}

// Exact 4-source incremental compressed KV page demand for a single wide run.
// Returns -1 if any source overflows or has invalid inputs.
inline int32_t kv_run_incremental_pages(
    int32_t base,
    int32_t count,
    const int32_t (&cur_page_counts)[kWideNumKvSources]
) noexcept {
    if (base < 0 || count <= 0) return -1;
    int64_t total = 0;
    for (int s = 0; s < kWideNumKvSources; ++s) {
        const int32_t add = kv_incremental_pages(
            cur_page_counts[s], base, count, ds41::kKvCompressRatios[s]);
        if (add < 0) return -1;
        total += static_cast<int64_t>(add);
        if (total > static_cast<int64_t>(INT32_MAX)) return -1;
    }
    return static_cast<int32_t>(total);
}

// Largest draft count k in [0, max_k] (count = k + 1) whose 4-source incremental compressed KV
// page demand fits within `free_pages`. Returns -1 if even count = 1 (k = 0) cannot fit.
inline int32_t max_wide_k_for_free_kv_pages(
    int32_t base,
    int32_t max_k,
    const int32_t (&cur_page_counts)[kWideNumKvSources],
    int32_t free_pages
) noexcept {
    if (base < 0 || max_k < 0 || max_k >= INT32_MAX || free_pages < 0) return -1;
    const int32_t min_need = kv_run_incremental_pages(base, 1, cur_page_counts);
    if (min_need < 0 || min_need > free_pages) return -1;
    const int32_t full_need = kv_run_incremental_pages(base, max_k + 1, cur_page_counts);
    if (full_need >= 0 && full_need <= free_pages) return max_k;
    int32_t lo = 0;
    int32_t hi = max_k;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo + 1) >> 1);
        const int32_t need = kv_run_incremental_pages(base, mid + 1, cur_page_counts);
        if (need >= 0 && need <= free_pages) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// ============================================================================
// WidePlan builder & strict validator
// ============================================================================

struct WidePlanLimits {
    int32_t wide_cap         = kWideStageAMaxRows;
    int32_t max_batch_tokens = kWideMaxRows;
    int32_t max_runs         = kWideMaxRuns;
    int32_t max_slots        = kWideMaxRuns;
    int32_t vocab_size       = ds41::kVocabSize;
    int32_t model_len        = ds41::kMaxCtx;
    int32_t min_rows         = 1;
};

struct WidePlanCandidate {
    int32_t              slot        = -1;
    int32_t              base        = 0;
    int32_t              last_token  = -1;
    int32_t              model_len   = ds41::kMaxCtx;
    int32_t              max_tokens  = 0;
    int32_t              generated   = 0;
    uint64_t             reset_epoch = 0u;
    const int32_t*       proposals   = nullptr;
    int32_t              proposed_k  = 0;
    WideWireSampleParams sample_params{};
    bool                 ignore_eos  = false;
    int32_t              eos_token   = ds41::kEosTokenId;
};

struct WidePlan {
    std::vector<WideRun>              runs;
    std::vector<uint64_t>             reset_epochs;
    std::vector<int32_t>              row_slots;
    std::vector<int32_t>              row_positions;
    std::vector<int32_t>              row_tokens;
    std::vector<WideWireSampleParams> row_sample_params;
    int32_t                           total_rows         = 0;
    int32_t                           total_even_records = 0;

    void clear() noexcept {
        runs.clear();
        reset_epochs.clear();
        row_slots.clear();
        row_positions.clear();
        row_tokens.clear();
        row_sample_params.clear();
        total_rows = 0;
        total_even_records = 0;
    }
};

// Verify an entire multi-slot WidePlan fits within `free_pages` (mapped free pages under VMM)
// across all 4 compressed KV sources plus per-run COW tail-page demand (`slot_cow_pages[i]` when
// provided, or uniform `cow_tail_pages_per_run` otherwise).
inline bool wide_plan_fits_free_kv_pages(
    const WidePlan& plan,
    const int32_t* slot_cur_page_counts_flat,
    int32_t free_pages,
    int32_t cow_tail_pages_per_run = kWideNumKvSources,
    int32_t* needed_pages_out = nullptr,
    const int32_t* slot_cow_pages = nullptr
) noexcept {
    if (needed_pages_out) *needed_pages_out = 0;
    if (plan.runs.empty() || !slot_cur_page_counts_flat || free_pages < 0 || cow_tail_pages_per_run < 0) {
        return false;
    }
    int64_t total_need = 0;
    for (size_t i = 0; i < plan.runs.size(); ++i) {
        const WideRun& run = plan.runs[i];
        int32_t cur_pages[kWideNumKvSources];
        for (int s = 0; s < kWideNumKvSources; ++s) {
            cur_pages[s] = slot_cur_page_counts_flat[i * static_cast<size_t>(kWideNumKvSources) + static_cast<size_t>(s)];
        }
        const int32_t add = kv_run_incremental_pages(run.base, run.count, cur_pages);
        if (add < 0) return false;
        const int32_t cow = slot_cow_pages ? slot_cow_pages[i] : cow_tail_pages_per_run;
        if (cow < 0) return false;
        total_need += static_cast<int64_t>(add) + static_cast<int64_t>(cow);
        if (total_need > static_cast<int64_t>(INT32_MAX)) return false;
    }
    if (needed_pages_out) *needed_pages_out = static_cast<int32_t>(total_need);
    return total_need <= static_cast<int64_t>(free_pages);
}

namespace detail {

inline void set_err(std::string* err, const char* msg) {
    if (err) *err = msg;
}

inline bool slot_bitmap_test_and_set(uint64_t seen[2], int32_t slot) noexcept {
    if (slot < 0 || slot >= kWideMaxRuns) return false;
    const uint32_t word = static_cast<uint32_t>(slot) >> 6;
    const uint64_t bit  = uint64_t{1} << (static_cast<uint32_t>(slot) & 63u);
    if ((seen[word] & bit) != 0u) return false;
    seen[word] |= bit;
    return true;
}

inline bool sample_params_valid(const WideWireSampleParams& sp) noexcept {
    if (sp.draft_k != 0) return false;
    if (!std::isfinite(sp.temperature) || sp.temperature < 0.0f) return false;
    if (!std::isfinite(sp.top_p) || sp.top_p <= 0.0f || sp.top_p > 1.0f) return false;
    if (sp.top_k < -1) return false;
    return true;
}

template <typename T>
inline void write_pod(uint8_t* dst, size_t& off, const T& val) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(dst + off, &val, sizeof(T));
    off += sizeof(T);
}

template <typename T>
inline void read_pod(const uint8_t* src, size_t& off, T& val) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(&val, src + off, sizeof(T));
    off += sizeof(T);
}

} // namespace detail

// Derives contiguous per-slot runs from SoA row arrays (used by workers decoding CMD_WIDE_FORWARD).
inline bool derive_runs_from_rows(const int32_t* slots, const int32_t* positions,
                                  int32_t total_rows, int32_t max_runs, int32_t max_slots,
                                  int32_t model_len, std::vector<WideRun>& runs_out,
                                  int32_t& total_even_out, std::string* err = nullptr) {
    runs_out.clear();
    total_even_out = 0;
    if (!slots || !positions || total_rows <= 0 || total_rows > kWideMaxRows) {
        detail::set_err(err, "invalid row arrays or row count");
        return false;
    }
    if (max_runs <= 0 || max_runs > kWideMaxRuns || max_slots <= 0 || max_slots > kWideMaxRuns ||
        model_len <= 0 || model_len > ds41::kMaxCtx) {
        detail::set_err(err, "invalid run/slot/model limits");
        return false;
    }

    uint64_t seen[2]{0u, 0u};
    int64_t even_scan = 0;
    int32_t i = 0;
    while (i < total_rows) {
        if (static_cast<int32_t>(runs_out.size()) >= max_runs) {
            detail::set_err(err, "run count exceeds max_runs");
            return false;
        }
        const int32_t slot = slots[i];
        const int32_t base = positions[i];
        if (slot < 0 || slot >= max_slots) {
            detail::set_err(err, "slot out of range");
            return false;
        }
        if (!detail::slot_bitmap_test_and_set(seen, slot)) {
            detail::set_err(err, "duplicate or non-contiguous slot in rows");
            return false;
        }
        if (base < 0 || base >= model_len) {
            detail::set_err(err, "base position out of range");
            return false;
        }
        const int32_t first = i;
        int32_t count = 1;
        ++i;
        while (i < total_rows && slots[i] == slot) {
            const int64_t expected_pos = static_cast<int64_t>(base) + static_cast<int64_t>(count);
            if (expected_pos >= model_len || expected_pos > std::numeric_limits<int32_t>::max() ||
                positions[i] != static_cast<int32_t>(expected_pos)) {
                detail::set_err(err, "non-contiguous or overflowing position within run");
                return false;
            }
            ++count;
            ++i;
        }
        if (static_cast<int64_t>(base) + static_cast<int64_t>(count) > model_len) {
            detail::set_err(err, "run exceeds model_len");
            return false;
        }
        const int32_t e = even_count_for_run(base, count);
        if (even_scan + e > std::numeric_limits<int32_t>::max()) {
            detail::set_err(err, "even record scan overflow");
            return false;
        }
        runs_out.push_back(WideRun{slot, base, first, count, static_cast<int32_t>(even_scan), 0});
        even_scan += e;
    }
    total_even_out = static_cast<int32_t>(even_scan);
    return true;
}

// Strict validator for any WidePlan (built locally or decoded from the wire).
inline bool validate_wide_plan(const WidePlan& plan, const WidePlanLimits& limits,
                               std::string* err = nullptr) {
    if (limits.wide_cap <= 0 || limits.wide_cap > kWideMaxRows ||
        limits.max_batch_tokens <= 0 ||
        limits.max_runs <= 0 || limits.max_runs > kWideMaxRuns ||
        limits.max_slots <= 0 || limits.max_slots > kWideMaxRuns ||
        limits.vocab_size <= 0 || limits.model_len <= 0 || limits.model_len > ds41::kMaxCtx ||
        limits.min_rows <= 0) {
        detail::set_err(err, "invalid WidePlanLimits");
        return false;
    }
    const int32_t effective_row_cap = std::min({limits.wide_cap, limits.max_batch_tokens, kWideMaxRows});
    if (limits.min_rows > effective_row_cap) {
        detail::set_err(err, "min_rows exceeds effective row cap");
        return false;
    }
    const size_t c = plan.runs.size();
    if (c == 0u || c > static_cast<size_t>(std::min(limits.max_runs, kWideMaxRuns))) {
        detail::set_err(err, "run count out of range");
        return false;
    }
    if (!plan.reset_epochs.empty() && plan.reset_epochs.size() != c) {
        detail::set_err(err, "reset_epochs size mismatch");
        return false;
    }
    if (plan.total_rows < limits.min_rows || plan.total_rows > effective_row_cap) {
        detail::set_err(err, "total_rows out of range");
        return false;
    }
    const size_t m = static_cast<size_t>(plan.total_rows);
    if (plan.row_slots.size() != m || plan.row_positions.size() != m ||
        plan.row_tokens.size() != m || plan.row_sample_params.size() != m) {
        detail::set_err(err, "SoA row array size mismatch");
        return false;
    }

    uint64_t seen[2]{0u, 0u};
    int64_t row_scan  = 0;
    int64_t even_scan = 0;

    for (size_t ri = 0; ri < c; ++ri) {
        const WideRun& run = plan.runs[ri];
        if (run.slot < 0 || run.slot >= limits.max_slots) {
            detail::set_err(err, "run slot out of range");
            return false;
        }
        if (!detail::slot_bitmap_test_and_set(seen, run.slot)) {
            detail::set_err(err, "duplicate slot in plan");
            return false;
        }
        if (run.count <= 0) {
            detail::set_err(err, "run count must be positive");
            return false;
        }
        if (run.base < 0 || run.base >= limits.model_len) {
            detail::set_err(err, "run base out of range");
            return false;
        }
        const int64_t end_pos = static_cast<int64_t>(run.base) + static_cast<int64_t>(run.count);
        if (end_pos > limits.model_len || end_pos > std::numeric_limits<int32_t>::max()) {
            detail::set_err(err, "run base + count overflows or exceeds model_len");
            return false;
        }
        if (static_cast<int64_t>(run.first) != row_scan) {
            detail::set_err(err, "run.first does not match exact prefix sum");
            return false;
        }
        if (row_scan + static_cast<int64_t>(run.count) > static_cast<int64_t>(m)) {
            detail::set_err(err, "run rows exceed total_rows");
            return false;
        }
        if (static_cast<int64_t>(run.even_first) != even_scan) {
            detail::set_err(err, "run.even_first does not match exact exclusive scan");
            return false;
        }
        if (run.keep < 0 || run.keep > run.count) {
            detail::set_err(err, "run.keep out of range");
            return false;
        }
        for (int32_t j = 0; j < run.count; ++j) {
            const size_t idx = static_cast<size_t>(run.first + j);
            if (plan.row_slots[idx] != run.slot) {
                detail::set_err(err, "row_slots mismatch with run");
                return false;
            }
            if (plan.row_positions[idx] != run.base + j) {
                detail::set_err(err, "row_positions mismatch with run");
                return false;
            }
            const int32_t tok = plan.row_tokens[idx];
            if (tok < 0 || tok >= limits.vocab_size) {
                detail::set_err(err, "row token out of vocabulary range");
                return false;
            }
            if (!detail::sample_params_valid(plan.row_sample_params[idx])) {
                detail::set_err(err, "invalid row sample parameters");
                return false;
            }
        }
        row_scan  += run.count;
        even_scan += even_count_for_run(run.base, run.count);
    }

    if (row_scan != static_cast<int64_t>(m)) {
        detail::set_err(err, "sum of run counts does not equal total_rows");
        return false;
    }
    if (even_scan != static_cast<int64_t>(plan.total_even_records)) {
        detail::set_err(err, "total_even_records mismatch");
        return false;
    }
    if (static_cast<uint64_t>(even_scan) > even_capacity_bound(m, c)) {
        detail::set_err(err, "total_even_records exceeds (M + C) / 2 bound");
        return false;
    }
    return true;
}

// Builds an immutable slot-major WidePlan from candidate requests, enforcing room >= 1,
// K <= room - 1, EOS proposal trimming (unless ignore_eos), checked 64-bit arithmetic,
// and total row budget sum(1 + K) <= min(wide_cap, max_batch_tokens).
inline bool build_wide_plan(const std::vector<WidePlanCandidate>& candidates,
                            const WidePlanLimits& limits, WidePlan& plan_out,
                            std::string* err = nullptr, bool sort_slot_major = true) {
    plan_out.clear();
    if (limits.wide_cap <= 0 || limits.wide_cap > kWideMaxRows ||
        limits.max_batch_tokens <= 0 ||
        limits.max_runs <= 0 || limits.max_runs > kWideMaxRuns ||
        limits.max_slots <= 0 || limits.max_slots > kWideMaxRuns ||
        limits.vocab_size <= 0 || limits.model_len <= 0 || limits.model_len > ds41::kMaxCtx ||
        limits.min_rows <= 0) {
        detail::set_err(err, "invalid WidePlanLimits");
        return false;
    }
    const size_t c = candidates.size();
    if (c == 0u || c > static_cast<size_t>(std::min(limits.max_runs, kWideMaxRuns))) {
        detail::set_err(err, "candidate count out of range");
        return false;
    }

    std::vector<size_t> order(c);
    for (size_t i = 0; i < c; ++i) order[i] = i;
    if (sort_slot_major) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return candidates[a].slot < candidates[b].slot;
        });
    }

    const int64_t effective_row_cap =
        static_cast<int64_t>(std::min({limits.wide_cap, limits.max_batch_tokens, kWideMaxRows}));
    if (static_cast<int64_t>(c) > effective_row_cap) {
        detail::set_err(err, "candidate count exceeds effective row cap");
        return false;
    }

    uint64_t seen[2]{0u, 0u};
    int64_t running_rows = 0;
    int64_t running_even = 0;

    plan_out.runs.reserve(c);
    plan_out.reset_epochs.reserve(c);

    for (size_t oi = 0; oi < c; ++oi) {
        const WidePlanCandidate& cand = candidates[order[oi]];
        if (cand.slot < 0 || cand.slot >= limits.max_slots) {
            plan_out.clear();
            detail::set_err(err, "candidate slot out of range");
            return false;
        }
        if (!detail::slot_bitmap_test_and_set(seen, cand.slot)) {
            plan_out.clear();
            detail::set_err(err, "duplicate candidate slot");
            return false;
        }
        if (cand.last_token < 0 || cand.last_token >= limits.vocab_size) {
            plan_out.clear();
            detail::set_err(err, "invalid candidate last_token");
            return false;
        }
        const int32_t eff_model_len = std::min(cand.model_len, limits.model_len);
        if (eff_model_len <= 0 || cand.base < 0 || cand.base >= eff_model_len) {
            plan_out.clear();
            detail::set_err(err, "candidate base out of model_len range");
            return false;
        }
        if (cand.generated < 0 || cand.max_tokens <= cand.generated) {
            plan_out.clear();
            detail::set_err(err, "candidate has no remaining max_tokens room");
            return false;
        }
        const int64_t ctx_room = static_cast<int64_t>(eff_model_len) - static_cast<int64_t>(cand.base);
        const int64_t tok_room = static_cast<int64_t>(cand.max_tokens) - static_cast<int64_t>(cand.generated);
        const int64_t room     = std::min(ctx_room, tok_room);
        if (room < 1) {
            plan_out.clear();
            detail::set_err(err, "candidate room < 1");
            return false;
        }
        if (cand.proposed_k < 0 || (cand.proposed_k > 0 && !cand.proposals)) {
            plan_out.clear();
            detail::set_err(err, "invalid candidate proposals");
            return false;
        }
        WideWireSampleParams sp = cand.sample_params;
        sp.draft_k = 0;
        if (!detail::sample_params_valid(sp)) {
            plan_out.clear();
            detail::set_err(err, "invalid candidate sample_params");
            return false;
        }

        // Trim at proposed EOS unless ignore_eos is set: EOS may be emitted by the prior row,
        // but must never be consumed as an input row.
        int64_t k = static_cast<int64_t>(cand.proposed_k);
        if (!cand.ignore_eos) {
            for (int64_t j = 0; j < k; ++j) {
                if (cand.proposals[j] == cand.eos_token) {
                    k = j;
                    break;
                }
            }
        }
        // Cap K <= room - 1.
        if (k > room - 1) k = room - 1;

        const int64_t count64 = 1 + k;
        if (running_rows + count64 > effective_row_cap) {
            plan_out.clear();
            detail::set_err(err, "sum(1 + K) exceeds min(wide_cap, max_batch_tokens)");
            return false;
        }
        if (static_cast<int64_t>(cand.base) + count64 > std::numeric_limits<int32_t>::max()) {
            plan_out.clear();
            detail::set_err(err, "base + count overflows int32");
            return false;
        }

        // Validate proposal vocab before mutating plan rows.
        for (int64_t j = 0; j < k; ++j) {
            if (cand.proposals[j] < 0 || cand.proposals[j] >= limits.vocab_size) {
                plan_out.clear();
                detail::set_err(err, "proposal token out of vocabulary range");
                return false;
            }
        }

        const int32_t first = static_cast<int32_t>(running_rows);
        const int32_t count = static_cast<int32_t>(count64);
        const int32_t ev_first = static_cast<int32_t>(running_even);
        plan_out.runs.push_back(WideRun{cand.slot, cand.base, first, count, ev_first, 0});
        plan_out.reset_epochs.push_back(cand.reset_epoch);

        for (int32_t j = 0; j < count; ++j) {
            plan_out.row_slots.push_back(cand.slot);
            plan_out.row_positions.push_back(cand.base + j);
            plan_out.row_tokens.push_back(j == 0 ? cand.last_token : cand.proposals[j - 1]);
            plan_out.row_sample_params.push_back(sp);
        }

        running_rows += count64;
        running_even += even_count_for_run(cand.base, count);
    }

    plan_out.total_rows         = static_cast<int32_t>(running_rows);
    plan_out.total_even_records = static_cast<int32_t>(running_even);

    if (!validate_wide_plan(plan_out, limits, err)) {
        plan_out.clear();
        return false;
    }
    return true;
}

// ============================================================================
// Exact memcpy-based Wire Codec (CMD_WIDE_FORWARD = 27, CMD_WIDE_FINISH = 28)
// ============================================================================

inline bool encode_wide_forward_header(const WideForwardHeader& hdr, uint8_t* dst,
                                       size_t dst_cap, size_t* out_written = nullptr) noexcept {
    if (out_written) *out_written = 0u;
    if (!dst || dst_cap < kWideHeaderBytes) return false;
    if (hdr.magic != kWideCtrlMagic || hdr.op != kCmdWideForward) return false;
    if (hdr.count == 0u || hdr.count > static_cast<uint32_t>(kWideMaxRows)) return false;
    if (hdr.prompt_total_len != 0u) return false;
    if ((hdr.flags & kWideFwdFlagHasSampleParams) == 0u) return false;
    if ((hdr.flags & ~kWideFwdAllowedFlagsMask) != 0u) return false;

    size_t off = 0u;
    detail::write_pod(dst, off, hdr.magic);
    detail::write_pod(dst, off, hdr.op);
    detail::write_pod(dst, off, hdr.count);
    detail::write_pod(dst, off, hdr.flags);
    detail::write_pod(dst, off, hdr.prompt_total_len);
    detail::write_pod(dst, off, hdr.seq);
    if (out_written) *out_written = off;
    return off == kWideHeaderBytes;
}

inline bool decode_wide_forward_header(const uint8_t* src, size_t src_len,
                                       WideForwardHeader& out,
                                       uint64_t expected_seq = 0u,
                                       bool require_exact_seq = false,
                                       bool reject_stale_seq = false) noexcept {
    out = {};
    if (!src || src_len < kWideHeaderBytes) return false;

    size_t off = 0u;
    detail::read_pod(src, off, out.magic);
    detail::read_pod(src, off, out.op);
    detail::read_pod(src, off, out.count);
    detail::read_pod(src, off, out.flags);
    detail::read_pod(src, off, out.prompt_total_len);
    detail::read_pod(src, off, out.seq);

    if (out.magic != kWideCtrlMagic || out.op != kCmdWideForward) return false;
    if (out.count == 0u || out.count > static_cast<uint32_t>(kWideMaxRows)) return false;
    if (out.prompt_total_len != 0u) return false;
    if ((out.flags & kWideFwdFlagHasSampleParams) == 0u) return false;
    if ((out.flags & ~kWideFwdAllowedFlagsMask) != 0u) return false;
    if (require_exact_seq && out.seq != expected_seq) return false;
    if (reject_stale_seq && out.seq <= expected_seq) return false;
    return true;
}

inline bool encode_wide_forward(const WidePlan& plan, uint64_t seq, uint32_t flags,
                                uint8_t* dst, size_t dst_cap, size_t* out_written = nullptr) noexcept {
    if (out_written) *out_written = 0u;
    if (plan.total_rows <= 0 || plan.total_rows > kWideMaxRows) return false;
    const size_t m = static_cast<size_t>(plan.total_rows);
    if (plan.row_slots.size() != m || plan.row_positions.size() != m ||
        plan.row_tokens.size() != m || plan.row_sample_params.size() != m) {
        return false;
    }
    const size_t total_bytes = wide_forward_wire_bytes(m);
    if (!dst || dst_cap < total_bytes || total_bytes > ds41::ctrl::kRdmaCtrlMaxPayloadBytes) return false;

    WideForwardHeader hdr{};
    hdr.magic            = kWideCtrlMagic;
    hdr.op               = kCmdWideForward;
    hdr.count            = static_cast<uint32_t>(m);
    hdr.flags            = flags;
    hdr.prompt_total_len = 0u;
    hdr.seq              = seq;

    size_t hdr_written = 0u;
    if (!encode_wide_forward_header(hdr, dst, dst_cap, &hdr_written)) return false;
    size_t off = hdr_written;

    for (size_t i = 0; i < m; ++i) {
        if (!detail::sample_params_valid(plan.row_sample_params[i])) return false;
    }

    const size_t arr_bytes = m * sizeof(int32_t);
    std::memcpy(dst + off, plan.row_slots.data(), arr_bytes);     off += arr_bytes;
    std::memcpy(dst + off, plan.row_positions.data(), arr_bytes); off += arr_bytes;
    std::memcpy(dst + off, plan.row_tokens.data(), arr_bytes);    off += arr_bytes;

    for (size_t i = 0; i < m; ++i) {
        const WideWireSampleParams& sp = plan.row_sample_params[i];
        detail::write_pod(dst, off, sp.seed);
        detail::write_pod(dst, off, sp.temperature);
        detail::write_pod(dst, off, sp.top_p);
        detail::write_pod(dst, off, sp.top_k);
        detail::write_pod(dst, off, sp.draft_k);
    }

    if (out_written) *out_written = off;
    return off == total_bytes;
}

inline bool encode_wide_forward(const WidePlan& plan, uint64_t seq, uint32_t flags,
                                std::vector<uint8_t>& out) {
    out.clear();
    if (plan.total_rows <= 0 || plan.total_rows > kWideMaxRows) return false;
    const size_t total_bytes = wide_forward_wire_bytes(static_cast<size_t>(plan.total_rows));
    out.resize(total_bytes);
    size_t written = 0u;
    if (!encode_wide_forward(plan, seq, flags, out.data(), out.size(), &written) ||
        written != total_bytes) {
        out.clear();
        return false;
    }
    return true;
}

inline bool decode_wide_forward(const uint8_t* src, size_t src_len,
                                const WidePlanLimits& limits,
                                WideForwardHeader& hdr_out, WidePlan& plan_out,
                                uint64_t expected_seq = 0u,
                                bool require_exact_seq = false,
                                bool reject_stale_seq = false,
                                std::string* err = nullptr) {
    hdr_out = {};
    plan_out.clear();
    if (!decode_wide_forward_header(src, src_len, hdr_out, expected_seq,
                                    require_exact_seq, reject_stale_seq)) {
        detail::set_err(err, "invalid or truncated CMD_WIDE_FORWARD header");
        return false;
    }
    const size_t m = static_cast<size_t>(hdr_out.count);
    const size_t expected_bytes = wide_forward_wire_bytes(m);
    if (src_len != expected_bytes) {
        detail::set_err(err, "CMD_WIDE_FORWARD packet length mismatch");
        return false;
    }

    size_t off = kWideHeaderBytes;
    const size_t arr_bytes = m * sizeof(int32_t);
    plan_out.row_slots.resize(m);
    plan_out.row_positions.resize(m);
    plan_out.row_tokens.resize(m);
    plan_out.row_sample_params.resize(m);

    std::memcpy(plan_out.row_slots.data(), src + off, arr_bytes);     off += arr_bytes;
    std::memcpy(plan_out.row_positions.data(), src + off, arr_bytes); off += arr_bytes;
    std::memcpy(plan_out.row_tokens.data(), src + off, arr_bytes);    off += arr_bytes;

    for (size_t i = 0; i < m; ++i) {
        WideWireSampleParams sp{};
        detail::read_pod(src, off, sp.seed);
        detail::read_pod(src, off, sp.temperature);
        detail::read_pod(src, off, sp.top_p);
        detail::read_pod(src, off, sp.top_k);
        detail::read_pod(src, off, sp.draft_k);
        if (!detail::sample_params_valid(sp)) {
            plan_out.clear();
            detail::set_err(err, "invalid WireSampleParams on wire");
            return false;
        }
        plan_out.row_sample_params[i] = sp;
    }

    plan_out.total_rows = static_cast<int32_t>(m);
    if (!derive_runs_from_rows(plan_out.row_slots.data(), plan_out.row_positions.data(),
                               plan_out.total_rows, limits.max_runs, limits.max_slots,
                               limits.model_len, plan_out.runs, plan_out.total_even_records, err)) {
        plan_out.clear();
        return false;
    }
    if (!validate_wide_plan(plan_out, limits, err)) {
        plan_out.clear();
        return false;
    }
    return true;
}

inline bool encode_wide_finish(uint64_t seq, uint32_t flags,
                               const WideFinishItem* items, size_t count,
                               uint8_t* dst, size_t dst_cap, size_t* out_written = nullptr) noexcept {
    if (out_written) *out_written = 0u;
    if (!items || count == 0u || count > static_cast<size_t>(kWideMaxRuns)) return false;
    if ((flags & ~kWideFinishAllowedFlagsMask) != 0u) return false;
    const size_t total_bytes = wide_finish_wire_bytes(count);
    if (!dst || dst_cap < total_bytes || total_bytes > ds41::ctrl::kRdmaCtrlMaxPayloadBytes) return false;

    const bool is_abort = (flags & kWideFinishFlagAbort) != 0u;
    uint64_t seen[2]{0u, 0u};
    for (size_t i = 0; i < count; ++i) {
        if (!detail::slot_bitmap_test_and_set(seen, items[i].slot)) return false;
        if (items[i].accepted_inputs < 0 || items[i].accepted_inputs > kWideMaxRows) return false;
        if (is_abort && items[i].accepted_inputs != 0) return false;
    }

    const uint32_t magic            = kWideCtrlMagic;
    const uint32_t op               = kCmdWideFinish;
    const uint32_t wire_count       = static_cast<uint32_t>(count);
    const uint32_t prompt_total_len = 0u;

    size_t off = 0u;
    detail::write_pod(dst, off, magic);
    detail::write_pod(dst, off, op);
    detail::write_pod(dst, off, wire_count);
    detail::write_pod(dst, off, flags);
    detail::write_pod(dst, off, prompt_total_len);
    detail::write_pod(dst, off, seq);

    for (size_t i = 0; i < count; ++i) {
        detail::write_pod(dst, off, items[i].slot);
        detail::write_pod(dst, off, items[i].accepted_inputs);
    }

    if (out_written) *out_written = off;
    return off == total_bytes;
}

inline bool encode_wide_finish(uint64_t seq, uint32_t flags,
                               const WideFinishItem* items, size_t count,
                               std::vector<uint8_t>& out) {
    out.clear();
    if (!items || count == 0u || count > static_cast<size_t>(kWideMaxRuns)) return false;
    const size_t total_bytes = wide_finish_wire_bytes(count);
    out.resize(total_bytes);
    size_t written = 0u;
    if (!encode_wide_finish(seq, flags, items, count, out.data(), out.size(), &written) ||
        written != total_bytes) {
        out.clear();
        return false;
    }
    return true;
}

inline bool decode_wide_finish(const uint8_t* src, size_t src_len,
                               WideFinishHeader& hdr_out,
                               std::vector<WideFinishItem>& items_out,
                               const WidePlan* pending_plan = nullptr,
                               uint64_t expected_seq = 0u,
                               bool require_exact_seq = false,
                               std::string* err = nullptr) {
    hdr_out = {};
    items_out.clear();
    if (!src || src_len < kWideHeaderBytes) {
        detail::set_err(err, "truncated CMD_WIDE_FINISH header");
        return false;
    }

    size_t off = 0u;
    detail::read_pod(src, off, hdr_out.magic);
    detail::read_pod(src, off, hdr_out.op);
    detail::read_pod(src, off, hdr_out.count);
    detail::read_pod(src, off, hdr_out.flags);
    detail::read_pod(src, off, hdr_out.prompt_total_len);
    detail::read_pod(src, off, hdr_out.seq);

    if (hdr_out.magic != kWideCtrlMagic || hdr_out.op != kCmdWideFinish) {
        detail::set_err(err, "bad CMD_WIDE_FINISH magic or opcode");
        return false;
    }
    if (hdr_out.count == 0u || hdr_out.count > static_cast<uint32_t>(kWideMaxRuns)) {
        detail::set_err(err, "CMD_WIDE_FINISH run count out of range");
        return false;
    }
    if (hdr_out.prompt_total_len != 0u) {
        detail::set_err(err, "CMD_WIDE_FINISH prompt_total_len must be zero");
        return false;
    }
    if ((hdr_out.flags & ~kWideFinishAllowedFlagsMask) != 0u) {
        detail::set_err(err, "unknown CMD_WIDE_FINISH flags");
        return false;
    }
    if (require_exact_seq && hdr_out.seq != expected_seq) {
        detail::set_err(err, "stale or mismatched CMD_WIDE_FINISH sequence");
        return false;
    }

    const size_t c = static_cast<size_t>(hdr_out.count);
    const size_t expected_bytes = wide_finish_wire_bytes(c);
    if (src_len != expected_bytes) {
        detail::set_err(err, "CMD_WIDE_FINISH packet length mismatch");
        return false;
    }

    if (pending_plan && pending_plan->runs.size() != c) {
        detail::set_err(err, "CMD_WIDE_FINISH count does not match pending plan");
        return false;
    }

    const bool is_abort = (hdr_out.flags & kWideFinishFlagAbort) != 0u;
    uint64_t seen[2]{0u, 0u};
    items_out.resize(c);
    for (size_t i = 0; i < c; ++i) {
        WideFinishItem item{};
        detail::read_pod(src, off, item.slot);
        detail::read_pod(src, off, item.accepted_inputs);
        if (!detail::slot_bitmap_test_and_set(seen, item.slot)) {
            items_out.clear();
            detail::set_err(err, "duplicate or out-of-range slot in CMD_WIDE_FINISH");
            return false;
        }
        if (item.accepted_inputs < 0 || item.accepted_inputs > kWideMaxRows) {
            items_out.clear();
            detail::set_err(err, "accepted_inputs out of range");
            return false;
        }
        if (is_abort && item.accepted_inputs != 0) {
            items_out.clear();
            detail::set_err(err, "abort finish must have zero accepted_inputs for every run");
            return false;
        }
        if (pending_plan) {
            const WideRun& run = pending_plan->runs[i];
            if (item.slot != run.slot) {
                items_out.clear();
                detail::set_err(err, "CMD_WIDE_FINISH slot order does not match pending plan");
                return false;
            }
            if (item.accepted_inputs > run.count) {
                items_out.clear();
                detail::set_err(err, "CMD_WIDE_FINISH accepted_inputs exceeds run.count");
                return false;
            }
        }
        items_out[i] = item;
    }
    return true;
}

// ============================================================================
// Exact linear acceptance evaluator (reachability order)
// ============================================================================

enum class WideStopReason : uint8_t {
    kNone         = 0,
    kEos          = 1,
    kGrammar      = 2,
    kStopSequence = 3,
    kMaxTokens    = 4,
    kModelLen     = 5,
    kCancelled    = 6,
    kFault        = 7,
};

struct WideAcceptInput {
    int32_t        base                 = 0;
    int32_t        count                = 0; // 1 + K
    int32_t        generated            = 0;
    int32_t        max_tokens           = 0;
    int32_t        model_len            = ds41::kMaxCtx;
    int32_t        vocab_size           = ds41::kVocabSize;
    int32_t        eos_token            = ds41::kEosTokenId;
    bool           ignore_eos           = false;
    bool           cancelled            = false;
    int32_t        cancel_after_emitted = -1; // >= 0: cancel after emitting this many tokens
    const int32_t* proposals            = nullptr; // length count - 1
    const int32_t* draws                = nullptr; // length count
    const uint8_t* row_faulted          = nullptr; // optional, length count
    const uint8_t* row_grammar_done     = nullptr; // optional, length count
    const uint8_t* row_stop_hit         = nullptr; // optional, length count
};

struct WideAcceptResult {
    int32_t              keep              = 0; // accepted input rows to commit: first .. first + keep - 1
    int32_t              matched_proposals = 0; // matched drafts in 0..K
    int32_t              next_root         = -1; // last emitted token (outside KV), -1 if none
    int32_t              next_seq_len      = 0; // base + keep
    int32_t              fault_row         = -1; // first reachable faulted row, -1 if healthy
    bool                 stopped           = false;
    bool                 all_matched_bonus = false;
    WideStopReason       stop_reason       = WideStopReason::kNone;
    std::vector<int32_t> emitted;
};

// Evaluates finalized target draws y[0..K] against proposals p[0..K-1] in strict reachability
// order. Never inspects or faults on an unreachable rejected/post-stop row.
// On a reachable numerical fault, quarantines the pass (keep = 0, emitted cleared, fault_row = j).
inline WideAcceptResult evaluate_wide_acceptance(const WideAcceptInput& in) {
    WideAcceptResult out{};
    out.next_seq_len = in.base;

    if (in.count <= 0 || in.base < 0 || in.vocab_size <= 0 || !in.draws ||
        (in.count > 1 && !in.proposals)) {
        out.fault_row   = 0;
        out.stopped     = true;
        out.stop_reason = WideStopReason::kFault;
        return out;
    }

    if (in.cancelled || in.cancel_after_emitted == 0) {
        out.stopped     = true;
        out.stop_reason = WideStopReason::kCancelled;
        return out;
    }

    const int32_t k = in.count - 1;
    out.emitted.reserve(static_cast<size_t>(in.count));

    for (int32_t j = 0; j < in.count; ++j) {
        // Validate reachability-ordered fault BEFORE emitting or matching.
        const bool bad_row = (in.row_faulted && in.row_faulted[j] != 0u) ||
                             in.draws[j] < 0 || in.draws[j] >= in.vocab_size;
        if (bad_row) {
            out.emitted.clear();
            out.keep              = 0;
            out.matched_proposals = 0;
            out.next_root         = -1;
            out.next_seq_len      = in.base;
            out.fault_row         = j;
            out.stopped           = true;
            out.all_matched_bonus = false;
            out.stop_reason       = WideStopReason::kFault;
            return out;
        }

        const int32_t tok = in.draws[j];
        out.emitted.push_back(tok);
        out.keep         = j + 1;
        out.next_root    = tok;
        out.next_seq_len = in.base + out.keep;

        // Check stop conditions on this emitted token before advancing to row j + 1.
        if (!in.ignore_eos && tok == in.eos_token) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kEos;
            if (j == k) out.all_matched_bonus = true;
            break;
        }
        if (in.row_grammar_done && in.row_grammar_done[j] != 0u) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kGrammar;
            if (j == k) out.all_matched_bonus = true;
            break;
        }
        if (in.row_stop_hit && in.row_stop_hit[j] != 0u) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kStopSequence;
            if (j == k) out.all_matched_bonus = true;
            break;
        }
        if (static_cast<int64_t>(in.generated) + static_cast<int64_t>(out.keep) >=
            static_cast<int64_t>(in.max_tokens)) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kMaxTokens;
            if (j == k) out.all_matched_bonus = true;
            break;
        }
        if (static_cast<int64_t>(out.next_seq_len) >= static_cast<int64_t>(in.model_len)) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kModelLen;
            if (j == k) out.all_matched_bonus = true;
            break;
        }
        if (in.cancel_after_emitted > 0 && out.keep >= in.cancel_after_emitted) {
            out.stopped     = true;
            out.stop_reason = WideStopReason::kCancelled;
            if (j == k) out.all_matched_bonus = true;
            break;
        }

        if (j < k) {
            if (tok == in.proposals[j]) {
                ++out.matched_proposals;
            } else {
                // First mismatch: correction token emitted, all subsequent rows unreachable.
                break;
            }
        } else {
            out.all_matched_bonus = true;
        }
    }

    return out;
}

// ============================================================================
// Stage B: Multi-slot fair water-filling budget & batch acceptance
// ============================================================================

// Deterministic water-filling allocation of `max_rows` across `B` eligible slots:
//   - Reserves 1 root row per slot (`max_rows >= B` required).
//   - Every slot `i` has available draft capacity `avail[i] = clamp(min(raw_k[i], room_k[i]), 0, max_rows - B)`.
//   - Unsatisfied slots share remaining draft budget evenly (with +1 remainder in stable index order),
//     so 16x200 @ 1024 -> 16x63 (1,024 rows), 64x100 @ 1024 -> 64x15 (1,024 rows), and mixed short/long
//     copy workloads utilize 100% of `max_rows` with zero wasted rows.
inline bool allocate_wide_draft_budget(
    const std::vector<int32_t>& raw_k,
    const std::vector<int32_t>& room_k,
    int32_t max_rows,
    std::vector<int32_t>& out_k,
    int32_t* out_total_rows = nullptr,
    int32_t* out_total_drafts = nullptr
) {
    out_k.clear();
    if (out_total_rows) *out_total_rows = 0;
    if (out_total_drafts) *out_total_drafts = 0;
    const size_t B = raw_k.size();
    if (B == 0u || B != room_k.size() || max_rows <= 0 || static_cast<size_t>(max_rows) < B) {
        return false;
    }

    const int32_t draft_budget = max_rows - static_cast<int32_t>(B);
    std::vector<int32_t> avail(B, 0);
    int64_t avail_sum = 0;
    for (size_t i = 0; i < B; ++i) {
        int32_t a = std::min(raw_k[i], room_k[i]);
        if (a < 0) a = 0;
        if (a > draft_budget) a = draft_budget;
        avail[i] = a;
        avail_sum += a;
    }

    out_k.assign(B, 0);
    if (avail_sum <= static_cast<int64_t>(draft_budget)) {
        out_k = avail;
        if (out_total_drafts) *out_total_drafts = static_cast<int32_t>(avail_sum);
        if (out_total_rows) *out_total_rows = static_cast<int32_t>(B) + static_cast<int32_t>(avail_sum);
        return true;
    }

    int32_t remaining = draft_budget;
    std::vector<uint8_t> done(B, 0u);
    size_t active = 0u;
    for (size_t i = 0; i < B; ++i) {
        if (avail[i] == 0) done[i] = 1u;
        else ++active;
    }

    while (remaining > 0 && active > 0u) {
        const int32_t share = remaining / static_cast<int32_t>(active);
        if (share == 0) {
            for (size_t i = 0; i < B && remaining > 0; ++i) {
                if (!done[i] && out_k[i] < avail[i]) {
                    ++out_k[i];
                    --remaining;
                    if (out_k[i] == avail[i]) {
                        done[i] = 1u;
                        --active;
                    }
                }
            }
            break;
        }
        bool any_capped = false;
        for (size_t i = 0; i < B; ++i) {
            if (done[i]) continue;
            const int32_t need = avail[i] - out_k[i];
            if (need <= share) {
                out_k[i] += need;
                remaining -= need;
                done[i] = 1u;
                --active;
                any_capped = true;
            }
        }
        if (!any_capped) {
            for (size_t i = 0; i < B; ++i) {
                if (done[i]) continue;
                out_k[i] += share;
                remaining -= share;
            }
            for (size_t i = 0; i < B && remaining > 0; ++i) {
                if (!done[i] && out_k[i] < avail[i]) {
                    ++out_k[i];
                    --remaining;
                    if (out_k[i] == avail[i]) {
                        done[i] = 1u;
                        --active;
                    }
                }
            }
            break;
        }
    }

    int32_t total_drafts = 0;
    for (int32_t k : out_k) total_drafts += k;
    if (out_total_drafts) *out_total_drafts = total_drafts;
    if (out_total_rows) *out_total_rows = static_cast<int32_t>(B) + total_drafts;
    return true;
}

struct WideBatchSlotMeta {
    int32_t generated   = 0;
    int32_t max_tokens  = 0;
    int32_t model_len   = ds41::kMaxCtx;
    int32_t vocab_size  = ds41::kVocabSize;
    int32_t eos_token   = ds41::kEosTokenId;
    bool    ignore_eos  = false;
    bool    cancelled   = false;
};

struct WideBatchAcceptResult {
    std::vector<WideAcceptResult> results;
    std::vector<WideFinishItem>   finish_items;
    int32_t total_emitted   = 0;
    int32_t faulted_runs    = 0;
    int32_t cancelled_runs  = 0;
    bool    batch_all_abort = false;
};

// Evaluate linear acceptance independently for every run in a multi-slot WidePlan.
// A reachable fault or cancellation on slot i sets ONLY finish_items[i].accepted_inputs = 0
// so all healthy peer slots commit their exact accepted prefixes atomically; `batch_all_abort`
// is set true only when EVERY run in the batch aborted.
inline WideBatchAcceptResult evaluate_wide_batch_acceptance(
    const WidePlan& plan,
    const std::vector<WideBatchSlotMeta>& slot_meta,
    const int32_t* draws,
    const uint8_t* row_faulted
) {
    WideBatchAcceptResult out{};
    const size_t C = plan.runs.size();
    if (C == 0u || slot_meta.size() != C || !draws) {
        out.batch_all_abort = true;
        return out;
    }
    out.results.resize(C);
    out.finish_items.resize(C);

    size_t aborted_runs = 0u;
    for (size_t i = 0; i < C; ++i) {
        const WideRun& run = plan.runs[i];
        const WideBatchSlotMeta& meta = slot_meta[i];
        WideAcceptInput ain{};
        ain.base        = run.base;
        ain.count       = run.count;
        ain.generated   = meta.generated;
        ain.max_tokens  = meta.max_tokens;
        ain.model_len   = meta.model_len;
        ain.vocab_size  = meta.vocab_size;
        ain.eos_token   = meta.eos_token;
        ain.ignore_eos  = meta.ignore_eos;
        ain.cancelled   = meta.cancelled;
        ain.proposals   = (run.count > 1) ? (plan.row_tokens.data() + run.first + 1) : nullptr;
        ain.draws       = draws + run.first;
        ain.row_faulted = row_faulted ? (row_faulted + run.first) : nullptr;

        out.results[i] = evaluate_wide_acceptance(ain);
        const bool run_aborted =
            (out.results[i].stop_reason == WideStopReason::kFault) ||
            (out.results[i].stop_reason == WideStopReason::kCancelled);
        if (out.results[i].stop_reason == WideStopReason::kFault) ++out.faulted_runs;
        if (out.results[i].stop_reason == WideStopReason::kCancelled) ++out.cancelled_runs;
        if (run_aborted) ++aborted_runs;

        out.finish_items[i] = WideFinishItem{run.slot, run_aborted ? 0 : out.results[i].keep};
        if (!run_aborted) {
            out.total_emitted += static_cast<int32_t>(out.results[i].emitted.size());
        }
    }
    out.batch_all_abort = (aborted_runs == C);
    return out;
}

// ============================================================================
// RC2-3: Selective Wide-Verify Admission & Batched DSpark Window Commit
// ============================================================================

inline constexpr int32_t kWideOrdinarySlotDraftCap       = 15;  // ordinary decode/copy max K per slot
inline constexpr int32_t kWideSinglePassMinExtraDrafts   = 64;  // min extra drafts above ordinary for 1-pass wide
inline constexpr int32_t kWideSplitSubwaveMinExtraDrafts = 128; // min extra drafts above ordinary for 2-subwave split
inline constexpr int32_t kWideNeuralOppDraftsPerSlot     = 2;   // conservative neural draft opportunity per non-copy slot
inline constexpr size_t  kWideWholeWaveMaxNonCopySlots   = 4u;  // fold <=4 non-copy slots into 1-pass wide

struct WideAdmissionInput {
    int32_t              wide_max_m           = 0;
    int32_t              wide_run_cap         = 0;
    int32_t              ordinary_row_cap     = kWideMinProdRows - 1;
    std::vector<uint8_t> eligible;              // [B]: 1 = wide-eligible, 0 = ineligible (grammar/vision/etc.)
    std::vector<int32_t> raw_k;                 // [B]: copy proposal length (0 for ineligible)
    std::vector<int32_t> room_k;                // [B]: room - 1 available (0 for ineligible)
    std::vector<double>  expected_k;            // optional [B]: calibrated expected accepted drafts (rate gate bypassed when empty)
    int32_t              ordinary_graph_max_m = 0; // max M with CUDA-graphed ordinary decode (rate gate active only when > 192)
    int32_t              ordinary_copy_cap    = 0; // max per-slot copy drafts in multi-slot ordinary decode (0 = neural only)
};

// Modeled GB10 TP4 graphed ordinary vs eager Wide-Verify step latency (ms) for multi-slot
// admission gating when Active-128 graphed decode (`ordinary_graph_max_m > 192`) is available.
inline constexpr double est_ordinary_graph_step_ms(int32_t rows) noexcept {
    if (rows <= 1) return 19.4;
    if (rows <= 8) return 19.4 + (36.7 - 19.4) * static_cast<double>(rows - 1) / 7.0;
    if (rows <= 16) return 36.7 + (53.8 - 36.7) * static_cast<double>(rows - 8) / 8.0;
    if (rows <= 32) return 53.8 + (84.3 - 53.8) * static_cast<double>(rows - 16) / 16.0;
    if (rows <= 64) return 84.3 + (120.3 - 84.3) * static_cast<double>(rows - 32) / 32.0;
    if (rows <= 128) return 120.3 + 50.7 * static_cast<double>(rows - 64) / 64.0;
    if (rows <= 192) return 171.0 + 51.7 * static_cast<double>(rows - 128) / 64.0;
    return 222.7 + 0.45 * static_cast<double>(rows - 192);
}

inline constexpr double est_wide_eager_step_ms(int32_t rows) noexcept {
    return 320.0 + 0.22 * static_cast<double>(rows > 0 ? rows : 0);
}

// Multi-slot expected throughput-rate check against unified graphed Active-128 ordinary decode.
// Only engages when B >= 2, min(ordinary_row_cap, ordinary_graph_max_m) > 192, and expected_k is
// provided (size == B), preventing eager Wide-Verify (or a 2-subwave Wide + Ordinary split) from
// regressing waves where graphed M<=512 delivers higher expected tokens/ms.
inline bool wide_admission_rate_profitable(
    const WideAdmissionInput& in,
    const std::vector<size_t>& chosen,
    const std::vector<int32_t>& alloc,
    int32_t planned_rows
) noexcept {
    const size_t B = in.eligible.size();
    const int32_t eff_ord_cap = std::min(in.ordinary_row_cap, in.ordinary_graph_max_m);
    if (B <= 1u || eff_ord_cap <= kWideMinProdRows - 1 || in.expected_k.size() != B) {
        return true;
    }
    if (chosen.empty() || chosen.size() != alloc.size() || planned_rows <= 0) return false;

    const auto slot_exp = [&](size_t idx, int32_t cap_k) noexcept -> double {
        if (cap_k <= 0) return 0.0;
        const double raw = in.expected_k[idx];
        const double ek = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
        return std::min(static_cast<double>(cap_k), ek);
    };

    // Baseline: single unified graphed ordinary pass across all B slots (up to eff_ord_cap).
    const int32_t ord_budget = std::max<int32_t>(0, eff_ord_cap - static_cast<int32_t>(B));
    const int32_t ord_per_slot = std::min<int32_t>(
        kWideOrdinarySlotDraftCap, ord_budget / static_cast<int32_t>(B));
    const int32_t ord_copy_cap = std::min<int32_t>(
        std::max<int32_t>(0, in.ordinary_copy_cap), ord_per_slot);
    const int32_t ord_non_copy_cap = std::min<int32_t>(3, ord_per_slot);
    int32_t m_ord_all = static_cast<int32_t>(B);
    double  e_ord_all = static_cast<double>(B);
    for (size_t i = 0; i < B; ++i) {
        if (in.eligible[i] == 0u) {
            // Ineligible slots leave room_k[i] == 0 in the engine, but still receive neural drafts.
            const int32_t take = ord_non_copy_cap;
            m_ord_all += take;
            e_ord_all += std::min(static_cast<double>(take), 2.2);
        } else {
            const int32_t rm = std::max<int32_t>(0, in.room_k[i]);
            if (in.raw_k[i] > 0 && ord_copy_cap > 0) {
                const int32_t take = std::min({in.raw_k[i], rm, ord_copy_cap});
                m_ord_all += take;
                e_ord_all += slot_exp(i, take);
            } else {
                const int32_t take = std::min<int32_t>(ord_non_copy_cap, rm);
                m_ord_all += take;
                e_ord_all += std::min(static_cast<double>(take), 2.2);
            }
        }
    }
    m_ord_all = std::min(m_ord_all, eff_ord_cap);
    const double rate_ord_all = e_ord_all / est_ordinary_graph_step_ms(m_ord_all);

    // Candidate: Wide-Verify pass (+ same-step ordinary subwave if split).
    double e_total = static_cast<double>(chosen.size());
    for (size_t j = 0; j < chosen.size(); ++j) {
        e_total += slot_exp(chosen[j], alloc[j]);
    }
    double t_total = est_wide_eager_step_ms(planned_rows);
    const bool is_split = chosen.size() < B;
    if (is_split) {
        const int32_t RB = static_cast<int32_t>(B - chosen.size());
        const int32_t rem_per = std::min<int32_t>(
            kWideOrdinarySlotDraftCap,
            std::max<int32_t>(0, eff_ord_cap - RB) / RB);
        const int32_t rem_copy_cap = std::min<int32_t>(
            std::max<int32_t>(0, in.ordinary_copy_cap), rem_per);
        const int32_t rem_non_copy_cap = std::min<int32_t>(3, rem_per);
        int32_t m_rem = RB;
        double  e_rem = static_cast<double>(RB);
        size_t ci = 0u;
        for (size_t i = 0; i < B; ++i) {
            if (ci < chosen.size() && chosen[ci] == i) {
                ++ci;
                continue;
            }
            if (in.eligible[i] == 0u) {
                const int32_t take = rem_non_copy_cap;
                m_rem += take;
                e_rem += std::min(static_cast<double>(take), 2.2);
            } else {
                const int32_t rm = std::max<int32_t>(0, in.room_k[i]);
                if (in.raw_k[i] > 0 && rem_copy_cap > 0) {
                    const int32_t take = std::min({in.raw_k[i], rm, rem_copy_cap});
                    m_rem += take;
                    e_rem += slot_exp(i, take);
                } else {
                    const int32_t take = std::min<int32_t>(rem_non_copy_cap, rm);
                    m_rem += take;
                    e_rem += std::min(static_cast<double>(take), 2.2);
                }
            }
        }
        m_rem = std::min(m_rem, eff_ord_cap);
        e_total += e_rem;
        t_total += est_ordinary_graph_step_ms(m_rem);
    }
    const double rate_wide = e_total / t_total;
    const double min_gain = is_split ? 1.08 : 1.05;
    return rate_wide >= rate_ord_all * min_gain;
}

struct WideAdmissionPlan {
    bool                 use_wide         = false;
    std::vector<size_t>  wide_indices;     // indices admitted to Wide-Verify (ascending original order)
    std::vector<size_t>  ordinary_indices; // remaining indices run via ordinary decode in the same step
    std::vector<int32_t> alloc_k;          // allocated draft K for each entry in wide_indices
    int32_t              planned_rows     = 0;
    int32_t              planned_drafts   = 0;
    int32_t              net_extra_drafts = 0;
};

// Selective zero-flag Wide-Verify admission planner:
//   - Prevents a single ineligible slot (grammar/filter/vision/COW-ineligible) from vetoing
//     Wide-Verify for all eligible copy-winning peers: partitions the wave into a Wide-Verify
//     subwave + an ordinary decode subwave in the same step (zero starvation of ineligible slots).
//   - Prevents a weak copy hit (or small drafts already covered by ordinary decode) from hijacking
//     a mixed wave into a root-only wide transaction at the expense of DSpark neural drafting.
//   - Preserves 1-pass whole-wave Wide-Verify for solo (B=1) and homogeneous/copy-dominant waves.
inline WideAdmissionPlan plan_selective_wide_admission(const WideAdmissionInput& in) {
    WideAdmissionPlan out{};
    const size_t B = in.eligible.size();
    if (B == 0u || in.raw_k.size() != B || in.room_k.size() != B ||
        in.wide_max_m < kWideMinProdRows || in.wide_run_cap <= 0) {
        return out;
    }

    std::vector<size_t> elig_all;
    std::vector<size_t> copy_winners;
    elig_all.reserve(B);
    copy_winners.reserve(B);
    for (size_t i = 0; i < B; ++i) {
        if (in.eligible[i] == 0u) continue;
        elig_all.push_back(i);
        if (in.raw_k[i] > 0 && in.room_k[i] > 0) {
            copy_winners.push_back(i);
        }
    }
    if (copy_winners.empty()) return out;

    // If more copy winners exist than wide_run_cap, select the top-k by usable copy length
    // (tie-breaking deterministically by original index) and restore ascending index order.
    if (static_cast<int32_t>(copy_winners.size()) > in.wide_run_cap) {
        std::stable_sort(copy_winners.begin(), copy_winners.end(), [&](size_t a, size_t b) {
            const int32_t ua = std::min(in.raw_k[a], in.room_k[a]);
            const int32_t ub = std::min(in.raw_k[b], in.room_k[b]);
            return ua > ub;
        });
        copy_winners.resize(static_cast<size_t>(in.wide_run_cap));
        std::sort(copy_winners.begin(), copy_winners.end());
    }

    auto eval_subset = [&](const std::vector<size_t>& idxs, int32_t min_extra_drafts,
                           std::vector<int32_t>& alloc_out, int32_t& rows_out,
                           int32_t& drafts_out, int32_t& extra_out) -> bool {
        const size_t W = idxs.size();
        if (W == 0u || static_cast<int32_t>(W) > in.wide_run_cap ||
            static_cast<int32_t>(W) >= in.wide_max_m) {
            return false;
        }
        std::vector<int32_t> sub_raw(W, 0);
        std::vector<int32_t> sub_room(W, 0);
        for (size_t k = 0; k < W; ++k) {
            sub_raw[k]  = in.raw_k[idxs[k]];
            sub_room[k] = in.room_k[idxs[k]];
        }
        if (!allocate_wide_draft_budget(sub_raw, sub_room, in.wide_max_m, alloc_out, &rows_out, &drafts_out)) {
            return false;
        }
        if (rows_out < kWideMinProdRows || drafts_out <= 0) return false;
        const int32_t ord_cap = std::max<int32_t>(0, in.ordinary_row_cap);
        const int32_t ord_room = std::max<int32_t>(0, ord_cap - static_cast<int32_t>(W));
        const int64_t ord_per_slot_cap = static_cast<int64_t>(W) * static_cast<int64_t>(kWideOrdinarySlotDraftCap);
        const int32_t ord_draft_cap = static_cast<int32_t>(
            std::min<int64_t>(static_cast<int64_t>(ord_room), ord_per_slot_cap));
        extra_out = drafts_out - std::min(drafts_out, ord_draft_cap);
        if (extra_out < min_extra_drafts) return false;
        return wide_admission_rate_profitable(in, idxs, alloc_out, rows_out);
    };

    auto finalize = [&](const std::vector<size_t>& chosen, std::vector<int32_t>&& alloc,
                        int32_t rows, int32_t drafts, int32_t extra) {
        out.use_wide         = true;
        out.wide_indices     = chosen;
        out.alloc_k          = std::move(alloc);
        out.planned_rows     = rows;
        out.planned_drafts   = drafts;
        out.net_extra_drafts = extra;
        out.ordinary_indices.clear();
        if (chosen.size() < B) {
            out.ordinary_indices.reserve(B - chosen.size());
            size_t ci = 0u;
            for (size_t i = 0; i < B; ++i) {
                if (ci < chosen.size() && chosen[ci] == i) {
                    ++ci;
                } else {
                    out.ordinary_indices.push_back(i);
                }
            }
        }
    };

    // Case 1: All B slots are wide-eligible and fit wide_run_cap.
    if (elig_all.size() == B && static_cast<int32_t>(B) <= in.wide_run_cap) {
        const size_t non_copy = B - copy_winners.size();
        const bool fold_non_copy_single_pass =
            (B == 1u) || (non_copy == 0u) ||
            (non_copy <= kWideWholeWaveMaxNonCopySlots && non_copy * 4u <= B);
        if (fold_non_copy_single_pass) {
            std::vector<int32_t> alloc;
            int32_t rows = 0, drafts = 0, extra = 0;
            if (eval_subset(elig_all, kWideSinglePassMinExtraDrafts, alloc, rows, drafts, extra) &&
                static_cast<int64_t>(drafts) >=
                    static_cast<int64_t>(non_copy) * static_cast<int64_t>(kWideNeuralOppDraftsPerSlot)) {
                finalize(elig_all, std::move(alloc), rows, drafts, extra);
                return out;
            }
            return out;
        }
        // Mixed wave with many non-copy eligible slots: run ONLY copy winners in Wide-Verify so
        // non-copy slots keep full DSpark neural drafting in the ordinary subwave.
        std::vector<int32_t> alloc;
        int32_t rows = 0, drafts = 0, extra = 0;
        if (eval_subset(copy_winners, kWideSplitSubwaveMinExtraDrafts, alloc, rows, drafts, extra)) {
            finalize(copy_winners, std::move(alloc), rows, drafts, extra);
        }
        return out;
    }

    // Case 2: At least one ineligible slot (or B > wide_run_cap) requires an ordinary subwave anyway.
    // Route profitable copy winners to Wide-Verify and let ineligible + non-copy slots decode together.
    std::vector<int32_t> alloc;
    int32_t rows = 0, drafts = 0, extra = 0;
    if (eval_subset(copy_winners, kWideSplitSubwaveMinExtraDrafts, alloc, rows, drafts, extra)) {
        finalize(copy_winners, std::move(alloc), rows, drafts, extra);
    }
    return out;
}

// Pure host helper for batched DSpark window commit on `wide_finish_transaction`.
// Concatenates the last `min(run.keep, win_len)` accepted rows for every kept run (`run.keep > 0`)
// in run order, matching serial per-slot commits bit-for-bit.
struct WideDsparkWindowBatch {
    std::vector<int32_t> win_slots;
    std::vector<int32_t> win_rows;
    std::vector<int32_t> win_pos;
    int32_t              kept_runs = 0;
};

inline WideDsparkWindowBatch build_wide_dspark_window_batch(
    const std::vector<WideRun>& runs,
    int32_t win_len = ds41::kSwaWindow
) {
    WideDsparkWindowBatch out{};
    if (win_len <= 0) return out;
    size_t total = 0u;
    for (const auto& run : runs) {
        if (run.keep > 0) {
            total += static_cast<size_t>(std::min(run.keep, win_len));
            ++out.kept_runs;
        }
    }
    out.win_slots.reserve(total);
    out.win_rows.reserve(total);
    out.win_pos.reserve(total);
    for (const auto& run : runs) {
        if (run.keep <= 0) continue;
        const int32_t n_win   = std::min(run.keep, win_len);
        const int32_t j_start = run.keep - n_win;
        for (int32_t k = 0; k < n_win; ++k) {
            out.win_slots.push_back(run.slot);
            out.win_rows.push_back(run.first + j_start + k);
            out.win_pos.push_back(run.base + j_start + k);
        }
    }
    return out;
}

// Reorder a caller's request-ID vector to match `plan.runs[k].slot` 1-to-1 after `build_wide_plan`
// sorts runs slot-major. Fails closed if sizes disagree, slots are duplicated, or any run's slot
// cannot be mapped to a unique owning request ID.
inline bool align_wide_req_ids_to_plan(
    const std::vector<uint64_t>& req_ids,
    const std::vector<int32_t>& req_slots,
    const WidePlan& plan,
    std::vector<uint64_t>& aligned_req_ids_out
) {
    aligned_req_ids_out.clear();
    const size_t n = plan.runs.size();
    if (n == 0u || req_ids.size() != n || req_slots.size() != n) return false;
    aligned_req_ids_out.resize(n, 0ULL);
    std::vector<uint8_t> used(n, 0u);
    for (size_t k = 0; k < n; ++k) {
        const int32_t target_slot = plan.runs[k].slot;
        size_t match = n;
        for (size_t i = 0; i < n; ++i) {
            if (req_slots[i] == target_slot) {
                if (match != n || used[i] != 0u) {
                    aligned_req_ids_out.clear();
                    return false;
                }
                match = i;
            }
        }
        if (match == n) {
            aligned_req_ids_out.clear();
            return false;
        }
        used[match] = 1u;
        aligned_req_ids_out[k] = req_ids[match];
    }
    return true;
}

// Trim a copy proposal by cumulative token survival probability so uncertain copy tails do not
// waste wide-verify rows (returns 0 if raw_k <= 0; keeps at least 1 token when raw_k > 0 and
// probs is null or first token is plausible).
inline int32_t trim_wide_proposal_by_survival(
    const float* probs,
    int32_t raw_k,
    float min_cum_survival = 0.05f
) noexcept {
    if (raw_k <= 0) return 0;
    if (!probs || min_cum_survival <= 0.0f) return raw_k;
    double cum = 1.0;
    int32_t keep = 0;
    for (int32_t j = 0; j < raw_k; ++j) {
        float pj = probs[j];
        if (!(pj >= 0.0f)) pj = 0.0f;
        if (pj > 1.0f) pj = 1.0f;
        cum *= static_cast<double>(pj);
        if (cum < static_cast<double>(min_cum_survival)) {
            break;
        }
        keep = j + 1;
    }
    return keep;
}

// Reason codes mirroring ds41::edit_copy::Why for correlated block-copy survival calibration
// without coupling ds41_wide_verify.hpp to ds41_edit_copy.hpp.
inline constexpr int8_t kWideWhyInside      = -2;
inline constexpr int8_t kWideWhyLiteralMed  = 2;  // kLiteral + 2 (32..95 bytes)
inline constexpr int8_t kWideWhyLiteralHigh = 3;  // kLiteral + 3 (>= 96 bytes)
inline constexpr int8_t kWideWhyWordHigh    = 16; // kWord + 2 (confirmed repeated word rename)
inline constexpr int8_t kWideWhyEditHigh    = 19; // kEdit + 2 (confirmed repeated edit)

// Correlated block-copy survival trimmer + expected useful prefix calculator.
// Low-confidence tokens (< 0.90), cliffs, and unconfirmed anchors decay geometrically at full
// rate, while proven verbatim/renamed spans (confirmed_copy && p >= 0.95 with high-literal/
// inside/confirmed-word/confirmed-edit reasons) use 0.10x clustered block hazard (matching
// deep PLD's 0.998/token pricing at p=0.98 so EditCopy-vs-PLD EV ranking and the direct-entry
// EV gate stay calibrated). For confirmed high-confidence verbatim tokens (p >= 0.98 with
// kWideWhyLiteralHigh or kWideWhyInside), the tail cutoff extends to 0.015 (0.998^2047 ~= 0.0166)
// so exact 2,047-token verbatim file copies are not artificially truncated at 1,496 tokens,
// while any lower-confidence token or cliff still enforces the full min_cum_survival cutoff.
inline int32_t trim_wide_proposal_by_survival(
    const float* probs,
    const int8_t* whys,
    int32_t raw_k,
    bool confirmed_copy,
    float min_cum_survival,
    double* expected_useful_out
) noexcept {
    if (expected_useful_out) *expected_useful_out = 0.0;
    if (raw_k <= 0) return 0;
    if (!probs || min_cum_survival <= 0.0f) {
        if (expected_useful_out) *expected_useful_out = static_cast<double>(raw_k);
        return raw_k;
    }
    double cum = 1.0;
    double ev = 0.0;
    int32_t keep = 0;
    const double base_floor = static_cast<double>(min_cum_survival);
    const double deep_verbatim_floor = std::min(base_floor, 0.015);
    for (int32_t j = 0; j < raw_k; ++j) {
        float pj = probs[j];
        if (!(pj >= 0.0f)) pj = 0.0f;
        if (pj > 1.0f) pj = 1.0f;
        double sj = static_cast<double>(pj);
        double tok_floor = base_floor;
        if (whys && confirmed_copy) {
            const int8_t w = whys[j];
            if (pj >= 0.95f && (w == kWideWhyLiteralHigh || w == kWideWhyInside ||
                                w == kWideWhyWordHigh || w == kWideWhyEditHigh)) {
                sj = 1.0 - 0.10 * (1.0 - sj);
                if (pj >= 0.98f && (w == kWideWhyLiteralHigh || w == kWideWhyInside)) {
                    tok_floor = deep_verbatim_floor;
                }
            } else if (pj >= 0.90f && (w == kWideWhyLiteralMed || w == kWideWhyLiteralHigh ||
                                       w == kWideWhyInside || w == kWideWhyWordHigh)) {
                sj = 1.0 - 0.25 * (1.0 - sj);
            }
        }
        cum *= sj;
        if (cum < tok_floor) {
            break;
        }
        ev += cum;
        keep = j + 1;
    }
    if (expected_useful_out) *expected_useful_out = ev;
    return keep;
}

enum class WideProposalSource : uint8_t {
    kNone     = 0,
    kEditCopy = 1,
    kPld      = 2,
};

struct WideProposalChoice {
    WideProposalSource source = WideProposalSource::kNone;
    int32_t            prop_k = 0;
    double             expected_useful = 0.0;
};

// Rank EditCopy vs PLD by expected useful prefix length.
// Preserves confirmed and transformed EditCopy proposals (JSON-escaped, gutter-stripped, diff, or
// learned line edits) against short literal PLD overrides: when an active transform exists, raw PLD
// cannot reproduce the transform, so its survival is discounted and it requires a deep exact match
// anchor (>= 24 tokens and >= 25% higher expected useful length when EditCopy proposes, or >= 16
// tokens when EditCopy stops at a cliff/edit). When EditCopy previously confirmed a copy (even
// before a rename transform is learned), PLD requires >= 16 matching tokens whether EditCopy stops
// completely (`ec_k == 0`) or stops short before an edit (`ec_k > 0`).
inline WideProposalChoice select_wide_proposal(
    const float* edit_probs,
    const int8_t* edit_whys,
    int32_t raw_edit_k,
    bool edit_confirmed_copy,
    bool edit_transformed,
    int32_t pld_k,
    int32_t pld_match_len,
    float min_cum_survival = 0.05f,
    bool edit_had_confirmed_copy = false
) noexcept {
    double ec_ev = 0.0;
    const int32_t ec_k = trim_wide_proposal_by_survival(
        edit_probs, edit_whys, raw_edit_k, edit_confirmed_copy, min_cum_survival, &ec_ev);

    int32_t pld_trim_k = 0;
    double pld_ev = 0.0;
    const bool strict_pld_anchor = edit_transformed || edit_had_confirmed_copy;
    if (pld_k > 0) {
        const double p_pld = edit_transformed
            ? ((pld_match_len >= 24) ? 0.990 :
               (pld_match_len >= 16) ? 0.975 : 0.850)
            : ((pld_match_len >= 16) ? 0.998 :
               (pld_match_len >= 8)  ? 0.992 :
               (pld_match_len >= 4)  ? 0.960 : 0.700);
        double cum = 1.0;
        for (int32_t j = 0; j < pld_k; ++j) {
            cum *= p_pld;
            if ((edit_transformed || pld_match_len < 8) && cum < static_cast<double>(min_cum_survival)) break;
            pld_ev += cum;
            pld_trim_k = j + 1;
        }
    }

    if (ec_k <= 0) {
        // When EditCopy was actively copying (or transforming) and just diverged on an edit,
        // never let a short prompt-instruction echo (pld_match_len < 16) hijack Wide-Verify.
        if (pld_trim_k > 0 && (!strict_pld_anchor || pld_match_len >= 16)) {
            return {WideProposalSource::kPld, pld_trim_k, pld_ev};
        }
        return {};
    }
    if (pld_trim_k > 0) {
        const bool pld_wins = edit_transformed
            ? (pld_match_len >= 24 && pld_ev > ec_ev * 1.25)
            : (strict_pld_anchor
                   ? (pld_match_len >= 16 && pld_ev > ec_ev * 1.05)
                   : (pld_match_len >= 4  && pld_ev > ec_ev * 1.05));
        if (pld_wins) return {WideProposalSource::kPld, pld_trim_k, pld_ev};
    }
    return {WideProposalSource::kEditCopy, ec_k, ec_ev};
}

// Request-local adaptive solo Wide-Verify ramp (preserves 0-ULP output equivalence under BINV=1
// because wide and ordinary verify produce identical target tokens).
//   - Wide-Verify solo ramp ladder: 255 -> 511 -> 1023 -> 2047 (ordinary staged-SWA covers
//     63/127, and every nonzero WideSoloStreak cap is >= 255 >= kWideMinProdRows - 1 so a
//     successful copy never locks solo Wide-Verify out below the 193-row threshold).
//   - On a clean initial whole-file verbatim anchor (untransformed, unique confirmed anchor,
//     high expected useful length), allows direct entry to K=511 (avoiding a redundant K=127
//     probe + edit miss), while prose/code and shorter matches stay on the fast graphed path.
//   - Once a long copy span is genuinely confirmed (ordinary >= confirm_threshold, full >=63
//     when reachable_ordinary_k < 95, or wide >= 127), tracks `had_confirmed_run` so an isolated
//     mid-file edit miss does NOT force a second K=127 ordinary probe once EditCopy re-anchors
//     verbatim (`may_reenter_after_edit` -> direct deep wide pass up to kMaxDeepSoloCap = 2047,
//     gated on `consecutive_wide_misses <= 1` so sparse mid-file edits re-enter cleanly on the
//     next verbatim span while repeated misses fall back to graphed ordinary decode). Early
//     partial probes (e.g. 52/127 hitting edit #1 on a multi-edit rewrite) or truncated 63/63
//     stops when K=127 is reachable stay on fast graphed ordinary decode until a full span
//     confirms.
//   - Substantial partial hits (>=127 on any wide pass with proposed_k >= 255) step down smoothly
//     along the ladder instead of leaving a stale high cap or resetting to 0; consecutive low-hit
//     misses (<127) fall back cleanly.
struct WideSoloStreak {
    static constexpr int32_t kMinConfirmStep              = 63;
    static constexpr int32_t kLongProbeMinCap             = 95;
    static constexpr int32_t kConfirmAcceptThreshold      = 127;
    static constexpr int32_t kShortOrdinaryInitCap        = 255;
    static constexpr int32_t kDirectMinPropK              = 256;
    static constexpr double  kDirectMinExpectedUseful     = 220.0;
    static constexpr int32_t kMaxSoloCap                  = 511;
    static constexpr int32_t kDeepConfirmCap              = 1023;
    static constexpr int32_t kMaxDeepSoloCap              = kWideMaxRows - 1; // 2047
    static constexpr int32_t kWideRampLadder[4]           = {255, 511, 1023, 2047};

    int32_t cap                     = 0;
    bool    direct_denied           = false;
    bool    had_confirmed_run       = false;
    uint8_t consecutive_wide_misses = 0u;

    void reset() noexcept {
        cap = 0;
        direct_denied = false;
        had_confirmed_run = false;
        consecutive_wide_misses = 0u;
    }

    // Smallest Wide-Verify rung strictly above `cur` (always >= 255 >= kWideMinProdRows - 1).
    static constexpr int32_t next_ramp_cap(int32_t cur) noexcept {
        for (int32_t rung : kWideRampLadder) {
            if (rung > cur) return rung;
        }
        return kMaxDeepSoloCap;
    }

    static constexpr int32_t step_down_ramp_cap(int32_t accepted) noexcept {
        if (accepted >= kDeepConfirmCap) return kMaxDeepSoloCap;
        if (accepted >= kMaxSoloCap) return kDeepConfirmCap;
        if (accepted >= kShortOrdinaryInitCap) return kMaxSoloCap;
        if (accepted >= kConfirmAcceptThreshold) return kShortOrdinaryInitCap;
        return 0;
    }

    static constexpr int32_t confirm_threshold(int32_t reachable_ordinary_k) noexcept {
        return (reachable_ordinary_k >= kLongProbeMinCap &&
                reachable_ordinary_k < kConfirmAcceptThreshold)
            ? reachable_ordinary_k
            : kConfirmAcceptThreshold;
    }

    bool may_try_direct(
        int32_t wide_max_m,
        bool any_prefill_pending,
        bool edit_transformed = false,
        int32_t reachable_ordinary_k = 0
    ) const noexcept {
        return !direct_denied && !edit_transformed && cap == 0 && !any_prefill_pending &&
               reachable_ordinary_k < kLongProbeMinCap &&
               wide_max_m >= kWideMinProdRows;
    }

    // After a genuinely confirmed long verbatim copy run hits an isolated edit, allow one
    // immediate direct wide re-entry (`consecutive_wide_misses <= 1`) as soon as EditCopy
    // re-anchors cleanly, so sparse mid-file edits avoid repeating K=127 -> miss loops while
    // a second consecutive wide miss falls back to graphed ordinary decode.
    bool may_reenter_after_edit(
        int32_t wide_max_m,
        bool any_prefill_pending,
        bool edit_transformed = false
    ) const noexcept {
        return had_confirmed_run && consecutive_wide_misses <= 1u &&
               !edit_transformed && cap == 0 && !any_prefill_pending &&
               wide_max_m >= kWideMinProdRows;
    }

    int32_t effective_solo_cap(
        int32_t wide_max_m,
        int32_t reachable_ordinary_k,
        bool any_prefill_pending,
        bool strong_unique_anchor = false,
        bool reenter_after_edit = false
    ) const noexcept {
        if (any_prefill_pending || wide_max_m < kWideMinProdRows) return 0;
        const int32_t hard_cap = std::min(wide_max_m - 1, kMaxDeepSoloCap);
        if (reenter_after_edit && had_confirmed_run && consecutive_wide_misses <= 1u) {
            return hard_cap;
        }
        if (cap > 0) {
            return std::min(cap, hard_cap);
        }
        const int32_t init_cap = std::min(wide_max_m - 1, kMaxSoloCap);
        if (reachable_ordinary_k >= kLongProbeMinCap) {
            if (!direct_denied && strong_unique_anchor) return init_cap;
            return 0;
        }
        return std::min(kShortOrdinaryInitCap, init_cap);
    }

    void observe_ordinary_copy(
        int32_t proposed_k,
        int32_t accepted_copy,
        int32_t reachable_ordinary_k = kConfirmAcceptThreshold,
        bool edit_transformed = false
    ) noexcept {
        const int32_t thresh = confirm_threshold(reachable_ordinary_k);
        if (accepted_copy >= thresh) {
            const bool full_verbatim_deep =
                !edit_transformed &&
                proposed_k >= kConfirmAcceptThreshold && accepted_copy >= proposed_k;
            cap = std::max(cap, full_verbatim_deep ? kDeepConfirmCap : kMaxSoloCap);
            direct_denied = false;
            had_confirmed_run = true;
            consecutive_wide_misses = 0u;
        } else if (reachable_ordinary_k < kLongProbeMinCap &&
                   proposed_k >= kMinConfirmStep && accepted_copy >= proposed_k) {
            // When ordinary decode is capped below kLongProbeMinCap (e.g. LONG=64..94 or
            // multi-slot ordinary ceiling), a full >=63-token confirmation unlocks
            // kShortOrdinaryInitCap (255 >= kWideMinProdRows - 1) so solo Wide-Verify never
            // stalls below 193 rows. When K=127 IS reachable, a voluntarily truncated 63/63
            // stop (e.g. EditCopy stopping at a cliff right before a second edit) must NOT
            // arm cap=255 or invite a PLD misfire.
            cap = std::max(cap, next_ramp_cap(accepted_copy));
            direct_denied = false;
            had_confirmed_run = true;
            consecutive_wide_misses = 0u;
        } else if (proposed_k >= 32 && accepted_copy * 4 < proposed_k * 3) {
            cap = 0;
            direct_denied = true;
        }
    }

    void observe_wide_outcome(int32_t proposed_k, int32_t accepted_copy) noexcept {
        if (proposed_k <= 0) return;
        if (accepted_copy >= kConfirmAcceptThreshold) {
            had_confirmed_run = true;
            consecutive_wide_misses = 0u;
        }
        if (proposed_k >= kMinConfirmStep && accepted_copy * 4 >= proposed_k * 3) {
            cap = std::max(cap, next_ramp_cap(proposed_k));
            direct_denied = false;
            had_confirmed_run = true;
            consecutive_wide_misses = 0u;
        } else if (proposed_k >= kShortOrdinaryInitCap &&
                   accepted_copy >= kConfirmAcceptThreshold &&
                   accepted_copy * 2 < proposed_k) {
            // Substantial partial match inside any wide pass (proposed_k >= 255, e.g. a single
            // mid-file edit at token 600 of K=2047 or 150 of K=510): step down smoothly along
            // the ladder bounded by min(cap, proposed_k) instead of leaving a stale deep cap
            // or resetting to 0.
            const int32_t next_cap = step_down_ramp_cap(accepted_copy);
            const int32_t ceiling = (cap > 0) ? std::min(cap, proposed_k) : proposed_k;
            cap = std::min(ceiling, next_cap);
            direct_denied = false;
            had_confirmed_run = true;
            consecutive_wide_misses = 0u;
        } else if ((proposed_k >= kConfirmAcceptThreshold && accepted_copy < kConfirmAcceptThreshold) ||
                   (proposed_k >= 64 && accepted_copy * 2 < proposed_k && accepted_copy < kConfirmAcceptThreshold)) {
            cap = 0;
            direct_denied = true;
            if (consecutive_wide_misses < 255u) ++consecutive_wide_misses;
        }
    }
};

// Per-request backoff for multi-slot (B >= 2) Wide-Verify passes.
// Prevents repetitive self-copy loops (e.g. numbered boilerplate via PLD) from repeatedly
// re-entering eager Wide-Verify and missing short instead of staying on the fast CUDA graph,
// while tolerating an isolated mid-file EditCopy miss with zero cooldown.
struct WideMultiBackoff {
    static constexpr int32_t kMinProposedK    = 24;
    static constexpr int32_t kGoodAcceptFloor = 40;
    static constexpr int32_t kBaseCooldown    = 8;
    static constexpr int32_t kMaxCooldown     = 32;

    int32_t short_misses   = 0;
    int32_t cooldown_steps = 0;

    void reset() noexcept {
        short_misses   = 0;
        cooldown_steps = 0;
    }

    bool consume_cooldown_on_multi_step() noexcept {
        if (cooldown_steps > 0) {
            --cooldown_steps;
            return true;
        }
        return false;
    }

    void record_multi_outcome(int32_t proposed_k, int32_t accepted_k, bool from_edit_copy) noexcept {
        if (proposed_k < kMinProposedK) return;
        const int32_t acc = std::max<int32_t>(0, accepted_k);
        if (acc >= kGoodAcceptFloor || acc >= proposed_k ||
            static_cast<int64_t>(acc) * 2 >= static_cast<int64_t>(proposed_k)) {
            short_misses   = 0;
            cooldown_steps = 0;
            return;
        }
        if (short_misses < INT32_MAX) ++short_misses;
        const int32_t trigger = from_edit_copy ? 2 : 1;
        if (short_misses >= trigger) {
            const int32_t shift = std::min<int32_t>(short_misses - trigger, 2);
            cooldown_steps = std::min<int32_t>(kMaxCooldown, kBaseCooldown << shift);
        }
    }
};

} // namespace ds41::wide_verify

#endif // DS41_WIDE_VERIFY_HPP
