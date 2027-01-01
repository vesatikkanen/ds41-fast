#pragma once
// ============================================================================
// include/ds41_pre_think_ckpt.hpp — Lossless Pre-<think> Prompt-End Checkpoint
// (`DS41_PRE_THINK_CKPT`; default by the number of nodes, see enabled()).
//
// In a non-tool multi-turn thinking chat, the follow-up prompt strips prior
// thinking and replaces the previous prompt's trailing `<think>` (128821) with
// `</think>` (128822), so LCP(prompt_1, prompt_2) = P_1 - 1. That misses
// `ckpt 0` (at P_1) by one token and forces a cone replay (5.1K–6.5K rows) or
// a full cold prefill.
//
// Instead of splitting Turn 1 into two passes, we attach a compact carry delta
// (0 B when P_1 is odd; 12 KiB when P_1 is even) to `ckpt 0` and register
// `ckpt_id = 2` (`kCkptPreThink`) at `P_1 - 1` for continuations (`hit < P_2`):
//   - Compressed KV & index pages: `comp_len[src] = (P_1 - 1) / ratio[src]`.
//     All entries below `comp_len[src]` depend strictly on `[0, P_1 - 2]`.
//   - 40-layer SWA ring (`win_ring_bf16`): 0 extra bytes. For every continuation
//     row `pos >= P_1 - 1`, SWA reads `[max(0, pos - 127), P_1 - 2]` from
//     `win_ring` (at most 127 slots, never slot `(P_1 - 1) & 127`). Every such
//     slot is exact in `ckpt 0`, and `[P_1 - 1, P_2)` (`>= 1` row) overwrites
//     slot `(P_1 - 1) & 127` in all 40 layers before Turn 2 finishes.
//   - 2:1 odd-token carry (layers 2, 8, 14):
//       * P_1 odd  (P_1 - 1 even): carry is empty (`carry_pos = {-1,-1,-1}`).
//       * P_1 even (P_1 - 1 odd):  carry holds raw FP32 `(comp_wkv, comp_wgate)`
//         of row `P_1 - 2` (`3 * 512 * 4 * 2 = 12,288 B` per checkpoint).
//   - `taps` and `last_hidden` are overwritten by `[P_1 - 1, P_2)`.
//   - `dspark_win_kv` already holds `[P_1 - 128, P_1 - 2]` in 127 slots;
//     restoring `last_pos = P_1 - 2`, `valid_count = max(0, min(127, V - 1))`
//     keeps it bit-identical once `[P_1 - 1, P_2)` writes slot `(P_1 - 1) & 127`.
//   - Exact full-prompt hits (`hit == P_2`) are rejected for `ckpt_id = 2` so
//     missing `last_hidden`/`taps`/L39 `P_1 - 129` is never exposed.
//
// Pure C++17 (no CUDA). Every rank agrees on `DS41_PRE_THINK_CKPT` at startup
// and derives identical capture targets from `CMD_FORWARD` metadata alone.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::pre_think_ckpt {

inline constexpr int32_t kCkptId                = 2;
inline constexpr int32_t kNumCarrySources       = 3; // L2, L8, L14 (2:1 compression)
inline constexpr size_t  kCarryFloats           = static_cast<size_t>(kNumCarrySources) * static_cast<size_t>(ds41::kHeadDim);
inline constexpr size_t  kCarryBytesPerRank     = kCarryFloats * sizeof(float) * 2u; // 12,288 B (12 KiB)
inline constexpr size_t  kAllGatherFloatsPerRank = static_cast<size_t>(2) * static_cast<size_t>(ds41::kHeadDim);
inline constexpr size_t  kAllGatherBytesPerRank = kAllGatherFloatsPerRank * sizeof(float); // 4,096 B (4 KiB)
inline constexpr uint8_t kAllSourcesMask        = 0x7u;
inline constexpr uint64_t kStartupMagic         = 0x50524554484B3031ULL; // "PRETHK01"

static_assert(kCkptId == ds41::prefix_resume::kCkptPreThink, "ckpt id mismatch with prefix_resume");
static_assert(kCarryBytesPerRank == 12288u, "pre-think carry delta must be 12 KiB");
static_assert(kAllGatherBytesPerRank == 4096u, "pre-think SP allgather chunk must be 4 KiB");

// DS41_PRE_THINK_CKPT: "1" = on, any other value = off. Unset or empty: on across W in 1..4.
inline bool enabled(const char* v, int world_size) noexcept {
    if (v == nullptr || v[0] == '\0') return world_size >= 1 && world_size <= 4;
    return std::strcmp(v, "1") == 0;
}

inline bool enabled_from_env(int world_size) noexcept {
    return enabled(std::getenv("DS41_PRE_THINK_CKPT"), world_size);
}

// Names the setting in the message when the ranks differ. No bit: the rank has the default.
inline uint32_t startup_settings(int world_size, bool on) noexcept {
    return on == enabled(nullptr, world_size) ? 0u : static_cast<uint32_t>(STARTUP_SETTING_PRE_THINK_CKPT);
}

// Requires DS41_PREFIX_PARK (on unless explicitly "0").
inline bool prefix_park_env_on(const char* park_env) noexcept {
    return park_env == nullptr || park_env[0] == '\0' || std::strcmp(park_env, "0") != 0;
}

inline bool requirements_in_env() noexcept {
    return prefix_park_env_on(std::getenv("DS41_PREFIX_PARK"));
}

inline constexpr bool effective_enabled(bool env_on, bool prefix_park_enabled) noexcept {
    return env_on && prefix_park_enabled;
}

// Startup agreement tag: 0 when off, which leaves the digest unchanged.
inline constexpr uint64_t startup_tag(bool is_enabled) noexcept {
    return is_enabled ? kStartupMagic : 0ULL;
}

inline constexpr bool is_pre_think_ckpt(int32_t ckpt_id) noexcept {
    return ckpt_id == kCkptId;
}

// Maps parked checkpoint id -> backing slot_checkpoints[] index (2 -> 0).
inline constexpr int32_t storage_ckpt_id(int32_t ckpt_id) noexcept {
    return is_pre_think_ckpt(ckpt_id) ? 0 : ckpt_id;
}

// True when a prompt ends with `<think>`, is long enough for checkpoint 0 (which carries the delta)
// and `prompt_len - 1 >= min_prefix_tokens`.
inline bool eligible_prompt(const int32_t* tokens, size_t prompt_len, int32_t min_prefix_tokens) noexcept {
    if (!tokens || prompt_len < static_cast<size_t>(ds41::kPromptCkptMinTokens) || min_prefix_tokens <= 0) return false;
    if (prompt_len - 1u < static_cast<size_t>(min_prefix_tokens)) return false;
    return tokens[prompt_len - 1u] == ds41::kThinkStartTokenId;
}

// Even P -> odd (P - 1) -> 2:1 carry at (P - 1) must hold raw FP32 row (P - 2).
// Odd  P -> even (P - 1) -> 2:1 carry at (P - 1) is empty (0 extra bytes, 0 GPU work).
inline constexpr bool needs_carry_capture(int32_t prompt_len) noexcept {
    return prompt_len >= 2 && (prompt_len & 1) == 0;
}

// Compressed entry counts at an arbitrary sequence length `seq_len`.
inline constexpr std::array<int32_t, ds41::kNumKvSources> comp_lens_for_seq_len(int32_t seq_len) noexcept {
    const int32_t n = seq_len > 0 ? seq_len : 0;
    return {
        n / ds41::kKvCompressRatios[0],
        n / ds41::kKvCompressRatios[1],
        n / ds41::kKvCompressRatios[2],
        n / ds41::kKvCompressRatios[3],
    };
}

// Adjusted DSpark window metadata when restoring a checkpoint at an earlier position.
struct DsparkWindowRewind {
    int32_t last_pos    = -1;
    int32_t valid_count = 0;
};

inline constexpr DsparkWindowRewind dspark_window_at(
    int32_t seq_len,      // the new position, below ckpt_seq_len
    int32_t ckpt_seq_len,
    int32_t ckpt_last_pos,
    int32_t ckpt_valid_count
) noexcept {
    if (seq_len <= 0 || seq_len > ckpt_seq_len || ckpt_valid_count <= 0 || ckpt_last_pos < 0) return {};
    const int32_t max_valid = ds41::kSwaWindow - (ckpt_seq_len - seq_len); // places of [seq_len, ckpt_seq_len) are gone
    const int32_t dropped = std::max(0, ckpt_last_pos - (seq_len - 1));
    const int32_t v = std::min(max_valid, ckpt_valid_count - dropped);
    return v > 0 ? DsparkWindowRewind{ckpt_last_pos - dropped, v} : DsparkWindowRewind{};
}

// Adjusted DSpark window metadata when restoring `ckpt 0` (at P) back to `P - 1`.
inline constexpr DsparkWindowRewind dspark_window_for_pre_think(
    int32_t ckpt0_seq_len,
    int32_t ckpt0_last_pos,
    int32_t ckpt0_valid_count
) noexcept {
    return dspark_window_at(ckpt0_seq_len - 1, ckpt0_seq_len, ckpt0_last_pos, ckpt0_valid_count);
}

// Compact pre-<think> carry delta stored inside `SlotStateCheckpoint` (`ckpt 0`).
struct PreThinkCarryDelta {
    int32_t seq_len = 0; // P - 1 (> 0 iff valid)
    std::array<int32_t, kNumCarrySources> carry_pos{{-1, -1, -1}};
    std::vector<float> carry_ckv;    // empty when seq_len is even (P odd), else [3 * 512]
    std::vector<float> carry_cscore; // empty when seq_len is even (P odd), else [3 * 512]

    void invalidate() noexcept {
        seq_len = 0;
        carry_pos.fill(-1);
    }

    bool needs_carry() const noexcept {
        return seq_len > 0 && (seq_len & 1) == 1;
    }

    bool valid_for(int32_t ckpt0_seq_len) const noexcept {
        if (seq_len <= 0 || ckpt0_seq_len != seq_len + 1) return false;
        if (!needs_carry()) {
            return carry_pos[0] == -1 && carry_pos[1] == -1 && carry_pos[2] == -1;
        }
        const int32_t expected_pos = seq_len - 1; // P - 2 (even)
        return carry_pos[0] == expected_pos && carry_pos[1] == expected_pos && carry_pos[2] == expected_pos &&
               carry_ckv.size() == kCarryFloats && carry_cscore.size() == kCarryFloats;
    }

    uint64_t host_bytes() const noexcept {
        return static_cast<uint64_t>(carry_ckv.capacity()) * sizeof(float) +
               static_cast<uint64_t>(carry_cscore.capacity()) * sizeof(float);
    }

    void release_buffers() {
        std::vector<float>().swap(carry_ckv);
        std::vector<float>().swap(carry_cscore);
    }
};

// Share eligibility covering both regular checkpoints (0/1) and pre-<think> (2).
inline constexpr bool share_snapshot_eligible(
    bool snap_valid,
    bool snap_resident,
    int32_t snap_seq_len,
    int32_t ckpt_id,
    int32_t hit_len,
    bool pre_think_enabled,
    bool pre_think_valid_for_hit
) noexcept {
    if (!is_pre_think_ckpt(ckpt_id)) {
        return ds41::prefix_resume::share_snapshot_eligible(snap_valid, snap_resident, snap_seq_len, hit_len);
    }
    return pre_think_enabled && snap_valid && !snap_resident && hit_len > 0 &&
           snap_seq_len == hit_len + 1 && pre_think_valid_for_hit;
}

// Deterministic per-slot capture arming from CMD_FORWARD metadata (identical on every rank).
struct CaptureTarget {
    int32_t slot_id        = -1;
    int32_t prompt_seq_len = 0;  // P = positions[tail] + 1
    int32_t tail_row       = -1;
    bool    is_think_end   = false;
    bool    needs_carry    = false;
};

inline void find_capture_targets(
    const int32_t* slot_ids,
    const int32_t* token_ids,
    const int32_t* positions,
    int M,
    uint32_t prompt_total_len,
    bool lm_head_last_row_only,
    bool lm_head_slice_tails_only,
    bool skip_lm_head,
    int max_slots,
    std::vector<CaptureTarget>& out
) {
    out.clear();
    if (!slot_ids || !token_ids || !positions || M <= 0 || max_slots <= 0) return;
    // Decode calls always have prompt_total_len == 0 and neither last_row_only nor slice_tails_only.
    const bool is_prefill =
        (prompt_total_len > 1u) || (!skip_lm_head && (lm_head_last_row_only || lm_head_slice_tails_only));
    if (!is_prefill) return;

    for (int m = 0; m < M; ++m) {
        const bool is_slice_tail = (m == M - 1) || (slot_ids[m + 1] != slot_ids[m]);
        if (!is_slice_tail) continue;
        const int32_t sl = slot_ids[m];
        if (sl < 0 || sl >= max_slots) continue;
        const int32_t pos = positions[m];
        if (pos < 0) continue;
        const int32_t seq_end = pos + 1;
        if (prompt_total_len > 1u) {
            if (static_cast<uint32_t>(seq_end) != prompt_total_len) continue;
        } else if (skip_lm_head) {
            continue;
        }
        const bool think_end = (seq_end >= ds41::kPromptCkptMinTokens) && (token_ids[m] == ds41::kThinkStartTokenId);
        CaptureTarget t{};
        t.slot_id = sl;
        t.prompt_seq_len = seq_end;
        t.tail_row = m;
        t.is_think_end = think_end;
        t.needs_carry = think_end && needs_carry_capture(seq_end);
        out.push_back(t);
    }
}

// Which rank and local row own batch index `batch_row` under contiguous SP stride `sp_stride`.
struct SpCarryOwner {
    int32_t rank      = -1;
    int32_t local_row = -1;
    constexpr bool valid() const noexcept { return rank >= 0 && local_row >= 0; }
};

inline constexpr SpCarryOwner sp_carry_owner(int32_t batch_row, int32_t sp_stride, int32_t world_size) noexcept {
    if (batch_row < 0 || sp_stride <= 0 || world_size <= 0) return {};
    const int32_t r = batch_row / sp_stride;
    if (r < 0 || r >= world_size) return {};
    return {r, batch_row - r * sp_stride};
}

} // namespace ds41::pre_think_ckpt
