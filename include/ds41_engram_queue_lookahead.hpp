#pragma once

// ============================================================================
// include/ds41_engram_queue_lookahead.hpp — Engram lookahead across prompts
//
// The Engram lookahead reads the rows of a prompt's next chunk while the GPU still runs L15..L39 of the current
// one. A final chunk has no next chunk, so the first chunk of the prompt behind it used to start its NVMe reads
// cold. `DS41_ENGRAM_QUEUE_LOOKAHEAD` (default 1 with three or four ranks, 0 with fewer; an explicit value wins) uses the
// lookahead of a final chunk for that prompt.
//
// Rank 0 predicts the next turn with the scheduler's own planner and sends the choice in the lookahead header that
// every rank already understands. A wrong guess costs reads, never a result: a prefetched batch is used only for
// the same slot, positions and tokens, and a prompt that starts at position 0 has no older context.
//
// Decode steps between the two chunks reuse the prefetch buffers. The rows then survive only in the hot cache.
// ============================================================================

#include "ds41_config.h"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ds41::engram_queue_lookahead {

inline constexpr int32_t kMinRows = 128; // minimum rows for cross-prompt queue lookahead
// Same-prompt continuation lookahead (`other_prompt == false`) admits any positive tail
// (e.g. a 56-row tail after 4x32K pairs on a 131,128-token prompt), while cross-prompt queue
// lookahead stays at `kMinRows` so short arrivals do not thrash decode hot-cache reads.
inline constexpr int32_t next_chunk_lookahead_min_rows(bool other_prompt) noexcept {
    return other_prompt ? kMinRows : 1;
}
// With streams decoding, the next decode step waits for reads that outlast the current chunk. Its last 25 layers take
// several times as long as the reads for the same number of rows.
inline constexpr int32_t kMaxRowsPerCurrentRow = 4;

// `env` is the value of DS41_ENGRAM_QUEUE_LOOKAHEAD. Unset: on with three or four ranks (`world >= 3`).
inline constexpr bool enabled(const char* env, int world) noexcept {
    return parse_bool_with_default(env, world >= 3);
}

struct Prompt {
    PrefillQueueItem item;
    int32_t slot_id    = -1;
    bool    from_start = false; // nothing prefilled, adopted or resumed: its first chunk starts at position 0
};

struct Turn {
    int32_t slot_id   = -1; // of the prompt whose final chunk runs now
    int32_t rows      = 0;
    int32_t max_chunk = 0;
    int32_t short_thresh = 0;
    int32_t max_short    = 0;
    bool    others_decode = false; // a decode step may run before the next prompt
    bool    hot_cache     = false;
};

struct Next {
    uint64_t request_id = 0;
    int32_t  rows       = 0; // 0: nothing to prefetch
};

// `waiting`: every prompt in the prefill queue except the current one. `fairness` is a copy: this is no turn.
inline Next pick(const std::vector<Prompt>& waiting, const Turn& now, PrefillFairness fairness, const PrefillOrder& order) {
    if (now.others_decode && !now.hot_cache) return {};
    std::vector<PrefillQueueItem> queue;
    queue.reserve(waiting.size());
    for (const auto& p : waiting) queue.push_back(p.item);
    const auto plan = plan_interleaved_prefill(queue, now.max_chunk, now.short_thresh, now.max_short, &fairness, order);
    if (plan.empty()) return {};
    const int32_t rows = std::min(plan[0].chunk_tokens, now.max_chunk); // a short prompt may be longer than a chunk
    // Several short prompts run batched. One alone does not: with packed short prefill it has up to 2,048 rows.
    if (plan[0].is_short && (plan.size() > 1u || rows <= prefill_short_prompt_threshold(true))) return {};
    if (rows < kMinRows) return {};
    if (now.others_decode && static_cast<int64_t>(rows) > static_cast<int64_t>(now.rows) * kMaxRowsPerCurrentRow) return {};
    for (const auto& p : waiting) {
        if (p.item.request_id != plan[0].request_id) continue;
        if (!p.from_start || p.slot_id < 0 || p.slot_id == now.slot_id) return {};
        return {p.item.request_id, rows};
    }
    return {};
}

} // namespace ds41::engram_queue_lookahead
