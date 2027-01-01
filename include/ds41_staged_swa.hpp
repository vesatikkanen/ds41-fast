#pragma once
// ============================================================================
// include/ds41_staged_swa.hpp — Per-Pass Staged SWA-128 & 2:1 Carry Transaction
//   + High-M Long-Copy Cost Model & Front-of-Step Multi-Slot Copy Planner
//
// Why per-pass staging is mandatory for K > 15 (and especially n = K + 1 > 128):
//   The live SWA ring has 128 entries per (slot, layer). Writing n > 128
//   speculative rows directly into the ring overwrites row 0 with row 128
//   before accept/reject; even a full pre-pass snapshot cannot restore row 0
//   when row 128 is rejected because the snapshot never saw row 0.
//   Staging every layer's would-be SWA row into a per-pass [num_layers, M_max, 512]
//   BF16 buffer (~7.5 MiB at M_max = 192, 40 layers) leaves the live ring
//   untouched during forward; historical reads use the unchanged live ring and
//   same-pass causal reads use kv_win_cur via batch_win_prev. After verification
//   yields e kept rows, commit scatters only j in [max(0, e - 128), e) to
//   (base_pos + j) & 127 (<= 128 distinct cells, one writer per cell, 0-ULP).
//
//   For 2:1 compressed KV sources (layers 2, 8, 14), even-position inputs are
//   journaled by global batch row m in [3, M_max, 512] FP32 (~2.25 MiB), so
//   exact odd-length carry rollback runs in O(1) for any K <= 191 and any mix
//   of concurrent slots.
// ============================================================================

#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ds41::staged_swa {

inline constexpr int kMaxCopyKLong     = kMaxVerifyRows - 1; // 191 (M = 192 max verify rows)
inline constexpr int kDefaultLongCopyK = 127;                // Default opt-in cap (M = 128 canonical bucket)
inline constexpr int kMaxStagedRows    = kMaxVerifyRows;     // 192

static_assert(kMaxCopyKLong > kv_layout::kMaxCopyK, "Long copy cap must exceed legacy kMaxCopyK");
static_assert(kDefaultLongCopyK > kv_layout::kMaxCopyK && kDefaultLongCopyK <= kMaxCopyKLong);

// Per-rank device memory footprint of the per-pass staged transaction buffers.
constexpr size_t staged_win_bytes(int num_layers) noexcept {
    return static_cast<size_t>(num_layers > 0 ? num_layers : 0) *
           static_cast<size_t>(kMaxStagedRows) * static_cast<size_t>(kHeadDim) * sizeof(uint16_t);
}

constexpr size_t staged_even_vec_bytes() noexcept {
    return 3u * static_cast<size_t>(kMaxStagedRows) * static_cast<size_t>(kHeadDim) * sizeof(float);
}

constexpr size_t staged_even_meta_bytes() noexcept {
    return 3u * static_cast<size_t>(kMaxStagedRows) * sizeof(int32_t);
}

constexpr size_t staged_total_bytes(int num_layers) noexcept {
    return staged_win_bytes(num_layers) + 2u * staged_even_vec_bytes() + 2u * staged_even_meta_bytes();
}

// True iff any snapshot item in the verify pass exceeds legacy in-place snapshot capacity (K > 15).
inline bool needs_staged_swa_pass(const int32_t* snap_ks, int count) noexcept {
    if (!snap_ks || count <= 0) return false;
    for (int i = 0; i < count; ++i) {
        if (snap_ks[i] > kv_layout::kMaxCopyK) return true;
    }
    return false;
}

struct StagedSlotSpan {
    int32_t slot_id         = -1;
    int32_t base_pos        = 0;
    int32_t batch_start_row = 0;
    int32_t row_count       = 0;
    bool    has_spec_snap   = false;
};

// Fail-closed validation and span extraction for a staged speculative verify pass.
// Every slot in `slot_ids[0..M-1]` (including K=0 neighbor slots) must form one contiguous
// ascending position run starting at `slot_seq_lens[slot]`, with M <= kMaxStagedRows and
// no active fork branches.
inline bool validate_and_plan_staged_pass(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    const int32_t* snap_slots,
    const int32_t* snap_ks,
    int B_snap,
    int max_slots,
    const int* slot_seq_lens,
    bool has_active_fork,
    std::vector<StagedSlotSpan>& out_spans
) {
    out_spans.clear();
    if (has_active_fork || !slot_ids || !positions || !slot_seq_lens ||
        M <= 0 || M > kMaxStagedRows || max_slots <= 0 || B_snap < 0) {
        return false;
    }
    if (B_snap > 0 && (!snap_slots || !snap_ks)) return false;

    std::vector<int32_t> slot_to_span(static_cast<size_t>(max_slots), -1);
    int m = 0;
    while (m < M) {
        const int32_t s = slot_ids[m];
        if (s < 0 || s >= max_slots) return false;
        if (slot_to_span[static_cast<size_t>(s)] >= 0) return false; // non-contiguous / duplicate slot run
        const int32_t base_pos = static_cast<int32_t>(slot_seq_lens[s]);
        if (positions[m] != base_pos) return false;
        int end = m + 1;
        while (end < M && slot_ids[end] == s) {
            if (positions[end] != base_pos + (end - m)) return false;
            ++end;
        }
        slot_to_span[static_cast<size_t>(s)] = static_cast<int32_t>(out_spans.size());
        out_spans.push_back(StagedSlotSpan{s, base_pos, m, end - m, false});
        m = end;
    }

    for (int i = 0; i < B_snap; ++i) {
        const int32_t s = snap_slots[i];
        const int32_t k = snap_ks[i];
        if (s < 0 || s >= max_slots || k < 0 || k > kMaxCopyKLong) return false;
        const int32_t idx = slot_to_span[static_cast<size_t>(s)];
        if (idx < 0) return false;
        auto& span = out_spans[static_cast<size_t>(idx)];
        if (k + 1 > span.row_count) return false;
        span.has_spec_snap = true;
    }
    return !out_spans.empty();
}

// Pure indexing rule for scattering kept staged SWA rows to the 128-entry live ring.
// Retains exactly j in [max(0, e - 128), e) where e = clamp(new_len - base_pos, 0, row_count).
// Every retained j maps to a distinct ring cell (base_pos + j) & 127 (0 write races, 0-ULP exact).
inline bool compute_staged_swa_commit_range(
    int base_pos,
    int batch_start_row,
    int row_count,
    int new_len,
    int& out_first_j,
    int& out_keep_count
) noexcept {
    out_first_j = 0;
    out_keep_count = 0;
    if (base_pos < 0 || batch_start_row < 0 || row_count <= 0 ||
        batch_start_row + row_count > kMaxStagedRows || new_len < base_pos) {
        return false;
    }
    const int e = std::min(row_count, new_len - base_pos);
    if (e <= 0) return true;
    const int keep = std::min(e, kSwaWindow);
    out_first_j = e - keep;
    out_keep_count = keep;
    return true;
}

enum class StagedCarrySource : uint8_t {
    Clear         = 0u, // even new_len: no pending even carry
    KeepLive      = 1u, // live carry_pos already equals new_len - 1
    FromSnap      = 2u, // pre-pass snap_carry_pos equals new_len - 1
    FromStagedRow = 3u, // staged even journal at global batch row `staged_row_m`
    Missing       = 4u, // fallback clear (should never occur on valid trajectories)
};

struct StagedCarryPlan {
    StagedCarrySource source       = StagedCarrySource::Clear;
    int32_t           target_even  = -1;
    int32_t           staged_row_m = -1;
};

// Pure O(1) 2:1 odd-token carry restore rule for a staged speculative pass.
inline StagedCarryPlan compute_staged_carry_source(
    int base_pos,
    int batch_start_row,
    int row_count,
    int new_len,
    int live_carry_pos,
    int snap_carry_pos
) noexcept {
    StagedCarryPlan plan{};
    if ((new_len & 1) == 0) {
        plan.source = StagedCarrySource::Clear;
        return plan;
    }
    const int target_even = new_len - 1;
    plan.target_even = target_even;
    if (live_carry_pos == target_even) {
        plan.source = StagedCarrySource::KeepLive;
        return plan;
    }
    if (snap_carry_pos == target_even) {
        plan.source = StagedCarrySource::FromSnap;
        return plan;
    }
    const int rel = target_even - base_pos;
    if (rel >= 0 && rel < row_count && (batch_start_row + rel) < kMaxStagedRows) {
        plan.source = StagedCarrySource::FromStagedRow;
        plan.staged_row_m = batch_start_row + rel;
        return plan;
    }
    plan.source = StagedCarrySource::Missing;
    return plan;
}

// ============================================================================
// High-M Long-Copy Cost Model & Canonical Bucket Snapping
//
// Keeps TreeCostV2Config::primary_ms() untouched for clean rebasing while
// avoiding the 3.63 ms/row M>9 linear extrapolation cliff on long copy runs.
// ============================================================================

// Live 4x DGX Spark Ring4 calibrated M > 16 staged-SWA cost model:
// Crossing M = 16 (K = 15) -> M >= 17 exits the M <= 16 fast paths (sharded mHC,
// LDG.256 router, W1/Attn L2PF) and enters has_spec_snapshot=3 staged-SWA
// (measured: M=16 ~47 ms, M=20 ~67 ms, M=32 ~85 ms, M=48 ~110 ms, M=64 ~135 ms, M=128 ~220 ms;
//  model:    M=16 44.7 ms, M=20 62.3 ms, M=32 79.1 ms, M=48 101.5 ms, M=64 123.9 ms, M=128 213.5 ms).
inline constexpr double kDefaultTp4StagedEntryMs      = 12.0; // M=16 -> M>=17 fast-path cliff + staged-SWA transition
inline constexpr double kDefaultTp4LongCopyMarginalMs = 1.40; // calibrated GB10 M=17..192 marginal row cost (ms/row)

inline double long_copy_step_ms(
    const c1::TreeCostV2Config& cost_v2,
    int k,
    double kv_delta_ms,
    double drafter_saved_ms
) noexcept {
    const double kv = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    const double saved = (std::isfinite(drafter_saved_ms) && drafter_saved_ms > 0.0) ? drafter_saved_ms : 0.0;
    const int eff_k = std::max(0, k);
    double verify_ms = 0.0;
    if (eff_k <= kv_layout::kMaxCopyK) {
        // K <= 15 uses the exact legacy in-place verify path; match primary_ms(k) bit-for-bit
        // so enabling DS41_EDIT_COPY_LONG is strictly monotonic and never alters K <= 15 selection.
        verify_ms = cost_v2.primary_ms(eff_k);
    } else {
        // Scale high-M (>16) staged-SWA entry cliff and marginal slope by the active rank's M=8
        // anchor, anchored monotonically above primary_ms(kMaxCopyK) (K=15, M=16).
        const double ref_m8 = c1::TreeCostV2Config::kDefaultStepMs[8];
        const double scale = (ref_m8 > 0.0 && cost_v2.step_ms[8] > 0.0)
            ? std::max(1.0, cost_v2.step_ms[8] / ref_m8)
            : 1.0;
        const double entry_ms = kDefaultTp4StagedEntryMs * scale;
        const double marginal_ms = kDefaultTp4LongCopyMarginalMs * scale;
        verify_ms = cost_v2.primary_ms(kv_layout::kMaxCopyK) +
                    entry_ms +
                    static_cast<double>(eff_k - kv_layout::kMaxCopyK) * marginal_ms;
    }
    return std::max(5.0, verify_ms + kv - saved);
}

// Snap C=1 long-copy K > 15 down to a canonical CUDA-Graph decode bucket (M = K + 1 in
// {16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96, 128, 160, 192}) so long copies stay 100% graphed.
inline constexpr int snap_long_copy_k(int k, int max_k) noexcept {
    const int clamped = (k < max_k) ? k : max_k;
    if (clamped <= kv_layout::kMaxCopyK) return clamped;
    const int bucket_m = runtime::prev_or_eq_canonical_decode_bucket(clamped + 1);
    return (bucket_m > kv_layout::kMaxCopyK + 1) ? (bucket_m - 1) : kv_layout::kMaxCopyK;
}

// ============================================================================
// Front-of-Step Multi-Slot Copy Bypass Planner
//
// Evaluates candidate copy drafts BEFORE DSpark neural batch formation so
// strong copy-winning slots bypass DSpark completely (k_neural = 0, neural_idx = -1),
// while sharing the verify_limit (<= 192) row budget fairly across all active slots.
// ============================================================================

struct FrontCopyCandidate {
    bool                 eligible            = false;
    int                  room                = 0;     // hard max drafts for this slot (pos, gen, max_k)
    int                  planned_neural_k    = 0;     // baseline neural draft cap if not bypassing
    float                expected_neural_acc = 0.0f;  // request-local expected neural accepted drafts
    std::vector<int32_t> tokens;
    std::vector<float>   cum_survival;                // cumulative prefix survival s[j] = P(first j+1 accept)
};

struct FrontCopyDecision {
    bool                 bypass_neural = false;
    int                  chosen_k      = 0;
    std::vector<int32_t> tokens;
    std::vector<float>   cum_survival;
};

struct FrontCopyPlanSummary {
    int  winners           = 0;
    int  total_copy_rows   = 0;
    int  remaining_neural  = 0;
    bool all_slots_bypass  = false;
};

inline FrontCopyPlanSummary plan_front_multislot_copies(
    const std::vector<FrontCopyCandidate>& cands,
    int verify_limit,
    int min_copy_k,
    float row_worth,
    double front_margin,
    uint64_t epoch,
    std::vector<FrontCopyDecision>& out_decisions
) {
    const int B = static_cast<int>(cands.size());
    out_decisions.assign(static_cast<size_t>(B), FrontCopyDecision{});
    FrontCopyPlanSummary summary{};
    if (B <= 0 || verify_limit <= B) {
        summary.remaining_neural = B;
        return summary;
    }

    // 1. Identify front-of-step copy winners whose useful copy prefix beats neural drafting.
    std::vector<uint8_t> is_winner(static_cast<size_t>(B), 0u);
    std::vector<int> max_useful(static_cast<size_t>(B), 0);
    int total_planned_neural = 0;
    for (int i = 0; i < B; ++i) {
        const auto& c = cands[static_cast<size_t>(i)];
        total_planned_neural += std::max(0, c.planned_neural_k);
        const int avail = std::min<int>({
            c.room,
            static_cast<int>(c.tokens.size()),
            static_cast<int>(c.cum_survival.size())
        });
        if (c.eligible && avail >= min_copy_k) {
            double copy_useful = 0.0;
            int good_prefix = 0;
            for (int j = 0; j < avail; ++j) {
                const float s = c.cum_survival[static_cast<size_t>(j)];
                if (s < row_worth) break;
                copy_useful += static_cast<double>(s);
                ++good_prefix;
            }
            const double neural_baseline = std::max(
                static_cast<double>(min_copy_k - 1),
                std::min(static_cast<double>(std::max(0, c.planned_neural_k)),
                         static_cast<double>(std::max(0.0f, c.expected_neural_acc))));
            if (good_prefix >= min_copy_k && copy_useful >= neural_baseline + front_margin) {
                is_winner[static_cast<size_t>(i)] = 1u;
                max_useful[static_cast<size_t>(i)] = good_prefix;
            }
        }
    }

    // 2. Atomically admit copy winners at `min_copy_k` rows while preserving full `planned_neural_k`
    //    for every non-admitted slot and `B + sum_admitted(alloc_k) + sum_rest(planned_neural_k) <= verify_limit`.
    //    Winners whose net delta `(min_copy_k - planned_neural_k) <= 0` free or preserve rows;
    //    positive-delta winners are ranked by first-`min_copy_k` survival sum with epoch-rotated tie-break.
    const int row_budget = verify_limit - B;
    const int rot = (B > 0) ? static_cast<int>(epoch % static_cast<uint64_t>(B)) : 0;
    std::vector<uint8_t> admitted(static_cast<size_t>(B), 0u);
    std::vector<int> alloc_k(static_cast<size_t>(B), 0);
    int reserved_rows = total_planned_neural;

    struct SeedCand {
        int    idx;
        int    delta;
        double seed_surv;
        int    tie;
    };
    std::vector<SeedCand> seed_cands;
    seed_cands.reserve(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        if (!is_winner[static_cast<size_t>(i)]) continue;
        double ssum = 0.0;
        for (int j = 0; j < min_copy_k; ++j) ssum += static_cast<double>(cands[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)]);
        const int delta = min_copy_k - std::max(0, cands[static_cast<size_t>(i)].planned_neural_k);
        seed_cands.push_back({i, delta, ssum, (i - rot + B) % B});
    }
    // Admit row-saving / row-neutral winners first so they release headroom for others.
    std::sort(seed_cands.begin(), seed_cands.end(), [](const SeedCand& a, const SeedCand& b) {
        const bool a_nonpos = (a.delta <= 0);
        const bool b_nonpos = (b.delta <= 0);
        if (a_nonpos != b_nonpos) return a_nonpos;
        if (std::fabs(a.seed_surv - b.seed_surv) > 1e-4) return a.seed_surv > b.seed_surv;
        return a.tie < b.tie;
    });
    for (const auto& sc : seed_cands) {
        // Row-saving/row-neutral swaps (delta <= 0) strictly reduce or preserve total reserved rows,
        // so always admit them even when the initial neural reservation exceeded row_budget.
        if (sc.delta <= 0 || reserved_rows + sc.delta <= row_budget) {
            admitted[static_cast<size_t>(sc.idx)] = 1u;
            alloc_k[static_cast<size_t>(sc.idx)] = min_copy_k;
            reserved_rows += sc.delta;
        }
    }

    // 3. Distribute remaining spare rows across admitted copy winners by highest next-token
    //    survival, with shallower-depth then epoch-rotated tie-break.
    int spare_rows = std::max(0, row_budget - reserved_rows);
    while (spare_rows > 0) {
        int best_i = -1;
        float best_s = -1.0f;
        int best_k = kMaxStagedRows + 1;
        int best_tie = B + 1;
        for (int i = 0; i < B; ++i) {
            if (!admitted[static_cast<size_t>(i)]) continue;
            const int cur = alloc_k[static_cast<size_t>(i)];
            if (cur >= max_useful[static_cast<size_t>(i)]) continue;
            const float s = cands[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(cur)];
            const int tie = (i - rot + B) % B;
            // Prefer higher survival; on near-ties (within 1e-4) prefer shallower depth then epoch-rotated slot.
            const bool better =
                (best_i < 0) ||
                (s > best_s + 1e-4f) ||
                (std::fabs(s - best_s) <= 1e-4f &&
                 (cur < best_k || (cur == best_k && tie < best_tie)));
            if (better) {
                best_i = i;
                best_s = s;
                best_k = cur;
                best_tie = tie;
            }
        }
        if (best_i < 0) break;
        ++alloc_k[static_cast<size_t>(best_i)];
        --spare_rows;
    }

    // 4. Finalize admitted winners; non-admitted slots keep their neural budget cleanly.
    for (int i = 0; i < B; ++i) {
        const int k = alloc_k[static_cast<size_t>(i)];
        if (admitted[static_cast<size_t>(i)] && k >= min_copy_k) {
            const auto& c = cands[static_cast<size_t>(i)];
            auto& d = out_decisions[static_cast<size_t>(i)];
            d.bypass_neural = true;
            d.chosen_k = k;
            d.tokens.assign(c.tokens.begin(), c.tokens.begin() + k);
            d.cum_survival.assign(c.cum_survival.begin(), c.cum_survival.begin() + k);
            ++summary.winners;
            summary.total_copy_rows += k;
        } else {
            ++summary.remaining_neural;
        }
    }
    summary.all_slots_bypass = (summary.winners == B && B > 0);
    return summary;
}

// Materialize already-previewed read-only copies onto slots that `plan_before_draft` left
// unselected (`neural_slot_k[i] == 0`), guaranteeing preview == compaction == execution and
// `B + sum(neural_slot_k) + sum(chosen_k) <= verify_limit`.
inline FrontCopyPlanSummary materialize_unselected_copy_previews(
    const std::vector<FrontCopyCandidate>& previews,
    const std::vector<int>& neural_slot_k,
    int verify_limit,
    int min_copy_k,
    float row_worth,
    uint64_t epoch,
    std::vector<FrontCopyDecision>& out_decisions
) {
    const int B = static_cast<int>(previews.size());
    out_decisions.assign(static_cast<size_t>(B), FrontCopyDecision{});
    FrontCopyPlanSummary summary{};
    if (B <= 0 || static_cast<int>(neural_slot_k.size()) != B || verify_limit <= B) {
        summary.remaining_neural = B;
        return summary;
    }

    int used_neural_rows = 0;
    std::vector<uint8_t> cand_ok(static_cast<size_t>(B), 0u);
    std::vector<int> max_useful(static_cast<size_t>(B), 0);
    for (int i = 0; i < B; ++i) {
        const int nk = std::max(0, neural_slot_k[static_cast<size_t>(i)]);
        used_neural_rows += nk;
        if (nk > 0) continue;
        const auto& c = previews[static_cast<size_t>(i)];
        const int avail = std::min<int>({
            c.room,
            static_cast<int>(c.tokens.size()),
            static_cast<int>(c.cum_survival.size())
        });
        if (!c.eligible || avail < min_copy_k) continue;
        int g = 0;
        while (g < avail && c.cum_survival[static_cast<size_t>(g)] >= row_worth) ++g;
        if (g >= min_copy_k) {
            cand_ok[static_cast<size_t>(i)] = 1u;
            max_useful[static_cast<size_t>(i)] = g;
        }
    }

    int spare_rows = std::max(0, verify_limit - B - used_neural_rows);
    const int rot = static_cast<int>(epoch % static_cast<uint64_t>(B));

    struct SeedCand {
        int    idx;
        double seed_surv;
        int    tie;
    };
    std::vector<SeedCand> seeds;
    seeds.reserve(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        if (!cand_ok[static_cast<size_t>(i)]) continue;
        double ssum = 0.0;
        for (int j = 0; j < min_copy_k; ++j) ssum += static_cast<double>(previews[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(j)]);
        seeds.push_back({i, ssum, (i - rot + B) % B});
    }
    std::sort(seeds.begin(), seeds.end(), [](const SeedCand& a, const SeedCand& b) {
        if (std::fabs(a.seed_surv - b.seed_surv) > 1e-4) return a.seed_surv > b.seed_surv;
        return a.tie < b.tie;
    });

    std::vector<uint8_t> admitted(static_cast<size_t>(B), 0u);
    std::vector<int> alloc_k(static_cast<size_t>(B), 0);
    for (const auto& sc : seeds) {
        if (spare_rows < min_copy_k) break;
        admitted[static_cast<size_t>(sc.idx)] = 1u;
        alloc_k[static_cast<size_t>(sc.idx)] = min_copy_k;
        spare_rows -= min_copy_k;
    }

    while (spare_rows > 0) {
        int best_i = -1;
        float best_s = -1.0f;
        int best_k = kMaxStagedRows + 1;
        int best_tie = B + 1;
        for (int i = 0; i < B; ++i) {
            if (!admitted[static_cast<size_t>(i)]) continue;
            const int cur = alloc_k[static_cast<size_t>(i)];
            if (cur >= max_useful[static_cast<size_t>(i)]) continue;
            const float s = previews[static_cast<size_t>(i)].cum_survival[static_cast<size_t>(cur)];
            const int tie = (i - rot + B) % B;
            const bool better =
                (best_i < 0) ||
                (s > best_s + 1e-4f) ||
                (std::fabs(s - best_s) <= 1e-4f &&
                 (cur < best_k || (cur == best_k && tie < best_tie)));
            if (better) {
                best_i = i;
                best_s = s;
                best_k = cur;
                best_tie = tie;
            }
        }
        if (best_i < 0) break;
        ++alloc_k[static_cast<size_t>(best_i)];
        --spare_rows;
    }

    for (int i = 0; i < B; ++i) {
        const int k = alloc_k[static_cast<size_t>(i)];
        if (admitted[static_cast<size_t>(i)] && k >= min_copy_k) {
            const auto& c = previews[static_cast<size_t>(i)];
            auto& d = out_decisions[static_cast<size_t>(i)];
            d.bypass_neural = true;
            d.chosen_k = k;
            d.tokens.assign(c.tokens.begin(), c.tokens.begin() + k);
            d.cum_survival.assign(c.cum_survival.begin(), c.cum_survival.begin() + k);
            ++summary.winners;
            summary.total_copy_rows += k;
        } else if (neural_slot_k[static_cast<size_t>(i)] > 0) {
            ++summary.remaining_neural;
        }
    }
    summary.all_slots_bypass = (summary.winners == B && B > 0);
    return summary;
}

} // namespace ds41::staged_swa
