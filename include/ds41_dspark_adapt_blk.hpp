#pragma once

// ============================================================================
// include/ds41_dspark_adapt_blk.hpp — draft depth from recent acceptance
//
// Two independent switches, both on by default since v0.13.0 (off under DS41_CONC_UNIFY=0):
//   DS41_DSPARK_C8_ADAPT_BLK=1  C=8..16: one DSpark block of 3, 5 or 7 per step for the whole batch,
//                               instead of the fixed DS41_DSPARK_C16_BLK. From C=8 up, history copies
//                               may also use up to 8 tokens, whatever the block is.
//   DS41_DSPARK_C2_ADAPT_K7=1   C=2..7: a request that keeps accepting whole blocks drafts 7 tokens.
//
// Lossless: shared-Gumbel and greedy verification emit the target's own draw at every position,
// whatever was drafted. Exact Block/Token verification under BINV=1 never uses these policies,
// because its random stream depends on the depth. Rank 0 decides; the depth travels in the draft
// command and every rank derives the same block from it.
//
// The verify planner (ds41_profiled_budget.hpp) runs after the draft. It decides which drafted rows
// are verified, but it cannot give back the time a deeper draft has already cost.
// ============================================================================

#include "ds41_config.h"
#include "ds41_dspark_tile.hpp"
#include "ds41_plan_before_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ds41::adapt_blk {

inline constexpr int kShortBlk = 3;
inline constexpr int kMidBlk   = 5; // the block DSpark was trained on
inline constexpr int kLongBlk  = 7;
inline constexpr int kMaxCopy  = 8;

inline constexpr int kNarrowMinBatch = 2;
inline constexpr int kWideMinBatch   = 8;
// C=8..16 uses the whole-batch 3/5/7 depth controller; B > 16 on TP4 uses plan_wide_physical_blocks().
inline constexpr int kWideMaxBatch = 16;
// The short QKV, output-projection and mHC paths of the draft body end at 128 rows.
inline constexpr int kMaxBodyRows = 128;

static_assert(kWideMaxBatch * kLongBlk <= kMaxBodyRows);
static_assert(kWideMaxBatch * (kLongBlk + 1) <= ds41::kMaxVerifyRows);
static_assert(kMaxBodyRows <= ds41::kDsparkRouterRows);

// Score = expected accepted run length, counted up to kMidBlk tokens.
inline constexpr float kStartScore = 1.5f;
inline constexpr float kWeight     = 0.2f;
inline constexpr float kMidScore   = 1.8f; // above: block 5
inline constexpr float kLongScore  = 3.0f; // above: block 7

inline float unit(float p) noexcept {
    return std::isfinite(p) ? std::max(0.0f, std::min(p, 1.0f)) : 0.0f;
}

// Accepted run of one step, corrected for what the step could not show. `survival[d]` is the planner's
// probability that drafts 0..d are all accepted, for all `drafted` tokens. A rejected row ends the run,
// so the count is exact. When every verified row was accepted the run is cut off by the budget or the
// block: the missing depths count with their probability given the accepted prefix. Without this a
// batch at block 3 never sees a run above 3 and stays there.
inline float expected_run(const float* survival, int drafted, int verified, int accepted) noexcept {
    if (!survival || drafted <= 0) return 0.0f;
    const int k = std::min(drafted, kMaxCopy);
    const int n = std::max(0, std::min(verified, k));
    const int a = std::max(0, std::min(accepted, n));
    if (a < n || n >= kMidBlk) return static_cast<float>(std::min(a, kMidBlk));
    const float base = n > 0 ? unit(survival[n - 1]) : 1.0f;
    if (base <= 1e-6f) return static_cast<float>(n);
    const float per_token = std::pow(unit(survival[k - 1]), 1.0f / static_cast<float>(k));
    float run = static_cast<float>(n);
    float s = base;
    for (int d = n; d < kMidBlk; ++d) {
        s = d < k ? std::min(s, unit(survival[d])) : s * per_token;
        run += s / base;
    }
    return run;
}

// Per-request state. Only this request's own verified steps enter it.
struct RunScore {
    float value = kStartScore;

    void observe(const float* survival, int drafted, int verified, int accepted) noexcept {
        if (!survival || drafted <= 0) return;
        value += kWeight * (expected_run(survival, drafted, verified, accepted) - value);
    }
};

// Every request at `depth` must fit with its root row, so no request loses its drafts to another one.
inline constexpr bool fits(int batch, int depth, int verify_limit, int draft_row_limit) noexcept {
    return batch > 0 && depth > 0 && batch * (depth + 1) <= verify_limit &&
           batch * depth <= draft_row_limit && batch * depth <= kMaxBodyRows;
}

// Block for a C=8..16 step. The draft cost follows the deepest request, so all requests share one block,
// chosen from their mean score. `configured_blk` (DS41_DSPARK_C16_BLK: 2, 3, or 0 for the standard 5)
// is the floor and the fallback; `max_blk` is the engine's draft limit.
inline constexpr int wide_block(float mean_score, int configured_blk, int max_blk, int batch,
                                int verify_limit, int draft_row_limit) noexcept {
    const int low = (configured_blk == 2 || configured_blk == kShortBlk) ? configured_blk : kMidBlk;
    if (batch < kWideMinBatch || batch > kWideMaxBatch) return low;
    if (mean_score > kLongScore && max_blk >= kLongBlk && fits(batch, kLongBlk, verify_limit, draft_row_limit)) {
        return kLongBlk;
    }
    if (mean_score > kMidScore && max_blk >= kMidBlk && fits(batch, kMidBlk, verify_limit, draft_row_limit)) {
        return kMidBlk;
    }
    return low;
}

// Depth of one request at C=2..7: 7 while its score stays high, else the current cap.
inline constexpr int narrow_depth(float score, int current_cap, int max_blk, int batch,
                                  int verify_limit, int draft_row_limit) noexcept {
    const bool promote = batch >= kNarrowMinBatch && batch < kWideMinBatch && current_cap >= kMidBlk &&
                         score > kLongScore && max_blk >= kLongBlk &&
                         fits(batch, kLongBlk, verify_limit, draft_row_limit);
    return promote ? std::max(current_cap, kLongBlk) : current_cap;
}

struct StepLimits {
    int batch           = 0;
    int depth_cap       = 0; // min(DS41_SPEC_K, B18 cap); below 5 it is an explicit limit and stays
    int max_depth       = 0; // DS41_DRAFT_MAX
    int configured_blk  = 0; // DS41_DSPARK_C16_BLK
    int verify_limit    = 0; // verify rows of one step
    int draft_row_limit = 0; // rows of one draft body
};

// Updates the depth cap of every request for this step and returns the short-block cap that still
// applies (0 = lifted). `score(i)` is request i's RunScore value.
template <typename ScoreAt>
inline int plan_depths(const StepLimits& in, ScoreAt&& score, int* caps) noexcept {
    if (in.batch < kNarrowMinBatch || in.batch > kWideMaxBatch || in.depth_cap < kMidBlk) return in.configured_blk;
    if (in.batch < kWideMinBatch) {
        for (int i = 0; i < in.batch; ++i) {
            caps[i] = narrow_depth(score(i), caps[i], in.max_depth, in.batch, in.verify_limit, in.draft_row_limit);
        }
        return in.configured_blk;
    }
    float sum = 0.0f;
    for (int i = 0; i < in.batch; ++i) sum += score(i);
    const int blk = wide_block(sum / static_cast<float>(in.batch), in.configured_blk, in.max_depth, in.batch,
                               in.verify_limit, in.draft_row_limit);
    if (blk < kMidBlk) return in.configured_blk;
    std::fill_n(caps, in.batch, blk);
    return 0;
}

// Longest history copy for one request. It costs no draft time, so the block does not limit it, only
// the verify rows left after `rows_used` and `rows_reserved` (roots and caps of the requests after it).
inline constexpr int copy_cap(int neural_cap, int verify_limit, int rows_used, int rows_reserved) noexcept {
    if (neural_cap <= 0) return 0;
    const int spare = verify_limit - rows_used - rows_reserved - 1; // 1 = this request's root
    return std::max(neural_cap, std::min(kMaxCopy, spare));
}

// Prior acceptance per copied token by matched suffix length, from a C=8 decode trace (7,080 matches
// in the requests' own output). The request's own copy history replaces it after a few copies.
inline constexpr float  kCopyPriorShort = 0.62f; // matched 4..7 tokens
inline constexpr float  kCopyPriorLong  = 0.72f; // matched 8 tokens or more
inline constexpr double kCopyPriorCount = 2.0;

// Probability that `depth` copied tokens are all accepted. `km` is the request's Kaplan-Meier survival
// at that depth over its last `history` copies.
inline float copy_survival(int depth, int match_len, double km, int history) noexcept {
    if (depth <= 0) return 1.0f;
    const double prior = std::pow(static_cast<double>(match_len >= 8 ? kCopyPriorLong : kCopyPriorShort), depth);
    const double n = std::max(0, history);
    return unit(static_cast<float>((kCopyPriorCount * prior + n * km) / (kCopyPriorCount + n)));
}

// Draft-cost factor of the verify planner, whose per-request cost was measured at block 5.
inline constexpr float draft_cost_scale(int body_blk, bool adaptive) noexcept {
    if (body_blk <= 0 || body_blk == kMidBlk || (body_blk > kMidBlk && !adaptive)) return 1.0f;
    return static_cast<float>(body_blk) / static_cast<float>(kMidBlk);
}

// ============================================================================
// Cost-Aware Physical DSpark Block Planner for Wide Ordinary TP4 Decode (B > 16)
//
// Evaluates within the existing <= 192 body-row/tile & M <= 512 envelope (0 B extra VRAM):
//   - Incumbent b = 3 (<= 64 lanes/tile = <= 192 body rows)
//   - Genuine physical b = 2 (<= 64 lanes/tile = <= 128 body rows -> restores P12/P17F + 1 Y-tile!)
//   - Selective K = 5 on highest-survival subset (<= 32 lanes/tile = <= 160 body rows <= 192)
//   - Selective K = 7 on highest-survival subset (<= 24 lanes/tile = <= 168 body rows <= 192)
//   - Roots/copy-only N = 0
// Preserves B <= 16, non-TP4, causal refiner, and explicit low depth caps 100% untouched.
// ============================================================================

inline constexpr int kWideSelectiveK5TileLanes = 32; // 32 * 5 = 160 <= 192 fast-body rows
inline constexpr int kWideSelectiveK7TileLanes = 24; // 24 * 7 = 168 <= 192 fast-body rows

struct WidePhysicalBlockLimits {
    int   world_size         = ds41::kWorldSize;
    int   batch              = 0;
    int   depth_cap          = 0;   // min(DS41_SPEC_K, operator cap); < 5 => explicit low cap, leave untouched
    int   max_depth          = kLongBlk;
    int   configured_blk     = kShortBlk; // DS41_DSPARK_C16_BLK (0, 2, or 3)
    int   verify_limit       = ds41::kMaxVerifyRows;
    int   max_body_rows      = ds41::profiled_budget::kWideMaxRows;
    bool  use_causal_refiner = false;
    bool  wide_step_by_chats = false;
    float mean_ctx           = 0.0f;
    float switch_margin      = ds41::plan_before_draft::kDefaultSwitchMargin;
    int   hysteresis_steps   = ds41::plan_before_draft::kDefaultHysteresis;
};

struct WidePhysicalBlockPlan {
    bool             active                = false;
    int              chosen_n              = 0;
    int              chosen_blk            = 0;
    int              actual_body_blk       = 0;
    int              physical_blk_override = 0; // 2 => send kDraftFlagBodyBlk2, else 0
    int              step_c16_blk          = 0;
    int              chosen_m              = 0;
    int              body_rows_d           = 0;
    int              tile_cap              = ds41::kMaxActiveRequests;
    int              max_tile_rows         = 0;
    float            expected_tokens       = 0.0f;
    float            step_ms               = 0.0f;
    float            expected_tps          = 0.0f;
    bool             switched_regime       = false;
    std::vector<int> slot_k;
};

inline WidePhysicalBlockPlan plan_wide_physical_blocks(
    const ds41::plan_before_draft::SlotInput* slots,
    const WidePhysicalBlockLimits& lim,
    const ds41::profiled_budget::CostTable& cost,
    ds41::plan_before_draft::HysteresisState& hyst,
    uint64_t epoch
) {
    namespace pbd = ds41::plan_before_draft;
    WidePhysicalBlockPlan out{};
    if (!slots || lim.world_size != ds41::kWorldSize ||
        lim.batch <= kWideMaxBatch || lim.batch > ds41::kMaxSlots ||
        lim.use_causal_refiner || lim.depth_cap < kMidBlk) {
        return out;
    }

    const int n_b = lim.batch;
    int num_elig = 0;
    for (int i = 0; i < n_b; ++i) {
        if (slots[i].allow_neural && slots[i].max_k > 0) ++num_elig;
    }

    const int cost_row_cap = cost.allow_wide_rows
        ? ds41::profiled_budget::kWideMaxRows
        : ds41::profiled_budget::kExtMaxRows;
    const int verify_cap = std::max(n_b, std::min(lim.verify_limit, cost_row_cap));
    const int max_k_allowed = std::min(lim.max_depth, pbd::kMaxDepth);
    const int cfg_blk = (lim.configured_blk == 2 || lim.configured_blk == kShortBlk)
        ? lim.configured_blk : kShortBlk;

    pbd::PlanLimits pbd_lim{};
    pbd_lim.max_verify_rows    = verify_cap;
    pbd_lim.max_body_rows      = lim.max_body_rows;
    pbd_lim.max_draft_k        = max_k_allowed;
    pbd_lim.configured_c16_blk = lim.configured_blk;
    pbd_lim.use_causal_refiner = false;
    pbd_lim.wide_step_by_chats = lim.wide_step_by_chats;
    pbd_lim.allow_b2           = true;
    pbd_lim.allow_b3           = (lim.configured_blk != 2);
    pbd_lim.allow_b5           = (max_k_allowed >= kMidBlk && lim.configured_blk != 2);
    pbd_lim.allow_b7           = (max_k_allowed >= kLongBlk && lim.configured_blk != 2);
    pbd_lim.mean_ctx           = lim.mean_ctx;
    pbd_lim.switch_margin      = std::max(0.0f, lim.switch_margin);
    pbd_lim.hysteresis_steps   = std::max(1, lim.hysteresis_steps);

    struct Pair { int n; int blk; };
    Pair cands[24];
    int n_cands = 0;
    auto push_pair = [&](int nv, int bv) {
        if (nv < 0 || nv > num_elig) return;
        if (nv == 0) bv = 0;
        else if (bv <= 0 || bv > max_k_allowed) return;
        for (int i = 0; i < n_cands; ++i) {
            if (cands[i].n == nv && cands[i].blk == bv) return;
        }
        if (n_cands < 24) cands[n_cands++] = {nv, bv};
    };

    // 1. Roots/copy-only baseline.
    push_pair(0, 0);
    if (num_elig > 0) {
        // 2. Incumbent b=3 (or configured b=2) & genuine physical b=2 (<= 128 body rows/tile).
        if (pbd_lim.allow_b3) {
            push_pair(num_elig, kShortBlk);
            if (num_elig > ds41::kMaxActiveRequests) push_pair(ds41::kMaxActiveRequests, kShortBlk);
        }
        push_pair(num_elig, 2);
        if (num_elig > ds41::kMaxActiveRequests) push_pair(ds41::kMaxActiveRequests, 2);

        // 3. Selective K=5 subset (<= 32 lanes/tile = <= 160 body rows <= 192; 2 tiles if M<=512 fits).
        if (pbd_lim.allow_b5) {
            push_pair(std::min(num_elig, kWideSelectiveK5TileLanes), kMidBlk);
            if (num_elig > kWideSelectiveK5TileLanes &&
                verify_cap >= n_b + 2 * kWideSelectiveK5TileLanes * kMidBlk) {
                push_pair(std::min(num_elig, 2 * kWideSelectiveK5TileLanes), kMidBlk);
            }
        }
        // 4. Selective K=7 subset (<= 24 lanes/tile = <= 168 body rows <= 192; 2 tiles if M<=512 fits).
        if (pbd_lim.allow_b7) {
            push_pair(std::min(num_elig, kWideSelectiveK7TileLanes), kLongBlk);
            if (num_elig > kWideSelectiveK7TileLanes &&
                verify_cap >= n_b + 2 * kWideSelectiveK7TileLanes * kLongBlk) {
                push_pair(std::min(num_elig, 2 * kWideSelectiveK7TileLanes), kLongBlk);
            }
        }
    }

    // Seed initial hysteresis incumbent to the shipped baseline (num_elig, cfg_blk) when
    // multi-step hysteresis is requested so cold-start steps never chatter before evidence arrives.
    if (hyst.last_b != n_b && pbd_lim.hysteresis_steps > 1 && num_elig > 0) {
        hyst.last_b         = n_b;
        hyst.last_n         = num_elig;
        hyst.last_blk       = cfg_blk;
        hyst.pending_n      = -1;
        hyst.pending_blk    = 0;
        hyst.pending_streak = 0;
    }
    if (hyst.last_b == n_b && hyst.last_n >= 0 && hyst.last_n <= num_elig) {
        push_pair(hyst.last_n, hyst.last_blk);
    }

    pbd::detail::CandidateEval best{};
    pbd::detail::CandidateEval incumbent{};
    for (int ci = 0; ci < n_cands; ++ci) {
        auto ev = pbd::detail::eval_candidate(slots, n_b, cands[ci].n, cands[ci].blk, pbd_lim, cost, epoch);
        if (!ev.valid) continue;
        if (hyst.last_b == n_b && hyst.last_n == cands[ci].n && hyst.last_blk == cands[ci].blk) {
            incumbent = ev;
        }
        if (!best.valid ||
            ev.rate_tok_per_ms > best.rate_tok_per_ms + 1e-7f ||
            (std::fabs(ev.rate_tok_per_ms - best.rate_tok_per_ms) <= 1e-7f && ev.body_d < best.body_d)) {
            best = std::move(ev);
        }
    }
    if (!best.valid) return out;

    pbd::detail::CandidateEval chosen = best;
    const float margin   = pbd_lim.switch_margin;
    const int   req_hyst = pbd_lim.hysteresis_steps;
    if (incumbent.valid) {
        const bool same_regime = (best.actual_n == incumbent.actual_n &&
                                  best.actual_body_blk == incumbent.actual_body_blk);
        if (same_regime) {
            hyst.pending_n = -1;
            hyst.pending_blk = 0;
            hyst.pending_streak = 0;
            chosen = best;
        } else if (best.rate_tok_per_ms > incumbent.rate_tok_per_ms * (1.0f + margin)) {
            if (hyst.pending_n == best.actual_n && hyst.pending_blk == best.blk) {
                ++hyst.pending_streak;
            } else {
                hyst.pending_n = best.actual_n;
                hyst.pending_blk = best.blk;
                hyst.pending_streak = 1;
            }
            if (hyst.pending_streak >= req_hyst) {
                chosen = best;
                out.switched_regime = true;
                hyst.last_n = chosen.actual_n;
                hyst.last_blk = (chosen.actual_n > 0) ? chosen.blk : 0;
                hyst.pending_n = -1;
                hyst.pending_blk = 0;
                hyst.pending_streak = 0;
            } else {
                chosen = incumbent;
            }
        } else {
            hyst.pending_n = -1;
            hyst.pending_blk = 0;
            hyst.pending_streak = 0;
            chosen = incumbent;
        }
    } else {
        hyst.last_b = n_b;
        hyst.last_n = chosen.actual_n;
        hyst.last_blk = (chosen.actual_n > 0) ? chosen.blk : 0;
        hyst.pending_n = -1;
        hyst.pending_blk = 0;
        hyst.pending_streak = 0;
    }

    int actual_n = 0;
    int actual_max_k = 0;
    for (int i = 0; i < n_b; ++i) {
        if (chosen.slot_k[static_cast<size_t>(i)] > 0) {
            ++actual_n;
            actual_max_k = std::max(actual_max_k, chosen.slot_k[static_cast<size_t>(i)]);
        }
    }
    hyst.last_b = n_b;
    hyst.last_n = actual_n;
    hyst.last_blk = (actual_n > 0) ? chosen.blk : 0;

    if (actual_n > 0) {
        hyst.zero_draft_streak = 0u;
    } else {
        const auto probe = pbd::detail::maybe_apply_zero_draft_probe(
            slots, n_b, verify_cap, lim.max_body_rows, lim.max_depth,
            /*use_causal_refiner=*/false, lim.configured_blk, lim.wide_step_by_chats,
            lim.mean_ctx, cost, hyst);
        if (probe.triggered) {
            const int res_cfg_short = (lim.configured_blk == 2 || lim.configured_blk == kShortBlk)
                ? lim.configured_blk : 0;
            const bool res_wide_mark = ds41::predraft_p27d::wide_step_mark(
                lim.wide_step_by_chats, n_b, probe.actual_n, probe.actual_max_k,
                probe.step_c16_blk, /*binv_exact_bv_step=*/false);
            const int probe_tile_cap = ds41::dspark_tile::resolve_dispatch_tile_cap(
                probe.actual_n, probe.actual_max_k, /*use_causal_refiner=*/false, res_cfg_short,
                lim.max_body_rows, /*binv_exact_bv_step=*/false, res_wide_mark, /*physical_blk_override=*/0);
            int probe_max_tile = 0;
            int rem = probe.actual_n;
            while (rem > 0) {
                const int tn = std::min(rem, probe_tile_cap);
                const int tb = pbd::runtime_tile_dspark_body_blk(
                    tn, probe.actual_max_k, /*use_causal_refiner=*/false, res_cfg_short,
                    lim.max_body_rows, res_wide_mark, /*physical_blk_override=*/0);
                probe_max_tile = std::max(probe_max_tile, tn * tb);
                rem -= tn;
            }
            out.active                = true;
            out.chosen_n              = probe.actual_n;
            out.chosen_blk            = probe.actual_body_blk;
            out.actual_body_blk       = probe.actual_body_blk;
            out.physical_blk_override = 0;
            out.step_c16_blk          = probe.step_c16_blk;
            out.chosen_m              = probe.chosen_m;
            out.body_rows_d           = probe.body_rows_d;
            out.tile_cap              = probe_tile_cap;
            out.max_tile_rows         = probe_max_tile;
            out.expected_tokens       = probe.expected_tokens;
            out.step_ms               = probe.step_ms;
            out.expected_tps          = probe.expected_tps;
            out.slot_k                = std::move(probe.slot_k);
            return out;
        }
    }

    const int res_cfg_short = (lim.configured_blk == 2 || lim.configured_blk == kShortBlk)
        ? lim.configured_blk : 0;
    const int res_override = (actual_n > 0 && actual_max_k > 0 && actual_max_k <= 2 &&
                              chosen.physical_blk_override == 2)
        ? 2 : 0;
    const int res_step_short = (res_override == 2)
        ? 2
        : ((actual_n > 0 && res_cfg_short > 0 && actual_max_k <= res_cfg_short) ? res_cfg_short : 0);
    const bool res_wide_mark = (actual_n > 0) && ds41::predraft_p27d::wide_step_mark(
        lim.wide_step_by_chats, n_b, actual_n, actual_max_k, res_step_short, /*binv_exact_bv_step=*/false);
    int res_primary_blk = 0;
    const int res_body_d = (actual_n > 0)
        ? pbd::tiled_dspark_body_rows(actual_n, actual_max_k, /*use_causal_refiner=*/false, res_cfg_short,
                                      lim.max_body_rows, res_wide_mark, &res_primary_blk, res_override)
        : 0;
    const int res_tile_cap = (actual_n > 0)
        ? ds41::dspark_tile::resolve_dispatch_tile_cap(
              actual_n, actual_max_k, /*use_causal_refiner=*/false, res_cfg_short,
              lim.max_body_rows, /*binv_exact_bv_step=*/false, res_wide_mark, res_override)
        : ds41::kMaxActiveRequests;
    int max_tile_rows = 0;
    if (actual_n > 0) {
        int rem = actual_n;
        while (rem > 0) {
            const int tn = std::min(rem, res_tile_cap);
            const int tb = pbd::runtime_tile_dspark_body_blk(
                tn, actual_max_k, /*use_causal_refiner=*/false, res_cfg_short,
                lim.max_body_rows, res_wide_mark, res_override);
            max_tile_rows = std::max(max_tile_rows, tn * tb);
            rem -= tn;
        }
    }
    const float res_step_ms = pbd::modeled_step_ms_for_body(res_body_d, chosen.m, n_b, lim.mean_ctx, cost);

    out.active                = true;
    out.chosen_n              = actual_n;
    out.chosen_blk            = (actual_n > 0) ? chosen.blk : 0;
    out.actual_body_blk       = (actual_n > 0) ? res_primary_blk : 0;
    out.physical_blk_override = res_override;
    out.step_c16_blk          = res_step_short;
    out.chosen_m              = chosen.m;
    out.body_rows_d           = res_body_d;
    out.tile_cap              = res_tile_cap;
    out.max_tile_rows         = max_tile_rows;
    out.expected_tokens       = chosen.expected;
    out.step_ms               = res_step_ms;
    out.expected_tps          = (chosen.expected / res_step_ms) * 1000.0f;
    out.slot_k                = std::move(chosen.slot_k);
    return out;
}

} // namespace ds41::adapt_blk
