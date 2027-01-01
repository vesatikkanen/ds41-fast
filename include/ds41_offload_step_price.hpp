#pragma once

// What a decode step costs while a part of the routed experts is on NVMe (one or two ranks).
//
// One table for all planners of drafts: the governor (ds41_tp2_dynamic_k.hpp), the knapsack of several requests
// (ds41_tp2_knapsack_k.hpp) and, where `kBudgetPrices` is set, the row budget (ds41_profiled_budget.hpp). They share one
// formula, KnapsackKAllocator::ver_ms_at(). A price decides which drafts a step verifies, so it changes the speed and
// never a token. Nothing here reads a clock.

#include "ds41_nvme_offload_spec.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ds41::offload_price {

// Milliseconds. The time of the experts themselves comes on top: it follows from their number and the bandwidths.
struct StepPrice {
    double layer_ms          = 0.50;  // per layer: attention, mHC, router, shared expert and a share of the LM head
    double row_ms            = 0.010; // per layer and verified row
    double draft_pass_ms     = 1.5;   // fixed launch/embed overhead of one draft pass
    double draft_depth_ms    = 0.35;  // per depth of the pass
    double draft_token_ms    = 0.12;  // per drafted token
    double read_share        = 1.0;   // part of the uncovered read time that a layer really waits
    double read_skew         = 0.08;  // growth of that wait per cold expert above kSkewFreeColds, at 4 or more requests
    double score_skew        = 0.0;   // the same as a cut of the score, for the governor
    double draft_row_experts = 3.5;   // distinct routed expert draws added by each draft row
    double hot_expert_pool   = 140.0; // effective distinct-expert occupancy pool per layer
    double cold_dram_mult    = 2.0;   // DRAM traffic multiplier for cold experts (DMA write + uncached cold read)
    double role_pipe_factor  = 0.78;  // Role-Major W13->W2 exposed NVMe transfer factor on the split path
    bool   poisson_nvme_wait = true;  // exact per-layer Poisson-tail wait expectation (vs mean-only overlap)

    double draft_ms(uint32_t requests, uint32_t depth) const noexcept {
        if (requests == 0u || depth == 0u) return 0.0;
        return draft_pass_ms + static_cast<double>(depth) * (draft_depth_ms + draft_token_ms * static_cast<double>(requests));
    }
};

// Cold experts per layer that the reads of one layer hide behind its resident experts.
inline constexpr double kSkewFreeColds = 2.5;

// Two ranks:
//   - `kTwoRankUniform`: C=1 lone-stream governor (kept unchanged so single-stream behavior is bit-identical).
//   - `kTwoRankEach`: C>=2 multi-request knapsack and row-budget model calibrated to GB10 TP=2 stage profiles
//     (non-MoE 20..26 ms/step, compact expert reads, 0.86 ms single-miss NVMe wait, Poisson-tail overlap,
//     DSpark ~4.8..5.7 ms at C=4 K=4..5, and dual-drive tail skew above kSkewFreeColds).
inline constexpr StepPrice kTwoRankUniform{0.72, 0.008, 0.0, 0.52, 0.16, 1.0, 0.0, 0.06, 2.45, 96.0, 1.0, 0.67, false};
inline constexpr StepPrice kTwoRankEach{0.50, 0.010, 1.5, 0.35, 0.12, 1.0, 0.08, 0.0, 3.5, 140.0, 2.0, 0.78, true};

struct PlannerPrices {
    StepPrice lone    = kTwoRankUniform; // governor, one request
    StepPrice uniform = kTwoRankUniform; // governor, several requests
    StepPrice each    = kTwoRankEach;    // knapsack and row budget, several requests
};

// One rank, several requests: single NVMe drive (read_skew = 0), calibrated to GB10 TP=1 stage profiles
// (non-MoE 35..46 ms/step, 1.27 ms single-miss NVMe wait with Role-Major overlap, DSpark ~8.2..10.1 ms
// at C=4 K=4..5 with linear per-depth scaling, Poisson-tail wait).
inline constexpr StepPrice kOneRankGroup{0.88, 0.020, 0.5, 1.45, 0.12, 1.0, 0.0, 0.0, 3.5, 140.0, 2.0, 0.68, true};

// DS41_OFFLOAD_ROW_PLAN, how a step of several requests plans its drafts. Sum of
//   1 = the prices of kOneRankGroup for the governor and the knapsack (one rank only; default on for W=1)
//   2 = the row budget uses the live-p_cold offload model instead of the frozen four-rank table (default on for W=1,2)
//   4 = when the plan drafts at all, every request drafts to its full depth and the row budget picks the rows
//   8 = above kWideRequests requests, more rows than kNarrowRows or the requests themselves cost as much as past the split
//       path (one rank only; default on for W=1)
inline constexpr unsigned kGroupPrices  = 1u;
inline constexpr unsigned kBudgetPrices = 2u;
inline constexpr unsigned kDraftDeep    = 4u;
inline constexpr unsigned kNarrowMany   = 8u;

inline constexpr uint32_t kWideRequests = 6u;
inline constexpr uint32_t kNarrowRows   = 8u;

// DS41_OFFLOAD_TAIL_PRICE=1, four requests on one rank: compare marginal ms per row with the value of a token.
// The first two depths add about 175 * p_cold misses, later rows 230 * p_cold. Keep confident
// prefixes even on a cold start, and the first copy row so the request keeps getting feedback.
template <class Survival>
inline int tail_depth(int k, double p_cold, bool copy, Survival survival) noexcept {
    const double token_ms = 19.0 + 140.0 * p_cold;
    for (int d = copy ? 2 : 1; d <= k; ++d) {
        const double row_ms = 2.35 + 1.277 * p_cold * (d <= 2 ? 175.0 : 230.0);
        if (survival(d) < std::min(0.75, row_ms / token_ms)) return d - 1;
    }
    return k;
}

// Rows of the split decode path that the planners may fill in a step of `requests`. `split_rows`: what the path holds, 0 =
// no split path. Only the planners see the smaller number, so a step may still use the whole path.
inline uint32_t planned_row_limit(int world_size, unsigned row_plan, uint32_t requests, uint32_t split_rows) noexcept {
    if (world_size != 1 || (row_plan & kNarrowMany) == 0u || requests <= kWideRequests || requests > split_rows) return split_rows;
    return std::min(split_rows, std::max(kNarrowRows, requests));
}

// Rows that a planned step stays inside if the plan does (keep_inside_split_limit). Above kNarrowRows requests the requests
// alone fill the planners' number, so it would leave no row to try the drafter again (DynamicKGovernor::reserve_probe_row).
inline uint32_t step_row_limit(uint32_t requests, uint32_t planned_limit, uint32_t split_rows) noexcept {
    return requests > kNarrowRows ? split_rows : planned_limit;
}

inline unsigned row_plan_from_env(int world_size) noexcept {
    const unsigned def = world_size == 1
        ? (kGroupPrices | kBudgetPrices | kNarrowMany)
        : (world_size == 2 ? kBudgetPrices : 0u);
    const char* v = std::getenv("DS41_OFFLOAD_ROW_PLAN");
    if (!ds41::tp::uses_nvme_offload(world_size)) return 0u;
    if (!v || !*v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return (end == v || *end != '\0' || x < 0 || x > 15) ? def : static_cast<unsigned>(x);
}

inline PlannerPrices for_world(int world_size, unsigned row_plan) noexcept {
    PlannerPrices p{};
    if (world_size != 1) return p;
    p.lone.layer_ms *= ds41::tp3_cost::offload_scale(1).ram.first_row / ds41::tp3_cost::offload_scale(2).ram.first_row;
    p.uniform = p.lone;
    if ((row_plan & kGroupPrices) != 0u) {
        p.uniform = p.each = kOneRankGroup;
    }
    return p;
}

} // namespace ds41::offload_price
