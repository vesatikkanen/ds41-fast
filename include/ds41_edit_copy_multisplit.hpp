// include/ds41_edit_copy_multisplit.hpp:
// Pure const multi-split neural+copy prefix splicing and exact fixed-M
// multiple-choice DP for EditCopy across B=1 and B=2..16 decode steps.
//
// Invariants:
// - Strictly read-only on EditCopy (`const EditCopy*`): never calls catch_up(),
//   never mutates cursors/history/RNG, and catches exceptions without resetting
//   the caller's EditCopy instance.
// - O(1) fast-path when no slot has a live caught-up cursor (zero probes, zero
//   DP transitions, zero heap allocations on pure prose).
// - At B=2..16, compares strictly at the incumbent verify row count M_inc
//   (fixed R_free = sum of unlocked incumbent draft rows), preserving exact
//   cost bucket and CUDA graph key.
// - Deduplicates splices whose suffix matches the neural draft tokens at the
//   same positions (never treats agreement as independent evidence), and
//   requires a positive expected-token margin over the unmodified incumbent.
// - Strictly 0-ULP lossless: affects only which draft tokens are proposed into
//   the exact target verification pass (same target weights, logits, RNG, and
//   right-censored neural calibration via k_neural + sam_chain_tokens).
#ifndef DS41_EDIT_COPY_MULTISPLIT_HPP
#define DS41_EDIT_COPY_MULTISPLIT_HPP

#include "ds41_edit_copy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ds41::edit_copy_ms {

inline constexpr int    kMaxDpSlots      = 16;
inline constexpr int    kMaxTotalK       = ds41::kv_layout::kMaxCopyK; // 15
inline constexpr int    kMaxProbesPerSlot = 2;
inline constexpr int    kMaxDpExtra      = kMaxDpSlots * kMaxTotalK;   // 240 (<= 112 at M <= 128)
inline constexpr float  kMinSplitReach          = ds41::edit_copy::kRowWorth; // 0.5f
inline constexpr double kMinLongTailPrefixReach = 0.65;
inline constexpr double kSwitchMinGain          = 0.05;
inline constexpr double kTieEps                 = 1e-9;

// Choose up to 2 distinct high-reach split points 1 <= j <= min(k_avail, cap_k - kMinCopyK)
// with cumulative reach surv[j - 1] >= kMinSplitReach:
//   1. j_hi: largest legal j with reach >= 0.50 (covers behind-all when neural is confident).
//   2. j_drop: split in [1, j_hi - 1] with the largest drop (surv[j - 1] - surv[j]),
//      breaking ties toward larger j (falls back to j_hi - 1 on flat curves).
inline int select_split_points(
    int k_avail,
    int cap_k,
    const float* surv,
    int (&out_splits)[kMaxProbesPerSlot]
) noexcept {
    if (!surv || k_avail < 1) return 0;
    const int max_j = std::min(k_avail, cap_k - ds41::edit_copy::kMinCopyK);
    if (max_j < 1) return 0;

    int j_hi = 0;
    for (int j = max_j; j >= 1; --j) {
        if (surv[j - 1] >= kMinSplitReach) {
            j_hi = j;
            break;
        }
    }
    if (j_hi == 0) return 0;

    out_splits[0] = j_hi;
    if (j_hi < 2) return 1;

    int best_j = j_hi - 1;
    float best_drop = -1.0f;
    for (int j = j_hi - 1; j >= 1; --j) {
        // surv is clamped non-increasing; compare drop into the next neural depth.
        const float next_s = (j < k_avail) ? surv[j] : 0.0f;
        const float drop = surv[j - 1] - next_s;
        if (drop > best_drop) {
            best_drop = drop;
            best_j = j;
        }
    }
    out_splits[1] = best_j;
    return 2;
}

struct SlotOption {
    int32_t k_neural   = 0;     // neural prefix length j (== k_total when pure neural)
    int32_t k_total    = 0;     // total draft length L = j + copy_len
    double  value      = 0.0;   // weighted expected accepted drafts (excluding root)
    bool    is_splice  = false;
    int8_t  probe_idx  = -1;    // 0 or 1 into SlotCandidateTable::probed_draft, -1 for pure neural
};

struct SlotCandidateTable {
    int32_t cap_k        = 0;
    int32_t k_avail      = 0;
    int32_t k_inc        = 0;
    double  weight       = 1.0;
    bool    has_splice   = false;
    int     num_probed   = 0;
    int32_t probed_j[kMaxProbesPerSlot]{};
    ds41::edit_copy::Draft probed_draft[kMaxProbesPerSlot]{};
    double     pure_neural_val[kMaxTotalK + 1]{};
    bool       valid[kMaxTotalK + 1]{};
    SlotOption opt[kMaxTotalK + 1]{};
};

// Pure const slot probe: builds the full legal option table for one pure-neural slot.
// Never calls catch_up(), never mutates `ec`, and swallows any exception cleanly.
inline void probe_slot_options(
    const ds41::edit_copy::EditCopy* ec,
    int copy_cap_in,
    int k_avail_in,
    int k_inc_in,
    double weight,
    const int32_t* neural_tokens,
    const float* raw_surv,
    int raw_surv_n,
    bool require_right_ratio,
    SlotCandidateTable& out,
    bool prior_phase_only = false
) noexcept {
    out = SlotCandidateTable{};
    const int k_avail = std::clamp(k_avail_in, 0, std::min(kMaxTotalK, raw_surv_n));
    const int copy_cap = std::clamp(copy_cap_in, 0, kMaxTotalK);
    const int slot_max_k = std::max(k_avail, copy_cap);
    const int k_inc = std::clamp(k_inc_in, 0, k_avail);
    out.cap_k   = slot_max_k;
    out.k_avail = k_avail;
    out.k_inc   = k_inc;
    out.weight  = (std::isfinite(weight) && weight > 0.0) ? weight : 1.0;

    // Sanitize neural survival to non-increasing in [0, 1], matching profiled_budget::plan().
    float surv[kMaxTotalK]{};
    double cum_neural[kMaxTotalK + 1]{};
    float prev = 1.0f;
    for (int m = 0; m < k_avail; ++m) {
        const float raw = raw_surv ? raw_surv[m] : 0.0f;
        const float p = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev)) : 0.0f;
        surv[m] = p;
        prev = p;
        cum_neural[m + 1] = cum_neural[m] + static_cast<double>(p);
    }

    for (int L = 0; L <= k_avail; ++L) {
        const double v = out.weight * cum_neural[L];
        out.pure_neural_val[L] = v;
        out.valid[L] = true;
        out.opt[L] = SlotOption{L, L, v, false, -1};
    }

    // O(1) fast path: skip completely when EditCopy is absent, uncaught-up, idle, or low-hit.
    if (!ec || !neural_tokens || k_avail < 1 || copy_cap < 1 + ds41::edit_copy::kMinCopyK) return;
    if (!ec->is_caught_up() || !ec->has_live_cursor()) return;
    if (prior_phase_only && !ec->has_multi_confirmed_copy(ds41::edit_copy::EditCopy::kMultiMinLitBytes)) return;
    if (require_right_ratio && !ec->right_one_in(ds41::edit_copy::kChatsRightOneIn)) return;

    int splits[kMaxProbesPerSlot]{};
    const int n_splits = select_split_points(k_avail, copy_cap, surv, splits);
    if (n_splits <= 0) return;
    const bool probed_k_avail = (splits[0] == k_avail);

    for (int si = 0; si < n_splits; ++si) {
        const int j = splits[si];
        const int suffix_cap = copy_cap - j;
        if (suffix_cap < ds41::edit_copy::kMinCopyK) continue;

        ds41::edit_copy::Draft d{};
        try {
            d = ec->propose(suffix_cap, neural_tokens, j, prior_phase_only);
        } catch (...) {
            continue;
        }
        if (d.n < ds41::edit_copy::kMinCopyK) continue;
        if (d.n > suffix_cap) d.n = suffix_cap;

        const int p_idx = out.num_probed++;
        out.probed_j[p_idx] = j;
        out.probed_draft[p_idx] = d;

        const double reach = static_cast<double>(surv[j - 1]);
        double copy_chain = 1.0;
        double copy_sum = 0.0;
        bool matches_neural_prefix = true;
        bool prefix_agreed_all_neural = true;
        for (int t = 1; t <= d.n; ++t) {
            const int L = j + t;
            if (L > copy_cap) break;
            if (L <= k_avail) {
                if (d.token[t - 1] != neural_tokens[L - 1]) {
                    matches_neural_prefix = false;
                    prefix_agreed_all_neural = false;
                }
            } else {
                matches_neural_prefix = false;
            }
            const float raw_p = d.p[t - 1];
            const double p_copy = std::isfinite(raw_p) ? std::clamp(static_cast<double>(raw_p), 0.0, 1.0) : 0.0;
            copy_chain *= p_copy;
            copy_sum += copy_chain;
            if (t < ds41::edit_copy::kMinCopyK) continue;

            // Never treat agreement with an existing neural token sequence as independent evidence:
            // (1) for L <= k_avail, deduplicate identical chains in favor of pure neural length L;
            // (2) for j < k_avail and L > k_avail where the copy agreed with every remaining neural
            //     token [j..k_avail-1] and j == k_avail was already probed, defer to the canonical
            //     behind-all split so neural calibration on [j..k_avail-1] is preserved.
            if (matches_neural_prefix) continue;
            if (j < k_avail && L > k_avail && prefix_agreed_all_neural && probed_k_avail) continue;

            const double cand_val = out.weight * (cum_neural[j] + reach * copy_sum);
            if (!out.valid[L] || cand_val > out.opt[L].value + kTieEps) {
                out.valid[L] = true;
                out.opt[L] = SlotOption{j, L, cand_val, true, static_cast<int8_t>(p_idx)};
                out.has_splice = true;
            }
        }
    }
}

struct DpResult {
    bool    improved      = false;
    double  incumbent_val = 0.0;
    double  best_val      = 0.0;
    int32_t chosen_len[kMaxDpSlots]{};
    int32_t chosen_k_neural[kMaxDpSlots]{};
    int8_t  chosen_probe[kMaxDpSlots]{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
};

// Exact fixed-budget multiple-choice DP over U <= 16 unlocked pure-neural slots at exact
// total extra draft rows R_free == sum(slots[u].k_inc). Fixed L1-resident stack buffers
// (~7.7 KiB), zero heap allocations, <= 28,928 transitions at B=16, R_free<=112.
inline DpResult solve_fixed_budget_dp(
    const SlotCandidateTable* slots,
    int U,
    int R_free,
    double min_gain = kSwitchMinGain
) noexcept {
    DpResult res{};
    if (!slots || U <= 0 || U > kMaxDpSlots || R_free <= 0 || R_free > kMaxDpExtra) return res;

    int inc_sum = 0;
    double inc_val = 0.0;
    bool any_splice_cand = false;
    for (int u = 0; u < U; ++u) {
        const int ki = slots[u].k_inc;
        if (ki < 0 || ki > slots[u].k_avail || !slots[u].valid[ki]) return res;
        inc_sum += ki;
        inc_val += slots[u].pure_neural_val[ki];
        any_splice_cand |= slots[u].has_splice;
        res.chosen_len[u] = ki;
        res.chosen_k_neural[u] = ki;
        res.chosen_probe[u] = -1;
    }
    res.incumbent_val = inc_val;
    res.best_val = inc_val;
    if (inc_sum != R_free || !any_splice_cand) return res;

    constexpr double kNegInf = -1e300;
    double dp_prev[kMaxDpExtra + 1];
    double dp_cur[kMaxDpExtra + 1];
    uint8_t back[kMaxDpSlots][kMaxDpExtra + 1];

    dp_prev[0] = 0.0;
    for (int r = 1; r <= R_free; ++r) dp_prev[r] = kNegInf;

    int max_r = 0;
    for (int u = 0; u < U; ++u) {
        const auto& sl = slots[u];
        const int next_max_r = std::min(R_free, max_r + sl.cap_k);
        for (int r = 0; r <= next_max_r; ++r) {
            dp_cur[r] = kNegInf;
            back[u][r] = 0u;
        }
        for (int prev_r = 0; prev_r <= max_r; ++prev_r) {
            const double base = dp_prev[prev_r];
            if (base <= kNegInf * 0.5) continue;
            const int L_hi = std::min(sl.cap_k, R_free - prev_r);
            for (int L = 0; L <= L_hi; ++L) {
                if (!sl.valid[L]) continue;
                const double cand = base + sl.opt[L].value;
                const int nr = prev_r + L;
                if (cand > dp_cur[nr]) {
                    dp_cur[nr] = cand;
                    back[u][nr] = static_cast<uint8_t>(L);
                }
            }
        }
        for (int r = 0; r <= next_max_r; ++r) dp_prev[r] = dp_cur[r];
        for (int r = next_max_r + 1; r <= R_free; ++r) dp_prev[r] = kNegInf;
        max_r = next_max_r;
    }

    if (max_r < R_free || dp_prev[R_free] <= inc_val + min_gain) return res;

    // Backtrack and validate exact budget conservation and at least one real splice.
    int32_t bt_len[kMaxDpSlots]{};
    int32_t bt_kn[kMaxDpSlots]{};
    int8_t  bt_pr[kMaxDpSlots]{};
    int rem = R_free;
    bool uses_splice = false;
    for (int u = U - 1; u >= 0; --u) {
        const int L = static_cast<int>(back[u][rem]);
        if (L < 0 || L > slots[u].cap_k || L > rem || !slots[u].valid[L]) return res;
        const auto& op = slots[u].opt[L];
        bt_len[u] = L;
        bt_kn[u]  = op.k_neural;
        bt_pr[u]  = op.is_splice ? op.probe_idx : static_cast<int8_t>(-1);
        if (op.is_splice) uses_splice = true;
        rem -= L;
    }
    if (rem != 0 || !uses_splice) return res;

    res.improved = true;
    res.best_val = dp_prev[R_free];
    for (int u = 0; u < U; ++u) {
        res.chosen_len[u]      = bt_len[u];
        res.chosen_k_neural[u] = bt_kn[u];
        res.chosen_probe[u]    = bt_pr[u];
    }
    return res;
}

struct C1SpliceChoice {
    bool    use_copy = false;
    int32_t k_neural = 0; // neural prefix length j (<= k_orig)
    int32_t copy_len = 0; // copied suffix length (>= kMinCopyK when use_copy)
    double  net_gain = 0.0;
    ds41::edit_copy::Draft draft{};
};

// C=1 multi-split choice on a pure const caught-up EditCopy (at most 2 probes total):
//   - Probe 1: behind ALL k_orig neural tokens (preserves C1 behind-all EditCopy tail,
//     including long_tail snapping, positive-gain check, and long_draft_add gate; never
//     skipped by has_live_cursor()).
//   - Probe 2 (when allow_intermediate && long_draft_add == 0 && k_orig >= 2 &&
//     ec->has_live_cursor()): best intermediate high-reach split 1 <= j < k_orig
//     (cap <= 15), accepted only when it strictly beats both incumbent + kSwitchMinGain
//     and the behind-all choice.
template <typename StepMs, typename SnapLong>
inline C1SpliceChoice choose_c1_multisplit(
    const ds41::edit_copy::EditCopy* ec,
    int k_orig,
    int total_cap,
    const int32_t* neural_tokens,
    const float* step_confs,
    double rate,
    double base_ms,
    int long_draft_add,
    bool allow_intermediate,
    bool use_long_tail,
    StepMs&& step_ms,
    SnapLong&& snap_long_k
) noexcept {
    C1SpliceChoice best{};
    best.k_neural = k_orig;
    if (!ec || !neural_tokens || k_orig < 1 || total_cap < 1 + ds41::edit_copy::kMinCopyK) return best;
    if (!std::isfinite(rate) || rate < 0.0 || !std::isfinite(base_ms)) return best;
    if (!ec->is_caught_up()) return best;

    // Build clamped cumulative survival S[0..k_orig-1] and prefix sums.
    constexpr int kMaxC1K = 32;
    const int k_n = std::min(k_orig, kMaxC1K);
    float surv[kMaxC1K]{};
    double cum_neural[kMaxC1K + 1]{};
    double holds = 1.0;
    for (int m = 0; m < k_n; ++m) {
        const float raw_c = step_confs ? step_confs[m] : 0.0f;
        const double cj = std::isfinite(raw_c) ? std::clamp(static_cast<double>(raw_c), 0.0, 1.0) : 0.0;
        holds *= cj;
        surv[m] = static_cast<float>(holds);
        cum_neural[m + 1] = cum_neural[m] + holds;
    }
    const double base_neural_exp = cum_neural[k_n];

    int probes_used = 0;

    // Probe 1: behind ALL k_orig neural tokens (preserves exact legacy C1 EditCopy tail).
    // Do not cross K > 15 into staged-SWA behind an uncertain neural prefix (holds < 0.65);
    // keep uncertain behind-all tails on the fast M <= 16 in-place path.
    const int eff_probe1_total_cap =
        (use_long_tail && holds < kMinLongTailPrefixReach)
            ? std::min(total_cap, ds41::kv_layout::kMaxCopyK)
            : total_cap;
    const int tail_cap = eff_probe1_total_cap - k_orig;
    if (tail_cap >= ds41::edit_copy::kMinCopyK) {
        ++probes_used;
        ds41::edit_copy::Draft d{};
        try {
            d = ec->propose(tail_cap, neural_tokens, k_orig);
        } catch (...) {
            d = {};
        }
        int n = ds41::edit_copy::best_length(
            d, rate, holds, 0.0, base_ms,
            [&](int added) { return step_ms(k_orig + added); });
        if (use_long_tail && n > 0 && k_orig + n > ds41::kv_layout::kMaxCopyK) {
            const int snapped = snap_long_k(k_orig + n, eff_probe1_total_cap);
            n = std::max(0, snapped - k_orig);
        }
        if (n >= ds41::edit_copy::kMinCopyK && n <= d.n && n >= long_draft_add) {
            double c = holds;
            double added_exp = 0.0;
            for (int t = 0; t < n; ++t) {
                const float raw_p = d.p[t];
                const double pt = std::isfinite(raw_p) ? std::clamp(static_cast<double>(raw_p), 0.0, 1.0) : 0.0;
                c *= pt;
                added_exp += c;
            }
            const double ms_n = step_ms(k_orig + n);
            const double gain = std::isfinite(ms_n) ? (added_exp - rate * (ms_n - base_ms)) : -1.0;
            if (gain > 0.0) {
                best.use_copy = true;
                best.k_neural = k_orig;
                best.copy_len = n;
                best.net_gain = gain;
                best.draft    = d;
            }
        }
    }

    // Probe 2: intermediate split 1 <= j < k_orig (capped at <= 15 total, zero interference
    // with DS41_GREEDY_LONG_DRAFTS). Strictly bounded to <= 2 total probes!
    const bool probed_behind_all = (probes_used > 0);
    if (allow_intermediate && long_draft_add == 0 && k_orig >= 2 && k_orig <= kMaxC1K &&
        ec->has_live_cursor()) {
        const int inter_cap = std::min(total_cap, kMaxTotalK);
        const int max_j = std::min(k_orig - 1, inter_cap - ds41::edit_copy::kMinCopyK);
        if (max_j >= 1) {
            int splits[kMaxProbesPerSlot]{};
            const int n_cand = select_split_points(max_j, inter_cap, surv, splits);
            const int budget = kMaxProbesPerSlot - probes_used;
            const int try_n = std::min(n_cand, budget);
            // When behind-ALL already used probe 1, pick the highest-drop split in [1, max_j].
            int try_splits[kMaxProbesPerSlot]{};
            if (try_n == 1) {
                int best_j = 0;
                float best_drop = -1.0f;
                for (int j = max_j; j >= 1; --j) {
                    if (surv[j - 1] < kMinSplitReach) continue;
                    const float drop = surv[j - 1] - surv[j];
                    if (drop > best_drop) {
                        best_drop = drop;
                        best_j = j;
                    }
                }
                if (best_j > 0) try_splits[0] = best_j;
            } else if (try_n == 2) {
                try_splits[0] = splits[0];
                try_splits[1] = splits[1];
            }
            for (int si = 0; si < try_n; ++si) {
                const int j = try_splits[si];
                if (j < 1 || j >= k_orig) continue;
                const int s_cap = inter_cap - j;
                if (s_cap < ds41::edit_copy::kMinCopyK) continue;

                ds41::edit_copy::Draft d{};
                try {
                    d = ec->propose(s_cap, neural_tokens, j);
                } catch (...) {
                    continue;
                }
                if (d.n < ds41::edit_copy::kMinCopyK) continue;
                if (d.n > s_cap) d.n = s_cap;

                const double reach = static_cast<double>(surv[j - 1]);
                double c = 1.0;
                double copy_exp = 0.0;
                bool matches_neural = true;
                bool prefix_agreed_all_neural = true;
                for (int t = 1; t <= d.n; ++t) {
                    const int L = j + t;
                    if (L <= k_orig) {
                        if (d.token[t - 1] != neural_tokens[L - 1]) {
                            matches_neural = false;
                            prefix_agreed_all_neural = false;
                        }
                    } else {
                        matches_neural = false;
                    }
                    const float raw_p = d.p[t - 1];
                    const double pt = std::isfinite(raw_p) ? std::clamp(static_cast<double>(raw_p), 0.0, 1.0) : 0.0;
                    c *= pt;
                    copy_exp += c;
                    if (t < ds41::edit_copy::kMinCopyK || matches_neural) continue;
                    if (L > k_orig && prefix_agreed_all_neural && probed_behind_all) continue;

                    const double ms_L = step_ms(L);
                    if (!std::isfinite(ms_L)) continue;
                    const double total_exp = cum_neural[j] + reach * copy_exp;
                    const double gain = (total_exp - base_neural_exp) - rate * (ms_L - base_ms);
                    const double thresh = best.use_copy
                        ? std::max(kSwitchMinGain, best.net_gain + kTieEps)
                        : kSwitchMinGain;
                    if (gain > thresh) {
                        best.use_copy = true;
                        best.k_neural = j;
                        best.copy_len = t;
                        best.net_gain = gain;
                        best.draft    = d;
                    }
                }
            }
        }
    }
    return best;
}

} // namespace ds41::edit_copy_ms

#endif // DS41_EDIT_COPY_MULTISPLIT_HPP
