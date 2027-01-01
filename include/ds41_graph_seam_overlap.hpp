#pragma once

// ============================================================================
// include/ds41_graph_seam_overlap.hpp — Host & CUDA-Graph Seam Overlap (0-ULP)
//
// Strictly lossless (0-ULP / TVD=0 / BINV=1), zero-wire-change host/GPU seam
// helpers that eliminate redundant per-step sync, malloc, getenv, O(M^2) slab
// scans, O(context_len) fork history copies, and repeated hash-map lookups
// across the draft->verify and verify->draft seams on W=1..4:
//
//   1. DecodeGraphEnvSnapshot: immutable per-runtime snapshot of decode graph
//      key flags captured once at init(), avoiding ~10 linear-scan std::getenv
//      calls on every decode step across all ranks.
//   2. SmallStackBuf<T, N>: zero-heap stack buffer with automatic std::vector
//      overflow for KvCapUndo (eliminates per-step malloc/free on M <= 16).
//   3. Fork-aware O(M) DecodeMetaSlab builder (analyze_b1_fork_decode_meta
//      & build_b1_fork_decode_meta): byte-for-byte identical to the general
//      builder for single-request primary + F in [1..4] active fork branches.
//   4. ForkHistoryOverlay: O(1) zero-copy fork slot_history resolution for
//      ExternalEngramStore::snapshot_toks4, replacing O(F * context_len)
//      vector assign/copy on all ranks on every fork step.
//   5. DsparkSeamPrewarm & poll_mailbox_and_prewarm: zero-spin root route-history
//      pre-warm + EditCopy catch-up overlapped with the DSpark GPU rollout, plus
//      optional mailbox-polling helper with strict validation fallback.
// ============================================================================

#include "ds41_c1_decode.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_config.h"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_tp2_cold_shield.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ds41::seam_overlap {

inline constexpr int kMaxForkBranches = c1::TreeBudget::max_forks; // 4
inline constexpr int kMaxForkContToks = ds41::kv_layout::kMaxForkBranchLen - 1;
static_assert(kMaxForkBranches == 4, "kMaxForkBranches must match TreeBudget::max_forks");
static_assert(kMaxForkContToks >= 14, "kMaxForkContToks must cover kMaxWireForkCont");

// ----------------------------------------------------------------------------
// 1. Immutable Per-Runtime Decode Graph Key Environment Snapshot
// ----------------------------------------------------------------------------
struct DecodeGraphEnvSnapshot {
    bool                    valid              = false;
    bool                    longctx_opt        = true;
    bool                    short_idx_skip     = true;
    bool                    l2pf               = true;
    bool                    decode_fused       = true;
    bool                    longctx_shared_idx = true;
    bool                    longctx_cert_prune = true;
    ds41::p17g::HeadSplitMode head_split_mode  = ds41::p17g::HeadSplitMode::Auto;

    static DecodeGraphEnvSnapshot from_values(
        bool longctx_opt_v,
        bool short_idx_skip_v,
        bool l2pf_v,
        bool decode_fused_v,
        bool longctx_shared_idx_v,
        bool longctx_cert_prune_v,
        ds41::p17g::HeadSplitMode head_split_v
    ) noexcept {
        DecodeGraphEnvSnapshot s{};
        s.valid              = true;
        s.longctx_opt        = longctx_opt_v;
        s.short_idx_skip     = short_idx_skip_v;
        s.l2pf               = l2pf_v;
        s.decode_fused       = decode_fused_v;
        s.longctx_shared_idx = longctx_shared_idx_v;
        s.longctx_cert_prune = longctx_cert_prune_v;
        s.head_split_mode    = head_split_v;
        return s;
    }
};

// ----------------------------------------------------------------------------
// 2. Zero-Heap Stack Buffer with Automatic Overflow Fallback
// ----------------------------------------------------------------------------
template <typename T, size_t InlineCap = 64u>
class SmallStackBuf {
public:
    static constexpr size_t kInlineCap = InlineCap;

    SmallStackBuf() noexcept = default;

    void push_back(const T& v) {
        if (count_ < InlineCap) {
            inline_[count_++] = v;
        } else {
            overflow_.push_back(v);
            ++count_;
        }
    }

    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0u; }
    bool spilled() const noexcept { return count_ > InlineCap; }

    const T& operator[](size_t i) const noexcept {
        return (i < InlineCap) ? inline_[i] : overflow_[i - InlineCap];
    }

    T& operator[](size_t i) noexcept {
        return (i < InlineCap) ? inline_[i] : overflow_[i - InlineCap];
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        const size_t n_in = (count_ < InlineCap) ? count_ : InlineCap;
        for (size_t i = 0u; i < n_in; ++i) fn(inline_[i]);
        for (const auto& v : overflow_) fn(v);
    }

    template <typename Fn>
    void for_each_reverse(Fn&& fn) const {
        for (size_t i = overflow_.size(); i > 0u; --i) fn(overflow_[i - 1u]);
        const size_t n_in = (count_ < InlineCap) ? count_ : InlineCap;
        for (size_t i = n_in; i > 0u; --i) fn(inline_[i - 1u]);
    }

    void clear() noexcept {
        count_ = 0u;
        overflow_.clear();
    }

private:
    T              inline_[InlineCap]{};
    std::vector<T> overflow_;
    size_t         count_ = 0u;
};

// ----------------------------------------------------------------------------
// 3. Fork-Aware O(M) DecodeMetaSlab Builder (B=1 primary + F in [1..4] forks)
// ----------------------------------------------------------------------------
struct B1ForkMetaPlan {
    bool    eligible       = false;
    int32_t src_slot       = -1;
    int32_t base_pos       = 0;
    int     primary_rows   = 0;
    int     num_forks      = 0;
    int32_t fork_slot[kMaxForkBranches]{-1, -1, -1, -1};
    int32_t j_star[kMaxForkBranches]{-1, -1, -1, -1};
    int     fork_start[kMaxForkBranches]{0, 0, 0, 0};
    int     fork_len[kMaxForkBranches]{0, 0, 0, 0};
};

inline B1ForkMetaPlan analyze_b1_fork_decode_meta(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int max_slots,
    bool has_active_fork,
    int num_active_forks,
    int32_t src_slot,
    int32_t base_pos,
    const int32_t* active_fork_slots,
    const int32_t* active_j_stars,
    bool wide_forward_in_progress = false,
    bool csa2_grouped = false,
    bool idx_split_active = false
) noexcept {
    B1ForkMetaPlan plan{};
    if (!has_active_fork || wide_forward_in_progress || csa2_grouped || idx_split_active ||
        !slot_ids || !positions || !active_fork_slots || !active_j_stars) {
        return plan;
    }
    if (M < 2 || M > ds41::p17g::kB1ContiguousFastMaxM || max_slots <= 0 || max_slots > ds41::kMaxSlots) {
        return plan;
    }
    if (num_active_forks < 1 || num_active_forks > kMaxForkBranches) {
        return plan;
    }
    if (src_slot < 0 || src_slot >= max_slots || base_pos < 0) {
        return plan;
    }

    // Validate distinct active fork slots != src_slot and in-range j_stars.
    for (int f = 0; f < num_active_forks; ++f) {
        const int32_t fs = active_fork_slots[f];
        const int32_t js = active_j_stars[f];
        if (fs < 0 || fs >= max_slots || fs == src_slot || js < 0) return plan;
        for (int g = 0; g < f; ++g) {
            if (active_fork_slots[g] == fs) return plan;
        }
    }

    // Primary contiguous run [0 .. P-1] on src_slot starting at base_pos.
    if (slot_ids[0] != src_slot || positions[0] != base_pos) return plan;
    int p_rows = 1;
    while (p_rows < M && slot_ids[p_rows] == src_slot) {
        if (base_pos > INT32_MAX - p_rows || positions[p_rows] != base_pos + p_rows) {
            return plan;
        }
        ++p_rows;
    }
    if (p_rows >= M) return plan; // Must have at least one fork row when fork path is taken.

    for (int f = 0; f < num_active_forks; ++f) {
        if (active_j_stars[f] >= p_rows) return plan;
    }

    // Remaining rows [p_rows .. M-1] must be exact contiguous runs matching active forks 0..nf-1
    // in canonical fork order, with no gaps and no interleaved/repeated slots.
    int cursor = p_rows;
    for (int f = 0; f < num_active_forks; ++f) {
        if (cursor >= M) return plan;
        const int32_t fs = active_fork_slots[f];
        const int32_t js = active_j_stars[f];
        if (base_pos > INT32_MAX - js - 1) return plan;
        const int32_t pos_s = base_pos + js + 1;
        if (slot_ids[cursor] != fs || positions[cursor] != pos_s) return plan;
        int len = 1;
        while (cursor + len < M && slot_ids[cursor + len] == fs) {
            if (pos_s > INT32_MAX - len || positions[cursor + len] != pos_s + len) {
                return plan;
            }
            ++len;
        }
        plan.fork_slot[f]  = fs;
        plan.j_star[f]     = js;
        plan.fork_start[f] = cursor;
        plan.fork_len[f]   = len;
        cursor += len;
    }
    if (cursor != M) return plan;

    plan.eligible     = true;
    plan.src_slot     = src_slot;
    plan.base_pos     = base_pos;
    plan.primary_rows = p_rows;
    plan.num_forks    = num_active_forks;
    return plan;
}

template <typename SampleParamsT = ds41::p17g::SampleSeedTemp>
inline bool build_b1_fork_decode_meta(
    ds41::p17g::DecodeMetaSlab* h_slab,
    const B1ForkMetaPlan& plan,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* token_ids,
    int M,
    bool fill_comp_pairs,
    bool fill_sample_params,
    uint64_t run_key,
    const ds41::cold_shield::Rows& cold_shield,
    const SampleParamsT* sample_params = nullptr
) noexcept {
    if (!h_slab || !plan.eligible || !slot_ids || !positions ||
        M < 2 || M > ds41::p17g::kB1ContiguousFastMaxM) {
        return false;
    }

    const int P = plan.primary_rows;
    const int32_t p0 = plan.base_pos;
    const int32_t src_slot = plan.src_slot;

    for (int m = 0; m < M; ++m) {
        h_slab->slot_ids[m]     = slot_ids[m];
        h_slab->positions[m]    = positions[m];
        h_slab->tap_slot_dst[m] = -1;
    }
    if (token_ids) {
        for (int m = 0; m < M; ++m) {
            h_slab->token_ids[m] = token_ids[m];
        }
    }

    // Exact tap_slot_dst: highest-position row per slot is always the final row of its contiguous run.
    h_slab->tap_slot_dst[P - 1] = src_slot;
    for (int f = 0; f < plan.num_forks; ++f) {
        h_slab->tap_slot_dst[plan.fork_start[f] + plan.fork_len[f] - 1] = plan.fork_slot[f];
    }

    h_slab->cold_shield = cold_shield;
    h_slab->run_key     = run_key;

    h_slab->fork_meta.num_forks = plan.num_forks;
    h_slab->fork_meta.src_slot  = src_slot;
    h_slab->fork_meta.base_pos  = p0;
    for (int f = 0; f < kMaxForkBranches; ++f) {
        h_slab->fork_meta.fork_slot[f] = (f < plan.num_forks) ? plan.fork_slot[f] : -1;
        h_slab->fork_meta.j_star[f]    = (f < plan.num_forks) ? plan.j_star[f]    : -1;
    }

    if (fill_comp_pairs) {
        // Primary run [0 .. P-1]: matches general fill_comp_pairs bit-for-bit.
        // Note: a fork row at pos_s = p0 + j_star + 1 pairs with primary row j_star
        // WITHOUT clearing comp_save_even[j_star] on src_slot.
        for (int m = 0; m < P; ++m) {
            const int32_t pm = p0 + m;
            const bool is_odd = (pm & 1) != 0;
            h_slab->comp_pair_even[m] = (is_odd && m > 0) ? (m - 1) : -1;
            h_slab->comp_save_even[m] = (!is_odd && m == P - 1) ? 1 : 0;
        }
        // Fork runs [P .. M-1]: each branch f starts at pos_s = p0 + j_star[f] + 1.
        for (int f = 0; f < plan.num_forks; ++f) {
            const int start_f = plan.fork_start[f];
            const int len_f   = plan.fork_len[f];
            const int32_t js  = plan.j_star[f];
            const int32_t pos_s = p0 + js + 1;
            for (int fj = 0; fj < len_f; ++fj) {
                const int m = start_f + fj;
                const int32_t pm = pos_s + fj;
                const bool is_odd = (pm & 1) != 0;
                if (is_odd) {
                    h_slab->comp_save_even[m] = 0;
                    h_slab->comp_pair_even[m] = (fj > 0) ? (m - 1) : js;
                } else {
                    h_slab->comp_pair_even[m] = -1;
                    h_slab->comp_save_even[m] = (fj + 1 < len_f) ? 0 : 1;
                }
            }
        }
        if (fill_sample_params) {
            for (int m = 0; m < M; ++m) {
                h_slab->sample_pos[m]   = static_cast<uint64_t>(positions[m]);
                h_slab->sample_seeds[m] = sample_params ? sample_params[m].seed : 0ULL;
                h_slab->sample_temps[m] = sample_params ? sample_params[m].temperature : 0.0f;
            }
        }
    }

    // Exact active prefix of batch_win_prev[0 .. M * kSwaWindow - 1] in O(M * kSwaWindow).
    const size_t win_elems = static_cast<size_t>(M) * static_cast<size_t>(ds41::kSwaWindow);
    std::memset(h_slab->batch_win_prev, 0xFF, win_elems * sizeof(int32_t));
    for (int m = 0; m < P; ++m) {
        const int32_t pm = p0 + m;
        const int32_t win_start = (pm >= ds41::kSwaWindow - 1) ? (pm - (ds41::kSwaWindow - 1)) : 0;
        const int32_t first_pos = (p0 > win_start) ? p0 : win_start;
        int32_t* dst_row = h_slab->batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow;
        for (int32_t pos = first_pos; pos <= pm; ++pos) {
            dst_row[pos - win_start] = pos - p0;
        }
    }
    for (int f = 0; f < plan.num_forks; ++f) {
        const int start_f = plan.fork_start[f];
        const int len_f   = plan.fork_len[f];
        const int32_t js  = plan.j_star[f];
        const int32_t pos_s = p0 + js + 1;
        const int32_t src_hi_all = p0 + js;
        for (int fj = 0; fj < len_f; ++fj) {
            const int m = start_f + fj;
            const int32_t pm = pos_s + fj;
            const int32_t win_start = (pm >= ds41::kSwaWindow - 1) ? (pm - (ds41::kSwaWindow - 1)) : 0;
            int32_t* dst_row = h_slab->batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow;
            // Shared primary prefix [p0 .. min(pm - 1, p0 + js)]
            const int32_t src_lo = (p0 > win_start) ? p0 : win_start;
            const int32_t src_hi = (pm - 1 < src_hi_all) ? (pm - 1) : src_hi_all;
            for (int32_t pos = src_lo; pos <= src_hi; ++pos) {
                dst_row[pos - win_start] = pos - p0;
            }
            // Own fork branch rows [pos_s .. pm]
            const int32_t own_lo = (pos_s > win_start) ? pos_s : win_start;
            for (int32_t pos = own_lo; pos <= pm; ++pos) {
                dst_row[pos - win_start] = start_f + (pos - pos_s);
            }
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 4. Zero-Copy O(1) Fork slot_history Overlay for Engram 4-gram Lookups
// ----------------------------------------------------------------------------
struct ForkHistoryOverlay {
    bool    active    = false;
    int32_t num_forks = 0;
    int32_t src_slot  = -1;
    int32_t base_pos  = 0;
    int32_t fork_slot[kMaxForkBranches]{-1, -1, -1, -1};
    int32_t j_star[kMaxForkBranches]{-1, -1, -1, -1};
    int32_t fork_len[kMaxForkBranches]{0, 0, 0, 0};
    int32_t alt_tok[kMaxForkBranches]{-1, -1, -1, -1};
    int32_t cont_tok[kMaxForkContToks]{}; // branch 0 continuation tokens [pos_s + 1 .. pos_s + fork_len[0] - 1]

    void clear() noexcept {
        active    = false;
        num_forks = 0;
        src_slot  = -1;
        base_pos  = 0;
        for (int f = 0; f < kMaxForkBranches; ++f) {
            fork_slot[f] = -1;
            j_star[f]    = -1;
            fork_len[f]  = 0;
            alt_tok[f]   = -1;
        }
        for (int c = 0; c < kMaxForkContToks; ++c) cont_tok[c] = -1;
    }

    bool arm(
        int32_t src,
        int32_t base,
        int32_t n_forks,
        const int32_t* f_slots,
        const int32_t* f_jstars,
        const int32_t* f_lens,
        const int32_t* f_alts,
        const int32_t* f0_cont = nullptr,
        int32_t f0_cont_cap = 0
    ) noexcept {
        clear();
        if (src < 0 || base < 0 || n_forks < 1 || n_forks > kMaxForkBranches ||
            !f_slots || !f_jstars || !f_alts) {
            return false;
        }
        for (int f = 0; f < n_forks; ++f) {
            const int32_t flen = (f == 0 && f_lens != nullptr && f_lens[0] >= 1 &&
                                  f_lens[0] <= ds41::kv_layout::kMaxForkBranchLen)
                ? f_lens[0]
                : 1;
            if (f_slots[f] < 0 || f_slots[f] == src || f_jstars[f] < 0) {
                clear();
                return false;
            }
            for (int g = 0; g < f; ++g) {
                if (fork_slot[g] == f_slots[f]) {
                    clear();
                    return false;
                }
            }
            fork_slot[f] = f_slots[f];
            j_star[f]    = f_jstars[f];
            fork_len[f]  = flen;
            alt_tok[f]   = f_alts[f];
        }
        if (f0_cont != nullptr && f0_cont_cap > 0) {
            const int32_t copy_c = std::min<int32_t>(f0_cont_cap, kMaxForkContToks);
            for (int c = 0; c < copy_c; ++c) {
                cont_tok[c] = f0_cont[c];
            }
        }
        src_slot  = src;
        base_pos  = base;
        num_forks = n_forks;
        active    = true;
        return true;
    }

    int find_fork_index(int32_t slot) const noexcept {
        if (!active || slot < 0) return -1;
        for (int f = 0; f < num_forks; ++f) {
            if (fork_slot[f] == slot) return f;
        }
        return -1;
    }

    bool touches_slot(int32_t slot) const noexcept {
        if (!active || slot < 0) return false;
        if (slot == src_slot) return true;
        return find_fork_index(slot) >= 0;
    }

    void clear_if_touches_slot(int32_t slot) noexcept {
        if (touches_slot(slot)) clear();
    }

    // Updates an already-armed fork branch token (e.g., if out-of-vocab quarantine replaces it with 0).
    bool update_fork_token(int32_t slot, int32_t pos, int32_t tok) noexcept {
        const int f = find_fork_index(slot);
        if (f < 0 || pos < 0) return false;
        const int32_t pos_s = base_pos + j_star[f] + 1;
        if (pos == pos_s) {
            alt_tok[f] = tok;
            return true;
        }
        if (f == 0 && pos > pos_s && pos < pos_s + fork_len[0]) {
            const int32_t ci = pos - pos_s - 1;
            if (ci >= 0 && ci < kMaxForkContToks) {
                cont_tok[ci] = tok;
                return true;
            }
        }
        return false;
    }

    // Resolves token at position `p` for active fork branch `fi` against `src_hist` (of `src_slot`),
    // matching legacy `fh.assign(sh[0..pos_s)) + record_slot_history_locked` bit-for-bit.
    int64_t resolve_token(
        int fi,
        int32_t p,
        const int32_t* src_hist,
        size_t src_hist_len,
        int64_t pad_tok = ds41::kEngramPadTokenId
    ) const noexcept {
        if (!active || fi < 0 || fi >= num_forks || p < 0) return pad_tok;
        const int32_t pos_s = base_pos + j_star[fi] + 1;
        if (p < pos_s) {
            if (src_hist != nullptr && static_cast<size_t>(p) < src_hist_len) {
                return static_cast<int64_t>(src_hist[p]);
            }
            return pad_tok;
        }
        if (p == pos_s) {
            return static_cast<int64_t>(alt_tok[fi]);
        }
        if (fi == 0 && p < pos_s + fork_len[0]) {
            const int32_t ci = p - pos_s - 1;
            if (ci >= 0 && ci < kMaxForkContToks) {
                return static_cast<int64_t>(cont_tok[ci]);
            }
        }
        return pad_tok;
    }
};

// ----------------------------------------------------------------------------
// 5. Incremental DSpark Rollout-Tail Host Route Pre-Warming (0-ULP Exact)
// ----------------------------------------------------------------------------
struct DsparkSeamPrewarm {
    static constexpr int kMaxK = ds41::engram_dpf::kMaxDraftDepth;

    bool     root_valid = false;
    int32_t  root_tok   = -1;
    const ds41::routing::Routes* root_route = nullptr;

    int      polled_depths = 0;
    int32_t  prim_tok[kMaxK]{};
    int32_t  alt1_tok[kMaxK]{};
    int32_t  alt2_tok[kMaxK]{};
    const ds41::routing::Routes* prim_route[kMaxK]{};
    const ds41::routing::Routes* alt1_route[kMaxK]{};
    const ds41::routing::Routes* alt2_route[kMaxK]{};

    void reset() noexcept {
        root_valid    = false;
        root_tok      = -1;
        root_route    = nullptr;
        polled_depths = 0;
        for (int j = 0; j < kMaxK; ++j) {
            prim_tok[j]   = -1;
            alt1_tok[j]   = -1;
            alt2_tok[j]   = -1;
            prim_route[j] = nullptr;
            alt1_route[j] = nullptr;
            alt2_route[j] = nullptr;
        }
    }

    void prewarm_root(int32_t last_token, const ds41::routing::History* history) noexcept {
        root_tok   = last_token;
        root_route = history ? history->find(last_token) : nullptr;
        root_valid = true;
    }

    void record_depth(int j, int32_t p, int32_t a1, int32_t a2, const ds41::routing::History* history) noexcept {
        if (j < 0 || j >= kMaxK) return;
        prim_tok[j]   = p;
        alt1_tok[j]   = a1;
        alt2_tok[j]   = a2;
        prim_route[j] = (history && p >= 0)  ? history->find(p)  : nullptr;
        alt1_route[j] = (history && a1 >= 0) ? history->find(a1) : nullptr;
        alt2_route[j] = (history && a2 >= 0) ? history->find(a2) : nullptr;
        if (j + 1 > polled_depths) polled_depths = j + 1;
    }

    const ds41::routing::Routes* resolve_root(int32_t last_token, const ds41::routing::History* history) const noexcept {
        if (!history) return nullptr;
        if (root_valid && root_tok == last_token) return root_route;
        return history->find(last_token);
    }

    const ds41::routing::Routes* resolve_prim(int j, int32_t tok, const ds41::routing::History* history) const noexcept {
        if (!history || tok < 0) return nullptr;
        if (j >= 0 && j < polled_depths && prim_tok[j] == tok) return prim_route[j];
        return history->find(tok);
    }

    const ds41::routing::Routes* resolve_alt1(int j, int32_t tok, const ds41::routing::History* history) const noexcept {
        if (!history || tok < 0) return nullptr;
        if (j >= 0 && j < polled_depths && alt1_tok[j] == tok) return alt1_route[j];
        return history->find(tok);
    }

    const ds41::routing::Routes* resolve_alt2(int j, int32_t tok, const ds41::routing::History* history) const noexcept {
        if (!history || tok < 0) return nullptr;
        if (j >= 0 && j < polled_depths && alt2_tok[j] == tok) return alt2_route[j];
        return history->find(tok);
    }
};

inline void seam_cpu_relax() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

// Polls GPU->CPU DsparkStreamMailbox while DSpark executes its K-step rollout tail,
// invoking `on_depth(j, prim_tok, alt1_tok, alt2_tok)` in strict ascending order
// j = 0 .. K-1 as each depth publishes.
// Always exits immediately on:
//   - all K depths observed
//   - `is_stream_done()` returning true (stream finished or errored)
//   - `max_wait_us` wall-clock cap (default 15 ms, preventing any spin hang)
//   - `blocking_sync == true` (honors DS41_DECODE_BLOCKING_SYNC=1 low-CPU mode)
template <typename OnDepthFn, typename StreamDoneFn>
inline int poll_mailbox_and_prewarm(
    const ds41::engram_dpf::DsparkStreamMailbox* mb,
    int B,
    int K,
    bool blocking_sync,
    OnDepthFn&& on_depth,
    StreamDoneFn&& is_stream_done,
    int64_t max_wait_us = 15000
) noexcept {
    if (!mb || blocking_sync || B != 1 || K <= 0 || K > ds41::engram_dpf::kMaxDraftDepth) {
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    int seen = 0;
    uint32_t spin = 0u;
    int64_t next_probe_us = 10;
    while (seen < K) {
        const uint32_t pub = mb->load_published_acquire();
        const int target = (static_cast<int>(pub) < K) ? static_cast<int>(pub) : K;
        while (seen < target) {
            on_depth(seen, mb->tokens[seen], mb->alt_tokens[seen], mb->alt2_tokens[seen]);
            ++seen;
        }
        if (seen >= K) break;
        if ((++spin & 511u) == 0u) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (elapsed_us >= next_probe_us) {
                next_probe_us = elapsed_us + 10;
                if (is_stream_done()) {
                    // Drain any depths published right before stream completion.
                    const uint32_t pub_final = mb->load_published_acquire();
                    const int target_final = (static_cast<int>(pub_final) < K) ? static_cast<int>(pub_final) : K;
                    while (seen < target_final) {
                        on_depth(seen, mb->tokens[seen], mb->alt_tokens[seen], mb->alt2_tokens[seen]);
                        ++seen;
                    }
                    break;
                }
            }
            if (elapsed_us >= max_wait_us) break;
        }
        seam_cpu_relax();
    }
    return seen;
}

} // namespace ds41::seam_overlap
