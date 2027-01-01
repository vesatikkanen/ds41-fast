#pragma once
// Growth of the context memory on rank 0: which sizes it asks for, and what happens when they are refused.

#include "ds41_kv_vmm.hpp"

namespace ds41::kv_vmm {

enum class GrowTry { kNothing, kCommitted, kRefused, kFatal };
enum class Ensure { kOk, kShort, kFatal };

// Maps slabs until `hard` pages are free, if possible `reserve` more and `headroom` slabs on top.
//   now() -> GrowPace::TimePoint
//   free_mapped() -> int                    free pages in mapped slabs
//   free_total() -> int                     the same with the slabs that are not mapped
//   grow(int pages, int slabs) -> GrowTry   one transaction: slabs for `pages` free ones and `slabs` more
//   slow_refusal(GrowPace::TimePoint t0)    for the log: the try that began at t0
//   evict() -> int                          1: a parked prompt went, 0: none to drop, -1: fatal
//   release() -> bool                       every rank gives back what it kept
// Without free 2 MiB pages Linux compacts memory for each one, 0.1 to 3.7 s measured, and a slab has 22 of them. A rank
// that is out of time (kGrowMapMs) keeps the pages it got, so the second try, for what is needed, gets further. No rank
// keeps pages after the return, whatever the result: they would be missing for pictures and prompts.
template<class Ops>
Ensure ensure_free_pages(Ops& ops, GrowPace& pace, int hard, int reserve, int headroom) {
    bool kept = false; // some rank may keep pages
    pace.slow = false;
    const auto soft = [&] { return std::min(hard + reserve, std::max(0, ops.free_total())); };
    const auto try_grow = [&](int pages, int slabs, bool& grew) {
        grew = false;
        const auto t0 = ops.now();
        const GrowTry r = ops.grow(pages, slabs);
        if (r == GrowTry::kNothing || r == GrowTry::kFatal) return r == GrowTry::kNothing;
        const auto t1 = ops.now();
        grew = r == GrowTry::kCommitted;
        pace.note(grew, t0, t1);
        kept = !grew && (kept || t1 - t0 >= std::chrono::milliseconds(kSlowGrowMs));
        if (!grew && pace.slow) ops.slow_refusal(t0);
        return true;
    };
    const auto run = [&]() -> Ensure {
        bool grew = false;
        while (ops.free_mapped() < hard) {
            if (!grow_by_size(pace, ops.now(), soft(), hard, headroom, try_grow, grew)) return Ensure::kFatal;
            if (grew) continue;
            const int e = ops.evict();
            if (e <= 0) return e < 0 ? Ensure::kFatal : Ensure::kShort;
        }
        // The small reserve for forks and tails and the warm headroom.
        if (ops.free_mapped() < soft() && ops.now() >= pace.extras_after) {
            if (!try_grow(soft(), headroom, grew)) return Ensure::kFatal;
            if (!grew && !pace.slow && headroom > 0 && !try_grow(soft(), 0, grew)) return Ensure::kFatal;
        }
        return Ensure::kOk;
    };
    const Ensure r = run();
    if (r == Ensure::kFatal || !kept) return r;
    return ops.release() ? r : Ensure::kFatal;
}

// Upfront physical VMM decode cushion per active request under DS41_KV_VMM=1.
// Bounds eager physical slab mapping at submit() to full prompt + committed decode +
// min(remaining_tokens, cushion), while logical capacity (`budget.tokens`, `budget.pages`
// vs `total_pages()`) still validates the full declared `prompt + max_tokens`.
// 4,096 tokens = 160 KV pages (~3.5 MiB), >= 2x the largest single-step decode advance.
inline constexpr uint64_t kDecodeVmmCushionTokens    = 4096ULL;
// Ordinary decode single-slot KV growth upper bound per step (covers primary verify
// `1 + max(kMaxSpecK, kMaxCopyK) <= 16` and winning COW fork commit onto the primary
// slot `j_star + 1 + kMaxForkBranchLen <= 7 + 1 + 15 = 23 <= 32` rows).
inline constexpr int32_t  kDecodeVmmOrdinaryStepRows = 32;

// Target physical KV end position for a request under DS41_KV_VMM=1.
// Guarantees 100% of `prompt` is physically backed up front; only ungenerated output beyond
// `cushion` is deferred to lockstep decode-time VMM growth.
constexpr uint64_t vmm_physical_target_end(
    uint64_t prompt,
    uint64_t max_tokens,
    uint64_t cur_seq_len = 0ULL,
    uint64_t cushion = kDecodeVmmCushionTokens
) noexcept {
    const uint64_t full_end  = prompt + max_tokens;
    const uint64_t committed = std::max(prompt, std::min(cur_seq_len, full_end));
    const uint64_t remaining = (full_end > committed) ? (full_end - committed) : 0ULL;
    return committed + std::min(remaining, cushion);
}

enum class DecodeVmmOutcome : uint8_t {
    kOk      = 0, // Enough mapped pages for full decode step (wide + spec intact)
    kNoWide  = 1, // Tight RAM: skip wide_verify this step; ordinary decode fits
    kForceK0 = 2, // Tight RAM: force K=0 (1 row/slot) this step; fits after optional floor finishes
    kFatal   = 3, // Transport / GPU / rollback / finish fatal error -> fail closed
};

struct DecodeVmmPlan {
    DecodeVmmOutcome outcome   = DecodeVmmOutcome::kOk;
    int              finished  = 0;
    bool             grew_path = false;
    bool no_wide() const noexcept {
        return outcome == DecodeVmmOutcome::kNoWide || outcome == DecodeVmmOutcome::kForceK0;
    }
    bool force_k0() const noexcept {
        return outcome == DecodeVmmOutcome::kForceK0;
    }
};

// Pre-decode lockstep VMM top-up & floor-escalation guard (rank 0, DS41_KV_VMM=1).
// Guarantees `free_mapped() >= prefill_reserved() + decode_step_pages(effective_cap)` BEFORE
// any decode forward or mutation is broadcast:
//   - Fast path (99.99% of steps): single comparison, zero flush, zero sync, zero RPC.
//   - Slow path: flushes pending async checkpoint + lazy truncate, grows VMM slabs in lockstep
//     (refilling cushion + fork reserve if RAM allows, evicting parked slots if needed).
//   - Tight RAM escalation: drops wide_verify -> drops to K=0 (1 row/slot) -> cleanly finishes
//     the highest-generated decoding request needing a new page (finish_reason=length, releasing
//     its mapped pages in lockstep) so the server never breaches MemAvailable floor or crashes.
template <class Ops>
DecodeVmmPlan ensure_decode_vmm_pages(
    Ops& ops,
    int initial_rows_cap,
    int ordinary_rows_cap,
    int fork_reserve_pages = kForkReservePages
) {
    DecodeVmmPlan res{};
    const int init_cap = std::max(1, initial_rows_cap);
    const int ord_cap  = std::max(1, std::min(init_cap, ordinary_rows_cap));
    const auto need_for = [&](int cap) -> int {
        return std::max(0, ops.prefill_reserved()) + std::max(0, ops.decode_step_pages(cap));
    };

    int hard = need_for(init_cap);
    if (ops.free_mapped() >= hard) {
        return res;
    }

    res.grew_path = true;
    if (!ops.flush_before_sync()) {
        res.outcome = DecodeVmmOutcome::kFatal;
        return res;
    }

    hard = need_for(init_cap);
    if (ops.free_mapped() >= hard) {
        return res;
    }

    const int cushion = std::max(hard, ops.cushion_pages());
    const int soft_extra = (cushion - hard) + std::max(0, fork_reserve_pages);
    Ensure gr = ops.grow(hard, soft_extra);
    if (gr == Ensure::kFatal) {
        res.outcome = DecodeVmmOutcome::kFatal;
        return res;
    }
    if (gr == Ensure::kOk && ops.free_mapped() >= need_for(init_cap)) {
        return res;
    }

    if (init_cap > ord_cap) {
        hard = need_for(ord_cap);
        if (ops.free_mapped() >= hard) {
            res.outcome = DecodeVmmOutcome::kNoWide;
            return res;
        }
        gr = ops.grow(hard, 0);
        if (gr == Ensure::kFatal) {
            res.outcome = DecodeVmmOutcome::kFatal;
            return res;
        }
        if (gr == Ensure::kOk && ops.free_mapped() >= need_for(ord_cap)) {
            res.outcome = DecodeVmmOutcome::kNoWide;
            return res;
        }
    }

    res.outcome = DecodeVmmOutcome::kForceK0;
    hard = need_for(1);
    if (ops.free_mapped() >= hard) {
        return res;
    }
    if (ord_cap > 1 || init_cap > 1) {
        gr = ops.grow(hard, 0);
        if (gr == Ensure::kFatal) {
            res.outcome = DecodeVmmOutcome::kFatal;
            return res;
        }
        if (gr == Ensure::kOk && ops.free_mapped() >= need_for(1)) {
            return res;
        }
    }

    while (ops.free_mapped() < need_for(1)) {
        const int fr = ops.finish_one_victim();
        if (fr < 0) {
            res.outcome = DecodeVmmOutcome::kFatal;
            return res;
        }
        if (fr == 0) break;
        ++res.finished;
    }
    return res;
}

} // namespace ds41::kv_vmm
