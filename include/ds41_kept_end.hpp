#pragma once
// ============================================================================
// include/ds41_kept_end.hpp: TP4 prompt-end SWA tail checkpoints (window_0..39)
//
// Checkpoint 0 stores the slot state at the end of a prompt, position D. When
// another prompt shares the same long prefix and diverges shortly before D (at
// an even position c < D), compressed KV below c is shared directly, while the
// 128-row SWA rings of checkpoint 0 hold only [D - 128, D) and a continuation
// at c needs [c - 128, c) across all 40 layers.
//
// Keeping the tail strip [lo, D - 128) of all 40 layers in a fixed pre-allocated
// LRU-bounded device pool restores window_0..39(c) directly over RoCE (<= 5 MiB)
// with ZERO Layer-20..39 frontier replay.
//
// 0-ULP exactness vs cold prefill:
//   A cold prefill of D tokens computes in decoder layer L only rows from
//   D - layer_rows(L) on (exact CED trim). A new prompt of length P >= D needs
//   rows from P - layer_rows(L) on; since P >= D, every row in
//   [max(P - layer_rows(L), c - 128), c) was computed in the D-token cold run
//   from shared tokens < c. Together with any_borders(th) and checkpoint_gate():
//       c even, lo + 128 <= c < D, c < P, P >= D, text only.
//   Prompts shorter than D (P < D) or diverging deeper than lo + 128 cleanly
//   fall back to L20_CKPT / PREFIX_RESUME / cold prefill (and leave their own
//   strip at P).
//
// Multi-rank determinism (TP4, W = 4):
//   - Only the single owner rank (l20_ckpt::window_owner) holds all encoder
//     rows [have, D) in its shard + 128-row halo and writes strip bytes into its
//     fixed pre-allocated LRU device pool (default 16 strips x 20 MiB = 320 MiB).
//   - Every rank maintains the exact same LRU Store metadata so eviction order
//     and capture IDs stay identical across all 4 ranks with zero extra network
//     traffic during capture.
//   - On a hit, prepare_kept_resume() restores checkpoint 0 back to c locally
//     before the all-rank admission vote; on commit, run_kept_resume() broadcasts
//     only the missing ring rows (<= 5 MiB) from the owner rank and updates LRU
//     identically across all 4 ranks.
//
// Pure C++17 (no CUDA).
// ============================================================================

#include "ds41_config.h"
#include "ds41_l20_ckpt.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace ds41::kept_end {

inline constexpr int32_t  kWindow            = ds41::kSwaWindow;                                // 128
inline constexpr int32_t  kLayers            = ds41::kNumLayers;                                // 40
inline constexpr size_t   kRowBytes          = static_cast<size_t>(ds41::kHeadDim) * sizeof(uint16_t); // 1024 B (BF16)
inline constexpr int32_t  kDefaultDepth      = 512;                                             // W in {2, 3, 4}: covers [D - 512, D)
inline constexpr int32_t  kMaxDepth          = 1024;
inline constexpr int32_t  kDefaultStrips     = 16;                                              // W in {3, 4}: 16 x 20 MiB = 320 MiB/rank
inline constexpr int32_t  kTp2DefaultStrips  = 8;                                               // W = 2: 8 x 20 MiB = 160 MiB/rank (+ 5 MiB gather = 165 MiB)
inline constexpr int32_t  kTp1DefaultDepth   = kMaxDepth;                                       // W = 1: covers [D - 1024, D)
inline constexpr int32_t  kTp1DefaultStrips  = 6;                                               // W = 1: 6 x 40 MiB = 240 MiB (0 gather)
inline constexpr int32_t  kMaxStrips         = 32;
inline constexpr int32_t  kAllGatherLayers   = 10;                                              // fallback: 4 rounds x 10 layers
inline constexpr size_t   kGatherBytes       = static_cast<size_t>(kWindow) * kLayers * kRowBytes; // 5 MiB
inline constexpr uint64_t kHeadroomMarginMib = 512u;
inline constexpr uint64_t kFormatVersion     = 2ULL;

static_assert(kWindow % 2 == 0, "2:1 pairs stay whole");
static_assert(kDefaultDepth % kWindow == 0 && kDefaultDepth <= kMaxDepth, "default depth aligns to window");
static_assert(kTp1DefaultDepth % kWindow == 0 && kTp1DefaultDepth <= kMaxDepth, "TP1 default depth aligns to window");
static_assert(kLayers % kAllGatherLayers == 0 && kAllGatherLayers * ds41::tp::kMaxWorld == kLayers,
              "kGatherBytes fits both single-shot 40-layer broadcast and 4-rank 10-layer allgather");
static_assert(ds41::prefix_resume::kExactMinReplay - kWindow - kMaxDepth >= ds41::prefix_resume::kEncoderCone,
              "strip behind a resume replay always starts past the encoder warm-up cone");

inline constexpr int32_t default_depth_for_world(int world) noexcept {
    return world == 1 ? kTp1DefaultDepth : kDefaultDepth;
}
inline constexpr int32_t default_strips_for_world(int world) noexcept {
    return world == 1 ? kTp1DefaultStrips
                      : (world == 2 ? kTp2DefaultStrips : kDefaultStrips);
}

inline constexpr size_t strip_bytes(int32_t depth) noexcept {
    return depth > 0 ? static_cast<size_t>(depth) * kLayers * kRowBytes : 0u;
}
inline constexpr uint64_t pool_bytes(int32_t depth, int32_t strips) noexcept {
    return (depth > 0 && strips > 0) ? static_cast<uint64_t>(strips) * strip_bytes(depth) : 0u;
}
inline constexpr uint64_t total_reserve_bytes(int32_t depth, int32_t strips, bool uses_rdma = true) noexcept {
    return (depth > 0 && strips > 0) ? pool_bytes(depth, strips) + (uses_rdma ? kGatherBytes : 0u) : 0u;
}
inline constexpr size_t gather_rank_off(int32_t rank, size_t part_bytes) noexcept {
    return static_cast<size_t>(rank) * part_bytes;
}

// Headroom check: requires leaving at least min_free_ram_mib + 512 MiB free after reserving
// the bounded LRU pool (plus the 5 MiB gather buffer when RDMA collectives are used).
inline constexpr bool has_headroom_for(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    int32_t depth = kDefaultDepth,
    int32_t strips = kDefaultStrips,
    bool uses_rdma = true
) noexcept {
    const uint64_t need_mib = (total_reserve_bytes(depth, strips, uses_rdma) + ((1ULL << 20) - 1ULL)) >> 20;
    return need_mib > 0u && avail_mib >= need_mib + min_free_ram_mib + kHeadroomMarginMib;
}

// Startup agreement tag across all ranks (based on deterministic config/policy only;
// rank-local VRAM headroom is reconciled afterward via agree_kept_end_cluster).
inline constexpr uint64_t startup_tag(bool eligible, int32_t depth, int32_t strips) noexcept {
    return (!eligible || depth <= 0 || strips <= 0)
        ? 0ULL
        : ((0x4B45ULL << 48) | (kFormatVersion << 32) |
           (static_cast<uint64_t>(depth & 0xFFFF) << 16) |
           static_cast<uint64_t>(strips & 0xFFFF));
}

// Result of reconciling rank-local VRAM/allocation readiness across all ranks after
// StartupAgreement. Any rank lacking headroom cleanly disables the pool on EVERY rank
// so startup never fails on asymmetric free RAM.
enum class ClusterReadiness : uint8_t {
    kEnabled       = 0,
    kDisabledClean = 1,
    kFatal         = 2,
};
inline constexpr ClusterReadiness resolve_cluster_readiness(bool vote_ok, bool all_ready) noexcept {
    return !vote_ok ? ClusterReadiness::kFatal
                    : (all_ready ? ClusterReadiness::kEnabled : ClusterReadiness::kDisabledClean);
}

// Checks existing shipped prefix/prefill toggles (zero new env flags).
inline bool requirements_in_env() noexcept {
    auto on = [](const char* name) noexcept {
        const char* e = std::getenv(name);
        return !e || !*e || std::atoi(e) != 0;
    };
    return on("DS41_PREFIX_PARK") && on("DS41_PREFIX_MICRO_CONT") &&
           on("DS41_BATCH_INVARIANT_EXACT") && on("DS41_CED_PREFILL") && on("DS41_CED_EXACT_TRIM");
}

// Do text chunks of every length give a row the same bits? Those up to 1,024 rows run the
// prefill kernel class via DS41_PREFIX_MICRO_CONT.
inline constexpr bool any_borders(const ds41::prefix_resume::DispatchThresholds& th) noexcept {
    const bool sp_never = th.sp_min_m == std::numeric_limits<int32_t>::max();
    return ds41::prefix_resume::one_class({sp_never ? 0 : th.sp_min_m, th.pp_min_m, th.kernel_min_m});
}

// Rows at the prompt end that a cold prefill computes in a decoder layer (128 in layer 39).
inline constexpr int32_t layer_rows(int32_t layer) noexcept {
    return kWindow + (kWindow - 1) * (kLayers - 1 - layer);
}

struct Strip {
    int32_t lo         = 0;  // rows [lo, hi) of the prompt, hi = prompt_len - 128
    int32_t hi         = 0;
    int32_t prompt_len = 0;  // D
    int32_t owner      = -1; // rank holding the strip bytes

    int32_t rows() const noexcept { return (owner >= 0 && hi > lo) ? (hi - lo) : 0; }
    size_t  bytes() const noexcept { return static_cast<size_t>(rows()) * kLayers * kRowBytes; }
    int32_t lowest_start() const noexcept { return lo + kWindow; }
    bool    serves(int32_t c) const noexcept {
        return rows() > 0 && c % 2 == 0 && c >= lowest_start() && c < prompt_len;
    }
    // Rows of the strip that the ring needs at position c: [c - 128, min(c, D - 128)).
    // Ring of checkpoint 0 already holds [D - 128, c); stale entries [c, D) are overwritten.
    ds41::l20_ckpt::RowRange missing_at(int32_t c) const noexcept {
        return {c - kWindow, std::min(c, hi)};
    }
};

// Up to two contiguous runs in the 128-row circular SWA ring for consecutive positions `r`.
struct RingRun {
    int32_t ring_row = 0;
    int32_t offset   = 0; // row offset from r.lo
    int32_t rows     = 0;
};
inline constexpr std::array<RingRun, 2> ring_runs(ds41::l20_ckpt::RowRange r) noexcept {
    const int32_t cnt = (r.hi > r.lo) ? (r.hi - r.lo) : 0;
    if (cnt <= 0) return {RingRun{}, RingRun{}};
    const int32_t at = r.lo % kWindow;
    const int32_t n = std::min(cnt, kWindow - at);
    return {RingRun{at, 0, n}, RingRun{0, n, cnt - n}};
}

// Compute the strip produced by the final chunk `s` of a prompt of `prompt_len` tokens.
// Rows below `valid_from` (warm-up cone of a prefix-resume replay) are excluded.
inline Strip strip_of(
    const ds41::l20_ckpt::ChunkShape& s,
    int32_t prompt_len,
    int32_t world,
    int32_t depth,
    int32_t valid_from = 0
) noexcept {
    Strip out{};
    if (depth <= 0 || prompt_len <= kWindow || s.end() != prompt_len || world <= 0) return out;
    const int32_t owner = ds41::l20_ckpt::window_owner(s, prompt_len, world);
    if (owner < 0 || owner >= world) return out;
    int32_t have = s.start;
    if (s.sharded) {
        const int32_t half = s.b_rows > 0 ? 1 : 0;
        const auto own = ds41::l20_ckpt::shard_rows(s, half, owner, s.start, prompt_len, world);
        if (own.rows() <= 0) return out;
        have = std::max(half ? s.start + s.a_rows : s.start, own.lo - kWindow);
    } else if (s.b_rows > 0) {
        have = s.start + s.a_rows;
    }
    const int32_t hi = prompt_len - kWindow;
    const int32_t lo = std::max({0, have, valid_from, hi - depth});
    if (lo >= hi) return out;
    out.lo         = lo;
    out.hi         = hi;
    out.prompt_len = prompt_len;
    out.owner      = owner;
    return out;
}

// Fixed pre-allocated LRU pool of tail strips. Every rank keeps identical Entry metadata so
// capture IDs and LRU evictions stay in lockstep across all ranks; only `rank_ == strip.owner`
// reads/writes device memory `mem_`.
class Store {
public:
    void init(uint8_t* mem, int32_t depth, int32_t strips, int32_t rank) {
        mem_   = mem;
        depth_ = (depth > 0 && strips > 0) ? depth : 0;
        rank_  = rank;
        clock_ = 0u;
        e_.assign(depth_ > 0 ? static_cast<size_t>(strips) : 0u, Entry{});
    }
    void reset() noexcept {
        mem_   = nullptr;
        depth_ = 0;
        rank_  = 0;
        clock_ = 0u;
        e_.clear();
    }
    bool     ready() const noexcept { return !e_.empty() && depth_ > 0; }
    int32_t  depth() const noexcept { return depth_; }
    int32_t  strips() const noexcept { return static_cast<int32_t>(e_.size()); }
    size_t   layer_bytes() const noexcept { return static_cast<size_t>(depth_) * kRowBytes; }
    uint64_t pool_capacity_bytes() const noexcept { return pool_bytes(depth_, strips()); }

    void drop(int32_t slot) noexcept {
        for (auto& e : e_) {
            if (e.id != 0u && e.slot == slot) e = Entry{};
        }
    }

    // Begin capturing the final chunk of `slot` at `epoch`. Deterministically evicts the
    // least-recently-used entry (ties broken by lowest index) identically on every rank.
    uint64_t begin(const Strip& s, int32_t slot, uint64_t epoch) noexcept {
        drop(slot);
        if (!ready() || s.rows() <= 0 || s.rows() > depth_) return 0u;
        auto it = std::min_element(e_.begin(), e_.end(), [](const Entry& a, const Entry& b) {
            return a.used < b.used;
        });
        *it = Entry{};
        it->strip = s;
        it->slot  = slot;
        it->epoch = epoch;
        return it->id = it->used = ++clock_;
    }

    // Layer `layer` has window KV for rows [first, first + m). Updates `layers` bitmask on every
    // rank so completion stays identical across all ranks; returns non-empty copy range ONLY on
    // `rank_ == s.owner`. If `from > s.lo`, sets `*zero_dst_out` and `*zero_rows_out` so the
    // unused prefix [s.lo, from) of that layer is deterministically zeroed on the owner rank.
    ds41::l20_ckpt::RowRange tap(
        uint64_t id,
        int32_t layer,
        int32_t slot,
        int32_t first,
        int32_t m,
        uint8_t** dst_out,
        uint8_t** zero_dst_out = nullptr,
        int32_t* zero_rows_out = nullptr
    ) noexcept {
        if (dst_out) *dst_out = nullptr;
        if (zero_dst_out) *zero_dst_out = nullptr;
        if (zero_rows_out) *zero_rows_out = 0;
        Entry* const e = open(id);
        if (e == nullptr || layer < 0 || layer >= kLayers || slot != e->slot ||
            first + m != e->strip.prompt_len) {
            return {};
        }
        const Strip& s = e->strip;
        const int32_t from = std::min(
            s.hi, layer < ds41::kNumEncoderLayers ? s.lo : std::max(s.lo, s.prompt_len - layer_rows(layer)));
        if (from < s.hi && first > from) return {};
        e->from[static_cast<size_t>(layer)] = from;
        e->layers |= (1ULL << layer);
        if (rank_ != s.owner || mem_ == nullptr) return {};
        if (zero_dst_out) *zero_dst_out = row(*e, layer, s.lo);
        if (zero_rows_out) *zero_rows_out = from - s.lo;
        if (dst_out) *dst_out = row(*e, layer, from);
        return {from, s.hi};
    }

    // Mark a local CUDA copy error on the owner rank without mutating LRU metadata across ranks;
    // the owner rank will vote "no" if a resume ever tries to use this entry.
    void mark_copy_failed(uint64_t id) noexcept {
        if (Entry* const e = open(id)) e->copy_failed = true;
    }

    // Forward pass completed without a fault: promote to kEnded iff all 40 layers were tapped.
    void end(uint64_t id) noexcept {
        if (Entry* const e = open(id)) {
            if (e->layers == (1ULL << kLayers) - 1ULL) e->state = State::kEnded;
        }
    }

    bool waits(int32_t slot, uint64_t epoch, int32_t prompt_len) const noexcept {
        return find(slot, epoch, prompt_len, State::kEnded) != nullptr;
    }

    // Checkpoint 0 of `slot` completed: promote strip from kEnded to kKept on every rank.
    bool keep(int32_t slot, uint64_t epoch, int32_t prompt_len) noexcept {
        auto* const e = const_cast<Entry*>(find(slot, epoch, prompt_len, State::kEnded));
        if (e == nullptr) return false;
        e->state = State::kKept;
        return true;
    }

    const Strip* kept(int32_t slot, uint64_t epoch, int32_t prompt_len, bool require_healthy = false) const noexcept {
        const Entry* const e = find(slot, epoch, prompt_len, State::kKept);
        if (e == nullptr) return nullptr;
        if (require_healthy && e->copy_failed) return nullptr;
        return &e->strip;
    }

    // Committed resume: advance LRU tick identically on ALL ranks, and return pointer to row
    // `pos` of layer 0 on the owner rank (subsequent layers at stride layer_bytes()), or nullptr
    // on non-owner ranks.
    const uint8_t* touch(int32_t slot, uint64_t epoch, int32_t prompt_len, int32_t pos) noexcept {
        auto* const e = const_cast<Entry*>(find(slot, epoch, prompt_len, State::kKept));
        if (e == nullptr) return nullptr;
        e->used = ++clock_;
        if (rank_ != e->strip.owner || e->copy_failed || mem_ == nullptr) return nullptr;
        if (pos < e->strip.lo || pos >= e->strip.hi) return nullptr;
        return row(*e, 0, pos);
    }

private:
    enum class State : uint8_t { kOpen, kEnded, kKept };
    struct Entry {
        Strip    strip{};
        int32_t  slot        = -1;
        uint64_t epoch       = 0u;
        uint64_t id          = 0u;   // capture id, 0 = free
        uint64_t used        = 0u;   // LRU timestamp
        uint64_t layers      = 0u;   // 40-bit completion mask
        State    state       = State::kOpen;
        bool     copy_failed = false;
        std::array<int32_t, kLayers> from{};
    };

    Entry* open(uint64_t id) noexcept {
        for (auto& e : e_) {
            if (id != 0u && e.id == id && e.state == State::kOpen) return &e;
        }
        return nullptr;
    }
    const Entry* find(int32_t slot, uint64_t epoch, int32_t prompt_len, State state) const noexcept {
        for (const auto& e : e_) {
            if (e.id != 0u && e.slot == slot && e.epoch == epoch &&
                e.strip.prompt_len == prompt_len && e.state == state) {
                return &e;
            }
        }
        return nullptr;
    }
    uint8_t* row(const Entry& e, int32_t layer, int32_t pos) const noexcept {
        return mem_ + static_cast<size_t>(&e - e_.data()) * strip_bytes(depth_) +
               static_cast<size_t>(layer) * layer_bytes() +
               static_cast<size_t>(pos - e.strip.lo) * kRowBytes;
    }

    uint8_t*           mem_   = nullptr;
    int32_t            depth_ = 0;
    int32_t            rank_  = 0;
    uint64_t           clock_ = 0u;
    std::vector<Entry> e_;
};

// Plan where a prompt of `prompt_len` tokens sharing `lcp` tokens with a donor holding `s`
// can resume directly from checkpoint 0 + tail strip (zero L20..L39 frontier replay).
struct Plan {
    bool    found = false;
    int32_t c     = 0;
    ds41::prefix_resume::CkptGateResult gate{};
};

inline Plan plan(
    const Strip& s,
    int32_t lcp,
    int32_t prompt_len,
    int32_t chunk,
    const ds41::prefix_resume::Provenance& prov,
    const ds41::prefix_resume::DispatchThresholds& th
) noexcept {
    Plan p{};
    if (s.rows() <= 0 || prompt_len < s.prompt_len || lcp <= 0) return p;
    const int32_t c = std::min({lcp, s.prompt_len - 1, prompt_len - 1}) / 2 * 2;
    if (!s.serves(c) || !any_borders(th)) return p;
    p.gate = ds41::prefix_resume::checkpoint_gate(
        /*ckpt_id=*/0, c, prompt_len, chunk, prov, th, /*micro_cont_enabled=*/true);
    p.found = p.gate.allowed();
    p.c     = p.found ? c : 0;
    return p;
}

inline ds41::prefix_resume::Plan as_resume_plan(const Plan& p, int32_t prompt_len, int32_t lcp) noexcept {
    ds41::prefix_resume::Plan r{};
    if (!p.found) return r;
    r.found               = true;
    r.level               = ds41::prefix_resume::kLevelKeptEnd;
    r.replay_start        = p.c;
    r.keep_len            = p.c;
    r.prompt_len          = prompt_len;
    r.lcp                 = lcp;
    r.first_chunk         = p.gate.first_chunk;
    r.micro               = p.gate.micro;
    r.force_prefill_class = p.gate.force_prefill_class;
    return r;
}

} // namespace ds41::kept_end
