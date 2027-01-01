#pragma once

// ============================================================================
// include/ds41_force_prefill_fast.hpp: faster scheduling for the small prefill class
//
// With DS41_BATCH_INVARIANT_EXACT=1 a text chunk of 1 to 1,024 rows runs the prefill kernels at
// every row count (29_decode_forward.cuh, force_prefill_class), so a row gets the same bits alone,
// in a batch and after a cached prefix. That class also switched off everything that was tied to
// the decode kernels, including parts that do not change a single bit. DS41_FORCE_PREFILL_FAST
// brings those parts back. Decimal bit mask, default 15, 0 = off:
//
//    1  the three bit-identical parts: 2, 4 and 8
//    2  indexer: layers 2, 8 and 14 at up to kIndexerMaxRows rows use the radix indexer with
//       certified page pruning on all SMs. The four-query kernel starts one block per four rows,
//       16 blocks for a turn of 64 tokens.
//    4  MoE: the shared expert runs beside the router and the routed W1/W3 (up to 128 rows, same
//       prefill kernels, other stream). Routed experts in LPT order (4 to 96 rows), and W2 starts
//       to send while it still computes (Wormhole, up to 192 rows).
//    8  mHC: rt_mhc_prefill_premix_kernel computes the post-update, the pre-mix and the FP8 input
//       of the next sublayer with the arithmetic of the prefill kernel, one row per block. The
//       projection runs as split-40 behind the AllReduce. The decode kernels for this step sum the
//       pre-mix in another order and are not used.
//   16  sequence-parallel prefill from 256 rows (640 without it), see sp_min_rows_from_env. Opt-in on
//       four ranks. Three ranks have it on while the variable is unset or empty; any value that is
//       set counts as written, so 15 turns it off there. Not part of bit 1: a chunk of 256 to 639
//       rows with an image leaves the small-batch kernels for the prefill kernels, and its output
//       can change.
//
// Bits 4 and 16 pick the wire protocol and the rows a rank computes. All ranks need the same parts,
// so startup_mask() is folded into the startup agreement. The row limit itself is agreed on too.
// ============================================================================

#include <cstdint>
#include <cstdlib>

namespace ds41::force_prefill_fast {

enum Bits : unsigned {
    kExact      = 1u,
    kIndexer    = 2u,
    kMoe        = 4u,
    kMhc        = 8u,
    kSp256      = 16u,
    kExactParts = kIndexer | kMoe | kMhc,
    kAll        = kExact | kExactParts | kSp256,
};
inline constexpr unsigned kDefaultMask = kExact | kExactParts;

// The four-query kernel keeps all 48 SMs busy from 189 rows on. Below that the radix indexer has
// more blocks, but its cost grows with every tile of 16 or 32 rows. 128 is an estimate from the
// block counts, `make test-micro-ttft-fast-gpu` prints both times per row count.
inline constexpr int kIndexerMaxRows = 128;
// DS41_PREFILL_MHC_ROWS can extend bit 8. The split scratch still holds one window.
inline constexpr int kMhcMaxRows = 128;
inline constexpr int kMhcLimit = 500;
inline constexpr int kSp256MinRows = 256;

inline constexpr int mhc_rows(const char* v) noexcept {
    if (!v || *v == '0') return 0;
    int rows = 0;
    for (; *v; ++v) {
        if (*v < '0' || *v > '9') return 0;
        rows = rows * 10 + (*v - '0');
        if (rows > kMhcLimit) return 0;
    }
    return rows > kMhcMaxRows ? rows : 0;
}

inline int mhc_rows_from_env() noexcept { return mhc_rows(std::getenv("DS41_PREFILL_MHC_ROWS")); }

// Each CQSP layer uses only bits 0..2 (0, 1, 2 or 4). Keep the startup packet the same size.
inline void put_mhc_rows(uint8_t* plan, int rows) noexcept {
    plan[0] |= (rows & 31) << 3;
    plan[1] |= (rows >> 5) << 3;
}

template <class Plan>
inline int agree_mhc_rows(Plan* peers, int ranks) noexcept {
    int rows = 0;
    for (int r = 0; r < ranks; ++r) {
        auto& plan = peers[r];
        const int vote = (plan[0] >> 3) | ((plan[1] >> 3) << 5);
        plan[0] &= 7;
        plan[1] &= 7;
        if (r == 0) rows = vote;
        else if (vote != rows) rows = 0;
    }
    return rows;
}

template <class F>
inline void for_each_mhc_window(int rows, F&& f) {
    for (int first = 0; first < rows; first += kMhcMaxRows) {
        const int left = rows - first;
        f(first, left < kMhcMaxRows ? left : kMhcMaxRows);
    }
}

// Unset or empty: the default. Plain decimal, no sign, space or leading zero: that mask, and bit 1
// turns on bits 2, 4 and 8. Anything else is 0, and init prints a warning.
inline constexpr bool parse_into(const char* v, unsigned& out) noexcept {
    out = kDefaultMask;
    if (v == nullptr || v[0] == '\0') return true;
    out = 0u;
    if (v[0] == '0') return v[1] == '\0';
    unsigned m = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        m = m * 10u + static_cast<unsigned>(*p - '0');
        if (m > kAll) return false;
    }
    out = (m & kExact) ? (m | kExactParts) : m;
    return true;
}

inline constexpr unsigned parse(const char* v) noexcept {
    unsigned m = 0u;
    (void)parse_into(v, m);
    return m;
}

inline constexpr bool recognised(const char* v) noexcept {
    unsigned m = 0u;
    return parse_into(v, m);
}

// Read at every use, like DS41_SP_MIN_M: tests compare both settings in one process.
inline unsigned mask() noexcept { return parse(std::getenv("DS41_FORCE_PREFILL_FAST")); }

// Bit 16 as it applies to `world` ranks. mask() keeps the four-rank default.
inline bool sp256_on(int world) noexcept {
    const char* v = std::getenv("DS41_FORCE_PREFILL_FAST");
    if (world == 3 && (v == nullptr || v[0] == '\0')) return true;
    return (parse(v) & kSp256) != 0u;
}

// What the ranks must agree on. Bit 1 is only a short form, so 14 and 15 are the same setting.
inline constexpr unsigned startup_mask(unsigned m) noexcept { return m & (kExactParts | kSp256); }

// `forced`: the layer runs the small prefill class.
inline constexpr bool indexer_on(unsigned m, bool forced, int rows) noexcept {
    return (m & kIndexer) != 0u && forced && rows >= 1 && rows <= kIndexerMaxRows;
}
inline constexpr bool moe_on(unsigned m, bool forced, bool sp_active) noexcept {
    return (m & kMoe) != 0u && forced && !sp_active;
}
// Rows trimmed by the CED trapezoid (rows_q < rows) keep the fused kernel: its projection covers
// all rows and the Sinkhorn step only the kept ones.
inline constexpr bool mhc_on(unsigned m, bool forced, bool sp_active, int rows, int rows_q, int limit = 0) noexcept {
    return (m & kMhc) != 0u && forced && !sp_active && rows >= 1 && rows_q == rows &&
           (rows <= kMhcMaxRows || rows <= limit);
}

} // namespace ds41::force_prefill_fast
