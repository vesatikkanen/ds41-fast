#pragma once

// ============================================================================
// include/ds41_decode_evict_first.hpp — L2 hint for decode weights that are read once
//
// A decode step streams every dense weight through the 24 MiB L2 once. Most kernels
// already load them with L2::evict_first, so they give way to lines that are used
// again. Some loads still do not have it. `DS41_DECODE_EVICT_FIRST` is a sum of bits
// that gives those the hint too. Default 0.
//
//   1   49 to 64 rows, attention: wo_b, also in the draft model
//   2   49 to 64 rows, MoE: the BF16 router, which pins its gate with evict_last, and shared W2
//   4   1 to 48 rows: wo_b, also in the draft model
//
// On 3-4 ranks with DS41_Z2B_MXFP8=1, Z2B serves wo_b and shared W2 through 64 rows
// with its own evict_first hints; the co-scheduled router covers 1 to 48 rows, so at
// 49 to 64 rows bit 2 still applies to the raw BF16 router (and bits 1/2 apply to
// raw wo_b/shared W2 when Z2B is disabled or on 1-2 ranks). One and two ranks run
// without Z2B, so there wo_b (41 MB on one) is the one large weight of a small step
// that pushes everything else out of L2. With experts from the SSD that includes up
// to 24 MiB of freshly copied ones, which wo_b then waits for while they are written back.
// From 65 rows on a second row tile reads the same weights again, so there they must
// stay in L2. Activations are not touched.
//
// The hint moves no arithmetic, so outputs are bit-identical, and nothing about
// collectives or buffers changes: the flag is not part of the startup agreement.
// ============================================================================

#include <cstdlib>

namespace ds41::decode_evict_first {

enum Bits : unsigned {
    kAttention = 1u,
    kMoe       = 2u,
    kSmallWoB  = 4u,
    kKnown     = kAttention | kMoe | kSmallWoB,
};

inline constexpr int kMinRows = 49; // one more than the co-scheduled router takes
inline constexpr int kMaxRows = 64; // one row tile

// Unset, empty or "0": off. "1" to "7": that mask. Anything else is off, and init prints a warning.
inline constexpr bool parse_into(const char* v, unsigned& out) noexcept {
    out = 0u;
    if (v == nullptr || v[0] == '\0') return true;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '0' + static_cast<int>(kKnown)) return false;
    out = static_cast<unsigned>(v[0] - '0');
    return true;
}

// Read once per process: a captured graph must not outlive a change of the variable.
struct Snapshot {
    unsigned mask  = 0u;
    bool     known = true; // false: not a valid value, so off
};
inline const Snapshot& snapshot() noexcept {
    static const Snapshot s = [] {
        Snapshot v;
        v.known = parse_into(std::getenv("DS41_DECODE_EVICT_FIRST"), v.mask);
        return v;
    }();
    return s;
}
inline unsigned mask() noexcept { return snapshot().mask; }

inline constexpr bool applies(unsigned m, unsigned bit, int M) noexcept {
    return (m & bit) != 0u && M >= kMinRows && M <= kMaxRows;
}
inline constexpr bool applies_wo_b(unsigned m, int M) noexcept {
    return M < kMinRows ? M >= 1 && (m & kSmallWoB) != 0u : applies(m, kAttention, M);
}

} // namespace ds41::decode_evict_first
