#pragma once

// ============================================================================
// include/ds41_rdma_relaxed_ordering.hpp — ConnectX-7 (mlx5)
//   `IBV_ACCESS_RELAXED_ORDERING` MR Registration Policy
//   (`DS41_RDMA_RELAXED_ORDERING`, default 3 on W in {2, 3, 4}, 0 on W == 1)
//
// PCIe / mlx5 Ordering Safety Analysis for ds41-fast RDMA Memory Regions:
//   1. TX-only MRs (`tx_mr`, `ctrl_tx_mr`):
//        Registered with `IBV_ACCESS_LOCAL_WRITE` only; NIC performs DMA
//        READs after CPU/GPU has already fenced payload writes before ringing
//        the TX doorbell. Enabling PCIe Relaxed Ordering on DMA READs is
//        100% race-free.
//   2. CQE-ordered RX MRs (`rx_mr`, `ctrl_rx_mr`):
//        Remote peer writes via `IBV_WR_RDMA_WRITE_WITH_IMM`; receiver
//        detects completion strictly via Receive CQ completion
//        (`IBV_WC_RECV_RDMA_WITH_IMM` in `ibv_poll_cq`), with zero in-band
//        flag polling. On ConnectX-7 (mlx5) and PCIe, CQE DMA writes are
//        strictly ordered after all payload DMA writes of the operation.
//        Enabling PCIe Relaxed Ordering is 100% race-free.
//   3. Direct-MR Ring Slab (`slab_mr`):
//        `ring_qp` writes BOTH payload (`wr_data`) and in-band completion
//        flag (`wr_flag` -> `peer_rx_flag`) into the SAME `slab_mr` via two
//        one-sided `IBV_WR_RDMA_WRITE` WRs with zero Receive CQEs, while the
//        GPU polls `peer_rx_flag` directly in-band. Under PCIe Relaxed
//        Ordering on a single `REMOTE_WRITE` MR, the flag TLP could overtake
//        payload TLPs in the PCIe/C2C fabric and cause silent data corruption.
//        Therefore `MrKind::kInBandFlagSlab` MUST NEVER receive
//        `IBV_ACCESS_RELAXED_ORDERING`.
//
// Bitmask (`DS41_RDMA_RELAXED_ORDERING`, default 3 on W in {2, 3, 4}, 0 on W == 1):
//   0 = off (100% unchanged `ibv_reg_mr` flags)
//   1 = TX-only MRs (`tx_mr`, `ctrl_tx_mr`)
//   2 = CQE-ordered RX MRs (`rx_mr`, `ctrl_rx_mr`)
//   3 = both TX-only and CQE-ordered RX MRs (never `slab_mr`)
//
// Host-local MR registration hint only (no wire/protocol change; ranks may
// differ safely). Automatically falls back to plain flags on EINVAL /
// EOPNOTSUPP / ENOTSUP.
// ============================================================================

#include "ds41_tp_policy.hpp"

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ds41::comm {

inline constexpr uint32_t kRdmaRoOff          = 0u;
inline constexpr uint32_t kRdmaRoTxOnly       = 1u;
inline constexpr uint32_t kRdmaRoCqeOrderedRx = 2u;
inline constexpr uint32_t kRdmaRoSafeAll      = kRdmaRoTxOnly | kRdmaRoCqeOrderedRx;

enum class RdmaMrKind : uint8_t {
    kTxPayload      = 0u, // DualRailRoceLink tx_mr (LOCAL_WRITE, DMA read by NIC)
    kCtrlTx         = 1u, // Rail-0 ctrl_tx_mr (LOCAL_WRITE, DMA read by NIC)
    kCqeRxPayload   = 2u, // DualRailRoceLink rx_mr (REMOTE_WRITE, WRITE_WITH_IMM + CQE)
    kCtrlCqeRx      = 3u, // Rail-0 ctrl_rx_mr (REMOTE_WRITE, WRITE_WITH_IMM + CQE)
    kInBandFlagSlab = 4u, // Direct-MR ring slab_mr (data + in-band peer_rx_flag: NEVER RO!)
};

inline constexpr bool rdma_mr_wants_relaxed_ordering(uint32_t mask, RdmaMrKind kind) noexcept {
    switch (kind) {
        case RdmaMrKind::kTxPayload:
        case RdmaMrKind::kCtrlTx:
            return (mask & kRdmaRoTxOnly) != 0u;
        case RdmaMrKind::kCqeRxPayload:
        case RdmaMrKind::kCtrlCqeRx:
            return (mask & kRdmaRoCqeOrderedRx) != 0u;
        case RdmaMrKind::kInBandFlagSlab:
        default:
            return false; // Strictly prohibited: in-band data+flag ordering hazard
    }
}

inline constexpr int build_rdma_mr_access_flags(
    int base_flags,
    RdmaMrKind kind,
    uint32_t ro_mask,
    int ro_flag_bit
) noexcept {
    if (ro_flag_bit != 0 && rdma_mr_wants_relaxed_ordering(ro_mask, kind)) {
        return base_flags | ro_flag_bit;
    }
    return base_flags;
}

inline constexpr uint32_t default_rdma_relaxed_ordering_mask(int world_size) noexcept {
    return ds41::tp::tp_feature_policy(world_size).default_rdma_ro ? kRdmaRoSafeAll : kRdmaRoOff;
}

inline uint32_t parse_rdma_relaxed_ordering_str(
    const char* v, bool* valid_out = nullptr, uint32_t default_mask = kRdmaRoOff
) noexcept {
    if (valid_out) *valid_out = true;
    if (!v || v[0] == '\0') return default_mask;
    while (*v != '\0' && std::isspace(static_cast<unsigned char>(*v))) ++v;
    if (*v == '\0') return default_mask;

    auto ieq_trimmed = [](const char* s, const char* target) noexcept {
        while (*s != '\0' && *target != '\0') {
            if (std::tolower(static_cast<unsigned char>(*s)) !=
                std::tolower(static_cast<unsigned char>(*target))) {
                return false;
            }
            ++s;
            ++target;
        }
        if (*target != '\0') return false;
        while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) ++s;
        return *s == '\0';
    };

    if (ieq_trimmed(v, "0") || ieq_trimmed(v, "off") || ieq_trimmed(v, "false")) {
        return kRdmaRoOff;
    }
    if (ieq_trimmed(v, "1") || ieq_trimmed(v, "tx")) {
        return kRdmaRoTxOnly;
    }
    if (ieq_trimmed(v, "2") || ieq_trimmed(v, "rx")) {
        return kRdmaRoCqeOrderedRx;
    }
    if (ieq_trimmed(v, "3") || ieq_trimmed(v, "all") || ieq_trimmed(v, "both")) {
        return kRdmaRoSafeAll;
    }
    if (valid_out) *valid_out = false;
    return default_mask;
}

inline uint32_t rdma_relaxed_ordering_mask_from_env(int world_size = ds41::kWorldSize) noexcept {
    const uint32_t def = default_rdma_relaxed_ordering_mask(world_size);
    const char* raw = std::getenv("DS41_RDMA_RELAXED_ORDERING");
    bool valid = true;
    const uint32_t parsed = parse_rdma_relaxed_ordering_str(raw, &valid, def);
    if (!valid) {
        std::fprintf(stderr,
            "[ds41_rdma] invalid DS41_RDMA_RELAXED_ORDERING='%s' (expected 0..3); keeping default %u\n",
            raw ? raw : "", def);
    }
    return parsed;
}

inline constexpr bool is_rdma_ro_fallback_errno(int err) noexcept {
    return err == EINVAL || err == EOPNOTSUPP
#if defined(ENOTSUP) && (ENOTSUP != EOPNOTSUPP)
        || err == ENOTSUP
#endif
        ;
}

// Registers an MR with optional `IBV_ACCESS_RELAXED_ORDERING`, transparently
// falling back to `base_flags` if the kernel/HCA rejects the RO flag with
// EINVAL / EOPNOTSUPP / ENOTSUP. When `ro_mask == 0` or `kind` is ineligible
// (such as `kInBandFlagSlab`), invokes `reg_fn(base_flags)` directly once.
template <typename RegFn>
inline auto register_mr_with_ro_fallback(
    RegFn&& reg_fn,
    int base_flags,
    RdmaMrKind kind,
    uint32_t ro_mask,
    int ro_flag_bit,
    bool* ro_granted_out = nullptr,
    int* fallback_errno_out = nullptr
) noexcept(noexcept(reg_fn(base_flags))) -> decltype(reg_fn(base_flags)) {
    if (ro_granted_out) *ro_granted_out = false;
    if (fallback_errno_out) *fallback_errno_out = 0;

    const int eff_flags = build_rdma_mr_access_flags(base_flags, kind, ro_mask, ro_flag_bit);
    if (eff_flags == base_flags) {
        return reg_fn(base_flags);
    }

    errno = 0;
    auto mr = reg_fn(eff_flags);
    if (mr != nullptr) {
        if (ro_granted_out) *ro_granted_out = true;
        return mr;
    }
    const int err = errno;
    if (!is_rdma_ro_fallback_errno(err)) {
        return mr;
    }
    if (fallback_errno_out) *fallback_errno_out = err;
    errno = 0;
    return reg_fn(base_flags);
}

} // namespace ds41::comm
