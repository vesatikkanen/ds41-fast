#pragma once

// ============================================================================
// include/ds41_roce_gid.hpp — Per-Device RoCEv2 GID Validation & Selection
//
// Pure C++17 host helpers (zero CUDA / libibverbs dependency, zero runtime
// step overhead; invoked only during native RDMA link bring-up):
//   1. `parse_roce_verbs_csv`: parses dual-rail `dev0[:gid0][,dev1[:gid1]]`
//      preserving BOTH rail-0 and rail-1 GID indices (fixes discarded `gid1`
//      in `04_net_helpers.cuh`). Supports explicit `0..255` or `:auto`.
//   2. `read_sysfs_gid_type`: reads `<sysfs_root>/<dev>/ports/<port>/gid_attrs/types/<idx>`
//      and distinguishes `"RoCE v2"`, `"IB/RoCE v1"`, unknown text, and
//      unreadable/missing sysfs without assuming indices <= 15.
//   3. `select_roce_v2_gid`: validates an explicit per-device GID index
//      (rejecting empty slots and `IB/RoCE v1` fail-closed!) or auto-selects
//      the unique IPv4-mapped (or global IPv6) `RoCE v2` GID across the full
//      port GID table (`[0 .. min(gid_tbl_len, 256))`, supporting indices > 15
//      and asymmetric tables across rail 0 vs rail 1).
//
// Inspired by tu95/sparking (b3d2ecf7, MIT) and @SvangenStudios
// (Picom-code/pico-dgx-ds4#10, MIT). Independent implementation.
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds41::comm {

inline constexpr int kRoceGidDefault       = 3;
inline constexpr int kRoceGidAuto          = -1; // Request full-table RoCE v2 auto-discovery
inline constexpr int kRoceGidInheritRail0  = -2; // DualRailConfig sentinel: copy rail-0 GID setting
inline constexpr int kRoceGidMaxIndex      = 255; // ibv_global_route::sgid_index is uint8_t

enum class RoceGidType : uint8_t {
    kSysfsUnavailable = 0u, // sysfs file missing or unreadable
    kRoceV1           = 1u, // "IB/RoCE v1"
    kRoceV2           = 2u, // "RoCE v2"
    kOther            = 3u, // readable but unrecognized string
};

inline const char* roce_gid_type_name(RoceGidType t) noexcept {
    switch (t) {
        case RoceGidType::kRoceV2:           return "RoCE v2";
        case RoceGidType::kRoceV1:           return "IB/RoCE v1";
        case RoceGidType::kOther:            return "other";
        case RoceGidType::kSysfsUnavailable:
        default:                             return "sysfs_unavailable";
    }
}

enum class RoceGidSelectStatus : uint8_t {
    kOk                         = 0u,
    kOkSysfsUnavailableExplicit = 1u, // explicit non-zero GID accepted when sysfs is not mounted
    kInvalidTableLen            = 2u,
    kRequestedOutOfRange        = 3u,
    kRequestedQueryFailed       = 4u,
    kRequestedEmpty             = 5u,
    kRequestedNotRoceV2         = 6u,
    kNoValidRoceV2              = 7u,
    kAmbiguousRoceV2            = 8u,
};

inline const char* roce_gid_select_status_name(RoceGidSelectStatus s) noexcept {
    switch (s) {
        case RoceGidSelectStatus::kOk:                         return "ok";
        case RoceGidSelectStatus::kOkSysfsUnavailableExplicit: return "ok_explicit_no_sysfs";
        case RoceGidSelectStatus::kInvalidTableLen:            return "invalid_gid_table_len";
        case RoceGidSelectStatus::kRequestedOutOfRange:        return "requested_gid_out_of_range";
        case RoceGidSelectStatus::kRequestedQueryFailed:       return "requested_gid_query_failed";
        case RoceGidSelectStatus::kRequestedEmpty:             return "requested_gid_empty";
        case RoceGidSelectStatus::kRequestedNotRoceV2:         return "requested_gid_not_roce_v2";
        case RoceGidSelectStatus::kNoValidRoceV2:              return "no_valid_roce_v2_gid";
        case RoceGidSelectStatus::kAmbiguousRoceV2:            return "ambiguous_roce_v2_gid";
        default:                                               return "unknown";
    }
}

inline bool roce_gid_select_succeeded(RoceGidSelectStatus s) noexcept {
    return s == RoceGidSelectStatus::kOk ||
           s == RoceGidSelectStatus::kOkSysfsUnavailableExplicit;
}

inline bool roce_gid_is_zero(const uint8_t raw[16]) noexcept {
    for (int i = 0; i < 16; ++i) {
        if (raw[i] != 0u) return false;
    }
    return true;
}

// True for any `::ffff:0:0/96` IPv4-mapped IPv6 prefix (including 0.0.0.0 and 127.x.x.x).
inline bool roce_gid_has_ipv4_mapped_prefix(const uint8_t raw[16]) noexcept {
    for (int i = 0; i < 10; ++i) {
        if (raw[i] != 0u) return false;
    }
    return raw[10] == 0xFFu && raw[11] == 0xFFu;
}

// True for non-zero, non-loopback IPv4-mapped IPv6 GID (`::ffff:a.b.c.d`).
inline bool roce_gid_is_ipv4_mapped(const uint8_t raw[16]) noexcept {
    if (!roce_gid_has_ipv4_mapped_prefix(raw)) return false;
    // Reject 0.0.0.0 and 127.0.0.0/8 loopback.
    if ((raw[12] | raw[13] | raw[14] | raw[15]) == 0u) return false;
    if (raw[12] == 127u) return false;
    return true;
}

// True for IPv6 link-local `fe80::/10`.
inline bool roce_gid_is_link_local_ipv6(const uint8_t raw[16]) noexcept {
    return raw[0] == 0xFEu && (raw[1] & 0xC0u) == 0x80u;
}

// True for non-zero, non-IPv4-mapped, non-link-local, non-loopback, non-multicast IPv6 GID.
inline bool roce_gid_is_global_ipv6(const uint8_t raw[16]) noexcept {
    if (roce_gid_is_zero(raw) || roce_gid_has_ipv4_mapped_prefix(raw) || roce_gid_is_link_local_ipv6(raw)) {
        return false;
    }
    if (raw[0] == 0xFFu) return false; // multicast ff00::/8
    // Reject ::/96 (includes ::1 loopback and deprecated IPv4-compatible addresses)
    bool zero_top96 = true;
    for (int i = 0; i < 12; ++i) {
        if (raw[i] != 0u) { zero_top96 = false; break; }
    }
    if (zero_top96) return false;
    return true;
}

inline RoceGidType parse_sysfs_gid_type_str(const char* raw_text) noexcept {
    if (!raw_text) return RoceGidType::kSysfsUnavailable;
    size_t b = 0u;
    size_t e = std::strlen(raw_text);
    while (b < e && (raw_text[b] == ' ' || raw_text[b] == '\t' || raw_text[b] == '\r' || raw_text[b] == '\n')) ++b;
    while (e > b && (raw_text[e - 1u] == ' ' || raw_text[e - 1u] == '\t' ||
                     raw_text[e - 1u] == '\r' || raw_text[e - 1u] == '\n')) --e;
    if (b == e) return RoceGidType::kOther;
    const size_t len = e - b;
    if (len == 7u && std::memcmp(raw_text + b, "RoCE v2", 7u) == 0) {
        return RoceGidType::kRoceV2;
    }
    if (len == 10u && std::memcmp(raw_text + b, "IB/RoCE v1", 10u) == 0) {
        return RoceGidType::kRoceV1;
    }
    return RoceGidType::kOther;
}

// Reads `<sysfs_root>/<dev_name>/ports/<port_num>/gid_attrs/types/<gid_idx>`.
// Rejects path traversal in `dev_name` or invalid port/index before opening any path.
inline RoceGidType read_sysfs_gid_type(
    const char* dev_name,
    int port_num,
    int gid_idx,
    const char* sysfs_root = "/sys/class/infiniband"
) noexcept {
    if (!dev_name || dev_name[0] == '\0' || !sysfs_root || sysfs_root[0] == '\0' ||
        port_num <= 0 || gid_idx < 0 || gid_idx > kRoceGidMaxIndex) {
        return RoceGidType::kSysfsUnavailable;
    }
    for (const char* p = dev_name; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\' || (*p == '.' && p[1] == '.')) {
            return RoceGidType::kSysfsUnavailable;
        }
    }
    char path[512]{};
    const int n = std::snprintf(
        path, sizeof(path), "%s/%s/ports/%d/gid_attrs/types/%d",
        sysfs_root, dev_name, port_num, gid_idx);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(path)) {
        return RoceGidType::kSysfsUnavailable;
    }
    std::FILE* fp = std::fopen(path, "r");
    if (!fp) return RoceGidType::kSysfsUnavailable;
    char buf[64]{};
    const size_t nread = std::fread(buf, 1u, sizeof(buf) - 1u, fp);
    const int f_err = std::ferror(fp);
    std::fclose(fp);
    if (f_err != 0) return RoceGidType::kSysfsUnavailable;
    buf[nread] = '\0';
    return parse_sysfs_gid_type_str(buf);
}

struct ParsedVerbsDualRail {
    std::string rail0_dev      = "rocep1s0f0";
    std::string rail1_dev      = "roceP2p1s0f0";
    int         rail0_gid      = kRoceGidDefault;
    int         rail1_gid      = kRoceGidDefault;
    bool        rail0_explicit = false;
    bool        rail1_explicit = false;
    bool        ok             = true;
    std::string error;
};

// Parses dual-rail `DS41_VERBS` string `"dev0[:gid0][,dev1[:gid1]]"` preserving BOTH
// rail-0 and rail-1 GID indices. Accepts integer GID indices `0..255` or `:auto`.
inline ParsedVerbsDualRail parse_roce_verbs_csv(const char* verbs_str) {
    ParsedVerbsDualRail out{};
    if (!verbs_str || verbs_str[0] == '\0') {
        return out;
    }

    auto trim = [](std::string s) {
        size_t b = 0u;
        size_t e = s.size();
        while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
        while (e > b && (s[e - 1u] == ' ' || s[e - 1u] == '\t')) --e;
        return s.substr(b, e - b);
    };

    auto parse_one = [&](const std::string& raw_item, std::string& dev_out,
                         int& gid_out, bool& explicit_out, bool& has_gid_token) -> bool {
        has_gid_token = false;
        const std::string item = trim(raw_item);
        if (item.empty()) {
            out.error = "empty verbs device entry";
            return false;
        }
        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            dev_out = item;
            return true;
        }
        if (item.find(':', colon + 1u) != std::string::npos) {
            out.error = "malformed verbs entry '" + item + "' (multiple colons)";
            return false;
        }
        const std::string dev = trim(item.substr(0u, colon));
        const std::string gstr = trim(item.substr(colon + 1u));
        if (dev.empty() || gstr.empty()) {
            out.error = "malformed verbs entry '" + item + "' (expected <dev>:<gid|auto>)";
            return false;
        }
        dev_out = dev;
        has_gid_token = true;

        std::string lower = gstr;
        for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lower == "auto") {
            gid_out = kRoceGidAuto;
            explicit_out = false;
            return true;
        }
        if (gstr.size() > 3u) {
            out.error = "invalid GID index '" + gstr + "' in '" + item + "' (expected 0..255 or auto)";
            return false;
        }
        for (char ch : gstr) {
            if (ch < '0' || ch > '9') {
                out.error = "invalid GID index '" + gstr + "' in '" + item + "' (expected 0..255 or auto)";
                return false;
            }
        }
        const int parsed = std::atoi(gstr.c_str());
        if (parsed < 0 || parsed > kRoceGidMaxIndex) {
            out.error = "GID index " + gstr + " out of range [0..255] in '" + item + "'";
            return false;
        }
        gid_out = parsed;
        explicit_out = true;
        return true;
    };

    const std::string s(verbs_str);
    const size_t comma = s.find(',');
    const std::string first  = (comma == std::string::npos) ? s : s.substr(0u, comma);
    const std::string second = (comma == std::string::npos) ? std::string() : s.substr(comma + 1u);
    if (comma != std::string::npos && second.find(',') != std::string::npos) {
        out.ok = false;
        out.error = "expected 1 or 2 comma-separated verbs entries, got '" + s + "'";
        return out;
    }

    int gid0 = kRoceGidDefault;
    int gid1 = kRoceGidDefault;
    bool exp0 = false;
    bool exp1 = false;
    bool has_gid0 = false;
    bool has_gid1 = false;

    if (!parse_one(first, out.rail0_dev, gid0, exp0, has_gid0)) {
        out.ok = false;
        return out;
    }
    if (comma != std::string::npos) {
        if (!parse_one(second, out.rail1_dev, gid1, exp1, has_gid1)) {
            out.ok = false;
            return out;
        }
        if (!has_gid1 && has_gid0) {
            gid1 = gid0;
            exp1 = exp0;
        }
    } else {
        out.rail1_dev = out.rail0_dev;
        gid1 = gid0;
        exp1 = exp0;
    }

    out.rail0_gid      = gid0;
    out.rail1_gid      = gid1;
    out.rail0_explicit = exp0;
    out.rail1_explicit = exp1;
    out.ok             = true;
    return out;
}

struct RoceGidSelection {
    RoceGidSelectStatus status = RoceGidSelectStatus::kNoValidRoceV2;
    int                 gid_idx = -1;
    RoceGidType         gid_type = RoceGidType::kSysfsUnavailable;
    bool                auto_selected = false;
    uint8_t             gid_raw[16]{};
    int                 candidate_count = 0; // populated on ambiguity diagnostics
    int                 first_candidate = -1;
    int                 second_candidate = -1;
};

// Selects and validates a RoCE v2 GID index for ONE device/port using injected
// callbacks:
//   query_gid(int idx, uint8_t raw_out[16]) -> bool
//   query_type(int idx) -> RoceGidType
//
// Contract:
//   - Scans up to `min(gid_tbl_len, 256)` entries (supports indices > 15 cleanly).
//   - Explicit override (`explicit_gid == true`, `requested_gid >= 0`):
//       Validates `0 <= requested_gid < limit`, non-zero GID bytes, and rejects
//       `IB/RoCE v1` or unrecognized types fail-closed. Accepts confirmed `RoCE v2`
//       (including explicit link-local override), or returns
//       `kOkSysfsUnavailableExplicit` if sysfs is unmounted but GID bytes are non-zero.
//   - Default hint (`explicit_gid == false`, `requested_gid >= 0`):
//       Fast-paths `requested_gid` if it is an IPv4-mapped or global IPv6 `RoCE v2`
//       GID (or non-zero IPv4-mapped/global IPv6 when sysfs is unmounted, preserving
//       container compatibility). Otherwise automatically scans the full GID table
//       for a unique IPv4-mapped `RoCE v2` GID (or unique global/ULA IPv6 `RoCE v2`
//       if zero IPv4 exist).
//   - Explicit auto (`requested_gid == kRoceGidAuto`):
//       Always scans the full GID table for a unique IPv4-mapped (or global IPv6)
//       `RoCE v2` GID; fails closed on zero matches or multiple ambiguous matches.
template <typename QueryGidFn, typename QueryTypeFn>
inline RoceGidSelection select_roce_v2_gid(
    int gid_tbl_len,
    int requested_gid,
    bool explicit_gid,
    QueryGidFn&& query_gid,
    QueryTypeFn&& query_type
) noexcept {
    RoceGidSelection res{};
    if (gid_tbl_len <= 0) {
        res.status = RoceGidSelectStatus::kInvalidTableLen;
        return res;
    }
    const int limit = (gid_tbl_len > (kRoceGidMaxIndex + 1)) ? (kRoceGidMaxIndex + 1) : gid_tbl_len;

    if (explicit_gid) {
        if (requested_gid < 0 || requested_gid >= limit) {
            res.status = RoceGidSelectStatus::kRequestedOutOfRange;
            return res;
        }
        uint8_t raw[16]{};
        if (!query_gid(requested_gid, raw)) {
            res.status = RoceGidSelectStatus::kRequestedQueryFailed;
            return res;
        }
        if (roce_gid_is_zero(raw)) {
            res.status = RoceGidSelectStatus::kRequestedEmpty;
            return res;
        }
        const RoceGidType gt = query_type(requested_gid);
        if (gt == RoceGidType::kRoceV1 || gt == RoceGidType::kOther) {
            res.status = RoceGidSelectStatus::kRequestedNotRoceV2;
            res.gid_type = gt;
            return res;
        }
        res.gid_idx = requested_gid;
        res.gid_type = gt;
        res.auto_selected = false;
        std::memcpy(res.gid_raw, raw, 16u);
        res.status = (gt == RoceGidType::kRoceV2)
            ? RoceGidSelectStatus::kOk
            : RoceGidSelectStatus::kOkSysfsUnavailableExplicit;
        return res;
    }

    // Non-explicit hint fast-path (e.g. default index 3 on standard DGX Spark):
    if (requested_gid >= 0 && requested_gid < limit) {
        uint8_t raw[16]{};
        if (query_gid(requested_gid, raw) && !roce_gid_is_zero(raw)) {
            const RoceGidType gt = query_type(requested_gid);
            if (gt == RoceGidType::kRoceV2 &&
                (roce_gid_is_ipv4_mapped(raw) || roce_gid_is_global_ipv6(raw))) {
                res.status = RoceGidSelectStatus::kOk;
                res.gid_idx = requested_gid;
                res.gid_type = gt;
                res.auto_selected = false;
                std::memcpy(res.gid_raw, raw, 16u);
                return res;
            }
            // If sysfs is completely unavailable on default hint, preserve legacy behavior
            // when the hinted slot carries a valid non-zero IPv4-mapped/global GID.
            if (gt == RoceGidType::kSysfsUnavailable &&
                (roce_gid_is_ipv4_mapped(raw) || roce_gid_is_global_ipv6(raw))) {
                res.status = RoceGidSelectStatus::kOkSysfsUnavailableExplicit;
                res.gid_idx = requested_gid;
                res.gid_type = gt;
                res.auto_selected = false;
                std::memcpy(res.gid_raw, raw, 16u);
                return res;
            }
        }
    }

    // Full-table RoCE v2 scan across [0 .. limit) (handles indices > 15 cleanly).
    int v4_count = 0;
    int v4_first = -1;
    int v4_second = -1;
    uint8_t v4_raw[16]{};

    int v6_count = 0;
    int v6_first = -1;
    int v6_second = -1;
    uint8_t v6_raw[16]{};

    for (int idx = 0; idx < limit; ++idx) {
        uint8_t raw[16]{};
        if (!query_gid(idx, raw) || roce_gid_is_zero(raw)) continue;
        const RoceGidType gt = query_type(idx);
        if (gt != RoceGidType::kRoceV2) continue;

        if (roce_gid_is_ipv4_mapped(raw)) {
            if (v4_count == 0) {
                v4_first = idx;
                std::memcpy(v4_raw, raw, 16u);
            } else if (v4_count == 1) {
                v4_second = idx;
            }
            ++v4_count;
        } else if (roce_gid_is_global_ipv6(raw)) {
            if (v6_count == 0) {
                v6_first = idx;
                std::memcpy(v6_raw, raw, 16u);
            } else if (v6_count == 1) {
                v6_second = idx;
            }
            ++v6_count;
        }
    }

    if (v4_count == 1) {
        res.status = RoceGidSelectStatus::kOk;
        res.gid_idx = v4_first;
        res.gid_type = RoceGidType::kRoceV2;
        res.auto_selected = true;
        std::memcpy(res.gid_raw, v4_raw, 16u);
        return res;
    }
    if (v4_count > 1) {
        res.status = RoceGidSelectStatus::kAmbiguousRoceV2;
        res.candidate_count = v4_count;
        res.first_candidate = v4_first;
        res.second_candidate = v4_second;
        return res;
    }
    if (v6_count == 1) {
        res.status = RoceGidSelectStatus::kOk;
        res.gid_idx = v6_first;
        res.gid_type = RoceGidType::kRoceV2;
        res.auto_selected = true;
        std::memcpy(res.gid_raw, v6_raw, 16u);
        return res;
    }
    if (v6_count > 1) {
        res.status = RoceGidSelectStatus::kAmbiguousRoceV2;
        res.candidate_count = v6_count;
        res.first_candidate = v6_first;
        res.second_candidate = v6_second;
        return res;
    }

    res.status = RoceGidSelectStatus::kNoValidRoceV2;
    return res;
}

} // namespace ds41::comm
