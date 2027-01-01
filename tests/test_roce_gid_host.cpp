// tests/test_roce_gid_host.cpp — Host + ASan/UBSan tests for per-device RoCEv2 GID
// parsing (`gid0` + `gid1`), sysfs `gid_attrs/types` reading, and full-table GID
// validation/auto-selection (including indices > 15, asymmetric dual-rail tables,
// explicit overrides, RoCE v1 rejection, and missing/ambiguous RoCE v2 fail-closed).

#include "ds41_roce_gid.hpp"
#include "ds41_rdma.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace ds41::comm;

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, ...)                                                           \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_fails;                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);            \
            std::fprintf(stderr, __VA_ARGS__);                                     \
            std::fprintf(stderr, "\n");                                            \
        }                                                                          \
    } while (0)

struct FakeGidEntry {
    uint8_t     raw[16]{};
    RoceGidType type = RoceGidType::kSysfsUnavailable;
    bool        query_ok = true;
};

FakeGidEntry make_ipv4_gid(uint8_t a, uint8_t b, uint8_t c, uint8_t d, RoceGidType t) {
    FakeGidEntry e{};
    e.raw[10] = 0xFFu;
    e.raw[11] = 0xFFu;
    e.raw[12] = a;
    e.raw[13] = b;
    e.raw[14] = c;
    e.raw[15] = d;
    e.type = t;
    return e;
}

FakeGidEntry make_fe80_gid(uint8_t tail, RoceGidType t) {
    FakeGidEntry e{};
    e.raw[0] = 0xFEu;
    e.raw[1] = 0x80u;
    e.raw[15] = tail;
    e.type = t;
    return e;
}

FakeGidEntry make_global_v6_gid(uint8_t tail, RoceGidType t) {
    FakeGidEntry e{};
    e.raw[0] = 0xFDu;
    e.raw[1] = 0x01u;
    e.raw[15] = tail;
    e.type = t;
    return e;
}

RoceGidSelection run_fake(const std::vector<FakeGidEntry>& tbl, int req_gid, bool explicit_gid, int tbl_len_override = -1) {
    const int len = (tbl_len_override >= 0) ? tbl_len_override : static_cast<int>(tbl.size());
    return select_roce_v2_gid(
        len, req_gid, explicit_gid,
        [&](int idx, uint8_t out[16]) noexcept -> bool {
            if (idx < 0 || static_cast<size_t>(idx) >= tbl.size() || !tbl[static_cast<size_t>(idx)].query_ok) {
                return false;
            }
            std::memcpy(out, tbl[static_cast<size_t>(idx)].raw, 16u);
            return true;
        },
        [&](int idx) noexcept -> RoceGidType {
            if (idx < 0 || static_cast<size_t>(idx) >= tbl.size()) return RoceGidType::kSysfsUnavailable;
            return tbl[static_cast<size_t>(idx)].type;
        });
}

void test_parse_verbs_csv_preserves_gid0_and_gid1() {
    // 1. Defaults when null or empty
    for (const char* s : {static_cast<const char*>(nullptr), ""}) {
        const auto p = parse_roce_verbs_csv(s);
        CHECK(p.ok && p.rail0_dev == "rocep1s0f0" && p.rail1_dev == "roceP2p1s0f0" &&
              p.rail0_gid == 3 && p.rail1_gid == 3 && !p.rail0_explicit && !p.rail1_explicit,
              "default verbs parse failed");
    }

    // 2. Asymmetric rail0 vs rail1 GIDs (fixes discarded gid1 bug in 04_net_helpers.cuh!)
    {
        const auto p = parse_roce_verbs_csv("rocep1s0f0:3,roceP2p1s0f0:19");
        CHECK(p.ok && p.rail0_dev == "rocep1s0f0" && p.rail1_dev == "roceP2p1s0f0" &&
              p.rail0_gid == 3 && p.rail1_gid == 19 && p.rail0_explicit && p.rail1_explicit,
              "must preserve distinct gid0=3 and gid1=19 (got %d,%d)", p.rail0_gid, p.rail1_gid);
    }

    // 3. Max uint8 index 255 + whitespace trimming
    {
        const auto p = parse_roce_verbs_csv(" mlx5_0 : 0 , mlx5_1 : 255 ");
        CHECK(p.ok && p.rail0_dev == "mlx5_0" && p.rail1_dev == "mlx5_1" &&
              p.rail0_gid == 0 && p.rail1_gid == 255 && p.rail0_explicit && p.rail1_explicit,
              "trimmed 0/255 parse failed");
    }

    // 4. Explicit :auto per rail (case-insensitive) and mixed explicit + auto
    {
        const auto p = parse_roce_verbs_csv("rocep1s0f0:3,roceP2p1s0f0:AUTO");
        CHECK(p.ok && p.rail0_gid == 3 && p.rail0_explicit &&
              p.rail1_gid == kRoceGidAuto && !p.rail1_explicit,
              "mixed explicit+auto parse failed");
    }
    {
        const auto p = parse_roce_verbs_csv("rocep1s0f0:auto");
        CHECK(p.ok && p.rail0_dev == "rocep1s0f0" && p.rail1_dev == "rocep1s0f0" &&
              p.rail0_gid == kRoceGidAuto && p.rail1_gid == kRoceGidAuto &&
              !p.rail0_explicit && !p.rail1_explicit,
              "single-token auto failed");
    }

    // 5. Device without :gid inherits rail0 gid if rail0 had one, or defaults to 3 non-explicit
    {
        const auto p = parse_roce_verbs_csv("rocep1s0f0:7,roceP2p1s0f0");
        CHECK(p.ok && p.rail0_gid == 7 && p.rail1_gid == 7 && p.rail0_explicit && p.rail1_explicit,
              "rail1 inherit from rail0 failed");
    }
    {
        const auto p = parse_roce_verbs_csv("rocep1s0f0,roceP2p1s0f0");
        CHECK(p.ok && p.rail0_gid == 3 && p.rail1_gid == 3 && !p.rail0_explicit && !p.rail1_explicit,
              "bare device names failed");
    }

    // 6. Malformed inputs must fail closed (never silently atoi to 0!)
    for (const char* bad : {":3", "a:", "a:256", "a:999", "a:-1", "a:xyz", "a:1:2",
                            "a:1,b:2,c:3", ",b:3", "a:3,", "a:3,b:256", "a:3,b:-2", "a:1234"}) {
        const auto p = parse_roce_verbs_csv(bad);
        CHECK(!p.ok && !p.error.empty(), "bad verbs '%s' must fail closed", bad);
    }

    std::printf("[PASS] test_parse_verbs_csv_preserves_gid0_and_gid1\n");
}

void test_spark_standard_and_roce_v1_vs_v2() {
    // Matches a standard dual-stack ConnectX-7 table (RFC 5737 documentation IPs):
    //   0: fe80::... (IB/RoCE v1)
    //   1: fe80::... (RoCE v2)
    //   2: ::ffff:198.51.100.11 (IB/RoCE v1)
    //   3: ::ffff:198.51.100.11 (RoCE v2)
    std::vector<FakeGidEntry> tbl(128);
    tbl[0] = make_fe80_gid(0x9Eu, RoceGidType::kRoceV1);
    tbl[1] = make_fe80_gid(0x9Eu, RoceGidType::kRoceV2);
    tbl[2] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV1);
    tbl[3] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV2);

    // Default hint=3 fast-paths to 3
    auto sel = run_fake(tbl, 3, /*explicit=*/false);
    CHECK(sel.status == RoceGidSelectStatus::kOk && sel.gid_idx == 3 && !sel.auto_selected &&
          sel.gid_raw[15] == 11u, "default hint 3 should select 3");

    // Auto mode selects 3 (NOT 1 fe80 v2, NOT 2 IPv4 v1!)
    sel = run_fake(tbl, kRoceGidAuto, /*explicit=*/false);
    CHECK(sel.status == RoceGidSelectStatus::kOk && sel.gid_idx == 3 && sel.auto_selected,
          "auto should select IPv4 RoCE v2 idx 3 (got %d)", sel.gid_idx);

    // Explicit override to RoCE v1 index 2 MUST fail closed!
    sel = run_fake(tbl, 2, /*explicit=*/true);
    CHECK(sel.status == RoceGidSelectStatus::kRequestedNotRoceV2 && !roce_gid_select_succeeded(sel.status),
          "explicit RoCE v1 idx 2 must fail closed");

    // Explicit override to link-local RoCE v2 index 1 MUST succeed (operator override)!
    sel = run_fake(tbl, 1, /*explicit=*/true);
    CHECK(sel.status == RoceGidSelectStatus::kOk && sel.gid_idx == 1 && !sel.auto_selected,
          "explicit link-local RoCE v2 idx 1 override must succeed");

    // Default hint=2 (pointing at RoCE v1) auto-recovers to RoCE v2 idx 3!
    sel = run_fake(tbl, 2, /*explicit=*/false);
    CHECK(sel.status == RoceGidSelectStatus::kOk && sel.gid_idx == 3 && sel.auto_selected,
          "stale non-explicit hint at v1 should auto-select v2 idx 3");

    std::printf("[PASS] test_spark_standard_and_roce_v1_vs_v2\n");
}

void test_high_indices_gt_15_and_asymmetric_dual_rail() {
    // Rail 0 has IPv4 RoCE v2 at idx 3; Rail 1 shifted to idx 19 (> 15!) while idx 3 is empty/v1.
    std::vector<FakeGidEntry> rail0_tbl(128);
    rail0_tbl[0] = make_fe80_gid(0x01u, RoceGidType::kRoceV1);
    rail0_tbl[1] = make_fe80_gid(0x01u, RoceGidType::kRoceV2);
    rail0_tbl[2] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV1);
    rail0_tbl[3] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV2);

    std::vector<FakeGidEntry> rail1_tbl(128);
    rail1_tbl[0]  = make_fe80_gid(0x02u, RoceGidType::kRoceV1);
    rail1_tbl[1]  = make_fe80_gid(0x02u, RoceGidType::kRoceV2);
    rail1_tbl[3]  = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV1); // stale slot is v1!
    rail1_tbl[18] = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV1);
    rail1_tbl[19] = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV2); // > 15!

    // Default hint=3 on both rails -> rail 0 gets 3, rail 1 auto-selects 19!
    const auto r0 = run_fake(rail0_tbl, 3, false);
    const auto r1 = run_fake(rail1_tbl, 3, false);
    CHECK(r0.status == RoceGidSelectStatus::kOk && r0.gid_idx == 3 && !r0.auto_selected, "rail0 -> 3");
    CHECK(r1.status == RoceGidSelectStatus::kOk && r1.gid_idx == 19 && r1.auto_selected &&
          r1.gid_raw[14] == 2u && r1.gid_raw[15] == 11u, "rail1 -> 19 (got %d)", r1.gid_idx);

    // Explicit asymmetric config "rocep1s0f0:3,roceP2p1s0f0:19" validates both rails
    const auto parsed = parse_roce_verbs_csv("rocep1s0f0:3,roceP2p1s0f0:19");
    CHECK(parsed.ok, "parse asymmetric");
    const auto er0 = run_fake(rail0_tbl, parsed.rail0_gid, parsed.rail0_explicit);
    const auto er1 = run_fake(rail1_tbl, parsed.rail1_gid, parsed.rail1_explicit);
    CHECK(er0.status == RoceGidSelectStatus::kOk && er0.gid_idx == 3, "explicit rail0=3");
    CHECK(er1.status == RoceGidSelectStatus::kOk && er1.gid_idx == 19, "explicit rail1=19");

    // Maximum representable sgid_index = 255 works, while > 255 is clamped cleanly
    std::vector<FakeGidEntry> big_tbl(300);
    big_tbl[255] = make_ipv4_gid(198, 51, 100, 19, RoceGidType::kRoceV2);
    const auto s255 = run_fake(big_tbl, kRoceGidAuto, false, 300);
    CHECK(s255.status == RoceGidSelectStatus::kOk && s255.gid_idx == 255, "idx 255 must work");

    std::vector<FakeGidEntry> beyond_tbl(300);
    beyond_tbl[260] = make_ipv4_gid(198, 51, 100, 19, RoceGidType::kRoceV2);
    const auto s260 = run_fake(beyond_tbl, kRoceGidAuto, false, 300);
    CHECK(s260.status == RoceGidSelectStatus::kNoValidRoceV2, "idx >= 256 must not be returned (uint8 sgid_index)");

    std::printf("[PASS] test_high_indices_gt_15_and_asymmetric_dual_rail\n");
}

void test_fail_closed_missing_empty_ambiguous_and_sysfs_modes() {
    // 1. Only IB/RoCE v1 entries -> fail-closed
    {
        std::vector<FakeGidEntry> tbl(16);
        tbl[0] = make_fe80_gid(1, RoceGidType::kRoceV1);
        tbl[2] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV1);
        tbl[3] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kRoceV1);
        const auto s_auto = run_fake(tbl, kRoceGidAuto, false);
        const auto s_def  = run_fake(tbl, 3, false);
        const auto s_exp  = run_fake(tbl, 3, true);
        CHECK(s_auto.status == RoceGidSelectStatus::kNoValidRoceV2, "v1-only auto must fail closed");
        CHECK(s_def.status == RoceGidSelectStatus::kNoValidRoceV2, "v1-only default must fail closed");
        CHECK(s_exp.status == RoceGidSelectStatus::kRequestedNotRoceV2, "v1-only explicit must fail closed");
    }

    // 2. Only link-local fe80:: RoCE v2 (no IPv4/global IPv6) -> auto fails closed
    {
        std::vector<FakeGidEntry> tbl(16);
        tbl[0] = make_fe80_gid(1, RoceGidType::kRoceV1);
        tbl[1] = make_fe80_gid(1, RoceGidType::kRoceV2);
        const auto s_auto = run_fake(tbl, kRoceGidAuto, false);
        CHECK(s_auto.status == RoceGidSelectStatus::kNoValidRoceV2, "fe80-only auto must fail closed");
    }

    // 3. Loopback 127.0.0.1 and 0.0.0.0 IPv4-mapped RoCE v2 must be rejected by auto
    {
        std::vector<FakeGidEntry> tbl(16);
        tbl[3] = make_ipv4_gid(127, 0, 0, 1, RoceGidType::kRoceV2);
        tbl[4] = make_ipv4_gid(0, 0, 0, 0, RoceGidType::kRoceV2);
        CHECK(run_fake(tbl, kRoceGidAuto, false).status == RoceGidSelectStatus::kNoValidRoceV2,
              "loopback/zero IPv4 must be rejected");
    }

    // 4. Unique global IPv6 RoCE v2 works when zero IPv4 exist
    {
        std::vector<FakeGidEntry> tbl(32);
        tbl[1]  = make_fe80_gid(1, RoceGidType::kRoceV2);
        tbl[22] = make_global_v6_gid(0x42u, RoceGidType::kRoceV2);
        const auto s = run_fake(tbl, kRoceGidAuto, false);
        CHECK(s.status == RoceGidSelectStatus::kOk && s.gid_idx == 22 && s.auto_selected,
              "unique global IPv6 RoCE v2 at idx 22 should succeed");
    }

    // 5. Ambiguous multiple IPv4 RoCE v2 entries -> auto fails closed with diagnostics, explicit pin succeeds
    {
        std::vector<FakeGidEntry> tbl(32);
        tbl[3]  = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV2);
        tbl[21] = make_ipv4_gid(198, 51, 100, 12, RoceGidType::kRoceV2);
        const auto s_amb = run_fake(tbl, kRoceGidAuto, false);
        CHECK(s_amb.status == RoceGidSelectStatus::kAmbiguousRoceV2 &&
              s_amb.candidate_count == 2 && s_amb.first_candidate == 3 && s_amb.second_candidate == 21,
              "multiple IPv4 v2 must fail closed as ambiguous");
        const auto s_pin = run_fake(tbl, 21, true);
        CHECK(s_pin.status == RoceGidSelectStatus::kOk && s_pin.gid_idx == 21, "explicit pin resolves ambiguity");
    }

    // 6. Explicit out-of-range, empty, query-failed, zero table len
    {
        std::vector<FakeGidEntry> tbl(16);
        CHECK(run_fake(tbl, 16, true).status == RoceGidSelectStatus::kRequestedOutOfRange, "idx==len OOB");
        CHECK(run_fake(tbl, -1, true).status == RoceGidSelectStatus::kRequestedOutOfRange, "negative explicit OOB");
        CHECK(run_fake(tbl, 3, true).status == RoceGidSelectStatus::kRequestedEmpty, "all-zero explicit empty");
        tbl[3].query_ok = false;
        CHECK(run_fake(tbl, 3, true).status == RoceGidSelectStatus::kRequestedQueryFailed, "query fail");
        CHECK(run_fake(tbl, 3, true, 0).status == RoceGidSelectStatus::kInvalidTableLen, "zero table len");
    }

    // 7. Sysfs unavailable: explicit non-zero allowed with warning status; :auto fails closed!
    {
        std::vector<FakeGidEntry> tbl(16);
        tbl[3] = make_ipv4_gid(198, 51, 100, 11, RoceGidType::kSysfsUnavailable);
        const auto s_exp = run_fake(tbl, 3, true);
        CHECK(s_exp.status == RoceGidSelectStatus::kOkSysfsUnavailableExplicit &&
              roce_gid_select_succeeded(s_exp.status) && s_exp.gid_idx == 3,
              "explicit non-zero survives missing sysfs");
        const auto s_auto = run_fake(tbl, kRoceGidAuto, false);
        CHECK(s_auto.status == RoceGidSelectStatus::kNoValidRoceV2,
              "explicit auto requires confirmed sysfs RoCE v2");
    }

    std::printf("[PASS] test_fail_closed_missing_empty_ambiguous_and_sysfs_modes\n");
}

void test_real_fake_sysfs_directory_tree() {
    char root_tmpl[] = "/tmp/ds41_fake_sysfs_XXXXXX";
    char* root = ::mkdtemp(root_tmpl);
    CHECK(root != nullptr, "mkdtemp failed");
    if (!root) return;

    const std::string base(root);
    auto mk = [](const std::string& p) { (void)::mkdir(p.c_str(), 0700); };
    mk(base + "/roceP2p1s0f0");
    mk(base + "/roceP2p1s0f0/ports");
    mk(base + "/roceP2p1s0f0/ports/1");
    mk(base + "/roceP2p1s0f0/ports/1/gid_attrs");
    mk(base + "/roceP2p1s0f0/ports/1/gid_attrs/types");

    auto write_type = [&](int idx, const char* content) {
        const std::string p = base + "/roceP2p1s0f0/ports/1/gid_attrs/types/" + std::to_string(idx);
        std::FILE* fp = std::fopen(p.c_str(), "w");
        CHECK(fp != nullptr, "fopen %s failed", p.c_str());
        if (fp) {
            std::fputs(content, fp);
            std::fclose(fp);
        }
    };

    write_type(0, "IB/RoCE v1\n");
    write_type(1, "RoCE v2\n");
    write_type(2, "IB/RoCE v1\n");
    write_type(3, "IB/RoCE v1\n");
    write_type(19, "RoCE v2\r\n");
    write_type(20, "weird_proto\n");
    write_type(21, "\n");

    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 0, root) == RoceGidType::kRoceV1, "sysfs idx 0 -> v1");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 1, root) == RoceGidType::kRoceV2, "sysfs idx 1 -> v2");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 19, root) == RoceGidType::kRoceV2, "sysfs idx 19 -> v2");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 20, root) == RoceGidType::kOther, "sysfs idx 20 -> other");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 21, root) == RoceGidType::kOther, "sysfs empty -> other");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 99, root) == RoceGidType::kSysfsUnavailable, "missing idx -> unavail");
    CHECK(read_sysfs_gid_type("../roceP2p1s0f0", 1, 19, root) == RoceGidType::kSysfsUnavailable, "path traversal blocked");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, -1, root) == RoceGidType::kSysfsUnavailable, "negative idx blocked");
    CHECK(read_sysfs_gid_type("roceP2p1s0f0", 1, 256, root) == RoceGidType::kSysfsUnavailable, "idx 256 blocked");

    // End-to-end select_roce_v2_gid backed by real fake sysfs files
    std::vector<FakeGidEntry> tbl(32);
    tbl[0]  = make_fe80_gid(0x11u, RoceGidType::kRoceV1);
    tbl[1]  = make_fe80_gid(0x11u, RoceGidType::kRoceV2);
    tbl[3]  = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV1);
    tbl[19] = make_ipv4_gid(192, 0, 2, 11, RoceGidType::kRoceV2);

    const auto sel = select_roce_v2_gid(
        static_cast<int>(tbl.size()), 3, /*explicit_gid=*/false,
        [&](int idx, uint8_t out[16]) noexcept -> bool {
            std::memcpy(out, tbl[static_cast<size_t>(idx)].raw, 16u);
            return true;
        },
        [&](int idx) noexcept -> RoceGidType {
            return read_sysfs_gid_type("roceP2p1s0f0", 1, idx, root);
        });
    CHECK(sel.status == RoceGidSelectStatus::kOk && sel.gid_idx == 19 && sel.auto_selected,
          "real sysfs tree should auto-select idx 19 (got %d, status=%s)",
          sel.gid_idx, roce_gid_select_status_name(sel.status));

    // Clean up temporary fake sysfs tree
    for (int idx : {0, 1, 2, 3, 19, 20, 21}) {
        ::unlink((base + "/roceP2p1s0f0/ports/1/gid_attrs/types/" + std::to_string(idx)).c_str());
    }
    ::rmdir((base + "/roceP2p1s0f0/ports/1/gid_attrs/types").c_str());
    ::rmdir((base + "/roceP2p1s0f0/ports/1/gid_attrs").c_str());
    ::rmdir((base + "/roceP2p1s0f0/ports/1").c_str());
    ::rmdir((base + "/roceP2p1s0f0/ports").c_str());
    ::rmdir((base + "/roceP2p1s0f0").c_str());
    ::rmdir(base.c_str());

    std::printf("[PASS] test_real_fake_sysfs_directory_tree\n");
}

} // namespace

int main() {
    test_parse_verbs_csv_preserves_gid0_and_gid1();
    test_spark_standard_and_roce_v1_vs_v2();
    test_high_indices_gt_15_and_asymmetric_dual_rail();
    test_fail_closed_missing_empty_ambiguous_and_sysfs_modes();
    test_real_fake_sysfs_directory_tree();
    std::printf("%s test_roce_gid_host (%d checks, %d failures)\n",
                g_fails ? "[FAIL]" : "[PASS]", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
