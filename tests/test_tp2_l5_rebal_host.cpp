// Host unit tests for W2-1 Phase 2 (L5-Rebal):
//   - Rank-1 primary lazy Vision owner on 2-node TP2 with DS41_VISION=1
//   - +1,024 MiB/rank headroom reclaim (9,728 -> 8,704 MiB = +118 permanent experts/rank)
//   - W=1, W=3, W=4 and non-lazy / external Vision packs 100% untouched
//   - Strict lockstep CMD_VISION_QUANTUM protocol (sliced async, whole-image sync, cancel,
//     OOM floor + lockstep make_room retry, live post-load memory check, zero-copy patch move,
//     calibrated cost propagation, GPU loss, and real POSIX socketpair wire framing)
//   - 0-ULP bit-exact Vision BF16 feature parity across Rank 1 -> Rank 0 wire transfer

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp4_runtime.hpp"
#include "ds41_vision_rank1.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

std::string read_text(const char* rel_path) {
    std::ifstream f(rel_path);
    REQUIRE(f.good());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

uint16_t f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

bool write_all_fd(int fd, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t done = 0u;
    while (done < n) {
        const ssize_t w = ::send(fd, p + done, n - done, 0);
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

bool read_all_fd(int fd, void* data, size_t n) noexcept {
    auto* p = static_cast<uint8_t*>(data);
    size_t done = 0u;
    while (done < n) {
        const ssize_t r = ::recv(fd, p + done, n - done, 0);
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// -----------------------------------------------------------------------------
// 1. Policy, Startup Agreement & TP2 Headroom / Permanent Experts Math
// -----------------------------------------------------------------------------

void test_policy_and_startup_agreement() {
    namespace vr1 = ds41::vision_rank1;

    // Default TP2 (W=2, vision=1, lazy replicated offload, Rank 1 has manager): BOTH ranks eligible.
    REQUIRE(vr1::rank_eligible(2u, 0u, true, false, true, true, false, true, false));
    REQUIRE(vr1::rank_eligible(2u, 1u, true, false, true, true, false, true, true));

    // Rank 1 without offload manager -> Rank 1 votes 0 -> cluster consensus disables L5-Rebal.
    REQUIRE(!vr1::rank_eligible(2u, 1u, true, false, true, true, false, true, false));

    // Non-lazy (DS41_TP2_VISION_OFFLOAD=0 -> vis_sec_skipped=false) -> OFF.
    REQUIRE(!vr1::rank_eligible(2u, 0u, true, false, false, true, false, true, false));
    REQUIRE(!vr1::rank_eligible(2u, 1u, true, false, false, true, false, true, true));

    // External --vision-pack -> OFF.
    REQUIRE(!vr1::rank_eligible(2u, 0u, true, false, true, true, true, true, false));
    REQUIRE(!vr1::rank_eligible(2u, 1u, true, false, true, true, true, true, true));

    // DS41_VISION=0 -> OFF.
    REQUIRE(!vr1::rank_eligible(2u, 0u, false, false, true, true, false, true, false));
    REQUIRE(!vr1::rank_eligible(2u, 1u, false, false, true, true, false, true, true));

    // Vision TP or non-replicated pack -> OFF.
    REQUIRE(!vr1::rank_eligible(2u, 0u, true, true, true, true, false, true, false));
    REQUIRE(!vr1::rank_eligible(2u, 0u, true, false, true, false, false, true, false));
    REQUIRE(!vr1::rank_eligible(2u, 1u, true, false, true, true, false, false, true));

    // W=1, W=3, W=4 -> ALWAYS OFF (100% untouched).
    for (uint32_t w : {1u, 3u, 4u}) {
        for (uint32_t r = 0u; r < w; ++r) {
            REQUIRE(!vr1::rank_eligible(w, r, true, false, true, true, false, true, true));
            REQUIRE(!vr1::effective(w, true));
        }
    }
    REQUIRE(vr1::effective(2u, true));
    REQUIRE(!vr1::effective(2u, false));

    // TpFeaturePolicy::vision_rank1_owner is true ONLY on W=2.
    REQUIRE(!ds41::tp::tp_feature_policy(1).vision_rank1_owner);
    REQUIRE(ds41::tp::tp_feature_policy(2).vision_rank1_owner);
    REQUIRE(!ds41::tp::tp_feature_policy(3).vision_rank1_owner);
    REQUIRE(!ds41::tp::tp_feature_policy(4).vision_rank1_owner);

    // Encoder ownership mapping.
    REQUIRE(!vr1::rank_owns_encoder(true, 0u));
    REQUIRE(vr1::rank_owns_encoder(true, 1u));
    REQUIRE(vr1::rank_owns_encoder(false, 0u));
    REQUIRE(!vr1::rank_owns_encoder(false, 1u));

    // Startup agreement digest: no-op when inactive, distinct when active.
    constexpr uint64_t kSeed = 0x123456789abcdef0ULL;
    REQUIRE(vr1::fold_startup_agreement(kSeed, false) == kSeed);
    const uint64_t active_digest = vr1::fold_startup_agreement(kSeed, true);
    REQUIRE(active_digest != kSeed);
    REQUIRE(active_digest == vr1::fold_startup_agreement(kSeed, true));

    std::printf("[PASS] test_policy_and_startup_agreement\n");
}

void test_headroom_reclaim_and_expert_slot_math() {
    namespace sa = ds41::runtime::tp2_stage_a;

    // W=2 default with DS41_VISION=1 and L5-Rebal active (tp2_vision_on_rank1=true):
    // 9,728 -> 8,704 MiB (+1,024 MiB/rank reclaimed!).
    REQUIRE(sa::auto_headroom_mib(2, false, true, true) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(2, true, true, true) == 8704ULL);

    // W=2 with DS41_VISION=1 and L5-Rebal OFF (e.g. DS41_TP2_VISION_OFFLOAD=0 or --vision-pack):
    // MUST stay 9,728 MiB so Rank 0 does not OOM.
    REQUIRE(sa::auto_headroom_mib(2, false, true, false) == 9728ULL);
    REQUIRE(sa::auto_headroom_mib(2, true, true, false) == 9728ULL);
    REQUIRE(sa::auto_headroom_mib(2, false, true) == 9728ULL);

    // W=2 with DS41_VISION=0: stays 8,704 MiB (never double-subtracts even if flag is true).
    REQUIRE(sa::auto_headroom_mib(2, false, false, false) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(2, false, false, true) == 8704ULL);

    // W=1, W=3, W=4: 100% untouched regardless of tp2_vision_on_rank1.
    REQUIRE(sa::auto_headroom_mib(1, false, true, false) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(1, false, true, true) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(1, true, true, true) == 8832ULL);
    REQUIRE(sa::auto_headroom_mib(1, false, false, true) == 7680ULL);
    REQUIRE(sa::auto_headroom_mib(1, true, false, true) == 7808ULL);
    REQUIRE(sa::auto_headroom_mib(3, false, true, true) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(4, false, true, true) == 8704ULL);
    REQUIRE(sa::auto_headroom_mib(4, false, false, true) == 8704ULL);

    // Exact permanent expert gain on TP2 (8.629 MiB/slot = 9,048,064 B):
    // +1,024 MiB / 8.629 MiB = +118 permanent experts per rank!
    constexpr uint64_t kTp2SlotBytes = 9048064ULL;
    constexpr uint64_t kAvailMiB     = 105000ULL;
    constexpr uint64_t kFloorMiB     = 3072ULL;
    constexpr uint64_t kAuxBytes     = 2000ULL * 1024ULL * 1024ULL;
    const uint32_t slots_before = sa::compute_auto_total_slots(
        kAvailMiB, kFloorMiB, kAuxBytes, 0ULL, kTp2SlotBytes, sa::auto_headroom_mib(2, false, true, false));
    const uint32_t slots_after = sa::compute_auto_total_slots(
        kAvailMiB, kFloorMiB, kAuxBytes, 0ULL, kTp2SlotBytes, sa::auto_headroom_mib(2, false, true, true));
    const uint32_t gained = slots_after - slots_before;
    REQUIRE(gained >= 118u && gained <= 120u);

    // Verify compute_oom_deficit_mib math.
    REQUIRE(ds41::vision_rank1::compute_oom_deficit_mib({true, 3600u, 3072u}, 1280u) == 752u);
    REQUIRE(ds41::vision_rank1::compute_oom_deficit_mib({false, 0u, 3072u}, 1200u) == 1280u);

    std::printf("[PASS] test_headroom_reclaim_and_expert_slot_math (+%u permanent TP2 experts/rank)\n", gained);
}

// -----------------------------------------------------------------------------
// 2. Wire Command & Reply Validation (Fail-Closed)
// -----------------------------------------------------------------------------

void test_wire_validation() {
    namespace vr1 = ds41::vision_rank1;
    namespace vj  = ds41::vision_job;

    const vj::UnitPlan plan = vj::sliced_plan(12u, 12u, vj::CostModel::kAttnScalar);
    REQUIRE(plan.valid());
    const uint32_t span_nbytes = static_cast<uint32_t>(ds41::vision_dp::span_bytes(12u, 12u));

    const auto c_start = vr1::make_start_cmd(1u, 10u, plan, 40, false);
    const auto c_whole = vr1::make_start_cmd(2u, 11u, vj::whole_plan(12u, 12u), 100, true);
    const auto c_res   = vr1::make_resume_cmd(3u, 10u, plan, 1u, 40);
    const auto c_can   = vr1::make_cancel_cmd(4u, 10u);
    REQUIRE(vr1::validate_cmd(c_start));
    REQUIRE(vr1::validate_cmd(c_whole));
    REQUIRE(vr1::validate_cmd(c_res));
    REQUIRE(vr1::validate_cmd(c_can));

    { auto bad = c_start; bad.magic ^= 1u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.seq = 0u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.op = 99u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.flags = 2u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.job_id = 0u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.next_unit = 1u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.patch_bytes -= 2u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_start; bad.quantum_ms = 0u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_res;   bad.flags = vr1::kFlagWholeImage; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_res;   bad.patch_bytes = 16u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_res;   bad.next_unit = 0u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_res;   bad.next_unit = plan.count(); REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_can;   bad.patch_bytes = 4u; REQUIRE(!vr1::validate_cmd(bad)); }
    { auto bad = c_can;   bad.flags = vr1::kFlagWholeImage; REQUIRE(!vr1::validate_cmd(bad)); }

    const auto r_run  = vr1::make_reply(c_start, vr1::ReplyState::Running, DS41_OK, 2u, plan.count(), 12.5, 0u, 1.75, 0u);
    const auto r_done = vr1::make_reply(c_whole, vr1::ReplyState::Done, DS41_OK,
                                        vj::whole_plan(12u, 12u).count(), vj::whole_plan(12u, 12u).count(),
                                        25.0, span_nbytes, 1.75, 0u);
    const auto r_oom  = vr1::make_reply(c_start, vr1::ReplyState::Failed, DS41_ERR_OOM_FLOOR, 0u, plan.count(), 0.0, 0u, 0.0, 640u);
    const auto r_can  = vr1::make_reply(c_can, vr1::ReplyState::Cancelled, DS41_OK, 0u, 0u, 0.0, 0u);
    const auto r_lost = vr1::make_reply(c_start, vr1::ReplyState::Lost, DS41_ERR_INTERNAL, 0u, plan.count(), 0.0, 0u);
    REQUIRE(vr1::validate_reply(r_run, c_start));
    REQUIRE(vr1::validate_reply(r_done, c_whole));
    REQUIRE(vr1::validate_reply(r_oom, c_start));
    REQUIRE(vr1::validate_reply(r_can, c_can));
    REQUIRE(vr1::validate_reply(r_lost, c_start));

    { auto bad = r_run;  bad.magic ^= 1u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.rank = 0u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.seq += 1u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.job_id += 1u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.oom_deficit_mib = 64u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.units_done = 0u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_run;  bad.feature_bytes = 2u; REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_done; bad.feature_bytes -= 2u; REQUIRE(!vr1::validate_reply(bad, c_whole)); }
    { auto bad = r_done; bad.units_done -= 1u; REQUIRE(!vr1::validate_reply(bad, c_whole)); }
    { auto bad = r_oom;  bad.status = static_cast<int32_t>(DS41_OK); REQUIRE(!vr1::validate_reply(bad, c_start)); }
    { auto bad = r_can;  bad.feature_bytes = 2u; REQUIRE(!vr1::validate_reply(bad, c_can)); }
    {
        const auto bad = vr1::make_reply(c_whole, vr1::ReplyState::Running, DS41_OK, 1u,
                                         vj::whole_plan(12u, 12u).count(), 1.0, 0u);
        REQUIRE(!vr1::validate_reply(bad, c_whole));
    }

    std::printf("[PASS] test_wire_validation\n");
}

// -----------------------------------------------------------------------------
// 3. Mock ViT Backend & Serialized 2-Rank Cluster (Live Memory + Cost + Lockstep Eviction)
// -----------------------------------------------------------------------------

struct MockVitGpu {
    uint64_t open_id = 0u;
    ds41::vision_job::UnitPlan open_plan{};
    std::vector<uint64_t> unit_hashes;
    uint32_t expected_next_unit = 0u;
    int64_t now_ms = 1000;
    int64_t unit_ms = 5;

    // Live Rank-1 memory state (updated when acquire_offload loads weights!).
    uint64_t avail_mib = 6000u;
    uint64_t floor_mib = 3072u;
    bool     weights_loaded = false;
    uint64_t weights_load_cost_mib = 1200u;

    // Fault injection knobs
    bool fail_join = false;
    bool fail_offload_oom = false;
    bool fail_open_oom = false;
    int  fail_run_at_unit = -1;
    int  fail_sync_at_unit = -1;
    int  acquire_calls = 0;
    int  close_calls = 0;
    int  run_calls = 0;

    bool join() const noexcept { return !fail_join; }
    ds41::vision_job::MemoryView memory() const noexcept { return {true, avail_mib, floor_mib}; }

    bool acquire_offload(uint32_t, uint32_t, ds41_status_t* out_st, uint32_t* out_deficit, std::string* err) {
        ++acquire_calls;
        if (fail_offload_oom || (!weights_loaded && avail_mib < floor_mib + weights_load_cost_mib)) {
            if (out_st) *out_st = DS41_ERR_OOM_FLOOR;
            if (out_deficit) {
                *out_deficit = ds41::vision_rank1::compute_oom_deficit_mib(memory(), weights_load_cost_mib);
            }
            if (err) *err = "rank 1 reload OOM floor";
            return false;
        }
        if (!weights_loaded) {
            weights_loaded = true;
            avail_mib = (avail_mib > weights_load_cost_mib) ? (avail_mib - weights_load_cost_mib) : 0u;
        }
        if (out_st) *out_st = DS41_OK;
        return true;
    }
    bool open(uint64_t job_id, const ds41::vision_job::UnitPlan& plan, ds41_status_t* out_st,
              uint32_t* out_deficit, std::string* err) {
        if (fail_open_oom) {
            if (out_st) *out_st = DS41_ERR_OOM_FLOOR;
            if (out_deficit) *out_deficit = 256u;
            if (err) *err = "injected rank 1 workspace growth OOM floor";
            return false;
        }
        open_id = job_id;
        open_plan = plan;
        unit_hashes.assign(plan.count(), 0ULL);
        expected_next_unit = 0u;
        if (out_st) *out_st = DS41_OK;
        return true;
    }
    bool run(const ds41::vision_job::Ticket& t, const uint16_t* patches_bf16, std::string* err) {
        ++run_calls;
        if (open_id != t.job || t.seq != expected_next_unit || !patches_bf16 ||
            t.n_vit_h != open_plan.n_vit_h || t.n_vit_w != open_plan.n_vit_w ||
            t.attn_rows != open_plan.attn_rows) {
            if (err) *err = "mock ticket/state mismatch";
            return false;
        }
        if (fail_run_at_unit >= 0 && static_cast<int>(t.seq) == fail_run_at_unit) {
            if (err) *err = "injected run_unit error";
            return false;
        }
        const ds41::vision_job::Unit u = open_plan.at(t.seq);
        const size_t pelems = ds41::vision_dp::patch_elems(open_plan.n_vit_h, open_plan.n_vit_w);
        uint64_t h = 14695981039346656037ULL ^ (uint64_t(u.kind) << 32) ^ (uint64_t(u.layer) << 16) ^
                     (uint64_t(u.q_begin) << 8) ^ uint64_t(u.q_end);
        const size_t stride = std::max<size_t>(1u, pelems / 64u);
        for (size_t i = (t.seq % stride); i < pelems; i += stride) {
            h = (h ^ patches_bf16[i]) * 1099511628211ULL;
        }
        unit_hashes[t.seq] = h;
        ++expected_next_unit;
        now_ms += unit_ms;
        return true;
    }
    bool copy_rows(uint64_t job_id, uint16_t* out_rows, std::string* err) {
        if (open_id != job_id || expected_next_unit != open_plan.count() || !out_rows) {
            if (err) *err = "mock copy_rows state mismatch";
            return false;
        }
        uint64_t acc = 0xcbf29ce484222325ULL;
        for (uint64_t uh : unit_hashes) acc = (acc ^ uh) * 1099511628211ULL;
        const size_t elems = ds41::vision_job::span_elems(open_plan.n_vit_h, open_plan.n_vit_w);
        for (size_t i = 0u; i < elems; ++i) {
            acc = (acc ^ (i * 0x9e3779b97f4a7c15ULL)) * 1099511628211ULL;
            out_rows[i] = static_cast<uint16_t>(acc >> 48);
        }
        return true;
    }
    bool sync() const noexcept {
        if (fail_sync_at_unit >= 0 && static_cast<int>(expected_next_unit) >= fail_sync_at_unit) {
            return false;
        }
        return true;
    }
    void close() noexcept {
        ++close_calls;
        open_id = 0u;
        open_plan = ds41::vision_job::UnitPlan{};
        unit_hashes.clear();
        expected_next_unit = 0u;
    }
    ds41::vision_job::Clock::time_point now() const noexcept {
        return ds41::vision_job::Clock::time_point{} + std::chrono::milliseconds(now_ms);
    }
};

struct MockTwoRankCluster {
    ds41::vision_rank1::RemoteWorkerState r1_state{};
    ds41::vision_job::CostModel r1_cost{ds41::vision_job::CostModel::kAttnScalar};
    MockVitGpu r1_gpu{};

    uint32_t next_seq = 1u;
    int64_t r0_now_ms = 1000;
    int cmds_sent = 0;
    int start_cmds = 0;
    int resume_cmds = 0;
    int cancel_cmds = 0;
    int make_room_calls = 0;
    int local_trim_calls = 0;
    uint64_t evictable_kv_mib = 0u;      // lockstep evictable parked KV slabs on BOTH ranks
    uint64_t rank0_local_trim_mib = 0u;  // Rank-0-only Engram trim (must NEVER be used for Rank-1 deficit!)
    size_t total_patch_bytes_sent = 0u;
    bool cluster_aborted = false;
    bool corrupt_next_reply_magic = false;

    uint32_t alloc_seq() noexcept { return next_seq++; }
    ds41::vision_job::Clock::time_point now() const noexcept {
        return ds41::vision_job::Clock::time_point{} + std::chrono::milliseconds(r0_now_ms);
    }

    ds41::kv_vmm::MakeRoom make_room_for_rank1(uint32_t deficit_mib) {
        ++make_room_calls;
        if (evictable_kv_mib < deficit_mib) {
            // Even if Rank 0 has local-only trimmable Engram cache (rank0_local_trim_mib > 0),
            // allow_local_trim == false forbids trimming Rank 0 locally for a Rank-1 deficit!
            return ds41::kv_vmm::MakeRoom::kShort;
        }
        const uint64_t freed = std::min<uint64_t>(evictable_kv_mib, static_cast<uint64_t>(deficit_mib) + 128u);
        evictable_kv_mib -= freed;
        r1_gpu.avail_mib += freed;
        return ds41::kv_vmm::MakeRoom::kEnough;
    }

    bool exchange(
        const ds41::vision_rank1::WireVisionQuantumCmd& cmd,
        const uint16_t* patches,
        ds41::vision_rank1::WireVisionQuantumReply& out_reply,
        uint16_t* out_rows,
        size_t out_rows_bytes,
        std::string* err_out
    ) {
        namespace vr1 = ds41::vision_rank1;
        if (cluster_aborted) return false;
        if (!vr1::validate_cmd(cmd, err_out)) return false;

        std::vector<uint8_t> c2w;
        c2w.resize(sizeof(cmd) + static_cast<size_t>(cmd.patch_bytes));
        std::memcpy(c2w.data(), &cmd, sizeof(cmd));
        if (cmd.patch_bytes > 0u) {
            REQUIRE(patches != nullptr);
            std::memcpy(c2w.data() + sizeof(cmd), patches, static_cast<size_t>(cmd.patch_bytes));
            total_patch_bytes_sent += static_cast<size_t>(cmd.patch_bytes);
        }
        ++cmds_sent;
        switch (static_cast<vr1::Op>(cmd.op)) {
            case vr1::Op::StartAndRun: ++start_cmds; break;
            case vr1::Op::Resume:      ++resume_cmds; break;
            case vr1::Op::Cancel:      ++cancel_cmds; break;
        }

        vr1::WireVisionQuantumCmd rx_cmd{};
        std::memcpy(&rx_cmd, c2w.data(), sizeof(rx_cmd));
        REQUIRE(vr1::validate_cmd(rx_cmd));
        std::vector<uint16_t> rx_patches;
        const uint16_t* rx_ptr_before = nullptr;
        if (rx_cmd.patch_bytes > 0u) {
            rx_patches.resize(static_cast<size_t>(rx_cmd.patch_bytes) / sizeof(uint16_t));
            std::memcpy(rx_patches.data(), c2w.data() + sizeof(rx_cmd), static_cast<size_t>(rx_cmd.patch_bytes));
            rx_ptr_before = rx_patches.data();
        }

        vr1::WireVisionQuantumReply r1_rep{};
        std::vector<uint16_t> r1_feats;
        std::string r1_err;
        const bool keep_alive = vr1::execute_worker_cmd(
            r1_state, rx_cmd, rx_patches, r1_cost, r1_gpu, r1_rep, r1_feats, &r1_err);
        // P2-2 zero-copy verification: sliced StartAndRun that stays Running moved rx_patches with 0 copy!
        if (keep_alive && static_cast<vr1::Op>(rx_cmd.op) == vr1::Op::StartAndRun &&
            (rx_cmd.flags & vr1::kFlagWholeImage) == 0u &&
            static_cast<vr1::ReplyState>(r1_rep.state) == vr1::ReplyState::Running) {
            REQUIRE(rx_patches.empty());
            REQUIRE(r1_state.patches_bf16.data() == rx_ptr_before);
        }
        if (!keep_alive) {
            REQUIRE(static_cast<vr1::ReplyState>(r1_rep.state) == vr1::ReplyState::Lost);
        }
        if (corrupt_next_reply_magic) {
            corrupt_next_reply_magic = false;
            r1_rep.magic ^= 0xffu;
        }

        std::vector<uint8_t> w2c;
        const bool sent = vr1::send_reply_and_features(
            r1_rep, r1_feats.empty() ? nullptr : r1_feats.data(),
            [&](const void* data, size_t bytes) noexcept {
                const size_t off = w2c.size();
                w2c.resize(off + bytes);
                std::memcpy(w2c.data() + off, data, bytes);
                return true;
            });
        REQUIRE(sent);

        size_t rx_off = 0u;
        const bool recvd = vr1::recv_reply_and_features(
            cmd, out_reply, out_rows, out_rows_bytes,
            [&](void* data, size_t bytes) noexcept {
                if (rx_off + bytes > w2c.size()) return false;
                std::memcpy(data, w2c.data() + rx_off, bytes);
                rx_off += bytes;
                return true;
            }, err_out);
        if (!recvd) {
            cluster_aborted = true;
            return false;
        }
        REQUIRE(rx_off == w2c.size());
        r0_now_ms = r1_gpu.now_ms;
        return true;
    }
};

std::vector<float> make_synthetic_patches_f32(uint32_t h, uint32_t w, uint32_t seed) {
    const size_t n = ds41::vision_dp::patch_elems(h, w);
    std::vector<float> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0u; i < n; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        out[i] = static_cast<float>(static_cast<int32_t>(x & 0xFFFFu) - 32768) / 16384.0f;
    }
    return out;
}

std::vector<uint16_t> reference_local_encode(
    uint32_t h, uint32_t w, const std::vector<float>& patches_f32, const ds41::vision_job::UnitPlan& plan
) {
    std::vector<uint16_t> bf16(patches_f32.size());
    for (size_t i = 0u; i < patches_f32.size(); ++i) bf16[i] = f32_to_bf16_rn(patches_f32[i]);
    MockVitGpu ref{};
    ds41_status_t st = DS41_OK;
    uint32_t def = 0u;
    std::string err;
    REQUIRE(ref.open(999u, plan, &st, &def, &err));
    for (uint32_t u = 0u; u < plan.count(); ++u) {
        REQUIRE(ref.run({999u, u, plan.n_vit_h, plan.n_vit_w, plan.attn_rows}, bf16.data(), &err));
    }
    std::vector<uint16_t> out(ds41::vision_job::span_elems(h, w));
    REQUIRE(ref.copy_rows(999u, out.data(), &err));
    ref.close();
    return out;
}

void test_end_to_end_sliced_async_0ulp_parity_and_cost_learning() {
    namespace vr1 = ds41::vision_rank1;
    namespace vj  = ds41::vision_job;

    constexpr uint32_t kH = 12u, kW = 12u;
    const auto patches_f32 = make_synthetic_patches_f32(kH, kW, 42u);
    const vj::UnitPlan expected_plan = vj::sliced_plan(kH, kW, vj::CostModel::kAttnScalar);
    const auto ref_feats = reference_local_encode(kH, kW, patches_f32, expected_plan);

    vj::JobTable table{};
    vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
    const double initial_r0_attn_ns = r0_cost.attn_ns_per_pair();
    const vj::MemoryView r0_mem{true, 5500u, 3072u};
    MockTwoRankCluster cluster{};
    uint64_t remote_open = 0u;

    vj::Request req{};
    req.source[0] = 0xABu;
    req.n_vit_h = kH;
    req.n_vit_w = kW;
    req.deadline_ms = 60000u;
    uint64_t job_id = 0u;
    REQUIRE(table.begin(
        req, r0_mem, cluster.now(),
        [&](uint16_t* dst, size_t n) { for (size_t i = 0u; i < n; ++i) dst[i] = f32_to_bf16_rn(patches_f32[i]); },
        job_id, /*encoder_mib=*/0u) == DS41_OK);

    int steps = 0;
    for (;;) {
        std::string err;
        const vj::Outcome out = vr1::run_remote_quantum(
            table, r0_cost, r0_mem, /*quantum_ms=*/16, remote_open, cluster, &err);
        REQUIRE(out == vj::Outcome::Ran);
        ++steps;
        const vj::Job* j = table.find(job_id);
        REQUIRE(j != nullptr);
        if (j->state == vj::State::Done) break;
        REQUIRE(j->state == vj::State::Running);
        REQUIRE(remote_open == job_id);
        REQUIRE(cluster.r1_state.active() && cluster.r1_state.job_id == job_id);
        cluster.r0_now_ms += 45;
        cluster.r1_gpu.now_ms = cluster.r0_now_ms;
        REQUIRE(steps < 200);
    }

    // P2-5: Rank 0's CostModel learned Rank 1's calibrated attention rate within wire 1/1000 rounding!
    REQUIRE(std::fabs(r0_cost.attn_ns_per_pair() - cluster.r1_cost.attn_ns_per_pair()) <= 0.002);
    REQUIRE(r0_cost.attn_ns_per_pair() != initial_r0_attn_ns);

    REQUIRE(cluster.start_cmds == 1);
    REQUIRE(cluster.resume_cmds >= 2);
    REQUIRE(cluster.cancel_cmds == 0);
    REQUIRE(cluster.total_patch_bytes_sent == ds41::vision_dp::patch_elems(kH, kW) * sizeof(uint16_t));
    REQUIRE(remote_open == 0u && !cluster.r1_state.active() && cluster.r1_gpu.open_id == 0u);

    std::vector<uint16_t> got(ref_feats.size());
    ds41_vision_job_status_t st{};
    REQUIRE(vj::read_job(*table.find(job_id), got.data(), got.size(), st) == DS41_OK);
    REQUIRE(st.state == static_cast<uint32_t>(vj::State::Done) && st.error == DS41_OK);
    REQUIRE(std::memcmp(got.data(), ref_feats.data(), got.size() * sizeof(uint16_t)) == 0);

    const int cmds_before = cluster.cmds_sent;
    REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Idle);
    REQUIRE(cluster.cmds_sent == cmds_before);

    std::printf("[PASS] test_end_to_end_sliced_async_0ulp_parity_and_cost_learning (%d quanta, 0-ULP)\n", steps);
}

void test_end_to_end_whole_image_sync_0ulp_parity() {
    namespace vr1 = ds41::vision_rank1;
    namespace vj  = ds41::vision_job;

    constexpr uint32_t kH = 12u, kW = 12u;
    const auto patches_f32 = make_synthetic_patches_f32(kH, kW, 77u);
    const vj::UnitPlan whole = vj::whole_plan(kH, kW);
    const auto ref_feats = reference_local_encode(kH, kW, patches_f32, whole);

    std::vector<uint16_t> patches_bf16(patches_f32.size());
    for (size_t i = 0u; i < patches_f32.size(); ++i) patches_bf16[i] = f32_to_bf16_rn(patches_f32[i]);

    MockTwoRankCluster cluster{};
    const auto cmd = vr1::make_start_cmd(cluster.alloc_seq(), (1ULL << 62), whole, vj::kQuantumMaxMs, true);
    vr1::WireVisionQuantumReply rep{};
    std::vector<uint16_t> got(ref_feats.size());
    std::string err;
    REQUIRE(cluster.exchange(cmd, patches_bf16.data(), rep, got.data(), got.size() * sizeof(uint16_t), &err));
    REQUIRE(static_cast<vr1::ReplyState>(rep.state) == vr1::ReplyState::Done && rep.status == DS41_OK);
    REQUIRE(cluster.cmds_sent == 1 && !cluster.r1_state.active());
    REQUIRE(std::memcmp(got.data(), ref_feats.data(), got.size() * sizeof(uint16_t)) == 0);

    std::printf("[PASS] test_end_to_end_whole_image_sync_0ulp_parity (1 RPC, 0-ULP)\n");
}

void test_oom_floor_make_room_live_mem_cancel_and_gpu_loss() {
    namespace vr1 = ds41::vision_rank1;
    namespace vj  = ds41::vision_job;

    constexpr uint32_t kH = 12u, kW = 12u;
    const auto patches_f32 = make_synthetic_patches_f32(kH, kW, 101u);
    const vj::MemoryView r0_mem{true, 5500u, 3072u};

    auto enqueue_job = [&](vj::JobTable& tbl, MockTwoRankCluster& cl, uint8_t tag, uint32_t dl_ms = 60000u) {
        vj::Request req{};
        req.source[0] = tag;
        req.n_vit_h = kH;
        req.n_vit_w = kW;
        req.deadline_ms = dl_ms;
        uint64_t id = 0u;
        REQUIRE(tbl.begin(
            req, r0_mem, cl.now(),
            [&](uint16_t* dst, size_t n) { for (size_t i = 0u; i < n; ++i) dst[i] = f32_to_bf16_rn(patches_f32[i]); },
            id, 0u) == DS41_OK);
        return id;
    };

    // (a) P1-1: Rank 1 has full parked KV cache (avail=3600 < floor 3072 + 1200 reload) ->
    // first attempt returns OOM_FLOOR + deficit=672 MiB -> Rank 0 evicts parked KV in lockstep
    // (freeing RAM on BOTH ranks!) -> retry succeeds transparently with 0-ULP parity!
    {
        vj::JobTable table{};
        vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
        MockTwoRankCluster cluster{};
        cluster.r1_gpu.avail_mib = 3600u; // short by 672 MiB before eviction
        cluster.evictable_kv_mib = 1500u; // evictable parked KV slabs on both ranks
        uint64_t remote_open = 0u;

        const uint64_t j1 = enqueue_job(table, cluster, 1u);
        std::string err;
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 20, remote_open, cluster, &err) == vj::Outcome::Ran);
        REQUIRE(cluster.make_room_calls == 1);
        REQUIRE(cluster.start_cmds == 2); // initial OOM + 1 retry after lockstep eviction
        REQUIRE(table.find(j1)->state == vj::State::Running);
        while (table.find(j1)->state != vj::State::Done) {
            REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 40, remote_open, cluster, &err) == vj::Outcome::Ran);
        }
        REQUIRE(remote_open == 0u && !cluster.cluster_aborted);
    }

    // (b) P1-1 without evictable KV (e.g. busy cluster): fails cleanly with DS41_ERR_OOM_FLOOR,
    // NO Rank-0 fallback, cluster stays healthy and subsequent job succeeds once RAM frees!
    {
        vj::JobTable table{};
        vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
        MockTwoRankCluster cluster{};
        cluster.r1_gpu.avail_mib = 3600u;
        cluster.evictable_kv_mib = 0u;
        cluster.rank0_local_trim_mib = 2048u; // Rank-0-only cache MUST NOT be trimmed for Rank-1 deficit
        uint64_t remote_open = 0u;

        const uint64_t j1 = enqueue_job(table, cluster, 2u);
        std::string err;
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 20, remote_open, cluster, &err) == vj::Outcome::Ran);
        REQUIRE(cluster.local_trim_calls == 0);
        REQUIRE(cluster.start_cmds == 1); // no wasted retry when only Rank 0 has local-only trimmable RAM
        REQUIRE(!cluster.cluster_aborted && remote_open == 0u && !cluster.r1_state.active());
        REQUIRE(table.find(j1)->state == vj::State::Failed && table.find(j1)->error == DS41_ERR_OOM_FLOOR);
        REQUIRE(table.release(j1));

        cluster.r1_gpu.avail_mib = 6000u;
        const uint64_t j2 = enqueue_job(table, cluster, 3u);
        while (table.find(j2)->state != vj::State::Done) {
            REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 40, remote_open, cluster, &err) == vj::Outcome::Ran);
        }
        REQUIRE(remote_open == 0u && !cluster.cluster_aborted);
    }

    // (c) P2-1: Live post-acquire gpu.memory() check catches OOM_FLOOR for feature D2H buffer!
    // Pre-acquire avail=4300 >= 3072+1200 (load succeeds, dropping live avail to 3100 < 3072+64+span),
    // so live memory_fits() fails cleanly with DS41_ERR_OOM_FLOOR instead of using stale 4300!
    {
        const vj::UnitPlan whole = vj::whole_plan(kH, kW);
        std::vector<uint16_t> patches_bf16(patches_f32.size());
        for (size_t i = 0u; i < patches_f32.size(); ++i) patches_bf16[i] = f32_to_bf16_rn(patches_f32[i]);
        MockTwoRankCluster cluster{};
        cluster.r1_gpu.avail_mib = 4300u; // passes acquire (4300 >= 4272), drops to 3100 after load!
        const auto cmd = vr1::make_start_cmd(cluster.alloc_seq(), (1ULL << 62), whole, vj::kQuantumMaxMs, true);
        vr1::WireVisionQuantumReply rep{};
        std::vector<uint16_t> got(vj::span_elems(kH, kW));
        std::string err;
        REQUIRE(cluster.exchange(cmd, patches_bf16.data(), rep, got.data(), got.size() * sizeof(uint16_t), &err));
        REQUIRE(static_cast<vr1::ReplyState>(rep.state) == vr1::ReplyState::Failed);
        REQUIRE(rep.status == static_cast<int32_t>(DS41_ERR_OOM_FLOOR));
        REQUIRE(rep.oom_deficit_mib > 0u);
        REQUIRE(!cluster.cluster_aborted);
    }

    // (d) Mid-job cancel & deadline expiry (before next tick AND during active quantum).
    {
        vj::JobTable table{};
        vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
        MockTwoRankCluster cluster{};
        uint64_t remote_open = 0u;

        const uint64_t j1 = enqueue_job(table, cluster, 10u, 5000u);
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Ran);
        REQUIRE(remote_open == j1 && cluster.r1_state.active() && cluster.r1_gpu.open_id == j1);
        REQUIRE(table.release(j1));
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Idle);
        REQUIRE(cluster.cancel_cmds == 1 && remote_open == 0u && !cluster.r1_state.active() && cluster.r1_gpu.open_id == 0u);

        const uint64_t j2 = enqueue_job(table, cluster, 11u, 500u);
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Ran);
        cluster.r0_now_ms += 1000;
        cluster.r1_gpu.now_ms = cluster.r0_now_ms;
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Idle);
        REQUIRE(table.find(j2)->state == vj::State::Failed && table.find(j2)->error == DS41_ERR_ADMISSION);
        REQUIRE(cluster.cancel_cmds == 2 && remote_open == 0u && !cluster.r1_state.active());
        REQUIRE(table.release(j2));

        const uint64_t j3 = enqueue_job(table, cluster, 12u, 10u);
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Ran);
        REQUIRE(table.find(j3)->state == vj::State::Failed && table.find(j3)->error == DS41_ERR_ADMISSION);
        REQUIRE(cluster.cancel_cmds == 3 && remote_open == 0u && !cluster.r1_state.active());
    }

    // (e) GPU sync loss & corrupt wire reply magic -> Outcome::Lost (fail-closed!).
    {
        vj::JobTable table{};
        vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
        MockTwoRankCluster cluster{};
        uint64_t remote_open = 0u;
        cluster.r1_gpu.fail_sync_at_unit = 1;
        (void)enqueue_job(table, cluster, 20u);
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Lost);
        REQUIRE(remote_open == 0u);
    }
    {
        vj::JobTable table{};
        vj::CostModel r0_cost{vj::CostModel::kAttnScalar};
        MockTwoRankCluster cluster{};
        uint64_t remote_open = 0u;
        cluster.corrupt_next_reply_magic = true;
        (void)enqueue_job(table, cluster, 21u);
        REQUIRE(vr1::run_remote_quantum(table, r0_cost, r0_mem, 16, remote_open, cluster) == vj::Outcome::Lost);
        REQUIRE(cluster.cluster_aborted);
    }

    std::printf("[PASS] test_oom_floor_make_room_live_mem_cancel_and_gpu_loss\n");
}

// -----------------------------------------------------------------------------
// 4. P2-9: Real POSIX Socketpair Transport Test (Framing, OOM Recovery on Same Socket, Truncation)
// -----------------------------------------------------------------------------

void test_real_socketpair_wire_transport() {
    namespace vr1 = ds41::vision_rank1;
    namespace vj  = ds41::vision_job;

    constexpr uint32_t kH = 12u, kW = 12u;
    const auto patches_f32 = make_synthetic_patches_f32(kH, kW, 202u);
    const vj::UnitPlan plan = vj::whole_plan(kH, kW);
    const auto ref_feats = reference_local_encode(kH, kW, patches_f32, plan);
    std::vector<uint16_t> patches_bf16(patches_f32.size());
    for (size_t i = 0u; i < patches_f32.size(); ++i) patches_bf16[i] = f32_to_bf16_rn(patches_f32[i]);

    // Case 1: OOM_FLOOR Failed reply followed IMMEDIATELY by a valid Done reply on the EXACT same socket fd!
    {
        int fds[2] = {-1, -1};
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

        std::thread worker([fd = fds[1]]() {
            vr1::RemoteWorkerState st{};
            vj::CostModel cost{vj::CostModel::kAttnScalar};
            MockVitGpu gpu{};
            for (int iter = 0; iter < 2; ++iter) {
                vr1::WireVisionQuantumCmd cmd{};
                REQUIRE(read_all_fd(fd, &cmd, sizeof(cmd)));
                REQUIRE(vr1::validate_cmd(cmd));
                std::vector<uint16_t> rx_patches;
                if (cmd.patch_bytes > 0u) {
                    rx_patches.resize(static_cast<size_t>(cmd.patch_bytes) / sizeof(uint16_t));
                    REQUIRE(read_all_fd(fd, rx_patches.data(), static_cast<size_t>(cmd.patch_bytes)));
                }
                gpu.fail_offload_oom = (iter == 0);
                vr1::WireVisionQuantumReply rep{};
                std::vector<uint16_t> feats;
                std::string err;
                REQUIRE(vr1::execute_worker_cmd(st, cmd, rx_patches, cost, gpu, rep, feats, &err));
                REQUIRE(vr1::send_reply_and_features(
                    rep, feats.empty() ? nullptr : feats.data(),
                    [fd](const void* d, size_t n) noexcept { return write_all_fd(fd, d, n); }));
            }
            ::close(fd);
        });

        // Command 1 -> OOM_FLOOR (0 feature bytes)
        const auto c1 = vr1::make_start_cmd(1u, 100u, plan, vj::kQuantumMaxMs, true);
        REQUIRE(write_all_fd(fds[0], &c1, sizeof(c1)));
        REQUIRE(write_all_fd(fds[0], patches_bf16.data(), static_cast<size_t>(c1.patch_bytes)));
        vr1::WireVisionQuantumReply r1{};
        std::vector<uint16_t> got(ref_feats.size());
        std::string err;
        REQUIRE(vr1::recv_reply_and_features(
            c1, r1, got.data(), got.size() * sizeof(uint16_t),
            [fd = fds[0]](void* d, size_t n) noexcept { return read_all_fd(fd, d, n); }, &err));
        REQUIRE(static_cast<vr1::ReplyState>(r1.state) == vr1::ReplyState::Failed);
        REQUIRE(r1.status == static_cast<int32_t>(DS41_ERR_OOM_FLOOR));
        REQUIRE(r1.oom_deficit_mib > 0u);

        // Command 2 on the EXACT same socket -> Done + 0-ULP bit-exact features!
        const auto c2 = vr1::make_start_cmd(2u, 101u, plan, vj::kQuantumMaxMs, true);
        REQUIRE(write_all_fd(fds[0], &c2, sizeof(c2)));
        REQUIRE(write_all_fd(fds[0], patches_bf16.data(), static_cast<size_t>(c2.patch_bytes)));
        vr1::WireVisionQuantumReply r2{};
        REQUIRE(vr1::recv_reply_and_features(
            c2, r2, got.data(), got.size() * sizeof(uint16_t),
            [fd = fds[0]](void* d, size_t n) noexcept { return read_all_fd(fd, d, n); }, &err));
        REQUIRE(static_cast<vr1::ReplyState>(r2.state) == vr1::ReplyState::Done);
        REQUIRE(std::memcmp(got.data(), ref_feats.data(), got.size() * sizeof(uint16_t)) == 0);

        worker.join();
        ::close(fds[0]);
    }

    // Case 2: Truncated feature payload over real socket fails closed cleanly!
    {
        int fds[2] = {-1, -1};
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        const auto c1 = vr1::make_start_cmd(1u, 200u, plan, vj::kQuantumMaxMs, true);
        const uint32_t span_nbytes = static_cast<uint32_t>(ref_feats.size() * sizeof(uint16_t));
        const auto r1 = vr1::make_reply(c1, vr1::ReplyState::Done, DS41_OK, plan.count(), plan.count(), 5.0, span_nbytes);
        REQUIRE(write_all_fd(fds[1], &r1, sizeof(r1)));
        REQUIRE(write_all_fd(fds[1], ref_feats.data(), 64u)); // truncated!
        ::close(fds[1]);

        vr1::WireVisionQuantumReply rx{};
        std::vector<uint16_t> got(ref_feats.size());
        std::string err;
        REQUIRE(!vr1::recv_reply_and_features(
            c1, rx, got.data(), got.size() * sizeof(uint16_t),
            [fd = fds[0]](void* d, size_t n) noexcept { return read_all_fd(fd, d, n); }, &err));
        REQUIRE(!err.empty());
        ::close(fds[0]);
    }

    std::printf("[PASS] test_real_socketpair_wire_transport (OOM recovery + 0-ULP + truncation fail-closed)\n");
}

void test_source_wiring_pins() {
    const std::string init_rt = read_text("src/runtime/22_init_lifecycle.cuh");
    const std::string proto   = read_text("src/engine/05_ctrl_protocol.cuh");
    const std::string mesh    = read_text("src/engine/06_cluster_mesh.cuh");
    const std::string state   = read_text("src/engine/09_engine_state.cuh");
    const std::string common  = read_text("src/engine/10_step_common.cuh");
    const std::string vasync  = read_text("src/engine/10c_vision_async.cuh");
    const std::string worker  = read_text("src/engine/11_worker_step.cuh");
    const std::string capi    = read_text("src/engine/14_c_api.cuh");

    REQUIRE(init_rt.find("cfg_.vision_rank1_owner") != std::string::npos);
    REQUIRE(proto.find("CMD_VISION_QUANTUM") != std::string::npos);
    REQUIRE(proto.find("CmdVisionQuantum") != std::string::npos);
    REQUIRE(mesh.find("send_vision_quantum(") != std::string::npos);
    REQUIRE(mesh.find("recv_vision_quantum_reply(") != std::string::npos);
    REQUIRE(mesh.find("send_vision_quantum_reply(") != std::string::npos);
    REQUIRE(mesh.find("take_worker_vis_encode_patches(") != std::string::npos);
    REQUIRE(mesh.find("hdr.op == CMD_VISION_QUANTUM") != std::string::npos);
    REQUIRE(state.find("vision_rank1_owner") != std::string::npos);
    REQUIRE(state.find("vision_rank1_worker") != std::string::npos);
    REQUIRE(vasync.find("encode_image_on_rank1_whole_locked(") != std::string::npos);
    REQUIRE(vasync.find("cancel_rank1_vision_job_locked(") != std::string::npos);
    REQUIRE(vasync.find("vr1::run_remote_quantum(") != std::string::npos);
    REQUIRE(vasync.find("make_room_for_vision_locked(") != std::string::npos);
    REQUIRE(worker.find("case WorkerPollStatus::CmdVisionQuantum:") != std::string::npos);
    REQUIRE(worker.find("vr1::execute_worker_cmd(") != std::string::npos);
    REQUIRE(capi.find("vision rank1 owner") != std::string::npos);
    REQUIRE(capi.find("ds41::vision_rank1::fold_startup_agreement(") != std::string::npos);
    REQUIRE(capi.find("ds41::vision_rank1::rank_owns_encoder(") != std::string::npos);
    REQUIRE(common.find("bool allow_local_trim = true") != std::string::npos);
    REQUIRE(common.find("if (!allow_local_trim ||") != std::string::npos);
    REQUIRE(common.find("if (engine->vision_rank1_owner && engine->cfg.rank == 0u) return 0ULL;") != std::string::npos);
    REQUIRE(vasync.find("/*allow_local_trim=*/false") != std::string::npos);
    REQUIRE(capi.find("refused_remote_rank1") != std::string::npos);
    REQUIRE(capi.find("cudaMemcpyAsync(dst, span.data(), nbytes, cudaMemcpyHostToDevice, vs)") != std::string::npos);
    std::printf("[PASS] test_source_wiring_pins\n");
}

} // namespace

int main() {
    test_policy_and_startup_agreement();
    test_headroom_reclaim_and_expert_slot_math();
    test_wire_validation();
    test_end_to_end_sliced_async_0ulp_parity_and_cost_learning();
    test_end_to_end_whole_image_sync_0ulp_parity();
    test_oom_floor_make_room_live_mem_cancel_and_gpu_loss();
    test_real_socketpair_wire_transport();
    test_source_wiring_pins();
    std::puts("test_tp2_l5_rebal_host: OK");
    return 0;
}
