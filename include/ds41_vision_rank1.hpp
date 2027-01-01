#pragma once
// ============================================================================
// include/ds41_vision_rank1.hpp: W2-1 Phase 2 (L5-Rebal) Rank-1 Primary Vision
// Owner for 2-node TP2 deployments with lazy Vision offload (DS41_VISION=1).
//
// Zero-CUDA header (host-testable on macOS and Linux).
//
// On TP2 (world_size == 2), Rank 0 retains ~0.9 GiB more host buffers than
// Rank 1 across concurrent long prompts. Moving lazy Vision execution
// (`vision_offload_lazy = 1`, ~1.1-1.2 GiB transient weights + workspace)
// exclusively to Rank 1 rebalances peak RAM across both ranks so TP2 safely
// drops `kTwoNodeAutoHeadroomMiB` from 9,728 -> 8,704 MiB (+1,024 MiB/rank =
// +118 permanent local experts/rank) with DS41_VISION=1 enabled.
//
// Protocol invariants:
//   - Activates ONLY on world_size == 2 with DS41_VISION=1 and lazy replicated
//     pack offload (W=1, W=3, W=4 and non-lazy/external packs are untouched).
//   - Rank 0 NEVER loads Vision weights or falls back to local encoding: if
//     Rank 1 fails reload/allocation with DS41_ERR_OOM_FLOOR, both ranks keep
//     the cluster healthy and fail only the image request (HTTP 503).
//   - CMD_VISION_QUANTUM is dispatched strictly at step boundaries over the
//     ordered TCP control channel; Rank 0 awaits the tagged reply (and feature
//     span on Done) before sending any subsequent CMD_FORWARD / CMD_DRAFT_*.
//   - 0-ULP bit-exact: Rank 1 executes the exact same UnitPlan on the exact
//     same BF16 patches (`f32_to_bf16_rn`) and returns raw BF16 embeddings.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_job.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

namespace ds41::vision_rank1 {

inline constexpr uint32_t kSupportedWorldSize = 2u;
inline constexpr uint32_t kOwnerRank          = 1u;

inline constexpr uint32_t kCmdMagic   = 0x56514331u; // "VQC1"
inline constexpr uint32_t kReplyMagic = 0x56515231u; // "VQR1"

enum class Op : uint32_t {
    StartAndRun = 1u, // header + patch_bytes -> run 1 quantum (or whole image if kFlagWholeImage)
    Resume      = 2u, // header only -> continue already-open job on Rank 1
    Cancel      = 3u, // header only -> drop open job state on Rank 1
};

enum class ReplyState : uint32_t {
    Running   = 1u, // quantum completed; more units remain; feature_bytes == 0
    Done      = 2u, // all units completed; feature_bytes == span_bytes(h,w) follow reply
    Failed    = 3u, // per-job failure (e.g. DS41_ERR_OOM_FLOOR); cluster remains healthy
    Cancelled = 4u, // ack to Op::Cancel; feature_bytes == 0
    Lost      = 5u, // GPU wait failed on Rank 1; fatal cluster quarantine required
};

inline constexpr uint32_t kFlagNone       = 0u;
inline constexpr uint32_t kFlagWholeImage = 1u; // synchronous whole-image encode (DS41_VISION_ASYNC=0)
inline constexpr uint32_t kFlagValidMask  = kFlagWholeImage;

// ---- Policy & Startup Agreement ----------------------------------------------------------------------------

inline constexpr bool rank_eligible(
    uint32_t world_size,
    uint32_t rank,
    bool vision_enabled,
    bool vision_tp_enabled,
    bool vis_sec_skipped,
    bool pack_is_replicated,
    bool has_external_pack,
    bool lazy_policy,
    bool worker_offload_mgr_ready
) noexcept {
    if (world_size != kSupportedWorldSize || rank >= world_size) return false;
    if (!vision_enabled || vision_tp_enabled || !vis_sec_skipped ||
        !pack_is_replicated || has_external_pack || !lazy_policy) {
        return false;
    }
    if (rank == kOwnerRank && !worker_offload_mgr_ready) return false;
    return true;
}

inline constexpr bool effective(uint32_t world_size, bool agreed_enabled) noexcept {
    return world_size == kSupportedWorldSize && agreed_enabled;
}

inline constexpr bool rank_owns_encoder(bool rank1_owner_active, uint32_t rank) noexcept {
    return rank1_owner_active ? (rank == kOwnerRank) : (rank == 0u);
}

inline uint64_t fold_startup_agreement(uint64_t digest, bool active) noexcept {
    if (!active) return digest;
    for (const uint8_t b : {uint8_t('V'), uint8_t('R'), uint8_t('1'), uint8_t('1')}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

// ---- Wire Messages -----------------------------------------------------------------------------------------

struct WireVisionQuantumCmd {
    uint32_t magic;       // kCmdMagic
    uint32_t op;          // Op
    uint32_t seq;         // monotonic nonzero command sequence
    uint32_t flags;       // kFlag*
    uint64_t job_id;      // nonzero for StartAndRun / Resume; 0 or job_id for Cancel
    uint32_t n_vit_h;     // valid VisionGrid1214 for StartAndRun / Resume
    uint32_t n_vit_w;
    uint32_t attn_rows;   // UnitPlan::attn_rows for StartAndRun / Resume
    uint32_t next_unit;   // 0 for StartAndRun; < plan.count() for Resume
    uint32_t quantum_ms;  // [kQuantumMinMs, kQuantumMaxMs] for StartAndRun / Resume
    uint32_t patch_bytes; // patch_elems(h,w)*2 for StartAndRun; 0 otherwise
};
static_assert(sizeof(WireVisionQuantumCmd) == 48u && std::is_trivially_copyable<WireVisionQuantumCmd>::value);

struct WireVisionQuantumReply {
    uint32_t magic;           // kReplyMagic
    uint32_t rank;            // must be kOwnerRank (1)
    uint32_t seq;             // echoes cmd.seq
    uint32_t state;           // ReplyState
    uint64_t job_id;          // echoes cmd.job_id
    int32_t  status;          // ds41_status_t
    uint32_t units_done;      // updated next_unit cursor
    uint32_t units_total;     // plan.count() (0 for Cancelled)
    uint32_t gpu_ms_x1000;    // quantum GPU time in microseconds
    uint32_t feature_bytes;   // span_bytes(h,w) iff state == Done, else 0
    uint32_t attn_ns_x1000;   // Rank 1 calibrated CostModel::attn_ns_per_pair() * 1000 (0 if unset)
    uint32_t oom_deficit_mib; // MiB Rank 1 needs freed on Failed+DS41_ERR_OOM_FLOOR (else 0)
};
static_assert(sizeof(WireVisionQuantumReply) == 56u && std::is_trivially_copyable<WireVisionQuantumReply>::value);

inline WireVisionQuantumCmd make_start_cmd(
    uint32_t seq,
    uint64_t job_id,
    const vision_job::UnitPlan& plan,
    int quantum_ms,
    bool whole_image = false
) noexcept {
    WireVisionQuantumCmd c{};
    c.magic       = kCmdMagic;
    c.op          = static_cast<uint32_t>(Op::StartAndRun);
    c.seq         = seq;
    c.flags       = whole_image ? kFlagWholeImage : kFlagNone;
    c.job_id      = job_id;
    c.n_vit_h     = plan.n_vit_h;
    c.n_vit_w     = plan.n_vit_w;
    c.attn_rows   = plan.attn_rows;
    c.next_unit   = 0u;
    c.quantum_ms  = static_cast<uint32_t>(std::clamp(quantum_ms, vision_job::kQuantumMinMs, vision_job::kQuantumMaxMs));
    c.patch_bytes = static_cast<uint32_t>(vision_dp::patch_elems(plan.n_vit_h, plan.n_vit_w) * sizeof(uint16_t));
    return c;
}

inline WireVisionQuantumCmd make_resume_cmd(
    uint32_t seq,
    uint64_t job_id,
    const vision_job::UnitPlan& plan,
    uint32_t next_unit,
    int quantum_ms
) noexcept {
    WireVisionQuantumCmd c{};
    c.magic       = kCmdMagic;
    c.op          = static_cast<uint32_t>(Op::Resume);
    c.seq         = seq;
    c.flags       = kFlagNone;
    c.job_id      = job_id;
    c.n_vit_h     = plan.n_vit_h;
    c.n_vit_w     = plan.n_vit_w;
    c.attn_rows   = plan.attn_rows;
    c.next_unit   = next_unit;
    c.quantum_ms  = static_cast<uint32_t>(std::clamp(quantum_ms, vision_job::kQuantumMinMs, vision_job::kQuantumMaxMs));
    c.patch_bytes = 0u;
    return c;
}

inline WireVisionQuantumCmd make_cancel_cmd(uint32_t seq, uint64_t job_id) noexcept {
    WireVisionQuantumCmd c{};
    c.magic  = kCmdMagic;
    c.op     = static_cast<uint32_t>(Op::Cancel);
    c.seq    = seq;
    c.flags  = kFlagNone;
    c.job_id = job_id;
    return c;
}

inline uint32_t encode_gpu_ms_x1000(double gpu_ms) noexcept {
    if (!(gpu_ms > 0.0) || !std::isfinite(gpu_ms)) return 0u;
    const double us = gpu_ms * 1000.0;
    if (us >= static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(us + 0.5);
}

inline uint32_t encode_attn_ns_x1000(double attn_ns) noexcept {
    if (!(attn_ns > 0.0) || !std::isfinite(attn_ns)) return 0u;
    const double scaled = attn_ns * 1000.0;
    if (scaled >= static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(scaled + 0.5);
}

inline WireVisionQuantumReply make_reply(
    const WireVisionQuantumCmd& cmd,
    ReplyState state,
    ds41_status_t status,
    uint32_t units_done,
    uint32_t units_total,
    double gpu_ms,
    uint32_t feature_bytes = 0u,
    double attn_ns_per_pair = 0.0,
    uint32_t oom_deficit_mib = 0u
) noexcept {
    WireVisionQuantumReply r{};
    r.magic           = kReplyMagic;
    r.rank            = kOwnerRank;
    r.seq             = cmd.seq;
    r.state           = static_cast<uint32_t>(state);
    r.job_id          = cmd.job_id;
    r.status          = static_cast<int32_t>(status);
    r.units_done      = units_done;
    r.units_total     = units_total;
    r.gpu_ms_x1000    = encode_gpu_ms_x1000(gpu_ms);
    r.feature_bytes   = feature_bytes;
    r.attn_ns_x1000   = encode_attn_ns_x1000(attn_ns_per_pair);
    r.oom_deficit_mib = (state == ReplyState::Failed && status == DS41_ERR_OOM_FLOOR) ? oom_deficit_mib : 0u;
    return r;
}

inline bool validate_cmd(const WireVisionQuantumCmd& cmd, std::string* err_out = nullptr) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (cmd.magic != kCmdMagic) return fail("bad CMD_VISION_QUANTUM magic");
    if (cmd.seq == 0u) return fail("zero CMD_VISION_QUANTUM seq");
    if ((cmd.flags & ~kFlagValidMask) != 0u) return fail("unknown CMD_VISION_QUANTUM flags");

    const auto op = static_cast<Op>(cmd.op);
    if (op == Op::Cancel) {
        if (cmd.flags != kFlagNone) return fail("Cancel cmd must have zero flags");
        if (cmd.patch_bytes != 0u) return fail("Cancel cmd must have zero patch_bytes");
        return true;
    }
    if (op != Op::StartAndRun && op != Op::Resume) return fail("unknown CMD_VISION_QUANTUM op");
    if (cmd.job_id == 0u) return fail("zero job_id in CMD_VISION_QUANTUM");
    if (cmd.quantum_ms < static_cast<uint32_t>(vision_job::kQuantumMinMs) ||
        cmd.quantum_ms > static_cast<uint32_t>(vision_job::kQuantumMaxMs)) {
        return fail("CMD_VISION_QUANTUM quantum_ms out of range");
    }
    const vision_job::UnitPlan plan{cmd.n_vit_h, cmd.n_vit_w, cmd.attn_rows};
    if (!plan.valid()) return fail("invalid UnitPlan in CMD_VISION_QUANTUM");
    const size_t expected_patch_bytes = vision_dp::patch_elems(cmd.n_vit_h, cmd.n_vit_w) * sizeof(uint16_t);
    if (op == Op::StartAndRun) {
        if (cmd.next_unit != 0u) return fail("StartAndRun must have next_unit == 0");
        if (static_cast<size_t>(cmd.patch_bytes) != expected_patch_bytes) {
            return fail("StartAndRun patch_bytes mismatch");
        }
    } else {
        if ((cmd.flags & kFlagWholeImage) != 0u) return fail("Resume cannot set kFlagWholeImage");
        if (cmd.patch_bytes != 0u) return fail("Resume must have zero patch_bytes");
        if (cmd.next_unit == 0u || cmd.next_unit >= plan.count()) {
            return fail("Resume next_unit out of range");
        }
    }
    return true;
}

inline bool validate_reply(
    const WireVisionQuantumReply& reply,
    const WireVisionQuantumCmd& expected_cmd,
    std::string* err_out = nullptr
) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (reply.magic != kReplyMagic) return fail("bad CMD_VISION_QUANTUM reply magic");
    if (reply.rank != kOwnerRank) return fail("CMD_VISION_QUANTUM reply from unexpected rank");
    if (reply.seq != expected_cmd.seq) return fail("CMD_VISION_QUANTUM reply seq mismatch");
    if (reply.job_id != expected_cmd.job_id) return fail("CMD_VISION_QUANTUM reply job_id mismatch");

    const auto op    = static_cast<Op>(expected_cmd.op);
    const auto state = static_cast<ReplyState>(reply.state);
    if (reply.oom_deficit_mib != 0u &&
        !(state == ReplyState::Failed && reply.status == static_cast<int32_t>(DS41_ERR_OOM_FLOOR))) {
        return fail("oom_deficit_mib only valid on Failed + DS41_ERR_OOM_FLOOR");
    }
    if (op == Op::Cancel) {
        if (state != ReplyState::Cancelled && state != ReplyState::Lost) {
            return fail("unexpected reply state for Cancel");
        }
        if (reply.feature_bytes != 0u) return fail("Cancel reply must have zero feature_bytes");
        if (state == ReplyState::Cancelled && reply.status != static_cast<int32_t>(DS41_OK)) {
            return fail("Cancelled reply must have DS41_OK");
        }
        if (state == ReplyState::Lost && reply.status == static_cast<int32_t>(DS41_OK)) {
            return fail("Lost reply must have error status");
        }
        return true;
    }

    const vision_job::UnitPlan plan{expected_cmd.n_vit_h, expected_cmd.n_vit_w, expected_cmd.attn_rows};
    const uint32_t total = plan.count();
    const size_t expected_span = vision_dp::span_bytes(expected_cmd.n_vit_h, expected_cmd.n_vit_w);

    switch (state) {
        case ReplyState::Running:
            if ((expected_cmd.flags & kFlagWholeImage) != 0u) return fail("whole-image cmd cannot return Running");
            if (reply.status != static_cast<int32_t>(DS41_OK)) return fail("Running reply must have DS41_OK");
            if (reply.units_total != total) return fail("Running units_total mismatch");
            if (reply.units_done <= expected_cmd.next_unit || reply.units_done >= total) {
                return fail("Running units_done out of range");
            }
            if (reply.feature_bytes != 0u) return fail("Running reply must have zero feature_bytes");
            return true;
        case ReplyState::Done:
            if (reply.status != static_cast<int32_t>(DS41_OK)) return fail("Done reply must have DS41_OK");
            if (reply.units_total != total || reply.units_done != total) return fail("Done units mismatch");
            if (static_cast<size_t>(reply.feature_bytes) != expected_span) return fail("Done feature_bytes mismatch");
            return true;
        case ReplyState::Failed:
        case ReplyState::Lost:
            if (reply.status == static_cast<int32_t>(DS41_OK)) return fail("Failed/Lost reply must have error status");
            if (reply.feature_bytes != 0u) return fail("Failed/Lost reply must have zero feature_bytes");
            return true;
        case ReplyState::Cancelled:
            return fail("unexpected Cancelled reply for encode cmd");
    }
    return fail("unknown CMD_VISION_QUANTUM reply state");
}

// ---- Wire Helpers ------------------------------------------------------------------------------------------

template <typename SendFn>
bool send_reply_and_features(
    const WireVisionQuantumReply& reply,
    const void* features_bf16,
    SendFn&& send
) noexcept {
    if (!send(&reply, sizeof(reply))) return false;
    if (reply.feature_bytes == 0u) return true;
    return features_bf16 != nullptr && send(features_bf16, static_cast<size_t>(reply.feature_bytes));
}

template <typename RecvFn>
bool recv_reply_and_features(
    const WireVisionQuantumCmd& expected_cmd,
    WireVisionQuantumReply& out_reply,
    void* out_features_bf16,
    size_t out_features_bytes,
    RecvFn&& recv,
    std::string* err_out = nullptr
) {
    out_reply = WireVisionQuantumReply{};
    if (!recv(&out_reply, sizeof(out_reply))) {
        if (err_out) *err_out = "rank 1: no vision quantum reply (timeout or disconnect)";
        return false;
    }
    if (!validate_reply(out_reply, expected_cmd, err_out)) return false;
    if (out_reply.feature_bytes == 0u) return true;
    if (!out_features_bf16 || out_features_bytes < static_cast<size_t>(out_reply.feature_bytes)) {
        if (err_out) *err_out = "rank 0: output feature buffer too small";
        return false;
    }
    if (!recv(out_features_bf16, static_cast<size_t>(out_reply.feature_bytes))) {
        if (err_out) *err_out = "rank 1: incomplete vision feature payload";
        return false;
    }
    return true;
}

// ---- Rank-1 Worker State Machine ---------------------------------------------------------------------------

struct RemoteWorkerState {
    uint64_t job_id = 0u;
    vision_job::UnitPlan plan{};
    uint32_t next_unit = 0u;
    std::vector<uint16_t> patches_bf16;

    void clear() noexcept {
        job_id = 0u;
        plan = vision_job::UnitPlan{};
        next_unit = 0u;
        std::vector<uint16_t>().swap(patches_bf16);
    }
    bool active() const noexcept { return job_id != 0u && plan.valid(); }
};

// Computes conservative MiB deficit when a live MemoryView falls short of floor + need_mib.
inline uint32_t compute_oom_deficit_mib(const vision_job::MemoryView& mem, size_t need_mib) noexcept {
    constexpr uint32_t kDefaultDeficitMiB = 1280u;
    if (!mem.known) return std::max<uint32_t>(static_cast<uint32_t>(need_mib), kDefaultDeficitMiB);
    const uint64_t target = mem.floor_mib + static_cast<uint64_t>(need_mib);
    if (mem.avail_mib >= target) return std::max<uint32_t>(static_cast<uint32_t>(need_mib), 64u);
    const uint64_t diff = target - mem.avail_mib;
    return static_cast<uint32_t>(std::min<uint64_t>(diff, std::numeric_limits<uint32_t>::max()));
}

// Executes one validated CMD_VISION_QUANTUM on Rank 1 against a backend:
//
//   bool join()                                                   waits for early work on Rank 1
//   MemoryView memory()                                           reads LIVE Rank-1 MemAvailable/floor
//   bool acquire_offload(uint32_t h, uint32_t w, ds41_status_t*, uint32_t* deficit_mib, std::string*)
//   bool open(uint64_t job_id, UnitPlan, ds41_status_t*, uint32_t* deficit_mib, std::string*)
//   bool run(const Ticket&, const uint16_t* patches_bf16, std::string*)
//   bool copy_rows(uint64_t job_id, uint16_t* out_rows, std::string*)
//   bool sync()                                                   syncs GPU stream
//   void close()                                                  drops open unit state
//   Clock::time_point now()
//
// Takes `incoming_patches` by mutable reference so sliced jobs move the buffer directly into
// `st.patches_bf16` with zero copy and zero peak-RAM duplication.
// Returns true if the cluster stays healthy (including clean per-job Failed / DS41_ERR_OOM_FLOOR replies),
// or false ONLY if the GPU wait failed (`out_reply.state == ReplyState::Lost`, requiring cluster quarantine).
template <typename Backend>
bool execute_worker_cmd(
    RemoteWorkerState& st,
    const WireVisionQuantumCmd& cmd,
    std::vector<uint16_t>& incoming_patches,
    vision_job::CostModel& cost,
    Backend& gpu,
    WireVisionQuantumReply& out_reply,
    std::vector<uint16_t>& out_features,
    std::string* err_out = nullptr
) {
    out_features.clear();
    const auto op = static_cast<Op>(cmd.op);
    if (op == Op::Cancel) {
        if (cmd.job_id == 0u || st.job_id == cmd.job_id) {
            gpu.close();
            st.clear();
        }
        out_reply = make_reply(cmd, ReplyState::Cancelled, DS41_OK, 0u, 0u, 0.0, 0u);
        return true;
    }

    const vision_job::UnitPlan plan{cmd.n_vit_h, cmd.n_vit_w, cmd.attn_rows};
    const uint32_t total_units = plan.count();
    const bool whole = (cmd.flags & kFlagWholeImage) != 0u;

    const auto fail_lost = [&](const char* why) {
        if (err_out && err_out->empty()) *err_out = why;
        out_features.clear();
        out_reply = make_reply(cmd, ReplyState::Lost, DS41_ERR_INTERNAL, st.next_unit, total_units, 0.0, 0u);
        return false;
    };
    const auto fail_job = [&](ds41_status_t status, const char* fallback_why, bool need_sync, uint32_t deficit_mib = 0u) {
        if (need_sync && !gpu.sync()) return fail_lost("vision rank1 GPU sync failed after error");
        gpu.close();
        st.clear();
        out_features.clear();
        if (err_out && err_out->empty()) *err_out = fallback_why;
        const auto st_out = (status != DS41_OK) ? status : DS41_ERR_INTERNAL;
        out_reply = make_reply(
            cmd, ReplyState::Failed, st_out, 0u, total_units, 0.0, 0u, 0.0,
            (st_out == DS41_ERR_OOM_FLOOR) ? deficit_mib : 0u);
        return true;
    };

    if (!gpu.join()) return fail_lost("vision rank1 join_early_work failed");

    if (op == Op::StartAndRun) {
        const size_t expected_elems = static_cast<size_t>(cmd.patch_bytes) / sizeof(uint16_t);
        if (incoming_patches.size() != expected_elems || incoming_patches.empty()) {
            return fail_job(DS41_ERR_INVALID_ARG, "StartAndRun missing patch payload", /*need_sync=*/false);
        }
        gpu.close();
        st.clear();
        ds41_status_t ast = DS41_OK;
        uint32_t deficit_mib = 0u;
        if (!gpu.acquire_offload(cmd.n_vit_h, cmd.n_vit_w, &ast, &deficit_mib, err_out)) {
            return fail_job(ast, "rank 1 lazy vision reload failed", /*need_sync=*/true, deficit_mib);
        }
        ds41_status_t ost = DS41_OK;
        uint32_t open_deficit_mib = 0u;
        if (!gpu.open(cmd.job_id, plan, &ost, &open_deficit_mib, err_out)) {
            return fail_job(ost, "rank 1 vision open/begin_units failed", /*need_sync=*/true, open_deficit_mib);
        }
        // Move incoming patches directly (zero copy, zero peak-RAM duplication).
        if (!whole) {
            st.patches_bf16 = std::move(incoming_patches);
        }
        st.job_id = cmd.job_id;
        st.plan = plan;
        st.next_unit = 0u;
    } else {
        // Op::Resume
        if (!st.active() || st.job_id != cmd.job_id ||
            st.plan.n_vit_h != plan.n_vit_h || st.plan.n_vit_w != plan.n_vit_w ||
            st.plan.attn_rows != plan.attn_rows || st.next_unit != cmd.next_unit ||
            st.patches_bf16.empty()) {
            return fail_job(DS41_ERR_INTERNAL, "rank 1 resume state mismatch", /*need_sync=*/false);
        }
        ds41_status_t ast = DS41_OK;
        uint32_t deficit_mib = 0u;
        if (!gpu.acquire_offload(cmd.n_vit_h, cmd.n_vit_w, &ast, &deficit_mib, err_out)) {
            return fail_job(ast, "rank 1 lazy vision pin failed on resume", /*need_sync=*/true, deficit_mib);
        }
    }

    const uint16_t* active_patches = (op == Op::StartAndRun && whole)
        ? incoming_patches.data()
        : st.patches_bf16.data();

    vision_job::Quantum quantum(static_cast<int>(cmd.quantum_ms));
    double quantum_gpu_ms = 0.0;
    while (st.next_unit < total_units) {
        const vision_job::Unit unit = st.plan.at(st.next_unit);
        if (!whole && !quantum.fits(cost.predict_ms(st.plan, unit))) break;
        const auto t0 = gpu.now();
        const vision_job::Ticket ticket{
            st.job_id, st.next_unit, st.plan.n_vit_h, st.plan.n_vit_w, st.plan.attn_rows};
        if (!gpu.run(ticket, active_patches, err_out)) {
            return fail_job(DS41_ERR_INTERNAL, "rank 1 vision run_unit failed", /*need_sync=*/true);
        }
        const bool is_last = (st.next_unit + 1u == total_units);
        if (is_last) {
            // Re-sample live Rank-1 MemAvailable AFTER acquire_offload/open (never stale pre-load snapshot).
            const size_t span_nbytes = vision_dp::span_bytes(st.plan.n_vit_h, st.plan.n_vit_w);
            const vision_job::MemoryView live_mem = gpu.memory();
            if (!vision_job::memory_fits(live_mem, span_nbytes)) {
                const size_t need_mib =
                    static_cast<size_t>(vision_job::kHeadroomMib) + (span_nbytes + 1048575u) / 1048576u;
                return fail_job(DS41_ERR_OOM_FLOOR, "rank 1 OOM floor before feature D2H buffer",
                                /*need_sync=*/true, compute_oom_deficit_mib(live_mem, need_mib));
            }
            try {
                out_features.resize(span_nbytes / sizeof(uint16_t));
            } catch (const std::bad_alloc&) {
                const size_t need_mib =
                    static_cast<size_t>(vision_job::kHeadroomMib) + (span_nbytes + 1048575u) / 1048576u;
                return fail_job(DS41_ERR_OOM_FLOOR, "rank 1 bad_alloc for feature D2H buffer",
                                /*need_sync=*/true, compute_oom_deficit_mib(live_mem, need_mib));
            }
            if (!gpu.copy_rows(st.job_id, out_features.data(), err_out)) {
                return fail_job(DS41_ERR_INTERNAL, "rank 1 vision finish_units failed", /*need_sync=*/true);
            }
        }
        if (!gpu.sync()) return fail_lost("vision rank1 stream synchronization failed");
        ++st.next_unit;
        const auto t1 = gpu.now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        cost.note(st.plan, unit, ms);
        quantum.note(ms);
        quantum_gpu_ms += ms;
    }

    const double cal_attn_ns = cost.attn_ns_per_pair();
    if (st.next_unit == total_units) {
        const uint32_t span_nbytes = static_cast<uint32_t>(out_features.size() * sizeof(uint16_t));
        gpu.close();
        st.clear();
        out_reply = make_reply(
            cmd, ReplyState::Done, DS41_OK, total_units, total_units, quantum_gpu_ms, span_nbytes, cal_attn_ns, 0u);
    } else {
        out_reply = make_reply(
            cmd, ReplyState::Running, DS41_OK, st.next_unit, total_units, quantum_gpu_ms, 0u, cal_attn_ns, 0u);
    }
    return true;
}

// ---- Rank-0 Client Quantum Driver --------------------------------------------------------------------------

// Drives one remote sliced Vision quantum on Rank 0 over `Transport`:
//   uint32_t alloc_seq()
//   Clock::time_point now()
//   bool exchange(const WireVisionQuantumCmd&, const uint16_t* patches,
//                 WireVisionQuantumReply& out_reply, uint16_t* out_rows, size_t out_rows_bytes,
//                 std::string* err)
//   kv_vmm::MakeRoom make_room_for_rank1(uint32_t deficit_mib)  // lockstep KV eviction on idle OOM_FLOOR
//
// Zero Vision weights or CUDA kernels are touched on Rank 0.
template <typename Transport>
vision_job::Outcome run_remote_quantum(
    vision_job::JobTable& table,
    vision_job::CostModel& cost,
    const vision_job::MemoryView& mem,
    int quantum_ms,
    uint64_t& remote_open_job,
    Transport& tx,
    std::string* err_out = nullptr
) {
    namespace vj = ds41::vision_job;
    const auto send_cancel = [&](uint64_t jid) -> bool {
        if (jid == 0u) return true;
        const WireVisionQuantumCmd ccmd = make_cancel_cmd(tx.alloc_seq(), jid);
        WireVisionQuantumReply crep{};
        if (!tx.exchange(ccmd, nullptr, crep, nullptr, 0u, err_out)) {
            remote_open_job = 0u;
            return false;
        }
        remote_open_job = 0u;
        return static_cast<ReplyState>(crep.state) == ReplyState::Cancelled;
    };

    vj::Job* job = table.next(mem, cost, tx.now());
    if (job == nullptr) {
        if (remote_open_job != 0u && !send_cancel(remote_open_job)) {
            return vj::Outcome::Lost;
        }
        return vj::Outcome::Idle;
    }

    if (tx.now() >= job->deadline) {
        if (remote_open_job == job->id && !send_cancel(job->id)) {
            return vj::Outcome::Lost;
        }
        vj::JobTable::fail(*job, DS41_ERR_ADMISSION);
        return vj::Outcome::Ran;
    }

    const bool starting = (job->next_unit == 0u);
    if (!starting && remote_open_job != job->id) {
        if (remote_open_job != 0u && !send_cancel(remote_open_job)) {
            return vj::Outcome::Lost;
        }
        if (err_out) *err_out = "rank 0 remote vision open-job mismatch on resume";
        vj::JobTable::fail(*job, DS41_ERR_INTERNAL);
        return vj::Outcome::Ran;
    }

    const size_t row_bytes = vj::span_elems(job->n_vit_h, job->n_vit_w) * sizeof(uint16_t);
    WireVisionQuantumReply reply{};
    for (int attempt = 0; attempt < 2; ++attempt) {
        const WireVisionQuantumCmd cmd = starting
            ? make_start_cmd(tx.alloc_seq(), job->id, job->plan, quantum_ms, /*whole_image=*/false)
            : make_resume_cmd(tx.alloc_seq(), job->id, job->plan, job->next_unit, quantum_ms);
        if (!tx.exchange(cmd, starting ? job->patches.get() : nullptr, reply, job->rows.get(), row_bytes, err_out)) {
            remote_open_job = 0u;
            return vj::Outcome::Lost;
        }
        const auto rstate = static_cast<ReplyState>(reply.state);
        if (rstate == ReplyState::Lost) {
            remote_open_job = 0u;
            return vj::Outcome::Lost;
        }
        // P1-1: If Rank 1 hit OOM_FLOOR on StartAndRun and the server can evict parked KV slabs
        // in lockstep on both ranks, make room once and retry cleanly (ZERO Rank-0 fallback!).
        if (attempt == 0 && starting && rstate == ReplyState::Failed &&
            reply.status == static_cast<int32_t>(DS41_ERR_OOM_FLOOR) &&
            reply.oom_deficit_mib > 0u) {
            remote_open_job = 0u;
            const auto room = tx.make_room_for_rank1(reply.oom_deficit_mib);
            if (room == kv_vmm::MakeRoom::kFatal) return vj::Outcome::Lost;
            if (room == kv_vmm::MakeRoom::kEnough && tx.now() < job->deadline) {
                continue;
            }
        }
        break;
    }

    const auto state = static_cast<ReplyState>(reply.state);
    if (state == ReplyState::Failed) {
        remote_open_job = 0u;
        const auto st = static_cast<ds41_status_t>(reply.status);
        vj::JobTable::fail(*job, st != DS41_OK ? st : DS41_ERR_INTERNAL);
        return vj::Outcome::Ran;
    }

    // Propagate Rank 1's calibrated attention rate back to Rank 0 so future UnitPlans stay tuned.
    if (reply.attn_ns_x1000 > 0u) {
        cost.set_attn_ns_per_pair(static_cast<double>(reply.attn_ns_x1000) / 1000.0);
    }

    ++job->quanta;
    job->next_unit = reply.units_done;
    job->gpu_ms += static_cast<double>(reply.gpu_ms_x1000) / 1000.0;

    if (state == ReplyState::Done) {
        remote_open_job = 0u;
        if (!vj::JobTable::finish(*job)) {
            vj::JobTable::fail(*job, DS41_ERR_INTERNAL);
        }
        return vj::Outcome::Ran;
    }

    // ReplyState::Running
    remote_open_job = job->id;
    if (tx.now() >= job->deadline) {
        if (!send_cancel(job->id)) return vj::Outcome::Lost;
        vj::JobTable::fail(*job, DS41_ERR_ADMISSION);
    }
    return vj::Outcome::Ran;
}

} // namespace ds41::vision_rank1
