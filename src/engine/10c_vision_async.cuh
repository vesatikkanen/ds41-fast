// src/engine/10c_vision_async.cuh: DS41_VISION_ASYNC, image slices on rank 0 between decode steps.
// The scheduler, its state machine and its limits are in include/ds41_vision_job.hpp.
#ifndef DS41_ENGINE_TU
#error "src/engine/10c_vision_async.cuh must only be included from src/ds41_engine.cu"
#endif

inline ds41::vision_job::MemoryView vision_memory_view(const ds41_engine_t* engine) noexcept {
    size_t avail_mib = 0u;
    const bool known = read_proc_memavailable_mib(avail_mib);
    return {known, avail_mib, ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib)};
}

// ds41::vision_job::run_quantum on the encoder and the main stream.
struct VisionJobGpu {
    ds41_engine_t* engine;
    cudaStream_t stream;

    bool join() { return engine->tp4_runtime.join_early_work(); }
    // Checked here because only now it is sure which picture runs. Without lazy loading the buffers never grow.
    bool open(ds41::vision_job::Job& j, std::string* err) {
        const size_t grow = engine->vision_encoder.growth_bytes(
            ds41::vision::VisionEncoder1214::workspace_bytes(ds41::vision::VisionGrid1214{j.n_vit_h, j.n_vit_w}),
            ds41::vision_dp::stage_bytes(j.n_vit_h, j.n_vit_w));
        if (grow > 0u && !ds41::vision_job::growth_fits(vision_memory_view(engine), grow)) {
            ds41::vision_job::JobTable::fail(j, DS41_ERR_OOM_FLOOR);
            return false;
        }
        if (engine->vision_encoder.begin_units(j.id, j.plan, err)) return true;
        if (engine->vision_encoder.last_alloc_oom()) ds41::vision_job::JobTable::fail(j, DS41_ERR_OOM_FLOOR);
        return false;
    }
    bool run(ds41::vision_job::Job& j, const ds41::vision_job::Ticket& t, std::string* err) {
        return engine->vision_encoder.run_unit(t, j.patches.get(), stream, ds41::vision::VisionConfig1214{}, err);
    }
    bool copy_rows(ds41::vision_job::Job& j, std::string* err) {
        return engine->vision_encoder.finish_units(j.id, j.rows.get(), stream, err);
    }
    bool sync() { return cudaStreamSynchronize(stream) == cudaSuccess; }
    void close() noexcept { engine->vision_encoder.drop_units(); }
    static ds41::vision_job::Clock::time_point now() noexcept { return ds41::vision_job::Clock::now(); }
};

// A GPU wait failed while a job used the GPU: keep every buffer it may still touch and stop the engine.
inline void quarantine_vision_jobs_locked(ds41_engine_t* engine, const char* why) noexcept {
    engine->vision_jobs.mark_gpu_lost();
    engine->fatal_faulted = true;
    engine->terminal_fault = true;
    engine->tp4_runtime.mark_teardown_quarantined();
    latch_kv_vmm_fatal_locked(engine, why);
}

// Wave B.2-2: Lazy VisionEncoder1214 GPU bind + RAII pin + 60s idle unload (Credit:
// Christopher Owen `spark-ds41f` `vision_offload.py` & MiaAI-Lab `@JesstLe` / `@NguyenPhan2810`).
// Zero overhead when vision offload is inactive; streams verified BF16 weights into a single
// `cudaMalloc` slab via a bounded 16 MiB O_DIRECT bounce buffer on first image request and
// releases weights + workspace + `malloc_trim(0)` after `vision_idle_unload_sec`.
struct VisionGridBytes { size_t workspace = 0u, patch_stage = 0u; };
inline VisionGridBytes vision_grid_bytes(ds41::vision::VisionGrid1214 grid) noexcept {
    using ds41::vision::VisionConfig1214;
    using ds41::vision::VisionEncoder1214;
    const size_t ws_bytes = grid.valid()
        ? VisionEncoder1214::workspace_bytes(grid)
        : VisionEncoder1214::max_workspace_bytes();
    const size_t patch_bytes = grid.valid()
        ? std::max(
              size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(float),
              ds41::vision_dp::stage_bytes(grid.n_vit_h, grid.n_vit_w))
        : std::max(
              VisionEncoder1214::max_patch_stage_bytes(),
              ds41::vision_dp::stage_bytes(3u, 3063u));
    return {ws_bytes, patch_bytes};
}

inline size_t vision_grid_extra_need_mib(ds41::vision::VisionGrid1214 grid) noexcept {
    const VisionGridBytes b = vision_grid_bytes(grid);
    return (b.workspace + b.patch_stage + 1048575u) / 1048576u;
}

// Active open sliced-vision job ID (Rank 1 remote job under L5-Rebal, else local encoder).
inline uint64_t vision_open_job_id_locked(const ds41_engine_t* engine) noexcept {
    if (!engine) return 0u;
    return engine->vision_rank1_owner ? engine->vision_rank1_open_job : engine->vision_encoder.open_job();
}

// GPU memory that a picture still needs with lazy loading: the weights and the buffers, or, once the encoder is loaded,
// what its buffers have to grow. They have the size of the largest picture since the loading.
// Under L5-Rebal (W=2 Rank-1 Vision owner), Rank 0 never loads Vision weights or workspace -> 0 MiB on Rank 0.
inline size_t vision_encoder_need_mib(
    const ds41_engine_t* engine,
    ds41::vision::VisionGrid1214 grid
) noexcept {
    if (!engine || !engine->vision_offload_lazy) return 0u;
    if (engine->vision_rank1_owner && engine->cfg.rank == 0u) return 0u;
    if (engine->vision_encoder.is_ready()) {
        const VisionGridBytes b = vision_grid_bytes(grid);
        return (engine->vision_encoder.growth_bytes(b.workspace, b.patch_stage) + 1048575u) / 1048576u;
    }
    const size_t weight_mib =
        (ds41::vision::VisionConfig1214::kExpectedBytes + 1048575u) / 1048576u;
    return weight_mib + vision_grid_extra_need_mib(grid) + 64u;
}

struct VisionOffloadPinGuard {
    ds41_engine_t* engine = nullptr;
    ds41::vision_offload::VisionNvmeOffloadManager::ScopedPin pin;
    bool active = false;

    VisionOffloadPinGuard() = default;
    VisionOffloadPinGuard(const VisionOffloadPinGuard&) = delete;
    VisionOffloadPinGuard& operator=(const VisionOffloadPinGuard&) = delete;

    void release() noexcept {
        if (!active) return;
        active = false;
        pin.release();
        if (engine) {
            if (engine->vision_active_pins > 0u) --engine->vision_active_pins;
            if (engine->vision_active_pins == 0u && engine->vision_encoder.is_ready()) {
                engine->vision_last_used_tp = std::chrono::steady_clock::now();
                engine->vision_has_last_used = true;
            }
            engine = nullptr;
        }
    }

    void disarm_for_quarantine() noexcept {
        // Leave `vision_active_pins` non-zero on quarantined engines so idle unload never touches CUDA.
        active = false;
        engine = nullptr;
    }

    ~VisionOffloadPinGuard() noexcept { release(); }
};

inline bool acquire_vision_offload_locked(
    ds41_engine_t* engine,
    VisionOffloadPinGuard& out_guard,
    size_t extra_need_mib,
    ds41_status_t* out_status,
    std::string* err_out
) noexcept {
    if (out_status) *out_status = DS41_OK;
    if (!engine || !engine->vision_offload_lazy) return true;

    const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
    auto* mgr = (vhooks && vhooks->get_manager_for_owner)
        ? vhooks->get_manager_for_owner(engine)
        : nullptr;
    if (!mgr) {
        if (err_out) *err_out = "lazy vision offload manager missing";
        if (out_status) *out_status = DS41_ERR_INTERNAL;
        return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!out_guard.active) {
        out_guard.pin = mgr->acquire_pin();
        ++engine->vision_active_pins;
        out_guard.engine = engine;
        out_guard.active = true;
    }

    if (engine->vision_encoder.is_ready()) {
        mgr->touch(now);
        engine->vision_last_used_tp = now;
        engine->vision_has_last_used = true;
        return true;
    }

    // Check host/unified MemAvailable safety floor BEFORE allocating the ~926 MiB CUDA slab!
    size_t avail_mib = 0u;
    if (read_proc_memavailable_mib(avail_mib)) {
        const uint64_t floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
        const size_t weight_mib =
            (ds41::vision::VisionConfig1214::kExpectedBytes + 1048575u) / 1048576u;
        const size_t need_mib = weight_mib + extra_need_mib + 64u;
        if (avail_mib < floor_mib + need_mib) {
            if (err_out) {
                *err_out = "MemAvailable " + std::to_string(avail_mib) +
                           " MiB < floor(" + std::to_string(floor_mib) +
                           ") + vision_reload(" + std::to_string(need_mib) + ") MiB";
            }
            if (out_status) *out_status = DS41_ERR_OOM_FLOOR;
            out_guard.release();
            return false;
        }
    }

    bool ok = false;
    try {
        ok = engine->vision_encoder.init_from_offload_manager(
            *mgr, engine->tp4_runtime.stream(), err_out, /*tp_rank=*/0u, /*tp_size=*/1u);
    } catch (...) {
        if (err_out) *err_out = "exception during lazy vision reload";
        ok = false;
    }
    if (!ok) {
        const bool was_oom = engine->vision_encoder.last_alloc_oom();
        engine->vision_encoder.release();
        engine->vision_resident_flag.store(false, std::memory_order_release);
        engine->vision_has_last_used = false;
        if (out_status) *out_status = was_oom ? DS41_ERR_OOM_FLOOR : DS41_ERR_INTERNAL;
        out_guard.release();
        return false;
    }

    const auto ready_tp = std::chrono::steady_clock::now();
    engine->vision_resident_flag.store(true, std::memory_order_release);
    engine->vision_last_used_tp = ready_tp;
    engine->vision_has_last_used = true;
    std::fprintf(stderr,
        "[ds41_engine] rank=%u lazy-reloaded native 1214 vision weights (%.2f MiB VRAM, %.1f ms)\n",
        engine->cfg.rank,
        static_cast<double>(engine->vision_encoder.weights().slab_bytes) / (1024.0 * 1024.0),
        mgr->stats().last_reload_ms);
    return true;
}

inline bool unload_vision_offload_locked(ds41_engine_t* engine) noexcept {
    if (!engine || !engine->vision_offload_lazy || !engine->vision_encoder.is_ready()) return false;
    if (engine->fatal_faulted || engine->terminal_fault ||
        engine->tp4_runtime.teardown_quarantined() ||
        engine->vision_active_pins > 0u ||
        engine->vision_encoder.open_job() != 0u ||
        engine->vision_jobs.waits()) {
        return false;
    }
    if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) {
        quarantine_vision_jobs_locked(engine, "vision idle unload stream synchronization failed");
        return false;
    }
    engine->vision_encoder.release();
    if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks();
        vhooks && vhooks->get_manager_for_owner) {
        if (auto* mgr = vhooks->get_manager_for_owner(engine)) {
            mgr->mark_external_unloaded();
        }
    }
    engine->vision_resident_flag.store(false, std::memory_order_release);
    engine->vision_has_last_used = false;
    std::fprintf(stderr,
        "[ds41_engine] rank=%u idle-unloaded Vision weights+workspace after %us\n",
        engine->cfg.rank, engine->vision_idle_unload_sec);
    return true;
}

inline bool maybe_service_vision_offload_idle_locked(ds41_engine_t* engine) noexcept {
    if (!engine) return false;
    if (engine->vision_offload_lazy) {
        if (!engine->vision_resident_flag.load(std::memory_order_relaxed)) return false;
        if (engine->vision_idle_unload_sec == 0u || !engine->vision_has_last_used ||
            engine->vision_active_pins > 0u || engine->vision_encoder.open_job() != 0u ||
            engine->vision_jobs.waits()) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now < engine->vision_last_used_tp) return false;
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(now - engine->vision_last_used_tp).count();
        if (elapsed < static_cast<long long>(engine->vision_idle_unload_sec)) {
            return false;
        }
        return unload_vision_offload_locked(engine);
    }
    if (engine->vision_jobs.waits()) return false;
    if (const auto* hooks = ::ds41::vision_offload::get_engine_hooks();
        hooks && hooks->service_idle_for_owner) {
        return hooks->service_idle_for_owner(engine);
    }
    return false;
}

// W2-1 Phase 2 (L5-Rebal): cancel an open remote Vision job on Rank 1 in lockstep.
// Returns false ONLY on transport/GPU failure requiring cluster abort.
inline bool cancel_rank1_vision_job_locked(ds41_engine_t* engine, uint64_t job_id) noexcept {
    namespace vr1 = ds41::vision_rank1;
    if (!engine || !engine->vision_rank1_owner || engine->cfg.rank != 0u) return true;
    if (job_id != 0u && engine->vision_rank1_open_job != job_id) return true;
    if (engine->vision_rank1_open_job == 0u) return true;
    if (!engine->cluster.is_active()) {
        engine->vision_rank1_open_job = 0u;
        return false;
    }
    try {
        const vr1::WireVisionQuantumCmd cmd = vr1::make_cancel_cmd(engine->alloc_vision_chunk_seq(), job_id);
        engine->cluster.reserve_answered_command(sizeof(cmd));
        if (!engine->cluster.send_vision_quantum(cmd, nullptr)) {
            engine->vision_rank1_open_job = 0u;
            engine->cluster.abort_after_vision_fault();
            return false;
        }
        vr1::WireVisionQuantumReply reply{};
        std::string rx_err;
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        if (!engine->cluster.recv_vision_quantum_reply(cmd, reply, nullptr, 0u, deadline, &rx_err) ||
            static_cast<vr1::ReplyState>(reply.state) != vr1::ReplyState::Cancelled) {
            engine->vision_rank1_open_job = 0u;
            engine->cluster.abort_after_vision_fault();
            return false;
        }
        engine->vision_rank1_open_job = 0u;
        engine->cluster.note_collective_sync();
        return true;
    } catch (...) {
        engine->vision_rank1_open_job = 0u;
        engine->cluster.abort_after_vision_fault();
        return false;
    }
}

// W2-1 Phase 2 (L5-Rebal): synchronous whole-image encode on Rank 1 (DS41_VISION_ASYNC=0 or
// raw-patch submit_vl). Never falls back to Rank 0; if Rank 1 hits DS41_ERR_OOM_FLOOR or a
// per-job error, `*out_fatal = false` so the cluster stays healthy and only this request fails.
inline bool encode_image_on_rank1_whole_locked(
    ds41_engine_t* engine,
    ds41::vision::VisionGrid1214 grid,
    const uint16_t* patches_bf16,
    uint32_t patch_bytes,
    uint16_t* out_span_bf16,
    size_t out_span_bytes,
    ds41_status_t* out_status,
    bool* out_fatal,
    uint32_t* out_deficit_mib,
    std::string* err_out
) noexcept {
    namespace vr1 = ds41::vision_rank1;
    if (out_status) *out_status = DS41_ERR_INTERNAL;
    if (out_fatal) *out_fatal = true;
    if (out_deficit_mib) *out_deficit_mib = 0u;
    if (!engine || !engine->vision_rank1_owner || engine->cfg.rank != 0u || !engine->cluster.is_active()) {
        try { if (err_out) *err_out = "rank-1 vision owner unavailable"; } catch (...) {}
        return false;
    }
    try {
        const ds41::vision_job::UnitPlan plan = ds41::vision_job::whole_plan(grid.n_vit_h, grid.n_vit_w);
        if (!plan.valid()) {
            if (out_status) *out_status = DS41_ERR_INVALID_ARG;
            if (out_fatal) *out_fatal = false;
            if (err_out) *err_out = "invalid vision grid for rank-1 encode";
            return false;
        }
        const uint64_t sync_job_id = engine->next_vis_sync_job_id++;
        const vr1::WireVisionQuantumCmd cmd = vr1::make_start_cmd(
            engine->alloc_vision_chunk_seq(), sync_job_id, plan,
            ds41::vision_job::kQuantumMaxMs, /*whole_image=*/true);
        if (cmd.patch_bytes != patch_bytes) {
            if (out_status) *out_status = DS41_ERR_INVALID_ARG;
            if (out_fatal) *out_fatal = false;
            if (err_out) *err_out = "patch_bytes mismatch for rank-1 whole encode";
            return false;
        }
        if (!engine->cluster.send_vision_quantum(cmd, patches_bf16)) {
            if (err_out) *err_out = "send_vision_quantum failed";
            return false;
        }
        vr1::WireVisionQuantumReply reply{};
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
        if (!engine->cluster.recv_vision_quantum_reply(cmd, reply, out_span_bf16, out_span_bytes, deadline, err_out)) {
            return false;
        }
        const auto rstate = static_cast<vr1::ReplyState>(reply.state);
        if (rstate == vr1::ReplyState::Done) {
            if (reply.attn_ns_x1000 > 0u) {
                engine->vision_job_cost.set_attn_ns_per_pair(static_cast<double>(reply.attn_ns_x1000) / 1000.0);
            }
            if (out_status) *out_status = DS41_OK;
            if (out_fatal) *out_fatal = false;
            return true;
        }
        if (rstate == vr1::ReplyState::Failed) {
            const auto st = static_cast<ds41_status_t>(reply.status);
            if (out_status) *out_status = (st != DS41_OK) ? st : DS41_ERR_INTERNAL;
            if (out_fatal) *out_fatal = false;
            if (out_deficit_mib && st == DS41_ERR_OOM_FLOOR) *out_deficit_mib = reply.oom_deficit_mib;
            if (err_out && err_out->empty()) {
                *err_out = (st == DS41_ERR_OOM_FLOOR) ? "rank 1 out of memory floor for vision" : "rank 1 vision encode failed";
            }
            return false;
        }
        if (err_out && err_out->empty()) *err_out = "rank 1 vision GPU lost";
        return false;
    } catch (...) {
        if (out_status) *out_status = DS41_ERR_INTERNAL;
        if (out_fatal) *out_fatal = true;
        return false;
    }
}

// One slice of the oldest job. false = the engine is lost (see above). A job that fails alone is only reported
// to its owner, and decode goes on.
inline bool run_vision_quantum_locked(ds41_engine_t* engine) noexcept {
    namespace vj = ds41::vision_job;
    if (engine && engine->vision_rank1_owner && engine->cfg.rank == 0u) {
        namespace vr1 = ds41::vision_rank1;
        std::string err;
        vj::Outcome out = vj::Outcome::Lost;
        struct Rank0RemoteVisionTransport {
            ds41_engine_t* eng;
            uint32_t alloc_seq() noexcept { return eng->alloc_vision_chunk_seq(); }
            static vj::Clock::time_point now() noexcept { return vj::Clock::now(); }
            bool exchange(
                const vr1::WireVisionQuantumCmd& cmd,
                const uint16_t* patches,
                vr1::WireVisionQuantumReply& out_reply,
                uint16_t* out_rows,
                size_t out_rows_bytes,
                std::string* tx_err
            ) {
                if (!eng->cluster.is_active()) {
                    if (tx_err) *tx_err = "cluster is not connected";
                    return false;
                }
                eng->cluster.reserve_answered_command(sizeof(cmd) + static_cast<size_t>(cmd.patch_bytes));
                if (!eng->cluster.send_vision_quantum(cmd, patches)) {
                    if (tx_err) *tx_err = "send_vision_quantum failed";
                    eng->cluster.abort_after_vision_fault();
                    return false;
                }
                const auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(ds41::vision_roce::kVisionLegacyStagedForwardDeadlineMs);
                if (!eng->cluster.recv_vision_quantum_reply(cmd, out_reply, out_rows, out_rows_bytes, deadline, tx_err)) {
                    eng->cluster.abort_after_vision_fault();
                    return false;
                }
                if (static_cast<vr1::ReplyState>(out_reply.state) == vr1::ReplyState::Lost) {
                    eng->cluster.abort_after_vision_fault();
                } else {
                    eng->cluster.note_collective_sync();
                }
                return true;
            }
            ds41::kv_vmm::MakeRoom make_room_for_rank1(uint32_t deficit_mib) {
                // Lockstep parked-KV eviction on an idle cluster frees identical KV-VMM slab bytes
                // on BOTH Rank 0 and Rank 1; target Rank 0's current MemAvailable + Rank 1's deficit.
                if (deficit_mib == 0u || !eng->reqs.empty() || eng->slice.active()) {
                    return ds41::kv_vmm::MakeRoom::kShort;
                }
                size_t r0_avail = 0u;
                if (!read_proc_memavailable_mib(r0_avail)) return ds41::kv_vmm::MakeRoom::kShort;
                return make_room_for_vision_locked(
                    eng, static_cast<uint64_t>(r0_avail) + deficit_mib, 0u, /*allow_local_trim=*/false);
            }
        } tx{engine};
        try {
            out = vr1::run_remote_quantum(
                engine->vision_jobs, engine->vision_job_cost, vision_memory_view(engine),
                engine->vision_async_quantum_ms, engine->vision_rank1_open_job, tx, &err);
        } catch (...) {
            out = vj::Outcome::Lost;
        }
        if (out == vj::Outcome::Lost) {
            std::fprintf(stderr, "[ds41_engine] rank=0 remote vision job (rank 1): fatal fault %s\n", err.c_str());
            engine->cluster.abort_after_vision_fault();
            quarantine_vision_jobs_locked(engine, "remote rank-1 vision quantum failed");
            return false;
        }
        engine->vision_jobs.take_results([&](const vj::Job& j) {
            const double wall_ms = std::chrono::duration<double, std::milli>(vj::Clock::now() - j.created).count();
            std::fprintf(stderr,
                         "[ds41_engine] vision job=%llu (rank 1) grid=%ux%u %s: %u/%u units in %u slices, gpu %.1f ms, wall %.1f ms%s%s\n",
                         static_cast<unsigned long long>(j.id), j.n_vit_h, j.n_vit_w,
                         j.state == vj::State::Done ? "done" : "FAILED", j.next_unit, j.plan.valid() ? j.plan.count() : 0u,
                         j.quanta, j.gpu_ms, wall_ms, j.state == vj::State::Done ? "" : ": ",
                         j.state == vj::State::Done ? "" : (j.error == DS41_ERR_OOM_FLOOR ? "not enough free memory on rank 1"
                                                            : j.error == DS41_ERR_ADMISSION ? "deadline passed" : err.c_str()));
        });
        return !engine_has_terminal_fault(engine);
    }
    vj::Outcome out = vj::Outcome::Lost;
    std::string err;
    VisionOffloadPinGuard vis_pin;
    vj::Job* const next_job = engine->vision_offload_lazy ? engine->vision_jobs.peek(vj::Clock::now()) : nullptr;
    if (next_job != nullptr) {
        ds41_status_t ast = DS41_OK;
        const size_t extra_mib = vision_grid_extra_need_mib(ds41::vision::VisionGrid1214{next_job->n_vit_h, next_job->n_vit_w});
        if (!acquire_vision_offload_locked(engine, vis_pin, extra_mib, &ast, &err)) {
            std::fprintf(stderr, "[ds41_engine] vision offload reload failed: %s\n", err.c_str());
            if (cudaStreamSynchronize(engine->tp4_runtime.stream()) != cudaSuccess) { // it was not the file
                quarantine_vision_jobs_locked(engine, "vision reload stream synchronization failed");
                return false;
            }
            engine->vision_encoder.drop_units();
            // Too little memory is a matter of this picture. An unreadable file fails all of them.
            if (ast == DS41_ERR_OOM_FLOOR) vj::JobTable::fail(*next_job, DS41_ERR_OOM_FLOOR);
            else (void)engine->vision_jobs.fail_open(DS41_ERR_INTERNAL);
            engine->vision_jobs.take_results([&](const vj::Job& j) {
                const double wall_ms = std::chrono::duration<double, std::milli>(vj::Clock::now() - j.created).count();
                std::fprintf(stderr,
                             "[ds41_engine] vision job=%llu grid=%ux%u FAILED (offload reload): wall %.1f ms: %s\n",
                             static_cast<unsigned long long>(j.id), j.n_vit_h, j.n_vit_w, wall_ms, err.c_str());
            });
            return true;
        }
    }
    try {
        VisionJobGpu gpu{engine, engine->tp4_runtime.stream()};
        out = vj::run_quantum(engine->vision_jobs, engine->vision_job_cost, vision_memory_view(engine),
                              engine->vision_async_quantum_ms, gpu, &err);
    } catch (...) {
        // Thrown with work queued: nobody knows what the GPU still reads.
    }
    if (out == vj::Outcome::Lost) {
        vis_pin.disarm_for_quarantine();
        std::fprintf(stderr, "[ds41_engine] vision job: GPU wait failed, engine stopped %s\n", err.c_str());
        quarantine_vision_jobs_locked(engine, "vision job stream synchronization failed");
        return false;
    }
    engine->vision_jobs.take_results([&](const vj::Job& j) {
        const double wall_ms = std::chrono::duration<double, std::milli>(vj::Clock::now() - j.created).count();
        std::fprintf(stderr,
                     "[ds41_engine] vision job=%llu grid=%ux%u %s: %u/%u units in %u slices, gpu %.1f ms, wall %.1f ms%s%s\n",
                     static_cast<unsigned long long>(j.id), j.n_vit_h, j.n_vit_w,
                     j.state == vj::State::Done ? "done" : "FAILED", j.next_unit, j.plan.valid() ? j.plan.count() : 0u,
                     j.quanta, j.gpu_ms, wall_ms, j.state == vj::State::Done ? "" : ": ",
                     j.state == vj::State::Done ? "" : (j.error == DS41_ERR_OOM_FLOOR ? "not enough free memory"
                                                        : j.error == DS41_ERR_ADMISSION ? "deadline passed" : err.c_str()));
    });
    vis_pin.release();
    (void)maybe_service_vision_offload_idle_locked(engine);
    return !engine_has_terminal_fault(engine); // the unloading waits for the GPU too
}
