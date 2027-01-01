// src/runtime/35c_kept_end.cuh: capture and TP4 RoCE restore of prompt-end SWA strips (window_0..39)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/35c_kept_end.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// What is stored, and why the bits match a cold run: include/ds41_kept_end.hpp.
//
// Capture runs inside the final prefill chunk on stream_ with zero network
// traffic: only the single owner rank copies [from, D - 128) of each layer into
// its pre-allocated LRU-bounded device pool (d_kept_end_, 320 MiB/rank on TP4).
// Every rank runs identical Store metadata so LRU order stays in lockstep.
//
// Resume has a rank-local part before the admission vote (prepare_kept_resume;
// rollback_kept_resume if any rank voted no) and a collective part after commit
// (run_kept_resume): pack the missing ring rows (<= 5 MiB) on the owner rank,
// broadcast once over RoCE, and scatter into kv_pool_.d_win_ring() of all 40
// layers with ZERO Layer-20..39 frontier replay.
// ============================================================================

inline constexpr bool kept_end_all_decoder_layer_rows_match() noexcept {
    for (int L = kNumEncoderLayers; L < kNumLayers; ++L) {
        if (ds41::kept_end::layer_rows(L) != ced_exact_win_tail_for_layer(L)) return false;
    }
    return kNumLayers == 40;
}
static_assert(kept_end_all_decoder_layer_rows_match(),
              "ds41::kept_end::layer_rows must match ced_exact_win_tail_for_layer on all 20 decoder layers");

bool Ds41Tp4Runtime::kept_end_eligible() const noexcept {
    return tp_policy_.prefix_kept_end && micro_cont_runtime_ready() && ds41::kept_end::requirements_in_env();
}

void Ds41Tp4Runtime::release_kept_end() noexcept {
    kept_resume_ = KeptResume{};
    kept_end_.reset();
    kept_end_bytes_ = 0u;
    if (d_kept_end_ != nullptr) {
        (void)cudaFree(d_kept_end_);
        d_kept_end_ = nullptr;
    }
    if (d_kept_gather_ != nullptr) {
        (void)cudaFree(d_kept_gather_);
        d_kept_gather_ = nullptr;
    }
}

bool Ds41Tp4Runtime::init_kept_end(std::string* err_out) {
    namespace ke = ds41::kept_end;
    (void)err_out;
    release_kept_end();
    if (!kept_end_eligible()) {
        return true;
    }
    const int32_t W      = weights_->world_size();
    const int32_t depth  = ke::default_depth_for_world(W);
    const int32_t strips = ke::default_strips_for_world(W);
    const bool need_gather = tp_policy_.uses_rdma;
    const uint64_t pool_b = ke::pool_bytes(depth, strips);
    const uint64_t total_b = ke::total_reserve_bytes(depth, strips, need_gather);
    const uint64_t avail_mib = ds41::z2b::read_mem_available_mib();
    if (!ke::has_headroom_for(avail_mib, min_free_ram_mib_, depth, strips, need_gather)) {
        std::fprintf(stderr,
                     "[ds41_tp4] rank=%d kept_end local headroom insufficient: need %llu MiB + %llu MiB reserve, available %llu MiB\n",
                     weights_->rank(),
                     static_cast<unsigned long long>(total_b >> 20),
                     static_cast<unsigned long long>(min_free_ram_mib_ + ke::kHeadroomMarginMib),
                     static_cast<unsigned long long>(avail_mib));
        return true;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&d_kept_end_), pool_b) != cudaSuccess || d_kept_end_ == nullptr) {
        (void)cudaGetLastError();
        d_kept_end_ = nullptr;
        return true;
    }
    if (need_gather &&
        (cudaMalloc(reinterpret_cast<void**>(&d_kept_gather_), ke::kGatherBytes) != cudaSuccess ||
         d_kept_gather_ == nullptr)) {
        (void)cudaGetLastError();
        (void)cudaFree(d_kept_end_);
        d_kept_end_ = nullptr;
        d_kept_gather_ = nullptr;
        return true;
    }
    kept_end_.init(d_kept_end_, depth, strips, weights_->rank());
    kept_end_bytes_ = total_b;
    return true;
}

uint64_t Ds41Tp4Runtime::kept_end_startup_tag() const noexcept {
    namespace ke = ds41::kept_end;
    const int32_t W = weights_ ? weights_->world_size() : ds41::kWorldSize;
    return ke::startup_tag(kept_end_eligible(), ke::default_depth_for_world(W), ke::default_strips_for_world(W));
}

bool Ds41Tp4Runtime::agree_kept_end_cluster(std::string* err_out, bool* fatal_out) {
    namespace ke = ds41::kept_end;
    if (fatal_out) *fatal_out = false;
    if (!kept_end_eligible()) {
        release_kept_end();
        return false;
    }
    bool all_ready = false;
    const bool vote_ok = vote_all_ranks(kept_end_.ready(), &all_ready);
    switch (ke::resolve_cluster_readiness(vote_ok, all_ready)) {
        case ke::ClusterReadiness::kEnabled:
            return true;
        case ke::ClusterReadiness::kDisabledClean:
            release_kept_end();
            if (err_out) *err_out = "rank-local headroom insufficient on at least one rank";
            return false;
        case ke::ClusterReadiness::kFatal:
            release_kept_end();
            if (fatal_out) *fatal_out = true;
            if (err_out) *err_out = "vote_all_ranks transport failed during kept_end cluster agreement";
            return false;
    }
    return false;
}

bool Ds41Tp4Runtime::kept_end_waits(int slot_id, int32_t prompt_len) const noexcept {
    if (!kept_end_.ready() || slot_id < 0 || slot_id >= cfg_.max_slots || slot_state_faulted(slot_id)) return false;
    return kept_end_.waits(slot_id, kv_pool_.slot_reset_epoch(slot_id), prompt_len);
}

const ds41::kept_end::Strip* Ds41Tp4Runtime::kept_end_strip(int slot_id, int32_t prompt_len) const noexcept {
    if (!kept_end_.ready() || slot_id < 0 || slot_id >= cfg_.max_slots || slot_state_faulted(slot_id)) return nullptr;
    return kept_end_.kept(slot_id, kv_pool_.slot_reset_epoch(slot_id), prompt_len);
}

void Ds41Tp4Runtime::kept_begin(
    L20Capture& cap,
    int slot,
    const ds41::l20_ckpt::ChunkShape& shape,
    uint32_t prompt_total_len
) {
    cap.kept = 0u;
    if (!kept_end_.ready() || static_cast<uint32_t>(shape.end()) != prompt_total_len) return;
    const int32_t valid_from = kv_pool_.resume_redirect_armed(slot)
        ? kv_pool_.resume_redirect_start(slot) + ds41::prefix_resume::kEncoderCone
        : 0;
    const auto strip = ds41::kept_end::strip_of(
        shape, static_cast<int32_t>(prompt_total_len), weights_->world_size(), kept_end_.depth(), valid_from);
    cap.kept = kept_end_.begin(strip, slot, kv_pool_.slot_reset_epoch(slot));
    if (cap.kept != 0u) l20_cap_ = &cap;
}

void Ds41Tp4Runtime::kept_tap(
    const L20Capture& cap,
    int layer,
    int slot,
    int first,
    int m,
    const uint8_t* mxfp8,
    const __nv_bfloat16* bf16
) {
    uint8_t* dst = nullptr;
    uint8_t* zero_dst = nullptr;
    int32_t zero_rows = 0;
    const auto r = kept_end_.tap(cap.kept, layer, slot, first, m, &dst, &zero_dst, &zero_rows);
    if (zero_rows > 0 && zero_dst != nullptr) {
        if (cudaMemsetAsync(zero_dst, 0, static_cast<size_t>(zero_rows) * ds41::kept_end::kRowBytes, stream_) != cudaSuccess) {
            (void)cudaGetLastError();
            kept_end_.mark_copy_failed(cap.kept);
            return;
        }
    }
    if (r.rows() <= 0 || dst == nullptr) return;
    const size_t row = static_cast<size_t>(r.lo - first);
    if (mxfp8 != nullptr) {
        const cudaError_t pre_err = cudaPeekAtLastError();
        ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(r.rows() + 7) / 8, 256, 0, stream_>>>(
            mxfp8 + row * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes,
            reinterpret_cast<__nv_bfloat16*>(dst),
            r.rows());
        if (pre_err == cudaSuccess && cudaPeekAtLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            kept_end_.mark_copy_failed(cap.kept);
        }
    } else if (bf16 != nullptr) {
        if (cudaMemcpyAsync(dst, bf16 + row * kHeadDim,
                            static_cast<size_t>(r.rows()) * ds41::kept_end::kRowBytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            (void)cudaGetLastError();
            kept_end_.mark_copy_failed(cap.kept);
        }
    } else {
        kept_end_.mark_copy_failed(cap.kept);
    }
}

void Ds41Tp4Runtime::kept_keep(int slot, int32_t prompt_len) {
    if (!kept_end_.ready() || slot < 0 || slot >= cfg_.max_slots) return;
    const uint64_t epoch = kv_pool_.slot_reset_epoch(slot);
    if (!kept_end_.waits(slot, epoch, prompt_len)) return;
    if (kept_end_.keep(slot, epoch, prompt_len) && weights_->rank() == 0) {
        if (const auto* s = kept_end_.kept(slot, epoch, prompt_len)) {
            std::fprintf(stderr, "[ds41_tp4] kept_end slot=%d P=%d from=%d owner=%d\n",
                         slot, prompt_len, s->lowest_start(), s->owner);
        }
    }
}

bool Ds41Tp4Runtime::prepare_kept_resume(
    int slot_id,
    int donor_slot,
    const SlotStateCheckpoint& snap,
    int c,
    std::string* err_out
) {
    kept_resume_ = KeptResume{};
    auto refuse = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (!initialized_ || !kept_end_.ready() || slot_id < 0 || slot_id >= cfg_.max_slots ||
        donor_slot < 0 || donor_slot >= cfg_.max_slots || slot_id == donor_slot) {
        return refuse("Invalid runtime/slot in prepare_kept_resume");
    }
    if (!snap.valid() || snap.resident_in_place || kv_pool_.has_active_fork() || prefill_parked_ ||
        kv_pool_.num_layers() != ds41::kept_end::kLayers) {
        return refuse("Invalid snapshot, geometry, or active fork/slice in prepare_kept_resume");
    }
    const uint64_t donor_epoch = kv_pool_.slot_reset_epoch(donor_slot);
    const auto* const strip = kept_end_.kept(donor_slot, donor_epoch, snap.seq_len, /*require_healthy=*/true);
    if (strip == nullptr || !strip->serves(c)) {
        return refuse("No healthy kept prompt end for this position");
    }
    const auto need = strip->missing_at(c);
    if (need.rows() <= 0 || need.rows() > ds41::kept_end::kWindow ||
        need.lo < strip->lo || need.hi > strip->hi) {
        return refuse("Invalid missing ring range in prepare_kept_resume");
    }
    if (!restore_slot_state(slot_id, snap, err_out, /*pre_think_seq_len=*/0, /*kept_seq_len=*/c)) {
        return false;
    }
    kept_resume_.active           = true;
    kept_resume_.child_slot       = slot_id;
    kept_resume_.donor_slot       = donor_slot;
    kept_resume_.donor_epoch      = donor_epoch;
    kept_resume_.donor_prompt_len = snap.seq_len;
    kept_resume_.strip            = *strip;
    return true;
}

bool Ds41Tp4Runtime::run_kept_resume(int slot_id, int c, std::string* err_out) {
    namespace ke = ds41::kept_end;
    const KeptResume rs = kept_resume_;
    kept_resume_ = KeptResume{};
    if (!rs.active || rs.child_slot != slot_id || !rs.strip.serves(c)) {
        if (err_out) *err_out = "run_kept_resume without matching prepare_kept_resume";
        return false;
    }
    const auto need = rs.strip.missing_at(c);
    const int32_t R = weights_->rank();
    const uint8_t* const src_base = kept_end_.touch(rs.donor_slot, rs.donor_epoch, rs.donor_prompt_len, need.lo);
    if (R == rs.strip.owner && src_base == nullptr) {
        if (err_out) *err_out = "run_kept_resume: owner strip missing after commit";
        return false;
    }
    const size_t n = static_cast<size_t>(need.rows()) * ke::kRowBytes; // bytes per layer
    const size_t src_pitch = kept_end_.layer_bytes();
    const size_t ring_layer = static_cast<size_t>(ke::kWindow) * ke::kRowBytes;
    auto* const ring = reinterpret_cast<uint8_t*>(kv_pool_.d_win_ring()) +
                       static_cast<size_t>(slot_id) * static_cast<size_t>(kv_pool_.num_layers()) * ring_layer;
    const auto runs = ke::ring_runs(need);

    if (!tp_policy_.uses_rdma) {
        // Single-rank local fast path: scatter missing ring rows directly from strip pool into ring
        // across all 40 layers with zero gather buffer and zero collective traffic.
        for (const auto& run : runs) {
            if (run.rows <= 0) continue;
            if (!check_cuda(cudaMemcpy2DAsync(
                    ring + static_cast<size_t>(run.ring_row) * ke::kRowBytes, ring_layer,
                    src_base + static_cast<size_t>(run.offset) * ke::kRowBytes, src_pitch,
                    static_cast<size_t>(run.rows) * ke::kRowBytes, ke::kLayers,
                    cudaMemcpyDeviceToDevice, stream_),
                    "kept end local to ring", err_out)) {
                return false;
            }
        }
    } else if (comm_.broadcast_bytes) {
        const size_t total_bytes = static_cast<size_t>(ke::kLayers) * n;
        if (R == rs.strip.owner &&
            !check_cuda(cudaMemcpy2DAsync(
                d_kept_gather_, n, src_base, src_pitch, n, ke::kLayers,
                cudaMemcpyDeviceToDevice, stream_),
                "kept end pack bcast", err_out)) {
            return false;
        }
        if (!comm_.broadcast_bytes(rs.strip.owner, d_kept_gather_, total_bytes, stream_, comm_seq_++)) {
            if (err_out) *err_out = "run_kept_resume: broadcast_bytes failed";
            return false;
        }
        for (const auto& run : runs) {
            if (run.rows <= 0) continue;
            if (!check_cuda(cudaMemcpy2DAsync(
                    ring + static_cast<size_t>(run.ring_row) * ke::kRowBytes, ring_layer,
                    d_kept_gather_ + static_cast<size_t>(run.offset) * ke::kRowBytes, n,
                    static_cast<size_t>(run.rows) * ke::kRowBytes, ke::kLayers,
                    cudaMemcpyDeviceToDevice, stream_),
                    "kept end bcast to ring", err_out)) {
                return false;
            }
        }
    } else {
        for (int32_t first = 0; first < ke::kLayers; first += ke::kAllGatherLayers) {
            const size_t layers = static_cast<size_t>(std::min(ke::kAllGatherLayers, ke::kLayers - first));
            const size_t part = layers * n;
            const size_t my_off = ke::gather_rank_off(R, part);
            const size_t own_off = ke::gather_rank_off(rs.strip.owner, part);
            if (R == rs.strip.owner &&
                !check_cuda(cudaMemcpy2DAsync(
                    d_kept_gather_ + my_off, n,
                    src_base + static_cast<size_t>(first) * src_pitch, src_pitch,
                    n, layers, cudaMemcpyDeviceToDevice, stream_),
                    "kept end pack allgather", err_out)) {
                return false;
            }
            if (!run_sp_allgather_bytes(d_kept_gather_ + my_off, d_kept_gather_, part, stream_, err_out)) {
                return false;
            }
            for (const auto& run : runs) {
                if (run.rows <= 0) continue;
                if (!check_cuda(cudaMemcpy2DAsync(
                        ring + static_cast<size_t>(first) * ring_layer +
                            static_cast<size_t>(run.ring_row) * ke::kRowBytes,
                        ring_layer,
                        d_kept_gather_ + own_off + static_cast<size_t>(run.offset) * ke::kRowBytes,
                        n, static_cast<size_t>(run.rows) * ke::kRowBytes, layers,
                        cudaMemcpyDeviceToDevice, stream_),
                        "kept end allgather to ring", err_out)) {
                    return false;
                }
            }
        }
    }

    if (!check_cuda(cudaStreamSynchronize(stream_), "sync run_kept_resume", err_out)) {
        mark_teardown_quarantined();
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected in run_kept_resume";
        return false;
    }
    return true;
}
