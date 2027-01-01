// src/runtime/35b_l20_ckpt.cuh: capture and resume of dense Layer-20 checkpoints (DS41_L20_CKPT)
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/35b_l20_ckpt.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// What is stored, and which prompt may use it: include/ds41_l20_ckpt.hpp.
//
// Capture runs inside a prefill chunk, on stream_ and without network traffic: a copy of 128 window rows
// per boundary in each encoder layer (l20_tap_window), and a copy of this rank's shard of the residual
// streams once layer 20 has written its KV (l20_capture_frontier). The data becomes visible to a resume
// only after the chunk completed without a fault (l20_publish_capture).
//
// Resume has a rank-local part before the admission vote (prepare_l20_resume; rollback_l20_resume if a rank
// voted no) and a collective part after it (run_l20_resume): gather the window and the frontier rows, then
// run layers 20..39 on the frontier rows with forward_tokens. From there the slot is in the state of an
// ordinary checkpoint at the boundary.
// ============================================================================

bool Ds41Tp4Runtime::init_l20_ckpt(std::string* err_out) {
    namespace l20 = ds41::l20_ckpt;
    l20_store_ = l20::Store{};
    if (!l20::enabled_from_env(weights_->world_size())) return true;
    if (!tp_policy_.l20_ckpt || !micro_cont_runtime_ready() || !l20::requirements_in_env()) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L20_CKPT=1: not active, it needs DS41_PREFIX_PARK=1, "
                     "DS41_PREFIX_MICRO_CONT=1, DS41_BATCH_INVARIANT_EXACT=1 and the default CED/SP prefill\n", weights_->rank());
        return true;
    }
    const uint64_t bytes = l20::budget_from_env(weights_->world_size());
    const uint64_t avail_mib = ds41::z2b::read_mem_available_mib();
    const bool graceful_default = tp_policy_.nvme_offload && !l20::explicit_enabled_in_env();
    const uint64_t reserve_mib = (bytes >> 20) + min_free_ram_mib_ + (graceful_default ? 512ULL : 0ULL);
    if (avail_mib < reserve_mib) {
        if (graceful_default) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d DS41_L20_CKPT auto-disabled (need %llu MiB + %llu MiB reserve, available %llu MiB)\n",
                         weights_->rank(), static_cast<unsigned long long>(bytes >> 20),
                         static_cast<unsigned long long>(min_free_ram_mib_ + 512ULL),
                         static_cast<unsigned long long>(avail_mib));
            return true;
        }
        if (err_out) {
            *err_out = "DS41_L20_CKPT=1: " + std::to_string(bytes >> 20) + " MiB for DS41_L20_CKPT_MIB would leave less than " +
                       std::to_string(min_free_ram_mib_) + " MiB free (available: " + std::to_string(avail_mib) + " MiB)";
        }
        return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&d_l20_ckpt_), bytes) != cudaSuccess || d_l20_ckpt_ == nullptr) {
        if (graceful_default) {
            (void)cudaGetLastError();
            d_l20_ckpt_ = nullptr;
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L20_CKPT auto-disabled (cudaMalloc %llu MiB failed)\n",
                         weights_->rank(), static_cast<unsigned long long>(bytes >> 20));
            return true;
        }
        d_l20_ckpt_ = nullptr;
        return check_cuda(cudaGetLastError(), "cudaMalloc DS41_L20_CKPT_MIB", err_out);
    }
    l20_store_.init(cfg_.max_slots, bytes, l20::step_from_env(), weights_->world_size());
    return true;
}

uint64_t Ds41Tp4Runtime::l20_ckpt_startup_tag() const noexcept {
    return ds41::l20_ckpt::startup_tag(l20_store_.ready(), l20_store_.step(), l20_store_.capacity());
}

ds41::l20_ckpt::Meta Ds41Tp4Runtime::l20_ckpt_meta(int slot_id) const {
    if (!l20_store_.ready() || slot_id < 0 || slot_id >= cfg_.max_slots || slot_state_faulted(slot_id)) return {};
    return l20_store_.meta(slot_id, kv_pool_.slot_reset_epoch(slot_id));
}

void Ds41Tp4Runtime::l20_ckpt_inherit(int child_slot, int donor_slot, int hit_len) {
    if (!l20_store_.ready()) return;
    l20_store_.inherit(child_slot, kv_pool_.slot_reset_epoch(child_slot),
                       donor_slot, kv_pool_.slot_reset_epoch(donor_slot), hit_len);
}

// Reserve the memory for one chunk. Every rank decides alike: the inputs are the forward command and the
// history of such calls.
void Ds41Tp4Runtime::l20_begin_capture(L20Capture& cap, int slot, const ds41::l20_ckpt::ChunkShape& shape,
                                       uint32_t prompt_total_len) {
    // The first rows of a DS41_PREFIX_RESUME replay start from empty rings and are not those of the cold
    // run. They only warm up the rows behind them.
    const int valid_from = kv_pool_.resume_redirect_armed(slot)
        ? kv_pool_.resume_redirect_start(slot) + ds41::prefix_resume::kEncoderCone : 0;
    cap = L20Capture{};
    cap.piece = l20_store_.begin(slot, shape, static_cast<int32_t>(prompt_total_len), valid_from,
                                 [this](int32_t s) { return kv_pool_.slot_reset_epoch(s); });
    if (!cap.piece) return;
    cap.slot = slot;
    cap.epoch = kv_pool_.slot_reset_epoch(slot);
    l20_cap_ = &cap;
}

// The sliding-window KV of `m` consecutive rows of an encoder layer, right before the ring takes the last
// 128 of them. `mxfp8` (528 bytes per row) or `bf16` (512 values per row).
void Ds41Tp4Runtime::l20_tap_window(int layer, const int32_t* slot_ids, const int32_t* positions, int m,
                                    const uint8_t* mxfp8, const __nv_bfloat16* bf16) {
    L20Capture* const cap = l20_cap_;
    if (cap != nullptr && cap->kept != 0u) kept_tap(*cap, layer, slot_ids[0], positions[0], m, mxfp8, bf16);
    if (cap == nullptr || !cap->piece || layer >= kNumEncoderLayers || m < kSwaWindow || slot_ids[0] != cap->slot) return;
    const auto& p = *cap->piece;
    for (size_t i = 0; i < p.boundaries.size(); ++i) {
        const int row = p.boundaries[i] - kSwaWindow - positions[0];
        if (row < 0 || row + kSwaWindow > m) continue;
        cap->layers[i] |= 1u << layer; // on every rank, so that all ranks publish the same checkpoints
        if (p.owners[i] != weights_->rank()) continue;
        constexpr size_t kLayerElems = static_cast<size_t>(kSwaWindow) * kHeadDim;
        auto* dst = reinterpret_cast<__nv_bfloat16*>(d_l20_ckpt_ + p.window_off(static_cast<int32_t>(i))) +
                    static_cast<size_t>(layer) * kLayerElems;
        if (mxfp8 != nullptr) {
            ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(kSwaWindow + 7) / 8, 256, 0, stream_>>>(
                mxfp8 + static_cast<size_t>(row) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes, dst, kSwaWindow);
        } else if (cudaMemcpyAsync(dst, bf16 + static_cast<size_t>(row) * kHeadDim, kLayerElems * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            cap->copy_failed = true;
        }
    }
}

// The residual streams on entry to layer 20, with the GLP fold of direction 19 applied. d_h4_a_ holds row
// `positions - shape.start`.
bool Ds41Tp4Runtime::l20_capture_frontier(std::string* err_out) {
    L20Capture* const cap = l20_cap_;
    if (cap == nullptr || !cap->piece) return true;
    const auto& p = *cap->piece;
    for (int half = 0; half < 2; ++half) {
        const auto q = p.held(half, weights_->rank());
        if (q.rows() <= 0) continue;
        const size_t row = static_cast<size_t>(q.lo - p.range.shape.start), n = static_cast<size_t>(q.rows());
        const int32_t at = p.storage_row(half, weights_->rank(), q.lo);
        if (!check_cuda(cudaMemcpyAsync(d_l20_ckpt_ + p.h4_off(at), d_h4_a_ + row * kHcMult * kHiddenSize,
                                        n * ds41::l20_ckpt::kH4RowBytes, cudaMemcpyDeviceToDevice, stream_), "l20 ckpt h4", err_out) ||
            !check_cuda(cudaMemcpyAsync(d_l20_ckpt_ + p.pre_mix_off(at), d_pre_mix_a_ + row * kHcMult,
                                        n * ds41::l20_ckpt::kPreMixRowBytes, cudaMemcpyDeviceToDevice, stream_), "l20 ckpt pre_mix", err_out)) {
            return false;
        }
    }
    cap->frontier = true;
    return true;
}

// The chunk completed and the ring is fault free.
void Ds41Tp4Runtime::l20_publish_capture() {
    L20Capture* const cap = l20_cap_;
    if (cap != nullptr && cap->kept != 0u) kept_end_.end(cap->kept);
    if (cap == nullptr || !cap->piece) return;
    constexpr uint32_t kAllLayers = (1u << kNumEncoderLayers) - 1u;
    bool complete = cap->frontier && !cap->copy_failed;
    for (size_t i = 0; i < cap->piece->boundaries.size(); ++i) complete = complete && cap->layers[i] == kAllLayers;
    if (complete) {
        l20_store_.publish(cap->slot, cap->epoch, std::move(cap->piece));
    } else if (!l20_incomplete_logged_) {
        l20_incomplete_logged_ = true;
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L20_CKPT: a prefill path without capture ran, chunk at %d not kept\n",
                     weights_->rank(), cap->piece->range.shape.start);
    }
    cap->piece.reset();
}

bool Ds41Tp4Runtime::prepare_l20_resume(int slot_id, int donor_slot, int boundary, int prompt_len, std::string* err_out) {
    namespace l20 = ds41::l20_ckpt;
    l20_resume_ = l20::Resume{};
    auto refuse = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (!initialized_ || !l20_store_.ready() || slot_id < 0 || slot_id >= cfg_.max_slots ||
        donor_slot < 0 || donor_slot >= cfg_.max_slots || slot_id == donor_slot) {
        return refuse("Invalid runtime/slot in prepare_l20_resume");
    }
    if (boundary < l20::kGranule || boundary % l20::kGranule != 0 || prompt_len <= boundary || prompt_len > cfg_.max_model_len ||
        kv_pool_.slot_seq_len(slot_id) != boundary) {
        return refuse("Invalid boundary in prepare_l20_resume");
    }
    if (kv_pool_.has_active_fork() || prefill_parked_) return refuse("prepare_l20_resume with an active fork or a suspended chunk");
    for (int src = 0; src < kNumKvSources; ++src) {
        if (kv_pool_.slot_comp_len(slot_id, src) != boundary / kKvCompressRatios[src]) return refuse("comp_len mismatch in prepare_l20_resume");
    }
    auto_seed_overlapped_pending_ = false;
    if (async_ckpt_faulted_ || async_ckpt_fsm_.active) {
        if (!finish_pending_async_checkpoint(err_out)) return false;
    }
    if (!flush_and_sync_pending_dspark_window(err_out)) return false;

    const int from = std::min(boundary, std::max(0, prompt_len - l20::kTrapRows));
    if (boundary - from > cfg_.max_batch_tokens) return refuse("frontier exceeds max_batch_tokens in prepare_l20_resume");
    if (!l20_store_.lookup(donor_slot, kv_pool_.slot_reset_epoch(donor_slot), boundary, from, &l20_resume_.window, &l20_resume_.rows)) {
        return refuse("no checkpoint for this boundary in prepare_l20_resume");
    }

    // As after a reset: empty rings, no pending 2:1 row (the boundary is even), no DSpark window.
    auto check_vmm_cuda = [&](cudaError_t err, const char* what) -> bool {
        if (err == cudaSuccess) return true;
        mark_teardown_quarantined();
        return check_cuda(err, what, err_out);
    };
    const size_t ring_elems = static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim;
    const size_t carry_elems = static_cast<size_t>(3 * kHeadDim);
    if (!check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_win_ring() + static_cast<size_t>(slot_id) * ring_elems, 0,
                                        ring_elems * sizeof(uint16_t), stream_), "l20 resume zero ring") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_ckv() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                        carry_elems * sizeof(float), stream_), "l20 resume zero carry_ckv") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_cscore() + static_cast<size_t>(slot_id) * carry_elems, 0,
                                        carry_elems * sizeof(float), stream_), "l20 resume zero carry_cscore") ||
        !check_vmm_cuda(cudaMemsetAsync(kv_pool_.d_carry_pos() + static_cast<size_t>(slot_id) * 3u, 0xFF,
                                        3u * sizeof(int32_t), stream_), "l20 resume reset carry_pos") ||
        !check_vmm_cuda(cudaStreamSynchronize(stream_), "sync prepare_l20_resume")) {
        return false;
    }
    reset_dspark_window_slot(slot_id);
    l20_ckpt_inherit(slot_id, donor_slot, boundary);
    l20_resume_.slot = slot_id;
    l20_resume_.boundary = boundary;
    l20_resume_.from = from;
    l20_resume_.prompt_len = prompt_len;
    return true;
}

bool Ds41Tp4Runtime::run_l20_resume(int slot_id, std::string* err_out) {
    namespace l20 = ds41::l20_ckpt;
    l20::Resume rs = std::move(l20_resume_);
    l20_resume_ = l20::Resume{};
    if (rs.slot != slot_id || !rs.window) {
        if (err_out) *err_out = "run_l20_resume without prepare_l20_resume";
        return false;
    }
    if (!tp2_ws_claim(ds41::tp2_ws::kAllRows, err_out)) return false; // d_h4_a_ and d_h4_b_ are scratch below
    const Tp2WsPass ws_pass(*this, ds41::tp2_ws::kAllRows);
    const int R = weights_->rank();
    const int W = weights_->world_size();
    auto* const x = reinterpret_cast<uint8_t*>(d_h4_b_); // free between forwards
    auto copy = [&](void* dst, const void* src, size_t bytes, const char* what) {
        return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_), what, err_out);
    };

    // Build and validate the deterministic compact owner-run gather plan (identical on all ranks).
    const int M = rs.boundary - rs.from;
    const l20::GatherPlan plan = l20::build_gather_plan(rs.window, rs.rows, rs.boundary, rs.from, W);
    if (!plan.valid()) {
        if (err_out) *err_out = "run_l20_resume: invalid L20 gather plan (gap or owner mismatch)";
        return false;
    }

    const size_t ring_elems = static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim;
    auto* const dst_ring = reinterpret_cast<uint8_t*>(kv_pool_.d_win_ring() + static_cast<size_t>(slot_id) * ring_elems);
    auto* const dst_h4 = reinterpret_cast<uint8_t*>(d_h4_a_);
    auto* const dst_pm = reinterpret_cast<uint8_t*>(d_pre_mix_a_);
    const size_t scratch_bytes = static_cast<size_t>(cfg_.max_batch_tokens) * l20::kH4RowBytes;
    const int32_t owner = plan.window_owner;
    const int32_t wi = plan.window_index;

    auto pack_batch = [&](uint8_t* base, const l20::GatherBatch& batch) -> bool {
        uint8_t* h4_dst = base;
        uint8_t* pm_dst = base + batch.h4_bytes();
        size_t off_rows = 0u;
        for (const l20::GatherRun& run : batch.runs) {
            const auto& piece = *rs.rows[run.part_idx].piece;
            const size_t n = static_cast<size_t>(run.rows);
            if (!copy(h4_dst + off_rows * l20::kH4RowBytes,
                      d_l20_ckpt_ + piece.h4_off(run.src_storage_row),
                      n * l20::kH4RowBytes, "l20 resume pack h4") ||
                !copy(pm_dst + off_rows * l20::kPreMixRowBytes,
                      d_l20_ckpt_ + piece.pre_mix_off(run.src_storage_row),
                      n * l20::kPreMixRowBytes, "l20 resume pack pre_mix")) {
                return false;
            }
            off_rows += n;
        }
        return true;
    };
    auto unpack_batch = [&](const uint8_t* base, const l20::GatherBatch& batch) -> bool {
        const uint8_t* h4_src = base;
        const uint8_t* pm_src = base + batch.h4_bytes();
        size_t off_rows = 0u;
        for (const l20::GatherRun& run : batch.runs) {
            const size_t n = static_cast<size_t>(run.rows);
            const size_t to = static_cast<size_t>(run.dst_row);
            if (!copy(dst_h4 + to * l20::kH4RowBytes,
                      h4_src + off_rows * l20::kH4RowBytes,
                      n * l20::kH4RowBytes, "l20 resume unpack h4") ||
                !copy(dst_pm + to * l20::kPreMixRowBytes,
                      pm_src + off_rows * l20::kPreMixRowBytes,
                      n * l20::kPreMixRowBytes, "l20 resume unpack pre_mix")) {
                return false;
            }
            off_rows += n;
        }
        return true;
    };

    if (!tp_policy_.uses_rdma) {
        // Single-rank local copy (no collective needed).
        if (!copy(dst_ring, d_l20_ckpt_ + rs.window->window_off(wi), l20::kWindowBytes, "l20 resume ring")) return false;
        for (const l20::GatherRun& run : plan.owners[0].runs) {
            const auto& piece = *rs.rows[run.part_idx].piece;
            const size_t n = static_cast<size_t>(run.rows);
            const size_t to = static_cast<size_t>(run.dst_row);
            if (!copy(dst_h4 + to * l20::kH4RowBytes,
                      d_l20_ckpt_ + piece.h4_off(run.src_storage_row),
                      n * l20::kH4RowBytes, "l20 resume local h4") ||
                !copy(dst_pm + to * l20::kPreMixRowBytes,
                      d_l20_ckpt_ + piece.pre_mix_off(run.src_storage_row),
                      n * l20::kPreMixRowBytes, "l20 resume local pre_mix")) {
                return false;
            }
        }
    } else if (comm_.broadcast_bytes) {
        // Compact owner-run broadcast path: each owner rank broadcasts ONLY its actual held
        // frontier runs (plus the 2.5 MiB window on window_owner). Zero padding, zero transfers
        // for ranks holding 0 rows and no window.
        const auto& w_plan = plan.owners[static_cast<size_t>(owner)];
        const bool piggyback_window = (w_plan.total_bytes() <= scratch_bytes);
        if (!piggyback_window) {
            if (l20::kWindowBytes > scratch_bytes) {
                if (err_out) *err_out = "run_l20_resume: scratch smaller than kWindowBytes";
                return false;
            }
            if (R == owner && !copy(x, d_l20_ckpt_ + rs.window->window_off(wi), l20::kWindowBytes, "l20 resume window")) return false;
            if (!comm_.broadcast_bytes(owner, x, l20::kWindowBytes, stream_, comm_seq_++)) {
                if (err_out) *err_out = "run_l20_resume: broadcast_bytes window failed";
                return false;
            }
            if (!copy(dst_ring, x, l20::kWindowBytes, "l20 resume ring")) return false;
        }
        const int32_t max_bcast_rows = static_cast<int32_t>(std::max<size_t>(1u, scratch_bytes / l20::kFrontierRowBytes));
        for (int r = 0; r < W; ++r) {
            const auto& op = plan.owners[static_cast<size_t>(r)];
            const bool send_win = piggyback_window && op.has_window;
            if (!send_win && op.total_rows == 0) continue;
            if (send_win) {
                l20::GatherBatch single{op.total_rows, op.runs};
                const size_t total_b = l20::kWindowBytes + single.total_bytes();
                if (R == r) {
                    if (!copy(x, d_l20_ckpt_ + rs.window->window_off(wi), l20::kWindowBytes, "l20 resume window") ||
                        !pack_batch(x + l20::kWindowBytes, single)) {
                        return false;
                    }
                }
                if (!comm_.broadcast_bytes(r, x, total_b, stream_, comm_seq_++)) {
                    if (err_out) *err_out = "run_l20_resume: broadcast_bytes owner bundle failed";
                    return false;
                }
                if (!copy(dst_ring, x, l20::kWindowBytes, "l20 resume ring") ||
                    !unpack_batch(x + l20::kWindowBytes, single)) {
                    return false;
                }
                continue;
            }
            const auto batches = l20::slice_owner_runs(op.runs, max_bcast_rows);
            for (const l20::GatherBatch& batch : batches) {
                if (R == r && !pack_batch(x, batch)) return false;
                if (!comm_.broadcast_bytes(r, x, batch.total_bytes(), stream_, comm_seq_++)) {
                    if (err_out) *err_out = "run_l20_resume: broadcast_bytes frontier failed";
                    return false;
                }
                if (!unpack_batch(x, batch)) return false;
            }
        }
    } else {
        // Fallback when broadcast_bytes is not wired (e.g. host/mock rigs):
        // 1. window(boundary)
        if (R == owner && !copy(x + static_cast<size_t>(R) * l20::kWindowBytes, d_l20_ckpt_ + rs.window->window_off(wi), l20::kWindowBytes, "l20 resume window")) return false;
        if (!run_sp_allgather_bytes(x + static_cast<size_t>(R) * l20::kWindowBytes, x, l20::kWindowBytes, stream_, err_out)) return false;
        if (!copy(dst_ring, x + static_cast<size_t>(owner) * l20::kWindowBytes, l20::kWindowBytes, "l20 resume ring")) return false;

        // 2. Coalesced per-rank frontier gather (merges all pieces, halves, H4 + pre_mix per rank).
        const int32_t max_q_rows = static_cast<int32_t>(
            std::max<size_t>(1u, (scratch_bytes / static_cast<size_t>(W)) / l20::kFrontierRowBytes));
        std::array<std::vector<l20::GatherBatch>, kWorldSize> per_rank_batches{};
        size_t n_rounds = 0u;
        for (int r = 0; r < W; ++r) {
            per_rank_batches[static_cast<size_t>(r)] = l20::slice_owner_runs(plan.owners[static_cast<size_t>(r)].runs, max_q_rows);
            n_rounds = std::max(n_rounds, per_rank_batches[static_cast<size_t>(r)].size());
        }
        for (size_t ri = 0u; ri < n_rounds; ++ri) {
            int32_t round_rows = 0;
            for (int r = 0; r < W; ++r) {
                if (ri < per_rank_batches[static_cast<size_t>(r)].size()) {
                    round_rows = std::max(round_rows, per_rank_batches[static_cast<size_t>(r)][ri].total_rows);
                }
            }
            if (round_rows <= 0) continue;
            const size_t qb = static_cast<size_t>(round_rows) * l20::kFrontierRowBytes;
            if (ri < per_rank_batches[static_cast<size_t>(R)].size()) {
                if (!pack_batch(x + static_cast<size_t>(R) * qb, per_rank_batches[static_cast<size_t>(R)][ri])) return false;
            }
            if (!run_sp_allgather_bytes(x + static_cast<size_t>(R) * qb, x, qb, stream_, err_out)) return false;
            for (int r = 0; r < W; ++r) {
                if (ri < per_rank_batches[static_cast<size_t>(r)].size()) {
                    if (!unpack_batch(x + static_cast<size_t>(r) * qb, per_rank_batches[static_cast<size_t>(r)][ri])) return false;
                }
            }
        }
    }

    // 3. Layers 20..39 on those rows, as a chunk of the new prompt that ends at the boundary.
    if (M > 0) {
        std::vector<int32_t> slots(static_cast<size_t>(M), slot_id), tokens(static_cast<size_t>(M), 0), positions(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) positions[static_cast<size_t>(i)] = rs.from + i;
        ForwardOutput fo{};
        fo.skip_lm_head = true;
        l20_frontier_active_ = true;
        struct FrontierGuard {
            bool& flag;
            ~FrontierGuard() noexcept { flag = false; }
        } frontier_guard{l20_frontier_active_};
        return forward_tokens(slots.data(), tokens.data(), positions.data(), M, nullptr, &fo, nullptr, nullptr, err_out,
                              static_cast<uint32_t>(rs.prompt_len));
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "sync run_l20_resume", err_out)) {
        mark_teardown_quarantined();
        return false;
    }
    if (comm_.check_fault && !comm_.check_fault()) {
        if (err_out) *err_out = "TP4 comm/ring fault detected in run_l20_resume";
        return false;
    }
    return true;
}
