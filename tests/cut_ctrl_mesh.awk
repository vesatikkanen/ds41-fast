# Cuts the control-channel code out of src/engine/06_cluster_mesh.cuh, which needs CUDA as a whole, so that
# tests/test_prefill_ctrl_host.cpp and tests/test_ring_fault_latch_host.cpp run the code that ships and not a copy.
#   -v part=methods   members of ClusterMesh: channel state, send, CMD_FORWARD encoder, validation, worker poll loop
#   -v part=forward   the CMD_FORWARD branch of parse_ctrl_cmd_body()
#   -v part=masked    its CMD_GRAMMAR_MASK branch
#   -v part=late      its branches for a picture, a shared encode and the log probabilities of a prompt
#   -v part=epoch     whether rank 0 has an unfinished command
#   -v part=vote      late_command_vote_locked() of src/engine/10_step_common.cuh
#   -v part=acks      wait_vision_encode_acks()
#   -v part=evict     broadcast_evict_parked() and broadcast_reset_slot()
#   -v part=rollback  the reset and the eviction of a slot with their votes, and the end of a session, of src/engine/10_step_common.cuh
#   -v part=slot      from the submit in src/engine/14_c_api.cuh: the guard of the slot,
#   -v part=replies   the guard of replies that workers owe,
#   -v part=encode    a shared encode from the command to the last reply
#   -v part=oom       and what follows std::bad_alloc
#   -v part=fault     members of ClusterMesh that poison the mesh
#   -v part=async     whether the Engram thread may exchange the rows of a short chunk over the host links
# Fails if a piece is missing, for example after a rename.
part == "methods" && /^    bool rdma_ctrl_links_ready\(\) const/   { on = 1; ++cuts }
part == "methods" && /^    \/\/ Largest command that fits one RDMA/ { on = 0 }
part == "methods" && /^    void log_ctrl_send_failure\(/          { on = 1; ++cuts }
part == "methods" && /^    int num_workers\(\)/                    { on = 0 }
part == "methods" && /^    bool broadcast_ctrl_packet\(/           { on = 1; ++cuts }
part == "methods" && /^    \/\/ Control-Plane Coalescing/ { on = 0 }
part == "methods" && /^    bool broadcast_forward\(/               { on = 1; ++cuts }
part == "methods" && /^    bool broadcast_draft_dspark\(/          { on = 0 }
part == "methods" && /^    bool broadcast_prompt_logprobs\(/       { on = 1; ++cuts }
part == "methods" && /^    bool broadcast_block_verify\(/          { on = 0 }
part == "methods" && /^    bool broadcast_vision_chunk\(/ { on = 1; ++cuts } # and broadcast_vision_encode()
part == "methods" && /^    \/\/ DS41_VISION_DP: announce the image batch/ { on = 0 }
part == "methods" && /^    bool broadcast_vision_chunk_roce_meta\(/ { on = 1; ++cuts }
part == "methods" && /^#if defined\(DS41_RING_HAS_BCAST_ROOT0_BYTES\)/ { on = 0 }
part == "methods" && /^    bool broadcast_masked_rows\(/          { on = 1; ++cuts }
part == "methods" && /^    const std::vector<uint32_t>& last_worker_vis_positions\(/ { on = 0 }
part == "methods" && /^    static bool valid_ctrl_slot_id\(/       { on = 1; ++cuts }
part == "methods" && /^    \/\/ Shared command deserializer/       { on = 0 }
part == "methods" && /^    WorkerPollStatus worker_poll_cmd\(/     { on = 1; ++cuts }
part == "methods" && /^    bool shutdown_and_close\(/              { on = 0 }
part == "forward" && /^        if \(hdr\.op == CMD_FORWARD\) \{/    { on = 1; ++cuts }
part == "forward" && /^        if \(hdr\.op == CMD_BLOCK_VERIFY\) \{/ { on = 0 }
part == "masked" && /^        if \(hdr\.op == CMD_GRAMMAR_MASK\) \{/ { on = 1; ++cuts }
part == "masked" && /^        poisoned_ = true;/                 { on = 0 }
part == "late" && /^        if \(hdr\.op == CMD_PROMPT_LOGPROBS\) \{/ { on = 1; ++cuts }
part == "late" && /^        if \(hdr\.op == CMD_DSPARK_FORK_CONT\) \{/ { on = 0 }
part == "late" && /^        if \(hdr\.op == CMD_VISION_CHUNK\) \{/ { on = 1; ++cuts }
part == "late" && /^        if \(hdr\.op == CMD_VISION_ENCODE_DP\) \{/ { on = 0 }
part == "epoch" && /^    uint64_t ctrl_broadcast_epoch\(\)/ { on = 1; ++cuts }
part == "epoch" && /^    void preallocate_kv_vmm_buffers\(/ { on = 0 }
part == "vote" && /^inline bool late_command_vote_locked\(/ { on = 1; ++cuts }
part == "vote" && /^\/\/ Every rank, behind its own part of an eviction/ { on = 0 }
part == "acks" && /^    bool wait_vision_encode_acks\(/ { on = 1; ++cuts }
part == "acks" && /^    \/\/ P1-1: Coordinated abort/ { on = 0 }
part == "evict" && /^    bool broadcast_evict_parked\($/ { on = 1; ++cuts }
part == "evict" && /^    uint32_t last_worker_evict_vmm_tx_id\(/ { on = 0 }
part == "evict" && /^    bool broadcast_reset_slot\(/ { on = 1; ++cuts }
part == "evict" && /^    \/\/ DS41_PREFILL_SLICE: continue the suspended/ { on = 0 }
part == "rollback" && /^inline void latch_kv_vmm_fatal_locked\(.*\{$/ { on = 1; ++cuts }
part == "rollback" && /^inline uint8_t kv_vmm_local_pressure_flag\(/ { on = 0 }
part == "rollback" && /^inline bool reset_slot_local_locked\(/ { on = 1; ++cuts }
part == "rollback" && /^inline bool reset_slot_lockstep_locked\(/ { on = 0 }
part == "rollback" && /^inline bool reset_slot_verified_lockstep_locked\(/ { on = 1; ++cuts }
part == "rollback" && /^\/\/ Chunk-class thresholds for the gate/ { on = 0 }
part == "rollback" && /^struct KvVmmRing \{/ { on = 1; ++cuts }
part == "rollback" && /^\/\/ Every rank has a command that may go over TCP/ { on = 0 }
part == "rollback" && /^inline bool kv_vmm_evict_vote_locked\(/ { on = 1; ++cuts }
part == "rollback" && /^\/\/ Verified all-rank parked-slot eviction/ { on = 0 }
part == "slot" && /^        struct SlotRollbackGuard \{/ { on = 1; ++cuts }
part == "slot" && /^        auto fail_with_rollback = / { on = 0 }
part == "replies" && /^                struct VisRepliesPending \{/ { on = 1; ++cuts }
part == "replies" && /^                auto sync_vis_before_fail = / { on = 0 }
part == "encode" && /^                        const uint32_t enc_seq = engine->alloc_vision_chunk_seq\(\);/ { on = 1; ++cuts }
part == "encode" && /^                    \} else/ { on = 0 }
part == "oom" && /^            \/\/ Only escalate to terminal fatal if/ { on = 1; ++cuts }
part == "oom" && /^        \} catch \(\.\.\.\) \{/ { on = 0 }
part == "fault" && /^    void abort_after_vision_fault\(\)/        { on = 1; ++cuts }
part == "fault" && /^    \/\/ WH-10: Control-plane metadata/       { on = 0 }
part == "fault" && /^    void quiesce_and_poison_ring\(\)/         { on = 1; ++cuts }
part == "fault" && /^    void record_ring_pending_stream\(/       { on = 0 }
part == "async" && /^    bool can_async_engram_roce\(/ { on = 1; ++cuts }
part == "async" && /^    \/\/ True iff ALL prefill GPU collectives/ { on = 0 }
on { print }
END { if (on || cuts != (part == "methods" ? 10 : part == "rollback" ? 5 : part == "fault" || part == "late" || part == "evict" ? 2 : 1)) { print "cut_ctrl_mesh.awk: piece missing" > "/dev/stderr"; exit 1 } }
