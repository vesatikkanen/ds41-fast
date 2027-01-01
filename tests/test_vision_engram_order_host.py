"""On shared links a compact gather must follow both picture votes."""
from pathlib import Path

engine = Path(__file__).resolve().parents[1] / "src/engine"
root = (engine / "12_step_tp4.cuh").read_text()
worker = (engine / "11_worker_step.cuh").read_text()
store = (engine / "07_engram_store.cuh").read_text()


def ordered(source, *items):
    for item in items:
        _, found, source = source.partition(item)
        if not found:
            return False
    return True


def safe(root, worker, store):
    return (root.count("start_reads();") == 2
            and worker.count("start_prefetch_for_batch(") == 1
            and ordered(root, "reads_behind_vote = cur_vis_class && engine->cluster.is_active()",
                    "if (!reads_behind_vote) start_reads();", "broadcast_vision_chunk_roce_meta(",
                    "late_command_vote_locked(engine)", "ring_bcast_root0_bytes(",
                    "broadcast_forward(", "late_command_vote_locked(engine)",
                    "if (reads_behind_vote) start_reads();")
            and ordered(worker, "late_command_vote_locked(engine)", "ring_bcast_root0_bytes(",
                        "expected_vis_is_roce = engine->worker_staged_vis_is_roce",
                        "late_command_vote_locked(engine)", "start_prefetch_for_batch(")
            and ordered(store, "void launch_armed_lookahead_now()", "pf_async_roce_ = false;",
                        "pf_decode_compact_ = la_decode_compact;"))


assert safe(root, worker, store)
assert not safe(root.replace("if (!reads_behind_vote) ", ""), worker, store)
assert not safe(root, "start_prefetch_for_batch();" + worker, store)
assert not safe(root, worker.replace("late_command_vote_locked(engine)", "true"), store)
assert not safe(root, worker, store.replace("pf_async_roce_ = false;", "pf_async_roce_ = true;"))
print("PASS picture votes before compact Engram exchange")
