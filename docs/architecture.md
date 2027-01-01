# ds41-fast Architecture

`ds41-fast` is a C++/CUDA engine (`libds41_fast.so`) and a Rust server (`ds41-serve`) for **DeepSeek-V4.1-Flash-1214** on **one to four NVIDIA DGX Sparks**. One code base serves every number of Sparks.

- **Transport:** 200G RoCE between the ConnectX-7 cards. Four Sparks use a [switch](tp4.md) or a [ring of cables](switchless-ring.md), three a [ring or a switch](tp3.md), two [one cable](tp2.md).
- **Weights:** three and four Sparks hold all experts in RAM. [One](tp1.md) and [two](tp2.md) keep the most used experts there and read the others from the SSD ([details](one-and-two-sparks-details.md)).
- **APIs:** OpenAI Chat Completions and Responses, Anthropic Messages, all with streaming ([running.md](running.md)).

## Where things are

| Directory | What is in it |
| :--- | :--- |
| `front/` | The server in Rust: HTTP, prompt format, tokenizer, streaming, image decoding |
| `src/engine/` | The engine behind the C interface: requests, scheduler, control messages between the ranks, Engram reads. The files are numbered in the order in which `ds41_engine.cu` includes them |
| `src/runtime/` | The model on the GPU: loading, attention, experts, drafts, verification. The same order in `ds41_tp4_runtime.cu` |
| `src/*.cpp`, `src/*.cu` | Separate parts: RDMA, reads from the SSD, sorted memory pages, GLP, a mock engine for tests of the server |
| `include/` | Kernels (`.cuh`) and host code (`.hpp`), one file for each mechanism. `ds41_tp2_*` and `ds41_tp1_*` are for one and two Sparks |
| `vision/` | Image encoder |
| `pack/` | Turns the checkpoint into a pack for one to four Sparks |
| `scripts/` | Start, stop, example settings, checks of a node |
| `tests/` | `*_host` tests need a compiler and sometimes Python, `*_gpu` tests one GB10. `make test-host` runs all host tests |
| `kernels/` | Kernels that the engine includes, and reference kernels for tests |
| `sim/`, `tools/` | The offline simulator, tools for measurements and training |

## 1. Hardware & Model Invariants

| Parameter | Value | Impact on Engine Design |
| :--- | ---: | :--- |
| Nodes / TP | `1` to `4` | Four: every rank reaches the others in one hop over a switch, or over a ring with a cut-through relay to the opposite rank ([switchless-ring.md](switchless-ring.md)). |
| Sustained / Peak DRAM BW | `235` / `273 GB/s` per rank | Single-stream decode is memory-bandwidth bound (~6.2–7.4 GB/rank at 6 rows). |
| GPU Clock Cap | `2200 MHz` | All roofline models and simulator anchors are calibrated at 2200 MHz. |
| Layers | `40` (`20` CED enc + `20` dec) | Prefill activates 8B; decode activates 16B. |
| Routed Experts | `384` (top-6, `I/rank = 576`) | Native MXFP4 `e2m1` + `ue8m0` per-32 scales (`4.70 MB` / expert / rank), executed via warp-level `sm_121a` `mma.sync.aligned.kind::mxf8f6f4` instructions. |
| KV Sources / Compression | Layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` | `890 B/tok/rank`; 20M-token shared packed-FP4 KV pool across 64 request slots (up to 1M context). 2:1 compression requires pending odd-token carry on rollback. |
| SWA Window | `128` tokens | Bounded sliding-window replay on partial accept and prefix reuse. |
| Engram | Layers `[1, 14]`, `~203 GB` FP8 | Raw Linux `io_uring READ_FIXED` draft-time prefetch + background NVMe APST keepalive + deterministic 2-tier RAM hot cache (default `8 GiB/rank`, up to `24 GiB/rank`). |
| DSpark (`mtp.0/1/2`) | `3` layers, `128` experts (top-3), `block=5` | Bidirectional intra-block attention; drafts through the LM head of the main model (INT8, or 4-bit on one and two Sparks), Dinkelbach Adaptive-K, and routing-aware renewal tree. |
| Vision (`--vision`) | `32`-layer BF16 ViT + `3×3` aligner | Zero-copy binding of all 266 BF16 vision tensors from `rank0.ds41` (`0 MiB` extra weight RAM, `211.3 MiB` workspace), learned span delimiters, Engram image-boundary masking, and `bias_vl` MoE routing ([vision.md](vision.md)). |

### Four ranks and three ranks

The table above describes TP4. What changes with three ranks:

| Per rank | TP4 | TP3 |
| :--- | :--- | :--- |
| Attention heads | 16 on every rank | 24, 24 and 16 |
| Vocabulary rows | 32,320 on every rank | 43,104, 43,104 and 43,072 |
| Expert width `I/rank` | 576 | 768 |
| Order of partial sums (FP32) | `(r0 + r1) + (r2 + r3)` | `(r0 + r1) + r2` |
| Peers | One switched port for all three, or the four-node ring | One direct cable per peer, or one switched port for both |

[`ds41_tp_layout.hpp`](../include/ds41_tp_layout.hpp) computes these shares in the engine. The packer cuts the weights the same way, and a pack for another number of ranks is refused.

## 2. Zero-ULP Determinism & Safety Contract

1. **Canonical Top-K:** Both the MoE router (`sqrt(softplus)`, `routed_scaling=1.5`, top-6) and CSA2 sparse indexer break equal-value ties strictly by ascending index.
2. **Row- & Rank-Independent Reduction:** MoE expert combine sums routed experts in ascending expert-ID order (never atomic race order), and collectives sum partials in a fixed rank order (table above) in FP32, using CUDA-graph-safe segmented steps with host-coordinated RDMA boundaries. Wide (`M > 1`) and narrow (`M = 1`) decode paths execute identical per-row reduction trees.
3. **Rank-Invariant Scheduler & Startup Agreement:** Every batch plan, row allocation, fixed even long-prompt prefill chunking, KV page reclaim, and LRU eviction is computed identically across all ranks using deterministic `(request_id, slot_id, node_id)` tie-breakers. At launch, all ranks exchange a protocol digest (revision 31) covering runtime, transport, vision, and opt-in kernel flags and refuse to start on mismatch.
4. **Exact FP64 Philox4x32 Gumbel-Max Sampler:** Uses 52-bit `u in [2^-53, 1 - 2^-53]` clamped strictly away from `0` and `1` so `-log(-log(u))` never overflows at `top_p = 1.0`, with deterministic `O(V)` `top_k` selection across ARM64 and x86_64.
5. **KV 2:1 Compression Pending-Carry Rollback & Prefix Reuse:**
   - Layers `2, 8, 14` emit one compressed KV slot per 2 committed tokens (`ratio = 2`).
   - A speculative verify step accepting an odd number of tokens retains `pending_carry = 1` (exact uncompressed residual hidden/KV state).
   - Every rollback enforces `lineage_gen_id` matching and restores `(committed_pos, compressed_len, pending_carry, swa_ring_head)`. Cached prefix reuse (`DS41_PREFIX_PARK`, including cross-modal image conversations under `DS41_PREFIX_XMODAL`) replays odd-boundary transitions through the identical path.
6. **Exact UE8M0 Scales & Higham-Certified Pruning:**
   - UE8M0 `exp_byte == 0` decodes to `2^-127` (`0x00400000`, never `0.0`); `exp_byte == 255` is the NaN sentinel (`0.0`).
   - Hybrid 1-bit (`22 B`) / 2-bit (`42 B`) / raw (`161 B`) scale encoding covers 100% of audited `1214` routed expert rows at `span <= 3`, reducing scale storage to ~15–17.5% with zero precision loss.
   - Certified CSA2 sub-page pruning uses Higham's FP32 dot cancellation bound $\gamma_D \sum |q_d| \max |k_d|$, outward rounding of `radius`/`q_norm`, GPU-matched dot order, and a `finalized` guard so open streaming sub-pages are never pruned.
7. **Numerical Quarantine:** Requests whose hidden state, KV cache, or logits encounter NaN or Inf terminate with a typed `numerical_fault` error, reset their slot on all ranks without parking or sharing state, and leave all other concurrent requests unaffected. KV state is checked when it is stored, not when it is read ([limits](running.md#numerical-faults)).

## 3. Simulator-Gated Design Decisions

Optimizations enter the GPU critical path only when `sim/ds41sim` (calibrated within `±5%` across 12 measured anchors) and GB10 hardware verification confirm a net win without violating lossless output or determinism. See [design-notes.md](design-notes.md) for the full technical rationale.

| Feature / Candidate | Verdict | Summary |
| :--- | :--- | :--- |
| **Hybrid 1b/2b UE8M0 Expert Scale Codes** | **KEEP** | `100%` of audited rows have `span <= 3`; cuts scale footprint to ~15–17.5% at `0 ULP`. |
| **Grace-CPU O(1) Skeleton SAM + Gated Prose Fork** | **REMOVED** | The simulator said keep. On real answers about 1 in 6 of its drafts was right, less than their rows cost. Disabled across all 1–4 Sparks. |
| **Certified CSA2 Sub-Page Pruning (Higham)** | **KEEP** | Exact `0/512` diffs with long-context indexer pruning on layers 2, 8 and 14 (`DS41_LONGCTX_CERT_PRUNE=1`). |
| **Confidence-Scored Row Alloc & Interleaved Short Prefill** | **KEEP** | Raises concurrent aggregate decode and cuts short-prompt TTFT under load. |
| **Draft-Time `io_uring` Engram Prefetch + APST Keepalive** | **KEEP** | Hides Layer-1 NVMe stall behind DSpark drafting and prevents NVMe idle-power spikes. |
| **Bidirectional 2-Branch DSpark SpecTree** | **REJECTED** | Second full bidirectional DSpark pass (~3.1 ms) outweighs prose acceptance gain. |
| **Z2B-MXFP8 Dense Bit-Plane Compression** | **REJECTED** | Unpack cost exceeds DRAM savings at GB10's 2200 MHz clock cap. |
| **Lossy `--turbo` Modes / W6A8 Drafter Layers** | **EXCLUDED** | Violates lossless weight fidelity or degrades speculative acceptance. |
| **RDMA Doorbells Rung by the GPU** | **EXCLUDED** | Known GB10 hard-reset hazard. The host posts every transfer; the GPU only polls flags in memory. |
