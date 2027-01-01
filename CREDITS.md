# Credits & Acknowledgments

`ds41-fast` is an independent engine in C++17, CUDA, `libibverbs` and Rust. It builds on the open weights, research, code and bug reports of the people below. Unless an entry says otherwise, their techniques were reimplemented here. Source file headers give the details.

## Models & Platform

- **DeepSeek AI** ([`DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)): model weights, architecture, tokenizer and DSML chat encoding. The weights are not distributed here.
- **DeepSeek open-source libraries** (MIT): DeepGEMM (router top-6 selection), TileKernels (Engram gate weights), DeepInfer (confidence-scheduled verification) and [DeepSelect](https://github.com/deepseek-ai/DeepSelect) (© 2025 DeepSeek, early candidate filtering).
- **NVIDIA** ([DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/)): the GB10 platform, CUDA and the ConnectX-7 RoCE stack.
- **NVIDIA and Local Inference Lab contributors** ([`hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference), [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes), Apache-2.0): Python-free Rust serving on GB10, the Engram row cache design and packed short prefill.

## DGX Spark Community

- **Andy Shu** (`@blaesus`; [`dsgb10`](https://github.com/blaesus/dsgb10), [`dsgx10`](https://github.com/blaesus/dsgx10), MIT): pioneered framework-free C++/CUDA serving of this model on four Sparks. Inspired the engine structure, RoCE ring collectives, memory layout and short-prefill router tiles.
- **Patrick Moorhead** (`@Picom-code`; [`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4), MIT): multi-user concurrency, 1M context, wide-step batching, copy drafting and exact batch invariance. The published kernel timings calibrate the offline simulator.
- **MiaAI-Lab, four Sparks** ([`4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), MIT): paced L2 prefetch, early first tokens, rank-sharded mHC, the NVMe session store, prefill kernel scheduling and request safeguards. `@habituallyidle` contributed interruptible prefill, and `@coderb` memory-pressure metrics.
- **MiaAI-Lab, two Sparks** ([`2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), Apache-2.0): sparse-index skipping, lockless RDMA verbs, L2 cache hints, NVMe keepalive, idle vision unloading and operational guardrails. Thanks to `@hackenschere`, `@krunkosaurus`, `@hecisaza`, `@making`, `@JesstLe`, `@ldenaeyer`, `@NguyenPhan2810`, `@nuk3s`, `@lxman` and Michael Jordan.
- **`bertholomus`** ([`TensorFold`](https://github.com/bertholomus/TensorFold)) and **`sudoingX`** ([`dgx-spark-deepseek-v41`](https://github.com/sudoingX/dgx-spark-deepseek-v41)): the paced one-block prefetch that MiaAI-Lab's prefetch builds on.
- **Christopher Owen** (`@christopherowen`; [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f), [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`dgx-spark-memory-saver`](https://github.com/christopherowen/dgx-spark-memory-saver), [`spark-ds41f-rattle`](https://github.com/christopherowen/spark-ds41f-rattle), Apache-2.0):
  - Contributed the switchless ring transport (PR #6), a shared-expert parity fix (PR #7), the three-node ring (PR #49), the opt-in `DS41_MHC_FIRST` cache (PR #148) and dozens of detailed bug reports.
  - The use of GB10 display memory for weights is adapted from `spark-ds41f` (Apache-2.0).
  - Inspired many one- and two-Spark offload and memory designs, prefill/decode interleaving, RoCE fault attribution and numerical quarantine.
- **Jason** ([`@jasonchen18616`](https://github.com/jasonchen18616); [`dsgb10`](https://github.com/jasonchen18616/dsgb10), MIT): the Responses API history model, streaming tool calls, image prefix reuse and feature cache, and scheduling of long cold prompts next to active chats.
- **`@tu95` and `@kaka86mm`** ([`sparking`](https://github.com/tu95/sparking), MIT): RoCE ring safety checks, short-prefill router scheduling, Engram cache release under memory pressure, streaming weight verification and RoCEv2 GID validation.
- **`@SvangenStudios`** ([`pico-dgx-ds4#10`](https://github.com/Picom-code/pico-dgx-ds4/pull/10), MIT): per-device RoCEv2 GID auto-selection.
- **Carsen Klock** (`@metaspartan`; [`RAD`](https://github.com/metaspartan/RAD), MIT): multi-user speculative budget allocation, prefill/decode interleaving, Gumbel-Max coupling and attention kernel dispatch ideas.
- **Ash Hart** (`@ashhart`; [`TensorFold`](https://github.com/ashhart/TensorFold), Apache-2.0): CUDA graph capture recovery, idle RDMA proxy naps and `io_uring` storage safeguards.
- **Robert Hattala** (Random Llama Software, LLC; [`dgx-spark-dsv41-1000gbs-recipe`](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe), [`spark-1000gbs-moe`](https://github.com/random-llama/spark-1000gbs-moe), Apache-2.0): forced suffix replay, RDMA proxy core pinning and a published catalog of negative results on GB10.
- **`@nickharris808`** ([`certhead`](https://github.com/nickharris808/certhead)): error-bounded low-precision LM-head screening with exact rescoring.
- **Matt Suiche** ([`weightless`](https://github.com/msuiche/weightless)): the GLP (GGUF Layer Projection) steering format and specification.
- **Cohorra** ([`cohorra-ds41-fast`](https://github.com/Cohorra/cohorra-ds41-fast), MIT, © 2026 Cohorra): showed the value of a smaller draft vocabulary and tuned L2 prefetch on four Sparks. No code copied.

## Contributors & Testers

- **Pull requests:** Martin Monperrus (`@monperrus`, tool markup fix, #62; `/v1/responses` tool namespaces, #100), Julien Malka (`@JulienMalka`, grouped 64K+ decode indexer split, #82; reasoning token usage, #83), Adam Lau (`@we11adam`, cuBLAS version crash, #85), `@trevtravtrev` (WebP images, #86), `@sntcodes` (streaming-pause and prefix-edit benchmarks, #91, #92; opt-in rank phase timing, #93; per-minute usage log, #94; `prompt_logprobs` token count, #97; GCC 13 host-test fix, `/metrics` prompt-scoring gauges and benchmark tooling, #135–#140), `@l1m3syc` (TP=2 automatic expert-sizing headroom, #142), `@Muwahhidun` (opt-in waitlist under temporary KV pressure, #147) and Scott Jordan (`@SpaceshipCreative`, switched TP=4 dual-rail RoCE verification docs, #151).
- **Reports, requests and testing:** `@wyiky` (#51), `@seth586` (#54), `@pedrib` (#59), `@zhengzhanpeng` (#61) and `@FedotCompot` (#63), `@Muwahhidun` (#78, #79, #80, #127), `@trevtravtrev` (#77, #84, #87) and `@analyserxyz` (#125).

## Research & Data

- **[DFlash](https://github.com/z-lab/dflash) / DSpark**: block-diffusion speculative drafting, the basis of the model's draft head.
- **SpecInfer** (Miao et al.): tree speculative decoding and distribution-preserving rejection sampling.
- **Philox4x32-10** (Salmon et al., SC11): the counter-based random generator behind reproducible sampling.
- **[Arditi et al.](https://arxiv.org/abs/2406.11717)**: directional ablation, the basis of GLP steering.
- **[Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)** (CC BY-SA 3.0): 141 questions used to fit sampled drafting parameters. None of its text is in this repository.

## Libraries & Licenses

- **[libwebp](https://github.com/webmproject/libwebp)** (© 2010 Google Inc., BSD-3-Clause with a patent grant: [`webpdec.LICENSE`](front/img/vendor/webpdec.LICENSE), [`webpdec.PATENTS`](front/img/vendor/webpdec.PATENTS)): vendored WebP decoder, joined into one file with the `webpdec.h` project's `amalgamate.py`.
- **`stb_image.h`** (Sean Barrett, [`nothings/stb`](https://github.com/nothings/stb), public domain): vendored PNG and JPEG decoder.
- **Linux `rdma-core`** (`libibverbs`): RoCEv2 RDMA transport.
