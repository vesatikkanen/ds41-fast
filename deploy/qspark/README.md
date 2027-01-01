# qspark ring deployment (switchless 4x DGX Spark)

This directory holds the deployment files for the **qspark01-04** switchless ring. They are
additive: the upstream `scripts/cluster_4x_start.sh` / `cluster_4x_stop.sh` launcher is used
unchanged, and the stock switched transport remains the default unless `DS41_SPARKNET_MAP` is set.

## Ring

| Rank | Host | Management IP | Ring links (domain 0 / domain 1) |
| ---: | :--- | :--- | :--- |
| 0 | `qspark01` | `192.168.2.101` | `f0` -> `10.112.80.1/24`, `10.112.81.1/24` | `f1` <- `10.141.80.2/24`, `10.141.81.2/24` |
| 1 | `qspark02` | `192.168.2.102` | `f0` -> `10.123.80.1/24`, `10.123.81.1/24` | `f1` <- `10.112.80.2/24`, `10.112.81.2/24` |
| 2 | `qspark03` | `192.168.2.103` | `f0` -> `10.134.80.1/24`, `10.134.81.1/24` | `f1` <- `10.123.80.2/24`, `10.123.81.2/24` |
| 3 | `qspark04` | `192.168.2.104` | `f0` -> `10.141.80.1/24`, `10.141.81.1/24` | `f1` <- `10.134.80.2/24`, `10.134.81.2/24` |

Devices: `rocep1s0f0` / `roceP2p1s0f0` face the next rank, `rocep1s0f1` / `roceP2p1s0f1` face the
previous rank, GID index 3. The management LAN (`192.168.2.0/24`) carries SSH and the engine's TCP
control handshake; the 200G ring carries the `sparknet` Direct-MR transport.

## Files

| File | Purpose |
| :--- | :--- |
| `deploy.sh` | Phased deploy: `preflight`, `deps`, `net`, `build`, `weights`, `engram-hash`, `verify`, `distribute`, `config`, `start`, `stop`, `status`, `logs`, `all` |
| `cluster.conf.example` | `cluster.conf` template for the launcher; `deploy.sh config` renders it to `~/ds41-deploy/cluster.conf` |
| `nodes-ring4.json` | `dgx-spark-networking` ring4 topology map (`DS41_SPARKNET_MAP`) |
| `ssh-local.sh` | `DS41_SSH` wrapper: rank 0's own commands run locally, ranks 1-3 over SSH |

## Branches

The fork keeps `main` identical to upstream `knapcio/ds41-fast` and carries the ring changes on
`qspark-ring`. Upstream releases are merged into `qspark-ring` (never rebased) so the ring clone
can fast-forward.

| Branch | Contents |
| :--- | :--- |
| `qspark-ring-v0.7.8` | Last known-good ring state: upstream **v0.7.8** + fork metrics (ABI 3). Roll back to this if a newer merge misbehaves. |
| `qspark-ring-v0.10.1` | Upstream **v0.10.1** merged into the fork (ABI **4**). Previous integration branch; kept for rollback. |
| `qspark-ring-v0.11.1` | Upstream **v0.11.1** merged into the fork (ABI **4**). Previous integration branch; kept for rollback. |
| `qspark-ring-v0.19.0` | Upstream **v0.19.0** merged into the fork (ABI **4**). Previous integration branch; kept for rollback. |
| `qspark-ring-v0.20.2` | Upstream **v0.20.2** merged into the fork (ABI **5**). Previous integration branch; kept for rollback. |
| `qspark-ring-v0.22.1` | Upstream **v0.22.1** merged into the fork (ABI **7**). Integration branch; validate on the ring before fast-forwarding `qspark-ring`. |
| `qspark-ring` | Ring branch the nodes track. |

On the ring (clone of the fork, `origin` only) the simplest update is:

```bash
cd ~/ds41-fast
git pull                       # fast-forwards qspark-ring to the fork's merged state
```

To roll back to the last known-good state:

```bash
git checkout qspark-ring-v0.7.8
./deploy/qspark/deploy.sh stop build distribute config start
```

To merge a newer upstream release yourself, add the upstream remote once:

```bash
git remote add upstream https://github.com/knapcio/ds41-fast.git   # once
git fetch upstream
git merge upstream/main        # deploy/ is untouched by upstream; resolve conflicts in the shared files
```

After either, rebuild and redeploy the runtime (no repacking needed):

```bash
./deploy/qspark/deploy.sh stop build distribute config start
```

## Quick start (on rank 0, `qspark01`)

```bash
git clone --branch qspark-ring https://github.com/vesatikkanen/ds41-fast.git ~/ds41-fast
cd ~/ds41-fast
./deploy/qspark/deploy.sh all
```

`all` runs `preflight -> deps -> build -> weights -> verify -> distribute -> config -> start`. Each
phase can be run alone and is safe to repeat. If `weights` already finished (the pack is on disk) but
the Engram hash export failed for lack of Python packages, run
`./deploy/qspark/deploy.sh engram-hash` (it creates `~/.venv-ds41` with
numpy/torch/safetensors/tokenizers if the system python lacks them), then
`verify distribute config start`. Useful environment overrides:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `INSTALL_DEPS` | `0` | `1`: `apt-get` / `rustup` / `pip` install missing build dependencies (needs sudo) |
| `NET_APPLY` | `0` | `1`: `sudo ip addr add` the ring addresses on each node (otherwise `net` only prints them) |
| `JOBS` | `4` | Build parallelism |
| `SPARKNET_REF` | `v0.8.0` | `dgx-spark-networking` tag to build against |
| `VISION` | `1` | `1`: pass `--vision` to the launcher (also set as `DS41_VISION=1` in the rendered config); `0`: text only |
| `HF_REVISION` | current main | Pin the Hugging Face snapshot |
| `SKIP_WEIGHTS` | `0` | `1`: reuse an existing pack in `~/models/ds41-pack-tp4` |

## Manual equivalent

```bash
# 1. Build with the switchless transport
git clone --branch v0.8.0 https://github.com/christopherowen/dgx-spark-networking.git ~/dgx-spark-networking
make -B -j4 lib-cuda SPARKNET_DIR=$HOME/dgx-spark-networking
cargo build --locked --release --manifest-path front/Cargo.toml
install -m 755 front/target/release/ds41-serve ~/ds41-run/
install -m 644 build/libds41_fast.so ~/ds41-run/
install -m 644 deploy/qspark/nodes-ring4.json ~/ds41-run/

# 2. Render the config and launch
./deploy/qspark/deploy.sh config
scripts/cluster_4x_start.sh --config ~/ds41-deploy/cluster.conf
curl -fsS http://127.0.0.1:8199/health_generate
```

## Notes

- The rendered `cluster.conf` enables the three opt-ins this ring wants:
  - **Switchless ring**: `DS41_SPARKNET_MAP=~/ds41-run/nodes-ring4.json` in `DS41_ENV` (built with
    `SPARKNET_DIR`, so the library carries the sparknet transport).
  - **Native Vision**: `DS41_VISION=1` (the launcher passes `--vision` to all four ranks; zero-copy
    from `rank0.ds41`, 211.30 MiB encoder workspace, 0 B extra weight RAM).
  - **Multi-turn prefix caching**: `DS41_PREFIX_PARK=1` in `DS41_ENV` (KV reuse across turns; keep
    `DS41_BATCH_INVARIANT_EXACT=1`). Remove it or set `0` before measuring cold prefill.
- `DS41_SPARKNET_MAP` must be the same path on all four nodes; `deploy.sh config` installs
  `nodes-ring4.json` to `~/ds41-run/nodes-ring4.json` on every node.
- The launcher's preflight compares `ds41-serve`, `libds41_fast.so`, `pack_manifest.json` and
  `tokenizer.json` by SHA-256 across all four ranks, so `distribute` copies the same runtime files
  to every node.
- `DS41_HEALTH_TIMEOUT=600` in the rendered config gives the first load (81 GiB pack per rank) time
  to finish.
- The ring addresses are the ones already configured on the qspark ring; `deploy.sh net` reports
  what each node is missing and `NET_APPLY=1` applies it.

## Upstream v0.10.1 notes for the ring

The v0.10.1 launcher turns on more by default than the v0.7.8 one did. The rendered
`cluster.conf` still wins for anything it sets explicitly (`DS41_ENV` entries are kept as written),
and the launcher fills in the rest:

- **New launcher defaults** (`env_default` in `scripts/cluster_4x_start.sh`): `DS41_KV_VMM=1`,
  `DS41_CONC_UNIFY=1`, `DS41_PREFILL_SLICE_ADAPTIVE=1`, `DS41_C1_TREE_COST_V2=1`,
  `DS41_C1_DUAL_CONF_CUTOFF=1`, `DS41_GRAPH_NODE_PRIO=0`. The engine itself also ships the v0.10
  fast decode/prefill paths on by default (`DS41_C1_MOE_PDL_REDASYNC`, `DS41_DSPARK_MOE_M3_PDL`,
  `DS41_PF_SCRATCH`, `DS41_PREFILL_SWA_BOUNDARY_AG`, `DS41_W2_DECOUPLED_TX=2`,
  `DS41_PREFILL_PAIRED_32K_W1W3`, `DS41_PREFILL_28B_UNBLOCKED_C1`).
- **Ring caveat:** upstream states these were checked for `ring4` by code review but not yet
  benchmarked on a physical ring. If the ring misbehaves, turn them off one at a time in
  `DS41_ENV` (e.g. `DS41_KV_VMM=0`, `DS41_CONC_UNIFY=0`, `DS41_PREFILL_SLICE_ADAPTIVE=0`,
  `DS41_PREFILL_PAIRED_32K_W1W3=0`, `DS41_PREFILL_SWA_BOUNDARY_AG=0`, `DS41_W2_DECOUPLED_TX=0`).
- **Vision** is now on by default in both `ds41-serve` and the launcher; `DS41_VISION=1` in the
  rendered config is still accepted. `--no-vision` / `DS41_VISION=0` turns it off.
- **ABI is 4** in this fork (upstream v0.10.1 uses 3 for its own layout). `ds41-serve` and
  `libds41_fast.so` must come from the same build; a mismatch is refused at startup.
- **Startup protocol revision is 18.** All four ranks must run the new build; mixed v0.7.8 and
  v0.10.1 ranks refuse to start. No repacking is needed.
- **`/metrics`** keeps the fork's `ds41_prefill_tokens_total`, `ds41_cached_tokens_total`,
  `ds41_slots_total`, `ds41_kv_pool_tokens` and `"owned_by":"ds41"`, and adds upstream's
  `ds41_prefix_*`, `ds41_numerical_faults_total` and frontend latency histograms.

## Upstream v0.11.1 notes for the ring

v0.11.1 is a drop-in merge on top of v0.10.1 for the ring: `deploy/qspark/` is unchanged, the
rendered `cluster.conf` still wins for everything it sets explicitly, and the launcher fills in
the rest. No repacking is needed.

- **New default-ON engine paths** (no launcher env needed; `=0` in `DS41_ENV` turns each off):
  `DS41_C1_ADAPT_DEPTH=1` (request-local `C=1` adaptive draft depth `K=5..8`, `DS41_C1_ADAPT_MAX_K=8`
  since v0.11.1), `DS41_C1_PLD=1` / `DS41_C1_PLD_STOCHASTIC=1` (indexed Prompt Lookup Decoding),
  `DS41_LMHEAD_PDL=1` (Blackwell `sm_121a` target LM head PDL chain), `DS41_KV_BATCH_SNAPSHOT=1`
  (batched speculative KV snapshot). All are `0-ULP` bit-exact and folded into the startup
  agreement when on.
- **v0.10.1 launcher defaults are now built into C++/Rust** (`DS41_KV_VMM`, `DS41_CONC_UNIFY`,
  `DS41_PREFILL_SLICE_ADAPTIVE`, `DS41_C1_TREE_COST_V2`, `DS41_C1_DUAL_CONF_CUTOFF`,
  `DS41_GRAPH_NODE_PRIO=0`), so the launcher's `env_default` lines are redundant but harmless.
- **Prefill tuning:** `DS41_PREFILL_SLICE_GRACE_MS` default `600 → 1500` ms (single-chunk prompts up
  to 16K finish undisturbed; multi-chunk prompts still slice), and the 16K split is now tile-aligned
  `9216 / 7168`.
- **`DS41_SPEC_K=5` is now a launcher default**; the rendered config already sets it explicitly.
- **Ring caveat:** upstream still states the fast paths were checked for `ring4` by code review but
  not benchmarked on a physical ring. If the ring misbehaves, turn the new paths off one at a time
  in `DS41_ENV` (`DS41_C1_ADAPT_DEPTH=0`, `DS41_C1_PLD=0`, `DS41_LMHEAD_PDL=0`,
  `DS41_KV_BATCH_SNAPSHOT=0`) and fall back to the v0.10.1 flags listed above.
- **Opt-in low-CPU / power profile for the ring** (timing-only, `0-ULP` bit-identical): add
  `DS41_HOST_WFET=1 DS41_HOST_WFET_MASK=7 DS41_HOST_WFET_SPIN_NS=20000 DS41_HOST_WFET_NS=1000
  DS41_RING_RSAG_HELPER_SPIN_MS=2` (and optionally `DS41_DECODE_BLOCKING_SYNC=1`) to `DS41_ENV`.
  See `docs/switchless-ring.md#opt-in-low-cpu-and-power-tuning`.
- **ABI is still 4** in this fork (upstream v0.11.1 uses 3 for its own layout). `ds41-serve` and
  `libds41_fast.so` must come from the same build; a mismatch is refused at startup.
- **Startup protocol revision is still 18**, but mixed v0.10.1 and v0.11.1 ranks fail closed at
  startup because `DS41_C1_ADAPT_MAX_K` default changed `7 → 8` and the new default-ON paths are in
  the startup agreement digest. Upgrade all four ranks together.
- **`/metrics`** keeps the fork's `ds41_prefill_tokens_total`, `ds41_cached_tokens_total`,
  `ds41_slots_total`, `ds41_kv_pool_tokens` and `"owned_by":"ds41"`, and adds upstream's v0.11
  series (prompt token counters, completion outcome labels, TTFT and request duration histograms).
- **`max_tokens` cap** is now `131072` (was `32768`).

## Upstream v0.19.0 notes for the ring

v0.19.0 is a drop-in merge on top of v0.11.1 for the ring: `deploy/qspark/` is unchanged apart
from the config line below, the rendered `cluster.conf` still wins for everything it sets
explicitly, and the launcher fills in the rest. No repacking is needed (3/4-Spark packs stay valid).

- **Startup protocol revision is now 22** (was 18). All four ranks must be rebuilt and redeployed
  together; mixed v0.11.1 and v0.19.0 ranks refuse to start.
- **Launcher rewritten:** `scripts/cluster_4x_start.sh` / `cluster_4x_stop.sh` are now thin wrappers
  around `scripts/cluster_start.sh` / `cluster_stop.sh` plus `scripts/cluster_common.sh`. `deploy.sh`
  keeps calling the 4x wrappers; the whole `scripts/` directory must be present (it is, via git pull).
  `DS41_SSH` (the `ssh-local.sh` wrapper) is still honoured.
- **`SPARKNET_ROCE_QP_TIMEOUT=10` removed from `DS41_ENV`** (post-v0.19.0 hotfix, upstream #69): the
  queue-pair ack timeout default is now `14` (67 ms per try) and `10` (4 ms) let a short network
  pause kill the cluster. The ring no longer lowers sparknet's own default. If an older rendered
  `cluster.conf` still has `SPARKNET_ROCE_QP_TIMEOUT=10`, remove it and re-run `deploy.sh config`.
- **New launcher defaults** (all already set explicitly in the rendered config, or harmless):
  `DS41_VERIFY_ENGRAM=1` (first start reads the Engram tables in full, ~52 GB per node; later starts
  only re-read changed files), `DS41_PREBOOT_COMPACT=1` (now also best-effort `drop_caches=3`),
  `DS41_VISION=1`, `DS41_KV_TOKENS=20971520`, `DS41_MAX_MODEL_LEN=1048576`, `DS41_SPEC_K=5`.
- **`DS41_ENV` validation is stricter:** `DS41_VISION` / `DS41_VISION_PACK` / `DS41_GLP_*` /
  `DS41_PORT` / `DS41_KV_TOKENS` etc. are rejected inside `DS41_ENV` (they are top-level settings).
  The rendered config already keeps them out of `DS41_ENV`.
- **ring4 defaults promoted to ON** (live-verified on a physical 4-Spark ring in v0.17.0 / v0.18.0,
  `0-ULP` bit-identical, each overridable with `=0` in `DS41_ENV`): `DS41_RING4_AG_MIN_BYTES=131072`,
  `DS41_RING4_AG_ARRIVAL_UNPACK=1`, `DS41_RING4_PAIRED_RS=1`, `DS41_RING4_VISION_ROCE=1`,
  `DS41_RING4_BF16_AG_MIN_BYTES=65536`, `DS41_RING4_SPARSE_SWA=1`, `DS41_ROCE_PREFILL_CTRL=1`,
  `DS41_W2_DECOUPLED_TX_UNIFIED=1`, `DS41_ENGRAM_P32K_DOUBLE_BUF=1`, `DS41_ENGRAM_QUEUE_LOOKAHEAD=1`,
  `DS41_PREFILL_MULTI_PAIR_CMD=1`, `DS41_MOE_REDASYNC_FAST_M8=3`. `DS41_RING4_WORMHOLE_PAIRED_RS`
  stays opt-in `0`.
- **New default-ON engine paths** (no launcher env needed; `=0` turns each off):
  `DS41_PREFIX_MICRO_CONT=1`, `DS41_CSA2_SHARED_BIGM=1`, `DS41_PREFILL_SRTF=1`,
  `DS41_PREFIX_INFLIGHT_SHARE=1`, `DS41_LMHEAD_G16=1`, `DS41_DECODE_M32_FAST=14`,
  `DS41_DECODE_M64_FAST=14`, `DS41_DECODE_M192_FAST=94`, `DS41_FORCE_PREFILL_FAST=15`,
  `DS41_DSPARK_PREP_FAST=1`, `DS41_PREFILL_W1W3_PIPE=1`, `DS41_PREFILL_W1W3_PIPE_SINGLE=1`,
  `DS41_L2PF_W1_WQB_TAIL=1`, `DS41_FIRST_TOKEN_FIRST=1`, `DS41_VISION_VIT_MMA=1`,
  `DS41_ENGRAM_SP_GRID=1`, `DS41_C1_OPT_TREE=1`, `DS41_DSPARK_C2_ADAPT_K7=1`,
  `DS41_DSPARK_C8_ADAPT_BLK=1`, `DS41_DSPARK_K7_PROTECT_MASK=1`, `DS41_PREFILL_INDEXER_Q8=1`,
  `DS41_H16_HOIST_SHARED_W2_A=0`, `DS41_SP_MIN_M=640`, `DS41_PREFIX_CLASS_MIN_M=1025`.
- **Ring caveat:** upstream's ring4 results were measured on a physical 4-Spark ring with pure
  built-in defaults (v0.17.0 / v0.18.0). If the ring misbehaves, turn the new paths off one at a
  time in `DS41_ENV` and fall back to the v0.11.1 flags.
- **ABI is still 4** in this fork (upstream v0.19.0 uses 3 for its own layout). `ds41-serve` and
  `libds41_fast.so` must come from the same build; a mismatch is refused at startup.
- **`/metrics`** keeps the fork's `ds41_prefill_tokens_total`, `ds41_cached_tokens_total`,
  `ds41_slots_total`, `ds41_kv_pool_tokens` and `"owned_by":"ds41"`, and adds upstream's v0.12–v0.19
  series. `cached_tokens_total` is now counted in `note_prefix_outcome_locked` (once per request,
  including held requests when they leave the hold); `prefill_tokens_total` is counted in
  `complete_chunk` and the batched-prefill loop.
- **`max_tokens` cap** is `131072`; generation timeouts default to 1 h / 2 h (`DS41_REQ_TIMEOUT_SECS` /
  `DS41_STREAM_TIMEOUT_SECS`).

## Upstream v0.20.2 notes for the ring

v0.20.2 is a drop-in merge on top of v0.19.0 for the ring: `deploy/qspark/` is unchanged apart
from this section, the rendered `cluster.conf` still wins for everything it sets explicitly, and
the launcher fills in the rest. No repacking is needed (3/4-Spark packs stay valid).

- **Startup protocol revision is now 26** (was 22) and the C interface is **ABI 5** in this fork
  (upstream v0.20.0 also calls its own layout 4, with `min_p` and `ds41_tokenizer_t`). All four
  ranks must be rebuilt and redeployed together; mixed v0.19.0 and v0.20.2 ranks refuse to start.
- **Four Sparks are faster by default** (v0.20.2): `DS41_PAGE_KINDS`, `DS41_EDIT_COPY` and
  `DS41_KV_SEARCH_ASIDE` are on for four nodes. `0` in `DS41_ENV` switches each off. The start
  takes some seconds longer with `DS41_PAGE_KINDS`.
- **v0.20.1 fix:** a late picture or prompt-logprob command over `DS41_PEERS` (>5 s) could stop the
  engine; all ranks now wait for each other first. Also fixes the v0.19.0 network-pause stop.
- **`SPARKNET_ROCE_QP_TIMEOUT=10`** must not be in `cluster.conf` (already absent from the
  rendered config); the launcher warns if an old config still sets it.
- **Client-visible changes:** chat streams send `usage` only with
  `"stream_options": {"include_usage": true}`; answers keep leading/trailing whitespace;
  `/v1/messages` with `top_p`/`top_k` but no `temperature` now samples at temperature 1;
  `top_p`/`top_k` now take effect instead of being rejected; `min_p` out of range gets HTTP 400.
- **`/metrics`** keeps the fork's `ds41_prefill_tokens_total`, `ds41_cached_tokens_total`,
  `ds41_slots_total`, `ds41_kv_pool_tokens` and `"owned_by":"ds41"`, and adds upstream's v0.20
  series (`ds41_prefix_*`, `ds41_prompt_tokens_total`, `ds41_requests_completed_total`, TTFT and
  request-duration histograms).

## Upstream v0.22.1 notes for the ring

v0.22.1 is a drop-in merge on top of v0.20.2 for the ring: `deploy/qspark/` is unchanged apart
from this section, the rendered `cluster.conf` still wins for everything it sets explicitly, and
the launcher fills in the rest. No repacking is needed (3/4-Spark packs stay valid).

- **Startup protocol revision is now 32** (upstream v0.22.1: 31; was 26), the prefix-resume wire
  protocol is **10** (upstream: 9; was 8) and the C interface is **ABI 7** in this fork (upstream
  v0.22.1 calls its own layout 6: v0.20.4 added `vision_host_mib`, v0.21.0 added
  `ds41_engine_set_request_grammar_v2`). The fork raises both protocol numbers by one so that a fork
  rank never starts or resumes with an upstream v0.22.1 rank that reports the same numbers. All four
  ranks must be rebuilt and redeployed together; mixed v0.20.2 and v0.22.1 ranks refuse to start.
- **`DS41_MAX_SLOTS` stays 64** in the rendered config. Upstream's new default is 128 (up to 128
  resident chats, at most 64 running at once); the old example's `64` line still counts. Set
  `DS41_MAX_SLOTS=128` in `cluster.conf` to opt in.
- **Four Sparks are faster by default** (v0.22.0/v0.22.1): copied text (`DS41_EDIT_COPY`) checks far
  more of a verbatim span per step, cached chats continue where the cached prompt ends, and starts
  are ready in 31-34 s instead of 50-83 s. The v0.22.1 long-prompt `K<=7` cap and recalibrated tree
  cost curve are active on TP=4 but were not measured on four Sparks upstream.
- **Network hardening** (v0.22.0): transfer bounds, CQ fault latch, per-rail RoCEv2 GID selection,
  30 s timeouts and `DS41_LINK_GUARD` on by default. `DS41_VERBS` entries are now `<dev>:<gid>` per
  device; the rendered `rocep1s0f0:3,roceP2p1s0f0:3` is unchanged.
- **Engram Tier-2 LRU fix** (v0.22.1): hash bits are shifted (`hash >> 3`) so all shards are used.
  Relevant to the ring's `DS41_ENGRAM_CACHE_MIB=8192`.
- **Vision on the ring:** `DS41_VISION_DP=auto` is fail-closed and stays **off** for us because
  `DS41_PEERS` are management-LAN addresses, not on the ConnectX-7 ports (the start log says
  `DS41_VISION_DP=auto stays off`). `DS41_VISION_ASYNC` is now on by default on four nodes, and
  `DS41_VISION_HOST_MIB` (256..1024 MiB) and `DS41_HTTP_BODY_MIB` (default 128 MiB on four nodes)
  size new-image pixels and request bodies. WebP pictures are accepted. Smoke-test vision on the
  ring after the upgrade.
- **Engine memory floor:** the engine now keeps 512 MiB above the watchdog floor on four nodes too
  (was 0). `DS41_MIN_FREE_MIB=3072` and `DS41_HEALTH_TIMEOUT=600` in the rendered config still win.
- **`/metrics`** keeps the fork's `ds41_prefill_tokens_total`, `ds41_cached_tokens_total`,
  `ds41_slots_total`, `ds41_kv_pool_tokens` and `"owned_by":"ds41"`, and adds upstream's v0.21/v0.22
  series (prompt scoring gauges, rank-0 memory pressure and OOM-floor refusals).
