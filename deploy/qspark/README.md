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
can fast-forward. `qspark-ring` currently includes upstream **v0.7.8** (`1b24858`).

On the ring (clone of the fork, `origin` only) the simplest update is:

```bash
cd ~/ds41-fast
git pull                       # fast-forwards qspark-ring to the fork's merged state
```

To merge a newer upstream release yourself, add the upstream remote once:

```bash
git remote add upstream https://github.com/knapcio/ds41-fast.git   # once
git fetch upstream
git merge upstream/main        # merges cleanly; deploy/ is untouched by upstream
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
