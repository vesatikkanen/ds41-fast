#!/usr/bin/env bash
# deploy.sh - deploy ds41-fast on the qspark01-04 switchless 4x DGX Spark ring.
#
# Run this on rank 0 (qspark01, 192.168.2.101) from a clone of the fork's qspark-ring branch:
#
#   git clone --branch qspark-ring https://github.com/vesatikkanen/ds41-fast.git ~/ds41-fast
#   cd ~/ds41-fast
#   ./deploy/qspark/deploy.sh all          # preflight -> deps -> build -> weights -> distribute -> config -> start
#
# The fork's `main` is the ring release branch (upstream knapcio/ds41-fast is the `upstream` remote),
# and `qspark-ring` is fast-forwarded to `main`, so `git fetch upstream && git merge upstream/main`
# on main stays conflict-free.
#
# Phases (each is idempotent and can be run alone):
#   preflight    check tools, SSH to ranks 1-3, ring addresses, disk space
#   deps         apt-get / rustup / pip installs (INSTALL_DEPS=1; needs sudo)
#   net          print (or apply with NET_APPLY=1) the ring IP addresses per node
#   build        clone dgx-spark-networking, build libds41_fast.so with SPARKNET_DIR, build ds41-serve
#   weights      download DeepSeek-V4.1-Flash-1214 and pack all four ranks + Engram/aux tables
#   engram-hash  export engram_hash_meta_1214.bin (creates ~/.venv-ds41 with numpy/torch if needed)
#   verify       check rank 0's pack files are all present
#   distribute   rsync runtime + per-rank files to ranks 1-3 and verify sha256
#   config       render cluster.conf and install nodes-ring4.json on all four nodes
#   start|stop|status|logs
#
# Settings (environment overrides):
#   JOBS=4                 build parallelism
#   INSTALL_DEPS=0         1: apt-get / rustup / pip install missing build dependencies
#   NET_APPLY=0            1: sudo ip addr add the ring addresses on each node
#   SPARKNET_REF=v0.8.0    dgx-spark-networking tag to build against
#   VISION=1               1: pass --vision to cluster_4x_start.sh (default 1; 0 = text only)
#   HF_REVISION=           pin the Hugging Face snapshot (default: current main)
#   SKIP_WEIGHTS=0         1: skip the weights phase in `all` (reuse an existing pack)
#
# Layout on every node (rank 0's home is the reference):
#   ~/ds41-run/            ds41-serve, libds41_fast.so, nodes-ring4.json
#   ~/models/ds41-pack-tp4 rank<r>.ds41, engram_L{1,14}_rank<r>.bin, ds41_cert_int8_head_rank<r>.bin, manifests
#   ~/models/DeepSeek-V4.1-Flash-1214   source checkpoint (rank 0 only)
#   ~/dgx-spark-networking dgx-spark-networking checkout (rank 0 only)
#   ~/ds41-deploy/         state markers and rendered cluster.conf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd -P)"

HOSTS=(192.168.2.101 192.168.2.102 192.168.2.103 192.168.2.104)
HOSTNAMES=(qspark01 qspark02 qspark03 qspark04)
RANKS=(0 1 2 3)

JOBS="${JOBS:-4}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
NET_APPLY="${NET_APPLY:-0}"
SPARKNET_REF="${SPARKNET_REF:-v0.8.0}"
SPARKNET_URL="${SPARKNET_URL:-https://github.com/christopherowen/dgx-spark-networking.git}"
VISION="${VISION:-1}"
HF_REVISION="${HF_REVISION:-}"
SKIP_WEIGHTS="${SKIP_WEIGHTS:-0}"

HOME_DIR="${HOME}"
RUN_DIR="${RUN_DIR:-$HOME_DIR/ds41-run}"
PACK_DIR="${PACK_DIR:-$HOME_DIR/models/ds41-pack-tp4}"
MODEL_DIR="${MODEL_DIR:-$HOME_DIR/models/DeepSeek-V4.1-Flash-1214}"
SPARKNET_DIR="${SPARKNET_DIR:-$HOME_DIR/dgx-spark-networking}"
STATE_DIR="${STATE_DIR:-$HOME_DIR/ds41-deploy}"
CONF="${CONF:-$STATE_DIR/cluster.conf}"
MODEL_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"

# Ring addresses: rank -> "device:address/prefix ..." (domain 0 = rocep1s0f*, domain 1 = roceP2p1s0f*).
RING_ADDRS=(
  "rocep1s0f0:10.112.80.1/24 roceP2p1s0f0:10.112.81.1/24 rocep1s0f1:10.141.80.2/24 roceP2p1s0f1:10.141.81.2/24"
  "rocep1s0f0:10.123.80.1/24 roceP2p1s0f0:10.123.81.1/24 rocep1s0f1:10.112.80.2/24 roceP2p1s0f1:10.112.81.2/24"
  "rocep1s0f0:10.134.80.1/24 roceP2p1s0f0:10.134.81.1/24 rocep1s0f1:10.123.80.2/24 roceP2p1s0f1:10.123.81.2/24"
  "rocep1s0f0:10.141.80.1/24 roceP2p1s0f0:10.141.81.1/24 rocep1s0f1:10.134.80.2/24 roceP2p1s0f1:10.134.81.2/24"
)

log()  { printf '[deploy] %s\n' "$*" >&2; }
die()  { printf '[deploy] ERROR: %s\n' "$*" >&2; exit 1; }
step() { printf '[deploy] == %s\n' "$*" >&2; }

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

# ---------------------------------------------------------------------------------------------------------
# Remote execution helpers
# ---------------------------------------------------------------------------------------------------------
remote() { # rank script [args...]
  local rank="$1" script="$2"; shift 2
  if [[ "$rank" == 0 ]]; then
    bash -s -- "$@" <<<"$script"
  else
    local qargs=""
    if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOSTS[$rank]}" "bash -s -- $qargs" <<<"$script"
  fi
}

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTNAMES[$1]}"; }

# ---------------------------------------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------------------------------------
phase_preflight() {
  step "preflight: local tools"
  local missing=() r
  for c in git make nvcc cargo python3 rsync ssh curl; do
    command -v "$c" >/dev/null 2>&1 || missing+=("$c")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    log "missing local tools: ${missing[*]} (run with INSTALL_DEPS=1 or install them first)"
  else
    log "local tools OK: $(nvcc --version | tail -n 1 | sed 's/^ *//'), $(cargo --version), $(python3 --version)"
  fi

  step "preflight: SSH to ranks 1-3"
  for r in 1 2 3; do
    if ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOSTS[$r]}" true 2>/dev/null; then
      log "$(rank_label "$r"): ssh OK ($(ssh -o BatchMode=yes "${HOSTS[$r]}" 'hostname -s' 2>/dev/null || echo '?'))"
    else
      log "$(rank_label "$r"): ssh FAILED - set up: ssh-copy-id ${HOSTS[$r]}"
    fi
  done

  step "preflight: ring addresses and RDMA devices"
  for r in "${RANKS[@]}"; do
    remote "$r" '
      set -u
      echo "host=$(hostname -s) kernel=$(uname -r)"
      grep -qw kho=off /proc/cmdline && echo "kho=off OK" || echo "kho=off MISSING (add to kernel cmdline; ibv_reg_mr can fail without it)"
      for dev in rocep1s0f0 roceP2p1s0f0 rocep1s0f1 roceP2p1s0f1; do
        if [ -e "/sys/class/infiniband/$dev/ports/1/state" ]; then
          echo "  $dev state=$(cat /sys/class/infiniband/$dev/ports/1/state) ndev=$(cat /sys/class/infiniband/$dev/ports/1/gid_attrs/ndevs/3 2>/dev/null || echo none)"
        else
          echo "  $dev MISSING"
        fi
      done
      ip -4 -br addr show | grep -E "10\.(112|123|134|141)\." || echo "  no ring addresses configured (run: deploy.sh net)"
    ' 2>&1 | sed "s/^/  $(rank_label "$r"): /" >&2 || log "$(rank_label "$r"): unreachable"
  done

  step "preflight: disk space on rank 0"
  df -BG --output=avail "$HOME" 2>/dev/null | tail -n 1 | awk '{print "  "$1" GiB free under $HOME (need ~1.2 TiB for checkpoint + packs)"}' >&2 || true
}

phase_deps() {
  [[ "$INSTALL_DEPS" == 1 ]] || { log "deps: skipped (INSTALL_DEPS=0)"; return 0; }
  step "deps: installing build dependencies on all four nodes"
  local r
  for r in "${RANKS[@]}"; do
    remote "$r" '
      set -e
      sudo apt-get update -qq
      sudo apt-get install -y -qq build-essential clang libibverbs-dev python3-venv python3-pip \
        rsync curl util-linux rdma-core ibverbs-utils git
      if ! command -v cargo >/dev/null 2>&1; then
        curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      fi
      . "$HOME/.cargo/env" 2>/dev/null || true
      cargo --version
    ' 2>&1 | sed "s/^/  $(rank_label "$r"): /" >&2
  done
  step "deps: python packages on rank 0"
  python3 -m venv "$HOME/.venv-ds41" 2>/dev/null || true
  # shellcheck disable=SC1091
  source "$HOME/.venv-ds41/bin/activate"
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q huggingface_hub numpy torch safetensors "tokenizers<1"
  log "deps: done"
}

phase_net() {
  step "net: ring addresses per node"
  local r entry dev ip ndev
  for r in "${RANKS[@]}"; do
    log "$(rank_label "$r"):"
    for entry in ${RING_ADDRS[$r]}; do
      dev="${entry%%:*}"; ip="${entry#*:}"
      ndev="$(remote "$r" "cat /sys/class/infiniband/$dev/ports/1/gid_attrs/ndevs/3 2>/dev/null" 2>/dev/null || true)"
      if [[ -z "$ndev" ]]; then
        log "  $dev: no netdev at GID 3 (device missing or down)"
        continue
      fi
      if remote "$r" "ip -4 -o addr show dev $ndev 2>/dev/null | grep -qw '${ip%/*}'" 2>/dev/null; then
        log "  $dev ($ndev): $ip already configured"
      elif [[ "$NET_APPLY" == 1 ]]; then
        remote "$r" "sudo ip addr add $ip dev $ndev && sudo ip link set $ndev mtu 9000 up" \
          && log "  $dev ($ndev): added $ip" || log "  $dev ($ndev): FAILED to add $ip"
      else
        log "  $dev ($ndev): needs  sudo ip addr add $ip dev $ndev && sudo ip link set $ndev mtu 9000 up"
      fi
    done
  done
  [[ "$NET_APPLY" == 1 ]] || log "re-run with NET_APPLY=1 to apply (or configure the addresses in netplan so they survive reboot)"
}


phase_build() {
  step "build: dgx-spark-networking ($SPARKNET_REF) on rank 0"
  if [[ ! -d "$SPARKNET_DIR/.git" ]]; then
    git clone -q "$SPARKNET_URL" "$SPARKNET_DIR"
  fi
  git -C "$SPARKNET_DIR" fetch -q --tags origin || true
  git -C "$SPARKNET_DIR" checkout -q "$SPARKNET_REF" || die "cannot check out $SPARKNET_REF in $SPARKNET_DIR"
  log "sparknet: $(git -C "$SPARKNET_DIR" describe --tags --always 2>/dev/null || echo "$SPARKNET_REF")"

  step "build: libds41_fast.so with SPARKNET_DIR=$SPARKNET_DIR"
  (cd "$REPO_DIR" && make -B -j"$JOBS" lib-cuda SPARKNET_DIR="$SPARKNET_DIR")
  [[ -f "$REPO_DIR/build/libds41_fast.so" ]] || die "build/libds41_fast.so was not produced"

  step "build: ds41-serve (Rust frontend)"
  (cd "$REPO_DIR" && cargo build --locked --release --manifest-path front/Cargo.toml)
  [[ -x "$REPO_DIR/front/target/release/ds41-serve" ]] || die "front/target/release/ds41-serve was not produced"

  step "build: install to $RUN_DIR"
  mkdir -p "$RUN_DIR"
  install -m 755 "$REPO_DIR/front/target/release/ds41-serve" "$RUN_DIR/ds41-serve"
  install -m 644 "$REPO_DIR/build/libds41_fast.so" "$RUN_DIR/libds41_fast.so"
  install -m 644 "$SCRIPT_DIR/nodes-ring4.json" "$RUN_DIR/nodes-ring4.json"
  # Plain grep (not -q): with pipefail, grep -q closing the pipe early makes nm die of SIGPIPE
  # and the check would report a false negative.
  if nm -D "$RUN_DIR/libds41_fast.so" 2>/dev/null | grep 'roce_mesh_create' >/dev/null; then
    log "build: sparknet symbols present in libds41_fast.so"
  else
    log "build: WARNING - roce_mesh_create not found in libds41_fast.so; the library may have been built without SPARKNET_DIR"
  fi
  (cd "$RUN_DIR" && sha256sum ds41-serve libds41_fast.so nodes-ring4.json) > "$STATE_DIR/runtime.sha256"
  log "build: done"
}

phase_weights() {
  step "weights: download $MODEL_REPO"
  mkdir -p "$MODEL_DIR" "$PACK_DIR"
  # Prefer the venv created by `deps` when present.
  if [[ -x "$HOME/.venv-ds41/bin/python3" ]]; then
    export PATH="$HOME/.venv-ds41/bin:$PATH"
  fi
  local hf
  hf="$(command -v hf || command -v huggingface-cli || true)"
  [[ -n "$hf" ]] || die "no hf CLI: run with INSTALL_DEPS=1 or pip install huggingface_hub"
  if [[ -z "$HF_REVISION" && -s "$STATE_DIR/hf-revision.txt" ]]; then
    HF_REVISION="$(cat "$STATE_DIR/hf-revision.txt")"
  fi
  if [[ -z "$HF_REVISION" ]]; then
    HF_REVISION="$(python3 -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$MODEL_REPO")"
  fi
  [[ "$HF_REVISION" =~ ^[0-9a-f]{40}$ ]] || die "invalid HF revision '$HF_REVISION'"
  printf '%s\n' "$HF_REVISION" > "$STATE_DIR/hf-revision.txt"
  "$hf" download "$MODEL_REPO" --revision "$HF_REVISION" --local-dir "$MODEL_DIR"

  step "weights: pack all four ranks"
  (cd "$REPO_DIR" && python3 pack/pack_model_1214.py --model-dir "$MODEL_DIR" \
    --all-ranks --world-size 4 --out-dir "$PACK_DIR")

  step "weights: export aux tables (Engram L1/L14, certified INT8 head)"
  (cd "$REPO_DIR" && python3 pack/export_aux_tables_1214.py --model-dir "$MODEL_DIR" \
    --world-size 4 --out-dir "$PACK_DIR" --split-engram --cert-int8)

  step "weights: tokenizer and Engram hash metadata"
  cp "$MODEL_DIR/tokenizer.json" "$PACK_DIR/tokenizer.json"
  phase_engram_hash

  du -sh "$MODEL_DIR" "$PACK_DIR" >&2 || true
  log "weights: done"
}

# The Engram hash metadata is the only weights step that needs numpy/torch/safetensors/tokenizers
# (golden_teacher_1214.py). The pack and aux-table steps are pure stdlib. If the system python3
# lacks them, create a private venv under ~/.venv-ds41 and install them there.
# tokenizers is pinned below 1.0: the 1.0 release reworked the Python bindings and dropped
# Tokenizer.get_vocab_size(), which golden_teacher_1214.py calls.
phase_engram_hash() {
  step "engram-hash: export engram_hash_meta_1214.bin"
  local py=python3
  if [[ -x "$HOME/.venv-ds41/bin/python3" ]]; then
    py="$HOME/.venv-ds41/bin/python3"
  fi
  if ! "$py" -c 'import numpy, torch, safetensors, tokenizers; assert hasattr(tokenizers.Tokenizer, "get_vocab_size")' >/dev/null 2>&1; then
    log "engram-hash: $py lacks numpy/torch/safetensors/tokenizers<1; creating $HOME/.venv-ds41"
    python3 -m venv "$HOME/.venv-ds41" || die "python3 -m venv failed (install python3-venv)"
    "$HOME/.venv-ds41/bin/python3" -m pip install -q --upgrade pip
    "$HOME/.venv-ds41/bin/python3" -m pip install -q numpy torch safetensors "tokenizers<1" \
      || die "pip install numpy torch safetensors 'tokenizers<1' failed"
    py="$HOME/.venv-ds41/bin/python3"
  fi
  (cd "$REPO_DIR" && "$py" -B pack/export_engram_hash_1214.py --tokenizer "$PACK_DIR/tokenizer.json" --out-dir "$PACK_DIR")
  [[ -s "$PACK_DIR/engram_hash_meta_1214.bin" ]] || die "engram_hash_meta_1214.bin was not produced"
  log "engram-hash: done"
}

phase_distribute() {
  step "distribute: runtime and per-rank files to ranks 1-3"
  local r host files
  for r in 1 2 3; do
    host="${HOSTS[$r]}"
    ssh -o BatchMode=yes "$host" 'mkdir -p ds41-run models/ds41-pack-tp4'
    rsync -a "$RUN_DIR/"{ds41-serve,libds41_fast.so,nodes-ring4.json} "$host:ds41-run/"
    files=(pack_manifest.json tokenizer.json engram_manifest.json cert_int8_manifest.json
           engram_hash_meta_1214.bin "rank$r.ds41" "engram_L1_rank$r.bin" "engram_L14_rank$r.bin"
           "ds41_cert_int8_head_rank$r.bin")
    (cd "$PACK_DIR" && rsync -a "${files[@]}" "$host:models/ds41-pack-tp4/")
    (cd "$PACK_DIR" && sha256sum "${files[@]}") > "$STATE_DIR/rank$r.sha256"
    ssh -o BatchMode=yes "$host" 'cd models/ds41-pack-tp4 && sha256sum -c -' < "$STATE_DIR/rank$r.sha256" >/dev/null \
      || die "sha256 verification failed on rank $r ($host)"
    log "$(rank_label "$r"): runtime + rank$r files verified"
  done
  log "distribute: done"
}

# Rank 0 keeps the full pack; the launcher's preflight checks the same manifest/tokenizer hashes on
# all four ranks, so rank 0's copies are verified here too.
phase_verify_rank0() {
  step "verify: rank 0 pack files"
  local files=(pack_manifest.json tokenizer.json engram_manifest.json cert_int8_manifest.json
               engram_hash_meta_1214.bin rank0.ds41 engram_L1_rank0.bin engram_L14_rank0.bin
               ds41_cert_int8_head_rank0.bin)
  local f missing=0
  for f in "${files[@]}"; do
    if [[ ! -s "$PACK_DIR/$f" ]]; then
      log "verify: MISSING or empty $PACK_DIR/$f"
      missing=1
    fi
  done
  [[ "$missing" == 0 ]] || die "rank 0 pack is incomplete; run: deploy.sh weights"
  (cd "$PACK_DIR" && sha256sum "${files[@]}") > "$STATE_DIR/rank0.sha256"
  log "verify: rank 0 pack files present ($(du -sh "$PACK_DIR" | cut -f1) in $PACK_DIR)"
}

phase_config() {
  step "config: render $CONF"
  mkdir -p "$STATE_DIR"
  sed -e "s|@HOME@|$HOME_DIR|g" -e "s|@REPO_DIR@|$REPO_DIR|g" \
    "$SCRIPT_DIR/cluster.conf.example" > "$CONF"
  chmod 600 "$CONF"
  log "config: wrote $CONF"

  step "config: install nodes-ring4.json on all four nodes"
  local r
  for r in "${RANKS[@]}"; do
    if [[ "$r" == 0 ]]; then
      mkdir -p "$RUN_DIR"
      install -m 644 "$SCRIPT_DIR/nodes-ring4.json" "$RUN_DIR/nodes-ring4.json"
    else
      ssh -o BatchMode=yes "${HOSTS[$r]}" 'mkdir -p ds41-run' \
        || die "cannot reach rank $r (${HOSTS[$r]}) over SSH; set up ssh-copy-id ${HOSTS[$r]}"
      rsync -a "$SCRIPT_DIR/nodes-ring4.json" "${HOSTS[$r]}:ds41-run/nodes-ring4.json" \
        || die "rsync of nodes-ring4.json to rank $r (${HOSTS[$r]}) failed"
    fi
  done
  log "config: done"
}

phase_start() {
  [[ -f "$CONF" ]] || die "missing $CONF (run: deploy.sh config)"
  local args=(--config "$CONF")
  # DS41_VISION=1 in the rendered config already enables --vision; VISION=1 is the fallback for
  # configs rendered before that setting existed.
  if [[ "$VISION" == 1 ]] && ! grep -q '^DS41_VISION=1' "$CONF"; then
    args+=(--vision)
  fi
  step "start: scripts/cluster_4x_start.sh ${args[*]}"
  (cd "$REPO_DIR" && scripts/cluster_4x_start.sh "${args[@]}")
}

phase_stop() {
  [[ -f "$CONF" ]] || die "missing $CONF (run: deploy.sh config)"
  step "stop: scripts/cluster_4x_stop.sh --config $CONF"
  (cd "$REPO_DIR" && scripts/cluster_4x_stop.sh --config "$CONF")
}

phase_status() {
  step "status"
  curl -fsS --max-time 5 http://127.0.0.1:8199/health_generate >/dev/null 2>&1 \
    && log "rank 0 HTTP: healthy (http://127.0.0.1:8199)" \
    || log "rank 0 HTTP: not answering on 127.0.0.1:8199"
  local r
  for r in "${RANKS[@]}"; do
    remote "$r" '
      RUN_DIR="$HOME/.cache/ds41-fast-cluster"
      if [ -f "$RUN_DIR/rank'"$r"'.pid" ]; then
        pid=$(awk "{print \$1}" "$RUN_DIR/rank'"$r"'.pid")
        if kill -0 "$pid" 2>/dev/null; then echo "rank '"$r"' pid $pid running"; else echo "rank '"$r"' pid $pid dead"; fi
      else
        echo "rank '"$r"' not running"
      fi
    ' 2>&1 | sed "s/^/  $(rank_label "$r"): /" >&2 || log "$(rank_label "$r"): unreachable"
  done
}

phase_logs() {
  local r
  for r in "${RANKS[@]}"; do
    log "---- $(rank_label "$r") ----"
    remote "$r" 'tail -n 40 "$HOME/.cache/ds41-fast-cluster/rank'"$r"'.log" 2>/dev/null || echo "(no log)"' 2>&1 | sed "s/^/  /" >&2 || true
  done
}

# ---------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------
[[ $# -gt 0 ]] || { usage; exit 0; }

mkdir -p "$STATE_DIR"

for phase in "$@"; do
  case "$phase" in
    preflight)  phase_preflight ;;
    deps)       phase_deps ;;
    net)        phase_net ;;
    build)      phase_build ;;
    weights)    phase_weights ;;
    engram-hash) phase_engram_hash ;;
    distribute) phase_distribute ;;
    verify)     phase_verify_rank0 ;;
    config)     phase_config ;;
    start)      phase_start ;;
    stop)       phase_stop ;;
    status)     phase_status ;;
    logs)       phase_logs ;;
    all)
      phase_preflight
      phase_deps
      phase_build
      [[ "$SKIP_WEIGHTS" == 1 ]] || phase_weights
      phase_verify_rank0
      phase_distribute
      phase_config
      phase_start
      ;;
    -h|--help)  usage; exit 0 ;;
    *)          die "unknown phase '$phase' (use --help)" ;;
  esac
done
