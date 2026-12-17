#!/usr/bin/env bash
# ssh-local.sh - DS41_SSH wrapper for the qspark ring.
#
# cluster_4x_start.sh and cluster_4x_stop.sh run every rank's commands through
# "${DS41_SSH[@]} <host> <command>". Rank 0 is the box this script runs on, so a command addressed
# to one of its own IPv4 addresses runs locally; everything else goes over non-interactive SSH.
set -euo pipefail

host="${1:?usage: ssh-local.sh HOST COMMAND...}"
shift

if [[ $# -gt 0 ]]; then
  local_ips=" $(hostname -I 2>/dev/null || true) "
  if [[ "$local_ips" == *" $host "* ]]; then
    exec bash -c "$*"
  fi
fi

exec ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$@"
