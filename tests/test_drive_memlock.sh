#!/usr/bin/env bash
# Only the preflight warning about locked memory. No launch, no change to the limit.
set -eu
cd "$(dirname "$0")/.."
bash -n scripts/cluster_start.sh
check=$(sed -n '/^LOCKED_KIB=/,/^fi$/p' scripts/cluster_start.sh)
[[ "$check" == *2097152* ]]
[ "$(grep -c 'WARN ulimit -l' scripts/cluster_start.sh)" = 1 ]
for limit in 8192 2097152 2097153 unlimited; do
  out="$(export limit; bash -c 'ulimit() { echo "$limit"; }
    '"$check")"
  case $limit in
    8192|2097152) [[ "$out" == "WARN ulimit -l is $limit KiB."*"--ulimit memlock=-1"*"LimitMEMLOCK=infinity"* ]];;
    *) [[ -z "$out" ]];;
  esac
done
echo "Drive memlock warning passed"
