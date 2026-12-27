#!/bin/sh
# no_dev_switches.sh [library ...]: switches with a name that begins with DS41_DEV_ change arms or force faults in a running
# server. They belong to measuring branches. Fails if the sources, or a library given by name, contain one.
cd "$(dirname "$0")/.." || exit 2
if grep -rn "DS41_DEV_" include src front/src scripts docs; then echo "a development switch is in the sources"; exit 1; fi
for lib in "$@"; do
    [ -s "$lib" ] || { echo "$lib is not there"; exit 2; }
    if grep -q "DS41_DEV_" "$lib"; then echo "a development switch is in $lib"; exit 1; fi
done
echo "no development switches"
