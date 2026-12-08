#!/bin/bash
# Check every bitap near-match model with TLC. Needs tools/vendor_tla.sh first.
#   cfg -> module -> expected verdict (pass | violated)
set -u
JAR="${FUZZ_VENDOR_ROOT:-$HOME/fuzzing/vendoring}/tla/tla2tools.jar"
cd "$(dirname "$0")"
META=$(mktemp -d)
trap 'rm -rf "$META" *_TTrace_*' EXIT

RUNS="Scan Scan pass
ScanWide Scan pass
ScanNoError Scan violated
Pigeon Pigeon pass
PigeonWide Pigeon pass
PigeonWitness Pigeon pass
PigeonWideWitness Pigeon violated
Bitap Bitap pass
BitapWide Bitap pass
Merged Merged pass
MergedWide Merged pass
MergedWideWitness Merged violated"

fail=0
while read -r cfg mod want; do
    out=$(java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers auto -metadir "$META/$cfg" \
          -config "$cfg.cfg" "$mod.tla" 2>&1)
    got=pass
    grep -q "is violated" <<<"$out" && got=violated
    grep -q "No error has been found" <<<"$out" || [ $got = violated ] || got=error
    [ $got = "$want" ] && tag=OK || { tag=FAIL; fail=1; }
    echo "$tag $cfg ($mod): $got, expected $want"
done <<<"$RUNS"
exit $fail
