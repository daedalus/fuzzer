#!/usr/bin/env bash
# Run SANY + every ShimTable / ShimTableRace config and check each against its
# expected outcome. "pass" configs model the current code; "fail" configs are negative
# controls (pre-fix behaviour, or the unfixed race) that MUST still produce the named
# counterexample, otherwise the model stopped being able to see the bug.
# Usage: formal/tla/run_shim_table.sh [path/to/tla2tools.jar]
set -u
JAR="${1:-${TLA2TOOLS:-${FUZZ_VENDOR_ROOT:-$HOME/fuzzing/vendoring}/tla/tla2tools.jar}}"
[ -f "$JAR" ] || { echo "tla2tools.jar not found: $JAR (run tools/vendor_tla.sh)"; exit 2; }
JAR="$(cd "$(dirname "$JAR")" && pwd)/$(basename "$JAR")"
# TLC writes states/ and traces next to the spec: run on a copy, never in the source tree.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
src="$(cd "$(dirname "$0")" && pwd)"
(cd "$src" && cp ShimTable*.tla ShimTable*.cfg "$work"/)
cd "$work"
export JAVA_TOOL_OPTIONS=
rc=0
for m in ShimTable ShimTableRace; do
  java -cp "$JAR" tla2sany.SANY "$m.tla" 2>&1 | grep -qE "Semantic errors|Parse Error|Fatal errors|Lexical error" && { echo "SANY $m: errors"; exit 1; }
done
echo "SANY: ok"
check() {  # config module expected-regex label
  out=$(java -cp "$JAR" tlc2.TLC -metadir "$work/states" -config "$1.cfg" "$2" -workers 2 -nowarning 2>&1)
  if echo "$out" | grep -qE "$3"; then echo "ok   $1 ($4)"; else echo "FAIL $1: expected $4"; rc=1; fi
}
check ShimTable_current      ShimTable     "No error has been found"             "pass"
check ShimTable_no_reclaim   ShimTable     "Invariant NoDup is violated"         "negative control: stale slot not reclaimed"
check ShimTable_no_wipe      ShimTable     "Invariant NoGhost is violated"       "negative control: no wipe on tag wrap"
check ShimTableRace_cas      ShimTableRace "No error has been found"             "pass: CAS claim, the current code"
check ShimTableRace_plain    ShimTableRace "Invariant LiveComplete is violated"  "negative control: pre-fix plain claim loses an edge"
check ShimTableRace_giveup   ShimTableRace "Invariant DropMeansFull is violated" "negative control: SIMD probe drops an edge with slots free"
exit $rc
