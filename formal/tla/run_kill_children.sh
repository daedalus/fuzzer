#!/usr/bin/env bash
# Run SANY + every KillChildren config and check each against its expected
# outcome. "pass" configs model the current code; "fail:<what>" configs are
# negative controls (pre-fix behaviour) that MUST still produce the named
# counterexample, otherwise the model stopped being able to see the bug.
# Usage: formal/tla/run_kill_children.sh [path/to/tla2tools.jar]
set -u
JAR="${1:-${TLA2TOOLS:-${FUZZ_VENDOR_ROOT:-$HOME/fuzzing/vendoring}/tla/tla2tools.jar}}"
[ -f "$JAR" ] || { echo "tla2tools.jar not found: $JAR (run tools/vendor_tla.sh)"; exit 2; }
JAR="$(cd "$(dirname "$JAR")" && pwd)/$(basename "$JAR")"
# TLC writes states/ and traces next to the spec: run on a copy, never in the source tree.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
src="$(cd "$(dirname "$0")" && pwd)"
(cd "$src" && cp KillChildren.tla KillChildren_*.cfg "$work"/)
cd "$work"
rc=0
java -cp "$JAR" tla2sany.SANY KillChildren.tla 2>&1 | grep -qi "error" && { echo "SANY: errors"; exit 1; }
echo "SANY: ok"
check() {  # name expected-regex
  out=$(java -cp "$JAR" tlc2.TLC -metadir "$work/states" -config "KillChildren_$1.cfg" KillChildren -workers 1 2>&1)
  if echo "$out" | grep -qE "$2"; then echo "ok   $1 ($3)"; else echo "FAIL $1: expected $3"; rc=1; fi
}
check rlock_guard    "No error has been found"                  "pass"
check plain_lockfree "No error has been found"                  "pass"
check plain_guard    "Error: Deadlock reached"                  "negative control: old Lock deadlocks"
check rlock_noguard  "Invariant FuzzerSurvives is violated"     "negative control: no own_pgid guard"
check leak_gap       "Invariant LeakFree is violated"           "negative control: pre-setsid child skipped"
exit $rc
