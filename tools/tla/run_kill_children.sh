#!/usr/bin/env bash
# Run SANY + every KillChildren config and check each against its expected
# outcome. "pass" configs model the current code; "fail:<what>" configs are
# negative controls (pre-fix behaviour) that MUST still produce the named
# counterexample, otherwise the model stopped being able to see the bug.
# Usage: tools/tla/run_kill_children.sh [path/to/tla2tools.jar]
set -u
cd "$(dirname "$0")"
JAR="${1:-${TLA2TOOLS:-$HOME/fuzzing/vendoring/tla/tla2tools.jar}}"
[ -f "$JAR" ] || { echo "tla2tools.jar not found: $JAR (run tools/vendor_tla.sh)"; exit 2; }
rc=0
java -cp "$JAR" tla2sany.SANY KillChildren.tla 2>&1 | grep -qi "error" && { echo "SANY: errors"; exit 1; }
echo "SANY: ok"
check() {  # name expected-regex
  out=$(java -cp "$JAR" tlc2.TLC -config "KillChildren_$1.cfg" KillChildren -workers 1 2>&1)
  if echo "$out" | grep -qE "$2"; then echo "ok   $1 ($3)"; else echo "FAIL $1: expected $3"; rc=1; fi
}
check rlock_guard    "No error has been found"                  "pass"
check plain_lockfree "No error has been found"                  "pass"
check plain_guard    "Error: Deadlock reached"                  "negative control: old Lock deadlocks"
check rlock_noguard  "Invariant FuzzerSurvives is violated"     "negative control: no own_pgid guard"
check leak_gap       "Invariant LeakFree is violated"           "negative control: pre-setsid child skipped"
rm -rf KillChildren_TTrace_* states
exit $rc
