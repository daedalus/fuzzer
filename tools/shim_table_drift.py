#!/usr/bin/env python3
"""Drift check: does afl_shim.c still do what formal/tla/ShimTable*.tla says it does?

    python tools/shim_table_drift.py [--c FILE]      # exit 1 on drift

The table models are hand-written (the extractor has no integer/array kinds), so nothing
ties them to the C. This parses the C with tree-sitter-c (tools/c_frontend.py) and
checks the facts the specs are built on. A finding means "re-read the C, then update the
spec or the check", not "the C is wrong". Each fact names the spec part that rests on it.
"""

import argparse
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path(__file__).resolve().parent)]

import c_frontend  # noqa: E402

C_SOURCE = "src/fuzzer_tool/adapters/afl_shim.c"
_CAS = ("__atomic_compare_exchange_n", "__atomic_compare_exchange")


def _walk(node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def check_c(parsed) -> list[str]:
    bad: list[str] = []
    fns = parsed.functions

    # ShimTableRace.tla Cas: the claim is one compare-and-swap against the loaded entry.
    claim = fns.get("__afl_slot_claim", [])
    if not claim:
        bad.append("__afl_slot_claim not found")
    elif not any(parsed.calls_of(f, c) for f in claim for c in _CAS):
        bad.append(
            "__afl_slot_claim is not a compare-and-swap: the code is ShimTableRace Cas=FALSE "
            "(the pre-fix plain store, which loses an edge with dropped_edges == 0)"
        )

    probe = fns.get("__afl_probe_slot", [])
    if not probe:
        bad.append("__afl_probe_slot not found")
    for f in probe:
        txt = parsed.text(f)
        # ShimTable.tla Settles: an empty slot is claimed (through the CAS), nothing else is.
        claims = parsed.calls_of(f, "__afl_slot_claim")
        if len(claims) != 1 or not any(
            re.search(r"edge_id\s*==\s*0", c) for c in parsed.guard_conditions(claims[0])
        ):
            bad.append(
                "__afl_probe_slot: expected one __afl_slot_claim call guarded by `edge_id == 0`"
            )
        # ShimTable.tla Settles: a different edge (live or stale) is skipped, not reclaimed.
        other = re.search(r"e\.edge_id\s*!=\s*edge_id\s*\)\s*return\s+0", txt)
        # ShimTable.tla Reclaim: a stale slot of the SAME edge is reclaimed in place, once,
        # after the live-count branch.
        live = re.search(r"\(e\.count\s*\^\s*tag\)\s*<\s*0x01000000u", txt)
        recl = parsed.calls_of(f, "__afl_slot_reclaim")
        if other is None:
            bad.append(
                "__afl_probe_slot: `if (e.edge_id != edge_id) return 0;` not found (Settles)"
            )
        if live is None:
            bad.append("__afl_probe_slot: live test `(e.count ^ tag) < 0x01000000u` not found")
        if len(recl) != 1:
            bad.append(
                f"__afl_probe_slot: expected one __afl_slot_reclaim call, found {len(recl)} (Reclaim)"
            )
        elif other and live:
            at = recl[0].start_byte - f.start_byte
            if not (other.start() < live.start() < at):
                bad.append("__afl_probe_slot: order is no longer other-edge, live bump, reclaim")
        # ShimTable.tla CMax: the live count saturates instead of wrapping to 0.
        if not re.search(r"\(e\.count\s*&\s*0x00FFFFFFu\)\s*!=\s*0x00FFFFFFu", txt):
            bad.append("__afl_probe_slot: saturating-count guard not found (LiveCounted)")
        # ShimTableRace.tla: the only plain store allowed outside the CAS is the count bump.
        for n in _walk(f):
            if n.type == "assignment_expression":
                lhs = parsed.text(n.child_by_field_name("left")).replace(" ", "")
                if lhs.startswith("area[") and not lhs.endswith(".count"):
                    bad.append(
                        f"__afl_probe_slot: plain store to `{lhs}` (line {n.start_point[0] + 1}); "
                        "a store outside the CAS brings back the claim race"
                    )

    # ShimTableRace.tla GiveUp: a lost claim goes on to the next slot. Returning the slot's
    # result as the run's result ends the run there.
    runs = fns.get("__afl_probe_run", [])
    if not runs:
        bad.append("__afl_probe_run not found")
    for f in runs:
        if re.search(r"\breturn\s+__afl_probe_slot\s*\(", parsed.text(f)):
            bad.append(
                "__afl_probe_run returns __afl_probe_slot's result: the code is ShimTableRace "
                "GiveUp=TRUE (a lost claim drops the edge with slots free)"
            )

    # ShimTable.tla Gens: the tag is 8 bits.
    if not re.search(
        r"#define\s+__AFL_GEN_MASK\s+0x[fF]{2}u?\b", parsed.src.decode("utf-8", "replace")
    ):
        bad.append("__AFL_GEN_MASK is no longer 0xFF (ShimTable Gens = 256, the wrap period)")

    # ShimTable.tla Reset: generation advances, and on return to 0 the whole table is zeroed.
    wipes = []
    for name, defs in fns.items():
        for f in defs:
            adv = re.search(r"__afl_generation\s*=\s*\(gen\s*\+\s*1\)", parsed.text(f))
            for n in _walk(f):
                if n.type != "if_statement":
                    continue
                cond = parsed.text(n.child_by_field_name("condition"))
                if re.fullmatch(r"\(\s*__afl_generation\s*==\s*0\s*\)", cond):
                    body = parsed.text(n.child_by_field_name("consequence"))
                    wipes.append((name, bool(adv), body))
    if not wipes:
        bad.append("no `if (__afl_generation == 0)` wipe found (WipeOnWrap)")
    for name, adv, body in wipes:
        if not adv:
            bad.append(f"{name}: wipe is not in the function that advances __afl_generation")
        if not (re.search(r"\.edge_id\s*=\s*0", body) and re.search(r"\.count\s*=\s*0", body)):
            bad.append(f"{name}: wipe does not zero both edge_id and count (WipeOnWrap)")

    # ShimTable.tla dropped: a window with no usable slot is counted, never silent.
    for name in ("__afl_probe_insert", "__afl_map_from_home"):
        defs = fns.get(name, [])
        if not defs:
            bad.append(f"{name} not found")
        for f in defs:
            if not parsed.calls_of(f, "__afl_note_drop"):
                bad.append(f"{name}: no __afl_note_drop call (dropped edges would be silent)")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--c", type=Path, default=_ROOT / C_SOURCE)
    args = ap.parse_args(argv)
    parsed = c_frontend.parse(args.c)
    bad = check_c(parsed)
    for b in bad:
        print(f"[drift] {b}")
    print(f"[*] {args.c}: {len(parsed.functions)} functions parsed, {len(bad)} drift finding(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
