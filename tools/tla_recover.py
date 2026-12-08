#!/usr/bin/env python3
"""Recoverability check over a TLC state graph: AG EF goal.

LTL ``<>goal`` under fairness cannot say "the environment may fail forever, but
if it ever behaves, the machine comes back": a spawn that fails on every try is
a legal behaviour, and the generated specs choose syscall outcomes inside one
step, so fairness cannot be put on the success branch. What the wedge bug needs
is weaker and exact: from every reachable state some path reaches a goal state.
A state with no such path is a *wedge*: no sequence of calls and no environment
outcome gets the machine back.

    java -cp tla2tools.jar tlc2.TLC -dump dot,actionlabels g.dot ...
    python tools/tla_recover.py g.dot --start 'ready |-> TRUE' --goal 'ready |-> TRUE' \\
        --skip-action Call_stop --max-calls 4

* ``--start``: regex an initial state must match (a failed ``__init__`` is discarded
  by the caller, so it is not a start).
* ``--goal``: regex a recovered state matches.
* ``--skip-action``: edges never taken by the production caller (``stop`` is the
  caller's close, not a failure).
* Bounded runs end in sinks, so a state is judged only with ``--slack`` calls of
  budget left (default 2): a wedge is "no goal in reach", not "ran out of calls".
* ``--unjudged``: regex for states the bound makes undecidable (e.g. every modelled
  spawn used: ``nproc \\|-> 3``). They stay in the graph but are never reported.

Or one command per machine (``python tools/tla_extract.py <machine> --check`` first, to
write the spec)::

    python tools/tla_recover.py --machine persistent

Exit 0: no wedge. Exit 1: wedge found (shortest trace printed). Exit 2: no spec or jar.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

_NODE = re.compile(r'^(-?\d+) \[label="(.*)"(,style = filled)?\];?$')
_EDGE = re.compile(r'^(-?\d+) -> (-?\d+) \[label="([^"]*)"')
# machine -> (TLA module, find_wedges kwargs). ``Call_stop`` is the caller's close, not a
# failure; ``nproc`` at MaxProcs means every modelled spawn is used (bound, not a wedge).
RECOVERY = {
    "persistent": (
        "PersistentLoader",
        {
            "start": r"ready \|-> TRUE",
            "goal": r"ready \|-> TRUE",
            "skip": {"Call_stop"},
            "unjudged": r"nproc \|-> {max_procs}",
        },
    ),
}
_FIELDS = ("ready", "restarting", "proc", "last", "ret", "calls", "setup")


_BOUND_RE = re.compile(r"\b(MaxProcs|MaxCalls)\s*=\s*(\d+)")


def cfg_bounds(cfg: Path) -> tuple[int, int]:
    """``(MaxProcs, MaxCalls)`` the spec was generated with (tla_extract writes them)."""
    found = dict(_BOUND_RE.findall(cfg.read_text()))
    return int(found["MaxProcs"]), int(found["MaxCalls"])


def parse_dot(text: str):
    """``(labels, initial, edges)`` from a TLC ``-dump dot,actionlabels`` file."""
    labels: dict[str, str] = {}
    initial: set[str] = set()
    edges: set[tuple[str, str, str]] = set()
    for line in text.splitlines():
        m = _NODE.match(line)
        if m:
            labels[m.group(1)] = m.group(2).replace("\\n", " ").replace('\\"', '"')
            if m.group(3):
                initial.add(m.group(1))
            continue
        m = _EDGE.match(line)
        if m:
            edges.add((m.group(1), m.group(2), m.group(3)))
    return labels, initial, edges


def _field(label: str, name: str) -> str:
    m = re.search(rf"\b{name} \|-> (\"[^\"]*\"|[^,\]\s]+)", label)
    return m.group(1) if m else "?"


def _calls(label: str) -> int:
    v = _field(label, "calls")
    return int(v) if v.lstrip("-").isdigit() else 0


def find_wedges(
    labels, initial, edges, *, start, goal, skip=(), max_calls=None, slack=2, unjudged=None
):
    """``(wedge_states, parent, reachable)``; *parent* maps a state to ``(prev, action)``."""
    fwd: dict[str, list[tuple[str, str]]] = {}
    rev: dict[str, list[str]] = {}
    for a, b, act in edges:
        if act in skip:
            continue
        fwd.setdefault(a, []).append((b, act))
        rev.setdefault(b, []).append(a)

    start_re, goal_re = re.compile(start), re.compile(goal)
    starts = [s for s in initial if start_re.search(labels[s])]
    parent: dict[str, tuple[str | None, str]] = {s: (None, "Init") for s in starts}
    queue = deque(starts)
    while queue:
        a = queue.popleft()
        for b, act in fwd.get(a, ()):
            if b not in parent:
                parent[b] = (a, act)
                queue.append(b)

    # Backward from every reachable goal state, inside the reachable set.
    ok = {s for s in parent if goal_re.search(labels[s])}
    queue = deque(ok)
    while queue:
        b = queue.popleft()
        for a in rev.get(b, ()):
            if a in parent and a not in ok:
                ok.add(a)
                queue.append(a)

    skip_re = re.compile(unjudged) if unjudged else None
    wedges = [
        s
        for s in parent
        if s not in ok
        and (max_calls is None or _calls(labels[s]) <= max_calls - slack)
        and not (skip_re and skip_re.search(labels[s]))
    ]
    return wedges, parent, ok


def trace(state, parent, labels):
    steps = []
    while state is not None:
        prev, act = parent[state]
        steps.append((act, labels[state]))
        state = prev
    return list(reversed(steps))


def dump_graph(machine: str, out: Path | None, dot: Path) -> int:
    """Run TLC over the generated spec of *machine*, dumping its state graph to *dot*."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tla_extract

    module = RECOVERY[machine][0]
    out = out or Path.home() / "fuzzing" / "formal" / "tla" / machine
    jar = tla_extract.find_jar()
    if jar is None or not (out / f"{module}.tla").is_file():
        print(
            f"[!] need tools/vendor_tla.sh and `python tools/tla_extract.py {machine} --check`",
            file=sys.stderr,
        )
        return 2
    # -continue: a violation must not cut the graph short (unexpanded states read as wedges).
    with tempfile.TemporaryDirectory() as meta:
        cmd = [
            "java", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
            "-deadlock", "-continue", "-workers", "1", "-cleanup", "-metadir", meta,
            "-dump", "dot,actionlabels", str(dot), "-config", f"{module}.cfg", module,
        ]  # fmt: skip
        log = subprocess.run(cmd, cwd=out, capture_output=True, text=True, check=False).stdout
    if tla_extract._DONE in log and dot.is_file():
        return 0

    print(f"[!] TLC gave no full graph:\n{log[-2000:]}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dot", type=Path, nargs="?")
    ap.add_argument("--machine", choices=sorted(RECOVERY))
    ap.add_argument(
        "--out", type=Path, help="with --machine: spec dir (default ~/fuzzing/formal/tla/<m>/)"
    )
    ap.add_argument("--start")
    ap.add_argument("--goal")
    ap.add_argument("--skip-action", action="append", default=[])
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--slack", type=int, default=2)
    ap.add_argument("--unjudged", help="regex: states the bound makes undecidable")
    args = ap.parse_args(argv)

    if not args.machine:
        if args.dot is None or not (args.start and args.goal):
            ap.error("give --machine, or a dot file with --start and --goal")
        return _judge(args, args.dot, {}, None)

    module, spec = RECOVERY[args.machine]
    out = args.out or Path.home() / "fuzzing" / "formal" / "tla" / args.machine
    cfg = out / f"{module}.cfg"
    if not cfg.is_file():
        print(
            f"[!] no {cfg}: run `python tools/tla_extract.py {args.machine} --check`",
            file=sys.stderr,
        )
        return 2
    max_procs, max_calls = cfg_bounds(cfg)
    spec = {**spec, "unjudged": spec["unjudged"].format(max_procs=max_procs)}
    if args.dot is not None:
        return _judge(args, args.dot, spec, max_calls)

    with tempfile.TemporaryDirectory() as tmp:
        dot = Path(tmp) / "graph.dot"
        if (rc := dump_graph(args.machine, out, dot)) != 0:
            return rc
        return _judge(args, dot, spec, max_calls)


def _judge(args, dot: Path, spec: dict, max_calls: int | None) -> int:
    """Wedges of the graph in *dot*: 0 none, 1 found, 2 no start state (no verdict)."""
    labels, initial, edges = parse_dot(dot.read_text())
    wedges, parent, ok = find_wedges(
        labels,
        initial,
        edges,
        start=args.start or spec["start"],
        goal=args.goal or spec["goal"],
        skip=set(args.skip_action) or spec.get("skip", set()),
        max_calls=args.max_calls if args.max_calls is not None else max_calls,
        slack=args.slack,
        unjudged=args.unjudged or spec.get("unjudged"),
    )
    if not parent:
        print("[!] no initial state matches --start: nothing judged", file=sys.stderr)
        return 2

    print(f"[*] {len(parent)} reachable, {len(ok)} can reach the goal, {len(wedges)} wedged")
    if not wedges:
        return 0
    worst = min(wedges, key=lambda s: len(trace(s, parent, labels)))
    print("shortest trace to a wedge:")
    for i, (act, lab) in enumerate(trace(worst, parent, labels)):
        print("  ", i, act, " ".join(f"{f}={_field(lab, f)}" for f in _FIELDS))
    return 1


if __name__ == "__main__":
    sys.exit(main())
