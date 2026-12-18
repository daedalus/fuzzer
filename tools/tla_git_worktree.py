"""Explicit-state TLA+ model of the crash bisector's throwaway git worktree.

Drives the real ``CrashBisector.run`` (``services/crash_bisect.py``) and its
``GitWorktree`` (``adapters/git_worktree.py``) against a scripted git
(``subprocess.run``), ``mkdtemp`` and ``rmtree``. Every choice is a branch and
every branch is run (``tla_extract.py git_worktree``)::

    git      each call: ok, fails (rc 128), or SIGINT before / after its effect
             (at most one fault per run)
    history  c0 (good) .. c2 (bad); first crashing commit k in {1, 2};
             any probe may not build (skip)
    output   first-bad line in git 2.43 or 2.56 form; every subject benign or
             git's own "only 'skip'ped" line
    caller   repo at /repo with HEAD, its own bisect state and a stale worktree
             entry (an unmounted disk): none of it ours to change

Scripted git semantics were checked against git 2.43 (worktree remove of a
missing dir drops the entry; prune drops every stale entry; a mark after the
verdict prints it again). Not modeled: two faults in one run, SIGINT between
``mkdtemp`` and its assignment, locale-translated output.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from fuzzer_tool.adapters import git_worktree as _gw
from fuzzer_tool.services import crash_bisect as _cb

REPO = "/repo"
COMMITS = 3  # c0 good .. c2 bad
MAX_STEPS = COMMITS  # bisect start + marks: a correct run needs fewer
SHAS = tuple(f"{0xA + i:x}" * 40 for i in range(COMMITS))
_REVS = {"G": SHAS[0], "B": SHAS[-1], "HEAD": SHAS[-1]}
_SKIP_LINE = "There are only 'skip'ped commits left to test."
_FIRST_BAD = ("{} is the first bad commit", "{} is the first 'bad' commit")  # 2.43, 2.56
_CALLER_WRITES = ("checkout", "clean", "bisect", "reset")
_FLAGS = ("touched", "misreport", "crash")


class _Fault(Enum):
    OK = 0
    FAIL = 1  # rc 128, no effect
    INTR_BEFORE = 2  # SIGINT before git acts
    INTR_AFTER = 3  # SIGINT after git acted, before the caller sees rc


class _Pc(Enum):
    SETUP = "setup"
    BODY = "body"
    CLEANUP = "cleanup"
    DONE = "done"  # run() returned or raised CrashBisectError
    INTR = "intr"  # KeyboardInterrupt escaped


class _Diverged(BaseException):
    """Bisect ran past MAX_STEPS: ends the path (no code may catch it)."""


class _Choices:
    """Replays a prefix of choice indices, then takes 0; records arities."""

    def __init__(self, prefix: tuple[int, ...]) -> None:
        self.prefix = prefix
        self.taken: list[int] = []
        self.arity: list[int] = []

    def pick(self, n: int) -> int:
        k = len(self.taken)
        i = self.prefix[k] if k < len(self.prefix) else 0
        self.taken.append(i)
        self.arity.append(n)
        return i


class _World:
    """One run: choices, the scripted repo, flags and the states passed."""

    def __init__(self, prefix: tuple[int, ...]) -> None:
        self.choices = _Choices(prefix)
        self.faulted = False
        self.dirs: set[str] = set()  # our temp dirs on disk
        self.admin: dict[str, str] = {}  # our worktree entries: dir -> HEAD
        self.stale = True  # caller's stale worktree entry
        self.bisect: dict[str, list] = {}  # dir -> [good idx, bad idx, skipped]
        self.said: tuple | None = None  # git's verdict: ("found", sha) / ("skipped", shas)
        self.style: dict[str, int] = {}  # lazily chosen output styles
        self.k = 1 + self.choices.pick(COMMITS - 1)
        self.steps = 0
        self.pc = _Pc.SETUP
        self.outcome = "none"
        self.flags = dict.fromkeys(_FLAGS, False)
        self.dead = False
        self.path: list[dict] = []

    def pick_style(self, name: str, n: int) -> int:
        if name not in self.style:
            self.style[name] = self.choices.pick(n)
        return self.style[name]

    def snap(self) -> None:
        if self.dead:
            return
        self.path.append(
            dict(
                pc=self.pc.value,
                tmp=len(self.dirs),
                admin=len(self.admin),
                stale=self.stale,
                steps=self.steps,
                outcome=self.outcome,
                **self.flags,
            )
        )


_W = _World((0,))


# ── scripted git ────────────────────────────────────────────────────


def _subject(i: int) -> str:
    return _SKIP_LINE if _W.pick_style("subject", 2) else f"c{i}"


def _verdict(d: str) -> tuple[int, str]:
    """git bisect_next: next midpoint, the first bad commit, or skipped-only."""
    good, bad, skipped = _W.bisect[d]
    left = [i for i in range(good + 1, bad) if i not in skipped]
    if bad - good == 1:
        _W.said = ("found", SHAS[bad])
        line = _FIRST_BAD[_W.pick_style("format", len(_FIRST_BAD))].format(SHAS[bad])
        return 0, f"{line}\ncommit {SHAS[bad]}\n\n    {_subject(bad)}\n"
    if not left:
        cands = (SHAS[bad], *(SHAS[i] for i in sorted(skipped)))
        _W.said = ("skipped", cands)
        body = "\n".join(cands)
        return 2, f"{_SKIP_LINE}\nThe first bad commit could be any of:\n{body}\n"
    mid = left[len(left) // 2]
    _W.admin[d] = SHAS[mid]
    return 0, f"Bisecting: 0 revisions left to test\n[{SHAS[mid]}] {_subject(mid)}\n"


def _tick() -> None:
    """One bisect start or mark; past MAX_STEPS the run has diverged."""
    _W.steps += 1
    if _W.steps <= MAX_STEPS:
        return
    _W.snap()
    _W.dead = True
    raise _Diverged


def _bisect(d: str, args: list[str]) -> tuple[int, str]:
    if args[0] == "start":
        _W.bisect[d] = [SHAS.index(args[2]), SHAS.index(args[1]), set()]
        return _verdict(d)
    if d not in _W.bisect:
        return 128, "fatal: not bisecting"
    at = SHAS.index(_W.admin[d])
    state = _W.bisect[d]
    if args[0] == "skip":
        state[2].add(at)
    else:
        state[0 if args[0] == "good" else 1] = at
    return _verdict(d)


def _worktree(args: list[str]) -> tuple[int, str]:
    if args[0] == "prune":
        _W.stale = False  # the caller's unmounted worktree goes too
        _W.admin = {k: v for k, v in _W.admin.items() if k in _W.dirs}
        return 0, ""
    if args[0] == "add":
        d = args[-2]
        if d not in _W.dirs:
            return 128, "fatal: not a directory"
        _W.admin[d] = SHAS[-1]
        return 0, ""
    d = args[-1]
    if d not in _W.admin:
        return 128, f"fatal: '{d}' is not a working tree"
    del _W.admin[d]  # remove --force: also when the dir is already gone
    _W.dirs.discard(d)
    return 0, ""


def _effect(args: list[str], cwd: str) -> tuple[int, str]:
    """What git does; caller-state writes are flagged, never applied."""
    if args[0] == "bisect":
        _tick()
    if cwd != REPO and (cwd not in _W.admin or cwd not in _W.dirs):
        return 128, "fatal: not a git repository"
    if cwd == REPO and args[0] in _CALLER_WRITES:
        _W.flags["touched"] = True
        return 0, ""

    cmd = args[0]
    if cmd == "worktree":
        return _worktree(args[1:])
    if cmd == "bisect":
        return _bisect(cwd, args[1:])
    if cmd == "checkout":
        _W.admin[cwd] = args[-1]
        return 0, ""
    if cmd == "rev-parse" and args[1] == "--verify":
        return 0, _REVS.get(args[2].split("^")[0], args[2].split("^")[0]) + "\n"
    if cmd == "rev-parse" and args[1] == "HEAD":
        return 0, _W.admin[cwd] + "\n"
    if cmd == "log":
        return 0, _subject(SHAS.index(args[-1])) + "\n"
    return 0, ".git\n"  # rev-parse --git-dir, clean


def _phase(args: list[str]) -> None:
    if args[:2] in (["worktree", "remove"], ["worktree", "prune"]):
        _W.pc = _Pc.CLEANUP
    elif _W.pc is _Pc.SETUP and args[:2] == ["worktree", "add"]:
        _W.pc = _Pc.BODY


def _run(cmd, cwd=None, **_kw) -> subprocess.CompletedProcess:
    """``subprocess.run`` for ``git``: one fault choice per call until one is taken."""
    args = list(cmd[1:])
    if _W.dead:  # diverged: the path has ended, cleanup is not explored
        return subprocess.CompletedProcess(cmd, 0, "", "")
    _phase(args)
    fault = _Fault.OK if _W.faulted else _Fault(_W.choices.pick(len(_Fault)))
    _W.faulted = fault is not _Fault.OK
    if fault is _Fault.INTR_BEFORE:
        raise KeyboardInterrupt
    rc, out = (128, "fatal: injected") if fault is _Fault.FAIL else _effect(args, cwd or REPO)
    _W.snap()
    if fault is _Fault.INTR_AFTER:
        raise KeyboardInterrupt
    return subprocess.CompletedProcess(cmd, rc, out, "")


def _mkdtemp(prefix: str = "tmp") -> str:
    d = f"/tmp/{prefix}{len(_W.path)}"
    _W.dirs.add(d)
    _W.snap()
    return d


def _rmtree(path, ignore_errors: bool = False) -> None:
    _W.dirs.discard(str(path))
    _W.snap()


def _probe(self, wt) -> _cb.BisectVerdict:
    """Build + run at the worktree HEAD: unbuildable (skip) or crash iff >= k."""
    self._probes += 1
    if _W.choices.pick(2):
        self._skipped += 1
        return _cb.BisectVerdict.SKIP
    at = SHAS.index(_W.admin[str(wt.path)])
    return _cb.BisectVerdict.CRASH if at >= _W.k else _cb.BisectVerdict.CLEAN


@contextmanager
def _patched() -> Iterator[None]:
    saved = (_gw.subprocess, _gw.tempfile, _gw.shutil, _cb.CrashBisector._probe)
    _gw.subprocess = SimpleNamespace(run=_run, CompletedProcess=subprocess.CompletedProcess)
    _gw.tempfile = SimpleNamespace(mkdtemp=_mkdtemp)
    _gw.shutil = SimpleNamespace(rmtree=_rmtree)
    _cb.CrashBisector._probe = _probe
    try:
        yield
    finally:
        _gw.subprocess, _gw.tempfile, _gw.shutil, _cb.CrashBisector._probe = saved


# ── one run ─────────────────────────────────────────────────────────


def _judge(culprit: str | None, err: str | None) -> None:
    """Misreport: a culprit or skipped-only set that git did not print."""
    if culprit is not None:
        _W.flags["misreport"] = _W.said != ("found", culprit)
        _W.outcome = "culprit"
        return
    if err is None or "only skipped" not in err:
        _W.outcome = "error"
        return
    _W.outcome = "skipped"
    said = _W.said or ("none", ())
    named = {c for c in err.split(": ", 1)[1].split(", ") if c}
    _W.flags["misreport"] = said[0] != "skipped" or named != {s[:12] for s in said[1]}


def _run_once(prefix: tuple[int, ...], crash_file: str) -> _World:
    global _W
    _W = _World(prefix)
    _W.snap()
    bisector = _cb.CrashBisector(REPO, "target", crash_file, "true")
    try:
        _judge(bisector.run(good="G", bad="B").culprit, None)
        _W.pc = _Pc.DONE
    except _Diverged:
        return _W
    except _cb.CrashBisectError as e:
        _judge(None, str(e))
        _W.pc = _Pc.DONE
    except KeyboardInterrupt:
        _W.pc, _W.outcome = _Pc.INTR, "intr"
    except Exception:  # noqa: BLE001 - any escape is the NoUncaught finding
        _W.pc, _W.flags["crash"] = _Pc.DONE, True
    _W.snap()
    return _W


# ── exploration ─────────────────────────────────────────────────────

_FIELDS = ("pc", "tmp", "admin", "stale", "steps", "outcome", *_FLAGS)


def _key(s: dict) -> tuple:
    return tuple(s[f] for f in _FIELDS)


def explore() -> tuple[dict, dict]:
    """Reached abstract states and edges over every choice sequence."""
    seen: dict[tuple, dict] = {}
    edges: dict[tuple, set] = {}
    stack: list[tuple[int, ...]] = [()]
    with tempfile.TemporaryDirectory(prefix="tla_git_worktree_") as tmp, _patched():
        crash = Path(tmp) / "crash.bin"
        crash.write_bytes(b"BOOM")
        while stack:
            prefix = stack.pop()
            w = _run_once(prefix, str(crash))
            for pos in range(len(prefix), len(w.choices.taken)):
                head = tuple(w.choices.taken[:pos])
                stack += [(*head, alt) for alt in range(1, w.choices.arity[pos])]
            keys = [_key(s) for s in w.path]
            for k, s in zip(keys, w.path, strict=True):
                seen.setdefault(k, s)
                edges.setdefault(k, set())
            for a, b in zip(keys, keys[1:], strict=False):
                if a != b:
                    edges[a].add(b)
    return seen, edges


# ── invariants and emission ─────────────────────────────────────────

_FINAL = '{"done", "intr"}'
_INV: dict[str, tuple[str, str, object]] = {
    "NoLeak": (
        "a finished run leaves no temp dir and no worktree entry of ours",
        f"w.pc \\in {_FINAL} => w.tmp = 0 /\\ w.admin = 0",
        lambda s: s["pc"] not in ("done", "intr") or s["tmp"] + s["admin"] == 0,
    ),
    "CallerUntouched": (
        "the caller's checkout, bisect state and stale worktrees are never changed",
        "~w.touched /\\ w.stale",
        lambda s: not s["touched"] and s["stale"],
    ),
    "NoMisreport": (
        "a reported culprit or skipped-only set is exactly what git printed",
        "~w.misreport",
        lambda s: not s["misreport"],
    ),
    "BoundedSteps": (
        "bisect start + marks stay within the commit count",
        f"w.steps <= {MAX_STEPS}",
        lambda s: s["steps"] <= MAX_STEPS,
    ),
    "NoUncaught": (
        "run() only returns, raises CrashBisectError, or passes SIGINT on",
        "~w.crash",
        lambda s: not s["crash"],
    ),
}
INVARIANTS = tuple(_INV)
# Liveness: every run finishes (a diverged bisect is a stuck state).
PROPERTIES = ("Terminates",)
_TERMINATES = f"Terminates == <>(w.pc \\in {_FINAL})"


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def literal(s: dict) -> str:
    """TLA+ record of an abstract state."""
    head = (
        f'[pc |-> "{s["pc"]}", tmp |-> {s["tmp"]}, admin |-> {s["admin"]}, '
        f'stale |-> {_b(s["stale"])}, steps |-> {s["steps"]}, outcome |-> "{s["outcome"]}"'
    )
    return head + "".join(f", {f} |-> {_b(s[f])}" for f in _FLAGS) + "]"


def emit(seen: dict, edges: dict) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Terminates``."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    init = _key(next(iter(seen.values())))
    out = [
        "---- MODULE GitWorktree ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* every run finishes.", _TERMINATES, ""]
    out += [f"S{i} == {literal(seen[k])}" for i, k in enumerate(keys)]
    out += ["", f"Init == w = S{idx[init]}", "", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[t]}"
        for k in keys
        for t in sorted(edges[k], key=repr)
    ]
    out += ["  \\/ FALSE", "", "Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "GitWorktree", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
