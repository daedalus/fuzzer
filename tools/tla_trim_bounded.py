"""Explicit-state TLA+ model of libc_mem's bounded malloc_trim.

Drives the real ``trim_heap`` / ``_trim_bounded`` under a scripted
``threading`` and ``malloc_trim``; every outcome the scheduler could pick is a
choice point, and every choice sequence is run (``tla_extract.py trim_bounded``)::

    env     before each call: an in-process abandon may taint the heap;
            a late worker may finish
    caller  trim_heap -> tainted? -> Thread.start -> join(deadline) -> is_alive?
                                                                       | alive: taint
    worker  malloc_trim returns in time, returns late, or hangs (arena lock held)

Not modeled: a second concurrent caller (every ``trim_heap`` caller runs on the
fuzz loop's thread) and the RSS arithmetic.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum

from fuzzer_tool.adapters import libc_mem as _lm

CALLS = 3  # trim_heap calls per run
_DEADLINE = _lm._TRIM_TIMEOUT_S  # production deadline, read before any patch
_REAL_TAINT = _lm.mark_heap_tainted  # env taint: the abandon path, never patched
_FLAGS = ("after_taint", "unbounded", "direct", "crash")


class _Fate(Enum):
    RETURNS = 0  # in time or late, a scheduler choice at join
    HANGS = 1  # an arena lock is held: malloc_trim never returns


class _Pc(Enum):
    IDLE = "idle"
    JOIN = "join"
    ALIVE = "alive"
    BLOCKED = "blocked"  # join with no deadline on a hung worker


class _Blocked(BaseException):
    """The caller waits forever: ends the path (no code may catch it)."""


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
    """One run: choices, live workers, flags and the states passed."""

    def __init__(self, prefix: tuple[int, ...]) -> None:
        self.choices = _Choices(prefix)
        self.calls = 0
        self.workers: list[_Thread] = []
        self.in_worker = False
        self.flags = dict.fromkeys(_FLAGS, False)
        self.path: list[dict] = []

    def snap(self, pc: _Pc) -> None:
        hung = sum(t.fate is _Fate.HANGS for t in self.workers)
        self.path.append(
            dict(
                calls=self.calls,
                pc=pc.value,
                tainted=_lm._heap_tainted,
                hung=hung,
                slow=len(self.workers) - hung,
                **self.flags,
            )
        )


_W = _World(())


def _bounded(timeout) -> bool:
    return timeout is not None and 0 < timeout <= _DEADLINE


class _Thread:
    """``threading.Thread`` whose run, join and liveness are scheduler choices."""

    def __init__(self, target, args=(), daemon=None, name=None) -> None:
        self._target, self._args = target, args
        self.fate: _Fate | None = None

    def start(self) -> None:
        _W.flags["after_taint"] |= _lm._heap_tainted
        self.fate = _Fate(_W.choices.pick(len(_Fate)))
        _W.workers.append(self)

    def join(self, timeout=None) -> None:
        _W.flags["unbounded"] |= not _bounded(timeout)
        _W.snap(_Pc.JOIN)
        if self.fate is _Fate.HANGS:
            if timeout is None:
                raise _Blocked
            return

        # Returns: within the deadline, or (deadline given) after it.
        if timeout is None or _W.choices.pick(2) == 0:
            self.finish()

    def is_alive(self) -> bool:
        _W.snap(_Pc.ALIVE)
        # A late worker may return between the join timeout and this check.
        if self in _W.workers and self.fate is _Fate.RETURNS and _W.choices.pick(2):
            self.finish()
        return self in _W.workers

    def finish(self) -> None:
        _W.in_worker = True
        self._target(*self._args)
        _W.in_worker = False
        _W.workers.remove(self)


class _ThreadingShim:
    Thread = _Thread


def _trim_shim(pad: int) -> int:
    # malloc_trim on the caller's own thread blocks it with no deadline.
    _W.flags["direct"] |= not _W.in_worker
    return 0


class _Quiet:
    def error(self, *a, **k) -> None:
        pass


@contextmanager
def _patched() -> Iterator[None]:
    saved = (_lm.threading, _lm._malloc_trim, _lm.log, _lm._heap_tainted)
    _lm.threading, _lm._malloc_trim, _lm.log = _ThreadingShim(), _trim_shim, _Quiet()
    try:
        yield
    finally:
        _lm.threading, _lm._malloc_trim, _lm.log, _lm._heap_tainted = saved


# ── one run ─────────────────────────────────────────────────────────


def _env() -> None:
    """Between calls: maybe an in-process abandon, maybe late workers finish."""
    if _W.choices.pick(2):
        _REAL_TAINT()
    late = [t for t in _W.workers if t.fate is _Fate.RETURNS]
    if late and _W.choices.pick(2):
        for t in late:
            t.finish()


def _run(prefix: tuple[int, ...]) -> _World:
    global _W
    _W = _World(prefix)
    _lm._heap_tainted = False
    _W.snap(_Pc.IDLE)
    for _ in range(CALLS):
        _env()
        _W.snap(_Pc.IDLE)
        try:
            _lm.trim_heap()
        except _Blocked:
            _W.snap(_Pc.BLOCKED)
            return _W
        except Exception:  # noqa: BLE001 - any escape is the NoUncaught finding
            _W.flags["crash"] = True
        _W.calls += 1
    _W.snap(_Pc.IDLE)
    return _W


# ── exploration ─────────────────────────────────────────────────────


def _key(s: dict) -> tuple:
    return tuple(s[f] for f in ("calls", "pc", "tainted", "hung", "slow", *_FLAGS))


def explore() -> tuple[dict, dict]:
    """Reached abstract states and edges over every choice sequence."""
    seen: dict[tuple, dict] = {}
    edges: dict[tuple, set] = {}
    stack: list[tuple[int, ...]] = [()]
    with _patched():
        while stack:
            prefix = stack.pop()
            w = _run(prefix)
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

_INV: dict[str, tuple[str, str, object]] = {
    "OneOutstanding": (
        "at most one trim thread is outstanding",
        "w.hung + w.slow <= 1",
        lambda s: s["hung"] + s["slow"] <= 1,
    ),
    "NoTrimAfterTaint": (
        "no trim thread starts once the heap is tainted",
        "~w.after_taint",
        lambda s: not s["after_taint"],
    ),
    "RunningTainted": (
        "a worker left running past the deadline taints the heap",
        '(w.pc = "idle" /\\ w.hung + w.slow > 0) => w.tainted',
        lambda s: s["pc"] != "idle" or not s["hung"] + s["slow"] or s["tainted"],
    ),
    "JoinBounded": (
        "every join waits at most the deadline",
        "~w.unbounded",
        lambda s: not s["unbounded"],
    ),
    "NoDirectTrim": (
        "malloc_trim never runs on the caller's thread",
        "~w.direct",
        lambda s: not s["direct"],
    ),
    "NoUncaught": ("trim_heap never raises", "~w.crash", lambda s: not s["crash"]),
}
INVARIANTS = tuple(_INV)
# Liveness: a caller inside trim_heap always gets back (never stuck in join).
PROPERTIES = ("Returns",)
_RETURNS = 'Returns == [](w.pc # "idle" => <>(w.pc = "idle"))'


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def literal(s: dict) -> str:
    """TLA+ record of an abstract state."""
    head = (
        f'[calls |-> {s["calls"]}, pc |-> "{s["pc"]}", tainted |-> {_b(s["tainted"])}, '
        f"hung |-> {s['hung']}, slow |-> {s['slow']}"
    )
    return head + "".join(f", {f} |-> {_b(s[f])}" for f in _FLAGS) + "]"


def emit(seen: dict, edges: dict) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Returns``."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    init = _key(next(iter(seen.values())))
    out = [
        "---- MODULE TrimBounded ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* a caller inside trim_heap always returns.", _RETURNS, ""]
    out += [f"S{i} == {literal(seen[k])}" for i, k in enumerate(keys)]
    out += ["", f"Init == w = S{idx[init]}", "", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[t]}"
        for k in keys
        for t in sorted(edges[k], key=repr)
    ]
    out += ["  \\/ FALSE", "", "Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "TrimBounded", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
