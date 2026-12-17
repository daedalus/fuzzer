"""Explicit-state TLA+ model of crc_engine's engine cache and lazy merge levels.

Runs the real ``crc_engine.fold`` (``_EngineCache.get`` then ``CrcEngine.fold``)
on two real threads under a cooperative scheduler: a thread runs only when the
scheduler hands it the turn, and parks again at the next scheduling point, so
every interleaving of those points is explored (``tla_extract.py crc_cache``)::

    point            atomic step that follows it
    get / pop / len  OrderedDict op (lock-free hit path, double-check, LRU, seen counts)
    set / popitem    insert, evict
    acquire          a lock; enabled only while the lock is free
    build            CrcEngine.__init__ of a missed model
    tables           one lazy merge level (CrcEngine._merge_levels)

Bounds are shrunk so every path stays live: one engine, one tracked cold
model, 4 lanes (2 merge levels), lanes from 512 B, build after 1 KiB.
Results are checked against a bitwise LFSR, levels against a sequential build.

Not modeled: OrderedDict internals (each op is atomic, as in CPython with the
GIL), ``has`` / ``clear`` / ``sizes``, the slice-only path.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from fuzzer_tool.core import crc_engine as _ce
from fuzzer_tool.core.berlekamp_massey import _crc_table

_REAL_ENGINE = _ce.CrcEngine
_REAL_TABLES = _ce._tables_from_basis

# Shrunk production bounds (see module docstring).
_BOUNDS = dict(
    _BUILD_BYTES=1024, _MAX_ENGINES=1, _MAX_TRACKED=1, _LANES_MIN_BYTES=512, _MAX_LANES=4
)
MAX_ENGINES = _BOUNDS["_MAX_ENGINES"]
MAX_TRACKED = _BOUNDS["_MAX_TRACKED"]
LEVELS = 2  # merge levels of 4 lanes
_SMALL, _BIG = 512, 1024  # below / at the build threshold
_WIDTH = 32
_TIDS = (1, 2)


@dataclass(frozen=True)
class _Model:
    name: str
    poly: int
    order: _ce.BitOrder

    @property
    def table(self) -> tuple[int, ...]:
        return _crc_table(self.poly, _WIDTH, self.order is _ce.BitOrder.LSB_FIRST)


_A = _Model("A", 0xEDB88320, _ce.BitOrder.LSB_FIRST)  # CRC-32, reflected
_B = _Model("B", 0x04C11DB7, _ce.BitOrder.MSB_FIRST)  # CRC-32/MPEG-2 register
_BY_TABLE = {m.table: m for m in (_A, _B)}

# Thread 1 ops, thread 2 ops: (model, bytes).
SCENARIOS = {
    "race": (((_A, _BIG),), ((_A, _BIG),)),  # build race and level race on one model
    "evict": (((_A, _BIG), (_A, _BIG)), ((_B, _BIG),)),  # lock-free hit vs eviction
    "cold": (((_A, _SMALL), (_A, _SMALL)), ((_B, _SMALL), (_B, _SMALL))),  # seen LRU
}


def _data(n: int) -> bytes:
    return bytes((i * 131 + 7) & 0xFF for i in range(n))


def _bitwise(m: _Model, reg: int, data: bytes) -> int:
    """Oracle: bit-at-a-time LFSR, independent of any table."""
    mask = (1 << _WIDTH) - 1
    top = _WIDTH - 1
    for byte in data:
        if m.order is _ce.BitOrder.LSB_FIRST:
            reg ^= byte
            for _ in range(8):
                reg = (reg >> 1) ^ ((reg & 1) * m.poly)
            continue
        reg ^= byte << (_WIDTH - 8)
        for _ in range(8):
            reg = ((reg << 1) ^ (((reg >> top) & 1) * m.poly)) & mask
    return reg


_REG = 0xFFFFFFFF


def _reference() -> tuple[dict, dict, dict]:
    """Expected CRC per (model, n), merge levels and bases per model, built sequentially."""
    crc = {(m.name, n): _bitwise(m, _REG, _data(n)) for m in (_A, _B) for n in (_SMALL, _BIG)}
    levels, bases = {}, {}
    for m in (_A, _B):
        e = _REAL_ENGINE(m.table, _WIDTH, m.order)
        bases[m.name] = [e._basis.copy()]
        for j in range(1, LEVELS + 1):
            e._merge_levels(j)
            bases[m.name].append(e._basis.copy())
        levels[m.name] = list(e._levels)
    return crc, levels, bases


# ── scheduler ───────────────────────────────────────────────────────


class _Abort(BaseException):
    """Unwinds a parked thread when its run is cut short (no code may catch it)."""


class _Thread:
    def __init__(self, tid: int, ops) -> None:
        self.tid, self.ops = tid, ops
        self.op = 0
        self.steps = 0
        self.obs: list = []  # what this op has observed so far: its locals
        self.label = "start"


class _Sched:
    """Hands the turn to one parked thread at a time; records the states passed."""

    def __init__(self, prefix: tuple[int, ...], scen: str, ref) -> None:
        self.prefix, self.scen = prefix, scen
        self.crc, self.levels, self.bases = ref
        self.taken: list[int] = []
        self.cv = threading.Condition()
        self.local = threading.local()
        self.turn: int | None = None
        self.parked: set[int] = set()
        self.alive: set[int] = set()
        self.abort = False
        self.locks: list[_Lock] = []
        self.engines: list[_Engine] = []
        self.cache: _ce._EngineCache | None = None
        self.flags = dict.fromkeys(_FLAGS, False)
        self.threads = {t: _Thread(t, ops) for t, ops in zip(_TIDS, SCENARIOS[scen], strict=True)}

    def me(self) -> _Thread | None:
        tid = getattr(self.local, "tid", None)
        return None if tid is None else self.threads[tid]

    def point(self, label: str) -> None:
        """Park the calling thread until it is handed the turn (main thread: no-op)."""
        th = self.me()
        if th is None:
            return
        with self.cv:
            th.label = label
            self.parked.add(th.tid)
            self.turn = None
            self.cv.notify_all()
            self.cv.wait_for(lambda: self.turn == th.tid or self.abort)
            if self.abort:
                raise _Abort
            self.parked.discard(th.tid)
            th.steps += 1

    def observe(self, what) -> None:
        th = self.me()
        if th is not None:
            th.obs.append(what)

    # -- worker ------------------------------------------------------

    def _body(self, th: _Thread) -> None:
        self.local.tid = th.tid
        try:
            self.point("start")
            for i, (m, n) in enumerate(th.ops):
                th.op, th.obs = i, []
                data = _data(n)
                got = _ce.fold(m.poly, _WIDTH, m.order, _REG, data, m.table)
                self.flags["wrong"] |= got is not None and got != self.crc[(m.name, n)]
            th.label = "done"
        except _Abort:
            th.label = "aborted"
        except Exception:  # noqa: BLE001 - any escape is the NoUncaught finding
            self.flags["crash"] = True
            th.label = "done"
        finally:
            with self.cv:
                self.alive.discard(th.tid)
                self.turn = None
                self.cv.notify_all()

    # -- abstract state ----------------------------------------------

    def _levels_bad(self) -> bool:
        for e in self.engines:
            want = self.levels[e.model.name]
            if len(e._levels) > len(want):
                return True
            if any(not np.array_equal(a, b) for a, b in zip(e._levels, want, strict=False)):
                return True
        return False

    def _basis_idx(self, e: _Engine) -> int:
        for j, b in enumerate(self.bases[e.model.name]):
            if np.array_equal(e._basis, b):
                return j
        return -1

    def snap(self) -> tuple[tuple, dict]:
        cache = self.cache
        engines = [(k, getattr(e, "serial", -1)) for k, e in OrderedDict.items(cache._engines)]
        seen = list(OrderedDict.items(cache._seen))
        holders = tuple(lk.holder for lk in self.locks)
        self.flags["bad_levels"] |= self._levels_bad()
        ths = [self.threads[t] for t in _TIDS]
        key = (
            self.scen,
            tuple((t.label, t.op, t.steps, tuple(t.obs)) for t in ths),
            holders,
            tuple(engines),
            tuple(seen),
            tuple((e.serial, len(e._levels), self._basis_idx(e)) for e in self.engines),
            tuple(self.flags.values()),
        )
        state = dict(
            scen=self.scen,
            pc=tuple(t.label for t in ths),
            op=tuple(t.op for t in ths),
            n=tuple(t.steps for t in ths),
            lock=_who(holders[0]),
            engines=tuple(_BY_KEY[k].name for k, _ in engines),
            nseen=len(seen),
            **self.flags,
        )
        return key, state

    # -- one run -----------------------------------------------------

    def _settle(self) -> None:
        with self.cv:
            self.cv.wait_for(lambda: self.turn is None and self.parked == self.alive)

    def _enabled(self) -> list[int]:
        """Parked threads that can step: an acquire waits for a free lock."""
        return [t for t in sorted(self.parked) if not _blocked(self, self.threads[t].label)]

    def run(self, expanded: set, stack: list) -> list[tuple[tuple, dict]]:
        """States along this run; stops at the first known state past the prefix."""
        workers = [
            threading.Thread(target=self._body, args=(th,), daemon=True)
            for th in self.threads.values()
        ]
        self.alive = set(self.threads)
        for w in workers:
            w.start()
        path = []
        try:
            while True:
                self._settle()
                key, state = self.snap()
                path.append((key, state))
                depth = len(self.taken)
                if depth >= len(self.prefix) and key in expanded:
                    break
                enabled = self._enabled()
                if depth >= len(self.prefix):
                    expanded.add(key)
                    stack += [(*self.taken, t) for t in enabled[1:]]
                if not enabled:
                    if self.alive:
                        self.flags["stuck"] = True
                        path.append(self.snap())
                    break
                pick = self.prefix[depth] if depth < len(self.prefix) else enabled[0]
                self.taken.append(pick)
                with self.cv:
                    self.turn = pick
                    self.cv.notify_all()
        finally:
            with self.cv:
                self.abort = True
                self.cv.notify_all()
            for w in workers:
                w.join()
        return path


def _who(tid: int | None) -> str:
    return "none" if tid is None else f"t{tid}"


def _blocked(s: _Sched, label: str) -> bool:
    return label.startswith("acquire") and s.locks[int(label.split(":")[1])].holder is not None


_S: _Sched | None = None


# ── shims ───────────────────────────────────────────────────────────


class _Lock:
    """``threading.Lock`` whose acquire is a scheduling point."""

    def __init__(self) -> None:
        self.id = len(_S.locks)
        self.holder: int | None = None
        _S.locks.append(self)

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        _S.point(f"acquire:{self.id}")
        th = _S.me()
        self.holder = 0 if th is None else th.tid
        return True

    def release(self) -> None:
        self.holder = None

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


class _ThreadingShim:
    Lock = _Lock


class _PointDict(OrderedDict):
    """OrderedDict whose ops are scheduling points; results feed the thread's locals."""

    def get(self, key, default=None):
        _S.point("get")
        v = super().get(key, default)
        _S.observe(("get", getattr(v, "serial", v)))
        return v

    def __setitem__(self, key, value) -> None:
        _S.point("set")
        super().__setitem__(key, value)

    def pop(self, key, *default):
        _S.point("pop")
        v = super().pop(key, *default)
        _S.observe(("pop", v))
        return v

    def popitem(self, last: bool = True):
        _S.point("popitem")
        return super().popitem(last=last)

    def __len__(self) -> int:
        _S.point("len")
        v = super().__len__()
        _S.observe(("len", v))
        return v


class _Engine(_REAL_ENGINE):
    """The real engine, plus a build point, a serial and a ready mark."""

    def __init__(self, table, width, order) -> None:
        _S.point("build")
        self.model = _BY_TABLE[tuple(table)]
        resident = {_BY_KEY[k].name for k in OrderedDict.keys(_S.cache._engines)}
        _S.flags["dup"] |= self.model.name in resident
        super().__init__(table, width, order)
        self.serial = len(_S.engines)
        _S.engines.append(self)
        _S.observe(("build", self.serial))
        self.ready = True

    def fold(self, reg: int, data) -> int:
        if not getattr(self, "ready", False):
            _S.flags["torn"] = True
            return reg
        return super().fold(reg, data)


def _tables(basis: np.ndarray) -> np.ndarray:
    # The basis was read before this point: a stale one shows as its level index.
    _S.point("tables")
    _S.observe(("tables", next((j for j, b in _BASES if np.array_equal(b, basis)), -1)))
    return _REAL_TABLES(basis)


_BY_KEY = {(m.poly, _WIDTH, m.order): m for m in (_A, _B)}
_BASES: list[tuple[int, np.ndarray]] = []


@contextmanager
def _patched() -> Iterator[None]:
    names = ("threading", "OrderedDict", "CrcEngine", "_tables_from_basis", "_CACHE", *_BOUNDS)
    saved = {n: getattr(_ce, n) for n in names}
    for n, v in _BOUNDS.items():
        setattr(_ce, n, v)
    _ce.threading, _ce.OrderedDict = _ThreadingShim(), _PointDict
    _ce.CrcEngine, _ce._tables_from_basis = _Engine, _tables
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(_ce, n, v)


# ── exploration ─────────────────────────────────────────────────────


def _run(prefix, scen, ref, expanded, stack):
    global _S
    _S = _Sched(prefix, scen, ref)
    _S.cache = _ce._CACHE = _ce._EngineCache()
    return _S.run(expanded, stack)


def explore(cap: int = 20000) -> tuple[dict, dict, list]:
    """Reached abstract states, edges and initial keys over every interleaving."""
    ref = _reference()
    _BASES[:] = [(j, b) for bs in ref[2].values() for j, b in enumerate(bs)]
    seen: dict[tuple, dict] = {}
    edges: dict[tuple, set] = {}
    inits = []
    with _patched():
        for scen in SCENARIOS:
            expanded: set = set()
            stack: list[tuple[int, ...]] = [()]
            while stack:
                path = _run(stack.pop(), scen, ref, expanded, stack)
                if not inits or inits[-1][0] != scen:
                    inits.append((scen, path[0][0]))
                for k, s in path:
                    seen.setdefault(k, s)
                    edges.setdefault(k, set())
                for (a, _), (b, _) in zip(path, path[1:], strict=False):
                    if a != b:
                        edges[a].add(b)
                if len(seen) > cap:
                    raise RuntimeError(f"state explosion > {cap}")
    return seen, edges, [k for _, k in inits]


# ── invariants and emission ─────────────────────────────────────────

_FLAGS = ("dup", "torn", "wrong", "bad_levels", "crash", "stuck")

_INV: dict[str, tuple[str, str, object]] = {
    "Bounded": (
        "at most MaxEngines engines and MaxTracked cold models, one over only mid-insert",
        "Len(w.engines) <= MaxEngines + 1 /\\ w.nseen <= MaxTracked + 1"
        ' /\\ (w.lock = "none" => Len(w.engines) <= MaxEngines /\\ w.nseen <= MaxTracked)',
        lambda s: (
            len(s["engines"]) <= MAX_ENGINES + 1
            and s["nseen"] <= MAX_TRACKED + 1
            and (
                s["lock"] != "none"
                or (len(s["engines"]) <= MAX_ENGINES and s["nseen"] <= MAX_TRACKED)
            )
        ),
    ),
    "BuildOnce": ("no engine is built for a resident model", "~w.dup", lambda s: not s["dup"]),
    "NoTorn": ("no reader folds through a half-built engine", "~w.torn", lambda s: not s["torn"]),
    "CrcCorrect": ("every fold equals the bitwise LFSR", "~w.wrong", lambda s: not s["wrong"]),
    "LevelsSound": (
        "every merge level equals the sequentially built one",
        "~w.bad_levels",
        lambda s: not s["bad_levels"],
    ),
    "NoUncaught": ("fold never raises", "~w.crash", lambda s: not s["crash"]),
    "NoDeadlock": (
        "some thread can always step until both are done",
        "~w.stuck",
        lambda s: not s["stuck"],
    ),
}
INVARIANTS = tuple(_INV)
PROPERTIES = ("Terminates",)
_TERMINATES = 'Terminates == <>(w.pc = <<"done", "done">>)'


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def _seq(xs, q: bool = True) -> str:
    return "<<" + ", ".join(f'"{x}"' if q else str(x) for x in xs) + ">>"


def literal(s: dict) -> str:
    """TLA+ record of an abstract state."""
    head = (
        f'[scen |-> "{s["scen"]}", pc |-> {_seq(s["pc"])}, op |-> {_seq(s["op"], False)}, '
        f'n |-> {_seq(s["n"], False)}, lock |-> "{s["lock"]}", engines |-> {_seq(s["engines"])}, '
        f"nseen |-> {s['nseen']}"
    )
    return head + "".join(f", {f} |-> {_b(s[f])}" for f in _FLAGS) + "]"


def emit(seen: dict, edges: dict, inits: list) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Terminates``."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE CrcCache ----",
        "EXTENDS Naturals, Sequences",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        f"MaxEngines == {MAX_ENGINES}",
        f"MaxTracked == {MAX_TRACKED}",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* both threads finish every fold.", _TERMINATES, ""]
    out += [f"S{i} == {literal(seen[k])}" for i, k in enumerate(keys)]
    out += ["", "Init == w \\in {" + ", ".join(f"S{idx[k]}" for k in inits) + "}", "", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[t]}"
        for k in keys
        for t in sorted(edges[k], key=repr)
    ]
    out += ["  \\/ FALSE", "", "Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "CrcCache", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
