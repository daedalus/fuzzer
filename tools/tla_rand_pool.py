"""Explicit-state TLA+ model of RandPool's cursor / refill protocol.

Drives the real ``fuzzer_tool.core.rand_pool.RandPool`` at an ``N``-word pool and
emits every reached abstract state for TLC (``tla_extract.py rand_pool``)::

    cursor   [0 .. idx) served | [idx .. N) servable     idx = N: next draw refills
    batch    _pool (uint32) --tolist--> _pool_l          _m256 (low bytes) --tolist--> _m256_l
    refill   owner check -> generate -> gate (<= _GATE_RETRIES retries, then raise)
             -> mirrors -> idx = 0
    reseed / inject_entropy: new seed lineage, idx = N, _pool_l = []
    race     (locked pool) thread 1 runs a call, thread 2 a whole one at some access:

             t1  --read _idx--|--read _pool_l--|--write _idx-->
             t2               ^ reseed: runs here, or blocks until t1 unlocks
    clone    deepcopy -> the clone must own an independent lock and continue
             the same stream (one draw from each must agree)

Two initial pools: ``safe`` (``thread_safe=True``, the process-wide default) is
shared, so it must serve any thread and survive one preemption at every access
to its stream state; the campaign pool is lock-free and owned by one thread.

A generator shim tags every word: token = serial << 8 | low byte, the low byte
``code * N + pos`` (unique per batch in one transition) or ``_BAD_BYTE`` for a
batch scripted to fail the min-entropy gate. Any served value (word, float or
low byte) then decodes to (lineage, batch, pos, gate verdict), so stale, reused
and gate-bypassing draws are observed, not inferred from the cursor.

Not modeled: more than one preemption per call, generator-backed draws (no cursor), ``shuffle`` and other outputs
that do not keep the low byte, and the process-wide default-pool singleton.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

import numpy as np

from fuzzer_tool.core import rand_pool as _rp

N = 4  # pool words in the model (production: _POOL_ENTRIES = 4096)
_BAD_BYTE = 0xFF  # every low byte of a starved batch: min-entropy 0
_CODES = _BAD_BYTE // N  # batch codes per transition: code * N + pos < _BAD_BYTE
_HINF_GATE = 1.0  # bits/byte: N distinct bytes read log2(N) = 2, a starved batch 0
_SEED = 7
_TIDS = (1, 2)
_WORD = 1 << 32
_LOW = 0xFF
_CHILD_BASE = 1 << 40  # gate-retry seeds: above any literal seed the ops pass
_OWNER = {None: "none", 1: "t1", 2: "t2"}
_RESEEDED = -1  # _Harness.last: a new lineage, no batch installed since


class _Word(NamedTuple):
    lineage: int
    batch: int
    pos: int
    good: bool


_UNKNOWN = _Word(-1, -1, -1, False)  # a value no batch of this transition holds
_STARVED = _Word(-2, -2, -2, False)  # a starved low byte: gate verdict known, batch not


class HarnessError(Exception):
    """The shim was driven outside the model's bounds: a harness bug, not a finding."""


class _CloneViolation(Exception):
    """A clone shared state with its original, or is torn: the NoClone finding."""


class _Blocked(Exception):
    """The interloper hit a held lock: it runs once the holder is done."""


class _Deadlock(Exception):
    """A thread re-entered the lock it holds (NoUncaught finding)."""


# ── generator shim ──────────────────────────────────────────────────


class _Harness:
    """Shared tag book for one exploration; the shim's generators write to it."""

    def __init__(self) -> None:
        self.serial = 0
        self.lineages = 0
        self.batches = 0
        self.child: dict[int, int] = {}
        self.info: dict[int, _Word] = {}
        self.lows: dict[int, list[int]] = {}  # batch -> its low bytes
        self.raised: set[str] = set()
        self.begin_step(set(), 0, _TIDS[0])

    def begin_step(self, reserved: set[int], bad: int, tid: int) -> None:
        """Script one transition: *bad* starved batches first, run as thread *tid*."""
        self.reserved = reserved
        self.code = 0
        self.bad_left = bad
        self.tid = tid
        self.gens: list[tuple[int, int, bool]] = []  # (tid, batch, good)
        self.last: int | None = None  # newest event: a batch id, _RESEEDED or None
        self.refused = False
        self.race: _Race | None = None
        self.low: dict[int, _Word] = {}

    def new_lineage(self) -> int:
        self.lineages += 1
        self.last = _RESEEDED
        return self.lineages

    def child_seed(self, lineage: int) -> int:
        """Gate-retry seed: the reseeded generator keeps the parent's lineage."""
        seed = _CHILD_BASE + len(self.child)
        self.child[seed] = lineage
        return seed

    def _next_code(self) -> int:
        while self.code in self.reserved:
            self.code += 1
        if self.code >= _CODES:
            raise HarnessError("batch codes exhausted in one transition")
        self.code += 1
        return self.code - 1

    def batch(self, lineage: int, size: int) -> np.ndarray:
        if size != N:
            raise HarnessError(f"batch of {size}, model pool is {N}")
        good = self.bad_left == 0
        self.bad_left -= not good
        code = self._next_code()
        self.batches += 1
        out = []
        for pos in range(N):
            low = code * N + pos if good else _BAD_BYTE
            token = (self.serial << 8) | low
            self.serial += 1
            word = _Word(lineage, self.batches, pos, good)
            self.info[token] = word
            if good:
                self.low[low] = word
            out.append(token)
        self.lows[self.batches] = [t & _LOW for t in out]
        self.gens.append((self.tid, self.batches, good))
        self.last = self.batches
        return np.array(out, dtype=np.uint32)


_H = _Harness()


class _Bits:
    """``bit_generator`` surface RandPool reads (aux derivation, inject snapshot)."""

    def __init__(self, lineage: int) -> None:
        self.seed_seq = np.random.SeedSequence(lineage)
        self.state = {"lineage": lineage}


class _TokRng:
    """Generator whose batches are tagged tokens."""

    def __init__(self, lineage: int) -> None:
        self.lineage = lineage
        self.bit_generator = _Bits(lineage)

    def integers(self, low, high, size=None, dtype=None):
        if size is None:
            return _H.child_seed(self.lineage)
        return _H.batch(self.lineage, size)


class _RandomShim:
    SeedSequence = np.random.SeedSequence

    @staticmethod
    def default_rng(src=None) -> _TokRng:
        if isinstance(src, int) and src in _H.child:
            return _TokRng(_H.child[src])
        return _TokRng(_H.new_lineage())


class _NpShim:
    """``np`` as rand_pool sees it: real numpy but a tagged ``np.random``."""

    random = _RandomShim()

    def __getattr__(self, name: str):
        return getattr(np, name)


class _Lock:
    """Non-reentrant lock that reports contention instead of waiting."""

    def __init__(self) -> None:
        self.holder: int | None = None

    def __enter__(self) -> None:
        if self.holder == _H.tid:
            raise _Deadlock
        if self.holder is not None:
            raise _Blocked
        self.holder = _H.tid

    def __exit__(self, *_exc) -> None:
        self.holder = None


class _ThreadShim:
    """``threading`` with ``get_ident`` and lock contention scripted per transition."""

    Lock = _Lock

    @staticmethod
    def get_ident() -> int:
        return _H.tid


@contextmanager
def _patched(real: bool) -> Iterator[None]:
    """Shrink the pool, script threads and (unless *real*) tag the generator."""
    global _H
    saved = (_rp._POOL_ENTRIES, _rp.np, _rp.threading, _rp._THREAD_CHECK)
    _H = _Harness()
    _rp._POOL_ENTRIES, _rp.threading, _rp._THREAD_CHECK = N, _ThreadShim(), True
    if not real:
        _rp.np = _NpShim()
    try:
        yield
    finally:
        _rp._POOL_ENTRIES, _rp.np, _rp.threading, _rp._THREAD_CHECK = saved


# ── preemption ──────────────────────────────────────────────────────

# Every stream slot, plus the lock: its read precedes each critical section, so
# a rival also runs between two sections of one call (randint wide: two draws).
_SHARED = frozenset(
    {"_pool", "_pool_l", "_m256", "_m256_l", "_idx", "_rng", "_aux_rng", "_shared_lock"}
)


class _Pool(_rp.RandPool):
    """RandPool that offers a preemption point before each shared-state access."""

    __slots__ = ()

    def __getattribute__(self, name: str):
        if _H.race is not None and name in _SHARED:
            _H.race.touch(self)
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value) -> None:
        if _H.race is not None and name in _SHARED:
            _H.race.touch(self)
        object.__setattr__(self, name, value)


class _Race:
    """Runs *rival* as thread 2 at the *at*-th stream access of *pool*."""

    def __init__(self, pool: _Pool, rival: Op, at: int) -> None:
        self.pool, self.rival, self.at = pool, rival, at
        self.count = 0
        self.fired = self.blocked = False
        self.resume: int | None = None  # first access after the blocking section
        self.served: list[_Word] = []
        self.status = _Status.OK

    def touch(self, pool: _Pool) -> None:
        if pool is not self.pool:
            return
        n, self.count = self.count, self.count + 1
        if n == self.at:
            self._preempt()
        elif self.blocked and self.resume is None and _holder(pool) is None:
            self.resume = n

    def _preempt(self) -> None:
        self.fired = True
        with _paused():
            before = _stream_ids(self.pool)
            try:
                self.run_rival()
            except _Blocked:
                self.blocked = True
                if _stream_ids(self.pool) != before:
                    raise HarnessError("rival changed the stream, then blocked") from None

    def run_rival(self) -> None:
        tid, _H.tid = _H.tid, _TIDS[1]
        try:
            self.served, self.status = _run(self.pool, self.rival)
        finally:
            _H.tid = tid

    def next_at(self) -> int | None:
        """Next distinct preemption point: blocked ones all resume alike."""
        return self.resume if self.blocked else self.at + 1


@contextmanager
def _paused() -> Iterator[None]:
    """No preemption points inside the rival or the harness's own reads."""
    race, _H.race = _H.race, None
    try:
        yield
    finally:
        _H.race = race


def _holder(pool: _Pool) -> int | None:
    """Thread holding the pool's lock, read without a preemption point."""
    return object.__getattribute__(pool, "_shared_lock").holder


def _stream_ids(pool: _Pool) -> tuple:
    return pool._idx, id(pool._pool_l), id(pool._rng), id(pool._aux_rng)


# ── operations ──────────────────────────────────────────────────────


def _words(vals) -> list[tuple[int, int]]:
    return [(round(v * _WORD), _WORD - 1) for v in vals]


def _lows(vals) -> list[tuple[int, int]]:
    return [(v & _LOW, _LOW) for v in vals]


@dataclass(frozen=True)
class Op:
    """One caller-visible call and how to read back the words it served."""

    name: str
    run: Callable[[_rp.RandPool], object]
    served: Callable[[object], list[tuple[int, int]]]  # (value, mask) per served word
    fixed: bool = True  # draw count independent of the values (replayable on real numpy)


_SEQ = tuple(range(_LOW + 1))
_WIDE = 1 << 40  # _randbelow composes two words


def _sized(name: str, sizes, run, served) -> list[Op]:
    return [Op(f"{name}({n})", lambda p, n=n: run(p, n), served) for n in sizes]


def _clone(p: _rp.RandPool):
    """Deep-copy *p*; the clone must be independent and continue the stream.

    A clone that shares the pool mirrors or the cursor serves the next word to
    the original (or vice versa), so one draw from each must agree. The
    shared lock is thread state: the clone owns its own, or none when the
    original has none. An empty pool is not drawn from -- a refill would draw
    fresh tagged words on each side and read as a false divergence.
    """
    q = copy.deepcopy(p)
    if p._shared_lock is not None:
        if q._shared_lock is p._shared_lock:
            raise _CloneViolation("clone shares the original's lock")
        if q._shared_lock is None:
            raise _CloneViolation("clone of a locked pool is unlocked")
    if p._idx >= _rp._POOL_ENTRIES:
        return None
    served = p._draw()
    if q._draw() != served:
        raise _CloneViolation("clone diverged from the original's stream")
    return served


OPS: tuple[Op, ...] = (
    Op("random", lambda p: p.random(), lambda v: _words([v])),
    Op("randint256", lambda p: p.randint(0, _LOW), lambda v: _lows([v])),
    Op("randint20", lambda p: p.randint(0, _rp._MODULO_SAFE_MAX - 1), lambda v: _lows([v])),
    Op("choice", lambda p: p.choice(_SEQ), lambda v: _lows([v])),
    Op("between", lambda p: p.random_between(0, 199), lambda v: _lows([v]), fixed=False),
    Op("wide", lambda p: p.randint(0, _WIDE - 1), lambda v: _lows([v >> 32, v])),
    *_sized("randbytes", (1, N, N + 1, 2 * N + 1), lambda p, n: p.randbytes(n), _lows),
    *_sized("random_list", (1, N + 1), lambda p, n: p.random_list(n), _words),
    *_sized("randrange_list", (2,), lambda p, n: p.randrange_list(_LOW + 1, n), _lows),
    *_sized("randint_list", (1, N), lambda p, n: p.randint_list(0, _LOW, n), _lows),
    *_sized("random_sequential", (2, N + 1), lambda p, n: p.random_sequential(n), _words),
    Op("reseed", lambda p: p.reseed(_SEED + 1), lambda v: []),
    Op("inject", lambda p: p.inject_entropy(b"x"), lambda v: []),
    Op("clone", _clone, lambda v: [] if v is None else _lows([v])),
)
FIXED_OPS = tuple(op for op in OPS if op.fixed)


def _snapshot(p: _rp.RandPool) -> None:
    """Deep-copy *p* under preemption: the copy must be one moment of the stream."""
    q = copy.deepcopy(p)
    if not q._pool_l:
        torn = q._idx != N
    else:
        torn = _H.info[q._pool_l[0]].lineage != q._rng.lineage or _desync(q)
    if torn:
        raise _CloneViolation("clone mixes two moments of the stream")


# Preempted calls (``_clone`` draws from both sides, so it races as a snapshot)
# and the calls that preempt them.
RACED = (*(op for op in OPS if op.name != "clone"), Op("snapshot", _snapshot, lambda v: []))
RIVALS = tuple(op for op in OPS if op.name in ("reseed", "inject", "random"))
_INVALIDATE = frozenset({"reseed", "inject"})


# ── abstract state ──────────────────────────────────────────────────

_FLAGS = ("stale", "reused", "bypass", "lie", "desync", "foreign", "crash", "clone", "refused")


def _batch_of(pool: _rp.RandPool) -> int | None:
    """Batch id behind ``_pool_l`` (None: empty mirror)."""
    if not pool._pool_l:
        return None
    return _H.info.get(pool._pool_l[0], _UNKNOWN).batch


def _abstract(pool: _rp.RandPool, used, ref: bool, ref_batch, flags: dict) -> dict:
    batch = list(pool._pool_l)
    fresh = bool(batch) and all(
        _H.info.get(t, _UNKNOWN).lineage == pool._rng.lineage for t in batch
    )
    return dict(
        idx=pool._idx,
        filled=bool(batch),
        fresh=fresh,
        owner=_OWNER[pool._owner_tid],
        safe=pool._shared_lock is not None,
        used=frozenset(used),
        ref=ref,
        ref_batch=ref_batch,
        pool=pool,
        **flags,
    )


def _key(s: dict) -> tuple:
    return (s["idx"], s["filled"], s["fresh"], s["owner"], s["safe"], s["used"], s["ref"]) + tuple(
        s[f] for f in _FLAGS
    )


def initial(safe: bool = True) -> dict:
    """Abstract state of a fresh pool (no concrete pool attached)."""
    flags = dict.fromkeys(_FLAGS, False)
    return dict(
        idx=N,
        filled=False,
        fresh=False,
        owner="none",
        safe=safe,
        used=frozenset(),
        ref=False,
        ref_batch=None,
        pool=None,
        **flags,
    )


def _fresh_pool(safe: bool) -> dict:
    # Cloning the locked default pool (rng health checks) is what the Clone
    # action models: a copy that cannot carry the lock is caught.
    pool = _Pool(seed=_SEED, min_hinf=_HINF_GATE, thread_safe=safe)
    return _abstract(pool, (), False, None, dict.fromkeys(_FLAGS, False))


# ── transition ──────────────────────────────────────────────────────


def _decode(served: list[tuple[int, int]]) -> list[_Word]:
    out = []
    for value, mask in served:
        if mask == _LOW and value == _BAD_BYTE:
            out.append(_STARVED)
            continue
        book = _H.info if mask == _WORD - 1 else _H.low
        out.append(book.get(value, _UNKNOWN))
    return out


def _begin(pool: _rp.RandPool, bad: int, tid: int) -> None:
    """Script the transition; batches already in the pool keep their codes and decode."""
    tokens = set(pool._pool.tolist()) | set(pool._pool_l)
    known = [(t, _H.info[t]) for t in tokens if t in _H.info]
    _H.begin_step({(t & _LOW) // N for t, w in known if w.good}, bad, tid)
    for t, w in known:
        if w.good:
            _H.low[t & _LOW] = w


class _Status(Enum):
    OK = "ok"
    RAISED = "raised"  # starvation / foreign-thread RuntimeError: the caller's to catch
    CLONE = "clone"  # the clone check found shared state
    CRASH = "crash"


_RAISES = {"starvation": "starvation", "thread-safe": "thread"}


def _run(pool: _rp.RandPool, op: Op) -> tuple[list[_Word], _Status]:
    """Call *op*; returns the words it served and how it ended."""
    try:
        out = op.run(pool)
    except (HarnessError, _Blocked):
        raise
    except _CloneViolation:
        return [], _Status.CLONE
    except RuntimeError as e:
        kind = next((k for m, k in _RAISES.items() if m in str(e)), None)
        if kind is None:
            return [], _Status.CRASH
        _H.raised.add(kind)
        _H.refused |= kind == "thread"
        return [], _Status.RAISED
    except Exception:  # noqa: BLE001 - any other escape is the NoUncaught finding
        return [], _Status.CRASH
    return _decode(op.served(out)), _Status.OK


def _used_after(served, prev_batch, cur_batch, used) -> tuple[frozenset, bool]:
    """Served positions of the live batch, and whether any word was served twice."""
    reused = len(set(served)) != len(served)
    reused |= any(w.batch == prev_batch and w.pos in used for w in served)
    keep = set(used) if cur_batch == prev_batch else set()
    keep |= {w.pos for w in served if w.batch == cur_batch}
    return frozenset(keep if cur_batch is not None else ()), reused


def _reader_lies(pool: _rp.RandPool, ref: bool, ref_batch) -> bool:
    """Entropy readers vs the expected batch: None/raise iff no batch since the seed."""
    want = None
    if ref:
        lows = _H.lows[ref_batch]
        counts = [lows.count(b) for b in set(lows)]
        want = -sum(c / N * math.log2(c / N) for c in counts)
    got = pool.pool_entropy()
    if (got is None) != (want is None):
        return True
    if want is not None and not math.isclose(got, want, abs_tol=1e-9):
        return True
    for reader in (pool.measure_entropy, pool.pool_min_entropy_now):
        try:
            reader()
        except RuntimeError:
            if ref:
                return True
            continue
        if not ref:
            return True
    return False


def _desync(pool: _rp.RandPool) -> bool:
    if not pool._pool_l:
        return False
    lows = [t & _LOW for t in pool._pool_l]
    return (
        pool._pool.tolist() != pool._pool_l
        or pool._m256.tolist() != pool._m256_l
        or pool._m256_l != lows
    )


def _ref_after(op: Op, status: _Status, ref: bool, ref_batch):
    """Expected reader availability: set by an installed batch, cleared by a new seed.

    A refill that raised (starvation) leaves no installed batch.
    """
    if op.name in _INVALIDATE:
        return False, None
    if not _H.gens:
        return ref, ref_batch
    if status is not _Status.OK:
        return False, None
    return True, _H.gens[-1][1]


def _findings(pool: _rp.RandPool, status: _Status) -> dict:
    """Flags read off the pool and call status after a transition."""
    safe = pool._shared_lock is not None
    return {
        "desync": _desync(pool),
        "foreign": not safe and any(t != pool._owner_tid for t, _, _ in _H.gens),
        "crash": status is _Status.CRASH,
        "clone": status is _Status.CLONE,
        "refused": safe and _H.refused,
    }


def _race_step(s: dict, op: Op, rival: Op, at: int) -> tuple[dict | None, int | None]:
    """*rival* preempts *op* at access *at*: (state, next point); None once past the end."""
    pool = copy.deepcopy(s["pool"])
    _begin(pool, 0, _TIDS[0])
    lineage, newest, prev_batch = pool._rng.lineage, _H.lineages, _batch_of(pool)

    race = _H.race = _Race(pool, rival, at)
    try:
        served, status = _run(pool, op)
    finally:
        _H.race = None
    if not race.fired:
        return None, None
    if race.blocked:
        race.run_rival()
    if race.status is not _Status.OK:
        status = race.status

    known = [*served, *race.served]
    used, reused = _used_after(known, prev_batch, _batch_of(pool), s["used"])
    # The newest event decides what readers see: a batch, a reseed, or no change.
    ref, ref_batch = s["ref"], s["ref_batch"]
    if _H.last is not None:
        ref = _H.last != _RESEEDED
        ref_batch = _H.last if ref else None

    flags = {
        # Either thread's lineage is legal: the calls overlap.
        "stale": any(w.lineage != lineage and w.lineage <= newest for w in known),
        "reused": reused,
        "bypass": any(not w.good for w in known),
        "lie": _reader_lies(pool, ref, ref_batch),
        **_findings(pool, status),
    }
    flags = {f: s[f] or v for f, v in flags.items()}
    return _abstract(pool, used, ref, ref_batch, flags), race.next_at()


def _races(s: dict) -> Iterator[dict]:
    """Every (call, rival, preemption point) from a locked state."""
    if not s["safe"]:
        return
    for op in RACED:
        for rival in RIVALS:
            at: int | None = 0
            while at is not None:
                t, at = _race_step(s, op, rival, at)
                if t is not None:
                    yield t


def _step(s: dict, op: Op, bad: int, tid: int) -> dict:
    pool = copy.deepcopy(s["pool"])
    _begin(pool, bad, tid)
    lineage, prev_batch = pool._rng.lineage, _batch_of(pool)

    served, status = _run(pool, op)
    known = [w for w in served if w is not _STARVED]
    used, reused = _used_after(known, prev_batch, _batch_of(pool), s["used"])
    ref, ref_batch = _ref_after(op, status, s["ref"], s["ref_batch"])

    flags = {
        "stale": any(w.lineage != lineage for w in known),
        "reused": reused,
        "bypass": any(not w.good for w in served),
        "lie": _reader_lies(pool, ref, ref_batch),
        **_findings(pool, status),
    }
    flags = {f: s[f] or v for f, v in flags.items()}
    return _abstract(pool, used, ref, ref_batch, flags)


# ── exploration ─────────────────────────────────────────────────────


def _explore(inits, successors, key, cap):
    seen, edges, queue = {}, {}, []
    for s in inits:
        seen.setdefault(key(s), s)
        queue.append(s)
    while queue:
        s = queue.pop()
        k = key(s)
        edges[k] = set()
        for t in successors(s):
            tk = key(t)
            edges[k].add(tk)
            if tk not in seen:
                seen[tk] = t
                queue.append(t)
        if len(seen) > cap:
            raise HarnessError(f"state explosion > {cap} (at {len(seen)})")
    return seen, edges


_RAISED: set[str] = set()


def explore(cap: int = 4000):
    """Reached abstract states and edges of the real RandPool under every op script."""
    bads = range(_rp._GATE_RETRIES + 2)  # 0 .. retries+1 starved batches: pass .. raise

    def succ(s):
        calls = [_step(s, op, b, t) for op in OPS for b in bads for t in _TIDS]
        # Broken states: sequential calls only, racing them explodes the graph.
        return calls if _violated(s) else [*calls, *_races(s)]

    with _patched(real=False):
        seen, edges = _explore([_fresh_pool(True), _fresh_pool(False)], succ, _key, cap)
        _RAISED.clear()
        _RAISED.update(_H.raised)
    # Concrete pools only seed successors: the graph is the abstract states.
    return {k: {f: v for f, v in s.items() if f != "pool"} for k, s in seen.items()}, edges


def raised_kinds() -> set[str]:
    """RuntimeError kinds the last exploration reached (runs one if none ran)."""
    if not _RAISED:
        explore()
    return set(_RAISED)


def replay(ops, real: bool) -> list[tuple[int, bool]]:
    """(idx, filled) after each op on one pool, thread 1, no starved batch."""
    out = []
    with _patched(real):
        pool = _rp.RandPool(seed=_SEED, min_hinf=_HINF_GATE)
        for op in ops:
            op.run(pool)
            out.append((pool._idx, bool(pool._pool_l)))
    return out


# ── invariants and emission ─────────────────────────────────────────

_INV: dict[str, tuple[str, Callable[[dict], bool]]] = {
    "CursorBound": ("w.idx \\in 0..N", lambda s: 0 <= s["idx"] <= N),
    "UsedBehindCursor": (
        "\\A p \\in w.used : p < w.idx",
        lambda s: all(p < s["idx"] for p in s["used"]),
    ),
    "EmptyRefills": ("~w.filled => w.idx = N", lambda s: s["filled"] or s["idx"] == N),
    "FreshBatch": ("w.filled => w.fresh", lambda s: not s["filled"] or s["fresh"]),
    "NoStaleDraw": ("~w.stale", lambda s: not s["stale"]),
    "NoReuse": ("~w.reused", lambda s: not s["reused"]),
    "NoGateBypass": ("~w.bypass", lambda s: not s["bypass"]),
    "ReaderContract": ("~w.lie", lambda s: not s["lie"]),
    "MirrorSync": ("~w.desync", lambda s: not s["desync"]),
    "OwnerRefills": ("~w.foreign", lambda s: not s["foreign"]),
    "NoUncaught": ("~w.crash", lambda s: not s["crash"]),
    "NoClone": ("~w.clone", lambda s: not s["clone"]),
    "SharedServes": ("~w.refused", lambda s: not s["refused"]),
}
INVARIANTS = tuple(_INV)

_DOC = {
    "CursorBound": "the cursor never leaves the pool",
    "UsedBehindCursor": "served words of the live batch lie behind the cursor",
    "EmptyRefills": "no mirrored batch: the next draw refills",
    "FreshBatch": "a mirrored batch comes from the current seed lineage",
    "NoStaleDraw": "no draw serves a word of an earlier seed (reseed / inject)",
    "NoReuse": "no word is served twice",
    "NoGateBypass": "no word of a batch that failed the entropy gate is served",
    "ReaderContract": "entropy readers report the installed batch, or None/raise without one",
    "MirrorSync": "_pool_l / _m256_l mirror _pool / _m256",
    "OwnerRefills": "with the thread check on, only its owner refills a lock-free pool",
    "NoUncaught": "no exception other than starvation / foreign-thread RuntimeError",
    "NoClone": "a clone owns an independent lock and is one moment of the same stream",
    "SharedServes": "a locked pool never refuses a thread",
}


def _violated(s: dict) -> list[str]:
    """Invariants *s* breaks."""
    return [name for name, (_, ok) in _INV.items() if not ok(s)]


def check(seen) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(name, k) for k, s in seen.items() for name in _violated(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def literal(s: dict) -> str:
    """TLA+ record of an abstract state."""
    used = "{" + ", ".join(str(p) for p in sorted(s["used"])) + "}"
    head = (
        f"[idx |-> {s['idx']}, filled |-> {_b(s['filled'])}, fresh |-> {_b(s['fresh'])}, "
        f'owner |-> "{s["owner"]}", safe |-> {_b(s["safe"])}, used |-> {used}, ref |-> {_b(s["ref"])}'
    )
    return head + "".join(f", {f} |-> {_b(s[f])}" for f in _FLAGS) + "]"


def emit(seen, edges) -> tuple[str, str, list[str]]:
    """Explicit-state module: ``Init == w \\in {S..}``, ``Next`` over reached edges."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE RandPool ----",
        "EXTENDS Naturals, FiniteSets",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        f"N == {N}",
        "",
    ]
    for name, (expr, _) in _INV.items():
        out += [f"\\* {_DOC[name]}.", f"{name} == {expr}"]
    out.append("")
    out += [f"S{i} == {literal(seen[k])}" for i, k in enumerate(keys)]
    inits = ", ".join(f"S{idx[_key(initial(safe))]}" for safe in (True, False))
    out += ["", f"Init == w \\in {{{inits}}}"]
    out += ["", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[t]}"
        for k in keys
        for t in sorted(edges[k], key=repr)
    ]
    out += ["", "===="]
    return "RandPool", "\n".join(out) + "\n", list(INVARIANTS)
