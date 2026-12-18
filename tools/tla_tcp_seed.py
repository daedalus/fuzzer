"""Explicit-state TLA+ model of ``TcpSeedInbox``, run from the real code.

The real ``__init__`` / ``_loop`` / ``_spawn`` / ``_serve`` / ``_read`` /
``_enqueue`` / ``pop_seed`` / ``close`` run on real threads under a cooperative
scheduler; ``threading``, ``socket``, ``time``, ``collections`` and ``sys`` in
the module are swapped for shims whose blocking calls are scheduling points.
Every interleaving of those points is explored (``tla_extract.py tcp_seed``)::

    main      ctor -> pop_seed x P -> close()
    acceptor  sem.acquire -> accept -> _spawn -> reader.start   (dynamic readers)
    reader    recv ... -> is_set -> lock -> append -> close -> lock -> sem.release

    point            enabled when
    lock             the lock is free
    sem              a slot is free, or stop is set (the timeout only re-checks stop)
    accept           a client waits in the backlog, or stop is set
    join:<t>         thread t has finished
    recv / shutdown / close / set / len / popleft: always

Reductions: timeouts that only loop back to the same state are left out
(stutter), so the graph is finite; ``is_set`` (a read after a step that commutes
with ``set``), ``Event.wait`` (result unused), the listener's ``close`` (after
the acceptor is joined) and ``len``/``append`` under ``_lock`` (the lock-free
consumer only frees room) are folded into the step before them. A thread's key
carries its local trace (labels and read results), so merged states agree on
every local. Clients sit in the backlog from the start; a stalled client's
recv either times out (deadline) or reads EOF once close() shut it down.

Not modeled: real sockets and fds, partial sends, ``_say`` blocking on stdout
(it runs under ``_lock``), two concurrent ``close()`` calls (one owner).
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from fuzzer_tool.adapters import tcp_seed as _ts

_MAX_BYTES = 1  # one recv fills a message: no EOF read needed


class Kind:
    """Client behaviours (backlog entries)."""

    DATA = "data"  # one chunk, then EOF
    STALL = "stall"  # silence: its deadline or close() ends it
    EMPTY = "empty"  # EOF at once: a port probe
    RESET = "reset"  # peer reset before any byte
    EMFILE = "emfile"  # accept() itself fails
    NOSTART = "nostart"  # its reader thread cannot start


@dataclass(frozen=True)
class Scenario:
    max_conn: int
    capacity: int
    clients: tuple[str, ...]
    pops: int
    ctor_fails: bool = False


SCENARIOS = {
    # slot cap 1 with two clients; capacity 1: one seed may be dropped
    "cap": Scenario(1, 1, (Kind.DATA, Kind.DATA), 1),
    # two readers at once racing for one queue slot
    "race": Scenario(2, 1, (Kind.DATA, Kind.DATA), 0),
    # a reader stalls until its deadline or close()
    "stall": Scenario(1, 1, (Kind.STALL,), 0),
    # accept error, reader start failure, then a good client on one slot
    "faults": Scenario(1, 1, (Kind.EMFILE, Kind.NOSTART, Kind.DATA), 1),
    # probe and reset: neither is a seed
    "junk": Scenario(1, 1, (Kind.EMPTY, Kind.RESET), 1),
    # the acceptor thread cannot start: the ctor raises
    "ctor": Scenario(1, 1, (Kind.DATA,), 0, ctor_fails=True),
}

_FLAGS = ("crash", "over_release", "late", "listener_leak", "stuck")


# ── scheduler ───────────────────────────────────────────────────────


class _Abort(BaseException):
    """Unwinds a parked thread when its run is cut short (no code may catch it)."""


class _Th:
    def __init__(self, tid: str, shim: _Thread | None) -> None:
        self.tid, self.shim = tid, shim
        self.steps = 0
        self.obs: list = []  # results this thread has read: its locals
        self.label = "start"
        self.go = threading.Semaphore(0)  # its turn: one wakeup, not a broadcast


class _Sched:
    """Hands the turn to one parked thread at a time; records the states passed."""

    def __init__(self, prefix: tuple[str, ...], name: str) -> None:
        self.prefix, self.name, self.scen = prefix, name, SCENARIOS[name]
        self.taken: list[str] = []
        self.cv = threading.Condition()
        self.local = threading.local()
        self.parked: set[str] = set()
        self.alive: set[str] = set()
        self.abort = False
        self.workers: list[threading.Thread] = []
        self.threads: dict[str, _Th] = {}
        self.order: list[str] = ["main", "acc"] + [
            f"r{i + 1}" for i in range(len(self.scen.clients))
        ]
        self.backlog = deque(enumerate(self.scen.clients))
        self.conns: list[_Conn] = []
        self.listener: _Listener | None = None
        self.box: _ts.TcpSeedInbox | None = None
        self.stop: _Event | None = None
        self.lock: _Lock | None = None
        self.sem: _Sem | None = None
        self.queue: _Deque | None = None
        self.readers = 0
        self.popped = 0
        self.closed = False
        self.flags = dict.fromkeys(_FLAGS, False)

    def me(self) -> _Th | None:
        tid = getattr(self.local, "tid", None)
        return None if tid is None else self.threads[tid]

    def point(self, label: str) -> None:
        """Park the calling thread until it is handed the turn."""
        th = self.me()
        if th is None:
            return
        with self.cv:
            if self.abort:
                raise _Abort  # a finally block unwinding an aborted run
            th.label = label
            self.parked.add(th.tid)
            self.cv.notify()  # the controller is the only waiter
        th.go.acquire()
        if self.abort:
            raise _Abort
        th.steps += 1
        th.obs.append(label)  # the local trace: keeps loop positions apart

    def observe(self, what) -> None:
        th = self.me()
        if th is not None:
            th.obs.append(what)

    def queue_point(self, label: str) -> None:
        """A point for the lock-free consumer only: producers run len+append under _lock,
        and the consumer's popleft only frees room, so splitting them adds no behaviour."""
        th = self.me()
        if th is not None and (self.lock is None or self.lock.holder != th.tid):
            self.point(label)

    def guarded(self) -> tuple:
        """What a lock holder can read: registered readers, counters."""
        box = self.box
        if box is None or not hasattr(box, "_conns"):
            return ()
        tids = sorted(str(r.tid) for r in box._conns)
        return (tuple(tids), box._received, box._dropped)

    def stopping(self) -> bool:
        return self.stop is not None and self.stop.flag

    # -- threads -----------------------------------------------------

    def spawn(self, tid: str, shim: _Thread | None, body) -> None:
        th = _Th(tid, shim)
        self.threads[tid] = th
        with self.cv:
            self.alive.add(tid)
        w = threading.Thread(target=self._wrap, args=(th, body), daemon=True)
        self.workers.append(w)
        w.start()

    def _wrap(self, th: _Th, body) -> None:
        self.local.tid = th.tid
        try:
            body()
            th.label = "done"
        except _Abort:
            th.label = "aborted"
        except Exception:  # noqa: BLE001 - any escape is the NoUncaught finding
            self.flags["crash"] = True
            th.label = "done"
        finally:
            with self.cv:
                self.alive.discard(th.tid)
                self.cv.notify()

    def _main(self) -> None:
        sc = self.scen
        try:
            self.box = _ts.TcpSeedInbox(
                0, max_bytes=_MAX_BYTES, capacity=sc.capacity, max_connections=sc.max_conn
            )
        except RuntimeError:
            # Expected only when the acceptor cannot start; the port must be freed.
            self.flags["crash"] |= not sc.ctor_fails
            self.flags["listener_leak"] = self.listener is not None and not self.listener.closed
            return
        for _ in range(sc.pops):
            self.popped += self.box.pop_seed() is not None
        self.box.close()
        self.closed = True

    # -- abstract state ----------------------------------------------

    def _live_readers(self) -> int:
        return sum(1 for t, th in self.threads.items() if t[0] == "r" and th.label not in ("done",))

    def _box_counts(self) -> tuple[int, int, int]:
        """received, dropped, registered readers (zero before the ctor ran)."""
        box = self.box
        if box is None:
            return 0, 0, 0
        return box._received, box._dropped, len(box._conns)

    def _shared(self) -> dict:
        """Queue length, held slots, lock holder and listener state."""
        lk, ls = self.lock, self.listener
        return dict(
            qlen=0 if self.queue is None else deque.__len__(self.queue),
            held=0 if self.sem is None else self.sem.n - self.sem.value,
            lock="none" if lk is None or lk.holder is None else lk.holder,
            listener="none" if ls is None else ("closed" if ls.closed else "open"),
        )

    def snap(self) -> tuple[tuple, dict]:
        received, dropped, nconns = self._box_counts()
        fds = sum(1 for c in self.conns if not c.closed)
        pcs = tuple(self.threads[t].label if t in self.threads else "none" for t in self.order)
        state = dict(
            scen=self.name,
            pc=pcs,
            received=received,
            dropped=dropped,
            popped=self.popped,
            accepted=len(self.conns),
            live=self._live_readers(),
            nconns=nconns,
            fds=fds,
            stop=self.stopping(),
            **self._shared(),
            **self.flags,
        )
        ths = [self.threads[t] for t in self.order if t in self.threads]
        key = (
            tuple((t.tid, t.label, tuple(t.obs)) for t in ths),
            tuple(sorted(state.items())),
            tuple(c.shut for c in self.conns),
            tuple(self.backlog),
        )
        return key, state

    # -- one run -----------------------------------------------------

    def _settle(self) -> None:
        with self.cv:
            self.cv.wait_for(lambda: self.parked == self.alive)

    def _enabled(self) -> list[str]:
        return [t for t in self.order if t in self.parked and not self._blocked(t)]

    def _blocked(self, tid: str) -> bool:
        label = self.threads[tid].label
        if label == "lock":
            return self.lock is not None and self.lock.holder is not None
        if label == "sem":
            return self.sem is not None and self.sem.value == 0 and not self.stopping()
        if label == "accept":
            return not self.backlog and not self.stopping()
        if label.startswith("join:"):
            return label[5:] in self.alive
        return False

    def run(self, expanded: set, stack: list) -> list[tuple[tuple, dict]]:
        """States along this run; stops at the first known state past the prefix."""
        self.spawn("main", None, self._main)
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
                    self.parked.discard(pick)
                self.threads[pick].go.release()
        finally:
            with self.cv:
                self.abort = True
                parked = list(self.parked)
            for t in parked:
                self.threads[t].go.release()
            for w in list(self.workers):
                w.join()
        return path


_S: _Sched | None = None


# ── shims ───────────────────────────────────────────────────────────


class _Lock:
    """``threading.Lock`` whose acquire is a scheduling point."""

    def __init__(self) -> None:
        self.holder: str | None = None
        _S.lock = self

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        _S.point("lock")
        self.holder = _S.me().tid
        _S.observe(("lock", _S.guarded()))
        return True

    def release(self) -> None:
        self.holder = None

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


class _Sem:
    """``BoundedSemaphore``: a timed acquire fails only once stop is set."""

    def __init__(self, n: int) -> None:
        self.n = self.value = n
        _S.sem = self

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        _S.point("sem")
        ok = self.value > 0
        self.value -= ok
        _S.observe(("sem", ok))
        return ok

    def release(self, n: int = 1) -> None:
        if self.value + n > self.n:
            _S.flags["over_release"] = True
            raise ValueError("Semaphore released too many times")
        self.value += n


class _Event:
    def __init__(self) -> None:
        self.flag = False
        _S.stop = self

    def set(self) -> None:
        _S.point("set")
        self.flag = True

    def is_set(self) -> bool:
        # Not a point: a pure read right after an action that commutes with set().
        _S.observe(("is_set", self.flag))
        return self.flag

    def wait(self, timeout: float | None = None) -> bool:
        # Not a point: its result is unused, it only paces the accept loop.
        return self.flag


class _Thread:
    """``threading.Thread`` started as a scheduled worker; acceptor ``acc``, readers ``r<n>``."""

    def __init__(self, target, args=(), name=None, daemon=None) -> None:
        self.target, self.args, self.name = target, args, name
        self.tid: str | None = None

    def start(self) -> None:
        if self.name != "tcp-seed-conn":
            if _S.scen.ctor_fails:
                raise RuntimeError("can't start new thread")
            self.tid = "acc"
        else:
            _S.readers += 1
            conn = self.args[0]
            if conn.kind == Kind.NOSTART:
                raise RuntimeError("can't start new thread")
            self.tid = f"r{conn.idx + 1}"
        _S.spawn(self.tid, self, lambda: self.target(*self.args))

    def join(self, timeout: float | None = None) -> None:
        if self.tid is None:
            raise RuntimeError("cannot join thread before it is started")
        _S.point(f"join:{self.tid}")


def _current_thread() -> _Thread | None:
    return _S.me().shim


class _ThreadingShim:
    Lock = _Lock
    BoundedSemaphore = _Sem
    Event = _Event
    Thread = _Thread
    current_thread = staticmethod(_current_thread)


class _Conn:
    def __init__(self, idx: int, kind: str) -> None:
        self.idx, self.kind = idx, kind
        self.reads = 0
        self.shut = self.closed = False
        _S.conns.append(self)

    def settimeout(self, t) -> None:
        pass

    def recv(self, n: int) -> bytes:
        _S.point("recv")
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        self.reads += 1
        got = self._next()
        _S.observe(("recv", got if isinstance(got, bytes) else type(got).__name__))
        if isinstance(got, BaseException):
            raise got
        return got

    def _next(self) -> bytes | BaseException:
        if self.shut:
            return b""
        if self.kind == Kind.RESET:
            return ConnectionResetError(104, "Connection reset by peer")
        if self.reads == 1 and self.kind == Kind.DATA:
            return bytes([0x61 + self.idx])
        if self.kind == Kind.STALL:
            return TimeoutError("timed out")  # deadline: close() did not come first
        return b""

    def shutdown(self, how: int) -> None:
        _S.point("shutdown")
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        self.shut = True

    def close(self) -> None:
        _S.point("close")
        self.closed = True


class _Listener:
    def __init__(self) -> None:
        self.closed = False
        _S.listener = self

    def settimeout(self, t) -> None:
        pass

    def getsockname(self) -> tuple[str, int]:
        return (_ts.DEFAULT_HOST, 1)

    def accept(self) -> tuple[_Conn, tuple[str, int]]:
        _S.point("accept")
        if self.closed:
            raise OSError(9, "Bad file descriptor")
        if not _S.backlog:
            raise TimeoutError("timed out")
        idx, kind = _S.backlog.popleft()
        _S.observe(("accept", idx))
        if kind == Kind.EMFILE:
            raise OSError(24, "Too many open files")
        return _Conn(idx, kind), ("127.0.0.1", 5000 + idx)

    def close(self) -> None:
        # Not a point: only the joined acceptor touched the listener.
        self.closed = True


class _SocketShim:
    SHUT_RDWR = 2

    @staticmethod
    def create_server(addr, backlog: int = 0) -> _Listener:
        return _Listener()


class _Deque(deque):
    """The inbox queue; ops are scheduling points."""

    def __init__(self) -> None:
        super().__init__()
        _S.queue = self

    def __len__(self) -> int:
        _S.queue_point("len")
        n = super().__len__()
        _S.observe(("len", n))
        return n

    def append(self, x) -> None:
        _S.queue_point("append")
        _S.flags["late"] |= _S.closed
        super().append(x)

    def popleft(self):
        _S.point("popleft")
        return super().popleft()


class _CollectionsShim:
    deque = _Deque


class _TimeShim:
    @staticmethod
    def monotonic() -> float:
        return 0.0  # deadlines never lapse by the clock: recv's TimeoutError models them


class _Out:
    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        pass


class _SysShim:
    stdout = _Out()


@contextmanager
def _patched() -> Iterator[None]:
    shims = dict(
        threading=_ThreadingShim,
        socket=_SocketShim,
        time=_TimeShim,
        collections=_CollectionsShim,
        sys=_SysShim,
    )
    saved = {n: getattr(_ts, n) for n in shims}
    quiet = _ts.log.disabled
    for n, v in shims.items():
        setattr(_ts, n, v)
    _ts.log.disabled = True  # every run replays the same warnings
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(_ts, n, v)
        _ts.log.disabled = quiet


# ── exploration ─────────────────────────────────────────────────────


def _run(prefix, name, expanded, stack):
    global _S
    _S = _Sched(prefix, name)
    return _S.run(expanded, stack)


def explore(names: tuple[str, ...] = tuple(SCENARIOS), cap: int = 60000) -> tuple[dict, dict, list]:
    """Reached abstract states, edges and initial keys over every interleaving of *names*."""
    seen: dict[tuple, dict] = {}
    edges: dict[tuple, set] = {}
    inits = []
    with _patched():
        for name in names:
            expanded: set = set()
            stack: list[tuple[str, ...]] = [()]
            first = True
            while stack:
                path = _run(stack.pop(), name, expanded, stack)
                if first:
                    inits.append(path[0][0])
                    first = False
                for k, s in path:
                    seen.setdefault(k, s)
                    edges.setdefault(k, set())
                for (a, _), (b, _) in zip(path, path[1:], strict=False):
                    if a != b:
                        edges[a].add(b)
                if len(seen) > cap:
                    raise RuntimeError(f"state explosion > {cap}")
    return seen, edges, inits


# ── invariants and emission ─────────────────────────────────────────


def _all_done(s: dict) -> bool:
    return all(p in ("done", "none") for p in s["pc"])


def _closed_ok(s: dict) -> bool:
    if s["pc"][0] != "done":
        return True
    return (
        _all_done(s)
        and s["held"] == 0
        and s["nconns"] == 0
        and s["fds"] == 0
        and s["listener"] != "open"
    )


_INV: dict[str, tuple[str, str, object]] = {
    "ReadersBounded": (
        "live readers never exceed the slot cap, each holds a slot",
        "w.live <= w.held /\\ w.held <= MaxConn[w.scen]",
        lambda s: s["live"] <= s["held"] <= SCENARIOS[s["scen"]].max_conn,
    ),
    "QueueBounded": (
        "the queue never exceeds its capacity",
        "w.qlen <= Cap[w.scen]",
        lambda s: s["qlen"] <= SCENARIOS[s["scen"]].capacity,
    ),
    "Accounting": (
        "every queued seed is popped or pending; no seed without a connection",
        "w.received = w.popped + w.qlen /\\ w.received + w.dropped <= w.accepted",
        lambda s: (
            s["received"] == s["popped"] + s["qlen"]
            and s["received"] + s["dropped"] <= s["accepted"]
        ),
    ),
    "ClosedClean": (
        "once close() returns: no thread, slot, registered or open connection, listener",
        '(w.pc[1] = "done") => (\\A i \\in DOMAIN w.pc : w.pc[i] \\in {"done", "none"})'
        ' /\\ w.held = 0 /\\ w.nconns = 0 /\\ w.fds = 0 /\\ w.listener # "open"',
        _closed_ok,
    ),
    "NoLateEnqueue": (
        "nothing is queued after close() returns",
        "~w.late",
        lambda s: not s["late"],
    ),
    "NoOverRelease": (
        "no slot is released twice",
        "~w.over_release",
        lambda s: not s["over_release"],
    ),
    "NoListenerLeak": (
        "a failed ctor frees the port",
        "~w.listener_leak",
        lambda s: not s["listener_leak"],
    ),
    "NoUncaught": ("no thread dies of an exception", "~w.crash", lambda s: not s["crash"]),
    "NoDeadlock": ("some thread can step until all are done", "~w.stuck", lambda s: not s["stuck"]),
}
INVARIANTS = tuple(_INV)
PROPERTIES = ("Terminates",)
_TERMINATES = 'Terminates == <>(\\A i \\in DOMAIN w.pc : w.pc[i] \\in {"done", "none"})'


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


_INTS = ("qlen", "received", "dropped", "popped", "accepted", "held", "live", "nconns", "fds")


def literal(s: dict, node: int) -> str:
    """TLA+ record of an abstract state; *node* keeps states with different locals apart."""
    pc = "<<" + ", ".join(f'"{p}"' for p in s["pc"]) + ">>"
    head = f'[node |-> {node}, scen |-> "{s["scen"]}", pc |-> {pc}, lock |-> "{s["lock"]}", listener |-> "{s["listener"]}"'
    ints = "".join(f", {f} |-> {s[f]}" for f in _INTS)
    bools = "".join(f", {f} |-> {_b(s[f])}" for f in ("stop", *_FLAGS))
    return head + ints + bools + "]"


def _fn(field: str) -> str:
    return " @@ ".join(f'("{n}" :> {getattr(sc, field)})' for n, sc in SCENARIOS.items())


def emit(seen: dict, edges: dict, inits: list) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Terminates``."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE TcpSeed ----",
        "EXTENDS Naturals, Sequences, TLC",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        f"MaxConn == {_fn('max_conn')}",
        f"Cap == {_fn('capacity')}",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* every thread finishes.", _TERMINATES, ""]
    # Tables, not one disjunct per edge: TLC looks a successor up instead of
    # comparing every state record on every step.
    states = ",\n  ".join(literal(seen[k], i) for i, k in enumerate(keys))
    succ = ",\n  ".join(
        "{" + ", ".join(str(idx[t] + 1) for t in sorted(edges[k], key=repr)) + "}" for k in keys
    )
    out += [f"St == <<\n  {states}\n>>", "", f"Succ == <<\n  {succ}\n>>", ""]
    out += ["Init == w \\in {" + ", ".join(f"St[{idx[k] + 1}]" for k in inits) + "}", ""]
    out += ["Next == \\E j \\in Succ[w.node + 1] : w' = St[j]", ""]
    out += ["Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "TcpSeed", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
