"""Explicit-state TLA+ model of libc_shm and every caller's SysV segment lifecycle.

Drives the real wrappers and their callers against a scripted kernel; every
outcome the kernel could pick is a choice point, and every choice sequence is
run (``tla_extract.py libc_shm``)::

    kernel  shmget -> id | -1          shmat -> addr | (void *) -1
            shmdt  -> 0 | -1 (EINVAL: not mapped)
            shmctl(IPC_RMID) -> 0 | -1 (no such segment / already removed)
            a removed segment persists until its last shmdt (Linux semantics)
    callers ShmCoverage (+resize) and the 7 other shm.py segments,
            CmpCounterShm, CmpRecordShm, PersistentRunner (fork/pipe/tmpfile
            may fail), InProcessRunner (attaches the owner's segment),
            minimize._read_shm_edges

Each mapping is backed by a real buffer, so caller code runs unchanged;
ctypes.memset/memmove/string_at are checked against the live mappings.
Not modeled: from_address views (NoDanglingSeg in the shm/cmp_* AST models),
the C shim's own attach, and segments shared across processes.
"""

from __future__ import annotations

import ctypes
import gc
import io
import os
import tempfile
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout

from fuzzer_tool.adapters import cmp_shm, cmplog_rec_shm, inprocess, libc_shm, shm
from fuzzer_tool.adapters import persistent_signal as ps
from fuzzer_tool.services import minimize

_ID_BASE = 1 << 30  # fake ids: far from the kernel's, should one ever escape
_SMALL = 64  # entries / bytes per scenario segment
_FAILED_LO = libc_shm.SHMAT_FAILED - (1 << 32)  # sentinel plus any offset into it
_STOPPED = 0x137F  # waitpid status: stopped by SIGSTOP
_FAKE_PID = 1 << 22  # above pid_max: never a real process
_FLAGS = ("baduse", "baddt", "badrm", "lie", "raised", "escape")
_REAL = {n: getattr(ctypes, n) for n in ("memset", "memmove", "string_at")}
_WRAPPERS = ("shmget", "shmat", "shmdt", "shmctl_rmid")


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


class _Seg:
    def __init__(self, size: int) -> None:
        self.size = size
        self.nattch = 0
        self.removed = False


class _Kernel:
    """SysV shm as ``libc_shm.libc`` sees it: ids, mappings, deferred destroy."""

    def __init__(self) -> None:
        self.segs: dict[int, _Seg] = {}
        self.maps: dict[int, int] = {}  # attach address -> id
        self.ranges: dict[int, int] = {}  # every address ever mapped -> its size
        self.bufs: list[ctypes.Array] = []  # kept alive: a stale view never faults
        self.next_id = _ID_BASE
        self.last = 0  # raw result of the latest call
        self.calls = 0

    def _ret(self, op: str, raw: int) -> int:
        self.calls += 1
        self.last = raw
        _W.snap(op)
        return raw

    def _reap(self, sid: int) -> None:
        seg = self.segs[sid]
        if seg.removed and not seg.nattch:
            del self.segs[sid]

    def shmget(self, key: int, size: int, flags: int) -> int:
        if _W.choices.pick(2):
            return self._ret("shmget", -1)
        self.next_id += 1
        self.segs[self.next_id] = _Seg(size)
        return self._ret("shmget", self.next_id)

    def shmat(self, sid: int, addr: object, flags: int) -> int:
        seg = self.segs.get(sid)
        if seg is None or _W.choices.pick(2):
            return self._ret("shmat", libc_shm.SHMAT_FAILED)
        buf = ctypes.create_string_buffer(seg.size)
        self.bufs.append(buf)
        base = ctypes.addressof(buf)
        self.maps[base], self.ranges[base] = sid, seg.size
        seg.nattch += 1
        return self._ret("shmat", base)

    def shmdt(self, ptr: ctypes.c_void_p) -> int:
        sid = self.maps.pop(ptr.value or 0, None)
        if sid is None:
            _W.flags["baddt"] = True
            return self._ret("shmdt", -1)
        self.segs[sid].nattch -= 1
        self._reap(sid)
        return self._ret("shmdt", 0)

    def shmctl(self, sid: int, cmd: int, buf: object) -> int:
        seg = self.segs.get(sid)
        if seg is None or seg.removed:
            _W.flags["badrm"] = True
            return self._ret("rmid", -1)
        seg.removed = True
        self._reap(sid)
        return self._ret("rmid", 0)

    def usable(self, addr: object) -> bool:
        """Whether *addr* may be touched: inside a live mapping, or not shm at all."""
        if not isinstance(addr, int) or not addr or addr >= _FAILED_LO:
            return False
        for base, size in self.ranges.items():
            if base <= addr < base + size:
                return base in self.maps
        return True


class _World:
    """One run: choices, the kernel, flags, created objects and the states passed."""

    def __init__(self, prefix: tuple[int, ...], scn: str = "") -> None:
        self.choices = _Choices(prefix)
        self.kernel = _Kernel()
        self.scn = scn
        self.flags = dict.fromkeys(_FLAGS, False)
        self.objs: list[object] = []
        self.path: list[dict] = []
        self.closed = False

    def snap(self, pc: str) -> None:
        if self.closed:
            return
        segs = self.kernel.segs.values()
        zombie = sum(s.removed for s in segs)
        self.path.append(
            dict(
                step=len(self.path),  # makes the abstraction acyclic: Terminates
                scn=self.scn,
                pc=pc,
                live=len(segs) - zombie,
                zombie=zombie,
                maps=len(self.kernel.maps),
                **self.flags,
            )
        )


_W = _World(())


# ── checked seams: wrappers and ctypes memory primitives ────────────


def _checked(name: str, orig: Callable) -> Callable:
    """A libc_shm wrapper whose result is compared with the raw call it made."""

    def call(*args, **kwargs):
        before = _W.kernel.calls
        res = orig(*args, **kwargs)
        made, raw = _W.kernel.calls > before, _W.kernel.last
        _W.flags["lie"] |= not _truthful(name, args, res, made, raw)
        return res

    return call


def _truthful(name: str, args: tuple, res: object, made: bool, raw: int) -> bool:
    if name in ("shmdt", "shmctl_rmid") and not made:
        # No syscall: only for a None / null handle, reported as False.
        return res is False and not args[0]
    if name == "shmat":
        return res is None if raw == libc_shm.SHMAT_FAILED else res == raw
    if name == "shmget":
        return res is None if raw < 0 else res == raw
    return res is (raw == 0)


def _memset(dst, c, n):
    if not _W.kernel.usable(dst):
        _W.flags["baduse"] = True
        return dst
    return _REAL["memset"](dst, c, n)


def _memmove(dst, src, n):
    shm_src = isinstance(src, int) or src is None
    if not _W.kernel.usable(dst) or (shm_src and not _W.kernel.usable(src)):
        _W.flags["baduse"] = True
        return dst
    return _REAL["memmove"](dst, src, n)


def _string_at(ptr, size=-1):
    if not _W.kernel.usable(ptr):
        _W.flags["baduse"] = True
        return bytes(max(size, 0))
    return _REAL["string_at"](ptr, size)


# ── fake process / file layer for PersistentRunner ─────────────────


def _fork() -> int:
    if _W.choices.pick(2):
        raise OSError(11, "fork: EAGAIN")
    return _FAKE_PID


def _pipe() -> tuple[int, int]:
    if _W.choices.pick(2):
        raise OSError(24, "pipe: EMFILE")
    return os.pipe()


def _waitpid(pid: int, flags: int) -> tuple[int, int]:
    # Stopped at the init SIGSTOP, or exited at once (not a persistent target).
    return pid, (0 if _W.choices.pick(2) else _STOPPED)


def _tmpfile():
    if _W.choices.pick(2):
        raise OSError(24, "TemporaryFile: EMFILE")
    return tempfile.TemporaryFile()  # noqa: SIM115 - the runner closes it


_PS_OS = types.SimpleNamespace(
    **{k: getattr(os, k) for k in dir(os) if not k.startswith("__")}
    | dict(fork=_fork, pipe=_pipe, waitpid=_waitpid, kill=lambda pid, sig: None)
)
_PS_TMP = types.SimpleNamespace(TemporaryFile=_tmpfile)


class _Quiet:
    def __getattr__(self, name: str) -> Callable:
        return lambda *a, **k: None


@contextmanager
def _patched() -> Iterator[None]:
    kernel = types.SimpleNamespace(
        shmget=lambda *a: _W.kernel.shmget(*a),
        shmat=lambda *a: _W.kernel.shmat(*a),
        shmdt=lambda *a: _W.kernel.shmdt(*a),
        shmctl=lambda *a: _W.kernel.shmctl(*a),
    )
    wrappers = {n: getattr(libc_shm, n) for n in _WRAPPERS}
    saved = (libc_shm.libc, shm._atexit_weak, ps.os, ps.tempfile, ps.log, inprocess.log)
    libc_shm.libc, shm._atexit_weak = kernel, lambda obj: None
    ps.os, ps.tempfile, ps.log, inprocess.log = _PS_OS, _PS_TMP, _Quiet(), _Quiet()
    for n, f in wrappers.items():
        setattr(libc_shm, n, _checked(n, f))
    for n in _REAL:
        setattr(ctypes, n, globals()[f"_{n}"])
    try:
        yield
    finally:
        for n, f in _REAL.items():
            setattr(ctypes, n, f)
        for n, f in wrappers.items():
            setattr(libc_shm, n, f)
        libc_shm.libc, shm._atexit_weak, ps.os, ps.tempfile, ps.log, inprocess.log = saved


# ── scenarios: how each caller holds a segment ─────────────────────


def _step(pc: str, fn: Callable[[], object]) -> object:
    """A teardown call: it must not raise."""
    try:
        return fn()
    except Exception:  # noqa: BLE001 - any escape is the NoTeardownRaise finding
        _W.flags["raised"] = True
        return None
    finally:
        _W.snap(pc)


def _build(cls: type, *args) -> object | None:
    """``cls(*args)``; a failed constructor's object still gets ``__del__``'s cleanup."""
    obj = cls.__new__(cls)
    _W.objs.append(obj)
    try:
        obj.__init__(*args)
    except OSError:
        _W.snap("init_failed")
        if hasattr(cls, "__del__"):
            _step("del", obj.__del__)
        return None
    _W.snap("built")
    return obj


def _owned(cls: type, *args) -> Callable[[], None]:
    """An shm.py segment: build, then cleanup() and the later __del__."""

    def run() -> None:
        obj = _build(cls, *args)
        if obj is None:
            return
        _step("cleanup", obj.cleanup)
        _step("del", obj.__del__)

    return run


def _coverage() -> None:
    cov = _build(shm.ShmCoverage, _SMALL)
    if cov is None:
        return
    _step("resize", lambda: cov.resize(2 * _SMALL))
    _step("cleanup", cov.cleanup)
    _step("del", cov.__del__)


def _distance() -> None:
    table = _build(shm.DistanceTableShm, {1: 1.0})
    if table is None:
        return
    hits = _build(shm.DistHitsShm, table)
    if hits is not None:
        _step("cleanup", hits.cleanup)
        _step("del", hits.__del__)
    _step("cleanup", table.cleanup)
    _step("del", table.__del__)


def _finalized(cls: type, *args) -> Callable[[], None]:
    """A cmplog segment: the weakref finalizer owns it (explicit, then GC)."""

    def run() -> None:
        obj = _build(cls, *args)
        if obj is None:
            return
        _step("finalize", obj._finalizer)
        _step("finalize", obj._finalizer)

    return run


def _started(pc: str, fn: Callable[[], bool]) -> bool:
    """A bool-returning start: a raise escapes it (fuzzer.py then drops the runner)."""
    try:
        ok = fn()
    except Exception:  # noqa: BLE001 - any escape is the NoEscape finding
        _W.flags["escape"] = True
        ok = False
    _W.snap(pc)
    return ok


def _persistent() -> None:
    r = ps.PersistentRunner("/bin/true", map_size=_SMALL)
    _W.objs.append(r)
    if not _started("start", r.start):  # False: start cleaned up; raise: dropped
        return
    _started("restart", r.restart)
    _step("stop", r.stop)
    _step("stop", r.stop)


def _runner(env_id: str) -> inprocess.InProcessRunner:
    saved = inprocess.InProcessRunner._start
    inprocess.InProcessRunner._start = lambda self: None  # no target to load
    try:
        r = inprocess.InProcessRunner(
            target="/bin/true", timeout=1, shm_size=_SMALL, coverage_env_id=env_id
        )
    finally:
        inprocess.InProcessRunner._start = saved
    _W.objs.append(r)
    return r


def _inprocess() -> None:
    """InProcessRunner caches its own attach of the coverage owner's segment."""
    cov = _build(shm.ShmCoverage, _SMALL)
    if cov is None:
        return
    r = _runner(cov.env_id)
    _step("read", r.read_bitmap)
    _step("reset", r.reset_bitmap)
    if _step("resize", lambda: cov.resize(2 * _SMALL)):
        _step("redirect", lambda: r.update_shm_after_resize(cov._ptr, 2 * _SMALL, cov.env_id))
        _step("read", r.read_bitmap)
    # Either may be torn down first.
    first, second = (r.stop, cov.cleanup) if _W.choices.pick(2) else (cov.cleanup, r.stop)
    _step("teardown", first)
    _step("teardown", second)
    _step("del", cov.__del__)


def _minimize() -> None:
    """The caller owns the segment; _read_shm_edges attaches, reads, detaches."""
    seg = libc_shm.shmget(_SMALL)
    if seg is None:
        return
    _step("read", lambda: minimize._read_shm_edges(str(seg), _SMALL))
    _step("rmid", lambda: libc_shm.shmctl_rmid(seg))


SCENARIOS: dict[str, Callable[[], None]] = {
    "coverage": _coverage,
    "distance": _distance,
    "node_bitmap": _owned(shm.NodeBitmapShm, 8),
    "block_bitmap": _owned(shm.BlockBitmapShm, 8),
    "value_profile": _owned(shm.ValueProfileShm),
    "c11": _owned(shm.C11Shm, 4),
    "ijon": _owned(shm.IjonMaxShm, 4),
    "cmp_counter": _finalized(cmp_shm.CmpCounterShm),
    "cmp_rec": _finalized(cmplog_rec_shm.CmpRecordShm, 2, 1, 1, 1),
    "persistent": _persistent,
    "inprocess": _inprocess,
    "minimize": _minimize,
}


# ── one run ─────────────────────────────────────────────────────────


def _inert(obj: object) -> None:
    """After the run: nothing a later __del__ / atexit could hand to the real libc."""
    fin = getattr(obj, "_finalizer", None)
    if fin is not None:
        fin.detach()
    if isinstance(obj, ps.PersistentRunner):
        obj.shm_id, obj.shm_ptr, obj.pid = None, 0, None
        obj._cleanup()  # closes its stderr file
    elif isinstance(obj, inprocess.InProcessRunner):
        obj._shm_ptr = None
        obj.stop()  # releases its fds now, not at GC
    elif type(obj).__module__ == shm.__name__:
        obj._ptr, obj.shm_id = None, -1  # type: ignore[attr-defined]


def _run(prefix: tuple[int, ...]) -> _World:
    global _W
    _W = _World(prefix)
    _W.snap("init")
    names = list(SCENARIOS)
    _W.scn = names[_W.choices.pick(len(names))]
    try:
        SCENARIOS[_W.scn]()
    except Exception:  # noqa: BLE001 - outside the caller's contract: NoEscape
        _W.flags["escape"] = True
    finally:
        _W.snap("done")
        _W.closed = True
        for obj in _W.objs:
            _inert(obj)
        _W.objs.clear()
    return _W


# ── exploration ─────────────────────────────────────────────────────


def _key(s: dict) -> tuple:
    return tuple(s[f] for f in ("step", "scn", "pc", "live", "zombie", "maps", *_FLAGS))


def explore() -> tuple[dict, dict]:
    """Reached abstract states and edges over every choice sequence."""
    seen: dict[tuple, dict] = {}
    edges: dict[tuple, set] = {}
    stack: list[tuple[int, ...]] = [()]
    gc.collect()  # the caller's dropped segments go to the real libc, not the model
    with _patched(), redirect_stdout(io.StringIO()):  # resize's "[!] skipped" lines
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
        gc.collect()  # any __del__ left runs against the scripted kernel
    return seen, edges


# ── invariants and emission ─────────────────────────────────────────

_DONE = 'w.pc = "done"'
_INV: dict[str, tuple[str, str, Callable[[dict], bool]]] = {
    "NoUseUnmapped": (
        "memory is touched only through a live mapping (never a failed shmat, never after shmdt)",
        "~w.baduse",
        lambda s: not s["baduse"],
    ),
    "NoDoubleDetach": (
        "shmdt only names a mapped address",
        "~w.baddt",
        lambda s: not s["baddt"],
    ),
    "NoStaleRmid": (
        "IPC_RMID only names a live, unremoved segment: a stale id may be another's now",
        "~w.badrm",
        lambda s: not s["badrm"],
    ),
    "WrapperTruth": (
        "a wrapper's None / bool matches the raw call; None and null make no call",
        "~w.lie",
        lambda s: not s["lie"],
    ),
    "NoTeardownRaise": (
        "cleanup / __del__ / stop / finalizer never raise, even after a failed init",
        "~w.raised",
        lambda s: not s["raised"],
    ),
    "NoEscape": (
        "failure reaches the caller as its contract says (False, OSError), never otherwise",
        "~w.escape",
        lambda s: not s["escape"],
    ),
    "NoLeak": (
        "every shmget'd segment is removed by the end of the run",
        f"{_DONE} => w.live = 0",
        lambda s: s["pc"] != "done" or not s["live"],
    ),
    "NoZombie": (
        "a removed segment is detached everywhere by the end: it persists until the last shmdt",
        f"{_DONE} => w.zombie = 0",
        lambda s: s["pc"] != "done" or not s["zombie"],
    ),
}
INVARIANTS = tuple(_INV)
PROPERTIES = ("Terminates",)
_TERMINATES = 'Terminates == <>(w.pc = "done")'


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _b(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def literal(s: dict) -> str:
    """TLA+ record of an abstract state."""
    head = (
        f'[step |-> {s["step"]}, scn |-> "{s["scn"]}", pc |-> "{s["pc"]}", live |-> {s["live"]}, '
        f"zombie |-> {s['zombie']}, maps |-> {s['maps']}"
    )
    return head + "".join(f", {f} |-> {_b(s[f])}" for f in _FLAGS) + "]"


def emit(seen: dict, edges: dict) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Terminates``."""
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    init = _key(next(iter(seen.values())))
    out = [
        "---- MODULE LibcShm ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* every run reaches its end.", _TERMINATES, ""]
    out += [f"S{i} == {literal(seen[k])}" for i, k in enumerate(keys)]
    out += ["", f"Init == w = S{idx[init]}", "", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[t]}"
        for k in keys
        for t in sorted(edges[k], key=repr)
    ]
    out += ["  \\/ FALSE", "", "Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "LibcShm", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
