#!/usr/bin/env python3
"""Extract a TLA+ model from a ``@tla.machine`` class and check it with TLC.

    python tools/tla_extract.py <machine> --check      # MACHINES: forkserver, persistent, ...
    python tools/tla_extract.py pkg.module:Class --out DIR

Pipeline:

    @tla.machine spec ──┐
    (state, model,      │
     ignore, replies)   ▼
    class source ─ast─> Compiler (CPS) ─> Emitter ─> <Class>.tla + <Class>.cfg (every invariant) ─> TLC
                         │                  │                    │
                         │ entries,         │ Init (__init__ +   │ EXTENDS formal/tla/Syscalls.tla
                         │ inlined self     │ SETUP), Call_<m>,  │ (hand-written outcomes:
                         │ calls, handlers  │ Die, Fire, H_<h>   │  Popen, pipes, files, fork,
                         ▼                  ▼                    │  waitpid, kill, signals,
                                                                 │  ptrace, SysV shm)

Compiler: each statement receives its continuations (fall through, return,
raise, break, continue) and emits a TLA+ expression. A call with several
outcomes becomes a Syscalls.tla operator applied to LAMBDA continuations;
a continuation reached from more than one place is emitted once as a LET.

    calls      self methods and same-module functions inline (<= 3 nested);
               @tla.opaque ones return a choice;
               model= / stdlib (os.fork, waitpid, kill, signal.*) map to Syscalls ops;
               weakref.finalize in a SEGMENT field: its first call runs the callback;
               ignore= drops a call; anything else is ExtractError(file:line)
    loops      while: unrolled 3x (clock-only condition -> expired, `while True` ->
               deeper paths pruned, else LoopBound);
               for: only with no modeled effect (skipped)
    signals    a class touching signal.signal/setitimer gets Fire at every modeled
               or ignored call: an armed timer runs its handler, is ignored, or kills
    values     int and short str constants are TLA strings; Python's (0, 0) from
               waitpid(WNOHANG) reads WIFEXITED; unmodeled -> havoc: conditions over
               it take both branches ([havoc]); a join keeps whether a havoc is None

Liveness: a model module's LIVENESS (name -> (p, q), p ~> q) is checked under
Spec with weak fairness of each FAIR entry, taken without the call budget.

Invariants: NoOrphan, NoHang, NoUncaught, RecursionBound, NoDesync, SetupCleanup,
NoStaleKill, NoFatalSignal, LoopBound, NoShmLeak (+ NoDanglingSeg with SEGMENT fields),
NoFdUseAfterClose,
plus each class's own (skipped while hung).
"""

import argparse
import ast
import builtins
import contextlib
import functools
import importlib
import inspect
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from dataclasses import replace as _replace
from enum import Enum
from pathlib import Path

# Runnable from a checkout without `pip install -e`: src/ for fuzzer_tool, root for module:Class.
_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT), str(Path(__file__).resolve().parent)]

import tla_lean  # noqa: E402  (tools/, next to this file)

from fuzzer_tool.core import tla  # noqa: E402

MACHINES = {
    "forkserver": "fuzzer_tool.adapters.forkserver:ForkserverRunner",
    "persistent": "fuzzer_tool.adapters.persistent_subprocess:PersistentLoader",
    "gdbjob": "fuzzer_tool.core.analyzers.analyzer_trace:GdbJob",
    "push": "fuzzer_tool.services.push:PushNotifier",
    "persistent_signal": "fuzzer_tool.adapters.persistent_signal:PersistentRunner",
    "stack_sampler": "fuzzer_tool.adapters.stack_sampler:StackSampler",
    "inprocess": "fuzzer_tool.adapters.inprocess:InProcessRunner",
    "frontier": "fuzzer_tool.adapters.frontier_cov:FrontierOracle",
    "ptrace": "fuzzer_tool.services.runner:TargetRunner",
    "shm": "fuzzer_tool.adapters.shm:ShmCoverage",
    "coredump": "fuzzer_tool.adapters.coredump:CoredumpCrosscheck",
    "coredump_trigger": "fuzzer_tool.adapters.coredump:CoreDumpTrigger",
    "crash_gdb": "fuzzer_tool.services.crash_gdb:CrashGdbQueue",
    "cmp_rec_shm": "fuzzer_tool.adapters.cmplog_rec_shm:CmpRecordShm",
    "cmp_counter_shm": "fuzzer_tool.adapters.cmp_shm:CmpCounterShm",
    "fifo_drain": "fuzzer_tool.core.cmplog:_FifoDrain",
    "shim_guard": "fuzzer_tool.adapters.afl_shim_model:ShimGuard",
    "shim_cmplog": "fuzzer_tool.adapters.afl_cmplog_model:ShimCmplog",
    "ffmpeg_read": "targets.ffmpeg_read_model:FfmpegRead",
    "loader_direct": "fuzzer_tool.adapters.fuzz_loader_model:LoaderDirect",
    "shim_timer": "fuzzer_tool.adapters.afl_timer_model:ShimTimer",
    "gstreamer_read": "targets.gstreamer_read_model:GstreamerRead",
    "png_read": "targets.png_read_model:PngRead",
    "glib_quiet_print": "targets.glib_quiet_print_model:GlibQuietPrint",
    "guard_arena": "fuzzer_tool.adapters.guard_arena:GuardArena",
    "memfd_input": "fuzzer_tool.adapters.memfd_input:MemfdInput",
    "respawn_backoff": "fuzzer_tool.adapters.respawn_backoff:RespawnBackoff",
}
BUILTIN_INVARIANTS = (
    "NoOrphan",
    "NoHang",
    "NoUncaught",
    "RecursionBound",
    "NoDesync",
    "SetupCleanup",
    "NoStaleKill",
    "NoFatalSignal",
    "LoopBound",
)

_SYSCALLS = Path(__file__).resolve().parent.parent / "formal" / "tla" / "Syscalls.tla"
_JAR_NAME = "tla2tools.jar"
_MAX_INLINE = 3  # nested activations of one method before "Overflow"
_RECURSION_LIMIT = 20_000
_TLC_TIMEOUT = 600
_UNCATCHABLE = ('"Hang"', '"Overflow"', '"Killed"', '"LoopBound"')
_LOOP_UNROLL = 3  # while-loop iterations explored before the bound
_UNREAPED = '{"live", "dead", "stopped"}'
_INT_CMP = {ast.Eq: "=", ast.NotEq: "#", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
# signal.ITIMER_* -> the signal it delivers.
_ITIMER_SIG = {"ITIMER_REAL": "SIGALRM", "ITIMER_PROF": "SIGPROF", "ITIMER_VIRTUAL": "SIGVTALRM"}
_SIG_CONST = {"SIG_DFL": "default", "SIG_IGN": "ignore"}
# os.W* status predicates over a waitpid status tag.
_STOPPED = '{"stopped:SIGSTOP", "stopped:SIGTRAP", "stopped:SIGSEGV", "stopped:other"}'
_SEG_LIVE = '{"det", "att", "rmatt"}'  # segment exists or is still mapped
_FINALIZE = "weakref.finalize"
_STOP_SIGS = ("SIGSTOP", "SIGTRAP", "SIGSEGV")
_WSTOPSIG = (
    "(CASE "
    + " [] ".join(f'{{s}} = "stopped:{g}" -> "{g}"' for g in _STOP_SIGS)
    + ' [] OTHER -> "SIGOTHER")'
)
# Python's os.waitpid returns status 0 for "no event" (WNOHANG), and WIFEXITED(0) is true.
_EXITED = '{"exited", "none", "0"}'
_WSTATUS = {
    "os.WIFEXITED": lambda s: Val(f"({s} \\in {_EXITED})", VKind.BOOL),
    "os.WIFSIGNALED": lambda s: Val(f'({s} = "signaled")', VKind.BOOL),
    "os.WIFSTOPPED": lambda s: Val(f"({s} \\in {_STOPPED})", VKind.BOOL),
    "os.WSTOPSIG": lambda s: Val(_WSTOPSIG.format(s=s), VKind.STR),
    "os.WEXITSTATUS": lambda s: HAVOC,
    "os.WTERMSIG": lambda s: HAVOC,
}
_SIGNAL_CALLS = ("signal.signal", "signal.setitimer")
_SHORT_STR = re.compile(r"[\w .:/+-]{0,40}")  # string constants kept as TLA strings
_NO_DEADLINE = "NO_DEADLINE"
_NONE_HANDLE = "0"
_NONE_STR = '"None"'

# Exception classes the model can raise, child -> parent.
_PARENT: dict[str, str | None] = {
    "BrokenPipeError": "OSError",
    "ProcessLookupError": "OSError",
    "ChildProcessError": "OSError",
    "TypeError": "Exception",
    "IndexError": "Exception",
    "RuntimeError": "Exception",
    # The respawn circuit breaker (adapters/respawn_backoff.py).
    "RespawnLoopError": "RuntimeError",
    "FileNotFoundError": "OSError",
    "OSError": "Exception",
    "ValueError": "Exception",
    "AttributeError": "Exception",
    "TimeoutExpired": "SubprocessError",
    "SubprocessError": "Exception",
    "Exception": "BaseException",
    "BaseException": None,
    # afl_shim.c's siglongjmp (adapters/afl_shim_model.py): not an Exception, so a
    # bare `except Exception` in the model never swallows it.
    "_Jump": "BaseException",
    # libpng's error longjmp to the target's setjmp (targets/png_read_model.py).
    "_PngErr": "BaseException",
}


class ExtractError(Exception):
    """Source falls outside the supported subset."""


class ViolationError(ExtractError):
    """A Python-built model's explorer found a violated invariant (exit 1, not 2)."""


class VKind(Enum):
    """Abstract value kind at compile time."""

    BOOL = "bool"
    HANDLE = "handle"  # int id, 0 = None
    STR = "str"  # TLA string
    NONE = "none"  # the None literal, coerced on use
    HAVOC = "havoc"  # not modeled
    INT = "int"  # bounded counter value: TLA integer text


class HType(Enum):
    """What a handle refers to."""

    PROC = "proc"
    READER = "reader"
    FD = "fd"
    FILE = "file"
    SET = "set"  # a PROCSET field: a TLA set of proc ids
    PID = "pid"  # raw pid (os.fork, proc.pid)
    HANDLER = "handler"  # signal disposition / handler id
    LOCK = "lock"  # a LOCK field (its name)
    COND = "cond"  # a COND field (its name)
    QUEUE = "queue"  # a QUEUE field (its length)
    THREAD = "thread"  # a THREAD field (thread id)
    WAIT = "wait"  # os.waitpid result: status tag, pid half in Val.pair
    SEG = "seg"  # SysV shm segment: id and attach address both name it
    RAW_FD = "raw_fd"  # os.open fd (w.fds); FD is a proc's pipe (Fileno)
    EVENT = "event"  # an EVENT field (its name); its flag is w.s.<field>
    READY = "ready"  # select.select result: the read list, "" when it timed out


_FIELD_HTYPE = {
    tla.Kind.PROC: HType.PROC,
    tla.Kind.READER: HType.READER,
    tla.Kind.FILE: HType.FILE,
    tla.Kind.PROCSET: HType.SET,
    tla.Kind.PID: HType.PID,
    tla.Kind.LOCK: HType.LOCK,
    tla.Kind.COND: HType.COND,
    tla.Kind.QUEUE: HType.QUEUE,
    tla.Kind.THREAD: HType.THREAD,
    tla.Kind.SEGMENT: HType.SEG,
    tla.Kind.FD: HType.RAW_FD,
    tla.Kind.EVENT: HType.EVENT,
}
_HANDLE_KINDS = (
    tla.Kind.PROC,
    tla.Kind.READER,
    tla.Kind.FILE,
    tla.Kind.PID,
    tla.Kind.QUEUE,
    tla.Kind.THREAD,
    tla.Kind.SEGMENT,
    tla.Kind.FD,
)
# Kinds that turn a class into a thread model (tools/tla_threads.py).
_THREAD_KINDS = (tla.Kind.LOCK, tla.Kind.COND, tla.Kind.THREAD)
# Context managers whose body runs once and whose exit has no modeled effect.
_PASSTHROUGH_CTX = ("contextlib.ExitStack",)
_SUPPRESS_CTX = ("contextlib.suppress", "suppress")
_EXC = "__exc__"  # env slot: the exception a handler is running for (bare `raise`)


@dataclass(frozen=True)
class Val:
    """A compiled value: TLA text (None when unmodeled) plus kind."""

    tla: str | None
    kind: VKind
    htype: HType | None = None
    tags: frozenset[str] = frozenset()  # leading words of literal payloads, e.g. {"RUN"}
    pair: str | None = None  # HType.WAIT: the pid half of (pid, status)
    isnone: str | None = None  # HAVOC: TLA predicate "the value is None", when known


HAVOC = Val(None, VKind.HAVOC)
NONE_VAL = Val(None, VKind.NONE)

Env = dict[str, Val]
NextK = Callable[[str, Env], str]
RetK = Callable[[str, Val, Env], str]  # world, value, locals at the return
ExcK = Callable[[str, str, Env], str]
ValK = Callable[[str, Val], str]
RaiseK = Callable[[str, str], str]
WorldK = Callable[[str], str]


@dataclass
class Cont:
    """Where control goes after a statement."""

    nxt: NextK
    ret: RetK
    exc: ExcK
    brk: NextK | None = None  # `break` target inside a while loop
    cnt: NextK | None = None  # `continue` target


_EMPTY_CTORS = frozenset({"list", "set", "deque", "collections.deque"})


def _empty_ctor(node: ast.expr) -> bool:
    """``list()`` / ``set()`` / ``deque()``: an empty container, like ``[]``."""
    return (
        isinstance(node, ast.Call)
        and not node.args
        and not node.keywords
        and ast.unparse(node.func) in _EMPTY_CTORS
    )


class CallKind(Enum):
    """How a call site is compiled."""

    IGNORE = "ignore"
    INLINE = "inline"
    FUNC = "func"  # module-level function of the machine's module: inlined
    OPAQUE = "opaque"
    MODEL = "model"
    TYPED = "typed"
    PURE = "pure"
    STDLIB = "stdlib"  # os.fork/waitpid/kill, signal.* (fixed semantics)
    WSTATUS = "wstatus"  # os.W* predicates: pure over a status tag
    FINALIZER = "finalizer"  # weakref.finalize(obj, fn, *segs) into a SEGMENT field, or calling it


# (receiver type, attribute path) -> (operator, result kind, result htype)
_TYPED_OPS = {
    (HType.PROC, "poll"): ("Poll", VKind.STR, None),
    (HType.PROC, "kill"): ("Kill", VKind.STR, None),
    (HType.PROC, "wait"): ("Wait", VKind.STR, None),
    (HType.PROC, "stdin.write"): ("Write", VKind.STR, None),
    (HType.PROC, "stdin.flush"): ("Flush", VKind.STR, None),
    (HType.PROC, "stdin.close"): ("CloseStdin", VKind.STR, None),
    (HType.PROC, "stdout.fileno"): ("Fileno", VKind.HANDLE, HType.FD),
    (HType.READER, "readline"): ("ReadLineT", VKind.STR, None),
    (HType.READER, "read_exact"): ("ReadExact", VKind.STR, None),
    (HType.READER, "take_buffered"): ("TakeBuffered", VKind.STR, None),
    (HType.FILE, "seek"): ("FileUse", VKind.STR, None),
    (HType.FILE, "read"): ("FileUse", VKind.STR, None),
    (HType.FILE, "write"): ("FileUse", VKind.STR, None),
    (HType.FILE, "flush"): ("FileUse", VKind.STR, None),
    (HType.FILE, "close"): ("FileClose", VKind.STR, None),
}

# Proc / reader methods: called on a value the model lost track of, they fail loudly.
_PROC_PATHS = frozenset(p for (h, p) in _TYPED_OPS if h in (HType.PROC, HType.READER))

_MODEL_RESULT = {
    tla.Op.SPAWN: (VKind.HANDLE, HType.PROC),
    tla.Op.READER: (VKind.HANDLE, HType.READER),
    tla.Op.CLOSE_STREAMS: (VKind.STR, None),
    tla.Op.MAYBE: (VKind.STR, None),
    tla.Op.OPEN_FILE: (VKind.HANDLE, HType.FILE),
    tla.Op.KILLPG: (VKind.STR, None),
    tla.Op.MAY_FAIL: (VKind.STR, None),
    tla.Op.SHM_GET: (VKind.HANDLE, HType.SEG),
    tla.Op.SHM_AT: (VKind.HANDLE, HType.SEG),
    tla.Op.SHM_DT: (VKind.STR, None),
    tla.Op.SHM_RMID: (VKind.STR, None),
    tla.Op.BOUNDED_WAIT: (VKind.STR, None),
}
_MODEL_ARGS = {
    tla.Op.SPAWN: 0,
    tla.Op.READER: 1,
    tla.Op.CLOSE_STREAMS: 1,
    tla.Op.MAYBE: 0,
    tla.Op.OPEN_FILE: 0,
    tla.Op.KILLPG: 1,
    tla.Op.MAY_FAIL: 0,
    tla.Op.SHM_GET: 0,
    tla.Op.SHM_AT: 1,
    tla.Op.SHM_DT: 1,
    tla.Op.SHM_RMID: 1,
    tla.Op.BOUNDED_WAIT: 1,
}
# Ops modeling a method call: the receiver is their first argument (`job.wait()`).
_RECEIVER_OPS = (tla.Op.BOUNDED_WAIT,)


@dataclass
class Model:
    """Generated TLA+ module and TLC config."""

    name: str
    tla: str
    invariants: list[str]
    havoc: list[str] = field(default_factory=list)
    properties: list[str] = field(default_factory=list)  # temporal: checked under Spec

    def cfg(self, bounds: "Bounds") -> str:
        """TLC config checking every invariant (and temporal property) in one run."""
        head = "SPECIFICATION Spec\n" if self.properties else "INIT Init\nNEXT Next\n"
        props = f"PROPERTY {' '.join(self.properties)}\n" if self.properties else ""
        return (
            head
            + f"CONSTANTS MaxProcs = {bounds.max_procs}\n          MaxCalls = {bounds.max_calls}\n"
            f"          MaxQueue = {bounds.max_queue}\n"
            f"          IntMax = {bounds.max_int}\n"
            f"INVARIANT {' '.join(self.invariants)}\n" + props
        )


@dataclass(frozen=True)
class Bounds:
    """State-space bounds."""

    max_procs: int = 3
    max_calls: int = 4
    max_queue: int = 2
    max_int: int = 3  # IntMax: upper bound of every INT field


@dataclass
class CheckResult:
    """TLC outcome over every invariant."""

    completed: bool
    violations: dict[str, str]
    states: int


def _handlers_match(names: list[str]) -> set[str]:
    """Known exception classes an ``except names`` clause catches."""
    out = set()
    for exc in _PARENT:
        cur: str | None = exc
        while cur is not None:
            if cur in names:
                out.add(exc)
                break
            cur = _PARENT.get(cur)
    return out


def _first_word(text: str | bytes) -> frozenset[str]:
    """Leading word of a literal payload: b"RUN 3\\n" -> {"RUN"}."""
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    words = text.split()
    return frozenset(words[:1])


def _is_finalize(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == _FINALIZE


def _tla_set(items) -> str:
    return "{" + ", ".join(f'"{i}"' for i in sorted(items)) + "}"


class _Join:
    """A continuation reached from several places, emitted once as a LET operator.

    Call sites go through ``stub``; ``wrap`` then compiles the body with the
    kinds merged over every call site and prefixes the LET.
    """

    def __init__(
        self,
        comp: "Compiler",
        body: Callable[..., str],
        extra: tuple[str, ...] = (),
        names: list[str] | None = None,
    ):
        self._comp = comp
        self._body = body
        self._extra = extra  # extra params besides world and locals, e.g. ("v",)
        self._names = sorted(comp.frame_names()) if names is None else names
        self._calls: list[tuple[Env, tuple[Val, ...]]] = []
        self.name = comp.fresh("K")

    def stub(self, w: str, env: Env, *extra: Val) -> str:
        """A call site. Arguments are placeholders until wrap() knows every site's kind."""
        call = len(self._calls)
        self._calls.append((env, extra))
        n = len(self._names) + len(extra)
        return f"{self.name}({', '.join([w, *(self._hole(call, i) for i in range(n))])})"

    def _hole(self, call: int, i: int) -> str:
        return f"\x00{self.name}:{call}:{i}\x00"

    # None at a call site is coerced to the merged kind's None.
    _NONE_AS = {VKind.STR: _NONE_STR, VKind.BOOL: "FALSE"}

    def _arg(self, v: Val, kind: VKind) -> str:
        if kind in (VKind.HAVOC, VKind.NONE) or v.tla is None:
            return self._NONE_AS.get(kind, _NONE_HANDLE) if v.kind is VKind.NONE else _NONE_HANDLE
        return v.tla

    def _merge(self, vals: list[Val]) -> tuple[VKind, HType | None, frozenset[str]]:
        tags = frozenset().union(*(v.tags for v in vals))
        kinds = {(v.kind, v.htype) for v in vals if v.kind is not VKind.NONE}
        if not kinds:
            return VKind.NONE, None, tags
        if len(kinds) == 1:
            kind, htype = kinds.pop()
            return kind, htype, tags
        if {k for k, _ in kinds} == {VKind.STR}:
            return VKind.STR, None, tags  # e.g. `status = 0` joined with a waitpid status
        return VKind.HAVOC, None, tags

    def _param(self, vals: list[Val], base: str) -> tuple[str, Val]:
        kind, htype, tags = self._merge(vals)
        p = self._comp.fresh(base)
        modeled = kind not in (VKind.HAVOC, VKind.NONE)
        isnone = None
        # A BOOL joined with an explicit None reads FALSE as a value: the twin keeps `is None`.
        if kind in (VKind.HAVOC, VKind.BOOL) and self._none_preds(vals) is not None:
            isnone = p + "_none"  # extra BOOL parameter, see _none_column
        return p, Val(p if modeled else None, kind, htype, tags, isnone=isnone)

    @staticmethod
    def _none_preds(vals: list[Val]) -> list[str] | None:
        """Per-site "is None" predicates, if every site knows; else None."""
        preds = [Compiler._is_none(v) for v in vals]
        if any(p is None for p in preds) or all(p == "FALSE" for p in preds):
            return None
        return preds

    def wrap(self, text: str) -> str:
        if not self._calls:
            return text
        wp = self._comp.fresh("w")
        params, env, extras, columns = [wp], {}, [], []
        # A name unbound at a site is never read on that path: it joins like None.
        named = [
            ([c[0].get(n, NONE_VAL) for c in self._calls], "l_" + n.lstrip("_"))
            for n in self._names
        ]
        extra = [([c[1][i] for c in self._calls], b) for i, b in enumerate(self._extra)]
        for j, (vals, base) in enumerate(named + extra):
            p, v = self._param(vals, base)
            params.append(p)
            if v.isnone:
                params.append(v.isnone)  # BOOL twin: this HAVOC value is None
            if j < len(named):
                env[self._names[j]] = v
            else:
                extras.append(v)
            columns.append((vals, v))
        for i, (vals, merged) in enumerate(columns):
            preds = self._none_preds(vals) if merged.isnone else None
            for call, v in enumerate(vals):
                arg = self._arg(v, merged.kind)
                if preds is not None:
                    arg = f"{arg}, {preds[call]}"
                text = text.replace(self._hole(call, i), arg)
        body = self._body(wp, env, *extras)
        return f"LET {self.name}({', '.join(params)}) ==\n{body}\nIN {text}"


class Compiler:
    """CPS compiler from a ``@tla.machine`` class to one TLA+ module."""

    def __init__(self, cls: type):
        spec = getattr(cls, tla.MACHINE_ATTR, None)
        if spec is None:
            raise ExtractError(f"{cls.__qualname__}: not decorated with @tla.machine")
        self.cls = cls
        self.spec: tla.MachineSpec = spec
        self.file = inspect.getsourcefile(cls) or "?"
        lines, self._line0 = inspect.getsourcelines(cls)
        tree = ast.parse(textwrap.dedent("".join(lines)))
        self._methods = {n.name: n for n in tree.body[0].body if isinstance(n, ast.FunctionDef)}
        self._globals = vars(sys.modules[cls.__module__])
        self._funcs: dict[str, ast.FunctionDef | None] = {}
        self._fields = {f: f.lstrip("_") for f in spec.state}
        self._counter = 0
        self._frames: list[set[str]] = []
        self._stack: list[str] = []
        self.havoc: list[str] = []
        self._pending_wraps: list[_Join] = []
        self._stmt = {
            ast.Expr: self._s_expr,
            ast.Assign: self._s_assign,
            ast.AnnAssign: self._s_annassign,
            ast.AugAssign: self._s_augassign,
            ast.If: self._s_if,
            ast.Return: self._s_return,
            ast.Pass: lambda n, w, env, k: k.nxt(w, env),
            ast.Raise: self._s_raise,
            ast.Try: self._s_try,
            ast.With: self._s_with,
            ast.For: self._s_for,
            ast.While: self._s_while,
            ast.Break: self._s_break,
            ast.Continue: self._s_continue,
            ast.FunctionDef: self._s_funcdef,
            ast.Assert: lambda n, w, env, k: k.nxt(w, env),  # stripped under -O
            ast.Delete: self._s_delete,
        }
        # Classes that touch signal dispositions get async handler interleaving.
        # @tla.opaque bodies are never compiled (e.g. a forked child's setup).
        compiled = [
            fn
            for name, fn in self._methods.items()
            if not hasattr(getattr(cls, name, None), tla.OPAQUE_ATTR)
        ]
        self.signals = any(
            isinstance(n, ast.Call) and ast.unparse(n.func) in _SIGNAL_CALLS
            for fn in compiled
            for n in ast.walk(fn)
        )
        self.handlers: dict[str, ast.FunctionDef] = {}  # handler id -> def
        self._in_handler = False
        self._finalizers = self._scan_finalizers(tree)

    def _scan_finalizers(self, tree: ast.AST) -> dict[str, ast.Call]:
        """``self.F = weakref.finalize(self, fn, ...)`` with F a SEGMENT field: F -> the call."""
        out = {}
        for node in ast.walk(tree):
            is_fin = isinstance(node, ast.Assign) and _is_finalize(node.value)
            fld = self._modeled_field(node.targets[0]) if is_fin else None
            if fld is not None and self.spec.state[fld] is tla.Kind.SEGMENT:
                out[fld] = node.value
        return out

    # ── helpers ────────────────────────────────────────────────────

    def fresh(self, base: str) -> str:
        self._counter += 1
        return f"{base}{self._counter}"

    def frame_names(self) -> set[str]:
        return self._frames[-1] if self._frames else set()

    def where(self, node: ast.AST) -> str:
        return f"{os.path.basename(self.file)}:{self._line0 + node.lineno - 1}"

    def fail(self, node: ast.AST, msg: str) -> ExtractError:
        return ExtractError(f"{self.where(node)}: {msg}: {ast.unparse(node)[:80]}")

    def _note_havoc(self, node: ast.AST) -> None:
        entry = f"{self.where(node)}: {ast.unparse(node)[:80]}"
        if entry not in self.havoc:
            self.havoc.append(entry)

    @staticmethod
    def _locals_of(fn: ast.FunctionDef) -> set[str]:
        names = {a.arg for a in fn.args.args[1:]} | {a.arg for a in fn.args.kwonlyargs}
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            if isinstance(node, ast.ExceptHandler) and node.name:
                names.add(node.name)
            if isinstance(node, ast.Raise) and node.exc is None:
                names.add(_EXC)
            if isinstance(node, ast.FunctionDef) and node is not fn:
                names.add(node.name)  # a nested handler survives joins like any local
        return names

    def _let(self, expr: str, then: WorldK) -> str:
        w2 = self.fresh("w")
        return f"LET {w2} == {expr} IN\n{then(w2)}"

    # ── statements ─────────────────────────────────────────────────

    def stmts(self, body: list[ast.stmt], w: str, env: Env, k: Cont) -> str:
        if not body:
            return k.nxt(w, env)
        head, rest = body[0], body[1:]
        if not rest:
            return self.stmt(head, w, env, k)
        k2 = _replace(k, nxt=lambda w2, e2: self.stmts(rest, w2, e2, k))
        return self.stmt(head, w, env, k2)

    def stmt(self, node: ast.stmt, w: str, env: Env, k: Cont) -> str:
        handler = self._stmt.get(type(node))
        if handler is None:
            raise self.fail(node, f"unsupported statement {type(node).__name__}")
        return handler(node, w, env, k)

    def _s_expr(self, node: ast.Expr, w: str, env: Env, k: Cont) -> str:
        if isinstance(node.value, ast.Constant):
            return k.nxt(w, env)  # docstring
        return self.expr(node.value, w, env, lambda w2, _v: k.nxt(w2, env), self._raise_to(k, env))

    def _raise_to(self, k: Cont, env: Env) -> RaiseK:
        return lambda w2, e: k.exc(w2, e, env)

    def _s_assign(self, node: ast.Assign, w: str, env: Env, k: Cont) -> str:
        if len(node.targets) != 1:
            raise self.fail(node, "chained assignment")
        return self._assign(node.targets[0], node.value, w, env, k)

    def _s_annassign(self, node: ast.AnnAssign, w: str, env: Env, k: Cont) -> str:
        if node.value is None:
            return k.nxt(w, env)
        return self._assign(node.target, node.value, w, env, k)

    def _s_augassign(self, node: ast.AugAssign, w: str, env: Env, k: Cont) -> str:
        fld = self._modeled_field(node.target)
        if fld is not None and self.spec.state[fld] is tla.Kind.INT:
            if not isinstance(node.op, ast.Add | ast.Sub):
                raise self.fail(node, "only += and -= on an int field")
            sym = "+" if isinstance(node.op, ast.Add) else "-"

            def apply(w2: str, v: Val) -> str:
                n = self._as_int(v)
                if n is None:
                    raise self.fail(
                        node, "augmented assignment of an unmodeled value to an int field"
                    )
                cur = self._field_val(fld, w2)
                new = Val(f"({cur.tla} {sym} {n})", VKind.INT)
                return self._store(node, fld, new, w2, lambda w3: k.nxt(w3, env))

            return self.expr(node.value, w, env, apply, self._raise_to(k, env))
        if self._modeled_field(node.target):
            raise self.fail(node, "augmented assignment to a modeled field")
        self._assert_pure(node.value, env)
        if isinstance(node.target, ast.Name):
            env = {**env, node.target.id: HAVOC}
        return k.nxt(w, env)

    def _modeled_field(self, node: ast.AST) -> str | None:
        is_self = (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        )
        if is_self and node.attr in self._fields:
            return node.attr
        return None

    def _assign(self, target: ast.expr, value: ast.expr, w: str, env: Env, k: Cont) -> str:
        fld = self._modeled_field(target)
        if fld is not None and self.spec.state[fld] is tla.Kind.PROCSET:
            return self._rebind_set(target, fld, value, w, env, k)

        def bind(w2: str, v: Val) -> str:
            return self._bind(target, v, w2, env, k)

        return self.expr(value, w, env, bind, self._raise_to(k, env))

    def _rebind_set(self, target, fld: str, value: ast.expr, w: str, env: Env, k: Cont) -> str:
        """``self.<procset> = []`` empties it; any computed list keeps the unreaped
        members (the reap-filter idiom, e.g. ``self._senders = alive``)."""
        self._assert_pure(value, env)
        name = self._fields[fld]
        empty = (isinstance(value, ast.List) and not value.elts) or _empty_ctor(value)
        kept = "{}" if empty else f'{{p \\in {w}.s.{name} : {w}.procs[p] \\in {{"live", "dead"}}}}'
        return self._let(f"[{w} EXCEPT !.s.{name} = {kept}]", lambda w2: k.nxt(w2, env))

    def _bind(self, target: ast.expr, v: Val, w: str, env: Env, k: Cont) -> str:
        if v.htype is HType.READY and not isinstance(target, ast.Tuple):
            raise self.fail(target, "unpack select.select into (r, w, x)")  # a tuple is truthy
        if isinstance(target, ast.Name):
            return k.nxt(w, {**env, target.id: v})
        fld = self._modeled_field(target)
        if fld is not None:
            return self._store(target, fld, v, w, lambda w2: k.nxt(w2, env))
        if isinstance(target, ast.Attribute | ast.Subscript):
            return self._bind_into(target, w, env, k)
        if isinstance(target, ast.Tuple):
            return self._bind_tuple(target, v, w, env, k)
        raise self.fail(target, "unsupported assignment target")

    def _bind_tuple(self, target: ast.Tuple, v: Val, w: str, env: Env, k: Cont) -> str:
        if v.htype is HType.SEG:
            return self._bind_seg(target, v, w, env, k)
        if v.htype is HType.WAIT:
            return k.nxt(w, {**env, **self._bind_wait(target, v)})
        if v.htype in (HType.PROC, HType.READY):
            return k.nxt(w, {**env, **self._bind_lead(target, v)})
        if not any(self._modeled_field(e) for e in target.elts):
            # Unpacking an unmodeled value: locals go havoc, unmodeled fields are dropped.
            names = {e.id: HAVOC for e in target.elts if isinstance(e, ast.Name)}
            return k.nxt(w, {**env, **names})
        raise self.fail(target, "unsupported assignment target")

    def _bind_into(self, target: ast.Attribute | ast.Subscript, w: str, env: Env, k: Cont) -> str:
        """``obj.x = v`` / ``obj[i] = v``: no modeled state changes."""
        if isinstance(target, ast.Subscript) and self._seg_view(target, w, env) is not None:
            self._assert_pure(target.slice, env)
            return k.nxt(w, env)  # a write into the mapping: its bytes are not modeled
        if any(self._modeled_field(n) for n in ast.walk(target)):
            raise self.fail(target, "indirect store into a modeled field")
        return k.nxt(w, env)

    def _bind_seg(self, target: ast.Tuple, v: Val, w: str, env: Env, k: Cont) -> str:
        """``shm_id, addr = _alloc_segment(...)``: both name the same segment."""
        if not target.elts:
            return k.nxt(w, env)
        head, rest = target.elts[0], ast.Tuple(elts=target.elts[1:], ctx=ast.Store())
        return self._bind(
            head, v, w, env, _replace(k, nxt=lambda w2, e2: self._bind_seg(rest, v, w2, e2, k))
        )

    def _bind_wait(self, target: ast.Tuple, v: Val) -> Env:
        """``waited, status = os.waitpid(...)``."""
        names = target.elts
        if len(names) != 2 or not all(isinstance(n, ast.Name) for n in names):
            raise self.fail(target, "unpack os.waitpid into two names")
        return {
            names[0].id: Val(v.pair, VKind.HANDLE, HType.PID),
            names[1].id: Val(v.tla, VKind.STR),
        }

    def _bind_lead(self, target: ast.Tuple, v: Val) -> Env:
        """``job, item = self._live``: the proc a tuple stands for is its first element."""
        names = target.elts
        if not all(isinstance(n, ast.Name) for n in names):
            raise self.fail(target, "unpack a proc tuple into names")
        return {names[0].id: v} | {n.id: HAVOC for n in names[1:]}

    def _store(self, node: ast.AST, fld: str, v: Val, w: str, then: WorldK) -> str:
        kind = self.spec.state[fld]
        name = self._fields[fld]
        if kind is tla.Kind.HANDLER:
            return self._let(f"[{w} EXCEPT !.s.{name} = {self._handler_val(v)}]", then)
        if kind is tla.Kind.BOOL and v.kind is VKind.BOOL:
            return self._let(f"[{w} EXCEPT !.s.{name} = {v.tla}]", then)
        if kind is tla.Kind.INT:
            n = self._as_int(v)
            if n is not None:
                return self._let(f"[{w} EXCEPT !.s.{name} = {n}]", then)
            if v.kind is VKind.HAVOC:
                self._note_havoc(node)
                i = self.fresh("n")
                return f"\\E {i} \\in 0..IntMax :\n" + self._let(
                    f"[{w} EXCEPT !.s.{name} = {i}]", then
                )
            raise self.fail(node, f"cannot store {v.kind.value} into int field")
        # A str (e.g. a tuple literal) carries no truth the field means: unknown.
        if kind is tla.Kind.BOOL and v.kind in (VKind.HAVOC, VKind.STR):
            self._note_havoc(node)
            b = self.fresh("b")
            return f"\\E {b} \\in BOOLEAN :\n" + self._let(f"[{w} EXCEPT !.s.{name} = {b}]", then)
        if kind in _HANDLE_KINDS and (v.kind is VKind.NONE or v.tla == '"-1"'):
            # None, or the -1 "no segment/fd" sentinel
            return self._let(f"[{w} EXCEPT !.s.{name} = {_NONE_HANDLE}]", then)
        if kind in _HANDLE_KINDS and v.kind is VKind.HANDLE:
            return self._let(f"[{w} EXCEPT !.s.{name} = {v.tla}]", then)
        raise self.fail(node, f"cannot store {v.kind.value} into {kind.value} field")

    @staticmethod
    def _handler_val(v: Val) -> str:
        """A HANDLER value: a disposition/handler string, "None", or "other" if unknown."""
        if v.kind is VKind.STR:
            return v.tla or '"other"'
        return _NONE_STR if v.kind is VKind.NONE else '"other"'

    def _s_return(self, node: ast.Return, w: str, env: Env, k: Cont) -> str:
        value = node.value
        if value is None:
            return k.ret(w, NONE_VAL, env)
        if isinstance(value, ast.Tuple):
            for extra in value.elts[1:]:
                self._assert_pure(extra, env)
            value = value.elts[0]

            # The first element stands in for the tuple, which is never None.
            def ret(w2: str, v: Val) -> str:
                return k.ret(w2, _replace(v, isnone="FALSE") if v.kind is VKind.HAVOC else v, env)

            return self.expr(value, w, env, ret, self._raise_to(k, env))
        return self.expr(value, w, env, lambda w2, v: k.ret(w2, v, env), self._raise_to(k, env))

    def _s_raise(self, node: ast.Raise, w: str, env: Env, k: Cont) -> str:
        exc = node.exc
        if exc is None:
            cur = env.get(_EXC)
            if cur is None or cur.tla is None:
                raise self.fail(node, "bare raise outside an except handler")
            return k.exc(w, cur.tla, env)
        name = exc.func if isinstance(exc, ast.Call) else exc
        text = ast.unparse(name).rsplit(".", 1)[-1] if name is not None else ""
        if text not in _PARENT:
            raise self.fail(node, "raise of an exception class the model does not know")
        return k.exc(w, f'"{text}"', env)

    def _s_if(self, node: ast.If, w: str, env: Env, k: Cont) -> str:
        if self._inert_if(node, env):
            # Both branches reach the same modeled state: one path instead of two.
            assigned = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Store)}  # fmt: skip
            return k.nxt(w, {**env, **dict.fromkeys(assigned, HAVOC)})

        join = _Join(self, k.nxt)
        inner = _replace(k, nxt=join.stub)
        then = _Join(self, lambda w2, e2: self.stmts(node.body, w2, e2, inner))
        other = _Join(self, lambda w2, e2: self.stmts(node.orelse, w2, e2, inner))
        text = self.cond(
            node.test, w, env, lambda w2: then.stub(w2, env), lambda w2: other.stub(w2, env), k
        )
        return join.wrap(then.wrap(other.wrap(text)))

    def _s_with(self, node: ast.With, w: str, env: Env, k: Cont) -> str:
        if len(node.items) != 1:
            raise self.fail(node, "only single-item `with` is supported")
        item = node.items[0].context_expr
        text = ast.unparse(item)
        if self._passthrough(text):
            return self._with_body(node, w, env, k)

        func = ast.unparse(item.func) if isinstance(item, ast.Call) else ""
        if func not in _SUPPRESS_CTX or node.items[0].optional_vars:
            raise self.fail(
                node, "`with` supports contextlib.suppress and ignore=/ExitStack contexts"
            )
        caught = _handlers_match([ast.unparse(a).rsplit(".", 1)[-1] for a in item.args])
        join = _Join(self, k.nxt)

        def on_exc(w2: str, e: str, e2: Env) -> str:
            return (
                f"IF {e} \\in {_tla_set(caught)} THEN {join.stub(w2, e2)} ELSE {k.exc(w2, e, e2)}"
            )

        body = self._with_pending(
            lambda: self.stmts(
                node.body, w, env, _replace(k, nxt=join.stub, exc=self._share_exc(on_exc))
            )
        )
        return join.wrap(body)

    def _passthrough(self, text: str) -> bool:
        """A context whose enter/exit has no modeled effect: a lock, an ExitStack."""
        prefixes = (*self.spec.ignore, *_PASSTHROUGH_CTX)
        return any(text.startswith(p) for p in prefixes)

    def _with_body(self, node: ast.With, w: str, env: Env, k: Cont) -> str:
        var = node.items[0].optional_vars
        if var is not None and not isinstance(var, ast.Name):
            raise self.fail(node, "unsupported `with ... as` target")
        if var is not None:
            env = {**env, var.id: HAVOC}
        return self.stmts(node.body, w, env, k)

    def _s_for(self, node: ast.For, w: str, env: Env, k: Cont) -> str:
        """A loop with no modeled effect is skipped; anything else is rejected.

        Sound for the state the model tracks: the body may only call pure or
        ignored functions and never writes a modeled field or returns.
        """
        if node.orelse:
            raise self.fail(node, "for/else is unsupported")
        bound = {
            n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        loop_env = {**env, **dict.fromkeys(bound, HAVOC)}
        for sub in ast.walk(node):
            self._check_inert(node, sub, loop_env)
        return k.nxt(w, loop_env)

    def _s_while(self, node: ast.While, w: str, env: Env, k: Cont) -> str:
        """Unroll _LOOP_UNROLL iterations. Past the bound, a condition over unmodeled
        values only (a clock deadline) is taken as expired; a modeled one that still
        holds raises the uncatchable "LoopBound"."""
        if node.orelse:
            raise self.fail(node, "while/else is unsupported")
        timed = self._is_havoc(node.test, env)
        forever = isinstance(node.test, ast.Constant) and node.test.value is True
        done = _Join(self, k.nxt)
        steps: list[_Join] = []

        def iterate(i: int, w2: str, e2: Env) -> str:
            if i == _LOOP_UNROLL:
                if forever:
                    # `while True`: paths needing more iterations are not explored.
                    # A guard over an action, not a bare FALSE, so it stays an action.
                    return f"(FALSE /\\ {done.stub(w2, e2)})"
                if timed:
                    return done.stub(w2, e2)
                # Only a path that still meets the condition needs a 4th iteration.
                return self.cond(
                    node.test, w2, e2,
                    lambda w3: k.exc(w3, '"LoopBound"', e2), lambda w3: done.stub(w3, e2), k,
                )  # fmt: skip
            again = steps[i]  # entry of iteration i + 1
            inner = _replace(k, nxt=again.stub, cnt=again.stub, brk=done.stub)
            body = _Join(self, lambda w3, e3: self.stmts(node.body, w3, e3, inner))
            text = self.cond(
                node.test, w2, e2, lambda w3: body.stub(w3, e2), lambda w3: done.stub(w3, e2), k
            )
            return body.wrap(text)

        for i in range(1, _LOOP_UNROLL + 1):
            steps.append(_Join(self, lambda w2, e2, i=i: iterate(i, w2, e2)))
        text = iterate(0, w, env)
        for j in steps:
            text = j.wrap(text)
        return done.wrap(text)

    def _inert_if(self, node: ast.If, env: Env) -> bool:
        """A havoc `if` whose branches leave modeled state as they found it.

        Inert: no early exit, no loop or nested scope, no modeled write, only pure
        (or, without signals, ignored) calls, and every local it assigns is havoc
        either way, which is what the join would merge it to.
        Example: `if len(self._times) > n: self._times.pop(0)`.
        """
        if not self._is_havoc(node.test, env):
            return False

        stored = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                  and isinstance(n.ctx, ast.Store)}  # fmt: skip
        env2 = {**env, **dict.fromkeys(stored, HAVOC)}
        try:
            return all(self._inert_node(sub, env2) for sub in ast.walk(node))
        except ExtractError:
            return False  # the regular path reports it with its location

    _NOT_INERT = (
        ast.Return, ast.Raise, ast.Break, ast.Continue, ast.Yield, ast.While, ast.For,
        ast.With, ast.Try, ast.FunctionDef, ast.Lambda, ast.Delete, ast.Global, ast.Nonlocal,
    )  # fmt: skip
    _INERT_CALLS = (CallKind.PURE, CallKind.IGNORE)

    def _inert_node(self, sub: ast.AST, env: Env) -> bool:
        if isinstance(sub, self._NOT_INERT):
            return False
        if isinstance(sub, ast.Assign | ast.AugAssign | ast.AnnAssign):
            return self._inert_assign(sub, env)
        if not isinstance(sub, ast.Call):
            return True

        kind = self.classify(sub, env)
        # With signals an ignored call is a yield point (Fire): not inert.
        allowed = (CallKind.PURE,) if self.signals else self._INERT_CALLS
        return kind in allowed

    def _inert_assign(self, sub: ast.Assign | ast.AugAssign | ast.AnnAssign, env: Env) -> bool:
        targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
        if any(self._modeled_field(n) for t in targets for n in ast.walk(t)):
            return False
        if sub.value is None:
            return True

        return self._is_havoc(sub.value, env) and self._havoc_source(sub.value, env)

    def _havoc_source(self, value: ast.expr, env: Env) -> bool:
        """The value derives from a havoc input, never a modeled constant.

        Sources: a havoc local, an unmodeled `self.<field>`, an ignored call.
        Rejected: `ok = False`, `sig = signal.SIGPROF`, `m = Mode.THREAD`, and
        `a or b` / `a if c else b`, which may evaluate to a constant.
        """
        funcs = {id(n.func) for n in ast.walk(value) if isinstance(n, ast.Call)}
        found = False
        for n in ast.walk(value):
            if isinstance(n, ast.BoolOp | ast.IfExp):
                return False
            if isinstance(n, ast.Attribute) and id(n) not in funcs:
                if not (isinstance(n.value, ast.Name) and n.value.id == "self"):
                    return False
                found = True
            elif self._source_leaf(n, env):
                found = True
        return found

    def _source_leaf(self, n: ast.AST, env: Env) -> bool:
        if isinstance(n, ast.Name):
            return n.id in env
        return isinstance(n, ast.Call) and self.classify(n, env) is CallKind.IGNORE

    def _is_havoc(self, test: ast.expr, env: Env) -> bool:
        """True when *test* reads no modeled field or modeled local."""
        for n in ast.walk(test):
            if self._modeled_field(n):
                return False
            if isinstance(n, ast.Name) and env.get(n.id, HAVOC).kind is not VKind.HAVOC:
                return False
        return True

    def _s_delete(self, node: ast.Delete, w: str, env: Env, k: Cont) -> str:
        if any(self._modeled_field(n) for t in node.targets for n in ast.walk(t)):
            raise self.fail(node, "del of a modeled field")
        return k.nxt(w, env)

    def _s_break(self, node: ast.Break, w: str, env: Env, k: Cont) -> str:
        if k.brk is None:
            raise self.fail(node, "break outside a while loop")
        return k.brk(w, env)

    def _s_continue(self, node: ast.Continue, w: str, env: Env, k: Cont) -> str:
        if k.cnt is None:
            raise self.fail(node, "continue outside a while loop")
        return k.cnt(w, env)

    def _s_funcdef(self, node: ast.FunctionDef, w: str, env: Env, k: Cont) -> str:
        """A nested def is a candidate signal handler: bind its name to a handler id."""
        if node.decorator_list:
            raise self.fail(node, "decorated nested function is unsupported")
        # Compiled once, not per def site: a captured modeled local would read as havoc.
        own = self._locals_of(node) | {a.arg for a in node.args.args}
        for sub in ast.walk(node):
            if not (isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)):
                continue
            captured = env.get(sub.id) if sub.id not in own else None
            if captured is not None and captured.kind is not VKind.HAVOC:
                raise self.fail(node, f"handler captures modeled local {sub.id!r} (use a field)")
        key = f"{self._stack[-1]}.{node.name}"
        self.handlers[key] = node
        return k.nxt(w, {**env, node.name: Val(f'"h:{key}"', VKind.STR, HType.HANDLER)})

    def _check_inert(self, loop: ast.For, sub: ast.AST, env: Env) -> None:
        if isinstance(sub, ast.Return | ast.Raise | ast.Yield):
            raise self.fail(loop, "loop that leaves the method is unsupported")
        targets = sub.targets if isinstance(sub, ast.Assign) else []
        targets = [sub.target] if isinstance(sub, ast.AugAssign | ast.AnnAssign) else targets
        if any(self._modeled_field(t) for t in targets):
            raise self.fail(loop, "loop writes a modeled field")
        if not isinstance(sub, ast.Call) or ast.unparse(sub.func) in _SUPPRESS_CTX:
            return
        if self.classify(sub, env) not in (CallKind.PURE, CallKind.IGNORE, CallKind.OPAQUE):
            raise self.fail(loop, "loop calls modeled I/O (bounded unrolling is not implemented)")

    def _share_exc(self, fn: ExcK) -> ExcK:
        """Exception continuation emitted once; raise sites call the stub."""
        holder = _Join(self, lambda w2, e2, ev: fn(w2, ev.tla or '"?"', e2), ("e",))
        self._pending_wraps.append(holder)
        return lambda w2, e, e2: holder.stub(w2, e2, Val(e, VKind.STR))

    def _s_try(self, node: ast.Try, w: str, env: Env, k: Cont) -> str:
        outer = self._finally_cont(node, env, k) if node.finalbody else (k, [])
        kf, wraps = outer

        def build() -> str:
            body_k = self._handler_cont(node, kf)
            if node.orelse:
                body_k = _replace(body_k, nxt=lambda w2, e2: self.stmts(node.orelse, w2, e2, kf))
            return self.stmts(node.body, w, env, body_k)

        text = self._with_pending(build)
        for j in wraps:
            text = j.wrap(text)
        return text

    def _with_pending(self, build: Callable[[], str]) -> str:
        """Run *build*, then wrap its text in the joins it registered."""
        saved, self._pending_wraps = self._pending_wraps, []
        try:
            text = build()
            for j in reversed(self._pending_wraps):
                text = j.wrap(text)
        finally:
            self._pending_wraps = saved
        return text

    def _handler_cont(self, node: ast.Try, kf: Cont) -> Cont:
        if not node.handlers:
            return kf
        arms = []
        for h in node.handlers:
            names = self._handler_names(h)
            arms.append((h, _handlers_match(names)))

        def dispatch(w2: str, e: str, e2: Env) -> str:
            return self._dispatch(arms, w2, e, e2, kf)

        return _replace(kf, exc=self._share_exc(dispatch))

    def _handler_names(self, h: ast.ExceptHandler) -> list[str]:
        if h.type is None:
            return ["BaseException"]
        elts = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        names = [ast.unparse(t).rsplit(".", 1)[-1] for t in elts]
        unknown = [n for n in names if n not in _PARENT]
        if unknown:
            raise self.fail(h, f"except of unmodeled class {unknown}")
        return names

    def _dispatch(self, arms, w: str, e: str, env: Env, kf: Cont) -> str:
        if not arms:
            return kf.exc(w, e, env)
        (h, caught), rest = arms[0], arms[1:]
        henv = {**env, _EXC: Val(e, VKind.STR)}
        if h.name:
            henv[h.name] = HAVOC
        here = self._with_pending(lambda: self.stmts(h.body, w, henv, kf))
        return f"IF {e} \\in {_tla_set(caught)} THEN\n{here}\nELSE {self._dispatch(rest, w, e, env, kf)}"

    def _finally_cont(self, node: ast.Try, env: Env, k: Cont) -> tuple[Cont, list[_Join]]:
        fin = node.finalbody

        def after(w2: str, e2: Env, then: NextK) -> str:
            return self._with_pending(lambda: self.stmts(fin, w2, e2, _replace(k, nxt=then)))

        nxt = _Join(self, lambda w2, e2: after(w2, e2, k.nxt))
        ret = _Join(self, lambda w2, e2, v: after(w2, e2, lambda w3, e3: k.ret(w3, v, e3)), ("v",))

        def on_exc(w2: str, e2: Env, ev: Val) -> str:
            e = ev.tla or '"?"'
            again = after(w2, e2, lambda w3, e3: k.exc(w3, e, e3))
            return (
                f"IF {e} \\in {{{', '.join(_UNCATCHABLE)}}} THEN {k.exc(w2, e, e2)} ELSE\n{again}"
            )

        exc = _Join(self, on_exc, ("e",))
        kf = Cont(
            nxt.stub,
            # The finally runs with the locals of the return, not of the try's entry.
            lambda w2, v, e2: ret.stub(w2, e2, v),
            lambda w2, e, e2: exc.stub(w2, e2, Val(e, VKind.STR)),
            # break/continue through a finally run it first.
            (lambda w2, e2: after(w2, e2, k.brk)) if k.brk else None,
            (lambda w2, e2: after(w2, e2, k.cnt)) if k.cnt else None,
        )
        return kf, [exc, ret, nxt]

    # ── conditions ─────────────────────────────────────────────────

    def cond(self, node: ast.expr, w: str, env: Env, t: WorldK, f: WorldK, k: Cont) -> str:
        if isinstance(node, ast.BoolOp):
            return self._cond_boolop(node, node.values, w, env, t, f, k)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.cond(node.operand, w, env, f, t, k)

        def branch(w2: str, v: Val) -> str:
            truth = self.truth(v)
            if truth is None:
                self._note_havoc(node)
                return f"(\n{t(w2)}\n) \\/ (\n{f(w2)}\n)"
            return f"IF {truth} THEN\n{t(w2)}\nELSE\n{f(w2)}"

        return self.expr(node, w, env, branch, self._raise_to(k, env))

    def _cond_boolop(self, node, values, w, env, t, f, k) -> str:
        head, rest = values[0], values[1:]
        if not rest:
            return self.cond(head, w, env, t, f, k)
        tail = lambda w2: self._cond_boolop(node, rest, w2, env, t, f, k)  # noqa: E731
        if isinstance(node.op, ast.And):
            return self.cond(head, w, env, tail, f, k)
        return self.cond(head, w, env, t, tail, k)

    @staticmethod
    def truth(v: Val) -> str | None:
        if v.kind is VKind.BOOL:
            return v.tla
        if v.kind is VKind.HANDLE:
            return f"({v.tla} # {_NONE_HANDLE})"
        if v.kind is VKind.STR:
            return f"Truthy({v.tla})"
        if v.kind is VKind.NONE:
            return "FALSE"
        if v.kind is VKind.INT:
            return f"({v.tla} # 0)"
        return None

    # ── expressions ────────────────────────────────────────────────

    def expr(self, node: ast.expr, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        if isinstance(node, ast.Constant):
            return kv(w, self._const(node.value))
        if isinstance(node, ast.Name):
            return kv(w, self._name(node, env))
        if isinstance(node, ast.Attribute):
            return self._attr(node, w, env, kv, kx)
        if isinstance(node, ast.Call):
            return self.call(node, w, env, kv, kx)
        if isinstance(node, ast.Compare):
            return self._compare(node, w, env, kv, kx)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.expr(node.operand, w, env, lambda w2, v: kv(w2, self._not(v)), kx)
        if self._negative_int(node):
            return kv(w, self._const(-node.operand.value))
        if isinstance(node, ast.IfExp):
            return self._ifexp(node, w, env, kv, kx)
        self._assert_pure(node, env)
        view = self._seg_view(node, w, env)
        if view is not None:
            return kv(w, view)
        if isinstance(node, ast.Tuple) and node.elts:
            return self._tuple(node, w, env, kv, kx)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub):
            return self._arith(node, w, env, kv, kx)
        return kv(w, Val(None, VKind.HAVOC, tags=self._tags(node, env)))

    @staticmethod
    def _as_int(v: Val) -> str | None:
        """TLA integer text for an INT value or an integer constant (carried as a STR), else None."""
        if v.kind is VKind.INT:
            return v.tla
        if v.kind is VKind.STR and v.tla and re.fullmatch(r'"-?\d+"', v.tla):
            n = v.tla.strip('"')
            return f"({n})" if n.startswith("-") else n
        return None

    def _arith(self, node: ast.BinOp, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        """``a + b`` / ``a - b`` over INT values and integer constants (exact: no wrap)."""
        sym = "+" if isinstance(node.op, ast.Add) else "-"

        def right(w2: str, a: Val) -> str:
            def done(w3: str, b: Val) -> str:
                x, y = self._as_int(a), self._as_int(b)
                if x is None or y is None:
                    return kv(w3, HAVOC)
                return kv(w3, Val(f"({x} {sym} {y})", VKind.INT))

            return self.expr(node.right, w2, env, done, kx)

        return self.expr(node.left, w, env, right, kx)

    def _tuple(self, node: ast.Tuple, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        """A tuple is never None. Led by a proc it stands for that proc, like Op.WRAP:
        ``self._live = (job, item)``."""
        tagged = Val('"tuple"', VKind.STR, tags=self._tags(node, env))

        def lead(w2: str, v: Val) -> str:
            return kv(w2, v if v.htype is HType.PROC else tagged)

        return self.expr(node.elts[0], w, env, lead, kx)

    @staticmethod
    def _negative_int(node: ast.expr) -> bool:
        """``-2`` parses as USub(Constant 2)."""
        is_neg = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
        return (
            is_neg
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
        )

    def _ifexp(self, node: ast.IfExp, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        """``a if c else b``: both arms modeled, joined once (was havoc: a proc picked
        this way lost every later effect)."""
        join = _Join(self, lambda w2, _e, v: kv(w2, v), ("v",), names=[])

        def arm(sub: ast.expr) -> WorldK:
            return lambda w2: self.expr(sub, w2, env, lambda w3, v: join.stub(w3, {}, v), kx)

        def branch(w2: str, v: Val) -> str:
            truth = self.truth(v)
            if truth is None:
                self._note_havoc(node)
                return f"(\n{arm(node.body)(w2)}\n) \\/ (\n{arm(node.orelse)(w2)}\n)"
            return f"IF {truth} THEN\n{arm(node.body)(w2)}\nELSE\n{arm(node.orelse)(w2)}"

        # Wrapped here: every stub is inside, and kv may use LET names bound around it.
        return join.wrap(self.expr(node.test, w, env, branch, kx))

    def _const(self, value: object) -> Val:
        if value is None:
            return NONE_VAL
        if isinstance(value, bool):
            return Val("TRUE" if value else "FALSE", VKind.BOOL)
        if isinstance(value, int):
            return Val(f'"{value}"', VKind.STR)
        if isinstance(value, str) and _SHORT_STR.fullmatch(value):
            return Val(f'"{value}"', VKind.STR, tags=_first_word(value))
        if isinstance(value, str | bytes):
            return Val(None, VKind.HAVOC, tags=_first_word(value))
        return HAVOC

    def _name(self, node: ast.Name, env: Env) -> Val:
        if node.id in env:
            return env[node.id]
        if node.id == "self":
            raise self.fail(node, "bare self escapes the model")
        return HAVOC  # module constant

    def _not(self, v: Val) -> Val:
        truth = self.truth(v)
        return Val(f"~{truth}", VKind.BOOL) if truth is not None else HAVOC

    def _attr(self, node: ast.Attribute, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        fld = self._modeled_field(node)
        if fld is not None:
            return kv(w, self._field_val(fld, w))
        const = self._signal_const(node) or self._enum_const(node)
        if const is not None:
            return kv(w, const)
        is_self = isinstance(node.value, ast.Name) and node.value.id == "self"
        if is_self and node.attr in self._methods:
            # A bound method used as a value: a signal handler.
            self.handlers[node.attr] = self._methods[node.attr]
            return kv(w, Val(f'"h:{node.attr}"', VKind.STR, HType.HANDLER))
        if node.attr == "closed":
            # f.closed on a modeled file.
            def closed(w2: str, b: Val) -> str:
                if b.htype is not HType.FILE:
                    return kv(w2, HAVOC)
                return kv(w2, Val(f'({w2}.files[{b.tla}] = "closed")', VKind.BOOL))

            return self.expr(node.value, w, env, closed, kx)
        if node.attr == "pid":
            # proc.pid names the proc (and, after setsid, its group).
            def pid(w2: str, b: Val) -> str:
                return kv(w2, b if b.htype is HType.PROC else HAVOC)

            return self.expr(node.value, w, env, pid, kx)
        self._assert_pure(node.value, env)
        return kv(w, HAVOC)

    @staticmethod
    def _signal_const(node: ast.AST) -> Val | None:
        """``signal.SIGTERM`` -> "SIGTERM"; ITIMER_* -> its signal; SIG_DFL/SIG_IGN."""
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            return None
        if node.value.id != "signal":
            return None
        name = _ITIMER_SIG.get(node.attr) or _SIG_CONST.get(node.attr)
        if name is None and node.attr.startswith("SIG"):
            name = node.attr
        return Val(f'"{name}"', VKind.STR) if name else None

    def _enum_const(self, node: ast.AST) -> Val | None:
        """``OracleMode.THREAD`` (a module-level Enum) -> "OracleMode.THREAD"."""
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            return None
        owner = self._globals.get(node.value.id)
        if not (
            isinstance(owner, type) and issubclass(owner, Enum) and node.attr in owner.__members__
        ):
            return None
        return Val(f'"{owner.__name__}.{node.attr}"', VKind.STR)

    def arg_val(self, value: object) -> Val:
        """A pinned __init__ argument (tla.machine init_args) as a compile-time value."""
        if isinstance(value, Enum):
            return Val(f'"{type(value).__name__}.{value.name}"', VKind.STR)
        if isinstance(value, bool | str) or value is None:
            return self._const(value)
        raise ExtractError(f"init_args value {value!r}: use an enum member, bool, str or None")

    def _field_val(self, fld: str, w: str) -> Val:
        kind = self.spec.state[fld]
        ref = f"{w}.s.{self._fields[fld]}"
        if kind is tla.Kind.BOOL:
            return Val(ref, VKind.BOOL)
        if kind is tla.Kind.INT:
            return Val(ref, VKind.INT)
        if kind is tla.Kind.HANDLER:
            # Reading an unassigned attribute raises AttributeError in Python.
            return Val(ref, VKind.STR, HType.HANDLER)
        if kind is tla.Kind.PROCSET:
            return Val(ref, VKind.HAVOC, HType.SET)
        if kind in (tla.Kind.LOCK, tla.Kind.COND, tla.Kind.EVENT):
            # Named in w.lock / w.waiters / w.s; the object itself is truthy.
            return Val(f'"{fld}"', VKind.STR, _FIELD_HTYPE[kind])
        return Val(ref, VKind.HANDLE, _FIELD_HTYPE[kind])

    def _compare(self, node: ast.Compare, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        if len(node.ops) != 1:
            self._assert_pure(node, env)
            return kv(w, HAVOC)
        op = node.ops[0]
        consts = self._const_set(node.comparators[0])
        if isinstance(op, ast.In | ast.NotIn) and consts is not None:
            # x in (signal.SIGSTOP, signal.SIGTRAP)
            sym = "\\in" if isinstance(op, ast.In) else "\\notin"

            def member(w2: str, a: Val) -> str:
                ok = a.kind is VKind.STR
                return kv(
                    w2, Val(f"({a.tla} {sym} {{{', '.join(consts)}}})", VKind.BOOL) if ok else HAVOC
                )

            return self.expr(node.left, w, env, member, kx)

        def right(w2: str, a: Val) -> str:
            return self.expr(
                node.comparators[0], w2, env, lambda w3, b: kv(w3, self._cmp(op, a, b)), kx
            )

        return self.expr(node.left, w, env, right, kx)

    def _const_set(self, node: ast.AST) -> list[str] | None:
        """TLA strings for a tuple/list/set literal of constants (or a module-level
        tuple of signal numbers), else None."""
        if isinstance(node, ast.Name):
            value = self._globals.get(node.id)
            ok = isinstance(value, tuple | list | set | frozenset) and value
            if ok and all(isinstance(x, int) and x in signal.valid_signals() for x in value):
                return sorted(f'"{signal.Signals(x).name}"' for x in value)
            return None
        if not isinstance(node, ast.Tuple | ast.List | ast.Set):
            return None
        out = []
        for e in node.elts:
            v = self._signal_const(e) or (
                self._const(e.value) if isinstance(e, ast.Constant) else None
            )
            if v is None or v.kind is not VKind.STR:
                return None
            out.append(v.tla)
        return out

    def _cmp(self, op: ast.cmpop, a: Val, b: Val) -> Val:
        if isinstance(op, ast.Is | ast.IsNot) and b.kind is VKind.NONE:
            res = self._is_none(a)
            if res is None:
                return HAVOC
            return Val(res if isinstance(op, ast.Is) else f"~{res}", VKind.BOOL)
        if a.kind is VKind.INT or b.kind is VKind.INT:
            x, y = self._as_int(a), self._as_int(b)
            sym = _INT_CMP.get(type(op))
            if x is None or y is None or sym is None:
                return HAVOC
            return Val(f"({x} {sym} {y})", VKind.BOOL)
        # `seg_id >= 0` / `fd < 0`: the -1 "not open" sentinel is stored as the None handle.
        closed = b.tla == '"0"' or (b.tla == '"-1"' and isinstance(op, ast.Lt))
        sentinel = isinstance(op, ast.GtE | ast.Lt) and a.kind is VKind.HANDLE and closed
        if sentinel:
            sym = "#" if isinstance(op, ast.GtE) else "="
            return Val(f"({a.tla} {sym} {_NONE_HANDLE})", VKind.BOOL)
        a, b = self._zero_handle(a, b)
        same = a.kind is b.kind and a.kind in (VKind.STR, VKind.BOOL, VKind.HANDLE)
        if isinstance(op, ast.Eq | ast.NotEq | ast.Is | ast.IsNot) and same:
            sym = "=" if isinstance(op, ast.Eq | ast.Is) else "#"
            return Val(f"({a.tla} {sym} {b.tla})", VKind.BOOL)
        return HAVOC

    @staticmethod
    def _zero_handle(a: Val, b: Val) -> tuple[Val, Val]:
        """``pid == 0`` / ``fd == -1``: the int literal against a handle is the None handle."""
        zero = Val(_NONE_HANDLE, VKind.HANDLE)
        closed = ('"0"', '"-1"')
        if a.kind is VKind.HANDLE and b.tla in closed:
            return a, zero
        if b.kind is VKind.HANDLE and a.tla in closed:
            return zero, b
        return a, b

    @staticmethod
    def _is_none(a: Val) -> str | None:
        table = {
            VKind.HANDLE: f"({a.tla} = {_NONE_HANDLE})",
            VKind.STR: f"({a.tla} = {_NONE_STR})",
            VKind.NONE: "TRUE",
            VKind.BOOL: a.isnone or "FALSE",
        }
        return table.get(a.kind, a.isnone)

    def _tags(self, node: ast.AST, env: Env) -> frozenset[str]:
        """Literal request words a payload expression carries."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes):
            return _first_word(node.value)
        if (
            isinstance(node, ast.JoinedStr)
            and node.values
            and isinstance(node.values[0], ast.Constant)
        ):
            return _first_word(node.values[0].value)
        if isinstance(node, ast.BinOp):
            return self._tags(node.left, env) | self._tags(node.right, env)
        if isinstance(node, ast.Name):
            return env.get(node.id, HAVOC).tags
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return self._tags(node.func.value, env)
        return frozenset()

    # ── calls ──────────────────────────────────────────────────────

    def _chain(self, func: ast.expr) -> tuple[ast.expr, list[str]]:
        """``self._proc.stdin.write`` -> (Name self, ["_proc", "stdin", "write"])."""
        attrs = []
        while isinstance(func, ast.Attribute):
            attrs.append(func.attr)
            func = func.value
        return func, attrs[::-1]

    def classify(self, node: ast.Call, env: Env) -> CallKind:
        text = ast.unparse(node.func)
        if any(text.startswith(p) for p in self.spec.ignore):
            return CallKind.IGNORE
        if text in self.spec.model:
            return CallKind.MODEL
        if text in self._STDLIB:
            return CallKind.STDLIB
        if text in _WSTATUS:
            return CallKind.WSTATUS
        if text == _FINALIZE:
            return CallKind.FINALIZER
        root, attrs = self._chain(node.func)
        if isinstance(root, ast.Name) and root.id == "self":
            return self._classify_self(node, attrs)
        if isinstance(root, ast.Name):
            return self._classify_name(node, root, attrs, env)
        return CallKind.PURE  # method on a literal or a computed value

    def _classify_self(self, node: ast.Call, attrs: list[str]) -> CallKind:
        if len(attrs) == 1 and attrs[0] in self._methods:
            fn = getattr(self.cls, attrs[0])
            return CallKind.OPAQUE if hasattr(fn, tla.OPAQUE_ATTR) else CallKind.INLINE
        if attrs == [attrs[0]] and attrs[0] in self._finalizers:
            return CallKind.FINALIZER
        if attrs[0] in self._fields and self.spec.state[attrs[0]] in _FIELD_HTYPE:
            return CallKind.TYPED
        raise self.fail(node, "call on an unmodeled field (model it or add it to ignore=)")

    def _classify_name(
        self, node: ast.Call, root: ast.Name, attrs: list[str], env: Env
    ) -> CallKind:
        local = env.get(root.id)
        if local is not None and local.kind is VKind.HAVOC and ".".join(attrs) in _PROC_PATHS:
            # e.g. `p = self._proc or None; p.kill()`: the effect would vanish silently.
            raise self.fail(node, f"{ast.unparse(node.func)}() on an untracked value")
        if local is not None:
            return CallKind.TYPED if local.kind is VKind.HANDLE and attrs else CallKind.PURE
        if not attrs and self._module_func(root.id) is not None:
            return CallKind.FUNC
        if root.id in self._globals and root.id not in vars(builtins):
            raise self.fail(node, "unmodeled call (add it to model= or ignore=)")
        return CallKind.PURE

    def _assert_pure(self, node: ast.AST, env: Env) -> None:
        for sub in ast.walk(node):
            pure = (CallKind.PURE, CallKind.IGNORE, CallKind.OPAQUE, CallKind.WSTATUS)
            if isinstance(sub, ast.Call) and self.classify(sub, env) not in pure:
                raise self.fail(sub, "effectful call nested in an expression")

    def call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx: RaiseK) -> str:
        query = self._self_attr_query(node, w)
        if query is not None:
            return kv(w, query)
        kind = self.classify(node, env)
        if kind is CallKind.IGNORE:
            # An ignored call (often the long-running target call) is a yield point.
            return self._yield(w, lambda wy: kv(wy, HAVOC), kx)
        if kind is CallKind.PURE:
            self._assert_pure(node, env)
            return kv(w, Val(None, VKind.HAVOC, tags=self._tags(node, env)))
        handler = {
            CallKind.INLINE: self._inline,
            CallKind.FUNC: self._inline,
            CallKind.OPAQUE: self._opaque,
            CallKind.MODEL: self._model_call,
            CallKind.TYPED: self._typed_call,
            CallKind.STDLIB: self._stdlib_call,
            CallKind.WSTATUS: self._wstatus_call,
            CallKind.FINALIZER: self._finalizer,
        }[kind]
        return handler(node, w, env, kv, kx)

    def _self_attr_query(self, node: ast.Call, w: str) -> Val | None:
        """``hasattr(self, "f")`` / ``getattr(self, "f", d)`` on a HANDLER field."""
        if not (isinstance(node.func, ast.Name) and node.func.id in ("hasattr", "getattr")):
            return None
        args = node.args
        if len(args) < 2 or not (isinstance(args[0], ast.Name) and args[0].id == "self"):
            return None
        name = args[1].value if isinstance(args[1], ast.Constant) else None
        if self.spec.state.get(name) is not tla.Kind.HANDLER:
            return None
        ref = f"{w}.s.{self._fields[name]}"
        if node.func.id == "hasattr":
            return Val(f'({ref} # "unset")', VKind.BOOL)
        dflt = args[2] if len(args) > 2 else None
        fallback = (
            self._handler_val(self._const(dflt.value))
            if isinstance(dflt, ast.Constant)
            else '"other"'
        )
        return Val(f'(IF {ref} = "unset" THEN {fallback} ELSE {ref})', VKind.STR, HType.HANDLER)

    # ── process control and signals (stdlib, fixed semantics) ──────

    _STDLIB = (
        "os.fork",
        "os.waitpid",
        "os.kill",
        "signal.signal",
        "signal.getsignal",
        "signal.setitimer",
        "os.open",
        "os.memfd_create",
        "os.read",
        "os.pwrite",
        "os.ftruncate",
        "os.close",
        "select.select",
        "wait_readable",
    )

    def _stdlib_call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        text = ast.unparse(node.func)
        if text == "select.select":
            return self._c_select(node, w, env, kv, kx)
        if text == "wait_readable":
            return self._c_wait_readable(node, w, env, kv, kx)
        build = {
            "os.fork": self._c_fork,
            "os.waitpid": self._c_waitpid,
            "os.kill": self._c_kill,
            "signal.signal": self._c_sigset,
            "signal.getsignal": self._c_sigget,
            "signal.setitimer": self._c_setitimer,
            "os.open": self._c_fdopen,
            "os.memfd_create": self._c_fdopen,  # an anonymous fd, like os.open's
            # Both only *use* the fd: FdRead's outcomes (bytes, EOF, EBADF) cover
            # a pwrite's/truncate's (count, OSError) for the state we model.
            "os.read": self._c_fdread,
            "os.pwrite": self._c_fdread,
            "os.ftruncate": self._c_fdread,
            "os.close": self._c_fdclose,
        }[text]

        def then(w2: str, vals: list[Val]) -> str:
            return build(node, vals, w2, kv, kx)

        return self._args(
            [a.value if isinstance(a, ast.Starred) else a for a in node.args], w, env, then, kx
        )

    def _c_fork(self, node, vals, w, kv, kx) -> str:
        return self._apply("Fork", w, [], VKind.HANDLE, HType.PID, kv, kx)

    def _c_waitpid(self, node, vals, w, kv, kx) -> str:
        pid = self._handle_arg(node, vals[0])
        flags = ast.unparse(node.args[1]) if len(node.args) > 1 else ""
        nohang = "TRUE" if "WNOHANG" in flags else "FALSE"
        untraced = "TRUE" if "WUNTRACED" in flags else "FALSE"

        def pair(v: Val) -> Val:
            return Val(
                v.tla, VKind.STR, HType.WAIT, pair=f'(IF {v.tla} = "none" THEN 0 ELSE {pid})'
            )

        return self._apply(
            "WaitPid", w, [pid, nohang, untraced], VKind.STR, None, kv, kx, wrap=pair
        )

    def _c_kill(self, node, vals, w, kv, kx) -> str:
        sig = vals[1].tla if vals[1].kind is VKind.STR else '"SIGOTHER"'
        return self._apply(
            "KillSig", w, [self._handle_arg(node, vals[0]), sig], VKind.STR, None, kv, kx
        )

    def _sig_arg(self, node: ast.Call, v: Val) -> str:
        if v.kind is not VKind.STR:
            raise self.fail(node, "signal number must be a signal.SIG*/ITIMER_* constant")
        return v.tla

    def _c_sigset(self, node, vals, w, kv, kx) -> str:
        args = [self._sig_arg(node, vals[0]), self._handler_val(vals[1])]
        return self._apply("SigSet", w, args, VKind.STR, HType.HANDLER, kv, kx)

    def _c_sigget(self, node, vals, w, kv, kx) -> str:
        return self._apply(
            "SigGet", w, [self._sig_arg(node, vals[0])], VKind.STR, HType.HANDLER, kv, kx
        )

    def _c_setitimer(self, node, vals, w, kv, kx) -> str:
        """``setitimer(which, 0)`` disarms. It returns the previous armed state (BOOL), so
        ``setitimer(which, *saved)`` restores exactly when *saved* is a modeled BOOL."""
        sig = self._sig_arg(node, vals[0])
        if any(isinstance(a, ast.Starred) for a in node.args):
            saved = vals[1]
            per = self.fresh("per")
            arm = saved.tla if saved.kind is VKind.BOOL else self.fresh("arm")
            body = self._apply("SetItimer", w, [sig, arm, per], VKind.BOOL, None, kv, kx)
            free = [per] if saved.kind is VKind.BOOL else [arm, per]
            return f"\\E {', '.join(free)} \\in BOOLEAN :\n{body}"
        arm = "FALSE" if vals[1].tla == '"0"' else "TRUE"
        per = "TRUE" if len(vals) > 2 and vals[2].tla != '"0"' else "FALSE"
        return self._apply("SetItimer", w, [sig, arm, per], VKind.BOOL, None, kv, kx)

    def _fd_arg(self, node: ast.Call, v: Val) -> str:
        """A raw fd argument: an FD field, an os.open result, or None / -1."""
        if v.kind is VKind.NONE or v.tla == '"-1"':
            return _NONE_HANDLE
        if v.htype is not HType.RAW_FD:
            raise self.fail(node, "needs a raw fd (an FD field or an os.open result)")
        return v.tla

    def _c_fdopen(self, node, vals, w, kv, kx) -> str:
        return self._apply("FdOpen", w, [], VKind.HANDLE, HType.RAW_FD, kv, kx)

    def _c_fdread(self, node, vals, w, kv, kx) -> str:
        return self._apply("FdRead", w, [self._fd_arg(node, vals[0])], VKind.STR, None, kv, kx)

    def _c_fdclose(self, node, vals, w, kv, kx) -> str:
        return self._apply("FdClose", w, [self._fd_arg(node, vals[0])], VKind.STR, None, kv, kx)

    def _c_select(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        """``select.select([fds], [], [], timeout)``: the read list only."""
        rlist = node.args[0] if node.args else None
        empty = all(isinstance(a, ast.List) and not a.elts for a in node.args[1:3])
        if not isinstance(rlist, ast.List) or not empty:
            raise self.fail(node, "select.select models a literal read list only")
        for extra in node.args[3:]:
            self._assert_pure(extra, env)

        def then(w2: str, vals: list[Val]) -> str:
            fds = "{" + ", ".join(self._fd_arg(node, v) for v in vals) + "}"
            return self._apply("Select", w2, [fds], VKind.STR, HType.READY, kv, kx)

        return self._args(list(rlist.elts), w, env, then, kx)

    def _c_wait_readable(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        """``wait_readable(fd, ms)`` (adapters/fd_wait.py): select() on one fd, a bool."""
        for extra in node.args[1:]:
            self._assert_pure(extra, env)

        def then(w2: str, vals: list[Val]) -> str:
            fds = "{" + self._fd_arg(node, vals[0]) + "}"
            return self._apply("Select", w2, [fds], VKind.STR, None, kv, kx)

        return self._args(node.args[:1], w, env, then, kx)

    def _wstatus_call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        """os.WIFEXITED(status) and friends: pure over the status tag."""
        pred = _WSTATUS[ast.unparse(node.func)]

        def then(w2: str, vals: list[Val]) -> str:
            v = vals[0] if vals else HAVOC
            return kv(w2, pred(v.tla) if v.kind is VKind.STR else HAVOC)

        return self._args(list(node.args), w, env, then, kx)

    def _yield(self, w: str, op: WorldK, kx) -> str:
        """A point where a pending timer signal may run its handler first (see Fire)."""
        if not self.signals or self._in_handler:
            return op(w)
        ky, wy, wx, ex = self.fresh("Ky"), self.fresh("wy"), self.fresh("wx"), self.fresh("ex")
        return f"LET {ky}({wy}) ==\n{op(wy)}\nIN Fire({w}, {ky}, LAMBDA {wx}, {ex}: {kx(wx, ex)})"

    def _args(
        self, nodes: list[ast.expr], w: str, env: Env, then: Callable[[str, list[Val]], str], kx
    ) -> str:
        """Evaluate *nodes* left to right, then call *then* with their values."""

        def step(i: int, w2: str, acc: list[Val]) -> str:
            if i == len(nodes):
                return then(w2, acc)
            return self.expr(nodes[i], w2, env, lambda w3, v: step(i + 1, w3, acc + [v]), kx)

        return step(0, w, [])

    def _apply(
        self,
        op: str,
        w: str,
        args: list[str],
        kind: VKind,
        htype: HType | None,
        kv: ValK,
        kx,
        wrap: Callable[[Val], Val] | None = None,
    ) -> str:
        """``Op(w, args, Ok, Raise)``; every modeled call is also a signal yield point."""
        w2, v2, w3, e3 = self.fresh("w"), self.fresh("v"), self.fresh("w"), self.fresh("e")
        val = Val(v2, kind, htype)
        ok = kv(w2, wrap(val) if wrap else val)
        err = kx(w3, e3)

        def at(wy: str) -> str:
            lead = ", ".join([wy, *args])
            return f"{op}({lead},\n LAMBDA {w2}, {v2}:\n{ok},\n LAMBDA {w3}, {e3}: {err})"

        return self._yield(w, at, kx)

    def _handle_arg(self, node: ast.AST, v: Val) -> str:
        if v.kind is VKind.HANDLE:
            return v.tla or _NONE_HANDLE
        if v.kind is VKind.NONE:
            return _NONE_HANDLE
        raise self.fail(node, "argument must be a modeled handle")

    def _model_call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        op = self.spec.model[ast.unparse(node.func)]
        if op is tla.Op.WRAP:
            return self._args(
                list(node.args), w, env, lambda w2, vals: kv(w2, self._wrapped(node, vals)), kx
            )
        if op is tla.Op.PTRACE:
            return self._ptrace(node, w, env, kv, kx)
        if op is tla.Op.SHM_VIEW:
            return self._args(
                list(node.args), w, env, lambda w2, vals: kv(w2, self._view_of(node, vals)), kx
            )
        kind, htype = _MODEL_RESULT[op]
        n_args = _MODEL_ARGS[op]
        recv = [node.func.value] if op in _RECEIVER_OPS else []

        def then(w2: str, vals: list[Val]) -> str:
            handles = [self._handle_arg(node, v) for v in vals[:n_args]]
            return self._apply(op.value, w2, handles, kind, htype, kv, kx)

        nodes = recv + list(node.args) + [kw.value for kw in node.keywords]
        return self._args(nodes, w, env, then, kx)

    _RESUME = ("PTRACE_CONT", "PTRACE_DETACH")

    def _ptrace(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        """``libc.ptrace(req, pid, addr, data)``: only a resume changes the proc."""
        if len(node.args) < 2:
            raise self.fail(node, "ptrace needs (request, pid, ...)")
        resume = ast.unparse(node.args[0]).rsplit(".", 1)[-1] in self._RESUME
        op = "PtraceCont" if resume else "Ptrace"

        def then(w2: str, vals: list[Val]) -> str:
            h = self._handle_arg(node, vals[1])
            return self._apply(op, w2, [h], VKind.STR, None, kv, kx)

        return self._args(list(node.args), w, env, then, kx)

    def _wrapped(self, node: ast.Call, vals: list[Val]) -> Val:
        """Op.WRAP: the record stands for the first proc among its arguments."""
        procs = [v for v in vals if v.htype is HType.PROC]
        if not procs:
            raise self.fail(node, "Op.WRAP needs a proc argument")
        return procs[0]

    def _view_of(self, node: ast.Call, vals: list[Val]) -> Val:
        """Op.SHM_VIEW: a view over memory names the segment it maps (its first argument)."""
        segs = [v for v in vals if v.htype is HType.SEG]
        if not segs:
            raise self.fail(node, "Op.SHM_VIEW needs a segment argument")
        return segs[0]

    def _finalizer(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        """``weakref.finalize(self, fn, *args)``: the finalizer holds the segment its
        arguments name (id and address are one handle). ``self.F()``: finalize's alive
        flag; the first call clears F, then runs fn with the segment, later ones are no-ops.
        Its GC/exit run happens after the object is dropped: outside the model."""
        if ast.unparse(node.func) == _FINALIZE:
            if not any(c is node for c in self._finalizers.values()):
                raise self.fail(node, "weakref.finalize must be stored in a SEGMENT field")

            def held(w2: str, vals: list[Val]) -> str:
                if not vals or any(v.htype is not HType.SEG for v in vals):
                    raise self.fail(node, "every weakref.finalize argument must be a segment")
                return kv(w2, vals[0])

            return self._args(node.args[2:], w, env, held, kx)

        fld = self._chain(node.func)[1][0]
        reg = self._finalizers[fld]
        fn = self._module_func(ast.unparse(reg.args[1])) if len(reg.args) > 1 else None
        if fn is None:
            raise self.fail(reg, "weakref.finalize callback must be a function of this module")
        ref = f"{w}.s.{self._fields[fld]}"
        seg = Val(ref, VKind.HANDLE, HType.SEG)
        params = {a.arg: seg for a in fn.args.args[1:]}
        run = self._let(
            f"[{w} EXCEPT !.s.{self._fields[fld]} = {_NONE_HANDLE}]",
            lambda w2: self.body(fn, w2, params, kv, lambda w3, e, _e: kx(w3, e)),
        )
        return f"IF {ref} # {_NONE_HANDLE} THEN\n{run}\nELSE {kv(w, NONE_VAL)}"

    def _seg_view(self, node: ast.expr, w: str, env: Env) -> Val | None:
        """A subscript of a segment view, or its address plus an offset, maps the same
        segment: ``seg["fired"][0]``, ``addr + 16``. None when *node* is not one."""
        add = isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
        base = node.value if isinstance(node, ast.Subscript) else node.left if add else None
        if base is None:
            return None
        fld = self._modeled_field(base)
        if fld is not None:
            v = self._field_val(fld, w)
        elif isinstance(base, ast.Name):
            v = env.get(base.id)
        else:
            v = self._seg_view(base, w, env)
        return v if v is not None and v.htype is HType.SEG else None

    def _hold(self, node: ast.Call, r: Val, w: str, env: Env, kv: ValK, kx) -> str:
        """``self.<procset>.append(proc)``: the object now owns (and will reap) proc."""
        if ast.unparse(node.func).rsplit(".", 1)[-1] != "append" or len(node.args) != 1:
            raise self.fail(node, "a PROCSET field supports only .append(proc)")

        def then(w2: str, vals: list[Val]) -> str:
            h = self._handle_arg(node, vals[0])
            field = r.tla.split(".s.", 1)[1]
            return self._let(
                f"[{w2} EXCEPT !.s.{field} = @ \\cup {{{h}}}]", lambda w3: kv(w3, NONE_VAL)
            )

        return self._args(list(node.args), w, env, then, kx)

    # deque / Condition methods -> Syscalls thread ops (lock owner is the step's thread t).
    _SYNC_OPS = {
        (HType.QUEUE, "append"): "QPush",
        (HType.QUEUE, "popleft"): "QPop",
        (HType.COND, "notify"): "CNotify",
        (HType.COND, "notify_all"): "CNotifyAll",
    }
    cond_lock: dict[str, str] = {}  # COND field -> its LOCK field (set by the thread model)

    def _sync_op(self, node: ast.Call, r: Val, path: str, w: str, env: Env, kv: ValK, kx) -> str:
        op = self._SYNC_OPS.get((r.htype, path))
        if op is None:
            raise self.fail(node, f"no thread model for {r.htype.value} .{path}()")
        if r.htype is HType.QUEUE:
            field = r.tla.split(".s.", 1)[1]
            args = [f'"{field}"']
        else:
            cond = r.tla.strip('"')
            args = [r.tla, f'"{self.cond_lock.get(cond, cond)}"', "t"]

        def then(w2: str, _vals: list[Val]) -> str:
            return self._apply(op, w2, args, VKind.STR, None, kv, kx)

        return self._args(list(node.args), w, env, then, kx)

    _EVENT_SET = {"set": "TRUE", "clear": "FALSE"}

    def _event_op(self, node: ast.Call, r: Val, path: str, w: str, kv: ValK) -> str:
        """``Event.set()`` / ``clear()`` write its flag; ``is_set()`` reads it."""
        name = self._fields[r.tla.strip('"')]
        if path == "is_set":
            return kv(w, Val(f"{w}.s.{name}", VKind.BOOL))
        flag = self._EVENT_SET.get(path)
        if flag is None:
            raise self.fail(node, f"no model for Event.{path}() (set / clear / is_set)")
        return self._let(f"[{w} EXCEPT !.s.{name} = {flag}]", lambda w2: kv(w2, NONE_VAL))

    def _typed_call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        root, attrs = self._chain(node.func)
        recv = (
            ast.Attribute(value=root, attr=attrs[0], ctx=ast.Load()) if root.id == "self" else root
        )
        path = ".".join(attrs[1:] if root.id == "self" else attrs)

        def with_recv(w2: str, r: Val) -> str:
            if r.htype is HType.SET:
                return self._hold(node, r, w2, env, kv, kx)
            if r.htype in (HType.QUEUE, HType.COND):
                return self._sync_op(node, r, path, w2, env, kv, kx)
            if r.htype is HType.EVENT:
                return self._event_op(node, r, path, w2, kv)
            entry = _TYPED_OPS.get((r.htype, path))
            if entry is None:
                raise self.fail(node, f"no Syscalls.tla model for {r.htype} .{path}()")
            op, kind, htype = entry
            op = self._variant(op, node)

            def then(w3: str, vals: list[Val]) -> str:
                extra = [str(self._replies_in(vals))] if op == "Write" else []
                return self._apply(op, w3, [self._handle_arg(node, r), *extra], kind, htype, kv, kx)

            return self._args(
                list(node.args) + [kw.value for kw in node.keywords], w2, env, then, kx
            )

        return self.expr(recv, w, env, with_recv, kx)

    @staticmethod
    def _variant(op: str, node: ast.Call) -> str:
        if op == "Wait" and (node.args or any(kw.arg == "timeout" for kw in node.keywords)):
            return "WaitT"
        if op == "ReadLineT" and node.args and ast.unparse(node.args[0]) == _NO_DEADLINE:
            return "ReadLineBlock"
        return op

    def _replies_in(self, vals: list[Val]) -> int:
        tags = frozenset().union(*(v.tags for v in vals)) if vals else frozenset()
        return int(bool(tags & set(self.spec.replies)))

    def _opaque(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        name = self._chain(node.func)[1][0]
        fn = self._methods[name]
        if any(
            self._modeled_field(t)
            for n in ast.walk(fn)
            if isinstance(n, ast.Assign)
            for t in n.targets
        ):
            raise self.fail(node, f"@tla.opaque {name} writes a modeled field")
        values = getattr(self.cls, name).__tla_opaque__
        # False is the empty string: Syscalls.Truthy reads any other string as true,
        # so "False" took the true branch and an opaque(True, False) never explored False.
        choices = "{" + ", ".join(f'"{"" if x is False else x}"' for x in values) + "}"
        v = self.fresh("v")

        def then(w2: str, _vals: list[Val]) -> str:
            return f"\\E {v} \\in {choices} :\n{kv(w2, Val(v, VKind.STR))}"

        return self._args(list(node.args), w, env, then, kx)

    def _module_func(self, name: str) -> ast.FunctionDef | None:
        """AST of a plain function defined in the machine's module (cached).

        A synthetic leading parameter stands in for ``self`` so binding and
        frames treat it like a method; line numbers are shifted so errors
        point at the real source line."""
        if name in self._funcs:
            return self._funcs[name]
        obj = self._globals.get(name)
        ok = inspect.isfunction(obj) and obj.__module__ == self.cls.__module__
        fn = None
        if ok:
            lines, line0 = inspect.getsourcelines(obj)
            fn = ast.parse(textwrap.dedent("".join(lines))).body[0]
            ast.increment_lineno(fn, line0 - self._line0)
            fn.args.args.insert(0, ast.arg("self"))
        self._funcs[name] = fn
        return fn

    def _inline(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        root, attrs = self._chain(node.func)
        name = attrs[0] if attrs else root.id
        if self._stack.count(name) >= _MAX_INLINE:
            return kx(w, '"Overflow"')
        fn = self._methods[name] if attrs else self._module_func(name)

        def then(w2: str, vals: list[Val]) -> str:
            callee_env = self._bind_params(fn, node, vals)
            return self.body(fn, w2, callee_env, kv, lambda w3, e, _e: kx(w3, e))

        return self._args(list(node.args) + [kw.value for kw in node.keywords], w, env, then, kx)

    def _bind_params(self, fn: ast.FunctionDef, node: ast.Call, vals: list[Val]) -> Env:
        params = [a.arg for a in fn.args.args[1:]]
        n_pos = len(node.args)
        env = dict(zip(params, vals[:n_pos], strict=False))
        for kw, v in zip(node.keywords, vals[n_pos:], strict=False):
            env[kw.arg or ""] = v
        defaults = fn.args.defaults
        for p, d in zip(params[len(params) - len(defaults) :], defaults, strict=False):
            env.setdefault(p, self._const(d.value) if isinstance(d, ast.Constant) else HAVOC)
        return {p: env.get(p, HAVOC) for p in params} | {
            a.arg: env.get(a.arg, HAVOC) for a in fn.args.kwonlyargs
        }

    def body(self, fn: ast.FunctionDef, w: str, env: Env, kv: ValK, kexc: ExcK) -> str:
        """Compile *fn*'s body in a fresh frame; returns go to *kv*."""
        self._stack.append(fn.name)
        self._frames.append(self._locals_of(fn))
        saved, self._pending_wraps = self._pending_wraps, []
        try:
            ret = _Join(self, lambda w2, _e, v: kv(w2, v), ("v",), names=[])
            k = Cont(
                lambda w2, _e: ret.stub(w2, {}, NONE_VAL),
                lambda w2, v, _e: ret.stub(w2, {}, v),
                kexc,
            )
            text = self.stmts(fn.body, w, env, k)
            for j in reversed(self._pending_wraps):
                text = j.wrap(text)
        finally:
            self._pending_wraps = saved
            self._frames.pop()
            self._stack.pop()
        # The caller's continuation compiles in the caller's frame: its joins keep its
        # locals, and back-to-back calls do not count as nesting.
        return ret.wrap(text)

    # ── invariants (pure) ──────────────────────────────────────────

    def pure(self, src: str) -> str:
        """Translate an invariant/guard expression over ``self`` fields."""
        node = ast.parse(src, mode="eval").body
        return self._pure(node)

    def _pure(self, node: ast.expr) -> str:
        if isinstance(node, ast.BoolOp):
            sym = " /\\ " if isinstance(node.op, ast.And) else " \\/ "
            return "(" + sym.join(self._pure(v) for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"~{self._pure(node.operand)}"
        val = self._pure_val(node)
        truth = self.truth(val)
        if truth is None:
            raise ExtractError(f"invariant/guard uses unmodeled state: {ast.unparse(node)}")
        return truth

    def _pure_val(self, node: ast.expr) -> Val:
        if isinstance(node, ast.Constant):
            return self._const(node.value)
        fld = self._modeled_field(node)
        if fld is not None:
            return self._field_val(fld, "w")
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self._cmp(
                node.ops[0], self._pure_val(node.left), self._pure_val(node.comparators[0])
            )
        poll = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "poll"
        )
        if poll:
            recv = self._pure_val(node.func.value)
            if recv.htype is HType.PROC:
                return Val(f"PollValue(w, {recv.tla})", VKind.STR)
        raise ExtractError(f"invariant/guard uses unmodeled state: {ast.unparse(node)}")


# ── module assembly ────────────────────────────────────────────────


class Emitter:
    """Assemble the TLA+ module from compiled entries."""

    def __init__(self, comp: Compiler):
        self.comp = comp
        self.spec = comp.spec
        self.cls = comp.cls

    def _entries(self) -> list[tuple[str, tla.EntrySpec]]:
        out = []
        for name in self.comp._methods:
            es = getattr(getattr(self.cls, name, None), tla.ENTRY_ATTR, None)
            if es is not None:
                out.append((name, es))
        return out

    _DEFAULT = {
        tla.Kind.BOOL: "FALSE",
        tla.Kind.PROCSET: "{}",
        tla.Kind.HANDLER: '"unset"',
        tla.Kind.EVENT: "FALSE",
    }  # others: 0

    def _initial(self) -> str:
        fields = ", ".join(f"{n} |-> {self._start_value(f)}" for f, n in self.comp._fields.items())
        state = f"[{fields or 'none |-> 0'}]"  # TLA+ has no empty record
        return (
            f"W0 == [s |-> {state},\n"
            '        procs |-> [p \\in 1..MaxProcs |-> "free"], pend |-> [p \\in 1..MaxProcs |-> 0],\n'
            "        stale |-> [p \\in 1..MaxProcs |-> FALSE],\n"
            '        files |-> [f \\in 1..MaxProcs |-> "free"], nfile |-> 0,\n'
            '        segs |-> [g \\in 1..MaxProcs |-> "free"], nseg |-> 0,\n'
            '        fds |-> [f \\in 1..MaxProcs |-> "free"], nfd |-> 0, fdreuse |-> FALSE,\n'
            '        closed |-> {}, nproc |-> 0, ret |-> "", calls |-> 0, last |-> "",\n'
            '        hung |-> FALSE, overflow |-> FALSE, uncaught |-> "", desync |-> FALSE,\n'
            '        disp |-> [s \\in SigNames |-> "default"], timer |-> [s \\in SigNames |-> FALSE],\n'
            "        periodic |-> [s \\in SigNames |-> FALSE],\n"
            '        killed |-> FALSE, stalekill |-> FALSE, loopbound |-> FALSE, setup |-> ""]'
        )

    def _start_value(self, fld: str) -> str:
        """A field's value in W0: Init.ASSUMED's declared value, else the kind default."""
        kind = self.spec.state[fld]
        if fld not in self.spec.assume:
            return self._DEFAULT.get(kind, _NONE_HANDLE)
        value = self.spec.assume[fld]
        if kind is tla.Kind.BOOL and isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if kind is tla.Kind.INT and isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if kind is tla.Kind.HANDLER and isinstance(value, str):
            return f'"{value}"'
        if value is None:
            return _NONE_STR if kind is tla.Kind.HANDLER else _NONE_HANDLE
        raise ExtractError(f"assume[{fld!r}]={value!r} does not fit a {kind.value} field")

    @staticmethod
    def _render(v: Val) -> str:
        if v.kind is VKind.STR:
            return v.tla or '"?"'
        if v.kind in (VKind.BOOL, VKind.HANDLE, VKind.INT):
            return f"ToString({v.tla})"
        return _NONE_STR if v.kind is VKind.NONE else '"?"'

    def _done(self, name: str) -> ValK:
        def done(w: str, v: Val) -> str:
            return (
                f'w\' = [{w} EXCEPT !.ret = {self._render(v)}, !.calls = @ + 1, !.last = "{name}"]'
            )

        return done

    def _crash(self, name: str, es: tla.EntrySpec) -> ExcK:
        # Uncatchable pseudo-exceptions and the ones the caller handles are not NoUncaught.
        quiet = ", ".join(
            [*_UNCATCHABLE, *(f'"{c}"' for c in sorted(_handlers_match(list(es.raises))))]
        )

        # A QUEUE past MaxQueue raises "Bound": prune the path, like Spawn past MaxProcs.
        queued = tla.Kind.QUEUE in self.spec.state.values()
        prune = 'IF {e} = "Bound" THEN FALSE ELSE\n' if queued else ""

        def crash(w: str, e: str, _env: Env) -> str:
            return (
                prune.format(e=e)
                + f'w\' = [{w} EXCEPT !.ret = {e}, !.calls = @ + 1, !.last = "{name}",\n'
                f'   !.hung = @ \\/ {e} = "Hang", !.overflow = @ \\/ {e} = "Overflow",\n'
                f'   !.killed = @ \\/ {e} = "Killed", !.loopbound = @ \\/ {e} = "LoopBound",\n'
                f"   !.uncaught = IF {e} \\in {{{quiet}}} THEN @ ELSE {e}]"
            )

        return crash

    def _setup(self, setup: str | None, w0: str = "W0") -> str:
        """Init: __init__ then the SETUP entry. A raise or a falsy return is kept as
        a failed setup (w.setup), which the caller drops: SetupCleanup checks it
        left nothing running or open."""
        init_fn = self.comp._methods.get("__init__")
        if self.spec.init is tla.Init.ASSUMED:
            init_fn = None  # the post-__init__ state is declared (assume=)

        def failed(w: str, e: str, _env: Env | None = None) -> str:
            flags = (
                f'!.hung = {e} = "Hang", !.killed = {e} = "Killed", !.loopbound = {e} = "LoopBound"'
            )
            return f"w = [{w} EXCEPT !.setup = {e}, {flags}]"

        def keep(w: str, v: Val) -> str:
            truth = self.comp.truth(v)
            if truth is None:
                return f"w = {w}"
            return f"IF {truth} THEN w = {w} ELSE {failed(w, chr(34) + 'False' + chr(34))}"

        def run_start(w: str, _v: Val) -> str:
            if setup is None:
                return f"w = {w}"
            fn = self.comp._methods[setup]
            return self.comp.body(fn, w, self._havoc_params(fn), keep, failed)

        if init_fn is None:
            return run_start(w0, NONE_VAL)
        params = self._havoc_params(init_fn)
        params.update(
            {k: self.comp.arg_val(v) for k, v in self.spec.init_args.items() if k in params}
        )
        return self.comp.body(init_fn, w0, params, run_start, failed)

    def _init(self, setup: str | None) -> str:
        """With signals, every initial disposition is explored (Syscalls Dispositions)."""
        if not self.comp.signals:
            return self._setup(setup)
        body = self._setup(setup, "W00")
        return f"\\E d0 \\in [SigNames -> Dispositions] :\n  LET W00 == [W0 EXCEPT !.disp = d0] IN\n{body}"

    def _handler_ops(self) -> list[str]:
        """One operator per signal handler: its body with K (resume) / X (raise)."""
        out, done = [], set()
        comp = self.comp
        comp._in_handler = True
        try:
            while set(comp.handlers) - done:
                key = sorted(set(comp.handlers) - done)[0]
                done.add(key)
                fn = comp.handlers[key]
                body = comp.body(
                    fn,
                    "wh",
                    self._havoc_params(fn),
                    lambda w2, _v: f"Kh({w2})",
                    lambda w2, e, _env: f"Xh({w2}, {e})",
                )
                out.append(f"{self._hname(key)}(wh, Kh(_), Xh(_, _)) ==\n{body}\n")
        finally:
            comp._in_handler = False
        return out

    @staticmethod
    def _hname(key: str) -> str:
        return "H_" + re.sub(r"\W", "_", key).strip("_")

    def _fire(self) -> str:
        """A pending timer signal runs at a yield point: its handler, the default
        action (the uncatchable "Killed"), or nothing (ignored / foreign handler)."""
        arms = [
            f'[] wf1.disp[sf] = "h:{k}" -> {self._hname(k)}(wf1, Kf, Xf)'
            for k in sorted(self.comp.handlers)
        ]
        cases = "\n            ".join(
            ['CASE wf1.disp[sf] = "default" -> Xf(wf1, "Killed")', *arms, "[] OTHER -> Kf(wf1)"]
        )
        return (
            "Fire(wf, Kf(_), Xf(_, _)) ==\n"
            "    \\/ Kf(wf)\n"
            "    \\/ \\E sf \\in SigNames :\n"
            "         /\\ wf.timer[sf]\n"
            "         /\\ LET wf1 == [wf EXCEPT !.timer[sf] = wf.periodic[sf]] IN\n"
            f"            {cases}\n"
        )

    @staticmethod
    def _havoc_params(fn: ast.FunctionDef) -> Env:
        return {a.arg: HAVOC for a in fn.args.args[1:] + fn.args.kwonlyargs}

    def _call(self, name: str, es: tla.EntrySpec, prefix: str = "Call") -> str:
        fn = self.comp._methods[name]
        guard = f" /\\ {self.comp.pure(es.requires)}" if es.requires else ""
        body = self.comp.body(
            fn, "w", self._havoc_params(fn), self._done(name), self._crash(name, es)
        )
        # Fair_<m>: the same step without the call budget, for WF only. A run that
        # spends the budget while it stays enabled is then not fair, so excluded.
        budget = "" if prefix == "Fair" else " /\\ w.calls < MaxCalls"
        live = f'~w.hung /\\ w.setup = ""{budget}'
        return f"{prefix}_{name} ==\n  {live}{guard} /\\ (\n{body}\n)\n"

    def _liveness(self, calls: dict[str, tla.EntrySpec]) -> list[str]:
        """The module's LIVENESS (name -> (p, q): p ~> q) and FAIR entries (WF)."""
        mod = sys.modules[self.cls.__module__]
        live: dict[str, tuple[str, str]] = getattr(mod, "LIVENESS", {})
        if not live:
            return []
        fair = getattr(mod, "FAIR", ())
        unknown = [n for n in fair if n not in calls]
        if unknown:
            raise ExtractError(f"{self.cls.__qualname__}: FAIR names no CALL entry {unknown}")
        wf = "".join(f" /\\ WF_w(Fair_{n})" for n in fair)
        return [
            *(self._call(n, calls[n], "Fair") for n in fair),
            f"Spec == Init /\\ [][Next]_w{wf}",
            *(
                f"{n} == ({self.comp.pure(p)}) ~> ({self.comp.pure(q)})"
                for n, (p, q) in live.items()
            ),
        ]

    def _held(self) -> str:
        """Proc ids the object can still reach: PROC/PID fields plus PROCSET members."""
        kinds = self.spec.state
        held_kinds = (tla.Kind.PROC, tla.Kind.PID)
        procs = [f"w.s.{n}" for f, n in self.comp._fields.items() if kinds[f] in held_kinds]
        sets = [f"w.s.{n}" for f, n in self.comp._fields.items() if kinds[f] is tla.Kind.PROCSET]
        return " \\cup ".join(["{" + ", ".join(procs) + "}", *sets])

    def _seg_fields(self) -> list[str]:
        kinds = self.spec.state
        return [n for f, n in self.comp._fields.items() if kinds[f] is tla.Kind.SEGMENT]

    def _segs(self) -> str:
        return "{" + ", ".join(f"w.s.{n}" for n in self._seg_fields()) + "}"

    def _invariants(self) -> list[str]:
        unreaped = _UNREAPED
        out = [
            # A running or zombie proc nobody holds is never reaped.
            f"NoOrphan == \\A p \\in 1..MaxProcs : w.procs[p] \\in {unreaped} => p \\in {self._held()}",
            "NoHang == ~w.hung",
            'NoUncaught == w.uncaught = ""',
            "RecursionBound == ~w.overflow",
            "NoDesync == ~w.desync",
            # A failed setup is dropped by its caller: it must leave nothing behind.
            'SetupCleanup == w.setup # "" => '
            f"(\\A p \\in 1..MaxProcs : w.procs[p] \\notin {unreaped}) /\\ "
            '(\\A f \\in 1..MaxProcs : w.files[f] # "open" /\\ w.fds[f] # "open")',
            # os.kill on a reaped pid may hit whatever process now has that number.
            "NoStaleKill == ~w.stalekill",
            # A read, select or close of a closed fd: its number may name another file now.
            "NoFdUseAfterClose == ~w.fdreuse",
            # A timer fired while its signal still had the default (fatal) action.
            "NoFatalSignal == ~w.killed",
            "LoopBound == ~w.loopbound",
            # A segment that exists or is mapped but no field names it is never freed.
            f"NoShmLeak == \\A g \\in 1..MaxProcs : w.segs[g] \\in {_SEG_LIVE} => g \\in {self._segs()}",
        ]
        ints = [self.comp._fields[f] for f, k in self.spec.state.items() if k is tla.Kind.INT]
        if ints:
            # A counter stored outside 0..IntMax: below 0 is an unsigned underflow in the C,
            # above IntMax means the bound is smaller than what the run can reach.
            lo = " /\\ ".join(f"w.s.{n} >= 0" for n in ints)
            hi = " /\\ ".join(f"w.s.{n} <= IntMax" for n in ints)
            out += [f"IntNoUnderflow == {lo}", f"IntBound == {hi}"]
        segs = self._seg_fields()
        if segs:
            # A held segment is mapped and not removed: a view into it is valid memory.
            held = " /\\ ".join(f'(w.s.{n} # NONE => w.segs[w.s.{n}] = "att")' for n in segs)
            out.append(f"NoDanglingSeg == ~w.hung => ({held})")
        # A hung call is blocked mid-method; NoHang reports it, field invariants skip it.
        out += [
            f"{n} == ~w.hung => {self.comp.pure(src)}" for n, src in self.spec.invariants.items()
        ]
        return out

    def emit(self) -> Model:
        if any(k in _THREAD_KINDS for k in self.spec.state.values()):
            if tla.Kind.INT in self.spec.state.values():
                raise ExtractError("int fields are not supported in thread models yet")
            import tla_threads  # noqa: PLC0415  (tools/ sibling; only thread models need it)

            return tla_threads.ThreadModel(self).emit()
        entries = self._entries()
        setups = [n for n, es in entries if es.phase is tla.Phase.SETUP]
        if len(setups) > 1:
            raise ExtractError(
                f"{self.cls.__qualname__}: at most one Phase.SETUP entry, got {setups}"
            )
        calls = [(n, es) for n, es in entries if es.phase is tla.Phase.CALL]
        name = self.cls.__name__
        init = self._init(setups[0] if setups else None)
        actions = [self._call(n, es) for n, es in calls]
        signal_ops = [*self._handler_ops(), self._fire()] if self.comp.signals else []
        invariants = self._invariants()
        temporal = self._liveness(dict(calls))
        nxt = " \\/ ".join([f"Call_{n}" for n, _ in calls] + ["Die"])
        havoc = "\n".join(f"\\*   {h}" for h in self.comp.havoc) or "\\*   none"
        text = "\n".join(
            [
                f"---- MODULE {name} ----",
                f"\\* Generated by tools/tla_extract.py from {self.cls.__module__}.{name}. Do not edit.",
                "\\* Conditions over unmodeled values, explored both ways:",
                havoc,
                "EXTENDS Naturals, TLC, Syscalls",
                "CONSTANT MaxCalls",
                "VARIABLE w",
                self._initial(),
                *signal_ops,
                f"Init == {init}",
                *actions,
                'Die == ~w.hung /\\ \\E w2 \\in Died(w) : w\' = [w2 EXCEPT !.last = "<loader died>"]',
                f"Next == {nxt}",
                *invariants,
                *temporal,
                "====",
            ]
        )
        inv_names = [i.split(" ==", 1)[0] for i in invariants]
        props = [t.split(" ==", 1)[0] for t in temporal if "~>" in t.split(" ==", 1)[1]]
        return Model(name, text, inv_names, list(self.comp.havoc), props)


def extract(cls: type) -> Model:
    """Compile *cls* into a TLA+ model.

    CPS recurses once per statement along every inlined call chain, so the
    default limit (1000) is exhausted by a few nested methods.
    """
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, _RECURSION_LIMIT))
    try:
        return Emitter(Compiler(cls)).emit()
    finally:
        sys.setrecursionlimit(limit)


# ── Python-AST front end: crash publish / hang dedup / trim retire ──
# Executes the real functions over an abstract filesystem, enumerates the finite
# state space, and emits an explicit-state TLA+ module. No hand-written model.

from fuzzer_tool.adapters import filesystem as _fs_mod  # noqa: E402
from fuzzer_tool.services import corpus_manager as _cm_mod  # noqa: E402

_MODULES = {"time", "os", "json", "np", "seed_zip", "signal", "shutil", "hashlib"}
_AST_CACHE = {}
_BUILTINS = {
    n: getattr(__builtins__, n, None) or __import__("builtins").__dict__[n]
    for n in (
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "bytearray",
        "list",
        "dict",
        "set",
        "tuple",
        "len",
        "sorted",
        "repr",
        "abs",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "frozenset",
    )
}


class _Path:
    __slots__ = ("full", "fs")

    def __init__(self, full: str, fs=None):
        self.full = full
        self.fs = fs

    @property
    def name(self) -> str:
        return self.full.rsplit("/", 1)[-1]

    @property
    def stem(self) -> str:
        n = self.name
        return n.rsplit(".", 1)[0] if "." in n else n

    @property
    def suffix(self) -> str:
        n = self.name
        return "." + n.rsplit(".", 1)[1] if "." in n else ""

    @property
    def parent(self) -> "_Path":
        head = self.full.rsplit("/", 1)[0] if "/" in self.full else ""
        return _Path(head, self.fs)

    def with_name(self, name: str) -> "_Path":
        head = self.full.rsplit("/", 1)[0] if "/" in self.full else ""
        return _Path(f"{head}/{name}" if head else name, self.fs)

    def with_suffix(self, suf: str) -> "_Path":
        return self.with_name(self.stem + suf)

    def __truediv__(self, other) -> "_Path":
        return _Path(f"{self.full}/{other}", self.fs)

    def __fspath__(self):
        return self.full

    def __repr__(self):
        return self.full

    def __eq__(self, o):
        return isinstance(o, _Path) and o.full == self.full

    def __hash__(self):
        return hash(self.full)

    def __lt__(self, o):
        return self.full < o.full

    def __le__(self, o):
        return self.full <= o.full

    # Filesystem effects delegate to the interpreter's abstract FS.
    def write_bytes(self, data):
        return self.fs._write(self, data)

    def chmod(self, mode):
        return self.fs._chmod(self, mode)

    def unlink(self, missing_ok=False):
        return self.fs._unlink(self, missing_ok)

    def exists(self):
        return self.fs._exists(self)

    def is_file(self):
        return self.full in self.fs.files

    def is_dir(self):
        return self.full in self.fs.dirs

    def glob(self, pat):
        return self.fs._glob(self, pat)

    def iterdir(self):
        return self.fs._glob(self, "*")

    def read_text(self):
        return self.fs._read_text(self)

    def read_bytes(self):
        return self.fs._read_text(self).encode()

    def mkdir(self, parents=False, exist_ok=False):
        self.fs.dirs.add(self.full)


class _Arr(list):
    @property
    def size(self):
        return len(self)

    def astype(self, _):
        return self


class _Shm:
    def __init__(self, trace):
        self.trace = tuple(trace)

    def edge_id_array(self):
        return _Arr(self.trace)


class _Store:
    pass


class _Verdict:
    def __init__(self, novel, h, sig, matched, repl):
        self.novel = novel
        self.input_hash = h
        self.signature = sig
        self.stack_hash = ""
        self.report = None
        self.matched_signature = matched
        self.blocked = False
        self.duplicate_input = False
        self.replaces = repl


class _Meta:
    def __init__(self):
        self.raw_stderr = ""
        self.cluster_id = ""
        self.stack_hash = ""
        self.timestamp = None
        self.fuzzer_pid = None
        self.target = None
        self.input_hexdump = ""
        self.input_text_repr = ""

    def build_cluster_id(self, sig):
        self.cluster_id = sig
        return sig

    def format_sidecar(self):
        return ""

    def to_dict(self):
        return {}

    def format_reproducer(self, data, target):
        return ""

    def build_hexdump(self, data):
        pass

    def build_text_repr(self, data):
        pass


class _Exc(Exception):
    pass


# Pure calls the real functions make, keyed by the name the AST sees. Each takes
# the live interpreter (for the few that read its state) and the evaluated args.
_CALLS = {
    "os.getpid": lambda it, a: 1,
    "len": lambda it, a: len(a[0]),
    "int": lambda it, a: int(a[0]),
    "str": lambda it, a: str(a[0]),
    "sorted": lambda it, a: sorted(a[0]),
    "reversed": lambda it, a: list(reversed(a[0])),
    "set": lambda it, a: set(a[0]) if a else set(),
    "frozenset": lambda it, a: frozenset(a[0]) if a else frozenset(),
    "bytearray": lambda it, a: bytearray(*a),
    "list": lambda it, a: list(a[0]),
    "dict": lambda it, a: dict(a[0]) if a else {},
    "tuple": lambda it, a: tuple(a[0]) if a else (),
    "any": lambda it, a: any(a[0]),
    "all": lambda it, a: all(a[0]),
    "sum": lambda it, a: sum(a[0]),
    "min": lambda it, a: min(a[0]),
    "max": lambda it, a: max(a[0]),
    "range": lambda it, a: list(range(*a)),
    "zip": lambda it, a: list(zip(*a, strict=False)),
    "enumerate": lambda it, a: list(enumerate(*a)),
    "getattr": lambda it, a: getattr(*a),
    "isinstance": lambda it, a: isinstance(*a),
    "json.dumps": lambda it, a: "{}",
    "json.loads": lambda it, a: {},
    # Modeled primitives: metadata formatting does not touch the abstract FS.
    "_fill_report": lambda it, a: None,
    "_crash_name_parts": lambda it, a: ("signal11", "sig"),
    "_bound_seen_hashes": lambda it, a: None,
    "signal_number": lambda it, a: 11,
    "time.time": lambda it, a: it.gen,
    "time.strftime": lambda it, a: "T",
    "time.gmtime": lambda it, a: None,
    "np.setdiff1d": lambda it, a: _Arr([x for x in a[0] if x not in set(a[1])]),
    "np.union1d": lambda it, a: _Arr(sorted(set(a[0]) | set(a[1]))),
    "hash_data": lambda it, a: it.hash_token,
    "seed_zip.lookup": lambda it, a: _Store(),
    "_has_seed": lambda it, a: a[2] in it.tree,
}


class Interp:
    def __init__(self, files, ro, gen, hash_token, trace):
        self.files = set(files)
        self.ro = set(ro)
        self.dirs = {"crashes"}
        self.ops = 0
        self.fail_at = -1
        self.in_rollback = False
        self.gen = gen
        self.hash_token = hash_token
        self.trace = trace
        self.tree = set()
        self.timeout_counts = {}
        self.dup_timeout = False
        self.novel = False
        self.ast_cache = {}

    def path(self, name):
        return _Path(name, self)

    # ── abstract Path ──
    def _tick(self):
        i = self.ops
        self.ops += 1
        return i == self.fail_at

    def _write(self, p: _Path, _content):
        if self._tick():
            raise OSError("disk full")
        self.files.add(p.full)

    def _chmod(self, p: _Path, mode):
        if mode == 0o444:
            self.ro.add(p.full)

    def _unlink(self, p: _Path, missing_ok=False):
        self.files.discard(p.full)
        self.ro.discard(p.full)

    def _replace(self, a: _Path, b: _Path):
        if not self.in_rollback and self._tick():
            raise OSError("rename failed")
        if a.full not in self.files:
            raise FileNotFoundError(a.full)
        self.files.discard(a.full)
        self.files.add(b.full)
        if a.full in self.ro:
            self.ro.discard(a.full)
            self.ro.add(b.full)

    def _glob(self, d: _Path, pat: str):
        import fnmatch

        return sorted(
            (
                self.path(f)
                for f in self.files
                if f.startswith(d.full + "/") and fnmatch.fnmatch(f.rsplit("/", 1)[-1], pat)
            ),
            key=lambda p: p.full,
        )

    def _exists(self, p: _Path):
        return p.full in self.files or p.full in self.dirs

    def _read_text(self, p: _Path):
        return "{}"

    # ── AST ──
    def fn_ast(self, fn):
        key = getattr(fn, "__qualname__", None) or fn
        if key not in _AST_CACHE:
            src = inspect.getsource(fn)
            _AST_CACHE[key] = ast.parse(textwrap.dedent(src)).body[0]
        return _AST_CACHE[key]

    def call_py(self, fn, *args, **kwargs):
        node = self.fn_ast(fn)
        # Defaults first (positional tail, then keyword-only), then the passed args.
        sig = node.args
        env = {
            p.arg: self.eval(d, {})
            for p, d in zip(
                sig.args[len(sig.args) - len(sig.defaults) :], sig.defaults, strict=True
            )
        }
        env.update(
            {
                p.arg: self.eval(d, {})
                for p, d in zip(sig.kwonlyargs, sig.kw_defaults, strict=True)
                if d
            }
        )
        env.update(zip((a.arg for a in node.args.args), args, strict=False))
        env.update(kwargs)
        ctrl = self.block(node.body, env)
        if ctrl[0] == "raise":
            raise ctrl[1]
        return ctrl[1]

    # control: ("fall",None) ("return",v) ("raise",exc) ("break",None) ("continue",None)
    def block(self, stmts, env):
        for st in stmts:
            try:
                ctrl = self.stmt(st, env)
            except BaseException as exc:  # an effect raised
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                ctrl = ("raise", exc)
            if ctrl[0] != "fall":
                return ctrl
        return ("fall", None)

    def stmt(self, st, env):
        m = getattr(self, "s_" + type(st).__name__, None)
        if m is None:
            raise _Exc(f"stmt {type(st).__name__} line {getattr(st, 'lineno', 0)}")
        return m(st, env)

    def s_Expr(self, st, env):
        self.eval(st.value, env)
        return ("fall", None)

    def s_Pass(self, st, env):
        return ("fall", None)

    def s_Continue(self, st, env):
        return ("continue", None)

    def s_Break(self, st, env):
        return ("break", None)

    def s_Import(self, st, env):
        return ("fall", None)

    def s_ImportFrom(self, st, env):
        # `import f as g`: calls to g route to f (interpreted or modeled).
        for a in st.names:
            if a.asname and a.asname != a.name:
                env[a.asname] = functools.partial(self._call_alias, a.name)
        return ("fall", None)

    def _call_alias(self, name, *args, **kwargs):
        return self.call_name(name, list(args), kwargs)

    def s_AnnAssign(self, st, env):
        if st.value is not None:
            env[self.target(st.target)] = self.eval(st.value, env)
        return ("fall", None)

    def s_Assign(self, st, env):
        val = self.eval(st.value, env)
        for t in st.targets:
            self.bind(t, val, env)
        return ("fall", None)

    def s_AugAssign(self, st, env):
        cur = self.eval(st.target, env)
        inc = self.eval(st.value, env)
        op = type(st.op)
        if op is ast.Add:
            v = cur + inc
        elif op is ast.Sub:
            v = cur - inc
        else:
            raise _Exc("augassign")
        self.bind(st.target, v, env)
        return ("fall", None)

    def s_Delete(self, st, env):
        for t in st.targets:
            if isinstance(t, ast.Subscript):
                obj = self.eval(t.value, env)
                key = self.eval(t.slice, env)
                del obj[key]
            else:
                raise _Exc("del")
        return ("fall", None)

    def s_Return(self, st, env):
        return ("return", self.eval(st.value, env) if st.value else None)

    def s_Raise(self, st, env):
        if st.exc is None:
            return ("raise", env.get("__exc__", _Exc("bare raise")))
        return ("raise", self.eval(st.exc, env))

    def s_If(self, st, env):
        cond = self.eval(st.test, env)
        if cond:
            return self.block(st.body, env)
        return self.block(st.orelse, env) if st.orelse else ("fall", None)

    def s_For(self, st, env):
        it = self.eval(st.iter, env)
        for item in it:
            self.bind(st.target, item, env)
            ctrl = self.block(st.body, env)
            if ctrl[0] == "break":
                break
            if ctrl[0] in ("return", "raise"):
                return ctrl
        return ("fall", None)

    def s_While(self, st, env):
        n = 0
        while n < 4:
            n += 1
            if not self.eval(st.test, env):
                break
            ctrl = self.block(st.body, env)
            if ctrl[0] == "break":
                break
            if ctrl[0] in ("return", "raise"):
                return ctrl
        return ("fall", None)

    def s_Try(self, st, env):
        ctrl = self._try_body(st, env)
        if not st.finalbody:
            return ctrl
        # A non-fall finally (return/raise) overrides the body's outcome, as in Python.
        fin = self.block(st.finalbody, env)
        return ctrl if fin[0] == "fall" else fin

    def _try_body(self, st, env):
        ctrl = self.block(st.body, env)
        if ctrl[0] != "raise":
            return ctrl
        exc = ctrl[1]
        for h in st.handlers:
            names = []
            if h.type is None:
                names = ["BaseException"]
            elif isinstance(h.type, ast.Tuple):
                names = [ast.unparse(e) for e in h.type.elts]
            else:
                names = [ast.unparse(h.type)]
            if not any(self._is_a(exc, n) for n in names):
                continue
            henv = dict(env)
            henv["__exc__"] = exc
            if h.name:
                henv[h.name] = exc
            return self.block(h.body, henv)
        return ctrl

    @staticmethod
    def _is_a(exc, name: str) -> bool:
        base = name.rsplit(".", 1)[-1]
        for cls in type(exc).__mro__:
            if cls.__name__ == base:
                return True
        return base in ("BaseException", "Exception")

    def target(self, t):
        return ast.unparse(t)

    def bind(self, t, val, env):
        if isinstance(t, ast.Name):
            env[t.id] = val
        elif isinstance(t, (ast.Tuple, ast.List)):
            vals = list(val)
            for e, v in zip(t.elts, vals, strict=False):
                self.bind(e, v, env)
        elif isinstance(t, ast.Subscript):
            obj = self.eval(t.value, env)
            key = self.eval(t.slice, env)
            obj[key] = val
        elif isinstance(t, ast.Attribute):
            obj = self.eval(t.value, env)
            setattr(obj, t.attr, val)
        else:
            raise _Exc(f"bind {type(t).__name__}")

    def eval(self, n, env):
        m = getattr(self, "e_" + type(n).__name__, None)
        if m is None:
            raise _Exc(f"expr {type(n).__name__} line {getattr(n, 'lineno', 0)}")
        return m(n, env)

    def e_Constant(self, n, env):
        return n.value

    def e_Name(self, n, env):
        if n.id in env:
            return env[n.id]
        if n.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[n.id]
        for mod in (_fs_mod, _cm_mod):
            if hasattr(mod, n.id):
                return getattr(mod, n.id)
        if n.id in _BUILTINS:
            return _BUILTINS[n.id]
        raise _Exc(f"name {n.id}")

    def e_Attribute(self, n, env):
        obj = self.eval(n.value, env)
        return getattr(obj, n.attr)

    def e_Tuple(self, n, env):
        return tuple(self.eval(x, env) for x in n.elts)

    def e_List(self, n, env):
        return [self.eval(x, env) for x in n.elts]

    def e_Set(self, n, env):
        return {self.eval(x, env) for x in n.elts}

    def e_Dict(self, n, env):
        out = {}
        for k, v in zip(n.keys, n.values, strict=True):
            out[self.eval(k, env)] = self.eval(v, env)
        return out

    def _comprehend(self, gens, env):
        """Yield envs for the cartesian product of *gens*, honoring each ifs."""
        if not gens:
            yield env
            return
        g, rest = gens[0], gens[1:]
        for item in self.eval(g.iter, env):
            e2 = dict(env)
            self.bind(g.target, item, e2)
            if all(self.eval(c, e2) for c in g.ifs):
                yield from self._comprehend(rest, e2)

    def e_ListComp(self, n, env):
        return [self.eval(n.elt, e) for e in self._comprehend(n.generators, env)]

    def e_SetComp(self, n, env):
        return {self.eval(n.elt, e) for e in self._comprehend(n.generators, env)}

    e_GeneratorExp = e_ListComp

    def e_Lambda(self, n, env):
        raise _Exc("lambda")

    def e_JoinedStr(self, n, env):
        parts = []
        for v in n.values:
            parts.append(str(self.eval(v, env)))
        return "".join(parts)

    def e_FormattedValue(self, n, env):
        return self.eval(n.value, env)

    def e_BinOp(self, n, env):
        a, b = self.eval(n.left, env), self.eval(n.right, env)
        op = type(n.op)
        if op is ast.Add:
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Div:
            return a / b  # _Path.__truediv__
        if op is ast.Mult:
            return a * b
        raise _Exc("binop")

    def e_UnaryOp(self, n, env):
        v = self.eval(n.operand, env)
        if isinstance(n.op, ast.Not):
            return not v
        if isinstance(n.op, ast.USub):
            return -v
        raise _Exc("unary")

    def e_BoolOp(self, n, env):
        # Python's and/or return the deciding operand, not a bool.
        last = None
        for v in n.values:
            last = self.eval(v, env)
            if isinstance(n.op, ast.And) and not last:
                return last
            if isinstance(n.op, ast.Or) and last:
                return last
        return last

    def e_Compare(self, n, env):
        left = self.eval(n.left, env)
        for op, comp in zip(n.ops, n.comparators, strict=True):
            right = self.eval(comp, env)
            if not self._cmp(op, left, right):
                return False
            left = right
        return True

    @staticmethod
    def _cmp(op, a, b):
        if isinstance(op, ast.Eq):
            return a == b
        if isinstance(op, ast.NotEq):
            return a != b
        if isinstance(op, ast.Lt):
            return a < b
        if isinstance(op, ast.LtE):
            return a <= b
        if isinstance(op, ast.Gt):
            return a > b
        if isinstance(op, ast.GtE):
            return a >= b
        if isinstance(op, ast.In):
            return a in b
        if isinstance(op, ast.NotIn):
            return a not in b
        if isinstance(op, ast.Is):
            return a is b
        if isinstance(op, ast.IsNot):
            return a is not b
        raise _Exc("cmp")

    def e_IfExp(self, n, env):
        return self.eval(n.body, env) if self.eval(n.test, env) else self.eval(n.orelse, env)

    def e_Subscript(self, n, env):
        return self.eval(n.value, env)[self.eval(n.slice, env)]

    def e_Slice(self, n, env):
        lo, hi, step = (
            None if x is None else self.eval(x, env) for x in (n.lower, n.upper, n.step)
        )
        return slice(lo, hi, step)

    def e_Call(self, n, env):
        f = n.func
        if (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Name)
            and (f.value.id in _MODULES)
        ):
            name = f"{f.value.id}.{f.attr}"
            args = [self.eval(a, env) for a in n.args]
            kwargs = {k.arg: self.eval(k.value, env) for k in n.keywords}
            return self.call_name(name, args, kwargs)
        if isinstance(f, ast.Attribute):
            recv = self.eval(f.value, env)
            meth = getattr(recv, f.attr)
            args = [self.eval(a, env) for a in n.args]
            kwargs = {k.arg: self.eval(k.value, env) for k in n.keywords}
            return meth(*args, **kwargs)
        if isinstance(f, ast.Name):
            name = f.id
            args = [self.eval(a, env) for a in n.args]
            kwargs = {k.arg: self.eval(k.value, env) for k in n.keywords}
            if name in env:
                return env[name](*args, **kwargs)
            return self.call_name(name, args, kwargs)
        # Call of a call, e.g. `self._trim_strategy()(data, edges)`.
        fn = self.eval(f, env)
        args = [self.eval(a, env) for a in n.args]
        return fn(*args, **{k.arg: self.eval(k.value, env) for k in n.keywords})

    def call_name(self, name, args, kwargs):
        builtin = _CALLS.get(name)
        if builtin is not None:
            return builtin(self, args)
        if name == "os.replace":
            return self._replace(args[0], args[1])
        if name == "Path":
            return args[0] if isinstance(args[0], _Path) else self.path(str(args[0]))
        if name == "save_timeout_seed":
            return self.call_py(_fs_mod.save_timeout_seed, *args)
        if name == "_put_seed":
            return self._put_seed(args[2])
        if name == "_roll_back":
            return self._roll_back(*args, **kwargs)
        if name == "_sidecar_sig":
            # Abstracted: the sidecar's signature is the sig field in its name.
            return args[0].name.split("_")[2]
        fn = getattr(_fs_mod, name, None) or getattr(_cm_mod, name, None)
        if callable(fn):
            return self.call_py(fn, *args, **kwargs)
        raise _Exc(f"call_name {name}")

    def _put_seed(self, h):
        if h in self.tree:
            self.dup_timeout = True
        self.tree.add(h)
        self.timeout_counts[h] = min(self.timeout_counts.get(h, 0) + 1, _MAX_COUNT)

    def _roll_back(self, *args, **kwargs):
        self.in_rollback = True
        try:
            return self.call_py(_fs_mod._roll_back, *args, **kwargs)
        finally:
            self.in_rollback = False


# ── state + exploration ─────────────────────────────────────────────

_EXTS = (".bin", ".txt", ".json", ".sh", ".hex")
_SIGS = ("sA", "sB")
_HASHES = ("hA", "hB")
_EDGES = ("e1", "e2")
_TRACES = ((), ("e1",), ("e2",), ("e1", "e2"))
_HASH_OF = {"sA": "hA", "sB": "hB"}
_MAX_COUNT = 2
_KINDS = ("novel", "dup_input", "dup_sig", "replaces")
_MAX_OPS = 16


def _base(gen, sig):
    return f"crash_{gen}_{sig}_sig_signal11"


def _cluster(gen, sig):
    return frozenset(f"crashes/{_base(gen, sig)}{e}" for e in _EXTS)


def _empty_crash():
    return dict(
        files=frozenset(),
        ro=frozenset(),
        sigs=(),
        hashes=frozenset(),
        mins=(),
        resynced=False,
        resave=False,
    )


def _saved_crash(sig, resynced=False, gen=0):
    s = _empty_crash()
    cl = _cluster(gen, sig)
    s["files"] = cl
    s["ro"] = frozenset(f for f in cl if not f.endswith(".sh"))
    s["sigs"] = ((sig, 1),) if resynced else ()
    s["hashes"] = frozenset({_HASH_OF[sig]})
    s["mins"] = ((sig, 5),)
    s["resynced"] = resynced
    return s


def _ckey(s):
    return (s["files"], s["ro"], s["sigs"], s["hashes"], s["mins"], s["resynced"], s["resave"])


def _norm_sigs(d):
    return tuple(sorted((k, min(v, _MAX_COUNT)) for k, v in d.items()))


def _norm_counts(d):
    return tuple(sorted((k, min(v, _MAX_COUNT)) for k, v in d.items()))


class _Fz:
    def __init__(self, corpus_dir, sigs, tree):
        self.corpus_dir = corpus_dir
        self.crashes_dir = corpus_dir
        self.crash_sigs = sigs
        self.seen_hashes = set(tree)
        self.irreplaceable_hashes = set(tree)
        self.hangs_deduped = 0
        self.shm_cov = None
        self.multi_targets = None
        self.target = None
        self._target_shm_covs = {}


class _CM:
    def __init__(self, it, f):
        self.it = it
        self.f = f
        self._hang_edges = _Arr()

    def _hang_is_novel(self):
        r = self.it.call_py(_cm_mod.CorpusManager._hang_is_novel, self)
        self.it.novel = r
        return r


def _mk_verdict(kind, sig, h):
    if kind == "novel":
        return _Verdict(True, h, sig, None, False)
    if kind == "dup_input":
        v = _Verdict(False, h, sig, None, False)
        v.duplicate_input = True
        return v
    if kind == "dup_sig":
        return _Verdict(False, h, sig, sig, False)
    return _Verdict(True, h, sig, sig, True)


def _run_save(state, sig, h, kind, fail_at):
    it = Interp(state["files"], state["ro"], gen=1, hash_token=h, trace=())
    it.fail_at = fail_at
    sigs = dict(state["sigs"])
    hashes = set(state["hashes"])
    mins = {s: n for s, n in state["mins"]}
    had = any(f"crashes/{_base(0, sig)}{e}" in state["files"] for e in _EXTS)
    v = _mk_verdict(kind, sig, h)
    with contextlib.suppress(Exception):
        it.call_py(
            _fs_mod.save_crash,
            b"xxxxx",
            11,
            "stderr",
            it.path("crashes"),
            hashes,
            sigs,
            _Meta(),
            None,
            None,
            mins,
            None,
            v,
            None,
        )
    new_bin = f"crashes/{_base(1, sig)}.bin"
    out = dict(state)
    out["files"] = frozenset(it.files)
    out["ro"] = frozenset(it.ro)
    out["sigs"] = _norm_sigs(sigs)
    out["hashes"] = frozenset(hashes)
    out["mins"] = tuple(sorted((k, min(n, 5)) for k, n in mins.items()))
    out["resave"] = kind != "replaces" and had and new_bin in it.files
    return out


def _run_resync(state):
    it = Interp(state["files"], state["ro"], gen=0, hash_token="hA", trace=())
    sigs = dict(state["sigs"])
    f = _Fz(it.path("crashes"), sigs, set())
    cm = _CM(it, f)
    with contextlib.suppress(Exception):
        it.call_py(_cm_mod.CorpusManager.resync_crash_sigs, cm)
    out = dict(state)
    out["sigs"] = _norm_sigs(sigs)
    out["resynced"] = True
    out["resave"] = False
    return out


def _explore(inits, successors, key, cap=20000):
    seen = {}
    queue = []
    for s in inits:
        k = key(s)
        if k not in seen:
            seen[k] = s
            queue.append(s)
    edges = {}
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
            raise SystemExit(f"state explosion > {cap} (at {len(seen)})")
    return seen, edges


def explore_crash():
    inits = [_empty_crash(), _saved_crash("sA", resynced=False), _saved_crash("sA", resynced=True)]

    def succ(s):
        out = []
        for sig in _SIGS:
            for h in _HASHES:
                for kind in _KINDS:
                    for fa in range(-1, _MAX_OPS):
                        out.append(_run_save(s, sig, h, kind, fa))
        out.append(_run_resync(s))
        return out

    return _explore(inits, succ, _ckey, cap=8000)


# ── hang dedup ──


def _empty_hang():
    return dict(
        hang=frozenset(), saves=(), deduped=0, timeouts=(), last_saved=False, last_fresh=False
    )


def _hkey(s):
    return (s["hang"], s["saves"], s["deduped"], s["timeouts"], s["last_saved"], s["last_fresh"])


def _run_timeout(state, trace, h):
    it = Interp(set(), set(), gen=0, hash_token=h, trace=tuple(trace))
    it.tree = {k for k, _ in state["timeouts"]}
    it.timeout_counts = {k: v for k, v in state["timeouts"]}
    it.novel = False
    sigs = {}
    f = _Fz(it.path("crashes"), sigs, set(it.tree))
    f.hangs_deduped = state["deduped"]
    f.shm_cov = _Shm(trace)
    cm = _CM(it, f)
    cm._hang_edges = _Arr(sorted(state["hang"]))
    with contextlib.suppress(Exception):
        it.call_py(_cm_mod.CorpusManager.save_timeout, cm, b"xxxxx")
    out = dict(state)
    out["hang"] = frozenset(cm._hang_edges)
    out["deduped"] = min(f.hangs_deduped, _MAX_COUNT)
    out["timeouts"] = _norm_counts(it.timeout_counts)
    novel = bool(it.novel)
    out["last_saved"] = novel
    out["last_fresh"] = novel
    if novel and trace:
        hs = dict(state["saves"])
        k = "+".join(sorted(trace))
        hs[k] = min(hs.get(k, 0) + 1, _MAX_COUNT)
        out["saves"] = _norm_counts(hs)
    return out


def explore_hang():
    inits = [_empty_hang()]

    def succ(s):
        return [_run_timeout(s, tr, h) for tr in _TRACES for h in _HASHES]

    return _explore(inits, succ, _hkey, cap=20000)


def _check_crash(seen):
    bad = []
    gens = [(0, "sA"), (0, "sB"), (1, "sA"), (1, "sB")]
    for s in seen.values():
        for gs in gens:
            cl = _cluster(*gs)
            n = len(cl & s["files"])
            if n not in (0, len(cl)):
                bad.append(("NoPartialSet", gs))
        if s["resave"]:
            bad.append(("NoResave", None))
        for b in s["files"]:
            if not b.endswith(".sh") and b not in s["ro"]:
                bad.append(("FilesReadOnly", b))
        known = {x for x, _ in s["sigs"]}
        if s["resynced"]:
            for gs in gens:
                if _cluster(*gs) <= s["files"] and gs[1] not in known:
                    bad.append(("NoLostReproducer", gs))
    return bad


def _check_hang(seen):
    bad = []
    for s in seen.values():
        if any(n > 1 for _, n in s["saves"]):
            bad.append(("NoDuplicateHang", None))
        if any(n > 1 for _, n in s["timeouts"]):
            bad.append(("NoTimeoutDup", None))
        if s["last_saved"] and not s["last_fresh"]:
            bad.append(("SavedHangFresh", None))
    return bad


# ── TLA+ emission ───────────────────────────────────────────────────


def _q(v):
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _tset(items):
    return "{" + ", ".join(_q(i) for i in sorted(items)) + "}"


def _trecs(items, key="k"):
    if not items:
        return "{}"
    return "{" + ", ".join(f"[{key} |-> {_q(k)}, n |-> {n}]" for k, n in items) + "}"


def _bool(v):
    return "TRUE" if v else "FALSE"


def _crash_literal(s):
    return (
        "[files |-> " + _tset(s["files"]) + ", "
        "ro |-> " + _tset(s["ro"]) + ", "
        "sigs |-> " + _trecs(s["sigs"], "s") + ", "
        "hashes |-> " + _tset(s["hashes"]) + ", "
        "mins |-> " + _tset(k for k, _ in s["mins"]) + ", "
        "resynced |-> " + _bool(s["resynced"]) + ", "
        "resave |-> " + _bool(s["resave"]) + "]"
    )


def _hang_literal(s):
    return (
        "[hang |-> " + _tset(s["hang"]) + ", "
        "saves |-> " + _trecs(s["saves"]) + ", "
        "deduped |-> " + str(s["deduped"]) + ", "
        "timeouts |-> " + _trecs(s["timeouts"], "h") + ", "
        "last_saved |-> " + _bool(s["last_saved"]) + ", "
        "last_fresh |-> " + _bool(s["last_fresh"]) + "]"
    )


_BASES = tuple(f"{_base(g, s)}" for g in (0, 1) for s in _SIGS)
_DOTS = frozenset(
    f"crashes/.{b}{e}{suf}" for b in _BASES for e in _EXTS for suf in (".tmp", ".bak")
)


def emit_crash(seen, edges) -> tuple[str, str, list[str]]:
    keys = sorted(seen)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE CrashPublish ----",
        "EXTENDS Naturals, FiniteSets",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
    ]
    out.append("SIGS == " + _tset(_SIGS))
    out.append("Bases == " + _tset(_BASES))
    out.append("NotReadOnly == " + _tset(f"crashes/{b}.sh" for b in _BASES))
    out.append("DotFiles == " + _tset(_DOTS))
    out.append("")
    out.append("Artifacts(b) ==")
    first = True
    for b in _BASES:
        pre = "CASE" if first else "  []"
        first = False
        out.append(f"  {pre} b = {_q(b)} -> " + _tset(f"crashes/{b}{e}" for e in _EXTS))
    out.append("  [] OTHER -> {}")
    out.append("")
    out.append("SigOf(b) ==")
    first = True
    for b in _BASES:
        pre = "CASE" if first else "  []"
        first = False
        out.append(f"  {pre} b = {_q(b)} -> {_q(b.split('_')[2])}")
    out.append('  [] OTHER -> ""')
    out.append("")
    out.append("KnownSigs == {r.s : r \\in w.sigs}")
    out.append("NoPartialSet == \\A b \\in Bases :")
    out.append("  \\/ Artifacts(b) \\cap w.files = {}")
    out.append("  \\/ Artifacts(b) \\subseteq w.files")
    out.append("NoLostReproducer == w.resynced =>")
    out.append("  (\\A b \\in Bases : Artifacts(b) \\subseteq w.files => SigOf(b) \\in KnownSigs)")
    out.append("NoResave == ~w.resave")
    out.append("FilesReadOnly == (w.files \\ NotReadOnly) \\subseteq w.ro")
    out.append("NoDotFiles == w.files \\cap DotFiles = {}")
    out.append("")
    for i, k in enumerate(keys):
        out.append(f"S{i} == " + _crash_literal(seen[k]))
    out.append("")
    inits = [_empty_crash(), _saved_crash("sA", resynced=False), _saved_crash("sA", resynced=True)]
    init_idx = sorted({idx[_ckey(s)] for s in inits})
    out.append("Init == w \\in {" + ", ".join(f"S{i}" for i in init_idx) + "}")
    out.append("")
    out.append("Next ==")
    lines = []
    for k in keys:
        for tk in sorted(edges[k]):
            lines.append(f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[tk]}")
    out.append("\n".join(lines))
    out.append("")
    out.append("====")
    inv = ["NoPartialSet", "NoLostReproducer", "NoResave", "FilesReadOnly", "NoDotFiles"]
    return "CrashPublish", "\n".join(out) + "\n", inv


def emit_hang(seen, edges) -> tuple[str, str, list[str]]:
    keys = sorted(seen)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE HangDedup ----",
        "EXTENDS Naturals, FiniteSets",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
    ]
    out.append("NoDuplicateHang == \\A r \\in w.saves : r.n <= 1")
    out.append("NoTimeoutDup == \\A r \\in w.timeouts : r.n <= 1")
    out.append("SavedHangFresh == w.last_saved => w.last_fresh")
    out.append("")
    for i, k in enumerate(keys):
        out.append(f"S{i} == " + _hang_literal(seen[k]))
    out.append("")
    out.append("Init == w \\in {S0}")
    out.append("")
    out.append("Next ==")
    lines = []
    for k in keys:
        for tk in sorted(edges[k]):
            lines.append(f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[tk]}")
    out.append("\n".join(lines))
    out.append("")
    out.append("====")
    inv = ["NoDuplicateHang", "NoTimeoutDup", "SavedHangFresh"]
    return "HangDedup", "\n".join(out) + "\n", inv


def _build_crash_publish() -> Model:
    """TLA+ from the ASTs of save_crash/_publish_crash/_evict_crash/resync_crash_sigs."""
    seen, edges = explore_crash()
    violations = _check_crash(seen)
    if violations:
        raise ViolationError(f"crash publish invariants violated: {violations[:4]}")
    name, tla, inv = emit_crash(seen, edges)
    return Model(name, tla, inv)


def _build_hang_dedup() -> Model:
    """TLA+ from the ASTs of save_timeout/_hang_is_novel/save_timeout_seed."""
    seen, edges = explore_hang()
    violations = _check_hang(seen)
    if violations:
        raise ViolationError(f"hang dedup invariants violated: {violations[:4]}")
    name, tla, inv = emit_hang(seen, edges)
    return Model(name, tla, inv)


# ── trim / retire / resume ──────────────────────────────────────────
# Interprets trim_new_coverage -> save_to_corpus -> _put_seed -> _retire_seed_file
# and _prune_files over an abstract disk. The process may die before any disk op
# (or between actions); Resume reloads the live seeds, as load_corpus does.
#
#   alive --Trim(kill@k)--> alive | dead     dead --Resume--> alive
#   alive --Prune(kill@k)-> alive | dead
#   alive --Crash---------> dead

_ORIG, _TRIM_H = "ho", "ht"
_ORIG_BYTES, _TRIM_BYTES = b"O" * 32, b"T" * 4  # > 16 B: trim_new_coverage skips shorter
_TRIM_HASH = {_ORIG_BYTES: _ORIG, _TRIM_BYTES: _TRIM_H}
_BYTES_OF = {h: b for b, h in _TRIM_HASH.items()}
_CORPUS = "c"
_ORIG_LIVE = f"{_CORPUS}/seeds/{_ORIG[:2]}/id_{_ORIG}"
_ORIG_PRUNED = f"{_CORPUS}/seeds/{_cm_mod._PRUNED}/{_ORIG[:2]}/id_{_ORIG}"
_TRIM_LIVE = f"{_CORPUS}/seeds/{_TRIM_H[:2]}/id_{_TRIM_H}"
_MAX_DISK_OPS = 3  # kill points per action: trim writes + moves (2), prune moves (<= 2)


class _Killed(SystemExit):
    """Process killed before a disk op; SystemExit escapes the interpreted handlers."""


class _Clock:
    def time(self):
        return 0


class _TrimFz:
    """Fuzzer fields trim_new_coverage / _prune_files read."""

    def __init__(self, corpus_dir, corpus, seen):
        self.corpus_dir = corpus_dir
        self.corpus = list(corpus)
        self.seed_meta = {s: {} for s in self.corpus}
        self.seen_hashes = set(seen)
        self.irreplaceable_hashes = set()
        self._agg_cache_valid = True
        self._use_lineage = False
        self._edge_tracker = self

    def get_seed_edge_count(self, key):
        return 1


class _TrimCM:
    """CorpusManager stand-in: the trim walk always cuts _ORIG to _TRIM, nothing else."""

    def __init__(self, f):
        self.f = f
        self._seed_by_key = None
        self._trim_variable = frozenset()

    def _edge_snapshot(self):
        return {1}

    def _stable_base(self, data, edges):
        return edges, frozenset()

    def _trim_strategy(self):
        return lambda d, e: (_TRIM_BYTES, None) if d == _ORIG_BYTES else (d, None)

    def seed_key(self, data):
        return _TRIM_HASH[data]

    def _entropy_remove(self, data):
        return None

    _entropy_add = _entropy_remove


def _live_files(files, seeds_dir, fs=None):
    """Model of _live_seed_files: id_* under *seeds_dir*, minus top pruned/ and protected trees."""
    pre = seeds_dir + "/"
    out = []
    for f in sorted(files):
        if not f.startswith(pre):
            continue
        rel = f[len(pre) :].split("/")
        if not rel[-1].startswith("id_"):
            continue
        if rel[0] == _cm_mod._PRUNED or any(d in _cm_mod._PROTECTED for d in rel[:-1]):
            continue
        out.append(_Path(f, fs))
    return out


def _live(disk):
    """Hashes a Resume loads: id_* under seeds/, pruned/ skipped at every level."""
    pre = f"{_CORPUS}/seeds/"
    return frozenset(
        f.rsplit("/id_", 1)[1]
        for f in disk
        if f.startswith(pre) and "/id_" in f and _cm_mod._PRUNED not in f[len(pre) :].split("/")
    )


class _TrimInterp(Interp):
    def __init__(self, disk, kill_at):
        super().__init__(disk, (), gen=0, hash_token="", trace=())
        self.dirs = set()
        self.fail_at = kill_at

    def _tick(self):
        if super()._tick():
            raise _Killed()
        return False

    def _move(self, src, dst):
        self._tick()
        if src not in self.files:
            raise FileNotFoundError(src)
        self.files.discard(src)
        self.files.add(dst)

    def call_name(self, name, args, kwargs):
        prim = _TRIM_CALLS.get(name)
        if prim is not None:
            return prim(self, args)
        if name == "_put_seed":
            return self.call_py(_fs_mod._put_seed, *args, **kwargs)
        return super().call_name(name, args, kwargs)


_TRIM_CALLS = {
    "hash_data": lambda it, a: _TRIM_HASH[a[0]],
    "seed_zip.lookup": lambda it, a: None,
    "seed_zip.peek": lambda it, a: None,
    "clock_of": lambda it, a: _Clock(),
    "shutil.move": lambda it, a: it._move(str(a[0]), str(a[1])),
    "safe_subdir": lambda it, a: it.path("/".join([a[0].full, *a[1:]])),
    "_live_seed_files": lambda it, a: _live_files(it.files, a[0].full, it),
}


def _empty_trim():
    o = frozenset({_ORIG})
    return dict(disk=frozenset({_ORIG_LIVE}), corpus=o, seen=o, hist=o, alive=True)


def _tkey(s):
    return (s["disk"], s["corpus"], s["seen"], s["hist"], s["alive"])


def _dead(disk):
    e = frozenset()
    return dict(disk=frozenset(disk), corpus=e, seen=e, hist=e, alive=False)


def _trim_step(state, kill_at, run):
    """Run *run(it, cm)* on a fresh interpreter; a kill leaves only the disk."""
    it = _TrimInterp(state["disk"], kill_at)
    f = _TrimFz(it.path(_CORPUS), [_BYTES_OF[h] for h in sorted(state["corpus"])], state["seen"])
    try:
        run(it, _TrimCM(f))
    except _Killed:
        return _dead(it.files)
    corpus = frozenset(_TRIM_HASH[d] for d in f.corpus)
    return dict(
        disk=frozenset(it.files),
        corpus=corpus,
        seen=frozenset(f.seen_hashes),
        hist=state["hist"] | corpus,
        alive=True,
    )


def _run_trim(state, kill_at):
    trim = _cm_mod.CorpusManager.trim_new_coverage
    return _trim_step(state, kill_at, lambda it, cm: it.call_py(trim, cm, _ORIG_BYTES, _ORIG_BYTES))


def _run_prune(state, kill_at):
    # auto_minimize_corpus builds the kept-set from the in-memory corpus.
    prune = _cm_mod.CorpusManager._prune_files
    return _trim_step(state, kill_at, lambda it, cm: it.call_py(prune, cm, set(state["corpus"])))


def _run_resume(state):
    live = _live(state["disk"])
    return dict(disk=state["disk"], corpus=live, seen=live, hist=live, alive=True)


def explore_trim():
    kills = range(-1, _MAX_DISK_OPS)

    def succ(s):
        if not s["alive"]:
            return [_run_resume(s)]
        out = [_dead(s["disk"])]
        if _ORIG in s["corpus"]:
            out += [_run_trim(s, k) for k in kills]
        out += [_run_prune(s, k) for k in kills]
        return out

    return _explore([_empty_trim()], succ, _tkey)


def _check_trim(seen):
    bad = []
    for s in seen.values():
        if not _live(s["disk"]) & {_ORIG, _TRIM_H}:
            bad.append(("NoLostSeed", s["disk"]))
        if not {_ORIG_LIVE, _ORIG_PRUNED} & s["disk"]:
            bad.append(("OrigRecoverable", s["disk"]))
        if s["alive"] and not s["hist"] <= s["seen"]:
            bad.append(("SeenKept", s["seen"]))
    return bad


def _trim_literal(s):
    return (
        "[disk |-> " + _tset(s["disk"]) + ", "
        "corpus |-> " + _tset(s["corpus"]) + ", "
        "seen |-> " + _tset(s["seen"]) + ", "
        "hist |-> " + _tset(s["hist"]) + ", "
        "alive |-> " + _bool(s["alive"]) + "]"
    )


def emit_trim(seen, edges) -> tuple[str, str, list[str]]:
    keys = sorted(seen, key=repr)
    idx = {k: i for i, k in enumerate(keys)}
    out = [
        "---- MODULE TrimRetire ----",
        "EXTENDS Naturals, FiniteSets",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        f"OrigLive == {_q(_ORIG_LIVE)}",
        f"OrigPruned == {_q(_ORIG_PRUNED)}",
        f"TrimLive == {_q(_TRIM_LIVE)}",
        "",
        "\\* A Resume loads at least one of {original, trimmed}.",
        "NoLostSeed == OrigLive \\in w.disk \\/ TrimLive \\in w.disk",
        "\\* The original stays rehydratable: live, or retired under pruned/.",
        "OrigRecoverable == OrigLive \\in w.disk \\/ OrigPruned \\in w.disk",
        "\\* Every hash this process held in its corpus stays in the seen set.",
        "SeenKept == w.alive => w.hist \\subseteq w.seen",
        "",
    ]
    for i, k in enumerate(keys):
        out.append(f"S{i} == " + _trim_literal(seen[k]))
    out.append("")
    out.append(f"Init == w \\in {{S{idx[_tkey(_empty_trim())]}}}")
    out.append("")
    out.append("Next ==")
    out.extend(
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{idx[tk]}"
        for k in keys
        for tk in sorted(edges[k], key=repr)
    )
    out += ["", "===="]
    return "TrimRetire", "\n".join(out) + "\n", ["NoLostSeed", "OrigRecoverable", "SeenKept"]


def _build_trim_retire() -> Model:
    """TLA+ from the ASTs of trim_new_coverage/save_to_corpus/_retire_seed_file/_prune_files."""
    seen, edges = explore_trim()
    violations = _check_trim(seen)
    if violations:
        raise ViolationError(f"trim retire invariants violated: {violations[:4]}")
    name, tla, inv = emit_trim(seen, edges)
    return Model(name, tla, inv)


def _build_rand_pool() -> Model:
    """TLA+ from the real RandPool driven at a 4-word pool (tools/tla_rand_pool.py)."""
    import tla_rand_pool  # numpy: only this machine pays the import

    seen, edges = tla_rand_pool.explore()
    violations = tla_rand_pool.check(seen)
    if violations:
        raise ViolationError(f"rand pool invariants violated: {violations[:4]}")
    return Model(*tla_rand_pool.emit(seen, edges))


def _build_trim_bounded() -> Model:
    """TLA+ from the real trim_heap under scripted workers (tools/tla_trim_bounded.py)."""
    import tla_trim_bounded

    return Model(*tla_trim_bounded.emit(*tla_trim_bounded.explore()))


def _build_libc_shm() -> Model:
    """TLA+ from libc_shm and its callers under a scripted kernel (tools/tla_libc_shm.py)."""
    import tla_libc_shm  # numpy: only this machine pays the import

    return Model(*tla_libc_shm.emit(*tla_libc_shm.explore()))


def _build_crc_cache() -> Model:
    """TLA+ from the real CRC engine cache under a thread scheduler (tools/tla_crc_cache.py)."""
    import tla_crc_cache  # numpy: only this machine pays the import

    return Model(*tla_crc_cache.emit(*tla_crc_cache.explore()))


def _build_stage_hold() -> Model:
    """TLA+ from the real seed stage and its held round setup (tools/tla_stage_hold.py)."""
    import tla_stage_hold  # numpy: only this machine pays the import

    return Model(*tla_stage_hold.emit(*tla_stage_hold.explore()))


def _build_tcp_seed() -> Model:
    """TLA+ from the real TcpSeedInbox under a thread scheduler (tools/tla_tcp_seed.py)."""
    import tla_tcp_seed

    return Model(*tla_tcp_seed.emit(*tla_tcp_seed.explore()))


def _build_parser_depth() -> Model:
    """TLA+ from real calls of the nested-container parsers (tools/tla_parsers.py)."""
    import tla_parsers  # numpy: only this machine pays the import

    return Model(*tla_parsers.emit(tla_parsers.explore()))


def _build_magicyuv() -> Model:
    """TLA+ from real calls of the MagicYUV parser and header mutators."""
    import tla_parsers  # numpy: only this machine pays the import

    states = tla_parsers.explore_magicyuv()
    return Model(*tla_parsers.emit(states, "MagicYuv", tla_parsers.MAGICYUV_INVARIANTS))


def _build_tiff() -> Model:
    """TLA+ from real calls of the TIFF parser and mutators, both byte orders."""
    import tla_parsers  # numpy: only this machine pays the import

    states = tla_parsers.explore_tiff()
    return Model(*tla_parsers.emit(states, "Tiff", tla_parsers.TIFF_INVARIANTS))


def _build_exif() -> Model:
    """TLA+ from real EXIF field edits on every truncation, both byte orders."""
    import tla_parsers  # numpy: only this machine pays the import

    states = tla_parsers.explore_exif()
    return Model(*tla_parsers.emit(states, "Exif", tla_parsers.EXIF_INVARIANTS))


def _build_elf() -> Model:
    """TLA+ from real ELF reader calls on hostile images (tools/tla_elf.py)."""
    import tla_elf  # numpy: only this machine pays the import
    import tla_parsers

    return Model(*tla_parsers.emit(tla_elf.explore(), "Elf", tla_elf.INVARIANTS))


def _build_git_worktree() -> Model:
    """TLA+ from the real crash bisector under a scripted git (tools/tla_git_worktree.py)."""
    import tla_git_worktree

    return Model(*tla_git_worktree.emit(*tla_git_worktree.explore()))


def _build_crash_symbols() -> Model:
    """TLA+ from real shim-record parses and sink op sequences (tools/tla_crash_symbols.py)."""
    import tla_crash_symbols
    import tla_parsers

    states = tla_crash_symbols.explore()
    return Model(*tla_parsers.emit(states, "CrashSymbols", tla_crash_symbols.INVARIANTS))


PY_MACHINES: dict[str, Callable[[], Model]] = {
    "elf": _build_elf,
    "crash_symbols": _build_crash_symbols,
    "exif": _build_exif,
    "tiff": _build_tiff,
    "magicyuv": _build_magicyuv,
    "parser_depth": _build_parser_depth,
    "crash_publish": _build_crash_publish,
    "hang_dedup": _build_hang_dedup,
    "trim_retire": _build_trim_retire,
    "rand_pool": _build_rand_pool,
    "trim_bounded": _build_trim_bounded,
    "crc_cache": _build_crc_cache,
    "git_worktree": _build_git_worktree,
    "libc_shm": _build_libc_shm,
    "tcp_seed": _build_tcp_seed,
    "stage_hold": _build_stage_hold,
}

# Sources each PY_MACHINES builder drives, under fuzzer_tool (for --coverage).
PY_SOURCES: dict[str, tuple[str, ...]] = {
    "elf": ("core.elf",),
    "crash_symbols": ("core.crash_symbols",),
    "magicyuv": ("core.mutations.magicyuv",),
    "tiff": ("core.mutations.tiff",),
    "exif": ("core.mutations.exif",),
    "parser_depth": tuple(
        f"core.mutations.{m}" for m in ("avif", "isobmff", "mkv_codec_cfg", "rlp", "webm", "webp")
    ),
    "crash_publish": ("adapters.filesystem", "services.corpus_manager"),
    "hang_dedup": ("adapters.filesystem", "services.corpus_manager"),
    "trim_retire": ("adapters.filesystem", "services.corpus_manager"),
    "rand_pool": ("core.rand_pool",),
    "trim_bounded": ("adapters.libc_mem",),
    "crc_cache": ("core.crc_engine",),
    "git_worktree": ("adapters.git_worktree", "services.crash_bisect"),
    "libc_shm": (
        "adapters.libc_shm",
        "adapters.shm",
        "adapters.cmp_shm",
        "adapters.cmplog_rec_shm",
        "adapters.persistent_signal",
        "adapters.inprocess",
        "services.minimize",
    ),
    "tcp_seed": ("adapters.tcp_seed",),
    "stage_hold": ("services.seed_stage",),
}

# ── TLC ────────────────────────────────────────────────────────────


def find_jar() -> Path | None:
    """tla2tools.jar from $FUZZ_TLA_JAR or $FUZZ_VENDOR_ROOT/tla/ (tools/vendor_tla.sh)."""
    env = os.environ.get("FUZZ_TLA_JAR")
    root = Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring"))
    for cand in (Path(env) if env else None, root / "tla" / _JAR_NAME):
        if cand is not None and cand.is_file() and shutil.which("java"):
            return cand
    return None


def write(model: Model, out: Path, bounds: Bounds) -> None:
    """Write the module, Syscalls.tla and its cfg (every invariant) into *out*."""
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model.name}.tla").write_text(model.tla)
    shutil.copy(_SYSCALLS, out / _SYSCALLS.name)
    (out / f"{model.name}.cfg").write_text(model.cfg(bounds))


_STATES_RE = re.compile(r"(\d+) distinct states found")
_DONE = "Model checking completed. No error has been found."
_NO_VERDICT = "TLC_ERROR"
_TEMPORAL = "<temporal>"
# Older TLC names no property ("properties were"): check() then charges every one.
_TEMPORAL_RE = re.compile(r"Temporal propert(?:y (\w+) was|ies were) violated")
# One report per violating state under -continue; the trace runs to the next "Error:"
# line or the closing summary.
_VIOLATION_RE = re.compile(
    r"Invariant (\w+) is violated\.\n.*?The behavior up to this point is:\n"
    r"(.*?)(?=^Error:|^Model checking|^\d+ states generated|\Z)",
    re.S | re.M,
)
# An Init state that violates is printed alone, ended by a blank line.
_INIT_VIOLATION_RE = re.compile(
    r"Invariant (\w+) is violated by the initial state:\n(.*?)(?=^\s*$|^Error:|\Z)",
    re.S | re.M,
)


def _violations(log: str) -> dict[str, str]:
    """First trace per violated invariant (BFS: shortest with one worker)."""
    found: dict[str, str] = {}
    for inv, trace in _INIT_VIOLATION_RE.findall(log) + _VIOLATION_RE.findall(log):
        found.setdefault(inv, trace.rstrip())
    return found


def _run_tlc(spec_dir: Path, module: str, cfg: str, jar: Path, workers: int) -> tuple[str, str]:
    # No -continue: it prints a trace per violating state (slow) and still reports only
    # the first violated invariant of each state; run_spec reruns over the rest instead.
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
        "-deadlock", "-workers", str(workers), "-cleanup",
        "-metadir", str(spec_dir / "states"),
        "-config", cfg, module,
    ]  # fmt: skip
    # A timeout is no verdict (run_spec reports it), not a traceback.
    try:
        proc = subprocess.run(
            cmd, cwd=spec_dir, capture_output=True, text=True, timeout=_TLC_TIMEOUT, check=False
        )
    except subprocess.TimeoutExpired:
        return "", f"TLC timed out after {_TLC_TIMEOUT}s"
    return proc.stdout, proc.stderr


_INVARIANT_LINE = re.compile(r"^INVARIANTS?\b(.*)$", re.M)
_RERUN_CFG = "_unreported.cfg"


def _without_reported(spec_dir: Path, cfg: str, reported: set[str]) -> str | None:
    """Write *cfg* minus the *reported* invariants; None if it had none of them."""
    text = (spec_dir / cfg).read_text()
    names = [n for line in _INVARIANT_LINE.findall(text) for n in line.split()]
    left = [n for n in names if n not in reported]
    if len(left) == len(names):
        return None
    body = _INVARIANT_LINE.sub("", text).rstrip()
    (spec_dir / _RERUN_CFG).write_text(body + (f"\nINVARIANT {' '.join(left)}\n" if left else "\n"))
    return _RERUN_CFG


def run_spec(
    spec_dir: Path, module: str, jar: Path, cfg: str = "", workers: int = 1
) -> CheckResult:
    """TLC over a written ``<module>.tla`` (+ cfg) in *spec_dir*.

    TLC stops at a violation and names only the first violated invariant of the state,
    so the run repeats over the invariants not yet reported until one finishes clean:
    any invariant still violated is then violated at a state that breaks one of the
    remaining invariants, so it gets reported. Completed only on that final clean
    finish over at least one state: an undefined invariant, a parse or evaluation
    error or an empty Init is no verdict, never "clean".
    """
    cfg = cfg or f"{module}.cfg"
    violations: dict[str, str] = {}
    while True:
        log, err = _run_tlc(spec_dir, module, cfg, jar, workers)
        new = {k: v for k, v in _violations(log).items() if k not in violations}
        violations.update(new)
        rerun = _without_reported(spec_dir, cfg, set(violations)) if new else None
        if rerun is None:
            break
        cfg = rerun

    found = _STATES_RE.findall(log)
    states = int(found[-1]) if found else 0
    if _DONE in log and states > 0:
        return CheckResult(True, violations, states)
    hit = _TEMPORAL_RE.search(log)
    if hit and states > 0:
        violations[hit.group(1) or _TEMPORAL] = log[hit.start() :]
        return CheckResult(True, violations, states)

    violations[_NO_VERDICT] = "TLC error (no verdict):\n" + (log + err)[-4000:]
    return CheckResult(False, violations, states)


def check(model: Model, out: Path, jar: Path, bounds: Bounds) -> CheckResult:
    """Run TLC over every invariant; collect each violated one's trace."""
    write(model, out, bounds)
    res = run_spec(out, model.name, jar)
    if _TEMPORAL in res.violations:
        trace = res.violations.pop(_TEMPORAL)
        for p in model.properties:
            res.violations[p] = trace
    if res.completed:
        return res

    # A parse or runtime error is no verdict: never report an unviolated invariant as ok.
    error = res.violations.pop(_NO_VERDICT)
    for inv in [*model.invariants, *model.properties]:
        res.violations.setdefault(inv, error)
    return res


class Backend(Enum):
    """Model checker: TLC on the .tla, the Lean translation, or both (verdicts must agree)."""

    TLC = "tlc"
    LEAN = "lean"
    BOTH = "both"


def check_lean(model: Model, out: Path, lean_bin: Path, bounds: Bounds) -> CheckResult:
    """Translate the module (with Syscalls.tla) to Lean, build it, run its BFS checker."""
    consts = {
        "MaxProcs": bounds.max_procs,
        "MaxCalls": bounds.max_calls,
        "MaxQueue": bounds.max_queue,
        "IntMax": bounds.max_int,
    }
    src = tla_lean.translate([_SYSCALLS.read_text(), model.tla], consts, model.invariants)
    res = tla_lean.check(model.name, src, out / "lean", lean_bin)
    return CheckResult(res.completed, res.violations, res.states)


def _disagree(tlc: CheckResult, lean: CheckResult) -> str | None:
    """Cross-check: same violated invariants, state count (both complete) and trace lengths."""
    if set(tlc.violations) != set(lean.violations):
        return f"verdicts differ: TLC {sorted(tlc.violations)} vs Lean {sorted(lean.violations)}"
    if tlc.completed and lean.completed and tlc.states != lean.states:
        return f"state counts differ: TLC {tlc.states} vs Lean {lean.states}"

    # Both explore breadth-first: each invariant's shortest trace has one length.
    for inv in sorted(tlc.violations):
        a, b = _trace_len(tlc.violations[inv]), _trace_len(lean.violations[inv])
        if a is None or a != b:
            return f"trace lengths differ for {inv}: TLC {a or '?'} vs Lean {b or '?'}"
    return None


_STATE_LINE_RE = re.compile(r"^State \d+:", re.M)


def _trace_len(trace: str) -> int | None:
    """States in a counterexample: `State n:` headers, or 1 for a bare Init state
    (TLC prints those without a header). None when the text is no trace at all."""
    n = len(_STATE_LINE_RE.findall(trace))
    if n:
        return n
    return 1 if re.search(r"^w = ", trace, re.M) else None


def _summarize(trace: str) -> str:
    """One line per state: the step taken and what it changed."""
    lines = []
    for chunk in re.split(r"\nState \d+: ", trace):
        flat = " ".join(chunk.split())
        if "w = " in flat:
            lines.append("  " + flat[flat.find("w = ") + 4 :][:400])
    return "\n".join(lines)


def _mark_push(cls: type) -> None:
    """PushNotifier's spec, attached here: push.py also runs as ``python -I push.py``
    (the sender child), where the package is not importable, so it cannot
    import fuzzer_tool.core.tla itself."""
    tla.machine(
        state={"_senders": tla.Kind.PROCSET},
        model={"subprocess.Popen": tla.Op.SPAWN, "_Sender": tla.Op.WRAP},
        ignore=("time.monotonic", "os.path.", "replace", "_encode"),
    )(cls)
    tla.entry(raises=("OSError",))(cls.notify)  # corpus_manager._push_crash catches OSError
    tla.entry()(cls.close)
    tla.opaque(None)(cls._report)


# Machines whose module cannot import fuzzer_tool.core.tla: name -> spec attacher.
_EXTERNAL_SPECS: dict[str, Callable[[type], None]] = {"push": _mark_push}


def _resolve(target: str) -> type:
    if target in PY_MACHINES:
        raise ExtractError(f"{target!r} is built in Python: no class, no C source")
    spec = MACHINES.get(target, target)
    if ":" not in spec:
        raise ExtractError(
            f"unknown machine {target!r}; known: "
            f"{sorted(set(MACHINES) | set(PY_MACHINES))} or module:Class"
        )

    # A typo in module:Class is a usage error, not a crash.
    mod, _, name = spec.partition(":")
    try:
        cls = getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError) as e:
        raise ExtractError(f"cannot resolve {target!r}: {e}") from e
    attach = _EXTERNAL_SPECS.get(target)
    if attach is not None and not hasattr(cls, tla.MACHINE_ATTR):
        attach(cls)
    return cls


def c_drift(cls: type) -> int:
    """Check a hand model of C against the C: the class's module declares C_SOURCE and check_c."""
    import c_frontend

    mod = inspect.getmodule(cls)
    src = getattr(mod, "C_SOURCE", None)
    if src is None:
        print(f"[!] {mod.__name__} declares no C_SOURCE", file=sys.stderr)
        return 2
    try:
        parsed = c_frontend.parse(_ROOT / src)
    except ImportError as e:
        print(f"[!] {e}: pip install -e '.[tla]'", file=sys.stderr)
        return 2
    bad = mod.check_c(parsed)
    for b in bad:
        print(f"[drift] {b}")
    print(f"[*] {src}: {len(parsed.functions)} functions parsed, {len(bad)} drift finding(s)")
    return 1 if bad else 0


def _bound(text: str) -> int:
    """A bound >= 1: 0 makes the state space vacuous and every invariant a false "ok"."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "machine",
        nargs="?",
        help=f"{sorted(set(MACHINES) | set(PY_MACHINES))} or module:Class",
    )
    ap.add_argument("--out", type=Path, help="output dir (default ~/fuzzing/formal/tla/<machine>/)")
    ap.add_argument(
        "--coverage",
        nargs="?",
        const="",
        metavar="FILTER",
        help="list modeled and unmodeled sources (optionally only paths containing FILTER)",
    )
    ap.add_argument("--check", action="store_true", help="run the model checker on every invariant")
    ap.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.TLC.value)
    ap.add_argument("--max-procs", type=_bound, default=Bounds.max_procs)
    ap.add_argument("--max-calls", type=_bound, default=Bounds.max_calls)
    ap.add_argument("--jar", type=Path, default=None)
    ap.add_argument(
        "--c-drift",
        action="store_true",
        help="parse the machine's C source with tree-sitter-c and report drift from the model",
    )
    args = ap.parse_args(argv)
    if args.coverage is not None:
        import tla_coverage

        print(tla_coverage.report(MACHINES, PY_SOURCES, args.coverage))
        return 0
    if args.machine is None:
        ap.error("a machine is required unless --coverage is given")
    try:
        return _main(args)
    except ViolationError as e:
        print(f"[!] {e}", file=sys.stderr)
        return 1
    except ExtractError as e:
        print(f"[!] {e}", file=sys.stderr)
        return 2


def _main(args: argparse.Namespace) -> int:
    """Drift and/or extract + check; exit code is the worst of the steps run."""
    drift = c_drift(_resolve(args.machine)) if args.c_drift else 0
    if args.c_drift and not args.check:
        return drift

    out = args.out or Path.home() / "fuzzing" / "formal" / "tla" / args.machine.replace(":", "_")
    bounds = Bounds(args.max_procs, args.max_calls)
    builder = PY_MACHINES.get(args.machine)
    model = builder() if builder is not None else extract(_resolve(args.machine))
    for h in model.havoc:
        print(f"[havoc] {h}")
    if not args.check:
        write(model, out, bounds)
        print(f"[*] wrote {out}/{model.name}.tla")
        return 0
    return max(drift, _run_checks(model, out, bounds, Backend(args.backend), args.jar))


def _run_checks(model: Model, out: Path, bounds: Bounds, backend: Backend, jar: Path | None) -> int:
    """Run the chosen checker(s); with BOTH a disagreement is an error (exit 2)."""
    results: dict[str, CheckResult] = {}
    if backend is not Backend.LEAN:
        jar = jar or find_jar()
        if jar is None:
            print("[!] tla2tools.jar or java missing: run tools/vendor_tla.sh", file=sys.stderr)
            return 2
        results["TLC"] = check(model, out, jar, bounds)
    if backend is not Backend.TLC:
        lean_bin = tla_lean.find_lean()
        if lean_bin is None:
            print("[!] Lean missing: run tools/vendor_lean.sh", file=sys.stderr)
            return 2
        try:
            results["Lean"] = check_lean(model, out, lean_bin, bounds)
        except tla_lean.TranslateError as e:
            print(f"[!] Lean translation: {e}", file=sys.stderr)
            return 2
    for label, res in results.items():
        _report(model, label, res, bounds)
    diff = _disagree(results["TLC"], results["Lean"]) if len(results) > 1 else None
    if diff:
        print(f"[!] TLC and Lean disagree: {diff}", file=sys.stderr)
        return 2
    return 1 if any(r.violations for r in results.values()) else 0


def _report(model: Model, label: str, res: CheckResult, bounds: Bounds) -> None:
    print(
        f"[*] {model.name} ({label}): {res.states} states, "
        f"bounds procs={bounds.max_procs} calls={bounds.max_calls}"
    )
    for inv in [*model.invariants, *model.properties]:
        print(f"  {'FAIL' if inv in res.violations else 'ok  '} {inv}")
    for inv, trace in res.violations.items():
        print(f"\n[{inv}] counterexample:\n{_summarize(trace) or trace}")


if __name__ == "__main__":
    sys.exit(main())
