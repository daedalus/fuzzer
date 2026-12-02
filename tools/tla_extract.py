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
                         │ entries,         │ Init (__init__ +   │ EXTENDS tools/tla/Syscalls.tla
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

Invariants: NoOrphan, NoHang, NoUncaught, RecursionBound, NoDesync, SetupCleanup,
NoStaleKill, NoFatalSignal, LoopBound, NoShmLeak (+ NoDanglingSeg with SEGMENT fields),
NoFdUseAfterClose,
plus each class's own (skipped while hung).
"""

import argparse
import ast
import builtins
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

_SYSCALLS = Path(__file__).resolve().parent / "tla" / "Syscalls.tla"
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
}


class ExtractError(Exception):
    """Source falls outside the supported subset."""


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
RetK = Callable[[str, Val], str]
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
    (HType.FILE, "seek"): ("FileUse", VKind.STR, None),
    (HType.FILE, "read"): ("FileUse", VKind.STR, None),
    (HType.FILE, "write"): ("FileUse", VKind.STR, None),
    (HType.FILE, "flush"): ("FileUse", VKind.STR, None),
    (HType.FILE, "close"): ("FileClose", VKind.STR, None),
}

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

    def cfg(self, bounds: "Bounds") -> str:
        """TLC config checking every invariant in one run."""
        return (
            "INIT Init\nNEXT Next\n"
            f"CONSTANTS MaxProcs = {bounds.max_procs}\n          MaxCalls = {bounds.max_calls}\n"
            f"          MaxQueue = {bounds.max_queue}\n"
            f"          IntMax = {bounds.max_int}\n"
            f"INVARIANT {' '.join(self.invariants)}\n"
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
        if kind is VKind.HAVOC and self._none_preds(vals) is not None:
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
                    raise self.fail(node, "augmented assignment of an unmodeled value to an int field")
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
        empty = isinstance(value, ast.List) and not value.elts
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
                return f"\\E {i} \\in 0..IntMax :\n" + self._let(f"[{w} EXCEPT !.s.{name} = {i}]", then)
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
            return k.ret(w, NONE_VAL)
        if isinstance(value, ast.Tuple):
            for extra in value.elts[1:]:
                self._assert_pure(extra, env)
            value = value.elts[0]

            # The first element stands in for the tuple, which is never None.
            def ret(w2: str, v: Val) -> str:
                return k.ret(w2, _replace(v, isnone="FALSE") if v.kind is VKind.HAVOC else v)

            return self.expr(value, w, env, ret, self._raise_to(k, env))
        return self.expr(value, w, env, k.ret, self._raise_to(k, env))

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
        ret = _Join(self, lambda w2, e2, v: after(w2, e2, lambda w3, _e3: k.ret(w3, v)), ("v",))

        def on_exc(w2: str, e2: Env, ev: Val) -> str:
            e = ev.tla or '"?"'
            again = after(w2, e2, lambda w3, e3: k.exc(w3, e, e3))
            return (
                f"IF {e} \\in {{{', '.join(_UNCATCHABLE)}}} THEN {k.exc(w2, e, e2)} ELSE\n{again}"
            )

        exc = _Join(self, on_exc, ("e",))
        kf = Cont(
            nxt.stub,
            lambda w2, v: ret.stub(w2, env, v),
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
        sentinel = isinstance(op, ast.GtE | ast.Lt) and a.kind is VKind.HANDLE and b.tla == '"0"'
        if sentinel:  # `seg_id >= 0`: the -1 sentinel is stored as the None handle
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
        """``pid == 0``: the int literal 0 against a handle is the None handle."""
        zero = Val(_NONE_HANDLE, VKind.HANDLE)
        if a.kind is VKind.HANDLE and b.tla == '"0"':
            return a, zero
        if b.kind is VKind.HANDLE and a.tla == '"0"':
            return zero, b
        return a, b

    @staticmethod
    def _is_none(a: Val) -> str | None:
        table = {
            VKind.HANDLE: f"({a.tla} = {_NONE_HANDLE})",
            VKind.STR: f"({a.tla} = {_NONE_STR})",
            VKind.NONE: "TRUE",
            VKind.BOOL: "FALSE",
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
        "os.read",
        "os.close",
        "select.select",
    )

    def _stdlib_call(self, node: ast.Call, w: str, env: Env, kv: ValK, kx) -> str:
        text = ast.unparse(node.func)
        if text == "select.select":
            return self._c_select(node, w, env, kv, kx)
        build = {
            "os.fork": self._c_fork,
            "os.waitpid": self._c_waitpid,
            "os.kill": self._c_kill,
            "signal.signal": self._c_sigset,
            "signal.getsignal": self._c_sigget,
            "signal.setitimer": self._c_setitimer,
            "os.open": self._c_fdopen,
            "os.read": self._c_fdread,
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
                lambda w2, _e: ret.stub(w2, {}, NONE_VAL), lambda w2, v: ret.stub(w2, {}, v), kexc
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

    def _done(self, name: str) -> RetK:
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

    def _call(self, name: str, es: tla.EntrySpec) -> str:
        fn = self.comp._methods[name]
        guard = f" /\\ {self.comp.pure(es.requires)}" if es.requires else ""
        body = self.comp.body(
            fn, "w", self._havoc_params(fn), self._done(name), self._crash(name, es)
        )
        live = '~w.hung /\\ w.setup = "" /\\ w.calls < MaxCalls'
        return f"Call_{name} ==\n  {live}{guard} /\\ (\n{body}\n)\n"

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
                "====",
            ]
        )
        inv_names = [i.split(" ==", 1)[0] for i in invariants]
        return Model(name, text, inv_names, list(self.comp.havoc))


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
    """First (shortest, BFS order) trace per violated invariant."""
    found: dict[str, str] = {}
    for inv, trace in _INIT_VIOLATION_RE.findall(log) + _VIOLATION_RE.findall(log):
        found.setdefault(inv, trace.rstrip())
    return found


def _run_tlc(model: Model, out: Path, jar: Path) -> tuple[str, str]:
    # -continue: a violation does not stop the run, so every invariant gets its verdict.
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
        "-deadlock", "-continue", "-workers", "1", "-cleanup",
        "-metadir", str(out / "states"),
        "-config", f"{model.name}.cfg", model.name,
    ]  # fmt: skip
    proc = subprocess.run(
        cmd, cwd=out, capture_output=True, text=True, timeout=_TLC_TIMEOUT, check=False
    )
    return proc.stdout, proc.stderr


def check(model: Model, out: Path, jar: Path, bounds: Bounds) -> CheckResult:
    """Run TLC once over every invariant; collect each violated one's trace."""
    write(model, out, bounds)
    log, err = _run_tlc(model, out, jar)
    found = _STATES_RE.findall(log)
    states = int(found[-1]) if found else 0
    violations = _violations(log)
    if _DONE in log:
        return CheckResult(True, violations, states)

    # A parse or runtime error is no verdict: never report an unviolated invariant as ok.
    error = "TLC error (no verdict):\n" + (log + err)[-4000:]
    for inv in model.invariants:
        violations.setdefault(inv, error)
    return CheckResult(False, violations, states)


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
    spec = MACHINES.get(target, target)
    if ":" not in spec:
        raise ExtractError(f"unknown machine {target!r}; known: {sorted(MACHINES)} or module:Class")
    mod, _, name = spec.partition(":")
    cls = getattr(importlib.import_module(mod), name)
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
    parsed = c_frontend.parse(_ROOT / src)
    bad = mod.check_c(parsed)
    for b in bad:
        print(f"[drift] {b}")
    print(f"[*] {src}: {len(parsed.functions)} functions parsed, {len(bad)} drift finding(s)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("machine", help=f"{sorted(MACHINES)} or module:Class")
    ap.add_argument("--out", type=Path, help="output dir (default ~/fuzzing/tla/<machine>/)")
    ap.add_argument("--check", action="store_true", help="run the model checker on every invariant")
    ap.add_argument("--backend", choices=[b.value for b in Backend], default=Backend.TLC.value)
    ap.add_argument("--max-procs", type=int, default=Bounds.max_procs)
    ap.add_argument("--max-calls", type=int, default=Bounds.max_calls)
    ap.add_argument("--jar", type=Path, default=None)
    ap.add_argument(
        "--c-drift",
        action="store_true",
        help="parse the machine's C source with tree-sitter-c and report drift from the model",
    )
    args = ap.parse_args(argv)
    if args.c_drift:
        return c_drift(_resolve(args.machine))

    out = args.out or Path.home() / "fuzzing" / "tla" / args.machine.replace(":", "_")
    bounds = Bounds(args.max_procs, args.max_calls)
    try:
        model = extract(_resolve(args.machine))
    except ExtractError as e:
        print(f"[!] {e}", file=sys.stderr)
        return 2
    for h in model.havoc:
        print(f"[havoc] {h}")
    if not args.check:
        write(model, out, bounds)
        print(f"[*] wrote {out}/{model.name}.tla")
        return 0
    return _run_checks(model, out, bounds, Backend(args.backend), args.jar)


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
    for inv in model.invariants:
        print(f"  {'FAIL' if inv in res.violations else 'ok  '} {inv}")
    for inv, trace in res.violations.items():
        print(f"\n[{inv}] counterexample:\n{_summarize(trace) or trace}")


if __name__ == "__main__":
    sys.exit(main())
