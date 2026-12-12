"""Hand model of fuzz_loader.c's direct .so timeout, as a ``@tla.machine`` class.

``run_direct`` calls the target under a deadline. A shim-built target goes
through ``__afl_guarded_call_timeout`` (modeled by ``shim_guard``); any other
gets SIGALRM + siglongjmp, and the handler defers while the pc is in a
runtime (libc / libasan / vDSO), at most ``LIBC_DEFER_TICKS`` times, and
while the thread owns a stdio FILE lock, at most ``STDIO_DEFER_TICKS`` times.
A jump with a lock held leaves it held: the next allocation, or another
thread's use of that FILE, waits forever.

    python tools/tla_extract.py loader_direct --check [--c-drift]

``_rt`` is the environment's pc (inside a runtime or not); ``_lock`` a runtime
lock the target holds there; ``_blocked`` a blocking syscall there (no lock,
jumps at once); ``_fast`` the pc on a fast syscall's instruction (mmap, madvise)
under that lock, which looks like a restarted wait but defers (``parks``);
``_stdio`` a FILE lock, wherever the pc is. Both caps are 1,
standing in for 4096 and 1000, so the 4-call bound reaches them. Residual by
design: past a cap (CPU-bound in libc, a FILE lock never released) it jumps.
"""

from typing import Any

from fuzzer_tool.core import tla


class _Jump(Exception):
    """siglongjmp(timeout_jmp, 1)."""


_B = tla.Kind.BOOL


@tla.machine(
    state={
        "_guard": _B,  # target_guard != NULL (shim-built target)
        "_in_call": _B,  # run_direct is inside target_fn
        "_armed": _B,  # ITIMER_REAL armed
        "_rt": _B,  # interrupted pc inside a runtime span
        "_lock": _B,  # a runtime lock is held by the target
        "_blocked": _B,  # pc parked in a blocking syscall inside the runtime
        "_fast": _B,  # pc on a fast syscall insn under the lock (not parks(nr))
        "_stdio": _B,  # the thread owns a stdio FILE lock (holds_stdio_lock)
        "_deferred": tla.Kind.INT,  # libc_deferred
        "_sdeferred": tla.Kind.INT,  # stdio_deferred
        "_leaked": _B,  # ghost: a jump left a runtime lock held
    },
    invariants={
        # A jump must not leave a runtime lock held (unless the cap ran out).
        "NoLeakedLock": "not self._leaked",
        # Between calls the timer is disarmed: a late SIGALRM would kill the loader.
        "NoArmedIdle": "self._in_call or not self._armed",
        # Deferral is bounded: a hang inside libc still ends (cap = LIBC_DEFER_TICKS).
        "DeferBounded": "self._deferred <= 1",
        # A FILE lock never released still ends (cap = STDIO_DEFER_TICKS).
        "StdioDeferBounded": "self._sdeferred <= 1",
        # A runtime lock is only held in runtime code, never parked in a wait.
        "LockInRuntime": "(self._rt and not self._blocked) or not self._lock",
        # A fast syscall's pc only shows up under the runtime lock (ASAN's region mutex).
        "FastUnderLock": "self._lock or not self._fast",
    },
    init=tla.Init.ASSUMED,
)
class LoaderDirect:
    """run_direct over one target call; the environment moves the pc."""

    def __init__(self) -> None:
        self._guard = False

    @tla.opaque(True, False)
    def _choose(self) -> bool:
        """An environment choice."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    @tla.entry(tla.Phase.SETUP)
    def start(self) -> bool:
        """setup_dlopen: dlsym(__afl_guarded_call_timeout)."""
        if self._choose():
            self._guard = True
        return True

    @tla.entry(tla.Phase.CALL, requires="not self._in_call")
    def call(self) -> None:
        """run_direct up to target_fn: the guard path never touches SIGALRM."""
        if self._guard:
            return
        self._deferred = 0
        self._sdeferred = 0
        self._armed = True
        self._in_call = True

    @tla.entry(tla.Phase.CALL, requires="self._in_call and not self._rt")
    def enter_rt(self) -> None:
        """The target calls into libc / libasan: takes a lock there, or blocks."""
        self._rt = True
        if self._choose():
            self._lock = True
            if self._choose():
                self._fast = True  # about to issue mmap / madvise under the lock
        elif self._choose():
            self._blocked = True

    @tla.entry(tla.Phase.CALL, requires="self._in_call and self._rt")
    def leave_rt(self) -> None:
        """The runtime call returns; its lock is released."""
        self._lock = False
        self._blocked = False
        self._fast = False
        self._rt = False

    @tla.entry(tla.Phase.CALL, requires="self._in_call and not self._stdio")
    def lock_file(self) -> None:
        """flockfile, or a stdio call taking the FILE lock."""
        self._stdio = True

    @tla.entry(tla.Phase.CALL, requires="self._in_call and self._stdio and not self._rt")
    def unlock_file(self) -> None:
        """funlockfile."""
        self._stdio = False

    @tla.entry(tla.Phase.CALL, requires="self._in_call and not self._rt and not self._stdio")
    def ret(self) -> None:
        """target_fn returned: disarm_timeout."""
        self._armed = False
        self._in_call = False

    @tla.entry(tla.Phase.CALL, requires="self._in_call and self._armed")
    def tick(self) -> None:
        """SIGALRM: timeout_handler, landing at the sigsetjmp on a jump."""
        try:
            self._handler()
        except _Jump:
            self._land()

    def _handler(self) -> None:
        """timeout_handler -> defer_tick: FILE lock first, then the runtime pc."""
        if self._stdio:
            if self._sdeferred < 1:  # STDIO_DEFER_TICKS
                self._sdeferred += 1  # ++stdio_deferred; setitimer(STDIO_TICK_US)
                return
            raise _Jump()
        if self._rt and not self._blocked and self._deferred < 1:  # LIBC_DEFER_TICKS
            self._deferred += 1  # ++libc_deferred; setitimer(FAST_TICK_US)
            return
        raise _Jump()

    def _land(self) -> None:
        """run_direct's else branch: rc = -1. A held lock stays held."""
        if self._lock and self._deferred < 1:  # held, and not the cap's residual
            self._leaked = True
        if self._stdio and self._sdeferred < 1:
            self._leaked = True
        self._lock = False
        self._blocked = False
        self._fast = False
        self._stdio = False
        self._rt = False
        self._armed = False  # the one-shot timer fired and was not re-armed
        self._in_call = False


# ── C drift (tools/c_frontend.py) ──────────────────────────────────
# python tools/tla_extract.py loader_direct --c-drift

C_SOURCE = "src/fuzzer_tool/adapters/fuzz_loader.c"
C_VARS = {"libc_deferred", "stdio_deferred", "target_guard"}
C_CALLS = {
    "in_runtime",
    "blocked_in_syscall",
    "holds_stdio_lock",
    "defer_tick",
    "siglongjmp",
    "map_runtime_spans",
}
_S, _C = "set", "call"
# function -> (effects, modeled?). Not modeled: the fork/exec path, which kills
# its child instead of jumping.
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "timeout_handler": ({(_C, "defer_tick"), (_C, "siglongjmp")}, True),
    "defer_tick": (
        {
            (_C, "holds_stdio_lock"),
            (_S, "stdio_deferred"),
            (_C, "in_runtime"),
            (_C, "blocked_in_syscall"),
            (_S, "libc_deferred"),
        },
        True,
    ),
    "run_direct": ({(_S, "libc_deferred"), (_S, "stdio_deferred")}, True),
    "setup_dlopen": ({(_S, "target_guard"), (_C, "map_runtime_spans")}, True),
}


def check_c(parsed: Any) -> list[str]:
    """Drift between the model and the parsed C; empty when they agree."""
    bad: list[str] = []
    seen: set[str] = set()
    for name, defs in parsed.functions.items():
        for d in defs:
            eff = {(e.kind, e.name) for e in parsed.effects(d, C_VARS, C_CALLS)}
            if not eff:
                continue
            seen.add(name)
            if name not in C_EFFECTS:
                bad.append(
                    f"{name}: new function touches {sorted(eff)}; model it or list it in C_EFFECTS"
                )
            elif eff != C_EFFECTS[name][0]:
                want = C_EFFECTS[name][0]
                bad.append(f"{name}: effects changed, +{sorted(eff - want)} -{sorted(want - eff)}")
    bad += [f"{n}: in C_EFFECTS but gone or effect-free" for n in C_EFFECTS if n not in seen]
    bad += _defer_before_jump(parsed)
    bad += _stdio_first(parsed)
    return bad


def _stdio_first(parsed: Any) -> list[str]:
    """defer_tick checks the FILE lock before the runtime pc (``_handler``'s order)."""
    defs = parsed.functions.get("defer_tick")
    if not defs:
        return []
    stdio = parsed.calls_of(defs[0], "holds_stdio_lock")
    rt = parsed.calls_of(defs[0], "in_runtime")
    if not stdio or not rt or stdio[0].start_byte > rt[0].start_byte:
        return ["defer_tick: holds_stdio_lock() no longer checked before the runtime pc"]
    return []


def _defer_before_jump(parsed: Any) -> list[str]:
    """timeout_handler returns on defer_tick() before its siglongjmp (``_handler``)."""
    defs = parsed.functions.get("timeout_handler")
    if not defs:
        return ["timeout_handler: gone"]
    jumps = parsed.calls_of(defs[0], "siglongjmp")
    checks = parsed.calls_of(defs[0], "defer_tick")
    if not jumps or not checks or checks[0].start_byte > jumps[0].start_byte:
        return ["timeout_handler: no defer_tick() deferral before the siglongjmp"]
    return []
