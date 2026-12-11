"""Hand model of afl_shim.c's guard timer tick, as a ``@tla.machine`` class.

``__afl_timeout_handler`` runs per tick once a timed call has spent its budget.
Before jumping it defers while the guarded thread owns a stdio FILE lock
(``__afl_stdio_defer``, capped by STDIO_DEFER_US), then while the pc is in a
runtime (``__afl_libc_defer``, capped by LIBC_DEFER_TICKS; a pc parked in one
syscall jumps after BLOCKED_TICKS). A jump with a lock held leaves it held.
A crash or exit on the owner (``__afl_crash_handler`` / ``__afl_guard_escape``)
jumps untimed: ticks that arrive in its landing, before the frame pops, return.

    python tools/tla_extract.py shim_timer --check [--c-drift]

Every tick here is past the budget (earlier ticks return). Caps are 1, so the
4-call bound reaches them. Not modeled: the ASAN-report and private-heap
deferrals, the fast-tick period, the epoch reset.
"""

from typing import Any

from fuzzer_tool.core import tla


class _Jump(Exception):
    """siglongjmp(*jb, __AFL_JMP_TIMEOUT)."""


_B = tla.Kind.BOOL
_I = tla.Kind.INT


@tla.machine(
    state={
        "_in_call": _B,  # a timed guarded call is running, budget spent
        "_rt": _B,  # interrupted pc inside a runtime span
        "_lock": _B,  # a runtime lock held there
        "_blocked": _B,  # pc parked in a blocking syscall there
        "_stdio": _B,  # the thread owns a stdio FILE lock (__afl_stdio_held)
        "_deferred": _I,  # __afl_tick_deferred
        "_parked": _I,  # __afl_tick_parked
        "_sdeferred": _I,  # __afl_tick_stdio
        "_timed": _B,  # __afl_guard_timed
        "_landing": _B,  # a crash/exit landing runs, frame not popped yet
        "_leaked": _B,  # ghost: a jump left a lock held
        "_relabeled": _B,  # ghost: a tick turned a crash/exit landing into a timeout
    },
    invariants={
        # A jump must not leave a lock held (unless its cap ran out).
        "NoLeakedLock": "not self._leaked",
        # A FILE lock never released still ends (cap = STDIO_DEFER_US).
        "StdioDeferBounded": "self._sdeferred <= 1",
        # A hang inside libc still ends (cap = LIBC_DEFER_TICKS).
        "DeferBounded": "self._deferred <= 1",
        # A runtime lock is only held in runtime code, never parked in a wait.
        "LockInRuntime": "(self._rt and not self._blocked) or not self._lock",
        # A crash or exit ends as itself, whenever a tick lands in its landing.
        "EscapeStaysEscape": "not self._relabeled",
    },
    init=tla.Init.ASSUMED,
)
class ShimTimer:
    """One timed guarded call past its budget; the environment moves the pc."""

    def __init__(self) -> None:
        self._in_call = False

    @tla.opaque(True, False)
    def _choose(self) -> bool:
        """An environment choice."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    @tla.entry(tla.Phase.CALL, requires="not self._in_call")
    def begin(self) -> None:
        """__afl_guard_run starts a timed call (epoch bump resets the counters)."""
        self._deferred = 0
        self._parked = 0
        self._sdeferred = 0
        self._landing = False  # the host calls again only once the landing popped
        self._timed = True
        self._in_call = True

    @tla.entry(tla.Phase.CALL, requires="self._in_call and not self._rt")
    def enter_rt(self) -> None:
        """The target calls into libc / libasan: takes a lock there, or blocks."""
        self._rt = True
        if self._choose():
            self._lock = True
        elif self._choose():
            self._blocked = True

    @tla.entry(tla.Phase.CALL, requires="self._in_call and self._rt")
    def leave_rt(self) -> None:
        """The runtime call returns; its lock is released."""
        self._lock = False
        self._blocked = False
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
        """The entry returned."""
        self._in_call = False

    @tla.entry(tla.Phase.CALL, requires="self._in_call")
    def escape(self) -> None:
        """__afl_crash_handler / __afl_guard_escape on the owner: jump untimed to the landing.

        The entry is gone (``_in_call`` off); the frame stays live until ``land_pop``."""
        self._timed = False
        self._lock = False
        self._blocked = False
        self._stdio = False
        self._rt = False
        self._in_call = False
        self._landing = True

    @tla.entry(tla.Phase.CALL, requires="self._landing")
    def landing_tick(self) -> None:
        """A tick in the crash/exit landing, before __afl_tick_slow: the frame is still live."""
        try:
            self._handler()
        except _Jump:
            self._relabeled = True

    @tla.entry(tla.Phase.CALL, requires="self._landing")
    def land_pop(self) -> None:
        """The crash/exit landing reaches __afl_tick_slow and pops the frame."""
        self._landing = False

    @tla.entry(tla.Phase.CALL, requires="self._in_call")
    def tick(self) -> None:
        """A tick past the budget: __afl_timeout_handler, landing in __afl_guard_run."""
        try:
            self._handler()
        except _Jump:
            self._land()

    def _handler(self) -> None:
        """__afl_stdio_defer, then __afl_libc_defer, then the jump."""
        if not self._timed:
            return
        if self._stdio and self._sdeferred < 1:  # STDIO_DEFER_US / period
            self._sdeferred += 1
            return
        if self._rt and self._deferred < 1:  # LIBC_DEFER_TICKS
            self._deferred += 1
            if self._blocked:
                self._parked += 1  # same pc on a syscall
            if not self._blocked or self._parked < 1:  # BLOCKED_TICKS
                return
        raise _Jump()

    def _land(self) -> None:
        """The sigsetjmp landing: the call ends, a held lock stays held."""
        if self._lock and self._deferred < 1:  # held, not the cap's residual
            self._leaked = True
        if self._stdio and self._sdeferred < 1:
            self._leaked = True
        self._lock = False
        self._blocked = False
        self._stdio = False
        self._rt = False
        self._in_call = False


# ── C drift (tools/c_frontend.py) ──────────────────────────────────
# python tools/tla_extract.py shim_timer --c-drift

C_SOURCE = "src/fuzzer_tool/adapters/afl_shim.c"
C_VARS = {"__afl_tick_stdio", "__afl_tick_deferred", "__afl_tick_parked", "__afl_guard_timed"}
C_CALLS = {"__afl_stdio_held", "__afl_stdio_defer", "__afl_libc_defer", "siglongjmp"}
_S, _C = "set", "call"
# function -> (effects, modeled?). Not modeled: the worker exit hand-off, fork.
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "__afl_timeout_handler": (
        {
            (_C, "__afl_stdio_defer"),
            (_C, "__afl_libc_defer"),
            (_C, "siglongjmp"),
            (_S, "__afl_tick_stdio"),
            (_S, "__afl_tick_deferred"),
            (_S, "__afl_tick_parked"),
        },
        True,
    ),
    "__afl_stdio_defer": ({(_C, "__afl_stdio_held"), (_S, "__afl_tick_stdio")}, True),
    "__afl_libc_defer": ({(_S, "__afl_tick_deferred"), (_S, "__afl_tick_parked")}, True),
    # escape: the untimed jump; the landing's ticks return (EscapeStaysEscape).
    "__afl_guard_escape": ({(_S, "__afl_guard_timed"), (_C, "siglongjmp")}, True),
    "__afl_crash_handler": ({(_S, "__afl_guard_timed"), (_C, "siglongjmp")}, True),
    "__afl_exit_handler": ({(_S, "__afl_guard_timed"), (_C, "siglongjmp")}, False),
    "__afl_guard_run": ({(_S, "__afl_guard_timed"), (_C, "siglongjmp")}, False),  # late worker exit
    "__afl_guard_atfork_child": ({(_S, "__afl_guard_timed")}, False),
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
    bad += _handler_order(parsed)
    return bad


def _handler_order(parsed: Any) -> list[str]:
    """The handler asks stdio, then libc, before its jump (``_handler``'s order)."""
    defs = parsed.functions.get("__afl_timeout_handler")
    if not defs:
        return ["__afl_timeout_handler: gone"]
    at = [_first(parsed.calls_of(defs[0], f)) for f in _ORDER]
    if None in at or at != sorted(at):  # type: ignore[type-var]
        return ["__afl_timeout_handler: stdio -> libc -> siglongjmp order changed"]
    return []


_ORDER = ("__afl_stdio_defer", "__afl_libc_defer", "siglongjmp")


def _first(calls: list[Any]) -> int | None:
    return calls[0].start_byte if calls else None
