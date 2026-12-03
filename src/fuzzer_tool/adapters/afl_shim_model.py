"""Hand model of afl_shim.c's guard frame, as a ``@tla.machine`` class.

afl_shim.c is C; ``tools/tla_extract.py`` compiles Python. This class is a
line-by-line transliteration of the control flow of ``__afl_guard_run``,
``__afl_crash_handler``, ``__afl_guard_escape`` and ``__afl_guard_atfork_child``
(siglongjmp = a raised ``_Jump``; the sigsetjmp landing = its ``except``).
It is never imported at runtime; it exists so TLC can explore the interleavings
of crash / exit / fork / nesting that input fuzzing of the shim cannot reach
(see docs/handover/handover_afl_shim_fuzz_2026-11-24.md, "Not covered").

    python tools/tla_extract.py shim_guard --check

Keep it in step with the C by hand: each method names the C function it mirrors.
Not modeled: the tick/timer deferral, the LTL sink, the symbolizer unwind and
cmplog locks; ``_timed`` is only the flag the crash handler clears.
"""

from collections.abc import Iterator
from typing import Any

from fuzzer_tool.core import tla


class _Jump(Exception):
    """siglongjmp(*__afl_guard_jmp, code)."""


@tla.machine(
    state={
        "_jmp": tla.Kind.BOOL,  # __afl_guard_jmp != NULL (innermost frame on this stack)
        "_active": tla.Kind.BOOL,  # a guarded call is on the stack (ghost: _jmp must imply it)
        "_live": tla.Kind.BOOL,  # __afl_handlers_live
        "_timed": tla.Kind.BOOL,  # __afl_guard_timed
        "_in_entry": tla.Kind.BOOL,  # ghost: the guarded entry is running
        "_handed_back": tla.Kind.BOOL,  # ghost: the handler gave a signal back to its old owner
    },
    invariants={
        # A frame pointer outlives its call -> a later fault resumes a dead frame.
        "NoDeadFrame": "(not self._jmp) or self._active",
        # Between calls nothing is guarded: every escape path must have unwound.
        "UnwoundBetweenCalls": "self._in_entry or (not self._jmp and not self._timed)",
        # While the entry runs the dispositions are ours, unless the handler handed a signal
        # back (a fault on a worker thread or vfork child, or a stray kill). That leaves the
        # frame unguarded until the next guarded call: the documented "known false positive"
        # in __afl_crash_handler. Without the ghost, TLC finds it in 3 steps.
        "HandlersLiveInFrame": "(not self._in_entry) or self._live or self._handed_back",
    },
    init=tla.Init.ASSUMED,
)
class ShimGuard:
    """Outermost-frame model; ``_on_owner`` is the environment's choice of faulting thread."""

    def __init__(self) -> None:
        self._jmp = False
        self._active = False
        self._live = False
        self._timed = False
        self._in_entry = False
        self._handed_back = False

    @tla.opaque(True, False)
    def _on_owner(self) -> bool:
        """__afl_guard_mine(): the faulting thread owns the frame (not a worker / vfork child)."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    def _crash_handler(self) -> None:
        """__afl_crash_handler: jump to the frame, or hand the dispositions back."""
        if self._jmp and self._on_owner():
            self._timed = False
            raise _Jump()
        # Not ours to recover (__afl_restore_crash_handlers).
        self._live = False
        self._handed_back = True

    def _guard_escape(self) -> None:
        """__afl_guard_escape: exit()/_exit() inside the guard leaves through it."""
        if self._jmp:
            if not self._on_owner():
                return
            raise _Jump()

    def _land(self) -> None:
        """The sigsetjmp landing in __afl_guard_run after a siglongjmp: unwind the frame."""
        self._jmp = False
        self._timed = False
        self._in_entry = False
        self._active = False
        self._handed_back = False

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def begin(self) -> None:
        """__afl_guard_run up to ``entry(data, size)``: install, push the frame."""
        if not self._live:
            self._live = True  # __afl_install_crash_handlers
        self._active = True
        self._jmp = True
        self._in_entry = True

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def tick(self) -> None:
        """A timed call: __afl_guard_timed is set for the frame."""
        self._timed = True

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def crash(self) -> None:
        """A guard signal while the entry runs; may land on a worker thread or a vfork child."""
        try:
            self._crash_handler()
        except _Jump:
            self._land()

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def exit_call(self) -> None:
        """exit()/_exit() inside the entry."""
        try:
            self._guard_escape()
        except _Jump:
            self._land()

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def end(self) -> None:
        """The entry returned: pop the frame."""
        self._land()

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def stray_signal(self) -> None:
        """A guard signal in the host with no guarded call running."""
        self._crash_handler()

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def health_check(self) -> None:
        """__afl_check_crash_handlers: take displaced dispositions again between calls."""
        self._live = True


# ── Drift check against the C (tools/c_frontend.py, tree-sitter-c) ──────────
# python tools/tla_extract.py shim_guard --c-drift
#
# The model is hand-written, so this is what keeps it honest: every C function that
# writes the guard globals or calls the jump/handler primitives must be listed here,
# with exactly the effects the model was built from, and a few orderings the model's
# branches depend on must still hold. A new writer of __afl_guard_jmp, a dropped
# ``__afl_guard_timed = 0`` or a removed owner check fails the check.

C_SOURCE = "src/fuzzer_tool/adapters/afl_shim.c"
C_VARS = {"__afl_guard_jmp", "__afl_guard_timed", "__afl_handlers_live", "__afl_guard_tid"}
C_CALLS = {
    "siglongjmp",
    "__afl_guard_mine",
    "__afl_restore_crash_handlers",
    "__afl_install_crash_handlers",
}
_S, _C = "set", "call"
# function -> (effects, modeled?). Unmodeled entries are known gaps, listed so a new
# one cannot appear unnoticed.
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "__afl_guard_run": (
        {
            (_C, "__afl_install_crash_handlers"),
            (_S, "__afl_guard_tid"),
            (_S, "__afl_guard_timed"),
            (_S, "__afl_guard_jmp"),
            # a worker exit pending past entry(): jumps to the landing, same as ``end``
            (_C, "siglongjmp"),
        },
        True,
    ),
    "__afl_crash_handler": (
        {
            (_C, "siglongjmp"),
            (_C, "__afl_guard_mine"),
            (_S, "__afl_guard_timed"),
            (_C, "__afl_restore_crash_handlers"),
        },
        True,
    ),
    "__afl_guard_escape": ({(_C, "__afl_guard_mine"), (_C, "siglongjmp")}, True),
    "__afl_install_crash_handlers": ({(_S, "__afl_handlers_live")}, True),
    "__afl_restore_crash_handlers": ({(_S, "__afl_handlers_live")}, True),
    "__afl_check_crash_handlers": ({(_S, "__afl_handlers_live")}, True),
    # not modeled: fork child, worker exit signal, timeout tick, abort paths, preload init
    "__afl_guard_atfork_child": (
        {(_S, "__afl_guard_jmp"), (_S, "__afl_guard_tid"), (_S, "__afl_guard_timed")},
        False,
    ),
    "__afl_exit_handler": ({(_S, "__afl_guard_timed"), (_C, "siglongjmp")}, False),
    "__afl_timeout_handler": ({(_C, "siglongjmp")}, False),
    "__afl_take_crash_handlers": ({(_S, "__afl_handlers_live")}, False),
    "__afl_abort_guarded": ({(_C, "__afl_guard_mine")}, False),
    "__afl_abort_to_guard": ({(_C, "__afl_install_crash_handlers")}, False),
    "__afl_auto_init": ({(_C, "__afl_install_crash_handlers")}, False),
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
            if parsed.errors_in(d) and name in C_EFFECTS and C_EFFECTS[name][1]:
                bad.append(f"{name}: modeled function no longer parses cleanly")
    bad += [f"{n}: in C_EFFECTS but gone or effect-free" for n in C_EFFECTS if n not in seen]

    def fn(name: str) -> Any:
        defs = parsed.functions.get(name)
        return defs[0] if defs else None

    # crash handler: the jump needs a frame AND the owner thread, and the timed flag is
    # cleared before it (model: the frame-and-owner branch of _crash_handler).
    ch = fn("__afl_crash_handler")
    if ch is not None:
        jumps = [
            c
            for c in parsed.calls_of(ch, "siglongjmp")
            if any("__afl_guard_mine" in g for g in parsed.guard_conditions(c))
        ]
        if len(jumps) != 1:
            bad.append("__afl_crash_handler: no siglongjmp guarded by __afl_guard_mine()")
        else:
            conds = " ".join(parsed.guard_conditions(jumps[0]))
            if "jb" not in conds:
                bad.append("__afl_crash_handler: jump no longer guarded by a frame check")
            line = jumps[0].start_point[0] + 1
            clears = [
                e.line
                for e in parsed.effects(ch, {"__afl_guard_timed"}, set())
                if e.line < line and e.kind == "set"
            ]
            if not clears:
                bad.append("__afl_crash_handler: __afl_guard_timed not cleared before the jump")
        restore = parsed.calls_of(ch, "__afl_restore_crash_handlers")
        again = parsed.calls_of(ch, "raise")
        if not restore or not again or restore[0].start_byte > again[0].start_byte:
            bad.append("__afl_crash_handler: hand-back (restore, then raise) changed")
    # guard escape: a non-owner (vfork child) returns instead of jumping.
    ge = fn("__afl_guard_escape")
    if ge is not None:
        stack, early = [ge], False
        while stack:
            n = stack.pop()
            stack.extend(n.children)
            if n.type == "if_statement":
                c = n.child_by_field_name("condition")
                if c is not None and "!__afl_guard_mine" in parsed.text(c).replace(" ", ""):
                    early |= any(x.type == "return_statement" for x in _walk(n))
        if not early:
            bad.append("__afl_guard_escape: owner check no longer returns early")
    # guard run: handlers are (re)installed before the frame is pushed; the frame
    # pointer is set once and restored on both the return and the landing path.
    gr = fn("__afl_guard_run")
    if gr is not None:
        inst = parsed.calls_of(gr, "__afl_install_crash_handlers")
        sets = [e for e in parsed.effects(gr, {"__afl_guard_jmp"}, set())]
        if not inst or not sets or inst[0].start_point[0] + 1 > sets[0].line:
            bad.append("__afl_guard_run: handlers no longer installed before the frame is pushed")
        if len(sets) != 3:
            bad.append(
                f"__afl_guard_run: __afl_guard_jmp written {len(sets)}x, model assumes 3 (push, return, landing)"
            )
    return bad


def _walk(node: Any) -> Iterator[Any]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)
