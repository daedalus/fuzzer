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

    def __init__(self):
        self._jmp = False
        self._active = False
        self._live = False
        self._timed = False
        self._in_entry = False
        self._handed_back = False

    @tla.opaque(True, False)
    def _on_owner(self):
        """__afl_guard_mine(): the faulting thread owns the frame (not a worker / vfork child)."""

    def _crash_handler(self):
        """__afl_crash_handler: jump to the frame, or hand the dispositions back."""
        if self._jmp and self._on_owner():
            self._timed = False
            raise _Jump()
        # Not ours to recover (__afl_restore_crash_handlers).
        self._live = False
        self._handed_back = True

    def _guard_escape(self):
        """__afl_guard_escape: exit()/_exit() inside the guard leaves through it."""
        if self._jmp:
            if not self._on_owner():
                return
            raise _Jump()

    def _land(self):
        """The sigsetjmp landing in __afl_guard_run after a siglongjmp: unwind the frame."""
        self._jmp = False
        self._timed = False
        self._in_entry = False
        self._active = False
        self._handed_back = False

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def begin(self):
        """__afl_guard_run up to ``entry(data, size)``: install, push the frame."""
        if not self._live:
            self._live = True  # __afl_install_crash_handlers
        self._active = True
        self._jmp = True
        self._in_entry = True

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def tick(self):
        """A timed call: __afl_guard_timed is set for the frame."""
        self._timed = True

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def crash(self):
        """A guard signal while the entry runs; may land on a worker thread or a vfork child."""
        try:
            self._crash_handler()
        except _Jump:
            self._land()

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def exit_call(self):
        """exit()/_exit() inside the entry."""
        try:
            self._guard_escape()
        except _Jump:
            self._land()

    @tla.entry(tla.Phase.CALL, requires="self._in_entry")
    def end(self):
        """The entry returned: pop the frame."""
        self._land()

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def stray_signal(self):
        """A guard signal in the host with no guarded call running."""
        self._crash_handler()

    @tla.entry(tla.Phase.CALL, requires="not self._active")
    def health_check(self):
        """__afl_check_crash_handlers: take displaced dispositions again between calls."""
        self._live = True
