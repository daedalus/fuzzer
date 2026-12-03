"""Hand model of gstreamer_read.c's per-call ownership, as a ``@tla.machine`` class.

One ``call`` entry is one ``fuzz_gstreamer`` execution (size >= 8, init done by
the constructor). ``self._step()`` marks every point where the call may be
abandoned (crash, exit or timeout jump through the shim guard or fuzz_loader's
SIGALRM longjmp); TLC explores a jump at each one.

    python tools/tla_extract.py gstreamer_read --check [--c-drift]

Objects one call creates: the demuxer (local), parsers (g_parser_els) and drop
sinks (g_sinks). One parser and up to two sinks stand for the 16 / 64 caps
(``_MAX_P``/``_MAX_S``). A jumped call's objects are leaked on purpose: they may
sit under locks its stack held, or mid-update inside the demuxer, so the next
call only drops the slots (``_stale`` objects are never touched again).

GLib allocates through libc, so the private heap reclaims none of these.
Process-wide locks a jump could leave held, so every later call blocks:

    GLib (signal, type, param-spec pool)  shared library: the shim's tick
                                          defers there (``_glib``, no jump)
    GStreamer's own mutexes (registry,    linked in, target code: a jump
    gstinfo.c funcptr table, TAG_LOCK)    may land inside (``_locked``);
                                          --wrap'd g_mutex_* ledger them,
                                          and the next call finds
                                          ``g_in_exec`` still set and
                                          unlocks the ledger

Residual: GRWLock / GRecMutex (not ledgered), ledger overflow past 64 held,
and a CPU-bound loop inside GLib past the shim's defer cap. Not modeled: caps / event
refcounts, IJON, log depth (reset per call).
"""

from fuzzer_tool.core import tla


class _Jump(Exception):
    """The guard (or loader) jumped out of fuzz_gstreamer."""


_B = tla.Kind.BOOL
_I = tla.Kind.INT
_MAX_P = 1  # FUZZ_GST_MAX_PARSERS
_MAX_S = 2  # FUZZ_GST_MAX_SINKS


@tla.machine(
    state={
        "_np": _I,  # g_n_parsers
        "_ns": _I,  # g_n_sinks
        "_par_live": _B,  # the slotted parser is alive
        "_snk_live": _B,  # the slotted sinks are alive
        "_stale": _B,  # the slots hold a jumped call's objects
        "_dmx": _B,  # this call's demuxer is alive
        "_linked": _B,  # its pads are peered to our parser / sink pads
        "_in_exec": _B,  # g_in_exec
        "_reg": _B,  # a linked-in mutex is held
        "_rec": _B,  # the ledger has its entry
        "_dfree": _B,  # ghost: an unref of a freed object
        "_uaf": _B,  # ghost: a dispose touched a freed peer
        "_touch": _B,  # ghost: a jumped call's object was touched
        "_wedged": _B,  # ghost: a call blocked on a lock a jumped call held
        "_stray": _B,  # ghost: g_mutex_unlock on a free mutex (GLib aborts)
    },
    invariants={
        "NoDoubleFree": "not self._dfree",
        "NoUseAfterFree": "not self._uaf",
        # A jumped call's objects may be mid-update or locked: leak, never touch.
        "NoTouchAbandoned": "not self._touch",
        # Per-exec caps hold: a 500-track file must not grow memory.
        "SlotsBounded": f"self._np <= {_MAX_P} and self._ns <= {_MAX_S}",
        # A call never waits on a process-wide lock a jumped call left held.
        "NoWedge": "not self._wedged",
        # A held linked-in mutex is always in the ledger, so repair finds it.
        "HeldRecorded": "self._rec or not self._reg",
        # Repair never unlocks a free mutex: GLib aborts, a false crash.
        "NoStrayUnlock": "not self._stray",
    },
    init=tla.Init.ASSUMED,
)
class GstreamerRead:
    """fuzz_gstreamer() over its slot globals; the environment picks faults."""

    def __init__(self) -> None:
        self._np = 0
        self._ns = 0
        self._reg = False
        self._rec = False
        self._in_exec = False

    @tla.opaque(True, False)
    def _fault(self) -> bool:
        """The call is abandoned here."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    @tla.opaque(True, False)
    def _ok(self) -> bool:
        """A GStreamer call succeeds / the environment says yes."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    def _step(self) -> None:
        if self._fault():
            raise _Jump()

    def _glib(self) -> None:
        """A GLib call taking a GLib lock: the shim defers, so no jump inside."""

    def _locked(self) -> None:
        """A linked-in mutex section through the wrappers (target code: may jump)."""
        if self._reg:
            self._wedged = True  # g_mutex_lock on a lock nobody will release
        self._rec = True  # held_push
        self._step()
        self._reg = True  # __real_g_mutex_lock
        self._step()  # the critical section
        self._reg = False  # __real_g_mutex_unlock
        self._step()
        self._rec = False  # held_drop

    # ── owned objects ────────────────────────────────────────────────

    def _drop_sink(self) -> bool:
        """drop_sink: NULL once the cap is hit."""
        if self._ns >= 2:  # _MAX_S
            return False
        self._step()  # gst_pad_new + ref_sink
        if self._stale:
            self._touch = True
        self._ns += 1
        self._snk_live = True
        return True

    def _parser_sink(self) -> bool:
        """parser_sink: a running parser feeding a drop sink, or none."""
        if self._np >= 1 or self._ns >= 2:  # _MAX_P, _MAX_S
            return False
        self._glib()  # parser_for: factory filter + create (GType, signals)
        if not self._ok():
            return False
        if self._stale:
            self._touch = True
        self._np += 1
        self._par_live = True
        self._drop_sink()
        self._step()  # link + set PLAYING
        return True

    def _pad_added(self) -> None:
        """on_pad_added: parser if one fits, else a drop sink."""
        if self._parser_sink() or self._drop_sink():
            self._linked = True

    def _release_owned(self) -> None:
        """Parsers first (their dispose unlinks from our sinks), then sinks."""
        if self._stale:
            self._touch = True
        if self._np > 0:
            self._step()
            if not self._par_live:
                self._dfree = True
            if not self._snk_live:
                self._uaf = True  # parser dispose unlinks its src from a sink
            self._par_live = False
        if self._ns > 0:
            self._step()
            if not self._snk_live:
                self._dfree = True
            self._snk_live = False
        self._np = 0
        self._ns = 0

    def _free_demux(self) -> None:
        """gst_object_unref(demux): dispose unlinks its pads from our pads."""
        if self._linked and not self._par_live and not self._snk_live:
            self._uaf = True
        self._linked = False
        self._dmx = False

    # ── gstreamer_read.c ─────────────────────────────────────────────

    def _repair(self) -> None:
        """repair_locks: unlock every ledger entry; one thread, so all are ours.

        An entry may name a free mutex (a jump inside a wrapper's window)."""
        if self._rec:
            self._reg = True  # __real_g_mutex_trylock: held either way
            if not self._reg:
                self._stray = True  # __real_g_mutex_unlock on a free mutex
            self._reg = False
            self._rec = False

    def _body(self) -> None:
        if self._np > 0 or self._ns > 0:  # leftovers: drop the slots only
            self._np = 0
            self._ns = 0
            self._stale = False

        self._locked()  # typefind: the registry's factory list
        self._locked()  # gst_element_factory_make: registry, gstinfo funcptr table
        if not self._ok():
            return
        self._dmx = True
        self._linked = False
        self._glib()  # g_signal_connect
        self._step()  # src pad, link
        if not self._ok():
            self._free_demux()
            return

        if self._ok():  # static src pad
            self._pad_added()
        self._step()  # PLAYING, sticky events
        self._step()  # push: demuxer parsing
        if self._ok():
            self._pad_added()
        self._glib()  # push: caps, notify signals
        if self._ok():
            self._pad_added()
        self._step()  # drain, EOS

        self._step()  # set NULL; unref dsink, src
        self._free_demux()
        self._release_owned()

    @tla.entry(tla.Phase.CALL)
    def call(self) -> None:
        """fuzz_gstreamer(buf, size >= 8): fuzz_gst_exec between g_in_exec marks."""
        if self._in_exec:
            self._repair()
        self._in_exec = True
        try:
            self._body()
        except _Jump:
            self._jumped()
            return
        self._in_exec = False

    def _jumped(self) -> None:
        """Everything this call built leaks; a held registry lock stays held."""
        self._dmx = False
        if self._np > 0 or self._ns > 0:
            self._stale = True


# ── C drift (tools/c_frontend.py) ──────────────────────────────────

C_SOURCE = "targets/gstreamer_read.c"
C_VARS = {"g_n_parsers", "g_n_sinks", "g_in_exec"}  # slot arrays: element stores untracked
C_CALLS = {
    "release_owned",
    "drop_sink",
    "parser_sink",
    "on_pad_added",
    "repair_locks",
    "fuzz_gst_exec",
    "held_push",
    "held_drop",
    "__real_g_mutex_lock",
    "__real_g_mutex_trylock",
    "__real_g_mutex_unlock",
}
_S, _C = "set", "call"
# function -> (effects, modeled?).
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "fuzz_gstreamer": (
        {(_S, "g_in_exec"), (_C, "repair_locks"), (_C, "fuzz_gst_exec")},
        True,
    ),
    "fuzz_gst_exec": (
        {(_S, "g_n_parsers"), (_S, "g_n_sinks"), (_C, "on_pad_added"), (_C, "release_owned")},
        True,
    ),
    "repair_locks": ({(_C, "__real_g_mutex_trylock"), (_C, "__real_g_mutex_unlock")}, True),
    "__wrap_g_mutex_lock": ({(_C, "held_push"), (_C, "__real_g_mutex_lock")}, True),
    "__wrap_g_mutex_trylock": (
        {(_C, "held_push"), (_C, "__real_g_mutex_trylock"), (_C, "held_drop")},
        True,
    ),
    "__wrap_g_mutex_unlock": ({(_C, "__real_g_mutex_unlock"), (_C, "held_drop")}, True),
    "drop_sink": ({(_S, "g_n_sinks")}, True),
    "parser_sink": ({(_S, "g_n_parsers"), (_C, "drop_sink")}, True),
    "on_pad_added": ({(_C, "parser_sink"), (_C, "drop_sink")}, True),
    "release_owned": ({(_S, "g_n_parsers"), (_S, "g_n_sinks")}, True),
}


def check_c(parsed) -> list[str]:  # type: ignore[no-untyped-def]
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
    bad += _ordered(parsed, "fuzz_gst_exec", ("g_n_parsers = 0", "on_pad_added("))
    bad += _ordered(parsed, "fuzz_gst_exec", ("gst_object_unref(demux)", "release_owned()"))
    bad += _ordered(parsed, "fuzz_gstreamer", _EXEC_MARKS)
    bad += _ordered(parsed, "release_owned", ("g_parser_els[i]);", "g_sinks[i]);"))
    bad += _ordered(parsed, "repair_locks", ("__real_g_mutex_trylock(", "__real_g_mutex_unlock("))
    bad += _ordered(parsed, "__wrap_g_mutex_lock", ("held_push(", "__real_g_mutex_lock("))
    bad += _ordered(parsed, "__wrap_g_mutex_unlock", ("__real_g_mutex_unlock(", "held_drop("))
    return bad


_EXEC_MARKS = (
    "if (g_in_exec) repair_locks()",
    "g_in_exec = 1",
    "fuzz_gst_exec(",
    "g_in_exec = 0",
)


def _ordered(parsed, fn: str, marks: tuple[str, ...]) -> list[str]:  # type: ignore[no-untyped-def]
    """``marks`` appear in ``fn`` in this order (``_body`` / ``_release_owned``)."""
    defs = parsed.functions.get(fn)
    if not defs:
        return [f"{fn}: gone"]
    body = parsed.text(defs[0])
    at = [body.find(m) for m in marks]
    if -1 in at or at != sorted(at):
        return [f"{fn}: order {' -> '.join(marks)} changed"]
    return []
