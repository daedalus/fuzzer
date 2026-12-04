"""Hand model of glib_quiet_print.h's handler lifecycle, as a ``@tla.machine`` class.

    python tools/tla_extract.py glib_quiet_print --check [--c-drift]

GLib's print / printerr handlers are process-wide; the target's .so installs a
no-op over them and must hand the host's back, or the host's next g_print calls
into an unmapped .so. Handler identities (INT):

    0  the host's handler at load (NULL = GLib default included)
    1  this module's drop_print
    2  a handler the host installs later

Entries: load (dlopen: statics start zeroed), quiet / loud (quiet_print /
loud_print, any number of times), unload (dlclose or exit: the destructor
loud_print), host_set (g_set_print_handler from the host, any time).

Liveness (``LIVENESS``, under weak fairness of ``unload``, i.e. the module is
eventually unloaded): a quieted module ends unquieted with the displaced
handlers back.

Residual, not modeled: a host that saves the handler it displaced while quieted
(our drop_print) and restores it after unload; two shim modules both including
this header and unloaded out of order (the second restores the first's
drop_print).
"""

from fuzzer_tool.core import tla

_B = tla.Kind.BOOL
_I = tla.Kind.INT


@tla.machine(
    state={
        "_loaded": _B,  # the .so is mapped
        "_quieted": _B,  # print_quieted
        "_cur_p": _I,  # GLib's print handler
        "_cur_e": _I,  # GLib's printerr handler
        "_saved_p": _I,  # saved_print
        "_saved_e": _I,  # saved_printerr
        "_orig_p": _I,  # ghost: print handler the session's first quiet displaced
        "_orig_e": _I,  # ghost: printerr handler the session's first quiet displaced
        "_bad_loud": _B,  # ghost: a loud left a handler other than the displaced one
        "_dangling": _B,  # ghost: g_print ran drop_print with the .so unmapped
    },
    invariants={
        # A repeated quiet_print must not save our own no-op (loud would keep it).
        "NeverSaveOwn": "self._saved_p != 1 and self._saved_e != 1",
        # While quieted, saved holds exactly what the first quiet displaced.
        "SavedIsDisplaced": "not self._quieted or (self._saved_p == self._orig_p and self._saved_e == self._orig_e)",
        # loud_print / the destructor puts the displaced handlers back.
        "LoudRestores": "not self._bad_loud",
        # Unmapped: drop_print is installed nowhere, and the host never calls into it.
        "NoDanglingHandler": "self._loaded or (self._cur_p != 1 and self._cur_e != 1)",
        "NoCallIntoUnloaded": "not self._dangling",
    },
    init=tla.Init.ASSUMED,
)
class GlibQuietPrint:
    """One shim module including glib_quiet_print.h; the host is the environment."""

    def __init__(self) -> None:
        self._loaded = False
        self._quieted = False
        self._cur_p = 0
        self._cur_e = 0
        self._saved_p = 0
        self._saved_e = 0
        self._orig_p = 0
        self._orig_e = 0
        self._bad_loud = False
        self._dangling = False

    def _quiet_print(self) -> None:
        """quiet_print: install drop_print twice over, save the previous once."""
        p = self._cur_p  # g_set_print_handler(drop_print)
        self._cur_p = 1
        e = self._cur_e  # g_set_printerr_handler(drop_print)
        self._cur_e = 1
        if self._quieted:
            return
        self._orig_p = p
        self._orig_e = e
        self._saved_p = p
        self._saved_e = e
        self._quieted = True

    def _loud_print(self) -> None:
        """loud_print: hand the saved handlers back once."""
        if not self._quieted:
            return
        self._cur_p = self._saved_p
        self._cur_e = self._saved_e
        self._quieted = False
        if self._cur_p != self._orig_p or self._cur_e != self._orig_e:
            self._bad_loud = True

    @tla.entry(tla.Phase.CALL, requires="not self._loaded")
    def load(self) -> None:
        """dlopen: a fresh mapping, statics zeroed."""
        self._loaded = True
        self._quieted = False
        self._saved_p = 0
        self._saved_e = 0

    @tla.entry(tla.Phase.CALL, requires="self._loaded")
    def quiet(self) -> None:
        """quiet_print() (fuzz_gst_init, or a test calling it again)."""
        self._quiet_print()

    @tla.entry(tla.Phase.CALL, requires="self._loaded")
    def loud(self) -> None:
        """An explicit loud_print()."""
        self._loud_print()

    @tla.entry(tla.Phase.CALL, requires="self._loaded")
    def unload(self) -> None:
        """dlclose / exit: the destructor loud_print, then the mapping goes."""
        self._loud_print()
        self._loaded = False

    @tla.entry(tla.Phase.CALL)
    def host_set(self) -> None:
        """The host installs its own print handler (displacing whatever is there)."""
        self._cur_p = 2

    @tla.entry(tla.Phase.CALL)
    def host_print(self) -> None:
        """The host calls g_print / g_printerr."""
        if not self._loaded and (self._cur_p == 1 or self._cur_e == 1):
            self._dangling = True


# p ~> q, both over ``self``; FAIR entries get weak fairness (tools/tla_extract.py).
LIVENESS = {
    "QuietEndsRestored": (
        "self._quieted",
        "not self._quieted and self._cur_p == self._orig_p and self._cur_e == self._orig_e",
    ),
}
FAIR = ("unload",)


# ── C drift (tools/c_frontend.py) ──────────────────────────────────

C_SOURCE = "targets/glib_quiet_print.h"
C_VARS = {"saved_print", "saved_printerr", "print_quieted"}
C_CALLS = {"g_set_print_handler", "g_set_printerr_handler"}
_S, _C = "set", "call"
C_EFFECTS: dict[str, set[tuple[str, str]]] = {
    "quiet_print": {
        (_C, "g_set_print_handler"),
        (_C, "g_set_printerr_handler"),
        (_S, "saved_print"),
        (_S, "saved_printerr"),
        (_S, "print_quieted"),
    },
    "loud_print": {
        (_C, "g_set_print_handler"),
        (_C, "g_set_printerr_handler"),
        (_S, "print_quieted"),
    },
}
# (function, marks in order): the model's early returns and the destructor.
_ORDER = (
    (
        "quiet_print",
        ("g_set_print_handler(drop_print)", "if (print_quieted) return", "saved_print = p"),
    ),
    (
        "loud_print",
        ("destructor", "if (!print_quieted) return", "g_set_print_handler(saved_print)"),
    ),
)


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
            want = C_EFFECTS.get(name)
            if want is None:
                bad.append(f"{name}: new function touches {sorted(eff)}; model it or list it")
            elif eff != want:
                bad.append(f"{name}: effects changed, +{sorted(eff - want)} -{sorted(want - eff)}")
    bad += [f"{n}: in C_EFFECTS but gone or effect-free" for n in C_EFFECTS if n not in seen]

    for fn, marks in _ORDER:
        defs = parsed.functions.get(fn)
        body = parsed.text(defs[0]) if defs else ""
        at = 0
        for m in marks:
            at = body.find(m, at)
            if at < 0:
                bad.append(f"{fn}: order {' -> '.join(marks)} changed")
                break
    return bad
