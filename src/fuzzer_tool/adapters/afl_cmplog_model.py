"""Hand model of afl_shim.c's cmplog byte-operand window, as a ``@tla.machine`` class.

A compare or search hook logs a CMPLOG_MAX_OPERAND window of its operand. The
writer entry point decides how much of the window it may read::

    window    [ head ........ | ........ tail ]
                              ^ a page end, maybe
    __afl_cmplog_bytes        unknown extent: clamp at the page end -> head only
    __afl_cmplog_bytes_read   hook read every byte (failed memchr/memrchr) -> both

    python tools/tla_extract.py shim_cmplog --check [--c-drift]

The window is two halves around one possible page end. Not modeled: the ASAN
poison cut (a prefix cut like the clamp), dedup, the text and SHM sinks.
"""

from typing import Any

from fuzzer_tool.core import tla

_B = tla.Kind.BOOL


@tla.machine(
    state={
        "_crosses": _B,  # the window crosses a page end
        "_mapped": _B,  # the page past that end is mapped
        "_tail": _B,  # tail-anchored hook (memrchr scans from the end)
        "_whole": _B,  # the hook read every window byte
        "_head_kept": _B,  # the record holds the window's head half
        "_tail_kept": _B,  # the record holds the window's tail half
        "_logged": _B,  # this step wrote a record
        "_bad_read": _B,  # ghost: the writer read an unmapped page
    },
    invariants={
        # The writer never faults: past a page end only when that page is mapped.
        "NoUnmappedRead": "not self._bad_read",
        # A record keeps the half its hook compared first (memrchr: tail, else head).
        "AnchorKept": (
            "(not self._logged) or (self._tail and self._tail_kept)"
            " or ((not self._tail) and self._head_kept)"
        ),
        # A window the hook read in full is logged at full width.
        "FullWidth": (
            "(not (self._logged and self._whole)) or (self._head_kept and self._tail_kept)"
        ),
    },
    init=tla.Init.ASSUMED,
)
class ShimCmplog:
    """One hook call per step; the environment places the window."""

    def __init__(self) -> None:
        self._crosses = False
        self._mapped = False
        self._tail = False
        self._whole = False
        self._head_kept = False
        self._tail_kept = False
        self._logged = False
        self._bad_read = False

    @tla.opaque(True, False)
    def _choose(self) -> bool:
        """An environment choice."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    def _bytes(self) -> None:
        """__afl_cmplog_bytes: clamp each operand at its page end (the head survives)."""
        self._head_kept = True
        if self._crosses:
            self._tail_kept = False
        else:
            self._tail_kept = True
        self._logged = True

    def _bytes_read(self) -> None:
        """__afl_cmplog_bytes_read: no clamp, the caller vouches for every byte."""
        if self._crosses and not self._mapped:
            self._bad_read = True
        self._head_kept = True
        self._tail_kept = True
        self._logged = True

    @tla.entry(tla.Phase.CALL)
    def memrchr_miss(self) -> None:
        """memrchr found nothing: it read [s, s+n), logs the tail window."""
        self._crosses = self._choose()
        self._mapped = True
        self._tail = True
        self._whole = True
        self._bytes_read()

    @tla.entry(tla.Phase.CALL)
    def memchr_miss(self) -> None:
        """memchr found nothing: it read [s, s+n), logs the head window."""
        self._crosses = self._choose()
        self._mapped = True
        self._tail = False
        self._whole = True
        self._bytes_read()

    @tla.entry(tla.Phase.CALL)
    def compare(self) -> None:
        """A compare hook with operands of unknown extent (memcmp, strncmp, ...)."""
        self._crosses = self._choose()
        self._mapped = self._choose()
        self._tail = False
        self._whole = False
        self._bytes()


# ── Drift check against the C (tools/c_frontend.py, tree-sitter-c) ──────────
# python tools/tla_extract.py shim_cmplog --c-drift
#
# Keeps the hand model honest: only the hooks listed in READ_CALLERS may take the
# no-clamp path, the clamped writer must still clamp, the no-clamp writer must
# not, and memrchr must log its tail window.

C_SOURCE = "src/fuzzer_tool/adapters/afl_shim.c"
_CLAMPED = "__afl_cmplog_bytes"
_READ = "__afl_cmplog_bytes_read"
_PAGE_CLAMP = "__afl_readable_len"
_POISON_CUT = "__afl_unpoisoned_len"
_EMIT = "__afl_cmplog_emit"
# Hooks whose operand window was read in full before logging (model: *_miss entries).
READ_CALLERS = {"memchr", "memrchr"}
_TAIL_WINDOW = "(n - k)"  # memrchr's window start: s + (n - k)


def check_c(parsed: Any) -> list[str]:
    """Drift between the model and the parsed C; empty when they agree."""
    seen = _writer_calls(parsed)
    return _caller_drift(seen) + _writer_drift(seen) + _tail_drift(parsed)


def _writer_calls(parsed: Any) -> dict[str, set[str]]:
    """Function -> the writer-layer functions it calls (all definitions merged)."""
    calls = {_CLAMPED, _READ, _PAGE_CLAMP, _POISON_CUT, _EMIT}
    seen: dict[str, set[str]] = {}
    for name, defs in parsed.functions.items():
        for d in defs:
            seen.setdefault(name, set()).update(e.name for e in parsed.effects(d, set(), calls))
    return seen


def _caller_drift(seen: dict[str, set[str]]) -> list[str]:
    """Only READ_CALLERS take the no-clamp path, and only that path."""
    bad = [
        f"{name}: takes the no-clamp path; model it and list it in READ_CALLERS"
        for name, eff in seen.items()
        if _READ in eff and name not in READ_CALLERS and name != _READ
    ]
    for name in sorted(READ_CALLERS):
        eff = seen.get(name, set())
        if _READ not in eff or _CLAMPED in eff:
            bad.append(f"{name}: no longer logs through {_READ} only")
    return bad


def _writer_drift(seen: dict[str, set[str]]) -> list[str]:
    """The clamped writer clamps; the no-clamp writer only cuts at ASAN poison."""
    bad = []
    clamped, read = seen.get(_CLAMPED, set()), seen.get(_READ, set())
    if _PAGE_CLAMP not in clamped or _EMIT not in clamped:
        bad.append(f"{_CLAMPED}: no page clamp before {_EMIT}")
    if _PAGE_CLAMP in read or _POISON_CUT not in read or _EMIT not in read:
        bad.append(f"{_READ}: must cut only at ASAN poison, then {_EMIT}")
    return bad


def _tail_drift(parsed: Any) -> list[str]:
    """memrchr logs the window ending at s + n (model: memrchr_miss keeps the tail)."""
    defs = parsed.functions.get("memrchr", [])
    args = [parsed.text(c) for d in defs for c in parsed.calls_of(d, _READ)]
    if args and all(_TAIL_WINDOW in a for a in args):
        return []
    return ["memrchr: no longer logs its tail window s + (n - k)"]
