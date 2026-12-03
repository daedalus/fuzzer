"""Hand model of png_read.c's per-call ownership, as a ``@tla.machine`` class.

One ``call`` entry is one ``fuzz_png`` execution. ``self._step()`` marks every
point where the call may be abandoned (crash, exit or timeout jump through the
shim guard); TLC explores a jump at each one. ``self._png()`` is a libpng call:
it may also raise a libpng error, which ``png_error_handler`` longjmps to the
``setjmp`` in ``fuzz_png`` (the error path), never before it is armed.

    python tools/tla_extract.py png_read --check [--c-drift]

    exec N:   free_row ─ create ─ setjmp ─ read_info ─ malloc ─ _row_ptr = row ─ rows ─ free_row
                                   │  libpng error ──────────────────────────────────> free_row, return 1
    guard jump anywhere ──> exec N+1 finds _row_ptr set: its free_row reclaims the row

Owned across a jump: the row (``_row_ptr``, cleared before it is freed, so a
jump between leaks it instead of leaving it dangling) and the input source (a
buffer view; the old ``tmpfile()`` leaked a FILE and fd per jump). The libpng
structs of a jumped exec leak by design: they may be mid-update. Residual: a
jump between ``malloc`` returning and ``_row_ptr = row`` leaks that row.
"""

from fuzzer_tool.core import tla


class _Jump(Exception):
    """The guard jumped out of fuzz_png."""


class _PngErr(Exception):
    """png_error -> png_error_handler -> longjmp(png_jmpbuf, 1)."""


_B = tla.Kind.BOOL
_I = tla.Kind.INT


@tla.machine(
    state={
        "_rowp": _B,  # _row_ptr names the row block
        "_blk": _I,  # the row block: 0 none, 1 live, 2 freed
        "_fds": _I,  # input sources open (tmpfile FILE + fd in the old code)
        "_dfree": _B,  # ghost: a free of a freed block
    },
    invariants={
        "NoDoubleFree": "not self._dfree",
        # Only this call's source may be open: a jumped call's must not linger.
        "FdBounded": "self._fds <= 1",
    },
    init=tla.Init.ASSUMED,
)
class PngRead:
    """fuzz_png() over _row_ptr and its input source; the environment picks faults."""

    def __init__(self) -> None:
        self._rowp = False
        self._blk = 0
        self._fds = 0

    @tla.opaque(True, False)
    def _fault(self) -> bool:
        """The call is abandoned here / libpng errors here."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    @tla.opaque(True, False)
    def _ok(self) -> bool:
        """The input passes a check."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    def _step(self) -> None:
        if self._fault():
            raise _Jump()

    def _png(self) -> None:
        """A libpng call: a guard jump, or a libpng error to the armed setjmp."""
        self._step()
        if self._fault():
            raise _PngErr()

    # ── owned state ──────────────────────────────────────────────────

    def _free_blk(self) -> None:
        if self._blk == 2:
            self._dfree = True
        self._blk = 2

    def _free_row(self) -> None:
        """free_row: clear _row_ptr, then free what it named."""
        if self._rowp:
            self._rowp = False
            self._step()  # a jump here leaks the row
            self._free_blk()

    def _open_src(self) -> None:
        """png_src over the caller's buffer: no FILE, no fd."""

    def _close_src(self) -> None:
        """Nothing to close."""

    # ── png_read.c ───────────────────────────────────────────────────

    def _body(self) -> None:
        self._free_row()  # an abandoned exec's row
        if not self._ok():  # size < 8, bad signature
            return
        self._step()  # png_create_read_struct, png_create_info_struct
        self._open_src()
        try:
            self._png()  # png_read_info
            if not self._ok():  # width / height bound
                self._step()  # png_destroy_read_struct
                self._close_src()
                return
            self._png()  # png_read_update_info
            self._blk = 1  # row = malloc(rowbytes)
            self._step()
            self._rowp = True  # _row_ptr = row
            self._png()  # png_read_row loop
            self._free_row()
        except _PngErr:
            self._free_row()
            self._step()  # png_destroy_read_struct
            self._close_src()
            return
        self._step()  # png_destroy_read_struct
        self._close_src()

    @tla.entry(tla.Phase.CALL)
    def call(self) -> None:
        """fuzz_png(buf, size)."""
        try:
            self._body()
        except _Jump:
            return  # everything the call holds stays as it is


# ── C drift (tools/c_frontend.py) ──────────────────────────────────

C_SOURCE = "targets/png_read.c"
C_VARS = {"_row_ptr"}
C_CALLS = {"free_row", "free", "tmpfile", "fopen", "fdopen", "fmemopen", "fclose"}
_S, _C = "set", "call"
# function -> (effects, modeled?). main is the standalone (non-shim) driver.
C_EFFECTS: dict[str, tuple[set[tuple[str, str]], bool]] = {
    "free_row": ({(_S, "_row_ptr"), (_C, "free")}, True),
    "fuzz_png": ({(_S, "_row_ptr"), (_C, "free_row")}, True),
    "main": ({(_C, "fopen"), (_C, "fclose"), (_C, "free")}, False),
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
    bad += _ordered(parsed, "free_row", ("_row_ptr = NULL", "free(row)"))
    bad += _ordered(parsed, "fuzz_png", _EXEC_ORDER)
    return bad


# _body's order: reclaim first, arm setjmp before the first call that can error.
_EXEC_ORDER = ("free_row()", "png_create_read_struct(", "setjmp(png_jmpbuf)", "png_set_read_fn(")


def _ordered(parsed, fn: str, marks: tuple[str, ...]) -> list[str]:  # type: ignore[no-untyped-def]
    """``marks`` appear in ``fn`` in this order."""
    defs = parsed.functions.get(fn)
    if not defs:
        return [f"{fn}: gone"]
    body = parsed.text(defs[0])
    at = [body.find(m) for m in marks]
    if -1 in at or at != sorted(at):
        return [f"{fn}: order {' -> '.join(marks)} changed"]
    return []
