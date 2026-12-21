"""Shim-side crash symbolization, read back to hydrate the crash sidecar.

The shim (``adapters/afl_shim.c``) records the faulting PC when a guarded
signal fires and, after the jump out of the signal handler, asks the
sanitizer runtime to symbolize it (``__sanitizer_symbolize_pc``). One line
per crash is appended to the file named by ``$__AFL_CRASH_SYM_OUT``::

    SYM <sig> <pc-hex> <fault-hex> <pc>:<text>@<pc>:<text>@...

One ``<pc>:<text>`` entry per backtrace frame, innermost first (a SIGABRT's
own PC is inside libc; the callers name the target). ``<text>`` is
``fn|file|line|module|offset``, inlined frames joined with ``;``, or ``-``
when no sanitizer runtime is linked into the target; PCs are still reported.

This module owns the Python half: the sink file, parsing, and filling
``CrashMetadata``. Unset env var means the shim does nothing.
"""

from __future__ import annotations

import contextlib
import enum
import os
import sys
import tempfile
import weakref
from dataclasses import dataclass, field
from enum import StrEnum

from fuzzer_tool.core.sanitizer import is_runtime_module

ENV_VAR = "__AFL_CRASH_SYM_OUT"
# This process's executable: an in-process (.so) target unwinds into it.
_INTERPRETER = os.path.realpath(sys.executable)
_MAX_BYTES = 1 << 16  # a sink this large only holds repeats of the same crash


_UNKNOWN = ("", "??", "<null>")


@dataclass
class SymFrame:
    pc: int = 0
    function: str = ""
    file: str = ""
    line: int = 0
    module: str = ""
    offset: int = 0

    def render(self) -> str:
        """``0xPC in fn file:line (module+0xoff)``, omitting what is unknown."""
        parts = [f"0x{self.pc:x}"]
        if self.function:
            parts.append(f"in {self.function}")
        if self.file:
            parts.append(f"{self.file}:{self.line}" if self.line else self.file)
        if self.module:
            parts.append(f"({os.path.basename(self.module)}+0x{self.offset:x})")
        return " ".join(parts)


class Resolver(StrEnum):
    """Who named the frames of a :class:`CrashSymbol`."""

    NONE = ""
    RUNTIME = "runtime"  # __sanitizer_symbolize_pc in the target
    DWARF = "dwarf"  # core.pc_resolver, from the module file


@dataclass
class CrashSymbol:
    signal: int = 0
    pc: int = 0
    fault_addr: int = 0
    symbolized: bool = False
    resolver: Resolver = Resolver.NONE
    frames: list[SymFrame] = field(default_factory=list)

    def frame_strings(self) -> list[str]:
        if not self.frames:
            return [f"0x{self.pc:x}"] if self.pc else []
        return [f.render() for f in self.frames]

    def to_dict(self) -> dict:
        return {
            "signal": self.signal,
            "pc": f"0x{self.pc:x}",
            "fault_addr": f"0x{self.fault_addr:x}",
            "symbolized": self.symbolized,
            "resolver": self.resolver.value,
            "frames": [
                {
                    "pc": f"0x{f.pc:x}",
                    "function": f.function,
                    "file": f.file,
                    "line": f.line,
                    "module": f.module,
                    "offset": f.offset,
                }
                for f in self.frames
            ],
        }


def sidecar_pcs(shim_symbol: dict) -> tuple[int, ...] | None:
    """:func:`crash_pcs` of a record saved by ``CrashSymbol.to_dict``."""
    rows = shim_symbol.get("frames")
    frames = [
        SymFrame(pc=_int(str(fr.get("pc", "0")), 16), module=str(fr.get("module", "")))
        for fr in (rows if isinstance(rows, list) else ())
        if isinstance(fr, dict)
    ]
    # No frames: the record's own pc, as crash_pcs keys it live.
    pc = _int(str(shim_symbol.get("pc", "0")), 16)
    return crash_pcs(CrashSymbol(signal=0, pc=pc, frames=frames))


def _int(text: str, base: int = 10) -> int:
    try:
        return int(text, base)
    except ValueError:
        return 0


def _hex(text: str) -> int:
    """Unsigned hex: int() takes "-0x1", which to_dict saves as unreadable "0x-1"."""
    value = int(text, 16)
    if value < 0:
        raise ValueError(text)
    return value


def _parse_frame(pc: int, text: str) -> SymFrame | None:
    parts = text.split("|")
    if len(parts) > 5:
        # '|' in a name ("operator|"): line, module, offset are the last three.
        head, *tail = text.rsplit("|", 3)
        fn, _, path = head.rpartition("|")
        parts = [fn, path, *tail]
    parts += [""] * (5 - len(parts))
    fn, path, line, module, off = (p.strip() for p in parts[:5])
    if fn in _UNKNOWN and path in _UNKNOWN and not module:
        return None
    return SymFrame(
        pc=pc,
        function="" if fn in _UNKNOWN else fn,
        file="" if path in _UNKNOWN else path,
        line=_int(line),
        module=module,
        offset=_int(off, 16) if off.lower().startswith("0x") else _int(off),
    )


def parse_line(line: str) -> CrashSymbol | None:
    """Parse one ``SYM`` record; None for anything malformed."""
    fields = line.strip().split(" ", 4)
    if len(fields) < 4 or fields[0] != "SYM":
        return None
    try:
        sym = CrashSymbol(
            signal=int(fields[1]),
            pc=_hex(fields[2]),
            fault_addr=_hex(fields[3]),
        )
    except ValueError:
        return None
    body = fields[4].strip() if len(fields) > 4 else ""
    for entry in body.split("@") if body else []:
        pc_text, sep, text = entry.partition(":")
        if not sep:
            return None
        try:
            pc = _hex(pc_text)
        except ValueError:
            return None
        if not text or text == "-":
            sym.frames.append(SymFrame(pc=pc))  # raw PC, nothing resolved
            continue
        resolved = [fr for chunk in text.split(";") if (fr := _parse_frame(pc, chunk))]
        sym.frames.extend(resolved or [SymFrame(pc=pc)])
        sym.symbolized = sym.symbolized or any(fr.function or fr.file for fr in resolved)
    if sym.symbolized:
        sym.resolver = Resolver.RUNTIME
    return sym


class Consume(enum.Enum):
    """Whether reading the sink truncates it."""

    TRUNCATE = 0
    KEEP = 1


class CrashSymbolSink:
    """The file the shim appends to, and the reader that drains it."""

    # Class-level so a sink whose __init__ raised can still be closed.
    _exported = False
    _owned = False

    # Every sink not yet collected; close() relinks the _prior of the others.
    _live: weakref.WeakSet[CrashSymbolSink] = weakref.WeakSet()

    def __init__(self, path: str | None = None) -> None:
        if path is None:
            fd, path = tempfile.mkstemp(prefix="fuzzer_crashsym_", suffix=".log")
            os.close(fd)
            self._owned = True
        self.path = path
        self._pid = os.getpid()
        self._prior: str | None = None  # $ENV_VAR before enable()
        self._live.add(self)

    def __del__(self) -> None:
        self.close()

    def enable(self) -> None:
        """Export the path; the shim reads it at crash time, so any target
        started (or already running in-process) from here on will report."""
        if not self._exported:
            self._prior, self._exported = os.environ.get(ENV_VAR), True
        os.environ[ENV_VAR] = self.path

    def drain(self) -> CrashSymbol | None:
        """Newest record, then truncate. None when the shim wrote nothing."""
        return self._newest(Consume.TRUNCATE)

    def peek(self) -> CrashSymbol | None:
        """Newest record, left in place for a later :meth:`drain`."""
        return self._newest(Consume.KEEP)

    def _newest(self, consume: Consume) -> CrashSymbol | None:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - _MAX_BYTES))
                raw = fh.read().decode("utf-8", errors="replace")
            if size and consume is Consume.TRUNCATE:
                with open(self.path, "r+b") as fh:
                    fh.truncate(0)
        except OSError:
            return None

        # '\n' only (splitlines() also breaks on '\r', '\x0c', U+0085 in a
        # path); the last piece is empty or a torn write, never a record.
        for line in reversed(raw.split("\n")[:-1]):
            # A torn write glued in front: "SYM 11 0x4SYM 11 0x401136 ..."
            at = line.rfind("SYM ")
            sym = parse_line(line[at:]) if at >= 0 else None
            if sym is not None:
                return sym
        return None

    def close(self) -> None:
        """Hand $ENV_VAR back (a later crash must not recreate the file), then unlink."""
        if self._exported and os.environ.get(ENV_VAR) == self.path:
            if self._prior is None:
                os.environ.pop(ENV_VAR, None)
            else:
                os.environ[ENV_VAR] = self._prior

        # Closed out of order (a, b enabled; a closes first): b must hand back
        # a's prior, not a's path, or the shim recreates the unlinked file.
        if self._exported:
            for sink in list(self._live):
                if sink is not self and sink._prior == self.path:
                    sink._prior = self._prior
        self._exported = False

        # A forked child holds a copy of the sink; the file is the parent's.
        if self._owned and self._pid == os.getpid():
            with contextlib.suppress(OSError):
                os.unlink(self.path)


def crash_pcs(sym: CrashSymbol | None) -> tuple[int, ...] | None:
    """Distinct frame PCs, innermost first (inlined frames share one); None without a record."""
    if sym is None:
        return None

    # libc / sanitizer runtime frames (glibc abort -> raise -> pthread_kill)
    # and, in-process, the interpreter's own frames name no target site;
    # skipped unless nothing else is left.
    target = [
        f.pc for f in sym.frames if not is_runtime_module(f.module) and f.module != _INTERPRETER
    ]
    out: list[int] = []
    for pc in target or [f.pc for f in sym.frames] or [sym.pc]:
        if pc and (not out or out[-1] != pc):
            out.append(pc)
    return tuple(out) or None


def resolve_raw(sym: CrashSymbol) -> bool:
    """Name unsymbolized target frames from their module's DWARF / symtab.

    One batch per module; libc / runtime frames are left as they are.
    Returns True if any frame got a name.
    """
    from fuzzer_tool.core.pc_resolver import resolver_for

    by_module: dict[str, list[int]] = {}
    for i, fr in enumerate(sym.frames):
        if (
            fr.function
            or not fr.module
            or is_runtime_module(fr.module)
            or fr.module == _INTERPRETER
        ):
            continue
        by_module.setdefault(fr.module, []).append(i)

    named = False
    for module, idxs in by_module.items():
        res = resolver_for(module)
        if res is None:
            continue

        frames = [sym.frames[i] for i in idxs]
        sites = res.resolve(
            [f.pc for f in frames], [f.offset for f in frames], [i > 0 for i in idxs]
        )
        for fr, site in zip(frames, sites, strict=True):
            if site is None:
                continue
            fr.function, fr.file, fr.line = site
            named = True
    if named:
        sym.symbolized, sym.resolver = True, Resolver.DWARF
    return named


def hydrate(meta, sym: CrashSymbol | None) -> bool:
    """Fill *meta* from a shim record. Never overwrites a value another
    source (sanitizer report, ptrace) already set. Returns True if applied."""
    if sym is None:
        return False
    if not sym.symbolized:
        resolve_raw(sym)
    meta.shim_symbol = sym.to_dict()
    if not meta.frames:
        meta.frames = sym.frame_strings()
    if not meta.rip and sym.pc:
        meta.rip = sym.pc
    if not meta.fault_addr and sym.signal in (7, 11):  # SIGBUS / SIGSEGV
        meta.fault_addr = f"0x{sym.fault_addr:x}"
    return True
