"""TLA+ model of the shim crash record (``core/crash_symbols.py``), explored by running the real code.

``tools/tla_extract.py crash_symbols --check``. Each state is one real call or
one real op sequence; states merge by outcome, ``op`` keeps the first witness.

    record ──► shim_line ──► [whole | cut | byte := hostile | field := hostile] ──► parse_line
    lines  ──► file      ──► [torn tail | glued | interleaved | window] ──► peek, peek, drain, drain
    ops    ──► E A T P D C sequences (owned / given path, env unset / set) ──► CrashSymbolSink
    chain  ──► CHAIN owned sinks enabled in turn, closed in every order ──► $ENV_VAR, files

Bounds: the records below, every cut and every byte of their lines, op
sequences up to SEQ_LEN, windows of a few bytes around a line.
"""

from __future__ import annotations

import itertools
import os
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from fuzzer_tool.core import crash_symbols as cs
from fuzzer_tool.core.crash_symbols import CrashSymbol, Resolver, SymFrame

# The shim's own words for "no name" (sanitizer symbolizer output).
UNKNOWN = ("", "??", "<null>")
INTERP = os.path.realpath(sys.executable)

# (fn, file, line, module, offset): one symbolizer chunk.
Chunk = tuple[str, str, int, str, int]


@dataclass(frozen=True)
class Rec:
    """One crash as the shim saw it; ``None`` chunks = no runtime ("-")."""

    sig: int
    pc: int
    fault: int
    frames: tuple[tuple[int, tuple[Chunk, ...] | None], ...]


T = "/bin/t"
RECORDS = {
    "named": Rec(
        11,
        0x401136,
        0x0,
        (
            (0x401136, (("main", "/src/t.c", 12, T, 0x1136),)),
            (0x7F0000029D90, (("??", "??", 0, "/lib/libc.so.6", 0x29D90),)),
        ),
    ),
    "raw": Rec(6, 0x7F00000A1B2C, 0x0, ((0x7F00000A1B2C, None), (0x4011A0, None))),
    "inlined": Rec(
        11,
        0x4011,
        0xDEAD,
        (
            (0x4011, (("leaf", "/a.h", 3, T, 0x11), ("caller", "/a.c", 9, T, 0x11))),
            (0x4011, (("??", "<null>", 0, "", 0),)),  # nothing named: raw pc
        ),
    ),
    # Names the shim passes through untouched: C++ operators, scopes, and
    # path bytes Python's str.splitlines() treats as line breaks.
    "hostile": Rec(
        7,
        0xFFFFFFFFFFFFFFFF,
        0x10,
        (
            (0x401200, (("operator|", "/s/a\rb.c", 4, "/bin/x\x0cy", 0x200),)),
            (0x401300, (("ns::f\u0085g", "/s/c\x1cd.c", 0, T, 0x300),)),
            (0x401400, (("operator||", "<null>", 0, T, 0x400),)),
        ),
    ),
    "runtime": Rec(
        6,
        0x7F0000001000,
        0x0,
        (
            (0x7F0000001000, (("raise", "", 0, "/usr/lib/libasan.so.8", 0x1000),)),
            (0x55000000, (("PyRun", "", 0, INTERP, 0x55),)),
            (0x0, None),
        ),
    ),
}


def _text(chunks: tuple[Chunk, ...] | None) -> str:
    """The shim's text field (``__afl_sym_emit``): ``'\\n'`` -> ``;``, ``@``/space -> ``_``."""
    if chunks is None:
        return "-"
    text = ";".join(f"{fn}|{path}|{line}|{mod}|0x{off:x}" for fn, path, line, mod, off in chunks)
    text = text.replace("\n", ";").replace("@", "_").replace(" ", "_")
    return text or "-"


def shim_line(rec: Rec) -> bytes:
    """``SYM <sig> <pc> <fault> <pc>:<text>@...\\n``, as ``afl_shim.c`` writes it."""
    head = f"SYM {rec.sig} 0x{rec.pc:x} 0x{rec.fault:x} "
    body = "@".join(f"0x{pc:x}:{_text(chunks)}" for pc, chunks in rec.frames)
    return (head + body + "\n").encode()


def _frames(pc: int, chunks: tuple[Chunk, ...]) -> list[SymFrame]:
    out = []
    for fn, path, line, mod, off in chunks:
        if fn in UNKNOWN and path in UNKNOWN and not mod:
            continue
        fn, path = ("" if fn in UNKNOWN else fn), ("" if path in UNKNOWN else path)
        out.append(SymFrame(pc, fn, path, line, mod, off))
    return out


def want(rec: Rec) -> CrashSymbol:
    """What the record says, from the spec (not from the parser)."""
    sym = CrashSymbol(signal=rec.sig, pc=rec.pc, fault_addr=rec.fault)
    for pc, chunks in rec.frames:
        named = _frames(pc, chunks or ())
        sym.frames.extend(named or [SymFrame(pc)])
        sym.symbolized = sym.symbolized or any(f.function or f.file for f in named)
    sym.resolver = Resolver.RUNTIME if sym.symbolized else Resolver.NONE
    return sym


# ── parse_line ──

HOSTILE_BYTES = b"\r\x0b\x0c\x1c\x85\x00\xff-+ @:|;_"
HOSTILE_FIELDS = ("-0x1", "+0x1", "-1", "0x", "", "1_0", "0X1F", "\u0663", "9" * 5000, "f" * 40)


def _hex_ok(sym: CrashSymbol) -> bool:
    """Every hex string ``to_dict`` saves reads back (``filesystem._sidecar_sig``)."""
    d = sym.to_dict()
    texts = [(d["pc"], sym.pc), (d["fault_addr"], sym.fault_addr)]
    texts += [(fr["pc"], f.pc) for fr, f in zip(d["frames"], sym.frames, strict=True)]
    try:
        return all(int(t, 16) == v for t, v in texts)
    except ValueError:
        return False


def _parse_state(cls: str, wit: str, line: bytes, rec: Rec | None) -> dict:
    """One real ``parse_line``; *rec* set only for a whole line."""
    st = _blank("parse", cls, wit)
    try:
        got = cs.parse_line(line.decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001  (the outcome under test)
        st.update(ok=False, err=type(exc).__name__)
        return st
    if rec is not None:
        st["good"] = got == want(rec)
    if got is not None:
        st["reload"] = cs.crash_pcs(got) == cs.sidecar_pcs(got.to_dict())
        st["hex"] = _hex_ok(got)
    return st


def _field_lines(line: bytes) -> Iterator[tuple[str, bytes]]:
    """*line* with one header field (or the first entry's pc) set to a hostile value."""
    head = line.decode().split(" ", 4)
    pc_text, sep, rest = head[4].partition(":")
    for i, name in ((1, "sig"), (2, "pc"), (3, "fault")):
        for j, v in enumerate(HOSTILE_FIELDS):
            yield f"{name}={j}", " ".join([*head[:i], v, *head[i + 1 :]]).encode()
    for j, v in enumerate(HOSTILE_FIELDS):
        yield f"entry_pc={j}", " ".join([*head[:4], v + sep + rest]).encode()


def parse_inputs(name: str, rec: Rec) -> Iterator[tuple[str, str, bytes, Rec | None]]:
    """(class, witness, line, rec-if-whole): whole, every cut, every hostile byte and field."""
    line = shim_line(rec)
    yield "whole", name, line, rec
    for n in range(len(line)):
        yield "cut", f"{name} cut={n}", line[:n], None
    for i, b in itertools.product(range(len(line) - 1), HOSTILE_BYTES):
        blob = line[:i] + bytes([b]) + line[i + 1 :]
        yield "byte", f"{name} byte{i}=0x{b:02x}", blob, None
    for wit, blob in _field_lines(line):
        yield "field", f"{name} {wit}", blob, None


def explore_parse() -> list[dict]:
    out: dict[tuple, dict] = {}
    for name, rec in RECORDS.items():
        for cls, wit, line, whole in parse_inputs(name, rec):
            _merge(out, _parse_state(cls, wit, line, whole))
    return list(out.values())


# ── sidecar_pcs on hostile sidecars ──

SIDECARS = (
    {},
    {"frames": None},
    {"frames": 0},
    {"frames": "x"},
    {"frames": [None, 1]},
    {"frames": [{"pc": None}]},
    {"frames": [{"pc": 5, "module": None}]},
    {"frames": [{"pc": "0x-1"}]},
    {"pc": "0x10", "frames": []},
)


def explore_sidecar() -> list[dict]:
    out: dict[tuple, dict] = {}
    for i, side in enumerate(SIDECARS):
        st = _blank("sidecar", "hostile", f"sidecar{i}")
        try:
            cs.sidecar_pcs(side)
        except Exception as exc:  # noqa: BLE001
            st.update(ok=False, err=type(exc).__name__)
        _merge(out, st)
    return list(out.values())


# ── peek / drain on a file the shim wrote ──

READ_RECS = ("named", "raw", "hostile")


def _lines() -> list[bytes]:
    return [shim_line(RECORDS[n]) for n in READ_RECS]


def read_inputs() -> Iterator[tuple[str, str, bytes, Rec | None, int]]:
    """(class, witness, file, newest complete record, window)."""
    lines, recs = _lines(), [RECORDS[n] for n in READ_RECS]
    big = cs._MAX_BYTES
    for k in range(len(lines) + 1):
        done, newest = b"".join(lines[:k]), (recs[k - 1] if k else None)
        yield "clean", f"k={k}", done, newest, big
        if k == len(lines):
            continue
        nxt = lines[k]
        for c in range(1, len(nxt)):
            # Writer died mid-line, then the next crash appended after it.
            yield "torn", f"k={k} cut={c}", done + nxt[:c], newest, big
            yield "glued", f"k={k} cut={c}", done + nxt[:c] + lines[0], recs[0], big
            # Two writers: half of one line, all of another, the rest.
            blob = done + nxt[:c] + lines[0] + nxt[c:]
            yield "interleaved", f"k={k} cut={c}", blob, recs[0], big
    last = lines[-1]
    for w in range(len(last) - 2, len(last) + 3):
        fits = recs[-1] if w >= len(last) else None
        yield "window", f"w={w}", b"".join(lines), fits, w


def _read_state(sink: cs.CrashSymbolSink, cls: str, wit: str, blob: bytes, rec) -> dict:
    st = _blank("read", cls, wit)
    path = Path(sink.path)
    path.write_bytes(blob)
    expect = want(rec) if rec is not None else None
    try:
        p1, p2 = sink.peek(), sink.peek()
        st["kept"] = path.read_bytes() == blob
        d1, d2 = sink.drain(), sink.drain()
    except Exception as exc:  # noqa: BLE001
        st.update(ok=False, err=type(exc).__name__)
        return st
    st["good"] = p1 == expect and p2 == expect
    st["once"] = d1 == expect and d2 is None and path.read_bytes() == b""
    return st


def explore_read() -> list[dict]:
    out: dict[tuple, dict] = {}
    saved = cs._MAX_BYTES
    with tempfile.TemporaryDirectory(prefix="tla_crashsym_") as tmp:
        sink = cs.CrashSymbolSink(str(Path(tmp) / "sink.log"))
        try:
            for cls, wit, blob, rec, window in read_inputs():
                cs._MAX_BYTES = window
                _merge(out, _read_state(sink, cls, wit, blob, rec))
        finally:
            cs._MAX_BYTES = saved
            sink.close()
    return list(out.values())


# ── Sink lifecycle ──

SEQ_LEN = 4
OPS = "EATPDC"  # enable, append, torn append, peek, drain, close


def _rec_line(n: int) -> bytes:
    return f"SYM 11 0x{n:x} 0x0 0x{n:x}:-\n".encode()


def _shim_append(blob: bytes) -> None:
    """What ``__afl_sym_emit`` does: O_APPEND to ``$__AFL_CRASH_SYM_OUT``, or nothing."""
    path = os.environ.get(cs.ENV_VAR)
    if not path:
        return
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
    try:
        os.write(fd, blob)
    finally:
        os.close(fd)


def _fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@dataclass
class _Life:
    """The contract, tracked beside the real sink."""

    sink: cs.CrashSymbolSink
    before: str | None
    owned: bool
    exported: bool = False
    closed: bool = False
    pending: int | None = None  # newest complete record since the last drain
    serial: int = 0x1000

    def env(self) -> str | None:
        return self.sink.path if self.exported and not self.closed else self.before

    def ours(self) -> bool:
        return self.env() == self.sink.path


def _step(life: _Life, op: str) -> bool:
    """One op on the real sink; True when its result is what the contract says."""
    sink = life.sink
    if op == "E":
        sink.enable()
        life.exported, life.closed = True, False
        return True
    if op in "AT":
        life.serial += 1
        line = _rec_line(life.serial)
        _shim_append(line if op == "A" else line[: len(line) // 2])
        if op == "A" and life.ours():
            life.pending = life.serial
        return True
    if op == "C":
        sink.close()
        life.closed = True
        life.pending = None if life.owned else life.pending
        return True
    got = sink.peek() if op == "P" else sink.drain()
    want_pc = life.pending
    if op == "D":
        life.pending = None
    return (got.pc if got is not None else None) == want_pc


def _life_state(seq: str, owned: bool, before: str | None, tmp: Path) -> dict:
    cls = f"{'owned' if owned else 'given'} env={'set' if before else 'unset'}"
    st = _blank("life", cls, f"{cls} {seq or '-'}")
    _set_env(before)
    fds = _fds()
    sink = cs.CrashSymbolSink(None if owned else str(tmp / "given.log"))
    life = _Life(sink, before, owned)
    try:
        for op in seq:
            st["reads"] = _step(life, op) and st["reads"]
            st["env"] = os.environ.get(cs.ENV_VAR) == life.env() and st["env"]
    except Exception as exc:  # noqa: BLE001
        st.update(ok=False, err=type(exc).__name__)
    if life.closed and owned:
        st["gone"] = not os.path.exists(sink.path)
    sink.close()
    _cleanup(sink.path, owned, tmp)
    st["fds"] = _fds() == fds
    return st


def _set_env(value: str | None) -> None:
    if value is None:
        os.environ.pop(cs.ENV_VAR, None)
    else:
        os.environ[cs.ENV_VAR] = value


def _cleanup(path: str, owned: bool, tmp: Path) -> None:
    """Drop what a run left: a recreated owned file, the given and the foreign sink."""
    for p in (Path(path) if owned else None, tmp / "given.log", tmp / "other.log"):
        if p is not None:
            p.unlink(missing_ok=True)


def explore_life(seq_len: int = SEQ_LEN) -> list[dict]:
    out: dict[tuple, dict] = {}
    saved = os.environ.get(cs.ENV_VAR)
    with tempfile.TemporaryDirectory(prefix="tla_crashsym_") as tmp:
        other = str(Path(tmp) / "other.log")
        try:
            for n in range(seq_len + 1):
                for seq in itertools.product(OPS, repeat=n):
                    for owned, before in itertools.product((True, False), (None, other)):
                        _merge(out, _life_state("".join(seq), owned, before, Path(tmp)))
        finally:
            _set_env(saved)
    return list(out.values())


CHAIN = 3  # sinks alive at once: two dead paths in a row need relinking


def _chain_state(order: tuple[int, ...], before: str | None) -> dict:
    """Sinks enabled 0..CHAIN-1, closed in *order*; $ENV_VAR never names a dead file."""
    cls = f"env={'set' if before else 'unset'}"
    st = _blank("chain", cls, f"{cls} close {order}")
    _set_env(before)
    sinks = [cs.CrashSymbolSink() for _ in range(CHAIN)]
    for sink in sinks:
        sink.enable()

    live = list(range(CHAIN))
    for i in order:
        sinks[i].close()
        live.remove(i)
        want = sinks[live[-1]].path if live else before
        st["env"] = os.environ.get(cs.ENV_VAR) == want and st["env"]

        # A crash after the close must not recreate a closed sink's file.
        _shim_append(_rec_line(0x1000))
        dead = [s for j, s in enumerate(sinks) if j not in live]
        st["gone"] = not any(os.path.exists(s.path) for s in dead) and st["gone"]

    for sink in sinks:
        Path(sink.path).unlink(missing_ok=True)
    return st


def explore_chain() -> list[dict]:
    out: dict[tuple, dict] = {}
    saved = os.environ.get(cs.ENV_VAR)
    with tempfile.TemporaryDirectory(prefix="tla_crashsym_") as tmp:
        other = str(Path(tmp) / "other.log")
        try:
            for order in itertools.permutations(range(CHAIN)):
                for before in (None, other):
                    _merge(out, _chain_state(order, before))
        finally:
            _set_env(saved)
    return list(out.values())


# ── States ──

_FLAGS = ("ok", "good", "reload", "hex", "kept", "once", "reads", "env", "gone", "fds")


def _blank(kind: str, cls: str, wit: str) -> dict:
    """Every state has every field; one that does not apply is TRUE."""
    return dict(kind=kind, cls=cls, op=wit, **dict.fromkeys(_FLAGS, True), err="")


def _merge(out: dict, st: dict) -> None:
    key = (st["kind"], st["cls"], st["err"], *(st[f] for f in _FLAGS))
    out.setdefault(key, st)


def explore() -> list[dict]:
    return explore_parse() + explore_sidecar() + explore_read() + explore_life() + explore_chain()


INVARIANTS = {
    # Hostile bytes, a torn line, a corrupt sidecar: declined, never raised.
    "NeverRaises": "w.ok",
    # parse(shim_line(x)) = x, oracle from the record spec.
    "RoundTrip": 'w.kind = "parse" /\\ w.cls = "whole" => w.good',
    # The live dedup key (crash_pcs) equals the one --resume rebuilds from to_dict.
    "Reloads": "w.reload",
    # Every hex string to_dict saves reads back with int(s, 16).
    "HexReadsBack": "w.hex",
    # The newest complete line is reported: never a torn, glued or cut one.
    "NewestComplete": 'w.kind = "read" => w.good',
    "PeekKeeps": "w.kept",
    "DrainOnce": "w.once",
    # Op sequences: every peek / drain returns what the contract says.
    "ReadsAsAppended": "w.reads",
    # $__AFL_CRASH_SYM_OUT is ours only between enable() and close().
    "EnvRestored": "w.env",
    # An owned sink is gone after close(), even if a target crashes later.
    "FileGone": "w.gone",
    "NoFdLeak": "w.fds",
}
