"""TLA+ model of the ELF readers (``core/elf.py``), explored by running the real code.

``tools/tla_extract.py elf --check``. Each state is one real reader call on a
synthetic ELF64-LE image: whole, cut at every length, or with one header field
set to a hostile value. Three layouts: section table last (as linkers write
it), first (so cuts land in payloads), and with 40-byte entries (the minimum
the readers accept; sh_link and sh_entsize fall outside it). States merge by
outcome; ``op`` keeps the first witness.

    image ──► [whole | cut n | field := hostile] ──► reader ──► state
                                                         ok / good / sub / inb
"""

from __future__ import annotations

import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fuzzer_tool.core import elf

BASE = 0x400000  # vaddr = BASE + file offset, one PT_LOAD over the image
ENT_FULL = 64  # sizeof(Elf64_Shdr)
ENT_MIN = 40  # smallest e_shentsize the readers accept
LAYOUTS = (("last", ENT_FULL), ("first", ENT_FULL), ("last", ENT_MIN))
# 40-byte entries: a read past entry +40 only leaves the image from the last
# entry, so the short layout is also built with each section's header last.

_EHDR = "<HHIQQQIHHHHHH"
_PHDR = "<IIQQQQQQ"
_SHDR = "<IIQQQQIIQQ"
_SYM = "<IBBHQQ"
_PHDR_SIZE = 56

# Section-header field -> (offset in the entry, struct code).
SH_FIELDS = {
    "sh_name": (0, "<I"),
    "sh_type": (4, "<I"),
    "sh_offset": (24, "<Q"),
    "sh_size": (32, "<Q"),
    "sh_link": (40, "<I"),
    "sh_entsize": (56, "<Q"),
}
EH_FIELDS = {
    "e_phoff": (32, "<Q"),
    "e_shoff": (40, "<Q"),
    "e_phentsize": (54, "<H"),
    "e_phnum": (56, "<H"),
    "e_shentsize": (58, "<H"),
    "e_shnum": (60, "<H"),
    "e_shstrndx": (62, "<H"),
}

TRACE_PC = "__sanitizer_cov_trace_pc"
LAYOUT_MARK = "__afl_shm_layout_3"
GUARDS = ("__start___sancov_guards", "__stop___sancov_guards")
GUARD_BYTES = 8
GLIBC = b"GLIBC_2.34"
LIBC = b"libc.so.6"
RUNPATH = b"/opt/lib:$ORIGIN/lib"
DT_NEEDED, DT_RUNPATH = 1, 29
BUILD_ID = bytes(range(1, 21))
RODATA = struct.pack("<QQ", 0x0A1A0A0D474E5089, 0xDEADBEEFCAFEBABE)
DATA = struct.pack("<QQ", 0x1122334455667788, 0x0123456789ABCDEF)

# .text: push; call rel32 -> the trace-pc stub at +16; nops; ret.
CALL_AT, STUB_AT, TEXT_LEN = 1, 16, 32
TEXT = bytearray(b"\x90" * TEXT_LEN)
TEXT[0] = 0x55
TEXT[CALL_AT : CALL_AT + 5] = b"\xe8" + struct.pack("<i", STUB_AT - CALL_AT - 5)
TEXT[STUB_AT] = 0xC3
TEXT = bytes(TEXT)


@dataclass
class Image:
    """A built ELF and where each part landed (offsets, vaddrs, header slots)."""

    data: bytearray = field(default_factory=bytearray)
    off: dict[str, int] = field(default_factory=dict)
    idx: dict[str, int] = field(default_factory=dict)
    size: dict[str, int] = field(default_factory=dict)
    shoff: int = 0
    ent: int = ENT_FULL

    def addr(self, name: str) -> int:
        return BASE + self.off[name]

    def place(self, name: str, blob: bytes, align: int = 8) -> None:
        self.data += bytes(-len(self.data) % align)
        self.off[name] = len(self.data)
        self.size[name] = len(blob)
        self.data += blob

    def sh_at(self, name: str) -> int:
        return self.shoff + self.idx[name] * self.ent


def _strtab(names: list[str]) -> tuple[bytes, dict[str, int]]:
    blob, at = b"\x00", {}
    for name in names:
        at[name] = len(blob)
        blob += name.encode() + b"\x00"
    return blob, at


def _syms(rows: list[tuple[int, int, int, int, int]]) -> bytes:
    """Null symbol, then (st_name, st_info, st_shndx, st_value, st_size) rows."""
    return bytes(24) + b"".join(struct.pack(_SYM, n, i, 0, s, v, z) for n, i, s, v, z in rows)


_FUNC, _GLOBAL_FUNC = 0x02, 0x12
# Section order fixes every index; .shstrtab is last.
SECTIONS = (
    ".text", ".plt", ".rodata", ".got", ".data", ".note.gnu.build-id", ".interp",
    ".dynstr", ".dynsym", ".dynamic", ".gnu.version_r", ".rela.plt",
    ".strtab", ".symtab", ".shstrtab",
)  # fmt: skip


def _header_order(tail: str) -> list[str]:
    """SECTIONS with *tail* moved to the last header slot."""
    return [s for s in SECTIONS if s != tail] + [tail]


def _payloads(img: Image, tail: str) -> None:
    """Every section body, placed in SECTIONS order; headers in _header_order."""
    idx = {name: i + 1 for i, name in enumerate(_header_order(tail))}
    img.idx = idx
    img.place(".text", TEXT, 16)
    img.place(".plt", bytes(16), 16)
    img.place(".rodata", RODATA)
    img.place(".got", bytes(8))
    img.place(".data", DATA)
    note = struct.pack("<III", 4, len(BUILD_ID), 3) + b"GNU\x00" + BUILD_ID
    img.place(".note.gnu.build-id", note, 4)
    img.place(".interp", b"/lib/ld.so\x00", 1)

    dynstr, dat = _strtab([LIBC.decode(), "puts", "exported", GLIBC.decode(), RUNPATH.decode()])
    img.place(".dynstr", dynstr, 1)
    dyn_rows = [(dat["puts"], _GLOBAL_FUNC, 0, 0, 0)]
    dyn_rows.append((dat["exported"], _GLOBAL_FUNC, idx[".text"], img.addr(".text") + 8, 4))
    img.place(".dynsym", _syms(dyn_rows))
    dyn = (DT_NEEDED, dat[LIBC.decode()], DT_RUNPATH, dat[RUNPATH.decode()], 0, 0)
    img.place(".dynamic", struct.pack("<6Q", *dyn))
    vernaux = struct.pack("<IHHII", 0, 0, 2, dat[GLIBC.decode()], 0)
    img.place(".gnu.version_r", struct.pack("<HHIII", 1, 1, dat[LIBC.decode()], 16, 0) + vernaux)
    img.place(".rela.plt", struct.pack("<QQQ", img.addr(".got"), (1 << 32) | 7, 0))

    names = ["main", TRACE_PC, *GUARDS, LAYOUT_MARK]
    strtab, sat = _strtab(names)
    img.place(".strtab", strtab, 1)
    text, data = img.addr(".text"), img.addr(".data")
    rows = [(sat["main"], _FUNC, idx[".text"], text, STUB_AT)]
    rows.append((sat[TRACE_PC], _FUNC, idx[".text"], text + STUB_AT, 1))
    rows.append((sat[GUARDS[0]], 0, idx[".data"], data, 0))
    rows.append((sat[GUARDS[1]], 0, idx[".data"], data + GUARD_BYTES, 0))
    rows.append((sat[LAYOUT_MARK], 0x10, idx[".data"], data, 0))
    img.place(".symtab", _syms(rows))


def _plt(img: Image) -> bytes:
    """``jmp *[rip+rel32]`` onto the .got slot, padded to 16 bytes."""
    rel = img.addr(".got") - (img.addr(".plt") + 6)
    return b"\xff\x25" + struct.pack("<i", rel) + b"\x90" * 10


# name -> (sh_type, sh_flags, sh_link name, sh_entsize)
_SH_META = {
    ".text": (1, 0x6, None, 0), ".plt": (1, 0x6, None, 16), ".rodata": (1, 0x2, None, 0),
    ".got": (1, 0x3, None, 8), ".data": (1, 0x3, None, 0),
    ".note.gnu.build-id": (7, 0x2, None, 0), ".interp": (1, 0x2, None, 0),
    ".dynstr": (3, 0x2, None, 0), ".dynsym": (11, 0x2, ".dynstr", 24),
    ".dynamic": (6, 0x3, ".dynstr", 16), ".gnu.version_r": (0x6FFFFFFE, 0x2, ".dynstr", 0),
    ".rela.plt": (4, 0x2, ".dynsym", 24), ".strtab": (3, 0, None, 0),
    ".symtab": (2, 0, ".strtab", 24), ".shstrtab": (3, 0, None, 0),
}  # fmt: skip


def _shdrs(img: Image, shstr: dict[str, int]) -> bytes:
    rows = [bytes(ENT_FULL)]
    for name in sorted(SECTIONS, key=img.idx.__getitem__):
        sh_type, flags, link, ent = _SH_META[name]
        link_idx = img.idx[link] if link else 0
        off = img.off[name]
        row = struct.pack(
            _SHDR, shstr[name], sh_type, flags, BASE + off, off, img.size[name], link_idx, 0, 8, ent
        )
        rows.append(row)
    return b"".join(r[: img.ent] for r in rows)


def _phdrs(img: Image, n: int) -> bytes:
    got, note = img.off[".got"], img.off[".note.gnu.build-id"]
    interp = img.off[".interp"]
    note_len = 12 + 4 + len(BUILD_ID)
    rows = [
        (3, 4, interp, BASE + interp, BASE + interp, 11, 11, 1),
        (1, 7, 0, BASE, BASE, n, n, 0x1000),
        (4, 4, note, BASE + note, BASE + note, note_len, note_len, 4),
        (0x6474E552, 4, got, BASE + got, BASE + got, 8, 8, 1),
    ]
    return b"".join(struct.pack(_PHDR, *r) for r in rows)


PHNUM = 4


_DEFAULT_TAIL = ".shstrtab"


def build(where: str = "last", ent: int = ENT_FULL, tail: str = _DEFAULT_TAIL) -> Image:
    """The test image: ET_DYN x86-64, PT_INTERP, every section a reader looks at."""
    img = Image(ent=ent)
    head = 64 + PHNUM * _PHDR_SIZE
    table = (len(SECTIONS) + 1) * ent
    img.data = bytearray(head)
    if where == "first":
        img.shoff = head
        img.data += bytes(table)
    _payloads(img, tail)

    shstrtab, shat = _strtab(list(SECTIONS))
    img.place(".shstrtab", shstrtab, 1)

    if where == "last":
        img.data += bytes(-len(img.data) % 8)
        img.shoff = len(img.data)
        img.data += bytes(table)
    return _finish(img, shat)


def _finish(img: Image, shat: dict[str, int]) -> Image:
    plt = img.off[".plt"]
    img.data[plt : plt + 16] = _plt(img)
    n = len(img.data)
    ehdr = struct.pack(
        _EHDR, 3, 62, 1, img.addr(".text"), 64, img.shoff, 0, 64,
        _PHDR_SIZE, PHNUM, img.ent, len(SECTIONS) + 1, img.idx[".shstrtab"],
    )  # fmt: skip
    img.data[:64] = b"\x7fELF\x02\x01\x01" + bytes(9) + ehdr
    img.data[64 : 64 + PHNUM * _PHDR_SIZE] = _phdrs(img, n)
    sh = _shdrs(img, shat)
    img.data[img.shoff : img.shoff + len(sh)] = sh
    return img


# ── Readers and what each must return on the whole image ──


@dataclass(frozen=True)
class Reader:
    """One public reader: how to call it, its decline values, its result shape."""

    call: Callable[[bytes, str, Image], object]
    declines: tuple = (None,)
    norm: Callable[[object], object] = lambda r: r


def _ft(r):
    return (
        None if r is None else list(zip(r.starts.tolist(), r.ends.tolist(), r.names, strict=True))
    )


def _list(r):
    return None if r is None else list(r)


def _dr(r):
    return None if r is None else (list(r.spans), r.shim_isolated)


READERS: dict[str, Reader] = {
    "machine_arch": Reader(lambda b, p, i: elf.machine_arch(b)),
    "func_table": Reader(lambda b, p, i: elf.func_table(b), norm=_ft),
    "plt_map": Reader(lambda b, p, i: elf.plt_map(b), ({},), lambda r: sorted(r.items())),
    "data_ranges": Reader(lambda b, p, i: elf.data_ranges(b), norm=_dr),
    "needed_libs": Reader(lambda b, p, i: elf.needed_libs(b), (None, ()), _list),
    "runpaths": Reader(lambda b, p, i: elf.runpaths(b), (None, ()), _list),
    "runpath_kind": Reader(lambda b, p, i: elf.runpath_kind(b)),
    "word_section_spans": Reader(lambda b, p, i: elf.word_section_spans(b), ([],)),
    "exec_section_spans": Reader(lambda b, p, i: elf.exec_section_spans(b), ([],)),
    "find_load_segment": Reader(lambda b, p, i: elf.find_load_segment(b, i.addr(".text"))),
    "find_text_section": Reader(lambda b, p, i: elf._find_text_section(b)),
    "exec_sections": Reader(lambda b, p, i: list(elf._iter_exec_sections(b)), ([],)),
    "glibc_from_verneed": Reader(lambda b, p, i: elf._glibc_from_verneed(b)),
    "exported_names": Reader(lambda b, p, i: elf.exported_names(p), (frozenset(),), sorted),
    "symbol_names": Reader(lambda b, p, i: elf._symbol_names(p), ([],)),
    "build_id": Reader(lambda b, p, i: elf.build_id(p)),
    "glibc_build_version": Reader(lambda b, p, i: elf.glibc_build_version(p), ("",)),
    "trace_pc_call_sites": Reader(lambda b, p, i: elf.trace_pc_call_sites(p)),
    "guard_count": Reader(lambda b, p, i: elf.parse_sancov_guard_count(p)),
    "guard_status": Reader(lambda b, p, i: elf.sancov_guard_status(p), ("unknown", "absent")),
    "is_elf_executable": Reader(lambda b, p, i: elf.is_elf_executable(p), (False,)),
    "text_size": Reader(lambda b, p, i: elf._text_size(p)),
}


_DECLINES = {k: tuple(r.norm(d) for d in r.declines) for k, r in READERS.items()}


def expected(img: Image) -> dict[str, object]:
    """Each reader's result on the whole image, from the builder (not the readers)."""
    text, n = img.addr(".text"), len(img.data)
    o, s = img.off, img.size
    span = [(o[k], o[k] + s[k]) for k in (".rodata", ".data")]
    names = ["main", TRACE_PC, *GUARDS, LAYOUT_MARK]
    return {
        "machine_arch": "x86_64",
        "func_table": [
            (text, text + STUB_AT, "main"),
            (text + STUB_AT, text + STUB_AT + 1, TRACE_PC),
        ],
        "plt_map": [("puts", img.addr(".plt"))],
        "data_ranges": ([(img.addr(".data"), len(DATA))], False),
        "needed_libs": [LIBC],
        "runpaths": RUNPATH.split(b":"),
        "runpath_kind": elf.RunpathKind.RUNPATH,
        "word_section_spans": span,
        "exec_section_spans": [(o[".text"], o[".text"] + TEXT_LEN), (o[".plt"], o[".plt"] + 16)],
        "find_load_segment": (BASE, n, n),
        "find_text_section": (TEXT, text, TEXT_LEN),
        "exec_sections": [
            (b".text", text, o[".text"], TEXT_LEN),
            (b".plt", img.addr(".plt"), o[".plt"], 16),
        ],
        "glibc_from_verneed": (2, 34),
        "exported_names": ["exported"],
        "symbol_names": ["", *names, "puts", "exported"],
        "build_id": BUILD_ID,
        "glibc_build_version": "2.34",
        "trace_pc_call_sites": 1,
        "guard_count": GUARD_BYTES // 4,
        "guard_status": "present",
        "is_elf_executable": True,
        "text_size": TEXT_LEN,
    }


def universe(img: Image, want: dict[str, object]) -> dict[str, object]:
    """What a cut image may still yield: *want*, widened by documented fallbacks.

    func_table falls back to .dynsym when .symtab is unreadable.
    """
    text = img.addr(".text")
    pool = dict(want)
    pool["func_table"] = [*want["func_table"], (text + 8, text + 12, "exported")]
    return pool


def _part(got, want) -> bool:
    """*got* is *want*, a prefix of its bytes, a subset of its list, or so field-wise.

    Example: a cut .text reads as (b"\x55\xe8", addr, 32) against (TEXT, addr, 32).
    """
    if got == want:
        return True
    if isinstance(got, bytes) and isinstance(want, bytes):
        return want.startswith(got)
    if isinstance(got, list) and isinstance(want, list):
        return all(any(_part(g, w) for w in want) for g in got)
    if isinstance(got, tuple) and isinstance(want, tuple) and len(got) == len(want):
        return all(_part(g, w) for g, w in zip(got, want, strict=True))
    return False


def _subset(got, want, declines) -> bool:
    """A cut image may decline or return part of the whole image's result, nothing else."""
    return got in declines or _part(got, want)


def _spans_ok(kind: str, got, n: int) -> bool:
    """word/exec_section_spans promise spans clamped to the image."""
    if kind not in ("word_section_spans", "exec_section_spans") or not isinstance(got, list):
        return True
    return all(0 <= lo <= hi <= n for lo, hi in got)


# ── Inputs ──

_INDEX_FIELDS = ("e_shnum", "e_shstrndx", "e_phnum", "sh_link")
_SHNUM = len(SECTIONS) + 1


def _values(width: int, n: int, name: str = "") -> list[int]:
    """Edge values for a *width*-byte field; every section index for index fields."""
    top = (1 << (8 * width)) - 1
    vals = {0, 1, 8, 24, 39, 40, 63, 64, n - 1, n, n + 1, 1 << (8 * width - 1), top}
    if name.endswith(_INDEX_FIELDS):
        vals |= set(range(_SHNUM + 2))
    return sorted(v & top for v in vals)


def _poke(data: bytearray, at: int, code: str, value: int) -> bytes | None:
    """*data* with *value* packed at *at*; None when the slot is past the image."""
    width = struct.calcsize(code)
    if at + width > len(data):
        return None
    out = bytearray(data)
    struct.pack_into(code, out, at, value)
    return bytes(out)


def _field_inputs(img: Image, only: tuple[str, ...] = SECTIONS):
    """(class, witness, bytes) for every header field set to every hostile value.

    *only* limits the section headers poked; the ELF header is always.
    """
    n = len(img.data)
    for name, (at, code) in EH_FIELDS.items():
        for v in _values(struct.calcsize(code), n, name):
            yield name, f"{name}={v:#x}", _poke(img.data, at, code, v)

    for sec in only:
        base = img.sh_at(sec)
        for name, (at, code) in SH_FIELDS.items():
            for v in _values(struct.calcsize(code), n, name):
                cls = f"{sec}.{name}"
                yield cls, f"{cls}={v:#x}", _poke(img.data, base + at, code, v)


def inputs(img: Image, tail: str | None = None):
    """(class, witness, bytes): the whole image, every cut, every hostile field.

    With *tail* (a rotated short layout) only what the rotation changes: the
    whole image and the ELF header and *tail*'s header fields. Cuts all land
    before the table there, and other headers are poked in the base layout.
    """
    data = bytes(img.data)
    yield "whole", "whole", data
    if tail is None:
        for size in range(len(data)):
            yield "cut", f"cut={size}", data[:size]
    for cls, wit, blob in _field_inputs(img, SECTIONS if tail is None else (tail,)):
        if blob is not None:
            yield cls, wit, blob


# ── States ──


def _run(kind: str, reader: Reader, blob: bytes, path: str, img: Image):
    """(ok, result, error name): one real call."""
    try:
        return True, reader.norm(reader.call(blob, path, img)), ""
    except Exception as exc:  # noqa: BLE001  (the outcome under test)
        return False, None, type(exc).__name__


def _state(kind, cls, wit, lay, blob, outcome, want, pool) -> dict:
    ok, got, err = outcome
    return dict(
        kind=kind,
        lay=lay,
        cls=cls,
        op=wit,
        ok=ok,
        good=ok and got == want,
        sub=ok and _subset(got, pool, _DECLINES[kind]),
        inb=_spans_ok(kind, got, len(blob)),
        err=err,
    )


def _layout(where: str, ent: int, tail: str, tmp: Path, out: dict) -> None:
    img = build(where, ent, tail)
    lay = f"{where}{ent}"
    want = expected(img)
    pool = universe(img, want)
    path = str(tmp / f"{lay}.elf")
    for cls, wit, blob in inputs(img, None if tail == _DEFAULT_TAIL else tail):
        Path(path).write_bytes(blob)
        for kind, reader in READERS.items():
            outcome = _run(kind, reader, blob, path, img)
            s = _state(kind, cls, f"{tail} {wit}", lay, blob, outcome, want[kind], pool[kind])
            key = (kind, lay, cls, s["ok"], s["good"], s["sub"], s["inb"], s["err"])
            out.setdefault(key, s)


def explore(layouts: tuple[tuple[str, int], ...] = LAYOUTS) -> list[dict]:
    """Every layout x input x reader; states merge by outcome."""
    out: dict[tuple, dict] = {}
    with tempfile.TemporaryDirectory(prefix="tla_elf_") as tmp:
        for where, ent in layouts:
            tails = SECTIONS if ent == ENT_MIN else (_DEFAULT_TAIL,)
            for tail in tails:
                _layout(where, ent, tail, Path(tmp), out)
    return list(out.values())


INVARIANTS = {
    # A hostile binary is declined, never raised out of a reader.
    "NeverRaises": "w.ok",
    # Non-vacuity: every reader parses the image as built (64-byte entries).
    "ParsesAsBuilt": 'w.cls = "whole" /\\ w.lay # "last40" => w.good',
    # A cut image declines or yields part of the whole result: nothing invented.
    "NoPhantom": 'w.cls = "cut" => w.sub',
    "SpansInImage": "w.inb",
}
