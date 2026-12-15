"""JPEG 2000 header boxes, tile-parts and rare marker segments.

``jpeg2000_chunk_mutate`` edits SIZ/COD/QCD/cdef and swaps JP2 boxes. It never
writes the segments that carry most of OpenJPEG's and FFmpeg's j2k parsing
state. One draw here edits one of them, with its own length field honest or
lying:

  jp2h   IHDR   height, width, components, bit depth, compression, flags
         BPCC   per-component depths, count vs IHDR.nc
         COLR   method 1 (enumCS) / 2 (ICC, size at edges)
         PCLR   palette: entries, columns, bit depths, cmap rows
  box    BOXSIZE  LBox 0 (to EOF) / 1 (XLBox) / short / past EOF
  main   MARKER   COC QCC RGN POC TLM PLT PLM PPM PPT CRG COM inserted before SOT
  tile   SOT      Isot, Psot (0, short, past EOF), TPsot, TNsot
  COD    COD      progression, layers, MCT, levels, code-block exponents, style

        FF4F SOC | FF51 SIZ | FF52 COD | FF5C QCD | <MARKER> | FF90 SOT ...
"""

from __future__ import annotations

import re
import struct
from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import TypeVar

from fuzzer_tool.core.mutations.jxl import Box, pack_box, read_box
from fuzzer_tool.core.rand_pool import RandPool

T = TypeVar("T")

JP2_SIG = b"\x00\x00\x00\x0cjP  \r\n\x87\n"
SOC = b"\xff\x4f"
SOT = b"\xff\x90"
COD = b"\xff\x52"
SOT_HEAD = SOT + b"\x00\x0a"
SOT_LEN = 12  # marker + Lsot + Isot + Psot + TPsot + TNsot
MAX_BOXES = 64
MAX_TILES = 8
U16_MAX = 0xFFFF
U32_MAX = 0xFFFFFFFF
EDGES16 = (0, 1, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, U16_MAX)
EDGES32 = (0, 1, 0x7FFFFFFF, 0x80000000, U32_MAX)
IHDR_LEN = 14
ICC_MAX = 64
COM_MAX = 40
PALETTE_ROWS = (0, 1, 4, 256, 1024, 1025)
ENUM_CS = (0, 12, 14, 16, 17, 18, 20, 21, 24, 0xFF, U32_MAX)
# COC QCC RGN POC TLM PLT PLM PPM PPT CRG COM, in the order of the draw
MARKER_NAMES = ("COC", "QCC", "RGN", "POC", "TLM", "PLT", "PLM", "PPM", "PPT", "CRG", "COM")
MARKER_CODES = dict(
    zip(
        MARKER_NAMES,
        (0x53, 0x5D, 0x5E, 0x5F, 0x55, 0x58, 0x57, 0x60, 0x61, 0x63, 0x64),
        strict=True,
    )
)
COD_FIELDS = (  # name, offset from the COD marker, width
    ("order", 5, 1),
    ("layers", 6, 2),
    ("mct", 8, 1),
    ("levels", 9, 1),
    ("xcb", 10, 1),
    ("ycb", 11, 1),
    ("style", 12, 1),
    ("transform", 13, 1),
)
COD_MIN = 14


class Jp2Op(IntEnum):
    """Operation; values are the RNG draw."""

    IHDR = 0
    BPCC = 1
    COLR = 2
    PCLR = 3
    BOXSIZE = 4
    MARKER = 5
    SOT = 6
    COD = 7


class Len(IntEnum):
    """Whether a marker's Lxxx follows its body."""

    HONEST = 0
    SHORT = 1
    LONG = 2


def _pick(seq: Sequence[T], rng: RandPool) -> T:
    return seq[rng.randint(0, len(seq) - 1)]


def _parse(data: bytes) -> tuple[list[Box], bytes] | None:
    """(top-level boxes, trailing bytes) of a JP2 file."""
    if not data.startswith(JP2_SIG):
        return None

    boxes: list[Box] = []
    pos = len(JP2_SIG)
    while len(boxes) < MAX_BOXES:
        got = read_box(data, pos)
        if got is None:
            break
        boxes.append(got[0])
        pos = got[1]
    return boxes, data[pos:]


def _children(payload: bytes) -> list[Box]:
    out: list[Box] = []
    pos = 0
    while len(out) < MAX_BOXES:
        got = read_box(payload, pos)
        if got is None:
            break
        out.append(got[0])
        pos = got[1]
    return out


def _render(boxes: list[Box], tail: bytes) -> bytes:
    return JP2_SIG + b"".join(pack_box(b.typ, b.payload) for b in boxes) + tail


def _jp2h(boxes: list[Box]) -> tuple[int, list[Box]] | None:
    for i, b in enumerate(boxes):
        if b.typ == b"jp2h":
            return i, _children(b.payload)
    return None


def _set_header(boxes: list[Box], at: int, kids: list[Box]) -> list[Box]:
    body = b"".join(pack_box(k.typ, k.payload) for k in kids)
    return [*boxes[:at], Box(b"jp2h", body), *boxes[at + 1 :]]


def _ihdr(kids: list[Box], rng: RandPool) -> list[Box] | None:
    """One IHDR field at an edge."""
    at = next((i for i, k in enumerate(kids) if k.typ == b"ihdr"), None)
    if at is None or len(kids[at].payload) != IHDR_LEN:
        return None

    buf = bytearray(kids[at].payload)
    field = rng.randint(0, 6)
    if field < 2:  # height, width
        struct.pack_into(">I", buf, field * 4, _pick(EDGES32, rng))
    elif field == 2:  # components
        struct.pack_into(">H", buf, 8, _pick(EDGES16, rng))
    else:  # bpc, C (compression), UnkC, IPR
        buf[7 + field] = _pick((0, 1, 7, 0x7F, 0x80, 0xFF), rng)
    kids[at] = Box(b"ihdr", bytes(buf))
    return kids


def _bpcc(kids: list[Box], rng: RandPool) -> list[Box]:
    """Add a bits-per-component box whose count may not match IHDR."""
    count = _pick((0, 1, 3, 4, 16, 255), rng)
    kids.append(Box(b"bpcc", bytes(_pick((0, 7, 0x80, 0x87, 0xFF), rng) for _ in range(count))))
    return kids


def _colr(kids: list[Box], rng: RandPool) -> list[Box]:
    """Replace colr with an enumerated or ICC specification."""
    method = _pick((1, 2, 3, 0, 0xFF), rng)
    head = bytes([method, rng.randint(0, 255), rng.randint(0, 3)])
    if method == 1:
        body = head + struct.pack(">I", _pick(ENUM_CS, rng))
    else:
        icc = rng.randbytes(rng.randint(0, ICC_MAX))
        size = _pick((len(icc), 0, U32_MAX, len(icc) + 1), rng)
        body = head + struct.pack(">I", size) + icc
    kids = [k for k in kids if k.typ != b"colr"]
    kids.append(Box(b"colr", body))
    return kids


def _pclr(kids: list[Box], rng: RandPool) -> list[Box]:
    """Add a palette and a component mapping that may point past it."""
    entries = _pick(PALETTE_ROWS, rng)
    cols = _pick((0, 1, 3, 4, 255), rng)
    depths = bytes(_pick((0, 7, 0x87, 0xFF), rng) for _ in range(cols))
    rows = bytes(min(entries, 8) * cols)
    pclr = struct.pack(">HB", entries, cols) + depths + rows
    cmap = b"".join(
        struct.pack(
            ">HBB", _pick((0, 1, U16_MAX), rng), _pick((0, 1, 2), rng), _pick((0, 1, 255), rng)
        )
        for _ in range(rng.randint(0, 4))
    )
    return [*kids, Box(b"pclr", pclr), Box(b"cmap", cmap)]


def _header_edit(
    data: bytes, edit: Callable[[list[Box], RandPool], list[Box] | None], rng: RandPool
) -> bytes | None:
    parsed = _parse(data)
    if parsed is None:
        return None

    boxes, tail = parsed
    head = _jp2h(boxes)
    if head is None:
        return None

    at, kids = head
    new = edit(kids, rng)
    if new is None:
        return None
    return _render(_set_header(boxes, at, new), tail)


def _boxsize(data: bytes, rng: RandPool) -> bytes | None:
    parsed = _parse(data)
    if parsed is None or not parsed[0]:
        return None

    boxes, tail = parsed
    at = rng.randint(0, len(boxes) - 1)
    out = bytearray(JP2_SIG)
    for i, b in enumerate(boxes):
        real = 8 + len(b.payload)
        if i != at:
            out += pack_box(b.typ, b.payload)
            continue
        mode = rng.randint(0, 3)
        if mode == 0:
            out += struct.pack(">I", 0) + b.typ + b.payload
        elif mode == 1:
            xl = _pick((real + 8, 0, 1, U32_MAX), rng)
            out += struct.pack(">I", 1) + b.typ + struct.pack(">Q", xl) + b.payload
        elif mode == 2:
            out += struct.pack(">I", rng.randint(2, 7)) + b.typ + b.payload
        else:
            out += struct.pack(">I", real + _pick((1, 0x1000), rng)) + b.typ + b.payload
    return bytes(out) + tail


def _stream_span(data: bytes) -> tuple[int, int] | None:
    """(start, end) of the codestream inside *data*."""
    if data.startswith(SOC):
        return 0, len(data)

    parsed = _parse(data)
    if parsed is None:
        return None

    pos = len(JP2_SIG)
    for box in parsed[0]:
        head = 8
        size = 8 + len(box.payload)
        if box.typ == b"jp2c":
            return pos + head, pos + size
        pos += size
    return None


def _marker_body(name: str, rng: RandPool) -> bytes:
    """Body (after Lxxx) of one marker segment, shaped like the spec."""
    comps = _pick((1, 3, 4), rng)
    if name == "COC":
        return bytes([_pick((0, 1, 3, 255), rng), 0, 5, 4, 4, 0, 1])
    if name == "QCC":
        return bytes([_pick((0, 1, 3, 255), rng), 0x42]) + rng.randbytes(rng.randint(0, 8))
    if name == "RGN":
        return bytes([_pick((0, 1, 255), rng), _pick((0, 1, 255), rng), _pick((0, 1, 255), rng)])
    if name == "POC":
        rows = rng.randint(0, 3)
        return b"".join(
            struct.pack(
                ">BBHBBB", _pick((0, 5, 33, 255), rng), 0, _pick((0, 1, U16_MAX), rng), 32, comps, 5
            )
            for _ in range(rows)
        )
    if name == "TLM":
        pairs = b"".join(
            struct.pack(">BI", rng.randint(0, 3), _pick(EDGES32, rng)) for _ in range(2)
        )
        return bytes([0, 0x50]) + pairs
    if name in ("PLT", "PLM"):
        return bytes([0]) + bytes(
            _pick((0, 1, 0x7F, 0x80, 0xFF), rng) for _ in range(rng.randint(0, 12))
        )
    if name in ("PPM", "PPT"):
        return (
            bytes([0]) + struct.pack(">I", _pick(EDGES32, rng)) + rng.randbytes(rng.randint(0, 12))
        )
    if name == "CRG":
        return b"".join(
            struct.pack(">HH", _pick(EDGES16, rng), _pick(EDGES16, rng)) for _ in range(comps)
        )
    return struct.pack(">H", _pick((0, 1, 0xFFFF), rng)) + rng.randbytes(rng.randint(0, COM_MAX))


def _segment(name: str, rng: RandPool) -> bytes:
    body = _marker_body(name, rng)
    mode = Len(rng.randint(0, len(Len) - 1))
    size = {Len.HONEST: 2 + len(body), Len.SHORT: rng.randint(0, 2), Len.LONG: U16_MAX}[mode]
    return b"\xff" + bytes([MARKER_CODES[name]]) + struct.pack(">H", size) + body


def _marker(stream: bytes, rng: RandPool) -> bytes | None:
    """Insert one marker segment before the first SOT."""
    at = stream.find(SOT_HEAD)
    if at < 0 or not stream.startswith(SOC):
        return None
    return stream[:at] + _segment(_pick(MARKER_NAMES, rng), rng) + stream[at:]


def _sot(stream: bytes, rng: RandPool) -> bytes | None:
    """Edit one tile-part header."""
    hits = [m.start() for m in re.finditer(re.escape(SOT_HEAD), stream)][:MAX_TILES]
    if not hits:
        return None

    at = _pick(hits, rng)
    if at + SOT_LEN > len(stream):
        return None

    buf = bytearray(stream)
    field = rng.randint(0, 3)
    if field == 0:
        struct.pack_into(">H", buf, at + 4, _pick(EDGES16, rng))
    elif field == 1:
        psot = _pick((0, 1, 13, 14, 0x100, U32_MAX, len(stream)), rng)
        struct.pack_into(">I", buf, at + 6, psot)
    else:
        buf[at + 10 + field - 2] = _pick((0, 1, 2, 0x7F, 0xFF), rng)
    return bytes(buf)


def _cod(stream: bytes, rng: RandPool) -> bytes | None:
    """One COD field at an edge."""
    at = stream.find(COD)
    if at < 0 or at + COD_MIN > len(stream):
        return None

    _, off, width = _pick(COD_FIELDS, rng)
    buf = bytearray(stream)
    edges = EDGES16 if width == 2 else (0, 1, 2, 5, 31, 32, 33, 0x7F, 0x80, 0xFF)
    value = _pick(edges, rng) & ((1 << (8 * width)) - 1)
    buf[at + off : at + off + width] = value.to_bytes(width, "big")
    return bytes(buf)


def _on_stream(
    data: bytes, edit: Callable[[bytes, RandPool], bytes | None], rng: RandPool
) -> bytes | None:
    span = _stream_span(data)
    if span is None:
        return None

    new = edit(data[span[0] : span[1]], rng)
    if new is None:
        return None
    if span[1] - span[0] == len(data):
        return new
    return _fit_jp2c(data, span, new)


def _fit_jp2c(data: bytes, span: tuple[int, int], new: bytes) -> bytes:
    """Replace the jp2c payload and rewrite its LBox to match."""
    start, end = span
    box_start = start - 8
    lbox = struct.unpack_from(">I", data, box_start)[0]
    head = struct.pack(">I", 8 + len(new)) if lbox else struct.pack(">I", 0)
    return data[:box_start] + head + data[box_start + 4 : start] + new + data[end:]


def mutate_jp2_struct(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Apply one JP2 box / codestream structure edit; None if declined.

    Draw order: operation, then the operation's own draws.
    """
    op = Jp2Op(rng.randint(0, len(Jp2Op) - 1))
    out = _apply(op, data, rng)
    if out is None or out == data or len(out) > max_len:
        return None
    return out


def _apply(op: Jp2Op, data: bytes, rng: RandPool) -> bytes | None:
    boxes = {
        Jp2Op.IHDR: _ihdr,
        Jp2Op.BPCC: _bpcc,
        Jp2Op.COLR: _colr,
        Jp2Op.PCLR: _pclr,
    }
    if op in boxes:
        return _header_edit(data, boxes[op], rng)
    if op is Jp2Op.BOXSIZE:
        return _boxsize(data, rng)

    edits = {Jp2Op.MARKER: _marker, Jp2Op.SOT: _sot, Jp2Op.COD: _cod}
    return _on_stream(data, edits[op], rng)
