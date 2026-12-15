"""JPEG XL container boxes and codestream header fields.

Two shapes reach a decoder: a bare codestream (``FF 0A``) and an ISO-BMFF-like
container. Byte-level operators rarely produce the second from the first, so
nothing reached the box parser. One draw here edits one level:

  bare  FF 0A <SizeHeader bits> <ImageMetadata> <frames>
  box   00 00 00 0C 'JXL ' 0D 0A 87 0A | ftyp 'jxl ' | jxll | jxli | Exif | xml
        | jumb | jbrd | brob(type, brotli) | jxlc(codestream) or jxlp(idx, part)*

  WRAP      bare -> signature + ftyp + jxlc / jxlp parts
  SPLIT     codestream -> jxlp parts; index and last-bit lies
  JXLL      conformance level box (edge levels)
  JXLI      frame index box (varint counts and offsets at edges)
  BROB      Brotli-wrapped box carrying random bytes
  EXIF      Exif box: u32 TIFF offset at edges
  JBRD      JPEG reconstruction data box (random bytes)
  BOXSIZE   size 0 (to EOF) / 1 (64-bit) / short / past EOF on one box
  SIZE      SizeHeader value bits rewritten in place (same bit length)
  HDRFLIP   1-3 bit flips in the first bytes of the codestream

SizeHeader and ImageMetadata are bit-packed LSB-first and the frame starts on
the next byte after them, so a header edit must keep the bit length: SIZE
changes the value bits of the selector already chosen and swaps ratio codes
1..7; it never turns ``ratio`` to or from 0 (that adds or drops xsize bits).
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeVar

from fuzzer_tool.core.rand_pool import RandPool

T = TypeVar("T")

CODESTREAM_SIG = b"\xff\x0a"
CONTAINER_SIG = b"\x00\x00\x00\x0cJXL \r\n\x87\n"
FTYP_BOX = struct.pack(">I", 20) + b"ftyp" + b"jxl " + bytes(4) + b"jxl "
BOX_HDR = 8
LARGE_HDR = 16
U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF
LAST_PART = 0x80000000  # jxlp index high bit: final part
MAX_PARTS = 6
MAX_BOXES = 64
SIZE_BITS = (9, 13, 18, 30)  # SizeHeader U32 selector widths
SIZE_SEL_BITS = 2
SMALL_BITS = 5
RATIO_BITS = 3
RATIO_MAX = 7
FLIP_WINDOW = 24  # bytes after the signature where bit flips land
LEVEL_EDGES = (0, 4, 5, 10, 11, 255)
OFFSET_EDGES = (0, 1, 4, 8, 0xFFFF, U32_MAX)
VARINT_EDGES = (0, 1, 0x7F, 0x80, 0x3FFF, U32_MAX, U64_MAX)
BROB_INNER = (b"Exif", b"xml ", b"jumb", b"jxlc", b"jxlp", b"brob", b"ftyp")
RANDOM_MAX = 96


class JxlOp(IntEnum):
    """Operation; values are the RNG draw."""

    WRAP = 0
    SPLIT = 1
    JXLL = 2
    JXLI = 3
    BROB = 4
    EXIF = 5
    JBRD = 6
    BOXSIZE = 7
    SIZE = 8
    HDRFLIP = 9


class PartLie(IntEnum):
    """How jxlp indices relate to the real part order."""

    HONEST = 0
    NO_LAST = 1
    DUP_INDEX = 2
    GAP = 3
    REVERSED = 4
    EMPTY_PART = 5


class SizeLie(IntEnum):
    """Replacement for one box size field."""

    TO_EOF = 0
    LARGE = 1
    SHORT = 2
    PAST_EOF = 3


@dataclass
class Box:
    """One container box; the header is rebuilt on serialize."""

    typ: bytes
    payload: bytes


def _pick(seq: Sequence[T], rng: RandPool) -> T:
    return seq[rng.randint(0, len(seq) - 1)]


def pack_box(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", BOX_HDR + len(payload)) + typ + payload


def read_box(data: bytes, pos: int) -> tuple[Box, int] | None:
    """One box at *pos* and the offset after it; None on a bad header."""
    if pos + BOX_HDR > len(data):
        return None

    size, typ = struct.unpack_from(">I4s", data, pos)
    head = BOX_HDR
    if size == 1:
        if pos + LARGE_HDR > len(data):
            return None
        size, head = struct.unpack_from(">Q", data, pos + BOX_HDR)[0], LARGE_HDR
    elif size == 0:
        size = len(data) - pos
    if size < head or pos + size > len(data):
        return None
    return Box(typ, data[pos + head : pos + size]), pos + size


def parse_boxes(data: bytes) -> tuple[list[Box], bytes] | None:
    """(boxes, trailing bytes) of a container; None for anything else."""
    if not data.startswith(CONTAINER_SIG):
        return None

    boxes: list[Box] = []
    pos = len(CONTAINER_SIG)
    while len(boxes) < MAX_BOXES:
        got = read_box(data, pos)
        if got is None:
            break
        boxes.append(got[0])
        pos = got[1]
    return boxes, data[pos:]


def render(boxes: list[Box], tail: bytes = b"") -> bytes:
    return CONTAINER_SIG + b"".join(pack_box(b.typ, b.payload) for b in boxes) + tail


def _is_part(box: Box) -> bool:
    return box.typ in (b"jxlc", b"jxlp")


def _stream_of(box: Box) -> bytes:
    return box.payload[4:] if box.typ == b"jxlp" else box.payload


def _with_stream(box: Box, stream: bytes) -> Box:
    head = box.payload[:4] if box.typ == b"jxlp" else b""
    return Box(box.typ, head + stream)


def codestream(boxes: list[Box]) -> bytes:
    """All codestream bytes in box order."""
    return b"".join(_stream_of(b) for b in boxes if _is_part(b))


def _wrap(stream: bytes, rng: RandPool) -> list[Box]:
    return [Box(b"ftyp", FTYP_BOX[BOX_HDR:]), *_parts(stream, rng, PartLie.HONEST)]


def _parts(stream: bytes, rng: RandPool, lie: PartLie) -> list[Box]:
    """*stream* as jxlp parts (or one jxlc), indices following *lie*."""
    count = rng.randint(1, MAX_PARTS)
    if count == 1 and lie is PartLie.HONEST:
        return [Box(b"jxlc", stream)]

    cuts = sorted(rng.randint(0, len(stream)) for _ in range(count - 1))
    edges = [0, *cuts, len(stream)]
    chunks = [stream[a:b] for a, b in zip(edges, edges[1:], strict=False)]
    if lie is PartLie.EMPTY_PART:
        chunks.insert(rng.randint(0, len(chunks)), b"")

    idx = list(range(len(chunks)))
    if lie is PartLie.GAP:
        idx = [i * 2 for i in idx]
    if lie is PartLie.DUP_INDEX and len(idx) > 1:
        idx[-1] = idx[0]
    if lie is PartLie.REVERSED:
        idx.reverse()

    last = idx[-1] if lie is not PartLie.NO_LAST else -1
    return [
        Box(b"jxlp", struct.pack(">I", i | (LAST_PART if i == last else 0)) + c)
        for i, c in zip(idx, chunks, strict=True)
    ]


def _replace_parts(boxes: list[Box], parts: list[Box]) -> list[Box]:
    """*parts* in place of the first codestream box; other codestream boxes go."""
    out: list[Box] = []
    placed = False
    for b in boxes:
        if not _is_part(b):
            out.append(b)
            continue
        if not placed:
            out.extend(parts)
            placed = True
    return out


def _split(boxes: list[Box], rng: RandPool) -> list[Box] | None:
    stream = codestream(boxes)
    if not stream:
        return None

    lie = PartLie(rng.randint(0, len(PartLie) - 1))
    return _replace_parts(boxes, _parts(stream, rng, lie))


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        low = value & 0x7F
        value >>= 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _jxli(rng: RandPool) -> Box:
    count = _pick(VARINT_EDGES, rng)
    body = _varint(count) + _varint(_pick(VARINT_EDGES, rng)) + _varint(_pick(VARINT_EDGES, rng))
    for _ in range(rng.randint(0, 3)):
        body += b"".join(_varint(_pick(VARINT_EDGES, rng)) for _ in range(3))
    return Box(b"jxli", body)


def _extra_box(op: JxlOp, rng: RandPool) -> Box:
    """The box an ``add a box`` operation inserts."""
    if op is JxlOp.JXLL:
        return Box(b"jxll", bytes([_pick(LEVEL_EDGES, rng)]))
    if op is JxlOp.JXLI:
        return _jxli(rng)
    if op is JxlOp.BROB:
        return Box(b"brob", _pick(BROB_INNER, rng) + rng.randbytes(rng.randint(0, RANDOM_MAX)))
    if op is JxlOp.EXIF:
        tiff = _pick((b"II*\x00\x08\x00\x00\x00", b"MM\x00*\x00\x00\x00\x08", b""), rng)
        return Box(b"Exif", struct.pack(">I", _pick(OFFSET_EDGES, rng)) + tiff)
    return Box(b"jbrd", rng.randbytes(rng.randint(0, RANDOM_MAX)))


def _add_box(boxes: list[Box], op: JxlOp, rng: RandPool) -> list[Box]:
    """Insert one metadata box before the first codestream box."""
    new = _extra_box(op, rng)
    at = next((i for i, b in enumerate(boxes) if _is_part(b)), len(boxes))
    return [*boxes[:at], new, *boxes[at:]]


def _boxsize(boxes: list[Box], tail: bytes, rng: RandPool) -> bytes | None:
    """Serialize with one box's size field replaced."""
    if not boxes:
        return None

    at = rng.randint(0, len(boxes) - 1)
    lie = SizeLie(rng.randint(0, len(SizeLie) - 1))
    out = bytearray(CONTAINER_SIG)
    for i, b in enumerate(boxes):
        if i != at:
            out += pack_box(b.typ, b.payload)
            continue
        out += _lying_box(b, lie, rng)
    return bytes(out) + tail


def _lying_box(box: Box, lie: SizeLie, rng: RandPool) -> bytes:
    real = BOX_HDR + len(box.payload)
    if lie is SizeLie.TO_EOF:
        return struct.pack(">I", 0) + box.typ + box.payload
    if lie is SizeLie.LARGE:
        big = _pick((real + BOX_HDR, 0, 1, U32_MAX, U64_MAX), rng)
        return struct.pack(">I", 1) + box.typ + struct.pack(">Q", big) + box.payload
    if lie is SizeLie.SHORT:
        return struct.pack(">I", rng.randint(2, BOX_HDR - 1)) + box.typ + box.payload
    return struct.pack(">I", real + _pick((1, 0x1000, U32_MAX - real), rng)) + box.typ + box.payload


@dataclass(frozen=True)
class Field:
    """A value in the SizeHeader: *width* bits at bit offset *at*."""

    at: int
    width: int
    is_ratio: bool


def _bit(data: bytes, pos: int) -> int:
    return (data[pos >> 3] >> (pos & 7)) & 1


def _get(data: bytes, pos: int, width: int) -> int:
    return sum(_bit(data, pos + i) << i for i in range(width))


def _put(buf: bytearray, pos: int, width: int, value: int) -> None:
    for i in range(width):
        byte, bit = (pos + i) >> 3, (pos + i) & 7
        buf[byte] = (buf[byte] & ~(1 << bit)) | (((value >> i) & 1) << bit)


def size_fields(stream: bytes) -> list[Field] | None:
    """Editable SizeHeader fields of a bare codestream; None if too short."""
    if not stream.startswith(CODESTREAM_SIG) or len(stream) < 12:
        return None

    pos = len(CODESTREAM_SIG) * 8
    small = _get(stream, pos, 1)
    pos += 1
    fields: list[Field] = []

    def dim(pos: int) -> tuple[Field, int]:
        if small:
            return Field(pos, SMALL_BITS, False), pos + SMALL_BITS
        width = SIZE_BITS[_get(stream, pos, SIZE_SEL_BITS)]
        return Field(pos + SIZE_SEL_BITS, width, False), pos + SIZE_SEL_BITS + width

    y, pos = dim(pos)
    ratio = Field(pos, RATIO_BITS, True)
    code = _get(stream, pos, RATIO_BITS)
    pos += RATIO_BITS
    fields += [y, ratio]
    if code == 0:
        x, pos = dim(pos)
        fields.append(x)
    if pos > len(stream) * 8:
        return None
    return fields


def _edit_size(stream: bytes, rng: RandPool) -> bytes | None:
    fields = size_fields(stream)
    if fields is None:
        return None

    field = _pick(fields, rng)
    buf = bytearray(stream)
    top = (1 << field.width) - 1
    if field.is_ratio:
        if _get(stream, field.at, field.width) == 0:
            return None  # ratio 0 owns the xsize bits that follow
        value = rng.randint(1, RATIO_MAX)
    else:
        value = _pick((0, 1, 7, 8, top >> 1, top - 1, top), rng)
    _put(buf, field.at, field.width, value)
    return bytes(buf)


def _flip_bits(stream: bytes, rng: RandPool) -> bytes | None:
    start = len(CODESTREAM_SIG)
    span = min(len(stream) - start, FLIP_WINDOW)
    if span <= 0:
        return None

    buf = bytearray(stream)
    for _ in range(rng.randint(1, 3)):
        buf[start + rng.randint(0, span - 1)] ^= 1 << rng.randint(0, 7)
    return bytes(buf)


def _edit_stream(
    data: bytes, edit: Callable[[bytes, RandPool], bytes | None], rng: RandPool
) -> bytes | None:
    """Apply *edit* to the first codestream of a bare or boxed file."""
    if data.startswith(CODESTREAM_SIG):
        return edit(data, rng)

    parsed = parse_boxes(data)
    if parsed is None:
        return None

    boxes, tail = parsed
    at = next((i for i, b in enumerate(boxes) if _is_part(b)), None)
    if at is None:
        return None

    new = edit(_stream_of(boxes[at]), rng)
    if new is None:
        return None
    boxes[at] = _with_stream(boxes[at], new)
    return render(boxes, tail)


def mutate_jxl(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Apply one container or header edit; None if declined.

    Draw order: operation, then the operation's own draws.
    """
    op = JxlOp(rng.randint(0, len(JxlOp) - 1))
    out = _apply(op, data, rng)
    if out is None or out == data or len(out) > max_len:
        return None
    return out


def _apply(op: JxlOp, data: bytes, rng: RandPool) -> bytes | None:
    if op is JxlOp.SIZE:
        return _edit_stream(data, _edit_size, rng)
    if op is JxlOp.HDRFLIP:
        return _edit_stream(data, lambda s, r: _flip_bits(s, r), rng)

    if data.startswith(CODESTREAM_SIG):
        if op is JxlOp.WRAP:
            return render(_wrap(data, rng))
        return _boxed(op, [Box(b"ftyp", FTYP_BOX[BOX_HDR:]), Box(b"jxlc", data)], b"", rng)

    parsed = parse_boxes(data)
    if parsed is None or op is JxlOp.WRAP:
        return None  # not JXL, or already a container
    return _boxed(op, parsed[0], parsed[1], rng)


def _boxed(op: JxlOp, boxes: list[Box], tail: bytes, rng: RandPool) -> bytes | None:
    if op is JxlOp.SPLIT:
        parts = _split(boxes, rng)
        return None if parts is None else render(parts, tail)
    if op is JxlOp.BOXSIZE:
        return _boxsize(boxes, tail, rng)
    return render(_add_box(boxes, op, rng), tail)
