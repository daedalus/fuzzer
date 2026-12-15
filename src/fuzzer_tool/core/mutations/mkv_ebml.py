"""Matroska/EBML structure: sizes, CRC-32, Void, seek tables, rare masters.

``webm_chunk_mutate`` edits the elements a seed has and ``mkv_elem_grow`` adds
the required ones. Neither builds what live muxers and rare tag writers emit:

  SIZE     unknown-size master: size vint all ones (1/2/8 bytes), so the
           master runs to the next sibling or EOF
  LONG     size re-encoded non-minimally (value 5 in 8 bytes)
  CRC      CRC-32 element (0xBF) as first child of a master, honest, wrong,
           duplicated or not first
  VOID     EBMLVoid (0xEC) with a short, exact or past-EOF size
  SEEK     SeekPosition / CueClusterPosition / CueRelativePosition /
           Cluster Position / PrevSize at integer edges; SeekID at random ids
  EXTRA    Chapters, Tags, Attachments or BlockAdditions with nested atoms
           (nesting depth up to ``MAX_NEST``)

Elements are built as bytes and re-parsed by ``webm._parse_element`` so the
tree is the one ``serialize_webm`` understands; bytes after the parsed tree
are kept, as in ``mkv_grow``.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence
from enum import IntEnum
from typing import TypeVar

from fuzzer_tool.core.mutations.webm import (
    Element,
    _encode_size_vint,
    _parse_element,
    parse_webm,
    serialize_webm,
)
from fuzzer_tool.core.rand_pool import RandPool

T = TypeVar("T")

SEGMENT = 0x18538067
CLUSTER = 0x1F43B675
BLOCK_GROUP = 0xA0
CRC32 = 0xBF
VOID = 0xEC
SEEK_ID = 0x53AB
SEEK_POS = 0x53AC
CUE_CLUSTER_POS = 0xF1
CUE_REL_POS = 0xF0
CLUSTER_POS = 0xA7
PREV_SIZE = 0xAB
SEEK_LEAVES = (SEEK_POS, CUE_CLUSTER_POS, CUE_REL_POS, CLUSTER_POS, PREV_SIZE)
CHAPTERS = 0x1043A770
TAGS = 0x1254C367
ATTACHMENTS = 0x1941A469
BLOCK_ADDITIONS = 0x75A1
MAX_NEST = 48
UNKNOWN_SIZES = (b"\xff", b"\x7f\xff", b"\x01\xff\xff\xff\xff\xff\xff\xff")
LONG_WIDTHS = (2, 4, 8)
U64_MAX = 0xFFFFFFFFFFFFFFFF
UINT_EDGES = (0, 1, 0x7F, 0x80, 0xFFFF, 0x7FFFFFFF, 0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, U64_MAX)
VOID_LENS = (0, 1, 7, 127, 0x3FFF, 0xFFFFF)
SEEK_IDS = (SEGMENT, CLUSTER, 0x1C53BB6B, 0x1549A966, 0x1654AE6B, CHAPTERS, TAGS, ATTACHMENTS)
TARGETS = (SEGMENT, CLUSTER, BLOCK_GROUP, 0x1654AE6B, 0xAE, 0x1C53BB6B, 0x114D9B74, 0x1549A966)
TEXTS = (b"", b"x", b"eng", b"A" * 300, b"\xff\xfe\x00")
MIMES = (b"image/jpeg", b"application/x-truetype-font", b"text/plain", b"", b"A" * 80)


class EbmlOp(IntEnum):
    """Operation; values are the RNG draw."""

    SIZE = 0
    LONG = 1
    CRC = 2
    VOID = 3
    SEEK = 4
    EXTRA = 5


class CrcMode(IntEnum):
    HONEST = 0
    WRONG = 1
    DUPLICATE = 2
    NOT_FIRST = 3


class Extra(IntEnum):
    CHAPTERS = 0
    TAGS = 1
    ATTACHMENTS = 2
    ADDITIONS = 3


def _pick(seq: Sequence[T], rng: RandPool) -> T:
    return seq[rng.randint(0, len(seq) - 1)]


def _id_bytes(elem_id: int) -> bytes:
    return elem_id.to_bytes((elem_id.bit_length() + 7) // 8, "big")


def _el(elem_id: int, payload: bytes) -> bytes:
    return _id_bytes(elem_id) + _encode_size_vint(len(payload)) + payload


def _uint(elem_id: int, value: int) -> bytes:
    return _el(elem_id, value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big"))


def _walk(els: list[Element]) -> list[Element]:
    out: list[Element] = []
    for el in els:
        out.append(el)
        out += _walk(el.children)
    return out


def _masters(els: list[Element]) -> list[Element]:
    return [e for e in _walk(els) if e.children]


def _unknown_size(els: list[Element], rng: RandPool) -> bool:
    """Mark one master unknown-size; its payload then runs to the next sibling."""
    pool = [e for e in _masters(els) if e.elem_id in TARGETS] or _masters(els)
    if not pool:
        return False

    el = _pick(pool, rng)
    el.size_raw = _pick(UNKNOWN_SIZES, rng)
    el.size_val = -1
    return True


def _long_size(els: list[Element], rng: RandPool) -> bool:
    """Re-encode one element's size in more bytes than needed."""
    pool = _walk(els)
    if not pool:
        return False

    el = _pick(pool, rng)
    width = _pick(LONG_WIDTHS, rng)
    size = len(_body(el))
    marker = 1 << (7 * width)
    el.size_raw = (marker | size).to_bytes(width, "big")
    el.size_val = size
    return True


def _body(el: Element) -> bytes:
    return b"".join(serialize_webm([c]) for c in el.children) if el.children else el.data


def _crc_for(body: bytes, mode: CrcMode) -> bytes:
    crc = zlib.crc32(body) & 0xFFFFFFFF
    if mode is CrcMode.WRONG:
        crc ^= 0xDEADBEEF
    return _el(CRC32, struct.pack("<I", crc))


def _parse_one(raw: bytes) -> Element | None:
    el, _ = _parse_element(raw, 0)
    return el


def _crc(els: list[Element], rng: RandPool) -> bool:
    """Insert a CRC-32 child into one master (checksum of the other children)."""
    pool = _masters(els)
    if not pool:
        return False

    host = _pick(pool, rng)
    mode = CrcMode(rng.randint(0, len(CrcMode) - 1))
    node = _parse_one(_crc_for(_body(host), mode))
    if node is None:
        return False

    at = 0 if mode is not CrcMode.NOT_FIRST else len(host.children)
    host.children.insert(at, node)
    if mode is CrcMode.DUPLICATE:
        host.children.insert(0, _parse_one(_crc_for(_body(host), CrcMode.WRONG)) or node)
    return True


def _void(els: list[Element], rng: RandPool) -> bool:
    """Insert an EBMLVoid whose size may leave the real payload short."""
    pool = _masters(els)
    if not pool:
        return False

    host = _pick(pool, rng)
    size = _pick(VOID_LENS, rng)
    raw = _id_bytes(VOID) + _encode_size_vint(size) + bytes(min(size, 64))
    node = _parse_one(raw)
    if node is None:  # declared size past the buffer: keep it as a bare leaf
        pad = bytes(min(size, 64))
        node = Element(VOID, _id_bytes(VOID), _encode_size_vint(size), size, pad, [], True)
    host.children.insert(rng.randint(0, len(host.children)), node)
    return True


def _set_uint(el: Element, value: int) -> None:
    el.data = value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big")
    el.size_val = len(el.data)
    el.size_raw = _encode_size_vint(len(el.data))


def _seek(els: list[Element], rng: RandPool) -> bool:
    """Put one position/size field, or a SeekID, at an edge."""
    pool = [e for e in _walk(els) if e.elem_id in (*SEEK_LEAVES, SEEK_ID) and not e.children]
    if not pool:
        return False

    el = _pick(pool, rng)
    if el.elem_id == SEEK_ID:
        el.data = _id_bytes(_pick(SEEK_IDS, rng))
        el.size_val, el.size_raw = len(el.data), _encode_size_vint(len(el.data))
        return True

    _set_uint(el, _pick(UINT_EDGES, rng))
    return True


def _nest(elem_id: int, leaf: bytes, depth: int) -> bytes:
    for _ in range(depth):
        leaf = _el(elem_id, leaf)
    return leaf


def _chapters(rng: RandPool) -> bytes:
    start, end = rng.randint(0, 1000), rng.randint(0, 1000)
    atom = _uint(0x73C4, _pick(UINT_EDGES, rng)) + _uint(0x91, start) + _uint(0x92, end)
    atom += _el(0x80, _el(0x85, _pick(TEXTS, rng)) + _el(0x437C, b"eng"))
    nested = _nest(0xB6, _el(0xB6, atom), rng.randint(0, MAX_NEST))
    return _el(CHAPTERS, _el(0x45B9, _el(0xB6, atom + nested)))


def _tags(rng: RandPool) -> bytes:
    simple = _el(0x45A3, _pick(TEXTS, rng)) + _el(0x4487, _pick(TEXTS, rng))
    deep = _nest(0x67C8, _el(0x67C8, simple), rng.randint(0, MAX_NEST))
    targets = _el(0x63C0, _uint(0x68CA, _pick((0, 30, 50, 0xFF), rng)))
    targets += _uint(0x63C5, _pick(UINT_EDGES, rng))
    return _el(TAGS, _el(0x7373, targets + _el(0x67C8, simple + deep)))


def _attachments(rng: RandPool) -> bytes:
    body = _el(0x466E, _pick(TEXTS, rng)) + _el(0x4660, _pick(MIMES, rng))
    body += _el(0x465C, rng.randbytes(rng.randint(0, 64))) + _uint(0x46AE, _pick(UINT_EDGES, rng))
    return _el(ATTACHMENTS, _el(0x61A7, body))


def _additions(rng: RandPool) -> bytes:
    more = _uint(0xEE, _pick(UINT_EDGES, rng)) + _el(0xA5, rng.randbytes(rng.randint(0, 32)))
    return _el(BLOCK_ADDITIONS, _el(0xA6, more))


_EXTRA = {
    Extra.CHAPTERS: _chapters,
    Extra.TAGS: _tags,
    Extra.ATTACHMENTS: _attachments,
    Extra.ADDITIONS: _additions,
}


def _extra(els: list[Element], rng: RandPool) -> bool:
    """Append Chapters/Tags/Attachments to the Segment or BlockAdditions to a group."""
    kind = Extra(rng.randint(0, len(Extra) - 1))
    host_id = BLOCK_GROUP if kind is Extra.ADDITIONS else SEGMENT
    pool = [e for e in _walk(els) if e.elem_id == host_id and (e.children or not e.data)]
    if not pool:
        return False

    node = _parse_one(_EXTRA[kind](rng))
    if node is None:
        return False

    _pick(pool, rng).children.append(node)
    return True


def mutate_mkv_ebml(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Apply one EBML structure edit; None if declined.

    Draw order: operation, then the operation's own draws.
    """
    els = parse_webm(data)
    if els is None:
        return None

    consumed = len(serialize_webm(els))
    op = EbmlOp(rng.randint(0, len(EbmlOp) - 1))
    edits = {
        EbmlOp.SIZE: _unknown_size,
        EbmlOp.LONG: _long_size,
        EbmlOp.CRC: _crc,
        EbmlOp.VOID: _void,
        EbmlOp.SEEK: _seek,
        EbmlOp.EXTRA: _extra,
    }
    if not edits[op](els, rng):
        return None

    out = serialize_webm(els) + data[consumed:]
    if out == data or len(out) > max_len:
        return None
    return out
