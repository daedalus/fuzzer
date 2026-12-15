"""QuickTime (MOV) atoms that ISO-BMFF operators never build.

``mp4_atom_mutate`` and ``mp4_stsd_mutate`` edit atoms that exist. QuickTime
parsers (FFmpeg ``mov.c``, GStreamer ``qtdemux``) also read atoms MP4 writers
do not emit. One draw here adds one of them, shaped like the real thing:

  cmov       moov{cmov{dcom 'zlib', cmvd{u32 raw_size, zlib(moov payload)}}}
  rdrf       moov{rmra{rmda{rdrf type, len, path|url}}}  (file/URL reference)
  ctab       video entry: depth<=8 and ctab_id=0 -> inline palette after the
             78 fixed bytes (seed, flags, count-1, 8 B per colour)
  tref/edts  trak{tref{chap|tmcd|...: u32 track ids}} or trak{edts{elst}}
  tmcd       extra stsd entry: timecode (timescale, frame_duration, frames)
  udta       moov{udta{(c)nam-style u16 size + u16 lang + text}}
  chpl       udta{chpl: u8 ver, [u32], u8 count, (u64 time, u8 len, title)*}
  ftyp       major brand 'qt  ' with a mixed compatible-brand list
  tail       wide/free/skip/junk/pnot appended after the last atom
  wave       audio entry: wave{frma, enda, chan, 0-size terminator}
  vext       video entry: fiel/gama/colr(nclc|nclx|prof)/pasp/clap/clli/mdcv

Every edit goes through ``mp4_path.splice`` so ancestors and stco/co64 stay
consistent. A length draw (honest / edge / off by one) decides whether the
new atom's own counts and sizes lie.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import TypeVar

from fuzzer_tool.core.mutations.mp4_path import BOX_HDR, U32_MAX, BoxHit, find_boxes, splice
from fuzzer_tool.core.mutations.mp4_stsd import AUDIO_TYPES, VISUAL_TYPES
from fuzzer_tool.core.rand_pool import RandPool

T = TypeVar("T")

STSD_HEAD = 8  # version/flags + entry_count
MAX_ENTRIES = 64
VISUAL_FIXED = 78  # QuickTime video sample entry body before child atoms
DEPTH_OFF = 74  # u16 depth, then u16 colour table id (0 = palette follows)
AUDIO_FIXED = 28
FTYP_QT = b"qt  "
QT_VIDEO_TYPES = frozenset(
    {b"rle ", b"raw ", b"mjpa", b"mjpb", b"png ", b"smc ", b"rpza", b"cvid", b"SVQ1"}
    | {b"SVQ3", b"8BPS", b"tiff", b"yuv2", b"2vuy", b"apch", b"apcn", b"apcs", b"apco"}
    | {b"ap4h", b"icod", b"WRLE", b"jpeg", b"mp4v", b"avc1", b"hvc1"}
)
VISUAL_ALL = VISUAL_TYPES | QT_VIDEO_TYPES
DEPTH_EDGES = (1, 2, 4, 8, 16, 24, 32, 33, 34, 36, 40, 0, 0xFF)
CTAB_COUNT_EDGES = (0, 1, 3, 0xFF, 0x100, 0x7FFF, 0xFFFF)
TREF_TYPES = (b"chap", b"tmcd", b"hint", b"sync", b"scpt", b"ssrc", b"cdsc", b"subt", b"vdep")
TRACK_ID_EDGES = (0, 1, 2, 0xFF, 0x7FFFFFFF, U32_MAX)
RDRF_KINDS = (b"url ", b"alis", b"file")
RDRF_PATHS = (
    b"/etc/passwd",
    b"file:///etc/passwd",
    b"../../../../etc/hosts",
    b"http://127.0.0.1:1/x.mov",
    b"concat:/dev/zero",
    b"data:video/quicktime;base64,AAAA",
    b"\x00" * 4,
    b"A" * 600,
)
TEXT_TAGS = (
    b"nam", b"ART", b"cmt", b"day", b"too", b"wrt", b"mak", b"mod", b"xyz", b"swr",
    b"req", b"enc", b"des", b"alb", b"gen", b"grp", b"cpy", b"inf", b"fmt", b"dir",
)  # fmt: skip
TEXT_PAYLOADS = (b"", b"x", b"+12.3456-123.4567/", b"A" * 300, b"\xff\xfe", b"%s%n")
BRANDS = (b"isom", b"mp42", b"M4V ", b"M4A ", b"3gp4", b"3g2a", b"heic", b"avif", b"crx3", b"mif1")
MINOR_EDGES = (0, 0x20050300, 0x20040300, U32_MAX)
TAIL_TYPES = (b"wide", b"free", b"skip", b"junk", b"pnot")
PNOT_TYPES = (b"PICT", b"jpeg", b"mjpg", b"\x00\x00\x00\x00")
WAVE_CODECS = (b"mp4a", b"alac", b"ima4", b"raw ", b"twos", b"sowt", b"ulaw", b"lpcm", b"in24")
CHAN_TAGS = (0, 0x10000, 0x640001, 0x650002, 0x930006, 0xFFFF0000, 0xFFFE0000, U32_MAX)
CHAN_COUNT_EDGES = (0, 1, 2, 0xFF, 0x10000, 0x7FFFFFFF, U32_MAX)
CHAN_DESC_LEN = 20
FRAC_EDGES = (0, 1, 0x10000, 0x23333, 0x7FFFFFFF, 0x80000000, U32_MAX)
COLOR_EDGES = (0, 1, 2, 5, 9, 16, 18, 0xFF, 0xFFFF)
FIEL_COUNT = (0, 1, 2, 0xFF)
FIEL_ORDER = (0, 1, 6, 9, 14, 0xFF)
CLLI_MDCV_LEN = (4, 24)
LEN_EDGES = (0, 1, 0xFF, 0xFFFF)


class QtOp(IntEnum):
    """Operation; values are the RNG draw."""

    CMOV = 0
    RDRF = 1
    CTAB = 2
    TRAK = 3
    TMCD = 4
    UDTA = 5
    CHPL = 6
    FTYP = 7
    TAIL = 8
    WAVE = 9
    VEXT = 10


class Lie(IntEnum):
    """How an added atom's own length/count field relates to its content."""

    HONEST = 0
    EDGE = 1
    PLUS_ONE = 2
    MINUS_ONE = 3


def _pick(seq: Sequence[T], rng: RandPool) -> T:
    return seq[rng.randint(0, len(seq) - 1)]


def _atom(typ: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", BOX_HDR + len(payload)) + typ + payload


def _lie(real: int, mask: int, edges: Sequence[int], rng: RandPool) -> int:
    """*real*, an edge value, or off by one, masked to the field width."""
    mode = Lie(rng.randint(0, len(Lie) - 1))
    if mode is Lie.HONEST:
        return real & mask
    if mode is Lie.EDGE:
        return _pick(edges, rng) & mask
    return (real + (1 if mode is Lie.PLUS_ONE else -1)) & mask


def _first(data: bytes, typ: bytes, depth: int | None = None) -> BoxHit | None:
    hits = find_boxes(data, frozenset({typ}))
    if depth is not None:
        hits = [h for h in hits if len(h.ancestors) == depth]
    return hits[0] if hits else None


def _body(data: bytes, hit: BoxHit) -> bytes:
    return data[hit.start + BOX_HDR : hit.start + hit.size]


def _append(data: bytes, hit: BoxHit, child: bytes) -> bytes | None:
    """Add *child* at the end of *hit*'s payload."""
    return splice(data, hit, _body(data, hit) + child)


def _cmov(data: bytes, rng: RandPool) -> bytes | None:
    """Wrap moov's payload in cmov/cmvd with a lying raw size."""
    moov = _first(data, b"moov", depth=0)
    if moov is None:
        return None

    inner = _body(data, moov)
    if inner[4:8] == b"cmov":
        return None  # already wrapped; the unwrapped payload is not recoverable here

    packed = zlib.compress(inner)
    raw = _lie(len(inner), U32_MAX, (0, U32_MAX, 0x7FFFFFFF, 1), rng)
    cut = rng.randint(0, 3)
    packed = packed[: len(packed) // 2] if cut == 0 else packed
    kind = b"zlib" if rng.randint(0, 3) else rng.randbytes(4)
    cmov = _atom(b"cmov", _atom(b"dcom", kind) + _atom(b"cmvd", struct.pack(">I", raw) + packed))
    return splice(data, moov, cmov)


def _rdrf(data: bytes, rng: RandPool) -> bytes | None:
    """Add rmra/rmda/rdrf (reference movie) pointing at a path or URL."""
    moov = _first(data, b"moov", depth=0)
    if moov is None:
        return None

    path = _pick(RDRF_PATHS, rng)
    size = _lie(len(path), U32_MAX, (0, U32_MAX, 0x7FFFFFFF), rng)
    rdrf = _atom(b"rdrf", bytes(4) + _pick(RDRF_KINDS, rng) + struct.pack(">I", size) + path)
    extra = _atom(b"rmdr", bytes(4) + struct.pack(">I", _pick(TRACK_ID_EDGES, rng)))
    rmda = _atom(b"rmda", rdrf + (extra if rng.randint(0, 1) else b""))
    return _append(data, moov, _atom(b"rmra", rmda))


def _split_stsd(payload: bytes) -> tuple[bytes, list[bytes], bytes] | None:
    """(version/flags, entries, trailing bytes); None without a whole entry."""
    if len(payload) < STSD_HEAD:
        return None

    entries: list[bytes] = []
    pos = STSD_HEAD
    while pos + BOX_HDR <= len(payload) and len(entries) < MAX_ENTRIES:
        size = struct.unpack_from(">I", payload, pos)[0]
        if size < BOX_HDR or pos + size > len(payload):
            break
        entries.append(payload[pos : pos + size])
        pos += size
    if not entries:
        return None
    return payload[:4], entries, payload[pos:]


def _join_stsd(head: bytes, entries: list[bytes], tail: bytes) -> bytes:
    return head + struct.pack(">I", len(entries)) + b"".join(entries) + tail


def _entry_edit(
    data: bytes, kinds: frozenset[bytes], edit: Callable[[bytes], bytes | None], rng: RandPool
) -> bytes | None:
    """Apply *edit* to one stsd entry whose fourcc is in *kinds*."""
    hits = find_boxes(data, frozenset({b"stsd"}))
    if not hits:
        return None

    hit = _pick(hits, rng)
    parts = _split_stsd(_body(data, hit))
    if parts is None:
        return None

    head, entries, tail = parts
    idx = [i for i, e in enumerate(entries) if e[4:8] in kinds]
    if not idx:
        return None

    at = _pick(idx, rng)
    new = edit(entries[at])
    if new is None:
        return None

    entries[at] = new
    return splice(data, hit, _join_stsd(head, entries, tail))


def _palette(rng: RandPool) -> bytes:
    """Inline QuickTime colour table: seed, flags, count-1, 8 B per colour."""
    count = _pick((1, 2, 4, 16, 256), rng)
    size = _lie(count - 1, 0xFFFF, CTAB_COUNT_EDGES, rng)
    flags = _pick((0, 0x8000, 0xFFFF), rng)
    out = struct.pack(">IHH", 0, flags, size)
    for i in range(count):
        out += struct.pack(">HHHH", i, *(rng.randint(0, 0xFFFF) for _ in range(3)))
    return out


def _ctab(data: bytes, rng: RandPool) -> bytes | None:
    """Palette-depth video entry with an inline colour table."""

    def edit(entry: bytes) -> bytes | None:
        body = entry[BOX_HDR:]
        if len(body) < VISUAL_FIXED:
            return None

        # depth, then ctab_id 0: the palette follows the fixed fields inline
        head = body[:DEPTH_OFF] + struct.pack(">HH", _pick(DEPTH_EDGES, rng), 0)
        return _atom(entry[4:8], head + _palette(rng) + body[VISUAL_FIXED:])

    return _entry_edit(data, VISUAL_ALL, edit, rng)


def _trak_edts(rng: RandPool) -> bytes:
    rows = rng.randint(0, 3)
    elst = bytes(4) + struct.pack(">I", _lie(rows, U32_MAX, (0, U32_MAX, 0x7FFFFFFF), rng))
    for _ in range(rows):
        elst += struct.pack(
            ">IiI", rng.randint(0, U32_MAX), _pick((-1, 0, 1, 1 << 30), rng), 0x10000
        )
    return _atom(b"edts", _atom(b"elst", elst))


def _trak_tref(rng: RandPool) -> bytes:
    ids = [_pick(TRACK_ID_EDGES, rng) for _ in range(rng.randint(0, 4))]
    ref = _atom(_pick(TREF_TYPES, rng), b"".join(struct.pack(">I", i) for i in ids))
    return _atom(b"tref", ref)


def _trak(data: bytes, rng: RandPool) -> bytes | None:
    """Add tref (track references) or edts/elst to one trak."""
    traks = find_boxes(data, frozenset({b"trak"}))
    if not traks:
        return None

    child = _trak_tref(rng) if rng.randint(0, 1) else _trak_edts(rng)
    return _append(data, _pick(traks, rng), child)


def _tmcd_entry(rng: RandPool) -> bytes:
    fields = struct.pack(
        ">IIIIBB",
        0,
        _pick((0, 1, 3, 0x8000, U32_MAX), rng),  # drop frame / 24h / counter flags
        _pick((0, 1, 24, 30000, U32_MAX), rng),  # timescale
        _pick((0, 1, 1001, U32_MAX), rng),  # frame duration
        _pick((0, 1, 24, 30, 0xFF), rng),  # number of frames
        0,
    )
    name = _atom(b"name", struct.pack(">HH", _lie(3, 0xFFFF, LEN_EDGES, rng), 0) + b"tc")
    return _atom(b"tmcd", bytes(6) + struct.pack(">H", 1) + fields + name)


def _tmcd(data: bytes, rng: RandPool) -> bytes | None:
    """Append a timecode sample entry to one stsd."""
    hits = find_boxes(data, frozenset({b"stsd"}))
    if not hits:
        return None

    hit = _pick(hits, rng)
    parts = _split_stsd(_body(data, hit))
    if parts is None:
        return None

    head, entries, tail = parts
    entries.append(_tmcd_entry(rng))
    return splice(data, hit, _join_stsd(head, entries, tail))


def _text_atom(rng: RandPool) -> bytes:
    text = _pick(TEXT_PAYLOADS, rng)
    size = _lie(len(text), 0xFFFF, LEN_EDGES, rng)
    return _atom(b"\xa9" + _pick(TEXT_TAGS, rng), struct.pack(">HH", size, 0x15C7) + text)


def _udta_host(data: bytes) -> tuple[BoxHit, bool] | None:
    """(udta, True) when one exists, else (moov, False)."""
    udta = _first(data, b"udta")
    if udta is not None:
        return udta, True

    moov = _first(data, b"moov", depth=0)
    return None if moov is None else (moov, False)


def _into_udta(data: bytes, child: bytes) -> bytes | None:
    host = _udta_host(data)
    if host is None:
        return None

    hit, has_udta = host
    return _append(data, hit, child if has_udta else _atom(b"udta", child))


def _udta(data: bytes, rng: RandPool) -> bytes | None:
    """Add a (c)xxx text atom to udta (created under moov if missing)."""
    return _into_udta(data, _text_atom(rng))


def _chpl(data: bytes, rng: RandPool) -> bytes | None:
    """Add a Nero chpl chapter list with lying count / title length."""
    rows = [rng.randbytes(rng.randint(0, 6)) for _ in range(rng.randint(0, 3))]
    body = bytes([1]) + bytes(3) + bytes(4)
    body += bytes([_lie(len(rows), 0xFF, FIEL_COUNT, rng)])
    for i, title in enumerate(rows):
        body += struct.pack(">QB", i * 10_000_000, _lie(len(title), 0xFF, FIEL_COUNT, rng)) + title
    return _into_udta(data, _atom(b"chpl", body))


def _ftyp(data: bytes, rng: RandPool) -> bytes | None:
    """Rewrite ftyp as a QuickTime file with a mixed brand list."""
    ftyp = _first(data, b"ftyp", depth=0)
    if ftyp is None:
        return None

    brands = [FTYP_QT] + [_pick(BRANDS, rng) for _ in range(rng.randint(0, 6))]
    body = FTYP_QT + struct.pack(">I", _pick(MINOR_EDGES, rng)) + b"".join(brands)
    body += rng.randbytes(rng.randint(0, 3))  # trailing partial brand
    return splice(data, ftyp, body)


def _tail_atom(rng: RandPool) -> bytes:
    typ = _pick(TAIL_TYPES, rng)
    if typ == b"pnot":
        return _atom(typ, struct.pack(">IH", 0, 0) + _pick(PNOT_TYPES, rng) + struct.pack(">H", 1))
    if typ == b"wide":
        return _atom(typ, b"")
    return _atom(typ, rng.randbytes(rng.randint(0, 64)))


def _tail(data: bytes, rng: RandPool) -> bytes | None:
    """Append a wide/free/skip/junk/pnot atom after the last whole atom."""
    pos = 0
    while pos + BOX_HDR <= len(data):
        size = struct.unpack_from(">I", data, pos)[0]
        if size < BOX_HDR or pos + size > len(data):
            break
        pos += size
    if not pos:
        return None
    return data[:pos] + _tail_atom(rng) + data[pos:]


def _chan(rng: RandPool) -> bytes:
    n = rng.randint(0, 2)
    count = _lie(n, U32_MAX, CHAN_COUNT_EDGES, rng)
    body = bytes(4) + struct.pack(">III", _pick(CHAN_TAGS, rng), _pick(CHAN_TAGS, rng), count)
    return _atom(b"chan", body + rng.randbytes(n * CHAN_DESC_LEN))


def _wave_body(rng: RandPool) -> bytes:
    kids = _atom(b"frma", _pick(WAVE_CODECS, rng))
    kids += _atom(b"enda", struct.pack(">H", _pick((0, 1, 0x100, 0xFFFF), rng)))
    kids += _chan(rng) if rng.randint(0, 1) else b""
    return _atom(b"wave", kids + _pick((bytes(8), bytes(4), b""), rng))  # terminator


def _qt_ext(entry: bytes) -> int:
    """Offset of an audio entry's child atoms (QuickTime v1/v2 extra fields)."""
    version = struct.unpack_from(">H", entry, BOX_HDR + 8)[0] if len(entry) >= 18 else 0
    return BOX_HDR + AUDIO_FIXED + {1: 16, 2: 36}.get(version, 0)


def _wave(data: bytes, rng: RandPool) -> bytes | None:
    """Add a wave atom (frma/enda/chan) to one audio sample entry."""

    def edit(entry: bytes) -> bytes | None:
        if len(entry) < _qt_ext(entry):
            return None
        return _atom(entry[4:8], entry[BOX_HDR:] + _wave_body(rng))

    return _entry_edit(data, AUDIO_TYPES, edit, rng)


def _vext_payload(rng: RandPool) -> tuple[bytes, bytes]:
    kinds = (b"fiel", b"gama", b"colr", b"pasp", b"clap", b"clli", b"mdcv")
    typ = _pick(kinds, rng)
    if typ == b"fiel":
        return typ, bytes([_pick(FIEL_COUNT, rng), _pick(FIEL_ORDER, rng)])
    if typ == b"gama":
        return typ, struct.pack(">I", _pick(FRAC_EDGES, rng))
    if typ == b"colr":
        return typ, _colr(rng)
    if typ == b"pasp":
        return typ, struct.pack(">II", _pick(FRAC_EDGES, rng), _pick(FRAC_EDGES, rng))
    if typ == b"clap":
        return typ, b"".join(struct.pack(">I", _pick(FRAC_EDGES, rng)) for _ in range(8))
    return typ, rng.randbytes(_pick(CLLI_MDCV_LEN, rng))


def _colr(rng: RandPool) -> bytes:
    kind = _pick((b"nclc", b"nclx", b"prof"), rng)
    if kind == b"prof":
        return kind + rng.randbytes(rng.randint(0, 128))

    trio = struct.pack(">HHH", *(_pick(COLOR_EDGES, rng) for _ in range(3)))
    return kind + trio + (bytes([_pick((0, 0x80, 0xFF), rng)]) if kind == b"nclx" else b"")


def _vext(data: bytes, rng: RandPool) -> bytes | None:
    """Add one QuickTime video extension atom to a video sample entry."""

    def edit(entry: bytes) -> bytes | None:
        if len(entry) < BOX_HDR + VISUAL_FIXED:
            return None

        typ, payload = _vext_payload(rng)
        return _atom(entry[4:8], entry[BOX_HDR:] + _atom(typ, payload))

    return _entry_edit(data, VISUAL_ALL, edit, rng)


def _dispatch(op: QtOp, data: bytes, rng: RandPool) -> bytes | None:
    table: dict[QtOp, Callable[[bytes, RandPool], bytes | None]] = {
        QtOp.CMOV: _cmov,
        QtOp.RDRF: _rdrf,
        QtOp.CTAB: _ctab,
        QtOp.TRAK: _trak,
        QtOp.TMCD: _tmcd,
        QtOp.UDTA: _udta,
        QtOp.CHPL: _chpl,
        QtOp.FTYP: _ftyp,
        QtOp.TAIL: _tail,
        QtOp.WAVE: _wave,
        QtOp.VEXT: _vext,
    }
    return table[op](data, rng)


def mutate_mov(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Apply one QuickTime-specific edit; None if declined.

    Draw order: operation, then the operation's own draws.
    """
    op = QtOp(rng.randint(0, len(QtOp) - 1))
    out = _dispatch(op, data, rng)
    if out is None or out == data or len(out) > max_len:
        return None
    return out
