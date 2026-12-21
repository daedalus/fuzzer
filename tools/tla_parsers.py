"""TLA+ model of the nested-container parsers, explored by running the real code.

``tools/tla_extract.py parser_depth --check``. Each state is one real call:
a parser on *n* nested containers, or ``_comp_algo_positions`` on one short
leaf. Bounded: the listed nesting levels, and every leaf up to SCAN_LEN bytes.
"""

from __future__ import annotations

import itertools
import struct
import sys

from fuzzer_tool.core.mutations import (
    avif,
    exif,
    generic,
    isobmff,
    magicyuv,
    mkv_codec_cfg,
    rlp,
    tiff,
    webm,
    webp,
)

# Absent before the fix: the old code is held to the same bound.
CAP = getattr(generic, "MAX_NEST_DEPTH", 64)
LEVELS = (1, 8, CAP - 1, CAP, CAP + 1, CAP + 2, 1500)
SCAN_LEN = 6
SCAN_BYTES = (0x42, 0x54, 0x81, 0x00)


def _box(kind: bytes, levels: int) -> bytes:
    data = struct.pack(">I", 9) + b"free" + b"x"
    for _ in range(levels):
        data = struct.pack(">I", 8 + len(data)) + kind + data
    return data


def _webm(levels: int) -> bytes:
    body = b""
    for _ in range(levels):
        body = b"\xae" + webm._encode_size_vint(len(body)) + body
    return b"\x1a\x45\xdf\xa3\x80\x18\x53\x80\x67" + webm._encode_size_vint(len(body)) + body


def _anmf(levels: int) -> bytes:
    data = b""
    for _ in range(levels):
        data = b"ANMF" + struct.pack("<I", 16 + len(data)) + bytes(16) + data
    return b"RIFF" + struct.pack("<I", 4 + len(data)) + b"WEBP" + data


def _rlp(levels: int) -> bytes:
    """A levels-deep list nesting around one byte, canonically encoded."""
    item = b"x"
    for _ in range(levels):
        item = rlp._make_header(len(item), True) + item
    return item


# name -> (recursive function, parse, serialize, build)
PARSERS = {
    "webm": ("_parse_element", webm.parse_webm, webm.serialize_webm, _webm),
    "isobmff": (
        "_parse_children",
        isobmff.parse_boxes,
        isobmff.serialize_boxes,
        lambda n: _box(b"moov", n),
    ),
    "avif": (
        "_parse_boxes",
        lambda d: avif._parse_boxes(d, 0, len(d)),
        isobmff.serialize_boxes,
        lambda n: _box(b"iprp", n),
    ),
    "webp": ("_parse_children", webp.parse_webp, webp.serialize_webp, _anmf),
    "rlp": ("_read_item", rlp.parse_rlp, rlp.serialize_rlp, _rlp),
}


def _parse(name: str, levels: int) -> dict:
    """One real parse, counting how deep the recursive function actually went."""
    func, parse, serialize, build = PARSERS[name]
    data = build(levels)
    live = peak = 0

    def profile(frame, event, _arg):
        nonlocal live, peak
        if frame.f_code.co_name == func:
            live += {"call": 1, "return": -1}.get(event, 0)
            peak = max(peak, live)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        nodes = parse(data)
    except RecursionError:
        nodes = None
    finally:
        sys.setprofile(previous)

    tree, stack = 0, [(node, 1) for node in nodes or []]
    while stack:
        node, level = stack.pop()
        tree = max(tree, level)
        stack.extend((c, level + 1) for c in node.children or ())

    return dict(
        kind=name,
        n=levels,
        ok=nodes is not None,
        frames=peak,
        parsed=tree >= min(levels, CAP),
        lossless=nodes is not None and bytes(serialize(nodes)) == data,
    )


def _scan() -> list[dict]:
    """Every short leaf through the real scan; states merge by outcome."""
    out = {}
    for size in range(SCAN_LEN + 1):
        for raw in itertools.product(SCAN_BYTES, repeat=size):
            data = bytes(raw)
            leaf = webm.Element(0x6D80, b"\x6d\x80", b"", 0, data)
            found = mkv_codec_cfg._comp_algo_positions(leaf)
            want = [i for i in range(size - 3) if data[i : i + 2] == b"\x42\x54"]
            state = dict(
                kind="scan",
                n=size,
                inbounds=all(p + 3 < size for p in found),
                complete=set(want) <= set(found),
            )
            out[tuple(state.values())] = state
    return list(out.values())


def explore() -> list[dict]:
    return [_parse(name, n) for name in PARSERS for n in LEVELS] + _scan()


_INVARIANTS = {
    "NoRecursionError": 'w.kind # "scan" => w.ok',
    # +2: the root call, plus the call on the capped container's parent.
    "DepthBounded": f'w.kind # "scan" => w.frames <= {CAP + 2}',
    "ShallowFullyParsed": 'w.kind # "scan" /\\ w.ok => w.parsed',
    "Lossless": 'w.kind # "scan" /\\ w.ok => w.lossless',
    "ReadInBounds": 'w.kind = "scan" => w.inbounds',
    "NoMissedEntry": 'w.kind = "scan" => w.complete',
}


def _literal(value) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return f'"{value}"' if isinstance(value, str) else str(value)


def emit(
    states: list[dict], module: str = "ParserDepth", invariants: dict[str, str] | None = None
) -> tuple[str, str, list[str]]:
    invariants = invariants or _INVARIANTS
    records = [
        "[" + ", ".join(f"{k} |-> {_literal(v)}" for k, v in s.items()) + "]" for s in states
    ]
    out = [
        f"---- MODULE {module} ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        *[f"{name} == {body}" for name, body in invariants.items()],
        "",
        *[f"S{i} == {r}" for i, r in enumerate(records)],
        "",
        "Init == w \\in {" + ", ".join(f"S{i}" for i in range(len(records))) + "}",
        "",
        "Next == UNCHANGED w",
        "",
        "====",
    ]
    return module, "\n".join(out) + "\n", list(invariants)


# \u2500\u2500 MagicYUV \u2500\u2500

# Header fields end at byte 32; two past it covers every guard.
VPRP_LEN = 34
YUV_OPS = ("_mutate_slice_height", "_mutate_width", "_mutate_height", "_mutate_stride")


def _yuv_op(op: str, size: int) -> dict:
    """One real header mutation on a *size*-byte vprp body."""
    chunk = magicyuv.AviChunk(b"vprp", size, bytes(size))
    try:
        getattr(magicyuv.MagicYUVMutator(seed=1), op)(b"AVI ", [chunk], 4096)
        ok = True
    except struct.error:
        ok = False
    return dict(kind="op", op=op, n=size, ok=ok, kept=len(chunk.data) == size)


def _yuv_roundtrip(size: int, tail: bytes = b"") -> dict:
    """A *size*-byte chunk, ``movi``, then *tail*: parsed and serialized."""
    body = b"".join(
        tag + struct.pack("<I", len(data)) + data + bytes(len(data) & 1)
        for tag, data in ((b"JUNK", bytes(size)), (b"movi", b"ab"))
    )
    body += tail
    raw = b"RIFF" + struct.pack("<I", 4 + len(body)) + b"AVI " + body
    again = magicyuv.serialize_avi_chunks(*magicyuv.parse_avi_chunks(raw))
    return dict(
        kind="rt", op="tail" if tail else "pad", n=size + len(tail), ok=True, kept=again == raw
    )


def explore_magicyuv() -> list[dict]:
    ops = [_yuv_op(op, n) for op in YUV_OPS for n in range(VPRP_LEN + 1)]
    trailing = [_yuv_roundtrip(0, b"idx1\x02\x00\x00\x00ab"), _yuv_roundtrip(0, b"abc")]
    return ops + [_yuv_roundtrip(n) for n in range(6)] + trailing


MAGICYUV_INVARIANTS = {
    "NoStructError": 'w.kind = "op" => w.ok',
    "BodyLengthKept": 'w.kind = "op" /\\ w.ok => w.kept',
    "Lossless": 'w.kind = "rt" => w.kept',
}


# \u2500\u2500 TIFF \u2500\u2500

# (tag, type, count, value): distinct bytes, so a swapped read shows.
TIFF_ENTRIES = ((0x0100, 3, 1, 0x01020304), (0x0101, 4, 2, 0x0A0B0C0D))
TIFF_OPS = ("_mutate_ifd_count", "_corrupt_offsets", "_mutate_tag", "_corrupt_byte_order")


def _tiff(order: str) -> bytes:
    end = "<" if order == "II" else ">"
    head = order.encode() + struct.pack(end + "HIH", 42, 8, len(TIFF_ENTRIES))
    return head + b"".join(struct.pack(end + "HHII", *e) for e in TIFF_ENTRIES)


def _tiff_parse(order: str, size: int) -> dict:
    """A valid file cut to *size* bytes through the real parser."""
    header = tiff.parse_tiff(_tiff(order)[:size])
    whole = max(0, size - 10) // 12
    got = (
        None
        if header is None
        else tuple((e.tag, e.type_num, e.count, e.value_offset) for e in header.ifd_entries)
    )
    # The IFD count needs bytes 8 and 9; each entry after it needs 12.
    want = None if size < 10 else TIFF_ENTRIES[:whole]
    return dict(kind="parse", op=order, n=size, ok=True, good=got == want)


def _tiff_op(order: str, op: str, size: int) -> dict:
    data = _tiff(order)[:size]
    header = tiff.parse_tiff(_tiff(order))
    try:
        out = getattr(tiff.TiffMutator(seed=1), op)(data, header, 65536)
    except (struct.error, IndexError):
        return dict(kind="op", op=f"{order} {op}", n=size, ok=False, good=False)
    changed = op != "_corrupt_byte_order" or out[:2] != data[:2]
    good = len(out) == len(data) and changed
    return dict(kind="op", op=f"{order} {op}", n=size, ok=True, good=good)


def explore_tiff() -> list[dict]:
    out = []
    for order in ("II", "MM"):
        sizes = range(len(_tiff(order)) + 1)
        out += [_tiff_parse(order, n) for n in sizes]
        # Ops only run on inputs that parsed, so they start at the IFD count.
        if tiff.parse_tiff(_tiff(order)) is not None:
            out += [_tiff_op(order, op, n) for op in TIFF_OPS for n in sizes if n >= 10]
    return out


TIFF_INVARIANTS = {
    "ParsedAsWritten": 'w.kind = "parse" => w.good',
    "OpNeverRaises": 'w.kind = "op" => w.ok',
    "OpKeepsLengthAndEdits": 'w.kind = "op" /\\ w.ok => w.good',
}


# \u2500\u2500 EXIF \u2500\u2500


def _exif_op(order: str, op: str, size: int) -> dict:
    """One real field edit on a *size*-byte prefix of a bare EXIF blob."""
    data = exif.minimal_exif()
    if order == "MM":
        tiff_part = b"MM\x00*" + struct.pack(">IHHHIII", 8, 1, 0x8769, 4, 1, 26, 0)
        data = data[:6] + tiff_part + struct.pack(">HI", 0, 0)
    data = data[:size]
    blk = exif.locate(data)
    mutator = exif.ExifMutator(seed=1)
    ok, good = True, True
    try:
        if blk is not None:
            ifds, entries = exif._walk(data, blk)
            good = len(ifds) <= exif._MAX_IFDS
            if ifds:
                out = mutator._apply(data, blk, getattr(mutator, op), ifds, entries, mutator._rng)
                good = good and len(out) == len(data) and out[: blk.start] == data[: blk.start]
    except (struct.error, IndexError, ValueError):
        ok = False
    return dict(kind="op", op=f"{order} {op}", n=size, ok=ok, good=good)


def explore_exif() -> list[dict]:
    ops = [op.__name__ for op in exif.ExifMutator(seed=1).ops]
    sizes = range(len(exif.minimal_exif()) + 1)
    return [_exif_op(order, op, n) for order in ("II", "MM") for op in ops for n in sizes]


EXIF_INVARIANTS = {"NeverRaises": "w.ok", "BoundedAndInPlace": "w.good"}
