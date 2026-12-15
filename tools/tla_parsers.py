"""TLA+ model of the nested-container parsers, explored by running the real code.

``tools/tla_extract.py parser_depth --check``. Each state is one real call:
a parser on *n* nested containers, or ``_comp_algo_positions`` on one short
leaf. Bounded: the listed nesting levels, and every leaf up to SCAN_LEN bytes.
"""

from __future__ import annotations

import itertools
import struct
import sys

from fuzzer_tool.core.mutations import avif, generic, isobmff, mkv_codec_cfg, webm, webp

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
        stack.extend((c, level + 1) for c in node.children)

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


def emit(states: list[dict]) -> tuple[str, str, list[str]]:
    records = [
        "[" + ", ".join(f"{k} |-> {_literal(v)}" for k, v in s.items()) + "]" for s in states
    ]
    out = [
        "---- MODULE ParserDepth ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        *[f"{name} == {body}" for name, body in _INVARIANTS.items()],
        "",
        *[f"S{i} == {r}" for i, r in enumerate(records)],
        "",
        "Init == w \\in {" + ", ".join(f"S{i}" for i in range(len(records))) + "}",
        "",
        "Next == UNCHANGED w",
        "",
        "====",
    ]
    return "ParserDepth", "\n".join(out) + "\n", list(_INVARIANTS)
