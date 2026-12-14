"""P0 1-5 of handover_code_review_2026-12-14: hostile input must not raise."""

import struct

import pytest

from fuzzer_tool.core.mutations import avif, isobmff, mkv_codec_cfg, webm, webp
from fuzzer_tool.core.mutations.generic import MAX_NEST_DEPTH

DEEP = 1500


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def _nest_box(kind: bytes, levels: int) -> bytes:
    data = _box(b"free", b"x")
    for _ in range(levels):
        data = _box(kind, data)
    return data


def _nest_webm(levels: int) -> bytes:
    body = b""
    for _ in range(levels):
        body = b"\xae" + webm._encode_size_vint(len(body)) + body
    head = b"\x1a\x45\xdf\xa3\x80"
    return head + b"\x18\x53\x80\x67" + webm._encode_size_vint(len(body)) + body


def _nest_anmf(levels: int) -> bytes:
    data = b""
    for _ in range(levels):
        payload = bytes(16) + data
        data = b"ANMF" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(data)) + b"WEBP" + data


def _depth(nodes) -> int:
    best, stack = 0, [(n, 1) for n in nodes]
    while stack:
        node, level = stack.pop()
        best = max(best, level)
        stack.extend((c, level + 1) for c in node.children)
    return best


CASES = [
    (webm.parse_webm, webm.serialize_webm, _nest_webm),
    (isobmff.parse_boxes, isobmff.serialize_boxes, lambda n: _nest_box(b"moov", n)),
    (
        lambda d: avif._parse_boxes(d, 0, len(d)),
        isobmff.serialize_boxes,
        lambda n: _nest_box(b"iprp", n),
    ),
    (webp.parse_webp, webp.serialize_webp, _nest_anmf),
]
IDS = ["webm", "isobmff", "avif", "webp"]


@pytest.mark.parametrize(("parse", "serialize", "build"), CASES, ids=IDS)
class TestDeepNesting:
    def test_capped_and_lossless(self, parse, serialize, build):
        data = build(DEEP)
        nodes = parse(data)

        assert _depth(nodes) <= MAX_NEST_DEPTH + 1
        assert bytes(serialize(nodes)) == data

    def test_shallow_fully_parsed(self, parse, serialize, build):
        """Falsification: the cap must not truncate ordinary nesting."""
        assert _depth(parse(build(8))) >= 8


class TestCompAlgoBounds:
    @pytest.mark.parametrize("tail", [b"\x42\x54", b"\x42\x54\x81"])
    def test_truncated_id_at_end(self, tail):
        leaf = webm.Element(0x6D80, b"\x6d\x80", b"", 0, b"\x00" + tail)

        assert mkv_codec_cfg._comp_algo_positions(leaf) == []

    def test_complete_entry_at_end(self):
        leaf = webm.Element(0x6D80, b"\x6d\x80", b"", 0, b"\x42\x54\x81\x00")

        assert mkv_codec_cfg._comp_algo_positions(leaf) == [0]
