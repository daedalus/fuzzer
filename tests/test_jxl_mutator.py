"""Tests for `jxl_mutate`: container boxes and SizeHeader bits."""

from __future__ import annotations

import struct

import pytest

from fuzzer_tool.core.mutations import jxl
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

from .support.format_seeds import JXL

MAX_LEN = 1 << 16
SEEDS = range(40)
CONTAINER = jxl.render(jxl._wrap(JXL, RandPool(1)))


def test_wrap_roundtrips_codestream():
    boxes, tail = jxl.parse_boxes(CONTAINER)
    assert tail == b""
    assert jxl.codestream(boxes) == JXL


@pytest.mark.parametrize("lie", list(jxl.PartLie))
def test_split_keeps_bytes(lie):
    """Whatever the index lie, the part payloads concatenate to the stream."""
    parts = jxl._parts(JXL, RandPool(3), lie)
    got = b"".join(jxl._stream_of(p) for p in parts)
    assert got == JXL


def test_split_honest_marks_last():
    parts = jxl._parts(JXL, RandPool(5), jxl.PartLie.HONEST)
    if parts[0].typ == b"jxlc":
        return
    idx = [struct.unpack(">I", p.payload[:4])[0] for p in parts]
    assert idx[-1] & jxl.LAST_PART
    assert not any(i & jxl.LAST_PART for i in idx[:-1])


def test_size_edit_keeps_bit_length():
    """SizeHeader edits flip only value bits: every byte past the header is intact."""
    fields = jxl.size_fields(JXL)
    header_end = max(f.at + f.width for f in fields) // 8 + 1
    for seed in SEEDS:
        out = jxl._edit_size(JXL, RandPool(seed))
        assert out is None or (len(out) == len(JXL) and out[header_end:] == JXL[header_end:])


def test_size_edit_changes_header():
    outs = {jxl._edit_size(JXL, RandPool(s)) for s in SEEDS}
    outs.discard(None)
    assert any(o != JXL for o in outs)


def test_ratio_zero_never_edited():
    """Falsification: ratio 0 owns the xsize bits after it; an edit would shift them."""
    buf = bytearray(JXL)
    ratio = next(f for f in jxl.size_fields(JXL) if f.is_ratio)
    jxl._put(buf, ratio.at, ratio.width, 0)
    fields = jxl.size_fields(bytes(buf))
    assert fields is not None and len(fields) == 3  # y, ratio, x
    for seed in SEEDS:
        out = jxl._edit_size(bytes(buf), RandPool(seed))
        if out is None:
            continue
        assert jxl._get(out, ratio.at, ratio.width) == 0


def test_bit_flip_stays_in_window():
    for seed in SEEDS:
        out = jxl._flip_bits(JXL, RandPool(seed))
        diff = [i for i, (a, b) in enumerate(zip(out, JXL, strict=True)) if a != b]
        assert diff and all(2 <= i < 2 + jxl.FLIP_WINDOW for i in diff)


def test_every_op_reachable():
    seen = set()
    for seed in range(400):
        for data in (JXL, CONTAINER):
            out = jxl.mutate_jxl(data, MAX_LEN, rng=RandPool(seed))
            if out is not None:
                seen.add(out[:2] == jxl.CODESTREAM_SIG)
    assert seen == {True, False}


@pytest.mark.parametrize(
    "junk",
    [b"", b"\xff", jxl.CODESTREAM_SIG, jxl.CONTAINER_SIG, jxl.CONTAINER_SIG + b"\xff" * 40]
    + [bytes(range(256))[:n] for n in (7, 31)],
)
def test_adversarial_inputs_never_raise(junk):
    """Hostile or truncated inputs decline or mutate; max_len always holds."""
    for seed in SEEDS:
        out = jxl.mutate_jxl(junk, 64, rng=RandPool(seed))
        assert out is None or len(out) <= 64


def test_truncated_codestream_declines_size_edit():
    assert jxl._edit_size(JXL[:6], RandPool(0)) is None


def test_gate_and_dispatch():
    assert "jxl_mutate" in REGISTRY.names()
    assert format_gate_matches("jxl_mutate", JXL)
    assert format_gate_matches("jxl_mutate", CONTAINER)
    assert not format_gate_matches("jxl_mutate", b"RIFF" + bytes(12))
    assert callable(getattr(OperatorEngine, "_op_jxl_mutate", None))
