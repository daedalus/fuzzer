"""Tests for `jp2_struct_mutate`: JP2 boxes, SOT, rare markers, COD fields."""

from __future__ import annotations

import struct

import pytest

from fuzzer_tool.core.mutations import jp2_struct as j
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

from .support.format_seeds import j2k, jp2

MAX_LEN = 1 << 16
SEEDS = range(60)
JP2 = jp2()
STREAM = j2k()


def _lengths_ok(stream: bytes) -> bool:
    """Marker segments before the first SOT chain exactly to it."""
    pos = 2
    while stream[pos : pos + 2] != j.SOT:
        pos += 2 + struct.unpack_from(">H", stream, pos + 2)[0]
        if pos >= len(stream):
            return False
    return True


def test_seed_is_valid():
    assert _lengths_ok(STREAM)
    assert j._stream_span(JP2) is not None


@pytest.mark.parametrize("name", j.MARKER_NAMES)
def test_honest_marker_chains_to_sot(name):
    """With an honest length the inserted segment keeps the header walkable."""
    for seed in range(200):
        rng = RandPool(seed)
        seg = j._segment(name, rng)
        size = struct.unpack_from(">H", seg, 2)[0]
        if size != len(seg) - 2:
            continue
        out = STREAM[: STREAM.find(j.SOT_HEAD)] + seg + STREAM[STREAM.find(j.SOT_HEAD) :]
        assert _lengths_ok(out)
        return
    pytest.fail("no honest draw")


def test_marker_lies_reachable():
    honest = set()
    for seed in range(60):
        seg = j._segment("COM", RandPool(seed))
        honest.add(struct.unpack_from(">H", seg, 2)[0] == len(seg) - 2)
    assert honest == {True, False}


def test_jp2c_length_follows_codestream_edit():
    """Falsification: a stream edit that changes length must rewrite jp2c's LBox."""
    out = j._on_stream(JP2, j._marker, RandPool(2))
    boxes, tail = j._parse(out)
    assert tail == b"" and boxes[-1].typ == b"jp2c"
    assert len(out) > len(JP2)


def test_sot_edit_touches_only_sot():
    at = STREAM.find(j.SOT_HEAD)
    for seed in SEEDS:
        out = j._sot(STREAM, RandPool(seed))
        assert out is not None and len(out) == len(STREAM)
        diff = [i for i, (a, b) in enumerate(zip(out, STREAM, strict=True)) if a != b]
        assert all(at + 4 <= i < at + j.SOT_LEN for i in diff)


def test_cod_edit_changes_one_field():
    for seed in SEEDS:
        out = j._cod(STREAM, RandPool(seed))
        diff = [i for i, (a, b) in enumerate(zip(out, STREAM, strict=True)) if a != b]
        cod = STREAM.find(j.COD)
        assert all(cod + 5 <= i < cod + j.COD_MIN for i in diff)


def test_header_ops_keep_boxes_parseable():
    for seed in SEEDS:
        for op in (j.Jp2Op.IHDR, j.Jp2Op.BPCC, j.Jp2Op.COLR, j.Jp2Op.PCLR):
            out = j._apply(op, JP2, RandPool(seed))
            if out is None:
                continue
            boxes, _ = j._parse(out)
            assert [b.typ for b in boxes][-1] == b"jp2c"
            assert j._jp2h(boxes) is not None


def test_bare_codestream_markers():
    out = j.mutate_jp2_struct(STREAM, MAX_LEN, rng=RandPool(0))
    assert out is None or out.startswith(j.SOC)


def test_gate_does_not_take_bare_codestream():
    """The box ops need the JP2 signature; bare streams stay with jpeg2000_chunk_mutate."""
    assert format_gate_matches("jp2_struct_mutate", JP2)
    assert not format_gate_matches("jp2_struct_mutate", STREAM)


@pytest.mark.parametrize(
    "junk",
    [
        b"",
        j.JP2_SIG,
        j.JP2_SIG + b"\xff" * 30,
        j.JP2_SIG + struct.pack(">I", 1) + b"jp2c",
        j.SOC,
        j.SOC + j.SOT_HEAD,
    ]
    + [JP2[:n] for n in (13, 40, 90, 150)],
)
def test_adversarial_inputs_never_raise(junk):
    for seed in SEEDS:
        out = j.mutate_jp2_struct(junk, 256, rng=RandPool(seed))
        assert out is None or len(out) <= 256


def test_registry_and_dispatch():
    assert "jp2_struct_mutate" in REGISTRY.names()
    assert callable(getattr(OperatorEngine, "_op_jp2_struct_mutate", None))
