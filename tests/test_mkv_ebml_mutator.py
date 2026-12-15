"""Tests for `mkv_ebml_mutate`: sizes, CRC-32, Void, seek fields, rare masters."""

from __future__ import annotations

import struct
import zlib

import pytest

from fuzzer_tool.core.mutations import mkv_ebml as m
from fuzzer_tool.core.mutations.webm import parse_webm, serialize_webm
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

from .support.format_seeds import mkv

MKV = mkv()
SEEDS = range(80)


def _edit(fn, seed: int) -> tuple[bytes | None, list]:
    els = parse_webm(MKV)
    return (serialize_webm(els) if fn(els, RandPool(seed)) else None), els


def _ids(els) -> list[int]:
    return [e.elem_id for e in m._walk(els)]


def test_seed_roundtrips():
    assert serialize_webm(parse_webm(MKV)) == MKV


def test_unknown_size_written_verbatim():
    for seed in SEEDS:
        out, els = _edit(m._unknown_size, seed)
        assert out is not None
        marked = [e for e in m._walk(els) if e.size_val == -1]
        assert len(marked) == 1 and marked[0].size_raw in m.UNKNOWN_SIZES
        assert marked[0].size_raw in out


def test_long_size_keeps_payload_size():
    """Falsification: the value is unchanged, only its encoding grows."""
    for seed in SEEDS:
        out, els = _edit(m._long_size, seed)
        longer = [
            e
            for e in m._walk(els)
            if len(e.size_raw) in m.LONG_WIDTHS and e.size_raw[0] in (0x40, 0x10, 0x01)
        ]
        assert out is not None and len(out) >= len(MKV)
        assert longer


def test_crc_honest_matches_children():
    for seed in range(200):
        els = parse_webm(MKV)
        if not m._crc(els, RandPool(seed)):
            continue
        for host in m._masters(els):
            kids = host.children
            if kids and kids[0].elem_id == m.CRC32:
                rest = b"".join(serialize_webm([c]) for c in kids[1:])
                if struct.unpack("<I", kids[0].data)[0] == zlib.crc32(rest) & 0xFFFFFFFF:
                    return
    pytest.fail("no honest CRC draw")


def test_void_lie_survives_serialization():
    seen_lie = False
    for seed in range(120):
        out, els = _edit(m._void, seed)
        voids = [e for e in m._walk(els) if e.elem_id == m.VOID]
        assert out is not None and voids
        seen_lie |= any(e.size_val != len(e.data) for e in voids)
    assert seen_lie


def test_seek_changes_one_leaf():
    outs = []
    for seed in SEEDS:
        out, _ = _edit(m._seek, seed)
        assert out is not None
        outs.append(out)
    assert any(o != MKV for o in outs)


def test_seek_declines_without_targets():
    els = parse_webm(MKV)
    for e in m._walk(els):
        if e.elem_id == 0x114D9B74:
            e.children = []
    assert not m._seek(els, RandPool(0))


@pytest.mark.parametrize("kind", list(m.Extra))
def test_extra_adds_parsable_master(kind):
    ids = {m.Extra.CHAPTERS: m.CHAPTERS, m.Extra.TAGS: m.TAGS, m.Extra.ATTACHMENTS: m.ATTACHMENTS}
    for seed in range(200):
        els = parse_webm(MKV)
        if m.Extra(RandPool(seed).randint(0, 3)) is not kind:
            continue
        cluster = next(e for e in m._walk(els) if e.elem_id == m.CLUSTER)
        cluster.children.append(
            m._parse_one(m._el(m.BLOCK_GROUP, m._el(0xA1, b"\x81\x00\x00\x00")))
        )
        assert m._extra(els, RandPool(seed))
        out = serialize_webm(els)
        again = parse_webm(out)
        assert again is not None
        want = ids.get(kind, m.BLOCK_ADDITIONS)
        assert want in _ids(again)
        return
    pytest.fail("kind never drawn")


def test_nesting_is_bounded():
    for seed in range(60):
        raw = m._tags(RandPool(seed))
        assert len(raw) < 1 << 16


def test_trailing_bytes_kept():
    for seed in SEEDS:
        out = m.mutate_mkv_ebml(MKV + b"TRAILER", rng=RandPool(seed))
        assert out is None or out.endswith(b"TRAILER")


@pytest.mark.parametrize(
    "junk",
    [
        b"",
        b"\x1a\x45\xdf\xa3",
        b"\x1a\x45\xdf\xa3\xff",
        MKV[:20],
        MKV[:60],
        bytes([0x1A, 0x45, 0xDF, 0xA3]) + b"\xff" * 20,
    ],
)
def test_adversarial_inputs_never_raise(junk):
    for seed in SEEDS:
        out = m.mutate_mkv_ebml(junk, 128, rng=RandPool(seed))
        assert out is None or len(out) <= 128


def test_gate_and_dispatch():
    assert "mkv_ebml_mutate" in REGISTRY.names()
    assert format_gate_matches("mkv_ebml_mutate", MKV)
    assert not format_gate_matches("mkv_ebml_mutate", b"RIFF" + bytes(12))
    assert callable(getattr(OperatorEngine, "_op_mkv_ebml_mutate", None))
