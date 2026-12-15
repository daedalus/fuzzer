"""Tests for `mov_atom_mutate`: QuickTime-only atoms."""

from __future__ import annotations

import struct
import zlib

import pytest

from fuzzer_tool.core.mutations import mov
from fuzzer_tool.core.mutations.mp4_path import find_boxes
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

from .support.mp4_build import avcc, esds, mp4, stsd

SPS = b"\x67\x42\xc0\x1e\xed\x08\xf2"
PPS = b"\x68\xce\x0f\xc8"
VIDEO = mp4(stsd(b"avc1", avcc(SPS, PPS)))
AUDIO = mp4(stsd(b"mp4a", esds(b"\x12\x10")))
MAX_LEN = 1 << 16
SEEDS = range(60)
HDR = 8


def _tree_ok(data: bytes, pos: int = 0, end: int | None = None) -> bool:
    end = len(data) if end is None else end
    while pos < end:
        size = struct.unpack_from(">I", data, pos)[0]
        if size < HDR or pos + size > end:
            return False
        nested = data[pos + 4 : pos + 8] in (b"moov", b"trak", b"mdia", b"minf", b"stbl")
        if nested and not _tree_ok(data, pos + HDR, pos + size):
            return False
        pos += size
    return pos == end


def _run(op: mov.QtOp, data: bytes, seed: int) -> bytes | None:
    return mov._dispatch(op, data, RandPool(seed))


def _stco_target(data: bytes) -> int:
    (hit,) = find_boxes(data, frozenset({b"stco"}))
    return struct.unpack_from(">I", data, hit.start + 16)[0]


@pytest.mark.parametrize("op", list(mov.QtOp))
def test_ops_keep_atom_tree_and_chunk_offsets(op):
    """Every op that fires leaves a walkable tree and stco pointing at mdat's payload."""
    fired = 0
    for seed in SEEDS:
        for seed_file in (VIDEO, AUDIO):
            out = _run(op, seed_file, seed)
            if out is None:
                continue
            fired += 1
            assert _tree_ok(out)
            if op is mov.QtOp.CMOV:
                continue  # stco now lives inside the compressed payload
            target = _stco_target(out)
            assert out[target - HDR + 4 : target] == b"mdat"
    if op in (mov.QtOp.CTAB, mov.QtOp.VEXT):
        assert fired  # video entry present
    if op is mov.QtOp.WAVE:
        assert fired


def test_cmov_honest_roundtrip():
    """Falsification: an honest draw's cmvd inflates back to the original moov payload."""
    for seed in range(300):
        out = _run(mov.QtOp.CMOV, VIDEO, seed)
        (moov,) = find_boxes(out, frozenset({b"moov"}))
        body = out[moov.start + HDR : moov.start + moov.size]
        cmvd = body.find(b"cmvd")
        raw = struct.unpack_from(">I", body, cmvd + 4)[0]
        packed = body[cmvd + 8 :]
        try:
            inner = zlib.decompress(packed)
        except zlib.error:
            continue
        if raw == len(inner):
            (orig,) = find_boxes(VIDEO, frozenset({b"moov"}))
            assert inner == VIDEO[orig.start + HDR : orig.start + orig.size]
            return
    pytest.fail("no honest draw")


def test_cmov_declines_when_already_wrapped():
    wrapped = _run(mov.QtOp.CMOV, VIDEO, 0)
    assert _run(mov.QtOp.CMOV, wrapped, 1) is None


def test_ctab_palette_follows_fixed_fields():
    out = _run(mov.QtOp.CTAB, VIDEO, 4)
    (hit,) = find_boxes(out, frozenset({b"stsd"}))
    entry = out[hit.start + HDR + 8 : hit.start + hit.size]
    body = entry[HDR:]
    depth, ctab_id = struct.unpack_from(">HH", body, mov.DEPTH_OFF)
    assert ctab_id == 0 and depth in mov.DEPTH_EDGES
    assert len(entry) > HDR + mov.VISUAL_FIXED + 8


def test_tmcd_adds_entry_and_updates_count():
    out = _run(mov.QtOp.TMCD, VIDEO, 1)
    (hit,) = find_boxes(out, frozenset({b"stsd"}))
    payload = out[hit.start + HDR : hit.start + hit.size]
    count = struct.unpack_from(">I", payload, 4)[0]
    _, entries, tail = mov._split_stsd(payload)
    assert count == len(entries) == 2 and entries[1][4:8] == b"tmcd" and tail == b""


def test_ftyp_becomes_quicktime():
    out = _run(mov.QtOp.FTYP, VIDEO, 2)
    assert out[8:12] == b"qt  "


def test_tail_atom_is_appended_after_last_atom():
    out = _run(mov.QtOp.TAIL, VIDEO, 3)
    assert out.startswith(VIDEO) and len(out) > len(VIDEO)


def test_audio_only_ops_decline_on_video():
    """Falsification: wave needs an audio entry."""
    assert all(_run(mov.QtOp.WAVE, VIDEO, s) is None for s in SEEDS)


def test_video_only_ops_decline_on_audio():
    assert all(_run(mov.QtOp.CTAB, AUDIO, s) is None for s in SEEDS)
    assert all(_run(mov.QtOp.VEXT, AUDIO, s) is None for s in SEEDS)


@pytest.mark.parametrize(
    "junk",
    [
        b"",
        b"ftyp",
        struct.pack(">I", 8) + b"moov",
        struct.pack(">I", 0xFFFFFFFF) + b"moov" + bytes(8),
    ]
    + [VIDEO[:n] for n in (4, 12, 40, 100)]
    + [bytes([0xFF]) * 64],
)
def test_adversarial_inputs_never_raise(junk):
    for seed in SEEDS:
        out = mov.mutate_mov(junk, 512, rng=RandPool(seed))
        assert out is None or len(out) <= 512


def test_gate_and_dispatch():
    assert "mov_atom_mutate" in REGISTRY.names()
    assert format_gate_matches("mov_atom_mutate", VIDEO)
    assert not format_gate_matches("mov_atom_mutate", b"RIFF" + bytes(12))
    assert callable(getattr(OperatorEngine, "_op_mov_atom_mutate", None))
