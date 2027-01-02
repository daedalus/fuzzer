"""Tests for the H.264 slice-header mutator (`h264_slice_mutate`).

ffmpeg is the independent oracle: ``trace_headers`` for the syntax, the
decoder for slice data left intact behind an edited header.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest
import tools.gen_h264_seeds as gen

from fuzzer_tool.core.mutations import h264_slice as hs
from fuzzer_tool.core.operator_categories import OPERATOR_CATEGORIES
from fuzzer_tool.core.operator_registry import format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool

from .support.scripted_rng import ScriptedRng

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SEEDS = {name: build() for name, build in gen.SEEDS.items()}
SC = b"\x00\x00\x00\x01"
# Traced with the slice, but outside slice_header().
NOT_HEADER = {"forbidden_zero_bit", "nal_ref_idc", "nal_unit_type", "cabac_alignment_one_bit"}
Edit = hs.Edit
# x264 streams: CABAC, CAVLC, interlaced (field_pic / MBAFF syntax).
X264 = {
    "cabac": ("-profile:v", "main", "-bf", "2"),
    "cavlc": ("-profile:v", "baseline"),
    "interlaced": ("-profile:v", "main", "-x264-params", "tff=1:bframes=2"),
}


def _ffmpeg(data: bytes, *out: str) -> tuple[bytes, str]:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-threads", "1", "-f", "h264", "-i", "pipe:0"]
    done = subprocess.run([*cmd, *out], input=data, capture_output=True, timeout=10, check=False)
    return done.stdout, done.stderr.decode(errors="replace")


def _decode(data: bytes) -> tuple[bytes, str]:
    out = ("-loglevel", "warning", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1")
    return _ffmpeg(data, *out)


def _trace(data: bytes) -> list[list[int]]:
    """Per slice, every header value ffmpeg read, in bitstream order."""
    _, log = _ffmpeg(data, "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-")
    slices: list[list[int]] = []
    for line in log.splitlines():
        if line.endswith("Slice Header"):
            slices.append([])
        elif re.search(r"\] (Sequence|Picture) Parameter Set$|Supplemental", line):
            slices.append([])  # collects a non-slice unit; dropped below
            slices[-1].append(-(10**9))
            continue

        m = re.search(r"\d+\s+([\w\[\]]+)\s+[01]+ = (-?\d+)$", line)
        if m and slices and m[1] not in NOT_HEADER:
            slices[-1].append(int(m[2]))
    return [s for s in slices if s and s[0] != -(10**9)]


def _x264(kind: str) -> bytes:
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=8:duration=1"]
    cmd += ["-pix_fmt", "yuv420p", "-c:v", "libx264", *X264[kind], "-f", "h264", "pipe:1"]
    done = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
    if done.returncode:
        pytest.skip("libx264 not available")
    return done.stdout


def _headers(data: bytes) -> list[hs.Header]:
    found = [hs.parse_slice(data, s) for s in hs.find_slices(data)]
    assert all(found)
    return found


def _values(h: hs.Header) -> list[int]:
    return [f.value for f in h.fields()]


def _get(h: hs.Header, name: str) -> list[int]:
    return [f.value for f in h.fields() if f.name == name]


def _index(data: bytes, slice_type: int) -> int:
    """Index of the first slice of *slice_type*."""
    return next(i for i, h in enumerate(_headers(data)) if h.kind == slice_type)


def _edit(data: bytes, index: int, edit: hs.Edit, **draws) -> bytes | None:
    """Run one scripted edit; the edit is addressed by its offered position."""
    offered = hs.offered(_headers(data)[index])
    randints = [index, offered.index(edit), *draws.pop("randints", ())]
    return hs.mutate_h264_slice(data, rng=ScriptedRng(randints=randints, **draws))


# ── Parser ────────────────────────────────────────────────────────────


@needs_ffmpeg
@pytest.mark.parametrize("name", sorted(SEEDS))
def test_parse_matches_ffmpeg(name):
    """Every header value agrees with ffmpeg's own parser, in order."""
    assert [_values(h) for h in _headers(SEEDS[name])] == _trace(SEEDS[name])


@needs_ffmpeg
@pytest.mark.parametrize("kind", sorted(X264))
def test_parse_x264(kind):
    """CABAC, CAVLC and interlaced headers from a real encoder."""
    data = _x264(kind)
    assert [_values(h) for h in _headers(data)] == _trace(data)


@pytest.mark.parametrize("name", sorted(SEEDS))
def test_rebuild_identity(name):
    """Control: writing an unedited header back changes nothing."""
    data = SEEDS[name]
    for s in hs.find_slices(data):
        assert hs.rebuild(data, s, hs.parse_slice(data, s)) == data


@needs_ffmpeg
@pytest.mark.parametrize("kind", sorted(X264))
def test_rebuild_x264(kind):
    data = _x264(kind)
    for s in hs.find_slices(data):
        assert hs.rebuild(data, s, hs.parse_slice(data, s)) == data


# ── Slice data survives a header that changes length ──────────────────


@needs_ffmpeg
def test_cabac_realigned():
    """QP delta resized on a CABAC slice: data stays byte-aligned, no decode error."""
    data = _x264("cabac")
    s = hs.find_slices(data)[1]
    head = hs.parse_slice(data, s)
    field = next(f for f in head.fields() if f.name == "slice_qp_delta")
    before = field.value
    field.value = before + 1 if abs(before) not in (0, 1, 3, 7) else before + 2

    out = hs.rebuild(data, s, head)
    pixels, log = _decode(out)
    assert out != data
    assert log == ""
    assert len(pixels) == len(_decode(data)[0])


@needs_ffmpeg
def test_pcm_realigned():
    """idr_pic_id 0 -> 1 adds two bits before I_PCM; samples do not move."""
    data = SEEDS["refs16"]
    s = hs.find_slices(data)[0]
    head = hs.parse_slice(data, s)
    next(f for f in head.fields() if f.name == "idr_pic_id").value = 1
    out = hs.rebuild(data, s, head)
    assert out != data
    assert _decode(out) == _decode(data)


@needs_ffmpeg
def test_unaligned_pcm_breaks():
    """Falsification: without the realignment the same edit is visible."""
    data = SEEDS["refs16"]
    s = hs.find_slices(data)[0]
    head = hs.parse_slice(data, s)
    next(f for f in head.fields() if f.name == "idr_pic_id").value = 1
    head.data = hs.DataKind.PLAIN
    assert _decode(hs.rebuild(data, s, head)) != _decode(data)


# ── Edits ─────────────────────────────────────────────────────────────


def test_scalar_weight():
    """One luma weight to an edge; every other value is unchanged."""
    data = SEEDS["bipred_edges"]
    b = _index(data, hs.B)
    head = _headers(data)[b]
    names = [f.name for f in hs.scalars(head)]
    at = names.index("luma_weight")
    old = _values(head)
    out = _edit(data, b, Edit.SCALAR, randints=[at], choice_idxs=[0])

    new = _values(_headers(out)[b])
    changed = [(a, c) for a, c in zip(old, new, strict=True) if a != c]
    assert changed == [(127, hs.WEIGHT_EDGES[0])]


def test_scalar_skips_structure():
    """No field whose value decides what follows is offered as a scalar."""
    for data in SEEDS.values():
        for head in _headers(data):
            assert not {f.name for f in hs.scalars(head)} & hs.STRUCTURAL


def test_counts_resize_table():
    """num_ref_idx 1 -> 3: the weight table grows with it and still parses."""
    data = SEEDS["weightp"]
    p = _index(data, hs.P)
    at = hs.COUNT_EDGES.index(2) - 1  # the current 0 is not offered
    out = _edit(data, p, Edit.COUNTS, choice_idxs=[at])
    head = _headers(out)[p]
    assert _get(head, "num_ref_idx_l0_active_minus1") == [2]
    assert len(_get(head, "luma_weight_flag")) == 3


def test_reorder_list():
    """L0 gets two drawn list edits, closed by END."""
    data = SEEDS["weightp"]
    p = _index(data, hs.P)
    out = _edit(data, p, Edit.REORDER, randints=[2, 0, 2], choice_idxs=[1, 3])
    head = _headers(out)[p]
    assert _get(head, "ref_pic_list_modification_flag") == [1]
    assert _get(head, "modification_of_pic_nums_idc") == [0, 2, 3]
    assert _get(head, "modification_arg") == [hs.REF_EDGES[1], hs.REF_EDGES[3]]


def test_weights_redrawn():
    """A flag-only table becomes an explicit one."""
    data = SEEDS["pcm_inter"]
    p = _index(data, hs.P)
    out = _edit(data, p, Edit.WEIGHTS, choice_idxs=[2, 0, 1])
    head = _headers(out)[p]
    assert _get(head, "luma_log2_weight_denom") == [hs.DENOM_EDGES[2]]
    assert _get(head, "luma_weight") == [hs.WEIGHT_EDGES[0]]
    assert _get(head, "chroma_offset") == [hs.WEIGHT_EDGES[1]] * 2


def test_marking_ops():
    """Sliding window -> MMCO 3 (two arguments) then 5 (none)."""
    data = SEEDS["weightp"]
    p = _index(data, hs.P)
    out = _edit(data, p, Edit.MARKING, randints=[2, 3, 5], choice_idxs=[0, 2])
    head = _headers(out)[p]
    assert _get(head, "adaptive_ref_pic_marking_mode_flag") == [1]
    assert _get(head, "memory_management_control_operation") == [3, 5, 0]
    assert _get(head, "mmco_arg") == [hs.REF_EDGES[0], hs.REF_EDGES[2]]


def test_deblock_adds_offsets():
    """disable_deblocking_filter_idc 1 -> 0 brings both offsets with it."""
    data = SEEDS["weightp"]
    out = _edit(data, 0, Edit.DEBLOCK, choice_idxs=[0, 1, 2])
    head = _headers(out)[0]
    assert _get(head, "disable_deblocking_filter_idc") == [0]
    assert _get(head, "slice_alpha_c0_offset_div2") == [hs.DEBLOCK_EDGES[1]]
    assert _get(head, "slice_beta_offset_div2") == [hs.DEBLOCK_EDGES[2]]


@needs_ffmpeg
def test_pred_mode_rewrites_slices():
    """PPS average -> explicit: every B slice gains a table, decode stays clean."""
    data = SEEDS["bipred_average"]
    b = _index(data, hs.B)
    n_b = sum(h.kind == hs.B for h in _headers(data))
    out = _edit(data, b, Edit.PRED_MODE, choice_idxs=[0] + [2, 3, 4, 3, 4] * n_b)

    heads = [h for h in _headers(out) if h.kind == hs.B]
    assert all(_get(h, "luma_weight") == [1, 1] for h in heads)
    pixels, log = _decode(out)
    assert log == ""
    assert len(pixels) == len(_decode(data)[0])


@needs_ffmpeg
def test_pred_mode_drops_tables():
    """Explicit -> average: the tables go, and the pixels are the average."""
    flat = gen.flat_bipred(100, 60, gen.BiWeight(1, 50, 1, 50, 0))
    b = _index(flat, hs.B)
    out = _edit(flat, b, Edit.PRED_MODE, choice_idxs=[0])
    pixels, log = _decode(out)
    frame = len(pixels) // 3
    assert log == ""
    assert set(pixels[frame : frame + gen.LUMA_BYTES]) == {80}


# ── Gate, bounds and hostile input ────────────────────────────────────


def test_gate():
    data = SEEDS["weightp"]
    first_slice = hs.find_slices(data)[0].start
    assert format_gate_matches("h264_slice_mutate", data)
    assert not format_gate_matches("h264_slice_mutate", data[: first_slice - 5])
    assert not format_gate_matches("h264_slice_mutate", b"\x00\x00\x01\xba" + data)
    assert "h264_slice_mutate" in OPERATOR_CATEGORIES["format"]


def test_slice_without_ps():
    """Falsification: a slice whose parameter sets are missing declines."""
    data = SC + b"\x67\x42" + SC + b"\x65\x88\x84"
    assert hs.mutate_h264_slice(data, rng=ScriptedRng()) is None


@pytest.mark.parametrize("seed", range(8))
def test_hostile_bytes(seed):
    """Adversarial: damaged and truncated streams neither raise nor overrun."""
    rng = RandPool(seed)
    for data in SEEDS.values():
        buf = bytearray(data[: rng.randint(40, len(data))])
        for _ in range(6):
            buf[rng.randint(5, len(buf) - 1)] = rng.randint(0, 255)
        out = hs.mutate_h264_slice(bytes(buf), max_len=2048, rng=rng)
        assert out is None or 0 < len(out) <= 2048


def test_many_parameter_sets():
    """Adversarial: thousands of PS units stay linear (bounded by --timeout)."""
    data = SEEDS["weightp"]
    first_slice = data.index(SC + b"\x65")
    flood = data[:first_slice] * 3000 + data[first_slice:]
    out = hs.mutate_h264_slice(flood, max_len=len(flood) * 2, rng=RandPool(1))
    assert out is not None and out != flood


@pytest.mark.parametrize("edit", list(Edit))
def test_edit_output_parses(edit):
    """Each edit that changes structure yields headers the parser accepts."""
    data = SEEDS["weightp"]
    p = _index(data, hs.P)
    head = _headers(data)[p]
    assert edit in hs.offered(head)
    s = hs.find_slices(data)[p]
    out = hs.apply_edit(data, s, head, edit, RandPool(7))
    assert len(hs.find_slices(out)) == len(hs.find_slices(data))
    if edit is not Edit.SCALAR:  # a scalar may name a missing PPS
        assert hs.parse_slice(out, hs.find_slices(out)[p]) is not None
