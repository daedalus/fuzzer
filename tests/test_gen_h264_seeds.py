"""Tests for tools/gen_h264_seeds.py: hand-written H.264 inter-prediction seeds.

ffmpeg is the independent oracle: its decoder for pixels and frame counts,
its ``trace_headers`` bitstream filter for syntax elements.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest
import tools.gen_h264_seeds as gen

from fuzzer_tool.core.mutations.h264_ps import sniff_h264_ps

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
NAMES = sorted(gen.SEEDS)
LUMA = gen.SIDE * gen.SIDE
FRAME = LUMA * 3 // 2
BASE = 100  # flat luma of the first reference
OTHER = 60  # flat luma of the second


def _ffmpeg(data: bytes, *out: str) -> tuple[bytes, str]:
    """Feed *data* as raw H.264; (stdout, stderr)."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-threads", "1", "-f", "h264", "-i", "pipe:0"]
    done = subprocess.run([*cmd, *out], input=data, capture_output=True, timeout=10, check=False)
    return done.stdout, done.stderr.decode(errors="replace")


def _decode(data: bytes) -> tuple[bytes, str]:
    out = ("-loglevel", "warning", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1")
    return _ffmpeg(data, *out)


def _syntax(data: bytes) -> dict[str, set[int]]:
    """Syntax element name (indices stripped) -> values ffmpeg read."""
    _, log = _ffmpeg(data, "-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-")
    seen: dict[str, set[int]] = {}
    for name, value in re.findall(r"\d+\s+(\w+)(?:\[\d+\])*\s+[01]+ = (-?\d+)", log):
        seen.setdefault(name, set()).add(int(value))
    return seen


def _pictures(data: bytes) -> int:
    """Coded pictures: slice NALs (types 1, 5) whose first_mb_in_slice is 0."""
    return len(re.findall(rb"\x00\x00\x01[\x01\x21\x41\x61\x05\x25\x45\x65][\x80-\xff]", data))


def _bipred(w0: int, o0: int, w1: int, o1: int, log_wd: int) -> int:
    """H.264 eq. 8-299 on flat BASE / OTHER references."""
    value = (BASE * w0 + OTHER * w1 + 2**log_wd) >> (log_wd + 1)
    return min(255, max(0, value + ((o0 + o1 + 1) >> 1)))


@pytest.mark.parametrize("name", NAMES)
def test_seed_shape(name):
    """Each seed fits the default --max-len, is deterministic and trips the PS sniffer."""
    data = gen.SEEDS[name]()
    assert 0 < len(data) <= gen.MAX_SEED_BYTES
    assert data == gen.SEEDS[name]()
    assert sniff_h264_ps(data)


@needs_ffmpeg
@pytest.mark.parametrize("name", NAMES)
def test_seed_decodes(name):
    """ffmpeg decodes every coded picture without one warning."""
    data = gen.SEEDS[name]()
    pixels, log = _decode(data)
    assert log == ""
    assert len(pixels) == FRAME * _pictures(data)


@needs_ffmpeg
def test_oracle_sees_damage():
    """Falsification: the clean-decode oracle fails on a missing reference."""
    data = gen.SEEDS["ref_reorder"]()
    idr = data.index(b"\x00\x00\x01\x65")
    after = data.index(b"\x00\x00\x01", idr + 4)
    _, log = _decode(data[:idr] + data[after:])
    assert log != ""


@needs_ffmpeg
@pytest.mark.parametrize(
    "weights",
    [
        (1, 0, 1, 0, 0),  # control: plain average
        (64, 0, -64, 0, 5),
        (1, 127, 1, 127, 0),
        (-128, -128, 127, 127, 7),
        (127, 0, 127, 0, 0),  # sum out of spec range, still clipped to 255
        (-3, 5, 7, -9, 2),
    ],
)
def test_bipred_pixels(weights):
    """Decoded B samples equal the spec formula, so weights reach the DSP."""
    w0, o0, w1, o1, log_wd = weights
    pixels, log = _decode(gen.flat_bipred(BASE, OTHER, gen.BiWeight(w0, o0, w1, o1, log_wd)))
    assert log == ""
    frames = [pixels[i : i + LUMA] for i in range(0, len(pixels), FRAME)]
    assert [set(f) for f in frames] == [{BASE}, {_bipred(*weights)}, {OTHER}]


@needs_ffmpeg
def test_pack_covers_syntax():
    """The pack as a whole carries every feature x264 seeds lack."""
    seen: dict[str, set[int]] = {}
    for build in gen.SEEDS.values():
        for name, values in _syntax(build()).items():
            seen.setdefault(name, set()).update(values)

    assert {0, 1, 2} <= seen["weighted_bipred_idc"]
    assert {-128, 127} <= seen["luma_weight_l0"] & seen["luma_weight_l1"]
    assert {-128, 127} <= seen["luma_offset_l0"] & seen["chroma_offset_l1"]
    assert {0, 7} <= seen["luma_log2_weight_denom"]
    assert {0, 1, 2, 3} <= seen["modification_of_pic_nums_idc"]
    assert set(range(7)) <= seen["memory_management_control_operation"]
    assert {0, 1} <= seen["direct_spatial_mv_pred_flag"]
    assert 16 in seen["max_num_ref_frames"]
    assert 15 in seen["num_ref_idx_l0_active_minus1"]


def test_generate_writes_pack(tmp_path):
    """Every seed lands in seeds/, and nothing is left staged beside it."""
    written = gen.generate(tmp_path / "seeds")
    assert {p.name for p in written} == {gen.PREFIX + n for n in NAMES}
    assert all(p.read_bytes() for p in written)
    assert [p.name for p in tmp_path.iterdir()] == ["seeds"]


def test_pcm_start_codes():
    """Adversarial: all-zero PCM must not fake a start code inside a slice."""
    data = gen.flat_bipred(0, 0, gen.BiWeight(1, 0, 1, 0, 0))
    assert data.count(b"\x00\x00\x01") == 5  # SPS, PPS, three slices


@pytest.mark.parametrize("bad", [b"", bytes(gen.PCM_BYTES - 1), bytes(gen.PCM_BYTES + 1)])
def test_pcm_size_checked(bad):
    """Adversarial: a wrong-size PCM macroblock raises instead of desyncing."""
    with pytest.raises(ValueError, match="PCM"):
        gen.code_mbs(gen.SliceType.I, (bad,), "")
