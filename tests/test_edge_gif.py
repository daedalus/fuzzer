"""Tests for tools/edge_gif.py: one GIF frame per exec, one pixel per SHM slot.

Replay runs through injected callables, so no target is built here. Pillow
decodes the output as an independent oracle for the hand-rolled encoder.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from fuzzer_tool.adapters.filesystem import hash_data
from fuzzer_tool.core.count_class import BUCKET_COUNT, bucket_bit
from fuzzer_tool.core.state_store import StateStore

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))

import edge_gif  # noqa: E402

Image = pytest.importorskip("PIL.Image")

GEN_TAG = 0x05 << 24  # generation byte the shim keeps in a count's top byte


def _decode(path: Path) -> list[np.ndarray]:
    """Every frame Pillow reads back, as palette-index arrays.

    Pillow composites frames after the first to RGB, so map grey back to index.
    """
    grey = np.frombuffer(edge_gif.palette_bytes(), dtype=np.uint8)[::3]
    to_index = np.zeros(256, dtype=np.uint8)
    to_index[grey[: BUCKET_COUNT + 1]] = np.arange(BUCKET_COUNT + 1)
    out = []
    with Image.open(path) as im:
        for k in range(im.n_frames):
            im.seek(k)
            out.append(to_index[np.asarray(im.convert("L"), dtype=np.uint8)])
    return out


def _level(count: int) -> int:
    """Independent oracle: bucket bit's position, 1..8; 0 when empty."""
    return bucket_bit(min(count, 255)).bit_length()


class TestSide:
    @pytest.mark.parametrize("n", [1, 2, 4, 8192, 65536, 262144, 1 << 20])
    def test_smallest_square_that_fits(self, n):
        s = edge_gif.side(n)
        assert s * s >= n
        assert (s - 1) * (s - 1) < n
        assert s == math.ceil(math.sqrt(n))


class TestPaint:
    def test_slot_lands_row_major(self):
        side = edge_gif.side(16)
        img = edge_gif.paint(np.array([0, 5, 15]), np.array([1, 2, 200]), side)
        assert img.shape == (side, side)
        assert img[0, 0] == _level(1)
        assert img[5 // side, 5 % side] == _level(2)
        assert img[15 // side, 15 % side] == _level(200)
        assert np.count_nonzero(img) == 3

    def test_levels_follow_afl_buckets(self):
        counts = np.array([1, 2, 3, 4, 7, 8, 16, 32, 127, 128, 255, 1000])
        img = edge_gif.paint(np.arange(counts.size), counts, edge_gif.side(counts.size))
        got = img.ravel()[: counts.size].tolist()
        assert got == [_level(int(c)) for c in counts]
        assert max(got) == BUCKET_COUNT

    def test_falsify_untouched_slots_stay_dark(self):
        img = edge_gif.paint(np.array([], dtype=np.int64), np.array([]), 8)
        assert not img.any()

    def test_adversarial_generation_byte_is_stripped(self):
        # Raw SHM counts carry the generation tag; it must not saturate the pixel.
        img = edge_gif.paint(np.array([3]), np.array([1 | GEN_TAG]), 4)
        assert img.ravel()[3] == _level(1)

    def test_adversarial_zero_count_live_slot_is_dark(self):
        img = edge_gif.paint(np.array([2]), np.array([GEN_TAG]), 4)
        assert not img.any()


class TestGifWriter:
    def _roundtrip(self, tmp_path, frames, side):
        path = tmp_path / "out.gif"
        with edge_gif.GifWriter(path, side, delay_ms=20) as gif:
            for f in frames:
                gif.frame(f)
        return _decode(path)

    def test_roundtrip_matches_pixels(self, tmp_path):
        side = 7
        cells = np.arange(side * side, dtype=np.uint8)
        frames = [
            ((cells * (k + 2) + k) % (BUCKET_COUNT + 1)).reshape(side, side) for k in range(3)
        ]
        back = self._roundtrip(tmp_path, frames, side)
        assert len(back) == len(frames)
        for want, got in zip(frames, back, strict=True):
            assert np.array_equal(want, got)

    def test_falsify_identical_frames_are_not_merged(self, tmp_path):
        # Frame n must be exec n: Pillow's writer would fold these into one.
        side = 5
        frame = np.zeros((side, side), dtype=np.uint8)
        frame[2, 2] = 3
        back = self._roundtrip(tmp_path, [frame] * 4, side)
        assert len(back) == 4
        assert all(np.array_equal(frame, b) for b in back)

    @pytest.mark.parametrize("side", [1, 2, 3, 4, 13, 64, 91])
    def test_adversarial_sizes_around_chunk_edges(self, tmp_path, side):
        # Pixel counts that are below, at and off the clear-code chunk length.
        frame = (np.arange(side * side, dtype=np.uint8) % (BUCKET_COUNT + 1)).reshape(side, side)
        back = self._roundtrip(tmp_path, [frame], side)
        assert np.array_equal(back[0], frame)

    def test_control_pillow_reads_its_own_gif(self, tmp_path):
        # Hard Rule 46: the oracle must round-trip a GIF it wrote itself.
        side = 6
        frame = (np.arange(side * side, dtype=np.uint8) % 9).reshape(side, side)
        im = Image.fromarray(frame, "P")
        im.putpalette(edge_gif.palette_bytes())
        path = tmp_path / "pil.gif"
        im.save(path)
        assert np.array_equal(_decode(path)[0], frame)

    def test_frame_shape_mismatch_raises(self, tmp_path):
        with (
            edge_gif.GifWriter(tmp_path / "x.gif", 4, delay_ms=10) as gif,
            pytest.raises(ValueError),
        ):
            gif.frame(np.zeros((3, 3), dtype=np.uint8))


class TestRecord:
    def test_one_frame_per_input(self, tmp_path):
        # Fake target: input byte b lights slot b with count b.
        state: dict = {}

        def run(data: bytes) -> None:
            state["slots"] = np.array([data[0]])
            state["counts"] = np.array([data[0]])

        path = tmp_path / "r.gif"
        side = edge_gif.side(16)
        n = edge_gif.record(
            [b"\x01", b"\x03", b"\x01"],
            run,
            lambda: (state["slots"], state["counts"]),
            path,
            side,
            10,
        )
        back = _decode(path)
        assert n == len(back) == 3
        assert back[1].ravel()[3] == _level(3)
        assert np.count_nonzero(back[1]) == 1

    def test_empty_corpus_writes_no_frames(self, tmp_path):
        path = tmp_path / "e.gif"
        n = edge_gif.record([], lambda d: None, lambda: None, path, 4, 10)
        assert n == 0
        assert path.read_bytes().endswith(edge_gif.TRAILER)


def _corpus_with_state(root: Path, blobs: list[bytes], order: list[bytes]) -> None:
    """seeds/<hh>/id_<hash> files plus a state whose seed_edges follow *order*."""
    for k, data in enumerate(blobs):
        h = hash_data(data)
        path = root / "seeds" / h[:2] / f"id_{h}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, ns=(k, k))  # mtime order == blobs order
    store = StateStore(root)
    store.set(edge_gif.SEED_SECTION, {edge_gif.SEED_KEYS: {hash_data(d): [1] for d in order}})
    assert store.save()


class TestDiscovery:
    def test_follows_state_not_mtime(self, tmp_path):
        # Falsification: mtime says a,b,c; the state says c,a,b.
        a, b, c = b"a", b"bb", b"ccc"
        _corpus_with_state(tmp_path, [a, b, c], [c, a, b])
        seeds, missing = edge_gif.discovery(tmp_path)
        assert seeds == [c, a, b]
        assert missing == 0

    def test_adversarial_key_without_file_is_counted(self, tmp_path):
        a, b = b"a", b"bb"
        _corpus_with_state(tmp_path, [a], [b, a])
        seeds, missing = edge_gif.discovery(tmp_path)
        assert seeds == [a]
        assert missing == 1

    def test_adversarial_file_not_in_state_is_skipped(self, tmp_path):
        a, b = b"a", b"bb"
        _corpus_with_state(tmp_path, [a, b], [b])
        assert edge_gif.discovery(tmp_path) == ([b], 0)

    def test_missing_state_raises(self, tmp_path):
        with pytest.raises(ValueError):
            edge_gif.discovery(tmp_path)

    def test_malformed_section_raises(self, tmp_path):
        store = StateStore(tmp_path)
        store.set(edge_gif.SEED_SECTION, [1, 2])
        assert store.save()
        with pytest.raises(ValueError):
            edge_gif.discovery(tmp_path)
