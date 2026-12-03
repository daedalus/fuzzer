#!/usr/bin/env python3
"""Animated GIF of a corpus replay: one frame per exec, one pixel per SHM slot.

Frame n is exec n, seeds in discovery order: the key order of the state's
edge_tracker.seed_edges (inserted once per new seed, popped on eviction). The grid is
side x side, side = ceil(sqrt(num_entries)); slot s sits at (s // side, s % side).
A pixel's grey level is the AFL hit-count bucket of that slot's edge in that exec:

    0 black   untouched          5  8-15 hits
    1         1 hit              6  16-31
    2         2                  7  32-127
    3         3                  8  128+ (white)
    4         4-7

The encoder is hand-rolled and streams frame by frame: Pillow buffers every
frame and folds identical consecutive frames into one, which breaks
frame n == exec n and bounds memory by corpus size instead of by one frame.

Usage:
    python tools/edge_gif.py TARGET -d CORPUS -o edges.gif
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import struct
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from types import TracebackType

import numpy as np
from edge_hit_spectrum import Ctx

from fuzzer_tool.adapters.filesystem import hash_data
from fuzzer_tool.adapters.process import disable_aslr, run_target_file
from fuzzer_tool.adapters.shm import ShmCoverage
from fuzzer_tool.core.count_class import BUCKET_BIT_TABLE, BUCKET_COUNT
from fuzzer_tool.core.elf import estimate_map_size
from fuzzer_tool.core.state_store import STATE_FILENAME, StateStore
from fuzzer_tool.services.minimize import _discover_corpus_files

# state.pkl.gz section whose dict key order is seed discovery order.
SEED_SECTION = "edge_tracker"
SEED_KEYS = "seed_edges"

# Grey level per clamped hit count: the bucket bit's position (1..8), 0 if empty.
_LEVEL = np.array([int(b).bit_length() for b in BUCKET_BIT_TABLE], dtype=np.uint8)
_COUNT_MASK = 0xFFFFFF  # strip the shim's generation byte
_COUNT_CLAMP = 255

# GIF89a constants (spec: https://www.w3.org/Graphics/GIF/spec-gif89a.txt).
MIN_CODE = 4  # 16-colour palette
PALETTE_SIZE = 1 << MIN_CODE
CLEAR = PALETTE_SIZE
EOI = CLEAR + 1
WIDTH = MIN_CODE + 1  # code width, held fixed by the clear cadence below
# Literals per clear: the decoder adds a table entry per literal after the
# first, so 14 keeps next_code < 2**WIDTH and the code width never grows.
CHUNK = (1 << WIDTH) - (EOI + 1)
SUB_BLOCK = 255
GCT_FLAGS = 0x80 | ((MIN_CODE - 1) << 4) | (MIN_CODE - 1)  # global table, 16 colours
DISPOSE_NONE = 0x04  # GCE: leave frame in place
HEADER = b"GIF89a"
LOOP_FOREVER = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
GCE = b"\x21\xf9\x04"
IMAGE_SEP = b"\x2c"
TRAILER = b"\x3b"
MS_PER_CS = 10


def side(num_entries: int) -> int:
    """Smallest square side holding *num_entries* pixels."""
    s = math.isqrt(num_entries)
    return s + (s * s < num_entries)


def paint(slots: np.ndarray, counts: np.ndarray, side_px: int) -> np.ndarray:
    """One exec's frame: slot -> pixel, raw SHM count -> bucket level."""
    flat = np.zeros(side_px * side_px, dtype=np.uint8)
    raw = np.asarray(counts).astype(np.uint32) & _COUNT_MASK
    flat[np.asarray(slots, dtype=np.int64)] = _LEVEL[np.minimum(raw, _COUNT_CLAMP)]
    return flat.reshape(side_px, side_px)


def palette_bytes() -> bytes:
    """Grey ramp over the bucket levels; unused tail entries black."""
    grey = np.zeros(PALETTE_SIZE, dtype=np.uint8)
    grey[: BUCKET_COUNT + 1] = np.arange(BUCKET_COUNT + 1) * 255 // BUCKET_COUNT
    return np.repeat(grey, 3).tobytes()


def _lzw(pixels: np.ndarray) -> bytes:
    """Literal-only LZW stream: CLEAR + CHUNK pixels, repeated, then EOI.

    Every code is WIDTH bits, so the stream is built and bit-packed in numpy.
    Example (CHUNK=2): [a b c] -> CLEAR a b CLEAR c EOI.
    """
    n = pixels.size
    rows = -(-n // CHUNK)
    grid = np.full((rows, CHUNK + 1), 0xFF, dtype=np.uint8)
    grid[:, 0] = CLEAR
    body = np.full(rows * CHUNK, 0xFF, dtype=np.uint8)
    body[:n] = pixels
    grid[:, 1:] = body.reshape(rows, CHUNK)
    codes = grid.reshape(-1)
    codes = np.append(codes[codes != 0xFF], np.uint8(EOI))

    bits = (codes[:, None] >> np.arange(WIDTH, dtype=np.uint8)) & 1
    return np.packbits(bits.reshape(-1), bitorder="little").tobytes()


def _sub_blocks(data: bytes) -> bytes:
    """Split into length-prefixed sub-blocks, then the zero terminator."""
    m = len(data)
    nb = -(-m // SUB_BLOCK)
    blocks = np.zeros((nb, SUB_BLOCK + 1), dtype=np.uint8)
    blocks[:, 0] = SUB_BLOCK
    blocks[-1, 0] = m - (nb - 1) * SUB_BLOCK
    body = np.zeros(nb * SUB_BLOCK, dtype=np.uint8)
    body[:m] = np.frombuffer(data, dtype=np.uint8)
    blocks[:, 1:] = body.reshape(nb, SUB_BLOCK)
    return blocks.reshape(-1)[: m + nb].tobytes() + b"\x00"


class GifWriter:
    """Streaming GIF89a writer: frames go to disk as they arrive."""

    def __init__(self, path: Path, side_px: int, delay_ms: int) -> None:
        self._path = path
        self._side = side_px
        self._delay = struct.pack("<H", max(1, delay_ms // MS_PER_CS))
        self._fp = None

    def __enter__(self) -> GifWriter:
        self._fp = open(self._path, "wb")  # noqa: SIM115 - closed in __exit__
        self._fp.write(HEADER + struct.pack("<HHBBB", self._side, self._side, GCT_FLAGS, 0, 0))
        self._fp.write(palette_bytes() + LOOP_FOREVER)
        return self

    def frame(self, img: np.ndarray) -> None:
        """Append one full-size frame of palette indices."""
        if img.shape != (self._side, self._side):
            raise ValueError(f"frame {img.shape} != ({self._side}, {self._side})")

        dims = struct.pack("<HHHHB", 0, 0, self._side, self._side, 0)
        self._fp.write(GCE + bytes([DISPOSE_NONE]) + self._delay + b"\x00\x00")
        self._fp.write(IMAGE_SEP + dims + bytes([MIN_CODE]))
        self._fp.write(_sub_blocks(_lzw(np.ascontiguousarray(img).reshape(-1))))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._fp.write(TRAILER)
        self._fp.close()


def discovery(corpus: Path) -> tuple[list[bytes], int]:
    """Seed bytes in discovery order, and how many state keys had no file.

    Files the state does not name (crashes, hand-added inputs) are skipped.
    """
    section = StateStore(corpus).load().get(SEED_SECTION)
    keys = section.get(SEED_KEYS) if isinstance(section, dict) else None
    if not isinstance(keys, dict) or not keys:
        raise ValueError(f"no {SEED_SECTION}.{SEED_KEYS} in {corpus / STATE_FILENAME}")

    blobs = (p.read_bytes() for p in _discover_corpus_files(corpus))
    by_hash = {hash_data(b): b for b in blobs}
    seeds = [by_hash[k] for k in keys if k in by_hash]
    return seeds, len(keys) - len(seeds)


def record(
    inputs: Iterable[bytes],
    run: Callable[[bytes], object],
    read: Callable[[], tuple[np.ndarray, np.ndarray]],
    path: Path,
    side_px: int,
    delay_ms: int,
) -> int:
    """Run each input, paint the slots it left live; returns frames written."""
    n = 0
    with GifWriter(path, side_px, delay_ms) as gif:
        for data in inputs:
            run(data)
            gif.frame(paint(*read(), side_px))
            n += 1
    return n


def replay(target: str, corpus: Path, out: Path, timeout: float, delay_ms: int, ctx: Ctx) -> int:
    """Spawn *target* per input on one SHM segment; file-mode input."""
    seeds, missing = discovery(corpus)
    if missing:
        print(f"[!] {missing} state seeds have no file; skipped")

    disable_aslr()  # caller-context ids hash return addresses
    shm = ShmCoverage(estimate_map_size(target))
    env = os.environ.copy()
    env.update(
        {
            "__AFL_SHM_ID": shm.env_id,
            "AFL_MAP_SIZE": str(shm.num_entries),
            "__AFL_CTX_SENSITIVE": ctx.value,
        }
    )
    tmp = tempfile.mkdtemp(prefix="egif_")

    def run(data: bytes) -> object:
        shm.reset_edge_map()
        return run_target_file(target, data, timeout, tmp, [], env=env)

    def read() -> tuple[np.ndarray, np.ndarray]:
        slots, _, counts = shm._scan_with_positions()
        return slots, counts

    try:
        return record(seeds, run, read, out, side(shm.num_entries), delay_ms)
    finally:
        shm.cleanup()
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target")
    ap.add_argument("-d", "--corpus", required=True, type=Path)
    ap.add_argument("-o", "--out", required=True, type=Path, help="output .gif")
    ap.add_argument("-t", "--timeout", type=float, default=1.0)
    ap.add_argument("--delay-ms", type=int, default=50, help="per frame (GIF unit: 10ms)")
    ap.add_argument("--ctx", choices=[c.name.lower() for c in Ctx], default=Ctx.OFF.name.lower())
    args = ap.parse_args()

    ctx = Ctx[args.ctx.upper()]
    n = replay(args.target, args.corpus, args.out, args.timeout, args.delay_ms, ctx)
    print(f"{n} frames -> {args.out}")


if __name__ == "__main__":
    main()
