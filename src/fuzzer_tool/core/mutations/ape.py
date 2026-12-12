"""Monkey's Audio (APE) frame / descriptor mutator.

Native APE layout (FFmpeg ape.c / demux):

  "MAC " (4) version u16 | descriptor bytes (compression level, blocks/frame,
  seek-table length, etc.) then optional seek table then frames.

Classic OOB path: seek-table length vs actual file size. We mutate the
descriptor fields and the seek-table length so the demuxer walks past
the allocation or underflows the table.
"""

from __future__ import annotations

from enum import IntEnum
from typing import cast

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

MAGIC = b"MAC "
SCAN_LIMIT = 4096
# Minimal descriptor after magic+version is roughly 20–50 bytes depending
# on version; we treat the first 32 bytes after magic as the header region.
HEADER_REGION = 32


class Op(IntEnum):
    VERSION = 0
    COMPRESSION = 1
    BLOCKS_PER_FRAME = 2
    SEEK_TABLE_LEN = 3
    FINAL_FRAME_BLOCKS = 4
    PAYLOAD = 5
    TRUNCATE_HEADER = 6


def sniff_ape(data: bytes) -> bool:
    """Magic within the first SCAN_LIMIT bytes."""
    return data.find(MAGIC, 0, SCAN_LIMIT) >= 0


def _header_start(data: bytes) -> int | None:
    pos = data.find(MAGIC, 0, SCAN_LIMIT)
    return pos if pos >= 0 else None


def mutate_ape(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Edit APE descriptor fields or seek-table length."""
    start = _header_start(data)
    if start is None:
        return None

    buf = bytearray(data[:max_len])
    # version is LE u16 right after magic
    ver_off = start + 4
    if ver_off + 2 > len(buf):
        return None

    op = Op(rng.randint(0, len(Op) - 1))

    if op is Op.VERSION:
        # Common versions 3990, 3980, 3800; also edges
        edges: tuple[int, ...] = (0, 1, 3800, 3980, 3990, 0xFFFF)
        ver = cast("int", rng.choice(edges))
        buf[ver_off : ver_off + 2] = ver.to_bytes(2, "little")
    elif op is Op.COMPRESSION and ver_off + 4 <= len(buf):
        # compression level sits early in the descriptor (version-dependent)
        off = ver_off + 2
        edges = (0, 1000, 2000, 3000, 4000, 5000, 0xFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 2] = val.to_bytes(2, "little")
    elif op is Op.BLOCKS_PER_FRAME and ver_off + 8 <= len(buf):
        off = ver_off + 4
        edges = (0, 1, 73728, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.SEEK_TABLE_LEN and ver_off + 16 <= len(buf):
        # seek table length — classic OOB when larger than remaining bytes
        off = ver_off + 12
        edges = (0, 1, 4, len(buf), len(buf) + 1, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.FINAL_FRAME_BLOCKS and ver_off + 20 <= len(buf):
        off = ver_off + 16
        edges = (0, 1, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.TRUNCATE_HEADER:
        # Cut the descriptor short so later fields are read from payload
        keep = start + 4 + rng.randint(0, 8)
        return bytes(buf[:keep])
    else:
        # Payload / residual header bit flip
        region_end = min(start + 4 + HEADER_REGION, len(buf))
        if region_end > start + 4:
            i = rng.randint(start + 4, region_end - 1)
            buf[i] ^= 1 << rng.randint(0, 7)

    return bytes(buf)


def mutate(data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
    rng = rng or get_default_rand_pool()
    out = mutate_ape(data, max_len=max_len, rng=rng)
    return out if out is not None else data
