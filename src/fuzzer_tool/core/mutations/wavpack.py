"""WavPack block mutator (``wvpk`` header + metadata sub-blocks).

WavPack 4/5 block layout (wavpack.com + FFmpeg wavpack.c):

  "wvpk" (4)
  ckSize u32          — size of the rest of the block
  version u16
  track_no u8, index_no u8
  total_samples u32, block_index u32, block_samples u32
  flags u32, crc u32
  then zero or more metadata sub-blocks:
    id u8 | (odd-size bit, large bit) | size | data

Flags encode hybrid/lossless, float, etc. Metadata ids carry
channel info, sample rate, decorrelation terms. Classic paths:
lying ckSize, oversized metadata size, flag combinations the
decoder does not expect.
"""

from __future__ import annotations

from enum import IntEnum
from typing import cast

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

MAGIC = b"wvpk"
SCAN_LIMIT = 4096
# Fixed header after magic: ckSize(4) + version..crc = 32 bytes total after magic
FIXED_HDR = 32


class Op(IntEnum):
    CKSIZE = 0
    VERSION = 1
    BLOCK_SAMPLES = 2
    FLAGS = 3
    CRC = 4
    META_ID = 5
    META_SIZE = 6
    PAYLOAD = 7


def sniff_wavpack(data: bytes) -> bool:
    return data.find(MAGIC, 0, SCAN_LIMIT) >= 0


def _block_start(data: bytes) -> int | None:
    pos = data.find(MAGIC, 0, SCAN_LIMIT)
    return pos if pos >= 0 else None


def mutate_wavpack(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    start = _block_start(data)
    if start is None:
        return None

    buf = bytearray(data[:max_len])
    if start + 4 + FIXED_HDR > len(buf):
        # Still allow ckSize / magic-region edits on short buffers
        pass

    op = Op(rng.randint(0, len(Op) - 1))
    base = start + 4  # after magic

    if op is Op.CKSIZE and base + 4 <= len(buf):
        edges: tuple[int, ...] = (0, 1, 24, 32, len(buf) - start - 4, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[base : base + 4] = val.to_bytes(4, "little")
    elif op is Op.VERSION and base + 6 <= len(buf):
        # version is u16 little at offset +4 after ckSize
        off = base + 4
        edges = (0, 0x402, 0x403, 0x410, 0xFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 2] = val.to_bytes(2, "little")
    elif op is Op.BLOCK_SAMPLES and base + 20 <= len(buf):
        off = base + 16  # after total_samples + block_index
        edges = (0, 1, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.FLAGS and base + 24 <= len(buf):
        off = base + 20
        # Flip interesting flag bits (hybrid, float, mono, etc.)
        flags = int.from_bytes(buf[off : off + 4], "little")
        bit = rng.randint(0, 31)
        flags ^= 1 << bit
        buf[off : off + 4] = flags.to_bytes(4, "little")
    elif op is Op.CRC and base + 28 <= len(buf):
        off = base + 24
        edges = (0, 1, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.META_ID and base + FIXED_HDR + 1 <= len(buf):
        # First metadata id byte
        off = base + FIXED_HDR
        # id is low 5 bits; high bits are odd-size / large
        new_id = rng.randint(0, 0x1F)
        # Preserve or randomise the large/odd flags
        flags = rng.randint(0, 3) << 5
        buf[off] = new_id | flags
    elif op is Op.META_SIZE and base + FIXED_HDR + 2 <= len(buf):
        off = base + FIXED_HDR + 1
        # size byte (or 24-bit when large bit set)
        edges = (0, 1, 0x7F, 0xFF)
        buf[off] = cast("int", rng.choice(edges))
    else:
        # Payload / residual bit flip inside the fixed header or early meta
        region_end = min(base + FIXED_HDR + 16, len(buf))
        if region_end > base:
            i = rng.randint(base, region_end - 1)
            buf[i] ^= 1 << rng.randint(0, 7)

    return bytes(buf)


def mutate(data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
    rng = rng or get_default_rand_pool()
    out = mutate_wavpack(data, max_len=max_len, rng=rng)
    return out if out is not None else data
