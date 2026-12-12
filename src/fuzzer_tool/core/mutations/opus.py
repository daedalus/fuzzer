"""Opus TOC / frame-count / length-coding mutator (RFC 6716).

Opus packets (raw or inside Ogg/WebM) start with a TOC byte:

  config (5 bits) | stereo (1) | code (2)

code selects framing:
  0  one frame
  1  two equal frames
  2  two unequal frames (1-byte length of first)
  3  0–48 frames; next byte is frame count M (or VBR/padding flags)

Mutating TOC flips SILK↔CELT↔hybrid modes and stereo. Frame-count and
length edges hit the VBR length decoder and the 48-frame limit. No CRC
on the raw packet itself (Ogg page CRC is handled by ogg_chunk_mutate).
"""

from __future__ import annotations

from enum import IntEnum
from typing import cast

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

_TOC_CODE_MASK = 0x03
_MAX_FRAMES = 48  # RFC 6716 §3.2.5
SCAN_LIMIT = 4096
MIN_PACKET = 1


class Op(IntEnum):
    TOC_CONFIG = 0
    TOC_STEREO = 1
    TOC_CODE = 2
    FRAME_COUNT = 3
    LENGTH_BYTE = 4
    PAYLOAD = 5


def _find_packet(data: bytes) -> int | None:
    """First plausible Opus packet start (TOC byte present)."""
    if not data:
        return None
    # Prefer offset 0 (raw .opus / after Ogg page header already stripped by caller)
    if len(data) >= MIN_PACKET:
        return 0
    return None


def sniff_opus(data: bytes) -> bool:
    """Cheap gate: non-empty buffer whose first byte looks like a TOC."""
    # Any byte is a legal TOC; require at least one more byte for code 2/3
    # so we have something to mutate. Accept pure single-frame packets too.
    return len(data) >= 1


def mutate_opus(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    """Mutate TOC / frame-count / length coding of one Opus packet."""
    if not data:
        return None
    buf = bytearray(data[:max_len])
    if not buf:
        return None

    op = Op(rng.randint(0, len(Op) - 1))
    toc = buf[0]
    code = toc & _TOC_CODE_MASK

    if op is Op.TOC_CONFIG:
        # Flip one of the 5 config bits (mode / bandwidth)
        bit = rng.randint(3, 7)
        buf[0] ^= 1 << bit
    elif op is Op.TOC_STEREO:
        buf[0] ^= 1 << 2
    elif op is Op.TOC_CODE:
        new_code = cast("int", rng.choice([0, 1, 2, 3]))
        buf[0] = (toc & ~_TOC_CODE_MASK) | new_code
    elif op is Op.FRAME_COUNT and code == 3 and len(buf) >= 2:
        # M = 0..48 (or 0xC0|M for padding, 0x80|M for VBR)
        edges: tuple[int, ...] = (0, 1, 2, 47, 48, 49, 63, 0x80, 0xC0, 0xFF)
        buf[1] = cast("int", rng.choice(edges))
    elif op is Op.LENGTH_BYTE and code in (2, 3) and len(buf) >= 3:
        # First length byte after TOC(+count)
        idx = 2 if code == 3 else 1
        if idx < len(buf):
            edges = (0, 1, 251, 252, 253, 254, 255)
            buf[idx] = cast("int", rng.choice(edges))
    else:
        # Payload bit flip
        if len(buf) > 1:
            i = rng.randint(1, len(buf) - 1)
            buf[i] ^= 1 << rng.randint(0, 7)

    return bytes(buf)


# Compatibility alias used by operator_registry / OperatorEngine
def mutate(data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
    rng = rng or get_default_rand_pool()
    out = mutate_opus(data, max_len=max_len, rng=rng)
    return out if out is not None else data
