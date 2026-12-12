"""VP8 / VP9 frame-header mutator (raw or inside IVF).

VP8 (RFC 6386):
  3-byte frame tag: keyframe(1) | version(3) | show(1) | first_partition_size(19)
  keyframe continues with start code 0x9d012a + width/height (14+14 + scaling).

VP9:
  uncompressed header starts with marker/profile/show_existing_frame bits,
  then frame type, error resilient, etc. Tile columns live later.

When the buffer is an IVF container we also allow the existing IVF ops
to fire via the ivf module; this module focuses on the codec payload.
"""

from __future__ import annotations

from enum import IntEnum
from typing import cast

from fuzzer_tool.core.mutations.ivf import parse_ivf, sniff_ivf
from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

VP8_START_CODE = b"\x9d\x01\x2a"
SCAN_LIMIT = 4096


class Op(IntEnum):
    KEYFRAME = 0
    VERSION = 1
    SHOW = 2
    PARTITION_SIZE = 3
    WIDTH_HEIGHT = 4
    PROFILE = 5  # VP9
    SHOW_EXISTING = 6  # VP9
    PAYLOAD = 7


def _is_vp8_keyframe_tag(tag: bytes) -> bool:
    return len(tag) >= 3 and (tag[0] & 1) == 0  # keyframe bit clear


def sniff_vpx(data: bytes) -> bool:
    """IVF with VP8/VP9 fourcc, or a bare VP8 keyframe start code."""
    if sniff_ivf(data) and len(data) >= 12:
        fourcc = data[8:12]
        if fourcc in (b"VP80", b"VP90"):
            return True
    # Bare VP8 keyframe
    return data.find(VP8_START_CODE, 0, SCAN_LIMIT) >= 0


def _payload_start(data: bytes) -> tuple[int, bytes] | None:
    """Return (offset of first codec frame, fourcc-or-empty)."""
    if sniff_ivf(data):
        parsed = parse_ivf(data)
        if parsed is None:
            return None
        frames, _ = parsed
        if not frames:
            return None
        # first frame is size(4)+pts(8)+payload
        if len(frames[0]) < 12:
            return None
        return 32 + 12, data[8:12]  # after IVF header + first frame hdr
    pos = data.find(VP8_START_CODE, 0, SCAN_LIMIT)
    if pos >= 0:
        # start code is inside the keyframe header; back up 3 bytes for the tag
        tag_off = max(0, pos - 3)
        return tag_off, b"VP80"
    return None


def mutate_vpx(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    info = _payload_start(data)
    if info is None:
        return None
    start, fourcc = info
    buf = bytearray(data[:max_len])
    if start >= len(buf):
        return None

    op = Op(rng.randint(0, len(Op) - 1))
    is_vp9 = fourcc == b"VP90"

    # First three bytes are the VP8 frame tag (also used as a safe edit
    # region for VP9 uncompressed header bits).
    if start + 3 > len(buf):
        return None

    if op is Op.KEYFRAME and not is_vp9:
        # Toggle keyframe bit (bit 0 of first byte)
        buf[start] ^= 0x01
    elif op is Op.VERSION and not is_vp9:
        # version is bits 1-3
        ver = rng.randint(0, 7)
        buf[start] = (buf[start] & ~0x0E) | ((ver & 7) << 1)
    elif op is Op.SHOW and not is_vp9:
        buf[start] ^= 0x10  # show_frame bit
    elif op is Op.PARTITION_SIZE and not is_vp9:
        # 19-bit first partition size spans bytes 0-2
        size = cast("int", rng.choice([0, 1, 0x7FFFF, 0xFFFFF]))
        b0 = buf[start] & 0x1F  # keep low 5 bits
        buf[start] = b0 | ((size & 7) << 5)
        buf[start + 1] = (size >> 3) & 0xFF
        buf[start + 2] = (size >> 11) & 0xFF
    elif op is Op.WIDTH_HEIGHT and not is_vp9 and start + 10 <= len(buf):
        # After start code: width_scale(2)+width(14) + height_scale(2)+height(14)
        # We just overwrite the two 16-bit LE values after the 3-byte start code.
        off = start + 3 + 3  # tag + start code
        if off + 4 <= len(buf):
            w = cast("int", rng.choice([0, 1, 2, 16383, 16384, 0x3FFF]))
            h = cast("int", rng.choice([0, 1, 2, 16383, 16384, 0x3FFF]))
            buf[off : off + 2] = w.to_bytes(2, "little")
            buf[off + 2 : off + 4] = h.to_bytes(2, "little")
    elif op is Op.PROFILE and is_vp9:
        # profile is in the first few bits of the uncompressed header
        bit = rng.randint(0, 3)
        buf[start] ^= 1 << bit
    elif op is Op.SHOW_EXISTING and is_vp9:
        buf[start] ^= 0x08  # common location for show_existing_frame
    else:
        # Generic payload flip inside the first 32 bytes of the frame
        region = min(start + 32, len(buf))
        if region > start:
            i = rng.randint(start, region - 1)
            buf[i] ^= 1 << rng.randint(0, 7)

    return bytes(buf)


def mutate(data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
    rng = rng or get_default_rand_pool()
    out = mutate_vpx(data, max_len=max_len, rng=rng)
    return out if out is not None else data
