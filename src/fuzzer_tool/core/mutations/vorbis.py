"""Vorbis setup-header mutator (identification / comment / setup).

A Vorbis stream begins with three headers inside Ogg pages (or raw):

  1. Identification  (packet type 1) — version, channels, sample rate,
     bitrate, blocksize.
  2. Comment         (packet type 3) — vendor + user comments.
  3. Setup           (packet type 5) — codebooks, floors, residues,
     mappings, modes.

This mutator locates the first three Vorbis packets (by the common
"vorbis" magic after the packet-type byte) and edits the high-value
fields that libvorbis / FFmpeg vorbisdec validate: channels, rate,
blocksize bits, codebook counts, floor/residue/mapping counts.
"""

from __future__ import annotations

from enum import IntEnum
from typing import cast

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

VORBIS_MAGIC = b"vorbis"
SCAN_LIMIT = 8192
# Packet type byte + "vorbis"
PKT_HDR = 7


class Op(IntEnum):
    CHANNELS = 0
    SAMPLE_RATE = 1
    BITRATE = 2
    BLOCKSIZE = 3
    CODEBOOK_COUNT = 4
    FLOOR_COUNT = 5
    RESIDUE_COUNT = 6
    MAPPING_COUNT = 7
    PAYLOAD = 8


def sniff_vorbis(data: bytes) -> bool:
    """At least one 'vorbis' magic inside the scan window."""
    return data.find(VORBIS_MAGIC, 0, SCAN_LIMIT) >= 0


def _find_packets(data: bytes) -> list[tuple[int, int]]:
    """List of (offset_of_type_byte, packet_type) for identification-like packets."""
    packets: list[tuple[int, int]] = []
    pos = 0
    n = min(len(data), SCAN_LIMIT)
    while pos + PKT_HDR <= n:
        idx = data.find(VORBIS_MAGIC, pos, n)
        if idx < 0:
            break
        type_off = idx - 1
        if type_off < 0:
            pos = idx + 1
            continue
        ptype = data[type_off]
        if ptype in (1, 3, 5):  # identification, comment, setup
            packets.append((type_off, ptype))
        pos = idx + 6
    return packets


def mutate_vorbis(data: bytes, max_len: int = 65536, *, rng: RandPool) -> bytes | None:
    packets = _find_packets(data)
    if not packets:
        return None

    buf = bytearray(data[:max_len])
    # Prefer the identification header (type 1) for rate/channels/blocksize;
    # fall back to setup (type 5) for codebook/floor/residue counts.
    id_pkts = [p for p in packets if p[1] == 1]
    setup_pkts = [p for p in packets if p[1] == 5]
    target = id_pkts[0] if id_pkts else packets[0]
    type_off, ptype = target

    op = Op(rng.randint(0, len(Op) - 1))

    # Identification header layout after type+"vorbis":
    #   version u32 | channels u8 | sample_rate u32 | bitrate_max u32
    #   bitrate_nom u32 | bitrate_min u32 | blocksize_0/1 (4+4 bits) | framing
    id_body = type_off + PKT_HDR  # after type + "vorbis"

    if op is Op.CHANNELS and ptype == 1 and id_body + 5 <= len(buf):
        # channels is a single byte
        edges: tuple[int, ...] = (0, 1, 2, 8, 255)
        buf[id_body + 4] = cast("int", rng.choice(edges))
    elif op is Op.SAMPLE_RATE and ptype == 1 and id_body + 9 <= len(buf):
        off = id_body + 5
        edges = (0, 1, 8000, 44100, 48000, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.BITRATE and ptype == 1 and id_body + 21 <= len(buf):
        # bitrate_nom
        off = id_body + 13
        edges = (0, 1, 128000, 0x7FFFFFFF, 0xFFFFFFFF)
        val = cast("int", rng.choice(edges))
        buf[off : off + 4] = val.to_bytes(4, "little")
    elif op is Op.BLOCKSIZE and ptype == 1 and id_body + 22 <= len(buf):
        # blocksize byte: high 4 = bs0, low 4 = bs1 (legal 6..13)
        edges = (0x00, 0x66, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xFF)
        buf[id_body + 21] = cast("int", rng.choice(edges))
    elif op in (Op.CODEBOOK_COUNT, Op.FLOOR_COUNT, Op.RESIDUE_COUNT, Op.MAPPING_COUNT):
        # These live in the setup header; counts are small integers after
        # the codebook section. We simply flip a byte in the early setup
        # body — enough to desync the count-driven loops.
        if setup_pkts:
            s_off = setup_pkts[0][0] + PKT_HDR
            region = min(s_off + 64, len(buf))
            if region > s_off:
                i = rng.randint(s_off, region - 1)
                buf[i] = rng.randint(0, 255)
        else:
            # Fallback payload flip
            if type_off + 8 < len(buf):
                buf[type_off + 7] ^= 1 << rng.randint(0, 7)
    else:
        # Generic payload flip near the packet start
        region = min(type_off + 32, len(buf))
        if region > type_off:
            i = rng.randint(type_off, region - 1)
            buf[i] ^= 1 << rng.randint(0, 7)

    return bytes(buf)


def mutate(data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
    rng = rng or get_default_rand_pool()
    out = mutate_vorbis(data, max_len=max_len, rng=rng)
    return out if out is not None else data
