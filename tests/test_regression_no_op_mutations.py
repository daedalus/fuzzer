"""Regression: no registered mutation operator may be a pure no-op.

``byte_shuffle`` shuffled a throwaway bytearray slice copy and returned its
input byte-for-byte unchanged for every input (see
``test_mutations.TestByteShuffleRegression``). An operator like that is worse
than useless: the schedulers still select it, spend budget on it, and credit
it, so it dilutes every bandit/Elo signal while producing nothing.

This sweep drives *every* registered operator through the real dispatch table
(``REGISTRY.dispatch``) over a fixed, diverse input battery and requires that
each operator which declares itself *available* (``REGISTRY.available``) for an
input changes at least one input.

To stay deterministic and non-flaky, each operator is evaluated in isolation
with the fuzzer RNG reseeded per repetition, so one operator's RNG consumption
never cascades into another's. Operators gated on runtime scheduling state a
unit test does not build (dictionary scratch, grammar, cmplog pairs,
CEM/markov) report themselves unavailable and are skipped, so no
hand-maintained skip list is needed beyond one structural operator noted below.

Those skips were a blind spot, not a safe default: an operator that is only
ever *reachable* with runtime state is also only ever *checkable* with it, and
``crc_learn`` was a pure no-op there for exactly that reason -- its
availability gate is ``ChecksumLearner.ensure_model()``, true for any of three
checksum families, while the handler consumed only two of them. A target whose
checksum recovered as XOR-bitmask offered ``crc_learn`` on every selection and
got nothing back.

``TestStateGatedOperatorsAreNotNoOps`` below closes that hole: it builds the
state each gate wants and sweeps the operators that only appear once it exists.
Its ``test_every_selectable_operator_is_reachable`` is the guard-the-guard --
adding a new state-gated operator without teaching ``_build_gated_state`` how
to reach it fails there rather than silently reopening the blind spot.
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import struct
import tempfile
import zipfile
import zlib
from types import SimpleNamespace
from unittest.mock import patch

import fuzzer_tool.core.mutations as _mutations
from fuzzer_tool.core.ec import SECP256K1
from fuzzer_tool.core.format_fsm import parse_fsm
from fuzzer_tool.core.mutations.ldpc_fix import parse_alist
from fuzzer_tool.core.mutations.montgomery import SECP256K1_FIELD_P
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.services.fuzzer import Fuzzer

from .support import ntfs_build, tcpip_build, zfs_build
from .support.ext_build import build_ext2, build_ext4
from .support.fat_build import Kind, build_fat
from .support.ldpc_codes import HAMMING_N, HAMMING_ROWS, alist_text
from .support.mp4_build import avcc, esds, mp4, stsd

_REPS = 12
_BASE_SEED = 4242


def _minimal_elf64() -> bytes:
    """A structurally valid ELF64 with one program header and two sections.

    ``elf_chunk_mutate``'s availability predicate only checks the magic and
    the class/endianness bytes, but the mutator itself parses the full
    header and patches real offset/count fields, so a bare ``\\x7fELF`` is
    not enough to exercise it -- hence this synthesized body.
    """
    phoff, phentsize, phnum = 64, 56, 1
    shoff, shentsize, shnum = phoff + phentsize * phnum, 64, 2

    ehdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)  # 64-bit, LE, v1, SysV
    ehdr += struct.pack(
        "<HHIQQQIHHHHHH",
        2,  # e_type    = ET_EXEC
        0x3E,  # e_machine = x86-64
        1,  # e_version
        0x401000,  # e_entry
        phoff,
        shoff,
        0,  # e_flags
        64,  # e_ehsize
        phentsize,
        phnum,
        shentsize,
        shnum,
        1,  # e_shstrndx
    )
    phdr = struct.pack(
        "<IIQQQQQQ", 1, 5, 0, 0x400000, 0x400000, 0x100, 0x100, 0x1000
    )  # PT_LOAD, R+X
    sh_null = bytes(shentsize)
    sh_strtab = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shoff + shentsize * shnum, 0x11, 0, 0, 1, 0)
    return ehdr + phdr + sh_null + sh_strtab + b"\x00.shstrtab\x00" + bytes(16)


def _binary_stl(triangles: int = 2) -> bytes:
    """Binary STL: 80-byte header, u32 triangle count, count * 50 bytes.

    Has no magic, so its sniffer checks that length invariant -- meaning a
    truncated or padded sample silently fails to register.
    """
    out = bytearray(b"synthetic binary STL".ljust(80, b"\x00"))
    out += struct.pack("<I", triangles)
    for _ in range(triangles):
        out += struct.pack("<12f", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0)
        out += struct.pack("<H", 0)  # attribute byte count
    return bytes(out)


def _webp() -> bytes:
    vp8 = b"\x9d\x01\x2a" + bytes(29)
    body = b"WEBP" + b"VP8 " + struct.pack("<I", len(vp8)) + vp8
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _pgs() -> bytes:
    """One PGS presentation segment: magic, pts, dts, type, length, payload."""
    payload = bytes(range(16))
    return b"PG" + struct.pack(">IIBH", 1, 0, 0x16, len(payload)) + payload


def _mpegts() -> bytes:
    """Two synced 188-byte MPEG-TS packets: a PAT on PID 0, then one packet
    carrying an adaptation field, so mpegts_chunk_mutate's sniffer (sync byte
    at both offset 0 and 188) and its adaptation-field mutation both have
    something to act on."""
    pat_payload = bytes([0x00, 0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00])
    pat_payload += bytes([0x00, 0x01, 0xE1, 0x00]) + bytes(4)
    pat_header = bytes([0x47, 0x40, 0x00, 0x10])
    pat = pat_header + pat_payload + b"\xff" * (188 - len(pat_header) - len(pat_payload))

    af = bytes([0x01, 0x00])  # adaptation_field_length=1, no flags set
    af_header = bytes([0x47, 0x01, 0x01, 0x30])  # PID 0x0101, adaptation+payload
    af_pkt = af_header + af + b"\xff" * (188 - len(af_header) - len(af))
    return pat + af_pkt


def _h264_annexb() -> bytes:
    """Two Annex-B NAL units (SPS then PPS start codes)."""
    return (
        b"\x00\x00\x00\x01\x67\x42\xc0\x1e"
        + bytes(24)
        + b"\x00\x00\x00\x01\x68\xce\x3c\x80"
        + bytes(16)
    )


def _ogg() -> bytes:
    """One minimal Ogg BOS page: "OggS" header, no payload beyond a single
    lacing byte, kept short so it doesn't skew corpus_invariants' shared-
    byte accounting the way a full page with random payload would."""
    header = (
        b"OggS"
        + bytes([0, 0x02])  # version, header_type=BOS
        + bytes(8)  # granule_position
        + bytes(4)  # serial_number
        + bytes(4)  # sequence_number
        + bytes(4)  # checksum
        + bytes([1])  # page_segments
        + bytes([4])  # segment_table: one 4-byte segment
    )
    return header + bytes(4)


def _flv() -> bytes:
    """Minimal FLV: 9-byte header, one small audio tag, trailing size."""
    header = b"FLV" + bytes([1, 0x04]) + (9).to_bytes(4, "big")
    data = bytes(8)
    tag = bytes([8]) + len(data).to_bytes(3, "big") + bytes(4) + bytes(3) + data
    return header + bytes(4) + tag + (11 + len(data)).to_bytes(4, "big")


def _asf() -> bytes:
    """Minimal ASF: empty Header Object followed by a small Data Object,
    kept short for the same corpus_invariants reason as `_ogg`."""
    header_obj_guid = bytes.fromhex("3026B2758E66CF11A6D900AA0062CE6C")
    data_obj_guid = bytes.fromhex("3626B2758E66CF11A6D900AA0062CE6C")
    header_obj = header_obj_guid + (24).to_bytes(8, "little")
    data_body = bytes(8)
    data_obj = data_obj_guid + (24 + len(data_body)).to_bytes(8, "little") + data_body
    return header_obj + data_obj


def _mpegps() -> bytes:
    """MPEG-PS: generated pack + system header + video and private PES + end."""
    from fuzzer_tool.core.mutations.mpegps import MpegpsMutator
    from fuzzer_tool.core.rand_pool import RandPool

    return MpegpsMutator()._generate_random_ps(rng=RandPool(seed=1))


def _adts() -> bytes:
    """Two minimal ADTS AAC frames (7-byte header + 8-byte payload each).

    ``adts_chunk_mutate`` and ``mp3_chunk_mutate`` had no battery sample of
    their own and were reaching the sweep only through the format-operator
    bootstrap lottery, which made their coverage here a function of how
    much RNG the fixture happened to consume before the sweep ran. An
    explicit sample makes both deterministically reachable.

    Header: syncword 0xFFF, MPEG-4, layer 00, protection_absent=1, AAC LC,
    44.1 kHz, 2 channels, frame_length 15.
    """
    frame = bytes([0xFF, 0xF1, 0x50, 0x80, 0x01, 0xFF, 0xFC]) + bytes(8)
    return frame * 2


def _mp3() -> bytes:
    """Two MPEG-1 Layer III frame headers with short payloads.

    Byte 1 is 0xFB rather than ADTS's 0xF1 precisely so the two sniffers'
    cross-checks are exercised: 0xF1 has the reserved MP3 layer value and
    0xFB fails ADTS's fixed-layer check, so neither sample matches the
    other's operator.
    """
    return (bytes([0xFF, 0xFB, 0x90, 0x00]) + bytes(60)) * 2


def _avif() -> bytes:
    """Minimal AVIF: ftyp declaring the brand, then a meta box carrying a
    single hdlr child. Built by hand rather than via ``AvifMutator``'s
    generator so the sweep exercises the operator against an input it did
    not itself produce, and kept short for the same corpus_invariants
    reason as `_ogg`."""
    ftyp_payload = b"avif" + bytes(4) + b"avifmif1"
    ftyp = (8 + len(ftyp_payload)).to_bytes(4, "big") + b"ftyp" + ftyp_payload
    hdlr_payload = bytes(8) + b"pict" + bytes(13)
    hdlr = (8 + len(hdlr_payload)).to_bytes(4, "big") + b"hdlr" + hdlr_payload
    meta_payload = bytes(4) + hdlr  # meta is a FullBox: version/flags first
    meta = (8 + len(meta_payload)).to_bytes(4, "big") + b"meta" + meta_payload
    return ftyp + meta


def _isobmff_multi() -> bytes:
    """ftyp + two free boxes + mdat: 4 top-level boxes for wfc_reorder_learned
    (isobmff_chunk_mutate's single-``ftyp`` sniffer sample has nothing to
    reorder -- this one has >=3 sibling boxes with >1 distinct kind)."""

    def box(t: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + t + payload

    return (
        box(b"ftyp", b"isom" + bytes(4))
        + box(b"free", bytes(4))
        + box(b"mdat", b"X" * 40)
        + box(b"free", bytes(4))
    )


def _gif_multi() -> bytes:
    """GIF89a header + LSD/GCT + one graphic-control extension + one image +
    trailer: enough blocks and kinds for wfc_reorder_learned to have
    something to reorder between the pinned header and trailer."""
    lsd = bytes([10, 0, 10, 0, 0x80, 0, 0])
    gct = b"\x00\x00\x00\xff\xff\xff" * 2
    gce = b"\x21\xf9\x04\x00\x00\x00\x00\x00\x00"
    image = b"\x2c" + bytes([0, 0, 0, 0, 10, 0, 10, 0, 0]) + b"\x02" + b"\x02\x4c\x01\x00"
    return b"GIF89a" + lsd + gct + gce + image + b"\x3b"


def _webp_multi() -> bytes:
    """VP8X + ANIM + ICCP: 3 top-level chunks (the sniffer sample above,
    ``_webp()``, has only one -- VP8 -- which wfc_reorder_learned declines
    on for lack of anything to reorder)."""

    def chunk(fourcc: bytes, payload: bytes) -> bytes:
        out = fourcc + struct.pack("<I", len(payload)) + payload
        if len(payload) % 2:
            out += b"\x00"
        return out

    body = chunk(b"VP8X", bytes(10)) + chunk(b"ANIM", bytes(6)) + chunk(b"ICCP", b"Y" * 20)
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body


def _riff_multi() -> bytes:
    """fmt /data/JUNK: 3 top-level RIFF chunks for wfc_reorder_learned (the
    WAVE sample above in the inline list is truncated mid-chunk)."""

    def chunk(fourcc: bytes, payload: bytes) -> bytes:
        out = fourcc + struct.pack("<I", len(payload)) + payload
        if len(payload) % 2:
            out += b"\x00"
        return out

    body = chunk(b"fmt ", bytes(16)) + chunk(b"data", b"Z" * 30) + chunk(b"JUNK", bytes(4))
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def _avi() -> bytes:
    """RIFF/AVI with LIST hdrl + avih: the walker behind covering_array_avi."""

    def chunk(fourcc: bytes, payload: bytes) -> bytes:
        return fourcc + struct.pack("<I", len(payload)) + payload

    avih = struct.pack("<10I", 33333, 1000, 0, 0x10, 240, 0, 1, 65536, 320, 200) + bytes(16)
    body = chunk(b"LIST", b"hdrl" + chunk(b"avih", avih)) + chunk(b"LIST", b"movi")
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"AVI " + body


def _vp8l() -> bytes:
    """Lossless WebP (VP8L signature + packed size word)."""
    payload = b"\x2f" + struct.pack("<I", 639 | (479 << 14)) + bytes(6)
    body = b"VP8L" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body


def _mp4_tkhd() -> bytes:
    """ftyp + moov/trak/tkhd (v0): the walker behind covering_array_isobmff_tkhd."""

    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + kind + payload

    tkhd = struct.pack(">B3sIIIII8x", 0, b"\x00\x00\x07", 1, 2, 1, 0, 1000)
    tkhd += (
        struct.pack(">hhhh", 0, 0, 0x0100, 0) + bytes(36) + struct.pack(">II", 640 << 16, 480 << 16)
    )
    return box(b"ftyp", b"isom" + bytes(4) + b"isom") + box(
        b"moov", box(b"trak", box(b"tkhd", tkhd))
    )


def _zip_multi() -> bytes:
    """Two-entry ZIP: local headers, central directory and EOCD for the zip_* walkers."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.txt", b"hello world" * 8)
        z.writestr("bb.txt", b"goodbye" * 8)
    return buf.getvalue()


def _sqlite() -> bytes:
    """Minimal SQLite database: the 100-byte file header plus one empty
    leaf page. Enough for the sniffer (which requires a full header) and
    for every header-field operator; the b-tree operators find a valid but
    cell-free page."""
    page_size = 512
    page = bytearray(page_size)
    page[0:16] = b"SQLite format 3\x00"
    page[16:18] = page_size.to_bytes(2, "big")
    page[18] = 1  # write version
    page[19] = 1  # read version
    page[21] = 64  # max payload fraction
    page[22] = 32  # min payload fraction
    page[23] = 32  # leaf payload fraction
    page[24:28] = (1).to_bytes(4, "big")  # change counter
    page[28:32] = (1).to_bytes(4, "big")  # db size in pages
    page[44:48] = (4).to_bytes(4, "big")  # schema format
    page[56:60] = (1).to_bytes(4, "big")  # text encoding: utf8
    page[92:96] = (1).to_bytes(4, "big")  # version-valid-for
    page[100] = 0x0D  # leaf table b-tree page, zero cells
    page[105:107] = (page_size & 0xFFFF).to_bytes(2, "big")  # content start
    return bytes(page)


def _lz4_frame() -> bytes:
    """lz4_read.c frame path with one stored block, so recompress_lz4 has content."""
    from fuzzer_tool.core.mutations.lz4 import header_checksum

    desc = b"\x60\x40"  # version 01 + block independence, 64 KiB blocks
    body = b"hello lz4 frame content"
    block = (len(body) | 0x80000000).to_bytes(4, "little") + body
    return b"\x00\x04\x22\x4d\x18" + desc + bytes((header_checksum(desc),)) + block + bytes(4)


def _mldsa_sig() -> bytes:
    """ML-DSA-44 signature (FIPS 204 sigEncode): z = 0, rows (1, 5), (), (7,)."""
    k, omega, z_bits, gamma1 = 4, 80, 18, 1 << 17
    z = sum(gamma1 << (i * z_bits) for i in range(4 * 256)).to_bytes(
        4 * 256 * z_bits // 8, "little"
    )
    hints = bytes((1, 5, 7)) + bytes(omega - 3) + bytes((2, 2, 3, 3))
    assert len(hints) == omega + k
    return bytes(32) + z + hints


def _png_idat() -> bytes:
    """1x1 grey PNG with a real IDAT stream for recompress_png_idat."""

    def chunk(fourcc: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(fourcc + payload).to_bytes(4, "big")
        return len(payload).to_bytes(4, "big") + fourcc + payload + crc

    ihdr = (1).to_bytes(4, "big") * 2 + bytes((8, 0, 0, 0, 0))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00\x7f"))
        + chunk(b"IEND", b"")
    )


# Short enough for one SHA-256 block once padded (<= 55 bytes).
_SHA_MSG = b"user=guest&role=viewer"


def _battery() -> list[bytes]:
    """Fixed input battery: random inputs of several lengths (deterministic via
    a local seed) plus magic-prefixed samples so format-aware operators become
    available and get exercised."""
    rng = random.Random(999)
    inputs = [
        bytes(rng.randrange(256) for _ in range(n)) for n in (8, 32, 128, 512) for _ in range(4)
    ]
    inputs += [
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(30),
        b"\xff\xd8\xff\xe0\x00\x10JFIF" + bytes(30),
        b"GIF89a" + bytes(30),
        b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(30),
        bytes(4) + b"ftypisom" + bytes(30),
        b"\x1aE\xdf\xa3" + bytes(30),
        b"PK\x03\x04" + bytes(30),
        b"\x1f\x8b\x08\x00" + bytes(30),
        b"Rar!\x1a\x07\x00" + bytes(30),
        b"BM\x8a\x00\x00\x00" + bytes(30),
        # CFHD (Cineform) and a raw JPEG 2000 codestream (SOC + SIZ): the
        # two sniffers no other battery entry satisfies. jpeg2000's wants
        # either the JP2 signature box or the bare 0xFF4F marker, and the
        # seeded random inputs never start with it.
        b"CFHD" + bytes(60),
        b"\xff\x4f\xff\x51" + bytes(60),
        # Native FLAC: magic + a STREAMINFO-shaped header is enough to
        # satisfy flac_chunk_mutate's sniffer deterministically, same
        # rationale as the CFHD/JPEG2000 entries above.
        b"fLaC" + bytes(40),
        # libbase64_read.c decode mode: mode byte 0 + base64 payload.
        b"\x00" + b"QUJDREVGR0g=" * 4,
        # lz4_read.c frame path: even mode byte, then the LZ4 frame magic.
        b"\x00\x04\x22\x4d\x18\x64\x40\xa7" + bytes(40),
        # TIFF (LE header, IFD at 8 with 0 entries), Shorten and a secp256k1
        # field-prime literal: sniffers no other entry satisfies, reached
        # before only by the 2% bootstrap trickle -- i.e. by RNG luck.
        b"II*\x00\x08\x00\x00\x00" + bytes(40),
        b"ajkg" + bytes(40),
        # g711_mutate: Sun .snd header (offset 24, 32 bytes, enc 1 = µ-law) + payload.
        b".snd"
        + (24).to_bytes(4, "big")
        + (32).to_bytes(4, "big")
        + (1).to_bytes(4, "big")
        + bytes(8)
        + bytes(range(0, 256, 8)),
        # x509_field_mutate: SEQUENCE { SEQUENCE {...} } (reached only by trickle luck before).
        b"\x30\x12\x30\x10\x02\x01\x01" + bytes(13),
        # ffconcat_chunk_mutate / rasc_chunk_mutate: reached only by trickle luck before.
        b"ffconcat version 1.0\nfile 'a.mp4'\nduration 5\nfile 'b.mp4'\ninpoint 1\n",
        b"RIFF\x40\x00\x00\x00RASC\x01"
        + struct.pack("<III", 16, 0, 1)
        + bytes(16)
        + b"\x02"
        + struct.pack("<III", 8, 16, 2)
        + bytes(8),
        # inet_forms: a canonical dotted quad.
        b"GET http://10.1.2.3/ HTTP/1.0\r\n",
        # fat_field_mutate / ntfs_record_mutate / zfs_label_mutate: minimal images.
        build_fat(Kind.FAT12),
        ntfs_build.build_image(),
        zfs_build.fragment(),
        # ext2_field_mutate / ext4_field_mutate: 16 KiB images (1 KiB blocks).
        build_ext2(),
        build_ext4(),
        # tcpip_packet_mutate: IPv4/UDP datagram with valid checksums.
        tcpip_build.ipv4(tcpip_build.UDP, tcpip_build.udp_dgram(b"query")),
        # ivf_chunk_mutate: 32-byte DKIF header + one 3-byte frame.
        b"DKIF" + bytes(4) + b"VP80" + bytes(20) + (3).to_bytes(4, "little") + bytes(8) + b"abc",
        # ac3_frame_mutate: one 128-byte AC-3 frame (fscod 0, frmsizecod 0, bsid 8).
        b"\x0b\x77" + bytes(3) + b"\x40" + bytes(122),
        # dca_frame_mutate: one 128-byte DTS core frame (FSIZE 127).
        b"\x7f\xfe\x80\x01\x80\x00\x07\xf0" + bytes(120),
        # ape_frame_mutate: "MAC " + version 3990 + a descriptor covering every edited field.
        b"MAC " + (3990).to_bytes(2, "little") + bytes(40),
        # caf_chunk_mutate: caff v1 + 32-byte desc + pakt with a 2-byte table.
        b"caff\x00\x01\x00\x00"
        + b"desc"
        + (32).to_bytes(8, "big")
        + bytes(32)
        + b"pakt"
        + (26).to_bytes(8, "big")
        + bytes(24)
        + b"\x01\x02",
        # rpl_chunk_mutate: 20-line ARMovie header (no video) + two catalog rows.
        b"ARMovie\nt\nc\na\n0\n0\n0\n0\n1\n1\n1\n1\n8\n0\n1\n0\n0\n47\n0\n0\n"
        + b"100 , 10 ; 20\n130 , 11 ; 21\n",
        # wavpack_blk_mutate: one v4.10 block header, no sub-blocks. Without it
        # only the bootstrap trickle reached the op, which any new op shifts.
        b"wvpk" + (24).to_bytes(4, "little") + (0x410).to_bytes(2, "little") + bytes(22),
        # h264_ps_mutate: Annex B baseline SPS + PPS.
        b"\x00\x00\x00\x01\x67\x42\xc0\x1e\xed\x08\xf2\x00\x00\x00\x01\x68\xce\x0f\xc8",
        # h264_slice_mutate: Annex B baseline SPS + PPS + IDR slice header.
        b"\x00\x00\x00\x01\x67\x42\xc0\x1e\xed\x08\xf2\x00\x00\x00\x01\x68\xce\x0f\xc8"
        + b"\x00\x00\x00\x01\x65\x88\x84\x00\x2f\xff",
        # hevc_ps_mutate: Annex B VPS + SPS + PPS (libx265 ultrafast, 64x48).
        b"\x00\x00\x00\x01\x40\x01"
        + bytes.fromhex("0c01ffff01600000030090000003000003001e959409")
        + b"\x00\x00\x00\x01\x42\x01"
        + bytes.fromhex(
            "0101600000030090000003000003001ea0208316595952930bc05a020000030002000003003210"
        )
        + b"\x00\x00\x00\x01\x44\x01\xc0\x73\xc0\x89",
        # hevc_tile_mutate: Annex B PPS with a uniform 2x2 tile grid + a slice.
        bytes.fromhex("000000014401c071852d12000000012601af"),
        # mkv_codec_cfg_mutate: minimal matroska, one A_FLAC track with a
        # CodecPrivate of "fLaC" + STREAMINFO + a second metadata block.
        bytes.fromhex(
            "1a45dfa3a34286810142f7810142f2810442f381084282886d6174726f736b614287810442"
            "85810218538067d01654ae6bcbaec9d781018381028686415f464c414363a2b8664c6143"
            "0000002200000000000000000000000000000000000000000000000000000000000000000000"
            "8100000a00000000000000000000"
        ),
        # vobsub_idx_mutate: VobSub index (header + 2 ids + timestamps).
        b"# VobSub index file, v7 (20:34:44)\n\nid: en, index: 0\n\nid: de, index: 1\n\n"
        b"timestamp: 0:00:01:000, filepos: 000000800\n"
        b"timestamp: 0:00:04:047, filepos: 000001234\n",
        # rasc_chunk_mutate: one INIT record whose offset/seq high bytes spell
        # the RASC marker at 8:12 (the gate's offset), with a payload.
        b"\x00\x08\x00\x00\x00\x00\x00\x00\x52\x41\x53\x43\x00payload!",
        # flac_frame_mutate: one raw frame, CRC-8 and CRC-16 valid.
        bytes.fromhex("fff8c908009510101010101010109c9c"),
        # mp4_codec_cfg_mutate: moov > ... > stsd > avc1 > avcC.
        mp4(stsd(b"avc1", avcc(b"\x67\x42\xc0\x1e\xed\x08\xf2", b"\x68\xce\x0f\xc8"))),
        # aac_asc_mutate: moov > ... > stsd > mp4a > esds (AAC-LC ASC).
        mp4(stsd(b"mp4a", esds(b"\x12\x10"))),
        bytes(8) + SECP256K1_FIELD_P + bytes(24),
        # montgomery_word_mutate: a known 32-bit modulus (NTT prime) literal.
        bytes(8) + (998244353).to_bytes(4, "little") + bytes(24),
        b"12345 6789 -3 0.5 abcdef ghij",
        # inet_forms: text holding dotted quads, the only battery input that
        # opens its has_quad gate (it sat outside the sweep entirely before).
        b"ip 127.0.0.1 8.8.8.8 169.254.0.1",
        _minimal_elf64(),
        _binary_stl(),
        _webp(),
        _pgs(),
        _h264_annexb(),
        _mpegts(),
        _mpegps(),
        _ogg(),
        _flv(),
        _asf(),
        _adts(),
        _mp3(),
        _avif(),
        _sqlite(),
        _isobmff_multi(),
        _gif_multi(),
        _webp_multi(),
        _riff_multi(),
        _avi(),
        _vp8l(),
        _mp4_tkhd(),
        _zip_multi(),
        # zlib stream: covers zlib_chunk_mutate and recompress_zlib, whose
        # sniffers check the CMF/FLG header rather than a magic string.
        zlib.compress(b"the quick brown fox jumps over the lazy dog" * 3, 6),
        # json_mutate / sql_mutate / ecdsa_field_mutate sniff text or a
        # secp256k1_read.c payload lead; random bytes never satisfy them.
        b'{"k": [1, 2.5, "s\\n"], "n": null}',
        b"SELECT a, 'x' FROM t WHERE b = 1;",
        b"\x02\x00\x02" + SECP256K1_FIELD_P + bytes(32),
        # tlul_mutate: TL-UL write, wait, read instruction stream.
        b"\x03" + bytes(8) + b"\x01\x02" + bytes(4),
        _lz4_frame(),
        _png_idat(),
        # mldsa_sig_mutate: a canonical hint block and in-bound z at the tail.
        _mldsa_sig(),
        # mlkem_key_mutate: ML-KEM-512 ek, coefficients 1, rho 00..1f.
        b"\x01\x10\x00" * 256 + bytes(range(32)),
        # slhdsa_sig_mutate: SLH-DSA-128s-sized, high-entropy signature.
        bytes((i * 167 + (i >> 8) * 13) % 256 for i in range(7856)),
        # fndsa_mutate: FN-DSA-512 public key, every h coefficient 1.
        b"\x09" + int("00000000000001" * 512, 2).to_bytes(896, "big"),
        # ecdsa_sig_mutate / ec_point_mutate: DER (r=5, s=7) and secp256k1 G.
        b"\x30\x06\x02\x01\x05\x02\x01\x07",
        b"\x04" + SECP256K1.gx.to_bytes(32, "big") + SECP256K1.gy.to_bytes(32, "big"),
        # rsa_key_mutate / rsa_pad_mutate: 1024-bit public key, e=65537;
        # EMSA-PKCS1-v1_5 block with a SHA-256 DigestInfo.
        b"\x30\x81\x89\x02\x81\x81\x00\x80" + bytes(126) + b"\xb5\x02\x03\x01\x00\x01",
        b"\x00\x01"
        + b"\xff" * 8
        + b"\x00"
        + bytes.fromhex("3031300d060960864801650304020105000420")
        + bytes(32),
        # vorbis_hdr_mutate: identification packet (type 1, "vorbis", 2 ch,
        # 44.1 kHz, blocksizes 2^8/2^11, framing). Was reached only by the
        # format trickle, so any change to the RNG stream dropped it.
        b"\x01vorbis"
        + bytes(4)
        + b"\x02"
        + (44100).to_bytes(4, "little")
        + bytes(12)
        + b"\xb8\x01",
        # MagicYUV (BMH5 at offset 8): reached before only by the 2% trickle.
        bytes(8) + b"BMH5" + bytes(40),
        # reverse_hash / hash_len_ext: <= 55-byte message + its SHA-256 digest.
        _SHA_MSG + hashlib.sha256(_SHA_MSG).digest(),
        # oid_sibling_mutate / pem_armor_mutate: commonName OID; armored NULLs.
        b"\x06\x03\x55\x04\x03",
        b"-----BEGIN CMS-----\nMAQFAAUA\n-----END CMS-----\n",
        # der_stream_mutate: two SEQUENCEs back to back.
        b"\x30\x03\x02\x01\x01\x30\x03\x02\x01\x02",
        # ossl_conf_mutate: one X.509v3 extension line.
        b"[ext]\nkeyUsage = keyCertSign\n",
        # tls_record_mutate: ClientHello, one suite, extended_master_secret.
        b"\x16\x03\x01\x00\x33\x01\x00\x00\x2f\x03\x03"
        + bytes(33)
        + b"\x00\x02\x13\x01\x01\x00\x00\x04\x00\x17\x00\x00",
        # ossl_surface_mutate: TLS loopback, all defaults.
        b"\x80" + bytes(7),
    ]
    return inputs


def _make_fuzzer() -> Fuzzer:
    tmp = tempfile.mkdtemp(prefix="noop_sweep_")
    os.makedirs(f"{tmp}/corpus", exist_ok=True)
    # /bin/true stands in for a target; the isfile/access patches let the
    # constructor accept it, and _setup_forkserver is neutralised so no
    # compiled fuzz_loader is required (this is a pure mutation unit test).
    with (
        patch.object(Fuzzer, "_setup_forkserver", lambda self: None),
        patch("os.access", return_value=True),
    ):
        f = Fuzzer(
            target="/bin/true",
            corpus_dir=f"{tmp}/corpus",
            crashes_dir=f"{tmp}/crashes",
            max_len=16384,  # fits the 16 KiB ext images: truncation must not read as a change
            timeout=1,
            mutations_per_input=2,
        )
    # Dictionary/grammar/cmplog operators need per-seed scheduling state the
    # mutate loop builds; leave it empty so they report unavailable and are
    # skipped rather than flagged as false no-ops.
    f.dictionary = []
    # Cross-seed operators (splice/crossover) need >1 distinct corpus entry.
    f.corpus = [
        bytearray(s)
        for s in (
            b"the quick brown fox jumped 12345",
            b"a second, distinct corpus seed \xff\xfe\x01",
            b"\x89PNG\r\n\x1a\nIHDR....",
            b"third seed payload zzzzzzzz",
        )
    ]
    return f


def _sweep(f: Fuzzer) -> tuple[set[str], set[str]]:
    """Return (available_somewhere, changed_somewhere) operator-name sets.

    Operators that *declined* on every input they were offered -- selected,
    but with nothing to work on -- are recorded on ``_sweep.last_declined``
    and are not no-ops: they changed nothing because there was nothing to
    change, which is a corpus gap and not a broken operator. Before
    `_op_declined` existed they fell through to havoc, so the buffer moved
    and they were indistinguishable from operators that had done real work.

    Exceptions raised by operators are collected on ``_sweep.last_raised``
    rather than discarded, so a "no-op" that is really a crash can be told
    apart from one that is really silence.

    Each operator is exercised on its own with the fuzzer RNG reseeded per
    repetition, so the result is deterministic and independent of operator
    ordering or of any other operator's RNG use.
    """
    table = REGISTRY.dispatch(f._operators)
    battery = _battery()
    names = sorted({n for inp in battery for n in REGISTRY.available(f, inp)})
    available: set[str] = set(names)
    changed: set[str] = set()
    raised: dict[str, list[BaseException]] = {}
    offered: dict[str, int] = {}
    f._op_declines.clear()
    for name in names:
        done = False
        for rep in range(_REPS):
            f._rng.reseed(_BASE_SEED + rep)
            for inp in battery:
                if name not in set(REGISTRY.available(f, inp)):
                    continue
                offered[name] = offered.get(name, 0) + 1
                buf = bytearray(inp)
                idx = len(buf) // 2
                try:
                    ret = table[name](buf, idx, bytes(inp))
                except Exception as exc:
                    # An operator raising is a separate concern from a no-op,
                    # so it is still skipped here -- but it is recorded, and
                    # test_no_operator_raises_on_every_input below turns
                    # "raises on everything" into its own failure.
                    #
                    # Swallowing silently is what hid the bytearray
                    # TypeError in extract_corpus_literals and _build_verse:
                    # both operators raised on every single input and were
                    # reported as pure no-ops, which sent two rounds of
                    # investigation looking for a missing state gate that
                    # did not exist.
                    raised.setdefault(name, []).append(exc)
                    continue
                out = ret if isinstance(ret, bytes | bytearray) else buf
                if bytes(out) != inp:
                    changed.add(name)
                    done = True
                    break
            if done:
                break
    _sweep.last_raised = raised  # type: ignore[attr-defined]
    _sweep.last_declined = {  # type: ignore[attr-defined]
        name for name, n in offered.items() if n > 0 and f._op_declines.get(name, 0) >= n
    }
    return available, changed


class TestNoMutationIsAPureNoOp:
    # Structural mutators need a well-formed file body, not just a magic
    # prefix, before they will do anything -- `available` is decided by cheap
    # sniffing that a bare 4-byte magic satisfies. `_battery()` therefore
    # synthesizes real bodies (see `_minimal_elf64`) so these operators are
    # covered like everything else.
    #
    # This set is now empty and should stay that way: an operator landing here
    # is excluded from the only check that proves it does anything at all.
    # Adding a valid sample to the battery is always the better fix.
    _NEEDS_VALID_FILE_BODY: set[str] = set()

    def test_every_available_operator_changes_some_input(self):
        f = _make_fuzzer()
        available, changed = _sweep(f)

        # Guard the guard: if the registry/dispatch wiring breaks, `available`
        # collapses and the no-op check becomes vacuously true. Require a broad
        # operator set to actually have been exercised.
        assert len(available) > 80, f"only {len(available)} operators exercised"

        noops = (available - changed) - self._NEEDS_VALID_FILE_BODY
        noops -= _sweep.last_declined  # inapplicable here, not no-ops
        assert not noops, (
            "operator(s) are available but never changed any input "
            f"(pure no-ops): {', '.join(sorted(noops))}"
        )

    def test_sweep_detects_a_planted_no_op(self):
        """Meta-test: the sweep must fail on an actual no-op, or it protects
        nothing. Plant a no-op ``byte_shuffle`` and confirm it is flagged."""
        original = _mutations.byte_shuffle
        _mutations.byte_shuffle = lambda data, rng=None: bytes(data)
        try:
            f = _make_fuzzer()
            available, changed = _sweep(f)
            assert "byte_shuffle" in available
            assert "byte_shuffle" in (available - changed), (
                "a planted no-op byte_shuffle went undetected — the sweep "
                "does not actually protect against no-op operators"
            )
        finally:
            _mutations.byte_shuffle = original


class TestStateGatedOperatorsAreNotNoOps:
    """The same no-op sweep, over the operators that need runtime state.

    ``TestNoMutationIsAPureNoOp`` deliberately leaves that state unbuilt so
    the gated operators report unavailable and are skipped. That kept the
    sweep clean at the cost of never checking 25 of 124 operators -- and
    ``crc_learn`` was a pure no-op in that gap. Here the state is built.

    Every registered operator must now be both reachable and non-inert.
    ``colorization`` used to be the one exception, gated on
    ``operator_registry._never``; it is gated on cmplog pairs instead, so the
    exception list is empty and the reachability test covers all 124.
    """

    #: Never returned by ``REGISTRY.available``. Empty now that colorization
    #: is gated on cmplog pairs rather than on ``_never``; kept as the seam
    #: for any future operator that is dispatchable but not selectable.
    _NEVER_SELECTABLE: set[str] = set()

    def _build_gated_state(self, f: Fuzzer) -> set[str]:
        """Populate the runtime state the gated predicates ask for.

        Returns the names of operators intentionally left unreachable in
        this environment (currently only the z3-dependent ones when the
        optional ``smt`` extra is absent).
        """
        unreachable: set[str] = set()

        # --- dictionary band (8 operators) -------------------------------
        # The gate only checks that a dictionary exists, but six of the
        # eight also consume a per-seed index scratch the mutate loop
        # refills. Dispatching directly bypasses that refill, so without it
        # they decline every call and measure as no-ops that are really
        # harness artifacts.
        f.dictionary = [b"IHDR", b"IDAT", b"<script>", b"%n", b"\xff\xff", b"AAAA"]
        f._dict_scratch = f._rng.randint_list(0, len(f.dictionary) - 1, 4096)
        f._dict_scratch_idx = 0

        # --- flag-gated band ----------------------------------------------
        f.enable_regex_bomb = True
        f.enable_x86_mutator = True
        f.enable_arm_mutator = True
        # Opt-in operators, gated on nothing but their own flag. They were
        # outside the sweep purely because the flags default off, which is
        # exactly the "never offered, never checked" hole this class guards.
        f.op_span_reverse = True
        f.op_span_relocate = True
        f.op_append = True
        f.op_line_code = True
        f.op_crc_forge = True
        # poly1305_fix: offered only when a one-time key is supplied.
        f.poly1305_key = bytes(range(32))
        f.poly1305_tag_at = -16
        # rs_fix: offered only when a parity length is supplied.
        f.rs_nsym = 8
        f.rs_block = 255
        f.rs_fcr = 0
        f.rs_poly = 0x11D
        # ldpc_fix / turbo_fix: offered only with a code (--ldpc-alist / --turbo-k).
        f.ldpc_code = parse_alist(alist_text(HAMMING_N, HAMMING_ROWS))
        f.turbo_k = 40
        f.turbo_qpp = (3, 10)
        # hash_len_ext: offered only when a hash is named.
        f.hlx_algo = "sha256"
        f.hlx_key_len = 16
        f.hlx_digest_at = None
        # reverse_hash: offered only when a target word is set (--rhx-target-word).
        f.rhx_round = 0
        f.rhx_target_word = 0xDEADBEEF
        f.rhx_digest_at = None
        # sha1_collide: offered only when a prefix width is set.
        f.sha1_collide_bits = 4
        # bit_cross / arith_mid / geo_mid / power_mid / lineage_step: gated on parent_key, which seed_meta records only
        # under --lineage.
        f._use_lineage = True
        # wfc_reorder_learned (core/wfc_chunks.py): same flag the existing
        # PNG/JPEG/BMP WFC reorder ops gate on.
        f._wfc_enabled = True

        # --- FormatFuzzer band (4 operators) -------------------------------
        # ff_* shell out to `<format>-fuzzer` binaries built from the
        # upstream FormatFuzzer repo. The flag is only half the gate:
        # `is_available` also needs the executable to have resolved, and
        # `_bin_available` records that per registered instance. Turning the
        # flag on and then excluding whatever found no binary keeps the two
        # halves honest -- if the binaries ARE installed, these stop being
        # excluded and get swept like everything else.
        from fuzzer_tool.core.mutations.formatfuzzer import FormatFuzzerMutator

        f.formatfuzzer = True
        for mut in REGISTRY.mutators():
            if isinstance(mut, FormatFuzzerMutator) and not getattr(mut, "_bin_available", False):
                unreachable.add(mut.name)

        # --- cmplog band (6 operators + path_negate) -----------------------
        from fuzzer_tool.core.cmplog import CmplogCollector

        pool = CmplogCollector()
        pool.pairs = [
            (b"IHDR", b"IDAT"),
            (b"\x89PNG", b"\x89png"),
            (b"ftyp", b"isom"),
            (b"RIFF", b"WEBP"),
        ]
        # Real shape is dict[(a, b)] -> (result, width); a list of tuples
        # makes branch_records() raise on every call, which measures this
        # fixture rather than the operator.
        pool._pair_cmp = {
            (b"IHDR", b"IDAT"): (-1, 4),
            (b"ftyp", b"isom"): (1, 4),
        }
        pool._pair_pc = {(b"IHDR", b"IDAT"): 0x401000, (b"ftyp", b"isom"): 0x401020}
        f._cmplog = pool

        self._gate_redqueen(f)
        self._gate_taint_boost(f)

        # --- grammar band --------------------------------------------------
        from fuzzer_tool.core.grammar import Grammar

        grammar = Grammar()
        grammar.parse(
            "start  = header body footer\n"
            'header = "GET " path " HTTP/1.1\\r\\n"\n'
            'path   = "/" | "/index.html" | "/a/b/c"\n'
            'body   = "Host: example.com\\r\\n" | "X-Test: 1\\r\\n"\n'
            'footer = "\\r\\n"\n'
        )
        f.grammar = grammar

        # --- CEM -----------------------------------------------------------
        from fuzzer_tool.core.schedulers.op_monte_carlo import MonteCarloScheduler

        mc = MonteCarloScheduler()
        for i, seed in enumerate([bytes(c) for c in f.corpus] + _battery()[:12]):
            mc.add_elite(seed, score=100 - i)
        mc.maybe_refit()
        f.mc = mc
        f.mc_cem = True
        f.markov_trained = True

        self._gate_invariants(f)

        # --- checksum learner (crc_learn) ------------------------------------
        # An XOR-bitmask model with no GF(2) and no integer model is the exact
        # state that made crc_learn a pure no-op: ensure_model() is true, so
        # the operator is offered on every selection, while the handler had no
        # branch for this family and returned the buffer untouched.
        #
        # The model is installed directly rather than recovered: recovery goes
        # through the z3 XOR-map solver, and this must run without the
        # optional smt extra. Installing it directly is a real reachable
        # state, and the same one ChecksumLearner.load() restores.
        from fuzzer_tool.core.analyzers.analyzer_checksum_learner import ChecksumLearner
        from fuzzer_tool.core.xor_map_solver import XorBitmaskModel

        learner = ChecksumLearner(f)
        learner._set_xor_model(
            XorBitmaskModel(
                masks=(
                    (1, 2),
                    (6, 7),
                    (3, 5, 7),
                    (1, 3),
                    (3, 6),
                    (0, 2, 3, 5),
                    (0, 2, 3, 4),
                    (0, 7),
                ),
                out_bits=8,
            )
        )
        assert learner.ensure_poly() is None
        assert learner.ensure_int_model() is None
        assert learner.ensure_model(), "fixture failed to reach the XOR-only model state"
        f.checksum_learner = learner

        self._gate_path_negate(f, unreachable)

        self._gate_prng(f)
        self._gate_saliency(f)
        self._gate_interaction(f)
        self._gate_field_hmm(f)

        self._gate_weizz(f)
        self._gate_lineage(f)

        # --- afl_det / fsm_regen: gated on --op-afl-det and --fsm -----------
        f.op_afl_det = True
        f.fsm = parse_fsm("start A\nfinal D\nA -> B : 'a' | 'b'\nB -> B : 'a'\nB -> D : 'c'\n")

        self._gate_grimoire(f)
        self._gate_ltl(f)
        self._gate_fox_newton(f)
        self._gate_pca_jitter(f)

        return unreachable

    @staticmethod
    def _gate_pca_jitter(f: Fuzzer) -> None:
        """Fitted content model + a format table with one wide data span.

        ``pca_jitter`` rides on the --content-novelty-seed model and only
        rewrites offsets the table marks ``data``.
        """
        from fuzzer_tool.core.content_density import ContentDensity
        from fuzzer_tool.core.mutations.pca_jitter import FieldSpan

        model = ContentDensity()
        assert model.fit([bytes(inp) for inp in _battery()], f._rng)
        f._content_novelty = SimpleNamespace(model=model)
        f._format_learner = SimpleNamespace(hypotheses=[FieldSpan(0, 1 << 20, "data")])

    @staticmethod
    def _gate_grimoire(f: Fuzzer) -> None:
        """Book with every battery input generalized around two shared tokens."""
        # --- grimoire band (3 operators) -------------------------------------
        # extend wants any seed, string wants >= 2 pooled tokens present in the
        # input, recurse wants the parent itself generalized with a GAP.
        from fuzzer_tool.core.grimoire import GAP, GrimoireBook

        book = GrimoireBook(f.max_len)
        for inp in _battery():
            book.add(inp, (GAP, b"IHDR", GAP, b"JFIF", GAP))
        f._grimoire = SimpleNamespace(book=book)

    @staticmethod
    def _gate_ltl(f: Fuzzer) -> None:
        """LTL channel whose frontier already holds a prefix (ltl_prefix gate)."""
        # --- ltl_prefix -----------------------------------------------------
        # Records are fed through observe(), the path production uses after
        # reading the event file, so the event file itself is never touched.
        from fuzzer_tool.core.ltl import LtlChannel, Record, parse_hoa
        from tests.test_ltl import CHAIN

        ch = LtlChannel(parse_hoa(CHAIN), os.devnull)
        ch.observe([Record(1, 4, 0)], b"abcdefgh")
        f.ltl = ch

    @staticmethod
    def _gate_fox_newton(f: Fuzzer) -> None:
        """Secant log with two fitted runs of one compare site (fox_newton gate)."""
        from tests.test_fox_newton import _log_runs

        f._secant_log = _log_runs([10, 20])

    @staticmethod
    def _gate_redqueen(f: Fuzzer) -> None:
        """Seed redqueen matches pointing at real operand_a occurrences."""
        # --- redqueen ------------------------------------------------------
        # Entries are (offset, operand_a, operand_b), and the offset must
        # point at a real occurrence of operand_a or the operator's own
        # guard declines.
        f.seed_meta = {}
        for inp in _battery():
            matches = [
                (inp.find(a), a, b)
                for a, b in ((b"IHDR", b"IDAT"), (b"RIFF", b"RIFX"), (b"\x7fELF", b"\x7felf"))
                if inp.find(a) != -1
            ]
            f.seed_meta[inp] = {"redqueen_matches": matches, "redqueen_offsets": [0, 4]}

    @staticmethod
    def _gate_taint_boost(f: Fuzzer) -> None:
        """Cache whole-input colorization taints so taint_boost has bytes to redraw."""
        from fuzzer_tool.core.colorization import TaintRegion

        for inp in _battery():
            if inp:
                f._colorize_taint_cache[hash(inp)] = [TaintRegion(0, len(inp) - 1)]

    @staticmethod
    def _gate_invariants(f: Fuzzer) -> None:
        """Corpus with a shared long header so invariant_break has bits to break."""
        # --- invariant_break -----------------------------------------------
        # corpus_invariants() needs >= 16 samples before it will call an
        # offset invariant, but size alone is not enough: the mask is
        # ``&= ~(first ^ current)`` across entries, so a corpus with no shared
        # structure yields an all-zero mask and the operator has nothing to
        # break. `_battery()` is deliberately diverse and produces exactly
        # that (33 samples, zero invariant bytes), which reads as a no-op but
        # is a property of the corpus. A real fuzzing corpus concentrates on
        # one format, so add entries that share a header.
        #
        # Those entries are also the *longest* in the corpus, deliberately.
        # invariant_mask spans the largest prefix at least 16 entries reach,
        # and only those entries contribute -- so making the shared-header
        # block longer than every battery sample means it alone defines the
        # mask. Sizing them at 64 bytes instead left the qualifying set full
        # of random battery entries, with the mask surviving on a single
        # lucky bit that any newly added battery sample could extinguish.
        shared_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        tail = max(len(inp) for inp in _battery()) + 64 - len(shared_header)
        f.corpus = [bytearray(inp) for inp in _battery()]
        f.corpus += [
            bytearray(shared_header + bytes((i * 37 + j) & 0xFF for j in range(tail)))
            for i in range(20)
        ]
        from fuzzer_tool.core.randomness import corpus_invariants

        assert any(corpus_invariants([bytes(c) for c in f.corpus]).mask), (
            "fixture corpus has no invariant bits, so invariant_break would "
            "measure as a no-op for a reason that is not about the operator"
        )

    @staticmethod
    def _gate_path_negate(f: Fuzzer, unreachable: set[str]) -> None:
        """Enable the z3 path solver, or mark path_negate unreachable."""
        # --- path_negate ----------------------------------------------------
        # Needs recorded outcomes *and* an enabled solver. Without z3 the
        # fuzzer leaves _path_solver as None and the operator is genuinely
        # unreachable, so report it rather than flagging a false no-op.
        f._path_solver = None
        try:
            from fuzzer_tool.core.path_constraints import PathConstraintSolver, _z3

            if _z3() is not None:
                f._path_solver = PathConstraintSolver()
        except Exception:  # pragma: no cover - environment-dependent
            pass
        if f._path_solver is None:
            unreachable.add("path_negate")

    @staticmethod
    def _gate_prng(f: Fuzzer) -> None:
        """Install a PRNG learner with a recovered taus88 state."""
        # --- prng_predict ----------------------------------------------------
        # Gated on a recovered, verified taus88 state. Built by feeding the
        # learner a real stream through the same path production uses -- an
        # in-process runner plus ordered cmplog records -- rather than by
        # assigning _state directly: the operator reads next_value_bytes(),
        # which is only meaningful when the frontier was derived too, and a
        # hand-set state would leave that untested.
        from fuzzer_tool.core.analyzers.analyzer_prng_state_learner import PRNGStateLearner
        from fuzzer_tool.core.prng_state_recovery import taus88_output, taus88_step

        class _Base:
            def __init__(self, op_a, op_b, pc):
                self.op_a = op_a
                self.op_b = op_b
                self.pc = pc

        class _Cond:
            def __init__(self, op_a, op_b, pc):
                self.base = _Base(op_a, op_b, pc)

        state = (0x12345678, 0x9ABCDEF0, 0xFEDCBA98)
        words = []
        for _ in range(6):
            state = taus88_step(state)
            words.append(taus88_output(state))

        prng_learner = PRNGStateLearner(f)
        prng_learner.f = SimpleNamespace(
            _inprocess_runner=object(),
            _cmplog=SimpleNamespace(
                last_conds=[
                    _Cond(w.to_bytes(4, "little"), b"\x00\x00\x00\x00", 0x4000) for w in words
                ]
            ),
        )
        assert prng_learner.observe_execution(b"\x00\x00\x00\x00seed"), (
            "fixture failed to recover a taus88 state"
        )
        f.prng_state_learner = prng_learner

    @staticmethod
    def _gate_saliency(f: Fuzzer) -> None:
        """Install a fitted PositionSaliencyScheduler (the saliency_ladder gate)."""
        # --- saliency_ladder -------------------------------------------------
        # Gated on a FITTED net. A real scheduler fitted on a synthetic corpus with a
        # planted byte -> edge dependency, the same shape the fuzzer feeds it.
        import numpy as np

        from fuzzer_tool.core.rand_pool import RandPool
        from fuzzer_tool.core.schedulers.pos_saliency import PositionSaliencyScheduler

        r = np.random.default_rng(0)
        seeds = [bytes(r.integers(0, 256, 64, dtype=np.uint8)) for _ in range(32)]
        samples = [(s, {1, 2 + (s[3] > 128), 4 + (s[9] < 60)}) for s in seeds]
        sal = PositionSaliencyScheduler(RandPool(seed=7), lambda: samples)
        assert sal.refit(), "fixture failed to fit the saliency net"
        f._pos_saliency = sal

    @staticmethod
    def _gate_interaction(f: Fuzzer) -> None:
        """Analyze every battery input with an AND gate on bytes 0 and 1 (coupled_pair gate)."""
        # --- coupled_pair ----------------------------------------------------
        # A real tracker fed a fake target whose edge 9 needs both bytes changed.
        from fuzzer_tool.core.analyzers.analyzer_interaction import ByteInteractionTracker
        from fuzzer_tool.core.rand_pool import RandPool

        tracker = ByteInteractionTracker(max_seeds=1 << 16, rng=RandPool(seed=11))
        for inp in [bytes(c) for c in f.corpus] + _battery():
            if len(inp) < 2:
                continue

            def run(cand, inp=inp):
                return {1} | ({9} if cand[0] != inp[0] and cand[1] != inp[1] else set())

            tracker.analyze_seed(inp, {1}, run, [0.5, 0.5])
            assert tracker.has_data(inp), "fixture failed to find the coupled pair"
        f._byte_interaction = tracker

    @staticmethod
    def _gate_field_hmm(f: Fuzzer) -> None:
        """Fit a real --field-hmm model on the corpus + battery (hmm_segment gate)."""
        from fuzzer_tool.core.analyzers.analyzer_field_hmm import FieldHmmAnalyzer
        from fuzzer_tool.core.rand_pool import RandPool

        seeds = [bytes(c) for c in f.corpus] + _battery()
        hmm = FieldHmmAnalyzer(n_states=8, rng=RandPool(seed=13))
        hmm.fit_corpus(seeds, {})
        assert any(hmm.has_spans(s) for s in seeds), "fixture found no multi-span seed"
        f._field_hmm = hmm

    @staticmethod
    def _gate_lineage(f: Fuzzer) -> None:
        """Pair the corpus: each odd seed's parent_key is the even seed before it.

        lineage_step resolves parent_key to bytes through the corpus, so the
        parent has to be a corpus member.  Pairs only, not one long chain: a
        chain makes every seed an ancestor of the next and leaves bit_cross and
        the *_mid operators no unrelated donor.  Meta is merged, not replaced.
        """
        from fuzzer_tool.services.corpus_manager import seed_key

        seeds = [bytes(c) for c in f.corpus]
        for prev, cur in zip(seeds[::2], seeds[1::2], strict=False):
            f.seed_meta[cur] = {**f.seed_meta.get(cur, {}), "parent_key": seed_key(prev)}

    @staticmethod
    def _gate_weizz(f: Fuzzer) -> None:
        """Attach hand-built weizz StructureMaps to battery seeds."""
        # Placed last on purpose: several bands above assign
        # `f.seed_meta[inp] = {...}` wholesale, so tags written earlier
        # were being replaced by the redqueen band and the gate saw an
        # entry with no `weizz_tags_rle` in it.
        # --- weizz band (7 operators) -------------------------------------
        # `_weizz_tags_available` wants --weizz-tags on AND a StructureMap on
        # the seed's metadata that is not marked dirty. Tags are normally
        # produced by a cmplog-backed colorization pass, which the sweep has
        # no target to run; a hand-built map is the same shape the operators
        # consume (they read it back through `load_tags_from_meta`).
        from fuzzer_tool.core.weizz_tags import (
            ByteTag,
            StructureMap,
            TagFlags,
            attach_tags_to_meta,
        )

        f.weizz_tags = True
        for inp in _battery():
            if len(inp) < 8:
                continue
            # A 4-byte IS_LEN field, then two more, so chunk_swap/dup/delete
            # have distinct regions to move and field_mutate has a boundary
            # to respect. The flag is what makes weizz_tag_repair reachable:
            # it rewrites IS_LEN / IS_CHECKSUM fields and returns None when
            # no flagged field exists, so an unflagged map made it look like
            # a pure no-op rather than an unexercised one.
            rest = len(inp) - 4
            tags = (
                [ByteTag(cmp_id=1, parent=0, flags=TagFlags.IS_LEN)] * 4
                + [ByteTag(cmp_id=2, parent=0)] * (rest // 2)
                + [ByteTag(cmp_id=3, parent=0)] * (rest - rest // 2)
            )
            smap = StructureMap(tags=tags, ntypes=3, input_len=len(inp), from_cmplog=True)
            f.seed_meta[inp] = attach_tags_to_meta(f.seed_meta.get(inp, {}), smap)

    def _make_gated_fuzzer(self) -> tuple[Fuzzer, set[str]]:
        f = _make_fuzzer()
        return f, self._build_gated_state(f)

    def teardown_method(self):
        # _set_xor_model also publishes to a module-global active model; leave
        # it as found so later tests are not reading this fixture's model.
        from fuzzer_tool.core.xor_map_solver import clear_active_xor_model

        clear_active_xor_model()

    def test_no_operator_raises_on_every_single_input(self):
        """An operator that throws on every input is broken, not silent.

        This is the test that should have caught the bytearray TypeError in
        `extract_corpus_literals` and `_build_verse`. Both raised on every
        input in the battery; the no-op sweep swallowed the exception and
        reported them as operators that never changed anything, which is a
        true statement about a completely wrong cause.

        Raising on *some* inputs is fine and expected -- plenty of operators
        assume structure a random battery entry will not have. Raising on
        *all* of them means the operator cannot work at all.
        """
        f, unreachable = self._make_gated_fuzzer()
        available, changed = _sweep(f)
        raised = getattr(_sweep, "last_raised", {})

        always_raised = {
            name: excs
            for name, excs in raised.items()
            if name in available and name not in changed and name not in unreachable
        }
        assert not always_raised, (
            "operator(s) raised on every input they were offered: "
            + "; ".join(
                f"{n} -> {type(e[0]).__name__}: {e[0]}" for n, e in sorted(always_raised.items())
            )
        )

    def test_state_gated_operators_change_some_input(self):
        f, unreachable = self._make_gated_fuzzer()
        available, changed = _sweep(f)

        # Building the state must actually widen the sweep, or this whole
        # class is a slower copy of the one above. The floor was 115 when
        # fourteen operators sat outside the sweep entirely; reaching them
        # took it to 199, so the floor moves with it -- left at 115 it would
        # not notice a band going dark again.
        assert len(available) >= 195, f"only {len(available)} operators exercised"

        noops = available - changed - unreachable - _sweep.last_declined
        assert not noops, (
            "state-gated operator(s) are available but never changed any "
            f"input (pure no-ops): {', '.join(sorted(noops))}"
        )

    def test_every_selectable_operator_is_reachable(self):
        """No operator may sit outside the sweep without saying why.

        This is the guard against the failure that hid ``crc_learn``: an
        operator that is never offered is never checked, and a growing set
        of them makes the no-op sweep quietly narrower over time. A new
        state-gated operator fails here until ``_build_gated_state`` learns
        to reach it.
        """
        f, unreachable = self._make_gated_fuzzer()
        available, _ = _sweep(f)

        missing = set(REGISTRY.names()) - available - self._NEVER_SELECTABLE - unreachable
        assert not missing, (
            "operator(s) registered but never offered by the sweep, so never "
            f"checked for being a no-op: {', '.join(sorted(missing))}"
        )

    def test_crc_learn_is_not_a_no_op_under_an_xor_only_model(self):
        """Direct regression for the bug this class was added to catch.

        ``ensure_model()`` is true for the XOR-bitmask family, so the gate
        offers ``crc_learn`` on every selection; before the fix the handler
        fell through both its branches and returned the buffer untouched.
        """
        f, _ = self._make_gated_fuzzer()
        table = REGISTRY.dispatch(f._operators)
        battery = _battery()

        offered = changed = 0
        for rep in range(_REPS):
            f._rng.reseed(_BASE_SEED + rep)
            for inp in battery:
                if "crc_learn" not in set(REGISTRY.available(f, inp)):
                    continue
                offered += 1
                buf = bytearray(inp)
                ret = table["crc_learn"](buf, len(buf) // 2, bytes(inp))
                out = ret if isinstance(ret, bytes | bytearray) else buf
                if bytes(out) != inp:
                    changed += 1

        assert offered, "crc_learn was never offered — the XOR-only fixture is wrong"
        assert changed, (
            f"crc_learn offered on {offered} inputs and changed none: it is a "
            "pure no-op whenever the recovered model is XOR-bitmask"
        )
