"""Structure-aware EXIF mutations inside JPEG, PNG, WebP or a bare ``Exif`` blob.

EXIF is a TIFF block embedded in another file. Every edit targets an IFD field
and keeps the block length, so the outer container stays well formed (PNG's
chunk CRC is recomputed). A JPEG without EXIF gets a small block inserted.

    container ──> locate() ──> TIFF block ──> _walk() IFDs ──> one field edit
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from fuzzer_tool.core.rand_pool import RandPool

_HEADER = b"Exif\x00\x00"
_PNG = b"\x89PNG\r\n\x1a\n"
# ExifIFD, GPS, Interop: tags whose value is the offset of another IFD.
_SUB_IFD = (0x8769, 0x8825, 0xA005)
# Sub-IFD pointers plus thumbnail offset/length, StripOffsets and MakerNote.
_HOT_TAGS = (*_SUB_IFD, 0x0201, 0x0202, 0x0111, 0x927C)
_MAX_IFDS = 16
_MAX_ENTRIES = 512


@dataclass
class ExifBlock:
    """Where the TIFF block sits; *crc* is the PNG eXIf CRC offset, if any."""

    start: int
    end: int
    end_char: str  # struct byte-order prefix
    crc: int | None = None


def _block(data: bytes, start: int, end: int, crc: int | None = None) -> ExifBlock | None:
    if data[start : start + 6] == _HEADER:
        start += 6
    end = min(end, len(data))
    mark = data[start : start + 4]
    if end - start < 8 or mark not in (b"II*\x00", b"MM\x00*"):
        return None
    return ExifBlock(start, end, "<" if mark[:2] == b"II" else ">", crc)


def _in_jpeg(data: bytes) -> ExifBlock | None:
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] != 0xDA:
        size = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if data[pos + 1] == 0xE1 and data[pos + 4 : pos + 10] == _HEADER:
            return _block(data, pos + 4, pos + 2 + size)
        pos += 2 + max(size, 2)
    return None


def _in_png(data: bytes) -> ExifBlock | None:
    pos = 8
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        if data[pos + 4 : pos + 8] == b"eXIf":
            crc = pos + 8 + size
            return _block(data, pos + 8, crc, crc if crc + 4 <= len(data) else None)
        pos += 12 + size
    return None


def _in_webp(data: bytes) -> ExifBlock | None:
    pos = 12
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        if data[pos : pos + 4] == b"EXIF":
            return _block(data, pos + 8, pos + 8 + size)
        pos += 8 + size + (size & 1)
    return None


def locate(data: bytes) -> ExifBlock | None:
    """The embedded EXIF TIFF block, or None."""
    if data[:2] == b"\xff\xd8":
        return _in_jpeg(data)
    if data[:8] == _PNG:
        return _in_png(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _in_webp(data)
    if data[:6] == _HEADER:
        return _block(data, 0, len(data))
    return None


def sniff_exif(data: bytes) -> bool:
    """True when there is a block to edit, or a JPEG that can take one."""
    return data[:2] == b"\xff\xd8" or locate(data) is not None


def _walk(data: bytes, blk: ExifBlock) -> tuple[list[int], list[int]]:
    """Absolute positions of (IFDs, entries). Bounded, so offset loops end."""
    size = blk.end - blk.start
    pending = [struct.unpack_from(blk.end_char + "I", data, blk.start + 4)[0]]
    seen: set[int] = set()
    ifds: list[int] = []
    entries: list[int] = []

    while pending and len(ifds) < _MAX_IFDS:
        off = pending.pop()
        if off in seen or not 8 <= off <= size - 2:
            continue
        seen.add(off)
        pos = blk.start + off
        ifds.append(pos)

        count = struct.unpack_from(blk.end_char + "H", data, pos)[0]
        count = min(count, (blk.end - pos - 2) // 12, _MAX_ENTRIES - len(entries))
        for entry in range(pos + 2, pos + 2 + 12 * count, 12):
            entries.append(entry)
            tag = struct.unpack_from(blk.end_char + "H", data, entry)[0]
            if tag in _SUB_IFD:
                pending.append(struct.unpack_from(blk.end_char + "I", data, entry + 8)[0])

        link = pos + 2 + 12 * count
        if link + 4 <= blk.end:
            pending.append(struct.unpack_from(blk.end_char + "I", data, link)[0])

    return ifds, entries


def minimal_exif() -> bytes:
    """``Exif`` header + little-endian IFD0 (Make, ExifIFD) + one sub-IFD."""
    ifd0 = struct.pack("<H", 2)
    ifd0 += struct.pack("<HHI4s", 0x010F, 2, 4, b"abc\x00")
    ifd0 += struct.pack("<HHII", 0x8769, 4, 1, 38)
    ifd0 += struct.pack("<I", 0)
    sub = struct.pack("<HHHII", 1, 0x9000, 7, 4, 0x30333230) + struct.pack("<I", 0)
    return _HEADER + b"II*\x00" + struct.pack("<I", 8) + ifd0 + sub


# Field edit: (raw, blk, ifds, entries, rng), in place.
_Op = Callable[[bytearray, "ExifBlock", list[int], list[int], RandPool], None]


class ExifMutator:
    """One IFD field edit per call."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = RandPool(seed=seed)
        self.ops = (
            self._entry_type,
            self._entry_count,
            self._value_offset,
            self._entry_tag,
            self._ifd_count,
            self._ifd_loop,
        )

    def mutate(self, data: bytes, max_len: int = 65536, rng: RandPool | None = None) -> bytes:
        rng = rng or self._rng
        blk = locate(data)
        if blk is None:
            return self._insert(data, max_len)

        ifds, entries = _walk(data, blk)
        if not ifds:
            return self._apply(data, blk, self._first_ifd, ifds, entries, rng)
        return self._apply(data, blk, cast(_Op, rng.choice(self.ops)), ifds, entries, rng)

    def _apply(
        self,
        data: bytes,
        blk: ExifBlock,
        op: _Op,
        ifds: list[int],
        entries: list[int],
        rng: RandPool,
    ) -> bytes:
        raw = bytearray(data)
        op(raw, blk, ifds, entries, rng)
        if blk.crc is not None:
            crc = zlib.crc32(raw[blk.crc - self._png_len(data, blk) - 4 : blk.crc])
            struct.pack_into(">I", raw, blk.crc, crc)
        return bytes(raw)

    @staticmethod
    def _png_len(data: bytes, blk: ExifBlock) -> int:
        """Declared eXIf payload length (the block may start after ``Exif``)."""
        head = blk.start - 6 if data[blk.start - 6 : blk.start] == _HEADER else blk.start
        return int.from_bytes(data[head - 8 : head - 4], "big")

    def _insert(self, data: bytes, max_len: int) -> bytes:
        """Give a JPEG an APP1 EXIF segment; anything else is left alone."""
        body = minimal_exif()
        segment = b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
        if data[:2] != b"\xff\xd8" or len(data) + len(segment) > max_len:
            return data
        return data[:2] + segment + data[2:]

    # ── field edits: every write stays inside the block ──

    def _first_ifd(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        struct.pack_into(blk.end_char + "I", raw, blk.start + 4, 8)

    def _entry_type(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        if entries:
            kind = cast(int, rng.choice((0, 1, 2, 3, 4, 5, 7, 10, 12, 13, 0xFFFF)))
            struct.pack_into(blk.end_char + "H", raw, cast(int, rng.choice(entries)) + 2, kind)

    def _entry_count(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        """Counts that overflow ``count * type_size`` in 32 bits."""
        if entries:
            count = cast(
                int, rng.choice((0, 1, 0x7FFF, 0x20000000, 0x40000001, 0x80000000, 0xFFFFFFFF))
            )
            struct.pack_into(blk.end_char + "I", raw, cast(int, rng.choice(entries)) + 4, count)

    def _value_offset(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        size = blk.end - blk.start
        if entries:
            off = cast(int, rng.choice((0, 8, size - 1, size, size + 1, 0x7FFFFFFF, 0xFFFFFFFC)))
            struct.pack_into(blk.end_char + "I", raw, cast(int, rng.choice(entries)) + 8, off)

    def _entry_tag(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        if entries:
            struct.pack_into(
                blk.end_char + "H",
                raw,
                cast(int, rng.choice(entries)),
                cast(int, rng.choice(_HOT_TAGS)),
            )

    def _ifd_count(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        struct.pack_into(
            blk.end_char + "H",
            raw,
            cast(int, rng.choice(ifds)),
            cast(int, rng.choice((0, 0xFF, 0xFFFF))),
        )

    def _ifd_loop(
        self, raw: bytearray, blk: ExifBlock, ifds: list[int], entries: list[int], rng: RandPool
    ) -> None:
        """Point a next-IFD link (or a value) back at an IFD."""
        target = cast(int, rng.choice(ifds)) - blk.start
        pos = cast(int, rng.choice(ifds))
        count = struct.unpack_from(blk.end_char + "H", raw, pos)[0]
        link = pos + 2 + 12 * count
        if link + 4 <= blk.end:
            struct.pack_into(blk.end_char + "I", raw, link, target)
        elif entries:
            struct.pack_into(blk.end_char + "I", raw, cast(int, rng.choice(entries)) + 8, target)


__all__ = ["ExifBlock", "ExifMutator", "locate", "minimal_exif", "sniff_exif"]
