"""Writer of glibc 2.32+ ``ld.so.cache`` images, independent of ``core/ldcache``."""

from __future__ import annotations

import struct

MAGIC = b"glibc-ld.so.cache1.1"
HEADER = 48
ENTRY = 24
LIBC6_X86_64 = 0x0303


def write_cache(entries: list[tuple[bytes, bytes]]) -> bytes:
    """New-format cache of ``(soname, path)``; string offsets count from the file start."""
    base = HEADER + ENTRY * len(entries)
    strings = b""
    rows = []
    for soname, path in entries:
        key = base + len(strings)
        strings += soname + b"\0"
        value = base + len(strings)
        strings += path + b"\0"
        rows.append(struct.pack("<iIIIQ", LIBC6_X86_64, key, value, 0, 0))
    header = MAGIC + struct.pack("<IIB3xI12x", len(entries), len(strings), 0, 0)
    return header + b"".join(rows) + strings


OLD_MAGIC = b"ld.so-1.7.0"
OLD_HEADER = 16  # magic[11] + pad + nlibs u32
OLD_ENTRY = 12  # flags i32, key u32, value u32


def write_old_cache(entries: list[tuple[bytes, bytes]], hidden: bytes = b"") -> bytes:
    """Pre-2.32 cache: offsets count from the end of the entry array.

    *hidden* is placed at that point, 8-aligned, ahead of the strings, as
    ldconfig's compat format hides its new-format section there.
    """
    end = OLD_HEADER + OLD_ENTRY * len(entries)
    pad = b"\0" * (-end % 8)
    lead = pad + hidden
    strings = b""
    rows = []
    for soname, path in entries:
        key = len(lead) + len(strings)
        strings += soname + b"\0"
        value = len(lead) + len(strings)
        strings += path + b"\0"
        rows.append(struct.pack("<iII", LIBC6_X86_64 & 0xFF, key, value))
    header = OLD_MAGIC + b"\0" + struct.pack("<I", len(entries))
    return header + b"".join(rows) + lead + strings
