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
