"""Reader for glibc's ``/etc/ld.so.cache``: soname -> library paths.

Layout (glibc >= 2.32 default, "new" format only)::

    header  48 B  magic "glibc-ld.so.cache1.1", nlibs u32, len_strings u32, ...
    entries 24 B  flags i32, key u32, value u32, osversion u32, hwcap u64
    strings       NUL-terminated soname (key) / path (value)

Offsets count from the file start. The pre-2.32 old/combined formats read
as empty, so callers fall back to the default dirs. Entries keep cache
order; the cache may list one soname per ABI, so callers check the ABI.
"""

from __future__ import annotations

import logging
import os
import struct

log = logging.getLogger(__name__)

_MAGIC = b"glibc-ld.so.cache1.1"
_HEADER = struct.Struct("<20sII")  # magic, nlibs, len_strings; rest unused
_HEADER_SIZE = 48
_ENTRY = struct.Struct("<iII")  # flags, key, value; osversion/hwcap unused
_ENTRY_SIZE = 24


def _cstr(data: bytes, off: int) -> str | None:
    """NUL-terminated string at *off*; None when out of range or unterminated."""
    end = data.find(b"\0", off) if off < len(data) else -1
    return None if end == -1 else os.fsdecode(data[off:end])


def parse_cache(data: bytes) -> dict[str, list[str]]:
    """``{soname: [path, ...]}`` in cache order; {} for any other format.

    Example: ``{"libz.so.1": ["/lib/x86_64-linux-gnu/libz.so.1"]}``.
    Entries with an offset outside *data* are skipped.
    """
    if len(data) < _HEADER_SIZE:
        return {}
    magic, nlibs, _ = _HEADER.unpack_from(data)
    if magic != _MAGIC or _HEADER_SIZE + nlibs * _ENTRY_SIZE > len(data):
        return {}

    out: dict[str, list[str]] = {}
    for pos in range(_HEADER_SIZE, _HEADER_SIZE + nlibs * _ENTRY_SIZE, _ENTRY_SIZE):
        _, key, value = _ENTRY.unpack_from(data, pos)
        soname, path = _cstr(data, key), _cstr(data, value)
        if soname is None or path is None:
            continue
        out.setdefault(soname, []).append(path)
    return out


def load_cache(path: str) -> dict[str, list[str]]:
    """``parse_cache`` of the file at *path*; {} when unreadable."""
    try:
        with open(path, "rb") as f:
            return parse_cache(f.read())
    except OSError as exc:
        log.debug("ld.so.cache: cannot read %s: %s", path, exc)
        return {}
