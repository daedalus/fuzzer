"""Reader for glibc's ``/etc/ld.so.cache``: soname -> library paths.

Three layouts, as ``ldconfig -c new|old|compat`` writes them::

    new    (2.32+ default)  header 48 B: "glibc-ld.so.cache1.1", nlibs, len_strings, ...
                            entries 24 B: flags, key, value, osversion, hwcap
                            offsets count from the new header
    old    (pre-2.32)       header 16 B: "ld.so-1.7.0", pad, nlibs
                            entries 12 B: flags, key, value
                            offsets count from the end of the entry array
    compat                  old, then a new section hidden at that point
                            (8-aligned); ld.so reads the new one

Entries keep cache order; the cache may list one soname per ABI, so
callers check the ABI.
"""

from __future__ import annotations

import logging
import os
import struct

log = logging.getLogger(__name__)

_NEW_MAGIC = b"glibc-ld.so.cache1.1"
_NEW_HEADER = struct.Struct("<20sI")  # magic, nlibs; the rest unused
_NEW_HEADER_SIZE = 48
_NEW_ENTRY_SIZE = 24
_NEW_ALIGN = 8  # alignof(struct cache_file_new): its entries hold a u64

_OLD_MAGIC = b"ld.so-1.7.0"
_OLD_NLIBS_AT = 12  # magic[11] + 1 pad byte
_OLD_HEADER_SIZE = 16
_OLD_ENTRY_SIZE = 12

_ENTRY = struct.Struct("<iII")  # flags, key, value: shared prefix of both entry kinds


def _cstr(data: bytes, off: int) -> str | None:
    """NUL-terminated string at *off*; None when out of range or unterminated."""
    end = data.find(b"\0", off) if off < len(data) else -1
    return None if end == -1 else os.fsdecode(data[off:end])


def _entries(data: bytes, first: int, count: int, stride: int, base: int) -> dict[str, list[str]]:
    """``{soname: [path]}`` from *count* entries at *first*; offsets relative to *base*."""
    out: dict[str, list[str]] = {}
    for pos in range(first, first + count * stride, stride):
        _, key, value = _ENTRY.unpack_from(data, pos)
        soname, path = _cstr(data, base + key), _cstr(data, base + value)
        if soname is None or path is None:
            continue  # offset outside the file: skip, as ld.so's bound check does
        out.setdefault(soname, []).append(path)
    return out


def _parse_new(data: bytes, at: int) -> dict[str, list[str]] | None:
    """New-format section at *at*; None when absent or its entries overrun *data*."""
    if len(data) < at + _NEW_HEADER_SIZE:
        return None
    magic, nlibs = _NEW_HEADER.unpack_from(data, at)
    first = at + _NEW_HEADER_SIZE
    if magic != _NEW_MAGIC or first + nlibs * _NEW_ENTRY_SIZE > len(data):
        return None
    return _entries(data, first, nlibs, _NEW_ENTRY_SIZE, at)


def _parse_old(data: bytes) -> dict[str, list[str]]:
    """Old format, or compat: its hidden new section wins, as in ld.so."""
    if len(data) < _OLD_HEADER_SIZE:
        return {}
    (nlibs,) = struct.unpack_from("<I", data, _OLD_NLIBS_AT)
    end = _OLD_HEADER_SIZE + nlibs * _OLD_ENTRY_SIZE
    if end > len(data):
        return {}

    hidden = _parse_new(data, end + -end % _NEW_ALIGN)
    if hidden is not None:
        return hidden
    return _entries(data, _OLD_HEADER_SIZE, nlibs, _OLD_ENTRY_SIZE, end)


def parse_cache(data: bytes) -> dict[str, list[str]]:
    """``{soname: [path, ...]}`` in cache order; {} for anything unreadable.

    Example: ``{"libz.so.1": ["/lib/x86_64-linux-gnu/libz.so.1"]}``.
    Entries with an offset outside *data* are skipped.
    """
    if data.startswith(_OLD_MAGIC):
        return _parse_old(data)
    return _parse_new(data, 0) or {}


def load_cache(path: str) -> dict[str, list[str]]:
    """``parse_cache`` of the file at *path*; {} when unreadable."""
    try:
        with open(path, "rb") as f:
            return parse_cache(f.read())
    except OSError as exc:
        log.debug("ld.so.cache: cannot read %s: %s", path, exc)
        return {}
