"""Find a pickle memo index that would size an unbounded allocation.

CPython grows the memo table to ``2 * index`` pointers before it knows
whether the index is sane: ``LONG_BINPUT 1 << 27`` in a 9-byte file takes
2 GiB. A pickler numbers its memo 0, 1, 2, ..., one opcode or more each, so
a real index is always below the opcode's own offset.

    window ──► _RUN: regex eats opcodes that cannot carry a large index
                 │ stops at
                 ├─ LONG_BINPUT / PUT ──► index >= max(offset, SAFE_INDEX)? ──► bad
                 ├─ counted payload ────► skip its length, bytes unread
                 └─ STOP / junk ────────► done (the unpickler stops there too)

The walk is C speed inside a run (50 MB/s and up): one Python step per long
payload or large index, not per opcode.
"""

from __future__ import annotations

import pickletools
import re
import struct
from typing import BinaryIO

_WINDOW = 1 << 20
# Below this the table is at most 1 MiB: no need to check, so the regex may eat it.
SAFE_INDEX = 1 << 16
# A length past this cannot be real; the unpickler rejects it.
_MAX_PAYLOAD = 1 << 60

_STOP = b"."
_PUT = b"p"
_LONG_BINPUT = b"r"
_SHORT_LENGTHS = 256
_SHORT_GROUP = 16

# Length-prefix format per pickletools marker.
_COUNT_FORMATS = {
    pickletools.TAKEN_FROM_ARGUMENT1: struct.Struct("<B"),
    pickletools.TAKEN_FROM_ARGUMENT4: struct.Struct("<i"),
    pickletools.TAKEN_FROM_ARGUMENT4U: struct.Struct("<I"),
    pickletools.TAKEN_FROM_ARGUMENT8U: struct.Struct("<Q"),
}


def _any_of(codes: list[bytes]) -> bytes:
    return b"[" + b"".join(re.escape(c) for c in codes) + b"]"


def _short_payload() -> bytes:
    """Length byte n, then n bytes. Split 16 x 16 so a match tries <= 32 branches."""
    groups = []
    for low in range(0, _SHORT_LENGTHS, _SHORT_GROUP):
        lengths = range(low, low + _SHORT_GROUP)
        span = re.escape(bytes([lengths[0]])) + b"-" + re.escape(bytes([lengths[-1]]))
        items = b"|".join(re.escape(bytes([n])) + b".{%d}" % n for n in lengths)
        groups.append(b"(?=[" + span + b"])(?:" + items + b")")
    return b"(?:" + b"|".join(groups) + b")"


def _compile() -> tuple[re.Pattern[bytes], dict[int, struct.Struct]]:
    """``(_RUN, _COUNTED)`` from the stdlib opcode table."""
    fixed: dict[int, list[bytes]] = {}
    line: list[bytes] = []
    two_lines: list[bytes] = []
    counted: dict[int, struct.Struct] = {}
    short: list[bytes] = []

    for op in pickletools.opcodes:
        code = op.code.encode("latin-1")
        if code in (_STOP, _PUT, _LONG_BINPUT):
            continue

        if op.arg is None:
            fixed.setdefault(0, []).append(code)
            continue

        size = op.arg.n
        if size >= 0:
            fixed.setdefault(size, []).append(code)
        elif size == pickletools.UP_TO_NEWLINE:
            (two_lines if "pair" in op.arg.name else line).append(code)
        else:
            counted[code[0]] = _COUNT_FORMATS[size]
            if size == pickletools.TAKEN_FROM_ARGUMENT1:
                short.append(code)

    # Possessive (`++`, `*+`): nothing is retried, so the match is linear.
    parts = [_any_of(fixed.pop(0)) + b"++"]
    parts += [b"(?:" + _any_of(codes) + b".{%d})++" % n for n, codes in sorted(fixed.items())]
    parts += [
        _any_of(short) + _short_payload(),
        _any_of(line) + rb"[^\n]*+\n",
        _any_of(two_lines) + rb"[^\n]*+\n[^\n]*+\n",
        _LONG_BINPUT + rb"..\x00\x00",  # index < SAFE_INDEX
    ]
    return re.compile(b"(?:" + b"|".join(parts) + b")*+", re.DOTALL), counted


_RUN, _COUNTED = _compile()
_INDEX = struct.Struct("<I")


def _put_index(line: bytes) -> int:
    """Decimal index of a text PUT; 0 when malformed (the unpickler raises)."""
    try:
        return int(line)
    except ValueError:
        return 0


def _put(buf: bytes, at: int, eof: bool) -> tuple[int, int] | None:
    """``(index, next offset)`` of the memo opcode at *at*, or None when cut."""
    if buf[at : at + 1] == _LONG_BINPUT:
        end = at + 1 + _INDEX.size
        return (_INDEX.unpack_from(buf, at + 1)[0], end) if end <= len(buf) else None

    end = buf.find(b"\n", at)
    if end < 0 and not eof:
        return None
    # CPython takes a last line without its newline.
    end = end if end >= 0 else len(buf)
    return _put_index(buf[at + 1 : end]), end + 1


def _skip(buf: bytes, at: int, fmt: struct.Struct) -> int | None:
    """Offset past the counted payload at *at*; None when the length is cut."""
    body = at + 1 + fmt.size
    if body > len(buf):
        return None
    length: int = fmt.unpack_from(buf, at + 1)[0]
    return body + length


def _scan(buf: bytes, base: int, eof: bool) -> tuple[int, int | None, bool]:
    """Walk one window: ``(offset reached, bad index, finished)``.

    *base* is the stream offset of ``buf[0]``. An offset past the window means
    a payload runs on; one inside it marks an opcode to retry with more bytes.
    """
    n = len(buf)
    at = 0
    while at < n:
        run = _RUN.match(buf, at)
        at = run.end() if run else at
        if at >= n:
            break

        code = buf[at]
        if code in (_PUT[0], _LONG_BINPUT[0]):
            put = _put(buf, at, eof)
            if put is None:
                return at, None, eof
            if put[0] >= max(base + at, SAFE_INDEX):
                return at, put[0], True
            at = put[1]
            continue

        if code not in _COUNTED:
            # STOP, junk, or a line / fixed argument cut by the window.
            return at, None, eof or code == _STOP[0] or code not in _KNOWN

        end = _skip(buf, at, _COUNTED[code])
        if end is None:
            return at, None, eof
        if not at < end < _MAX_PAYLOAD:
            return at, None, True  # negative or absurd length
        at = end
    return at, None, False


_KNOWN = frozenset(ord(op.code) for op in pickletools.opcodes)


def bad_memo_index(fh: BinaryIO) -> int | None:
    """The first memo index in *fh*'s next pickle that no pickler would write.

    Leaves *fh* where it was. e.g. ``b"}r" + pack("<I", 1 << 27)`` -> 1 << 27.
    """
    start = fh.tell()
    try:
        return _walk(fh)
    finally:
        fh.seek(start)


def _walk(fh: BinaryIO) -> int | None:
    buf = b""
    base = 0
    while True:
        # Doubling keeps one huge text line linear instead of quadratic.
        more = fh.read(max(_WINDOW, len(buf)))
        buf += more
        at, bad, done = _scan(buf, base, not more)
        if done or not more:
            return bad

        if at > len(buf):
            fh.seek(at - len(buf), 1)
        buf = buf[at:]
        base += at
