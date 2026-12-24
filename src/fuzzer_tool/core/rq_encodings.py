"""Redqueen-style encoding-based input-to-state transform engine.

Port of the encoding strategies from Redqueen's encoding.py (NDSS 2019).
Each encoding strategy represents a way the target program might compare
input-derived data against a constant or computed value — e.g. after
sign-extension, zero-extension, ASCII decimal conversion, etc.

Usage:
    from fuzzer_tool.core.rq_encodings import generate_mutations
    mutations = generate_mutations(op_a, op_b, cmp_size, cmp_type, input_data)
    for (offset_tuple, repl_tuple, encoder) in mutations:
        # apply replacement at offsets
"""

import base64
import functools
import logging
import math
import struct
import threading
import zlib
from collections.abc import Callable
from enum import Enum
from itertools import product
from typing import NamedTuple

import numpy as np

from fuzzer_tool.core.berlekamp_massey import compute_checksum
from fuzzer_tool.core.byte_hash_mitm import SPECS as _BYTE_HASHES
from fuzzer_tool.core.byte_hash_mitm import ByteHashSpec, preimages
from fuzzer_tool.core.gf2_common import apply_bitmask_map, invert_bitmask_map
from fuzzer_tool.core.hash_inverse import MIXERS
from fuzzer_tool.core.lru import LRUCache
from fuzzer_tool.core.mutations.generic import encode_sleb128, encode_uleb128
from fuzzer_tool.core.mutations.line_code import CODECS as _LINE_CODECS
from fuzzer_tool.core.xor_period import guess_period, recover_keys

log = logging.getLogger(__name__)

# ── Helpers ────────────────────────────────────────────────────────────

# Local bindings for hot-path micro-optimization
_int_from_bytes = int.from_bytes
_bytes_ljust = bytes.ljust
_struct_unpack = struct.unpack
_struct_pack = struct.pack

_UNPACK_KEYS = {1: "B", 2: "H", 4: "L", 8: "Q"}


def _to_int(val: bytes, signed: bool = False) -> int:
    """Interpret *val* as a little-endian integer.

    Handles arbitrary-length operands from cmplog trace data (e.g. a 7-byte
    memcmp(foo, bar, 7)) by zero-extending (or sign-extending) to the nearest
    supported width.
    """
    if not val:
        return 0
    return _int_from_bytes(val, "little", signed=signed)


def _reverse_if(val: bytes, do_reverse: bool) -> bytes:
    return val[::-1] if do_reverse else val


# ── Encoder base ───────────────────────────────────────────────────────


class Encoder:
    """An encoding strategy that may explain a comparison operands.

    Subclasses override ``is_applicable`` and ``encode``.
    """

    #: Encode only the operand itself, never its +-i neighbours (for encoders
    #: where a nearby value maps to an unrelated one, or inversion is costly).
    value_only = False

    #: The encoder inverts a hash/checksum EXACTLY (it searches for the preimage of
    #: the observed operand and writes the preimage of the constant). A pair that
    #: ``CmplogCollector.detect_hash_candidates`` flags as hash-like cannot be solved by
    #: plain substitution, but it is exactly what these encoders are for, so
    #: ``generate_mutations`` keeps them and drops the rest (handover F1).
    inverts_hash = False

    #: ``fit`` rewrites a replacement after seeing the input it lands in. Off by
    #: default so the common path pays one attribute test per mutation.
    fits_input = False

    def is_applicable(  # noqa: ARG002
        self, cmp_size: int, cmp_type: str, lhs: bytes, rhs: bytes
    ) -> bool:
        """Return True if this encoding could apply to *lhs* /*rhs*."""
        return True

    def encode(self, val: bytes) -> list[bytes]:
        """Return one or more encoded byte sequences from *val*.

        Most encodings return a single value; ``SplitEncoding`` and
        multi-byte variants return multiple discontiguous chunks.
        """
        return [val]

    def pattern(self, val: bytes) -> list[bytes]:
        """Chunks to search for; ``encode`` unless trailing output is ambiguous."""
        return self.encode(val)

    def fit(  # noqa: ARG002
        self, repl: tuple[bytes, ...], offsets: tuple[int, ...], data: bytes
    ) -> tuple[bytes, ...]:
        """Adjust *repl*, to be written at *offsets* of *data*; only if ``fits_input``."""
        return repl

    def size(self) -> int:
        """Return the number of discontiguous chunks produced by ``encode``."""
        return 1

    def name(self) -> str:
        return self.__class__.__name__

    def description(self) -> str:
        return self.__doc__ or ""


# ── Concrete encoders ──────────────────────────────────────────────────


class PlainEncoder(Encoder):
    """Direct value substitution — the operands are compared as-is."""

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type != "STR"

    def encode(self, val):
        return [_reverse_if(val, self.reverse)]

    def name(self):
        return f"plain_{'r' if self.reverse else 'p'}"


class ZextEncoder(Encoder):
    """Zero extension — the upper bytes of the operands are zero.

    E.g. a 32-bit comparison where the upper 24 bits are zero means the
    value was zero-extended from 8 bits.
    """

    def __init__(self, keep_bytes: int, reverse: bool = False):
        self.keep_bytes = keep_bytes
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):
        if cmp_type == "STR":
            return False
        L = cmp_size // 8  # total bytes
        if self.keep_bytes >= L:
            return False
        for v in (lhs, rhs):
            vv = _reverse_if(v, self.reverse)
            if vv[: L - self.keep_bytes] != b"\x00" * (L - self.keep_bytes):
                return False
        return True

    def encode(self, val):
        vv = _reverse_if(val, self.reverse)
        return [vv[-self.keep_bytes :]]

    def name(self):
        return f"zext_{'r' if self.reverse else 'p'}_{self.keep_bytes}"


class SextEncoder(Encoder):
    """Sign extension — the upper bytes are all 0x00 or 0xFF.

    E.g. a 32-bit comparison where the upper 24 bits are all 0xFF means
    the value was sign-extended from 8 bits (negative).
    """

    def __init__(self, keep_bytes: int, reverse: bool = False):
        self.keep_bytes = keep_bytes
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):
        if cmp_type == "STR":
            return False
        L = cmp_size // 8
        if self.keep_bytes >= L:
            return False
        for v in (lhs, rhs):
            vv = _reverse_if(v, self.reverse)
            head = vv[: L - self.keep_bytes]
            if head == b"\x00" * len(head):
                continue
            if head == b"\xff" * len(head) and (vv[L - self.keep_bytes] & 0x80):
                continue
            return False
        return True

    def encode(self, val):
        vv = _reverse_if(val, self.reverse)
        return [vv[-self.keep_bytes :]]

    def name(self):
        return f"sext_{'r' if self.reverse else 'p'}_{self.keep_bytes}"


class AsciiEncoder(Encoder):
    """ASCII number representation — the value is compared as a text numeral.

    E.g. ``0x41 0x42`` (65 -> "65") compared against ``0x36 0x35`` ("65").
    """

    def __init__(self, base: int = 10, signed: bool = False):
        self.base = base
        self.signed = signed

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type != "STR"

    def encode(self, val):
        intval = _to_int(val, self.signed)
        if self.base == 16:
            return [f"{intval:x}".encode()]
        if self.base == 8:
            return [f"{intval:o}".encode()]
        return [f"{intval:d}".encode()]

    def name(self):
        return f"ascii_{'s' if self.signed else 'u'}_{self.base}"


# Float compares arrive as 4/8-byte CMP records of the raw IEEE bits. A
# "nice" value (few significant digits, normal, finite) is what a parsed
# numeral or a source literal looks like; an integer's bit pattern decodes
# to a long ugly float and is rejected, so int compares stay off this path.
#   0x40500000 -> 3.25 (nice)    0x41424344 -> 12.141422271728516 (not)
_FLOAT_FMT = {4: ">f", 8: ">d"}
_FLOAT_MAX_DIGITS = 7
_FLOAT_MIN_EXP, _FLOAT_MAX_EXP = -12, 15  # decimal exponent window


def _float_value(val: bytes) -> float | None:
    """IEEE value of big-endian *val*; None for NaN, inf, denormal or odd width."""
    fmt = _FLOAT_FMT.get(len(val))
    if fmt is None:
        return None
    x = _struct_unpack(fmt, val)[0]
    if not math.isfinite(x) or (x != 0.0 and abs(x) < 2.2250738585072014e-308):
        return None
    if len(val) == 4 and x != 0.0 and abs(x) < 1.1754943508222875e-38:
        return None
    return x


def _float_text(x: float, width: int) -> str:
    """Shortest round-trip rendering at the compare's own precision."""
    return str(np.float32(x)) if width == 4 else repr(x)


def _nice_float(val: bytes) -> bool:
    x = _float_value(val)
    if x is None:
        return False
    if x == 0.0:
        return True
    mant, _, exp = _float_text(x, len(val)).lstrip("-").partition("e")
    digits = mant.replace(".", "").strip("0")
    e10 = math.floor(math.log10(abs(x)))
    return len(digits) <= _FLOAT_MAX_DIGITS and _FLOAT_MIN_EXP <= e10 <= _FLOAT_MAX_EXP


class FloatAsciiEncoder(Encoder):
    """Float/double compare reached through strtod: the operand is a numeral.

    ``style`` "r" is the shortest round-trip form (``4.5``, ``0.1``), "g" is
    printf %g (``250`` for 250.0). The +-1 CMP variants on the IEEE bits are
    the ULP neighbours, so ``4.500000000000001`` is offered too.
    """

    def __init__(self, style: str = "r"):
        self.style = style

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):
        if cmp_type != "CMP" or cmp_size not in (32, 64):
            return False
        return _nice_float(lhs) and _nice_float(rhs)

    def encode(self, val):
        x = _float_value(val)
        if x is None:
            return []
        if self.style == "g":
            return [format(x, "g").encode()]
        return [_float_text(x, len(val)).encode()]

    def name(self):
        return f"float_ascii_{self.style}"


class CStringEncoder(Encoder):
    """Null-terminated string — the comparison is on non-null string content."""

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type != "STR":
            return False
        if len(lhs) < 2 or len(rhs) < 2:
            return False
        return lhs[0:1] != b"\x00" and rhs[0:1] != b"\x00"

    def encode(self, val):
        idx = val.find(b"\x00")
        return [val[: max(2, idx)]] if idx >= 0 else [val]

    def name(self):
        return "cstr"


class CStrChrEncoder(Encoder):
    """Single-character comparison — like strchr() return value.

    The RHS is a null-terminated single character, the LHS is the full
    string.  The target did something like ``strchr(input, c) != NULL``.
    """

    def __init__(self, skip: int = 0):
        self.skip = skip

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type != "STR":
            return False
        if len(lhs) <= self.skip or len(rhs) < 2:
            return False
        if rhs[0:1] == b"\x00":
            return False
        return rhs[1:] == b"\x00" * (len(rhs) - 1)

    def encode(self, val):
        return [val[self.skip : self.skip + 1]]

    def name(self):
        return f"cstrchr_{self.skip}"


class MemEncoder(Encoder):
    """Fixed-length memory comparison — like memcmp() with a constant length."""

    def __init__(self, length: int):
        self.length = length

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR" and len(lhs) >= self.length

    def encode(self, val):
        return [val[: self.length]]

    def name(self):
        return f"mem_{self.length}"


class SplitEncoder(Encoder):
    """64-bit split into two 32-bit halves — for double-word comparisons.

    Used when the target splits a 64-bit comparison into two 32-bit
    compare instructions (common on 32-bit architectures or certain
    compiler codegen).
    """

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_size == 64

    def encode(self, val):
        vv = _reverse_if(val, self.reverse)
        return [vv[:4], vv[4:8]]

    def size(self):
        return 2

    def name(self):
        return f"split_{'r' if self.reverse else 'p'}"


# ── Decoder-layer encoders ─────────────────────────────────────────────
#
# The target decodes the input before comparing: cmplog sees the decoded
# operand, the input holds its encoded form. Encoding operand_a finds it,
# encoding operand_b writes the solved form back. E.g. base64:
#
#   input   "aGVsbG8gd29ybGQh"  --decode-->  "hello world!"  ==  "HELLO_WORLD"
#   search   b64("hello world")              cmplog operands
#   write    b64("HELLO_WORLD")

_B64_MIN = 3  # one full quantum; shorter patterns match by accident
_HEX_MIN = 2
_UTF16_MIN = 4  # two code units


_B64_STD_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_B64_URL_ALPHABET = _B64_STD_ALPHABET[:-2] + b"-_"

# Spare low bits of the last char by its encoded length mod 4: 1 byte is 8 bits
# = 1 char + 2 bits, 2 bytes are 16 = 2 chars + 4 bits (3 bytes fill 4 chars).
_B64_SPARE_BITS = {2: 4, 3: 2}


class Base64Encoder(Encoder):
    """Base64 text decoded before a string compare."""

    fits_input = True

    def __init__(self, urlsafe: bool = False):
        self.urlsafe = urlsafe
        self._b64 = base64.urlsafe_b64encode if urlsafe else base64.b64encode
        self._alphabet = _B64_URL_ALPHABET if urlsafe else _B64_STD_ALPHABET
        self._sextet = {c: i for i, c in enumerate(self._alphabet)}

    def fit(self, repl, offsets, data):
        # ``encode`` zero-fills the spare bits of a partial last char, but in
        # the input they hold the top bits of the next decoded byte. Keep what
        # the input has there so only the operand's own bits change.
        chunk = repl[0]
        spare = _B64_SPARE_BITS.get(len(chunk) % 4)
        if spare is None:
            return repl
        at = offsets[0] + len(chunk) - 1
        old = self._sextet.get(data[at]) if at < len(data) else None
        if old is None:  # end of input, "=" or junk: nothing to preserve
            return repl
        keep = (1 << spare) - 1
        last = (self._sextet[chunk[-1]] & ~keep) | (old & keep)
        return (chunk[:-1] + bytes((self._alphabet[last],)),)

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR" and len(lhs) >= _B64_MIN

    def encode(self, val):
        return [self._b64(val).rstrip(b"=")]

    def pattern(self, val):
        # Only chars fully set by *val*: the last partial one carries bits
        # of the next input byte. 11 bytes = 88 bits -> 14 full chars.
        return [self.encode(val)[0][: len(val) * 8 // 6]]

    def name(self):
        return f"b64_{'url' if self.urlsafe else 'std'}"


class HexEncoder(Encoder):
    """Hex string decoded before a memory compare."""

    def __init__(self, upper: bool = False):
        self.upper = upper

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR" and len(lhs) >= _HEX_MIN

    def encode(self, val):
        h = val.hex().encode()
        return [h.upper() if self.upper else h]

    def name(self):
        return f"hex_{'u' if self.upper else 'l'}"


class Utf16Encoder(Encoder):
    """UTF-16 input narrowed to bytes before a string compare."""

    def __init__(self, big_endian: bool = False):
        self.codec = "utf-16-be" if big_endian else "utf-16-le"

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR"

    def encode(self, val):
        return [val.decode("latin-1").encode(self.codec)]

    def name(self):
        return f"utf16_{self.codec[-2:]}"


def _is_wide_ascii(val: bytes) -> bool:
    """UTF-16LE of non-NUL Latin-1: b"a\\0b\\0"."""
    if len(val) < _UTF16_MIN or len(val) % 2:
        return False
    return not any(val[1::2]) and all(val[0::2])


class Utf16NarrowEncoder(Encoder):
    """Narrow input widened to UTF-16LE before a wide compare (wcscmp)."""

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR" and _is_wide_ascii(lhs) and _is_wide_ascii(rhs)

    def encode(self, val):
        return [val[0::2]]

    def name(self):
        return "utf16_narrow"


class CaseEncoder(Encoder):
    """Input case-folded (tolower/toupper) before a string compare."""

    def __init__(self, upper: bool = False):
        self.upper = upper

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        return cmp_type == "STR" and self.encode(lhs)[0] != lhs

    def encode(self, val):
        return [val.upper() if self.upper else val.lower()]

    def name(self):
        return f"case_{'u' if self.upper else 'l'}"


class Leb128Encoder(Encoder):
    """LEB128 varint decoded before an integer compare (DWARF, wasm, dex)."""

    def __init__(self, signed: bool = False):
        self.signed = signed

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR":
            return False

        # One-byte unsigned varints are plain bytes, already zext_1's job.
        value = _to_int(lhs, self.signed)
        return value < 0 if self.signed else value > 0x7F

    def encode(self, val):
        if self.signed:
            return [encode_sleb128(_to_int(val, signed=True))]
        return [encode_uleb128(_to_int(val))]

    def name(self):
        return "sleb128" if self.signed else "uleb128"


# CRC-32 over a 4-byte field is affine over GF(2): crc(x) = L·x ^ crc(0).
# L is invertible, so every 32-bit compare operand has exactly one preimage.
_CRC_FIELD_BYTES = 4
_CRC_BITS = 8 * _CRC_FIELD_BYTES
_CRC_ZERO = zlib.crc32(bytes(_CRC_FIELD_BYTES))

# A CRC output fits 24 bits with p=1/256; small-int compares (len == 12) always do.
# Skipping them keeps the two extra input scans off the common pair.
_CRC_MIN_OPERAND = 1 << 24


def _crc_inverse_rows() -> list[int]:
    """Rows of L^-1; row j selects the crc bits that make input bit j."""
    cols = [
        zlib.crc32((1 << i).to_bytes(_CRC_FIELD_BYTES, "little")) ^ _CRC_ZERO
        for i in range(_CRC_BITS)
    ]
    rows = [sum(((cols[i] >> j) & 1) << i for i in range(_CRC_BITS)) for j in range(_CRC_BITS)]
    inv = invert_bitmask_map(rows, _CRC_BITS)
    assert inv is not None, "CRC-32 4-byte map is a bijection"
    return inv


_CRC_INV_ROWS = _crc_inverse_rows()


class Crc32Encoder(Encoder):
    """CRC-32 of a 4-byte field compared to a constant (Fuzzification AntiHybrid).

    ``if (crc32(value) == OUTPUT_CRC)``: the operand is crc(x), not x, so the
    pattern searched for is the preimage x and the replacement is the
    preimage of the constant.
    """

    inverts_hash = True

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR" or cmp_size != _CRC_BITS:
            return False
        return _to_int(lhs) >= _CRC_MIN_OPERAND and _to_int(rhs) >= _CRC_MIN_OPERAND

    def encode(self, val):
        x = apply_bitmask_map(_CRC_INV_ROWS, _to_int(val) ^ _CRC_ZERO)
        return [_reverse_if(x.to_bytes(_CRC_FIELD_BYTES, "little"), self.reverse)]

    def name(self):
        return f"crc32_{'r' if self.reverse else 'p'}"


class _CrcModel(NamedTuple):
    """CRC parameters, as ``compute_checksum`` takes them (poly reversed when reflected)."""

    label: str
    width: int
    poly: int
    init: int
    xor_out: int
    reflected: bool


# Checked against the published check values of "123456789" in the tests.
_CRC_MODELS = (
    _CrcModel("crc32c", 32, 0x82F63B78, 0xFFFFFFFF, 0xFFFFFFFF, True),
    _CrcModel("crc32_bzip2", 32, 0x04C11DB7, 0xFFFFFFFF, 0xFFFFFFFF, False),
    _CrcModel("crc32_mpeg2", 32, 0x04C11DB7, 0xFFFFFFFF, 0, False),
    _CrcModel("crc16_ccitt", 16, 0x1021, 0xFFFF, 0, False),
    _CrcModel("crc16_xmodem", 16, 0x1021, 0, 0, False),
    _CrcModel("crc16_arc", 16, 0xA001, 0, 0, True),
    _CrcModel("crc16_modbus", 16, 0xA001, 0xFFFF, 0, True),
)

# Keep 8 bits of headroom, as the CRC-32 filter does (24 of 32 bits).
_CRC_HEADROOM_BITS = 8


@functools.cache
def _crc_model_inverse(model: _CrcModel) -> tuple[int, ...]:
    """Rows of L^-1 for ``crc(x) = L.x ^ crc(0)`` over a ``width``-bit field."""
    width = model.width
    nbytes = width // 8

    def crc(x: int) -> int:
        return compute_checksum(
            x.to_bytes(nbytes, "little"),
            model.poly,
            width,
            model.init,
            model.xor_out,
            model.reflected,
        )

    zero = crc(0)
    cols = [crc(1 << i) ^ zero for i in range(width)]
    rows = [sum(((cols[i] >> j) & 1) << i for i in range(width)) for j in range(width)]
    inv = invert_bitmask_map(rows, width)
    assert inv is not None, f"{model.label} 1-field map is a bijection"
    return tuple(inv)


@functools.cache
def _crc_zero(model: _CrcModel) -> int:
    return compute_checksum(
        bytes(model.width // 8),
        model.poly,
        model.width,
        model.init,
        model.xor_out,
        model.reflected,
    )


class CrcModelEncoder(Encoder):
    """``crc(value) == CONST`` for a CRC over a field of exactly its own width.

    Same affine-bijection inverse as ``Crc32Encoder``, for other models
    (CRC-32C, BZIP2, MPEG-2, and 16-bit CCITT/XMODEM/ARC/MODBUS).  Only the
    constant is inverted: its +-i neighbours have unrelated preimages.
    """

    inverts_hash = True

    value_only = True

    def __init__(self, model: _CrcModel, reverse: bool = False):
        self.model = model
        self.reverse = reverse
        self._min_operand = 1 << (model.width - _CRC_HEADROOM_BITS)

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR" or cmp_size != self.model.width:
            return False
        return _to_int(lhs) >= self._min_operand and _to_int(rhs) >= self._min_operand

    def encode(self, val):
        model = self.model
        x = apply_bitmask_map(_crc_model_inverse(model), _to_int(val) ^ _crc_zero(model))
        return [_reverse_if(x.to_bytes(model.width // 8, "little"), self.reverse)]

    def name(self):
        return f"{self.model.label}_{'r' if self.reverse else 'p'}"


# FNV-1a mixes XOR with multiplication, so there is no GF(2) matrix inverse
# the way CRC-32 has.  Meet-in-the-middle recovers the 4-byte preimages in
# 2^16 steps per side (~1.5 ms vectorized); results are cached per hash.
# 4 bytes -> 32 bits is NOT a bijection: ~1 preimage on average, but about a
# third of targets have none and the rest have 1-5.
_FNV_FIELD_BYTES = 4
_FNV_BITS = 8 * _FNV_FIELD_BYTES
_FNV_OFFSET = 2166136261
_FNV_PRIME = 16777619
# Same small-int filter as CRC: skip compares whose operands fit in 24 bits.
_FNV_MIN_OPERAND = 1 << 24
# Modular inverse of FNV_PRIME mod 2^32 (odd => invertible).
_FNV_PRIME_INV = pow(_FNV_PRIME, -1, 1 << 32)
# Meet-in-the-middle half: 2 bytes per side.
_FNV_HALF = 1 << 16
_FNV_BYTE = np.uint64(0xFF)
_FNV_PRIME_U64 = np.uint64(_FNV_PRIME)
_FNV_MASK_U64 = np.uint64(0xFFFFFFFF)

# Per-hash preimage cache (hash_int -> list of 4-byte little-endian preimages).
# Bounded independently of the mutations LRU so encode() stays O(1) after
# the first inversion of a given operand.
_FNV_INV_CACHE_MAX = 4096
_fnv_inv_cache: LRUCache = LRUCache(_FNV_INV_CACHE_MAX)


def _fnv1a(data: bytes) -> int:
    """Independent reference FNV-1a (32-bit), matching antifuzz_demo.c."""
    h = _FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * _FNV_PRIME) & 0xFFFFFFFF
    return h


@functools.cache
def _fnv1a_fwd_table() -> tuple[np.ndarray, np.ndarray]:
    """Sorted (hash after bytes a, b) keys and their packed ``a | b << 8``.

    The 2-byte map is injective, so searchsorted on the keys replaces a dict.
    """
    ab = np.arange(_FNV_HALF, dtype=np.uint64)
    h = ((np.uint64(_FNV_OFFSET) ^ (ab & _FNV_BYTE)) * _FNV_PRIME_U64) & _FNV_MASK_U64
    h = ((h ^ (ab >> np.uint64(8))) * _FNV_PRIME_U64) & _FNV_MASK_U64
    order = np.argsort(h)
    return h[order], ab[order]


def _fnv1a_invert_all(target: int) -> list[bytes]:
    """Recover all 4-byte little-endian preimages of *target* under FNV-1a.

    Not a bijection: ~1 preimage on average, none for about a third of
    targets.  Undoes the last two rounds for all 2^16 (c, d) at once, then
    meets the first two rounds in the forward table.  Cached per hash.
    Example: ``_fnv1a_invert_all(_fnv1a(b"crsh"))`` contains ``b"crsh"``.
    """
    cached = _fnv_inv_cache.get(target)
    if cached is not None:
        return cached

    keys, packed = _fnv1a_fwd_table()

    # Backward: h3 = h4 * P^-1 ^ d ; h2 = h3 * P^-1 ^ c.  Products < 2^64.
    cd = np.arange(_FNV_HALF, dtype=np.uint64)
    c = cd & _FNV_BYTE
    d = cd >> np.uint64(8)
    h = np.uint64((target * _FNV_PRIME_INV) & 0xFFFFFFFF) ^ d
    h = ((h * np.uint64(_FNV_PRIME_INV)) & _FNV_MASK_U64) ^ c

    # Meet in the middle: keep (c, d) whose h2 the first two bytes reach.
    idx = np.minimum(np.searchsorted(keys, h), _FNV_HALF - 1)
    hit = keys[idx] == h
    ab = packed[idx[hit]].tolist()
    out = [
        bytes((x & 0xFF, x >> 8, y, z))
        for x, y, z in zip(ab, c[hit].tolist(), d[hit].tolist(), strict=True)
    ]

    # Not surjective: some 32-bit values have no 4-byte preimage.
    _fnv_inv_cache[target] = out
    return out


class Fnv1aEncoder(Encoder):
    """FNV-1a of a 4-byte field compared to a constant (AntiFuzz §4.4).

    ``if (fnv1a(value) == OUTPUT_HASH)``: the operand is the hash, not the
    field, so the pattern searched for is the preimage and the replacement
    is the preimage of the constant (the constant only: its +-i neighbours
    hash to unrelated values).  Defeats the hashed magic check in
    ``targets/antifuzz_demo.c`` (``fnv1a(input[0:4]) == fnv1a("crsh")``).
    """

    inverts_hash = True

    value_only = True

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR" or cmp_size != _FNV_BITS:
            return False
        return _to_int(lhs) >= _FNV_MIN_OPERAND and _to_int(rhs) >= _FNV_MIN_OPERAND

    def encode(self, val):
        # All preimages: engine expands size()==1 multi-result as alternatives.
        return [_reverse_if(p, self.reverse) for p in _fnv1a_invert_all(_to_int(val))]

    def name(self):
        return f"fnv1a_{'r' if self.reverse else 'p'}"


class ByteHashEncoder(Encoder):
    """``hash(value) == CONST`` for a 4-byte field under a byte-wise 32-bit hash.

    Same shape as ``Fnv1aEncoder``: the operand is the hash, so search for its
    preimages and write the preimages of the constant (the constant only: its
    +-i neighbours hash to unrelated values).  Families in ``byte_hash_mitm``.
    """

    inverts_hash = True

    value_only = True

    def __init__(self, spec: ByteHashSpec, reverse: bool = False):
        self.spec = spec
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR" or cmp_size != _FNV_BITS:
            return False
        return _to_int(lhs) >= _FNV_MIN_OPERAND and _to_int(rhs) >= _FNV_MIN_OPERAND

    def encode(self, val):
        return [_reverse_if(p, self.reverse) for p in preimages(self.spec, _to_int(val))]

    def name(self):
        return f"{self.spec.name}_{'r' if self.reverse else 'p'}"


# Bijective 32-bit finalizers (fmix32, lowbias32, xxh32 avalanche): one exact
# preimage, no search.  Same small-int filter as CRC/FNV.  Only 4-byte fields:
# 8-byte pairs with <=2 matching bytes are dropped upstream as hash-like
# (cmplog ``_HASH_MIN_BYTES``), so 64-bit mixers could never fire.
_MIXER_BITS = 32
_MIXER_FIELD_BYTES = _MIXER_BITS // 8
_MIXER_MIN_OPERAND = 1 << 24


class MixerEncoder(Encoder):
    """``mix(value) == CONST`` for a bijective 32-bit finalizer.

    The operand is mix(x), not x: search for the preimage of the observed
    operand and write the preimage of the constant (the constant only:
    its +-i neighbours mix to unrelated values).
    """

    inverts_hash = True

    value_only = True

    def __init__(self, label: str, inverse: Callable[[int], int], reverse: bool = False):
        self.label = label
        self.inverse = inverse
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if cmp_type == "STR" or cmp_size != _MIXER_BITS:
            return False
        return _to_int(lhs) >= _MIXER_MIN_OPERAND and _to_int(rhs) >= _MIXER_MIN_OPERAND

    def encode(self, val):
        x = self.inverse(_to_int(val))
        return [_reverse_if(x.to_bytes(_MIXER_FIELD_BYTES, "little"), self.reverse)]

    def name(self):
        return f"{self.label}_{'r' if self.reverse else 'p'}"


# ── Engine ─────────────────────────────────────────────────────────────


#   input  man(b"MAGI")  --decode-->  b"MAGI"  ==  b"WXYZ"
#   search man(b"MAGI");  write man(b"WXYZ")
#
# Stateless codes only: diff Manchester, BMC, NRZI and bit stuffing depend on
# line state left by earlier bytes, so one operand has no fixed spelling.
_LINE_STATELESS = ("man_ieee", "man_thomas", "gray")
_LINE_MIN_OPERAND = 2  # one coded byte pair matches by accident
_LINE_MAX_OPERAND = 16  # Manchester doubles it


class LineCodeEncoder(Encoder):
    """Line-coded bytes (Manchester, Gray) decoded before a compare."""

    value_only = True  # decoded frames are matched for equality, not ranges

    def __init__(self, codec: str, rev: bool = False):
        self._codec = next(c for c in _LINE_CODECS if c.name == codec)
        self.rev = rev

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        # Strings decode into a buffer (memcmp order); integers are shifted
        # in MSB-first, so the wire holds the little-endian operand reversed.
        if self.rev != (cmp_type != "STR"):
            return False
        return _LINE_MIN_OPERAND <= len(lhs) <= _LINE_MAX_OPERAND

    def encode(self, val):
        return [self._codec.enc(_reverse_if(val, self.rev))]

    def name(self):
        return f"line_{self._codec.name}{'_r' if self.rev else ''}"


_SBOX_MIN_OPERAND = 2  # one looked-up byte matches by accident
_SBOX_SIZE = 256


class SboxEncoder(Encoder):
    """Bytes looked up in a target S-box before a compare: write S^-1[operand].

    Example: AES table, operand b"MAGI" -> pattern S^-1[b"MAGI"] in the input.
    A corrupted table may map two bytes to one value (lowest preimage wins)
    and leave values unmapped: an operand holding one encodes to nothing.
    """

    value_only = True  # a looked-up neighbour is an unrelated byte

    def __init__(self, label: str, table: bytes, rev: bool = False):
        self._label = label
        self.rev = rev
        # Inverse built high to low so the lowest preimage is the one kept.
        inv = bytearray(_SBOX_SIZE)
        for x in range(_SBOX_SIZE - 1, -1, -1):
            inv[table[x]] = x
        self._inv = bytes(inv)
        # Values no entry produces: an operand holding one cannot be a lookup.
        self._unmapped = frozenset(range(_SBOX_SIZE)) - frozenset(table)

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        # Byte order is meaningless for a memcmp; integers may be MSB-first.
        if self.rev and cmp_type == "STR":
            return False
        return len(lhs) >= _SBOX_MIN_OPERAND

    def encode(self, val):
        if self._unmapped and not self._unmapped.isdisjoint(val):
            return []
        return [_reverse_if(val, self.rev).translate(self._inv)]

    def name(self):
        return f"sbox_{self._label}{'_r' if self.rev else ''}"


# XOR-key deobfuscation: the target XORs the input with an unknown key of
# period p before the compare. The key cancels in the lag-p stream:
#
#   input   x = "MAGIC_OK" ^ K        lag_p(x) == lag_p("MAGIC_OK")
#   search  lag_p(operand_a) in lag_p(input)  -> offset o
#   key     K = input[o:o+n] ^ operand_a
#   write   operand_b ^ K                    (K extended periodically)
#
# K depends on the input, so this stage runs per call after the cached ones.
_XOR_MAX_PERIOD = 8  # key lengths 1..8 bytes
_XOR_MIN_INVARIANT = 3  # matched lag bytes: 2^-24 false hits per offset


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    """a ^ b for equal lengths (int path: fastest on short operands)."""
    return (_int_from_bytes(a, "big") ^ _int_from_bytes(b, "big")).to_bytes(len(a), "big")


class XorKeyEncoder(Encoder):
    """Input XORed with an unknown repeating key before a compare."""

    def __init__(self, period: int, reverse: bool = False):
        self.period = period
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if self.reverse and cmp_type == "STR":
            return False
        return len(lhs) - self.period >= _XOR_MIN_INVARIANT

    def encode(self, val):
        return [_reverse_if(val, self.reverse)]

    def name(self):
        return f"xor_key_{self.period}_{'r' if self.reverse else 'p'}"


class KeyGroup(Enum):
    """How an unknown periodic key is applied before the compare."""

    XOR = "xor"  # x = v ^ K
    ADD = "add"  # x = v + K (mod 256 per byte): AFL++ rtn "arith", ROT-n, `c - '0'`


class AddKeyEncoder(XorKeyEncoder):
    """Input shifted by an unknown repeating additive key before a compare."""

    group = KeyGroup.ADD

    def name(self):
        return f"add_key_{self.period}_{'r' if self.reverse else 'p'}"


XorKeyEncoder.group = KeyGroup.XOR

_XOR_ENCODERS = tuple(
    XorKeyEncoder(p, rev) for p in range(1, _XOR_MAX_PERIOD + 1) for rev in (False, True)
)
_ADD_ENCODERS = tuple(
    AddKeyEncoder(p, rev) for p in range(1, _XOR_MAX_PERIOD + 1) for rev in (False, True)
)


def _sub_bytes(a: bytes, b: bytes) -> bytes:
    """(a - b) mod 256 per byte, equal lengths."""
    return (np.frombuffer(a, np.uint8) - np.frombuffer(b, np.uint8)).tobytes()


def _add_bytes(a: bytes, b: bytes) -> bytes:
    """(a + b) mod 256 per byte, equal lengths."""
    return (np.frombuffer(a, np.uint8) + np.frombuffer(b, np.uint8)).tobytes()


def _key_lag(group: KeyGroup, a: bytes, p: int) -> bytes:
    """Key-free lag-p stream: the key cancels (XOR: a[i]^a[i+p]; ADD: a[i+p]-a[i])."""
    if group is KeyGroup.XOR:
        return _xor_bytes(a[:-p], a[p:])
    return _sub_bytes(a[p:], a[:-p])


def _key_solve(group: KeyGroup, chunk: bytes, a: bytes) -> bytes:
    """Key that maps operand *a* onto input *chunk*."""
    return _xor_bytes(chunk, a) if group is KeyGroup.XOR else _sub_bytes(chunk, a)


def _key_apply(group: KeyGroup, v: bytes, key: bytes) -> bytes:
    """*v* as the target sees it after the key."""
    return _xor_bytes(v, key) if group is KeyGroup.XOR else _add_bytes(v, key)


class _InputLags:
    """Lag-p streams of the last input; one input serves many pairs.

    Keyed by identity: the held reference keeps the bytes alive, so the id
    cannot be reused. Bounded: one input, <= 2 * _XOR_MAX_PERIOD streams.
    """

    def __init__(self) -> None:
        self._data: bytes | None = None
        self._lags: dict[int, bytes] = {}

    def get(self, data: bytes, p: int, group: KeyGroup = KeyGroup.XOR) -> bytes:
        if data is not self._data:
            self._data = data
            self._lags = {}

        lag = self._lags.get((p, group))
        if lag is None:
            arr = np.frombuffer(data, np.uint8)
            if group is KeyGroup.XOR:
                lag = np.bitwise_xor(arr[:-p], arr[p:]).tobytes()
            else:
                lag = (arr[p:] - arr[:-p]).tobytes()  # uint8 wraps mod 256
            self._lags[(p, group)] = lag
        return lag


_input_lags = _InputLags()


class XorKeyStage(Enum):
    OFF = 0
    ON = 1


def _xor_stage_off(*_args) -> None:
    """Disarmed XOR-key stage."""


# One find per key period per pair (~+27% per call on 4 KiB): armed only
# with --rq-xor-key (Fuzzer construction binds the stage).
_xor_stage = XorKeyStage.OFF
_xor_stage_fn: Callable[..., None] = _xor_stage_off


def set_xor_key_stage(state: XorKeyStage) -> Callable[..., None]:
    """Arm or disarm the XOR-key stage of generate_mutations.

    Returns the stage function now bound, so a Fuzzer that wants instance-
    scoped arming (not overwritten by a later Fuzzer's constructor) can hold
    it and pass it via ``generate_mutations(stages=...)``.
    """
    global _xor_stage, _xor_stage_fn  # noqa: PLW0603
    _xor_stage = state
    _xor_stage_fn = _xor_key_mutations if state is XorKeyStage.ON else _xor_stage_off
    return _xor_stage_fn


class AddKeyStage(Enum):
    OFF = 0
    ON = 1


# Same cost as the XOR stage, so armed only with --rq-add-key.
_add_stage_fn: Callable[..., None] = _xor_stage_off


def set_add_key_stage(state: AddKeyStage) -> Callable[..., None]:
    """Arm or disarm the additive-key stage; see set_xor_key_stage."""
    global _add_stage_fn  # noqa: PLW0603
    _add_stage_fn = _add_key_mutations if state is AddKeyStage.ON else _xor_stage_off
    return _add_stage_fn


# LFSR keystream deobfuscation: the target XORs the input with a scrambler
# keystream S (s_j = XOR s_{j-t}, t in lags) before the compare. The residual
# R(y)_j = y_j ^ XOR y_{j-t} annihilates S, so it cancels like the XOR key's lag:
#
#   input   x = "MAGIC_OK" ^ S        R(x) == R("MAGIC_OK")  (bits j >= L)
#   search  R(operand_a)[e:] in R(input), e = ceil(L/8)  -> offset o
#   key     S = input[o:o+n] ^ operand_a
#   write   operand_b ^ S             (S extended by the recurrence)
#
# The repeating XOR key is the case lags = (8p,). Cost: O(len) per stream.
class BitOrder(Enum):
    """Keystream bit order inside a byte."""

    MSB = "big"
    LSB = "little"


# Scrambler recurrences (ITU-T O.150 PRBS, IEEE 802.11, USB 3). Galois and
# Fibonacci conventions differ by the reciprocal, so each comes in both forms.
_LFSR_POLYS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("prbs7", (6, 7)),  # x^7 + x^6 + 1, SONET
    ("wifi", (4, 7)),  # x^7 + x^4 + 1, 802.11, Bluetooth whitening
    ("prbs9", (5, 9)),
    ("prbs11", (9, 11)),
    ("prbs15", (14, 15)),  # DVB energy dispersal
    ("usb3", (3, 4, 5, 16)),  # x^16 + x^5 + x^4 + x^3 + 1
    ("prbs20", (3, 20)),
    ("prbs23", (18, 23)),
    ("prbs31", (28, 31)),
)
_LFSR_MIN_INVARIANT = 4  # residual bytes: 2^-32 false hits per offset, 36 streams


def _reciprocal(lags: tuple[int, ...]) -> tuple[int, ...]:
    """Lags of the reciprocal polynomial: x^L p(1/x)."""
    width = max(lags)
    return tuple(sorted({width - t for t in lags if t != width} | {width}))


_LFSR_STREAMS: tuple[tuple[str, tuple[int, ...], BitOrder], ...] = tuple(
    (f"{name}{suffix}_{order.name.lower()}", form, order)
    for name, lags in _LFSR_POLYS
    for suffix, form in (("", lags), ("_rcp", _reciprocal(lags)))
    for order in BitOrder
)


def _residual_of(x: int, n: int, lags: tuple[int, ...], order: BitOrder) -> bytes:
    """R of the n-byte stream whose int view (int.from_bytes(.., order.value)) is *x*.

    Bit j of the stream sits at int bit 8n-1-j (MSB) or j (LSB), so "j - t"
    is a right shift (MSB) or a left shift (LSB). Big-int ops beat a numpy
    bit unpack 12x at 64 B, 1.3x at 64 KiB (36 streams, one int per order).
    """
    res = x
    if order is BitOrder.MSB:
        for t in lags:
            res ^= x >> t
        return res.to_bytes(n, "big")

    for t in lags:
        res ^= x << t
    return res.to_bytes(n - (-max(lags) // 8), "little")[:n]


def _lfsr_residual(data: bytes, lags: tuple[int, ...], order: BitOrder) -> bytes:
    """R(data): bit j is data_j ^ XOR data_{j-t}; bits j < L are head garbage."""
    return _residual_of(int.from_bytes(data, order.value), len(data), lags, order)


def _lfsr_extend(key: bytes, lags: tuple[int, ...], order: BitOrder, m: int) -> bytes:
    """First *m* keystream bytes, continuing *key* by the recurrence."""
    if m <= len(key):
        return key[:m]

    bits = np.unpackbits(np.frombuffer(key, np.uint8), bitorder=order.value).tolist()
    # Sequential by nature: each bit depends on the previous L.
    for _ in range(8 * (m - len(key))):
        bit = 0
        for t in lags:
            bit ^= bits[-t]
        bits.append(bit)
    return np.packbits(np.array(bits, np.uint8), bitorder=order.value).tobytes()


# Block extension computes min(lags) bits per numpy step; it beats the bit loop
# only when that block is wide (measured: lag 9 1.2x faster, lag 6 1.3x slower).
_BLOCK_MIN_LAG = 9


def _lfsr_extend_block(key: bytes, lags: tuple[int, ...], order: BitOrder, m: int) -> bytes:
    """_lfsr_extend, min(lags) bits per step (all lags reach behind the block)."""
    if m <= len(key):
        return key[:m]

    need, j = 8 * m, 8 * len(key)
    bits = np.zeros(need, np.uint8)
    bits[:j] = np.unpackbits(np.frombuffer(key, np.uint8), bitorder=order.value)

    step = min(lags)
    while j < need:
        end = min(j + step, need)
        acc = bits[j - lags[0] : end - lags[0]].copy()
        for t in lags[1:]:
            acc ^= bits[j - t : end - t]
        bits[j:end] = acc
        j = end
    return np.packbits(bits, bitorder=order.value).tobytes()


class LfsrKeyEncoder(Encoder):
    """Input XORed with a known-polynomial LFSR keystream before a compare."""

    def __init__(self, name: str, lags: tuple[int, ...], order: BitOrder, reverse: bool = False):
        self.poly = name
        self.lags = lags
        self.order = order
        self.reverse = reverse
        self.head = -(-max(lags) // 8)  # leading bytes whose residual reads outside
        self.extend = _lfsr_extend_block if min(lags) >= _BLOCK_MIN_LAG else _lfsr_extend

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if self.reverse and cmp_type == "STR":
            return False
        return len(lhs) - self.head >= _LFSR_MIN_INVARIANT

    def encode(self, val):
        return [_reverse_if(val, self.reverse)]

    def name(self):
        return f"lfsr_{self.poly}{'_r' if self.reverse else ''}"


_LFSR_ENCODERS = tuple(
    LfsrKeyEncoder(name, lags, order, rev)
    for name, lags, order in _LFSR_STREAMS
    for rev in (False, True)
)


class _InputResiduals:
    """R(input) per stream for the last input; identity-keyed like _InputLags.

    Bounded: one input, <= len(_LFSR_STREAMS) streams.
    """

    def __init__(self) -> None:
        self._data: bytes | None = None
        self._ints: dict[BitOrder, int] = {}
        self._res: dict[str, bytes] = {}

    def get(self, data: bytes, enc: LfsrKeyEncoder) -> bytes:
        if data is not self._data:
            self._data = data
            self._ints = {}
            self._res = {}

        res = self._res.get(enc.poly)
        if res is not None:
            return res

        # One int view per bit order serves all of that order's streams.
        x = self._ints.get(enc.order)
        if x is None:
            x = self._ints[enc.order] = int.from_bytes(data, enc.order.value)
        res = self._res[enc.poly] = _residual_of(x, len(data), enc.lags, enc.order)
        return res


_input_residuals = _InputResiduals()


class LfsrKeyStage(Enum):
    OFF = 0
    ON = 1


# 36 residual streams per new input (~0.3 ms on 4 KiB) plus one find per
# stream per pair (~2 us each on 4 KiB): armed only with --rq-lfsr-key.
_lfsr_stage_fn: Callable[..., None] = _xor_stage_off


def set_lfsr_key_stage(state: LfsrKeyStage) -> Callable[..., None]:
    """Arm or disarm the LFSR-keystream stage; see set_xor_key_stage."""
    global _lfsr_stage_fn  # noqa: PLW0603
    _lfsr_stage_fn = _lfsr_key_mutations if state is LfsrKeyStage.ON else _xor_stage_off
    return _lfsr_stage_fn


# Guessed-key deobfuscation (cryptopals 1.6): the key comes from the input
# itself, not from a compare. A key-cancelling lag gives |K| (2..40), column
# histograms give K (core/xor_period.py); the operand is then searched in the
# decrypted input. Reaches short operands under long keys, which the lag
# stage cannot (it needs |operand| >= |K| + 3):
#
#   input   x = plain ^ K          guess |K|, K from x alone
#   search  op_a in x ^ K          -> offset o
#   write   op_b ^ K[o mod |K|:]   (K extended periodically)
_GUESS_MIN_OPERAND = 4  # 2^-32 false hits per offset under a junk key


def _tile(key: bytes, off: int, m: int) -> bytes:
    """m key bytes starting at input offset *off* (key phase 0 = offset 0)."""
    p = len(key)
    phase = off % p
    return (key * ((phase + m) // p + 1))[phase : phase + m]


class XorGuessEncoder(Encoder):
    """Input XORed with a repeating key guessed from the input itself."""

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    def is_applicable(self, cmp_size, cmp_type, lhs, rhs):  # noqa: ARG002
        if self.reverse and cmp_type == "STR":
            return False
        return len(lhs) >= _GUESS_MIN_OPERAND

    def encode(self, val):
        return [_reverse_if(val, self.reverse)]

    def name(self):
        return f"xor_guess_{'r' if self.reverse else 'p'}"


_GUESS_ENCODERS = (XorGuessEncoder(False), XorGuessEncoder(True))


class _InputKeys:
    """(key, decrypted input) candidates of the last input.

    Keyed by content: a fresh ``bytes(buf)`` per round otherwise reruns the
    ~0.5 ms recovery on unchanged input. Bounded: one input, <= 3 candidates
    (one per _PLAIN_MODES prior in core/xor_period.py).

    ``_keys is None`` marks a claim whose recovery is still running, so a
    concurrent equal-content caller misses and recomputes rather than pair
    another input with stale keys.
    """

    # Serializes claim/publish: get() computes outside the lock and only the
    # owner (``_data is data`` still true) publishes, so data and keys are
    # never paired across different inputs.
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._data: bytes | None = None
        self._keys: tuple[tuple[bytes, bytes], ...] | None = None

    def get(self, data: bytes) -> tuple[tuple[bytes, bytes], ...]:
        with self._lock:
            if self._data is data and self._keys is not None:
                return self._keys
            if self._data is not None and self._keys is not None and self._data == data:
                self._data = data  # adopt: future identity hits on this object
                return self._keys
            self._data = data
            self._keys = None

        # Recovery runs outside the lock (slow: ~0.5 ms on 4 KiB); racing
        # callers each compute their own and only the owner publishes.
        period = guess_period(data)
        keys = recover_keys(data, period) if period else ()
        n = len(data)
        pairs = tuple((k, _xor_bytes(data, _tile(k, 0, n))) for k in keys)
        with self._lock:
            if self._data is data:
                self._keys = pairs
        return pairs


_input_keys = _InputKeys()


class XorGuessStage(Enum):
    OFF = 0
    ON = 1


# Per new input: lag statistics and key alignment on <= 4 KiB; per pair: one
# find per candidate key. Armed only with --rq-xor-guess.
_guess_stage_fn: Callable[..., None] = _xor_stage_off


def set_xor_guess_stage(state: XorGuessStage) -> Callable[..., None]:
    """Arm or disarm the guessed-key stage of generate_mutations.

    Returns the stage function now bound (see set_xor_key_stage for the
    instance-scoped arming rationale).
    """
    global _guess_stage_fn  # noqa: PLW0603
    _guess_stage_fn = _xor_guess_mutations if state is XorGuessStage.ON else _xor_stage_off
    return _guess_stage_fn


# All built-in encoders.
# Mirrors the Encoders list in Redqueen encoding.py lines 235-242.
BUILTIN_ENCODERS: list[Encoder] = []

for bytes_ in (1, 2, 4):
    for rev in (False, True):
        BUILTIN_ENCODERS.append(ZextEncoder(bytes_, rev))
        BUILTIN_ENCODERS.append(SextEncoder(bytes_, rev))

for base_ in (8, 10, 16):
    for sign in (False, True):
        BUILTIN_ENCODERS.append(AsciiEncoder(base_, sign))

for rev in (False, True):
    BUILTIN_ENCODERS.append(PlainEncoder(rev))
    BUILTIN_ENCODERS.append(SplitEncoder(rev))

BUILTIN_ENCODERS.append(CStringEncoder())

# Float compares through strtod (AFL++ cmplog IS_FP).
for style_ in ("r", "g"):
    BUILTIN_ENCODERS.append(FloatAsciiEncoder(style_))

for length in range(4, 16):
    BUILTIN_ENCODERS.append(MemEncoder(length))

for length in range(0, 4):
    BUILTIN_ENCODERS.append(CStrChrEncoder(length))

# Decoder-layer encoders (not in Redqueen).
for flag in (False, True):
    BUILTIN_ENCODERS.append(Base64Encoder(flag))
    BUILTIN_ENCODERS.append(HexEncoder(flag))
    BUILTIN_ENCODERS.append(Utf16Encoder(flag))
    BUILTIN_ENCODERS.append(CaseEncoder(flag))
    BUILTIN_ENCODERS.append(Leb128Encoder(flag))
BUILTIN_ENCODERS.append(Utf16NarrowEncoder())
for rev in (False, True):
    BUILTIN_ENCODERS.append(Crc32Encoder(rev))
for model_ in _CRC_MODELS:
    for rev in (False, True):
        BUILTIN_ENCODERS.append(CrcModelEncoder(model_, rev))
for rev in (False, True):
    BUILTIN_ENCODERS.append(Fnv1aEncoder(rev))
for spec_ in _BYTE_HASHES.values():
    for rev in (False, True):
        BUILTIN_ENCODERS.append(ByteHashEncoder(spec_, rev))
for label_, inv_ in MIXERS.items():
    for rev in (False, True):
        BUILTIN_ENCODERS.append(MixerEncoder(label_, inv_, rev))

MAX_MUTATIONS_PER_PAIR = 256

# Cache of input-independent encoder results for generate_mutations().
# Key: (cmp_size, cmp_type, operand_a, operand_b, hammer).
# Value: {encoder: (pattern_alts, repl_variants | None)} — only the
# applicable encoders appear, and replacement variants are filled in
# lazily on the first call that actually finds the pattern in the input.
# LRU-bounded so stale cmplog pairs age out while hot ones stay.
_RQ_MUTATIONS_CACHE_MAX = 20000
_rq_mutations_cache: LRUCache = LRUCache(_RQ_MUTATIONS_CACHE_MAX)


# Line-code encoders cost one input scan each per cmplog pair, so they are
# armed only with --op-line-code (Fuzzer construction sets the state).
_LINE_ENCODERS = tuple(LineCodeEncoder(c, rev) for c in _LINE_STATELESS for rev in (False, True))


class LineEncoders(Enum):
    OFF = 0
    ON = 1


def set_line_encoders(state: LineEncoders) -> None:
    """Add or remove the line-code encoders; idempotent."""
    armed = _LINE_ENCODERS[0] in BUILTIN_ENCODERS
    if armed == (state is LineEncoders.ON):
        return

    if state is LineEncoders.ON:
        BUILTIN_ENCODERS.extend(_LINE_ENCODERS)
    else:
        BUILTIN_ENCODERS[:] = [e for e in BUILTIN_ENCODERS if e not in _LINE_ENCODERS]
    # Cached pairs hold the old applicable-encoder set.
    _rq_mutations_cache.clear()


def set_sbox_encoders(tables: tuple[tuple[str, bytes], ...] | list[tuple[str, bytes]]) -> None:
    """Arm one ``SboxEncoder`` pair per ``(label, table)``; ``()`` disarms.

    Replaces any tables armed before (--rq-sbox; ``sbox_integrity.byte_tables``).
    """
    BUILTIN_ENCODERS[:] = [e for e in BUILTIN_ENCODERS if not isinstance(e, SboxEncoder)]
    BUILTIN_ENCODERS.extend(SboxEncoder(lb, t, rev) for lb, t in tables for rev in (False, True))
    # Cached pairs hold the old applicable-encoder set.
    _rq_mutations_cache.clear()


def find_offsets(data: bytes, pattern: bytes) -> list[int]:
    """Find all occurrences of *pattern* in *data* (including overlaps)."""
    if not pattern:
        return []
    offsets = []
    _find = data.find
    start = 0
    while True:
        start = _find(pattern, start)
        if start == -1:
            return offsets
        offsets.append(start)
        start += 1


def _applicable_encoders(cmp_size: int, cmp_type: str, operand_a: bytes, operand_b: bytes) -> dict:
    """First touch of a pair: {encoder: (pattern chunks, None)} for applicable encoders."""
    # Evaluate every encoder once. Only the applicable
    # ones are kept — the common case iterates ~10 encoders instead
    # of all 39, with no per-encoder dict lookups on later calls.
    enc_cache = {}
    for enc in BUILTIN_ENCODERS:
        if not enc.is_applicable(cmp_size, cmp_type, operand_a, operand_b):
            continue
        # Encode operand_a to get the pattern chunks to search for.
        # Replacement variants are computed lazily on the first hit:
        # most pairs' patterns never appear in the input, and encoding
        # up to 129 variants is the most expensive step.
        encoded = enc.pattern(operand_a)
        # size()==1 with multiple encode results = alternative single-chunk
        # patterns (FNV-1a has 0-5 preimages).  Multi-chunk encoders
        # (SplitEncoder) keep size()>1 and a single concurrent pattern.
        if enc.size() == 1 and len(encoded) != 1:
            pattern_alts = [tuple([c]) for c in encoded if c]
        else:
            pattern_alts = [tuple(encoded)] if encoded and all(encoded) else []
        enc_cache[enc] = (pattern_alts, None)
    return enc_cache


def generate_mutations(
    operand_a: bytes,
    operand_b: bytes,
    cmp_size: int,
    cmp_type: str,
    input_data: bytes,
    *,
    hammer: bool = False,
    is_hash: Callable | None = None,
    stages: tuple[Callable[..., None], ...] | None = None,
) -> list[tuple[tuple[int, ...], tuple[bytes, ...], Encoder]]:
    """Generate I2S mutations for a single cmplog pair.

    For each applicable encoder, finds occurrences of the encoded form of
    *operand_a* in *input_data*, then generates replacement variants from
    the encoded form of *operand_b*.

    The encoder applicability checks, encoded pattern chunks, and encoded
    replacement variants depend only on the pair — not on *input_data* —
    so they are cached per pair (one lookup per call). Only the offset
    search and permutation loop run per call.

    Args:
        operand_a: The first operand captured from the CMP instruction.
        operand_b: The second operand (the value we want to replace with).
        cmp_size: Comparison width in bits (8, 16, 32, 64, or 512 for strings).
        cmp_type: ``"CMP"``, ``"SUB"``, ``"STR"``, or ``"LEA"``.
        input_data: The current fuzz input for offset search.
        hammer: If True, generate more aggressive +/- offsets (for LEA/SUB).
        stages: Instance-scoped (xor, add, lfsr, guess) stage functions.
            ``None`` (default) uses the module globals, as before.

    Returns:
        List of ``(offset_tuple, replacement_tuple, encoder)`` tuples.
        Each tuple can be applied to the input data.
    """
    # Local bindings for hot path
    _find_offsets = find_offsets
    _get_encoded = _get_encoded_variants
    _product = product
    _cache = _rq_mutations_cache
    MAX = MAX_MUTATIONS_PER_PAIR

    # Pre-allocate mutations list — capped at MAX per encoder × encoder count
    mutations: list[tuple[tuple[int, ...], tuple[bytes, ...], Encoder]] = []
    seen: set[tuple] = set()

    # Hash-like comparisons cannot be cracked by I2S substitution, so the
    # substitution encoders skip them; the exact inverters (CRC, FNV, byte hashes,
    # bijective mixers) are what such a pair is for and still see it. The old
    # blanket ``return`` made any encoder for an 8-byte field unreachable (F1).
    hash_only = is_hash is not None and is_hash(operand_a, operand_b)

    pair_key = (cmp_size, cmp_type, operand_a, operand_b, hammer, hash_only)
    enc_cache = _cache.get(pair_key)
    if enc_cache is None:
        enc_cache = _applicable_encoders(cmp_size, cmp_type, operand_a, operand_b)
        if hash_only:
            enc_cache = {e: v for e, v in enc_cache.items() if e.inverts_hash}
        _cache[pair_key] = enc_cache

    for enc, (pattern_alts, repl_variants) in enc_cache.items():
        count = 0
        for pattern_chunks in pattern_alts:
            if count >= MAX:
                break
            if not pattern_chunks:
                continue

            # Find offsets for each pattern chunk.
            offset_lists = []
            all_found = True
            for chunk in pattern_chunks:
                offsets = _find_offsets(input_data, chunk)
                if not offsets:
                    all_found = False
                    break
                offset_lists.append(offsets)

            if not all_found:
                continue

            if repl_variants is None:
                # Generate replacement variants from operand_b THROUGH the same
                # encoder, only now that the pattern was actually found.
                repl_variants = tuple(_get_encoded(enc, cmp_type, cmp_size, operand_b, hammer))
                enc_cache[enc] = (pattern_alts, repl_variants)

            pattern_key = pattern_chunks

            # Generate up to MAX permutations
            for offset_combo in _product(*offset_lists):
                if count >= MAX:
                    break
                for repl in repl_variants:
                    if pattern_key != repl:
                        if enc.fits_input:
                            repl = enc.fit(repl, offset_combo, input_data)  # noqa: PLW2901
                        k = (offset_combo, repl)
                        if k not in seen:
                            seen.add(k)
                            mutations.append((offset_combo, repl, enc))
                            count += 1

    # Keyed stages: substitution through a key, so hash-like pairs skip them.
    # *stages* overrides the module globals: a second Fuzzer's __init__ used to
    # overwrite them for every earlier instance (PR #565 review), so a caller
    # that needs instance-scoped arming passes its own tuple here. Unbound
    # module globals are looked up at call time, so the default reads the
    # current arming like before.
    if stages is None:
        stages = (_xor_stage_fn, _add_stage_fn, _lfsr_stage_fn, _guess_stage_fn)
    if not hash_only:
        xor_fn, add_fn, lfsr_fn, guess_fn = stages
        xor_fn(operand_a, operand_b, cmp_size, cmp_type, input_data, hammer, seen, mutations)
        add_fn(operand_a, operand_b, cmp_size, cmp_type, input_data, hammer, seen, mutations)
        lfsr_fn(operand_a, operand_b, cmp_size, cmp_type, input_data, hammer, seen, mutations)
        guess_fn(operand_a, operand_b, cmp_size, cmp_type, input_data, hammer, seen, mutations)
    return mutations


_XOR_PAT_CACHE_MAX = 4096
_xor_pat_cache: LRUCache = LRUCache(_XOR_PAT_CACHE_MAX)


def _xor_patterns(
    op_a: bytes, op_b: bytes, cmp_size: int, cmp_type: str, encoders: tuple = _XOR_ENCODERS
) -> tuple:
    """Per-pair (encoder, operand, lag pattern) list; input-independent, cached."""
    pair_key = (op_a, cmp_size, cmp_type, encoders[0].group)
    pats = _xor_pat_cache.get(pair_key)
    if pats is not None:
        return pats

    out = []
    for enc in encoders:
        if not enc.is_applicable(cmp_size, cmp_type, op_a, op_b):
            continue
        # Key-free invariant; a p-periodic operand would match every p-periodic run.
        a = enc.encode(op_a)[0]
        p = enc.period
        pat = _key_lag(enc.group, a, p)
        if any(pat):
            out.append((enc, a, pat))
    pats = tuple(out)
    _xor_pat_cache[pair_key] = pats
    return pats


def _xor_key_mutations(
    op_a: bytes,
    op_b: bytes,
    cmp_size: int,
    cmp_type: str,
    data: bytes,
    hammer: bool,
    seen: set[tuple],
    mutations: list,
) -> None:
    """Append I2S mutations through an unknown repeating XOR key (see XorKeyEncoder)."""
    _keyed_mutations(_XOR_ENCODERS, op_a, op_b, cmp_size, cmp_type, data, hammer, seen, mutations)


def _add_key_mutations(
    op_a: bytes,
    op_b: bytes,
    cmp_size: int,
    cmp_type: str,
    data: bytes,
    hammer: bool,
    seen: set[tuple],
    mutations: list,
) -> None:
    """Append I2S mutations through an unknown repeating additive key (AddKeyEncoder)."""
    _keyed_mutations(_ADD_ENCODERS, op_a, op_b, cmp_size, cmp_type, data, hammer, seen, mutations)


def _keyed_mutations(encoders, op_a, op_b, cmp_size, cmp_type, data, hammer, seen, mutations):
    """Shared body of the keyed stages; *encoders* fixes the key group."""
    n = len(op_a)
    if n > len(data):
        return
    # Identity cache: a mutable buffer could change under the same id.
    if type(data) is not bytes:
        data = bytes(data)

    group = encoders[0].group
    for enc, a, pat in _xor_patterns(op_a, op_b, cmp_size, cmp_type, encoders):
        p = enc.period
        variants = None
        count = 0
        for off in find_offsets(_input_lags.get(data, p, group), pat):
            if count >= MAX_MUTATIONS_PER_PAIR:
                break

            # Key 0 is a plain match: PlainEncoder already wrote it.
            chunk = data[off : off + n]
            key = _key_solve(group, chunk, a)[:p]
            if not any(key):
                continue

            if variants is None:
                variants = _get_encoded_variants(enc, cmp_type, cmp_size, op_b, hammer)
            for (rv,) in variants:
                m = len(rv)
                repl = _key_apply(group, rv, (key * (m // p + 1))[:m])
                k = ((off,), (repl,))
                if repl == chunk or k in seen:
                    continue
                seen.add(k)
                mutations.append(((off,), (repl,), enc))
                count += 1


_lfsr_pat_cache: LRUCache = LRUCache(_XOR_PAT_CACHE_MAX)


def _lfsr_patterns(op_a: bytes, op_b: bytes, cmp_size: int, cmp_type: str) -> tuple:
    """Per-pair (encoder, operand, residual pattern) list; input-independent, cached."""
    pair_key = (op_a, cmp_size, cmp_type)
    pats = _lfsr_pat_cache.get(pair_key)
    if pats is not None:
        return pats

    out = []
    for enc in _LFSR_ENCODERS:
        if not enc.is_applicable(cmp_size, cmp_type, op_a, op_b):
            continue
        a = enc.encode(op_a)[0]
        pat = _lfsr_residual(a, enc.lags, enc.order)[enc.head :]
        # Zero residual: the operand is itself a keystream run, matches every run.
        if any(pat):
            out.append((enc, a, pat))
    pats = tuple(out)
    _lfsr_pat_cache[pair_key] = pats
    return pats


def _lfsr_key_mutations(
    op_a: bytes,
    op_b: bytes,
    cmp_size: int,
    cmp_type: str,
    data: bytes,
    hammer: bool,
    seen: set[tuple],
    mutations: list,
) -> None:
    """Append I2S mutations through an LFSR scrambler keystream (see LfsrKeyEncoder)."""
    n = len(op_a)
    if n > len(data):
        return
    # Identity cache: a mutable buffer could change under the same id.
    if type(data) is not bytes:
        data = bytes(data)

    for enc, a, pat in _lfsr_patterns(op_a, op_b, cmp_size, cmp_type):
        variants = None
        count = 0
        for q in find_offsets(_input_residuals.get(data, enc), pat):
            off = q - enc.head
            if off < 0 or off + n > len(data):
                continue
            if count >= MAX_MUTATIONS_PER_PAIR:
                break

            # Key 0 is a plain match: PlainEncoder already wrote it.
            chunk = data[off : off + n]
            key = _xor_bytes(chunk, a)
            if not any(key):
                continue

            if variants is None:
                variants = _get_encoded_variants(enc, cmp_type, cmp_size, op_b, hammer)
            for (rv,) in variants:
                repl = _xor_bytes(rv, enc.extend(key, enc.lags, enc.order, len(rv)))
                k = ((off,), (repl,))
                if repl == chunk or k in seen:
                    continue
                seen.add(k)
                mutations.append(((off,), (repl,), enc))
                count += 1


def _xor_guess_mutations(
    op_a: bytes,
    op_b: bytes,
    cmp_size: int,
    cmp_type: str,
    data: bytes,
    hammer: bool,
    seen: set[tuple],
    mutations: list,
) -> None:
    """Append I2S mutations through a key guessed from the input (see XorGuessEncoder)."""
    if len(op_a) > len(data):
        return
    # Identity cache: a mutable buffer could change under the same id.
    if type(data) is not bytes:
        data = bytes(data)

    # Applicability first: with only sub-_GUESS_MIN_OPERAND compares there
    # is nothing this stage can emit, so skip the ~0.5 ms key recovery.
    cmp = (cmp_type, cmp_size, hammer)
    encs = [e for e in _GUESS_ENCODERS if e.is_applicable(cmp_size, cmp_type, op_a, op_b)]
    if not encs:
        return

    for enc in encs:
        a = enc.encode(op_a)[0]
        for key, plain in _input_keys.get(data):
            _guess_emit(enc, a, op_b, key, plain, data, cmp, seen, mutations)


def _guess_emit(enc, a, op_b, key, plain, data, cmp, seen, mutations) -> None:
    """Mutations for operand *a* found in the input decrypted by one candidate *key*."""
    cmp_type, cmp_size, hammer = cmp
    n = len(a)
    variants = None
    count = 0
    for off in find_offsets(plain, a):
        if count >= MAX_MUTATIONS_PER_PAIR:
            return
        # Key 0 over the operand is a plain match: PlainEncoder already wrote it.
        if not any(_tile(key, off, n)):
            continue

        if variants is None:
            variants = _get_encoded_variants(enc, cmp_type, cmp_size, op_b, hammer)
        for (rv,) in variants:
            m = len(rv)
            repl = _xor_bytes(rv, _tile(key, off, m))
            k = ((off,), (repl,))
            if repl == data[off : off + m] or k in seen:
                continue
            seen.add(k)
            mutations.append(((off,), (repl,), enc))
            count += 1


def _get_encoded_variants(
    enc: Encoder, cmp_type: str, cmp_size: int, val: bytes, hammer: bool
) -> list[tuple[bytes, ...]]:
    """Generate replacement variants, encoding *val* through *enc*.

    Produces raw value variants first, then encodes each one through *enc*.
    This ensures multi-chunk encoders (like SplitEncoder) produce the same
    number of chunks for both pattern and replacement sides.
    """
    # Local bindings for hot path
    _enc_encode = enc.encode

    # Generate raw value variants into a pre-allocated list
    raw_variants: list[bytes]
    if enc.value_only:
        raw_variants = [val]
    elif cmp_type == "STR":
        raw_variants = [val, val + b"\x00", val + b"\n", b'"' + val + b'"', b"'" + val + b"'"]
    elif cmp_type == "SUB":
        bytes_len = cmp_size // 8
        key = _UNPACK_KEYS.get(bytes_len)
        if key is None:
            raw_variants = [val]
        else:
            padded = val.rjust(bytes_len, b"\x00")
            base_val = _struct_unpack(">" + key, padded)[0]
            max_val = (1 << (8 * bytes_len)) - 1
            # Pre-allocate array for 32 variants (-16 to 15)
            raw_variants = [None] * 32  # type: ignore[list-item]
            for i in range(32):
                raw_variants[i] = _struct_pack(">" + key, (base_val - 16 + i) % (max_val + 1))  # type: ignore[assignment]
    else:
        bytes_len = cmp_size // 8
        key = _UNPACK_KEYS.get(bytes_len)
        if key is None:
            raw_variants = [val]
        else:
            padded = val.rjust(bytes_len, b"\x00")
            base_val = _struct_unpack(">" + key, padded)[0]
            max_val = (1 << (8 * bytes_len)) - 1
            max_offset = 64 if hammer else 1
            # Pre-allocate for val + 2 per offset
            n_variants = 1 + 2 * max_offset
            raw_variants = [None] * n_variants  # type: ignore[list-item]
            raw_variants[0] = val  # type: ignore[assignment]
            for i in range(1, max_offset + 1):
                idx = 1 + 2 * (i - 1)
                raw_variants[idx] = _struct_pack(">" + key, (base_val + i) % (max_val + 1))  # type: ignore[assignment]
                raw_variants[idx + 1] = _struct_pack(">" + key, (base_val - i) % (max_val + 1))  # type: ignore[assignment]

    # Encode each raw variant through the encoder and deduplicate.
    # size()==1 with multiple encode results = alternative single-chunk
    # replacements (FNV-1a preimages), not concurrent multi-chunk.
    seen: set[tuple] = set()
    result: list[tuple[bytes, ...]] = []
    multi_alt = enc.size() == 1
    for rv in raw_variants:
        parts = _enc_encode(rv)
        if multi_alt and len(parts) != 1:
            for p in parts:
                if not p:
                    continue
                encoded = (p,)
                if encoded not in seen:
                    seen.add(encoded)
                    result.append(encoded)
        else:
            if not parts or any(not p for p in parts):
                continue
            encoded = tuple(parts)
            if encoded not in seen:
                seen.add(encoded)
                result.append(encoded)
    return result


def encoders_summary() -> list[dict]:
    """Return a human-readable list of all registered encoders."""
    return [{"name": e.name(), "desc": e.description(), "size": e.size()} for e in BUILTIN_ENCODERS]
