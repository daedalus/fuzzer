"""Header edits for the binary surfaces of ``openssl_read.c``.

Byte 0 picks the surface, the next few bytes pick the configuration:

    80 | proto cert ciphers group flags ech rsv | (flight off16 xor)*
    81 | kind index flags | data            kind 3: KDF name + key:value lines
    84 | kem kdf aead | plaintext
    9b | key type

The target reduces each field modulo its table size, so a random byte lands
on a random entry but adjacent bytes get hit just as often. Here the edits
stay on the fields, plus the two payloads with a grammar: in-flight
corruption tuples and KDF parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

SELECTOR_BASE = 0x80  # g_binary[data[0] & 0x7f]

TLS_LOOP, SYM = 0x80, 0x81
_KDF_KIND = 3

# Selector -> table size of each header byte (256: any value is meaningful).
# 0x89 (bignum) stays out: a PNG starts with it.
FIELDS: dict[int, tuple[int, ...]] = {
    TLS_LOOP: (8, 4, 17, 12, 256, 4, 1),  # proto cert ciphers group flags ech reserved
    SYM: (4, 256, 256),  # kind index flags
    0x82: (90,),  # curve
    0x84: (5, 3, 3),  # hpke: kem kdf aead
    0x85: (16,),  # drbg: type, bit 3 = parameters
    0x8D: (6,),  # ml_dsa operation
    0x8E: (6,),  # ml_kem operation
    0x8F: (4,),  # slh_dsa operation
    0x91: (10,),  # provider operation
    0x9A: (9, 32),  # quic_loop: streams, ops
    0x9B: (26,),  # keygen type
    0x9C: (4,),  # http flags
}

# Selector -> (header byte that is a bit set, bits used).
FLAGS = {TLS_LOOP: (4, 8), SYM: (2, 3), 0x9A: (1, 5)}

# Corruption tuple: which flight, 16-bit offset, XOR mask (0 = no change).
_TUPLE = 4
_MAX_TUPLES = 8
_FLIGHTS = 12
_HEAD_BYTES = 128  # record, handshake and hello headers live here
XORS = (0x01, 0x02, 0x04, 0x80, 0x7F, 0xFF)

# KDF parameter lines, evpkdf_*.txt spelling. Costs stay under the target's
# caps (MAX_KDF_ITER, MAX_SCRYPT_N): past them the derive is skipped.
KDF_LINES = (
    b"digest:SHA256", b"digest:SHA3-512", b"digest:MD5", b"digest:SHAKE256", b"digest:NULL",
    b"digest:NOPE", b"mac:HMAC", b"mac:KMAC128", b"mac:POLY1305", b"mac:CMAC",
    b"cipher:AES-128-CBC", b"cipher:DES-EDE3-CBC", b"cipher:AES-256-GCM", b"cipher:NULL",
    b"mode:EXTRACT_ONLY", b"mode:EXPAND_ONLY", b"mode:EXTRACT_AND_EXPAND", b"mode:FEEDBACK",
    b"mode:COUNTER", b"mode:9",
    b"iter:0", b"iter:1", b"iter:4096", b"iter:-1", b"pkcs5:1", b"pkcs5:0",
    b"n:0", b"n:1", b"n:3", b"n:16", b"n:1024", b"r:0", b"r:8", b"p:0", b"p:8",
    b"maxmem_bytes:1", b"lanes:0", b"lanes:4", b"threads:0", b"memcost:0", b"memcost:32",
    b"hexkey:", b"hexkey:00", b"hexpass:", b"hexsalt:", b"hexsalt:0", b"hexsecret:",
    b"hexinfo:" + b"61" * 1100, b"hexseed:" + b"00" * 64, b"hexdata:",
    b"cekalg:id-aes128-wrap", b"cekalg:NOPE", b"id:1", b"id:3", b"id:9",
    b"type:A", b"type:F", b"type:Z", b"use-l:0", b"use-separator:0", b"r:32", b"r:7",
    b"prefix:tls13 ", b"label:x", b"propq:none",
)  # fmt: skip


def sniff_ossl_surface(data: bytes) -> bool:
    """True for a known selector whose header fields are all in range."""
    sizes = FIELDS.get(data[0]) if data else None
    if sizes is None or len(data) <= len(sizes):
        return False
    return all(b < size for b, size in zip(data[1:], sizes, strict=False))


def _set_field(buf: bytearray, sizes: tuple[int, ...], rng: Any) -> None:
    """One field := another entry of its table."""
    movable = [i for i, size in enumerate(sizes) if size > 1]
    i = rng.choice(movable)
    step = rng.randint(1, sizes[i] - 1)
    buf[1 + i] = (buf[1 + i] % sizes[i] + step) % sizes[i]


def _field(data: bytes, sizes: tuple[int, ...], rng: Any) -> bytes | None:
    buf = bytearray(data)
    _set_field(buf, sizes, rng)
    return bytes(buf)


def _two_fields(data: bytes, sizes: tuple[int, ...], rng: Any) -> bytes | None:
    """Two draws: protocol and cipher list have to change together."""
    buf = bytearray(data)
    _set_field(buf, sizes, rng)
    _set_field(buf, sizes, rng)
    return bytes(buf)


def _flag(data: bytes, _sizes: tuple[int, ...], rng: Any) -> bytes | None:
    """Toggle one bit of the flag byte."""
    i, bits = FLAGS[data[0]]
    buf = bytearray(data)
    buf[1 + i] ^= 1 << rng.randint(0, bits - 1)
    return bytes(buf)


def _tamper(data: bytes, sizes: tuple[int, ...], rng: Any) -> bytes | None:
    """tls_loop: write one corruption tuple, or clear them all when full."""
    head = 1 + len(sizes)
    used = (len(data) - head) // _TUPLE
    if used >= _MAX_TUPLES:
        return data[:head]

    offset = rng.randint(0, _HEAD_BYTES - 1).to_bytes(2, "big")
    new: bytes = bytes((rng.randint(0, _FLIGHTS - 1),)) + offset + bytes((rng.choice(XORS),))
    slot = head + rng.randint(0, used) * _TUPLE
    return data[:slot] + new + data[slot + _TUPLE :]


def _kdf_line(data: bytes, sizes: tuple[int, ...], rng: Any) -> bytes | None:
    """sym, kind 3: replace the line with the same key, else append."""
    head = 1 + len(sizes)
    line: bytes = rng.choice(KDF_LINES)
    key = line[: line.index(b":") + 1]

    lines = data[head:].rstrip(b"\n").split(b"\n")
    at = next((i for i, old in enumerate(lines) if old.startswith(key)), len(lines))
    lines[at : at + 1] = [line]
    return data[:head] + b"\n".join(lines)


_HEADER_MODES = (_field, _two_fields, _flag)
_Mode = Callable[[bytes, tuple[int, ...], Any], bytes | None]


def modes_for(data: bytes) -> tuple[_Mode, ...]:
    """Edits that apply to *data*'s surface."""
    if data[0] == TLS_LOOP:
        return (*_HEADER_MODES, _tamper, _tamper)
    if data[0] == SYM and data[1] % FIELDS[SYM][0] == _KDF_KIND:
        return (_kdf_line, _kdf_line, _field)
    if data[0] in FLAGS:
        return _HEADER_MODES
    return (_field,)


def ossl_surface_mutate(data: bytes, rng: Any, max_len: int) -> bytes | None:
    """Apply one configuration edit; None when *data* is no known surface."""
    sizes = FIELDS.get(data[0]) if data else None
    if sizes is None or not len(sizes) < len(data) <= max_len:
        return None

    out = rng.choice(modes_for(data))(data, sizes, rng)
    return out if out is not None and out != data and len(out) <= max_len else None
