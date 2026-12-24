"""Skipjack block cipher (NSA, declassified 1998).

64-bit block, 80-bit key, 32 rounds on four 16-bit words. Two stepping rules
alternate every 8 rounds: A for steps 1-8 and 17-24, B for steps 9-16 and
25-32. The key-dependent permutation G is a four-round Feistel on the first
word, driven by the fixed 256-byte F-table and four key bytes per step (the
10-byte key repeated periodically).

Spec: "SKIPJACK and KEA Algorithm Specifications", Version 2.0, 29 May 1998
(NIST/NSA), section II.B and Annex A.

Useful as a keyed, length-preserving bijection for mutation operators
(``skipjack_scramble``), like ``core/feistel.py``.
"""

from __future__ import annotations

import random

from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

BLOCK_SIZE = 8
KEY_SIZE = 10
ROUNDS = 32

_ROUNDS_PER_RULE = 8
_BYTES_PER_WORD = 2

# Step -> offset in the doubled key, and which stepping rule applies.
_G_BASE = tuple((4 * step) % KEY_SIZE for step in range(ROUNDS))
_RULE_A = tuple((step // _ROUNDS_PER_RULE) % 2 == 0 for step in range(ROUNDS))

# Published F-table: a permutation of V8. High nibble indexes the row.
F_TABLE = bytes(
    [
        0xA3,
        0xD7,
        0x09,
        0x83,
        0xF8,
        0x48,
        0xF6,
        0xF4,
        0xB3,
        0x21,
        0x15,
        0x78,
        0x99,
        0xB1,
        0xAF,
        0xF9,
        0xE7,
        0x2D,
        0x4D,
        0x8A,
        0xCE,
        0x4C,
        0xCA,
        0x2E,
        0x52,
        0x95,
        0xD9,
        0x1E,
        0x4E,
        0x38,
        0x44,
        0x28,
        0x0A,
        0xDF,
        0x02,
        0xA0,
        0x17,
        0xF1,
        0x60,
        0x68,
        0x12,
        0xB7,
        0x7A,
        0xC3,
        0xE9,
        0xFA,
        0x3D,
        0x53,
        0x96,
        0x84,
        0x6B,
        0xBA,
        0xF2,
        0x63,
        0x9A,
        0x19,
        0x7C,
        0xAE,
        0xE5,
        0xF5,
        0xF7,
        0x16,
        0x6A,
        0xA2,
        0x39,
        0xB6,
        0x7B,
        0x0F,
        0xC1,
        0x93,
        0x81,
        0x1B,
        0xEE,
        0xB4,
        0x1A,
        0xEA,
        0xD0,
        0x91,
        0x2F,
        0xB8,
        0x55,
        0xB9,
        0xDA,
        0x85,
        0x3F,
        0x41,
        0xBF,
        0xE0,
        0x5A,
        0x58,
        0x80,
        0x5F,
        0x66,
        0x0B,
        0xD8,
        0x90,
        0x35,
        0xD5,
        0xC0,
        0xA7,
        0x33,
        0x06,
        0x65,
        0x69,
        0x45,
        0x00,
        0x94,
        0x56,
        0x6D,
        0x98,
        0x9B,
        0x76,
        0x97,
        0xFC,
        0xB2,
        0xC2,
        0xB0,
        0xFE,
        0xDB,
        0x20,
        0xE1,
        0xEB,
        0xD6,
        0xE4,
        0xDD,
        0x47,
        0x4A,
        0x1D,
        0x42,
        0xED,
        0x9E,
        0x6E,
        0x49,
        0x3C,
        0xCD,
        0x43,
        0x27,
        0xD2,
        0x07,
        0xD4,
        0xDE,
        0xC7,
        0x67,
        0x18,
        0x89,
        0xCB,
        0x30,
        0x1F,
        0x8D,
        0xC6,
        0x8F,
        0xAA,
        0xC8,
        0x74,
        0xDC,
        0xC9,
        0x5D,
        0x5C,
        0x31,
        0xA4,
        0x70,
        0x88,
        0x61,
        0x2C,
        0x9F,
        0x0D,
        0x2B,
        0x87,
        0x50,
        0x82,
        0x54,
        0x64,
        0x26,
        0x7D,
        0x03,
        0x40,
        0x34,
        0x4B,
        0x1C,
        0x73,
        0xD1,
        0xC4,
        0xFD,
        0x3B,
        0xCC,
        0xFB,
        0x7F,
        0xAB,
        0xE6,
        0x3E,
        0x5B,
        0xA5,
        0xAD,
        0x04,
        0x23,
        0x9C,
        0x14,
        0x51,
        0x22,
        0xF0,
        0x29,
        0x79,
        0x71,
        0x7E,
        0xFF,
        0x8C,
        0x0E,
        0xE2,
        0x0C,
        0xEF,
        0xBC,
        0x72,
        0x75,
        0x6F,
        0x37,
        0xA1,
        0xEC,
        0xD3,
        0x8E,
        0x62,
        0x8B,
        0x86,
        0x10,
        0xE8,
        0x08,
        0x77,
        0x11,
        0xBE,
        0x92,
        0x4F,
        0x24,
        0xC5,
        0x32,
        0x36,
        0x9D,
        0xCF,
        0xF3,
        0xA6,
        0xBB,
        0xAC,
        0x5E,
        0x6C,
        0xA9,
        0x13,
        0x57,
        0x25,
        0xB5,
        0xE3,
        0xBD,
        0xA8,
        0x3A,
        0x01,
        0x05,
        0x59,
        0x2A,
        0x46,
    ]
)


def _check_key(key: bytes) -> bytes:
    raw = bytes(key)
    if len(raw) != KEY_SIZE:
        raise ValueError(f"key must be {KEY_SIZE} bytes, got {len(raw)}")
    return raw


def _resolve_block_key(block: bytes, key: bytes) -> tuple[bytes, bytes]:
    """Validate a block and key.

    The block is 8 bytes and the key 10, so either argument order is
    unambiguous and accepted; the NIST pseudo-code writes the key first while
    this module mirrors ``feistel_encrypt(block, keys)``.
    """
    raw_block, raw_key = bytes(block), bytes(key)
    if len(raw_block) == KEY_SIZE and len(raw_key) == BLOCK_SIZE:
        raw_block, raw_key = raw_key, raw_block
    if len(raw_block) != BLOCK_SIZE:
        raise ValueError(f"block must be {BLOCK_SIZE} bytes, got {len(raw_block)}")
    if len(raw_key) != KEY_SIZE:
        raise ValueError(f"key must be {KEY_SIZE} bytes, got {len(raw_key)}")
    return raw_block, raw_key


def _g(word: int, base: int, key2: bytes) -> int:
    """Four-round Feistel G on a 16-bit word; *key2* is the doubled key."""
    hi = word >> 8
    lo = word & 0xFF
    for i in range(4):
        cv = key2[base + i]
        hi, lo = lo, hi ^ F_TABLE[lo ^ cv]
    return (hi << 8) | lo


def g(word: int, step: int, key: bytes) -> int:
    """Key-dependent permutation G at 0-based *step* (0..31)."""
    raw_key = _check_key(key)
    return _g(word, _G_BASE[step], raw_key + raw_key)


def _g_inv(word: int, base: int, key2: bytes) -> int:
    """Inverse of :func:`_g`."""
    hi = word >> 8
    lo = word & 0xFF
    for i in range(3, -1, -1):
        cv = key2[base + i]
        hi, lo = lo ^ F_TABLE[hi ^ cv], hi
    return (hi << 8) | lo


def g_inv(word: int, step: int, key: bytes) -> int:
    """Inverse of :func:`g` at 0-based *step* (0..31)."""
    raw_key = _check_key(key)
    return _g_inv(word, _G_BASE[step], raw_key + raw_key)


def _words(block: bytes) -> tuple[int, int, int, int]:
    w = [
        int.from_bytes(block[i : i + _BYTES_PER_WORD], "big")
        for i in range(0, BLOCK_SIZE, _BYTES_PER_WORD)
    ]
    return w[0], w[1], w[2], w[3]


def _block(w1: int, w2: int, w3: int, w4: int) -> bytes:
    return b"".join(word.to_bytes(_BYTES_PER_WORD, "big") for word in (w1, w2, w3, w4))


def skipjack_encrypt(block: bytes, key: bytes) -> bytes:
    """Encrypt one 8-byte block with a 10-byte key.

    Raises:
        ValueError: The block or key has the wrong length.
    """
    raw_block, raw_key = _resolve_block_key(block, key)
    key2 = raw_key + raw_key
    w1, w2, w3, w4 = _words(raw_block)

    for step in range(ROUNDS):
        t = _g(w1, _G_BASE[step], key2)
        counter = step + 1
        if _RULE_A[step]:
            w1, w2, w3, w4 = t ^ w4 ^ counter, t, w2, w3
        else:
            w1, w2, w3, w4 = w4, t, w1 ^ w2 ^ counter, w3

    return _block(w1, w2, w3, w4)


def skipjack_decrypt(block: bytes, key: bytes) -> bytes:
    """Decrypt one 8-byte block previously produced by :func:`skipjack_encrypt`.

    Raises:
        ValueError: The block or key has the wrong length.
    """
    raw_block, raw_key = _resolve_block_key(block, key)
    key2 = raw_key + raw_key
    w1, w2, w3, w4 = _words(raw_block)

    for step in range(ROUNDS - 1, -1, -1):
        counter = step + 1
        if _RULE_A[step]:
            w1, w2, w3, w4 = _g_inv(w2, _G_BASE[step], key2), w3, w4, w1 ^ w2 ^ counter
        else:
            old_w1 = _g_inv(w2, _G_BASE[step], key2)
            w1, w2, w3, w4 = old_w1, w3 ^ old_w1 ^ counter, w4, w1

    return _block(w1, w2, w3, w4)


def encrypt_block(key: bytes, block: bytes) -> bytes:
    """Encrypt one block with the specification's key-first argument order."""
    return skipjack_encrypt(block, key)


def decrypt_block(key: bytes, block: bytes) -> bytes:
    """Decrypt one block with the specification's key-first argument order."""
    return skipjack_decrypt(block, key)


def skipjack_permute(data: bytes, key: bytes) -> bytes:
    """Encrypt successive 8-byte blocks; trailing bytes are left unchanged."""
    raw_key = _check_key(key)
    raw = bytes(data)
    end = len(raw) - (len(raw) % BLOCK_SIZE)
    out = bytearray()
    for i in range(0, end, BLOCK_SIZE):
        out.extend(skipjack_encrypt(raw[i : i + BLOCK_SIZE], raw_key))
    out.extend(raw[end:])
    return bytes(out)


def skipjack_unpermute(data: bytes, key: bytes) -> bytes:
    """Inverse of :func:`skipjack_permute`."""
    raw_key = _check_key(key)
    raw = bytes(data)
    end = len(raw) - (len(raw) % BLOCK_SIZE)
    out = bytearray()
    for i in range(0, end, BLOCK_SIZE):
        out.extend(skipjack_decrypt(raw[i : i + BLOCK_SIZE], raw_key))
    out.extend(raw[end:])
    return bytes(out)


def skipjack_scramble(data: bytes, rng: RandPool | random.Random | None = None) -> bytes:
    """Mutation-operator entry point: keyed, length-preserving byte scramble.

    Draws a fresh 80-bit key from *rng* (a ``RandPool`` or stdlib
    ``random.Random``; falls back to the shared default ``RandPool``) and
    encrypts every complete 8-byte block. Trailing bytes and inputs shorter
    than one block are returned unchanged.
    """
    if len(data) < BLOCK_SIZE:
        return bytes(data)
    r = rng if rng is not None else get_default_rand_pool()
    key = bytes(r.randint(0, 0xFF) for _ in range(KEY_SIZE))
    return skipjack_permute(data, key)
