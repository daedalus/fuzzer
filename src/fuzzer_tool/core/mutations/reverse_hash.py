"""Closed-form single-round SHA-256 inversion (``--rhx-round``/``--rhx-target-word``).

A target that compares a mid-round SHA-256 working register against a fixed
constant -- exposed via cmplog as a direct comparison, not just the final
digest -- can be solved exactly instead of through SMT. Round ``t``'s ``a``
register is::

    a' = (h + BSIG1(e) + Ch(e,f,g) + K[t] + w[t]) + (BSIG0(a) + Maj(a,b,c))

and every term except ``w[t]`` is already fixed by the message's earlier,
unmutated words, so ``w[t]`` is one subtraction away. This is the forward
round's own algebra solved for its one free term -- the same relation an
exact round-level reverser uses to walk backward from the output, here
solved for the message word instead of for the prior registers.

Scope, deliberately narrow:

- SHA-256 only (MD5/SHA-1 round algebra differs; not ported).
- Single block: the message must be <= 55 bytes before padding.
- ``round_index`` in 0..15: those are the only schedule words that map
  directly onto message bytes. ``w[16:64]`` are derived from the schedule
  recurrence and cannot be set independently without invalidating it --
  "inverting" a later round would require solving that recurrence too,
  which this does not attempt. Combined with the 55-byte message cap,
  ``round_index`` in 13..15 (needing bytes 56..63, inside the padding) is
  structurally unreachable and always declines -- not a bug.
- The digest must be the last ``digest_len`` bytes of the buffer (no
  trailing bytes after it), matching the common seed layout.

This does *not* invert a digest into an unknown message (that is the
preimage problem SHA-256 is designed to resist, and is why the uploaded
Z3 encoding did not finish on 32 unknown bits). It only recovers the one
message word that is genuinely still free once every earlier word and the
target register value are fixed.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import cast

MASK = 0xFFFFFFFF
BLOCK = 64
#: w[0..15] map directly onto block bytes; w[16:] are derived from the
#: schedule recurrence and are out of scope (see module docstring).
DIRECT_WORDS = 16
#: Longest message this operator will touch (block minus 0x80 + 8-byte length).
MAX_MESSAGE_LEN = 55

IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

K = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
)


# hash_len_ext._Algo.compress is typed ``object``: (state, block) -> state.
_Compress = Callable[[tuple[int, ...], bytes], tuple[int, ...]]


def _ror(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & MASK


def _ch(x: int, y: int, z: int) -> int:
    return (x & y) ^ (~x & z)


def _maj(x: int, y: int, z: int) -> int:
    return (x & y) ^ (x & z) ^ (y & z)


def _bsig0(x: int) -> int:
    return _ror(x, 2) ^ _ror(x, 13) ^ _ror(x, 22)


def _bsig1(x: int) -> int:
    return _ror(x, 6) ^ _ror(x, 11) ^ _ror(x, 25)


def _round_forward(state: tuple[int, ...], wt: int, kt: int) -> tuple[int, ...]:
    a, b, c, d, e, f, g, h = state
    t1 = (h + _bsig1(e) + _ch(e, f, g) + kt + wt) & MASK
    t2 = (_bsig0(a) + _maj(a, b, c)) & MASK
    return ((t1 + t2) & MASK, a, b, c, (d + t1) & MASK, e, f, g)


def _state_before_round(block: bytes, round_index: int) -> tuple[int, ...]:
    """Working state entering ``round_index``, from IV and the block's own w[:round_index]."""
    w = struct.unpack(">16I", block[:64])
    state: tuple[int, ...] = IV
    for i in range(round_index):
        state = _round_forward(state, w[i], K[i])
    return state


def solve_round_word(block: bytes, round_index: int, target_a: int) -> int:
    """The ``w[round_index]`` that makes round ``round_index``'s output register ``a`` equal ``target_a``.

    ``block``'s own word at ``round_index`` is ignored; every earlier word is
    used as-is to compute the state entering that round.
    """
    if not (0 <= round_index < DIRECT_WORDS):
        raise ValueError(f"round_index must be in 0..{DIRECT_WORDS - 1}, got {round_index}")
    a, b, c, d, e, f, g, h = _state_before_round(block, round_index)
    t2 = (_bsig0(a) + _maj(a, b, c)) & MASK
    t1 = (target_a - t2) & MASK
    return (t1 - h - _bsig1(e) - _ch(e, f, g) - K[round_index]) & MASK


def reverse_hash(
    data: bytes,
    round_index: int,
    target_word: int,
    digest_at: int | None = None,
) -> bytes | None:
    """Rewrite one directly-addressable message word and recompute the digest.

    Args:
        data: Seed laid out as a <= 55 byte message followed by its SHA-256
            digest (same convention as ``hash_len_ext``).
        round_index: Which schedule word to rewrite; must be in 0..15.
        target_word: Target value (masked to 32 bits) for round
            ``round_index``'s output ``a`` register.
        digest_at: Digest offset; negative counts from the end (default:
            the last 32 bytes). Must place the digest at the very end of
            ``data`` (see module docstring).

    Returns:
        New buffer with the word rewritten and the digest fixed up to
        match, or None when any precondition is not met.
    """
    from fuzzer_tool.core.mutations.hash_len_ext import _algo, digest_start, md_pad  # noqa: PLC0415

    if not (0 <= round_index < DIRECT_WORDS):
        return None
    algo = _algo("sha256")
    size = algo.digest_len
    at = digest_at if digest_at is not None else -size
    start = digest_start("sha256", len(data), at)
    if start is None or start + size != len(data):
        return None  # digest must be the trailing `size` bytes; see module docstring
    msg = data[:start]
    needed = 4 * round_index + 4
    if needed > len(msg) or len(msg) > MAX_MESSAGE_LEN:
        return None

    block = msg + md_pad("sha256", len(msg))
    if len(block) != BLOCK:
        return None
    new_word = solve_round_word(block, round_index, target_word & MASK)

    offset = 4 * round_index
    new_msg = msg[:offset] + struct.pack(">I", new_word) + msg[offset + 4 :]
    new_block = new_msg + md_pad("sha256", len(new_msg))
    compress = cast(_Compress, algo.compress)
    new_digest = struct.pack(">8I", *compress(IV, new_block))
    return new_msg + new_digest
