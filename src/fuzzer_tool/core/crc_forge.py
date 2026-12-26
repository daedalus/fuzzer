"""CRC-32 forging: change chosen bits so a buffer gets a chosen CRC-32.

CRC-32 is affine over GF(2): each flipped bit XORs a fixed pattern into the
result. So 32 or more free bits, wherever they lie, solve for any target::

    [ .......... | window: e = edited, f = free bits | ... tail ... ] -> crc
                     diff at window end <--- unshift --- crc ^ target

Everything is solved at the end of a small window; ``unshift`` moves the CRC
difference back over the tail in O(log n), so only the two whole-buffer CRCs
grow with the input.

The ``crc_forge`` operator (``--op-crc-forge``) uses it where the CRC cannot
be rewritten, i.e. ``crc32(input) == CONST`` (``checksum_sites`` covers fields
stored in the input). Text windows free only low bits, so text stays text.

Solver idea from die2rom ``repair.py`` (``bit_effects`` / ``_reduce``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cache
from typing import Literal

from fuzzer_tool.core.crc32 import crc32_ieee
from fuzzer_tool.core.derived_fit import Gf2Affine, solve_gf2
from fuzzer_tool.core.rand_pool import RandPool

# Reflected CRC-32 polynomial; bit 31 is x^0, bit 30 is x^1.
_POLY = 0xEDB88320
_ONE = 1 << 31
_X = 1 << 30
# Multiplicative order of x modulo the (primitive) CRC-32 polynomial.
_ORDER = (1 << 32) - 1

CRC_BYTES = 4
_ORDERS: tuple[Literal["little", "big"], ...] = ("little", "big")
WINDOW = 64
MIN_LEN = 16
MAX_EDITS = 4

# Free bytes per window: 24 x 3 bits for text, 8 x 8 bits otherwise. Both
# leave a margin over the 32 equations.
_TEXT_FREE = 24
_BIN_FREE = 8

# Printable ASCII. Flipping the low 3 bits stays inside a block of 8, and
# every block of 0x20..0x77 is printable (0x78..0x7F holds DEL).
_PRINT_LO, _PRINT_HI = 0x20, 0x7E
_PRINT_SPAN = _PRINT_HI - _PRINT_LO + 1
_LOW3_HI = 0x77
_LOW3 = range(3)
_ALL8 = range(8)


def _mul(a: int, b: int) -> int:
    """a * b modulo the CRC-32 polynomial, reflected."""
    out = 0
    while a:
        if a & _ONE:
            out ^= b
        a = (a << 1) & 0xFFFFFFFF
        b = (b >> 1) ^ (_POLY if b & 1 else 0)
    return out


@cache
def _x_squares() -> tuple[int, ...]:
    """x^(2^k) for k = 0..31."""
    powers = [_X]
    for _ in range(31):
        powers.append(_mul(powers[-1], powers[-1]))
    return tuple(powers)


def unshift(diff: int, tail: int) -> int:
    """CRC difference *tail* bytes earlier: undoes appending *tail* bytes.

    Appending a byte multiplies the difference by x^8, so this multiplies
    by x^(-8 * tail).
    """
    exponent = -8 * tail % _ORDER
    for square in _x_squares():
        if not exponent:
            break
        if exponent & 1:
            diff = _mul(square, diff)
        exponent >>= 1
    return diff


def forge(data: bytes, target: int, start: int, width: int, free: Sequence[int]) -> bytes | None:
    """*data* with CRC-32 *target*, changing only *free* bits of one window.

    Args:
        data: Input bytes.
        target: CRC-32 to reach.
        start: Window offset.
        width: Window length in bytes.
        free: Bits that may flip, as ``8 * byte + bit`` relative to *start*.

    Returns:
        The forged bytes, same length, or None when the free bits cannot
        reach *target*.
    """
    end = start + width
    need = unshift(crc32_ieee(data) ^ target, len(data) - end)

    # Column i: what free bit i alone does to the CRC at the window's end.
    zero = crc32_ieee(bytes(width))
    cols = tuple(crc32_ieee((1 << bit).to_bytes(width, "little")) ^ zero for bit in free)
    flips = solve_gf2(Gf2Affine(cols, 0, 0), need)
    if flips is None:
        return None

    mask = sum(1 << bit for i, bit in enumerate(free) if flips >> i & 1)
    block = int.from_bytes(data[start:end], "little") ^ mask
    return data[:start] + block.to_bytes(width, "little") + data[end:]


def _is_print(c: int) -> bool:
    return _PRINT_LO <= c <= _PRINT_HI


def _free_bits(window: bytes, text: bool, taken: set[int], rng: RandPool) -> list[int]:
    """Random free bits of *window*, outside the *taken* bytes."""
    spots = [i for i, c in enumerate(window) if i not in taken and (not text or c <= _LOW3_HI)]
    picked = rng.sample(spots, _TEXT_FREE if text else _BIN_FREE)
    return [8 * i + b for i in picked for b in (_LOW3 if text else _ALL8)]


def _edit(window: bytes, text: bool, rng: RandPool) -> tuple[bytes, set[int]]:
    """Change 1..MAX_EDITS bytes; every picked byte gets another value."""
    out = bytearray(window)
    spots = rng.sample(range(len(window)), rng.randint(1, MAX_EDITS))
    for i in spots:
        if text:
            step = rng.randint(1, _PRINT_SPAN - 1)
            out[i] = _PRINT_LO + (out[i] - _PRINT_LO + step) % _PRINT_SPAN
            continue
        out[i] ^= rng.randint(1, 0xFF)
    return bytes(out), set(spots)


def _wanted(parent: bytes, pairs: Iterable[tuple[bytes, bytes]]) -> list[int]:
    """Constants cmplog saw the parent's CRC-32 compared with."""
    crc = crc32_ieee(parent)
    orders = {crc.to_bytes(CRC_BYTES, order): order for order in _ORDERS}
    found = []
    for a, b in pairs:
        if len(a) != CRC_BYTES or len(b) != CRC_BYTES or a == b:
            continue
        for seen, const in ((a, b), (b, a)):
            order = orders.get(seen)
            if order is not None:
                found.append(int.from_bytes(const, order))
    return found


def crc_forge(
    data: bytes, parent: bytes, at: int, pairs: Iterable[tuple[bytes, bytes]], rng: RandPool
) -> bytes | None:
    """Solve ``crc32(input) == CONST``, or edit *data* and keep the parent's CRC.

    Args:
        data: Buffer to change, possibly already mutated.
        parent: Seed it came from; its CRC-32 is kept when no constant is known.
        at: Offset to put the window around.
        pairs: cmplog operand pairs.
        rng: Draw source, required.

    Returns:
        Bytes of the same length as *data*, or None when there is no solution.
    """
    n = len(data)
    if n < MIN_LEN:
        return None

    width = min(n, WINDOW)
    start = min(max(0, at - width // 2), n - width)
    window = data[start : start + width]
    text = all(map(_is_print, window))

    # A known constant is solved as is; an edit would only add noise.
    wanted = _wanted(parent, pairs)
    if wanted:
        target = wanted[rng.randint(0, len(wanted) - 1)]
        out = forge(data, target, start, width, _free_bits(window, text, set(), rng))
        return None if out == data else out

    edited, taken = _edit(window, text, rng)
    data = data[:start] + edited + data[start + width :]
    return forge(data, crc32_ieee(parent), start, width, _free_bits(edited, text, taken, rng))
