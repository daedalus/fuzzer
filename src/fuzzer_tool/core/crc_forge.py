"""CRC forging: change chosen bits so a buffer gets a chosen CRC.

A CRC is affine over GF(2): each flipped bit XORs a fixed pattern into the
result. So as many free bits as the CRC is wide, wherever they lie, solve for
any target (a few more, to be safe)::

    [ .......... | window: e = edited, f = free bits | ... tail ... ] -> crc
                     diff at window end <--- unshift --- crc ^ target

Everything is solved at the end of a small window; ``unshift`` moves
the difference back over the tail in O(log n).

The ``crc_forge`` operator (``--op-crc-forge``) uses it where the CRC cannot
be rewritten, i.e. ``crc(input) == CONST`` (``checksum_sites`` covers fields
stored in the input). Which CRC the target uses is read from cmplog: the
seed's CRC under every model of ``crc_models`` (and a learned polynomial) is
looked up among the compare operands. Text windows free only low bits, so
text stays text.

Solver idea from die2rom ``repair.py`` (``bit_effects`` / ``_reduce``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Literal, NamedTuple

from fuzzer_tool.core.crc32 import get_active_model
from fuzzer_tool.core.crc_models import (
    CATALOGUE,
    CRC32,
    SCAN_MAX,
    CrcModel,
    all_crcs,
    from_active,
)
from fuzzer_tool.core.derived_fit import Gf2Affine, solve_gf2
from fuzzer_tool.core.rand_pool import RandPool

Order = Literal["little", "big"]

WINDOW = 64
MIN_LEN = 16
MAX_EDITS = 4

# Free bits beyond the CRC width, so that a random pick still has full rank.
_TEXT_SPARE = 40
_BIN_SPARE = 32

# Printable ASCII. Flipping the low 3 bits stays inside a block of 8, and
# every block of 0x20..0x77 is printable (0x78..0x7F holds DEL).
_PRINT_LO, _PRINT_HI = 0x20, 0x7E
_PRINT_SPAN = _PRINT_HI - _PRINT_LO + 1
_LOW3_HI = 0x77
_LOW3 = range(3)
_ALL8 = range(8)

# Compare operand sizes, in bytes.
_OPERANDS = (1, 2, 4, 8)
# CRCs below this are not looked up in wider operands: small ints are everywhere.
_SMALL = 1 << 8

# A CRC this wide rarely equals an operand by chance; narrower hits are
# followed only this often, so that chance hits cannot take over.
_SURE_WIDTH = 24
_NARROW_WIDTH = 16
_FOLLOW_16 = 0.5
_FOLLOW_8 = 0.125

# With no evidence, CRC-32 is the best guess; else any CRC of 16+ bits.
_CRC32_P = 0.5
_GUESSES = tuple(m for m in CATALOGUE if m.width >= _NARROW_WIDTH)


def unshift(diff: int, tail: int, model: CrcModel = CRC32) -> int:
    """CRC difference *tail* bytes earlier: undoes appending *tail* bytes."""
    # register_diff only reorders bits, so it is its own inverse.
    reg = model.unshift(model.register_diff(diff, 0), tail)
    return model.register_diff(reg, 0)


def forge(
    data: bytes, target: int, start: int, width: int, free: Sequence[int], model: CrcModel = CRC32
) -> bytes | None:
    """*data* with CRC *target*, changing only *free* bits of one window.

    Args:
        data: Input bytes.
        target: CRC to reach.
        start: Window offset.
        width: Window length in bytes.
        free: Bits that may flip, as ``8 * byte + bit`` relative to *start*.
        model: Which CRC.

    Returns:
        The forged bytes, same length, or None when the free bits cannot
        reach *target*.
    """
    end = start + width
    need = model.register_diff(unshift(model.crc(data) ^ target, len(data) - end, model), 0)

    # Column i: what free bit i alone does to the register at the window's end.
    # Within a byte, a reflected CRC takes bit 0 first, the others bit 7.
    first = 7 if model.refin else 0
    cols = tuple(model.bit_effect(8 * (width - 1 - bit // 8) + (bit % 8 ^ first)) for bit in free)
    flips = solve_gf2(Gf2Affine(cols, 0, 0), need)
    if flips is None:
        return None

    mask = sum(1 << bit for i, bit in enumerate(free) if flips >> i & 1)
    block = int.from_bytes(data[start:end], "little") ^ mask
    return data[:start] + block.to_bytes(width, "little") + data[end:]


def _is_print(c: int) -> bool:
    return _PRINT_LO <= c <= _PRINT_HI


def _free_bits(window: bytes, text: bool, taken: set[int], need: int, rng: RandPool) -> list[int]:
    """Random free bits of *window*, outside the *taken* bytes, for a *need*-bit CRC."""
    spots = [i for i, c in enumerate(window) if i not in taken and (not text or c <= _LOW3_HI)]
    count = -(-(need + _TEXT_SPARE) // 3) if text else -(-(need + _BIN_SPARE) // 8)
    picked = rng.sample(spots, count)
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


# A CRC and the value it should get; None keeps the parent's.
_Goal = tuple[CrcModel, int | None]


class _Hit(NamedTuple):
    """The seed's CRC under *model*, as an operand in *order*."""

    model: CrcModel
    value: int
    order: Order


@lru_cache(maxsize=64)
def _operands(parent: bytes, learned: CrcModel | None) -> dict[bytes, list[_Hit]]:
    """Operand bytes that would mean the target computed a CRC of *parent*."""
    crcs = list(all_crcs(parent))
    if learned is not None:
        crcs.append((learned, learned.crc(parent)))

    table: dict[bytes, list[_Hit]] = {}
    for model, value in crcs:
        nbytes = (model.width + 7) // 8
        for size in _OPERANDS:
            if size < nbytes or (size > 1 and value < _SMALL):
                continue
            table.setdefault(value.to_bytes(size, "little"), []).append(
                _Hit(model, value, "little")
            )
            # Big-endian: stored CRC bytes compared as they lie, never widened.
            if size == nbytes > 1:
                table.setdefault(value.to_bytes(size, "big"), []).append(_Hit(model, value, "big"))
    return table


# Learned models by parameters: one object each, so its tables are built once.
_learned = lru_cache(maxsize=8)(from_active)


def _follow(model: CrcModel, rng: RandPool) -> bool:
    """Is a hit of this width worth acting on now?"""
    if model.width >= _SURE_WIDTH:
        return True
    return rng.random() < (_FOLLOW_16 if model.width >= _NARROW_WIDTH else _FOLLOW_8)


def _evidence(
    table: dict[bytes, list[_Hit]], pairs: Iterable[tuple[bytes, bytes]]
) -> tuple[list[_Goal], list[_Goal]]:
    """Goals from failed compares (a constant) and from passed ones (keep)."""
    wanted: list[_Goal] = []
    passed: list[_Goal] = []
    for a, b in pairs:
        if a not in table and b not in table:
            continue
        if a == b:
            passed += [(hit.model, None) for hit in table[a]]
            continue
        if len(a) != len(b):
            continue
        for hit, const in [(h, b) for h in table.get(a, ())] + [(h, a) for h in table.get(b, ())]:
            target = int.from_bytes(const, hit.order)
            if target >> hit.model.width == 0:
                wanted.append((hit.model, target))
    return wanted, passed


def _pick(parent: bytes, pairs: Iterable[tuple[bytes, bytes]], rng: RandPool) -> _Goal:
    """What to do for this parent: solve for a constant, or keep one CRC."""
    table = _operands(parent, _learned(get_active_model()))
    for goals in _evidence(table, pairs):
        if not goals:
            continue
        # The widest hits are the least likely to be chance.
        widest = max(model.width for model, _ in goals)
        best = [goal for goal in goals if goal[0].width == widest]
        if _follow(best[0][0], rng):
            return best[rng.randint(0, len(best) - 1)]

    if len(parent) > SCAN_MAX or rng.random() < _CRC32_P:
        return CRC32, None
    return _GUESSES[rng.randint(0, len(_GUESSES) - 1)], None


def crc_forge(
    data: bytes, parent: bytes, at: int, pairs: Iterable[tuple[bytes, bytes]], rng: RandPool
) -> bytes | None:
    """Solve ``crc(input) == CONST``, or edit *data* and keep the parent's CRC.

    Args:
        data: Buffer to change, possibly already mutated.
        parent: Seed it came from; its CRC is kept when no constant is known.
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
    model, target = _pick(parent, pairs, rng)

    # A known constant is solved as is; an edit would only add noise.
    if target is not None:
        free = _free_bits(window, text, set(), model.width, rng)
        out = forge(data, target, start, width, free, model)
        return None if out == data else out

    edited, taken = _edit(window, text, rng)
    data = data[:start] + edited + data[start + width :]
    free = _free_bits(edited, text, taken, model.width, rng)
    return forge(data, model.crc(parent), start, width, free, model)
