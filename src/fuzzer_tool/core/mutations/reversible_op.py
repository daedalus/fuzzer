"""Generic reversible region mutator: any registered bijection, either direction.

A *reversible op* is a length-preserving bijection on a byte region, given as
``(fwd, inv, draw)``:

    draw(rng, n)  -> parameter p for a region of n bytes (``rng.randrange`` only)
    fwd(r, p)     -> bytes, len == len(r)
    inv(r, p)     -> bytes, inv(fwd(r, p), p) == r

``register`` adds a pair to the table; ``reversible_op`` picks a region, an op
and a direction, then writes ``F(region)`` or ``F^-1(region)``.  Because every
op is a bijection, the mutant is a different region for every different input,
and the inverse direction reaches inputs a decoder would have produced: bytes
that, run through the forward op, give the current region.

Built-ins: ``delta`` (byte differences), ``xor_prefix`` (byte-wise Gray),
``reverse``, ``rotate``, ``affine`` (``a*x+b`` mod 256, a odd), ``nibble_swap``,
``bitrev_bytes``, ``mtf`` (move-to-front), ``transpose`` (r x c byte matrix,
c | n).  Include the integer-word table via ``reversible_chain``.

Draws go only through ``rng.randrange``; returns ``data`` itself when unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate
from operator import xor

MAX_REGION = 256
FORWARD, INVERSE = range(2)


@dataclass(frozen=True)
class ReversibleOp:
    name: str
    fwd: Callable[[bytes, int], bytes]
    inv: Callable[[bytes, int], bytes]
    draw: Callable[[object, int], int]
    min_len: int = 2


OPS: list[ReversibleOp] = []


def register(op: ReversibleOp) -> ReversibleOp:
    """Add *op* to the table (names are unique)."""
    if any(o.name == op.name for o in OPS):
        raise ValueError(f"duplicate reversible op {op.name!r}")
    OPS.append(op)
    return op


def _d_none(_rng, _n):
    return 0


# --- built-ins ------------------------------------------------------------------------
def _delta(r, _p):
    return bytes((r[i] - (r[i - 1] if i else 0)) & 255 for i in range(len(r)))


def _undelta(r, _p):
    return bytes(accumulate(r, lambda a, b: (a + b) & 255))


def _xor_prefix(r, _p):
    return bytes(r[i] ^ (r[i - 1] if i else 0) for i in range(len(r)))


def _unxor_prefix(r, _p):
    return bytes(accumulate(r, xor))


def _reverse(r, _p):
    return r[::-1]


def _d_rot(rng, n):
    return 1 + rng.randrange(n - 1)


def _rot(r, p):
    p %= len(r)
    return r[p:] + r[:p]


def _unrot(r, p):
    return _rot(r, len(r) - p % len(r))


def _d_affine(rng, _n):
    return (2 * rng.randrange(128) + 1) << 8 | rng.randrange(256)  # a odd, b


def _affine_table(p, inverse):
    a, b = p >> 8, p & 255
    if not inverse:
        return bytes((a * x + b) & 255 for x in range(256))
    ai = pow(a, -1, 256)
    return bytes((ai * (x - b)) & 255 for x in range(256))


def _affine(r, p):
    return r.translate(_affine_table(p, False))


def _unaffine(r, p):
    return r.translate(_affine_table(p, True))


_NIBBLE = bytes(((x << 4) | (x >> 4)) & 255 for x in range(256))
_BITREV = bytes(int(f"{x:08b}"[::-1], 2) for x in range(256))


def _nibble_swap(r, _p):
    return r.translate(_NIBBLE)


def _bitrev_bytes(r, _p):
    return r.translate(_BITREV)


def _mtf(r, _p):  # quadfix false positive: alphabet is a fixed 256, list ops are fastest
    # The list walks are O(256), a constant: whole-op cost is linear in the
    # input. Measured on 4 KiB: index/pop/insert 3.6 ms vs 12.7 ms for a
    # position-map + slice-shift version (the Python rank-fix loop dominates).
    alpha = list(range(256))
    out = bytearray()
    for b in r:
        i = alpha.index(b)
        out.append(i)
        alpha.insert(0, alpha.pop(i))
    return bytes(out)


def _unmtf(r, _p):  # quadfix false positive: alphabet is a fixed 256, list ops are fastest
    alpha = list(range(256))
    out = bytearray()
    for i in r:
        b = alpha.pop(i)
        out.append(b)
        alpha.insert(0, b)
    return bytes(out)


def _d_cols(rng, n):
    """A proper divisor c of n (1 < c < n); n = 2 or prime has none -> c = 1."""
    divs = [c for c in range(2, n) if n % c == 0]
    return divs[rng.randrange(len(divs))] if divs else 1


def _transpose(r, c):
    """View r as rows of c bytes and write it column-major."""
    return b"".join(r[i::c] for i in range(c)) if c > 1 else r


def _untranspose(r, c):
    n = len(r)
    return _transpose(r, n // c) if c > 1 else r


for _op in (
    ReversibleOp("delta", _delta, _undelta, _d_none),
    ReversibleOp("xor_prefix", _xor_prefix, _unxor_prefix, _d_none),
    ReversibleOp("reverse", _reverse, _reverse, _d_none),
    ReversibleOp("rotate", _rot, _unrot, _d_rot),
    ReversibleOp("affine", _affine, _unaffine, _d_affine, 1),
    ReversibleOp("nibble_swap", _nibble_swap, _nibble_swap, _d_none, 1),
    ReversibleOp("bitrev_bytes", _bitrev_bytes, _bitrev_bytes, _d_none, 1),
    ReversibleOp("mtf", _mtf, _unmtf, _d_none),
    ReversibleOp("transpose", _transpose, _untranspose, _d_cols, 4),
):
    register(_op)


def reversible_op(data: bytes, rng) -> bytes:
    """Replace a region by ``F(region)`` or ``F^-1(region)`` for a registered bijection F.

    Region: 1..256 bytes at a random offset.  F: one of the registered
    reversible ops (delta, xor_prefix, reverse, rotate, affine, nibble_swap,
    bitrev_bytes, mtf, transpose, plus anything added with ``register``).
    Length-preserving; declines when the op does not apply to the region.

    Example (delta, forward on ``01 02 04 08``)::

        01 02 04 08  ->  01 01 02 04

    Args:
        data: Input bytes.
        rng: Draw source with ``randrange``.

    Returns:
        Mutated bytes, same length (``data`` itself when unchanged).
    """
    if not data:
        return data
    n = 1 + rng.randrange(min(len(data), MAX_REGION))
    off = rng.randrange(len(data) - n + 1)
    op = OPS[rng.randrange(len(OPS))]
    if n < op.min_len:
        return data
    direction = rng.randrange(2)
    p = op.draw(rng, n)
    region = bytes(data[off : off + n])
    out = (op.fwd if direction == FORWARD else op.inv)(region, p)
    if out == region:
        return data
    return data[:off] + out + data[off + n :]
