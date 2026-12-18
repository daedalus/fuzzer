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
c | n), ``bwt`` (bijective Burrows-Wheeler), ``rle`` (run-length rotation).
Include the integer-word table via ``reversible_chain``.

Draws go only through ``rng.randrange``; returns ``data`` itself when unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import accumulate, groupby
from operator import xor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fuzzer_tool.core.rand_pool import RandPool

MAX_REGION = 256
FORWARD, INVERSE = range(2)


@dataclass(frozen=True)
class ReversibleOp:
    name: str
    fwd: Callable[[bytes, int], bytes]
    inv: Callable[[bytes, int], bytes]
    draw: Callable[[RandPool, int], int]
    min_len: int = 2


OPS: list[ReversibleOp] = []


def register(op: ReversibleOp) -> ReversibleOp:
    """Add *op* to the table (names are unique)."""
    if any(o.name == op.name for o in OPS):
        raise ValueError(f"duplicate reversible op {op.name!r}")
    OPS.append(op)
    return op


def _d_none(_rng: RandPool, _n: int) -> int:
    return 0


# --- built-ins ------------------------------------------------------------------------
def _delta(r: bytes, _p: int) -> bytes:
    return bytes((r[i] - (r[i - 1] if i else 0)) & 255 for i in range(len(r)))


def _add8(a: int, b: int) -> int:
    return (a + b) & 255


def _undelta(r: bytes, _p: int) -> bytes:
    sums: Iterator[int] = accumulate(r, _add8)
    return bytes(sums)


def _xor_prefix(r: bytes, _p: int) -> bytes:
    return bytes(r[i] ^ (r[i - 1] if i else 0) for i in range(len(r)))


def _unxor_prefix(r: bytes, _p: int) -> bytes:
    return bytes(accumulate(r, xor))


def _reverse(r: bytes, _p: int) -> bytes:
    return r[::-1]


def _d_rot(rng: RandPool, n: int) -> int:
    return 1 + rng.randrange(n - 1)


def _rot(r: bytes, p: int) -> bytes:
    p %= len(r)
    return r[p:] + r[:p]


def _unrot(r: bytes, p: int) -> bytes:
    return _rot(r, len(r) - p % len(r))


def _d_affine(rng: RandPool, _n: int) -> int:
    return (2 * rng.randrange(128) + 1) << 8 | rng.randrange(256)  # a odd, b


def _affine_table(p: int, inverse: bool) -> bytes:
    a, b = p >> 8, p & 255
    if not inverse:
        return bytes((a * x + b) & 255 for x in range(256))
    ai = pow(a, -1, 256)
    return bytes((ai * (x - b)) & 255 for x in range(256))


def _affine(r: bytes, p: int) -> bytes:
    return r.translate(_affine_table(p, False))


def _unaffine(r: bytes, p: int) -> bytes:
    return r.translate(_affine_table(p, True))


_NIBBLE = bytes(((x << 4) | (x >> 4)) & 255 for x in range(256))
_BITREV = bytes(int(f"{x:08b}"[::-1], 2) for x in range(256))


def _nibble_swap(r: bytes, _p: int) -> bytes:
    return r.translate(_NIBBLE)


def _bitrev_bytes(r: bytes, _p: int) -> bytes:
    return r.translate(_BITREV)


def _mtf(
    r: bytes, _p: int
) -> bytes:  # quadfix false positive: alphabet is a fixed 256, list ops are fastest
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


def _unmtf(
    r: bytes, _p: int
) -> bytes:  # quadfix false positive: alphabet is a fixed 256, list ops are fastest
    alpha = list(range(256))
    out = bytearray()
    for i in r:
        b = alpha.pop(i)
        out.append(b)
        alpha.insert(0, b)
    return bytes(out)


def _d_cols(rng: RandPool, n: int) -> int:
    """A proper divisor c of n (1 < c < n); n = 2 or prime has none -> c = 1."""
    divs = [c for c in range(2, n) if n % c == 0]
    return divs[rng.randrange(len(divs))] if divs else 1


def _transpose(r: bytes, c: int) -> bytes:
    """View r as rows of c bytes and write it column-major."""
    return b"".join(r[i::c] for i in range(c)) if c > 1 else r


def _untranspose(r: bytes, c: int) -> bytes:
    n = len(r)
    return _transpose(r, n // c) if c > 1 else r


# bwt: the bijective Burrows-Wheeler transform (Scott's BWTS), the TODO's
# "bwt with primary index in-region" candidate.  Plain BWT emits (L, primary)
# and that index cannot be carried in-region: n bytes hold 8n bits, the pair
# needs 8n + log2 n.  The bijective form needs no index at all — the
# Lyndon-word structure carries it — so it is the only sound BWT bijection:
#
#   "banana" -> factors b|an|an|a -> rotations sorted by their infinite
#   repetitions (a, an, an, b, na, na) -> last bytes -> "annbaa"
#
# A len(r)-truncated repetition of each rotation is an exact sort key: two
# distinct periodic sequences with periods p, q and p+q <= n differ within
# p+q-gcd(p,q) <= n positions (Fine-Wilf), i.e. inside the key.
def _duval(r: bytes) -> list[bytes]:
    """Lyndon factorization (Duval): non-increasing Lyndon words."""
    factors: list[bytes] = []
    i = 0
    n = len(r)
    while i < n:
        k, j = i, i + 1
        while j < n and r[k] <= r[j]:
            k = i if r[k] < r[j] else k + 1
            j += 1
        while i <= k:
            factors.append(r[i : i + j - k])
            i += j - k
    return factors


def _bwt(r: bytes, _p: int) -> bytes:
    """Burrows-Wheeler-Scott transform: last byte of every sorted rotation."""
    n = len(r)
    if n < 2:
        return r
    keyed = []
    for w in _duval(r):
        reps = -(-n // len(w))  # ceil(n / len(w))
        for o in range(len(w)):
            rot = w[o:] + w[:o]
            keyed.append(((rot * reps)[:n], w, o))
    keyed.sort()
    # o = 0 wraps to w[-1]: the rotation's last byte.
    return bytes(w[o - 1] for _, w, o in keyed)


def _unbwt(b: bytes, _p: int) -> bytes:
    """Inverse BWTS: cycles of the standard permutation, list reversed."""
    n = len(b)
    if n < 2:
        return b
    counts = [0] * 256
    for c in b:
        counts[c] += 1
    # standard permutation: i-th smallest byte -> its position in b
    starts = list(accumulate(counts, initial=0))
    p = [0] * n
    for j, c in enumerate(b):
        p[starts[c]] = j
        starts[c] += 1
    words = []
    for i in range(n):
        w = bytearray()
        x = i
        while p[x] >= 0:
            y = p[x]
            w.append(b[y])
            p[x] = -1
            x = y
        if w:
            words.append(bytes(w))
    return b"".join(reversed(words))


# rle: rotate the run lengths across the *fixed* run values.  The value
# skeleton — hence the no-adjacent-equal-runs invariant — is untouched, so
# re-parsing finds the same runs and rotating back is the exact inverse.
# Rotating run values or the run list itself would not biject: adjacent equal
# values merge on re-parse.
#
#   b"\x05\x05\x07\x07\x07\x05" -> runs (5,2)(7,3)(5,1)
#   -> lengths rotate: (5,3)(7,1)(5,2) -> b"\x05\x05\x05\x07\x05\x05"
def _rle(r: bytes, _p: int) -> bytes:
    """Rotate run lengths left by one across the fixed run values."""
    runs = [(v, len(list(g))) for v, g in groupby(r)]
    if len(runs) < 2:
        return r
    n = len(runs)
    return b"".join(bytes((v,)) * runs[(i + 1) % n][1] for i, (v, _) in enumerate(runs))


def _unrle(r: bytes, _p: int) -> bytes:
    """Rotate run lengths right by one across the fixed run values."""
    runs = [(v, len(list(g))) for v, g in groupby(r)]
    if len(runs) < 2:
        return r
    # i = 0 takes runs[-1]: the last run's length.
    return b"".join(bytes((v,)) * runs[i - 1][1] for i, (v, _) in enumerate(runs))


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
    ReversibleOp("bwt", _bwt, _unbwt, _d_none, 2),
    ReversibleOp("rle", _rle, _unrle, _d_none, 2),
):
    register(_op)


def reversible_op(data: bytes, rng: RandPool) -> bytes:
    """Replace a region by ``F(region)`` or ``F^-1(region)`` for a registered bijection F.

    Region: 1..256 bytes at a random offset.  F: one of the registered
    reversible ops (delta, xor_prefix, reverse, rotate, affine, nibble_swap,
    bitrev_bytes, mtf, transpose, bwt, rle, plus anything added with ``register``).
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
