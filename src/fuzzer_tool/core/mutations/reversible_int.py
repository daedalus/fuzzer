"""Reversible integer steps and a chain mutator built from them.

The table of basic reversible integer operations (Reynolds, after Mulvey)
lists the single steps that map a w-bit word onto itself one-to-one:

    x = -x             x ^= k            x += k            x *= k  (k odd)
    x += x << s        x -= x << s       x ^= x >> s       x ^= x << s
    x = rotl(x, s)     x = clmul(x, k)  (k odd)    x = permute(x)  (byteswap, bit-reverse)

plus the mixed-field "xorsquare" family (``x ^= ((x + a)^2) & -2``).  Each
step here carries an exact inverse, so a chain of them is a bijection on the
field: no two seeds collapse onto one value, and the chain can be undone.

Parsers that mix a field through a hash, a checksum or a PRNG step see the
mutated value as one more point on the same orbit; both directions are
produced (``F(x)`` and ``F^-1(x)``).

Inverses:

    x ^= x >> s   ->  doubling chain s, 2s, 4s ...   (Cayley, (I+R^s)^2 = I+R^2s)
    x ^= x << s   ->  the same chain, left
    clmul(x, k)   ->  clmul(x, k^(w-1)) by repeated squaring, k odd
    xorsquare     ->  bit-by-bit: bit i of the xored term depends only on bits < i

Draws go only through ``rng.randrange(n)``, so a scripted source fixes the
result.  All mutators return ``data`` itself when nothing changed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, cast

from fuzzer_tool.core.gf2_common import poly_mul
from fuzzer_tool.core.hash_inverse import unxorshift_r
from fuzzer_tool.core.mutations import int_encodings
from fuzzer_tool.core.mutations.int_encodings import _read, _write

_WIDTHS = (1, 2, 4, 8)
_CACHE = 256  # distinct odd constants whose clmul inverse is kept
MIN_STEPS, MAX_STEPS = 2, 4

# Parameter kinds: how a step's constant is drawn.
NONE, CONST, ODD, SHIFT = range(4)
FORWARD, INVERSE = range(2)


class _Rng(Protocol):
    def randrange(self, n: int) -> int: ...


_StepFn = Callable[[int, int, int], int]
_Chain = Sequence[tuple["Step", int]]

# int_encodings is untyped: bind its helpers under their real signatures.
_pick = cast(Callable[[Sequence["Step"], _Rng], "Step"], int_encodings._pick)
_field = cast(
    Callable[[bytes, Sequence[int], _Rng], "tuple[int, int, str] | None"],
    int_encodings._field,
)


def _mask(w: int) -> int:
    return (1 << w) - 1


# --- steps: (x, k, w) -> x ---------------------------------------------------------
def _neg(x: int, _k: int, w: int) -> int:
    return -x & _mask(w)


def _xor(x: int, k: int, _w: int) -> int:
    return x ^ k


def _add(x: int, k: int, w: int) -> int:
    return (x + k) & _mask(w)


def _sub(x: int, k: int, w: int) -> int:
    return (x - k) & _mask(w)


def _mul(x: int, k: int, w: int) -> int:
    return (x * k) & _mask(w)


def _mul_inv(x: int, k: int, w: int) -> int:
    return (x * pow(k, -1, 1 << w)) & _mask(w)  # ValueError for even k


def _add_shl(x: int, s: int, w: int) -> int:
    return _mul(x, 1 + (1 << s), w)


def _add_shl_inv(x: int, s: int, w: int) -> int:
    return _mul_inv(x, 1 + (1 << s), w)


def _sub_shl(x: int, s: int, w: int) -> int:
    return _mul(x, 1 - (1 << s), w)


def _sub_shl_inv(x: int, s: int, w: int) -> int:
    return _mul_inv(x, 1 - (1 << s), w)


def _xs_r(x: int, s: int, _w: int) -> int:
    return x ^ (x >> s)


def _xs_r_inv(y: int, s: int, _w: int) -> int:
    return unxorshift_r(y, s) if s else y


def _xs_l(x: int, s: int, w: int) -> int:
    return x ^ ((x << s) & _mask(w))


def _xs_l_inv(y: int, s: int, w: int) -> int:
    """Undo ``x ^= x << s``: apply shifts s, 2s, 4s ... while below the width."""
    mask = _mask(w)
    x = y
    while s < w:
        x ^= (x << s) & mask
        s <<= 1
    return x


def _rotl(x: int, s: int, w: int) -> int:
    s %= w
    return ((x << s) | (x >> (w - s))) & _mask(w)


def _rotr(x: int, s: int, w: int) -> int:
    return _rotl(x, w - s % w, w)


def _bswap(x: int, _k: int, w: int) -> int:
    """Reverse the byte order of the word (an involution; identity at w = 8)."""
    return int.from_bytes(x.to_bytes(w // 8, "little"), "big")


def _bitrev(x: int, _k: int, w: int) -> int:
    """Reverse the bit order of the word (the exchange matrix J; an involution)."""
    return int(format(x, f"0{w}b")[::-1], 2)


def clmul(a: int, b: int, w: int) -> int:
    """Carryless product of *a* and *b*, low *w* bits."""
    return poly_mul(a, b) & _mask(w)


@lru_cache(maxsize=_CACHE)
def clmul_inv(k: int, w: int) -> int:
    """Inverse of the carryless multiplier *k* modulo x^w (k odd).

    ``M = 1 + N`` with ``N^w = 0``, so ``M^-1 = M^(2^j - 1)`` for ``2^j >= w``:
    square, then fold the square into the running product.
    """
    k &= _mask(w)
    if not k & 1:
        raise ValueError("carryless multiplier must be odd")
    r = s = k
    for _ in range((w - 1).bit_length() - 1):
        s = clmul(s, s, w)
        r = clmul(r, s, w)
    return r


def _clmul(x: int, k: int, w: int) -> int:
    return clmul(x, k, w)


def _clmul_inv(x: int, k: int, w: int) -> int:
    return clmul(x, clmul_inv(k & _mask(w), w), w)


# --- xorsquare: y = x ^ T(x), bit i of T depends only on bits < i of x -----------------
def _t_a(x: int, a: int, w: int) -> int:
    return ((x + a) * (x + a)) & _mask(w) & ~1


def _t_b(x: int, a: int, w: int) -> int:
    return x ^ ((x + a) & _mask(w) & ~1) ^ ((x * x) & _mask(w))


def _t_1(x: int, _a: int, w: int) -> int:
    return (x * x << 1) & _mask(w)


def _tri_inv(y: int, a: int, w: int, term: _StepFn) -> int:
    """Invert ``x ^ term(x)`` where bit i of the term reads only bits below i.

    Bit 0 passes through; each higher bit of x is the matching bit of y
    xored with the term over the bits already recovered.
    """
    x = y
    for i in range(1, w):
        x ^= term(x, a, w) & (1 << i)
    return x


def xorsq_inv(y: int, a: int, w: int) -> int:
    """Inverse of ``x ^= ((x + a)^2) & -2`` on *w* bits."""
    return _tri_inv(y, a, w, _t_a)


def _xsq(term: _StepFn) -> tuple[_StepFn, _StepFn]:
    def fwd(x: int, a: int, w: int) -> int:
        return x ^ term(x, a, w)

    def inv(y: int, a: int, w: int) -> int:
        return _tri_inv(y, a, w, term)

    return fwd, inv


# --- parameter draws -------------------------------------------------------------------
def _d_none(_rng: _Rng, _w: int) -> int:
    return 0


def _d_const(rng: _Rng, w: int) -> int:
    return rng.randrange(1 << w)


def _d_odd(rng: _Rng, w: int) -> int:
    return 2 * rng.randrange(1 << (w - 1)) + 1


def _d_shift(rng: _Rng, w: int) -> int:
    return 1 + rng.randrange(w - 1)  # 0 would zero x ^ (x << 0) and 1 - (1 << 0)


_DRAW = {NONE: _d_none, CONST: _d_const, ODD: _d_odd, SHIFT: _d_shift}


@dataclass(frozen=True)
class Step:
    name: str
    fwd: _StepFn
    inv: _StepFn
    kind: int

    def draw(self, rng: _Rng, w: int) -> int:
        return _DRAW[self.kind](rng, w)


def _steps() -> tuple[Step, ...]:
    xa, xb, x1 = _xsq(_t_a), _xsq(_t_b), _xsq(_t_1)
    return (
        Step("neg", _neg, _neg, NONE),
        Step("xor", _xor, _xor, CONST),
        Step("add", _add, _sub, CONST),
        Step("mul", _mul, _mul_inv, ODD),
        Step("add_shl", _add_shl, _add_shl_inv, SHIFT),
        Step("sub_shl", _sub_shl, _sub_shl_inv, SHIFT),
        Step("xs_r", _xs_r, _xs_r_inv, SHIFT),
        Step("xs_l", _xs_l, _xs_l_inv, SHIFT),
        Step("rotl", _rotl, _rotr, SHIFT),
        Step("clmul", _clmul, _clmul_inv, ODD),
        Step("xsq_a", *xa, CONST),
        Step("xsq_b", *xb, CONST),
        Step("xsq_1", *x1, NONE),
        Step("bswap", _bswap, _bswap, NONE),
        Step("bitrev", _bitrev, _bitrev, NONE),
    )


STEPS = _steps()


def run_chain(x: int, chain: _Chain, w: int, direction: int = FORWARD) -> int:
    """Apply ``[(step, k), ...]`` first to last, or its inverse last to first."""
    if direction == FORWARD:
        for step, k in chain:
            x = step.fwd(x, k, w)
        return x
    for step, k in reversed(chain):
        x = step.inv(x, k, w)
    return x


def _draw_chain(rng: _Rng, w: int) -> list[tuple[Step, int]]:
    n = MIN_STEPS + rng.randrange(MAX_STEPS - MIN_STEPS + 1)
    chain: list[tuple[Step, int]] = []
    for _ in range(n):
        step = _pick(STEPS, rng)
        chain.append((step, step.draw(rng, w)))
    return chain


def reversible_chain(data: bytes, rng: _Rng) -> bytes:
    """Replace a field by ``F(x)`` or ``F^-1(x)``, F a random chain of reversible steps.

    F is 2-4 steps from the table (negate, xor, add, odd multiply,
    ``x += x << s``, ``x -= x << s``, right/left xorshift, rotate, carryless
    multiply, three xorsquare forms).  F is a bijection on the field, so the
    result is a different value for every different input and ``F^-1`` is
    always the exact undo.  Width 1/2/4/8, either byte order, length-preserving.

    Example (one byte, add 7 then ``x ^= x >> 3``)::

        12  ->  13 ^ (13 >> 3) = 0c

    Args:
        data: Input bytes.
        rng: Draw source with ``randrange``.

    Returns:
        Mutated bytes, same length.
    """
    field = _field(data, _WIDTHS, rng)
    if field is None:
        return data
    width, offset, order = field
    w = 8 * width
    direction = rng.randrange(2)
    chain = _draw_chain(rng, w)
    y = run_chain(_read(data, offset, width, order), chain, w, direction)
    child = _write(data, offset, width, order, y)
    return data if child == data else child
