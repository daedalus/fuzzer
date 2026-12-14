"""Exponential compares: ``c * g^x mod n == t``.

Cmplog logs ``v = c * g^x mod n`` next to ``t``, with ``x`` an input field
(``pow(g, x, n)``, or ``g^x`` overflowing a 32/64-bit word: ``n = 2^bits``).
``core.affine_mod`` and ``core.poly_mod`` fail on it: no finite difference of
``g^x`` vanishes. Each step multiplies by ``g``, so three consecutive samples
give a multiple of ``n``::

    v_i = v(xs + i)       v_{i+1} = g * v_i (mod n)
    D_i = v_{i+1}^2 - v_i * v_{i+2}  ≡  0 (mod n)

    n  = gcd(D_i) / k, k the cofactor (gcd(D_i) = 4n is common), else 2^bits
    g  = v_{u+1} * v_u^-1 (mod n), v_u the first sample coprime to n

Every sample ratio must agree, then ``CONFIRMS`` spread-out probes; anything
else (x*x, xor, hashes, ``2^x mod 2^32``) fails closed.

Solving is a discrete log (``numtheory.discrete_log``, Pohlig-Hellman):
``g^k = t * c^-1 (mod n)``, ``x = x_ref + k + j * ord(g)``. Its cost is
``sqrt`` of the largest prime ``q | ord(g)``; ``q > MAX_Q`` is ``HARD`` and
not attempted, which bounds the baby-step table (Hard Rule 54)::

    probes ──▶ (x_i, v_i) ──gcd──▶ n ──ratio──▶ g ──dlog──▶ x with v(x) == t
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from fuzzer_tool.core.numtheory import discrete_log, factorint, modinv, mult_order

# x -> operand ``v`` from one run with the field set to x; None if not reached.
Observe = Callable[[int], int | None]

# Unit-step samples: SAMPLES - 2 values of D_i for the gcd.
SAMPLES = 8

# Probes outside the sample window that must agree with the fit.
CONFIRMS = 3

# Largest cofactor k divided out of gcd(D_i) (pure Python work, no execs).
MAX_COFACTOR = 256

# Largest prime factor of ord(g) solved; BSGS keeps <= 2^16 baby steps.
MAX_Q = 1 << 32

# Field values returned per solve, nearest to the current value first.
MAX_SOLUTIONS = 3


class Outcome(Enum):
    """Why a solve returned what it did; the service counts these."""

    SOLVED = "solved"  # at least one field value
    NONE = "none"  # t is not c * g^k for any k inside the field
    HARD = "hard"  # ord(g) has a prime factor above MAX_Q
    NONUNIT = "nonunit"  # c or g shares a factor with n: no group to log in


@dataclass(frozen=True)
class ExpMod:
    """``v(x) = c * g^(x - x_ref) mod n``."""

    x_ref: int
    c: int
    g: int
    n: int

    def __call__(self, x: int) -> int:
        return self.c * pow(self.g, x - self.x_ref, self.n) % self.n


def _moduli(vs: list[int], bits: int) -> list[int]:
    """Candidate n, smallest gcd quotient first, then the word wrap 2^bits.

    Every residue is below n, so only quotients above max(vs) qualify; a
    proper divisor of the true n is at most n / 2 and almost never does.
    """
    d = 0
    for a, b, c in zip(vs, vs[1:], vs[2:], strict=False):
        d = math.gcd(d, b * b - a * c)

    hi = max(vs)
    cands: list[int] = []
    if d:
        top_k = min(d // (hi + 1), MAX_COFACTOR)
        cands = [d // k for k in range(top_k, 0, -1) if d % k == 0]

    cands.append(1 << bits)
    return [n for n in dict.fromkeys(cands) if n > max(hi, 2)]


def _ratio(vs: list[int], n: int) -> tuple[int, int] | None:
    """(u, g): v_u is the first unit sample, g its successor ratio; None if none."""
    u = next((i for i, v in enumerate(vs[:-1]) if math.gcd(v, n) == 1), None)
    if u is None:
        return None

    g = vs[u + 1] * modinv(vs[u], n) % n
    if g <= 1:
        return None

    # Every step, not only u -> u+1, must multiply by g.
    if any(vs[i + 1] != vs[i] * g % n for i in range(len(vs) - 1)):
        return None

    return u, g


def _spots(xs: int, top: int) -> list[int]:
    """Confirm points outside the window, inside the field."""
    window = range(xs, xs + SAMPLES)
    spots = {top, top // 2 + 1, xs + 2 * SAMPLES}
    return sorted(x for x in spots if 0 <= x <= top and x not in window)[:CONFIRMS]


def fit(observe: Observe, x0: int, width_bits: int, bits: int) -> ExpMod | None:
    """Exponential map behind *observe*, operand width *bits*; else None.

    ``x0`` is the field value the target reached the compare with; the
    window starts there, shifted down only to stay inside the field.
    """
    top = (1 << width_bits) - 1
    if top + 1 < SAMPLES:
        return None

    xs = max(0, min(x0, top - SAMPLES + 1))
    vs: list[int] = []
    for i in range(SAMPLES):
        v = observe(xs + i)
        if v is None:
            return None
        vs.append(v)

    # Ratios cost no execs: settle n and g before spending confirms.
    found = None
    for n in _moduli(vs, bits):
        found = _ratio(vs, n)
        if found is not None:
            break
    if found is None:
        return None

    u, g = found
    if math.gcd(g, n) != 1:
        return None
    model = ExpMod(xs + u, vs[u], g, n)
    for x in _spots(xs, top):
        if observe(x) != model(x):
            return None

    return model


def _nearest(r: int, period: int, top: int, near: int) -> int:
    """Member of ``r (mod period)`` in ``[0, top]`` closest to *near*."""
    k = min(max((near - r + period // 2) // period, 0), (top - r) // period)
    return r + k * period


def solve(model: ExpMod, target: int, width_bits: int, near: int = 0) -> tuple[Outcome, list[int]]:
    """Up to MAX_SOLUTIONS field values with ``model(x) == target``, nearest first."""
    n = model.n
    if not 0 <= target < n:
        return Outcome.NONE, []
    if math.gcd(model.c, n) != 1 or math.gcd(model.g, n) != 1:
        return Outcome.NONUNIT, []

    # Gate on the group order before BSGS allocates its table.
    order = mult_order(model.g, n)
    if max(factorint(order), default=1) > MAX_Q:
        return Outcome.HARD, []

    k = discrete_log(n, target * modinv(model.c, n) % n, model.g)
    if k is None:
        return Outcome.NONE, []

    # Roots repeat every ord(g): spread one class over the field.
    top = (1 << width_bits) - 1
    r = (model.x_ref + k) % order
    if r > top:
        return Outcome.NONE, []

    first = _nearest(r, order, top, near)
    found = {x for x in (first - order, first, first + order) if 0 <= x <= top}
    sols = sorted(found, key=lambda x: (abs(x - near), x))[:MAX_SOLUTIONS]
    return Outcome.SOLVED, sols
