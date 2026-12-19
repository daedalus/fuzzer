"""Regression: ks_exact_cdf kept the 1e140 underflow rescale in its result.

The Marsaglia-Tsang-Wang loop multiplies the running product by 1e140
whenever it drops below 1e-140, but the boosts were never divided back
out: whenever the guard fired, the CDF came back inflated by 10^140 per
firing (a true P of 1e-160 returned ~1e-20).

The oracle below re-derives the exact CDF in Fraction arithmetic from the
same MTW construction (same doubles for k and h, no rounding, no rescale
guard), so the equality is independent of the floating-point path under
test.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from fuzzer_tool.core.ks_pvalue import ks_exact_cdf

# Function's stated domain maximum (docstring: small n, <= 140).
N = 140


def _matmul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(a)
    return [[sum(a[i][t] * b[t][j] for t in range(m)) for j in range(m)] for i in range(m)]


def _mtw_exact_cdf(n: int, d: float) -> Fraction:
    """Exact P(D_n < d): same MTW construction as ks_exact_cdf, in Fractions."""
    k = int(n * d) + 1
    m = 2 * k - 1
    # Exact value of the same double the code under test computes.
    h = Fraction(k - n * d)
    hmat: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            if i - j + 1 >= 0:
                hmat[i][j] = Fraction(1)
    for i in range(m):
        hmat[i][0] -= h ** (i + 1)
        hmat[m - 1][i] -= h ** (m - i)
    if 2 * h - 1 > 0:
        hmat[m - 1][0] += (2 * h - 1) ** m
    for i in range(m):
        for j in range(m):
            if i - j + 1 > 0:
                for g in range(1, i - j + 2):
                    hmat[i][j] /= g
    q: list[list[Fraction]] = [
        [Fraction(1) if i == j else Fraction(0) for j in range(m)] for i in range(m)
    ]
    for _ in range(n):
        q = _matmul(q, hmat)
    s = q[k - 1][k - 1]
    for i in range(1, n + 1):
        s *= Fraction(i, n)
    return s


def test_control_guard_never_fires():
    """Control: d=0.005 keeps the CDF ~1e-115, above the 1e-140 trigger, so
    old and new code agree. If this fails, the oracle is broken, not the
    code (bug-classes rule: run the control against itself first)."""
    exact = _mtw_exact_cdf(N, 0.005)
    assert ks_exact_cdf(N, 0.005) == pytest.approx(float(exact), rel=1e-10, abs=0.0)


def test_rescale_fired_once_is_compensated():
    """d=0.004: true CDF ~1e-188, guard fires once. Pre-fix the function
    returned ~1e-48 (true * 1e140)."""
    exact = _mtw_exact_cdf(N, 0.004)
    assert ks_exact_cdf(N, 0.004) == pytest.approx(float(exact), rel=1e-10, abs=0.0)


def test_rescale_fired_twice_is_compensated():
    """d=0.51/140: true CDF ~1e-297, guard fires twice. Pre-fix the function
    returned ~1e-17 (true * 1e280)."""
    d = 0.51 / 140
    exact = _mtw_exact_cdf(N, d)
    assert ks_exact_cdf(N, d) == pytest.approx(float(exact), rel=1e-10, abs=0.0)
