"""Pearson product-moment correlation and its two-sided t test, no scipy (Hard Rule 51).

The moment twin of ``rank_stats.rank_corr`` (Spearman): same pairing
contract, linear instead of rank-based. ``pearson_corr`` is the coefficient
alone; ``pearson_test`` adds the exact two-sided p-value of the Student-t
statistic ``t = r sqrt((n-2)/(1-r^2))`` with ``n-2`` degrees of freedom,
evaluated as ``I_{df/(df+t^2)}(df/2, 1/2)`` (the regularized incomplete beta).

The incomplete-beta continued fraction below is a deliberate duplicate of
``analyzers/analyzer_coverage_regime.py``'s ``_betai``/``_betacf`` rather than
an import: that module is about percolation-phase detection, an unrelated
domain, and reaching into its underscore-prefixed internals would couple the
two. Same trade-off and reasoning as ``schedulers/op_bayes_ucb.py``.

Degenerate inputs return 0.0 for a constant side (matching
``rank_stats.rank_corr`` and ``byte_edge_cpa``) rather than nan; non-finite
values raise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# numpy's fixed call overhead dominates tiny samples; below this the scalar
# loop wins. Same dispatch shape as exact_tests._NUMPY_RANK_MIN.
_NUMPY_MIN_N = 128

# A correlation this close to +/-1 is a perfect line up to rounding; the
# t statistic's denominator (1 - r^2) has no precision left there.
_SNAP = 1e-12

# Relative spread below which a side may be constant plus rounding of its mean.
_FLAT_REL = 1e-9

_BETA_EPS = 3e-16
_BETA_MAXIT = 300
_FPMIN = 1e-300


def pearson_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Pearson product-moment correlation of two paired sequences.

    Args:
        x: First sequence (list, tuple or 1-D array).
        y: Second sequence, same length.

    Returns:
        r in [-1, 1]; 0.0 when either side is constant (no linear signal is
        defined there) or fewer than 2 pairs exist.

    Raises:
        ValueError: On a length mismatch or a non-finite value.
    """
    n = len(x)
    if n != len(y):
        raise ValueError(f"x ({n}) and y ({len(y)}) must have the same length")
    if n >= _NUMPY_MIN_N:
        return _pearson_np(x, y)
    return _pearson_py(x, y)


def pearson_test(
    x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray
) -> tuple[float, float]:
    """Pearson r and the exact two-sided p-value of H0: the two are uncorrelated.

    The null distribution of ``t = r sqrt((n-2)/(1-r^2))`` is Student-t with
    ``n-2`` degrees of freedom, so the p-value is the exact beta tail, not the
    Fisher-z normal approximation (which is noticeably off below n ~ 50).

    Returns:
        (r, p). ``p`` is 1.0 when the test is undefined (n < 3) or r is 0,
        and 0.0 for a perfect line (r snapped to +/-1).

    Raises:
        ValueError: On a length mismatch or a non-finite value.
    """
    n = len(x)
    r = pearson_corr(x, y)
    if n < 3 or r == 0.0:
        return r, 1.0
    if r >= 1.0 - _SNAP:
        return 1.0, 0.0
    if r <= -1.0 + _SNAP:
        return -1.0, 0.0

    df = n - 2
    t2 = r * r * df / (1.0 - r * r)
    # P(|T_df| > |t|) = I_{df/(df+t^2)}(df/2, 1/2).
    p = _betai(df / 2.0, 0.5, df / (df + t2))
    return r, min(1.0, max(0.0, p))


def _constant(v: Sequence[float] | np.ndarray, mean: float, ss: float) -> bool:
    """Is every value equal? *ss* is the sum of squared deviations from *mean*.

    The mean of n copies of 0.1 can round off 0.1, and two such residues
    correlate as +/-1. The exact scan runs only when *ss* is that small.
    """
    noise = _FLAT_REL * mean
    return ss <= len(v) * noise * noise and min(v) == max(v)


def _pearson_py(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    if not (all(map(math.isfinite, x)) and all(map(math.isfinite, y))):
        raise ValueError("non-finite value in correlation input")
    n = len(x)
    if n < 2:
        return 0.0

    mx = math.fsum(x) / n
    my = math.fsum(y) / n
    sxy = sxx = syy = 0.0
    for xi, yi in zip(x, y, strict=True):
        dx = xi - mx
        dy = yi - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy

    if _constant(x, mx, sxx) or _constant(y, my, syy):
        return 0.0

    den = math.sqrt(sxx * syy)
    return sxy / den if den > 0.0 else 0.0


def _pearson_np(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite value in correlation input")

    ma = float(a.mean())
    mb = float(b.mean())
    da = a - ma
    db = b - mb
    saa = float(da @ da)
    sbb = float(db @ db)
    if _constant(a, ma, saa) or _constant(b, mb, sbb):
        return 0.0

    den = math.sqrt(saa * sbb)
    return float(da @ db) / den if den > 0.0 else 0.0


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _BETA_MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _BETA_EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


__all__ = ["pearson_corr", "pearson_test"]
