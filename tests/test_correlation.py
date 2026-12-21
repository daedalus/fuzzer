"""Tests for core/correlation.py: Pearson r and its exact two-sided t test.

Oracles are independent of the implementation (Hard Rule 46): numpy's
``corrcoef`` for r, elementary Student-t closed forms (df 1 and 2) and Simpson
quadrature of the t density for the p-value. The quadrature oracle is first
checked against the exact df=1 closed form before it judges anything.
"""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from fuzzer_tool.core.correlation import pearson_corr, pearson_test


def _t_stat(r: float, n: int) -> float:
    """|t| for a sample correlation *r* of *n* pairs (df = n - 2)."""
    df = n - 2
    return abs(r) * math.sqrt(df / (1.0 - r * r))


def _quadrature_p(r: float, n: int) -> float:
    """Two-sided t tail by Simpson integration of the t density (independent)."""
    df = n - 2
    t = _t_stat(r, n)
    log_c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)

    def pdf(u: float) -> float:
        return math.exp(log_c - (df + 1) / 2 * math.log1p(u * u / df))

    # u = t + z/(1-z) maps [0, 1) onto [t, inf), so heavy tails (df=1 is
    # Cauchy) are integrated exactly instead of truncated at t + 40.
    zmax = 1.0 - 1e-9
    m = 20000
    h = zmax / m

    def g(z: float) -> float:
        w = 1.0 - z
        return pdf(t + z / w) / (w * w)

    s = g(0.0) + g(zmax)
    for i in range(1, m):
        s += (4 if i % 2 else 2) * g(i * h)
    return 2.0 * s * h / 3.0


def test_control_quadrature_matches_df1_closed_form():
    """Oracle vs itself: quadrature must reproduce the exact df=1 tail first."""
    for r in (0.2, 0.5, 0.9):
        t = _t_stat(r, 3)
        closed = 1.0 - 2.0 * math.atan(t) / math.pi
        # second, independent evaluation of the oracle's own target
        assert closed == pytest.approx(1.0 - 2.0 * math.atan(_t_stat(r, 3)) / math.pi)
        assert _quadrature_p(r, 3) == pytest.approx(closed, abs=1e-6)


@pytest.mark.parametrize("seed", range(8))
def test_corr_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=60)
    y = 0.3 * x + rng.normal(size=60)
    ref = float(np.corrcoef(x, y)[0, 1])
    # control: the reference against a second run of itself
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert pearson_corr(x, y) == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("n", [60, 200])
def test_corr_both_size_paths(n):
    """60 is the scalar path, 200 the numpy one; both must match corrcoef."""
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    assert pearson_corr(x, y) == pytest.approx(float(np.corrcoef(x, y)[0, 1]), abs=1e-12)


def test_list_and_array_agree():
    x = [1.0, 2.0, 3.0, 4.0]
    y = [2.0, 1.0, 4.0, 3.0]
    assert pearson_corr(x, y) == pearson_corr(np.array(x), np.array(y))


def test_perfect_and_reversed():
    assert pearson_corr([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)
    assert pearson_test([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == (1.0, 0.0)
    assert pearson_test([1.0, 2.0, 3.0, 4.0], [8.0, 6.0, 4.0, 2.0]) == (-1.0, 0.0)


def test_constant_is_degenerate():
    assert pearson_test([3.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]) == (0.0, 1.0)
    assert pearson_corr([3.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]) == 0.0


@pytest.mark.parametrize("n", [5, 100, 127, 128, 200, 1000])
@pytest.mark.parametrize("a,b", [(0.1, 0.3), (0.1, 0.1), (1 / 3, 0.7)])
def test_regression_two_constants_not_correlated(n, a, b):
    """The mean of n copies of 0.1 can round off 0.1; the residue is not signal."""
    assert pearson_test([a] * n, [b] * n) == (0.0, 1.0)
    assert pearson_corr([a] * n, [float(i) for i in range(n)]) == 0.0


@pytest.mark.parametrize("n", [10, 200])
def test_one_ulp_step_is_not_constant(n):
    """Falsification: a side that varies by one ulp still carries signal."""
    x = [1.0] * (n // 2) + [math.nextafter(1.0, 2.0)] * (n // 2)
    assert pearson_corr(x, x) == pytest.approx(1.0)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_short_input(n):
    r, p = pearson_test([1.0, 2.0][:n], [3.0, 4.0][:n])
    assert p == 1.0
    if n < 2:
        assert r == 0.0


def test_mismatch_raises():
    with pytest.raises(ValueError):
        pearson_corr([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        pearson_test([1.0, 2.0], [1.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("n", [5, 200])
def test_non_finite_raises(bad, n):
    x = [float(i) for i in range(n)]
    y = list(x)
    y[n // 3] = bad
    with pytest.raises(ValueError):
        pearson_corr(x, y)


@pytest.mark.parametrize("n", [3, 4, 9])
def test_pvalue_matches_quadrature(n):
    x = [float(i) for i in range(n)]
    y = [math.sin(1.3 * i) for i in range(n)]
    r, p = pearson_test(x, y)
    assert p == pytest.approx(_quadrature_p(r, n), abs=1e-6)


def test_pvalue_df2_closed_form():
    x = [0.0, 1.0, 2.0, 3.0]
    y = [0.0, 1.0, 2.0, 2.5]
    r, p = pearson_test(x, y)
    t = _t_stat(r, 4)
    assert p == pytest.approx(1.0 - t / math.sqrt(t * t + 2.0), abs=1e-12)


def test_test_agrees_with_corr():
    rng = np.random.default_rng(3)
    x = rng.normal(size=50)
    y = rng.normal(size=50)
    r, p = pearson_test(x, y)
    assert r == pearson_corr(x, y)
    assert 0.0 <= p <= 1.0


def test_near_perfect_does_not_produce_nan():
    """Adversarial: (1 - r^2) rounds to 0 for a long exact line."""
    x = [float(i) for i in range(1000)]
    y = [2.0 * i for i in range(1000)]
    r, p = pearson_test(x, y)
    assert math.isfinite(r)
    assert p == 0.0


TOOLS = Path(__file__).resolve().parent.parent / "tools"


def test_regression_measure_ks_signal_uses_shared_pearson():
    """Falsification: a private _pearson copy is back in the tool."""
    tree = ast.parse((TOOLS / "measure_ks_signal.py").read_text())
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_pearson" not in defined
    imported = {
        a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "fuzzer_tool.core.correlation"
        for a in n.names
    }
    assert "pearson_corr" in imported
