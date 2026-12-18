"""``core/exact_tests.py::cmh_test``: Cochran-Mantel-Haenszel over strata.

Ported from hiv_research (``src/lib/stats.py::cmh_test``), scipy removed.
The oracle recomputes the statistic in ``Fraction`` arithmetic from the
textbook formula; p-values are checked against printed chi-square(1)
critical values, which share no code with ``erfc``. Rule 46: the oracle is
first run against itself on a reordering it must treat identically.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from fuzzer_tool.core.exact_tests import chi2_1_sf, cmh_test, fisher_exact

# chi-square(1) upper critical values from printed tables: (x, P(X >= x)).
_CHI2_1_TABLE = ((3.841459, 0.05), (6.634897, 0.01), (10.827566, 0.001))


def _oracle(tables) -> Fraction:
    """Sum_k (a - E[a]) squared over Sum_k Var[a], hypergeometric moments."""
    num = Fraction(0)
    var = Fraction(0)
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        r1, c1 = a + b, a + c
        num += a - Fraction(r1 * c1, n)
        var += Fraction(r1 * c1 * (n - r1) * (n - c1), n * n * (n - 1))
    return num * num / var if var else Fraction(0)


def test_oracle_control_order_invariant():
    # Rule 46: the oracle must give the same answer on reordered strata.
    tables = [(8, 2, 2, 8), (3, 7, 1, 9), (5, 5, 4, 6)]
    assert _oracle(tables) == _oracle(tables[::-1])


def test_matches_oracle():
    tables = [(8, 2, 2, 8), (3, 7, 1, 9), (5, 5, 4, 6)]
    assert cmh_test(tables).stat == pytest.approx(float(_oracle(tables)), rel=1e-12)


def test_hand_formula_and_direction():
    # Two strata [[8,2],[2,8]]: delta 3 each, variance 25/19 each.
    r = cmh_test([(8, 2, 2, 8), (8, 2, 2, 8)])
    assert r.stat == pytest.approx(36 / (50 / 19))
    assert r.sign == 1

    flipped = cmh_test([(2, 8, 8, 2), (2, 8, 8, 2)])
    assert flipped.stat == pytest.approx(r.stat)
    assert flipped.sign == -1


@pytest.mark.parametrize(("x", "p"), _CHI2_1_TABLE)
def test_p_matches_chi2_table(x, p):
    assert chi2_1_sf(x) == pytest.approx(p, rel=1e-5)


def test_falsification_pure_confounding_is_null():
    # Odds ratio 1 in every stratum, yet the pooled table is strongly
    # associated: Simpson's mixture. CMH must not report it.
    tables = [(1, 9, 9, 81), (81, 9, 9, 1)]
    r = cmh_test(tables)
    assert r.stat == 0.0
    assert r.p == 1.0
    assert fisher_exact(82, 18, 18, 82) < 1e-10


def test_adversarial_degenerate_strata():
    assert cmh_test([]) == (0.0, 1.0, 0)
    assert cmh_test([(1, 0, 0, 0)]) == (0.0, 1.0, 0)
    assert cmh_test([(0, 0, 0, 0), (0, 0, 0, 0)]) == (0.0, 1.0, 0)
    # Constant margin: no variance, no evidence.
    assert cmh_test([(5, 5, 0, 0)]) == (0.0, 1.0, 0)


def test_adversarial_negative_cell_raises():
    with pytest.raises(ValueError, match="negative"):
        cmh_test([(1, -1, 2, 3)])


def test_one_stratum_is_scaled_pearson():
    # Independent identity: one stratum's MH chi2 = (n-1)/n * Pearson chi2.
    a, b, c, d = 12, 3, 4, 11
    n = a + b + c + d
    pearson = n * (a * d - b * c) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    assert cmh_test([(a, b, c, d)]).stat == pytest.approx(pearson * (n - 1) / n)
