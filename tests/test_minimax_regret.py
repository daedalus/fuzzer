"""Minimax regret: ratio regret per cell, mixed-strategy minimax over arms.

Oracle for the mixture is a brute-force simplex grid, independent of the solver.
The worked example is Savage's investor table from Wikipedia "Regret (decision
theory)": pure minimax regret 5 (bonds), mixed 61.1% stocks / 38.9% money
market gives 4.28.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

from fuzzer_tool.core.minimax_regret import mixed_minimax, ratio_regret

# arms x states: rise, static, fall
_INVESTOR = {
    "stocks": {"rise": 7.0, "static": 0.0, "fall": 0.0},
    "bonds": {"rise": 5.0, "static": 1.0, "fall": 4.0},
    "money": {"rise": 0.0, "static": 2.0, "fall": 11.0},
}
_PURE_VALUE = 5.0
_GRID = 100
_TOL = 0.02


def _worst(risk: dict, w: dict[str, float]) -> float:
    states = {s for row in risk.values() for s in row}
    return max(sum(w.get(a, 0.0) * risk[a][s] for a in risk) for s in states)


def _grid_value(risk: dict) -> float:
    """Best worst-state regret over every mixture on a 1/_GRID simplex grid."""
    arms = list(risk)
    best = math.inf
    for cuts in itertools.combinations_with_replacement(range(_GRID + 1), len(arms) - 1):
        edges = (0, *cuts, _GRID)
        w = {a: (edges[i + 1] - edges[i]) / _GRID for i, a in enumerate(arms)}
        best = min(best, _worst(risk, w))
    return best


def test_investor_value_matches_grid_oracle():
    _, worst = mixed_minimax(_INVESTOR)
    assert worst == pytest.approx(_grid_value(_INVESTOR), abs=_TOL)
    assert worst < _PURE_VALUE


def test_investor_weights_match_page():
    w, _ = mixed_minimax(_INVESTOR)
    assert w["stocks"] == pytest.approx(11 / 18, abs=0.03)
    assert w["money"] == pytest.approx(7 / 18, abs=0.03)
    assert w["bonds"] == pytest.approx(0.0, abs=0.03)
    assert sum(w.values()) == pytest.approx(1.0)


def test_returned_worst_is_the_mixture_worst():
    w, worst = mixed_minimax(_INVESTOR)
    assert worst == pytest.approx(_worst(_INVESTOR, w))


def test_control_deterministic():
    assert mixed_minimax(_INVESTOR) == mixed_minimax(_INVESTOR)


def test_falsify_pure_optimum_stays_pure():
    risk = {"a": {"t1": 0.0, "t2": 0.0}, "b": {"t1": 0.5, "t2": 0.2}}
    w, worst = mixed_minimax(risk)
    assert worst == pytest.approx(0.0, abs=_TOL)
    assert w["a"] > 1 - _TOL


def test_falsify_mixture_never_beats_true_value():
    rng = random.Random(7)
    for _ in range(5):
        risk = {f"a{i}": {f"t{j}": rng.random() for j in range(3)} for i in range(3)}
        _, worst = mixed_minimax(risk)
        assert worst >= _grid_value(risk) - _TOL
        assert worst <= min(max(r.values()) for r in risk.values()) + 1e-9


@pytest.mark.parametrize(
    "risk",
    [
        {"a": {"t": 0.3}},
        {"a": {"t1": 0.1, "t2": 0.9}},
        {"a": {"t": 0.0}, "b": {"t": 0.0}},
    ],
)
def test_adversarial_degenerate_shapes(risk):
    w, worst = mixed_minimax(risk)
    assert sum(w.values()) == pytest.approx(1.0)
    assert worst == pytest.approx(min(max(r.values()) for r in risk.values()), abs=_TOL)


def test_adversarial_empty():
    assert mixed_minimax({}) == ({}, 0.0)


def test_adversarial_ragged_rejected():
    with pytest.raises(ValueError, match="target"):
        mixed_minimax({"a": {"t1": 0.1}, "b": {"t1": 0.1, "t2": 0.2}})


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_adversarial_non_finite_rejected(bad):
    with pytest.raises(ValueError, match="finite"):
        mixed_minimax({"a": {"t": bad}})


def test_adversarial_wide_matrix_bounded():
    rng = random.Random(3)
    risk = {f"a{i}": {f"t{j}": rng.random() for j in range(20)} for i in range(50)}
    _, worst = mixed_minimax(risk)
    assert worst <= min(max(r.values()) for r in risk.values()) + 1e-9


def test_ratio_regret_by_hand():
    assert ratio_regret({"a": 10.0, "b": 5.0, "c": 0.0}) == {"a": 0.0, "b": 0.5, "c": 1.0}


def test_ratio_regret_scale_free():
    small = ratio_regret({"a": 10.0, "b": 5.0})
    big = ratio_regret({"a": 10000.0, "b": 5000.0})
    assert small == big


def test_adversarial_ratio_regret_all_zero_and_empty():
    assert ratio_regret({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}
    assert ratio_regret({}) == {}


def test_adversarial_ratio_regret_negative_rejected():
    with pytest.raises(ValueError, match="negative"):
        ratio_regret({"a": -1.0, "b": 2.0})
