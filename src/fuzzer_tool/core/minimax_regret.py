"""Minimax regret over an arm x target matrix (Savage 1951).

Pure functions, no fuzzer state (same split as ``core/set_cover.py``).

    payoff   edges per arm on one (target, seed) cell
    regret   1 - edges / best edges on that cell      (0 for the best arm)
    risk     risk[arm][target] = mean regret over seeds
    pick     argmin_i max_j risk[i][j]                (pure strategy)
    mixture  x minimizing max_j sum_i x_i risk[i][j]  (mixed strategy)

Subtracting the per-cell best makes targets comparable: raw edges differ in
scale by orders of magnitude, so maximin on them follows the smallest target.
A mixture can beat every pure pick: Savage's investor table gives 5 pure,
4.28 mixed.

The mixture is the row player's side of the zero-sum game "arm vs target",
solved by regret matching+ with linear averaging, both players alternating.
Deterministic, numpy, offline only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

# Alternating RM+ with linear averaging converges ~1/T; 2000 is far below
# the 0.02 test tolerance on 3x3 and costs ~0.1 s on 50x20.
_ITERS = 2000


def ratio_regret(payoff: Mapping[str, float]) -> dict[str, float]:
    """Regret of each arm on one cell: ``1 - payoff / best payoff``.

    Example: ``{"a": 10, "b": 5}`` -> ``{"a": 0.0, "b": 0.5}``. A cell where
    nobody scored has no regret to assign: all zeros.

    Raises:
        ValueError: on a negative or non-finite payoff.
    """
    if any(not math.isfinite(p) for p in payoff.values()):
        raise ValueError("payoff must be finite")
    if any(p < 0 for p in payoff.values()):
        raise ValueError("negative payoff")

    best = max(payoff.values(), default=0.0)
    if best == 0:
        return dict.fromkeys(payoff, 0.0)

    return {arm: 1.0 - p / best for arm, p in payoff.items()}


def mixed_minimax(risk: Mapping[str, Mapping[str, float]]) -> tuple[dict[str, float], float]:
    """Mixture over arms with the smallest worst-target regret.

    Args:
        risk: ``risk[arm][target]``, every arm on the same targets.

    Returns:
        ``(weights per arm summing to 1, worst-target regret of that mixture)``.
        The worst regret is evaluated exactly on the returned weights, so it
        is an upper bound on the game value whatever the convergence, and
        never above the best pure pick's.

    Raises:
        ValueError: ragged targets, or a non-finite entry.
    """
    if not risk:
        return {}, 0.0

    arms = list(risk)
    targets = sorted({t for row in risk.values() for t in row})
    if any(set(row) != set(targets) for row in risk.values()):
        raise ValueError("every arm needs the same target set")

    mat = np.array([[risk[a][t] for t in targets] for a in arms], dtype=float)
    if not np.isfinite(mat).all():
        raise ValueError("risk must be finite")

    weights = _solve(mat)
    worst = float((weights @ mat).max())

    # Never worse than the best pure pick, whatever the convergence.
    pure = int(np.argmin(mat.max(axis=1)))
    if mat[pure].max() <= worst:
        weights = np.eye(len(arms))[pure]
        worst = float(mat[pure].max())

    return dict(zip(arms, weights.tolist(), strict=True)), worst


def _strategy(pos: np.ndarray) -> np.ndarray:
    """Regret-matching strategy: positive parts, normalized; uniform if none."""
    total = pos.sum()
    if total <= 0:
        return np.full(pos.size, 1.0 / pos.size)

    strategy: np.ndarray = pos / total
    return strategy


def _solve(mat: np.ndarray) -> np.ndarray:
    """Row player's average strategy: min over x of max over targets of x @ mat."""
    n_arms, n_targets = mat.shape
    rx = np.zeros(n_arms)
    ry = np.zeros(n_targets)
    x = np.full(n_arms, 1.0 / n_arms)
    y = np.full(n_targets, 1.0 / n_targets)
    acc = np.zeros(n_arms)

    for step in range(1, _ITERS + 1):
        # Arms minimize regret, targets maximize it.
        ux = -(mat @ y)
        rx = np.maximum(rx + ux - x @ ux, 0.0)
        x = _strategy(rx)

        uy = x @ mat
        ry = np.maximum(ry + uy - y @ uy, 0.0)
        y = _strategy(ry)

        acc += step * x

    avg: np.ndarray = acc / acc.sum()
    return avg
