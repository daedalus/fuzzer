"""Minimax ordering search for comparison walls (alpha-beta).

Fuzzer (max) picks the next comparison; target (min) picks one to deny.
Each pick adds its reward to the fuzzer and subtracts it for the target:

    max: +r(c) + value(rest)      min: -r(c) + value(rest)

A child's window must be shifted by that reward, else cutoffs are unsound:

    max: child window (alpha - r, beta - r)
    min: child window (alpha + r, beta + r)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import Enum

_TAINT_WEIGHT = 2.0
_NO_TAINT_SCORE = 0.5
# All scores are multiples of this, so (a, a + _GRID) is a null window.
_GRID = 0.5


class Prune(Enum):
    """Search mode."""

    NONE = "none"  # full minimax, the reference
    AB = "alpha_beta"
    PVS = "pvs"  # first child full window, the rest null window


class Order(Enum):
    """Move order within a node."""

    GIVEN = "given"
    REWARD = "reward"  # widest taint first: best for both sides


def wall_score(offsets: list[tuple[int, ...]]) -> float:
    """Solvability of conditions taken in order; overlap with earlier ones costs.

    Example: (0, 1) then (1, 2) -> 2*2 + (2*1 - 1) = 5.
    """
    covered: set[int] = set()
    score = 0.0
    for offs in offsets:
        if not offs:
            score += _NO_TAINT_SCORE
            continue

        overlap = len(covered.intersection(offs))
        score += (len(offs) - overlap) * _TAINT_WEIGHT - overlap
        covered.update(offs)

    return score


def wall_search(
    offsets: list[tuple[int, ...]],
    depth: int,
    prune: Prune = Prune.AB,
    order: Order = Order.GIVEN,
) -> tuple[float, tuple[int, ...], int]:
    """Search the pick order of one wall component.

    Args:
        offsets: Taint offsets per condition.
        depth: Plies to search.
        prune: Search mode.
        order: Move order; PVS pays off only with a good one.

    Returns:
        (value, order of indices, nodes visited). Picks come first; conditions
        left at the depth limit follow in input order.
    """
    reward = [wall_score([o]) for o in offsets]
    nodes = 0

    # Decided once, not per node.
    if order is Order.REWARD:

        def moves(rem: tuple[int, ...]) -> Sequence[int]:
            return sorted(rem, key=lambda i: -reward[i])
    else:

        def moves(rem: tuple[int, ...]) -> Sequence[int]:
            return rem

    pvs = prune is Prune.PVS

    def probe(
        sub: tuple[int, ...],
        d: int,
        lo: float,
        hi: float,
        r: float,
        is_max: bool,
        alpha: float,
        beta: float,
    ) -> tuple[float, tuple[int, ...]]:
        """Null-window search; re-search in full only if it beats the bound."""
        nlo, nhi = (lo, lo + _GRID) if is_max else (hi - _GRID, hi)
        val, seq = rec(sub, d - 1, nlo, nhi, not is_max)
        val += r
        if alpha < val < beta:
            val, seq = rec(sub, d - 1, lo, hi, not is_max)
            val += r

        return val, seq

    def rec(
        rem: tuple[int, ...], d: int, alpha: float, beta: float, is_max: bool
    ) -> tuple[float, tuple[int, ...]]:
        nonlocal nodes
        nodes += 1
        if d == 0 or not rem:
            return wall_score([offsets[i] for i in rem]), rem

        sign = 1 if is_max else -1
        best = -math.inf if is_max else math.inf
        best_seq: tuple[int, ...] = rem
        for k, i in enumerate(moves(rem)):
            r = sign * reward[i]
            sub = tuple(j for j in rem if j != i)
            # child window = (alpha - r, beta - r); max: r > 0, min: r < 0
            lo, hi = alpha - r, beta - r
            if pvs and k:
                val, seq = probe(sub, d, lo, hi, r, is_max, alpha, beta)
            else:
                val, seq = rec(sub, d - 1, lo, hi, not is_max)
                val += r

            if val * sign > best * sign:
                best, best_seq = val, (i, *seq)
            if is_max:
                alpha = max(alpha, best)
            else:
                beta = min(beta, best)
            if prune is not Prune.NONE and beta <= alpha:
                break

        return best, best_seq

    value, picked = rec(tuple(range(len(offsets))), depth, -math.inf, math.inf, True)
    return value, picked, nodes
