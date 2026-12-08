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
from enum import Enum

_TAINT_WEIGHT = 2.0
_NO_TAINT_SCORE = 0.5


class Prune(Enum):
    """Search mode."""

    NONE = "none"  # full minimax, the reference
    AB = "alpha_beta"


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
) -> tuple[float, tuple[int, ...], int]:
    """Search the pick order of one wall component.

    Args:
        offsets: Taint offsets per condition.
        depth: Plies to search.
        prune: Search mode.

    Returns:
        (value, order of indices, nodes visited). Picks come first; conditions
        left at the depth limit follow in input order.
    """
    reward = [wall_score([o]) for o in offsets]
    nodes = 0

    def rec(rem, d, alpha, beta, is_max):
        nonlocal nodes
        nodes += 1
        if d == 0 or not rem:
            return wall_score([offsets[i] for i in rem]), rem

        best = -math.inf if is_max else math.inf
        best_seq: tuple[int, ...] = rem
        for k, i in enumerate(rem):
            r = reward[i]
            sub = rem[:k] + rem[k + 1 :]
            if is_max:
                val, seq = rec(sub, d - 1, alpha - r, beta - r, False)
                val += r
                if val > best:
                    best, best_seq = val, (i, *seq)
                alpha = max(alpha, best)
            else:
                val, seq = rec(sub, d - 1, alpha + r, beta + r, True)
                val -= r
                if val < best:
                    best, best_seq = val, (i, *seq)
                beta = min(beta, best)
            if prune is Prune.AB and beta <= alpha:
                break

        return best, best_seq

    value, order = rec(tuple(range(len(offsets))), depth, -math.inf, math.inf, True)
    return value, order, nodes
