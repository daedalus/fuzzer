"""Wall alpha-beta must equal full minimax.

The old search passed the unshifted (alpha, beta) window to a child whose
value is then offset by the pick's reward, so cutoffs were unsound: ~49% of
random 5-condition walls got a wrong value.
"""

from __future__ import annotations

import math
import random
from functools import cache

import pytest

from fuzzer_tool.core.cond_stmt import CondState, CondStmt, CondStmtBase
from fuzzer_tool.core.smt_solver import Z3Solver
from fuzzer_tool.core.wall_search import Order, Prune, wall_score, wall_search

# Old window handling gave 6.0 here; full minimax gives 2.0.
_UNSOUND_WALL = [(9,), (6,), (1, 6), (0, 10), (9,)]
_FIXTURES = 300
_WALL_SIZE = 5
_OFFSET_SPACE = 12
_MAX_TAINT = 4


def _truth(offs: list[tuple[int, ...]], depth: int) -> float:
    """Unpruned minimax over (remaining set, depth, turn); independent of wall_search."""
    reward = [wall_score([o]) for o in offs]

    @cache
    def val(rem: frozenset[int], d: int, mx: bool) -> float:
        if d == 0 or not rem:
            return wall_score([offs[i] for i in sorted(rem)])
        sign = 1 if mx else -1
        vals = [sign * reward[i] + val(rem - {i}, d - 1, not mx) for i in rem]
        return max(vals) if mx else min(vals)

    return val(frozenset(range(len(offs))), depth, True)


def _old_window_value(offs: list[tuple[int, ...]], depth: int) -> float:
    """The pre-fix search, kept to prove the pinned fixture discriminates."""
    reward = [wall_score([o]) for o in offs]

    def rec(rem, d, alpha, beta, mx):
        if d == 0 or not rem:
            return wall_score([offs[i] for i in rem])
        best = -math.inf if mx else math.inf
        for k, i in enumerate(rem):
            v = rec(rem[:k] + rem[k + 1 :], d - 1, alpha, beta, not mx)
            if mx:
                best = max(best, v + reward[i])
                alpha = max(alpha, best)
            else:
                best = min(best, v - reward[i])
                beta = min(beta, best)
            if beta <= alpha:
                break
        return best

    return rec(tuple(range(len(offs))), depth, -math.inf, math.inf, True)


def _walls() -> list[list[tuple[int, ...]]]:
    rng = random.Random(2)
    return [
        [
            tuple(sorted(rng.sample(range(_OFFSET_SPACE), rng.randint(1, _MAX_TAINT))))
            for _ in range(_WALL_SIZE)
        ]
        for _ in range(_FIXTURES)
    ]


def test_regression_pinned_wall_value():
    assert _old_window_value(_UNSOUND_WALL, _WALL_SIZE) != _truth(_UNSOUND_WALL, _WALL_SIZE)
    value, _, _ = wall_search(_UNSOUND_WALL, _WALL_SIZE, Prune.AB)
    assert value == _truth(_UNSOUND_WALL, _WALL_SIZE)


def test_regression_ab_equals_truth():
    for offs in _walls():
        value, _, _ = wall_search(offs, _WALL_SIZE, Prune.AB)
        assert value == _truth(offs, _WALL_SIZE)


def test_regression_ab_order_equals_full():
    for offs in _walls():
        _, order_ab, _ = wall_search(offs, _WALL_SIZE, Prune.AB)
        _, order_full, _ = wall_search(offs, _WALL_SIZE, Prune.NONE)
        assert order_ab == order_full


def test_falsify_ab_prunes():
    # A search that never cuts would pass the tests above trivially.
    nodes_ab = sum(wall_search(o, _WALL_SIZE, Prune.AB)[2] for o in _walls())
    nodes_full = sum(wall_search(o, _WALL_SIZE, Prune.NONE)[2] for o in _walls())
    assert nodes_ab < nodes_full


@pytest.mark.parametrize("depth", [1, 2, 3, 7])
def test_adversarial_depth(depth):
    # depth < n leaves a tail; depth > n is capped by the empty set.
    for offs in _walls()[:50]:
        value, order, _ = wall_search(offs, depth, Prune.AB)
        assert value == _truth(offs, depth)
        assert sorted(order) == list(range(len(offs)))


@pytest.mark.parametrize(
    "offs",
    [
        [(0,)] * 5,
        [()] * 5,
        [(0, 0, 1), (0, 1, 1), (1,)],
        [(0, 1, 2, 3)] + [(i,) for i in range(4)],
        [tuple(range(8))] * 3,
    ],
)
def test_adversarial_shapes(offs):
    # Ties, empty taint, duplicate offsets inside one condition.
    value, order, _ = wall_search(offs, len(offs), Prune.AB)
    assert value == _truth(offs, len(offs))
    assert order == wall_search(offs, len(offs), Prune.NONE)[1]


def test_solver_head_matches_search():
    def cond(i: int, offs: tuple[int, ...]) -> CondStmt:
        base = CondStmtBase(cmpid=i, op_a=b"\x00", op_b=b"\x01", width=1, result=1, pc=None)
        return CondStmt(base=base, offsets=offs, state=CondState.UNSOLVED)

    conds = [cond(i, o) for i, o in enumerate(_UNSOUND_WALL)]
    got = Z3Solver.__new__(Z3Solver)._alpha_beta_wall(conds, 4, len(conds))
    comps = {tuple(sorted(c.offsets)) for c in got}
    assert comps == {tuple(o) for o in _UNSOUND_WALL}
    assert len(got) == len(conds)


# ═══════════════════════════════════════════════════════════════════
# PVS + reward ordering: same value as full minimax, fewer nodes
# ═══════════════════════════════════════════════════════════════════

_MODES = [
    (Prune.PVS, Order.GIVEN),
    (Prune.PVS, Order.REWARD),
    (Prune.AB, Order.REWARD),
]


@pytest.mark.parametrize(("prune", "order"), _MODES)
def test_pvs_value_equals_truth(prune, order):
    for offs in _walls():
        value, _, _ = wall_search(offs, _WALL_SIZE, prune, order)
        assert value == _truth(offs, _WALL_SIZE)


def test_pvs_order_equals_ab_same_ordering():
    for offs in _walls():
        for order in Order:
            _, got, _ = wall_search(offs, _WALL_SIZE, Prune.PVS, order)
            _, want, _ = wall_search(offs, _WALL_SIZE, Prune.AB, order)
            assert got == want


def test_control_ab_equals_itself():
    # Rule 46: the oracle side must pass against a second run of itself.
    for offs in _walls()[:50]:
        assert wall_search(offs, _WALL_SIZE, Prune.AB) == wall_search(offs, _WALL_SIZE, Prune.AB)


def test_falsify_order_and_pvs_cut_nodes():
    def total(prune, order):
        return sum(wall_search(o, _WALL_SIZE, prune, order)[2] for o in _walls())

    ab = total(Prune.AB, Order.GIVEN)
    assert total(Prune.AB, Order.REWARD) < ab
    assert total(Prune.PVS, Order.REWARD) < ab


@pytest.mark.parametrize(("prune", "order"), _MODES)
@pytest.mark.parametrize("depth", [1, 2, 3, 7])
def test_adversarial_pvs_depth(prune, order, depth):
    for offs in _walls()[:50]:
        value, picked, _ = wall_search(offs, depth, prune, order)
        assert value == _truth(offs, depth)
        assert sorted(picked) == list(range(len(offs)))


@pytest.mark.parametrize(("prune", "order"), _MODES)
@pytest.mark.parametrize(
    "offs",
    [
        [(0,)] * 5,
        [()] * 5,
        [(0, 0, 1), (0, 1, 1), (1,)],
        [tuple(range(8))] * 3,
        [(0,)],
    ],
)
def test_adversarial_pvs_shapes(prune, order, offs):
    value, _, _ = wall_search(offs, len(offs), prune, order)
    assert value == _truth(offs, len(offs))
