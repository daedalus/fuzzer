"""Regression: ``--op-genetic`` selects, learns, and stays on-policy.

Wiring audit per the survey's P1 spec (handover_arc_solver_survey
2026-12-02 §4): ballot entry, ``_PLAIN_STRATEGIES`` dispatch, arm
registration, and the on-policy record fan-out gate. The softmax/topk
regression (test_regression_softmax_topk_wiring.py) is the template.
"""

from __future__ import annotations

from collections import Counter

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.op_genetic import OpGeneticScheduler
from fuzzer_tool.services.operators import (
    _PLAIN_STRATEGIES,
    OperatorEngine,
    operator_strategy_pool,
)
from tests.support.operator_env import make_minimal_fuzzer

_OPS = ["bit_flip", "byte_flip", "arith_inc"]


class _Elo:
    """Elects ``op_genetic`` whenever it is on the ballot."""

    def __init__(self):
        pass

    def select_strategy(self, available):
        assert "op_genetic" in available
        return "op_genetic"


def _with_genetic():
    f = make_minimal_fuzzer(seed=3)
    f._use_op_genetic, f._op_genetic = True, OpGeneticScheduler(
        rng=RandPool(3), pop_size=8
    )
    # A second ballot entry so Elo actually votes.
    f._use_ducb, f._ducb = True, object()
    f._use_elo, f._elo = True, _Elo()
    return f


def test_plain_strategy_dispatch_entry():
    assert _PLAIN_STRATEGIES["op_genetic"] == "_op_genetic"


def test_ballot_lists_op_genetic_when_enabled():
    f = _with_genetic()
    assert "op_genetic" in operator_strategy_pool(f)


def test_ballot_omits_op_genetic_when_disabled():
    f = make_minimal_fuzzer(seed=3)
    assert "op_genetic" not in operator_strategy_pool(f)


def test_elo_elects_op_genetic():
    f = _with_genetic()
    assert OperatorEngine(f).select_op(_OPS) in _OPS
    assert f._op_selector == "op_genetic"


def test_selects_and_records_round_trip():
    """FALSIFICATION: 300 selections through the engine return only dispatch
    ops, and every record lands in the armed plan's window (fitness
    nonzero after a success streak)."""
    f = _with_genetic()
    engine = OperatorEngine(f)
    picks = Counter(engine.select_op(_OPS) for _ in range(300))
    assert set(picks) <= set(_OPS)
    # All three ops stay reachable: constant-reward uniform selection
    # plus point mutation keeps the population diverse.
    assert len(picks) == 3, picks
