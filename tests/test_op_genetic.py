"""Tests for OpGeneticScheduler: GA over operator plans (de Miquel port).

Spec source: docs/handover/handover_arc_solver_survey_2026-12-02.md §4 P1 —
population of N plans (≤ 8 ops each), fitness-proportional selection,
single-point crossover + point mutation, elitism 4, fitness = windowed mean
of the plan's realized reward. Expected values derived from the spec, not
echoed from the implementation.
"""

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.op_genetic import (
    ELITE,
    MUTATE_P,
    PLAN_MAX,
    POP_SIZE,
    OpGeneticScheduler,
)
from tests.support.scripted_rng import ScriptedRng

OPS = ["flip", "havoc", "splice"]


def _sched(rng=None, **kw):
    kw.setdefault("pop_size", 4)
    kw.setdefault("plan_max", 3)
    kw.setdefault("elite", 1)
    return OpGeneticScheduler(rng=rng if rng is not None else RandPool(seed=1), **kw)


class TestContract:
    def test_requires_rng(self):
        with pytest.raises(ValueError):
            OpGeneticScheduler(rng=None)

    def test_bad_params_rejected(self):
        with pytest.raises(ValueError):
            OpGeneticScheduler(rng=RandPool(seed=1), pop_size=1)
        with pytest.raises(ValueError):
            OpGeneticScheduler(rng=RandPool(seed=1), plan_max=0)
        with pytest.raises(ValueError):
            OpGeneticScheduler(rng=RandPool(seed=1), elite=0)

    def test_empty_ops_returns_empty(self):
        assert _sched().select_op([]) == ""

    def test_single_op_returned_without_draw(self):
        assert _sched(rng=ScriptedRng()).select_op(["flip"]) == "flip"

    def test_init_arm_is_a_noop(self):
        """Plans are drawn from the live dispatch list, not the registry."""
        s = _sched()
        s.init_arm("flip")
        assert s.bandit_stats()["population"] == []

    def test_record_before_any_selection_is_ignored(self):
        s = _sched()
        s.record("flip", True)
        assert s.bandit_stats()["fitness"] == []

    def test_record_feeds_fitness(self):
        s = _sched(
            rng=ScriptedRng(
                randints=[1, 1, 1, 1],
                choice_idxs=[0, 1, 2, 0],
                # arm(0.0) -> slot0 ("flip",); window: mean of (1.0, 0.0).
                # Next select: retire writes 0.5 to slot0; evolve (p1 0.0,
                # p2 0.9, mut rolls 0.9/0.9); rearm 0.0.
                randoms=[0.0, 0.0, 0.9, 0.9, 0.9, 0.0],
            )
        )
        assert s.select_op(OPS) == "flip"
        s.record("flip", True, weight=1.0)
        s.record("havoc", False, weight=1.0)
        assert s.select_op(OPS) == "flip"  # retire + evolve + rearm
        st = s.bandit_stats()
        assert st["fitness"][0] == pytest.approx(0.5)
        assert st["population"][0] == ("flip",)


class TestDeterminism:
    def test_scripted_plan_sequence(self):
        """Hard Rule 39: the exact RNG call sequence and the exact plan
        content it produces. pop_size=4, plan_max=3.

        Init population: 4 x randint(1, 3) -> [2, 2, 2, 2]; then 2
        choice() per plan with choice_idxs cycling 0, 1, 2 -> plans
        (flip, havoc), (havoc, splice), (splice, flip), (flip, havoc).
        Arm: random() = 0.0 -> fitness-tied uniform walk picks plan 0.
        """
        s = _sched(
            rng=ScriptedRng(
                randints=[2, 2, 2, 2],
                choice_idxs=[0, 1, 1, 2, 2, 0, 0, 1],
                randoms=[0.0],
            )
        )
        assert s.select_op(OPS) == "flip"
        assert s.select_op(OPS) == "havoc"
        st = s.bandit_stats()
        assert st["population"][0] == ("flip", "havoc")

    def test_plan_exhaustion_rearms_and_retires(self):
        """A 2-op plan pops two ops; the third select_op retires it (fitness
        lands), evolves, and arms the next plan."""
        s = _sched(
            rng=ScriptedRng(
                randints=[2, 2, 2, 2, 1, 1],
                choice_idxs=[0, 1, 1, 2, 2, 0, 0, 1],
                # arm plan0 (0.0); retire -> parent picks (0.0 -> slot0,
                # 0.9 -> slot0 too, weight-dominated); two children, each
                # crossover cut randint(1,1)=1; two mutation rolls (0.9,
                # 0.9 >= MUTATE_P -> no mutation); arm (0.0).
                randoms=[0.0, 0.0, 0.9, 0.9, 0.9, 0.0],
            )
        )
        s.select_op(OPS)  # plan0[0]
        s.select_op(OPS)  # plan0[1]
        s.record("flip", True, weight=1.0)
        s.record("havoc", True, weight=1.0)
        s.select_op(OPS)  # retire + evolve + arm
        st = s.bandit_stats()
        assert st["generation"] == 1
        # Retired plan0 fitness 1.0 survived into the population.
        assert pytest.approx(1.0) in st["fitness"]

    def test_ops_not_in_dispatch_skip_forward(self):
        """A plan op unavailable for the current input is skipped; the plan
        still pops its available ops."""
        s = _sched(
            rng=ScriptedRng(
                randints=[2, 2, 2, 2],
                # plan0 = (flip, splice) over [flip, splice].
                choice_idxs=[0, 1, 1, 0, 0, 1, 1, 0],
                randoms=[0.0],
            )
        )
        assert s.select_op(["flip", "splice"]) == "flip"
        assert s.select_op(["flip"]) == "flip"  # splice unavailable now


class TestEvolution:
    def test_constant_rewards_do_not_converge(self):
        """FALSIFICATION: uniform rewards make selection uniform, so the
        population must keep more than one distinct plan well past the
        first generations."""
        s = _sched(pop_size=16)
        for _ in range(200):
            op = s.select_op(OPS)
            s.record(op, True, weight=1.0)
        plans = s.bandit_stats()["population"]
        assert len(set(plans)) > 1
        assert s.bandit_stats()["generation"] >= 1

    def test_unavailable_plan_retires_immediately(self):
        """ADVERSARIAL: a dispatch sharing no op with any population plan
        retires, evolves, then arms a fresh plan drawn from that dispatch
        without crashing or looping."""
        s = _sched(
            rng=ScriptedRng(
                # 4 plan lens; 2 crossover cuts; 1 fresh-plan length.
                randints=[2, 2, 2, 2, 1, 1, 1],
                choice_idxs=[0, 1, 1, 2, 2, 0, 0, 1, 0],
                # arm(0.0); retire; evolve: p1 0.0, p2 0.9, mut rolls 0.9
                # and 0.9; rearm 0.0; fresh plan's single choice -> zip.
                randoms=[0.0, 0.0, 0.9, 0.9, 0.9, 0.0],
            )
        )
        assert s.select_op(OPS) == "flip"  # plan0 = (flip, havoc)
        # Dispatch shares no op with any population plan.
        assert s.select_op(["zip", "zap"]) == "zip"
        st = s.bandit_stats()
        assert st["generation"] == 1

    def test_crossover_short_plans(self):
        """ADVERSARIAL: two length-1 plans have no crossover cut; the child
        falls back to the parent clone (and mutation carries variation)."""
        s = _sched(
            rng=ScriptedRng(
                randints=[1, 1],
                choice_idxs=[0, 1],
                # arm(0.0) -> ("flip",); pop; retire; evolve: p1 0.0, p2
                # 0.9, no cut (len-1), one child (pop 2 - elite 1), mut
                # roll 0.9 (no mutation); rearm 0.0.
                randoms=[0.0, 0.0, 0.9, 0.9, 0.0],
            ),
            pop_size=2,
        )
        assert s.select_op(OPS) == "flip"
        s.record("flip", True)
        assert s.select_op(OPS) == "flip"  # retire + evolve + rearm
        st = s.bandit_stats()
        for plan in st["population"]:
            assert 0 < len(plan) <= 3
            assert all(op in OPS for op in plan)

    def test_aa_identical_instances_identical_population(self):
        """Hard Rule 46: same seed, same rewards, same population."""
        a = _sched(pop_size=8, rng=RandPool(seed=42))
        b = _sched(pop_size=8, rng=RandPool(seed=42))
        for _ in range(120):
            op = a.select_op(OPS)
            assert op == b.select_op(OPS)
            ok = op == "flip"
            a.record(op, ok, weight=1.0)
            b.record(op, ok, weight=1.0)
        assert a.bandit_stats() == b.bandit_stats()

    def test_defaults_match_the_spec(self):
        s = OpGeneticScheduler(rng=RandPool(seed=1))
        assert POP_SIZE == 64
        assert PLAN_MAX == 8
        assert ELITE == 4
        assert 0.0 < MUTATE_P < 1.0
        assert s.bandit_stats()["generation"] == 0
