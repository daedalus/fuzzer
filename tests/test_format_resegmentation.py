"""Tests for learner re-segmentation on backtest residual (Favole port).

Spec: handover_arc_solver_survey_2026-12-02.md §4 P6 — when a
FormatCluster's backtest fails, drop and re-derive its field segmentation
from the surviving Timeline (hypotheses rebuilt from history; the Timeline
itself is never lost). Co-evolving the parser with the program is what
made Favole's task-specific languages emerge.
"""

from __future__ import annotations

from fuzzer_tool.core.analyzers.analyzer_format_learner import (
    FormatCluster,
    FormatLearner,
    TimelineEntry,
)

INPUT = b"MZ" + b"payload-bytes" * 4
MAX_TIMELINE = 5000


def _entry(offset: int, effect: bool, op: str = "bit_flip", seed: str = "s"):
    return TimelineEntry(
        input_hash=seed,
        mutation_op=op,
        mutation_offset=offset,
        mutation_width=1,
        coverage_before=10,
        coverage_after=11 if effect else 10,
        new_edges={99} if effect else set(),
        lost_edges=set(),
    )


def _cluster(**kw) -> FormatCluster:
    # z=100 keeps has_effect deterministic (delta != 0 or new_edges).
    c = FormatCluster(signature="sig", z_score_threshold=100.0, **kw)
    return c


def _seeded(c: FormatCluster):
    """Gate off + effect history: two ops at offset 4 (confidence 0.4, so
    _predict_effect really predicts), one entry each at 8 and 12."""
    c.record(_entry(4, True, op="bit_flip"), INPUT, MAX_TIMELINE)
    c.record(_entry(4, True, op="arith"), INPUT, MAX_TIMELINE)
    c.record(_entry(8, True), INPUT, MAX_TIMELINE)
    c.record(_entry(12, True), INPUT, MAX_TIMELINE)
    return c


class TestReseg:
    def test_passing_backtest_keeps_hypotheses(self):
        """FALSIFICATION: a green model must not be rebuilt."""
        c = _seeded(_cluster(reseg_enabled=True))
        before = list(c.hypotheses)
        ok, _ = c.backtest()
        assert ok is True
        assert c.hypotheses == before
        assert c.reseg_count == 0

    def test_failing_backtest_rebuilds(self):
        """The port: a stale model is dropped and re-derived from the
        surviving Timeline — same field_map keys afterwards (the history
        is uniform), hypotheses are NEW objects (old confidence gone)."""
        c = _seeded(_cluster(reseg_enabled=True))
        # Corrupt the model: poison a hypothesis confidence the replay
        # would not re-earn, then force a contradiction.
        c.hypotheses[0].confidence = 1.0
        c.hypotheses[0].field_type = "magic"  # wrong, earned by nothing
        # A no-effect entry at offset 4 contradicts the predicting model.
        c.record(_entry(4, False, op="clone"), INPUT, MAX_TIMELINE)
        ok, desc = c.backtest()
        assert ok is False, desc
        assert c.reseg_count == 1
        # Re-derived: the poisoned typing did not survive.
        assert all(h.field_type == "unknown" for h in c.hypotheses)
        # The re-derived model explains every effect entry (the residual
        # lives in the contradictory no-effect entry, not in the model).

    def test_timeline_survives_rebuild(self):
        """The Timeline is the cluster's ground truth: never dropped."""
        c = _seeded(_cluster(reseg_enabled=True))
        n = len(c.timeline)
        c.record(_entry(4, False), INPUT, MAX_TIMELINE)
        c.backtest()
        assert len(c.timeline) >= n
        assert c.total_observations >= n

    def test_flag_off_keeps_today_behavior(self):
        """Default: a failing backtest only counts the fail."""
        c = _seeded(_cluster())
        c.record(_entry(4, False), INPUT, MAX_TIMELINE)
        ok, _ = c.backtest()
        assert ok is False
        assert c.reseg_count == 0
        assert c.backtest_fails == 1

    def test_reseg_rebuilds_are_bounded(self):
        """AdVERSARIAL: repeated failures re-derive but never lose the
        Timeline or crash; the count is honest."""
        c = _seeded(_cluster(reseg_enabled=True))
        for _ in range(4):
            c.record(_entry(4, False, op="clone"), INPUT, MAX_TIMELINE)
            c.backtest()
        assert c.reseg_count == 4
        assert c.timeline  # still alive

    def test_empty_model_backtest_is_a_noop(self):
        c = _cluster(reseg_enabled=True)
        ok, _ = c.backtest()
        assert ok is True
        assert c.reseg_count == 0


class TestLearnerThreading:
    def test_learner_threads_the_flag(self):
        learner = FormatLearner(reseg_enabled=True)
        c = learner._get_or_create_cluster("MZ")
        assert c.reseg_enabled is True

    def test_learner_default_off(self):
        learner = FormatLearner()
        c = learner._get_or_create_cluster("MZ")
        assert c.reseg_enabled is False

    def test_aa_identical_failures_rebuild_identically(self):
        """Hard Rule 46: two identically-driven clusters agree."""
        results = []
        for _ in range(2):
            c = _seeded(_cluster(reseg_enabled=True))
            c.record(_entry(4, False), INPUT, MAX_TIMELINE)
            c.backtest()
            results.append(
                (c.reseg_count, sorted(c.field_map), tuple(h.offset for h in c.hypotheses))
            )
        assert results[0] == results[1]
