"""Tests for the format-learner cross-seed consistency gate.

Larchenko's intersection filter port (handover_arc_solver_survey
2026-12-02.md §4 P3): a hypothesis is promoted from a cluster's Timeline
only when distinct seeds of the same FormatCluster back it (default k=3),
and one held-out contradiction kills the pending candidate.
"""

from __future__ import annotations

from fuzzer_tool.core.analyzers.analyzer_format_learner import (
    FormatCluster,
    FormatLearner,
    TimelineEntry,
)

INPUT = b"MZIMA" + b"payload-bytes" * 4
MAX_TIMELINE = 5000


def _entry(seed: str, offset: int, effect: bool, op: str = "bit_flip", width: int = 1):
    """One observation: a mutation at *offset* that did or did not trip
    coverage (z-gate neutralized below by the new_edges fallback)."""
    return TimelineEntry(
        input_hash=seed,
        mutation_op=op,
        mutation_offset=offset,
        mutation_width=width,
        coverage_before=10,
        coverage_after=11 if effect else 10,
        new_edges={99} if effect else set(),
        lost_edges=set(),
    )


def _cluster(k: int = 3) -> FormatCluster:
    # Threshold 100: the z-gate never fires, so has_effect is exactly
    # "delta != 0 or new_edges or lost_edges" — deterministic for the test.
    c = FormatCluster(signature="sig", z_score_threshold=100.0, consistency_k=k)
    return c


class TestGate:
    def test_single_seed_never_promotes(self):
        """FALSIFICATION: one seed, however many confirmations, is one
        demonstration — Larchenko's filter needs every demo, not volume."""
        c = _cluster(k=3)
        for _ in range(8):
            c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        assert c.hypotheses == []
        assert c._covering(4) is None

    def test_k_distinct_seeds_promote(self):
        c = _cluster(k=3)
        for seed in ("A", "B", "C"):
            c.record(_entry(seed, 4, True), INPUT, MAX_TIMELINE)
        assert c._covering(4) is not None
        assert 4 in c.field_map

    def test_heldout_contradiction_kills_pending(self):
        """The falsification case from the survey: true on the producing
        seeds, false on one held-out seed -> stays unpromoted."""
        c = _cluster(k=3)
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("B", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("C", 4, False), INPUT, MAX_TIMELINE)  # held-out, no effect
        assert c.hypotheses == []
        # And the killed candidate stays dead: one more supporter is below k.
        c.record(_entry("D", 4, True), INPUT, MAX_TIMELINE)
        assert c.hypotheses == []

    def test_same_seed_no_effect_does_not_kill(self):
        """Op-sensitivity is normal (bit_flip trips, arith may not): a
        same-seed no-effect observation is not a held-out contradiction."""
        c = _cluster(k=3)
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("A", 4, False, op="arith"), INPUT, MAX_TIMELINE)
        c.record(_entry("B", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("C", 4, True), INPUT, MAX_TIMELINE)
        assert c._covering(4) is not None

    def test_gate_off_keeps_today_behavior(self):
        """k=0: one effect observation promotes immediately (default)."""
        c = _cluster(k=0)
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        assert c._covering(4) is not None

    def test_pending_support_survives_unrelated_offsets(self):
        """ADVERSARIAL: evidence at other offsets neither promotes nor
        kills an unrelated pending span."""
        c = _cluster(k=3)
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("B", 9, False), INPUT, MAX_TIMELINE)
        assert c.hypotheses == []  # offset 4 pending, offset 9 nothing
        c.record(_entry("B", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("C", 4, True), INPUT, MAX_TIMELINE)
        assert c._covering(4) is not None

    def test_delocalised_offset_ignored(self):
        """ADVERSARIAL: mutation_offset=None never touches the gate."""
        c = _cluster(k=3)
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("B", 4, True), INPUT, MAX_TIMELINE)
        c.record(_entry("A", 4, True, op="clone"), INPUT, MAX_TIMELINE)
        e = _entry("A", 4, True)
        e.mutation_offset = None
        c.record(e, INPUT, MAX_TIMELINE)
        assert c.hypotheses == []

    def test_aa_identical_clusters_agree(self):
        """Hard Rule 46: same records into two gated clusters -> same
        field_map keys and pending spans."""
        results = []
        for _ in range(2):
            c = _cluster(k=3)
            for seed, off, eff in [
                ("A", 4, True),
                ("A", 8, True),
                ("B", 4, True),
                ("B", 8, False),
                ("C", 8, True),
            ]:
                c.record(_entry(seed, off, eff), INPUT, MAX_TIMELINE)
            results.append((sorted(c.field_map), dict(c.pending)))
        assert results[0] == results[1]


class TestLearnerThreading:
    def test_learner_threads_k_to_clusters(self):
        """FormatLearner(consistency_k=3): every cluster it creates gates."""
        learner = FormatLearner(consistency_k=3)
        c = learner._get_or_create_cluster("MZ-test")
        assert c.consistency_k == 3

    def test_default_learner_keeps_gate_off(self):
        learner = FormatLearner()
        c = learner._get_or_create_cluster("MZ-test")
        assert c.consistency_k == 0
        c.record(_entry("A", 4, True), INPUT, MAX_TIMELINE)
        assert c._covering(4) is not None

    def test_full_learner_path_gates(self):
        """End to end: record_transition with 3 distinct inputs promotes
        (signature recurrences trigger cluster promotion, and the replayed
        entries clear the gate); with 2 it does not."""
        learner = FormatLearner(consistency_k=3)
        a, b, c = INPUT + b"A", INPUT + b"B", INPUT + b"C"
        learner.record_transition(a, "bit_flip", 4, 1, 10, 11, {99}, set())
        learner.record_transition(b, "bit_flip", 4, 1, 10, 11, {99}, set())
        assert all(c.hypotheses == [] for c in learner.clusters.values())
        learner.record_transition(c, "bit_flip", 4, 1, 10, 11, {99}, set())
        assert learner.primary_cluster._covering(4) is not None
