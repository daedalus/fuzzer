"""Tests for MutantDedup: per-seed ring of already-rejected mutant outputs.

The icecuber DAG-dedup port (survey handover_arc_solver_survey_2026-12-02.md,
P4): different ops yielding the same bytes from the same base seed are
repeats *before* the exec, not after it. Expected values derived from the
module docstring and the survey spec, not echoed from the implementation.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fuzzer_tool.core.bloom import BloomFilter
from fuzzer_tool.core.mutant_dedup import MutantDedup
from fuzzer_tool.services.fuzzer import Fuzzer

PARENT = b"parent-seed"
MUTANT_A = b"mutant-a"
MUTANT_B = b"mutant-b"
MUTANT_C = b"mutant-c"
OTHER_PARENT = b"other-seed"


class TestRing:
    def test_noted_output_is_a_repeat(self):
        d = MutantDedup()
        d.note_reject(PARENT, MUTANT_A)
        assert d.is_repeat(PARENT, MUTANT_A)

    def test_unnoted_output_is_not_a_repeat(self):
        """Falsification: only rejected outputs are repeats."""
        d = MutantDedup()
        d.note_reject(PARENT, MUTANT_A)
        assert not d.is_repeat(PARENT, MUTANT_B)

    def test_same_output_other_parent_not_a_repeat(self):
        """The ring is per base seed: identical bytes from a different
        parent are the exec bloom's business, not this ring's."""
        d = MutantDedup()
        d.note_reject(PARENT, MUTANT_A)
        assert not d.is_repeat(OTHER_PARENT, MUTANT_A)

    def test_empty_ring_repeats_nothing(self):
        """Adversarial: fresh ring, nothing is a repeat."""
        d = MutantDedup()
        assert not d.is_repeat(PARENT, MUTANT_A)
        assert not d.is_repeat(PARENT, PARENT)

    def test_per_parent_fifo_eviction(self):
        """Bounded per-parent ring: oldest rejected output falls out."""
        d = MutantDedup(max_per_parent=2)
        d.note_reject(PARENT, MUTANT_A)
        d.note_reject(PARENT, MUTANT_B)
        d.note_reject(PARENT, MUTANT_C)
        assert not d.is_repeat(PARENT, MUTANT_A)
        assert d.is_repeat(PARENT, MUTANT_B)
        assert d.is_repeat(PARENT, MUTANT_C)

    def test_parent_lru_eviction_bounds_memory(self):
        """Bounded parent count: the least recently touched seed's ring
        falls out whole (Hard Rule 54)."""
        d = MutantDedup(max_parents=2)
        d.note_reject(PARENT, MUTANT_A)
        d.note_reject(OTHER_PARENT, MUTANT_A)
        d.note_reject(b"third-seed", MUTANT_A)
        assert not d.is_repeat(PARENT, MUTANT_A)
        assert len(d) == 2

    def test_aa_identical_instances_agree(self):
        """Hard Rule 46: same feed, same verdicts."""
        a = MutantDedup()
        b = MutantDedup()
        for parent, mutant in [
            (PARENT, MUTANT_A),
            (PARENT, MUTANT_B),
            (OTHER_PARENT, MUTANT_A),
        ]:
            a.note_reject(parent, mutant)
            b.note_reject(parent, mutant)
        for parent, mutant in [
            (PARENT, MUTANT_A),
            (PARENT, MUTANT_B),
            (OTHER_PARENT, MUTANT_A),
            (OTHER_PARENT, MUTANT_C),
        ]:
            assert a.is_repeat(parent, mutant) == b.is_repeat(parent, mutant)

    def test_repeat_query_does_not_reinsert(self):
        """A query must not touch LRU order or add entries."""
        d = MutantDedup(max_parents=1)
        d.note_reject(PARENT, MUTANT_A)
        d.is_repeat(PARENT, MUTANT_A)
        d.is_repeat(OTHER_PARENT, MUTANT_A)
        assert len(d) == 1
        assert d.is_repeat(PARENT, MUTANT_A)


class _Stub:
    """Only what _dedup_mutate touches; ``mutate`` pops a scripted list.

    Mirrors tests/test_regression_dedup_mutate.py's stub.
    """

    def __init__(self, mutants, ring=None, dedup_execs=True):
        self._mutants = list(mutants)
        self._dedup_execs = dedup_execs
        self._exec_bloom = BloomFilter(capacity=1000, error_rate=1e-3)
        self._dedup_hits = 0
        self._dedup_gaveup = 0
        self._orbit_specs = []
        self._orbit_folded = 0
        self.mutate_calls = 0
        self.cuckoo_seed_filter = None
        self._cuckoo_recovered: set[str] = set()
        self._mutant_dedup = ring
        self._mutant_dedup_hits = 0
        self._operators = SimpleNamespace()

    def _seed_key(self, data):
        return bytes(data)

    def mutate(self, data):
        self.mutate_calls += 1
        return self._mutants.pop(0)

    _dedup_mutate = Fuzzer._dedup_mutate
    _is_repeat = Fuzzer._is_repeat
    _avoid_pruned = Fuzzer._avoid_pruned


class TestDedupMutateWiring:
    def test_rejected_output_rerolled(self):
        """The win: the same bytes from the same parent never reach the
        target a second time."""
        ring = MutantDedup()
        ring.note_reject(PARENT, MUTANT_A)
        f = _Stub([MUTANT_A, MUTANT_B], ring=ring)

        assert f._dedup_mutate(PARENT) == MUTANT_B
        assert f.mutate_calls == 2
        assert f._mutant_dedup_hits == 1
        # The re-roll loop counts it once as a repeat too; the bloom itself
        # never saw MUTANT_A (checked below).
        assert f._dedup_hits == 1
        assert f._exec_bloom.update_bytes(MUTANT_A) is False

    def test_other_parents_output_runs(self):
        """Falsification: identical bytes from another parent execute."""
        ring = MutantDedup()
        ring.note_reject(PARENT, MUTANT_A)
        f = _Stub([MUTANT_A], ring=ring)

        assert f._dedup_mutate(OTHER_PARENT) == MUTANT_A
        assert f._mutant_dedup_hits == 0

    def test_no_ring_is_a_noop(self):
        """Flag off: default path untouched."""
        f = _Stub([MUTANT_A])

        assert f._dedup_mutate(PARENT) == MUTANT_A
        assert f.mutate_calls == 1

    def test_ring_hit_counts_as_repeat_without_dedup_execs(self):
        """--mutant-dedup is its own opt-in, independent of --no-dedup-execs
        (same posture as the negative bloom and the cuckoo filter)."""
        ring = MutantDedup()
        ring.note_reject(PARENT, MUTANT_A)
        f = _Stub([MUTANT_A, MUTANT_B], ring=ring, dedup_execs=False)

        assert f._dedup_mutate(PARENT) == MUTANT_B
        assert f._mutant_dedup_hits == 1


def _boring_round(f, data, mutant):
    """One clean no-coverage round through the real FuzzRound pipeline."""
    with (
        patch.object(f, "_dedup_mutate", return_value=mutant),
        patch.object(f, "_run_target", return_value=(0, "")),
        patch.object(f, "_is_crash", return_value=False),
        patch.object(f, "_is_interesting", return_value=False),
    ):
        return f.fuzz_one(data)


class TestBoringRoundNotes:
    def test_boring_round_feeds_the_ring(self):
        with tempfile.TemporaryDirectory(prefix="mutant_dedup_") as tmp:
            with (
                patch("os.path.isfile", return_value=True),
                patch("os.access", return_value=True),
            ):
                f = Fuzzer(
                    target="/bin/true",
                    corpus_dir=str(Path(tmp) / "corpus"),
                    crashes_dir=str(Path(tmp) / "crashes"),
                    max_len=256,
                    timeout=1,
                    mutations_per_input=2,
                    mutant_dedup=True,
                )
        data = f.corpus[0]
        assert _boring_round(f, data, b"REJECTED") is False
        assert f._mutant_dedup.is_repeat(data, b"REJECTED")

    def test_ring_disabled_by_default(self):
        with tempfile.TemporaryDirectory(prefix="mutant_dedup_") as tmp:
            with (
                patch("os.path.isfile", return_value=True),
                patch("os.access", return_value=True),
            ):
                f = Fuzzer(
                    target="/bin/true",
                    corpus_dir=str(Path(tmp) / "corpus"),
                    crashes_dir=str(Path(tmp) / "crashes"),
                    max_len=256,
                    timeout=1,
                    mutations_per_input=2,
                )
        data = f.corpus[0]
        assert _boring_round(f, data, b"REJECTED") is False
        assert f._mutant_dedup is None
        assert f._mutant_dedup_hits == 0
