"""Tests for the MDL parsimony tie-breaker (--mdl-tiebreak).

Spec: handover_arc_solver_survey_2026-12-02.md §4 P2 — on a coverage tie
(a near-duplicate newcomer with no unique edges), admit the representation
that compresses better, evicting the incumbent only when no edge can be
lost (icecuber's top-3 rule: fit, then fewest pieces).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.core.analyzers.analyzer_corpus_compression import PPMD_AVAILABLE
from fuzzer_tool.core.edge_tracker import MinHashLSH
from fuzzer_tool.services.corpus_manager import CorpusManager
from fuzzer_tool.services.corpus_manager import seed_key as real_seed_key

#: Compresses to ~nothing: the parsimony winner.
FLAT = b"A" * 512

#: Poorly compressing blob (deterministic pseudo-random).
NOISY = bytes((i * 131 + 17) % 256 for i in range(512))

#: Fuzzer attrs save_to_corpus/_mdl_swap read; mirrors the Poisson
#: admission test's mock plus the MDL extras.
ATTRS = dict(
    corpus=[],
    seed_meta={},
    seen_hashes=set(),
    _admitted_keys=set(),
    _mdl_tiebreak=True,
    _ppmd=None,
    _edge_tracker=None,
    _corpus_flux=MagicMock(),
    _pruned_count=0,
    _agg_cache_valid=True,
    _weight_cache=[],
    _cached_weights={},
    _overlap_density_cache={},
    _delta_store=None,
    qea=None,
    ga=None,
    _afl_custom=None,
    _rng=MagicMock(),
    _last_hamming_distance=0,
)


def _fuzzer(tmp_path: Path, **over):
    """Mock fuzzer with a real corpus_dir and a real Poisson gate."""
    # Fresh containers per fuzzer: shared ATTRS sets/lists leaked keys between tests.
    fresh = {k: v.copy() if isinstance(v, set | list | dict) else v for k, v in ATTRS.items()}
    attrs = {**fresh, **over}
    f = MagicMock()
    f.corpus_dir = tmp_path / "corpus"
    f.corpus_dir.mkdir(parents=True, exist_ok=True)
    for k, v in attrs.items():
        setattr(f, k, v)
    # A real gate: the MagicMock auto-attr would swallow similar_admitted()
    # into an empty iterable and every test would pass by luck, not path.
    from fuzzer_tool.services.corpus_manager import PoissonDiskAdmission

    f._poisson_admission = PoissonDiskAdmission(f, 0.25)
    return f


def _tracker(edges: dict[str, set[int]]) -> MagicMock:
    et = MagicMock()
    et.seed_edges = edges
    et._minhash = MagicMock(spec=MinHashLSH)
    et._minhash.find_similar.return_value = set()
    et._minhash.num_bands = 4
    et._minhash.band_size = 4
    et._minhash.signatures = {}
    return et


def _seed_file(f, data: bytes, key: str) -> None:
    """Place a seed file where _retire_seed_file will find it."""
    d = f.corpus_dir / "seeds" / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"id_{key}").write_bytes(data)


@pytest.mark.skipif(not PPMD_AVAILABLE, reason="pyppmd not installed")
class TestMdlSwap:
    def _cm(self, f) -> CorpusManager:
        # save_to_corpus path is exercised via _mdl_swap directly: the
        # adapter save needs the full filesystem harness, tested separately.
        cm = CorpusManager(f)
        return cm

    def test_better_compressing_newcomer_swaps_in(self, tmp_path):
        """The win: coverage-tied newcomer that compresses strictly better
        evicts the incumbent (file moves to pruned/, corpus updates)."""
        from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

        incumbent = NOISY
        key = real_seed_key(NOISY)
        f = _fuzzer(tmp_path, corpus=[incumbent])
        f._ppmd = CorpusCompressor()
        f._edge_tracker = _tracker(
            {
                key: {1, 2, 3},  # incumbent's edges
                "new": {1, 2, 3},  # newcomer covers the same set: the tie
            }
        )
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}
        _seed_file(f, incumbent, key)

        cm = self._cm(f)
        assert cm._mdl_swap(b"B" * 512, "new") is True
        assert f.corpus == []  # incumbent evicted (newcomer added by caller)
        assert (f.corpus_dir / "seeds" / "pruned" / key[:2] / f"id_{key}").is_file()

    def test_worse_compressing_newcomer_no_swap(self, tmp_path):
        """FALSIFICATION: the tie-break must not evict a better incumbent."""
        from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

        incumbent = FLAT
        key = real_seed_key(NOISY)
        f = _fuzzer(tmp_path, corpus=[incumbent])
        f._ppmd = CorpusCompressor()
        f._edge_tracker = _tracker({key: {1}, "new": {1}})
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}
        _seed_file(f, incumbent, key)

        cm = self._cm(f)
        assert cm._mdl_swap(NOISY, "new") is False
        assert f.corpus == [incumbent]

    def test_incumbent_with_sole_edge_is_kept(self, tmp_path):
        """FALSIFICATION: an incumbent owning an edge nobody else in the
        cluster covers must not be evicted (Poisson safety valve parity)."""
        from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

        key = real_seed_key(NOISY)
        f = _fuzzer(tmp_path, corpus=[NOISY])
        f._ppmd = CorpusCompressor()
        f._edge_tracker = _tracker({key: {1, 7}, "new": {1}})
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}
        _seed_file(f, NOISY, key)

        cm = self._cm(f)
        assert cm._mdl_swap(FLAT, "new") is False
        assert f.corpus == [NOISY]

    def test_flag_off_is_a_noop(self, tmp_path):
        """Default off: the reject path never consults the oracle."""
        key = real_seed_key(NOISY)
        f = _fuzzer(tmp_path, _mdl_tiebreak=False, corpus=[NOISY])
        f._edge_tracker = _tracker({key: {1}, "new": {1}})
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}

        cm = self._cm(f)
        assert cm._mdl_swap(FLAT, "new") is False
        assert f._ppmd is None  # never even needed

    def test_no_ppmd_oracle_is_a_noop(self, tmp_path):
        """--mdl-tiebreak without --corpus-ppmd: inert, no exception."""
        key = real_seed_key(NOISY)
        f = _fuzzer(tmp_path, corpus=[NOISY])
        f._ppmd = None
        f._edge_tracker = _tracker({key: {1}, "new": {1}})
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}

        cm = self._cm(f)
        assert cm._mdl_swap(FLAT, "new") is False

    def test_no_neighbors_is_a_noop(self, tmp_path):
        """ADVERSARIAL: an empty cluster (no admitted neighbors)."""
        f = _fuzzer(tmp_path)
        f._ppmd = MagicMock()
        f._ppmd.enabled = True
        f._ppmd.compute_seed_ratio = lambda s: 0.1
        f._edge_tracker = _tracker({})
        f._admitted_keys = set()

        cm = self._cm(f)
        assert cm._mdl_swap(FLAT, "new") is False

    def test_aa_identical_runs_agree(self, tmp_path):
        """Hard Rule 46: same inputs, same eviction decision and corpus."""
        from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

        results = []
        for i in range(2):
            key = real_seed_key(NOISY)
            f = _fuzzer(tmp_path / f"aa{i}", corpus=[NOISY])
            f._ppmd = CorpusCompressor()
            f._edge_tracker = _tracker({key: {1, 2, 3}, "new": {1, 2, 3}})
            f._edge_tracker._minhash.find_similar.return_value = {key}
            f._admitted_keys = {key}
            cm = self._cm(f)
            results.append((cm._mdl_swap(FLAT, "new"), list(f.corpus)))
        assert results[0] == results[1]
        assert results[0][0] is True


@pytest.mark.skipif(not PPMD_AVAILABLE, reason="pyppmd not installed")
class TestSaveToCorpusGate:
    """The reject branch consults _mdl_swap end to end."""

    def _gate_fuzzer(self, tmp_path):
        """A fuzzer whose save_to_corpus REJECT path reaches a winning swap."""
        from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

        key = real_seed_key(NOISY)
        newcomer = b"B" * 512  # flat: compresses better than NOISY
        f = _fuzzer(tmp_path, corpus=[NOISY])
        f._ppmd = CorpusCompressor()
        f._edge_tracker = _tracker({key: {1, 2, 3}, real_seed_key(newcomer): {1, 2, 3}})
        f._edge_tracker._minhash.find_similar.return_value = {key}
        f._admitted_keys = {key}
        f._use_poisson_disk_admission = True
        f._poisson_disk_min_jaccard = 0.25
        f._poisson_admission = None
        f._duplicate_reject_count = 0
        f._poisson_reject_count = 0
        f._poisson_near_dup_admit_count = 0
        f._redundant_admission_count = 0
        f._total_corpus_attempts = 0
        f._use_elo = False
        f._calibrate_stability = 0
        f._corpus_size_history = []
        f._last_minimize_exec = 0
        f.exec_count = 0
        # _after_admit's numeric reads: MagicMocks fail the comparisons.
        f._last_bloat_warn_exec = 0
        f._auto_minimize = "on"
        f._corpus_secretary = None
        f.max_corpus = 0
        f.max_len = 4096
        f._max_len_floor = 1
        f.seed_moments = None
        _seed_file(f, NOISY, key)
        return f, newcomer

    def test_reject_branch_admits_on_swap(self, tmp_path):
        """save_to_corpus's REJECT path: a winning swap admits the newcomer
        as a near-duplicate instead of returning early."""
        f, newcomer = self._gate_fuzzer(tmp_path)

        cm = CorpusManager(f)
        cm.save_to_corpus(newcomer, parent=None)  # returns None by contract
        assert newcomer in f.corpus
        assert NOISY not in f.corpus

    def test_regression_swapped_newcomer_admitted(self, tmp_path):
        """A swapped-in newcomer joins _admitted_keys: later similar_admitted()
        calls see it as the cluster member (it was invisible, so the cluster
        shrank after every swap)."""
        f, newcomer = self._gate_fuzzer(tmp_path)

        CorpusManager(f).save_to_corpus(newcomer, parent=None)
        assert f._admitted_keys == {real_seed_key(newcomer)}
