"""Content-novelty seed arm (``core/schedulers/seed_content_novelty.py``).

Rank-based weighting of the content-space distance (T2 + Q), with a uniform
floor, refits on the ``RefitCadence`` clock and a ``coverage_trust`` gate.

Handover: ``docs/handover/handover_content_density_port_2026-12-14.md`` (C1).
"""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest

from fuzzer_tool.core.content_density import MAX_FIT, MIN_SEEDS
from fuzzer_tool.core.edge_matrix import DEFAULT_REFIT_INTERVAL
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.seed_content_novelty import (
    RERANK_INTERVAL,
    UNIFORM_FLOOR,
    ContentNoveltySeedStrategy,
)

LENGTH = 32
HEADER = b"HDR"


class FakeRng:
    """Scripted RandPool subset: deterministic sample and weighted pick."""

    def __init__(self, index=0):
        self._index = index
        self.weights = None
        self.samples = []

    def sample(self, population, k):
        self.samples.append((len(population), k))
        return list(population[:k])

    def weighted_choice(self, seq, weights):
        self.weights = list(weights)
        return seq[self._index]


def _lcg(seed):
    x = (seed or 1) & 0xFFFFFFFF

    def nxt():
        nonlocal x
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        return x

    return nxt


def _corpus(n, start=0):
    nxt = _lcg(start + 1)
    out = []
    for _ in range(n):
        varying = nxt() & 0xFF
        filler = bytes(nxt() & 0x0F for _ in range(LENGTH - len(HEADER) - 1))
        out.append(HEADER + bytes([varying]) + filler)
    return out


def _fitted(corpus=None, rng=None):
    corpus = corpus if corpus is not None else _corpus(40)
    rng = rng or FakeRng()
    strategy = ContentNoveltySeedStrategy(rng)
    assert strategy.select(corpus) is not None
    return strategy, rng, corpus


class TestAvailability:
    def test_needs_min_seeds(self):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        assert not strategy.available(_corpus(MIN_SEEDS - 1))
        assert strategy.available(_corpus(MIN_SEEDS))

    def test_untrusted_is_unavailable(self):
        assert not ContentNoveltySeedStrategy(FakeRng(), trusted=False).available(
            _corpus(MIN_SEEDS)
        )

    def test_available_once_fitted(self):
        strategy, _, corpus = _fitted()
        assert strategy.available(corpus[:1])

    def test_empty_corpus_selects_none(self):
        assert ContentNoveltySeedStrategy(FakeRng()).select([]) is None


class TestSelect:
    def test_first_select_fits(self):
        strategy, _, corpus = _fitted()
        assert strategy.stats()["fitted"] is True
        assert strategy.stats()["refits"] == 1
        assert strategy.stats()["scored"] == len(corpus)

    def test_weights_sum_to_one(self):
        strategy, rng, corpus = _fitted()
        strategy.select(corpus)
        assert sum(rng.weights) == pytest.approx(1.0)

    def test_outlier_gets_top_weight(self):
        corpus = _corpus(40)
        strategy, rng, _ = _fitted(corpus)
        outlier = bytes(range(LENGTH))
        strategy.select(corpus + [outlier])
        assert rng.weights[-1] == max(rng.weights)

    def test_uniform_floor_keeps_minimum(self):
        corpus = _corpus(40)
        strategy, rng, _ = _fitted(corpus)
        strategy.select(corpus)
        n = len(corpus)
        assert min(rng.weights) >= UNIFORM_FLOOR / n

    def test_ties_share_weight(self):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        seeds = [b"\x00"] * MIN_SEEDS
        weights = strategy.scores(seeds)
        assert len(set(weights)) == 1

    def test_scripted_rng_is_deterministic(self):
        corpus = _corpus(40)
        first = ContentNoveltySeedStrategy(FakeRng(index=3)).select(corpus)
        second = ContentNoveltySeedStrategy(FakeRng(index=3)).select(corpus)
        assert first == second == corpus[3]


class TestCadence:
    def test_no_refit_before_interval(self):
        strategy, _, corpus = _fitted()
        corpus = corpus + _corpus(1, start=50)
        for _ in range(DEFAULT_REFIT_INTERVAL - 1):
            strategy.observe(corpus[0])
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 1

    def test_refit_at_interval_when_corpus_grew(self):
        strategy, _, corpus = _fitted()
        corpus = corpus + _corpus(1, start=50)
        for _ in range(DEFAULT_REFIT_INTERVAL):
            strategy.observe(corpus[0])
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 2

    def test_no_refit_when_corpus_unchanged(self):
        strategy, _, corpus = _fitted()
        for _ in range(DEFAULT_REFIT_INTERVAL):
            strategy.observe(corpus[0])
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 1

    def test_untrusted_declines_refit(self):
        strategy = ContentNoveltySeedStrategy(FakeRng(), trusted=False)
        assert strategy.select(_corpus(40)) is not None
        stats = strategy.stats()
        assert stats["refits"] == 0 and stats["fitted"] is False
        assert stats["skip"] == "untrusted coverage ids"

    def test_degenerate_corpus_refused_once_per_stamp(self):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        # Distinct seeds, identical features (same first L bytes, same length).
        flat = [b"\x00" * 1000 + bytes([i]) for i in range(MIN_SEEDS)]
        for _ in range(5):
            strategy.select(flat)
        assert strategy.stats()["skip"] == "degenerate corpus"


class TestObservation:
    def test_new_seed_scored_once(self):
        strategy, _, corpus = _fitted()
        fresh = bytes(range(LENGTH))
        before = strategy.stats()["scored"]
        strategy.observe(fresh)
        strategy.observe(fresh)
        assert strategy.stats()["scored"] == before + 1

    def test_observe_before_fit_is_a_clock_only(self):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        strategy.observe(b"x")
        assert strategy.stats()["scored"] == 0

    def test_evicted_seed_dropped(self):
        strategy, _, corpus = _fitted()
        strategy.select(corpus[:-1])
        assert strategy.stats()["scored"] == len(corpus) - 1


class TestRankCache:
    def test_same_bucket_reuses_the_vector(self):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        corpus = _corpus(40)
        first = strategy.scores(corpus)
        assert strategy.scores(corpus) is first

    def test_new_score_invalidates(self):
        strategy, _, corpus = _fitted()
        first = strategy.scores(corpus)
        strategy.observe(bytes(range(LENGTH)))
        assert strategy.scores(corpus) is not first

    def test_corpus_growth_invalidates(self):
        strategy, _, corpus = _fitted()
        first = strategy.scores(corpus)
        assert strategy.scores(corpus + _corpus(1, start=77)) is not first

    def test_bucket_rollover_invalidates(self):
        strategy, _, corpus = _fitted()
        first = strategy.scores(corpus)
        for _ in range(RERANK_INTERVAL):
            strategy.observe(corpus[0])
        assert strategy.scores(corpus) is not first

    def test_cached_vector_matches_a_fresh_computation(self):
        """Control: the cache must never change the values."""
        strategy, _, corpus = _fitted()
        cached = strategy.scores(corpus)
        strategy._weights = None
        assert strategy.scores(corpus) == cached


class TestPersistence:
    def test_round_trip(self):
        strategy, _, corpus = _fitted()
        strategy.observe(corpus[0])
        data = strategy.to_dict()
        restored = ContentNoveltySeedStrategy.from_dict(data, FakeRng())
        assert restored.stats()["selected"] == strategy.stats()["selected"]
        assert restored.stats()["refits"] == strategy.stats()["refits"]

    @pytest.mark.parametrize(
        "data", [None, {}, {"version": 999}, "junk", {"version": 1, "execs": "x"}]
    )
    def test_malformed_payload_starts_fresh(self, data):
        restored = ContentNoveltySeedStrategy.from_dict(data, FakeRng())
        assert restored.stats()["selected"] == 0


class TestAdversarial:
    def test_subsamples_above_max_fit(self):
        rng = FakeRng()
        corpus = _corpus(MAX_FIT + 100)
        strategy = ContentNoveltySeedStrategy(rng)
        assert strategy.select(corpus) is not None
        assert rng.samples == [(MAX_FIT + 100, MAX_FIT)]

    def test_mixed_lengths_never_raise(self):
        corpus = [b"", b"\x00", b"\xff" * 10_000] * 20
        strategy = ContentNoveltySeedStrategy(FakeRng())
        assert strategy.select(corpus) in corpus

    def test_control_against_itself(self):
        """Rule 46: two independent builds on the same corpus agree exactly."""
        corpus = _corpus(50)
        a = ContentNoveltySeedStrategy(FakeRng())
        b = ContentNoveltySeedStrategy(FakeRng())
        assert a.scores(corpus) == b.scores(corpus)


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------


class TestWiring:
    def test_registered_as_seed_strategy(self):
        from fuzzer_tool.services.fuzzer import _SEED_STRATEGY_NAMES

        assert "content_novelty" in _SEED_STRATEGY_NAMES

    def test_constructor_takes_the_flag(self):
        from fuzzer_tool.services.fuzzer import Fuzzer

        assert (
            inspect.signature(Fuzzer.__init__).parameters["content_novelty_seed"].default is False
        )

    def test_cli_passes_flag_but_hail_mary_excludes_it(self):
        from fuzzer_tool.cli import commands
        from tests.test_regression_cli_fuzzer_kwargs import _fuzz_parser_dests

        tree = ast.parse(inspect.getsource(commands.cmd_fuzz))
        calls = [
            c
            for c in ast.walk(tree)
            if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "Fuzzer"
        ]
        assert all("content_novelty_seed" in {k.arg for k in c.keywords} for c in calls)
        # Opt-in only until an A/B measures it (handover §4).
        assert "content_novelty_seed" not in commands._HAIL_MARY_FLAGS
        assert "content_novelty_seed" in _fuzz_parser_dests(ast.parse(inspect.getsource(commands)))

    def test_banner_lists_it(self):
        from fuzzer_tool.services.fuzzer import Fuzzer

        src = inspect.getsource(Fuzzer)
        assert src.count('"content-novelty"') >= 2

    def test_bench_arm_is_elo_plus_the_flag(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))
        from bench_paired import ARM_BASELINES, ARMS

        arm = "elo-content-novelty-seed"
        assert ARM_BASELINES[arm] == "elo"
        assert ARMS[arm][: len(ARMS["elo"])] == ARMS["elo"]
        assert "--content-novelty-seed" in ARMS[arm]


class TestSeedPickerWiring:
    def _fuzzer(self, strategy=True, corpus=None):
        f = SimpleNamespace(
            corpus=list(corpus if corpus is not None else _corpus(20)),
            seed_meta={},
            _use_elo=True,
            _elo=SimpleNamespace(select_strategy=lambda keys, **_: "seed_content_novelty"),
            _seed_strategy=None,
            _seed_strategy_pool=[],
            _seed_strategies_used=set(),
            _stall_recovery_active=False,
            _rng=RandPool(seed=4),
            ga=None,
            qea=None,
            markov_generate=False,
            markov_trained=False,
            _use_bayesian=False,
            _use_boltzmann=False,
            _use_ecofuzz=False,
            _profile=SimpleNamespace(format_signature=None),
        )
        f._content_novelty = ContentNoveltySeedStrategy(f._rng) if strategy else None
        return f

    def _picker(self, f):
        from fuzzer_tool.services.seed_picker import SeedPicker

        sp = SeedPicker.__new__(SeedPicker)
        sp.f = f
        sp._rng = f._rng
        return sp

    def test_eligible_and_dispatched(self):
        f = self._fuzzer()
        picked = self._picker(f)._pick_seed_elo()
        assert "content_novelty" in f._seed_strategy_pool
        assert f._seed_strategy == "content_novelty"
        assert picked in f.corpus

    def test_not_eligible_when_disabled_or_too_small(self):
        for f in (
            self._fuzzer(strategy=False),
            self._fuzzer(corpus=_corpus(MIN_SEEDS - 1)),
        ):
            f._use_boltzmann = True  # a second arm, so the Elo pool is consulted
            f._elo = SimpleNamespace(select_strategy=lambda keys, **_: "seed_unhandled")
            self._picker(f)._pick_seed_elo()
            assert "content_novelty" not in f._seed_strategy_pool

    def test_non_elo_fallback_dispatches(self, monkeypatch):
        f = self._fuzzer()
        f._use_elo = False
        sp = self._picker(f)
        monkeypatch.setattr(sp, "_update_temperature", lambda: None)
        assert sp.pick_seed() in f.corpus
