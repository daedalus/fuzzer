"""Regressions for review #545: subtree donors, rescore stats, edge_count."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.core.ga import GALifecycle
from fuzzer_tool.core.grammar import Grammar, SubtreePopulation
from fuzzer_tool.core.hashing import key16
from fuzzer_tool.core.qea import QEALifecycle
from fuzzer_tool.services.operators import OperatorEngine

from .support.operator_env import make_minimal_fuzzer

_BUF = b'{"key":"value"}'


def _json_engine(corpus):
    g = Grammar()
    g.parse('root = {"key":"value"}')
    f = make_minimal_fuzzer(seed=0x5EED)
    f.grammar = g
    f.corpus = corpus
    return OperatorEngine(f)


def _donor_bytes(pop: SubtreePopulation) -> set[bytes]:
    return {n.serialize() for pool in pop._pools.values() for n in pool}


def _mutate(engine) -> None:
    buf = bytearray(_BUF)
    engine._op_grammar_tree_mutate(buf, 0, bytes(buf))


def _spy_parse(engine) -> list[bytes]:
    """Record every buffer the engine's tree mutator parses from now on."""
    seen: list[bytes] = []
    parse = engine._tree_mutator.parse

    def spy(data, *a, **kw):
        seen.append(bytes(data))
        return parse(data, *a, **kw)

    engine._tree_mutator.parse = spy
    return seen


# -- 1: an earlier entry replaced in place (trim) must be reharvested ----------
def test_regression_subtree_edit():
    corpus = [b'{"a":"OLD_HEAD"}', b'{"b":"TAIL"}']
    engine = _json_engine(corpus)
    _mutate(engine)
    assert any(b"OLD_HEAD" in d for d in _donor_bytes(engine._subtree_population))  # control

    corpus[0] = b'{"a":"NEW"}'  # trim_new_coverage: f.corpus[idx] = trimmed
    _mutate(engine)
    donors = _donor_bytes(engine._subtree_population)
    assert any(b"NEW" in d for d in donors)
    assert not any(b"OLD_HEAD" in d for d in donors)


def test_regression_subtree_noop():
    """Adversarial: an untouched corpus is not reparsed."""
    corpus = [b'{"a":"ONE"}', b'{"b":"TWO"}']
    engine = _json_engine(corpus)
    _mutate(engine)
    seen = _spy_parse(engine)
    _mutate(engine)
    assert not set(seen) & set(corpus)


def test_regression_subtree_equal():
    """Falsification: an equal-bytes copy swapped in loses no donor, no reparse."""
    corpus = [b'{"a":"ONE"}', b'{"b":"TWO"}']
    engine = _json_engine(corpus)
    _mutate(engine)
    seen = _spy_parse(engine)
    corpus[0] = bytes(bytearray(corpus[0]))  # new object, same content
    _mutate(engine)
    assert not set(seen) & set(corpus)


# -- 4: rescore refreshes best/avg fitness and generator_stats ------------------
def _tracker(corpus, counts):
    et = MagicMock()
    et.seed_edges = {key16(d): set(range(n)) for d, n in zip(corpus, counts, strict=True)}
    et.cumulative_edges = set(range(max(counts)))
    et.compute_wasserstein_weight.return_value = 1.0
    return et


@pytest.mark.parametrize("cls", [GALifecycle, QEALifecycle])
def test_regression_rescore_stat(cls):
    corpus = [b"aaaa", b"bbbb", b"cccc"]
    life = cls(pop_size=3, generation_size=10_000)
    life.initialize(corpus, _tracker(corpus, [1, 1, 1]))
    saved = life.to_dict()

    resumed = cls(pop_size=3, generation_size=10_000)
    resumed.from_dict(saved)
    resumed.rescore(_tracker(corpus, [2, 5, 7]))

    fits = [i.fitness for i in resumed.population]
    best, avg = max(fits), sum(fits) / len(fits)
    assert resumed.best_fitness == pytest.approx(best)
    assert resumed.avg_fitness == pytest.approx(avg)
    assert resumed.generator_stats["best_fitness"] == pytest.approx(best)
    assert resumed.generator_stats["avg_fitness"] == pytest.approx(avg)


@pytest.mark.parametrize("cls", [GALifecycle, QEALifecycle])
def test_regression_rescore_empty(cls):
    """Adversarial: an empty population rescores without touching stats."""
    life = cls(pop_size=3, generation_size=10_000)
    life.rescore(_tracker([b"x"], [1]))
    assert life.best_fitness == 0.0
    assert life.population == []


# ── GA/QEA edge_count: read under the key record_edges used ─────────


def _round_with_edges(seed_edges: dict):
    from fuzzer_tool.services.fuzz_round import FuzzRound

    f = MagicMock()
    f._seed_key = lambda data: data.hex()
    f._edge_tracker = SimpleNamespace(seed_edges=seed_edges)
    return FuzzRound(f, b"seed")


def test_regression_seed_edges():
    # _record_edges keys by f._seed_key(self._data); edge_count must match.
    edges = {1, 2, 3}
    r = _round_with_edges({b"seed".hex(): edges})

    assert r._last_seed_edges() == len(edges)


def test_seed_edges_unknown_seed():
    # Adversarial: a seed with no recorded edges counts zero, no KeyError.
    r = _round_with_edges({b"other".hex(): {1}})

    assert r._last_seed_edges() == 0
