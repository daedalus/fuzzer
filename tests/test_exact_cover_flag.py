"""``minimize --exact-cover-nodes``: opt-in branch-and-bound behind the set-cover prune.

``min_cover(..., exact_nodes=N)`` existed but no caller passed it, so greedy
was the only cover ever produced. Off by default: the flag is the only way in.

``full-cover`` is not wired: it streams the dump and keeps only each batch's
greedy picks, so its pool is already a greedy cover and an exact pass over it
cannot find a smaller one.

The fixture is a fixed instance (random seed 1221 of test_set_cover_exact's
generator) where greedy keeps 4 seeds and the optimum is 3.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fuzzer_tool.cli import commands
from fuzzer_tool.core.set_cover import exact_min_cover, min_cover
from fuzzer_tool.services import minimize
from fuzzer_tool.services.minimize import PruneMode, Twins, _EdgeBook, _prune
from tests.test_set_cover import _fake_run, _FakeShm

_EDGES = {
    "s0": [0, 2, 8, 10, 12],
    "s1": [4, 5, 12],
    "s2": [1, 2, 5, 9, 10, 11, 12],
    "s3": [0, 3, 4, 10, 12, 13],
    "s4": [0, 1, 6, 8, 9],
    "s5": [1, 4, 6, 7],
    "s6": [0, 2, 4, 5, 6, 7, 11, 13],
    "s7": [2, 6, 7, 9, 11],
    "s8": [9, 13],
}
_SIZES = {"s0": 9, "s1": 25, "s2": 33, "s3": 11, "s4": 40, "s5": 8, "s6": 9, "s7": 5, "s8": 39}
_GREEDY = 4
_OPTIMUM = 3
_BUDGET = 20_000
_MAP_ENTRIES = 65536
_UNION = set().union(*map(set, _EDGES.values()))


def _book() -> _EdgeBook:
    book = _EdgeBook(Twins.COLLAPSE)
    for name, edges in _EDGES.items():
        book.add(name, np.array(sorted(edges), dtype=np.uint32), _SIZES[name])
    return book


def _kept(**kwargs) -> list[str]:
    return _prune(_book(), PruneMode.SET_COVER, 0.95, _MAP_ENTRIES, **kwargs)


def _covers(kept: list[str]) -> bool:
    return set().union(*(set(_EDGES[k]) for k in kept)) == _UNION


def test_fixture_discriminates():
    assert len(min_cover(_EDGES, _SIZES)) == _GREEDY
    picked, proven = exact_min_cover(_EDGES, _SIZES)
    assert proven
    assert len(picked) == _OPTIMUM


def test_control_default_is_greedy():
    assert len(_kept()) == _GREEDY
    assert len(_kept(exact_nodes=0)) == _GREEDY


def test_exact_keeps_fewer_and_still_covers():
    kept = _kept(exact_nodes=_BUDGET)

    assert len(kept) == _OPTIMUM
    assert _covers(kept)


@pytest.mark.parametrize("budget", [1, 2])
def test_adversarial_tiny_budget_still_covers(budget):
    kept = _kept(exact_nodes=budget)

    assert _OPTIMUM <= len(kept) <= _GREEDY
    assert _covers(kept)


def test_adversarial_negative_budget_is_off():
    assert len(_kept(exact_nodes=-5)) == _GREEDY


def test_adversarial_empty_book():
    assert _prune(_EdgeBook(Twins.COLLAPSE), PruneMode.SET_COVER, 0.95, _MAP_ENTRIES, 9) == []


def _run_cli(tmp_path, monkeypatch, *extra) -> dict:
    seen: dict = {}

    def spy(**kwargs):
        seen.update(kwargs)
        return 0, 0

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    monkeypatch.setattr(minimize, "minimize_corpus", spy)
    argv = ["fuzzer-tool", "minimize", "pkg:fn", "-d", str(corpus), "-c", "--inprocess", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    assert commands.main() == 0
    return seen


def test_cli_flag_reaches_minimize(tmp_path, monkeypatch):
    seen = _run_cli(tmp_path, monkeypatch, "--exact-cover-nodes", str(_BUDGET))

    assert seen["exact_nodes"] == _BUDGET


def test_cli_default_is_off(tmp_path, monkeypatch):
    assert _run_cli(tmp_path, monkeypatch)["exact_nodes"] == 0


def _replay(tmp_path, monkeypatch, **kwargs) -> int:
    """Seeds left after minimize replays the fixture through its real wiring."""
    from fuzzer_tool.adapters import process

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _FakeShm.table = {}
    paths = []
    for name, edges in _EDGES.items():
        data = bytes([ord(name[1]) + 1]) * _SIZES[name]
        path = corpus / f"{name}.bin"
        path.write_bytes(data)
        _FakeShm.table[data] = set(edges)
        paths.append(path)

    monkeypatch.setattr(minimize, "ShmCoverage", _FakeShm)
    monkeypatch.setattr(process, "run_target_stdin", _fake_run)
    minimize._minimize_with_coverage(paths, "t", 1.0, False, None, None, corpus, **kwargs)
    return len([p for p in corpus.iterdir() if p.is_file()])


def test_replay_default_keeps_greedy(tmp_path, monkeypatch):
    assert _replay(tmp_path, monkeypatch) == _GREEDY


def test_replay_exact_reaches_prune(tmp_path, monkeypatch):
    assert _replay(tmp_path, monkeypatch, exact_nodes=_BUDGET) == _OPTIMUM
