"""formal/tla/ContentNovelty.tla: the refit lifecycle bound to the real code.

The spec is hand-written (the real state is a byte-keyed score cache and a
numpy model the extractor cannot represent). Two things keep it honest:

* TLC checks the safety invariants, the reachability witnesses, one mutated
  spec that must fail a named invariant, and the conditional liveness.
* ``TestCodeMatchesSpec`` replays the same lifecycle through
  ``ContentNoveltySeedStrategy``: one fit attempt per corpus stamp, no refit
  before the interval, and a cache rebuilt by every refit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402

from fuzzer_tool.core.schedulers.seed_content_novelty import (  # noqa: E402
    ContentNoveltySeedStrategy,
)
from tests.support import tla_live as live  # noqa: E402
from tests.support import tla_reach as reach  # noqa: E402

_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


# ── TLC ─────────────────────────────────────────────────────────────


def _tlc(tmp_path, *, cfg="ContentNovelty.cfg", spec=None):
    """Violated invariant names (empty: clean) of ContentNovelty.tla under *cfg*."""
    text = spec if spec is not None else (_TLA / "ContentNovelty.tla").read_text()
    (tmp_path / "ContentNovelty.tla").write_text(text)
    (tmp_path / "run.cfg").write_text((_TLA / cfg).read_text())
    res = tla_extract.run_spec(tmp_path, "ContentNovelty", _JAR, cfg="run.cfg", workers=4)
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
def test_spec_invariants_hold(tmp_path):
    assert _tlc(tmp_path) == set()


@needs_tlc
def test_terminates_under_fairness(tmp_path):
    assert (
        live.check(tmp_path, "ContentNovelty", "ContentNoveltyLive.cfg", _JAR) is live.Verdict.HOLDS
    )


_REACH = reach.cfg_witnesses("ContentNoveltyReach.cfg")


def test_reach_cfg_matches_spec():
    assert sorted(_REACH) == sorted(reach.spec_witnesses("ContentNovelty"))


@needs_tlc
@pytest.mark.parametrize("witness", _REACH)
def test_invariant_guard_is_reached(tmp_path, witness):
    assert reach.violated(tmp_path, "ContentNovelty", "ContentNoveltyReach.cfg", witness, _JAR) == {
        witness
    }


_MUTANTS = {
    # retry a refused stamp: the wedge _failed_stamp exists to prevent
    "NoRetrySameStamp": ("/\\ ~failedSame\n", "\n"),
    # drop the cadence: a second fit can land immediately after the first
    "NoEarlyRefit": ("/\\ (fitted \\/ execs - last >= Interval)\n", "\n"),
}


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_MUTANTS))
def test_mutated_spec_fails_its_invariant(tmp_path, invariant):
    old, new = _MUTANTS[invariant]
    text = (_TLA / "ContentNovelty.tla").read_text()
    assert text.count(old) == 1, old
    assert invariant in _tlc(tmp_path, spec=text.replace(old, new))


# ── real code, same lifecycle ───────────────────────────────────────


class FakeRng:
    def __init__(self, index=0):
        self._index = index

    def sample(self, population, k):
        return list(population[:k])

    def weighted_choice(self, seq, weights):
        return seq[self._index]


def _corpus(n, start=0):
    x = (start or 1) & 0xFFFFFFFF
    out = []
    for _ in range(n):
        vals = []
        for _ in range(8):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= x >> 17
            x ^= (x << 5) & 0xFFFFFFFF
            vals.append(x)
        out.append(b"HDR" + bytes(v & 0xFF for v in vals))
    return out


class TestCodeMatchesSpec:
    def test_no_retry_same_stamp(self, monkeypatch):
        strategy = ContentNoveltySeedStrategy(FakeRng())
        calls = []
        real = strategy.model.fit

        def counting(seeds, rng=None):
            calls.append(len(seeds))
            return real(seeds, rng)

        monkeypatch.setattr(strategy.model, "fit", counting)
        # Distinct seeds, identical features: every fit refuses.
        flat = [b"\x00" * 1000 + bytes([i]) for i in range(16)]
        for _ in range(5):
            assert strategy.select(flat) in flat
        assert len(calls) == 1
        assert strategy.stats()["skip"] == "degenerate corpus"

    def test_no_early_refit(self):
        strategy = ContentNoveltySeedStrategy(FakeRng(), refit_interval=2)
        corpus = _corpus(20)
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 1

        corpus = corpus + _corpus(1, start=99)
        strategy.observe(corpus[0])
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 1

        strategy.observe(corpus[0])
        strategy.select(corpus)
        assert strategy.stats()["refits"] == 2

    def test_scores_current_after_refit(self):
        strategy = ContentNoveltySeedStrategy(FakeRng(), refit_interval=2)
        corpus = _corpus(20)
        strategy.select(corpus)
        corpus = corpus + _corpus(3, start=200)
        strategy.observe(corpus[0])
        strategy.observe(corpus[0])
        strategy.select(corpus)
        # Every live seed carries a score from the current model.
        assert strategy.stats()["scored"] == len(set(corpus))
