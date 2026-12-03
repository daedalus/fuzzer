"""Seed-arena byte-diversity arm (core/schedulers/seed_diverse.py).

Repurposes the dead ``SeedPicker._pick_by_similarity``: pick the seed least
similar, in bytes, to the recently picked ones. Falsification: the
incremental scheduler must match a brute-force oracle pick for pick, and the
oracle is first run against itself (Hard Rule 46). Adversarial: ties, sub-gram
seeds, corpus churn, window expiry, misaligned inputs.
"""

import ast
import inspect
from types import SimpleNamespace

import pytest

from fuzzer_tool.core.byte_sketch import ByteSketch
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.seed_diverse import BANDS, ROWS, SeedDiverseScheduler
from tests.support.scripted_rng import ScriptedRng

SEED_A = b"AAAA-header-0001"
SEED_A2 = b"AAAA-header-0002"
SEED_B = b"zzzz-other-thing"


def _family(rng: RandPool, bases: int, kids: int) -> list[bytes]:
    """Seeds in families: each base plus *kids* one-byte variants of it."""
    out = []
    for _ in range(bases):
        base = bytearray(rng.randbytes(48))
        out.append(bytes(base))
        for _ in range(kids):
            kid = bytearray(base)
            kid[rng.randrange(len(kid))] ^= 0xFF
            out.append(bytes(kid))
    return out


class _Oracle:
    """Brute force: bands as raw signature tuples (no key folding), stamps by content."""

    def __init__(self, rng) -> None:
        self._rng = rng
        self._sk = ByteSketch()
        self._stamp: dict[bytes, int] = {}
        self._clock = 0

    def _bands(self, seed: bytes) -> list[tuple[int, ...]]:
        sig = self._sk.sketch(seed).tolist()
        return [tuple(sig[b * ROWS : (b + 1) * ROWS]) for b in range(BANDS)]

    def select(self, ids: list[str], seeds: list[bytes]) -> str:
        self._stamp = {s: t for s, t in self._stamp.items() if s in seeds}
        touched = [self._stamp.get(s, -1) for s in seeds]
        low = min(touched)
        best = [i for i, v in enumerate(touched) if v == low]
        i = best[0] if len(best) == 1 else self._rng.choice(best)
        picked = self._bands(seeds[i])
        for s in seeds:
            if any(a == b for a, b in zip(self._bands(s), picked, strict=True)):
                self._stamp[s] = self._clock
        self._clock += 1
        return ids[i]


def _run(picker, corpus_steps):
    out = []
    for corpus in corpus_steps:
        ids = [f"k{hash(s) & 0xFFFF:04x}-{i}" for i, s in enumerate(corpus)]
        out.append(picker(ids, corpus))
    return out


def _steps():
    """40 picks over a churning corpus: growth, a removal, a replacement."""
    rng = RandPool(seed=61)
    corpus = _family(rng, bases=4, kids=3)
    steps = []
    for step in range(40):
        if step == 12:
            corpus = corpus + _family(rng, bases=1, kids=2)
        if step == 20:
            corpus = corpus[1:]
        if step == 30:
            corpus = corpus[:-1] + [b"\x00" * 48]
        steps.append(list(corpus))
    return steps


class TestOracle:
    def test_control_oracle_matches_itself(self):
        """Hard Rule 46: two oracle runs on identical draws must agree."""
        a = _run(_Oracle(RandPool(seed=5)).select, _steps())
        b = _run(_Oracle(RandPool(seed=5)).select, _steps())
        assert a == b

    def test_matches_oracle_pick_for_pick(self):
        expected = _run(_Oracle(RandPool(seed=5)).select, _steps())
        got = _run(SeedDiverseScheduler(rng=RandPool(seed=5)).select_seed, _steps())
        assert got == expected


class TestSelectSeed:
    def test_avoids_recent_family(self):
        """A picked first (scripted tie-break); A2 resembles A, so B comes next."""
        s = SeedDiverseScheduler(rng=ScriptedRng(choice_idxs=[0]))
        ids, seeds = ["a", "a2", "b"], [SEED_A, SEED_A2, SEED_B]
        assert s.select_seed(ids, seeds) == "a"
        assert s.select_seed(ids, seeds) == "b"

    def test_empty_returns_empty_string(self):
        assert SeedDiverseScheduler().select_seed([], []) == ""

    def test_single_seed_draws_nothing(self):
        s = SeedDiverseScheduler(rng=ScriptedRng())
        assert s.select_seed(["only"], [SEED_A]) == "only"

    def test_misaligned_inputs_rejected(self):
        with pytest.raises(ValueError):
            SeedDiverseScheduler().select_seed(["a", "b"], [SEED_A])

    def test_sub_gram_seeds(self):
        """Seeds under 4 bytes all sketch alike: still a valid, oracle-equal pick."""
        steps = [[b"", b"x", b"xy", b"abcdefgh"]] * 4
        expected = _run(_Oracle(RandPool(seed=2)).select, steps)
        assert _run(SeedDiverseScheduler(rng=RandPool(seed=2)).select_seed, steps) == expected

    def test_state_bounded_by_live_corpus(self):
        s = SeedDiverseScheduler(rng=RandPool(seed=3))
        corpus = _family(RandPool(seed=4), bases=3, kids=2)
        s.select_seed([str(i) for i in range(len(corpus))], corpus)
        small = corpus[:2]
        s.select_seed(["0", "1"], small)
        assert s.tracked_len() == len(small)

    def test_cycles_every_family_before_repeating(self):
        """Distinct families: each family picked once before any is picked twice."""
        corpus = _family(RandPool(seed=9), bases=5, kids=2)
        ids = [str(i) for i in range(len(corpus))]
        s = SeedDiverseScheduler(rng=RandPool(seed=1))
        family = {i: i // 3 for i in range(len(corpus))}
        picks = [family[int(s.select_seed(ids, corpus))] for _ in range(5)]
        assert sorted(picks) == list(range(5))

    def test_record_and_stats(self):
        s = SeedDiverseScheduler()
        s.record("z", success=True)
        s.record("a", success=False)
        assert list(s.bandit_stats()) == ["a", "z"]
        assert s.bandit_stats()["z"] == (1.0, 0.0)

    def test_supports_priors_is_false(self):
        assert SeedDiverseScheduler.supports_priors is False


def _profile():
    return SimpleNamespace(format_signature=None, boundary_markers=[], magic_bytes=[])


class TestSeedPickerWiring:
    def _fuzzer(self, enabled=True, corpus=(SEED_A, SEED_A2, SEED_B)):
        f = SimpleNamespace(
            corpus=list(corpus),
            seed_meta={},
            _use_elo=True,
            _elo=SimpleNamespace(select_strategy=lambda keys, **_: "seed_diverse"),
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
            _profile=_profile(),
            _kruskal_count=None,
        )
        f._use_seed_diverse = enabled
        f._seed_diverse = (
            SeedDiverseScheduler(rng=ScriptedRng(choice_idxs=[0])) if enabled else None
        )
        f._seed_key = lambda data: data
        return f

    def _picker(self, f):
        from fuzzer_tool.services.seed_picker import SeedPicker

        sp = SeedPicker.__new__(SeedPicker)
        sp.f = f
        sp._rng = f._rng
        return sp

    def test_eligible_and_dispatched_under_elo(self):
        f = self._fuzzer()
        picked = self._picker(f)._pick_seed_elo()
        assert "diverse" in f._seed_strategy_pool
        assert f._seed_strategy == "diverse"
        assert picked == SEED_A

    def test_not_eligible_when_disabled_or_empty(self):
        for f in (self._fuzzer(enabled=False), self._fuzzer(corpus=())):
            f._use_boltzmann = True
            f._elo = SimpleNamespace(select_strategy=lambda keys, **_: "seed_unhandled")
            self._picker(f)._pick_seed_elo()
            assert "diverse" not in f._seed_strategy_pool

    def test_successive_picks_diverge(self):
        sp = self._picker(self._fuzzer())
        assert [sp._pick_seed_diverse_seed() for _ in range(2)] == [SEED_A, SEED_B]

    def test_disabled_or_empty_returns_none(self):
        for f in (self._fuzzer(enabled=False), self._fuzzer(corpus=())):
            assert self._picker(f)._pick_seed_diverse_seed() is None

    def test_non_elo_fallback_dispatches(self, monkeypatch):
        f = self._fuzzer()
        f._use_elo = False
        sp = self._picker(f)
        monkeypatch.setattr(sp, "_update_temperature", lambda: None)
        monkeypatch.setattr(sp, "weighted_pick_seed", lambda: pytest.fail("weighted won"))
        assert sp.pick_seed() == SEED_A

    def test_dead_picker_removed(self):
        from fuzzer_tool.services.seed_picker import SeedPicker

        assert not hasattr(SeedPicker, "_pick_by_similarity")


class TestFuzzerWiring:
    def test_registered_as_seed_strategy(self):
        from fuzzer_tool.services.fuzzer import _SEED_STRATEGY_NAMES

        assert "diverse" in _SEED_STRATEGY_NAMES

    def test_constructor_flag_defaults_off(self):
        from fuzzer_tool.services.fuzzer import Fuzzer

        params = inspect.signature(Fuzzer.__init__).parameters
        assert params["seed_diverse_scheduler"].default is False

    def test_cli_passes_flag(self):
        from fuzzer_tool.cli import commands

        tree = ast.parse(inspect.getsource(commands.cmd_fuzz))
        calls = [
            {k.arg for k in n.keywords}
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Fuzzer"
        ]
        assert calls
        assert all("seed_diverse_scheduler" in k for k in calls)
        assert "seed_diverse_scheduler" in commands._HAIL_MARY_FLAGS

    def test_parser_declares_flag(self):
        from fuzzer_tool.cli import commands
        from tests.test_regression_cli_fuzzer_kwargs import _fuzz_parser_dests

        assert "seed_diverse_scheduler" in _fuzz_parser_dests(
            ast.parse(inspect.getsource(commands))
        )

    def test_exported(self):
        from fuzzer_tool.core import schedulers

        assert "SeedDiverseScheduler" in schedulers.__all__
