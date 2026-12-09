"""Gittins index (core/gittins.py) and the ``gittins`` seed arm."""

from __future__ import annotations

from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest

from fuzzer_tool.core import gittins
from fuzzer_tool.core.seed_quality import BayesianSeedQuality
from fuzzer_tool.services.seed_picker import SeedPicker

# --- an independent reference ---------------------------------------------
#
# Finite-horizon DP for ONE state by bisection on the retirement rate: no
# shared code, no grid, no lattice table.  Horizon H makes it exact only up
# to gamma**H, so it is compared at gamma = 0.9 where 0.9**H is negligible.


def _reference_index(s: int, f: int, gamma: float, horizon: int = 140) -> float:
    def continue_wins(lam: float) -> bool:
        retire = lam / (1.0 - gamma)

        @cache
        def w(ss: int, ff: int, depth: int) -> float:
            if depth == horizon:
                return retire
            mu = (ss + 1.0) / (ss + ff + 2.0)
            cont = mu + gamma * (
                mu * w(ss + 1, ff, depth + 1) + (1 - mu) * w(ss, ff + 1, depth + 1)
            )
            return max(retire, cont)

        mu0 = (s + 1.0) / (s + f + 2.0)
        cont0 = mu0 + gamma * (mu0 * w(s + 1, f, 1) + (1 - mu0) * w(s, f + 1, 1))
        return cont0 > retire

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if continue_wins(mid):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_regression_gittins_lattice_edge_is_finite():
    """Integer posteriors at ``alpha + beta - 2 == n_max - 2`` read the
    bilinear corner on the cut layer, which was NaN; ``NaN * 0`` stayed NaN
    and poisoned the argmax."""
    n_max = 60
    for s in (0, 1, 29, 57, 58):
        f = n_max - 2 - s
        got = gittins.index_array(np.array([1.0 + s]), np.array([1.0 + f]), n_max=n_max)[0]
        assert np.isfinite(got)
        assert got >= (1.0 + s) / (2.0 + s + f) - 1e-12


class TestIndex:
    def test_matches_published_gittins_jones_value(self):
        # Gittins & Jones: nu(1,1) = 0.7029 at gamma = 0.9.
        assert gittins.index(1, 1, gamma=0.9) == pytest.approx(0.7029, abs=1e-3)

    @pytest.mark.parametrize("s,f", [(0, 0), (0, 4), (1, 1), (3, 2), (2, 9), (6, 6)])
    def test_matches_independent_reference(self, s, f):
        got = gittins.index(1 + s, 1 + f, gamma=0.9)
        assert got == pytest.approx(_reference_index(s, f, 0.9), abs=2e-3)

    def test_control_reference_is_not_the_mean(self):
        """Hard Rule 46: the oracle must be able to disagree with a wrong answer."""
        ref = _reference_index(0, 4, 0.9)
        assert ref > 1.25 * (1 / 6)  # Beta(1, 5) has mean 1/6; at gamma 0.9 the bonus is ~1.5x

    def test_index_never_below_the_mean_and_never_above_one(self):
        t = gittins.build_table(60, 0.95)
        s, f = np.indices(t.shape)
        valid = s + f <= 60
        assert np.isfinite(t[valid]).all()
        mean = (s + 1.0) / (s + f + 2.0)
        assert (t[valid] >= mean[valid] - 1e-12).all()
        assert (t[valid] <= 1.0).all()

    def test_monotone_in_successes_at_fixed_observations(self):
        t = gittins.build_table(60, 0.95)
        for n in range(1, 59):
            col = np.array([t[s, n - s] for s in range(n + 1)])
            assert (np.diff(col) >= -1e-9).all()

    def test_more_failures_lower_the_index(self):
        assert gittins.index(1, 5) < gittins.index(1, 2) < gittins.index(1, 1)

    def test_bonus_over_the_mean_shrinks_with_evidence(self):
        small = gittins.index(1, 6) / (1 / 7)
        large = gittins.index(1, 200) / (1 / 201)
        assert small > large > 1.0

    def test_beyond_the_lattice_is_exactly_the_mean(self):
        a, b = 40.0, 400.0  # alpha + beta - 2 = 438 >= n_max
        got = gittins.index_array(np.array([a]), np.array([b]), n_max=300)[0]
        assert got == a / (a + b)

    @pytest.mark.parametrize("a,b", [(0.5, 3.0), (3.0, 0.5), (1e-6, 1e-6)])
    def test_priors_below_one_fall_back_to_the_mean(self, a, b):
        assert gittins.index(a, b) == pytest.approx(a / (a + b))

    def test_fractional_parameters_interpolate_between_neighbours(self):
        lo, hi = gittins.index(2, 8), gittins.index(3, 8)
        mid = gittins.index(2.5, 8)
        assert min(lo, hi) <= mid <= max(lo, hi)
        assert mid == pytest.approx((lo + hi) / 2, abs=1e-12)

    def test_array_form_equals_scalar_form(self):
        a = np.array([1.0, 2.0, 5.0, 3.5])
        b = np.array([1.0, 9.0, 5.0, 20.25])
        vec = gittins.index_array(a, b)
        for i in range(len(a)):
            assert vec[i] == pytest.approx(gittins.index(a[i], b[i]))

    @pytest.mark.parametrize("gamma", [0.0, 1.0, -0.1, 1.5])
    def test_invalid_gamma_is_rejected(self, gamma):
        with pytest.raises(ValueError, match="gamma"):
            gittins.build_table(10, gamma)

    def test_retirement_value_is_the_index_over_one_minus_gamma(self):
        nu = gittins.index(2, 5, gamma=0.9)
        assert gittins.retirement_value(2, 5, gamma=0.9) == pytest.approx(nu / 0.1)

    def test_table_is_read_only(self):
        with pytest.raises(ValueError, match="read-only"):
            gittins.build_table(20, 0.9)[0, 0] = 0.0

    def test_larger_gamma_means_more_exploration_bonus(self):
        assert gittins.index(1, 1, gamma=0.99) > gittins.index(1, 1, gamma=0.9)


# --- BayesianSeedQuality ---------------------------------------------------


class _FirstOfTies:
    """RNG whose ``randrange`` records its bound and picks a scripted slot."""

    def __init__(self, picks):
        self._picks = iter(picks)
        self.bounds = []

    def randrange(self, n):
        self.bounds.append(n)
        return next(self._picks)


def _quality(rng=None, **kw):
    return BayesianSeedQuality(rng=rng, **kw)


class TestSeedQualitySelection:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _quality().gittins_select_index([])

    def test_single_seed_needs_no_draw(self):
        assert _quality(rng=_FirstOfTies([])).gittins_select_index(["a"]) == 0

    def test_picks_the_highest_index_not_the_highest_mean(self):
        """A veteran at 1 hit in 12 (mean 0.14) loses to an untouched seed."""
        q = _quality()
        q.init_seed("fresh")
        q.init_seed("veteran")
        q._alpha["veteran"], q._beta["veteran"] = 2.0, 12.0
        assert q.gittins_select_index(["veteran", "fresh"]) == 1

    def test_prefers_a_proven_seed_over_a_failing_one(self):
        q = _quality()
        q._alpha.update(good=6.0, bad=1.0)
        q._beta.update(good=6.0, bad=40.0)
        assert q.gittins_select_index(["bad", "good"]) == 1

    def test_exact_ties_are_broken_from_the_injected_rng(self):
        rng = _FirstOfTies([2])
        q = _quality(rng=rng)
        ids = ["a", "b", "c", "d"]
        for s in ids:
            q.init_seed(s)
        assert q.gittins_select_index(ids) == 2
        assert rng.bounds == [4]

    def test_ties_only_among_the_top_index(self):
        rng = _FirstOfTies([1])
        q = _quality(rng=rng)
        q._alpha.update(a=1.0, b=1.0, c=1.0)
        q._beta.update(a=1.0, b=1.0, c=30.0)
        assert q.gittins_select_index(["c", "a", "b"]) == 2  # top = {a, b} at 1, 2
        assert rng.bounds == [2]

    def test_unique_winner_consumes_no_randomness(self):
        rng = _FirstOfTies([])
        q = _quality(rng=rng)
        q._alpha.update(a=1.0, b=1.0)
        q._beta.update(a=1.0, b=9.0)
        assert q.gittins_select_index(["b", "a"]) == 1

    def test_unregistered_seed_scores_as_the_default_prior(self):
        q = _quality()
        v = q.gittins_indices(["unknown"])
        assert v[0] == pytest.approx(gittins.index(1, 1))

    def test_reads_the_same_posteriors_as_thompson_sampling(self):
        """Policy-only difference: both use ``_param_arrays``."""
        q = _quality(hierarchical_pooling=1.0)
        for i in range(12):
            q.init_seed(f"s{i}")
            for _ in range(5):
                q.record_outcome(f"s{i}", discovered=i % 3 == 0)
        ids = [f"s{i}" for i in range(12)]
        a, b = q._param_arrays(ids)
        assert q.gittins_indices(ids) == pytest.approx(gittins.index_array(a, b))
        for i, sid in enumerate(ids):
            pa, pb = q._get_pooled_params(sid)
            assert (a[i], b[i]) == pytest.approx((pa, pb))

    def test_pooling_changes_the_index(self):
        plain, pooled = _quality(), _quality(hierarchical_pooling=1.0)
        for q in (plain, pooled):
            for i in range(10):
                q.init_seed(f"s{i}")
                for _ in range(6):
                    q.record_outcome(f"s{i}", discovered=i < 2)
        ids = [f"s{i}" for i in range(10)]
        assert not np.allclose(plain.gittins_indices(ids), pooled.gittins_indices(ids))

    def test_state_roundtrip_preserves_the_ranking(self):
        q = _quality()
        for i, wins in enumerate((0, 1, 3)):
            q.init_seed(f"s{i}")
            for k in range(8):
                q.record_outcome(f"s{i}", discovered=k < wins)
        ids = ["s0", "s1", "s2"]
        q2 = _quality()
        q2.load_state_dict(q.state_dict())
        assert q2.gittins_indices(ids) == pytest.approx(q.gittins_indices(ids))


class TestThompsonPathUnchanged:
    """``_pooled_index`` now goes through ``_param_arrays``; same draw inputs."""

    def test_pooled_draw_receives_the_per_seed_pooled_parameters(self):
        captured = {}

        class Rng:
            def betavariate_array(self, a, b):
                captured["ab"] = (np.array(a), np.array(b))
                return np.array([0.1, 0.9, 0.2])

        q = BayesianSeedQuality(hierarchical_pooling=1.0, rng=Rng())
        ids = ["x", "y", "z"]
        for i, sid in enumerate(ids):
            q.init_seed(sid)
            for k in range(6):
                q.record_outcome(sid, discovered=(k + i) % 2 == 0)
        assert q.select_index(ids) == 1
        a, b = captured["ab"]
        for i, sid in enumerate(ids):
            assert (a[i], b[i]) == pytest.approx(q._get_pooled_params(sid))


# --- the picker arm --------------------------------------------------------


def _picker(corpus, quality, gamma=0.99):
    fuzzer = SimpleNamespace(
        corpus=list(corpus),
        _seed_quality=quality,
        _seed_key=lambda data: data.hex(),
        _rng=SimpleNamespace(choice=lambda seq: seq[0]),
        _gittins_gamma=gamma,
    )
    return SeedPicker(fuzzer), fuzzer


class TestPickerArm:
    CORPUS = [bytes([i]) * 4 for i in range(6)]

    def test_returns_the_seed_at_the_selected_position(self, monkeypatch):
        q = _quality()
        picker, _ = _picker(self.CORPUS, q)
        monkeypatch.setattr(q, "gittins_select_index", lambda _ids, _g: 4)
        assert picker._pick_gittins_seed() is self.CORPUS[4]

    def test_registers_unseen_corpus_seeds(self):
        q = _quality(rng=_FirstOfTies([0]))
        picker, _ = _picker(self.CORPUS, q)
        picker._pick_gittins_seed()
        assert all(c.hex() in q._alpha for c in self.CORPUS)

    def test_passes_the_configured_gamma(self, monkeypatch):
        seen = []
        q = _quality()
        picker, _ = _picker(self.CORPUS, q, gamma=0.9)
        monkeypatch.setattr(q, "gittins_select_index", lambda _ids, g: seen.append(g) or 0)
        picker._pick_gittins_seed()
        assert seen == [0.9]

    def test_picks_the_untouched_seed_in_a_worn_corpus(self):
        q = _quality(rng=_FirstOfTies([]))
        for c in self.CORPUS[:-1]:
            q._alpha[c.hex()], q._beta[c.hex()] = 1.0, 25.0
        picker, _ = _picker(self.CORPUS, q)
        assert picker._pick_gittins_seed() is self.CORPUS[-1]

    def test_declines_gracefully_without_quality_state(self):
        picker, _ = _picker(self.CORPUS, None)
        assert picker._pick_gittins_seed() == self.CORPUS[0]


class TestWiring:
    def test_registered_as_a_seed_strategy(self):
        from fuzzer_tool.services.fuzzer import _SEED_STRATEGY_NAMES

        assert "gittins" in _SEED_STRATEGY_NAMES

    def test_cli_flags_reach_the_parsed_arguments(self):
        from fuzzer_tool.cli.commands import _build_parser

        fuzz = _build_parser().root
        ns = fuzz.parse_args(["fuzz", "t", "--gittins", "--gittins-gamma", "0.9"])
        assert ns.gittins is True
        assert ns.gittins_gamma == 0.9

    def test_defaults_are_off_and_point_ninety_nine(self):
        from fuzzer_tool.cli.commands import _build_parser

        ns = _build_parser().root.parse_args(["fuzz", "t"])
        assert ns.gittins is False
        assert ns.gittins_gamma == 0.99

    @pytest.mark.parametrize("gamma", [0.0, 1.0, 1.5, -1.0])
    def test_fuzzer_rejects_a_bad_gamma_at_startup(self, tmp_path, gamma):
        from unittest.mock import patch

        from fuzzer_tool.services.fuzzer import Fuzzer

        with (
            patch("os.path.isfile", return_value=True),
            patch("os.access", return_value=True),
            pytest.raises(ValueError, match="gittins_gamma"),
        ):
            Fuzzer(
                target="/bin/true",
                corpus_dir=str(tmp_path / "corpus"),
                crashes_dir=str(tmp_path / "crashes"),
                max_len=64,
                timeout=1,
                gittins=True,
                gittins_gamma=gamma,
            )

    def test_the_flag_reaches_the_fuzzer(self, tmp_path):
        from unittest.mock import patch

        from fuzzer_tool.services.fuzzer import Fuzzer

        with patch("os.path.isfile", return_value=True), patch("os.access", return_value=True):
            f = Fuzzer(
                target="/bin/true",
                corpus_dir=str(tmp_path / "corpus"),
                crashes_dir=str(tmp_path / "crashes"),
                max_len=64,
                timeout=1,
                gittins=True,
                gittins_gamma=0.9,
            )
        assert f._use_gittins is True
        assert f._gittins_gamma == 0.9


class TestBenchArms:
    def test_arm_is_one_knob_against_baseline_with_an_aa_control(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))
        from bench_paired import ARM_BASELINES, ARMS

        assert ARMS["seed-gittins"] == ["--gittins"]
        assert ARMS["seed-gittins-ctl"] == []
        assert ARM_BASELINES["seed-gittins"] == "baseline"
        assert ARM_BASELINES["seed-gittins-ctl"] == "baseline"

    def test_the_arm_flag_exists_on_the_fuzz_parser(self):
        from fuzzer_tool.cli.commands import _build_parser

        ns = _build_parser().root.parse_args(["fuzz", "t", *["--gittins"]])
        assert ns.gittins is True
