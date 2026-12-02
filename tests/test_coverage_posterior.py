"""Tests for the coverage-posterior calibration monitor.

The load-bearing split mirrors ``test_randomness.py`` and
``test_discovery_uniformity.py``: calibration tests (a forecast stream that
matches its realized outcomes must read as calibrated, ECE ~ 0; a forecast
that merely matches the base rate must read as zero skill, not as skillful),
discrimination tests (confidently wrong and wrong-signed forecasts must be
flagged, with the direction named), the Hard Rule 46 A/A control (two
identical streams must produce identical verdicts -- an oracle that cannot
fail on identical inputs is not an oracle), an adversarial class (partial /
NaN / foreign-typed richness dicts must degrade, never raise), and the
wiring surfaces (registry construction, status line, report section).

Pairing semantics get their own class first: the monitor scores tick t-1's
forecast against tick t's outcome, so every test that wants an exact pair
list must respect the one-tick lag -- ``_feed_pairs`` exists so each test
states its intent once instead of re-deriving the shift.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.core.analyzers.analyzer_coverage_posterior import (
    CoveragePosteriorMonitor,
    out_of_model_share,
)


def _gt(p, saturation=0.8, m=12):
    """A ``good_turing_estimate()``-shaped dict around discovery prob *p*.

    ``n``/``chao2``/``f0`` are kept consistent with *saturation* so the
    out-of-model share reads back as ``1 - saturation``.
    """
    n = 100
    chao2 = n / saturation
    f0 = chao2 - n
    return {
        "n": n,
        "n1": 40,
        "n2": 20,
        "m": m,
        "chao2": chao2,
        "saturation": saturation,
        "estimated_undiscovered": int(f0),
        "sample_coverage": 1.0 - p,
        "discovery_probability": p,
        "ci_low": float(n),
        "ci_high": chao2,
        "confidence": "low",
    }


def _feed_pairs(m, pairs):
    """Drive ticks so the monitor's internal pair list becomes *pairs*.

    tick t stores its forecast as pending; tick t+1's outcome scores it.
    The first tick's outcome is a dummy (nothing is pending yet) and the
    final tick's forecast is a dummy (never scored) -- the one-tick lag
    costs two dummy values, everything in between is exact.
    """
    if not pairs:
        return
    m.tick(_gt(pairs[0][0]), True)
    for j in range(1, len(pairs)):
        # This tick's outcome scores the *previous* pair's outcome slot.
        m.tick(_gt(pairs[j][0]), pairs[j - 1][1])
    m.tick(_gt(0.0), pairs[-1][1])


class TestTickPairing:
    def test_first_tick_pairs_nothing(self):
        m = CoveragePosteriorMonitor()
        m.tick(_gt(0.3), True)
        v = m.verdict()
        assert v["pairs"] == 0
        assert v["brier"] is None

    def test_prediction_scores_against_next_outcome(self):
        m = CoveragePosteriorMonitor(min_pairs=1)
        m.tick(_gt(0.25), True)  # forecast 0.25 pending; outcome unscored
        m.tick(_gt(0.5), False)  # scores (0.25, 0); forecast 0.5 pending
        assert m.verdict()["pairs"] == 1
        assert m.brier() == 0.25**2  # (0.25 - 0)^2

    def test_outcome_without_pending_is_unscored(self):
        m = CoveragePosteriorMonitor(min_pairs=1)
        m.tick({"discovery_probability": float("nan")}, True)
        m.tick(_gt(0.5), False)  # no pending -> nothing scored yet
        assert m.verdict()["pairs"] == 0

    def test_window_bounds_memory(self):
        m = CoveragePosteriorMonitor(window=16)
        _feed_pairs(m, [(0.5, bool(i % 3)) for i in range(64)])
        assert m.verdict()["pairs"] <= 16


class TestBrierAndSkill:
    def test_none_before_pairs(self):
        m = CoveragePosteriorMonitor()
        assert m.brier() is None
        assert m.brier_skill() is None

    def test_perfect_binary_forecaster(self):
        outcomes = [True, False, True, True, False, True, True, True, False, False]
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        # Forecast at tick t is the outcome that will land at tick t+1.
        for i, o in enumerate(outcomes):
            nxt = outcomes[i + 1] if i + 1 < len(outcomes) else o
            m.tick(_gt(1.0 if nxt else 0.0), o)
        assert m.brier() == 0.0
        assert m.brier_skill() == 1.0  # B_climo > 0 (mixed outcomes), B = 0

    def test_constant_half_is_exactly_uninformative(self):
        # (0.5 - o)^2 == 0.25 for o in {0, 1}: every pair contributes 1/4.
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        _feed_pairs(m, [(0.5, bool(i % 2)) for i in range(40)])
        assert m.brier() == 0.25
        assert m.brier_skill() <= 0.0  # 0.25 vs climatology q(1-q) <= 0.25

    def test_climatology_forecaster_has_zero_skill(self):
        # Always forecasting the base rate scores exactly q(1-q) = its own
        # climatology Brier, so BSS = 1 - B/B_climo = 0.
        pairs = [(0.3, True)] * 3 + [(0.3, False)] * 7  # q = 0.3
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        _feed_pairs(m, pairs)
        assert m.brier() == pytest.approx(0.3 * 0.7)
        assert m.brier_skill() == pytest.approx(0.0)

    def test_degenerate_climatology_has_no_skill_number(self):
        # All outcomes identical -> q(1-q) = 0 -> skill is undefined, not 0.
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        _feed_pairs(m, [(0.5, True)] * 8)
        assert m.brier_skill() is None


class TestCalibration:
    def test_perfect_single_bin_reads_zero_ece(self):
        pairs = [(0.8, True)] * 16 + [(0.8, False)] * 4  # observed = 0.8
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        assert m.ece() == pytest.approx(0.0)
        # Same (pred, actual, n) tuple shape op_monte_carlo reports.
        assert m.calibration_report()["80-90%"] == pytest.approx((0.8, 0.8, 20))

    def test_confidently_wrong_ece_is_the_gap(self):
        pairs = [(0.9, True)] * 3 + [(0.9, False)] * 7  # observed = 0.3
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        assert m.ece() == pytest.approx(0.9 - 0.3)

    def test_bins_below_min_bin_are_excluded(self):
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=5)
        _feed_pairs(m, [(0.4, True), (0.4, False)])
        assert m.calibration_report() == {}
        assert m.ece() is None

    def test_bin_edges_follow_monte_carlo_convention(self):
        # Same bucketing op_monte_carlo.calibration_report uses:
        # min(int(p * 10), 9), labels "i0-i0+10%".
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        _feed_pairs(m, [(0.97, False), (0.0, False), (1.0, True)])
        labels = set(m.calibration_report())
        assert labels == {"0-10%", "90-100%"}

    def test_predictions_clamped_into_unit_interval(self):
        m = CoveragePosteriorMonitor(min_pairs=1, min_bin=1)
        _feed_pairs(m, [(1.5, False), (-0.2, False)])
        labels = set(m.calibration_report())
        # 1.5 clamps to 1.0 -> bin 9; -0.2 clamps to 0.0 -> bin 0.
        assert labels == {"0-10%", "90-100%"}


class TestOutOfModel:
    def test_share_is_one_minus_saturation(self):
        gt = _gt(0.02, saturation=0.8)  # n=100, chao2=125, f0=25
        assert out_of_model_share(gt) == pytest.approx(25 / 125)

    def test_empty_dict_is_no_information(self):
        assert out_of_model_share({}) is None

    def test_zero_edges_is_no_information(self):
        assert out_of_model_share({"n": 0, "m": 0, "saturation": 0.0}) is None

    def test_single_sampling_unit_is_no_information(self):
        # m < 2: every edge is a singleton by construction; the estimator
        # itself declares no information about a second unit.
        assert out_of_model_share({"n": 5, "m": 1, "saturation": 1.0}) is None

    def test_fully_saturated_is_zero(self):
        assert out_of_model_share({"n": 5, "m": 3, "saturation": 1.0}) == 0.0

    def test_verdict_carries_latest_share(self):
        m = CoveragePosteriorMonitor()
        m.tick(_gt(0.2, saturation=0.75), True)
        assert m.verdict()["out_of_model"] == 0.25


class TestVerdict:
    def test_insufficient_below_min_pairs(self):
        m = CoveragePosteriorMonitor(min_pairs=64)
        _feed_pairs(m, [(0.5, True)] * 10)
        v = m.verdict()
        assert v["verdict"] == "insufficient"
        assert v["miscalibrated"] is False

    def test_calibrated_stream(self):
        pairs = [(0.8, True)] * 16 + [(0.8, False)] * 4
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        v = m.verdict()
        assert v["verdict"] == "calibrated"
        assert v["miscalibrated"] is False
        assert v["base_rate"] == 0.8

    def test_overconfident_direction(self):
        pairs = [(0.9, True)] * 3 + [(0.9, False)] * 7
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        v = m.verdict()
        assert v["verdict"] == "overconfident"
        assert v["bias"] == pytest.approx(0.9 - 0.3)  # predicted minus realized

    def test_underconfident_direction(self):
        pairs = [(0.1, True)] * 7 + [(0.1, False)] * 3
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        v = m.verdict()
        assert v["verdict"] == "underconfident"
        assert v["bias"] == pytest.approx(0.1 - 0.7)

    def test_reset_clears_state(self):
        m = CoveragePosteriorMonitor()
        _feed_pairs(m, [(0.5, True)] * 4)
        m.reset()
        assert m.verdict()["pairs"] == 0


class TestFalsification:
    def test_monitor_flags_a_confidently_wrong_oracle(self):
        """Falsification (Hard Rule 23): the calibration oracle must be
        able to fail. A forecast at 90% that realizes 30% must be flagged,
        not averaged away."""
        pairs = [(0.9, True)] * 3 + [(0.9, False)] * 7
        m = CoveragePosteriorMonitor(min_pairs=1)
        _feed_pairs(m, pairs)
        assert m.verdict()["miscalibrated"] is True

    def test_aa_control_identical_streams_agree(self):
        """Hard Rule 46: the control against itself. Two monitors fed the
        identical stream must return identical verdict dicts -- a mismatch
        means the monitor is nondeterministic, not that the stream differs."""
        pairs = [(0.4, bool(i % 3)) for i in range(30)]
        m1 = CoveragePosteriorMonitor()
        m2 = CoveragePosteriorMonitor()
        _feed_pairs(m1, pairs)
        _feed_pairs(m2, pairs)
        assert m1.verdict() == m2.verdict()


class TestAdversarial:
    def test_partial_richness_dicts_never_raise(self):
        m = CoveragePosteriorMonitor()
        for gt in ({}, {"n": 3}, None, {"discovery_probability": "x"}, [1, 2]):
            m.tick(gt, True)
        assert isinstance(m.verdict(), dict)

    def test_non_bool_outcomes_coerced(self):
        m = CoveragePosteriorMonitor(min_pairs=1)
        m.tick(_gt(0.5), 1)
        m.tick(_gt(0.5), 0)
        v = m.verdict()
        assert v["pairs"] == 1  # 1 -> True scored the 0.5 forecast


class TestWiredIn:
    """The monitor existing is not the same as the main loop calling it
    (``tests/test_regression_resize_on_drops.py``'s TestItIsActuallyWiredIn
    pattern): the tick must be inside Fuzzer.run's stats-interval block,
    pinned next to the discovery_uniformity line whose delta it scores."""

    def test_stats_interval_block_calls_tick(self):
        import inspect

        from fuzzer_tool.services.fuzzer import Fuzzer

        src = inspect.getsource(Fuzzer.run)
        assert "_coverage_posterior.tick(" in src, (
            "CoveragePosteriorMonitor is constructed but never fed from the "
            "main loop; the calibration would stay empty forever"
        )

    def test_tick_pinned_next_to_discovery_uniformity(self):
        """Pinned to the discovery_uniformity update so a refactor cannot
        quietly orphan the tick into a branch that never executes."""
        import inspect

        from fuzzer_tool.services.fuzzer import Fuzzer

        lines = inspect.getsource(Fuzzer.run).splitlines()
        du = next(i for i, ln in enumerate(lines) if "_discovery_uniformity.update(" in ln)
        # 20 lines covers the intervening comment block explaining the
        # read-only discipline; anything further counts as drift.
        window = "\n".join(lines[du : du + 20])
        assert "_coverage_posterior.tick(" in window, (
            "the coverage-posterior tick drifted away from the "
            "stats-interval block that computes its delta"
        )


class TestStatusLinePrinter:
    def _reporter(self, f):
        from fuzzer_tool.services.stats import StatsReporter

        return StatsReporter(f)

    def test_magic_mock_fuzzer_stays_silent(self):
        # An unconfigured Mock answers _last_cov_post with another Mock;
        # the printer must type-check, not None-check (same discipline as
        # _print_stats_garch_str).
        r = self._reporter(MagicMock())
        assert r._print_stats_cov_posterior_str(MagicMock()) == ""

    def test_silent_until_miscalibrated(self):
        cal = {"verdict": "calibrated", "miscalibrated": False, "ece": 0.01}
        f = SimpleNamespace(_last_cov_post=cal)
        r = self._reporter(f)
        assert r._print_stats_cov_posterior_str(f) == ""

    def test_renders_miscalibration_alarm(self):
        cal = {
            "verdict": "overconfident",
            "miscalibrated": True,
            "ece": 0.6,
            "bss": -0.9,
            "pairs": 10,
            "out_of_model": 0.25,
        }
        f = SimpleNamespace(_last_cov_post=cal)
        s = self._reporter(f)._print_stats_cov_posterior_str(f)
        assert "cov-post" in s
        assert "MISCAL" in s and "overconfident" in s
        assert "oom" in s and "25.0%" in s
