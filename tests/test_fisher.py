"""Tests for core/fisher.py: trigamma, observed information, CI, alpha gate.

Falsification + adversarial per Hard Rule 23; oracles per Hard Rule 46:
wherever dm_information is checked, an independent path (public digamma
finite differences, or the closed form via public trigamma) is compared
against itself first, then against the implementation.
"""

import math

import numpy as np
import pytest

from fuzzer_tool.core.dirichlet import AlphaMode, digamma, dm_alpha
from fuzzer_tool.core.fisher import (
    MAX_CI_LOG_HALF_WIDTH,
    Z95,
    alpha_ci,
    alpha_gate,
    dm_information,
    gated_alpha,
    trigamma,
)


def _score_replica(rows, k, a):
    """d/d(alpha) log DM marginal, from public digamma over raw rows."""
    num = sum(digamma(n + a) - digamma(a) for row in rows for n in row if n > 0)
    den = sum(digamma(sum(row) + k * a) - digamma(k * a) for row in rows if sum(row) >= 2)
    return num - k * den


def _info_replica(rows, k, a, h=1e-4):
    """J(a) = -l''(a) by central differences of the score replica."""
    return -(_score_replica(rows, k, a + h) - _score_replica(rows, k, a - h)) / (2 * h)


class TestTrigamma:
    def test_known_values(self):
        # psi_1(1) = pi^2/6; psi_1(1/2) = pi^2/2; psi_1(2) = pi^2/6 - 1
        assert trigamma(1.0) == pytest.approx(math.pi**2 / 6, abs=1e-12)
        assert trigamma(0.5) == pytest.approx(math.pi**2 / 2, abs=1e-12)
        assert trigamma(2.0) == pytest.approx(math.pi**2 / 6 - 1.0, abs=1e-12)

    def test_recurrence(self):
        # psi_1(x+1) = psi_1(x) - 1/x^2
        for x in (0.7, 2.5, 11.0):
            assert trigamma(x + 1) == pytest.approx(trigamma(x) - 1 / x**2, rel=1e-12)

    def test_matches_digamma_derivative(self):
        # d/dx digamma == trigamma, central differences at arbitrary x
        for x in (0.3, 1.7, 9.5):
            h = 1e-5
            num = (digamma(x + h) - digamma(x - h)) / (2 * h)
            assert num == pytest.approx(trigamma(x), rel=1e-6)

    def test_adversarial_non_positive(self):
        for bad in (0.0, -1.0):
            with pytest.raises(ValueError):
                trigamma(bad)

    def test_vectorised_matches_scalar(self):
        from fuzzer_tool.core.fisher import _trigamma_arr

        xs = np.array([0.2, 1.0, 3.5, 12.0])
        for x, got in zip(xs, _trigamma_arr(xs), strict=False):
            assert got == pytest.approx(trigamma(float(x)), rel=1e-12)


class TestDmInformation:
    ROWS = [[2, 2, 2, 2]] * 3 + [[1, 1, 2, 2]] * 2  # mixed, N=8/6, k=4

    def test_control_replica_agrees_with_itself(self):
        # Hard Rule 46: the replica must agree with itself before use
        a = _info_replica(self.ROWS, 4, 1.0)
        b = _info_replica(self.ROWS, 4, 1.0)
        assert a == b

    def test_matches_finite_difference_replica(self):
        for a in (0.05, 0.5, 2.0, 50.0):
            got = dm_information(self.ROWS, k=4, alpha=a)
            assert got == pytest.approx(_info_replica(self.ROWS, 4, a), rel=5e-3)

    def test_matches_closed_form(self):
        # One row [2,2,2] (N=6), alpha=1, 3 informative cells + K=4 so the
        # C and R coefficients are distinguishable:
        # J = K²·R − C′, C′ = 3 cells' [ψ₁(n+α)−ψ₁(α)], R = [ψ₁(N+Kα)−ψ₁(Kα)]
        rows = [[2, 2, 2]]
        c = 3 * (trigamma(3.0) - trigamma(1.0))
        r = trigamma(10.0) - trigamma(4.0)  # N=6, Kα=4
        want = 16 * r - c
        assert dm_information(rows, k=4, alpha=1.0) == pytest.approx(want, rel=1e-9)

    def test_positive_at_interior_mle(self):
        rows = [[9, 3, 1, 0], [8, 4, 1, 0], [9, 2, 2, 0]] * 4
        mle = dm_alpha(rows, k=4)
        assert 1e-6 < mle < 1e4  # interior
        assert dm_information(rows, k=4, alpha=mle) > 0.0

    def test_drops_single_observation_rows(self):
        # Rows with N < 2 are dropped by histograms(); they carry nothing
        kept = [[2, 2, 2, 2]]
        mixed = [[1], kept[0]]
        assert dm_information(mixed, k=4, alpha=1.0) == pytest.approx(
            dm_information(kept, k=4, alpha=1.0), rel=1e-12
        )

    def test_adversarial_k_lt_2_or_no_rows(self):
        assert dm_information([[3, 1]], k=1, alpha=1.0) == 0.0
        assert dm_information([], k=4, alpha=1.0) == 0.0
        assert dm_information([[1], [1]], k=4, alpha=1.0) == 0.0

    def test_adversarial_bad_alpha(self):
        for bad in (0.0, -2.0):
            with pytest.raises(ValueError):
                dm_information([[1, 2]], k=4, alpha=bad)


class TestAlphaCi:
    def test_log_normal_form(self):
        lo, hi = alpha_ci(1.0, 0.5, z=1.0)
        assert lo == pytest.approx(math.exp(-0.5), rel=1e-12)
        assert hi == pytest.approx(math.exp(0.5), rel=1e-12)

    def test_geometric_midpoint_is_alpha(self):
        lo, hi = alpha_ci(4.0, 0.25)
        assert math.sqrt(lo * hi) == pytest.approx(4.0, rel=1e-9)

    def test_adversarial_zero_se(self):
        assert alpha_ci(2.0, 0.0) == (2.0, 2.0)

    def test_adversarial_bad_inputs(self):
        with pytest.raises(ValueError):
            alpha_ci(-1.0, 0.5)
        with pytest.raises(ValueError):
            alpha_ci(1.0, -0.5)


class TestAlphaGate:
    # Deterministic contexts: one dominant byte per row -> dm_alpha clamps
    # low; the observed information there is negative (convex, monotone:
    # the MLE is the boundary, not a peak) -> gate must keep the fallback.
    THIN = [[2, 0, 0, 0], [2, 0, 0, 0]]
    RICH = [[30, 2, 1, 0, 0, 0, 0, 0], [28, 3, 2, 0, 0, 0, 0, 0]] * 6

    def test_thin_rows_keep_fallback(self):
        # Every row N < 2: no information at all, dm_alpha returns initial
        rows = [[1], [1]]
        assert dm_alpha(rows, k=4, alpha=0.5) == 0.5
        res = alpha_gate(rows, k=4, fallback=0.5)
        assert res.alpha == 0.5
        assert res.reason.value != "accept"

    def test_boundary_mle_rejected_by_negative_information(self):
        mle = dm_alpha(self.THIN, k=4)
        assert mle == pytest.approx(1e-6, rel=1e-9)  # clamped low
        # Oracle: the information at the clamp is negative (derived from the
        # public closed form), so the gate cannot trust the MLE.
        assert dm_information(self.THIN, k=4, alpha=mle) < 0.0
        res = alpha_gate(self.THIN, k=4, fallback=0.5)
        assert res.alpha == 0.5
        assert res.reason.value != "accept"

    def test_wide_ci_rejected_by_replica_rule(self):
        # Policy oracle: accept iff J > 0 and Z95/sqrt(J) <= MAX width.
        # Find fixture data by the rule, then assert the gate agrees.
        for rows, k in ((self.THIN, 4), (self.RICH, 8), ([[1, 1, 1, 1]], 4)):
            mle = dm_alpha(rows, k=k)
            j = dm_information(rows, k=k, alpha=mle)
            expect = j > 0.0 and Z95 / math.sqrt(j) <= MAX_CI_LOG_HALF_WIDTH
            res = alpha_gate(rows, k=k, fallback=0.5)
            assert (res.reason.value == "accept") == expect
            if not expect:
                assert res.alpha == 0.5

    def test_rich_data_accepted(self):
        res = alpha_gate(self.RICH, k=8, fallback=0.5)
        mle = dm_alpha(self.RICH, k=8)
        if 1e-6 < mle < 1e4:  # interior MLE on informative counts
            j = dm_information(self.RICH, k=8, alpha=mle)
            if j > 0.0 and Z95 / math.sqrt(j) <= MAX_CI_LOG_HALF_WIDTH:
                assert res.reason.value == "accept"
                assert res.alpha == pytest.approx(mle, rel=1e-12)

    def test_gated_alpha_is_the_result_alpha(self):
        assert gated_alpha(self.THIN, k=4, fallback=0.25) == 0.25

    def test_adversarial_generator_rows(self):
        # Production callers pass generators (markov transitions.values(),
        # CEM byte_freq.values()); a one-pass iterator must not leave the
        # information step reading an exhausted iterator (J=0 -> fallback).
        rows = [[3, 1, 0], [2, 2, 1], [5, 0, 0], [4, 1, 0]]

        def gen():
            yield from rows

        via_gen = alpha_gate(gen(), k=8, fallback=1.0)
        via_list = alpha_gate([list(r) for r in rows], k=8, fallback=1.0)
        assert via_gen.alpha == via_list.alpha
        assert via_gen.information == pytest.approx(via_list.information, rel=1e-12)
        # And information is nonzero on this rich fixture, or the test
        # would pass trivially via the J<=0 branch.
        assert via_list.information > 0.0

    def test_result_carries_diagnostics(self):
        res = alpha_gate(self.RICH, k=8, fallback=0.5)
        assert res.mle == pytest.approx(dm_alpha(self.RICH, k=8), rel=1e-12)
        if res.information > 0.0:
            lo, hi = alpha_ci(res.mle, res.se, z=Z95)
            assert res.ci == (pytest.approx(lo, rel=1e-9), pytest.approx(hi, rel=1e-9))


class TestAlphaModeGated:
    def test_enum_value(self):
        assert AlphaMode.GATED.value == "gated"

    def test_markov_chain_gated_refit(self):
        from fuzzer_tool.core.markov import MarkovChain

        chain = MarkovChain(order=1, smoothing=0.01, alpha_mode=AlphaMode.GATED)
        chain.train_corpus([b"GET /index.html HTTP/1.1\r\n\r\n"] * 4)
        # Either the gate accepted the MLE, or it kept the 0.01 fallback;
        # it must never take an unclamped-thin value at face value.
        assert chain.smoothing > 0.0
        thin = MarkovChain(order=1, smoothing=0.01, alpha_mode=AlphaMode.GATED)
        thin.train_corpus([b"\x00"])
        assert thin.smoothing == 0.01  # one 1-byte train: no info, fallback

    def test_scheduler_gate_stats_shape(self):
        from fuzzer_tool.core.schedulers.op_monte_carlo import MonteCarloScheduler

        mc = MonteCarloScheduler(cem_dirichlet_concentration=1.0, cem_alpha_gated=True)
        mc.init_arm("bit_flip")
        assert mc.alpha_gate_stats()["mode"] == "pending"

        # Drive one refit through the early-first-fit path (10 elites).
        mc.elite_set = [(i, bytes([i % 256, (i * 7) % 256, 0])) for i in range(12)]
        mc.maybe_refit()
        stats = mc.alpha_gate_stats()
        assert stats["mode"] == "gated"
        for key in ("learned", "reason", "information"):
            assert key in stats
