"""Tests for MonteCarloScheduler, MOptScheduler, JS divergence, and adaptive refit."""

import math
import random

import pytest

from fuzzer_tool.core.schedulers import MonteCarloScheduler, MOptScheduler


class _CountingPool:
    """Delegates everything to a real pool, counting betavariate calls.

    A proxy rather than a patch: `RandPool.betavariate` lives on the class,
    so the instance attribute is read-only and `monkeypatch.setattr` on it
    raises. Patching the class instead would count draws from every pool in
    the process, and these assertions are about *this* scheduler's draws.
    """

    def __init__(self, pool):
        self._pool = pool
        self.n = 0

    def betavariate(self, a, b):
        self.n += 1
        return self._pool.betavariate(a, b)

    def __getattr__(self, name):
        return getattr(self._pool, name)


def _count_betavariate(mc):
    """Count Thompson draws on the scheduler's own pool.

    These three tests used to `monkeypatch.setattr(random, "betavariate", ...)`.
    The scheduler drew from the module-level `random` when they were written
    and draws from `self._rng` since 8312b15, so the counter stayed at zero:
    every assertion below read 0, and the caching behaviour they exist to pin
    had not been checked since.
    """
    pool = _CountingPool(mc._rng)
    mc._rng = pool
    return pool


class TestMonteCarloScheduler:
    def test_init_defaults(self):
        mc = MonteCarloScheduler()
        assert mc.elite_frac == 0.1
        assert mc.base_refit_interval == 1000
        assert mc.refit_interval == 1000
        assert not mc.cem_fitted
        assert mc.last_js_divergence == 0.0

    def test_init_arm(self):
        mc = MonteCarloScheduler()
        mc.init_arm("bit_flip")
        assert "bit_flip" in mc.arm_alpha
        assert mc.arm_alpha["bit_flip"] == 1.0
        assert mc.arm_beta["bit_flip"] == 1.0

    def test_init_arm_idempotent(self):
        mc = MonteCarloScheduler()
        mc.init_arm("bit_flip")
        mc.init_arm("bit_flip")
        assert mc.arm_alpha["bit_flip"] == 1.0

    def test_init_arm_informative_prior(self):
        mc = MonteCarloScheduler()
        mc.init_arm("png_chunk_mutate", prior_alpha=2.0, prior_beta=1.0)
        assert mc.arm_alpha["png_chunk_mutate"] == 2.0
        assert mc.arm_beta["png_chunk_mutate"] == 1.0

    def test_init_arm_prior_not_overwritten_on_reregister(self):
        mc = MonteCarloScheduler()
        mc.init_arm("bit_flip", prior_alpha=5.0, prior_beta=1.0)
        mc.init_arm("bit_flip")  # default prior, arm already registered
        assert mc.arm_alpha["bit_flip"] == 5.0

    def test_init_arm_prior_clamped_positive(self):
        mc = MonteCarloScheduler()
        mc.init_arm("op", prior_alpha=0.0, prior_beta=-1.0)
        assert mc.arm_alpha["op"] > 0
        assert mc.arm_beta["op"] > 0

    def test_select_op(self):
        mc = MonteCarloScheduler()
        mc.init_arm("bit_flip")
        mc.init_arm("byte_flip")
        op = mc.select_op(["bit_flip", "byte_flip"])
        assert op in ("bit_flip", "byte_flip")

    def test_regression_thompson_draws_cached_until_posterior_changes(self):
        """Thompson draws must be cached per arm while the posterior is unchanged.

        Regression: select_op drew a fresh betavariate for every arm on every
        call (~83 draws/select), which dominated the hot path. Draws depend
        only on the effective (alpha, beta); only record()/decay change them.
        """
        mc = MonteCarloScheduler(arm_decay=1.0)  # no decay noise in this test
        mc.init_arm("A")
        mc.init_arm("B")
        mc.init_arm("C")

        draws = _count_betavariate(mc)

        mc.select_op(["A", "B", "C"])
        first = draws.n
        assert first == 3  # one draw per arm on first select

        # Posterior unchanged -> draws reused, no new sampling
        mc.select_op(["A", "B", "C"])
        assert draws.n == first

        # Recording A changes its posterior -> only A is redrawn
        mc.record("A", success=True)
        mc.select_op(["A", "B", "C"])
        assert draws.n == first + 1

        # B and C still cached; A redrawn once again after another record
        mc.record("A", success=False)
        mc.select_op(["A", "B", "C"])
        assert draws.n == first + 2

    def test_regression_thompson_draws_invalidated_by_decay(self):
        """Periodic decay changes all arms' posteriors -> all draws redrawn."""
        mc = MonteCarloScheduler(arm_decay=0.5, decay_interval=1)
        mc.init_arm("A")
        mc.init_arm("B")
        # Evidence off the prior: decay pulls toward the prior, so an arm
        # sitting exactly at it has an unchanged posterior to decay.
        mc.record("B", success=False)

        draws = _count_betavariate(mc)

        mc.select_op(["A", "B"])
        first = draws.n
        assert first == 2

        # Decay fires on every record with decay_interval=1 -> both redrawn
        mc.record("A", success=True)
        mc.select_op(["A", "B"])
        assert draws.n == first + 2

    def test_regression_thompson_draws_refreshed_after_interval(self):
        """Draws must be force-refreshed after _draw_refresh_interval selects.

        Regression: caching draws purely on the posterior key froze a stale
        lucky draw for arms whose posterior never moved, letting one operator
        dominate selection and starving the others. The refresh interval
        bounds how long any draw can stay frozen.
        """
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc._draw_refresh_interval = 4
        mc.init_arm("A")
        mc.init_arm("B")

        draws = _count_betavariate(mc)

        mc.select_op(["A", "B"])  # select 1: 2 fresh draws
        mc.select_op(["A", "B"])  # select 2: cached
        mc.select_op(["A", "B"])  # select 3: cached
        assert draws.n == 2

        mc.select_op(["A", "B"])  # select 4: refresh fires -> 2 redraws
        assert draws.n == 4

        mc.select_op(["A", "B"])  # select 5: cached again
        assert draws.n == 4

    def test_regression_thompson_cache_correctness_preserved(self):
        """Cached draws must still follow the posterior: after a record, the
        cached value for that arm must reflect its new (alpha, beta)."""
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("A")
        mc.init_arm("B")
        mc.select_op(["A", "B"])
        a, b, draw = mc._thompson_draw_cache["A"]
        assert (a, b) == (mc.arm_alpha["A"], mc.arm_beta["A"])
        assert 0.0 < draw < 1.0

        mc.record("A", success=True)
        mc.select_op(["A", "B"])
        a2, b2, draw2 = mc._thompson_draw_cache["A"]
        assert (a2, b2) == (mc.arm_alpha["A"], mc.arm_beta["A"])
        assert (a2, b2) != (a, b)  # posterior moved

    def test_select_op_pairwise_still_works_with_cache(self):
        """Pairwise blending must not break when draws are cached."""
        mc = MonteCarloScheduler(pairwise_blend=0.5, arm_decay=1.0)
        mc.init_arm("a")
        mc.init_arm("b")
        for _ in range(5):
            mc._prev_op = "a"
            mc.record("b", success=True)
        for _ in range(10):
            op = mc.select_op(["a", "b"], prev_op="a")
            assert op in ("a", "b")

    def test_record_success(self):
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("bit_flip")
        mc.record("bit_flip", success=True)
        assert mc.arm_alpha["bit_flip"] == 2.0
        assert mc.arm_beta["bit_flip"] == 1.0

    def test_record_failure(self):
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("bit_flip")
        mc.record("bit_flip", success=False)
        assert mc.arm_alpha["bit_flip"] == 1.0
        assert mc.arm_beta["bit_flip"] == 2.0

    def test_arm_decay_reduces_old_evidence(self):
        mc = MonteCarloScheduler(arm_decay=0.5)
        mc.init_arm("A")
        for _ in range(10):
            mc.record("A", success=True)
        alpha_before = mc.arm_alpha["A"]
        mc.record("A", success=False)
        # Alpha should be < alpha_before * decay + 1 because decay applies first
        assert mc.arm_alpha["A"] < alpha_before + 1.0

    def test_arm_decay_no_effect_when_one(self):
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("A")
        for _ in range(10):
            mc.record("A", success=True)
        assert mc.arm_alpha["A"] == 11.0

    def test_decay_interval_uses_record_counter_not_deque_length(self):
        """Decay must fire every decay_interval records even after the success
        history deque fills (maxlen=2000) — a capped-deque length check would
        decay on every call once 2000 % interval == 0."""
        mc = MonteCarloScheduler(arm_decay=0.5, decay_interval=100)
        mc.init_arm("A")
        n = 2050
        for _ in range(n):
            mc.record("A", success=False)
        # Independent derivation: each failure adds 1 to beta; every 100th
        # record decays all arms halfway to the Beta(1, 1) prior BEFORE the
        # update is applied.
        beta = 1.0
        for k in range(1, n + 1):
            if k % 100 == 0:
                beta = 1.0 + (beta - 1.0) * 0.5
            beta += 1.0
        assert abs(mc.arm_beta["A"] - beta) < 1e-9

    def test_operator_dispersion_tracking(self):
        """Per-operator DispersionIndex tracks binary success correctly."""
        mc = MonteCarloScheduler(arm_decay=0.9, decay_interval=9999)
        mc.init_arm("op_a")
        rng = random.Random(42)
        for _ in range(200):
            mc.record("op_a", success=rng.random() < 0.5)
        assert "op_a" in mc._op_dispersion
        d_val = mc._op_dispersion["op_a"].value
        # Bernoulli(0.5) → D = 1-p = 0.5
        assert d_val is not None and 0.3 <= d_val <= 0.7, f"expected ≈0.5, got {d_val}"

    def test_operator_dispersion_rare_success(self):
        """Very rare success → D close to 1 (for binary, D = 1-p)."""
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("rare")
        for _ in range(200):
            mc.record("rare", success=False)
        # Only 1 success
        mc.record("rare", success=True)
        d_val = mc._op_dispersion["rare"].value
        # D = 1-p where p ≈ 1/201 ≈ 0.005 → D ≈ 0.995
        assert d_val is not None and d_val > 0.9, f"expected near 1.0, got {d_val}"

    def test_add_elite(self):
        mc = MonteCarloScheduler()
        mc.add_elite(b"data1", score=1)
        mc.add_elite(b"data2", score=2)
        assert len(mc.elite_set) == 2

    def test_add_elite_capping(self):
        mc = MonteCarloScheduler()
        for i in range(mc.ELITE_MAX + 10):
            mc.add_elite(bytes([i % 256]), score=i)
        assert len(mc.elite_set) == mc.ELITE_MAX

    def test_add_elite_metropolis_rejects_worse_at_low_temp(self):
        mc = MonteCarloScheduler()
        for i in range(mc.ELITE_MAX):
            mc.add_elite(bytes([i % 256]), score=100)
        # All elite scores are 100. Try to add score=1 at T=0.001 (greedy).
        # delta_e=99, exp(-99/0.001) ≈ 0 — should never accept.
        accepted = 0
        for _ in range(100):
            before = list(mc.elite_set)
            mc.add_elite(b"worst", score=1, temperature=0.001)
            if mc.elite_set != before:
                accepted += 1
            mc.elite_set = before
        assert accepted == 0

    def test_add_elite_metropolis_accepts_worse_at_high_temp(self):
        mc = MonteCarloScheduler()
        for i in range(mc.ELITE_MAX):
            mc.add_elite(bytes([i % 256]), score=100)
        # Try to add score=99 at T=100 (very hot). delta_e=1, exp(-1/100)≈0.99
        # Should almost always accept.
        accepted = 0
        for _ in range(100):
            before = list(mc.elite_set)
            mc.add_elite(b"slightly_worse", score=99, temperature=100.0)
            if mc.elite_set != before:
                accepted += 1
            mc.elite_set = before
        assert accepted > 90

    def test_add_elite_metropolis_accepts_better_always(self):
        mc = MonteCarloScheduler()
        for i in range(mc.ELITE_MAX):
            mc.add_elite(bytes([i % 256]), score=50)
        # Better score should always be accepted regardless of temperature
        accepted = 0
        for _ in range(100):
            before = list(mc.elite_set)
            mc.add_elite(b"better", score=100, temperature=0.001)
            if mc.elite_set != before:
                accepted += 1
            mc.elite_set = before
        assert accepted == 100

    def test_maybe_refit_needs_data(self):
        mc = MonteCarloScheduler(refit_interval=1)
        mc.execs_since_refit = 1
        mc.maybe_refit()
        assert not mc.cem_fitted

    def test_maybe_refit_with_enough_elite(self):
        mc = MonteCarloScheduler()
        for i in range(15):
            mc.add_elite(bytes(range(256)), score=i)
        mc.maybe_refit()
        assert mc.cem_fitted

    def test_regression_prev_byte_freq_reference_swap(self):
        """_prev_byte_freq must snapshot the old byte_freq without being
        affected by the rebuild — the deep-copy was replaced by a reference
        swap because byte_freq is reassigned (not mutated) during refit."""
        mc = MonteCarloScheduler(refit_interval=1)
        for i in range(15):
            mc.add_elite(bytes([65, 66, 67]), score=i)
        mc.maybe_refit()
        # First refit: _prev_byte_freq snapshots the initial empty dict
        assert mc._prev_byte_freq == {}
        # elite_frac=0.1 keeps only the top-1 elite (score 14)
        rebuilt = {0: {65: 1}, 1: {66: 1}, 2: {67: 1}}
        assert mc.byte_freq == rebuilt
        # Second refit: _prev_byte_freq must hold the first rebuilt dict
        mc.maybe_refit()
        assert mc._prev_byte_freq == rebuilt
        # byte_freq was rebuilt again — must be a different dict object
        assert mc._prev_byte_freq is not mc.byte_freq
        # JS divergence is computable and finite
        assert 0.0 <= mc.last_js_divergence <= 1.0

    def test_cem_byte(self):
        mc = MonteCarloScheduler()
        mc.byte_freq = {0: {65: 1000, 66: 500}}
        b = mc.cem_byte(0)
        assert 0 <= b <= 255

    def test_cem_byte_favors_high_freq(self):
        mc = MonteCarloScheduler()
        # Run many times, 65 should be sampled more than 66
        counts = {65: 0, 66: 0}
        for _ in range(1000):
            mc.byte_freq = {0: {65: 100, 66: 10}}
            b = mc.cem_byte(0)
            if b in counts:
                counts[b] += 1
        assert counts[65] > counts[66]

    def test_cem_byte_empty(self):
        mc = MonteCarloScheduler()
        b = mc.cem_byte(0)
        assert 0 <= b <= 255

    def test_cem_sample(self):
        mc = MonteCarloScheduler()
        mc.byte_freq = {i: {65: 10} for i in range(10)}
        sample = mc.cem_sample(10)
        assert len(sample) == 10

    def test_bandit_stats(self):
        mc = MonteCarloScheduler(arm_decay=1.0)
        mc.init_arm("bit_flip")
        mc.record("bit_flip", success=True)
        mc.record("bit_flip", success=False)
        stats = mc.bandit_stats()
        assert stats["bit_flip"] == (1.0, 1.0)

    def test_brier_score_empty(self):
        mc = MonteCarloScheduler()
        assert mc.brier_score() == 0.0

    def test_brier_score_perfect_calibration(self):
        mc = MonteCarloScheduler()
        mc.init_arm("test")
        # Record many successes — prediction should converge to high prob
        for _ in range(50):
            mc.record_brier("test", success=True)
        bs = mc.brier_score()
        # With perfect successes, Brier should be low
        assert bs < 0.5

    def test_brier_score_worst(self):
        mc = MonteCarloScheduler()
        mc.init_arm("test")
        # Alternate success/failure — prediction oscillates
        for i in range(100):
            mc.record_brier("test", success=(i % 2 == 0))
        bs = mc.brier_score()
        assert 0.0 < bs <= 0.5

    def test_record_brier(self):
        mc = MonteCarloScheduler()
        mc.init_arm("bit_flip")
        mc.record_brier("bit_flip", success=True)
        assert len(mc._brier_predictions) == 1
        pred, outcome = mc._brier_predictions[0]
        assert outcome == 1.0
        assert 0.0 <= pred <= 1.0

    def test_calibration_report_empty(self):
        mc = MonteCarloScheduler()
        assert mc.calibration_report() == {}

    def test_calibration_report_with_data(self):
        mc = MonteCarloScheduler()
        mc.init_arm("test")
        for _ in range(20):
            mc.record_brier("test", success=True)
        report = mc.calibration_report()
        # Should have at least one bin
        assert len(report) > 0

    def test_brier_predictions_capped(self):
        mc = MonteCarloScheduler()
        mc.init_arm("test")
        for _ in range(600):
            mc.record_brier("test", success=True)
        assert len(mc._brier_predictions) <= 500


class TestPairwiseTransitions:
    def test_transition_counts_on_success(self):
        mc = MonteCarloScheduler(pairwise_blend=0.5)
        mc.init_arm("a")
        mc.init_arm("b")
        mc._prev_op = "a"
        mc.record("b", success=True)
        assert mc.transition_counts["a"]["b"] == 1
        assert mc.transition_total["a"] == 1

    def test_no_transition_on_failure(self):
        mc = MonteCarloScheduler(pairwise_blend=0.5)
        mc.init_arm("a")
        mc.init_arm("b")
        mc._prev_op = "a"
        mc.record("b", success=False)
        assert "a" not in mc.transition_counts

    def test_no_transition_when_same_op(self):
        mc = MonteCarloScheduler(pairwise_blend=0.5)
        mc.init_arm("a")
        mc._prev_op = "a"
        mc.record("a", success=True)
        assert "a" not in mc.transition_counts

    def test_select_op_uses_transitions(self):
        mc = MonteCarloScheduler(pairwise_blend=1.0)
        mc.init_arm("a")
        mc.init_arm("b")
        mc.init_arm("c")
        # Build transition: a -> b is highly successful
        for _ in range(50):
            mc._prev_op = "a"
            mc.record("b", success=True)
        # With blend=1.0 and prev_op="a", should almost always pick "b"
        picks = [mc.select_op(["a", "b", "c"], prev_op="a") for _ in range(100)]
        assert picks.count("b") > 90

    def test_select_op_no_prev_op_falls_back(self):
        mc = MonteCarloScheduler(pairwise_blend=1.0)
        mc.init_arm("a")
        mc.init_arm("b")
        # No transitions, no prev_op — should not crash
        op = mc.select_op(["a", "b"])
        assert op in ("a", "b")

    def test_transition_stats(self):
        mc = MonteCarloScheduler(pairwise_blend=0.5)
        mc.init_arm("a")
        mc.init_arm("b")
        mc._prev_op = "a"
        mc.record("b", success=True)
        stats = mc.transition_stats()
        assert "a" in stats
        assert stats["a"]["b"] == 1

    def test_save_load_transitions(self, tmp_path):
        mc = MonteCarloScheduler(pairwise_blend=0.5)
        mc.init_arm("a")
        mc.init_arm("b")
        mc._prev_op = "a"
        mc.record("b", success=True)

        path = str(tmp_path / "trans.json")
        mc.save_transitions(path)

        mc2 = MonteCarloScheduler(pairwise_blend=0.5)
        mc2.init_arm("a")
        mc2.init_arm("b")
        assert mc2.load_transitions(path)
        assert mc2.transition_counts["a"]["b"] == 1
        assert mc2.transition_total["a"] == 1

    def test_pairwise_blend_zero_ignores_transitions(self):
        mc = MonteCarloScheduler(pairwise_blend=0.0)
        mc.init_arm("a")
        mc.init_arm("b")
        mc._prev_op = "a"
        mc.record("b", success=True)
        # With blend=0, transitions should not affect selection
        stats = mc.transition_stats()
        assert "a" in stats  # still recorded


class TestMOptScheduler:
    def test_init_particles(self):
        mopt = MOptScheduler(n_particles=3)
        assert mopt.n_particles == 3
        assert len(mopt.particles) == 0

    def test_init_arm_creates_particles(self):
        mopt = MOptScheduler(n_particles=3)
        mopt.init_arm("bit_flip")
        mopt.init_arm("byte_flip")
        assert len(mopt.particles) == 3
        assert len(mopt.operators) == 2
        # Each particle should have uniform distribution over 2 ops
        for p in mopt.particles:
            assert len(p.pos) == 2
            assert abs(sum(p.pos) - 1.0) < 1e-6

    def test_init_arm_idempotent(self):
        mopt = MOptScheduler(n_particles=3)
        mopt.init_arm("bit_flip")
        mopt.init_arm("bit_flip")
        assert len(mopt.operators) == 1
        assert len(mopt.particles) == 3

    def test_select_op_returns_valid(self):
        mopt = MOptScheduler(n_particles=3)
        mopt.init_arm("bit_flip")
        mopt.init_arm("byte_flip")
        ops = ["bit_flip", "byte_flip"]
        for _ in range(20):
            op, pid = mopt.select_op(ops)
            assert op in ops
            assert 0 <= pid < mopt.n_particles

    def test_record_tracks_discoveries(self):
        mopt = MOptScheduler(n_particles=3, window_size=10)
        mopt.init_arm("a")
        mopt.record("a", success=True)
        mopt.record("a", success=False)
        assert mopt._total_execs == 2
        assert mopt._total_discoveries == 1

    def test_pso_triggers_at_window(self):
        mopt = MOptScheduler(n_particles=3, window_size=10)
        mopt.init_arm("a")
        mopt.init_arm("b")
        # Record 10 executions — should trigger PSO update
        for i in range(10):
            mopt.record("a", success=(i % 3 == 0))
        # After PSO update, window should be cleared
        for p in mopt.particles:
            assert p.execs_in_window == 0
            assert len(p.discoveries) == 0

    def test_velocity_update_bounded(self):
        mopt = MOptScheduler(n_particles=3, window_size=5, max_vel=0.2)
        mopt.init_arm("a")
        mopt.init_arm("b")
        mopt.init_arm("c")
        # Feed data to trigger PSO
        for i in range(5):
            mopt.record("a", success=(i % 2 == 0))
        # Check velocities are clamped
        for p in mopt.particles:
            for v in p.vel:
                assert abs(v) <= mopt.max_vel + 1e-9

    def test_simplex_projection(self):
        mopt = MOptScheduler(n_particles=3, window_size=5)
        mopt.init_arm("a")
        mopt.init_arm("b")
        # Push positions to extreme values
        for p in mopt.particles:
            p.pos = [0.9, 0.1]
        # After PSO update, should be normalized
        for _ in range(5):
            mopt.record("a", success=True)
        for p in mopt.particles:
            assert abs(sum(p.pos) - 1.0) < 1e-6
            assert all(v >= 0.01 for v in p.pos)  # floor enforced

    def test_convergence_toward_best_operator(self):
        mopt = MOptScheduler(n_particles=5, window_size=20)
        for op in ["good", "bad1", "bad2"]:
            mopt.init_arm(op)
        ops = ["good", "bad1", "bad2"]
        # "good" succeeds 50% of the time, others 5%
        for _ in range(200):
            op, pid = mopt.select_op(ops)
            if op == "good":
                success = __import__("random").random() < 0.50
            else:
                success = __import__("random").random() < 0.05
            mopt.record(op, success, particle_id=pid)
        # After convergence, most particles should favor "good"
        stats = mopt.particle_stats()
        good_count = sum(1 for s in stats if s["top_op"] == "good")
        assert good_count >= 3, f"Expected >= 3 particles favoring 'good', got {good_count}"

    def test_particle_stats(self):
        mopt = MOptScheduler(n_particles=2, window_size=5)
        mopt.init_arm("a")
        mopt.init_arm("b")
        for i in range(5):
            mopt.record("a", success=(i % 2 == 0))
        stats = mopt.particle_stats()
        assert len(stats) == 2
        for s in stats:
            assert "name" in s
            assert "fitness" in s
            assert "top_op" in s
            assert "top_prob" in s

    def test_bandit_stats_compatibility(self):
        mopt = MOptScheduler(n_particles=2)
        mopt.init_arm("a")
        mopt.record("a", success=True)
        mopt.record("a", success=False)
        stats = mopt.bandit_stats()
        assert "_mopt_global" in stats
        assert stats["_mopt_global"] == (1, 1)

    def test_dynamic_operator_addition(self):
        mopt = MOptScheduler(n_particles=3, window_size=5)
        mopt.init_arm("a")
        mopt.init_arm("b")
        assert len(mopt.particles[0].pos) == 2
        # Add a third operator
        mopt.init_arm("c")
        assert len(mopt.operators) == 3
        # Particles should be extended
        for p in mopt.particles:
            assert len(p.pos) == 3
            assert abs(sum(p.pos) - 1.0) < 1e-6

    def test_empty_ops_fallback(self):
        mopt = MOptScheduler(n_particles=3)
        op, pid = mopt.select_op(["only_one"])
        assert op == "only_one"
        assert pid == 0

    def test_multiple_windows_convergence(self):
        """Run enough iterations for multiple PSO updates and verify convergence."""
        mopt = MOptScheduler(n_particles=5, window_size=10)
        for op in ["fast", "slow"]:
            mopt.init_arm(op)
        ops = ["fast", "slow"]
        # fast has 80% success, slow has 10%
        for _ in range(100):
            op, pid = mopt.select_op(ops)
            success = (op == "fast" and __import__("random").random() < 0.80) or (
                op == "slow" and __import__("random").random() < 0.10
            )
            mopt.record(op, success, particle_id=pid)
        # After 10 PSO updates, fast should dominate
        stats = mopt.particle_stats()
        fast_probs = [s["top_prob"] for s in stats if s["top_op"] == "fast"]
        # At least one particle should have fast with >30% probability
        assert any(p > 0.30 for p in fast_probs), (
            f"No particle strongly favors 'fast': {[s['top_prob'] for s in stats]}"
        )

    def test_particle_attribution_isolates_fitness(self):
        """Verify that record() with particle_id only updates the target particle.

        This is the core fix: without it, all particles converge on identical
        fitness because every particle's window gets the same discoveries.
        """
        mopt = MOptScheduler(n_particles=3, window_size=100)
        mopt.init_arm("a")
        mopt.init_arm("b")

        # Manually assign: particle 0 always picks "a", particle 1 always "b"
        # Record successes only for particle 0
        for _ in range(5):
            mopt.record("a", success=True, particle_id=0)
            mopt.record("b", success=False, particle_id=1)
            mopt.record("a", success=True, particle_id=0)

        # Particle 0 should have discoveries, particle 1 should not
        p0 = mopt.particles[0]
        p1 = mopt.particles[1]
        p2 = mopt.particles[2]
        assert sum(p0.discoveries) == 10, f"p0 expected 10 discoveries, got {sum(p0.discoveries)}"
        assert sum(p1.discoveries) == 0, f"p1 expected 0 discoveries, got {sum(p1.discoveries)}"
        assert sum(p2.discoveries) == 0, f"p2 expected 0 discoveries, got {sum(p2.discoveries)}"
        assert p0.execs_in_window == 10
        assert p1.execs_in_window == 5
        assert p2.execs_in_window == 0

        # Fitness should differ
        mopt._update_fitness(p0)
        mopt._update_fitness(p1)
        assert p0.fitness > p1.fitness, f"p0 fitness ({p0.fitness}) should exceed p1 ({p1.fitness})"


class TestAdaptiveRefit:
    def test_freq_to_dist(self):
        mc = MonteCarloScheduler()
        dist = mc._freq_to_dist({0: 3, 1: 7})
        assert abs(dist[0] - 0.3) < 1e-10
        assert abs(dist[1] - 0.7) < 1e-10

    def test_freq_to_dist_empty(self):
        mc = MonteCarloScheduler()
        assert mc._freq_to_dist({}) == {}

    def test_compute_js_no_previous(self):
        mc = MonteCarloScheduler()
        mc.byte_freq = {0: {0: 10}}
        assert mc._compute_js() == 0.0

    def test_compute_js_identical(self):
        mc = MonteCarloScheduler()
        mc.byte_freq = {0: {0: 5, 1: 5}}
        mc._prev_byte_freq = {0: {0: 5, 1: 5}}
        assert mc._compute_js() == 0.0

    def test_compute_js_different(self):
        mc = MonteCarloScheduler()
        mc.byte_freq = {0: {0: 10, 1: 0}}
        mc._prev_byte_freq = {0: {0: 0, 1: 10}}
        js = mc._compute_js()
        assert js > 0.0

    def test_js_two_identical(self):
        assert MonteCarloScheduler._js_two({0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}) == 0.0

    def test_js_two_different(self):
        js = MonteCarloScheduler._js_two({0: 1.0}, {1: 1.0})
        assert js > 0.0

    @staticmethod
    def _seed_distributions(mc, n_positions=8, n_samples=40, shifted=False):
        """Give the scheduler two real byte histograms to reason about.

        _adapt_interval now measures the JS against a permutation null estimated
        from these, so it needs the counts themselves. The old tests drove the
        threshold by setting arm_alpha/arm_beta -- the bandit's pull counts --
        which is the defect this class of test is meant to catch: that sample
        size has nothing to do with the elite distributions being compared.
        """
        prev, curr = {}, {}
        for pos in range(n_positions):
            prev[pos] = {v: n_samples // 4 for v in range(pos, pos + 4)}
            base = pos + 128 if shifted else pos
            curr[pos] = {v: n_samples // 4 for v in range(base, base + 4)}
        mc._prev_byte_freq = prev
        mc.byte_freq = curr

    def test_adapt_interval_stable(self):
        mc = MonteCarloScheduler(refit_interval=100)
        self._seed_distributions(mc)
        mc.last_js_divergence = 0.0001  # far below anything sampling noise gives
        mc._adapt_interval()
        assert mc.refit_interval == 200  # doubled
        assert mc.last_js_null_p95 > 0.0

    def test_adapt_interval_shifting(self):
        mc = MonteCarloScheduler(refit_interval=100)
        self._seed_distributions(mc)
        mc.last_js_divergence = math.log(2)  # the ceiling: nothing shared
        mc._adapt_interval()
        assert mc.refit_interval == 50  # halved

    def test_adapt_interval_reference_is_not_a_ks_value(self):
        """Regression: the threshold came from a KS critical value computed off
        the bandit's pull counts. Changing those must not move the decision."""
        results = []
        for pulls in (2.0, 200.0, 20000.0):
            mc = MonteCarloScheduler(refit_interval=100)
            self._seed_distributions(mc)
            mc.arm_alpha["test"] = pulls
            mc.arm_beta["test"] = pulls
            mc.last_js_divergence = 0.0001
            mc._adapt_interval()
            results.append(mc.refit_interval)
        assert len(set(results)) == 1, f"pull counts still steer the decision: {results}"

    def test_adapt_interval_no_reference_holds(self):
        """With no distributions to compare there is no reference, so the
        interval must not move rather than move on a fabricated threshold."""
        mc = MonteCarloScheduler(refit_interval=100)
        mc.last_js_divergence = 0.15
        mc._adapt_interval()
        assert mc.refit_interval == 100

    def test_adapt_interval_cap_max(self):
        mc = MonteCarloScheduler(refit_interval=100)
        self._seed_distributions(mc)
        mc.refit_interval = 350
        mc.last_js_divergence = 0.0001
        mc._adapt_interval()
        assert mc.refit_interval == 400  # capped at 4x base

    def test_adapt_interval_floor_min(self):
        mc = MonteCarloScheduler(refit_interval=100)
        self._seed_distributions(mc)
        mc.refit_interval = 30
        mc.last_js_divergence = math.log(2)
        mc._adapt_interval()
        assert mc.refit_interval == 25  # floor at 0.25x base


class TestShapleyAttribution:
    def test_init(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution(n_samples=50, window_size=100)
        assert sa.n_samples == 50
        assert sa.window_size == 100
        assert len(sa._outcomes) == 0

    def test_record(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"bit_flip", "byte_flip"}, 5, {1, 2, 3, 4, 5})
        assert len(sa._outcomes) == 1
        assert "bit_flip" in sa._operator_edges
        assert "byte_flip" in sa._operator_edges
        assert len(sa._all_edges) == 5

    def test_record_no_edges(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"bit_flip"}, 0)
        assert len(sa._outcomes) == 1
        assert "bit_flip" not in sa._operator_edges

    def test_shapley_values_empty(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        result = sa.shapley_values(["a", "b", "c"])
        assert len(result) == 3
        assert all(abs(v - 1 / 3) < 0.01 for v in result.values())

    def test_shapley_values_single_op(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 5, {1, 2, 3})
        result = sa.shapley_values()
        assert "a" in result
        assert result["a"] == 1.0

    def test_shapley_values_two_ops(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution(n_samples=100)
        # Op A gets edges 1,2,3; Op B gets edges 3,4,5
        sa.record({"a", "b"}, 5, {1, 2, 3, 4, 5})
        result = sa.shapley_values()
        assert abs(sum(result.values()) - 1.0) < 0.01
        assert result["a"] > 0
        assert result["b"] > 0

    def test_operator_synergy(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 3, {1, 2, 3})
        sa.record({"b"}, 3, {3, 4, 5})
        synergy = sa.operator_synergy("a", "b")
        # Overlap is edge 3, so joint=5, individual=6
        assert synergy == (5 - 6) / 6

    def test_operator_synergy_no_edges(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        assert sa.operator_synergy("a", "b") == 0.0

    def test_operator_similarity(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 3, {1, 2, 3})
        sa.record({"b"}, 3, {1, 2, 3})
        assert sa.operator_similarity("a", "b") == 1.0

    def test_operator_similarity_no_overlap(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 3, {1, 2, 3})
        sa.record({"b"}, 3, {4, 5, 6})
        assert sa.operator_similarity("a", "b") == 0.0

    def test_operator_kernel(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 3, {1, 2, 3})
        sa.record({"b"}, 3, {2, 3, 4})
        kernel = sa.operator_kernel()
        assert kernel["a"]["a"] == 1.0
        assert kernel["a"]["b"] == kernel["b"]["a"]
        assert 0 < kernel["a"]["b"] < 1

    def test_redundant_operators(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution()
        sa.record({"a"}, 5, {1, 2, 3, 4, 5})
        sa.record({"b"}, 5, {1, 2, 3, 4, 5})
        redundant = sa.redundant_operators(threshold=0.9)
        assert len(redundant) == 1
        assert redundant[0][2] == 1.0

    def test_window_size_limit(self):
        from fuzzer_tool.core.shapley import ShapleyAttribution

        sa = ShapleyAttribution(window_size=2)
        sa.record({"a"}, 1, {1})
        sa.record({"b"}, 1, {2})
        sa.record({"c"}, 1, {3})
        assert len(sa._outcomes) == 2


class TestReplicatorScheduler:
    def test_init(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=100, learning_rate=0.2, mutation_rate=0.05)
        assert rs.window_size == 100
        assert rs.eta == 0.2
        assert rs.mutation_rate == 0.05

    def test_init_arm(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("bit_flip")
        assert "bit_flip" in rs.operators
        assert rs.population == [1.0]

    def test_init_arm_idempotent(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("bit_flip")
        rs.init_arm("bit_flip")
        assert len(rs.operators) == 1

    def test_init_arm_multiple(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("a")
        rs.init_arm("b")
        rs.init_arm("c")
        assert rs.population == [1 / 3, 1 / 3, 1 / 3]

    def test_select_op(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("a")
        rs.init_arm("b")
        op = rs.select_op(["a", "b"])
        assert op in ("a", "b")

    def test_select_op_empty(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        assert rs.select_op([]) == ""

    def test_select_op_unknown(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("a")
        # Selecting from ops not in population should still work
        op = rs.select_op(["x", "y"])
        assert op in ("x", "y")

    def test_record(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=5)
        rs.init_arm("a")
        rs.record("a", success=True)
        assert rs._fitness_count["a"] == 1
        assert rs._fitness_sum["a"] == 1.0
        assert rs._total_execs == 1

    def test_record_failure(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=5)
        rs.init_arm("a")
        rs.record("a", success=False)
        assert rs._fitness_sum["a"] == 0.0

    def test_replicator_update(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=5, learning_rate=0.5)
        rs.init_arm("good")
        rs.init_arm("bad")
        # Good op succeeds, bad op fails
        for _ in range(5):
            rs.record("good", success=True)
            rs.record("bad", success=False)
        # After update, good should have higher population
        good_idx = rs.op_index["good"]
        bad_idx = rs.op_index["bad"]
        assert rs.population[good_idx] > rs.population[bad_idx]

    def test_zero_count_neutral_growth(self):
        """Zero-count operators should get neutral growth, not penalized."""
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=10, learning_rate=0.1)
        rs.init_arm("tried")
        rs.init_arm("untried")
        # Only record for "tried", leave "untried" at 0
        for _ in range(10):
            rs.record("tried", success=True)
        # "untried" should not be zeroed out
        untried_idx = rs.op_index["untried"]
        assert rs.population[untried_idx] > 0

    def test_mutation_rate_floor(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=5, mutation_rate=0.1)
        rs.init_arm("a")
        rs.init_arm("b")
        # Run many updates with only "a" succeeding
        for _ in range(50):
            rs.record("a", success=True)
        # Both should have at least the floor mutation_rate/n = 0.05
        for p in rs.population:
            assert p >= 0.05 - 0.001  # floating point tolerance

    def test_history_tracking(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler(window_size=3)
        rs.init_arm("a")
        rs.init_arm("b")
        for _ in range(3):
            rs.record("a", success=True)
        assert len(rs._history) == 1

    def test_stats(self):
        from fuzzer_tool.core.schedulers import ReplicatorScheduler

        rs = ReplicatorScheduler()
        rs.init_arm("a")
        rs.record("a", success=True)
        assert rs._total_execs == 1
        assert len(rs.operators) == 1


class TestExp3Scheduler:
    """Tests for EXP3 adversarial bandit scheduler."""

    def test_init_defaults(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        assert exp3.gamma == 0.1
        assert exp3.window_decay == 0.999
        assert not exp3.weights

    def test_init_arm(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        exp3.init_arm("bit_flip")
        assert exp3.weights["bit_flip"] == 1.0

    def test_init_arm_idempotent(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        exp3.init_arm("bit_flip")
        exp3.init_arm("bit_flip")
        assert exp3.weights["bit_flip"] == 1.0

    def test_select_op_returns_valid(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        exp3.init_arm("bit_flip")
        exp3.init_arm("byte_flip")
        for _ in range(20):
            op = exp3.select_op(["bit_flip", "byte_flip"])
            assert op in ("bit_flip", "byte_flip")

    def test_select_op_prefers_high_weight(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler(gamma=0.05)
        exp3.init_arm("good")
        exp3.init_arm("bad")
        # Pump good arm's weight with many successes
        for _ in range(100):
            exp3._last_probs = {"good": 0.5, "bad": 0.5}
            exp3.record("good", success=True)
        # After many successes, good arm should be preferred
        good_count = 0
        for _ in range(100):
            op = exp3.select_op(["good", "bad"])
            if op == "good":
                good_count += 1
        assert good_count > 60, f"Expected good>60, got {good_count}"

    def test_record_success_increases_weight(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler(gamma=0.5)
        exp3.init_arm("arm_a")
        w_before = exp3.weights["arm_a"]
        exp3._last_probs = {"arm_a": 0.8}
        exp3.record("arm_a", success=True)
        assert exp3.weights["arm_a"] > w_before

    def test_record_failure_decreases_weight_relatively(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler(gamma=0.5)
        exp3.init_arm("arm_a")
        # Success then failure — failure should not increase weight as much
        exp3._last_probs = {"arm_a": 0.8}
        exp3.record("arm_a", success=True)
        exp3._last_probs = {"arm_a": 0.8}
        exp3.record("arm_a", success=False)
        # Weight should still be > 1.0 since gamma/K * r_hat > 0 for success before
        # but the second update (reward=0) should produce less growth than success
        assert exp3.weights["arm_a"] > 0

    def test_empty_ops_fallback(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        assert exp3.select_op([]) == ""

    def test_single_op(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        exp3.init_arm("only")
        assert exp3.select_op(["only"]) == "only"

    def test_window_decay_discounts(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler(gamma=0.5, window_decay=0.5)
        exp3.init_arm("arm_a")
        exp3._last_probs = {"arm_a": 0.8}
        exp3.record("arm_a", success=True)
        # Decay should have been applied (0.5 factor) then weight update
        assert exp3.weights["arm_a"] != 0

    def test_bandit_stats(self):
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler()
        exp3.init_arm("a")
        exp3._last_probs = {"a": 1.0}
        exp3.record("a", success=True)
        stats = exp3.bandit_stats()
        assert stats["exp3_pulls"] == 1
        assert stats["exp3_max_weight"] > 0

    def test_bandit_stats_reports_actual_weight(self):
        """bandit_stats must report the actual (decay-adjusted) max weight,
        not the internal relative value."""
        from fuzzer_tool.core.schedulers import Exp3Scheduler

        exp3 = Exp3Scheduler(gamma=0.5, window_decay=0.5)
        exp3.init_arm("a")
        exp3._last_probs = {"a": 0.8}
        exp3.record("a", success=True)
        expected = exp3.weights["a"] * math.exp(exp3._log_decay)
        assert abs(exp3.bandit_stats()["exp3_max_weight"] - expected) < 1e-12

    @staticmethod
    def _legacy_record(exp3, name, success, weight=1.0):
        """Verbatim pre-optimization record(): per-call full-weight decay sweep."""
        reward = weight if success else 0.0
        if exp3.window_decay < 1.0:
            for k in exp3.weights:
                exp3.weights[k] *= exp3.window_decay
        p = exp3._last_probs.get(name, 1.0 / max(len(exp3._last_probs), 1))
        K = max(len(exp3.weights), 1)
        estimated_reward = reward / max(p, 1e-9)
        exp3.weights[name] = exp3.weights.get(name, 1.0) * math.exp(
            exp3.gamma * estimated_reward / max(K, 1)
        )
        max_w = max(exp3.weights.values())
        if max_w > 1e9:
            scale = 1.0 / max_w
            for k in exp3.weights:
                exp3.weights[k] *= scale

    def test_record_weights_match_legacy_decay(self):
        """Lazy global-decay record() must track the legacy per-call sweep:
        actual weights (relative * factor) equal the legacy weights."""
        import random

        from fuzzer_tool.core.schedulers import Exp3Scheduler

        new = Exp3Scheduler(gamma=0.1, window_decay=0.999)
        old = Exp3Scheduler(gamma=0.1, window_decay=0.999)
        arms = [f"op_{i}" for i in range(20)]
        for a in arms:
            new.init_arm(a)
            old.init_arm(a)
        rng = random.Random(7)
        for t in range(3000):
            name = arms[t % 20]
            p = 0.05 + 0.9 * (t % 7) / 7.0
            new._last_probs = {name: p}
            old._last_probs = {name: p}
            ok = rng.random() < 0.2
            w = 0.5 if t % 3 == 0 else 1.0
            new.record(name, ok, weight=w)
            self._legacy_record(old, name, ok, weight=w)
        for a in arms:
            actual_new = new.weights[a] * math.exp(new._log_decay)
            assert abs(actual_new - old.weights[a]) <= 1e-9 * max(
                1.0, abs(actual_new), abs(old.weights[a])
            ), f"arm {a}: {actual_new} vs {old.weights[a]}"

    def test_record_weights_match_legacy_no_decay_renorm(self):
        """With window_decay=1.0 the math is identical op-for-op, including
        the blowup renormalization, so weights must match exactly."""
        import random

        from fuzzer_tool.core.schedulers import Exp3Scheduler

        new = Exp3Scheduler(gamma=0.5, window_decay=1.0)
        old = Exp3Scheduler(gamma=0.5, window_decay=1.0)
        arms = [f"op_{i}" for i in range(20)]
        for a in arms:
            new.init_arm(a)
            old.init_arm(a)
        rng = random.Random(11)
        for t in range(5000):
            name = arms[t % 20]
            p = 0.02 + 0.08 * (t % 3)
            new._last_probs = {name: p}
            old._last_probs = {name: p}
            ok = rng.random() < 0.3
            new.record(name, ok)
            self._legacy_record(old, name, ok)
        for a in arms:
            assert new.weights[a] * math.exp(new._log_decay) == old.weights[a], (
                f"arm {a}: {new.weights[a]} vs {old.weights[a]}"
            )


class TestEpsilonGreedyScheduler:
    """Tests for Epsilon-greedy bandit with annealing."""

    def test_init_defaults(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        assert eg.epsilon_0 == 1.0
        assert eg.decay == 0.9995
        assert eg.min_epsilon == 0.01
        assert not eg.q_values

    def test_init_arm(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("bit_flip")
        assert eg.q_values["bit_flip"] == 0.0
        assert eg.counts["bit_flip"] == 0

    def test_init_arm_idempotent(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("bit_flip")
        eg.init_arm("bit_flip")
        assert eg.q_values["bit_flip"] == 0.0

    def test_select_op_exploit(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("good")
        eg.init_arm("bad")
        # Set good arm's Q value very high
        eg.q_values["good"] = 100.0
        eg.q_values["bad"] = 0.0
        # With epsilon near 0, should always exploit
        eg.min_epsilon = 0.0
        eg._total_pulls = 10000  # drives epsilon to 0
        good_count = 0
        for _ in range(100):
            op = eg.select_op(["good", "bad"])
            if op == "good":
                good_count += 1
        assert good_count >= 95

    def test_select_op_explore(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler(epsilon_0=1.0, decay=1.0, min_epsilon=1.0)
        eg.init_arm("a")
        eg.init_arm("b")
        saw_a = saw_b = False
        for _ in range(50):
            op = eg.select_op(["a", "b"])
            if op == "a":
                saw_a = True
            else:
                saw_b = True
        assert saw_a and saw_b

    def test_record(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("arm_a")
        eg.record("arm_a", success=True)
        assert eg.q_values["arm_a"] > 0.0
        assert eg.counts["arm_a"] == 1

    def test_record_failure_lowers_q(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("arm_a")
        # Record a failure (reward=0)
        eg.record("arm_a", success=False)
        # Q should be 0 since reward=0 and n=1 → incremental update: 0 + (0-0)/1 = 0
        assert eg.q_values["arm_a"] == 0.0
        # Now record success
        eg.record("arm_a", success=True)
        # Q should be > 0
        assert eg.q_values["arm_a"] > 0.0

    def test_epsilon_decays(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler(epsilon_0=1.0, decay=0.5, min_epsilon=0.0)
        # Simulate 10 pulls
        for i in range(10):
            eg._total_pulls = i
            eps = max(eg.min_epsilon, eg.epsilon_0 * (eg.decay**eg._total_pulls))
        # After 10 pulls with decay=0.5: 1.0 * 0.5^10 = 0.00098
        assert eps < 0.01

    def test_empty_ops_fallback(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        assert eg.select_op([]) == ""

    def test_single_op(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("only")
        assert eg.select_op(["only"]) == "only"

    def test_bandit_stats(self):
        from fuzzer_tool.core.schedulers import EpsilonGreedyScheduler

        eg = EpsilonGreedyScheduler()
        eg.init_arm("a")
        eg.record("a", success=True)
        stats = eg.bandit_stats()
        assert stats["eps_greedy_pulls"] == 1
        assert isinstance(stats["current_epsilon"], float)


class TestHierarchicalBanditScheduler:
    """Tests for hierarchical bandit (category → operator) scheduler."""

    def test_init_defaults(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        assert hb.arm_decay == 0.999
        assert hb.decay_interval == 100
        # Minimum bound, not an equality: category bands are added over time
        # (the "regularity" band arrived with the structured operators) and an
        # `== N` here breaks on every such addition.
        assert len(hb.CATEGORIES) >= 8
        assert "bit" in hb.CATEGORIES
        assert "byte" in hb.CATEGORIES

    def test_init_arm(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        assert "bit_flip" in hb.op_alpha
        assert "bit" in hb.cat_alpha

    def test_init_arm_unknown_op_registers_uncategorized(self):
        from fuzzer_tool.core.operator_categories import UNCATEGORIZED
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("nonexistent_op_xyz")
        # This assertion used to be `not in`, pinning a silent skip for any
        # name the import-time category snapshot did not contain. That is
        # what made operators registered through REGISTRY.register_mutator()
        # permanently unselectable by this scheduler -- measured at 0 pulls
        # out of 60,000 -- since a runtime registration is by definition
        # absent from a snapshot taken at import. An unrecognised name now
        # lands in its own top-level bucket instead: the scheduler may know
        # nothing about an operator's structural kin, but "unknown category"
        # is not a reason to make it unreachable. See
        # tests/test_regression_scheduler_operator_reach.py.
        assert "nonexistent_op_xyz" in hb.op_alpha
        assert UNCATEGORIZED in hb.cat_alpha

    def test_init_arm_idempotent(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        hb.init_arm("bit_flip")
        assert hb.op_alpha["bit_flip"] == 1.0

    def test_category_mapping(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        # Spot-check category assignments
        assert hb._op_to_cat["bit_flip"] == "bit"
        assert hb._op_to_cat["byte_flip"] == "byte"
        assert hb._op_to_cat["block_insert"] == "block"
        assert hb._op_to_cat["dict_insert"] == "dict"
        assert hb._op_to_cat["splice"] == "structural"
        assert hb._op_to_cat["fuse_this"] == "radamsa"
        assert hb._op_to_cat["png_chunk_mutate"] == "format"
        assert hb._op_to_cat["markov_bytes"] == "adaptive"

    def test_select_op_returns_valid(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        hb.init_arm("byte_flip")
        hb.init_arm("block_insert")
        for _ in range(20):
            op = hb.select_op(["bit_flip", "byte_flip", "block_insert"])
            assert op in ("bit_flip", "byte_flip", "block_insert")

    def test_select_op_prefers_productive_category(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        hb.init_arm("byte_flip")
        hb.init_arm("block_insert")
        # Give the "byte" category many successes
        for _ in range(100):
            hb.record("byte_flip", success=True)
            # Also record some failures in "bit"
            hb.record("bit_flip", success=False)
        # "byte" category should now have much higher alpha/beta ratio
        byte_ratio = hb.cat_alpha["byte"] / hb.cat_beta["byte"]
        bit_ratio = hb.cat_alpha["bit"] / hb.cat_beta["bit"]
        assert byte_ratio > bit_ratio

    def test_record_updates_both_levels(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        op_alpha_before = hb.op_alpha["bit_flip"]
        cat_alpha_before = hb.cat_alpha["bit"]
        hb.record("bit_flip", success=True)
        assert hb.op_alpha["bit_flip"] > op_alpha_before
        assert hb.cat_alpha["bit"] > cat_alpha_before

    def test_record_failure_updates_both_levels(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        op_beta_before = hb.op_beta["bit_flip"]
        cat_beta_before = hb.cat_beta["bit"]
        hb.record("bit_flip", success=False)
        assert hb.op_beta["bit_flip"] > op_beta_before
        assert hb.cat_beta["bit"] > cat_beta_before

    def test_empty_ops_fallback(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        assert hb.select_op([]) == ""

    def test_single_op(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        assert hb.select_op(["bit_flip"]) == "bit_flip"

    def test_supports_priors(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        # init_arm(name) takes no priors, so the flag must say so (Hard Rule 40).
        assert not HierarchicalBanditScheduler.supports_priors

    def test_bandit_stats(self):
        from fuzzer_tool.core.schedulers import HierarchicalBanditScheduler

        hb = HierarchicalBanditScheduler()
        hb.init_arm("bit_flip")
        hb.record("bit_flip", success=True)
        stats = hb.bandit_stats()
        assert stats["hierarchical_pulls"] == 1
        assert stats["categories"] == 1


class TestGPUCBScheduler:
    """Tests for GP-UCB scheduler."""

    def test_init_defaults(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        assert gp.length_scale == 1.0
        # beta is the coefficient on sqrt(2*log(t)/n); 1.0 is UCB1 for
        # rewards in [0, 1]. It was 2.0 when beta multiplied an empirical
        # stddev instead, a quantity of a different magnitude.
        assert gp.beta == 1.0
        assert gp.refit_interval == 100
        assert gp.min_samples == 3
        assert not gp._moments

    def test_init_arm(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("bit_flip")
        assert "bit_flip" in gp._moments
        assert "bit_flip" in gp._features

    def test_init_arm_idempotent(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("bit_flip")
        gp.init_arm("bit_flip")
        assert "bit_flip" in gp._moments

    def test_select_op_returns_valid(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("bit_flip")
        gp.init_arm("byte_flip")
        for _ in range(20):
            op = gp.select_op(["bit_flip", "byte_flip"])
            assert op in ("bit_flip", "byte_flip")

    def test_select_op_prefers_high_mu(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler(beta=0.1)  # low beta = low exploration bonus
        gp.init_arm("good")
        gp.init_arm("bad")
        # Give good arm many successes
        for _ in range(10):
            gp.record("good", success=True)
        # Give bad arm many failures
        for _ in range(10):
            gp.record("bad", success=False)
        # With low beta, should prefer the high-mean arm
        good_count = 0
        for _ in range(50):
            op = gp.select_op(["good", "bad"])
            if op == "good":
                good_count += 1
        assert good_count > 30, f"Expected good>30, got {good_count}"

    def test_record_updates_moments(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("arm_a")
        gp.record("arm_a", success=True)
        assert gp._moments["arm_a"].count == 1
        assert gp._moments["arm_a"].mean > 0

    def test_rbf_kernel(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler(length_scale=1.0)
        gp.init_arm("bit_flip")
        gp.init_arm("bit_offset_flip")
        gp.init_arm("byte_flip")
        # Same-category operators should have high kernel similarity
        same_cat = gp._rbf(
            gp._features["bit_flip"],
            gp._features["bit_offset_flip"],
        )
        # Different-category operators should have low similarity
        diff_cat = gp._rbf(
            gp._features["bit_flip"],
            gp._features["byte_flip"],
        )
        assert same_cat > diff_cat, (
            f"Expected same_cat ({same_cat:.4f}) > diff_cat ({diff_cat:.4f})"
        )

    def test_empty_ops_fallback(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        assert gp.select_op([]) == ""

    def test_single_op(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("only")
        assert gp.select_op(["only"]) == "only"

    def test_bandit_stats(self):
        from fuzzer_tool.core.schedulers import GPUCBScheduler

        gp = GPUCBScheduler()
        gp.init_arm("a")
        gp.record("a", success=True)
        stats = gp.bandit_stats()
        assert stats["gp_ucb_pulls"] == 1
        assert stats["operators_tracked"] == 1


class TestStationaryDistributionPeriodicity:
    """`stationary_distribution` power iteration on an exactly-periodic
    operator-transition chain never satisfies the diff<tol check; these
    confirm the Floyd-cycle-detection fallback (core/cycle_detect.py)
    kicks in and returns the Cesaro average over the limit cycle instead
    of an arbitrary non-converged snapshot at max_iter. Also covers the
    dangling-row indexing bug (`P[mask, np.arange(n)]`) hit alongside this
    work, which previously crashed `stationary_distribution` for any chain
    with no dangling rows at all.
    """

    def _bipartite_period_two(self):
        """A -> {B: 0.3, C: 0.7}; B -> A; C -> A.

        Not a pure permutation (branching out of A), so power iteration
        from the uniform start doesn't trivially land on a fixed point —
        hand-computed: oscillates between [2/3, .1, 7/30] and
        [1/3, .2, 7/15], Cesaro average [0.5, 0.15, 0.35].
        """
        mc = MonteCarloScheduler()
        mc.transition_counts["A"]["B"] = 3
        mc.transition_counts["A"]["C"] = 7
        mc.transition_total["A"] = 10
        mc.transition_counts["B"]["A"] = 10
        mc.transition_total["B"] = 10
        mc.transition_counts["C"]["A"] = 10
        mc.transition_total["C"] = 10
        return mc

    def test_periodic_chain_detected_numpy_path(self):
        mc = self._bipartite_period_two()
        pi, diag = mc.stationary_distribution(return_diagnostics=True, detect_cycles=True)
        assert diag.periodic
        assert diag.period == 2
        assert not diag.converged
        assert diag.cycle_checked
        assert pi["A"] == pytest.approx(0.5, abs=1e-6)
        assert pi["B"] == pytest.approx(0.15, abs=1e-6)
        assert pi["C"] == pytest.approx(0.35, abs=1e-6)
        assert sum(pi.values()) == pytest.approx(1.0, abs=1e-9)
        assert mc.cycle_checks == 1
        assert mc.cycle_detections == 1
        assert mc.last_cycle_period == 2

    def test_periodic_chain_detected_python_fallback_matches_numpy(self, monkeypatch):
        import fuzzer_tool.core.schedulers.op_monte_carlo as mc_module

        monkeypatch.setattr(mc_module, "_HAS_NUMPY", False)
        mc = self._bipartite_period_two()
        pi, diag = mc.stationary_distribution(return_diagnostics=True, detect_cycles=True)
        assert diag.periodic
        assert diag.period == 2
        assert diag.cycle_checked
        assert pi["A"] == pytest.approx(0.5, abs=1e-6)
        assert pi["B"] == pytest.approx(0.15, abs=1e-6)
        assert pi["C"] == pytest.approx(0.35, abs=1e-6)

    def test_cycle_detection_is_opt_in_and_off_by_default(self):
        """Without detect_cycles=True, a periodic chain's non-convergence
        is reported as-is: no Floyd check runs, cycle_checked is False,
        and the returned pi is the raw non-converged snapshot rather than
        the Cesaro average -- the whole point of making this opt-in."""
        mc = self._bipartite_period_two()
        pi, diag = mc.stationary_distribution(return_diagnostics=True)
        assert not diag.converged
        assert not diag.periodic
        assert not diag.cycle_checked
        assert mc.cycle_checks == 0
        assert mc.cycle_detections == 0
        # Not the Cesaro average -- confirms the fallback snapshot, not a
        # skipped-but-still-averaged result.
        assert pi["A"] != pytest.approx(0.5, abs=1e-6)

    def test_cycle_detection_opt_in_python_fallback(self, monkeypatch):
        import fuzzer_tool.core.schedulers.op_monte_carlo as mc_module

        monkeypatch.setattr(mc_module, "_HAS_NUMPY", False)
        mc = self._bipartite_period_two()
        pi, diag = mc.stationary_distribution(return_diagnostics=True)
        assert not diag.cycle_checked
        assert mc.cycle_checks == 0

    def test_cycle_stats_accumulate_across_calls(self):
        mc = self._bipartite_period_two()
        for _ in range(3):
            mc.stationary_distribution(return_diagnostics=True, detect_cycles=True)
        stats = mc.cycle_stats()
        assert stats["checks"] == 3
        assert stats["detections"] == 3
        assert stats["last_period"] == 2
        assert stats["max_period"] == 2

    def test_normal_convergent_chain_cycle_checked_false_even_with_detect_cycles(self):
        """A chain that converges normally never reaches the Floyd check,
        regardless of detect_cycles."""
        mc = MonteCarloScheduler()
        mc.transition_counts["A"]["A"] = 1
        mc.transition_counts["A"]["B"] = 9
        mc.transition_total["A"] = 10
        mc.transition_counts["B"]["A"] = 5
        mc.transition_counts["B"]["B"] = 5
        mc.transition_total["B"] = 10
        pi, diag = mc.stationary_distribution(return_diagnostics=True, detect_cycles=True)
        assert diag.converged
        assert not diag.cycle_checked
        assert mc.cycle_checks == 0

    def test_default_call_signature_unchanged_without_diagnostics(self):
        """return_diagnostics defaults to False: existing callers keep
        getting a plain dict, not a tuple."""
        mc = self._bipartite_period_two()
        pi = mc.stationary_distribution()
        assert isinstance(pi, dict)
        assert set(pi) == {"A", "B", "C"}

    def test_normal_convergent_chain_is_unaffected(self):
        """A chain that actually converges should report converged=True,
        periodic=False, and be unchanged by the new code path."""
        mc = MonteCarloScheduler()
        mc.transition_counts["A"]["A"] = 1
        mc.transition_counts["A"]["B"] = 9
        mc.transition_total["A"] = 10
        mc.transition_counts["B"]["A"] = 5
        mc.transition_counts["B"]["B"] = 5
        mc.transition_total["B"] = 10
        pi, diag = mc.stationary_distribution(return_diagnostics=True)
        assert diag.converged
        assert not diag.periodic
        assert diag.period == 1
        assert pi["A"] + pi["B"] == pytest.approx(1.0, abs=1e-9)

    def test_dangling_row_no_longer_crashes(self):
        """Regression: an operator with zero outgoing transitions used to
        raise IndexError from `P[mask, np.arange(n)]` whenever the mask
        and n weren't the same length (i.e. almost always). `D` here only
        ever appears as a transition target, never as a source.
        """
        mc = MonteCarloScheduler()
        mc.transition_counts["A"]["D"] = 1
        mc.transition_total["A"] = 1
        pi, diag = mc.stationary_distribution(return_diagnostics=True)
        assert set(pi) == {"A", "D"}
        assert sum(pi.values()) == pytest.approx(1.0, abs=1e-9)

    def test_spectral_gap_dangling_row_no_longer_crashes(self):
        mc = MonteCarloScheduler()
        mc.transition_counts["A"]["D"] = 1
        mc.transition_total["A"] = 1
        gap = mc.spectral_gap()
        assert 0.0 <= gap <= 1.0

    def test_empty_and_single_operator_diagnostics(self):
        mc = MonteCarloScheduler()
        pi, diag = mc.stationary_distribution(return_diagnostics=True)
        assert pi == {}
        assert diag.converged

        mc2 = MonteCarloScheduler()
        mc2.transition_counts["A"]["A"] = 1
        mc2.transition_total["A"] = 1
        pi2, diag2 = mc2.stationary_distribution(return_diagnostics=True)
        assert pi2 == {"A": 1.0}
        assert diag2.converged
