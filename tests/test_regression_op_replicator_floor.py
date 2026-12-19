"""Regression: op_replicator's mutation floor was absolute, not scale-aware.

At registry scale (408 ops) 0.02 * n is 8x the whole simplex, so
floor-then-renormalize capped every share at ~1/(0.02*n) and pulled each
window back to uniform -- silently disabling the replicator dynamics. Same
bug class as op_mopt.py `_normalize_to_simplex` (the PSO production
incident), missed here when the sibling schedulers moved to
fraction-of-uniform floors.
"""

from __future__ import annotations

import pytest

from fuzzer_tool.core.schedulers.op_replicator import ReplicatorScheduler

# Live operator count, verified against the operator registry.
REGISTRY_SCALE = 408


def _drive_skewed(sched: ReplicatorScheduler, best: str, ops: list[str], rounds: int) -> None:
    """Every window holds the fit operator plus losers, so the best has
    data in each window. A plain round-robin leaves it data-less 407/408
    of the time (phi=0, growth 1.0) and the dynamics never move."""
    losers = [op for op in ops if op != best]
    for _ in range(rounds):
        for i in range(0, len(losers), 9):
            sched.record(best, True, 1.0)
            for op in losers[i : i + 9]:
                sched.record(op, False, 1.0)


def test_concentration_survives_registry_scale():
    """Pre-fix: the absolute 0.02 floor capped the best share at ~1/8.16
    (0.02 * 408 exceeds the simplex 8x), so the population could never
    leave uniform. Post-fix: the dynamics concentrate on the fit operator
    while every loser keeps the fraction-of-uniform floor."""
    sched = ReplicatorScheduler(window_size=10, learning_rate=0.3)
    ops = [f"op_{i:03d}" for i in range(REGISTRY_SCALE)]
    for op in ops:
        sched.init_arm(op)
    _drive_skewed(sched, ops[0], ops, rounds=2)

    dist = sched.population_distribution()
    assert dist[ops[0]] > 0.5
    # The floor must survive as a fraction of uniform, not vanish.
    assert min(dist.values()) >= 0.9 * (sched.mutation_rate / REGISTRY_SCALE)
    assert sum(dist.values()) == pytest.approx(1.0)


def test_floor_is_fraction_of_uniform_not_absolute():
    """4 ops, mutation_rate=0.02: a fully-driven loser converges to the
    floor 0.02/4 = 0.005. Pre-fix it stayed at ~0.019 (the absolute floor
    after renormalization)."""
    sched = ReplicatorScheduler(window_size=5, learning_rate=0.5, mutation_rate=0.02)
    ops = ["a", "b", "c", "d"]
    for op in ops:
        sched.init_arm(op)
    _drive_skewed(sched, "a", ops, rounds=60)

    dist = sched.population_distribution()
    assert dist["d"] == pytest.approx(0.02 / 4, rel=0.2)
    assert dist["a"] > 0.9
