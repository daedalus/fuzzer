"""Tests for ``core/schedulers/op_fpl.py`` -- Follow the Perturbed Leader.

Read first:

- ``test_draw_follows_the_per_arm_rule`` -- score = mean + c Exp(1) /
  sqrt(n_i) against a plain-Python transcription.
- ``test_rarely_pulled_arm_is_perturbed_more`` (falsification) -- under a
  global 1/sqrt(t) scale equal draws add equal perturbations, so the higher
  mean wins; per arm, the slightly lower mean pulled far less must win.
- ``test_regression_fpl_runner_up_lock_in`` (adversarial) -- the seeds where
  the global schedule left the best arm behind the runner-up for good.
"""

from __future__ import annotations

import math

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.op_fpl import _ARM_SCALE, FPLScheduler
from tests.support.bandit_env import StationaryBernoulli, run, uniform_baseline
from tests.support.scripted_rng import ScriptedRng

#: Seeds where the 1/sqrt(t) schedule held the runner-up at 60k rounds.
OLD_LOCK_IN_SEEDS = (
    0xB94067EDFE175330,
    0x2F429CE59FF3078F,
    0xF9BDDEA5D12982E4,
    0x4806AA81E65150B5,
    0xE592067375305DB7,
    0x6FAADB10A248CFF,
    0xC725BD979E289761,
    0x9DED54FDC69806EA,
    0x4BE1B2488B97EF45,
    0xEC4C277B5481E736,
    0xC0A78D058C17F6B,
    0xADD763FA8D86850E,
    0xB573F61AF7FBC221,
)

#: Rounds by which every old lock-in seed has recovered (none at 6k need it).
RECOVERY_ROUNDS = 20_000


def _pulled(rng, history: dict[str, list[bool]]) -> FPLScheduler:
    s = FPLScheduler(rng=rng)
    for op, outcomes in history.items():
        for ok in outcomes:
            s.record(op, ok)
    return s


def test_draw_follows_the_per_arm_rule():
    us = [0.3, 0.8, 0.05]
    history = {"a": [True, False, False, False], "b": [True], "c": [False] * 9}
    s = _pulled(ScriptedRng(randoms=us), history)

    want, best = None, -math.inf
    for (op, outcomes), u in zip(history.items(), us, strict=True):
        mean = sum(outcomes) / len(outcomes)
        score = mean - math.log(u) * _ARM_SCALE / math.sqrt(len(outcomes))
        if score > best:
            want, best = op, score
    assert s.select_op(list(history)) == want


def test_rarely_pulled_arm_is_perturbed_more():
    """0.51 over 100 pulls vs 0.5 over 2, equal uniform draws: the 0.01 gap
    is below the per-arm perturbation gap (0.1 ln 2 (1/sqrt 2 - 1/10))."""
    history = {"often": [True] * 51 + [False] * 49, "rarely": [True, False]}
    s = _pulled(ScriptedRng(randoms=[0.5, 0.5]), history)
    assert s.select_op(list(history)) == "rarely"


@pytest.mark.parametrize("seed", OLD_LOCK_IN_SEEDS)
def test_regression_fpl_runner_up_lock_in(seed):
    env = StationaryBernoulli.build()
    c = run(FPLScheduler(rng=RandPool(seed)), env, seed=seed, rounds=RECOVERY_ROUNDS)
    assert c.tail_share(env.best) >= 3.0 * uniform_baseline(env, RECOVERY_ROUNDS)
