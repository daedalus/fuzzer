"""Convergence tests for the operator-selection schedulers.

Ten bandits live in ``core/schedulers/``. Before this module, nothing asserted
that any of them *converges*: the existing tests pin the import graph
(``test_regression_scheduler_independence``), fallback ordering
(``test_regression_scheduler_fallback_precedence``), and per-scheduler
structural properties. All of those pass for a scheduler that selects
uniformly at random forever -- and, as it turns out, two of them do.

Method, from TigerBeetle's ARR fuzzer (matklad, *A Tale Of Four Fuzzers*):
build a deliberately idealized environment where the best arm is known by
construction, so the acceptance criterion can be *strict* rather than merely
"doesn't crash". See ``tests/support/bandit_env.py``.

Seeding follows the same post's two-run pattern. Statistics are asserted
against a fixed seed (92) so the thresholds mean something and cannot flake;
a second run on a genuinely random per-session seed accumulates state-space
coverage over the suite's lifetime but asserts only a weak invariant, because
a strict assertion on a random seed is a debugging session five years from
now. Reproduce a random-seed failure with the ``--fuzz-seed`` printed in the
pytest session header.

WHAT THIS FOUND, AND WHAT WAS DONE ABOUT IT
-------------------------------------------
The harness found four defects on first contact, none of which any of the
4,767 existing tests noticed, because every one of those asks a structural
question. Three are now fixed and the schedulers are asserted here as working;
the fourth is fixed numerically but the algorithm remains a poor fit for the
problem and stays xfailed. Full write-up and measurements in
``docs/learnings/2026-08-21-scheduler-convergence.md``.

* ``MOptScheduler`` was indistinguishable from ``random.choice`` (tail share
  0.080 against a 0.083 uniform baseline). Five stacked bugs, each hidden by
  the one above it. Now identifies the best arm on 100/100 seeds. It allocates
  proportionally to measured efficiency rather than converging on the argmax,
  so it is asserted like ``ReplicatorScheduler``, not like a UCB bandit.

* ``GPUCBScheduler`` starved the best arm on 42% of seeds; its score had no
  count term, so an all-zero arm looked *certain* rather than *unsampled*.
  Now 0/100 with a proper ``sqrt(2 log t / n)`` width, and it recovers from
  arm decay instead of locking on forever.

* ``HierarchicalBanditScheduler`` starved the best arm's whole category on
  ~1.5% of seeds and could not leave a decayed arm. Capping the Beta
  pseudocount took starvation to ~0.25% and decay recovery from 0.23 to 0.99.

* ``CMAESScheduler`` diverged numerically (sigma 0.3 -> 72, mean -> 1e14) and
  committed to an arbitrary arm, scoring *worse* than uniform. Six separate
  numerical errors fixed; it no longer diverges and does converge given
  ~100k executions, but remains bimodal and sample-inefficient. Still
  xfailed, deliberately, rather than tuned until this file goes green.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers import (
    AntColonyScheduler,
    AutoDUCBScheduler,
    CMAESScheduler,
    ConsolidatedV1Scheduler,
    ConsolidatedV2Scheduler,
    ContextualLinUCBScheduler,
    CorralScheduler,
    CUCBScheduler,
    DUCBScheduler,
    EpsilonGreedyScheduler,
    EXP3IXScheduler,
    Exp3Scheduler,
    FPLScheduler,
    GammaPoissonScheduler,
    GPUCBScheduler,
    GradientBanditScheduler,
    HierarchicalBanditScheduler,
    IDSScheduler,
    KalmanTSScheduler,
    LearningAutomatonScheduler,
    MonteCarloScheduler,
    MOptScheduler,
    MOSSScheduler,
    MultiScaleUCBScheduler,
    PHEScheduler,
    ReactiveGradientScheduler,
    RegretMatchingScheduler,
    ReplicatorScheduler,
    ScaleUCBScheduler,
    SWUCBScheduler,
    TsallisINFScheduler,
)
from tests.support.bandit_env import (
    DecayingBest,
    StationaryBernoulli,
    adapt,
    run,
    uniform_baseline,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

#: matklad's fixed seed, kept literally: statistics are asserted here.
FIXED_SEED = 92

#: Enough rounds for the reliable schedulers to converge, few enough to keep
#: the default suite under a couple of seconds. The 20k-round variants are
#: marked slow.
ROUNDS = 6_000


# ---------------------------------------------------------------------------
# Reliable schedulers: strict convergence
# ---------------------------------------------------------------------------

#: (factory, min tail share on the best arm, max regret log-log slope).
#: Thresholds sit below the observed minimum over 100 seeds at ROUNDS, with
#: margin -- measured, not guessed. Observed minima:
#:   Contextual 0.968 | EpsGreedy 0.920 | Exp3 0.850 | GPUCB 0.694
#:   MonteCarlo 0.971 | Hierarchical 0.994 median (rare starvation: see below)
RELIABLE = {
    # Floors below the observed minimum over 40 seeds at ROUNDS: share
    # 0.947, slope max 0.611 (median 0.267).
    "Consolidated": (lambda seed: ConsolidatedV1Scheduler(rng=RandPool(seed)), 0.90, 0.70),
    # Over 40 seeds: share min 0.968, slope median 0.184, max 0.947 on seed
    # 12 -- whose total regret (33) is the lowest of the 40, so its slope is
    # fitted on near-zero increments. The highest-regret seeds have the
    # lowest slopes (<0.02). At FIXED_SEED: 0.996 / 0.107.
    "ConsolidatedV2": (lambda seed: ConsolidatedV2Scheduler(rng=RandPool(seed)), 0.93, 0.70),
    "ContextualLinUCB": (lambda seed: ContextualLinUCBScheduler(dim=4), 0.90, 0.40),
    "EpsilonGreedy": (lambda seed: EpsilonGreedyScheduler(), 0.85, 0.45),
    "Exp3": (lambda seed: Exp3Scheduler(), 0.78, 0.70),
    "GPUCB": (lambda seed: GPUCBScheduler(), 0.62, 0.75),
    # Per-arm perturbation (op_fpl.py). Over 1,003 seeds: share min 0.000
    # on 3 transient seeds (recovered by 20k), slope at FIXED_SEED 0.360.
    "FPL": (lambda seed: FPLScheduler(epsilon=1.0, rng=RandPool(seed)), 0.90, 0.40),
    "Hierarchical": (lambda seed: HierarchicalBanditScheduler(), 0.90, 0.40),
    "MonteCarlo": (lambda seed: MonteCarloScheduler(), 0.90, 0.45),
    # Floors below the observed minimum over 40 seeds at ROUNDS: share
    # 0.963, slope max 0.368 (median 0.194).
    "MOSS": (lambda seed: MOSSScheduler(rng=RandPool(seed)), 0.90, 0.45),
    # Softmax/Boltzmann preference bandit with a uniform exploration floor
    # (see core/schedulers/op_gradient.py -- the floor and the lowered default
    # alpha were both added post-hoc after this harness found the original
    # version could reach tail_share 0.0/1.0, zero exploration in either
    # direction, plus a specific-seed convergence failure at the original
    # default alpha). Floors below the observed minimum over 40 seeds at
    # ROUNDS with the corrected defaults: share 0.938, slope max 0.267.
    "Gradient": (
        lambda seed: GradientBanditScheduler(rng=RandPool(seed)),
        0.90,
        0.45,
    ),
    # Gradient plus success-clocked forgetting (core/schedulers/op_reactive.py).
    # Over 40 seeds: share min 0.938, slope max 0.249. FIXED_SEED 0.954 / 0.202.
    "Reactive": (
        lambda seed: ReactiveGradientScheduler(rng=RandPool(seed)),
        0.90,
        0.45,
    ),
    # Floors below the observed minimum over 40 seeds at ROUNDS with the
    # measured default eta=0.6: share 0.924 (median 0.947), slope max 0.563
    # (median 0.456). At FIXED_SEED: 0.946 / 0.466.
    #
    # Deliberately in neither RECOVERS nor STUCK. On DecayingBest its
    # best_late tail share over 12 seeds was min 0.006, median 0.777, max
    # 0.947 -- bimodal, not a property. Either set would be a flaky
    # assertion, and the honest statement is the one in
    # core/schedulers/op_corral.py: the doubling trick raises a starved arm's
    # learning rate but does not get it drawn, so whether it recovers turns
    # on whether the mixing floor happens to sample it early enough after
    # the switch. That fragility is why the scheduler is Elo-only.
    "Corral": (lambda seed: CorralScheduler(rng=RandPool(seed)), 0.90, 0.65),
    # Floors below the observed minimum over 12 seeds at ROUNDS: share
    # 0.932, slope max 0.482. At FIXED_SEED: 0.953 / 0.395. In neither
    # RECOVERS nor STUCK: DecayingBest late share min 0.015, median 0.846
    # over 12 seeds (bimodal; 0.001 at FIXED_SEED) -- the anytime
    # eta/sqrt(t) has shrunk by the switch. Per-arm estimator shift fixed
    # 2026-12-11 (op_tsallis.py): FIXED_SEED 0.953 / 0.322.
    "TsallisINF": (lambda seed: TsallisINFScheduler(rng=RandPool(seed)), 0.90, 0.55),
    # Over 12 seeds: share min 0.974, slope max 0.292. FIXED_SEED 0.995 / 0.105.
    "KalmanTS": (lambda seed: KalmanTSScheduler(rng=RandPool(seed)), 0.93, 0.40),
    # Over 12 seeds: share min 0.944, slope max 0.425. FIXED_SEED 1.000 / 0.277.
    # Undecayed Beta posteriors: DecayingBest late share min 0.254, median
    # 0.462, so in neither RECOVERS nor STUCK.
    "IDS": (lambda seed: IDSScheduler(rng=RandPool(seed)), 0.90, 0.50),
    # Over 12 seeds: share min 0.968, slope max 0.271. FIXED_SEED 0.980 / 0.240.
    # No forgetting: DecayingBest late share min 0.167, median 0.391, so in
    # neither RECOVERS nor STUCK.
    "PHE": (lambda seed: PHEScheduler(rng=RandPool(seed)), 0.90, 0.40),
    # The four below are weak-to-strong measured arms, floored below their
    # observed minimum over 12 seeds at ROUNDS. EXP3-IX: share 0.712, slope
    # 0.702 (FIXED_SEED 0.841 / 0.382) -- see op_exp3_ix.py for why the
    # loss form is slow at fuzzing yields.
    "EXP3IX": (lambda seed: EXP3IXScheduler(rng=RandPool(seed)), 0.65, 0.80),
    # Regret matching+: share 0.649, slope 0.891 (FIXED_SEED 0.718 / 0.809).
    # The current iterate oscillates under stochastic rewards; Elo-only.
    "RegretMatching": (lambda seed: RegretMatchingScheduler(rng=RandPool(seed)), 0.60, 0.95),
    # L_R-I automaton: share 0.926, slope 0.481 (FIXED_SEED 0.902 / 0.487).
    # The mix floor caps share near 1 - mix (K - 1) / K.
    "Automaton": (lambda seed: LearningAutomatonScheduler(rng=RandPool(seed)), 0.86, 0.60),
    # Ant colony: share 0.962, slope 0.355 (FIXED_SEED 0.992 / 0.255).
    # DecayingBest late share min 0.704, median 0.794 over 12 seeds but 0.583
    # at FIXED_SEED, so in neither RECOVERS nor STUCK. Optimistic eta draw
    # since 2026-12-11 (op_ant_colony.py): FIXED_SEED 0.970 / 0.299.
    "AntColony": (lambda seed: AntColonyScheduler(rng=RandPool(seed)), 0.93, 0.45),
}


@pytest.mark.parametrize("name", sorted(RELIABLE))
def test_converges_to_best_arm(name):
    """The best arm dominates the tail of the campaign at the fixed seed."""
    factory, min_share, max_slope = RELIABLE[name]
    env = StationaryBernoulli.build()
    c = run(factory(FIXED_SEED), env, seed=FIXED_SEED, rounds=ROUNDS)

    share = c.tail_share(env.best)
    assert share >= min_share, (
        f"{name} spent only {share:.3f} of the campaign tail on {env.best!r} "
        f"(p={env.probs[env.best]}); uniform selection would give "
        f"{uniform_baseline(env, ROUNDS):.3f}"
    )


@pytest.mark.parametrize("name", sorted(RELIABLE))
def test_regret_is_sublinear(name):
    """Cumulative regret grows slower than linearly -- the bandit property.

    A scheduler that never learns pulls a constant-suboptimality arm forever
    and gives slope 1.0. Anything meaningfully below that is learning.
    """
    factory, _, max_slope = RELIABLE[name]
    env = StationaryBernoulli.build()
    c = run(factory(FIXED_SEED), env, seed=FIXED_SEED, rounds=ROUNDS)

    slope = c.regret_slope()
    assert slope < max_slope, f"{name} regret slope {slope:.2f} is not sublinear enough"


#: Random-seed floor on the best + runner-up tail share: twice what uniform
#: selection gives those two arms (2/12 -> 0.333).
PAIR_FLOOR_X_UNIFORM = 2.0


@pytest.mark.parametrize("name", sorted(RELIABLE))
def test_converges_on_random_seed(name, random_seed):
    """Weak invariant on a genuinely random seed -- coverage, not statistics.

    Deliberately *not* the strict threshold above. The best arm (p = 0.30)
    can draw a bad early sample and end below the runner-up (p = 0.18);
    the bandit then exploits the runner-up. Measured over 1,003 random
    seeds, best-arm tail share fell below 3x uniform on 15 for AntColony and
    TsallisINF, 13 FPL, 6 ConsolidatedV2, 4 Hierarchical, 2 Consolidated, 1
    IDS (CI drew three of them in one run). FPL and AntColony never left
    (0.000 at 60k rounds) and TsallisINF had an estimator bug: fixed
    2026-12-11, now 3, 1 and 1, every one recovered by 20k rounds, as the
    other four's already were. A 6k-round campaign cannot tell slow from
    stuck, so the invariant is the one that survives: the tail stays on the
    best arm or the runner-up, never on a base-rate arm. Minimum best + runner-up share over those seeds: 0.583
    (RegretMatching); over 4,000 more, 0.557 RegretMatching, 0.403 EXP3IX.
    Uniform selection gives 0.167, so a scheduler that stopped learning
    still fails.
    """
    factory, _, _ = RELIABLE[name]
    env = StationaryBernoulli.build()
    c = run(factory(random_seed), env, seed=random_seed, rounds=ROUNDS)

    runner_up = env.arms[0]
    share = c.tail_share(env.best) + c.tail_share(runner_up)
    floor = PAIR_FLOOR_X_UNIFORM * 2 * uniform_baseline(env, ROUNDS)
    assert share >= floor, (
        f"{name} settled on a base-rate arm on seed 0x{random_seed:x}: "
        f"best + runner-up tail share {share:.3f} < {floor:.3f}"
    )


# ---------------------------------------------------------------------------
# Known defects, pinned rather than hidden
# ---------------------------------------------------------------------------


#: The seed CI drew (on 3.14, after #558) where epsilon-greedy locked in.
EPS_GREEDY_LOCK_IN_SEED = 0x1709FCB9F3B4145E

#: Fixed range holding exactly one epsilon-greedy lock-in (seed 3494).
EPS_GREEDY_PIN_SEEDS = range(3001, 4001)


def test_epsilon_greedy_lock_in_reproduces():
    """Plain epsilon-greedy can lock onto the runner-up. Pinned, not hidden.

    On this seed the best arm (p = 0.30) draws 28 successes in 156
    exploration pulls -- P(Bin(156, 0.3) <= 28) ~ 0.0004 -- so its sample
    mean (0.179) ends just under the runner-up's (p = 0.18, 0.180 over 4,257
    pulls). Greedy steps then always take the runner-up, and the best arm is
    resampled only by exploration: ~5% of rounds by the end, split 12 ways,
    too few to correct the estimate within ROUNDS. Textbook behaviour of the
    algorithm, not a coding error: sample-average Q and decayed epsilon are
    as documented in ``op_epsilon_greedy.py``.
    """
    env = StationaryBernoulli.build()
    runner_up = env.arms[0]
    sched = EpsilonGreedyScheduler()
    seed = EPS_GREEDY_LOCK_IN_SEED
    c = run(sched, env, seed=seed, rounds=ROUNDS)

    assert c.tail_share(env.best) < 3.0 * uniform_baseline(env, ROUNDS)
    assert c.tail_picks.most_common(1)[0][0] == runner_up
    assert sched.q_values[env.best] < sched.q_values[runner_up]
    # Lock-in, not a broken learner: the tail is still on the top two arms.
    assert c.tail_share(env.best) + c.tail_share(runner_up) >= 0.5


@pytest.mark.slow
def test_epsilon_greedy_lock_in_rate_is_pinned():
    """Count lock-ins over a fixed seed range; the honest form of the claim.

    Over 104,000 seeds (random and fixed) 10 locked in: ~1 in 10,000. Seeds
    1-4000 hold exactly one (3494), so 3001-4000 pins it at a quarter of the
    cost: 4,000 campaigns ran past the 300 s slow-test timeout under CI
    coverage. A changed list means the scheduler or the harness changed; if
    3494 leaves because epsilon-greedy got a real fix (optimistic init, a
    higher epsilon floor), move it back to the strict random-seed floor.
    """
    env = StationaryBernoulli.build()
    floor = 3.0 * uniform_baseline(env, ROUNDS)
    locked = [
        seed
        for seed in EPS_GREEDY_PIN_SEEDS
        if run(EpsilonGreedyScheduler(), env, seed=seed, rounds=ROUNDS).tail_share(env.best) < floor
    ]
    assert locked == [3494], f"epsilon-greedy lock-ins in 3001-4000 changed: {locked}"


@pytest.mark.slow
def test_cmaes_convergence_rate_is_pinned():
    """CMA-ES converges on some seeds and not others. Pin the rate.

    Not an xfail: the outcome is bimodal, so a single-seed xfail would XPASS
    or fail depending on which seed it happened to draw. Counting is the
    honest form of the assertion -- the same reason the harness counts both
    outcomes of its own generator rather than trusting one run.

    The six numerical errors are fixed and it does reach ~0.95 on good seeds
    given ~100k executions, but CMA-ES is a continuous black-box optimizer
    being asked to optimize a 12-dimensional categorical distribution from
    Bernoulli feedback: each generation spends ``generation_size`` executions
    to buy one very noisy ranking of ``pop_size`` near-identical candidates.
    Left as-is rather than tuned until this file goes green -- the constants
    that would do it are not derived from anything.
    """
    env = StationaryBernoulli.build()
    converged = sum(
        run(CMAESScheduler(rng=RandPool(seed)), env, seed=seed, rounds=ROUNDS).tail_share(env.best)
        >= 0.5
        for seed in range(1, 41)
    )
    assert converged <= 12, (
        f"CMA-ES converged on {converged}/40 seeds, above the documented band. "
        "If this is a real improvement, tighten or replace this test and "
        "consider promoting CMAES to RELIABLE."
    )


def test_cmaes_no_longer_diverges():
    """The actual bug was divergence, and that part is fixed.

    Before: sigma ran from 0.3 to ~72 and the mean vector to ~1e14, at which
    point the softmax is a hard one-hot and the scheduler is committed to an
    arbitrary operator forever -- scoring *worse* than uniform selection
    because it was reliably wrong rather than merely uninformed.
    """
    env = StationaryBernoulli.build()
    sched = CMAESScheduler(rng=RandPool(FIXED_SEED))
    c = run(sched, env, seed=FIXED_SEED, rounds=20_000)

    assert sched.sigma_min <= sched._sigma <= sched.sigma_max
    assert max(abs(float(x)) for x in sched._mean) <= sched.logit_clip
    # No longer systematically worse than ignoring feedback entirely.
    assert c.tail_share(env.best) >= 0.5 * uniform_baseline(env, 20_000)


def test_mopt_identifies_the_best_arm():
    """MOpt allocates proportionally to efficiency; assert that, not argmax.

    The efficiency attractor is normalized reward rate, so the best arm's
    share is bounded near ``p_best / sum(p)`` ~ 0.31 by construction -- the
    same soft-allocation design point as ReplicatorScheduler. Asserting a
    UCB-style 0.9 here would be asserting that MOpt is a different algorithm.

    Before the fixes this was 0.080 against a 0.083 uniform baseline, with the
    most-selected arm being whichever operator ``init_arm`` happened to
    register first.
    """
    env = StationaryBernoulli.build()
    c = run(MOptScheduler(), env, seed=FIXED_SEED, rounds=ROUNDS)

    assert c.tail_picks.most_common(1)[0][0] == env.best
    assert c.tail_share(env.best) >= 3.0 * uniform_baseline(env, ROUNDS)


def test_mopt_swarm_is_not_degenerate():
    """Guard the three structural defects that made PSO a no-op.

    Each of these passed silently before, and each on its own is enough to
    reduce the scheduler to uniform sampling.
    """
    env = StationaryBernoulli.build()
    sched = MOptScheduler()
    run(sched, env, seed=FIXED_SEED, rounds=ROUNDS)

    positions = [tuple(p.pos) for p in sched.particles]
    assert len(set(positions)) > 1, "particles are identical -- PSO cannot generate a gradient"
    assert any(any(v != 0.0 for v in p.vel) for p in sched.particles), "swarm never moved"
    assert sum(1 for p in sched.particles if p.fitness > 0.0) >= 2, (
        "particle fitnesses collapsed to a single survivor"
    )


def test_replicator_identifies_best_arm_but_concentrates_weakly():
    """Replicator is slow, not broken -- assert what it actually guarantees.

    It reaches the correct ``dominant_operator()`` and beats uniform by ~4.7x,
    plateauing near 0.46 population share rather than fully concentrating.
    That is a defensible design point (the scale-aware mutation_rate/n floor
    keeps 12 exploration shares alive), so it is asserted as-is rather than
    xfailed. It needs the full 20k rounds: with window_size=200 it only gets
    30 replicator updates in 6k.
    """
    env = StationaryBernoulli.build()
    sched = ReplicatorScheduler()
    c = run(sched, env, seed=FIXED_SEED, rounds=20_000)

    assert sched.dominant_operator() == env.best
    assert sched.is_converged()
    assert c.tail_share(env.best) >= 4.0 * uniform_baseline(env, 20_000)


@pytest.mark.slow
def test_gpucb_no_longer_starves_the_best_arm():
    """Was 42/100 seeds. The bound now has a count term.

    ``mean + beta * max(stddev, 1e-6)`` gave an all-zero arm a score of 2e-6
    forever: zero mean *and* zero empirical stddev read as certainty rather
    than as absence of evidence. ``mean + beta * sqrt(2 log t / n)`` is UCB1,
    where the width is governed by how little the arm has been sampled.
    """
    env = StationaryBernoulli.build()
    failures = sum(
        run(GPUCBScheduler(), env, seed=seed, rounds=ROUNDS).tail_share(env.best) < 0.5
        for seed in range(1, 61)
    )
    assert failures == 0, f"GP-UCB starved the best arm on {failures}/60 seeds"


@pytest.mark.slow
def test_hierarchical_category_starvation_is_rare():
    """Was ~1.5% of seeds (3/200); now ~0.25% (1/400).

    The top-level Thompson sample over categories could drive the posterior of
    the category holding the best operator to ~0.02 before the bottom level
    ever saw it. Capping ``alpha + beta`` preserves the posterior mean while
    stopping its variance from shrinking, so a wrong early verdict stays
    revisable. Not zero, so the strict thresholds still run only at the fixed
    seed.
    """
    env = StationaryBernoulli.build()
    failures = sum(
        run(HierarchicalBanditScheduler(), env, seed=seed, rounds=ROUNDS).tail_share(env.best) < 0.5
        for seed in range(1, 201)
    )
    assert failures <= 2, (
        f"Hierarchical starved the best category on {failures}/200 seeds (documented: ~0-1)"
    )


# ---------------------------------------------------------------------------
# Non-stationary: the regime fuzzing actually runs in
# ---------------------------------------------------------------------------

#: Measured tail share on the *new* best arm after the old best decays, at
#: FIXED_SEED over 20k rounds with the switch at 10k. Four schedulers now
#: recover; Hierarchical recovers essentially completely (0.994) after the
#: pseudocount cap, having been at 0.139 before it. Asserted as a floor with margin, because "which schedulers
#: survive coverage saturation" is the property that matters in a real
#: campaign and it should not silently regress.
RECOVERS = {
    "ContextualLinUCB": (lambda: ContextualLinUCBScheduler(dim=4), 0.35),
    "Exp3": (Exp3Scheduler, 0.30),
    "GPUCB": (GPUCBScheduler, 0.35),
    "Hierarchical": (HierarchicalBanditScheduler, 0.90),
    # Minimum over 20 seeds 0.946: the same pseudocount cap as Hierarchical,
    # without its category-first starvation.
    "Consolidated": (lambda: ConsolidatedV1Scheduler(rng=RandPool(FIXED_SEED)), 0.90),
    # Minimum over 20 seeds 0.984 (v1: 0.946).
    "ConsolidatedV2": (lambda: ConsolidatedV2Scheduler(rng=RandPool(FIXED_SEED)), 0.95),
    # The three schedulers built for this regime. Floors sit below the
    # observed minimum over 20 seeds at 20k rounds: D-UCB 0.739,
    # SW-UCB 0.806, CUCB 0.910.
    "DUCB": (lambda: DUCBScheduler(rng=RandPool(FIXED_SEED)), 0.60),
    "SWUCB": (lambda: SWUCBScheduler(rng=RandPool(FIXED_SEED)), 0.65),
    "CUCB": (lambda: CUCBScheduler(rng=RandPool(FIXED_SEED)), 0.80),
    # Learned per-arm drift. Minimum over 12 seeds 0.946; FIXED_SEED 0.984.
    "KalmanTS": (lambda: KalmanTSScheduler(rng=RandPool(FIXED_SEED)), 0.85),
    # Mean-preserving discount. Over 4 seeds: min 0.913.
    "GammaPoisson": (lambda: GammaPoissonScheduler(rng=RandPool(FIXED_SEED)), 0.85),
    # The mix floor keeps a dead arm's replacement reachable. Over 12 seeds:
    # min 0.928, median 0.934; FIXED_SEED 0.939.
    "Automaton": (lambda: LearningAutomatonScheduler(rng=RandPool(FIXED_SEED)), 0.85),
    # Gradient (STUCK below) plus success-clocked forgetting. Over 20 seeds:
    # min 0.946; FIXED_SEED 0.955.
    "Reactive": (lambda: ReactiveGradientScheduler(rng=RandPool(FIXED_SEED)), 0.85),
    # Noise/lag-solved memory. Over 12 seeds: min 0.789 (D-UCB 0.701).
    "AutoDUCB": (lambda: AutoDUCBScheduler(rng=RandPool(FIXED_SEED)), 0.65),
    # Per-arm Lepski readout. Over 12 seeds: min 0.991.
    "MSUCB": (lambda: MultiScaleUCBScheduler(rng=RandPool(FIXED_SEED)), 0.90),
    # Scale band, then operator. Over 12 seeds: min 0.997.
    "ScaleUCB": (lambda: ScaleUCBScheduler(rng=RandPool(FIXED_SEED)), 0.90),
}


#: Stationary tail share for the recency-weighted family, asserted on its own
#: rather than through :data:`RELIABLE`.
#:
#: They are excluded from RELIABLE's regret-slope bound deliberately. A
#: sliding window and a per-round discount both pay a *permanent* exploration
#: tax: an arm whose evidence ages out is re-opened, so per-round regret
#: plateaus instead of decaying and the log-log slope sits near or above 1.0
#: by construction (measured p95 over 100 seeds at ROUNDS: D-UCB 0.659,
#: SW-UCB 1.656, CUCB 0.894). That is the price of the recovery the RECOVERS
#: entries above assert, not a failure to converge -- the same runs put
#: 78-90% of tail pulls on the best arm. Bounding a slope that is linear by
#: design would assert nothing, so the share floor is asserted instead.
#:
#: Floors sit below the observed minimum over 100 seeds at ROUNDS:
#: D-UCB 0.892, SW-UCB 0.895, CUCB 0.779.
RECENCY_STATIONARY = {
    # Over 4 seeds: min 0.948.
    "GammaPoisson": (GammaPoissonScheduler, 0.90),
    "DUCB": (DUCBScheduler, 0.80),
    "SWUCB": (SWUCBScheduler, 0.80),
    "CUCB": (CUCBScheduler, 0.65),
    # Over 12 seeds: min 0.959, 0.997, 1.000.
    "AutoDUCB": (AutoDUCBScheduler, 0.85),
    "MSUCB": (MultiScaleUCBScheduler, 0.90),
    "ScaleUCB": (ScaleUCBScheduler, 0.90),
}


@pytest.mark.parametrize("name", sorted(RECENCY_STATIONARY))
def test_recency_family_converges_on_stationary(name):
    """Forgetting must not cost convergence when there is nothing to forget."""
    factory, floor = RECENCY_STATIONARY[name]
    env = StationaryBernoulli.build()
    c = run(factory(rng=RandPool(FIXED_SEED)), env, seed=FIXED_SEED, rounds=ROUNDS)

    assert c.tail_share(env.best) >= floor, (
        f"{name} spent only {c.tail_share(env.best):.3f} of its tail on the best arm"
    )
    assert c.tail_share(env.best) > uniform_baseline(env, ROUNDS), (
        f"{name} did no better than ignoring feedback entirely"
    )


#: Schedulers that stay locked on the dead arm for the whole second half.
#: A real limitation, not a test bug: both accumulate uniform sample averages
#: with no recency weighting, so evidence from before the decay never ages out.
#: GPUCB used to be the worst offender here (0.998 on the dead arm); the
#: count-based width lets it re-open an abandoned arm, and it has moved to
#: RECOVERS.
STUCK = {
    "EpsilonGreedy": EpsilonGreedyScheduler,
    "MonteCarlo": MonteCarloScheduler,
    # Gradient's uniform exploration floor (added to fix a worse failure --
    # see core/schedulers/op_gradient.py -- where the pre-fix version reached
    # tail_share 0.0 on the revived arm, i.e. no recovery at all) bounds
    # the *instantaneous* selection probability away from zero. It is not
    # a forgetting mechanism: nothing here discounts the confidence built
    # up before the decay, so recovery time scales with arm count and
    # pre-decay confidence and blows through this environment's
    # 10000-round recovery budget even at floor=0.5 (tail share on the
    # revived arm measured at 0.004-0.05 across floor in [0.02, 0.5], vs
    # Consolidated's ~0.97 on the same environment).
    "Gradient": GradientBanditScheduler,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(RECOVERS))
def test_recovers_after_best_arm_decays(name):
    factory, floor = RECOVERS[name]
    env = DecayingBest.build(switch_at=10_000)
    c = run(factory(), env, seed=FIXED_SEED, rounds=20_000)

    assert c.tail_share(env.best_late) >= floor, (
        f"{name} failed to re-converge on {env.best_late!r} after {env.best_early!r} decayed"
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(STUCK))
def test_stays_stuck_on_decayed_arm(name):
    """Pin the known-bad behaviour so a fix shows up as a failure here.

    Not an xfail: the assertion is that these schedulers *do* get stuck, which
    is information a campaign operator needs when choosing a scheduler.
    """
    env = DecayingBest.build(switch_at=10_000)
    c = run(STUCK[name](), env, seed=FIXED_SEED, rounds=20_000)

    assert c.tail_share(env.best_early) > c.tail_share(env.best_late), (
        f"{name} now prefers the live arm over the decayed one -- good news; move it to RECOVERS"
    )


# ---------------------------------------------------------------------------
# Rare yields: the regime real operators run in
# ---------------------------------------------------------------------------

#: Arm rates scaled to fuzzing-like yields (best 0.015, base 0.0025). At
#: n p ~ 1 per window a binomial count is Poisson, not normal (the law of
#: rare events), which is what GammaPoisson models and KalmanTS does not.
RARE_SCALE = 0.05

#: ~1/p_base rounds per arm: enough for any scheduler to see each arm succeed.
RARE_ROUNDS = 60_000


def _rare_env() -> StationaryBernoulli:
    return StationaryBernoulli.build(
        p_best=0.30 * RARE_SCALE, p_runner_up=0.18 * RARE_SCALE, p_base=0.05 * RARE_SCALE
    )


@pytest.mark.slow
def test_rare_yield_beats_gaussian():
    """Gamma posteriors find a 0.015-rate arm the Gaussian filter cannot.

    Over 4 seeds: GammaPoisson tail share min 0.863, KalmanTS max 0.461.
    KalmanTS's obs_floor (0.01) is 4x the base arms' Bernoulli variance.
    """
    env = _rare_env()
    gp = run(GammaPoissonScheduler(rng=RandPool(FIXED_SEED)), env, FIXED_SEED, RARE_ROUNDS)
    kf = run(KalmanTSScheduler(rng=RandPool(FIXED_SEED)), env, FIXED_SEED, RARE_ROUNDS)

    # Control: the environment is learnable at all, or the comparison is moot.
    assert kf.tail_share(env.best) > uniform_baseline(env, RARE_ROUNDS)
    assert gp.tail_share(env.best) >= 0.80
    assert gp.tail_share(env.best) > kf.tail_share(env.best)


# ---------------------------------------------------------------------------
# Harness self-checks
# ---------------------------------------------------------------------------


class TestHarnessCoverage:
    """The harness must be shown to exercise what it claims to.

    matklad's warning: a negative-space test whose generator never produces a
    valid case passes happily while testing nothing. The same applies to a
    bandit environment that never rewards anything, or one whose "best" arm is
    reachable by luck.
    """

    def test_both_outcomes_occur(self):
        env = StationaryBernoulli.build()
        c = run(EpsilonGreedyScheduler(), env, seed=FIXED_SEED, rounds=ROUNDS)
        assert c.successes > 100, "environment never rewarded anything"
        assert c.failures > 100, "environment never withheld a reward"

    def test_uniform_selection_does_not_pass(self):
        """A feedback-ignoring scheduler must fail the strict threshold.

        Without this, the thresholds could be satisfied by chance and the
        whole module would prove nothing.
        """

        class Ignorant:
            def init_arm(self, name):
                pass

            def select_op(self, ops):
                return random.choice(ops)

            def record(self, name, success, weight=1.0):
                pass

        env = StationaryBernoulli.build()
        c = run(Ignorant(), env, seed=FIXED_SEED, rounds=ROUNDS)

        assert c.tail_share(env.best) < 0.20
        assert c.regret_slope() > 0.95
        for _, min_share, _ in RELIABLE.values():
            assert c.tail_share(env.best) < min_share

    def test_arms_are_real_operator_names(self):
        """Synthetic names would silently disable two schedulers.

        Hierarchical ignores ``init_arm``/``record`` for names outside
        ``OPERATOR_CATEGORIES``, and GP-UCB builds its features from the same
        table. A harness using ``"op0".."op11"`` would still pass while
        testing a scheduler that had received no data at all.
        """
        from fuzzer_tool.core.operator_categories import OPERATOR_CATEGORIES

        known = {op for ops in OPERATOR_CATEGORIES.values() for op in ops}
        env = StationaryBernoulli.build()
        assert set(env.arms) <= known
        assert len({HierarchicalBanditScheduler()._op_to_cat[a] for a in env.arms}) >= 3

    def test_best_arm_shares_a_category_with_weak_arms(self):
        """Otherwise the hierarchy hands Hierarchical a free win at level one."""
        h = HierarchicalBanditScheduler()
        env = StationaryBernoulli.build()
        best_cat = h._op_to_cat[env.best]
        siblings = [a for a in env.arms if a != env.best and h._op_to_cat[a] == best_cat]
        assert siblings, "best arm is alone in its category"
        assert all(env.probs[s] < env.probs[env.best] for s in siblings)

    def test_every_exported_operator_scheduler_is_adaptable(self):
        """Adding a scheduler must not silently skip convergence testing.

        Seed schedulers are excluded: they schedule *seeds* (against a
        LineageTree, an edge matrix, a corpus), not operators, and need their
        own environment. They are identified by the package's own layout --
        ``seed_*`` modules against ``op_*`` -- rather than by a hand-kept name
        list: the list named two of the five and the test failed on the other
        three (Tang, SeedCanary, KruskalCount), so it was a check that had
        stopped checking. Anything not in a ``seed_*`` module is tested.
        """
        import fuzzer_tool.core.schedulers as pkg

        env = StationaryBernoulli.build()
        tested = 0
        for cls_name in pkg.__all__:
            cls = getattr(pkg, cls_name)
            if _is_seed_scheduler(cls):
                continue
            sched = (
                cls(dim=4) if cls_name in ("ContextualLinUCBScheduler", "C2UCBScheduler") else cls()
            )
            a = adapt(sched, env.arms)
            op = a.select()
            assert op in env.arms, f"{cls_name} returned {op!r}"
            a.update(op, True)
            tested += 1
        # A loop that skips everything passes; pin that it did not.
        assert tested >= _MIN_OPERATOR_SCHEDULERS

    def test_seed_scheduler_exclusion_is_exactly_the_seed_modules(self):
        """The exclusion must not swallow an operator scheduler.

        Falsification: every excluded export lives in a ``seed_*`` module and
        no ``op_*`` export is excluded. If someone files an operator scheduler
        under ``seed_*`` this fails rather than silently dropping it from
        convergence testing.
        """
        import fuzzer_tool.core.schedulers as pkg

        excluded = {n for n in pkg.__all__ if _is_seed_scheduler(getattr(pkg, n))}
        assert excluded, "no seed schedulers found -- the layout assumption broke"
        for n in pkg.__all__:
            module = getattr(pkg, n).__module__.rsplit(".", 1)[-1]
            assert module.startswith(("seed_", "op_")), f"{n} in {module}: neither seed nor op"
            assert (n in excluded) == module.startswith("seed_"), n


def _is_seed_scheduler(cls) -> bool:
    """True for exports living in a ``seed_*`` module (seed, not operator, schedulers)."""
    return cls.__module__.rsplit(".", 1)[-1].startswith("seed_")


# 30 operator schedulers were exported when this was written; a floor well
# under that still catches a loop that has started skipping everything.
_MIN_OPERATOR_SCHEDULERS = 25


class TestSchedulerSeedability:
    """Reproducibility properties the ``--seed`` CLI flag implicitly promises."""

    def test_every_scheduler_that_takes_an_rng_is_given_one(self):
        """``--seed`` must reach every scheduler, not most of them.

        This replaces a test that asserted CMA-ES was *not* reproducible and
        called it unique, on the premise that "every other scheduler draws
        from the module-level ``random``". That stopped being true at the
        Hard Rule 16 migration (8312b15), which moved all of them onto
        ``rng if rng is not None else RandPool()`` -- an unseeded pool whose
        private ``default_rng(None)`` takes OS entropy and which
        ``random.seed`` cannot reach. Nine construction sites in
        ``services/fuzzer.py`` were still leaving that fallback in place.

        Checked by parsing the construction sites rather than by sampling
        behaviour: a statistical check on an unseeded scheduler agrees with
        a seeded one often enough to pass.
        """
        import ast
        import inspect

        import fuzzer_tool.core.schedulers as pkg
        from fuzzer_tool.services import fuzzer as fz

        takes_rng = {
            name
            for name in pkg.__all__
            if "rng" in inspect.signature(getattr(pkg, name).__init__).parameters
        }
        assert takes_rng, "discovery guard: an empty set would pass vacuously"

        missing = []
        for node in ast.walk(ast.parse(inspect.getsource(fz))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id not in takes_rng:
                continue
            if not any(k.arg == "rng" for k in node.keywords) and not node.args:
                missing.append(node.func.id)

        assert not missing, (
            f"constructed without a pool, so --seed does not reach them: {sorted(set(missing))}"
        )

    def test_cmaes_is_reproducible_with_an_explicit_rng(self):
        env = StationaryBernoulli.build()
        a = run(CMAESScheduler(rng=RandPool(7)), env, seed=FIXED_SEED, rounds=400)
        b = run(CMAESScheduler(rng=RandPool(7)), env, seed=FIXED_SEED, rounds=400)
        assert a.picks == b.picks

    @pytest.mark.parametrize(
        "factory",
        [
            HierarchicalBanditScheduler,
            GPUCBScheduler,
        ],
        ids=lambda f: f.__name__,
    )
    def test_reproducible_across_hash_seeds(self, factory):
        """A fixed --seed must fix behaviour, whatever PYTHONHASHSEED is.

        The operator taxonomy maps categories to *sets*. Both of these
        schedulers used to iterate them directly, so the order of their
        random draws depended on hash randomization. With the RNG seed pinned
        at 92, Hierarchical's tail share on the best arm ranged from 0.001 to
        0.998 across hash seeds -- 4 of 26 starved the best arm completely --
        which means a crash found under hierarchical scheduling could not be
        replayed from the seed alone.

        Checked by running a subprocess under two different hash seeds rather
        than by inspecting the code, since new set iteration can appear
        anywhere on the selection path.
        """
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {str(_REPO_ROOT)!r})
            sys.path.insert(0, {str(_REPO_ROOT / "src")!r})
            from tests.support.bandit_env import StationaryBernoulli, run
            from fuzzer_tool.core.schedulers import {factory.__name__}
            env = StationaryBernoulli.build()
            c = run({factory.__name__}(), env, seed=92, rounds=1500)
            print(sorted(c.picks.items()))
        """)
        outs = []
        for hash_seed in ("0", "12345"):
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONHASHSEED": hash_seed},
                check=True,
            )
            outs.append(proc.stdout)
        assert outs[0] == outs[1], (
            f"{factory.__name__} behaviour depends on PYTHONHASHSEED -- "
            "something on the selection path iterates a set"
        )

    @pytest.mark.parametrize(
        "factory",
        [
            EpsilonGreedyScheduler,
            Exp3Scheduler,
            MonteCarloScheduler,
            MOptScheduler,
            ReplicatorScheduler,
            HierarchicalBanditScheduler,
        ],
        ids=lambda f: f.__name__,
    )
    def test_reproducible_from_global_seed(self, factory):
        env = StationaryBernoulli.build()
        a = run(factory(), env, seed=FIXED_SEED, rounds=1_000)
        b = run(factory(), env, seed=FIXED_SEED, rounds=1_000)
        assert a.picks == b.picks
