"""OpGeneticScheduler: genetic algorithm over operator plans.

The de Miquel 2020 port (survey handover_arc_solver_survey_2026-12-02.md
§4 P1): his ARC solver searched a DSL by a GA over op sequences with
diff-based fitness, 3 elites. The fuzzer twin evolves *plans* — short op
sequences — instead of single ops, because the ARC lineage keeps confirming
plan-level search beats op-level bandits when ops interact (icecuber's
composed depth-4 programs; Favole's co-evolution).

One plan is armed at a time; ``select_op`` pops its ops one per call::

    arm plan (flip, havoc)   -> select_op() x2 -> record() feeds the window
    plan exhausted            -> fitness = mean reward of its window
                                -> evolve: 2 children by fitness-proportional
                                   crossover + point mutation, 2 worst slots
                                   replaced, elites untouched
                                -> arm the next plan

Fitness is the windowed mean of the realized rewards the same ``record()``
fan-out feeds every other scheduler (unit_reward-clamped), so a plan's
score is the coverage-delta-per-op its rounds realized. Population and
plan sizes are bounded (Hard Rule 54); RNG strictly from RandPool (Hard
Rule 16).

Experimental, Elo-only: absent from ``_FALLBACK_PRECEDENCE`` like the rest
of the op_* family. Not persisted; a resumed run re-arms from a fresh
population.
"""

from __future__ import annotations

from typing import Any, cast

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers._reward import unit_reward

#: Plans in the population (Hard Rule 54 bound; survey default 64).
POP_SIZE = 64

#: Maximum ops per plan.
PLAN_MAX = 8

#: Plans whose slots crossover never targets (elitism; survey: top 4).
ELITE = 4

#: Point-mutation probability per child: replace one plan op.
MUTATE_P = 0.2

#: Fitness floor so roulette selection never sees all-zero weights.
FIT_FLOOR = 1e-6


class OpGeneticScheduler:
    """Elo-arbitrated ``op_genetic`` arm: evolve short op plans.

    Args:
        pop_size: Plans per population (must exceed ``elite``).
        plan_max: Ops per plan upper bound.
        elite: Top slots evolution never replaces.
        rng: Shared RandPool (Hard Rule 16).
    """

    supports_priors = False

    def __init__(
        self,
        pop_size: int = POP_SIZE,
        plan_max: int = PLAN_MAX,
        elite: int = ELITE,
        rng: RandPool | None = None,
    ) -> None:
        if rng is None:
            raise ValueError("OpGeneticScheduler requires a RandPool (Hard Rule 16)")
        if pop_size <= elite:
            raise ValueError("pop_size must exceed elite")
        if plan_max <= 0 or elite <= 0:
            raise ValueError("plan_max and elite must be positive")
        self._pop_size = pop_size
        self._plan_max = plan_max
        self._elite = elite
        self._rng = rng
        # Population slots: (plan tuple, fitness). One slot is armed below.
        self._population: list[tuple[tuple[str, ...], float]] = []
        self._generation = 0
        # Armed state: slot index, remaining ops, window accumulators.
        self._slot: int | None = None
        self._armed: list[str] | None = None
        self._fit_sum = 0.0
        self._fit_n = 0

    # ── Bandit interface ──────────────────────────────────────────────

    def init_arm(self, name: str) -> None:
        """No-op: plans are drawn from the live dispatch list, not the
        registry arms this call registers."""

    def select_op(self, ops: list[str]) -> str:
        """Pop the next op of the armed plan; retire+evolve+rearm on
        exhaustion."""
        if not ops:
            return ""
        if len(ops) == 1:
            return ops[0]
        if not self._population:
            self._init_population(ops)
            self._arm()

        op = self._pop_armed(ops)
        if op is None:
            # Plan exhausted (or unusable for this input): retire, evolve,
            # rearm from the population.
            self._retire()
            self._evolve(ops)
            self._arm()
            op = self._pop_armed(ops)
        if op is None:
            # The population shares no op with this dispatch (format
            # gating): arm a fresh plan drawn from it -- every op of a
            # fresh plan is in *ops*, so this terminates here.
            self._armed = list(self._random_plan(ops))
            self._slot = None
            op = self._pop_armed(ops)
        assert op is not None  # a fresh plan holds only ops from *ops*
        return op

    def record(self, name: str, success: bool, weight: float = 1.0) -> None:
        """Accumulate the armed plan's windowed fitness (on-policy: gated to
        its own rounds by the record fan-out)."""
        if self._armed is None:
            return
        self._fit_sum += unit_reward(success, weight)
        self._fit_n += 1

    def bandit_stats(self) -> dict[str, Any]:
        """Population snapshot: plans, their fitness, generation count."""
        return {
            "population": [plan for plan, _ in self._population],
            "fitness": [fit for _, fit in self._population],
            "generation": self._generation,
        }

    # ── GA mechanics ──────────────────────────────────────────────────

    def _init_population(self, ops: list[str]) -> None:
        """Generation 0: random plans drawn from the dispatch list."""
        for _ in range(self._pop_size):
            self._population.append((self._random_plan(ops), 0.0))

    def _random_plan(self, ops: list[str]) -> tuple[str, ...]:
        """A random plan: length in [1, plan_max], ops from *ops*."""
        n = self._rng.randint(1, self._plan_max)
        return tuple(cast(str, self._rng.choice(ops)) for _ in range(n))

    def _pop_armed(self, ops: list[str]) -> str | None:
        """Next armed-plan op present in *ops*; None when the plan is
        exhausted (or holds nothing this input can run)."""
        while self._armed:
            op = self._armed.pop(0)
            if op in ops:
                return op
        return None

    def _retire(self) -> None:
        """Write the armed plan's windowed fitness back into its slot."""
        fitness = self._fit_sum / self._fit_n if self._fit_n else 0.0
        if self._slot is not None:
            plan, _ = self._population[self._slot]
            self._population[self._slot] = (plan, fitness)
        self._generation += 1
        self._armed = None
        self._slot = None

    def _evolve(self, ops: list[str]) -> None:
        """Up to two children replace the lowest-fitness slots outside the
        top `elite`, which evolution never touches."""
        if len(self._population) < 2:
            return
        order = sorted(range(len(self._population)), key=lambda i: self._population[i][1])
        replaceable = order[: max(1, len(self._population) - self._elite)]
        n_children = min(2, len(replaceable))
        p1 = self._population[self._pick_parent()][0]
        p2 = self._population[self._pick_parent()][0]
        children = [self._mutate(self._crossover(p1, p2), ops) for _ in range(n_children)]
        for slot, child in zip(replaceable, children, strict=False):
            self._population[slot] = (child, 0.0)

    def _pick_parent(self) -> int:
        """Fitness-proportional roulette; returns a population slot index."""
        weights = [fit + FIT_FLOOR for _, fit in self._population]
        r = self._rng.random() * sum(weights)
        for i, w in enumerate(weights):
            r -= w
            if r <= 0.0:
                return i
        return len(weights) - 1

    def _crossover(self, p1: tuple[str, ...], p2: tuple[str, ...]) -> tuple[str, ...]:
        """Single-point crossover; falls back to the first parent when no
        interior cut exists (length-1 plans)."""
        hi = min(len(p1), len(p2), self._plan_max)
        if hi < 2:
            return p1
        cut = self._rng.randint(1, hi - 1)
        return (p1[:cut] + p2[cut:])[: self._plan_max]

    def _mutate(self, plan: tuple[str, ...], ops: list[str]) -> tuple[str, ...]:
        """Point mutation: replace one op with a dispatch-list op."""
        if self._rng.random() >= MUTATE_P or not plan:
            return plan
        idx = self._rng.randint(0, len(plan) - 1)
        return plan[:idx] + (cast(str, self._rng.choice(ops)),) + plan[idx + 1 :]

    def _arm(self) -> None:
        """Select a plan by fitness and load its ops as the armed queue."""
        self._slot = self._pick_parent()
        self._armed = list(self._population[self._slot][0])
        self._fit_sum = 0.0
        self._fit_n = 0
