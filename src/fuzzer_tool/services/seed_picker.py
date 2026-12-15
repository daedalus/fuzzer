"""Seed selection strategies.

Extracted from Fuzzer class (~lines 2232-2735). Contains:
- _pick_seed() — main entry point, dispatches to strategy
- _pick_markov_seed() — Markov chain generation
- _pick_pareto_only() — pure Pareto frontier selection
- _format_aware_seed() — format-specific seed generation
- _weighted_pick_seed() — weighted scoring with Pareto
- _compute_weights() — multi-signal seed scoring
- _pareto_front() — sliding-window Pareto dominance
- _pick_from_pareto_front() — frontier sampling
"""

import bisect as _bisect_mod
import functools
import itertools
import logging
import math
from collections import Counter

import numpy as np

from fuzzer_tool.core.analyzers.analyzer_recurrence import Recurrence
from fuzzer_tool.core.c11 import c11_bounds, c11_weight
from fuzzer_tool.core.cadence import bucket, due, phase_of
from fuzzer_tool.core.clock import clock_of
from fuzzer_tool.core.cost_ledger import effective_fuzz_count, seed_exec_time
from fuzzer_tool.core.coverage_noise import fake_novelty_factor
from fuzzer_tool.core.edge_clusters import count_distinct
from fuzzer_tool.core.edge_components import components as edge_components
from fuzzer_tool.core.edge_density import density_factors
from fuzzer_tool.core.job_scheduling import least_slack
from fuzzer_tool.core.marginal_cost import MarginalCostTracker
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.run_mode import Switch
from fuzzer_tool.core.schedulers.seed_drr import FAVORED_WEIGHT
from fuzzer_tool.core.schedulers.seed_fess import cell_better, fess_cell
from fuzzer_tool.core.validity import VALID_SEED_BONUS
from fuzzer_tool.core.zipf import TailLaw

log = logging.getLogger(__name__)

# ── Edge rarity thresholds (units: distinct corpus seeds covering an edge) ──
# An edge reached by at most this many seeds counts as rare. Matches the
# singleton+cold buckets that EdgeTracker.edge_rarity_stats() reports.
# Per-seed edge analyses (subsumption, hit-count diversity, Wasserstein,
# coverage proximity) cost ~O(edges) each in pure Python.  On a corpus wider
# than LAZY_WEIGHT_MIN_CORPUS a weight pass computes at most
# WEIGHT_FILL_PER_PASS of them; the rest use neutral multipliers until a later
# pass reaches them, so the first pick no longer stalls for the whole corpus.
LAZY_WEIGHT_MIN_CORPUS = 512
# Corpus change that forces a weight pass before the 200-exec interval:
# max(WEIGHT_GROWTH_MIN, WEIGHT_GROWTH_FRAC x corpus). A fixed +20 ran the
# O(corpus) pass every ~77 execs on a growing FFmpeg corpus (6% of fuzz_one).
WEIGHT_GROWTH_MIN = 20
WEIGHT_GROWTH_FRAC = 0.05
WEIGHT_FILL_PER_PASS = 32
_NEUTRAL_WEIGHTS = (1.0, 1.0, 1.0, 0.5)
RARE_EDGE_OWNERS = 3
# Pareto front: maximal points among the newest seeds.
PARETO_WINDOW = 100
# Multiplier on log2(1 + rare_count) for the rare-edge energy bonus.
RARE_EDGE_GAIN = 0.5
# Mean owners per edge above which a seed's coverage is considered crowded.
CROWDED_EDGE_OWNERS = 10.0
# 'branch' arm weight floor: a zero-energy seed keeps a sliver of the roulette.
_BRANCH_FLOOR = 1e-4

# ── Saturation gate ────────────────────────────────────────────────────────
# Above this estimated sample coverage the per-seed discovery analyses
# (subsumption, hit-count diversity, Wasserstein, coverage proximity) are
# replaced by neutral multipliers, on the theory that a fully characterised
# corpus does not need them.
SATURATION_GATE = 0.99
# Executions after which the cached saturation estimate is recomputed even if
# no new edge has arrived. The only other invalidation is the discovery of a
# new edge, which is precisely what the gate suppresses signal for.
SATURATION_REFRESH_EXECS = 2000
# Executions without new coverage after which the gate is forced off. Chao2
# reports saturation 1.0 for ANY plateau -- a closed universe and a stalled
# run are indistinguishable to it -- so past this point the estimate has
# stopped carrying information and the full analysis comes back.
SATURATION_STALL_EXECS = 20000
# Maximum executions the gate may stay continuously engaged, and the minimum
# it must stay released afterwards before it is allowed to re-engage.
#
# The gate sits on a POSITIVE feedback path: engaged, it replaces the very
# analyses that steer the picker toward new coverage with neutral
# multipliers, and without new coverage the Chao2 estimate keeps reporting
# saturation -- so engaging makes the condition for engaging more likely.
# Ordinary hysteresis (release below engage) does not help a loop with that
# sign; it makes the engaged state stickier, which is the wrong direction.
# What bounds a positive-feedback relay is a limit on its on-time: a forced
# release caps the duty cycle regardless of loop gain. The minimum off-time
# is the other half and is not optional -- without it the next refresh sees
# a barely-moved estimate and re-engages immediately, so the forced release
# buys nothing. Together they guarantee the discovery analyses run for at
# least SATURATION_MIN_UNGATED_EXECS out of every
# SATURATION_MAX_GATED_EXECS + SATURATION_MIN_UNGATED_EXECS, whatever the
# estimate says.
SATURATION_MAX_GATED_EXECS = 5000
SATURATION_MIN_UNGATED_EXECS = 1000
# Zipf veto: Chao2 is a lower bound under a power-law tail, so "saturated"
# is not trusted while the tail is Zipf and the Heaps elasticity
# d(log edges)/d(log execs) is at least this (0.05: doubling execs still
# adds ~3.5% edges), with a fit at least this tight.
ZIPF_GROWTH_BETA = 0.05
ZIPF_GROWTH_R2 = 0.9

# _seed_strategy for a seed handed over by a target-arena matching arm
# (gale_shapley, auction). Never in _seed_strategy_pool, so the seed arena plays no match for it.
TARGET_MATCH = "target_match"

# _seed_strategy for a seed from the IJON maximization queue (--ijon, paper
# §IV-A4). Like TARGET_MATCH, outside the seed arena.
IJON_MAXMAP = "ijon_maxmap"

# OS / network seed arms (core/schedulers/seed_<name>.py): Elo name -> the
# fuzzer attribute holding it, and the per-pick signals its select_seed takes
# after the key list (see _pick_os_seed). Arms absent here take none.
#: _pass_xtarget outside a weight pass (None is a computed 'no gap').
_XT_UNSET = object()

_OS_SEED_ARMS = {
    "consolidated": "_seed_consolidated",
    "mlfq": "_seed_mlfq",
    "stride": "_seed_stride",
    "eevdf": "_seed_eevdf",
    "bfq": "_seed_bfq",
    "sfq": "_seed_sfq",
    "codel": "_seed_codel",
    "aimd": "_seed_aimd",
    "p2c": "_seed_p2c",
    "newest": "_seed_newest",
    "frontier": "_seed_frontier",
    "dpp": "_seed_dpp",
    "gram": "_seed_gram",
    "lottery": "_seed_lottery",
    "fess": "_seed_fess",
}
# Fallback chain of _pick_unarbitrated, in priority order: (gating fuzzer
# attribute, picker method, OS arm name or None). An arm whose attribute is
# None declines without side effects, so only armed ones are called.
_FALLBACK_ARMS = (
    ("_entropy_kl", "_pick_entropy_kl_seed", None),
    ("_entropy_zscore", "_pick_entropy_zscore_seed", None),
    ("_entropy_deviation", "_pick_entropy_deviation_seed", None),
    ("_entropic_seed", "_pick_entropic_seed", None),
    ("_good_turing_seed", "_pick_good_turing_seed", None),
    ("_entropy_gradient", "_pick_entropy_gradient_seed", None),
    ("_entropy_loo", "_pick_entropy_loo_seed", None),
    ("_content_novelty", "_pick_content_novelty_seed", None),
    ("_seed_residual", "_pick_residual_seed", None),
    ("_seed_strata", "_pick_strata_seed", None),
    *((attr, "_pick_os_seed", name) for name, attr in _OS_SEED_ARMS.items()),
    ("_seed_drr", "_pick_seed_drr_seed", None),
    ("_seed_round_robin", "_pick_seed_round_robin_seed", None),
    ("_seed_uniform", "_pick_seed_uniform_seed", None),
    ("_seed_diverse", "_pick_seed_diverse_seed", None),
)
_FALLBACK_ATTRS = tuple(attr for attr, _m, _n in _FALLBACK_ARMS)

_OS_SEED_SIGNALS = {
    "stride": ("weight", "cost"),
    "eevdf": ("cost", "weight"),
    "bfq": ("weight",),
    "sfq": ("flow",),
    "consolidated": ("cost", "weight", "flow"),
    "lottery": ("weight", "cost", "group", "flow"),
    "fess": ("cell",),
}

# Currency label of a seed the last component pass had not seen yet, so a fresh
# seed is its own currency until the next pass (SeedLotteryScheduler).
FRESH_GROUP = -1
# Component pass is redone when the corpus moved by more than this fraction, or
# after this many execs, whichever comes first. One pass is O(total incidence).
COMPONENT_DRIFT = 0.1
COMPONENT_REFRESH_EXECS = 5000

# ── Invasion percolation operator selection (percolation handover Module 4) ─
# Resistance at or above which an operator counts as stuck: success_rate <=
# 1/INVASION_STUCK_THRESHOLD, i.e. 10% here. Chosen to match the existing
# stall-recovery posture elsewhere in the fuzzer (a handful of tries per
# operator before giving up on it), not derived from data.
INVASION_STUCK_THRESHOLD = 10.0


def _cdf_pick(population: list, weights: list[float], store: dict, slot: str, rng):
    """``rng.weighted_choice(population, weights)`` with a cached CDF.

    ``weighted_choice`` rebuilds ``list(accumulate(weights))`` on every call.
    That prefix sum is O(len(population)) and it is the same vector every
    time: ``weighted_pick_seed`` already holds the weight list fixed for 200
    execs or until the corpus grows by 20 seeds. Sampling only needs the
    prefix sum, and the prefix sum only changes when the weights do, so it
    belongs with the weights rather than with the draw.

    ``store`` maps ``slot`` to ``(weights_ref, cum, total)``. The cache is
    validated by object identity against the weight list itself, and the
    reference is held here, so an ``is`` test cannot be fooled by a recycled
    id: a new weight vector is a new list, and a new list misses.

    Draw equivalence is exact rather than statistical. This mirrors
    ``RandPool.weighted_choice`` term for term -- the same
    ``itertools.accumulate`` (so the same floating-point prefix sums), the
    same ``random() * total`` scaling, the same ``hi = n - 1`` clamp against
    overshoot -- and consumes exactly one ``random()`` per pick, as
    ``weighted_choice`` does. Under a fixed ``--seed`` the sequence of
    selected seeds is therefore unchanged, which is the property the
    reproducibility tests rest on.

    The three degenerate inputs raise here rather than being handed back to
    the pool. This used to defer to ``random.choices``, which raised
    ValueError for all three; ``RandPool.weighted_choice`` does not -- a
    zero or non-finite total walks ``bisect_right`` off the end of the
    prefix sum (IndexError), and a length mismatch raised a bare
    IndexError or silently picked a wrong index (it raises ValueError
    since 2026-11-12, with its own message). Deferring would therefore have converted a loud caller-visible error
    into a wrong seed pick, so the checks and CPython's exact messages
    live here, in CPython's order (non-positive before non-finite, so
    ``-inf`` still reports as non-positive).
    """
    n = len(population)
    if n == 0:
        # Same IndexError the pool raises for an empty population.
        return rng.weighted_choice(population, weights)
    if len(weights) != n:
        raise ValueError("The number of weights does not match the population")
    entry = store.get(slot)
    if entry is None or entry[0] is not weights:
        cum = list(itertools.accumulate(weights))
        total = cum[-1] + 0.0
        if total <= 0.0:
            raise ValueError("Total of weights must be greater than zero")
        if not math.isfinite(total):
            raise ValueError("Total of weights must be finite")
        entry = (weights, cum, total)
        store[slot] = entry
    _w, cum, total = entry
    return population[_bisect_mod.bisect(cum, rng.random() * total, 0, n - 1)]


def _resistance(successes: float, failures: float) -> float:
    """Inverse success rate for one operator arm.

    An arm with no observations (successes == failures == 0) has no
    resistance estimate at all. Treating it as maximally attractive (0
    resistance, the lowest possible) means invasion tries unknown operators
    before writing them off -- the same optimism-under-uncertainty the UCB
    schedulers use elsewhere (core/schedulers/*ucb.py), applied here instead
    of a separate confidence-bound term.
    """
    total = successes + failures
    if total <= 0:
        return 0.0
    success_rate = successes / total
    if success_rate <= 0.0:
        return float("inf")
    return 1.0 / success_rate


def invasion_select(
    operator_stats: dict[str, tuple[float, float]],
    frontier_edges: set[int] | None = None,
    resistance_threshold: float = INVASION_STUCK_THRESHOLD,
    flux_map: dict[str, float] | None = None,
) -> str | None:
    """Select the operator with lowest resistance on the current frontier.

    Percolation handover Module 4: invasion percolation grows a cluster by
    always adding the bond with the lowest resistance -- greedy, no
    backtracking. Applied to operator selection: always pick the operator
    whose resistance (inverse observed success rate) is lowest. When every
    operator's resistance is at or above ``resistance_threshold``, the
    cluster is stuck -- the caller should trigger a reseed or strategy
    switch instead of continuing to invade.

    Args:
        operator_stats: name -> (successes, failures), the shape every
            scheduler's ``bandit_stats()`` returns (e.g.
            ``core/schedulers/op_monte_carlo.py``'s ``bandit_stats()``).
        frontier_edges: the coverage discovery frontier (see
            ``EdgeTracker.compute_coverage_proximity``) this selection is
            being made for. Only used to short-circuit: passing an empty
            (but non-``None``) collection means there is nothing left to
            invade on this frontier, regardless of operator stats.
        resistance_threshold: resistance at or above which an operator
            counts as stuck on this frontier.
        flux_map: optional name -> predicted flux from
            ``core/navier_stokes.ContinuumField.flux_map()``.  The continuum
            generalisation of the discrete rule: rank by highest predicted
            flux instead of lowest raw resistance.  Entries absent from
            ``operator_stats`` are ignored, so a stale map can never return
            an operator the caller did not offer.

    Returns:
        The selected operator name, or ``None`` when ``operator_stats`` is
        empty, ``frontier_edges`` is an empty collection, or every operator
        is stuck.

    The stuck test is *always* the resistance predicate, in both modes.
    Flux decides which arm wins; it never decides whether the cluster is
    stuck, so the Elo ballot sees exactly the same "give up" contract with
    the continuum path on or off.
    """
    if not operator_stats:
        return None
    if frontier_edges is not None and not frontier_edges:
        return None

    best_op = _rank_by_flux(operator_stats, flux_map) or _rank_by_resistance(operator_stats)
    if best_op is None:
        return None

    successes, failures = operator_stats[best_op]
    if _resistance(successes, failures) >= resistance_threshold:
        return None  # every operator stuck

    return best_op


def _rank_by_resistance(operator_stats: dict[str, tuple[float, float]]) -> str | None:
    """Lowest inverse success rate; sorted() keys give a deterministic tie-break."""
    best_op: str | None = None
    best: float | None = None
    for op in sorted(operator_stats):
        resistance = _resistance(*operator_stats[op])
        if best is None or resistance < best:
            best_op, best = op, resistance

    return best_op


def _rank_by_flux(
    operator_stats: dict[str, tuple[float, float]],
    flux_map: dict[str, float] | None,
) -> str | None:
    """Highest predicted flux among offered operators; None when unusable."""
    if not flux_map:
        return None

    best_op: str | None = None
    best: float | None = None
    for op in sorted(operator_stats):
        value = flux_map.get(op)
        if value is None:
            continue
        if best is None or value > best:
            best_op, best = op, value

    return best_op


def weight_growth_due(last: int, now: int) -> bool:
    """Whether the corpus moved enough since the last weight pass (either way).

    e.g. last=1000: 20 new seeds wait for the interval, 50 recompute.
    """
    return abs(now - last) >= max(WEIGHT_GROWTH_MIN, int(last * WEIGHT_GROWTH_FRAC))


class _EdgeVectors:
    """Per-seed edge sets as dense index arrays, for one weight pass.

    ``_weight_edge_penalties`` reduces each seed's edge set against two
    per-edge tables -- owner counts and the recent-pick window -- and did it
    as a Python loop over the set. On FFmpeg a seed carries thousands of
    context-sensitive edges, so one ``_compute_weights`` pass over a corpus of
    1,500 walked ~10M dict lookups; it was the largest single cost per
    execution in a long-input campaign (14ms of 40ms).

    Here every edge id gets a dense index the first time a seed set holding
    it is seen, each set is converted to an index array once (sets only ever
    grow in place, so ``(object, len)`` identifies its contents), and a pass
    reduces each seed with three numpy gathers. The integer results are
    exactly the loop's: sums of the same integers.
    """

    def __init__(self) -> None:
        self._index: dict[int, int] = {}
        self._ids: list[int] = []
        # id(set) -> (set, len, indices). The set is held so its id cannot be
        # reused by another object while the entry lives.
        self._arrays: dict[int, tuple[set[int], int, np.ndarray]] = {}
        self.owners: np.ndarray | None = None
        self.recent: np.ndarray | None = None
        self.classes: np.ndarray | None = None  # class index per edge (--edge-clusters)
        self._owners_src = None  # owner dict self.owners was read from
        self._rare_by_set: dict[int, int] = {}  # id(set) -> rare classes, one pass
        self._rare = self._rare_edges
        # id(set) -> (set, len, stats) for the last prepare's seed sets.
        self._stats_by_set: dict[int, tuple[set[int], int, tuple[int, int, int]]] = {}

    def indices(self, edges: set[int]) -> np.ndarray:
        entry = self._arrays.get(id(edges))
        if entry is not None and entry[0] is edges and entry[1] == len(edges):
            return entry[2]
        index = self._index
        ids = self._ids
        # fromiter with a -1 default: ~2.5% faster on re-indexed sets (known ids).
        n = len(edges)
        out = np.fromiter(map(index.get, edges, itertools.repeat(-1)), dtype=np.int64, count=n)
        missing = np.flatnonzero(out < 0)
        if missing.size:
            # New ids get the next dense indices, in set order.
            order = list(edges)
            fresh = [order[k] for k in missing.tolist()]
            base = len(ids)
            index.update(zip(fresh, range(base, base + len(fresh)), strict=True))
            ids.extend(fresh)
            out[missing] = np.arange(base, base + len(fresh))
        self._arrays[id(edges)] = (edges, len(edges), out)
        return out

    def __len__(self) -> int:
        return len(self._ids)

    def id_array(self) -> np.ndarray:
        """Edge id per dense index (int64)."""
        return np.array(self._ids, dtype=np.int64)

    def retain(self, sets: list[set[int]]) -> None:
        """Drop cached arrays of sets not in *sets* (pruned seeds)."""
        live = {id(s) for s in sets}
        self._arrays = {k: v for k, v in self._arrays.items() if k in live}

    def prepare(
        self, seed_sets: list[set[int]], owners, recent_sets, clusters=None, changes=None
    ) -> None:
        """Index every set this pass reads, then build the per-edge tables.

        With *clusters* (core/edge_clusters.py) the rare count is per class.
        *changes* (``EdgeTracker.drain_owner_changes``) names the ids whose
        owner count moved since the last pass; None re-reads every count.
        """
        live: dict[int, tuple[set[int], int, np.ndarray]] = {}
        for edges in seed_sets:
            self.indices(edges)
            live[id(edges)] = self._arrays[id(edges)]
        recent_idx = []
        for edges in recent_sets or ():
            recent_idx.append(self.indices(edges))
            live[id(edges)] = self._arrays[id(edges)]
        # Drop arrays for sets no longer in the corpus or the window.
        self._arrays = live
        self._gather_owners(owners, changes)
        if recent_idx:
            self.recent = np.bincount(np.concatenate(recent_idx), minlength=len(self._ids))
        else:
            self.recent = None
        if clusters is None:
            self.classes, self._rare = None, self._rare_edges
        else:
            self.classes = clusters.class_index(np.array(self._ids, dtype=np.int64))
            self._rare_by_set = self._count_rare_classes(seed_sets)
            self._rare = self._rare_classes
        self._stats_by_set = self._batch_stats(seed_sets)

    def _batch_stats(self, seed_sets: list[set[int]]) -> dict:
        """``stats`` for every pass set from one gather (was 3 per set).

        Segment sums over the concatenated index arrays: the same integers
        the per-set sums give. Sets are non-empty (``prepare`` callers drop
        empty ones), which ``reduceat`` needs.
        """
        sets = [s for s in seed_sets if s]
        if not sets:
            return {}
        idx = [self._arrays[id(s)][2] for s in sets]
        lens = np.fromiter(map(len, idx), dtype=np.int64, count=len(idx))
        starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
        flat = np.concatenate(idx)

        n = self.owners[flat]
        totals = np.add.reduceat(n, starts).tolist()
        if self.recent is None:
            overlaps = [0] * len(sets)
        else:
            overlaps = np.add.reduceat(self.recent[flat], starts).tolist()
        if self.classes is None:
            rares = np.add.reduceat(n <= RARE_EDGE_OWNERS, starts, dtype=np.int64).tolist()
        else:
            rares = [self._rare_by_set[id(s)] for s in sets]

        rows = zip(sets, rares, totals, overlaps, strict=True)
        return {id(s): (s, len(s), (r, t, o)) for s, r, t, o in rows}

    def _gather_owners(self, owners, changes) -> None:
        # Owner count per dense index. Incremental when the same dict was
        # read last pass: ids indexed since, plus the changed ones (88k
        # lookups were ~19 ms of a ~100 ms pass at 9.4k ffmpeg seeds).
        get, ids, old = owners.get, self._ids, self.owners
        if changes is None or old is None or owners is not self._owners_src:
            self._owners_src = owners
            self.owners = np.fromiter(
                map(get, ids, itertools.repeat(0)), dtype=np.int64, count=len(ids)
            )
            return

        tail = ids[old.size :]
        arr = np.concatenate((old, np.fromiter(map(get, tail, itertools.repeat(0)), np.int64)))
        index = self._index
        moved = [e for s in changes for e in s if e in index]
        if moved:
            pos = np.fromiter(map(index.__getitem__, moved), dtype=np.int64, count=len(moved))
            arr[pos] = np.fromiter(map(get, moved, itertools.repeat(0)), np.int64, len(moved))
        self.owners = arr

    def _count_rare_classes(self, seed_sets: list[set[int]]) -> dict[int, int]:
        """Rare classes per set for the whole pass: one unique over (set, class) pairs.

        Per-set np.unique cost 4x the per-edge pass (fuzzgoat 2.2 -> 8.6 ms).
        """
        if not seed_sets:
            return {}
        idx = [self._arrays[id(s)][2] for s in seed_sets]
        lens = np.fromiter(map(len, idx), dtype=np.int64, count=len(idx))
        flat = np.concatenate(idx)
        sid = np.repeat(np.arange(len(idx)), lens)
        cls = self.classes[flat]
        rare = self.owners[flat] <= RARE_EDGE_OWNERS
        known = rare & (cls >= 0)
        width = int(cls.max(initial=0)) + 1
        pairs = np.unique(sid[known] * width + cls[known])
        per_set = np.bincount(pairs // width, minlength=len(idx))
        per_set += np.bincount(sid[rare & (cls < 0)], minlength=len(idx))
        return {id(s): int(c) for s, c in zip(seed_sets, per_set.tolist(), strict=True)}

    def _rare_edges(self, edges: set[int], idx: np.ndarray, n: np.ndarray) -> int:
        return int(np.count_nonzero(n <= RARE_EDGE_OWNERS))

    def _rare_classes(self, edges: set[int], idx: np.ndarray, n: np.ndarray) -> int:
        cached = self._rare_by_set.get(id(edges))
        if cached is not None:
            return cached
        return count_distinct(self.classes[idx], n <= RARE_EDGE_OWNERS)

    def stats(self, edges: set[int]) -> tuple[int, int, int]:
        """``(rare_count, total_owners, overlap)`` for one seed's edge set."""
        hit = self._stats_by_set.get(id(edges))
        if hit is not None and hit[0] is edges and hit[1] == len(edges):
            return hit[2]
        idx = self.indices(edges)
        n = self.owners[idx]
        overlap = int(self.recent[idx].sum()) if self.recent is not None else 0
        return self._rare(edges, idx, n), int(n.sum()), overlap


class SeedPicker:
    """Manages seed selection strategies.

    Holds a reference to the Fuzzer instance for accessing shared state.
    """

    # Instances built without __init__ (tests) rebind arms on first pick.
    _armed_cache: tuple[tuple, list] | None = None
    # (corpus size, exec_count, key -> FESS cell, key map it covers) from the
    # last feature pass.
    _fess_memo: tuple[int, int, dict[str, tuple], dict] | None = None

    def __init__(self, fuzzer, seed=None):
        self.f = fuzzer
        # Dense per-seed edge arrays, kept across weight passes; the tables
        # for one pass live in _pass_vectors only while that pass runs.
        self._edge_vectors = _EdgeVectors()
        self._pass_vectors: _EdgeVectors | None = None
        # Cross-target (least-covered target, factor) for the running pass;
        # _XT_UNSET outside one. Same lifetime rule as _pass_vectors.
        self._pass_xtarget: tuple | None | object = _XT_UNSET
        # (corpus size, exec_count, key -> component) from the last component pass.
        self._group_memo: tuple[int, int, dict[str, int]] | None = None
        # (arm attribute values, armed pickers); see _armed().
        self._armed_cache: tuple[tuple, list] | None = None

        # Bound once here rather than read off the fuzzer per pick: the
        # katz/tang/aflgo arms below draw from it directly, and a picker
        # built against a partially-constructed fuzzer (tests, and the
        # `from_fuzzer` adapters) would otherwise have no pool at all.
        rng = getattr(fuzzer, "_rng", None) or RandPool(seed=seed)
        self._rng = rng

        # EcoFuzz's marginal-cost stopping signal (handover gap 1, candidate
        # #1 -- see docs/handover/handover_decision_game_theory_survey_2026-09-13.md
        # §1's "2026-09-14 update"). Snapshotted every _pick_ecofuzz_seed
        # call regardless of whether the penalty is enabled, same as
        # op_replicator.py's tracker, so it has history the moment a campaign
        # turns the penalty on mid-run.
        self._ecofuzz_mc_tracker = MarginalCostTracker()

    def _pick_seed_elo(self) -> bytes | None:
        """Pick seed via Elo-arbitrated strategy selection. Returns None if fallback needed.

        Seed strategies are rated under ``seed_<name>`` keys (pre-registered
        in fuzzer.py, persisted in elo.json); selection must pass the
        prefixed keys, then strip the prefix for downstream use.
        """
        f = self.f
        if not f._use_elo or not f._elo:
            return None
        available: list[str] = []
        self._elo_core_arms(f, available)
        self._elo_flag_arms(f, available)
        self._elo_entropy_arms(f, available)
        self._elo_gated_arms(f, available)

        # Expose the eligible pool so the fuzzer records Elo matches only against
        # strategies that were actually selectable (no phantom opponents) and so
        # the convergence report can show only what was really arbitrated.
        f._seed_strategy_pool = list(available)

        if not available:
            return None
        # Select with the seed_<name>-prefixed keys (the keyspace elo.json
        # rates); strip the prefix so _seed_strategy/_seed_strategy_pool/
        # strategy_map/the convergence report stay plain-consistent.
        if len(available) >= 2:
            selected = f._elo.select_strategy([f"seed_{s}" for s in available])
            strategy = selected[5:] if selected.startswith("seed_") else selected
        else:
            strategy = available[0]
        f._seed_strategy = strategy
        f._seed_strategies_used.add(strategy)

        return self._elo_dispatch(f, strategy)

    @staticmethod
    def _elo_core_arms(f, available: list[str]) -> None:
        """Append engine/strategy seed arms (ga .. markov), in Elo pool order."""
        ga, qea = f.ga, f.qea
        if ga:
            available.append("ga")
        if qea:
            available.append("qea")
        available.append("weighted")
        if getattr(f, "_mcts", None) is not None and getattr(f, "_lineage", None):
            available.append("mcts")
        if getattr(f, "_alphabeta", None) is not None and getattr(f, "_lineage", None):
            available.append("alphabeta")
        if f.corpus and f.seed_meta:
            available.append("pareto")
        if f._profile.format_signature:
            available.append("format")
        if getattr(f, "_use_bayesian", False) and f._seed_quality:
            available.append("bayesian")
        if getattr(f, "_use_gittins", False) and f._seed_quality:
            available.append("gittins")
        if f.markov_generate and f.markov_trained:
            available.append("markov")

    @staticmethod
    def _elo_flag_arms(f, available: list[str]) -> None:
        """Append flag/model-gated seed arms (boltzmann .. entropy_kl)."""
        if getattr(f, "_use_boltzmann", False):
            available.append("boltzmann")
        if getattr(f, "_use_ecofuzz", False):
            available.append("ecofuzz")
        if getattr(f, "_distance", None) is not None:
            available.append("aflgo")
        if getattr(f, "_katz_channel", None) is not None and f.corpus:
            available.append("katz")
            # Listed once it has targets: before, every energy is 0.
            if f._katz_channel.branch_ready:
                available.append("branch")
        if getattr(f, "_tang", None) is not None and f._tang.fitted and f.corpus:
            available.append("tang")
        if getattr(f, "_kruskal_count", None) is not None and f.corpus:
            available.append("kruskal_count")
        if getattr(f, "_entropy_kl", None) is not None and f.corpus:
            available.append("entropy_kl")

    @staticmethod
    def _elo_entropy_arms(f, available: list[str]) -> None:
        """Append entropy arms (deviation, loo, gradient, zscore)."""
        if getattr(f, "_entropy_deviation", None) is not None and f.corpus:
            available.append("entropy_deviation")
        # Listed once an edge is rare: before that every energy is 0 and
        # the arm declines, a phantom opponent.
        entropic = getattr(f, "_entropic_seed", None)
        if entropic is not None and f.corpus and entropic.rare_count:
            available.append("entropic")
        # Listed once ready: before MIN_OBSERVATIONS executions the global
        # rate is noise and the arm declines every pick, a phantom opponent.
        good_turing = getattr(f, "_good_turing_seed", None)
        if good_turing is not None and f.corpus and good_turing.ready:
            available.append("good_turing")
        if getattr(f, "_entropy_loo", None) is not None and f.corpus:
            available.append("entropy_loo")
        content = getattr(f, "_content_novelty", None)
        if content is not None and f.corpus and content.available(f.corpus):
            available.append("content_novelty")
        # Unlike its siblings, this arm warms up passively (it observes every
        # corpus admission via Fuzzer._record_entropy_gradient_credit, not
        # just the rounds it's picked in) -- so, unlike entropy_zscore, there
        # is no "list it while cold so it can warm up" reason to include it
        # before it has anything to say; a decline-every-time arm just wastes
        # an Elo match.
        gradient = getattr(f, "_entropy_gradient", None)
        if gradient is not None and f.corpus and gradient.warmed:
            available.append("entropy_gradient")
        # Listed while it is still warming up (it observes the corpus when
        # picked, and cannot warm up otherwise), then only while its
        # calibration is trustworthy -- a corpus with no entropy spread at
        # all would otherwise be a phantom opponent that declines forever.
        zscore = getattr(f, "_entropy_zscore", None)
        if zscore is not None and f.corpus and (zscore.ready or not zscore.warmed):
            available.append("entropy_zscore")

    @staticmethod
    def _elo_gated_arms(f, available: list[str]) -> None:
        """Append availability-gated arms (strata, residual, canary, round_robin)."""
        # Abstains (leaves the pool) while the preflight gate is closed: under
        # per-process ids a rarity-shaped score is scoring noise (F1, F11).
        strata = getattr(f, "_seed_strata", None)
        if strata is not None and f.corpus and strata.available():
            available.append("strata")
        residual = getattr(f, "_seed_residual", None)
        if residual is not None and f.corpus and residual.available():
            available.append("residual")
        if getattr(f, "_use_seed_canary", False) and f._seed_canary and f.corpus:
            available.append("canary")
        if getattr(f, "_use_seed_round_robin", False) and f._seed_round_robin and f.corpus:
            available.append("round_robin")
        if getattr(f, "_use_seed_uniform", False) and f._seed_uniform and f.corpus:
            available.append("uniform")
        if getattr(f, "_use_seed_diverse", False) and f._seed_diverse and f.corpus:
            available.append("diverse")
        if getattr(f, "_use_seed_drr", False) and f._seed_drr and f.corpus:
            available.append("drr")
        for name, attr in _OS_SEED_ARMS.items():
            if getattr(f, attr, None) is not None and f.corpus:
                available.append(name)

    def _elo_dispatch(self, f, strategy: str) -> bytes | None:
        """Run the picker for the Elo-selected *strategy*; None if unknown or declined."""
        # Built once per fuzzer object: the lambdas read f's attributes at call
        # time, so reusing them is equivalent to rebuilding 24 closures per pick.
        cached = getattr(self, "_elo_map", None)
        if cached is not None and cached[0] is f:
            handler = cached[1].get(strategy)
            return handler() if handler else None
        strategy_map = {
            "ga": lambda: f.ga.pick_seed() if f.ga else None,
            "qea": lambda: f.qea.pick_seed() if f.qea else None,
            "weighted": lambda: self.weighted_pick_seed(),
            "pareto": lambda: self._pick_pareto_only() if f.corpus and f.seed_meta else None,
            "format": lambda: self._format_aware_seed(),
            "bayesian": lambda: (
                self._pick_bayesian_seed() if f.corpus and f._seed_quality else None
            ),
            "gittins": lambda: self._pick_gittins_seed() if f.corpus and f._seed_quality else None,
            "markov": lambda: (
                self._pick_markov_seed() if f.markov_generate and f.markov_trained else None
            ),
            "boltzmann": lambda: self._pick_boltzmann_seed(),
            "ecofuzz": lambda: self._pick_ecofuzz_seed(),
            "aflgo": lambda: self._pick_aflgo_seed() if f._distance else None,
            "mcts": lambda: self._pick_mcts_seed(),
            "alphabeta": lambda: self._pick_alphabeta_seed(),
            "katz": lambda: self._pick_katz_seed(),
            "branch": lambda: self._pick_branch_seed(),
            "tang": lambda: self._pick_tang_seed(),
            "kruskal_count": lambda: self._pick_kruskal_count_seed(),
            "entropy_kl": lambda: self._pick_entropy_kl_seed(),
            "entropy_zscore": lambda: self._pick_entropy_zscore_seed(),
            "entropy_deviation": lambda: self._pick_entropy_deviation_seed(),
            "entropic": lambda: self._pick_entropic_seed(),
            "good_turing": lambda: self._pick_good_turing_seed(),
            "entropy_gradient": lambda: self._pick_entropy_gradient_seed(),
            "entropy_loo": lambda: self._pick_entropy_loo_seed(),
            "content_novelty": lambda: self._pick_content_novelty_seed(),
            "residual": lambda: self._pick_residual_seed(),
            "strata": lambda: self._pick_strata_seed(),
            "canary": lambda: self._pick_seed_canary_seed(),
            "round_robin": lambda: self._pick_seed_round_robin_seed(),
            "uniform": lambda: self._pick_seed_uniform_seed(),
            "diverse": lambda: self._pick_seed_diverse_seed(),
            "drr": lambda: self._pick_seed_drr_seed(),
            **{name: functools.partial(self._pick_os_seed, name) for name in _OS_SEED_ARMS},
        }
        self._elo_map = (f, strategy_map)
        handler = strategy_map.get(strategy)
        return handler() if handler else None

    def _pick_mcts_seed(self) -> bytes | None:
        """UCT descent over the lineage tree — the Elo-arbitrated 'mcts' arm.

        Every other strategy scores the corpus as a flat pool. This one walks
        the parent/child genealogy the lineage tree already maintains and
        picks a seed by UCT, the descent updating the persisted scheduler on
        ``f._mcts`` so subsequent picks concentrate on productive subtrees.

        Returns None (caller falls through to another strategy) when the tree
        offers no live seed — e.g. before the first corpus insert, or when
        minimization has emptied the reachable subtrees.
        """
        f = self.f
        tree = getattr(f, "_lineage", None)
        mcts = getattr(f, "_mcts", None)
        if tree is None or mcts is None or not f.corpus:
            return None
        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        selected = mcts.select(tree, set(key_to_seed))
        if selected is None:
            return None
        return key_to_seed.get(selected)

    def _pick_alphabeta_seed(self) -> bytes | None:
        """Thompson-sampling descent over the lineage tree — the 'alphabeta' arm.

        The arm keeps its historical name (flag, Elo key, state-store key) but is
        no longer minimax: it descends the same lineage forest as the UCT 'mcts'
        arm using Beta-posterior draws instead of an exploration constant, and
        can return any live seed, not only a root.

        Returns None (caller falls through to another strategy) when the tree
        offers no live seed.
        """
        f = self.f
        tree = getattr(f, "_lineage", None)
        ab = getattr(f, "_alphabeta", None)
        if tree is None or ab is None or not f.corpus:
            return None
        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        selected = ab.select(tree, set(key_to_seed))
        if selected is None:
            return None
        return key_to_seed.get(selected)

    def _pick_katz_seed(self) -> bytes | None:
        """Centrality-pure picker — the Elo-arbitrated 'katz' arm.

        Picks the corpus seed with the highest normalized Katz centrality
        over the horizon graph (rarely-hit horizons dominate beta). Falls
        back to energy-weighted sampling when scores tie at zero so the
        arm still explores; returns None only when nothing is scored.
        """
        f = self.f
        ch = getattr(f, "_katz_channel", None)
        if ch is None or not f.corpus:
            return None
        weights = []
        for seed in f.corpus:
            e = ch.seed_energy(f._seed_key(seed))
            weights.append(max(e, 1e-4) ** 2)
        total = sum(weights)
        if total <= 0:
            return None
        r = self._rng.random() * total
        acc = 0.0
        for seed, w in zip(f.corpus, weights, strict=False):
            acc += w
            if acc >= r:
                return seed
        return f.corpus[-1]

    def _pick_branch_seed(self) -> bytes | None:
        """Roulette over line-graph branch energy -- the Elo-arbitrated 'branch' arm.

        Energy is GAMMA ** hops from the seed's nearest covered block to a
        least-tried frontier branch (core/schedulers/seed_branch.py). Declines
        when no seed scores, so the arm never plays as uniform.
        """
        f = self.f
        ch = getattr(f, "_katz_channel", None)
        if ch is None or not f.corpus:
            return None

        energies = [ch.branch_energy(f._seed_key(s)) for s in f.corpus]
        if max(energies) <= 0:
            return None

        weights = [max(e, _BRANCH_FLOOR) for e in energies]
        r = self._rng.random() * sum(weights)
        acc = 0.0
        for seed, w in zip(f.corpus, weights, strict=True):
            acc += w
            if acc >= r:
                return seed
        return f.corpus[-1]

    def _pick_tang_seed(self) -> bytes | None:
        """Low-rank recommendation picker -- the Elo-arbitrated 'tang' arm.

        P(seed) is proportional to the seed's Tang energy, the l2 mass its
        low-rank row places on the edges it already covers (Algorithm 3 read
        as a scorer rather than a recommender). Seeds admitted since the last
        refit score 0 and fall back to the floor, so a growing corpus explores
        rather than starving.

        Returns None when nothing is scored, which hands the pick back to the
        Elo caller instead of degrading to uniform silently -- the failure
        mode that made the Hierarchical arm's runtime-registered operators
        invisible for 60,000 pulls.
        """
        f = self.f
        tang = getattr(f, "_tang", None)
        if tang is None or not tang.fitted or not f.corpus:
            return None
        weights = [max(tang.seed_energy(f._seed_key(s)), 1e-4) for s in f.corpus]
        total = sum(weights)
        if total <= 0:
            return None
        r = self._rng.random() * total
        acc = 0.0
        for seed, w in zip(f.corpus, weights, strict=False):
            acc += w
            if acc >= r:
                return seed
        return f.corpus[-1]

    def _pick_kruskal_count_seed(self) -> bytes:
        """Kruskal-count arm: coupling-weighted anchor, recombined along its trajectory.

        Falls back to the anchor when no walker pair couples, and to the
        format-aware seed on an empty corpus.
        """
        f = self.f
        strategy = f._kruskal_count
        if not f.corpus:
            return self._format_aware_seed()

        anchor = strategy.select(f.corpus)
        generated = strategy.generate(anchor, f.corpus)
        return anchor if generated is None else generated

    def _pick_strata_seed(self) -> bytes | None:
        """Thompson over frontier families, rarity-weighted seed within.

        Abstains (None) when the arm is off, the guard is not "present" or the
        frontier is empty (see core/schedulers/seed_strata.py). Evicted seeds
        are forgotten by the ledger whenever the corpus size changed.
        """
        f = self.f
        arm = getattr(f, "_seed_strata", None)
        if arm is None or not f.corpus or not arm.available():
            return None

        data_of = f._strata_bytes
        if len(f.corpus) != f._strata_live_len:
            meta = f.seed_meta
            for key in [k for k, d in data_of.items() if d not in meta]:
                f._edge_ledger.forget(key)
                del data_of[key]
            f._strata_live_len = len(f.corpus)

        key = arm.select_key(data_of)
        if key is None:
            return None
        data = data_of[key]
        return data if data in f.seed_meta else None

    def _pick_residual_seed(self) -> bytes | None:
        """Score what hit volume does not explain, on canonical edge classes.

        Returns None (abstains) while the preflight gate is closed or no fold exists
        yet, which hands the pick back to the caller instead of degrading to uniform.
        """
        f = self.f
        arm = getattr(f, "_seed_residual", None)
        if arm is None or not f.corpus:
            return None
        idx = arm.select_index([f._seed_key(s) for s in f.corpus])
        return None if idx is None else f.corpus[idx]

    def _pick_entropy_kl_seed(self) -> bytes | None:
        """Byte-novelty arm: draw proportional to KL against the corpus pool.

        Scores seeds by how far their byte distribution sits from the pooled
        distribution of the corpus they are in, so a seed carrying a byte
        pattern the corpus barely has is picked more often than one that
        looks like the average of everything already collected. Returns None
        on an empty corpus, same as every other arm here.
        """
        f = self.f
        strategy = getattr(f, "_entropy_kl", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_entropy_zscore_seed(self) -> bytes | None:
        """Self-calibrating entropy-regime arm.

        Weights seeds by a gaussian on their byte entropy expressed as a
        z-score against the corpus's own mean and spread, so the cut points
        follow the target instead of SeedScorer's fixed 25/62/93. Returns
        None while the corpus has too few distinct seeds (or no spread) for
        that calibration to mean anything.
        """
        f = self.f
        strategy = getattr(f, "_entropy_zscore", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_entropy_deviation_seed(self) -> bytes | None:
        """Byte-entropy deviation-from-mean arm.

        Weights each seed by how far its byte_entropy_pct deviates from the
        corpus mean -- content-statistics deviation, not the edge-hit-entropy
        deviation `_weight_entropy_and_distance` already scores. Returns None
        on an empty corpus, or while too few distinct seeds have been
        observed for the mean to mean anything (same warm-up gate
        EntropyZScoreSeedStrategy uses).
        """
        f = self.f
        strategy = getattr(f, "_entropy_deviation", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_entropic_seed(self) -> bytes | None:
        """libFuzzer -entropic arm: weight by local rare-edge entropy.

        None on an empty corpus or before any edge is rare.
        """
        f = self.f
        strategy = getattr(f, "_entropic_seed", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_good_turing_seed(self) -> bytes | None:
        """Good-Turing arm: weight by each seed's shrunk missing mass.

        None on an empty corpus or until the campaign has MIN_OBSERVATIONS
        executions (see core/schedulers/seed_good_turing.py).
        """
        f = self.f
        strategy = getattr(f, "_good_turing_seed", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_entropy_loo_seed(self) -> bytes | None:
        """Leave-one-out pooled byte-entropy arm (entropy §5, first step).

        Weights each seed by how much pooled corpus entropy drops without it
        (see core/schedulers/seed_entropy_loo.py). None on an empty corpus.
        """
        f = self.f
        strategy = getattr(f, "_entropy_loo", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_content_novelty_seed(self) -> bytes | None:
        """Content-space density arm: weight by PCA-distance rank.

        Scores each seed by T2 + Q from core/content_density.py and weights
        by rank with a uniform floor (see core/schedulers/seed_content_novelty.py).
        None on an empty corpus or while the model cannot fit.
        """
        f = self.f
        strategy = getattr(f, "_content_novelty", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_entropy_gradient_seed(self) -> bytes | None:
        """Track-record arm: draw proportional to a seed's recent child credit.

        Weights each seed by an EWMA of how much pooled corpus byte-entropy
        its own direct children have contributed lately -- "which parent has
        recently been productive," the byte-diversity analogue of what
        EdgeTracker's reward-shaping already does for coverage. Returns None
        on an empty corpus or before enough admissions have been credited to
        trust the ranking (see EntropyGradientSeedStrategy.warmed).
        """
        f = self.f
        strategy = getattr(f, "_entropy_gradient", None)
        if strategy is None or not f.corpus:
            return None
        return strategy.select(f.corpus)

    def _pick_seed_canary_seed(self) -> bytes | None:
        """Deliberately worst-in-class picker -- the Elo-arbitrated 'canary' arm.

        Not a real strategy: an instrumented floor for the seed arena's
        tournament (see ``core/schedulers/seed_canary.py``). Argmin-selects
        over the same per-seed Beta posterior every real seed strategy's
        outcome feeds off-policy, so it should end up rated at the bottom
        of the ``seed_``-prefixed pool and picked the least of anyone.

        Returns None on an empty corpus, same as every other arm here.
        """
        f = self.f
        canary = getattr(f, "_seed_canary", None)
        if canary is None or not f.corpus:
            return None
        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        selected = canary.select_seed(list(key_to_seed))
        return key_to_seed.get(selected)

    def _pick_seed_round_robin_seed(self) -> bytes | None:
        """Deterministic cycling picker -- the seed-arena 'round_robin' arm.

        Real, if simple, strategy (see ``core/schedulers/seed_round_robin.py``):
        cycles the corpus in registration order, ignoring the outcome
        signal entirely. Reachable both from ``_pick_seed_elo`` and from
        :meth:`pick_seed`'s no-``--elo`` fallback chain, same standalone
        treatment as ``op_round_robin`` on the operator side.

        Returns None on an empty corpus, same as every other arm here.
        """
        f = self.f
        scheduler = getattr(f, "_seed_round_robin", None)
        if scheduler is None or not f.corpus:
            return None
        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        selected = scheduler.select_seed(list(key_to_seed))
        return key_to_seed.get(selected)

    def _pick_seed_uniform_seed(self) -> bytes | None:
        """Uniform random seed picker -- the seed-arena 'uniform' arm.

        Signal-free baseline (see ``core/schedulers/seed_uniform.py``):
        picks a corpus seed uniformly at random, ignoring the outcome
        signal entirely. Reachable both from ``_pick_seed_elo`` and from
        :meth:`pick_seed`'s no-``--elo`` fallback chain, same standalone
        treatment as ``op_uniform`` on the operator side.

        Returns None on an empty corpus, same as every other arm here.
        """
        f = self.f
        scheduler = getattr(f, "_seed_uniform", None)
        if scheduler is None or not f.corpus:
            return None
        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        selected = scheduler.select_seed(list(key_to_seed))
        return key_to_seed.get(selected)

    def _corpus_keys(self) -> tuple[dict[str, bytes], list[str]]:
        """Seed-key map and key list for the fair-queue arms, rebuilt on corpus change.

        Hashing the whole corpus per pick costs ~1 ms at 5000 seeds; the
        corpus changes once per hundreds of picks. Validity is a snapshot
        compare: list equality short-circuits on identity per element, so an
        unchanged corpus costs a pointer scan, and any add, remove or
        same-length replacement misses. Reusing the key list also lets
        DeficitRR's own flow-set check hit on identity.
        """
        f = self.f
        cached = getattr(self, "_keys_map", None)
        if cached is not None and cached[0] == f.corpus:
            return cached[1], cached[2]

        key_to_seed = {f._seed_key(s): s for s in f.corpus}
        keys = list(key_to_seed)
        self._keys_map = (list(f.corpus), key_to_seed, keys)
        return key_to_seed, keys

    def _pick_seed_drr_seed(self) -> bytes | None:
        """Deficit round robin -- the seed-arena 'drr' arm.

        Cost-aware sibling of :meth:`_pick_seed_round_robin_seed` (see
        ``core/schedulers/seed_drr.py``): every seed gets the same share of
        target *time*, not of visits. Cost is the seed's mean exec time
        from the cost ledger relative to the corpus mean, so 1.0 is an
        average seed; an unmeasured seed or an empty ledger is neutral 1.0
        (unmeasured is not free). Favored seeds weigh ``FAVORED_WEIGHT``.

        Returns None on an empty corpus or when disabled.
        """
        f = self.f
        scheduler = getattr(f, "_seed_drr", None)
        if scheduler is None or not f.corpus:
            return None
        key_to_seed, keys = self._corpus_keys()
        signals = self._seed_signals(key_to_seed)
        selected = scheduler.select_seed(keys, signals["cost"], signals["weight"])
        return key_to_seed.get(selected)

    def _seed_signals(self, key_to_seed: dict[str, bytes]) -> dict:
        """Per-key callables the fair-queue arms read: cost, weight, flow.

        cost: mean exec time from the cost ledger relative to the corpus
        mean (1.0 = average; unmeasured or empty ledger = neutral 1.0).
        weight: ``FAVORED_WEIGHT`` for AFL-favored seeds, else 1.0.
        flow: the lineage parent (``--lineage``), else None (the seed itself).
        cell: FESS feature-grid cell (core/schedulers/seed_fess.py).
        """
        f = self.f
        mean = f.mean_exec_time()

        def cost(key: str) -> float:
            meta = f.seed_meta.get(key_to_seed[key])
            if meta is None or mean <= 0.0:
                return 1.0
            return seed_exec_time(meta, mean) / mean

        def weight(key: str) -> float:
            return FAVORED_WEIGHT if key in f._favored else 1.0

        def flow(key: str):
            meta = f.seed_meta.get(key_to_seed[key])
            return meta.get("parent_key") if meta else None

        def group(key: str) -> int:
            return self._component_labels(key_to_seed).get(key, FRESH_GROUP)

        # --plateau-groups: one currency per plateau instead of per component.
        plateau = getattr(f, "_plateau", None)
        if plateau is not None:
            group = plateau.group  # noqa: F811

        # Bound on first call: one memo check per pick, not one per key.
        fess_lookup = None

        def cell(key: str) -> tuple:
            nonlocal fess_lookup
            if fess_lookup is None:
                fess_lookup = self._fess_cells(key_to_seed).__getitem__
            return fess_lookup(key)

        return {"cost": cost, "weight": weight, "flow": flow, "group": group, "cell": cell}

    def _component_labels(self, key_to_seed: dict[str, bytes]) -> dict[str, int]:
        """Connected component of each seed (core/edge_components.py), memoized.

        Redone when the corpus size drifted by more than COMPONENT_DRIFT or
        COMPONENT_REFRESH_EXECS execs passed; seeds admitted since get
        FRESH_GROUP. No coverage tracker means no labels: one currency.
        """
        f = self.f
        n = len(key_to_seed)
        memo = self._group_memo
        if self._memo_fresh(memo, n):
            return memo[2]
        tracker = getattr(f, "_edge_tracker", None)
        labels: dict[str, int] = {}
        if tracker is not None and n:
            edges = {
                k: np.fromiter(tracker.attributed_edges(k), dtype=np.int64) for k in key_to_seed
            }
            labels = edge_components(edges)[0]
        self._group_memo = (n, f.exec_count, labels)
        return labels

    def _memo_fresh(self, memo: tuple | None, n: int) -> bool:
        """A (size, exec_count, table) memo holds while the corpus drifted at
        most COMPONENT_DRIFT and fewer than COMPONENT_REFRESH_EXECS execs passed."""
        if memo is None:
            return False
        drift_ok = abs(n - memo[0]) <= max(1, int(COMPONENT_DRIFT * memo[0]))
        return drift_ok and self.f.exec_count - memo[1] < COMPONENT_REFRESH_EXECS

    def _fess_cells(self, key_to_seed: dict[str, bytes]) -> dict[str, tuple]:
        """FESS cell of every seed in *key_to_seed*, memoized like the component pass.

        Rare-edge counts are O(edges) per seed, so the corpus is projected
        once per refresh. Between refreshes, seeds admitted since are added
        to the table; an unchanged key map (same object, see _corpus_keys)
        skips even that set difference.
        """
        n = len(key_to_seed)
        memo = self._fess_memo
        inherit = getattr(self.f, "_fess_inherit", Switch.OFF) is Switch.ON
        if not self._memo_fresh(memo, n):
            cells = {k: self._fess_cell(k, s) for k, s in key_to_seed.items()}
            if inherit:
                self._fess_project(cells, key_to_seed, list(cells))
            self._fess_memo = (n, self.f.exec_count, cells, key_to_seed)
            return cells

        cells = memo[2]
        if memo[3] is key_to_seed:
            return cells
        fresh = key_to_seed.keys() - cells.keys()
        for key in fresh:
            cells[key] = self._fess_cell(key, key_to_seed[key])
        if inherit:
            self._fess_project(cells, key_to_seed, fresh)
        self._fess_memo = (*memo[:3], key_to_seed)
        return cells

    def _fess_project(self, cells: dict, key_to_seed: dict[str, bytes], keys) -> None:
        """--fess-inherit: a seed in *keys* no better than its parent's cell
        competes in that cell (soksolv project), so non-improving descendants
        get no fresh allocation.

        Parents resolve before children (walk up, then assign top-down, no
        recursion), so a chain lands in its best ancestor's cell. A parent
        outside *key_to_seed* (evicted) or a lineage cycle leaves the seed its
        own cell. *cells* already holds every key of *key_to_seed*.
        """
        meta_of = self.f.seed_meta.get
        pending = set(keys)
        parent_of: dict[str, str] = {}

        for key in keys:
            chain = []
            k = key
            while k in pending:
                pending.discard(k)
                chain.append(k)
                meta = meta_of(key_to_seed[k])
                parent = meta.get("parent_key") if meta else None
                if parent not in key_to_seed or parent == k:
                    break
                parent_of[k] = parent
                k = parent

            # Top-down: each parent's cell is final before its child compares.
            for k in reversed(chain):
                parent = parent_of.get(k)
                if parent is not None and not cell_better(cells[k], cells[parent]):
                    cells[k] = cells[parent]

    def _fess_cell(self, key: str, seed: bytes) -> tuple:
        """Project one seed: edges and rare edges from the tracker, depth and size from meta."""
        f = self.f
        meta = f.seed_meta.get(seed) or {}
        depth = int(meta.get("lineage_depth", 0))
        size = int(meta.get("input_size", len(seed)))

        tracker = getattr(f, "_edge_tracker", None)
        if tracker is None:
            return fess_cell(0, 0, depth, size)
        return fess_cell(
            tracker.get_seed_edge_count(key), tracker.rare_edge_count(key), depth, size
        )

    def _pick_os_seed(self, name: str) -> bytes | None:
        """Run the OS / network seed arm *name*; None when disabled or empty.

        Each arm takes the cached key list plus the signals it declares in
        ``_OS_SEED_SIGNALS`` (e.g. EEVDF: cost and weight).
        """
        f = self.f
        scheduler = getattr(f, _OS_SEED_ARMS[name], None)
        if scheduler is None or not f.corpus:
            return None

        key_to_seed, keys = self._corpus_keys()
        wanted = _OS_SEED_SIGNALS.get(name, ())
        signals = self._seed_signals(key_to_seed) if wanted else {}
        selected = scheduler.select_seed(keys, *(signals[s] for s in wanted))
        return key_to_seed.get(selected)

    def _pick_aflgo_seed(self) -> bytes | None:
        """Distance-pure seed picker — the Elo-arbitrated 'aflgo' arm.

        P(seed) ∝ exp(-2 · norm_dist) with norm_dist = avg_distance /
        max_distance; seeds without distance data count as farthest.
        This is deliberately more aggressive about near-target seeds
        than the generic weighted arm (which blends distance with
        speed/size/entropy), giving Elo a distinct strategy to rate.
        """
        f = self.f
        if not f.corpus or not f._distance:
            return None
        max_d = f._distance.max_distance
        dists = []
        for seed in f.corpus:
            meta = f.seed_meta.get(seed, {})
            seed_dist = meta.get("avg_distance")
            norm = 1.0 if seed_dist is None or max_d <= 0 else min(seed_dist / max_d, 1.0)
            dists.append(math.exp(-2.0 * norm))
        total = sum(dists)
        if total <= 0:
            return None
        r = self._rng.random() * total
        acc = 0.0
        for seed, d in zip(f.corpus, dists, strict=False):
            acc += d
            if acc >= r:
                return seed
        return f.corpus[-1] if f.corpus else None

    def _update_temperature(self) -> float:
        """Set and return ``f._temperature`` for this pick.

        A method rather than a block inside :meth:`pick_seed` so tests bind
        the real computation instead of a copy of it -- the same reason
        ``Fuzzer._stall_note_coverage`` exists.

        The annealing clock is the FEED-FORWARD term and stays that way when
        the closed loop is enabled; the controller supplies an additive
        correction. A feed-forward term is unaffected by the process
        feedback, so it cannot contribute to oscillation, and with the loop
        off the behaviour is byte-for-byte what it was before the loop
        existed.

        ``observe()`` self-gates on the controller's own fixed exec-count
        clock, deliberately not the stats tick: that tick's width is
        ``10 * last_avg_eps``, so it tracks the plant's own throughput, and
        a PI sampled on a drifting period has a drifting integral gain.
        """
        f = self.f
        if f._anneal_budget > 0:
            feed_forward = max(0.1, 1.0 - f.exec_count / f._anneal_budget)
        else:
            feed_forward = 1.0
        ctl = getattr(f, "_temp_controller", None)
        if ctl is None:
            f._temperature = feed_forward
        else:
            ctl.observe(f.exec_count, f._edge_tracker.get_cumulative_edge_count())
            f._temperature = ctl.temperature(feed_forward)
        return f._temperature

    def _pick_lst_seed(self, now: float) -> bytes | None:
        """Least-slack override bounding revisit latency (``--lst-revisit D``).

        P3-3 step 6. Each seed is a job due ``D`` seconds after its last
        visit (``last_picked``, else admission), clamped to session start so
        a resume does not mark the whole corpus overdue. Its processing time
        is one ``fuzz_one`` round: mean exec time x ``mutations_per_input``.
        Returns the least-slack seed once any is late, else None.

        A clean scan caches ``now + min_slack`` in ``f._lst_next_check``:
        slack only shrinks with time, so nothing goes late before then and
        the O(n) scan (~0.8 ms at 2000 seeds) is skipped. Seeds admitted or
        re-costed meanwhile are off by at most one round of cost drift.
        """
        f = self.f
        revisit = getattr(f, "_lst_revisit", 0.0)
        if revisit <= 0 or not f.corpus:
            return None
        if now < getattr(f, "_lst_next_check", 0.0):
            return None

        fallback = f.mean_exec_time()
        floor = f.start_time
        metas = [f.seed_meta.get(seed, {}) for seed in f.corpus]
        n = len(metas)
        last = np.fromiter(
            (m.get("last_picked", m.get("added_at", floor)) for m in metas), float, n
        )
        cost = np.fromiter((seed_exec_time(m, fallback) for m in metas), float, n)
        deadline = np.maximum(last, floor) + revisit

        idx, slack = least_slack(deadline, cost * f.mutations_per_input, now)
        if slack >= 0:
            f._lst_next_check = now + slack
            return None
        f._seed_strategy = "lst"
        return f.corpus[idx]

    def pick_seed(self) -> bytes:
        f = self.f
        rng = f._rng

        # Update SA temperature on every call, regardless of which
        # strategy Elo selects (bug: was inside weighted_pick_seed()
        # so temperature only cooled when 'weighted' won the bandit).
        self._update_temperature()

        if f._stall_recovery_active and f.corpus:
            f._seed_strategy = "random_stall"
            return rng.choice(f.corpus)

        # Target arena: a matching arm picked the (seed, target) pair together.
        arena = getattr(f, "_target_arena", None)
        hint = arena.seed_hint() if arena is not None else None
        if hint is not None:
            f._seed_strategy = TARGET_MATCH
            return hint

        # --ijon: the max queue takes its IJON_SCHEDULE_MAXMAP share.
        ijon = getattr(f, "_ijon", None)
        best = ijon.pick(rng) if ijon is not None else None
        if best is not None:
            f._seed_strategy = IJON_MAXMAP
            return best

        overdue = self._pick_lst_seed(clock_of(self.f).time())
        if overdue is not None:
            return overdue

        elo_pick = self._pick_seed_elo()
        if elo_pick is not None:
            return elo_pick

        return self._pick_unarbitrated()

    def _pick_unarbitrated(self) -> bytes:
        """Fixed-priority fallback chain used when Elo does not pick a seed."""
        f = self.f
        rng = f._rng

        if f.qea:
            return f.qea.pick_seed()
        if f.ga:
            return f.ga.pick_seed()
        if getattr(f, "_kruskal_count", None) is not None:
            return self._pick_kruskal_count_seed()
        # Without --elo these arms have no arbiter, so they run ahead of the
        # generic weighted picker the same way kruskal-count does -- and hand
        # the pick straight back when they decline.
        for pick in self._armed():
            chosen = pick()
            if chosen is not None:
                return chosen
        if f.corpus and getattr(f, "_use_gittins", False) and f._seed_quality:
            return self._pick_gittins_seed()
        if f.corpus and getattr(f, "_use_bayesian", False) and f._seed_quality:
            return self._pick_bayesian_seed()
        if f.corpus and f.seed_meta:
            if getattr(f, "_use_boltzmann", False):
                return self._pick_boltzmann_seed()
            if getattr(f, "_use_ecofuzz", False):
                return self._pick_ecofuzz_seed()
            return self.weighted_pick_seed()
        if f.corpus:
            return rng.choice(f.corpus)
        return self._format_aware_seed()

    def _armed(self) -> list:
        """Pickers of the fallback chain whose arm is attached, in order.

        Rebound only when an arm attribute changes (identity compare): the
        chain used to rebuild 20 callables and call each per pick, though
        an unattached arm just returns None.
        """
        f = self.f
        state = tuple(getattr(f, attr, None) for attr in _FALLBACK_ATTRS)
        cached = self._armed_cache
        if cached is not None and cached[0] == state:
            return cached[1]

        picks = []
        for (_attr, method, os_name), arm in zip(_FALLBACK_ARMS, state, strict=True):
            if arm is None:
                continue
            fn = getattr(self, method)
            picks.append(fn if os_name is None else functools.partial(fn, os_name))
        self._armed_cache = (state, picks)
        return picks

    def _pick_markov_seed(self) -> bytes:
        f = self.f
        rng = f._rng

        # Gate on the threshold and comparison the plateau decision used
        # ('<=', JS null). Before any decision both are 0 -> plateau rate.
        plateau_threshold = getattr(f.markov, "last_plateau_threshold", 0.0)
        gen_rate = 0.03 if f.markov.last_js_divergence <= plateau_threshold else 0.15

        if not hasattr(self, "_last_corpus_pp"):
            self._last_corpus_pp = 256.0
        if due(f.exec_count, 500, "seed_picker.corpus_perplexity") and f.corpus:
            pp_stats = f.markov.corpus_perplexity(f.corpus)
            self._last_corpus_pp = pp_stats["mean"]
        if self._last_corpus_pp > 200:
            gen_rate = min(gen_rate * 2, 0.40)
        elif self._last_corpus_pp < 10:
            gen_rate = max(gen_rate * 0.3, 0.01)

        if rng.random() < gen_rate:
            length = rng.randint(1, min(256, f.max_len))
            for _ in range(3):
                candidate = f.markov.generate(length)
                pp = f.markov.perplexity(candidate)
                if pp < 512:
                    return candidate
            return candidate
        length = rng.randint(1, min(256, f.max_len))
        return f.markov.generate(length)

    def _pick_boltzmann_seed(self) -> bytes:
        """Pick seed via Boltzmann distribution over rarity energy.

        P(seed) ∝ exp(-E/T) where E = log(n + 1), so weight = (n + 1)^(-1/T).
        Cheap seeds dominate at cold T; all seeds are roughly uniform at hot T.
        Falls back to random choice if corpus or seed_meta is empty.

        ``n`` is the seed's accumulated target time expressed in average-cost
        executions, not its raw ``fuzz_count``.  The two are identical on a
        target whose per-execution cost does not vary, so this is a no-op
        exactly where the cost ledger carries no signal; where cost does vary
        it decays a seed by what it actually spent rather than by how often it
        happened to be picked.  Measured on png_read the two orderings agree
        only weakly (Kendall tau 0.46), so this does change selection there.

        Energy stays in execution units on purpose.  Feeding raw seconds into
        ``log(x + 1)`` would collapse the whole corpus to E ≈ 0 for any
        campaign shorter than a few seconds per seed, silently turning the arm
        uniform without changing T.
        """
        f = self.f
        rng = f._rng
        if not f.corpus or not f.seed_meta:
            return self._format_aware_seed()
        T = max(f._temperature, 0.01)
        mean_exec = f.mean_exec_time()
        weights = []
        for seed in f.corpus:
            meta = f.seed_meta.get(seed)
            if meta is None:
                weights.append(1e-6)
                continue
            n = max(effective_fuzz_count(meta, mean_exec), 1.0)
            E = math.log(n + 1)
            w = math.exp(-E / T)
            weights.append(max(w, 1e-6))
        total = sum(weights)
        if total <= 0:
            return f._rng.choice(f.corpus)
        r = rng.random() * total
        cumulative = 0.0
        for i, seed in enumerate(f.corpus):
            cumulative += weights[i]
            if r <= cumulative:
                return seed
        return f.corpus[-1]

    def _pick_ecofuzz_seed(self) -> bytes:
        """Pick seed via EcoFuzz-style energy: reward probability over cost.

        energy(seed) = reward_prob / cost, where:

        * ``reward_prob = (coverage_edges + 1) / (fuzz_count + 2)`` is a
          Laplace-smoothed estimate of "does one more pick of this seed
          yield a new edge", using ``coverage_edges`` (edges attributed to
          mutations of this seed, see ``fuzzer.py``'s
          ``meta["coverage_edges"] += len(new)``) as the reward signal.
        * ``cost = effective_fuzz_count(meta, mean_exec)`` is the same
          cost-ledger normalization Boltzmann uses (average-cost-execution
          units), floored at 1.0.

        Unlike ``_pick_boltzmann_seed`` (pure pick-count rarity, blind to
        whether a seed ever produced anything), EcoFuzz decays a seed that
        keeps failing to find new edges toward the trickle rate as its
        fuzz_count grows, while a cheap-but-productive seed keeps its
        energy up. Falls back to random choice if corpus or seed_meta is
        empty.

        ``reward_prob / cost`` is itself a *lifetime average*, not a
        marginal rate -- exactly the gap 1 pattern (see
        ``docs/handover/handover_decision_game_theory_survey_2026-09-13.md``
        §1): a seed with a strong early streak keeps a healthy energy for a
        long time after it has actually gone cold, because the numerator
        and denominator are both cumulative since the seed was first seen.
        When ``f._ecofuzz_mc_penalty_multiplier`` is set (default: unset,
        this method is then unchanged from before), every pick snapshots
        each seed's cumulative ``(cost, coverage_edges)`` into a
        :class:`MarginalCostTracker` and divides the weight of any seed
        whose *marginal* cost-per-edge has run past that multiple of the
        population average -- catching the "gone cold recently" case the
        lifetime average is slow to reflect, without touching the ranking
        of any seed the tracker doesn't flag.
        """
        f = self.f
        rng = f._rng
        if not f.corpus or not f.seed_meta:
            return self._format_aware_seed()
        mean_exec = f.mean_exec_time()
        mc_multiplier = getattr(f, "_ecofuzz_mc_penalty_multiplier", None)
        weights = []
        for seed in f.corpus:
            meta = f.seed_meta.get(seed)
            if meta is None:
                weights.append(1e-6)
                continue
            fuzz_count = meta.get("fuzz_count", 0)
            successes = meta.get("coverage_edges", 0)
            reward_prob = (successes + 1) / (fuzz_count + 2)
            cost = max(effective_fuzz_count(meta, mean_exec), 1.0)
            w = reward_prob / cost
            # Snapshot unconditionally -- see docstring -- even when the
            # penalty below is off, so turning it on mid-campaign doesn't
            # start from zero history.
            self._ecofuzz_mc_tracker.record_snapshot(seed, cost, float(successes))
            weights.append(max(w, 1e-6))
        if mc_multiplier is not None:
            for i, seed in enumerate(f.corpus):
                if self._ecofuzz_mc_tracker.should_stop(seed, mc_multiplier, keys=f.corpus):
                    # Extra shrink on top of (never instead of) the energy
                    # already computed above -- same "only ever smaller"
                    # contract as op_replicator.py's stop rule.
                    weights[i] = max(weights[i] / mc_multiplier, 1e-6)
        total = sum(weights)
        if total <= 0:
            return rng.choice(f.corpus)
        r = rng.random() * total
        cumulative = 0.0
        for i, seed in enumerate(f.corpus):
            cumulative += weights[i]
            if r <= cumulative:
                return seed
        return f.corpus[-1]

    def _pick_pareto_only(self) -> bytes:
        f = self.f
        if len(f.corpus) < 3 or not f.seed_meta:
            return f._rng.choice(f.corpus)
        now = clock_of(self.f).time()
        weights = [1.0] * len(f.corpus)
        return self._pick_from_pareto_front(weights, now)

    def _pick_bayesian_seed(self) -> bytes:
        """Pick seed via Thompson sampling from BayesianSeedQuality posteriors.

        Thompson sampling from the Beta posterior of each registered seed
        naturally explores seeds with high uncertainty (few observations)
        while exploiting seeds with proven success rates.
        """
        f = self.f
        if not f.corpus:
            return self._format_aware_seed()
        if not f._seed_quality:
            return f._rng.choice(f.corpus)

        # Build list of registered seed IDs (content hashes)
        seed_ids = [f._seed_key(s) for s in f.corpus]
        # Ensure all current corpus seeds are registered (new seeds may not be yet)
        for sid in seed_ids:
            if sid not in f._seed_quality._alpha:
                f._seed_quality.init_seed(sid)

        # Thompson sample: pick the seed with the highest posterior draw.
        # seed_ids was built from f.corpus in order, so the winner's index
        # is its position in the corpus -- taking the id back and scanning
        # for it hashed the whole corpus a second time on every pick.
        return f.corpus[f._seed_quality.select_index(seed_ids)]

    def _pick_gittins_seed(self) -> bytes:
        """Pick the seed with the highest Gittins index (``core/gittins.py``).

        Same posteriors as ``_pick_bayesian_seed``; only the policy differs
        (deterministic index, random tie-break, versus a Thompson draw).
        The theorem holds for discounted rested arms; seeds are restless, so
        this is an arm to be measured, not a proof of optimality.
        """
        f = self.f
        if not f.corpus:
            return self._format_aware_seed()
        if not f._seed_quality:
            return f._rng.choice(f.corpus)

        seed_ids = [f._seed_key(s) for s in f.corpus]
        for sid in seed_ids:
            if sid not in f._seed_quality._alpha:
                f._seed_quality.init_seed(sid)
        gamma = getattr(f, "_gittins_gamma", 0.99)
        return f.corpus[f._seed_quality.gittins_select_index(seed_ids, gamma)]

    def _pick_seed_diverse_seed(self) -> bytes | None:
        """Byte-diversity seed picker -- the seed-arena 'diverse' arm.

        Picks the seed least recently touched by a byte-similar pick
        (``core/schedulers/seed_diverse.py``): one N x 16 band compare per
        pick, replacing the old corpus x recent Levenshtein scan.

        Returns None on an empty corpus, same as every other arm here.
        """
        f = self.f
        scheduler = getattr(f, "_seed_diverse", None)
        if scheduler is None or not f.corpus:
            return None
        key_to_seed, keys = self._corpus_keys()
        selected = scheduler.select_seed(keys, list(key_to_seed.values()))
        return key_to_seed.get(selected)

    # Formats whose cold-start seed comes from a shipped ``_generate_random_<fmt>``
    # rather than a constant. (module, class, method) resolved lazily so a
    # target that never sniffs these formats never imports them.
    _GENERATED_SEED_FORMATS = {
        "webp": ("webp", "WebpMutator", "_generate_random_webp"),
        "webm": ("webm", "WebmMutator", "_generate_random_webm"),
        "zip": ("zip", "ZipMutator", "_generate_random_zip"),
        "protobuf": ("protobuf", "ProtobufMutator", "_generate_random_protobuf"),
        "riff": ("riff", "RiffMutator", "_generate_random_riff"),
    }

    def _format_aware_seed(self) -> bytes:
        """Cold-start seed for the sniffed format, or a short random buffer.

        Constant seeds come from :mod:`fuzzer_tool.core.minimal_seeds` (each
        decodes with the format's own parser); ``webp``/``webm``/``zip``/
        ``protobuf``/``riff`` use their mutator's generator. Any other
        signature falls through to 4–64 random bytes.

        Reachability: the profiler only ever emits the signatures in
        ``target_profiler.py::_infer_format`` (17 magic names plus json,
        archive, webp, protobuf). ``bmp`` and ``zlib`` are handled here but no
        detector currently produces them, so they fire only if a signature is
        set externally.
        """
        f = self.f
        fmt = getattr(f._profile, "format_signature", None)
        limit = getattr(f, "max_len", 0) or 0

        # Try format-learner-driven seed first: uses inferred field
        # structure (offset, width, type, value_counts) to emit a
        # structurally valid seed that respects the learned format.
        learner_seed = self._format_learner_seed()
        if learner_seed is not None:
            return learner_seed[:limit] if limit > 0 else learner_seed

        from fuzzer_tool.core.minimal_seeds import MINIMAL_SEEDS

        seed: bytes | None = None
        builder = MINIMAL_SEEDS.get(fmt)
        if builder is not None:
            seed = builder()
        elif fmt in self._GENERATED_SEED_FORMATS:
            import importlib

            mod, cls, meth = self._GENERATED_SEED_FORMATS[fmt]
            mutator = getattr(importlib.import_module(f"fuzzer_tool.core.mutations.{mod}"), cls)()
            seed = getattr(mutator, meth)(max_len=256)
        if seed is not None:
            return seed[:limit] if limit > 0 else seed

        # Generic: short random buffer
        rng = f._rng
        length = rng.randint(min(4, f.max_len), min(64, f.max_len))
        return bytes(rng.randint(0, 255) for _ in range(length))

    def _format_learner_seed(self) -> bytes | None:
        """Generate a seed from the format learner's inferred field structure.

        Uses learned field boundaries (offset, width, type) and per-position
        byte histograms to emit structurally valid seeds. Returns None when
        no learned structure with sufficient confidence is available.

        Delegates to :func:`fuzzer_tool.core.format_seed_generator.cold_start_seed`
        — the shared implementation also used by the offline
        ``tools/gen_format_seeds.py`` CLI, so the live fuzzer and offline
        seed generation agree on how a confident field turns into bytes.
        """
        f = self.f
        learner = getattr(f, "_format_learner", None)
        if learner is None:
            return None

        fields = learner.primary_fields()
        if not fields:
            return None

        from fuzzer_tool.core.format_seed_generator import cold_start_seed

        limit = getattr(f, "max_len", 0) or 0
        return cold_start_seed(fields, max_len=limit, rng=self._rng)

    def _weight_exploit_parts(
        self, meta: dict, fuzz_count: int, coverage: int, age: float, T: float
    ) -> tuple[float, float]:
        """Compute base explore/exploit, momentum, burst, and staleness factors. Returns (weight, burst_factor)."""
        explore_part = T * (1.0 / math.sqrt(fuzz_count))
        exploit_part = (1.0 + coverage * 0.5) / (1.0 + age * 0.01)
        w = explore_part * exploit_part
        momentum = meta.get("momentum", 0.0)
        w *= 1.0 + momentum * 2.0
        burst_factor = max(1.0, 1.0 + T * (5.0 - 1.0) - (age / 60.0) * T)
        staleness = fuzz_count / max(coverage + 1, 1)
        stale_threshold = 50.0 * T
        w *= 0.01 if staleness > stale_threshold else 1.0
        return w, burst_factor

    _weight_fill_left: float = float("inf")

    def _weight_cached(
        self, seed_key: str, w: float, classifications: dict | None, f
    ) -> tuple[float, float, float]:
        """Apply cached edge weights.

        The secretary rule is display-only (P2-4): its stop fires on a 1/t
        envelope, so it must not reweight seeds.
        """
        wts = f._cached_weights.get(seed_key)
        if wts is None:
            # When saturated, skip the expensive edge-tracker analyses
            # (subsumption, hitcount diversity, Wasserstein, coverage
            # proximity) and return neutral multipliers. These mainly help
            # discovery; at >= 99% saturation the corpus is already
            # well-characterised and the per-seed analysis is wasted work.
            # _saturation_gated, not the raw estimate: the gate also accounts
            # for staleness and for the stall override (see _saturation_gate).
            wts = _NEUTRAL_WEIGHTS
            if getattr(f, "_saturation_gated", False):
                f._cached_weights[seed_key] = wts
            elif seed_key in f._edge_tracker.seed_edges and f._edge_tracker.seed_edges[seed_key]:
                if self._weight_fill_left > 0:
                    self._weight_fill_left -= 1
                    wts = (
                        f._edge_tracker.compute_subsumption_weight(seed_key),
                        f._edge_tracker.compute_hitcount_diversity_weight(seed_key),
                        f._edge_tracker.compute_wasserstein_weight(seed_key),
                        f._edge_tracker.compute_coverage_proximity(seed_key),
                    )
                    f._cached_weights[seed_key] = wts
                # else: fill budget spent -- neutral for this pass, not cached,
                # so a later pass computes it (see WEIGHT_FILL_PER_PASS).
            else:
                f._cached_weights[seed_key] = wts
        sub, div, spa, cov = wts
        w *= sub * div * spa
        w *= 0.5 + cov

        if seed_key in classifications:
            cls = classifications[seed_key]["classification"]
            if cls == "keystone":
                w *= 2.0
            elif cls == "parasitic":
                w *= 0.1
        return w, sub, spa

    @staticmethod
    def _recent_edge_counts(f) -> dict[int, int] | None:
        """Fold ``f._recent_seed_edges`` into one {edge_id: window occurrences} map.

        The overlap penalty below wants ``sum(len(seed_edges & recent) for
        recent in window)``, which is by definition the number of (edge,
        window-slot) incidences -- i.e. the sum over the seed's own edges of
        how many window slots contain each. Counting it that way turns 20 set
        intersections per seed into one dict lookup per edge, folded into the
        owner-count pass that already walks the same edges.

        The window is shared by every seed in a ``_compute_weights`` pass, so
        this is built once per pass and threaded through; the intersections it
        replaces were rebuilt per seed. At the measured shape of an FFmpeg run
        (197 seeds x ~460 edges x a 20-slot window) the pass goes from 71.4ms
        to 11.6ms, and ``len(a & b)`` stops allocating a throwaway set of the
        intersection purely to read its size.

        Returns None when the window is absent or empty, which is the same
        condition the old ``hasattr`` guard tested: no window means no penalty.
        """
        recent = getattr(f, "_recent_seed_edges", None)
        if not recent:
            return None
        counts: Counter[int] = Counter()
        for edges in recent:
            counts.update(edges)
        return counts

    def _weight_edge_penalties(
        self,
        seed_key: str,
        w: float,
        fuzz_count: int,
        f,
        recent_counts: dict[int, int] | None = None,
    ) -> float:
        """Apply rare edge bonus, crowding adjustment, and overlap penalty.

        Rarity is measured in *seeds* (``_edge_owner_count``), not in bucketed
        execution hit volume (``_global_edge_hits``). The two were conflated
        here: an edge inside a hot loop accumulates hundreds of counter units
        from a single execution, so it could never fall under the old
        ``hits <= 2`` test no matter how few seeds reached it, while an edge
        touched once by one seed passed the test whether or not it was rare.
        The same conflation was fixed in ``edge_rarity_stats()``; this was the
        remaining instance, and it is the one that steered energy.

        The bonus is also applied once rather than twice. ``rare_count`` and
        ``gap_score`` were incremented under the same condition and then
        multiplied in separately as ``(1 + 0.5r)(1 + 0.3r)``, a quadratic that
        reached ~77x at r=20 with no ceiling -- enough to starve the rest of
        the queue on a seed that happens to sit on a lot of fresh code.
        """
        tracker = f._edge_tracker
        seed_edges = tracker.seed_edges.get(seed_key, set())
        if not seed_edges:
            return w
        # --edge-clusters: one branch away from a rare class (core/edge_clusters.py).
        clusters = getattr(f, "_edge_clusters", None)
        if clusters is not None:
            w *= 1.0 + RARE_EDGE_GAIN * math.log2(1.0 + clusters.near_misses(seed_key))
        vectors = getattr(self, "_pass_vectors", None)
        if vectors is not None:
            # Inside _compute_weights: the pass already indexed this set and
            # built the owner and window tables (see _EdgeVectors).
            rare_count, total_owners, overlap = vectors.stats(seed_edges)
            return self._apply_edge_penalties(
                w, fuzz_count, len(seed_edges), rare_count, total_owners, overlap
            )
        if recent_counts is None:
            recent_counts = self._recent_edge_counts(f)
        owners = tracker._edge_owner_count
        rare_threshold = RARE_EDGE_OWNERS
        recent_get = recent_counts.get if recent_counts else None
        rare_count = 0
        total_owners = 0
        overlap = 0
        # Two loop bodies rather than a per-edge branch: this runs once per
        # corpus seed per weight pass, i.e. tens of millions of iterations
        # over a fuzzing session, and the branch is loop-invariant.
        if recent_get is not None:
            for e in seed_edges:
                n = owners[e]
                total_owners += n
                if n <= rare_threshold:
                    rare_count += 1
                overlap += recent_get(e, 0)
        else:
            for e in seed_edges:
                n = owners[e]
                total_owners += n
                if n <= rare_threshold:
                    rare_count += 1
        if clusters is not None:
            rare_count = tracker.rare_edge_count(seed_key, rare_threshold + 1)
        return self._apply_edge_penalties(
            w, fuzz_count, len(seed_edges), rare_count, total_owners, overlap
        )

    @staticmethod
    def _apply_edge_penalties(
        w: float, fuzz_count: int, n_edges: int, rare_count: int, total_owners: int, overlap: int
    ) -> float:
        """The multipliers ``_weight_edge_penalties`` derives from its counts."""
        if rare_count > 0:
            # log2 rather than linear: the marginal value of the twentieth rare
            # edge on a seed is not twenty times that of the first, and a linear
            # bonus lets one seed monopolise the queue. Matches the scaling the
            # ENTROPIC schedule already uses for the same signal.
            w *= 1.0 + RARE_EDGE_GAIN * math.log2(1.0 + rare_count)

        # Crowding: how many other seeds already reach the same code. A seed
        # whose edges are reached by many others is redundant; one sitting on
        # thinly-covered edges is worth more. The old version read mean hit
        # *volume* and boosted seeds with high counts, which rewarded hot loops
        # -- the opposite of what a rarity-driven schedule wants.
        mean_owners = total_owners / n_edges
        if mean_owners > CROWDED_EDGE_OWNERS:
            w *= max(0.5, CROWDED_EDGE_OWNERS / mean_owners)
        elif mean_owners < 1.5 and fuzz_count > 10:
            # Thinly covered but already heavily fuzzed: diminishing returns.
            w *= 0.7

        if overlap > 0:
            w *= max(0.3, 1.0 - (overlap / max(n_edges, 1)) * 0.5)
        return w

    def _weight_entropy_and_distance(
        self,
        seed: bytes,
        seed_key: str,
        meta: dict,
        w: float,
        f,
        entropy_map: dict | None = None,
        mean_entropy: float = 0.0,
        max_d: float = 0.0,
    ) -> float:
        """Apply Shannon entropy bonus and directed distance weight.

        Args:
            entropy_map: Pre-computed {seed_key: entropy} dict from _compute_weights.
            mean_entropy: Pre-computed mean entropy across all seeds.
            max_d: Pre-computed max_distance for normalization.
        """
        # Use pre-computed entropy if available, else compute on the fly
        if entropy_map is not None:
            seed_sh = entropy_map.get(seed_key, 0.0)
        else:
            seed_sh = f._edge_tracker.shannon_entropy_seed(seed_key)

        if seed_sh > 0 and len(f._edge_tracker.seed_hit_counts) >= 3:
            # Use pre-computed mean if available, else fall back to cached computation
            effective_mean = mean_entropy if mean_entropy > 0 else self._cached_mean_entropy(f)

            if effective_mean > 0:
                deviation = abs(seed_sh - effective_mean) / max(effective_mean, 0.01)
                w *= 1.0 + min(deviation, 1.0) * 0.5

        if f._distance:
            w = self._weight_distance(meta, w, f, max_d)
        return w

    @staticmethod
    def _weight_distance(meta: dict, w: float, f, max_d: float) -> float:
        """Directed-fuzzing distance weight, annealed from flat to exp(-5*d)."""
        seed_dist = meta.get("avg_distance", max_d if max_d > 0 else f._distance.max_distance)
        if max_d <= 0:
            max_d = f._distance.max_distance
        norm_dist = min(seed_dist / max_d, 1.0) if max_d > 0 else 0.5
        alpha = min(f._anneal_progress * 2, 1.0)
        w *= (1.0 - alpha) + alpha * math.exp(-norm_dist * 5.0 * alpha)
        return w

    def _cached_mean_entropy(self, f) -> float:
        """Mean positive per-seed entropy, recomputed only when seed count changes."""
        if not hasattr(self, "_mean_seed_entropy"):
            self._mean_seed_entropy = 0.0
            self._mean_entropy_cache_key = -1
        cache_key = len(f._edge_tracker.seed_hit_counts)
        if cache_key != self._mean_entropy_cache_key:
            # Cache per-key results so each seed is computed once; the
            # old list-comprehension called shannon_entropy_seed() twice
            # per key (filter + value), which dominates weight passes.
            hit_counts = f._edge_tracker.seed_hit_counts
            ent_map = {k: f._edge_tracker.shannon_entropy_seed(k) for k in hit_counts}
            entropies = [v for v in ent_map.values() if v > 0]
            self._mean_seed_entropy = sum(entropies) / len(entropies) if entropies else 0.0
            self._mean_entropy_cache_key = cache_key
        return self._mean_seed_entropy

    def _weight_static_features(self, seed: bytes, coverage: int, w: float, f) -> float:
        """Apply PPMD novelty and hot function density bonuses."""
        ppmd = getattr(f, "_ppmd", None)
        if ppmd and ppmd.enabled:
            w *= 1.0 + ppmd.compute_seed_novelty(seed) * 0.5

        qp = getattr(f, "_qp", None)
        if qp and qp.enabled:
            w *= 1.0 + qp.compute_seed_novelty(seed) * 0.5

        if f._profile.hot_functions and f._profile.functions:
            # Cache hot/all density — they depend only on the profile, not
            # the seed. Without caching, these sums (over 691 functions)
            # are recomputed 1404×27 = 38K times per weight pass.
            if not hasattr(f, "_hot_density_cache"):
                f._hot_density_cache = {}
            cache_key = (id(f._profile.hot_functions), id(f._profile.functions))
            cached = f._hot_density_cache.get(cache_key)
            if cached is None:
                hot_density = sum(
                    f._profile.functions[fn].branch_density
                    for fn in f._profile.hot_functions
                    if fn in f._profile.functions
                ) / max(len(f._profile.hot_functions), 1)
                all_density = sum(fi.branch_density for fi in f._profile.functions.values()) / max(
                    len(f._profile.functions), 1
                )
                f._hot_density_cache[cache_key] = (hot_density, all_density)
            else:
                hot_density, all_density = cached
            if all_density > 0 and coverage > 0:
                hotness_ratio = hot_density / all_density
                w *= 1.0 + (hotness_ratio - 1.0) * min(coverage / 50.0, 1.0)
        return w

    def _weight_length_and_cross_target(self, seed: bytes, meta: dict, w: float, f) -> float:
        """Apply hamming, length-productivity, and cross-target bonuses."""
        hd = meta.get("hamming_distance", -1)
        if hd == 0:
            w *= 0.1
        elif 0 < hd <= 2:
            w *= 0.5

        if hasattr(f, "_length_tracker") and f._length_tracker:
            prod = f._length_tracker.length_productivity(len(seed))
            w *= 0.5 + min(prod, 2.0) * 0.75

        xt = self._pass_xtarget
        if xt is _XT_UNSET:
            xt = self._cross_target_gap(f)
        if xt is None:
            return w
        min_target, factor = xt
        seed_targets = f._edge_tracker.seed_target_edges.get(f._seed_key(seed), {})
        if seed_targets.get(min_target):
            w *= factor
        return w

    @staticmethod
    def _cross_target_gap(f) -> tuple[str, float] | None:
        """(least-covered target, weight factor), or None when no gap.

        Seed-independent, so a weight pass computes it once.
        """
        # getattr: runs once per pass even when no seed reaches the bonus, so
        # stand-in fuzzers without multi-target fields must read as off.
        tracker = getattr(f, "_edge_tracker", None)
        if not (getattr(f, "multi_targets", False) and tracker and tracker.target_cumulative_edges):
            return None
        target_edges = f._edge_tracker.target_cumulative_edges
        if len(target_edges) <= 1:
            return None
        counts = {t: len(e) for t, e in target_edges.items()}
        min_target = min(counts, key=counts.get)
        gap = counts[max(counts, key=counts.get)] - counts[min_target]
        if gap <= 0:
            return None
        return min_target, 1.0 + min(gap / max(counts[min_target], 1), 1.0)

    def _weight_overlap_density(self, seed_key: str, w: float, f) -> float:
        """Apply overlap-density-based weight modifier.

        Seeds with high pairwise edge-set overlap (similar coverage to many
        other seeds) are penalised; seeds with low overlap are boosted.

        Uses pre-computed overlap density from the FMM-clustered cache
        (``_overlap_density_cache``).  A no-op when the feature is disabled.
        """
        od = getattr(f, "_overlap_density_cache", None)
        if od is None or not getattr(f, "_use_overlap_density", False):
            return w
        density = od.get(seed_key)
        if density is None:
            return w
        blend = getattr(f, "_overlap_density_blend", 0.5)
        # Map: density 0 → modifier 1.5 (boost), density 1 → modifier 0.5 (penalty)
        modifier = 1.0 + blend * (0.5 - density)
        return w * max(modifier, 0.1)

    def _weight_fractal_diversity(self, seed: bytes, w: float, f) -> float:
        """Boost seeds on a fractal Voronoi boundary in content-hash space.

        Reuses the deterministic partition in ``core/fractal_partition``
        (Approach C): a seed whose content hash sits on a partition
        "coastline" is one a small content change could plausibly have
        pushed into a neighboring cluster, so it is mildly boosted as a
        cheap counter to mode collapse toward one region of the corpus's
        own hash space.

        This intentionally says nothing about program or coverage
        structure -- only about spread across a partition of content
        hashes -- unlike the bitmap-remapping idea from
        ``docs/handover/handover_pending_2026-09-06.md``'s Approach B,
        which would inherit the same lack of signal
        ``EdgeTracker.compute_coverage_proximity`` already documents for
        edge-id adjacency (see that method's docstring): edge/bitmap
        positions come from a hash and carry no spatial meaning, whereas a
        seed's content hash is exactly what it claims to be.

        A no-op unless ``--fractal-diversity`` is set.
        """
        if not getattr(f, "_use_fractal_diversity", False):
            return w
        from fuzzer_tool.core.fractal_partition import crosses_boundary

        depth = getattr(f, "_fractal_diversity_depth", 3)
        bonus = getattr(f, "_fractal_diversity_bonus", 1.3)
        if crosses_boundary(seed, depth):
            return w * bonus
        return w

    def _weight_validity(self, meta: dict, w: float, f) -> float:
        """Boost seeds the target accepted (Zest validity channel).

        A boost rather than a gate: an invalid seed is often the shortest
        path to a branch inside the parser, so validity ranks the corpus
        and never excludes from it. A no-op when --reject-code is unset --
        every seed is then unclassified and the metadata key is absent.
        """
        valid = meta.get("valid")
        if valid is None or not valid:
            return w
        return w * VALID_SEED_BONUS

    def _c11_range(self, f) -> tuple[int, int] | None:
        """(min, max) measured c11 over the corpus, once per pass; None = off.

        Off without --c11 and during stall recovery, where AFL++ drops the
        factor too (starved: more variability, not more focus).
        """
        if getattr(f, "_c11", None) is None or getattr(f, "_stall_recovery_active", False):
            return None
        return c11_bounds(m.get("c11", 0) for m in f.seed_meta.values())

    def _weight_c11(self, meta: dict, w: float, c11_range: tuple[int, int] | None) -> float:
        """AFL++ C11 factor (1.1 + 0.9 t^2) for a seed with measured locals."""
        if c11_range is None:
            return w
        return w * c11_weight(meta.get("c11", 0), *c11_range)

    def _density_table(self, corpus: list[bytes], seed_keys: list) -> dict[str, float]:
        """--density-weight factor per seed key, once per pass; empty when off.

        Edges hit (``seed_edges``) per bit, ranked over the corpus
        (core/edge_density.py): 0.5x least dense .. 2x densest.
        """
        f = self.f
        if getattr(f, "_density_weight", Switch.OFF) is not Switch.ON:
            return {}

        n = len(corpus)
        keys = [sk or f._seed_key(s) for sk, s in zip(seed_keys, corpus, strict=True)]
        seed_edges = f._edge_tracker.seed_edges
        edges = np.fromiter((len(seed_edges.get(k) or ()) for k in keys), np.int64, n)
        nbytes = np.fromiter(map(len, corpus), np.int64, n)
        return dict(zip(keys, density_factors(edges, nbytes).tolist(), strict=True))

    def _weight_fake_novelty(self, meta: dict, w: float) -> float:
        """Demote seeds whose mutants flood the corpus (BranchTrap fake paths)."""
        return w * fake_novelty_factor(meta["fuzz_count"], meta.get("child_count", 0))

    def _weight_lineage_backtrack(
        self, seed_key: str, w: float, fuzz_count: int, f, key_to_seed: dict
    ) -> float:
        """Back off to shallower lineage when a branch stops producing edges.

        Depth-first drift is a known failure mode for coverage-guided
        fuzzing: each new seed is a child of the last interesting one, so
        selection walks steadily deeper down one lineage branch. When that
        branch saturates, continued mutation refines an already-explored
        region while whole sibling branches go untouched.

        This detects an exhausted branch — a seed whose lineage subtree has
        gained no coverage since the last credit reset, and which has been
        fuzzed enough times that the absence is evidence rather than noise —
        and geometrically penalises it by depth. Weight therefore shifts back
        toward the root, so the next pick is more likely to come from a
        shallow seed with unexplored siblings. That is the "backtrack": not
        an explicit jump, but a bias that makes descending a dead branch
        progressively less attractive.

        Seeds whose subtree is still producing coverage are untouched, so a
        productive deep branch keeps its weight.

        No-op unless ``--lineage-backtrack`` is set (requires ``--lineage``).
        """
        if not getattr(f, "_use_lineage_backtrack", False):
            return w
        tree = getattr(f, "_lineage", None)
        if tree is None:
            return w
        node = tree.nodes.get(seed_key)
        if node is None or node.depth <= 0:
            return w
        # --lineage-exhaust: O(1) incremental flag replaces the subtree DFS.
        if getattr(f, "_lineage_exhaust", False):
            if not node.exhausted:
                return w
            return w * max(f._lineage_backtrack_decay**node.depth, 0.05)

        # Require enough fuzzing before treating "no new edges" as signal.
        min_fuzz = getattr(f, "_lineage_backtrack_min_fuzz", 8)
        if fuzz_count < min_fuzz:
            return w

        def _coverage_fn(k: str) -> tuple[int, int]:
            seed = key_to_seed.get(k)
            meta = f.seed_meta.get(seed, {}) if seed is not None else {}
            return (
                meta.get("coverage_edges", 0),
                meta.get("coverage_edges_baseline", 0),
            )

        try:
            credit = tree.recent_credit(seed_key, _coverage_fn)
        except (AttributeError, KeyError, TypeError):
            return w
        if credit > 0.0:
            return w  # branch still productive — leave it alone

        decay = getattr(f, "_lineage_backtrack_decay", 0.7)
        return w * max(decay**node.depth, 0.05)

    def _saturation_gate(self) -> bool:
        """Return whether the discovery analyses should be skipped this pass.

        The gate exists so a fully characterised corpus does not pay for
        subsumption, hit-count diversity, Wasserstein and coverage-proximity
        analysis it cannot learn from. Three things keep it from latching on:

        1. The cached estimate was invalidated ONLY when a new edge arrived
           (``Fuzzer._saturation = None``). With the gate on, the picker is
           worse at finding new edges, so the one event that could clear the
           gate is the one the gate makes less likely. It is now also
           recomputed every ``SATURATION_REFRESH_EXECS`` executions.
        2. Chao2 reports saturation 1.0 for any plateau, not only for a truly
           exhausted universe -- measured: 60 seeds drawn from a closed
           500-edge universe give exactly 1.0, and so does a single starved
           seed. So the gate turned itself on at precisely the moment the
           discovery signals were most needed. After
           ``SATURATION_STALL_EXECS`` without new coverage the gate is forced
           off regardless of the estimate.
        3. ``_cached_weights`` is only ever populated on absence, so the
           neutral tuples written while saturated survived the gate turning
           off and kept those seeds neutral for the rest of the run. The
           cache is flushed whenever the gate flips, in either direction.
        4. All three of the above still leave the gate on a positive feedback
           path -- engaging suppresses the analyses that produce the new
           coverage that would clear it -- and (1) and (2) are both timers
           keyed on that suppressed signal. The duty cycle is now bounded
           outright: at most ``SATURATION_MAX_GATED_EXECS`` continuously
           engaged, then at least ``SATURATION_MIN_UNGATED_EXECS`` released
           before it may re-engage. Note this is deliberately *not* ordinary
           hysteresis; see the constants for why release-below-engage is the
           wrong shape for a loop with this sign.
        5. Chao2 undercounts a power-law tail. While the seeds-per-edge
           spectrum fits Zipf and the Heaps elasticity is at least
           ``ZIPF_GROWTH_BETA``, the gate does not engage.
        6. Under ``--recurrence`` a TRAPPED verdict (the exec stream replays a
           limit cycle without finds) is a loop, not saturation: the gate is
           forced off at once instead of waiting ``SATURATION_STALL_EXECS``.

        Returns:
            True when the expensive per-seed analyses should be skipped.
        """
        f = self.f
        sat = getattr(f, "_saturation", None)
        last_eval = getattr(f, "_saturation_exec", None)
        exec_count = getattr(f, "exec_count", 0)
        if sat is None or last_eval is None or exec_count - last_eval >= SATURATION_REFRESH_EXECS:
            gt = f._edge_tracker.good_turing_estimate()
            sat = gt.get("saturation", 0.0)
            f._saturation = sat
            # First evaluation only: stamp it phase-late so the refresh lattice
            # leaves the 2000-multiples (core/cadence.py). The gap between
            # refreshes only grows, so the minimum spacing is unchanged.
            f._saturation_exec = exec_count + (
                phase_of("seed_picker.saturation", SATURATION_REFRESH_EXECS)
                if last_eval is None
                else 0
            )
            # Fit only when the gate would engage: early runs refresh on
            # every new edge and pay nothing.
            f._saturation_growing = sat >= SATURATION_GATE and self._zipf_growing()

        was_gated = getattr(f, "_saturation_gated", False)
        # None until the gate has flipped at least once, so the off-time floor
        # below cannot delay the FIRST engagement (there is nothing to protect
        # yet, and exec_count starts at 0).
        flipped_at = getattr(f, "_saturation_gate_exec", None)
        gated = sat >= SATURATION_GATE and not getattr(f, "_saturation_growing", False)
        if gated:
            since_edge = exec_count - getattr(f, "_last_new_edge_exec", 0)
            if since_edge >= SATURATION_STALL_EXECS or self._trapped():
                gated = False
            elif (
                was_gated
                and flipped_at is not None
                and exec_count - flipped_at >= SATURATION_MAX_GATED_EXECS
            ):
                # On-time cap: forced release so the loop cannot latch.
                gated = False
        if (
            gated
            and not was_gated
            and flipped_at is not None
            and exec_count - flipped_at < SATURATION_MIN_UNGATED_EXECS
        ):
            # Off-time floor: the analyses have not had long enough to move
            # the estimate, so re-engaging now would undo the forced release.
            gated = False

        if gated != was_gated:
            # Entries cached under the previous gate carry the wrong kind of
            # value: neutral tuples if it was on, full analyses if it was off.
            f._cached_weights = {}
            f._saturation_gated = gated
            f._saturation_gate_exec = exec_count
        return gated

    def _trapped(self) -> bool:
        """True when --recurrence reads the exec stream as a limit cycle."""
        rec = getattr(self.f, "_recurrence", None)
        return getattr(rec, "verdict", None) is Recurrence.TRAPPED

    def _zipf_growing(self) -> bool:
        """True while the edge tail is Zipf and discovery still grows (Heaps)."""
        tracker = self.f._edge_tracker
        if tracker.zipf_estimate().law is not TailLaw.POWER_LAW:
            return False

        heaps = tracker.heaps_estimate()
        return heaps is not None and heaps.beta >= ZIPF_GROWTH_BETA and heaps.r2 >= ZIPF_GROWTH_R2

    def _compute_weights(self, now: float) -> list[float]:
        f = self.f
        corpus = f.corpus
        n = len(corpus)
        weights = [1.0] * n
        pareto_scores: list[tuple[float, float, float]] = [(1.0, 1.0, 1.0)] * n
        # Wide corpora: spread the per-seed edge analyses over several passes
        # instead of stalling the first pick for minutes.
        self._weight_fill_left = (
            WEIGHT_FILL_PER_PASS if n > LAZY_WEIGHT_MIN_CORPUS else float("inf")
        )

        _saturated = self._saturation_gate()

        if not _saturated and (
            not hasattr(f, "_classify_cache") or due(f.exec_count, 100, "seed_picker.classify")
        ):
            f._classify_cache = f._edge_tracker.classify_seeds()
        classifications = getattr(f, "_classify_cache", {})

        T = f._temperature
        seed_meta = f.seed_meta

        # Phase 1: extract metadata into parallel arrays for vectorized math.
        # The extraction is unconditional. It used to sit INSIDE the numpy try
        # block, so an ImportError left has_meta all-False, and the phase-2
        # loop below -- which skips any seed without metadata -- did nothing
        # at all: every weight stayed 1.0 and seed selection silently degraded
        # to uniform random. numpy is a hard dependency, so this was only ever
        # a defensive path, but a defensive path that disables the scheduler
        # without a symptom is worse than no defensive path.
        has_meta, seed_keys, entropy_map, entropy_sum, entropy_count, cols, meta_indices = (
            self._extract_meta(now)
        )
        if meta_indices:
            self._apply_exploit(weights, pareto_scores, meta_indices, cols, T)

        self._refresh_overlap(_saturated, n)

        # Pre-compute mean entropy once
        mean_entropy = entropy_sum / entropy_count if entropy_count > 0 else 0.0

        # Pre-compute max_distance once (avoids repeated property access)
        max_d = f._distance.max_distance if f._distance else 0.0

        # LCA-based lineage diversity multipliers (Query 3): a seed whose
        # lineage subtree is far from a sampled set of peers gets a small
        # weight boost (mult = 1.0 + 0.5 * diversity, diversity in [0, 1]).
        # Skip when saturated: this pass is O(n) with LCA queries and only
        # helps exploratory scheduling, not exploitation at saturation.
        lineage_div = self._lineage_diversity(_saturated, n, seed_keys)

        # Phase 2: apply remaining per-seed weight functions (dict lookups, set ops)
        # Built once per pass: lineage backtracking resolves subtree keys back
        # to seeds to read their coverage meta.
        bt_key_to_seed = self._backtrack_keymap(seed_keys)
        # Window occurrence counts, folded once per pass rather than
        # re-intersected per seed. See _recent_edge_counts.
        # Built once per pass for the per-seed edge reductions; cleared in
        # finally so a call outside this pass never reads stale tables. The
        # window Counter is only the scalar path's input, so it is skipped
        # when the vectors carry the window instead.
        self._pass_vectors = self._prepare_edge_vectors(f, corpus, has_meta, seed_keys)
        recent_counts = self._recent_edge_counts(f) if self._pass_vectors is None else None
        self._pass_xtarget = self._cross_target_gap(f)
        # Seed-independent: decided once per pass, not per seed.
        is_pareto4d = (
            getattr(f, "_use_overlap_density", False)
            and getattr(f, "_overlap_mode", "") == "pareto4d"
        )
        c11_range = self._c11_range(f)
        density = self._density_table(corpus, seed_keys)
        try:
            for i, seed in enumerate(corpus):
                if not has_meta[i]:
                    continue
                meta = seed_meta.get(seed)
                fuzz_count = max(meta["fuzz_count"], 1)
                sk = seed_keys[i] or f._seed_key(seed)
                w = weights[i]

                w, sub, spa = self._weight_cached(sk, w, classifications, f)
                w = self._weight_edge_penalties(sk, w, fuzz_count, f, recent_counts)
                w = self._weight_entropy_and_distance(
                    seed, sk, meta, w, f, entropy_map, mean_entropy, max_d
                )
                w = self._weight_static_features(seed, meta["coverage_edges"], w, f)
                w = self._weight_length_and_cross_target(seed, meta, w, f)
                w = self._weight_overlap_density(sk, w, f)
                w = self._weight_fractal_diversity(seed, w, f)
                w = self._weight_validity(meta, w, f)
                w = self._weight_fake_novelty(meta, w)
                w = self._weight_c11(meta, w, c11_range)
                w *= density.get(sk, 1.0)
                w *= lineage_div.get(sk, 1.0)
                w = self._weight_lineage_backtrack(sk, w, fuzz_count, f, bt_key_to_seed)

                weights[i] = max(w, 1e-6)
                bf = pareto_scores[i][1]
                if is_pareto4d:
                    od = f._overlap_density_cache.get(sk, 0.5)
                    pareto_scores[i] = (sub, bf, spa, od)
                else:
                    pareto_scores[i] = (sub, bf, spa)
        finally:
            self._pass_vectors = None
            self._pass_xtarget = _XT_UNSET

        self._apply_front_bonus(weights, pareto_scores)
        return weights

    def _prepare_edge_vectors(self, f, corpus, has_meta, seed_keys) -> _EdgeVectors | None:
        """Index this pass's seed edge sets and build the per-edge tables.

        None (scalar path) for a tracker without per-seed sets or owner
        counts -- the stand-ins some tests build.
        """
        tracker = f._edge_tracker
        seed_edges = getattr(tracker, "seed_edges", None)
        owners = getattr(tracker, "_edge_owner_count", None)
        if not isinstance(seed_edges, dict) or owners is None:
            return None
        vectors = getattr(self, "_edge_vectors", None)
        if vectors is None:
            vectors = self._edge_vectors = _EdgeVectors()
        sets = []
        for i, seed in enumerate(corpus):
            if not has_meta[i]:
                continue
            edges = seed_edges.get(seed_keys[i] or f._seed_key(seed))
            if edges:
                sets.append(edges)
        recent = getattr(f, "_recent_seed_edges", None) or ()
        drain = getattr(tracker, "drain_owner_changes", None)
        vectors.prepare(
            sets,
            owners,
            [e for e in recent if e],
            getattr(f, "_edge_clusters", None),
            changes=drain() if drain is not None else None,
        )
        return vectors

    def _extract_meta(self, now: float) -> tuple:
        """Phase 1: one pass over the corpus collecting metadata columns and entropy.

        Returns (has_meta, seed_keys, entropy_map, entropy_sum, entropy_count,
        (fuzz, cov, age, momentum) lists, meta_indices).
        """
        f = self.f
        corpus = f.corpus
        seed_meta = f.seed_meta
        n = len(corpus)
        has_meta = [False] * n

        # Pre-compute seed keys and entropy for all seeds in one pass
        seed_keys = [None] * n
        entropy_map = {}
        entropy_sum = 0.0
        entropy_count = 0

        fuzz_list = []
        cov_list = []
        age_list = []
        mom_list = []
        meta_indices = []

        for i, seed in enumerate(corpus):
            meta = seed_meta.get(seed)
            if meta is None:
                continue
            has_meta[i] = True
            meta_indices.append(i)
            fuzz_list.append(max(meta["fuzz_count"], 1))
            cov_list.append(meta["coverage_edges"])
            age_list.append(now - meta["added_at"])
            mom_list.append(meta.get("momentum", 0.0))

            # Pre-compute seed key and entropy in same pass
            sk = f._seed_key(seed)
            seed_keys[i] = sk
            ent = f._edge_tracker.shannon_entropy_seed(sk)
            if ent > 0:
                entropy_map[sk] = ent
                entropy_sum += ent
                entropy_count += 1

        cols = (fuzz_list, cov_list, age_list, mom_list)
        return has_meta, seed_keys, entropy_map, entropy_sum, entropy_count, cols, meta_indices

    def _apply_exploit(
        self,
        weights: list[float],
        pareto_scores: list,
        meta_indices: list[int],
        cols: tuple,
        T: float,
    ) -> None:
        """Write the vectorized explore/exploit/burst terms into *weights*/*pareto_scores*."""
        fuzz_list, cov_list, age_list, mom_list = cols
        try:
            import numpy as _np

            fuzz_arr = _np.array(fuzz_list, dtype=_np.float64)
            cov_arr = _np.array(cov_list, dtype=_np.float64)
            age_arr = _np.array(age_list, dtype=_np.float64)
            mom_arr = _np.array(mom_list, dtype=_np.float64)

            # Vectorized _weight_exploit_parts
            explore = T * (1.0 / _np.sqrt(fuzz_arr))
            exploit = (1.0 + cov_arr * 0.5) / (1.0 + age_arr * 0.01)
            w_vec = explore * exploit
            w_vec *= 1.0 + mom_arr * 2.0
            burst_vec = _np.maximum(1.0, 1.0 + T * 4.0 - (age_arr / 60.0) * T)
            staleness = fuzz_arr / _np.maximum(cov_arr + 1, 1)
            stale_mask = staleness > 50.0 * T
            w_vec[stale_mask] *= 0.01

            # Write back vectorized results
            for j, idx in enumerate(meta_indices):
                weights[idx] = float(w_vec[j])
                pareto_scores[idx] = (1.0, float(burst_vec[j]), 1.0)
        except ImportError:
            # Scalar equivalent, through the same helper the vector math
            # above mirrors, so the two definitions cannot drift.
            for j, idx in enumerate(meta_indices):
                w_scalar, burst_scalar = self._weight_exploit_parts(
                    {"momentum": mom_list[j]},
                    fuzz_list[j],
                    cov_list[j],
                    age_list[j],
                    T,
                )
                weights[idx] = w_scalar
                pareto_scores[idx] = (1.0, burst_scalar, 1.0)

    def _refresh_overlap(self, saturated: bool, n: int) -> None:
        """Refresh f._overlap_density_cache (FMM pairwise overlap) before phase 2."""
        f = self.f
        corpus = f.corpus

        # Compute FMM-clustered pairwise overlap density if enabled.
        # This runs before Phase 2 so the per-seed loop can consume it.
        # Skip when saturated: overlap density mainly helps discovery, and
        # at >= 99% saturation the corpus is already well-characterised.
        if not saturated and getattr(f, "_use_overlap_density", False) and n >= 3:
            all_keys: list[str] = []
            for s in corpus:
                all_keys.append(f._seed_key(s))
            od_result = f._edge_tracker.compute_overlap_density(
                all_keys, min_jaccard=getattr(f, "_overlap_min_jaccard", 0.25)
            )
            f._overlap_density_cache = od_result[0]
        else:
            f._overlap_density_cache = {}

    def _lineage_diversity(self, saturated: bool, n: int, seed_keys: list) -> dict[str, float]:
        """LCA lineage-diversity multiplier per seed key; {} when disabled or saturated."""
        f = self.f
        corpus = f.corpus
        lineage_div: dict[str, float] = {}
        if saturated or not f._use_lineage or getattr(f, "_lineage", None) is None or n < 2:
            return lineage_div

        tree = f._lineage
        max_depth = max((node.depth for node in tree.nodes.values()), default=0)
        if max_depth <= 0:
            return lineage_div

        # seed_keys was filled by the pre-compute pass above; only
        # seeds without metadata are still None, so re-hashing the
        # whole corpus here was redundant.
        all_sk = [
            sk if sk is not None else f._seed_key(s)
            # strict=True: seed_keys is built as [None] * len(corpus)
            # at the top of this pass, so the lengths are structurally
            # equal and a mismatch means the pre-compute pass has been
            # broken. Silently truncating to the shorter of the two
            # would drop seeds from the diversity pool without a
            # symptom.
            for sk, s in zip(seed_keys, corpus, strict=True)
        ]
        return self._lca_diversity(tree, all_sk, max_depth)

    def _lca_diversity(self, tree, all_sk: list[str], max_depth: int) -> dict[str, float]:
        """Per-seed 1 + 0.5 * normalised mean LCA distance to a shared sampled peer pool."""
        f = self.f
        lineage_div: dict[str, float] = {}
        rng = getattr(f, "_rng", None)
        sample_cap = 64
        # Draw the peer pool once per pass instead of rebuilding
        # `[k for k in all_sk if k != sk_i]` for every seed: that was
        # O(n^2) list construction to keep sample_cap entries of it
        # (81ms/pass at n=2000). Peers are now shared across seeds
        # within a pass rather than drawn independently per seed --
        # this is a diversity heuristic averaged over the pool, and
        # the pool is redrawn on the next pass, so the estimate stays
        # unbiased across passes while costing O(n).
        n_sk = len(all_sk)
        if rng is not None and n_sk > sample_cap + 1:
            pool_idx = rng.sample(n_sk, sample_cap + 1)
        else:
            pool_idx = range(n_sk)
        pool_idx = list(pool_idx)
        # Seed i's sample is the pool minus i, capped at sample_cap: pool
        # members see the other sample_cap entries, non-members see
        # pool[:sample_cap]. Per-seed totals to the whole pool come from one
        # O(n) peer_distance_sums() pass (n=4000: 658 -> 8.9 ms vs 64
        # pairs/seed through batch LCA); non-members subtract the
        # dropped last entry, members subtract themselves (distance 0).
        full = tree.peer_distance_sums([all_sk[j] for j in pool_idx])
        members = set(pool_idx)
        last = {}
        if len(pool_idx) > sample_cap and len(members) < n_sk:
            last = tree.peer_distance_sums([all_sk[pool_idx[sample_cap]]])
        scale = 2.0 * max_depth
        for i, sk_i in enumerate(all_sk):
            total, m = full.get(sk_i, (0, 0))
            if i in members:
                m -= sk_i in tree.nodes
            else:
                lt, lm = last.get(sk_i, (0, 0))
                total, m = total - lt, m - lm
            avg = total / m if m else 0.0
            lineage_div[sk_i] = 1.0 + 0.5 * min(avg / scale, 1.0)
        return lineage_div

    def _backtrack_keymap(self, seed_keys: list) -> dict:
        """Seed-key -> seed map for lineage backtracking; {} when disabled."""
        f = self.f
        if getattr(f, "_use_lineage_backtrack", False) and getattr(f, "_lineage", None):
            return {(seed_keys[i] or f._seed_key(s)): s for i, s in enumerate(f.corpus)}
        return {}

    def _apply_front_bonus(self, weights: list[float], pareto_scores: list) -> None:
        """Double weights on the Pareto front, halve the rest."""
        if len(pareto_scores) >= 3:
            front = self._pareto_front(pareto_scores, window=100)
            front_set = front  # already a set
            for i in range(len(weights)):
                weights[i] *= 2.0 if i in front_set else 0.5

    @staticmethod
    def _pareto_front(scores: list[tuple[float, ...]], window: int = 100) -> set[int]:
        """Indices of the maximal points of the last *window* scores.

        Dominance is **non-strict** in both directions: equal points dominate
        each other, so among a group of identical scores exactly one survives
        (the lowest index, since the sort is stable). That is the behaviour
        this function has always had and it is kept deliberately, but it
        interacts with two cases that are worth naming rather than
        rediscovering:

        * Seeds with no metadata carry the placeholder ``(1.0, 1.0, 1.0)``
          from the caller. An absence of evidence is not a maximal point;
          under strict dominance every such seed would land on the front.
        * Under ``_saturation_gated`` the cached weights are forced to
          ``(1.0, 1.0, 1.0, 0.5)``, so ``sub`` and ``spa`` are constant for
          every seed and the score collapses onto the burst-factor axis
          alone. The front is then a single seed, which takes the caller's
          ``x2.0`` while the whole rest of the corpus takes ``x0.5``.

        Neither is fixed here. Excluding placeholder-scored seeds would
        require the caller to pass an eligibility mask, because a genuinely
        computed all-ones score (the saturated case) is indistinguishable from
        the placeholder at this boundary -- which is a design change, not a
        correctness fix, and does not belong in the same commit as one.
        """
        n = len(scores)
        start = max(0, n - window)
        indices = list(range(start, n))
        if not indices:
            return set()

        dims = len(scores[indices[0]]) if scores else 3

        # One exact dominance test at every dimensionality.
        #
        # This replaces a `dims <= 3` rolling-max sweep that was not a maxima
        # computation. After sorting by the first coordinate descending, a
        # point is non-dominated iff no earlier point dominates it in the
        # remaining two coordinates -- a 2-D staircase query. The sweep tested
        # against `(max_b, max_c)`, the componentwise maximum of the accepted
        # set, which is not a member of that set and rejects points nothing
        # actually dominates. Minimal witness:
        #
        #     [(1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.9, 0.5, 0.5)]
        #
        # returned {0, 1}; point 2 loses on c to the first and on b to the
        # second, so neither dominates it. Measured over 200 random windows of
        # 100 points: 38.9% of maximal points dropped on continuous scores,
        # 43.3% once scores are quantised, which is the realistic regime. The
        # decisive argument is not the rate but that the 4-D branch beside it
        # was exact, so the two disagreed on the same data and
        # `--overlap-mode pareto4d` silently switched between them.
        #
        # Cost at window=100: 24.1us for the sweep against 226.4us for the
        # exact test, called on the cached-weights cadence (every 100 execs),
        # i.e. ~2us/exec amortised -- under the noise floor of _pick_seed. If
        # the window is ever raised past ~1000, the correct O(N log N) 3-D
        # sweep is to keep the accepted (b, c) staircase sorted by b and test
        # a candidate with one bisect. Do not write that at this window size.
        indices.sort(key=lambda i: (-scores[i][0],))
        tail = range(1, dims)
        pareto: list[int] = []
        for i in indices:
            si = scores[i]
            # Sorted descending on coordinate 0, so every already-accepted j
            # satisfies scores[j][0] >= si[0] and only the tail needs testing.
            dominated = False
            for j in pareto:
                sj = scores[j]
                if all(sj[d] >= si[d] for d in tail):
                    dominated = True
                    break
            if not dominated:
                # Conversely i can only dominate an earlier j when their
                # leading coordinates are equal.
                pareto = [
                    j
                    for j in pareto
                    if scores[j][0] != si[0] or not all(si[d] >= scores[j][d] for d in tail)
                ]
                pareto.append(i)
        return set(pareto)

    def _pick_from_pareto_front(self, weights: list[float], now: float) -> bytes:
        f = self.f
        # _cached_weights is lazy-initialized by weighted_pick_seed; the Elo
        # 'pareto' strategy reaches this directly, so ensure it exists.
        if not hasattr(f, "_cached_weights"):
            f._cached_weights = {}
        if not hasattr(f, "_cdf_cache"):
            f._cdf_cache = {}
        if len(f.corpus) < 3 or not f.seed_meta:
            return _cdf_pick(f.corpus, weights, f._cdf_cache, "corpus", f._rng)

        # Cache Pareto scores - recompute every 100 execs or when corpus changes
        cache_key = len(f.corpus)
        use_pareto4d = (
            getattr(f, "_use_overlap_density", False)
            and getattr(f, "_overlap_mode", "") == "pareto4d"
        )
        if (
            not hasattr(f, "_pareto_cache")
            or f._pareto_cache_key != cache_key
            or due(f.exec_count, 100, "seed_picker.pareto")
        ):
            self._rebuild_pareto(now, cache_key, use_pareto4d)

        front = f._pareto_front_cache

        if len(front) >= 2:
            # The front slice is rebuilt from two objects that are themselves
            # cached (the front set and the weight vector), so it is rebuilt
            # only when one of them is replaced. Without this the slice --
            # and therefore its CDF -- would be a fresh list on every pick
            # and the cache below could never hit.
            slice_entry = getattr(f, "_front_slice_cache", None)
            if slice_entry is None or slice_entry[0] is not front or slice_entry[1] is not weights:
                front_indices = sorted(front)
                front_weights = [weights[i] for i in front_indices]
                front_seeds = [f.corpus[i] for i in front_indices]
                slice_entry = (front, weights, front_seeds, front_weights)
                f._front_slice_cache = slice_entry
            _fr, _w, front_seeds, front_weights = slice_entry
            return _cdf_pick(front_seeds, front_weights, f._cdf_cache, "front", f._rng)
        else:
            return _cdf_pick(f.corpus, weights, f._cdf_cache, "corpus", f._rng)

    def _rebuild_pareto(self, now: float, cache_key: int, use_pareto4d: bool) -> None:
        """Recompute per-seed Pareto scores and the cached front (cold path).

        Only the last PARETO_WINDOW seeds are scored: the front reads no
        others, and a rebuild runs on every admission.
        """
        f = self.f
        start = max(0, len(f.corpus) - PARETO_WINDOW)
        pareto_scores: list[tuple[float, ...]] = []
        for seed in f.corpus[start:]:
            meta = f.seed_meta.get(seed)
            if meta is None:
                pareto_scores.append((1.0, 1.0, 1.0))
                continue
            seed_key = f._seed_key(seed)
            sub, div, spa, _cov = f._cached_weights.get(seed_key, (1.0, 1.0, 1.0, 0.5))
            age = now - meta["added_at"]
            burst = max(1.0, 1.0 + f._temperature * (5.0 - 1.0) - (age / 60.0) * f._temperature)
            if use_pareto4d:
                od = getattr(f, "_overlap_density_cache", {}).get(seed_key, 0.5)
                pareto_scores.append((sub, burst, spa, od))
            else:
                pareto_scores.append((sub, burst, spa))
        f._pareto_cache = pareto_scores
        f._pareto_cache_key = cache_key
        front = self._pareto_front(pareto_scores, window=PARETO_WINDOW)
        f._pareto_front_cache = {start + i for i in front}

    def _log_pick_signals(
        self, selected: bytes, now: float, weights: list[float] | None = None
    ) -> None:
        """Record the ablation signal breakdown for the seed just picked.

        ``final_w`` is the weight the picker actually drew with, taken from
        the weight vector rather than recomputed. The recomputation this
        replaces had drifted from the live formula: it dropped the
        temperature from both the explore term and the burst factor
        (``max(1, 5 - age/60)`` against the live
        ``max(1, 1 + T*4 - (age/60)*T)``), compared staleness against a fixed
        50 instead of ``50*T``, and ignored momentum along with every
        multiplier applied in phase 2 -- rarity and crowding, entropy,
        distance, static features, length, overlap density, validity, lineage
        diversity and backtracking. The log exists to attribute contributions
        to signals, so a number that no signal produced is worse than none.

        The remaining scalar terms come from ``_weight_exploit_parts``, the
        same helper the vectorised path mirrors, so the two cannot drift
        apart again without the helper changing.

        Args:
            selected: The seed that was picked.
            now: Pass timestamp, for the age term.
            weights: The weight vector the pick was drawn from. When absent
                (older callers), the scalar terms are recombined instead and
                the result is only the pre-phase-2 weight.
        """
        f = self.f
        if not f._ablation_file:
            return
        meta = f.seed_meta.get(selected)
        if not meta:
            return
        seed_key = f._seed_key(selected)
        # Four-element default: the cache stores (sub, div, spa, cov) and the
        # recombination below reads cached[3]. The old three-element default
        # raised IndexError for any seed missing from the cache -- reachable
        # whenever the gate flushed it, and invisible without --schedule-ablation.
        cached = f._cached_weights.get(seed_key, (1.0, 1.0, 1.0, 0.5))
        fuzz_count = max(meta["fuzz_count"], 1)
        coverage = meta["coverage_edges"]
        age = now - meta["added_at"]
        temperature = getattr(f, "_temperature", 1.0)
        # base_w already carries momentum and the staleness penalty.
        base_w, burst_factor = self._weight_exploit_parts(
            meta, fuzz_count, coverage, age, temperature
        )
        staleness = fuzz_count / max(coverage + 1, 1)
        penalty = 0.01 if staleness > 50.0 * temperature else 1.0
        mdl_weight = 1.0
        if f.markov_trained:
            cl_ratio = f.markov.codelength_ratio(selected)
            mdl_weight = 1.0 + min(cl_ratio / 8.0, 1.0)
        seed_idx = f.corpus.index(selected)
        if weights is not None and seed_idx < len(weights):
            w = weights[seed_idx]
        else:
            w = base_w * burst_factor * cached[0] * cached[1] * cached[2]
            w *= 0.5 + cached[3]
            w *= mdl_weight
        f._last_pick_signals = {
            "seed_idx": seed_idx,
            "seed_hash": selected[:4].hex(),
            "fuzz_count": fuzz_count,
            "coverage_edges": coverage,
            "age_s": f"{age:.1f}",
            "temperature": f"{temperature:.3f}",
            "base_w": f"{base_w:.4f}",
            "burst": f"{burst_factor:.2f}",
            "penalty": f"{penalty:.2f}",
            "subsumption": f"{cached[0]:.4f}",
            "diversity": f"{cached[1]:.4f}",
            "spatial": f"{cached[2]:.4f}",
            "mdl": f"{mdl_weight:.2f}",
            "final_w": f"{w:.6f}",
        }
        if getattr(f, "_use_overlap_density", False):
            od_val = getattr(f, "_overlap_density_cache", {}).get(seed_key, 0.0)
            f._last_pick_signals["overlap_density"] = f"{od_val:.4f}"

    def weighted_pick_seed(self) -> bytes:
        f = self.f
        now = clock_of(self.f).time()

        if not hasattr(f, "_recent_seed_edges"):
            f._recent_seed_edges: list[set[int]] = []
            f._recent_seed_max = 20

        corpus_version = len(f.corpus)
        # Guarded on the key: corpus pruning writes _weight_cache and
        # _cached_weights too, so they may exist before the first pick.
        # bucket() is >= 0, so -1 never matches and the first pick computes.
        if not hasattr(f, "_weight_cache_key"):
            f._weight_cache = None
            f._weight_cache_key = -1
            f._cached_weights = {}
        if len(f._cached_weights) > max(corpus_version * 2, 4000):
            keys = list(f._cached_weights)[: len(f._cached_weights) // 2]
            for k in keys:
                del f._cached_weights[k]
        # Recompute weights every 200 execs instead of every 50, and only
        # force recompute when the corpus has changed by a meaningful chunk.
        # The old key `(corpus_version, exec_count // 50)` invalidated on
        # every new seed, turning weight computation into an O(corpus_size)
        # tax on each accepted seed during growth phases.
        recompute_interval = 200
        if weight_growth_due(getattr(f, "_last_weight_corpus_size", 0), corpus_version):
            f._weight_cache = None
            f._last_weight_corpus_size = corpus_version
        cache_key = bucket(f.exec_count, recompute_interval, "seed_picker.weights")
        if cache_key != f._weight_cache_key:
            f._weight_cache_key = cache_key
            f._weight_cache = None

        if f._weight_cache is not None:
            cached = f._weight_cache
            if len(cached) < corpus_version:
                # Store the padded vector back. Seeds admitted since the last
                # recompute score 1.0 either way, so the values are the same;
                # what changes is that the list object stays put instead of
                # being rebuilt per pick, which is what lets the CDF cache in
                # _cdf_pick hit during a growth phase.
                weights = cached + [1.0] * (corpus_version - len(cached))
                f._weight_cache = weights
            else:
                weights = cached
        else:
            weights = self._compute_weights(now)
            f._weight_cache = weights

        selected = self._pick_from_pareto_front(weights, now)

        sel_key = f._seed_key(selected)
        sel_edges = f._edge_tracker.seed_edges.get(sel_key, set())
        if sel_edges:
            f._recent_seed_edges.append(sel_edges)
            if len(f._recent_seed_edges) > f._recent_seed_max:
                f._recent_seed_edges.pop(0)

        self._log_pick_signals(selected, now, weights)
        return selected
