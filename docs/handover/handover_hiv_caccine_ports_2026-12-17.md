# Handover: what ports from `hiv_caccine` to the fuzzer

Date: 2026-12-17. Source repo: `~/my_code/hiv_caccine` (the user wrote
`hiv_vaccine`; that path does not exist). Repo state surveyed: `d90feab7f`.

Status (2026-12-17): first pass done. Ports 1 and 2 shipped with tests (section
11); ports 3 and 4 were already in the tree under other names and are corrected
below; ports 5 and 6 are a ledger rule and an explicit deferral. No A/B has been
run: nothing here changes default scheduling behaviour.

## 1. Question

What from the HIV vaccine/cure research toolkit ports into fuzzer-tool?

Nothing is a literal code port: the source is numpy/pandas/biopython biology.
What transfers is the *methodology* - how it validates a heuristic against
ground truth - plus a few discrete metrics.

## 2. Port ranking

| # | hiv_caccine piece | Fuzzer landing spot | Verdict |
|---|---|---|---|
| 1 | Escape resilience / durability (Track 3, `specs/Coverage.tla` P4) | `core/shapley.py` (`operator_families`), bandit diagnostics | Implemented: report diagnostic only. |
| 2 | Validation loop (Tracks 1c-1g: AUC, nested CV, bootstrap CIs, stratified vs product) | `seed_picker.py` weight stack (`_weight_*`), `tools/benchmark.py` | Implemented as the `feature_attr` harness. |
| 3 | DMS mutation tolerance | `op_monte_carlo` per-position distributions, `te_position.py` | Already present as `ByteSensitivityTracker`; active scan deferred. |
| 4 | Fisher exact + BH correction | `core/exact_tests.py`, `core/multiple_testing.py` | Already present, nothing to port. |
| 5 | Cross-cluster robustness (conserve in *every* cluster) | AB verdict rule, `_cross_target_gap` | Implemented as a ledger rule. |
| 6 | Reservoir ODE + cure strategies | Corpus policy comparison | Deferred: no policy layer exists; see section 8. |

## 3. Port 1 - escape resilience for operator portfolios

The bnAb model scores a combination by coverage and by *escape resilience*:
a covered strain is fragile if only one epitope class holds it, resilient if
two or more do. `Coverage.tla` proves P4, resilient ⇔ hit by ≥ 2 distinct
classes, which is what justifies `durability = |Resilient| / |S|`.

Translation: an edge (or seed) is *fragile* if reachable by one operator
category, *resilient* if reachable by ≥ 2. A high-coverage op set whose finds
are all single-category is one mutation away from losing them.

Sketch (`core/shapley.py` neighbourhood, diagnostic only):

```python
def op_resilience(edge_ops: dict[int, set[str]], families: list[list[str]]) -> float:
    """Fraction of covered edges held by >= 2 distinct op families."""
    fam_of = {op: i for i, fam in enumerate(families) for op in fam}
    covered = len(edge_ops)
    if not covered:
        return 0.0
    resilient = sum(
        1 for ops in edge_ops.values() if len({fam_of[o] for o in ops if o in fam_of}) >= 2
    )
    return resilient / covered
```

Wiring: the edge tracker already records which op produced each edge (same
source `operator_families()` reads). Add `resilience` to the scheduler section
of `--report` and to `bandit_stats()`. No scheduling change until a ledger row
says it helps; diagnostic first.

Owed A/B: two op-set rankings (max coverage vs max durability) on fuzzgoat,
edges as the metric, A/A control first.

Implemented 2026-12-17: `ShapleyAttribution.escape_resilience` returns
`(resilient, covered)`; `report._operator_resilience` prints the fraction and
the fragile count. Families are memoised per threshold (cleared on `record`),
so the redundancy and resilience sections share one kernel. Tests:
`tests/test_op_resilience.py`.

## 4. Port 2 - validate the seed weight stack like the DMS tracks

The seed weight is a product of ~10 correlated factors:

```python
# seed_picker.py, _weight_cached / _weight_exploit_parts
w *= sub * div * spa
w *= 0.5 + cov
w *= 1.0 + momentum * 2.0
w *= 0.01 if staleness > stale_threshold else 1.0
```

The source repo's central result is that products of correlated heuristics
cancel: conservation predicted mutation intolerance (AUC 0.54), exposure
predicted the opposite (0.42), the product came out at 0.50. Its fix was
stratified ranking plus leave-one-antibody-out CV, and its final score was
additive logit, not a product.

Port: a leave-one-factor-out attribution of the seed weight against a binary
label ("seed produced new coverage" / "seed produced a crash"), per target,
with the A/A control:

```python
# tools/feature_attribution.py (sketch)
# 1. replay a corpus with each factor on/off, record label per pick
# 2. AUC per factor, per target; report the min across targets, not the mean
# 3. A/A: the same factor compared with itself must give p > 0.05 first
```

Wiring: `tools/benchmark.py` entry, reads a run's `state.json` + seed meta, no
fuzzer-loop change. Output decides whether a factor stays multiplicative,
becomes additive, or is stratified within length deciles.

Owed: ledger rows per factor removed/kept. Hard Rule 46 applies before any
verdict.

Implemented 2026-12-17 as `tools/lib/bench_feature_attribution.py`
(`tools/benchmark.py feature_attr`): per-feature rank AUC, permutation p,
BH q, product-of-rank-percentiles vs sign-oriented additive rank sum (signs
from the other corpora), with rank-invariance and null-median controls run
first. Tests: `tests/test_bench_feature_attribution.py`.

## 5. Port 3 - per-seed mutability map (DMS)

DMS mutates each position and measures the functional effect. The fuzzer
analog: for a seed, sample positions, mutate, measure Δcoverage.

Landing spot: the per-position distributions `op_monte_carlo` already learns,
and `te_position.py`'s causal position weights. A DMS pass produces a
per-seed map that can initialise or prior those distributions.

Cost guard: O(n × sampled values × execs) - sample ≤ 32 positions, only for
small seeds, behind a flag. Owed A/B before any default.

Correction (2026-12-17): this port already exists in the tree.
`core/analyzers/analyzer_sensitivity.py` (`ByteSensitivityTracker`) keeps a
per-seed, per-byte sensitivity score, selects positions by it
(`_side_positions` -> `sens_pos`), persists it with the state, and is
registered as an analyzer. It is the *passive* half (learned from observed
mutation outcomes); the active one-position-at-a-time scan has no consumer
yet - a prior file would need a new position strategy and an A/B - so it was
not built.

## 6. Port 4 - Fisher exact + BH

`escape_validation.py` calls positives with a Fisher exact test and
Benjamini-Hochberg across antibodies. The fuzzer compares many bandit arms and
ledger rows with uncorrected p-values. Port both helpers into
`core/chi_squared.py` (or `core/multi_test.py`), pure Python, no scipy
(Hard Rule 51). Use in `bandit_stats` and in the A/B verdict helper.

Correction (2026-12-17): both already exist.
`core/exact_tests.py` has `fisher_exact` (two-sided, hypergeometric);
`core/multiple_testing.py` has `benjamini_hochberg` and `holm_bonferroni`,
already applied to the detectors' concurrent p-values
(`collect_and_correct`) and to the strata tests in `bench_paired.py`.
Nothing was ported; duplicating them would make a second source of truth.

## 7. Port 5 - per-cluster rule

`env_vulnerability.py` counts a position conserved only if conserved within
*every* well-populated cluster. Fuzzer rule: an A/B verdict requires the arm
to win in each target cluster (or the loss explained per cluster), never a
pooled mean. `docs/AB_LEDGER.md` already records per-target rows; this makes
the acceptance rule explicit. Write it into the ledger header, not code.

Done (2026-12-17): added as the "Cluster rule" under Row rules in
`docs/AB_LEDGER.md`.

## 8. Port 6 - reservoir strategies to corpus policies

The reservoir model compares shock-and-kill, block-and-lock, excision and
combinations under identical assumptions. Corpus analogs:

- shock-and-kill: re-pick stale high-potential seeds (`staleness` penalty today)
- block-and-lock: freeze the corpus
- excision: prune (`_evict_incumbent`, MDL swap)

The ODE does not port - its parameters are illustrative. What ports is the
controlled comparison harness: same corpus, same target, same budget, one
policy changed. `auto_minimize_corpus` and the prune paths are the knobs.

Deferred (2026-12-17): `corpus_manager.py` has no policy abstraction - the
knobs are scattered flags (`--mdl-tiebreak`, `--poisson-disk-admission`,
`--prune-cost`, `--trim-sparse`, ...) and introducing one is a large refactor
of a 3000-line hot-path module. The controlled-comparison methodology already
exists as `tools/benchmark.py paired`; a "policy" is just a flag set there.
Revisit only if a corpus-policy question actually needs an A/B.

## 9. Already present under another name

| hiv_caccine | fuzzer |
|---|---|
| Cross-cluster conservation | `edge_clusters.rare_classes`, `_EdgeVectors._count_rare_classes` |
| DMS tolerance | `ByteSensitivityTracker` (`core/analyzers/analyzer_sensitivity.py`), `--value-profile` |
| Fisher exact | `core/exact_tests.py::fisher_exact` |
| Benjamini-Hochberg / Holm | `core/multiple_testing.py` |
| Honest negatives | `AB_LEDGER.md` (runs); claims ledger `docs/HYPOTHESES.csv` added 2026-12-18 (none existed before) |
| Control-against-itself | AGENTS.md Hard Rule 46 |
| TLA+ spec of coverage logic | `formal/tla/` + `tools/tla_extract.py` |

## 10. Does not port

The biology: Env sequences, PDB contacts, neutralization matrices, bnAb
panels. Also the biopython fetch pipeline and the matplotlib figure output.

## 11. Implementation record (2026-12-17)

| Item | Files | Tests |
|---|---|---|
| Escape resilience | `core/shapley.py::escape_resilience`, `services/report.py::_operator_resilience` | `tests/test_op_resilience.py` |
| Feature attribution | `tools/lib/bench_feature_attribution.py`, `tools/benchmark.py` (`feature_attr`) | `tests/test_bench_feature_attribution.py` |
| Cluster rule | `docs/AB_LEDGER.md` (Row rules) | n/a, doc |

Nothing here is on the hot path: resilience runs once in the exit report,
attribution runs offline over a saved state store. No default behaviour
changed, so no A/B row is owed yet; the A/Bs that would follow from adopting
them are listed in sections 3 and 4.
