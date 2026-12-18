# Handover: second hiv_research port pass

Date: 2026-12-18. Source: `daedalus/hiv_research` at `9c94121`. Follows
`handover_hiv_caccine_ports_2026-12-17.md`.

Most of hiv_research's shared tooling (`tla_extract`, `tla_recover`, exact
tests, BH/Holm, Hadamard/Plackett-Burman, BLUP, feature attribution) was
ported *from* this repo; it was not re-ported. What came back:

| # | Source | Landing | Tests |
|---|---|---|---|
| 1 | `src/lib/stats.py::cmh_test` (scipy removed: chi2(1) tail = `erfc(sqrt(x/2))`) | `core/exact_tests.py::cmh_test`, `bench_paired analyse --by-target` CMH line | `tests/test_cmh.py`, `tests/test_bench_paired_cmh.py` |
| 2 | `permutation_auc_p` (ranks fixed under label shuffles) | `bench_feature_attribution._null_aucs`, chunked matmul | `tests/test_feature_attr_fixed_ranks.py`; AB_LEDGER #227 |
| 3 | `HYPOTHESES.csv` + ledger test | `docs/HYPOTHESES.csv`, count in the AB_LEDGER header | `tests/test_hypotheses_ledger.py` |
| 4 | Track 3b: class aggregation no better than shuffled classes | `ShapleyAttribution.resilience_null`, report line | `tests/test_op_resilience_null.py` |
| 5 | `ac83c09` 0/1-based mismatch | shift-equivariance property tests for `find_offsets`, `pos_chunk._locate` | `tests/test_shift_equivariance.py` |
| 6 | `7725ac2` coverage read body comments | `tools/tla_coverage.py::_header` | `test_regression_body_comment_does_not_count_as_coverage` |

Not ported:

- `wilson_ci`: already `services/report.py::_wilson_interval`. The survey
  claimed it missing; recorded as a disproved row in `docs/HYPOTHESES.csv`.
- `sign_test_p`, `spearman`: `rank_stats.rank_corr` and the sign-test power
  helper cover current uses; no consumer needs a new one.

## Measurements

- #2: interleaved min-of-9, 5 features, 200 perms. Ratio new/old 0.080
  (n 6), 0.080 (20), 0.211 (200), 0.433 (2000), 0.530 (20000). A/A
  0.992-1.005. Unbounded matmul is within 0.95-1.05 of chunked; per-shuffle
  masks were 1.2-1.7x slower below n 2000, so the chunked matmul shipped.
- #6: 0 of 10 current specs name a file only in their body. The bug is
  latent; coverage output does not change.

## Why TLA+ did not catch #6 (Hard Rule 66)

`tla_coverage` is a report over spec text, not modeled logic; no spec covers
it. Exempt: pure function.

## Open

`docs/TODO.md`, "hiv_research port follow-ups": the resilience-null campaign,
a stochastic check of sub-one expected counts, a later-campaign holdout for
`feature_attr`, and a candidate no-leakage spec for its cross-corpus signs.
None of the above changes default fuzzing behaviour, so no A/B is owed.
