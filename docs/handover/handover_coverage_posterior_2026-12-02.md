# CoveragePosteriorMonitor: calibrating the Chao2 discovery oracle against reality (AlexNot port)

## Background

An external cross-analysis of this repository against the *AlexNot* paper
(Nicky Case & Nora Danger, *Understanding is Compression, Problem-Solving
is Search, Intuition is Pattern-Matching*, 2026, CC0, github.com/ncase/alexnot)
named one concrete transferable idea: **surface the out-of-model story
explicitly**. The repo's Chao2 incidence machinery already estimates
unseen-edge richness (`f0`) and a discovery probability (`1 - C`), but
nothing ever *scores that forecast against realized discovery*, and nothing
frames the unseen mass as what AlexNot calls out-of-model uncertainty —
the probability mass its "dummy program" (its Dirichlet-process mimic)
soaks up in the softmax posterior so the system "knows when it doesn't
know" (their §6.2 reliability diagram, Figure 18).

Three mappings carry the whole port:

| AlexNot | fuzzer-tool |
|---|---|
| softmax posterior over programs | `good_turing_estimate()` incidence estimate |
| dummy program's out-of-model mass | Chao2's `f0 / N̂` = `1 - saturation` |
| reliability diagram (predicted-confidence bins vs. observed accuracy) | per-stats-tick (forecast, discovered) pairs, 10% bins |

The repo's own `AGENTS.md` Hard Rule 46 supplies the local justification:
"an oracle that cannot fail on identical inputs is not an oracle" —
`discovery_probability` was exactly such an untested oracle. And the
suspected failure mode was already in writing: `core/edge_stats.py`'s
module comment notes "Chao2 reads Q1/Q2, which coverage-guided admission
inflates (every new edge starts with one owner)" — i.e. the forecast is
expected to read **overconfident** on real campaigns. This module is the
instrument that can confirm or refute that with data.

## What this adds

`core/analyzers/analyzer_coverage_posterior.py`:
`CoveragePosteriorMonitor` — a ring-buffered (default 512, Hard Rule 54)
store of (forecast, outcome) pairs plus `out_of_model_share()`, the
AlexNot dummy-mass readout (returns `None` when the estimate carries no
incidence information: `n == 0` or `m < 2`).

Scoring discipline (the load-bearing detail): **tick t−1's forecast is
paired with tick t's outcome.** `tick()` stores the current
`discovery_probability` as pending; the next tick's `delta > 0` scores
it. Pairing a tick's forecast with its own tick's outcome would score a
forecast against an outcome already folded into the estimate that
produced it — a one-tick misalignment biased toward anti-correlation.

Readouts (all in `verdict()`, one dict every consumer reads):

- **Brier** `mean((p − o)²)`; 0.25 = the uninformative constant-0.5
  predictor, 0 = perfect.
- **Brier skill score (BSS)** `1 − B / B_climo` against forecast
  verification's climatology reference (always forecasting the observed
  base rate `q`, `B_climo = q(1−q)`). BSS ≤ 0 = honest but no signal;
  1 = perfect; `None` when outcomes are degenerate (all discovered or
  all not — no variance to be skillful against).
- **Reliability report**: `{bin_label: (mean_predicted, observed_freq,
  n)}` with `min(int(p*10), 9)` bucketing and a ≥ 5-sample floor —
  deliberately the *exact* shape of `op_monte_carlo.calibration_report`
  so the two tables read identically side by side.
- **ECE** (expected calibration error): reliability diagram gap as one
  number, `Σ_b n_b·|p̄_b − ō_b| / Σ_b n_b` over the bins with ≥ 5
  samples. Calibrated at ECE ≤ 0.05 (`_ECE_CALIBRATED`, display-only
  constant, AlexNot Figure 18's band scale).
- **Direction** from the signed bias `Σ_b n_b·(p̄_b − ō_b)/Σ_b n_b`:
  `overconfident` (predicting more discovery than realizes — the
  expected verdict under Q1/Q2 admission inflation) or
  `underconfident`; `insufficient` below 64 pairs (`_DEFAULT_MIN_PAIRS`)
  or when no bin has enough samples to judge.

Wiring (all read-only — nothing schedules on it, nothing is persisted,
matching `discovery_uniformity`'s and `csd`'s no-resume discipline):

- `core/analyzer_registry.py`: always-on `coverage_posterior` (category
  `coverage`), registered next to `discovery_uniformity`;
  `_last_cov_post = None` initialized at activation.
- `services/fuzzer.py`, `Fuzzer.run`'s stats-interval block, immediately
  after `discovery_uniformity.update(delta)`: one
  `good_turing_estimate()` call, `tick(gt, delta > 0)`, verdict stashed
  to `self._last_cov_post`, and a single `log.info` on miscalibration.
- `services/stats.py`: `_print_stats_cov_posterior_str` — rare-alarm
  bracket in the status line, only when miscalibrated (the
  `_last_dispersion_corrections` stash pattern):
  `| cov-post: ece=0.600 bss=-0.900 oom=25.0% [MISCAL: overconfident]`.
- `services/report.py`: `_coverage_posterior(f)` section
  ("Coverage Posterior Calibration": pairs, base rate, Brier, BSS, ECE,
  out-of-model mass, verdict, bin table), placed directly after
  `_good_turing`'s Chao2 block in `generate_report`.

## Verification

`tests/test_coverage_posterior.py` (new, 34 tests):

- **Pairing lag**: first tick pairs nothing; prediction scores against
  the *next* outcome; NaN forecast leaves outcome unscored; window
  bounds memory.
- **Brier/BSS identities, derived arithmetically**: perfect binary
  forecaster → Brier 0, BSS 1; constant 0.5 → Brier exactly 0.25;
  climatology forecaster → BSS exactly 0; degenerate climatology →
  skill `None`, not 0.
- **Calibration/discrimination**: forecast 0.8 with 16/20 realized →
  ECE 0; confidently wrong (0.9 forecast, 0.3 realized) → ECE = the
  0.6 gap and an `overconfident` verdict; wrong-signed (0.1 vs 0.7)
  → `underconfident`; bins below the 5-sample floor excluded;
  `min(int(p*10), 9)` edge cases; clamping of out-of-range forecasts.
- **Out-of-model share**: `1 − saturation` with consistency
  `f0/N̂`; `None` on `{}`, `n = 0`, `m < 2`.
- **Falsification test (Hard Rule 23)**: a confidently-wrong oracle
  stream must be flagged — the monitor is an oracle that can fail.
- **A/A control (Hard Rule 46)**: two monitors fed identical streams
  return identical verdict dicts.
- **Adversarial (Hard Rule 42)**: partial dicts, `None`, foreign-typed
  values, non-bool outcomes — degrade, never raise.
- **Wired-in tests** (the `TestItIsActuallyWiredIn` inspect pattern
  from `tests/test_regression_resize_on_drops.py`): the tick call must
  exist in `Fuzzer.run`'s source and stay pinned within 20 lines of
  `_discovery_uniformity.update(`, so a refactor cannot orphan it.
- **Printer Mock-safety** (the `_print_stats_garch_str` discipline):
  a MagicMock fuzzer must render "".

`tests/test_regression_analyzer_registry.py`: `coverage_posterior` in
`_ALWAYS_ON`; construction asserted in
`test_all_always_on_analyzers_constructed` (`_last_cov_post` starts
`None`). `tests/test_report.py`: section absent on a plain MagicMock
fuzzer, present with a fed monitor (out-of-model mass renders as
`20.0%` from saturation 0.8).

Cost (Hard Rules 41/58): `tick()` is O(1). The `good_turing_estimate()`
walk it triggers in the stats-interval block is O(n_edges) per stats
tick: **measured 3.4 ms min / 3.4 ms median at 100k edges** (20 calls,
synthetic owner dict), at stats cadence (default every 1000 execs) —
the same cost class as the `shannon_entropy_global()` walk the same
block already performs, never per exec. No A/B: display-only, no
behaviour change to compare (ledger row intentionally not required —
nothing to W/L).

Affected suites run green: `test_coverage_posterior.py` (34),
`test_report.py`, `test_regression_analyzer_registry.py`,
`test_stats_reporter.py`, `test_regression_stats_eps_stabilization.py`,
`test_chao2_richness.py`, `test_analyzer_kuramoto_sync.py`,
`test_regression_elo_all.py` — 274 passed, plus
`tests/cli/test_estimate_command.py`.
`ruff format`/`ruff check` clean; `lizard --CCN=15` zero warnings on the
new module (max CCN 3.5 avg).

End-to-end smoke (blind mode, no instrumented target available in the
sandbox): `fuzzer-tool fuzz /bin/true --no-coverage --max-execs 3100
--stats-interval 1000 --report` crosses 3 stats ticks — the tick path
executes live against real `good_turing_estimate()` dicts, the report
renders the section (2 pairs, Brier 0.0000 — the 0.0 forecasts all
realized as no-discovery, consistent), and the None fields (BSS/ECE at
2 pairs below the bin floor, degenerate climatology) render as `-`,
verdict `insufficient`, no `cov-post` alarm on the status line.

Two defects were caught by the tests during development and fixed before
committing (recorded because they justify the test shapes): the first
`_feed_pairs` helper fed outcomes one tick early (the pairing tests and
the ECE identities exposed a 5-percentage-point off-by-one); and
`test_share_is_one_minus_saturation` initially asserted `1 - 0.8 == 0.2`
which is false in IEEE 754 — all float assertions now go through
`pytest.approx`.

## Suggested next steps

- **Run it on a real campaign** (fuzzgoat first, then FFmpeg 9.x) and
  read the verdict: if it lands `overconfident` with BSS ≤ 0, the Q1/Q2
  admission-inflation suspicion is confirmed with data — the natural
  follow-up is a bias-corrected forecast (an incidence-corrected
  discovery probability) and a ledger row for whatever correction is
  tried.
- The `estimate` subcommand (`cmd_estimate`) prints
  `discovery_probability` from a single snapshot; once the monitor has
  real verdicts, the same calibration could be surfaced there for the
  "executions to first crash" number it reports.
- If the alarm proves noisy in practice, the display-only ECE threshold
  (0.05) is the only knob — it is a named constant, not a tuned number.
- AlexNot's own ablation discipline would ask: does the verdict change
  scheduling? It should not — this port is deliberately read-only; wiring
  it into seed energy would need an A/B ledger row first.
