# Handover — ARC-AGI Solver Survey Ports (P1-P6)

**Date**: 2026-12-02
**Status**: Implemented (P1, P2, P3, P4, P6); P5/P7 backlog
**Related**: `docs/handover/handover_arc_solver_survey_2026-12-02.md` (the survey + specs this implements);
`docs/handover/handover_coverage_posterior_2026-12-02.md` (the AlexNot port that preceded it)

> The survey's §4 ranked porting candidates, implemented per its specs:
> every item behind a flag, TDD unit suites, falsification + adversarial
> + A/A tests (Hard Rules 38/39/23/46), Hard Rule 64 TLA+ models, and
> A/B rows owed in `docs/AB_PENDING.md` (Hard Rules 58/59). Order
> followed §7: P4 → P1 → P2 → P3 → P6.

---

## 1. What landed

| Port | Flag | Module | Origin |
|---|---|---|---|
| P4 — pre-exec mutant ring | `--mutant-dedup` | `core/mutant_dedup.py` | icecuber DAG dedup of intermediates |
| P1 — GA over op plans | `--op-genetic` | `core/schedulers/op_genetic.py` | de Miquel GA over DSL ops |
| P2 — MDL parsimony tie-break | `--mdl-tiebreak` (+ `--corpus-ppmd`, `--poisson-disk-admission`) | `core/mdl_tiebreak.py` + `CorpusManager._mdl_swap` | icecuber top-3 rule / Ferré MDL |
| P3 — cross-seed consistency gate | `--format-consistency-k K` (with `--learn-format`) | `analyzer_format_learner.py` | Larchenko intersection filter |
| P6 — re-segmentation on residual | `--format-reseg` (with `--learn-format`) | `analyzer_format_learner.py` | Favole parser/program co-evolution |

P5 (ILP clause learner over atom tables) stays a sketch per the survey;
P7 (canonicalization for structural mutators) waits on P4's measurement
(the survey's own condition).

## 2. Implementation notes (where the survey's spec and the tree met)

- **P4**: the ring keys by `hash64` (process-local, no persistence
  contract — the survey's "xxh64 default hasher" relaxes to the repo's
  in-memory key scheme; `hash64` is what every other in-memory table
  uses). `_is_repeat` consults it *before* `--no-dedup-execs`'s early
  return (own opt-in, same posture as the negative bloom and the cuckoo
  filter — the survey's "independent of --no-dedup-execs" reading).
  Noting happens in `_on_boring` *below* Metropolis: an accepted walk
  keeps the mutant in the corpus, and corpus members are the exec dedup's
  business.
- **P1**: the plan GA is on-policy — the record fan-out gates it to its
  own rounds (`selector == "op_genetic"`), the same reasoning as
  mopt/cmaes/exp3 in `_record_particles`. The `record(op, success,
  weight)` signature rides the existing fan-out verbatim; fitness is the
  windowed mean of `unit_reward`-clamped realized rewards. Wired:
  `_PLAIN_STRATEGIES`, `operator_strategy_pool`, `_OPERATOR_STRATEGY_NAMES`
  (via the ballot test list), `_register_arms`, `_FALLBACK_PRECEDENCE`
  absent-list comment (Elo-only), `--hail-mary` (in the `_HAIL_MARY_FLAGS`
  tuple), CLI flag + ctor pass.
- **P2**: the swap needed a **bounded reverse key map**
  (`CorpusManager._seeds_by_key`) — the incumbent lookup the survey
  assumed. Known corpus mutation sites reset it (append updates in place;
  trim swap, `_evict_dupes`, `_commit_minimize` drop it); a length check
  in the builder is the safety net (Hard Rule 57). `PoissonDiskAdmission`
  gained `similar_admitted()` — the same filtered LSH query `check()`
  uses, extracted so both callers agree. The incumbent safety valve is
  conservative: the incumbent's edges must be covered by newcomer + the
  *rest* of the cluster (a sole edge covered by a seed outside the
  cluster still blocks the swap).
- **P3/P6**: both knobs thread `FormatLearner.__init__ →
  _get_or_create_cluster → FormatCluster` (consistency_k / reseg_enabled
  dataclass fields). The gate's pending spans are `(offset, width) ->
  distinct input_hash set`, FIFO-bounded at 1024, not persisted. The
  gate key is the TimelineEntry's input hash — the learner-level
  `record_transition` derives it from the bytes, so "distinct seeds" is
  content-distinct, exactly the survey's intent. `_resegment` clears the
  hypothesis frame and replays the Timeline; the replay path reuses
  `_update_hypotheses` with `input_bytes=None` (no value tracking on
  replay — values are earned live, not reconstructed).

## 3. Hard Rule 64 compliance

Four hand-written models (the CovRetry precedent — pure-Python state,
no C frontend to extract from), each with (a) stated invariants, (b) a
TLC-clean run at bounded state, (c) mutated-spec negative controls in
`tests/test_arc_ports_tla_models.py` plus code replays binding the
invariant to the real implementation:

| Model | Invariants | Mutant (must fail) |
|---|---|---|
| `MutantRing` | `AnswerSound` `RingBound` `ParentBound` | ring keyed by the other parent's slot |
| `OpGenetic` | `PopBounded` `FitDomain` `GenBound` `ArmSuffix` | population collapse to 1 slot |
| `MdlSwap` | `NoEdgeLost` `OnlyBetter` `StableDecision` | safety-valve guard dropped |
| `FormatGate` | `PromNeedsK` `KillClears` `ResegBound` | promotion threshold `>= 1` |

Witness variables (`fresh`, `had`, `choseBetter`, `justKilled`) scope
each invariant to the decision step — the honest form of properties the
code maintains as *effects*, not state predicates. Two spec bugs the
negative controls surfaced are worth recording: FormatGate's `Observe`
originally *both* `UNCHANGED` sup and assigned it (support could never
grow — the mutant couldn't fail), and MdlSwap's `NoEdgeLost` was checked
after `held' = newbie` made it trivially true (`had` fixes it). The
mutants failing is what proves the models can see their bug class.

## 4. Tests

- `tests/test_mutant_dedup.py` — ring semantics, `_dedup_mutate` wiring
  (stub), boring-round integration, A/A.
- `tests/test_op_genetic.py` — contract, scripted-RNG determinism (Hard
  Rule 39), evolution (constant rewards must not converge; unavailable
  dispatch retires; length-1 crossover), A/A, spec constants.
- `tests/test_regression_op_genetic_wiring.py` — ballot, dispatch entry,
  Elo election, round trip.
- `tests/test_mdl_tiebreak.py` — swap decisions (better/worse/sole-edge/
  off/no-oracle/no-neighbors), end-to-end REJECT-branch admission, A/A.
- `tests/test_format_consistency_gate.py` — single-seed never promotes,
  K promotes, held-out kills, op-sensitivity no-kill, gate off, learner
  threading, A/A.
- `tests/test_format_resegmentation.py` — passing model untouched,
  failing rebuilds from Timeline, Timeline survives, flag off, repeated
  rebuilds, A/A.
- `tests/test_arc_ports_tla_models.py` — the four models + mutants +
  code replays (above).
- Neighbor regressions re-run green: dedup/bloom, fuzz_round, classic
  schedulers, select_op table, softmax/topk wiring, ballot precedence,
  operator_env coverage, poisson admission, corpus compression/flux/
  minimization, analyzer registry, format learner (445 passed, 1 skip
  at last sweep).

## 5. Measurement owed (AB_PENDING rows added)

- `--mutant-dedup`: skip rate on fuzzgoat — the survey's own kill
  criterion: < 1% skip on real formats retires the feature (the ledger
  row records that either way).
- `--op-genetic` vs `op_softmax` under `--elo`; population sweep
  {16, 64, 256} before any scale claim.
- `--mdl-tiebreak`: corpus compressed size + edges on fuzzgoat (needs
  `--corpus-ppmd --poisson-disk-admission`).
- `--format-consistency-k` / `--format-reseg`: hypothesis quality vs
  learner backtest pass rate on a format target (ffmpeg/mp4).

None of the four changes defaults; the flags are the experiment surface.

## 6. Not done (and why)

- **P5** (ILP clause learner): 2-3 weeks per the survey; held until
  P1-P4's measurements prove the lineage's value a second time.
- **P7** (canonicalization): conditional on P4's skip-rate measurement
  showing invalid-region waste (the survey's own sequencing).
- bench_paired runs: not executable in this sandbox (no clang-built
  fuzzgoat); every row above lands in the ledger when run.
