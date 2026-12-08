# Handover: what the God repo's verification method offers the fuzzer

Date: 2026-12-03. Repo states surveyed: fuzzer `60373e0`, God (`daedalus/God`)
`7187a32` (Gödel, Spinoza, Descartes). Updated the same day for God `c2ef9be`, which
adds Epicurus (`epicurus/`); that update touches the God table (section 2), F2, F5 and
section 7. Updated again for God `9b21d93`, which adds Buddhism (`buddhism/`); that
update touches the God table, F1 and section 7.

Status: **survey only**. No spec was written, TLC and Lean were not run in either
repo. Claims about God come from reading its specs, configs, `check.py` and READMEs.
Claims about the fuzzer come from reading `formal/tla/`, `tools/tla*.py`, the
TLC-bound tests and `AGENTS.md`. Verify before relying on them (section 7).

## 1. Question asked

"What logic applies directly from the God repo to the fuzzer repo?"

Short answer: none of the subject matter. The ontological axioms, modal collapse,
Spinoza's attributes, Descartes' arguments, Epicurus' theology and the Buddhist
no-creator theorem have no counterpart here, and no God
code can be reused as-is. What transfers is the **verification method**: how God
states claims, how it shows they are not vacuous, how it shows each assumption is
needed, how it checks liveness, and how it cross-checks TLC. About half of that the
fuzzer already does. The gaps are listed below, ranked.

## 2. What God does, in brief

| God file | Technique |
|---|---|
| `godel/tla/Ontological.tla` | Every result is `Axioms => claim`. `NoModel == ~Axioms` must be **violated** (a model exists). Models are initial states: `Init == P \in SUBSET Props`, `Next == UNCHANGED P`. |
| `godel/tla/README.md` | Admits `th_d2w2` passes **vacuously**: there are no models at that size. |
| `godel/tla/check.py` | Independent brute-force Python version of the same semantics; prints model counts per size to compare with TLC. Prunes the search with an axiom (Ax2: exactly one of each `{φ, ¬φ}`). |
| `Ontological.tla` `Ax4 == TRUE` | A simplification with its justification written next to it (under S5, Ax2 + Ax4 force P rigid, so nothing is lost). |
| `spinoza/tla/Hombre.tla` | Refinement with hidden state: `Human == \EE n : Inner(n)!Spec /\ [](me = Part(n))`, theorem `Human => FeltFreedom`. A deterministic system looks nondeterministic through a partial view. |
| `spinoza/tla/Deus.tla` | `Faithful`: injective projections, so each view's dynamics is a function. |
| `descartes/tla/*_Leibniz.cfg`, `*_Kant.cfg`, `Trademark_NoAdequacy.cfg` | **One config per assumption, with that assumption dropped**; each must fail. |
| `descartes/tla/Meditations.tla` | **Liveness**: `Completes == <>("ExternalWorld" \in known)` under `WF_vars(Next)`, `CHECK_DEADLOCK FALSE`. The Arnauld mode has a circular dependency (two steps each waiting on the other), and TLC reports it as a `Completes` violation. |
| `epicurus/tla/Epicurus.tla` + `MC.tla` | The theory is a constant module with `Axioms` as an **operator**, not `ASSUME`. A separate harness `MC.tla` `INSTANCE`s it with variables and lets `Init` range over every interpretation (65,536 states). |
| `epicurus/tla/MC.tla` | Witnesses for the **interesting case**, not only for satisfiability: besides `AxiomsInconsistent == ~E!Axioms`, `NoGodInAnyModel == E!Axioms => E!Gods = {}` and `NobodyIntervenes` must each be violated, so `Sound` is not passing over models that lack a god. |
| `buddhism/tla/Paticcasamuppada.tla` + `Samsara.cfg` / `Liberation.cfg` | **Paired fairness**: one spec, two fairness assumptions. `Samsara` has `WF_vars(Arise)` only (the action that keeps the cycle going), and TLC finds a behaviour that loops forever, violating `Nibbana == <>(~avijja)`. `Liberation` adds `WF_vars(Cease)` (the exit action), and the property holds. The pair shows exactly which fairness assumption the liveness result rests on. |
| `buddhism/README.md` | States **why** deadlock checking is off: once the cycle stops no action is enabled, and that halt is the intended end state. |
| `*/lean/*.lean` | Hand proofs in core Lean 4 (no Mathlib) for the unbounded claims TLC cannot reach; frame conditions added only where a proof needs them; a concrete model proves consistency. |

## 3. What the fuzzer already has (do not redo)

- Mutated specs that must fail a named invariant: `test_arc_ports_tla_models.py`,
  `test_cov_retry_model.py`, `test_crash_publish_model.py`, `test_tla_shim_table.py`
  (via `run_shim_table.sh` and `run_kill_children.sh`).
- Replay of the model's scenarios through the real code (CovRetry, CrashPublish,
  ARC ports, `test_shim_claim_race.py` from a TLC trace).
- `CovRetryWitness.cfg` and `CrashPublishWitness.cfg`. Note: these show **documented
  divergences** (and what SIGKILL breaks). They do **not** show that an invariant's
  guard is reachable. God's `NoModel` does not show that either: it shows the axiom
  set is satisfiable (some state satisfies `Axioms`). Guard reachability needs one
  check per guard (F2).
- A bad-state control for the extracted crash model:
  `test_regression_crash_publish_tla.py::_with_bad_init` ("non-vacuous invariant
  control"), which adds a bad state to Init and checks that the invariant catches it.
- `tools/tla_lean.py`: TLA+ fragment to Lean 4, checked by a **compiled bounded BFS**.
  This is a second checker. It does not prove anything at unbounded size.

## 4. Findings, ranked

### F1. No liveness anywhere, although Hard Rule 64 requires it (highest value)

- Evidence: `AGENTS.md` Hard Rule 64 says a model must "(a) state its safety
  invariants **and liveness properties**". No `formal/tla/*.cfg` has a `PROPERTY` line,
  no `formal/tla/*.tla` uses `WF_`, `SF_`, `<>` (as a temporal operator) or `~>`, and
  none of `tools/tla_extract.py`, `tla_threads.py`, `tla_recover.py`, `tla_lean.py`
  emits one. The built-in `NoHang` and `LoopBound` are invariants, not liveness.
- God pattern: `Meditations.tla`, i.e. `Spec == Init /\ [][Next]_vars /\ WF_vars(Next)`,
  `PROPERTY Completes`, `CHECK_DEADLOCK FALSE`. One config where it holds and one where a
  circular dependency makes it fail.
- Candidates:
  - CrashPublish: a started save eventually returns to `idle` or `failed`
    (`pc # "idle" ~> pc \in {"idle", "failed"}`) under `Kill = FALSE`.
  - CovRetry: a retry sequence terminates.
  - ShimTable / ShimTableRace: a claim attempt eventually claims or drops.
  - KillChildren: once shutdown starts, every spawned child is eventually reaped
    (the spec has no shutdown trigger and allows stuttering: add a shutdown action and
    fairness on it and on child exit, or the goal fails on allowed behaviours).
  - Extractor: emit a per-machine `<>` goal (for example "every entry call
    eventually returns") with fairness on the actions that goal needs. `WF_vars(Next)`
    alone only promises *some* step, not the one or the outcome the goal needs.
- Negative control, God-style: a config that adds a circular wait (two actions each
  enabled only after the other) must violate the property.
- Paired fairness, from Buddhism (`Samsara.cfg` / `Liberation.cfg`): for each liveness
  property, two configs over the same spec.
  - Fairness only on the actions that keep the machine working (retry, rerun, write
    step): must **violate** the property, with a lasso counterexample that loops.
  - The same plus fairness on the exit action (CovRetry giving up or confirming,
    CrashPublish finishing or failing, a claim dropping): must **hold**.
  - Together they show the property needs the exit to be taken and does not hold by
    accident; the failing one is the negative control. Prefer fairness on named
    actions (`WF_vars(Exit)`) over a blanket `WF_vars(Next)`, which hides which
    action the result rests on.
- Deadlock checking is off for every spec run through `tla_extract`, and nobody says why. `tools/tla_extract.py`
  `_run_tlc` (l. 3915) passes `-deadlock` to every TLC run, which **disables** the
  check, and with no liveness either, a model that gets stuck early in a non-final
  state is never reported. Buddhism's README shows the alternative: turn it off only
  per config, with a stated reason (the halt is the intended end state). Action: drop
  the global `-deadlock`, make intended end states explicit (a `Done` stutter step,
  as `FormatGate.tla` and `MdlSwap.tla` already do) or set `CHECK_DEADLOCK FALSE` in
  that cfg with a comment, and let any other halt fail.
- Caveat: liveness checking in TLC is much slower than safety checking and does not
  support symmetry sets. Keep the bounds small.

### F2. Guard reachability for every `Guard => Claim` invariant

- God pattern: `NoModel == ~Axioms` must be violated. Without it, `th_d2w2` passes
  for the wrong reason.
- Fuzzer exposure (rough count of top-level definitions containing `=>`):
  CovRetry 9, CrashPublish 7, ShimTable 3, KillChildren 2, ShimTableRace 2,
  FormatGate 1. Example: `KnownImpliesReproducer == (Quiet /\ sigKnown) => ...`;
  nothing in the **unmutated** claim config (`CrashPublish.cfg`, `Kill = FALSE`) shows
  that `Quiet /\ sigKnown` is ever reached.
- Mutated specs that fail an invariant show the guard is reachable in the *mutated*
  spec only. That is good evidence but not the same claim.
- Action: for each such invariant add `Reach_<Name> == ~(Guard)` and run each as its
  own TLC check (TLC stops at the first violated invariant, so one cfg listing all of
  them reports only one); the test asserts **every** one is violated. Cheap: one cfg and a few lines per spec, reusing the existing `_tlc` helpers.
- Go one step further, as Epicurus does (`NoGodInAnyModel`, `NobodyIntervenes`):
  reachability of the guard alone can be met by a dull state. Also add a witness for
  each **interesting case** inside it. For `KnownImpliesReproducer`, show a reachable
  quiet state with `sigKnown` *and* a cluster on disk, and one reached after a
  smaller trigger replaced an older cluster, not only some state where the guard holds.
- Assert these in tests. Epicurus leaves its must-fail checks commented out in
  `MC.cfg`, to be enabled one at a time by hand; the fuzzer's practice of asserting the
  named violation automatically is stronger and should be kept.

### F3. One failing config per assumption

- God pattern: Descartes drops each premise in its own cfg (`_Leibniz`, `_Kant`,
  `_NoAdequacy`) and expects a named violation.
- Fuzzer today: mutations flip behaviour flags or code steps. The assumptions
  themselves (`ASSUME` lines, Init restrictions, guards on actions that stand for an
  environmental fact) are not each shown to be needed.
- Action: list each spec's assumptions; for each, one mutation that removes it and
  the invariant it should break. A clean result only says the invariant holds in the
  explored configuration without that premise: the cfg may still satisfy it (e.g.
  `ShimTable_current.cfg` keeps `Gens = 3` after `ASSUME Gens >= 2` is removed), so
  widen the cfg to violate the premise before calling it redundant or the invariant weak.

### F4. Compare state counts with an independent count

- God pattern: `check.py` model counts are compared with TLC's distinct-state counts
  per size (`README` table).
- Fuzzer today: replays compare *properties*, not *counts*. A spec that is too
  restrictive (prunes real behaviour) can still pass every property.
- Action: in the replay tests that already enumerate the configuration space
  (`TestCodeMatchesSpec` in `test_cov_retry_model.py` is the clearest), count the
  distinct reachable states the real code produces and assert it matches TLC's
  distinct-state count at the same bounds, or document the mapping when they differ
  on purpose.
- Side technique: prune enumeration with a constraint the axioms force (God's Ax2
  pairs) before checking, when a replay or model gets too large.

### F5. Use TLC as a pure enumerator for fixed rules

- God pattern: `Init == X \in SUBSET Candidates`, `Next == UNCHANGED X`; each initial
  state is one configuration, invariants are `Rules => Claim`.
- Fuzzer fit: settings that never change at runtime: CLI flag compatibility,
  scheduler/strategy combinations, operator registry rules. These are currently tested
  case by case. Rule 64 exempts pure functions, so this is optional, not required.
- Structure, from Epicurus: write the rules as one constant module whose constraints
  are an operator (`Rules == ...`), not `ASSUME`s, and keep a separate harness module
  that `INSTANCE`s it with variables and enumerates them in `Init`. The rules module
  could then also serve a TLAPS proof or a Lean translation without the harness, but
  **not through the current `tools/tla_lean.py`**: `_main` raises `TranslateError`
  ("missing definition Init") for a module without `Init` and `Next`, `translate`
  accepts only one `VARIABLE`, and every `CONSTANT` is bound to an integer. A
  standalone rules module, or one with several set-valued relations as Epicurus has,
  needs that translator extended or a separate hand-written Lean file.

### F6. Write down why each simplification is safe

- God pattern: `Ax4 == TRUE \* P rigid => ...` with the reason beside it.
- Action: in each hand-written spec and in `Syscalls.tla`, put a one-line reason next
  to each bound or dropped variable stating why it cannot hide a bug (or what it can
  hide). Several specs already do this partly (for example `FormatGate.tla` and
  `MdlSwap.tla` on stuttering); make it uniform.

### F7. Make the "nondeterministic outcomes" abstraction an explicit refinement claim

- God pattern: `Hombre.tla`, `THEOREM Human => FeltFreedom`: the full deterministic
  system refines the partial, free-looking one.
- Fuzzer fit:
  - `Syscalls.tla` models I/O results as nondeterministic. That is only sound if the
    real code's behaviours are a subset of the model's. Today this is assumed. State
    it, and where a replay exists, assert each observed real trace is a behaviour of
    the model.
  - Unstable edges are the same effect: the target is deterministic given its full
    state, but the bitmap is a partial view (`Part`). `Deus.tla`'s `Faithful` gives
    the criterion: a view has functional dynamics when states with the same view
    always have the same next view. Injective suffices but is not needed; a bitmap
    collision breaks it only when the colliding states then diverge. This is a framing for stability work
    (`handover_stability_theory_2026-12-01.md`), not a task by itself.

### F8. Lean for one unbounded result (lowest priority)

- God pattern: hand proofs in core Lean 4, no Mathlib, abstract parameters, conditions
  added only when a proof needs them. Both God READMEs note that TLC covers only
  finite instances.
- Fuzzer today: `tools/tla_lean.py` is a bounded BFS, so it doesn't lift any bound.
- Candidate: prove `KnownImpliesReproducer` (CrashPublish, checked at `N = 2`,
  `MaxSaves = 3`) for any N. Worth it only if the bound is a real concern.

## 5. Not applicable

- Ontological axioms, positiveness, essences, necessary existence, modal collapse,
  uniqueness of God, Spinoza's IP14/IP15/IP18, Descartes' trademark argument: no
  fuzzer counterpart.
- `check.py` and the Lean files: nothing reusable as code.
- God's `TLAPS` theorems (`Deus.tla`, `Hombre.tla`): the fuzzer has no TLAPS
  toolchain; adding one is out of scope.

## 6. Suggested order

1. F2 (guard reachability): smallest change, applies to six specs, uses existing helpers.
2. F1 (liveness): closes a stated Rule 64 requirement. Start with CrashPublish by hand,
   then add `WF_vars(Next)` and a termination goal to `tla_extract.py`.
3. F3 and F4 inside the same test files while they are open.
4. F6 and F7 as comments and one replay assertion.
5. F5 and F8 only if a concrete need appears.

## 6a. Done (2026-12-03, branch `claude/zen-babbage-jk3x37`)

| Finding | Done | Commit |
|---|---|---|
| F2 | `Reach_*` witnesses + `<Spec>Reach.cfg` for CrashPublish, CovRetry, ShimTable, ShimTableRace, KillChildren, FormatGate; every one is violated (reached). Helper `tests/support/tla_reach.py`. | `4f72262` |
| F1 | Liveness with paired fairness for CrashPublish (`SaveEnds`) and CovRetry (`Terminates`): `Live` holds, `LiveWorkOnly` fails, a livelock mutant fails. Helper `tests/support/tla_live.py`. Claim cfgs now also pass with deadlock checking on; CrashPublish needed an explicit `Exhausted` step at its `MaxSaves` bound. | `27f6474` |
| F3 | Dropping "every run hits the stable ids" breaks CovRetry `KeepsStable`; a failing rollback rename breaks CrashPublish `FailureLeavesOld`. | `cf79452` |
| F4 | TLC's count of CovRetry's complete rerun states equals the replay's `_configs` count (16380); a wider Init makes them differ. | `cf79452` |
| F6, F7 | CrashPublish bound reasons; `Syscalls.tla` soundness claim naming the two abstractions that remove real outcomes. | `c754407` |

Found on the way:
- **TLC reports only the first violated invariant of a state, in cfg order.** So
  `tla_extract.check()` (one `-continue` run for every invariant) could miss an
  invariant violated only in states that also violate an earlier one, and an
  evaluation error hidden the same way read as a clean run. **Fixed:** `run_spec` drops
  `-continue` and reruns TLC over the invariants not yet reported until a run finishes
  clean; only that clean finish counts as completed. Regression:
  `tests/test_regression_tla_invariant_masking.py`.
- **`-continue` prints a trace for every violating state**: a witness most states
  violate took ~40 s per run under it, under 2 s without. **Fixed** with the above:
  each violated invariant now costs one run that stops at its first violation.
- `MaxSaves = 3` in CrashPublish: every witness is already reached at 2.

Not done:
- F1 for ShimTable, ShimTableRace, KillChildren, FormatGate, MdlSwap, MutantRing,
  OpGenetic; liveness in `tla_extract.py` (no `WF_` / `PROPERTY` for extracted machines).
- `-deadlock` is still global in `_run_tlc`; extracted machines were not run without it.
- F5 (TLC as enumerator for fixed rules) and F8 (Lean proof): no concrete need found.

## 6b. Effect on the fuzzer

The fuzzer itself behaves as before with one exception: the `save_crash` fix in the
first-catch row below. Otherwise nothing under `src/` changed except type annotations on
three `campaign_log.py` methods, which Python ignores at runtime. The
`src/` files only point at the models in comments (for example `forkserver.py:153`).
The work changes what the checks catch and what fails CI:

| Change | What is different now | Effect |
|---|---|---|
| Masking fix (`tla_extract.run_spec`) | `tla_extract.py <machine> --check` reports every violated invariant, not only the first per state. An evaluation error hidden behind an earlier violation is no verdict, not a clean run. | A bug in a modelled component (forkserver, persistent subprocess, crash_gdb, stack sampler and the others) cannot hide behind another violation. The `both` backend no longer disagrees with Lean for that reason. |
| No `-continue` | A clean model still takes one TLC run. Each violated invariant adds one short run instead of a trace per violating state. | `--check` and the TLC tests run faster. The run count is pinned by `test_one_tlc_run_all_invariants`. |
| F2 reachability witnesses | Each `Guard => Claim` invariant is shown reachable, so it cannot pass only because its guard is never entered. | More confidence in the crash-publish, coverage-retry, shim-table and kill-children models. |
| F1 liveness, deadlock on | Crash publish must finish its save, and coverage retry must terminate, under fairness. The claim cfgs are also checked with deadlock detection on. | The models now cover "eventually finishes", not only "never does a bad thing". `Exhausted` changes the model only. |
| F3/F4 assumption checks, state count | Each modelling assumption has a mutant that must break it. CovRetry's state count must equal the replay's 16,380 configs. | CI fails if a change quietly drops an assumption, or if the model and the replay code drift apart. |
| Masking fix, first catch (now fixed) | Under SIGKILL (`CrashPublishWitness.cfg`), `KnownImpliesReproducer` was violated. A kill mid-rename left a half cluster. After the restart the same crash recurred, and `save_crash`'s check (any `_cluster_files` present means already saved) returned early, so that crash's reproducer set stayed incomplete for good. It was masked behind `AtomicVisibility` and the others. | **Fuzzer behaviour change.** `save_crash` now counts a signature as on disk only when one base has the full `.bin/.txt/.json/.sh/.hex` set. Otherwise it publishes again and evicts the half set; the `--log` exit audit (`crash_saved`) reports a half set as MISSING. The model mirrors it (`FullSetCheck`); `KnownImpliesReproducer` now holds under kill. Side effect: the model now reaches a failed save after two kills, where a stale `.bak` breaks `FailureLeavesOld` (the known `NoLeftovers` dot-file problem; no reproducer is lost). Tests: `test_regression_crash_partial_after_kill.py`, `test_regression_any_file_counts_as_saved`. |
| F6/F7 | Comments on bound choices, and on which `Syscalls.tla` abstractions remove real outcomes. | None (documentation). |

## 7. Verify before relying on this

- The `=>` counts in F2 come from `grep -cE '^[A-Za-z]+ *==.*=>'`. They miss
  multi-line definitions and include definitions that are not invariants. Read each spec.
- "No liveness anywhere" (F1) comes from grepping `formal/tla/` and `tools/tla*.py`
  for `PROPERTY`, `WF_`, `SF_`, `~>`, `liveness`. Liveness defined elsewhere (for
  example generated at test time) would have been missed.
- The claim that mutated specs show reachability only in the mutated spec (F2) is
  general reasoning; individual mutations may in fact leave the guard path unchanged.
- God results quoted here are from its READMEs; I did not re-run TLC, `check.py`
  or Lean in God. That includes the Epicurus figure of 65,536 states.
- The `-deadlock` finding in F1 is from reading `_run_tlc`, and covers what runs through
  it. `run_kill_children.sh` calls TLC itself with deadlock checking **on** (its
  `plain_guard` control expects "Error: Deadlock reached"), so KillChildren is the
  exception. I did not check `run_shim_table.sh`, nor how many specs would newly fail
  without the flag.
- `_run_tlc` no longer passes `-continue`. The liveness tests call TLC through
  `tests/support/tla_live.py`, also without it.
- The two `KnownImpliesReproducer` cases named in F2 are inferred from the spec's
  header comment (one signature, two base names, smaller trigger); check them against
  the actual actions before writing the witnesses.
