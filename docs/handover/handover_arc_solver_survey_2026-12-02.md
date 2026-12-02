# Handover — Non-AI/ML ARC-AGI Solver Survey → Porting Candidates

**Date**: 2026-12-02
**Status**: Complete survey (internet + GitHub); porting candidates ranked and spec'd
**Related**: `handover_coverage_posterior_2026-12-02.md` (the AlexNot port this continues);
`docs/port-backlog.md` (the grep-first discipline this follows)

> Standing note: this is the second ARC-AGI-lineage survey. The first
> (*AlexNot2026.pdf*) produced the coverage-posterior calibration port. This
> one surveys the *rest* of the non-neural ARC solver lineage — the 2020
> Kaggle podium, the DSL/ILP/constraint families, and the 2025–26 symbolic
> survivors — strictly for features/algorithms/ideas portable to fuzzer-tool.
> Neural, LLM and test-time-training solvers are catalogued only as lineage
> context; nothing is ported from them.

---

## 1. Why this lineage at all

Every static ARC solver is a pure-symbolic search system wrapped around an
exact verification oracle (replay the candidate program on every
demonstration pair; reject on any mismatch). That is the fuzzer's own shape:
mutate → execute → coverage oracle → admit/reject. The prior AlexNot port
(one idea, one module, 274 green tests) validated the mapping. The solvers
below carry five more load-bearing ideas worth porting, and one
(IDL/parsimony framing) that is already half-present in the tree.

Shared vocabulary, for the mapping table in §3:

- **support pair / demonstration** → corpus seed (the known-good example).
- **program / candidate** → mutation plan (op + position + value).
- **exact verifier** → the coverage/execution oracle.
- **task** → the format class of the target (its "rule" = the parser's field logic).
- **out-of-model mass** → Chao2 unseen-edge richness (already ported).

## 2. Solver inventory (non-neural only)

Scores are as reported by the sources cited; different eval splits are not
comparable across rows (the classic ARC category error — see the ARC Atlas
note in §6).

| # | Solver (author, year) | Approach in one line | Reported result | Source |
|---|---|---|---|---|
| 1 | **Icecuber** (Johan Sokrates Wind, 2020, Kaggle 1st) | Greedy enumerative search over a DSL of 142 unary transforms (42 base functions); DAG dedup of intermediate results; greedy stacking combiner for output assembly | 20/100 private tasks (2020 winner) | kaggle.com/competitions/abstraction-and-reasoning-challenge/writeups/icecuber-1st-place-solution-code-and-official-docu · github.com/top-quarks/ARC-solution (C++, ARC-solution_documentation.pdf) |
| 2 | **Alejandro de Miquel** (2020, Kaggle 2nd) | DSL of 50+ functions searched by a **genetic algorithm** over op sequences; fitness = pixel difference vs outputs; heavy pre/postprocessing (rotations, color recoding) | ~20% of test set | alejandrodemiquel.medium.com/finishing-2nd-in-kaggles-abstraction-and-reasoning-challenge-24e59c07b50a · github.com/alejandrodemiquel/ARC_Kaggle |
| 3 | **Ilia Larchenko** (2020, Kaggle 3rd) | Abstraction lattice (colors / blocks / masks), 32 predictor classes; **intersection filtering** — keep only candidates consistent with *every* demonstration; hash-based caches + dedup of equivalent representations | ~18% (138 train / 96 eval solved) | github.com/IliaLarchenko/abstract_reasoning |
| 4 | **alijs** (2024, ARC Prize 3rd @ 40%) | Brute-force DSL search, the icecuber lineage improved | 40% private (2024) | arcagibook.com/winning-solutions · ARC Prize 2024 official report |
| 5 | **Michael Hodel arc-dsl** (2023; Lab42 2022 winner) | Small generic functional DSL (~35 combinators: objects, colorfilter, fill, merge, paint, shift…); hand-written solver programs per task | 6% (2022 ARCathon) then 30%+ record post-event | github.com/michaelhodel/arc-dsl (349★) |
| 6 | **RE-ARC** (Hodel, 2024) | **Generator + verifier per task** (400 pairs): sample unlimited verified examples per task, with difficulty and runtime metrics | data engine beneath several 2025 winners | github.com/michaelhodel/re-arc (366★) |
| 7 | **Ferré MDL solver** (2024) | DSL program search ranked by **minimum description length**; object-centric representation | ~20% training | via Bratus et al. survey §5.1.2 |
| 8 | **Ainooson et al.** (2023) | Multi-level object-centric search | slightly > 20% training | via survey §5.1.2 |
| 9 | **Xu et al. 2023; Lim et al. 2024** (abductive symbolic solver) | **Constraint-guided / abductive search** over object relations | 35–50% on object-centric subset | via survey §5.1.2 |
| 10 | **Neumann & Pintér** (2023) | Non-procedural program induction, object-centric | < 20% | via survey §5.1.2 |
| 11 | **Fischer et al.** (2020) | **Grammatical evolution** (GA over grammar derivation sequences) | low | via survey §5.1.2 |
| 12 | **Basaldúa** (2020) | **MCTS over transformation sequences** | low | via survey §5.1.2 |
| 13 | **Coombe et al.** (2024) | Learning classifier systems | low | via survey §5.1.2 |
| 14 | **Joffe & Eliasmith** (2025, ARC Prize paper-track runner-up) | **Vector symbolic algebras** (holographic reduced representations) | low | via survey §5.1.2 |
| 15 | **ILP family**: Xu et al. 2024 (1D-ARC), Cropper & Cerna 2025, Hocquette et al. 2024, Hocquette & Cropper 2025 (relational decomposition), Witt et al. 2023 (divide-and-conquer) | **Inductive logic programming** — learn first-order clauses from examples | up to **90% on 1D-ARC**; ~20% training on 2D | via survey §5.1.5 |
| 16 | **Favole, Mongardi, Squillero, Tonda** (Nov 2026) | "Ceci n'est pas une pipe": first fully-symbolic **evolutionary** submission to ARC-AGI-2 main contest — co-evolves the **grid parser + program + output projector**; symbols grounded in core-knowledge priors; **object-aware partial-credit fitness** (grades partial correctness beyond pixel diff) | contest submission | arxiv.org/abs/2611.13831 |
| 17 | **AlexNot** (Case & Danger, 2026) | Compression-scored program inductor; island-model evolution; dummy-program out-of-model mass; reliability diagram | 13.33% ARC-AGI-2 public | **ported** — see handover_coverage_posterior_2026-12-02.md |

Lineage context (not ported — neural/LLM, listed to justify exclusions): the
ARChitects/TTT (task-local fine-tuning), NVARC 2025 (synthetic curriculum,
$0.20/task), CompressARC (a neural decoder trained by an MDL loss — its
*principle* is ported as P2, its architecture is not), Greenblatt/o3/imbue
code evolution (LLM sampling). ARC-AGI-3 preview agents (Blind Squirrel:
observed-state graph + anti-repetition frontier; Just-Explore: training-free
salience with budget discipline) are interactive-benchmark agents but their
exploration discipline maps onto seed/novelty machinery the tree already
has (§5).

## 3. Technique → fuzzer mapping

| ARC technique | Origin | fuzzer mapping | Status |
|---|---|---|---|
| Greedy enumerative search + DAG dedup of intermediates | Icecuber | Pre-exec dedup of mutant outputs (hash the post-mutation buffer; skip execs whose output hash was already rejected) — complements the execution bloom filter, which dedups *executions* not *mutation outputs* | **P4 — new** |
| Recoloring / canonicalization preprocessing | Icecuber | Normalize relative offsets / counters to canonical form before structural ops, re-project after | P7 |
| Symmetry doubling (diagonal flips) | Icecuber | Equivalence-class augmentation of seeds under format symmetries | weak (format-specific) |
| Parsimony ranking of candidates (fit, #ops, #pieces) | Icecuber top-3 rule | Tie-breaker in seed admission: equal coverage → prefer fewer bytes touched / smaller output | folded into P2 |
| GA over **op sequences** with diff fitness | de Miquel | `op_genetic` scheduler: population of op-plans, fitness = realized coverage delta | **P1 — new** (`core/ga.py` is a GA over seed *bytes*; no op-plan GA exists among the 64 op schedulers) |
| Intersection filtering (candidate must hold on ALL demonstrations) | Larchenko | Cross-seed consistency gate for format-learner hypotheses (k-fold over corpus seeds of the same FormatCluster) | **P3 — new** |
| Hash-cached blocks/masks + dedup of equivalent representations | Larchenko | same as P4 | P4 |
| Generator + verifier + difficulty metrics per task | RE-ARC | Generated-seed admission: verified-valid + difficulty-banded sampling (mid-difficulty preferred) | partial (`gen_format_seeds.py`, `.gram` files with consistent sizes/CRCs exist; difficulty banding does not) |
| MDL model selection for hypotheses | Ferré / CompressARC / AlexNot | Format-model selection and admission tie-breaker by measured compressed size (existing PPMD analyzer as oracle) | **P2 — new** (analyzer exists; used as novelty signal only, never as parsimony tie-breaker) |
| Constraint-guided / abductive search over object relations | Xu / Lim | SMT-constrained *generation* of consistent length/count fields (pre-generation vs post-hoc FrameShift repair) | candidate (z3 machinery exists) |
| ILP: first-order clauses over chunk predicates, 1D restriction | Cropper lineage | Clause learner over atom tables (MP4/ISO-BMFF/WebM = 1D object sequences): learn `size(A) = offset(next) − offset(A)`-style clauses, verify on held-out seeds | **P5 — sketch** |
| Co-evolve parser with program (re-segment on residual error) | Favole 2026 | Re-segmentation trigger in the format learner when a cluster's backtest residual spikes | P6 |
| Object-aware partial-credit fitness | Favole 2026 | Graded reward: credit mutants by cmplog distance-to-gate improvement, not only new-edge binary | candidate (cmplog dense-progress reward exists; extend to op-plan fitness) |
| MCTS over transform sequences | Basaldúa | — | **already present** (`seed_mcts.py`) |
| Vector symbolic fingerprints | Joffe & Eliasmith | HRR fingerprints for seed diversity quotas | exploratory, skip |
| Grammatical evolution | Fischer et al. | GA over grammar derivations | **mostly present** (gramatron + `core/ga.py`; a bridging experiment only) |
| State-graph frontier / anti-repetition | Blind Squirrel (ARC-AGI-3) | — | **already present** (first-seen ids, novelty machinery) |

## 4. Ranked porting candidates — implementation details

Ordered by (value / effort) × wiring already in place. Every item lands
behind a flag, gets a falsification + adversarial test (Hard Rule 23), an
A/A control where it compares anything (Hard Rule 46), and a ledger row if
it changes behaviour (Hard Rule 59). Doc-only numbers below are from the
survey sources, not measured here.

### P1 — `op_genetic`: genetic algorithm over operator plans

**Origin.** de Miquel 2020 (GA over DSL op sequences, pixel-diff fitness);
the ARC lineage repeatedly confirms plan-level search beats op-level
bandits when ops *interact* (icecuber's composed depth-4 programs;
Favole's co-evolution).

**What it is.** A 65th op-scheduler family, but the first whose arm set is
*plans* (short op sequences), not single ops. Population of N plans
(default 64, Hard Rule 54 bound), each a tuple of ≤ 8 ops drawn from the
per-input dispatch list. Selection is fitness-proportional; variation is
crossover (single-point on two parents) + point mutation (replace one op);
elitism keeps the top 4. Fitness = windowed mean of the plan's realized
coverage delta — the same reward `_reward.py` already computes per op,
aggregated per plan.

**Wiring (exact sites).**
- New `src/fuzzer_tool/core/schedulers/op_genetic.py`, following
  `op_softmax.py`'s shape: `select_op()` pops the next op of the currently
  armed plan; `record(op, reward)` accumulates the plan's fitness;
  `bandit_stats()` reports population/fitness/generation.
- Register the name in `_OPERATOR_STRATEGY_NAMES`
  (`services/fuzzer.py:272`); `_register_arms` then wires it. Declare
  `supports_priors = False` (Hard Rule 40) — plan crossover, not
  informative arm priors.
- RNG strictly from `core/rand_pool.py` (Hard Rule 16). No scipy.
- `lizard --CCN=15` clean on the new module (Hard Rule 45).

**Tests.** TDD (Hard Rule 38): scripted-RNG determinism (Hard Rule 39 —
inject a fake pool, assert the exact plan sequence and crossover cuts);
falsification — a population fed constant rewards must not converge to one
plan before the generation bound; adversarial — empty dispatch list,
single-op list, plans shorter than crossover point; A/A control — two
instances fed identical rewards and identical RNG must produce identical
populations (Hard Rule 46). Wired-in inspect test pinning
`op_genetic` within `_OPERATOR_STRATEGY_NAMES` (the
`test_regression_resize_on_drops.py` pattern).

**Measurement.** `tools/lib/bench_paired.py` vs `op_softmax` on fuzzgoat
(clang build, Hard Rule 52), ledger row regardless of outcome. If plans
win, sweep population {16, 64, 256} before claiming scale.

### P2 — MDL parsimony tie-breaker in seed admission

**Origin.** Icecuber's top-3 rule (fit, then fewest transforms, then
fewest pieces); Ferré (MDL program search); CompressARC (description length
as the *only* training signal); AlexNot (compression = understanding).
The Bratus survey's "no-pretraining class" framing is exactly this
principle: prefer the hypothesis that compresses.

**What it is.** In `CorpusManager` admission, when two candidates tie on
coverage delta, admit the one that lowers corpus compressed size. Uses the
existing PPMD machinery (`analyzer_corpus_compression.py`:
`compute_corpus_stats`, `compute_seed_ratio`) as the oracle — note the
tension with its current role: the analyzer today treats *poorly*
compressing seeds as novel (diversity signal); the tie-breaker rewards
*good* compressing seeds *only at equal coverage* — structure-seeking bias,
not redundancy pruning. Both directions coexist: novelty for selection,
parsimony for admission ties.

**Wiring.** Behind `--mdl-tiebreak` (default off); invoked only on
admission ties (rare path, no per-exec cost); bounded by the existing
LRU cache in the analyzer. Effect measured as the A/B (ledger row);
no-op on targets whose coverage never ties.

### P3 — Cross-seed consistency gate for format hypotheses

**Origin.** Larchenko's intersection filter: a candidate transformation is
kept only if it explains *every* demonstration — never just one.

**What it is.** In the format learner
(`core/analyzers/analyzer_format_learner.py`), a hypothesis (field
boundary / dependency) is promoted from a cluster's Timeline only if it
backtests on k held-out seeds of the same `FormatCluster` (default k=3),
not just on the seed that produced it. The learner already keeps
"backtest history" per hypothesis — the gate turns that from
advisory into a promotion condition.

**Tests.** Falsification — a hypothesis true on its producing seed and
false on one held-out seed must stay unpromoted; A/A — identical clusters,
identical verdicts. Cost: k extra backtest replays per promotion, at
learner cadence, not per exec.

### P4 — Semantic pre-exec dedup of mutant outputs

**Origin.** Icecuber's DAG dedup (skip recomputation of duplicate
intermediate images) and Larchenko's hash caches + dropping of redundant
representations producing identical results.

**What it is.** Before scheduling an execution, hash the post-mutation
buffer (xxh64 — the repo's default hasher) and skip the exec when that
hash was already produced *from the same base seed* and already rejected
(no new coverage). Distinct from the execution bloom filter (dedups
identical executions) and from seed dedup (whole-corpus identity): this
catches different ops yielding the same bytes from the same seed —
wasted execs the bloom filter only confirms after the fact.

**Wiring.** Small ring/LRU per active seed (bounded, Hard Rule 54) in the
mutation→dispatch path; flag `--mutant-dedup`; skip counted in
`reject_stats`. **Measurement is the whole point:** the win rate is the
percentage of execs skipped; bench_paired fuzzgoat, ledger row; if the
skip rate is < 1% on real formats the feature is not worth its hash cost
and the row records that.

### P5 — 1D-ARC-style ILP clause learner for atom-based formats (sketch)

**Origin.** The ILP family's 1D-ARC result (up to 90%): restrict induction
to one dimension, and first-order clause induction becomes both tractable
and verifiable. Container formats with atom/chunk tables (ISO-BMFF/MP4,
Matroska, Ogg, RIFF) are *literally* 1D object sequences: an ordered run
of (type, size, offset) objects.

**What it would be.** A clause learner over the atom table observed across
corpus seeds of one format: predicates `atom(A)`, `type(A,T)`, `size(A,S)`,
`offset(A,O)`, `next(A,B)`; induce clauses like
`size(A) = offset(next(A)) − offset(A)` (contiguous boxes),
`size(A) ≤ filesize − offset(A)` (bound clauses), and per-type constants
for fixed-size atoms (`ftyp`). Output: `field_constraints`-style rules fed
to the existing constraint machinery (FrameShift repair, structural
mutators) — learned, not hand-written.

**Status.** Sketch only — the largest item here (a mini top-down ILP
engine, ~2–3 weeks with tests). Hold until P1–P4 land; the payoff is
formats where hand-written mutators thin out (`--in-tree-vendor` oddities,
proprietary containers). Verify first that `core/field_map.py` +
`weizz_tags.py` do not already learn size-offset relations (§5 audit says:
they infer field boundaries and roles, not cross-field arithmetic clauses).

### P6 — Co-evolving segmentation (Favole) — re-segment on residual

When a FormatCluster's backtest residual error exceeds a threshold, drop
and re-derive its field segmentation (currently segmentation is inferred
once and refined only incrementally). Favole's finding: co-evolving the
*parser* with the *program* is what makes task-specific languages emerge.
Small change to the learner's cluster update path; measure against the
learner's existing backtest metric.

### P7 — Canonicalization for structural mutators (icecuber recoloring)

Before size/count mutations on chunked formats, rewrite the input to
canonical form (relative offsets → absolute, little-endian normalized),
mutate, re-project. Mirrors icecuber's recoloring preprocessing, which
"solves some easy tasks outright" by making cross-sample structure
comparable. Fold into individual format mutators where waste is measured
(post-P4 measurement will show whether invalid-region waste justifies it).

## 5. Already in the tree (the grep-first audit)

Per `docs/port-backlog.md` discipline — checked against live code before
proposing anything above:

| Ported idea | Evidence |
|---|---|
| GA (seed-level, not op-plan) | `core/ga.py` — population of input bytes, crossover/splice, fitness = edge count + novelty + diversity + freshness; **no op-plan GA** → P1 stands |
| MCTS over selections | `core/schedulers/seed_mcts.py` (Basalduña's transform-MCTS validated by lineage) |
| PPMD compression analyzer | `core/analyzers/analyzer_corpus_compression.py` (novelty signal + prune rank; **no parsimony tie-breaker** → P2 stands) |
| Format learner with backtests | `core/analyzers/analyzer_format_learner.py` — per-FormatCluster Timeline + hypotheses + backtest history (**no cross-seed promotion gate** → P3 stands) |
| Execution dedup | bloom filter on executions (`adapters/`, `core/bloom_fold.py`); **no mutant-output pre-exec dedup** → P4 stands |
| Verified-consistent seed generators | `tools/gen_format_seeds.py`, `dictionaries/*.gram` with internally consistent sizes/CRCs (RE-ARC's generator+verifier, minus difficulty banding) |
| SMT machinery | `core/z3_lifecycle.py`, cmplog Z3 solving (Xu/Lim constraint-guidance substrate present; the length-field *generation* instantiation remains open) |
| Field constraints / weizz tags | `core/field_constraints.py`, `core/weizz_tags.py` (boundary/role inference; no cross-field arithmetic clauses → P5 stands) |
| Novelty / first-seen / frontier | `core/novelty_hist.py`, first-seen ids, `core/novelty_confirm.py` (Blind Squirrel's state-graph frontier discipline already embodied) |
| Elo arbitration over strategies | the meta-scheduler (the ARC-AGI-3 "harness" insight — arbitrate a pool of specialists — is the repo's own architecture) |

## 6. Sources

- Bratus, Jenny, Lindhardt Plesner, Wattenhofer — *A Survey on the
  Abstraction and Reasoning Corpus* (TMLR 2026; PDF mirror
  tik-old.ee.ethz.ch, local extract `repos/arc_survey_bratus2026.txt`):
  the taxonomy (§5.1 discrete program synthesis: greedy / advanced discrete
  / neural-guided / library learning / ILP; §5.3 soft induction; §7
  datasets: RE-ARC, 1D-ARC, ConceptARC, Mini-ARC, BARC) and the
  no-pretraining data-exposure classes.
- Vahdati, Aioanei, Suresh, Lehmann — *The ARC of Progress towards AGI: A
  Living Survey* (arXiv:2603.13372): 82 approaches across ARC-AGI-1/2/3.
- ARC Atlas, "Winning Solutions" (arcagibook.com/winning-solutions): the
  2020→2026 podium lineage and the "search relocated, never deleted"
  framing; also the four- meanings-of-"winning" protocol note used in §2.
- Icecuber's Kaggle write-up (full post fetched) +
  github.com/top-quarks/ARC-solution; de Miquel's Medium post +
  github.com/alejandrodemiquel/ARC_Kaggle;
  github.com/IliaLarchenko/abstract_reasoning (all three fetched and read).
- github.com/michaelhodel/arc-dsl and github.com/michaelhodel/re-arc
  (READMEs fetched).
- Favole, Mongardi, Squillero, Tonda — *Ceci n'est pas une pipe* (arXiv
  abstract 2611.13831, fetched).
- arcprize.org/guide/1 (approaches taxonomy), arcprize.org ARC Prize 2025
  Technical Report (arXiv:2601.10904).
- GitHub repository/code search (per user request): confirmed top-quarks,
  de Miquel, Larchenko, Hodel×3 (arc-dsl, re-arc, arc-golfing),
  nothsm/arc-experiments (brute force / MCTS / grammar notebooks, Haskell
  evaluator, ARCLean), etimush/ARC_NCA, iliao2345/CompressARC,
  imbue-ai/darwinian_evolver — plus a tail of 2026 low-star symbolic
  solver repos (NPG11/arc-agi-symbolic-solver, arniejimenez-spec/
  arc-agi-2-solver, akmalkhaniub/arc-prize-solver-2026) catalogued but not
  individually credible enough to cite as technique sources.

## 7. Suggested order

P4 (smallest, pure measurement) → P1 (scheduler, self-contained) → P2 →
P3 → P6 → P7, with P5 held as a sketch until the measurement-driven items
prove the lineage's value a second time. Nothing here starts without its
A/B plan (Hard Rules 58/59); nothing lands unmeasured.

## 8. Addendum (2026-12-02): additions from a second web pass

Items the first pass did not carry. Figures are self-reported by the papers.

| Solver / finding | Approach in one line | Reported result | Source |
|---|---|---|---|
| **Icecuber public vs hidden gap** | Same 2020 solver, re-scored on the ARC Prize leaderboard | 39% public eval vs 17% semi-private | arcprize.org/blog/introducing-arc-agi-public-leaderboard |
| **Favole et al. (Nov 2026) numbers** | Row 16's contest submission, with scores | 110/400 ARC-AGI-1 public eval at pass@2 (3,840 s/task); 3/120 on ARC-AGI-2; extra search time raised fits, not solves | arxiv.org/abs/2611.13831 |
| **ARGA** (Xu et al., 2022) | Grid -> graph abstractions, complete tree search over a graph DSL, constraint acquisition prunes | ~3 orders of magnitude fewer candidates than icecuber on tasks it solves; DSL coverage is small | arxiv.org/abs/2210.09880 |
| **GPAR** (2024) | Each task as a generalized planning problem; PDDL-based DSL, off-the-shelf planner does the synthesis | no headline score recorded here | arxiv.org/abs/2401.07426 |
| **Bidirectional program search** (Alford et al., 2021) | Neural-guided search in both directions, using function inverses from the output side | hybrid (not purely symbolic) | arxiv.org/abs/2110.11536 |

### Consequences for the backlog

- **Row 9 (Xu / Lim):** ARGA is the concrete instance. Abstraction is chosen before search, so P7's canonicalization (re-project after a structural op) is the same move; this strengthens P7's case.
- **P6 trigger:** Favole's result that more budget does not convert fits into solves argues for gating re-segmentation on backtest residual only, never on elapsed time or exec count.
- **Public-set overfit:** icecuber's 39% -> 17% is the reason every port stays behind an A/B plan on held-out targets (Hard Rules 58/59), not just the seed corpus.
- **GPAR / bidirectional search:** no mapping proposed. A planner over format-field constraints would overlap the z3 length-field generation candidate; revisit only if that one is picked up.
