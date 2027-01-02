# Port backlog

The single list of what is still worth porting into `daedalus/fuzzer`, merged
from four surveys that each kept their own ranking:

| origin | dates | what it covered |
|---|---|---|
| six external sources (nowarp, fitzgen, bernsteinbear ×3, Binvariants, PowerFuzz) | 2026-08-23 | technique-level items, `R*` |
| "A Tale Of Four Fuzzers" (matklad / TigerBeetle) | 2026-08-21 | self-testing methodology, `P*` |
| internet survey (AFL++/academic/grammar/substrate) | 2026-08-25 | 29 tiered candidates |
| GitHub fuzzer survey + FFmpeg harness survey | 2026-08-28 | engine `I.*`, harness `II.*` |

Merging them was the point: four documents proposing four different routes to
structure-aware generation, and three proposing overlapping ways to decide which
bytes to mutate, is not visible while each lives in its own file. Items are
grouped by **the problem they solve**, ranked within the group, and every entry
keeps its origin tag so the original reasoning is findable in git history.

**Before starting anything here, grep for it.** Every one of these surveys
opened with a shortlist and found most of it already implemented — the
2026-08-28 pass began with five engine "gaps" and four were in the tree. The
effort estimates are guesses made from the sources; only the status column of
each original was ever grepped against live code, and that was weeks ago.

**Everything here should land behind an A/B flag** in the `--no-adaptive-havoc`
shape and be measured through `tools/lib/bench_paired.py`. No item below has a
measured coverage delta.

---

## A — Structure-aware generation

Four proposals for one gap. Ranked by plumbing already in place, which is not
the order any single source gave.

**A1. Grimoire-style generalization (implemented 2026-10-04, `--grimoire`, `864d3b26`, unmeasured)** (`I.4`, LibAFL `GeneralizationStage`) —
blank spans of an input, re-execute, keep the spans whose removal does not
change coverage. Yields structure and recombinable tokens with **no grammar
supplied**, which is exactly where the ~155 hand-written format mutators have
nothing to offer. Lands as a new stage beside deterministic/havoc and reuses the
colorization executor loop almost verbatim — same "mutate, compare path
checksum" shape. **Effort M, and cheapest of this group because the plumbing
exists.** Start here.

**A2. Gramatron — grammar automatons instead of parse trees (implemented 2026-11-15, `gramatron_*` ops, unmeasured)** (`I.3`,
HexHive/Gramatron ISSTA'21, also vendored in AFL++). Restructures the CFG into
an FSA so an input is a *walk*; splice becomes a state-matched cut of two walks.
Claims unbiased sampling and more aggressive mutation than parse-tree operators.
Lands in `core/grammar.py` next to `TreeMutator`/`SubtreePopulation`; the
`.gram` loader is the input side already. Caveat: exactness holds only for
non-self-embedding grammars. **Effort M.**

**A3. Tree-sitter operator category** (`R6`). `grammar.py` and
`tree_mutator.py` already cover the space; what tree-sitter adds is the
*ecosystem* — maintained grammars for real languages instead of hand-written
S-expressions. The 13 strategies (`ts-del`, `ts-bank`, `ts-add`, `ts-swap`,
`ts-shrink`, `ts-lit`, `ts-dup`, `ts-ins`, `ts-range`, `ts-chaos`, `ts-kdel`,
`ts-kins`, `ts-stutter`) ship with hardcoded weights upstream; our schedulers
would learn the split per target — seed from the source's weights, let the
bandit move them. The genuine architectural addition is the **bank**: a
`TSSymbol`-indexed pool of subtrees harvested across the corpus, refreshed as
the queue grows, keyed by symbol *name* not numeric `TSSymbol` so it survives
`--resume`. Caveats from the source: grammar quality dominates (grammars
emitting `ERROR` nodes degrade everything downstream, and `ts-chaos` patches
that rather than fixing it), and `ts-ins`/`ts-add` without a good initial corpus
accumulates oversized entries — wire to the minimizer. **Effort ~1 week
including the bank, and only worth it if a real text-format target is in scope.**

**A4. FormatFuzzer decision seeds (implemented 2026-09-06, `--formatfuzzer`, `e445fdc0`, unmeasured)** (`#9`, USENIX Sec '21, `uds-se/FormatFuzzer`).
Compiles community 010 Editor binary templates (170+ formats incl. MP4/PNG/AVI/ZIP)
into parser+generator pairs; the byte fuzzer mutates choice bits while output
stays valid. Would generalize the hand-written mutator family. **Effort M.**

---

## B — Deciding which bytes to mutate

**B1. Identifier canonicalization** (`R3`) — ~50 lines, and the only cheap item
in this group. Splice-style mutations shuffle identifiers, so results fail on
trivial cross-reference errors long before reaching anything interesting. Emit a
*second, canonicalized* corpus where every identifier is renamed to a uniform
deterministic pattern (`v0`, `v1`, …) and fuzz that; splices then cross-reference
correctly by construction. A `tools/` preprocessing step producing a sibling
corpus dir — keep both, never overwrite. Whether a binary analogue exists
(normalizing internal offsets/IDs before splicing) needs its own analysis;
`core/field_constraints.py` is where that would start. **Do not assume it
transfers. Effort ~half a day for the text case.**

**B2. FairFuzz-style rare-branch masks (implemented 2026-09-30, `--pos-rare-mask` position arm, `899a60ec`, unmeasured)** (`I.5`) — per rare edge, compute which
byte positions can be mutated while still hitting it, and restrict mutation to
the complement. The "which branch is rare" half is done: `_edge_owner_count`
rarity was corrected in the edge-distribution work (`0afc439`). Only the mask
half is missing. **Effort L–M, lower confidence than the rest — measure against
the existing rarity bonus first, the two may overlap.**

**B3. Deviating-block probing taint** (`#15`, WindRanger ICSE '22) — static +
dynamic identification of "deviation basic blocks" en route to targets; effector-map
probing maps stubborn branches to controlling offsets. cmplog solves comparisons
globally; this localizes them. **Effort M.**

**B4. Learned mutation-field gradients** (`#16`, IDFuzz USENIX Sec '25) — small
network trained on historically productive mutations near targets; gradients
locate critical input fields. Reported −91.9% ineffective mutations, 2.48×
faster CVE repro. **Effort M.**

**B5. DataFlowTrace taint + focus_function** (`#20`, libFuzzer/OSS-Fuzz DFSan) —
byte→function taint traces concentrate mutations on relevant bytes and energy on
a focus function. Exact mapping, versus colorization's trial-and-error. Needs a
second dfsan-instrumented build plus a Python trace collector. **Effort M–H.**

**B6. Input Processing Tree auto-repair** (`#21`, NestFuzz CCS '23) — DFSan-taint-derived
inter-field and nesting dependencies; cascading mutation auto-repairs
length/offset/container fields when mutating nested structures. Automates what
`core/analyzers/analyzer_frameshift.py` plus the hand-written mutators do by hand. **Effort M–H.**

---

## C — Feedback channels beyond edges

**C1. Invariant-violation feedback** (`R2`, FuturesLab/Binvariants FSE'26) —
the highest-novelty item in this whole backlog, and the one that fits a real
gap: we are rich on the mutation side and conventional on the feedback side
(edges, hit-count buckets, per-edge max, cmplog). Binvariants learns
register-level likely invariants offline and uses **violations** as signal
alongside coverage. It needs ASLR disabled for consistent basic-block addresses
between learning and fuzzing — already done for context-sensitive edge coverage,
so the prerequisite is in place.

The repo's own unimplemented enhancements are the interesting part: *adaptive
learning during fuzzing*, applying invariant updates to a **copy** and
committing only on `FSRV_RUN_OK` so crashing runs don't corrupt the set; and, as
invariants stabilize and violations get rarer, a `perf_score`/`top_rated`
reweighting toward early-stage test cases — which is exactly what our schedulers
are for, arguably a better home for adaptive RLI than AFL++. Cross-basic-block
invariants are also unimplemented upstream; it is single-block only.

**Scope it down before building anything.** Full register-level tracing is
weeks. Start with invariants over the **cmplog operand values already captured**
in `core/cmplog.py` — learn ranges per comparison site, flag violations. Reuses
existing plumbing (`core/analyzers/analyzer_checksum_learner.py` already mines `f._cmplog.pairs`
for a different purpose, so the access pattern exists) and answers whether the
signal is worth the full build. **Open risk, and the first thing to measure:**
the proxy may saturate immediately — if nearly every input violates some learned
range, the signal is noise. **Effort ~1 week for the proxy.**

**C2. Campaign-level novelty rate (implemented 2026-09-01, `tools/novelty_rate.py`, `955873f3`)** (`R5`) — the fraction of generated inputs
exercising at least one previously-unseen edge. We have novelty *signals* but
not this *metric*. It converges much faster than total edge count, so it would
make `bench_paired.py` cells shorter and lower-variance. Compute it offline from
recorded runs, not in the hot loop. **Cheap, and it improves the measurement
apparatus every other item here depends on.**

**C3. LBR branch sampling (implemented 2026-09-12, `--lbr`, `9a2dde1d`, unmeasured)** (`#19`, perf `PERF_SAMPLE_BRANCH_STACK`, Haswell+) —
last-32-branches statistical samples at near-zero cost; a secondary signal for
uninstrumented dependency code. One more event type in `perf_event.py`. **Effort L.**

**C4. Intel PT coverage (implemented 2026-09-12, `--intel-pt`, `f08ee470`/`14f3d6af`, unmeasured)** (`#27`, honggfuzz `--linux_perf_ipt_block` + libipt;
PTrix AsiaCCS '19) — module-free PT via perf AUX mmap buffers on kernel ≥4.2.
Indirect-block-only decoding is the proven stability baseline (~10–15%
overhead). `perf_shim.c` extension plus a libipt decode thread. **Effort M–H.**

---

## D — Seed scheduling and energy

**D1. Reachable-uncovered weighting** (`#13`, PrescientFuzz arXiv 2024) —
per-seed BFS-counted reachable-uncovered blocks from its trace, inverse-rarity
and depth weighted. Nearly free on the CFG/DWARF pipeline we already have; lands
as a seed-scoring feature atop `cfg.py`/`cfg_cache.py`. **Effort L.**

**D2. EcoFuzz energy allocation (implemented 2026-09-01, `--ecofuzz`, `5f0afba3`, unmeasured)** (`#12`, USENIX Sec '20) — adversarial-MAB
estimating per-seed new-path reward probability against observed average cost;
reported −32% execs at equal coverage. A scheduler arm plus a `SeedScorer`
schedule. **Effort L.**

**D3. Reaching-probability directed mode (partial 2026-11-08: `--distance-metric reach-prob`, unmeasured; selective instrumentation open)** (`#11`, SelectFuzz IEEE S&P '23) —
block fitness as averaged successor reaching probability instead of graph
distance, instrumenting only target-relevant blocks (<2% of reachable BBs) so
irrelevant coverage never pollutes feedback. `core/analyzers/analyzer_distance.py` math plus one LLVM
pass. **Effort L–M.**

**D5. Read the per-seed cost ledger we already keep** (Persistence Mechanics,
2026-08-29) — **mostly shipped, round 17.** The gating measurement said
per-seed exec cost is *not* clustered
(`docs/learnings/2026-08-29-per-seed-cost-ledger.md`), so the entry survived.
`core/cost_ledger.py` now carries the ledger: `cost_samples` as a denominator
counting exactly the executions whose time is in `total_time`, both persisted
across resume (they were not), and `effective_fuzz_count`, which expresses the
ledger in average-cost executions so any consumer built on it is arithmetically
a no-op on a target where cost does not vary.

Shipped consumers: stale-seed detection in
`StatsReporter._print_summary_seeds`, and the energy term in
`SeedPicker._pick_boltzmann_seed`. The three original readers
(`Fuzzer._cull_queue`, `Fuzzer.run`, `CorpusManager.auto_minimize_corpus`) were
rewired off `fuzz_count` at the same time.

**Still open on this entry:**

- **Done** (`649bfbbc`, null: `docs/learnings/2026-08-30-boltzmann-ab-result.md`). The **A/B for the Boltzmann change** through `tools/lib/bench_paired.py`. It
  changes seed selection and was not benchmarked. Down-weighting expensive
  seeds is down-weighting deep paths on targets where depth costs time, and
  that risk is unmeasured.
- The third candidate consumer, the age fallback in
  `EdgeTracker._maybe_prune`, is **unblocked but not shipped**. That function
  did not run at all (`max_tracked_seeds` went 200 → 200,000 in `fe8fd42`);
  the ceiling is now 1,000 with batched pruning and it runs again. Two premises
  behind the original write-up turned out to be wrong — the subsumption phase
  was *not* correct as it stood, and the fallback does not fire rarely, it is
  the only path that fires. Eviction now orders by unique coverage lost, which
  settles the "oldest first has no defence" complaint; whether cumulative
  execution cost also belongs in that ordering is the open part. Tracked in
  `docs/TODO.md`; measurements in
  `docs/learnings/2026-08-30-prune-ceiling-and-eviction.md`.

**Effort S–M** for what remains.

**D6. Stop rebuilding seed weights per pick** (algorithmica, prefix sums;
`docs/handover/handover_algorithmica_port_2026-11-02.md` §7.1) — six Elo arms in
`services/seed_picker.py` (`katz`, `branch`, `tang`, `aflgo`, `boltzmann`,
`ecofuzz`) build a Python weight list over the whole corpus, then walk it
linearly, on every pick. Port: numpy weights + `searchsorted`, or cached weights
in `core/fenwick_sampler.py` updated when a seed's metadata changes and rebuilt
when a shared input changes: `mean_exec_time()` (boltzmann, ecofuzz), Boltzmann
`_temperature` (reset every pick), AFLGo `max_distance`. Ecofuzz also calls
`record_snapshot` per seed per pick; a cache must keep that. Replacing
only the scan with `bisect` leaves the O(n) rebuild. Gate on the `cpu_user` A/A
control (handover §4.1). Unmeasured. **Effort S–M.**

---

## E — Corpus, reduction, crash triage

**E1. Crash message normalization and grouping** (`R5`) — `core/analyzers/analyzer_trace.py`
produces backtraces; what is missing is normalizing the message (strip
identifiers, source locations, numbers), grouping across runs sharing a
crashes directory, and caching
groups so previously-reported bugs don't resurface. The source's Solidity
campaign went from 157 AFL-unique crashes to 16 distinct locations. **Warning
worth repeating: backtrace parsing and grouping is where valid bugs get silently
dropped — test against known-distinct crashes.**

**E2. Grammar-aware reduction** (`#10`, Perses ICSE '18; ProbDD/WDD ICSE '25) —
reduce along grammar/token trees (~2% of ddmin output size); ddmin-to-fixpoint
alone shrinks ~68% further. Lands in `tmin.py`. **Effort L–M.**

**E3. OptiMin — corpus minimization as MaxSAT** (`I.2`, HexHive ISSTA'21) — edge
coverage as hard constraints, seed exclusion as soft constraints, solved with
EvalMaxSAT; markedly smaller corpora than greedy `afl-cmin`. Lands in
`services/minimize.py`, whose coverage mode is currently greedy set-cover over
edge maps. z3 is already a CI extra, and the paper's weighted variant (minimize
file size while maximizing edge hit counts) maps onto the rarity/crowding
weights from the edge-distribution work. **Effort L–M. Caveat straight from the
paper, do not oversell it: minimized-corpus *size* differences did not translate
to statistically significant bug or coverage differences — the win is iteration
rate.**

**E4. Root-cause crash clustering (implemented 2026-11-08, `crash-cluster`; fuzzgoat calibration negative 2026-11-11, stack signature wins)** (`#26`, Igor CCS '21) — minimize PoC traces
via coverage-reduction fuzzing, cluster by CFG similarity (Weisfeiler-Lehman
kernel). Kept 39 real bugs distinct where stack hashes inflate counts 10–100×.
Goes beyond the stack-hash dedup already shipped; reuses edge maps plus E2.
**Effort M–H.**

---

## F — Testing our own machinery

From the TigerBeetle source, whose framing is not about fuzzing *targets* but
about **fuzzing your own subsystems**: minimal data interfaces → drive them
through a seeded generator → assert an always-true invariant.

**F1. Minimal mutation interface (extraction implemented 2026-09-02, `86263051`/`d16f99ce`; derived-cache invariants open)** (`P1-4`) — the clearest structural finding in
the repo. `services/operators.py` (3,511 lines) references `self.f` — the
`Fuzzer` instance, itself 5,239 lines — **423 times**, but touches only **29
distinct attributes**, and the distribution is extreme:

| attribute | refs |
|---|---:|
| `self.f.max_len` | 133 |
| `self.f._rand_pool` | 116 |
| `self.f.corpus` | 17 |
| `self.f._cmplog` | 15 |
| `self.f._crash_mi` | 9 |
| everything else (24 attrs) | ≤ 5 each |

**249 of 423 references — 59% — are an `int` and a PRNG.** The essential
interface of the mutation layer is roughly `(max_len: int, rng: RandPool)` plus
read-only views of the corpus and cmplog tables; the rest is accidental
dependency, mostly lazily-constructed format-mutator singletons that could be
owned by the operators themselves.

The cost is already being paid: `tests/test_operator_smoke.py` has to build a
full `Fuzzer` — temp corpus dir, temp crashes dir, a compiled `targets/test_target`
binary — to call `_op_bit_flip` on a bytearray, which is why that test can only
afford one buffer instead of thousands. Fix the interface and that test becomes
a real fuzzer for free.

The prerequisite is done: `MutationContext` already replaces the `Fuzzer` in
`core/mutator_interface.py`'s `mutate()` and `is_available()`, closing the
`**ctx` leak while that interface still had no implementors. ~~**What is not
started is the `operators.py` extraction itself** — threading `ctx` instead of
`self.f`, mechanical for most of it since 249 refs are a rename of
`self.f.max_len` → `ctx.max_len`.~~ Done (`86263051`, `d16f99ce`): 57
`self.f` refs left in `operators.py` (was 423).

Related and cheap while in there: `_havoc_table`, `_havoc_trials`,
`_elite_pool_corpus_len`, `_redqueen_sorted_version`, `_region_cache` and
`_invariants_corpus_len` are all derived caches of corpus state whose staleness
would be silent. `self._invariants` in `operators.py` plus
`tests/test_regression_hotpath_invariants.py` is the right pattern already —
each of those deserves a line in it.

**F2. Distribution assertions** (`P0-2`) — matklad's `route_decode` test looked
fine and generated **zero** valid codes in 100 million attempts; the fix was
counters plus `assert(counts.valid > 50)`. Nothing in our suite asserts anything
about the distribution of its own generated inputs. The clearest case is
`tests/test_operator_smoke.py`, which exercises every operator against a
*single* 32-byte buffer, `b"\x00\x01...\x07" * 4` — operators gated on structure
(`_op_der_*`, `nal`, `isobmff`, `protobuf`, `zip`, the 13 regularity operators)
decline on that buffer and the test still passes. It measures "the dispatch
table is wired up", not "the operators work".

The pattern is established in `tests/test_scheduler_convergence.py::TestHarnessCoverage`
and not yet applied elsewhere. Wherever a test generates inputs and branches on
validity, count both sides and assert both are non-negligible: the
`operator_registry` availability predicates and `MutatorBase.is_available` (a
permanently-declining operator should be a test failure, not a silent pass),
cmplog pair matching, and `core/structural_constraints.py` /
`core/field_constraints.py` (both satisfiable and violating instances). The
quick-and-dirty version is worth adopting as a review habit: drop an
`assert False` into a branch you believe is reached and confirm the suite goes red.

**F3. Random-method-order harnesses** (`P2-7`) — our subsystem tests call
methods in the order the `Fuzzer` happens to call them, which restricts them to
executions the real campaign produces. Instantiate one object, call every public
method in random order obeying only documented preconditions, and check one
weak but always-true invariant:

- `core/edge_tracker.py` — every tracked edge index stays within the map size;
  owner counts never go negative. (An owner-count bug on the SHM path has
  already been fixed once.)
- `core/bloom.py` — no false negatives, ever, under any interleaving of
  `add`/`query`/resize.
- `services/corpus_manager.py` — corpus entry count matches on-disk file count;
  every entry's edge set is a subset of the global map.
- `core/state_store.py` — `get`/`set`/`save`/`load`/`cleanup_legacy` in random
  order; `__len__` always equals the number of sections surviving a save/load cycle.

**F4. `--performance` mode** (`P2-8`) — we are closer to this than to anything
else in that source. `tools/gen_synthetic_target.py` is the right primitive and
its docstring already states the principle better than the source does: *ground
truth is known by construction rather than inferred from the target's behaviour,
which is what makes a false-negative rate measurable at all.* `--blocks`,
`--unstable N` and the provably-dead byte region are three known-by-construction
knobs; `tools/lib/bench_havoc_subop.py`, `docs/sweeps/` and
`tests/test_bench_paired_stats.py` are the beginnings of the harness. Formalise
a fixed-profile campaign mode — pinned seed, pinned synthetic target, pinned
fault profile, N execs — reporting a counter table (execs, unique edges, corpus
size, operator fire counts, cmplog hits), then A/B features against it.
**Inherit the caveat verbatim: this is hard to turn into a test that fails
*only* on bugs, so run it as an experiment harness, not a CI gate.**

**F5. Component-set bisect** (`R1`, `tekknolagi/omegastar`, under 200 lines and
already extracted non-JIT-specific) — bisect the **set of enabled components**,
not the input. Needs a consistent reproducer, stable identifiers, the ability to
set the active list, and the ability to observe which were used; `REGISTRY` has
all four. The motivating case is already paid for:
`docs/handover/handover_done_2026-09-06.md`, where a `SIGSEGV`
(`ip 0`, silent faulthandler) cost a session to hypotheses about BLAS threads
and shutdown-timing buffering before the cause turned out to be a vendored-zlib
link mismatch. An operator-set bisect answers "is any operator implicated at
all?" — no — in minutes. Applications: fuzzer-internal crash or hang → bisect
the enabled operator set; minimization hang → bisect the seed corpus; scheduler
misbehaviour → bisect the enabled scheduler set. Take the delta-debugging
detail: when a set reproduces but neither half does, hold one half fixed and
bisect the other, which is how operator *interactions* surface.

**Gating question, and it is F6:** bisect results are meaningless against a
non-deterministic reproducer. **Effort ~1–2 days once that is answered.**

**F6. Seed-discipline residue** (`P0-1`) — the pytest plugin landed and all 14
bare `Random()` calls are migrated and guarded by
`tests/test_seed_discipline.py`. The ~250 hardcoded seed literals were
deliberately not migrated. Whether deterministic replay under a fixed seed holds
today is an open question, and it gates F5.

**F7. Havoc sub-op availability** (`R5`) — `REGISTRY.available()` already does
enumerate-then-choose at the top level, but havoc's 11 inline branches in
`_apply_single_mutation` still select-then-guard, which is why guard failures
count as trials and why the 15% uniform floor exists to stop short-input-hostile
branches from starving. An availability predicate at that level would let the
floor shrink. Narrow, but it is the one place that argument still applies.

**F8. Repair as a stage** (`R5`) — checksum and field repair exist per-format;
making it a stage that runs once per mutated buffer, after the full mutation
round, would make all 155 operators coherent for free. **Must run after the
round, not per sub-mutation, or havoc pays it 2–16 times.** Open design
question to settle deliberately rather than by accident: repair rewrites bytes
the operator wrote, which muddies credit assignment — do repair-modified bytes
count against the operator?

**F9. `cycle_lock` regularity operator (implemented 2026-09-01, `48ea6d26`, unmeasured)** (`R4`) — the 100-prisoners puzzle is
governed by the longest-cycle distribution in a random permutation. An operator
building a permutation as a single n-cycle (worst case for any bounded
pointer-chase) or as all fixed points stresses traversal-depth paths in targets
that follow index chains: hash probe sequences, linked-list-in-array, jump
tables. Sits beside `perm_lock` in `core/mutations/structured.py`,
length-preserving, same construction discipline as the other regularity
operators. Read the `_FORMAT_BOOTSTRAP_RATE` caveat in `docs/TODO.md` before
reading anything into its measured yield. **Effort ~2 hours.**

---

## G — Execution substrate

**G1. SAND** — shipped: `--sand-target`, DEEP_DIVE §SAND.

**G2. userfaultfd write-protect snapshots** (`#18`, uffd-fuzz 2022) —
pure-userland dirty-page tracking in wp-mode: pristine bytes memcpy'd back per
iteration, restore <2 µs, ~1.8× median over persistent-mode fork reset.
x86-64-only. Extends `afl_shim.c` and `inprocess.py`; must intercept
mmap/mprotect. **Effort M.**

**G3. Static rewriting of uninstrumented binaries** (`#17`,
E9Patch/E9Tool/E9AFL, `GJDuck/e9afl`) — instruction-punning trampoline injection
into stripped x86-64 ELFs at near-native speed, so vendored or shipped binaries
are fuzzable without a rebuild. An offline e9tool step reusing the shim runtime;
the grep-class targets are the motivating case. **Effort M.**

**G4. Generator fault-injection** (`#28`, Fuzztruction USENIX Sec '23) —
fault-inject compile-time-instrumented *generator* programs so outputs are
almost-valid, bypassing parsing/CRC/encryption checks wholesale. A different
route than the checksum-learning stack, not a replacement for it. Needs
per-target generator/consumer pairing. **Effort H.**

**G5. Full-VM snapshot reset** (`#29`, Nyx / AFL++ Nyx mode) — KVM full-state
snapshots thousands per second, running instrumented userland targets on a
vanilla kernel ≥5.11; `nyx_packer.py` is Python. **Only if slow-init or stateful
targets come to dominate. Effort H.**

---

## H — Solver

**H1. Concolic query piping** (`#14`, symcc/SymQEMU, bundled with AFL++) —
branch constraints collected during execution piped into the solver loop; goes
beyond redqueen encodings on nested comparisons. Feeds `smt_solver.py` /
`z3_lifecycle.py`; the concolic loop is already sketched at
`core/path_constraints.py:20`. **Effort M.**

**H2. JIT constraint evaluation** (`#25`, JIGSAW IEEE S&P '22) — branch
constraints JIT-compiled to native functions with Angora-style gradient descent
at ~600K–12M evals/sec; the evidence suggests demoting Z3 to a fallback. **The
cheap first step is a pure-Python numeric-gradient evaluator**, which answers
whether the direction is worth the JIT. **Effort M–H.**

---

## I — LLM-assisted

Local models only; all three sources ran without API dependence, and cost is not
the objection.

**I1. LLM-written generator programs** (`#23`, SeedMind / SeedSmith) — the LLM
writes *generator programs* refined by execution and coverage feedback
(<$0.5/harness), and the result works with any downstream fuzzer. Complements
the hand-written mutators for formats we have no mutator for. **Effort L–M,
cheapest of this group.**

**I2. Plateau-triggered generation** (`#22`, ChatAFL NDSS '24) — a local LLM
extracts message grammars, enriches the corpus with missing message types, and
generates targeted inputs when coverage saturates (+47% states vs AFLNet). An
orchestrator hook plus a local LLM server. **Effort M.**

**I3. Fuzzer-space evolution** (`#24`, ELFuzz USENIX Sec '25) — LLM-driven
evolution of generation-based fuzzers embedding grammar and semantic
constraints; ran fully locally on CodeLlama-13B and found 5 cvc5 0-days. An
alternative maintenance path for the mutator set rather than an addition to it.
**Effort M.**

---

## J — Harness work: the FFmpeg targets

This is a different axis from everything above — it improves the *targets*, not
the fuzzing loop, and the 2026-08-28 survey found it is where the cheapest
coverage is. FFmpeg ships six OSS-Fuzz harnesses (dec/dem/enc/bsf/sws/swr, 1,620
lines under `FFmpeg/tools/`); our `targets/ffmpeg_read.c` (749 lines) covers the
union of dem+dec and nothing else.

Status grepped against `a8ccf8c`, FFmpeg at `d411d9e`. Everything below is
**absent** unless noted.

| FFmpeg mechanism | Status here |
|---|---|
| Trailing parameter block | Absent. Attempted once as the "footer header" of `285d0fa`, since reverted — see J.1 for why that attempt was wrong. |
| `FUZZ_TAG` packet framing | Absent. One input = one `avformat_open_input`. No delimiter-aware operator in `core/mutations/generic.py` either. |
| Rotating pattern registers (`keyframes`, `flushpattern`) | Absent. No flush, no discard/keyframe flags, no reset schedule. |
| Allocation budget via `get_buffer2` | Absent. 0 hits for `max_pixels`/`max_samples`. |
| Deterministic iteration bound | Partial and wall-clock: `g_watchdog_budget_ms = 900` plus `total_packets > 500`. Neither bounds work *inside* one packet. |
| Seekable fuzzed I/O + declared filesize | Absent. `avio_alloc_context` gets `NULL` for both write and seek, so **all seek-dependent demuxer code is unreachable**. |
| Filename/extension synthesis for probing | Partial (`2239795c`): `FUZZ_FFMPEG_EXT` pins an extension per campaign; `#EXTM3U` sniff → `m3u8`. No extension table. |
| Decoder knobs from input | Absent. 0 hits for `err_recognition`, `lowres`, `idct_algo`, `skip_frame`, `flags2`, `workaround_bugs`, `strict_std`. |
| `extradata` injection | Absent. Our three `extradata` hits are `fuzz_touch` reads of demuxer output, not injection. |
| Parser stage (`av_parser_parse2`) | Absent. |
| Drain at end (`send_packet(ctx, NULL)`) | Absent. Delayed frames and the flush path are never exercised. |
| Contract assertion (`av_assert0(ret != AVERROR_BUG)`) | Absent here **and in every other target**. We have no oracle beyond crash/timeout/sanitizer. |
| bsf / sws / swr / enc coverage | Absent. Note `libswresample.a` is *already linked* into every ffmpeg target and never called — `fuzz_swr` costs no build change. |

### Commit sequence

Each step is independently testable and independently revertable. Do not
collapse them.

1. **`targets/fuzz_params.h`** — a saturating tail-block reader, plus
   `tests/test_fuzz_params.py` compiling it with gcc and asserting the three
   invariants of J.1 directly: short input → block skipped; truncated block →
   zeros, not an overrun; every random 1024-byte block → in-range values. This
   is the file `285d0fa` was missing, and its absence is why that commit did not
   compile.
2. **Work budgets** — `get_buffer2` override, `max_pixels`/`max_samples`,
   interrupt callback, accumulators. Watchdog demoted to a backstop, with the
   fired-bound recorded. Measurable on its own: run the existing ffmpeg corpus
   before and after and compare the timeout count.
3. **Tag framing + rotating registers** — packet loop rewrite,
   `dictionaries/ffmpeg.dict`. Coverage delta is the acceptance criterion, and
   with SGFuzz state transitions in the tree the state-transition count is the
   more sensitive of the two signals.
4. **Decoder knob surface** — the J.4 field list, wired to the block from step 1.
5. **Seekable I/O + filename synthesis** — `io_seek`, lying filesize, extension table.
6. **`fuzz_swr`** as a second entry point in the same `.so` via
   `--inprocess-func`; `fuzz_bsf` after it. Do **not** copy FFmpeg's
   one-binary-per-codec model.
7. **Contract assertions** across all targets, as its own commit — a new oracle,
   not an ffmpeg change.

**Steps 1–4 carry the value; 5–7 are optional for a first pass.**

**Why the parameter block goes at the tail, not the head:** the same reasoning
as the sqlite target's absent mode byte. A prefix displaces the format magic by
one byte, every sniffer stops matching, and the whole corpus is silently mutated
as flat bytes with no visible symptom. Read a fixed window off the **end**
instead, and skip it entirely when the input is shorter than the window.

The remaining per-step design detail lives in the 2026-08-28 survey, deleted by
this merge. Recover it with
`git log --diff-filter=D --name-only -- 'docs/handover/handover_port_candidate*'`
and `git show <commit>^:<path>`.

---

## K — Harness work: the Krakken-2048 challenge

Surveyed 2026-12-24 from `effjy/krakken-cryptanalysis-challenge`
(`5d2e42a`), an open cryptanalysis challenge on a self-published 2048-bit
SPN-ARX permutation and sponge hash. Same axis as J: this improves the
*targets*, not the loop.

What makes it worth anything is not the cryptanalysis — it is that the
repository implements the same construction four times: scalar `krakken.c`,
AVX2 `krakken_multi.c`, AVX2+AES-NI `krakken_faster_lattitude_3.c`, and
`tools/khash/khash.c`'s streaming framing. That is an N-version differential
for free. (`tools/khash/krakken.c` and `krakken_multi.c` are byte-identical
copies of the top-level ones — only the framing there is new.)

**K1. krakken_diff (landed 2026-12-24, extended the same day).**
`targets/krakken_diff.c` + `tools/vendor_krakken.sh`. One target, every
implementation the repo ships: scalar reference, AVX2, AVX2+AES-NI (K2,
below), khash's streaming framing, and an independent chunked absorber in the
harness — six comparisons across three families. See `docs/DEEP_DIVE.md`
§ Vendored Krakken-2048 differential target. **Unmeasured for yield**, and
the honest prior is low: upstream's own `make avx2-test` already compares 16k
reduced-round cases and 1k hashes and passes, the memory-safety surface is
near zero (fixed-size stack buffers, no attacker-controlled length arithmetic
past `rem`), and the target is slow — 1.31 MB/s scalar, 0.31 ms/exec, 46
edges at 5% saturation. What this adds over upstream's test is ASAN, cmplog
and a directed search instead of random draws.

**K2. `krakken_faster_lattitude_3.c` as a third implementation (landed
2026-12-24, part of K1).** 871 lines, wired into neither upstream's Makefile
nor its AVX2 comparison test, which made it the least-exercised of the three
permutation implementations. It exports the same four symbols as
`krakken_multi.c`, so the build renames them with `objcopy --redefine-sym`;
that rename list is the fragile part and the test pins it. Its AES-NI path
(a separate unrolled eight-round code path) is what runs on any host with
AES-NI, and it agreed with the scalar reference on rounds 1-8 and lengths
0-321 at first contact.

**K3. KAT-oracle target.** The seven published hash vectors
(`docs/TEST_VECTORS.md`) as a crash-on-mismatch invariant, and the
0/1/159/160/161-byte cases as a seed corpus — those are exactly the rate
boundaries. Cheap, but it tests the vendored tree against itself, so it
only catches a build or toolchain fault, not a design one. **Effort S.**

**K4. khash streaming oracle (landed 2026-12-24, part of K1).**
`tools/khash/khash.c` is an independent implementation of the sponge framing
over a 64 KiB read buffer with its own `pending`/`used` carry. `hash_file()`
is `static`, so the harness `#include`s the translation unit and drives it
through `fmemopen` rather than linking an object. Its copies of `krakken.c`
and `krakken_multi.c` turned out to be **byte-identical** to the top-level
ones, so the framing was the only thing there to take. Open: the carry path
needs a message past 64 KiB (~410 permutations), so family S covers khash's
absorb, padding and squeeze but not its carry.

**K5. Primitive claims independently verified (2026-12-24).** The compendium's
cheaply checkable claims were recomputed from the tables in `krakken.h` /
`krakken.c` with purpose-written Walsh / Moebius / GF(2^8) / bit-matrix code
— not by running the repo's own scripts, which would test the tree against
itself. All hold exactly:

| claim | recomputed |
|---|---|
| S-box nonlinearity 112, max abs Walsh 32, degree 7, differential uniformity 4, boomerang 6 | all five exact |
| MDS 12,869 square minors, none singular; branch 9; order 408; `M^8 = 0x1c*I` | 12,869 / 0; 9; 408; `0x1C*I` |
| Butterfly order 192, fixed dimension 10, word branch 2 | 192; 10; 2 |
| Theta order 2 | 2 |

Controls (Hard Rule 46): the AES S-box reproduced the textbook 112/32/7/4/6,
identity failed every bound, and a non-MDS circulant showed 3,032 singular
minors. Two traps worth recording for anyone repeating this: the MDS layer
reduces with **`0x1D`**, not AES's `0x1B` (`gf28_double_word`), and a branch
sweep that only tries the word value `1` misses the minimum, which the
all-ones word attains.

**The result the compendium does not state:** the S-box is not the AES table
(1 of 256 entries coincide) and is not `A(x^-1)` for any affine `A` (that
composition has degree 7, not 1) — but its DDT and Walsh spectra multisets
are **identical to AES's**, and those are affine-equivalence invariants. So
its entire claimed profile is the AES inverse function's profile; nothing in
it beats AES. General `A o inv o B` equivalence was not tested (needs
Biryukov's algorithm).

Not checked, and they carry the security weight: the eight-round degree
bounds, first-Chi `2^-322`, linear `V8 < 2^-293`, the invariant-subspace
exclusions, the `2^22` digest-prefix injectivity, "188/188 NIST STS rows".
The document itself scopes these as local, selected or finite-domain rather
than global eight-round bounds.

Checked and **not** taken:

- `experiments/collision/collision_experiment.c` — truncated-prefix
  birthday search against `sqrt(pi/2)*2^(b/2)`. Standard; `core/chi_squared.py`
  already covers what we need statistically.
- `research/reproduce3/verify*.py` — regex-scrapes tables out of the C
  source to rebuild a model of it. `tools/tla_extract.py` does this
  properly, from a declared machine rather than from `re.search`.
- The `research/reproduce2..5` trees (136 Python scripts, 21 MB). **57 of
  them build their program by string-splitting a neighbouring script's
  source and `exec()`ing the fragments** — `witness12.py` entire:
  `exec(open('experiments/rows12.py').read().split('\nfor y in [')[0])`, then
  the same for `shift11.py`. A whitespace edit next door silently changes
  what the experiment computes, so the log is not reproducible whatever its
  results are.
- The twenty research ledgers / 198 "entries". No fuzzing technique in
  them. Self-published, single author, no external peer review, and the
  challenge's own status section says so.
- A dictionary. The format has no tokens; the only constants are the
  `0x06`/`0x80`/`0x86` padding bytes, which cmplog reaches anyway.

---

## Rejected — do not re-propose without reading why

Merged from four "not worth porting" lists. Each was considered and declined;
that is a different state from "absent".

**Persistence Mechanics: the dissipation density, the exponential filter, the
contention model, the six pillars.** Evaluated 2026-08-29; only the cumulative
ledger survived, as D5. `D = xi * K * f` is `perf_score` relettered —
`core/schedules.py` is already multiplicative and `cost = exec_us * input_size`
already exists in two places; adding a flux term is a category error, since a
fuzzer chooses its transition rate rather than observing it. The exponential
survival filter is the shipped `--boltzmann` arm. Appendix A's `rho / (1 - rho)`
contention model, applied to the bounded linear probe in `adapters/afl_shim.c`,
is strictly weaker than the drop rates already measured there against
`ffmpeg_read` at load 0.77, and linear probing wants Knuth's closed form rather
than a memoryless queue. The six pillars map onto subsystems without producing a
decision. Nothing ports from the accompanying demo scripts, which are matplotlib
illustration and do not faithfully implement the paper's own equation 8.

**Funnel hashing for the shim edge map** (arXiv 2501.02305 §3, rejected
2026-11-05). `tools/sim_funnel_probe.py`, 8192 entries, 5 trials: funnel drops
nothing at any load, linear drops 1.7e-4 at 0.70 and 9.6e-3 at 0.90. The price
is the hit path: 2.8-6.4 cache lines per hit vs 1.1-1.5, misses 5.8-32 vs
1.3-5.2 (δ=1/16 is worse). Every edge hit pays that; drops are already handled
by `recommended_map_size` resizing at load 0.7. Elastic hashing (§2), same
tool: fewer hit probes than funnel (3.4-8.0 at loads 0.6-0.9) but each is a
fresh line, so 3.4-7.9 lines per hit (3.8 at 0.77 with the best c=1); being
non-greedy, a miss scans every probe in use: 30-72 lines. Hybrid (elastic
batching over line-aligned 8-entry buckets; an empty slot rules an array out):
0 drops to load 0.90, 1.56-2.83 lines per hit, misses 5.0-16.5. Best of the
three, still above linear's 1.10-1.37 on the hit path; the drop win only lands
past the 0.7 resize trigger. Weighted by Zipf hit frequency (`--mode hot`,
w = r^-s, hot edges discovered first), loads 0.6-0.9: s=1 hybrid 1.08-1.30 vs
linear 1.02-1.05; s>=1.5 both <= 1.02. Measured on ffmpeg_read 9.0.2
(noasan, ctx off, 32k-exec corpus replayed by `tools/edge_hit_spectrum.py`):
16,417 edges, discovery-order slope 1.76, Spearman -0.64, `fit_zipf`
NOT_POWER_LAW. The Zipf model misleads: the first 1% of edges carry 1% of
touches, the 20 hottest sit at ranks 174-11,215. With the measured weights
(`--mode real`, loads 0.6-0.9) hybrid costs 1.30-1.45 lines per hit vs linear
1.04-1.09. Ctx on (frame pointers verified: 10,775/10,779 functions set up
rbp): 27,602 edges, same 2.04e9 touches, slope 1.64, Spearman -0.60, hottest
20 at ranks 119-17,811; hybrid 1.21-1.63 vs linear 1.03-1.10. Ctx on + ng3
(`ffmpeg_read_9.0.2_ng3`, same corpus): 37,528 edges, slope 1.68, Spearman
-0.63, hottest 20 at ranks 5-22,847; hybrid 1.14-1.60 vs linear 1.02-1.07.
Rejected. Also moot there: the auto-sized map (524,288) runs at load 0.03-0.07.

**Map resize load trigger 0.7 -> 0.9** (rejected 2026-11-05).
`tools/sim_funnel_probe.py --mode growth` replays `recommended_map_size` from
8192 entries. Linear, 20 trials: drop events 2-3x higher at 0.9 (7k edges
0.75 -> 2.1, 20k 1.15 -> 3.45, 60k 2.9 -> 5.8); drops still force the resize,
so memory is saved only below ~6k edges. Hybrid at 0.9 stays at 8192 for
6-7k edges but pays 2.0-2.5 lines per hit vs 1.1-1.2. Above ~20k edges the
2x headroom keeps load under both triggers: no difference.

**Algorithmica (Algorithms for Modern Hardware) shim and layout ports.**
Rejected 2026-11-02, re-checked 2026-11-05: Eytzinger/S-tree/SIMD binary
search, binary GCD, factorization, prefetch, branchless shim, huge pages, SoA
scan, AVX2 probe as default, cache-line bucket homes. Reasons and measurements:
`docs/handover/handover_algorithmica_port_2026-11-02.md` §5, §7.2. Lemire range
reduction in `rand_pool` is open there (§7.1) as a bias fix, not a speedup.

**D4: adaptive corpus-sync cadence in `parallel.py`** (TigerBeetle, rejected
2026-09-20). The one genuine *algorithmic* port that source offered: replace
`_sync_corpus_in`'s fixed `sync_interval: int = 30` with a PCC-style measured
cadence — track per sibling the fraction of imported seeds that produced new
coverage, periodically experiment with a different interval or subset, keep
what improves edges-per-import-second. Sound, and moot: the `-j N` mode it
would have tuned is retired, so there is no sync to pace. Its *observation*
outlives it and is the reason this entry stays rather than vanishing — a fixed
interval is a modelled cadence standing in for a measured one, and ten bandits
sit in `core/schedulers/` solving exactly that shape of problem while pointed
only at operator selection. Re-propose only against a cadence that still
exists (the maintenance tick, the stats interval), not against corpus sync.

**Do not disable cmplog.** One source disables cmplog/redqueen, reasoning that
input-to-state machinery is built for byte-level mutation and only adds overhead
once a grammar mutator produces valid tokens. True for text-source targets;
false for png/lz4/zlib, where input-to-state is what gets past magic bytes and
checksums. If anything it argues for a **per-target** default — justify that
through `bench_paired.py`, not through the post.

**MetaMut as a code generator.** 884 LLM-generated mutators presuppose a typed
AST library per language, a pipeline per language, and (the source's own figure)
~7% needing manual fixes. Our operators are format-agnostic. What transfers is
the 15-verb catalog — `swap remove add duplicate negate modify inline wrap
unwrap reorder lift sink split merge toggle` — cross-producted against
structures our formats actually have (chunks, length fields, offsets, tables,
checksums), as a gap-finding exercise against the existing 155. An afternoon
with a spreadsheet, not a pipeline.

**`multifuzz` orchestration.** Exists to unify AFL++/honggfuzz/libFuzzer config;
we are our own fuzzer. The salvageable direction is the opposite one — syncing
with an AFL++ instance over a shared corpus dir (`-F`) for diversity.

**Row polymorphism.** An HM type-inference tutorial. The only thread: `ts-bank`
(A3) would match donors by `TSSymbol` equality, the crudest possible
compatibility relation, where row unification's four-case analysis is what a
real structural check looks like. Relevant only if A3 ever grows a typed donor
filter.

**PowerFuzz's TCFG / ordered edge trace.** The TCFG exists to *infer* a CFG when
the binary is inaccessible. `core/cfg.py` builds real CFGs from a real decoder.
An inferred structure with 97.66% node precision and **77.61% recall** is
strictly worse than what we already compute, and the ordered-edge-trace
instrumentation it needs (a ring buffer of edge IDs in `afl_shim.c`, on the hot
path) is real cost for a structure available statically.

**`tsgen` corpus generation.** The source's own central result is that mutation
beat generation, including at cold start where every arm began from an empty
corpus — a direct argument against a generator as a priority. Its remaining job
would be feeding A3's bank constructs to splice, which only matters if A3
happens first.

**Exhaustive enumeration over `RandPool`'s continuous methods.** Not possible;
scoped out explicitly rather than fudged.

**`std.testing.random_seed` verbatim, and ARR itself.** Language-specific and
consensus-specific respectively. The pytest plugin (F6) was the real port;
D4 was the other one and is now in Rejected, its subject having been retired.

**`av_force_cpu_flags(0)`.** In FFmpeg's own builds this reaches the scalar
reference implementations, which is real coverage. In ours `tools/lib/ffmpeg_config.sh`
already passes `--disable-asm`, so most of the SIMD is not compiled in and
the knob is close to a no-op. Revisit only if the vendored build ever enables asm.

**One binary per codec.** Use `--inprocess-func` (J step 6) instead.

**`error()` → `exit(1)` on allocation failure.** FFmpeg exits the process when a
harness allocation fails; under our in-process runner that takes the campaign
down rather than the test case — the same reasoning already documented for the
watchdog in `ffmpeg_read.c`. Return early instead.

**CoreSight/ETM** — requires ARM64 SoCs plus a u-dma-buf module; inapplicable to
an x86-64 host. **PEBS sampling** — dominated by C3 for coverage purposes.
**Snappy adaptive snapshots, GPTrace (ICSE '26)** — immature or heavyweight,
watch-list only. **DARWIN, MobFuzz, ParmeSan, DAFL/DeepGo/Lyso/Prospector,
HyLLfuzz** — overlap the existing GA/MOpt/hierarchical-bandit/directed-distance
stack; DeepGo's RL path-transition model is worth revisiting only if directed
mode plateaus.

**Nyquist plots, Bode plots, phase margin as artifacts.** Evaluated 2026-09-12
(`docs/handover/handover_control_theory_loops_2026-09-12.md`). A frequency
response needs sinusoidal setpoint injection over hours of campaign, and the
plant is non-stationary by construction, so the measurement expires before it
is useful. The *criterion* still earns its place as an argument — it is what
says the saturation gate's positive-feedback path has no bounded steady state
regardless of where its threshold sits, which is why `SATURATION_MAX_GATED_EXECS`
is an on-time cap and not a dead band. The *plot* does not. Use the relay
experiment instead: stall recovery is already a bang-bang relay and
`Fuzzer._stall_relay_stats()` now reports its period and amplitude, which is
what Åström–Hägglund relay auto-tuning measures.

**Ziegler–Nichols tuning.** Same evaluation. Explicitly poor on time-delay
processes, and the sensing chain's dead time here is both large and badly
conditioned: stepping the discovery rate down through the real
`StructureFunctionDetector` takes a median 12–116 ticks to leave `"active"`
at roughly 10 s of work per tick. Tune from the relay data.

**Updated 2026-09-13:** this used to read "a median 2–34 ticks … with p10=1
and p90≈36 across every step size tried". That was measured against the
pre-`0e11fd2` estimator, which computed the variogram rather than the Allan
variance; re-measured on the current one, the p10=1 tail is gone (p10 ≥ 11
in every row) and the distribution is tight for high-rate steps. **The
"badly conditioned" half of this rejection no longer holds** — the dead time
is still large but no longer ill-conditioned, so re-argue Ziegler–Nichols on
size alone or drop the item. Full before/after tables and the low-rate
sensitivity cost are in
`docs/handover/handover_control_theory_loops_2026-09-12.md` §2.1.

**Full nonlinear ADRC — NESO plus nonlinear state error feedback.** Same
evaluation. The linear ESO shipped as `core/eso.py`; the nonlinear half did
not. Nonlinear error feedback buys disturbance rejection without overshoot on
a plant whose dynamics can at least be bounded, and here they cannot. It adds
two tuning parameters with no data to set them from — and note the linear
version's own `b0` is already an assumption, not a measurement.

**A derivative term anywhere in this codebase.** Same evaluation. Every
process variable a controller here would see is a count per window, i.e.
Poisson, and derivative action amplifies precisely the high-frequency
component that dominates such a signal. `core/pi_controller.py` is PI and
rejects a `kd` argument outright rather than defaulting it to zero.

**A controller on top of the operator schedulers.** Same evaluation. They are
already closed-loop learners with their own loop gains (`op_cucb.py`
`gamma=0.9995`, `op_ducb.py` `gamma=0.9999`, `op_epsilon_greedy.py` `decay=0.9995`,
EXP3's `gamma`, MOpt's inertia weight); a PI over a bandit is a cascade with
two integrators, which is a stability problem rather than a feature. The one
useful control observation about them is the transport delay already recorded
in `op_ducb.py:37` — at `mutations_per_input = 8` a batch of eight selections
shares one binary reward, so `gamma`'s effective horizon is ~8x shorter than
it looks. That needs no new machinery.

---

## How much to trust the sources

Source quality varies sharply and should govern how much weight each prior gets.

- **fitzgen's structure-aware experiment** is the only source with proper
  statistics — 20 trials, Mann-Whitney U, ratio ± CI, p-values. Treat its
  conclusions as real. Its headline (mutation > generation, 36–49% at 5 min,
  1–2% at 24 h) is the basis for rejecting `tsgen`.
- **nowarp's compiler-testing post** is candid that it has no per-mutator
  ablation and reports no edges-per-hour. Its 100-ICE result is real but
  attributes credit to nothing. Weak priors.
- **PowerFuzz** reports single numbers per cell, no trials, no variance, no
  p-values; its "+22.7%" is unfalsifiable from the paper. Coverage is plotted
  against *number of inputs* while 10 power traces are captured and averaged per
  input, so a 10× throughput tax is invisible in every plot. And the reported
  coverage comes from ground-truth instrumentation, not from the 77.61%-recall
  signal the fuzzer actually saw. **Take nothing on its numbers.**
- **Binvariants** is peer-reviewed (FSE'26) with a real trophy case (hdf5,
  Bento4, StormLib, catdoc, gpmf-parser, camlpdf, audiofile, nconvert) — but
  only the repo README was read, not the paper.
- **Crash-count ground truth (Igor):** coverage-profile dedup inflates bug
  counts by 2–3 orders of magnitude and stack hashes by 1–2, which is the
  argument for E4.
- **Hidden-edge undercount:** AFL++ 4.35a's pcguard rewrite found ~5–8% of edges
  missed by vanilla LLVM sancov ("hidden" decisions). Our shim sits on the same
  callbacks — worth a probe against the vendored ffmpeg build.
- **AFL++ 4.20c changed the forkserver protocol** (new targets incompatible with
  old afl-fuzz). Matters only if we interop with stock AFL++ binaries.
- **Directed fuzzing is the field's active frontier** — ≥4 papers at USENIX Sec
  '25 alone (IDFuzz, Lyso, WDFuzz, ELFuzz).

---

## Open questions gating work here

- Does deterministic replay under a fixed seed hold today? Gates F5, and lowers
  variance for every `bench_paired.py` cell.
- Does C1's cmplog-operand invariant proxy produce a usable violation rate, or
  saturate immediately?
- Does B1's canonicalization have a meaningful binary-format analogue?
- Under F8, do repair-modified bytes count against the operator that was credited?
- Is there a text-format target actually in scope? A3 and B1 are both worthless
  without one.
- Should colorization be opt-out rather than opt-in? It is the precondition that
  makes the transformation solver's operand→offset mapping unambiguous, and the
  per-site PC keys make the candidate filter sharper than AFL++'s callback-level
  one. Measure the exec cost against the `--colorize` budget on a real target
  first. This is the single most actionable item the 2026-08-28 survey produced.
  **Measured 2026-11-07 (ledger #113-#115): VOID** — fuzzgoat noasan has no
  trace-cmp, cmplog empty, so only the cost was measured. Rerun on a cmplog target.
- Entropic and our Chao2 rewrite (`good_turing_estimate`) come from the same
  STADS framework and should be reasoned about together rather than as two
  unrelated estimators. Nobody has.
- **Still owed, and the excuse is gone:** the adaptive-havoc edges-per-hour
  comparison against `--no-adaptive-havoc`. `tools/lib/bench_paired.py` exists. It
  should be the first thing pointed at any of this, before A3 adds an operator
  category that makes scheduler attribution harder.

---

## Verification recipe

`git am` the series onto a fresh clone at the base commit, build, run the full
suite, and compare against a **base run in the same container** — not against
the 7-failure figure from the author's machine. Without clang the base is 13
failures / 5665 passing; with clang, 33 / 5728. The distance, ICFG, scov and
tracecmp families skip rather than fail when clang is missing, which is the
whole difference.

Reproducing the ffmpeg target from scratch: `apt-get update` first (without it
`apt-get install clang` 404s on libc6-i386/libxml2-dev), then
`tools/vendor_ffmpeg.sh --nosan --minimal`, then
`tools/build_targets.sh --ffmpeg-opts=noasan` (`build_ffmpeg_ready.sh` removed in `dd16aa87`). `--minimal` restricts the
build to mov/matroska/wav/aiff/flac/mp3/ogg demuxers and seven decoders — enough
for J steps 1–5, **not enough for a coverage comparison that means anything**.

Watch disk during the suite: run it in chunks with a private `TMPDIR` and clean
between chunks (~5 MB of scratch that way).

`tools/profile_hotpath.py` cannot drive the ffmpeg target — ~~it has
`os.chdir("/home/dclavijo/my_code/fuzzer")` hardcoded~~ (fixed `12433c92`) and does not emit
`--inprocess-direct`/`--inprocess-func`. Any before/after measurement for J
steps 2 and 3 needs this fixed or needs another instrument.
