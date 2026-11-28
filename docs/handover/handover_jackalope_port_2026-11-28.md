# Handover: what can be ported from Jackalope (2026-11-28)

Analysis only. No code was changed and nothing was measured.

- Fuzzer: `daedalus/fuzzer`, master `148467b6`
- Source analysed: https://github.com/googleprojectzero/Jackalope (shallow clone, C++, about 6.7k lines in the top-level sources; TinyInst is a submodule and was not read)

## 1. What Jackalope is

A coverage-guided black-box binary fuzzer designed to be used as a library. It ships with TinyInst instrumentation (Windows, macOS, Linux, Android), a sanitizer-coverage client for Linux, generic byte mutators, a Domato-style grammar mutator, file or shared-memory sample delivery, and a client/server mode for multi-machine fuzzing.

Components read for this analysis: `fuzzer.cpp`, `mutator.h`, `mutator.cpp`, `minimizer.cpp`, `README.md`, `README_ranges.md`, `mutators/grammar/README.md`.

## 2. Jackalope features and where the fuzzer stands

| Jackalope feature | Fuzzer status | Verdict |
|---|---|---|
| Re-run new-coverage samples N times (`-coverage_retry`), keep only the intersection ("stable") edges, report the rest as "variable" | `--calibrate-stability` and `_unstable_edges` mask unstable edges from a seed-calibration pass; no per-admission retry gate | **Port (P1)** |
| Minimizer accepts a trim only if stable coverage is preserved (halving-step trimmer with back-off) | `--trim-new-coverage`, `--trim-sparse`, `tmin`; unclear whether the acceptance check uses a stable set | **Check, then port (P2)** |
| Crash reproduction: retry N times (`-crash_retry`), rerun without instrumentation, label `flaky_` on failure | `crash_shrink` only reproduces first; no retry count, no uninstrumented rerun, no `flaky_` label | **Port (P3)** |
| Grammar `id=N` attribute: two symbols in one rule expand to identical output | `core/grammar.py` has no back-references | **Port (P4)** |
| Node selection probability falls with tree depth (`-grammar_mutation_falloff`, default 1.1) | `Grammar.mutate_tree` exists; depth weighting not confirmed | **Check, then port (P5)** |
| Repeat-node splice: mix children between same-symbol `repeat_` nodes of two samples | `_tree_splice` covers single nodes only | **Port (P6)** |
| Only keep grammar samples whose return value is zero (`IsReturnValueInteresting`) | No equivalent flag found | **Port (P7), small** |
| Lighthouse-format coverage export (`-dump_coverage`) | `dump_coverage_report` writes a text report only | **Port (P8), small** |
| Read-range tracking: harness reports which byte ranges were read, mutation restricted to them (`-track_ranges`) | Not implemented; backlog has taint items B3, B5, B6 that cover the same intent | **Already planned** |
| Hierarchical mutators (NRound, Sequence, Select, PSelect, Repeat, deterministic plus nondeterministic) | `HierarchicalBanditScheduler` and the operator schedulers supersede this | Skip |
| Per-seed priority queue: priority 0 on new coverage, minus 1 otherwise; seeds discarded | Seed picker (Elo, Thompson, energy) is richer | Skip |
| TinyInst and sancov instrumentation | Own shim (`afl_shim.c`), ptrace coverage | Skip |
| Client/server sync across machines | `--jobs` and `--shared-virgin` cover one machine; no network sync | Skip for now |
| Cmp coverage (`-cmp_coverage`) | `cmplog`, `cmp_solve`, `gradient_cmp` | Already covered |
| Dictionary (`-dict`) | `--dict`, `--dict-thompson` | Already covered |
| Persistent and shared-memory delivery | `--inprocess-direct`, shim | Already covered |

## 3. Port candidates in detail

### P1. Stable-only corpus admission (`--cov-retry N`)

Jackalope's `RunSample` flow, in order:

1. Run the sample once and take its edge set.
2. If it hit nothing new, stop.
3. Otherwise run it N more times (default retries set by `DEFAULT_COVERAGE_REPRODUCE_RETRIES`), optionally restarting the target first (`-clean_target_on_coverage`).
4. `stable` is the intersection across runs and `total` is the union; `variable = total - stable`.
5. Only `stable` coverage decides whether the sample enters the corpus. `variable` coverage is reported to the server without a sample so it is not re-chased.

Effect: a sample that only found nondeterministic edges never enters the corpus.

Fuzzer today: instability is handled globally by `_calibrate_seed_stability` and the `_unstable_edges` mask. A flaky edge not yet in that mask can still admit a sample at runtime.

Proposed change: add `--cov-retry N` (default 0, off, so existing behaviour and A/B baselines are unchanged). When on, run the intersection gate in the new-coverage admission path and add newly found variable edges to `_unstable_edges`. Add stats counters for admissions rejected as unstable and for edges added to the mask.

Cost: N extra executions per new-coverage find only, so it is cheap in steady state.

### P2. Stable-coverage-preserving minimization

`MinimizeSample` runs the minimizer step by step and accepts a trimmed sample only if it still reaches the stable coverage set from P1. `SimpleTrimmer` removes `trim_step` bytes from the end, halves the step on failure, and stops at zero.

Proposed change: first confirm what `--trim-new-coverage` compares against. If it uses a single run, make it use the P1 stable set when `--cov-retry` is on.

### P3. Crash reproduction with retries and a flaky label (`--crash-retry N`)

Jackalope reproduces each crash up to N times (default 10). It then reruns the sample without instrumentation. A crash that fails either check is saved as `flaky_<desc>`.

Fuzzer today: `crash_shrink` reproduces first and then gives up on a flaky crash. There is no retry count, no uninstrumented rerun, and no label.

Proposed change: add `--crash-retry N` and a `flaky_` prefix in the crash directory. Suppress, or tag, the `--push-on-crash` notification for flaky crashes so they do not page the user.

Open question: the uninstrumented rerun needs a non-instrumented build of the target. Make it optional and skip it when none is available.

### P4. Grammar back-references (`id=N`)

Jackalope example: `<html_tag> = <lt><tagname id=1><gt><content><lt>/<tagname id=1><gt>` generates matching open and close tags. Later mutations may break the match; that is accepted.

Proposed change: extend the `core/grammar.py` rule parser with an `id` attribute on a symbol reference, store the first expansion per id during `_expand_tokens`, and reuse it for later references in the same rule instance. The same mechanism would let a grammar repeat a delimiter or a length token.

Needs an A/B on a grammar target before it is called useful.

### P5. Depth-falloff node selection

Pick a node for mutation with probability proportional to `falloff^(-depth)` (default 1.1). With a uniform choice, leaves dominate because trees have far more nodes at depth, so structural changes are rare.

Proposed change: first read `mutate_tree` to see how it picks the node. If uniform, add a weight and a `--grammar-falloff` flag. Likely a one-line change plus a test.

### P6. Repeat-node splice

Take a `repeat_` node in the current sample and a similar node from another sample, then mix children between them. Extends `_tree_splice` to list-valued nodes, which our grammar expresses as `rule*`, `rule+` and `rule{N,M}`.

### P7. Return-value interestingness (`--interesting-rc`)

In grammar mode Jackalope keeps a sample only when the target's return value is zero, so inputs rejected by the parser are not kept as corpus entries. Add an optional filter on the exit or return code for parser targets. Small and cheap.

### P8. Lighthouse coverage export

Jackalope's `-dump_coverage` writes `module+offset` lines that Lighthouse (IDA or Binary Ninja) can load. Add an exporter alongside `dump_coverage_report`. Useful for reviewing what a campaign reached. Needs edge-to-offset resolution, which `core/dwarf.py` and `core/elf.py` may already support.

## 4. Not recommended

- TinyInst and sancov clients: the fuzzer has its own instrumentation.
- Jackalope's hierarchical mutator composition: superseded by the bandit schedulers.
- Jackalope's priority queue: weaker than the seed picker.
- Network client/server sync: not needed until multi-machine runs are on the roadmap. Revisit then.

## 5. Suggested order of work

1. **Patch A (stability and flaky handling):** P1, P2, P3. These share the stable-set helper and tests.
2. **Patch B (grammar):** P4, P5, P6, using the shipped grammars such as `dictionaries/jpeg.gram` for tests.
3. **Patch C (small items):** P7, P8.

Per `AGENTS.md`: tests first (TDD), `rand_pool` for randomness, no `json`, CHANGELOG and DEEP_DIVE entries, ruff and lizard on touched files only, flags default off.

## 6. Measurement plan

- Every feature is behind a default-off flag. Add arms to `tools/lib/bench_paired.py`, for example `cov-retry` and `grammar-falloff`.
- Always run with an A/A control arm. Earlier noise-floor runs on ffmpeg 9.1 (30000 execs) showed a per-seed standard deviation of about 1000 edges, so a +800 edge effect needs at least 20 seeds per arm.
- P1 and P3 are correctness features rather than edge-count features. Judge them by corpus quality: fraction of corpus entries whose coverage reproduces, flaky crashes filtered, and exec cost per find. Edge count alone will not show them.
- P4 to P6 need a grammar-driven target. Record results in `docs/AB_LEDGER.md` as new append-only rows.

## 7. Open questions

1. What does `--trim-new-coverage` compare against: a single run or a stable set?
2. How does `mutate_tree` choose its node: uniform or depth-weighted?
3. Is a non-instrumented build of the target generally available for the P3 rerun?
4. Is there a way to map edge ids to module offsets for P8 without extra tooling?

## 8. Sources

- Jackalope `fuzzer.cpp`: `RunSample`, `MinimizeSample`, `SynchronizeAndGetJob`, `JobDone`, `AdjustSamplePriority`
- Jackalope `mutator.h` and `mutator.cpp`
- Jackalope `minimizer.cpp`: `SimpleTrimmer`
- Jackalope `README.md`, `README_ranges.md`, `mutators/grammar/README.md`
- Fuzzer: `core/grammar.py`, `services/fuzzer.py` (`_calibrate_seed_stability`, `_unstable_edges`), `services/crash_shrink.py`, `docs/port-backlog.md`
