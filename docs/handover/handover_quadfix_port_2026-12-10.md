# Handover - what to port from quadfix

**Date:** 2026-12-10
**Status:** analysis only; no fuzzer code changed. Verified against
`src/fuzzer_tool/` at `2412858` and `daedalus/quadfix` at `2f956e1`.
**Source:** `daedalus/quadfix` (`src/quadfix/`, `library.toml`, `tools/tree_pipeline/`).

## Trigger

"Analyze what can we port from quadfix into the fuzzer."

## Bottom line

quadfix is a Python static/dynamic analyzer for quadratic code, not a fuzzing
engine, so most of what it offers is either a **tool to run on the fuzzer's own
code** or a **verified linear algorithm** from its library. Several of those
algorithms came *from* the fuzzer in the first place (Myers Levenshtein, coarse
block diff, edge components, paint spans, overlap count, subtree shapes, tree
distance sums; quadfix README: "The last eight come from `daedalus/fuzzer`"),
so they are already here. What is worth bringing back:

1. one correctness fix (signed reversal distance is wrong in the fuzzer);
2. three real O(n²) list-membership loops in corpus minimization, found by
   running quadfix over `src/`;
3. quadfix's growth-slope measurement, as a complexity classifier for slow /
   perf-novel seeds;
4. optionally, quadfix as a CI lint over `src/` (with its false-positive rate
   fixed first).

## 1. Signed reversal distance is wrong (fixed 2026-12-10: `revdist_stack` ported, duplicate in `similarity.py` removed)

`core/inversion_distance.py` and `core/similarity.py` both define
`inversion_distance_signed` (duplicate code). Both claim Bader-Moret-Yan 2001,
but compute `ceil((breakpoints - cycles + 1) / 2)` over a relabelled
permutation that **discards the signs** (`p = [pos_in_b[x + offset] ...]` is a
list of non-negative positions) and mixes 0-based positions with a 1-based
breakpoint test.

Checked exhaustively against quadfix's exact Hannenhalli-Pevzner
`revdist_overlap` (`library.toml`, distance of `p` to the identity):

| n | signed perms | fuzzer wrong |
|---|---|---|
| 1 | 2 | 1 (`[1]` vs `[1]` gives 1, not 0) |
| 3 | 48 | 40 |
| 4 | 384 | 366 (`[1, 2, 3, -4]` gives 0, not 1) |
| 6 | 46080 | 46030 |

The tests in `tests/test_inversion_distance.py` pass only because their
fixtures happen to land on the right numbers.

Nothing in `src/` imports either function outside the two defining modules
(grep), so this is dead code today. Options:

- **Port** quadfix's `revdist_stack` (O(n): overlap components via one stack
  over gray-edge labels, then hurdles and fortress) into
  `core/inversion_distance.py`, delete the copy in `similarity.py`, and replace
  the tests with an exhaustive n <= 6 check against an independent O(n²)
  `revdist_overlap` reference (and the reference against itself first).
  quadfix also ships a decoy (`revdist_nohurdle_decoy`, lower bound only) that
  makes a good falsification test, and `formal/tla` has the model.
- Or **delete** the module, since nothing is wired to it.

`inversion_distance_bytes` also assigns signs by index parity, which is not a
signed permutation of the input in any meaningful sense, and requires both
inputs to be permutations of the same set, which byte strings with repeated
values are not. If the module is kept, that wrapper needs a real definition
before it is wired anywhere.

## 2. Quadratic corpus-minimization loops (fixed 2026-12-10: set beside the list, AB_LEDGER #205)

`PYTHONPATH=src python -m quadfix "<fuzzer>/src/**/*.py" --json`: 683 files,
11,301 functions. 852 functions get an `O(n^2)`-or-worse static bound,
but most of that is noise (647 hints are "slice copies its elements"). The
specific hidden-cost patterns are the useful part. Real hits on a hot path:

| site | pattern | n |
|---|---|---|
| `services/corpus_manager.py` `_drop_subtree` (`s in unique`, `unique.remove(s)`) | list membership + remove on `list[bytes]` per lineage key | corpus size × subtree size, each compare a `bytes` equality |
| `services/corpus_manager.py` `_recover_uncovered` (`seed in unique`) | list membership per corpus seed | corpus² |
| `services/corpus_manager.py` `_commit_minimize` (`seed not in unique`) | list membership per corpus seed (cuckoo filter on) | corpus² |

`bytes` are hashable and hash agrees with `==`, so a `set` (or `id`-keyed set,
as `protected` already is) built once beside `unique` is the standard quadfix
`filter_notin` / `subset_check` rewrite and preserves behaviour. Per Hard Rule
58, measure on a large corpus (interleaved min-of-N) before shipping;
`_drop_subtree` also needs the list order preserved (rebuild the list once
after collecting drops instead of `remove` per item).

Checked and **not** worth changing: `services/position_arena.py` `settle`
(`other not in served`, a handful of strategy names), `core/edge_set.py`
`__eq__` (`x in other` only for a non-builtin `AbstractSet`).

## 3. Growth-slope complexity classifier (done 2026-12-10 as offline `fuzzer-tool triage`, `core/growth_fit.py`)

quadfix measures cost on inputs of growing size and fits a log-log slope
(about 1 = linear, about 2 = quadratic), with a budget and wall-clock backstop
so a runaway call is "unknown", not an answer. The fuzzer already *finds*
algorithmic-complexity inputs (PerfFuzz-style `new_max_edges`, `--hw-perf`
instruction novelty) but never *classifies* them. Nothing in `src/` fits cost
against input size (`core/scaling_exponent.py` is about AFLGo distance
trajectories, not input size).

Proposed `core/growth_fit.py` plus a triage step for perf-novel / timeout
seeds: scale the seed along a few shapes (repeat the whole input, repeat the
hottest region, extend the longest run of one byte), execute at about 5 sizes,
fit `log(cost)` against `log(size)` with cost = hw instructions (`--hw-perf`),
else the edge hit-count total, else wall time min-of-N, and report the slope
with the shape that produced it. Output: "seed X: cost ~ n^2.0 when region
[a, b) is repeated", which is the actionable form of a slow input. Follow
quadfix's soundness rule: a run stopped by the timeout makes the slope
unknown, not large. Lands behind a flag, measured per Hard Rule 59.

## 4. quadfix as a lint over the fuzzer (done 2026-12-10, `tools/quadfix_lint.py`)

Running quadfix in CI or pre-commit over `src/` would have caught item 2 and
the recurring "quadratic, fixed" entries in `docs/TODO.md` (prng learner dedup,
path negation `_locate`, Weizz `_claim_span`, grammar `bytes +=`). It is not
ready as a gate yet:

- **False positive in quadfix:** two-argument `.pop(key, default)` is reported
  as `list.pop(i)` ("shifts every later element", hint "use
  collections.deque"). 35 of the 39 `.pop` hidden costs in the fuzzer are
  `dict.pop(k, None)`. A `pop` with two arguments is never `list.pop`; this
  should be fixed in quadfix's `analysis.py`.
- The slice-copy hint dominates output (647 of 865 hints).

Recommended shape once those are fixed: report-only, only the
list-membership / `pop(0)` / `insert(0, ...)` / `remove`-in-loop / string
`+=` patterns, on changed files, with `# quadfix false positive: REASON` for
accepted sites. quadfix stays an external dev tool: it needs tree-sitter, and
Hard Rule 51 does not allow it as a runtime dependency.

## Already covered (do not port)

| quadfix | fuzzer |
|---|---|
| `levenshtein`, `levenshtein_similarity` (Myers bit-parallel) | `core/similarity.levenshtein_distance`, `_levenshtein_tokens` |
| `levenshtein_coarse`, `hamming_distance` | `similarity._coarse_block_diff`, `hamming_distance` |
| `edge_components` (union-find) | `core/edge_components.py`, `core/dsu.py` |
| `distinct_substrings` (suffix automaton) | `core/suffix_automaton.py` |
| `z_array`, `prefix_function`, `integer_period` | `core/analyzers/analyzer_quasiperiodicity.py`, `core/cycle_detect.py`, `core/periodicity.py` |
| `discrete_log` (BSGS) | `core/numtheory.py`, `core/exp_mod.py` |
| `pareto_front` | `services/seed_picker._pareto_front` (exact dominance test) |
| `--sarif` export | `services/sarif_export.py` |
| TLA+ models of replacements | `formal/tla/`, `tools/c_to_tla.py` |

## Minor or skip

- **CEGIS sketches, specs, `--rewrite`:** specific to rewriting Python
  functions; no fuzzing use.
- **Z3 bounded-equivalence prover (`proof.py`):** symbolic execution of Python
  integer code. Could prove a fuzzer fast path equivalent to its reference
  (the Hard Rule 58 speedups), but only for pure integer-list functions, which
  few fuzzer hot paths are. Revisit if a numeric helper needs a proof.
- **Manacher / palindrome radii, LIS, inversion count:** no current consumer.
  A palindrome-structure analyzer or a sortedness feature for `regularity`
  operators could use them, but there is no demand yet.
- **Decoy discipline** (every slow/fast pair ships a deliberately wrong
  implementation that the tests must catch, and the oracle is run against
  itself first): already the fuzzer's practice in `mutant_kill` and Hard Rule
  46; item 1's tests should follow it.
- **`tools/tree_pipeline`:** analysis of quadfix's own library; no fit.

## Suggested next step

Item 1 and item 2 are small and independent: one branch each, with tests and
an A/B number for item 2. Item 3 needs a design pass on where triage runs
(`crash_isolate`-style service vs. an offline `fuzzer-tool triage` command).
Item 4 starts with the quadfix `.pop(k, default)` fix in `daedalus/quadfix`.
