# AGENTS.md — fuzzer-tool

Coverage-guided binary fuzzer: ASAN/MSAN/TSAN/UBSAN detection, dictionary mutations,
Markov chain generation, Monte Carlo optimization, format-aware grammar mutations, and
state persistence. CLI tool that fuzzes arbitrary binaries (see `fuzzer-tool --help`).

The fuzzer executes attacker-controlled input against instrumented targets and parses
the targets' own binaries — any bug in this tool's parsing/process code is a bug in the
fuzzer, not just the target.

## References (read on demand)

| File | Open when |
|------|-----------|
| `docs/refs/bug-classes.md` | Touching process/signal handling, timeouts, ptrace, concurrency, resource cleanup, hashing/identity, caching, ELF/low-level parsing, numeric edge cases, state persistence, dispatch tables, error swallowing, .so symbol visibility, widely-used return-value APIs, or test mocks. Also carries the regression-testing rules. |
| `docs/AB_LEDGER.md` | Before proposing, running or citing an A/B: every current result and its verdict. |
| `docs/AB_LEDGER_HISTORICAL.md` | Results #1-#262, frozen 2026-12-25; not evidence for a default until rerun. |
| `docs/refs/architecture.md` | Working inside coverage/SHM internals, the AFL shim, `--no-shm`/`--deep-coverage`, the Elo meta-scheduler, or state persistence (`state.json` / `edge_tracker.json` / `markov.json`). |

## Hard Rules

0. Always make surgical changes.
1. **Always follow existing conventions.** Before adding anything — a target, a script, a scheduler, a test fixture — find the closest existing example and match it: directory layout, file naming, function shape, flag names, error handling, comment style. Read the surrounding code first; do not invent a parallel way of doing something the repo already does. Concretely:
   - Vendored library sources go in `$FUZZ_VENDOR_ROOT/<lib>/` (default `~/fuzzing/vendoring/<lib>/`, legacy `vendor/<lib>/` via `--in-tree-vendor`), fetched by a `tools/vendor_<lib>.sh` script. Never commit them; never put them under the build root (`$FUZZ_BUILD_ROOT/<lib>/`, default `~/fuzzing/builds/`, legacy `targets/` via `--in-tree-targets`).
   - New fuzz targets are wired into `tools/build_targets.sh` rather than built by hand.
   - New schedulers register in `_OPERATOR_STRATEGY_NAMES` and follow the `select_op`/`record`/`bandit_stats` interface.
   - If a convention appears wrong, fix it in one place for everything rather than working around it locally, and say so.
2. Never bypass the pre-commit hooks (`--no-verify`). Fix the warnings, then recommit. A fresh clone has no hooks installed, so `git commit` silently runs none of them (ruff, gitlint, impactguard, quadfix lint): before the first commit in a clone, run `pip install pre-commit impactguard` then `pre-commit install`, and check that `.git/hooks/pre-commit` exists. ImpactGuard is a `language: system` hook: pre-commit does not install it, and the hook fails with `impactguard-check-staged not found` until pip has.
3. Always fix impactguard breaking changes.
4. Always use clang, never gcc (build scripts prefer clang automatically).
5. Stop suggesting `use_direct_lite = False` to work around ASAN in `direct_lite` mode — debug the root cause instead.
6. Never commit binary files or corpus directories — build targets from source, keep corpus data local.
7. Before deleting code, find where it should be wired first; if not found, clean up. When removing code, stay strictly within the scope of the removal — do not remove unrelated code.
8. Do not nuke the repo.
9. All fuzz targets: compile with ASAN (`-fsanitize=address`) and AFL edge coverage via `afl_shim.c` (`-include src/fuzzer_tool/adapters/afl_shim.c`). Pre-compile library sources as `.o` files; link the shim only into the target wrapper.
10. Always create TODOs. Always commit and push after finishing a task.
11. Update `docs/DEEP_DIVE.md` with new features (the comprehensive reference). Update `README.md` only when adding or changing high-level capabilities visible in the quick-start or feature overview.
12. Op mutators have a single source of truth: `src/fuzzer_tool/core/operator_registry.py`'s `REGISTRY`. Register new operators there only — the dispatch table (`build_dispatch`), the per-input op list (`build_ops`), scheduler arming (`_register_arms`), and `OPERATOR_CATEGORIES` all derive from it. Never add operator names to the legacy `MUTATIONS`/`FORMAT_MUTATIONS`/`DICT_MUTATIONS` lists or hand-edit `OPERATOR_CATEGORIES`; schedulers discover ops through the services layer and never hardcode op lists.
13. Only run the full pytest suite if a file in the codebase was modified.
14. Always after developing a new function and verify its correctness try to vectorize it after the fact, keep the fastest version.
15. Always use the existing pickle machinery, avoid json.
16. For random always use the prng in `src/fuzzer_tool/core/rand_pool.py`. When no `rng` is passed, fall back to `get_default_rand_pool()` (`rng or get_default_rand_pool()`), never `RandPool()`: every unseeded `RandPool()` replays the same `_NO_SEED_FALLBACK` stream, so two fallbacks draw identical numbers. Enforced by `tests/test_regression_shared_fallback_stream.py`.
17. Do not create artifacts in the source codebase dir.
18. Always create corpus on ~/.
19. Always make sure a new functionality is wired up where needed.
20. try except pass is a bad pattern.
21. Always exercise hygiene: every test must clean up their mess.
22. If you solved the halting problem you are allowed to run tests that the user is saying they are hanging otherwise read the code to see what it does.
23. For every new functionality always add one falsification test and one adversarial test.
24. Always use subagents for multiple file exploring or long tasks.
25. Without any question when the user instructs you to git and commit now, you obey, create the commit message, commit and push. no questions asked and no deliberation.
26. When writing something intended for human consumption, (comment, commit message, reply to prompt) use as few words as possible. Pick every word meticulously to reduce the volume to a strict minimum. Be down to the point. Less is more.
27. Avoid superlatives and praise. Stop telling me I am absolutely right. Give me the cold hard truth.
28. Avoid magic numbers and strings by extracting recurring or meaningful values into descriptive constants (const) or enums. Keep self-explanatory, one-off values inline to avoid clutter. If a value comes from a spec (e.g. HTTP 200 OK), use a constant regardless.
29. Reduce code indentation. Avoid Arrow Anti-Pattern. Leverage early return and continue.
30. Keep function names short. Less than 30 characters.
31. Use enums instead of booleans for function parameters.
32. Let the reader of the code breathe. Add empty lines between logical blocks of code.
33. Add a small, to the point, comment to explain *what* the block does and *why*. Use examples when possible. Propose ASCII drawings to explain complete systems.
34. Treat member visibility changes as a breaking design shift. Keep all fields and functions private unless external access is strictly required by the design. Prompt the user for explicit approval before changing any access modifier from private to internal or public.
35. Program to levels of abstraction. Lower-level mechanics must be encapsulated in a dedicated driver/abstraction layer. Expose clean, high-level APIs to the rest of the application so calling code works with domain concepts, not raw implementation details.
36a. Don't touch blocks of code unrelated to the feature you implement. e.g. Don't add comments to a block of code if you did not create it or modify it. As much as possible try to minimize the number of changed lines when implementing a feature.
36b. Strictly adhere to the layered boundary hierarchy: each layer may only communicate with its immediate neighbor directly below it. Never "punch holes" through layers (e.g., controllers or UI components must never directly call database queries, raw hardware drivers, or low-level network clients; always route through the intermediate service/abstraction layer).
37. If the prompt indicates that a bug is being fixed, don't write the fix right away. First write the test. Observe it failing. Then write the fix. And observe the test passing.
38. When implementing a new feature don't write it right away. First write the test. Observe it failing. Then write the feature. And observe the test passing (Test driven development).
39. No retry-until-random-hit loops in tests (`for _ in range(N): if cond: break/found=True`). This tests luck, not behavior — it can pass while the code is broken and fails unreproducibly when it doesn't.
    - Inject a scripted/fake RNG that deterministically drives the exact call sequence and assert the exact output.
    - See `docs/refs/bug-classes.md` §Testing.
40. Every scheduler armed through `_register_arms` (`src/fuzzer_tool/services/fuzzer.py`) must declare an explicit class-level `supports_priors` bool: `True` only when its `init_arm()` accepts an informative `(prior_alpha, prior_beta)` override. `_register_arms` gates priors behind `getattr(scheduler, "supports_priors", False)`, so a scheduler that omits the flag silently discards format-operator priors instead of failing loudly. Declare it directly after the class docstring with a one-line reason, following `op_monte_carlo.py` / `op_exp3.py`.
41. Always check that the new features implemented or bug fixes do not introduce speed penalty regressions.
42. When implementing new features always think of edge cases for the tests.
43. Always maintain succinct, brief, down to the point and updated documentation.
44. When adding, removing or wiring a new subsystem update `architecture.svg`.
45. Every time a new source `file.py` is created run `lizard --CCN=15 file.py` and fix warnings.
46. **Always run the control against itself; it's what exposes a broken oracle.** Whenever a test compares an implementation against a reference — two samples, two policies, old code as oracle — also compare the reference against a second run of *itself*, and assert that control passes first. A control that fails means the comparison is wrong, not the code.
    - Measured here: comparing two Thompson selection policies with `stats.chisquare(obs, exp)` treats one sample's counts as fixed frequencies, halves the variance and roughly doubles chi2. It reported `chi2=526` on 264 arms (df 264, p=0.0000) for two implementations that were in fact identical.
    - The control run under the correct `stats.chi2_contingency` gives p=0.74. The tell was the ~2x ratio to the degrees of freedom, and only the self-comparison surfaces it.
    - See `tests/test_seed_quality_beta_identity.py::test_matches_betavariate_in_distribution`.
    - This is the statistical sibling of Hard Rule 39: an oracle that cannot fail on identical inputs is not an oracle.
47. Always do git commit and push after tests pass do not run tests after git commit and push.
48. When planning to add new features: add code sketches and always add a section with the fully wiring the new feature.
49. When planning a new feature always reason over small targeted code tests, copy the function to test and test it.
50. The full pytest battery is over 29k tests, running it is unpractical, always run the tests for the affected code.
51. Whenever any method from scipy, sympy or gmpy is needed implement it by ourselves instead of importing more libraries.
52. Always run calibrations against the FFmpeg target (`--set ffmpeg`: `ffmpeg_read_9.0.2_noasan.so`) and make sure it's built with clang. This overrides older docs that name fuzzgoat.
53. For every layout update in `afl_shim.c` then increment `__AFL_SHM_LAYOUT` +1.
54. Always keep memory usage bounded.
55. For cleanliness and maintainability: A big class with a lot of members and reentrancy is preferable than a big procedure.
56. Always rebuild targets if `afl_shim.c` changes.
57. **Push ifs up, fors down** wherever possible.
    - **Ifs up:** decide flags, modes and feature availability once (setup, per run or per exec) and bind the result (a bound method, a table, a filtered list). Don't re-check them per mutation, per byte or per edge, and don't pass a mode flag down for the callee to branch on.
    - **Fors down:** give functions the whole batch (`randbytes(n)`, `randint_list`, `translate`, numpy) instead of calling them per item, and hoist loop-invariant checks out of loops.
    - **Measure:** benchmark before and after. Keep the change only if it is faster; if it isn't, record why (see `docs/DEEP_DIVE.md` §Push ifs up, fors down).
    - **Cache safely:** a cache of state that can change must be revalidated cheaply or reset at a known boundary, for example `mutate()` clearing `_meta_strategy_cached`.
58. **Optimization bar: never slower.** Ship a behavior-preserving speedup when it is never slower than the current code on the function it changes, at any realistic input size (interleaved min-of-N, not single shots; a loss within run-to-run noise is not slower — re-measure). Gains > 7.5% are meaningful; smaller never-slower gains still ship. Slower at any realistic size: don't ship; record the numbers in the handover or `docs/DEEP_DIVE.md`.
    - **In-run check for per-exec code:** a change to code that runs per exec or per mutation must also show its gain inside a real fuzz run (FFmpeg built with clang, master vs branch alternated, wrapper timers). Warm microbenchmarks overstate memory-bound code: a 17-20% gain on the coverage-map walk measured 0-1% in-run.
59. **Every A/B lands in `docs/AB_LEDGER.md`.** Add the row in the commit that records the result, whatever it is: win, loss, null, aborted, contaminated. A run not in the ledger did not happen.
    - Append-only. Never edit a past row's numbers; a rerun is a new row that says `supersedes #N`.
    - Each row carries W/L, test and p, median Δ, the A/A control (Hard Rule 46) or `none`, a verdict from the ledger's list, and the source doc. No control → no `WIN`/`LOSS`.
    - `docs/AB_LEDGER_HISTORICAL.md` (#1-#262, pre-FFmpeg calibration) is frozen: do not cite it as evidence for a default; each row has a rerun entry in `docs/AB_PENDING.md`.
    - Interim splits are not results (Boltzmann: 7W/2L at 10 grep seeds, 5W/5L for the next 10).
    - Closing a `docs/AB_PENDING.md` row requires its ledger row. `tests/test_ab_ledger.py` enforces the format.
60. **Evidence over assumptions. Verification over confidence.**
61. Always run `fuzzer-tool fuzz` with `--push-on-crash https://ntfy.sh/daedalus_fuzzer`.
62. Doc-only changes (`*.md`, comments, docstrings) run no tests. Commit and push.
63. Always remember that .so objects can not be run as a standalone executables but rather they need dlopen.
64. **Model stateful changes in TLA+ after the initial tests pass.** Any new module, feature, or fixup that adds or alters concurrency, protocol, lifecycle, or shared-memory state gets a TLA+ model under the existing toolchain (`tools/tla_extract.py` (specs in `formal/tla/`), derived from source where a frontend exists, with `--c-drift`) once its tests are green. The model must (a) state its safety invariants and liveness properties, (b) pass `--check` with a bounded state space, and (c) turn any counterexample into a `test_regression_<brief_description>` test. Pure functions and doc-only changes are exempt. Format parsers are not. Say "exempt: pure function" in the commit message rather than skipping silently.
65. Always look for an O(n) version of any O(n²) algorithm being implemented.
66. Everytime a bug is fixed ask yourself why didn't the TLA+ models found the bug before.
67. Never add already completed items to TODOs only pending, we dont want a false sense of accomplishment, and update TODOs on completion.
68. **Replicate every A/B on a different corpus and a disjoint seed range before trusting it.** One matrix is one sample: rerunning the same cells measures the same draw, not the arm. The second run uses a freshly generated corpus pack and seeds the first run did not use, and the ledger row names both.

## Corpus Rules

- **Always improve the corpus, never delete it.** Corpus files represent discovered coverage and crash triggers. Only add new inputs, never remove existing ones. Use `fuzzer-tool minimize` to prune redundancies — removed inputs are moved to `corpus/pruned/`, not deleted.
- **Do not clean the corpus between runs.** The corpus directory accumulates discovered inputs across sessions. `rm -rf corpus/*` destroys coverage history and forces rediscovery from scratch. Always use `--resume` to continue. When generating a new corpus (e.g. `corpus_png.py`), write to a fresh directory, not an existing one.

## Workflows

### Finish a task

1. Create a TODO tracking the work.
2. Make surgical changes; every fixed bug ships with a regression test (`test_regression_<brief_description>`).
3. Run the full suite: `pytest` — must be green.
4. `ruff format src/ tests/` and `ruff check src/ tests/`.
5. Update docs per Hard Rule 10.
6. `git commit` — pre-commit hooks (installed per Hard Rule 2) run ruff (with `--fix`), the full pytest suite, impactguard, and the quadfix lint. Fix any warnings and recommit; never `--no-verify`. Then `git push`.

### Add a new fuzz target

0. If the target needs a library that isn't a system package, vendor it first: add `tools/vendor_<lib>.sh` modelled on `tools/vendor_lz4.sh` (download → extract to `$FUZZ_VENDOR_ROOT/<lib>/`, default `~/fuzzing/vendoring/<lib>/`; legacy `vendor/<lib>/` with `--in-tree-vendor` → verify). The vendored source root is gitignored — never commit the sources, and never put them under the build root (`$FUZZ_BUILD_ROOT/`, default `~/fuzzing/builds/`; legacy `targets/` with `--in-tree-targets`).
1. Write `targets/<name>_read.c` following the pattern of an existing target (e.g. `targets/png_read.c`): read the input from stdin/file, call the library's parse/decode entry point. Expose `fuzz_shm_run(const unsigned char *, size_t)` for in-process/`direct_lite` mode.
2. Compile with clang: `-fsanitize=address -include src/fuzzer_tool/adapters/afl_shim.c`; pre-compile library sources as `.o` files and link the shim only into the wrapper. `-include` applies to *every* `.c` on a command line, so passing library sources alongside the wrapper emits `__afl_map_shm`/`__afl_area`/`__afl_guarded_call` into each object and fails the link with multiple-definition errors — compile them in a separate pass (see `compile_lz4_objects` in `tools/build_targets.sh`).
3. For in-process mode, also build `<name>_read.so` (`-shared -fPIC`; link `-lasan` explicitly and use `-Wl,-Bsymbolic` when cmplog is on — see `tools/build_targets.sh`, and prefer adding the target there over hand-rolling the flags).
4. Verify with `nm`: `__afl` symbols present in the executable, `fuzz_shm_run` present in the `.so`; then run `tools/build_targets.sh` and confirm the target appears in the feature matrix.
5. Add a `dictionaries/` token file if the format has meaningful tokens.
6. If the format already has a structure-aware mutator, check its sniffer predicate in `core/operator_registry.py` before choosing an input layout. A mode-selector prefix byte (as in `lz4_read.c`) shifts the magic off offset 0, the sniffer stops firing, and the corpus gets flat-byte mutated on a structured format with no visible symptom — see `targets/sqlite_read.c` and `tests/test_regression_sqlite_target.py`.

### Add a new op mutator

1. Register the operator in `src/fuzzer_tool/core/operator_registry.py`: add its name to the
   category band in `_CATEGORIES` and, if it is gated (dictionary / markov / cem / grammar /
   cmplog / flag / per-input), an availability predicate in `_AVAILABLE`. Nothing else —
   `build_dispatch()`, `build_ops()`, `_register_arms()`, and `OPERATOR_CATEGORIES` derive
   from `REGISTRY`.
2. Add the `_op_<name>` handler on `OperatorEngine` (`services/operators.py`) — a registration
   without a handler raises at dispatch-build time.
3. Add a regression test in `tests/test_regression_operator_registry.py` (category placement,
   availability gating, dispatch coverage) if the operator is not already covered by the
   smoke tests.

## Commands

| Command | Description |
|---------|------------|
| `pytest` | Run test suite |
| `ruff format src/ tests/` / `ruff check src/ tests/` | Format / lint |
| `fuzzer-tool --help` | Show CLI help |
| `tools/build_targets.sh` | Build all fuzz targets (ASAN + cmplog by default; see the script's flag list) |
| `tools/vendor_lz4.sh` / `vendor_grep.sh` / `vendor_ffmpeg.sh` / `vendor_secp256k1.sh` / `vendor_sqlite.sh` / `vendor_fuzzgoat.sh` / `vendor_dvcp.sh` / `vendor_libpng.sh` / `vendor_openssl.sh` / `vendor_libressl.sh` / `vendor_wolfssl.sh` / `vendor_krakken.sh` | Fetch vendored library sources into `$FUZZ_VENDOR_ROOT/<lib>/` (default `~/fuzzing/vendoring/`; legacy `vendor/` via `--in-tree-vendor`); required before building the matching targets |
| `FUZZ_VENDOR_ROOT=...` / `FUZZ_BUILD_ROOT=...` | Env-var knobs; defaults are `~/fuzzing/vendoring/` (sources) and `~/fuzzing/builds/` (build artifacts). Both have legacy `--in-tree-*` flags. |
| `python tools/corpus_png.py --out corpus --download` | Generate PNG corpus |
| `python tools/corpus_openssl.py [--openssl DIR] [--out DIR]` | Write `openssl_read` seeds from the vendored test vectors into `<out>/seeds/` (default `~/fuzzing/corpus_openssl`) |
| `python tools/corpus_tls.py {libressl,wolfssl} [--tree DIR] [--out DIR]` | Write `libressl_read` / `wolfssl_read` seeds from the vendored tree into `<out>/seeds/` (default `~/fuzzing/corpus_<lib>`) |
| `python tools/corpus_mp4.py [--out DIR]` | Generate MP4/MOV/3GP seeds with the local ffmpeg (17 codec/layout variants) into `<out>/seeds/` (default `~/fuzzing/corpus_mp4`) |
| `python tools/gen_h264_seeds.py [--out DIR]` | Write hand-coded H.264 inter-prediction seeds (14, <= 4 KB each) into `<out>/seeds/` (default `~/fuzzing/corpus_h264`) |
| `python tools/gen_ffmpeg_803_seeds.py [--out DIR]` | Write the 8.0.3 version-diff crash seeds (14 crafted) into `<out>/seeds/` (default `~/fuzzing/ffmpeg_803_potential_crashes`) |
| `tools/mint_ffmpeg_803_baselines.sh [--out DIR]` | Mint 12 container mutation baselines for the 8.0.3 seed pack into `<out>/seeds/` |
| `python tools/gen_ffmpeg_91_seeds.py [--out DIR]` | Write the 9.0.2 version-diff crash seeds (7 crafted, from the 9.0.2->9.1 diff) into `<out>/seeds/` (default `~/fuzzing/ffmpeg_91_potential_crashes`) |
| `python tools/gen_ffmpeg_gst_seeds.py [--target ffmpeg\|gstreamer\|both] [--out DIR]` | Write the cross-library (FFmpeg vs GStreamer) crash seeds into `<out>/seeds/` (default `~/fuzzing/crash_seeds`): `ff_` reuse the 9.1 pack, `gs_` crash GStreamer 1.28.x (one unfixed even in 1.28.9) where both FFmpeg releases parse clean, `dual_` hits both libraries |
| `tools/benchmark.py list` / `tools/benchmark.py <name> [args]` | All benchmarks behind one entry point (`smoke`, `sweep`, `paired`, `replicated`, …) |
| `tools/sim_funnel_probe.py [--mode load\|growth\|hot\|real]` / `tools/edge_hit_spectrum.py TARGET -d CORPUS -o OUT.pkl` | SHM probe-table simulator (linear/funnel/elastic/hybrid) and measured per-edge hit spectrum; see `docs/handover/handover_funnel_elastic_hashing_2026-11-05.md` |
| `python tools/measure_series_signal.py TARGET.so -d CORPUS` | Prevalence of compare sites whose operand series is one affine map of a strided input field, with a shuffled control; needs a no-sanitizer trace-cmp build |
| `python tools/edge_gif.py TARGET -d CORPUS -o OUT.gif` | Animated GIF: frame per exec (state discovery order), pixel per SHM slot |
| `python tools/fuzz.py [elf\|state\|learner\|ops\|mutate] [--seed N] [--replay FILE]` | Self-fuzz fuzzer-tool's own parsers; crashes in `~/fuzzing/selffuzz-crashes/` |
| `tools/vendor_tla.sh` / `python tools/tla_extract.py <forkserver\|persistent\|gdbjob\|push\|persistent_signal\|stack_sampler\|inprocess\|frontier\|ptrace\|shm\|crash_gdb\|cmp_rec_shm\|cmp_counter_shm\|fifo_drain\|coredump\|coredump_trigger\|shim_guard\|shim_cmplog\|ffmpeg_read\|loader_direct\|shim_timer\|gstreamer_read\|png_read\|crash_publish\|hang_dedup\|trim_retire\|stage_hold\|rand_pool\|trim_bounded\|crc_cache\|glib_quiet_print\|elf\|git_worktree\|crash_symbols\|libc_shm\|tcp_seed> --check` | Fetch TLC; extract a TLA+ model from a `@tla.machine` class and check it (DEEP_DIVE §Formal model) |
| `tools/vendor_lean.sh` / `python tools/tla_extract.py <machine> --check --backend lean\|both` | Fetch Lean 4; check the same model translated to Lean (`tools/tla_lean.py`); `both` cross-checks against TLC |
| `python tools/tla_recover.py --machine persistent` | Recoverability (AG EF) over a TLC state graph: a state with no path back to the goal is a wedge (DEEP_DIVE §Formal model). Run `tla_extract.py <machine> --check` first |
| `lizard --CCN 15 -w .` | Cyclomatic complexity violations |
| `vulture --min-confidence 80 .` | Find duplicated code |
| `tools/find_dup_tests.py [PATH ...]` | Identical-body tests (AST, docstrings ignored); cross-file hits may bind different per-file names |
| `fuzzer-tool fuzz <target> -d <corpus> --max-execs <n> --profile-hotpath [--profile-mode cprofile\|sample\|perf] [--profile-out PATH]` | Hotpath profile of the fuzz run: cProfile tables (default), low-overhead stack sampler (collapsed stacks), or perf trampoline; dump defaults to `/tmp/fuzzer_hotpath.prof` |
| `dot -Tsvg docs/architecture.dot -o docs/images/architecture.svg` | Rebuild the architecture svg |

## Layout

```
src/fuzzer_tool/
├── core/         # Domain logic: markov, schedulers/, shapley, ga, sanitizer, edge_tracker,
│                 #   operator_registry (canonical op-mutator registration + dispatcher),
│                 #   operator_categories (taxonomy derived from the registry), cmplog, grammar,
│                 #   bloom, elf, target_profiler, fast_json, chi_squared, rand_pool,
│                 #   mutations/<format>.py (structure-aware per-format mutators: png, jpeg,
│                 #   gif, webp, webm, zip, protobuf, …)
├── adapters/     # Process execution, filesystem ops, afl_shim.c (edge + cmplog) / perf_shim.c
├── services/     # Orchestration: fuzzer.py, operators.py, seed_picker.py, runner.py,
│                 #   stats.py, corpus_manager.py, report.py
└── cli/          # CLI entry point (commands.py, ldpreload_wrapper.py)

tools/            # build_targets.sh, vendor_<lib>.sh (ffmpeg/fuzzgoat/grep/libpng/libressl/lz4/openssl/secp256k1/sqlite/wolfssl), corpus_png.py,
                  #   benchmark.py (entry point), release.sh, tla_extract.py/tla_lean.py/tla_recover.py (Python formal tooling)
tools/lib/        # Benchmark harnesses (bench*.sh/py, noise_probe, lineage_benchmark) + shared helpers
formal/           # Formal verification specs: tla/*.tla + *.cfg (hand-written models, Syscalls.tla, lean/TlaRt.lean,
                  #   sair_bitap/), run_kill_children.sh, run_shim_table.sh. Generated TLC output goes to ~/fuzzing/formal/tla/<machine>/
targets/          # Fuzz target sources (*.c) + built artifacts (.so/.bin) under legacy layout.
                  #   Default build output is $FUZZ_BUILD_ROOT (~/fuzzing/builds/); this in-tree
                  #   `targets/` is the legacy path (use --in-tree-targets for back-compat).
dictionaries/     # Format token dicts (png.dict)
vendor/           # Vendored library sources — gitignored, fetched by tools/vendor_<lib>.sh.
                  #   Default location is $FUZZ_VENDOR_ROOT (~/fuzzing/vendoring/); this in-tree
                  #   `vendor/` is the legacy path (use --in-tree-vendor for back-compat).
                  #   FFmpeg (default 9.1), fuzzgoat, grep, lz4, secp256k1, sqlite (+ zlib/libpng/libjpeg-turbo for trace-cmp builds)
docs/             # DEEP_DIVE.md (comprehensive reference), TODO.md, refs/ (agent reference files), per-feature docs

~/fuzzing/        # OUT-OF-TREE build + cache roots (default layout; override via env vars)
├── vendoring/    #   $FUZZ_VENDOR_ROOT  — vendored library sources (read-only, per-lib dirs)
└── builds/       #   $FUZZ_BUILD_ROOT  — built target artifacts (.so/.bin) and per-lib build trees
```

## Scheduler Interface

All schedulers:

- have `init_arm(name)` to register arms
- have `select_op(ops)` to select from a list of candidate ops
- have `record(name, success, weight)` to update statistics
- have `bandit_stats()` to return diagnostics
- have a `supports_priors` class attribute (`True` or `False`)
- use `RandPool` for RNG (Hard Rule 16)

## Code Style

- Format: `ruff format`; lint: `ruff check`
- Docstrings: Google style
- Type hints: strict mypy
- Verify claims against code: before acting on behavior, type, or API shape, read the source — don't infer from names.
- Prefer array.array over Python lists for homogeneous numeric data to minimize memory overhead, and only use lists when arrays are unsuitable.
- Prefer DP over recursive functions.
- Prefer hoist `len(data)` out of scan loops like `n = len(data); while i < n` instead of `while i < len(data)`; the same logic applies to `for` loops

## Testing

- **Run the full test suite after changes** — `pytest` must pass before a change is complete.
- **No retry-until-random-hit loops** (Hard Rule 39). Inject a scripted RNG — `tests/support/scripted_rng.py` for `random`-API operators, same class for the `RandPool`-API `_rand_pool` seam — drive the exact draw sequence, and assert the exact output, deriving expected values from helpers/arithmetic rather than echoing literals back.
- **No hardcoded counts in tests.** Use `>=` for minimum bounds, not `==` — operators and features are added frequently and `assert len(X) == N` breaks on every addition.
- **Regression tests are mandatory** for every fixed bug (`test_regression_<description>`); equivalence assertions must derive one side independently of the code under test (see `docs/refs/bug-classes.md` §Testing).
- **Hash functions must be consistent.** When matching filenames against content (corpus eviction, dedup), use `hash_data()` from `fuzzer_tool.adapters.filesystem` — not `hashlib.sha256()` directly. `hash_data()` returns the in-house XXH64 key (`core/hashing.py`); hardcoding SHA-256 causes silent data loss.
- **Cache invalidation on method renames.** When renaming a method with side-effect calls (e.g. `_invalidate_*_cache()`), grep for all call sites — a renamed method silently drops its callers' invalidation hooks.

## Development

```bash
# Setup
pip install -e ".[dev]"

# Test
pytest --timeout=15 --timeout-method=signal

# Format / lint
ruff format src/ tests/
ruff check src/ tests/
```
