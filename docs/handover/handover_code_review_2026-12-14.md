# Handover: full-code review (2026-12-14)

## What

Six parallel read-only reviews over `src/fuzzer_tool/` (~255k lines):
services, adapters + C shims, core coverage/state/hashing,
format mutators, schedulers, numerics + CLI.

Findings below are merged, de-duplicated and ranked by severity.
Severities were re-checked against the source (and by execution where
noted: `[run]`). Nothing was fixed in this pass.

## Ground rules used

- `docs/refs/bug-classes.md` classes: process/signal handling, timeouts,
  resource cleanup, error swallowing, numeric edge cases, dispatch tables,
  state persistence, hashing/identity, concurrency, O(n²).
- Hard rules: bounded memory, no `except: pass`, prng from `rand_pool`,
  O(n) over O(n²), pickle over json.

## P0 - crashes a campaign on hostile input

Fixed: 1-5 (`tests/test_regression_deep_nesting.py`). P1-P3 open.

Why TLA+ missed them (Rule 66): no spec in `formal/tla/` covers these parsers, and
Rule 64 exempts pure functions. The faults are Python stack depth and byte bounds on
one input, with no state or interleaving. Gap to close: a hostile-input property test
over every sniffer and parser.
Since modeled: `tools/tla_extract.py parser_depth --check` (four parsers and the comp scan).

| # | Where | Finding |
|---|-------|---------|
| 1 | `core/mutations/webm.py:186` (also `:227`, `:251`, `:259`) | `_parse_element` recurses per nested container with no depth cap. `1a45dfa380` + `18538067ff` + `aeff`x1500 (3 KB) -> `RecursionError` out of `parse_webm`, no guard in the fuzz loop. `[run]` |
| 2 | `core/mutations/isobmff.py:306` | `_parse_children` recurses into container boxes, no depth cap. `[u32]["moov"]` nested ~8 KB -> `RecursionError`. |
| 3 | `core/mutations/avif.py:79` | `_parse_boxes` recurses into `iprp`/`ipco`, no depth cap. |
| 4 | `core/mutations/webp.py:66` | `_parse_children` recurses into `ANMF` payloads, no depth cap. |
| 5 | `core/mutations/mkv_codec_cfg.py:134`, `:169` | `_comp_algo_positions` yields the match at the payload end, then `data[pos+2]` reads past it -> `IndexError` inside the sniff predicate, which runs on every input. `[read]` |

Fixes 1-4 are the same thing: a shared `max_depth` guard (return what
was parsed so far) in each recursive box/element parser, plus a
regression test per format with a deep-nesting seed.

## P1 - wrong results or silent data loss

| # | Where | Finding |
|---|-------|---------|
| 6 | `core/operator_categories.py:36-46` | `refresh()` clears `OPERATOR_CATEGORIES` while it still *is* `REGISTRY._categories_cache`, then updates from itself: 9 categories -> 0. Triggered by the first custom-mutator load. `[run]` |
| 7 | `core/chi_squared.py:176` (root cause `:83`) | Upper-tail `Q` is computed then thrown away (`1 - (1 - Q)`): `chi_squared_pvalue(100, 1) == 0.0` (true 1.52e-23), `critical_value(1, 1e-20) == 70.13` (true 87.16). `[run]` |
| 8 | `core/mi.py:426`, `:499` | Joint is per (exec, edge) pair but marginals are per exec: MI can exceed H(X). 50 execs of two distinct bytes hitting disjoint edges returns 4.0 bits, true = 1.0. `_closed_profile` reproduces the same value. Feeds scheduler weights. |
| 9 | `core/schedulers/op_bo_gp_ucb.py:171-177` | Prior magnitude discarded: any `prior_alpha > 1` adds exactly two successes. Beta(40,2) (mean .95) acts as 2/3. `supports_priors = True`. `[read]` |
| 10 | `core/schedulers/op_las_vegas.py:117-123`, `:237-238` | `_n` starts at 0 so the first record overwrites the prior mean (`mu + (r-mu)/(n+1)` with n=0 = r); `_alpha`/`_beta` never read again. `[read]` |
| 11 | `core/schedulers/op_exp3.py:108-118` (used `:273`) | `_prob_of` reads the *last* draw's snapshot, but rewards are recorded after a multi-op round, so `r/p` is biased for all but the final op. Other on-policy arms keep a per-draw `_pending` map. |
| 12 | `services/ptrace_coverage.py:211-228` | `st_value` (link-time vaddr) is used to index the ELF file bytes: for non-PIE `.text` at 0x401000 this rejects every symbol or tests an unrelated byte. `_read_func_bytes` already does vaddr->offset. |
| 13 | `services/runner.py:248` (via 254-267) | `confirm_hang` calls `run_target`, which `bind_post_process` rebound to re-apply the AFL post-process function: a hang is confirmed on `PP:PP:<bytes>` at 4x the deadline. |
| 14 | `core/kalman.py:349`, `:192`, `:383` | RobustKF's adaptive `_r_eff` is computed and saved but never used by gain/innovation covariance (they use `_r_base`); docstring promises online R tuning. |
| 15 | `core/state_store.py:173-176` | Unpickler size guard checks `isinstance(args[0], int)`; `np.int64` is not `int` but has `__index__` -> `bytearray(np.int64(1<<20))` allocates. `[run]` |

## P2 - resource leaks, unbounded state, mis-sizing

| # | Where | Finding |
|---|-------|---------|
| 16 | `core/edge_tracker.py:1027`, `:1278` | `_f0_history` append-only (10M execs ~ 10M tuples) despite the bounded-memory rule; only the tail window is read. |
| 17 | `services/fuzz_round.py:2226`, `services/fuzzer.py:3396`, `:7588-7592` | `_crash_sanitizer_replays` holds full crash inputs forever; `_prune_crash_data` prunes `_crash_replays` but not this one. Also: pending predicate never completes under `--asan-target` only; `_save_sanitizer_reports` keys by `sig[:16]` so all heap-buffer-overflow reports overwrite one file. |
| 18 | `adapters/persistent_signal.py:271`, `:320` | Timeout/shutdown SIGKILLs only the target pid, not its process group, though the child `setsid()`s. Every other runner kills the group. |
| 19 | `adapters/persistent_signal.py:194-213` | Hard 200 ms startup budget: a slow-init target is SIGKILLed and reported "exited immediately" (it never exited). |
| 20 | `adapters/process.py:1271-1279` | Watchdog `Timer.cancel()` races the reap and is skipped if the stdout read raises: a completed run can be reported as a timeout, and `killpg` can hit a reused pid. |
| 21 | `adapters/inprocess.py:1262-1309` | `stop()` never `shmdt`s the cached coverage mapping (`_shm_ptr`): one stale mapping per stopped runner for the campaign. |
| 22 | `adapters/shm.py:2244`, `:2254`, `:2358`, `:2372` | `ValueProfileShm.cleanup` / `IjonMaxShm.cleanup` detach but leave cached ctypes objects (`_on`, `_dirty`) pointing at the unmapped address. |
| 23 | `adapters/memfd_input.py:41` | `pwrite` return ignored: short write leaves stale tail bytes while `_size` claims the new length. |
| 24 | `core/state_store.py:361-392` | `mkstemp` fd leaks when `pickle.dumps` raises `RecursionError` or the verify pass raises `MemoryError` (not in either except tuple). |
| 25 | `services/fuzzer.py:12000`, `12094` | Periodic `_save_state()` gated on `--stats-file` (default `None`): a hard-killed campaign without it loses all resume state. |

## P3 - low impact, latent, or perf

- `core/mutations/isobmff.py:628` - `ctts` guard 12 bytes, write at offset 12 (`struct.error` on 12-15 bytes).
- `core/mutations/magicyuv.py:193`, `:210`, `:229` - width/height/stride guards 4 bytes short of the field touched.
- `core/mutations/mkv_codec_cfg.py:158` - Vorbis header count 0 -> `randint(0, -1)` `ValueError`.
- `core/mutations/tiff.py:46` - big-endian (`MM`) TIFF never parsed (magic read little-endian).
- `core/mutations/png.py:667` - max_len cap excludes the 8-byte signature.
- `core/mutations/webp.py:259` - `field_off` never 15, so the ANMF flags branch is dead.
- `core/mutations/webm.py:414` - TimecodeScale (uint) written as a size vint.
- `core/mutations/webm.py:209` - `parse_webm` keeps only the first two top-level elements; trailing bytes lost on re-serialize.
- `core/mutations/covering_array_container.py:95` - concrete base with `fields = ()` raises on instantiation.
- `core/elf.py:1238`, `:1264` - `np.frombuffer` `ValueError` escapes the `(OSError, struct.error)` guard: crafted ELF aborts startup.
- `core/elf.py:936-937` - `a + b & ~3` binds as `(a+b) & ~3`: build-id note alignment absolute, not relative.
- `core/elf.py:2033-2043` - `_next_power_of_2(2**32+1)` = 8589934591 (not a power of two).
- `core/edge_tracker.py:4156-4162` - MinHash signature length unvalidated on restore; `seed_overlaps` / `corpus_minhash` then raise.
- `core/edge_tracker.py:4008-4038` - `max_hit_count`, `target_cumulative_edges`, `seed_target_edges` not persisted -> skewed normalised weights after resume.
- `core/edge_tracker.py:2089` - `top_correlated_pairs` divides by `_correlation_total` with no zero guard.
- `core/edge_tracker.py:3616` - `rare_edge_count` subscripts the defaultdict bare, minting zero entries.
- `core/cfg.py:81-88` - `block_containing` re-sorts blocks per lookup (O(S*B log B) vs cached starts).
- `core/path_novelty.py:96-100` - `hash(tuple)` as identity: colliding traces conflated; the tuple is already hashable.
- `core/operator_registry.py:1726-1735` - `hash64` (CRC32|Adler32) as identity for the sniff cache; `hashing.py` warns against exactly this.
- `core/rand_pool.py:183`, `:189` - entropy helpers divide by `len(data)`: NaN on empty input.
- `core/rand_pool.py:156-160` - `_default_source` `TypeError` for a `SeedSequence` that `reseed` accepts.
- `core/edge_matrix.py:308-313` - cadence committed before the fold is known to succeed; refused folds not retried.
- `core/state_vars.py:160-173` - `instrument_source` regex rewrites matches inside comments/string literals (uncertain: needs such a literal).
- `core/state_store.py:338-343` - `restore` catches only `ValueError` though `MALFORMED_STATE` includes KeyError/TypeError/IndexError/... (latent).
- `core/renyi.py:158-161` - `alpha=inf` returns 0.0 instead of min-entropy. `[run]`
- `core/mi.py:653`, `:665` - `interaction_information` identically 0; `conditional_mi` ignores its second argument.
- `core/mi.py:298-299` - `MAX_EDGES_PER_CELL` off by one (65 processed, cap 64).
- `core/spectral_kl.py:36` - default ridge 1e-3 biases the estimate ~2 bits above the true KL; not a lower bound at the default.
- `core/running_stats.py:96`, `:82` - `RunningMoments(window=0)` -> `IndexError` on first update. `[run]`
- `core/schedulers/op_cmaes.py:481-488` - `hsigma` uses the old `_ps`, damping uses the new generation.
- `core/schedulers/op_whittle.py:154`, `:175` - `_value_iterate` defined twice; the first is dead.
- `core/schedulers/op_fewa.py:277-278` - elimination drops active arms that were merely not offered this round.
- `core/schedulers/op_mopt.py:260-266` - fallback credits `particles[0]` while the pick is `valid[0]` (uncertain reachability).
- `core/schedulers/op_tsallis.py:192-195` - `b` uses a later `eta` than the draw-time `low` mask.
- `core/schedulers/op_katz.py:128-136` - O(n^3) eig + solve per `select_op` over ~200 arms, uncached.
- `services/operators.py:2101` - tree mutation truncated to input length: unbalanced delimiters, growth discarded.
- `services/operators.py:3649-3655` - `_op_span_relocate` can insert at `-1` after deleting the source span.
- `services/seed_picker.py:3043-3054` - stale weight vector padded with 1.0; the comment claiming "score 1.0 either way" is false.
- `services/tmin.py:241-243`, `services/root_cause.py:190-192` - predictable `/tmp/<name>_<pid>` with `exist_ok=True`; ignores `TMPDIR`.
- `services/crash_bisect.py:131-140` - `shell=True` build under a timeout kills only the shell; make/compilers orphaned.
- `services/fuzz_round.py:2417`, `:355` - multi-target: reads `f.shm_cov` instead of the per-target segment, so plateau/sensitivity probes silently no-op.
- `services/runner.py:144-152` - unwrapped `os.write` in the stdin thread: `BrokenPipeError` traceback on stderr.
- `services/stats.py:1060-1064` - stats JSON written non-atomically (sarif_export does the dot-temp + `os.replace` dance).
- `services/ptrace_coverage.py:73`, `services/runner.py:529`, `services/fuzzer.py:3428` - dead state `_stack_initialized`, `_last_child_pid`.
- `adapters/forkserver.py:158-181` - workers compile `fuzz_loader` to the same path, unlocked, non-atomically.
- `adapters/fuzz_loader.c:102-112` - `read_line` truncates without draining: overlong INIT desyncs the command stream.
- `adapters/fuzz_loader.c:541-549` - stderr drain blocks while a `setsid` grandchild holds the write end.
- `adapters/fuzz_loader.c` (serve path, `run_direct`) - `.so` target stdout shares the loader's fd 1, the RC protocol pipe; a chatty `.so` desyncs replies (precondition: `.so` + target prints to stdout).
- `adapters/afl_timer_model.py:153-158` vs `afl_shim.c:7833-7836` - parked-syscall deferral off by one tick; `_armed=False` contradicts the periodic timer.
- `adapters/afl_shim_model.py:216-220` vs `afl_shim.c:7480-7489` - `health_check` sets `_live = True` but the C does not reinstall handlers.
- `cli/commands.py:3588-3637` - `estimate` validates neither target nor corpus, creates directories, prints a bogus ETA. `[run]`
- `cli/commands.py:2063`, `:2131` - `genseed` without `--seed` replays the fixed no-seed stream (two runs byte-identical). `[run]`

## Clean areas (checked, nothing found)

XXH64 vs reference vectors; `RandPool` bookkeeping; `EdgeSet` packing and
`_HOT` identity; `BloomFilter` arithmetic and `from_dict` validation;
`fenwick_sampler`; `AhoCorasick`; `sancov_cfg`; `pcap`; DWARF line program;
`StateStore` sanitised unpickling; `exact_tests`; `fisher`/`dirichlet`;
`rank_stats`; `gini`; `ks_pvalue`; `circular_stats`; `bessel`; `gaussian`;
`hadamard`; `ntt`; `dc_eigh`; `gram_matrixfree`; `allan_deviation`;
`multiple_testing`; `cond_entropy`; `mutual_info`; `zipf.hurwitz`;
`growth_fit`; `plateau`; `i2s_fixpoint`; `fox_newton`; `ldpreload_wrapper`;
ptrace wait/reap logic; `GdbJob`/`CrashGdbQueue` lifetimes; `PushNotifier`
reaping; `MaintenanceQueue` ordering; `minimize` batch-state round-trip;
`import_corpus`/`full_cover` hashing.

## Wiring for the fixes

Each fix is local to its module; no new subsystem. The only shared pieces:

- A deep-nesting cap helper used by the webm/isobmff/avif/webp parsers
  (they already share the "return what parsed so far" convention).
- `chi_squared` fix touches `sf` and the critical-value bisection only.
- `operator_categories.refresh` should build the new dict first, then
  `clear()`/`update()` (or copy `live` before clearing).
- Every P0/P1 finding gets a `test_regression_<brief>` per Hard Rule 2.
