# Handover: what the test suite says we can model in TLA+

Date: 2026-12-02. Repo state surveyed: `d3ed796` (c_to_tla: --out is honoured
for --spec wguard).

Status: **survey only**. No spec was written and TLC was not run. Every
statement below about a bug comes from a test file's name or module docstring,
not from reading the fix or re-running anything. Verify before relying on a
claim (see section 8).

## 1. Question asked

"From the test suite alone, what can we model in TLA+?" The answer is derived
from `tests/` (1,569 entries) plus the headers of what already exists under
`formal/tla/`. Source code was read only to confirm a few structural facts
(section 7).

## 2. Method

1. Listed `tests/` and `formal/tla/`; counted marker keywords per test file
   (`timeout` 399, `shm` 291, `Lock` 255, `resume|checkpoint|restore` 237,
   `evict` 96, `fork` 94, `generation` 91, `signal.` 76, `revive|respawn` 50,
   `atomic|rename|os.replace` 50, `waitpid` 25, `threading` 26,
   `SIGTERM|SIGKILL|SIGINT` 23).
2. Read the module docstring of ~40 stateful candidates.
3. Cross-checked against `tools/tla_extract.py` `MACHINES` and the specs in
   `formal/tla/`.

Keyword counts are file counts from a plain `grep -E -i`, so they overcount
(`timeout`, `stage`, `phase` match numeric code too). They were used to find
candidates, not as evidence.

## 3. Already modeled: do not redo

Extracted from `@tla.machine` classes (`python tools/tla_extract.py <name> --check`):

| name | class |
|---|---|
| forkserver | `adapters.forkserver:ForkserverRunner` |
| persistent | `adapters.persistent_subprocess:PersistentLoader` |
| gdbjob | `core.analyzers.analyzer_trace:GdbJob` |
| push | `services.push:PushNotifier` |
| persistent_signal | `adapters.persistent_signal:PersistentRunner` |
| stack_sampler | `adapters.stack_sampler:StackSampler` |
| inprocess | `adapters.inprocess:InProcessRunner` |
| frontier | `adapters.frontier_cov:FrontierOracle` |
| ptrace | `services.runner:TargetRunner` |
| shm | `adapters.shm:ShmCoverage` |
| coredump / coredump_trigger | `adapters.coredump` |
| crash_gdb | `services.crash_gdb:CrashGdbQueue` |
| cmp_rec_shm | `adapters.cmplog_rec_shm:CmpRecordShm` |
| cmp_counter_shm | `adapters.cmp_shm:CmpCounterShm` |
| fifo_drain | `core.cmplog:_FifoDrain` |
| shim_guard | `adapters.afl_shim_model:ShimGuard` |

Built-in invariants: NoOrphan, NoHang, NoUncaught, RecursionBound, NoDesync,
SetupCleanup, NoStaleKill, NoFatalSignal, LoopBound.

Hand-written specs in `formal/tla/`: `KillChildren`, `ShimTable`,
`ShimTableRace`, `CovRetry`, `FormatGate`, `MdlSwap`, `MutantRing`,
`OpGenetic`, plus `Syscalls.tla` (outcome model for mapped calls) and `lean/`.
Spec headers cite "Hard Rule 64" and the "CovRetry.tla precedent": a
hand-written model for pure-Python state, bound to the real code by a test that
runs TLC, then runs mutated specs that must fail a named invariant, then
replays the same state space through the real class. That is the pattern the
candidates below should follow. (Hard Rule 64 itself was not read in this
survey.)

Existing TLC-bound tests: `test_arc_ports_tla_models`, `test_cov_retry_model`,
`test_regression_*_tla_findings`, `test_regression_tla_machines`,
`test_regression_tla_signals`, `test_shim_claim_race`, `test_tla_*`.

## 4. Ranked candidates

### C1. Crash-artifact publish protocol (highest value)

- Tests: `test_regression_crash_write_atomic`, `_crash_evict_order`,
  `_crash_file_protection`, `_resume_crash_sigs`, `_hang_dedup`,
  `_crash_json_sidecar`, `_crash_count_sidecars`.
- Code: `CorpusManager.save_crash` (`services/corpus_manager.py`, ~l.940),
  `Fuzzer.save_crash` / `_prune_crash_data` (`services/fuzzer.py`, ~l.7403).
- Shape from the docstrings:
  - `save_crash` wrote five files one at a time; an error between writes left
    a `.bin` with no `.json`, or sidecars with no input.
  - A smaller trigger unlinked the old cluster files before publishing the new
    ones; ENOSPC on publish left the signature known with no reproducer.
  - After `--resume`, a signature-format change missed every known bug once, so
    crashes were re-saved.
- State: `files` (set per cluster), `sigs` (known signature set), `cluster`
  (sig -> id), `disk_full` (bool or budget), `crashed` (bool).
- Actions: `WriteFile(i)`, `UnlinkOld`, `Publish`, `Fail` (at any step),
  `Crash`, `Resume` (re-derive sigs from sidecars).
- Invariants to state:
  - `NoPartialSet`: a cluster's visible files are all or none.
  - `NoLostReproducer`: sig in `sigs` implies a complete reproducer on disk.
  - `NoResave`: after `Resume`, a known sig never triggers a second save.
- Negative controls (mutated specs that must fail): old order (unlink before
  publish); non-atomic five-file write; resume that trusts stale `sigs`.
- Why first: the three regressions are interleaving bugs, each found one
  failure point at a time. Exhaustive crash points should find siblings.

### C2. State persistence and resume

- Tests: `test_regression_state_store`, `_state_write_guard`, `_resume_state`,
  `_end_of_run_persistence`, `_trim_persistence`, `_seed_meta_persistence`,
  `_cost_ledger_resume`, `_virtual_clock_resume`, `_resume_stale_edges`,
  `_resume_shm_novelty`, `_resume_reach_report`, `_fresh_run_state`,
  `_invocation_persisted`, `_katz_resume_contract`, `test_cost_ledger`.
- Shape from the docstrings:
  - Write-time validation was missing, so one bad field made the all-or-nothing
    reader recover 0 of 19 sections.
  - `trim_new_coverage` was memory-only; the next minimize moved the original
    to `pruned/` while the trimmed bytes were never written.
  - Virtual-clock ticks restarted at 0 on resume while restored `added_at`
    kept old ticks, so ages went negative and `_cdf_pick` raised.
  - `total_time` was absent from persisted state while `fuzz_count` was
    persisted, so resumed seeds looked cheaper than they were.
  - An unexpected exception skipped all persistence below the guarded loop.
- State: `mem`, `disk` (per section), `corpus`, `pruned`, `ticks`, `stamps`,
  `crashed`, `phase` in {run, resume}.
- Invariants: `NoOnlyInMemory` (a seed whose original is in `pruned/` has its
  replacement durable); `WriteImpliesRead` (anything `Set` accepts, `Load`
  accepts); `ClockMonotone` (age >= 0 across resume); `PairedPersist`
  (numerator and denominator persisted together).
- Caveat: this models "what is durable when", not payload contents. Keep
  sections abstract (a small set of names).

### C3. Shim attach and generation protocol (extend `ShimTable.tla`)

- Tests: `test_regression_attach_clobbers_generation`, `_generation_wrap`,
  `_shm_stale_reclaim`, `test_shm_layout`, `test_tla_shim_table`.
- Gap: `ShimTable.tla` models the table, reclaim and the 8-bit wrap. The only
  `ctx`/`attach` reference found in it is textual; the attach-time publish of
  the context width does not look modeled. Confirm by reading the spec first.
- Bug class: `__afl_map_shm()` masked bits 0..7 and 24..31 when publishing ctx
  width, stepping the generation tag back to 0 when a child attached after the
  parent's `reset_edge_map()`.
- Add: parent `Reset`, child `Attach` as concurrent actions over a shared word
  holding both generation and ctx width.
- Invariant: `GenMonotone` (the generation read by parent and child never moves
  backward within a run, modulo the intentional wrap). Negative control: the
  old masking.

### C4. Cmplog timeout and lock release

- Tests: `test_regression_cmplog_lock_timeout`, `_cmplog_record_pause`,
  `_cmplog_fifo_stop`, `_cmplog_drain_loops`, `_cmplog_shim_merge`,
  `test_cmplog_record_channel`.
- Bug class: the guard timer siglongjmps out of a hung guarded call mid-record,
  leaving `__afl_cmplog_lock` held; every later record was dropped as
  `CMPLOG_REENTRANT`. The crash path released the lock, the timeout path did
  not.
- Invariant: `LockReleasedOnEveryExit` over {normal, crash, timeout}; plus
  `RecordsResume` (liveness: after a timeout, records are eventually accepted).
- Overlap risk: `cmp_rec_shm`, `fifo_drain` and `shim_guard` may already cover
  part of this. Read them before writing anything.

### C5. Collector pair pool: eviction and scan cursor

- Tests: `test_regression_cmplog_pending_pairs`, `_cmplog_pair_eviction`,
  `_cmplog_eviction_policy`, `test_cmplog_eviction_victims`,
  `test_cmplog_eviction_stats`.
- Bug class: the redqueen scan used a high-water-mark index into `pairs`, which
  eviction rebuilds wholesale, so the index went stale and scanning stopped once
  the pool filled; eviction also left `_pair_occurrence` unbounded.
- State: `pairs` (sequence), five pair-keyed maps, `cursor`.
- Invariants: `EvictAllMaps` (a pair is removed from every map or none);
  `ScanCoverage` (every pair present at some point is scanned unless evicted;
  cursor never skips after a rebuild).
- Small enough to explore with `N = 3..4` pairs.

### Lower priority

- **Stall relay** (`test_regression_stall_relay`, 13 tests): engage after N
  silent execs, release after a dwell of D edges. Invariants: symmetric
  hysteresis, edges partition between engaged and released, idempotent exit.
  Tiny state machine; cheap but low risk.
- **MaintenanceQueue / fair queues** (`test_maintenance_queue`,
  `test_job_scheduler_gate`, `test_fair_queue`): a no-starvation liveness
  property under tick selection. Scheduling-fairness, not a lifecycle bug
  class; only worth it if starvation has actually been observed.
- **Frontier worker death** (`test_regression_frontier_worker_death`): already
  inside the `frontier` machine.

## 5. Not worth modeling

The bulk of the suite is numeric or statistical (schedulers and bandits,
entropy and information measures, mutators, parsers, estimators, format
mutators). TLA+ adds little there; property tests and the existing Python
replay checks are the right tool. Bounded-memory, vectorization and speed
regressions are performance properties, not protocol properties.

## 6. Suggested order and effort

1. C1 `CrashPublish.tla`: hand-written, CovRetry/MutantRing style. Add three
   mutated specs and a test next to `test_arc_ports_tla_models.py`.
2. C2 `StateResume.tla`: same style; keep sections abstract.
3. C3: extend `ShimTable.tla` and add a drift check alongside
   `tools/shim_table_drift.py` for the attach masking.
4. C4/C5 only after reading the overlapping machines.

Each spec should ship with: a `.cfg` per control, a runner entry like
`formal/tla/run_*.sh`, and a binding test that replays the same space through
the real code.

## 7. Facts confirmed in code during the survey

- `tools/tla_extract.py` `MACHINES` lists exactly the 17 machines in section 3.
- `MaintenanceQueue` (`services/maintenance.py`) has `register`, `due_jobs`,
  `tick`; jobs have `interval_execs` and `last_run_exec` (< 0 means never run).
- `save_crash` exists in both `corpus_manager.py` and `fuzzer.py`; which one
  owns the write order was not traced.
- `AGENTS.md` has no "Hard Rule 64" text matching the grep I tried; rules are
  numbered in a different format. Find it before citing it in new specs.

## 8. Verify before use

```
git pull
ls tools/tla
python tools/tla_extract.py --help
python -m pytest tests/test_arc_ports_tla_models.py tests/test_tla_shim_table.py -q
# per candidate, read the named tests' docstrings and the cited code first
```

TLC needs `tla2tools.jar` (`tools/vendor_tla.sh`). Nothing in this document was
checked with TLC.
