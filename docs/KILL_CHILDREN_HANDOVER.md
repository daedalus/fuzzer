# Handover: `_kill_children` teardown, TLA+ model and fixes

Status as of 2026-11-28. Base: master `c5b4cc75`. Written so the work can be
reviewed later without the original conversation.

## 1. Question that started it

`_kill_children` (`services/fuzzer.py`) is a SIGTERM/SIGINT handler that runs
on the main thread and iterates `_TRACKED_PIDS` (`adapters/process.py`). A
signal can land while the main thread is mutating that set. Related checks:
the `own_pgid` guard (pid recorded before `setsid`, or reused) and `_shutdown`
being set before the kill. Goal: model it in TLA+, then fix what it finds.

## 2. Patches (apply in order with `git am`)

| Patch | Content |
|---|---|
| `0001-tla-model-kill-children` | `formal/tla/KillChildren.tla` + configs, CHANGELOG entry |
| `0002-fix-kill-children` | lock-free `_child_pids()`, pid-only kill of pre-`setsid` direct children, tests, model constants `LockFree`/`Fixed` |
| `0003-tla-kill-children-runner` | `formal/tla/run_kill_children.sh` (expected-outcome runner) |
| this doc | `docs/KILL_CHILDREN_HANDOVER.md` |

## 3. What the code does now

- `_child_pids()` takes no lock. `list(set)` is one atomic C call; retried up
  to 8 times on `RuntimeError`, then falls back to taking the lock.
- `_track` / `_untrack` still use `_TRACKED_PIDS_LOCK` (an `RLock` since
  `2aae3068`).
- In `_kill_children`, when `getpgid(pid) == own_pgid` the handler now calls
  `_is_live_direct_child(pid)` (`os.waitid(P_PID, ..., WEXITED|WNOHANG|WNOWAIT)`)
  and, if true, `os.kill(pid, SIGKILL)`; otherwise it still skips the pid.
- The `--no-kill-children` switch is unchanged: the kill sits after the
  `_kill_children_enabled` check.

## 4. TLA+ model (`formal/tla/KillChildren.tla`)

Threads of control: main (spawn, then track under the lock), a worker that
holds the lock briefly, and the handler, which runs on the main thread and
suspends main while it runs. A second kill run happens at exit (atexit).
Constants: `PlainLock`, `Guard`, `LockFree`, `Fixed`, `N` (=2).
Invariants: `FuzzerSurvives`, `LeakFree`, `HeldOnlyMidSection`.

Run: `tools/vendor_tla.sh` once, then `formal/tla/run_kill_children.sh`
(SANY + all configs against expected outcomes; exits 0 when all match).

| Config | Meaning | Result | Distinct states |
|---|---|---|---|
| `rlock_guard` | current code | pass | 5,531 |
| `plain_lockfree` | plain `Lock`, lock-free handler | pass | 5,531 |
| `plain_guard` | old `Lock`, handler takes it | deadlock | 95 |
| `rlock_noguard` | no `own_pgid` guard | `FuzzerSurvives` violated | 624 |
| `leak_gap` | guard skips pre-`setsid` child | `LeakFree` violated | 4,246 |

The last three are negative controls: they reproduce pre-fix behavior and must
keep failing.

`leak_gap` counterexample (22 states): spawn child 1 (still in the fuzzer's
pgid) -> SIGTERM lands before the pid is tracked -> handler snapshot is empty
-> main tracks the pid and exits -> atexit run snapshots `{1}`, guard skips it
-> program ends with the child alive.

Abstractions: set copy is atomic (CPython); one signal; N=2 children; one
worker; pid reuse is folded into `grp = "parent"` and not modeled as a kill.

## 5. Decisions that need review

1. **Partial reversal of `10d0292d`.** That commit deliberately *skipped*
   pids in the fuzzer's own pgid and its test required a non-`setsid` child to
   survive teardown. Patch 0002 instead kills such a child by pid when it is a
   live direct child, and rewrote that test
   (`test_reused_pid_sharing_our_group_is_skipped` +
   `test_pre_setsid_child_is_killed_by_pid` in `tests/test_kill_children_switch.py`).
   Decide whether the leak fix is wanted; if not, revert the `Fixed` change.
2. **Header claim about the extractor.** `KillChildren.tla` and the CHANGELOG
   say `tla_extract.py` cannot express this. Commit `31d2b6ef` added async
   signal handlers (Fire at every yield point), so the claim is probably too
   strong. The real reason for a hand-written model: `_kill_children` is a
   module function over a global set, not a machine class. Not verified.
3. **Reach of the original bug.** `9a2a6479` makes `posix_spawn` children
   group leaders before the spawn returns, so the pre-`setsid` window is
   mostly limited to raw `os.fork` paths. Check which spawn paths feed
   `_TRACKED_PIDS` before deciding how much the leak matters.

## 6. Known open issues

1. `os.waitid` does not exist on macOS: `_is_live_direct_child` returns False
   there (`AttributeError` caught), so the pre-`setsid` leak persists on macOS.
2. The pid-only kill does not reach descendants of a pre-`setsid` child.
3. `_child_pids()` fallback takes the lock after 8 `RuntimeError` retries
   (free-threaded builds); the handler could wait on it again.
4. A pid reused by another child we spawned ourselves would pass
   `_is_live_direct_child` and be killed (window: between reap and untrack).
5. Not modeled: second signal while the handler runs, pid reuse after reap,
   N > 2, more than one worker.
6. Inherent: if the fuzzer is SIGKILLed or exits via `os._exit` before the
   atexit run, a child untracked at signal time leaks.

## 7. Verification done / not done

- Done: SANY 0 errors; `run_kill_children.sh` exits 0; on a fresh clone of
  `c5b4cc75`, `git am` of patches 0001-0003 applies cleanly;
  `tests/test_kill_children_switch.py`,
  `tests/test_regression_kill_children_lockfree.py` and
  `tests/test_regression_signal_handler_pid_lock.py` pass (17 tests); the
  waitpid and fast-path-timeout regression tests also pass; ruff clean on the
  touched files.
- Not done: full test suite; macOS run; any check of non-CPython builds.

## 8. Suggested next steps

- Decide on item 5.1 (keep or revert the pid-only kill).
- If kept: replace `os.waitid` with a portable check (`/proc/<pid>/stat` ppid
  on Linux, `ps -o ppid=` or `psutil` elsewhere) and add a descendant walk.
- Check whether `tla_extract.py` can express `_kill_children` (see 5.2) and
  either port the model or reword the header comment.
- Run the full suite on the patched tree.

## 9. Related history

`2aae3068` (RLock, handler self-deadlock), `10d0292d` (teardown switch and
`own_pgid` guard), `9a2a6479` (spawn without `POSIX_SPAWN_SETSID`),
`31d2b6ef` (TLA+ fork/waitpid/kill and async signal handlers; fixed
`PersistentRunner.stop()` killing a reaped pid).
