"""Subprocess execution adapters.

Provides low-level process spawning and management for running target binaries
during fuzzing. Supports three execution modes:
- Fast path: posix_spawn with temp file input (no threads)
- Stdin mode: Popen with stdin pipe + watchdog thread
- File mode: Popen with temp file input + watchdog thread

Also supports optional hardware performance counter tracking on child processes.
"""

import atexit
import collections
import contextlib
import enum
import hashlib
import logging
import os
import resource
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time

log = logging.getLogger(__name__)

# Fatal signals a crash handler re-encodes as 128+sig (afl_shim, the loaders).
CRASH_SIGNALS = tuple(
    int(s)
    for s in (
        signal.SIGILL,
        signal.SIGTRAP,
        signal.SIGABRT,
        signal.SIGBUS,
        signal.SIGFPE,
        signal.SIGSEGV,
        signal.SIGSYS,
    )
)
EXIT_SIGNAL_BASE = 128

# Crash return codes: -sig (killed by the signal) and 128+sig (handler exit).
SIGNAL_CRASH_CODES = {-s for s in CRASH_SIGNALS} | {EXIT_SIGNAL_BASE + s for s in CRASH_SIGNALS}


# Signals whose -sig would read as an adapter sentinel (-1 timeout, -2 failure).
_SENTINEL_SIGNALS = frozenset({int(signal.SIGHUP), int(signal.SIGINT)})


def signal_rc(sig: int) -> int:
    """Return code for a death by *sig*: -sig, or 128+sig where -sig is a sentinel.

    A SIGHUP death read as a timeout and a SIGINT death as a failed run.
    """
    return EXIT_SIGNAL_BASE + sig if sig in _SENTINEL_SIGNALS else -sig


def signal_number(returncode: int) -> int:
    """Signal behind *returncode*: -11 and 139 are both SIGSEGV (11).

    Other codes keep their magnitude, so exit(129) is not read as SIGHUP.
    """
    if returncode - EXIT_SIGNAL_BASE in CRASH_SIGNALS:
        return returncode - EXIT_SIGNAL_BASE
    return abs(returncode)


# Fault names a shell, libc or sanitizer prints when a process dies.
CRASH_STDERR_MARKERS = (
    "SIGSEGV",
    "SIGABRT",
    "SIGFPE",
    "SIGBUS",
    "Segmentation fault",
    "Aborted",
    # A runtime CHECK failure (shadow-map mapping, bad rlimit, internal
    # invariant) dies with exit 1 and no ERROR/SUMMARY header, so the report
    # parser never sees it.
    "Sanitizer CHECK failed",
    # Runtimes that report a fatal error and exit with an ordinary code: Rust
    # panic=unwind (101), Go panic (2). Needs a nonzero exit like the rest.
    "panicked at ",
    "goroutine 1 [running]",
)

# Written by the shim's crash handler (afl_shim.c __afl_report_swallowed)
# just before it chains to a handler the target installed itself. Such a
# handler may exit 0 or 1, so the exit code cannot be trusted to show the
# fault; the marker can, unlike the free-form markers above, because the
# shim only writes it from inside a real fatal signal.
SHIM_FATAL_MARKER = "__AFL_SHIM_FATAL_SIGNAL: "


def shim_fatal_signal(stderr: str) -> int | None:
    """Signal number the shim saw the target swallow, or None."""
    if SHIM_FATAL_MARKER not in stderr:
        return None
    tail = stderr.rsplit(SHIM_FATAL_MARKER, 1)[1]
    digits = ""
    for ch in tail:
        if not ch.isdigit():
            break
        digits += ch
    return int(digits) if digits else None


# Adapter sentinels: -1 timeout, -2 infrastructure failure.
_SENTINEL_CODES = (-1, -2)


def stderr_crash_marker(returncode: int, stderr: str) -> str | None:
    """First crash marker in *stderr*, or None when the exit vouches against it.

    The target writes its own stderr: a process that prints "Segmentation
    fault" and exits 0 (an AntiFuzz handler swallowing the fault) is
    claiming a crash, not having one. Markers only corroborate a failing exit.
    """
    if returncode == 0 or returncode in _SENTINEL_CODES:
        return None

    return next((m for m in CRASH_STDERR_MARKERS if m in stderr), None)


# ── Child environment ───────────────────────────────────────────────────
#
# os.environ.copy() decodes every variable (~84us at 160 vars) and the spawn
# path needs a fresh env per exec. Cache the decoded dict and revalidate it
# against os.environ's raw bytes (~2us): os.environ changes mid-run (cmplog
# LD_PRELOAD, map resize), so the cache can never be trusted blindly.


def _decode_environ() -> dict[str, str]:
    return os.environ.copy()


class _EnvCache:
    """Decoded os.environ, keyed by a copy of its raw bytes mapping."""

    __slots__ = ("raw", "decoded")

    def __init__(self) -> None:
        self.raw: dict | None = None
        self.decoded: dict[str, str] = {}


_ENV_CACHE = _EnvCache()


def environ_copy() -> dict[str, str]:
    """Equivalent of ``os.environ.copy()``; decodes only when env changed."""
    # CPython keeps the encoded mapping in _data; elsewhere, decode always.
    raw = getattr(os.environ, "_data", None)
    if raw is None:
        return _decode_environ()

    cache = _ENV_CACHE
    if cache.raw != raw:
        # Raw first: a change racing the decode then misses next call.
        cache.raw = dict(raw)
        cache.decoded = _decode_environ()
    return dict(cache.decoded)


# Variables that attach a child to the live run's shim channels: coverage and
# bitmap segments, cmplog counters and sinks, the crash-symbol file.
SHIM_CHANNEL_PREFIXES = ("__AFL_", "_CMPLOG")
CMPLOG_PREFIXES = ("_CMPLOG",)


def detached_env(prefixes: tuple[str, ...] = SHIM_CHANNEL_PREFIXES) -> dict[str, str]:
    """``environ_copy()`` without the variables named by *prefixes*.

    For side runs of the target (crash replays, triage): inheriting the
    channels makes them write into the run's live segments, e.g. a background
    gdb replay's cmplog counts landing in an unrelated execution's drain.
    """
    return {k: v for k, v in environ_copy().items() if not k.startswith(prefixes)}


# ── Shared child-process machinery ──────────────────────────────────────
#
# Used by all three execution modes. This lived under "Stdin mode" while only
# the Popen paths tracked their children; the fast path now does too, and a
# leaked pid from any mode is the same bug.

_TRACKED_PIDS: set[int] = set()
# Reentrant: ``_kill_children`` (SIGTERM/SIGINT handler, services/fuzzer.py)
# calls ``_child_pids()`` on the main thread, and the signal can land while
# that same thread is inside ``_track``/``_untrack``/``_child_pids`` holding
# this lock. A plain Lock would then wait on itself and the fuzzer would
# ignore Ctrl-C. Each critical section is a single set call, so re-entering
# mid-section never sees a half-applied update.
_TRACKED_PIDS_LOCK = threading.RLock()

# Cap on retained stderr, matching what this path used to read in one call.
# Bytes past the cap are still read and discarded -- the read is what keeps
# the child from blocking, so stopping early would reintroduce the deadlock.
# The TAIL is kept: a sanitizer report is the last thing a crashing child
# prints, after whatever log noise came first.
_STDERR_CAP = 65536


class _TailBuffer:
    """The last ``cap`` bytes added."""

    __slots__ = ("_cap", "_chunks", "_total")

    def __init__(self, cap: int = _STDERR_CAP) -> None:
        self._cap = cap
        self._chunks: collections.deque[bytes] = collections.deque()
        self._total = 0

    def add(self, chunk: bytes) -> None:
        self._chunks.append(chunk)
        self._total += len(chunk)

        # Drop whole chunks that lie entirely before the last cap bytes.
        while self._total - len(self._chunks[0]) >= self._cap:
            self._total -= len(self._chunks.popleft())

    def getvalue(self) -> bytes:
        return b"".join(self._chunks)[-self._cap :]


# ── Memory limit (--rss-limit-mb) ──────────────────────────────────────
#
# RLIMIT_AS on each spawned child, 0 = off. Stdin spawns: prlimit right
# after posix_spawn (it has no rlimit action); the target blocks on its
# input until then. File input: set before exec (_limited_argv).
# fuzz_loader.c reads RSS_LIMIT_ENV and calls setrlimit before exec; the
# persistent loader caps each per-call child. Never for sanitizer targets:
# their shadow memory is a huge address-space reservation (services/fuzzer.py).

RSS_LIMIT_ENV = "__FUZZ_RSS_LIMIT_MB"
_MB = 1 << 20
_rss_limit_bytes = 0


def set_rss_limit(mb: int) -> None:
    """Cap the address space of children spawned from here on (0 = off)."""
    global _rss_limit_bytes
    _rss_limit_bytes = max(0, mb) * _MB


# The input file exists before spawn: the target can allocate before a
# post-spawn prlimit lands (1 in 2000 spawns). /bin/sh sets the limit and
# execs the target in place (same pid); argv stays out of the script text.
_SH = "/bin/sh"
_LIMIT_SCRIPT = 'ulimit -v {kib} 2>/dev/null; exec "$0" "$@"'


def _limited_argv(argv: list[str]) -> list[str]:
    """*argv*, behind a limit-then-exec shell when the cap is on.

    ~1.2 ms more per spawn (one exec), only with --rss-limit-mb.
    """
    if not _rss_limit_bytes:
        return argv

    # Unexecutable target: spawn it bare so it fails as a spawn (-2), not as sh's exit 127/126.
    if not os.access(argv[0], os.X_OK):
        return argv

    script = _LIMIT_SCRIPT.format(kib=_rss_limit_bytes >> 10)
    return [_SH, "-c", script, *argv]


def _limit_child(pid: int) -> None:
    """Apply the RLIMIT_AS cap to a just-spawned child; no-op when off."""
    if not _rss_limit_bytes:
        return
    # The child may already be gone (crashed on startup): nothing to bound.
    with contextlib.suppress(ProcessLookupError):
        resource.prlimit(pid, resource.RLIMIT_AS, (_rss_limit_bytes, _rss_limit_bytes))


def _track(pid: int) -> None:
    """Track a child PID for cleanup on fatal signals."""
    with _TRACKED_PIDS_LOCK:
        _TRACKED_PIDS.add(pid)


def _untrack(pid: int) -> None:
    """Stop tracking a (now-reaped) child PID."""
    with _TRACKED_PIDS_LOCK:
        _TRACKED_PIDS.discard(pid)


def _child_pids() -> list[int]:
    """Return a snapshot of tracked child PIDs, without taking the lock.

    Called from the SIGTERM/SIGINT handler, so it must never wait: a handler
    that blocks on a lock held by another thread (or by a lock implementation
    that is not reentrant) hangs teardown. ``list(set)`` is one C call, atomic
    against the single-call ``add``/``discard`` in ``_track``/``_untrack``; the
    retry covers builds where a concurrent resize can still raise.
    """
    for _ in range(8):
        try:
            return list(_TRACKED_PIDS)
        except RuntimeError:
            continue
    with _TRACKED_PIDS_LOCK:
        return list(_TRACKED_PIDS)


def _is_live_direct_child(pid: int) -> bool:
    """True if *pid* is a running, unreaped child of this process.

    ``waitid(WNOWAIT)`` reports without reaping, so it cannot steal the status
    a ``Popen.wait`` is about to collect. It raises for a pid that is not our
    child (e.g. a reused pid), which is what makes a single-pid kill safe.
    """
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except (ChildProcessError, OSError, AttributeError):
        return False


def _kill_process_group(pid: int) -> None:
    """SIGKILL the child's process group, falling back to the child alone.

    killpg reaches anything the target spawned. It fails if the child already
    exited or never got its own group, which is not an error worth raising
    from a cleanup path.
    """
    with contextlib.suppress(OSError, ProcessLookupError):
        os.killpg(os.getpgid(pid), signal.SIGKILL)
        return
    with contextlib.suppress(OSError, ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


# ── Stragglers: descendants the group kill misses ───────────────────────
#
# killpg() reaches the target's process group only:
#
#   target ─┬─ bg child       same group        -> killpg
#           └─ setsid() child own session       -> descendant walk (target
#                                                  alive), else the stderr
#                                                  pipe it still holds
#
# Each pass reads /proc; they run on kill paths only (timeout, or the
# target exited with its stderr pipe held open), never per clean exec.

_PROC = "/proc"
# Freeze-and-rescan passes: a straggler can fork between scan and stop.
_STOP_ROUNDS = 3


def _proc_pids() -> list[int]:
    return [int(name) for name in os.listdir(_PROC) if name.isdigit()]


def _ppid_of(pid: int) -> int | None:
    """Parent pid from /proc/<pid>/stat; None once the process is gone."""
    try:
        with open(f"{_PROC}/{pid}/stat", "rb") as f:
            stat = f.read()
    except OSError:
        return None
    # comm may hold spaces and ')': split after the last one. A short or
    # ')' less read (raced exit mid-read, exotic kernel) must read as
    # "gone", not raise: this runs on the kill path, and an IndexError
    # here turned a plain timeout into an infra-failure exit of the
    # whole campaign (2026-11-24 review).
    try:
        return int(stat.rsplit(b")", 1)[1].split()[1])
    except (IndexError, ValueError):
        return None


def _descendants(pid: int) -> list[int]:
    """Every live descendant of *pid*, setsid() or not: ppid links survive it."""
    children: dict[int, list[int]] = collections.defaultdict(list)
    for p in _proc_pids():
        ppid = _ppid_of(p)
        if ppid is not None:
            children[ppid].append(p)

    found: list[int] = []
    stack = [pid]
    while stack:
        kids = children.get(stack.pop(), ())
        found += kids
        stack += kids
    return found


def _fd_writable(pid: int, fd: str) -> bool:
    """True when *fd* of *pid* is open for writing (fdinfo access mode)."""
    try:
        with open(f"{_PROC}/{pid}/fdinfo/{fd}") as f:
            info = f.read()
    except OSError:
        return False
    for line in info.splitlines():
        if line.startswith("flags:"):
            return int(line.split()[1], 8) & os.O_ACCMODE != os.O_RDONLY
    return False


def _pipe_writers(ino: int) -> set[int]:
    """Pids other than ours holding the write end of pipe *ino*.

    The read end is excluded: a fork of this process inherits it and is
    no target descendant.
    """
    link = f"pipe:[{ino}]"
    me = os.getpid()
    found: set[int] = set()
    for p in _proc_pids():
        if p == me:
            continue
        fd_dir = f"{_PROC}/{p}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue  # gone, or not ours to read
        for fd in fds:
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
            except OSError:
                continue  # closed since listdir
            if target == link and _fd_writable(p, fd):
                found.add(p)
                break
    return found


def _signal_all(pids, sig: int) -> None:
    for p in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, sig)


def _kill_stragglers(pid: int, stderr_fd: int) -> None:
    """SIGKILL *pid*'s group, its descendants and its stderr pipe's writers.

    SIGSTOP first, rescanning until nothing new appears: a frozen tree
    keeps its ppid links while it is collected. Call before reaping *pid*,
    so its group id cannot be reused yet.
    """
    ino = os.fstat(stderr_fd).st_ino
    doomed = {pid}
    for _ in range(_STOP_ROUNDS):
        found = set(_descendants(pid)) | _pipe_writers(ino)
        fresh = found - doomed
        if not fresh:
            break
        doomed |= fresh
        _signal_all(fresh, signal.SIGSTOP)

    _kill_process_group(pid)
    _signal_all(doomed - {pid}, signal.SIGKILL)


class _Drain(enum.Enum):
    """How a stderr drain ended."""

    EOF = enum.auto()  # every writer closed the pipe
    EXITED = enum.auto()  # target exited; a straggler still holds the pipe
    TIMEOUT = enum.auto()


def _open_pidfd(pid: int) -> int | None:
    """pidfd for *pid*, or None (kernel < 5.3, or already reaped)."""
    try:
        return os.pidfd_open(pid)
    except (AttributeError, OSError):
        return None


def _drain_rest(fd: int, tail: "_TailBuffer") -> _Drain:
    """Read what the exited target left in the pipe, without blocking."""
    os.set_blocking(fd, False)
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return _Drain.EXITED
        except OSError:
            return _Drain.EOF
        if not chunk:
            return _Drain.EOF
        tail.add(chunk)


def _timeout_stderr(data: bytes) -> str:
    """stderr for a timed-out run: what the target wrote, else the sentinel.

    A sanitizer report written before the deadline is a crash
    (``TargetRunner.is_crash``); replacing it with "timeout" filed it as
    a hang. Silent runs keep the "timeout" text callers print.
    """
    return data.decode(errors="replace") if data else "timeout"


def _drain_until_eof(
    fd: int, timeout: float | None, pidfd: int | None = None
) -> tuple[bytes, _Drain]:
    """Read *fd* until EOF, the target's exit (*pidfd*) or *timeout*.

    EOF means every writer closed the pipe, which for a spawned child means
    it exited. Polling the pipe is therefore both the stderr drain and the
    liveness wait, in one syscall per wakeup and no threads. A background
    descendant holding the pipe delays EOF past the exit; *pidfd* ends the
    wait at the exit instead (``_Drain.EXITED``).

    Returns the bytes captured so far when the deadline expires; a timed-out
    target's partial stderr is still worth having for triage.
    """
    tail = _TailBuffer()
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    if pidfd is not None:
        poller.register(pidfd, select.POLLIN)
    deadline = None if timeout is None else time.monotonic() + timeout

    while True:
        if deadline is None:
            ready = poller.poll()
        else:
            remaining_ms = (deadline - time.monotonic()) * 1000.0
            if remaining_ms <= 0:
                return tail.getvalue(), _Drain.TIMEOUT
            ready = poller.poll(remaining_ms)
        if not ready:
            return tail.getvalue(), _Drain.TIMEOUT
        if any(f == pidfd for f, _ in ready):
            outcome = _drain_rest(fd, tail)
            return tail.getvalue(), outcome
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break  # EOF: the child closed its stderr, i.e. exited
        tail.add(chunk)
    return tail.getvalue(), _Drain.EOF


# Fallback reap backoff, for kernels without pidfd_open (< 5.3).
_REAP_POLL_MIN_S = 0.00005
_REAP_POLL_MAX_S = 0.01


def _reap_by(pid: int, deadline: float | None, pidfd: int | None = None) -> int | None:
    """Reap *pid* by *deadline*; wait status, or None if still running.

    EOF on stderr does not prove exit: a target can close fd 2 and loop.
    The pipe also closes just before the child turns zombie, so most clean
    exits land here still running; a pidfd wakes on exit with no sleep.
    *pidfd* is the caller's (left open); None opens and closes one here.
    """
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:
        return status

    if deadline is None:
        return os.waitpid(pid, 0)[1]

    own = pidfd is None
    if own:
        pidfd = _open_pidfd(pid)
    if pidfd is None:
        return _poll_reap(pid, deadline)

    # pidfd turns readable once the child exits.
    try:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN)
        left_ms = (deadline - time.monotonic()) * 1000.0
        if left_ms <= 0 or not poller.poll(left_ms):
            return None
    finally:
        if own:
            os.close(pidfd)
    return os.waitpid(pid, 0)[1]


def _poll_reap(pid: int, deadline: float) -> int | None:
    """Sleep-poll ``waitpid(WNOHANG)`` until *deadline*: 50us doubling to 10ms."""
    delay = _REAP_POLL_MIN_S
    while (left := deadline - time.monotonic()) > 0:
        time.sleep(min(delay, left))
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status
        delay = min(delay * 2, _REAP_POLL_MAX_S)
    return None


# ── Thread-free spawn (stdin / file modes) ──────────────────────────────

_PUMP_CHUNK = 65536
# Popen(restore_signals=True) resets these in the child; posix_spawn would
# otherwise hand the target the parent's SIG_IGN.
_CHILD_DEFAULT_SIGNALS = (signal.SIGPIPE, signal.SIGXFSZ)

# Child gets its own session; builds without POSIX_SPAWN_SETSID
# (python-build-standalone, uv's default) get its own group instead,
# which is all killpg cleanup needs. Switched once on first failure.
_SPAWN_SETSID = {"setsid": True}
_SPAWN_SETPGROUP = {"setpgroup": 0}
_spawn_group = _SPAWN_SETSID


def _spawn_grouped(argv: list[str], env: dict[str, str], actions: list) -> int:
    """``posix_spawnp`` *argv* as leader of a new session or process group."""
    global _spawn_group
    # Snapshot: another thread may switch the global before our call fails.
    group = _spawn_group
    try:
        return os.posix_spawnp(
            argv[0],
            argv,
            env,
            file_actions=actions,
            setsigdef=_CHILD_DEFAULT_SIGNALS,
            **group,
        )
    except NotImplementedError:
        if group is _SPAWN_SETPGROUP:
            raise
        _spawn_group = _SPAWN_SETPGROUP

    return os.posix_spawnp(
        argv[0],
        argv,
        env,
        file_actions=actions,
        setsigdef=_CHILD_DEFAULT_SIGNALS,
        **_SPAWN_SETPGROUP,
    )


class _Pump:
    """Feed a child's stdin and drain its stderr on one thread with poll.

    Replaces a writer thread plus a watchdog thread per exec. Both pipes are
    serviced together, so a child that fills stderr before reading stdin
    cannot deadlock the parent. stderr EOF means every writer is gone,
    i.e. the child exited (see ``_drain_until_eof``).
    """

    def __init__(self, stderr_fd: int, stdin_fd: int | None, data: bytes, pidfd: int | None):
        self._err = stderr_fd
        self._in = stdin_fd
        self._pidfd = pidfd
        self._data = memoryview(data)
        self._sent = 0
        self._tail = _TailBuffer()
        self._poller = select.poll()
        self._poller.register(stderr_fd, select.POLLIN)
        # Exit wakes the pump even while a straggler holds stderr open.
        if pidfd is not None:
            self._poller.register(pidfd, select.POLLIN)
        if stdin_fd is None:
            return
        if not data:
            self._close_stdin()
            return
        os.set_blocking(stdin_fd, False)
        self._poller.register(stdin_fd, select.POLLOUT)

    def _close_stdin(self) -> None:
        if self._in is None:
            return
        with contextlib.suppress(KeyError):
            self._poller.unregister(self._in)
        os.close(self._in)
        self._in = None

    def _feed(self) -> None:
        """Write the next chunk; EOF the child's stdin when done or refused."""
        try:
            self._sent += os.write(self._in, self._data[self._sent : self._sent + _PUMP_CHUNK])
        except BlockingIOError:
            return
        except BrokenPipeError:
            # The child exited or closed stdin without reading it all.
            self._sent = len(self._data)
        if self._sent >= len(self._data):
            self._close_stdin()

    def _drain(self) -> bool:
        """Read one chunk of stderr; False at EOF."""
        try:
            chunk = os.read(self._err, _PUMP_CHUNK)
        except OSError:
            return False
        if not chunk:
            return False
        self._tail.add(chunk)
        return True

    def run(self, deadline: float | None) -> tuple[bytes, _Drain]:
        """Pump until stderr EOF, the target's exit or *deadline*."""
        try:
            while True:
                left_ms = None if deadline is None else (deadline - time.monotonic()) * 1000.0
                if left_ms is not None and left_ms <= 0:
                    return self._tail.getvalue(), _Drain.TIMEOUT

                ready = self._poller.poll(left_ms)
                if not ready:
                    return self._tail.getvalue(), _Drain.TIMEOUT

                for fd, _ in ready:
                    if fd == self._in:
                        self._feed()
                        continue
                    if fd == self._pidfd:
                        outcome = _drain_rest(self._err, self._tail)
                        return self._tail.getvalue(), outcome
                    if not self._drain():
                        return self._tail.getvalue(), _Drain.EOF
        finally:
            self._close_stdin()


def _attach_sessions(sessions: tuple, pid: int) -> None:
    """Attach ``(perf_counters, pt_session, lbr_session)`` to *pid*."""
    perf_counters, pt_session, lbr_session = sessions
    if perf_counters is not None:
        perf_counters.open_for_pid(pid)
    if pt_session is not None:
        pt_session.attach(pid)
    if lbr_session is not None:
        lbr_session.attach(pid)


def _status_rc(status: int) -> int:
    """Wait status -> rc: exit code, -signum, or -2."""
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return signal_rc(os.WTERMSIG(status))
    return -2


def _spawn_capture(
    argv: list[str],
    data: bytes | None,
    timeout: float,
    env: dict[str, str] | None,
    sessions: tuple = (None, None, None),
) -> tuple[int, str, int]:
    """Spawn *argv*, feed *data* on stdin (None: inherit), capture stderr.

    ``posix_spawnp`` in a new session, stdout to /dev/null: what the
    ``Popen(..., preexec_fn=os.setsid)`` callers did, minus the threads.
    *sessions* is ``(perf_counters, pt_session, lbr_session)``, attached to
    the child pid right after spawn. Returns ``(rc, stderr, pid)``: rc is
    -signum on a signal, -1 on timeout, -2 on infrastructure failure.
    """
    pid = 0
    fds: list[int] = []
    try:
        stderr_r, stderr_w = os.pipe()
        fds += [stderr_r, stderr_w]
        actions = [
            (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
            (os.POSIX_SPAWN_DUP2, stderr_w, 2),
        ]
        stdin_w = None
        if data is not None:
            stdin_r, stdin_w = os.pipe()
            fds += [stdin_r, stdin_w]
            actions.append((os.POSIX_SPAWN_DUP2, stdin_r, 0))

        pid = _spawn_grouped(argv, _clean_env(env), actions)
        _track(pid)
        _limit_child(pid)

        # Close the child's ends of both pipes.
        keep = (stderr_r, stdin_w)
        for fd in fds:
            if fd not in keep:
                os.close(fd)
        fds = [fd for fd in keep if fd is not None]

        _attach_sessions(sessions, pid)

        # The pump owns (and closes) stdin_w from here.
        pidfd = _open_pidfd(pid)
        pump = _Pump(stderr_r, stdin_w, data or b"", pidfd)
        fds = [stderr_r] if pidfd is None else [stderr_r, pidfd]
        deadline = time.monotonic() + timeout
        stderr_data, outcome = pump.run(deadline)
        # Exited with stderr still held: a descendant outlived it. Kill before
        # the reap, while the zombie pins its group id.
        if outcome is _Drain.EXITED:
            _kill_stragglers(pid, stderr_r)
        status = None if outcome is _Drain.TIMEOUT else _reap_by(pid, deadline, pidfd)

        # Deadline hit, or fd 2 closed by a still-running target.
        if status is None:
            _kill_stragglers(pid, stderr_r)
            os.waitpid(pid, 0)
            _untrack(pid)
            return -1, _timeout_stderr(stderr_data), pid

        _untrack(pid)
        return _status_rc(status), stderr_data.decode(errors="replace"), pid
    except Exception as e:
        if pid > 0:
            _kill_process_group(pid)
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)
            _untrack(pid)
        return -2, str(e), pid
    finally:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)


# ── Fast path (posix_spawn) ─────────────────────────────────────────────

# Reusable temp file for fast path (avoid per-iteration file creation)
_fast_path_fd: int | None = None
_fast_path_name: str | None = None
_fast_path_lock = threading.Lock()


def _get_fast_path_file() -> str:
    """Get or create the reusable fast-path temp file."""
    global _fast_path_fd, _fast_path_name
    if _fast_path_fd is None:
        with _fast_path_lock:
            if _fast_path_fd is None:
                fd, name = tempfile.mkstemp(prefix="fuzz_fast_")
                # Name first: the fd is the unlocked fast-path guard above, so a
                # thread that sees it set must already find the name.
                _fast_path_name = name
                _fast_path_fd = fd
    return _fast_path_name


def _close_fast_path_file() -> None:
    """Close and unlink the fast-path temp file at process exit.

    2026-11-24 review: the mkstemp name was never unlinked, so every
    campaign left one fuzz_fast_* file in /tmp per process. Unlinking at
    exit is safe for children still holding it open as stdin -- POSIX
    keeps an unlinked file alive until its last descriptor closes.
    """
    global _fast_path_fd, _fast_path_name
    with _fast_path_lock:
        fd, name = _fast_path_fd, _fast_path_name
        _fast_path_fd = None
        _fast_path_name = None
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)
    if name is not None:
        with contextlib.suppress(OSError):
            os.unlink(name)


atexit.register(_close_fast_path_file)


def _reset_in_child() -> None:
    """Forget the parent's fast-path file in a forked child.

    Follow-up to the 2026-11-24 review. After fork the child holds the
    parent's fd (one open file description, so one shared offset: two
    processes doing lseek+write+ftruncate would interleave inputs) and the
    parent's *name*, which the atexit hook above would unlink when the child
    exits, pulling the file out from under the parent. The child drops its
    copy without unlinking, and builds its own file on first use. The lock
    is replaced too: a thread holding it at fork time never releases it in
    the child.
    """
    global _fast_path_fd, _fast_path_name, _fast_path_lock
    fd = _fast_path_fd
    _fast_path_fd = None
    _fast_path_name = None
    _fast_path_lock = threading.Lock()
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


os.register_at_fork(after_in_child=_reset_in_child)


def _write_all(fd: int, data: bytes) -> None:
    """os.write until every byte is out (a regular-file write may be short)."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _clean_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Copy env and strip LD_PRELOAD entries that conflict with sanitizers.
    Caches the result for repeated calls with the same env.

    ``None`` means "inherit the parent environment"; any dict -- *including an
    empty one* -- means "use exactly this". The two were conflated by
    ``env or os.environ``, which is falsy for ``{}``, so a caller asking for a
    scrubbed environment silently got the full parent env, LD_PRELOAD and all.
    That is the opposite of what this function exists to do.
    """
    global _clean_env_cache
    if env is None and _clean_env_cache is not None:
        return _clean_env_cache
    e = dict(os.environ if env is None else env)
    ld = e.get("LD_PRELOAD", "")
    if ld:
        import re

        cleaned = [p for p in re.split(r"[:\s]+", ld) if p and "ksm_preload" not in p]
        if cleaned:
            e["LD_PRELOAD"] = ":".join(cleaned)
        else:
            e.pop("LD_PRELOAD", None)
    if env is None:
        _clean_env_cache = e
    return e


_clean_env_cache: dict[str, str] | None = None


def reset_env_cache() -> None:
    """Drop the cached parent env; call after mutating os.environ."""
    global _clean_env_cache
    _clean_env_cache = None


# ── ASLR control ────────────────────────────────────────────────────────
#
# Every coverage identity in this fuzzer is compared ACROSS target
# processes: ShmCoverage._seen_edge_ids lives in the fuzzer parent and
# persists for the whole session, while the default execution path spawns
# a fresh process per input.  Anything derived from a runtime address must
# therefore be stable from one exec to the next.
#
# It is not, by default.  afl_shim.c's caller-context edge hashing
# (default-on via __AFL_CTX_SENSITIVE=1 in every shim build) computes
# edge_id = hash(return address of the caller) ^ prev_loc ^ cur_loc.
# Under PIE + ASLR that hash changes on every exec, so every edge_id in
# every run looks new: is_new_coverage() never returns False, the edge
# table saturates immediately, and the corpus fills with inputs saved for
# coverage that does not exist.
#
# personality(ADDR_NO_RANDOMIZE) is inherited across fork AND preserved
# across execve, so setting it once in the fuzzer parent covers every
# child regardless of how it is launched -- posix_spawn (which has no
# preexec_fn hook), Popen, the in-process subprocess loader, and the
# forkserver alike.
#
# This also removes a source of run-to-run variance from every
# measurement in the tree, including tools/lib/bench_paired.py.

ADDR_NO_RANDOMIZE = 0x0040000
_PERSONALITY_QUERY = 0xFFFFFFFF  # personality(0xffffffff) reads without setting

_aslr_disabled: bool | None = None


def disable_aslr() -> bool:
    """Disable address-space randomization for this process and its children.

    Idempotent and safe to call on any platform: returns False and logs at
    debug level when the syscall is unavailable or refused.

    Set FUZZER_KEEP_ASLR=1 to opt out.  The one situation that needs it is
    an ASAN target on a kernel whose fixed mmap layout collides with ASAN's
    shadow range ("Shadow memory range interleaves with an existing memory
    mapping").  If ASAN targets start failing to start immediately after
    this lands, that is the cause.

    Returns:
        True if ADDR_NO_RANDOMIZE is set on this process when we return.
    """
    global _aslr_disabled
    if _aslr_disabled is not None:
        return _aslr_disabled

    if os.environ.get("FUZZER_KEEP_ASLR") == "1":
        log.info("ASLR left enabled (FUZZER_KEEP_ASLR=1)")
        _aslr_disabled = False
        return False

    if not sys.platform.startswith("linux"):
        log.debug("ASLR not disabled: personality() is Linux-only (%s)", sys.platform)
        _aslr_disabled = False
        return False

    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        libc.personality.argtypes = [ctypes.c_ulong]
        libc.personality.restype = ctypes.c_int

        current = libc.personality(_PERSONALITY_QUERY)
        if current < 0:
            log.debug("ASLR not disabled: personality() query failed")
            _aslr_disabled = False
            return False
        if current & ADDR_NO_RANDOMIZE:
            _aslr_disabled = True
            return True

        # Mask off the query bits before OR-ing in our flag: personality()
        # returns the full persona word, and writing it back verbatim is
        # what we want plus ADDR_NO_RANDOMIZE.
        if libc.personality(ctypes.c_ulong(current | ADDR_NO_RANDOMIZE)) < 0:
            err = ctypes.get_errno()
            log.debug("ASLR not disabled: personality() set failed (errno %d)", err)
            _aslr_disabled = False
            return False

        # Verify rather than trust: seccomp filters and some container
        # runtimes return success and ignore the write.
        readback = libc.personality(_PERSONALITY_QUERY)
        if readback < 0 or not (readback & ADDR_NO_RANDOMIZE):
            log.debug("ASLR not disabled: personality() write did not take effect")
            _aslr_disabled = False
            return False
    except Exception as e:  # noqa: BLE001 - never let this abort a fuzzing run
        log.debug("ASLR not disabled: %s", e)
        _aslr_disabled = False
        return False

    log.info("ASLR disabled for this process and its children (ADDR_NO_RANDOMIZE)")
    _aslr_disabled = True
    return True


def aslr_disabled() -> bool | None:
    """Return the cached result of disable_aslr(), or None if never called."""
    return _aslr_disabled


def run_target_fast(
    target: str,
    data: bytes,
    env: dict[str, str] | None = None,
    perf_counters=None,
    pt_session=None,
    lbr_session=None,
    timeout: float | None = None,
) -> tuple[int, str, int]:
    """Fast execution path using os.posix_spawn + temp file.

    Avoids thread creation, watchdog overhead, and stdin pipe buffering.
    Uses posix_spawn which is 3-4x faster than fork+exec for simple targets.

    If *perf_counters* is provided, perf_event_open is called on the child
    PID after spawn (before waitpid), so the caller can read execution
    metrics after the target exits.

    *timeout* bounds the run. ``None`` means unbounded, which is only
    appropriate for a caller that already knows the target terminates --
    every fuzzing caller must pass one. The bound is enforced by polling the
    stderr pipe rather than by a watchdog thread, because the whole point of
    this path is that it creates no threads, and because this process forks
    elsewhere (see tests/conftest.py on the multi-threaded-fork hazard).

    Draining stderr concurrently is not an optimisation either. The pipe holds
    64 KiB; a target that writes more blocks in ``write()`` while the parent
    blocks in ``waitpid()``, and neither ever wakes. Reading only after the
    reap -- as this did -- deadlocks on any sufficiently chatty target.

    A target that closes fd 2 and *then* loops produces EOF without exiting;
    ``_reap_by`` bounds that reap by the same deadline. An exited child costs
    a ``waitpid`` and, if EOF beat the exit, a pidfd poll -- no sleep.

    Args:
        target: Path to target binary.
        data: Input data.
        env: Optional environment variables.
        perf_counters: Optional PerfCounters instance (opens on child PID).
        pt_session: Optional PtTraceSession (opens an Intel PT event on the
            child PID).  Drained by the caller once the child has exited.
        lbr_session: Optional LbrSession, same protocol as pt_session.
        timeout: Seconds before the child is killed, or None for unbounded.

    Returns:
        Tuple of (returncode, stderr, pid). rc is -1 on timeout and -2 on
        infrastructure failure, matching run_target_stdin/run_target_file.
    """
    fname = _get_fast_path_file()
    pid = 0
    stderr_r = -1
    try:
        # Write data to temp file (reuse fd to avoid open/close overhead).
        # write-all: os.write on a regular file may still return short.
        os.lseek(_fast_path_fd, 0, os.SEEK_SET)
        _write_all(_fast_path_fd, data)
        os.ftruncate(_fast_path_fd, len(data))
        # No fsync (2026-11-24 review): the child reads the same page
        # cache through its own open() of fname, which write() already
        # updated; fsync buys crash durability, which a fuzzing input
        # does not need, at a measurable per-exec cost.

        e = _clean_env(env)
        # Redirect stdin from the temp file so targets that read(0, ...) get the data.
        stdin_fd = os.open(fname, os.O_RDONLY)
        # Capture stderr via pipe for ASAN/sanitizer output. An EMFILE here
        # must not leak stdin_fd: no cleanup below owns it yet.
        try:
            stderr_r, stderr_w = os.pipe()
        except OSError:
            os.close(stdin_fd)
            raise
        file_actions = (
            (os.POSIX_SPAWN_DUP2, stdin_fd, 0),
            (os.POSIX_SPAWN_DUP2, stderr_w, 2),
        )
        # Own process group, so a timeout kill reaches anything the target
        # spawned. The sibling paths get this from preexec_fn=os.setsid.
        argv = _limited_argv([target, fname])
        # Child-side fds close on every path: a failed spawn leaked both.
        try:
            pid = os.posix_spawn(argv[0], argv, e, file_actions=file_actions, setpgroup=0)
        finally:
            os.close(stdin_fd)
            os.close(stderr_w)
        _track(pid)

        # Open perf counters on the child PID while still running
        # (inherit=1 doesn't survive exec, so we attach directly).
        if perf_counters is not None and pid > 0:
            perf_counters.open_for_pid(pid)
        # Same late-attach window as the counters above, and it costs more
        # here: whatever ran between spawn and this call is absent from the
        # trace, not merely uncounted. The target reads its input after
        # startup, so the window covers the loader rather than the parse.
        if pt_session is not None and pid > 0:
            pt_session.attach(pid)
        if lbr_session is not None and pid > 0:
            lbr_session.attach(pid)

        deadline = None if timeout is None else time.monotonic() + timeout
        pidfd = _open_pidfd(pid)
        try:
            stderr_data, outcome = _drain_until_eof(stderr_r, timeout, pidfd)
            # Exited with stderr still held: a descendant outlived it. Kill before
            # the reap, while the zombie pins its group id.
            if outcome is _Drain.EXITED:
                _kill_stragglers(pid, stderr_r)
            status = None if outcome is _Drain.TIMEOUT else _reap_by(pid, deadline, pidfd)
        finally:
            if pidfd is not None:
                os.close(pidfd)

        # Drain deadline hit, or fd 2 closed by a still-running target.
        if status is None:
            _kill_stragglers(pid, stderr_r)
            os.waitpid(pid, 0)
            _untrack(pid)
            return -1, _timeout_stderr(stderr_data), pid

        _untrack(pid)

        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rc = signal_rc(os.WTERMSIG(status))
        else:
            rc = -2
        return rc, stderr_data.decode(errors="replace"), pid
    except Exception as e:
        # A spawned child must never outlive the call that failed, and the
        # caller needs the real pid: returning 0 lost crash attribution and
        # leaked the process.
        if pid > 0:
            _kill_process_group(pid)
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)
            _untrack(pid)
        return -2, str(e), pid
    finally:
        if stderr_r >= 0:
            with contextlib.suppress(OSError):
                os.close(stderr_r)


# ── Stdin mode ──────────────────────────────────────────────────────────


def _write_and_close(stream, data: bytes):
    """Write data to a stream and close it, ignoring errors."""
    try:
        stream.write(data)
        stream.close()
    except (BrokenPipeError, OSError):
        pass


def run_target_stdin(
    target: str,
    data: bytes,
    timeout: float,
    env: dict[str, str] | None = None,
    perf_counters=None,
    pt_session=None,
    lbr_session=None,
    args: list[str] | None = None,
) -> tuple[int, str, int]:
    """Execute target with data on stdin.

    Thread-free: ``_spawn_capture`` feeds stdin and drains stderr with poll.

    Args:
        target: Path to target binary.
        data: Input data.
        timeout: Timeout in seconds.
        env: Optional environment variables.
        perf_counters: Optional PerfCounters instance (opens on child PID).
        pt_session: Optional PtTraceSession (opens an Intel PT event on the
            child PID).  Drained by the caller once the child has exited.
        lbr_session: Optional LbrSession, same protocol as pt_session.
        args: Arguments after *target* (argv[1:]).

    Returns:
        Tuple of (returncode, stderr, subprocess_pid).
    """
    argv = [target, *(args or ())]
    return _spawn_capture(argv, data, timeout, env, (perf_counters, pt_session, lbr_session))


# ── Output capture ──────────────────────────────────────────────────────

# Read size for streaming stdout into the digest: memory stays bounded no
# matter how much the target prints.
_DIGEST_CHUNK = 65536


def run_target_digest(
    cmd: list[str],
    data: bytes,
    timeout: float,
    env: dict[str, str],
) -> tuple[int, bytes]:
    """Run *cmd* once with *data* on stdin; return (returncode, stdout digest).

    Slow path for output comparison (the uninit probe), not the fuzz loop.
    Returncode follows the other runners: -signum on a signal, -1 timeout,
    -2 spawn failure.
    """
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_clean_env(env),
            start_new_session=True,
        )
    except OSError:
        return -2, b""
    _track(proc.pid)

    # Feed stdin and enforce the timeout off-thread; stream stdout here.
    writer = threading.Thread(target=_write_and_close, args=(proc.stdin, data), daemon=True)
    writer.start()
    timed_out = threading.Event()
    killer = threading.Timer(timeout, _kill_on_timeout, args=(proc.pid, timed_out))
    killer.start()

    digest = hashlib.blake2b(digest_size=16)
    while chunk := proc.stdout.read(_DIGEST_CHUNK):
        digest.update(chunk)
    proc.stdout.close()
    rc = proc.wait()
    killer.cancel()
    _untrack(proc.pid)

    if timed_out.is_set():
        return -1, b""
    return rc, digest.digest()


def _kill_on_timeout(pid: int, flag: threading.Event) -> None:
    flag.set()
    _kill_process_group(pid)


# ── File mode ───────────────────────────────────────────────────────────


def _file_cmd(target: str, target_args: list[str], path: str) -> list[str]:
    """argv with ``{file}`` -> *path*; ``<target> <path>`` without args."""
    if not target_args:
        return [target, path]
    return [target] + [a.replace("{file}", path) for a in target_args]


def run_target_file(
    target: str,
    data: bytes,
    timeout: float,
    tmp_dir: str,
    target_args: list[str],
    env: dict[str, str] | None = None,
    perf_counters=None,
    pt_session=None,
    lbr_session=None,
    input_file=None,
) -> tuple[int, str, int]:
    """Execute target with data written to a temp file (or *input_file*).

    Thread-free: ``_spawn_capture`` drains stderr with poll.

    Args:
        target: Path to target binary.
        data: Input data.
        timeout: Timeout in seconds.
        tmp_dir: Temporary directory for input files.
        target_args: Target arguments ({file} is replaced with temp file path).
        env: Optional environment variables.
        perf_counters: Optional PerfCounters instance (opens on child PID).
        pt_session: Optional PtTraceSession (opens an Intel PT event on the
            child PID).  Drained by the caller once the child has exited.
        lbr_session: Optional LbrSession, same protocol as pt_session.
        input_file: Optional ``MemfdInput``: the input goes to memory instead
            of a create/write/unlink in *tmp_dir* per exec.

    Returns:
        Tuple of (returncode, stderr, subprocess_pid).
    """
    if input_file is not None:
        input_file.write(data)
        cmd = _file_cmd(target, target_args, input_file.path)
        return _spawn_capture(cmd, None, timeout, env, (perf_counters, pt_session, lbr_session))

    from pathlib import Path

    # Regression (2026-11-24 review): this was a fixed fuzz_<pid> name —
    # predictable, so one shared-directory refactor away from a symlink
    # race. Every other temp path in the tree is mkstemp; this one now is
    # too, even though the dir itself is already a private mkdtemp.
    fd, tmp_path = tempfile.mkstemp(prefix="fuzz_", dir=str(tmp_dir))
    os.close(fd)
    tmp_file = Path(tmp_path)
    try:
        tmp_file.write_bytes(data)
    except OSError as e:
        with contextlib.suppress(OSError):
            tmp_file.unlink()
        return -2, str(e), 0
    cmd = _file_cmd(target, target_args, str(tmp_file))

    try:
        return _spawn_capture(cmd, None, timeout, env, (perf_counters, pt_session, lbr_session))
    finally:
        with contextlib.suppress(OSError):
            tmp_file.unlink()
