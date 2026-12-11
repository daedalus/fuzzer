"""Persistent subprocess loader for coverage-guided fuzzing.

Keeps one Python subprocess alive across iterations, communicating
via stdin/stdout pipes. Eliminates Python startup + ctypes.CDLL load
overhead on every iteration.

Protocol:
  Init:   "INIT <target> <func>\n"  ->  "READY\n"
  Run:    "RUN <len>\n<data>"       ->  "RC <rc> <bmp_len> <fault> <rip> <rsp> <rbp>"
  Quit:   "QUIT\n"

Coverage never travels this pipe: instrumented targets write SHM directly
(via __AFL_SHM_ID) and the caller reads the segment itself, so bmp_len is
always 0. The field is kept so older readers keep parsing.

Not to be confused with ``persistent_signal.py``, the other persistent mode
in this package. That one fork+execve's an executable and drives it with
SIGUSR1/SIGSTOP over a SysV segment; this one keeps a Python subprocess
alive and calls a ``.so`` through ctypes. They share three method names and
nothing else -- ``run_one`` does not even return the same type (``(rc,
bitmap)`` here, ``(rc, message)`` there) -- so they are not interchangeable
and have no common base.
"""

import collections
import contextlib
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

from fuzzer_tool.adapters.pipe_reader import PipeReader
from fuzzer_tool.adapters.respawn_backoff import NO_BACKOFF, Failure
from fuzzer_tool.core import tla

log = logging.getLogger(__name__)

# End-of-run stderr marker the loader writes before each RC reply.
_STDERR_MARK = "\x7ffuzz-run-end\x7f"
# Upper bound on waiting for the drain thread to reach a run's marker.
_STDERR_SYNC_TIMEOUT = 1.0
# Seconds the loader gets to dlopen the target and answer READY. A target whose
# constructor (or loader lock) blocks would otherwise hang start() forever.
_INIT_TIMEOUT = 30.0
# run_one revives a loader a failed restart left down (start() can cost up to
# _INIT_TIMEOUT): attempts are spaced _RETRY_BASE_S apart, doubling to _RETRY_CAP_S.
_RETRY_BASE_S = 1.0
_RETRY_CAP_S = 60.0


def _close_streams(proc: subprocess.Popen) -> None:
    """Close the raw fds of *proc*, unblocking any thread stuck reading them.

    The fd is parked on /dev/null first because a drain thread blocked
    inside ``readline()`` holds the BufferedReader's own lock: calling
    ``stream.close()`` directly would spin on that lock forever
    (``_enter_buffered_busy``). The blocked read returns once the killed
    loader's pipe hits EOF (Linux does not wake it on close or dup2); its
    next read sees /dev/null's EOF and the thread exits on its own.  The
    wrapper is then closed, which frees the fd number.  During interpreter finalization none of this runs: a frozen
    daemon thread may never release the lock it holds, and the process is
    exiting anyway, so the OS reclaims the pipes; forcing anything here
    either deadlocks (close while frozen lock held) or leaves a wrapper
    whose dealloc raises EBADF over an fd we already gave away.

    stdin is the exception: only the main thread writes it, so closing it
    is safe even while finalizing, and it must be closed — a ``QUIT`` left
    buffered by a dead loader would otherwise raise EPIPE from its dealloc.
    """
    if sys.is_finalizing():
        if proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError):
                proc.stdin.close()
        return
    for name in ("stdin", "stdout", "stderr"):
        stream = getattr(proc, name, None)
        fileno = getattr(stream, "fileno", None)
        if fileno is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            _park_on_devnull(fileno())
        with contextlib.suppress(Exception):
            stream.close()


def _park_on_devnull(fd: int) -> None:
    """Point *fd* at /dev/null in one step, so the number is never free.

    ``os.close(fd)`` freed the number while the wrapper still held it:
    another thread's ``pipe()`` could take it, and ``stream.close()`` then
    closed that pipe (EBADF in an unrelated ``subprocess.run``). After the
    ``dup2`` the wrapper's own close frees the number exactly once; buffered
    stdin flushes into /dev/null instead of raising EPIPE.
    """
    null = os.open(os.devnull, os.O_RDWR | os.O_CLOEXEC)
    try:
        os.dup2(null, fd, inheritable=False)
    finally:
        os.close(null)


_PERSISTENT_LOADER = r"""#!/usr/bin/env python3
import ctypes, ctypes.util, os, resource, signal, sys

# --rss-limit-mb (process.RSS_LIMIT_ENV): per-call budget in the fork child.
_RSS_BUDGET = int(os.environ.get("__FUZZ_RSS_LIMIT_MB") or 0) << 20
_PAGE = os.sysconf("SC_PAGE_SIZE")

def _limit_rss():
    # RLIMIT_AS = what the loader already maps (Python, the .so) + budget:
    # a bare N MB cap would not fit the interpreter itself.
    with open("/proc/self/statm") as fh:
        vm = int(fh.read().split()[0]) * _PAGE
    cap = vm + _RSS_BUDGET
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

target = None
func = None
lib = None
dist_flush = None

def load_target(target_path, func_name):
    global target, func, lib, dist_flush
    lib = ctypes.CDLL(target_path)
    func = getattr(lib, func_name)
    # Distance builds only: the shim writes the tail in a destructor, which
    # the fork child's os._exit() skips. Bound once, called per child.
    dist_flush = getattr(lib, '__afl_dist_flush', None)
    func.restype = ctypes.c_int
    func.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]

# --- ptrace fault-address capture (mirrors services/runner.py helpers) ---
PTRACE_TRACEME = 0
PTRACE_CONT = 7
PTRACE_GETREGS = 12
PTRACE_GETSIGINFO = 0x4202

_ptrace_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
_ptrace_libc.ptrace.restype = ctypes.c_long
_ptrace_libc.ptrace.argtypes = [
    ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
]


def _capture_ptrace_state(pid):
    # Return (fault_addr, regs) for a fatal-signal ptrace stop.
    # Mirrors services/runner.py:_get_fault_addr/_capture_crash_state - keep the
    # x86-64 siginfo/regs offsets in sync with that module (si_signo@0, si_code@8,
    # si_addr@16; rbp@32, rip@128, rsp@152).
    fault = None
    si_buf = ctypes.create_string_buffer(128)  # sizeof(siginfo_t) == 128
    if _ptrace_libc.ptrace(PTRACE_GETSIGINFO, pid, None, ctypes.cast(si_buf, ctypes.c_void_p)) == 0:
        si_signo = ctypes.c_int.from_buffer(si_buf, 0).value
        si_code = ctypes.c_int.from_buffer(si_buf, 8).value
        if (
            si_signo in (signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE)
            and si_code > 0
        ):
            fault = ctypes.c_uint64.from_buffer(si_buf, 16).value
    regs = None
    regs_buf = (ctypes.c_char * (27 * 8))()
    if _ptrace_libc.ptrace(PTRACE_GETREGS, pid, None, regs_buf) == 0:
        regs = {
            "rip": ctypes.c_uint64.from_buffer(regs_buf, 128).value,
            "rbp": ctypes.c_uint64.from_buffer(regs_buf, 32).value,
            "rsp": ctypes.c_uint64.from_buffer(regs_buf, 152).value,
        }
    return fault, regs


# Read init line
header = sys.stdin.buffer.readline().decode()
parts = header.strip().split()
if len(parts) >= 3 and parts[0] == "INIT":
    load_target(parts[1], parts[2])
    sys.stdout.buffer.write(b"READY\n")
    sys.stdout.buffer.flush()
else:
    sys.stdout.buffer.write(b"ERROR\n")
    sys.stdout.buffer.flush()
    sys.exit(1)

timeout_seconds = int(os.environ.get("_TIMEOUT", "5"))
# Signals afl_shim's crash handler re-encodes as _exit(128 + sig).
_CRASH_SIGNALS = (
    signal.SIGILL, signal.SIGTRAP, signal.SIGABRT, signal.SIGBUS,
    signal.SIGFPE, signal.SIGSEGV, signal.SIGSYS,
)
# Written to stderr after each run, before the RC reply: everything the
# child wrote precedes it in the pipe (see PersistentLoader.consume_stderr).
_STDERR_MARK = os.environ.get("_STDERR_MARK", "").encode()
# Track child PID file so outer layer can kill orphaned grandchild on timeout
child_pid_file = os.environ.get("_CHILD_PID_FILE", "")


# Start time of pid (field 22 of /proc/<pid>/stat); empty when unreadable.
def _start_ticks(pid):
    try:
        with open("/proc/%d/stat" % pid) as fh:
            stat = fh.read()
    except OSError:
        return ""
    return stat[stat.rindex(")") + 2 :].split()[19]


# Main loop
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    cmd = line.decode().strip()
    if cmd == "QUIT":
        break
    if cmd.startswith("RUN "):
        data_len = int(cmd.split()[1])
        data = sys.stdin.buffer.read(data_len)
        # from_buffer_copy, not the (c_uint8 * n)(*data) star-unpack: the
        # unpack splats every byte as an individual argument and measured
        # ~100x slower (2026-11-24 review) -- this is the per-exec hot
        # path of persistent mode.
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)

        # Fork child to enforce timeout on .so target calls.
        # Child calls os.setsid() to create its own process group, so the
        # outer layer can kill it (and any of its children) on timeout.
        # PEP 475 causes Python's os.waitpid to silently retry on EINTR,
        # making signal.alarm ineffective here — the actual timeout is
        # enforced by PersistentLoader.run_one's threaded readline.
        read_pipe, write_pipe = os.pipe()
        child_pid = os.fork()
        if child_pid == 0:
            # Child: own process group, run target function, write rc
            os.close(read_pipe)
            os.setsid()
            if _RSS_BUDGET:
                _limit_rss()
            # fd 1 is the RC protocol channel; target output there prefixed
            # the reply header and the run read as -2 (fuzz_loader.c:
            # redirect_stdout_to_null does the same).
            _devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(_devnull, 1)
            os.close(_devnull)

            # Best-effort ptrace self-trace so P1 (our direct parent) can read
            # the fault address + registers at the fatal-signal stop. Opt-in
            # via --ptrace (_PTRACE_ENABLE=1): adds per-exec overhead and can
            # be blocked by yama ptrace_scope. If ptrace is blocked or
            # disabled, the guarded call still reports the crash via rc —
            # capture just degrades gracefully.
            if os.environ.get("_PTRACE_ENABLE") == "1":
                try:
                    _ptrace_libc.ptrace(PTRACE_TRACEME, 0, None, None)
                except Exception:
                    pass

            # Use __afl_guarded_call when available — it uses
            # sigsetjmp/siglongjmp to survive signals (SIGSEGV,
            # SIGABRT, etc.) and returns a negative signal number.
            # This avoids the problem where Python catches the signal
            # as an exception and the crash code is silently lost.
            _guarded = getattr(lib, '__afl_guarded_call', None)
            if _guarded is not None:
                _guarded.restype = ctypes.c_int
                _guarded.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_size_t,
                ]
                _func_ptr_raw = ctypes.cast(func, ctypes.c_void_p)
                rc = _guarded(_func_ptr_raw, buf, len(data))
            else:
                try:
                    # A return reads as exit() would (-6 -> 250), as the guard does.
                    rc = func(buf, len(data)) & 0xFF
                except Exception:
                    rc = -11

            # Flush cmplog buffer before exiting — os._exit() skips
            # destructors, so the buffered CMP lines would be lost.
            if hasattr(lib, '__tracecmp_flush'):
                try:
                    lib.__tracecmp_flush()
                except Exception:
                    pass
            if dist_flush is not None:
                dist_flush()
            # Negative rc from __afl_guarded_call indicates a crash
            # (the signal number negated). Encode as 128+signum so
            # the parent recognizes it as a crash (139 for SIGSEGV
            # is in SIGNAL_CRASH_CODES).
            if rc < 0:
                os.write(write_pipe, bytes([128 + (-rc)]))
            else:
                rc = max(0, min(rc, 125))
                os.write(write_pipe, bytes([rc]))
            os.close(write_pipe)
            os._exit(0)

        # Parent: track child PID for outer timeout cleanup
        os.close(write_pipe)
        if child_pid_file:
            try:
                # "<pid> <start ticks>": a bare pid could be reused by the time
                # the outer layer reads it.
                with open(child_pid_file, "w") as f:
                    f.write("%d %s" % (child_pid, _start_ticks(child_pid)))
            except OSError:
                pass
        fault_addr = None
        regs = None
        try:
            # The child self-traced (PTRACE_TRACEME): a crash surfaces as a
            # WIFSTOPPED stop BEFORE the signal is delivered. Loop on stops —
            # capture the fault state, resume with the signal, and let the
            # final exit (or signal death) fall through below. Without the
            # loop, a traced crash landed in the else branch and misreported
            # rc=-2 after the outer timeout.
            while True:
                _, status = os.waitpid(child_pid, os.WUNTRACED)
                if not os.WIFSTOPPED(status):
                    break
                sig = os.WSTOPSIG(status)
                if sig in (
                    signal.SIGSEGV,
                    signal.SIGABRT,
                    signal.SIGBUS,
                    signal.SIGILL,
                    signal.SIGFPE,
                ):
                    fault_addr, regs = _capture_ptrace_state(child_pid)
                # Deliver the stop signal: a guarded call (siglongjmp) survives
                # it, otherwise the default disposition kills the child. SIGKILL
                # from the outer timeout cannot be intercepted and never stops here.
                _ptrace_libc.ptrace(PTRACE_CONT, child_pid, None, ctypes.c_void_p(sig))
            # Check if child was killed by signal (SIGSEGV, SIGABRT, etc.)
            if os.WIFSIGNALED(status):
                # SIGHUP/SIGINT as 128+sig: -1/-2 are the timeout/failure sentinels.
                sig = os.WTERMSIG(status)
                rc = 128 + sig if sig in (signal.SIGHUP, signal.SIGINT) else -sig
            elif os.WIFEXITED(status) and os.WEXITSTATUS(status) - 128 in _CRASH_SIGNALS:
                # Exit via _exit(128 + sig) from crash handler (afl_shim.c).
                # Convert to negative signal code for consistency with the
                # WIFSIGNALED path above. Other exits >= 128 (exit(129),
                # exit(255)) are target exit codes, not signals.
                rc = -(os.WEXITSTATUS(status) - 128)
            else:
                rc_byte = os.read(read_pipe, 1)
                # No rc byte: the child exited mid-call (a non-recoverable
                # sanitizer report _exit(1)s with abort_on_error=0, or the
                # target called exit()). Relay its status so the report
                # decides -- -2 is the infrastructure sentinel and is_crash
                # drops it unread.
                rc = rc_byte[0] if rc_byte else os.WEXITSTATUS(status)
        except ChildProcessError:
            rc = -2
        os.close(read_pipe)
        # Clean up PID file
        if child_pid_file:
            try:
                os.unlink(child_pid_file)
            except OSError:
                pass

        # Relay captured fault state (if any) as trailing RC-line tokens:
        # "RC <rc> <bmp_len> <fault_addr> <rip> <rsp> <rbp>" ('-' when absent).
        fault_s = "-" if fault_addr is None else f"{fault_addr:#x}"
        rip_s = "-" if regs is None else f"{regs['rip']:#x}"
        rsp_s = "-" if regs is None else f"{regs['rsp']:#x}"
        rbp_s = "-" if regs is None else f"{regs['rbp']:#x}"
        resp = f"RC {rc} 0 {fault_s} {rip_s} {rsp_s} {rbp_s}\n".encode()
        if _STDERR_MARK:
            sys.stderr.buffer.write(b"\n" + _STDERR_MARK + b"\n")
            sys.stderr.buffer.flush()
        sys.stdout.buffer.write(resp)
        sys.stdout.buffer.flush()
"""


def _start_ticks(pid: int) -> str:
    """Start time of *pid* in clock ticks (``/proc/<pid>/stat`` field 22); "" if gone.

    Mirrors the loader script's helper: together with the pid it names one
    process, where a bare pid may already belong to another.
    """
    try:
        with open(f"/proc/{pid}/stat") as fh:
            stat = fh.read()
    except OSError:
        return ""
    # comm (field 2) may hold spaces and parentheses: split after the last ")".
    return stat[stat.rindex(")") + 2 :].split()[_STAT_START_FIELD]


# Index of starttime (field 22) among the fields after comm (fields 3..).
_STAT_START_FIELD = 19


def _drain_stderr(stream, cond: threading.Condition, buffer, marks: list[int]) -> None:
    """Buffer the loader's stderr for consume_stderr(); count run markers.

    Module-level on purpose: see the thread's construction in start().
    Lines go to *buffer* (a bounded deque); each ``_STDERR_MARK`` line bumps
    ``marks[0]`` and wakes the waiter.
    """
    if stream is None:
        return
    try:
        for line in stream:
            text = line.decode(errors="replace").rstrip()
            if text == _STDERR_MARK:
                with cond:
                    marks[0] += 1
                    cond.notify_all()
                continue
            if text:
                log.debug("loader stderr: %s", text[:200])
                with cond:
                    buffer.append(text + "\n")
    except (ValueError, OSError) as exc:
        # The pipe was closed under the read: stop() ended the loader.
        log.debug("loader stderr drain ended: %s", exc)


# TLA+ model boundary: python tools/tla_extract.py persistent --check
@tla.machine(
    state={
        "_ready": tla.Kind.BOOL,
        "_restarting": tla.Kind.BOOL,
        "_closed": tla.Kind.BOOL,
        "_proc": tla.Kind.PROC,
        "_reader": tla.Kind.READER,
    },
    invariants={
        "NoStuckRestart": "not self._restarting",
        "LiveLoaderReady": "self._proc is None or self._proc.poll() is not None or self._ready",
    },
    model={
        "subprocess.Popen": tla.Op.SPAWN,
        "PipeReader": tla.Op.READER,
        "_close_streams": tla.Op.CLOSE_STREAMS,
    },
    ignore=(
        "log.",
        "time.monotonic",
        "tempfile.mkstemp",
        "os.write",
        "os.close",
        "os.unlink",
        "os.environ",
        "threading.",
        "collections.deque",
        "self._backoff.",
        "self._perf_counters.",
        "self._stderr_thread.",
        "self._stderr_lock",
        "self._exec_times.",
    ),
    replies={"INIT": "READY", "RUN": "RC"},
)
class PersistentLoader:
    """Persistent subprocess — one process, many calls.

    Keeps a single Python subprocess alive. Each call loads the library
    once and calls the target function many times via stdin/stdout protocol.

    Timeout enforcement:
    - Loader script forks a child per call with os.setsid() (own process group)
    - Loader writes child PID to a temp file for outer-layer cleanup
    - run_one polls the reply pipe with a deadline (PipeReader)
    - On timeout: kills loader + orphaned grandchild (via PID file or process tree)
    """

    def __init__(
        self,
        target: str,
        function_name: str = "LLVMFuzzerTestOneInput",
        timeout: float = 5.0,
        use_ptrace: bool = False,
        perf_counters=None,
    ):
        self.target = target
        self.function_name = function_name
        self.timeout = timeout
        # Attached to the loader at spawn; the child it forks per call
        # inherits them and folds its counts back on exit.
        self._perf_counters = perf_counters
        # Off by default: PTRACE_TRACEME on every forked call adds per-exec
        # overhead and can be blocked by yama ptrace_scope. Opt in with
        # --ptrace when fault-address/register capture is worth the cost.
        self.use_ptrace = use_ptrace
        self._proc = None
        self._reader: PipeReader | None = None
        self._ready = False
        self._last_bitmap = None
        self._restarting = False
        # True until start() runs and again after stop(): a closed loader is not
        # revived by run_one. A failed restart leaves it False (down, not closed).
        self._closed = True
        self._retry_after = 0.0
        self._retry_gap = _RETRY_BASE_S
        self._child_pid_file: str | None = None
        self._loader_path: str | None = None

        # Fault-address/register relay from the last run (None/{} when absent)
        self._last_fault_addr: int | None = None
        self._last_regs: dict[str, int] = {}

        # Stderr buffer: drained stderr lines accumulated since last consume
        self._stderr_lock = threading.Lock()
        self._stderr_buffer: collections.deque[str] = collections.deque(maxlen=2000)

        # Run markers seen by the drain thread vs replies read: stderr is
        # complete for a run once its marker arrived.
        self._stderr_cond = threading.Condition(self._stderr_lock)
        # One-slot box: the drain thread counts into it without holding self.
        self._stderr_mark_box = [0]
        self._replies = 0

        # Throughput monitoring
        self._exec_times: list[float] = []  # rolling window of exec durations
        self._exec_window_size = 100  # track last N execs
        self._baseline_eps: float = 0.0  # calibrated execs/sec
        self._slow_restart_threshold = 0.10  # restart if below 10% of baseline
        # --respawn-backoff pacing; the null object restarts at once.
        self._backoff = NO_BACKOFF

    def attach_backoff(self, backoff) -> None:
        """Pace this loader's restarts (--respawn-backoff)."""
        self._backoff = backoff
        backoff.started()

    @tla.entry(tla.Phase.SETUP)
    def start(self) -> bool:
        self._closed = False
        if self._proc and self._proc.poll() is None:
            return True

        # A restart (hang, dead loader) reaches here without stop(). The
        # dead loader's target may still run: kill it before its pid file goes.
        self._kill_orphaned_child()
        self._drop_temp_files()
        fd, self._loader_path = tempfile.mkstemp(suffix=".py", prefix="fuzz_persist_")
        os.write(fd, _PERSISTENT_LOADER.encode())
        os.close(fd)

        # Create PID file for grandchild tracking across timeouts
        pid_fd, self._child_pid_file = tempfile.mkstemp(suffix=".pid", prefix="fuzz_child_")
        os.close(pid_fd)

        env = os.environ.copy()
        if "AFL_MAP_SIZE" not in env:
            env["AFL_MAP_SIZE"] = "8192"
        env["_CHILD_PID_FILE"] = self._child_pid_file
        env["_PTRACE_ENABLE"] = "1" if self.use_ptrace else "0"
        env["_STDERR_MARK"] = _STDERR_MARK
        with self._stderr_lock:
            self._stderr_marks = 0
            self._replies = 0

        try:
            self._proc = subprocess.Popen(
                [sys.executable, self._loader_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            # EAGAIN/ENOMEM on a respawn must not escape run_one.
            log.warning("Persistent loader cannot spawn: %s", exc)
            self._teardown()
            return False
        self._reader = PipeReader(self._proc.stdout.fileno())
        if self._perf_counters is not None:
            self._perf_counters.open_for_pid(self._proc.pid)

        # Drain stderr in background — prevents pipe-buffer deadlock when
        # ASAN/instrumented targets write diagnostic output to stderr.
        #
        # The thread must not hold `self` (a bound-method target did): it
        # blocks until the loader exits, the loader exits on stop(), and
        # stop() runs from __del__, which a pinned loader never reaches.
        self._stderr_thread = threading.Thread(
            target=_drain_stderr,
            args=(self._proc.stderr, self._stderr_cond, self._stderr_buffer, self._stderr_mark_box),
            daemon=True,
        )
        self._stderr_thread.start()

        init = f"INIT {self.target} {self.function_name}\n"
        try:
            self._proc.stdin.write(init.encode())
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            # The loader died (or closed stdin) before INIT: do not leak it.
            log.warning("Persistent loader: failed to send INIT")
            self._teardown()
            return False

        resp = self._reader.readline(time.monotonic() + _INIT_TIMEOUT)
        if resp is None:
            # Kill the hung loader: start() early-returns True while the old
            # process is alive, which would leave _ready False for good.
            log.warning(
                "Persistent loader did not answer INIT within %.0fs: %s", _INIT_TIMEOUT, self.target
            )
            self._teardown()
            return False
        if resp.strip() == b"READY":
            self._ready = True
            self._backoff.started()
            log.info("Persistent loader started: %s", self.target)
            return True

        # Still alive but unready: left running, the next start() would
        # see a live process and return True.
        log.warning("Persistent loader failed to start")
        self._teardown()
        return False

    @property
    def _stderr_marks(self) -> int:
        """Run markers the drain thread has seen."""
        return self._stderr_mark_box[0]

    @_stderr_marks.setter
    def _stderr_marks(self, n: int) -> None:
        self._stderr_mark_box[0] = n

    def consume_stderr(self) -> str:
        """Return and clear stderr accumulated since the last call.

        Waits (bounded) for the drain thread to reach the last reply's
        marker: without it a late report landed on the next run.
        """
        with self._stderr_cond:
            synced = self._stderr_cond.wait_for(
                lambda: self._stderr_marks >= self._replies, _STDERR_SYNC_TIMEOUT
            )

            # Resync after a lost marker so one miss costs one wait, not one per run.
            if not synced:
                log.debug("loader stderr marker missing; resyncing")
                self._replies = self._stderr_marks
            lines = list(self._stderr_buffer)
            self._stderr_buffer.clear()
        return "".join(lines)

    @tla.entry()  # inprocess.py calls it whenever _persistent is set
    def run_one(self, data: bytes) -> tuple[int, bytes | None]:
        # Reset per-run crash state so a stale value never leaks from an
        # earlier run into this iteration's metadata.
        self._last_fault_addr = None
        self._last_regs = {}
        # A failed restart (start() False, or the rerun after a restart dying again)
        # leaves the loader down; nothing else would bring it back.
        if (not self._ready or not self._proc) and not self._revive():
            return -2, None

        t_start = time.monotonic()
        cmd = f"RUN {len(data)}\n"
        try:
            self._proc.stdin.write(cmd.encode())
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            # Dead or dying loader. Kill it first: start() returns at once while
            # the old process is still alive, leaving it running and unready.
            self._kill_loader()
            return self._restart_retry(data)

        # Deadline-bounded read — prevents hang if loader gets stuck
        deadline = t_start + self.timeout
        header = self._reader.readline(deadline)
        if header is None:
            return self._on_hang()

        if not header:
            return -2, None

        parts = header.decode().strip().split()
        if len(parts) < 3 or parts[0] != "RC":
            return -2, None

        rc = int(parts[1])
        bmp_len = int(parts[2])
        with self._stderr_lock:
            self._replies += 1

        # Optional trailing tokens relayed by newer loaders:
        # <fault_addr> <rip> <rsp> <rbp> ('-' when absent).
        if len(parts) >= 7:
            self._parse_regs(parts)

        bitmap = None
        if bmp_len > 0:
            bitmap = self._reader.read_exact(bmp_len, deadline)
            if bitmap is None:
                # A short payload leaves its tail in the pipe, read as the next header.
                self._replace()

        self._last_bitmap = bitmap

        self._track_throughput(time.monotonic() - t_start)
        return rc, bitmap

    def _revive(self) -> bool:
        """Start a loader a failed restart left down; False if closed, paced out or still down.

        Spaced attempts (``_RETRY_BASE_S`` doubling to ``_RETRY_CAP_S``): a target that
        cannot start would otherwise cost up to ``_INIT_TIMEOUT`` on every exec.
        """
        if self._closed or self._restarting:
            return False
        if time.monotonic() < self._retry_after:
            return False

        self._restarting = True
        try:
            up = self.start()
        finally:
            self._restarting = False
        if up:
            self._retry_gap = _RETRY_BASE_S
            return True
        self._retry_after = time.monotonic() + self._retry_gap
        self._retry_gap = min(self._retry_gap * 2, _RETRY_CAP_S)
        return False

    def _restart_retry(self, data: bytes) -> tuple[int, bytes | None]:
        """Restart a dead loader once and rerun *data*; ``(-2, None)`` otherwise."""
        if self._restarting:
            return -2, None

        self._restarting = True
        try:
            self._backoff.failed(Failure.DEATH)
            if self.start():
                return self.run_one(data)
        finally:
            self._restarting = False
        return -2, None

    def _on_hang(self) -> tuple[int, None]:
        """Kill a hung loader (grandchild first), restart it, report timeout."""
        log.warning("Persistent loader timed out after %.1fs", self.timeout)
        self._replace()
        return -1, None

    def _replace(self) -> None:
        """Kill the loader (grandchild first) and start a fresh one."""
        self._kill_loader()
        # Don't retry — hangs are input-deterministic, retrying just
        # costs another full timeout wait for the same hung input.
        # Restart the loader so future inputs work, but return immediately.
        if not self._restarting:
            self._restarting = True
            try:
                self._backoff.failed(Failure.DEATH)
                self.start()
            finally:
                self._restarting = False

    def _kill_loader(self) -> None:
        """Kill and reap the loader, grandchild first (it has its own process group)."""
        self._kill_orphaned_child()
        proc = self._proc
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait()
        _close_streams(proc)
        self._ready = False

    @tla.opaque(None)
    def _parse_regs(self, parts: list[str]) -> None:
        """Record fault address and registers from reply tokens 3..6."""

        def _hex_or_none(v: str) -> int | None:
            return None if v == "-" else int(v, 16)

        fault, rip, rsp, rbp = (_hex_or_none(p) for p in parts[3:7])
        self._last_fault_addr = fault
        if rip is not None or rsp is not None or rbp is not None:
            self._last_regs = {"rip": rip or 0, "rsp": rsp or 0, "rbp": rbp or 0}

    def _track_throughput(self, elapsed: float) -> None:
        """Window exec times; restart the loader on sustained slowdown."""
        self._exec_times.append(elapsed)
        if len(self._exec_times) > self._exec_window_size:
            self._exec_times.pop(0)

        # Calibrate baseline on first batch
        if self._baseline_eps == 0.0 and len(self._exec_times) >= self._exec_window_size:
            avg = sum(self._exec_times) / len(self._exec_times)
            if avg > 0:
                self._baseline_eps = 1.0 / avg

        # Check for sustained slowdown (only after calibration)
        if self._baseline_eps > 0 and len(self._exec_times) >= self._exec_window_size:
            recent_avg = sum(self._exec_times[-20:]) / min(20, len(self._exec_times))
            if recent_avg > 0:
                current_eps = 1.0 / recent_avg
                if current_eps < self._baseline_eps * self._slow_restart_threshold:
                    log.warning(
                        "Persistent loader throughput dropped: %.1f eps -> %.1f eps (%.0f%% of baseline)",
                        self._baseline_eps,
                        current_eps,
                        100 * current_eps / self._baseline_eps,
                    )
                    # Restart the loader. _teardown() first: start() early-returns
                    # True while the old process is still alive, so calling it
                    # without stopping would leave _ready False and wedge
                    # every later run_one at -2 forever.
                    self._teardown()
                    self._exec_times.clear()
                    self._baseline_eps = 0.0
                    self.start()

    @tla.entry()
    def stop(self):
        self._closed = True
        self._teardown()

    def _teardown(self):
        """Kill the loader and drop its files. Does not close: run_one may revive it."""
        proc = self._proc
        self._proc = None
        self._ready = False
        self._kill_orphaned_child()
        if proc is None:
            self._drop_temp_files()
            return
        try:
            proc.stdin.write(b"QUIT\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            # ValueError: _replace() already closed the pipes of a loader it killed.
            log.debug("loader QUIT not sent: %s", exc)
        try:
            proc.wait(timeout=2)
        except Exception:
            with contextlib.suppress(OSError, ValueError):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=1)
        # Close the pipes. A grandchild that inherited a copy of the write
        # end would otherwise keep the pipe open forever, so the stderr-drain
        # thread never sees EOF and the process stays permanently
        # multi-threaded (poisoning every later os.fork()).
        _close_streams(proc)
        self._drop_temp_files()

    def _drop_temp_files(self) -> None:
        """Unlink this run's loader script and grandchild PID file."""
        for path in (self._loader_path, self._child_pid_file):
            if path:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)

        self._loader_path = None
        self._child_pid_file = None

    @tla.opaque(None)  # the grandchild is outside the model
    def _kill_orphaned_child(self):
        """Kill the grandchild process (target function) if it was orphaned by timeout.

        The loader script writes the grandchild PID to a temp file before
        waiting. On timeout, we read that file and SIGKILL the process group.
        """
        if not self._child_pid_file:
            return
        try:
            with open(self._child_pid_file) as f:
                pid_text, start = f.read().split()
            child_pid = int(pid_text)
        except (OSError, ValueError):
            return  # no run in flight, or a record we cannot verify

        # A reaped target's pid can be reused before this runs: only kill the
        # process that started at the recorded tick.
        if _start_ticks(child_pid) != start:
            return

        try:
            # Its own group once setsid() ran; before that, only the pid.
            os.killpg(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)

    def __del__(self):
        self.stop()
