"""Target execution and crash detection.

Extracted from Fuzzer class (~lines 784-1115). Contains:
- _run_target() — dispatches to appropriate execution backend
- _run_target_ptrace() — ptrace-based execution with breakpoint instrumentation
- _ptrace_handle_breakpoint() — handles SIGTRAP during ptrace execution
- _check_python_crashes() — detects Python process crashes
- _is_interesting() — checks if execution result is interesting
- _is_crash() — checks if execution result is a crash
"""

import contextlib
import ctypes
import gc
import logging
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

from fuzzer_tool.adapters.process import (
    CMPLOG_PREFIXES,
    CRASH_SIGNALS,
    SIGNAL_CRASH_CODES,
    detached_env,
    environ_copy,
    run_target_fast,
    run_target_file,
    run_target_stdin,
    shim_fatal_signal,
    signal_rc,
    stderr_crash_marker,
)
from fuzzer_tool.adapters.shm import SHM_METADATA_SIZE
from fuzzer_tool.core import tla
from fuzzer_tool.core.sanitizer import SanitizerReport
from fuzzer_tool.services.ptrace_coverage import (
    PTRACE_CONT,
    PTRACE_GETREGS,
    PTRACE_GETSIGINFO,
    PTRACE_SETREGS,
    PTRACE_TRACEME,
    PtraceCoverage,
)

log = logging.getLogger(__name__)

# Ceiling on the wait for a freshly forked child's first ptrace stop, in
# seconds. Independent of the per-exec timeout, which the run loop spends in
# full; see _run_ptrace_coverage.
_INITIAL_STOP_TIMEOUT = 1.0

# Tracee stderr kept per ptrace run: the tail, as adapters/process.py keeps.
_PTRACE_STDERR_CAP = 65536

# Signal stops that end a traced run as a crash; any other (SIGCHLD from a
# helper process, SIGALRM, ...) is delivered and tracing goes on.
_FATAL_STOP_SIGNALS = frozenset(CRASH_SIGNALS) - {signal.SIGTRAP}
# Backend return code for "input not run" (infrastructure failure, not the target's).
_NOT_RUN = -2

# Hang confirmation (AFL's hang_tmout idea): a timed-out input is re-run once
# at this multiple of the deadline. A masked crash whose wrapper waits on a
# slow child only reports after the deadline (Chalmers "Escaping the Fuzz"
# §5.3.1); without the re-run it is filed as a hang in every mode.
HANG_CONFIRM_FACTOR = 4.0
# Budget: HANG_CONFIRM_FREE re-runs, then one per HANG_CONFIRM_EVERY
# executions, so an always-hanging target costs at most
# FACTOR * timeout / EVERY per execution.
HANG_CONFIRM_FREE = 16
HANG_CONFIRM_EVERY = 1000


def _get_fault_addr(pid: int, libc) -> int | None:
    """Return the faulting address (si_addr) for the current ptrace stop.

    Only trusts kernel-reported hardware faults: SIGSEGV/SIGBUS/SIGILL/SIGFPE
    with si_code > 0 (user-raised signals carry si_code == SI_USER(0) or
    negative SI_* values and their si_addr is meaningless). For SIGSEGV and
    SIGBUS si_addr is the faulting memory address (NULL-deref vs wild-pointer
    classification); for SIGILL/SIGFPE it is the faulting instruction address.
    """
    buf = ctypes.create_string_buffer(128)  # sizeof(siginfo_t) == 128 on x86-64
    if libc.ptrace(PTRACE_GETSIGINFO, pid, None, ctypes.cast(buf, ctypes.c_void_p)) != 0:
        return None
    si_signo = struct.unpack_from("<i", buf.raw, 0)[0]
    si_code = struct.unpack_from("<i", buf.raw, 8)[0]
    if si_signo not in (signal.SIGSEGV, signal.SIGBUS, signal.SIGILL, signal.SIGFPE):
        return None
    if si_code <= 0:
        return None
    return struct.unpack_from("<Q", buf.raw, 16)[0]


def _capture_crash_state(pid: int, libc, fuzzer) -> None:
    """Stash fault address + registers from a fatal-signal stop on *fuzzer*."""
    fault = _get_fault_addr(pid, libc)
    if fault is not None:
        fuzzer._last_fault_addr = fault
    regs_buf = (ctypes.c_char * (27 * 8))()
    if libc.ptrace(PTRACE_GETREGS, pid, None, regs_buf) == 0:
        regs = bytes(regs_buf)
        fuzzer._last_regs = {
            "rip": struct.unpack_from("<Q", regs, 128)[0],
            "rbp": struct.unpack_from("<Q", regs, 32)[0],
            "rsp": struct.unpack_from("<Q", regs, 152)[0],
        }


def _ptrace_report_timeout(pid: int) -> tuple[int, str]:
    """Kill and reap a tracee that outlived its deadline; report it as a timeout.

    Returns the ``(-1, "timeout")`` pair the rest of the tool treats as "hung".
    That sentinel is the contract: ``Fuzzer`` tests ``rc == -1`` to set
    ``is_timeout``, which in turn keeps the input out of ``crashes/``, out of
    signature dedup, and (under ``--metropolis``) out of the corpus.  The
    stderr text is supplied for the backends that match on it, but no caller
    should need it -- rc alone decides.

    The tracee is SIGKILLed rather than detached: it is stopped under ptrace
    with an unknown amount of work left, and PTRACE_DETACH would resume it as
    an orphan competing for the same CPU as the next execution.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)
    return -1, "timeout"


def _ptrace_wait_until(pid: int, deadline: float) -> int | None:
    """Poll the tracee for its next event until *deadline*; its status, or None."""
    while time.time() < deadline:
        waited, st = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
        if waited != 0:
            return st
        time.sleep(0.0005)
    return None


def _write_and_close(fd: int, data: bytes) -> None:
    """Write *data* to *fd* then close it — designed to run in a thread."""
    try:
        os.write(fd, data)
    finally:
        try:
            os.close(fd)
        except OSError:
            log.debug("Failed to close fd %d (already closed?)", fd)


def ptrace_available() -> bool:
    """Return True if PTRACE_TRACEME works in this environment.

    Probes once by forking a child that TRACEMEs itself and exits 42 on
    failure (yama ptrace_scope can block attach/trace even for children).
    """
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.ptrace.argtypes = [
        ctypes.c_long,
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    libc.ptrace.restype = ctypes.c_long
    pid = os.fork()
    if pid == 0:
        try:
            if libc.ptrace(PTRACE_TRACEME, 0, None, None) != 0:
                os._exit(42)
            os._exit(0)
        except BaseException:
            os._exit(127)
    try:
        _, status = os.waitpid(pid, os.WUNTRACED)
        return not (os.WIFEXITED(status) and os.WEXITSTATUS(status) in (42, 127))
    except ChildProcessError:
        return False
    finally:
        with contextlib.suppress(ProcessLookupError, ChildProcessError):
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


@tla.machine(
    state={},
    # __init__ only stores the Fuzzer; the model starts after it.
    init=tla.Init.ASSUMED,
    model={"libc.ptrace": tla.Op.PTRACE},
    ignore=(
        "ctypes.",
        "os.pipe",
        "os.close",
        "threading.",
        "writer.",
        "time.",
        "log.",
        "_capture_crash_state",
        "signal_rc",
        "struct.",
        "cov.",
        "f.",
        "min",
        "str",
        "bytes",
        "bytearray",
    ),
)
class TargetRunner:
    """Manages target execution across multiple backends.

    Holds a reference to the Fuzzer instance for accessing shared state.
    """

    def __init__(self, fuzzer):
        self.f = fuzzer
        self._hang_reruns = 0

    def confirm_hang(self, data: bytes) -> tuple[int, str] | None:
        """Re-run timed-out *data* once at HANG_CONFIRM_FACTOR x the deadline.

        Returns the re-run's (rc, stderr), or None when skipped: budget spent,
        or a backend whose deadline is fixed at start-up (in-process,
        persistent). The deadline is restored even if the run raises.
        """
        f = self.f
        if f._inprocess_runner or f._persistent_runner:
            return None

        allowed = HANG_CONFIRM_FREE + f.exec_count // HANG_CONFIRM_EVERY
        if self._hang_reruns >= allowed:
            return None

        # f.timeout drives spawn and ptrace; the loader holds its own copy.
        base = f.timeout
        fs = f._forkserver if f._forkserver and f._forkserver._ready else None
        fs_base = fs.timeout if fs else None
        f.timeout = base * HANG_CONFIRM_FACTOR
        if fs and not fs.set_timeout(f.timeout):
            f.timeout = base
            return None

        self._hang_reruns += 1
        try:
            return self.run_target(data)
        finally:
            f.timeout = base
            if fs:
                fs.set_timeout(fs_base)

    def bind_post_process(self, post) -> None:
        """Route every exec through *post* (``afl_custom_post_process``).

        Bound once as an instance attribute, so runs without a plugin pay
        nothing. *post* returning None runs the input unchanged.
        Example: post = lambda d: b"PP:" + d -> the target reads b"PP:abc".
        """
        run = self.run_target

        def processed(data: bytes) -> tuple[int, str]:
            out = post(data)
            return run(data if out is None else out)

        self.run_target = processed

    def run_target(self, data: bytes) -> tuple[int, str]:
        f = self.f
        # Resolve per-target SHM for multi-target mode
        shm = f._target_shm_covs.get(f.target, f.shm_cov) if f.multi_targets else f.shm_cov

        # Set up cmplog env BEFORE any execution path — covers inprocess,
        # persistent, ptrace, and subprocess runners. The cmplog shim
        # (whether LD_PRELOAD'd or compiled into the target .so) needs
        # _CMPLOG_OUT set before the target runs.
        if f._cmplog:
            f._cmplog.setup_env_for_run()

        if f._inprocess_runner:
            # Reset per-run crash state so stale values never leak into later
            # iterations' metadata (save_crash runs after run_target in fuzz_one).
            f._last_fault_addr = None
            f._last_regs = {}
            # Every execution path resets the edge map first, direct_lite
            # included. It used to be excluded (66b026e, "perf: skip SHM
            # bitmap reset in direct_lite mode"), and at the time that was a
            # real saving: reset_edge_map() was a full table_bytes memset,
            # ~86.9us per execution at the default 65,536-entry map.
            # Generation tagging landed the NEXT DAY (1eb7979) and made the
            # reset O(1), but the exclusion was never revisited -- an
            # optimization that outlived its justification by one commit.
            #
            # The cost of keeping it was correctness on the default in-process
            # path: without a generation bump nothing ever ages entries out,
            # so every entry ever written reads as live and get_edge_ids()
            # returns the cumulative union of the run rather than the edges of
            # the execution just performed. Measured on a shim-linked .so that
            # marks exactly one distinct edge per input, eight executions:
            # [1, 2, 3, 4, 5, 6, 7, 8] without the reset, [1, 1, 1, 1, 1, 1,
            # 1, 1] with it. Per-execution attribution, stability calibration
            # and the trim's subset test were all reading the union.
            #
            # Measured cost now, on a no-op target where the whole execution
            # is 3.69us: +1.55us/exec. That is the worst case by construction
            # -- it is the cheapest possible target -- and it buys back a
            # signal every consumer of coverage depends on.
            if shm:
                shm.reset_edge_map()
            if f.pt_cov:
                f.pt_cov.reset_edge_map()
            if f.branch_cov:
                f.branch_cov.reset_edge_map()
            # Counters on the process running the target, opened once:
            # this thread (pid 0) in direct modes, else the loader.
            if f._perf_counters:
                pid = f._inprocess_runner.perf_pid()
                if pid is not None:
                    f._perf_counters.ensure_open(pid)
            rc, err = f._inprocess_runner.run_one(data)
            f._last_fault_addr = f._inprocess_runner._last_fault_addr
            f._last_regs = f._inprocess_runner._last_regs or {}
            # In direct_lite mode the target writes directly to shm_cov's
            # SHM via __afl_area — no read_bitmap/memmove needed.
            # For other inprocess modes, copy from the runner's bitmap.
            if shm and not f._inprocess_runner.direct_lite:
                bitmap = f._inprocess_runner.read_bitmap()
                # read_bitmap() returns the edge TABLE, so it is bounded by
                # table_bytes and lands at the table offset. The old check
                # compared a byte length against shm.size, which is an entry
                # COUNT (8x smaller), and copied to shm._ptr -- over the
                # 24-byte header. Both were invisible only because this is
                # currently a self-copy: coverage_env_id comes from
                # shm_cov.env_id, so source and destination are one segment.
                if bitmap and len(bitmap) <= shm.table_bytes:
                    ctypes.memmove(shm._ptr + SHM_METADATA_SIZE, bitmap, len(bitmap))
            # Note: cmplog log cleanup (truncation / __cmplog_reset) is
            # handled by fuzz_one() after collect_tokens() reads the data.
            # Read perf counters for inprocess mode
            if f._perf_counters:
                f._last_perf_deltas = f._perf_counters.read_and_reset()
            return rc, err

        return self._run_other(data, shm)

    def _run_other(self, data: bytes, shm) -> tuple[int, str]:
        """Non-in-process backends: persistent, ptrace, forkserver, spawn."""
        f = self.f
        if f._persistent_runner:
            rc, err = self._run_persistent(data)
            if f._perf_counters:
                f._last_perf_deltas = f._perf_counters.read_and_reset()
                self._spend_faults(f._last_perf_deltas.get("page_faults", 0))
            return rc, err

        if f.ptrace_cov:
            return self._run_target_ptrace(data)

        if f._forkserver and f._forkserver._ready:
            # No bitmap is copied back: the loader's exec'd child inherited
            # __AFL_SHM_ID and the shim's constructor attached to *this*
            # segment, so it wrote its edges here directly. Reset for the
            # same reason the spawn path below does — is_new_coverage_with_edges()
            # must see this execution only.
            if shm:
                shm.reset_edge_map()
            rc, err = f._forkserver.run_one(data)
            if f._perf_counters:
                f._last_perf_deltas = f._perf_counters.read_and_reset()
            return rc, err

        return self._run_spawn(data, shm)

    def _run_persistent(self, data: bytes) -> tuple[int, str]:
        """One input on the persistent target, restarting a dead one.

        The target can die between inputs (crash, exit, timeout) or between
        the liveness check and the run: either way this input still runs,
        once, on a fresh target.
        """
        pr = self.f._persistent_runner
        if not pr.alive:
            pr.restart()

        rc, err = pr.run_one(data)
        if rc == _NOT_RUN and not pr.alive and pr.restart():
            rc, err = pr.run_one(data)
        return rc, err

    def _spend_faults(self, faults: int) -> None:
        """Restart the persistent target once it faulted in its budget.

        A leaking loop faults in fresh heap every iteration; a restart hands
        the memory back before the OOM killer or the RSS limit does.
        """
        f = self.f
        if not f._fault_budget.spend(faults):
            return

        print("[*] Persistent: page-fault budget spent (leak?), restarting target")
        f._fault_budget.reset()
        f._persistent_runner.restart()

    def _run_spawn(self, data: bytes, shm) -> tuple[int, str]:
        """Fresh-process execution: reset maps, build env, spawn via stdin/file/fast path."""
        f = self.f
        if shm:
            shm.reset_edge_map()
        # The decoder carries a reference IP across reads; leaving it set
        # would let the previous execution's IP complete a compressed IP in
        # this one, inventing a block that was never reached.
        if f.pt_cov:
            f.pt_cov.reset_edge_map()
        if f.branch_cov:
            f.branch_cov.reset_edge_map()

        env = self._spawn_env(shm)

        # Fast path: posix_spawn + temp file (no threads, no watchdog)
        if not f.file_mode and not f._cmplog:
            return self._run_fast(data, env)

        if f.file_mode:
            return self._run_file(data, env)
        return self._run_stdin(data, env)

    def _spawn_env(self, shm) -> dict:
        """Child environment: AFL map size, SHM id, cmplog variables."""
        f = self.f
        env = environ_copy()
        if f.use_coverage:
            env["AFL_MAP_SIZE"] = str(f.map_size)
        if shm:
            env["__AFL_SHM_ID"] = shm.env_id
        if f._cmplog:
            env = f._cmplog.setup_env(env)
        return env

    def _run_fast(self, data: bytes, env: dict) -> tuple[int, str]:
        """posix_spawn + temp file; no threads, no watchdog."""
        f = self.f
        rc, stderr, pid = run_target_fast(
            f.target,
            data,
            env=env,
            perf_counters=f._perf_counters,
            pt_session=f._pt_session,
            lbr_session=f._lbr_session,
            timeout=f.timeout,
        )
        f._last_child_pid = pid
        if f._perf_counters:
            f._last_perf_deltas = f._perf_counters.read_and_reset()
        if f._pt_session:
            f._pt_session.drain()
        if f._lbr_session:
            f._lbr_session.drain()
        return rc, stderr

    def _run_file(self, data: bytes, env: dict) -> tuple[int, str]:
        """Spawn with the input passed as a file argument."""
        f = self.f
        rc, stderr, pid = run_target_file(
            f.target,
            data,
            f.timeout,
            str(f._tmp_dir),
            f.target_args,
            env=env,
            perf_counters=f._perf_counters,
            pt_session=f._pt_session,
            lbr_session=f._lbr_session,
            input_file=f._input_file,
        )
        f._last_child_pid = pid
        if f._perf_counters:
            f._last_perf_deltas = f._perf_counters.read_and_reset()
        if f._pt_session:
            f._pt_session.drain()
        if f._lbr_session:
            f._lbr_session.drain()
        return rc, stderr

    def _run_stdin(self, data: bytes, env: dict) -> tuple[int, str]:
        """Spawn with the input piped on stdin."""
        f = self.f
        rc, stderr, pid = run_target_stdin(
            f.target,
            data,
            f.timeout,
            env=env,
            perf_counters=f._perf_counters,
            pt_session=f._pt_session,
            lbr_session=f._lbr_session,
        )
        f._last_child_pid = pid
        if f._perf_counters:
            f._last_perf_deltas = f._perf_counters.read_and_reset()
        if f._pt_session:
            f._pt_session.drain()
        if f._lbr_session:
            f._lbr_session.drain()
        return rc, stderr

    def _ptrace_handle_breakpoint(self, pid: int, libc, cov: PtraceCoverage, regs_buf) -> bool:
        if not cov._is_x86_64:
            log.warning("ptrace coverage requires x86_64")
            return False
        libc.ptrace(PTRACE_GETREGS, pid, None, regs_buf)
        rip = struct.unpack_from("<Q", bytes(regs_buf), 128)[0]
        bp_addr = rip - 1

        if bp_addr not in cov.original_bytes:
            libc.ptrace(PTRACE_CONT, pid, None, None)
            return True

        orig = cov.original_bytes[bp_addr]
        val = cov._read_memory(pid, bp_addr)
        cov._write_memory(pid, bp_addr, (val & ~0xFF) | orig)
        del cov.original_bytes[bp_addr]

        # x86-64 user_regs_struct offsets: rbp@32, rip@128, rsp@152
        # (128+48 would be gs_base, which is 0 for the main thread and
        # previously made this check always-false, skipping every
        # breakpoint's first instruction).
        rsp = struct.unpack_from("<Q", bytes(regs_buf), 152)[0]
        if rsp > 0x1000:
            cov._stack_initialized = True
            cov.record_edge(bp_addr)
            cov.discover_new_bbs(pid, bp_addr)
            regs_buf2 = (ctypes.c_char * (27 * 8))()
            libc.ptrace(PTRACE_GETREGS, pid, None, regs_buf2)
            regs = bytearray(regs_buf2)
            struct.pack_into("<Q", regs, 128, bp_addr)
            libc.ptrace(PTRACE_SETREGS, pid, None, bytes(regs))
        libc.ptrace(PTRACE_CONT, pid, None, None)
        return True

    def _run_target_ptrace(self, data: bytes) -> tuple[int, str]:
        """Traced run; the tracee's stderr tail is returned with the result.

        stderr goes to a file, not a pipe: nothing drains a pipe while the
        loop waits on ptrace stops, so a long report would block the tracee.
        """
        with tempfile.TemporaryFile() as err:
            rc, msg = self._ptrace_run(data, err.fileno())
            if self.f._perf_counters:
                self.f._last_perf_deltas = self.f._perf_counters.read_and_reset()
            size = os.fstat(err.fileno()).st_size
            err.seek(max(0, size - _PTRACE_STDERR_CAP))
            stderr = err.read().decode(errors="replace")
        return rc, stderr + msg

    @tla.entry()
    def _ptrace_run(self, data: bytes, err_fd: int) -> tuple[int, str]:
        f = self.f
        cov = f.ptrace_cov
        cov.reset_edge_map()
        # Reset per-run crash state so stale values never leak into later
        # iterations' metadata (save_crash runs after run_target in fuzz_one).
        f._last_fault_addr = None
        f._last_regs = {}
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.ptrace.argtypes = [
            ctypes.c_long,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        libc.ptrace.restype = ctypes.c_long

        stdin_r, stdin_w = os.pipe()
        writer = None
        try:
            pid = os.fork()
        except OSError as e:  # EAGAIN/ENOMEM: a failed run, not a fuzzer crash
            os.close(stdin_r)
            os.close(stdin_w)
            return _NOT_RUN, str(e)
        f._last_child_pid = pid
        if pid == 0:
            self._ptrace_child(stdin_r, stdin_w, libc, f.target, err_fd)

        os.close(stdin_r)
        writer = threading.Thread(target=_write_and_close, args=(stdin_w, data))
        writer.start()

        try:
            early = self._ptrace_first_stop(pid, libc)
            if early is not None:
                return early

            # Stopped right after exec: the counters see the whole run.
            if f._perf_counters:
                f._perf_counters.open_for_pid(pid)

            cov.install_breakpoints(pid)
            libc.ptrace(PTRACE_CONT, pid, None, None)

            deadline = time.time() + f.timeout
            return self._ptrace_trace(pid, libc, cov, deadline)

        except ChildProcessError:
            return -2, ""
        except Exception as e:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except Exception:
                log.debug("Failed to kill orphan pid %d", pid, exc_info=True)
            return -2, str(e)
        finally:
            if writer is not None:
                writer.join(timeout=f.timeout)

    @staticmethod
    @tla.opaque("None")  # child side of the fork: never returns
    def _ptrace_child(stdin_r: int, stdin_w: int, libc, target: str, err_fd: int) -> None:
        """Forked child: wire stdin, stderr to *err_fd*, silence stdout, PTRACE_TRACEME, exec.

        Never returns.
        """
        # Everything here runs in the forked child, which shares the
        # parent's entire Python stack (pytest included). If execv
        # raises without being caught, the exception unwinds back into
        # that inherited stack instead of exiting — the child then keeps
        # running as a second, orphaned copy of the parent process.
        # os._exit() must be unconditionally reached on any failure here.
        try:
            # A collection here copies the whole heap (> 1 s on a big one, past
            # _INITIAL_STOP_TIMEOUT) and runs the parent's finalizers.
            gc.disable()
            os.setsid()
            os.dup2(stdin_r, 0)
            os.close(stdin_r)
            os.close(stdin_w)
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.dup2(err_fd, 2)
            os.close(devnull)
            ld_preload = os.environ.get("LD_PRELOAD", "")
            if ld_preload:
                cleaned = [p for p in ld_preload.split(":") if "ksm_preload" not in p]
                if cleaned:
                    os.environ["LD_PRELOAD"] = ":".join(cleaned)
                else:
                    os.environ.pop("LD_PRELOAD", None)
            libc.ptrace(PTRACE_TRACEME, 0, None, None)
            signal.signal(signal.SIGTRAP, signal.SIG_IGN)
            os.execv(target, [target])
        except BaseException:
            os._exit(127)
        os._exit(127)

    def _ptrace_first_stop(self, pid: int, libc) -> tuple[int, str] | None:
        """Wait (bounded) for the post-exec SIGTRAP stop; a result tuple if the run ended."""
        f = self.f
        # Bounded wait for the initial ptrace stop. A blocking waitpid()
        # here can hang forever: os.fork() clones only the calling thread,
        # so if another thread (e.g. a prior run's _write_and_close writer)
        # holds the malloc or dynamic-loader lock at fork time, the child
        # can deadlock before reaching execv and never deliver SIGTRAP.
        # Poll against a deadline instead and treat expiry as a killed run.
        # (Deeper fix: posix_spawn / a pre-forked server so we never fork
        # from a multi-threaded process at all.)
        #
        # Bound this wait *separately* from the run loop below, which
        # starts its own full f.timeout. Charging f.timeout twice makes
        # the worst case per exec 2x the configured budget. Reaching the
        # first ptrace stop is fork+execv only — milliseconds — so a
        # one-second ceiling closes the hang without costing throughput
        # on a slow or overloaded box.
        initial_deadline = time.time() + min(f.timeout, _INITIAL_STOP_TIMEOUT)
        status = None
        while True:
            waited, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
            if waited != 0:
                break
            if time.time() >= initial_deadline:
                with contextlib.suppress(ProcessLookupError, ChildProcessError):
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                return -2, "exec timeout"
            time.sleep(0.0005)  # same poll interval as the loop below
        if os.WIFSTOPPED(status) and os.WSTOPSIG(status) == signal.SIGTRAP:
            return None
        if os.WIFSTOPPED(status):
            sig = os.WSTOPSIG(status)
            _capture_crash_state(pid, libc, f)
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return -sig, ""
        if os.WIFSIGNALED(status):
            return signal_rc(os.WTERMSIG(status)), ""
        if os.WIFEXITED(status):
            return os.WEXITSTATUS(status), ""
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        return -2, "exec failed"

    def _ptrace_trace(self, pid: int, libc, cov: PtraceCoverage, deadline: float):
        """Run the traced child to exit, crash or *deadline*; returns (rc, err)."""
        f = self.f
        last_action = None
        last_sig = 0
        returncode = 0
        child_reaped = False
        # Deadline expiry is tracked explicitly rather than inferred
        # after the fact. `status` holds the LAST CONSUMED event, which
        # on expiry is whatever stop the tracee was last seen in -- so
        # the post-loop reconstruction below read a timeout as a crash:
        # with >=1 breakpoint handled, the stale SIGTRAP stop yielded
        # rc -5 ("crash signal 5"); with none, the SIGKILL path yielded
        # rc -9. `is_timeout` tests rc == -1, so it could never fire in
        # ptrace mode, and every slow input landed in crashes/ and took
        # a slot in signature dedup.
        timed_out = False
        status = 0
        while True:
            if time.time() >= deadline:
                timed_out = True
                break
            waited, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
            # Check the PID, not just status: waitpid returns (0, 0) for
            # "no event" but (pid, 0) for a clean exit with rc=0 — both
            # have status == 0. Discarding the pid made every clean exit
            # look like "no event", then the next poll hit ECHILD and the
            # run was misreported as -2 ("exec failed").
            if waited == 0:
                time.sleep(0.0005)
                continue

            if os.WIFEXITED(status):
                returncode = os.WEXITSTATUS(status)
                child_reaped = True
                break
            if os.WIFSIGNALED(status):
                returncode = signal_rc(os.WTERMSIG(status))
                child_reaped = True
                break

            if not os.WIFSTOPPED(status):
                continue
            sig = os.WSTOPSIG(status)
            if sig != signal.SIGTRAP and sig not in _FATAL_STOP_SIGNALS:
                libc.ptrace(PTRACE_CONT, pid, None, ctypes.c_void_p(sig))
                continue

            last_sig = sig
            if sig != signal.SIGTRAP:
                # Fatal-signal stop (SIGSEGV/SIGBUS/...): capture the
                # faulting address + registers before the tracee is
                # reaped, since si_addr is unrecoverable after death.
                _capture_crash_state(pid, libc, f)
                break
            regs_buf = (ctypes.c_char * (27 * 8))()
            if not self._ptrace_handle_breakpoint(pid, libc, cov, regs_buf):
                break
            last_action = "cont"

        if timed_out:
            return _ptrace_report_timeout(pid)

        return self._ptrace_settle(
            pid, libc, deadline, status, returncode, child_reaped, last_action, last_sig
        )

    def _ptrace_settle(
        self,
        pid: int,
        libc,
        deadline: float,
        status: int,
        returncode: int,
        child_reaped: bool,
        last_action: str | None,
        last_sig: int,
    ) -> tuple[int, str]:
        """Reap or kill the tracee after the loop and derive the final return code."""
        f = self.f
        killed = False
        if child_reaped:
            pass
        elif last_action == "cont" and last_sig == signal.SIGTRAP:
            waited, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
            # Still running: (0, 0) would read as WIFEXITED below. Kill and reap.
            if waited == 0:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                return _NOT_RUN, ""
            if os.WIFSTOPPED(status):
                libc.ptrace(PTRACE_CONT, pid, None, None)
                # Bounded, not blocking. The tracee was just resumed with
                # a blind PTRACE_CONT after its breakpoint handler failed;
                # it may never stop again. `os.waitpid(pid, 0)` here hung
                # the fuzzer indefinitely on such a target, past a
                # deadline that had already been checked -- and swallowed
                # any fatal signal delivered while it blocked.
                status = _ptrace_wait_until(pid, deadline)
                if status is None:
                    return _ptrace_report_timeout(pid)
            else:
                if os.WIFSIGNALED(status):
                    returncode = signal_rc(os.WTERMSIG(status))
                elif os.WIFEXITED(status):
                    returncode = os.WEXITSTATUS(status)
        else:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            killed = True

        if returncode == 0 and not child_reaped:
            if os.WIFSIGNALED(status):
                returncode = signal_rc(os.WTERMSIG(status))
            elif os.WIFEXITED(status):
                returncode = os.WEXITSTATUS(status)
            elif os.WIFSTOPPED(status):
                returncode = -os.WSTOPSIG(status)
                # Already reaped above: a second SIGKILL could hit a reused pid.
                if not killed:
                    _capture_crash_state(pid, libc, f)
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
        return returncode, ""

    def _run_triage_ptrace(self, data: bytes) -> tuple[int, str]:
        """Re-run *data* through a ptrace-attached loader script for crash triage.

        The ptrace runner execs the target binary, which is useless for .so
        targets — direct_lite crashes happen inside the fuzzer process with no
        fault info. This spawns the subprocess loader script self-traced
        (PTRACE_TRACEME), so a fatal signal stops the tracee before delivery
        and _capture_crash_state() can read si_addr + registers. Best-effort:
        if ptrace is blocked the script runs untraced and capture is skipped.
        """
        f = self.f
        runner = f._inprocess_runner
        f._last_fault_addr = None
        f._last_regs = {}
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.ptrace.argtypes = [
            ctypes.c_long,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        libc.ptrace.restype = ctypes.c_long

        # direct_lite never creates a loader script — write one on demand.
        if runner._loader_path is None:
            from fuzzer_tool.adapters.inprocess import _LOADER_SCRIPT

            fd, path = tempfile.mkstemp(suffix=".py", prefix="fuzz_loader_")
            with os.fdopen(fd, "w") as fh:
                fh.write(_LOADER_SCRIPT)
            runner._loader_path = path

        # No cmplog: a whole interpreter's comparisons would land in the
        # next execution's vector. __AFL_* stays for the crash record.
        env = detached_env(CMPLOG_PREFIXES)
        env["_PTRACE_TRACEME"] = "1"
        env["_TIMEOUT"] = str(int(f.timeout))
        proc = subprocess.Popen(
            [sys.executable, runner._loader_path, f.target, runner.function_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            proc.stdin.write(data)
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

        pid = proc.pid
        deadline = time.time() + f.timeout
        returncode = 0
        reaped = False
        try:
            while time.time() < deadline:
                waited, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
                if waited == 0:
                    time.sleep(0.0005)
                    continue
                if os.WIFEXITED(status):
                    returncode = os.WEXITSTATUS(status)
                    reaped = True
                    break
                if os.WIFSIGNALED(status):
                    returncode = signal_rc(os.WTERMSIG(status))
                    reaped = True
                    break
                if os.WIFSTOPPED(status):
                    sig = os.WSTOPSIG(status)
                    if sig == signal.SIGTRAP:
                        # No exec happens after TRACEME — defensive only.
                        libc.ptrace(PTRACE_CONT, pid, None, None)
                        continue
                    _capture_crash_state(pid, libc, f)
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
                    return -sig, ""
            if not reaped:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                return -1, "timeout"
        except ChildProcessError:
            # Fall through: the finally below reads stderr, and a sanitizer
            # report printed before the child vanished must not be dropped.
            returncode = -2
        finally:
            stderr = b""
            try:
                if proc.stderr:
                    stderr = proc.stderr.read()
            except OSError:
                pass
            with contextlib.suppress(Exception):
                proc.wait(timeout=1)
        return returncode, stderr.decode(errors="replace")

    def verify_kernel_crash(self, child_pid: int | None) -> bool:
        return False

    def _check_python_crashes(self):
        pass

    def is_interesting(self, returncode: int, stderr: str) -> bool:
        f = self.f
        if returncode in SIGNAL_CRASH_CODES or returncode in f.extra_crash_codes:
            return True
        # -1 (timeout) and -2 (infrastructure failure) are adapter sentinels,
        # never target behavior; every other negative code is a fatal signal.
        if returncode < 0 and returncode not in (-1, -2):
            return True
        # A clean or timed-out exit counts only with a real report header,
        # not a log line that mentions ASAN.
        if returncode in (-1, 0) and "Sanitizer" in stderr:
            report = SanitizerReport.parse(stderr)
            if report and report.is_valid():
                return True
        if shim_fatal_signal(stderr) is not None:
            return True
        return stderr_crash_marker(returncode, stderr) is not None

    def is_crash(self, returncode: int, stderr: str) -> bool:
        f = self.f
        f.last_report = None

        # Parsed before the sentinel checks: a report that reached stderr
        # before the deadline is a crash, not a hang (a masked crash whose
        # wrapper outlived the deadline -- Chalmers "Escaping the Fuzz"
        # §5.3.1 saw these as AFL hangs), and one that reached stderr before
        # an infrastructure failure (-2) is a crash, not noise.
        report = SanitizerReport.parse(stderr) if stderr else None
        if report and report.is_valid():
            f.last_report = report
            return True

        # The shim saw a fatal signal and chained to the target's own
        # handler, which may have exited 0 or 1 (blind to every check below).
        if shim_fatal_signal(stderr) is not None:
            return True

        if returncode in (-1, -2):
            return False

        if returncode in SIGNAL_CRASH_CODES or returncode in f.extra_crash_codes:
            return True
        if returncode < 0:
            return True
        return stderr_crash_marker(returncode, stderr) is not None
