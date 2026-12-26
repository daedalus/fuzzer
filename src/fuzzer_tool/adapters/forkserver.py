"""Forkserver adapter — manages the compiled fuzz_loader binary.

The fuzz_loader (fuzz_loader.c) provides a persistent C process that
handles target execution with minimal overhead:

  - .so targets: dlopen + direct call with sigsetjmp timeout (zero fork)
  - executables: fork+exec per iteration with SIGALRM timeout

This adapter manages the fuzz_loader process lifecycle and communicates
via its stdin/stdout binary protocol.

Coverage does not travel over that protocol. The loader is spawned with
``__AFL_SHM_ID`` / ``AFL_MAP_SIZE`` in its environment, every exec'd child
inherits them, and ``afl_shim.c``'s constructor attaches to the segment on
its own — so the target writes edges directly into the fuzzer's SHM. The
caller resets the map before ``run_one`` and reads it after.

Protocol:
  Init:   "INIT <target> <func> <input_file> <timeout>\n" ->  "READY <mode>\n"
  Run:    "RUN <len>\n<data>"                             ->  "RC <rc> <err_len>\n<err>"
  Quit:   "QUIT\n"
"""

import contextlib
import logging
import math
import os
import signal
import subprocess
import threading
import time

from fuzzer_tool.adapters.memfd_input import MemfdInput
from fuzzer_tool.adapters.persistent_subprocess import _close_streams
from fuzzer_tool.adapters.pipe_reader import PipeReader
from fuzzer_tool.adapters.process import _clean_env
from fuzzer_tool.adapters.respawn_backoff import NO_BACKOFF, Failure
from fuzzer_tool.core import tla
from fuzzer_tool.core.elf import AflMode, ByteOrder, byte_order, detect_afl_modes

log = logging.getLogger(__name__)

_FUZZ_LOADER_BIN = os.path.join(os.path.dirname(__file__), "fuzz_loader")

# fuzz_loader.c MAX_ARGS / MAX_LINE: one "ARG <value>\n" line per entry.
_MAX_ARGS = 64
_MAX_ARG_LEN = 4096 - len("ARG ") - 1
FILE_PLACEHOLDER = "{file}"


def _check_argv(argv: list[str]) -> None:
    """Reject what the line protocol cannot carry, before any process starts."""
    if len(argv) > _MAX_ARGS:
        raise ValueError(f"forkserver argv: {len(argv)} entries, max {_MAX_ARGS}")
    for arg in argv:
        if "\n" in arg or len(arg.encode()) > _MAX_ARG_LEN:
            raise ValueError(f"forkserver argv entry not sendable: {arg!r}")


def _parse_echo(parts: list[str]) -> float | None:
    """Finite seconds from a ``TIMEOUT_OK <s>`` reply, else None (bad reply)."""
    if len(parts) < 2 or parts[0] != "TIMEOUT_OK":
        return None
    try:
        seconds = float(parts[1])
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) else None


def _drain_stream(stream, sink: list) -> None:
    """Copy decoded lines from *stream* into *sink* until it closes.

    Module-level, and taking only the stream and the list, so that the
    stderr-drain thread holds no reference to the ForkserverRunner that
    started it. See the comment in ForkserverRunner.start(): a bound method
    here kept every un-stopped runner permanently reachable.
    """
    try:
        for line in stream:
            text = line.decode(errors="replace").rstrip()
            if text:
                sink.append(text)
                if len(sink) > STDERR_LINES_MAX:
                    del sink[:50]
    except (ValueError, OSError):
        pass


def _kill_loader(proc: subprocess.Popen) -> None:
    """SIGKILL the loader's process group (its target children too) and reap it.

    The loader leads its own session (start_new_session), so its pid is its
    group id. The wait is bounded: a process stuck in the kernel is left
    behind with a warning rather than blocking the fuzz loop.
    """
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()
    try:
        proc.wait(timeout=_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log.warning("Forkserver: loader %d not reaped after SIGKILL", proc.pid)


# ── Memory bounds ────────────────────────────────────────────────────
STDERR_LINES_MAX = 100  # max stderr lines retained from child processes

# Seconds allowed on top of the per-exec timeout before the loader process
# itself is presumed hung. The loader arms an interval timer at the exact
# (possibly fractional) timeout; this covers reaping the child and draining
# its stderr afterwards. It stays a flat second rather than scaling with the
# timeout, because the work it covers is process teardown, whose cost does
# not shrink just because the target got a tighter deadline.
_LOADER_GRACE = 1.0

# Seconds start() waits for READY. The loader answers only after dlopen or
# the target's forkserver handshake, which takes seconds on large ASAN
# targets; past this it is presumed wedged (a target constructor that never
# returns) and killed, instead of blocking the fuzzer forever on a restart.
_START_DEADLINE = 120.0

# Seconds _abandon() waits to reap a SIGKILLed loader. One stuck in an
# uninterruptible kernel wait is left to the kernel rather than blocking
# the fuzz loop on a restart.
_REAP_TIMEOUT_S = 5.0


# Env each opted-in mode needs: read by afl_shim.c in the forkserver child,
# except __AFL_SHM_FUZZ, which tells fuzz_loader.c to create the segment.
_MODE_ENV = {
    AflMode.PERSISTENT: "__AFL_PERSISTENT",
    AflMode.DEFERRED: "__AFL_DEFER_FORKSRV",
    AflMode.SHM_TESTCASE: "__AFL_SHM_FUZZ",
}


def mode_env(target: str) -> dict[str, str]:
    """Loader env for the forkserver modes *target*'s harness opted into."""
    return {_MODE_ENV[mode]: "1" for mode in detect_afl_modes(target)}


def _loader_for(target: str) -> str | None:
    """Path to the loader, or None when it cannot run *target*.

    The shim's pid and wait-status words are in guest order; the loader reads
    host order, so a big-endian target's crash would decode as exit 0.
    """
    if byte_order(target) is ByteOrder.BIG:
        log.info("Forkserver: %s is big-endian, not supported", target)
        return None
    return _ensure_compiled()


def _ensure_compiled() -> str | None:
    """Return path to compiled fuzz_loader, rebuilding it if stale, else None.

    The binary is gitignored, so it survives every checkout, pull and bisect
    while ``fuzz_loader.c`` around it changes. Returning it on existence alone
    meant an edit to the source was silently ignored for the life of the
    working tree: the loader kept speaking whatever protocol it was built with
    and the only symptom was tests failing against assertions the current
    source satisfies.

    Rebuild whenever the source is newer than the binary. mtime rather than a
    content hash because the source is the only input and a stale-by-seconds
    rebuild costs a fraction of a second.
    """
    c_source = _FUZZ_LOADER_BIN + ".c"
    if os.path.isfile(_FUZZ_LOADER_BIN) and os.access(_FUZZ_LOADER_BIN, os.X_OK):
        try:
            if os.path.getmtime(_FUZZ_LOADER_BIN) >= os.path.getmtime(c_source):
                return _FUZZ_LOADER_BIN
            log.info("fuzz_loader is older than its source, rebuilding")
        except OSError:
            # Source gone (installed wheel, stripped tree): the binary we have
            # is the only one there will be.
            return _FUZZ_LOADER_BIN
    if not os.path.isfile(c_source):
        return None
    # clang first, gcc only as a fallback — same preference order as
    # tools/build_targets.sh, so the loader and the targets it runs are
    # built by the same toolchain wherever clang exists.
    for cc in ("clang", "gcc"):
        try:
            subprocess.run(
                [cc, "-O2", "-o", _FUZZ_LOADER_BIN, c_source, "-ldl"],
                check=True,
                capture_output=True,
                timeout=30,
            )
            return _FUZZ_LOADER_BIN
        except Exception as e:
            log.debug("Failed to compile fuzz_loader with %s: %s", cc, e)
    log.warning("Failed to compile fuzz_loader (tried clang, gcc)")
    return None


# TLA+ model boundary: python tools/tla_extract.py forkserver --check
@tla.machine(
    state={
        "_ready": tla.Kind.BOOL,
        "_restarting": tla.Kind.BOOL,
        "_stopped": tla.Kind.BOOL,
        "_respawn_owed": tla.Kind.BOOL,
        "_proc": tla.Kind.PROC,
        "_reader": tla.Kind.READER,
    },
    invariants={
        "NoStuckRestart": "not self._restarting",
        "LiveLoaderReady": "self._proc is None or self._proc.poll() is not None or self._ready",
        # stop() is final until start(): no respawn brings a loader back
        "NoSpawnAfterStop": "not self._stopped or self._proc is None",
    },
    model={
        "subprocess.Popen": tla.Op.SPAWN,
        "PipeReader": tla.Op.READER,
        "_close_streams": tla.Op.CLOSE_STREAMS,
        "_loader_for": tla.Op.MAYBE,
        "os.killpg": tla.Op.KILLPG,
    },
    ignore=(
        "log.",
        "time.monotonic",
        "_check_argv",
        "_parse_echo",
        "_clean_env",
        "MemfdInput",
        "threading.Thread",
        "self._backoff.",
        "self._perf_counters.",
        "self._stderr_thread.",
        "self._memfd.",
    ),
    replies={"INIT": "READY", "RUN": "RC", "TIMEOUT": "TIMEOUT_OK"},
)
class ForkserverRunner:
    """Run targets via the compiled C fuzz_loader binary.

    Launches fuzz_loader once and keeps it alive across iterations.
    For .so targets, this gives zero-fork persistent execution.
    For executables, each iteration still forks+execs but avoids
    the Python subprocess wrapper overhead.
    """

    def __init__(
        self,
        target: str,
        function_name: str = "LLVMFuzzerTestOneInput",
        timeout: float = 5.0,
        env: dict[str, str] | None = None,
        perf_counters=None,
        argv: list[str] | None = None,
        input_file: MemfdInput | None = None,
        start_timeout: float | None = None,
        base_env: dict[str, str] | None = None,
    ):
        """*argv*: target arguments, ``{file}`` -> the input path (``-F`` mode).

        None keeps ``<target> <input>`` with stdin from the same file.
        *input_file*: the caller's memfd, staged into per exec instead of one
        of our own, so ``$FUZZ_INPUT_PATH`` names what the target reads.
        *start_timeout*: seconds to wait for READY; None is ``_START_DEADLINE``
        (a target whose dlopen or handshake takes longer needs more).
        *base_env*: environment under *env*; None is os.environ at each start.
        """
        self._start_timeout = start_timeout
        self._base_env = base_env
        self._shared_input = input_file
        self._argv = argv
        self.target = target
        # Attached to the loader before INIT, inherited by every child it
        # forks: an exited child's counts fold into the loader's counters.
        self._perf_counters = perf_counters
        self.function_name = function_name
        self.timeout = timeout
        # Environment overlaid on os.environ when the loader is spawned.
        # Carries __AFL_SHM_ID / AFL_MAP_SIZE: every exec'd child inherits
        # them, which is how the target finds the fuzzer's coverage map.
        self.env_overrides: dict[str, str] = dict(env or {})
        self._proc: subprocess.Popen | None = None
        self._ready = False
        # Set from the loader's READY line by start(); see start().
        self.exec_mode: str = ""
        # Capability tokens trailing the mode on the READY line. Empty for
        # a loader built before they existed, which is exactly what
        # set_timeout() needs to know.
        self.capabilities: frozenset[str] = frozenset()
        self._last_stderr: str = ""
        self._input_file: str | None = None
        self._memfd: MemfdInput | None = None
        self._restarting = False
        # stop() was called: no respawn may start a loader nobody tracks.
        self._stopped = False
        # A loader was abandoned mid-call (or its respawn failed): the next
        # run_one starts one, outside the call whose coverage map is live.
        self._respawn_owed = False
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._reader: PipeReader | None = None
        # --respawn-backoff pacing; the null object restarts at once.
        self._backoff = NO_BACKOFF
        # Last: __del__ -> stop() needs every attribute above when this raises.
        if argv is not None:
            _check_argv(argv)

    @tla.entry(tla.Phase.SETUP)
    def start(self) -> bool:
        self._stopped = False
        if self._proc and self._proc.poll() is None:
            return True

        loader_bin = _loader_for(self.target)
        if loader_bin is None:
            log.warning("fuzz_loader binary not available")
            return False

        # Memory-backed input: the loader rewrites it per exec, no disk I/O.
        if self._input_file is None:
            if self._shared_input is None:
                self._memfd = MemfdInput()
            self._input_file = (self._shared_input or self._memfd).path

        # Same env treatment run_target_fast() gives its children: merge the
        # caller's overrides over os.environ, then strip the LD_PRELOAD
        # entries that break sanitizer targets.
        base = os.environ if self._base_env is None else self._base_env
        env = _clean_env({**base, **self.env_overrides})
        if "AFL_MAP_SIZE" not in env:
            env["AFL_MAP_SIZE"] = "8192"

        try:
            self._proc = subprocess.Popen(
                [loader_bin],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                # Own process group: _abandon() reaps the target children too.
                start_new_session=True,
            )
        except OSError as exc:
            # EAGAIN/ENOMEM on a restart must not escape run_one into the fuzz loop.
            log.warning("Forkserver: cannot spawn loader: %s", exc)
            return False
        self._reader = PipeReader(self._proc.stdout.fileno())
        if self._perf_counters is not None:
            self._perf_counters.open_for_pid(self._proc.pid)

        # Drain stderr in background.
        #
        # The thread must NOT hold a strong reference to `self`. It used to
        # (target=self._drain_stderr, a bound method), and that reference is
        # self-sustaining: the thread blocks reading the child's stderr until
        # the child exits, the child only exits when stop() sends QUIT, and
        # stop() only runs from __del__, which cannot run while the thread
        # holds the runner alive. Nothing ever broke the loop, so every
        # runner that was not explicitly stopped leaked a blocked thread, an
        # orphaned fuzz_loader, its target child, and a SHM segment pinned in
        # `dest` state until it detached. Measured before this change: two
        # test files left 98 live runners, and gc.collect() freed none of
        # them, because they were not garbage -- they were reachable from the
        # thread. A full suite run peaked at ~185 orphaned processes.
        #
        # A plain list plus the stream is all the thread actually needs. The
        # list stays shared, so _stderr_lines still fills as before, and the
        # thread now dies of natural causes when stop() closes the pipe.
        self._stderr_lines = []
        self._stderr_thread = threading.Thread(
            target=_drain_stream,
            args=(self._proc.stderr, self._stderr_lines),
            daemon=True,
        )
        self._stderr_thread.start()

        # %.6f, not int(): int(0.04) is 0, and the loader's `<= 0` fallback
        # then substituted 5s -- so asking for a tighter timeout silently
        # produced a 125x looser one. The loader parses this with strtod.
        init = f"INIT {self.target} {self.function_name} {self._input_file} {self.timeout:.6f}\n"
        args = "".join(
            f"ARG {a.replace(FILE_PLACEHOLDER, self._input_file)}\n" for a in self._argv or ()
        )
        try:
            self._proc.stdin.write((args + init).encode())
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            log.warning("Forkserver: failed to send INIT")
            self._abandon()
            return False

        if self._handshake():
            return True

        self._abandon()
        return False

    def _handshake(self) -> bool:
        """Read READY within the start timeout; False leaves the loader to the caller."""
        limit = _START_DEADLINE if self._start_timeout is None else self._start_timeout
        try:
            resp = self._reader.readline(time.monotonic() + limit)
        except OSError as exc:
            log.warning("Forkserver: reading READY failed: %s", exc)
            return False
        if resp is None:
            log.warning("Forkserver: no READY within %.0fs", limit)
            return False

        parts = resp.decode(errors="replace").strip().split()
        if not parts or parts[0] != "READY":
            log.warning("Forkserver failed to start: %r", resp)
            return False

        self._ready = True
        # "forkserver" | "exec" | "dlopen"; "" from a loader built before
        # the suffix existed. Only ever informational -- the protocol is
        # identical in every mode, so nothing branches on it.
        self.exec_mode = parts[1] if len(parts) > 1 else ""
        self.capabilities = frozenset(parts[2:])
        if self._argv is not None and "argv" not in self.capabilities:
            log.warning("Forkserver: loader ignores ARG lines, cannot pass argv")
            return False

        self._backoff.started()
        log.info(
            "Forkserver started: %s (mode=%s, caps=%s)",
            self.target,
            self.exec_mode or "?",
            ",".join(sorted(self.capabilities)) or "-",
        )
        return True

    def _respawn(self) -> bool:
        """Replace the loader, paced by --respawn-backoff like _restart_retry.

        Never after stop(); a failed start leaves the respawn owed to run_one.
        """
        self._abandon()
        self._backoff.failed(Failure.DEATH)
        if self._stopped:
            return False
        if self.start():
            self._respawn_owed = False
            return True
        self._owe_respawn()
        return False

    def _owe_respawn(self) -> None:
        """Leave the respawn to the next run_one.

        ``_ready`` stays set: runner.py only calls run_one while it holds,
        so clearing it would strand the runner on spawn for good.
        """
        self._respawn_owed = True
        self._ready = True

    def _abandon(self) -> None:
        """Kill and reap the loader, dropping any reply it still owes.

        A failed handshake or an unanswered command leaves the loader in an
        unknown protocol state: keeping it either leaks a live process or
        lets a late reply answer the next request.
        """
        proc = self._proc
        self._proc = None
        self._ready = False
        if proc is None:
            return

        _kill_loader(proc)
        _close_streams(proc)

    def attach_backoff(self, backoff) -> None:
        """Pace this loader's restarts (--respawn-backoff)."""
        self._backoff = backoff
        backoff.started()

    @property
    def input_path(self) -> str | None:
        """Path the target reads the input from (memfd), None before start()."""
        return self._input_file

    def _drain_stderr(self):
        """Kept for callers/tests that invoke it directly.

        Not used as a thread target any more -- see start(); a bound method
        there pinned the runner and defeated __del__.
        """
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        _drain_stream(proc.stderr, self._stderr_lines)

    @tla.entry(requires="self._ready")  # runner.py gates on _ready
    def run_one(self, data: bytes) -> tuple[int, str]:
        """Run *data* once, returning ``(returncode, stderr)``.

        Coverage is not returned: the target wrote it straight into the SHM
        segment named by ``__AFL_SHM_ID``, which the caller reads directly.
        The child's stderr *is* returned, because sanitizer reports are the
        only crash signal for an ASAN build that exits 1 (see
        ``ExecutionRunner.is_crash``).
        """
        if not self._ready or not self._proc:
            if self._respawn_owed and not self._stopped:
                return self._restart_retry(data, -2)
            return -2, ""

        cmd = f"RUN {len(data)}\n"
        try:
            self._proc.stdin.write(cmd.encode())
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._abandon()
            return self._restart_retry(data, -2)

        # Wait past the loader's own timeout before declaring the
        # loader itself hung: it needs to reap the child and drain its stderr
        # after firing, and giving up at exactly the alarm deadline would tear
        # down a healthy loader on every timing-out input.
        deadline = time.monotonic() + self.timeout + _LOADER_GRACE
        header = self._reader.readline(deadline)
        if header is None:
            log.warning("Forkserver timed out after %.1fs, restarting", self.timeout)
            # Drop the dead reference too: a failed respawn must stay owed.
            self._abandon()
            return self._restart_retry(data, -1)

        return self._read_result(header, deadline)

    def _restart_retry(self, data: bytes, fail_rc: int) -> tuple[int, str]:
        """Restart the loader once and rerun *data*; ``(fail_rc, "")`` otherwise.

        ``_restarting`` guards against unbounded recursion when the fresh
        loader dies too.
        """
        if self._stopped:
            return fail_rc, ""
        if self._restarting:
            # The fresh loader died too: the next run_one retries.
            self._owe_respawn()
            return fail_rc, ""

        self._restarting = True
        try:
            self._backoff.failed(Failure.DEATH)
            if self.start():
                self._respawn_owed = False
                return self.run_one(data)
            self._owe_respawn()
        finally:
            self._restarting = False
        return fail_rc, ""

    def _read_result(self, header: bytes, deadline: float) -> tuple[int, str]:
        """Parse the ``RC <rc> <err_len>`` reply and read the stderr payload."""
        if not header:
            return -2, ""

        parts = header.decode().strip().split()
        if len(parts) < 3 or parts[0] != "RC":
            return -2, ""

        rc = int(parts[1])
        err_len = int(parts[2])

        stderr = ""
        if err_len > 0:
            raw = self._reader.read_exact(err_len, deadline)
            if raw is None:
                # Its tail would be read as the next RC header: drop the loader.
                # Keep what arrived (a sanitizer report or crash marker may be in
                # it). The replacement starts in the next run_one: started here,
                # its constructors would write into this input's coverage map.
                log.warning("Forkserver: stderr payload cut short; respawning")
                partial = self._reader.take_buffered()
                stderr = partial.decode(errors="replace")
                self._abandon()
                self._backoff.failed(Failure.DEATH)
                self._owe_respawn()
            else:
                stderr = raw.decode(errors="replace")

        self._last_stderr = stderr
        return rc, stderr

    @tla.entry()
    def set_timeout(self, seconds: float) -> bool:
        """Retune the loader's per-exec deadline in place.

        Returns True when the loader confirmed the new value.

        The timeout is otherwise baked into the INIT handshake and fixed for
        the life of the process, which is why ``suggested_timeout()`` was
        only ever printed and never applied. Retuning by restarting would
        work but throws away the forkserver and its warmed target on every
        adjustment.

        Declines rather than guesses when the loader did not advertise
        ``retune``: an older binary ignores an unrecognised command
        silently, so sending it anyway would leave the Python side reporting
        a deadline the loader is not using — the same silent substitution as
        the int()/atoi() truncation this replaces. The caller can restart to
        apply the value instead.
        """
        if not (seconds > 0):
            return False
        if self._respawn_owed:
            # No loader to confirm; keep the deadline the respawn will use.
            return False
        if not self._ready or not self._proc:
            self.timeout = seconds
            return False
        if "retune" not in self.capabilities:
            log.debug("Forkserver: loader has no 'retune' capability; timeout unchanged")
            return False

        try:
            self._proc.stdin.write(f"TIMEOUT {seconds:.6f}\n".encode())
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._respawn()
            return False

        # Bounded wait on the ack. The loader answers immediately -- it is
        # between execs when it reads a command -- so a stall here means the
        # loader is wedged, and blocking forever on stdout would take the
        # fuzz loop with it.
        reply = self._reader.readline(time.monotonic() + self.timeout + _LOADER_GRACE)
        if reply is None:
            # The loader may still answer later, and that reply would be read
            # as the next RC header: replace it, keeping the old deadline.
            log.warning("Forkserver: no reply to TIMEOUT; respawning at %.3fs", self.timeout)
            self._respawn()
            return False

        parts = (reply or b"").decode(errors="replace").split()
        echo = _parse_echo(parts)
        if echo is not None:
            # Trust the loader's echo, not the request: it clamps, and the
            # two sides disagreeing about the deadline is the whole failure
            # mode being fixed here.
            self.timeout = echo
            return True

        # A desynchronized loader: its later replies cannot be trusted either.
        log.warning("Forkserver: unexpected reply to TIMEOUT: %r; respawning", reply)
        self._respawn()
        return False

    @tla.entry()
    def update_shm_after_resize(self, new_env_id: str, new_size: int) -> None:
        """Restart the loader so its children inherit the resized SHM.

        ``ShmCoverage.resize()`` allocates a *new* segment and removes the
        old one, so the id baked into the running loader's environment is
        stale — its children would attach to a removed segment and their
        coverage would be dropped on the floor. The environment is only read
        at exec time, so the only way to update it is to respawn.
        """
        self.env_overrides["__AFL_SHM_ID"] = new_env_id
        self.env_overrides["AFL_MAP_SIZE"] = str(new_size)
        if self._proc is None:
            return
        self.stop()
        if not self.start():
            log.warning("Forkserver failed to restart after SHM resize")

    @tla.entry()
    def stop(self) -> None:
        self._stopped = True
        proc = self._proc
        self._proc = None
        self._ready = False
        if proc is not None:
            try:
                proc.stdin.write(b"QUIT\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                # ValueError: stop() ran already and closed the stream. __del__
                # calls stop() a second time at GC, which raised "write to closed
                # file" through the ignored-exception path on every clean exit.
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                _kill_loader(proc)
            # Close the pipes: a child that inherited a copy of the write end
            # would otherwise keep the stderr-drain thread blocked forever,
            # leaving the process permanently multi-threaded.
            _close_streams(proc)
        # The caller's memfd stays open: it owns it. Ours closes even when a
        # failed start already dropped the loader.
        self._input_file = None
        if self._memfd is not None:
            self._memfd.close()
            self._memfd = None

    def __del__(self):
        self.stop()
