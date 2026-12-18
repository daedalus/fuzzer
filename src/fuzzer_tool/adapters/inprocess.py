"""In-process target execution via ctypes or direct Python call.

Three modes:
  - direct (--inprocess-direct): ctypes.CDLL call, zero overhead.
    Target MUST handle errors internally (setjmp/longjmp or noexcept).
    A SIGSEGV in the target kills the fuzzer process.
  - subprocess (--inprocess): subprocess loader, process isolation.
    When coverage is enabled, uses a persistent subprocess that stays
    alive across iterations to eliminate Python startup overhead.
  - python: direct in-process call.
"""

import contextlib
import ctypes
import importlib
import logging
import os
import signal
import sys
import tempfile
from collections.abc import Callable

from fuzzer_tool.adapters import libc_mem, libc_shm
from fuzzer_tool.adapters.global_snapshot import GlobalSnapshot, Registry
from fuzzer_tool.adapters.guard_arena import GUARD_OVERREAD, GuardArena
from fuzzer_tool.adapters.heap_input import HeapInput
from fuzzer_tool.adapters.loaded_image import NO_IMAGE, LoadedImage, NoImage
from fuzzer_tool.adapters.memfd_input import INPUT_PATH_ENV
from fuzzer_tool.adapters.process import run_target_stdin
from fuzzer_tool.adapters.shim_factory import (
    ShimResult,
    build_shim,
    cleanup_shim,
    load_shim,
)
from fuzzer_tool.adapters.shm import SHM_METADATA_SIZE, SIZEOF_ENTRY
from fuzzer_tool.adapters.stderr_capture import StderrCapture
from fuzzer_tool.core import tla
from fuzzer_tool.core.elf import is_so_path
from fuzzer_tool.core.run_mode import InputPlacement, StateRestore
from fuzzer_tool.core.token_bucket import ReportThrottle

log = logging.getLogger(__name__)

_LOADER_SCRIPT = """\
import ctypes
import ctypes.util
import os
import subprocess
import sys

# Best-effort ptrace self-trace for crash triage: when set, the script's
# parent (the fuzzer) becomes our tracer, so a fatal signal stops us BEFORE
# delivery and the parent can read si_addr + registers via PTRACE_GETSIGINFO.
# If ptrace is blocked (yama), we simply run untraced — capture is skipped.
if os.environ.get("_PTRACE_TRACEME") == "1":
    _lc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    _lc.ptrace.restype = ctypes.c_long
    _lc.ptrace.argtypes = [
        ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
    ]
    try:
        _lc.ptrace(0, 0, None, None)  # PTRACE_TRACEME
    except Exception:
        pass

target = sys.argv[1]
func_name = sys.argv[2]
data = sys.stdin.buffer.read()

# Standalone executable — run directly
if os.path.isfile(target) and os.access(target, os.X_OK) \
        and not target.endswith(('.so', '.dylib', '.dll')):
    proc = subprocess.Popen(
        [target],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )  # stderr inherited: the target's report reaches the parent
    try:
        proc.communicate(input=data, timeout=float(os.environ.get('_TIMEOUT', '5')))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    if proc.returncode < 0:
        # Killed by a signal (e.g. SIGSEGV → -11): encode as 128+signum so
        # the parent's is_crash() (SIGNAL_CRASH_CODES) sees the crash instead
        # of the old clamp silently turning it into a clean exit code 0.
        sys.exit(128 + (-proc.returncode))
    sys.exit(max(0, min(proc.returncode, 125)))

# Shared library — load via ctypes
shim_path = os.environ.get("_COV_SHM_PATH")
if shim_path and os.path.exists(shim_path):
    ctypes.CDLL(shim_path, mode=ctypes.RTLD_GLOBAL)

lib = ctypes.CDLL(target)
fn = getattr(lib, func_name)
fn.restype = ctypes.c_int
fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]

buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)

# Use __afl_guarded_call when available — it uses
# sigsetjmp/siglongjmp to survive signals (SIGSEGV,
# SIGABRT, etc.) and returns a negative signal number.
# Without it, Python catches the signal as an exception
# and the crash code is silently lost.
_guarded = getattr(lib, '__afl_guarded_call', None)
if _guarded is not None:
    _guarded.restype = ctypes.c_int
    _guarded.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    _func_ptr_raw = ctypes.cast(fn, ctypes.c_void_p)
    rc = _guarded(_func_ptr_raw, buf, len(data))
    # Negative rc indicates a crash (signal number negated).
    # Exit with 128+signum so the parent recognizes it as a crash.
    if rc < 0:
        sys.exit(128 + (-rc))
else:
    try:
        rc = fn(buf, len(data))
    except Exception:
        sys.exit(128 + 11)  # SIGSEGV

# Read coverage bitmap from shim
if shim_path and os.path.exists(shim_path):
    try:
        shim = ctypes.CDLL(shim_path)
        # Regression (2026-11-24 review): the bare shim.cov_get_bitmap()
        # call raised AttributeError — no shim this tree builds exports
        # cov_get_bitmap/cov_get_size — and the exception escaped the
        # except OSError meant to contain it, killing this loader with a
        # traceback (exit 1) on every clean run instead of the target's
        # own exit code. Probe with getattr: this block is the documented
        # dead fallback (shim_factory's stub only defines
        # __sanitizer_cov_8bit_counters_init), the SHM read below is the
        # live coverage path.
        get_bmp = getattr(shim, "cov_get_bitmap", None)
        get_size = getattr(shim, "cov_get_size", None)
        if get_bmp is not None and get_size is not None:
            bmp_ptr = get_bmp()
            bmp_size = get_size()
            if bmp_ptr and bmp_size:
                bitmap = (ctypes.c_uint8 * bmp_size).from_address(bmp_ptr)
                out_path = os.environ.get("_COV_BITMAP_OUT")
                if out_path:
                    with open(out_path, "wb") as f:
                        f.write(bytes(bitmap))
    except (OSError, AttributeError):
        pass

# Also try reading from SHM (AFL shim targets)
shm_id_str = os.environ.get("__AFL_SHM_ID")
if shm_id_str:
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        libc.shmat.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        libc.shmat.restype = ctypes.c_void_p
        ptr = libc.shmat(int(shm_id_str), None, 0)
        # shmat() reports failure with (void *) -1.  Read back through a
        # c_void_p restype that arrives as the all-ones pointer-width value,
        # not as Python minus one, so a guard written against minus one never
        # fires and the failed attach sails into from_address().  Compare
        # against the real sentinel instead.
        # (Spelled out rather than imported: this script runs standalone in
        # the child, without fuzzer_tool on sys.path.)
        _shmat_failed = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
        if ptr and ptr != _shmat_failed:
            map_size = int(os.environ.get("AFL_MAP_SIZE", "8192"))
            bitmap = (ctypes.c_uint8 * map_size).from_address(ptr)
            out_path = os.environ.get("_COV_BITMAP_OUT")
            if out_path:
                with open(out_path, "wb") as f:
                    f.write(bytes(bitmap))
    except Exception:
        pass

sys.exit(max(0, min(rc, 125)))
"""


#: What ``__afl_guarded_call_timeout`` returns when the budget runs out
#: (afl_shim.c ``__AFL_GUARD_TIMEOUT_RC``).
GUARD_TIMEOUT_RC = -1
# An unguarded entry's return, reported as exit() would (-1 -> 255), as the
# shim's guard does: a negative return must not read as -sig or a timeout.
EXIT_STATUS_MASK = 0xFF
_US_PER_S = 1_000_000
# Signals whose si_addr is the faulting data address.
_FAULT_SIGS = frozenset((signal.SIGSEGV, signal.SIGBUS))

# Read by the shim (afl_shim.c __afl_ctx_relative_init): "1" hashes caller
# context from load-base-relative return addresses instead of raw ones.
CTX_RELATIVE_ENV = "FUZZER_KEEP_ASLR"


def read_shim_health(lib: ctypes.CDLL) -> tuple[int, ...] | None:
    """Snapshot of ``__afl_shim_health()`` counters, or None for an older shim.

    Field order is ``core.shim_health.ShimField``; the shim reports its own
    field count, so a newer shim's extra fields come back too.
    """
    fn = getattr(lib, "__afl_shim_health", None)
    if fn is None:
        return None
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]

    n = fn(None, 0)
    buf = (ctypes.c_uint64 * n)()
    fn(buf, n)
    return tuple(buf)


# Guard strategies bound by InProcessRunner._bind_guard.
def _call_timed(r: "InProcessRunner", buf, n: int) -> int:
    """Guarded call with the shim's own deadline; sets ``_guard_timed_out``."""
    rc = r._guard_fn(r._guard_ptr, buf, n, int(r.timeout * _US_PER_S))
    r._guard_timed_out = rc == GUARD_TIMEOUT_RC
    return rc


def _call_plain(r: "InProcessRunner", buf, n: int) -> int:
    r._guard_timed_out = False
    return r._guard_fn(r._guard_ptr, buf, n)


def _call_unguarded(r: "InProcessRunner", buf, n: int) -> None:
    r._guard_timed_out = False
    return None


# Input-buffer strategies bound once in __init__ (InputPlacement).
def _fill_heap(r: "InProcessRunner", data) -> ctypes.Array:
    return r._heap.place(data)


def _fill_guard(r: "InProcessRunner", data) -> ctypes.Array:
    return r._arena.place(data)


def _no_restore() -> None:
    """``--snapshot-restore off``: nothing to write back."""


def _no_stage(data: bytes) -> None:
    """No input file: the harness gets the buffer only."""


def _to_stderr(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def _pre_captured(pre, capture, throttle):
    """``pre`` with fd 2 captured; what it writes reaches the terminal via ``throttle``.

    Costs 2 ``dup2`` + 1 read per exec; bound only for captured targets with
    a restore stage.
    """

    def run(data: bytes) -> None:
        capture.begin()
        try:
            pre(data)
        finally:
            throttle.emit(capture.finish())

    return run


def _pre_exec(restore, stage):
    """One per-exec call for globals restore + input file staging.

    Bound once per load: the off/off case costs the single call master
    already made for restore alone (Hard Rule 58).
    """
    if restore is _no_restore:
        return stage
    if stage is _no_stage:
        return lambda data: restore()

    def both(data: bytes) -> None:
        restore()
        stage(data)

    return both


# Crash hooks: only guard placement reads the fault address.
def _crash_plain(r: "InProcessRunner", sig: int) -> None:
    return None


def _crash_guard(r: "InProcessRunner", sig: int) -> None:
    """Label a SEGV/BUS inside the guard page ``guard-overread``."""
    fault = r._fault_fn
    addr = fault() if fault is not None and sig in _FAULT_SIGS else None
    r._last_fault_addr = addr
    r._last_fault_label = GUARD_OVERREAD if r._arena.owns(addr) else ""


# TLA+ model boundary (direct_lite SIGALRM timer only):
# python tools/tla_extract.py inprocess --check
@tla.machine(
    state={
        "_is_c": tla.Kind.BOOL,
        "_timed_out": tla.Kind.BOOL,
        "_alarm_handler": tla.Kind.HANDLER,
        "_old_alarm_handler": tla.Kind.HANDLER,
    },
    # __init__ loads the library and builds the shim; the model starts after it.
    init=tla.Init.ASSUMED,
    assume={"_is_c": True},
    ignore=(
        "log.",
        "len",
        "os.path.",
        "os.unlink",
        "cleanup_shim",
        "self._pre",
        "self._fill",
        "self._guard_call",
        "self._func_ptr",
        "self._abandoned",
        "self._on_crash",
        "self._flush_distance_tail",
        "self._unbind_guard",
        "self._stderr.",
        "self._image.",
        "self._heap.",
        "self._arena.",
        "self._persistent.",
        "self._forkserver.",
        "libc_shm.",  # segment lifecycle: tla_extract.py libc_shm
    ),
)
class InProcessRunner:
    """Call target function with minimal overhead.

    direct=True: ctypes.CDLL call in-process (fastest, but target must
    not SIGSEGV — use setjmp/longjmp or ASAN-instrumented builds).
    direct=False: subprocess loader with process isolation.
    When coverage is enabled in subprocess mode, uses a persistent
    subprocess that stays alive to eliminate Python startup overhead.
    """

    def __init__(
        self,
        target: str,
        function_name: str = "LLVMFuzzerTestOneInput",
        timeout: float = 5.0,
        shm_size: int = 65536,
        direct: bool = False,
        direct_lite: bool = False,
        coverage_env_id: str | None = None,
        cov: bool = False,
        debug: bool = False,
        capture_stderr: bool = False,
        use_ptrace: bool = False,
        placement: InputPlacement = InputPlacement.EXACT,
        perf_counters=None,
        restore: StateRestore = StateRestore.OFF,
        input_file=None,
    ):
        self.target = target
        # Handed to the loaders, which attach at spawn (see perf_pid()).
        self._perf_counters = perf_counters
        self.function_name = function_name
        self.timeout = timeout
        self.shm_size = shm_size
        self.direct = direct
        self.direct_lite = direct_lite
        self.coverage_env_id = coverage_env_id
        self.debug = debug
        self.capture_stderr = capture_stderr
        self.use_ptrace = use_ptrace
        self._placement = placement

        self._func: Callable[[bytes], int] | None = None
        self._lib: ctypes.CDLL | None = None
        self._func_ptr = None  # cached function pointer
        # Shim guard + distance flush, bound once per load (_bind_guard).
        # A plain function, not a bound method: a bound method on self is a
        # reference cycle and would defer __del__ (and stop()) to the GC.
        self._guard_call = _call_unguarded
        self._guard_fn = None
        self._guard_ptr = None
        self._dist_flush = None
        self._fault_fn = None
        # Input placement, bound once: guard arena or heap copy.
        self._c_buf: ctypes.Array | None = None
        self._arena = GuardArena() if placement is InputPlacement.GUARD else None
        self._heap = HeapInput()
        self._fill = _fill_guard if self._arena else _fill_heap
        self._on_crash = _crash_guard if self._arena else _crash_plain
        # Globals copy-back before each direct exec, bound once per load.
        self._restore_mode = restore
        self._restore = _no_restore
        # Globals copy-back after a call the guard abandoned (off mode).
        self._after_abandon = _no_restore
        # -F: each input is also written to a MemfdInput the harness opens
        # via $FUZZ_INPUT_PATH (wtf fshooks port).
        self._input_file = input_file
        self._stage = input_file.write if input_file is not None else _no_stage
        self._pre = _pre_exec(self._restore, self._stage)
        # fd 2 -> reused pipe around direct-mode calls (ASAN reports).
        self._stderr = StderrCapture()
        # The loaded .so, held open so reports survive a mid-run rebuild.
        self._image: LoadedImage | NoImage = NO_IMAGE
        self._throttle = ReportThrottle(_to_stderr)
        self._is_c = False
        self._loader_path: str | None = None
        self._bitmap_out: str | None = None
        # Cached SHM attach address, or None when not attached.  Never holds
        # the shmat() failure sentinel -- see read_bitmap().
        self._shm_ptr: int | None = None

        # Fault-address/register relay from the last run (None/{} when absent)
        self._last_fault_addr: int | None = None
        self._last_regs: dict[str, int] = {}
        # GUARD_OVERREAD for the last crash in the guard page, else "".
        self._last_fault_label = ""

        # Shim state
        self._shim: ShimResult | None = None
        self._shim_handle: ctypes.CDLL | None = None
        # Persistent loader state
        self._persistent = None

        # Forkserver state
        self._forkserver = None

        self._start()

    def sibling(
        self, target: str, function_name: str, coverage_env_id: str | None
    ) -> "InProcessRunner":
        """Same mode and options for another target on its own SHM map.

        Example: multi-target runs build one per .so from target 0's runner.
        """
        return InProcessRunner(
            target=target,
            function_name=function_name,
            timeout=self.timeout,
            shm_size=self.shm_size,
            direct=self.direct,
            direct_lite=self.direct_lite,
            coverage_env_id=coverage_env_id,
            cov=bool(coverage_env_id),
            debug=self.debug,
            capture_stderr=self.capture_stderr,
            use_ptrace=self.use_ptrace,
            placement=self._placement,
            perf_counters=self._perf_counters,
            restore=self._restore_mode,
            input_file=self._input_file,
        )

    def _start(self):
        if is_so_path(self.target) or ("." not in self.target and self.function_name):
            self._start_c()
        else:
            self._start_python()

    def _start_c(self):
        mode = "direct" if self.direct else "subprocess"
        cov = bool(self.coverage_env_id)

        # Base-relative caller context, before any load (direct here, loader
        # children via os.environ). disable_aslr() fixes only children: a .so
        # loaded into this process sits at a randomized base, so raw return
        # addresses gave different edge ids every run and per backend.
        os.environ.setdefault(CTX_RELATIVE_ENV, "1")

        # Build coverage shim via factory
        if cov:
            self._shim = build_shim(self.target, mode=mode)
            if self._shim.compile_error:
                log.warning("Shim build failed: %s", self._shim.compile_error)

        if self.direct or self.direct_lite:
            self._start_direct()

        if not self.direct and not self.direct_lite:
            self._start_loaders()

        self._is_c = True
        log.info(
            "In-process C target: %s::%s (mode=%s, coverage=%s, loader=%s)",
            self.target,
            self.function_name,
            mode,
            self._shim.coverage_type if self._shim else "none",
            self._loader_type(),
        )

    def _start_direct(self) -> None:
        """Load shim + target via ctypes; fall back to subprocess on OSError."""
        cov = bool(self.coverage_env_id)

        # Direct mode: load shim with RTLD_GLOBAL, then load target
        shim_loaded = False
        if self._shim and self._shim.shim_path and self._shim.needs_preload:
            self._shim_handle = load_shim(self._shim.shim_path, mode="direct")
            shim_loaded = True
        # Set __AFL_SHM_ID and AFL_MAP_SIZE BEFORE loading library so
        # the instrumented code can attach to SHM during initialization
        # with the correct size. Without AFL_MAP_SIZE, the compiled-in
        # shim defaults to 65536 which mismatches the auto-sized SHM
        # and causes OOB writes that hang or corrupt memory.
        if self.coverage_env_id:
            os.environ["__AFL_SHM_ID"] = self.coverage_env_id
            os.environ["AFL_MAP_SIZE"] = str(self.shm_size)
        if self._input_file is not None:
            os.environ[INPUT_PATH_ENV] = self._input_file.path
        if cov and not self._bitmap_out:
            fd, self._bitmap_out = tempfile.mkstemp(suffix=".cov", prefix="fuzz_cov_")
            os.close(fd)
        try:
            self._image.close()
            self._image = LoadedImage.open(self.target)
            self._lib = ctypes.CDLL(self.target)
            self._image.locate()
            # The constructor __afl_auto_init may not fire during
            # ctypes.CDLL loading (getenv() may not see os.environ
            # updates at constructor time). Check if __afl_area was
            # attached; if not, call __afl_map_shm() manually.
            self._attach_afl_area()
            fn_ptr = getattr(self._lib, self.function_name)
            fn_ptr.restype = ctypes.c_int
            fn_ptr.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
            ]
            self._func_ptr = fn_ptr  # cache the resolved symbol
            self._bind_guard()
            self._bind_snapshot()
        except OSError as e:
            if shim_loaded:
                log.warning("Direct mode failed (%s), falling back to subprocess", e)
                self.direct = False
                self._lib = None
            else:
                raise

    def _bind_guard(self) -> None:
        """Bind the shim's guard once per load; ``_guard_call`` runs the entry.

        Prefers ``__afl_guarded_call_timeout``: a C infinite loop never
        returns to Python, so the SIGALRM handler (which only sets a flag)
        cannot end it, and direct mode hung forever. The shim's own timer
        leaves through the guard and the call returns GUARD_TIMEOUT_RC.
        Without either guard ``_guard_call`` returns None.

        Bound here, not per exec: symbol lookups, ``restype``/``argtypes``
        and the pointer cast cost ~2 us per exec, and a missing symbol is a
        failing ``dlsym`` every time.
        """
        self._guard_ptr = ctypes.cast(self._func_ptr, ctypes.c_void_p)
        self._dist_flush = getattr(self._lib, "__afl_dist_flush", None)
        self._private_heap = getattr(self._lib, "__afl_private_heap_active", None) is not None
        self._bind_fault()

        timed = getattr(self._lib, "__afl_guarded_call_timeout", None)
        if timed is not None:
            timed.restype = ctypes.c_int
            timed.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            self._guard_fn, self._guard_call = timed, _call_timed
            return

        guarded = getattr(self._lib, "__afl_guarded_call", None)
        if guarded is None:
            self._guard_call = _call_unguarded
            return

        guarded.restype = ctypes.c_int
        guarded.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
        self._guard_fn, self._guard_call = guarded, _call_plain

    def _bind_snapshot(self) -> None:
        """Capture globals after load and constructors; bind ``_restore``.

        Captured before the first exec, so every input starts from the
        post-load state (wtf-style snapshot, globals only).
        """
        if self._restore_mode is StateRestore.OFF:
            self._bind_abandon_restore()
            return
        # globals-unsafe: restore despite a shared registry (artifact repro).
        registry = (
            Registry.IGNORE if self._restore_mode is StateRestore.GLOBALS_UNSAFE else Registry.GUARD
        )
        snap = GlobalSnapshot.capture(self._lib, self.target, self._func_ptr, registry=registry)
        if snap is None:
            return
        self._restore = snap.restore
        self._pre = _pre_exec(self._restore, self._stage)
        if self.capture_stderr:
            # Restore runs outside the call's capture window; its reports
            # (a copy over a redzone) would flood the terminal.
            self._pre = _pre_captured(self._pre, self._stderr, self._throttle)
        log.info("snapshot-restore: %d bytes of globals per exec", snap.size)

    def _bind_abandon_restore(self) -> None:
        """Off mode: restore globals only after a call the guard abandoned.

        The guard's siglongjmp skips whatever the target would have undone:
        a static mutex locked at an abort stayed locked and every later input
        timed out. Clean inputs keep their cross-input state; no per-exec cost.
        """
        snap = GlobalSnapshot.capture(self._lib, self.target, self._func_ptr, logging.DEBUG)
        if snap is not None:
            self._after_abandon = snap.restore

    def _bind_fault(self) -> None:
        """Bind ``__afl_last_fault_addr`` for guard placement; warn if absent."""
        if self._arena is None:
            return
        fn = getattr(self._lib, "__afl_last_fault_addr", None)
        if fn is None:
            log.warning("guard placement: shim lacks __afl_last_fault_addr, overreads unlabelled")
            return
        fn.restype = ctypes.c_size_t
        fn.argtypes = []
        self._fault_fn = fn

    def restore_globals(self) -> bool:
        """Write the load-time globals snapshot back; False when none was captured.

        Direct modes only: either snapshot works (per-exec restore, else the
        abandon one), both are taken right after load.
        """
        restore = self._after_abandon if self._restore is _no_restore else self._restore
        if restore is _no_restore:
            return False
        restore()
        return True

    def _unbind_guard(self) -> None:
        self._restore = _no_restore
        self._after_abandon = _no_restore
        self._pre = _pre_exec(self._restore, self._stage)
        self._guard_call = _call_unguarded
        self._guard_fn = None
        self._guard_ptr = None
        self._dist_flush = None
        self._fault_fn = None

    def reset_exec_state(self) -> None:
        """Clear the shim's per-execution state in a directly loaded target.

        ``__afl_map_reset`` zeroes prev_loc, which nothing else does between
        in-process calls: without it the first edge of a run is hashed
        against wherever the previous input stopped, so equal inputs report
        different edge ids. No-op for loader modes and old shim builds.

        Prefers ``__afl_exec_reset``: same run-state clear, no generation
        bump (``reset_edge_map()`` already did one). Older shims fall back.
        """
        if not self._lib:
            return
        reset = getattr(self._lib, "__afl_exec_reset", None) or getattr(
            self._lib, "__afl_map_reset", None
        )
        if reset is not None:
            reset()

    def claim_signals(self) -> None:
        """Hand the process's crash/timeout/exit handlers to this target.

        Several shim-linked .so in one process share one set of signal
        dispositions; the active target must own them (afl_shim.c
        §Signal ownership across modules). No-op on older shims.
        """
        self._shim_call("__afl_signals_claim")

    def release_signals(self) -> None:
        """Stop this target's timeout tick before another target runs."""
        self._shim_call("__afl_signals_release")

    def attach_backoff(self, backoff) -> None:
        """Pace restarts of the subprocess loader behind this runner, if any."""
        for inner in (self._persistent, self._forkserver):
            if inner is not None:
                inner.attach_backoff(backoff)

    def _shim_call(self, name: str) -> None:
        fn = getattr(self._lib, name, None) if self._lib is not None else None
        if fn is not None:
            fn()

    def shim_health(self) -> tuple[int, ...] | None:
        """Shim counters of the directly loaded target; None when unavailable."""
        if self._lib is None:
            return None
        return read_shim_health(self._lib)

    def _attach_afl_area(self) -> None:
        """Map SHM by hand when the ``__afl_auto_init`` constructor missed it."""
        try:
            afl_area = ctypes.c_void_p.in_dll(self._lib, "__afl_area")
            if self.debug:
                print(
                    f"  [debug] __afl_area={afl_area.value}, "
                    f"__AFL_SHM_ID={os.environ.get('__AFL_SHM_ID')}, "
                    f"AFL_MAP_SIZE={os.environ.get('AFL_MAP_SIZE')}",
                    flush=True,
                )
            if not afl_area.value and self.coverage_env_id:
                getattr(self._lib, "__afl_map_shm")()
                if self.debug:
                    afl_area2 = ctypes.c_void_p.in_dll(self._lib, "__afl_area")
                    print(
                        f"  [debug] After manual __afl_map_shm: __afl_area={afl_area2.value}",
                        flush=True,
                    )
        except (OSError, AttributeError, ValueError):
            pass

    def _start_loaders(self) -> None:
        """Pick persistent loader, forkserver, or per-call loader, in that order."""
        cov = bool(self.coverage_env_id)

        # Set __AFL_SHM_ID and AFL_MAP_SIZE in process env so
        # subprocess loaders and forkserver inherit the correct values.
        # Without AFL_MAP_SIZE, the forkserver defaults to 65536 which
        # mismatches the auto-sized SHM and causes OOB writes.
        if self.coverage_env_id:
            os.environ["__AFL_SHM_ID"] = self.coverage_env_id
            os.environ["AFL_MAP_SIZE"] = str(self.shm_size)

        # Try persistent subprocess first (faster: one process, many calls).
        # Also use for .so targets without coverage — provides crash isolation
        # via fork-per-call (SIGSEGV from ctypes kills the process).
        is_so = is_so_path(self.target)
        if cov or is_so:
            from fuzzer_tool.adapters.persistent_subprocess import PersistentLoader

            self._persistent = PersistentLoader(
                target=self.target,
                function_name=self.function_name,
                timeout=self.timeout,
                use_ptrace=self.use_ptrace,
                perf_counters=self._perf_counters,
            )
            if not self._persistent.start():
                log.warning("Persistent loader failed, falling back to per-call")
                self._persistent = None

        # Try forkserver (C binary) for standalone executables only.
        if not self._persistent and not is_so:
            from fuzzer_tool.adapters.forkserver import ForkserverRunner

            self._forkserver = ForkserverRunner(
                target=self.target,
                function_name=self.function_name,
                timeout=self.timeout,
                perf_counters=self._perf_counters,
            )
            if self._forkserver.start():
                log.info("Forkserver: using C binary for %s", self.target)
            else:
                self._forkserver = None

        if not self._persistent and not self._forkserver:
            # Per-call subprocess mode (fallback)
            fd, self._loader_path = tempfile.mkstemp(suffix=".py", prefix="fuzz_loader_")
            os.write(fd, _LOADER_SCRIPT.encode())
            os.close(fd)
            if cov:
                fd, self._bitmap_out = tempfile.mkstemp(suffix=".cov", prefix="fuzz_cov_")
                os.close(fd)

    def perf_pid(self) -> int | None:
        """Process running the target, for perf counters.

        0 (this thread) in direct modes; the long-lived loader, whose
        per-call children inherit the counters; None for the per-call
        loader, a new process every run.
        """
        if self.direct or self.direct_lite:
            return 0
        loader = self._persistent or self._forkserver
        if loader is None or loader._proc is None:
            return None
        return loader._proc.pid

    def _loader_type(self) -> str:
        """Name of the active loader, for logging."""
        if self._forkserver:
            return "forkserver"
        if self._persistent:
            return "persistent"
        if self._loader_path:
            return "loader"
        return "none"

    def _start_python(self):
        mod_path, _, func_name = self.target.rpartition(":")
        mod = importlib.import_module(mod_path)
        fn = getattr(mod, func_name)
        self._func = fn
        self._is_c = False
        log.info("In-process Python target: %s:%s", mod_path, func_name)

    # ------------------------------------------------------------------
    # Coverage
    # ------------------------------------------------------------------

    def read_bitmap(self) -> bytes | None:
        """Read the coverage edge table out of the SHM segment.

        Returns the TABLE, not the segment: ``SHM_METADATA_SIZE`` bytes of
        header sit in front of it, and the table is ``shm_size *
        SIZEOF_ENTRY`` bytes long because ``shm_size`` is the entry COUNT
        (``AFL_MAP_SIZE`` convention), not a byte length.

        Both were wrong here: the read started at the segment base, so the
        first 24 bytes returned were the header (path_hash, edge_count,
        diag) rather than entries, and it ran for ``shm_size`` BYTES, one
        eighth of the table.  Harmless up to now for exactly one reason --
        ``coverage_env_id`` is set from ``shm_cov.env_id``, so this attaches
        to the same segment the fuzzer owns and the caller's memmove is a
        self-copy.  It becomes a misaligned 24-byte shift of live coverage
        the moment those two segments differ, which is why the length and
        the caller's bounds check in ``services/runner.py`` are corrected in
        the same change: half of this is worse than none.

        The other two sources below are both dead on the shipping loader.
        ``fuzz_loader.c`` does not carry coverage over its protocol (its own
        header says so), so ``_last_bitmap`` is never populated; and nothing
        in the C writes ``_COV_BITMAP_OUT``, so ``_bitmap_out`` never exists.
        They are left in place as the fallback they were written to be, but
        neither has a format contract with the entry table above -- wire one
        up and it needs converting, not memmoving.
        """
        if self._persistent and self._persistent._last_bitmap is not None:
            return self._persistent._last_bitmap
        if self._bitmap_out and os.path.exists(self._bitmap_out):
            try:
                with open(self._bitmap_out, "rb") as f:
                    data = f.read()
                    if data:  # Only return if file has content
                        return data
            except OSError:
                pass
        # Read from SHM (AFL shim targets write here)
        if self.coverage_env_id:
            try:
                # Cache SHM attachment for performance.  libc_shm.shmat()
                # returns None on failure rather than the (void *) -1
                # sentinel, so only a real address is ever memoised: a failed
                # attach leaves _shm_ptr None and the next call retries.
                if self._shm_ptr is None:
                    self._shm_ptr = libc_shm.shmat(int(self.coverage_env_id))
                if self._shm_ptr:
                    # A real bytes copy, not a from_address view (2026-11-24
                    # review): the view is live SHM that the next exec
                    # overwrites, so the bytes annotation was only true for
                    # callers that copy before returning to the run loop --
                    # an invariant no type checker can see. One memcpy per
                    # read, the same size the caller's memmove already pays.
                    return bytes(
                        (ctypes.c_uint8 * (self.shm_size * SIZEOF_ENTRY)).from_address(
                            self._shm_ptr + SHM_METADATA_SIZE
                        )
                    )
            except Exception:
                log.warning(
                    "shmat read failed for coverage_env_id=%s", self.coverage_env_id, exc_info=True
                )
        return None

    def reset_bitmap(self):
        """Zero the edge table, leaving the front header intact.

        This used to ``memset(base, 0, shm_size)``, justified in a comment by
        "the C shim's ``__afl_map_reset()`` rewrites the header after the
        target executes".  It does not: ``__afl_map_reset()`` is defined in
        ``afl_shim.c`` but has ZERO callers, as the shim's own comment at
        ``afl_shim.c:848`` says.  Nothing rewrote the header, so the memset
        destroyed all three fields packed into the diag word at offset 4,
        every execution:

        * **generation** (bits 24-31).  ``__afl_map_edge`` reads the tag
          straight out of the diag word (``afl_shim.c:567``) and stamps it
          into ``count``; the reader filters entries by it.  Zeroing it
          pinned the generation at 0 on both sides, so entries left over
          from earlier executions were tagged identically to live ones and
          read as current coverage.  That is the generation protocol's whole
          purpose, defeated.
        * **dropped-edge count** (bits 8-23) — per ``adapters/shm.py``, the
          only honest occupancy signal there is.  Pinned at 0, a saturated
          map reads as healthy.
        * **ctx width** (bits 0-7), written once at attach
          (``afl_shim.c:441``) so the map can be sized for ctx-sensitive
          builds.

        Two writers of the same header is the defect; ``reset_edge_map()`` is
        the only one that should touch it.  The length was wrong as well:
        ``shm_size`` is the entry COUNT (``AFL_MAP_SIZE`` convention), so the
        old call zeroed ``shm_size`` bytes of a ``24 + shm_size * 8`` byte
        segment -- one eighth of the table.

        ``_run_c_direct`` no longer calls this: ``reset_edge_map()`` bumps the
        generation before every ``run_one()`` (see
        ``tests/test_regression_direct_reset_memset.py``).
        """
        if self.coverage_env_id:
            try:
                # See read_bitmap: only a successful attach is cached.  This
                # guard matters more here than there -- the old sentinel check
                # let a failed attach reach memset(), i.e. a WRITE through
                # 0xffffffffffffffff, which segfaults the fuzzer itself and is
                # not catchable by the `except Exception` below.
                if self._shm_ptr is None:
                    self._shm_ptr = libc_shm.shmat(int(self.coverage_env_id))
                if self._shm_ptr:
                    ctypes.memset(
                        self._shm_ptr + SHM_METADATA_SIZE,
                        0,
                        self.shm_size * SIZEOF_ENTRY,
                    )
            except Exception:
                log.warning(
                    "shmat reset failed for coverage_env_id=%s", self.coverage_env_id, exc_info=True
                )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_one(self, data: bytes) -> tuple[int, str]:
        """Execute target on one input. Returns (returncode, stderr_str)."""
        if self._is_c:
            if self.direct_lite:
                return self._run_c_direct_lite(data)
            if self.direct:
                return self._run_c_direct(data)
            if self._persistent:
                return self._run_c_persistent(data)
            if self._forkserver:
                return self._run_c_forkserver(data)
            return self._run_c_subprocess(data)
        return self._run_python(data)

    def _run_python(self, data: bytes) -> tuple[int, str]:
        if self._func is None:
            return -2, "runner not initialized"
        try:
            rc = self._func(data)
            return int(rc), ""
        except Exception as e:
            return -2, str(e)

    def _run_c_direct(self, data: bytes) -> tuple[int, str]:
        """Direct ctypes.CDLL call — zero overhead.

        Timeout via SIGALRM + setitimer.

        Crash survival goes through ``__afl_guarded_call`` (afl_shim.c),
        the same C-level sigsetjmp/siglongjmp escape ``_run_c_direct_lite``
        uses, when the shim exports it. A pure-Python ``signal.signal()``
        handler cannot do this job: SIGSEGV/SIGABRT are synchronous faults
        delivered at the faulting instruction, and returning normally from
        a Python handler resumes execution at that same instruction —
        producing an infinite fault loop that freezes the fuzzer
        permanently on the first wild-pointer input, not a caught crash.
        Only a handler that unwinds the stack itself (siglongjmp, done
        C-side) can actually escape. Without the shim symbol, a target
        crash here kills the fuzzer process — same as the module-level
        contract for ``--inprocess-direct`` targets that don't opt in.
        """
        if self._lib is None or self._func_ptr is None:
            return -2, "runner not initialized"
        self._pre(data)
        # No reset_bitmap() here: run_target's reset_edge_map() generation bump
        # already aged out the previous exec. A memset re-claimed every slot
        # cold and bumped edge_count, defeating the _scan_new fast path.

        timed_out = False

        def _alarm_handler(signum, frame):
            nonlocal timed_out
            timed_out = True

        old_alarm = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, self.timeout)
        result: tuple[int, str] | None = None
        capturing = False
        try:
            # Capture stderr for ASAN output
            self._stderr.begin()
            capturing = True

            buf = self._fill(self, data)
            rc = self._guard_call(self, buf, len(data))
            if rc is None:
                rc = self._func_ptr(buf, len(data)) & EXIT_STATUS_MASK
            elif self._guard_timed_out:
                timed_out = True
                self._abandoned(0)
            elif rc < 0:
                self._on_crash(self, -rc)
                self._abandoned(-rc)
                # __afl_guarded_call siglongjmp'd back with -sig. Convert to
                # the 128+sig convention used elsewhere in this module.
                rc = 128 + (-rc)

            # Restore stderr and read any captured output
            captured = self._stderr.finish()
            capturing = False
            if captured:
                captured = self._image.fix(captured)

            # A report written before the deadline is a crash, not a hang.
            result = (-1, captured or "timeout") if timed_out else (rc, captured)
        except Exception as e:
            # Restore stderr on exception
            if capturing:
                with contextlib.suppress(Exception):
                    self._stderr.finish()
            result = (-2, str(e))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_alarm)
            self._flush_distance_tail()
        return result or (-2, "runner not initialized")

    @tla.entry(requires="self._is_c")  # run_one dispatches here only while _is_c
    def _run_c_direct_lite(self, data: bytes) -> tuple[int, str]:
        """Lightweight direct ctypes call — minimal overhead.

        Uses cached ctypes buffer for maximum throughput.
        Timeout via SIGALRM + setitimer.
        Note: target crashes (SIGSEGV/SIGABRT) will kill this process.
        Use subprocess loader for targets that need crash detection.

        When self.capture_stderr is True, stderr is redirected to a pipe
        during the call so ASAN diagnostic output can be captured for
        crash reporting (halt_on_error=0 mode).
        """
        if self._lib is None or self._func_ptr is None:
            return -2, "runner not initialized"
        self._pre(data)

        n = len(data)
        self._c_buf = self._fill(self, data)

        # Conditional stderr capture for ASAN diagnostic reporting
        _captured_stderr = ""
        if self.capture_stderr:
            self._stderr.begin()

        self._timed_out = False
        if not hasattr(self, "_alarm_handler"):

            def _alarm_handler(signum, frame):
                self._timed_out = True

            self._alarm_handler = _alarm_handler
            self._old_alarm_handler = signal.signal(signal.SIGALRM, self._alarm_handler)

        signal.setitimer(signal.ITIMER_REAL, self.timeout)
        try:
            # Use __afl_guarded_call if available (compiled into target .so
            # via afl_shim.c).  It uses sigsetjmp/siglongjmp to survive
            # abort() in pre-compiled libraries (libasan, etc.) by escaping
            # the signal handler before glibc re-raises SIGABRT as SIG_DFL.
            # rc < 0 means a signal crashed us; siglongjmp'd back with -sig
            # (e.g. -6 for SIGABRT). Already in the right format — matches
            # how run_target_stdin returns signal codes.
            rc = self._guard_call(self, self._c_buf, n)
            if rc is None:
                rc = self._func_ptr(self._c_buf, n) & EXIT_STATUS_MASK
            elif self._guard_timed_out:
                self._timed_out = True
                self._abandoned(0)
            elif rc < 0:
                self._on_crash(self, -rc)
                self._abandoned(-rc)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if self.capture_stderr:
                # Restore stderr; the read end is non-blocking, so a closed
                # or replaced ASAN fd cannot hang the drain.
                _captured_stderr = self._stderr.finish()

        if _captured_stderr:
            _captured_stderr = self._image.fix(_captured_stderr)
        if self._timed_out:
            # A report written before the deadline is a crash, not a hang.
            return -1, _captured_stderr or "timeout"
        # In-process mode has no process boundary, so the shim's distance
        # accumulators never flush on their own — write the SHM tail now.
        self._flush_distance_tail()
        return rc, _captured_stderr

    def _abandoned(self, sig: int) -> None:
        """A guarded call was abandoned (sig 0: timeout): flag heap, reset globals."""
        self._note_shared_heap_abort(sig)
        self._after_abandon()

    def _note_shared_heap_abort(self, sig: int) -> None:
        """Flag the host heap after a call the guard abandoned (sig 0: timeout).

        The guard's siglongjmp lands wherever the signal hit. If that was
        inside glibc malloc/free (an abort() on a bad free, a SIGSEGV on a
        corrupted chunk, a timeout tick), the arena lock stays held and the
        next host malloc_trim (or large malloc) deadlocks. Any abandoned call
        counts, not only SIGABRT. A private heap (-D__AFL_PRIVATE_HEAP=1)
        keeps the target's allocations off the host's arenas.
        """
        if getattr(self, "_private_heap", False):
            return
        if not libc_mem.heap_tainted():
            what = "timed out" if sig == 0 else f"died on signal {sig}"
            log.warning(
                "%s %s in-process on the shared glibc heap: an arena lock may be "
                "left held and the host can deadlock. Rebuild the target with "
                "-D__AFL_PRIVATE_HEAP=1 or run it in spawn/loader mode. "
                "Heap trimming is disabled.",
                self.target,
                what,
            )
        libc_mem.mark_heap_tainted()

    def _flush_distance_tail(self) -> None:
        """Flush the shim's accumulated distance to the SHM tail.

        Calls __afl_dist_flush (distance builds only) which writes
        dist_sum/dist_count to the SHM tail and zeroes the accumulators,
        without touching the edge table.  No-op when the target has no
        distance channel.
        """
        flush = self._dist_flush
        if flush is None:
            return
        try:
            flush()
        except Exception:
            log.debug("__afl_dist_flush failed", exc_info=True)

    def _run_c_persistent(self, data: bytes) -> tuple[int, str]:
        """Persistent subprocess — one process, many calls."""
        rc, bitmap = self._persistent.run_one(data)
        self._last_fault_addr = self._persistent._last_fault_addr
        self._last_regs = self._persistent._last_regs
        self._persistent._last_bitmap = bitmap
        stderr = self._persistent.consume_stderr() if self.capture_stderr else ""
        return rc, stderr

    def _run_c_forkserver(self, data: bytes) -> tuple[int, str]:
        """Forkserver via compiled C binary.

        No bitmap comes back: the exec'd child inherited __AFL_SHM_ID and
        wrote coverage straight into the SHM segment, which read_bitmap()
        reads. The child's stderr does come back, so sanitizer reports
        survive this path.
        """
        rc, stderr = self._forkserver.run_one(data)
        return rc, stderr if self.capture_stderr else ""

    def _run_c_subprocess(self, data: bytes) -> tuple[int, str]:
        if self._loader_path is None:
            return -2, "loader not initialized"
        try:
            env = os.environ.copy()
            # Float, not int(): a sub-second timeout truncated to "0" here,
            # which downstream reads as "unset" and replaces with a default.
            env["_TIMEOUT"] = f"{self.timeout:.6f}"

            if self._shim and self._shim.shim_path:
                env["_COV_SHM_PATH"] = self._shim.shim_path
            if self._bitmap_out:
                env["_COV_BITMAP_OUT"] = self._bitmap_out
            if self.coverage_env_id:
                env["__AFL_SHM_ID"] = self.coverage_env_id
                env["AFL_MAP_SIZE"] = str(self.shm_size)

            # Spawn path, not communicate(): stderr keeps a bounded tail and
            # the timeout kills the loader's session (the target included).
            rc, stderr, _pid = run_target_stdin(
                sys.executable,
                data,
                self.timeout,
                env=env,
                args=[self._loader_path, self.target, self.function_name],
            )
            return rc, stderr
        except Exception as e:
            return -2, str(e)

    def update_shm_after_resize(self, new_ptr: int, new_size: int, new_env_id: str = "") -> None:
        """Redirect coverage writes to the resized SHM segment.

        When SHM is resized, the old segment is detached and a new one allocated.
        In inprocess mode the target's constructor already attached to the old
        SHM — we must redirect it to the new one, or coverage writes go to freed memory.

        The caller (Fuzzer._handle_stall) has already updated os.environ with the
        new __AFL_SHM_ID and AFL_MAP_SIZE before calling this method.
        """
        # Detach and drop the cached old mapping so read_bitmap() re-attaches
        libc_shm.shmdt(self._shm_ptr)
        self._shm_ptr = None
        self.shm_size = new_size
        # Update coverage_env_id to the new SHM so read_bitmap() attaches
        # to the correct (new) segment, not the old (removed) one.
        if new_env_id:
            self.coverage_env_id = new_env_id

        # Persistent mode: kill and restart the subprocess so it inherits
        # the updated __AFL_SHM_ID / AFL_MAP_SIZE from os.environ.
        # The child's __afl_area was attached at load time to the old SHM;
        # patching the parent's ctypes handle does NOT reach the child.
        if self._persistent:
            self._persistent.stop()
            self._persistent.start()
            return

        # .so loader fallback: its env holds the old segment id.
        if self._forkserver:
            self._forkserver.update_shm_after_resize(self.coverage_env_id, new_size)

        # Direct mode: re-run __afl_map_shm() to update __afl_area,
        # and __afl_map_size to the new SHM.
        if self._lib is not None:
            try:
                getattr(self._lib, "__afl_map_shm")()
            except (OSError, AttributeError):
                # Fallback: patch __afl_area directly.  __afl_area points
                # at the edge TABLE, which begins SHM_METADATA_SIZE (32)
                # bytes past the raw shmat base — the header lives in
                # front of it.  Regression (2026-11-24 review): the raw
                # base pointer was stored here, so every edge write in
                # the fallback landed in the segment header instead.
                try:
                    afl_area = ctypes.c_void_p.in_dll(self._lib, "__afl_area")
                    afl_area.value = new_ptr + SHM_METADATA_SIZE
                except (ValueError, OSError):
                    pass

        # Also patch the separate shim library if loaded
        if self._shim_handle is not None:
            try:
                getattr(self._shim_handle, "__afl_map_shm")()
            except (OSError, AttributeError):
                try:
                    afl_area = ctypes.c_void_p.in_dll(self._shim_handle, "__afl_area")
                    # Same table offset as above: __afl_area is base+32,
                    # never the raw base.
                    afl_area.value = new_ptr + SHM_METADATA_SIZE
                except (ValueError, OSError):
                    pass

    @tla.entry()
    def stop(self):
        # Regression (2026-11-24 review): _run_c_direct_lite installs its
        # SIGALRM handler once (install-once is the design — per-call
        # signal() would tax the hot path) and stashes the previous
        # disposition in _old_alarm_handler, but nothing ever restored it:
        # the displaced disposition leaked for the process lifetime.
        # Restore it here, but only if ours is still the installed handler
        # — something else may have installed its own since, and
        # restoring over that would trade one leak for a stomp.
        if getattr(self, "_alarm_handler", None) is not None:
            try:
                if signal.getsignal(signal.SIGALRM) is self._alarm_handler:
                    signal.signal(signal.SIGALRM, self._old_alarm_handler)
            except (OSError, ValueError, TypeError):
                pass
            self._alarm_handler = None
            self._old_alarm_handler = None
        self._func = None
        self._lib = None
        self._func_ptr = None
        self._image.close()
        self._image = NO_IMAGE
        self._unbind_guard()
        self._c_buf = None
        self._heap.close()
        if self._arena is not None:
            self._arena.close()
        self._stderr.close()
        # Our attach of the owner's segment: kept, it outlives the owner's rmid.
        libc_shm.shmdt(self._shm_ptr)
        self._shm_ptr = None
        self._is_c = False
        self._shim_handle = None
        if self._persistent:
            self._persistent.stop()
            self._persistent = None
        if self._forkserver:
            self._forkserver.stop()
            self._forkserver = None
        if self._shim and self._shim.shim_path:
            cleanup_shim(self._shim.shim_path)
            self._shim = None
        if self._loader_path and os.path.exists(self._loader_path):
            with contextlib.suppress(OSError):
                os.unlink(self._loader_path)
            self._loader_path = None
        if self._bitmap_out and os.path.exists(self._bitmap_out):
            with contextlib.suppress(OSError):
                os.unlink(self._bitmap_out)
            self._bitmap_out = None

    def __del__(self):
        # Runners are often constructed and left unstopped (tests, one-shot
        # probes); a lingering loader keeps its stderr-drain thread blocked
        # forever, so the process stays multi-threaded and every later fork
        # is a deadlock/heap-corruption hazard. Clean up here as well as in
        # explicit stop() calls.
        if hasattr(self, "_persistent"):
            with contextlib.suppress(Exception):
                self.stop()
