"""Core dump capture and input extraction for crash verification.

Purpose
-------
When ``fuzzer-tool verify`` confirms a crash, this module:

1. Optionally enables OS core dumps (``RLIMIT_CORE = RLIM_INFINITE``).
2. Runs the crashing input *unguarded* (bypassing ``__afl_guarded_call``) so a real OS
   core dump is produced instead of being caught by sigsetjmp.
3. Extracts the exact input buffer from that core via GDB batch mode.
4. Cross-checks the extracted bytes against the saved ``crash_*.bin`` on disk, so
   determinism can never be lost: if the on-disk input differs from what actually
   crashed, we flag it (and warn instead of failing when a core can't be produced,
   e.g. for state-dependent crashes that only fire after thousands of fuzz
   executions).
5. Persists the extracted input as a sidecar next to the saved ``crash_*.bin``, so
   for state-dependent crashes the *actual* crashing input is always recoverable
   even if it differs from what was saved on disk.

This module is intentionally add-only: it does not modify the hot fuzz loop or the
existing ``verify`` verdict pipeline — it only augments the output with a
best-effort coredump cross-check that never changes the confirmed/not-reproduced
verdict.
"""

from __future__ import annotations

import contextlib
import mmap
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from enum import Enum
from pathlib import Path

from fuzzer_tool.core import tla

#: Exit code the child uses when it could not load/resolve the target at all
#: (distinct from a crash, which is a signal and shows as a negative returncode).
_CHILD_SETUP_ERROR = 97

#: Default libasan location; ``_libasan_path`` falls back to ``find_library``.
_DEFAULT_LIBASAN = "/usr/lib/x86_64-linux-gnu/libasan.so.8"


class CoreStatus(Enum):
    """Result of cross-checking a coredump against the saved crash input."""

    MATCHED = "matched"  # core-extracted bytes == saved .bin (determinism confirmed)
    MISMATCH = "mismatch"  # core-extracted bytes != saved .bin (non-deterministic crash)
    NO_CORE = "no_core"  # no OS core available (rlimit restricted or state-dependent)
    ERROR = "error"  # GDB/dwarf unavailable or extraction failed


# TLA+ model boundary: python tools/tla_extract.py coredump --check
@tla.machine(
    state={
        "core_enabled": tla.Kind.BOOL,
        "crashed": tla.Kind.BOOL,
        "core_produced": tla.Kind.BOOL,
        "empty_input": tla.Kind.BOOL,
        "extraction_ok": tla.Kind.BOOL,
        "scan_found": tla.Kind.BOOL,
        "match": tla.Kind.BOOL,
        "error": tla.Kind.BOOL,
        "done": tla.Kind.BOOL,  # extract_from_core has run: a verdict exists
    },
    invariants={
        # MATCHED needs a core and some evidence: gdb extraction, a raw-core
        # scan hit, or the empty-input shortcut.
        "NoPrematureMatch": (
            "not (self.match and (not self.core_produced or not (self.extraction_ok"
            " or self.scan_found or self.empty_input)))"
        ),
        "CoreOrError": "not (self.error and not self.core_produced)",
        # A core exists only for a signal death (a hang/load failure/clean exit has none).
        "CoreNeedsCrash": "not (self.core_produced and not self.crashed)",
        # MISMATCH is only reachable through gdb extraction: when gdb fails the
        # scan can only confirm (MATCHED) or fail (ERROR).
        "MismatchNeedsGdb": (
            "not (self.done and self.core_produced and not self.error and not self.match"
            " and not self.extraction_ok)"
        ),
        "ErrorExcludesMatch": "not (self.error and self.match)",
    },
    model={},
    ignore=(
        "os.",
        "resource.",
        "subprocess.",
        "Path.",
        "ctypes.",
        "textwrap.",
        "tempfile.",
        "mmap.",
    ),
    init=tla.Init.ASSUMED,
    assume={
        "core_enabled": False,
        "crashed": False,
        "core_produced": False,
        "empty_input": False,
        "extraction_ok": False,
        "scan_found": False,
        "match": False,
        "error": False,
        "done": False,
    },
)
class CoredumpCrosscheck:
    """Coredump cross-check pipeline model (mirrors ``cross_verify_with_extracted``).

    Each step toggles a BOOL field; outcomes (child signal death, core written,
    empty saved input, gdb success, byte match, raw-core scan hit) are
    nondeterministic. Routing, in implementation order:

    1. no core -> NO_CORE;
    2. empty saved input -> MATCHED (nothing to compare);
    3. gdb extraction ok -> MATCHED or MISMATCH by byte comparison;
    4. gdb failed -> raw-core scan: hit -> MATCHED, miss -> ERROR.

    The invariants ensure MATCHED has evidence, MISMATCH needs gdb, and a core
    implies a crash.
    """

    @tla.entry()
    def enable_core_dumps(self) -> None:
        """Enable OS core dumps (set RLIMIT_CORE to unlimited)."""
        self.core_enabled = True

    @tla.entry()
    def run_unguarded(self) -> None:
        """Run the target's fuzz_shm_run unguarded: a signal death sets
        ``crashed``, and only then may a core be produced."""
        self.crashed = self._crashed()
        self.core_produced = False
        self.empty_input = False
        self.extraction_ok = False
        self.scan_found = False
        self.match = False
        self.error = False
        self.done = False
        if self.crashed:
            self.core_produced = self._core_produced()

    @tla.entry()
    def extract_from_core(self) -> None:
        """Extract the input from the core (see the class docstring for routing)."""
        self.empty_input = False
        self.extraction_ok = False
        self.scan_found = False
        self.match = False
        self.error = False
        self.done = True
        if self.core_produced:
            self.empty_input = self._empty_input()
            if self.empty_input:
                self.match = True
            else:
                self.extraction_ok = self._extraction_ok()
                if self.extraction_ok:
                    self.match = self._match()
                else:
                    self.scan_found = self._scan_found()
                    if self.scan_found:
                        self.match = True
                    else:
                        self.error = True
        # else: no core produced -> status NO_CORE (no error)

    @tla.opaque(True, False)
    def _crashed(self) -> bool:
        """Nondeterministic: whether the child died of a signal."""
        return True

    @tla.opaque(True, False)
    def _core_produced(self) -> bool:
        """Nondeterministic: whether the OS core dump was produced."""
        return True

    @tla.opaque(True, False)
    def _empty_input(self) -> bool:
        """Nondeterministic: whether the saved ``.bin`` is empty."""
        return True

    @tla.opaque(True, False)
    def _extraction_ok(self) -> bool:
        """Nondeterministic: whether GDB extraction succeeded."""
        return True

    @tla.opaque(True, False)
    def _match(self) -> bool:
        """Nondeterministic: whether gdb-extracted bytes matched the saved .bin."""
        return True

    @tla.opaque(True, False)
    def _scan_found(self) -> bool:
        """Nondeterministic: whether the raw-core scan found the saved bytes."""
        return True

    def cross_verify(self) -> str:
        """Return the pipeline verdict based on the current state.

        Returns one of: NO_CORE, ERROR, MATCHED, MISMATCH.
        """
        if not self.core_produced:
            return "NO_CORE"
        if self.error:
            return "ERROR"
        if self.match:
            return "MATCHED"
        return "MISMATCH"


# TLA+ model boundary: python tools/tla_extract.py coredump_trigger --check
# Hard Rule 64 model of the --save-core trigger: Fuzzer.save_crash (the one choke point
# every crash path funnels through) -> Fuzzer._dump_crash_core. It mirrors those two
# methods by hand; each method names the one it mirrors. The cross-check verdicts are
# CoredumpCrosscheck above; this is only "does a saved crash get a dump attempt, and does
# a missing core say why".
@tla.machine(
    state={
        "_configured": tla.Kind.BOOL,
        "_enabled": tla.Kind.BOOL,  # Fuzzer.save_core
        "_novel": tla.Kind.BOOL,  # ghost: this crash got a file name (corpus_manager.save_crash)
        "_attempted": tla.Kind.BOOL,  # ghost: _dump_crash_core ran for it
        "_core": tla.Kind.BOOL,  # a core was copied beside the crash file
        "_told": tla.Kind.BOOL,  # a [!coredump] line said why there is no core
        "_armed": tla.Kind.BOOL,  # Fuzzer._core_armed: seed calibration finished
        "_queued": tla.Kind.BOOL,  # Fuzzer._deferred_cores is not empty
        "_ended": tla.Kind.BOOL,  # run() left its main try (done, Ctrl-C or an error)
    },
    invariants={
        # A novel crash with --save-core on always reaches the dump, whichever pass found it
        # (the gate on a "calibration finished" flag lost the seed-replay and calibration ones).
        # A crash found before arming waits in the queue instead.
        "NoCrashWithoutAttempt": (
            "not (self._novel and self._enabled and not self._attempted and not self._queued)"
        ),
        # A run that ends before arming still says why its queued crashes have no core.
        "NoLostDeferred": "not (self._ended and self._queued)",
        "NoDumpWhenDisabled": "not (self._attempted and not self._enabled)",
        "NoDumpForKnownCrash": "not (self._attempted and not self._novel)",
        # An attempt ends in a core or a printed reason, never silently.
        "NoSilentSkip": "not (self._attempted and not self._core and not self._told)",
    },
    init=tla.Init.ASSUMED,
)
class CoreDumpTrigger:
    def __init__(self) -> None:
        self._configured = False
        self._enabled = False
        self._novel = False
        self._attempted = False
        self._core = False
        self._told = False
        self._armed = False
        self._queued = False
        self._ended = False

    @tla.opaque(True, False)
    def _choice(self) -> bool:
        """An environment outcome the model does not decide."""
        raise NotImplementedError("model-only: tla_extract picks the outcome")

    def _reset(self) -> None:
        self._novel = False
        self._attempted = False
        self._core = False
        self._told = False

    def _dump(self) -> None:
        """Fuzzer._dump_crash_core: run the input unguarded, copy the core or say why not."""
        self._attempted = True
        if self._choice():  # the child died on a signal
            if self._choice():  # _collect_core found a core
                self._core = True
            else:
                self._told = True  # its note is appended to the child's stderr
        else:  # timeout, exec failure or a clean exit (stderr may be empty: still say why)
            self._told = True

    def save_crash(self) -> None:
        """Fuzzer.save_crash: dump for a novel crash only; queue it before arming."""
        self._novel = self._choice()  # corpus_manager.save_crash returned a name
        if self._novel and self._enabled:
            if self._armed:
                self._dump()
            else:
                self._queued = True

    @tla.entry(tla.Phase.CALL, requires="self._configured and not self._armed and not self._ended")
    def arm(self) -> None:
        """Fuzzer._arm_core_dumps: after seed calibration, dump the queued crashes."""
        self._armed = True
        if self._enabled and self._queued:
            self._reset()  # the ghosts now follow the queued crash, which was novel
            self._novel = True
            self._dump()
        self._queued = False

    @tla.entry(tla.Phase.CALL, requires="self._configured and not self._ended")
    def end(self) -> None:
        """run() leaves its main try: finished, Ctrl-C, or an error mid-calibration."""
        self._ended = True
        self._drop_deferred()

    def _drop_deferred(self) -> None:
        """Fuzzer._drop_deferred_cores: a queued crash says why it has no core."""
        if self._queued:
            self._reset()
            self._told = True
        self._queued = False

    @tla.entry(tla.Phase.CALL, requires="not self._configured")
    def configure(self) -> None:
        self._enabled = self._choice()
        self._configured = True

    @tla.entry(tla.Phase.CALL, requires="self._configured and not self._armed and not self._ended")
    def crash_seed_replay(self) -> None:
        self._reset()
        self.save_crash()

    @tla.entry(tla.Phase.CALL, requires="self._configured and not self._armed and not self._ended")
    def crash_calibration(self) -> None:
        self._reset()
        self.save_crash()

    @tla.entry(tla.Phase.CALL, requires="self._armed and not self._ended")
    def crash_mutation(self) -> None:
        self._reset()
        self.save_crash()

    @tla.entry(tla.Phase.CALL, requires="self._armed and not self._ended")
    def crash_tcp_ingest(self) -> None:
        self._reset()
        self.save_crash()

    @tla.entry(tla.Phase.CALL, requires="self._armed and not self._ended")
    def crash_trim(self) -> None:
        self._reset()
        self.save_crash()

    @tla.entry(tla.Phase.CALL, requires="self._armed and not self._ended")
    def crash_lite(self) -> None:
        self._reset()
        self.save_crash()


def enable_core_dumps() -> None:
    """Set ``RLIMIT_CORE`` to unlimited so an aborting process dumps a core.

    Best-effort: environments that restrict rlimits (containers, seccomp, sysctl)
    will silently not produce cores. That's fine — we treat it as a
    ``NO_CORE`` status and warn rather than failing.
    """
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_CORE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


def _merge_asan_options(existing: str) -> str:
    """Build an ``ASAN_OPTIONS`` string, preserving user-specified keys.

    ASAN defaults to ``abort_on_error=0`` and ``disable_coredump=1``, so an
    erroring process exits instead of aborting (and dumping a core). We force
    ``abort_on_error=1`` and ``disable_coredump=0``. ``detect_leaks`` defaults
    to 0 (a user-supplied value is kept): LeakSanitizer reports CPython/ctypes
    allocations at clean exit and would abort a non-crashing run, producing a
    bogus crash + core.
    """
    opts: dict[str, str] = {}
    for part in existing.split(","):
        k, sep, v = part.partition("=")
        if sep and k.strip() not in ("abort_on_error", "disable_coredump"):
            opts[k.strip()] = v.strip()
    opts["abort_on_error"] = "1"
    opts["disable_coredump"] = "0"
    opts.setdefault("detect_leaks", "0")
    return ",".join(f"{k}={v}" for k, v in opts.items())


#: Python helper run with ``python -c`` (no file on disk) that performs the
#: unguarded direct call in a child, so a crash kills only the child (dumping a
#: core) while the parent (verify) survives. Exit ``_CHILD_SETUP_ERROR`` means
#: the target could not be loaded; a crash is a signal (negative returncode).
_CHILD_SCRIPT = textwrap.dedent(f"""\
    import ctypes, sys

    try:
        lib = ctypes.CDLL(sys.argv[1])
        fn = getattr(lib, sys.argv[2])
        with open(sys.argv[3], "rb") as f:
            data = f.read()
    except (OSError, AttributeError) as e:
        print("coredump child setup failed: %s" % e, file=sys.stderr)
        sys.exit({_CHILD_SETUP_ERROR})
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)

    # NO __afl_guarded_call: a SIGSEGV/SIGABRT kills this child and (if
    # RLIMIT_CORE was enabled in the parent) writes an OS core dump.
    fn(buf, len(data))
    sys.exit(0)
""")


def _libasan_path() -> str | None:
    """Locate libasan for LD_PRELOAD (existence check, then ``find_library``)."""
    if os.path.exists(_DEFAULT_LIBASAN):
        return _DEFAULT_LIBASAN
    import ctypes.util

    return ctypes.util.find_library("asan")


def _target_needs_preload(target: str) -> bool:
    """True when *target* references libasan without defining it.

    A statically linked ASAN runtime (symbol defined) or a non-ASAN target
    needs no preload; preloading anyway would make non-ASAN runs abort.
    """
    try:
        r = subprocess.run(["nm", "-D", str(target)], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    if r.returncode != 0:
        return False
    for line in r.stdout.decode(errors="replace").splitlines():
        parts = line.split()
        if parts and parts[-1] == "__asan_init":
            return len(parts) == 2 and parts[0] == "U"
    return False


def _core_pattern() -> str | None:
    """Return ``/proc/sys/kernel/core_pattern`` (stripped), or None if unreadable."""
    try:
        return Path("/proc/sys/kernel/core_pattern").read_text().strip()
    except OSError:
        return None


def _uses_systemd_coredump(pattern: str | None) -> bool:
    """True when cores are piped to systemd-coredump and ``coredumpctl`` exists."""
    return (
        pattern is not None
        and pattern.startswith("|")
        and "systemd-coredump" in pattern
        and (shutil.which("coredumpctl") is not None)
    )


def core_pattern_warning() -> str | None:
    """Return a reason a core can not be captured, else None.

    A relative pattern (``core``) lands in the child's cwd. A pipe to
    systemd-coredump is captured through ``coredumpctl`` when it is installed.
    Any other pipe (apport) or an absolute path sends cores somewhere this
    module does not look, which would show up as a permanent ``NO_CORE``.
    """
    pattern = _core_pattern()
    if pattern is None or _uses_systemd_coredump(pattern):
        return None
    if pattern.startswith("|"):
        return f"core_pattern is piped ({pattern.split()[0]}): cores are not written to cwd"
    if pattern.startswith("/"):
        return f"core_pattern is an absolute path ({pattern}): cores are not written to cwd"
    return None


def _latest_core_in(directory: Path, pid: int | None = None) -> Path | None:
    """Pick the core of the crashed process from *directory*, else None.

    With a ``%p``/``%t`` ``core_pattern`` and a target that forks, several cores
    can sit in the directory. A file whose name carries *pid* as a whole number
    (``core.1234``) is the child we spawned and wins; otherwise the newest.
    """
    candidates = [p for p in directory.glob("core*") if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        return None
    if pid is not None:
        token = re.compile(rf"(?<!\d){pid}(?!\d)")
        own = [p for p in candidates if token.search(p.name)]
        if own:
            candidates = own
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _coredumpctl_core(pid: int, dest: Path, wait: float = 5.0) -> bool:
    """Fetch the core of *pid* from systemd-coredump into *dest*; True on success.

    systemd-coredump stores the core asynchronously after the crash, so poll
    briefly. Never raises: any failure means ``NO_CORE``.
    """
    deadline = time.monotonic() + wait
    while True:
        try:
            r = subprocess.run(
                ["coredumpctl", "dump", str(pid), "--output", str(dest)],
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if r.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


#: gdb script run after the core is loaded. It reads the first two arguments of
#: the innermost ``fuzz_shm_run`` frame (pointer, length) whatever they are
#: named, and dumps ``[ptr, ptr+len)``. ``@OUT@`` is replaced by a repr() path.
_GDB_SCRIPT = textwrap.dedent("""\
    set pagination off
    frame function fuzz_shm_run
    python
    import gdb
    f = gdb.selected_frame()
    b = f.block()
    while b.function is None:
        b = b.superblock
    args = [s for s in b if s.is_argument]
    ptr = int(f.read_var(args[0]).cast(gdb.lookup_type("unsigned long")))
    size = int(f.read_var(args[1]).cast(gdb.lookup_type("unsigned long")))
    gdb.execute("dump binary memory %s 0x%x 0x%x" % (@OUT@, ptr, ptr + size))
    end
""")


def _extract_from_core_gdb(core_path: Path, binary: Path) -> bytes | None:
    """Extract the input buffer from a core dump via GDB (mockable for tests).

    *binary* must be the core's main executable (for ctypes targets that is the
    Python interpreter, not the ``.so``; shared libraries are located from the
    core's notes). Walks to the innermost ``fuzz_shm_run`` frame and dumps the
    ``size`` bytes at ``buf`` (``dump binary memory FILE buf buf+size``).

    Returns the extracted bytes, or ``None`` on any failure (GDB missing,
    frame not found, dump failed). GDB's stdout is never parsed.
    """
    if not core_path.exists() or not binary.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="fuzzer_gdb_") as tmp:
        out = Path(tmp) / "extracted.bin"
        script = Path(tmp) / "extract.gdb"
        script.write_text(_GDB_SCRIPT.replace("@OUT@", repr(str(out))))
        try:
            result = subprocess.run(
                ["gdb", "-batch", "-nx", "-x", str(script), str(binary), str(core_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0 or not out.exists():
            return None
        return out.read_bytes()


def _extract_from_core_fallback(core_path: Path, saved_data: bytes) -> bytes | None:
    """Scan the raw core file for *saved_data* (C-speed ``find`` over an mmap).

    Fallback when GDB frame extraction fails. Returns *saved_data* when the
    bytes occur anywhere in the core image, else ``None``.
    """
    if not saved_data:
        return None
    try:
        with core_path.open("rb") as fh:
            if os.fstat(fh.fileno()).st_size < len(saved_data):
                return None
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return saved_data if mm.find(saved_data) != -1 else None
    except (OSError, ValueError):
        return None


def cross_verify_with_extracted(
    core_path: Path | None,
    binary: Path,
    saved_data: bytes,
) -> tuple[CoreStatus, bytes | None]:
    """Cross-check a coredump against the saved ``crash_*.bin``; return extracted bytes.

    Returns ``(status, extracted_bytes)``:
    * ``MATCHED`` — extracted bytes == saved bytes (determinism confirmed)
    * ``MISMATCH`` — extracted bytes != saved bytes (state-dependent crash)
    * ``NO_CORE`` — no core dump available
    * ``ERROR`` — core exists but extraction failed
    """
    if core_path is None:
        return CoreStatus.NO_CORE, None

    if not saved_data:
        return CoreStatus.MATCHED, b""

    extracted = _extract_from_core_gdb(core_path, binary)
    if extracted is None:
        extracted = _extract_from_core_fallback(core_path, saved_data)
        status = CoreStatus.MATCHED if extracted is not None else CoreStatus.ERROR
        return status, extracted

    if extracted == saved_data:
        return CoreStatus.MATCHED, extracted
    return CoreStatus.MISMATCH, extracted


def _run_child(
    cmd: list[str],
    env: dict[str, str],
    cwd: str,
    timeout: float,
    stdin_data: bytes | None = None,
) -> tuple[int, str, int] | None:
    """Run *cmd*; return ``(returncode, stderr, pid)``, or None on timeout (child killed)."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
    )
    try:
        _, err = proc.communicate(input=stdin_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return None
    return proc.returncode, err.decode(errors="replace")[:2000], proc.pid


def _collect_core(tmpdir: Path, pid: int) -> tuple[Path | None, str]:
    """Persist the core of *pid* outside *tmpdir*; return ``(path, note)``.

    Looks in *tmpdir* (relative ``core_pattern``), then asks systemd-coredump.
    The returned file is unique under the system temp dir and **the caller must
    delete it**. ``note`` is non-empty only when a core existed but could not be
    saved.
    """
    fd, dest_name = tempfile.mkstemp(prefix="fuzzer_core_")
    os.close(fd)
    dest = Path(dest_name)
    core = _latest_core_in(tmpdir, pid)
    try:
        if core is not None:
            shutil.copyfile(core, dest)
            return dest, ""
        if _uses_systemd_coredump(_core_pattern()) and _coredumpctl_core(pid, dest):
            return dest, ""
    except OSError as e:
        dest.unlink(missing_ok=True)
        return None, f"core copy failed: {e}"
    dest.unlink(missing_ok=True)
    return None, ""


def run_direct_no_guard(
    target: str,
    data: bytes,
    func_name: str = "fuzz_shm_run",
    timeout: float = 5,
) -> tuple[bool, Path | None, str]:
    """Run *target*'s ``func_name`` *directly* (no ``__afl_guarded_call``).

    Because we bypass the guard, a crash kills the *child* process and writes
    an OS core dump (when ``RLIMIT_CORE`` was enabled in this process before
    spawning). The parent survives so ``verify`` can continue.

    Returns ``(crashed, core_path, stderr)``. ``crashed`` is True only when the
    child was killed by a signal; a load failure, a Python error or a hang is
    not a crash. ``core_path`` is a unique file under the system temp dir that
    **the caller must delete** after use (``None`` when no core was produced).
    """
    with tempfile.TemporaryDirectory(prefix="fuzzer_coredump_") as td:
        tmpdir = Path(td)
        # The child runs with cwd=td, so a relative target would not resolve.
        target = os.path.abspath(target)
        input_path = tmpdir / "input.bin"
        input_path.write_bytes(data)
        env = {
            **os.environ,
            "_COV_SHM_PATH": "",
            "ASAN_OPTIONS": _merge_asan_options(os.environ.get("ASAN_OPTIONS", "")),
        }
        libasan = _libasan_path() if _target_needs_preload(target) else None
        if libasan:
            prev = os.environ.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{libasan}:{prev}" if prev else libasan
        res = _run_child(
            [sys.executable, "-c", _CHILD_SCRIPT, str(target), func_name, str(input_path)],
            env,
            td,
            timeout + 3,
        )
        if res is None:
            return False, None, f"timeout after {timeout + 3:g}s (target hung)"
        rc, stderr, pid = res
        core_path, note = _collect_core(tmpdir, pid)
        if note:
            stderr = f"{stderr}\n{note}"
        return rc < 0, core_path, stderr


def run_exec_no_guard(
    target: str,
    data: bytes,
    file_mode: bool = False,
    target_args: list[str] | None = None,
    timeout: float = 5,
) -> tuple[bool, Path | None, str]:
    """Run the executable *target* on *data* so a crash leaves an OS core.

    The executable counterpart of ``run_direct_no_guard`` (a PIE cannot be
    ``dlopen``'d). The input goes to stdin, or to a temp file (``{file}`` in
    *target_args* is replaced; default ``<target> <file>``) when *file_mode*.
    Same return contract: ``crashed`` only for a signal death, ``core_path`` a
    unique temp file the caller must delete.
    """
    with tempfile.TemporaryDirectory(prefix="fuzzer_coredump_") as td:
        tmpdir = Path(td)
        env = {
            **os.environ,
            "ASAN_OPTIONS": _merge_asan_options(os.environ.get("ASAN_OPTIONS", "")),
        }
        exe = os.path.abspath(target)
        if file_mode:
            input_path = tmpdir / "input.bin"
            input_path.write_bytes(data)
            args = target_args or []
            cmd = [exe] + (
                [a.replace("{file}", str(input_path)) for a in args] if args else [str(input_path)]
            )
            stdin_data = None
        else:
            cmd, stdin_data = [exe], data
        try:
            res = _run_child(cmd, env, td, timeout + 3, stdin_data)
        except OSError as e:
            return False, None, f"exec failed: {e}"
        if res is None:
            return False, None, f"timeout after {timeout + 3:g}s (target hung)"
        rc, stderr, pid = res
        core_path, note = _collect_core(tmpdir, pid)
        if note:
            stderr = f"{stderr}\n{note}"
        return rc < 0, core_path, stderr
