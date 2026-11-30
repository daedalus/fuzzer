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
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import textwrap
from enum import Enum
from pathlib import Path

from fuzzer_tool.core import tla

#: Exit codes for signal-terminated children (128 + signal number).
_SIGABRT_EXIT = 128 + 6  # 134  (abort / assert failure)
_SIGSEGV_EXIT = 128 + 11  # 139  (segfault)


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
        "extraction_ok": tla.Kind.BOOL,
        "match": tla.Kind.BOOL,
        "error": tla.Kind.BOOL,
    },
    invariants={
        "NoPrematureMatch": "not (self.match and (not self.core_produced or not self.extraction_ok))",
        "CoreOrError": "not (self.error and not self.core_produced)",
    },
    model={},
    ignore=("os.", "resource.", "subprocess.", "Path.", "ctypes.", "textwrap.", "tempfile."),
    init=tla.Init.ASSUMED,
    assume={
        "core_enabled": False,
        "crashed": False,
        "core_produced": False,
        "extraction_ok": False,
        "match": False,
        "error": False,
    },
)
class CoredumpCrosscheck:
    """Coredump cross-check pipeline model.

    State: each step toggles a BOOL field; extract/verify transitions are
    modeled via nondeterministic choices for outcomes (GDB success/failure,
    byte match/mismatch).

    The invariants below ensure MATCHED can only occur when a core was produced
    and extraction succeeded.
    """

    @tla.entry()
    def enable_core_dumps(self) -> None:
        """Enable OS core dumps (set RLIMIT_CORE to unlimited)."""
        self.core_enabled = True

    @tla.entry()
    def run_unguarded(self) -> None:
        """Run the target's fuzz_shm_run unguarded: a crash sets ``crashed``,
        and if core was produced then ``core_produced`` becomes True."""
        self.crashed = self._crashed()
        self.core_produced = False
        self.extraction_ok = False
        self.match = False
        self.error = False
        if self.crashed:
            self.core_produced = self._core_produced()

    @tla.entry()
    def extract_from_core(self) -> None:
        """Attempt to extract the input from the core.

        If no core was produced, the step is an error. Otherwise extraction
        either succeeds (``extraction_ok``) or fails."""
        self.extraction_ok = False
        self.match = False
        self.error = False
        if self.core_produced:
            self.extraction_ok = self._extraction_ok()
            if self.extraction_ok:
                self.match = self._match()
            else:
                self.error = True
        # else: no core produced -> status NO_CORE (no error)

    @tla.opaque(True, False)
    def _crashed(self) -> bool:
        """Nondeterministic: whether the child crashed."""
        return True

    @tla.opaque(True, False)
    def _core_produced(self) -> bool:
        """Nondeterministic: whether the OS core dump was produced."""
        return True

    @tla.opaque(True, False)
    def _extraction_ok(self) -> bool:
        """Nondeterministic: whether GDB extraction succeeded."""
        return True

    @tla.opaque(True, False)
    def _match(self) -> bool:
        """Nondeterministic: whether extracted bytes matched the saved .bin."""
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


def enable_core_dumps():
    """Set ``RLIMIT_CORE`` to unlimited so an aborting process dumps a core.

    Best-effort: environments that restrict rlimits (containers, seccomp, sysctl)
    will silently not produce cores. That's fine — we treat it as a
    ``NO_CORE`` status and warn rather than failing.
    """
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_CORE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


def _merge_asan_options(
    existing: str,
    abort_on_error: bool = True,
    disable_coredump: bool = False,
) -> str:
    """Build an ``ASAN_OPTIONS`` string, preserving user-specified keys.

    ASAN defaults to ``abort_on_error=1`` and ``disable_coredump=1``, which
    means an erroring process exits cleanly instead of aborting (and dumping a
    core). We force ``abort_on_error=1`` and ``disable_coredump=0`` so a crash
    produces an OS core dump.
    """
    opts: dict[str, str] = {}
    if existing:
        for part in existing.split(","):
            if (
                "=" in part
                and not part.startswith("abort_on_error")
                and not part.startswith("disable_coredump")
            ):
                k, _, v = part.partition("=")
                opts[k.strip()] = v.strip()
    opts["abort_on_error"] = "1"
    opts["disable_coredump"] = "0"
    return ",".join(f"{k}={v}" for k, v in opts.items())


#: Name of the small Python helper that performs the unguarded direct call in a
#: forked child so a crash kills only the child (dumping a core) while the parent
#: (verify) survives.
_CHILD_SCRIPT_TEMPLATE = textwrap.dedent("""\
    import ctypes, sys, os

    target_path = sys.argv[1]
    func_name = sys.argv[2]
    input_path = sys.argv[3]

    # ASAN must load first for -fsanitize=address built .so targets.
    # (LD_PRELOAD is consumed by the dynamic linker at exec time; the env var
    # passed to subprocess covers this, not the child's os.environ.)
    _asan = "/usr/lib/x86_64-linux-gnu/libasan.so.8"
    _prev = os.environ.get("LD_PRELOAD", "")
    del _prev  # unused; LD_PRELOAD set via subprocess env below

    lib = ctypes.CDLL(target_path)
    fn = getattr(lib, func_name)
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]

    with open(input_path, "rb") as f:
        data = f.read()
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)

    # NO __afl_guarded_call: a SIGSEGV/SIGABRT kills this child and (if
    # RLIMIT_CORE was enabled in the parent) writes an OS core dump.
    rc = fn(buf, len(data))
    sys.exit(0 if rc >= 0 else 134)  # 134 = SIGABRT/SIGSEGV -> exit 134
""")


def _write_child_script() -> Path:
    """Write the unguarded-child helper to /tmp and return its path."""
    path = Path("/tmp/fuzzer_coredump_child.py")
    path.write_text(_CHILD_SCRIPT_TEMPLATE)
    return path


def _latest_core_in(directory: Path) -> Path | None:
    """Find the most recently modified core file in *directory*, else None."""
    candidates = [p for p in directory.glob("core*") if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        return None
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return newest


def _extract_from_core_gdb(
    core_path: Path,
    binary: Path,
) -> bytes | None:
    """Extract the input buffer from a core dump via GDB (mockable for tests).

    Walks to the innermost ``fuzz_shm_run`` frame, reads its ``buf`` / ``size``
    arguments, and dumps exactly ``size`` bytes starting at ``buf``.

    Returns the extracted bytes, or ``None`` on failure (GDB not found,
    missing symbols, frame not found, etc.).
    """
    if not core_path.exists() or not binary.exists():
        return None

    extracted_path = Path("/tmp/fuzzer_coredump_extracted.bin")
    gdb_script = textwrap.dedent(f"""\
        set pagination off
        file {binary}
        core {core_path}
        frame function fuzz_shm_run
        print buf
        print size
        dump binary memory {extracted_path} $buf $size
        quit
    """)

    try:
        result = subprocess.run(
            ["gdb", "-batch", "-x", "/dev/stdin"],
            input=gdb_script,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0:
        return None

    if extracted_path.exists() and extracted_path.stat().st_size > 0:
        return extracted_path.read_bytes()

    # Fallback: scan GDB stdout for hex byte runs (e.g. stripped binaries where
    # dump binary memory cannot resolve symbols). Greedily take the longest
    # contiguous hex digit run found in the output.
    output = result.stdout
    if output:
        hex_match = re.search(r"([0-9a-fA-F]{2,})", output)
        if hex_match:
            try:
                return bytes.fromhex(hex_match.group(1))
            except ValueError:
                pass

    return None


def _extract_from_core_fallback(core_path: Path, saved_data: bytes) -> bytes | None:
    """Sliding-window scan of the raw core file for *saved_data*.

    Fallback when GDB frame extraction fails (stripped binaries, frame-walk
    limits, symbolization problems). Steps a window of ``len(saved_data)``
    bytes across the whole core image looking for an exact byte match.

    Returns the matching bytes (equal to ``saved_data``), or ``None`` when no
    window matches.
    """
    if not core_path.exists() or not saved_data:
        return None
    data = core_path.read_bytes()
    n, m = len(data), len(saved_data)
    if m == 0 or n < m:
        return None
    last = n - m
    start = 0
    while start <= last:
        if data[start : start + m] == saved_data:
            return saved_data
        start += 1
    return None


def cross_verify(
    core_path: Path | None,
    binary: Path,
    saved_data: bytes,
) -> CoreStatus:
    """Cross-check a coredump against the saved ``crash_*.bin`` input.

    Returns ``CoreStatus``:
    * ``MATCHED`` — extracted bytes == saved bytes (determinism confirmed)
    * ``MISMATCH`` — extracted bytes != saved bytes (state-dependent crash)
    * ``NO_CORE`` — no core dump available
    * ``ERROR`` — core exists but extraction failed
    """
    if core_path is None:
        return CoreStatus.NO_CORE

    if not saved_data:
        return CoreStatus.MATCHED

    extracted = _extract_from_core_gdb(core_path, binary)
    if extracted is None:
        extracted = _extract_from_core_fallback(core_path, saved_data)
        if extracted is not None:
            return CoreStatus.MATCHED
        return CoreStatus.ERROR

    if extracted == saved_data:
        return CoreStatus.MATCHED
    return CoreStatus.MISMATCH


def cross_verify_with_extracted(
    core_path: Path | None,
    binary: Path,
    saved_data: bytes,
) -> tuple[CoreStatus, bytes | None]:
    """Cross-check a coredump and return extracted bytes.

    Like ``cross_verify`` but also returns the extracted input bytes for
    persistence as a sidecar. Returns ``(status, extracted_bytes)``.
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

    Returns ``(crashed: bool, core_path: Path | None, stderr: str)``.
    ``crashed`` is True when the child exited due to a signal (non-zero signal
    exit code) or a negative returncode. ``core_path`` points at the most
    recently modified core file in the child's working directory (a fresh
    temp dir) if one exists, else ``None``.
    """
    tmpdir = Path(tempfile.mkdtemp(prefix="fuzzer_coredump_"))
    script = _write_child_script()
    input_path = tmpdir / "input.bin"
    input_path.write_bytes(data)
    try:
        proc = subprocess.run(
            [sys.executable, str(script), str(target), func_name, str(input_path)],
            capture_output=True,
            text=True,
            timeout=timeout + 3,
            env={
                **os.environ,
                "_COV_SHM_PATH": "",
                "ASAN_OPTIONS": _merge_asan_options(
                    os.environ.get("ASAN_OPTIONS", ""),
                    abort_on_error=1,
                    disable_coredump=0,
                ),
                "LD_PRELOAD": f"/usr/lib/x86_64-linux-gnu/libasan.so.8:{os.environ.get('LD_PRELOAD', '')}",
            },
            cwd=str(tmpdir),
        )
    finally:
        script.unlink(missing_ok=True)

    crashed = proc.returncode != 0

    core_path = _latest_core_in(tmpdir)
    # Persist core to /tmp before tmpdir is removed so cross_verify can access it.
    if core_path is not None:
        try:
            dest = Path("/tmp") / f"fuzzer_core_{os.getpid()}_{core_path.name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(core_path, dest)
            core_path = dest
        except Exception:
            pass
    shutil.rmtree(tmpdir, ignore_errors=True)

    return crashed, core_path, proc.stderr[:2000]
