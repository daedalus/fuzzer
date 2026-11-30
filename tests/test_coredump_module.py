"""Unit tests for the coredump adapter module.

Covers the pure-Python / mockable functions; the GDB-backed extraction and the
CLI wiring are exercised by the integration test in
``test_verify_coredump_cli.py``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from fuzzer_tool.adapters.coredump import (
    CoreStatus,
    cross_verify,
    enable_core_dumps,
    run_direct_no_guard,
)

_CLANG = shutil.which("clang")
_GDB = shutil.which("gdb")

# Same crash SO pattern as test_regression_verify_so_target.py: null write when
# the first input byte is 'C'.
_CRASH_SRC = r"""
#include <stddef.h>
int fuzz_shm_run(const unsigned char *d, size_t n) {
    if (n && d[0] == 'C') { volatile int *p = 0; *p = 1; }
    return 0;
}
"""


def _build_so(tmp_path: Path, src: str) -> Path:
    """Compile *src* into a shared object with the AFL shim included."""
    sub = tmp_path / "build"
    sub.mkdir(exist_ok=True)
    c = sub / "t.c"
    c.write_text(src)
    out = sub / "t.so"
    shim = "/home/dclavijo/my_code/fuzzer-new/src/fuzzer_tool/adapters/afl_shim.c"
    cc = [
        "clang",
        "-O1",
        "-g",
        "-fno-omit-frame-pointer",
        "-fsanitize=address",
        "-shared",
        "-fPIC",
        "-include",
        shim,
        str(c),
        "-o",
        str(out),
    ]
    r = subprocess.run(cc, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


# ---------------------------------------------------------------------------
# enable_core_dumps
# ---------------------------------------------------------------------------


def test_enable_core_dumps_does_not_raise():
    """enable_core_dumps() must never raise, even under restricted rlimits."""
    enable_core_dumps()  # should be a no-op or set rlimit; never raises


# ---------------------------------------------------------------------------
# cross_verify — routing / pure logic (GDB mocked)
# ---------------------------------------------------------------------------


def test_cross_verify_none_core_is_no_core():
    """cross_verify(None, ...) short-circuits to NO_CORE without touching GDB."""
    assert cross_verify(None, Path("/dev/null"), b"anything") == CoreStatus.NO_CORE


def test_cross_verify_empty_saved_is_matched():
    """An empty saved input trivially matches (nothing to compare)."""
    assert cross_verify(Path("/tmp/fake_core"), Path("/dev/null"), b"") == CoreStatus.MATCHED


def test_cross_verify_match(monkeypatch):
    """Extracted bytes == saved bytes → MATCHED."""
    import fuzzer_tool.adapters.coredump as cd

    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"C")
    assert cross_verify(Path("/tmp/fake_core"), Path("/dev/null"), b"C") == CoreStatus.MATCHED


def test_cross_verify_mismatch(monkeypatch):
    """Extracted bytes != saved bytes → MISMATCH."""
    import fuzzer_tool.adapters.coredump as cd

    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"X")
    assert cross_verify(Path("/tmp/fake_core"), Path("/dev/null"), b"C") == CoreStatus.MISMATCH


def test_cross_verify_extract_failure_is_error(monkeypatch):
    """GDB returns None (unavailable) → ERROR, never a crash."""
    import fuzzer_tool.adapters.coredump as cd

    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: None)
    assert cross_verify(Path("/tmp/fake_core"), Path("/dev/null"), b"C") == CoreStatus.ERROR


# ---------------------------------------------------------------------------
# run_direct_no_guard — real subprocess fork (needs clang)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _CLANG, reason="clang required to build the .so")
def test_run_direct_no_guard_crashes(tmp_path):
    """An unguarded direct call on a crashing SO kills the child (no clean exit)."""
    so = _build_so(tmp_path, _CRASH_SRC)
    data = b"C"  # triggers the null write
    crashed, core_path, stderr = run_direct_no_guard(str(so), data, timeout=5)

    # The child must NOT have exited cleanly: either a signal exit code or a core.
    assert crashed or core_path is not None, (
        f"expected a crash; crashed={crashed} core={core_path} stderr={stderr[:200]}"
    )


@pytest.mark.skipif(not (_CLANG and _GDB), reason="clang + gdb required")
def test_run_direct_no_guard_produces_core(tmp_path):
    """With RLIMIT_CORE enabled, the unguarded crash writes an OS core dump."""
    enable_core_dumps()
    so = _build_so(tmp_path, _CRASH_SRC)
    crashed, core_path, _ = run_direct_no_guard(str(so), b"C", timeout=5)

    assert crashed, "expected the child to crash"
    assert core_path is not None, "expected an OS core dump in /tmp"
    assert core_path.stat().st_size > 0
    # Hygiene: clean up the core we just produced.
    core_path.unlink(missing_ok=True)
