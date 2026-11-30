"""Unit + real-process tests for the coredump adapter.

The GDB path and the unguarded child run for real (clang + gdb); only the pure
routing logic is mocked. Cores need a relative ``core_pattern``; hosts that pipe
cores (systemd-coredump, apport) skip the core-dependent tests.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import fuzzer_tool.adapters.coredump as cd
from fuzzer_tool.adapters.coredump import (
    CoreStatus,
    core_pattern_warning,
    cross_verify,
    cross_verify_with_extracted,
    enable_core_dumps,
    run_direct_no_guard,
)
from tests.conftest import requires_clang
from tests.test_regression_shim_audit import _build

_GDB = shutil.which("gdb")
requires_gdb = pytest.mark.skipif(not _GDB, reason="gdb not installed")
requires_cores = pytest.mark.skipif(
    core_pattern_warning() is not None, reason="core_pattern does not write cores to cwd"
)

# Null write when the first input byte is 'C'. Parameter names deliberately
# differ from the repo's usual buf/size: extraction must not depend on them.
_CRASH_SRC = """
#include <stddef.h>
int fuzz_shm_run(const unsigned char *d, size_t n) {
    volatile int *p = 0;
    if (n && d[0] == 'C') *p = 1;
    return 0;
}
"""
_HANG_SRC = """
#include <stddef.h>
int fuzz_shm_run(const unsigned char *d, size_t n) { for (;;) {} return 0; }
"""


def _so(tmp_path: Path, name: str, src: str) -> Path:
    sub = tmp_path / name
    sub.mkdir()
    return _build(sub, src, "-fsanitize-coverage=trace-pc-guard", shared=True, asan=True)


@pytest.fixture
def crash_so(tmp_path) -> Path:
    return _so(tmp_path, "crash", _CRASH_SRC)


@pytest.fixture
def cores():
    """Collect core files a test creates and delete them afterwards."""
    made: list[Path] = []
    yield made
    for p in made:
        p.unlink(missing_ok=True)


def _fake(tmp_path: Path, data: bytes = b"xx") -> Path:
    p = tmp_path / "core.fake"
    p.write_bytes(data)
    return p


# --- enable_core_dumps / options -------------------------------------------


def test_enable_core_dumps_does_not_raise():
    enable_core_dumps()


def test_merge_asan_options_keeps_user_keys_and_forces_core():
    out = dict(
        kv.split("=")
        for kv in cd._merge_asan_options("detect_leaks=1,abort_on_error=0,x=y").split(",")
    )
    assert out["abort_on_error"] == "1"
    assert out["disable_coredump"] == "0"
    assert out["detect_leaks"] == "1"  # user value kept
    assert out["x"] == "y"


def test_merge_asan_options_disables_leaks_by_default():
    """LSan would abort a clean run and fake a crash (adversarial default)."""
    assert "detect_leaks=0" in cd._merge_asan_options("")


# --- cross_verify routing (GDB mocked) -------------------------------------


def test_cross_verify_none_core_is_no_core():
    assert cross_verify(None, Path("/dev/null"), b"anything") == CoreStatus.NO_CORE


def test_cross_verify_empty_saved_is_matched(tmp_path):
    assert cross_verify(_fake(tmp_path), Path("/dev/null"), b"") == CoreStatus.MATCHED


def test_cross_verify_match(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"C")
    assert cross_verify(_fake(tmp_path), Path("/dev/null"), b"C") == CoreStatus.MATCHED


def test_cross_verify_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"X")
    assert cross_verify(_fake(tmp_path), Path("/dev/null"), b"C") == CoreStatus.MISMATCH


def test_cross_verify_gdb_failure_falls_back_to_scan(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: None)
    core = _fake(tmp_path, b"\x00\x01header-NEEDLE-tail")
    assert cross_verify_with_extracted(core, Path("/dev/null"), b"NEEDLE") == (
        CoreStatus.MATCHED,
        b"NEEDLE",
    )
    assert cross_verify(core, Path("/dev/null"), b"absent") == CoreStatus.ERROR


# --- fallback scan ----------------------------------------------------------


def test_scan_finds_at_edges_and_rejects_absent(tmp_path):
    core = _fake(tmp_path, b"ABCxyz")
    assert cd._extract_from_core_fallback(core, b"ABC") == b"ABC"
    assert cd._extract_from_core_fallback(core, b"xyz") == b"xyz"
    assert cd._extract_from_core_fallback(core, b"Abc") is None
    assert cd._extract_from_core_fallback(core, b"ABCxyz!") is None  # longer than core
    assert cd._extract_from_core_fallback(core, b"") is None
    assert cd._extract_from_core_fallback(tmp_path / "missing", b"A") is None
    assert cd._extract_from_core_fallback(_fake(tmp_path, b""), b"A") is None  # mmap of empty file


# --- hostile gdb output (adversarial) --------------------------------------


def test_gdb_banner_is_never_parsed_as_input(monkeypatch, tmp_path):
    """Regression: GDB stdout (``GNU gdb`` -> hex run ``db``) was returned as the input."""

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd, 0, 'GNU gdb (GDB) 13.1\n$1 = (unsigned char *) 0x5556f2a3b4c5 "C"\n$2 = 1\n', ""
        )

    monkeypatch.setattr(cd.subprocess, "run", fake_run)
    assert cd._extract_from_core_gdb(_fake(tmp_path), Path(sys.executable)) is None


def test_gdb_failure_and_timeout_return_none(monkeypatch, tmp_path):
    core = _fake(tmp_path)
    monkeypatch.setattr(
        cd.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "err")
    )
    assert cd._extract_from_core_gdb(core, Path(sys.executable)) is None

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 30)

    monkeypatch.setattr(cd.subprocess, "run", boom)
    assert cd._extract_from_core_gdb(core, Path(sys.executable)) is None


def test_gdb_script_dumps_base_plus_size():
    """Regression: the end address was ``size`` (a length), not ``ptr + size``."""
    assert "ptr, ptr + size" in cd._GDB_SCRIPT


# --- run_direct_no_guard: real processes -----------------------------------


@requires_clang
@requires_cores
def test_crash_sets_crashed_and_produces_core(crash_so, cores):
    enable_core_dumps()
    crashed, core, _ = run_direct_no_guard(str(crash_so), b"C")
    if core:
        cores.append(core)
    assert crashed is True
    assert core is not None and core.stat().st_size > 0


@requires_clang
def test_benign_input_is_not_a_crash(crash_so, cores):
    """Falsification: a clean run (LSan off) is not a crash and writes no core."""
    enable_core_dumps()
    crashed, core, stderr = run_direct_no_guard(str(crash_so), b"A")
    if core:
        cores.append(core)
    assert crashed is False, stderr
    assert core is None


def test_missing_target_is_not_a_crash():
    crashed, core, stderr = run_direct_no_guard("/nonexistent/none.so", b"C")
    assert (crashed, core) == (False, None)
    assert "setup failed" in stderr


@requires_clang
def test_hang_does_not_raise_and_leaves_no_tempdir(tmp_path):
    """Regression: TimeoutExpired escaped and leaked /tmp/fuzzer_coredump_*."""
    import glob
    import tempfile

    so = _so(tmp_path, "hang", _HANG_SRC)
    before = set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_coredump_*"))
    crashed, core, stderr = run_direct_no_guard(str(so), b"x", timeout=0.5)
    after = set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_coredump_*"))
    assert (crashed, core) == (False, None)
    assert "timeout" in stderr
    assert after <= before


def test_no_fixed_tmp_paths_remain():
    src = Path(cd.__file__).read_text()
    assert "/tmp/fuzzer_coredump_child.py" not in src
    assert "/tmp/fuzzer_coredump_extracted.bin" not in src


# --- end to end: real gdb ---------------------------------------------------


@requires_clang
@requires_gdb
@requires_cores
def test_gdb_extracts_exact_input_and_detects_mismatch(crash_so, cores):
    """The headline capability: gdb returns the consumed bytes; a differing .bin is MISMATCH."""
    enable_core_dumps()
    data = b"CAB\x00\xff"
    _, core, _ = run_direct_no_guard(str(crash_so), data)
    assert core is not None
    cores.append(core)
    exe = Path(sys.executable)

    assert cd._extract_from_core_gdb(core, exe) == data
    assert cross_verify_with_extracted(core, exe, data) == (CoreStatus.MATCHED, data)
    # Falsification: saved .bin differs from what actually crashed.
    assert cross_verify_with_extracted(core, exe, b"CXX") == (CoreStatus.MISMATCH, data)
