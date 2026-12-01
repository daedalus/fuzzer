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
    cross_verify_with_extracted,
    enable_core_dumps,
    run_direct_no_guard,
    run_exec_no_guard,
)
from tests.conftest import requires_clang, requires_gcc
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
    assert (
        cross_verify_with_extracted(None, Path("/dev/null"), b"anything")[0] == CoreStatus.NO_CORE
    )


def test_cross_verify_empty_saved_is_matched(tmp_path):
    assert (
        cross_verify_with_extracted(_fake(tmp_path), Path("/dev/null"), b"")[0]
        == CoreStatus.MATCHED
    )


def test_cross_verify_match(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"C")
    assert (
        cross_verify_with_extracted(_fake(tmp_path), Path("/dev/null"), b"C")[0]
        == CoreStatus.MATCHED
    )


def test_cross_verify_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: b"X")
    assert (
        cross_verify_with_extracted(_fake(tmp_path), Path("/dev/null"), b"C")[0]
        == CoreStatus.MISMATCH
    )


def test_cross_verify_gdb_failure_falls_back_to_scan(monkeypatch, tmp_path):
    monkeypatch.setattr(cd, "_extract_from_core_gdb", lambda *a, **k: None)
    core = _fake(tmp_path, b"\x00\x01header-NEEDLE-tail")
    assert cross_verify_with_extracted(core, Path("/dev/null"), b"NEEDLE") == (
        CoreStatus.MATCHED,
        b"NEEDLE",
    )
    assert cross_verify_with_extracted(core, Path("/dev/null"), b"absent")[0] == CoreStatus.ERROR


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


# --- plain-gcc real-process tests (no clang, no sanitizer) ------------------


def _gcc(tmp_path: Path, name: str, src: str, *flags: str, shared: bool = True) -> Path:
    sub = tmp_path / name
    sub.mkdir()
    c = sub / "t.c"
    c.write_text(src)
    out = sub / ("t.so" if shared else "t")
    cmd = [
        "gcc",
        "-g",
        "-O0",
        *flags,
        *(["-shared", "-fPIC"] if shared else []),
        str(c),
        "-o",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


@requires_gcc
@requires_cores
def test_gcc_so_crash_core_and_benign(tmp_path, cores):
    so = _gcc(tmp_path, "so", _CRASH_SRC)
    enable_core_dumps()
    crashed, core, _ = run_direct_no_guard(str(so), b"C")
    if core:
        cores.append(core)
    assert crashed is True and core is not None
    crashed, core2, stderr = run_direct_no_guard(str(so), b"A")
    if core2:
        cores.append(core2)
    assert (crashed, core2) == (False, None), stderr


@requires_gcc
@requires_gdb
@requires_cores
def test_gcc_so_gdb_extracts_and_detects_mismatch(tmp_path, cores):
    so = _gcc(tmp_path, "so", _CRASH_SRC)
    enable_core_dumps()
    data = b"CAB\x00\xff"
    _, core, _ = run_direct_no_guard(str(so), data)
    assert core is not None
    cores.append(core)
    exe = Path(sys.executable)
    assert cd._extract_from_core_gdb(core, exe) == data
    assert cross_verify_with_extracted(core, exe, b"CXX") == (CoreStatus.MISMATCH, data)


_EXEC_SRC = """
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    char b[64]; size_t n = 0;
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : stdin;
    if (!f) return 3;
    n = fread(b, 1, sizeof b, f);
    if (n && b[0] == 'C') { volatile int *p = 0; *p = 1; }
    return 0;
}
"""


@requires_gcc
@requires_cores
@pytest.mark.parametrize("file_mode", [False, True])
def test_exec_target_crash_makes_core_and_scan_matches(tmp_path, cores, file_mode):
    """Regression (TODO a): executable targets had no core-check at all."""
    exe = _gcc(tmp_path, "exe", _EXEC_SRC, shared=False)
    enable_core_dumps()
    crashed, core, stderr = run_exec_no_guard(str(exe), b"CAB", file_mode=file_mode)
    if core:
        cores.append(core)
    assert crashed is True, stderr
    assert core is not None and core.stat().st_size > 0
    status, got = cross_verify_with_extracted(core, exe, b"CAB")
    assert (status, got) == (CoreStatus.MATCHED, b"CAB")
    # Falsification: bytes that were never input are not found in the core.
    assert cross_verify_with_extracted(core, exe, b"\xde\xad\xbe\xef" * 8)[0] == CoreStatus.ERROR


@requires_gcc
def test_exec_target_benign_and_hang_and_missing(tmp_path, cores):
    exe = _gcc(tmp_path, "exe", _EXEC_SRC, shared=False)
    enable_core_dumps()
    crashed, core, _ = run_exec_no_guard(str(exe), b"A")
    assert (crashed, core) == (False, None)
    hang = _gcc(tmp_path, "hang", "int main(void){for(;;){}}\n", shared=False)
    assert run_exec_no_guard(str(hang), b"x", timeout=0.5)[:2] == (False, None)
    crashed, core, stderr = run_exec_no_guard("/nonexistent/none", b"x")
    assert (crashed, core) == (False, None) and "exec failed" in stderr


# --- core selection by pid (TODO c) ------------------------------------------


def test_latest_core_prefers_own_pid_over_newer_foreign_core(tmp_path):
    import os

    own, other = tmp_path / "core.1234", tmp_path / "core.99999"
    own.write_bytes(b"own")
    other.write_bytes(b"other")
    os.utime(own, (1000, 1000))
    os.utime(other, (2000, 2000))  # newer, but a different process
    assert cd._latest_core_in(tmp_path, pid=1234) == own
    assert cd._latest_core_in(tmp_path, pid=None) == other
    # 1234 must not match inside 91234 / 12345 (whole-number match only).
    (tmp_path / "core.91234").write_bytes(b"x")
    (tmp_path / "core.12345").write_bytes(b"x")
    assert cd._latest_core_in(tmp_path, pid=1234) == own
    # No file carries the pid -> newest wins.
    assert cd._latest_core_in(tmp_path, pid=777) is not None


def test_latest_core_empty_dir_and_zero_byte_cores(tmp_path):
    assert cd._latest_core_in(tmp_path, pid=1) is None
    (tmp_path / "core.1").write_bytes(b"")
    assert cd._latest_core_in(tmp_path, pid=1) is None


# --- systemd-coredump capture (TODO e; fake coredumpctl, not a real host) ----


def _fake_coredumpctl(tmp_path: Path, monkeypatch, body: str) -> None:
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "coredumpctl"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}:" + __import__("os").environ["PATH"])


def test_coredumpctl_core_success(tmp_path, monkeypatch):
    # argv: dump PID --output DEST
    _fake_coredumpctl(tmp_path, monkeypatch, 'printf CORE > "$4"\n')
    dest = tmp_path / "out.core"
    assert cd._coredumpctl_core(4242, dest, wait=0) is True
    assert dest.read_bytes() == b"CORE"


def test_coredumpctl_core_failure_and_empty_output(tmp_path, monkeypatch):
    _fake_coredumpctl(tmp_path, monkeypatch, "exit 1\n")
    assert cd._coredumpctl_core(1, tmp_path / "a", wait=0) is False


def test_collect_core_falls_back_to_coredumpctl(tmp_path, monkeypatch):
    _fake_coredumpctl(tmp_path, monkeypatch, 'printf CORE > "$4"\n')
    monkeypatch.setattr(cd, "_core_pattern", lambda: "|/usr/lib/systemd/systemd-coredump %P")
    empty = tmp_path / "cwd"
    empty.mkdir()
    core, note = cd._collect_core(empty, 4242)
    assert core is not None and note == ""
    try:
        assert core.read_bytes() == b"CORE"
    finally:
        core.unlink()


def test_collect_core_without_systemd_pattern_returns_none_and_no_temp_leak(tmp_path, monkeypatch):
    import glob
    import tempfile

    monkeypatch.setattr(cd, "_core_pattern", lambda: "core")
    before = set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_core_*"))
    assert cd._collect_core(tmp_path, 1) == (None, "")
    assert set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_core_*")) <= before


def test_core_pattern_warning_cases(monkeypatch):
    monkeypatch.setattr(cd, "_core_pattern", lambda: "core")
    assert core_pattern_warning() is None
    monkeypatch.setattr(cd, "_core_pattern", lambda: "|/usr/share/apport/apport %p")
    assert "piped" in core_pattern_warning()
    monkeypatch.setattr(cd, "_core_pattern", lambda: "/var/cores/core.%p")
    assert "absolute" in core_pattern_warning()
    monkeypatch.setattr(cd, "_core_pattern", lambda: "|/usr/lib/systemd/systemd-coredump %P")
    monkeypatch.setattr(cd.shutil, "which", lambda _n: None)
    assert "piped" in core_pattern_warning()  # no coredumpctl -> not capturable
    monkeypatch.setattr(cd.shutil, "which", lambda _n: "/usr/bin/coredumpctl")
    assert core_pattern_warning() is None


# --- ASAN preload decision (TODO f) ------------------------------------------


@requires_gcc
def test_preload_only_when_asan_symbol_is_undefined(tmp_path):
    """Undefined ``__asan_init`` -> preload; defined (runtime linked in) or absent -> none.

    gcc's ``-static-libasan -shared`` still leaves the symbol undefined (and
    drops NEEDED libasan), so it *does* need the preload; a library that
    defines the symbol itself (clang's static runtime) does not.
    """
    src = "int f(int x){return x;}\n"
    plain = _gcc(tmp_path, "plain", src)
    defined = _gcc(tmp_path, "defined", src + "void __asan_init(void){}\n")
    assert cd._target_needs_preload(str(plain)) is False
    assert cd._target_needs_preload(str(defined)) is False
    probe = subprocess.run(
        ["gcc", "-fsanitize=address", "-x", "c", "-", "-o", "/dev/null"],
        input="int main(void){return 0;}", capture_output=True, text=True,
    )  # fmt: skip
    if probe.returncode == 0:
        assert (
            cd._target_needs_preload(str(_gcc(tmp_path, "dyn", src, "-fsanitize=address"))) is True
        )
        stat = _gcc(tmp_path, "stat", src, "-fsanitize=address", "-static-libasan")
        assert cd._target_needs_preload(str(stat)) is True


def test_target_needs_preload_missing_or_non_elf(tmp_path):
    assert cd._target_needs_preload(str(tmp_path / "nope.so")) is False
    junk = tmp_path / "junk.so"
    junk.write_bytes(b"not an elf")
    assert cd._target_needs_preload(str(junk)) is False


def test_coredumpctl_empty_output_is_failure(tmp_path, monkeypatch):
    """Falsification: exit 0 with an empty file is not a core."""
    _fake_coredumpctl(tmp_path, monkeypatch, ': > "$4"\n')
    assert cd._coredumpctl_core(1, tmp_path / "a", wait=0) is False


def test_direct_child_gets_absolute_target(tmp_path, monkeypatch):
    """The child runs with cwd=tmpdir, so a relative target would not load."""
    target = tmp_path / "dir" / "target.so"
    target.parent.mkdir()
    target.write_bytes(b"")
    seen = {}

    def fake_child_run(cmd, env, cwd, timeout):
        seen["cmd"] = cmd
        return 0, "", 0

    monkeypatch.setattr(cd, "_run_child", fake_child_run)
    monkeypatch.setattr(cd, "_collect_core", lambda *_a, **_k: (None, ""))
    monkeypatch.chdir(tmp_path)

    cd.run_direct_no_guard("dir/target.so", b"x")

    passed = Path(seen["cmd"][3])
    assert passed.is_absolute(), passed
    assert passed == target.resolve()
