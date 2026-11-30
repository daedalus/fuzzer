"""``fuzzer-tool verify`` coredump wiring (sidecars, cleanup, exec-target gating)."""

from __future__ import annotations

import glob
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from fuzzer_tool.adapters.coredump import core_pattern_warning
from tests.conftest import requires_clang
from tests.test_regression_shim_audit import _build, _clean_env
from tests.test_regression_verify_so_target import _SO_SRC

requires_gdb = pytest.mark.skipif(not shutil.which("gdb"), reason="gdb not installed")
requires_cores = pytest.mark.skipif(
    core_pattern_warning() is not None, reason="core_pattern does not write cores to cwd"
)


def _verify(tmp: Path, target: Path, crashes: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "fuzzer_tool", "verify", str(target), str(crashes)],
        capture_output=True, text=True, timeout=180, cwd=tmp, env=_clean_env(),
    )  # fmt: skip


@pytest.fixture
def crashes(tmp_path) -> Path:
    d = tmp_path / "crashes"
    d.mkdir()
    (d / "crash_1.bin").write_bytes(b"C")
    return d


def _so(tmp: Path) -> Path:
    sub = tmp / "so"
    sub.mkdir()
    return _build(sub, _SO_SRC, "-fsanitize-coverage=trace-pc-guard", shared=True, asan=True)


@requires_clang
@requires_gdb
@requires_cores
def test_verify_writes_sidecars_and_leaves_no_tmp_core(tmp_path, crashes):
    before = set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_core_*"))
    r = _verify(tmp_path, _so(tmp_path), crashes)
    after = set(glob.glob(f"{tempfile.gettempdir()}/fuzzer_core_*"))

    assert "1 confirmed" in r.stdout, r.stdout + r.stderr[-1500:]
    assert "[coredump] crash_1.bin: core matches .bin" in r.stdout
    assert (crashes / "crash_1.core_extracted.bin").read_bytes() == b"C"
    assert (crashes / "crash_1.core").stat().st_size > 0
    assert after <= before, "verify leaked /tmp core copies"


@requires_clang
def test_verify_benign_so_does_not_core_check(tmp_path, crashes):
    """Falsification: a non-reproducing crash gets no coredump step or sidecar."""
    sub = tmp_path / "ok"
    sub.mkdir()
    src = "#include <stddef.h>\nint fuzz_shm_run(const unsigned char *d, size_t n){return 0;}\n"
    so = _build(sub, src, "-fsanitize-coverage=trace-pc-guard", shared=True, asan=True)
    r = _verify(tmp_path, so, crashes)
    assert "0 confirmed" in r.stdout
    assert "coredump" not in r.stdout
    assert not list(crashes.glob("*.core*"))
