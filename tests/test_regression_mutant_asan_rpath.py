"""Regression: the mutant rpath must name the dir holding the shared ASAN runtime.

clang >= 20 (Ubuntu 26.04 CI: clang 21) answers ``-print-runtime-dir`` with the
per-target dir (``lib/x86_64-pc-linux-gnu``) while its packages install
``libclang_rt.asan-x86_64.so`` under ``lib/linux``: every mutant binary failed
with "error while loading shared libraries" (exit 127).
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from fuzzer_tool.adapters import mutant_build

_CLANGS = ("clang", "clang-18", "clang-19", "clang-20", "clang-21")
_NAMES = (f"libclang_rt.asan-{platform.machine()}.so", "libclang_rt.asan.so")


def _needed_runtime(cc: str, tmp_path: Path) -> str:
    """The ASAN runtime soname a -shared-libasan link of *cc* depends on."""
    src, out = tmp_path / "a.c", tmp_path / "a.out"
    src.write_text("int main(void) { return 0; }\n")
    link = subprocess.run(
        [cc, "-fsanitize=address", *mutant_build._LINK_FLAGS, str(src), "-o", str(out)],
        capture_output=True,
    )
    if link.returncode != 0:
        pytest.skip(f"{cc}: no shared ASAN runtime")

    elf = subprocess.run(["readelf", "-d", str(out)], capture_output=True, text=True).stdout
    return next(n for n in _NAMES if f"[{n}]" in elf)


@pytest.mark.parametrize("cc", _CLANGS)
def test_regression_rpath_holds_needed_runtime(cc, tmp_path, monkeypatch):
    if not (shutil.which(cc) and shutil.which("readelf")):
        pytest.skip(f"{cc} or readelf missing")

    needed = _needed_runtime(cc, tmp_path)
    monkeypatch.setattr(mutant_build, "_CC", cc)
    mutant_build._runtime_dir.cache_clear()
    try:
        assert (Path(mutant_build._runtime_dir()) / needed).is_file()
    finally:
        mutant_build._runtime_dir.cache_clear()
