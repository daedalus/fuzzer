"""Regression: shim's __asan_region_is_poisoned prototype conflicted with clang's.

``<sanitizer/asan_interface.h>`` declares ``void *(void *, size_t)``; the shim
declared ``const void *(const void *, size_t)``. A library source compiled with
``-include afl_shim.c`` that includes the header failed:
``conflicting types for '__asan_region_is_poisoned'``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from tests.conftest import requires_clang

SHIM = Path(__file__).resolve().parents[1] / "src/fuzzer_tool/adapters/afl_shim.c"

# Declaration lives in the cmplog section (build_targets.sh default).
CMPLOG = "-D__AFL_CMPLOG=1"

# Verbatim from compiler-rt include/sanitizer/asan_interface.h (clang 18/19).
_UPSTREAM = "#include <stddef.h>\nvoid *__asan_region_is_poisoned(void *beg, size_t size);\n"

# Wrong on purpose: proves the compile check can fail.
_MISMATCH = "#include <stddef.h>\nint __asan_region_is_poisoned(void *beg, size_t size);\n"


def _compile(tmp_path: Path, src: str) -> subprocess.CompletedProcess[str]:
    """Syntax-check src with the shim force-included, as build_targets.sh does."""
    c = tmp_path / "lib.c"
    c.write_text(src)
    cmd = ["clang", "-fsyntax-only", CMPLOG, "-include", str(SHIM), str(c)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


@requires_clang
def test_regression_asan_region_decl(tmp_path: Path) -> None:
    """Shim + upstream asan_interface.h prototype compile together."""
    r = _compile(tmp_path, _UPSTREAM)
    assert r.returncode == 0, r.stderr


@requires_clang
def test_mismatch_still_rejected(tmp_path: Path) -> None:
    """Falsification: a truly conflicting prototype must still fail."""
    r = _compile(tmp_path, _MISMATCH)
    assert r.returncode != 0
    assert "__asan_region_is_poisoned" in r.stderr
