"""Every documented afl_shim.c build mode must compile.

The shim is -include'd into every target TU, so a knob that stops compiling
is invisible until someone builds that configuration by hand. Each case is
one configuration the shim's own header documents; clang only (the
project's compiler).

__AFL_CRASH_SYM=0 is the regression this file was born from: __afl_sym_pc_of
and __afl_sym_have were defined only under #if __AFL_CRASH_SYM, while the
timeout/exit deferral and __afl_guard_run used them outside it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.conftest import requires_clang

SHIM = Path(__file__).resolve().parents[1] / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"

# name -> extra clang flags. One configuration per documented build mode (see
# the "Build modes", "Default-on channels" and "Debug-only" notes in the shim
# header). Combinations are left to the individual feature tests.
CONFIGS = {
    "default": [],
    "cmplog": ["-D__AFL_CMPLOG=1"],
    "preload_only": ["-D__AFL_PRELOAD_ONLY"],
    "distance_off": ["-D__AFL_DISTANCE_MODE=0"],
    "ctx_off": ["-D__AFL_CTX_SENSITIVE=0"],
    "ctx_bits_0": ["-D__AFL_CTX_BITS=0"],
    "ctx_bits_32": ["-D__AFL_CTX_BITS=32"],
    "ngram_3": ["-D__AFL_NGRAM_K=3"],
    "probe_msi": ["-D__AFL_PROBE_MSI=1"],
    "probe_sse2": ["-D__AFL_PROBE_ISA=1"],
    "private_heap": ["-D__AFL_PRIVATE_HEAP=1"],
    "trace_fires": ["-D__AFL_TRACE_FIRES=1"],
    "ctx_check_off": ["-D__AFL_CTX_CHECK=0"],
    "touched_plain": ["-D__AFL_TOUCHED_ATOMIC=0"],
    "crash_sym_off": ["-D__AFL_CRASH_SYM=0"],
}


@requires_clang
@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_regression_shim_build_config_compiles(name):
    r = subprocess.run(
        [
            "clang",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            *CONFIGS[name],
            "-include",
            str(SHIM),
            "-x",
            "c",
            "/dev/null",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
