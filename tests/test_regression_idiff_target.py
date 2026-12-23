"""``targets/idiff_read.c``: impossible-differential certificate oracle.

A 4-round 16-bit toy SPN must never produce a pair whose difference after
round 0 is ``0x9909`` and whose difference before round 3 is a single active
nibble equal to 1. ``exh`` sweeps all 65536 plaintexts as the control; the
``-DIDIFF_BUG`` build makes the S-box non-bijective to prove the oracle can
fail (Hard Rule 46).
"""

from __future__ import annotations

import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "targets" / "idiff_read.c"
BUILD_SCRIPT = ROOT / "tools" / "build_targets.sh"
SHIM = ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
CLANG = shutil.which("clang")

pytestmark = pytest.mark.skipif(CLANG is None, reason="clang not installed")


def _build(out: Path, *extra: str) -> Path:
    cmd = [
        CLANG,
        "-O1",
        "-g",
        "-fno-sanitize=all",
        *extra,
        "-include",
        str(SHIM),
        str(TARGET),
        "-o",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:2000]
    return out


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("idiff_good") / "idiff_read")


@pytest.fixture(scope="module")
def bad(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("idiff_bad") / "idiff_read", "-DIDIFF_BUG")


def _run(exe: Path, *args: str, data: bytes | None = None):
    return subprocess.run([str(exe), *args], input=data, capture_output=True, timeout=30)


# ---- source contract ----


def test_target_exists_and_exports_entry_point():
    src = TARGET.read_text()

    assert "int fuzz_shm_run(const unsigned char *buf, size_t size)" in src
    assert "#include <signal.h>" in src
    assert "raise(SIGABRT)" in src
    assert "abort()" not in re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    assert "IDIFF_BUG" in src


def test_constants_match_python_lab():
    from fuzzer_tool.core.impossible_diff import (
        ATTACK_ALPHA,
        ATTACK_BETAS,
        ATTACK_PLAINTEXT_DIFF,
    )

    src = TARGET.read_text()
    assert ATTACK_PLAINTEXT_DIFF == 0x0001
    assert ATTACK_ALPHA == 0x9909
    assert ATTACK_BETAS == (0x0001, 0x0010, 0x0100, 0x1000)
    assert f"#define IDIFF_PLAINTEXT_DIFF 0x{ATTACK_PLAINTEXT_DIFF:04x}u" in src
    assert f"#define IDIFF_ALPHA 0x{ATTACK_ALPHA:04x}u" in src
    for beta in ATTACK_BETAS:
        assert f"0x{beta:04x}u" in src


# ---- behavior ----


def test_control_exhaustive_sweep_is_clean(good):
    r = _run(good, "exh")

    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert b"violations=0" in r.stdout


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x00",
        b"\x00\x00",
        b"\x34\x12",
        b"\xb4\x1b",
        b"\xff\xff",
        b"\x00" * 4096,
    ],
)
def test_fuzz_mode_accepts_clean_inputs(good, data):
    r = _run(good, data=data)

    assert r.returncode == 0, r.stderr.decode(errors="replace")


def test_falsification_bug_build_aborts_on_known_witness(bad):
    """Sbox[15]=Sbox[14] makes plaintext 0x1bb4 violate the 4-round ID."""
    r = _run(bad, data=bytes((0xB4, 0x1B)))

    assert r.returncode == -signal.SIGABRT
    stderr = r.stderr.decode(errors="replace")
    assert "IMPOSSIBLE DIFFERENTIAL" in stderr
    assert "plaintext=0x1bb4" in stderr
    assert "alpha=0x9909" in stderr
    assert "beta=0x1000" in stderr


def test_falsification_bug_build_is_clean_on_non_witness(bad):
    r = _run(bad, data=b"\x00\x00")

    assert r.returncode == 0


def test_falsification_bug_build_exh_reports_violations(bad):
    r = _run(bad, "exh")

    assert r.returncode == 1
    out = r.stdout.decode(errors="replace")
    assert "violations=" in out
    assert "violations=0" not in out


def test_so_mode_exports_fuzz_shm_run(tmp_path):
    so = tmp_path / "idiff_read.so"
    cmd = [
        CLANG,
        "-O1",
        "-g",
        "-fno-sanitize=all",
        "-shared",
        "-fPIC",
        "-include",
        str(SHIM),
        str(TARGET),
        "-o",
        str(so),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:2000]
    runner = (
        "import ctypes, sys\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "f = lib.fuzz_shm_run\n"
        "f.argtypes = [ctypes.c_char_p, ctypes.c_size_t]\n"
        "f.restype = ctypes.c_int\n"
        "assert f(b'\\xb4\\x1b', 2) == 0\n"
        "assert f(b'', 0) == 0\n"
        "assert f(None, 0) == 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", runner, str(so)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


# ---- build wiring ----


def _function_body(src: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}\(\).*?\n\}}", src, re.S | re.M)
    assert match, f"{name} not found in build_targets.sh"
    return match.group(0)


def test_built_by_simple_exe_pass():
    body = _function_body(BUILD_SCRIPT.read_text(), "build_simple_targets")

    assert 'idiff_read.c" "$TARGETS/idiff_read${out_suffix}"' in body


def test_built_by_simple_so_pass():
    body = _function_body(BUILD_SCRIPT.read_text(), "build_simple_so_targets")

    assert 'idiff_read.c" "$TARGETS/idiff_read${out_suffix}.so"' in body


def test_built_by_sanitizer_pass():
    body = _function_body(BUILD_SCRIPT.read_text(), "build_sanitizer_targets")

    assert 'idiff_read.c" "$TARGETS/idiff_read${suffix}"' in body


def test_listed_in_feature_matrix():
    assert '"idiff_read"' in BUILD_SCRIPT.read_text()
