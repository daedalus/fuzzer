"""DVCP target: source shape, build wiring, and planted-bug reachability.

``targets/dvcp_read.c`` wraps hardik05/Damn_Vulnerable_C_Program. Upstream's
``ProcessImage(char *filename)`` reads 24-byte ``struct Image`` records with
``fopen``/``fread`` and prints each one. ``compile_dvcp_object`` renames
``fopen``/``printf``/``main`` so the wrapper can serve the fuzz buffer through
``fmemopen`` (no disk I/O per exec) and swallow the output (no stdout flood)
while ASAN still checks the ``%s`` arguments (the header over-read).

Behaviour tests need clang and the vendored tree (``tools/vendor_dvcp.sh``).
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "targets" / "dvcp_read.c"
BUILD_SCRIPT = ROOT / "tools" / "build_targets.sh"
VENDOR_SCRIPT = ROOT / "tools" / "vendor_dvcp.sh"
SHIM = ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
VENDOR_ROOT = Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring"))
DVCP = VENDOR_ROOT / "dvcp"

SIGSEGV_RC = -11
RUN_TIMEOUT = 15

# struct Image { char header[4]; int width; int height; char data[10]; } = 24 B.
RECORD = struct.Struct("<4sii10sxx")


def _img(width: int, height: int) -> bytes:
    return RECORD.pack(b"IMG\0", width, height, b"D" * 9 + b"\0")


@pytest.fixture(scope="module")
def build_src() -> str:
    return BUILD_SCRIPT.read_text()


@pytest.fixture(scope="module")
def compile_body(build_src) -> str:
    m = re.search(r"compile_dvcp_object\(\)\s*\{(.*?)\n\}", build_src, re.S)
    assert m, "compile_dvcp_object not found in tools/build_targets.sh"
    return m.group(1)


class TestSource:
    def test_target_exists(self):
        assert TARGET.is_file(), "targets/dvcp_read.c is missing"

    def test_entry_point_exported(self):
        assert "int fuzz_shm_run(const unsigned char *buf, size_t size)" in TARGET.read_text()

    def test_hooks_defined(self):
        """The renamed upstream calls must resolve in the wrapper."""
        src = TARGET.read_text()
        assert "FILE *dvcp_fopen(" in src
        assert "int dvcp_printf(" in src

    def test_no_disk_io_per_exec(self):
        """direct_lite runs per exec: a temp file per input is a syscall tax."""
        src = TARGET.read_text()
        assert "fmemopen" in src
        for bad in ("mkstemp", "tmpfile(", "unlink("):
            assert bad not in src


class TestBuildWiring:
    def test_vendor_script_exists_and_is_executable(self):
        assert VENDOR_SCRIPT.is_file(), "tools/vendor_dvcp.sh is missing"
        assert VENDOR_SCRIPT.stat().st_mode & 0o111, "vendor_dvcp.sh is not executable"

    def test_vendor_script_pins_commit(self):
        """Upstream has no tags; an unpinned clone drifts under calibrations."""
        assert re.search(r'^DVCP_COMMIT="[0-9a-f]{40}"', VENDOR_SCRIPT.read_text(), re.M)

    def test_object_compiled_without_the_shim(self, compile_body):
        """Hard Rule 9: the library TU never gets `-include $SHIM`."""
        assert "-include" not in compile_body

    def test_object_renames_hooks(self, build_src):
        m = re.search(r'^DVCP_CFLAGS="([^"]+)"', build_src, re.M)
        assert m, "DVCP_CFLAGS not found"
        for define in ("-Dmain=dvcp_main", "-Dfopen=dvcp_fopen", "-Dprintf=dvcp_printf"):
            assert define in m.group(1)

    def test_object_carries_coverage(self, compile_body):
        assert "cov_flag_for_cc" in compile_body
        assert "${suffix}.o" in compile_body

    def test_linked_in_exe_so_and_sanitizer_passes(self, build_src):
        exe = re.findall(r"build_target .*dvcp_read\.c", build_src)
        so = re.findall(r"build_so_target .*dvcp_read\.c", build_src)
        assert len(exe) >= 2, "exe + MSAN/TSAN passes must link dvcp_read"
        assert so, "dvcp_read.so is never built"

    def test_feature_matrix_lists_target(self, build_src):
        assert '"dvcp_read"' in build_src


needs_vendor = pytest.mark.skipif(
    not (DVCP / "dvcp.c").exists() or not shutil.which("clang"),
    reason="needs vendored DVCP (tools/vendor_dvcp.sh) and clang",
)


def _build(tmp_path: Path, sanitize: str) -> Path:
    """Compile the object with build_targets.sh's own function, link the wrapper."""
    text = BUILD_SCRIPT.read_text()
    start = text.index("compile_dvcp_object() {")
    func = text[start : text.index("\n}\n", start) + 3]
    flags = next(ln for ln in text.splitlines() if ln.startswith("DVCP_CFLAGS="))
    suffix = f"_pytest_{tmp_path.name}"
    obj = Path(f"/tmp/dvcp{suffix}.o")  # path fixed by the function
    script = (
        f'VENDOR="{VENDOR_ROOT}"; DEFAULT_CC=clang; DEBUG_CFLAGS=""; BUILD_LOG="{tmp_path}/log"\n'
        'cov_flag_for_cc() { echo ""; }\n'
        f"{flags}\n{func}\n"
        f'compile_dvcp_object "{suffix}" "{sanitize}" clang ""\n'
    )
    exe = tmp_path / "dvcp_read"
    try:
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and obj.exists(), (tmp_path / "log").read_text()[-400:]
        link = ["clang", *sanitize.split(), "-O2", "-include", str(SHIM)]
        link += ["-o", str(exe), str(TARGET), str(obj), "-ldl"]
        subprocess.run(link, check=True, capture_output=True, timeout=120)
    finally:
        obj.unlink(missing_ok=True)
    return exe


@pytest.fixture(scope="module")
def asan_exe(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("dvcp_asan"), "-fsanitize=address")


@pytest.fixture(scope="module")
def plain_exe(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("dvcp_plain"), "")


def _run(exe: Path, payload: bytes) -> subprocess.CompletedProcess:
    env = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0"}
    return subprocess.run(
        [str(exe)], input=payload, capture_output=True, timeout=RUN_TIMEOUT, env=env
    )


@needs_vendor
class TestPlantedBugs:
    """Each record below lands on exactly one planted bug (derivation inline)."""

    @pytest.mark.parametrize("payload", [b"", b"IMG", _img(6, 6)[:-1]])
    def test_short_input_is_clean(self, asan_exe, payload):
        """Control: < one record means fread() returns 0 and nothing runs."""
        r = _run(asan_exe, payload)
        assert r.returncode == 0, r.stderr[-400:]

    @pytest.mark.parametrize(
        "width,height,report",
        [
            (2, 2, b"heap-buffer-overflow"),  # size1 = 4 < 10: memcpy overflows
            (6, 6, b"attempting double-free"),  # size1 = 12 even
            (8, 7, b"heap-use-after-free"),  # size1 = 15 odd, % 3 == 0
            (11, 0, b"FPE"),  # size1 = 11, then width / 0
            (6, 5, b"heap-buffer-overflow"),  # size3 = 1: memcpy 10 into malloc(1)
        ],
    )
    def test_record_hits_planted_bug(self, asan_exe, width, height, report):
        r = _run(asan_exe, _img(width, height))
        assert r.returncode != 0
        assert report in r.stderr, r.stderr[-600:]

    def test_regression_header_overread_survives_printf_hook(self, asan_exe):
        """Falsification: a hook that drops the format unparsed loses this bug.

        No NUL in 24 bytes: printf("%s", img.header) reads past the struct.
        """
        r = _run(asan_exe, b"A" * RECORD.size)
        assert b"stack-buffer-overflow" in r.stderr, r.stderr[-600:]

    def test_output_swallowed(self, asan_exe):
        """Adversarial: per-record printf must not reach stdout."""
        r = _run(asan_exe, _img(6, 6))
        assert r.stdout == b""

    def test_stack_exhaustion_crashes_without_asan(self, plain_exe):
        """size4 = 6 * 5 = 30 even -> unbounded recursion: SIGSEGV, not a hang."""
        r = _run(plain_exe, _img(6, 5))
        assert r.returncode == SIGSEGV_RC
