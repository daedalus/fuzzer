"""``targets/krakken_diff.c`` must keep its three oracles and its build wiring.

The target runs Krakken-2048's scalar permutation/sponge against its
hand-written AVX2 twin, and the one-shot sponge against an independent
chunked absorber written in the harness. A differential target that stops
comparing does not fail — it runs clean forever and tests nothing, so the
oracles are pinned two ways:

* source/wiring assertions, which always run (CI vendors nothing);
* a falsification matrix, which runs wherever the sources are vendored: three
  builds of the *same* harness, one correct and two with a single
  implementation deliberately broken, and the matrix of which family aborts
  in which build. The correct build is the control (Hard Rule 46) and is
  asserted first — an oracle that cannot fail on a broken build is not an
  oracle, and one that fires on the correct build is measuring something
  else.

Hard Rule 8 is the second load-bearing contract: ``krakken.c`` and
``krakken_multi.c`` must be compiled WITHOUT ``-include afl_shim.c`` or the
link fails on multiple definitions of the shim symbols.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "targets" / "krakken_diff.c"
BUILD_SCRIPT = ROOT / "tools" / "build_targets.sh"
VENDOR_SCRIPT = ROOT / "tools" / "vendor_krakken.sh"

VENDOR_ROOT = Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring"))
KRAKKEN = Path(os.environ.get("KRAKKEN_DIR", VENDOR_ROOT / "krakken"))

#: ``fuzz_krakken_diff`` dispatches on ``(size + buf[0]) % 3``.
FAMILY_PERMUTE, FAMILY_HASH, FAMILY_STREAM = 0, 1, 2
FAMILIES = (FAMILY_PERMUTE, FAMILY_HASH, FAMILY_STREAM)

#: Long enough for two full 160-byte rate blocks plus a padded final one.
PROBE_LEN = 300


@pytest.fixture(scope="module")
def src() -> str:
    return TARGET.read_text()


@pytest.fixture(scope="module")
def build_src() -> str:
    return BUILD_SCRIPT.read_text()


@pytest.fixture(scope="module")
def vendor_src() -> str:
    return VENDOR_SCRIPT.read_text()


class TestSource:
    def test_target_exists(self):
        assert TARGET.is_file(), "targets/krakken_diff.c is missing"

    def test_entry_point_exported(self, src):
        assert "int fuzz_shm_run(const unsigned char *buf, size_t size)" in src

    def test_all_three_implementations_are_called(self, src):
        # family P
        assert "krakken_permute_scalar_rounds(" in src
        assert "krakken_permute_avx2_rounds(" in src
        # family H
        assert "krakken_hash_scalar(" in src
        assert "krakken_hash_avx2(" in src
        # family S reference absorbs through the scalar permutation
        assert "krakken_permute_scalar(" in src

    def test_each_family_aborts_on_mismatch(self, src):
        """raise(SIGABRT), not abort(): the shim rewrites abort() into a
        return, which would swallow the finding."""
        for edge in ("0xC102", "0xC202", "0xC301"):
            assert re.search(rf"__afl_map_edge\({edge}\);\s*raise\(SIGABRT\);", src), (
                f"oracle at edge {edge} no longer aborts"
            )

    def test_work_is_bounded(self, src):
        """direct_lite runs in-process, so an adversarial length must not be
        allowed to spin or allocate without bound."""
        assert "#define KRAKKEN_DIFF_MAX_MSG" in src
        assert "size < KRAKKEN_DIFF_MAX_MSG ? size : KRAKKEN_DIFF_MAX_MSG" in src
        assert "size < KRAKKEN_STATE_BYTES ? size : KRAKKEN_STATE_BYTES" in src

    def test_avx2_is_gated_at_runtime(self, src):
        """Without the gate, a host lacking AVX2 takes SIGILL and the runner
        reports a crash in the target instead of a missing CPU feature."""
        assert '__builtin_cpu_supports("avx2")' in src
        assert "static int cached = -1" in src, "CPU probe must resolve once, not per exec"

    def test_sponge_geometry_matches_the_specification(self, src):
        assert "#define KRAKKEN_RATE 160u" in src
        assert "#define KRAKKEN_STATE_BYTES 256u" in src
        assert "#define KRAKKEN_PAD_FIRST 0x06u" in src
        assert "#define KRAKKEN_PAD_LAST 0x80u" in src

    def test_digest_lengths_cover_the_squeeze_boundary(self, src):
        assert "{32u, 159u, 160u, 161u, 192u}" in src, (
            "the 159/160/161 cases are what catch padding and full-block mistakes"
        )


class TestBuildWiring:
    def test_vendor_script_exists_and_is_executable(self, vendor_src):
        assert VENDOR_SCRIPT.is_file(), "tools/vendor_krakken.sh is missing"
        assert VENDOR_SCRIPT.stat().st_mode & stat.S_IXUSR, "vendor script not executable"

    def test_vendor_pin_is_present(self, vendor_src):
        """The oracle is the vendored source; a silent pin bump changes it."""
        assert "KRAKKEN_REF" in vendor_src
        assert "5d2e42af336e03d63ffafb98ab60420690fd9931" in vendor_src

    def test_build_script_defines_path(self, build_src):
        assert 'KRAKKEN="${KRAKKEN_DIR:-$VENDOR/krakken}"' in build_src

    def test_library_objects_compiled_without_the_shim(self, build_src):
        """Hard Rule 8: `-include $SHIM` applies to every .c on a command
        line, so each library TU is compiled in its own pass."""
        m = re.search(r"compile_krakken_objects\(\)\s*\{(.*?)\n\}", build_src, re.S)
        assert m, "compile_krakken_objects not found"
        assert "-include" not in m.group(1)

    def test_avx2_object_gets_mavx2(self, build_src):
        m = re.search(r"compile_krakken_objects\(\)\s*\{(.*?)\n\}", build_src, re.S)
        body = m.group(1)
        assert "-mavx2" in body, "krakken_multi.c needs -mavx2 at compile time"
        assert body.count("-mavx2") == 1, "only the AVX2 TU should carry -mavx2"

    def test_target_is_built_and_links_pthread(self, build_src):
        assert 'build_so_target "${TARGETS_SRC:-$TARGETS}/krakken_diff.c"' in build_src
        link = [ln for ln in build_src.splitlines() if "krakken_diff${out_suffix}.so" in ln]
        assert any("-pthread" in ln for ln in link), (
            "the round-constant tables init behind a pthread_once"
        )

    def test_target_in_feature_matrix(self, build_src):
        assert '"krakken_diff"' in build_src


# ── Behavioural tests: need the vendored sources and clang ──────────

pytestmark_build = pytest.mark.skipif(
    shutil.which("clang") is None or not (KRAKKEN / "krakken.c").is_file(),
    reason="needs clang and tools/vendor_krakken.sh",
)

#: A no-op stand-in for the shim's edge logger, so the harness links without
#: `-include afl_shim.c` (which would also rewrite abort() and hide the
#: SIGABRT this test is looking for).
EDGE_STUB = "void __afl_map_edge(unsigned int c){(void)c;}\n"

#: Breaks the AVX2 twin only: families P and H must notice, S must not.
BREAK_AVX2 = textwrap.dedent("""
    #include <stdint.h>
    #include <stddef.h>
    void krakken_permute_scalar_rounds(uint64_t s[32], int r);
    void krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il);
    void init_rc_vectors_avx2(void) {}
    void krakken_permute_avx2_rounds(uint64_t s[32], int r) {
        krakken_permute_scalar_rounds(s, r);
        s[0] ^= 1u;
    }
    void krakken_permute_avx2(uint64_t s[32]) { krakken_permute_avx2_rounds(s, 8); }
    void krakken_hash_avx2(uint8_t *o, size_t ol, const uint8_t *i, size_t il) {
        krakken_hash_scalar(o, ol, i, il);
        if (ol) { o[0] ^= 1u; }
    }
""")

#: Breaks the one-shot sponge as the harness sees it (--wrap), leaving the
#: real AVX2 twin in place: families H and S must notice, P must not.
BREAK_SCALAR = textwrap.dedent("""
    #include <stdint.h>
    #include <stddef.h>
    void __real_krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il);
    void __wrap_krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il) {
        __real_krakken_hash_scalar(o, ol, i, il);
        if (ol) { o[0] ^= 1u; }
    }
""")

CFLAGS = [
    "-O2",
    "-g",
    f"-I{KRAKKEN}",
    "-Wno-unused-function",
    "-Wno-unused-const-variable",
    "-shared",
    "-fPIC",
]


def _compile(args: list[str]) -> None:
    subprocess.run(["clang", *args, "-pthread"], check=True, capture_output=True)


def _probe_input(family: int, length: int = PROBE_LEN) -> bytes:
    """An input the harness dispatches to ``family``: it keys on
    ``(size + buf[0]) % 3``, so the first byte selects at a fixed length."""
    body = bytes((i * 7) & 0xFF for i in range(length - 1))
    probe = bytes([(family - length) % 3]) + body
    assert (len(probe) + probe[0]) % 3 == family
    return probe


@pytest.fixture(scope="module")
def libs(tmp_path_factory) -> dict[str, Path]:
    """One correct build and two single-oracle-broken builds."""
    out = tmp_path_factory.mktemp("krakken")
    scalar_o, avx2_o = out / "krakken.o", out / "krakken_multi.o"
    _compile(
        [
            "-O2",
            "-fPIC",
            f"-I{KRAKKEN}",
            "-Wno-unused-function",
            "-Wno-unused-const-variable",
            "-c",
            str(KRAKKEN / "krakken.c"),
            "-o",
            str(scalar_o),
        ]
    )
    _compile(
        [
            "-O2",
            "-fPIC",
            "-mavx2",
            f"-I{KRAKKEN}",
            "-Wno-unused-function",
            "-Wno-unused-const-variable",
            "-c",
            str(KRAKKEN / "krakken_multi.c"),
            "-o",
            str(avx2_o),
        ]
    )

    (out / "stub.c").write_text(EDGE_STUB)
    (out / "break_avx2.c").write_text(EDGE_STUB + BREAK_AVX2)
    (out / "break_scalar.c").write_text(EDGE_STUB + BREAK_SCALAR)

    built = {
        "good": [str(out / "stub.c"), str(scalar_o), str(avx2_o)],
        # no krakken_multi.o: the broken twin replaces it
        "broken_avx2": [str(out / "break_avx2.c"), str(scalar_o)],
        "broken_scalar": [
            "-Wl,--wrap=krakken_hash_scalar",
            str(out / "break_scalar.c"),
            str(scalar_o),
            str(avx2_o),
        ],
    }
    paths = {}
    for name, extra in built.items():
        so = out / f"krakken_diff_{name}.so"
        _compile([*CFLAGS, "-o", str(so), str(TARGET), *extra])
        paths[name] = so

    return paths


def _run_family(lib: Path, family: int, length: int = PROBE_LEN) -> int:
    """Drive one exec in a child process; returns its returncode (negative
    for a signal). The harness raises SIGABRT on a mismatch, which would
    take the test process down with it."""
    # The buffer goes through a file, not argv: a 64 KiB literal there is
    # E2BIG, and a second copy of _probe_input in the child would drift.
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
        fh.write(_probe_input(family, length))
        probe = fh.name

    script = textwrap.dedent(f"""
        import ctypes
        buf = open({probe!r}, "rb").read()
        lib = ctypes.CDLL({str(lib)!r})
        lib.fuzz_shm_run.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.fuzz_shm_run.restype = ctypes.c_int
        lib.fuzz_shm_run(buf, len(buf))
    """)
    try:
        return subprocess.run([sys.executable, "-I", "-c", script], capture_output=True).returncode
    finally:
        os.unlink(probe)


@pytestmark_build
class TestOracleFalsification:
    """Hard Rule 23 (falsification) and Hard Rule 46 (run the control first).

    ``good`` is the control: the same harness over the real implementations.
    If it aborts, the comparison is wrong and nothing below means anything.
    """

    @pytest.mark.parametrize("family", FAMILIES)
    def test_control_agrees(self, libs, family):
        assert _run_family(libs["good"], family) == 0, (
            f"control build aborted in family {family} — the oracle is wrong, not the code"
        )

    @pytest.mark.parametrize(
        "lib_name,family,aborts",
        [
            ("broken_avx2", FAMILY_PERMUTE, True),
            ("broken_avx2", FAMILY_HASH, True),
            ("broken_avx2", FAMILY_STREAM, False),  # S never touches the AVX2 twin
            ("broken_scalar", FAMILY_PERMUTE, False),  # P never touches the sponge
            ("broken_scalar", FAMILY_HASH, True),
            ("broken_scalar", FAMILY_STREAM, True),
        ],
    )
    def test_broken_implementation_is_caught(self, libs, lib_name, family, aborts):
        rc = _run_family(libs[lib_name], family)
        if aborts:
            assert rc == -signal.SIGABRT, f"{lib_name}/family {family} did not abort (rc={rc})"
        else:
            assert rc == 0, f"{lib_name}/family {family} aborted but shares no code (rc={rc})"


@pytestmark_build
class TestAdversarialInputs:
    """Hard Rule 23 (adversarial). Every byte string is a legal input, so no
    length may abort, hang or read out of bounds — least of all the rate and
    squeeze boundaries, which is where the padding logic branches."""

    @pytest.mark.parametrize("length", [1, 2, 159, 160, 161, 255, 256, 257, 319, 320, 321])
    @pytest.mark.parametrize("family", FAMILIES)
    def test_boundary_lengths_agree(self, libs, family, length):
        assert _run_family(libs["good"], family, length) == 0

    def test_empty_input_is_a_noop(self, libs):
        script = textwrap.dedent(f"""
            import ctypes
            lib = ctypes.CDLL({str(libs["good"])!r})
            lib.fuzz_shm_run.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            assert lib.fuzz_shm_run(b"", 0) == 0
        """)
        assert subprocess.run([sys.executable, "-I", "-c", script]).returncode == 0

    def test_oversized_input_is_bounded(self, libs):
        """64 KiB in, and the message cap means the exec still costs a
        handful of permutations rather than four hundred."""
        assert _run_family(libs["good"], FAMILY_HASH, 65536) == 0

    def test_every_family_is_reachable(self):
        """A dispatch that collapsed onto one family would leave two oracles
        dead without failing anything else here."""
        seen = {(len(p) + p[0]) % 3 for p in (_probe_input(f) for f in FAMILIES)}
        assert seen == set(FAMILIES)
