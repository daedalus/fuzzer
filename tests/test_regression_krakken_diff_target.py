"""``targets/krakken_diff.c`` must keep every oracle and its build wiring.

One target, every Krakken-2048 implementation the challenge repository
ships: the scalar reference permutation/sponge, the hand-written AVX2 twin,
the AVX2+AES-NI third implementation (linked under renamed symbols), khash's
streaming framing, and an independent chunked absorber in the harness.

A differential target that stops comparing does not fail — it runs clean
forever and tests nothing, and with six comparisons in one target, losing one
is invisible. So the oracles are pinned two ways:

* source/wiring assertions, which always run (CI vendors nothing), including
  that each implementation is still called and each comparison still carries
  its own edge;
* a falsification matrix, which runs wherever the sources are vendored: five
  builds of the *same* harness, one correct and four with a single
  implementation deliberately broken, and the matrix of which family aborts
  in which build. The correct build is the control (Hard Rule 46) and is
  asserted first — an oracle that cannot fail on a broken build is not an
  oracle, and one that fires on the correct build is measuring something
  else.

Two build contracts are load-bearing. Hard Rule 8: the library TUs are
compiled WITHOUT ``-include afl_shim.c`` or the link fails on multiple
definitions of the shim symbols. And the AES-NI implementation exports the
same four symbols as the AVX2 one, so it is only linkable after
``objcopy --redefine-sym``; a rename list that drifts from its exports leaves
the harness calling a symbol nobody defines.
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

    def test_every_implementation_is_called(self, src):
        """One target, every implementation the challenge ships. Dropping one
        silently is the failure this guards: the target would still run clean
        and still look like a differential."""
        # family P: scalar reference, AVX2, AVX2+AES-NI
        assert "krakken_permute_scalar_rounds(" in src
        assert "krakken_permute_avx2_rounds(" in src
        assert "krakken_v3_permute_rounds(" in src
        # family H: same three, through the sponge
        assert "krakken_hash_scalar(" in src
        assert "krakken_hash_avx2(" in src
        assert "krakken_v3_hash(" in src
        # family S: harness absorber (via the scalar permutation) and khash
        assert "krakken_permute_scalar(" in src
        assert 'include "tools/khash/khash.c"' in src
        assert "hash_file(" in src

    def test_each_oracle_aborts_on_mismatch(self, src):
        """Every comparison routes through expect_state/expect_digest, which
        raise(SIGABRT) — not abort(), which the shim rewrites into a return
        and would swallow the finding. Each implementation carries its own
        edge so the crash says which one disagreed."""
        for helper in ("expect_state", "expect_digest"):
            body = re.search(rf"static void {helper}\(.*?\n\}}", src, re.S)
            assert body, f"{helper} not found"
            assert "raise(SIGABRT)" in body.group(0), f"{helper} no longer aborts"

        edges = {
            "0xC102": "AVX2 permutation",
            "0xC104": "AES-NI permutation",
            "0xC202": "AVX2 hash",
            "0xC204": "AES-NI hash",
            "0xC301": "one-shot sponge",
            "0xC303": "khash streaming",
        }
        for edge, what in edges.items():
            assert re.search(rf"expect_(state|digest)\([^;]*{edge}\)", src), (
                f"the {what} oracle ({edge}) is gone"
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

    def test_vector_objects_get_their_isa_flags(self, build_src):
        m = re.search(r"compile_krakken_objects\(\)\s*\{(.*?)\n\}", build_src, re.S)
        body = m.group(1)
        assert body.count("-mavx2") == 2, "both vectorised TUs need -mavx2"
        assert body.count("-maes") == 1, "only the AES-NI TU needs -maes"

    def test_third_implementation_is_renamed(self, build_src):
        """krakken_faster_lattitude_3.c exports the same four symbols as
        krakken_multi.c; without the rename the link fails on multiple
        definitions, and a rename list that drifts from its exports leaves
        the harness referencing a symbol nobody defines."""
        m = re.search(r"compile_krakken_objects\(\)\s*\{(.*?)\n\}", build_src, re.S)
        body = m.group(1)
        assert "krakken_faster_lattitude_3.c" in body
        assert "objcopy" in body and "--redefine-sym" in body

        renames = re.search(r'KRAKKEN_V3_RENAMES="(.*?)"', build_src, re.S)
        assert renames, "KRAKKEN_V3_RENAMES not found"
        mapped = dict(line.split("=") for line in renames.group(1).split("\n") if line)
        assert mapped == {
            "init_rc_vectors_avx2": "krakken_v3_init_rc",
            "krakken_permute_avx2_rounds": "krakken_v3_permute_rounds",
            "krakken_permute_avx2": "krakken_v3_permute",
            "krakken_hash_avx2": "krakken_v3_hash",
            "krakken_hash_avx2_parallel": "krakken_v3_hash_parallel",
        }

    def test_third_implementation_is_linked(self, build_src):
        assert "/tmp/krakken_v3${suffix}.o" in build_src, (
            "the renamed object must reach the target's link line"
        )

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
    shutil.which("clang") is None
    or shutil.which("objcopy") is None
    or not (KRAKKEN / "krakken.c").is_file(),
    reason="needs clang, objcopy and tools/vendor_krakken.sh",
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

#: Breaks the AVX2+AES-NI implementation only (it is linked under the
#: krakken_v3_* names): families P and H must notice, S must not.
BREAK_V3 = textwrap.dedent("""
    #include <stdint.h>
    #include <stddef.h>
    void krakken_permute_scalar_rounds(uint64_t s[32], int r);
    void krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il);
    void krakken_v3_permute_rounds(uint64_t s[32], int r) {
        krakken_permute_scalar_rounds(s, r);
        s[31] ^= 1u;
    }
    void krakken_v3_hash(uint8_t *o, size_t ol, const uint8_t *i, size_t il) {
        krakken_hash_scalar(o, ol, i, il);
        if (ol) { o[ol - 1] ^= 1u; }
    }
""")

#: Breaks the one-shot sponge as the harness sees it (--wrap), leaving the
#: real vectorised implementations in place: families H and S must notice
#: (H compares against it as the reference, S as an implementation under
#: test), P must not.
BREAK_SCALAR = textwrap.dedent("""
    #include <stdint.h>
    #include <stddef.h>
    void __real_krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il);
    void __wrap_krakken_hash_scalar(uint8_t *o, size_t ol, const uint8_t *i, size_t il) {
        __real_krakken_hash_scalar(o, ol, i, il);
        if (ol) { o[0] ^= 1u; }
    }
""")

#: Breaks only what khash is handed — one byte short of the message — so the
#: khash comparison is the single thing that can notice. Everything else in
#: the target reads the buffer directly, so only family S aborts.
BREAK_KHASH = textwrap.dedent("""
    #include <stdio.h>
    #include <stddef.h>
    FILE *__real_fmemopen(void *buf, size_t size, const char *mode);
    FILE *__wrap_fmemopen(void *buf, size_t size, const char *mode) {
        return __real_fmemopen(buf, size ? size - 1 : size, mode);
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


#: Mirrors compile_krakken_objects(): the AES-NI implementation exports the
#: same names as the AVX2 one, so it is renamed before it can be linked.
V3_RENAMES = (
    ("init_rc_vectors_avx2", "krakken_v3_init_rc"),
    ("krakken_permute_avx2_rounds", "krakken_v3_permute_rounds"),
    ("krakken_permute_avx2", "krakken_v3_permute"),
    ("krakken_hash_avx2", "krakken_v3_hash"),
    ("krakken_hash_avx2_parallel", "krakken_v3_hash_parallel"),
)


def _compile_impl(src: Path, obj: Path, isa: list[str]) -> None:
    _compile(
        [
            "-O2",
            "-fPIC",
            *isa,
            f"-I{KRAKKEN}",
            "-Wno-unused-function",
            "-Wno-unused-const-variable",
            "-c",
            str(src),
            "-o",
            str(obj),
        ]
    )


@pytest.fixture(scope="module")
def libs(tmp_path_factory) -> dict[str, Path]:
    """One correct build and four single-oracle-broken builds."""
    out = tmp_path_factory.mktemp("krakken")
    scalar_o = out / "krakken.o"
    avx2_o = out / "krakken_multi.o"
    v3_raw, v3_o = out / "krakken_v3_raw.o", out / "krakken_v3.o"

    _compile_impl(KRAKKEN / "krakken.c", scalar_o, [])
    _compile_impl(KRAKKEN / "krakken_multi.c", avx2_o, ["-mavx2"])
    _compile_impl(KRAKKEN / "krakken_faster_lattitude_3.c", v3_raw, ["-mavx2", "-maes"])

    renames = [arg for old, new in V3_RENAMES for arg in ("--redefine-sym", f"{old}={new}")]
    subprocess.run(["objcopy", *renames, str(v3_raw), str(v3_o)], check=True, capture_output=True)

    (out / "stub.c").write_text(EDGE_STUB)
    (out / "break_avx2.c").write_text(EDGE_STUB + BREAK_AVX2)
    (out / "break_v3.c").write_text(EDGE_STUB + BREAK_V3)
    (out / "break_scalar.c").write_text(EDGE_STUB + BREAK_SCALAR)
    (out / "break_khash.c").write_text(EDGE_STUB + BREAK_KHASH)

    whole = [str(scalar_o), str(avx2_o), str(v3_o)]
    built = {
        "good": [str(out / "stub.c"), *whole],
        # the broken implementation replaces its object, it does not join it
        "broken_avx2": [str(out / "break_avx2.c"), str(scalar_o), str(v3_o)],
        "broken_v3": [str(out / "break_v3.c"), str(scalar_o), str(avx2_o)],
        "broken_scalar": ["-Wl,--wrap=krakken_hash_scalar", str(out / "break_scalar.c"), *whole],
        "broken_khash": ["-Wl,--wrap=fmemopen", str(out / "break_khash.c"), *whole],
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
            ("broken_v3", FAMILY_PERMUTE, True),
            ("broken_v3", FAMILY_HASH, True),
            ("broken_v3", FAMILY_STREAM, False),  # nor the AES-NI one
            ("broken_scalar", FAMILY_PERMUTE, False),  # P never touches the sponge
            ("broken_scalar", FAMILY_HASH, True),
            ("broken_scalar", FAMILY_STREAM, True),
            ("broken_khash", FAMILY_PERMUTE, False),  # only family S hands khash anything
            ("broken_khash", FAMILY_HASH, False),
            ("broken_khash", FAMILY_STREAM, True),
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
