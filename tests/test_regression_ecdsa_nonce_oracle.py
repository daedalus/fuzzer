"""ECDSA nonce oracle target: wiring, corpus and adversarial inputs.

The target recovers ``k = s^-1 (e + r x) mod n`` and checks it against the
library verifier (``kG.x == r`` iff the signature verifies), the signer's
nonce hygiene (deterministic for one message, never reused across two) and
signatures synthesized from a chosen nonce. A SIGABRT is a real invariant
violation; malformed input must return 0.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "targets" / "ecdsa_nonce_oracle.c"
BUILD_SCRIPT = ROOT / "tools" / "build_targets.sh"

SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


def _be(value: int) -> bytes:
    return value.to_bytes(32, "big")


def _input(mode=7, x=1, e=2, r=3, s=4, k=5) -> bytes:
    return bytes([mode]) + _be(x) + _be(e) + _be(r) + _be(s) + _be(k)


SECP_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798


def _valid_k1(data: bytes) -> bool:
    """Valid signature with nonce +/-1: kG = +/-G, so r = G.x needs no curve code."""
    x, e, r, s = (int.from_bytes(data[1 + 32 * i : 33 + 32 * i], "big") for i in range(4))
    return r == SECP_GX and s != 0 and (e + r * x) % SECP_N in (s, SECP_N - s)


VALID_SIG = _input(mode=1, x=1, e=2, r=SECP_GX, s=2 + SECP_GX)


class TestWiring:
    def test_target_exists(self):
        assert TARGET.is_file(), "targets/ecdsa_nonce_oracle.c is missing"

    def test_entry_point_exported(self):
        assert "int fuzz_shm_run(const unsigned char *buf, size_t size)" in TARGET.read_text()

    @pytest.mark.parametrize(
        "needle",
        [
            "if (verifies != matches) raise(SIGABRT);",  # recovery vs verifier
            "if (!secp256k1_scalar_eq(&k1, &k1b)) raise(SIGABRT);",  # determinism
            "if (secp256k1_scalar_eq(&k1, &k2)) raise(SIGABRT);",  # no nonce reuse
            "if (!secp256k1_scalar_eq(&k2, &k)) raise(SIGABRT);",  # synthesis inverse
        ],
    )
    def test_invariants_are_enforced(self, needle):
        assert needle in TARGET.read_text()

    def test_input_capped(self):
        assert "#define NONCE_FUZZ_MAX_IN" in TARGET.read_text()

    def test_build_script_wires_target(self):
        src = BUILD_SCRIPT.read_text()
        assert 'build_so_target "${TARGETS_SRC:-$TARGETS}/ecdsa_nonce_oracle.c"' in src
        assert '"ecdsa_nonce_oracle"' in src, "ecdsa_nonce_oracle missing from the feature matrix"

    def test_regression_edge_ids_are_distinct(self):
        # `base + (unsigned)flag` claims both base and base + 1.
        src = TARGET.read_text()
        ids = [int(h, 16) for h in re.findall(r"__afl_map_edge\((0x[0-9A-F]+)\)", src)]
        for base in re.findall(r"__afl_map_edge\((0x[0-9A-F]+)u \+", src):
            ids += [int(base, 16), int(base, 16) + 1]
        assert ids
        assert len(ids) == len(set(ids))

    def test_regression_recover_mode_has_valid_seeds(self):
        """Mode 0x01 needs an accepted signature, else it only compares rejects."""
        from tools.corpus_ecdsa import seeds

        valid = [name for name, data in seeds().items() if data[0] & 0x01 and _valid_k1(data)]
        assert len(valid) >= 2  # low-s and high-s

    def test_corpus_seeds_are_wired(self):
        from tools.corpus_ecdsa import seeds

        generated = seeds()
        assert generated
        for name, data in generated.items():
            assert len(data) <= 512, name
            assert data[0] & 0x07, name  # every seed arms at least one mode


BUILT_SO = (
    Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))
    / "ecdsa_nonce_oracle_noasan.so"
)

_RUNNER = """
import ctypes, sys
f = ctypes.CDLL(sys.argv[1]).fuzz_shm_run
f.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
d = sys.stdin.buffer.read()
sys.exit(f(d, len(d)))
"""

HOSTILE = {
    "empty": b"",
    "zeros": b"\x00" * 200,
    "ones": b"\xff" * 200,
    "max_mode": _input(mode=0xFF),
    "zero_fields": _input(mode=7, x=1, e=0, r=0, s=0, k=0),
    "n_minus_1": _input(
        mode=7, x=SECP_N - 1, e=SECP_N - 1, r=SECP_N - 1, s=SECP_N - 1, k=SECP_N - 1
    ),
    "n_fields": _input(mode=7, x=SECP_N, e=SECP_N, r=SECP_N, s=SECP_N, k=SECP_N),
    "ones_valid_key": b"\x07" + _be(1) + b"\xff" * 128,
    "n_fields_valid_key": _input(mode=7, x=1, e=SECP_N, r=SECP_N, s=SECP_N, k=SECP_N),
    "valid_sig": VALID_SIG,
    "short": b"\x07\x01",
}


def _run(data: bytes, so: Path = BUILT_SO) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", _RUNNER, str(so)],
        input=data,
        capture_output=True,
        timeout=10,
    )


@pytest.mark.skipif(not BUILT_SO.is_file(), reason="ecdsa_nonce_oracle_noasan.so not built")
class TestBuiltTarget:
    """Malformed or extreme input must return 0, never abort."""

    @pytest.mark.parametrize("name", sorted(HOSTILE))
    def test_hostile_input_returns_zero(self, name):
        proc = _run(HOSTILE[name])
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

    def test_control_against_itself(self):
        data = _input()
        assert _run(data).returncode == _run(data).returncode == 0


SECP256K1 = (
    Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring")) / "secp256k1"
)
SHIM = ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"

# name -> (source text, planted bug, input that must abort)
_RECOVER_BUG = ("secp256k1_scalar_add(&sum, e, &r_x);", "secp256k1_scalar_add(&sum, &r_x, &r_x);")
MUTANTS = {
    "recover_vs_verifier": (*_RECOVER_BUG, VALID_SIG),
    "recover_vs_signer": (*_RECOVER_BUG, _input(mode=2)),
    "recover_vs_synthesis": (*_RECOVER_BUG, _input(mode=4)),
    "signer_determinism": (
        "recover_nonce(&k1b, &r, &s, x, &e1)",
        "recover_nonce(&k1b, &r, &s, x, &e2)",
        _input(mode=2),
    ),
    "signer_reuse": ("msg2[0] ^= 0x01u;", "msg2[0] ^= 0x00u;", _input(mode=2)),
}


@pytest.fixture(scope="module")
def secp_objects(tmp_path_factory) -> list[str]:
    """Library objects, compiled without the shim (Hard Rule 9)."""
    out = tmp_path_factory.mktemp("secp_objects")
    names = ("secp256k1", "precomputed_ecmult", "precomputed_ecmult_gen")
    objects = [str(out / f"{name}.o") for name in names]
    for name, obj in zip(names, objects, strict=True):
        _clang("-c", str(SECP256K1 / "src" / f"{name}.c"), "-o", obj)
    return objects


@pytest.fixture(scope="module")
def control_so(secp_objects, tmp_path_factory) -> Path:
    """The unmodified target, built like the mutants."""
    src = tmp_path_factory.mktemp("control") / "control.c"
    src.write_text(TARGET.read_text())
    return _build(src, secp_objects)


def _clang(*args: str) -> None:
    includes = [f"-I{SECP256K1 / 'src'}", f"-I{SECP256K1 / 'include'}"]
    subprocess.run(
        ["clang", "-O1", "-fPIC", *includes, *args], check=True, capture_output=True, timeout=60
    )


def _build(src: Path, objects: list[str]) -> Path:
    so = src.with_suffix(".so")
    _clang("-shared", "-include", str(SHIM), str(src), *objects, "-ldl", "-o", str(so))
    return so


@pytest.mark.timeout(120)  # compiles libsecp256k1
@pytest.mark.skipif(
    shutil.which("clang") is None or not (SECP256K1 / "src").is_dir(),
    reason="clang or vendored secp256k1 missing",
)
@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_planted_bug_aborts(name, secp_objects, control_so, tmp_path):
    """Falsification: every invariant must fire on a planted bug, and only then."""
    old, new, data = MUTANTS[name]
    source = TARGET.read_text()
    assert source.count(old) == 1

    assert _run(data, control_so).returncode == 0

    mutant = tmp_path / "mutant.c"
    mutant.write_text(source.replace(old, new))
    assert _run(data, _build(mutant, secp_objects)).returncode == -signal.SIGABRT
