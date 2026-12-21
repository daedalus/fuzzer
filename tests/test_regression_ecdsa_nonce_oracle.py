"""ECDSA nonce oracle target: wiring, corpus and adversarial inputs.

The target recovers ``k = s^-1 (e + r x) mod n`` and checks it against the
library verifier (``kG.x == r`` iff the signature verifies), the signer's
nonce hygiene (deterministic for one message, never reused across two) and
signatures synthesized from a chosen nonce. A SIGABRT is a real invariant
violation; malformed input must return 0.
"""

from __future__ import annotations

import os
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
    "short": b"\x07\x01",
}


def _run(data: bytes) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", _RUNNER, str(BUILT_SO)],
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
