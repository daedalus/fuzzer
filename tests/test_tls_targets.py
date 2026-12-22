"""libressl_read and wolfssl_read: build wiring, reach, work bounds.

Both follow openssl_read.c: raw DER at offset 0 (``_sniff_der`` arms the
DER mutators), text by first byte, everything else selected by byte 0.
IJON slots double as proof of reach and share one numbering:

    0 cert extensions   1 subject RDNs   2 CRL revoked   4 PKCS#7 signers
    8 verified chain    9 key bits / 64  11 TLS messages 12 conf values

wolfssl_read counts sends in slot 11: its message callback skips encrypted
messages.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from fuzzer_tool.adapters.shm import IjonMaxShm, ShmCoverage
from fuzzer_tool.core.ijon import IJON_MAP_SLOTS
from tests.test_regression_shim_audit import _clean_env

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "tools" / "build_targets.sh"
BUILD_ROOT = Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))
VENDOR_ROOT = Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring"))

LIBS = ("libressl", "wolfssl")
CERTS = {"libressl": "tests", "wolfssl": "certs"}
CERT = {"libressl": "server1-rsa.pem", "wolfssl": "server-cert.pem"}
CRL = {"libressl": "ca-int-rsa.crl", "wolfssl": "crl/crl.pem"}

MAP_ENTRIES = 1 << 17
MAX_IN = 16 * 1024
HANG_S = 10
EXEC_BUDGET_S = 2.0
CERT_EXT, CERT_SUBJ, CRL_REV = 0, 1, 2
CHAIN, KEY_BITS, TLS_MSGS, CONF_VALUES = 8, 9, 11, 12
PROTO_QUIC = 8
BITS_UNIT = 64
SEL_TLS_LOOP = b"\x80"
TLS_HDR = 7

# RFC 5915 P-256 key, d = 1, so the public point is the generator. The point
# stays: LibreSSL's d2i_AutoPrivateKey tells EC by the four elements.
P256_G = (
    "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296"
    "4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5"
)
EC_KEY = bytes.fromhex(
    "30770201010420" + "00" * 31 + "01" + "a00a06082a8648ce3d030107" + "a14403420004" + P256_G
)

_RUNNER = """
import ctypes, sys
f = ctypes.CDLL(sys.argv[1]).fuzz_shm_run
f.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
blobs = [bytes.fromhex(line) for line in sys.stdin]
for d in blobs:
    f(d, len(d))
"""


def _so(lib: str) -> Path:
    path = BUILD_ROOT / f"{lib}_read_noasan.so"
    if not path.is_file():
        pytest.skip(f"{path.name} not built")
    return path


def _run(lib: str, *blobs: bytes) -> dict[int, int]:
    """IJON slots raised by *blobs*, one process."""
    so = _so(lib)
    shm = ShmCoverage(size=MAP_ENTRIES)
    seg = IjonMaxShm(slots=IJON_MAP_SLOTS)
    try:
        env = _clean_env(
            __AFL_SHM_ID=shm.env_id, AFL_MAP_SIZE=str(MAP_ENTRIES), __AFL_IJON_SHM_ID=seg.env_id
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER, str(so)],
            input="\n".join(b.hex() for b in blobs).encode(),
            env=env,
            capture_output=True,
            timeout=HANG_S,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

        out = np.zeros(seg.slots, dtype=np.uint64)
        seg.read_into(out)
        return {int(i): int(out[i]) for i in np.flatnonzero(out)}
    finally:
        shm.cleanup()
        seg.cleanup()


def _der(lib: str, name: str) -> bytes:
    path = VENDOR_ROOT / lib / CERTS[lib] / name
    if not path.is_file():
        pytest.skip(f"{lib} not vendored")
    body = re.search(rb"-----BEGIN [^-]+-----\s(.*?)-----END", path.read_bytes(), re.S).group(1)
    return base64.b64decode(body)


def _tlv(tag: int, body: bytes) -> bytes:
    size = len(body)
    if size < 0x80:
        return bytes((tag, size)) + body
    raw = size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes((tag, 0x80 | len(raw))) + raw + body


@pytest.mark.parametrize("lib", LIBS)
class TestWiring:
    def test_vendor_script(self, lib):
        script = ROOT / "tools" / f"vendor_{lib}.sh"
        assert script.stat().st_mode & 0o111
        assert "FUZZ_VENDOR_ROOT" in script.read_text()

    def test_input_unshifted(self, lib):
        """A prefix byte would disarm the DER mutators."""
        src = (ROOT / "targets" / f"{lib}_read.c").read_text()
        assert "buf + 1" not in src
        assert "int fuzz_shm_run(const unsigned char *buf, size_t size)" in src

    def test_built_and_in_matrix(self, lib):
        src = BUILD.read_text()
        assert f'"{lib}_read"' in src
        assert re.search(rf"\b{lib}_read\.c\b", src)

    def test_library_without_shim(self, lib):
        body = re.search(rf"compile_{lib}_objects\(\) \{{(.*?)\n\}}", BUILD.read_text(), re.S)
        assert body and "-include" not in body.group(1)


@pytest.mark.parametrize("lib", LIBS)
class TestReach:
    def test_cert(self, lib):
        slots = _run(lib, _der(lib, CERT[lib]))
        assert slots[CERT_EXT] > 1
        assert slots[CERT_SUBJ] > 1

    def test_control_garbage_sets_no_cert_slot(self, lib):
        """Falsification: the slots above need a parsed certificate."""
        slots = _run(lib, _tlv(0x30, b"\x02\x01\x00"))
        assert CERT_EXT not in slots and CHAIN not in slots

    def test_chain_verified(self, lib):
        cert = _der(lib, CERT[lib])
        assert _run(lib, cert + cert)[CHAIN] > 1

    def test_crl(self, lib):
        assert _run(lib, _der(lib, CRL[lib]))[CRL_REV] > 1

    def test_ec_key(self, lib):
        assert _run(lib, EC_KEY)[KEY_BITS] == 256 // BITS_UNIT + 1

    def test_pem_routes_to_der(self, lib):
        pem = b"-----BEGIN CERTIFICATE-----\n" + base64.encodebytes(_der(lib, CERT[lib]))
        assert _run(lib, pem + b"-----END CERTIFICATE-----\n")[CERT_EXT] > 1

    def test_conf(self, lib):
        assert _run(lib, b"[ s ]\na = 1\nb = 2\n")[CONF_VALUES] > 1

    @pytest.mark.parametrize("proto", range(6))
    def test_tls_handshake(self, lib, proto):
        """Loopback: four TLS version pairs, then DTLS. A ClientHello alone is 1."""
        header = bytes((proto,)) + bytes(TLS_HDR - 1)
        assert _run(lib, SEL_TLS_LOOP + header)[TLS_MSGS] > 6

    def test_quic_handshake(self, lib):
        """The same messages through the QUIC method, no records."""
        header = bytes((PROTO_QUIC,)) + bytes(TLS_HDR - 1)
        assert _run(lib, SEL_TLS_LOOP + header)[TLS_MSGS] > 6

    def test_tls_tamper_stops_handshake(self, lib):
        """Falsification: corrupting the first flight costs messages."""
        header = bytes((1,)) + bytes(TLS_HDR - 1)
        clean = _run(lib, SEL_TLS_LOOP + header)[TLS_MSGS]
        assert _run(lib, SEL_TLS_LOOP + header + b"\x00\x00\x05\xff")[TLS_MSGS] < clean


HOSTILE = {
    "empty_seq": b"\x30\x00",
    "deep_indefinite": b"\x30\x80" * 4000,
    "deep_definite": b"\x30\x82\x3f\xf0" * 4000,
    "huge_length": b"\x30\x84\xff\xff\xff\xff\x02\x01\x00",
    "over_cap": b"\x30\x82\xff\xff" + bytes(MAX_IN),
    "pem_no_end": b"-----BEGIN CERTIFICATE-----\n" + b"A" * 9000,
    "conf_include": b".include /dev/zero\n[a]\nb=$c\n",
    "tls_record": b"\x16\x03\x01\xff\xff\x01\x00" + b"\xff" * 512,
    "dtls_record": b"\x16\xfe\xfd" + bytes(8) + b"\xff\xff" + b"\x01" * 512,
    "nul": b"\x00" * 64,
    "high": b"\xff" * 64,
}

# PBES2 / PBKDF2 / AES-256-CBC, 2^31 - 1 rounds.
_PBKDF2 = _tlv(0x30, _tlv(4, b"saltsalt") + _tlv(2, b"\x7f\xff\xff\xff"))
_PBES2 = _tlv(
    0x30,
    _tlv(6, bytes.fromhex("2a864886f70d01050d"))
    + _tlv(
        0x30,
        _tlv(0x30, _tlv(6, bytes.fromhex("2a864886f70d01050c")) + _PBKDF2)
        + _tlv(0x30, _tlv(6, bytes.fromhex("60864801650304012a")) + _tlv(4, bytes(16))),
    ),
)
PBKDF2_BOMB = _tlv(0x30, _PBES2 + _tlv(4, bytes(64)))


@pytest.mark.parametrize("lib", LIBS)
class TestBounded:
    @pytest.mark.parametrize("name", sorted(HOSTILE))
    def test_hostile_returns(self, lib, name):
        _run(lib, HOSTILE[name])

    @pytest.mark.parametrize("sel", range(0x80, 0x90))
    def test_selectors_survive_short_payloads(self, lib, sel):
        _run(lib, *(bytes((sel,)) + bytes(range(size)) for size in (0, 1, 2, 7, 40)))

    def test_kdf_rounds_capped(self, lib):
        _so(lib)
        start = time.monotonic()
        _run(lib, PBKDF2_BOMB)
        assert time.monotonic() - start < EXEC_BUDGET_S

    def test_replays_identically(self, lib):
        """Fixed RNG and clock: a handshake repeats message for message."""
        data = SEL_TLS_LOOP + bytes(TLS_HDR)
        assert _run(lib, data) == _run(lib, data, data, data)
