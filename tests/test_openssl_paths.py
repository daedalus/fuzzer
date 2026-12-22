"""openssl_read deep surfaces, on the built .so.

The second half of openssl_read.c drives what lies behind the DER
decoders (verify, decrypt, sign, TLS). Each surface that has a countable
state raises an IJON_MAX slot, so slots double as proof of reach:

    8 key bits / 64      9 verified chain     10 CMS signers
    11 CMS recipients   12 PKCS#12 bags       13 OCSP responses
    14 ASN.1 depth      15 TLS messages       16 conf values
    17 QUIC streams

Routing is by content, never by a prefix on DER: '0'/'1' = DER, other
printable = text, the rest = binary (byte 0 selects the surface).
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
TARGET = ROOT / "targets" / "openssl_read.c"
BUILD = ROOT / "tools" / "build_targets.sh"
BUILT_SO = (
    Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))
    / "openssl_read_noasan.so"
)

MAP_ENTRIES = 1 << 17
CERT_EXT = 0
KEY_BITS, CHAIN, CMS_SIGNERS, CMS_RECIPS, P12_BAGS = range(8, 13)
OCSP_RESP, ASN1_DEPTH, TLS_MSGS, CONF_VALUES, QUIC_STREAMS = range(13, 18)
BITS_UNIT = 64
SEL_TLS_LOOP = b"\x80"
SEL_QUIC_LOOP, SEL_KEYGEN, SEL_HTTP = b"\x9a", b"\x9b", b"\x9c"
HANG_S = 10
EXEC_BUDGET_S = 2.0
VENDOR = Path(os.environ.get("FUZZ_VENDOR_ROOT", Path.home() / "fuzzing" / "vendoring")) / "openssl"

# RFC 5915 P-256 key, d = 1 (public point = generator, omitted).
EC_KEY = bytes.fromhex("30310201010420" + "00" * 31 + "01" + "a00a06082a8648ce3d030107")

_RUNNER = """
import ctypes, sys
f = ctypes.CDLL(sys.argv[1]).fuzz_shm_run
f.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
d = sys.stdin.buffer.read()
for _ in range(int(sys.argv[2])):
    f(d, len(d))
"""

_BATCH_RUNNER = """
import ctypes, sys
f = ctypes.CDLL(sys.argv[1]).fuzz_shm_run
f.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
for line in sys.stdin:
    d = bytes.fromhex(line)
    f(d, len(d))
"""


def _run_many(blobs: list[bytes]) -> None:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _BATCH_RUNNER, str(BUILT_SO)],
        input="\n".join(b.hex() for b in blobs).encode(),
        capture_output=True,
        timeout=HANG_S,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")


needs_so = pytest.mark.skipif(not BUILT_SO.is_file(), reason="openssl_read_noasan.so not built")


def _tlv(tag: int, body: bytes) -> bytes:
    n = len(body)
    if n < 0x80:
        return bytes((tag, n)) + body
    size = (n.bit_length() + 7) // 8
    return bytes((tag, 0x80 | size)) + n.to_bytes(size, "big") + body


def _run(data: bytes, ijon: bool = True, times: int = 1) -> dict[int, int]:
    shm = ShmCoverage(size=MAP_ENTRIES)
    seg = IjonMaxShm(slots=IJON_MAP_SLOTS)
    try:
        env = _clean_env(__AFL_SHM_ID=shm.env_id, AFL_MAP_SIZE=str(MAP_ENTRIES))
        if ijon:
            env["__AFL_IJON_SHM_ID"] = seg.env_id
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER, str(BUILT_SO), str(times)],
            input=data,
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


class TestWiring:
    def test_libssl_linked(self):
        assert "libssl.a" in BUILD.read_text()

    def test_regression_ubsan_fn_type_exempt(self):
        """X509V3 methods are called through cast pointers: aborted every run."""
        assert "-fno-sanitize=function" in BUILD.read_text()

    def test_hot_arithmetic_uninstrumented(self):
        """bn_asm + keccak + sha256: 80% of block executions, no new paths."""
        src = BUILD.read_text()
        assert "-fsanitize-coverage-ignorelist=" in src
        for name in ("bn/bn_asm.c", "sha/keccak1600.c", "sha/sha256.c"):
            assert name in src

    @pytest.mark.parametrize(
        "sym",
        ["BIO_new_file", "EVP_KDF_derive", "EVP_PKEY_param_check", "EVP_PKEY_public_check", "time"],
    )
    def test_hazards_wrapped(self, sym):
        assert f"--wrap={sym}" in BUILD.read_text()
        src = TARGET.read_text()
        assert f"__wrap_{sym}(" in src or f"CHECK_CAPPED({sym})" in src


@needs_so
class TestReach:
    def test_private_key_bits(self):
        assert _run(EC_KEY)[KEY_BITS] == 256 // BITS_UNIT + 1

    def test_asn1_depth(self):
        depth, blob = 9, b"\x05\x00"
        for _ in range(depth):
            blob = _tlv(0x30, blob)
        assert _run(blob)[ASN1_DEPTH] == depth + 1 + 1  # + NULL leaf, + 1 bias

    def test_conf_values(self):
        assert _run(b"[a]\nx=1\ny=2\n[b]\nz=3\n")[CONF_VALUES] == 3 + 1

    def test_pem_reaches_der_surfaces(self):
        """PEM of a key lands on the same key slot as its DER."""
        pem = (
            b"-----BEGIN EC PRIVATE KEY-----\n"
            + base64.encodebytes(EC_KEY)
            + b"-----END EC PRIVATE KEY-----\n"
        )
        assert _run(pem)[KEY_BITS] == _run(EC_KEY)[KEY_BITS]

    def test_tls_handshake_completes(self):
        """TLS 1.3, no mutation: CH SH EE CERT CV FIN FIN at least, both ends."""
        assert _run(SEL_TLS_LOOP + b"\x00" * 7)[TLS_MSGS] > 2 * 7

    def test_srp_handshake_completes(self):
        """TLS 1.2 with an SRP suite: no certificate, both Finished."""
        got = _run(SEL_TLS_LOOP + bytes((1, 1, 16, 1, 0, 0, 0)))
        assert got[TLS_MSGS] > 2 * 7

    def test_quic_streams_accepted(self):
        got = _run(SEL_QUIC_LOOP + b"\x03\x00" + b"hello quic")
        assert got[QUIC_STREAMS] == 3 + 1

    def test_keygen_reaches_key_ops(self):
        assert _run(SEL_KEYGEN + b"\x00")[KEY_BITS] == 256 // BITS_UNIT + 1

    @pytest.mark.parametrize(
        ("rel", "slot"),
        [
            ("certs/ca-cert.pem", CHAIN),
            ("recipes/80-test_cms_data/bad_signtime_attr.cms", CMS_SIGNERS),
            ("recipes/80-test_cms_data/ciphertext_from_1_1_1.cms", CMS_RECIPS),
            ("recipes/80-test_pkcs12_data/pbmac1_256_256.good.p12", P12_BAGS),
        ],
    )
    def test_vendored_object_sets_slot(self, rel, slot):
        assert _run(_vendored_der(rel)).get(slot, 0) > 1


@needs_so
class TestFalsify:
    def test_garbage_sets_no_deep_slot(self):
        got = _run(b"\x30\x03\x02\x01\x00")
        assert set(got) == {ASN1_DEPTH}

    def test_no_segment_is_inert(self):
        assert _run(EC_KEY, ijon=False) == {}

    def test_corrupt_flight_stops_handshake(self):
        """Same config, first client record's type byte flipped."""
        clean = _run(SEL_TLS_LOOP + b"\x00" * 7)[TLS_MSGS]
        broken = _run(SEL_TLS_LOOP + b"\x00" * 7 + b"\x00\x00\x00\xff")[TLS_MSGS]
        assert broken < clean

    def test_rng_reseeded_per_exec(self):
        """Execs in one process replay: the third run adds nothing."""
        data = SEL_TLS_LOOP + bytes((0, 1, 0, 0, 8, 0, 0))
        assert _run(data, times=1) == _run(data, times=3)

    def test_control_slots_repeat(self):
        """Hard Rule 46: same input twice, same slots."""
        data = SEL_TLS_LOOP + b"\x00" * 7
        assert _run(data) == _run(data)


@needs_so
class TestAdversarial:
    """Each of these hung or read outside the input before being wrapped."""

    def test_include_never_opens_files(self, tmp_path):
        inc = tmp_path / "inc.cnf"
        inc.write_text("p=1\nq=2\nr=3\n")
        assert _run(b".include " + str(inc).encode() + b"\nx=1\n").get(CONF_VALUES, 0) <= 1 + 1

    def test_include_endless_device(self):
        _run(b".include /dev/zero\n")

    def test_huge_pbkdf2_iterations(self):
        """PKCS#8 EncryptedPrivateKeyInfo, PBES2, 2^31 - 1 iterations."""
        salt_iter = _tlv(0x04, b"saltsalt") + bytes.fromhex("02047fffffff")
        kdf = _tlv(0x30, bytes.fromhex("06092a864886f70d01050c") + _tlv(0x30, salt_iter))
        enc = _tlv(0x30, bytes.fromhex("060960864801650304012a") + _tlv(0x04, b"\x00" * 16))
        alg = _tlv(0x30, bytes.fromhex("06092a864886f70d01050d") + _tlv(0x30, kdf + enc))
        _run(_tlv(0x30, alg + _tlv(0x04, b"\x00" * 32)))

    def test_http_response_without_end(self):
        _run(SEL_HTTP + b"\x00HTTP/1.1 200 OK\r\nContent-Length: 99999999\r\n\r\nx")

    def test_encrypted_pem_never_prompts(self):
        """Wrong-password PEM must fail, not open /dev/tty."""
        _run(
            b"-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\n"
            b"DEK-Info: AES-128-CBC,00112233445566778899AABBCCDDEEFF\n\n"
            + base64.encodebytes(b"\x99" * 32)
            + b"-----END RSA PRIVATE KEY-----\n"
        )

    @pytest.mark.parametrize("sel", range(0x80, 0xA4))
    def test_every_selector_survives_noise(self, sel):
        _run(bytes((sel,)) + bytes(range(256)))

    @pytest.mark.parametrize("sel", [0x80, 0x9F])
    def test_selector_without_payload(self, sel):
        _run(bytes((sel,)))


def _vendored_der(rel: str) -> bytes:
    path = VENDOR / "test" / rel
    if not path.is_file():
        pytest.skip(f"{path} not vendored")
    body = re.search(rb"-----BEGIN [^-]+-----\s(.*?)-----END", path.read_bytes(), re.S)
    return base64.b64decode(body.group(1)) if body else path.read_bytes()


@needs_so
class TestRegression:
    def test_regression_key_as_first_input(self):
        """Decoding ML-KEM draws randomness; the fixed RNG came later: exit(1)."""
        _run(_vendored_der("recipes/15-test_ml_kem_codecs_data/prv-512-bare-priv.pem"))

    def test_regression_ts_response_without_tsa_name(self):
        _run(_vendored_der("recipes/80-test_tsa_data/sectigo-all-zero.tsr"))

    def test_regression_kem_sized_by_library(self):
        """RSASVE writes a full modulus whatever *secretlen says."""
        assert "EVP_PKEY_encapsulate(c, NULL, &wl, NULL, &sl)" in TARGET.read_text()
        _run(_vendored_der("certs/ee-key-4096.pem"))

    def test_regression_tls_composite_ciphers(self):
        """RC4-HMAC-MD5 took plain AAD with a NULL output: SIGSEGV."""
        blobs = [bytes((0x81, 0, i, 0)) + bytes(48) for i in range(256)]
        _run_many(blobs)

    def test_regression_slh_dsa_never_signs(self):
        """Cert + SLH-DSA-256s key: four signatures, 8 s per exec."""
        key = VENDOR / "test" / "smime-certs" / "sm_slhdsa_shake_256s.pem"
        if not key.is_file():
            pytest.skip(f"{key} not vendored")
        blocks = re.findall(rb"-----BEGIN ([^-]+)-----\s(.*?)-----END", key.read_bytes(), re.S)
        ders = {label: base64.b64decode(body) for label, body in blocks}
        start = time.monotonic()
        _run(ders[b"CERTIFICATE"] + ders[b"PRIVATE KEY"])
        assert time.monotonic() - start < EXEC_BUDGET_S

    def test_regression_dsa_param_check_bounded(self):
        """3072-bit DSA primality took 3 s per exec."""
        blob = _vendored_der("recipes/15-test_dsaparam_data/valid/p3072_q256_t1862.pem")
        start = time.monotonic()
        _run(blob)
        assert time.monotonic() - start < EXEC_BUDGET_S
