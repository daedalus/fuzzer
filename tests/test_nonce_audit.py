"""Nonce recovery and auditing: formulas, hardening, audit findings, CLI.

The forward signers below are the independent oracle: each extractor must
invert its own signing equation. The RFC 6979 vector pins the ECDSA one to a
real signature; its consistency is asserted before the recovery, so a
mistyped constant reports as a bad vector rather than as a tool bug.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from tools.nonce_audit import (
    NonceError,
    SignatureRecord,
    audit,
    compute_nonce,
    curve_order,
)

P256 = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
X = 0x1F2E3D4C5B6A7988
K = 0x0BADF00DDEADBEEF
R = 0x1234567890ABCDEF
E = 0xFEEDFACECAFEBEEF


def _inv(a: int, n: int) -> int:
    return pow(a, -1, n)


def _sign_ecdsa(k: int, x: int, e: int, r: int, n: int) -> int:
    return (_inv(k, n) * (e + r * x)) % n


def _sign_ecschnorr(k: int, x: int, e: int, r: int, n: int) -> int:
    return (k + r * x) % n


def _sign_sm2(k: int, x: int, e: int, r: int, n: int) -> int:
    return (_inv(1 + x, n) * (k - r * x)) % n


def _ecdaa_h(r: int, e_bytes: bytes, n: int) -> int:
    nbytes = (n.bit_length() + 7) // 8
    digest = hashlib.sha256(r.to_bytes(nbytes, "big") + e_bytes).digest()
    return int.from_bytes(digest, "big") % n


def _sign_ecdaa(k: int, x: int, e_bytes: bytes, r: int, n: int) -> int:
    return (k + _ecdaa_h(r, e_bytes, n) * x) % n


class TestFormulas:
    def test_ecdsa_roundtrip(self):
        s = _sign_ecdsa(K, X, E, R, P256)
        assert compute_nonce(R, s, X, E, "ecdsa", P256) == K

    def test_ecdsa_rfc6979_p256_sample(self):
        # RFC 6979 A.2.5, P-256 / SHA-256 / "sample".
        x = 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721
        k = 0xA6E3C57DD01ABE90086538398355DD4C3B17AA873382B0F24D6129493D8AAD60
        e = 0xAF2BDBE1AA9B6EC1E2ADE1D694F41FC71A831D0268E9891562113D8A62ADD1BF
        r = 0xEFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716
        s = 0xF7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8
        assert (s * k - (e + r * x)) % P256 == 0, "bad RFC 6979 vector"
        assert compute_nonce(r, s, x, e, "ecdsa", "nist_p256") == k

    def test_ecschnorr_roundtrip(self):
        s = _sign_ecschnorr(K, X, E, R, P256)
        assert compute_nonce(R, s, X, E, "ecschnorr", P256) == K

    def test_sm2_roundtrip(self):
        s = _sign_sm2(K, X, E, R, P256)
        assert compute_nonce(R, s, X, E, "sm2", P256) == K

    def test_ecdaa_roundtrip(self):
        e_bytes = bytes.fromhex("a1b2c3d4")
        s = _sign_ecdaa(K, X, e_bytes, R, P256)
        assert compute_nonce(R, s, X, "a1b2c3d4", "ecdaa", P256) == K

    def test_ecdaa_int_and_hex_e_agree_without_leading_zeros(self):
        e_bytes = bytes.fromhex("a1b2c3d4")
        s = _sign_ecdaa(K, X, e_bytes, R, P256)
        by_hex = compute_nonce(R, s, X, "a1b2c3d4", "ecdaa", P256)
        by_int = compute_nonce(R, s, X, 0xA1B2C3D4, "ecdaa", P256)
        assert by_hex == by_int == K

    def test_algorithm_is_case_insensitive(self):
        s = _sign_ecdsa(K, X, E, R, P256)
        assert compute_nonce(R, s, X, E, "ECDSA", P256) == K

    def test_ecdsa_e_is_reduced_mod_n(self):
        s = _sign_ecdsa(K, X, E, R, P256)
        assert compute_nonce(R, s, X, E + P256, "ecdsa", P256) == compute_nonce(
            R, s, X, E, "ecdsa", P256
        )

    @pytest.mark.parametrize("text", ["abc", "0xabc", "0x0ABC"])
    def test_hex_forms_are_accepted(self, text):
        s = _sign_ecdsa(K, X, 0xABC, R, P256)
        assert compute_nonce(R, s, X, text, "ecdsa", P256) == K


class TestHardening:
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(r=R, s=0, x=X, e=E, algorithm="ecdsa", curve=P256),
            dict(r=R, s=P256, x=X, e=E, algorithm="ecdsa", curve=P256),
            dict(r=P256, s=1, x=X, e=E, algorithm="ecdsa", curve=P256),
            dict(r=-1, s=1, x=X, e=E, algorithm="ecdsa", curve=P256),
            dict(r=R, s=1, x=0, e=E, algorithm="ecdsa", curve=P256),
            dict(r=R, s=1, x=P256, e=E, algorithm="ecdsa", curve=P256),
            dict(r=R, s=1, x=X, e=-1, algorithm="ecdsa", curve=P256),
            dict(r=R, s=1, x=X, e=E, algorithm="nope", curve=P256),
            dict(r=R, s=1, x=X, e=E, algorithm="ecdsa", curve="nope"),
            dict(r=R, s=5, x=X, e=E, algorithm="ecdsa", curve=15),
            dict(r=R, s=1, x=X, e="zz", algorithm="ecdsa", curve=P256),
        ],
    )
    def test_invalid_input_raises(self, kwargs):
        with pytest.raises(NonceError):
            compute_nonce(**kwargs)

    def test_curve_order_accepts_int_and_name(self):
        assert curve_order(P256) == P256
        assert curve_order("NIST-P256") == P256
        assert (
            curve_order("secp256k1")
            == 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
        )

    @pytest.mark.parametrize("curve", ["klingon", 1, 0, -1])
    def test_curve_order_rejects_bad_values(self, curve):
        with pytest.raises(NonceError):
            curve_order(curve)

    def test_ecdaa_byte_length_at_a_byte_boundary(self):
        # n = 2**256 + 1: math.log2(n) rounds to 256, so the old
        # ceil(log2(n)/8) gave 32 bytes and r = 2**256 overflowed to_bytes.
        n = (1 << 256) + 1
        r = 1 << 256
        s = 3
        x = 1
        e = "abcd"
        k = compute_nonce(r, s, x, e, "ecdaa", n)
        h = (
            int.from_bytes(hashlib.sha256(r.to_bytes(33, "big") + bytes.fromhex(e)).digest(), "big")
            % n
        )
        assert k == (s - h * x) % n


class TestAudit:
    @staticmethod
    def _constant_nonce_pair() -> list[SignatureRecord]:
        e1, e2 = 0x1111, 0x2222
        return [
            SignatureRecord(r=R, s=_sign_ecdsa(K, X, e1, R, P256), e=e1, curve=P256, key=X),
            SignatureRecord(r=R, s=_sign_ecdsa(K, X, e2, R, P256), e=e2, curve=P256, key=X),
        ]

    @staticmethod
    def _clean_batch() -> list[SignatureRecord]:
        records = []
        for i in range(8):
            k, r, e = 0x1000 + i, 0x2000 + i, 0x3000 + i
            records.append(
                SignatureRecord(r=r, s=_sign_ecdsa(k, X, e, r, P256), e=e, curve=P256, key=X)
            )
        return records

    def test_constant_nonce_is_flagged(self):
        kinds = {finding.kind for finding in audit(self._constant_nonce_pair())}
        assert "nonce_reuse" in kinds
        assert "nonce_repeat" in kinds

    def test_clean_batch_is_not_flagged(self):
        assert audit(self._clean_batch()) == []

    def test_control_against_itself(self):
        # Hard Rule 46: the clean batch stays clean on a second run and the
        # flagged batch flags identically, so the oracle is not one-sided.
        assert audit(self._clean_batch()) == audit(self._clean_batch()) == []
        flagged = self._constant_nonce_pair()
        assert audit(flagged) == audit(flagged)
        assert audit(flagged)

    def test_zero_nonce_is_flagged(self):
        # ECSchnorr extracts k = s - r*x, so s = r*x gives k = 0.
        s = (R * X) % P256
        records = [SignatureRecord(r=R, s=s, e=0, algorithm="ecschnorr", curve=P256, key=X)]
        assert {finding.kind for finding in audit(records)} == {"nonce_zero"}

    def test_bias_needs_a_sample(self):
        records = [
            SignatureRecord(r=i, s=_sign_ecdsa(i, X, i, i, P256), e=i, curve=P256, key=X)
            for i in range(1, 17)
        ]
        assert "nonce_bias" in {finding.kind for finding in audit(records)}
        assert "nonce_bias" not in {
            finding.kind for finding in audit(records, min_bias_samples=100)
        }
        assert "nonce_bias" not in {finding.kind for finding in audit(records[:2])}


class TestCli:
    def test_recover(self, capsys):
        from tools.nonce_audit import main

        s = _sign_ecdsa(K, X, E, R, P256)
        rc = main(
            [
                "recover",
                "--algorithm",
                "ecdsa",
                "--curve",
                str(P256),
                "--key",
                hex(X),
                "--r",
                hex(R),
                "--s",
                hex(s),
                "--e",
                hex(E),
            ]
        )
        assert rc == 0
        assert int(capsys.readouterr().out.strip(), 16) == K

    def test_audit_exit_codes(self, tmp_path):
        from tools.nonce_audit import main

        clean = tmp_path / "clean.jsonl"
        clean.write_text(
            json.dumps(
                {
                    "r": 1,
                    "s": _sign_ecdsa(7, X, 9, 1, P256),
                    "e": 9,
                    "curve": P256,
                    "key": X,
                }
            )
            + "\n"
        )
        assert main(["audit", str(clean)]) == 0

        bad = tmp_path / "bad.jsonl"
        bad.write_text(
            "\n".join(json.dumps(record.__dict__) for record in TestAudit._constant_nonce_pair())
            + "\n"
        )
        assert main(["audit", str(bad)]) == 1
