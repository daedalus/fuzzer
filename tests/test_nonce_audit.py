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


class TestDigestTruncation:
    """ECDSA keeps the leftmost bits of a digest longer than n, it does not reduce mod n."""

    # RFC 6979 A.2.3, P-192 / SHA-256 / "sample".
    N = curve_order("nist_p192")
    KEY = 0x6FAB034934E4C0FC9AE67F5B5659A9D7D1FEFD187EE09FD4
    NONCE = 0x32B1B6D7D42A05CB449065727A84804FB1A3E34D8F261496
    SIG_R = 0x4B0B8CE98A92866A2820E20AA6B75B56382E0F9BFD5ECB55
    SIG_S = 0xCCDB006926EA9565CBADC840829D8C384E06DE1F1E381B85
    DIGEST = hashlib.sha256(b"sample").digest()

    @pytest.mark.parametrize("form", [bytes, bytes.hex], ids=["bytes", "hex"])
    def test_regression_long_digest_is_truncated(self, form):
        z = int.from_bytes(self.DIGEST[:24], "big")
        assert (self.SIG_S * self.NONCE - (z + self.SIG_R * self.KEY)) % self.N == 0, "bad vector"

        k = compute_nonce(self.SIG_R, self.SIG_S, self.KEY, form(self.DIGEST), "ecdsa", "nist_p192")
        assert k == self.NONCE

    def test_truncation_counts_leading_zero_bytes(self):
        # Adversarial: the leading zeros are part of the digest length.
        digest = b"\x00\x00" + b"\x5a" * 30
        s = _sign_ecdsa(K, X, int.from_bytes(digest[:24], "big"), R, self.N)
        assert compute_nonce(R, s, X, digest, "ecdsa", self.N) == K

    def test_truncation_off_a_byte_boundary(self):
        digest = b"\xa5" * 66
        s = _sign_ecdsa(K, X, int.from_bytes(digest, "big") >> 7, R, curve_order("nist_p521"))
        assert compute_nonce(R, s, X, digest, "ecdsa", "nist_p521") == K

    def test_long_int_digest_is_rejected(self):
        # An int has lost its leading zeros, so the cut point is unknown.
        with pytest.raises(NonceError):
            compute_nonce(R, 1, X, 1 << 255, "ecdsa", "nist_p192")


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

    @staticmethod
    def _short_nonce_batch(low_s: bool) -> list[SignatureRecord]:
        records = []
        for i in range(32):
            k = int.from_bytes(hashlib.sha256(b"k%d" % i).digest()[:16], "big")
            r = int.from_bytes(hashlib.sha256(b"r%d" % i).digest(), "big") % P256
            s = _sign_ecdsa(k, X, i, r, P256)
            if low_s:
                s = min(s, P256 - s)
            records.append(SignatureRecord(r=r, s=s, e=i, curve=P256, key=X))
        return records

    @pytest.mark.parametrize("low_s", [False, True])
    def test_regression_bias_survives_low_s(self, low_s):
        kinds = [finding.kind for finding in audit(self._short_nonce_batch(low_s))]
        assert kinds == ["nonce_bias"]

    @pytest.mark.parametrize("low_s", [False, True])
    def test_full_width_nonces_are_not_biased(self, low_s):
        # Falsification: folding k to min(k, n - k) must not flag honest batches.
        records = []
        for i in range(32):
            k = int.from_bytes(hashlib.sha256(b"k%d" % i).digest(), "big") % P256
            s = _sign_ecdsa(k, X, i, i + 1, P256)
            if low_s:
                s = min(s, P256 - s)
            records.append(SignatureRecord(r=i + 1, s=s, e=i, curve=P256, key=X))
        assert audit(records) == []

    def test_regression_high_s_twin_is_not_reuse(self):
        s = _sign_ecdsa(K, X, E, R, P256)
        assert audit([SignatureRecord(R, s, E), SignatureRecord(R, P256 - s, E)]) == []

    @staticmethod
    def _sm2(k: int, point_x: int, e: int) -> SignatureRecord:
        r = (e + point_x) % P256
        return SignatureRecord(r, _sign_sm2(k, X, e, r, P256), e, "sm2", P256)

    def test_regression_sm2_reuse_without_key(self):
        # SM2: r = e + kG.x, so a reused nonce shows as equal r - e.
        kinds = [f.kind for f in audit([self._sm2(K, R, 1), self._sm2(K, R, 2)])]
        assert kinds == ["nonce_reuse"]

    def test_sm2_equal_r_is_not_reuse(self):
        assert audit([self._sm2(K, R, 1), self._sm2(K + 1, R - 1, 2)]) == []

    @pytest.mark.parametrize(
        "bad",
        [
            SignatureRecord(r=6, s=0, e=1, key=X),
            SignatureRecord(r=6, s=1, e=1, key=0),
            SignatureRecord(r=6, s=1, e=1, key=P256),
            SignatureRecord(r=6, s=1, e=1, curve="nope"),
            SignatureRecord(r=6, s=1, e=1, algorithm=None),
        ],
    )
    def test_regression_bad_record_keeps_findings(self, bad):
        kinds = [f.kind for f in audit([bad, *self._constant_nonce_pair(), bad])]
        assert kinds == ["record_invalid", "nonce_reuse", "nonce_repeat", "record_invalid"]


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

    @pytest.mark.parametrize(
        "lines",
        [
            [],
            ['{"r": 5, "s": 7}'],
            ["not json"],
            ["[1, 2]"],
            ['{"r": 5, "s": 7, "e": 1, "key": 0}'],
            ['{"r": 5, "s": 7, "e": 1}', '{"r": 5}'],
        ],
    )
    def test_regression_unchecked_batch_is_not_clean(self, tmp_path, lines):
        from tools.nonce_audit import main

        path = tmp_path / "batch.jsonl"
        path.write_text("\n".join(lines))
        assert main(["audit", str(path)]) == 2

    def test_regression_bad_record_does_not_hide_reuse(self, tmp_path, capsys):
        from tools.nonce_audit import main

        path = tmp_path / "batch.jsonl"
        path.write_text(
            '{"r": 5, "s": 7, "e": 1}\n{"r": 5, "s": 8, "e": 2}\n{"r": 6, "s": 0, "e": 1, "key": 3}\n'
        )
        assert main(["audit", str(path)]) == 1
        captured = capsys.readouterr()
        assert "nonce_reuse" in captured.out
        assert "record_invalid" in captured.err

    def test_regression_recover_reports_bad_input(self, capsys):
        from tools.nonce_audit import main

        assert main(["recover", "--key", "1", "--r", "1", "--s", "0", "--e", "1"]) == 2
        assert "not invertible" in capsys.readouterr().err
