"""Tests for the NTT polynomial mutator and its registry wiring."""

from __future__ import annotations

from fuzzer_tool.core.mutations.ntt_poly import (
    _MOD_BE,
    _MOD_LE,
    _ROOT_BE,
    ntt_poly_mutate,
    sniff_ntt_modulus,
)
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng


class TestSniffer:
    def test_sniffs_be_modulus(self):
        data = b"\x00\x01" + _MOD_BE + b"\x02"
        assert sniff_ntt_modulus(data) is True

    def test_sniffs_le_modulus(self):
        data = b"\x00\x01" + _MOD_LE + b"\x02"
        assert sniff_ntt_modulus(data) is True

    def test_falsification_no_modulus(self):
        data = b"\x00" * 64
        assert sniff_ntt_modulus(data) is False


class TestMutate:
    def test_injects_modulus_when_absent(self):
        rng = RandPool(seed=1)
        data = b"\x00" * 32
        out = ntt_poly_mutate(data, rng)
        assert sniff_ntt_modulus(out) is True

    def test_empty_input_returns_modulus(self):
        """PR #570 review: the injected modulus comes from the drawn field
        (fields_for), not always the default: a detected scheme's empty
        seeds get that scheme's modulus."""
        from fuzzer_tool.core.mutations.ntt_poly import _LITERALS

        rng = RandPool(seed=2)
        out = ntt_poly_mutate(b"", rng)
        assert sniff_ntt_modulus(out) is True
        assert any(lit in out for field in _LITERALS for lit in field[:2]), out

    def test_transform_preserves_length_when_modulus_present(self):
        rng = RandPool(seed=3)
        # 64 bytes = 16 little-endian 32-bit coeffs (power-of-two length).
        data = _MOD_BE + b"\x00" * 60
        out = ntt_poly_mutate(data, rng)
        assert len(out) == len(data)
        assert sniff_ntt_modulus(out) is True

    def test_adversarial_short_buffer(self):
        rng = RandPool(seed=4)
        data = b"\x01\x02"
        out = ntt_poly_mutate(data, rng)
        assert isinstance(out, (bytes, bytearray))
        assert len(out) >= 2


class TestInjectPreservesLength:
    """Inject used `_region(max_len=8)` as a cap; it rounds to multiples of 8.

    A 4-7 byte draw rounded to 0, `_region` returned (0, 0), and the
    short-buffer fallback appended the modulus to a 512-byte buffer.
    """

    def test_regression_ntt_inject_grew_long_buffer(self):
        # Draws: slot length 5, offset 101 (aligned to 100), BE modulus.
        rng = ScriptedRng(randints=[5, 101, 0], choice_idxs=[0])
        out = ntt_poly_mutate(bytes(512), rng)

        assert len(out) == 512
        assert out[100:104] == _MOD_BE
        assert out[:100] + out[104:] == bytes(508)

    def test_falsification_wide_slot_still_carries_root(self):
        # Slot draw 200 caps at 8: modulus, root coin 0, BE root.
        rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[0])
        out = ntt_poly_mutate(bytes(512), rng)

        assert len(out) == 512
        assert out[64:72] == _MOD_BE + _ROOT_BE

    def test_adversarial_minimum_buffer(self):
        # 5 bytes, slot 5 at offset 0: modulus fills 4, no growth.
        rng = ScriptedRng(randints=[5, 0, 0], choice_idxs=[0])
        out = ntt_poly_mutate(bytes(5), rng)

        assert len(out) == 5
        assert out[:4] == _MOD_BE


class TestRegistryWiring:
    def test_registered_in_regularity_band(self):
        assert "ntt_poly_mutate" in REGISTRY.names()
        assert REGISTRY.category_of("ntt_poly_mutate") == "regularity"


# FIPS 204 / 203 moduli and their spec roots of unity (zeta).
MLDSA_Q, MLDSA_ZETA, MLDSA_N = 8380417, 1753, 512
MLKEM_Q, MLKEM_ZETA, MLKEM_N = 3329, 17, 256

# Field order in _FIELDS: default, ML-DSA, ML-KEM.
_DEFAULT, _MLDSA, _MLKEM = 0, 1, 2


def _prime_factors(n: int) -> set[int]:
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    return out | ({n} if n > 1 else set())


def _naive_dft(a: list[int], w: int, q: int) -> list[int]:
    """O(n^2) reference: X_k = sum_j a_j w^(jk) mod q."""
    n = len(a)
    return [sum(a[j] * pow(w, j * k, q) for j in range(n)) % q for k in range(n)]


class TestPqFields:
    def test_generators_are_primitive_roots(self):
        from fuzzer_tool.core.mutations.ntt_poly import _FIELDS

        for fld in _FIELDS:
            q = fld.mod
            assert all(pow(fld.gen, (q - 1) // f, q) != 1 for f in _prime_factors(q - 1)), q

    def test_spec_roots_have_exact_order(self):
        from fuzzer_tool.core.mutations.ntt_poly import _FIELDS

        for idx, q, zeta, n in (
            (_MLDSA, MLDSA_Q, MLDSA_ZETA, MLDSA_N),
            (_MLKEM, MLKEM_Q, MLKEM_ZETA, MLKEM_N),
        ):
            assert (_FIELDS[idx].mod, _FIELDS[idx].root) == (q, zeta)
            assert pow(zeta, n, q) == 1 and pow(zeta, n // 2, q) == q - 1

    def test_sniffs_pq_moduli(self):
        assert sniff_ntt_modulus(b"\x00" + MLDSA_Q.to_bytes(4, "little") + b"\x00")
        assert sniff_ntt_modulus(b"\x00" + MLKEM_Q.to_bytes(2, "big") + b"\x00")

    def test_falsification_neighbour_values(self):
        assert not sniff_ntt_modulus((MLDSA_Q + 1).to_bytes(4, "little") + bytes(8))
        assert not sniff_ntt_modulus((MLKEM_Q - 1).to_bytes(2, "little") + bytes(8))

    def test_inject_mldsa_modulus_and_root(self):
        rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[_MLDSA])
        out = ntt_poly_mutate(bytes(512), rng)

        assert len(out) == 512
        assert out[64:72] == MLDSA_Q.to_bytes(4, "big") + MLDSA_ZETA.to_bytes(4, "big")

    def test_inject_mlkem_uses_16_bit_words(self):
        rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[_MLKEM])
        out = ntt_poly_mutate(bytes(512), rng)

        assert out[64:68] == MLKEM_Q.to_bytes(2, "big") + MLKEM_ZETA.to_bytes(2, "big")
        assert out[:64] + out[68:] == bytes(508)

    def test_transform_mldsa_matches_naive_dft(self):
        coeffs = [MLDSA_Q, 1, 2, 3]  # q reduces to 0
        data = b"".join(c.to_bytes(4, "little") for c in coeffs)
        # Draws: region length 16, offset 0, scale coin 1 (no scale).
        out = ntt_poly_mutate(data, ScriptedRng(randints=[16, 0, 1], choice_idxs=[_MLDSA]))

        w = pow(10, (MLDSA_Q - 1) // 4, MLDSA_Q)  # 10 generates Z_q*
        want = _naive_dft([c % MLDSA_Q for c in coeffs], w, MLDSA_Q)
        assert out == b"".join(x.to_bytes(4, "little") for x in want)

    def test_transform_mlkem_matches_naive_dft(self):
        coeffs = [MLKEM_Q, 7, 0, 4095]
        data = b"".join(c.to_bytes(2, "little") for c in coeffs)
        out = ntt_poly_mutate(data, ScriptedRng(randints=[8, 0, 1], choice_idxs=[_MLKEM]))

        w = pow(3, (MLKEM_Q - 1) // 4, MLKEM_Q)
        want = _naive_dft([c % MLKEM_Q for c in coeffs], w, MLKEM_Q)
        assert out == b"".join(x.to_bytes(2, "little") for x in want)

    def test_adversarial_mlkem_transform_capped_at_256_words(self):
        """3328 = 2^8 * 13: no 512-point NTT exists mod 3329."""
        data = MLKEM_Q.to_bytes(2, "little") + bytes(4094)
        # Draws: no halving (n stays at the cap), region 512 bytes at 0, no scale.
        out = ntt_poly_mutate(data, ScriptedRng(randints=[1, 512, 0, 1], choice_idxs=[_MLKEM]))

        assert len(out) == len(data)
        assert out[: MLKEM_N * 2] != data[: MLKEM_N * 2]
        assert out[MLKEM_N * 2 :] == data[MLKEM_N * 2 :]

    def test_falsification_absent_field_injects_instead(self):
        """ML-DSA modulus present, ML-KEM drawn: inject ML-KEM, leave q alone."""
        data = MLDSA_Q.to_bytes(4, "little") + bytes(60)
        out = ntt_poly_mutate(data, ScriptedRng(randints=[2, 32, 0], choice_idxs=[_MLKEM]))

        assert out[:4] == data[:4]
        assert out[32:34] == MLKEM_Q.to_bytes(2, "big")


class TestDetectedFields:
    """``fields_for``: a target's detected scheme narrows the field draw."""

    def test_detected_schemes_pick_their_fields(self):
        from fuzzer_tool.core.crypto_consts import CryptoAlgo as A
        from fuzzer_tool.core.mutations.ntt_poly import fields_for

        assert fields_for({A.MLKEM}) == (_MLKEM,)
        assert fields_for({A.MLDSA}) == (_MLDSA,)
        assert fields_for({A.MLDSA, A.MLKEM, A.SHA256}) == (_MLDSA, _MLKEM)

    def test_falsification_no_pq_scheme_keeps_all_fields(self):
        from fuzzer_tool.core.crypto_consts import CryptoAlgo as A
        from fuzzer_tool.core.mutations.ntt_poly import _FIELD_IDXS, fields_for

        assert fields_for(frozenset()) == _FIELD_IDXS
        assert fields_for({A.SHA256, A.KECCAK}) == _FIELD_IDXS

    def test_restricted_draw_indexes_the_subset(self):
        """choice index 0 over (ML-KEM,) is ML-KEM, not the default field."""
        rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[0])
        out = ntt_poly_mutate(bytes(512), rng, fields=(_MLKEM,))

        assert out[64:68] == MLKEM_Q.to_bytes(2, "big") + MLKEM_ZETA.to_bytes(2, "big")

    def test_adversarial_handler_uses_detected_scheme(self):
        """ML-KEM target: the handler's first draw lands on q = 3329."""
        from fuzzer_tool.core.crypto_consts import CryptoAlgo as A
        from fuzzer_tool.services.operators import OperatorEngine
        from tests.test_regression_operator_registry import _MockFuzzer

        f = _MockFuzzer()
        f.max_len = 4096
        f.crypto_algos = frozenset({A.MLKEM})
        f._rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[0])
        data = bytes(512)

        out = REGISTRY.dispatch(OperatorEngine(f))["ntt_poly_mutate"](bytearray(data), 0, data)

        assert bytes(out[64:68]) == MLKEM_Q.to_bytes(2, "big") + MLKEM_ZETA.to_bytes(2, "big")


class TestFalconField:
    """FN-DSA: q = 12289 = 3 * 2^12 + 1, 7 a 2048th root (Falcon vrfy.c), u16."""

    FALCON = 3  # _FIELDS index

    def test_root_order_and_cap(self):
        from fuzzer_tool.core.mutations.ntt_poly import _FIELDS

        fld = _FIELDS[self.FALCON]
        assert (fld.mod, fld.root, fld.width, fld.max_log2) == (12289, 7, 2, 12)
        assert pow(7, 2048, 12289) == 1 and pow(7, 1024, 12289) == 12288

    def test_detected_fndsa_picks_falcon_field(self):
        from fuzzer_tool.core.crypto_consts import CryptoAlgo as A
        from fuzzer_tool.core.mutations.ntt_poly import fields_for

        assert fields_for({A.FNDSA}) == (self.FALCON,)

    def test_inject_falcon_constants(self):
        rng = ScriptedRng(randints=[200, 64, 0, 0, 0], choice_idxs=[self.FALCON])
        out = ntt_poly_mutate(bytes(512), rng)
        assert out[64:68] == (12289).to_bytes(2, "big") + (7).to_bytes(2, "big")
