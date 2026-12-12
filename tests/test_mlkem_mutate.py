"""ML-KEM (FIPS 203) encapsulation / decapsulation key mutator.

Fixtures are encoded here from FIPS 203 (ByteEncode12, 7.1 key layouts),
not with the module under test; H is SHA3-256.
"""

import hashlib
from types import SimpleNamespace

import pytest

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.mutations.mlkem import mlkem_key_mutate, sniff_mlkem_key
from fuzzer_tool.core.operator_registry import REGISTRY, arm_crypto, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

Q = 3329
N = 256
MAX_LEN = 8192
EDGES = (0, Q - 1, Q, 4095)  # module order
# Mode indices: ek offers coeff_edge only; dk all three.
COEFF_EDGE, HASH_BREAK, COEFF_REHASH = range(3)


def _encode12(coeffs: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(coeffs), 2):
        a, b = coeffs[i], coeffs[i + 1]
        out += bytes((a & 0xFF, (a >> 8) | ((b & 0xF) << 4), b >> 4))
    return bytes(out)


def _decode12(raw: bytes) -> list[int]:
    out = []
    for i in range(0, len(raw), 3):
        b0, b1, b2 = raw[i : i + 3]
        out += [b0 | (b1 & 0xF) << 8, b1 >> 4 | b2 << 4]
    return out


def _coeffs(k: int, salt: int) -> list[int]:
    return [(i * 1103 + salt * 17 + 5) % Q for i in range(N * k)]


def _ek(k: int, salt: int = 1) -> bytes:
    return _encode12(_coeffs(k, salt)) + bytes((salt * 7 + i * 37) % 256 for i in range(32))


def _dk(k: int) -> bytes:
    ek = _ek(k, 2)
    return _encode12(_coeffs(k, 3)) + ek + hashlib.sha3_256(ek).digest() + b"\x5a" * 32


# ── sniffer ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [2, 3, 4])
def test_sniffs_ek_and_dk_at_tail(k):
    assert sniff_mlkem_key(b"hdr" + _ek(k))
    assert sniff_mlkem_key(b"hdr" + _dk(k))


def test_falsify_sniffer():
    ek = bytearray(_ek(2))
    ek[0:2] = bytes((Q & 0xFF, Q >> 8))  # coefficient 0 := q
    bad_hash = bytearray(_dk(2))
    bad_hash[-33] ^= 1
    for blob in (bytes(ek), bytes(bad_hash), b"\xff" * 800, bytes(800), _ek(2)[:-1]):
        assert not sniff_mlkem_key(blob)


def test_adversarial_zero_seed_or_zero_coeffs_rejected():
    """Zero rho (all 32 bytes equal) is a constant fill, not a key.
    Zero *coefficients* with a real rho are valid (PR #570 review): a
    canonical ek may carry all-zero polynomials."""
    assert not sniff_mlkem_key(_ek(2)[:-32] + bytes(32))
    assert not sniff_mlkem_key(b"\x01" * 4096)  # rho constant: rejected


def test_regression_zero_coefficient_ek_is_valid():
    """PR #570 review: a canonical ek with all-zero coefficients (rho real)
    must sniff; it used to miss the format mutator entirely."""
    assert sniff_mlkem_key(bytes(768) + _ek(2)[-32:]) is True


# ── coeff_edge ────────────────────────────────────────────────────────


@pytest.mark.parametrize("idx", [0, 7, N * 2 - 1])
def test_ek_coeff_edge_every_value(idx):
    data = b"pre" + _ek(2)
    old = _coeffs(2, 1)
    cands = [v for v in EDGES if v != old[idx]]
    for vi, want in enumerate(cands):
        rng = ScriptedRng(choice_idxs=[COEFF_EDGE, 0, vi], randints=[idx])
        out = mlkem_key_mutate(data, rng, MAX_LEN)

        assert len(out) == len(data) and out[:3] == b"pre" and out[-32:] == data[-32:]
        expect = list(old)
        expect[idx] = want
        assert _decode12(out[3:-32]) == expect


def test_largest_canonical_tail_wins():
    """The 1184 and 800 tails of an ML-KEM-1024 ek are canonical too."""
    data = _ek(4)
    out = mlkem_key_mutate(data, ScriptedRng(choice_idxs=[0, 0, 2], randints=[0]), MAX_LEN)
    assert _decode12(out[: N * 4 * 3 // 2])[0] == Q  # coefficient 0 of the 1024 key


def test_dk_coeff_edge_in_dk_pke_keeps_hash():
    data = _dk(2)
    rng = ScriptedRng(choice_idxs=[COEFF_EDGE, 0, 2], randints=[3])  # region dk_PKE, value q
    out = mlkem_key_mutate(data, rng, MAX_LEN)

    assert _decode12(out[:768])[3] == Q
    assert out[768:] == data[768:]


# ── dk hash modes ─────────────────────────────────────────────────────


def test_dk_hash_break():
    data = _dk(3)
    out = mlkem_key_mutate(data, ScriptedRng(choice_idxs=[HASH_BREAK], randints=[5]), MAX_LEN)

    h = len(data) - 64
    assert out[h + 5] == data[h + 5] ^ 0xFF
    assert out[: h + 5] + out[h + 6 :] == data[: h + 5] + data[h + 6 :]


def test_dk_coeff_rehash_passes_hash_check():
    k = 2
    data = _dk(k)
    rng = ScriptedRng(choice_idxs=[COEFF_REHASH, 3], randints=[1])  # value 4095
    out = mlkem_key_mutate(data, rng, MAX_LEN)

    ek = out[384 * k : 768 * k + 32]
    assert _decode12(ek[:-32])[1] == 4095
    assert out[768 * k + 32 : 768 * k + 64] == hashlib.sha3_256(ek).digest()
    assert sniff_mlkem_key(out)  # still a dk: later picks keep working


# ── declines and fallback ─────────────────────────────────────────────


def test_fallback_uses_largest_fitting_ek():
    """Armed input without a canonical tail: tail read as the largest ek that fits."""
    data = b"\xff" * 1200
    out = mlkem_key_mutate(data, ScriptedRng(choice_idxs=[0, 0, 0], randints=[0]), MAX_LEN)

    tail = out[-1184:]
    assert _decode12(tail[:3])[0] == 0
    assert out[:-1184] == data[:-1184]


def test_adversarial_declines():
    assert mlkem_key_mutate(b"\x01" * 799, ScriptedRng(), MAX_LEN) is None
    assert mlkem_key_mutate(_ek(2), ScriptedRng(choice_idxs=[0, 0, 0], randints=[0]), 799) is None


def test_real_rng_never_raises():
    rng = RandPool(seed=4)
    for data in (_ek(3), _dk(4), b"\x00" * 900, _ek(2) + b"tail"):
        for _ in range(32):
            out = mlkem_key_mutate(data, rng, MAX_LEN)
            assert out is None or len(out) == len(data)


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_with_sniffer_and_armed():
    op = "mlkem_key_mutate"
    assert REGISTRY.category_of(op) == "format"
    assert format_gate_matches(op, _ek(2)) is True
    assert format_gate_matches(op, b"\xff" * 800) is False

    f = SimpleNamespace()
    arm_crypto(f, {CryptoAlgo.MLKEM})
    assert op in f._live_formats


def test_handler_dispatch():
    from fuzzer_tool.services.operators import OperatorEngine
    from tests.test_regression_operator_registry import _MockFuzzer

    f = _MockFuzzer()
    f.max_len = MAX_LEN
    f._rng = ScriptedRng(choice_idxs=[0, 0, 2], randints=[0])
    data = _ek(2)

    out = REGISTRY.dispatch(OperatorEngine(f))["mlkem_key_mutate"](bytearray(data), 0, data)

    assert _decode12(bytes(out[:3]))[0] == Q
