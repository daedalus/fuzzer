"""ECDSA signature and SEC1 point mutators for secp256k1 and P-256.

Fixtures are encoded here from X9.62 / SEC 1 (DER ECDSA-Sig-Value,
uncompressed/compressed/hybrid points), not with the module under test.
"""

from types import SimpleNamespace

import pytest

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.ec import P256, SECP256K1, point_mul
from fuzzer_tool.core.mutations.ecdsa import (
    curves_for,
    ec_point_mutate,
    ecdsa_sig_mutate,
    sniff_der_sig,
    sniff_ec_point,
)
from fuzzer_tool.core.operator_registry import REGISTRY, arm_crypto, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

U256 = 1 << 256
MAX_LEN = 4096
BOTH = (SECP256K1, P256)


def _int(v: int) -> bytes:
    """DER INTEGER, non-negative, minimal."""
    body = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
    if body[0] & 0x80:
        body = b"\x00" + body
    return b"\x02" + bytes((len(body),)) + body


def _sig(r: int, s: int) -> bytes:
    body = _int(r) + _int(s)
    return b"\x30" + bytes((len(body),)) + body


def _point(x: int, y: int) -> bytes:
    return b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")


def _decode_sig(blob: bytes) -> tuple[int, int]:
    """(r, s) of the DER signature at the start of *blob*."""
    assert blob[0] == 0x30 and blob[2] == 0x02
    lr = blob[3]
    r = int.from_bytes(blob[4 : 4 + lr], "big")
    assert blob[4 + lr] == 0x02
    ls = blob[5 + lr]
    s = int.from_bytes(blob[6 + lr : 6 + lr + ls], "big")
    assert blob[1] == 4 + lr + ls
    return r, s


R, S = 0x1234 << 200, 0x5678 << 190
PREFIX, SUFFIX = b"hdr:", b":tail"


# ── sniffers ──────────────────────────────────────────────────────────


def test_sniffs_der_signature_inside_input():
    assert sniff_der_sig(PREFIX + _sig(R, S) + SUFFIX)


@pytest.mark.parametrize(
    "blob",
    [
        _sig(R, S)[:-1],  # truncated
        b"\x30\x06\x02\x01\x00\x02\x01\x01",  # r = 0
        b"\x30\x06\x02\x01\x80\x02\x01\x01",  # negative r
        b"\x30\x07\x02\x01\x01\x02\x01\x01",  # outer length lies
        bytes(64),
    ],
)
def test_falsify_der_sniffer(blob):
    assert not sniff_der_sig(blob)


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
def test_sniffs_uncompressed_point(c):
    assert sniff_ec_point(PREFIX + _point(c.gx, c.gy) + SUFFIX)


def test_falsify_point_sniffer_off_curve_and_random():
    assert not sniff_ec_point(_point(SECP256K1.gx, SECP256K1.gy ^ 1))
    assert not sniff_ec_point(b"\x04" + RandPool(seed=5).randbytes(4095))


def test_adversarial_point_scan_is_bounded():
    """0x04 positions are capped (a 0x04 run cost 11 ms per 4 KiB); others are free."""
    from fuzzer_tool.core.mutations.ecdsa import _MAX_PT_PROBES, _MAX_PT_SCAN

    pt = _point(P256.gx, P256.gy)
    assert not sniff_ec_point(b"\x04" * (_MAX_PT_SCAN + 1) + pt)
    assert sniff_ec_point(b"\x01" * 4096 + pt)
    # Windows overlapping the point are distinct: one per preceding 0x04.
    assert sniff_ec_point(b"\x04" * (_MAX_PT_PROBES - 2) + pt)
    assert not sniff_ec_point(b"\x04" * _MAX_PT_PROBES + pt)


def test_adversarial_sniffers_on_short_input():
    for blob in (b"", b"\x30", b"\x04" + bytes(10)):
        assert not sniff_der_sig(blob) and not sniff_ec_point(blob)


# ── ecdsa_sig_mutate ──────────────────────────────────────────────────


def _sig_cands(c, v):
    """Edit order documented in the module, derived here independently."""
    n, p = c.n, c.p
    raw = (
        0,
        1,
        n - 1,
        n,
        n + 1,
        (n - 1) // 2,
        (n + 1) // 2,
        p - 1,
        p,
        U256 - 1,
        (n - v) % n,
        v + n,
    )
    return [x for x in dict.fromkeys(raw) if x != v and x < U256]


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
@pytest.mark.parametrize("field", [0, 1])
def test_sig_edit_every_candidate(c, field):
    data = PREFIX + _sig(R, S) + SUFFIX
    cur = (R, S)[field]
    for idx, want in enumerate(_sig_cands(c, cur)):
        rng = ScriptedRng(choice_idxs=[0, BOTH.index(c), idx], randints=[field])
        out = ecdsa_sig_mutate(data, rng, BOTH, MAX_LEN)

        assert out.startswith(PREFIX) and out.endswith(SUFFIX)
        got = _decode_sig(out[len(PREFIX) : -len(SUFFIX)])
        assert got == ((want, S) if field == 0 else (R, want))


def test_sig_untouched_integer_keeps_its_bytes():
    """A BER-padded s stays byte-identical when r is edited."""
    padded_s = b"\x02\x03\x00\x00\x07"
    body = _int(R) + padded_s
    sig = b"\x30" + bytes((len(body),)) + body
    out = ecdsa_sig_mutate(sig, ScriptedRng(choice_idxs=[0, 0, 0], randints=[0]), BOTH, MAX_LEN)

    assert out.endswith(padded_s)


def test_sig_negate_s_gives_high_s():
    c = SECP256K1
    data = _sig(R, S)
    idx = _sig_cands(c, S).index(c.n - S)
    out = ecdsa_sig_mutate(data, ScriptedRng(choice_idxs=[0, 0, idx], randints=[1]), BOTH, MAX_LEN)

    assert _decode_sig(out) == (R, c.n - S)


def test_adversarial_sig_declines_without_site_or_over_max_len():
    assert ecdsa_sig_mutate(bytes(80), ScriptedRng(), BOTH, MAX_LEN) is None
    data = _sig(1, 1)
    rng = ScriptedRng(choice_idxs=[0, 0, _sig_cands(SECP256K1, 1).index(U256 - 1)], randints=[0])
    assert ecdsa_sig_mutate(data, rng, BOTH, len(data)) is None


def test_curves_for_detected_algos():
    assert curves_for({CryptoAlgo.SECP256K1}) == (SECP256K1,)
    assert curves_for({CryptoAlgo.P256, CryptoAlgo.SHA256}) == (P256,)
    assert curves_for(frozenset()) == BOTH


# ── ec_point_mutate ───────────────────────────────────────────────────


def _pt_mutate(c, mode, extra_choice=(), randints=()):
    data = PREFIX + _point(c.gx, c.gy) + SUFFIX
    rng = ScriptedRng(choice_idxs=[0, mode, *extra_choice], randints=list(randints))
    out = ec_point_mutate(data, rng, MAX_LEN)
    assert out.startswith(PREFIX) and out.endswith(SUFFIX)
    return out[len(PREFIX) : -len(SUFFIX)]


# Mode indices, module order.
NEGATE, OFF_CURVE, X_OVERFLOW, COMPRESS, COMPRESS_FLIP, HYBRID_FLIP, INFINITY, KNOWN, CROSS = range(
    9
)


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
def test_point_negate_and_off_curve(c):
    assert _pt_mutate(c, NEGATE) == _point(c.gx, c.p - c.gy)
    assert _pt_mutate(c, OFF_CURVE) == _point(c.gx, c.gy ^ 1)


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
def test_point_x_overflow(c):
    for idx, x in enumerate((c.p, c.p + 1, U256 - 1)):
        assert _pt_mutate(c, X_OVERFLOW, [idx]) == _point(x, c.gy)


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
def test_point_compressed_and_hybrid_forms(c):
    odd = c.gy & 1
    x = c.gx.to_bytes(32, "big")
    y = c.gy.to_bytes(32, "big")
    assert _pt_mutate(c, COMPRESS) == bytes((2 + odd,)) + x
    assert _pt_mutate(c, COMPRESS_FLIP) == bytes((3 - odd,)) + x
    assert _pt_mutate(c, HYBRID_FLIP) == bytes((7 - odd,)) + x + y
    assert _pt_mutate(c, INFINITY) == b"\x00"


@pytest.mark.parametrize("c", BOTH, ids=lambda c: c.name)
def test_point_known_and_cross_curve(c):
    two_g = point_mul(c, 2, c.g)
    assert _pt_mutate(c, KNOWN, [1]) == _point(*two_g)  # G itself is skipped
    other = P256 if c is SECP256K1 else SECP256K1
    assert _pt_mutate(c, CROSS) == _point(other.gx, other.gy)


def test_falsify_known_point_skips_itself():
    """G is not offered as a replacement for G: candidates are -G, 2G."""
    c = SECP256K1
    out = _pt_mutate(c, KNOWN, [0])
    assert out == _point(c.gx, c.p - c.gy)


def test_adversarial_point_declines():
    assert ec_point_mutate(bytes(100), ScriptedRng(), MAX_LEN) is None
    data = _point(P256.gx, P256.gy)
    # Hybrid keeps 65 bytes; a max_len below the input still declines.
    assert ec_point_mutate(data, ScriptedRng(choice_idxs=[0, HYBRID_FLIP]), 64) is None


def test_real_rng_never_raises():
    data = PREFIX + _sig(R, S) + _point(P256.gx, P256.gy) + SUFFIX
    rng = RandPool(seed=11)
    for _ in range(64):
        for out in (
            ecdsa_sig_mutate(data, rng, BOTH, MAX_LEN),
            ec_point_mutate(data, rng, MAX_LEN),
        ):
            assert out is None or len(out) <= MAX_LEN


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_with_sniffers():
    for op, hit, miss in (
        ("ecdsa_sig_mutate", _sig(R, S), bytes(72)),
        ("ec_point_mutate", _point(P256.gx, P256.gy), bytes(65)),
    ):
        assert REGISTRY.category_of(op) == "format"
        assert format_gate_matches(op, hit) is True
        assert format_gate_matches(op, miss) is False


@pytest.mark.parametrize("algo", [CryptoAlgo.SECP256K1, CryptoAlgo.P256])
def test_arm_crypto_makes_ec_ops_live(algo):
    f = SimpleNamespace()
    arm_crypto(f, {algo})
    assert {"ecdsa_sig_mutate", "ec_point_mutate"} <= f._live_formats


def test_context_carries_crypto_algos():
    from fuzzer_tool.core.mutator_interface import MutationContext

    f = SimpleNamespace(crypto_algos=frozenset({CryptoAlgo.P256}))
    assert MutationContext.from_fuzzer(f).crypto_algos == {CryptoAlgo.P256}
    assert MutationContext.from_fuzzer(SimpleNamespace()).crypto_algos == frozenset()


def test_handler_restricts_edits_to_detected_curve():
    """Target carries P-256 only: curve choice 0 is P-256 (with both it is secp256k1)."""
    from fuzzer_tool.services.operators import OperatorEngine
    from tests.test_regression_operator_registry import _MockFuzzer

    f = _MockFuzzer()
    f.max_len = MAX_LEN
    f.crypto_algos = frozenset({CryptoAlgo.P256})
    r1 = P256
    idx = _sig_cands(r1, S).index(r1.n - S)
    f._rng = ScriptedRng(choice_idxs=[0, 0, idx], randints=[1])
    data = _sig(R, S)

    out = REGISTRY.dispatch(OperatorEngine(f))["ecdsa_sig_mutate"](bytearray(data), 0, data)

    assert _decode_sig(bytes(out)) == (R, r1.n - S)
