"""FN-DSA (FIPS 206, Falcon) signature and public-key mutator.

Encodings are written here from the Falcon specification v1.2 (3.11:
Compress, modq_encode), which FN-DSA keeps, not with the module under test:

    sig: 0x30 + logn | nonce (40) | per coefficient: sign, |v| & 127 (7 bits),
         |v| >> 7 zeros, a one; MSB first; zero padding
    pk:  0x00 + logn | 14-bit coefficients, MSB first
"""

from types import SimpleNamespace

import pytest

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.mutations.fndsa import fndsa_mutate, sniff_fndsa
from fuzzer_tool.core.operator_registry import REGISTRY, arm_crypto, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

Q = 12289
MAX_LEN = 8192
PADDED = {9: 666, 10: 1280}
NONCE = bytes(range(1, 41))
HDR = b"\x02m"  # harness prefix
# Mode indices, module order.
COEFF_EDGE, OVERLONG, MINUS_ZERO, PAD_BIT, SCALE, SIG_HEADER = range(6)
PK_EDGE, PK_HEADER = range(2)
SIG_EDGES = (0, 1, -1, 2047, -2047)
PK_EDGES = (0, Q - 1, Q, 0x3FFF)


def _coeffs(n):
    """|v| < 128 except every 16th (k = 1): ~9.06 bits each."""
    return [(((i * 37) % 201) - 100) if i % 16 else (200 if i % 32 else -200) for i in range(n)]


def _tok(v):
    m = abs(v)
    return ("1" if v < 0 else "0") + format(m & 127, "07b") + "0" * (m >> 7) + "1"


def _pack(bits, size=None):
    bits += "0" * (-len(bits) % 8)
    raw = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
    return raw if size is None else raw + bytes(size - len(raw))


def _sig(logn, coeffs=None, padded=False, toks=None):
    n = 1 << logn
    bits = "".join(toks if toks is not None else map(_tok, coeffs or _coeffs(n)))
    s2 = _pack(bits, PADDED[logn] - 41 if padded else None)
    return bytes((0x30 + logn,)) + NONCE + s2


def _decode_sig(sig, logn):
    """Coefficients back out of a signature (test-side decoder)."""
    bits = "".join(format(b, "08b") for b in sig[41:])
    out, i = [], 0
    for _ in range(1 << logn):
        s, low = bits[i], int(bits[i + 1 : i + 8], 2)
        j = bits.index("1", i + 8)
        out.append(-(low | (j - i - 8) << 7) if s == "1" else low | (j - i - 8) << 7)
        i = j + 1
    return out, bits[i:]


def _pk_coeffs(n):
    return [(i * 4099 + 7) % Q for i in range(n)]


def _pk(logn, coeffs=None):
    n = 1 << logn
    bits = "".join(format(c, "014b") for c in (coeffs or _pk_coeffs(n)))
    return bytes((logn,)) + _pack(bits)


def _decode_pk(pk, logn):
    bits = "".join(format(b, "08b") for b in pk[1:])
    return [int(bits[i * 14 : i * 14 + 14], 2) for i in range(1 << logn)]


def _run(data, choices=(), ints=(), max_len=MAX_LEN):
    return fndsa_mutate(data, ScriptedRng(choice_idxs=list(choices), randints=list(ints)), max_len)


# ── sniffer ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("logn", [9, 10])
def test_sniffs_signature_and_public_key(logn):
    assert sniff_fndsa(HDR + _sig(logn))
    assert sniff_fndsa(HDR + _sig(logn, padded=True))
    assert sniff_fndsa(HDR + _pk(logn))


def test_falsify_signature_sniffer():
    toks = list(map(_tok, _coeffs(512)))
    minus_zero = toks[:5] + ["100000001"] + toks[6:]
    bad = [
        _sig(9, toks=minus_zero),
        _sig(9, toks=toks[:-1] + [toks[-1] + "1"]),  # nonzero padding bit
        b"\x3a" + _sig(9)[1:],  # 1024 header on a 512 body
        _sig(9)[:-1],  # truncated
    ]
    for blob in bad:
        assert not sniff_fndsa(blob)


def test_adversarial_overlong_coefficient_is_not_canonical():
    """|v| = 2048 needs 16 unary zeros: the decoder must reject (|v| <= 2047)."""
    toks = list(map(_tok, _coeffs(512)))
    toks[3] = "0" + "0000000" + "0" * 16 + "1"
    assert not sniff_fndsa(_sig(9, toks=toks))


def test_adversarial_probe_cap():
    """Header-byte decoys in the size window before the real header: after the cap, missed."""
    from fuzzer_tool.core.mutations.fndsa import _MAX_SIG_PROBES

    sig = _sig(9)
    room = PADDED[9] - len(sig)  # window bytes before the real header

    def lead(k):
        return b"\x39" * k + bytes(room - k)

    assert sniff_fndsa(lead(_MAX_SIG_PROBES - 1) + sig)
    assert not sniff_fndsa(lead(_MAX_SIG_PROBES) + sig)


def test_falsify_public_key_sniffer():
    c = _pk_coeffs(512)
    c[7] = Q
    for blob in (_pk(9, c), bytes((9,)) + bytes(896), b"\x0a" + _pk(9)[1:], b"\xff" * 897):
        assert not sniff_fndsa(blob)


# ── signature modes ───────────────────────────────────────────────────


@pytest.mark.parametrize("idx", [0, 16, 511])
def test_sig_coeff_edge_every_value(idx):
    data = HDR + _sig(9, padded=True)
    old = _coeffs(512)
    cands = [v for v in SIG_EDGES if v != old[idx]]
    for vi, want in enumerate(cands):
        out = _run(data, [COEFF_EDGE, vi], [idx])

        assert out[: len(HDR) + 41] == data[: len(HDR) + 41] and len(out) == len(data)
        got, pad = _decode_sig(out[len(HDR) :], 9)
        expect = list(old)
        expect[idx] = want
        assert got == expect and set(pad) <= {"0"}


def test_sig_overlong_and_minus_zero_tokens():
    sig = _sig(9, padded=True)
    toks = list(map(_tok, _coeffs(512)))

    over = list(toks)
    over[2] = ("1" if _coeffs(512)[2] < 0 else "0") + "0000000" + "0" * 16 + "1"
    assert _run(sig, [OVERLONG], [2]) == _sig(9, toks=over, padded=True)

    mz = list(toks)
    mz[9] = "100000001"
    assert _run(sig, [MINUS_ZERO], [9]) == _sig(9, toks=mz, padded=True)


def test_sig_pad_bit_follows_last_coefficient():
    sig = _sig(9, padded=True)
    toks = list(map(_tok, _coeffs(512)))
    assert _run(sig, [PAD_BIT]) == _sig(9, toks=toks[:-1] + [toks[-1] + "1"], padded=True)


def test_sig_scale_doubles_every_coefficient_clipped():
    """Norm bound path: (s1, s2) norm x4. Output may outgrow the padded size."""
    sig = _sig(9)
    out = _run(sig, [SCALE])
    want = [max(-2047, min(2047, 2 * v)) for v in _coeffs(512)]
    assert _decode_sig(out, 9)[0] == want


def test_sig_header_values():
    sig = _sig(9)
    for idx, hdr in enumerate((0x3A, 0x59, 0x09)):  # other logn, CT format, pk header
        assert _run(sig, [SIG_HEADER, idx]) == bytes((hdr,)) + sig[1:]


# ── public-key modes ──────────────────────────────────────────────────


@pytest.mark.parametrize("idx", [0, 1, 1023])
def test_pk_coeff_edge_every_value(idx):
    pk = _pk(10)
    old = _pk_coeffs(1024)
    cands = [v for v in PK_EDGES if v != old[idx]]
    for vi, want in enumerate(cands):
        out = _run(HDR + pk, [PK_EDGE, vi], [idx])
        expect = list(old)
        expect[idx] = want
        assert _decode_pk(out[len(HDR) :], 10) == expect


def test_pk_header_values():
    pk = _pk(9)
    for idx, hdr in enumerate((0x0A, 0x39, 0x89)):  # other logn, sig header, high bit
        assert _run(pk, [PK_HEADER, idx]) == bytes((hdr,)) + pk[1:]


# ── declines ──────────────────────────────────────────────────────────


def test_adversarial_declines():
    assert _run(bytes(700)) is None  # nothing to edit: no fallback layout
    sig = _sig(9)
    assert _run(sig, [SCALE], max_len=len(sig)) is None  # scaled s2 grows


def test_real_rng_never_raises():
    rng = RandPool(seed=3)
    for data in (_sig(9), _sig(10, padded=True), _pk(9), HDR + _pk(10)):
        for _ in range(24):
            out = fndsa_mutate(data, rng, MAX_LEN)
            assert out is None or len(out) <= MAX_LEN


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_with_sniffer_and_armed():
    op = "fndsa_mutate"
    assert REGISTRY.category_of(op) == "format"
    assert format_gate_matches(op, _sig(9)) is True
    assert format_gate_matches(op, bytes(700)) is False

    f = SimpleNamespace()
    arm_crypto(f, {CryptoAlgo.FNDSA})
    assert op in f._live_formats


def test_handler_dispatch():
    from fuzzer_tool.services.operators import OperatorEngine
    from tests.test_regression_operator_registry import _MockFuzzer

    f = _MockFuzzer()
    f.max_len = MAX_LEN
    f._rng = ScriptedRng(choice_idxs=[SIG_HEADER, 0])
    data = _sig(9)

    out = REGISTRY.dispatch(OperatorEngine(f))["fndsa_mutate"](bytearray(data), 0, data)

    assert out[0] == 0x3A
