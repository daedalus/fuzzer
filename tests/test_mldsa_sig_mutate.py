"""ML-DSA (FIPS 204) signature mutator: tail sniffer, field edits, wiring.

Fixtures are built here from FIPS 204 table 1 and sigEncode (alg. 26),
not from the module under test: z packs ``gamma1 - z`` in ``gamma1_bits+1``
bit fields, LE; the hint block is omega index bytes then k row ends.
"""

from types import SimpleNamespace

import pytest

from fuzzer_tool.core.mutations.mldsa_sig import (
    hint_disorder,
    hint_end,
    hint_pad,
    mldsa_sig_mutate,
    sniff_mldsa_sig,
    z_edge,
)
from fuzzer_tool.core.operator_registry import REGISTRY, arm_crypto, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

N = 256

# FIPS 204 table 1: k, l, omega, ctilde bytes, gamma1 bits, beta = tau * eta.
SETS = {
    "44": SimpleNamespace(k=4, l=4, omega=80, ctilde=32, g1_bits=17, beta=39 * 2),
    "65": SimpleNamespace(k=6, l=5, omega=55, ctilde=48, g1_bits=19, beta=49 * 4),
    "87": SimpleNamespace(k=8, l=7, omega=75, ctilde=64, g1_bits=19, beta=60 * 2),
}
# FIPS 204 table 2 signature sizes.
SIG_BYTES = {"44": 2420, "65": 3309, "87": 4627}


def _zbits(p):
    return p.g1_bits + 1


def _z_region(p, coeffs=None):
    """BitPack(z, gamma1 - 1, gamma1); all-zero z by default."""
    g1 = 1 << p.g1_bits
    coeffs = coeffs or [0] * (p.l * N)
    acc = sum((g1 - z) << (i * _zbits(p)) for i, z in enumerate(coeffs))
    return acc.to_bytes(p.l * N * _zbits(p) // 8, "little")


def _hints(p, rows):
    """HintBitPack: indices, zero padding, row ends."""
    rows = list(rows) + [()] * (p.k - len(rows))
    idx, ends = [], []
    for row in rows:
        idx.extend(row)
        ends.append(len(idx))
    return bytes(idx) + bytes(p.omega - len(idx)) + bytes(ends)


def _sig(name="44", rows=((1, 5), (), (7,))):
    p = SETS[name]
    return bytes(p.ctilde) + _z_region(p) + _hints(p, rows)


def _z_at(sig, p, i):
    """Coefficient i of z, decoded from the fixture layout."""
    raw = int.from_bytes(sig[p.ctilde : p.ctilde + p.l * N * _zbits(p) // 8], "little")
    return (1 << p.g1_bits) - ((raw >> (i * _zbits(p))) & ((1 << _zbits(p)) - 1))


def _hint_block(sig, p):
    return sig[-(p.omega + p.k) :]


# ── sniffer ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(SETS))
def test_fixture_sizes_match_fips204(name):
    assert len(_sig(name)) == SIG_BYTES[name]


@pytest.mark.parametrize("name", list(SETS))
def test_sniffs_canonical_signature(name):
    assert sniff_mldsa_sig(_sig(name)) is True


def test_sniffs_signature_at_tail_of_harness_input():
    assert sniff_mldsa_sig(b"\x01" + bytes(1312) + b"msg" + _sig()) is True


def test_falsify_zero_fill_is_not_a_signature():
    """All-zero z packs to z = gamma1, outside the verify bound."""
    assert sniff_mldsa_sig(bytes(SIG_BYTES["44"])) is False


def test_falsify_random_bytes():
    assert sniff_mldsa_sig(RandPool(seed=7).randbytes(SIG_BYTES["87"])) is False


@pytest.mark.parametrize(
    "rows",
    [
        ((5, 1),),  # not increasing
        ((3, 3),),  # duplicate
    ],
)
def test_falsify_non_canonical_hints(rows):
    assert sniff_mldsa_sig(_sig(rows=rows)) is False


def test_regression_zero_hint_signature_is_canonical():
    """PR #569 review: a valid zero-hint signature (all rows empty, z in
    bound) must sniff, not fail: FIPS 204 packs zero hints legitimately."""
    assert sniff_mldsa_sig(_sig(rows=())) is True


def test_falsify_nonzero_padding():
    sig = bytearray(_sig())
    p = SETS["44"]
    sig[-(p.k + 1)] = 9  # last padding byte
    assert sniff_mldsa_sig(bytes(sig)) is False


def test_adversarial_short_and_empty():
    assert sniff_mldsa_sig(b"") is False
    assert sniff_mldsa_sig(_sig()[1:]) is False


# ── z_edge ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("edge", range(6))
def test_z_edge_writes_boundary_coefficient(edge):
    p = SETS["44"]
    g1 = 1 << p.g1_bits
    bound = g1 - p.beta
    expected = (bound - 1, bound, 1 - bound, -bound, g1, 1 - g1)[edge]
    sig = _sig()
    coeff = 333  # straddles a byte boundary: 333 * 18 bits

    out = z_edge(sig, p_of("44"), ScriptedRng(randints=[coeff], choice_idxs=[edge]))

    assert _z_at(out, p, coeff) == expected
    assert all(_z_at(out, p, i) == 0 for i in (coeff - 1, coeff + 1))
    assert len(out) == len(sig)
    lo = p.ctilde + coeff * _zbits(p) // 8
    hi = p.ctilde + ((coeff + 1) * _zbits(p) + 7) // 8
    assert out[:lo] == sig[:lo] and out[hi:] == sig[hi:]


def test_z_edge_last_coefficient_stays_in_region():
    p = SETS["87"]
    sig = _sig("87")
    last = p.l * N - 1

    out = z_edge(sig, p_of("87"), ScriptedRng(randints=[last], choice_idxs=[1]))

    assert _z_at(out, p, last) == (1 << p.g1_bits) - p.beta
    assert _hint_block(out, p) == _hint_block(sig, p)


def test_z_edge_declines_no_op():
    """Coefficient already at the drawn edge: nothing to change."""
    p = SETS["44"]
    g1 = 1 << p.g1_bits
    coeffs = [0] * (p.l * N)
    coeffs[5] = g1  # edge index 4
    sig = bytes(p.ctilde) + _z_region(p, coeffs) + _hints(p, ((1, 5),))

    assert z_edge(sig, p_of("44"), ScriptedRng(randints=[5], choice_idxs=[4])) is None


# ── hint edits ────────────────────────────────────────────────────────


def test_hint_disorder_swap_and_duplicate():
    p = SETS["44"]
    swap = hint_disorder(_sig(), p_of("44"), ScriptedRng(choice_idxs=[0], randints=[0]))
    dup = hint_disorder(_sig(), p_of("44"), ScriptedRng(choice_idxs=[0], randints=[1]))

    assert _hint_block(swap, p)[:2] == bytes((5, 1))
    assert _hint_block(dup, p)[:2] == bytes((1, 1))
    assert sniff_mldsa_sig(swap) is False and sniff_mldsa_sig(dup) is False


class _Spy(ScriptedRng):
    """Records every sequence offered to ``choice``."""

    def choice(self, seq):
        self.seen = [*getattr(self, "seen", []), list(seq)]
        return super().choice(seq)


def test_hint_disorder_never_crosses_rows():
    """Rows (1,5),(),(7,): only the pair inside row 0 (index 0) is a candidate."""
    spy = _Spy(choice_idxs=[0], randints=[0])
    hint_disorder(_sig(), p_of("44"), spy)

    assert spy.seen == [[0]]


def test_adversarial_hint_disorder_declines_single_hint_rows():
    sig = _sig(rows=((1,), (2,)))
    assert hint_disorder(sig, p_of("44"), ScriptedRng()) is None


def test_hint_pad_writes_nonzero_padding():
    p = SETS["44"]
    out = hint_pad(_sig(), p_of("44"), ScriptedRng(choice_idxs=[0], randints=[0xAB]))

    assert _hint_block(out, p)[3] == 0xAB  # 3 hints, first padding slot
    assert sniff_mldsa_sig(out) is False


def test_adversarial_hint_pad_declines_full_block():
    p = SETS["44"]
    full = tuple(range(p.omega))
    assert hint_pad(_sig(rows=(full,)), p_of("44"), ScriptedRng()) is None


def test_hint_end_skips_current_value():
    """Row 0 ends at 2: candidates 0, omega, omega+1, 0xff (none equal 2)."""
    p = SETS["44"]
    out = hint_end(_sig(), p_of("44"), ScriptedRng(randints=[0], choice_idxs=[2]))

    assert _hint_block(out, p)[p.omega] == p.omega + 1
    assert sniff_mldsa_sig(out) is False


def test_hint_end_decreasing_row_end():
    """Row 2 after a row ending at 2: prev - 1 = 1 is the extra edge."""
    p = SETS["44"]
    out = hint_end(_sig(), p_of("44"), ScriptedRng(randints=[2], choice_idxs=[4]))

    assert _hint_block(out, p)[p.omega + 2] == 1


# ── entry point ───────────────────────────────────────────────────────


def test_mutate_dispatches_mode_by_choice():
    p = SETS["44"]
    out = mldsa_sig_mutate(_sig(), ScriptedRng(choice_idxs=[0, 1], randints=[0]))

    assert _z_at(out, p, 0) == (1 << p.g1_bits) - p.beta


def test_mutate_loose_layout_uses_largest_fitting_set():
    """No canonical tail: the largest set that fits (armed by crypto sniff)."""
    p = SETS["87"]
    data = bytes(SIG_BYTES["87"] + 3)
    out = mldsa_sig_mutate(data, ScriptedRng(choice_idxs=[0, 1], randints=[0]))

    sig = out[3:]
    assert _z_at(sig, p, 0) == (1 << p.g1_bits) - p.beta


def test_adversarial_mutate_declines_short_input():
    assert mldsa_sig_mutate(bytes(SIG_BYTES["44"] - 1), ScriptedRng()) is None


def test_mutate_real_rng_keeps_length():
    sig = _sig("65")
    rng = RandPool(seed=3)
    outs = [mldsa_sig_mutate(sig, rng) for _ in range(32)]
    assert all(o is None or len(o) == len(sig) for o in outs)


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_in_format_band_with_sniffer():
    assert REGISTRY.category_of("mldsa_sig_mutate") == "format"
    assert format_gate_matches("mldsa_sig_mutate", _sig()) is True
    assert format_gate_matches("mldsa_sig_mutate", bytes(SIG_BYTES["44"])) is False


def test_arm_crypto_makes_format_live():
    from fuzzer_tool.core.crypto_consts import CryptoAlgo

    armed, plain = SimpleNamespace(), SimpleNamespace()
    arm_crypto(armed, {CryptoAlgo.MLDSA})
    arm_crypto(plain, {CryptoAlgo.SHA256})

    assert "mldsa_sig_mutate" in armed._live_formats
    assert "mldsa_sig_mutate" not in getattr(plain, "_live_formats", set())


def p_of(name):
    """The module's parameter set for *name*."""
    from fuzzer_tool.core.mutations.mldsa_sig import PARAM_SETS

    return next(p for p in PARAM_SETS if p.name == f"ML-DSA-{name}")
