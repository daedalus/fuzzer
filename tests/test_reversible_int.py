"""Tests for core/mutations/reversible_int.py (table of reversible integer steps).

Randomness is scripted: every draw goes through ``rng.randrange(n)``.
"""

import random

import pytest

from fuzzer_tool.core.mutations import reversible_int as ri
from fuzzer_tool.core.mutations.reversible_int import (
    STEPS,
    clmul_inv,
    reversible_chain,
    run_chain,
    xorsq_inv,
)
from fuzzer_tool.core.operator_registry import _AVAILABLE, REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

BY_NAME = {s.name: s for s in STEPS}
_SEED = 20260101


class S:
    def __init__(self, *values):
        self._v = list(values)

    def randrange(self, n):
        v = self._v.pop(0)
        assert 0 <= v < n, f"scripted draw {v} outside [0, {n})"
        return v

    def left(self):
        return len(self._v)


def _params(step, w):
    """Valid parameters of *step* at width *w*: a few constants, every shift."""
    if step.kind == ri.NONE:
        return [0]
    if step.kind == ri.SHIFT:
        return list(range(1, w))
    mask = (1 << w) - 1
    if step.kind == ri.ODD:
        return [1, 3, 0x5B & mask | 1, mask]
    return [0, 1, 0x5B & mask, mask]


# --- every step: bijection and exact inverse ------------------------------------
@pytest.mark.parametrize("step", STEPS, ids=lambda s: s.name)
@pytest.mark.parametrize("w", [8, 16])
def test_step_is_bijective_with_exact_inverse(step, w):
    full = range(1 << w)
    for k in _params(step, w):
        image = [step.fwd(x, k, w) for x in full]
        assert sorted(image) == list(full), (step.name, k)
        assert all(step.inv(y, k, w) == x for x, y in zip(full, image, strict=True)), (step.name, k)


@pytest.mark.parametrize("step", STEPS, ids=lambda s: s.name)
@pytest.mark.parametrize("w", [24, 32, 64])
def test_step_round_trip_wide(step, w):
    rng = random.Random(_SEED)
    mask = (1 << w) - 1
    edge = [0, 1, mask, mask >> 1, 1 << (w - 1)]
    for k in _params(step, w):
        for x in edge + [rng.getrandbits(w) for _ in range(40)]:
            y = step.fwd(x, k, w)
            assert 0 <= y <= mask
            assert step.inv(y, k, w) == x, (step.name, k, x)


# --- known values from the table ---------------------------------------------------
def test_xorshift_right_is_gray_code_and_inverse_is_prefix_xor():
    assert BY_NAME["xs_r"].fwd(0b101, 1, 8) == 0b111
    assert BY_NAME["xs_r"].inv(0b111, 1, 8) == 0b101


@pytest.mark.parametrize("k, doubling", [(3, (3, 6, 12, 24)), (5, (5, 10, 20)), (9, (9, 18))])
def test_right_xorshift_inverse_matches_doubling_chain(k, doubling):
    # The PDF's irxorshift_k: shifts k, 2k, 4k ... until >= width.
    rng = random.Random(_SEED)
    for _ in range(200):
        y = rng.getrandbits(32)
        x = y
        for s in doubling:
            x ^= x >> s
        assert BY_NAME["xs_r"].inv(y, k, 32) == x


def test_left_xorshift_known_value():
    assert BY_NAME["xs_l"].fwd(0b0011, 1, 8) == 0b0101
    assert BY_NAME["xs_l"].inv(0b0101, 1, 8) == 0b0011


def test_add_shl_is_multiplication_by_one_plus_two_pow_k():
    assert BY_NAME["add_shl"].fwd(5, 3, 32) == 5 * 9
    assert BY_NAME["sub_shl"].fwd(5, 3, 32) == (5 * (1 - 8)) & 0xFFFFFFFF


def test_clmul_inv_known_and_identity():
    assert ri.clmul(0b11, 0b11, 8) == 0b101  # (x+1)^2 = x^2+1 over GF(2)
    for w in (8, 16, 32, 64):
        for k in (1, 3, 0x5B | 1, (1 << w) - 1):
            assert ri.clmul(k, clmul_inv(k, w), w) == 1


def test_xorsquare_variants_match_the_comment_formulas():
    m = 0xFF
    for x in (0, 1, 2, 77, 255):
        assert BY_NAME["xsq_a"].fwd(x, 5, 8) == x ^ (((x + 5) * (x + 5)) & m & ~1)
        assert BY_NAME["xsq_b"].fwd(x, 5, 8) == (((x + 5) & m & ~1) ^ (x * x)) & m
        assert BY_NAME["xsq_1"].fwd(x, 0, 8) == (x ^ ((x * x) << 1)) & m


def test_xorsq_inv_solves_bit_by_bit_without_search():
    # 64-bit: a brute-force inverse is impossible, the triangular solve must hold.
    rng = random.Random(_SEED)
    for _ in range(50):
        a, x = rng.getrandbits(64), rng.getrandbits(64)
        y = BY_NAME["xsq_a"].fwd(x, a, 64)
        assert xorsq_inv(y, a, 64) == x


# --- falsification: what the table says must NOT work ---------------------------------
def test_plain_x_xor_x_squared_is_not_bijective():
    # fp64's note: x ^= x*x maps distinct inputs to the same output.
    image = {(x ^ (x * x)) & 0xFF for x in range(256)}
    assert len(image) < 256


def test_even_multiplier_and_even_clmul_are_not_bijective():
    assert len({(x * 2) & 0xFF for x in range(256)}) == 128
    assert len({ri.clmul(x, 2, 8) for x in range(256)}) == 128


def test_unreachable_parameters_are_refused():
    with pytest.raises(ValueError):
        clmul_inv(2, 8)
    with pytest.raises(ValueError):
        BY_NAME["mul"].inv(1, 4, 8)


# --- adversarial: parameters at the edges ------------------------------------------------
@pytest.mark.parametrize("w", [8, 32, 64])
def test_xorshift_at_or_past_width_is_identity_and_still_inverts(w):
    x = (1 << w) - 3
    for name in ("xs_r", "xs_l"):
        step = BY_NAME[name]
        for k in (w, w + 1, 3 * w):
            assert step.fwd(x, k, w) == x
            assert step.inv(x, k, w) == x


def test_drawn_parameters_never_hit_the_singular_values():
    # k = 0 makes x ^ (x << 0) = 0 and 1 + (1 << 0) even: both lose information.
    for step in STEPS:
        for w in (8, 64):
            lo = hi = None
            for draw in range(7):
                k = step.draw(S(draw), w) if step.kind != ri.NONE else 0
                lo = k if lo is None else min(lo, k)
                hi = k if hi is None else max(hi, k)
                if step.kind == ri.SHIFT:
                    assert 1 <= k < w
                if step.kind == ri.ODD:
                    assert k & 1
                if step.kind != ri.NONE:
                    assert 0 <= k < (1 << w)


# --- chains ---------------------------------------------------------------------------------
def test_chain_round_trip_and_order():
    chain = [(BY_NAME["add"], 7), (BY_NAME["xs_r"], 3), (BY_NAME["rotl"], 2)]
    for w in (8, 32):
        for x in (0, 1, 0x5A, (1 << w) - 1):
            y = run_chain(x, chain, w, direction=ri.FORWARD)
            assert run_chain(y, chain, w, direction=ri.INVERSE) == x
    # forward applies first-to-last: add then xs_r then rotl.
    x = 0x12
    t = (x + 7) & 0xFF
    t ^= t >> 3
    t = ((t << 2) | (t >> 6)) & 0xFF
    assert run_chain(x, chain, 8, direction=ri.FORWARD) == t


# --- the mutator --------------------------------------------------------------------------------
# draws: width idx, offset, order idx, direction, n_steps - 2, then per step: step idx, param.
def _script(direction, *steps):
    return S(0, 0, 0, direction, len(steps) - 2, *[d for st in steps for d in st])


def test_mutator_applies_scripted_chain_to_the_field():
    names = [s.name for s in STEPS]
    xor_i, neg_i = names.index("xor"), names.index("neg")
    rng = _script(0, (xor_i, 0x0F), (neg_i,))
    out = reversible_chain(b"\x10\xaa", rng)
    assert out == bytes([(-(0x10 ^ 0x0F)) & 0xFF, 0xAA])  # field = byte 0, rest untouched
    assert rng.left() == 0


def test_mutator_inverse_direction_undoes_forward():
    names = [s.name for s in STEPS]
    a, b = names.index("mul"), names.index("xs_r")
    spec = ((a, 20), (b, 2), (a, 3))  # mul draws (k-1)/2: odd constants
    fwd = reversible_chain(b"\x37", _script(0, *spec))
    assert fwd != b"\x37"
    assert reversible_chain(fwd, _script(1, *spec)) == b"\x37"


def test_mutator_is_a_permutation_of_the_field():
    names = [s.name for s in STEPS]
    spec = ((names.index("xsq_a"), 0x2D), (names.index("rotl"), 2), (names.index("add_shl"), 4))
    outs = {reversible_chain(bytes([x]), _script(0, *spec)) for x in range(256)}
    assert len(outs) == 256


def test_mutator_declines_empty_and_returns_input_when_unchanged():
    assert reversible_chain(b"", S()) == b""
    names = [s.name for s in STEPS]
    rng = _script(0, (names.index("xor"), 0), (names.index("xor"), 0))
    data = b"\x42"
    assert reversible_chain(data, rng) is data


def test_mutator_every_step_runs_at_every_width_and_order():
    rng = RandPool(seed=7)
    for n in (1, 2, 3, 4, 7, 8, 9, 33):
        data = bytes(range(n))
        for _ in range(60):
            out = reversible_chain(data, rng)
            assert len(out) == n


# --- engine wiring ---------------------------------------------------------------------------------
class _Fuzzer:
    def __init__(self, corpus, max_len=64):
        self.corpus = corpus
        self.seed_meta = {}
        self.max_len = max_len
        self._rng = RandPool(seed=11)


def test_registered_structural_without_gate():
    assert "reversible_chain" in REGISTRY.names()
    assert REGISTRY.category_of("reversible_chain") == "structural"
    assert "reversible_chain" not in _AVAILABLE


def test_engine_op_returns_bytearray_within_max_len_and_declines_on_empty():
    data = bytearray(bytes(range(48)))
    eng = OperatorEngine(_Fuzzer([data], max_len=48))
    outs = [eng._op_reversible_chain(data[:], 0, data) for _ in range(80)]
    assert any(o is not None for o in outs)
    assert all(o is None or (isinstance(o, bytearray) and len(o) <= 48) for o in outs)
    assert eng._op_reversible_chain(bytearray(), 0, data) is None


def test_permute_steps_are_involutions_with_known_values():
    bswap, bitrev = BY_NAME["bswap"], BY_NAME["bitrev"]
    assert bswap.fwd(0x11223344, 0, 32) == 0x44332211
    assert bswap.fwd(0xAB, 0, 8) == 0xAB
    assert bitrev.fwd(0x01, 0, 8) == 0x80
    assert bitrev.fwd(0x0001, 0, 16) == 0x8000
    for w in (8, 16, 32, 64):
        for x in (0, 1, (1 << w) - 1, 0x0123456789ABCDEF & ((1 << w) - 1)):
            for st in (bswap, bitrev):
                assert st.fwd(st.fwd(x, 0, w), 0, w) == x
