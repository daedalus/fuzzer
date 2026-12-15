"""dct_coeff: DCT-domain region edits, checked against a hand-rolled DCT-II."""

import math

import numpy as np
import pytest

from fuzzer_tool.core.mutations import dct_coeff as dc
from fuzzer_tool.core.mutations.dct_coeff import dct_coeff
from fuzzer_tool.core.rand_pool import RandPool

MODE = {name: i for i, name in enumerate(dc._MODES)}


class Script:
    """``randrange`` fake: each call must match the next scripted draw's range."""

    def __init__(self, *vals):
        self.vals = list(vals)

    def randrange(self, n):
        v = self.vals.pop(0)
        assert 0 <= v < n, f"scripted draw {v} outside range({n})"
        return v

    def done(self):
        assert not self.vals, f"unused scripted draws: {self.vals}"


def _alpha(k):
    return math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)


def _clamp(v):
    return max(0, min(255, round(v)))


def _dct1(block):
    """Orthonormal 8-point DCT-II straight from the definition."""
    return [
        _alpha(k)
        * sum((x - 128) * math.cos((2 * n + 1) * k * math.pi / 16) for n, x in enumerate(block))
        for k in range(8)
    ]


def _flat(level, n=8):
    return bytes([level]) * n


# -- the transform itself ----------------------------------------------------------


def test_forward_1d_matches_definition():
    rp = RandPool(7)
    for _ in range(5):
        block = rp.randbytes(8)
        got = dc._fdct(
            np.frombuffer(block, dtype=np.uint8).astype(float).reshape(1, 8) - 128, False
        )
        assert got[0] == pytest.approx(_dct1(block), abs=1e-9)


def test_forward_2d_matches_definition():
    block = RandPool(11).randbytes(64)
    px = [[block[r * 8 + c] - 128 for c in range(8)] for r in range(8)]
    want = [
        _alpha(u)
        * _alpha(v)
        * sum(
            px[x][y]
            * math.cos((2 * x + 1) * u * math.pi / 16)
            * math.cos((2 * y + 1) * v * math.pi / 16)
            for x in range(8)
            for y in range(8)
        )
        for u in range(8)
        for v in range(8)
    ]
    arr = np.frombuffer(block, dtype=np.uint8).astype(float).reshape(1, 8, 8) - 128
    assert dc._fdct(arr, True).reshape(64) == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("two_d", [False, True])
def test_round_trip_is_lossless_at_byte_precision(two_d):
    size = 64 if two_d else 8
    raw = RandPool(3).randbytes(size * 16)
    shape = (16, 8, 8) if two_d else (16, 8)
    x = np.frombuffer(raw, dtype=np.uint8).astype(float).reshape(shape) - 128
    assert dc._to_bytes(dc._idct(dc._fdct(x, two_d), two_d)) == raw


# -- scripted edits, expected values from the formulas ------------------------------
# 8-byte input: no shape draw. Draws: nb, off, mode, then the mode's own.


def test_spike_dc_on_flat_block_lifts_every_sample():
    rng = Script(0, 0, MODE["spike"], 0, 1, 0)  # i=0, A=255, +
    out = dct_coeff(_flat(128), rng)
    rng.done()
    assert out == _flat(_clamp(128 + 255 * _alpha(0)))


def test_spike_ac_on_flat_block_is_a_cosine():
    rng = Script(0, 0, MODE["spike"], 3, 1, 1)  # i=3, A=255, -
    out = dct_coeff(_flat(128), rng)
    rng.done()
    want = bytes(
        _clamp(128 - 255 * _alpha(3) * math.cos((2 * n + 1) * 3 * math.pi / 16)) for n in range(8)
    )
    assert out == want


def test_spike_beyond_range_saturates():
    rng = Script(0, 0, MODE["spike"], 0, 2, 0)  # DC = +1023 -> 128 + 361 > 255
    assert dct_coeff(_flat(128), rng) == _flat(255)


def test_negate_dc_moves_every_sample_by_twice_the_mean_offset():
    block = bytes([90, 95, 100, 105, 110, 100, 100, 100])  # mean 100
    rng = Script(0, 0, MODE["negate"], 0)
    out = dct_coeff(block, rng)
    rng.done()
    assert out == bytes(x + 56 for x in block)  # x - 2 * (100 - 128)


def test_zero_ac_flattens_to_the_block_mean():
    block = bytes([10, 20, 30, 40, 50, 60, 70, 81])  # sum 361, mean 45.125
    rng = Script(0, 0, MODE["zero_ac"])
    out = dct_coeff(block, rng)
    rng.done()
    assert out == _flat(45)


def test_scale_dc_doubles_the_offset_from_mid_gray():
    rng = Script(0, 0, MODE["scale"], 0, 0)  # i=0, factor 2
    assert dct_coeff(_flat(138), rng) == _flat(148)


def test_swap_moves_dc_energy_into_the_first_cosine():
    rng = Script(0, 0, MODE["swap"], 0, 0)  # i=0; j draw 0 -> j=1
    out = dct_coeff(_flat(138), rng)
    rng.done()
    dc_coef = 10 * math.sqrt(8)  # X0 of a flat +10 block: 8 samples * a0
    want = bytes(
        _clamp(128 + dc_coef * _alpha(1) * math.cos((2 * n + 1) * math.pi / 16)) for n in range(8)
    )
    assert out == want


def test_swap_of_two_zero_coefficients_declines():
    data = _flat(128)
    rng = Script(0, 0, MODE["swap"], 2, 2)  # i=2; j draw 2 -> j=3, both zero
    assert dct_coeff(data, rng) is data


def test_swap_j_never_equals_i():
    n = 8
    for i in range(n):
        for draw in range(n - 1):
            j = draw + (draw >= i)
            assert j != i and 0 <= j < n


def test_2d_zero_ac_flattens_the_block_to_its_mean():
    block = bytes((r * 8 + c) * 3 % 251 for r in range(8) for c in range(8))
    rng = Script(1, 0, 0, MODE["zero_ac"])  # shape=2-D, nb=1, off=0
    out = dct_coeff(block, rng)
    rng.done()
    assert out == _flat(_clamp(sum(block) / 64), 64)


def test_2d_spike_dc_is_eight_times_the_amplitude_per_pixel():
    rng = Script(1, 0, 0, MODE["spike"], 0, 0, 0)  # i=0, A=64, +
    out = dct_coeff(_flat(128, 64), rng)
    assert out == _flat(128 + 8, 64)  # 2-D DC gain is 1/8


def test_short_input_is_returned_untouched():
    data = b"1234567"
    assert dct_coeff(data, Script()) is data


def test_no_shape_draw_below_one_2d_block_and_edit_stays_in_the_window():
    data = bytes((i * 37 + 11) & 255 for i in range(63))
    rng = Script(0, 5, MODE["zero_ac"])  # 63 bytes: nb in range(7), off in range(56)
    out = dct_coeff(data, rng)
    rng.done()
    assert out[:5] == data[:5] and out[13:] == data[13:]
    assert out[5:13] == _flat(_clamp(sum(data[5:13]) / 8))


# -- properties on a real pool ---------------------------------------------------------


@pytest.mark.parametrize("n", [8, 9, 63, 64, 65, 1000, 5000])
def test_length_preserved_and_change_is_one_bounded_window(n):
    rp = RandPool(n)
    data = rp.randbytes(n)
    for _ in range(20):
        out = dct_coeff(data, rp)
        assert len(out) == n
        diff = [i for i in range(n) if out[i] != data[i]]
        if diff:
            assert diff[-1] - diff[0] + 1 <= dc.MAX_REGION
