"""Short-Weierstrass curve arithmetic for secp256k1 and P-256.

Expected 2G values are the published test vectors (SEC 2 / NIST), not
derived from the module under test.
"""

import pytest

from fuzzer_tool.core.ec import P256, SECP256K1, lift_x, on_curve, point_add, point_mul

TWO_G = {
    "secp256k1": (
        0xC6047F9441ED7D6D3045406E95C07CD85C778E4B8CEF3CA7ABAC09B95C709EE5,
        0x1AE168FEA63DC339A3C58419466CEAEEF7F632653266D0E1236431A950CFE52A,
    ),
    "secp256r1": (
        0x7CF27B188D034F7E8A52380304B51AC3C08969E277F21B35A60B48FC47669978,
        0x07775510DB8ED040293D9AC69F7430DBBA7DADE63CE982299E04B79D227873D1,
    ),
}

CURVES = (SECP256K1, P256)


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_generator_on_curve(c):
    assert on_curve(c, c.gx, c.gy)


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_double_matches_published_vector(c):
    assert point_mul(c, 2, c.g) == TWO_G[c.name]
    assert point_add(c, c.g, c.g) == TWO_G[c.name]


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_order_annihilates_generator(c):
    assert point_mul(c, c.n, c.g) is None


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_falsification_n_plus_one_is_g(c):
    assert point_mul(c, c.n + 1, c.g) == c.g
    assert point_mul(c, c.n - 1, c.g) == (c.gx, c.p - c.gy)


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_inverse_points_sum_to_infinity(c):
    assert point_add(c, c.g, (c.gx, c.p - c.gy)) is None
    assert point_add(c, None, c.g) == c.g


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_lift_x_recovers_both_roots(c):
    assert lift_x(c, c.gx, c.gy & 1) == c.gy
    assert lift_x(c, c.gx, (c.gy & 1) ^ 1) == c.p - c.gy


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_lift_x_non_residue_is_none(c):
    # First x whose rhs is a non-residue (Euler's criterion, computed here).
    x = next(
        x
        for x in range(1, 100)
        if pow((x**3 + c.a * x + c.b) % c.p, (c.p - 1) // 2, c.p) == c.p - 1
    )
    assert lift_x(c, x, 0) is None


@pytest.mark.parametrize("c", CURVES, ids=lambda c: c.name)
def test_adversarial_coordinates_out_of_range(c):
    assert not on_curve(c, c.gx + c.p, c.gy)
    assert not on_curve(c, c.gx, c.gy + c.p)
    assert not on_curve(c, c.gx, c.gy ^ 1)
    assert lift_x(c, c.p, 0) is None
