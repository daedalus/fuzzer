"""Exponential compares (core/exp_mod.py): ``c * g^x mod n == t``.

Each fake target is an integer model of the operand cmplog logs, truncated to
the operand width; expected values come from ``pow`` or brute force, never
from the solver.
"""

import pytest

from fuzzer_tool.core import exp_mod
from fuzzer_tool.core.exp_mod import ExpMod, Outcome, fit, solve

P20 = 1000003  # prime, 5 generates
P16 = 65537  # Fermat prime, 3 generates
SAFE = 18446744073709550147  # safe prime: ord(4) = (SAFE - 1) / 2 is prime
M61 = (1 << 61) - 1  # Mersenne prime, smooth p - 1


def _observer(fn, bits):
    mask = (1 << bits) - 1
    calls = []

    def observe(x):
        calls.append(x)
        return fn(x) & mask

    return observe, calls


def _fit(fn, width, bits, x0=1234):
    observe, calls = _observer(fn, bits)
    return fit(observe, x0, width, bits), calls


# ── fit ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("fn", "width", "bits", "g", "n"),
    [
        (lambda x: pow(5, x, P20), 32, 32, 5, P20),
        (lambda x: pow(3, x, 1 << 32), 32, 32, 3, 1 << 32),
        (lambda x: pow(3, x, 1 << 64), 32, 64, 3, 1 << 64),
        (lambda x: pow(3, x, M61), 32, 64, 3, M61),
    ],
    ids=["prime", "u32_wrap", "u64_wrap", "mersenne61"],
)
def test_fit_recovers_base_and_modulus(fn, width, bits, g, n):
    model, _ = _fit(fn, width, bits)

    assert model is not None
    assert (model.g, model.n) == (g, n)


def test_fit_recovers_scalar_and_shift():
    """``7 * 3^(x+2) mod p``: c absorbs both the scalar and the shift."""
    fn = lambda x: 7 * pow(3, x + 2, P16) % P16  # noqa: E731
    model, _ = _fit(fn, 16, 32)

    assert model is not None
    for x in (0, 1, 999, 65535):
        assert model(x) == fn(x)


def test_regression_gcd_cofactor_is_divided_out():
    """gcd of the D_i is 4 * 65537 on this window; n must still be 65537."""
    fn = lambda x: 7 * pow(3, x + 2, P16) % P16  # noqa: E731
    vs = [fn(1234 + i) for i in range(exp_mod.SAMPLES)]
    d = 0
    for a, b, c in zip(vs, vs[1:], vs[2:], strict=False):
        d = __import__("math").gcd(d, b * b - a * c)
    assert d != P16  # the trap is live

    model, _ = _fit(fn, 16, 32)
    assert model is not None and model.n == P16


def test_fit_on_one_byte_field():
    fn = lambda x: pow(6, x, 251)  # noqa: E731
    model, _ = _fit(fn, 8, 8, x0=3)

    assert model is not None and model.n == 251


def test_fit_exec_cost_is_bounded():
    _, calls = _fit(lambda x: pow(5, x, P20), 32, 32)
    assert len(calls) <= exp_mod.SAMPLES + exp_mod.CONFIRMS


# ── falsification: maps that are not exponential fail closed ────────


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x * x,
        lambda x: (13 * x + 7) % 1009,
        lambda x: x ^ 0x5A5A,
        lambda x: x * 0x9E3779B1 ^ (x >> 7),
        lambda x: 0x1234,
        lambda x: pow(x, 3, P20),
    ],
    ids=["square", "affine", "xor", "hash", "constant", "power_not_exp"],
)
def test_non_exponential_maps_fail_closed(fn):
    model, calls = _fit(fn, 32, 32)

    assert model is None
    assert len(calls) <= exp_mod.SAMPLES + exp_mod.CONFIRMS


# ── adversarial fits ─────────────────────────────────────────────────


def test_even_base_mod_word_fails_closed():
    """``2^x mod 2^32`` hits 0: no unit sample, no ratio."""
    model, _ = _fit(lambda x: pow(2, x, 1 << 32), 16, 32)
    assert model is None


def test_unreached_compare_fails_closed():
    observe = lambda x: None  # noqa: E731
    assert fit(observe, 0, 32, 32) is None


def test_field_narrower_than_samples_fails_closed():
    model, calls = _fit(lambda x: pow(5, x, 7), 2, 8, x0=0)
    assert model is None
    assert calls == []


def test_ratio_holding_on_samples_only_fails_confirm():
    """Exponential on the sample window, garbage elsewhere: confirms reject."""

    def fn(x):
        return pow(5, x, P20) if 1234 <= x < 1234 + exp_mod.SAMPLES else x

    model, _ = _fit(fn, 32, 32)
    assert model is None


# ── solve ────────────────────────────────────────────────────────────


def _brute(fn, target, width):
    return {x for x in range(1 << width) if fn(x) == target}


def test_brute_control_agrees_with_itself():
    """Hard Rule 46: the oracle must match a second run of itself."""
    fn = lambda x: 7 * pow(3, x + 2, P16) % P16  # noqa: E731
    assert _brute(fn, fn(4321), 16) == _brute(fn, fn(4321), 16)


def test_solve_matches_brute_force_on_16_bit_field():
    fn = lambda x: 7 * pow(3, x + 2, P16) % P16  # noqa: E731
    model, _ = _fit(fn, 16, 32)
    target = fn(4321)

    outcome, sols = solve(model, target, 16, near=1234)

    assert outcome is Outcome.SOLVED
    assert sols
    assert set(sols) <= _brute(fn, target, 16)


@pytest.mark.parametrize(
    ("fn", "bits", "n"),
    [
        (lambda x: pow(5, x, P20), 32, P20),
        (lambda x: pow(3, x, 1 << 32), 32, 1 << 32),
        (lambda x: pow(3, x, 1 << 64), 64, 1 << 64),
        (lambda x: pow(3, x, M61), 64, M61),
    ],
    ids=["prime", "u32_wrap", "u64_wrap", "mersenne61"],
)
def test_solve_every_solution_hits_target(fn, bits, n):
    model, _ = _fit(fn, 32, bits)
    target = fn(777000)

    outcome, sols = solve(model, target, 32, near=1234)

    assert outcome is Outcome.SOLVED
    assert 1 <= len(sols) <= exp_mod.MAX_SOLUTIONS
    assert all(fn(x) == target for x in sols)
    assert all(0 <= x < 1 << 32 for x in sols)


def test_solutions_are_nearest_first():
    fn = lambda x: pow(5, x, 101)  # noqa: E731  ord(5) = 25
    model = ExpMod(0, 1, 5, 101)
    target = fn(3)

    _, sols = solve(model, target, 16, near=1000)

    assert sols == sorted(sols, key=lambda x: (abs(x - 1000), x))
    assert all(x % 25 == 3 for x in sols)


def test_target_outside_subgroup_has_no_solution():
    """4 is a square mod p; a non-square target is never reached."""
    model = ExpMod(0, 1, 4, P20)
    nonsquare = next(t for t in range(2, 100) if pow(t, (P20 - 1) // 2, P20) == P20 - 1)

    outcome, sols = solve(model, nonsquare, 32)

    assert outcome is Outcome.NONE
    assert sols == []


def test_target_out_of_range_has_no_solution():
    outcome, sols = solve(ExpMod(0, 1, 5, P20), P20 + 1, 32)
    assert (outcome, sols) == (Outcome.NONE, [])


def test_large_prime_order_is_hard_not_attempted():
    """Adversarial: ord(4) mod a safe prime is a 63-bit prime; BSGS would need 2^32 entries."""
    model = ExpMod(0, 1, 4, SAFE)
    outcome, sols = solve(model, pow(4, 777000, SAFE), 32)

    assert (outcome, sols) == (Outcome.HARD, [])


def test_non_unit_scalar_is_reported():
    model = ExpMod(0, 2, 3, 1 << 32)
    outcome, sols = solve(model, 6, 32)
    assert (outcome, sols) == (Outcome.NONUNIT, [])


def test_solution_below_reference_point():
    """x < x_ref needs g^-1: still solved for a unit g."""
    fn = lambda x: pow(5, x, P20)  # noqa: E731
    model, _ = _fit(fn, 32, 32, x0=5000)

    outcome, sols = solve(model, fn(10), 32, near=10)

    assert outcome is Outcome.SOLVED
    assert 10 in sols


def test_regression_noninvertible_base_not_returned():
    """gcd(g, n) != 1 must make fit return None, not crash on negative exponents.

    Regression: ``pow(g, x - x_ref, n)`` with ``x < x_ref`` and ``gcd(g, n) != 1``
    raised ``ValueError: base is not invertible for the given modulus`` during the
    confirmation step. Fit now fails closed instead.
    """
    fn = lambda x: 5 * pow(3, x, 12) % 12  # noqa: E731  gcd(3, 12) = 3
    model, _ = _fit(fn, 4, 4, x0=0)
    assert model is None
