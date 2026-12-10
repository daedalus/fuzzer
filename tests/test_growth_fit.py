"""core/growth_fit.py: shapes, log-log fit, fixed-cost subtraction, soundness.

Oracle: synthetic costs ``fixed + a * n**p`` with a known exponent p. The
control fits exact power-law data, where the answer must be p to rounding
(Hard Rule 46). A decoy that fits raw costs (no fixed-cost subtraction) must
fail the checks the real code passes, or the tests could not tell them apart.
"""

import math

import pytest

from fuzzer_tool.core import growth_fit as gf
from fuzzer_tool.core.growth_fit import (
    OK,
    UNKNOWN,
    complexity_name,
    fit_loglog,
    grower,
    longest_run,
    measure_growth,
)

STARTUP = 1e6  # process start-up: dwarfs the variable cost of a short seed


def power_cost(p: float, a: float = 1.0, fixed: float = STARTUP):
    return lambda data: fixed + a * len(data) ** p


# --- shapes ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "span"),
    [
        (b"", (0, 0)),
        (b"a", (0, 1)),
        (b"aab", (0, 2)),
        (b"abbbcc", (1, 4)),
        (b"aabb", (0, 2)),  # tie: first run
        (b"xyzzz", (2, 5)),  # run at the end
    ],
)
def test_longest_run(data, span):
    assert longest_run(data) == span


@pytest.mark.parametrize("shape", gf.SHAPES)
def test_grower_size_matches_build(shape):
    g = grower(b"HDR" + b"\x00" * 5 + b"body", shape, region=(3, 8))
    assert g is not None
    for k in range(6):
        assert len(g.build(k)) == g.size(k)
    assert g.build(1) == g.seed


def test_grower_shapes_repeat_the_right_span():
    seed = b"ab" + b"\x00" * 3 + b"cd"
    assert grower(seed, "whole").build(2) == seed * 2
    assert grower(seed, "run").build(2) == b"ab" + b"\x00" * 6 + b"cd"
    assert grower(seed, "region", (0, 2)).build(3) == b"ababab" + seed[2:]
    assert grower(seed, "whole").build(0) == b""


def test_grower_nothing_to_grow():
    assert grower(b"", "whole") is None
    assert grower(b"abc", "region") is None  # no region given
    assert grower(b"abc", "region", (5, 9)) is None  # clamped to empty
    with pytest.raises(ValueError):
        grower(b"abc", "middle")


# --- fit ---------------------------------------------------------------------


@pytest.mark.parametrize("p", [0.5, 1.0, 2.0, 3.0])
def test_control_fit_recovers_exact_power(p):
    sizes = [2**i for i in range(3, 9)]
    assert fit_loglog(sizes, [7.0 * n**p for n in sizes]) == pytest.approx(p, abs=1e-9)


def test_fit_underdetermined():
    assert fit_loglog([8], [1.0]) is None
    assert fit_loglog([8, 8], [1.0, 2.0]) is None
    assert fit_loglog([8, 16], [0.0, -1.0]) is None


@pytest.mark.parametrize(
    ("slope", "name"),
    [(0.1, "constant"), (1.1, "linear"), (1.9, "quadratic"), (3.2, "cubic"), (4.6, "n^5")],
)
def test_complexity_name(slope, name):
    assert complexity_name(slope) == name


# --- measure_growth ----------------------------------------------------------


def _decoy_raw_slope(cost_of, g, points=4):
    """Decoy: same ladder, fits raw cost (fixed cost left in)."""
    sizes = [g.size(2**i) for i in range(points)]
    return fit_loglog(sizes, [cost_of(g.build(2**i)) for i in range(points)])


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_recovers_exponent_despite_startup_cost(p):
    cost = power_cost(p)
    fit = measure_growth(cost, grower(b"x" * 16, "whole"), budget_s=1e9)
    assert fit.status == OK, fit.reason
    assert fit.slope == pytest.approx(p, abs=0.1)
    assert complexity_name(fit.slope) == complexity_name(p)
    # Every used point has a variable part at least half its total cost.
    assert all(c >= gf.USABLE_FRACTION * (c + fit.fixed) for c in fit.costs)


@pytest.mark.parametrize("p", [1.0, 2.0])
def test_decoy_without_fixed_cost_is_caught(p):
    """The raw fit reads start-up-dominated costs as near-constant."""
    cost = power_cost(p)
    g = grower(b"x" * 16, "whole")
    assert abs(_decoy_raw_slope(cost, g) - p) > 0.5
    assert abs(measure_growth(cost, g, budget_s=1e9).slope - p) < 0.1


def test_n_log_n_reads_linear():
    fit = measure_growth(
        lambda d: STARTUP + len(d) * math.log2(len(d) + 2), grower(b"y" * 64, "whole"), budget_s=1e9
    )
    assert fit.status == OK
    assert 1.0 < fit.slope < 1.3
    assert complexity_name(fit.slope) == "linear"


def test_region_growth_ignores_the_rest_of_the_seed():
    """Quadratic only in the region's copies: the slope is the region's."""
    seed = b"A" * 1000 + b"<r>" + b"B" * 1000

    def cost(d):
        reps = d.count(b"<r>")
        return STARTUP + 5 * len(d) + 50.0 * reps**2

    fit = measure_growth(cost, grower(seed, "region", (1000, 1003)), budget_s=1e9, points=5)
    assert fit.status == OK, fit.reason
    assert fit.slope > 1.5


def test_timeout_makes_it_unknown_not_large():
    def cost(d):
        return None if len(d) > 512 else STARTUP + len(d) ** 3

    fit = measure_growth(cost, grower(b"z" * 64, "whole"), budget_s=1e9)
    assert fit.status == UNKNOWN
    assert fit.slope is None
    assert "timed out or failed at" in fit.reason
    assert fit.summary().startswith("unknown when")


def test_failing_baseline_is_unknown():
    fit = measure_growth(lambda d: None if not d else 1.0, grower(b"q", "whole"))
    assert fit.status == UNKNOWN
    assert "span removed" in fit.reason


def test_constant_cost_is_unknown_not_constant():
    """Cost never leaves the fixed cost: no usable point, no answer."""
    fit = measure_growth(lambda d: STARTUP, grower(b"c" * 8, "whole"), max_bytes=1 << 14)
    assert fit.status == UNKNOWN
    assert fit.sizes == ()


def test_max_bytes_stops_the_ladder():
    seen = []

    def cost(d):
        seen.append(len(d))
        return STARTUP + len(d) ** 2

    measure_growth(cost, grower(b"m" * 100, "whole"), points=50, max_bytes=10_000, budget_s=1e9)
    assert max(seen) <= 10_000


class _FakeClock:
    """Time advances by each exec's cost (in seconds)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_budget_stops_before_overrunning():
    clock = _FakeClock()

    def cost(d):
        c = 1e-3 + 1e-6 * len(d) ** 2
        clock.t += c
        return c

    budget = 2.0
    fit = measure_growth(
        cost, grower(b"b" * 32, "whole"), points=50, repeat=1, budget_s=budget, clock=clock
    )
    assert clock.t <= budget
    assert fit.status == OK  # enough sizes fit inside the budget
    assert fit.slope == pytest.approx(2.0, abs=0.15)


def test_min_of_repeat_filters_noise():
    calls = {"n": 0}

    def noisy(d):
        calls["n"] += 1
        spike = 1e9 if calls["n"] % 3 == 0 else 0.0  # one bad run in three
        return STARTUP + len(d) ** 2 + spike

    fit = measure_growth(noisy, grower(b"n" * 32, "whole"), repeat=3, budget_s=1e9)
    assert fit.slope == pytest.approx(2.0, abs=0.1)
    assert fit.execs == calls["n"]


def test_local_slopes_converge_to_fit():
    fit = measure_growth(power_cost(2.0), grower(b"l" * 32, "whole"), budget_s=1e9, points=5)
    assert len(fit.local_slopes) == len(fit.sizes) - 1
    assert fit.local_slopes[-1] == pytest.approx(2.0, abs=0.1)


def test_bad_parameters():
    g = grower(b"p", "whole")
    with pytest.raises(ValueError):
        measure_growth(lambda d: 1.0, g, points=1)
    with pytest.raises(ValueError):
        measure_growth(lambda d: 1.0, g, repeat=0)


def _spiky_linear(d):
    """Linear cost, but runs at 32 and 64 bytes land under a load spike.

    The CI failure (wall clock under parallel tests): both spikes clear the
    usable bar, 128 bytes does not, and the real growth starts later.
    """
    n = len(d)
    spike = 5 * STARTUP if n in (32, 64) else 0.0
    return STARTUP + spike + 100.0 * n


def _decoy_first_usable(cost_of, g, points=4):
    """Decoy: the pre-fix ladder -- first `points` usable sizes, gaps allowed."""
    fixed = cost_of(g.build(0))
    sizes, costs, k = [], [], 1
    while len(sizes) < points:
        raw = cost_of(g.build(k))
        if raw - fixed >= gf.USABLE_FRACTION * raw:
            sizes.append(g.size(k))
            costs.append(raw - fixed)
        k *= 2
    return fit_loglog(sizes, costs)


def test_regression_noise_spike_points_are_discarded():
    g = grower(b"s" * 32, "whole")
    assert abs(_decoy_first_usable(_spiky_linear, g) - 1.0) > 0.5  # the bug
    fit = measure_growth(_spiky_linear, g, repeat=1, budget_s=1e9)
    assert fit.status == OK
    assert 32 not in fit.sizes and 64 not in fit.sizes
    assert fit.slope == pytest.approx(1.0, abs=0.1)
