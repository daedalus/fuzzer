"""Growth-slope classification of slow inputs (quadfix ``growth.py`` idea).

The fuzzer finds inputs that cost a lot (PerfFuzz-style ``new_max_edges``,
``--hw-perf`` instruction novelty) but never says *why*. This grows a seed
along one shape, measures the cost at doubling sizes and fits
``log(cost) ~ slope * log(size)``: a slope near 1 is linear work, near 2
quadratic. The output -- "cost ~ n^2.0 when bytes [a, b) are repeated" -- is
the actionable form of a slow input.

Shapes (``grower``)::

    whole   seed * k                              (k copies of everything)
    region  seed[:a] + seed[a:b] * k + seed[b:]   (a given span repeated)
    run     same, span = the longest run of one byte (the run grows)

Fixed cost: process start-up and the bytes outside the grown span cost the
same at every size, and at small sizes they swamp the variable part, which
pulls the slope toward 0. The cost at k = 0 (the span removed) is measured
first and subtracted, and a point is used only once its variable part is at
least ``USABLE_FRACTION`` of its total cost; the ladder keeps doubling until
``points`` consecutive usable sizes are in. A non-usable size after usable
ones discards them: for a cost that grows with size the bar, once cleared,
stays cleared, so the earlier points were noise.

Soundness (quadfix's rule): a size that timed out or failed makes the result
*unknown*, never large -- a cost that was never measured is not evidence. The
budget is enforced before a run, by predicting the next run's wall time, so
the ladder stops short instead of overrunning; too few usable points is
likewise unknown.

Pure: the caller supplies ``cost_of(data) -> float | None`` (None = timed
out or failed) and the clock. No numpy (four to twenty points).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

SHAPES = ("whole", "region", "run")

# A point is usable once (cost - fixed) >= this share of cost.
USABLE_FRACTION = 0.5
DEFAULT_POINTS = 4
# Doublings tried at most per shape: 2^20 copies of a 1-byte span is 1 MiB.
MAX_DOUBLINGS = 20
# Wall-time growth assumed for the next doubling until two points are in
# (a cubic step: conservative, so the budget check errs toward stopping).
_FIRST_STEP_GROWTH = 8.0

UNKNOWN, OK = "unknown", "ok"

_NAMES = {0: "constant", 1: "linear", 2: "quadratic", 3: "cubic"}


def longest_run(data: bytes) -> tuple[int, int]:
    """Span [start, end) of the longest run of one byte; first one on ties.

    Empty input gives (0, 0).
    """
    best_start = best_end = 0
    start = 0
    n = len(data)
    for i in range(1, n + 1):
        if i == n or data[i] != data[start]:
            if i - start > best_end - best_start:
                best_start, best_end = start, i
            start = i
    return best_start, best_end


@dataclass(frozen=True)
class Grower:
    """Builds the seed with span [start, end) repeated k times."""

    shape: str
    seed: bytes
    start: int
    end: int

    @property
    def span(self) -> int:
        return self.end - self.start

    def size(self, k: int) -> int:
        """Bytes of ``build(k)``."""
        return len(self.seed) - self.span + self.span * k

    def build(self, k: int) -> bytes:
        s = self.seed
        return s[: self.start] + s[self.start : self.end] * k + s[self.end :]

    def describe(self) -> str:
        if self.shape == "whole":
            return "the whole input is repeated"
        if self.shape == "run":
            return f"the run of 0x{self.seed[self.start]:02x} at [{self.start}, {self.end}) grows"
        return f"bytes [{self.start}, {self.end}) are repeated"


def grower(seed: bytes, shape: str, region: tuple[int, int] | None = None) -> Grower | None:
    """The *shape* grower for *seed*; None when the shape has nothing to grow.

    ``region`` is required for (and only read by) the ``region`` shape;
    it is clamped to the seed.
    """
    if shape == "whole":
        start, end = 0, len(seed)
    elif shape == "run":
        start, end = longest_run(seed)
    elif shape == "region":
        if region is None:
            return None
        start, end = max(0, region[0]), min(len(seed), region[1])
    else:
        raise ValueError(f"unknown shape {shape!r} (one of {', '.join(SHAPES)})")
    if end <= start:
        return None
    return Grower(shape, seed, start, end)


def fit_loglog(sizes: list[int], costs: list[float]) -> float | None:
    """Least-squares slope of log(cost) on log(size); None if underdetermined.

    Needs at least two points with positive size and cost and two distinct
    sizes.
    """
    pts = [(math.log(n), math.log(c)) for n, c in zip(sizes, costs, strict=True) if n > 0 and c > 0]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx == 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in pts) / sxx


def complexity_name(slope: float) -> str:
    """Nearest integer exponent's name: 2.1 -> 'quadratic'."""
    k = max(0, round(slope))
    return _NAMES.get(k, f"n^{k}")


@dataclass(frozen=True)
class GrowthFit:
    """One shape's measurement: sizes and fixed-cost-subtracted costs."""

    shape: str
    where: str
    status: str  # OK or UNKNOWN
    reason: str
    slope: float | None
    sizes: tuple[int, ...]
    costs: tuple[float, ...]  # cost - fixed, usable points only
    fixed: float
    execs: int

    @property
    def local_slopes(self) -> tuple[float, ...]:
        """log2 cost ratio per doubling; converging values back the fit."""
        n, c = self.sizes, self.costs
        return tuple(
            math.log(c[i + 1] / c[i]) / math.log(n[i + 1] / n[i]) for i in range(len(n) - 1)
        )

    def summary(self) -> str:
        if self.status != OK or self.slope is None:
            return f"unknown when {self.where}: {self.reason}"
        return (
            f"cost ~ n^{self.slope:.1f} ({complexity_name(self.slope)}) when {self.where}"
            f" [{self.sizes[0]}..{self.sizes[-1]} B]"
        )


def _min_cost(cost_of: Callable[[bytes], float | None], data: bytes, repeat: int) -> float | None:
    """Min of *repeat* runs; None as soon as one run times out or fails."""
    best: float | None = None
    for _ in range(repeat):
        c = cost_of(data)
        if c is None:
            return None
        best = c if best is None else min(best, c)
    return best


def measure_growth(
    cost_of: Callable[[bytes], float | None],
    g: Grower,
    *,
    points: int = DEFAULT_POINTS,
    repeat: int = 3,
    budget_s: float = 60.0,
    max_bytes: int = 16 << 20,
    clock: Callable[[], float] = time.monotonic,
) -> GrowthFit:
    """Fit the cost growth of *g* on a doubling ladder k = 1, 2, 4, ...

    Each size costs ``repeat`` execs (min taken). Stops at ``points`` usable
    sizes, at ``max_bytes``, at ``MAX_DOUBLINGS``, or before a run whose
    predicted wall time would cross ``budget_s``.
    """
    if points < 2 or repeat < 1:
        raise ValueError("points must be >= 2 and repeat >= 1")
    t0 = clock()
    execs = 0
    sizes: list[int] = []
    costs: list[float] = []

    def result(status: str, reason: str) -> GrowthFit:
        slope = fit_loglog(sizes, costs) if status == OK else None
        return GrowthFit(
            g.shape, g.describe(), status, reason, slope, tuple(sizes), tuple(costs), fixed, execs
        )

    fixed = 0.0
    base = _min_cost(cost_of, g.build(0), repeat)
    execs += repeat
    if base is None:
        return result(UNKNOWN, "the input with the span removed timed out or failed")
    fixed = base

    last_wall = clock() - t0
    growth = _FIRST_STEP_GROWTH
    prev_raw: float | None = None
    k = 1
    for _ in range(MAX_DOUBLINGS + 1):
        n = g.size(k)
        if n > max_bytes:
            break
        if clock() - t0 + last_wall * growth > budget_s:
            break
        started = clock()
        raw = _min_cost(cost_of, g.build(k), repeat)
        execs += repeat
        last_wall = clock() - started
        if raw is None:
            # Never fit around a run that did not finish (quadfix rule).
            return result(UNKNOWN, f"timed out or failed at {n} bytes")
        if prev_raw is not None and prev_raw > 0 and raw > 0:
            growth = max(2.0, raw / prev_raw)
        prev_raw = raw
        var = raw - fixed
        if var > 0 and var >= USABLE_FRACTION * raw:
            sizes.append(n)
            costs.append(var)
            if len(sizes) >= points:
                return result(OK, "")
        elif sizes:
            # A growing cost that cleared the bar keeps clearing it at every
            # larger size; one that drops back was a noise spike (load on a
            # wall-clock metric). Drop the run of points it produced.
            sizes.clear()
            costs.clear()
        k *= 2

    if len(sizes) >= min(3, points):
        return result(OK, f"only {len(sizes)} usable sizes (limit hit)")
    return result(
        UNKNOWN,
        f"{len(sizes)} usable size(s) before the byte/budget limit: cost stays "
        "within the fixed cost (raise --budget or --max-bytes)",
    )
