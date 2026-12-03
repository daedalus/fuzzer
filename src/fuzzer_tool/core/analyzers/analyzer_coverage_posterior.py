"""Calibration of the Chao2 discovery-probability forecast against reality.

Where this sits
----------------
``edge_tracker.good_turing_estimate()`` already publishes two numbers a
reader has to take on faith: ``discovery_probability`` (1 - C, the
Good-Turing-style probability that the next seed reaches an edge no seed in
the corpus reaches yet) and ``saturation`` (S_obs / Chao2). Nothing in the
repo currently checks the first against realized discovery -- it is an
oracle that has never been run against itself (Hard Rule 46's own wording:
an oracle that cannot fail on identical inputs is not an oracle). This
module is that check.

The design is a port of the calibration machinery of *AlexNot* (Nicky Case
& Nora Danger, "Understanding is Compression, Problem-Solving is Search,
Intuition is Pattern-Matching", 2026, CC0, github.com/ncase/alexnot) into
this repo's incidence world:

- AlexNot approximates a Bayesian posterior over programs by a softmax
  over candidate scores, plus a fixed-score "dummy program" that soaks up
  out-of-model probability mass (its Dirichlet-process mimicry) -- "the
  fewer simple/accurate programs the search finds, the higher probability
  the true hidden rule is one our search never even considered."
  Here the same quantity is Chao2's f0: the estimated edges *no seed in
  the corpus reaches*. :func:`out_of_model_share` surfaces ``1 -
  saturation`` as that mass -- the share of the estimated edge universe
  the corpus model has never parameterized.
- AlexNot's Figure 18 reliability diagram (predicted-confidence bins vs
  observed accuracy) becomes :meth:`CoveragePosteriorMonitor.calibration_report`
  plus the single-number ECE over the same bins.
- AlexNot's bimodality ("very sure it's right or very sure it's wrong")
  needs no port: discovery forecasts are naturally bimodal between early
  exploration and late saturation.

The scoring pair is (forecast, outcome) with the forecast taken one tick
*before* the outcome it scores: tick t's ``discovery_probability`` predicts
whether tick t+1's interval discovers any new edge. Pairing a tick's
forecast with its own tick's outcome would score a forecast against an
outcome already folded into the estimate that produced it.

Verdicts
--------
ECE (expected calibration error: the reliability diagram's per-bin
predicted-vs-observed gap, weighted by bin mass over bins with enough
samples to judge -- the same min-5-per-bin discipline
``op_monte_carlo.calibration_report`` applies to its table) reads as
calibrated at or below 5%. Above it the direction is named from the signed
bias: predicting more discovery than realizes is *overconfident*, less is
*underconfident*. The Brier skill score (BSS = 1 - B/B_climo, reference =
always forecasting the observed base rate, forecast verification's
climatology) separates "calibrated but useless" from "beats its own base
rate": a calibrated forecast with BSS <= 0 is honest but carries no
signal.

Read-only: the verdict is a display/log readout next to the Chao2 block in
the final report and (as a rare-alarm bracket, only when miscalibrated) in
the live status line. Nothing in scheduling, seeding or admission consumes
it. A suspected failure mode is already documented in
``core/edge_stats.py``'s own module comment -- "Chao2 reads Q1/Q2, which
coverage-guided admission inflates (every new edge starts with one
owner)" -- so an *overconfident* verdict on a real campaign would confirm
that suspicion with data; that is precisely the kind of claim this module
exists to be able to fail on.

Cost
----
:meth:`CoveragePosteriorMonitor.tick` is O(1) amortized (one deque append)
plus the caller's ``good_turing_estimate()`` walk, which is O(n_edges) per
stats tick -- the same cost class as the ``shannon_entropy_global()``
walk the same tick already performs, at stats cadence (default every
1000 execs), never per exec. ``verdict``/``calibration_report`` are
O(window) and run once per stats tick / once at report time. Memory is
bounded by ``window`` pairs (Hard Rule 54).
"""

from __future__ import annotations

import collections
import math
from typing import Any, TypeGuard

_DEFAULT_WINDOW = 512
_DEFAULT_MIN_PAIRS = 64
_DEFAULT_MIN_BIN = 5  # matches op_monte_carlo.calibration_report's floor
# Reliability-diagram gap read as calibrated: predictions within ~5%
# absolute of the observed rate (AlexNot's Figure 18 bands are of this
# size). Display-only threshold; nothing schedules on it.
_ECE_CALIBRATED = 0.05

_INSUFFICIENT = "insufficient"
_CALIBRATED = "calibrated"
_OVERCONFIDENT = "overconfident"
_UNDERCONFIDENT = "underconfident"


def _is_num(value: object) -> TypeGuard[int | float]:
    """int/float but not bool (bool is an int subclass; True is not a rate)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def out_of_model_share(richness: object) -> float | None:
    """Share of the estimated edge universe no seed reaches.

    ``1 - saturation`` from a ``good_turing_estimate()`` dict -- the
    out-of-model mass, AlexNot's dummy-program probability re-read on the
    Chao2 incidence model. ``None`` when the estimate carries no incidence
    information (no edges, or fewer than two sampling units: with m < 2
    every edge is a singleton by construction and the estimator itself
    declines to extrapolate).
    """
    if not isinstance(richness, dict):
        return None
    n = richness.get("n")
    m = richness.get("m")
    saturation = richness.get("saturation")
    if not (_is_num(n) and _is_num(m) and _is_num(saturation)):
        return None
    if n <= 0 or m < 2:
        return None
    return 1.0 - float(saturation)


class CoveragePosteriorMonitor:
    """Reliability-diagram calibration of the discovery-probability forecast.

    Args:
        window: Ring-buffer cap on (forecast, outcome) pairs.
        min_pairs: Pairs required before the verdict is anything other
            than ``insufficient``.
        min_bin: Samples a probability bin needs before it is judged;
            thinner bins are excluded from ECE/bias and the report.
    """

    def __init__(
        self,
        window: int = _DEFAULT_WINDOW,
        min_pairs: int = _DEFAULT_MIN_PAIRS,
        min_bin: int = _DEFAULT_MIN_BIN,
    ) -> None:
        self.window = max(2 * min_bin, window)
        self.min_pairs = max(2, min_pairs)
        self.min_bin = max(1, min_bin)
        self._pairs: collections.deque[tuple[float, float]] = collections.deque(maxlen=self.window)
        # Forecast made this tick, scored by the next tick's outcome.
        self._pending: float | None = None
        self._oom: float | None = None

    def tick(self, richness: object, discovered: bool) -> None:
        """Score last tick's forecast with this tick's outcome, store the next.

        *richness* is a ``good_turing_estimate()`` dict (or anything
        shaped like one; partial/foreign values degrade to "no usable
        forecast this tick" rather than raising). *discovered* is whether
        the interval since the previous tick found at least one new edge.
        """
        prediction = self._forecast(richness)

        if self._pending is not None:
            self._pairs.append((self._pending, 1.0 if discovered else 0.0))
        self._pending = prediction

        self._oom = out_of_model_share(richness)

    def _forecast(self, richness: object) -> float | None:
        """Clamped discovery probability, or None when unusable."""
        if not isinstance(richness, dict):
            return None
        p = richness.get("discovery_probability")
        if not _is_num(p) or not math.isfinite(p):
            return None
        return min(1.0, max(0.0, float(p)))

    def brier(self) -> float | None:
        """Mean (forecast - outcome)^2; None with no pairs.

        0.0 = perfect, 0.25 = uninformative (constant 0.5), 1.0 = worst.
        """
        if not self._pairs:
            return None
        return sum((p - o) ** 2 for p, o in self._pairs) / len(self._pairs)

    def _base_rate(self) -> float | None:
        if not self._pairs:
            return None
        return sum(o for _, o in self._pairs) / len(self._pairs)

    def brier_skill(self) -> float | None:
        """Brier skill score vs. always forecasting the base rate.

        ``1 - B / B_climo`` with ``B_climo = q(1-q)``, q = observed base
        rate. 0 = no better than climatology, 1 = perfect, negative =
        worse than just predicting the average. ``None`` with no pairs or
        a degenerate climatology (q at 0 or 1: no outcome variance to be
        skillful against).
        """
        q = self._base_rate()
        b = self.brier()
        if q is None or b is None:
            return None
        b_climo = q * (1.0 - q)
        if b_climo <= 0.0:
            return None
        return 1.0 - b / b_climo

    def _bins(self) -> dict[int, list[tuple[float, float]]]:
        """Pairs bucketed at ``min(int(p * 10), 9)`` (monte-carlo convention)."""
        bins: dict[int, list[tuple[float, float]]] = {}
        for p, o in self._pairs:
            bins.setdefault(min(int(p * 10), 9), []).append((p, o))
        return bins

    def calibration_report(self) -> dict[str, tuple[float, float, int]]:
        """Per-bin (mean predicted, observed frequency, n) over full bins.

        Same bucketing, floor and tuple shape as
        ``op_monte_carlo.calibration_report``, so the two tables read
        identically side by side.
        """
        report: dict[str, tuple[float, float, int]] = {}
        for b, pairs in sorted(self._bins().items()):
            if len(pairs) < self.min_bin:
                continue
            mean_p = sum(p for p, _ in pairs) / len(pairs)
            mean_o = sum(o for _, o in pairs) / len(pairs)
            report[f"{b * 10}-{b * 10 + 10}%"] = (mean_p, mean_o, len(pairs))
        return report

    def _gaps(self) -> tuple[int, float, float]:
        """(included mass, weighted |gap|, weighted signed gap).

        Over the bins with at least *min_bin* samples; bins below it are
        excluded from every judgment this module makes, so a thin bin's
        noise never becomes a verdict.
        """
        included = [p for p in self._bins().values() if len(p) >= self.min_bin]
        mass = sum(len(p) for p in included)
        if not mass:
            return 0, 0.0, 0.0

        abs_gap = 0.0
        signed = 0.0
        for pairs in included:
            k = len(pairs)
            mean_p = sum(p for p, _ in pairs) / k
            mean_o = sum(o for _, o in pairs) / k
            abs_gap += k * abs(mean_p - mean_o)
            signed += k * (mean_p - mean_o)
        return mass, abs_gap, signed

    def ece(self) -> float | None:
        """Expected calibration error over the judged bins; None if none.

        ``sum_b n_b * |mean_p_b - mean_o_b| / sum_b n_b`` -- the
        reliability diagram's gap as one number (AlexNot Figure 18's
        distance from the diagonal).
        """
        mass, abs_gap, _ = self._gaps()
        if not mass:
            return None
        return abs_gap / mass

    def verdict(self) -> dict[str, Any]:
        """Scoring summary; every consumer surface reads this one dict.

        Keys: ``pairs``, ``base_rate``, ``brier``, ``bss``, ``ece``,
        ``bias`` (signed gap: positive = predicting more discovery than
        realizes), ``verdict`` (insufficient / calibrated / overconfident
        / underconfident), ``miscalibrated``, ``out_of_model`` (latest
        :func:`out_of_model_share` reading, None when no information).
        """
        n = len(self._pairs)
        e = self.ece()
        bias = self._bias()

        if n < self.min_pairs or e is None:
            cal = _INSUFFICIENT
        elif e <= _ECE_CALIBRATED:
            cal = _CALIBRATED
        elif bias is None or bias >= 0.0:
            cal = _OVERCONFIDENT
        else:
            cal = _UNDERCONFIDENT

        return {
            "pairs": n,
            "base_rate": self._base_rate(),
            "brier": self.brier(),
            "bss": self.brier_skill(),
            "ece": e,
            "bias": bias,
            "verdict": cal,
            "miscalibrated": cal in (_OVERCONFIDENT, _UNDERCONFIDENT),
            "out_of_model": self._oom,
        }

    def _bias(self) -> float | None:
        mass, _, signed = self._gaps()
        if not mass:
            return None
        return signed / mass

    def reset(self) -> None:
        """Clear all state, keeping the configured parameters."""
        self._pairs.clear()
        self._pending = None
        self._oom = None
