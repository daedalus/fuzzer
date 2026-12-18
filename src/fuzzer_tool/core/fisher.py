"""Fisher information for the symmetric Dirichlet-Multinomial alpha.

The Dirichlet-Multinomial log marginal likelihood is the one ``dm_alpha``
(``core.dirichlet``) maximises; its observed information (negative second
derivative, `Minka 2000 <https://tminka.github.io/papers/minka/dirichlet.pdf>`_)
says how sharply the counts pin the concentration. Three cases:

    J > 0, narrow CI  ->  the MLE is a peak, trust it
    J <= 0            ->  the likelihood is monotone: the "MLE" is a
                          boundary clamp, not an estimate
    J > 0, wide CI    ->  a peak, but a soft one: the counts do not yet
                          constrain alpha

``alpha_gate`` turns that into a decision: accept the MLE, or keep the
configured fallback alpha. The gate is what fixes the learned-alpha null
(fuzzgoat 3W/5L, DEEP_DIVE §Learned Dirichlet α): the likelihood-optimal
alpha is not exploration-optimal, and uninformative counts must not
silently rewrite the prior.

Closed form, N_c = row total, K categories, K·α written Kα::

    J(α) = Σ_cells [ψ₁(n+α) − ψ₁(α)] − K² Σ_rows [ψ₁(N_c+Kα) − ψ₁(Kα)]

ψ₁ is trigamma, d/dx ψ(x). ``core.dirichlet`` ships digamma for the score;
trigamma is its derivative. Hard Rule 51: no scipy, in-house series.

    ψ₁(x) = π²/6 + Σ 1/(x+k)²   at x=1;  ψ₁(x+1) = ψ₁(x) − 1/x²
"""

from __future__ import annotations

import enum
import logging
import math
from collections.abc import Iterable

import numpy as np

from fuzzer_tool.core.dirichlet import _DIGAMMA_ASYMPTOTIC_MIN, _histograms, dm_alpha

log = logging.getLogger(__name__)

# One-sided 95% standard normal quantile: the CI half-width multiplier.
# Mirrors markov.py's plateau bound (same Z95, different use).
Z95 = 1.6448536269514722

# A CI whose log half-width exceeds this is too soft to trust: a gate that
# cannot halve the alpha (better than a coin flip) is not an estimate.
# 0.693 = ln 2.
MAX_CI_LOG_HALF_WIDTH = math.log(2.0)

# trigamma needs x > 0; same contract as digamma.
_MIN_X = 1e-12

# exp overflow guard for alpha_ci: ln(DBL_MAX) ~ 709.78; a CI whose
# half-width exceeds this is (0, inf) anyway.
_MAX_LOG_EXP = 709.0


def trigamma(x: float) -> float:
    """ψ₁(x) = d/dx ψ(x) for x > 0 (recurrence + asymptotic series).

    Example: ``trigamma(1.0)`` == 1.6449340668482264 (π²/6).

    Raises:
        ValueError: x <= 0.
    """
    if not x > 0.0:
        raise ValueError(f"trigamma needs x > 0, got {x}")

    # Recurrence ψ₁(x) = ψ₁(x+1) + 1/x² lifts x into the series' range.
    acc = 0.0
    while x < _DIGAMMA_ASYMPTOTIC_MIN:
        acc += 1.0 / (x * x)
        x += 1.0

    # ψ₁(x) ≈ 1/x + 1/(2x²) + Σ B_2n / x^(2n+1), alternating signs.
    inv = 1.0 / x
    inv2 = inv * inv
    inv3 = inv * inv2
    series = inv3 * (1 / 6 - inv2 * (1 / 30 - inv2 * (1 / 42 - inv2 * (1 / 30 - inv2 * (5 / 66)))))
    return acc + inv + 0.5 * inv2 + series


def _trigamma_arr(x: np.ndarray) -> np.ndarray:
    """Vectorised :func:`trigamma` (same recurrence + series), x > 0."""
    x = x.astype(np.float64, copy=True)
    acc = np.zeros_like(x)
    for _ in range(int(_DIGAMMA_ASYMPTOTIC_MIN)):
        low = x < _DIGAMMA_ASYMPTOTIC_MIN
        if not low.any():
            break
        acc += np.where(low, 1.0 / (x * x), 0.0)
        x = np.where(low, x + 1.0, x)

    inv = 1.0 / x
    inv2 = inv * inv
    inv3 = inv * inv2
    series = inv3 * (1 / 6 - inv2 * (1 / 30 - inv2 * (1 / 42 - inv2 * (1 / 30 - inv2 * (5 / 66)))))
    out: np.ndarray = acc + inv + 0.5 * inv2 + series
    return out


def dm_information(rows: Iterable[Iterable[int]], k: int, alpha: float) -> float:
    """Observed information J(α) of the Dirichlet-Multinomial at *alpha*.

    Same count-histogram compaction as ``dm_alpha`` (rows with < 2
    observations carry no information and are dropped). 0.0 when there is
    nothing to compute (k < 2, no rows): the caller treats "no
    information" as "cannot trust the MLE", same as J <= 0.

    Args:
        rows: Per-context counts (zeros allowed, ignored).
        k: Number of categories (256 for bytes).
        alpha: Concentration to evaluate at.

    Returns:
        J(α) = K² Σ_rows [ψ₁(N_c+Kα) − ψ₁(Kα)] − Σ_cells [ψ₁(n+α) − ψ₁(α)].

    Raises:
        ValueError: alpha <= 0.
    """
    if not alpha > 0.0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if k < 2:
        return 0.0

    cell_v, cell_m, tot_v, tot_m = _histograms(rows)
    if not cell_v.size:
        return 0.0

    # J(α) = −s′(α): the score is C − K·D (dirichlet._score), so
    # J = K²·R − C′ with R = Σ_rows[ψ₁(N+Kα)−ψ₁(Kα)], C′ = Σ_cells[ψ₁(n+α)−ψ₁(α)].
    cell = cell_m @ (
        _trigamma_arr(cell_v + alpha) - _trigamma_arr(np.asarray(alpha, dtype=np.float64))
    )
    den = tot_m @ (
        _trigamma_arr(tot_v + k * alpha) - _trigamma_arr(np.asarray(k * alpha, dtype=np.float64))
    )
    return float(k * k * den - cell)


def alpha_ci(alpha: float, se: float, z: float = Z95) -> tuple[float, float]:
    """Wald interval on log α, mapped back to the α scale.

    The information is scale-free in α (the DM likelihood sees α through
    count ratios), so the normal approximation is symmetric on log α: the
    geometric midpoint of the interval is α itself.

    se = 0 (no information) returns (α, α): a point, not an interval.

    Raises:
        ValueError: alpha <= 0 or se < 0.
    """
    if not alpha > 0.0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if se < 0.0:
        raise ValueError(f"se must be >= 0, got {se}")
    if se == 0.0:
        return (alpha, alpha)
    half = z * se
    # A se wide enough that exp overflows means the interval spans decades:
    # report the honest bounds (0, inf) rather than raising mid-campaign.
    if half > _MAX_LOG_EXP:
        return (0.0, math.inf)
    return (alpha * math.exp(-half), alpha * math.exp(half))


class GateReason(enum.Enum):
    """Why ``alpha_gate`` accepted the MLE or kept the fallback."""

    ACCEPT = "accept"  # J > 0 and the CI is narrow
    FALLBACK = "fallback"  # monotone likelihood: the MLE is a boundary clamp
    WIDE = "wide"  # a peak, but too soft to trust


class GateResult:
    """Outcome of ``alpha_gate``: the alpha to use, plus its diagnostics.

    ``information`` / ``se`` / ``ci`` are what the decision was made from;
    consumers surface them (bandit_stats, report) without recomputing.
    """

    __slots__ = ("alpha", "mle", "reason", "information", "se", "ci")

    def __init__(
        self,
        alpha: float,
        mle: float,
        reason: GateReason,
        information: float,
        ci: tuple[float, float],
    ) -> None:
        self.alpha = alpha
        self.mle = mle
        self.reason = reason
        self.information = information
        # se(α̂) = 1/sqrt(J); 0 when J <= 0 (the CI degenerates to a point).
        self.se = 0.0 if information <= 0.0 else 1.0 / math.sqrt(information)
        self.ci = ci

    def as_dict(self) -> dict[str, object]:
        """JSON-safe diagnostics (bandit_stats / report consumers)."""
        return {
            "alpha": self.alpha,
            "mle": self.mle,
            "reason": self.reason.value,
            "information": self.information,
            "se": self.se,
            "ci": list(self.ci),
        }


def alpha_gate(rows: Iterable[Iterable[int]], k: int, fallback: float) -> GateResult:
    """Fisher-gate the learned alpha: accept the MLE only when the counts pin it.

    J(α̂) > 0 says the likelihood peaks at the MLE rather than climbing
    into a boundary clamp; ``Z95 * se <= ln 2`` says the 95% CI halves the
    alpha at worst. Anything else keeps *fallback* (the configured prior),
    so an uninformative corpus can never silently rewrite it.

    Args:
        rows: Per-context counts, as for ``dm_alpha``.
        k: Number of categories.
        fallback: Configured alpha (Markov smoothing / CEM concentration).

    Returns:
        GateResult whose ``alpha`` is the value to use (MLE or fallback).
    """
    # Both consumers pass generators (markov: transitions.values(); CEM:
    # byte_freq.values()). A generator survives one pass only, but the
    # gate needs it twice (MLE, then J at the MLE). Materialize once.
    materialized = [row for row in rows if row is not None]
    mle = dm_alpha(materialized, k, alpha=fallback)
    info = dm_information(materialized, k=k, alpha=mle)
    if info <= 0.0:
        return GateResult(fallback, mle, GateReason.FALLBACK, info, (fallback, fallback))

    se = 1.0 / math.sqrt(info)
    ci = alpha_ci(mle, se)
    if Z95 * se > MAX_CI_LOG_HALF_WIDTH:
        return GateResult(fallback, mle, GateReason.WIDE, info, ci)
    return GateResult(mle, mle, GateReason.ACCEPT, info, ci)


def gated_alpha(rows: Iterable[Iterable[int]], k: int, fallback: float) -> float:
    """Convenience: just the alpha ``alpha_gate`` would use."""
    return alpha_gate(rows, k=k, fallback=fallback).alpha
