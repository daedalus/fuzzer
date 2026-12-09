"""Gittins index for Beta-Bernoulli arms (the seed-quality posteriors).

A seed's chance of finding new coverage is modelled as a Bernoulli arm with a
Beta(alpha, beta) posterior (``core/seed_quality.py``).  The Gittins index
``nu(alpha, beta)`` is the largest *per-step* rate ``lam`` for which pulling
the arm is still at least as good as retiring on a sure ``lam`` per step
forever, under geometric discount ``gamma``.  Always pulling the arm with the
highest index solves the discounted multi-armed bandit exactly.

Computation
-----------
Backward induction on the posterior lattice ``(s, f)`` -- successes and
failures counted from a Beta(1, 1) prior, ``alpha = 1 + s``, ``beta = 1 + f``
-- with the retirement rate ``lam`` as a vector axis::

    W(s, f; lam) = max( lam / (1 - gamma),
                        mu + gamma * (mu * W(s+1, f) + (1-mu) * W(s, f+1)) )
    mu = (s + 1) / (s + f + 2)

``nu(s, f)`` is the ``lam`` at which the two branches tie.  The lattice is cut
at ``s + f = n_max`` and the value there is the retirement value, so states
near the cut see no future and their index is biased *down toward the mean*:
the table is exact for small posteriors and degrades into ``mu`` (never
below it) for large ones.  Measured at gamma = 0.99: nu(1,1) = 0.8671 at
``n_max`` 300, 0.8698 at 600, 0.8699 at 1000 (0.3% low at the default, well
inside the noise of a seed ranking); gamma = 0.9 gives 0.7029, the published
Gittins-Jones value.  Lookups at ``alpha + beta - 2 >= n_max`` therefore
return the posterior mean outright.

Where the theorem does not hold (say so wherever this is used)
--------------------------------------------------------------
The index is optimal for *discounted, rested, independent* arms.  Seeds are
none of these: a seed's remaining novelty shrinks when *other* seeds find
edges (restless), and children are born from pulls of their parents
(policy-dependent arrivals).  ``op_whittle.py`` is the restless-arm index;
this module is the rested one, kept as an arm to be measured, not as a proof
of optimality.  Weighted rewards (surprisal weights in (0, 1]) and pooled
priors make ``(alpha, beta)`` fractional; those are bilinearly interpolated
between lattice points, which is an approximation.

Priors below 1 (``alpha < 1`` or ``beta < 1``) lie outside the Beta(1, 1)
lattice and fall back to the posterior mean.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

#: Lattice cut: ``s + f`` beyond this returns the posterior mean.
DEFAULT_N_MAX = 300

#: Default discount.  ``1 / (1 - gamma)`` is the effective horizon in pulls
#: (0.99 -> ~100 picks), the knob to match to a maintenance interval.
DEFAULT_GAMMA = 0.99

#: Points on the geometric retirement-rate grid.  The crossing is located by
#: linear interpolation inside a cell, so this is resolution, not accuracy.
DEFAULT_GRID = 1024

#: Smallest retirement rate searched; below the mean of any n_max state.
_LAM_MIN = 1e-4


def _check_gamma(gamma: float) -> None:
    if not 0.0 < gamma < 1.0:
        msg = f"gamma must be in (0, 1), got {gamma!r}"
        raise ValueError(msg)


@lru_cache(maxsize=8)
def build_table(
    n_max: int = DEFAULT_N_MAX,
    gamma: float = DEFAULT_GAMMA,
    grid: int = DEFAULT_GRID,
) -> np.ndarray:
    """Return ``T[s, f]`` = Gittins index of Beta(1 + s, 1 + f).

    Shape ``(n_max + 1, n_max + 1)``; only ``s + f <= n_max`` is meaningful
    (the ``s + f == n_max`` layer holds the posterior mean), the rest is NaN.  The result is cached and read-only.
    """
    _check_gamma(gamma)
    if n_max < 1 or grid < 8:
        msg = "n_max must be >= 1 and grid >= 8"
        raise ValueError(msg)

    lam = np.concatenate(([0.0], np.geomspace(_LAM_MIN, 1.0, grid - 1)))
    retire = lam / (1.0 - gamma)
    table = np.full((n_max + 1, n_max + 1), np.nan)
    # The cut layer has no future by construction: its index is the mean.
    cut_s = np.arange(n_max + 1)
    table[cut_s, n_max - cut_s] = (cut_s + 1.0) / (n_max + 2.0)

    # W for the layer n = s + f, rows indexed by s.  Layer n_max retires.
    w_next = np.tile(retire, (n_max + 1, 1))
    for n in range(n_max - 1, -1, -1):
        s = np.arange(n + 1)[:, None]
        mu = (s + 1.0) / (n + 2.0)
        cont = mu + gamma * (mu * w_next[1 : n + 2] + (1.0 - mu) * w_next[0 : n + 1])
        gap = retire[None, :] - cont  # < 0 while continuing wins, >= 0 once retiring does
        # First grid cell where retiring wins, then the linear zero inside it.
        first = np.argmax(gap >= 0.0, axis=1)
        rows = np.arange(n + 1)
        hi = gap[rows, first]
        lo_i = np.maximum(first - 1, 0)
        lo = gap[rows, lo_i]
        span = hi - lo
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(span > 0.0, -lo / span, 0.0)
        nu = lam[lo_i] + t * (lam[first] - lam[lo_i])
        # Retiring always wins at lam = 1 (nothing beats a sure 1/step), so
        # ``first`` is always found; the mean is a floor by construction.
        mu_flat = mu[:, 0]
        table[np.arange(n + 1), n - np.arange(n + 1)] = np.maximum(nu, mu_flat)
        w_next = np.maximum(retire[None, :], cont)

    table.setflags(write=False)
    return table


def index_array(
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    gamma: float = DEFAULT_GAMMA,
    n_max: int = DEFAULT_N_MAX,
) -> np.ndarray:
    """Vectorised Gittins index of Beta(alpha, beta) posteriors.

    Fractional parameters are bilinearly interpolated on the lattice.
    ``alpha < 1``, ``beta < 1`` or ``alpha + beta - 2 >= n_max - 1`` return
    the posterior mean ``alpha / (alpha + beta)``.
    """
    a = np.asarray(alpha, dtype=float)
    b = np.asarray(beta, dtype=float)
    mean = a / (a + b)
    table = build_table(n_max, gamma, DEFAULT_GRID)

    s = a - 1.0
    f = b - 1.0
    inside = (s >= 0.0) & (f >= 0.0) & (s + f <= n_max - 2)
    out: np.ndarray = np.array(mean, dtype=float)
    if not inside.any():
        return out

    si, fi = s[inside], f[inside]
    s0 = np.floor(si).astype(np.intp)
    f0 = np.floor(fi).astype(np.intp)
    ds, df = si - s0, fi - f0
    v = (
        table[s0, f0] * (1 - ds) * (1 - df)
        + table[s0 + 1, f0] * ds * (1 - df)
        + table[s0, f0 + 1] * (1 - ds) * df
        + table[s0 + 1, f0 + 1] * ds * df
    )
    m_in = mean[inside]
    out[inside] = np.maximum(np.where(np.isfinite(v), v, m_in), m_in)
    return out


def index(alpha: float, beta: float, *, gamma: float = DEFAULT_GAMMA) -> float:
    """Gittins index of one Beta(alpha, beta) posterior (see ``index_array``)."""
    return float(index_array(np.array([alpha]), np.array([beta]), gamma=gamma)[0])


def retirement_value(alpha: float, beta: float, *, gamma: float = DEFAULT_GAMMA) -> float:
    """Lump sum ``nu / (1 - gamma)`` at which retiring ties with playing on.

    Compare against another arm's index (or a sure rate) to decide whether a
    seed is worth another pull: retire it when its index falls below the best
    alternative's.
    """
    return index(alpha, beta, gamma=gamma) / (1.0 - gamma)
