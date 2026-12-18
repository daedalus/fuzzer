"""Content-space density model over seed bytes.

Bytes are not a smooth manifold, but a corpus of seeds still occupies a small,
structured region of the padded-and-normalised content space. This module
fits that region with a PCA and scores a seed by the two standard
PCA-monitoring statistics::

    x    = seed[:L] / 255 padded to L, plus one length column
           log1p(len) / log1p(MAX_LEN)
    z    = (x - mu) @ V                        latent coordinates
    T2   = sum_j z_j^2 / (lam_j + RIDGE)        Hotelling T2 (in-model)
    Q    = ||x - mu - z V^T||^2                 squared prediction error (off-model)

Both are *distances*: 0 at the corpus mean, larger for seeds unlike the
corpus. High ``T2`` means far along the directions the corpus varies in; high
``Q`` means off the subspace entirely (content unlike anything fitted).

The component count is the smallest ``k`` reaching ``VAR_TARGET`` of the
variance (at most ``MAX_COMPONENTS``), the same rule the PCA literature uses.
When ``n - 1 < d`` the covariance is singular and the Gram form is used
instead (``n x n`` eigendecomposition), which yields the same non-zero
eigenpairs. ``RIDGE`` keeps ``T2`` finite on the near-zero eigenvalues kept
from a barely-informative corpus.

PC1 is kept (no ``byte_pca``-style ``DROP_LEADING``), decided by test: on a
synthetic corpus with a wide length spread a planted content outlier ranks at
the 100th percentile either way, and dropping PC1 empties a ``k = 1`` model
(the common low-dimensional corpus).

Reference: the target project (``ThisNumberDoesNotExist``) runs PCA + a
Gaussian KDE + density-percentile rejection on MNIST. Only the geometry is
ported; the KDE is deferred until a sampler needs it. Handover:
``docs/handover/handover_content_density_port_2026-12-14.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

#: Bytes of each seed kept in the feature vector.
MAX_LEN = 256

#: Below this many seeds a covariance estimate says nothing.
MIN_SEEDS = 16

#: Fit-set cap; a random subsample is taken above it (never the target's
#: first-N, which is biased when the corpus arrives ordered).
MAX_FIT = 2048

#: Variance target for the component count, and the hard cap on it.
VAR_TARGET = 0.82
MAX_COMPONENTS = 16

#: Added to kept eigenvalues in the T2 denominator.
RIDGE = 1e-6

#: Percentiles of the fit distances exposed by :meth:`ContentDensity.thresholds`.
PERCENTILES = (10, 25, 50)

#: Length percentile that sets L (bytes kept per seed).
LENGTH_PERCENTILE = 80

#: Eigenvalues at or below this are numerically zero: dropped.
MIN_VARIANCE = 1e-12

#: Finite stand-in for a NaN/inf statistic: seeds are bytes, so a non-finite
#: score can only come from numerical blow-up, and it must never escape.
NONFINITE = 1e12


class Gate(Enum):
    """Which side of a distance percentile to keep.

    Distances are the opposite of the target's densities: *low* is typical.

    - ``TYPICAL``: keep ``distance <= threshold`` (in-model seeds, e.g. a
      mutant pre-filter that only fuzzes still-parseable inputs).
    - ``NOVEL``: keep ``distance > threshold`` (off-model seeds, e.g. seed
      energy toward content the corpus does not cover).
    """

    TYPICAL = "typical"
    NOVEL = "novel"


@dataclass(frozen=True)
class Scores:
    """One seed's PCA-monitoring statistics."""

    t2: float
    q: float

    @property
    def distance(self) -> float:
        """Combined statistic used for ranking and thresholds."""
        return self.t2 + self.q


def _finite(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else NONFINITE


#: Below this many rows the per-row loop beats packing all rows into one
#: buffer (measured: 4.9 vs 11.7 us at n=1, 63 vs 55 us at n=16, 7.2 vs 1.8 ms
#: at n=2048).
PACK_MIN_ROWS = 16


def _features(seeds: list[bytes], n_bytes: int, max_len: int) -> np.ndarray:
    """``(n, n_bytes + 1)`` content matrix: bytes/255 padded, plus a length column."""
    scale = math.log1p(max_len)
    lengths = np.fromiter((len(s) for s in seeds), dtype=np.float64, count=len(seeds))
    # Length is a feature, not padding: a 4-byte seed and a 256-byte one
    # that share a prefix must not look identical.
    length_col = np.minimum(1.0, np.log1p(lengths) / scale)

    n = len(seeds)
    out = np.empty((n, n_bytes + 1), dtype=np.float64)
    if n < PACK_MIN_ROWS:
        out[:, :n_bytes] = 0.0
        for row, seed in enumerate(seeds):
            chunk = seed[:n_bytes]
            out[row, : len(chunk)] = np.frombuffer(chunk, dtype=np.uint8) / 255.0
    else:
        packed = b"".join(seed[:n_bytes].ljust(n_bytes, b"\x00") for seed in seeds)
        out[:, :n_bytes] = np.frombuffer(packed, dtype=np.uint8).reshape(n, n_bytes)
        out[:, :n_bytes] /= 255.0
    out[:, n_bytes] = length_col
    return out


def _pca(
    centered: np.ndarray, max_components: int, var_target: float
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Top components of a centred matrix: ``(V, eigenvalues)`` or ``(None, None)``."""
    n, d = centered.shape
    if n < 2:
        return None, None

    if n - 1 < d:
        # Gram form: the n x n matrix has the same non-zero eigenvalues and
        # v = X^T u / sqrt((n - 1) lam) recovers the d-dimensional eigenvectors.
        gram = centered @ centered.T / (n - 1)
        values, vectors = np.linalg.eigh(gram)
        values, vectors = values[::-1], vectors[:, ::-1]
        keep = values > MIN_VARIANCE
        if not keep.any():
            return None, None
        values, vectors = values[keep], vectors[:, keep]
        components = centered.T @ vectors / np.sqrt(values * (n - 1))
    else:
        cov = centered.T @ centered / (n - 1)
        values, vectors = np.linalg.eigh(cov)
        values, vectors = values[::-1], vectors[:, ::-1]
        keep = values > MIN_VARIANCE
        if not keep.any():
            return None, None
        values, components = values[keep], vectors[:, keep]

    total = float(values.sum())
    if total <= 0.0:
        return None, None
    k = int(np.searchsorted(np.cumsum(values), var_target * total) + 1)
    k = min(k, max_components, values.size)
    return components[:, :k], values[:k]


class ContentDensity:
    """PCA density model over seed content: fit, score, percentile gate.

    Args:
        max_len: Bytes of each seed kept.
        min_seeds: Refuse to fit below this.
        max_fit: Fit-set cap (random subsample above it).
        max_components: Cap on the component count.
        var_target: Variance share that sets the component count.
        ridge: Added to eigenvalues in the T2 denominator.
        percentiles: Percentiles exposed by :meth:`thresholds`.
    """

    def __init__(
        self,
        max_len: int = MAX_LEN,
        min_seeds: int = MIN_SEEDS,
        max_fit: int = MAX_FIT,
        max_components: int = MAX_COMPONENTS,
        var_target: float = VAR_TARGET,
        ridge: float = RIDGE,
        percentiles: tuple[int, ...] = PERCENTILES,
    ) -> None:
        self._max_len = max(1, int(max_len))
        self._min_seeds = max(2, int(min_seeds))
        self._max_fit = max(self._min_seeds, int(max_fit))
        self._max_components = max(1, int(max_components))
        self._var_target = min(1.0, max(0.0, float(var_target)))
        self._ridge = max(0.0, float(ridge))
        self._percentiles = tuple(percentiles)

        self._n_bytes = 0
        self._mu: np.ndarray | None = None
        self._components: np.ndarray | None = None
        self._eigenvalues: np.ndarray | None = None
        self._fit_distances: np.ndarray | None = None
        self._fit_size = 0

    # ── Fit ────────────────────────────────────────────────────────────

    def fit(self, seeds: list[bytes], rng: Any = None) -> bool:
        """Fit on *seeds*. Returns False when there is too little to fit.

        ``rng`` (a ``RandPool``) is only drawn on above ``max_fit``.
        """
        pool = [bytes(s) for s in seeds]
        if len(pool) < self._min_seeds:
            return False
        if len(pool) > self._max_fit:
            pool = self._subsample(pool, rng)

        lengths = np.fromiter((len(s) for s in pool), dtype=np.int64, count=len(pool))
        n_bytes = int(np.percentile(lengths, LENGTH_PERCENTILE))
        n_bytes = max(1, min(n_bytes, self._max_len))

        matrix = _features(pool, n_bytes, self._max_len)
        mu = matrix.mean(axis=0)
        components, eigenvalues = _pca(matrix - mu, self._max_components, self._var_target)
        if components is None:
            return False

        self._n_bytes = n_bytes
        self._mu = mu
        self._components = components
        self._eigenvalues = eigenvalues
        self._fit_size = len(pool)
        self._fit_distances = self._distances(matrix)
        return True

    def _subsample(self, pool: list[bytes], rng: Any) -> list[bytes]:
        if rng is None:
            from fuzzer_tool.core.rand_pool import get_default_rand_pool

            rng = get_default_rand_pool()
        return list(rng.sample(pool, self._max_fit))

    # ── Score ──────────────────────────────────────────────────────────

    def _stats(self, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (T2, Q) for a content matrix."""
        assert self._mu is not None and self._components is not None
        assert self._eigenvalues is not None
        z = (matrix - self._mu) @ self._components
        t2 = ((z * z) / (self._eigenvalues + self._ridge)).sum(axis=1)
        residual = matrix - self._mu - z @ self._components.T
        q = (residual * residual).sum(axis=1)
        return t2, q

    def _distances(self, matrix: np.ndarray) -> np.ndarray:
        """T2 + Q per row, with non-finite entries replaced."""
        t2, q = self._stats(matrix)
        dist: np.ndarray = np.nan_to_num(t2 + q, nan=NONFINITE, posinf=NONFINITE, neginf=NONFINITE)
        return dist

    def score(self, seed: bytes) -> Scores | None:
        """T2/Q for *seed*, or None when not fitted. Never NaN/inf."""
        if not self.fitted:
            return None
        t2, q = self._stats(_features([bytes(seed)], self._n_bytes, self._max_len))
        return Scores(_finite(t2[0]), _finite(q[0]))

    def score_many(self, seeds: list[bytes]) -> list[Scores]:
        """T2/Q for each seed in one batched pass (aligned 1:1 with *seeds*)."""
        if not self.fitted or not seeds:
            return []
        matrix = _features([bytes(s) for s in seeds], self._n_bytes, self._max_len)
        t2, q = self._stats(matrix)
        return [Scores(_finite(a), _finite(b)) for a, b in zip(t2, q, strict=True)]

    # ── Thresholds and gate ───────────────────────────────────────────

    def thresholds(self) -> dict[int, float]:
        """Fit-set distance percentile per configured percentile; {} unfitted."""
        if not self.fitted:
            return {}
        return {pct: self._percentile(pct) for pct in self._percentiles}

    def _percentile(self, pct: int) -> float:
        assert self._fit_distances is not None
        return float(np.percentile(self._fit_distances, pct))

    def passes(self, seed: bytes, pct: int, gate: Gate) -> bool:
        """Whether *seed* is on *gate*'s side of the distance percentile.

        An unfitted model has no opinion and passes everything.
        """
        scores = self.score(seed)
        if scores is None:
            return True
        threshold = self._percentile(pct)
        if gate is Gate.TYPICAL:
            return scores.distance <= threshold
        return scores.distance > threshold

    # ── Projection (for latent-space operators) ──────────────────────

    def project(self, seed: bytes) -> np.ndarray | None:
        """Latent coordinates of *seed*, or None when not fitted."""
        if not self.fitted:
            return None
        x = _features([bytes(seed)], self._n_bytes, self._max_len)[0]
        assert self._mu is not None and self._components is not None
        z: np.ndarray = (x - self._mu) @ self._components
        return z

    def reconstruct(self, z: np.ndarray) -> bytes:
        """Bytes from latent coordinates: clip [0,1], *255, round."""
        if not self.fitted:
            return b""
        assert self._mu is not None and self._components is not None
        x = self._mu + np.asarray(z, dtype=np.float64) @ self._components.T
        data = np.clip(x[: self._n_bytes], 0.0, 1.0)
        raw: bytes = np.rint(data * 255.0).astype(np.uint8).tobytes()
        return raw

    def component_sigma(self) -> np.ndarray:
        """Per-component standard deviation, ``sqrt(lam + RIDGE)``."""
        if self._eigenvalues is None:
            return np.empty(0)
        sigma: np.ndarray = np.sqrt(self._eigenvalues + self._ridge)
        return sigma

    # ── Introspection ─────────────────────────────────────────────────

    @property
    def fitted(self) -> bool:
        return self._components is not None

    @property
    def n_components(self) -> int:
        return 0 if self._components is None else int(self._components.shape[1])

    @property
    def fit_size(self) -> int:
        return self._fit_size

    @property
    def feature_bytes(self) -> int:
        """L: bytes of each seed in the feature vector."""
        return self._n_bytes

    def stats(self) -> dict[str, Any]:
        return {
            "fitted": self.fitted,
            "seeds": self._fit_size,
            "bytes": self._n_bytes,
            "components": self.n_components,
            "thresholds": self.thresholds(),
        }
