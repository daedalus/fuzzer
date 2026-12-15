"""Content-novelty seed arm (``--content-novelty-seed``): pick seeds the
content-space model finds least typical.

The model is :class:`fuzzer_tool.core.content_density.ContentDensity`: PCA over
padded seed bytes plus a length column, scored by Hotelling T2 (in-model
distance) and the squared prediction error Q (off-model distance). This arm
turns ``distance = T2 + Q`` into a selection weight:

* **Rank-based**, not the raw value: a single extreme outlier would otherwise
  take nearly all the mass from a ``weighted_choice``.
* **Uniform floor** (``UNIFORM_FLOOR``): every seed keeps a share, so a seed the
  model finds typical stays reachable instead of being starved.

Refits follow the repo's learned-model cadence (``RefitCadence``): at least
``DEFAULT_REFIT_INTERVAL`` executions since the last fit, enough seeds, and a
corpus that actually changed. Each refit is gated by ``coverage_trust`` -- with
per-process edge ids the arm declines rather than scoring noise -- and bounded
by ``MAX_FIT``.

Scores are cached per seed. The cache key is the seed bytes themselves: exact
identity, no hash collision risk. ``_seed_key()`` exists for *persisted*
per-seed state; nothing here is persisted (scores are a pure function of the
corpus bytes, so a resumed run refits from the corpus).

Handover: ``docs/handover/handover_content_density_port_2026-12-14.md`` (C1).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fuzzer_tool.core.content_density import MAX_FIT, MIN_SEEDS, ContentDensity
from fuzzer_tool.core.edge_matrix import DEFAULT_REFIT_INTERVAL, RefitCadence

#: Share of the weight spread uniformly, so no seed is unreachable.
UNIFORM_FLOOR = 0.05

#: Persisted layout version; an unknown version is ignored whole.
STATE_VERSION = 1


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks, ties sharing their average rank."""
    n = values.size
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


class ContentNoveltySeedStrategy:
    """Elo-arbitrated ``content_novelty`` seed arm (``--content-novelty-seed``).

    Args:
        rng: The campaign ``RandPool`` (subsampling and weighted picks).
        trusted: Whether coverage-derived statistics are trustworthy
            (``coverage_trust``); False declines every refit.
        max_fit: Fit-set cap.
        refit_interval: Executions between refits.
    """

    def __init__(
        self,
        rng: Any,
        trusted: bool = True,
        max_fit: int = MAX_FIT,
        refit_interval: int = DEFAULT_REFIT_INTERVAL,
    ) -> None:
        self._rng = rng
        self._trusted = bool(trusted)
        self._model = ContentDensity(max_fit=max_fit)
        self._cadence = RefitCadence(refit_interval, MIN_SEEDS)

        self._execs = 0
        self._scores: dict[bytes, float] = {}
        self._selected = 0
        self._refits = 0
        self._skip_reason: str | None = None
        self._failed_stamp: tuple[int, int] | None = None

    # ── Feeding (every execution) ─────────────────────────────────────

    def observe(self, seed: bytes) -> None:
        """Clock one execution; score *seed* once if the model is fitted."""
        self._execs += 1
        if not self._model.fitted or seed in self._scores:
            return
        scores = self._model.score(seed)
        if scores is not None:
            self._scores[seed] = scores.distance

    def set_trusted(self, trusted: bool) -> None:
        """Update the coverage-trust gate (decided late by the fuzzer)."""
        self._trusted = bool(trusted)

    # ── Selection ─────────────────────────────────────────────────────

    def available(self, seeds: list[bytes]) -> bool:
        """Listed once it can fit: a fitted model, or enough live seeds."""
        return self._model.fitted or (self._trusted and len(seeds) >= MIN_SEEDS)

    def scores(self, seeds: list[bytes]) -> list[float]:
        """Selection weight per seed, aligned 1:1 with *seeds*."""
        self._sync(seeds)
        n = len(seeds)
        if n == 0:
            return []
        values = np.fromiter((self._scores.get(s, 0.0) for s in seeds), dtype=np.float64, count=n)
        ranks = _average_ranks(values)
        total = ranks.sum()
        if total <= 0.0:
            return [1.0] * n
        ranked = ranks / total
        uniform = 1.0 / n
        weights = (1.0 - UNIFORM_FLOOR) * ranked + UNIFORM_FLOOR * uniform
        return weights.tolist()

    def select(self, seeds: list[bytes]) -> bytes | None:
        """Draw a seed weighted by novelty rank; None on an empty corpus."""
        if not seeds:
            return None
        weights = self.scores(seeds)
        self._selected += 1
        chosen: bytes = self._rng.weighted_choice(seeds, weights)
        return chosen

    # ── Corpus sync and refit ─────────────────────────────────────────

    def _sync(self, seeds: list[bytes]) -> None:
        """Score seeds new to the cache, prune evicted ones, maybe refit."""
        live = dict.fromkeys(seeds)
        if len(self._scores) > len(live):
            for seed in [s for s in self._scores if s not in live]:
                del self._scores[seed]
        if self._model.fitted:
            self._score_new(live)
        self._maybe_refit(live, sum(len(s) for s in live))

    def _score_new(self, seeds) -> None:
        """Score seeds missing from the cache in one batched pass."""
        fresh = [s for s in seeds if s not in self._scores]
        if not fresh:
            return
        scored = self._model.score_many(fresh)
        self._scores.update({s: v.distance for s, v in zip(fresh, scored, strict=True)})

    def _maybe_refit(self, live: dict[bytes, None], total_bytes: int) -> None:
        n_seeds = len(live)
        stamp = (n_seeds, total_bytes)
        force = not self._model.fitted
        go, why = self._cadence.due(n_seeds, total_bytes, self._execs, force)
        if not go:
            self._skip_reason = why
            return
        # A refused fit is retried only when the corpus changes: on a
        # degenerate corpus every pick would otherwise pay the full fit.
        if stamp == self._failed_stamp:
            return
        if not self._trusted:
            self._skip_reason = "untrusted coverage ids"
            return
        if not self._model.fit(list(live), self._rng):
            self._failed_stamp = stamp
            self._skip_reason = "degenerate corpus"
            return
        self._failed_stamp = None
        self._cadence.commit(n_seeds, total_bytes, self._execs)
        self._refits += 1
        self._skip_reason = None
        self._scores = {}
        self._score_new(live)

    # ── Persistence and introspection ────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Counters only; the model is a pure function of the corpus bytes."""
        return {
            "version": STATE_VERSION,
            "execs": self._execs,
            "selected": self._selected,
            "refits": self._refits,
        }

    @classmethod
    def from_dict(cls, data: Any, rng: Any, **kwargs: Any) -> ContentNoveltySeedStrategy:
        """Restore counters; a malformed or unversioned payload is ignored whole."""
        out = cls(rng, **kwargs)
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            return out
        try:
            out._execs = int(data.get("execs", 0))
            out._selected = int(data.get("selected", 0))
            out._refits = int(data.get("refits", 0))
        except (TypeError, ValueError):
            return cls(rng, **kwargs)
        return out

    # ── Introspection ────────────────────────────────────────────────

    @property
    def model(self) -> ContentDensity:
        """The shared content model (read by the ``pca_jitter`` operator)."""
        return self._model

    def stats(self) -> dict[str, Any]:
        model = self._model.stats()
        return {
            **model,
            "trusted": self._trusted,
            "selected": self._selected,
            "refits": self._refits,
            "scored": len(self._scores),
            "skip": self._skip_reason,
        }
