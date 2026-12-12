"""SeedDiverseScheduler: pick the seed least recently touched by a similar pick.

Byte-space diversity for the seed arena, complementing the edge-overlap
weighting (``_recent_seed_edges``): among seeds with equal coverage it
spreads picks across byte families instead of hammering one. Repurposes the
dead ``SeedPicker._pick_by_similarity`` (corpus x recent x O(n·m) Levenshtein
per pick) on byte 4-gram MinHash sketches (``core/byte_sketch.py``)::

    sig (PERMS=64) -> BANDS=16 bands of ROWS=4      LSH: share any band ~ Jaccard >= 0.5
    pick j at time t: touched[i] = t for every i sharing a band with j (j included)
    next pick: argmin touched (unseen = -1 first), ties by RandPool

Per pick: one N x BANDS compare and one argmin, O(N) numpy; sketches and
bands are rebuilt only when the corpus changes. Memory: N x (PERMS + BANDS)
uint64 plus one stamp per live seed.
"""

from __future__ import annotations

from typing import cast

import numpy as np

from fuzzer_tool.core.byte_sketch import PERMS, SketchIndex
from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool

BANDS = 16
ROWS = PERMS // BANDS
UNSEEN = -1
# Odd multipliers folding a band's ROWS values into one key (wrapping uint64).
_FOLD = np.array(
    [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93],
    dtype=np.uint64,
)


class SeedDiverseScheduler:
    """Seed scheduler cycling across byte-similarity clusters (LSH, least recently touched)."""

    #: Deterministic LRU over clusters; no posterior for a prior to shape.
    supports_priors = False

    def __init__(self, rng: RandPool | None = None) -> None:
        self._rng = rng or get_default_rand_pool()
        self._index = SketchIndex()
        self._sigs: np.ndarray | None = None  # signatures the arrays below align to
        self._bands: np.ndarray = np.empty((0, BANDS), dtype=np.uint64)
        self._touched: np.ndarray = np.empty(0, dtype=np.int64)
        self._seeds: list[bytes] = []  # corpus order _touched is aligned to
        self._clock = 0
        self._seed_counts: dict[str, list[float]] = {}

    def init_arm(self, seed_id: str, prior_alpha: float = 1.0, prior_beta: float = 1.0) -> None:
        """Register a seed key; priors ignored (see ``supports_priors``)."""
        self._seed_counts.setdefault(seed_id, [0.0, 0.0])

    def select_seed(self, seed_ids: list[str], seeds: list[bytes]) -> str:
        """Pick from *seed_ids*, aligned with their bytes *seeds*."""
        if len(seed_ids) != len(seeds):
            raise ValueError(f"{len(seed_ids)} seed ids for {len(seeds)} seeds")
        if not seeds:
            return ""

        self._align(seeds)
        low = np.flatnonzero(self._touched == self._touched.min())
        i = int(low[0]) if low.size == 1 else cast("int", self._rng.choice(low.tolist()))

        # Touch the pick and every seed sharing a band with it.
        mates = (self._bands == self._bands[i]).any(axis=1)
        self._touched[mates] = self._clock
        self._clock += 1

        self.init_arm(seed_ids[i])
        return seed_ids[i]

    def _align(self, seeds: list[bytes]) -> None:
        """Rebuild bands and stamps when the corpus changed; drop departed seeds."""
        sigs = self._index.signatures(seeds)
        if sigs is self._sigs:
            return

        # Carry stamps over by seed content; new seeds start UNSEEN.
        stamp_of = dict(zip(self._seeds, self._touched.tolist(), strict=True))
        self._touched = np.fromiter((stamp_of.get(s, UNSEEN) for s in seeds), np.int64, len(seeds))
        self._seeds = list(seeds)
        self._sigs = sigs
        self._bands = (sigs.reshape(-1, BANDS, ROWS) * _FOLD).sum(axis=2)

    def tracked_len(self) -> int:
        """Seeds holding a stamp; bounded by the live corpus."""
        return len(self._seeds)

    def record(self, seed_id: str, success: bool, weight: float = 1.0) -> None:
        """Record outcome for Elo compatibility; ignored by selection."""
        self.init_arm(seed_id)
        r = min(1.0, max(0.0, float(weight))) if success else 0.0
        self._seed_counts[seed_id][0] += r
        self._seed_counts[seed_id][1] += 1.0 - r

    def bandit_stats(self) -> dict[str, tuple[float, float]]:
        """Success/failure counts per registered arm, sorted by key."""
        return {k: (s, f) for k, (s, f) in sorted(self._seed_counts.items())}
