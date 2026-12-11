"""PositionCpaScheduler: land mutations on bytes that steer edges.

``core/byte_edge_cpa.py`` correlates each mutant byte with each edge's hit
count over a parent's executed mutants (ChipWhisperer CPA). Bytes whose best
|rho| clears the Fisher-z bar are hot; this arm proposes uniformly among them::

    offsets   0 1 2 3 4 5 6 7 8 9
    max|rho|  . . . . . 9 . . . 2      (byte 5 steers an edge)
    proposals           ^

Passive: ``record()`` is a no-op. Declines (``None``) while the parent has
too few mutants, no hot byte, or none inside a shrunk buffer, and with
probability ``EPSILON``. Tracker-style: joins the pool once a seed matures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.pos_base import Outcome

EPSILON = 0.1  # uniform escape (decline) probability


class PositionCpaScheduler:
    """Propose uniformly among a parent's CPA-hot offsets."""

    name = "cpa"

    def __init__(
        self,
        rng: RandPool,
        hot_of: Callable[[bytes], np.ndarray | None],
        ready: Callable[[], bool],
    ) -> None:
        self._rng = rng
        self._hot_of = hot_of
        self._ready = ready

    def active(self) -> bool:
        """Arena gate: at least one seed has enough mutants."""
        return bool(self._ready())

    def propose(self, data: bytes, buf_len: int) -> int | None:
        if buf_len < 1 or not data:
            return None

        hot = self._hot_of(data)
        if hot is None or hot.size == 0:
            return None

        if self._rng.random() < EPSILON:
            return None

        # Sorted offsets: the ones inside a shrunk buffer are a prefix.
        k = int(np.searchsorted(hot, buf_len))
        if k == 0:
            return None

        return int(hot[self._rng.randint(0, k - 1)])

    def record(
        self, data: bytes, offsets: Sequence[int], outcome: Outcome, weight: float = 1.0
    ) -> None:
        """No-op: the map comes from executed mutants, not outcomes."""
