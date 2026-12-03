"""PositionMutableScheduler: land mutations inside user-declared byte ranges.

hodor's ``bin_fields``: the user knows which spans of the input matter (a
header, a length-prefixed body) and declares them with ``--pos-mutable``::

    --pos-mutable hdr@0:16,body@0x40:200   ->   [0,16) u [64,264)

``propose`` draws one byte uniformly from the union of the ranges, clipped
to the live buffer (earlier operators may have shrunk it)::

    regions  [10,14) [100,106)      union 10 bytes
    draw r   0..3 -> 10..13         4..9 -> 100..105

A prior, not a filter: it is one arena arm under Elo, so a wrong spec loses
rating to uniform instead of starving the coverage-learned arms. ``EPSILON``
of the draws decline (uniform offset, charged to this arm), as in
``pos_boundary``. Offsets are absolute; ranges past the buffer drop out.

Stateless: ``record`` is a no-op, nothing persisted.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from itertools import accumulate

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.pos_base import Outcome

EPSILON = 0.15  # uniform escape (decline) probability, as pos_boundary


class PositionMutableScheduler:
    """Uniform offset over the union of declared ``[start, end)`` ranges."""

    name = "mutable"

    def __init__(self, rng: RandPool, regions: Sequence[tuple[int, int]]) -> None:
        if not regions:
            raise ValueError("--pos-mutable needs at least one region")

        self._rng = rng
        ordered = sorted(regions)
        self._starts = [a for a, _ in ordered]
        self._ends = [b for _, b in ordered]
        self._max_end = max(self._ends)

        # Whole-spec table: used whenever the buffer covers every range.
        self._full_cum = list(accumulate(b - a for a, b in ordered))

        # Last clipped table, keyed by buf_len (rounds reuse a length).
        self._clip_len = -1
        self._clip: tuple[list[int], list[int]] = ([], [])

    def _table(self, buf_len: int) -> tuple[list[int], list[int]]:
        """(starts, cumulative sizes) of the ranges clipped to *buf_len*."""
        if buf_len >= self._max_end:
            return self._starts, self._full_cum
        if buf_len == self._clip_len:
            return self._clip

        starts: list[int] = []
        sizes: list[int] = []
        for a, b in zip(self._starts, self._ends, strict=True):
            if a >= buf_len:
                break
            starts.append(a)
            sizes.append(min(b, buf_len) - a)

        self._clip_len = buf_len
        self._clip = (starts, list(accumulate(sizes)))
        return self._clip

    def propose(self, data: bytes, buf_len: int) -> int | None:
        if buf_len < 1:
            return None
        if self._rng.random() < EPSILON:
            return None

        starts, cum = self._table(buf_len)
        if not cum:
            return None

        # Byte r of the union -> its range i and offset inside it.
        r = self._rng.randint(0, cum[-1] - 1)
        i = bisect_right(cum, r)
        before = cum[i - 1] if i else 0
        return starts[i] + r - before

    def record(
        self, data: bytes, offsets: Sequence[int], outcome: Outcome, weight: float = 1.0
    ) -> None:
        """No-op: the arm is a user prior and learns nothing from outcomes."""
