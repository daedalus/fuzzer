"""AFL-style stage: one seed pick serves up to K consecutive execs.

    pick + score ──> begin(seed, perf_score)       exec 1
                     resume(live) -> seed          exec 2 .. k
                     resume(live) -> None          next pick

The main loop picked and scored a seed on every exec. With ``--stage-execs
K`` the pick is reused for ``k = clamp(K * perf_score / 100, 1, K)`` execs,
so better-scored seeds get longer stages (AFL's perf_score sizes havoc the
same way). K = 1 keeps one pick per exec.

``StageHold`` keeps the round setup that the stage's execs share::

    begin()  epoch 7 ──► mutate: build op list, draw dictionary indices
    resume() epoch 7 ──► mutate: reuse both
    begin()  epoch 8 ──► mutate: rebuild the op list
"""

from __future__ import annotations

from collections.abc import Callable, Container, Sequence

# AFL's neutral perf_score: a seed scored 100 gets the full stage.
PERF_NEUTRAL = 100.0


class SeedStage:
    """The current stage: its seed and the execs it still has."""

    def __init__(self, execs: int):
        if execs < 1:
            raise ValueError(f"stage execs must be >= 1, got {execs}")
        self._max = execs
        self._seed: bytes | None = None
        self._left = 0
        # Stages begun so far; names the current one for StageHold.
        self.epoch = 0

    def begin(self, seed: bytes, perf_score: float) -> None:
        """Start a stage on a fresh pick; this exec is its first."""
        k = round(self._max * perf_score / PERF_NEUTRAL)
        self._seed = seed
        self.epoch += 1
        self._left = min(self._max, max(1, k)) - 1

    def resume(self, live: Container[bytes]) -> bytes | None:
        """The stage's seed for this exec, or None when a pick is due.

        A seed no longer in *live* (pruned, minimized away) ends the stage.
        """
        if self._left <= 0 or self._seed not in live:
            self._left = 0
            return None

        self._left -= 1
        return self._seed


class StageHold:
    """Mutation setup shared by the execs of one stage.

    A gate that flips mid-stage (cmplog colors the seed, a token arrives)
    reaches the op list at the next stage, so at most K - 1 execs late.
    """

    def __init__(self, stage: SeedStage):
        self._stage = stage
        self._epoch = -1
        self._data: bytes | None = None
        self._ops: list[str] = []
        self._pool: Sequence[bytes | str] | None = None
        self._pool_len = 0

    def ops(self, data: bytes, build: Callable[[], list[str]]) -> list[str]:
        """The stage's op list for *data*; *build* runs on a new stage or input."""
        if self._epoch != self._stage.epoch or data is not self._data:
            self._ops = build()
            self._epoch, self._data = self._stage.epoch, data
        return self._ops.copy()

    def drew(self, pool: Sequence[bytes | str]) -> None:
        """Note that indices into *pool* were just drawn."""
        self._pool, self._pool_len = pool, len(pool)

    def draws_ok(self, pool: Sequence[bytes | str], left: int, need: int) -> bool:
        """True when *left* unused indices cover *need* and still fit *pool*.

        The draws are independent, so they may outlive a stage; a replaced or
        resized pool invalidates them.
        """
        return left >= need and pool is self._pool and len(pool) == self._pool_len
