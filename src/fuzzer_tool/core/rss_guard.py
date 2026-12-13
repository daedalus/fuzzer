"""RSS guard for the fuzzer's own process (--max-rss-mb).

In-process targets and the fuzzer's caches share one address space, so
--rss-limit-mb (spawned targets only) cannot stop them; the kernel OOM
killer does, and drops the campaign with it.  The guard escalates:

    RSS < soft            OK
    soft <= RSS           cheap relief (gc, malloc_trim)
    still >= soft         costly relief (corpus prune), rate limited
    still >= hard         STOP: caller persists state and exits cleanly

           0        soft (85%)      hard (cap)
    RSS ---|-----------|---------------|------>
            OK          RELIEVE         STOP (after relief)
"""

from collections.abc import Callable
from enum import Enum

_BYTES_PER_MB = 1 << 20

# Relief starts here, leaving headroom for one more allocation burst.
SOFT_FRACTION = 0.85

# Guard checks between costly reliefs: pruning an already-minimal corpus
# every check would thrash it without freeing anything.
COSTLY_COOLDOWN_CHECKS = 50


class RssAction(Enum):
    OK = "ok"
    RELIEVE = "relieve"
    STOP = "stop"


class RssGuard:
    """Escalating RSS cap; one ``step`` per periodic check."""

    def __init__(self, limit_mb: int) -> None:
        if limit_mb <= 0:
            raise ValueError(f"RSS limit must be positive, got {limit_mb}")
        self._hard = limit_mb * _BYTES_PER_MB
        self._soft = int(self._hard * SOFT_FRACTION)
        self._cooldown = 0

    def step(
        self,
        rss_now: Callable[[], int],
        cheap: Callable[[], None],
        costly: Callable[[], None],
    ) -> RssAction:
        """Check RSS (bytes), relieving pressure as needed.

        Args:
            rss_now: current resident set size in bytes, re-read after relief.
            cheap: release memory at no corpus cost (gc, malloc_trim).
            costly: shrink the corpus; run at most once per cooldown window.
        """
        self._cooldown = max(0, self._cooldown - 1)
        if rss_now() < self._soft:
            return RssAction.OK

        cheap()
        rss = rss_now()
        if rss < self._soft:
            return RssAction.RELIEVE

        if self._cooldown == 0:
            costly()
            self._cooldown = COSTLY_COOLDOWN_CHECKS
            rss = rss_now()
        if rss >= self._hard:
            return RssAction.STOP
        return RssAction.RELIEVE
