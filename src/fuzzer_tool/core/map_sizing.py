"""Coverage-map sizing tiers from the host data-cache hierarchy.

The shim stores 8 bytes per edge, so a table of N entries is 8N bytes.
This module turns the host's L2/L3 data-cache sizes into size caps and
picks the smallest power-of-two table that fits, preferring the L2 tier
when the ask fits there and the L3 tier otherwise. An automatic choice
never falls through to the DRAM tier: if the ask exceeds the last-level
cache it clamps to that cache, and only an explicit AFL_MAP_SIZE_MAX can
size above it.

See docs/afl_shim_cpu_cache_analysis.md §5.1.

The mapping is a sizing heuristic, not a performance claim: the edge
table is sparsely touched, so segment size alone does not set access
cost (measured in cpu_cache.py's module docstring). What the tiers buy
is cross-host predictability -- the same edge count gets the same tier
on machines with the same cache topology, instead of silently getting
MAP_SIZE_MAX everywhere.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import NamedTuple

from fuzzer_tool.core.cpu_cache import data_cache_levels_all

log = logging.getLogger(__name__)

SYSFS_CPU = Path("/sys/devices/system/cpu")


def _cap_disabled() -> bool:
    return os.environ.get("FUZZ_NO_L2L3_MAX_CAP") == "1"


def _floor_pow2(n: int) -> int:
    """Largest power of two <= n, or 0 for n <= 0."""
    return 1 << (n.bit_length() - 1) if n > 0 else 0


def _next_pow2(n: int) -> int:
    """Smallest power of two >= n (1 for n <= 1).

    Mirrors fuzzer_tool.core.elf._next_power_of_2; duplicated here so this
    module stays importable without pulling elf (which imports this module).
    """
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class MapTiers(NamedTuple):
    """Last-level data-cache sizes visible to the fuzzer, in bytes."""

    l2_bytes: int
    l3_bytes: int
    known: bool = True

    @property
    def l2_cap(self) -> int:
        """Largest power-of-two table (entries) that fits in L2."""
        return _floor_pow2(self.l2_bytes // 8) if self.l2_bytes else 0

    @property
    def l3_cap(self) -> int:
        """Largest power-of-two table (entries) that fits in L3 (or L2).

        A host with no L3 has L2 as its last level; the cap follows that
        rather than reporting zero and forcing a DRAM-tier fallback.
        """
        bytes_ = self.l3_bytes or self.l2_bytes
        return _floor_pow2(bytes_ // 8) if bytes_ else 0


_cache_lock = threading.Lock()
_cache: MapTiers | None = None


def read_map_tiers(root: Path | str | None = None) -> MapTiers:
    """Read L2/L3 data-cache sizes from sysfs.

    ``root`` is the sysfs CPU directory (``/sys/devices/system/cpu`` by
    default), containing ``cpu*/cache/index*``. Passing a test tree keeps
    the check host-independent; the default is the real machine.

    Returns a MapTiers with known=False when no L2/L3 data cache is
    visible. Unknown is not zero: callers must not treat it as "no cache".
    """
    base = Path(root) if root is not None else SYSFS_CPU
    levels = data_cache_levels_all(root=base)
    l2 = next((lvl.size_bytes for lvl in levels if lvl.level == 2), 0)
    l3 = next((lvl.size_bytes for lvl in levels if lvl.level == 3), 0)
    if not (l2 or l3):
        log.debug("no L2/L3 data caches under %s; map tiers unknown", base)
        return MapTiers(l2_bytes=0, l3_bytes=0, known=False)
    return MapTiers(l2_bytes=l2, l3_bytes=l3, known=True)


def cached_map_tiers() -> MapTiers:
    """The process-wide tier reading, read once."""
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = read_map_tiers()
        return _cache


def reset_cache() -> None:
    """Drop the cached tiers (tests, CPU hotplug)."""
    global _cache
    with _cache_lock:
        _cache = None


def map_cap(
    tiers: MapTiers,
    default_max: int,
    override: int | None = None,
) -> int:
    """The hard cap for map sizing, in entries.

    An explicit AFL_MAP_SIZE_MAX is honored even above L3 -- the operator
    asked for it and accepted the reset cost -- but it is warned about.
    Without an override the cap is min(default_max, L3 tier), so sizing
    never silently lands in the DRAM tier. Unreadable geometry falls back
    to default_max with a warning, not silently.
    """
    if override is not None:
        if tiers.known and override > tiers.l3_cap and not _cap_disabled():
            log.warning(
                "AFL_MAP_SIZE_MAX=%d exceeds the L3 tier (%d entries); "
                "honoring the explicit override -- the map will not fit L3",
                override,
                tiers.l3_cap,
            )
        return override
    if _cap_disabled():
        return default_max
    if not tiers.known:
        log.warning(
            "cache geometry unreadable; map cap falls back to %d without "
            "an L3 clamp (set AFL_MAP_SIZE_MAX to be explicit)",
            default_max,
        )
        return default_max
    return min(default_max, tiers.l3_cap)


def select_size(
    n: int,
    tiers: MapTiers,
    cap: int,
    floor: int = 0,
) -> tuple[int, str]:
    """Choose a power-of-two table size and name the tier it landed in.

    ``n`` is the number of edges the table must hold (already
    headroom-adjusted by the caller). The result never exceeds ``cap`` and
    never silently falls into the DRAM tier when geometry is known: an ask
    above the last-level cache clamps to it instead.
    """
    if not tiers.known:
        size = min(cap, max(floor, _next_pow2(n)))
        return size, "default"

    l2_cap = tiers.l2_cap
    l3_cap = cap if _cap_disabled() else tiers.l3_cap
    size = _next_pow2(max(floor, n))

    # Effective ceiling: the L3 tier or the caller's cap, whichever is
    # tighter. An automatic pick never crosses that ceiling.
    if size > min(cap, l3_cap):
        if cap < l3_cap:
            return cap, "cap"
        return l3_cap, "L3-clamped"
    if size > l2_cap:
        return size, "L3"
    return size, "L2"
