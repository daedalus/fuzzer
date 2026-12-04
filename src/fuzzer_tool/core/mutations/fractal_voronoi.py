"""Fractal Jittered Voronoi spatial meta-mutation operator.

Partitions the input buffer using a fractal jittered Voronoi diagram
(Boris the Brave, 2026) and applies different sub-operators to each
cell. Boundary bytes (the "coastlines" between cells) get blended
mutations that often trigger parser state-machine transitions.

This is a class-based mutator implementing the ``MutatorBase`` interface
so it can self-register with ``REGISTRY.register_mutator()``.

Algorithm reference:
    https://www.boristhebrave.com/2026/08/29/fractal-jittered-voronoi-partitions/
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from functools import lru_cache

from fuzzer_tool.core.lru import LRUCache
from fuzzer_tool.core.mutator_interface import Availability, MutationContext, MutatorBase

# Geometry helpers are pure functions of (layer, cell): the jittered
# Voronoi grid is deterministic and reads no instance state, so they are
# cached at module scope. A method-level lru_cache would key on self and
# keep every mutator that ever ran alive (B019).


def _hash2(layer: int, cell: tuple[int, int]) -> tuple[float, float]:
    """Deterministic PRNG for a cell — two floats in [0, 1)."""
    h = hashlib.sha256(f"{layer}:{cell[0]}:{cell[1]}".encode()).digest()
    return (h[0] / 256.0, h[1] / 256.0)


@lru_cache(maxsize=4096)
def _site(layer: int, cell: tuple[int, int]) -> tuple[float, float]:
    """Return the site belonging to an integer grid cell (x, y)."""
    s = 2.0 ** (-layer)
    ox, oy = _hash2(layer, cell)
    return (s * (cell[0] + ox), s * (cell[1] + oy))


@lru_cache(maxsize=4096)
def _nearest_site(
    layer: int, p: tuple[float, float]
) -> tuple[tuple[int, int], tuple[float, float]]:
    """Find the layer-i site nearest to point p.

    The 5×5 neighbourhood is the safe bound for a jittered Voronoi
    grid, but the winner is almost always inside the 3×3 core. For
    non-negative *p* the cell index below is a true floor, so *p* lies
    in ``[s*cx, s*(cx+1))``; a site two cells out then sits at
    L-infinity distance strictly greater than ``s``, and can only beat
    the 3×3 winner when that winner is itself farther than ``s``.
    Testing the core first and expanding to the outer ring only under
    that condition returns the same site the full sweep would, while
    cutting the common case from 25 site lookups to 9.

    The bound depends on the floor property, and ``int()`` truncates
    toward zero, so it does not hold for negative coordinates — those
    take the full sweep unconditionally. ``mutate`` only ever passes
    points in ``[0, 1)``; the negative case arises inside ``_root``,
    where a parent site can sit at a negative coordinate. Measured
    over 200k random probes in ``[0, 1)``: the ring is examined 0.021%
    of the time and the core never disagreed with the full sweep.
    """
    s = 2.0 ** (-layer)
    cx = int(p[0] / s)
    cy = int(p[1] / s)
    px, py = p
    site = _site

    best_cell: tuple[int, int] | None = None
    best_site: tuple[float, float] | None = None
    best_distance = float("inf")

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cell = (cx + dx, cy + dy)
            q = site(layer, cell)
            d = (px - q[0]) ** 2 + (py - q[1]) ** 2
            if d < best_distance:
                best_distance = d
                best_cell = cell
                best_site = q

    if best_distance > s * s or px < 0.0 or py < 0.0:
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                if -2 < dx < 2 and -2 < dy < 2:
                    continue  # already covered by the 3×3 core
                cell = (cx + dx, cy + dy)
                q = site(layer, cell)
                d = (px - q[0]) ** 2 + (py - q[1]) ** 2
                if d < best_distance:
                    best_distance = d
                    best_cell = cell
                    best_site = q

    # best_cell is never None because the loop always runs at least once
    return best_cell, best_site  # type: ignore[return-value]


@lru_cache(maxsize=4096)
def _root(depth: int, cell: tuple[int, int]) -> tuple[int, int]:
    """Trace parent chain up to layer 0."""
    while depth > 0:
        p = _site(depth, cell)
        cell, _ = _nearest_site(depth - 1, p)
        depth -= 1
    return cell


# Default per-cell sub-operators: single-byte bijections, so every cell keeps
# the buffer length and no byte value is unreachable. Registered instance only;
# a bare FractalVoronoiMutator() keeps the XOR fallback for standalone use.
def _invert(b: bytes) -> bytes:
    return bytes([b[0] ^ 0xFF])


def _increment(b: bytes) -> bytes:
    return bytes([(b[0] + 1) & 0xFF])


def _decrement(b: bytes) -> bytes:
    return bytes([(b[0] - 1) & 0xFF])


def _swap_nibbles(b: bytes) -> bytes:
    return bytes([((b[0] << 4) | (b[0] >> 4)) & 0xFF])


def _flip_msb(b: bytes) -> bytes:
    return bytes([b[0] ^ 0x80])


def _rotate_left(b: bytes) -> bytes:
    return bytes([((b[0] << 1) | (b[0] >> 7)) & 0xFF])


DEFAULT_CELL_OPS: tuple[Callable[[bytes], bytes], ...] = (
    _invert,
    _increment,
    _decrement,
    _swap_nibbles,
    _flip_msb,
    _rotate_left,
)

#: Per-call salt range: mixed into every hash-driven choice so a re-picked
#: seed yields a different mutant. Salt 0 reproduces the unsalted output.
_SALT_MAX = 0xFFFFFFFF


class FractalVoronoiMutator(MutatorBase):
    """Spatial meta-operator using fractal jittered Voronoi partitions.

    The input buffer is mapped to a 2D grid and partitioned into cells
    via a multi-layer Voronoi hierarchy. Each cell is assigned a
    sub-operator deterministically from its root hash XOR a per-call salt
    (0 when ``rng`` is None, so a call without an RNG is reproducible). Boundary bytes
    between cells receive blended mutations.

    Args:
        max_depth: Number of fractal layers (default 4). Higher values
            produce finer, more wrinkled boundaries.
        cell_ops: List of callable sub-operators. If None, the mutator
            falls back to simple byte XOR (useful for standalone testing).
    """

    availability = Availability.INPUT  # is_available reads only the input

    name = "fractal_voronoi"
    category = "structural"

    def __init__(
        self,
        max_depth: int = 4,
        cell_ops: list[Callable[[bytes], bytes]] | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        self.max_depth = max_depth
        self.cell_ops = cell_ops or []
        # Per-instance geometry caches. These are plain dicts rather than
        # lru_cache-decorated methods so they are bounded explicitly and
        # released with the instance -- a method-level lru_cache keys on
        # self and would keep every mutator that ever ran alive.
        self._boundary_cache: dict[tuple[int, tuple[int, int]], bool] = {}
        self._root_hash_cache: dict[tuple[int, int], int] = {}
        self._plan_cache: LRUCache = LRUCache(self._PLAN_CACHE_MAX)

    # ------------------------------------------------------------------
    # Voronoi geometry (deterministic, cached)
    # ------------------------------------------------------------------

    def _site(self, layer: int, cell: tuple[int, int]) -> tuple[float, float]:
        """Return the site belonging to an integer grid cell (x, y)."""
        return _site(layer, cell)

    def _nearest_site(
        self, layer: int, p: tuple[float, float]
    ) -> tuple[tuple[int, int], tuple[float, float]]:
        """Find the layer-i site nearest to point p."""
        return _nearest_site(layer, p)

    def _root(self, depth: int, cell: tuple[int, int]) -> tuple[int, int]:
        """Trace parent chain up to layer 0."""
        return _root(depth, cell)

    def _boundary_cell(self, depth: int, cell: tuple[int, int]) -> bool:
        """Whether *cell* touches a cell with a different root.

        The boundary test never looks at the point, only at the cell the
        point falls in, so it is cacheable on the cell. Every point inside
        a cell shares one answer.
        """
        key = (depth, cell)
        cached = self._boundary_cache.get(key)
        if cached is not None:
            return cached
        root = self._root(depth, cell)
        answer = False
        for dx, dy in (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ):
            if self._root(depth, (cell[0] + dx, cell[1] + dy)) != root:
                answer = True
                break
        self._boundary_cache[key] = answer
        return answer

    def _is_boundary(self, depth: int, px: float, py: float) -> bool:
        """Check if point (px, py) lies on a fractal boundary at given depth."""
        cell, _ = self._nearest_site(depth, (px, py))
        return self._boundary_cell(depth, cell)

    def _root_hash(self, root: tuple[int, int]) -> int:
        """Digest of a root cell.

        Cached on the root rather than recomputed per byte: a buffer of a
        few hundred bytes typically resolves to a handful of distinct
        roots, so this collapses one SHA-256 plus a 256-bit int parse per
        byte down to one per root.
        """
        cached = self._root_hash_cache.get(root)
        if cached is None:
            cached = int(hashlib.sha256(f"root:{root}".encode()).hexdigest(), 16)
            self._root_hash_cache[root] = cached
        return cached

    #: Distinct input lengths whose plans are kept. Small on purpose: a
    #: plan is one entry per byte, so a handful of long inputs is already
    #: megabytes.
    _PLAN_CACHE_MAX = 16

    def _plan(
        self, side: int, n: int
    ) -> tuple[tuple[int, bool, tuple[int, int], float, float], ...]:
        """Per-index ``(root_hash, on_boundary, root, px, py)``.

        The partition is a property of the grid geometry alone — it is a
        function of ``side`` and ``max_depth`` and never reads the buffer.
        Computing it per byte per call was the whole cost of the operator
        (measured ~23 us/byte, so 380 ms for a single 16 KiB mutation);
        computing it once per distinct input length makes repeat calls
        arithmetic.
        """
        key = (side, n, self.max_depth)
        cached = self._plan_cache.get(key)
        if cached is not None:
            return cached
        plan = []
        for idx in range(n):
            y, x = divmod(idx, side)
            px = (x + 0.5) / side
            py = (y + 0.5) / side
            cell, _ = self._nearest_site(self.max_depth, (px, py))
            root = self._root(self.max_depth, cell)
            plan.append(
                (
                    self._root_hash(root),
                    self._boundary_cell(self.max_depth, cell),
                    root,
                    px,
                    py,
                )
            )
        result = tuple(plan)
        self._plan_cache[key] = result
        return result

    # ------------------------------------------------------------------
    # MutatorBase contract
    # ------------------------------------------------------------------

    def is_available(self, context: MutationContext, data: bytes) -> bool:
        """Always available — no external dependencies."""
        return True

    def mutate(
        self,
        data: bytes,
        rng,
        max_len: int = 0,
        *,
        context: MutationContext | None = None,
        **ctx,
    ) -> bytes | None:
        """Apply fractal Voronoi spatial mutation.

        Returns ``None`` for inputs too small to partition meaningfully.
        Returns a new ``bytes`` object (never mutates in place).
        """
        if len(data) < 16:
            return None

        # Salt every hash-driven choice (op, byte gate, XOR value, boundary
        # jitter); geometry stays cached. rng=None keeps the legacy output.
        salt = rng.randint(0, _SALT_MAX) if rng is not None else 0

        # Map 1D buffer to roughly-square 2D grid
        n = len(data)
        side = max(1, int(math.sqrt(n)))
        out = bytearray(data)
        cell_ops = self.cell_ops
        n_ops = len(cell_ops)

        for idx, (root_hash, on_boundary, root, px, py) in enumerate(self._plan(side, n)):
            root_hash ^= salt
            if n_ops:
                # Select sub-operator deterministically
                op = cell_ops[root_hash % n_ops]

                # Apply operator stochastically based on hash — not every
                # byte every time, to avoid over-mutation
                if (root_hash + idx) % 7 == 0:
                    # For simplicity in the meta-operator, we apply a
                    # lightweight transformation. A full integration would
                    # pass a sub-region to the sub-operator.
                    mutated_byte = op(bytes([data[idx]]))
                    if mutated_byte and len(mutated_byte) == 1:
                        out[idx] = mutated_byte[0]
            else:
                # Fallback: simple XOR when no sub-operators configured
                if (root_hash + idx) % 5 == 0:
                    out[idx] ^= root_hash & 0xFF

            # Boundary bonus: if on a fractal coastline, add extra jitter
            if on_boundary:
                boundary_hash = salt ^ int(
                    hashlib.sha256(f"boundary:{root}:{px:.6f}:{py:.6f}".encode()).hexdigest(),
                    16,
                )
                if (boundary_hash + idx) % 3 == 0:
                    out[idx] ^= (boundary_hash >> 8) & 0xFF

        result = bytes(out)
        if max_len and len(result) > max_len:
            result = result[:max_len]
        return result


# ------------------------------------------------------------------
# Self-registration on module import
# ------------------------------------------------------------------


def _register() -> None:
    from fuzzer_tool.core.operator_registry import REGISTRY

    m = FractalVoronoiMutator(cell_ops=list(DEFAULT_CELL_OPS))
    if m.name not in REGISTRY.names():
        REGISTRY.register_mutator(m)


_register()
