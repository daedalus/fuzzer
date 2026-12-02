"""Connected components of the seed Gram matrix B = A.A^T (``--edge-components``).

Seeds i, j are adjacent when they share an edge. Edges held by more than
*strip_frac* of the seeds (start-up code, libc paths) join everything, so
they are dropped first. What remains shows how many independent code
regions the corpus reaches, and how many seeds reach nothing else.

The algorithm now uses Union-Find (disjoint-set) with path compression and
union-by-rank for near-linear time connectivity detection, matching the
paper's "linear-time" claim for overlap-graph connectivity.
"""

from __future__ import annotations

import numpy as np

STRIP_FRAC = 0.1
TITLE = "Edge Components"


class _UnionFind:
    """Disjoint-set (union-find) with path compression and union by rank."""

    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        """Return the root representative of set containing x."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        """Merge sets containing x and y; keep smaller tree under larger."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)


def _incidence(edges: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Keys, and the seed index and edge id of every incidence."""
    keys = list(edges)
    sizes = np.fromiter((edges[k].size for k in keys), dtype=np.int64, count=len(keys))
    seed_idx = np.repeat(np.arange(len(keys), dtype=np.int64), sizes)
    if not sizes.sum():
        return keys, seed_idx, np.zeros(0, dtype=np.int64)
    edge_ids = np.concatenate([edges[k] for k in keys]).astype(np.int64)
    return keys, seed_idx, edge_ids


def components(
    edges: dict[str, np.ndarray], strip_frac: float = STRIP_FRAC
) -> tuple[dict[str, int], int]:
    """Component label per seed key, and the number of edges stripped.

    Uses Union-Find (disjoint-set) with path compression and union by rank
    for linear-time connected component detection on the seed-overlap graph.
    """
    if not 0.0 < strip_frac <= 1.0:
        raise ValueError("strip_frac must be in (0, 1]")

    keys, seed_idx, edge_ids = _incidence(edges)
    if not keys:
        return {}, 0

    uniq, dense, held = np.unique(edge_ids, return_inverse=True, return_counts=True)
    drop = held > strip_frac * len(keys)
    keep = ~drop[dense]

    # Build Union-Find over seed indices 0..len(keys)-1
    uf = _UnionFind(len(keys))

    # For each unique edge ID that survived stripping, find all seed indices
    # that contain it, then union them together.
    for i in range(len(uniq)):
        if not keep[i]:
            continue  # Skip edges dropped by strip_frac
        e_id = uniq[i]
        pos = np.where(edge_ids == e_id)[0]
        seed_indices = np.unique(seed_idx[pos])
        if len(seed_indices) <= 1:
            continue  # No need to union single seed
        # Union all seed indices together (they all share edge e)
        first = seed_indices[0]
        for si in seed_indices[1:]:
            uf.union(int(first), int(si))

    # Assign component labels
    labels = {}
    for s in range(len(keys)):
        lab = uf.find(s)
        labels[keys[s]] = int(lab)
    return labels, int(drop.sum())


def components_report(edges: dict[str, np.ndarray], strip_frac: float = STRIP_FRAC) -> str:
    """Report text for ``minimize -c --edge-components``."""
    lines = ["", f"--- {TITLE} (strip edges held by > {strip_frac:.0%} of seeds) ---"]
    labels, stripped = components(edges, strip_frac)
    if not labels:
        lines.append("  No seeds with edge data.")
        return "\n".join(lines)

    sizes = np.unique(np.fromiter(labels.values(), dtype=np.int64), return_counts=True)[1]
    has_edge = {k for k, e in edges.items() if e.size}
    singles = int((sizes == 1).sum())
    lines += [
        f"  {'Seeds:':<16s}{len(labels)} ({len(labels) - len(has_edge)} without edges)",
        f"  {'Stripped edges:':<16s}{stripped}",
        f"  {'Components:':<16s}{sizes.size}",
        f"  {'Largest:':<16s}{sizes.max()} seeds ({sizes.max() / len(labels):.1%})",
        f"  {'Isolated seeds:':<16s}{singles}",
    ]
    return "\n".join(lines)
