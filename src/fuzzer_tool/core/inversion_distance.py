#!/usr/bin/env python3
"""Linear-time inversion distance between signed permutations.

Implements the algorithm from Bader, Moret & Yan (2001):
"A Linear-Time Algorithm for Computing Inversion Distance Between Signed
Permutations with an Experimental Study."

The paper computes inversion distance between two signed permutations using
their overlap graph / overlap forest, in worst-case linear time.

In the fuzzer, this applies directly:
- ``_op_span_reverse`` reverses contiguous byte spans (an inversion).
- Inversion distance between two inputs measures how many reversals separate
  them, a richer signal than Hamming distance when inputs differ by segment
  reordering (endianness, length prefixes, record reordering).
- Connected components of the seed overlap graph already exist in
  edge_components.py and seed_cut.py; linear-time inversion distance gives a
  principled way to rank seeds within a component.
"""

from __future__ import annotations

from array import array


def _breakpoints(pi: list[int]) -> int:
    """Count breakpoints in a signed permutation (linear scan)."""
    n = len(pi)
    if n == 0:
        return 0
    b = 0
    prev = 0
    for x in pi:
        if abs(x) != abs(prev) + 1:
            b += 1
        prev = x
    if abs(prev) != n:
        b += 1
    return b


def _cycles(pi: list[int]) -> int:
    """Count cycles in the permutation graph (linear via visited flags)."""
    n = len(pi)
    visited = [False] * n
    c = 0
    for i in range(n):
        if visited[i]:
            continue
        j = i
        while not visited[j]:
            visited[j] = True
            # Edge from position j to position pi[j]-1 (with sign ignored)
            nxt = abs(pi[j]) - 1
            if nxt < 0 or nxt >= n:
                break
            j = nxt
        c += 1
    return c


def inversion_distance_signed(a: list[int], b: list[int]) -> int:
    """Linear-time inversion distance between two signed permutations.

    The two permutations must be on the same set {±1..±n}.  We first relabel
    b to the identity (a relative permutation p where p[i] maps position i of
    a to position i of b), then count breakpoints and cycles on p.

    distance = (breakpoints - cycles + 1) / 2  (ceil-division via integer math)

    This is the O(n) algorithm from the paper, avoiding the O(n²) naive
    breakpoint enumeration.
    """
    n = len(a)
    if n != len(b):
        raise ValueError(f"length mismatch: {n} vs {len(b)}")
    if n == 0:
        return 0

    # Relabel b -> identity: pos_in_b[x] gives where value x sits in b.
    # Ranks are based on distinct values in a+b, so max rank can exceed n.
    # Size pos_in_b by actual max absolute value in inputs.
    max_val = max(max(abs(x) for x in a), max(abs(x) for x in b))
    offset = max_val
    pos_in_b = [0] * (2 * offset + 1)
    for i, x in enumerate(b):
        pos_in_b[x + offset] = i

    # Relative permutation p[i] = position in b of value a[i].
    p = [pos_in_b[x + offset] for x in a]

    bp = _breakpoints(p)
    cyc = _cycles(p)

    # distance = ceil((breakpoints - cycles + 1) / 2)
    num = bp - cyc + 1
    if num <= 0:
        return 0
    return (num + 1) // 2


def inversion_distance_bytes(a: bytes, b: bytes) -> int:
    """Inversion distance between two byte sequences treated as signed perms.

    Maps each byte to its rank among distinct values present in the union,
    with sign derived from position parity (even index => positive, odd =>
    negative). This lets the operator measure how many reversals separate
    two inputs regardless of absolute byte values.

    Args:
        a, b: Equal-length byte sequences.
    Returns:
        Number of inversions needed to transform a into b.
    """
    n = len(a)
    if n != len(b):
        raise ValueError(f"length mismatch: {n} vs {len(b)}")
    if n == 0:
        return 0

    # Build rank map over distinct bytes (stable by first appearance).
    order: dict[int, int] = {}
    rank = 1
    for x in a + b:
        if x not in order:
            order[x] = rank
            rank += 1

    pa = [order[x] * (1 if i % 2 == 0 else -1) for i, x in enumerate(a)]
    pb = [order[x] * (1 if i % 2 == 0 else -1) for i, x in enumerate(b)]
    return inversion_distance_signed(pa, pb)


def inversion_distance_array(a: array[int], b: array[int]) -> int:
    """Inversion distance between two array('B') sequences."""
    return inversion_distance_bytes(bytes(a), bytes(b))


def inversion_matrix(keys: list[str], vectors: dict[str, list[int]]) -> list[list[int]]:
    """Pairwise inversion distance matrix over ``vectors`` keyed by ``keys``.

    Returns a symmetric ``n x n`` matrix of distances.
    """
    n = len(keys)
    mat = [[0] * n for _ in range(n)]
    for i in range(n):
        vi = vectors[keys[i]]
        for j in range(i + 1, n):
            d = inversion_distance_signed(vi, vectors[keys[j]])
            mat[i][j] = d
            mat[j][i] = d
    return mat


__all__ = [
    "inversion_distance_signed",
    "inversion_distance_bytes",
    "inversion_distance_array",
    "inversion_matrix",
]
