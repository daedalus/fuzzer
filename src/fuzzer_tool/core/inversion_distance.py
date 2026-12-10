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

# Hannenhalli-Pevzner over the breakpoint graph of the framed permutation
# 0, p, n + 1, each element x unfolded to two points (2x-1, 2x), or
# (2|x|, 2|x|-1) when negative: 2n + 2 points, n + 1 gray edges.
#
#   d = n + 1 - cycles + hurdles + fortress
#
# Overlap components come from one stack scan (Bader, Moret & Yan 2001,
# Figure 2), so the whole distance is O(n). Ported from daedalus/quadfix
# `revdist_stack` (library.toml), checked there against an O(n^2)
# overlap-graph version and a TLA+ model. No signed permutation with n <= 6
# has a fortress, so exhaustive tests never reach that term.

_FORTRESS_MIN_HURDLES = 3


def _relabel(a: list[int], b: list[int]) -> list[int]:
    """*a* as a signed permutation of 1..n with *b* mapped to the identity.

    Example: a = [3, -1], b = [-1, 3] gives [2, 1]: 3 sits at slot 2 of b,
    and -1 against -1 is positive.
    """
    n = len(a)
    if n != len(b):
        raise ValueError(f"length mismatch: {n} vs {len(b)}")

    slot = {abs(x): (j + 1) * (1 if x > 0 else -1) for j, x in enumerate(b)}
    if 0 in slot or len(slot) != n:
        raise ValueError("b is not a signed permutation (zero or repeated |value|)")

    p = [slot.get(abs(x), 0) * (1 if x > 0 else -1) for x in a]
    if 0 in p or len({abs(x) for x in p}) != n:
        raise ValueError("a is not a signed permutation of b's values")
    return p


def _unfold(p: list[int]) -> tuple[list[int], list[int], list[int], list[int]]:
    """Framed point sequence, point -> index, and each gray edge's span."""
    n = len(p)
    seq = [0]
    for x in p:
        seq += [2 * x - 1, 2 * x] if x > 0 else [-2 * x, -2 * x - 1]
    seq.append(2 * n + 1)

    pos = [0] * len(seq)
    for i, v in enumerate(seq):
        pos[v] = i

    lo = [min(pos[2 * k], pos[2 * k + 1]) for k in range(n + 1)]
    hi = [max(pos[2 * k], pos[2 * k + 1]) for k in range(n + 1)]
    return seq, pos, lo, hi


def _cycle_count(seq: list[int], pos: list[int]) -> int:
    """Alternating cycles: black edge (q, q^1), then gray edge to its partner."""
    seen = [False] * (len(seq) // 2)
    cycles = 0
    for k in range(len(seen)):
        if seen[k]:
            continue
        cycles += 1
        q = 2 * k
        while not seen[q // 2]:
            seen[q // 2] = True
            q = pos[seq[q ^ 1] ^ 1]
    return cycles


def _components(seq: list[int], lo: list[int], hi: list[int]) -> list[int]:
    """Overlap component of each gray edge, named by its leftmost edge."""
    parent: dict[int, int] = {}
    stack: list[list[int]] = []
    for i in range(len(seq)):
        k = seq[i] // 2
        b = lo[k]
        if i == b:
            stack.append([b, hi[k]])

        # Edges opened right of b and still open overlap edge k: merge them.
        end = hi[k]
        while stack[-1][0] > b:
            top = stack.pop()
            end = max(end, top[1])
            parent[top[0]] = b
        stack[-1][1] = max(stack[-1][1], end)
        if i == stack[-1][1]:
            stack.pop()

    root = list(range(len(seq)))
    for i in range(len(seq)):  # parent[i] < i: one forward pass resolves roots
        root[i] = root[parent[i]] if i in parent else i
    return [seq[root[lo[k]]] // 2 for k in range(len(lo))]


def _unoriented_ring(seq: list[int], lo: list[int], hi: list[int]) -> list[int]:
    """Unoriented non-trivial components in circular order, runs collapsed.

    Example: points owned by components A A B A C C read as [A, B, A, C].
    """
    comp = _components(seq, lo, hi)
    oriented = [False] * len(lo)
    size = [0] * len(lo)
    for k, c in enumerate(comp):
        size[c] += 1
        oriented[c] |= (hi[k] - lo[k]) % 2 == 0

    circ: list[int] = []
    for v in seq:
        c = comp[v // 2]
        if oriented[c] or size[c] == 1:
            continue
        if not circ or circ[-1] != c:
            circ.append(c)

    if len(circ) > 1 and circ[0] == circ[-1]:
        circ.pop()
    return circ


def _hurdle_cost(seq: list[int], lo: list[int], hi: list[int]) -> int:
    """Hurdles plus the fortress correction."""
    circ = _unoriented_ring(seq, lo, hi)
    runs: dict[int, int] = {}
    for c in circ:
        runs[c] = runs.get(c, 0) + 1

    # A hurdle occupies one run; it is super when its two neighbours are
    # one component split only by it.
    r = len(circ)
    hurdles = [i for i in range(r) if runs[circ[i]] == 1]
    supers = sum(
        1 for i in hurdles if r > 2 and circ[i - 1] == circ[(i + 1) % r] and runs[circ[i - 1]] == 2
    )
    h = len(hurdles)
    fortress = h >= _FORTRESS_MIN_HURDLES and h % 2 == 1 and supers == h
    return h + int(fortress)


def inversion_distance_signed(a: list[int], b: list[int]) -> int:
    """Fewest signed reversals turning *a* into *b*, in O(n).

    A signed reversal reverses a span and flips every sign in it. *a* and
    *b* must hold the same distinct non-zero absolute values (any labels:
    they are relabelled so *b* is the identity); ValueError otherwise.

    Example: [1, 2, 4, 3] -> [1, 2, 3, 4] is 3 (reverse "4 3" to "-3 -4",
    then flip each).
    """
    if not a and not b:
        return 0

    p = _relabel(a, b)
    seq, pos, lo, hi = _unfold(p)
    return len(p) + 1 - _cycle_count(seq, pos) + _hurdle_cost(seq, lo, hi)


def inversion_distance_bytes(a: bytes, b: bytes) -> int:
    """Signed reversal distance between two orderings of the same distinct bytes.

    Bytes are positive elements, so this is the signed distance between two
    unsigned permutations (an upper bound on the unsigned one, which is
    NP-hard). Repeated or differing bytes raise ValueError.
    """
    # +1: byte 0 would be a zero label, which has no sign.
    return inversion_distance_signed([x + 1 for x in a], [x + 1 for x in b])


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
