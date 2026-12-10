"""Tests for core/inversion_distance.py — signed reversal (inversion) distance.

Oracle: breadth-first search over every signed reversal, exact for small n
and independent of the Hannenhalli-Pevzner formula under test.
"""

from __future__ import annotations

import itertools
from array import array
from collections import deque

import pytest

from fuzzer_tool.core.inversion_distance import (
    inversion_distance_array,
    inversion_distance_bytes,
    inversion_distance_signed,
    inversion_matrix,
)

# n = 5 is 3840 signed permutations: the whole space, BFS in well under 1 s.
ORACLE_MAX_N = 5


def _reversals(p: tuple[int, ...]):
    """Every permutation one signed reversal away from *p*."""
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n + 1):
            yield p[:i] + tuple(-x for x in reversed(p[i:j])) + p[j:]


def _bfs(start: tuple[int, ...]) -> dict[tuple[int, ...], int]:
    """Reversal distance from *start* to every signed permutation of its values."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for q in _reversals(p):
            if q not in dist:
                dist[q] = dist[p] + 1
                queue.append(q)
    return dist


def _signed_perms(n: int):
    for perm in itertools.permutations(range(1, n + 1)):
        for signs in itertools.product((1, -1), repeat=n):
            yield tuple(x * s for x, s in zip(perm, signs, strict=True))


# ── oracle control (Hard Rule 46) ─────────────────────────────────────


def test_oracle_control_is_symmetric():
    # Reversals are involutions: d(a, b) == d(b, a) under the oracle itself.
    ident = (1, 2, 3, 4)
    from_ident = _bfs(ident)
    for p in [(2, 1, 3, 4), (-4, 3, -2, 1), (1, -2, 3, -4)]:
        assert _bfs(p)[ident] == from_ident[p]


# ── exactness ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("n", range(1, ORACLE_MAX_N + 1))
def test_matches_bfs_to_identity(n):
    ident = tuple(range(1, n + 1))
    oracle = _bfs(ident)
    assert len(oracle) == len(list(_signed_perms(n)))  # control: BFS reached every state
    wrong = [p for p, d in oracle.items() if inversion_distance_signed(list(p), list(ident)) != d]
    assert wrong == []


def test_matches_bfs_against_non_identity_target():
    # Relabelling: the target need not be the identity.
    target = (3, -1, 4, -2)
    oracle = _bfs(target)
    for p, d in oracle.items():
        assert inversion_distance_signed(list(p), list(target)) == d


def test_regression_signs_are_not_dropped():
    # Old code mapped values to positions, discarding signs: this gave 0.
    assert inversion_distance_signed([1, 2, 3, -4], [1, 2, 3, 4]) == 1
    assert inversion_distance_signed([-1], [1]) == 1


def test_regression_identity_is_zero():
    # Old code mixed 0- and 1-based labels: [1] vs [1] gave 1.
    assert inversion_distance_signed([1], [1]) == 0


def test_hurdle_counts():
    # Falsification: n + 1 - cycles alone (no hurdle term) gives 2 here.
    assert inversion_distance_signed([2, 1], [1, 2]) == 3


def test_any_distinct_nonzero_labels():
    # Labels are ranked by absolute value: {10, 20, 30} behaves like {1, 2, 3}.
    assert inversion_distance_signed([10, -30, 20], [10, 20, 30]) == inversion_distance_signed(
        [1, -3, 2], [1, 2, 3]
    )


def test_long_input_runs():
    n = 20000
    a = [-(n - i) for i in range(n)]  # full signed reversal of the identity
    assert inversion_distance_signed(a, list(range(1, n + 1))) == 1


def test_inversion_distance_identity() -> None:
    """Distance between identical permutations is zero."""
    for p in ([1, 2, 3, 4], [-3, 1, -2], [5]):
        assert inversion_distance_signed(p, p) == 0
    assert inversion_distance_bytes(b"\x01\x02\x03\x04", b"\x01\x02\x03\x04") == 0


def test_inversion_distance_single_swap() -> None:
    """Signed: swapping 3 and 4 is reverse(4 3) -> (-3 -4), then flip each."""
    assert inversion_distance_signed([1, 2, 4, 3], [1, 2, 3, 4]) == 3
    assert inversion_distance_bytes(b"\x01\x02\x04\x03", b"\x01\x02\x03\x04") == 3


def test_inversion_distance_two_inversions() -> None:
    expected = _bfs((1, 2, 3, 4))[(1, 4, 3, 2)]
    assert inversion_distance_signed([1, 4, 3, 2], [1, 2, 3, 4]) == expected


def test_inversion_distance_signed_permutations() -> None:
    """Four sign flips, one reversal each."""
    expected = _bfs((-1, 2, -3, 4))[(1, -2, 3, -4)]
    assert inversion_distance_signed([1, -2, 3, -4], [-1, 2, -3, 4]) == expected == 4


def test_inversion_distance_max() -> None:
    """Hannenhalli-Pevzner bound d <= n + 1, here on the unsigned reversal."""
    for n in range(2, ORACLE_MAX_N + 1):
        a, b = list(range(n, 0, -1)), list(range(1, n + 1))
        d = inversion_distance_signed(a, b)
        assert d <= n + 1
        assert d == _bfs(tuple(b))[tuple(a)]


def test_inversion_distance_symmetry() -> None:
    """Distance is symmetric: d(a,b) == d(b,a)."""
    a = [1, -2, 3, -4, 5]
    b = [-1, 2, -3, 4, -5]
    assert inversion_distance_signed(a, b) == inversion_distance_signed(b, a)
    x, y = b"\x01\x02\x03\x04\x05", b"\x05\x04\x03\x02\x01"
    assert inversion_distance_bytes(x, y) == inversion_distance_bytes(y, x)


# ── input validation (adversarial) ────────────────────────────────────


def test_inversion_distance_empty() -> None:
    """Empty permutations have distance 0."""
    assert inversion_distance_signed([], []) == 0
    assert inversion_distance_bytes(b"", b"") == 0


def test_inversion_distance_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        inversion_distance_signed([1, 2], [1, 2, 3])


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1, 1], [1, 2]),  # repeated value
        ([1, -1], [1, 2]),  # repeated absolute value
        ([1, 3], [1, 2]),  # different value sets
        ([0, 1], [0, 1]),  # zero has no sign
    ],
)
def test_non_permutation_raises(a, b):
    with pytest.raises(ValueError):
        inversion_distance_signed(a, b)


def test_inversion_distance_bytes_mismatch() -> None:
    """Different byte lengths, or repeated bytes, raise ValueError."""
    with pytest.raises(ValueError):
        inversion_distance_bytes(b"\x01\x02", b"\x01\x02\x03")
    with pytest.raises(ValueError):
        inversion_distance_bytes(b"\x01\x01", b"\x01\x01")


# ── wrappers ──────────────────────────────────────────────────────────


def test_bytes_are_unsigned_positive_elements():
    assert inversion_distance_bytes(b"abc", b"cba") == inversion_distance_signed(
        [1, 2, 3], [3, 2, 1]
    )
    assert inversion_distance_bytes(b"\x00\x01", b"\x00\x01") == 0  # byte 0 is a valid element


def test_inversion_distance_array() -> None:
    """array('B') input works the same as bytes."""
    a, b = array("B", [1, 2, 3, 4]), array("B", [1, 4, 3, 2])
    assert inversion_distance_array(a, b) == inversion_distance_bytes(bytes(a), bytes(b))


def test_matrix_is_symmetric_and_exact():
    vecs = {"a": [1, 2, 3], "b": [-3, -2, -1], "c": [2, 1, 3]}
    keys = ["a", "b", "c"]
    mat = inversion_matrix(keys, vecs)
    oracle = _bfs((1, 2, 3))
    assert mat[0][1] == mat[1][0] == oracle[(-3, -2, -1)] == 1
    assert mat[0][2] == oracle[(2, 1, 3)]
    assert all(mat[i][i] == 0 for i in range(3))
