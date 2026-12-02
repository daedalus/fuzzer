"""Tests for core/inversion_distance.py — linear-time inversion distance."""

from __future__ import annotations

from fuzzer_tool.core.inversion_distance import (
    inversion_distance_array,
    inversion_distance_bytes,
    inversion_distance_signed,
)


def test_inversion_distance_identity() -> None:
    """Distance between identical permutations is zero."""
    assert inversion_distance_signed([1, 2, 3, 4], [1, 2, 3, 4]) == 0
    assert inversion_distance_bytes(b"\x01\x02\x03\x04", b"\x01\x02\x03\x04") == 0


def test_inversion_distance_single_swap() -> None:
    """One inversion of last two elements = distance 1."""
    assert inversion_distance_signed([1, 2, 3, 4], [1, 2, 4, 3]) == 1
    assert inversion_distance_bytes(b"\x01\x02\x03\x04", b"\x01\x02\x04\x03") == 1


def test_inversion_distance_two_inversions() -> None:
    """Two disjoint inversions = distance 2."""
    assert inversion_distance_signed([1, 2, 3, 4], [1, 4, 3, 2]) == 2
    assert inversion_distance_bytes(b"\x01\x02\x03\x04", b"\x01\x04\x03\x02") == 2


def test_inversion_distance_signed_permutations() -> None:
    """Handle signed permutations (negative values)."""
    d = inversion_distance_signed([1, -2, 3, -4], [-1, 2, -3, 4])
    assert d >= 0


def test_inversion_distance_empty() -> None:
    """Empty permutations have distance 0."""
    assert inversion_distance_signed([], []) == 0
    assert inversion_distance_bytes(b"", b"") == 0


def test_inversion_distance_length_mismatch() -> None:
    """Different lengths raise ValueError."""
    try:
        inversion_distance_signed([1, 2], [1, 2, 3])
    except ValueError:
        pass
    else:
        raise AssertionError("Should have raised ValueError")


def test_inversion_distance_bytes_mismatch() -> None:
    """Different byte lengths raise ValueError."""
    try:
        inversion_distance_bytes(b"\x01\x02", b"\x01\x02\x03")
    except ValueError:
        pass
    else:
        raise AssertionError("Should have raised ValueError")


def test_inversion_distance_array() -> None:
    """array('B') input works the same as bytes."""
    from array import array

    a = array("B", [1, 2, 3, 4])
    b = array("B", [1, 2, 4, 3])
    d = inversion_distance_array(a, b)
    assert d == inversion_distance_bytes(bytes(a), bytes(b))


def test_inversion_distance_max() -> None:
    """Fully reversed sequence needs at most n-1 inversions."""
    # n elements fully reversed: distance <= n-1
    for n in range(2, 8):
        a = list(range(1, n + 1))
        b = list(range(n, 0, -1))
        d = inversion_distance_signed(a, b)
        assert d <= n - 1, f"n={n}: distance {d} > n-1={n - 1}"


def test_inversion_distance_symmetry() -> None:
    """Distance is symmetric: d(a,b) == d(b,a)."""
    a = [1, -2, 3, -4, 5]
    b = [-1, 2, -3, 4, -5]
    assert inversion_distance_signed(a, b) == inversion_distance_signed(b, a)
    assert inversion_distance_bytes(
        b"\x01\x02\x03\x04\x05", b"\x05\x04\x03\x02\x01"
    ) == inversion_distance_bytes(b"\x05\x04\x03\x02\x01", b"\x01\x02\x03\x04\x05")
