"""levenshtein_distance: bit-parallel (Myers/Hyyrö) must equal the O(n·m) DP.

The DP below is the pre-change implementation, kept as the oracle.
"""

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.similarity import levenshtein_distance, levenshtein_similarity


def _dp(a: bytes, b: bytes) -> int:
    """Two-row Wagner-Fischer (oracle)."""
    prev = list(range(len(a) + 1))
    for j in range(1, len(b) + 1):
        curr = [j] + [0] * len(a)
        for i in range(1, len(a) + 1):
            cost = a[i - 1] != b[j - 1]
            curr[i] = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
        prev = curr
    return prev[len(a)]


def _cases():
    rng = RandPool(seed=33)
    # Word-size boundaries of the bit vector, plus small alphabets (many matches).
    for la in (0, 1, 2, 63, 64, 65, 130):
        for lb in (0, 1, 64, 97):
            for alphabet in (2, 256):
                a = bytes(rng.randrange(alphabet) for _ in range(la))
                b = bytes(rng.randrange(alphabet) for _ in range(lb))
                yield a, b


def test_control_oracle():
    """Hard Rule 46: the oracle must pass known answers before it judges."""
    assert _dp(b"kitten", b"sitting") == 3
    assert _dp(b"", b"abc") == 3
    assert _dp(b"flaw", b"lawn") == 2


@pytest.mark.parametrize(("a", "b"), list(_cases()))
def test_regression_levenshtein_bitparallel_matches_dp(a, b):
    assert levenshtein_distance(a, b) == _dp(a, b)
    assert levenshtein_distance(b, a) == _dp(a, b)


def test_regression_levenshtein_bitparallel_mutated_pairs():
    rng = RandPool(seed=34)
    base = rng.randbytes(300)
    for edits in (1, 5, 40):
        buf = bytearray(base)
        for _ in range(edits):
            pos = rng.randrange(len(buf))
            if rng.randrange(2):
                buf[pos] ^= 0x5A
            else:
                del buf[pos]
        assert levenshtein_distance(base, bytes(buf)) == _dp(base, bytes(buf))


def test_regression_levenshtein_similarity_range():
    assert levenshtein_similarity(b"abc", b"abc") == 1.0
    assert levenshtein_similarity(b"aaa", b"bbb") == 0.0
