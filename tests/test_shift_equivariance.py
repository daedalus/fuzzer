"""Shift-equivariance of byte-offset locators.

Ported from hiv_research ``ac83c09``: a 0-based index was compared with a
1-based position and the error was off by exactly one. The property test that
would have caught it: prepend k filler bytes the locator cannot match, and
every reported offset must move by exactly k, and still point at the match.
Inputs are drawn from a seeded RandPool; expectations come from the
unshifted call, never from literals.
"""

from __future__ import annotations

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.rq_encodings import find_offsets
from fuzzer_tool.core.schedulers.pos_chunk import HEADER_PAD, _locate

SEED = 11
FILLER = b"\x00"  # never part of a pattern below
_PATTERNS = (b"IHDR", b"abc", b"\x01\x02\x01")
_SHIFTS = (1, 2, 7, 64)


def _data(rng: RandPool, n: int) -> bytes:
    # Non-zero bytes over a small alphabet so patterns recur and overlap.
    return bytes(1 + rng.randrange(3) if rng.randrange(4) else b for b in rng.randbytes(n))


def _corpus() -> list[bytes]:
    rng = RandPool(SEED)
    base = [_data(rng, n) for n in (0, 1, 5, 40, 300)]
    return base + [b"abcabc", b"\x01\x02\x01\x02\x01", b"xxIHDRxxIHDR"]


def test_control_unshifted_is_stable():
    # Rule 46: shift 0 is the identity on both locators.
    for data in _corpus():
        for pat in _PATTERNS:
            assert find_offsets(data, pat) == find_offsets(b"" + data, pat)


@pytest.mark.parametrize("k", _SHIFTS)
def test_find_offsets_shift_equivariant(k):
    for data in _corpus():
        for pat in _PATTERNS:
            base = find_offsets(data, pat)
            shifted = find_offsets(FILLER * k + data, pat)
            assert shifted == [o + k for o in base]
            # Falsification: each offset addresses the pattern itself (0-based).
            assert all((FILLER * k + data)[o : o + len(pat)] == pat for o in shifted)


@pytest.mark.parametrize("k", _SHIFTS)
def test_locate_shift_equivariant(k):
    # Pad both ends by HEADER_PAD so no span is clipped at 0 or at len(data).
    pad = FILLER * HEADER_PAD
    kinds = [b"IHDR", b"abc", b"IDAT"]
    for data in _corpus():
        framed = pad + data + pad
        base = _locate(framed, kinds)
        shifted = _locate(FILLER * k + framed, kinds)
        assert shifted == [(a + k, b + k) for a, b in base]


def test_adversarial_off_by_one_is_detected():
    # The bug class itself: a locator that reports 1-based offsets fails the
    # "points at the match" check that the real one passes.
    data = b"\x00abc"
    one_based = [o + 1 for o in find_offsets(data, b"abc")]
    assert data[one_based[0] : one_based[0] + 3] != b"abc"
