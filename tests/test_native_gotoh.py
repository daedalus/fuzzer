"""C Gotoh fill (``native_scan.c`` ``fs_gotoh``) vs the numpy row DP it replaces.

Same traceback matrix, score and end cell, cell for cell. The numpy fill is
the reference; it is run against itself first (Hard Rule 46), and both are
checked against scalar oracles in test_local_align / test_global_align.
"""

from __future__ import annotations

import numpy as np
import pytest

from fuzzer_tool.adapters import native_scan
from fuzzer_tool.core import local_align as la
from fuzzer_tool.core.local_align import Mode

pytestmark = pytest.mark.skipif(native_scan.load() is None, reason="no C compiler")

# (rows, columns, alphabet): thin, wide, square, tie-heavy (1-2 symbols).
_SHAPES = [
    (1, 1, 2),
    (1, 40, 2),
    (40, 1, 2),
    (17, 23, 1),
    (31, 29, 2),
    (64, 64, 4),
    (200, 90, 256),
    (90, 200, 3),
]


def _pair(n: int, m: int, alphabet: int) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(n * 1000 + m * 10 + alphabet)
    a = rng.integers(0, alphabet, n).astype(np.uint8).tobytes()
    b = rng.integers(0, alphabet, m).astype(np.uint8).tobytes()
    return a, b


def _same(x, y) -> bool:
    return np.array_equal(x[0], y[0]) and x[1:] == y[1:]


@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize("shape", _SHAPES)
def test_matches_numpy_fill(shape, mode):
    a, b = _pair(*shape)
    want = la._fill_numpy(a, b, mode)
    assert _same(la._fill_numpy(a, b, mode), want)  # control
    assert _same(la._fill(a, b, mode), want)


@pytest.mark.parametrize("mode", list(Mode))
@pytest.mark.parametrize("pair", [(b"", b""), (b"", b"abc"), (b"abc", b"")])
def test_empty_side(pair, mode):
    assert _same(la._fill(*pair, mode), la._fill_numpy(*pair, mode))


@pytest.mark.parametrize("mode", list(Mode))
def test_related_inputs(mode):
    """Long matches plus an insert and a deletion: E and F runs extend."""
    a = bytes(range(200))
    b = a[:50] + b"\xff" * 30 + a[50:120] + a[150:]
    assert _same(la._fill(a, b, mode), la._fill_numpy(a, b, mode))


@pytest.mark.parametrize("mode", list(Mode))
def test_adversarial_no_match(mode):
    """No byte in common: local stays at zero, global pays one gap run each way."""
    a, b = b"\x00" * 300, b"\xff" * 300
    got = la._fill(a, b, mode)
    assert _same(got, la._fill_numpy(a, b, mode))
    if mode is Mode.LOCAL:
        assert got[1:] == (0, 0, 0)


def test_oracle_can_fail():
    """Falsification: a one-byte change is visible to the comparison."""
    a, b = _pair(31, 29, 2)
    flipped = bytes([a[0] ^ 1]) + a[1:]
    assert not _same(la._fill(a, b, Mode.GLOBAL), la._fill_numpy(flipped, b, Mode.GLOBAL))


def test_no_compiler_uses_numpy(monkeypatch):
    a, b = _pair(31, 29, 2)
    want = la.align(a, b, Mode.GLOBAL)
    monkeypatch.setattr(native_scan, "_cached", False)
    assert la.align(a, b, Mode.GLOBAL) == want


def test_kernel_is_wired(monkeypatch):
    """align() reaches the C kernel when it is loaded."""
    calls = []
    real = native_scan.gotoh_fill
    monkeypatch.setattr(native_scan, "gotoh_fill", lambda *a: calls.append(1) or real(*a))
    la.align(b"abcX", b"abYc", Mode.GLOBAL)
    assert calls
