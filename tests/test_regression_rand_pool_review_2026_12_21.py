"""RandPool review, 2026-12-21: defects reproduced on the real class.

Races are scripted in the TLA+ harness (``tools/tla_rand_pool.py``, checked by
``test_regression_rand_pool_tla.py``); here the lock contract is checked directly.
"""

from __future__ import annotations

import array
import collections
import copy
import threading

import numpy as np
import pytest

from fuzzer_tool.core import rand_pool
from fuzzer_tool.core.exhaustive_pool import ExhaustivePool
from fuzzer_tool.core.rand_pool import _MODULO_SAFE_MAX, _POOL_ENTRIES, RandPool

_INF, _NAN = float("inf"), float("nan")
_I64_MAX, _I64_MIN = 2**63 - 1, -(2**63)


# ── gammavariate_array broadcast ────────────────────────────────────


class TestGammaBroadcast:
    @pytest.mark.parametrize("alphas", [2.0, [2.0], np.float64(2.0)])
    def test_short_alphas_draw_per_element(self, alphas):
        """A scalar shape was drawn once and divided by every rate."""
        got = RandPool(1).gammavariate_array(alphas, np.ones(8))
        assert got.shape == (8,)
        assert len(set(got.tolist())) == 8

    def test_scalar_matches_spelled_out(self):
        a = RandPool(1).gammavariate_array(2.0, [1.0, 2.0, 4.0])
        b = RandPool(1).gammavariate_array([2.0] * 3, [1.0, 2.0, 4.0])
        assert a.tolist() == b.tolist()

    def test_equal_shapes_keep_stream(self):
        """Falsification: the path in use draws exactly numpy's gamma."""
        shape, rate = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])
        want = np.random.default_rng(1).gamma(shape) / rate
        assert RandPool(1).gammavariate_array(shape, rate).tolist() == want.tolist()

    def test_edges(self):
        p = RandPool(1)
        assert p.gammavariate_array(2.0, []).size == 0
        assert p.gammavariate_array(2.0, [0.0, -1.0, 1.0])[:2].tolist() == [0.0, 0.0]
        assert p.gammavariate_array([1.0, 2.0], 0.5).shape == (2,)
        with pytest.raises(ValueError):
            p.gammavariate_array([1.0, 2.0], [1.0, 2.0, 3.0])


# ── weighted_choice, non-finite weights ─────────────────────────────


class TestWeightedNonFinite:
    @pytest.mark.parametrize("weights", [[1, _INF, 1], [_NAN, 1, 1], [1, 1, _NAN], [1e308] * 3])
    def test_raises(self, weights):
        """Every draw returned the last element."""
        with pytest.raises(ValueError, match="finite"):
            RandPool(1).weighted_choice("abc", weights)

    def test_error_consumes_no_draw(self):
        a, b = RandPool(1), RandPool(1)
        with pytest.raises(ValueError):
            a.weighted_choice("ab", [1, _NAN])
        assert a.random() == b.random()

    @pytest.mark.parametrize("bad", [_INF, _NAN])
    def test_exhaustive_pool_mirrors(self, bad):
        with pytest.raises(ValueError, match="finite"):
            ExhaustivePool().weighted_choice("abc", [1, bad, 1])

    def test_large_finite_weights_still_draw(self):
        assert RandPool(1).weighted_choice("abc", [0.0, 1e308, 0.0]) == "b"


# ── randint_list past int64 ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (_I64_MAX - 9, _I64_MAX + 10),  # wrapped negative
        (_I64_MAX - 127, _I64_MAX + 128),  # width 256: the _m256 path
        (2**64 - 10, 2**64 - 1),  # OverflowError
        (_I64_MIN - 10, _I64_MIN + 10),
        (_I64_MIN - 128, _I64_MIN + 127),
        (_I64_MAX - 9, _I64_MAX),  # last range that fits
        (-5, 5),
    ],
)
def test_randint_list_matches_scalar(a, b):
    p, q = RandPool(1), RandPool(1)
    assert p.randint_list(a, b, 64) == [q.randint(a, b) for _ in range(64)]


# ── shared pool: lock and owner check ───────────────────────────────


class _SpyLock:
    """Records whether the lock is held."""

    def __init__(self) -> None:
        self.held = False
        self.entered = 0

    def __enter__(self):
        assert not self.held, "self-deadlock"
        self.held = True
        self.entered += 1

    def __exit__(self, *_exc):
        self.held = False


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.reseed(3),
        lambda p: p.inject_entropy(b"x"),
        copy.deepcopy,
    ],
    ids=["reseed", "inject", "deepcopy"],
)
def test_state_swap_takes_shared_lock(call):
    p = RandPool(1, thread_safe=True)
    p._shared_lock = spy = _SpyLock()
    call(p)
    assert spy.entered == 1 and not spy.held


def test_empty_inject_takes_no_lock():
    p = RandPool(1, thread_safe=True)
    p._shared_lock = spy = _SpyLock()
    p.inject_entropy(b"")
    assert spy.entered == 0


def test_lock_does_not_change_streams():
    """Control: locked and lock-free pools serve one stream across swaps."""
    a, b = RandPool(1, thread_safe=True), RandPool(1)
    for p in (a, b):
        p.randbytes(9)
        p.inject_entropy(b"x")
    assert a.randbytes(64) == b.randbytes(64)

    a.reseed(-4)
    b.reseed(-4)
    assert a.randbytes(64) == b.randbytes(64)


def _refill_elsewhere(pool: RandPool) -> list[str]:
    """Error messages from a second thread that must refill *pool*."""
    pool.randint(0, 9)
    errors: list[str] = []

    def work():
        try:
            pool.randbytes(_POOL_ENTRIES + 1)
        except RuntimeError as e:
            errors.append(str(e))

    t = threading.Thread(target=work)
    t.start()
    t.join()
    return errors


def test_thread_check_spares_shared_pool(monkeypatch):
    monkeypatch.setattr(rand_pool, "_THREAD_CHECK", True)
    assert _refill_elsewhere(RandPool(1, thread_safe=True)) == []
    assert _refill_elsewhere(RandPool(1))  # control: the check itself is live


# ── numpy scalars ───────────────────────────────────────────────────


class TestNumpyScalars:
    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.uint32, np.int64])
    def test_match_python_ints(self, dtype):
        """np.uint8/np.int32 bounds overflowed on the uint32 draw."""
        p, q, n = RandPool(1), RandPool(1), dtype(100)
        got = [p.randrange(n), p.randint(0, n), p.randint(-5, n), p.random_between(0, n)]
        want = [q.randrange(100), q.randint(0, 100), q.randint(-5, 100), q.random_between(0, 100)]
        assert got == want
        assert all(type(v) is int for v in got)
        assert p.randrange_list(n, 5) == q.randrange_list(100, 5)
        assert p.randint_list(-5, n, 5) == q.randint_list(-5, 100, 5)
        assert p.sample(n, 2) == q.sample(100, 2)

    def test_full_width_bounds(self):
        """b - a + 1 wrapped to 0: 'empty range'."""
        p, q = RandPool(1), RandPool(1)
        assert p.randint(np.uint8(0), np.uint8(255)) == q.randint(0, 255)
        assert p.randint(np.int8(-128), np.int8(127)) == q.randint(-128, 127)

    def test_reversed_unsigned_bounds_stay_empty(self):
        """Adversarial: 3 - 5 wraps to 254 in uint8, a plausible width."""
        with pytest.raises(ValueError, match="empty range"):
            RandPool(1).randint(np.uint8(5), np.uint8(3))
        assert RandPool(1).randint_list(np.uint8(5), np.uint8(3), 4) == []

    def test_wide_range(self):
        n = 2 * _MODULO_SAFE_MAX
        assert RandPool(1).randrange(np.int64(n)) == RandPool(1).randrange(n)

    def test_negative_seed(self):
        assert RandPool(np.int64(-3)).randbytes(8) == RandPool(-3).randbytes(8)
        a, b = RandPool(1), RandPool(1)
        a.reseed(rand_pool._default_source(np.int64(-3)))
        b.reseed(rand_pool._default_source(-3))
        assert a.randbytes(8) == b.randbytes(8)


# ── sample population types ─────────────────────────────────────────

_ITEMS = list(range(65, 75))


class TestSamplePopulations:
    @pytest.mark.parametrize("k", [0, 1, 2, 5, 99])
    @pytest.mark.parametrize(
        "make",
        [
            lambda v: array.array("B", v),
            lambda v: memoryview(bytes(v)),
            np.array,
            collections.deque,
        ],
        ids=["array", "memoryview", "ndarray", "deque"],
    )
    @pytest.mark.parametrize("pool", [lambda: RandPool(1), ExhaustivePool], ids=["rand", "walk"])
    def test_same_picks_as_list(self, pool, make, k):
        assert list(pool().sample(make(_ITEMS), k)) == pool().sample(_ITEMS, k)

    def test_str(self):
        assert RandPool(1).sample("abcdef", 3) == RandPool(1).sample(list("abcdef"), 3)

    @pytest.mark.parametrize("bad", [{1, 2, 3}, {0: "a", 1: "b"}, None, 2.5])
    def test_non_sequence_raises(self, bad):
        """Adversarial: a dict with int keys would index silently."""
        with pytest.raises(TypeError, match="sequence or int"):
            RandPool(1).sample(bad, 2)
