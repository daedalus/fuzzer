"""Tests for RandPool — numpy-accelerated batched random number pool."""

import copy

import numpy as np
import pytest

from fuzzer_tool.core.rand_pool import _POOL_ENTRIES, RandPool
from tests.support.coupon import coverage_budget

# ── Pool internals ──────────────────────────────────────────────────────


class TestPoolInternals:
    def test_refill_fills_all_entries(self):
        """_refill populates all pool entries."""
        p = RandPool()
        p._refill()
        assert p._idx == 0
        assert p._pool.shape == (_POOL_ENTRIES,)
        assert p._m256.shape == (_POOL_ENTRIES,)

    def test_refill_resets_idx(self):
        """_refill always sets idx to 0."""
        p = RandPool()
        p._idx = 100
        p._refill()
        assert p._idx == 0

    def test_draw_triggers_refill(self):
        """_draw refills when pool is exhausted."""
        p = RandPool()
        p._idx = _POOL_ENTRIES  # force refill on next draw
        p._draw()
        assert p._idx == 1

    def test_m256_is_mod256_of_pool(self):
        """_m256 contains pool values modulo 256."""
        p = RandPool()
        p._refill()
        for i in range(_POOL_ENTRIES):
            assert p._m256[i] == p._pool[i] % 256

    def test_initial_state(self):
        """Fresh pool has idx at POOL_ENTRIES (triggers refill on first use)."""
        p = RandPool()
        assert p._idx == _POOL_ENTRIES


# ── Deep copy ──────────────────────────────────────────────────────────


class TestDeepcopy:
    """rng_health clones pools to inspect their stream; the shared lock of a
    thread-safe pool made ``copy.deepcopy`` raise, so the exact-stream checks
    never ran on the default pool."""

    def test_regression_deepcopy_thread_safe_pool_keeps_stream(self):
        """Falsification: a lock is thread state, not stream state."""
        p = RandPool(seed=1234, thread_safe=True)

        clone = copy.deepcopy(p)

        assert clone._shared_lock is not None
        assert clone._shared_lock is not p._shared_lock
        for _ in range(64):
            assert clone.randint(0, 255) == p.randint(0, 255)

    def test_deepcopy_lock_free_pool_stays_lock_free(self):
        """Adversarial: the clone must not invent a lock the original lacks."""
        assert copy.deepcopy(RandPool(seed=1234))._shared_lock is None

    def test_regression_structure_check_runs_on_default_pool(self):
        """Adversarial: the startup structure check must not error out."""
        from fuzzer_tool.core.rand_pool import get_default_rand_pool
        from fuzzer_tool.core.rng_health import structure_check

        warnings = structure_check(
            RandPool(seed=1234), seed=1234, default_pool=get_default_rand_pool()
        )

        assert warnings == []

    def test_regression_deepcopy_subclass_keeps_slots(self):
        """Falsification: a subclass's ``__slots__ = ()`` hid every base slot."""

        class _Sub(RandPool):
            __slots__ = ()

        p = _Sub(seed=1234, thread_safe=True)

        clone = copy.deepcopy(p)

        assert type(clone) is _Sub
        assert clone._shared_lock is not None
        assert clone.randint_list(0, 255, 64) == p.randint_list(0, 255, 64)

    def test_deepcopy_subclass_own_slot_copied(self):
        """Adversarial: a slot the subclass adds must survive the copy too."""

        class _Tagged(RandPool):
            __slots__ = ("_tag",)

        p = _Tagged(seed=1234)
        p._tag = [1, 2]

        clone = copy.deepcopy(p)

        assert clone._tag == [1, 2]
        assert clone._tag is not p._tag


# ── Randbytes edge cases ───────────────────────────────────────────────


class TestRandbytes:
    def test_no_repeat(self):
        """Consecutive randbytes(16) calls must return different bytes."""
        p = RandPool()
        results = [p.randbytes(16) for _ in range(20)]
        assert len(set(results)) == 20, "randbytes returned identical outputs"

    def test_advances_pool(self):
        """After randbytes(n), subsequent randint calls return different values."""
        p1 = RandPool()
        p2 = RandPool()
        p1.randbytes(100)
        vals1 = [p1.randint(0, 255) for _ in range(10)]
        vals2 = [p2.randint(0, 255) for _ in range(10)]
        assert vals1 != vals2, "randbytes did not advance the pool"

    def test_exact_pool_boundary(self):
        """randbytes(POOL_ENTRIES) consumes exactly one pool, pool left spent."""
        p = RandPool()
        p.randbytes(_POOL_ENTRIES)
        assert p._idx == _POOL_ENTRIES

    def test_just_under_pool_boundary(self):
        """randbytes(POOL_ENTRIES - 1) stays in fast path, idx = POOL_ENTRIES - 1."""
        p = RandPool()
        p.randbytes(_POOL_ENTRIES - 1)
        assert p._idx == _POOL_ENTRIES - 1

    def test_just_over_pool_boundary(self):
        """randbytes(POOL_ENTRIES + 1) drains + refill, idx = 1."""
        p = RandPool()
        p.randbytes(_POOL_ENTRIES + 1)
        assert p._idx == 1

    def test_across_boundary(self):
        """randbytes(POOL_ENTRIES + 10) drains current + refill, idx = 10."""
        p = RandPool()
        p.randbytes(_POOL_ENTRIES + 10)
        assert p._idx == 10

    def test_across_multiple_refills(self):
        """randbytes with large n spans multiple refills correctly."""
        p = RandPool()
        n = _POOL_ENTRIES * 3 + 42
        result = p.randbytes(n)
        assert len(result) == n
        assert p._idx == 42

    def test_exact_two_pools(self):
        """randbytes(POOL_ENTRIES * 2) consumes exactly 2 pools, pool left spent."""
        p = RandPool()
        result = p.randbytes(_POOL_ENTRIES * 2)
        assert len(result) == _POOL_ENTRIES * 2
        assert p._idx == _POOL_ENTRIES

    def test_large(self):
        """randbytes(10000) works correctly across multiple refills."""
        p = RandPool()
        result = p.randbytes(10000)
        assert len(result) == 10000
        assert len(set(result)) > 100, "Large randbytes output has no diversity"

    def test_zero(self):
        """randbytes(0) returns empty bytes."""
        assert RandPool().randbytes(0) == b""

    def test_negative(self):
        """randbytes(-1) returns empty bytes."""
        assert RandPool().randbytes(-1) == b""

    def test_single(self):
        """randbytes(1) returns exactly 1 byte."""
        result = RandPool().randbytes(1)
        assert len(result) == 1
        assert isinstance(result, bytes)

    def test_does_not_corrupt_pool(self):
        """After randbytes, other methods (randint, choice) still work correctly."""
        p = RandPool()
        p.randbytes(200)
        v1 = p.randint(0, 100)
        v2 = p.choice([1, 2, 3, 4, 5])
        assert 0 <= v1 <= 100
        assert v2 in [1, 2, 3, 4, 5]

    def test_returns_bytes_type(self):
        """randbytes always returns bytes, not bytearray or numpy array."""
        p = RandPool()
        for n in [1, 10, 100, 4096]:
            result = p.randbytes(n)
            assert isinstance(result, bytes)

    def test_content_not_all_zeros(self):
        """randbytes output is not trivially all zeros."""
        p = RandPool()
        result = p.randbytes(256)
        assert result != b"\x00" * 256

    def test_interleaved_with_randint(self):
        """randbytes interleaved with randint maintains correct pool state."""
        p = RandPool()
        # Consume some pool first to be in the middle
        for _ in range(100):
            p.randint(0, 255)
        before_idx = p._idx
        p.randbytes(50)
        mid_idx = p._idx
        p.randint(0, 255)
        after_idx = p._idx
        assert mid_idx == before_idx + 50
        assert after_idx == mid_idx + 1

    def test_pool_partially_consumed(self):
        """randbytes on partially consumed pool works correctly."""
        p = RandPool()
        p.randint(0, 255)  # consume 1
        remaining = _POOL_ENTRIES - 1
        result = p.randbytes(remaining)
        assert len(result) == remaining
        assert p._idx == _POOL_ENTRIES  # triggers refill on next use


# ── Randint edge cases ─────────────────────────────────────────────────


class TestRandint:
    def test_basic(self):
        p = RandPool()
        for _ in range(100):
            v = p.randint(0, 10)
            assert 0 <= v <= 10

    def test_range(self):
        p = RandPool(seed=1)
        vals = {p.randint(0, 1) for _ in range(coverage_budget(2))}
        assert vals == {0, 1}

    def test_advances_pool(self):
        p1 = RandPool()
        p2 = RandPool()
        p1.randint(0, 255)
        p1.randint(0, 255)
        p2.randint(0, 255)
        assert p1._idx != p2._idx

    def test_single_value(self):
        """randint(a, a) always returns a."""
        p = RandPool()
        for _ in range(50):
            assert p.randint(5, 5) == 5

    def test_zero_range(self):
        """randint(0, 0) always returns 0."""
        p = RandPool()
        for _ in range(50):
            assert p.randint(0, 0) == 0

    def test_width_256_fast_path(self):
        """randint(0, 255) uses pre-computed %256 array."""
        p = RandPool()
        vals = [p.randint(0, 255) for _ in range(100)]
        assert all(0 <= v <= 255 for v in vals)

    def test_negative_width(self):
        """randint(a, b) where a > b raises, as random.randint does."""
        with pytest.raises(ValueError):
            RandPool().randint(10, 5)

    def test_triggers_refill(self):
        """randint triggers refill when pool exhausted."""
        p = RandPool()
        p._idx = _POOL_ENTRIES
        p.randint(0, 255)
        assert p._idx == 1


# ── Randrange edge cases ───────────────────────────────────────────────


class TestRandrange:
    def test_basic(self):
        p = RandPool()
        for _ in range(100):
            v = p.randrange(10)
            assert 0 <= v < 10

    def test_single_value(self):
        """randrange(1) always returns 0."""
        p = RandPool()
        for _ in range(50):
            assert p.randrange(1) == 0

    def test_zero_raises(self):
        """randrange(0) raises, as random.randrange does."""
        with pytest.raises(ValueError):
            RandPool().randrange(0)

    def test_negative_raises(self):
        """randrange(-5) raises, as random.randrange does."""
        with pytest.raises(ValueError):
            RandPool().randrange(-5)


# ── Choice edge cases ──────────────────────────────────────────────────


class TestChoice:
    def test_basic(self):
        p = RandPool()
        seq = [10, 20, 30, 40, 50]
        for _ in range(100):
            v = p.choice(seq)
            assert v in seq

    def test_empty_raises(self):
        with pytest.raises(IndexError):
            RandPool().choice([])

    def test_single_element(self):
        """choice with single-element sequence always returns that element."""
        p = RandPool()
        for _ in range(50):
            assert p.choice([42]) == 42

    def test_bytes_input(self):
        """choice works with bytes input."""
        p = RandPool()
        seq = b"hello"
        for _ in range(50):
            v = p.choice(seq)
            assert v in seq

    def test_tuple_input(self):
        """choice works with tuple input."""
        p = RandPool()
        seq = (1, 2, 3)
        for _ in range(50):
            assert p.choice(seq) in seq

    def test_large_sequence(self):
        """choice with sequence >256 elements uses numpy fallback."""
        p = RandPool()
        seq = list(range(300))
        for _ in range(50):
            v = p.choice(seq)
            assert v in seq

    def test_advances_pool(self):
        """choice advances the pool position."""
        p = RandPool()
        p.choice([1, 2, 3])
        assert p._idx > 0


# ── Choice list edge cases ─────────────────────────────────────────────


class TestChoiceList:
    def test_basic(self):
        p = RandPool()
        result = p.choice_list([10, 20, 30], 5)
        assert len(result) == 5
        assert all(v in [10, 20, 30] for v in result)

    def test_empty_sequence_raises(self):
        with pytest.raises(IndexError):
            RandPool().choice_list([], 5)

    def test_zero_count(self):
        """choice_list with count=0 returns empty list."""
        assert RandPool().choice_list([1, 2, 3], 0) == []

    def test_negative_count(self):
        """choice_list with negative count returns empty list."""
        assert RandPool().choice_list([1, 2, 3], -1) == []

    def test_count_exceeds_sequence(self):
        """choice_list with count > len(seq) still works (with replacement)."""
        p = RandPool()
        result = p.choice_list([1, 2], 10)
        assert len(result) == 10
        assert all(v in [1, 2] for v in result)


# ── Weighted choice edge cases ─────────────────────────────────────────


class TestWeightedChoice:
    def test_basic(self):
        p = RandPool()
        seq = ["a", "b", "c"]
        weights = [1.0, 0.0, 0.0]
        for _ in range(50):
            assert p.weighted_choice(seq, weights) == "a"

    def test_empty_raises(self):
        with pytest.raises(IndexError):
            RandPool().weighted_choice([], [1.0])

    def test_all_weights_zero_raises(self):
        """All zero weights — degenerate case raises IndexError."""
        p = RandPool()
        with pytest.raises(IndexError):
            p.weighted_choice([1, 2], [0.0, 0.0])


class TestWeightedChoiceList:
    def test_basic(self):
        p = RandPool()
        result = p.weighted_choice_list(["a", "b"], [1.0, 0.0], 5)
        assert len(result) == 5
        assert all(v == "a" for v in result)

    def test_empty_raises(self):
        with pytest.raises(IndexError):
            RandPool().weighted_choice_list([], [1.0], 5)

    def test_zero_k(self):
        """weighted_choice_list with k=0 returns empty list."""
        assert RandPool().weighted_choice_list([1, 2], [1.0, 1.0], 0) == []


# ── Sample edge cases ──────────────────────────────────────────────────


class TestSample:
    def test_int_population(self):
        """sample(10, 3) returns 3 unique ints in [0, 10)."""
        p = RandPool()
        result = p.sample(10, 3)
        assert len(result) == 3
        assert all(0 <= v < 10 for v in result)
        assert len(set(result)) == 3

    def test_list_population(self):
        """sample([a,b,c], 2) returns 2 unique elements."""
        p = RandPool()
        result = p.sample([10, 20, 30], 2)
        assert len(result) == 2
        assert len(set(result)) == 2
        assert all(v in [10, 20, 30] for v in result)

    def test_bytes_population(self):
        """sample works with bytes input."""
        p = RandPool()
        result = p.sample(b"abcde", 3)
        assert len(result) == 3
        assert len(set(result)) == 3

    def test_k_exceeds_population(self):
        """sample clamps k to population size."""
        p = RandPool()
        result = p.sample(5, 10)
        assert len(result) == 5

    def test_k_zero(self):
        """sample with k=0 returns empty list."""
        assert RandPool().sample(10, 0) == []

    def test_k_one(self):
        """sample with k=1 returns single-element list."""
        p = RandPool()
        result = p.sample(10, 1)
        assert len(result) == 1
        assert 0 <= result[0] < 10

    def test_k_two(self):
        """sample with k=2 uses optimized path."""
        p = RandPool()
        result = p.sample(10, 2)
        assert len(result) == 2
        assert result[0] != result[1]

    def test_range_population(self):
        """sample(range(n), k) is the idiomatic random.sample call and a
        dozen mutators use it (asf/riff/mp3/adts/... `sample(range(len(x)), 2)`).

        range is not list/tuple/bytes, so it used to fall through to the
        int branch and raise TypeError on `k > population`. That only
        happens when the pooled RNG is active rather than stdlib random,
        so it surfaced as a seed-dependent test flake rather than as the
        mid-campaign exception it actually is.
        """
        p = RandPool()
        result = p.sample(range(10), 2)
        assert len(result) == 2
        assert result[0] != result[1]
        assert all(0 <= v < 10 for v in result)

    def test_range_population_matches_indices(self):
        """A range population yields its own elements, not positions in it."""
        p = RandPool()
        result = p.sample(range(100, 110), 3)
        assert len(set(result)) == 3
        assert all(100 <= v < 110 for v in result)

    def test_bytearray_population(self):
        """bytearray is a sequence too and must not hit the int branch."""
        p = RandPool()
        result = p.sample(bytearray(b"abcde"), 3)
        assert len(result) == 3
        assert len(set(result)) == 3

    def test_range_k_exceeds_population(self):
        """Clamping works on the sequence branch for ranges as well."""
        p = RandPool()
        assert len(p.sample(range(4), 10)) == 4
        assert p.sample(range(4), 0) == []
        assert len(p.sample(range(4), 1)) == 1


# ── Shuffle edge cases ─────────────────────────────────────────────────


class TestShuffle:
    def test_small_list(self):
        """shuffle on list < 8 uses Fisher-Yates path."""
        p = RandPool()
        seq = [1, 2, 3, 4, 5]
        original = seq[:]
        p.shuffle(seq)
        assert sorted(seq) == sorted(original)

    def test_large_list(self):
        """shuffle on list >= 8 uses numpy path."""
        p = RandPool()
        seq = list(range(100))
        original = seq[:]
        p.shuffle(seq)
        assert sorted(seq) == sorted(original)

    def test_empty_list(self):
        """shuffle on empty list is a no-op."""
        p = RandPool()
        seq = []
        p.shuffle(seq)
        assert seq == []

    def test_single_element(self):
        """shuffle on single-element list is a no-op."""
        p = RandPool()
        seq = [42]
        p.shuffle(seq)
        assert seq == [42]


# ── Continuous distributions ───────────────────────────────────────────


class TestContinuousDistributions:
    def test_gauss(self):
        p = RandPool()
        vals = [p.gauss(0, 1) for _ in range(100)]
        assert all(isinstance(v, float) for v in vals)
        # Not all the same
        assert len(set(vals)) > 1

    def test_gauss_list(self):
        p = RandPool()
        result = p.gauss_list(0, 1, 50)
        assert len(result) == 50
        assert all(isinstance(v, float) for v in result)

    def test_gauss_list_zero_count(self):
        assert RandPool().gauss_list(0, 1, 0) == []

    def test_expovariate(self):
        p = RandPool()
        vals = [p.expovariate(1.0) for _ in range(100)]
        assert all(v >= 0 for v in vals)
        assert len(set(vals)) > 1

    def test_expovariate_zero_rate(self):
        """expovariate(0) returns inf."""
        assert RandPool().expovariate(0) == float("inf")

    def test_expovariate_negative_rate(self):
        """expovariate with negative rate returns inf."""
        assert RandPool().expovariate(-1) == float("inf")

    def test_expovariate_list(self):
        p = RandPool()
        result = p.expovariate_list(1.0, 50)
        assert len(result) == 50
        assert all(v >= 0 for v in result)

    def test_expovariate_list_zero_rate(self):
        """expovariate_list(0) returns list of inf."""
        result = RandPool().expovariate_list(0, 5)
        assert result == [float("inf")] * 5

    def test_expovariate_list_zero_count(self):
        assert RandPool().expovariate_list(1.0, 0) == []

    def test_betavariate(self):
        p = RandPool()
        vals = [p.betavariate(2, 5) for _ in range(100)]
        assert all(0 <= v <= 1 for v in vals)
        assert len(set(vals)) > 1

    def test_betavariate_list(self):
        p = RandPool()
        result = p.betavariate_list(2, 5, 50)
        assert len(result) == 50
        assert all(0 <= v <= 1 for v in result)

    def test_betavariate_list_zero_count(self):
        assert RandPool().betavariate_list(2, 5, 0) == []

    def test_gammavariate(self):
        p = RandPool()
        vals = [p.gammavariate(2, 1) for _ in range(100)]
        assert all(v >= 0 for v in vals)
        assert len(set(vals)) > 1

    def test_gammavariate_zero_beta(self):
        """gammavariate with beta=0 returns 0."""
        assert RandPool().gammavariate(2, 0) == 0.0

    def test_gammavariate_list(self):
        p = RandPool()
        result = p.gammavariate_list(2, 1, 50)
        assert len(result) == 50
        assert all(v >= 0 for v in result)

    def test_gammavariate_list_zero_beta(self):
        """gammavariate_list with beta=0 returns zeros."""
        result = RandPool().gammavariate_list(2, 0, 5)
        assert result == [0.0] * 5

    def test_gammavariate_list_zero_count(self):
        assert RandPool().gammavariate_list(2, 1, 0) == []

    def test_gammavariate_array_is_per_element(self):
        """Shape and rate vary per element; 1e6-shape draws sit within 6 sd of a/b."""
        alphas = np.array([1e6, 1e6, 4e6])
        betas = np.array([1.0, 1e3, 2.0])
        draws = RandPool(seed=5).gammavariate_array(alphas, betas)
        assert draws.shape == alphas.shape
        assert np.all(np.abs(draws - alphas / betas) < 6.0 * np.sqrt(alphas) / betas)

    def test_gammavariate_array_is_seeded(self):
        alphas = np.linspace(0.1, 5.0, 40)
        a = RandPool(seed=9).gammavariate_array(alphas, alphas + 1.0)
        b = RandPool(seed=9).gammavariate_array(alphas, alphas + 1.0)
        assert np.array_equal(a, b)

    def test_lognormvariate(self):
        p = RandPool()
        vals = [p.lognormvariate(0, 1) for _ in range(100)]
        assert all(v > 0 for v in vals)
        assert len(set(vals)) > 1

    def test_lognormvariate_list(self):
        p = RandPool()
        result = p.lognormvariate_list(0, 1, 50)
        assert len(result) == 50
        assert all(v > 0 for v in result)

    def test_lognormvariate_list_zero_count(self):
        assert RandPool().lognormvariate_list(0, 1, 0) == []

    def test_binomial_array_bounds(self):
        counts = np.array([0, 1, 7, 1000])
        draws = RandPool(seed=3).binomial_array(counts, 0.5)
        assert draws.shape == counts.shape
        assert np.all((draws >= 0) & (draws <= counts))
        assert draws[0] == 0

    def test_binomial_array_is_seeded(self):
        counts = np.arange(50)
        a = RandPool(seed=9).binomial_array(counts, 0.5)
        b = RandPool(seed=9).binomial_array(counts, 0.5)
        assert np.array_equal(a, b)

    def test_binomial_array_mean(self):
        """n = 10^6 at p = 0.3: the draw sits within 6 sd of n p."""
        n, p = 10**6, 0.3
        draw = int(RandPool(seed=1).binomial_array(np.array([n]), p)[0])
        assert abs(draw - n * p) < 6 * (n * p * (1 - p)) ** 0.5


# ── Random list edge cases ─────────────────────────────────────────────


class TestRandomList:
    def test_basic(self):
        p = RandPool()
        result = p.random_list(10)
        assert len(result) == 10
        assert all(0.0 <= v < 1.0 for v in result)

    def test_zero_count(self):
        assert RandPool().random_list(0) == []

    def test_negative_count(self):
        assert RandPool().random_list(-1) == []


# ── Randrange list edge cases ──────────────────────────────────────────


class TestRandrangeList:
    def test_basic(self):
        p = RandPool()
        result = p.randrange_list(10, 50)
        assert len(result) == 50
        assert all(0 <= v < 10 for v in result)

    def test_count_beyond_pool_is_not_truncated(self):
        # A bare pool slice returned short for count > pool size.
        from fuzzer_tool.core import rand_pool

        count = rand_pool._POOL_ENTRIES * 3 + 17
        result = RandPool(seed=5).randrange_list(7, count)
        assert len(result) == count
        assert all(0 <= v < 7 for v in result)

    def test_count_beyond_pool_matches_scalar_draws(self):
        from fuzzer_tool.core import rand_pool

        count = rand_pool._POOL_ENTRIES + 123
        bulk = RandPool(seed=9).randrange_list(10, count)
        scalar = RandPool(seed=9)
        # Oversized batches consume the tail first, so they equal count scalar draws.
        assert bulk == [scalar.randrange(10) for _ in range(count)]

    def test_zero_n(self):
        assert RandPool().randrange_list(0, 10) == []

    def test_zero_count(self):
        assert RandPool().randrange_list(10, 0) == []

    def test_negative_n(self):
        assert RandPool().randrange_list(-1, 10) == []


# ── Randint list edge cases ────────────────────────────────────────────


class TestRandintList:
    def test_basic(self):
        p = RandPool()
        result = p.randint_list(0, 10, 50)
        assert len(result) == 50
        assert all(0 <= v <= 10 for v in result)

    def test_empty(self):
        assert RandPool().randint_list(0, 10, 0) == []

    def test_single_value(self):
        """randint_list(a, a, n) returns n copies of a."""
        p = RandPool()
        result = p.randint_list(5, 5, 10)
        assert result == [5] * 10

    def test_width_256_fast_path(self):
        """randint_list(0, 255, n) uses pre-computed %256 array."""
        p = RandPool()
        result = p.randint_list(0, 255, 100)
        assert all(0 <= v <= 255 for v in result)

    def test_width_256_with_offset(self):
        """randint_list(100, 355, n) uses %256 fast path + offset."""
        p = RandPool()
        result = p.randint_list(100, 355, 100)
        assert all(100 <= v <= 355 for v in result)

    def test_invalid_width(self):
        """randint_list(a, b) where a > b returns empty."""
        assert RandPool().randint_list(10, 5, 10) == []

    def test_triggers_refill(self):
        """randint_list triggers refill when pool exhausted."""
        p = RandPool()
        p._idx = _POOL_ENTRIES
        p.randint_list(0, 10, 5)
        assert p._idx == 5

    def test_explicit_seed_controls_sequence(self):
        """RandPool draws from its own default_rng; global numpy seed is ignored."""
        p1 = RandPool(seed=42)
        p2 = RandPool(seed=42)
        p3 = RandPool(seed=99)
        assert p1.randrange_list(1000, 100) == p2.randrange_list(1000, 100)
        assert p1.randrange_list(1000, 100) != p3.randrange_list(1000, 100)


# ── RandPool exhaustion edge cases ────────────────────────────────────────


class TestRandPoolExhaustion:
    def test_exhaustion_across_many_refills(self):
        """RandPool handles far more draws than one pool across many refills."""
        p = RandPool(seed=42)
        count = 100_000
        values = p.randint_list(0, 255, count)
        assert len(values) == count
        assert all(0 <= v <= 255 for v in values)
        assert p._idx == count % _POOL_ENTRIES

    def test_exhaustion_with_entropy_gate(self):
        """RandPool(min_entropy=0.0) stays healthy across many refills."""
        p = RandPool(seed=42, min_entropy=0.0)
        count = 100_000
        values = p.randint_list(0, 255, count)
        assert len(values) == count
        assert all(0 <= v <= 255 for v in values)
        h = p.pool_entropy()
        assert h is not None
        assert 0.0 <= h <= 8.0

    def test_exhaustion_randbytes_across_refills(self):
        """randbytes() drains and refills correctly across many pools."""
        p = RandPool(seed=42)
        count = 100_000
        data = p.randbytes(count)
        assert len(data) == count
        assert p._idx == count % _POOL_ENTRIES

    def test_pool_entropy_before_refill(self):
        """pool_entropy() returns None until the first refill occurs."""
        p = RandPool()
        assert p.pool_entropy() is None

    def test_pool_entropy_after_refill(self):
        """pool_entropy() returns a float after a refill triggers."""
        p = RandPool(seed=42)
        p.randint(0, 255)  # triggers first refill
        h = p.pool_entropy()
        assert h is not None
        assert 0.0 <= h <= 8.0

    def test_measure_entropy_all_zeros(self):
        """measure_entropy() on all-zeros data returns entropy ~0."""
        p = RandPool()
        entropy = p.measure_entropy(b"\x00" * 4096)
        assert entropy == 0.0

    def test_measure_entropy_full_range(self):
        """measure_entropy() on random data returns a value in [0, 8]."""
        p = RandPool(seed=42)
        p.randint(0, 255)  # forces first refill
        entropy = p.measure_entropy()
        assert 0.0 <= entropy <= 8.0

    def test_measure_entropy_before_refill_raises(self):
        """measure_entropy(None) raises RuntimeError before any refill."""
        p = RandPool()
        with pytest.raises(RuntimeError, match="has not been refilled"):
            p.measure_entropy()

    def test_min_entropy_gate_disabled(self):
        """Default RandPool with min_entropy=None never raises on refill."""
        p = RandPool(seed=42)
        for _ in range(100):
            p.randint(0, 255)  # many draws; may trigger reseeds
        # Should not have raised RuntimeError from entropy gate

    def test_min_entropy_very_low(self):
        """RandPool(min_entropy=0.0) — threshold too low to ever trigger raise."""
        p = RandPool(seed=42, min_entropy=0.0)
        for _ in range(100):
            p.randint(0, 255)  # many draws
        # Should have completed without RuntimeError

    def test_min_entropy_impossible_raises(self):
        """RandPool(min_entropy=100.0) raises RuntimeError after retries."""
        p = RandPool(seed=42, min_entropy=100.0)
        with pytest.raises(RuntimeError, match="entropy starvation"):
            p.randint(0, 255)  # triggers first refill → gate fails → retry 3× → raise


# ── Unbiased random_between ────────────────────────────────────────────


class TestRandomBetween:
    """Bias-free inclusive range; counterpart to the classic modulo path."""

    def test_inclusive_bounds(self):
        p = RandPool(seed=1)
        for _ in range(500):
            v = p.random_between(3, 7)
            assert 3 <= v <= 7

    def test_single_value(self):
        p = RandPool(seed=2)
        assert p.random_between(42, 42) == 42

    def test_empty_range_raises(self):
        p = RandPool()
        with pytest.raises(ValueError, match="empty range"):
            p.random_between(5, 4)

    def test_power_of_two_width(self):
        """Power-of-two widths exercise the mask fast path."""
        p = RandPool(seed=3)
        vals = {p.random_between(0, 15) for _ in range(coverage_budget(16))}
        assert vals == set(range(16))

    def test_non_power_of_two_is_uniform(self):
        """Classic bias case: width=10 over a large sample must stay near 10 %.

        With a naïve ``% 10`` on a 32-bit source the residual bias is tiny
        but still measurable in theory; rejection sampling must produce
        counts that a chi-square accepts at the usual p>0.001 level.
        """
        p = RandPool(seed=99)
        n = 20_000
        counts = [0] * 10
        for _ in range(n):
            counts[p.random_between(0, 9)] += 1
        exp = n / 10
        chi2 = sum((c - exp) ** 2 / exp for c in counts)
        # dof=9, critical value for p=0.001 is ~27.9; we stay well under.
        assert chi2 < 27.0, f"chi2={chi2:.2f} counts={counts}"

    def test_deterministic_with_seed(self):
        p1 = RandPool(seed=123)
        p2 = RandPool(seed=123)
        seq1 = [p1.random_between(0, 99) for _ in range(50)]
        seq2 = [p2.random_between(0, 99) for _ in range(50)]
        assert seq1 == seq2

    def test_advances_pool(self):
        p1 = RandPool(seed=7)
        p2 = RandPool(seed=7)
        p1.random_between(0, 10)
        assert [p1.randint(0, 255) for _ in range(5)] != [p2.randint(0, 255) for _ in range(5)]

    def test_randbelow_rejects_non_positive(self):
        p = RandPool()
        with pytest.raises(ValueError, match="positive"):
            p._randbelow(0)
        with pytest.raises(ValueError, match="positive"):
            p._randbelow(-3)


# ── Wide ranges (> 2**32) ──────────────────────────────────────────────


class TestWideRange:
    """randint/randrange must reach values ≥ 2**32 when the caller asks.

    The Ogg granule-position mutator requests ``randint(0, 0xFFFFFFFFFFFFFFFF)``;
    before the multi-draw path every sample was capped below 2**32.
    """

    _U64_MAX = 0xFFFFFFFFFFFFFFFF

    def test_randint_reaches_upper_32_bits(self):
        p = RandPool(seed=0xC0FFEE)
        samples = [p.randint(0, self._U64_MAX) for _ in range(2000)]
        assert any(v >= 1 << 32 for v in samples), "no sample reached bit 32+"
        assert max(samples) > 1 << 40
        assert all(0 <= v <= self._U64_MAX for v in samples)

    def test_randrange_reaches_upper_bits(self):
        p = RandPool(seed=0xBADC0DE)
        n = 1 << 40
        samples = [p.randrange(n) for _ in range(2000)]
        assert any(v >= 1 << 32 for v in samples)
        assert all(0 <= v < n for v in samples)

    def test_randint_list_wide(self):
        p = RandPool(seed=99)
        vals = p.randint_list(0, self._U64_MAX, 500)
        assert len(vals) == 500
        assert any(v >= 1 << 32 for v in vals)
        assert all(0 <= v <= self._U64_MAX for v in vals)

    def test_randrange_list_wide(self):
        p = RandPool(seed=100)
        n = 1 << 48
        vals = p.randrange_list(n, 300)
        assert len(vals) == 300
        assert any(v >= 1 << 32 for v in vals)
        assert all(0 <= v < n for v in vals)

    def test_hot_path_unchanged_for_small_width(self):
        """Seeded small-width draws must stay byte-identical to the old path."""
        p1 = RandPool(seed=42)
        p2 = RandPool(seed=42)
        # consume a few draws so the pool is live
        assert [p1.randint(0, 255) for _ in range(20)] == [p2.randint(0, 255) for _ in range(20)]
        assert [p1.randrange(1000) for _ in range(20)] == [p2.randrange(1000) for _ in range(20)]

    def test_ogg_granule_style_call(self):
        """Exact call pattern from core/mutations/ogg.py:_mutate_granule_position."""
        p = RandPool(seed=7)
        choices = [0, 0xFFFFFFFFFFFFFFFF, p.randint(0, 0xFFFFFFFFFFFFFFFF)]
        assert choices[2] >= 0
        assert choices[2] <= 0xFFFFFFFFFFFFFFFF
