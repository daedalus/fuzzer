"""Byte 4-gram MinHash sketches (core/byte_sketch.py).

Falsification: the sketch estimate must track exact 4-gram Jaccard, and the
exact oracle is checked against an independent second implementation first
(Hard Rule 46). Adversarial: empty, sub-gram, uniform and oversized inputs,
evicted seeds.
"""

import numpy as np
import pytest

from fuzzer_tool.core.byte_sketch import BLOCK, GRAM, PERMS, ByteSketch, SketchIndex
from fuzzer_tool.core.rand_pool import RandPool

# 64 permutations: sigma = sqrt(J(1-J)/64) <= 0.0625; 4 sigma, fixed inputs.
_TOLERANCE = 0.25


def _grams_set(data: bytes) -> set[bytes]:
    """Exact 4-gram set, slicing (oracle 1)."""
    return {data[i : i + GRAM] for i in range(len(data) - GRAM + 1)}


def _grams_np(data: bytes) -> set[int]:
    """Exact 4-gram set, integer packing (oracle 2, independent of oracle 1)."""
    return {int.from_bytes(data[i : i + GRAM], "big") for i in range(len(data) - GRAM + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _mutate(data: bytes, rng: RandPool, edits: int) -> bytes:
    """Apply *edits* overwrite / insert / delete edits."""
    buf = bytearray(data)
    for _ in range(edits):
        op, pos = rng.randrange(3), rng.randrange(len(buf))
        if op == 0:
            buf[pos] = rng.randrange(256)
        elif op == 1:
            buf.insert(pos, rng.randrange(256))
        elif len(buf) > GRAM:
            del buf[pos]
    return bytes(buf)


def _pairs():
    rng = RandPool(seed=11)
    for size in (64, 512, 4096):
        base = rng.randbytes(size)
        for edits in (1, 8, 64, 512):
            yield base, _mutate(base, rng, edits)


class TestByteSketch:
    def test_control_oracles_agree(self):
        """Hard Rule 46: both exact oracles must agree before either judges the sketch."""
        for a, b in _pairs():
            assert _jaccard(_grams_set(a), _grams_set(b)) == _jaccard(_grams_np(a), _grams_np(b))

    def test_estimate_tracks_exact_jaccard(self):
        sk = ByteSketch()
        for a, b in _pairs():
            exact = _jaccard(_grams_set(a), _grams_set(b))
            est = ByteSketch.similarity(sk.sketch(a), sk.sketch(b))
            assert abs(est - exact) <= _TOLERANCE, (len(a), exact, est)

    def test_identical_is_one(self):
        sk = ByteSketch()
        data = RandPool(seed=3).randbytes(300)
        assert ByteSketch.similarity(sk.sketch(data), sk.sketch(bytes(data))) == 1.0

    def test_disjoint_is_zero(self):
        sk = ByteSketch()
        assert ByteSketch.similarity(sk.sketch(b"A" * 64), sk.sketch(b"B" * 64)) == 0.0

    def test_deterministic_across_instances(self):
        """Sketches from two instances must compare: fixed hash family."""
        data = RandPool(seed=5).randbytes(200)
        assert np.array_equal(ByteSketch().sketch(data), ByteSketch().sketch(data))

    def test_shape_and_dtype(self):
        sig = ByteSketch().sketch(b"0123456789")
        assert sig.shape == (PERMS,)
        assert sig.dtype == np.uint64

    @pytest.mark.parametrize("short", [b"", b"a", b"ab", b"abc"])
    def test_adversarial_sub_gram_inputs(self, short):
        """No 4-gram: matches the exact rule (both empty = 1.0, one empty = 0.0)."""
        sk = ByteSketch()
        assert ByteSketch.similarity(sk.sketch(short), sk.sketch(b"")) == 1.0
        assert ByteSketch.similarity(sk.sketch(short), sk.sketch(b"abcdefgh")) == 0.0

    def test_adversarial_uniform_bytes(self):
        """One distinct gram: duplicates must not skew the min."""
        sk = ByteSketch()
        assert ByteSketch.similarity(sk.sketch(b"\x00" * 10), sk.sketch(b"\x00" * 5000)) == 1.0

    def test_adversarial_large_input_blocked(self):
        """Larger than one hashing block: same result as the exact min over all grams."""
        sk = ByteSketch()
        big = RandPool(seed=9).randbytes(200_000)
        tail = big[-50_000:]
        exact = _jaccard(_grams_set(big), _grams_set(tail))
        est = ByteSketch.similarity(sk.sketch(big), sk.sketch(tail))
        assert abs(est - exact) <= _TOLERANCE


class TestSketchMany:
    def test_matches_single_sketch(self):
        """Batched rows equal per-seed sketches: boundary grams must not leak."""
        rng = RandPool(seed=8)
        sizes = [0, 1, 3, 4, 5, 64, 2, 300, BLOCK - 1, BLOCK + GRAM, 7, 9000, 4]
        seeds = [rng.randbytes(n) for n in sizes] + [b"ABCDE", b"WXYZ", b"ABCDE"]
        sk = ByteSketch()
        many = sk.sketch_many(seeds)
        for row, seed in zip(many, seeds, strict=True):
            assert np.array_equal(row, sk.sketch(seed)), len(seed)

    def test_boundary_gram_excluded(self):
        """'ABCDE'+'WXYZ' must not contain the straddling gram 'DEWX'."""
        sk = ByteSketch()
        many = sk.sketch_many([b"ABCDE", b"WXYZ"])
        assert ByteSketch.similarity(many[1], sk.sketch(b"WXYZ")) == 1.0
        assert ByteSketch.similarity(many[0], sk.sketch(b"ABCDE")) == 1.0

    def test_empty_list(self):
        assert ByteSketch().sketch_many([]).shape == (0, PERMS)


class TestSketchIndex:
    def test_nearest_finds_parent_anywhere(self):
        rng = RandPool(seed=21)
        corpus = [rng.randbytes(256) for _ in range(300)]
        for parent in (0, 150, 299):
            child = _mutate(corpus[parent], rng, 4)
            idx, sim = SketchIndex().nearest(child, corpus)
            assert idx == parent
            assert sim > 0.5

    def test_empty_corpus(self):
        assert SketchIndex().nearest(b"abcd", []) == (-1, 0.0)

    def test_ties_pick_first(self):
        """argmax tie-break matches the old first-strict-max scan."""
        idx, sim = SketchIndex().nearest(b"zzzzzzzz", [b"AAAA", b"BBBB", b"CCCC"])
        assert (idx, sim) == (0, 0.0)

    def test_evicted_seeds_dropped(self):
        """Memory stays bounded by the live corpus, not by every seed ever seen."""
        rng = RandPool(seed=4)
        index = SketchIndex()
        old = [rng.randbytes(64) for _ in range(50)]
        index.nearest(b"probe-data", old)
        new = [rng.randbytes(64) for _ in range(10)]
        index.nearest(b"probe-data", new)
        assert len(index) == len(new)

    def test_corpus_change_reflected(self):
        """Replacing a seed in place must not serve its stale sketch."""
        index = SketchIndex()
        corpus = [b"A" * 32, b"B" * 32]
        assert index.nearest(b"B" * 32, corpus)[0] == 1
        corpus[1] = b"C" * 32
        assert index.nearest(b"B" * 32, corpus) == (0, 0.0)
