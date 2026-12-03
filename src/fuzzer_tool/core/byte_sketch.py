"""Byte 4-gram MinHash sketches: O(P) similarity instead of O(n·m) edit distance.

A seed is its set of 4-byte grams; two seeds are close when their Jaccard is
high. A sketch is computed once per seed (O(n·P)), after which a comparison is
O(P) regardless of seed size::

    gram(i)   = data[i:i+4] packed big-endian       b"ABCD" -> 0x41424344
    sig[p]    = min over grams g of (a_p * g + b_p) mod 2^64
    sim(s, t) = #{p : sig_s[p] == sig_t[p]} / P     ~ Jaccard(s, t), sd <= 1/(2*sqrt(P))

Same hash family as ``edge_tracker.MinHashLSH`` (edge sets); this one sketches
bytes. A seed shorter than one gram has no grams: its sketch is all-sentinel,
so two such seeds compare 1.0 and one against a real seed 0.0, matching exact
Jaccard on empty sets.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from fuzzer_tool.core.rand_pool import RandPool

GRAM = 4
PERMS = 64
# Fixed: sketches from different instances and runs must compare.
SKETCH_SEED = 0xB17E5
# Grams hashed per block: PERMS * BLOCK * 8 bytes = 4 MiB peak, any input size.
BLOCK = 1 << 13
_SENTINEL = np.uint64(np.iinfo(np.uint64).max)
_U64_BYTES = 8


@cache
def _coeffs() -> tuple[np.ndarray, np.ndarray]:
    """Hash family (a odd, b) as (PERMS, 1) columns, drawn once per process."""
    raw = np.frombuffer(RandPool(seed=SKETCH_SEED).randbytes(2 * PERMS * _U64_BYTES), np.uint64)
    a = (raw[:PERMS] | np.uint64(1)).reshape(PERMS, 1)
    b = raw[PERMS:].reshape(PERMS, 1).copy()
    return a, b


def _grams(data: bytes) -> np.ndarray:
    """Packed 4-grams of *data* (duplicates kept: they cannot change a min)."""
    v = np.frombuffer(data, np.uint8).astype(np.uint64)
    return (v[:-3] << 24) | (v[1:-2] << 16) | (v[2:-1] << 8) | v[3:]


class ByteSketch:
    """MinHash signature of a byte string's 4-gram set."""

    def __init__(self) -> None:
        self._a, self._b = _coeffs()

    def sketch(self, data: bytes) -> np.ndarray:
        """Signature of *data*: ``PERMS`` uint64 values."""
        out = np.full(PERMS, _SENTINEL, dtype=np.uint64)
        if len(data) < GRAM:
            return out

        # Blocked so the (PERMS, grams) product stays bounded for large seeds.
        grams = _grams(data)
        for lo in range(0, grams.size, BLOCK):
            blk = self._a * grams[lo : lo + BLOCK]
            blk += self._b
            np.minimum(out, blk.min(axis=1), out=out)
        return out

    def sketch_many(self, seeds: list[bytes]) -> np.ndarray:
        """(len(seeds), PERMS) signatures; row i equals ``sketch(seeds[i])``.

        Small seeds are packed into shared blocks and min-reduced per seed
        segment, so a cold corpus costs a few numpy calls per block instead
        of several per seed.
        """
        out = np.full((len(seeds), PERMS), _SENTINEL, dtype=np.uint64)
        batch: list[int] = []
        size = 0
        for i, s in enumerate(seeds):
            n = len(s) - GRAM + 1
            if n <= 0:
                continue
            if n > BLOCK:
                out[i] = self.sketch(s)
                continue
            if size + n > BLOCK:
                self._fill(out, seeds, batch)
                batch, size = [], 0
            batch.append(i)
            size += n

        self._fill(out, seeds, batch)
        return out

    def _fill(self, out: np.ndarray, seeds: list[bytes], batch: list[int]) -> None:
        """Sketch seeds[batch] (each >= GRAM bytes) in one block into out[batch]."""
        if not batch:
            return

        # Concatenate, then drop the GRAM-1 grams straddling each seed boundary.
        #   seeds "ABCDE" "WXYZ" -> grams ABCD BCDE [CDEW DEWX EWXY] WXYZ
        lens = np.fromiter((len(seeds[i]) for i in batch), np.int64, len(batch))
        grams = _grams(b"".join(seeds[i] for i in batch))
        keep = np.ones(grams.size, dtype=bool)
        ends = np.cumsum(lens)[:-1]
        keep[(ends[:, None] - np.arange(1, GRAM)).ravel()] = False

        # Segment i starts after the kept grams of seeds 0..i-1 (len - GRAM + 1 each).
        starts = np.concatenate(([0], np.cumsum(lens - GRAM + 1)[:-1]))
        blk = self._a * grams[keep]
        blk += self._b
        out[batch] = np.minimum.reduceat(blk, starts, axis=1).T

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Estimated Jaccard of two signatures, in [0, 1]."""
        return float(np.count_nonzero(a == b)) / PERMS


class SketchIndex:
    """Sketch cache over a corpus, nearest-seed lookup in one vectorized compare.

    Each seed is sketched once while it stays in the corpus; seeds that leave
    are dropped on the next lookup, so memory is bounded by the live corpus
    (N x PERMS x 8 bytes: 2.5 MiB at 5000 seeds).
    """

    def __init__(self) -> None:
        self._sk = ByteSketch()
        self._sigs: dict[bytes, np.ndarray] = {}
        self._snap: list[bytes] = []
        self._mat = np.empty((0, PERMS), dtype=np.uint64)

    def __len__(self) -> int:
        return len(self._sigs)

    def nearest(self, data: bytes, corpus: list[bytes]) -> tuple[int, float]:
        """Index of the corpus seed most similar to *data*, and its similarity.

        Ties go to the lowest index. Returns ``(-1, 0.0)`` on an empty corpus.
        """
        if not corpus:
            return -1, 0.0

        hits = np.count_nonzero(self.signatures(corpus) == self._sk.sketch(data), axis=1)
        idx = int(hits.argmax())
        return idx, float(hits[idx]) / PERMS

    def signatures(self, corpus: list[bytes]) -> np.ndarray:
        """(N, PERMS) signatures, row i for corpus[i]; rebuilt only on change.

        List equality short-circuits on identity per element, so an unchanged
        corpus costs a pointer scan; any add, remove or replacement misses. The
        same array object comes back until the corpus changes.
        """
        if self._snap == corpus:
            return self._mat

        # Sketch only seeds new since the last snapshot, all in one batch.
        old = self._sigs
        fresh = list(dict.fromkeys(s for s in corpus if s not in old))
        sigs = dict(zip(fresh, self._sk.sketch_many(fresh), strict=True))
        self._sigs = {s: old[s] if s in old else sigs[s] for s in corpus}
        self._mat = np.stack([self._sigs[s] for s in corpus])
        self._snap = list(corpus)
        return self._mat
