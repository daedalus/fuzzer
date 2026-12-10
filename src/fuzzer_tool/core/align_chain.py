"""Homology of two inputs: anchored global alignment and the offset map.

``align(..., Mode.GLOBAL)`` is O(n*m). Related inputs share long exact runs, so
large pairs are aligned seed-and-extend and the DP only runs in the gaps::

    a   HHHHHHHH....BBBBBBBB........TTTT          unique 8-mers in both (numpy)
    b   HHHHHHHH..INS..BBBBBBBB..TTTT       ──►   exact runs, chained co-linear
        └─run 1─┘     └─run 2─┘                   DP only between the runs

    ``Homology`` keeps the exact runs; ``to_b(i)`` maps a cut in a to the
    matching cut in b, so ``a[:i] + b[to_b(i):]`` joins homologous halves.

Unrelated or periodic inputs have no unique shared k-mer: the single gap is then
over the cell cap and comes back ``Fit.COARSE`` (memory stays bounded).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import TYPE_CHECKING

import numpy as np

from fuzzer_tool.core.local_align import (
    GAP_EXTEND,
    GAP_OPEN,
    MATCH,
    MAX_CELLS,
    MISMATCH,
    Alignment,
    Fit,
    Mode,
    align,
)

if TYPE_CHECKING:
    from fuzzer_tool.core.rand_pool import RandPool

# One anchor k-mer packs into a uint64.
ANCHOR_K = 8

# Direct DP table before anchoring is tried: ~256 x 256, a few ms.
DIRECT_CELLS = 1 << 16

# Longest runs kept for chaining: the O(r^2) chain DP is bounded.
MAX_RUNS = 1 << 10

# Inputs above this skip anchoring: k-mer arrays are 8 bytes per input byte.
MAX_CHAIN_BYTES = 1 << 20

# Shortest exact run a Homology keeps; shorter ones are chance matches.
MIN_RUN = 4

Run = tuple[int, int, int]  # (a_start, b_start, length)
Span = tuple[int, int]

_CIGAR = re.compile(r"(\d+)([MXID])")
_PER_BYTE = {"M": MATCH, "X": MISMATCH}


def align_global(a: bytes, b: bytes, *, max_cells: int = MAX_CELLS) -> Alignment:
    """End-to-end alignment of *b* against *a*; anchored when the DP is too big.

    Every DP table (the direct one, or one per gap between anchors) stays under
    *max_cells*; what does not fit becomes a coarse D+I edit.
    """
    direct = align(a, b, Mode.GLOBAL, max_cells=min(DIRECT_CELLS, max_cells))
    if direct.fit is Fit.EXACT:
        return direct

    runs = _chain(_anchor_runs(a, b)) if max(len(a), len(b)) <= MAX_CHAIN_BYTES else []
    if not runs:
        return align(a, b, Mode.GLOBAL, max_cells=max_cells)

    return _stitch(a, b, runs, max_cells)


class Homology:
    """Exact-match runs of an alignment, with a cut-point map from a to b."""

    __slots__ = ("_a0", "_cum", "runs")

    def __init__(self, runs: tuple[Run, ...]):
        self.runs = runs
        self._a0 = [r[0] for r in runs]

        # Cut points per run: length + 1 (both ends included).
        self._cum = [0]
        for _, _, n in runs:
            self._cum.append(self._cum[-1] + n + 1)

    @classmethod
    def of(cls, al: Alignment, min_run: int = MIN_RUN) -> Homology:
        """Exact (``M``) runs of at least *min_run* bytes of *al*."""
        i, j = al.parent_span[0], al.crash_span[0]
        runs: list[Run] = []
        for count, op in _CIGAR.findall(al.cigar):
            n = int(count)
            if op == "M" and n >= min_run:
                runs.append((i, j, n))
            if op != "I":
                i += n
            if op != "D":
                j += n

        return cls(tuple(runs))

    def to_b(self, i: int) -> int | None:
        """Offset in b matching cut *i* of a, or None inside an unmatched region."""
        k = bisect_right(self._a0, i) - 1
        if k < 0:
            return None

        a0, b0, n = self.runs[k]
        return b0 + (i - a0) if i <= a0 + n else None

    def pick(self, rng: RandPool) -> Span | None:
        """A random matched cut ``(i, j)``, uniform over cut points; None if no runs."""
        if not self.runs:
            return None

        r = rng.randint(0, self._cum[-1] - 1)
        k = bisect_right(self._cum, r) - 1
        a0, b0, _ = self.runs[k]
        off = r - self._cum[k]
        return a0 + off, b0 + off


def _kmers(data: bytes) -> np.ndarray:
    """Every ANCHOR_K-byte window of *data* as one uint64."""
    win = np.lib.stride_tricks.sliding_window_view(np.frombuffer(data, np.uint8), ANCHOR_K)
    return np.ascontiguousarray(win).view(np.uint64).ravel()


def _unique(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(k-mer, first position) of the k-mers that occur once in *data*."""
    kmers, pos, count = np.unique(_kmers(data), return_index=True, return_counts=True)
    once = count == 1
    return kmers[once], pos[once]


def _anchor_runs(a: bytes, b: bytes) -> np.ndarray:
    """Exact runs from k-mers unique in both inputs, as rows (a, b, length).

    Consecutive unique k-mers on one diagonal are one run: ``AAAAAAAAAA`` is
    three anchors of 8 but a single run of 10.
    """
    if min(len(a), len(b)) < ANCHOR_K:
        return np.empty((0, 3), np.int64)

    ka, pa = _unique(a)
    kb, pb = _unique(b)
    _, xa, xb = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    sa, sb = pa[xa].astype(np.int64), pb[xb].astype(np.int64)
    order = np.argsort(sa)
    sa, sb = sa[order], sb[order]

    # A run continues while both positions advance by one.
    start = np.ones(sa.size, bool)
    start[1:] = (np.diff(sa) != 1) | (np.diff(sb) != 1)
    first = np.flatnonzero(start)
    length = np.diff(np.append(first, sa.size)) + ANCHOR_K - 1

    return np.column_stack((sa[first], sb[first], length))


def _chain(runs: np.ndarray) -> list[Run]:
    """Heaviest co-linear subset of *runs*: no overlap in either input."""
    if runs.shape[0] > MAX_RUNS:
        runs = runs[np.argsort(-runs[:, 2], kind="stable")[:MAX_RUNS]]
    if runs.shape[0] == 0:
        return []

    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    sa, sb, ln = runs[:, 0], runs[:, 1], runs[:, 2]
    ea, eb = sa + ln, sb + ln
    best = ln.copy()
    prev = np.full(len(ln), -1, np.int64)

    for i in range(1, len(ln)):
        # Candidates are j < i only; restrict the mask to the prefix.
        ok = (ea[:i] <= sa[i]) & (eb[:i] <= sb[i])
        if not ok.any():
            continue
        cand = np.where(ok, best[:i], -1)
        j = int(np.argmax(cand))
        best[i] = ln[i] + cand[j]
        prev[i] = j

    out: list[Run] = []
    k = int(np.argmax(best))
    while k >= 0:
        out.append((int(sa[k]), int(sb[k]), int(ln[k])))
        k = int(prev[k])

    out.reverse()
    return out


def _stitch(a: bytes, b: bytes, runs: list[Run], max_cells: int) -> Alignment:
    """Chain the runs and the aligned gaps between them into one Alignment."""
    ops: list[tuple[int, str]] = []
    fit = Fit.ANCHORED
    ia = ib = 0

    for sa, sb, n in [*runs, (len(a), len(b), 0)]:
        gap = align(a[ia:sa], b[ib:sb], Mode.GLOBAL, max_cells=max_cells)
        if gap.fit is Fit.COARSE:
            fit = Fit.COARSE
        ops.extend((int(c), op) for c, op in _CIGAR.findall(gap.cigar))
        if n:
            ops.append((n, "M"))
        ia, ib = sa + n, sb + n

    ops = _merge_ops(ops)
    edits, dels = _spans(ops)
    cigar = "".join(f"{n}{op}" for n, op in ops)

    return Alignment(_score(ops), (0, len(a)), (0, len(b)), cigar, edits, dels, fit)


def _merge_ops(ops: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Join neighbouring runs of one op: [(3,'M'),(2,'M')] -> [(5,'M')]."""
    out: list[tuple[int, str]] = []
    for n, op in ops:
        if out and out[-1][1] == op:
            out[-1] = (out[-1][0] + n, op)
            continue
        out.append((n, op))

    return out


def _score(ops: list[tuple[int, str]]) -> int:
    """Affine score of a run list: each I or D run pays one open."""
    total = 0
    for n, op in ops:
        if op in _PER_BYTE:
            total += n * _PER_BYTE[op]
            continue
        total += GAP_OPEN + (n - 1) * GAP_EXTEND

    return total


def _spans(ops: list[tuple[int, str]]) -> tuple[tuple[Span, ...], tuple[int, ...]]:
    """Crash-side edit spans (X, I) and deletion offsets (D) of a run list."""
    edits: list[Span] = []
    dels: list[int] = []
    j = 0
    for n, op in ops:
        if op == "D":
            dels.append(j)
            continue
        if op != "M":
            if edits and edits[-1][1] == j:
                edits[-1] = (edits[-1][0], j + n)
            else:
                edits.append((j, j + n))
        j += n

    return tuple(edits), tuple(dels)
