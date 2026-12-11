"""ByteEdgeCpa: which input bytes steer which edges, from mutants already run.

ChipWhisperer CPA (``analyzer/cpa.py``) correlates a leakage hypothesis with a
power trace in one pass over five running sums. Here the hypothesis is a
mutant byte, the trace an edge's hit count, and the trace set every clean
mutant of one parent seed::

    parent   H E A D 0 0 L E N
    mutant   H E A D 0 0 L E 9     h = mutant - parent (0 on most bytes)
    counts   e100:3  e200:1        t = hit count (0 when not hit)

    rho(i, e) = (n·Σht − Σh·Σt) / sqrt((n·Σh² − (Σh)²) · (n·Σt² − (Σt)²))

Byte *i* is hot when ``max_e |rho|`` clears ``tanh(Z / sqrt(n − 3))`` (Fisher
z, ``Z`` = 4.5 as in TVLA). Zero extra executions.

Exact: h and t are small ints, so every sum is an exact int64 and the
variance terms cannot cancel. Shifting by the parent (Pearson is
shift-invariant) keeps h sparse: unchanged bytes skip the update. An edge
first hit at run k had zero hits before it, which a fresh zero column
already sums exactly.

Bounded: ``MAX_SEEDS`` LRU seeds × ``MAX_OFFSETS`` × ``MAX_EDGES`` int64.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

MAX_OFFSETS = 128  # leading bytes tracked per seed
MAX_EDGES = 256  # first-seen edge columns per seed
MAX_SEEDS = 16  # LRU parents: 16 × 128 × 256 × 8 B = 4 MiB
MIN_OBS = 64  # mutants before a seed reports
MAX_OBS = 1 << 20  # n² · 255² stays inside int64
COUNT_CAP = 255  # hit counts clipped: keeps Σt² inside int64
REFRESH = 32  # observations between hot-set recomputes
Z_CRIT = 4.5  # TVLA threshold (~1e-5 two-sided per pair)


class _Acc:
    """Running CPA sums for the mutants of one parent seed."""

    def __init__(self, parent: bytes) -> None:
        base = np.frombuffer(parent[:MAX_OFFSETS], dtype=np.uint8)
        self.neg_base = np.zeros(MAX_OFFSETS, dtype=np.int64)
        self.neg_base[: base.size] -= base
        self.n = 0
        self.sh = np.zeros(MAX_OFFSETS, dtype=np.int64)
        self.sh2 = np.zeros(MAX_OFFSETS, dtype=np.int64)
        self.st = np.zeros(MAX_EDGES, dtype=np.int64)
        self.st2 = np.zeros(MAX_EDGES, dtype=np.int64)
        self.sth = np.zeros((MAX_OFFSETS, MAX_EDGES), dtype=np.int64)
        self.ids = np.empty(0, dtype=np.int64)  # sorted edge ids
        self.cols = np.empty(0, dtype=np.int64)  # column of ids[j]
        self.hot: np.ndarray | None = None
        self.hot_n = 0

    def add(self, mutant: bytes, ids: np.ndarray, counts: np.ndarray) -> None:
        """Fold one mutant's bytes and hit counts into the sums."""
        if self.n >= MAX_OBS:
            return

        # h: mutant minus parent; a missing byte reads as 0.
        h = self.neg_base.copy()
        m = np.frombuffer(mutant[:MAX_OFFSETS], dtype=np.uint8)
        h[: m.size] += m
        cols, t = self._columns(ids, counts)
        self.n += 1

        self.st[cols] += t
        self.st2[cols] += t * t

        # Only changed bytes move Σh, Σh², Σht.
        rows = np.flatnonzero(h)
        if rows.size == 0:
            return
        hr = h[rows]
        self.sh[rows] += hr
        self.sh2[rows] += hr * hr
        self.sth[np.ix_(rows, cols)] += np.outer(hr, t)

    def _columns(self, ids: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map edge ids to columns, admitting new ones while room is left."""
        j, known = self._lookup(ids)
        if not known.all() and self.cols.size < MAX_EDGES:
            self._admit(ids[~known])
            j, known = self._lookup(ids)

        t = np.minimum(counts[known], COUNT_CAP).astype(np.int64)
        return self.cols[j[known]], t

    def _lookup(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j = np.searchsorted(self.ids, ids)
        if self.ids.size == 0:
            return j, np.zeros(ids.size, dtype=bool)
        jc = np.minimum(j, self.ids.size - 1)
        return jc, self.ids[jc] == ids

    def _admit(self, new: np.ndarray) -> None:
        k = self.cols.size
        new = new[: MAX_EDGES - k]
        ids = np.concatenate((self.ids, new))
        cols = np.concatenate((self.cols, np.arange(k, k + new.size, dtype=np.int64)))
        order = np.argsort(ids, kind="stable")
        self.ids, self.cols = ids[order], cols[order]

    def rho(self) -> np.ndarray:
        """Pearson matrix (offset × column); 0 where either side is constant."""
        n = self.n
        vh = (n * self.sh2 - self.sh * self.sh).astype(np.float64)
        vt = (n * self.st2 - self.st * self.st).astype(np.float64)
        cov = (n * self.sth - np.outer(self.sh, self.st)).astype(np.float64)
        den = np.sqrt(np.outer(vh, vt))
        out = np.zeros_like(cov)
        np.divide(cov, den, out=out, where=den > 0)
        return out

    def hot_offsets(self) -> np.ndarray:
        """Sorted offsets whose best |rho| clears the Fisher-z bar (cached)."""
        if self.hot is not None and self.n - self.hot_n < REFRESH:
            return self.hot

        bar = math.tanh(Z_CRIT / math.sqrt(self.n - 3))
        best = np.abs(self.rho()).max(axis=1)
        self.hot = np.flatnonzero(best >= bar)
        self.hot_n = self.n
        return self.hot


class ByteEdgeCpa:
    """Per-parent streaming byte->edge correlation (bounded LRU of seeds)."""

    def __init__(self) -> None:
        self._accs: OrderedDict[str, _Acc] = OrderedDict()
        self._mature = False

    def __len__(self) -> int:
        return len(self._accs)

    def observe(
        self, key: str, parent: bytes, mutant: bytes, ids: np.ndarray, counts: np.ndarray
    ) -> None:
        """Fold one clean mutant of *parent* (filed under *key*)."""
        acc = self._accs.get(key)
        if acc is None:
            acc = self._accs[key] = _Acc(parent)
            if len(self._accs) > MAX_SEEDS:
                self._accs.popitem(last=False)
        else:
            self._accs.move_to_end(key)

        acc.add(mutant, ids, counts)
        self._mature = self._mature or acc.n >= MIN_OBS

    def ready(self) -> bool:
        """Whether any seed has reached ``MIN_OBS`` mutants."""
        return self._mature

    def hot(self, key: str) -> np.ndarray | None:
        """Sorted hot offsets of *key*; None while unknown or immature."""
        acc = self._accs.get(key)
        if acc is None or acc.n < MIN_OBS:
            return None
        return acc.hot_offsets()

    def rho(self, key: str, offset: int, edge: int) -> float:
        """Pearson rho of byte *offset* and *edge* under *key*; 0 if unknown."""
        acc = self._accs.get(key)
        if acc is None or acc.n < 2:
            return 0.0
        j = np.flatnonzero(acc.ids == edge)
        if j.size == 0:
            return 0.0
        return float(acc.rho()[offset, acc.cols[j[0]]])

    def edges(self, key: str) -> int:
        """Edge columns in use for *key* (0 when unknown)."""
        acc = self._accs.get(key)
        return 0 if acc is None else int(acc.cols.size)
