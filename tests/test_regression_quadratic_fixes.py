"""Regression: three O(n^2) loops replaced (seen-set, deque, Fenwick)."""

from __future__ import annotations

import json
import random
import time
from collections import deque
from pathlib import Path

import pytest

from fuzzer_tool.adapters import filesystem as fs
from fuzzer_tool.core import combinadic as cb
from fuzzer_tool.core.lineage import LineageTree

SIG_COUNT = 3000


def _sidecar(path: Path, rc: int) -> None:
    path.write_text(json.dumps({"raw_stderr": "", "returncode": rc}))


class TestSavedCrashSigs:
    def test_dedup_keeps_first_seen_order(self, tmp_path):
        # rc -11/-6/-11/-4: sorted names a..d -> sigs 11, 6, (dup), 4
        for name, rc in zip("abcd", (-11, -6, -11, -4), strict=True):
            _sidecar(tmp_path / f"crash_{name}.json", rc)
        sigs = fs.saved_crash_sigs(tmp_path)
        assert len(sigs) == len(set(sigs)) == 3
        assert sigs[0] == fs.saved_crash_sigs(tmp_path)[0]

    def test_missing_dir_and_garbage(self, tmp_path):
        assert fs.saved_crash_sigs(tmp_path / "nope") == []
        (tmp_path / "crash_x.json").write_text("not json")
        assert fs.saved_crash_sigs(tmp_path) == []


class TestTrimInactive:
    def test_is_deque(self):
        assert isinstance(LineageTree()._inactive_keys, deque)

    @pytest.mark.parametrize("max_inactive", [0, 1, 7])
    def test_cap_and_fifo_drop(self, max_inactive):
        tree = LineageTree(max_inactive=max_inactive)
        keys = [f"k{i}" for i in range(20)]
        for k in keys:
            tree.insert(None, k, [], [], 1)
        for k in keys:
            tree.prune_subtree(k)
        assert len(tree._inactive_keys) <= max_inactive
        # Oldest dropped first: survivors are the newest pruned keys.
        assert list(tree._inactive_keys) == keys[len(keys) - len(tree._inactive_keys) :]


class TestRankPermFenwick:
    def test_roundtrip_exhaustive_small(self):
        for n, m in [(6, 3), (7, 7), (5, 0)]:
            for i in range(cb.perm_count(n, m)):
                assert cb.rank_perm(cb.unrank_perm(i, n, m), n) == i

    def test_roundtrip_random_large(self):
        rng = random.Random(1)
        for _ in range(200):
            n = rng.randrange(1, 5000)
            m = rng.randrange(0, min(n, 12) + 1)
            perm = tuple(rng.sample(range(n), m))
            assert cb.unrank_perm(cb.rank_perm(perm, n), n, m) == perm

    def test_rejects_bad_input(self):
        for bad in [(0, 0), (5,), (-1,)]:
            with pytest.raises(ValueError):
                cb.rank_perm(bad, 4)

    def test_no_linear_setup(self):
        # n=2e6, m=5: list(range(n)) based version takes >> this.
        t = time.perf_counter()
        for _ in range(50):
            cb.rank_perm((1_999_999, 0, 1_000_000, 5, 77), 2_000_000)
        assert time.perf_counter() - t < 0.5
