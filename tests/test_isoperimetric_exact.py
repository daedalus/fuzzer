"""Exact-oracle check of ``estimate_isoperimetric_profile``.

The greedy profile is a witness, so it is an upper bound on

    Φ(n) = min{|∂S| : n <= |S| <= max_n}

where max_n is the largest requested size (the greedy never grows past it).
On graphs of at most ``_MAX_EXACT_NODES`` nodes every subset is enumerated,
giving the true minimum. The greedy must never report less.
"""

import numpy as np
import pytest

from fuzzer_tool.core import target_difficulty
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.target_difficulty import estimate_isoperimetric_profile

_MAX_EXACT_NODES = 16  # 2**16 subsets: exhaustive search stays < 1 s
_RANDOM_SEEDS = range(8)
_RANDOM_NODES = 12
_EDGE_PROB = 0.3


def _exact_phi(adj: dict[int, set[int]], sizes: list[int]) -> dict[int, int]:
    """Min boundary over every subset S with n <= |S| <= max(sizes)."""
    nodes = sorted(adj)
    n = len(nodes)
    assert n <= _MAX_EXACT_NODES
    idx = {v: i for i, v in enumerate(nodes)}

    # Each undirected edge once; self-loops never cross a cut.
    pairs = sorted(
        {(min(idx[u], idx[v]), max(idx[u], idx[v])) for u in adj for v in adj[u] if u != v}
    )
    src = np.array([p[0] for p in pairs], dtype=np.int64)
    dst = np.array([p[1] for p in pairs], dtype=np.int64)

    # Row = subset bitmask; an edge is cut when exactly one end is in S.
    masks = np.arange(1 << n, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(n)) & 1).astype(np.int8)
    boundary = (bits[:, src] ^ bits[:, dst]).sum(axis=1)
    pop = bits.sum(axis=1)

    max_n = max(sizes)
    return {k: int(boundary[(pop >= k) & (pop <= max_n)].min()) for k in sizes}


def _violations(est: dict[int, int], exact: dict[int, int]) -> dict[int, tuple[int, int]]:
    """Sizes where the greedy upper bound falls below the true minimum."""
    return {k: (est[k], exact[k]) for k in est if est[k] < exact[k]}


def _grid(side: int) -> dict[int, set[int]]:
    """side x side nearest-neighbor grid, row-major labels."""
    adj: dict[int, set[int]] = {i: set() for i in range(side * side)}
    for r in range(side):
        for c in range(side):
            v = r * side + c
            if c + 1 < side:
                adj[v].add(v + 1)
                adj[v + 1].add(v)
            if r + 1 < side:
                adj[v].add(v + side)
                adj[v + side].add(v)
    return adj


def _cycle(n: int) -> dict[int, set[int]]:
    return {i: {(i - 1) % n, (i + 1) % n} for i in range(n)}


def _random_graph(seed: int) -> dict[int, set[int]]:
    """Erdős–Rényi G(n, p) driven by a seeded RandPool."""
    pool = RandPool(seed=seed)
    adj: dict[int, set[int]] = {i: set() for i in range(_RANDOM_NODES)}
    for u in range(_RANDOM_NODES):
        for v in range(u + 1, _RANDOM_NODES):
            if pool.random() < _EDGE_PROB:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def _all_sizes(adj: dict[int, set[int]], max_n: int) -> list[int]:
    return list(range(1, max_n + 1))


class TestExactOracleControl:
    """Hard Rule 46: the oracle must reproduce closed forms before it judges."""

    @pytest.mark.parametrize("side", [2, 4])
    def test_grid_balanced_cut_equals_side(self, side):
        # Balanced cut of an even side x side grid is a straight line: side edges.
        half = side * side // 2
        assert _exact_phi(_grid(side), [half]) == {half: side}

    def test_cycle_needs_two_edges(self):
        # Any proper arc of a cycle has exactly two boundary edges.
        n = 10
        sizes = _all_sizes(_cycle(n), n - 1)
        assert _exact_phi(_cycle(n), sizes) == dict.fromkeys(sizes, 2)

    def test_oracle_agrees_with_itself(self):
        adj = _random_graph(seed=0)
        sizes = _all_sizes(adj, _RANDOM_NODES // 2)
        assert _exact_phi(adj, sizes) == _exact_phi(adj, sizes)


class TestGreedyUpperBound:
    @pytest.mark.parametrize("seed", _RANDOM_SEEDS)
    def test_never_below_exact_random(self, seed):
        adj = _random_graph(seed)
        sizes = _all_sizes(adj, _RANDOM_NODES // 2)
        est = estimate_isoperimetric_profile(adj, sizes, restarts=_RANDOM_NODES, seed=seed)
        assert _violations(est, _exact_phi(adj, sizes)) == {}

    def test_never_below_exact_grid(self):
        side = 4
        adj = _grid(side)
        sizes = _all_sizes(adj, side * side // 2)
        est = estimate_isoperimetric_profile(adj, sizes, restarts=side * side, seed=0)
        assert _violations(est, _exact_phi(adj, sizes)) == {}

    def test_tight_on_cycle(self):
        # Greedy grows an arc: its boundary is the true minimum, 2.
        n = 10
        sizes = _all_sizes(_cycle(n), n - 1)
        est = estimate_isoperimetric_profile(_cycle(n), sizes, restarts=1, seed=0)
        assert est == _exact_phi(_cycle(n), sizes)


class TestFalsification:
    def test_under_reporting_greedy_is_caught(self, monkeypatch):
        # A greedy that reports one edge fewer than it found must fail the check.
        real = target_difficulty._greedy_grow_sequence

        def _broken(adj, seed, max_n):
            return [b - 1 for b in real(adj, seed, max_n)]

        monkeypatch.setattr(target_difficulty, "_greedy_grow_sequence", _broken)
        n = 10
        sizes = _all_sizes(_cycle(n), n - 1)
        est = estimate_isoperimetric_profile(_cycle(n), sizes, restarts=1, seed=0)
        assert _violations(est, _exact_phi(_cycle(n), sizes)) != {}


def test_regression_self_loop_size():
    # Lone node with a self-loop: one reachable size, nothing to cut.
    # Bug: the greedy re-added its seed via the loop and reported {1: 0, 2: 0}.
    assert estimate_isoperimetric_profile({0: {0}}, [1, 2], restarts=1, seed=0) == {1: 0}


class TestAdversarial:
    def test_disconnected_with_self_loop(self):
        # Triangle (one self-loop), 3-path, two isolated nodes; sizes past
        # every component. Greedy must omit unreachable sizes and stay >= exact.
        adj = {
            0: {0, 1, 2},
            1: {0, 2},
            2: {0, 1},
            3: {4},
            4: {3, 5},
            5: {4},
            6: set(),
            7: set(),
        }
        largest_component = 3
        sizes = _all_sizes(adj, len(adj))
        est = estimate_isoperimetric_profile(adj, sizes, restarts=len(adj), seed=0)

        assert set(est) == set(range(1, largest_component + 1))
        assert _violations(est, _exact_phi(adj, sizes)) == {}
