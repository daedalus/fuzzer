"""Int-indexed LIKELIHOOD distance: ``_RevGraph`` + ``_edge_bits`` + ``_harmonic_dijkstra``.

Blocks are renumbered 0..n-1 once per CFG (flat reverse adjacency, cached
across ``reweight`` calls); edge costs and the reverse Dijkstra then index
lists instead of per-edge dicts and per-target sets.
Oracle: verbatim copies of the dict-based ``_branch_bits`` /
``_harmonic_dijkstra`` they replaced. Results must match exactly (same float
sums: targets are visited in the same order).
"""

import gc
import heapq
import math
import random
import weakref

import pytest

from fuzzer_tool.core.analyzers.analyzer_distance import (
    DistanceMetric,
    TargetDistance,
    _edge_bits,
    _harmonic_dijkstra,
    _likelihood_values,
    _rev_graph,
    _RevGraph,
)
from fuzzer_tool.core.cfg import BasicBlock, FunctionCFG
from fuzzer_tool.core.dominators import predecessors

SEEDS = range(20)


# --- oracle: dict-based implementations prior to the int-index port --------


def _ref_dijkstra(preds, tbbs, bits):
    sum_inv, count = {}, {}
    for t in tbbs:
        done = set()
        heap = [(0.0, t)]
        while heap:
            d, cur = heapq.heappop(heap)
            if cur in done:
                continue
            done.add(cur)
            sum_inv[cur] = sum_inv.get(cur, 0.0) + 1.0 / (1.0 + d)
            count[cur] = count.get(cur, 0) + 1
            for pred in preds.get(cur, ()):
                if pred not in done:
                    heapq.heappush(heap, (d + bits[(pred, cur)], pred))
    return sum_inv, count


def _ref_branch_bits(cfg, hits):
    blocks = cfg.blocks
    bits = {}
    for u, blk in blocks.items():
        succ = set(blk.successors)
        counts = {v: hits.get(v, 0) if v in blocks else 0 for v in succ}
        total = sum(counts.values()) + len(succ)
        for v, c in counts.items():
            bits[(u, v)] = math.log2(total / (c + 1))
    return bits


def _ref_likelihood(cfg, tbbs, hits):
    sum_inv, count = _ref_dijkstra(predecessors(cfg), tbbs, _ref_branch_bits(cfg, hits))
    return {b: count[b] / sum_inv[b] for b in count}


# --- graph generators ------------------------------------------------------


def _cfg_like(rng: random.Random, n: int) -> dict[int, list[int]]:
    """CFG-shaped successor lists: fall-throughs, 2-way branches, switches."""
    succ = {}
    for b in range(n):
        r = rng.random()
        if r < 0.55:
            s = [b + 1]
        elif r < 0.9:
            s = [b + 1, rng.randrange(n)]
        else:
            s = [rng.randrange(n) for _ in range(rng.choice([3, 4, 8]))]
        succ[b * 16] = [x * 16 for x in s if x < n]
    return succ


def _fn_cfg(succ) -> FunctionCFG:
    blocks = {a: BasicBlock(start=a, end=a + 1, successors=list(s)) for a, s in succ.items()}
    return FunctionCFG(name="fn", start=min(succ), end=max(succ) + 1, blocks=blocks)


def _case(seed):
    """Random CFG (with an out-of-function, duplicated successor), targets, hits."""
    rng = random.Random(seed)
    succ = _cfg_like(rng, rng.choice([8, 64, 300]))
    succ[0] = [*succ[0], 0xDEAD0, 0xDEAD0]
    tbbs = set(rng.sample(sorted(succ), rng.choice([1, 2, 5])))
    hits = {b: rng.choice([0, 1, 7, 1000]) for b in succ if rng.random() < 0.7}
    hits[0xDEAD0] = 99  # out-of-function hits must be ignored
    return _fn_cfg(succ), tbbs, hits


def _preds_of_rg(rg):
    """Per-id predecessor lists, from the flat layout."""
    return [rg.flat[rg.ptr[c] : rg.ptr[c + 1]] for c in range(len(rg.nodes))]


def _edge_map(rg, wflat):
    """(u, v) block pair -> cost, from per-slot costs."""
    pairs = [(p, c) for c, ps in enumerate(_preds_of_rg(rg)) for p in ps]
    return {(rg.nodes[u], rg.nodes[v]): w for (u, v), w in zip(pairs, wflat, strict=True)}


def _rg_of_succ(succ, extra=()):
    """_RevGraph over plain successor lists; *extra* nodes get ids too."""
    nodes = list(dict.fromkeys([*succ, *extra]))
    ids = {b: i for i, b in enumerate(nodes)}
    preds = [[] for _ in nodes]
    for u, ss in succ.items():
        for v in ss:
            if v in ids:
                preds[ids[v]].append(ids[u])
    return _RevGraph(ids, preds)


def _dijkstra(succ, tbbs, bits):
    """Port on dict costs, back to the oracle's node-keyed dicts."""
    rg = _rg_of_succ(succ, tbbs)
    nodes = rg.nodes
    wflat = [bits[(nodes[p], nodes[c])] for c, ps in enumerate(_preds_of_rg(rg)) for p in ps]
    sum_inv, count, reached = _harmonic_dijkstra(rg, tbbs, wflat)
    assert sorted(reached) == [i for i, c in enumerate(count) if c]
    return {nodes[i]: sum_inv[i] for i in reached}, {nodes[i]: count[i] for i in reached}


def _preds_dict(succ):
    preds = {b: [] for b in succ}
    for u, ss in succ.items():
        for v in ss:
            if v in preds:
                preds[v].append(u)
    return preds


# --- control (Hard Rule 46): the oracle must agree with itself -------------


@pytest.mark.parametrize("seed", SEEDS)
def test_control_oracle_self(seed):
    cfg, tbbs, hits = _case(seed)
    assert _ref_likelihood(cfg, tbbs, hits) == _ref_likelihood(cfg, tbbs, hits)


# --- differential vs oracle ------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_of_cfg_matches_predecessors(seed):
    """Same reverse edges (duplicates and order kept) as ``dominators.predecessors``."""
    cfg, _tbbs, _hits = _case(seed)
    rg = _RevGraph.of_cfg(cfg)
    got = {rg.nodes[c]: [rg.nodes[p] for p in ps] for c, ps in enumerate(_preds_of_rg(rg))}
    assert got == predecessors(cfg)


@pytest.mark.parametrize("seed", SEEDS)
def test_edge_bits_matches_branch_bits(seed):
    """Id-space costs equal the dict-based ``_branch_bits`` exactly."""
    cfg, _tbbs, hits = _case(seed)
    ref = {e: w for e, w in _ref_branch_bits(cfg, hits).items() if e[1] in cfg.blocks}
    rg = _RevGraph.of_cfg(cfg)
    assert _edge_map(rg, _edge_bits(rg, rg.branch_shape(cfg), hits)) == ref


@pytest.mark.parametrize("seed", SEEDS)
def test_likelihood_matches_oracle(seed):
    """Full path, fresh and cached index; two hit maps on one cache."""
    cfg, tbbs, hits = _case(seed)
    cache: dict = {}
    for h in ({}, hits):
        ref = _ref_likelihood(cfg, tbbs, h)
        assert _likelihood_values(cfg, tbbs, h) == ref
        assert _likelihood_values(cfg, tbbs, h, cache=cache) == ref


def test_edge_bits_no_hits_is_laplace_prior():
    """No hits: fall-through 0 bits, 2-way 1 bit, 4-way 2 bits."""
    cfg = _fn_cfg({0: [1], 1: [2, 3], 2: [3, 4, 5, 6], 3: [], 4: [], 5: [], 6: []})
    rg = _RevGraph.of_cfg(cfg)
    got = _edge_map(rg, _edge_bits(rg, rg.branch_shape(cfg), {}))
    assert got[(0, 1)] == 0.0
    assert got[(1, 2)] == got[(1, 3)] == 1.0
    assert {got[(2, v)] for v in (3, 4, 5, 6)} == {2.0}


# --- cache -----------------------------------------------------------------


def test_rev_graph_cached_per_cfg():
    """reweight reuses the index: same cfg object, same _RevGraph."""
    cfg = _fn_cfg({0: [1], 1: []})
    cache: dict = {}
    assert _rev_graph(cache, cfg) is _rev_graph(cache, cfg)


def test_reweight_reuses_index():
    """LIKELIHOOD TargetDistance builds the index once, then reweight reuses it."""
    cfg = _fn_cfg({0: [1, 2], 1: [3], 2: [3], 3: []})
    td = TargetDistance("/nonexistent", targets=["fn"], metric=DistanceMetric.LIKELIHOOD)
    td.functions = {"fn": (cfg.start, cfg.end)}
    td._func_addrs_sorted = [(cfg.start, "fn")]
    td.target_addrs = {3}
    td._cfgs = {"fn": cfg}
    td._compute_bb_values()
    rg = td._rev_graphs["fn"][1]

    td.reweight({1: 50})
    assert td._rev_graphs["fn"][1] is rg
    assert td._bb_value[0] == _ref_likelihood(cfg, {3}, {1: 50})[0]


# --- adversarial -----------------------------------------------------------


def test_adversarial_rev_graph_swapped_cfg_rebuilds():
    """A new cfg under the same name must not reuse the old index."""
    old = _fn_cfg({0: [1], 1: []})
    new = _fn_cfg({0: [2], 1: [2], 2: []})
    cache: dict = {}
    stale = _rev_graph(cache, old)
    fresh = _rev_graph(cache, new)
    assert fresh is not stale
    assert fresh.nodes == [0, 1, 2]


def test_adversarial_no_reference_cycle():
    """The cached valuer must not tie TargetDistance into a cycle (ELF bytes kept)."""
    gc.disable()
    try:
        td = TargetDistance("/nonexistent", targets=["fn"], metric=DistanceMetric.LIKELIHOOD)
        td.reweight({})
        ref = weakref.ref(td)
        del td
        assert ref() is None
    finally:
        gc.enable()


ADVERSARIAL = {
    "self_loop": ({0: [0, 1], 1: [1]}, {1}),
    "duplicate_edges": ({0: [1, 1, 1], 1: []}, {1}),
    "cycle": ({0: [1], 1: [2], 2: [0]}, {2}),
    "target_unreachable": ({0: [1], 1: [], 2: []}, {2}),
    "target_without_edges": ({0: [1], 1: []}, {99}),
    "no_targets": ({0: [1], 1: []}, set()),
    "all_targets": ({0: [1], 1: [0]}, {0, 1}),
}


@pytest.mark.parametrize("name", sorted(ADVERSARIAL))
def test_adversarial_shapes(name):
    succ, tbbs = ADVERSARIAL[name]
    bits = {(u, v): 1.0 for u, ss in succ.items() for v in ss}
    assert _dijkstra(succ, tbbs, bits) == _ref_dijkstra(_preds_dict(succ), tbbs, bits)


def test_adversarial_zero_weight_cycle():
    """0-bit fall-throughs around a loop: stale entries must not re-settle."""
    succ = {0: [1], 1: [2], 2: [0, 3], 3: []}
    bits = {(0, 1): 0.0, (1, 2): 0.0, (2, 0): 1.0, (2, 3): 1.0}
    got = _dijkstra(succ, {3}, bits)
    assert got == _ref_dijkstra(_preds_dict(succ), {3}, bits)
    assert got[1] == {0: 1, 1: 1, 2: 1, 3: 1}


# --- falsification: the oracle comparison can fail -------------------------


def test_falsification_hits_change_detected():
    """Different hits must change the values, else equality proves nothing."""
    cfg, tbbs, hits = _case(3)
    assert _likelihood_values(cfg, tbbs, hits) != _ref_likelihood(cfg, tbbs, {})
