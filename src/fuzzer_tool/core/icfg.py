"""Whole-program interprocedural CFG for K-Scheduler.

Lifts distance.py's ``_build_cfgs`` target-function restriction: every
function is decoded, its blocks become nodes, and each resolved direct
call adds a caller→callee-entry edge. Return edges are deliberately
absent — the paper's loop-removal step deletes them anyway (She, Shah,
Jana, *Effective Seed Scheduling for Fuzzing with Graph Centrality
Analysis*, S&P'22, arXiv:2203.12064 §4; the DAG conversion that performs
it is ``core/horizon.py``). ``indirect_call`` blocks carry
no static successor; the port surfaces them for a future β penalty.

Also emits the runtime probe-key table that fills the ``node_idx``
column of ``DistanceTableShm``: keys are the exact return addresses the
shim's ``__sanitizer_cov_trace_pc()`` observes (site − base, recovered
by the same REL32 scan as ``TargetDistance.pc_distance_table``), values
are ICFG node indices. A site whose containing block is undecodable is
omitted — the shim's bounds check would reject it anyway.
"""

import bisect
import logging
import struct
from array import array
from collections.abc import Sequence
from itertools import repeat

import numpy as np

from fuzzer_tool.adapters.native_scan import FlatCfgs, decode_cfgs
from fuzzer_tool.core.analyzers.analyzer_distance import _CALL_RE, CfgPool
from fuzzer_tool.core.centrality import betweenness_centrality, closeness_centrality
from fuzzer_tool.core.cfg import _MAX_INSNS_PER_FUNC, BasicBlock, FunctionCFG
from fuzzer_tool.core.mincut import min_cut, min_vertex_cut
from fuzzer_tool.core.np_sets import sorted_isin, sorted_unique

log = logging.getLogger(__name__)


class InterproceduralCFG:
    """Node-indexed whole-program ICFG.

    Nodes are basic-block start addresses in sorted order; edges are
    parallel int64 arrays suitable for ``np.bincount``-style SpMV.
    """

    def __init__(
        self,
        node_addrs: Sequence[int],
        node_funcs: list[str],
        src: np.ndarray,
        dst: np.ndarray,
        cfgs: "dict[str, FunctionCFG] | dict[str, _BlockSpan] | None",
        is_call: np.ndarray | None = None,
    ):
        # Sorted block starts, 8 B each. A list of ints plus an addr->index
        # dict kept ~1.4 GB of freed block memory pinned on ffmpeg (2.7M
        # nodes); _node_at() bisects instead.
        self.node_addrs = (
            node_addrs
            if isinstance(node_addrs, array) and node_addrs.typecode == "Q"
            else array("Q", node_addrs)
        )
        self.node_funcs = node_funcs
        self.src = src
        self.dst = dst
        self._cfgs = cfgs
        # Parallel bool array, same shape as src/dst: True where the edge is
        # a caller->callee call-graph edge (blk.callees) rather than a real
        # intraprocedural branch/fallthrough successor (blk.successors).
        # Defaults to all-False (every edge treated as a branch edge) for
        # callers -- mostly tests -- that build a purely intraprocedural
        # graph and never populated this distinction.
        self.is_call = np.zeros(len(src), dtype=bool) if is_call is None else is_call

    def _node_at(self, addr: int) -> int | None:
        """Index of the node starting exactly at *addr*, else None."""
        addrs = self.node_addrs
        i = bisect.bisect_left(addrs, addr)
        if i < len(addrs) and addrs[i] == addr:
            return i
        return None

    def release_cfgs(self) -> None:
        """Drop per-function CFGs; only probe_key_node_table() reads them.

        2.7M BasicBlock objects on ffmpeg, dead after the build.
        """
        self._cfgs = None

    @property
    def branch_src(self) -> np.ndarray:
        """Source nodes of real conditional-branch/fallthrough edges only.

        Use this (with ``branch_dst``) instead of ``src``/``dst`` for
        questions about program branching -- e.g. "did the corpus split
        this fork both ways?". ``src``/``dst`` mixes those edges with
        caller->callee call-graph edges (see ``is_call``), so an
        out-degree check against them will count an ordinary function
        call as if it were a second branch target -- concretely, a call
        to a helper that's never itself flagged "visited" (it's the
        probe, not a probed site, e.g. ``__sanitizer_cov_trace_pc``)
        looks exactly like an unreached branch sibling. ``bottleneck_edges``
        and ``centrality_scores`` deliberately keep using the full
        ``src``/``dst`` -- interprocedural reachability and whole-program
        centrality are supposed to route through calls.
        """
        return self.src[~self.is_call]

    @property
    def branch_dst(self) -> np.ndarray:
        """See ``branch_src``."""
        return self.dst[~self.is_call]

    @property
    def n_nodes(self) -> int:
        return len(self.node_addrs)

    @property
    def n_edges(self) -> int:
        return len(self.src)

    def bottleneck_edges(self, hit_addrs: set[int], target_addrs: set[int]) -> set[tuple[int, int]]:
        """Min edge cut (block-address pairs) separating *hit_addrs* from
        *target_addrs* — see ``core/mincut.py`` for the full rationale.

        *hit_addrs*/*target_addrs* are block-start addresses; any address
        this ICFG has no node for is silently ignored (matches
        ``TargetDistance``'s existing tolerance of stale/unmapped
        addresses elsewhere in this module). Returns an empty set if
        either side maps to no nodes at all, or if a node maps to both
        (nothing to separate).
        """
        sources = {i for a in hit_addrs if (i := self._node_at(a)) is not None}
        sinks = {i for a in target_addrs if (i := self._node_at(a)) is not None}
        sources -= sinks
        if not sources or not sinks:
            return set()
        edges = list(zip(self.src.tolist(), self.dst.tolist(), strict=True))
        _, cut = min_cut(self.n_nodes, edges, sources, sinks)
        return {(self.node_addrs[u], self.node_addrs[v]) for u, v in cut}

    def bottleneck_blocks(self, hit_addrs: set[int], target_addrs: set[int]) -> set[int]:
        """Fewest blocks separating *hit_addrs* from *target_addrs* (vertex Menger).

        Same address handling as ``bottleneck_edges``. Empty when a hit block
        has an edge straight into a target: no block between them to cut.
        """
        sources = {i for a in hit_addrs if (i := self._node_at(a)) is not None}
        sinks = {i for a in target_addrs if (i := self._node_at(a)) is not None}
        sources -= sinks
        if not sources or not sinks:
            return set()
        edges = list(zip(self.src.tolist(), self.dst.tolist(), strict=True))
        _, cut = min_vertex_cut(self.n_nodes, edges, sources, sinks)
        return {self.node_addrs[v] for v in cut}

    def cut_damage(self, entry_addr: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-node (pieces, damage) on the undirected ICFG, entry at *entry_addr*.

        See ``core/articulation.py``.

        Raises:
            ValueError: *entry_addr* is not a block start.
        """
        # Lazy: articulation -> horizon -> icfg.
        from fuzzer_tool.core.articulation import cut_damage

        entry = self._node_at(entry_addr)
        if entry is None:
            raise ValueError(f"no block starts at {entry_addr:#x}")
        return cut_damage(self.n_nodes, self.src, self.dst, entry)

    def centrality_scores(self, normalized: bool = True) -> dict[int, float]:
        """Betweenness centrality of every block, keyed by start address.

        See ``core/centrality.py`` for the algorithm and its relationship
        to dominance/min-cut. Unlike ``bottleneck_edges``, this needs no
        hit-set or target-set -- it is a property of the ICFG's structure
        alone, computed once over the whole graph. Nodes with no shortest
        path running through them (leaves, isolated blocks) are present
        in the result with score 0.0, not omitted.
        """
        edges = list(zip(self.src.tolist(), self.dst.tolist(), strict=True))
        scores = betweenness_centrality(self.n_nodes, edges, normalized=normalized)
        return {self.node_addrs[i]: s for i, s in enumerate(scores)}

    def closeness_scores(self) -> dict[int, float]:
        """Out-closeness of every block, keyed by start address.

        High score: the block reaches much of the ICFG in few hops. See
        ``core/centrality.closeness_centrality``.
        """
        edges = list(zip(self.src.tolist(), self.dst.tolist(), strict=True))
        scores = closeness_centrality(self.n_nodes, edges)
        return {self.node_addrs[i]: s for i, s in enumerate(scores)}

    def line_graph(self):
        """Implicit line graph over every edge (``core/line_graph.py``), cached."""
        # Lazy: line_graph -> horizon -> icfg.
        from fuzzer_tool.core.line_graph import LineGraph

        if getattr(self, "_line_graph", None) is None:
            self._line_graph = LineGraph(self.n_nodes, self.src, self.dst)
        return self._line_graph

    def edge_pair_space(self) -> int:
        """Edge pairs a path can take: the ``__AFL_NGRAM_K=3`` coverage ceiling."""
        return self.line_graph().n_arcs

    def _edge_ids(self, pairs: set[tuple[int, int]]) -> np.ndarray:
        """Edge ids whose (src, dst) block addresses are in *pairs*; unknown ignored."""
        keys = [
            (u << _KEY_SHIFT) | v
            for a, b in pairs
            if (u := self._node_at(a)) is not None and (v := self._node_at(b)) is not None
        ]
        packed = (self.src << _KEY_SHIFT) | self.dst
        return np.flatnonzero(np.isin(packed, np.array(keys, dtype=np.int64)))

    def _addr_pair(self, e: int) -> tuple[int, int]:
        return self.node_addrs[int(self.src[e])], self.node_addrs[int(self.dst[e])]

    def edge_distances(self, target_edges: set[tuple[int, int]]) -> dict[tuple[int, int], int]:
        """Line-graph hops from each edge to the nearest target branch.

        Keys and *target_edges* are (src, dst) block addresses; edges that
        cannot reach a target are omitted. Targets are branches, not blocks:
        an edge into the target's head by another branch does not count.
        """
        dist = self.line_graph().distances(self._edge_ids(target_edges))
        return {self._addr_pair(e): int(dist[e]) for e in np.flatnonzero(dist >= 0)}

    def frontier_edges(
        self, hit_addrs: set[int], target_edges: set[tuple[int, int]]
    ) -> list[tuple[tuple[int, int], int]]:
        """Edges from hit to unhit blocks, nearest to a target branch first.

        Distance ``line_graph.UNREACHED`` (-1) sorts last.
        """
        visited = np.zeros(self.n_nodes, dtype=bool)
        hit = [i for a in hit_addrs if (i := self._node_at(a)) is not None]
        visited[hit] = True
        edges, dist = self.line_graph().frontier(visited, self._edge_ids(target_edges))
        return [(self._addr_pair(e), d) for e, d in zip(edges.tolist(), dist.tolist(), strict=True)]


class _BlockSpan:
    """One function's blocks inside a FlatCfgs; stands in for its FunctionCFG."""

    __slots__ = ("_flat", "_lo", "_hi")

    def __init__(self, flat: FlatCfgs, lo: int, hi: int):
        self._flat, self._lo, self._hi = flat, lo, hi

    def block_containing(self, addr: int) -> BasicBlock | None:
        starts = self._flat.starts
        i = bisect.bisect_right(starts, addr, self._lo, self._hi) - 1
        if i < self._lo or addr >= self._flat.ends[i]:
            return None
        return BasicBlock(start=int(starts[i]), end=int(self._flat.ends[i]))


def _decode_flat(td) -> tuple[list[str], FlatCfgs] | None:
    """Every symtab function through the native kernel; None when it cannot run.

    Order as in _decode_all_cfgs: _unique_nodes' owner pick reads it.
    """
    names = [*td._cfgs, *(n for n in sorted(td.functions) if n not in td._cfgs)]
    specs = [s for n in names if (s := td.cfg_spec(n)) is not None]

    # A segment can end inside the last function: the fallback skips it too.
    limit = len(td._elf_data)
    specs = [s for s in specs if s[0] + s[3] - s[2] <= limit]
    if not specs:
        return None

    off, kept, start, end = zip(*specs, strict=True)
    va = np.array(start, dtype=np.int64)
    size = np.array(end, dtype=np.int64) - va
    flat = decode_cfgs(td._elf_data, np.array(off, dtype=np.int64), size, va, _MAX_INSNS_PER_FUNC)
    return None if flat is None else (list(kept), flat)


def _decode_all_cfgs(td) -> dict[str, FunctionCFG]:
    """Decode every function the symtab knows, through td's on-disk CFG cache.

    Fallback for _decode_flat (no C compiler). Uncached, ffmpeg's 14M
    instructions cost 163 s of every startup. Serial:
    callers are threaded (fuzzer init), and the pool gained 3 s of 163.
    """
    cfgs: dict[str, FunctionCFG] = dict(td._cfgs)
    names = sorted(td.functions)
    td._decode_cfgs(names, CfgPool.NEVER)

    # td's order first, then symtab order: _node_table's owner pick reads it.
    for name in names:
        cfg = td._cfgs.get(name)
        if name in cfgs or cfg is None or not cfg.blocks:
            continue
        cfgs[name] = cfg
    log.info("icfg: %d functions decoded", len(cfgs))
    return cfgs


# Edge (u, v) packed as u << 32 | v: one int64 that sorts as the tuple did.
# Node counts stay far below 2**31 (ffmpeg: 2.74M).
_KEY_SHIFT = 32
_KEY_MASK = (1 << _KEY_SHIFT) - 1


def _node_table(cfgs: dict[str, FunctionCFG]) -> tuple[np.ndarray, list[str]]:
    """Sorted unique block starts, and the function each belongs to.

    A start claimed by two functions goes to the later one, as the old
    addr->func dict's last write did. Arrays, not dicts: those were ~330 B
    per block of the build peak on ffmpeg.
    """
    names = list(cfgs)
    starts = array("Q")
    owner = array("I")
    for i, cfg in enumerate(cfgs.values()):
        starts.extend(cfg.blocks)
        owner.extend(repeat(i, len(cfg.blocks)))

    return _unique_nodes(
        names, np.frombuffer(starts, dtype=np.uint64), np.frombuffer(owner, dtype=np.uint32)
    )


def _unique_nodes(
    names: list[str], flat: np.ndarray, owner: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """_node_table over parallel (block start, index into names) arrays."""
    # unique() keeps each value's first index; on the reversed array that
    # is the last occurrence.
    addrs, first = np.unique(flat[::-1], return_index=True)
    last = len(flat) - 1 - first
    owners = owner[last]
    # Object-array gather: str refs only, no int object per block.
    return addrs, np.array(names, dtype=object)[owners].tolist()


def _raw_edges(cfgs: dict[str, FunctionCFG]) -> tuple[array, array, array, array]:
    """Address pairs: (block, successor) and (block, callee entry)."""
    entry = {name: min(cfg.blocks) for name, cfg in cfgs.items()}
    bu, bv, cu, cv = array("Q"), array("Q"), array("Q"), array("Q")
    for cfg in cfgs.values():
        for blk in cfg.blocks.values():
            bu.extend(repeat(blk.start, len(blk.successors)))
            bv.extend(blk.successors)
            for callee in blk.callees:
                e = entry.get(callee)
                # caller→callee only; a resolved callee outside the decoded
                # set (e.g. libc) has no entry node to point at.
                if e is None:
                    continue
                cu.append(blk.start)
                cv.append(e)
    return bu, bv, cu, cv


def _flat_edges(td, names: list[str], flat: FlatCfgs) -> tuple[np.ndarray, ...]:
    """_raw_edges for the native decode: each distinct call target resolved once."""
    entry = {n: td.functions[n][0] for n, k in zip(names, flat.n_blocks, strict=True) if k}
    targets, which = np.unique(flat.call_to, return_inverse=True)
    callee = [entry.get(td._resolve_callee_name(t), -1) if t >= 0 else -1 for t in targets.tolist()]

    to = np.array(callee, dtype=np.int64)[which]
    known = to >= 0
    pairs = (flat.edge_u, flat.edge_v, flat.call_u[known], to[known])
    return tuple(a.astype(np.uint64) for a in pairs)


def _lookup(addrs: np.ndarray, query: array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Node index of each queried address, and whether it is a node at all."""
    q = np.frombuffer(query, dtype=np.uint64)
    pos = np.minimum(np.searchsorted(addrs, q), len(addrs) - 1)
    return pos.astype(np.int64, copy=False), addrs[pos] == q


def _edge_keys(addrs: np.ndarray, bu, bv, cu, cv) -> tuple[np.ndarray, np.ndarray]:
    """Unique packed branch and call edge keys.

    Branch successors that are not nodes are dropped; a call from a
    function's own entry block to itself (u == v) is not an edge.
    """
    u, _ = _lookup(addrs, bu)
    v, is_node = _lookup(addrs, bv)
    branch = sorted_unique((u[is_node] << _KEY_SHIFT) | v[is_node])

    u, _ = _lookup(addrs, cu)
    v, _ = _lookup(addrs, cv)
    distinct = u != v
    call = sorted_unique((u[distinct] << _KEY_SHIFT) | v[distinct])
    return branch, call


def build_interprocedural_cfg(td) -> InterproceduralCFG | None:
    """Build the whole-program ICFG from a loaded TargetDistance.

    Returns None when no function could be decoded.
    """
    if not getattr(td, "_loaded", False):
        raise ValueError("call TargetDistance.load() first")
    native = _decode_flat(td)
    if native is None:
        cfgs = _decode_all_cfgs(td)
        if not cfgs:
            return None
        node_addrs, node_funcs = _node_table(cfgs)
        raw = _raw_edges(cfgs)
    else:
        names, flat = native
        if not len(flat.starts):
            return None
        owner = np.repeat(np.arange(len(names)), flat.n_blocks)
        node_addrs, node_funcs = _unique_nodes(names, flat.starts.astype(np.uint64), owner)
        raw = _flat_edges(td, names, flat)
        first = [0, *np.cumsum(flat.n_blocks).tolist()]
        cfgs = {n: _BlockSpan(flat, first[i], first[i + 1]) for i, n in enumerate(names)}
    branch, call = _edge_keys(node_addrs, *raw)

    # A call edge and a branch edge can land on the same (u, v) pair (rare,
    # but a tail-position call whose fallthrough block starts exactly at the
    # callee is possible in theory), and a real branch must win that tie --
    # see InterproceduralCFG.is_call. Keys sort as (u, v).
    keys = sorted_unique(np.concatenate([branch, call]))
    src = keys >> _KEY_SHIFT
    dst = keys & _KEY_MASK
    is_call = ~sorted_isin(keys, branch)

    packed = array("Q")
    packed.frombytes(node_addrs.tobytes())
    return InterproceduralCFG(packed, node_funcs, src, dst, cfgs, is_call=is_call)


def _func_code(td, start: int, end: int) -> bytes | None:
    """Full code slice of [start, end) inside .text, or None when unusable."""
    if end <= start or start < td._text_start or end > td._text_end:
        return None
    code = td._code_slice(start, end)
    if code is None or len(code) != end - start:
        return None
    return code


def _site_block(td, icfg: InterproceduralCFG, name: str, site: int):
    """Block of *name* containing *site*; falls back to the owning function."""
    cfg = icfg._cfgs.get(name)
    blk = cfg.block_containing(site) if cfg else None
    if blk is not None:
        return blk
    # Tail position can land past the slice's own end.
    alt = td._addr_to_function(site)
    alt_cfg = icfg._cfgs.get(alt) if alt else None
    return alt_cfg.block_containing(site) if alt_cfg else None


def probe_key_node_table(td, icfg: InterproceduralCFG) -> dict[int, int]:
    """Runtime probe key → ICFG node index for DistanceTableShm upload.

    Same scan as ``pc_distance_table`` — keys must match what the shim
    computes byte-for-byte — but the value is the node index of the block
    containing the call site instead of an AFLGo distance. Matches calls to
    either ``__sanitizer_cov_trace_pc`` or ``__sanitizer_cov_trace_pc_guard``
    (see ``TargetDistance._trace_targets``): the shim probes the distance
    table / node bitmap from both callbacks, so this works whichever
    ``-fsanitize-coverage=`` flavor the target was built with.
    """
    targets = td._trace_targets()
    if not targets:
        return {}
    base = td._base_addr or 0
    table: dict[int, int] = {}
    for name, (start, end) in td.functions.items():
        code = _func_code(td, start, end)
        if code is None:
            continue
        for m in _CALL_RE.finditer(code):
            offset = m.start()
            if offset + 5 > len(code):
                continue
            disp = struct.unpack_from("<i", code, offset + 1)[0]
            if start + offset + 5 + disp not in targets:
                continue
            site = start + offset + 5  # return address after the call
            # Node of the block holding the call, not the return address.
            blk = _site_block(td, icfg, name, start + offset)
            if blk is None:
                continue
            nidx = icfg._node_at(blk.start)
            if nidx is not None:
                table[site - base] = nidx
    return table
