"""AFLGo-style directed distance computation for targeted fuzzing.

Computes call-graph (function-level) and control-flow-graph
(basic-block-level) distances from every basic block to a set of target
locations, following the AFLGo directed greybox fuzzing algorithm
(``distance/distance_calculator/distance.py`` in the AFLGo repo):

  CG distance::

      d_cg(f) = |T_f| / sum_{t in T_f} 1 / (1 + d_bfs(f, t))

  the harmonic mean of (1 + shortest call-graph path) over reachable
  target functions, computed with unweighted BFS on the reverse call
  graph.  Target functions get distance 1, their direct callers 2, and
  functions with no path to any target a penalty distance.

  CFG distance: within a function that contains target basic blocks::

      d_cfg(b) = |T_b| / sum_{t in T_b} 1 / (1 + d_cfg_path(b, t))

  over the function's target blocks (BFS on the reversed
  intra-procedural CFG, built by ``fuzzer_tool.core.cfg``).  Target
  blocks themselves get distance 0.  Blocks in functions without target
  blocks get the 0-based function-level distance ``d_cg(func) - 1`` —
  the cross-function bridge (AFLGo reaches the same effect by seeding
  callsite blocks with their callees' CG distance).

Targets are given as function names, hex addresses, or ``file.c:line``
(``file:line`` is resolved through pure-Python DWARF parsing in
``fuzzer_tool.core.dwarf``).

Seed distance is the mean distance of the *valued* basic blocks a seed's
trace hits (AFLGo counts only blocks that carry a distance).  Seeds
whose trace never reaches a valued block get the maximum distance
(20.0).  When no CFG values were built (e.g. no target function could
be disassembled), the legacy function-level mean is used instead.

The distance signal integrates into scheduling via the ``aflgo`` power
schedule (``core/schedules.py``), annealed over time from "maximize
coverage" to "minimize distance."

Optional control-dependence discount (``gate_bonus``, default 0.0 —
disabled, exact backward-compatible BFS distances): blocks that
*dominate* a target block (every path to it passes through them, per
``core/dominators.py``) are mandatory gates, a stronger signal than mere
BFS proximity. When enabled, their harmonic-BFS value is scaled down by
``gate_bonus`` so they outrank BFS-equidistant non-gate blocks. This is
a new signal, not a validated replacement for BFS distance — treat it as
experimental until measured against a real target.

Optional reaching-probability metric (``DistanceMetric.REACH_PROB``,
SelectFuzz, IEEE S&P '23) replaces the in-function CFG distance::

    P(t) = 1 for target blocks
    P(b) = mean of P(s) over b's distinct successors s (exits, out-of-function
           successors: 0)

  i.e. the chance a uniform random CFG walk from b hits a target. Stored as
  surprisal ``-log2 P`` (bits of branch luck needed) so "lower is closer"
  holds for every consumer: a 4-way switch one hop away costs 2 bits, a
  straight line of any length costs 0. Function-level fallback unchanged.

Optional likelihood metric (``DistanceMetric.LIKELIHOOD``): the harmonic
CFG distance with each edge ``u -> v`` costing ``-log2 p(v|u)`` bits instead
of one hop, via reverse Dijkstra. p is the Laplace prior ``1/outdeg(u)``
until hits arrive: ``reweight`` takes observed block hits (the shim's
per-site counters, ``services/branch_counts.py``) and uses
``(c(v) + 1) / (sum c(w) + outdeg(u))``. Unlike REACH_PROB (all paths
averaged) this scores the single most probable path.
"""

import bisect
import enum
import functools
import heapq
import logging
import math
import multiprocessing
import re
import struct
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate, chain, repeat
from pathlib import Path

from fuzzer_tool.core import cfg_cache
from fuzzer_tool.core.cfg import FunctionCFG, build_function_cfg
from fuzzer_tool.core.deadness import DeadProver, Verdict, VerdictCache
from fuzzer_tool.core.dominators import gate_blocks, predecessors
from fuzzer_tool.core.run_mode import Switch

log = logging.getLogger(__name__)

# Call instruction patterns (x86_64)
# REL32 call: E8 xx xx xx xx (5 bytes)
# INDIRECT call: FF 15 (call [rip+disp32]) — we skip these
_CALL_RE = re.compile(rb"\xe8")  # REL32 call opcode

# Caps on the CFG-based analysis (bounds load time on huge functions).
_MAX_CFG_FUNC_SIZE = 256 * 1024  # skip functions larger than 256 KiB


class CfgPool(enum.Enum):
    """Whether a CFG decode may fork a process pool.

    NEVER from a threaded caller: forked children deadlock on locks other
    threads held at fork time.
    """

    AUTO = "auto"
    NEVER = "never"


_MAX_CFG_BLOCKS = 4096  # skip harmonic distance for huge CFGs
_MAX_TARGET_BLOCKS = 512  # cap target-block count for the harmonic BFS

# Reaching-probability fixed point: iteration stops when no block rises more
# than _REACH_TOL. Two postorder Gauss-Seidel sweeps settle (and confirm) any
# DAG; loops then go to vectorized Jacobi, capped at _REACH_MAX_SWEEPS.
_REACH_TOL = 1e-12
_REACH_GS_SWEEPS = 2
_REACH_MAX_SWEEPS = 10_000

# Reverse Dijkstra: a settled node's dist, below every real (>= 0) distance.
_SETTLED = -1.0

# Distance reported for seeds that never hit a valued block.
_NO_VALUE_DISTANCE = 20.0

_FILE_LINE_RE = re.compile(r"^(.*):(\d+)$")


def _resolve_callee_with(
    addr: int,
    functions: dict[str, tuple[int, int]],
    addr_to_func: dict[int, str],
    func_addrs_sorted: list[tuple[int, str]] | None = None,
) -> str | None:
    """Map a call target address to a function name (PLT-aware).

    Module-level so the parallel decode worker can use it without a
    TargetDistance instance; the method below delegates to this.
    """
    plt_name = addr_to_func.get(addr)
    if plt_name and (plt_name.startswith(".plt") or plt_name.startswith("plt.")):
        real_name = plt_name.replace(".plt.", "").replace("plt.", "")
        if real_name and real_name in functions:
            return real_name
    if func_addrs_sorted:
        idx = bisect.bisect_right(func_addrs_sorted, (addr, "\uffff")) - 1
        if idx >= 0:
            fname = func_addrs_sorted[idx][1]
            start = func_addrs_sorted[idx][0]
            if start <= addr < functions[fname][1]:
                return fname
        return None
    best_name = None
    best_start = -1
    for fname, (start, end) in functions.items():
        if start <= addr < end and start > best_start:
            best_name = fname
            best_start = start
    return best_name


def _decode_cfg_worker(task: tuple):
    """Decode one function's CFG from its own file handle.

    Task tuples stay small (name, offsets); the binary path and symbol
    tables ship once per worker via _decode_worker_init, so executor.map
    does not re-pickle the symtab-derived dicts for every function.
    Returns the FunctionCFG, or None for unbuildable/empty functions —
    failures must not cross the process boundary as exceptions.
    """
    name, file_off, nbytes, start_vaddr = task
    path, functions, addr_to_func, func_addrs_sorted = _WORKER_CTX
    try:
        with open(path, "rb") as f:
            f.seek(file_off)
            code = f.read(nbytes)
        if len(code) != nbytes:
            return None

        def _resolve(addr: int) -> str | None:
            name = addr_to_func.get(addr)
            if name and (name.startswith(".plt") or name.startswith("plt.")):
                real_name = name.replace(".plt.", "").replace("plt.", "")
                if real_name and real_name in functions:
                    return real_name
            idx = bisect.bisect_right(func_addrs_sorted, (addr, "\uffff")) - 1
            if idx >= 0:
                fname = func_addrs_sorted[idx][1]
                start = func_addrs_sorted[idx][0]
                if start <= addr < functions[fname][1]:
                    return fname
            return None

        cfg = build_function_cfg(
            name,
            code,
            start_vaddr,
            _resolve,
        )
        return cfg if cfg.blocks else None
    except Exception:
        log.debug("CFG build failed for %s", name, exc_info=True)
        return None


# Set by _decode_worker_init in each pool worker; never used in the parent.
_WORKER_CTX: tuple = ()


def _decode_worker_init(
    path: str,
    functions: dict[str, tuple[int, int]],
    addr_to_func: dict[int, str],
    func_addrs_sorted: list[tuple[int, str]],
):
    global _WORKER_CTX
    _WORKER_CTX = (path, functions, addr_to_func, func_addrs_sorted)


def _find_sym_secs(
    elf_data: bytes, e_shoff: int, e_shentsize: int, e_shnum: int, shstr_offset: int
):
    """Header offsets of (SHT_SYMTAB, .strtab); None for a missing one."""
    symtab_sec = strtab_sec = None
    for i in range(e_shnum):
        sh = e_shoff + i * e_shentsize
        sh_type = struct.unpack_from("<I", elf_data, sh + 4)[0]
        sh_name_idx = struct.unpack_from("<I", elf_data, sh)[0]
        name = elf_data[shstr_offset + sh_name_idx : shstr_offset + sh_name_idx + 32].split(
            b"\x00"
        )[0]
        if sh_type == 2:  # SHT_SYMTAB
            symtab_sec = sh
        elif sh_type == 3 and name == b".strtab":  # SHT_STRTAB
            strtab_sec = sh
    return symtab_sec, strtab_sec


class _RevGraph:
    """Reverse adjacency renumbered 0..n-1, flat (CSR), so searches index lists.

    One dict pass up front replaces a dict/set probe per edge per target
    (port of contour-search-evolved M61/M68). Built once per CFG and reused
    across ``reweight`` calls (``TargetDistance._rev_graph``, M95).

        preds {0x10: [0x20, 0x30]}  ->  nodes [0x10, 0x20, 0x30]
                                         flat  [1, 2]      preds of id c: flat[ptr[c]:ptr[c + 1]]
                                         ptr   [0, 2, 2, 2]

    Flat lists, not a list per node: a cached per-node list of lists keeps
    ~n GC-tracked containers alive and triggers collections over the whole
    heap (measured: 3x slower one-shot ``_compute_bb_values``).
    """

    __slots__ = ("_shape", "flat", "ids", "nodes", "ptr")

    def __init__(self, ids: dict, preds: list[list[int]]):
        """*preds*: per node id, predecessor ids (flattened here)."""
        self.ids = ids
        self.nodes = list(ids)
        self.flat = list(chain.from_iterable(preds))
        self.ptr = list(accumulate(map(len, preds), initial=0))
        self._shape: tuple[list[int], list[int], list[int], list[int]] | None = None

    @classmethod
    def of_cfg(cls, cfg: FunctionCFG) -> "_RevGraph":
        """Reverse of *cfg*'s in-function edges; same edges as ``predecessors``."""
        blocks = cfg.blocks
        ids = dict(zip(blocks, range(len(blocks)), strict=True))
        get = ids.get
        out: list[list[int]] = [[] for _ in ids]
        for bi, blk in enumerate(blocks.values()):
            for s in blk.successors:
                si = get(s)
                if si is not None:
                    out[si].append(bi)
        return cls(ids, out)

    def branch_shape(self, cfg: FunctionCFG) -> tuple[list[int], list[int], list[int], list[int]]:
        """What ``_edge_bits`` needs, computed once on first use.

        Returns ``(dst, fu, fv, outdeg)``: per ``flat`` slot the node it is a
        predecessor of; distinct in-function edges u -> v as two flat lists;
        per node the distinct out-degree (out-of-function successors too).
        *cfg* must be the one this graph was built from.
        """
        if self._shape is not None:
            return self._shape

        ptr = self.ptr
        dst = list(chain.from_iterable(repeat(c, ptr[c + 1] - ptr[c]) for c in range(len(ptr) - 1)))
        get = self.ids.get
        fu: list[int] = []
        fv: list[int] = []
        outdeg: list[int] = []
        for u, blk in enumerate(cfg.blocks.values()):
            distinct = set(blk.successors)
            outdeg.append(len(distinct))
            for v in map(get, distinct):
                if v is not None:
                    fu.append(u)
                    fv.append(v)
        self._shape = (dst, fu, fv, outdeg)
        return self._shape

    def harmonic(self, sum_inv: list[float], count: list[int], reached: list[int]) -> dict:
        """AFLGo value count / sum 1/(1+d), per reached node."""
        nodes = self.nodes
        return {nodes[i]: count[i] / sum_inv[i] for i in reached}


def _harmonic_bfs(preds: dict, tbbs: set[int]) -> tuple[dict[int, float], dict[int, int]]:
    """Reverse BFS from each target block: per block, sum of 1/(1+d) and target count."""
    sum_inv: dict[int, float] = {}
    count: dict[int, int] = {}
    for t in tbbs:
        visited = {t: 0.0}
        queue = deque([t])
        while queue:
            current = queue.popleft()
            d = visited[current]
            sum_inv[current] = sum_inv.get(current, 0.0) + 1.0 / (1.0 + d)
            count[current] = count.get(current, 0) + 1
            for pred in preds.get(current, ()):
                if pred not in visited:
                    visited[pred] = d + 1.0
                    queue.append(pred)
    return sum_inv, count


def _harmonic_values(cfg: FunctionCFG, tbbs: set[int]) -> dict[int, float]:
    """AFLGo value per block that can reach a target: count / sum 1/(1+d).

    Walks the *reversed* CFG (predecessor edges) from each target block, so
    d(b,t) is the shortest *forward* path from b to t.
    """
    sum_inv, count = _harmonic_bfs(predecessors(cfg), tbbs)
    return {b: count[b] / sum_inv[b] for b in count}


def _live_blocks(cfg: FunctionCFG, tbbs: set[int]) -> set[int]:
    """Blocks with a forward path to a target — exactly those with P > 0."""
    preds = predecessors(cfg)
    live = set(tbbs)
    stack = list(tbbs)
    while stack:
        for pred in preds.get(stack.pop(), ()):
            if pred not in live:
                live.add(pred)
                stack.append(pred)
    return live


def _postorder(succ: dict[int, tuple[int, ...]]) -> list[int]:
    """Iterative DFS postorder over *succ*: successors before predecessors.

    Visiting in this order makes one Gauss-Seidel sweep exact on a DAG.
    """
    seen: set[int] = set()
    out: list[int] = []
    for root in succ:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(succ[root]))]
        while stack:
            node, it = stack[-1]
            nxt = next((s for s in it if s in succ and s not in seen), None)
            if nxt is None:
                stack.pop()
                out.append(node)
                continue
            seen.add(nxt)
            stack.append((nxt, iter(succ[nxt])))
    return out


def _gs_sweep(p: dict[int, float], succ: dict[int, tuple[int, ...]], order: list[int]) -> float:
    """One in-place Gauss-Seidel sweep; returns the largest rise."""
    delta = 0.0
    for b in order:
        s = succ[b]
        v = sum(p.get(x, 0.0) for x in s) / len(s)
        delta = max(delta, v - p[b])
        p[b] = v
    return delta


def _jacobi(p: dict[int, float], succ: dict[int, tuple[int, ...]], name: str) -> dict[int, float]:
    """Vectorized Jacobi iteration from *p* (a lower bound, so it only rises).

    Loops make Gauss-Seidel crawl in Python; a numpy sweep is one bincount.
    """
    import numpy as np

    nodes = list(p)
    idx = {b: k for k, b in enumerate(nodes)}
    rows, cols, wts = [], [], []
    for b, s in succ.items():
        w = 1.0 / len(s)
        for x in s:
            if x in idx:
                rows.append(idx[b])
                cols.append(idx[x])
                wts.append(w)

    r = np.array(rows, dtype=np.int64)
    c = np.array(cols, dtype=np.int64)
    w = np.array(wts)
    fixed = np.array([b not in succ for b in nodes])  # target blocks
    cur = np.fromiter(p.values(), dtype=np.float64, count=len(nodes))
    for _ in range(_REACH_MAX_SWEEPS):
        nxt = np.bincount(r, weights=w * cur[c], minlength=len(nodes))
        nxt[fixed] = 1.0
        done = float(np.max(nxt - cur)) < _REACH_TOL
        cur = nxt
        if done:
            break
    else:
        log.debug("reach-prob: %s not converged after %d sweeps", name, _REACH_MAX_SWEEPS)
    return dict(zip(nodes, cur.tolist(), strict=True))


def _reach_probs(cfg: FunctionCFG, tbbs: set[int]) -> dict[int, float]:
    """SelectFuzz reaching probability for every block that can reach a target.

    Iterating from P = 0 rises to the minimal fixed point, so a cycle that
    never reaches a target stays at 0 (excluded up front by ``_live_blocks``).
    Postorder Gauss-Seidel settles a DAG in one sweep; loops go to numpy.
    """
    live = _live_blocks(cfg, tbbs)
    succ = {b: tuple(set(cfg.blocks[b].successors)) for b in live - tbbs}
    order = _postorder(succ)

    p = dict.fromkeys(live, 0.0)
    p.update(dict.fromkeys(tbbs, 1.0))
    for _ in range(_REACH_GS_SWEEPS):
        if _gs_sweep(p, succ, order) < _REACH_TOL:
            return p
    return _jacobi(p, succ, cfg.name)


def _reach_values(cfg: FunctionCFG, tbbs: set[int]) -> dict[int, float]:
    """Reaching probability as surprisal -log2 P (0 = certain to reach)."""
    return {b: max(0.0, -math.log2(pb)) for b, pb in _reach_probs(cfg, tbbs).items() if pb > 0.0}


def _edge_bits(rg: _RevGraph, shape: tuple, hits: dict[int, int]) -> list[float]:
    """Cost in bits of each in-function edge u -> v: -log2 p(v|u), per ``rg.flat`` slot.

    p(v|u) = (c(v) + 1) / (sum c(w) + outdeg(u)) over u's distinct
    successors w; c = observed hits of the successor block, 0 when unseen
    or out of function. No hits: p = 1/outdeg (a fall-through costs 0, a
    4-way switch 2).

    *shape*: ``rg.branch_shape(cfg)``. Works on ids: one ``hits`` lookup per
    block, no per-edge dict (contour-search-evolved M61/M68).
    """
    dst, fu, fv, outdeg = shape
    h = [hits.get(b, 0) for b in rg.nodes]
    total = outdeg.copy()
    for u, v in zip(fu, fv, strict=True):
        total[u] += h[v]

    log2 = math.log2
    return [log2(total[u] / (h[v] + 1)) for u, v in zip(rg.flat, dst, strict=True)]


def _harmonic_dijkstra(rg: _RevGraph, tbbs: set[int], wflat: list[float]):
    """Reverse Dijkstra per target: per block, sum of 1/(1+d) and target count.

    *wflat*: cost per ``rg.flat`` slot (``_edge_bits``), so d(b, t) is the
    cheapest forward path in bits. Same aggregation as
    ``_harmonic_bfs``.

    Pushes only on improvement and drops stale pops by ``d != dist[c]``
    (contour-search-evolved M137); a settled node holds ``_SETTLED``, below
    any real distance, so it is never relaxed again.
    """
    n = len(rg.nodes)
    flat, ptr = rg.flat, rg.ptr
    sum_inv = [0.0] * n
    count = [0] * n
    reached: list[int] = []
    dist = [math.inf] * n
    mark = [-1] * n
    push, pop = heapq.heappush, heapq.heappop

    for k, t in enumerate(tbbs):
        ti = rg.ids[t]
        mark[ti] = k
        dist[ti] = 0.0
        heap = [(0.0, ti)]
        while heap:
            d, c = pop(heap)
            if d != dist[c]:
                continue
            dist[c] = _SETTLED
            if not count[c]:
                reached.append(c)
            sum_inv[c] += 1.0 / (1.0 + d)
            count[c] += 1

            for j in range(ptr[c], ptr[c + 1]):
                p = flat[j]
                nd = d + wflat[j]
                if mark[p] != k:
                    mark[p] = k
                elif nd >= dist[p]:
                    continue
                dist[p] = nd
                push(heap, (nd, p))

    return sum_inv, count, reached


def _rev_graph(cache: dict, cfg: FunctionCFG) -> _RevGraph:
    """``_RevGraph.of_cfg(cfg)`` from *cache*, built once and reused by every ``reweight``.

    Keyed by name, validated by identity: a different cfg object under the
    same name (cache reload, test swap) rebuilds.
    """
    hit = cache.get(cfg.name)
    if hit is not None and hit[0] is cfg:
        return hit[1]

    rg = _RevGraph.of_cfg(cfg)
    cache[cfg.name] = (cfg, rg)
    return rg


def _likelihood_values(
    cfg: FunctionCFG,
    tbbs: set[int],
    hits: dict[int, int] | None = None,
    cache: dict | None = None,
) -> dict[int, float]:
    """AFLGo harmonic value with edges weighted by -log2 p instead of 1 hop.

    Shortest path = most probable path: a rare branch one hop away costs
    more than a long straight line. *hits*: observed block hits (see
    ``TargetDistance.reweight``). *cache*: ``_rev_graph`` store reused
    across calls (``TargetDistance._rev_graphs``); None builds a fresh index.
    """
    rg = _RevGraph.of_cfg(cfg) if cache is None else _rev_graph(cache, cfg)
    wflat = _edge_bits(rg, rg.branch_shape(cfg), hits or {})
    return rg.harmonic(*_harmonic_dijkstra(rg, tbbs, wflat))


class DistanceMetric(enum.Enum):
    """In-function block fitness for directed mode."""

    HARMONIC = "harmonic"  # AFLGo harmonic CFG distance
    REACH_PROB = "reach-prob"  # SelectFuzz reaching probability, as -log2 P
    LIKELIHOOD = "likelihood"  # harmonic distance over -log2 p edge weights


_METRIC_VALUES = {
    DistanceMetric.HARMONIC: _harmonic_values,
    DistanceMetric.REACH_PROB: _reach_values,
    DistanceMetric.LIKELIHOOD: _likelihood_values,
}


class TargetDistance:
    """Compute call-graph and CFG distances from basic blocks to targets.

    Args:
        target: Path to the ELF binary.
        targets: List of target function names, hex addresses, or
            ``file.c:line`` specifications.
    """

    def __init__(
        self,
        target: str,
        targets: list[str] | None = None,
        use_cfg_cache: bool = True,
        debug: bool = False,
        gate_bonus: float = 0.0,
        metric: DistanceMetric = DistanceMetric.HARMONIC,
        prove_dead: Switch = Switch.OFF,
        verdicts: VerdictCache | None = None,
    ):
        self.target = target
        self.target_names: list[str] = targets or []
        self.target_addrs: set[int] = set()
        # --prove-dead: targets statically proven unreachable (core/deadness.py),
        # dropped from target_addrs before any distance is computed.
        self._prove_dead = prove_dead
        self._verdicts = verdicts
        self.dead_targets: set[int] = set()
        self._use_cfg_cache = use_cfg_cache
        self._debug = debug
        # Opt-in control-dependence discount (see core/dominators.py). 0.0
        # (default) reproduces pre-existing BFS-only distances exactly —
        # this is a new, not-yet-default-on signal, not a replacement.
        # A value in (0, 1] scales the harmonic-BFS value of every block
        # that dominates a target block down by that fraction, so gate
        # blocks outrank BFS-equidistant non-gate blocks without
        # overriding target blocks themselves (which stay at 0.0).
        if not 0.0 <= gate_bonus <= 1.0:
            raise ValueError(f"gate_bonus must be in [0, 1], got {gate_bonus}")
        self._gate_bonus = gate_bonus

        # Per-function block valuer, bound once (no per-function branching).
        self._metric = metric
        self._block_values = _METRIC_VALUES[metric]

        # Function table: name -> (start_addr, end_addr)
        self.functions: dict[str, tuple[int, int]] = {}
        # Reverse map: address -> function name
        self.addr_to_func: dict[int, str] = {}
        # Call graph: func_name -> set of func_names it calls
        self.call_graph: dict[str, set[str]] = {}
        # CG distance cache: func_name -> harmonic distance to targets
        self._distances: dict[str, float] = {}
        # Per-BB distance cache (legacy address -> distance)
        self._bb_distances: dict[int, float] = {}
        # Intra-procedural CFGs of target functions (name -> FunctionCFG)
        self._cfgs: dict = {}
        # cfg.name -> (cfg, _RevGraph.of_cfg(cfg)); LIKELIHOOD only, see _rev_graph
        self._rev_graphs: dict[str, tuple[FunctionCFG, _RevGraph]] = {}
        if metric is DistanceMetric.LIKELIHOOD:
            # One reverse index per CFG across reweight calls. The partial holds
            # the dict, not self: no reference cycle.
            self._block_values = functools.partial(_likelihood_values, cache=self._rev_graphs)
        # Valued BB start -> distance (AFLGo BB-level values)
        self._bb_value: dict[int, float] = {}
        # Target BB ranges (start, end) for is_target()
        self._target_bb_ranges: set[tuple[int, int]] = set()
        # Blocks that dominate at least one target block (gate_bonus > 0 only)
        self._bb_gate: set[int] = set()

        self._loaded = False
        self._entry_addr: int = 0
        self._text_start: int = 0
        self._text_end: int = 0
        self._base_addr: int = 0
        self._elf_data: bytes = b""
        # PT_LOAD segments: (vaddr, filesz, file_offset) for vaddr→offset
        self._segments: list[tuple[int, int, int]] = []
        # Address of __sanitizer_cov_trace_pc (trace-pc distance builds)
        self._trace_pc_addr: int | None = None
        # Address of __sanitizer_cov_trace_pc_guard (trace-pc-guard builds
        # -- the normal fuzzing build). The shim probes the AFLGo distance
        # table / K-Scheduler node bitmap from both callbacks, keyed off
        # whichever one the build actually calls -- see afl_shim.c's
        # __afl_probe_distance() for the runtime half of this.
        self._trace_pc_guard_addr: int | None = None
        self._dwarf = None
        # Pre-sorted numpy arrays for vectorized distance lookup
        self._func_starts_np = None
        self._func_ends_np = None
        self._func_dists_np = None
        self._bb_starts_np = None
        self._bb_ends_np = None
        self._bb_dists_np = None

    def load(self) -> bool:
        """Parse the ELF and compute distances. Returns True on success."""
        try:
            self._elf_data = Path(self.target).read_bytes()
        except OSError as e:
            log.warning("Cannot read target ELF: %s", e)
            return False

        if len(self._elf_data) < 64 or self._elf_data[:4] != b"\x7fELF":
            log.warning("Not an ELF file: %s", self.target)
            return False

        t0 = time.perf_counter()
        if not self._parse_symbols(self._elf_data):
            return False
        if self._debug:
            print(f"[dist] parse_symbols={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._resolve_targets()
        if self._prove_dead is Switch.ON:
            self._drop_dead_targets()
        if self._debug:
            print(f"[dist] resolve_targets={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._build_call_graph(self._elf_data)
        if self._debug:
            print(f"[dist] build_call_graph={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._compute_distances()
        if self._debug:
            print(f"[dist] compute_distances={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._build_cfgs()
        if self._debug:
            print(f"[dist] build_cfgs={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._compute_bb_values()
        if self._debug:
            print(f"[dist] compute_bb_values={time.perf_counter() - t0:.3f}s")
        t0 = time.perf_counter()
        self._build_np_index()
        if self._debug:
            print(f"[dist] build_np_index={time.perf_counter() - t0:.3f}s")

        self._loaded = True
        log.info(
            "TargetDistance: %d functions, %d targets, %d valued BBs, entry=0x%x",
            len(self.functions),
            len(self.target_addrs),
            len(self._bb_value),
            self._entry_addr,
        )
        return True

    def _parse_symbols(self, elf_data: bytes) -> bool:
        """Extract function symbols from the ELF symbol table."""
        if elf_data[4] != 2 or elf_data[5] != 1:  # ELF64, little-endian
            log.debug("Only ELF64 little-endian supported")
            return False

        e_entry = struct.unpack_from("<Q", elf_data, 24)[0]
        e_phoff = struct.unpack_from("<Q", elf_data, 32)[0]
        e_shoff = struct.unpack_from("<Q", elf_data, 40)[0]
        e_phentsize = struct.unpack_from("<H", elf_data, 54)[0]
        e_phnum = struct.unpack_from("<H", elf_data, 56)[0]
        e_shentsize = struct.unpack_from("<H", elf_data, 58)[0]
        e_shnum = struct.unpack_from("<H", elf_data, 60)[0]
        e_shstrndx = struct.unpack_from("<H", elf_data, 62)[0]

        self._load_segments(elf_data, e_phoff, e_phentsize, e_phnum)
        self._entry_addr = e_entry

        # Parse symbol table
        if e_shnum == 0 or e_shstrndx >= e_shnum:
            return False

        shstr_off = e_shoff + e_shstrndx * e_shentsize
        shstr_offset = struct.unpack_from("<Q", elf_data, shstr_off + 24)[0]

        symtab_sec, strtab_sec = _find_sym_secs(
            elf_data, e_shoff, e_shentsize, e_shnum, shstr_offset
        )

        if symtab_sec is None or strtab_sec is None:
            return False

        func_addrs = self._read_func_syms(elf_data, symtab_sec, strtab_sec)
        if func_addrs is None:
            return False

        # Sort by address for binary search in bb->func mapping
        func_addrs.sort(key=lambda x: x[1])
        for name, addr in func_addrs:
            self.addr_to_func[addr] = name

        log.debug("Parsed %d functions from %s", len(func_addrs), self.target)
        # Preserve the sorted order for O(log n) callee lookups.
        self._func_addrs_sorted = [(addr, name) for name, addr in func_addrs]
        return len(func_addrs) > 0

    def _load_segments(self, elf_data: bytes, e_phoff: int, e_phentsize: int, e_phnum: int):
        """Set text range, base address and vaddr->offset segments from PT_LOADs."""
        # Find text segment for address range
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type = struct.unpack_from("<I", elf_data, off)[0]
            if p_type == 1:  # PT_LOAD
                p_vaddr = struct.unpack_from("<Q", elf_data, off + 16)[0]
                p_memsz = struct.unpack_from("<Q", elf_data, off + 40)[0]
                p_flags = struct.unpack_from("<I", elf_data, off + 4)[0]
                if p_flags & 0x1:  # PF_X — executable segment
                    self._text_start = p_vaddr
                    self._text_end = p_vaddr + p_memsz
                    break

        # Find base address (lowest PT_LOAD) and record vaddr→offset
        # translations (PIE/.so targets have vaddr != file offset).
        min_vaddr = float("inf")
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type = struct.unpack_from("<I", elf_data, off)[0]
            if p_type == 1:
                p_vaddr = struct.unpack_from("<Q", elf_data, off + 16)[0]
                p_offset = struct.unpack_from("<Q", elf_data, off + 8)[0]
                p_filesz = struct.unpack_from("<Q", elf_data, off + 32)[0]
                if p_filesz > 0:
                    self._segments.append((p_vaddr, p_filesz, p_offset))
                if p_vaddr < min_vaddr:
                    min_vaddr = p_vaddr
        self._base_addr = min_vaddr if min_vaddr != float("inf") else 0

    def _read_func_syms(self, elf_data: bytes, symtab_sec: int, strtab_sec: int):
        """Record STT_FUNC symbols (+ sancov hooks); None when entsize is 0."""
        sym_offset = struct.unpack_from("<Q", elf_data, symtab_sec + 24)[0]
        sym_size = struct.unpack_from("<Q", elf_data, symtab_sec + 32)[0]
        sym_entsize = struct.unpack_from("<Q", elf_data, symtab_sec + 56)[0]
        if sym_entsize == 0:
            return None
        sym_count = sym_size // sym_entsize
        strtab_offset = struct.unpack_from("<Q", elf_data, strtab_sec + 24)[0]

        func_addrs: list[tuple[str, int]] = []
        for i in range(min(sym_count, 50000)):
            sym = sym_offset + i * sym_entsize
            st_info = struct.unpack_from("<B", elf_data, sym + 4)[0]
            st_value = struct.unpack_from("<Q", elf_data, sym + 8)[0]
            # Elf64_Sym: st_size lives at offset 16 (offset 24 is the
            # NEXT symbol's st_name). Reading it at 24 produced garbage
            # function sizes.
            st_size = struct.unpack_from("<Q", elf_data, sym + 16)[0]
            st_name_idx = struct.unpack_from("<I", elf_data, sym)[0]
            name = (
                elf_data[strtab_offset + st_name_idx : strtab_offset + st_name_idx + 128]
                .split(b"\x00")[0]
                .decode(errors="replace")
            )
            if name == "__sanitizer_cov_trace_pc" and st_value > 0:
                self._trace_pc_addr = st_value
            if name == "__sanitizer_cov_trace_pc_guard" and st_value > 0:
                self._trace_pc_guard_addr = st_value
            # STT_FUNC = 2
            if (st_info & 0xF) == 2 and st_value > 0 and st_value >= self._text_start:
                end = st_value + st_size if st_size > 0 else st_value + 1
                func_addrs.append((name, st_value))
                self.functions[name] = (st_value, end)
        return func_addrs

    def _dwarf_resolver(self):
        """Lazily build the DWARF file:line resolver for this target."""
        if self._dwarf is None:
            from fuzzer_tool.core.dwarf import DwarfLineResolver

            self._dwarf = DwarfLineResolver(self.target)
            self._dwarf.load()
        return self._dwarf

    def _resolve_targets(self):
        """Resolve target names to addresses.

        Order of resolution per target string:
          1. ``file.c:line`` (DWARF) — matches ``^(.*):(\\d+)$``.
          2. Hex address (``0x...``).
          3. Function name (exact, then substring).
        """
        for name in self.target_names:
            # Try as file:line via DWARF
            m = _FILE_LINE_RE.match(name)
            if m:
                resolver = self._dwarf_resolver()
                addrs = resolver.resolve(m.group(1), int(m.group(2)))
                if addrs:
                    self.target_addrs.update(addrs)
                    continue
            # Try as hex address
            try:
                addr = int(name, 16)
                self.target_addrs.add(addr)
                continue
            except ValueError:
                pass
            # Try as function name (exact match)
            if name in self.functions:
                self.target_addrs.add(self.functions[name][0])
                continue
            # Try as substring match
            for fname, (start, _end) in self.functions.items():
                if name in fname:
                    self.target_addrs.add(start)

    def _drop_dead_targets(self) -> None:
        """Move proven-dead targets to ``dead_targets``; UNKNOWN keeps them."""
        prover = None
        for addr in sorted(self.target_addrs):
            v = self._verdicts.get(addr) if self._verdicts is not None else None
            if v is None:
                prover = prover or DeadProver(self._elf_data)
                v = prover.verdict(addr)
                if v is not Verdict.UNKNOWN and self._verdicts is not None:
                    self._verdicts.put(addr, v)
            if v is Verdict.DEAD:
                self.dead_targets.add(addr)
        self.target_addrs -= self.dead_targets

    def _resolve_callee_name(self, addr: int) -> str | None:
        """Map a call target address to a function name (PLT-aware)."""
        name = self.addr_to_func.get(addr)
        if name and (name.startswith(".plt") or name.startswith("plt.")):
            real_name = name.replace(".plt.", "").replace("plt.", "")
            if real_name and real_name in self.functions:
                return real_name
        starts = getattr(self, "_func_addrs_sorted", None)
        if starts:
            idx = bisect.bisect_right(starts, (addr, "\uffff")) - 1
            if idx >= 0:
                fname = starts[idx][1]
                start = starts[idx][0]
                if start <= addr < self.functions[fname][1]:
                    return fname
            return None
        best_name = None
        best_start = -1
        for fname, (start, end) in self.functions.items():
            if start <= addr < end and start > best_start:
                best_name = fname
                best_start = start
        return best_name

    def _file_offset(self, vaddr: int) -> int | None:
        """Translate a virtual address to its file offset (or None)."""
        for seg_vaddr, seg_filesz, seg_offset in self._segments:
            if seg_vaddr <= vaddr < seg_vaddr + seg_filesz:
                return seg_offset + (vaddr - seg_vaddr)
        return None

    def _code_slice(self, start: int, end: int) -> bytes | None:
        """Return the file bytes covering [start, end) in virtual memory."""
        off = self._file_offset(start)
        if off is None:
            return None
        return self._elf_data[off : off + (end - start)]

    def _build_call_graph(self, elf_data: bytes):
        """Build call graph by scanning CALL instructions in each function.

        Also resolves PLT stubs: if a CALL targets a PLT entry, follows
        it to the real function name (PLT names typically match the
        target).
        """
        for fname, (start, end) in self.functions.items():
            if end <= start or start < self._text_start or end > self._text_end:
                continue
            code = self._code_slice(start, end)
            if code is None or len(code) != end - start:
                continue
            self.call_graph[fname] = set()

            for m in _CALL_RE.finditer(code):
                offset = m.start()
                if offset + 5 > len(code):
                    continue
                disp = struct.unpack_from("<i", code, offset + 1)[0]
                call_target = start + offset + 5 + disp

                target_func = self._resolve_callee_name(call_target)
                if target_func and target_func != fname:
                    self.call_graph[fname].add(target_func)

    def _addr_to_function(self, addr: int) -> str | None:
        """Map an address to its containing function via binary search."""
        starts = getattr(self, "_func_addrs_sorted", None)
        if starts:
            idx = bisect.bisect_right(starts, (addr, "\uffff")) - 1
            if idx >= 0:
                fname = starts[idx][1]
                start = starts[idx][0]
                end = self.functions[fname][1]
                if start <= addr < end:
                    return fname
            return None
        best_name = None
        best_start = -1
        for fname, (start, end) in self.functions.items():
            if start <= addr < end and start > best_start:
                best_name = fname
                best_start = start
        return best_name

    def _reachable_from(self, start_func: str) -> set[str]:
        """BFS from start_func through call graph, return reachable function names."""
        visited = {start_func}
        queue = deque([start_func])
        while queue:
            current = queue.popleft()
            for callee in self.call_graph.get(current, set()):
                if callee not in visited:
                    visited.add(callee)
                    queue.append(callee)
        return visited

    def _compute_distances(self):
        """Compute AFLGo harmonic-mean CG distances via reverse BFS.

        For every target function t, BFS the reverse call graph to get
        the shortest path from each function f to t; then
        d_cg(f) = |T_f| / sum_t 1/(1 + d_bfs(f,t)) over reachable
        targets.  Functions with no path to any target get a penalty
        (max reachable distance + 5).  With no targets at all, every
        function gets distance 1.0.
        """
        # Find target functions
        target_names = set()
        for taddr in self.target_addrs:
            tfname = self._addr_to_function(taddr)
            if tfname:
                target_names.add(tfname)

        if not target_names:
            log.warning("No target functions found, using distance=1 for all")
            for fname in self.functions:
                self._distances[fname] = 1.0
            return

        # Build reverse call graph: callee → set of callers
        reverse_graph: dict[str, set[str]] = {}
        for caller, callees in self.call_graph.items():
            for callee in callees:
                reverse_graph.setdefault(callee, set()).add(caller)

        # Per-function accumulation of 1/(1 + d) over reachable targets.
        sum_inv: dict[str, float] = {}
        count: dict[str, int] = {}
        # Max BFS distance over *every* target, not just the last one. This
        # used to read `visited` after the loop, where it holds only the
        # final target's frontier -- so the unreachable penalty was derived
        # from whichever target happened to be iterated last out of a set,
        # which is neither the documented "max reachable distance" nor
        # stable across runs.
        reachable_max = 0.0
        for t in target_names:
            # BFS over the reverse graph from target t.
            visited = {t: 0.0}
            queue = deque([t])
            while queue:
                current = queue.popleft()
                current_dist = visited[current]
                sum_inv[current] = sum_inv.get(current, 0.0) + 1.0 / (1.0 + current_dist)
                count[current] = count.get(current, 0) + 1
                for caller in reverse_graph.get(current, set()):
                    if caller not in visited:
                        visited[caller] = current_dist + 1.0
                        queue.append(caller)
            if visited:
                reachable_max = max(reachable_max, max(visited.values()))
        for fname in self.functions:
            if count.get(fname, 0) > 0:
                self._distances[fname] = count[fname] / sum_inv[fname]
            else:
                self._distances[fname] = reachable_max + 5.0

        log.info(
            "Target functions: %s; CG distance range [%.2f, %.2f]",
            sorted(target_names),
            min(self._distances.values()),
            max(self._distances.values()),
        )

    def _build_cfgs(self):
        """Build intra-procedural CFGs for target functions only.

        The harmonic CFG distance only needs CFGs of functions that
        contain target blocks; everything else uses the function-level
        CG distance (bounding the load-time disassembly cost).

        Decoded CFGs go through core/cfg_cache.py: hits skip the decode,
        misses are decoded (parallel above the pool thresholds) and then
        stored, accumulate-merged per function so a later run with
        different --target-functions still hits.
        """
        target_funcs = set()
        for taddr in self.target_addrs:
            tfname = self._addr_to_function(taddr)
            if tfname:
                target_funcs.add(tfname)

        self._decode_cfgs(sorted(target_funcs))

    def _decode_cfgs(self, wanted: list[str], pool: CfgPool = CfgPool.AUTO) -> None:
        """Fill self._cfgs for *wanted*: cache hits, then decode + store misses."""
        if not wanted:
            return

        ident = self._seed_cached_cfgs(wanted)
        specs, total_bytes = self._cfg_specs(wanted)

        parallel = (
            pool is CfgPool.AUTO
            and bool(specs)
            and cfg_cache.should_parallelize(total_bytes, len(specs))
        )
        decoded = self._decode_parallel(specs) if parallel else self._decode_serial(specs)

        new_cfgs = {cfg.name: cfg for cfg in decoded}
        self._cfgs.update(new_cfgs)
        if ident is not None and new_cfgs:
            cfg_cache.store(ident, new_cfgs)

    def _seed_cached_cfgs(self, wanted: list[str]):
        """Fill self._cfgs from the on-disk CFG cache; returns the cache identity."""
        ident = None
        cached: dict = {}
        if self._use_cfg_cache and cfg_cache.env_enabled():
            ident = cfg_cache.identity(self.target)
            if ident is not None:
                cached = cfg_cache.load(ident) or {}
        for name in wanted:
            hit = cached.get(name)
            if hit is not None and name not in self._cfgs:
                self._cfgs[name] = hit
        return ident

    def _cfg_specs(self, wanted: list[str]) -> tuple[list[tuple[int, str, int, int]], int]:
        """(file_off, name, start, end) for uncached, decodable functions + total bytes."""
        specs: list[tuple[int, str, int, int]] = []
        total_bytes = 0
        for name in wanted:
            if name in self._cfgs:
                continue
            spec = self.cfg_spec(name)
            if spec is None:
                continue
            specs.append(spec)
            total_bytes += spec[3] - spec[2]
        return specs, total_bytes

    def cfg_spec(self, name: str) -> tuple[int, str, int, int] | None:
        """(file_off, name, start, end) of a decodable function, else None."""
        start, end = self.functions.get(name, (0, 0))
        if end <= start or end - start > _MAX_CFG_FUNC_SIZE:
            return None
        off = self._file_offset(start)
        return None if off is None else (off, name, start, end)

    def _decode_parallel(self, specs: list[tuple[int, str, int, int]]) -> list[FunctionCFG]:
        """Decode CFGs in a forked process pool (large workloads)."""
        decoded: list[FunctionCFG] = []
        tasks = [(name, off, end - start, start) for off, name, start, end in specs]
        with ProcessPoolExecutor(
            max_workers=cfg_cache.MAX_WORKERS,
            mp_context=multiprocessing.get_context("fork"),
            initializer=_decode_worker_init,
            initargs=(
                self.target,
                self.functions,
                self.addr_to_func,
                getattr(self, "_func_addrs_sorted", []),
            ),
        ) as ex:
            for (_, _name, _, _), cfg in zip(specs, ex.map(_decode_cfg_worker, tasks), strict=True):
                if cfg is not None:
                    decoded.append(cfg)
        return decoded

    def _decode_serial(self, specs: list[tuple[int, str, int, int]]) -> list[FunctionCFG]:
        """Decode CFGs in-process; skips short reads and failed decodes."""
        decoded: list[FunctionCFG] = []
        for _off, name, start, end in specs:
            code = self._code_slice(start, end)
            if code is None or len(code) != end - start:
                continue
            try:
                cfg = build_function_cfg(name, code, start, self._resolve_callee_name)
                if cfg.blocks:
                    decoded.append(cfg)
            except Exception:
                log.debug("CFG build failed for %s", name, exc_info=True)
        return decoded

    def _compute_bb_values(self):
        """Compute AFLGo BB-level distances for the target functions.

        Target blocks get 0; other blocks in a target function get the
        harmonic CFG distance to that function's target blocks (or the
        reaching-probability surprisal under ``DistanceMetric.REACH_PROB``); blocks
        elsewhere fall back to the 0-based function-level distance
        (d_cg(func) - 1), looked up lazily in ``bb_distance``.

        The per-target BFS below walks the *reversed* CFG (predecessor
        edges) starting at each target block, which is what actually
        computes "shortest forward path from block b to target t" for
        every b in one pass. An earlier version walked ``successors``
        forward from the target instead, which computes the unrelated
        quantity "shortest forward path from t to b" — identical only
        when a back edge happens to make b and t mutually reachable
        (e.g. both inside the same loop). In acyclic regions this meant
        a target's own ancestors — the blocks that lead to it, which
        directed fuzzing most wants to prioritize — silently got no CFG
        value at all and fell back to the coarser per-function distance.
        """
        if not self._cfgs:
            return

        target_bbs = self._target_bbs()

        for func, cfg in self._cfgs.items():
            tbbs = target_bbs.get(func)
            if not tbbs or len(tbbs) > _MAX_TARGET_BLOCKS:
                continue
            if len(cfg.blocks) > _MAX_CFG_BLOCKS:
                continue

            # Value every block that can reach a target, by the bound metric.
            values = self._block_values(cfg, tbbs)

            for bs, blk in cfg.blocks.items():
                if bs in tbbs:
                    self._bb_value[bs] = 0.0
                    self._target_bb_ranges.add((blk.start, blk.end))
                elif bs in values:
                    self._bb_value[bs] = values[bs]

            if self._gate_bonus:
                self._discount_gates(cfg, tbbs)

    def _target_bbs(self) -> dict[str, set[int]]:
        """Function name -> start addresses of blocks containing a target."""
        target_bbs: dict[str, set[int]] = {}
        for taddr in self.target_addrs:
            func = self._addr_to_function(taddr)
            cfg = self._cfgs.get(func) if func else None
            if cfg is None:
                continue
            blk = cfg.block_containing(taddr)
            if blk:
                target_bbs.setdefault(func, set()).add(blk.start)
        return target_bbs

    def _discount_gates(self, cfg, tbbs: set[int]) -> None:
        """Discount valued mandatory gate blocks by the gate bonus."""
        # Mandatory control-flow gates for this function's targets
        # (core/dominators.py). Discount is applied after the BFS
        # values above are all in place, and only to blocks that
        # already carry a harmonic-BFS value — a gate outside the
        # BFS-reachable set (e.g. only reachable via an indirect
        # jump) has no baseline value to discount and is skipped
        # rather than invented.
        gates = gate_blocks(cfg, tbbs)
        for bs in gates:
            if bs in self._bb_value and bs not in tbbs:
                self._bb_value[bs] *= 1.0 - self._gate_bonus
        self._bb_gate.update(gates)

    def reweight(self, block_hits: dict[int, int]) -> None:
        """Recompute LIKELIHOOD block values from observed block hits.

        *block_hits*: block start -> hits. Clears every derived lookup
        (per-address cache, numpy index) so seed distances follow.

        Raises:
            ValueError: the metric is not LIKELIHOOD (counts mean nothing
                to the other valuers).
        """
        if self._metric is not DistanceMetric.LIKELIHOOD:
            raise ValueError(f"reweight needs metric likelihood, not {self._metric.value}")

        self._block_values = functools.partial(
            _likelihood_values, hits=block_hits, cache=self._rev_graphs
        )
        self._bb_value.clear()
        self._target_bb_ranges.clear()
        self._bb_gate.clear()
        self._compute_bb_values()

        self._bb_distances.clear()
        self._bb_starts_np = self._bb_ends_np = self._bb_dists_np = None
        if self._func_starts_np is not None:
            self._build_np_index()

    def site_blocks(self) -> dict[int, int]:
        """Probe key -> start of the CFG block holding that sancov call."""
        out: dict[int, int] = {}
        for key, call in self._trace_sites():
            func = self._addr_to_function(call)
            cfg = self._cfgs.get(func) if func else None
            blk = cfg.block_containing(call) if cfg else None
            if blk is not None:
                out[key] = blk.start
        return out

    def bb_distance(self, bb_addr: int) -> float:
        """Get the distance of an address to the nearest target.

        Resolution order: valued CFG block → containing function's CG
        distance → address-proximity heuristic.  Returns 0.0 for target
        blocks, small values for code near the targets.
        """
        if bb_addr in self._bb_distances:
            return self._bb_distances[bb_addr]

        dist = self._bb_value_of(bb_addr)
        if dist is None:
            func_name = self._addr_to_function(bb_addr)
            if func_name is None:
                dist = self._heuristic_distance(bb_addr)
            else:
                dist = self._distances.get(func_name, 10.0)

        self._bb_distances[bb_addr] = dist
        return dist

    def _bb_value_of(self, addr: int) -> float | None:
        """Distance of the CFG block containing *addr*, or None."""
        if not self._cfgs:
            return None
        func = self._addr_to_function(addr)
        cfg = self._cfgs.get(func) if func else None
        if cfg is None:
            return None
        blk = cfg.block_containing(addr)
        if blk is None:
            return None
        return self._bb_value.get(blk.start)

    def _trace_targets(self) -> set[int]:
        """Addresses of whichever sancov coverage callback(s) this build
        calls. A build calls exactly one of the two in practice (they're
        alternative ``-fsanitize-coverage=`` flavors), but checking both is
        cheap and makes no assumption about which one a given binary used.
        """
        return {a for a in (self._trace_pc_addr, self._trace_pc_guard_addr) if a is not None}

    def pc_distance_table(self) -> dict[int, float]:
        """PC→distance table for the SHM-tail channel.

        Keys are the return addresses of ``call __sanitizer_cov_trace_pc``
        (trace-pc builds) or ``call __sanitizer_cov_trace_pc_guard``
        (trace-pc-guard builds) sites — the exact PCs the shim's
        ``__afl_probe_distance()`` observes via ``__builtin_return_address``
        in either callback — relative to the object base, restricted to
        blocks with a valued AFLGo distance. Modern clang does not emit a
        ``__sancov_pcs`` section for either flavor, so the call sites are
        recovered by scanning the text for REL32 calls to the shim's
        symbol. Empty dict for non-instrumented builds or when no site maps
        to a valued block.
        """
        if not self._bb_value:
            return {}
        table: dict[int, float] = {}
        for key, call in self._trace_sites():
            dist = self._bb_value_of(call)
            if dist is not None:
                table[key] = dist
        return table

    def _trace_sites(self):
        """Yield (probe key, call address) per sancov callback call site.

        Key: return address after the call, relative to the object base.
        Score the block holding the call: the CFG ends blocks at calls, so
        the return address already opens the next block.
        """
        targets = self._trace_targets()
        if not targets:
            return
        base = self._base_addr or 0
        for start, end in self.functions.values():
            if end <= start or start < self._text_start or end > self._text_end:
                continue
            code = self._code_slice(start, end)
            if code is None or len(code) != end - start:
                continue
            for m in _CALL_RE.finditer(code):
                offset = m.start()
                if offset + 5 > len(code):
                    continue
                disp = struct.unpack_from("<i", code, offset + 1)[0]
                if start + offset + 5 + disp not in targets:
                    continue
                yield start + offset + 5 - base, start + offset

    def target_blocks(self) -> set[int]:
        """Start addresses of every block containing a target."""
        return set().union(*self._target_bbs().values())

    def waypoint_node_table(self, stages: list[frozenset[int]]) -> dict[int, int]:
        """Probe key -> stage index for call sites inside a waypoint block."""
        stage_of = {b: i for i, blocks in enumerate(stages) for b in blocks}
        # Only target functions are decoded so far; the chain crosses others.
        # No pool: forking a threaded fuzzer deadlocks.
        owners = {f for b in stage_of if (f := self._addr_to_function(b))}
        self._decode_cfgs(sorted(owners), CfgPool.NEVER)

        table: dict[int, int] = {}
        for key, call in self._trace_sites():
            func = self._addr_to_function(call)
            cfg = self._cfgs.get(func) if func else None
            blk = cfg.block_containing(call) if cfg else None
            if blk is not None and blk.start in stage_of:
                table[key] = stage_of[blk.start]
        return table

    def waypoint_sites(self, node_of: dict[int, int]):
        """Yield (probe key, call address) for the keys in *node_of*."""
        for key, call in self._trace_sites():
            if key in node_of:
                yield key, call

    def _build_np_index(self):
        """Build pre-sorted numpy arrays for vectorized distance lookup."""
        if not self.functions:
            return
        try:
            import numpy as _np

            starts = []
            ends = []
            dists = []
            for fname, (start, end) in self.functions.items():
                starts.append(start)
                # Cap end addresses — ELF parsing can produce garbage values
                ends.append(min(end, start + 100_000))
                dists.append(self._distances.get(fname, 10.0))
            order = _np.argsort(starts)
            self._func_starts_np = _np.array(starts, dtype=_np.int64)[order]
            self._func_ends_np = _np.array(ends, dtype=_np.int64)[order]
            self._func_dists_np = _np.array(dists, dtype=_np.float64)[order]

            if self._bb_value:
                b_starts = []
                b_ends = []
                b_dists = []
                for bs, value in self._bb_value.items():
                    func = self._addr_to_function(bs)
                    cfg = self._cfgs.get(func) if func else None
                    blk = cfg.blocks.get(bs) if cfg else None
                    if blk is not None:
                        b_starts.append(bs)
                        b_ends.append(blk.end)
                        b_dists.append(value)
                if b_starts:
                    order = _np.argsort(b_starts)
                    self._bb_starts_np = _np.array(b_starts, dtype=_np.int64)[order]
                    self._bb_ends_np = _np.array(b_ends, dtype=_np.int64)[order]
                    self._bb_dists_np = _np.array(b_dists, dtype=_np.float64)[order]
        except (ImportError, OverflowError):
            pass

    def _heuristic_distance(self, addr: int) -> float:
        """Heuristic distance for addresses not in any known function."""
        # Find nearest function by address
        min_dist = float("inf")
        for fname, (start, end) in self.functions.items():
            if start <= addr < end:
                return self._distances.get(fname, 10.0)
            d = min(abs(addr - start), abs(addr - end))
            if d < min_dist:
                min_dist = d
        # Scale: 1 byte away = 1.0 distance, capped at 20
        return min(min_dist / 64.0 + 2.0, 20.0)

    def seed_distance(self, edge_trace: set[tuple[int, int]]) -> float:
        """Compute average distance-to-target for a seed's execution trace.

        With CFG values available, averages only the *valued* blocks a
        trace hits (AFLGo semantics); a trace touching no valued block
        gets ``_NO_VALUE_DISTANCE``.  Otherwise falls back to the mean
        function-level distance over the trace's unique blocks.
        """
        if not edge_trace:
            return _NO_VALUE_DISTANCE

        if self._bb_value:
            return self._seed_distance_aflgo(edge_trace)

        if self._func_starts_np is None and self.functions:
            self._build_np_index()
        if self._func_starts_np is not None:
            return self._seed_distance_numpy(edge_trace)
        return self._seed_distance_python(edge_trace)

    def _seed_distance_aflgo(self, edge_trace: set[tuple[int, int]]) -> float:
        """AFLGo-mode mean over valued blocks (vectorized when possible)."""
        seen_bbs = {curr for _prev, curr in edge_trace}
        if not seen_bbs:
            return _NO_VALUE_DISTANCE

        if self._bb_starts_np is not None:
            import numpy as _np

            addrs = _np.array(sorted(seen_bbs), dtype=_np.int64)
            fs = self._bb_starts_np
            fe = self._bb_ends_np
            fd = self._bb_dists_np
            n = len(fs)
            idxs = _np.clip(_np.searchsorted(fs, addrs, side="right") - 1, 0, n - 1)
            in_range = (fs[idxs] <= addrs) & (addrs < fe[idxs])
            values = _np.where(in_range, fd[idxs], -1.0)
            valued = values[values >= 0.0]
            if len(valued) == 0:
                return _NO_VALUE_DISTANCE
            return float(valued.mean())

        distances = []
        for addr in seen_bbs:
            dist = self._bb_value_of(addr)
            if dist is not None:
                distances.append(dist)
        return sum(distances) / len(distances) if distances else _NO_VALUE_DISTANCE

    def _seed_distance_numpy(self, edge_trace: set[tuple[int, int]]) -> float:
        """Vectorized seed distance using numpy searchsorted (branch-free)."""
        import numpy as _np

        # Collect unique BB addresses
        seen_bbs: set[int] = set()
        bb_list = []
        for _prev, curr in edge_trace:
            if curr not in seen_bbs:
                seen_bbs.add(curr)
                bb_list.append(curr)
        if not bb_list:
            return _NO_VALUE_DISTANCE

        addrs = _np.array(bb_list, dtype=_np.int64)
        fs = self._func_starts_np
        fe = self._func_ends_np
        fd = self._func_dists_np
        n = len(fs)

        # Branch-free vectorized lookup: checks idx-1, idx, idx+1
        idxs = _np.clip(_np.searchsorted(fs, addrs, side="right") - 1, 0, n - 1)
        im = _np.clip(idxs - 1, 0, n - 1)
        ip = _np.minimum(idxs + 1, n - 1)

        s_m, e_m, d_m = fs[im], fe[im], fd[im]
        s_0, e_0, d_0 = fs[idxs], fe[idxs], fd[idxs]
        s_p, e_p = fs[ip], fe[ip]

        in_0 = (s_0 <= addrs) & (addrs < e_0)
        in_m = (s_m <= addrs) & (addrs < e_m)
        in_func = in_0 | in_m

        d1 = _np.minimum(_np.abs(addrs - s_m), _np.abs(addrs - e_m))
        d2 = _np.minimum(_np.abs(addrs - s_0), _np.abs(addrs - e_0))
        d3 = _np.minimum(_np.abs(addrs - s_p), _np.abs(addrs - e_p))
        fallback = _np.minimum(_np.minimum(_np.minimum(d1, d2), d3) / 64.0 + 2.0, 20.0)

        results = _np.where(in_func, _np.where(in_0, d_0, d_m), fallback)

        # Cache results
        for i, a in enumerate(bb_list):
            self._bb_distances[a] = float(results[i])

        return float(results.mean())

    def _seed_distance_python(self, edge_trace: set[tuple[int, int]]) -> float:
        """Pure-Python fallback."""
        distances = []
        seen_bbs: set[int] = set()
        for _prev_bb, curr_bb in edge_trace:
            if curr_bb not in seen_bbs:
                seen_bbs.add(curr_bb)
                distances.append(self.bb_distance(curr_bb))
        return sum(distances) / len(distances) if distances else _NO_VALUE_DISTANCE

    @property
    def max_distance(self) -> float:
        """Maximum distance value (for normalization).

        Cached after first computation — the distance tables are only
        modified during initialization, never during fuzzing.
        """
        if not hasattr(self, "_cached_max_distance"):
            self._cached_max_distance = None
        if self._cached_max_distance is not None:
            return self._cached_max_distance
        if self._bb_value:
            self._cached_max_distance = max(self._bb_value.values()) + 1.0
        elif self._distances:
            self._cached_max_distance = max(self._distances.values()) + 1.0
        else:
            self._cached_max_distance = 10.0
        return self._cached_max_distance

    def is_gate(self, bb_addr: int) -> bool:
        """True if the block containing *bb_addr* dominates a target block.

        Always False unless constructed with ``gate_bonus > 0`` — the
        gate set is only computed when the discount is enabled.
        """
        if not self._bb_gate:
            return False
        func = self._addr_to_function(bb_addr)
        cfg = self._cfgs.get(func) if func else None
        if cfg is None:
            return False
        blk = cfg.block_containing(bb_addr)
        return blk is not None and blk.start in self._bb_gate

    def is_target(self, bb_addr: int) -> bool:
        """Check if an address is inside a target block/function."""
        for start, end in self._target_bb_ranges:
            if start <= bb_addr < end:
                return True
        func_name = self._addr_to_function(bb_addr)
        if func_name is None:
            return False
        func_start = self.functions[func_name][0]
        return func_start in self.target_addrs
