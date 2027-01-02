"""Mutation operator dispatch and execution.

Extracted from Fuzzer class (~lines 1116-1845). Contains:
- All _op_* handler methods
- build_dispatch() — maps operator names to handlers (via REGISTRY)
- _havoc_mutate() / _apply_single_mutation() — random compound mutations
- build_ops() — builds list of available operators (via REGISTRY)
- _select_op() — selects operator via scheduling strategy
- _select_position() — selects byte position for mutation
- mutate() — main mutation orchestrator

Operator names, categories, and availability conditions are the single
source of truth in ``fuzzer_tool.core.operator_registry.REGISTRY``; this
module only supplies the ``_op_*`` handlers that the registry dispatches to.

Not every ``_op_*`` name is a registry handler: ``_op_declined`` (called
from ~30 format-aware handlers to record a decline) and ``_op_cost_feature``
(the per-arm entry of ``_context_vector`` for the contextual/c2ucb
strategies) are engine-internal helpers that no registry spec names, by
design. The 2026-11-24 review once read their absence from the registry as
dead code; both are load-bearing (pinned live by
tests/test_regression_operator_helpers_live.py).
"""

import bisect
import logging
import math
import os
import struct
from array import array
from enum import Enum
from functools import partial
from operator import is_

import numpy as np

from fuzzer_tool.core.aho_corasick import scanner_for_pairs
from fuzzer_tool.core.auto_dict import NO_HASH, harvest_tokens
from fuzzer_tool.core.byte_pca import MAX_ROWS, ByteGroups, Rotation, byte_groups, sketch_row
from fuzzer_tool.core.checksum_sites import hint_operands
from fuzzer_tool.core.clock import clock_of
from fuzzer_tool.core.cond_stmt import CondStmt
from fuzzer_tool.core.crc32 import crc32
from fuzzer_tool.core.gaussian import norm_cdf
from fuzzer_tool.core.gravity import DONOR_CANDIDATES, pair_terms, pick_index
from fuzzer_tool.core.hashing import hash64, hash64_len
from fuzzer_tool.core.interval_coloring import color_classes
from fuzzer_tool.core.live_bit_mask import LiveBitMaskEstimator
from fuzzer_tool.core.lru import LRUCache
from fuzzer_tool.core.mutations import (
    ARITH_MAX,
    INTERESTING_8,
    INTERESTING_16,
    INTERESTING_32,
    INTERESTING_UNSIGNED_8,
    INTERESTING_UNSIGNED_16,
    INTERESTING_UNSIGNED_32,
    MAGIC_TABLE,
    SPECIAL_STRINGS,
    arith_mid,
    ascii_num_replace,
    bit_cross,
    bit_majority,
    choose_len,
    could_be_arith,
    could_be_bitflip,
    could_be_interest,
    diff_evo,
    field_median,
    field_minmax,
    geo_mid,
    line_blend,
    lineage_step,
    masked_merge,
    nm_reflect,
    opposition,
    position_marginal,
    power_mid,
    radamsa_mutate_num,
    redundant_byte_table,
    splice,
    splice_common_prefix,
    splice_diff_located,
)
from fuzzer_tool.core.mutations.afl_det import det_variant
from fuzzer_tool.core.mutations.generic import InputMode, input_mode
from fuzzer_tool.core.mutations.int_encodings import (
    bcd_pack,
    bit_compress,
    bit_matrix_transpose,
    negabinary,
    sign_extend,
    timestamp_specials,
    varint_reencode,
)
from fuzzer_tool.core.mutations.murmur3 import murmur3_chain
from fuzzer_tool.core.mutations.reversible_int import reversible_chain
from fuzzer_tool.core.mutations.reversible_op import reversible_op
from fuzzer_tool.core.mutations.structured import _region
from fuzzer_tool.core.mutations.text_edges import line_ending_swap, nul_inject
from fuzzer_tool.core.mutator_interface import MutationContext
from fuzzer_tool.core.operator_registry import REGISTRY, format_gate_matches
from fuzzer_tool.core.schedulers.pos_burn_front import BurnFrontPositionScheduler
from fuzzer_tool.core.schedulers.pos_fibonacci import PositionFibonacciScheduler
from fuzzer_tool.core.schedulers.pos_round_robin import PositionRoundRobinScheduler
from fuzzer_tool.core.skipdet import MAX_DET_MUTATIONS, trace_mini_from_edges
from fuzzer_tool.core.swarm import SCOPE_SEED, SeedMasks, swarm_filter
from fuzzer_tool.services.position_arena import PositionArena
from fuzzer_tool.services.seed_picker import invasion_select
from fuzzer_tool.services.seed_stage import SeedStage, StageHold

log = logging.getLogger(__name__)

# ── invariant_break corpus scan ──────────────────────────────────────────
# Minimum corpus size before an "every input agrees here" offset is treated
# as a real invariant rather than a coincidence. Mirrors the availability
# predicate in operator_registry so a direct dispatch call is guarded too.
_INVARIANT_MIN_SAMPLES = 16
# Newest N seeds only. The scan is O(samples x length) and the invariant set
# converges quickly; scanning a 50k-entry corpus on every recompute would
# cost far more than the operator can repay.
_INVARIANT_SAMPLE_CAP = 128

# ── elite_fuse corpus scan ────────────────────────────────────────────────
# Need at least two seeds to pick two distinct parents from.
_ELITE_FUSE_MIN_CORPUS = 2
# Size of the "most coverage" pool that parents are drawn from. Keeping this
# small (rather than always taking the single top-2) means the op doesn't
# degenerate into repeatedly fusing the same pair once one seed pulls far
# ahead on edge count -- there is still randomness in which two elites meet.
_ELITE_FUSE_POOL_SIZE = 8

# bit_cross: corpus seeds sampled (then ancestry-checked) per call.
_BIT_CROSS_CANDIDATES = 16

# ── gravity splice donor (--splice-donor gravity) ─────────────────────────
# (m_base, m_donor, distance) for a pair with unknown coverage: zero donor
# mass, so it weighs 0 and never outbids a pair the model can measure.
_INERT_PAIR = (0.0, 0.0, 1.0)

# ── region-profile position weighting ────────────────────────────────────
# Distinct seeds to keep profiles for. The corpus is far larger than this,
# but seed selection is heavily skewed toward a working set, so a small LRU
# keeps the hit rate high. A miss costs ~1 ms of profiling; clear-on-full
# re-paid that for the whole working set on every overflow.
_REGION_CACHE_MAX = 64
# Distinguishes a cached None (seed not profilable) from a cache miss.
_REGION_MISS = object()
# profile_buffer() skips windows below 512 bytes, so anything shorter has no
# profile to weight by.
_REGION_MIN_LEN = 512

#: Below this length the early-exit scalar loop beats numpy call overhead
#: (measured crossover ~256 B).
_REDUNDANT_LUT_MIN_LEN = 256

# --wall-order: unsolved branches searched per condstmt_solve call. The
# alpha-beta wall search is factorial in one overlap component, so the
# window, not the wall, bounds it: worst case (one component) measured
# 0.29 / 0.54 / 1.27 ms per call at 4 / 5 / 6.
_WALL_WINDOW = 5

# _op_afl_det: parents whose sweep position is remembered (LRU beyond this),
# and how many consecutive no-op variants one call may skip before declining.
_AFL_DET_CURSOR_CAP = 4096
_AFL_DET_MAX_SKIP = 64

# ── region liveness (item 4, handover_skittercreek_tailslayer_port.md) ───
# Coverage-bit width the per-region LiveBitMaskEstimator folds edge ids
# into (edge_id % _LIVENESS_MAP_BITS). This is deliberately independent of
# the live SHM map_size: it only needs to be wide enough that two distinct
# edges rarely alias into the same bit within one region's observation
# window, not wide enough to be collision-free -- the estimator is already
# a one-sided, monotone-growing signal, so an occasional alias only costs
# a slightly-too-eager "not dead yet", never a false dead verdict.
_LIVENESS_MAP_BITS = 65536
# Consecutive coverage-diff observations with no new bit revealed before a
# region is considered converged-dead. Matches LiveBitMaskEstimator's own
# default and MASK_SWITCH_AFTER in the ported source.
#
# Threshold stability is established: four real campaigns
# (`zlib_read`, `png_read` pre- and post-fix, `jpeg_read`; see
# docs/sweeps/) converged to the same live mask at every
# `switch_after` in {50, 100, 200, 400, 800}, with zero false-dead
# verdicts.
#
# The FALSE-NEGATIVE rate is now measured, against the synthetic
# known-dead target (`tools/gen_synthetic_target.py`), via
# `tools/sweep_liveness_thresholds.py --synthetic-target --unstable 0`.
# Result (docs/sweeps/synthetic_liveness_calibration_2026-08-29.md): the
# dead region converges to a DEAD verdict at *every* switch_after in
# {50, 100, 200, 400, 800}, in exactly switch_after samples, and the live
# region never earns one -- false-negative and false-positive rate both 0.
# So on a measurable dead region switch_after is unconstrained from below
# by correctness; it only sets how many wasted mutations elapse before the
# down-weight engages. It is NOT lowered from 200 because the case that
# actually justifies a high floor -- a real cold-but-live region that emits
# a long no-growth run before its first edge -- is exactly the case no
# synthetic target can exhibit (the synthetic live region reveals an edge on
# sample 1). The dead side is measured; the cold-live floor stays a stated
# assumption about real targets. Rerun the sweep if a real target with a
# genuine dead region is ever added to the matrix.
# See handover_skittercreek_tailslayer_port.md ("What was removed", round 16).
_LIVENESS_SWITCH_AFTER = 200
# Multiplicative down-weight applied to a region's mutation-site weight
# once its liveness estimator has converged with an empty mask (i.e.
# "never once moved coverage across >= _LIVENESS_SWITCH_AFTER consecutive
# mutations touching it"). Deliberately not 0.0: convergence is strong
# evidence, not proof, and a hard-zero would make a misclassified region
# permanently unreachable by this weighting path. The synthetic-target
# sweep (see _LIVENESS_SWITCH_AFTER above) confirms this down-weight fires
# on the known-dead region and never on the live one, but it does not tune
# the magnitude: 0.1-vs-0.0 is a recoverability choice, not a measured
# optimum, and the synthetic target has no way to price the cost of a wrong
# verdict against the benefit of a right one. "not 0.0" stays what keeps a
# misclassified real cold-live region recoverable.
_LIVENESS_DEAD_WEIGHT = 0.1

# Operators whose edit is spread across the whole buffer, so that no single
# byte position describes what they touched. They take `_byte_idx` and never
# read it; the mutation loop nonetheless used to publish that unread position
# as `_last_mutation_offset`, which `Fuzzer.fuzz_one` hands straight to
# `record_coverage_diff` as "the byte position the mutation touched". The
# region liveness estimator then folded a whole-buffer reordering's coverage
# diff into whichever region a uniform draw happened to land in.
#
# Measured against a target with per-region ground truth
# (docs/sweeps/region_order_attribution_2026-09-04.md): under the fabricated
# offset the attribution is sound in 0.4% of observations and both known-dead
# regions are misread as live on every seed. Reporting None instead skips the
# observation, which is the honest outcome: `fuzz_one` already guards on
# `_liveness_offset is not None`, so no caller changes.
#
# Deliberately a short explicit list and not "every handler that takes
# `_byte_idx`" (139 of 156 do). A single-site operator that picks its own
# position is still misattributed, but it *has* a true offset to report; the
# fix there is to let handlers report one, which is a wider change than this.
# These five have no true offset to report at all. `tail_append` always
# edits at len(parent); the offset it is handed is never read.
_DELOCALISED_OPS = frozenset(
    {
        "block_shuffle_variable",
        "byte_shuffle",
        "chunk_shuffle",
        "coupled_pair",
        "grimoire_extend",
        "grimoire_recurse",
        "grimoire_string",
        "hmm_segment",
        "ltl_prefix",
        "redqueen_batch",
        "tail_append",
        "token_shuffle",
    }
)

# Operators whose contract permits producing nothing without that being a
# failure to record. `havoc` is measured by its sub-mutation count, not by
# whether the top-level buffer moved; `field_repair` re-establishes
# structural validity and is correct to be a no-op on an already-valid
# input, which its own docstring states.
_DECLINE_EXEMPT = frozenset({"havoc", "field_repair"})

# Seeds whose redqueen_batch color classes stay cached.
_RQ_BATCH_SEEDS = 256

# Records per region when the parent seed carries no inferred `record_stride`.
_REGION_SHUFFLE_RECORDS = 8

# ── havoc sub-mutation weighting ─────────────────────────────────────────
# _apply_single_mutation() dispatches to one of 11 inline branches. That
# choice was `r[0] % 11` -- flat odds, no feedback -- while every top-level
# operator above it is scheduled by a bandit fed real per-operator success
# rates. Havoc is reachable from every mutation round and applies 2-8
# sub-mutations per call (8-16 under stall recovery), so a mis-split inside
# it is a continuous tax rather than an occasional one.
#
# These are branches, not dispatchable operators: they stay out of REGISTRY
# (Hard Rule 12 governs op mutators, which need availability predicates and
# a handler) and out of the select_op()/record() scheduler interface, whose
# per-call cost the havoc hot path cannot absorb. The weighting here is
# deliberately the cheapest thing that consumes the same signal: O(1)
# integer counts, an O(256) table rebuild every _HAVOC_TABLE_REFRESH draws,
# and a single list index per draw.
HAVOC_SUB_OPS = (
    "bit_flip",
    "byte_set",
    "byte_swap",
    "insert_byte",
    "delete_block",
    "crc32_repair",
    "swap_regions",
    "endian_swap",
    "byte_insert",
    "random_byte",
    "shuffle_range",
)
_HAVOC_N = len(HAVOC_SUB_OPS)
# Sampling is a precomputed inverse-CDF table: 256 slots, each holding a
# branch index, indexed by the low byte of the draw. Measured against the
# alternatives at 2M draws (see tools/lib/bench_havoc_subop.py): uniform
# `r[0] % 11` 89ns, bisect over an 11-float CDF 313ns, this table 202ns --
# so the table halves the cost of the feature versus the obvious bisect.
# 256 slots quantize probabilities to 0.39%, well under the explore floor.
_HAVOC_TABLE_SLOTS = 256
# Mutation rounds between table rebuilds. The rebuild is triggered from
# mutate() and from credit_havoc_subops(), both of which run once per
# execution -- never from _apply_single_mutation, which runs 2-16 times per
# havoc selection. Keeping the refresh counter out of the inner loop saves
# two attribute operations per sub-mutation; the distribution moves on the
# scale of thousands of executions, so per-round granularity is ample.
_HAVOC_TABLE_REFRESH = 256

# Rounds of dictionary indices drawn at once under --stage-execs K > 1.
_DICT_DRAW_ROUNDS = 8
# Uniform mixing weight (EXP3-style). Guarantees every sub-mutation keeps
# at least _HAVOC_EXPLORE/_HAVOC_N ~= 1.4% of draws -- 3 of 256 table slots
# -- so a branch whose guard fails on small inputs (byte_swap,
# delete_block, shuffle_range) can recover once inputs grow instead of
# being starved permanently.
_HAVOC_EXPLORE = 0.15
# Halve all counts once any branch exceeds this many trials: keeps the
# ratios responsive to a target whose reachable behaviour shifts mid-run,
# and bounds float growth over billion-exec campaigns.
_HAVOC_DECAY_AT = 100_000.0
# Precomputed 1 << i, avoiding a shift per draw in the credit bitmask.
_HAVOC_BITS = tuple(1 << i for i in range(_HAVOC_N))

# Precomputed colorization lookup table: byte -> different value from same class.
# Avoids per-call table construction in _op_colorization().
_COLORIZE_TBL = bytearray(256)
for _b in range(256):
    if 0x30 <= _b <= 0x39:
        _COLORIZE_TBL[_b] = 0x30 + (_b * 7 + 3) % 10
    elif 0x41 <= _b <= 0x5A:
        _COLORIZE_TBL[_b] = 0x41 + (_b * 13 + 5) % 26
    elif 0x61 <= _b <= 0x7A:
        _COLORIZE_TBL[_b] = 0x61 + (_b * 17 + 7) % 26
    elif _b in (0x20, 0x09, 0x0A, 0x0D):
        _COLORIZE_TBL[_b] = (0x20, 0x09, 0x0A, 0x0D)[_b % 4]
    else:
        _COLORIZE_TBL[_b] = 0x21 + (_b * 31 + 11) % 94
_COLORIZE_TBL = bytes(_COLORIZE_TBL)

#: XOR 0xFF per byte, for ``bytes.translate``.
_INVERT_TABLE = bytes(b ^ 0xFF for b in range(256))

# Sentinel for "no cached pairs list yet", distinct from None -- None is a
# legitimate value of ctx.cmplog_pairs and must not read as a cache hit.
_MISSING = object()

# ── Contextual bandit (LinUCB) feature schema ────────────────────────────
# Coarse format buckets for the context one-hot. Deliberately coarser than
# _FORMAT_SNIFFERS in operator_registry.py (which gates ~15 format-specific
# operators individually) -- the bandit only needs "what kind of structure
# is this" to condition its ranking, not which exact mutator applies.
_CONTEXT_FORMAT_CATEGORIES = (
    "png",
    "jpeg",
    "compressed",  # gzip/zlib
    "image_other",  # gif/bmp/riff family (webp/webm)
    "archive",  # zip/isobmff
    "elf",
    "other",
)
# 6 scalar features (log-size, entropy, edge-coverage frac, lineage depth,
# cmplog-pairs-exist, corpus-size percentile) + format one-hot + input-mode
# one-hot (text/mixed/binary, AFL++ input_mode) + 1 per-arm
# operator-cost feature appended in _context_vector().
CONTEXT_DIM = 6 + len(_CONTEXT_FORMAT_CATEGORIES) + len(InputMode) + 1

# ── deterministic stage ───────────────────────────────────────────────────
# Effector-map codes. A position is skipped by the arithmetic and
# interesting-value passes only when it is positively known to be inert;
# anything unprobed stays in the schedule. Three states rather than a
# boolean because "flipping this byte changed nothing" and "this byte was
# never flipped" must not collapse: the byteflip pass can stop early under
# its quota, and _dedup_mutate can discard a mutant before it is executed,
# and in both cases a boolean map would read the position as inert and
# delete all but 9 of its mutants on no evidence at all.
_DET_EFF_UNKNOWN = 0
_DET_EFF_INERT = 1
_DET_EFF_LIVE = 2

# AFL's MAX_AUTO_EXTRAS: total tokens the auto-dictionary may add per run.
AUTO_DICT_CAP = 500
# Finished effector maps kept for the position arena's ``effector`` arm
# (core/schedulers/pos_effector.py), as sorted LIVE offsets per seed key.
MAX_EFF_SEEDS = 256
# In-flight seeds that sketch their byteflip traces for the PCA arm: each holds
# up to MAX_ROWS x SKETCH_COLS int16 (1 MiB), so the cap bounds the transient.
MAX_PCA_CAPTURES = 8


class DeterministicEffectorMap:
    """Per-seed effector map plus the position of the mutant in flight.

    AFL builds this during the byteflip 8/8 pass, which it has already paid
    for, and uses it to skip the arithmetic and interesting-value passes on
    bytes the target does not read. This tree ran every mutant per byte
    unconditionally while observing, on every one of those executions, the
    coverage that answers the question -- ``maybe_deterministic_mutation``
    routes deterministic mutants through the same execution path as every
    other mutation, so the information was computed and discarded.

    ``pending`` is the byte index of the byteflip mutant most recently
    yielded, or -1. The stream sets it; the caller reads it once and resets
    it. It exists so the yield type can stay ``bytes`` -- the stream has an
    equivalence-oracle test (``test_deterministic_stage_p1_1.py``) that
    compares mutants one by one against a reference implementation, and
    widening the yield to a tuple would have meant rewriting that oracle
    rather than keeping it as evidence.
    """

    __slots__ = ("eff", "hashes", "pending", "mags", "base_count", "rows")

    def __init__(self, length: int, capture: bool = False):
        self.eff = bytearray(length)
        # (byte idx, sketched trace) per LIVE flip, for the PCA arm; None = off.
        self.rows: list[tuple[int, np.ndarray]] | None = [] if capture else None
        # Edges the flip moved per byte (0 = inert/unmeasured), saturating at
        # the uint16 ceiling: the quantitative half of the map (Finch arm).
        self.mags = array("H", bytes(2 * length))
        # Distinct-edge count of this seed's own trace, learned from the first
        # inert flip (same path hash as the seed => same trace). 0 = unknown.
        self.base_count = 0
        # Path hash per flipped byte, NO_HASH if unchanged: auto-dict input.
        self.hashes = array("Q", bytes(8 * length))
        self.pending = -1


def _split_det_quota(costs: list[int], budget: int) -> list[int]:
    """Proportional per-pass quotas summing to *budget*, remainder to the
    largest under-allocated pass.

    Extracted verbatim from the inline version so the gated arithmetic /
    interesting split can reuse it. A flat prefix cap would delete entire
    later passes on large seeds; proportional shares keep every family
    running and consume the full budget.
    """
    total = sum(costs)
    if total <= budget:
        return list(costs)
    quotas = [int(budget * c / total) for c in costs]
    shortfall = budget - sum(quotas)
    order = sorted(range(len(costs)), key=lambda i: costs[i] - quotas[i], reverse=True)
    for i in order:
        if shortfall <= 0:
            break
        add = min(shortfall, costs[i] - quotas[i])
        if add > 0:
            quotas[i] += add
            shortfall -= add
    return quotas


# AFL's classic deterministic schedule, walked systematically across a seed
# rather than sampled at a random position by the bandit. This is the
# machinery core/skipdet.py names and gates (SkipDetector.should_det_fuzz)
# but that a first version of this feature only partly drove: it dispatched
# _op_bit_flip once per byte, and that handler picks a single random bit --
# so "bitflip 1/1" only ever touched 1/8th of the bits a real AFL
# deterministic pass covers. The generator below is the actual systematic
# walk: every bit, then every byte, then every arithmetic delta, then every
# interesting value, in order.


#: cmplog pool size from which ``prng_predict`` locates operands with the
#: pool's cached ``TokenScanner``; below it, one ``bytes.find`` per operand is
#: cheaper (warm, 4-byte draw: 10 pairs 1 vs 17 us, 500 pairs 50 vs 40 us at
#: 64 B / 379 vs 267 us at 4 KiB, 5000 pairs 0.56 vs 0.02 ms / 4.1 vs 0.65 ms).
PRNG_SCAN_MIN_PAIRS = 500


def _prng_offsets(src: bytes, pairs, width: int) -> list[int]:
    """Ascending first offsets in *src* of the *width*-byte operands in *pairs*."""
    if not pairs:
        return []

    if len(pairs) >= PRNG_SCAN_MIN_PAIRS:
        found = scanner_for_pairs(pairs).scan(src, min_len=width)
        return sorted({o[0] for t, o in found.items() if len(t) == width})

    seen: set[int] = set()
    for op_a, op_b in pairs:
        for op in (op_a, op_b):
            if len(op) != width:
                continue
            pos = src.find(op)
            if pos >= 0:
                seen.add(pos)
    return sorted(seen)


def _det_flip_seen(xor: int) -> bool:
    """Single-byte XOR the bitflip 1/1 or byteflip 8/8 pass already made."""
    return xor & (xor - 1) == 0 or xor == 0xFF


def _det_arith_near(old: int, new: int) -> bool:
    """*new* is *old* +/- 1..ARITH_MAX (mod 256): arith8's reach."""
    return min((new - old) & 0xFF, (old - new) & 0xFF) <= ARITH_MAX


def _det_byte_tables() -> tuple[tuple, tuple, bytes]:
    """Per-byte arith8 and interest8 rows plus the 8-bit coverage map.

    AFL's dedup: a pass skips what an earlier one made. Rows hold new byte
    values for an original byte, e.g. orig 0x00 -> arith8 drops +1, +2, +4
    (single-bit flips). ``seen[old << 8 | new]`` is 1 when any 8-bit pass
    (or no change) produces that byte, so wide passes skip it.
    """
    arith, interest = [], []
    seen = bytearray(1 << 16)
    for old in range(256):
        row = []
        for j in range(1, ARITH_MAX + 1):
            row += [v for v in ((old + j) & 0xFF, (old - j) & 0xFF) if not _det_flip_seen(old ^ v)]
        arith.append(tuple(row))

        interest.append(
            tuple(
                v
                for v in INTERESTING_UNSIGNED_8
                if v != old and not _det_flip_seen(old ^ v) and not _det_arith_near(old, v)
            )
        )

        # Mark only what the 8-bit passes reach: ~90 of 256 per row.
        base = old << 8
        reach = [old, old ^ 0xFF, *(old ^ (1 << b) for b in range(8)), *INTERESTING_UNSIGNED_8]
        reach += [(old + j) & 0xFF for j in range(-ARITH_MAX, ARITH_MAX + 1)]
        for new in reach:
            seen[base | (new & 0xFF)] = 1
    return tuple(arith), tuple(interest), bytes(seen)


_DET_ARITH8, _DET_INTEREST8, _DET_SEEN8 = _det_byte_tables()

# AFL widens interesting_16/32 with the narrower tables; masked, first kept.
_DET_WIDE_VALUES = {
    2: tuple(dict.fromkeys(v & 0xFFFF for v in INTERESTING_8 + INTERESTING_16)),
    4: tuple(
        dict.fromkeys(v & 0xFFFFFFFF for v in INTERESTING_8 + INTERESTING_16 + INTERESTING_32)
    ),
}
_DET_ENDIANS = ("little", "big")


def _det_arith_wide(old: bytes, width: int):
    """arith16/32 windows: LE then BE, + then -, carry past the low half only.

    A change that stays inside the low half is a narrower pass's mutant
    (AFL's rule), e.g. LE 0x41FF + 1 -> 0x4200 kept, 0x4100 + 1 skipped.
    """
    mask = (1 << (8 * width)) - 1
    low_mask = (1 << (4 * width)) - 1
    for endian in _DET_ENDIANS:
        v = int.from_bytes(old, endian)
        low = v & low_mask
        for j in range(low_mask - low + 1, ARITH_MAX + 1):
            yield ((v + j) & mask).to_bytes(width, endian)
        for j in range(low + 1, ARITH_MAX + 1):
            yield ((v - j) & mask).to_bytes(width, endian)


def _det_interest_wide(old: bytes, width: int):
    """interest16/32 windows: each value LE then BE."""
    for v in _DET_WIDE_VALUES[width]:
        for endian in _DET_ENDIANS:
            yield v.to_bytes(width, endian)


def _det_novel(ov: int, new: bytes, site: int, seen: set[int]) -> bool:
    """Whether a wide-pass window is new; records it in *seen* when so.

    *ov* is the old window as a big-endian int. Single-byte changes the
    8-bit passes reach are theirs. The rest are keyed exactly -- (first
    diff, span, changed bytes) packed into one int -- so LE/BE twins,
    value collisions (-129 LE == 32767 BE on 0x01FF) and overlapping
    32-bit windows yield once.
    """
    nv = int.from_bytes(new, "big")
    x = ov ^ nv
    if not x:
        return False

    # Byte offsets from the window's end: top = first diff, bottom = last.
    top = (x.bit_length() - 1) >> 3
    bottom = ((x & -x).bit_length() - 1) >> 3
    if top == bottom:
        shift = 8 * top
        if _DET_SEEN8[((ov >> shift) & 0xFF) << 8 | ((nv >> shift) & 0xFF)]:
            return False

    span = top - bottom
    first = site + len(new) - 1 - top
    key = (first << 35) | (span << 32) | ((nv >> (8 * bottom)) & ((1 << (8 * span + 8)) - 1))
    if key in seen:
        return False
    seen.add(key)
    return True


def _det_byte_pass(table, data, scratch, sites, quota, _seen):
    """arith8 / interest8: write each row value of *table* at every site."""
    n = 0
    for i in sites:
        if n >= quota:
            break
        orig = data[i]
        for new in table[orig]:
            if n >= quota:
                break
            scratch[i] = new
            yield bytes(scratch)
            n += 1
        scratch[i] = orig  # restore
    return n


def _det_wide_pass(width, candidates, data, scratch, sites, quota, seen):
    """arith16/32 / interest16/32: write each novel window at every site."""
    n = 0
    for i in sites:
        if n >= quota:
            break
        old = data[i : i + width]
        ov = int.from_bytes(old, "big")
        for new in candidates(old, width):
            if n >= quota:
                break
            if not _det_novel(ov, new, i, seen):
                continue
            scratch[i : i + width] = new
            yield bytes(scratch)
            n += 1
        scratch[i : i + width] = old  # restore
    return n


# Passes after byteflip, in AFL order: (width, upper-bound mutants per site, walk).
_DET_TAIL = (
    (1, 2 * ARITH_MAX, partial(_det_byte_pass, _DET_ARITH8)),
    (2, 4 * ARITH_MAX, partial(_det_wide_pass, 2, _det_arith_wide)),
    (4, 4 * ARITH_MAX, partial(_det_wide_pass, 4, _det_arith_wide)),
    (1, len(INTERESTING_UNSIGNED_8), partial(_det_byte_pass, _DET_INTEREST8)),
    (2, 2 * len(_DET_WIDE_VALUES[2]), partial(_det_wide_pass, 2, _det_interest_wide)),
    (4, 2 * len(_DET_WIDE_VALUES[4]), partial(_det_wide_pass, 4, _det_interest_wide)),
)


def _det_sites(order, length: int, width: int, eff: bytearray | None = None):
    """Window starts in visit order; with *eff*, only windows holding a non-inert byte."""
    last = length - width
    if eff is None:
        return order if width == 1 else [i for i in order if i <= last]
    return [
        i for i in order if i <= last and any(eff[k] != _DET_EFF_INERT for k in range(i, i + width))
    ]


def _det_cost_per_byte() -> int:
    """Upper-bound mutants per byte of the full schedule (dedup only lowers it)."""
    return 8 + 1 + sum(per for _w, per, _walk in _DET_TAIL)


def _det_start(length: int, fuzz_count: int, max_mutations: int = MAX_DET_MUTATIONS) -> int:
    """Start offset for a seed's deterministic stage.

    A truncated schedule covers ``span = max_mutations // _det_cost_per_byte()``
    bytes per pass, so rotating by ``fuzz_count * span`` tiles the seed
    across runs (e.g. len 4000, span 100: runs start at 0, 100, 200, ...).
    0 when the whole schedule fits: nothing to rotate toward.
    """
    per_byte = _det_cost_per_byte()
    if length == 0 or length * per_byte <= max_mutations:
        return 0
    span = max(1, max_mutations // per_byte)
    return (fuzz_count * span) % length


def _deterministic_mutation_stream(
    data: bytes,
    max_mutations: int = MAX_DET_MUTATIONS,
    effector: "DeterministicEffectorMap | None" = None,
    start: int = 0,
):
    """Yield mutants from AFL's classic deterministic schedule, in order.

    Walks bitflip 1/1, byte flip 8/8, arith 8/16/32 (+/-1..ARITH_MAX, LE
    then BE) and interesting 8/16/32 (LE then BE) across every position in
    *data* in turn. Each mutant changes one window of at most 4 bytes,
    which is what lets a deterministic stage attribute a coverage gain to a
    specific offset -- unlike havoc, which changes several positions in one
    round and can only credit the mutation as a whole.

    Passes after byteflip skip what an earlier pass made (AFL's dedup), so
    the stream holds no duplicate and no copy of the seed::

        orig 0x00: arith8 drops +1 (bit flip); arith16 LE 0x4100 + 1 is
        arith8's, so only carries (0x41FF + 1) run.

    Deliberately narrower than AFL++'s full schedule (no 2/1, 4/1, 16/8 or
    32/8 walks): those add coverage at steeply diminishing returns per exec.

    When *max_mutations* is smaller than the full schedule cost, the budget
    is split as a **per-pass quota** by upper-bound cost rather than a flat
    prefix, which would silently delete entire later passes. Dedup makes a
    pass yield fewer than its quota; the rest rolls into the next pass. The
    upper-bound overshoot is recorded on
    ``_deterministic_mutation_stream.last_truncated`` for stats.

    Args:
        data: The seed to generate a deterministic schedule for. Not
            mutated -- each yielded mutant is a fresh bytes object.
        max_mutations: Hard cap on total mutants yielded, so one huge seed
            can't turn a single deterministic pass into an unbounded stall.
            Distributed as a per-pass quota when the full schedule exceeds
            the cap.
        effector: Optional :class:`DeterministicEffectorMap`. When given,
            the byteflip 8/8 pass publishes each mutant's byte index on
            ``effector.pending`` so the caller can record whether the
            execution changed the trace, and the later passes then skip
            every window whose bytes are all positively marked inert.
            ``None`` reproduces the ungated schedule mutant for mutant.
        start: Byte offset every pass begins at, wrapping past the end
            (see :func:`_det_start`). 0 is the original order.

    Yields:
        bytes mutants, each one window away from *data*.
    """
    length = len(data)
    if length == 0:
        _deterministic_mutation_stream.last_truncated = 0
        return

    # Visit order shared by every pass; rotated so truncated passes reach
    # the tail on later runs (e.g. len 5, start 3 -> 3, 4, 0, 1, 2).
    start %= length
    order: range | list[int] = (
        range(length) if start == 0 else [*range(start, length), *range(start)]
    )

    # Upper-bound costs: bitflip 8/byte, byteflip 1/byte, then the tail.
    tail_sites = [_det_sites(order, length, width) for width, _per, _walk in _DET_TAIL]
    costs = [length * 8, length] + [
        len(sites) * per for sites, (_w, per, _walk) in zip(tail_sites, _DET_TAIL, strict=True)
    ]
    full_cost = sum(costs)
    if full_cost <= max_mutations:
        quotas = costs
        _deterministic_mutation_stream.last_truncated = 0
    else:
        quotas = _split_det_quota(costs, max_mutations)
        _deterministic_mutation_stream.last_truncated = full_cost - max_mutations

    # --- Persistent scratch buffer: mutate in place, yield, restore ---
    # Avoids O(n) bytearray(data) allocation per mutant (P1-1).
    # The bytes(scratch) copy per yield is still required by contract.
    scratch = bytearray(data)

    # bitflip 1/1: flip every bit in turn.
    q_bit = quotas[0]
    n = 0
    for byte_idx in order:
        if n >= q_bit:
            break
        orig = data[byte_idx]
        for bit in range(8):
            if n >= q_bit:
                break
            scratch[byte_idx] = orig ^ (1 << bit)
            yield bytes(scratch)
            n += 1
        scratch[byte_idx] = orig  # restore

    n += yield from _det_byteflip(data, scratch, order, quotas[1], effector)

    # ── effector gate ────────────────────────────────────────────────────
    # By the time the generator is resumed for the first arithmetic mutant,
    # the last byteflip mutant has already been executed and reported: the
    # caller runs and records mutant k before pulling mutant k+1.
    tail_quotas = quotas[2:]
    if effector is not None:
        gate = _det_effector_gate(effector, order, max_mutations - n, quotas)
        if gate is not None:
            tail_sites, tail_quotas = gate

    # Tail passes; unspent quota (dedup skips) rolls forward.
    seen: set[int] = set()
    spare = 0
    for (_w, _per, walk), sites, quota in zip(_DET_TAIL, tail_sites, tail_quotas, strict=True):
        budget = quota + spare
        spare = budget - (yield from walk(data, scratch, sites, budget, seen))


def _det_byteflip(data, scratch, order, quota, effector):
    """byte flip 8/8: XOR every byte with 0xFF in turn. Returns mutants yielded.

    This is the pass that builds the effector map. Every mutant here is
    executed by the normal pipeline anyway; publishing its byte index on
    `effector.pending` is the whole cost of learning which bytes the
    target reads.
    """
    pass_n = 0
    for byte_idx in order:
        if pass_n >= quota:
            break
        orig = data[byte_idx]
        scratch[byte_idx] = orig ^ 0xFF
        if effector is not None:
            effector.pending = byte_idx
        yield bytes(scratch)
        scratch[byte_idx] = orig  # restore
        pass_n += 1
    return pass_n


def _det_effector_gate(effector, order, remaining, quotas):
    """Drop inert windows and re-split the budget; None keeps the ungated plan.

    Only positively-inert positions are dropped; a window runs if any of
    its bytes is not inert. Positions the byteflip pass never reached
    (quota exhausted) and positions whose mutant was discarded before
    execution (_dedup_mutate re-rolls) stay UNKNOWN and keep their full
    schedule.
    """
    length = len(order)
    eff = effector.eff
    live = [i for i in order if eff[i] != _DET_EFF_INERT]
    # Fail-safe: a map that marks everything inert is evidence of a
    # broken measurement (unstable path hash, a target that timed out
    # under byteflips), not of a seed no byte of which is read. Treat it
    # as absent rather than deleting every remaining pass.
    if not live or len(live) >= length:
        return None
    tail_sites = [_det_sites(order, length, width, eff) for width, _per, _walk in _DET_TAIL]
    gated = [len(s) * per for s, (_w, per, _walk) in zip(tail_sites, _DET_TAIL, strict=True)]
    # Re-split the remaining budget against the gated costs. The
    # up-front quotas were sized for every position; leaving them in
    # place would hand these passes an allowance for windows they now
    # skip and the budget would go unspent instead of reaching further
    # into the seed.
    tail_quotas = _split_det_quota(gated, max(0, remaining))
    _deterministic_mutation_stream.last_truncated = (
        (length * 8 - quotas[0]) + (length - quotas[1]) + max(0, sum(gated) - sum(tail_quotas))
    )
    return tail_sites, tail_quotas


# Mutants the most recent call would have produced beyond max_mutations.
# Surfaced for stats; 0 when the schedule fit under the cap.
_deterministic_mutation_stream.last_truncated = 0


#: No-Elo selection order, highest first: with Elo off, the first enabled
#: scheduler here selects every operator. ``cem`` and ``invasion`` are
#: absent on purpose -- both ride on ``f.mc`` and ``mc_bandit``, which the
#: ``bandit`` entry already claims ahead of them. ``consolidated_v2`` leads,
#: then ``consolidated_v1``: they are the schedulers built to be the one that
#: runs (see core/schedulers/op_consolidated_v1.py, op_consolidated_v2.py), so
#: enabling one alongside others without Elo means it selects. Pinned by
#: test_regression_scheduler_fallback_precedence.
_FALLBACK_PRECEDENCE = (
    "consolidated_v2",
    "consolidated_v1",
    "replicator",
    "mopt",
    "bandit",
    "exp3",
    "exp4",
    "eps_greedy",
    "hierarchical",
    "gp_ucb",
    "bo_gp_ucb",
    "cmaes",
    "contextual",
    "c2ucb",
    "ducb",
    "swucb",
    "kl_ducb",
    "kl_swucb",
    "cucb",
    "cusum_ucb",
    # Convergence harness, 12 seeds: DecayingBest late-share min 0.789
    # (ducb_auto), 0.991 (ms_ucb), 0.997 (scale_ucb) vs ducb 0.701.
    "ducb_auto",
    "ms_ucb",
    "scale_ucb",
    "moss",
    "bayes_ucb",
    "fpl",
    "successive_elim",
    "las_vegas",
    "round_robin",
    # Uniform random operator scheduler: signal-free baseline, same posture as
    # round_robin (real strategy, not a floor; reachable without --elo).
    # Pinned by test_regression_scheduler_fallback_precedence.
    "uniform",
    # canary, op_katz, op_kuramoto, op_tang, op_kruskal_count, op_firefly,
    # op_tpe, op_strata, op_stride, op_p2c, op_good_turing, op_genetic, op_hrrn,
    # op_qlearn,
    # op_tabu, op_hill_climb, op_pair_cover, gradient, reactive, whittle, corral, softmax, topk,
    # tsallis, kalman_ts, gamma_poisson, ids, phe, exp3_ix, regret_matching, automaton,
    # ant_colony are deliberately absent
    # here: they are unproven exploratory arms
    # (see their module docstrings) that should only ever be reached via
    # Elo explicitly choosing them, not by being the top-precedence live
    # selector whenever someone enables the flag without --elo -- the same
    # reasoning canary already documents. gradient was added to this list
    # by an earlier commit and moved back out here: on this project's own
    # convergence harness it has no non-stationary forgetting mechanism
    # (see core/schedulers/op_gradient.py) and one seed in a 40-seed
    # stationary-only sweep collapsed to near-zero tail share at its
    # original default alpha -- not the profile of an arm that should be
    # any campaign's silent default without --elo. whittle's restless
    # assumption (passive_decay) is an unmeasured guess pending the
    # ablation-CSV operator column (see core/schedulers/op_whittle.py) and it
    # has not been run against the convergence harness at all yet. corral
    # passes the stationary harness comfortably but its recovery on
    # DecayingBest is seed-fragile (best_late share min 0.006, median 0.777
    # over 12 seeds -- see core/schedulers/op_corral.py), which is the same
    # profile that moved gradient back out. fewa is absent for the same
    # reason: its confidence constant is a paper-native default, not a
    # swept one (see core/schedulers/op_fewa.py), and it has not been run
    # against this project's own convergence harness at all yet -- it
    # should only ever be reached via Elo explicitly choosing it. op_kuramoto
    # is absent for the same reason op_katz/op_tang are: whether operators
    # behave anything like coupled phase oscillators is an open empirical
    # question this arm exists to test, not a settled premise (see
    # core/schedulers/op_kuramoto.py), and it has not been run against the
    # convergence harness or a real bench_paired A/B at all yet. op_firefly
    # carries the same caveat: whether firefly attraction says anything
    # useful about operator scheduling that MOpt's PSO does not is an open
    # empirical question (see core/schedulers/op_firefly.py), untested
    # against the convergence harness or a real bench_paired A/B.
)


#: Strategies whose scheduler is ``f.<attr>`` with a plain ``select_op(ops)``
#: and no swarm particle id. ``select_op`` dispatches these by lookup.
_PLAIN_STRATEGIES = {
    "consolidated_v2": "_consolidated_v2",
    "consolidated_v1": "_consolidated_v1",
    "replicator": "_replicator",
    "exp3": "_exp3",
    "exp4": "_exp4",
    "eps_greedy": "_eps_greedy",
    "hierarchical": "_hierarchical",
    "gp_ucb": "_gp_ucb",
    "bo_gp_ucb": "_bo_gp_ucb",
    "cmaes": "_cmaes",
    "ducb": "_ducb",
    "swucb": "_swucb",
    "kl_ducb": "_kl_ducb",
    "kl_swucb": "_kl_swucb",
    "cucb": "_cucb",
    "cusum_ucb": "_cusum_ucb",
    "ducb_auto": "_ducb_auto",
    "ms_ucb": "_ms_ucb",
    "scale_ucb": "_scale_ucb",
    "fewa": "_fewa",
    "moss": "_moss",
    "bayes_ucb": "_bayes_ucb",
    "fpl": "_fpl",
    "gradient": "_gradient",
    "reactive": "_reactive",
    "whittle": "_whittle",
    "successive_elim": "_successive_elim",
    "las_vegas": "_las_vegas",
    "corral": "_corral",
    "tsallis": "_tsallis",
    "kalman_ts": "_kalman_ts",
    "gamma_poisson": "_gamma_poisson",
    "ids": "_ids",
    "phe": "_phe",
    "exp3_ix": "_exp3_ix",
    "regret_matching": "_regret_matching",
    "automaton": "_automaton",
    "ant_colony": "_ant_colony",
    "round_robin": "_round_robin",
    "uniform": "_uniform",
    "canary": "_canary",
    "op_katz": "_op_katz",
    "op_kuramoto": "_op_kuramoto",
    "op_tang": "_op_tang",
    "op_kruskal_count": "_op_kruskal_count",
    "op_credit": "_op_credit",
    "op_tpe": "_op_tpe",
    "op_strata": "_op_strata",
    "op_stride": "_op_stride",
    "op_p2c": "_op_p2c",
    "op_hrrn": "_op_hrrn",
    "op_qlearn": "_op_qlearn",
    "op_tabu": "_op_tabu",
    "op_hill_climb": "_op_hill_climb",
    "op_pair_cover": "_op_pair_cover",
    "op_good_turing": "_op_good_turing",
    "op_genetic": "_op_genetic",
    "softmax": "_softmax",
    "topk": "_topk",
}


def operator_strategy_pool(f) -> list[str]:
    """The operator-strategy ballot: every scheduler that can select right now.

    One list, read by both sides of the Elo meta-strategy. ``select_op``
    offers it to ``select_strategy``; ``Fuzzer._record_operator_strategy_matches``
    plays the selected strategy against the rest of it. Those two used to be
    two hand-kept lists, and they drifted in both directions at once:

    - ``kl_ducb`` and ``kl_swucb`` were on the selection side and missing
      from the opponent side, so a match involving them was recorded only
      when they were the one selected -- their ratings moved on half their
      games, the same asymmetry already fixed once for cmaes.
    - ``fpl`` was on the opponent side and missing from the selection side:
      it collected ratings as a phantom opponent while never being offered.

    Order is ballot order; ``select_strategy`` falls back to the first entry
    while nothing is rated yet, so it is not cosmetic.
    """
    available = []
    if f._use_consolidated_v2 and f._consolidated_v2:
        available.append("consolidated_v2")
    if f._use_consolidated_v1 and f._consolidated_v1:
        available.append("consolidated_v1")
    if f._use_replicator and f._replicator:
        available.append("replicator")
    if f.mc and f.mc_bandit:
        available.append("bandit")
    if f._use_mopt and f._mopt:
        available.append("mopt")
    if f.mc and f.mc_cem and f.mc.cem_fitted:
        available.append("cem")
    if f._use_exp3 and f._exp3:
        available.append("exp3")
    if f._use_exp4 and f._exp4:
        available.append("exp4")
    if f._use_eps_greedy and f._eps_greedy:
        available.append("eps_greedy")
    if f._use_hierarchical and f._hierarchical:
        available.append("hierarchical")
    if f._use_gp_ucb and f._gp_ucb:
        available.append("gp_ucb")
    if f._use_bo_gp_ucb and f._bo_gp_ucb:
        available.append("bo_gp_ucb")
    # dispatch branch in select_op and `_use_cmaes` had a branch in the no-Elo
    # fallback chain. The effect was not a preference, it was a
    # disappearance: with --elo on and any other scheduler enabled, Elo
    # picked a strategy from this list, the chain matched that strategy's
    # branch, and the fallback chain -- the only place cmaes could ever
    # be reached -- was never evaluated. `--cma-es --elo` ran CMA-ES that
    # was arm-registered and fed record() on every outcome, and let it
    # select nothing at all. Its dispatch branch was dead code.
    if f._use_cmaes and f._cmaes:
        available.append("cmaes")
    if f._use_contextual and f._contextual:
        available.append("contextual")
    if f._use_c2ucb and f._c2ucb:
        available.append("c2ucb")
    if f._use_ducb and f._ducb:
        available.append("ducb")
    if f._use_kl_ducb and f._kl_ducb:
        available.append("kl_ducb")
    if f._use_swucb and f._swucb:
        available.append("swucb")
    if f._use_kl_swucb and f._kl_swucb:
        available.append("kl_swucb")
    if f._use_cucb and f._cucb:
        available.append("cucb")
    if f._use_cusum_ucb and f._cusum_ucb:
        available.append("cusum_ucb")
    if f._use_ducb_auto and f._ducb_auto:
        available.append("ducb_auto")
    if f._use_ms_ucb and f._ms_ucb:
        available.append("ms_ucb")
    if f._use_scale_ucb and f._scale_ucb:
        available.append("scale_ucb")
    if f._use_fewa and f._fewa:
        available.append("fewa")
    if f._use_moss and f._moss:
        available.append("moss")
    if f._use_las_vegas and f._las_vegas:
        available.append("las_vegas")
    if f._use_bayes_ucb and f._bayes_ucb:
        available.append("bayes_ucb")
    if f._use_fpl and f._fpl:
        available.append("fpl")
    if f._use_corral and f._corral:
        available.append("corral")
    if f._use_tsallis and f._tsallis:
        available.append("tsallis")
    if f._use_kalman_ts and f._kalman_ts:
        available.append("kalman_ts")
    if f._use_gamma_poisson and f._gamma_poisson:
        available.append("gamma_poisson")
    if f._use_ids and f._ids:
        available.append("ids")
    if f._use_phe and f._phe:
        available.append("phe")
    if f._use_exp3_ix and f._exp3_ix:
        available.append("exp3_ix")
    if f._use_regret_matching and f._regret_matching:
        available.append("regret_matching")
    if f._use_automaton and f._automaton:
        available.append("automaton")
    if f._use_ant_colony and f._ant_colony:
        available.append("ant_colony")
    if f._use_gradient and f._gradient:
        available.append("gradient")
    if f._use_reactive and f._reactive:
        available.append("reactive")
    if f._use_whittle and f._whittle:
        available.append("whittle")
    if f._use_successive_elim and f._successive_elim:
        available.append("successive_elim")
    if f._use_invasion and f.mc and f.mc_bandit:
        available.append("invasion")
    if f._use_round_robin and f._round_robin:
        available.append("round_robin")
    if f._use_uniform and f._uniform:
        available.append("uniform")
    if f._use_canary and f._canary:
        available.append("canary")
    if f._use_op_katz and f._op_katz:
        available.append("op_katz")
    if f._use_op_kuramoto and f._op_kuramoto:
        available.append("op_kuramoto")
    if f._use_op_tang and f._op_tang:
        available.append("op_tang")
    if f._use_op_kruskal_count and f._op_kruskal_count:
        available.append("op_kruskal_count")
    if f._use_op_firefly and f._op_firefly:
        available.append("op_firefly")
    # Leaves the ballot while the preflight gate is closed: under per-process ids
    # every phantom id is a "discovery", and credit for those is noise (F1, F11).
    if f._use_op_credit and f._op_credit and f._op_credit.available():
        available.append("op_credit")
    if f._use_op_tpe and f._op_tpe:
        available.append("op_tpe")
    if f._use_op_strata and f._op_strata:
        available.append("op_strata")
    if f._use_op_stride and f._op_stride:
        available.append("op_stride")
    if f._use_op_p2c and f._op_p2c:
        available.append("op_p2c")
    if f._use_op_hrrn and f._op_hrrn:
        available.append("op_hrrn")
    if f._use_op_qlearn and f._op_qlearn:
        available.append("op_qlearn")
    if f._use_op_tabu and f._op_tabu:
        available.append("op_tabu")
    if f._use_op_hill_climb and f._op_hill_climb:
        available.append("op_hill_climb")
    if f._use_op_pair_cover and f._op_pair_cover:
        available.append("op_pair_cover")
    if f._use_op_good_turing and f._op_good_turing:
        available.append("op_good_turing")
    if f._use_op_genetic and f._op_genetic:
        available.append("op_genetic")
    if f._use_softmax and f._softmax:
        available.append("softmax")
    if f._use_topk and f._topk:
        available.append("topk")
    return available


def _rq_xor(buf, offset, vb, rng):
    buf[offset] = (vb ^ rng.randint(1, 255)) & 0xFF


def _rq_arith(buf, offset, vb, rng):
    buf[offset] = (vb - rng.randint(-128, 127)) & 0xFF


def _rq_boundary(buf, offset, vb, _rng):
    buf[offset] = (vb - 1) & 0xFF


def _rq_hex(buf, offset, vb, _rng):
    buf[offset] = b"0123456789abcdef"[vb % 16]


def _rq_toupper(buf, offset, vb, _rng):
    if ord("a") <= buf[offset] <= ord("z"):
        buf[offset] = buf[offset] - 0x20
    else:
        buf[offset] = ord("A") + (vb % 26)


def _rq_tolower(buf, offset, vb, _rng):
    if ord("A") <= buf[offset] <= ord("Z"):
        buf[offset] = buf[offset] + 0x20
    else:
        buf[offset] = ord("a") + (vb % 26)


#: RedQueen single-byte fallback transforms (``_rq_byte_fallback``), by name.
_RQ_BYTE_TRANSFORMS = {
    "xor": _rq_xor,
    "arithmetic": _rq_arith,
    "boundary": _rq_boundary,
    "hex": _rq_hex,
    "toupper": _rq_toupper,
    "tolower": _rq_tolower,
}


# ── _op_line_mutate modes: edit the line list in place (len(parts) >= 2) ──


def _line_del(parts, rng):
    idx = rng.randint(0, len(parts) - 1)
    del parts[idx]


def _line_dup(parts, rng):
    idx = rng.randint(0, len(parts) - 1)
    parts.insert(idx + 1, parts[idx])


def _line_swap(parts, rng):
    if len(parts) < 2:
        return
    idx = rng.randint(0, len(parts) - 2)
    parts[idx], parts[idx + 1] = parts[idx + 1], parts[idx]


def _line_perm(parts, rng):
    """Shuffle a subset of lines."""
    if len(parts) < 3:
        return
    start = rng.randint(0, len(parts) - 3)
    end = min(start + rng.randint(2, 6), len(parts))
    segment = parts[start:end]
    rng.shuffle(segment)
    parts[start:end] = segment


def _line_repeat(parts, rng):
    if len(parts) < 1:
        return
    idx = rng.randint(0, len(parts) - 1)
    n = rng.randint(1, 32)
    for _ in range(n):
        parts.insert(idx, parts[idx])


def _line_clone(parts, rng):
    if len(parts) < 2:
        return
    src = rng.randint(0, len(parts) - 1)
    dst = rng.randint(0, len(parts) - 1)
    parts.insert(dst, parts[src])


_LINE_MUTATORS = {
    "del": _line_del,
    "dup": _line_dup,
    "swap": _line_swap,
    "perm": _line_perm,
    "repeat": _line_repeat,
    "clone": _line_clone,
}


def _weizz_repair_len(out, smap, rng, flag) -> bool:
    """Rewrite one IS_LEN field of *out* in place; True if one was written."""
    len_spans = smap.flagged_spans(flag)
    if not len_spans:
        return False
    start, end, _cid = rng.choice(len_spans)
    width = end - start
    if not (1 <= width <= 8 and end <= len(out)):
        return False
    # Region whose size we advertise: from end of length field to
    # the start of the next field, or EOF.
    fields = smap.field_spans()
    next_start = next((fs for fs, _fe, _ in fields if fs >= end), len(out))
    payload_len = max(0, next_start - end)
    # Occasionally use off-by-one / double for adversarial value.
    mode = rng.randint(0, 5)
    if mode == 0:
        payload_len = (payload_len + 1) & ((1 << (8 * width)) - 1)
    elif mode == 1:
        payload_len = (payload_len * 2) & ((1 << (8 * width)) - 1)
    elif mode == 2:
        payload_len = 0
    endian = "little" if rng.randint(0, 1) == 0 else "big"
    try:
        encoded = payload_len.to_bytes(width, endian)
    except OverflowError:
        encoded = (payload_len & ((1 << (8 * width)) - 1)).to_bytes(width, endian)
    out[start:end] = encoded
    return True


def _weizz_repair_crc(out, smap, rng, flag) -> bool:
    """Rewrite one 4-byte IS_CHECKSUM field with CRC-32 of its prefix."""
    crc_spans = smap.flagged_spans(flag)
    if not crc_spans:
        return False
    start, end, _cid = rng.choice(crc_spans)
    if end - start != 4 or end > len(out):
        return False
    body = bytes(out[:start])
    digest = crc32(body) & 0xFFFFFFFF
    endian = "little" if rng.randint(0, 1) == 0 else "big"
    out[start:end] = digest.to_bytes(4, endian)
    return True


def _rq_overwrite(buf, off, payload) -> None:
    """Write *payload* at *off*, dropping bytes past the end of *buf*."""
    for j, b_val in enumerate(payload):
        if off + j < len(buf):
            buf[off + j] = b_val


def _rq_replay_matches(buf, matches, rng) -> None:
    """_op_redqueen: swap op_a for op_b where the recorded match still holds."""
    for _ in range(rng.randint(1, min(4, len(matches)))):
        off, op_a, op_b = rng.choice(matches)
        end = off + len(op_a)
        if end <= len(buf) and bytes(buf[off:end]) == op_a:
            _rq_overwrite(buf, off, op_b)


def _rq_batch_classes(matches) -> list[list[int]]:
    """Match indices grouped so spans in a group never overlap.

    A span covers op_b too: a longer replacement writes past op_a.

        (0,AAAA) (2,AABB) (8,CCCC)  ->  [[0, 2], [1]]
    """
    starts = [m[0] for m in matches]
    ends = [off + max(len(a), len(b), 1) for off, a, b in matches]
    return color_classes(starts, ends)


def _rq_replay_batch(buf, matches, classes, rng) -> None:
    """_op_redqueen_batch: replay one class of pairwise disjoint matches."""
    for i in rng.choice(classes):
        off, op_a, op_b = matches[i]
        end = off + len(op_a)
        if end <= len(buf) and bytes(buf[off:end]) == op_a:
            _rq_overwrite(buf, off, op_b)


def _rq_splice_tokens(buf, offsets, tokens, rng) -> None:
    """_op_redqueen: write a random cmplog token at a recorded offset."""
    for _ in range(rng.randint(1, min(4, len(offsets)))):
        off = rng.choice(offsets)
        if off < len(buf):
            _rq_overwrite(buf, off, rng.choice(tokens))


# Below this size numpy's dispatch cost exceeds the Python scan (measured:
# 64 B 3.3 vs 2.4 us; 4 KiB 7 vs 165 us).
_ASCII_SCAN_NP_MIN = 256


def _ascii_positions(buf) -> "range | list[int] | np.ndarray":
    """Indices of bytes < 0x80, in ascending order.

    All-ASCII buffers (``isascii`` is a word-at-a-time C scan) skip the scan:
    every index qualifies. Same length, same order as the old comprehension,
    so ``rng.choice`` draws identically.
    """
    if buf.isascii():
        return range(len(buf))
    if len(buf) < _ASCII_SCAN_NP_MIN:
        return [i for i, b in enumerate(buf) if b < 0x80]
    return np.flatnonzero(np.frombuffer(buf, dtype=np.uint8) < 0x80)


def _havoc_rare(buf, op, r, rng, max_len) -> None:
    """Havoc branches 5-10 of ``_apply_single_mutation`` (split for CCN).

    Same draws ``r`` as inline. *buf* is non-empty, so the old ``and buf``
    guards on 7-9 were always true and are dropped.
    """
    if op == 5 and len(buf) >= 4:  # CRC32 repair
        pos = r[1] % max(1, len(buf) - 3)
        buf[pos : pos + 4] = crc32(bytes(buf[:pos])).to_bytes(4, "big")
    elif op == 6 and len(buf) >= 2:  # swap regions
        i = r[1] % (len(buf) - 1)
        j = i + 1 + r[2] % (len(buf) - i - 1)
        # size must also respect len(buf) - j, or buf[j : j + size] comes
        # back shorter than `size` and the slice assignments below change
        # buf's length instead of swapping two equal-sized regions.
        size = 1 + r[3] % min(j - i, 8, len(buf) - j)
        a = buf[i : i + size]
        b = buf[j : j + size]
        buf[i : i + size] = b
        buf[j : j + size] = a
    elif op == 7:  # endianness swap
        width = 2 if r[1] % 2 == 0 else 4
        if len(buf) >= width:
            idx = r[2] % (len(buf) - width + 1)
            val = int.from_bytes(buf[idx : idx + width], "little")
            buf[idx : idx + width] = val.to_bytes(width, "big")
    elif op == 8:  # byte insert
        if len(buf) < max_len:
            idx = r[1] % (len(buf) + 1)
            buf.insert(idx, r[2] % 256)
    elif op == 9:  # random byte
        idx = r[1] % len(buf)
        buf[idx] = r[2] % 256
    elif op == 10 and len(buf) >= 2:  # shuffle range
        start = r[1] % (len(buf) - 1)
        end = min(start + 2 + r[2] % 7, len(buf))
        region = buf[start:end]
        rng.shuffle(region)
        buf[start:end] = region


#: Below this length a Python byte loop beats np.bincount's call overhead
#: (measured: 64 B 3.1us vs 6.1us; 1 KiB 31.6us vs 4.3us).
_NP_HIST_MIN = 128


def _byte_entropy_norm(data: bytes) -> float:
    """Shannon entropy of *data*'s bytes / 8, in [0, 1]; 0.0 when empty."""
    if not data:
        return 0.0
    n = len(data)
    if n >= _NP_HIST_MIN:
        counts = np.bincount(np.frombuffer(data, np.uint8), minlength=256).tolist()
    else:
        counts = [0] * 256
        for byte in data:
            counts[byte] += 1
    entropy = 0.0
    for c in counts:
        if c:
            p = c / n
            entropy -= p * math.log2(p)
    return entropy / 8.0


def _seed_meta_features(f, data: bytes) -> tuple[float, float]:
    """(edge-coverage fraction, lineage depth / 20) from *data*'s seed meta."""
    meta = f.seed_meta.get(data) if hasattr(f, "seed_meta") else None
    edge_tracker = getattr(f, "_edge_tracker", None)
    map_size = getattr(edge_tracker, "map_size", 0) if edge_tracker else 0
    edge_count = meta.get("coverage_edges", 0) if meta else 0
    edge_frac = min(edge_count / map_size, 1.0) if map_size else 0.0

    lineage_depth = meta.get("lineage_depth", 0) if meta else 0
    return edge_frac, min(lineage_depth / 20.0, 1.0)


def _fold_bits(edges: set, map_size: int) -> int:
    """``OR`` of ``1 << (e % map_size)`` over *edges*, in one pass.

    A per-edge ``|=`` reallocates the map-wide int each time: 42 ms per
    call on ffmpeg's few-thousand-edge diffs.
    """
    if not edges:
        return 0

    ids = np.fromiter(edges, dtype=np.uint64, count=len(edges)) % np.uint64(map_size)
    mask = np.zeros(map_size, dtype=bool)
    mask[ids] = True
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def _log_liveness(region_idx: int, diff_bits: int, diff_edges: set, map_size: int) -> None:
    """Append one (region, diff bits) row to $FUZZER_LIVENESS_LOG, if set.

    Temporary env-gated instrumentation for the item 4 real-corpus
    sensitivity sweep. Logs every (region, diff_bits) observation the
    production estimator consumes, using the same sparse TSV format as
    the round-9/10 sweep data. Zero-cost when FUZZER_LIVENESS_LOG is unset.
    """
    _liveness_log = os.getenv("FUZZER_LIVENESS_LOG")
    if not _liveness_log:
        return
    if diff_bits == 0:
        _line = f"{region_idx}\t\n"
    else:
        _bits = sorted({e % map_size for e in diff_edges})
        _line = f"{region_idx}\t{','.join(map(str, _bits))}\n"
    try:
        with open(_liveness_log, "a") as _lf:
            _lf.write(_line)
    except OSError:
        pass


def _phase_position(f, data: bytes, buf_len: int):
    """select_position's phase-locked pick from the parent's record stride."""
    meta = f.seed_meta.get(data)
    return f._get_phase_weighted_position(buf_len, meta.get("record_stride") if meta else None)


class _SegAction(Enum):
    """hmm_segment's edit of one field span."""

    HAVOC = 0
    SPLICE = 1
    DUP = 2
    DELETE = 3


# Position plan slots, in select_position's candidate-list order (the order
# rng.choice sees). Evaluation order is the plan's own order.
(
    _SLOT_SENS,
    _SLOT_TE,
    _SLOT_PHASE,
    _SLOT_MI,
    _SLOT_CRASH_MI,
    _SLOT_REGION,
    _SLOT_FIELD,
    _SLOT_BURN,
    _SLOT_RR,
    _SLOT_FIB,
    _SLOT_HMM,
) = range(11)
_POS_SLOT_COUNT = 11


class StallMode(Enum):
    """Op choice during stall recovery (--stall-mode)."""

    RANDOM = "random"  # uniform over every available op
    EXPLOIT = "exploit"  # AFL++ -P: only the precise bands (EXPLOIT_BANDS)


# Bands an exploit-mode stall draws from: input-to-state, solvers, dictionary.
EXPLOIT_BANDS = ("adaptive", "dict")


def _round_mutations(f) -> int:
    """Mutations this round: -M scaled by seed energy and the 1/5 rule, floored at 16 in stall recovery."""
    n_mutations = f.mutations_per_input
    # Apply seed-level energy multiplier from SeedScorer
    if hasattr(f, "_last_perf_score") and f._last_perf_score != 100.0:
        n_mutations = max(1, int(n_mutations * f._last_perf_score / 100.0))
    # 1/5 rule: stack more when rounds keep finding coverage, fewer when not.
    if f._one_fifth is not None:
        n_mutations = max(1, round(n_mutations * f._one_fifth.scale()))
    if f._stall_recovery_active:
        n_mutations = max(n_mutations, 16)
    return n_mutations


class OperatorEngine:
    """Manages mutation operator selection and execution.

    Holds a reference to the Fuzzer instance. Scheduler/bandit machinery
    (``select_op``, ``build_ops``, ``maybe_deterministic_mutation``,
    ``select_position``, ``_build_shared_context``, havoc-subop credit
    tracking) reads ``self.f`` directly and legitimately -- that code
    picks *which* operator runs and needs deep, mutable fuzzer state
    (bandit stats, dictionary-scratch cursor position, EMA timers) that
    doesn't fit a read-only per-round snapshot.

    ``self.ctx`` narrows the state actually read by the ``_op_*`` mutation
    handlers themselves (see ``core/mutator_interface.py``,
    docs/port-backlog.md item F1) to a ``MutationContext``. It is a
    property, not a field cached at construction time, because
    ``OperatorEngine`` is built before the Fuzzer finishes its own
    ``__init__`` (before ``_rng``/``corpus`` exist yet); a property
    re-derives it from live ``self.f`` state on every access, same
    freshness guarantee direct ``self.f.<attr>`` reads always had. Backed
    by a per-round cache (``self._ctx_cache``, refreshed at the top of
    ``mutate()``) rather than rebuilt on every property access -- rebuilding
    per access measured ~19% of round latency on a no-op target; per-round
    caching brought that back to baseline.

    What made it into ``_op_*`` handlers via ``self.f`` directly: 439
    ``self.f.<attr>`` reads (counting the local ``f = self.f`` alias form)
    across 34 distinct attributes, dominated by ``max_len``/``_rng``
    (69%) and 26 lazily-constructed format-mutator singletons
    (``_png_mutator``, ...). All but two categories now go through
    ``self.ctx`` or operator-owned lazy caches (relocated the same way the
    format-mutator singletons were): ``_length_tracker`` stays on
    ``self.f`` because it's genuine campaign-lifecycle state fed by the
    coverage-recording path elsewhere in fuzzer.py and persisted via the
    state store, not an operator-local read; and ``_op_condstmt_solve``'s
    redqueen-adjacent internals reach ``ctx.cmplog`` (the raw collector)
    rather than a flat field, for the same reason ``markov``/``mc``/
    ``grammar`` are opaque object references on ``ctx`` rather than
    decomposed data.
    """

    def __init__(self, fuzzer):
        self.f = fuzzer
        self.bind_stall_mode(StallMode.RANDOM)  # Fuzzer rebinds from --stall-mode
        # Position plan for the current mutate() round (_pos_plan); None
        # falls back to select_position.
        self._round_pos_plan: tuple | None = None
        # hash64 of the buffer the last op returned, reused as the next op's
        # before-digest (k+1 digests per k-op stack, not 2k). None = rehash.
        self._digest_carry: int | None = None
        # --stage-execs K > 1: round setup shared by a stage (hold_stage).
        self._stage_hold: StageHold | None = None
        # Cache for _op_redqueen_xform: sorted cmplog pairs + version counter.
        # Rebuilt only when the pair list grows or is recreated (collect_tokens),
        # avoiding O(N log N) sort on every invocation (~2,500 sorts saved per run).
        self._redqueen_sorted_pairs: list | None = None
        self._redqueen_pair_lengths: array | None = None
        self._redqueen_sorted_version: int = 0
        # _op_afl_det: parent hash -> next sweep index, LRU order (oldest first).
        self._afl_det_cursor: dict[int, int] = {}
        # Cache for _op_invariant_break: CorpusInvariants plus the corpus
        # size it was measured at, so it is rebuilt on growth and not per
        # mutation (see corpus_invariants()).
        self._invariants = None
        self._invariants_corpus_len: int = -1
        # Cache for _op_elite_fuse: the top-N corpus seeds by coverage_edges,
        # plus the corpus size it was ranked at. Rebuilt on growth only, same
        # rationale as _invariants -- ranking the whole corpus by seed_meta
        # lookup on every mutation would cost more than the operator repays.
        self._elite_pool: list[bytes] | None = None
        self._elite_pool_corpus_len: int = -1
        # Cache for _op_bit_cross: content key -> parent key, rebuilt on corpus growth.
        self._parent_map: dict[str, str | None] | None = None
        self._parent_map_corpus_len: int = -1
        self._parent_map_seeds: list[bytes] = []  # corpus entries already mapped
        self._seed_by_key_map = None
        self._seed_by_key_len: int = -1
        # Cache for region-profile position weighting, keyed by seed content
        # hash. profile_buffer() runs a whole statistical battery per 4 KiB
        # window (~1 ms), so it must be paid once per seed, not once per
        # mutation -- see region_weights().
        self._region_cache: LRUCache = LRUCache(
            _REGION_CACHE_MAX, on_evict=self._drop_region_liveness
        )
        # Per-region liveness estimators, keyed by the same seed content
        # hash as _region_cache, one LiveBitMaskEstimator per region index
        # (parallel array to the bounds/cumulative lists in that cache
        # entry). Lazily populated by record_coverage_diff() as mutation
        # exec results come in -- most seeds never get an entry here if
        # the caller never reports a diff for them. Bounded by
        # _region_cache: its eviction drops the matching entry here, so a
        # stale liveness list never outlives its region layout.
        self._region_liveness: dict[int, list[LiveBitMaskEstimator | None]] = {}
        # Havoc sub-mutation credit. Laplace-smoothed at 1 hit / 2 trials so
        # every branch starts at a 0.5 ratio -- identical weights, so the
        # first table is uniform and the adaptive path only diverges from
        # `r[0] % 11` once there is evidence to diverge on. Plain int lists,
        # not array("d"): 11 elements make the memory argument moot, and the
        # measured per-draw cost is 202ns against 494ns for array("d").
        self._havoc_hits = [1] * _HAVOC_N
        self._havoc_trials = [2] * _HAVOC_N
        self._havoc_table = [0] * _HAVOC_TABLE_SLOTS
        self._havoc_rounds_since_rebuild = 0
        self._rebuild_havoc_table()
        # Deterministic-stage queue, one entry per seed currently mid-stage.
        # A generator rather than a materialized list: bitflip 1/1 alone is
        # 8*len(seed) mutations, and most seeds never reach the gate (see
        # maybe_deterministic_mutation), so building the full schedule
        # upfront for every seed would waste memory that's never read.
        self._det_queues: dict = {}
        # Effector map per in-flight deterministic seed, one byte per input
        # byte, using the tri-state codes in _DET_EFF_*. Filled by
        # note_deterministic_result() as the byteflip 8/8 pass executes and
        # read by the stream when it enters the arithmetic pass. Dropped with
        # the queue when the stage finishes.
        self._det_eff: dict[str, bytearray] = {}
        # (seed_key, byte_idx) of the byteflip mutant most recently handed
        # out, or None. Set on every draw and cleared at the top of
        # maybe_deterministic_mutation, so it always names the mutant the
        # caller is about to execute -- _dedup_mutate may pull several
        # mutants and execute only the last, and the ones it drops must be
        # left unprobed rather than silently recorded as inert.
        self._det_pending: tuple[str, int] | None = None
        # Tokens the auto-dictionary has added this run (bounded by AUTO_DICT_CAP).
        self._auto_tokens = 0
        # LIVE offsets of drained effector maps, kept for the position arena
        # (see effector_live). ~2k offsets per seed at MAX_DET_MUTATIONS.
        self._det_live: LRUCache = LRUCache(MAX_EFF_SEEDS)
        # redqueen_batch color classes per seed match list (see _rq_classes).
        self._rq_batches: LRUCache = LRUCache(_RQ_BATCH_SEEDS)
        # Same seeds, with the per-byte flip magnitudes: (offsets, magnitudes)
        # of the bytes that moved the trace, for the position arena's Finch arm.
        self._det_heat: LRUCache = LRUCache(MAX_EFF_SEEDS)
        # PCA byte groups of the same drained seeds (core/byte_pca.py), for the
        # position arena's pca arm; capture is off until the arm asks for it.
        self._det_groups: LRUCache = LRUCache(MAX_EFF_SEEDS)
        self._pca_capture = False
        # Grouping fit bound once (--pos-pca-rotation), not chosen per drain.
        self._pca_rotation = Rotation.PCA
        self._group_fit = byte_groups
        # Cache backing the `ctx` property below: refreshed once per
        # mutate() round rather than rebuilt on every ctx access. See
        # `ctx`'s docstring for why (measured ~19% round-latency cost from
        # rebuilding per-access).
        self._ctx_cache: MutationContext | None = None
        # _op_condstmt_solve under --wall-order: owns only the (z3-free)
        # comparison-wall search, built on first use.
        self._wall_solver = None

    @property
    def ctx(self) -> MutationContext:
        """Narrow, current view of fuzzer state for ``_op_*`` handlers.

        Backed by a cache refreshed once per ``mutate()`` round rather than
        rebuilt on every access: a single round can read ``ctx.max_len`` or
        ``ctx._rng`` a few dozen times across the deterministic gate,
        ``build_ops()``, and 2-16 havoc sub-mutations, and measured, per-
        access rebuilding cost ~19% of round latency (224us -> 267us/round
        on a no-op target, i.e. before any exec cost dilutes it). Refreshing
        once per round keeps that at noise while preserving the property
        every ``self.f.<attr>`` read had: current as of *this* round, not a
        snapshot from engine construction (``self.f.corpus``/``max_len``
        aren't set yet when ``OperatorEngine.__init__`` runs -- see the
        class docstring).

        Falls back to a fresh build when nothing has primed the cache yet
        (a handler called directly, bypassing ``mutate()`` -- the pattern
        ``test_operator_smoke.py`` uses). Correct there too, just not
        round-cached, since there is no round to cache against.
        """
        if self._ctx_cache is None:
            return MutationContext.from_fuzzer(self.f)
        return self._ctx_cache

    # ── Operator handlers ──────────────────────────────────────────────
    # Each handler: (buf, byte_idx, data) -> None (in-place) or bytes (replace buf)

    def _op_bit_flip(self, buf, byte_idx, _data):
        rng = self.ctx._rng
        if buf:
            buf[byte_idx] ^= 1 << rng.randint(0, 7)

    def _op_bit_offset_flip(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if not buf:
            return
        total_bits = len(buf) * 8
        bit_offset = rng.randint(0, total_bits - 1)
        byte_idx = bit_offset >> 3
        bit_idx = bit_offset & 7
        buf[byte_idx] ^= 1 << bit_idx

    def _op_bit_offset_span(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if not buf:
            return
        total_bits = len(buf) * 8
        span_width = rng.weighted_choice(
            [1, 2, 3, 4, 5, 6, 7, 8], weights=[10, 15, 20, 20, 15, 10, 5, 5]
        )
        start_offset = rng.randint(0, max(0, total_bits - span_width))
        for i in range(span_width):
            bit_offset = start_offset + i
            if bit_offset >= total_bits:
                break
            byte_idx = bit_offset >> 3
            bit_idx = bit_offset & 7
            buf[byte_idx] ^= 1 << bit_idx

    # ── zzuf -r: ratio-driven bit flips, one arm per decade ────────────
    def _op_ratio_flip_e5(self, buf, _byte_idx, _data):
        return self._ratio_flip(buf, "ratio_flip_e5")

    def _op_ratio_flip_e4(self, buf, _byte_idx, _data):
        return self._ratio_flip(buf, "ratio_flip_e4")

    def _op_ratio_flip_e3(self, buf, _byte_idx, _data):
        return self._ratio_flip(buf, "ratio_flip_e3")

    def _op_ratio_flip_e2(self, buf, _byte_idx, _data):
        return self._ratio_flip(buf, "ratio_flip_e2")

    def _ratio_flip(self, buf, bucket):
        """Flip Binomial(8n, r) bits, r log-uniform in *bucket*'s decade."""
        from fuzzer_tool.core.mutations.ratio_flip import RATIO_BUCKETS, ratio_flip

        if not buf:
            return None
        lo, hi = RATIO_BUCKETS[bucket]
        # Length-preserving: no max_len clamp needed.
        return bytearray(ratio_flip(bytes(buf), self.ctx._rng, lo, hi))

    # ── zzuf set / unset: monotone bit edits ───────────────────────────
    def _op_bit_set(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.monotone_bits import bit_set

        out = bit_set(bytes(buf), byte_idx, self.ctx._rng)
        return self._op_declined("bit_set", buf) if out is None else bytearray(out)

    def _op_bit_clear(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.monotone_bits import bit_clear

        out = bit_clear(bytes(buf), byte_idx, self.ctx._rng)
        return self._op_declined("bit_clear", buf) if out is None else bytearray(out)

    def _op_or_mask(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.monotone_bits import or_mask

        out = or_mask(bytes(buf), byte_idx, self.ctx._rng)
        return self._op_declined("or_mask", buf) if out is None else bytearray(out)

    def _op_simd_boundary(self, buf, _byte_idx, _data):
        """Resize buffer to SIMD boundary lengths (AVX2: 32, SSE2: 16)."""
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import SIMD_BOUNDARIES

        if not buf:
            buf.extend(rng.randbytes(rng.choice(SIMD_BOUNDARIES)))
            return
        target_len = rng.choice(SIMD_BOUNDARIES)
        current_len = len(buf)
        if target_len == current_len:
            return
        elif target_len < current_len:
            del buf[target_len:]
        else:
            grow = min(target_len - current_len, self.ctx.max_len - current_len)
            if grow > 0:
                buf.extend(bytearray(grow))  # zero-filled, fast

    def _op_regex_bomb(self, buf, _byte_idx, _data):
        """Replace input with a known regex backtracking bomb pattern.

        Mutates in place and returns None, so it never reaches mutate()'s
        post-operator self.ctx.max_len clamp. The old code extended the buffer to
        the pattern length unconditionally, which meant a max_len below the
        longest bomb (13 bytes) was simply ignored -- and the extension is
        a floor, not a cap, so a run configured for tiny inputs got
        13-byte ones instead.

        Patterns that do not fit are filtered out rather than truncated: a
        truncated backtracking bomb is not a bomb, and silently emitting
        one would make this operator look like it fired when it had not.
        """
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import REGEX_BOMBS

        max_len = self.ctx.max_len
        usable = [p for p in REGEX_BOMBS if not max_len or len(p.encode()) <= max_len]
        if not usable:
            return
        pattern = rng.choice(usable).encode()
        if len(buf) < len(pattern):
            buf.extend(b"\x00" * (len(pattern) - len(buf)))
        # Insert bomb at random position
        pos = rng.randint(0, max(0, len(buf) - len(pattern)))
        buf[pos : pos + len(pattern)] = pattern

    def _op_clone_fixed(self, buf, _byte_idx, _data):
        """Insert a block of repeated constant bytes (AFL++ clone_fixed)."""
        rng = self.ctx._rng
        if not buf or len(buf) >= self.ctx.max_len:
            return
        fill_byte = rng.choice([buf[rng.randint(0, len(buf) - 1)], 0, 0xFF])
        block_size = rng.randint(1, min(32, self.ctx.max_len - len(buf)))
        ins_pos = rng.randint(0, len(buf))
        buf[ins_pos:ins_pos] = bytes([fill_byte] * block_size)

    def _op_overwrite_copy(self, buf, _byte_idx, _data):
        """Overwrite a region with bytes from another position (AFL++ overwrite_copy)."""
        rng = self.ctx._rng
        if len(buf) < 2:
            return
        src_len = rng.randint(1, min(16, len(buf)))
        src_pos = rng.randint(0, len(buf) - src_len)
        dst_pos = rng.randint(0, max(0, len(buf) - src_len))
        if src_pos != dst_pos:
            buf[dst_pos : dst_pos + src_len] = buf[src_pos : src_pos + src_len]

    def _op_overwrite_fixed(self, buf, _byte_idx, _data):
        """Overwrite a region with repeated constant bytes (AFL++ overwrite_fixed)."""
        rng = self.ctx._rng
        if len(buf) < 2:
            return
        fill_byte = rng.choice([buf[rng.randint(0, len(buf) - 1)], 0, 0xFF])
        block_len = rng.randint(1, min(16, len(buf)))
        dst_pos = rng.randint(0, len(buf) - block_len)
        buf[dst_pos : dst_pos + block_len] = bytes([fill_byte] * block_len)

    def _op_redqueen_xform(self, buf, byte_idx, _data):
        """RedQueen transforms: solve comparisons via encoding transforms.

        Uses the encoding engine from ``rq_encodings.py`` (ported from Redqueen
        NDSS 2019) to find and replace comparison operands using a variety of
        encoding strategies: plain substitution, zero/sign extension, ASCII
        number representation, C-string termination, split 64-bit words, etc.

        Falls back to single-byte transforms (XOR, arithmetic, boundary) when
        the encoding engine yields no applicable mutations for the current pair.
        """
        rng = self.ctx._rng
        if not self.ctx.cmplog_pairs:
            return
        if not buf or len(buf) < 2:
            return
        pairs = self._rq_fitting_pairs(len(buf))
        if not pairs:
            return
        _sample_idx = rng.sample(len(pairs), min(3, len(pairs)))
        sample = [pairs[i] for i in _sample_idx]
        if self._rq_apply_encoded(buf, sample):
            return
        # Fallback: single-byte transforms on a random pair
        self._rq_byte_fallback(buf, pairs)

    def _rq_fitting_pairs(self, buf_len: int) -> list:
        """Cmplog pairs with 2 <= len(op_a) <= buf_len, shortest first.

        Shorter pairs are more likely to be found in the buffer. The sorted
        list is cached and resorted only when the pairs change, to avoid an
        O(N log N) sort on every invocation.
        """
        cmplog_pairs = self.ctx.cmplog_pairs
        _version = id(cmplog_pairs) + len(cmplog_pairs)
        if not self._redqueen_sorted_pairs or _version != self._redqueen_sorted_version:
            _temp = [(len(p[0]), p) for p in cmplog_pairs]
            _temp.sort(key=lambda x: x[0])
            self._redqueen_sorted_pairs = [p for n, p in _temp if n >= 2]
            self._redqueen_pair_lengths = array("I", (n for n, _p in _temp if n >= 2))
            self._redqueen_sorted_version = _version
        # Pairs with 2 <= len(op_a) <= len(buf) form a prefix of the
        # length-sorted list — find the cutoff with a bisect instead of
        # rescanning every pair on every invocation.
        cutoff = bisect.bisect_right(self._redqueen_pair_lengths, buf_len)
        return self._redqueen_sorted_pairs[:cutoff]

    def _rq_apply_encoded(self, buf, sample) -> bool:
        """Apply the first pair the encoding engine can solve; True if one was."""
        from fuzzer_tool.core.rq_encodings import generate_mutations  # noqa: PLC0415

        rng = self.ctx._rng
        input_bytes = bytes(buf)
        # Instance-scoped keyed stages (Fuzzer.rq_stages): the module globals
        # are shared across every Fuzzer, so reading them here let a second
        # construction re-arm the first instance's stages.
        stages = getattr(self.f, "rq_stages", None)
        for op_a, op_b in sample:
            cmp_size = 512 if len(op_a) > 8 or len(op_b) > 8 else max(len(op_a), len(op_b)) * 8
            cmp_type = "STR" if len(op_a) > 8 else "CMP"

            mutations = generate_mutations(
                op_a,
                op_b,
                cmp_size,
                cmp_type,
                input_bytes,
                hammer=True,
                is_hash=getattr(self.ctx.cmplog, "is_hash_candidate", None),
                stages=stages,
            )
            if not mutations:
                continue
            offsets, replacements, enc = rng.choice(mutations)
            for i, off in enumerate(offsets):
                if i < len(replacements):
                    chunk = replacements[i]
                    end = off + len(chunk)
                    if end <= len(buf):
                        buf[off:end] = chunk
            return True
        return False

    def _rq_byte_fallback(self, buf, pairs) -> None:
        """Single-byte transform at one of the first 5 hits of a random operand."""
        rng = self.ctx._rng
        op_a, _ = rng.choice(pairs)
        if len(op_a) > len(buf):
            return
        pos = 0
        candidates = []
        buf_bytes = bytes(buf)
        while pos <= len(buf_bytes) - len(op_a):
            idx = buf_bytes.find(op_a, pos)
            if idx == -1:
                break
            candidates.append(idx)
            pos = idx + 1
            if len(candidates) >= 5:
                break
        if not candidates:
            return
        offset = rng.choice(candidates)
        vb = int.from_bytes(op_a, "little") & 0xFF
        transform = rng.choice(["xor", "arithmetic", "boundary", "hex", "toupper", "tolower"])
        _RQ_BYTE_TRANSFORMS[transform](buf, offset, vb, rng)

    # ── Fuse mutations (from Radamsa) ──────────────────────────────

    def _op_fuse_this(self, buf, _byte_idx, _data):
        """Jump between two similar positions within the same input.

        Radamsa sed-fuse-this: picks two positions in the buffer,
        finds a short common prefix at each, and swaps the tails.
        Creates structural hybrids without format awareness.

        Mutates ``buf`` in place and returns None, which means it does
        NOT go through mutate()'s post-operator self.ctx.max_len clamp (that
        clamp only runs in the `result is not None` branch). Each
        application can grow the buffer to nearly 2x its input size
        (len(result) = 2*len(buf) - a_end, and a_end >= 0), so repeated
        selection compounds: a 4KB seed can silently reach multi-MB size
        over successive mutations/generations with no cap. Downstream
        consumers that scale allocations with input length (e.g. QEA's
        amplitude arrays, 8 float64s per byte) turn that into an OOM.
        Clamp explicitly here rather than relying on the caller.
        """
        rng = self.ctx._rng
        max_len = self.ctx.max_len or 65536
        if len(buf) < 4:
            return
        p1 = rng.randint(0, len(buf) - 2)
        p2 = rng.randint(0, len(buf) - 2)
        if p1 == p2:
            p2 = (p2 + 1) % max(1, len(buf) - 1)
        max_pre = min(16, len(buf) - max(p1, p2))
        pre_len = 0
        for pre_len in range(max_pre):
            if buf[p1 + pre_len] != buf[p2 + pre_len]:
                break
        else:
            pre_len = max_pre
        if pre_len < 1:
            tail1 = bytes(buf[p1:])
            tail2 = bytes(buf[p2:])
            combined = bytearray(buf[:p1]) + tail2 + buf[p1:p2] + tail1
            if (
                len(combined) <= 2 * len(buf)
                and len(combined) >= len(buf) // 2
                and len(combined) <= max_len
            ):
                buf[:] = combined
            return
        a_end = p1 + pre_len
        b_end = p2 + pre_len
        tail_a = bytes(buf[a_end:])
        tail_b = bytes(buf[b_end:])
        result = bytearray(buf[:a_end]) + tail_b + buf[a_end:b_end] + tail_a
        if len(result) <= 2 * len(buf) and len(result) <= max_len:
            buf[:] = result

    def _op_fuse_next(self, buf, _byte_idx, data):
        """Fuse current input with another corpus entry.

        Radamsa sed-fuse-next: fuses prefix of the current block
        with suffix of a random corpus entry at a shared position.
        """
        rng = self.ctx._rng
        corpus = self.ctx.corpus
        if not corpus or len(buf) < 3:
            return
        other = bytes(self._donor(data, corpus, rng))
        if other is data or other == buf:
            others = [c for c in corpus if c is not data]
            if not others:
                return
            other = bytes(self._donor(data, others, rng))
        if len(other) < 3:
            return
        split_point = min(len(buf), len(other)) // 2
        split_point = rng.randint(1, max(1, split_point))
        result = bytearray(buf[:split_point]) + other[split_point:]
        if len(result) <= self.ctx.max_len:
            buf[:] = result[: self.ctx.max_len]

    def _op_fuse_old(self, buf, _byte_idx, _data):
        """Fuse current input with a remembered block from earlier fuzz runs.

        Radamsa sed-fuse-old: maintains a ring buffer of previously
        mutated data and fuses fragments from it into the current input.
        """
        rng = self.ctx._rng
        if len(buf) < 3:
            return
        if not hasattr(self, "_fuse_memory"):
            self._fuse_memory = []
            self._fuse_mem_max = 32
        mem = self._fuse_memory
        mem.append(bytes(buf))
        if len(mem) > self._fuse_mem_max:
            mem.pop(0)
        if len(mem) < 2:
            return
        old = rng.choice(mem[:-1])
        if len(old) < 3:
            return
        p_cur = rng.randint(1, len(buf) - 1)
        p_old = rng.randint(1, len(old) - 1)
        tail_old = bytes(old[p_old:])
        result = bytearray(buf[:p_cur]) + tail_old
        if len(result) <= (self.ctx.max_len or 65536):
            buf[:] = result

    def _op_tree_mutate(self, buf, _byte_idx, _data):
        """Lightweight delimiter-based tree mutation.

        Uses heuristic delimiter parsing (``tree_mutator.py``, ported from
        Radamsa ``sed-tree-*``) to parse the input into a tree using
        ``() {} [] \"\" ''``, then applies one of: delete, duplicate,
        swap, or stutter a subtree node.  Flattens back to bytes.

        No grammar file is needed — structure is detected from delimiters.
        """
        from fuzzer_tool.core.tree_mutator import lightweight_tree_mutate  # noqa: PLC0415

        result = lightweight_tree_mutate(bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng)
        if result != bytes(buf):
            buf[:] = result[: len(buf)]

    def _op_tree_generate(self, buf, _byte_idx, _data):
        """Splice in a freshly synthesized balanced-delimiter fragment.

        Unlike ``_op_tree_mutate``, this does not touch the existing tree —
        it draws a new one from scratch via ``cycle_lemma_dyck_bytes``
        (uniform sampling over Catalan-many bracket shapes, see that
        function's docstring) and inserts it at a random position. Gated on
        the seed already containing a bracket delimiter
        (``has_bracket_delimiter``), so this never fires on a seed with
        nothing to blend the synthesized fragment into.

        P2-2 of docs/handover/handover_generators_2026-09-20.md: this
        generator shipped with tests but no caller; this is the wiring.
        """
        from fuzzer_tool.core.tree_mutator import cycle_lemma_dyck_bytes  # noqa: PLC0415

        rng = self.ctx._rng
        max_len = self.ctx.max_len or 65536
        if not buf or len(buf) >= max_len:
            return self._op_declined("tree_generate", buf)

        n_pairs = rng.randint(1, 8)
        fragment = cycle_lemma_dyck_bytes(n_pairs, rng=rng)
        if not fragment:
            return self._op_declined("tree_generate", buf)

        room = max_len - len(buf)
        if len(fragment) > room:
            # A truncated fragment is no longer balanced; declining instead
            # of splicing a broken tail keeps this operator's output
            # meaningful to a decoder that tracks nesting.
            if room < 2:
                return self._op_declined("tree_generate", buf)
            n_pairs = max(1, room // 2)
            fragment = cycle_lemma_dyck_bytes(n_pairs, rng=rng)
            if not fragment or len(fragment) > room:
                return self._op_declined("tree_generate", buf)

        pos = rng.randint(0, len(buf))
        buf[pos:pos] = fragment

    # ── UTF-8 confusion mutations (from Radamsa) ────────────────────

    def _op_utf8_widen(self, buf, _byte_idx, _data):
        """Widen 7-bit ASCII bytes into overlong UTF-8 sequences.

        Radamsa ``sed-utf8-widen``: replaces a random ASCII byte with an
        overlong UTF-8 encoding (2-byte sequence).  Exercises UTF-8
        length-checking bugs in parsers.

        Grows the buffer by exactly one byte, in place, returning None --
        so like ``_op_fuse_this`` it never reaches mutate()'s post-operator
        self.ctx.max_len clamp, which only runs in the ``result is not None``
        branch. One byte per application looks harmless and is not: the
        operator can be selected repeatedly across generations, and there
        is no other cap on this path. The guard below follows the
        convention ``_op_clone_fixed`` already uses -- decline rather than
        truncate, since truncating would corrupt the two-byte sequence
        this operator exists to produce.
        """
        rng = self.ctx._rng
        if not buf:
            return
        max_len = self.ctx.max_len
        if max_len and len(buf) + 1 > max_len:
            return
        # Find a 7-bit ASCII byte (0x00-0x7F)
        candidates = _ascii_positions(buf)
        if not len(candidates):
            return
        idx = int(rng.choice(candidates))
        b = buf[idx]
        # Overlong 2-byte encoding: 110xxxxx 10xxxxxx
        buf[idx : idx + 1] = bytes([0xC0 | (b >> 6), 0x80 | (b & 0x3F)])

    def _op_utf8_insert(self, buf, _byte_idx, _data):
        """Insert problematic Unicode byte sequences.

        Radamsa ``sed-utf8-insert``: inserts curated byte sequences that
        have caused security issues: BOMs, right-to-left override,
        zero-width joiners, illegal surrogates, NFKC expansion bombs, etc.
        """
        rng = self.ctx._rng
        if not buf or len(buf) >= (self.ctx.max_len or 65536):
            return
        from fuzzer_tool.core.mutations import _FUNNY_UNICODE  # noqa: PLC0415

        seq = rng.choice(_FUNNY_UNICODE)
        pos = rng.randint(0, len(buf))
        buf[pos:pos] = seq

    def _op_utf8_seq_mutate(self, buf, byte_idx, _data):
        """Break a well-formed UTF-8 sequence already present in the buffer.

        The sibling operators above only add bytes; neither decodes, so the
        sequences already in the input are never the subject of a mutation.
        This one picks the sequence covering -- or nearest after --
        ``byte_idx`` and puts back a form a decoder must reject for a named
        reason (see ``core/mutations/utf8``). ``byte_idx`` is used rather
        than a fresh draw so the offset the mutation loop published stays
        true and the region liveness estimator is not fed a fiction.
        """
        from fuzzer_tool.core.mutations.utf8 import seq_mutate  # noqa: PLC0415

        result = seq_mutate(bytes(buf), byte_idx, rng=self.ctx._rng, max_len=self.ctx.max_len)
        if result is None:
            return self._op_declined("utf8_seq_mutate", buf)

        return bytearray(result)

    # ── Line-level mutations (from Radamsa) ─────────────────────────

    def _op_line_mutate(self, buf, _byte_idx, _data):
        """Line-level mutation: split on newlines, mutate the line list, rejoin.

        Radamsa ``sed-line-*`` operators: one of:
        - Delete a random line
        - Duplicate a random line
        - Swap two adjacent lines
        - Permute lines
        - Repeat a line
        - Insert a line from elsewhere in the buffer
        """
        rng = self.ctx._rng
        if not buf or len(buf) < 4:
            return
        # Split on newline
        parts = buf.split(b"\n")
        if len(parts) < 2:
            return
        mutate = rng.choice(["del", "dup", "swap", "perm", "repeat", "clone"])
        _LINE_MUTATORS[mutate](parts, rng)
        result = b"\n".join(parts)
        if len(result) <= (self.ctx.max_len or 65536) and result != bytes(buf):
            buf[:] = result

    def _op_colorization(self, buf, _byte_idx, _data):
        """Taint-aware byte randomization preserving character classes.

        AFL++ colorization: replace each byte with a random value from
        the same character class. Identifies comparison-relevant bytes.

        When cmplog data is available, uses the ``CmplogColorizer`` to
        prefer mutating bytes that appear in comparison operands, which
        increases the chance of cracking comparisons.
        """
        rng = self.ctx._rng
        if not buf:
            return
        tbl = _COLORIZE_TBL
        # Try to use cmplog-derived colorization mask for targeted selection
        cmplog_pairs = self.ctx.cmplog_pairs
        if cmplog_pairs:
            from fuzzer_tool.core.colorizer import CmplogColorizer  # noqa: PLC0415

            # Cache the colour mask per input hash, scoped to the pairs list
            # it was derived from.
            #
            # Identity, not id(): CPython reuses an address after the object
            # at it is freed, so a rebuilt pairs list can land on the address
            # of the one the cache was built from.  Mixing len() into the id
            # only narrows that -- a rebuild of the same length still
            # collides, and two live objects whose ids differ by exactly
            # their length difference alias in the other direction.  Holding
            # a reference to the owning list makes the check exact: the
            # object cannot be freed (so its address cannot be reused) while
            # the entries derived from it are still live.
            buf_bytes = bytes(buf)
            buf_hash = hash(buf_bytes)
            cache = getattr(self, "_colorize_cache", None)
            if cache is None or getattr(self, "_colorize_cache_owner", None) is not cmplog_pairs:
                cache = {}
                self._colorize_cache = cache
                self._colorize_cache_owner = cmplog_pairs
            cached = cache.get(buf_hash)
            if cached is None:
                colorizer = CmplogColorizer()
                mask = colorizer.colorize_from_cmplog(buf_bytes, cmplog_pairs)
                colorable = [i for i, m in enumerate(mask[: len(buf)]) if m == 0xFF]
                cached = colorable
                # Bounded cache: evict when > 256 entries
                if len(cache) > 256:
                    cache.clear()
                cache[buf_hash] = cached
            colorable = cached
            if colorable:
                n_mutate = max(1, min(len(colorable), len(buf) // rng.randint(2, 10)))
                indices = rng.choice_list(colorable, n_mutate)
                for idx in indices:
                    buf[idx] = tbl[buf[idx]]
                return
        # Fallback: random selection from entire buffer
        n_mutate = max(1, len(buf) // rng.randint(2, 10))
        indices = rng.randint_list(0, len(buf) - 1, n_mutate)
        for idx in indices:
            buf[idx] = tbl[buf[idx]]

    def _op_skipdet_probe(self, buf, _byte_idx, _data):
        """Block-flip probe to identify inert byte regions.

        AFL++ SkipDet: flip a block of bytes and check if the path changes.
        If not, those bytes are inert. This operator flips a random block
        to help discover which regions affect execution paths.
        """
        rng = self.ctx._rng
        if len(buf) < 8:
            return
        # Pick a random block (10-25% of buffer) and flip all bytes
        block_size = rng.randint(len(buf) // 10, len(buf) // 4)
        block_size = max(2, min(block_size, len(buf)))
        start = rng.randint(0, len(buf) - block_size)
        # Bulk XOR 0xFF as a C-level translate, not a per-byte loop.
        end = start + block_size
        buf[start:end] = buf[start:end].translate(_INVERT_TABLE)

    def _op_afl_det(self, buf, _byte_idx, data):
        """Next step of AFL's deterministic sweep over the parent (T1-1).

        One cursor per parent (content hash), advanced past no-op variants,
        so repeated picks walk bitflip -> arith -> interest across the seed;
        the bandit decides how often. Applied to *buf*, so stacked ops before
        it still count. Declines once the parent's sweep is done.
        """
        key = hash64_len(data)
        cursors = self._afl_det_cursor
        k = cursors.pop(key, 0)
        base = bytes(buf)

        # Bounded skip: a run of no-ops (e.g. interest values already present)
        variant = None
        for _ in range(_AFL_DET_MAX_SKIP):
            variant = det_variant(base, k)
            k += 1
            if variant is None or variant != base:
                break

        cursors[key] = k
        while len(cursors) > _AFL_DET_CURSOR_CAP:
            del cursors[next(iter(cursors))]

        if variant is None or variant == base:
            return self._op_declined("afl_det", buf)
        return bytearray(variant)

    def _op_auto_extras(self, buf, _byte_idx, _data):
        """Collect and inject sequences of "interesting" bytes.

        AFL++ auto-extras: during deterministic stages, consecutive bytes
        that affect the execution path are collected as magic values.
        This operator injects previously collected extras or generates
        new sequences of consecutive interesting bytes.
        """
        rng = self.ctx._rng
        if not buf:
            return
        f = self.f
        # Use dictionary tokens as "auto-extras" if available
        if self.ctx.dictionary:
            tid = (
                f._dict_scratch[f._dict_scratch_idx]
                if f._dict_scratch_idx < len(f._dict_scratch)
                else 0
            )
            f._dict_scratch_idx += 1
            token = self.ctx.dictionary[tid]
            if isinstance(token, str):
                token = token.encode()
            if len(token) <= len(buf):
                pos = rng.randint(0, len(buf) - len(token))
                buf[pos : pos + len(token)] = token
            return
        # Generate a short sequence of consecutive interesting bytes
        seq_len = rng.randint(2, 8)
        seq = bytes(
            rng.choice([0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xFF])
            for _ in range(seq_len)
        )
        if len(buf) >= seq_len:
            pos = rng.randint(0, len(buf) - seq_len)
            buf[pos : pos + seq_len] = seq

    def _op_byte_flip(self, buf, byte_idx, _data):
        if buf:
            buf[byte_idx] ^= 0xFF

    def _op_interesting_8(self, buf, byte_idx, _data):
        rng = self.ctx._rng
        if buf:
            if self.ctx.crash_mi and self.ctx.crash_mi.total_execs >= 50 and rng.randint(0, 9) < 3:
                crash_vals = self.ctx.crash_mi.top_values(byte_idx, k=5)
                if crash_vals:
                    buf[byte_idx] = rng.choice(crash_vals) & 0xFF
                    return
            vals = INTERESTING_UNSIGNED_8 if rng.randint(0, 1) == 0 else INTERESTING_8
            buf[byte_idx] = rng.choice(vals) & 0xFF

    def _op_interesting_16(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) >= 2:
            idx = rng.randint(0, len(buf) - 2)
            if self.ctx.crash_mi and self.ctx.crash_mi.total_execs >= 50 and rng.randint(0, 9) < 3:
                crash_vals = self.ctx.crash_mi.top_values(idx, k=5)
                if crash_vals:
                    v = rng.choice(crash_vals)
                    fmt = "<H" if v > 32767 or v < -32768 else "<h"
                    struct.pack_into(fmt, buf, idx, v)
                    return
            use_unsigned = rng.randint(0, 1) == 0
            vals = INTERESTING_UNSIGNED_16 if use_unsigned else INTERESTING_16
            v = rng.choice(vals)
            fmt = "<H" if v > 32767 or v < -32768 else "<h"
            struct.pack_into(fmt, buf, idx, v)

    def _op_interesting_32(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) >= 4:
            idx = rng.randint(0, len(buf) - 4)
            if self.ctx.crash_mi and self.ctx.crash_mi.total_execs >= 50 and rng.randint(0, 9) < 3:
                crash_vals = self.ctx.crash_mi.top_values(idx, k=5)
                if crash_vals:
                    v = rng.choice(crash_vals)
                    fmt = "<I" if v > 2147483647 or v < -2147483648 else "<i"
                    struct.pack_into(fmt, buf, idx, v)
                    return
            use_unsigned = rng.randint(0, 1) == 0
            vals = INTERESTING_UNSIGNED_32 if use_unsigned else INTERESTING_32
            v = rng.choice(vals)
            fmt = "<I" if v > 2147483647 or v < -2147483648 else "<i"
            struct.pack_into(fmt, buf, idx, v)

    def _op_arithmetic(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import ARITHMETIC_DELTAS

        width = rng.choice([1, 2, 4, 8])
        if len(buf) >= width:
            max_start = len(buf) - width
            idx = (rng.randint(0, max_start) // width) * width
            delta = rng.choice(ARITHMETIC_DELTAS)
            if rng.randint(0, 1) == 0:
                delta = -delta
            if width == 1:
                buf[idx] = (buf[idx] + delta) & 0xFF
            elif width == 2:
                le = rng.randint(0, 1) == 0
                if le:
                    val = (struct.unpack_from("<H", buf, idx)[0] + delta) & 0xFFFF
                    struct.pack_into("<H", buf, idx, val)
                else:
                    val = (struct.unpack_from(">H", buf, idx)[0] + delta) & 0xFFFF
                    struct.pack_into(">H", buf, idx, val)
            elif width == 4:
                le = rng.randint(0, 1) == 0
                if le:
                    val = (struct.unpack_from("<I", buf, idx)[0] + delta) & 0xFFFFFFFF
                    struct.pack_into("<I", buf, idx, val)
                else:
                    val = (struct.unpack_from(">I", buf, idx)[0] + delta) & 0xFFFFFFFF
                    struct.pack_into(">I", buf, idx, val)
            elif width == 8:
                le = rng.randint(0, 1) == 0
                if le:
                    val = (struct.unpack_from("<Q", buf, idx)[0] + delta) & 0xFFFFFFFFFFFFFFFF
                    struct.pack_into("<Q", buf, idx, val)
                else:
                    val = (struct.unpack_from(">Q", buf, idx)[0] + delta) & 0xFFFFFFFFFFFFFFFF
                    struct.pack_into(">Q", buf, idx, val)

    def _op_random_bytes(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if buf:
            buf[rng.randint(0, len(buf) - 1)] = rng.randint(0, 255)

    def _op_varsize(self, buf, _byte_idx, _data):
        """Variable-size mutation: insert or delete random bytes (AFL++ varsize).

        Randomly chooses to insert or delete bytes, respecting max_len bounds.
        Similar to AFL++'s Mutate_InsertByte/Mutate_EraseBytes.
        """
        rng = self.ctx._rng
        if not buf:
            return

        # Randomly choose insert (True) or delete (False)
        if rng.randint(0, 1) == 0:
            # Insert mode
            if len(buf) >= self.ctx.max_len:
                return
            # Insert 1-8 bytes
            max_insert = min(8, self.ctx.max_len - len(buf))
            if max_insert < 1:
                return
            insert_size = rng.randint(1, max_insert)
            insert_pos = rng.randint(0, len(buf))
            buf[insert_pos:insert_pos] = rng.randbytes(insert_size)
        else:
            # Delete mode
            if len(buf) <= 1:
                return
            # Delete 1-8 bytes
            max_delete = min(8, len(buf) - 1)  # Keep at least 1 byte
            if max_delete < 1:
                return
            delete_size = rng.randint(1, max_delete)
            delete_pos = rng.randint(0, len(buf) - delete_size)
            del buf[delete_pos : delete_pos + delete_size]

    def _op_value(self, buf, _byte_idx, _data):
        """Value-level mutation: change random byte value (AFL++ value).

        Replace a random byte with a random value (0-255).
        Similar to AFL++'s Mutate_ChangeByte.
        """
        rng = self.ctx._rng
        if not buf:
            return
        pos = rng.randint(0, len(buf) - 1)
        buf[pos] = rng.randint(0, 255)

    def _op_block_insert(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) < self.ctx.max_len:
            idx = rng.randint(0, len(buf))
            max_size = min(64, self.ctx.max_len - len(buf))
            if max_size >= 1:
                size = choose_len(max_size, rng=rng)
                buf[idx:idx] = rng.randbytes(size)

    def _op_block_delete(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) > 1:
            idx = rng.randint(0, len(buf) - 1)
            max_size = min(64, len(buf) - idx, len(buf) - 1)
            if max_size >= 1:
                size = choose_len(max_size, rng=rng)
                del buf[idx : idx + size]

    def _op_block_duplicate(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) < 2 or len(buf) >= self.ctx.max_len:
            return
        idx = rng.randint(0, len(buf) - 1)
        max_size = min(64, len(buf) - idx)
        if max_size >= 1:
            size = choose_len(max_size, rng=rng)
            block = buf[idx : idx + size]
            ins = rng.randint(0, len(buf))
            buf[ins:ins] = block

    def _op_dict_insert(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        f = self.f
        if self.ctx.dictionary and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            if len(buf) + len(token) <= self.ctx.max_len:
                buf[rng.randint(0, len(buf)) : 0] = token

    def _op_dict_replace(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        f = self.f
        if self.ctx.dictionary and buf and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            idx = rng.randint(0, len(buf) - 1)
            end = min(idx + len(token), len(buf))
            buf[idx:end] = token[: end - idx]

    def _op_dict_overwrite(self, buf, _byte_idx, _data):
        f = self.f
        if self.ctx.dictionary and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            return bytearray(token[: self.ctx.max_len])

    def _op_dict_prepend(self, buf, _byte_idx, _data):
        f = self.f
        if self.ctx.dictionary and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            if len(buf) + len(token) <= self.ctx.max_len:
                return bytearray(token) + buf

    def _op_dict_append(self, buf, _byte_idx, _data):
        f = self.f
        if self.ctx.dictionary and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            if len(buf) + len(token) <= self.ctx.max_len:
                buf.extend(token)

    def _op_corpus_literal_insert(self, buf, _byte_idx, _data):
        """Insert or overwrite with a literal learned from the corpus.

        Ported from go-fuzz cases 18/19: extracts integer and string
        literals from prior corpus inputs, then either inserts one at a
        random position or overwrites a random range with one.
        """
        if not buf:
            return None
        # Fold in only the seeds not yet scanned. This used to rebuild the
        # whole literal set from the whole corpus every time the corpus
        # length changed, which made the cost quadratic in corpus size over
        # a campaign: 47 ms per call, 30 calls and 1.4 s of a 4000-exec run
        # on a 65-seed corpus.
        acc = getattr(self, "_corpus_literal_acc", None)
        if acc is None:
            from fuzzer_tool.core.mutations.generic import LiteralAccumulator

            acc = LiteralAccumulator()
            self._corpus_literal_acc = acc
        # Scans only seeds not seen yet, also across prunes (see sync).
        acc.sync(self.ctx.corpus)
        int_lits, str_lits = acc.result()
        if not int_lits and not str_lits:
            return None
        rng = self.ctx._rng
        if rng.randint(0, 1) == 0 and int_lits:
            lit = rng.choice(int_lits)
        elif str_lits:
            lit = rng.choice(str_lits)
        else:
            lit = rng.choice(int_lits)
        if len(lit) >= len(buf):
            return None
        if rng.randint(0, 1) == 0:
            pos = rng.randint(0, len(buf) - len(lit))
            buf[pos : pos + len(lit)] = lit
        else:
            pos = rng.randint(0, len(buf))
            buf[pos:pos] = lit
            if len(buf) > self.ctx.max_len:
                del buf[self.ctx.max_len :]

    def _op_checksum_repair(self, buf, _byte_idx, _data):
        rng = self.ctx._rng

        if buf and len(buf) >= 4:
            pos = rng.randint(0, max(0, len(buf) - 4))
            buf[pos : pos + 4] = crc32(bytes(buf[:pos])).to_bytes(4, "big")

    def _op_crc_learn(self, buf, _byte_idx, _data):
        """Patch checksum fields using a recovered checksum model.

        The format-aware patchers stay on the GF(2) polynomial: PNG chunk
        CRCs and ZIP CRCs are CRC-32 *by specification*, so a recovered
        integer model (typically the Adler-32 living one layer below, inside
        the IDAT zlib stream) must never be written into those fields. The
        Adler-32 model instead repairs the zlib/IDAT trailer itself
        (``recompress.patch_adler``); any other integer model drives only the
        generic trailing-field patch, and an XOR-bitmask model likewise -- the three families are disjoint and
        substituting one for another silently corrupts the field.

        All three must be handled here, because availability gates on
        ``ChecksumLearner.ensure_model()``, which is true when *any* of the
        three has a verified model. A family with no branch below is not
        merely unsupported: the operator is then offered on every selection,
        returns the buffer untouched, and is still selected, timed and
        credited by the schedulers -- a pure no-op of exactly the kind
        ``tests/test_regression_no_op_mutations.py`` exists to catch, and one
        that guard cannot see because it never builds a learner.
        """
        if not buf or len(buf) < 4:
            return
        learner = self.ctx.checksum_learner
        if not learner:
            return
        rng = self.ctx._rng

        if learner.ensure_poly() is not None:
            # Try format-aware patching first
            patched = self._try_format_crc_patch(buf, learner, rng)
            if patched:
                buf[:] = patched
                return

            # Fallback: patch the last 4 bytes (common checksum placement)
            checksum = learner.compute_checksum(bytes(buf[:-4]))
            buf[-4:] = checksum.to_bytes(4, "big")
            return

        model = learner.ensure_int_model()
        if model is not None:
            patched = self._try_format_int_patch(buf, model)
            if patched is not None:
                buf[:] = patched
                return

            # Width comes from the model: a Fletcher-16 field is 2 bytes, and
            # zero-padding it into 4 would clobber two bytes of real data.
            nbytes = model.nbytes
            if len(buf) <= nbytes:
                return
            checksum = learner.compute_int_checksum(bytes(buf[:-nbytes]))
            if checksum is None:
                return
            buf[-nbytes:] = checksum.to_bytes(nbytes, "big")
            return

        # XOR-bitmask family (XOR-of-selected-input-bits). Recovered last, and
        # only once both GF(2) and integer recovery have failed to verify, so
        # reaching here means it is the only model there is.
        xmodel = learner.ensure_xor_model()
        if xmodel is None:
            return
        nbytes = xmodel.nbytes
        if nbytes <= 0 or len(buf) <= nbytes:
            return
        checksum = learner.compute_xor_checksum(bytes(buf[:-nbytes]))
        if checksum is None:
            return
        buf[-nbytes:] = checksum.to_bytes(nbytes, "big")

    def _op_prng_predict(self, buf, _byte_idx, _data):
        """Overwrite one token field with the learner's predicted next draw.

        Gated on ``PRNGStateLearner.has_state()`` (see
        ``core/operator_registry.py``'s ``_AVAILABLE["prng_predict"]``): by
        the time this runs, enough consecutive draws from a GF(2)-linear
        generator have been observed via cmplog and verified (see
        ``core/prng_state_learner.py``), so every future draw is known.

        The field is as wide as the prediction, not a fixed 4 bytes: the
        learner reports the recovered family's own word width, so a 64-bit
        generator (xorshift64, lfsr258) gets its 8-byte token written whole.
        Writing half of one would leave the comparison unsolved as surely as
        writing the right value at the wrong offset.

        Placement: a checksum's position is implied by the container format,
        and a predicted nonce's is not, but it is not unknown either. The
        field the target checks the token against is one it read from the
        input and compared, so it appears in ``cmplog_pairs`` as an operand
        of the same width that occurs verbatim in the buffer -- those
        offsets are tried first, and a random position (the
        ``_op_checksum_repair`` heuristic) is the fallback when none is on
        record. When the offsets are known, spending selections on the rest
        of the buffer is waste.
        """
        learner = self.ctx.prng_state_learner
        if not buf or not learner:
            return
        predicted = learner.next_value_bytes()
        if predicted is None:
            return
        width = len(predicted)
        if len(buf) < width:
            return

        rng = self.ctx._rng
        offsets = _prng_offsets(bytes(buf), self.ctx.cmplog_pairs, width)
        if offsets:
            pos = offsets[0] if len(offsets) == 1 else rng.choice(offsets)
        else:
            pos = rng.randint(0, len(buf) - width)
        buf[pos : pos + width] = predicted

    def _op_crc_advanced(self, buf, _byte_idx, _data):
        """Overwrite a region with configurable CRC-32 output (FFmpeg av_crc family).

        Uses polynomials from FFmpeg's libavutil/crc.c: CRC-8, CRC-16-CCITT,
        CRC-32, CRC-32C (Castagnoli), CRC-32K (Koopman), CRC-32Q, CRC-64 variants.
        Exercises checksum validation paths that assume CRC-32 specifically.
        """
        if not buf or len(buf) < 4:
            return
        rng = self.ctx._rng

        # FFmpeg's predefined polynomials (non-reflected, GCD domain)
        polynomials = [
            0x07,  # CRC-8
            0x1021,  # CRC-16-CCITT
            0x8005,  # CRC-16 (ARC)
            0x04C11DB7,  # CRC-32 (standard, non-reflected)
            0x1EDC6F41,  # CRC-32C (Castagnoli)
            0x741B8CD7,  # CRC-32K (Koopman)
            0x814141AB,  # CRC-32Q
            0x104C11DB7,  # CRC-64-ECMA
            0x42F0E1EBA9EA3693,  # CRC-64-GO-ISO
        ]

        poly = rng.choice(polynomials)
        width = (
            8 if poly < 0x100 else (16 if poly < 0x10000 else (32 if poly < 0x100000000 else 64))
        )
        nbytes = width // 8
        mask = (1 << width) - 1

        offset, length = _region(len(buf), rng, min_len=nbytes, align=nbytes)
        if length < nbytes:
            return buf

        region_data = bytes(buf[:offset])
        crc_val = crc32(region_data, poly=poly) & mask
        crc_bytes = crc_val.to_bytes(nbytes, "big")

        out = bytearray(buf)
        for i in range(length):
            out[offset + i] = crc_bytes[i % len(crc_bytes)]
        buf[:] = out[: self.ctx.max_len]
        return buf

    def _op_murmurhash3(self, buf, _byte_idx, _data):
        """Overwrite a region with MurmurHash3 avalanche output (FFmpeg av_murmur3).

        Produces bytes with strong avalanche property — exercises parsers that
        reject inputs based on entropy/uniformity assumptions.
        """
        if not buf or len(buf) < 4:
            return
        rng = self.ctx._rng

        offset, length = _region(len(buf), rng, min_len=4, align=4)
        if length < 4:
            return buf

        seed = rng.randint(0, 0xFFFFFFFF)

        out = bytearray(buf)
        hash_input = bytes(buf[:offset]) if offset > 0 else b"\x00"
        out[offset : offset + length] = murmur3_chain(hash_input, length, seed)
        buf[:] = out[: self.ctx.max_len]
        return buf

    # --- helpers for _op_crc_learn ---------------------------------------

    def _try_format_crc_patch(self, buf, learner, rng):
        """Attempt format-aware CRC patching; return patched bytes or None."""
        data = bytes(buf)
        # PNG
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return self._patch_png_crc(data, learner)
        # ZIP
        if len(data) >= 30 and data[:4] == b"PK\x03\x04":
            return self._patch_zip_crc(data, learner, rng)
        return None

    def _try_format_int_patch(self, buf, model):
        """Format-aware integer patch (zlib/IDAT Adler-32); bytes or None."""
        from fuzzer_tool.core.mutations.recompress import patch_adler  # noqa: PLC0415

        return patch_adler(bytes(buf), model)

    def _patch_png_crc(self, data, learner):
        """Recompute all PNG chunk CRCs using the recovered polynomial."""
        if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        out = bytearray(data[:8])
        pos = 8
        while pos + 12 <= len(data):
            length = struct.unpack_from(">I", data, pos)[0]
            chunk_type = data[pos + 4 : pos + 8]
            chunk_data = data[pos + 8 : pos + 8 + length]
            crc = learner.compute_checksum(chunk_type + chunk_data)
            out += struct.pack(">I", length)
            out += chunk_type
            out += chunk_data
            out += struct.pack(">I", crc)
            pos += 12 + length
            if chunk_type == b"IEND":
                break
        # Append any trailing data
        if pos < len(data):
            out += data[pos:]
        return bytes(out)

    def _patch_zip_crc(self, data, learner, rng):
        """Recompute CRCs in ZIP local file headers using the recovered polynomial."""
        out = bytearray()
        pos = 0
        while pos + 30 <= len(data):
            sig = struct.unpack_from("<I", data, pos)[0]
            if sig != 0x04034B50:
                out += data[pos:]
                break
            fname_len = struct.unpack_from("<H", data, pos + 26)[0]
            extra_len = struct.unpack_from("<H", data, pos + 28)[0]
            comp_size = struct.unpack_from("<I", data, pos + 18)[0]
            # Recompute CRC from filename (heuristic: filename is the data)
            fname = data[pos + 30 : pos + 30 + fname_len]
            crc = learner.compute_checksum(fname)
            header = bytearray(data[pos : pos + 30])
            struct.pack_into("<I", header, 14, crc & 0xFFFFFFFF)
            out += header
            out += data[pos + 30 : pos + 30 + fname_len + extra_len + comp_size]
            pos += 30 + fname_len + extra_len + comp_size
        return bytes(out)

    def _op_token_dup(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        f = self.f
        if self.ctx.dictionary and buf and f._dict_scratch_idx < len(f._dict_scratch):
            token = self.ctx.dictionary[f._dict_scratch[f._dict_scratch_idx]]
            f._dict_scratch_idx += 1
            if len(buf) + len(token) <= self.ctx.max_len:
                buf[rng.randint(0, len(buf)) : 0] = token

    def _op_markov_bytes(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if buf:
            idx = rng.randint(0, len(buf) - 1)
            ctx = (
                bytes(buf[max(0, idx - self.ctx.markov.order) : idx])
                if self.ctx.markov.order
                else b""
            )
            buf[idx] = self.ctx.markov.sample_byte(ctx)

    def _op_cem_bytes(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if self.ctx.mc and self.ctx.mc.cem_fitted:
            if buf:
                buf[rng.randint(0, len(buf) - 1)] = self.ctx.mc.cem_byte(
                    rng.randint(0, len(buf) - 1)
                )
            else:
                return bytearray(self.ctx.mc.cem_sample(rng.randint(1, min(32, self.ctx.max_len))))

    def _donor(self, base: bytes, pool, rng) -> bytes:
        """Splice partner for ``base``: uniform, or gravity-weighted (--splice-donor)."""
        gravity = getattr(self.f, "_gravity", None)
        if gravity is None:
            return rng.choice(pool)
        return self._gravity_donor(gravity, base, pool, rng)

    def _gravity_donor(self, gravity, base: bytes, pool, rng) -> bytes:
        """Gravity-weighted pick among k sampled candidates; staged for the PPML fit.

        Falls back to a uniform pick among the candidates when none carries
        mass (all clones of ``base``, or coverage unknown).
        """
        n = len(pool)
        if n <= DONOR_CANDIDATES:
            cands = list(pool)
        else:
            cands = [pool[rng.randint(0, n - 1)] for _ in range(DONOR_CANDIDATES)]

        # Masses and distance from MinHash: O(k · num_perm), no set scans.
        key = self.f._seed_key
        overlaps = self.f._edge_tracker.seed_overlaps(key(base), [key(c) for c in cands])
        terms = [pair_terms(*o) if o is not None else _INERT_PAIR for o in overlaps]

        idx = pick_index([gravity.weight(*t) for t in terms], rng)
        if idx < 0:
            return rng.choice(cands)

        gravity.stage(*terms[idx])
        return cands[idx]

    def _op_splice(self, buf, _byte_idx, data):
        rng = self.ctx._rng
        if len(self.ctx.corpus) >= 2:
            a = rng.choice(self.ctx.corpus)
            b = self._donor(a, self.ctx.corpus, rng)
            if a is not data and b is not data:
                return bytearray(splice(a, b, rng)[: self.ctx.max_len])
            others = [c for c in self.ctx.corpus if c is not data]
            if others:
                return bytearray(
                    splice(bytes(buf), self._donor(data, others, rng), rng)[: self.ctx.max_len]
                )

    def _op_splice_diff_located(self, buf, _byte_idx, data):
        rng = self.ctx._rng
        if len(self.ctx.corpus) >= 2:
            a = rng.choice(self.ctx.corpus)
            b = self._donor(a, self.ctx.corpus, rng)
            if a is not data and b is not data:
                return bytearray(splice_diff_located(a, b, rng=rng)[: self.ctx.max_len])
            others = [c for c in self.ctx.corpus if c is not data]
            if others:
                return bytearray(
                    splice_diff_located(bytes(buf), self._donor(data, others, rng), rng=rng)[
                        : self.ctx.max_len
                    ]
                )

    def _op_splice_common_prefix(self, buf, _byte_idx, data):
        """Splice donor into base, aligned by common prefix/suffix.

        Ported from go-fuzz case 16.  Finds common prefix/suffix between
        two inputs and only splices the differing middle, skipping when
        the differing region is < 4 bytes.
        """
        rng = self.ctx._rng
        if len(self.ctx.corpus) < 2:
            return None
        base = bytes(buf) if buf else b""
        others = [c for c in self.ctx.corpus if c is not data]
        if not others:
            return None
        donor = self._donor(data, others, rng)
        result = splice_common_prefix(base, donor, rng=rng)
        return bytearray(result[: self.ctx.max_len])

    def _op_insert_range_from_other(self, buf, _byte_idx, data):
        """Insert a sub-range from another corpus entry into the current buffer.

        Ported from go-fuzz case 17.  Picks a random corpus input, extracts a
        short range from it, and splices it into a random position in the
        current buffer.
        """
        rng = self.ctx._rng
        if len(buf) < 4 or len(self.ctx.corpus) < 2:
            return None
        others = [c for c in self.ctx.corpus if c is not data]
        if not others:
            return None
        donor = self._donor(data, others, rng)
        if len(donor) < 4:
            return None
        pos0 = rng.randint(0, len(buf))
        pos1 = rng.randint(0, len(donor) - 2)
        max_n = min(len(donor) - pos1 - 2, self.ctx.max_len - len(buf))
        if max_n < 2:
            return None
        n = choose_len(max_n, rng=rng) + 2
        buf[pos0:pos0] = donor[pos1 : pos1 + n]
        return None

    def _op_radamsa_num(self, buf, _byte_idx, data):
        """Radamsa-style number mutation on a random byte."""
        if not buf:
            return None
        rng = self.ctx._rng
        pos = rng.randint(0, len(buf) - 1)
        val = radamsa_mutate_num(buf[pos], rng=rng)
        buf[pos] = val & 0xFF
        return buf

    def _op_crossover(self, buf, _byte_idx, data):
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import crossover

        if len(self.ctx.corpus) >= 2 and buf:
            a = rng.choice(self.ctx.corpus)
            b = self._donor(a, self.ctx.corpus, rng)
            if a is not data and b is not data:
                return bytearray(crossover(a, b, rng=rng)[: self.ctx.max_len])
            others = [c for c in self.ctx.corpus if c is not data]
            if others:
                return bytearray(
                    crossover(bytes(buf), self._donor(data, others, rng), rng=rng)[
                        : self.ctx.max_len
                    ]
                )

    def _key_fn(self):
        """Content-key function: the fuzzer's memoized one, else the module's."""
        key_of = getattr(self.f, "_seed_key", None)
        if key_of is None:
            # corpus_manager imports this module, so a top-level import cycles.
            from fuzzer_tool.services.corpus_manager import seed_key  # noqa: PLC0415

            key_of = seed_key
        return key_of

    def parent_map(self):
        """Cached ``content key -> parent key`` over the corpus.

        ``parent_key`` is recorded only under ``--lineage``. Rebuilt on
        corpus growth only, like elite_seeds(). A chain through a seed that
        left the corpus ends there.
        """
        corpus = self.ctx.corpus
        n = self._parent_map_corpus_len
        if self._parent_map is not None and n == len(corpus):
            return self._parent_map

        # Appends only (the seeds already mapped are the same objects, in
        # place): map the tail. A trim swap or a rebound list rebuilds.
        start = 0
        seen = self._parent_map_seeds
        if self._parent_map is not None and 0 <= n < len(corpus) and all(map(is_, seen, corpus)):
            start = n
        else:
            self._parent_map, seen = {}, []

        key_of = self._key_fn()
        meta = self.ctx.seed_meta or {}
        tail = corpus[start:]
        self._parent_map.update(
            (key_of(bytes(s)), (meta.get(bytes(s)) or {}).get("parent_key")) for s in tail
        )
        seen.extend(tail)
        self._parent_map_seeds = seen
        self._parent_map_corpus_len = len(corpus)
        return self._parent_map

    @staticmethod
    def _is_ancestor(parents, ancestor, key):
        """True when *ancestor* is on *key*'s parent chain (cycle-safe)."""
        cur = parents.get(key)
        for _ in range(len(parents)):
            if cur is None:
                return False
            if cur == ancestor:
                return True
            cur = parents.get(cur)
        return False

    def _unrelated_donor(self, buf, data):
        """Donor from the corpus that is *unrelated* to *data*, else None.

        Never *data* itself, an ancestor or a descendant of it (a mutation
        chain): recombining those recreates a parent. Siblings and cousins
        are allowed. Only ``_BIT_CROSS_CANDIDATES`` sampled corpus seeds are
        checked, then one is picked by ``_donor``.
        """
        rng = self.ctx._rng
        corpus = self.ctx.corpus
        if not buf or len(corpus) < 2:
            return None
        parents = self.parent_map()
        key_of = self._key_fn()
        base_key = key_of(bytes(data))
        is_ancestor = self._is_ancestor
        pool = []
        for i in rng.sample(range(len(corpus)), min(len(corpus), _BIT_CROSS_CANDIDATES)):
            other = corpus[i]
            key = key_of(bytes(other))
            if (
                key != base_key
                and not is_ancestor(parents, base_key, key)
                and not is_ancestor(parents, key, base_key)
            ):
                pool.append(other)
        if not pool:
            return None
        return bytes(self._donor(data, pool, rng))

    def _recombine(self, fn, buf, data):
        """Child of ``fn(base, donor, rng=)``; None when it repeats a parent."""
        donor = self._unrelated_donor(buf, data)
        if donor is None:
            return None
        base = bytes(buf)
        child = fn(base, donor, rng=self.ctx._rng)
        if child in (base, donor):
            return None
        return bytearray(child[: self.ctx.max_len])

    def _op_bit_cross(self, buf, _byte_idx, data):
        """Bit-level crossover of the base with an *unrelated* donor seed.

        Skips children equal to either parent: both are already executed.
        """
        return self._recombine(bit_cross, buf, data)

    def _op_arith_mid(self, buf, _byte_idx, data):
        """Weighted arithmetic mean of the base and an *unrelated* donor seed."""
        return self._recombine(arith_mid, buf, data)

    def _op_geo_mid(self, buf, _byte_idx, data):
        """Geometric mean of the base and an *unrelated* donor seed."""
        return self._recombine(geo_mid, buf, data)

    def _op_power_mid(self, buf, _byte_idx, data):
        """Harmonic or quadratic mean of the base and an *unrelated* donor seed."""
        return self._recombine(power_mid, buf, data)

    def _seed_by_key(self):
        """Cached ``content key -> seed bytes`` over the corpus (rebuilt on growth)."""
        corpus = self.ctx.corpus
        if self._seed_by_key_map is None or self._seed_by_key_len != len(corpus):
            key_of = self._key_fn()
            self._seed_by_key_map = {key_of(bytes(s)): bytes(s) for s in corpus}
            self._seed_by_key_len = len(corpus)
        return self._seed_by_key_map

    def _distinct_donors(self, data, k):
        """*k* corpus seeds with pairwise distinct content, none equal to *data*."""
        rng = self.ctx._rng
        corpus = self.ctx.corpus
        key_of = self._key_fn()
        base_key = key_of(bytes(data))
        seen = {base_key}
        pool = []
        for i in rng.sample(range(len(corpus)), min(len(corpus), _BIT_CROSS_CANDIDATES)):
            other = bytes(corpus[i])
            key = key_of(other)
            if key not in seen:
                seen.add(key)
                pool.append(other)
        return rng.sample(pool, k) if len(pool) >= k else None

    def _op_lineage_step(self, buf, _byte_idx, data):
        """Momentum: repeat the step that took the parent to this seed (c + (c-p)*t)."""
        parent_key = self.parent_map().get(self._key_fn()(bytes(data)))
        parent = self._seed_by_key().get(parent_key) if parent_key is not None else None
        if parent is None:
            return None
        base = bytes(buf)
        child = lineage_step(base, parent, rng=self.ctx._rng)
        return None if child in (base, parent) else bytearray(child[: self.ctx.max_len])

    def _op_diff_evo(self, buf, _byte_idx, data):
        """DE/rand/1: base + F*(b-c) with two other distinct corpus seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = diff_evo(base, *donors, rng=self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _op_bit_majority(self, buf, _byte_idx, data):
        """Bitwise majority of the base and two other distinct corpus seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = bit_majority(base, *donors)
        return None if child in (base, *donors) else bytearray(child[: self.ctx.max_len])

    def _op_field_median(self, buf, _byte_idx, data):
        """Per-field median of the base and two other distinct corpus seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = field_median(base, *donors, rng=self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _pair_child(self, fn, buf, data):
        """Child of ``fn(base, donor, rng=)`` with one other distinct corpus seed.

        Unlike :meth:`_recombine` this needs no lineage; it declines when the
        child repeats a parent (both are already executed).
        """
        donors = self._distinct_donors(data, 1)
        if donors is None:
            return None
        base = bytes(buf)
        child = fn(base, donors[0], rng=self.ctx._rng)
        return None if child in (base, donors[0]) else bytearray(child[: self.ctx.max_len])

    def _op_line_blend(self, buf, _byte_idx, data):
        """Extended line recombination a + t*(b-a), t in [-1/2, 3/2], with one other seed."""
        return self._pair_child(line_blend, buf, data)

    def _op_field_minmax(self, buf, _byte_idx, data):
        """Per-field min or max of the base and one other distinct corpus seed."""
        return self._pair_child(field_minmax, buf, data)

    def _op_nm_reflect(self, buf, _byte_idx, data):
        """Nelder-Mead step of the base through the centroid of two other seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = nm_reflect(base, *donors, rng=self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _op_opposition(self, buf, _byte_idx, data):
        """Mirror the base inside the per-field range of itself and two other seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = opposition(base, *donors, rng=self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _solo_child(self, fn, buf):
        """Child of ``fn(base, rng)``; declines when the child repeats the base."""
        base = bytes(buf)
        child = fn(base, self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _op_varint_reencode(self, buf, _byte_idx, _data):
        """Rewrite a varint (LEB128, VLQ, QUIC, EBML) in overlong form."""
        return self._solo_child(varint_reencode, buf)

    def _op_sign_extend(self, buf, _byte_idx, _data):
        """Sign-extend a narrow value inside a 2/4/8-byte field."""
        return self._solo_child(sign_extend, buf)

    def _op_bcd_pack(self, buf, _byte_idx, _data):
        """Re-encode digits as packed BCD, or plant an invalid BCD nibble."""
        return self._solo_child(bcd_pack, buf)

    def _op_negabinary(self, buf, _byte_idx, _data):
        """Convert a field to or from base -2."""
        return self._solo_child(negabinary, buf)

    def _op_reversible_chain(self, buf, _byte_idx, _data):
        """Run a field through a random chain of reversible integer steps, or its inverse."""
        return self._solo_child(reversible_chain, buf)

    def _op_reversible_op(self, buf, _byte_idx, _data):
        """Run a region through a registered reversible byte op (delta, mtf, transpose ...) or its inverse."""
        return self._solo_child(reversible_op, buf)

    def _op_bit_compress(self, buf, _byte_idx, _data):
        """Gather (pext) or scatter (pdep) a field's bits through a mask."""
        return self._solo_child(bit_compress, buf)

    def _op_bit_matrix_transpose(self, buf, _byte_idx, _data):
        """Transpose an n x n bit matrix at a random offset."""
        return self._solo_child(bit_matrix_transpose, buf)

    def _op_timestamp_specials(self, buf, _byte_idx, _data):
        """Overwrite a field with a timestamp at an epoch edge."""
        return self._solo_child(timestamp_specials, buf)

    def _op_line_ending_swap(self, buf, _byte_idx, _data):
        """Rewrite one line-ending kind as another, everywhere or once."""
        return self._solo_child(line_ending_swap, buf)

    def _op_nul_inject(self, buf, _byte_idx, _data):
        """Put a NUL inside a printable run."""
        return self._solo_child(nul_inject, buf)

    def _op_masked_merge(self, buf, _byte_idx, data):
        """Bitwise select between the base and one other seed through a byte mask."""
        return self._pair_child(masked_merge, buf, data)

    def _op_position_marginal(self, buf, _byte_idx, data):
        """Per-position parent draw over the base and two other distinct seeds."""
        donors = self._distinct_donors(data, 2)
        if donors is None:
            return None
        base = bytes(buf)
        child = position_marginal(base, donors, self.ctx._rng)
        return None if child == base else bytearray(child[: self.ctx.max_len])

    def _op_type_replace(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import type_replace

        if buf:
            return bytearray(type_replace(bytes(buf))[: self.ctx.max_len])

    def _op_ascii_num(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import ascii_num_replace

        if buf:
            return bytearray(ascii_num_replace(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_digit_replace(self, buf, _byte_idx, _data):
        """Replace a single ASCII digit with another random digit.

        Ported from go-fuzz case 14.
        """
        rng = self.ctx._rng
        digits = [i for i, b in enumerate(buf) if 0x30 <= b <= 0x39]
        if not digits:
            return None
        pos = rng.choice(digits)
        was = buf[pos]
        now = was
        while now == was:
            now = rng.randint(0, 9) + 0x30
        buf[pos] = now
        return None

    def _op_byte_shuffle(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import byte_shuffle

        if buf and len(buf) > 1:
            return bytearray(byte_shuffle(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_byte_delete(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import byte_delete

        if buf and len(buf) > 1:
            return bytearray(byte_delete(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_byte_insert(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import byte_insert

        if buf and len(buf) < self.ctx.max_len:
            return bytearray(
                byte_insert(bytes(buf), self.ctx.max_len, rng=self.ctx._rng)[: self.ctx.max_len]
            )

    def _op_tail_append(self, buf, _byte_idx, _data):
        """Append random bytes at the end (--op-append)."""
        from fuzzer_tool.core.mutations.generic import tail_append

        n = len(buf)
        out = tail_append(bytes(buf), self.ctx.max_len, rng=self.ctx._rng)
        buf[n:] = out[n:]

    def _grimoire_book(self):
        """The stage's book, or None when --grimoire is off."""
        stage = getattr(self.f, "_grimoire", None)
        return None if stage is None else stage.book

    def _op_grimoire_extend(self, buf, _byte_idx, _data):
        """Add another generalized input's tokens to either side (--grimoire)."""
        book = self._grimoire_book()
        if book is None:
            return None

        out = book.extend(bytes(buf), self.ctx._rng)
        if out is not None:
            return bytearray(out)

    def _op_grimoire_recurse(self, _buf, _byte_idx, data):
        """Fill the parent's GAPs with other generalized inputs (--grimoire)."""
        book = self._grimoire_book()
        if book is None:
            return None

        out = book.recurse(bytes(data), self.ctx._rng)
        if out is not None:
            return bytearray(out)

    def _op_grimoire_string(self, buf, _byte_idx, _data):
        """Swap a pooled token present in the input for another (--grimoire)."""
        book = self._grimoire_book()
        if book is None:
            return None

        out = book.replace(bytes(buf), self.ctx._rng)
        if out is not None:
            return bytearray(out)

    def _op_ltl_prefix(self, _buf, _byte_idx, _data):
        """Stored prefix of an unexplored automaton state + fresh tail (--ltl)."""
        ltl = self.ctx.ltl
        if ltl is None:
            return None

        out = ltl.splice(self.ctx._rng, self.ctx.max_len or 65536)
        return None if out is None else bytearray(out)

    def _op_insert_ascii_num(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import insert_ascii_num

        if buf and len(buf) < self.ctx.max_len:
            return bytearray(
                insert_ascii_num(bytes(buf), self.ctx.max_len, rng=self.ctx._rng)[
                    : self.ctx.max_len
                ]
            )

    def _op_transpose_16(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import transpose_bytes

        if len(buf) >= 2:
            return bytearray(transpose_bytes(bytes(buf), 2, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_transpose_32(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import transpose_bytes

        if len(buf) >= 4:
            return bytearray(transpose_bytes(bytes(buf), 4, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_transpose_64(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import transpose_bytes

        if len(buf) >= 8:
            return bytearray(transpose_bytes(bytes(buf), 8, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_transpose_8(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_transpose

        if buf:
            return bytearray(bit_transpose(bytes(buf), 1, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_transpose_16(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_transpose

        if len(buf) >= 2:
            return bytearray(bit_transpose(bytes(buf), 2, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_transpose_32(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_transpose

        if len(buf) >= 4:
            return bytearray(bit_transpose(bytes(buf), 4, rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_transpose_64(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_transpose

        if len(buf) >= 8:
            return bytearray(bit_transpose(bytes(buf), 8, rng=self.ctx._rng)[: self.ctx.max_len])

    # These three pick their own word width from what the buffer can hold, so
    # unlike the bit_transpose family they need no per-width length guard --
    # a 1-byte buffer is a legitimate 8-bit window.
    def _op_bit_rotate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_rotate

        if buf:
            return bytearray(bit_rotate(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_shift(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_shift

        if buf:
            return bytearray(bit_shift(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_swap_8(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_swap

        if buf:
            return bytearray(bit_swap(bytes(buf), self.ctx._rng, 1)[: self.ctx.max_len])

    def _op_bit_swap_16(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_swap

        if len(buf) >= 2:
            return bytearray(bit_swap(bytes(buf), self.ctx._rng, 2)[: self.ctx.max_len])

    def _op_bit_swap_32(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_swap

        if len(buf) >= 4:
            return bytearray(bit_swap(bytes(buf), self.ctx._rng, 4)[: self.ctx.max_len])

    def _op_bit_swap_64(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_swap

        if len(buf) >= 8:
            return bytearray(bit_swap(bytes(buf), self.ctx._rng, 8)[: self.ctx.max_len])

    def _op_rev_circuit(self, buf, _byte_idx, data):
        from fuzzer_tool.core.mutations.reversible import rev_circuit

        if not buf:
            return None

        # Controls from Weizz-tagged bytes when the seed has a map: gates
        # then fire on structural flags, not arbitrary bits.
        ctrl_bytes: tuple[int, ...] = ()
        smap = self._weizz_structure_map(data)
        if smap is not None:
            n = len(buf)
            ctrl_bytes = tuple(i for s, e, _cid in smap.field_spans() for i in range(s, min(e, n)))

        return bytearray(rev_circuit(bytes(buf), self.ctx._rng, ctrl_bytes)[: self.ctx.max_len])

    def _op_span_invert(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import span_invert

        if buf:
            return bytearray(span_invert(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_bit_repack(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import bit_repack

        # Takes max_len rather than relying on the trailing clamp: repacking
        # changes length by ~dst_w/src_w, and truncating a repacked stream
        # mid-element would silently turn this into a truncator.
        if len(buf) >= 2:
            return bytearray(
                bit_repack(bytes(buf), rng=self.ctx._rng, max_len=self.ctx.max_len)[
                    : self.ctx.max_len
                ]
            )

    def _op_length_grow(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if buf and len(buf) < self.ctx.max_len:
            size = rng.randint(1, min(64, self.ctx.max_len - len(buf)))
            if size > 0:
                buf.extend(rng.randbytes(size))

    def _op_length_shrink(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) > 2:
            del buf[rng.randint(1, len(buf) - 1) :]

    def _op_repeat_clone(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if buf and len(buf) < self.ctx.max_len:
            idx = rng.randint(0, len(buf) - 1)
            size = rng.randint(1, min(16, len(buf) - idx))
            block = buf[idx : idx + size]
            ins = idx + size
            if ins <= len(buf) and len(buf) + len(block) <= self.ctx.max_len:
                buf[ins:ins] = block

    def _op_truncate(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) > 2:
            del buf[rng.randint(2, len(buf)) :]

    def _op_length_boundary(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import LENGTH_BOUNDARIES

        if not buf:
            buf.extend(rng.randbytes(rng.randint(1, 32)))
            return
        # 30% chance: bias toward lengths that historically discovered edges
        if hasattr(self.f, "_length_tracker") and self.f._length_tracker and rng.randint(0, 9) < 3:
            recs = self.f._length_tracker.recommended_lengths(k=5)
            if recs:
                target_len = rng.choice(recs)
            else:
                target_len = rng.weighted_choice(
                    LENGTH_BOUNDARIES,
                    weights=[10, 10, 10, 10, 10, 10, 10, 10, 8, 8, 8, 8, 6, 6, 4, 4, 3, 3, 2, 2, 1],
                )
        else:
            target_len = rng.weighted_choice(
                LENGTH_BOUNDARIES,
                weights=[10, 10, 10, 10, 10, 10, 10, 10, 8, 8, 8, 8, 6, 6, 4, 4, 3, 3, 2, 2, 1],
            )
        current_len = len(buf)
        if target_len == current_len:
            return
        elif target_len < current_len:
            del buf[target_len:]
        else:
            grow = min(target_len - current_len, self.ctx.max_len - current_len)
            if grow > 0:
                buf.extend(bytearray(grow))  # zero-filled, fast

    def _op_swap_regions(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if len(buf) >= 4:
            i = rng.randint(0, len(buf) - 3)
            j = rng.randint(i + 2, len(buf) - 1)
            # size must also respect len(buf) - j, or buf[j : j + size] comes
            # back shorter than `size` and the slice assignments below change
            # buf's length instead of swapping two equal-sized regions (this
            # op mutates in place and returns None, so nothing downstream
            # re-clamps it to max_len).
            size = rng.randint(1, min(j - i, 16, len(buf) - j))
            a, b = buf[i : i + size], buf[j : j + size]
            buf[i : i + size] = b
            buf[j : j + size] = a

    def _op_span_reverse(self, buf, _byte_idx, _data):
        """TSP 2-opt: reverse a contiguous byte span in place."""
        rng = self.ctx._rng
        n = len(buf)
        if n < 2:
            return
        max_span = min(n, rng.choice([2, 2, 4, 4, 8, 8, 16, 16, 32, 64, n]))
        span = rng.randint(2, max_span)
        start = rng.randint(0, n - span)
        end = start + span
        buf[start:end] = buf[start:end][::-1]

    def _op_span_relocate(self, buf, _byte_idx, _data):
        """Or-opt: relocate a short span elsewhere, length preserved."""
        rng = self.ctx._rng
        n = len(buf)
        if n < 3:
            return
        span = rng.randint(1, min(16, n - 1))
        src = rng.randint(0, n - span)
        dest = rng.randint(0, n - span)
        if dest == src:
            dest = (src + 1) % (n - span + 1)
        chunk = bytes(buf[src : src + span])
        del buf[src : src + span]
        if dest > src:
            dest -= span
        buf[dest:dest] = chunk

    def _op_swap_bytes(self, buf, _byte_idx, _data):
        """Swap two bytes, or with low probability a longer tuple via ``_swap_tuple``.

        ``m=2`` stays the common path (separate scale signal for the bandit).
        Larger ``m`` is drawn relative to ``len(buf)``; pure ``m=3`` is not the
        only extension (odd cycles alone generate only A_n — handover P2-2).
        """
        from fuzzer_tool.core.mutations.generic import _swap_pair, _swap_tuple

        rng = self.ctx._rng
        n = len(buf)
        if n < 2:
            return
        # Prefer the pair arm; only occasionally take a longer cycle.
        if n >= 4 and rng.randint(0, 19) < 3:
            m = 4 if n < 8 else (5 if rng.randint(0, 1) == 0 else 4)
            m = min(m, n)
            result = _swap_tuple(n, rng, m, walk=getattr(self.f, "swap_walk", None))
            if result is not None:
                picked, permuted = result
                # Snapshot values at the *source* indices, then write.
                src_vals = {i: buf[i] for i in picked}
                for pos, src in zip(picked, permuted, strict=False):
                    buf[pos] = src_vals[src]
                return
        i, j = _swap_pair(n, rng)
        buf[i], buf[j] = buf[j], buf[i]

    def _op_endianness_swap(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if buf:
            width = rng.choice([2, 4, 8])
            if len(buf) >= width:
                idx = rng.randint(0, len(buf) - width)
                val = int.from_bytes(buf[idx : idx + width], "little")
                buf[idx : idx + width] = val.to_bytes(width, "big")

    def _op_insert_repeated_bytes(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        if not buf or len(buf) >= self.ctx.max_len:
            return
        fill_byte = rng.randint(0, 255)
        block_size = rng.randint(1, min(32, self.ctx.max_len - len(buf)))
        ins_pos = rng.randint(0, len(buf))
        buf[ins_pos:ins_pos] = bytes([fill_byte] * block_size)

    def _op_sort_bytes(self, buf, _byte_idx, _data):
        if buf and len(buf) > 1:
            start = self.ctx._rng.randint(0, len(buf) - 1)
            end = min(start + self.ctx._rng.randint(2, len(buf) - start + 1), len(buf))
            buf[start:end] = sorted(buf[start:end])

    def _op_leb128_encode(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import leb128_encode

        if buf:
            result = leb128_encode(bytes(buf), rng=self.ctx._rng, max_len=self.ctx.max_len)
            if result != bytes(buf):
                return bytearray(result[: self.ctx.max_len])

    def _op_sleb128_encode(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations import sleb128_encode

        if buf:
            result = sleb128_encode(bytes(buf), rng=self.ctx._rng, max_len=self.ctx.max_len)
            if result != bytes(buf):
                return bytearray(result[: self.ctx.max_len])

    def _op_vu64_encode(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.vu64 import vu64_encode

        if buf:
            result = vu64_encode(bytes(buf), rng=self.ctx._rng, max_len=self.ctx.max_len)
            if result != bytes(buf):
                return bytearray(result[: self.ctx.max_len])

    def _op_tlv_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.tlv_mutate import tlv_mutate

        if buf:
            return bytearray(tlv_mutate(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_token_shuffle(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.token_shuffle import token_shuffle

        if buf and len(buf) >= 4:
            return bytearray(token_shuffle(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len])

    def _op_gradient_cmp(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.gradient_cmp import gradient_cmp

        if buf and self.ctx.cmplog_pairs:
            return bytearray(
                gradient_cmp(bytes(buf), self.ctx.cmplog_pairs, rng=self.ctx._rng)[
                    : self.ctx.max_len
                ]
            )

    def _op_cmp_solve(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.cmp_solve import cmp_solve

        # Same length out as in: no max_len truncation needed.
        if buf and self.ctx.cmplog_pairs:
            out = cmp_solve(bytes(buf), self.ctx.cmplog_pairs, self.ctx._rng)
            return None if out is None else bytearray(out)

    def _op_gradient_descent(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.gradient_descent import gradient_descent, pick_objective

        if not (buf and self.ctx.cmplog_pairs):
            return
        pair = self.ctx._rng.choice(self.ctx.cmplog_pairs)

        # A PC marks a trace-cmp integer compare: score by branch distance.
        cmplog = self.ctx.cmplog
        objective = pick_objective(cmplog.pair_pc(*pair) if cmplog else None)
        result = gradient_descent(
            bytes(buf), pair, max_len=self.ctx.max_len, rng=self.ctx._rng, objective=objective
        )
        if result and result != bytes(buf):
            return bytearray(result[: self.ctx.max_len])

    def _op_fox_newton(self, buf, _byte_idx, _data):
        """FOX secant step: set a field to its fitted root (core/fox_newton.py, --fox-newton)."""
        log = getattr(self.f, "_secant_log", None)
        out = log.propose(bytes(buf), self.ctx._rng) if log is not None else None
        if out is None:
            return self._op_declined("fox_newton", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_pca_jitter(self, buf, _byte_idx, _data):
        """Corpus-conditioned jitter along the content model's directions.

        Only offsets the format table marks ``data`` change; the model is the
        one owned by the --content-novelty-seed arm (see
        core/mutations/pca_jitter.py).
        """
        from fuzzer_tool.core.mutations.pca_jitter import JitterScale, pca_jitter

        novelty = getattr(self.f, "_content_novelty", None)
        model = getattr(novelty, "model", None)
        fields = getattr(getattr(self.f, "_format_learner", None), "hypotheses", None)
        if model is None or fields is None:
            return None
        rng = self.ctx._rng
        out = pca_jitter(bytes(buf), model, rng, fields, rng.choice(tuple(JitterScale)))
        return None if out is None else bytearray(out)

    def _op_saliency_ladder(self, buf, _byte_idx, _data):
        """NEUZZ ladder: nudge the bytes the saliency net ranks highest along the gradient sign.

        Ranking and signs come from ONE drawn target edge's gradient
        (``PositionSaliencyScheduler.gradient_info``); the walk itself is
        ``core/saliency_ladder.py``. Needs ``--pos-saliency`` and a fitted model (the
        registry gate in ``core/operator_registry.py`` checks both).
        """
        from fuzzer_tool.core.saliency_ladder import saliency_ladder

        sal = getattr(self.f, "_pos_saliency", None)
        if not buf or sal is None:
            return
        data = bytes(buf)
        info = sal.gradient_info(data)
        if info is None:
            return
        idx, signs = info
        result = saliency_ladder(data, idx, signs, self.ctx._rng, max_len=self.ctx.max_len)
        if result != data:
            return bytearray(result)

    def _op_coupled_pair(self, buf, _byte_idx, data):
        """Rewrite both bytes of one coupled pair (core/analyzers/analyzer_interaction.py).

        Coupled bytes (length + payload, two guards) only move coverage
        together; mutating one alone is mostly rejected by the target.
        """
        tracker = getattr(self.f, "_byte_interaction", None)
        pairs = tracker.pairs(data) if tracker is not None else ()

        # Parent offsets only hold while no earlier op in the stack resized
        # the buffer. Pairs are (i, j) with i < j: j inside covers both.
        n = len(buf)
        live = [p for p in pairs if p[1] < n] if n == len(data) else ()
        if not live:
            return self._op_declined("coupled_pair", buf)

        # Offset 1..255: both bytes always change.
        rng = self.ctx._rng
        i, j = rng.choice(live)
        buf[i] = (buf[i] + rng.randint(1, 255)) & 0xFF
        buf[j] = (buf[j] + rng.randint(1, 255)) & 0xFF

    def _op_hmm_segment(self, buf, _byte_idx, data):
        """Edit one Viterbi field span as a unit (core/field_hmm.py, --field-hmm).

        Example: spans [(0, 4, s0), (4, 8, s1)] -> havoc bytes 4..8, splice
        in another seed's s1 span, duplicate 0..4 or delete it.
        """
        # Span offsets are the parent's: void once an earlier op resized buf.
        hmm = getattr(self.f, "_field_hmm", None)
        if hmm is None or len(buf) != len(data) or not hmm.has_spans(data):
            return self._op_declined("hmm_segment", buf)

        rng = self.ctx._rng
        starts, ends, states = hmm.segments(data)
        i = rng.randint(0, starts.size - 1)
        start, end, state = int(starts[i]), int(ends[i]), int(states[i])
        action = _SegAction(rng.randint(0, len(_SegAction) - 1))

        # Same length: in place. Length changes return a new buffer (clamped).
        if action is _SegAction.HAVOC:
            buf[start:end] = rng.randbytes(end - start)
            return None
        if action is _SegAction.DUP:
            return buf[:end] + buf[start:end] + buf[end:]
        if action is _SegAction.DELETE:
            return buf[:start] + buf[end:]

        donor = hmm.donor(state, rng)
        if donor is None:
            return self._op_declined("hmm_segment", buf)
        return buf[:start] + donor + buf[end:]

    def _op_magic_byte_search(self, buf, _byte_idx, _data):
        """Plant a cmplog operand verbatim at a candidate site (Angora MB)."""
        from fuzzer_tool.core.mb_cbh import magic_byte_search

        if not (buf and self.ctx.cmplog_pairs):
            return
        pair = self.ctx._rng.choice(self.ctx.cmplog_pairs)
        result = magic_byte_search(bytes(buf), pair, self.ctx._rng, max_len=self.ctx.max_len)
        if result and result != bytes(buf):
            return bytearray(result[: self.ctx.max_len])

    def _op_climb_hill(self, buf, _byte_idx, _data):
        """Stochastic hill-climb toward a cmplog operand (Angora CBH)."""
        from fuzzer_tool.core.mb_cbh import climb_hill

        if not (buf and self.ctx.cmplog_pairs):
            return
        pair = self.ctx._rng.choice(self.ctx.cmplog_pairs)
        result = climb_hill(bytes(buf), pair, self.ctx._rng, max_len=self.ctx.max_len)
        if result and result != bytes(buf):
            return bytearray(result[: self.ctx.max_len])

    def _op_condstmt_solve(self, buf, _byte_idx, _data):
        """Solve one unsolved comparison branch via CondStmt substitution.

        Lazily builds a ``CondStmt`` list from the current cmplog pairs,
        then picks an unsolved branch and tries a direct operand swap at
        the first matching offset.  On success the branch state advances
        to ``SOLVED``; on failure it advances to ``UNSOLVABLE`` or
        ``TIMEOUT`` so the solver does not waste budget on it again.
        Falls back to havoc when no applicable branch exists.
        """
        rng = self.ctx._rng
        if not (buf and self.ctx.cmplog_pairs):
            return self._op_declined("condstmt_solve", buf)

        conds = self._get_cond_stmts()
        if not conds:
            return self._op_declined("condstmt_solve", buf)

        # Prefer unsolved branches; fall back to any branch when all are
        # solved/unsolvable/timeout so the operator still produces a useful
        # operand-substitution mutation. A lazy view: conds are built only
        # when picked (see LazyConds).
        unsolved = conds.unsolved_view()
        if unsolved and self.ctx.wall_order_enabled:
            target = self._wall_head(unsolved, bytes(buf))
        else:
            target = rng.choice(unsolved) if unsolved else rng.choice(conds)

        data = bytes(buf)
        target_value = target.base.op_b if rng.randint(0, 1) == 0 else target.base.op_a
        source_value = target.base.op_a if target_value is target.base.op_b else target.base.op_b
        width = target.base.width

        # P4 (weizz): when a tag map is already cached for this lineage
        # (P1's collector hook, no extra pass paid here), restrict the
        # candidate offset to ones the tags say are an actual field rather
        # than the first byte-pattern match `bytes.find` happens to hit --
        # a short operand can coincidentally recur in untagged padding/noise,
        # and solving against that occurrence produces a mutation that does
        # not touch the real dependency site for this comparison. Tags are
        # approximate (see the port handover's "landmines" section) so this
        # is a preference among matches, not a hard filter: any tagged
        # occurrence wins over an untagged one, but an untagged occurrence
        # is still used when no tagged one exists.
        idx = self._weizz_restricted_find(data, source_value[:width])

        if idx != -1 and idx + width <= len(buf):
            buf[idx : idx + width] = target_value[:width]
            target.mark_solved()
            return buf

        # Fallback: insert the target operand at a random position.
        if len(buf) + width <= self.ctx.max_len:
            pos = rng.randint(0, len(buf))
            buf[pos:pos] = target_value[:width]
            target.mark_solved()
            return buf

        target.mark_unsolvable()
        return self._op_declined("condstmt_solve", buf)

    def _wall_head(self, unsolved: list[CondStmt], data: bytes) -> CondStmt:
        """First branch of the minimax wall order over the next unsolved window.

        cmplog order approximates execution order, so the window is the
        next few comparisons of the wall; taint offsets come from operand
        matches in *data* and decide which of them conflict.
        """
        window = unsolved[:_WALL_WINDOW]
        for c in window:
            c.update_from_input(data)

        if self._wall_solver is None:
            from fuzzer_tool.core.smt_solver import Z3Solver

            self._wall_solver = Z3Solver()
        order = self._wall_solver.solve_comparison_wall(window, max_depth=_WALL_WINDOW)
        return order[0] if order else window[0]

    def _get_cond_stmts(self):
        """Lazily build and cache the CondStmt list from cmplog pairs."""
        cached = getattr(self, "_cond_stmts", None)
        if cached is not None:
            # Invalidate when the pair list changes.  Compared by identity
            # and kept alive by the stored reference, for the same reason as
            # the colorize cache above: id() alone (even mixed with len())
            # can collide with a rebuilt list at a reused address.
            pairs = self.ctx.cmplog_pairs
            if getattr(self, "_cond_stmts_pairs", _MISSING) is pairs:
                return cached
        from fuzzer_tool.core.cond_stmt import LazyConds

        cmplog = self.ctx.cmplog
        pair_meta = getattr(cmplog, "_pair_cmp", {}) if cmplog else {}
        pair_pc = getattr(cmplog, "_pair_pc", {}) if cmplog else {}
        # Rebuilt every drain (eviction rebinds the pool): cheap now, since
        # only the conds the operator picks are ever constructed.
        cached = LazyConds(self.ctx.cmplog_pairs, pair_meta, pair_pc)
        self._cond_stmts = cached
        self._cond_stmts_pairs = self.ctx.cmplog_pairs
        return cached

    def _op_special_strings(self, buf, _byte_idx, _data):
        """Insert a security-sensitive string at a random position.

        Ported from honggfuzz mangle_SpecialStrings: 44 curated strings
        covering SQL injection, XSS, path traversal, format strings,
        command injection, JSON edge cases, and control characters.
        """
        rng = self.ctx._rng
        if not buf or len(buf) >= self.ctx.max_len:
            return
        s = rng.choice(SPECIAL_STRINGS)
        pos = rng.randint(0, len(buf))
        buf[pos:pos] = s

    def _op_magic_values(self, buf, _byte_idx, _data):
        """Insert a magic/boundary value from the honggfuzz table.

        Ported from honggfuzz mangle_Magic: 229 hardcoded boundary values
        covering 1/2/4/8-byte widths in both LE and BE endianness.
        """
        rng = self.ctx._rng
        if not buf:
            return
        width, packed = rng.choice(MAGIC_TABLE)
        if len(buf) + width <= self.ctx.max_len:
            pos = rng.randint(0, len(buf))
            buf[pos:pos] = packed
        elif len(buf) >= width:
            pos = rng.randint(0, len(buf) - width)
            buf[pos : pos + width] = packed

    def _op_ascii_num_arithmetic(self, buf, _byte_idx, _data):
        """Mutate an existing ASCII number in-place using arithmetic.

        Ported from honggfuzz mangle_ASCIINumChange: finds a digit sequence
        and applies +1, -1, *2, /2, NOT, random replace, +random, or -random.
        """
        from fuzzer_tool.core.mutations import ascii_num_arithmetic

        if buf and len(buf) >= 1:
            result = ascii_num_arithmetic(bytes(buf), rng=self.ctx._rng)
            if result is not None:
                return bytearray(result[: self.ctx.max_len])

    def _op_ascii_num_replace(self, buf, _byte_idx, _data):
        """Replace a whole multi-digit ASCII number with a random value.

        Ported from go-fuzz case 15: finds runs of digits (optionally
        prefixed with '-') of length >= 2 and replaces the whole token
        with a random value drawn from small ints, big ints, big-int
        squares, or negative big ints.
        """
        if buf and len(buf) >= 2:
            result = ascii_num_replace(bytes(buf), rng=self.ctx._rng)
            return bytearray(result[: self.ctx.max_len])

    def _op_chunk_shuffle(self, buf, _byte_idx, data):
        """Shuffle fixed-size chunks, preserving chunk boundaries.

        Ported from honggfuzz mangle_ChunkShuffle: divides input into 1-4 byte
        chunks and swaps random pairs. Important for width-sensitive binary formats.
        When the parent seed has an inferred record stride, whole stride-sized
        records are shuffled instead — used with probability 0.5 so the operator
        does not over-latch on a single inferred stride.
        """
        from fuzzer_tool.core.mutations import chunk_shuffle

        if buf and len(buf) >= 8:
            rng = self.ctx._rng
            parent_meta = self.ctx.seed_meta.get(data)
            stride = None
            if parent_meta and rng.randint(0, 1) == 0:
                stride = parent_meta.get("record_stride")
            return bytearray(chunk_shuffle(bytes(buf), rng=rng, stride=stride)[: self.ctx.max_len])

    def _op_region_shuffle(self, buf, byte_idx, data):
        """Reorder fixed-size records inside the ONE region *byte_idx* falls in.

        `chunk_shuffle` reorders records across the whole buffer, which is why
        it has no single offset to report and sits in `_DELOCALISED_OPS`. This
        operator confines the same reordering to one region of the parent's
        profile, so `byte_idx` -- the position the mutation loop already drew
        and published -- stays a true description of what was touched, and the
        region liveness estimator receives an honest observation.

        That honesty is the whole point of the operator, not a side effect:
        measured against a target with per-region ground truth
        (docs/sweeps/region_order_attribution_2026-09-04.md), a whole-buffer
        shuffle misreads both known-dead regions as live on every seed, while
        this one classifies all four regions correctly on every seed.

        Region bounds come from the *parent* profile, so `hi` is clamped to the
        buffer: an earlier operator in the same round may have shortened it.
        The clamp is about record alignment, not memory safety -- slicing a
        bytearray past its end is already benign, and the join preserves the
        window's byte count either way. What it buys is that `stride` and
        `n_records` are derived from bytes that actually exist, so the record
        boundaries the operator reorders are the ones the buffer has.

        Stride is the parent's inferred `record_stride` when it fits the
        region, otherwise the region is cut into `_REGION_SHUFFLE_RECORDS`
        equal pieces. Length is preserved either way, which is what keeps the
        edit a pure reordering rather than a reordering plus a resize.
        """
        entry = self.region_weights(data)
        if entry is None:
            return None
        _cumulative, bounds, _total = entry
        lo = hi = None
        for r_lo, r_hi in bounds:
            if r_lo <= byte_idx < r_hi:
                lo, hi = r_lo, r_hi
                break
        if lo is None:
            return None

        hi = min(hi, len(buf))
        span = hi - lo
        if span < 2:
            return None

        meta = self.ctx.seed_meta.get(data)
        stride = meta.get("record_stride") if meta else None
        if not stride or stride <= 0 or stride * 2 > span:
            stride = max(1, span // _REGION_SHUFFLE_RECORDS)
        n_records = span // stride
        if n_records < 2:
            return None

        rng = self.ctx._rng
        order = list(range(n_records))
        rng.shuffle(order)
        if order == list(range(n_records)):
            # An identity draw writes the buffer back unchanged. Skipping the
            # write is an optimisation and nothing more: the handler returns
            # None on both paths and the effectiveness tracker already scores
            # an unchanged buffer as ineffective by hashing it. Pinned by a
            # source-level test for that reason -- there is no behavioural
            # difference to assert on.
            return None

        window = bytes(buf[lo : lo + n_records * stride])
        buf[lo : lo + n_records * stride] = b"".join(
            window[r * stride : (r + 1) * stride] for r in order
        )
        return None

    # ── Weizz P4: tag-restricted surgical solve ────────────────────────────

    # Bound on occurrences scanned when restricting candidates by tag --
    # a 1-2 byte operand can recur very often in a large buffer, and the
    # solve only needs "some tagged occurrence", not an exhaustive one.
    _WEIZZ_FIND_SCAN_CAP = 64

    def _weizz_restricted_find(self, data: bytes, needle: bytes) -> int:
        """First occurrence of *needle* in *data*, preferring a tagged one.

        Same contract as ``bytes.find``: returns -1 on no match. When a
        (non-dirty, already-cached) StructureMap exists for the parent seed
        the mutation is being applied to, occurrences that fall inside a
        tagged field span are preferred over the plain first match --
        restricting the surgical-solve candidate set to bytes the tags say
        actually belong to a comparison-derived field (handover doc P4).
        Declines to a plain ``data.find`` when tags are unavailable, empty,
        or no occurrence lands inside a tagged span, so behaviour without
        ``--weizz-tags`` is unchanged.
        """
        if not needle:
            return -1
        first = data.find(needle)
        if first == -1:
            return -1

        smap = self._weizz_structure_map(data)
        if smap is None:
            return first
        spans = smap.field_spans()
        if not spans:
            return first

        occurrences = [first]
        pos = first + 1
        while len(occurrences) < self._WEIZZ_FIND_SCAN_CAP:
            nxt = data.find(needle, pos)
            if nxt == -1:
                break
            occurrences.append(nxt)
            pos = nxt + 1

        for off in occurrences:
            end = off + len(needle)
            # "Inside a tagged field": every byte the write would touch
            # belongs to some field span, not necessarily the same one --
            # matches this operator's existing tolerance for approximate,
            # partial tags rather than requiring exact cmp_id identity
            # between CondStmt's own IDs and weizz_tags' cmp_id space.
            if any(s <= off and end <= e for s, e, _cid in spans):
                return off
        return first

    # ── Weizz P2: field / chunk operators ─────────────────────────────────

    def _weizz_structure_map(self, data: bytes, buf=None):
        """Load StructureMap for *data* from seed_meta, or None.

        With *buf*: None once an earlier op in the stack changed its length,
        since the offsets no longer line up. The seed's own map stays clean
        (its bytes are unchanged); children inherit a dirty one (P5).
        """
        from fuzzer_tool.core.weizz_tags import load_tags_from_meta

        meta = self.ctx.seed_meta.get(data)
        if meta is None:
            return None
        if meta.get("weizz_tags_dirty"):
            return None
        if buf is not None and len(buf) != meta.get("weizz_tags_len"):
            return None
        return load_tags_from_meta(meta)

    def _op_weizz_field_havoc(self, buf, _byte_idx, data):
        """Havoc only inside one Weizz-tagged field (same-cmp_id run).

        Length-preserving: flips / arithmetic / interesting values within a
        randomly chosen field span. Falls back to None when no tags.
        """
        smap = self._weizz_structure_map(data, buf)
        if smap is None or not buf:
            return None
        spans = smap.field_spans()
        if not spans:
            return None
        rng = self.ctx._rng
        start, end, _cid = rng.choice(spans)
        if end <= start:
            return None
        out = bytearray(buf)
        width = end - start
        # A few intra-field havoc steps (length-preserving).
        for _ in range(rng.randint(1, 4)):
            if width <= 0:
                break
            mode = rng.randint(0, 3)
            if mode == 0:
                # bit flip
                i = start + rng.randint(0, width - 1)
                if i < len(out):
                    out[i] ^= 1 << rng.randint(0, 7)
            elif mode == 1:
                # interesting 8-bit
                i = start + rng.randint(0, width - 1)
                if i < len(out):
                    out[i] = rng.choice(INTERESTING_8) & 0xFF
            elif mode == 2 and width >= 2:
                i = start + rng.randint(0, width - 2)
                if i + 1 < len(out):
                    val = rng.choice(INTERESTING_16)
                    out[i] = val & 0xFF
                    out[i + 1] = (val >> 8) & 0xFF
            else:
                # arithmetic on one byte
                i = start + rng.randint(0, width - 1)
                if i < len(out):
                    out[i] = (out[i] + rng.randint(-35, 35)) & 0xFF
        return out[: self.ctx.max_len]

    def _op_weizz_chunk_dup(self, buf, _byte_idx, data):
        """Duplicate a Weizz top-level chunk span (insert a second copy)."""
        smap = self._weizz_structure_map(data, buf)
        if smap is None or not buf:
            return None
        spans = smap.chunk_spans(parent=None)
        if not spans:
            spans = smap.field_spans()
        if not spans:
            return None
        rng = self.ctx._rng
        start, end, _ = rng.choice(spans)
        chunk = bytes(buf[start:end])
        if not chunk:
            return None
        # Insert duplicate after the original chunk.
        out = bytearray(buf[:end]) + bytearray(chunk) + bytearray(buf[end:])
        return out[: self.ctx.max_len]

    def _op_weizz_chunk_delete(self, buf, _byte_idx, data):
        """Delete a Weizz field or top-level chunk span (never the whole buffer)."""
        smap = self._weizz_structure_map(data, buf)
        if smap is None or not buf or len(buf) < 4:
            return None
        # Prefer field spans: chunk_spans(parent=None) may collapse the entire
        # continuous top-level region into one span equal to the buffer.
        spans = smap.field_spans()
        if not spans:
            spans = smap.chunk_spans(parent=None)
        if not spans:
            return None
        candidates = [s for s in spans if 0 < (s[1] - s[0]) < len(buf)]
        if not candidates:
            return None
        rng = self.ctx._rng
        start, end, _ = rng.choice(candidates)
        out = bytearray(buf[:start]) + bytearray(buf[end:])
        if not out:
            return None
        return out[: self.ctx.max_len]

    def _op_weizz_chunk_swap(self, buf, _byte_idx, data):
        """Swap two Weizz top-level chunk spans."""
        smap = self._weizz_structure_map(data, buf)
        if smap is None or not buf:
            return None
        spans = smap.chunk_spans(parent=None)
        if len(spans) < 2:
            spans = smap.field_spans()
        if len(spans) < 2:
            return None
        rng = self.ctx._rng
        a, b = rng.sample(spans, 2)
        if a[0] > b[0]:
            a, b = b, a
        a0, a1, _ = a
        b0, b1, _ = b
        if a1 > b0:
            # Overlapping — skip
            return None
        out = (
            bytearray(buf[:a0])
            + bytearray(buf[b0:b1])
            + bytearray(buf[a1:b0])
            + bytearray(buf[a0:a1])
            + bytearray(buf[b1:])
        )
        return out[: self.ctx.max_len]

    def _op_weizz_tag_repair(self, buf, _byte_idx, data):
        """P3 — rewrite IS_LEN / IS_CHECKSUM fields using the tag map.

        Thin glue onto existing repair ideas (FrameShift / checksum_repair)
        but driven by Weizz flags rather than format sniffers:

        * IS_LEN field of width w: encode the byte-length of the region that
          follows the field up to the next sibling field (or EOF) as a
          little- or big-endian integer of width w.
        * IS_CHECKSUM field of width 4: CRC-32 of the preceding bytes of the
          same parent chunk (or the whole prefix when no parent is known).

        Length-preserving; returns None when no flagged field can be repaired.
        """
        from fuzzer_tool.core.weizz_tags import TagFlags

        smap = self._weizz_structure_map(data, buf)
        if smap is None or not buf:
            return None
        rng = self.ctx._rng
        out = bytearray(buf)
        repaired = _weizz_repair_len(out, smap, rng, TagFlags.IS_LEN)
        if not repaired:
            repaired = _weizz_repair_crc(out, smap, rng, TagFlags.IS_CHECKSUM)
        if not repaired:
            return None
        return out[: self.ctx.max_len]

    def _op_block_shuffle_variable(self, buf, _byte_idx, _data):
        """Shuffle variable-width blocks using order-statistics spacings trick.

        Divides the input into 2-5 random-width blocks using the normalized-
        Exponential spacing trick. Unlike
        chunk_shuffle (fixed-width chunks), this produces variable-width
        blocks that can rearrange structural elements at any granularity.
        """
        from fuzzer_tool.core.mutations import block_shuffle_variable

        if buf and len(buf) >= 8:
            return bytearray(
                block_shuffle_variable(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len]
            )

    def _op_dict_compound(self, buf, _byte_idx, _data):
        """Insert two dictionary tokens concatenated with a random separator.

        Ported from honggfuzz mangle_DictionaryInsert: generates compound
        tokens like ``key=value`` or ``param1&param2`` by joining two
        dictionary entries with a random separator.
        """
        rng = self.ctx._rng
        if not self.ctx.dictionary or len(self.ctx.dictionary) < 2:
            return
        if not buf or len(buf) >= self.ctx.max_len:
            return
        from fuzzer_tool.core.mutations import DICT_COMPOUND_SEPARATORS

        t1 = rng.choice(self.ctx.dictionary)
        t2 = rng.choice(self.ctx.dictionary)
        sep = rng.choice(DICT_COMPOUND_SEPARATORS)
        if isinstance(t1, str):
            t1 = t1.encode()
        if isinstance(t2, str):
            t2 = t2.encode()
        compound = t1 + sep + t2
        if len(buf) + len(compound) <= self.ctx.max_len:
            pos = rng.randint(0, len(buf))
            buf[pos:pos] = compound

    def _op_literal_mismatch(self, buf, byte_idx, _data):
        """Keep a dictionary/cmplog literal's first k bytes, break byte k or cut."""
        from fuzzer_tool.core.mutations.generic import literal_mismatch

        rng = self.ctx._rng
        words, cmp_tokens = self.ctx.dictionary, self.ctx.cmplog_tokens
        tokens = words or cmp_tokens
        if words and cmp_tokens:
            tokens = (words, cmp_tokens)[rng.randint(0, 1)]
        if not tokens:
            return self._op_declined("literal_mismatch", buf)

        out = literal_mismatch(bytes(buf), tokens, byte_idx, self.ctx.max_len, rng=rng)
        if out is None:
            return self._op_declined("literal_mismatch", buf)
        return bytearray(out)

    def _op_token_repair(self, buf, byte_idx, _data):
        """Overwrite a near miss (<= k bytes off) of a dictionary/cmplog token with it."""
        from fuzzer_tool.core.bitap import token_repair  # noqa: PLC0415

        rng = self.ctx._rng
        words, cmp_tokens = self.ctx.dictionary, self.ctx.cmplog_tokens
        tokens = words or cmp_tokens
        if words and cmp_tokens:
            tokens = (words, cmp_tokens)[rng.randint(0, 1)]
        if not tokens:
            return self._op_declined("token_repair", buf)

        out = token_repair(bytes(buf), tokens, byte_idx, rng=rng)
        if out is None:
            return self._op_declined("token_repair", buf)
        return bytearray(out)

    def _op_token_tile(self, buf, byte_idx, _data):
        """Tile into dictionary/cmplog tokens; replace/duplicate/delete/swap one tile."""
        from fuzzer_tool.core.token_tile import token_tile  # noqa: PLC0415

        rng = self.ctx._rng
        words, cmp_tokens = self.ctx.dictionary, self.ctx.cmplog_tokens
        tokens = words or cmp_tokens
        if words and cmp_tokens:
            tokens = (words, cmp_tokens)[rng.randint(0, 1)]
        if not tokens:
            return self._op_declined("token_tile", buf)

        out = token_tile(bytes(buf), tokens, byte_idx, rng, self._max_len())
        return self._or_declined("token_tile", out, buf)

    def _op_punctuation_insert(self, buf, _byte_idx, _data):
        """Insert 1-4 random punctuation characters at a random position.

        Ported from honggfuzz mangle_Punctuation: useful for breaking
        escaping and structure in text-based protocols.
        """
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations import PUNCTUATION_CHARS

        if not buf or len(buf) >= self.ctx.max_len:
            return
        n = rng.randint(1, min(4, self.ctx.max_len - len(buf)))
        chars = bytes(rng.choice(PUNCTUATION_CHARS) for _ in range(n))
        pos = rng.randint(0, len(buf))
        buf[pos:pos] = chars

    def _op_grammar_mutate(self, buf, _byte_idx, _data):
        if self.ctx.grammar:
            return bytearray(
                self.ctx.grammar.mutate(bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng)[
                    : self.ctx.max_len
                ]
            )

    def _op_c_source_mutate(self, buf, _byte_idx, _data):
        """AFL++ compiler-fuzzer rule (core/mutations/source_rules.py); text inputs only."""
        from fuzzer_tool.core.mutations.source_rules import source_mutate  # noqa: PLC0415

        out = source_mutate(bytes(buf), self.ctx._rng, self.ctx.max_len or len(buf) * 2 + 64)
        return bytearray(out) if out is not None else None

    # ── Gramatron walks (core/gramatron.py) ──
    # A seed this engine produced has a remembered walk and is mutated as one;
    # any other input is replaced by a fresh walk (Gramatron fuzzes walks only).

    def _gramatron(self):
        engine = getattr(self, "_gramatron_engine", None)
        if engine is None or engine.grammar is not self.ctx.grammar:
            from fuzzer_tool.core.gramatron import Gramatron  # noqa: PLC0415

            engine = self._gramatron_engine = Gramatron(self.ctx.grammar)
        return engine

    def _gramatron_emit(self, engine, walk: list[int], out: bytes) -> bytearray:
        engine.remember(out, walk)
        return bytearray(out[: self.ctx.max_len or None])

    def _gramatron_seed(self, engine, buf):
        """The input's walk, or a fresh (walk, out) when it has none."""
        walk = engine.walk_for(bytes(buf))
        if walk is None:
            return None, engine.random_walk(self.ctx._rng)
        return walk, None

    def _op_gramatron_random(self, buf, _byte_idx, _data):
        if not self.ctx.grammar:
            return None
        engine = self._gramatron()
        walk, fresh = self._gramatron_seed(engine, buf)
        return self._gramatron_emit(engine, *(fresh or engine.mutate_random(walk, self.ctx._rng)))

    def _op_gramatron_splice(self, buf, _byte_idx, _data):
        if not self.ctx.grammar:
            return None
        engine, rng = self._gramatron(), self.ctx._rng
        walk, fresh = self._gramatron_seed(engine, buf)
        if fresh is not None:
            return self._gramatron_emit(engine, *fresh)

        donor = engine.donor(rng)
        res = engine.mutate_splice(walk, donor, rng) if donor is not None else None
        return self._gramatron_emit(engine, *(res or engine.mutate_random(walk, rng)))

    def _op_gramatron_recurse(self, buf, _byte_idx, _data):
        if not self.ctx.grammar:
            return None
        engine, rng = self._gramatron(), self.ctx._rng
        walk, fresh = self._gramatron_seed(engine, buf)
        if fresh is not None:
            return self._gramatron_emit(engine, *fresh)
        res = engine.mutate_recurse(walk, rng)
        return self._gramatron_emit(engine, *(res or engine.mutate_random(walk, rng)))

    def _op_fsm_regen(self, buf, _byte_idx, _data):
        """Keep a valid FSM prefix, regenerate a valid tail (core/format_fsm.py)."""
        fsm = self.ctx.fsm
        if not fsm:
            return None

        # 0 means uncapped (MutationContext); the FSM never overruns, and
        # declines (None) rather than split a label to fit.
        out = fsm.regenerate(bytes(buf), self.ctx._rng, self.ctx.max_len or 65536)
        return None if out is None else bytearray(out)

    def _op_grammar_tree_mutate(self, buf, _byte_idx, data):
        if self.ctx.grammar:
            from fuzzer_tool.core.grammar import SubtreePopulation, TreeMutator

            rng = self.ctx._rng
            if not hasattr(self, "_tree_mutator"):
                self._tree_mutator = TreeMutator(self.ctx.grammar)
                self._subtree_population = SubtreePopulation()
                self._subtree_pop_next_idx = 0
            parent_meta = (self.ctx.seed_meta or {}).get(data)
            stride = parent_meta.get("record_stride") if parent_meta else None
            tree = self._tree_mutator.parse(bytes(buf), chunk_size=stride)

            # Incrementally harvest newly-added corpus entries into the
            # shared subtree population (subtree-population crossover, after
            # GRIIN (ASE '23) / Grammarinator x AFL++) instead of reparsing
            # the whole corpus on every call.
            corpus = self.ctx.corpus
            next_idx = self._subtree_pop_next_idx
            scanned = getattr(self, "_subtree_pop_scanned", [])
            # No growth (the common case): compare in place, no slice copy.
            prefix = corpus if len(corpus) == next_idx else corpus[:next_idx]
            if prefix != scanned:
                # Replaced (trim swaps f.corpus[idx] in place), shrunk or
                # reordered: old donors may be gone. List != is C-speed and
                # identity-first, so an untouched prefix costs one pass.
                self._subtree_population = SubtreePopulation()
                next_idx, scanned = 0, []
            fresh = corpus[next_idx:]
            for seed in fresh:
                donor_tree = self._tree_mutator.parse(bytes(seed))
                self._subtree_population.add(donor_tree, rng=rng)
            scanned.extend(fresh)
            self._subtree_pop_next_idx = len(corpus)
            self._subtree_pop_scanned = scanned

            return bytearray(
                self._tree_mutator.mutate_tree(
                    tree, max_len=self.ctx.max_len, rng=rng, population=self._subtree_population
                )[: self.ctx.max_len]
            )

    def _op_versifier_generate(self, buf, _byte_idx, _data):
        """Generate text-like input by learning structure from the corpus.

        Ported from go-fuzz versifier: tokenizes corpus inputs into
        whitespace/alphanum/numeric/control/bracket/kv/list/line nodes,
        then generates structurally similar text from the learned grammar.
        """
        if not buf or not self.ctx.corpus:
            return None
        verse = getattr(self, "_versifier_verse", None)
        if verse is None or getattr(self, "_versifier_corpus_len", 0) != len(self.ctx.corpus):
            verse = self._newest_verse()
        if verse is None:
            return None
        result = verse.Rhyme()
        if not result:
            return None
        return bytearray(result[: self.ctx.max_len])

    def _newest_verse(self):
        """Verse of the newest texty corpus seed, reusing the cached one.

        The walk stops at the seed the cached verse came from (still the
        newest texty one), so binary admissions cost a C byte count each
        instead of a re-tokenize of the same text seed.
        """
        from fuzzer_tool.core.mutations import generic

        corpus = self.ctx.corpus
        src = getattr(self, "_versifier_src", None)
        verse, found = None, None
        for raw in reversed(corpus):
            if raw is src:
                verse, found = self._versifier_verse, raw
                break
            if not generic._is_texty(raw):
                continue
            verse = generic._build_verse(raw, self.ctx._rng)
            if verse is not None:
                found = raw
                break

        self._versifier_verse = verse
        self._versifier_src = found
        self._versifier_corpus_len = len(corpus)
        return verse

    def _op_png_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.png import PngChunkMutator, parse_png_chunks

        if not hasattr(self, "_png_mutator"):
            self._png_mutator = PngChunkMutator()
        # Set WFC mode from fuzzer state
        self._png_mutator.use_wfc = self.ctx.wfc_enabled
        rng = self.ctx._rng
        if parse_png_chunks(bytes(buf)):
            mutated = self._png_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._png_mutator._generate_random_png(self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_jpeg_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.jpeg import JpegMutator, parse_jpeg_markers

        if not hasattr(self, "_jpeg_mutator"):
            self._jpeg_mutator = JpegMutator()
        self._jpeg_mutator.use_wfc = self.ctx.wfc_enabled
        rng = self.ctx._rng
        if parse_jpeg_markers(bytes(buf)):
            mutated = self._jpeg_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._jpeg_mutator._generate_random_jpeg(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_jpeg_crc_fix(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations.jpeg import (
            STANDALONE_MARKERS,
            parse_jpeg_markers,
            serialize_jpeg_markers,
        )

        if buf:
            markers = parse_jpeg_markers(bytes(buf))
            if markers and len(markers) > 2:
                candidates = [
                    i
                    for i, m in enumerate(markers)
                    if m.marker not in STANDALONE_MARKERS and len(m.data) > 0
                ]
                if candidates:
                    idx = rng.choice(candidates)
                    marker = markers[idx]
                    data = bytearray(marker.data)
                    for _ in range(rng.randint(1, min(4, len(data)))):
                        data[rng.randint(0, len(data) - 1)] ^= 1 << rng.randint(0, 7)
                    marker.data = bytes(data)
                    return bytearray(serialize_jpeg_markers(markers)[: self.ctx.max_len])

    def _op_gzip_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.gzip import GzipMutator, parse_gzip

        if not hasattr(self, "_gzip_mutator"):
            self._gzip_mutator = GzipMutator()
        rng = self.ctx._rng
        if parse_gzip(bytes(buf)):
            mutated = self._gzip_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._gzip_mutator._generate_random_gzip(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_bmp_chunk_mutate(self, buf, _byte_idx, data):
        from fuzzer_tool.core.mutations.bmp import BmpMutator, parse_bmp

        if not hasattr(self, "_bmp_mutator"):
            self._bmp_mutator = BmpMutator()
        self._bmp_mutator.use_wfc = self.ctx.wfc_enabled
        parent_meta = self.ctx.seed_meta.get(data)
        stride = parent_meta.get("record_stride") if parent_meta else None
        self._bmp_mutator.tile_bytes = stride
        rng = self.ctx._rng
        if parse_bmp(bytes(buf)):
            mutated = self._bmp_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._bmp_mutator._generate_random_bmp(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_zlib_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.zlib import ZlibMutator, parse_zlib

        if not hasattr(self, "_zlib_mutator"):
            self._zlib_mutator = ZlibMutator()
        rng = self.ctx._rng
        if parse_zlib(bytes(buf)):
            mutated = self._zlib_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._zlib_mutator._generate_random_zlib(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_format_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.magic_lock import format_lock_havoc

        rng = self.ctx._rng
        if buf:
            result = format_lock_havoc(bytes(buf), self.ctx.max_len, rng=rng)
            if result is not None:
                return bytearray(result[: self.ctx.max_len])

    def _op_pgs_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.pgs import PgsMutator, parse_pgs_segments

        if not hasattr(self, "_pgs_mutator"):
            self._pgs_mutator = PgsMutator()
        rng = self.ctx._rng
        if parse_pgs_segments(bytes(buf)):
            mutated = self._pgs_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._pgs_mutator._generate_random_pgs(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_isobmff_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.isobmff import IsobmffMutator, parse_boxes

        if not hasattr(self, "_isobmff_mutator"):
            self._isobmff_mutator = IsobmffMutator()
        rng = self.ctx._rng
        if parse_boxes(bytes(buf)):
            mutated = self._isobmff_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._isobmff_mutator._generate_random_isobmff(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_nal_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.nal import NalMutator, parse_nal_units

        if not hasattr(self, "_nal_mutator"):
            self._nal_mutator = NalMutator()
        rng = self.ctx._rng
        if parse_nal_units(bytes(buf)):
            mutated = self._nal_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._nal_mutator._generate_random_nal_stream(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_mpegts_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.mpegts import MpegtsMutator, parse_ts_packets

        if not hasattr(self, "_mpegts_mutator"):
            self._mpegts_mutator = MpegtsMutator()
        rng = self.ctx._rng
        if parse_ts_packets(bytes(buf)):
            mutated = self._mpegts_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._mpegts_mutator._generate_random_ts(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_mpegps_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.mpegps import MpegpsMutator

        if not hasattr(self, "_mpegps_mutator"):
            self._mpegps_mutator = MpegpsMutator()
        # mutate() generates a fresh stream when no pack header parses.
        mutated = self._mpegps_mutator.mutate(
            bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng
        )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_adts_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.adts import AdtsMutator

        if not hasattr(self, "_adts_mutator"):
            self._adts_mutator = AdtsMutator()
        # mutate() skips a leading ID3v2 tag and generates when no frame parses.
        mutated = self._adts_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_mp3_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.mp3 import Mp3Mutator

        if not hasattr(self, "_mp3_mutator"):
            self._mp3_mutator = Mp3Mutator()
        # mutate() skips a leading ID3v2 tag and generates when no frame parses.
        mutated = self._mp3_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_ogg_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ogg import OggMutator, parse_ogg_pages

        if not hasattr(self, "_ogg_mutator"):
            self._ogg_mutator = OggMutator()
        rng = self.ctx._rng
        if parse_ogg_pages(bytes(buf)):
            mutated = self._ogg_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._ogg_mutator._generate_random_ogg(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_flv_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.flv import FlvMutator, parse_flv

        if not hasattr(self, "_flv_mutator"):
            self._flv_mutator = FlvMutator()
        rng = self.ctx._rng
        if parse_flv(bytes(buf)):
            mutated = self._flv_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._flv_mutator._generate_random_flv(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_asf_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.asf import AsfMutator, parse_asf_objects

        if not hasattr(self, "_asf_mutator"):
            self._asf_mutator = AsfMutator()
        rng = self.ctx._rng
        if parse_asf_objects(bytes(buf)):
            mutated = self._asf_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._asf_mutator._generate_random_asf(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_riff_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.riff import RiffMutator, parse_riff_chunks

        if not hasattr(self, "_riff_mutator"):
            self._riff_mutator = RiffMutator()
        rng = self.ctx._rng
        if parse_riff_chunks(bytes(buf)):
            mutated = self._riff_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._riff_mutator._generate_random_riff(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_avif_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.avif import AvifMutator, parse_avif

        if not hasattr(self, "_avif_mutator"):
            self._avif_mutator = AvifMutator()
        rng = self.ctx._rng
        if parse_avif(bytes(buf)):
            mutated = self._avif_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._avif_mutator._generate_random_avif(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_sqlite_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.sqlite import SqliteMutator, parse_sqlite

        if not hasattr(self, "_sqlite_mutator"):
            self._sqlite_mutator = SqliteMutator()
        rng = self.ctx._rng
        if parse_sqlite(bytes(buf)):
            mutated = self._sqlite_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._sqlite_mutator._generate_random_sqlite(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_protobuf_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.protobuf import ProtobufMutator, parse_protobuf

        if not hasattr(self, "_protobuf_mutator"):
            self._protobuf_mutator = ProtobufMutator()
        rng = self.ctx._rng
        if parse_protobuf(bytes(buf)):
            mutated = self._protobuf_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._protobuf_mutator._generate_random_protobuf(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_rlp_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.rlp import RlpMutator, parse_rlp

        if not hasattr(self, "_rlp_mutator"):
            self._rlp_mutator = RlpMutator()
        rng = self.ctx._rng
        if parse_rlp(bytes(buf)):
            mutated = self._rlp_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._rlp_mutator._generate_random_rlp(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_gif_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.gif import GifMutator, parse_gif

        if not hasattr(self, "_gif_mutator"):
            self._gif_mutator = GifMutator()
        rng = self.ctx._rng
        if parse_gif(bytes(buf)):
            mutated = self._gif_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._gif_mutator._generate_random_gif(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_webp_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.webp import WebpMutator, parse_webp

        if not hasattr(self, "_webp_mutator"):
            self._webp_mutator = WebpMutator()
        rng = self.ctx._rng
        if parse_webp(bytes(buf)):
            mutated = self._webp_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._webp_mutator._generate_random_webp(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_webm_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.webm import WebmMutator, parse_webm

        if not hasattr(self, "_webm_mutator"):
            self._webm_mutator = WebmMutator()
        rng = self.ctx._rng
        if parse_webm(bytes(buf)):
            mutated = self._webm_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._webm_mutator._generate_random_webm(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_zip_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.zip import ZipMutator, parse_zip

        if not hasattr(self, "_zip_mutator"):
            self._zip_mutator = ZipMutator()
        rng = self.ctx._rng
        if parse_zip(bytes(buf)):
            mutated = self._zip_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._zip_mutator._generate_random_zip(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_magicyuv_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.magicyuv import MagicYUVMutator, parse_avi_chunks

        if not hasattr(self, "_magicyuv_mutator"):
            self._magicyuv_mutator = MagicYUVMutator()
        rng = self.ctx._rng
        if parse_avi_chunks(bytes(buf)):
            mutated = self._magicyuv_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._magicyuv_mutator._generate_random_magicyuv(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_jpeg2000_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.jpeg2000 import Jpeg2000Mutator, parse_jpeg2000

        if not hasattr(self, "_jpeg2000_mutator"):
            self._jpeg2000_mutator = Jpeg2000Mutator()
        rng = self.ctx._rng
        if parse_jpeg2000(bytes(buf)):
            mutated = self._jpeg2000_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._jpeg2000_mutator._generate_random_jpeg2000(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_av1_rtp_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.av1_rtp import Av1RtpMutator, parse_av1

        if not hasattr(self, "_av1_rtp_mutator"):
            self._av1_rtp_mutator = Av1RtpMutator()
        rng = self.ctx._rng
        if parse_av1(bytes(buf)):
            mutated = self._av1_rtp_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._av1_rtp_mutator._generate_random_av1(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_rasc_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.rasc import RascMutator, parse_rasc

        if not hasattr(self, "_rasc_mutator"):
            self._rasc_mutator = RascMutator()
        rng = self.ctx._rng
        if parse_rasc(bytes(buf)):
            mutated = self._rasc_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._rasc_mutator._generate_random_rasc(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_ffconcat_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ffconcat import FfconcatMutator, parse_ffconcat

        if not hasattr(self, "_ffconcat_mutator"):
            self._ffconcat_mutator = FfconcatMutator()
        rng = self.ctx._rng
        if parse_ffconcat(bytes(buf)):
            mutated = self._ffconcat_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._ffconcat_mutator._generate_random_ffconcat(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_exif_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.exif import ExifMutator

        if not hasattr(self, "_exif_mutator"):
            self._exif_mutator = ExifMutator()
        mutated = self._exif_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=self.ctx._rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_tiff_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.tiff import TiffMutator, parse_tiff

        if not hasattr(self, "_tiff_mutator"):
            self._tiff_mutator = TiffMutator()
        rng = self.ctx._rng
        if parse_tiff(bytes(buf)):
            mutated = self._tiff_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._tiff_mutator._generate_random_tiff(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_dvbsub_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.dvbsub import DvbsubMutator, parse_dvbsub

        if not hasattr(self, "_dvbsub_mutator"):
            self._dvbsub_mutator = DvbsubMutator()
        rng = self.ctx._rng
        if parse_dvbsub(bytes(buf)):
            mutated = self._dvbsub_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._dvbsub_mutator._generate_random_dvbsub(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_cfhd_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.cfhd import CfhdMutator, parse_cfhd

        if not hasattr(self, "_cfhd_mutator"):
            self._cfhd_mutator = CfhdMutator()
        rng = self.ctx._rng
        if parse_cfhd(bytes(buf)):
            mutated = self._cfhd_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._cfhd_mutator._generate_random_cfhd(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_shorten_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.shorten import ShnMutator, parse_shorten

        if not hasattr(self, "_shorten_mutator"):
            self._shorten_mutator = ShnMutator()
        rng = self.ctx._rng
        if parse_shorten(bytes(buf)):
            mutated = self._shorten_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._shorten_mutator._generate_random_shn(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_flac_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.flac import FlacMutator, parse_flac

        if not hasattr(self, "_flac_mutator"):
            self._flac_mutator = FlacMutator()
        rng = self.ctx._rng
        if parse_flac(bytes(buf)):
            mutated = self._flac_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._flac_mutator._generate_random_flac(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_lz4_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.lz4 import Lz4Mutator, parse_lz4

        if not hasattr(self, "_lz4_mutator"):
            self._lz4_mutator = Lz4Mutator()
        rng = self.ctx._rng
        if parse_lz4(bytes(buf)):
            mutated = self._lz4_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._lz4_mutator._generate_random_lz4(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_base64_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.base64 import Base64Mutator, parse_base64

        if not hasattr(self, "_base64_mutator"):
            self._base64_mutator = Base64Mutator()
        rng = self.ctx._rng
        if parse_base64(bytes(buf)):
            mutated = self._base64_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._base64_mutator._generate_random_base64(
                max_len=self.ctx.max_len, rng=rng
            )
        return bytearray(mutated[: self.ctx.max_len])

    def _op_rar_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.rar import RarMutator, parse_rar

        if not hasattr(self, "_rar_mutator"):
            self._rar_mutator = RarMutator()
        rng = self.ctx._rng
        if parse_rar(bytes(buf)):
            mutated = self._rar_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._rar_mutator._generate_random_rar(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_x86_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.x86 import X86Mutator, _decode_insns

        if not hasattr(self, "_x86_mutator"):
            self._x86_mutator = X86Mutator()
        rng = self.ctx._rng
        if _decode_insns(bytes(buf)):
            mutated = self._x86_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._x86_mutator._generate_random_x86(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_arm_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.arm import ArmMutator, parse_arm

        if not hasattr(self, "_arm_mutator"):
            self._arm_mutator = ArmMutator()
        rng = self.ctx._rng
        if parse_arm(bytes(buf)):
            mutated = self._arm_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        else:
            mutated = self._arm_mutator._generate_random_arm(max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_tlv_nest_mutate(self, buf, byte_idx, data):
        """Mutate a nested TLV value and fix every enclosing length.

        ``tlv_mutate`` writes boundary constants into candidate length
        fields, which breaks the frame and stops the parser at the outermost
        container. This edits a value and re-derives the length of every
        frame enclosing it, so the input stays well-formed several levels
        down and the mutated leaf is actually reached.
        """
        from fuzzer_tool.core.structural_constraints import (
            parse_tlv,
            resize_tlv_value,
        )

        rng = self.ctx._rng
        raw = bytes(buf)
        for tag_w, len_w, big in ((1, 2, True), (2, 2, True), (1, 4, True), (1, 2, False)):
            roots = parse_tlv(raw, tag_width=tag_w, length_width=len_w, big_endian=big)
            if not roots:
                continue
            nodes = [n for root in roots for n in root.walk()]
            if not nodes:
                continue
            target = nodes[rng.randint(0, len(nodes) - 1)]
            old = raw[target.value_start : target.value_end]
            if target.children and old:
                # Container: perturb bytes without changing the frame size.
                payload = bytearray(old)
                payload[rng.randint(0, len(payload) - 1)] ^= 1 << rng.randint(0, 7)
                payload = bytes(payload)
            else:
                delta = rng.choice((-8, -1, 0, 1, 8, 64))
                size = max(0, min(len(old) + delta, self.ctx.max_len // 2))
                payload = (old + rng.randbytes(size))[:size]
            out = resize_tlv_value(
                raw, target, payload, tag_width=tag_w, length_width=len_w, big_endian=big
            )
            if out:
                return bytearray(out[: self.ctx.max_len])
        return self._op_declined("tlv_nest_mutate", buf)

    def _op_tlv_reshape(self, buf, _byte_idx, _data):
        """Regroup sibling TLV frames into a uniform random nesting tree."""
        from fuzzer_tool.core.mutations.tlv_reshape import tlv_reshape

        out = tlv_reshape(bytes(buf), rng=self.ctx._rng)
        if out is None:
            return self._op_declined("tlv_reshape", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_seq_mutate(self, buf, _byte_idx, data):
        """Reorder, duplicate, drop or splice whole messages (length-framed or delimited)."""
        from fuzzer_tool.core.mutations.seq_mutate import seq_mutate

        rng = self.ctx._rng
        others = [c for c in self.ctx.corpus if c is not data]
        donor = self._donor(data, others, rng) if others else None
        out = seq_mutate(bytes(buf), rng, self.ctx.max_len, donor)
        if out is None:
            return self._op_declined("seq_mutate", buf)
        return bytearray(out)

    def _op_seq_rule(self, buf, _byte_idx, data):
        """Conditional mutation: when message k has field F=v, mutate G in message k+1.

        Simple byte-position implementation: pick random message k, check if
        byte at cond_pos equals cond_val, if so set byte at mut_pos in message k+1
        to mut_val. This is a minimal DSL over split_msgs boundaries.
        """
        from fuzzer_tool.core.mutations.seq_mutate import _delim_of, split_msgs

        rng = self.ctx._rng
        msgs = split_msgs(data)
        if not msgs or len(msgs) < 2:
            return self._op_declined("seq_rule", buf)

        # Pick random message k (not the last one, since we need k+1)
        k = rng.randint(0, len(msgs) - 2)
        msg_k = msgs[k]
        msg_k1 = msgs[k + 1]

        # Condition: byte at cond_pos == cond_val (random positions/values)
        cond_pos = rng.randint(0, max(0, len(msg_k) - 1))
        cond_val = rng.randint(0, 255)
        if msg_k[cond_pos] != cond_val:
            return self._op_declined("seq_rule", buf)

        # Mutation: set byte at mut_pos in msg_k1 to mut_val
        mut_pos = rng.randint(0, max(0, len(msg_k1) - 1))
        mut_val = rng.randint(0, 255)

        # Create mutated messages
        new_msgs = list(msgs)
        new_msg_k1 = bytearray(msg_k1)
        new_msg_k1[mut_pos] = mut_val
        new_msgs[k + 1] = bytes(new_msg_k1)

        # Rejoin with delimiter
        delim = _delim_of(msgs)
        blob = b"".join(new_msgs)
        if blob.endswith(delim):
            blob = blob[: -len(delim)]
        if blob == data or len(blob) > self.ctx.max_len:
            return self._op_declined("seq_rule", buf)
        return bytearray(blob)

    def _der_mutate(self, op: str, method: str, buf, byte_idx, data):
        """Shared driver for the BER/DER operators (png-handler pattern)."""
        from fuzzer_tool.core.mutations.der import DerMutator, parse_der

        if not hasattr(self, "_der_mutator"):
            self._der_mutator = DerMutator()
        rng = self.ctx._rng
        raw = bytes(buf)
        if parse_der(raw) is None:
            # Not DER yet (bootstrap): grow a random DER-shaped input so the
            # magic-byte sniffer can latch the format on a garbage corpus.
            mutated = self._der_mutator._generate_random_der(self.ctx.max_len, rng=rng)
        else:
            mutated = getattr(self._der_mutator, method)(raw, max_len=self.ctx.max_len, rng=rng)
        if mutated is None:
            return self._op_declined(op, buf)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_der_len_mutate(self, buf, byte_idx, data):
        """Mutate a BER/DER TLV length field (form flips, shrink/grow, indefinite)."""
        return self._der_mutate("der_len_mutate", "mutate_length", buf, byte_idx, data)

    def _op_der_tag_mutate(self, buf, byte_idx, data):
        """Mutate a BER/DER TLV tag byte (class, constructed, number)."""
        return self._der_mutate("der_tag_mutate", "mutate_tag", buf, byte_idx, data)

    def _op_der_tlv_reorder(self, buf, byte_idx, data):
        """Reorder/duplicate/remove siblings inside a constructed value."""
        return self._der_mutate("der_tlv_reorder", "reorder_children", buf, byte_idx, data)

    def _op_der_tlv_insert(self, buf, byte_idx, data):
        """Insert a fresh or truncated TLV into a constructed value."""
        return self._der_mutate("der_tlv_insert", "insert_tlv", buf, byte_idx, data)

    def _op_length_offset_goal(self, buf, byte_idx, data):
        """Write a solved offset/size pair into a candidate length field.

        The existing TLV and ELF operators write boundary constants and hit
        the wraparound branch only by luck. These pairs satisfy the arithmetic
        condition by construction — a sum that wraps while the offset alone
        still passes a naive bounds check, for instance.
        """
        from fuzzer_tool.core.structural_constraints import GOALS, solve_length_offset

        rng = self.ctx._rng
        out = bytearray(buf)
        width = rng.choice((2, 4, 8))
        if len(out) < width * 2 + 1:
            return self._op_declined("length_offset_goal", buf)

        goal = GOALS[rng.randint(0, len(GOALS) - 1)]
        solved = solve_length_offset(goal, width, len(out), rng=rng)
        if solved is None:
            return self._op_declined("length_offset_goal", buf)
        offset_value, size_value = solved

        pos = rng.randint(0, len(out) - width * 2)
        big = rng.randint(0, 1) == 1
        order = "big" if big else "little"
        out[pos : pos + width] = offset_value.to_bytes(width, order)
        out[pos + width : pos + width * 2] = size_value.to_bytes(width, order)
        return out[: self.ctx.max_len]

    def _op_field_repair(self, buf, byte_idx, data):
        """Restore every derived field so they all hold simultaneously.

        The existing fixups repair one field in isolation, so a mutation
        touching coupled fields (a length inside a checksummed span, say)
        leaves at least one wrong and the target rejects the input before
        reaching the parser logic being fuzzed. This repairs them in
        dependency order.

        Applied after a havoc pass, so the operator both mutates and
        re-establishes structural validity — repairing an already-valid
        input would be a no-op execution.
        """
        from fuzzer_tool.core.field_constraints import png_fields, repair

        mutated = self._op_havoc(buf, byte_idx, data)
        if mutated is None:
            mutated = buf
        raw = bytes(mutated)
        fields = png_fields(raw)
        if not fields:
            return mutated
        fixed = repair(fields, raw)
        if fixed is None:
            return mutated
        return bytearray(fixed[: self.ctx.max_len])

    def _op_path_negate(self, buf, byte_idx, data):
        """Solve for an input that flips a recorded branch predicate.

        Unlike ``redqueen_xform``, which substitutes an operand that was
        already observed, this asserts the *negated* comparison over
        symbolic input bytes and lets z3 search — so it can reach the
        sibling branch of a comparison the corpus has never satisfied.

        Falls back to havoc when z3 is absent, no branch maps to an input
        offset, or the constraint is unsatisfiable; returning the buffer
        unchanged would waste the execution.
        """
        from fuzzer_tool.core.path_constraints import records_from_collector

        cmplog = self.ctx.cmplog
        solver = self.ctx.path_solver
        # _path_solver is None unless --path-negation was passed (or z3 is
        # missing). Respect that rather than constructing a private solver:
        # the flag is the single control, and the fuzzer's instance carries
        # the shared frontier so the two call sites do not re-solve the same
        # branch independently.
        if cmplog is None or solver is None:
            return self._op_declined("path_negate", buf)

        records = records_from_collector(cmplog)
        if not records:
            return self._op_declined("path_negate", buf)

        solved = solver.solve_first(records, bytes(buf))
        if solved is None:
            return self._op_declined("path_negate", buf)
        return bytearray(solved[: self.ctx.max_len])

    def _op_elf_chunk_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.elf import ElfMutator

        if not hasattr(self, "_elf_mutator"):
            self._elf_mutator = ElfMutator()
        rng = self.ctx._rng
        mutated = self._elf_mutator.mutate(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        return bytearray(mutated[: self.ctx.max_len])

    def _op_recompress_zlib(self, buf, byte_idx, data):
        """Inflate, mutate the plaintext, re-deflate as a valid zlib stream.

        Falls back to havoc when the input is not an inflatable stream: the
        registry's bootstrap trickle can offer this operator before any real
        compressed input has been seen, and emitting the buffer unchanged
        would waste the execution.
        """
        from fuzzer_tool.core.mutations.recompress import recompress_zlib

        rng = self.ctx._rng
        out = recompress_zlib(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        if out is None:
            return self._op_declined("recompress_zlib", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_recompress_gzip(self, buf, byte_idx, data):
        """Inflate, mutate the plaintext, re-deflate as a valid gzip member."""
        from fuzzer_tool.core.mutations.recompress import recompress_gzip

        rng = self.ctx._rng
        out = recompress_gzip(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        if out is None:
            return self._op_declined("recompress_gzip", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_recompress_lz4(self, buf, _byte_idx, _data):
        """Decode an LZ4 frame, mutate the content, re-encode with valid checksums."""
        from fuzzer_tool.core.mutations.recompress import recompress_lz4  # noqa: PLC0415

        out = recompress_lz4(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("recompress_lz4", out, buf)

    def _op_recompress_png_idat(self, buf, _byte_idx, _data):
        """Inflate PNG IDAT, mutate scanlines, re-deflate with fresh Adler/CRC."""
        from fuzzer_tool.core.mutations.recompress import recompress_idat  # noqa: PLC0415

        out = recompress_idat(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("recompress_png_idat", out, buf)

    def _op_g711_mutate(self, buf, _byte_idx, _data):
        """Decode A-law/µ-law samples, mutate in the linear domain, re-encode."""
        from fuzzer_tool.core.mutations.g711 import mutate_g711  # noqa: PLC0415

        out = mutate_g711(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("g711_mutate", out, buf)

    def _op_ivf_chunk_mutate(self, buf, _byte_idx, _data):
        """IVF header fields (fourcc, dims, time base), frame size/pts, frame order."""
        from fuzzer_tool.core.mutations.ivf import mutate_ivf  # noqa: PLC0415

        out = mutate_ivf(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ivf_chunk_mutate", out, buf)

    def _op_ac3_frame_mutate(self, buf, _byte_idx, _data):
        """AC-3/E-AC-3 header fields or payload bits, CRC repaired; frame order."""
        from fuzzer_tool.core.mutations.ac3 import mutate_ac3  # noqa: PLC0415

        out = mutate_ac3(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ac3_frame_mutate", out, buf)

    def _op_dca_frame_mutate(self, buf, _byte_idx, _data):
        """DTS core header fields (NBLKS, FSIZE, AMODE, ...); frame order."""
        from fuzzer_tool.core.mutations.dca import mutate_dca  # noqa: PLC0415

        out = mutate_dca(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("dca_frame_mutate", out, buf)

    def _op_vorbis_hdr_mutate(self, buf, _byte_idx, _data):
        """Vorbis identification / comment / setup header fields."""
        from fuzzer_tool.core.mutations.vorbis import mutate_vorbis  # noqa: PLC0415

        out = mutate_vorbis(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("vorbis_hdr_mutate", out, buf)

    def _op_opus_toc_mutate(self, buf, _byte_idx, _data):
        """Opus TOC byte, frame-count, and VBR length coding (RFC 6716)."""
        from fuzzer_tool.core.mutations.opus import mutate_opus  # noqa: PLC0415

        out = mutate_opus(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("opus_toc_mutate", out, buf)

    def _op_vpx_frame_mutate(self, buf, _byte_idx, _data):
        """VP8/VP9 frame header fields (keyframe, dims, profile); IVF-aware."""
        from fuzzer_tool.core.mutations.vpx import mutate_vpx  # noqa: PLC0415

        out = mutate_vpx(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("vpx_frame_mutate", out, buf)

    def _op_ape_frame_mutate(self, buf, _byte_idx, _data):
        """Monkey's Audio descriptor fields and seek-table length."""
        from fuzzer_tool.core.mutations.ape import mutate_ape  # noqa: PLC0415

        out = mutate_ape(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ape_frame_mutate", out, buf)

    def _op_wavpack_blk_mutate(self, buf, _byte_idx, _data):
        """WavPack wvpk block header and metadata sub-block fields."""
        from fuzzer_tool.core.mutations.wavpack import mutate_wavpack  # noqa: PLC0415

        out = mutate_wavpack(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("wavpack_blk_mutate", out, buf)

    def _op_h264_ps_mutate(self, buf, _byte_idx, _data):
        """Rewrite one exp-Golomb-aware H.264 SPS/PPS field (Annex B)."""
        from fuzzer_tool.core.mutations.h264_ps import mutate_h264_ps  # noqa: PLC0415

        out = mutate_h264_ps(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("h264_ps_mutate", out, buf)

    def _op_h264_slice_mutate(self, buf, _byte_idx, _data):
        """Make one syntax-consistent H.264 slice-header edit (Annex B)."""
        from fuzzer_tool.core.mutations.h264_slice import mutate_h264_slice  # noqa: PLC0415

        out = mutate_h264_slice(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("h264_slice_mutate", out, buf)

    def _op_hevc_ps_mutate(self, buf, _byte_idx, _data):
        """Rewrite one exp-Golomb-aware HEVC VPS/SPS/PPS field (Annex B)."""
        from fuzzer_tool.core.mutations.hevc_ps import mutate_hevc_ps  # noqa: PLC0415

        out = mutate_hevc_ps(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("hevc_ps_mutate", out, buf)

    def _op_hevc_tile_mutate(self, buf, _byte_idx, _data):
        """Rewrite one HEVC PPS tile-grid field (DXVA tile params, CVE-2026-125239)."""
        from fuzzer_tool.core.mutations.hevc_tiles import mutate_hevc_tiles  # noqa: PLC0415

        out = mutate_hevc_tiles(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("hevc_tile_mutate", out, buf)

    def _op_mkv_codec_cfg_mutate(self, buf, _byte_idx, _data):
        """Edit one Matroska track's codec config (matroskademux CVEs)."""
        from fuzzer_tool.core.mutations.mkv_codec_cfg import (  # noqa: PLC0415
            mutate_mkv_codec_cfg,
        )

        out = mutate_mkv_codec_cfg(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mkv_codec_cfg_mutate", out, buf)

    def _op_vobsub_idx_mutate(self, buf, _byte_idx, _data):
        """Edit one VobSub index entry (stream-table overflow, CVE-2026-64830)."""
        from fuzzer_tool.core.mutations.vobsub_idx import mutate_vobsub_idx  # noqa: PLC0415

        out = mutate_vobsub_idx(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("vobsub_idx_mutate", out, buf)

    def _op_flac_frame_mutate(self, buf, _byte_idx, _data):
        """FLAC frame header fields or subframe bits, CRC-8/CRC-16 repaired; frame order."""
        from fuzzer_tool.core.mutations.flac_frame import mutate_flac_frame  # noqa: PLC0415

        out = mutate_flac_frame(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("flac_frame_mutate", out, buf)

    def _op_mp4_codec_cfg_mutate(self, buf, _byte_idx, _data):
        """avcC/hvcC/esds fields, or an avcC SPS/PPS field with boxes resized."""
        from fuzzer_tool.core.mutations.mp4_codec_cfg import mutate_mp4_cfg  # noqa: PLC0415

        out = mutate_mp4_cfg(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mp4_codec_cfg_mutate", out, buf)

    def _op_mp4_stsd_mutate(self, buf, _byte_idx, _data):
        """stsd entry_count, sample-entry fields, entries and entry child boxes."""
        from fuzzer_tool.core.mutations.mp4_stsd import mutate_mp4_stsd  # noqa: PLC0415

        out = mutate_mp4_stsd(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mp4_stsd_mutate", out, buf)

    def _op_mp4_atom_mutate(self, buf, _byte_idx, _data):
        """Havoc one stsd/stts/tkhd/... atom payload; ancestors and stco resized."""
        from fuzzer_tool.core.mutations.mp4_atom import mutate_mp4_atom  # noqa: PLC0415

        out = mutate_mp4_atom(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mp4_atom_mutate", out, buf)

    def _op_mp4_atom_transplant(self, buf, _byte_idx, data):
        """Graft a same-type atom of a corpus donor into this file's ancestor tree."""
        from fuzzer_tool.core.mutations.mp4_atom import transplant_atom  # noqa: PLC0415

        others = [c for c in self.ctx.corpus if c is not data]
        if not others:
            return self._op_declined("mp4_atom_transplant", buf)

        rng = self.ctx._rng
        donor = bytes(self._donor(data, others, rng))
        out = transplant_atom(bytes(buf), donor, max_len=self._max_len(), rng=rng)
        return self._or_declined("mp4_atom_transplant", out, buf)

    def _op_mp4_box_grow(self, buf, _byte_idx, _data):
        """Add a missing required MP4 box (moov..stbl) with its required children."""
        from fuzzer_tool.core.mutations.mp4_grow import grow_mp4  # noqa: PLC0415

        out = grow_mp4(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mp4_box_grow", out, buf)

    def _op_mkv_elem_grow(self, buf, _byte_idx, _data):
        """Add a missing required Matroska element (Segment..Cues) with its children."""
        from fuzzer_tool.core.mutations.mkv_grow import grow_mkv  # noqa: PLC0415

        out = grow_mkv(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mkv_elem_grow", out, buf)

    def _op_mkv_ebml_mutate(self, buf, _byte_idx, _data):
        """EBML unknown sizes, CRC-32, Void, seek fields, Chapters/Tags/Attachments."""
        from fuzzer_tool.core.mutations.mkv_ebml import mutate_mkv_ebml  # noqa: PLC0415

        out = mutate_mkv_ebml(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mkv_ebml_mutate", out, buf)

    def _op_mov_atom_mutate(self, buf, _byte_idx, _data):
        """QuickTime cmov/rdrf/ctab/tmcd/chpl/wave/colr-style atoms added with resized ancestors."""
        from fuzzer_tool.core.mutations.mov import mutate_mov  # noqa: PLC0415

        out = mutate_mov(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("mov_atom_mutate", out, buf)

    def _op_jxl_mutate(self, buf, _byte_idx, _data):
        """JPEG XL container boxes (jxlp/jxll/jxli/brob) and SizeHeader bits."""
        from fuzzer_tool.core.mutations.jxl import mutate_jxl  # noqa: PLC0415

        out = mutate_jxl(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("jxl_mutate", out, buf)

    def _op_jp2_struct_mutate(self, buf, _byte_idx, _data):
        """JP2 header boxes, SOT tile-parts and rare marker segments."""
        from fuzzer_tool.core.mutations.jp2_struct import mutate_jp2_struct  # noqa: PLC0415

        out = mutate_jp2_struct(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("jp2_struct_mutate", out, buf)

    def _op_avi_chunk_grow(self, buf, _byte_idx, _data):
        """Add a missing required AVI chunk/LIST (hdrl..idx1) with its children."""
        from fuzzer_tool.core.mutations.avi_grow import grow_avi  # noqa: PLC0415

        out = grow_avi(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("avi_chunk_grow", out, buf)

    def _op_avi_field_mutate(self, buf, _byte_idx, _data):
        """One avih/strh/strf/indx/idx1 field inside the AVI LIST tree."""
        from fuzzer_tool.core.mutations.riff_fields import mutate_avi  # noqa: PLC0415

        out = mutate_avi(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("avi_field_mutate", out, buf)

    def _op_wav_field_mutate(self, buf, _byte_idx, _data):
        """One WAV magic/fmt/fact/ds64/data-size/cue field."""
        from fuzzer_tool.core.mutations.riff_fields import mutate_wav  # noqa: PLC0415

        out = mutate_wav(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("wav_field_mutate", out, buf)

    def _op_flv_field_mutate(self, buf, _byte_idx, _data):
        """One FLV header flag, audio/video tag-header or onMetaData AMF field."""
        from fuzzer_tool.core.mutations.flv_fields import mutate_flv_fields  # noqa: PLC0415

        out = mutate_flv_fields(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("flv_field_mutate", out, buf)

    def _op_aac_asc_mutate(self, buf, _byte_idx, _data):
        """One AAC AudioSpecificConfig field inside an MP4 esds."""
        from fuzzer_tool.core.mutations.aac_asc import mutate_aac_asc  # noqa: PLC0415

        out = mutate_aac_asc(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("aac_asc_mutate", out, buf)

    def _op_caf_chunk_mutate(self, buf, _byte_idx, _data):
        """CAF header/desc/pakt fields (pakt overflow), chunk size/type, chunk order."""
        from fuzzer_tool.core.mutations.caf import mutate_caf  # noqa: PLC0415

        out = mutate_caf(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("caf_chunk_mutate", out, buf)

    def _op_rpl_chunk_mutate(self, buf, _byte_idx, _data):
        """ARMovie header fields, catalog row offset/size edges, row order."""
        from fuzzer_tool.core.mutations.rpl import mutate_rpl  # noqa: PLC0415

        out = mutate_rpl(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("rpl_chunk_mutate", out, buf)

    # ── Token-level text formats (core/mutations/{json_struct,sql_text}) ──

    def _op_json_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.json_struct import json_mutate  # noqa: PLC0415

        out = json_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("json_mutate", out, buf)

    def _op_sql_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.sql_text import sql_mutate  # noqa: PLC0415

        out = sql_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("sql_mutate", out, buf)

    def _op_ecdsa_field_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.secp_fields import ecdsa_field_mutate  # noqa: PLC0415

        out = ecdsa_field_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("ecdsa_field_mutate", out, buf)

    def _op_mldsa_sig_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.mldsa_sig import mldsa_sig_mutate  # noqa: PLC0415

        out = mldsa_sig_mutate(bytes(buf), self.ctx._rng)
        return self._or_declined("mldsa_sig_mutate", out, buf)

    def _op_mlkem_key_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.mlkem import mlkem_key_mutate  # noqa: PLC0415

        out = mlkem_key_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("mlkem_key_mutate", out, buf)

    def _op_slhdsa_sig_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.slhdsa import slhdsa_sig_mutate  # noqa: PLC0415

        out = slhdsa_sig_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("slhdsa_sig_mutate", out, buf)

    def _op_fndsa_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fndsa import fndsa_mutate  # noqa: PLC0415

        out = fndsa_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("fndsa_mutate", out, buf)

    def _op_ecdsa_sig_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ecdsa import curves_for, ecdsa_sig_mutate  # noqa: PLC0415

        curves = curves_for(self.ctx.crypto_algos)
        out = ecdsa_sig_mutate(bytes(buf), self.ctx._rng, curves, self._max_len())
        return self._or_declined("ecdsa_sig_mutate", out, buf)

    def _op_ec_point_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ecdsa import curves_for, ec_point_mutate  # noqa: PLC0415

        out = ec_point_mutate(
            bytes(buf), self.ctx._rng, self._max_len(), curves_for(self.ctx.crypto_algos)
        )
        return self._or_declined("ec_point_mutate", out, buf)

    def _op_rsa_key_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.rsa import rsa_key_mutate  # noqa: PLC0415

        out = rsa_key_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("rsa_key_mutate", out, buf)

    def _op_rsa_pad_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.rsa import rsa_pad_mutate  # noqa: PLC0415

        out = rsa_pad_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("rsa_pad_mutate", out, buf)

    def _op_x509_field_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.x509_fields import x509_field_mutate  # noqa: PLC0415

        out = x509_field_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("x509_field_mutate", out, buf)

    def _op_ber_form_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ber_forms import ber_form_mutate  # noqa: PLC0415

        out = ber_form_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("ber_form_mutate", out, buf)

    def _op_cer_form_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.cer_forms import cer_form_mutate  # noqa: PLC0415

        out = cer_form_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("cer_form_mutate", out, buf)

    def _op_der_canon_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.der_canon import der_canon_mutate  # noqa: PLC0415

        out = der_canon_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("der_canon_mutate", out, buf)

    def _op_asn1_value_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.asn1_values import asn1_value_mutate  # noqa: PLC0415

        out = asn1_value_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("asn1_value_mutate", out, buf)

    def _op_per_len_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.per import per_len_mutate  # noqa: PLC0415

        out = per_len_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("per_len_mutate", out, buf)

    def _op_oid_sibling_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.oid_sibling import oid_sibling_mutate  # noqa: PLC0415

        out = oid_sibling_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("oid_sibling_mutate", out, buf)

    def _op_der_stream_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.der_stream import der_stream_mutate  # noqa: PLC0415

        out = der_stream_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("der_stream_mutate", out, buf)

    def _op_pem_armor_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.pem_armor import pem_armor_mutate  # noqa: PLC0415

        out = pem_armor_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("pem_armor_mutate", out, buf)

    def _op_ossl_conf_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ossl_conf import ossl_conf_mutate  # noqa: PLC0415

        out = ossl_conf_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("ossl_conf_mutate", out, buf)

    def _op_tls_record_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.tls_record import tls_record_mutate  # noqa: PLC0415

        out = tls_record_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("tls_record_mutate", out, buf)

    def _op_ossl_surface_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ossl_surface import ossl_surface_mutate  # noqa: PLC0415

        out = ossl_surface_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("ossl_surface_mutate", out, buf)

    def _op_tlul_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.tlul import tlul_mutate  # noqa: PLC0415

        out = tlul_mutate(bytes(buf), self.ctx._rng, self._max_len())
        return self._or_declined("tlul_mutate", out, buf)

    # ── Text-layer decoders (core/mutations/text_codec, tree_mutator) ──
    # byte_idx anchors the edit so the published mutation offset stays true.

    def _op_encoding_wrap(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.text_codec import encoding_wrap  # noqa: PLC0415

        out = encoding_wrap(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("encoding_wrap", out, buf)

    def _op_escape_mutate(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.text_codec import escape_mutate  # noqa: PLC0415

        out = escape_mutate(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("escape_mutate", out, buf)

    def _op_ascii_float(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.text_codec import ascii_float  # noqa: PLC0415

        out = ascii_float(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("ascii_float", out, buf)

    def _op_inet_forms(self, buf, byte_idx, _data):
        """Rewrite a dotted-quad IPv4 literal to another inet_aton(3) spelling."""
        from fuzzer_tool.core.mutations.inet_forms import inet_forms  # noqa: PLC0415

        out = inet_forms(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("inet_forms", out, buf)

    def _op_utf16_transcode(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.text_codec import utf16_transcode  # noqa: PLC0415

        out = utf16_transcode(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("utf16_transcode", out, buf)

    def _op_zigzag_encode(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.zigzag import zigzag_encode  # noqa: PLC0415

        out = zigzag_encode(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("zigzag_encode", out, buf)

    def _op_crc_forge(self, buf, byte_idx, data):
        from fuzzer_tool.core.crc_forge import crc_forge  # noqa: PLC0415

        pairs = self.ctx.cmplog_pairs or ()
        out = crc_forge(bytes(buf), bytes(data), byte_idx, pairs, self.ctx._rng)
        return self._or_declined("crc_forge", out, buf)

    def _op_line_code(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.line_code import line_code  # noqa: PLC0415

        out = line_code(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("line_code", out, buf)

    def _op_float16_edge(self, buf, byte_idx, _data):
        from fuzzer_tool.core.mutations.float16 import float16_edge  # noqa: PLC0415

        out = float16_edge(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("float16_edge", out, buf)

    def _op_nest_bomb(self, buf, byte_idx, _data):
        from fuzzer_tool.core.tree_mutator import nest_bomb  # noqa: PLC0415

        out = nest_bomb(bytes(buf), byte_idx, self.ctx._rng, self._max_len())
        return self._or_declined("nest_bomb", out, buf)

    def _max_len(self) -> int:
        """Output ceiling; an unset max_len means the engine-wide 64 KiB."""
        return self.ctx.max_len or 65536

    def _or_declined(self, op: str, out, buf):
        """Wrap a module result: None becomes a recorded decline."""
        if out is None:
            return self._op_declined(op, buf)
        return bytearray(out)

    def _op_deflate_struct_mutate(self, buf, byte_idx, data):
        """Mutate the DEFLATE bitstream's own structure inside a zlib/gzip
        container -- block headers, the dynamic-Huffman code tables, and
        back-reference (length, distance) pairs -- rather than the
        plaintext (``recompress_*``) or the raw compressed bytes
        (``*_chunk_mutate``). Falls back to havoc when the input isn't an
        invertible zlib/gzip+DEFLATE stream.
        """
        from fuzzer_tool.core.mutations.deflate_struct import mutate_deflate_structure

        rng = self.ctx._rng
        out = mutate_deflate_structure(bytes(buf), max_len=self.ctx.max_len, rng=rng)
        if out is None:
            return self._op_declined("deflate_struct_mutate", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_png_crc_fix(self, buf, _byte_idx, _data):
        rng = self.ctx._rng
        from fuzzer_tool.core.mutations.png import parse_png_chunks, serialize_png_chunks

        if buf:
            chunks = parse_png_chunks(bytes(buf))
            if chunks and len(chunks) > 1:
                candidates = [i for i, c in enumerate(chunks) if c.chunk_type != b"IEND"]
                if candidates:
                    idx = rng.choice(candidates)
                    chunk = chunks[idx]
                    if chunk.data:
                        data = bytearray(chunk.data)
                        for _ in range(rng.randint(1, min(4, len(data)))):
                            data[rng.randint(0, len(data) - 1)] ^= 1 << rng.randint(0, 7)
                        chunk.data = bytes(data)
                    else:
                        chunk.data = rng.randbytes(rng.randint(1, 32))
                    return bytearray(serialize_png_chunks(chunks)[: self.ctx.max_len])

    def _op_poly1305_fix(self, buf, _byte_idx, _data):
        """Mutate the message and rewrite a valid Poly1305 tag (--poly1305-key)."""
        from fuzzer_tool.core.mutations.poly1305_fix import poly1305_fix

        if self.f.poly1305_key is None:
            return self._op_declined("poly1305_fix", buf)
        out = poly1305_fix(
            bytes(buf),
            self.f.poly1305_key,
            self.ctx._rng,
            self.ctx.max_len,
            self.f.poly1305_tag_at,
        )
        if out is None:
            return self._op_declined("poly1305_fix", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_sha1_collide(self, buf, _byte_idx, _data):
        """Rewrite a window so the SHA-1 prefix still matches (--sha1-collide-bits)."""
        from fuzzer_tool.core.mutations.sha1_collide import sha1_collide

        bits = self.f.sha1_collide_bits
        if bits is None:
            return self._op_declined("sha1_collide", buf)
        out = sha1_collide(bytes(buf), bits, self.ctx._rng)
        if out is None:
            return self._op_declined("sha1_collide", buf)
        return bytearray(out)

    def _op_hash_len_ext(self, buf, _byte_idx, _data):
        """Append padding plus a suffix and extend H(key||msg) (--hlx-algo)."""
        from fuzzer_tool.core.mutations.hash_len_ext import hash_len_ext

        if self.f.hlx_algo is None:
            return self._op_declined("hash_len_ext", buf)
        out = hash_len_ext(
            bytes(buf),
            self.f.hlx_algo,
            self.f.hlx_key_len,
            self.ctx._rng,
            self.ctx.max_len,
            self.f.hlx_digest_at,
        )
        if out is None:
            return self._op_declined("hash_len_ext", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_reverse_hash(self, buf, _byte_idx, _data):
        """Solve one SHA-256 schedule word to hit a target round register (--rhx-target-word)."""
        from fuzzer_tool.core.mutations.reverse_hash import reverse_hash

        if self.f.rhx_target_word is None:
            return self._op_declined("reverse_hash", buf)
        out = reverse_hash(
            bytes(buf),
            self.f.rhx_round,
            self.f.rhx_target_word,
            self.f.rhx_digest_at,
        )
        if out is None:
            return self._op_declined("reverse_hash", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_rs_fix(self, buf, _byte_idx, _data):
        """Edit one Reed-Solomon block and re-encode, or inject symbol errors (--rs-nsym)."""
        from fuzzer_tool.core.mutations.rs_fix import rs_fix

        if self.f.rs_nsym is None:
            return self._op_declined("rs_fix", buf)
        out = rs_fix(
            bytes(buf),
            self.ctx._rng,
            self.f.rs_nsym,
            self.f.rs_block,
            self.f.rs_fcr,
            self.f.rs_poly,
        )
        if out is None:
            return self._op_declined("rs_fix", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_fat_field_mutate(self, buf, _byte_idx, _data):
        """One FAT BPB, FAT-chain, dirent/LFN or FSInfo edit."""
        from fuzzer_tool.core.mutations.fat import mutate_fat  # noqa: PLC0415

        out = mutate_fat(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("fat_field_mutate", out, buf)

    def _op_ntfs_record_mutate(self, buf, _byte_idx, _data):
        """One NTFS BPB, FILE/attribute/runlist or INDX edit, fixups re-applied."""
        from fuzzer_tool.core.mutations.ntfs import mutate_ntfs  # noqa: PLC0415

        out = mutate_ntfs(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ntfs_record_mutate", out, buf)

    def _op_ext2_field_mutate(self, buf, _byte_idx, _data):
        """One ext2 superblock, group descriptor, inode or dirent edit."""
        from fuzzer_tool.core.mutations.ext import mutate_ext2  # noqa: PLC0415

        out = mutate_ext2(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ext2_field_mutate", out, buf)

    def _op_ext4_field_mutate(self, buf, _byte_idx, _data):
        """One ext4 feature/extent/htree edit, metadata_csum repaired."""
        from fuzzer_tool.core.mutations.ext import mutate_ext4  # noqa: PLC0415

        out = mutate_ext4(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("ext4_field_mutate", out, buf)

    def _op_zfs_label_mutate(self, buf, _byte_idx, _data):
        """One ZFS uberblock/blkptr/nvlist edit, label checksum resealed."""
        from fuzzer_tool.core.mutations.zfs import mutate_zfs  # noqa: PLC0415

        out = mutate_zfs(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("zfs_label_mutate", out, buf)

    def _op_tcpip_packet_mutate(self, buf, _byte_idx, _data):
        """One IPv4/IPv6/TCP/UDP/ICMP header edit, checksums repaired."""
        from fuzzer_tool.core.mutations.tcpip import mutate_tcpip  # noqa: PLC0415

        out = mutate_tcpip(bytes(buf), max_len=self._max_len(), rng=self.ctx._rng)
        return self._or_declined("tcpip_packet_mutate", out, buf)

    def _op_ldpc_fix(self, buf, _byte_idx, _data):
        """Repair one LDPC codeword's parity or inject bit errors (--ldpc-alist)."""
        from fuzzer_tool.core.mutations.ldpc_fix import ldpc_fix  # noqa: PLC0415

        if self.f.ldpc_code is None:
            return self._op_declined("ldpc_fix", buf)
        out = ldpc_fix(bytes(buf), self.ctx._rng, self.f.ldpc_code)
        if out is None:
            return self._op_declined("ldpc_fix", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_turbo_fix(self, buf, _byte_idx, _data):
        """Repair one LTE turbo codeword or inject bit/tail errors (--turbo-k)."""
        from fuzzer_tool.core.mutations.turbo_fix import turbo_fix  # noqa: PLC0415

        if self.f.turbo_k is None:
            return self._op_declined("turbo_fix", buf)
        out = turbo_fix(bytes(buf), self.ctx._rng, self.f.turbo_k, *self.f.turbo_qpp)
        if out is None:
            return self._op_declined("turbo_fix", buf)
        return bytearray(out[: self.ctx.max_len])

    def _op_taint_boost(self, buf, _byte_idx, data):
        """Revizor boosting: redraw the seed's path-irrelevant bytes.

        The sibling should take the seed's path; what changes is the data
        flowing along it (indices, lengths, values), which is what a
        sanitizer catches without new edges. See ``colorization.boost``.
        """
        taints = self.f._cached_taints(data)
        if not (buf and taints):
            return
        from fuzzer_tool.core.colorization import boost  # noqa: PLC0415

        buf[:] = boost(bytes(buf), taints, self.ctx._rng)

    def _op_redqueen(self, buf, _byte_idx, data):
        rng = self.ctx._rng
        parent_meta = self.ctx.seed_meta.get(data)
        if not (buf and parent_meta):
            return
        matches = parent_meta.get("redqueen_matches", [])
        offsets = parent_meta.get("redqueen_offsets", [])
        if matches:
            _rq_replay_matches(buf, matches, rng)
        elif offsets and self.ctx.cmplog_tokens:
            _rq_splice_tokens(buf, offsets, self.ctx.cmplog_tokens, rng)
        elif offsets:
            for _ in range(rng.randint(1, min(4, len(offsets)))):
                off = rng.choice(offsets)
                if off < len(buf):
                    buf[off] ^= 0xFF

    def _op_redqueen_batch(self, buf, _byte_idx, data):
        parent_meta = self.ctx.seed_meta.get(data)
        matches = parent_meta.get("redqueen_matches") if parent_meta else None
        if buf and matches:
            _rq_replay_batch(buf, matches, self._rq_classes(matches), self.ctx._rng)

    def _rq_classes(self, matches) -> list[list[int]]:
        """``_rq_batch_classes``, cached per match list (~40 us at 50 matches).

        Redqueen only appends to a seed's list, so its length revalidates
        the entry; the entry holds the list, so its id is not reused.
        """
        hit = self._rq_batches.get(id(matches))
        if hit is not None and hit[0] is matches and hit[1] == len(matches):
            return hit[2]
        classes = _rq_batch_classes(matches)
        self._rq_batches[id(matches)] = (matches, len(matches), classes)
        return classes

    # ── Regularity operators (diehard/dieharder inverses) ──────────────
    # Each one delegates to a length-preserving construction in
    # core/mutations/structured.py; see that module for what statistic each
    # inverts and why the resulting shape is interesting to a parser.

    def _regularity(self, fn, buf):
        """Run a structured.py construction over *buf*.

        The constructions are length-preserving, so the ``max_len`` clamp is
        a formality here -- it is applied anyway to match every other
        buffer-returning handler, rather than relying on a property the
        module happens to have today. ``max_len`` 0 is uncapped.
        """
        return bytearray(fn(bytes(buf), rng=self.ctx._rng)[: self.ctx.max_len or None])

    def _regularity_windowed(self, fn, buf, data):
        """``_regularity`` for constructions that accept a ``window`` hint.

        With ``--pos-kadane`` on, ``WINDOW_P`` of calls hand the construction
        the parent's maximum-excess-gain run (``PositionKadaneScheduler.window``)
        instead of letting it draw a random region; the rest, and every call
        while the arm is off or has no run yet, stay random. Credit is unchanged:
        the round is still credited to the offset the mutation loop drew, not to
        the window.
        """
        window = None
        kadane = getattr(self.f, "_pos_kadane", None)
        if kadane is not None:
            from fuzzer_tool.core.schedulers.pos_kadane import WINDOW_P

            if self.ctx._rng.random() < WINDOW_P:
                window = kadane.window(data, len(buf))
        return bytearray(
            fn(bytes(buf), rng=self.ctx._rng, window=window)[: self.ctx.max_len or None]
        )

    def _op_gcd_worst_case(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import fibonacci_pairs

        return self._regularity(fibonacci_pairs, buf)

    def _op_monotone_fill(self, buf, _byte_idx, data):
        from fuzzer_tool.core.mutations.structured import monotone_fill

        return self._regularity_windowed(monotone_fill, buf, data)

    def _op_kmer_saturate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import de_bruijn_fill

        return self._regularity(de_bruijn_fill, buf)

    def _op_kmer_saturate_bits(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import kmer_saturate_bits

        return self._regularity(kmer_saturate_bits, buf)

    def _op_kmer_starve(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import kmer_starve

        return self._regularity(kmer_starve, buf)

    def _op_rank_deficient(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import rank_deficient

        return self._regularity(rank_deficient, buf)

    def _op_perm_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import perm_lock

        return self._regularity(perm_lock, buf)

    def _op_cycle_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import cycle_lock

        return self._regularity(cycle_lock, buf)

    def _op_lag_correlate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import lag_correlate

        return self._regularity(lag_correlate, buf)

    def _op_spectral_peak(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import spectral_peak

        return self._regularity(spectral_peak, buf)

    def _op_birthday_collide(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import birthday_collide

        return self._regularity(birthday_collide, buf)

    def _op_degenerate_geometry(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import degenerate_geometry

        return self._regularity(degenerate_geometry, buf)

    def _op_float_squeeze(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import float_squeeze

        return self._regularity(float_squeeze, buf)

    def _op_popcount_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import popcount_lock

        return self._regularity(popcount_lock, buf)

    def _op_lmn_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import lmn_lock

        return self._regularity(lmn_lock, buf)

    def _op_feistel_scramble(self, buf, _byte_idx, _data):
        # Not a diehard/dieharder inverse like its neighbours above; lives in
        # core/feistel.py rather than mutations/structured.py because it's a
        # keyed bijective transform, not a statistic-tail construction.
        from fuzzer_tool.core.feistel import feistel_scramble

        return self._regularity(feistel_scramble, buf)

    def _op_skipjack_scramble(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.skipjack import skipjack_scramble

        return self._regularity(skipjack_scramble, buf)

    def _op_mtf(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import mtf

        return self._regularity(mtf, buf)

    def _op_bwt(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import bwt

        return self._regularity(bwt, buf)

    def _op_rle(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import rle

        return self._regularity(rle, buf)

    def _op_delta_encode(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import delta_encode

        return self._regularity(delta_encode, buf)

    def _op_delta_sigma(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import delta_sigma

        return self._regularity(delta_sigma, buf)

    def _op_bitcast_float(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import bitcast_float

        return self._regularity(bitcast_float, buf)

    def _op_bitcast_int32(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import bitcast_int32

        return self._regularity(bitcast_int32, buf)

    def _op_size_field_overflow(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import size_field_overflow

        return self._regularity(size_field_overflow, buf)

    def _op_smallbin_size(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.heap_chunk import smallbin_size

        return self._regularity(smallbin_size, buf)

    def _op_chunk_overlap(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.heap_chunk import chunk_overlap

        return self._regularity(chunk_overlap, buf)

    def _op_bpe(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import bpe

        return self._regularity(bpe, buf)

    def _op_golomb(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import golomb

        return self._regularity(golomb, buf)

    def _op_naf_scalar_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.naf_scalar import naf_scalar_mutate

        return self._regularity(naf_scalar_mutate, buf)

    def _op_montgomery_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.montgomery import montgomery_mutate

        return self._regularity(montgomery_mutate, buf)

    def _op_montgomery_word_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.montgomery import montgomery_word_mutate

        return self._regularity(montgomery_word_mutate, buf)

    def _op_ntt_poly_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.ntt_poly import fields_for, ntt_poly_mutate

        # Detected ML-DSA / ML-KEM zetas narrow the draw to that field.
        fields = fields_for(self.ctx.crypto_algos)
        out = ntt_poly_mutate(bytes(buf), rng=self.ctx._rng, fields=fields)
        return bytearray(out[: self.ctx.max_len or None])

    def _op_prime_inject(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.prime_inject import prime_inject

        return self._regularity(prime_inject, buf)

    def _op_lsystem_expand(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.lsystem_expand import lsystem_expand

        return self._regularity(lsystem_expand, buf)

    def _op_lsystem_stochastic(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.lsystem_stochastic import lsystem_stochastic

        return self._regularity(lsystem_stochastic, buf)

    def _op_lsystem_ctx(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.lsystem_ctx import lsystem_ctx

        return self._regularity(lsystem_ctx, buf)

    def _op_endian_convert(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import endian_convert

        return self._regularity(endian_convert, buf)

    def _op_count_overflow(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import count_overflow

        return self._regularity(count_overflow, buf)

    def _op_zero_run_amplify(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import zero_run_amplify

        return self._regularity(zero_run_amplify, buf)

    def _op_zero_run_suppress(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import zero_run_suppress

        return self._regularity(zero_run_suppress, buf)

    def _op_type_promote(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import type_promote

        return self._regularity(type_promote, buf)

    def _op_length_miscalculate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import length_miscalculate

        return self._regularity(length_miscalculate, buf)

    def _op_elias_gamma(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import elias_gamma

        return self._regularity(elias_gamma, buf)

    def _op_elias_delta(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import elias_delta

        return self._regularity(elias_delta, buf)

    def _op_simd_shuffle(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import simd_shuffle

        return self._regularity(simd_shuffle, buf)

    def _op_bit_interleave(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import bit_interleave

        return self._regularity(bit_interleave, buf)

    def _op_gray_code(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import gray_code

        return self._regularity(gray_code, buf)

    def _op_swar_lane(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import swar_lane

        return self._regularity(swar_lane, buf)

    def _op_ascii_lone_high(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import ascii_lone_high

        return self._regularity(ascii_lone_high, buf)

    def _op_div_trap(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import div_trap

        return self._regularity(div_trap, buf)

    def _op_overflow_pair(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import overflow_pair

        return self._regularity(overflow_pair, buf)

    # ── FXT book (Arndt, Matters Computational) ──
    def _op_rational_pair(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import rational_pair

        return self._regularity(rational_pair, buf)

    def _op_sum_shift(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import sum_shift

        return self._regularity(sum_shift, buf)

    def _op_multiset_next(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import multiset_next

        return self._regularity(multiset_next, buf)

    def _op_haar_coef(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import haar_coef

        return self._regularity(haar_coef, buf)

    def _op_dct_coeff(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.dct_coeff import dct_coeff

        return self._regularity(dct_coeff, buf)

    def _op_revbin_permute(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import revbin_permute

        return self._regularity(revbin_permute, buf)

    def _op_hilbert_patch(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import hilbert_patch

        return self._regularity(hilbert_patch, buf)

    def _op_hadamard_oa(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import hadamard_oa

        return self._regularity(hadamard_oa, buf)

    def _op_fib_encode(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.fxt import fib_encode

        return self._regularity(fib_encode, buf)

    def _op_pairing_fn(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.pairing import pairing_fn

        return self._regularity(pairing_fn, buf)

    # ── Hacker's Delight rightmost-bit + Gosper same-popcount (2026-10-05) ──
    def _op_rightmost_clear(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import rightmost_clear

        return self._regularity(rightmost_clear, buf)

    def _op_rightmost_isolate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import rightmost_isolate

        return self._regularity(rightmost_isolate, buf)

    def _op_rightmost_propagate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import rightmost_propagate

        return self._regularity(rightmost_propagate, buf)

    def _op_rightmost_run_clear(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import rightmost_run_clear

        return self._regularity(rightmost_run_clear, buf)

    def _op_same_popcount_next(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import same_popcount_next

        return self._regularity(same_popcount_next, buf)

    def _op_same_popcount_prev(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.hackers_delight import same_popcount_prev

        return self._regularity(same_popcount_prev, buf)

    def _op_parity_lock(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.parity import parity_lock

        return self._regularity(parity_lock, buf)

    def _op_parity_break(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.parity import parity_break

        return self._regularity(parity_break, buf)

    def _op_lz_dict_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import lz_dict_mutate

        return self._regularity(lz_dict_mutate, buf)

    def _op_huffman_tree_mutate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import huffman_tree_mutate

        return self._regularity(huffman_tree_mutate, buf)

    def _op_cusum_bias_run(self, buf, _byte_idx, data):
        from fuzzer_tool.core.mutations.structured import cusum_bias_run

        return self._regularity_windowed(cusum_bias_run, buf, data)

    def _op_apen_short_period(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import apen_short_period

        return self._regularity(apen_short_period, buf)

    def _op_template_saturate(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import template_saturate

        return self._regularity(template_saturate, buf)

    def _op_overlapping_template_flood(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import overlapping_template_flood

        return self._regularity(overlapping_template_flood, buf)

    def _op_maurer_dictionary_collapse(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import maurer_dictionary_collapse

        return self._regularity(maurer_dictionary_collapse, buf)

    def _op_excursion_square_wave(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import excursion_square_wave

        return self._regularity(excursion_square_wave, buf)

    def corpus_invariants(self):
        """Cached ``CorpusInvariants`` for the current corpus, or None.

        Recomputed only when the corpus grows: the scan is O(samples x
        length) and the invariant set moves slowly, so recomputing per
        mutation would dominate the operator's cost. Returns None when the
        corpus is too small for the measurement to mean anything -- the
        availability predicate normally prevents that, but a direct
        dispatch call must not scribble over an entire file on the strength
        of two samples agreeing by chance.
        """
        from fuzzer_tool.core.randomness import corpus_invariants

        corpus = self.ctx.corpus
        if not corpus or len(corpus) < _INVARIANT_MIN_SAMPLES:
            return None
        if self._invariants is None or self._invariants_corpus_len != len(corpus):
            samples = corpus[-_INVARIANT_SAMPLE_CAP:]
            self._invariants = corpus_invariants(samples, min_samples=_INVARIANT_MIN_SAMPLES)
            self._invariants_corpus_len = len(corpus)
        return self._invariants

    def _op_invariant_break(self, buf, _byte_idx, _data):
        from fuzzer_tool.core.mutations.structured import invariant_break

        invariants = self.corpus_invariants()
        if invariants is None:
            return None
        return bytearray(
            invariant_break(bytes(buf), invariants, rng=self.ctx._rng)[: self.ctx.max_len]
        )

    def elite_seeds(self):
        """Cached top-``_ELITE_FUSE_POOL_SIZE`` corpus seeds by coverage_edges.

        Recomputed only when the corpus grows, mirroring corpus_invariants():
        ranking is O(corpus) via seed_meta lookups, so paying that per
        mutation instead of per growth would dominate the operator's cost on
        large corpora. Falls back to an all-tied ranking (stable, corpus
        order preserved) when seed_meta has no entry for a seed or is
        missing/empty entirely, rather than refusing to run -- coverage
        metadata not being populated yet (e.g. very early in a run, or a
        corpus seeded directly rather than through save_to_corpus) shouldn't
        make this operator unavailable, only unable to discriminate.
        """
        import heapq  # noqa: PLC0415

        corpus = self.ctx.corpus
        if not corpus or len(corpus) < _ELITE_FUSE_MIN_CORPUS:
            return []
        seed_meta = self.ctx.seed_meta or {}
        if self._elite_pool is None or self._elite_pool_corpus_len != len(corpus):
            pool_size = min(_ELITE_FUSE_POOL_SIZE, len(corpus))
            # seed_meta is keyed by bytes (see Fuzzer._seed_key/save_to_corpus);
            # corpus entries are bytes in production but bytearray in some
            # test harnesses, so normalize before the dict lookup -- a plain
            # bytearray key would raise (unhashable) rather than just miss.
            self._elite_pool = heapq.nlargest(
                pool_size,
                corpus,
                key=lambda s: seed_meta.get(bytes(s), {}).get("coverage_edges", 0),
            )
            self._elite_pool_corpus_len = len(corpus)
        return self._elite_pool

    def _op_elite_fuse(self, buf, _byte_idx, data):
        """Fuse the two highest-coverage corpus seeds into a hybrid third seed.

        Unlike splice/splice_diff_located, which draw both parents uniformly
        at random from the whole corpus, this ranks seeds by
        seed_meta['coverage_edges'] and draws both parents from the top of
        that ranking. The bet: two inputs that already exercise a lot of
        distinct edges are more likely to combine into something that trips
        a *third* combination of edges than pairing an elite seed with a
        mediocre one, or splicing at random.

        Reuses splice_diff_located's diff-located cut points rather than a
        blind random cut, since fusing at a point the two parents actually
        differ produces a more structurally coherent hybrid than an
        arbitrary offset -- particularly relevant here since the two
        highest-coverage seeds are also the likeliest to share a lot of
        common structure (e.g. shared headers).
        """
        rng = self.ctx._rng
        pool = self.elite_seeds()
        if len(pool) < 2:
            return None
        a, b = rng.sample(pool, 2)
        if a == b:
            return None
        return bytearray(splice_diff_located(bytes(a), bytes(b), rng=rng)[: self.ctx.max_len])

    def op_decline_rates(self, min_attempts: int = 1) -> dict[str, float]:
        """Declines / attempts per operator, for operators ever selected.

        A rate near 1.0 says the operator is being scheduled and never
        getting to do its job -- the format never matched, or the solver
        never solved. That is a corpus or gating problem, not a bandit one,
        and it is invisible in reward alone because a declining operator
        simply earns nothing and looks merely unlucky.
        """
        f = self.f
        return {
            op: f._op_declines.get(op, 0) / n
            for op, n in f._op_attempts.items()
            if n >= min_attempts
        }

    def _op_declined(self, op: str, buf):
        """Record that *op* had nothing to work on, and change nothing.

        Thirteen handlers used to `return self._op_havoc(...)` when their
        format-aware work was impossible -- input did not parse, no
        constraint solved, no candidate site. Havoc then changed the buffer
        under the declining operator's name, so `_last_ops_effective` (an
        xxh3 compare across the call in `mutate`) saw a difference and
        credited the operator for havoc's work. Measured across the gated
        battery, four operators were 100% havoc and `tlv_nest_mutate` 88%:
        the scheduler was rewarding them for a mutation they did not make,
        which is worse than rewarding nothing, because it also hides the
        format gap.

        Returning the buffer untouched makes the existing effectiveness
        signal correct without new wiring -- the hash does not move, the
        operator is not added to `_last_ops_effective`, and the reward the
        scheduler computes is the one it should have been getting. The
        decline is counted separately so it is visible as a rate rather than
        inferred from a missing reward.
        """
        f = self.f
        f._op_declines[op] = f._op_declines.get(op, 0) + 1
        return bytes(buf)

    def _op_havoc(self, buf, _byte_idx, data):
        """Havoc mutation with deterministic dedup: retry if fully redundant."""
        original = bytes(buf)
        self.havoc_mutate(buf)
        result = bytes(buf)
        if len(result) == len(original) and self._is_deterministically_redundant(original, result):
            # Fully redundant — apply one more random mutation
            self._apply_single_mutation(buf)
            result = bytes(buf)
        return result

    # ── Dispatch table: op name → handler method ───────────────────────
    def build_dispatch(self):
        return REGISTRY.dispatch(self)

    def force_change(self, mutated: bytes, data: bytes) -> bytes:
        """Return *mutated* with one bit flipped.

        The canonical bit flip always changes a non-empty buffer, so it
        moves a mutant off a key it must not execute (a pruned seed).
        It goes through the operator table so the round's accounting
        names the operator that actually produced the change, and the
        distance to parent *data* is re-measured for the seed metadata.
        """
        if not mutated:
            return mutated
        from fuzzer_tool.core.similarity import hamming_distance

        buf = bytearray(mutated)
        self._digest_carry = None
        self._apply_op_once("bit_flip", buf, mutated, self.f._track_op_effect)
        result = bytes(buf)
        self.f._last_hamming_distance = (
            hamming_distance(data, result) if len(data) == len(result) else -1
        )
        return result

    def havoc_mutate(self, buf: bytearray) -> bytearray:
        """Apply 2-8 random mutations (scaled up during stall recovery).

        During normal operation: 2-8 mutations.
        During stall recovery: 8-16 mutations (honggfuzz-style escalation).
        """
        rng = self.ctx._rng
        if self.ctx.stall_recovery_active:
            n = rng.randint_list(8, 16, 1)[0]
        else:
            n = rng.randint_list(2, 8, 1)[0]
        # One batch for all n sub-mutations: a randint_list call costs
        # ~3.6 us of overhead regardless of size (8 x 4: 29 us, 1 x 32: 6 us).
        rs = rng.randint_list(0, 1 << 30, 4 * n)
        for i in range(0, 4 * n, 4):
            self._apply_single_mutation(buf, rs[i : i + 4])
        # Defense in depth: every _apply_single_mutation branch that can grow
        # buf is individually bounds-checked against max_len, but a single
        # missed edge case here has bitten this codebase before (see the
        # swap-regions out-of-bounds slice above) and havoc runs 2-16 times
        # per call, so a per-iteration slip compounds. Every other operator
        # in this module clamps its result to max_len; havoc should too.
        if len(buf) > self.ctx.max_len:
            del buf[self.ctx.max_len :]
        return buf

    @staticmethod
    def _is_deterministically_redundant(original: bytes, candidate: bytes) -> bool:
        """Check if all byte diffs are covered by deterministic stages.

        Uses AFL++ duplicate-elimination helpers. If every differing byte
        could be produced by a bitflip, arithmetic, or interest-value
        mutation, the candidate is redundant with deterministic stages.
        """
        if len(original) != len(candidate):
            return False
        if original == candidate:
            return True

        # Long buffers: look up only the differing bytes in a 256x256 table.
        if len(original) >= _REDUNDANT_LUT_MIN_LEN:
            old = np.frombuffer(original, dtype=np.uint8)
            new = np.frombuffer(candidate, dtype=np.uint8)
            diff = np.flatnonzero(old != new)
            keys = (old[diff].astype(np.uint16) << 8) | new[diff]
            return bool(redundant_byte_table()[keys].all())

        for a, b in zip(original, candidate, strict=True):
            if a == b:
                continue
            xor_val = a ^ b
            if could_be_bitflip(xor_val):
                continue
            if could_be_arith(a, b, 1):
                continue
            if could_be_interest(a, b, 1):
                continue
            return False
        return True

    def _apply_single_mutation(self, buf: bytearray, r: list[int] | None = None):
        rng = self.ctx._rng
        if not buf:
            buf.extend(rng.randbytes(rng.randint(1, 16)))
            return
        # 4 random values per sub-mutation; havoc_mutate passes its slice of
        # one batch, direct callers draw their own.
        if r is None:
            r = rng.randint_list(0, 1 << 30, 4)
        f = self.f
        if f._adaptive_havoc:
            # Same draw (r[0]) as the uniform path, so RNG consumption per
            # sub-mutation is unchanged and seeded runs stay comparable.
            op = self._havoc_table[r[0] & 255]
            self._havoc_trials[op] += 1
            f._last_havoc_subops |= _HAVOC_BITS[op]
        else:
            op = r[0] % _HAVOC_N
        if op == 0:  # bit flip
            buf[r[1] % len(buf)] ^= 1 << (r[2] % 8)
        elif op == 1:  # byte set
            buf[r[1] % len(buf)] = r[2] % 256
        elif op == 2 and len(buf) > 1:  # byte swap
            i = r[1] % len(buf)
            j = (i + 1 + r[2] % (len(buf) - 1)) % len(buf)
            buf[i], buf[j] = buf[j], buf[i]
        elif op == 3 and len(buf) < self.ctx.max_len:  # insert byte
            idx = r[1] % (len(buf) + 1)
            buf.insert(idx, r[2] % 256)
        elif op == 4 and len(buf) > 1:  # delete block
            idx = r[1] % len(buf)
            size = 1 + r[2] % min(len(buf) - 1, len(buf) - idx)
            del buf[idx : idx + size]
        elif op >= 5:
            _havoc_rare(buf, op, r, rng, self.ctx.max_len)

    def _rebuild_havoc_table(self) -> None:
        """Rebuild the havoc sub-mutation inverse-CDF table from hit ratios.

        Weights are ``hits / trials`` per branch, normalized and mixed with
        the uniform distribution at ``_HAVOC_EXPLORE`` so no branch is ever
        starved to zero. Called every ``_HAVOC_TABLE_REFRESH`` draws, not
        per update -- see the module comment on the hot path.
        """
        self._havoc_rounds_since_rebuild = 0
        hits = self._havoc_hits
        trials = self._havoc_trials
        n = _HAVOC_N
        if max(trials) > _HAVOC_DECAY_AT:
            # Halve in place: preserves every ratio, keeps the window moving.
            # Trials stay >= 1 (the prior is 2), so no ratio divides by zero.
            for i in range(n):
                hits[i] = max(1, hits[i] >> 1)
                trials[i] = max(2, trials[i] >> 1)
        weights = [hits[i] / trials[i] for i in range(n)]
        total = sum(weights)  # > 0: Laplace priors keep every weight positive
        floor = _HAVOC_EXPLORE / n
        scale = (1.0 - _HAVOC_EXPLORE) / total
        table = self._havoc_table
        slots = _HAVOC_TABLE_SLOTS
        acc = 0.0
        idx = 0
        last = n - 1
        for i in range(n):
            acc += weights[i] * scale + floor
            # The floor guarantees each branch >= _HAVOC_EXPLORE/n of the
            # table (3 of 256 slots), so no branch rounds away to zero.
            end = slots if i == last else min(slots, int(acc * slots + 0.5))
            while idx < end:
                table[idx] = i
                idx += 1

    def credit_havoc_subops(self, mask: int) -> None:
        """Record a successful execution against the havoc branches it used.

        ``mask`` is the per-round bitmask accumulated in
        ``_apply_single_mutation``; bit *i* means ``HAVOC_SUB_OPS[i]`` was
        applied at least once this round. Called from
        ``Fuzzer._record_outcome`` because havoc mutates long before the
        coverage verdict for that input exists.

        Rebuilds the sampling table immediately: new hits are the only thing
        that can promote a branch, they are rare relative to draws, and this
        is off the hot path.
        """
        hits = self._havoc_hits
        i = 0
        while mask:
            if mask & 1:
                hits[i] += 1
            mask >>= 1
            i += 1
        self._rebuild_havoc_table()

    def havoc_stats(self) -> list[tuple[str, float, int]]:
        """Per-branch (name, hit ratio, trials) sorted by ratio, best first."""
        hits = self._havoc_hits
        trials = self._havoc_trials
        rows = [(HAVOC_SUB_OPS[i], hits[i] / trials[i], trials[i]) for i in range(_HAVOC_N)]
        rows.sort(key=lambda row: row[1], reverse=True)
        return rows

    # ── Operator selection logic ───────────────────────────────────────

    def build_ops(self, data: bytes, ctx: MutationContext | None = None) -> list[str]:
        """Build the list of available mutation operators from the registry.

        *ctx*: the round snapshot when called from ``mutate``; None builds one.
        """
        return REGISTRY.available(self.f, data, ctx)

    @staticmethod
    def _classify_format(data: bytes) -> str:
        """Coarse format bucket for the contextual bandit's one-hot feature."""
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "png"
        if data[:2] == b"\xff\xd8":
            return "jpeg"
        if data[:2] == b"\x1f\x8b" or (len(data) > 1 and data[0] == 0x78):
            return "compressed"
        if (
            data[:2] == b"BM"
            or data[:3] == b"GIF"
            or data[:4] == b"RIFF"
            or data[:4] == b"\x1a\x45\xdf\xa3"
        ):
            return "image_other"
        if data[:2] == b"PK" or data[4:8] == b"ftyp":
            return "archive"
        if len(data) >= 64 and data[:4] == b"\x7fELF":
            return "elf"
        return "other"

    def _build_shared_context(self, data: bytes) -> list[float]:
        """Build the seed-level context feature vector for the LinUCB bandit.

        Computed once per mutate() call (the seed doesn't change across the
        n_mutations loop within one round) and cached on the fuzzer instance
        as ``f._current_context_shared``; per-op vectors are derived from it
        cheaply in ``_context_vector()`` rather than rebuilt from scratch.

        Features: log seed size, byte entropy, edge-coverage fraction,
        lineage depth, whether cmplog pairs exist, position in the corpus
        size distribution, format one-hot. All normalized to roughly [0, 1]
        so no single feature dominates the ridge regression.
        """
        f = self.f
        max_len = max(getattr(f, "max_len", 1), 1)
        log_size = math.log1p(len(data)) / math.log1p(max_len)

        entropy_norm = _byte_entropy_norm(data)
        edge_frac, lineage_norm = _seed_meta_features(f, data)

        cmplog = getattr(f, "_cmplog", None)
        cmplog_exists = 1.0 if (cmplog and getattr(cmplog, "pairs", None)) else 0.0

        # Corpus-size percentile: normal CDF of log1p(size) against running
        # log-size mean/stddev, updated incrementally in
        # corpus_manager.save_to_corpus(). Avoids sorting the whole corpus
        # (which can be tens of thousands of seeds) on every mutation.
        #
        # Two things were wrong with the previous `1/(1+exp(-z))` on raw
        # bytes, and only the second is about the squashing function:
        #
        #   1. Seed sizes are right-skewed (roughly lognormal -- the bloat
        #      warning in corpus_manager exists precisely because of that
        #      tail). A Gaussian percentile of the raw byte count is the
        #      wrong model however it is evaluated. On a lognormal corpus
        #      with sigma_log = 1, measured against the true empirical
        #      percentile: mean error 0.116 on the raw axis, 0.0009 on the
        #      log axis.
        #   2. An *unscaled* logistic is not the normal CDF: they differ by
        #      up to 0.117 in absolute value (at z = -1.32). math.erf gives
        #      the exact integral for the same handful of flops.
        #
        # Together those cost most of the feature's dynamic range: the old
        # feature had stddev 0.156 over a lognormal corpus where a true
        # percentile is uniform (stddev 0.289), i.e. it was compressed
        # toward 0.5. That matters because every consumer of this vector is
        # *linear* in it -- LinUCB/C2UCB ridge regression -- so a monotone
        # distortion is not order-preserving where it counts, it just
        # reweights the fitted coefficient.
        stats = getattr(f, "_corpus_log_size_stats", None)
        if stats is not None and stats.count >= 5 and stats.stddev > 1e-9:
            pctile = norm_cdf(math.log1p(len(data)), stats.mean, stats.stddev)
        else:
            pctile = 0.5

        fmt = self._classify_format(data)
        fmt_onehot = [1.0 if fmt == cat else 0.0 for cat in _CONTEXT_FORMAT_CATEGORIES]
        mode = input_mode(data)
        mode_onehot = [1.0 if mode is m else 0.0 for m in InputMode]

        return [
            log_size,
            entropy_norm,
            edge_frac,
            lineage_norm,
            cmplog_exists,
            pctile,
            *fmt_onehot,
            *mode_onehot,
        ]

    def _op_cost_feature(self, op: str) -> float:
        """Per-arm cost feature: log10(seconds) squashed to roughly [0, 1].

        1us -> ~0.14, 1ms -> ~0.43, 1s -> ~0.86, 10s -> 1.0. Neutral 0.5
        default when the op hasn't been timed yet (see _op_time_ema, fed by
        the per-call timing in mutate()). Lets the ridge regression learn
        seed-dependent cost sensitivity directly, on top of the reward
        already being cost-adjusted by _cost_adjusted_weight().
        """
        f = self.f
        cost = f._op_time_ema.get(op) if hasattr(f, "_op_time_ema") else None
        if cost is None or cost <= 0.0:
            return 0.5
        log_cost = math.log10(cost + 1e-6)
        return max(0.0, min(1.0, (log_cost + 6.0) / 7.0))

    def _context_vector(self, op: str) -> list[float]:
        """Full per-arm context: cached shared seed features + this op's cost."""
        f = self.f
        shared = getattr(f, "_current_context_shared", None) or [0.0] * (CONTEXT_DIM - 1)
        return [*shared, self._op_cost_feature(op)]

    def _resolve_strategy(self, cached: str | None) -> str | None:
        """Build the ballot and pick this exec's strategy; caches the pick."""
        f = self.f
        available = operator_strategy_pool(f)

        if f._use_elo and f._elo and len(available) >= 2:
            # Elo ratings move once per mutation, so re-sampling the strategy
            # on every select_op call is over-frequent.
            strategy = cached
            if strategy is None or strategy not in available:
                strategy = f._elo.select_strategy(available)
            f._meta_strategy = strategy
        elif f._use_elo and f._elo and available:
            strategy = available[0]
            f._meta_strategy = strategy
        else:
            # No Elo: the highest-precedence enabled scheduler selects. This
            # used to be a second copy of the whole dispatch chain below it,
            # which is how a scheduler could have a branch in one chain and
            # not the other (cmaes, then fpl, which had neither).
            strategy = next((s for s in _FALLBACK_PRECEDENCE if s in available), None)

        f._meta_strategy_cached = strategy
        f._meta_strategy_key = strategy
        return strategy

    def bind_stall_mode(self, mode: StallMode) -> None:
        """Fix the stall-recovery op picker once (ifs up: no per-call mode test)."""
        if mode is StallMode.RANDOM:
            self._stall_pick = self._stall_pick_random
            return
        self._exploit_ops = frozenset(n for b in EXPLOIT_BANDS for n in REGISTRY.categories()[b])
        self._stall_pick = self._stall_pick_exploit

    def _stall_pick_random(self, ops: list[str]) -> str:
        self.f._meta_strategy = "random_stall"
        return self.ctx._rng.choice(ops)

    def _stall_pick_exploit(self, ops: list[str]) -> str:
        # Sorted: the candidate order must not depend on set hashing.
        precise = sorted(op for op in ops if op in self._exploit_ops)
        if not precise:
            return self._stall_pick_random(ops)
        self.f._meta_strategy = "exploit_stall"
        return self.ctx._rng.choice(precise)

    def select_op(self, ops: list[str]) -> str:
        """Select a mutation operator using the active scheduling strategy."""
        f = self.f

        if f._stall_recovery_active:
            f._op_selector = None
            return self._stall_pick(ops)

        # Ballot and strategy are fixed for the exec: resolve on the first
        # mutation, reuse on the rest. mutate() clears the cache per exec; a
        # cache set by anyone but _resolve_strategy() is revalidated.
        strategy = f._meta_strategy_cached
        if strategy is None or getattr(f, "_meta_strategy_key", None) is not strategy:
            strategy = self._resolve_strategy(strategy)
        elif f._use_elo and f._elo:
            f._meta_strategy = strategy

        # Who actually chose this exec's operators, in either mode. The
        # reward fan-out reads it: a scheduler whose update is only valid for
        # its own draws must not be fed another scheduler's.
        f._op_selector = strategy

        if f._use_elo and f._elo and strategy:
            f._meta_strategy_used.add(strategy)

        # Plain (ops) -> op schedulers: one dict hit instead of a ~48-arm
        # string compare chain walked on every mutation.
        attr = _PLAIN_STRATEGIES.get(strategy)
        if attr is not None:
            sched = getattr(f, attr)
            op = sched.select_op(ops) if sched else self.ctx._rng.choice(ops)
            f._last_mopt_particles.append(None)
            return op

        if strategy == "mopt" and f._mopt:
            op, pid = f._mopt.select_op(ops)
            f._last_mopt_particles.append(pid)
        elif strategy == "bandit" and f.mc and f.mc_bandit:
            # --op-minimax: alpha-beta lookahead over the same Thompson draws.
            if getattr(f, "_use_op_minimax", False):
                op = f.mc.select_op_minimax(ops)
            else:
                op = f.mc.select_op(ops, prev_op=f._prev_bandit_op)
            f._prev_bandit_op = op
            f._last_mopt_particles.append(None)
        elif strategy == "cem" and f.mc and f.mc_cem:
            op = (
                f.mc.select_op(ops, prev_op=f._prev_bandit_op)
                if f.mc_bandit
                else self.ctx._rng.choice(ops)
            )
            if f.mc_bandit:
                f._prev_bandit_op = op
            f._last_mopt_particles.append(None)
        elif strategy == "contextual" and f._contextual:
            op = f._contextual.select_op(ops, self._context_vector)
            f._last_mopt_particles.append(None)
        elif strategy == "c2ucb" and f._c2ucb:
            op = f._c2ucb.select_op(ops, self._context_vector)
            f._last_mopt_particles.append(None)
        elif strategy == "invasion" and f.mc and f.mc_bandit:
            # Not in _FALLBACK_PRECEDENCE by design: invasion reads f.mc's
            # own bandit_stats() as its resistance signal, so without Elo
            # the plain "bandit" entry already covers the same
            # f.mc/mc_bandit condition ahead of it -- invasion there could
            # never be reached.
            #
            # bandit_stats() covers every registered arm, not just this
            # call's candidate `ops`, so it's filtered down first --
            # passing the unfiltered dict could return an operator outside
            # `ops`, which every other branch here treats as a contract
            # violation.
            all_stats = f.mc.bandit_stats()
            op_stats = {op: all_stats[op] for op in ops if op in all_stats}
            # Continuum ranking when a field exists: same stuck contract,
            # different winner. flux_map() is empty until the field has been
            # observed, and an empty map falls back to pure resistance.
            continuum = getattr(f, "_continuum", None)
            flux_map = continuum.flux_map(op_stats) if continuum is not None else None
            frontier = None
            et = getattr(self.f, "_edge_tracker", None)
            if et is not None and hasattr(et, "discovery_frontier_edges"):
                frontier = et.discovery_frontier_edges()
            op = invasion_select(
                op_stats, frontier_edges=frontier, flux_map=flux_map
            ) or self.ctx._rng.choice(ops)
            f._last_mopt_particles.append(None)
        elif strategy == "op_firefly" and f._op_firefly:
            # Firefly is the second swarm-style scheduler after mopt: it
            # also needs the id of the firefly that drew each op, so it
            # reuses the same polymorphic list mopt does -- only one
            # swarm-attributed scheduler is ever the active strategy in a
            # given round, so the list never holds two different meanings
            # at once.
            op, fid = f._op_firefly.select_op(ops)
            f._last_mopt_particles.append(fid)
        else:
            op = self.ctx._rng.choice(ops)
            f._last_mopt_particles.append(None)
        return op

    def _drop_region_liveness(self, key: int) -> None:
        """Evict *key*'s liveness with its region layout (LRU callback)."""
        self._region_liveness.pop(key, None)
        joint = getattr(self.f, "_joint_liveness", None)
        if joint is not None:
            joint.drop(key)

    def region_weights(self, data: bytes):
        """Cumulative region weights for *data*, cached by content hash.

        Returns ``(cumulative_weights, bounds, total)`` or None when the seed
        is too short to profile or every region weighs zero. The profile is
        what ``randomness.profile_buffer`` recommends in its own docstring:
        computed once per seed and reused for every mutation round against it.
        """
        if len(data) < _REGION_MIN_LEN:
            return None
        key = hash64_len(data)
        entry = self._region_cache.get(key, _REGION_MISS)
        if entry is not _REGION_MISS:
            return entry

        from fuzzer_tool.core.randomness import profile_buffer

        entry = None
        profiles = profile_buffer(data)
        if profiles:
            bounds = []
            cumulative = []
            total = 0.0
            for profile in profiles:
                total += profile.mutation_weight() * profile.length
                cumulative.append(total)
                bounds.append((profile.offset, profile.offset + profile.length))
            if total > 0.0:
                entry = (cumulative, bounds, total)
        self._region_cache[key] = entry
        return entry

    def record_coverage_diff(
        self,
        data: bytes,
        offset: int,
        baseline_edges: set,
        mutant_edges: set,
        map_size: int = _LIVENESS_MAP_BITS,
    ) -> tuple[int, int] | None:
        """Fold one mutation's coverage-edge diff into the region liveness
        estimator for whichever region *offset* falls in.

        Item 4 (`core/live_bit_mask.py`) wiring, per
        `docs/handover/handover_done_2026-09-06.md`: `baseline_edges`
        is the parent seed's known edge set (e.g.
        `edge_tracker.seed_edges[seed_key]`), `mutant_edges` is the edge
        set from executing the mutant derived from it, and `offset` is the
        byte position the mutation touched (`f._last_mutation_offset`).

        The symmetric difference of the two edge sets is folded into a
        `map_size`-bit mask via `edge_id % map_size` and handed to
        `LiveBitMaskEstimator.observe(0, diff_bits)` -- passing 0 as the
        baseline is exact, not an approximation: `observe` only ever uses
        `baseline ^ mutant`, so `0 ^ diff_bits == diff_bits`, and this
        avoids materializing two full-width bitmasks per call when only
        their difference is needed. Cost is O(|symmetric difference|), not
        O(map_size) or O(|edges|) -- the point of this module.

        Returns the region's `(offset, width)` bounds iff this call is the
        one that pushed the region's estimator from not-converged to
        converged-with-an-empty-mask -- i.e. the edge-triggered moment a
        caller (see `fuzzer.py`'s exec loop) should forward to
        `FormatLearner.record_liveness()` as padding-corroborating
        evidence. Returns `None` on every other call, including "already
        was converged-dead" (report the transition once, not every
        subsequent no-growth sample) and "converged but mask is nonzero"
        (that's a confirmed-*live* verdict, not dead).

        A no-op (returns `None`) if *data* is too short to have a region
        profile (nothing to attribute the diff to) or the offset falls
        outside every known region (can happen if a later operator in the
        same round resized the buffer past the profiled seed's length).

        NOTE (validation status): the convergence threshold this feeds
        (`_LIVENESS_SWITCH_AFTER`) is now calibrated against a known-dead
        region built by `tools/gen_synthetic_target.py`, via
        `tools/sweep_liveness_thresholds.py --synthetic-target`. The dead
        verdict is correct at every tested threshold and never fires on the
        live region (docs/sweeps/synthetic_liveness_calibration_2026-08-29.md).
        What stays unvalidated is generalisation to a real cold-but-live
        region, which no synthetic target can produce; the conservative
        `_LIVENESS_DEAD_WEIGHT` down-weight (not a hard exclusion) is what
        bounds the damage there.
        """
        entry = self.region_weights(data)
        if entry is None:
            return None
        _cumulative, bounds, _total = entry

        region_idx = None
        for i, (lo, hi) in enumerate(bounds):
            if lo <= offset < hi:
                region_idx = i
                break
        if region_idx is None:
            return None

        key = hash64_len(data)
        estimators = self._region_liveness.setdefault(key, [None] * len(bounds))

        diff_edges = baseline_edges ^ mutant_edges
        diff_bits = _fold_bits(diff_edges, map_size)

        _log_liveness(region_idx, diff_bits, diff_edges, map_size)

        est = estimators[region_idx]
        if est is None:
            est = LiveBitMaskEstimator(n_bits=map_size, switch_after=_LIVENESS_SWITCH_AFTER)
            estimators[region_idx] = est
        was_converged_dead = est.is_converged and est.mask == 0
        est.observe(0, diff_bits)
        now_converged_dead = est.is_converged and est.mask == 0
        if now_converged_dead and not was_converged_dead:
            lo, hi = bounds[region_idx]
            return (lo, hi - lo)
        return None

    def _region_liveness_factor(self, data: bytes, region_idx: int) -> float:
        """Down-weight factor for region *region_idx* of *data*.

        Returns `_LIVENESS_DEAD_WEIGHT` iff that region's estimator has
        converged with an empty mask (confirmed-dead, per the module's
        own fail-closed discipline: convergence is required, not just an
        empty mask so far -- see `LiveBitMaskEstimator`'s docstring on why
        a not-yet-converged empty mask is unresolved, not a negative
        claim). Returns 1.0 (no-op) in every other case, including "no
        estimator recorded for this region yet" -- absence of an
        estimator is not evidence of anything.
        """
        key = hash64_len(data)
        estimators = self._region_liveness.get(key)
        if not estimators or region_idx >= len(estimators):
            return 1.0
        est = estimators[region_idx]
        if est is None:
            return 1.0
        if est.is_converged and est.mask == 0:
            # --joint-liveness: a region dead on its own can still be live in
            # combination with another one (core/joint_liveness.py); once a
            # pair confirmed that, the single-region verdict no longer
            # justifies the down-weight.
            joint = getattr(self.f, "_joint_liveness", None)
            if joint is not None and joint.is_revoked(key, region_idx):
                return 1.0
            return _LIVENESS_DEAD_WEIGHT
        return 1.0

    def joint_liveness_probe(self, data: bytes) -> bytes | None:
        """One mutant touching two coverage-dead regions at once, or None.

        --joint-liveness (core/joint_liveness.py): a region judged dead by
        single-region mutations may only matter jointly with another. On the
        `JOINT_PROBE_RATE` fraction of rounds, and only when *data* has at
        least two regions converged dead (and not yet found jointly live),
        flip one byte in each of a sampled pair of them. Publishes
        ``f._last_joint_probe = (seed_key, pair)`` so the exec loop can fold
        the outcome back through `record_joint_coverage_diff`.
        """
        joint = getattr(self.f, "_joint_liveness", None)
        if joint is None or not joint.want_probe():
            return None
        entry = self.region_weights(data)
        if entry is None:
            return None
        bounds = entry[1]
        key = hash64_len(data)
        estimators = self._region_liveness.get(key)
        if not estimators:
            return None
        dead = [
            i for i, e in enumerate(estimators) if e is not None and e.is_converged and e.mask == 0
        ]
        pair = joint.pick_pair(key, dead)
        if pair is None:
            return None
        buf = bytearray(data)
        rng = self.ctx._rng
        for region_idx in pair:
            lo, hi = bounds[region_idx]
            hi = min(hi, len(buf))
            if lo >= hi:
                return None
            buf[rng.randint(lo, hi - 1)] ^= rng.randint(1, 255)
        self.f._last_joint_probe = (key, pair)
        return bytes(buf)

    def record_joint_coverage_diff(
        self, key: int, pair: tuple[int, int], baseline_edges: set, mutant_edges: set
    ) -> bool:
        """Fold one joint probe's outcome into the pair ledger.

        *key*/*pair* are what `joint_liveness_probe` published. "Moved" means
        any symmetric difference against the parent's edge set. Returns True
        iff this probe revoked a region's dead verdict.
        """
        joint = getattr(self.f, "_joint_liveness", None)
        if joint is None:
            return False
        revoked = joint.record(key, pair, bool(baseline_edges ^ mutant_edges))
        if revoked:
            log.info("Joint liveness: regions %s are live in combination", pair)
        return revoked

    def _region_weighted_position(self, data: bytes, buf_len: int) -> int | None:
        """Draw a byte offset weighted by each region's mutation_weight(),
        further down-weighted by observed coverage liveness (item 4).

        Regions are picked proportionally to
        `mutation_weight() * length * liveness_factor`, then a uniform
        offset is taken inside the winner. The bounds come from the *seed*,
        while the position must land in the *buffer*, which earlier operators
        in the same round may already have resized -- hence the clamp.

        The static `mutation_weight() * length` term is cached in
        region_weights() since it depends only on seed content. Liveness is
        dynamic -- it strengthens as record_coverage_diff() accumulates more
        mutation outcomes for this seed -- so it's re-applied fresh on every
        draw rather than baked into that cache; this is cheap (one pass over
        a handful of regions, not the profile_buffer() battery the cache
        actually saves the cost of).
        """
        entry = self.region_weights(data)
        if entry is None:
            return None
        cumulative, bounds, total = entry
        estimators = self._region_liveness.get(hash64_len(data))
        if not estimators or not any(
            e is not None and e.is_converged and e.mask == 0 for e in estimators
        ):
            # Fast path: no region has confirmed-dead liveness data yet,
            # so the cached cumulative/total (mutation_weight-only) is
            # already correct -- skip rebuilding it.
            idx = bisect.bisect_left(cumulative, self.ctx._rng.random() * total)
        else:
            adjusted_cumulative = []
            adjusted_total = 0.0
            prev = 0.0
            for i, c in enumerate(cumulative):
                region_weight = c - prev
                prev = c
                adjusted_total += region_weight * self._region_liveness_factor(data, i)
                adjusted_cumulative.append(adjusted_total)
            if adjusted_total <= 0.0:
                return None
            idx = bisect.bisect_left(adjusted_cumulative, self.ctx._rng.random() * adjusted_total)
        lo, hi = bounds[min(idx, len(bounds) - 1)]
        hi = min(hi, buf_len)
        if lo >= hi:
            return None
        return self.ctx._rng.randint(lo, hi - 1)

    # ── Deterministic stage ──────────────────────────────────────────────

    def _next_deterministic_mutation(self, data: bytes, seed_key: str) -> bytes | None:
        """Pop the next mutant from *seed_key*'s deterministic queue.

        Creates the queue on first call for a given seed_key. Returns None
        once the schedule is exhausted, at which point the queue entry is
        dropped -- the caller is expected to mark the seed's metadata
        ``seed_passed_det`` so should_det_fuzz is not re-consulted for it.

        The effector map is created and dropped with the queue. Its
        ``pending`` slot is read and cleared here rather than in the stream,
        so it always names the mutant this call is handing to the caller.
        """
        q = self._det_queues.get(seed_key)
        if q is None:
            effector = DeterministicEffectorMap(len(data), capture=self._may_capture())
            self._det_eff[seed_key] = effector
            meta = self.f.seed_meta.get(data)
            fuzz_count = meta.get("fuzz_count", 0) if meta else 0
            q = _deterministic_mutation_stream(
                bytes(data), effector=effector, start=_det_start(len(data), fuzz_count)
            )
            self._det_queues[seed_key] = q
        try:
            mutant = next(q)
        except StopIteration:
            del self._det_queues[seed_key]
            done = self._det_eff.pop(seed_key, None)
            if done is not None:
                self._keep_effector(seed_key, done.eff, done.mags)
                self._keep_groups(seed_key, done.rows)
                self._learn_auto_tokens(data, done.hashes)
            return None
        effector = self._det_eff.get(seed_key)
        if effector is not None and effector.pending >= 0:
            self._det_pending = (seed_key, effector.pending)
            effector.pending = -1
        return mutant

    def _keep_effector(self, seed_key: str, eff: bytearray, mags: array | None = None) -> None:
        """Store a drained map's LIVE offsets (sorted) under *seed_key*.

        With *mags* also stores the byteflip magnitudes of the bytes that moved
        the trace, as parallel (offsets, magnitudes) arrays.
        """
        # numpy beats a bytes.find loop 3x (2 KiB) to 28x (64 KiB, half live).
        idx = np.flatnonzero(np.frombuffer(eff, np.uint8) == _DET_EFF_LIVE)
        self._det_live[seed_key] = array("I", idx.astype(np.uint32).tobytes())
        if mags is not None:
            m = np.frombuffer(mags, np.uint16)
            hot = np.flatnonzero(m)
            self._det_heat[seed_key] = (
                array("I", hot.astype(np.uint32).tobytes()),
                array("H", m[hot].tobytes()),
            )

    def enable_pca_capture(self, rotation: Rotation = Rotation.PCA) -> None:
        """Sketch byteflip traces from now on (the pca position arm needs them),
        grouped at each drain with *rotation*."""
        self._pca_capture = True
        self._pca_rotation = rotation
        self._group_fit = partial(byte_groups, rotation=rotation)

    def _may_capture(self) -> bool:
        if not self._pca_capture:
            return False
        live = sum(1 for m in self._det_eff.values() if m.rows is not None)
        return live < MAX_PCA_CAPTURES

    def wants_det_edges(self, seed_key: str) -> bool:
        """Whether the pending byteflip of *seed_key* still needs its edge ids."""
        effector = self._det_eff.get(seed_key)
        return effector is not None and effector.rows is not None and len(effector.rows) < MAX_ROWS

    def _keep_groups(self, seed_key: str, rows: list[tuple[int, np.ndarray]] | None) -> None:
        """PCA-group a drained map's sketched rows and store them under *seed_key*."""
        if not rows:
            return
        rows = sorted(rows, key=lambda r: r[0])
        offsets = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        groups = self._group_fit(offsets, np.stack([r[1] for r in rows]))
        if groups is not None:
            self._det_groups[seed_key] = groups

    def effector_groups(self, data: bytes) -> ByteGroups | None:
        """PCA byte groups of *data*, or None before its map drains (or no groups)."""
        if not self._det_groups:
            return None
        return self._det_groups.get(self.f._seed_key(data))

    def has_effector_groups(self) -> bool:
        """Whether any seed has PCA groups (the pca arm's arena gate)."""
        return bool(self._det_groups)

    def _learn_auto_tokens(self, data: bytes, hashes: array) -> None:
        """Add the drained map's atomic tokens to the dictionary, capped."""
        self._add_auto_tokens(harvest_tokens(data, hashes))

    def _add_auto_tokens(self, tokens: list[bytes]) -> None:
        """Append unseen *tokens* to the dictionary, up to AUTO_DICT_CAP per run."""
        f = self.f
        known = set(f.dictionary)
        for tok in tokens:
            if self._auto_tokens >= AUTO_DICT_CAP:
                return
            if tok in known:
                continue
            f.dictionary.append(tok)
            known.add(tok)
            self._auto_tokens += 1

    def _learn_restore(self, data: bytes, buf: bytearray) -> None:
        """--pos-learn: copy a stable mask's frozen bytes back (LearnAFL).

        Only when the learn arm served a position this round: another arm's
        round is not this arm's to rewrite.
        """
        learn = getattr(self.f, "_pos_learn", None)
        if learn is None:
            return

        arena = getattr(self.f, "_position_arena", None)
        if not isinstance(arena, PositionArena) or "learn" not in arena.used():
            return

        learn.restore(data, buf)

    def effector_live(self, data: bytes) -> array | None:
        """Sorted byteflip-LIVE offsets of *data*, or None before its map drains."""
        if not self._det_live:
            return None
        return self._det_live.get(self.f._seed_key(data))

    def effector_heat(self, data: bytes) -> tuple[array, array] | None:
        """(offsets, magnitudes) of *data*'s bytes that moved the trace, or None.

        Offsets are sorted; magnitudes are the edges the byteflip moved,
        saturating at 65535. Empty arrays (not None) mean the pass finished and
        no byte mattered. None means the map has not drained (or was evicted).
        """
        if not self._det_heat:
            return None
        return self._det_heat.get(self.f._seed_key(data))

    def has_effector_maps(self) -> bool:
        """Whether any drained effector map is kept (the arm's arena gate)."""
        return bool(self._det_live)

    def pending_det_seed_key(self) -> str | None:
        """Seed key of the byteflip mutant awaiting an effector verdict.

        None means this execution is not one the effector map is learning
        from -- any other deterministic pass, any bandit-driven mutation, or
        a byteflip mutant that ``_dedup_mutate`` drew and then discarded.
        """
        pending = self._det_pending
        return pending[0] if pending is not None else None

    def det_magnitude(self, seed_key: str, changed: bool, edge_count: int) -> int | None:
        """Edges the pending byteflip moved, or None when not measurable.

        An inert flip leaves the trace unchanged, so its distinct-edge count is
        the seed's own: it becomes the baseline. A live flip is measured as
        ``|count - baseline|`` (at least 1); before any inert flip has been seen
        the baseline is unknown and the byte counts as 1.
        """
        effector = self._det_eff.get(seed_key)
        if effector is None or edge_count <= 0:
            return None
        if not changed:
            effector.base_count = edge_count
            return None
        if effector.base_count <= 0:
            return None
        return max(1, abs(edge_count - effector.base_count))

    def note_deterministic_result(
        self,
        changed: bool,
        path_hash: int = NO_HASH,
        magnitude: int | None = None,
        edge_ids: np.ndarray | None = None,
    ) -> None:
        """Record whether the pending byteflip mutant changed the trace.

        *changed* is AFL's criterion -- the execution trace differs from the
        seed's own -- and deliberately **not** "found new coverage". Almost
        every byteflip changes the trace and almost none finds new coverage,
        so keying the map on new coverage would mark nearly every byte inert
        and delete the arithmetic and interesting-value passes outright
        instead of gating them.

        Not calling this at all leaves the position UNKNOWN, which keeps its
        full schedule. Every path that cannot measure the trace takes that
        branch rather than guessing.

        *path_hash* is the changed trace's hash, kept for the auto-dictionary.
        *magnitude* is how many edges the flip moved (see ``det_magnitude``);
        a changed byte without one counts 1, and is saturated at uint16.
        *edge_ids* is the changed trace itself, sketched for the PCA arm when
        this seed's map captures rows.
        """
        pending = self._det_pending
        self._det_pending = None
        if pending is None:
            return
        seed_key, idx = pending
        effector = self._det_eff.get(seed_key)
        if effector is None or not 0 <= idx < len(effector.eff):
            return
        effector.eff[idx] = _DET_EFF_LIVE if changed else _DET_EFF_INERT
        if changed:
            effector.hashes[idx] = path_hash
            mag = 1 if magnitude is None else int(magnitude)
            effector.mags[idx] = min(max(mag, 1), 0xFFFF)
            if edge_ids is not None and effector.rows is not None:
                effector.rows.append((idx, sketch_row(edge_ids)))

    def maybe_deterministic_mutation(self, data: bytes) -> bytes | None:
        """Return the next deterministic-stage mutant for *data*, or None.

        None means: no deterministic stage is configured (f._skip_detector
        is None), the seed already passed one, or SkipDetector's
        undetermined-bit gate said to skip it -- in every case mutate()
        should fall through to its normal bandit-driven mutation instead.

        Routed through mutate() rather than run as a separate blocking loop:
        the mutant this returns goes through the exact same
        execution/coverage/corpus-save path fuzz_one already gives every
        mutation, so a deterministic-stage discovery gets queued into the
        corpus like any other -- a standalone loop that runs its own execs
        and updates edge-tracking bookkeeping without ever calling
        save_to_corpus would find new coverage and then throw the mutant
        that found it away.

        The should_det_fuzz gate is consulted exactly once per seed, when
        its queue is first created, not on every mutation drawn from an
        already-running queue: should_det_fuzz has side effects (it marks
        bits as deterministically explored and advances a decay timer), and
        re-running it every call would both re-decide a question already
        answered and corrupt those side effects with a seed's own
        in-progress coverage.
        """
        f = self.f
        # Cleared on every round, before anything can set it again: the slot
        # must name the mutant the caller is about to execute. _dedup_mutate
        # calls mutate() up to EXEC_DEDUP_RETRIES + 1 times and executes only
        # the last, so without this a discarded byteflip mutant's position
        # would collect the next execution's verdict.
        self._det_pending = None
        skip_detector = getattr(f, "_skip_detector", None)
        if skip_detector is None:
            return None
        # seed_meta is keyed by the raw seed bytes (see corpus_manager.py's
        # init_seed_metadata / fuzz_one's `self.seed_meta.get(data)`) --
        # seed_key is a separate hash-string identity used only by
        # _favored and _edge_tracker.seed_edges. Mixing the two up here
        # would make meta always None and silently disable this gate.
        meta = f.seed_meta.get(data)
        if meta is None or meta.get("seed_passed_det", False):
            return None
        seed_key = f._seed_key(data)

        if seed_key in self._det_queues:
            mutant = self._next_deterministic_mutation(data, seed_key)
            if mutant is None:
                meta["seed_passed_det"] = True
            return mutant

        favored = seed_key in f._favored
        edge_ids = f._edge_tracker.seed_edges.get(seed_key)
        trace_mini = trace_mini_from_edges(edge_ids, skip_detector.map_size) if edge_ids else None
        should_run = skip_detector.should_det_fuzz(
            seed_trace_mini=trace_mini,
            seed_favored=favored,
            seed_passed_det=False,
            current_time_ms=clock_of(f).monotonic() * 1000.0,
        )
        if not should_run:
            # AFL marks a skipped seed as "done" too -- otherwise the same
            # not-enough-new-bits seed gets re-evaluated (and re-skipped)
            # on every single mutate() call for as long as it stays favored.
            meta["seed_passed_det"] = True
            return None

        mutant = self._next_deterministic_mutation(data, seed_key)
        if mutant is None:
            meta["seed_passed_det"] = True
        return mutant

    def select_position(self, buf: bytearray, data: bytes) -> int:
        """Select a byte position using MI/TE/sensitivity/crash-MI/field/random."""
        f = self.f
        if not buf:
            return 0
        buf_len = len(buf)
        # Elo arena (--position-arena): arbitrates the proposers below
        # instead of the uniform pick over their candidates.
        arena = getattr(f, "_position_arena", None)
        if isinstance(arena, PositionArena) and getattr(f, "_use_elo", False) and f._elo:
            return arena.select(data, buf_len)
        te_pos = f._get_te_weighted_position(buf_len) if f._use_transfer_entropy and f._te else None
        # The TE map is capped at absolute offset 64. When the parent's
        # inferred record stride shows those offsets are phase-locked, the
        # same field recurs every `stride` bytes, which reaches the rest of
        # the buffer; `get_phase_weighted_position` returns None otherwise.
        phase_pos = None if te_pos is None else _phase_position(f, data, buf_len)
        mi_pos = f._mi.weighted_position(buf_len) if f._use_mi and f._mi else None
        sens_pos, crash_mi_pos, region_pos, field_pos, burn_pos, rr_pos, fib_pos, hmm_pos = (
            self._side_positions(data, buf_len)
        )
        candidates = [
            p
            for p in [
                sens_pos,
                te_pos,
                phase_pos,
                mi_pos,
                crash_mi_pos,
                region_pos,
                field_pos,
                burn_pos,
                rr_pos,
                fib_pos,
                hmm_pos,
            ]
            if p is not None
        ]
        if candidates:
            byte_idx = self.ctx._rng.choice(candidates)
        else:
            byte_idx = self.ctx._rng.randint(0, buf_len - 1)
        if getattr(f, "debug", False):
            print(
                f"[select_position] buf_len={buf_len} sens={sens_pos} te={te_pos} "
                f"phase={phase_pos} "
                f"mi={mi_pos} crash_mi={crash_mi_pos} region={region_pos} field={field_pos} "
                f"burn={burn_pos} "
                f"round_robin={rr_pos} fibonacci={fib_pos} hmm={hmm_pos} "
                f"candidates={candidates} fallback={not candidates} byte_idx={byte_idx}"
            )
        return byte_idx

    def _side_positions(self, data: bytes, buf_len: int) -> tuple:
        """select_position's sensitivity/crash-MI/region/burn/round-robin/fibonacci/hmm picks.

        Split out for CCN; evaluated in the original order, None when off.
        """
        f = self.f
        # Sensitivity is a per-seed score cache: when disabled the tracker is
        # never populated, so the call would always return None.  Gate it like
        # MI/TE instead of paying the lookup + branches on every mutation.
        sens_pos = (
            f._sensitivity.get_weighted_position(data, buf_len)
            if f._use_sensitivity and f._sensitivity
            else None
        )
        crash_mi_pos = None
        if f._crash_mi and f._crash_mi.total_execs >= f._crash_mi.min_observations:
            crash_mi_pos = f._crash_mi.weighted_position(buf_len)
        region_pos = (
            self._region_weighted_position(data, buf_len)
            if getattr(f, "_use_region_profile", False)
            else None
        )
        fl = getattr(f, "_format_learner", None)
        field_pos = fl.weighted_position(data, buf_len) if fl else None
        burn = getattr(f, "_burn_front", None)
        burn_pos = (
            burn.propose(data, buf_len) if isinstance(burn, BurnFrontPositionScheduler) else None
        )
        # pos_round_robin is a real, signal-free strategy (not a floor like
        # pos_canary), so it earns a seat in the non-arena candidate pool
        # too, the same standalone treatment burn_front gets here. canary
        # is deliberately excluded: it exists only to be measured inside
        # the arena tournament, not to steer real fuzzing.
        rr = getattr(f, "_pos_round_robin", None)
        rr_pos = rr.propose(data, buf_len) if isinstance(rr, PositionRoundRobinScheduler) else None
        fib = getattr(f, "_pos_fibonacci", None)
        fib_pos = (
            fib.propose(data, buf_len) if isinstance(fib, PositionFibonacciScheduler) else None
        )
        # --field-hmm: a field start (core/analyzers/analyzer_field_hmm.py).
        hmm = getattr(f, "_field_hmm", None)
        hmm_pos = hmm.propose(data, buf_len) if hmm is not None else None
        return sens_pos, crash_mi_pos, region_pos, field_pos, burn_pos, rr_pos, fib_pos, hmm_pos

    def _pos_plan(self) -> tuple | None:
        """select_position's enabled proposers, gated once per round (Hard Rule 57).

        ``(slot, propose)`` pairs in select_position's evaluation order;
        ``propose(data, buf_len, slots)`` returns an offset or None. Gates
        cannot change inside a round (no exec runs in mutate()), so the
        snapshot is exact until the next mutate() rebuilds it. None means
        the arena or debug path: _plan_position defers to select_position.
        """
        f = self.f
        arena = getattr(f, "_position_arena", None)
        if isinstance(arena, PositionArena) and getattr(f, "_use_elo", False) and f._elo:
            return None
        if getattr(f, "debug", False):
            return None

        plan: list = []

        # TE, then phase only when TE proposed (see select_position).
        if f._use_transfer_entropy and f._te:
            plan.append((_SLOT_TE, lambda d, n, s: f._get_te_weighted_position(n)))
            plan.append(
                (
                    _SLOT_PHASE,
                    lambda d, n, s: None if s[_SLOT_TE] is None else _phase_position(f, d, n),
                )
            )
        if f._use_mi and f._mi:
            mi = f._mi.weighted_position
            plan.append((_SLOT_MI, lambda d, n, s: mi(n)))

        self._side_plan(plan)
        return tuple(plan)

    def _side_plan(self, plan: list) -> None:
        """_pos_plan's half for _side_positions' sources, same order. Split out for CCN."""
        f = self.f
        if f._use_sensitivity and f._sensitivity:
            sens = f._sensitivity.get_weighted_position
            plan.append((_SLOT_SENS, lambda d, n, s: sens(d, n)))
        cmi = f._crash_mi
        if cmi and cmi.total_execs >= cmi.min_observations:
            plan.append((_SLOT_CRASH_MI, lambda d, n, s: cmi.weighted_position(n)))
        if getattr(f, "_use_region_profile", False):
            plan.append((_SLOT_REGION, lambda d, n, s: self._region_weighted_position(d, n)))
        fl = getattr(f, "_format_learner", None)
        if fl:
            plan.append((_SLOT_FIELD, lambda d, n, s: fl.weighted_position(d, n)))
        burn = getattr(f, "_burn_front", None)
        if isinstance(burn, BurnFrontPositionScheduler):
            plan.append((_SLOT_BURN, lambda d, n, s: burn.propose(d, n)))
        rr = getattr(f, "_pos_round_robin", None)
        if isinstance(rr, PositionRoundRobinScheduler):
            plan.append((_SLOT_RR, lambda d, n, s: rr.propose(d, n)))
        fib = getattr(f, "_pos_fibonacci", None)
        if isinstance(fib, PositionFibonacciScheduler):
            plan.append((_SLOT_FIB, lambda d, n, s: fib.propose(d, n)))
        hmm = getattr(f, "_field_hmm", None)
        if hmm is not None:
            plan.append((_SLOT_HMM, lambda d, n, s: hmm.propose(d, n)))

    def _plan_position(self, plan: tuple | None, buf: bytearray, data: bytes) -> int:
        """select_position through a prebuilt plan: same draws, no per-call gating."""
        if plan is None:
            return self.select_position(buf, data)
        if not buf:
            return 0
        n = len(buf)
        rng = self.ctx._rng
        if not plan:
            return rng.randint(0, n - 1)

        # Evaluate in plan order, choose in candidate-slot order.
        slots: list = [None] * _POS_SLOT_COUNT
        for slot, propose in plan:
            slots[slot] = propose(data, n, slots)
        candidates = [p for p in slots if p is not None]
        return rng.choice(candidates) if candidates else rng.randint(0, n - 1)

    # ── Main mutation orchestrator ─────────────────────────────────────

    def _apply_op_once(self, op: str, buf: bytearray, data: bytes, track_effect: bool) -> bytearray:
        f = self.f
        f._last_ops_used.append(op)

        byte_idx = self._plan_position(self._round_pos_plan, buf, data)
        # A delocalised operator never read this position, so publishing
        # it as the mutation offset fabricates the region attribution the
        # liveness estimator is built on. See _DELOCALISED_OPS.
        f._last_mutation_offset = None if op in _DELOCALISED_OPS else byte_idx
        f._last_ops_with_sites.append((op, byte_idx))
        old_len = len(buf)

        # Digest over a memoryview: no copy, ~3.4us at 64KiB. Only paid
        # when a scheduler consumes the signal (_track_op_effect), and
        # skipped when the previous op's after-digest still covers buf.
        _h_before = 0
        if track_effect:
            _h_before = self._digest_carry
            if _h_before is None:
                _h_before = hash64(memoryview(buf))
            self._digest_carry = None

        # Evaluated on the buffer actually handed to the operator, and
        # before the call, because the operator may replace it. Returns
        # None for the ~85% of ops that are not sniffer-gated, which is
        # a dict miss and nothing more.
        # `is not False`, not a truth test: format_gate_matches returns
        # None for an operator that is not sniffer-gated, and None is
        # falsy. Testing truthiness dropped every ungated operator out
        # of the applicable set, so the ~85% of the table that has only
        # one regime reported Applic 0 and RateA n/a.
        if format_gate_matches(op, buf) is not False:
            f._last_ops_applicable.add(op)

        f._op_attempts[op] = f._op_attempts.get(op, 0) + 1
        # Decision clock: this cost scales the op's bandit reward. Virtual
        # time does not move inside a round, so every op costs 0 there.
        clock = clock_of(f)
        _t0 = clock.monotonic()
        result = f._op_dispatch[op](buf, byte_idx, data)
        _dt = clock.monotonic() - _t0

        if track_effect:
            _h_after = self._note_op_effect(op, buf, result, _h_before)
            _after_len = len(buf if result is None else result)
        f._last_op_costs[op] = f._last_op_costs.get(op, 0.0) + _dt
        # EMA of per-call cost, seeded on first observation so a single
        # early sample doesn't get dragged toward zero.
        prev_ema = f._op_time_ema.get(op)
        f._op_time_ema[op] = _dt if prev_ema is None else (0.9 * prev_ema + 0.1 * _dt)

        # MutationContext: max_len 0 means uncapped ([:None] keeps it all).
        cap = self.ctx.max_len or None
        if result is not None:
            if op == "havoc":
                return self._absorb_havoc(result)
            new_len = len(result) if cap is None else min(len(result), cap)
            if f._frameshift.relations:
                if new_len > old_len:
                    f._frameshift.on_insert(byte_idx, new_len - old_len)
                elif new_len < old_len:
                    f._frameshift.on_delete(byte_idx, old_len - new_len)
            buf = result[:cap] if isinstance(result, bytearray) else bytearray(result[:cap])
        elif cap is not None and len(buf) > cap:
            # In-place handlers (result is None, the dominant convention
            # here) are individually responsible for staying within
            # max_len, and most do -- but a single missed bounds check
            # in one of them (see _op_swap_regions) previously slipped
            # straight through uncaught, since only the result-replaces-
            # buf branch above was clamped. Enforce the invariant here
            # too, for every in-place op, not just the ones we've
            # already found bugs in.
            del buf[cap:]

        # Carry only an unclamped buffer: the digest covers pre-clamp bytes.
        if track_effect and len(buf) == _after_len:
            self._digest_carry = _h_after
        return buf

    def _note_op_effect(self, op: str, buf: bytearray, result, h_before: int) -> int:
        """Record whether *op* changed the buffer (effective) or declined.

        Returns the after-digest so the next op can reuse it.
        """
        f = self.f
        # None means the handler mutated `buf` in place (the dominant
        # convention here); anything else replaces the buffer.
        _after = buf if result is None else result
        h_after = hash64(memoryview(_after))
        if h_after != h_before:
            f._last_ops_effective.add(op)
        elif op not in _DECLINE_EXEMPT:
            # Produced nothing. `_op_declined` covers the handlers
            # that say so out loud; 41 more detect the same thing
            # and then drop it -- `_op_sleb128_encode` tests
            # `if result != bytes(buf)` and falls off the end, so
            # the failure is known and unrecorded. Counted here
            # rather than at 41 call sites: one definition of
            # "produced nothing", and handlers added later are
            # covered without remembering to.
            #
            # Inside the track_effect guard on purpose. The digest
            # is the only cheap way to know, and a decline *is*
            # scheduler feedback, so collecting it exactly when the
            # scheduler consumes feedback is the right scope rather
            # than a compromise; `Declin` reads n/a otherwise.
            f._op_declines[op] = f._op_declines.get(op, 0) + 1
        return h_after

    def _cksum_hints(self) -> list[bytes]:
        return hint_operands(self.ctx.cmplog_pairs)

    def _absorb_havoc(self, result) -> bytearray:
        """Adopt havoc's replacement buffer: clamp to max_len, resync frameshift."""
        f = self.f
        # Havoc's internal sub-mutations (2-16 per call, see
        # havoc_mutate) can each touch a different position, so
        # its frameshift bookkeeping is a full resync
        # (apply_to_buffer) rather than the single
        # on_insert/on_delete pair the other branch below uses
        # for a single-site op.
        #
        # This used to `return result` here immediately,
        # discarding whatever was left of n_mutations for this
        # round. Since n_mutations is scaled by
        # _last_perf_score (the seed-energy multiplier from
        # SeedScorer), a highly-scored seed that earned extra
        # mutation budget got none of the extra whenever havoc
        # was drawn early in the loop -- which is often, since
        # havoc is the most-drawn operator. Falling through to
        # the shared loop tail instead (same as every other
        # operator) makes the energy multiplier actually do
        # something on havoc rounds; the existing loop-end
        # hamming-distance computation after the for-loop
        # already covers the havoc-selected case correctly, so
        # nothing here needs to duplicate it.
        buf = result if isinstance(result, bytearray) else bytearray(result)
        if len(buf) > self.ctx.max_len:
            # _op_havoc's redundant-mutation retry path calls
            # _apply_single_mutation directly, bypassing
            # havoc_mutate's own end-of-call clamp -- so this
            # can't be assumed already true the way it is for
            # havoc_mutate's normal return.
            del buf[self.ctx.max_len :]
        if f._frameshift.relations:
            f._frameshift.apply_to_buffer(buf)
        return buf

    def _reset_round_ops(self, data: bytes, mutant: bytes) -> None:
        """Clear this round's operator bookkeeping for a mutant no operator drew."""
        from fuzzer_tool.core.similarity import hamming_distance

        f = self.f
        f._last_ops_used = []
        f._last_ops_with_sites = []
        f._last_mopt_particles = []
        f._last_ops_effective = set()
        # Gravity pairs staged by a round that never reported a yield.
        if getattr(f, "_gravity", None) is not None:
            f._gravity.discard()
        f._last_ops_applicable = set()
        f._last_havoc_subops = 0
        f._last_op_costs = {}
        f._last_mutation_offset = 0
        f._last_hamming_distance = (
            hamming_distance(data, mutant) if len(data) == len(mutant) else -1
        )

    def _tick_havoc_table(self) -> None:
        """Count one adaptive-havoc round; rebuild the table every _HAVOC_TABLE_REFRESH."""
        self._havoc_rounds_since_rebuild += 1
        if self._havoc_rounds_since_rebuild >= _HAVOC_TABLE_REFRESH:
            self._rebuild_havoc_table()

    def hold_stage(self, stage: SeedStage) -> None:
        """Share the op list and dictionary draws across each of *stage*'s stages."""
        self._stage_hold = StageHold(stage)

    def _round_ops(self, data: bytes) -> list[str]:
        """This round's op list: held for the stage, or built per round."""
        hold = self._stage_hold
        if hold is None:
            return self.build_ops(data, self._ctx_cache)
        return hold.ops(data, lambda: self.build_ops(data, self._ctx_cache))

    def _prefetch_dict(self, n_mutations: int) -> None:
        """Draw this round's dictionary indices into ``f._dict_scratch``.

        --dict-thompson: one Dirichlet posterior draw per round instead.
        --stage-execs K > 1: draw for several rounds, redraw when they run low.
        """
        f = self.f
        n_draw = max(n_mutations * 8, 64)
        picker = getattr(f, "_dict_picker", None)
        hold = self._stage_hold
        if hold is not None and picker is None:
            left = len(f._dict_scratch) - f._dict_scratch_idx
            if hold.draws_ok(self.ctx.dictionary, left, n_draw):
                return
            hold.drew(self.ctx.dictionary)
            n_draw *= _DICT_DRAW_ROUNDS

        f._dict_scratch = (
            picker.draw(self.ctx.dictionary, n_draw)
            if picker is not None
            else self.ctx._rng.randint_list(0, len(self.ctx.dictionary) - 1, n_draw)
        )
        f._dict_scratch_idx = 0

    def _round_context(self, data: bytes) -> list[float] | None:
        """Shared LinUCB context when contextual or c2ucb is live, else None."""
        f = self.f
        if (f._use_contextual and f._contextual) or (f._use_c2ucb and f._c2ucb):
            return self._build_shared_context(data)
        return None

    def _swarm_ops(self, ops: list[str], data: bytes) -> list[str]:
        """--swarm: this round's operator subset (per round, or held per seed)."""
        f = self.f
        if f._swarm_scope != SCOPE_SEED:
            return swarm_filter(ops, self.ctx._rng, f._swarm_prob)
        if f._swarm_masks is None:
            f._swarm_masks = SeedMasks(self.ctx._rng, f._swarm_prob, f._swarm_seed_rounds)
        return f._swarm_masks.filter(ops, data)

    def mutate(self, data: bytes) -> bytes:
        from fuzzer_tool.core.similarity import hamming_distance

        f = self.f
        # A new mutant starts a new position round: drop what the arena saw
        # for any mutant _dedup_mutate discarded before this one.
        arena = getattr(f, "_position_arena", None)
        if isinstance(arena, PositionArena):
            arena.begin_round()
        # Refresh once per round -- see `ctx` property docstring. Every
        # handler this round (deterministic gate, build_ops, 2-16 havoc
        # sub-mutations) shares this snapshot rather than each rebuilding
        # its own.
        self._ctx_cache = MutationContext.from_fuzzer(f)
        self._round_pos_plan = self._pos_plan()

        # Deterministic stage: drains before any bandit-driven mutation for
        # a favored, not-yet-determinized seed (see maybe_deterministic_mutation
        # for the gating). Bypasses build_ops()/select_op() entirely -- this
        # is AFL's systematic per-position walk, not a bandit-scored pick,
        # so it doesn't feed the bandits' win/loss bookkeeping. Leaving
        # _last_ops_used empty means every scheduler's "if not
        # self._last_ops_used: return" guard no-ops for this round, same as
        # if nothing had run -- the deterministic pass simply isn't part of
        # that tournament.
        # Nobody has chosen yet this exec. Cleared before the deterministic
        # stage, which returns without calling select_op: the reward fan-out
        # reads this name, and a stale one would credit a round it never
        # drew to whichever scheduler chose last.
        f._op_selector = None
        f._last_slopt_arm = None
        # Cleared every round: only a round that builds a joint probe below
        # may leave it set, or the exec loop would credit a stale pair.
        f._last_joint_probe = None
        # --advisors move (Fuzzer._advise): first, so it runs on its own seed.
        advisors = getattr(f, "_advisors", None)
        advised = advisors.pop() if advisors is not None else None
        if advised is not None:
            self._reset_round_ops(data, advised)
            return advised

        # --tcp-listen-port seed (adapters/tcp_seed.py): run verbatim, off the bandit.
        # Marked pending so _dedup_mutate never re-rolls it and FuzzRound logs it.
        # None in --tcp-mode direct: TcpIngest drains the inbox, not mutate().
        tcp_inbox = getattr(f, "_tcp_round_inbox", None)
        tcp_seed = tcp_inbox.pop_seed() if tcp_inbox is not None else None
        if tcp_seed is not None:
            f._tcp_pending = tcp_seed
            self._reset_round_ops(data, tcp_seed.data)
            return tcp_seed.data

        det_mutant = self.maybe_deterministic_mutation(data)
        if det_mutant is not None:
            self._reset_round_ops(data, det_mutant)
            f._det_execs = getattr(f, "_det_execs", 0) + 1
            return det_mutant

        # Format seed generator output (Fuzzer._refill_format_seeds): one per
        # round, off the bandit tournament like the deterministic stage.
        format_queue = getattr(f, "_format_seed_queue", None)
        if format_queue:
            format_seed = format_queue.popleft()
            self._reset_round_ops(data, format_seed)
            return format_seed

        # --i2s-fixpoint candidates (FuzzRound._search_fixpoint): same path.
        fixpoint = getattr(f, "_i2s_fixpoint", None)
        candidate = fixpoint.pop() if fixpoint is not None else None
        if candidate is not None:
            self._reset_round_ops(data, candidate)
            return candidate

        # --affine-mod candidates (FuzzRound._search_affine): same path.
        affine = getattr(f, "_affine_mod", None)
        candidate = affine.pop() if affine is not None else None
        if candidate is not None:
            self._reset_round_ops(data, candidate)
            return candidate

        # Concolic / path-negate solutions (FuzzRound._queue_solution): same path.
        solved = getattr(f, "_smt_candidates", None)
        if solved:
            candidate = solved.popleft()
            self._reset_round_ops(data, candidate)
            return candidate

        # --joint-liveness probe: off the bandit tournament like the format
        # queue above. _reset_round_ops publishes offset 0, which would credit
        # region 0 with a diff two regions caused; None skips the single-region
        # observation and leaves the pair ledger to account for the round.
        joint_mutant = self.joint_liveness_probe(data)
        if joint_mutant is not None:
            self._reset_round_ops(data, joint_mutant)
            f._last_mutation_offset = None
            return joint_mutant

        buf = bytearray(data)
        if not buf:
            buf = bytearray(b"\x00" * self.ctx._rng.randint_list(1, 32, 1)[0])

        ops = self._round_ops(data)
        # --swarm: this round runs a random operator subset (Csmith swarm testing).
        if getattr(f, "_swarm", False) is True:
            ops = self._swarm_ops(ops, data)
        f._last_ops_used = []
        if getattr(f, "_gravity", None) is not None:
            f._gravity.discard()
        f._last_ops_with_sites = []
        f._last_mopt_particles = []
        # Operators that actually changed the buffer this round. An operator
        # can be selected and still be a no-op: its guard fails (swap_bytes on
        # a 1-byte input), or it needs corpus state it doesn't have (splice
        # and crossover with a single-seed corpus are no-ops 100% of the time,
        # measured). Without this set every scheduler credits a no-op operator
        # exactly as much as the operator that did the work -- see
        # fuzzer.py::_record_outcome.
        f._last_ops_effective = set()
        # A fresh buffer: the last round's after-digest does not cover it.
        self._digest_carry = None
        # Ops that were handed input their own format sniffer matched, i.e.
        # that ran in their mutate-this-file regime rather than their
        # synthesise-one-from-scratch fallback. Recorded here rather than
        # against the round's parent seed because with mutations_per_input
        # > 1 the operators chain: op N sees whatever op N-1 left behind,
        # not the seed, and a png op can perfectly well be handed a PNG
        # that an earlier op in the same round produced.
        f._last_ops_applicable = set()
        # Bitmask of havoc sub-mutations applied this round (bit i ->
        # HAVOC_SUB_OPS[i]). A bitmask rather than a list because
        # _apply_single_mutation runs 2-16 times per havoc selection and an
        # OR against an int is the cheapest per-application record available.
        f._last_havoc_subops = 0
        # Table refresh lives here rather than in _apply_single_mutation:
        # once per round instead of 2-16 times, for a distribution that only
        # changes when trials accumulate or a hit lands (which rebuilds
        # directly -- see credit_havoc_subops).
        if f._adaptive_havoc:
            self._tick_havoc_table()
        # Per-round wall-clock cost per operator, keyed by op name, summed
        # across repeats within this round. Feeds the cost-aware reward:
        # a 10ms operator and a 2us operator shouldn't be scored on the
        # same win/loss scale (see fuzzer.py::_cost_adjusted_weight).
        f._last_op_costs = {}
        # Shared LinUCB context for this round: the seed doesn't change
        # across the n_mutations loop, so build it once here instead of
        # once per select_op() call. C2UCB reads the same per-op vectors
        # via _context_vector() (see its own docstring on why context
        # quality is not optional for it), so it must gate this too --
        # otherwise _context_vector()'s getattr fallback silently hands it
        # an all-zero context whenever contextual itself is disabled.
        f._current_context_shared = self._round_context(data)
        if not hasattr(f, "_prev_bandit_op"):
            f._prev_bandit_op = None
        f._meta_strategy = None
        f._meta_strategy_cached = None  # reset per-exec elo strategy cache

        n_mutations = _round_mutations(f)

        # Pre-fetch dictionary indices for dict-aware operators in one
        # vectorized call, replacing N individual random.choice(self.ctx.dictionary)
        # calls across _op_dict_* methods.
        if self.ctx.dictionary:
            self._prefetch_dict(n_mutations)

        # Pre-generate buffer lengths for select_position fallback.
        # select_position is called once per mutation, and when no
        # MI/TE/sensitivity is active it falls back to randrange(len(buf)).
        # Pre-computing positions doesn't work here because len(buf) changes
        # during mutation, so we handle this per-call below.

        track_effect = f._track_op_effect

        if f._use_slopt:
            # SLOPT Algorithm 2: one operator, applied 2**t times, t drawn
            # from the (seed-size group, op) bandit. -M, the perf score and
            # the stall floor above do not apply: the arm is credited for
            # the batch it chose, so the batch applied must be that one.
            op = self.select_op(ops)
            exponent = f._slopt.choose(op, len(data))
            f._last_slopt_arm = (op, len(data), exponent)
            for _ in range(1 << exponent):
                buf = self._apply_op_once(op, buf, data, track_effect)
        else:
            for _ in range(n_mutations):
                op = self.select_op(ops)
                buf = self._apply_op_once(op, buf, data, track_effect)

        if f._frameshift.relations:
            f._frameshift.apply_to_buffer(buf)
        self._learn_restore(data, buf)
        # Digests first: a checksum may cover a rebuilt root.
        merkle = getattr(f, "_merkle_sites", None)
        if merkle is not None:
            merkle.apply(data, buf, self.ctx._rng)
        # Last, so the checksum covers every edit this round made.
        sites = getattr(f, "_cksum_sites", None)
        if sites is not None:
            sites.apply(data, buf, self.ctx._rng, self._cksum_hints)

        result = bytes(buf)
        f._last_hamming_distance = (
            hamming_distance(data, result) if len(data) == len(result) else -1
        )
        return result
