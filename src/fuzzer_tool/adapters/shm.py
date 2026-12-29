"""AFL-style sparse-entry shared memory for coverage tracking.

Allocates a shared memory region treated as an array of 8-byte entries:
    struct __afl_entry { uint32_t edge_id; uint32_t count; }
where each non-zero edge_id identifies exactly one edge (no hash collisions).

The MAP_SIZE parameter is the number of hash table entries (power of 2),
not the number of bytes.  SHM layout: 24-byte front header + map_size * 8 bytes.

The System V calls come from :mod:`fuzzer_tool.adapters.libc_shm`.  This module
used to carry its own copy of the four ``ctypes`` bindings -- correct, but a
second ``CDLL`` handle for the same four functions, and the last place in the
package still open-coding the ``(void *) -1`` attach-failure comparison that
``libc_shm.shmat`` exists to make unrepresentable.
"""

import atexit
import ctypes
import logging
import os
import weakref
from collections.abc import Callable

import numpy as np

from fuzzer_tool.adapters import libc_shm, native_scan
from fuzzer_tool.core import tla
from fuzzer_tool.core.count_class import bucket_bits
from fuzzer_tool.core.elf import ByteOrder

log = logging.getLogger(__name__)

# Dtype of one edge-table entry, shared by every reader in this module.
_ENTRY_DTYPE = np.dtype([("edge_id", "<u4"), ("count", "<u4")])

# Byte offset of the generation tag inside one entry: the top byte of the
# little-endian ``count`` word, i.e. the last byte of the 8-byte entry.
_GEN_BYTE = 7
# Big-endian targets store the count's top byte first: byte 4 of the entry.
_GEN_BYTE_BE = 4

# ctypes words in the target's byte order.
_WORD32 = {ByteOrder.LITTLE: ctypes.c_uint32, ByteOrder.BIG: ctypes.c_uint32.__ctype_be__}  # type: ignore[attr-defined]
_WORD64 = {ByteOrder.LITTLE: ctypes.c_uint64, ByteOrder.BIG: ctypes.c_uint64.__ctype_be__}  # type: ignore[attr-defined]


def _guest_words(raw: np.ndarray) -> np.ndarray:
    """Big-endian entries, read as ``<u8``, as the ``count << 32 | id`` of the LE layout.

    bytes ``i3 i2 i1 i0 c3 c2 c1 c0`` -> swapped word ``id << 32 | count`` -> halves exchanged.
    """
    w = raw.byteswap()
    return (w << np.uint64(32)) | (w >> np.uint64(32))


def _live_entries(
    buf, num_entries: int, generation: int, order: ByteOrder = ByteOrder.LITTLE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(slot, edge_id, count)`` of every entry the current generation wrote.

    An entry is live when its generation byte matches *generation* and its
    edge_id is non-zero -- the same predicate the scan always applied, in
    the same ascending slot order. What changed is the order of the tests.

    ``reset_edge_map`` bumps the generation instead of zeroing the table, so
    stale entries keep their non-zero ids and occupancy only ever grows: on
    an FFmpeg campaign the table saturates (262,144 of 262,144 slots) within
    the first thousand executions while one execution lights ~15k of them.
    Testing ``edge_id != 0`` first therefore selected the whole table, and
    ``flatnonzero`` on the strided ``edge_id`` field also had to ``ravel``
    (copy) it before every scan. Testing the generation byte first -- a
    strided ``uint8`` compare over the raw bytes -- selects only the live
    slots, and the 8-byte words are then gathered from a contiguous
    ``uint64`` view. Measured on a saturated 262,144-entry table with 15k
    live: 3.7ms -> 0.65ms per scan; on a 5%-occupied one: 0.95ms -> 0.29ms.
    """
    raw = np.frombuffer(buf, dtype=np.uint8, count=num_entries * 8)
    big = order is ByteOrder.BIG
    gen_byte = _GEN_BYTE_BE if big else _GEN_BYTE
    slots = np.flatnonzero(raw[gen_byte::8] == (generation & 0xFF))
    words = np.frombuffer(buf, dtype="<u8", count=num_entries)[slots]
    if big:
        words = _guest_words(words)
    ids = words.astype(np.uint32)  # low word of the little-endian entry
    nonzero = ids != 0
    if not nonzero.all():
        slots, ids, words = slots[nonzero], ids[nonzero], words[nonzero]
    return slots, ids, (words >> np.uint64(32)).astype(np.uint32)


# Smallest map where the touched-slot bitmap scan beats walking the table:
# measured 2.5x/1.3x at 65536, 7.2x/3.3x at 262144, slower at 8192 (the
# per-exec bit clear and shim ORs outweigh a small walk). See DEEP_DIVE.
TOUCHED_SCAN_MIN_ENTRIES = 65536

# Most bits per word _touched_slots strips one at a time; denser bitmaps are
# unpacked whole. Rounds cost a pass over every live word each, so past ~16
# the unpack wins. Measured at 262,144 entries: 1.6x at 2k live slots, 1.8x
# at 10k, 1.7x at 50k; parity at 100. See DEEP_DIVE.
_LOWBIT_MAX_POP = 16

_ONE = np.uint64(1)

# Default number of hash table entries.
# SHM default = 8192 entries * 8 bytes = 65536 bytes.
SHM_MAP_SIZE = 8192  # number of entries
SIZEOF_ENTRY = 8  # bytes per {edge_id: u32, count: u32}

# Metadata region at the front of SHM (before the edge table).
# Layout (32 bytes total) -- one field per address, one writer per field:
#   offset 0:  uint32 stack_depth   shim   (max stack depth in bytes)
#   offset 4:  uint32 generation    US     (stale-entry tag; low 8 bits used)
#   offset 8:  uint64 path_hash     shim   (rolling: hash = hash * 31 ^ edge_id)
#   offset 16: uint64 edge_count    shim   (monotonic new-slot insertions)
#   offset 24: uint64 dropped_edges shim   (saturating; edges the probe lost)
#
# There is deliberately no bit packing. A single uint32 at offset 4 used to
# hold the ctx width, a 16-bit drop count and the generation tag, giving the
# word two owners and making every write a read-modify-write of two other
# fields. Two shipped bugs came straight out of that shape, and a third was
# latent. Note that stack_depth and generation being adjacent is not the
# same thing: separate addresses are separate objects, so neither write
# touches the other.
#
# These offsets must equal their counterparts in adapters/afl_shim.c. A
# mismatch is not a degradation but silent corruption -- the target writes
# entries at its table offset and we read at ours, so every edge id read
# back is a splice of two adjacent entries and our own header words read as
# edges. tests/test_shm_layout.py pins the constants against the C source,
# and the shim advertises the layout generation as a marker symbol so
# elf.detect_shm_layout() can refuse a stale prebuilt target before it runs.
SHM_METADATA_SIZE = 64  # bytes before the edge table
SHM_STACK_DEPTH_OFFSET = 0
SHM_GENERATION_OFFSET = 4
SHM_PATH_HASH_OFFSET = 8
SHM_EDGE_COUNT_OFFSET = 16
SHM_DROP_OFFSET = 24

# AFLGo SHM-tail distance channel: after the edge table, 16 bytes hold
# the per-execution average distance accumulated by the target:
#   offset 0: uint64 dist_sum    (sum of block distances × 100)
#   offset 8: uint64 dist_count  (number of valued blocks hit)
# The tail is written by the shim whenever __AFL_DISTANCE_MODE is on
# (default 1 in afl_shim.c) and stays zeroed until directed mode uploads
# a distance table, so readers fall back to Python-side distance
# computation when count == 0.
SHM_TAIL_SIZE = 16  # bytes reserved at the end of SHM for the distance tail

# Touched-slot bitmap (opt-in): after the distance tail, an 8-byte header and
# one bit per edge-table slot. The shim sets a slot's bit when the slot becomes
# live in the current generation (first claim, or reclaim of a stale entry for
# the same edge) -- not on a plain hit, so the hit path is untouched. Cleared by
# whoever starts an execution, never mid-execution: reset_edge_map() here, and
# __afl_map_reset() in the shim on the paths where the shim owns the reset.
#
# Appended rather than inserted so no existing offset moves: a segment sized
# without the region is exactly the old layout and the shim leaves it alone.
# The shim writes SHM_TOUCHED_MAGIC into the header at attach, which is how
# this side learns the target can fill the bitmap at all. An older shim never
# writes it, and "unsupported" must not be confused with "nothing fired".
SHM_TOUCHED_MAGIC = b"TOUCHBM1"
SHM_TOUCHED_HEADER = len(SHM_TOUCHED_MAGIC)


def touched_region_bytes(num_entries: int) -> int:
    """Header plus one bit per slot, rounded up to whole 64-bit words."""
    return SHM_TOUCHED_HEADER + ((num_entries + 63) // 64) * 8


# Must equal __AFL_HOME_GOLDEN in adapters/afl_shim.c.
HOME_GOLDEN = 0x9E3779B1
_U32 = 0xFFFFFFFF


def home_slot(edge_id: int, num_entries: int) -> int:
    """Probe start for *edge_id*; mirrors the shim's __afl_home_slot().

    Fibonacci hash, not a modulo: context bits sit in the id's low byte, so
    ``edge_id % n`` homed all context variants of an edge in one block.
    """
    return (((edge_id * HOME_GOLDEN) & _U32) * num_entries) >> 32


def displacements(slots: np.ndarray, ids: np.ndarray, num_entries: int) -> np.ndarray:
    """Probe distance of each stored edge from its home: ``(slot - home) mod n``.

    Vectorized :func:`home_slot`: the u32 multiply wraps like the shim's, and
    the u64 scale fits (2^32 * n < 2^64). A probe wrapping past the last slot
    reads short, e.g. home n-1, slot 0 -> 1. Sign fix-up, not ``% n``: 16%
    faster on a saturated 262,144-entry table, equal on sparse ones.
    """
    h = ids.astype(np.uint32, copy=False) * np.uint32(HOME_GOLDEN)
    home = ((h.astype(np.uint64) * np.uint64(num_entries)) >> np.uint64(32)).astype(np.int64)
    d = slots.astype(np.int64) - home
    d[d < 0] += num_entries
    return d


def unstable_slots(snapshots) -> np.ndarray:
    """Slots set in some snapshots but not all: ``OR & ~AND``.

    For two runs this is their XOR. Slots stay bound to one edge for as long
    as the table is not wiped, so across back-to-back runs a differing bit is
    a differing edge. Popcount of the result is the Hamming distance.
    """
    stack = np.stack(snapshots)
    return np.bitwise_or.reduce(stack) & ~np.bitwise_and.reduce(stack)


# Upper bound on the edge_id the virgin bucket map indexes directly.
#
# The map is keyed by edge_id into a dense uint8 array rather than a dict,
# because it is consulted on every execution that changes coverage: a
# fancy-index over the whole active set is one vectorized call, where a
# dict lookup per active entry is a Python-level loop over (on a
# saturating target) tens of thousands of entries per exec.  Measured on
# 200k active edges: 1.8ms direct-indexed against 28.7ms via a sorted-array
# searchsorted and 108ms via the dict loop.  edges/second is the metric, so
# the novelty test must not itself be O(active) in the interpreter.
#
# Direct indexing is affordable because the shim bounds every location it
# mints: trace_pc_guard_init hashes guard indices (and __afl_map_edge hashes
# hand-written ids) into ceil(log2(guards)) + __AFL_GUARD_SLACK_BITS bits,
# capped at __AFL_GUARD_MAX_BITS = 24 -- so edge_id = prev_loc ^ cur_loc stays
# below this bound, and XOR with an __AFL_CTX_BITS-wide context term cannot
# widen a value past its wider operand.  (Ids used to be raw sequential guard
# numbers, dense in ~2 * guard_count; that density was also why they aliased.
# The arrays below now grow toward 2^(bits) instead: ~0.5 MiB of virgin map
# for a few hundred guards, 16 MiB at the 24-bit cap.)
#
# The exception is __AFL_CTX_BITS in the 24..32 range, which -- as the
# shim's own comment says -- scatters ids across the entire u32 space and
# would ask for up to 4 GiB here.  Ids at or above this bound go to a dict
# instead.  That path is the interpreter loop this design exists to avoid,
# but it is only reachable on a configuration whose live id count is
# already unbounded, and it stays correct there.
VIRGIN_DENSE_MAX = 1 << 24


class SharedVirgin:
    """Novelty state held in common by several :class:`ShmCoverage` tables.

    Backs ``--shared-virgin`` in multi-target mode. Holds exactly the state
    that decides "is this new": the ever-seen id set, the masked-id set and
    the (edge, hit-count bucket) virgin map. Every ShmCoverage that joins via
    :meth:`ShmCoverage.share_virgin` reads and writes these by reference, so
    an id (or bucket) observed through one target is old for all of them.

    The dense array is allocated at its final size, VIRGIN_DENSE_MAX, up
    front. ShmCoverage grows a private ``_virgin`` by rebinding it, which
    would silently detach a sharer; at full size that branch never runs.
    ``np.zeros`` is lazily committed, so untouched pages cost no memory.

    Not shared, on purpose: the per-edge maxima (PerfFuzz). They compare raw
    trip counts, which are only meaningful within one binary.
    """

    __slots__ = ("masked", "seen", "virgin", "wide")

    def __init__(self) -> None:
        self.seen: set[int] = set()
        self.masked: set[int] = set()
        self.virgin: np.ndarray = np.zeros(VIRGIN_DENSE_MAX, dtype=np.uint8)
        self.wide: dict[int, int] = {}

    def __len__(self) -> int:
        """Distinct edge ids seen across every sharer (the union)."""
        return len(self.seen)


# Multiplicative growth an edge's hit count must show over its previous
# maximum before the execution is reported as performance novelty. See
# ShmCoverage._update_max_counts for why this is not strict `>`.
MAX_COUNT_GROWTH_FACTOR = 1.5

# _fold_native's default: no fold made yet (None means the C fold refused).
_NOT_FOLDED = object()

# Budget, in stored edge ids, for ShmCoverage._known_paths (~4 B each). The
# cache is cleared when a new path would exceed it: bounded memory, one
# re-scan per path afterwards.
_KNOWN_PATH_IDS_MAX = 1 << 22


def _live_scan() -> native_scan.LiveScan | None:
    """Per-table C scan state, or None when the kernels cannot build."""
    lib = native_scan.load()
    return native_scan.LiveScan(lib) if lib is not None else None


def _atexit_weak(obj) -> None:
    """Run ``obj.cleanup()`` at exit without keeping ``obj`` alive.

    ``atexit.register(obj.cleanup)`` holds a strong ref through the bound
    method, so ``__del__`` never ran and every dropped segment stayed
    attached until exit (3 per ``Fuzzer``).
    """
    atexit.register(_cleanup_if_alive, weakref.WeakMethod(obj.cleanup))


def _cleanup_if_alive(ref: weakref.WeakMethod) -> None:
    cleanup = ref()
    if cleanup is None:
        return
    cleanup()


def _alloc_segment(size: int, what: str = "") -> tuple[int, int]:
    """Create and attach a ``size``-byte segment; return ``(shm_id, addr)``.

    Every allocation in this module wants the same four steps -- shmget,
    check, shmat, and destroy the fresh segment if the attach failed -- so
    they live here once rather than in each of the four constructors that
    used to spell them out identically.

    ``errno`` is read immediately after each failed call and before any
    other ctypes traffic, because :func:`ctypes.get_errno` returns the value
    saved by the *most recent* ``use_errno=True`` call: reading it after
    ``shmctl_rmid`` would report that call's errno instead of the attach's.
    """
    tag = f" {what}" if what else ""
    shm_id = libc_shm.shmget(size)
    if shm_id is None:
        raise OSError(f"shmget{tag} failed: {os.strerror(ctypes.get_errno())}")
    addr = libc_shm.shmat(shm_id)
    if addr is None:
        errno = ctypes.get_errno()
        libc_shm.shmctl_rmid(shm_id)
        raise OSError(f"shmat{tag} failed: {os.strerror(errno)}")
    return shm_id, addr


def _entry_struct(
    size: int, order: ByteOrder = ByteOrder.LITTLE
) -> type[ctypes.Array[ctypes.Structure]]:
    """Create a ctypes array type of ``size`` entries in the target's order."""
    base = ctypes.BigEndianStructure if order is ByteOrder.BIG else ctypes.Structure

    class _AflEntry(base):  # type: ignore[valid-type,misc]
        _fields_ = [
            ("edge_id", ctypes.c_uint32),
            ("count", ctypes.c_uint32),
        ]

    return _AflEntry * size


@tla.machine(
    state={"shm_id": tla.Kind.SEGMENT, "_ptr": tla.Kind.SEGMENT},
    model={
        "libc_shm.shmget": tla.Op.SHM_GET,
        "libc_shm.shmat": tla.Op.SHM_AT,
        "libc_shm.shmdt": tla.Op.SHM_DT,
        "libc_shm.shmctl_rmid": tla.Op.SHM_RMID,
    },
    ignore=(
        "ctypes.",
        "np.",
        "os.strerror",
        "bool",
        "str",
        "set",
        "touched_region_bytes",
        "frozenset",
        "_live_scan",
        "_ENTRY_DTYPE.newbyteorder",
        "self._register_atexit",
        "self._forget_paths",
        "self._known_paths",
        "_entry_struct",
        "EntryArr.",
        "self._fold_displacement",
        "self.on_table_loss",
        "self.entry_tags",
    ),
)
class ShmCoverage:
    """Sparse-entry SHM for edge coverage tracking.

    Allocates a shared memory segment treated as an array of
    ``{edge_id, count}`` 8-byte entries.  The target binary writes
    entries via open-addressing hashing (linear probing).  The fuzzer
    reads back entries with non-zero edge_id to discover which edges
    were hit.

    ``size`` is the number of hash table entries (AFL_MAP_SIZE convention).
    SHM layout: front header (SHM_METADATA_SIZE bytes) + edge table (size * 8 bytes).
    """

    # Instances built without __init__ (tests) take the numpy paths.
    _native: native_scan.LiveScan | None = None
    # Target byte order and its words; class defaults for the same reason.
    order = ByteOrder.LITTLE
    _u32 = ctypes.c_uint32
    _u64 = ctypes.c_uint64
    _entry_dtype = _ENTRY_DTYPE
    _word_dtype = np.dtype("<u8")

    def __init__(
        self,
        size: int = SHM_MAP_SIZE,
        touched_bitmap: bool = False,
        touched_scan: bool = False,
        order: ByteOrder = ByteOrder.LITTLE,
    ):
        self._ptr = None  # cleanup() is safe if __init__ raises
        self.shm_id = -1
        self.order = order
        self._u32, self._u64 = _WORD32[order], _WORD64[order]
        self._entry_dtype = _ENTRY_DTYPE.newbyteorder(order.value)
        self._word_dtype = np.dtype(f"{order.value}u8")
        # size = number of entries (AFL_MAP_SIZE convention)
        self.num_entries = size
        self.table_bytes = size * SIZEOF_ENTRY
        self.shm_bytes = self.table_bytes + SHM_METADATA_SIZE + SHM_TAIL_SIZE
        # touched_scan: read live edges from the bitmap instead of walking the
        # table (see _scan_touched). It owns the bitmap's per-execution clear,
        # so it implies the region.
        self.touched_scan = bool(touched_scan)
        # Called with entry_tags() just before the table's contents are
        # discarded (generation wrap wipe, resize). Lets a consumer fold the
        # per-entry last-hit tags instead of recording them every exec.
        self.on_table_loss: Callable[[np.ndarray, np.ndarray], None] | None = None
        # Probe-displacement histogram of claimed entries, folded at table
        # loss; last bin counts entries outside the window (foreign writers).
        self._disp_hist = np.zeros(self.PROBE_MAX + 1, dtype=np.int64)
        self._disp_peak = 0.0  # highest claimed / num_entries seen at a fold
        self.touched_enabled = bool(touched_bitmap) or self.touched_scan
        if self.touched_enabled:
            self.shm_bytes += touched_region_bytes(size)

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes)

        # Raw byte view for the edge table only (starts after front header)
        self._map = (ctypes.c_char * self.table_bytes).from_address(self._ptr + SHM_METADATA_SIZE)
        # Typed struct array view (starts after front header)
        EntryArr = _entry_struct(self.num_entries, order)
        self._entries = EntryArr.from_address(self._ptr + SHM_METADATA_SIZE)

        # Metadata is in the front header at self._ptr (offsets 0/8/16)
        # Distance tail at self._ptr + SHM_METADATA_SIZE + table_bytes
        self._tail = self._ptr + SHM_METADATA_SIZE + self.table_bytes
        self._bind_touched()

        self.env_id = str(self.shm_id)

        # Cumulative "ever seen" set of edge_ids (not positions)
        self._seen_edge_ids: set[int] = set()
        # Subset of _seen_edge_ids suppressed deliberately (unstable edges
        # found by seed stability calibration) rather than because they were
        # genuinely observed. Kept separately so reporting can tell the two
        # apart; _seen_edge_ids alone cannot.
        self._masked_edge_ids: set[int] = set()
        # Virgin hit-count bucket map: for each edge_id, the OR of every
        # bucket bit that edge has ever been observed in.  Indexed by
        # edge_id directly (see VIRGIN_DENSE_MAX), with a dict for ids
        # past the dense range.
        self._virgin: np.ndarray = np.zeros(0, dtype=np.uint8)
        self._virgin_wide: dict[int, int] = {}
        # --shared-virgin: set by share_virgin(). _local_ids is then the set
        # of ids THIS table has reached, kept so cumulative_edges still means
        # "edges this target covers" (what the schedulers weigh by) while
        # _seen_edge_ids means "edges any target has covered" (novelty).
        self._shared: SharedVirgin | None = None
        self._local_ids: set[int] | None = None
        # Count of (edge, bucket) pairs observed for the first time — the
        # coverage that set membership alone cannot see.  Diagnostic only.
        self.bucket_transitions: int = 0
        # Per-edge maximum hit count ever observed (PerfFuzz's signal).
        # Buckets saturate: bucket_bits() puts 129 and 10^6 in the same
        # class, so the virgin map goes quiet exactly where loop trip counts
        # become interesting. This keeps the raw maximum, which is unbounded
        # and monotone in work done. Same keying and same dense/overflow
        # split as _virgin.
        self._max_counts: np.ndarray = np.zeros(0, dtype=np.uint32)
        self._max_counts_wide: dict[int, int] = {}
        # Cumulative count of edges that set a new maximum, and the number
        # from the most recent scan (consumed by Fuzzer.fuzz_one).
        self.max_count_transitions: int = 0
        self._last_max_gain: int = 0
        # Cursor for dropped_edges_delta(): the counter is cumulative for
        # the segment, so per-execution figures come from differencing.
        self._last_dropped: int = 0
        # Last seen edge_count for O(1) fast-path in is_new_coverage
        self._last_edge_count: int = 0
        # Last seen path_hash for fast-path — catches same-count but different-edge sets
        self._last_path_hash: int = 0
        # Folded paths: (path_hash, edge_count) -> live ids of that exec.
        # A folded path cannot carry a new id, bucket or maximum, so a repeat
        # skips the scan (AFL's known trace checksum). See _scan_new.
        self._known_paths: dict[tuple[int, int], np.ndarray] = {}
        self._known_path_ids: int = 0
        # Current edge set as of the last slow-path scan. Returned by the
        # fast path instead of an empty set() when nothing changed, so
        # callers that snapshot the return value (e.g. Fuzzer._prev_edge_set)
        # get a real "same as before" set rather than a value that reads as
        # "the target fired zero edges this exec". Kept as the scan's id
        # array; the set is built on first read (see _last_ids).
        self._ids_arr: np.ndarray | None = None
        self._ids_set: set[int] | None = set()
        # What made the most recent scan report novelty, kept apart because
        # a caller that wants to confirm the novelty has to know which part
        # of it a rerun can contradict. Ids seen for the first time can be
        # phantoms (F2); an already-seen edge reaching a new hit-count bucket
        # cannot depend on one. Cleared by every scan, fast path included.
        self.last_new_ids: frozenset[int] = frozenset()
        self.last_old_bucket_novel: bool = False
        # Memo for the live-entry scan: (key, edge_ids, counts_or_None).
        # See _scan_key for what makes the key safe to reuse.
        self._scan_memo: tuple[tuple[int, int, int, int], np.ndarray, np.ndarray | None] | None = (
            None
        )
        # C gather + fold (native_scan.c); None keeps the numpy paths.
        # They read host-order words, so a big-endian target takes numpy.
        self._native = _live_scan() if order is ByteOrder.LITTLE else None

        self.total_edges = 0
        self.cumulative_edges = 0
        # Vestigial since resize() stopped zeroing cumulative_edges: the
        # counter is monotonic now, so peak == current. Kept because
        # stats.py reads it, and because it stays correct either way.
        self._peak_cumulative_edges: int = 0
        self._register_atexit()

    # -- Touched-slot bitmap ----------------------------------------------

    def _bind_touched(self) -> None:
        """(Re)derive the bitmap's address and word count from the current segment."""
        self.touched_words = (self.num_entries + 63) // 64 if self.touched_enabled else 0
        self._touched_ptr = self._tail + SHM_TAIL_SIZE if self.touched_enabled else 0

    @property
    def touched_supported(self) -> bool:
        """True once a target has attached and announced it fills the bitmap."""
        if not self.touched_enabled or self._ptr is None:
            return False
        return ctypes.string_at(self._touched_ptr, SHM_TOUCHED_HEADER) == SHM_TOUCHED_MAGIC

    def _touched_view(self) -> np.ndarray:
        if not self.touched_enabled:
            raise RuntimeError("touched bitmap not enabled for this segment")
        buf = (ctypes.c_char * (self.touched_words * 8)).from_address(
            self._touched_ptr + SHM_TOUCHED_HEADER
        )
        return np.frombuffer(buf, dtype=self._word_dtype, count=self.touched_words)

    def touched_clear(self) -> None:
        """Zero the bits. The header (the shim's announcement) is left alone."""
        if not self.touched_enabled:
            raise RuntimeError("touched bitmap not enabled for this segment")
        ctypes.memset(self._touched_ptr + SHM_TOUCHED_HEADER, 0, self.touched_words * 8)

    def touched_snapshot(self) -> np.ndarray:
        """Copy of the bitmap words; later executions cannot change it."""
        words = self._touched_view()
        return words.astype(np.uint64) if self.order is ByteOrder.BIG else words.copy()

    def _touched_slots(self) -> np.ndarray:
        """Ascending slot indices whose bit is set: the candidates for a scan.

        Coarse on 64-bit words, then per set bit inside the surviving words.
        The mode is picked once from the densest word: up to
        ``_LOWBIT_MAX_POP`` bits, round r strips each word's lowest bit into
        column r (``w & -w``, index = popcount(low - 1)), so the row-major
        read is already ascending -- no sort. Denser, whole words are
        unpacked. Ascending order is the order ``flatnonzero`` over the table
        yields, so callers see the same arrays either way. Padding bits past
        ``num_entries`` are dropped.
        """
        words = self._touched_view()
        nz = np.flatnonzero(words)
        # Fold the per-exec clear into the scan: zero each word as it is
        # consumed, so there is no separate reset sweep on the hot path.
        words[:] = 0
        if nz.size == 0:
            return nz

        n = self.num_entries
        w = words[nz]
        if self.order is ByteOrder.BIG:
            w = w.astype(np.uint64)  # viewed as bytes below
        pop = np.bitwise_count(w)
        rounds = int(pop.max())
        if rounds > _LOWBIT_MAX_POP:
            p = np.flatnonzero(np.unpackbits(w.view(np.uint8), bitorder="little"))
            slots = nz[p >> 6] * 64 + (p & 63)
            return slots[slots < n]

        # One column per round; columns past a word's popcount are junk and
        # masked out after (cheaper than a per-round where).
        base = nz * 64
        out = np.empty((nz.size, rounds), dtype=np.int64)
        for r in range(rounds):
            low = w & -w
            out[:, r] = base + np.bitwise_count(low - _ONE)
            w ^= low

        slots = out[np.arange(rounds) < pop[:, None]]
        return slots[slots < n]

    def slot_edge_ids(self, words: np.ndarray) -> np.ndarray:
        """Edge ids stored in the slots whose bit is set in *words*."""
        bits = np.unpackbits(np.ascontiguousarray(words).view(np.uint8), bitorder="little")
        slots = np.flatnonzero(bits[: self.num_entries])
        table = np.frombuffer(self._map, dtype=self._entry_dtype, count=self.num_entries)
        ids = table["edge_id"][slots].astype(np.uint32, copy=False)
        return ids[ids != 0]

    # ── Properties (compat shim) ────────────────────────────────────────
    @property
    def size(self) -> int:
        """Return the number of hash table entries (AFL_MAP_SIZE convention)."""
        return self.num_entries

    # ── Reading ──────────────────────────────────────────────────────────

    def _active_columns(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the edge_id column for entries live in the current generation.

        Masking the *struct* array (as this used to) makes numpy gather whole
        8-byte entries and then slice the column back out, so every scan copied
        the count field too. Selecting the column first means the boolean take
        moves only the 4-byte ids -- and the count column is read as a strided
        view rather than materialized.

        Torn reads: the mask is computed from one pass over the live mapping,
        but ``eid[mask]`` and ``cnt[mask]`` are two separate gathers, so the
        two columns can come from slightly different instants while the target
        is still writing. The old single ``arr[mask]`` gather sampled both
        fields together and so had a narrower window.

        This is accepted rather than fixed. The consumers tolerate it: an
        id/count pair that is torn yields a count for an edge that is real
        (edge_id is written before count by the shim, and a zero edge_id is
        masked out either way), which at worst mis-buckets one hit count for
        one execution -- and _update_virgin_buckets is already written to
        survive a new edge whose count reads as 0, exactly this case. Closing
        the window entirely means either taking the struct gather back (undoes
        the 1.59x and 26% peak-memory win this method exists for) or
        double-buffering the map, which is a much larger change. Revisit if
        coverage ever proves irreproducible across identical runs.
        """
        return self._scan(need_counts=True)

    def _active_edge_ids(self) -> np.ndarray:
        """Live edge_id column only (callers that don't need hit counts).

        Takes the ids-only path when the memo is cold, for the reason it
        always has: materializing the count column and discarding it costs
        the same bytes the old struct gather did. When the memo is warm it
        reuses whatever that scan produced, ids included.
        """
        return self._scan(need_counts=False)[0]

    def _scan_key(self) -> tuple[int, int, int, int]:
        """Identity of the current table contents, from O(1) header reads.

        Same invariant the ``_check_new_coverage`` fast path already relies
        on: the shim advances path_hash on *every* edge fire -- new slot,
        count bump, and full-table miss alike -- so an unchanged
        (edge_count, path_hash) pair means no entry moved. ``record_edge``,
        the Python-side writer, maintains both headers for exactly this
        reason. Generation covers ``reset_edge_map``, which invalidates the
        whole table without touching it, and num_entries covers ``resize``,
        which replaces the mapping underneath.
        """
        return (
            self.read_edge_count(),
            self.read_path_hash(),
            self.read_generation(),
            self.num_entries,
        )

    def _scan(self, need_counts: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """Live (edge_id, count) columns, memoized per table state.

        Two changes over masking the full table on every call:

        1. Sparse first. The table is sized for the target's guard count but
           a single execution lights a small fraction of it -- 1.8k live of
           262k entries on an FFmpeg run, 0.7% occupancy. Taking
           ``flatnonzero`` on the id column and applying the generation test
           to those ~1.8k survivors replaces three full-width temporaries
           with one, and measures 1234us -> 707us per scan at that shape.

        2. Memoized. ``_check_new_coverage`` and ``get_edge_ids`` are each
           called about once per execution and were scanning the same
           unchanged table back to back. Keying the result on _scan_key
           makes the second call free.

        The memo is bypassed entirely when path_hash reads 0, which is the
        same carve-out the fast path documents: edge_count alone counts
        new-slot insertions and is blind to multiplicity, so a table built by
        hand in a test can change its counts without moving the key. A live
        target that ran at all has a non-zero hash.
        """
        key = self._scan_key()
        memoizable = key[1] != 0
        if memoizable and self._scan_memo is not None:
            cached_key, ids, counts = self._scan_memo
            if cached_key == key and (counts is not None or not need_counts):
                return ids, counts

        if self._native is not None:
            ids, counts = self._scan_native()
            counts = counts if need_counts else None
        elif self.touched_scan and self.touched_supported:
            # --touched-scan: the shim's bitmap names the slots this
            # generation wrote, so only those are read.
            arr = np.frombuffer(self._map, dtype=self._entry_dtype, count=self.num_entries)
            eid = arr["edge_id"]
            occupied = self._touched_slots()
            live_ids = eid[occupied]
            live_counts = arr["count"][occupied]
            if self.order is ByteOrder.BIG:
                live_ids, live_counts = live_ids.astype(np.uint32), live_counts.astype(np.uint32)
            live = (((live_counts >> 24) & 0xFF) == self.read_generation()) & (live_ids != 0)
            ids = live_ids[live]
            counts = live_counts[live] if need_counts else None
        else:
            _, ids, counts = _live_entries(
                self._map, self.num_entries, self.read_generation(), self.order
            )
            if not need_counts:
                counts = None

        if memoizable:
            self._scan_memo = (key, ids, counts)
        return ids, counts

    def _scan_native(self) -> tuple[np.ndarray, np.ndarray]:
        """``_scan``'s gather in one C call: the table walk or the touched bitmap."""
        table, gen = self._ptr + SHM_METADATA_SIZE, self.read_generation()
        if self.touched_scan and self.touched_supported:
            words = self._touched_ptr + SHM_TOUCHED_HEADER
            return self._native.live_touched(
                table, self.num_entries, gen, words, self.touched_words
            )
        return self._native.live(table, self.num_entries, gen)

    def _scan_with_positions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Live (position, edge_id, count) columns for the matrix analyses.

        ``position`` is the SHM slot index the live edge occupies -- the
        ``edge_pos`` of the (pos, id, count) matrices.  The shim derives it
        by linear probing from ``home = home_slot(edge_id, num_entries)``, so
        ``position == home + displacement`` with displacement in
        ``[0, PROBE_MAX)``.

        Analysis-only: un-memoized so it always reads the table fresh.
        ``_scan`` stays the production hot path; this method only exists
        because the edge-matrix tool needs the slot index that ``_scan``
        deliberately discards.
        """
        return _live_entries(self._map, self.num_entries, self.read_generation(), self.order)

    def get_edge_ids(self) -> set[int]:
        """Return set of non-zero edge_ids currently in the hash table.

        Uses numpy for zero-copy vectorized scan — avoids per-entry
        Python loop overhead. Filters by generation so stale entries from
        previous resets are ignored.
        """
        return set(self._active_edge_ids().tolist())

    def edge_id_array(self) -> np.ndarray:
        """Live edge ids as a sorted uint32 copy.

        ~1/15 the bytes of ``get_edge_ids`` for per-seed storage (cmin), and
        sorted so equal coverage gives equal ``tobytes()``.
        """
        return np.sort(self._active_edge_ids()).astype(np.uint32, copy=False)

    def has_edge(self, edge_id: int) -> bool:
        """Whether *edge_id* fired in the current table (no set built)."""
        return bool((self._active_edge_ids() == edge_id).any())

    def share_virgin(self, shared: SharedVirgin) -> None:
        """Join *shared*: from now on novelty is judged against its union.

        Whatever this table already holds is folded in first, so joining
        late loses nothing. ``cumulative_edges`` keeps counting the ids this
        table itself reaches (an id another target saw first still counts
        here the first time this target fires it).
        """
        if self._shared is shared:
            return
        if self._shared is not None:
            raise ValueError("ShmCoverage already shares a virgin store")
        local = set(self._seen_edge_ids)
        shared.seen |= local
        shared.masked |= self._masked_edge_ids
        n = self._virgin.size
        if n:
            np.bitwise_or(shared.virgin[:n], self._virgin, out=shared.virgin[:n])
        for eid, bits in self._virgin_wide.items():
            shared.wide[eid] = shared.wide.get(eid, 0) | bits
        self._seen_edge_ids = shared.seen
        self._masked_edge_ids = shared.masked
        self._virgin = shared.virgin
        self._virgin_wide = shared.wide
        self._local_ids = local
        self._shared = shared

    def _note_local(self, ids) -> None:
        """Count the ids in *ids* this table has not reached before."""
        local = self._local_ids
        assert local is not None
        fresh = ids - local
        if fresh:
            local |= fresh
            self.cumulative_edges += len(fresh)
            self._peak_cumulative_edges = max(self._peak_cumulative_edges, self.cumulative_edges)

    # -- Persistable novelty state ----------------------------------------

    NOVELTY_STATE_VERSION = 1

    def export_novelty(self) -> dict | None:
        """Snapshot what decides "is this new", for ``--resume``.

        The tracker's edge set survives a resume but this map does not, so a
        resumed run starts with an empty virgin map and every early mutant
        reads as new coverage until seed calibration re-runs the corpus to
        refill it. Persisting the map removes that dependency.

        Sparse on purpose: the dense arrays are mostly zero, so only occupied
        indices are stored. Plain lists, not ndarrays: the state store's
        sanitised reader refuses numpy's buffer reconstructor and drops the
        whole section, so an array payload would silently never persist. Returns None when the novelty store is shared
        across targets (``--shared-virgin``): that state belongs to the
        union, not to this table, and is not persisted.
        """
        if self._shared is not None:
            return None
        vidx = np.flatnonzero(self._virgin)
        midx = np.flatnonzero(self._max_counts)
        return {
            "version": self.NOVELTY_STATE_VERSION,
            "seen": sorted(self._seen_edge_ids),
            "masked": sorted(self._masked_edge_ids),
            "virgin_idx": vidx.tolist(),
            "virgin_bits": self._virgin[vidx].tolist(),
            "virgin_wide": {int(k): int(v) for k, v in self._virgin_wide.items()},
            "max_idx": midx.tolist(),
            "max_val": self._max_counts[midx].tolist(),
            "max_wide": {int(k): int(v) for k, v in self._max_counts_wide.items()},
            "cumulative_edges": int(self.cumulative_edges),
            "peak_cumulative_edges": int(self._peak_cumulative_edges),
            "bucket_transitions": int(self.bucket_transitions),
            "max_count_transitions": int(self.max_count_transitions),
        }

    def import_novelty(self, state: object) -> bool:
        """Load a snapshot from :meth:`export_novelty` into a pristine table.

        All-or-nothing: the payload is validated in full before anything is
        assigned, so a malformed or tampered state leaves the table exactly
        as it was and returns False. Also refuses a table that has already
        observed anything, or one that shares its store, since merging into
        either would mix two sources of "seen".
        """
        if self._shared is not None or self._seen_edge_ids or self.cumulative_edges:
            return False
        try:
            if not isinstance(state, dict) or state.get("version") != self.NOVELTY_STATE_VERSION:
                return False
            seen = {int(x) for x in np.asarray(state["seen"]).tolist()}
            masked = {int(x) for x in np.asarray(state["masked"]).tolist()}
            vidx = np.asarray(state["virgin_idx"], dtype=np.int64)
            vbits = np.asarray(state["virgin_bits"], dtype=np.uint8)
            midx = np.asarray(state["max_idx"], dtype=np.int64)
            mval = np.asarray(state["max_val"], dtype=np.uint32)
            if vidx.shape != vbits.shape or midx.shape != mval.shape:
                return False
            if vidx.ndim != 1 or midx.ndim != 1:
                return False
            for idx in (vidx, midx):
                if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= VIRGIN_DENSE_MAX):
                    return False
            vwide = {int(k): int(v) & 0xFF for k, v in dict(state["virgin_wide"]).items()}
            mwide = {int(k): int(v) for k, v in dict(state["max_wide"]).items()}
            cumulative = int(state["cumulative_edges"])
            peak = int(state["peak_cumulative_edges"])
            transitions = int(state["bucket_transitions"])
            max_transitions = int(state["max_count_transitions"])
            if min(cumulative, peak, transitions, max_transitions) < 0:
                return False
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

        def grown(hi: int) -> int:
            return 1 << max(10, (hi - 1).bit_length())

        virgin = np.zeros(grown(int(vidx.max()) + 1) if vidx.size else 0, dtype=np.uint8)
        virgin[vidx] = vbits
        maxima = np.zeros(grown(int(midx.max()) + 1) if midx.size else 0, dtype=np.uint32)
        maxima[midx] = mval

        # A masked id is, by construction, also a seen one (mask_edges folds
        # it in); enforce it so a hand-edited state cannot un-see a mask.
        self._seen_edge_ids.update(seen | masked)
        self._masked_edge_ids.update(masked)
        self._virgin = virgin
        self._virgin_wide = vwide
        self._max_counts = maxima
        self._max_counts_wide = mwide
        self.cumulative_edges = cumulative
        self._peak_cumulative_edges = max(peak, cumulative)
        self.bucket_transitions = transitions
        self.max_count_transitions = max_transitions
        return True

    def reject_phantoms(self, edge_ids) -> int:
        """Withdraw ids this scan counted as new but a rerun did not reproduce.

        Masks them (see :meth:`mask_edges`) and takes back what the scan
        added to ``cumulative_edges`` and the fast-path snapshot, so the edge
        count a report shows is not inflated by ids that were never edges.
        Only ids the *last* scan counted as new are retracted; an id already
        withdrawn, or one this scan did not add, changes nothing. Returns the
        number retracted.
        """
        ids = {int(e) for e in edge_ids}
        counted = ids & self.last_new_ids
        self.mask_edges(ids)
        self.cumulative_edges -= len(counted)
        self.last_new_ids = self.last_new_ids - counted
        self._last_ids = self._last_ids - ids
        return len(counted)

    def mask_edges(self, edge_ids) -> int:
        """Suppress *edge_ids* from ever counting as new coverage again.

        Used by seed stability calibration: an edge that fires on some runs
        of an identical input and not others is nondeterministic (ASLR-,
        time-, or uninitialized-memory-dependent), and left alone it is an
        endless supply of "new" coverage that permanently absorbs mutation
        energy.

        Implemented by folding the ids into the already-seen set rather than
        by a separate exclusion list checked on every scan, so the hot path
        cost is unchanged. Returns the number of ids this call newly masked.

        Masks the edge's hit-count buckets too, not just its id. Novelty has
        two sources -- an unseen edge id and an unseen (edge, count-bucket)
        pair -- and suppressing only the first leaves the edge free to
        re-register as new coverage every time its trip count crosses a
        bucket boundary, which for a nondeterministic edge is exactly what
        keeps happening. All eight buckets are marked: the edge is unstable,
        so no count of it is trustworthy evidence.
        """
        ids = {int(e) for e in edge_ids}
        newly = ids - self._seen_edge_ids
        self._seen_edge_ids.update(ids)
        self._masked_edge_ids.update(ids)
        # Cached ids may hold what a mask or reject_phantoms withdraws.
        self._forget_paths()

        # Mark every bucket for each masked edge as already visited.
        # bucket_bits() yields a one-hot bit per count class, so 0xFF is
        # "every class seen".
        for eid in ids:
            if eid < self._virgin.size:
                self._virgin[eid] = 0xFF
            elif eid < VIRGIN_DENSE_MAX:
                hi = eid + 1
                grown = np.zeros(hi, dtype=np.uint8)
                grown[: self._virgin.size] = self._virgin
                self._virgin = grown
                self._virgin[eid] = 0xFF
            else:
                self._virgin_wide[eid] = 0xFF

        # Saturate the maxima too, for the reason the buckets are marked: an
        # edge whose trip count varies run-to-run on identical input is an
        # endless supply of "new maximum", and would absorb mutation energy
        # through the performance-novelty path even with its buckets closed.
        # 0xFFFFFF is the shim's count ceiling, so nothing can exceed it.
        for eid in ids:
            if eid >= VIRGIN_DENSE_MAX:
                self._max_counts_wide[eid] = 0xFFFFFF
                continue
            if eid >= self._max_counts.size:
                grown = np.zeros(1 << max(10, eid.bit_length()), dtype=np.uint32)
                grown[: self._max_counts.size] = self._max_counts
                self._max_counts = grown
            self._max_counts[eid] = 0xFFFFFF
        return len(newly)

    @property
    def masked_edges(self) -> set[int]:
        """Edge ids suppressed by :meth:`mask_edges`, for reporting."""
        return set(self._masked_edge_ids)

    def get_edge_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Live ``(edge_ids, counts)`` columns, without building a dict.

        Same entries and generation filter as :meth:`get_edge_counts`, for
        callers that feed numpy (``EdgeTracker.absorb_redundant_arrays``) and
        would otherwise pay for a 25k-entry Python dict they immediately
        flatten again.
        """
        active_ids, active_counts = self._active_columns()
        return active_ids, (active_counts & 0xFFFFFF).astype(np.int64)

    def get_edge_counts(self) -> dict[int, int]:
        """Return {edge_id: count} for all non-empty entries.

        Filters by generation so stale entries from previous resets are
        ignored. Strips the generation byte from the returned counts.
        """
        active_ids, active_counts = self._active_columns()
        counts = active_counts & 0xFFFFFF
        # .tolist() converts numpy uint32 to plain Python ints
        return dict(zip(active_ids.tolist(), counts.tolist(), strict=False))

    # ── Reset ────────────────────────────────────────────────────────────

    def reset_edge_map(self):
        """Bump the generation counter in the SHM diag field.

        Replaces the old per-execution memset with an O(1) generation bump.
        Stale entries are filtered by the slow path on the next read.
        Also zeroes the distance tail so a stale sum/count from a previous
        execution can never be misread.

        Wipes the whole table on generation wrap.  The tag is 8 bits, so it
        repeats every 256 resets, and an entry keeps the tag of the last
        execution in which its edge fired.  An edge that fired once and then
        went quiet therefore reads as live again exactly 256 resets later --
        a ghost edge, credited to an execution that never reached that code.
        Measured before this wipe existed here: plant one edge, then reset
        repeatedly, and it reappears in ``get_edge_ids()`` at N = 256, 512,
        768 ...  Every consumer of the live set is downstream of that:
        ``has_new_coverage`` gates corpus admission, and the bandit
        schedulers are rewarded on edges discovered.

        ``__afl_map_reset`` (``afl_shim.c``) already contained exactly
        this wipe, with the same reasoning -- but that function has never had
        a caller, so the wipe sat on a dead path while the live reset is this
        one.  Fixing it here rather than by calling into C keeps a single
        writer of the header, which is the invariant the shmat/header-clobber
        fix established.

        Cost is one ``table_bytes`` memset per 256 resets: ~86.9us amortised
        over 256 executions at the default 65,536-entry map, ~0.34us each,
        against the ~2.2us the generation scheme saves on every execution.
        The win that motivated generation tagging is kept; only the aliasing
        is paid for.

        The wipe happens when the counter returns to 0, which is the one
        point covering every entry written under any prior tag.  It is safe
        against the read fast path: entry re-insertion bumps the header's
        cumulative ``edge_count`` (``__afl_slot_claim``), so the next scan sees
        a changed count and takes the slow path rather than trusting
        ``_last_ids``.
        """
        gen = self.read_generation()
        new_gen = (gen + 1) & 0xFF
        if new_gen == 0:
            # Before the bump: the consumer dates tags against the window's
            # own generations, which the header still reports.
            self._notify_table_loss()
        self._u32.from_address(self._ptr + SHM_GENERATION_OFFSET).value = new_gen
        if new_gen == 0:
            ctypes.memset(self._ptr + SHM_METADATA_SIZE, 0, self.table_bytes)
        ctypes.memset(self._tail, 0, SHM_TAIL_SIZE)
        # Bitmap is cleared as it is scanned (see _touched_slots), so no
        # separate reset sweep is needed here.

    # ── AFLGo distance tail (per-execution average distance) ────────────

    def read_distance_tail(self) -> tuple[int, int]:
        """Read (dist_sum, dist_count) written by the shim's distance channel.

        Average distance = dist_sum / dist_count / 100 (distances are
        stored scaled by 100 as integers).  Returns (0, 0) when the
        target was not built with the distance table.
        """
        dist_sum = self._u64.from_address(self._tail).value
        dist_count = self._u64.from_address(self._tail + 8).value
        return dist_sum, dist_count

    # ── Metadata (stack depth + path hash + edge count) ────────────────

    # ── Generation word (offset 4) ──────────────────────────────────────
    #
    # The stale-entry tag, owned by this side and read by the shim on every
    # edge fire to stamp what it writes (see read_generation below).
    #
    # The saturating dropped-edge count has its own address, offset 24
    # (SHM_DROP_OFFSET). It is the only honest occupancy signal available.
    # Every other measure -- len(_seen_edge_ids), EdgeTracker._global_edge_hits,
    # bitmap_density() -- is computed from edges that made it INTO the table,
    # so a table so full it is losing edges reads as under-occupied from
    # here. Reading occupancy alone, the fuzzer concludes the map is fine
    # exactly when it is at its worst.

    GEN_MASK = 0xFF
    # Must equal __AFL_PROBE_MAX in adapters/afl_shim.c. The C shim bounds
    # both lookup and insertion to this many slots; record_edge() below is a
    # mirror of that loop, so an unbounded mirror would place edges the shim
    # could never find (and vice versa).
    PROBE_MAX = 64
    # Must equal __AFL_DROP_MAX in adapters/afl_shim.c.
    DROP_MAX = 0xFFFFFFFFFFFFFFFF

    def read_dropped_edges(self) -> int:
        """Edges lost to a full table, cumulative over the run.

        Any non-zero value means the map is too small for this target and
        coverage is being silently discarded -- permanently, not delayed.
        Every other occupancy measure (len(_seen_edge_ids),
        EdgeTracker._global_edge_hits, bitmap_density()) is computed from
        edges that made it INTO the table, so a table so full it is losing
        edges reads as under-occupied from here. Reading occupancy alone,
        the fuzzer concludes the map is fine exactly when it is at its worst.

        Non-consuming, deliberately: four reporting sites call this on the
        stats interval, and a consuming read would silently steal readings
        from ``dropped_edges_delta()`` -- making the accuracy of a
        per-execution decision depend on whether a stats tick landed in
        between.
        """
        return self._u64.from_address(self._ptr + SHM_DROP_OFFSET).value

    def dropped_edges_delta(self) -> int:
        """Drops since the previous call — i.e. for the execution just run.

        The question a per-execution decision needs, and the one the old
        16-bit packed counter could not answer at all: it pinned at 65,535
        after 34 executions on a saturating target, and a pinned counter has
        no derivative.

        A truncated edge set is not merely incomplete, it is *misleading*.
        Which edges lose their slot depends on arrival order against
        whatever the previous execution left in the table (reset_edge_map
        bumps a tag, it does not clear), so the same input run twice can
        report different edge sets with no nondeterminism in the target
        whatsoever. Measured on an 8192-entry table with a fixed 4000-guard
        sequence and only the prior occupancy differing: three runs shared
        819 edges out of a 2,507-edge union, making 1,688 perfectly
        reproducible edges look unstable.

        Single cursor, so this is a single-consumer channel: whoever calls
        it consumes the interval. Reporting paths use read_dropped_edges().
        """
        raw = self.read_dropped_edges()
        delta = raw - self._last_dropped
        if delta < 0:
            # resize() rebinds the segment and a caller may clear the word;
            # never report a negative interval, never a spurious huge one.
            delta = raw
        self._last_dropped = raw
        return delta

    def _entry_words(self) -> np.ndarray:
        """Every entry as ``count << 32 | edge_id``."""
        words = np.frombuffer(self._map, dtype="<u8", count=self.num_entries)
        return _guest_words(words) if self.order is ByteOrder.BIG else words

    def entry_tags(self) -> tuple[np.ndarray, np.ndarray]:
        """``(edge_id, generation tag)`` of every claimed entry, live or stale.

        The tag is the generation of the last execution that hit the entry,
        so within one wrap window it dates each edge's last hit.
        """
        words = self._entry_words()
        ids = words.astype(np.uint32)
        claimed = ids != 0
        tags = (words[claimed] >> np.uint64(56)).astype(np.uint8)
        return ids[claimed], tags

    def _table_displacement(self) -> tuple[np.ndarray, float]:
        """Displacement histogram and load of the claimed entries now in the table."""
        ids = self._entry_words().astype(np.uint32)
        slots = np.flatnonzero(ids)
        disp = displacements(slots, ids[slots], self.num_entries)

        # Out-of-window entries share the overflow bin instead of widening it.
        hist = np.bincount(np.minimum(disp, self.PROBE_MAX), minlength=self.PROBE_MAX + 1)
        return hist, slots.size / self.num_entries

    def displacement_histogram(self) -> tuple[np.ndarray, float]:
        """``(hist, peak_load)`` over every folded table plus the current one.

        ``hist[d]`` counts claimed entries ``d`` slots past their home;
        ``hist[PROBE_MAX]`` counts entries outside the probe window.
        """
        hist, load = self._table_displacement()
        return self._disp_hist + hist, max(self._disp_peak, load)

    def _fold_displacement(self) -> None:
        hist, load = self._table_displacement()
        self._disp_hist += hist
        self._disp_peak = max(self._disp_peak, load)

    def _notify_table_loss(self) -> None:
        self._fold_displacement()
        if self.on_table_loss is not None:
            self.on_table_loss(*self.entry_tags())

    def read_generation(self) -> int:
        """Stale-entry tag (offset 4), owned by this side.

        Incremented by reset_edge_map() so entries left by earlier
        executions are identifiable without memsetting the whole table. The
        shim reads it on every edge fire to stamp what it writes.

        Only the low 8 bits are meaningful: the tag is stored in each
        entry's `count` high byte, and an 8-byte entry has no room for more.
        """
        return self._u32.from_address(self._ptr + SHM_GENERATION_OFFSET).value & self.GEN_MASK

    def drop_counter_saturated(self) -> bool:
        """True when the counter has pinned and is no longer a magnitude.

        Kept for reporting honesty rather than because it is reachable: at
        2^64 this needs more drops than any campaign can produce. The
        16-bit predecessor reached its ceiling after 34 executions.
        """
        return self.read_dropped_edges() >= self.DROP_MAX

    def _note_drop(self) -> None:
        """Increment the drop counter — mirrors the shim's __afl_note_drop().

        Used by ``record_edge()``, this module's stand-in for the shim's
        insertion path. Saturates rather than wrapping: a wrap would read as
        zero drops, which is the self-masking the counter exists to prevent.
        """
        word = self._u64.from_address(self._ptr + SHM_DROP_OFFSET)
        if word.value != self.DROP_MAX:
            word.value += 1

    def reset_dropped_edges(self) -> None:
        """Zero the drop counter.

        Called after a resize: drops recorded against the old table are not
        evidence about the new one, and leaving the count standing would
        keep every drop-driven decision permanently latched on.
        """
        self._u64.from_address(self._ptr + SHM_DROP_OFFSET).value = 0
        self._last_dropped = 0

    def reset_diag(self) -> None:
        """Deprecated alias for reset_dropped_edges().

        Retained because callers outside this module use the old name; the
        drop count no longer shares a word with anything, so clearing it is
        all this ever did.
        """
        self.reset_dropped_edges()

    def read_stack_depth(self) -> int:
        """Read the stack depth value from the SHM front header (offset 0).

        The C shim writes the max stack depth (in bytes) here from the
        frame address at each edge callback. Returns 0 for builds with no
        per-edge callback (inline-8bit-counters, inline-bool-flag).
        """
        return self._u32.from_address(self._ptr).value

    def read_path_hash(self) -> int:
        """Read the rolling path hash from the SHM front header (offset 8).

        The C shim maintains: path_hash = path_hash * 31 ^ edge_id
        Returns the 64-bit hash value.
        """
        return self._u64.from_address(self._ptr + 8).value

    def read_edge_count(self) -> int:
        """Read the monotonic edge count from the SHM front header (offset 16).

        The C shim increments this counter on each new-slot insertion.
        A changed value means a slot was claimed this iteration: a new edge,
        or a known one re-claiming after a wrap wipe. Change signal only, not
        a distinct-edge count.  Returns 0 when no edges were recorded.
        """
        return self._u64.from_address(self._ptr + 16).value

    def active_edge_count(self) -> int:
        """Distinct edges live in the current execution's table.

        Unlike ``read_edge_count`` (header, cumulative across executions) this
        is per-execution: stale generations are filtered out.
        """
        return int(self._active_edge_ids().size)

    def read_metadata(self) -> tuple[int, int, int]:
        """Read all metadata from the front header.

        Returns:
            (stack_depth, path_hash, edge_count) tuple.
        """
        return self.read_stack_depth(), self.read_path_hash(), self.read_edge_count()

    def compute_path_hash_from_edges(self, edge_ids: set[int]) -> int:
        """Compute a rolling path hash from edge IDs (Python fallback).

        Uses the same formula as honggfuzz: hash = hash * 31 ^ edge_id
        for deterministic ordering via sorted edge IDs.

        Args:
            edge_ids: Set of edge IDs from the current iteration.

        Returns:
            64-bit path hash.
        """
        h = 0
        for eid in sorted(edge_ids):
            h = (h * 31) ^ eid
        return h & 0xFFFFFFFFFFFFFFFF

    # ── Hit-count bucketing ─────────────────────────────────────────────
    #
    # Set membership answers "was this edge ever hit". It cannot answer
    # "was this edge ever hit THIS MANY times", and that second question is
    # the mechanism by which AFL crosses loop-count-guarded branches:
    # `if (n > 16)`, buffer-growth paths, parser backtrack limits. An input
    # driving a loop twice and one driving it 128 times produce the same
    # edge set and, without bucketing, the same verdict.
    #
    # The bucket ladder lives in core/count_class.py. Here we keep the
    # virgin map: edge_id -> OR of every bucket bit seen for that edge.

    def _fold_buckets(self, ids: np.ndarray, counts: np.ndarray, new: set[int]) -> bool:
        """Fold this scan into the virgin map; say whether an OLD edge moved.

        ``new`` are the ids seen for the first time. A brand-new id always
        occupies a fresh bucket, so folding everything at once cannot tell a
        real bucket event from the bucket that comes with a new id. When there
        are new ids the fold is split, so that answer is available; it is the
        same fold either way, and the common no-new-id scan takes one call.
        """
        if not new:
            return self._update_virgin_buckets(ids, counts)
        is_new = np.isin(ids, np.fromiter(new, dtype=ids.dtype, count=len(new)))
        old_moved = self._update_virgin_buckets(ids[~is_new], counts[~is_new])
        self._update_virgin_buckets(ids[is_new], counts[is_new])
        return old_moved

    def _update_virgin_buckets(self, edge_ids: np.ndarray, counts: np.ndarray) -> bool:
        """Fold this execution's hit counts into the virgin bucket map.

        Args:
            edge_ids: uint32 edge ids of the active (non-empty) entries.
            counts: matching uint32 raw hit counts.

        Returns:
            True when at least one (edge, bucket) pair was seen for the
            first time — i.e. this execution found coverage that the
            edge-id set alone would have called old.
        """
        bits = bucket_bits(counts)
        occupied = bits != 0
        if not occupied.any():
            # Every active entry has count 0. The C shim never writes such
            # an entry (a claimed slot starts at 1), so this is either a
            # hand-built table in a test or a torn read.
            return False
        eids = np.asarray(edge_ids, dtype=np.uint32)[occupied]
        bits = bits[occupied]

        found = False
        # One max() answers both the range check and the growth size.
        hi = int(eids.max()) + 1
        if hi > VIRGIN_DENSE_MAX:
            in_range = eids < VIRGIN_DENSE_MAX
            found = self._update_virgin_overflow(eids[~in_range], bits[~in_range])
            eids, bits = eids[in_range], bits[in_range]
            if eids.size == 0:
                return found
            hi = int(eids.max()) + 1

        if hi > self._virgin.size:
            grown = np.zeros(1 << max(10, (hi - 1).bit_length()), dtype=np.uint8)
            grown[: self._virgin.size] = self._virgin
            self._virgin = grown

        prev = self._virgin[eids]
        fresh = bits & ~prev
        if not fresh.any():
            return found
        self.bucket_transitions += int(np.count_nonzero(fresh))
        # edge_ids are unique within the table — the shim's probe gives each
        # edge exactly one slot — so this fancy-indexed store has no
        # duplicate targets and is not order-dependent.
        self._virgin[eids] = prev | bits
        return True

    def _update_virgin_overflow(self, eids: np.ndarray, bits: np.ndarray) -> bool:
        """Virgin update for edge ids past the dense array's range.

        Unreachable under any default build; see VIRGIN_DENSE_MAX.
        """
        found = False
        for eid, bit in zip(eids.tolist(), bits.tolist(), strict=False):
            prev = self._virgin_wide.get(eid, 0)
            if bit & ~prev:
                self._virgin_wide[eid] = prev | bit
                self.bucket_transitions += 1
                found = True
        return found

    def _update_max_counts(self, edge_ids: np.ndarray, counts: np.ndarray) -> int:
        """Fold this execution's hit counts into the per-edge maxima.

        Args:
            edge_ids: uint32 edge ids of the active (non-empty) entries.
            counts: matching raw hit counts, generation bits already masked.

        Returns:
            Number of edges whose maximum grew by at least
            :data:`MAX_COUNT_GROWTH_FACTOR`.

        An edge seen for the first time (previous max 0) is deliberately not
        reported: that input is already new coverage by set membership, and
        counting it here would double-credit it.  Requiring multiplicative
        rather than strictly-greater growth bounds the number of times a
        single edge can report — ``log_1.5(2^24) < 40`` over an entire run —
        which matters because each report admits an input to the corpus.
        Strict ``>`` (PerfFuzz's rule) admits on every ``+1``, which on a
        counted loop is one admission per iteration.
        """
        eids = np.asarray(edge_ids, dtype=np.uint32)
        cnts = np.asarray(counts, dtype=np.uint32)
        if eids.size == 0:
            return 0

        gained = 0
        # One max() answers both the range check and the growth size.
        hi = int(eids.max()) + 1
        if hi > VIRGIN_DENSE_MAX:
            in_range = eids < VIRGIN_DENSE_MAX
            gained = self._update_max_overflow(eids[~in_range], cnts[~in_range])
            eids, cnts = eids[in_range], cnts[in_range]
            if eids.size == 0:
                return gained
            hi = int(eids.max()) + 1

        if hi > self._max_counts.size:
            grown = np.zeros(1 << max(10, (hi - 1).bit_length()), dtype=np.uint32)
            grown[: self._max_counts.size] = self._max_counts
            self._max_counts = grown

        prev = self._max_counts[eids]
        # float64 throughout: prev * 1.5 overflows uint32 near the 24-bit
        # count ceiling and wraps to a small number, which would report every
        # saturated edge as a gain forever.
        fresh = (prev > 0) & (
            cnts.astype(np.float64) >= prev.astype(np.float64) * MAX_COUNT_GROWTH_FACTOR
        )
        # The maximum itself advances on any increase, gain or not — otherwise
        # a slow climb below the growth factor never moves the baseline and
        # the edge reports again the moment it clears 1.5x of a stale value.
        grew = cnts > prev
        if grew.any():
            self._max_counts[eids[grew]] = cnts[grew]
        if fresh.any():
            n = int(np.count_nonzero(fresh))
            self.max_count_transitions += n
            gained += n
        return gained

    def _update_max_overflow(self, eids: np.ndarray, counts: np.ndarray) -> int:
        """Per-edge maxima for ids past the dense array's range.

        Unreachable under any default build; see VIRGIN_DENSE_MAX.
        """
        gained = 0
        for eid, cnt in zip(eids.tolist(), counts.tolist(), strict=False):
            prev = self._max_counts_wide.get(eid, 0)
            if cnt > prev:
                self._max_counts_wide[eid] = cnt
                if prev > 0 and cnt >= prev * MAX_COUNT_GROWTH_FACTOR:
                    self.max_count_transitions += 1
                    gained += 1
        return gained

    @property
    def new_max_edges(self) -> int:
        """Edges that set a new maximum hit count on the last scan.

        Zero after a fast-path scan: an unchanged path_hash means every edge
        fired the same number of times, so no maximum can have moved.
        """
        return self._last_max_gain

    def get_max_counts(self) -> dict[int, int]:
        """Return {edge_id: highest hit count ever observed} — diagnostics/tests."""
        hit = np.nonzero(self._max_counts)[0]
        maxima = dict(zip(hit.tolist(), self._max_counts[hit].tolist(), strict=False))
        maxima.update(self._max_counts_wide)
        return maxima

    def get_virgin_buckets(self) -> dict[int, int]:
        """Return {edge_id: OR of bucket bits ever seen} — diagnostics/tests."""
        hit = np.nonzero(self._virgin)[0]
        buckets = dict(zip(hit.tolist(), self._virgin[hit].tolist(), strict=False))
        buckets.update(self._virgin_wide)
        return buckets

    # ── New-coverage detection ──────────────────────────────────────────

    @property
    def _last_ids(self) -> set[int]:
        # Built on first read: is_new_coverage() callers never need it
        # (~0.33 ms per ffmpeg exec).
        if self._ids_set is None:
            self._ids_set = set(self._ids_arr.tolist())
        return self._ids_set

    @_last_ids.setter
    def _last_ids(self, ids: set[int]) -> None:
        self._ids_set, self._ids_arr = ids, None

    def _check_new_coverage(self) -> tuple[bool, set[int]]:
        """Check for new coverage and return (has_new, current_edge_ids)."""
        new_found = self._scan_new()
        return new_found, self._last_ids

    def _scan_new(self) -> bool:
        """Check for new coverage; the current ids stay readable as ``_last_ids``.

        Two-tier approach:
        1. Fast path: compare edge_count AND path_hash against last seen
           (both O(1) header reads) — avoids touching the edge table when
           nothing changed.  The path_hash comparison catches the case where
           the same number of edges fire but the edge SET has changed (e.g.
           {1,2,3} vs {1,2,4} — both count=3 but hash differs).
        2. Slow path: numpy vectorized scan for unseen edge_ids and for
           unseen hit-count buckets.

        The fast path stays safe now that hit counts matter, because the
        shim advances path_hash on *every* edge fire — count bump and
        full-table miss included, not just new-slot insertion. An
        unchanged path_hash therefore means the same edges fired the same
        number of times in the same order, so no bucket can have moved.

        The `path_hash == 0` fallback is the exception: edge_count counts
        new-slot insertions only and is blind to multiplicity, so a pure
        count change is invisible there. That branch exists for tables
        built by hand in tests; a live target that ran at all has a
        non-zero hash.
        """
        edge_count = self.read_edge_count()
        path_hash = self.read_path_hash()
        self._last_max_gain = 0
        # When path_hash is 0 (test mode / unset), fall back to edge_count-only
        if edge_count == self._last_edge_count and (
            path_hash == 0 or path_hash == self._last_path_hash
        ):
            # Nothing changed since the last scan: return the edge set we
            # already know is current, not an empty set. An empty set here
            # used to read as "this exec fired no edges", which corrupted
            # any caller that diffs consecutive returns (see
            # Fuzzer._prev_edge_set / format-learner new_edges tracking).
            self.last_new_ids = frozenset()
            self.last_old_bucket_novel = False
            return False

        # Known path: folded on an earlier exec, so nothing in it is new.
        # Hash 0 means a hand-built table (see above), never cached.
        key = (path_hash, edge_count)
        known = self._known_paths.get(key) if path_hash else None
        if known is not None:
            self._ids_arr, self._ids_set = known, None
            self.last_new_ids = frozenset()
            self.last_old_bucket_novel = False
            self._last_edge_count = edge_count
            self._last_path_hash = path_hash
            return False

        # Slow path: extract edge_ids not yet in _seen_edge_ids. Native and
        # memo cold: gather and fold in one C call.
        gathered = self._gather_fold()
        if gathered is not None:
            active_ids, active_counts, out = gathered
        else:
            active_ids, active_counts = self._active_columns()
            out = _NOT_FOLDED
        self._ids_arr, self._ids_set = active_ids, None
        folded = self._fold_native(active_ids, active_counts, out)
        if folded is not None:
            return self._finish_scan(key, active_ids, *folded)

        new = self._unseen(active_ids)
        self._seen_edge_ids.update(new)
        new_found = False
        if new:
            if self._local_ids is None:
                self.cumulative_edges += len(new)
                self._peak_cumulative_edges = max(
                    self._peak_cumulative_edges, self.cumulative_edges
                )
            new_found = True
        if self._local_ids is not None:
            self._note_local(self._last_ids)

        # Hit-count bucketing. OR'd with the set-membership result rather
        # than replacing it: a new edge whose count is 0 occupies no bucket,
        # which the shim never produces but tests and torn reads do, and
        # cumulative_edges must stay an edge count either way.
        raw_counts = active_counts & 0xFFFFFF
        bucket_old = self._fold_buckets(active_ids, raw_counts, new)
        self.last_new_ids = frozenset(new)
        self.last_old_bucket_novel = bucket_old
        if bucket_old:
            new_found = True

        # Deliberately NOT OR'd into new_found. has_new_coverage gates corpus
        # admission, record_edges, cmplog token collection, the format
        # learner, the GA and the distance metric, all of which read it as
        # "this input reached somewhere new". An input that merely spun an
        # existing loop harder reached nowhere new, and folding it in here
        # would corrupt every one of those consumers. Fuzzer.fuzz_one reads
        # new_max_edges separately and admits on its own terms.
        self._last_max_gain = self._update_max_counts(active_ids, raw_counts)

        self._last_edge_count = edge_count
        self._last_path_hash = path_hash
        if path_hash:
            self._remember_path(key, active_ids)

        if new_found:
            self.total_edges += 1
        return new_found

    def _gather_fold(self) -> tuple[np.ndarray, np.ndarray, "native_scan.FoldOut | None"] | None:
        """``_scan`` + ``_fold_native``'s C fold in one call: ``(ids, counts, fold)``.

        None without the native kernels or when the scan memo already holds
        this table (an earlier ``_scan`` this exec): the two-step path reuses
        it. The fold is None when an id is past the dense arrays.
        """
        if self._native is None:
            return None
        key = self._scan_key()
        memo = self._scan_memo
        if memo is not None and memo[0] == key and memo[2] is not None:
            return None

        table = self._ptr + SHM_METADATA_SIZE
        words, nwords = 0, 0
        if self.touched_scan and self.touched_supported:
            words, nwords = self._touched_ptr + SHM_TOUCHED_HEADER, self.touched_words
        ids, counts, out = self._native.live_fold(
            table, self.num_entries, key[2], words, nwords,
            self._virgin, self._max_counts, MAX_COUNT_GROWTH_FACTOR,
        )  # fmt: skip
        if key[1] != 0:
            self._scan_memo = (key, ids, counts)
        return ids, counts, out

    def _fold_native(
        self, ids: np.ndarray, counts: np.ndarray, out=_NOT_FOLDED
    ) -> tuple[set[int], bool, int] | None:
        """C fold of virgin buckets and maxima: ``(new_ids, old_bucket_moved, max_gain)``.

        *out*: the fold ``_gather_fold`` made (None: refused, grow first);
        _NOT_FOLDED folds here. None when unavailable or an id is past
        VIRGIN_DENSE_MAX (the numpy path's dict overflow handles those).
        """
        if self._native is None:
            return None

        if out is _NOT_FOLDED:
            out = self._native.fold(
                ids, counts, self._virgin, self._max_counts, MAX_COUNT_GROWTH_FACTOR
            )
        if out is None:
            hi = int(ids.max()) + 1
            if hi > VIRGIN_DENSE_MAX:
                return None
            self._grow_dense(hi)
            out = self._native.fold(
                ids, counts, self._virgin, self._max_counts, MAX_COUNT_GROWTH_FACTOR
            )

        # Candidates had virgin 0: new ones are those not seen; an old one
        # with a bucket bit moved bucket (non-candidates are in out.old_moved).
        cands = out.cand_ids.tolist()
        new = set(cands) - self._seen_edge_ids
        old_moved = out.old_moved
        if not old_moved and len(new) < len(cands):
            bits = out.cand_bits.tolist()
            old_moved = any(b and i not in new for i, b in zip(cands, bits, strict=True))

        self.bucket_transitions += out.transitions
        self.max_count_transitions += out.gain
        return new, old_moved, out.gain

    def _grow_dense(self, hi: int) -> None:
        """Grow the virgin and max arrays to hold ids below *hi* (same rule as numpy)."""
        size = 1 << max(10, (hi - 1).bit_length())
        if hi > self._virgin.size:
            grown = np.zeros(size, dtype=np.uint8)
            grown[: self._virgin.size] = self._virgin
            self._virgin = grown
        if hi > self._max_counts.size:
            grown = np.zeros(size, dtype=np.uint32)
            grown[: self._max_counts.size] = self._max_counts
            self._max_counts = grown

    def _finish_scan(
        self, key: tuple[int, int], ids: np.ndarray, new: set[int], old_moved: bool, gain: int
    ) -> bool:
        """Slow-path bookkeeping after a native fold; mirrors the numpy tail."""
        self._seen_edge_ids.update(new)
        if new and self._local_ids is None:
            self.cumulative_edges += len(new)
            self._peak_cumulative_edges = max(self._peak_cumulative_edges, self.cumulative_edges)
        if self._local_ids is not None:
            self._note_local(self._last_ids)

        self.last_new_ids = frozenset(new)
        self.last_old_bucket_novel = old_moved
        self._last_max_gain = gain
        self._last_edge_count, self._last_path_hash = key[1], key[0]
        if key[0]:
            self._remember_path(key, ids)

        new_found = bool(new) or old_moved
        if new_found:
            self.total_edges += 1
        return new_found

    def _remember_path(self, key: tuple[int, int], ids: np.ndarray) -> None:
        """Cache *ids* for a folded path; clear first if over budget."""
        if self._known_path_ids + ids.size > _KNOWN_PATH_IDS_MAX:
            self._forget_paths()
        self._known_paths[key] = ids
        self._known_path_ids += ids.size

    def _forget_paths(self) -> None:
        self._known_paths.clear()
        self._known_path_ids = 0

    def _unseen(self, active_ids: np.ndarray) -> set[int]:
        """Ids in *active_ids* not in ``_seen_edge_ids``.

        Every id with virgin bits is already seen (bits are only set for
        seen or masked ids), so only virgin-zero ids reach the set lookup:
        ~5k ids per ffmpeg exec, nearly all old.
        """
        virgin = self._virgin
        if virgin.size:
            clipped = np.minimum(active_ids, virgin.size - 1)
            active_ids = active_ids[(active_ids >= virgin.size) | (virgin[clipped] == 0)]
        return set(active_ids.tolist()) - self._seen_edge_ids

    def is_new_coverage(self) -> bool:
        """Check if the current hash table has any edge not seen before.

        Uses the edge_count fast-path header field for O(1) common-case
        detection, falling through to a numpy vectorized scan when the
        count changed.
        """
        return self._scan_new()

    def is_new_coverage_with_edges(self) -> tuple[bool, set[int]]:
        """Check for new coverage AND return current edge set in one scan.

        Avoids scanning the SHM buffer twice — callers that need both the
        boolean and the edge set (e.g. fuzz_one) should use this instead
        of calling is_new_coverage() + get_edge_ids() separately.
        """
        return self._check_new_coverage()

    # ── Manual recording (for tests) ─────────────────────────────────────

    def _note_bucket(self, edge_id: int, count: int) -> None:
        """Fold a single {edge_id, count} into the virgin bucket map."""
        self._update_virgin_buckets(
            np.array([edge_id], dtype=np.uint32),
            np.array([count], dtype=np.uint32),
        )

    def record_edge(self, edge_id: int) -> bool:
        """Manually record an edge — for tests only.

        Mirrors what the instrumented binary does: hash to slot, linear probe.
        Also maintains the edge_count and path_hash headers (offsets 16 and 8)
        for fast-path consistency with the C shim's behavior.  Like the C
        shim's __afl_map_edge (afl_shim.c), the path_hash advances on every
        edge fire — new-slot insert, count bump, or full-table miss — not
        just on new slots.

        It also folds the resulting count into the virgin bucket map, for
        the same reason it already updates _seen_edge_ids: this method
        stands in for both the writer and the reader, so leaving the reader
        half stale would make a recorded edge report as new coverage on the
        next scan. Folding per call marks each bucket the count passes
        through, which is what a sequence of executions would have done.
        """
        pos = home_slot(edge_id, self.num_entries)
        stored = False
        window = min(self.PROBE_MAX, self.num_entries)
        for i in range(window):
            idx = (pos + i) % self.num_entries
            eid = self._entries[idx].edge_id
            if eid == 0:
                self._entries[idx].edge_id = edge_id
                gen = self.read_generation()
                self._entries[idx].count = ((gen & 0xFF) << 24) | 1
                # Increment edge_count header to reflect new-slot insertion
                ec = self._u64.from_address(self._ptr + 16)
                ec.value = ec.value + 1
                if edge_id not in self._seen_edge_ids:
                    self._seen_edge_ids.add(edge_id)
                    if self._local_ids is None:
                        self.cumulative_edges += 1
                        self._peak_cumulative_edges = max(
                            self._peak_cumulative_edges, self.cumulative_edges
                        )
                if self._local_ids is not None:
                    self._note_local({edge_id})
                self._note_bucket(edge_id, 1)
                stored = True
                break
            if eid == edge_id:
                current_count = self._entries[idx].count & 0x00FFFFFF
                if current_count < 0x00FFFFFF:
                    self._entries[idx].count = (self._entries[idx].count & 0xFF000000) | (
                        current_count + 1
                    )
                self._note_bucket(edge_id, int(self._entries[idx].count & 0x00FFFFFF))
                stored = True
                break
        if not stored:
            # The shim counts a full-window miss (__afl_note_drop at the
            # last probe step); this mirror did not, so a test exercising
            # saturation through record_edge() saw the edge vanish with the
            # counter still reading zero -- the exact self-masking the
            # counter exists to prevent, reproduced in the mirror.
            self._note_drop()
        # Update path_hash unconditionally: hash = hash * 31 ^ edge_id
        # (matches the C shim, which fires on every edge — full-table misses
        # included).
        ph = self._u64.from_address(self._ptr + 8)
        ph.value = ph.value * 31 ^ edge_id
        if stored:
            self.total_edges += 1
        return stored

    # ── Resize ───────────────────────────────────────────────────────────

    @tla.entry()
    def resize(self, new_num_entries: int) -> bool:
        """Resize the hash table (allocates new SHM, copies entries).

        Args:
            new_num_entries: New table size (must be > current).

        Returns:
            True when the table was replaced; False when it was not (no growth,
            or the allocation failed: the current table stays, coverage goes on).
        """
        new_table_bytes = new_num_entries * SIZEOF_ENTRY
        new_total_bytes = new_table_bytes + SHM_METADATA_SIZE + SHM_TAIL_SIZE
        if self.touched_enabled:
            new_total_bytes += touched_region_bytes(new_num_entries)
        if new_table_bytes <= self.table_bytes:
            return False

        # A transient shmget/shmat failure (shmmax, shmall) used to escape into
        # run() and end the campaign: keep the working table instead.
        try:
            new_shm_id, new_ptr = _alloc_segment(new_total_bytes, what="resize")
        except OSError as exc:
            print(f"[!] SHM resize skipped, keeping {self.num_entries:,} entries: {exc}")
            return False

        # The old table is not carried over (see below): fold its tags first.
        self._notify_table_loss()

        ctypes.memset(new_ptr, 0, new_total_bytes)
        # Copy the HEADER only, not the table.
        #
        # The old table's entries sit at positions computed under the old
        # modulus, so carrying them over puts every one of them in the wrong
        # place: the shim would start probing at edge_id % new_size, miss the
        # stale copy, and claim a SECOND slot for an edge already present.
        # That WAS invisible while reset_edge_map() memset the table before
        # every execution; it stopped being invisible when the per-exec clear
        # became generation tagging, which now wipes only on wrap. Copying
        # only the header is both correct and cheaper: the
        # table is scratch, the front region is not.
        #
        # SHM_METADATA_SIZE now covers the dropped-edge counter as well, so
        # it travels with the rest. Whether it SHOULD survive a resize is the
        # caller's decision, not this one's: the drop-driven resize in
        # services/fuzzer.py clears it immediately afterwards, because drops
        # against the old table say nothing about the new one.
        ctypes.memmove(new_ptr, self._ptr, SHM_METADATA_SIZE)

        # Detach old SHM. Drop the views into it first: they are
        # from_address handles that would otherwise point at freed memory
        # between the shmdt and the rebind below, and any numpy array still
        # holding self._map from an earlier call keeps that stale target.
        old_ptr = self._ptr
        old_shm_id = self.shm_id
        self._map = None
        self._entries = None
        self._tail = None
        libc_shm.shmdt(old_ptr)
        libc_shm.shmctl_rmid(old_shm_id)

        self._ptr = new_ptr
        self.shm_id = new_shm_id
        self.num_entries = new_num_entries
        self.table_bytes = new_table_bytes
        self.shm_bytes = new_total_bytes
        self._map = (ctypes.c_char * new_table_bytes).from_address(new_ptr + SHM_METADATA_SIZE)
        EntryArr = _entry_struct(new_num_entries, self.order)
        self._entries = EntryArr.from_address(new_ptr + SHM_METADATA_SIZE)
        self._tail = new_ptr + SHM_METADATA_SIZE + new_table_bytes
        # The region is zeroed with the rest of the new segment, header
        # included, so touched_supported is False until a target re-attaches.
        self._bind_touched()
        self.env_id = str(self.shm_id)

        # _seen_edge_ids is NOT position-indexed, despite what the comment
        # here used to say. It is populated from active["edge_id"], and
        # edge_id = ctx ^ prev_loc ^ cur_loc carries no map_size term — only
        # the starting probe position edge_id % map_size moves, and no
        # position is ever persisted. Clearing it made the next execution
        # report every already-known edge as new, which zeroed the reported
        # coverage, reset the stall detector that had just triggered this
        # resize, and saved a burst of inputs for coverage already held.
        # _virgin/_virgin_wide are keyed the same way and survive for
        # the same reason.
        #
        # _last_edge_count is reset because the header edge_count is a
        # per-process cumulative that the fast path only compares for
        # CHANGE; after the header copy above it is still meaningful, but
        # forcing one full scan on the next execution costs a single exec
        # and removes any dependence on that being true.
        self._last_edge_count = 0
        self._forget_paths()
        return True

    # ── Lifecycle ────────────────────────────────────────────────────────

    @tla.entry()
    def cleanup(self):
        """Detach and remove the segment, and drop every view into it.

        ``_map``, ``_entries`` and ``_tail`` are ctypes views created with
        ``from_address``: they hold a raw address and own nothing, so
        detaching without clearing them leaves three live handles on freed
        memory. That is not merely a crash risk -- it is mostly *silent*.
        The kernel hands back the same address on the next ``shmat`` (six
        successive attach/detach cycles all returned the same one here), so
        a stale view reads and writes whichever segment now occupies the
        address: another ShmCoverage's coverage table. It only segfaults in
        the window where nothing has re-attached.

        Clearing them turns that into a loud AttributeError/TypeError at the
        first use, which is what a use-after-free should look like.
        """
        self._map = None
        self._entries = None
        self._tail = None
        if self._ptr is not None:
            libc_shm.shmdt(self._ptr)
            self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()

    def _register_atexit(self):
        _atexit_weak(self)


class DistanceTableShm:
    """Shared memory holding the PC→distance table for distance builds.

    The shim (afl_shim.c, ``__AFL_DISTANCE_MODE``) attaches this segment
    via the ``__AFL_DIST_SHM_ID`` env var and probes it from
    ``__sanitizer_cov_trace_pc()``.  Layout::

        uint32 capacity
        struct { uint64 key; uint32 dist; uint32 node_idx; } slots[capacity]
        uint32 max_disp

    The header is the *slot capacity*, not the entry count: a power of
    two >= 2x entries, so empty slots always exist and the shim's linear
    probe (``key % capacity``, break on key == 0) exits early on misses.
    Entries are inserted at their hash position with linear probing,
    mirroring the shim's reader exactly.

    *key* is the block start address relative to the object's lowest
    PT_LOAD vaddr (the shim looks up ``pc - dladdr_base``); *dist* is
    the AFLGo block distance scaled by 100.  *node_idx* feeds the
    K-Scheduler node bitmap (``NodeBitmapShm``); entries without a
    mapping carry ``NODE_IDX_NONE``, which the shim's bounds check
    rejects.  Entries with key == 0 are empty slots.

    *max_disp* is the largest home-to-slot distance placed; the shim
    caps its walk at ``max_disp + 1`` slots, so a table with no empty
    slot cannot cost a full scan per miss. Appended after the slots, so
    no offset moves: an older shim ignores it, and a segment without it
    keeps the full walk.
    """

    def __init__(self, entries: dict[int, float], node_of: dict[int, int] | None = None):
        """Create and populate the table SHM.

        Args:
            entries: {block-start key: distance} — keys already relative
                to the object base, distances unscaled floats.
            node_of: optional {key: ICFG node index} for the node-visit
                bitmap channel; unmapped keys get NODE_IDX_NONE.
        """
        self._ptr = None  # cleanup() is safe if __init__ raises
        self.shm_id = -1
        scaled = {key: max(0, round(dist * 100)) for key, dist in entries.items() if key != 0}
        self.num_entries = len(scaled)
        entry_bytes = 16  # {u64 key, u32 dist, u32 node_idx}
        if self.num_entries == 0:
            self.shm_id = -1
            self._ptr = None
            self.env_id = "0"
            return

        # Key -> slot index: rewrite() and DistHitsShm address slots directly.
        self._slot_of: dict[int, int] = {}
        self.capacity = 1
        while self.capacity < 2 * self.num_entries:
            self.capacity *= 2
        self.shm_bytes = 4 + self.capacity * entry_bytes + 4

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes)
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        ctypes.c_uint32.from_address(self._ptr).value = self.capacity
        max_disp = 0
        for key, dist in scaled.items():
            pos = key % self.capacity
            disp = 0
            while True:
                off = self._ptr + 4 + pos * entry_bytes
                if ctypes.c_uint64.from_address(off).value == 0:
                    ctypes.c_uint64.from_address(off).value = key
                    ctypes.c_uint32.from_address(off + 8).value = dist
                    idx = NODE_IDX_NONE if node_of is None else node_of.get(key, NODE_IDX_NONE)
                    ctypes.c_uint32.from_address(off + 12).value = idx
                    self._slot_of[key] = pos
                    break
                pos = (pos + 1) % self.capacity
                disp += 1
            max_disp = max(max_disp, disp)

        # Trailer: the shim's probe window (see afl_shim.c __afl_map_dist_shm).
        trailer = self._ptr + 4 + self.capacity * entry_bytes
        ctypes.c_uint32.from_address(trailer).value = max_disp
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def slot_of(self, key: int) -> int | None:
        """Slot index holding *key*, or None."""
        return self._slot_of.get(key)

    def slot_keys(self) -> dict[int, int]:
        """Slot index -> key for every filled slot."""
        return {slot: key for key, slot in self._slot_of.items()}

    def rewrite(self, entries: dict[int, float]) -> None:
        """Overwrite the distance of keys already in the table, in place.

        Keys and slots never move, so the attached shim keeps probing the
        same segment; an aligned u32 store is all a concurrent reader sees.
        Unknown keys are ignored.
        """
        for key, dist in entries.items():
            slot = self._slot_of.get(key)
            if slot is None:
                continue
            off = self._ptr + 4 + slot * 16 + 8
            ctypes.c_uint32.from_address(off).value = max(0, round(dist * 100))

    def cleanup(self):
        """Detach and remove the segment.

        ``_ptr`` is cleared to ``None``, not ``0``: the populate loop above
        computes ``self._ptr + 4 + pos * entry_bytes``, and a zeroed pointer
        makes that arithmetic succeed and produce a plausible near-null
        address to write through. ``None`` raises TypeError instead.
        """
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


class DistHitsShm:
    """Per-slot hit counters for a ``DistanceTableShm`` (likelihood metric).

    The shim attaches it via ``__AFL_DIST_HITS_ID`` and bumps
    ``counts[slot]`` each time a probe matches that table slot. Cumulative,
    never cleared; a slot count that disagrees with the table capacity is
    refused by the shim. Layout::

        uint32 slots            (== table capacity)
        uint32 counts[slots]

    Counters are u32 and wrap; ``site_hits`` accumulates deltas into u64,
    so a wrap between two reads is not lost (two wraps would be).
    """

    def __init__(self, table: DistanceTableShm):
        self._ptr = None  # cleanup() is safe if __init__ raises
        self.shm_id = -1
        self.slots = table.capacity
        self._keys = table.slot_keys()
        self._idx = np.fromiter(self._keys, dtype=np.int64, count=len(self._keys))
        self._prev = np.zeros(self.slots, dtype=np.uint32)
        self._total = np.zeros(self.slots, dtype=np.uint64)
        self.shm_bytes = 4 + 4 * self.slots

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes)
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        ctypes.c_uint32.from_address(self._ptr).value = self.slots
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def site_hits(self) -> dict[int, int]:
        """Key -> cumulative probe hits since creation (nonzero keys only)."""
        cur = np.frombuffer(
            (ctypes.c_uint32 * self.slots).from_address(self._ptr + 4), dtype=np.uint32
        ).copy()
        self._total += (cur - self._prev).astype(np.uint64)  # u32 wrap-safe delta
        self._prev = cur

        totals = self._total[self._idx].tolist()
        keys = self._keys
        return {keys[s]: n for s, n in zip(self._idx.tolist(), totals, strict=True) if n}

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


# node_idx sentinel for table entries with no ICFG mapping; the shim's
# bounds check (idx < bitmap_bytes * 8) always rejects it.
NODE_IDX_NONE = 0xFFFFFFFF


class NodeBitmapShm:
    """Per-iteration node-visit bitmap shared with the shim (K-Scheduler).

    The shim sets ``bits[node_idx >> 3] |= 1 << (node_idx & 7)`` when the
    distance-table probe matches an entry whose ``node_idx`` passes the
    bounds check. Writes are eager (unlike the lazy distance tail), so
    there is no destructor writer: Python calls ``read_and_clear()`` after
    every execution — in forkserver mode the parent clears after read,
    before forking the next child, which also keeps every fork starting
    from a clean bitmap.

    Layout::

        uint32 size_bytes
        uint8 bits[size_bytes]
    """

    def __init__(self, num_nodes: int):
        self._ptr = None  # cleanup() is safe if __init__ raises
        self.shm_id = -1
        self.num_nodes = num_nodes
        self.size_bytes = max(1, (num_nodes + 7) // 8)
        self.shm_bytes = 4 + self.size_bytes

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes)
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        ctypes.c_uint32.from_address(self._ptr).value = self.size_bytes
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def read_and_clear(self) -> bytes:
        """Snapshot the bitmap and zero it atomically-enough for one
        reader (the fuzzer process is the only reader)."""
        buf = ctypes.string_at(self._ptr + 4, self.size_bytes)
        ctypes.memset(self._ptr + 4, 0, self.size_bytes)
        return buf

    def read_into(self, out: np.ndarray) -> None:
        """``read_and_clear`` into a caller-owned buffer, allocating nothing.

        *out* is C-contiguous ``uint8`` with at least ``size_bytes`` slots.
        Under an in-process ASAN target every Python allocation goes through
        ASAN's allocator; a fresh 395 KB copy per execution (ffmpeg) cost
        ~0.25 ms there against 0.01 ms without it.
        """
        ctypes.memmove(out.ctypes.data, self._ptr + 4, self.size_bytes)
        ctypes.memset(self._ptr + 4, 0, self.size_bytes)

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


# Header of BlockBitmapShm: u32 head, then the shim's u32 guard-site count.
_BLOCK_HEAD_BYTES = 8


class BlockBitmapShm:
    """Cumulative guard-site bitmap shared with the shim.

    The shim sets bit ``i`` when global guard index ``i`` first fires and
    writes how many guard sites it numbered into the header, giving a hard
    ``blocks: hit/instrumented`` ratio. Never cleared: Python only counts.

    Layout::

        uint32 head            4 + payload bytes (the shim's write bound)
        uint32 guard_sites     written by the shim; 0 = no guards numbered
        uint8  bits[payload]
    """

    def __init__(self, num_bits: int, order: ByteOrder = ByteOrder.LITTLE):
        self._ptr = None  # cleanup() is safe if __init__ raises
        self.shm_id = -1
        self._u32 = _WORD32[order]
        self.size_bytes = max(1, (num_bits + 7) // 8)
        self.shm_bytes = _BLOCK_HEAD_BYTES + self.size_bytes

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes, "block bitmap")
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        self._u32.from_address(self._ptr).value = 4 + self.size_bytes
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def total(self) -> int:
        """Guard sites the shim numbered (all modules, shim's own included)."""
        return self._u32.from_address(self._ptr + 4).value

    def covered(self) -> int:
        """Guard sites that fired at least once, across every execution."""
        buf = (ctypes.c_uint8 * self.size_bytes).from_address(self._ptr + _BLOCK_HEAD_BYTES)
        return int(np.bitwise_count(np.frombuffer(buf, dtype=np.uint8)).sum())

    def covered_at(self, indices: np.ndarray) -> int:
        """How many of the guard *indices* fired; ones past the payload count as cold."""
        buf = (ctypes.c_uint8 * self.size_bytes).from_address(self._ptr + _BLOCK_HEAD_BYTES)
        bits = np.frombuffer(buf, dtype=np.uint8)
        idx = indices[indices < self.size_bytes * 8]
        return int(((bits[idx >> 3] >> (idx & 7).astype(np.uint8)) & 1).sum())

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


# IjonMaxShm header: u32 head (8-byte words incl. header), u32 dirty.
_VP_HEAD = 1  # one u32 after the head: the `on` word
_VP_ON_OFFSET = 4


class ValueProfileShm:
    """Value-profile switch shared with the shim (``__afl_vp_on``).

    Attached means the shim's trace-cmp callbacks are live; ``on`` decides
    whether they mark distance ids, so Python can switch it mid-run.

    Layout::

        uint32 head            1 (u32 words after the head)
        uint32 on              0 = off, 1 = mark distances
    """

    def __init__(self, order: ByteOrder = ByteOrder.LITTLE):
        self._ptr = None
        self.shm_id = -1
        self._u32 = _WORD32[order]
        self.shm_bytes = 4 + _VP_HEAD * 4

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes, "value profile")
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        self._u32.from_address(self._ptr).value = _VP_HEAD
        self._on = self._u32.from_address(self._ptr + _VP_ON_OFFSET)
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def enable(self) -> None:
        self._on.value = 1

    def is_on(self) -> bool:
        return self._on.value != 0

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


_C11_HEAD_BYTES = 16  # head gen max pad
_C11_GEN_OFFSET = 4
_C11_MAX_OFFSET = 8
_C11_GEN_MASK = 0xFF  # ShmCoverage.GEN_MASK: the tag the shim stamps


class C11Shm:
    """C11 guard table shared with the shim (``struct __afl_c11_seg``).

    Python fills ``locals``; the shim raises ``max`` per exec and stamps it
    with the edge segment's generation word, so a read needs no reset.

    Layout::

        uint32 head            12 + entries (the shim's write bound)
        uint32 gen             generation of the exec that wrote max
        uint32 max             largest locals entered in that exec
        uint32 pad
        uint8  locals[entries]
    """

    def __init__(self, entries: int):
        self._ptr = None
        self.shm_id = -1
        if entries <= 0:
            raise ValueError(f"C11 entries must be positive, got {entries}")
        self.entries = entries
        self.shm_bytes = _C11_HEAD_BYTES + entries

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes, "c11 table")
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        ctypes.c_uint32.from_address(self._ptr).value = 12 + entries
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def fill(self, table: np.ndarray) -> None:
        """Copy a ``uint8`` guard table in; longer tables are cut."""
        n = min(int(table.size), self.entries)
        src = np.ascontiguousarray(table[:n], dtype=np.uint8)
        ctypes.memmove(self._ptr + _C11_HEAD_BYTES, src.ctypes.data, n)

    def read(self, gen: int) -> int:
        """Max locals of the exec tagged *gen*; 0 when the max is older."""
        stamped = ctypes.c_uint32.from_address(self._ptr + _C11_GEN_OFFSET).value
        if (stamped & _C11_GEN_MASK) != (gen & _C11_GEN_MASK):
            return 0
        return ctypes.c_uint32.from_address(self._ptr + _C11_MAX_OFFSET).value

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()


_IJON_HEAD_BYTES = 8
_IJON_DIRTY_OFFSET = 4


class IjonMaxShm:
    """IJON max-map shared with the shim (``ijon_max`` / ``ijon_min``).

    The shim raises ``slots[slot & (slots - 1)]`` to the annotated value and
    sets ``dirty``; Python reads and zeroes after every execution. ``dirty``
    lets an exec that touched no slot cost one u32 load.

    Layout::

        uint32 head            slots + 1 (8-byte words, header included)
        uint32 dirty           set by the shim, cleared here
        uint64 slots[slots]
        uint8  pad[4]          sizes the segment to 4 + head * 8
    """

    def __init__(self, slots: int, order: ByteOrder = ByteOrder.LITTLE):
        self._ptr = None  # cleanup() is safe if validation raises
        self.shm_id = -1
        self._u32 = _WORD32[order]
        self._swap = order is ByteOrder.BIG
        if slots <= 0 or slots & (slots - 1):
            raise ValueError(f"IJON slots must be a power of two, got {slots}")
        self.slots = slots
        self._payload = slots * 8
        # 4 + head * 8: the bound the shim's __afl_attach_sized checks.
        self.shm_bytes = 4 + (slots + 1) * 8

        self.shm_id, self._ptr = _alloc_segment(self.shm_bytes, "ijon max-map")
        ctypes.memset(self._ptr, 0, self.shm_bytes)
        self._u32.from_address(self._ptr).value = slots + 1
        self._dirty = self._u32.from_address(self._ptr + _IJON_DIRTY_OFFSET)
        self.env_id = str(self.shm_id)
        _atexit_weak(self)

    def dirty(self) -> bool:
        """Whether any slot was raised since the last read."""
        return self._dirty.value != 0

    def read_into(self, out: np.ndarray) -> None:
        """Copy the slots into *out* (``uint64``, ``slots`` long) and zero them."""
        ctypes.memmove(out.ctypes.data, self._ptr + _IJON_HEAD_BYTES, self._payload)
        if self._swap:
            out.byteswap(inplace=True)
        ctypes.memset(self._ptr + _IJON_HEAD_BYTES, 0, self._payload)
        self._dirty.value = 0

    def cleanup(self):
        if self._ptr:
            libc_shm.shmdt(self._ptr)
        self._ptr = None
        if self.shm_id >= 0:
            libc_shm.shmctl_rmid(self.shm_id)
            self.shm_id = -1

    def __del__(self):
        self.cleanup()
