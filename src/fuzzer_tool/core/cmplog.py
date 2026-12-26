"""Cmplog collector: parse comparison tracing output and feed into dictionary.

The shim lives in ``adapters/afl_shim.c`` behind ``-D__AFL_CMPLOG=1`` and
provides two complementary interception layers, both writing to the same
CMP log file:

1. Symbol-based: intercepts libc comparison functions (memcmp/strcmp/strncmp/
   memchr/strcasecmp/strncasecmp/memmem/strstr/strcasestr) via LD_PRELOAD or
   build-time linking.

2. Compiler-IR-based: implements Clang's -fsanitize-coverage=trace-cmp
   callbacks (__sanitizer_cov_trace_cmp*, __sanitizer_cov_trace_switch) that
   fire after the compiler has inlined/folded comparisons into integer compares.

Both layers are compiled directly into the target (``-include afl_shim.c
-D__AFL_CMPLOG=1``), which is the only arrangement in which they reliably
fire — see the symbol-resolution note at the top of ``afl_shim.c``.

For targets that were NOT built with the shim there is still an
LD_PRELOAD fallback, compiled from the same source with
``-D__AFL_PRELOAD_ONLY``. That build deliberately contains no edge
machinery at all, so it cannot preempt an instrumented target's
``__afl_map_shm`` the way the old standalone ``cmplog_shim.so`` could.
"""

import contextlib
import enum
import errno
import hashlib
import itertools
import logging
import os
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType

import numpy as np

from fuzzer_tool.adapters.cmp_shm import CMP_SHM_ENV, SITE_SLOTS, CmpCounterShm
from fuzzer_tool.adapters.cmplog_rec_shm import (
    CMPLOG_REC_ENV,
    CmpRecordShm,
    RecDrops,
    site_slots_for,
)
from fuzzer_tool.adapters.fd_wait import wait_readable
from fuzzer_tool.adapters.track_parser import (
    CondStmt,
    cond_tuples_from_cmplog_text,
    conds_from_tuples,
    pairs_from_operand_records,
)
from fuzzer_tool.core import tla
from fuzzer_tool.core.elf import ByteOrder

log = logging.getLogger(__name__)

# ── Disk-backed directory (avoid tmpfs-full failures) ─────────────────

_CMPLOG_DIR: str | None = None


def _get_cmplog_dir() -> str:
    """Return a disk-backed (non-tmpfs) directory for cmplog artifacts.

    Falls back to tempfile.gettempdir() if XDG_CACHE_HOME and HOME
    are unavailable.
    """
    global _CMPLOG_DIR
    if _CMPLOG_DIR is not None:
        return _CMPLOG_DIR
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    _CMPLOG_DIR = os.path.join(base, "fuzzer_cmplog")
    os.makedirs(_CMPLOG_DIR, exist_ok=True)
    return _CMPLOG_DIR


# A cmplog artifact is only swept if nothing has touched it for this long.
# The sweep cannot tell a file abandoned by a killed run from one a
# CONCURRENT run is writing, and this directory is per-user, not per-run:
# several fuzzer processes on one machine share it and the names carry a
# uuid rather than a pid. This outlived the -j N mode that first motivated
# it -- running N instances over one corpus is still the way to use N cores,
# so an unconditional sweep at startup would still delete a live sibling's
# log. A live collector truncates its log on every setup_env() and the shim
# writes on every execution, so an mtime this old means no fuzzer is
# driving it.
_CMPLOG_STALE_AGE_S = 24 * 3600

# A shared ASAN runtime (gcc default, clang -shared-libasan) aborts before
# main when the preloaded shim precedes it: "ASan runtime does not come
# first in initial library list". Every exec then dies silently.
_ASAN_LINK_ORDER_KEY = "verify_asan_link_order"


def _asan_link_order_off(opts: str | None) -> str:
    """*opts* with the link-order check off, unless the user set it.

    Example: "detect_leaks=0" -> "detect_leaks=0:verify_asan_link_order=0".
    """
    parts = [p for p in (opts or "").split(":") if p]
    if any(p.split("=")[0] == _ASAN_LINK_ORDER_KEY for p in parts):
        return ":".join(parts)

    parts.append(f"{_ASAN_LINK_ORDER_KEY}=0")
    return ":".join(parts)


def _cleanup_stale_cmplog_files(max_age_s: float = _CMPLOG_STALE_AGE_S) -> int:
    """Remove cmplog artifacts left behind by runs that never called stop().

    ``CmplogCollector.stop()`` unlinks the log, counts and sites files of its
    own run, but a run killed with SIGKILL, or one that died before reaching
    shutdown, leaves them behind -- and every run mints a fresh uuid, so they
    accumulate in the cache directory indefinitely.

    Args:
        max_age_s: Only remove files untouched for at least this long. See
            _CMPLOG_STALE_AGE_S for why an age gate is required rather than
            an unconditional sweep.

    Returns:
        The number of files removed.
    """
    d = _get_cmplog_dir()
    cutoff = time.time() - max_age_s
    removed = 0
    try:
        entries = list(os.scandir(d))
    except OSError:
        return 0
    for entry in entries:
        if not entry.name.endswith((".cmplog", ".counts", ".sites")):
            continue
        try:
            if not entry.is_file() or entry.stat().st_mtime > cutoff:
                continue
            os.unlink(entry.path)
            removed += 1
        except OSError:
            pass
    if removed:
        log.info("Cleaned %d stale cmplog file(s) from %s", removed, d)
    return removed


# Legacy fixed-name artifact from before the shim cache was keyed on the
# source digest. Never overwritten once the digest scheme landed, so it
# lingers forever unless explicitly removed. Objects built from the old
# cmplog_shim.c share the same fuzz_cmplog_shim.<digest>.so naming, so the
# digest change alone retires them through the existing prune path.
_LEGACY_SHIM_NAME = "fuzz_cmplog_shim.so"

# Shim switch for WingFuzz few-bits-set constant pruning (afl_shim.c).
_PRUNE_CONST_ENV = "__AFL_CMP_PRUNE_CONST"
# Shim record knobs (afl_shim.c "Per-site record cap", "Dedup scope").
_SITE_CAP_ENV = "__AFL_CMPLOG_SITE_CAP"
_DEDUP_SCOPE_ENV = "__AFL_CMPLOG_DEDUP_SCOPE"


def _prune_stale_shims(cmplog_dir: str, keep: str) -> int:
    """Delete cached shim objects other than *keep*.

    The cached ``.so`` is keyed on ``sha256(source)[:16]``, which correctly
    forces a recompile on every edit — but nothing reclaimed the superseded
    digests, so each edit permanently leaked another artifact into the cache
    directory. Drops the pre-digest fixed-name object as well.

    Args:
        cmplog_dir: Directory holding the cached shim objects.
        keep: Basename of the shim to retain (the current digest).

    Returns:
        Number of artifacts removed.
    """
    removed = 0
    try:
        entries = list(os.scandir(cmplog_dir))
    except OSError:
        return 0
    for entry in entries:
        name = entry.name
        if name == keep or not entry.is_file():
            continue
        stale = name == _LEGACY_SHIM_NAME or (
            name.startswith("fuzz_cmplog_shim.") and name.endswith(".so")
        )
        if not stale:
            continue
        try:
            os.unlink(entry.path)
            removed += 1
        except OSError:
            pass
    if removed:
        log.info("Pruned %d superseded cmplog shim object(s) from %s", removed, cmplog_dir)
    return removed


# ── Memory bounds ────────────────────────────────────────────────────
CMPLOG_TOKENS_MAX = 10_000  # max unique operand tokens
CMPLOG_PAIRS_MAX = 5_000  # max unique operand pairs
# Lines parsed per collect_tokens() call. Parsing dominated CPU at 60%+ on
# 740K-line scans, so the read is capped. The remainder is *dropped*, not
# deferred: collect_tokens() truncates the file on the way out and the shim
# is reset right after, so there is nothing to come back to. The cap exists
# as a named constant because collect_tokens()'s docstring referred to it by
# name for a long time while it lived only as a local.
CMPLOG_MAX_LINES_PER_READ = 10_000
# Bytes of a newline-free FIFO tail carried to the next drain. Records are
# one short line each; a longer tail is garbage and is dropped, not grown.
_FIFO_PARTIAL_MAX = 64 * 1024
# Coverage gains between halvings of the eviction credit accumulated by
# tokens/pairs. Credit has to decay or it becomes permanent immunity, which
# is what froze the pool before; halving keeps an operand that keeps proving
# useful ahead of one that proved useful once, without pinning either.
CMPLOG_VALUE_AGE_GAINS = 256
CMPLOG_FILE_MAX_BYTES = 100 * 1024 * 1024  # max cmplog file size before rotation
# The counts sidecar carries at most one short line per callback per dump,
# so it grows orders of magnitude slower than the record stream and gets a
# correspondingly smaller cap. Reaching it means the collector stopped
# draining, not that the target is chatty.
CMPLOG_COUNTS_MAX_BYTES = 4 * 1024 * 1024
# The site sidecar carries one line per *call site* rather than per
# callback, so it grows with the target's comparison density and gets a
# correspondingly larger cap.
CMPLOG_SITES_MAX_BYTES = 32 * 1024 * 1024
# Bytes per newline count in _lines_end: ~100 lines of cmplog text.
LINES_END_CHUNK = 4096
# Parsed site lines kept by text: ~95% of FFmpeg's lines repeat verbatim
# (57k distinct of 1.44M). Cleared between drains once over this, so memory
# stays bounded (cap + one drain).
SITE_LINE_CACHE_MAX = 65_536

# ── Wall detection ────────────────────────────────────────────────────
#
# A callback with a high fire count and a near-zero assert rate is a
# comparison the campaign reaches constantly and never passes. Below
# CMP_WALL_MIN_FIRED there is not enough evidence to call anything: a
# callback entered twice and satisfied never is an accident, not a wall.
CMP_WALL_MIN_FIRED = 1_000
# Above this assert rate the comparison is being passed often enough that
# whatever is failing is a minority of its call sites, which the callback
# granularity cannot separate anyway.
CMP_WALL_MAX_ASSERT_RATE = 0.001
# Two EWMAs of the per-execution fire count give the trend without keeping
# a history buffer. The ratio between them is what matters, not either
# value: a stall whose fire count is rising means the campaign still
# reaches the wall and keeps failing there, and a stall whose fire count is
# falling means it stopped reaching the parser depth it used to. Those want
# opposite remedies, and the edge signal is identical in both.
CMP_RATE_FAST_ALPHA = 0.1
CMP_RATE_SLOW_ALPHA = 0.01
# How far the fast rate must diverge from the slow one to call a direction.
CMP_RATE_TREND_MARGIN = 0.2

# Hash detection thresholds
_HASH_MIN_BYTES = 8  # minimum operand length to consider as hash-like
_HASH_MAX_MATCH_BYTES = 2  # max matching byte positions for a hash-like pair


def _first_lines(data: bytes, n: int) -> bytes:
    """Byte prefix holding the first *n* lines of *data* (all of it if fewer)."""
    pos = 0
    for _ in range(n):
        pos = data.find(b"\n", pos) + 1
        if pos == 0:
            return data
    return data[:pos]


def _lines_end(data: bytes, n: int, stop: int) -> int:
    """End offset of the first *n* lines of ``data[:stop]`` (*stop* if fewer).

    Counts newlines a chunk at a time in C, then ``find``s only inside the
    chunk holding the n-th: ~10x fewer Python steps than one find per line.
    """
    pos = 0
    while pos < stop:
        nxt = min(pos + LINES_END_CHUNK, stop)
        found = data.count(b"\n", pos, nxt)
        if found >= n:
            break
        n -= found
        pos = nxt
    else:
        return stop

    for _ in range(n):
        pos = data.find(b"\n", pos, stop) + 1
    return pos


# Drain thread wake-up period (ms): bounds how long close() waits for it.
_POLL_MS = 200


# TLA+ model boundary (thread model): python tools/tla_extract.py fifo_drain --check
@tla.machine(
    state={
        "_rfd": tla.Kind.FD,
        "_keepalive_wfd": tla.Kind.FD,
        "_lock": tla.Kind.LOCK,
        "_stop": tla.Kind.EVENT,
        "_thread": tla.Kind.THREAD,
    },
    model={"self._thread.start": tla.Op.MAY_FAIL},  # "can't start new thread"
    ignore=("os.mkfifo", "os.unlink", "self._buf."),  # the FIFO path is a name, not a handle
)
class _FifoDrain:
    """Background reader for a FIFO-backed cmplog sink.

    Gated behind ``--cmplog-fifo-sink``. Replaces the file-based
    read-then-truncate protocol (``reset_log``/``_rotate_cmplog``/the
    ``f.seek(self._read_offset)`` loop in ``collect_tokens``) with a
    continuously-drained pipe, because none of that protocol has a
    coherent meaning for a stream: ftruncate/lseek fail with ESPIPE on a
    FIFO, and there is no "size on disk" to cap or rotate.

    Two fds are opened. The read end is what the drain thread services.
    The write end is never written to -- it exists purely so the FIFO
    always has at least one writer. POSIX only signals EOF to a reader
    once *every* writer has closed; the shim's own writer opens and
    closes per lazy-reopen cycle (see ``__afl_cmplog_flush``), and
    without a second, permanently-open writer here, the drain thread
    would see a spurious EOF the moment the target process exits or is
    killed between executions.
    """

    # Best-effort stream, not a bounded file: past this many buffered
    # bytes, oldest data is dropped rather than held or blocking the
    # writer. Mirrors CMPLOG_FILE_MAX_BYTES in spirit (a cap exists) but
    # not in mechanism (there is nothing to rotate on a pipe).
    _MAX_BUFFERED = 8 * 1024 * 1024

    def __init__(self, path: str, max_buffered: int | None = None, debug: bool = False):
        self.path = path
        # None → use the class default. 0 → unlimited. >0 → cap in bytes.
        if max_buffered is None:
            self._max_buffered = self._MAX_BUFFERED
        elif max_buffered == 0:
            self._max_buffered = float("inf")  # unlimited
        else:
            self._max_buffered = max_buffered
        os.mkfifo(path, 0o644)
        self._rfd = -1  # -1: not open; closing it is a harmless EBADF
        self._keepalive_wfd = -1
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._debug = bool(debug)
        self._thread = threading.Thread(target=self._run, name="cmplog-fifo-drain", daemon=True)
        # A failed open (EMFILE) or start ("can't start new thread") leaks nothing.
        try:
            self._rfd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            self._keepalive_wfd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
            self._thread.start()
        except BaseException:
            self._close_fds()
            with contextlib.suppress(OSError):
                os.unlink(path)
            raise

    def _run(self):
        try:
            self._poll()
        finally:
            # The thread owns the fds: closing them while it may still select or
            # read hands it a recycled fd number, i.e. another file's data.
            with self._lock:
                self._close_fds()

    def _close_fds(self) -> None:
        """Close both fds; -1 after makes a repeat (or a drain's read) a no-op EBADF."""
        with contextlib.suppress(OSError):
            os.close(self._rfd)
        with contextlib.suppress(OSError):
            os.close(self._keepalive_wfd)
        self._rfd = -1
        self._keepalive_wfd = -1

    def _poll(self):
        while not self._stop.is_set():
            # Not select(): it raises ValueError for fd >= 1024.
            try:
                ready = wait_readable(self._rfd, _POLL_MS)
            except OSError:
                return
            if not ready:
                continue
            # Read under the lock: a chunk held outside it could land after
            # a drain() that already swept newer bytes, reordering execs.
            with self._lock:
                if not self._sweep():
                    return

    def _sweep(self) -> bool:
        """Move every byte now in the pipe into the buffer; caller holds the lock.

        Returns False on an unrecoverable read error (the fd is gone).
        """
        while True:
            try:
                chunk = os.read(self._rfd, 262144)
            except OSError as e:
                return e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR)
            if not chunk:
                # Would mean every writer closed; can't happen while our
                # own keepalive fd is open, but never busy-loop on it.
                return True
            if self._debug:
                print(f"[*] Cmplog read {len(chunk)} bytes from cmplog sink")
            self._buf.extend(chunk)
            overflow = len(self._buf) - self._max_buffered
            if overflow > 0:
                del self._buf[:overflow]

    @tla.entry()
    def drain(self) -> bytes:
        """Return and clear everything written since the last drain.

        Sweeps the pipe first: the exec has finished writing, so what it
        wrote is in the buffer or the pipe, never in flight. Without the
        sweep, which records a collect saw depended on the thread's timing.
        """
        with self._lock:
            self._sweep()
            data = bytes(self._buf)
            self._buf.clear()
        return data

    @tla.entry()
    def release(self):
        """close() without the join: the thread closes its fds on its next wake.

        For a finalizer, which must not block the code that triggered gc.
        """
        self._stop.set()
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    @tla.entry()
    def close(self):
        """Stop the thread, which closes the fds as it exits; idempotent."""
        self._stop.set()
        self._thread.join(timeout=1.0)
        with contextlib.suppress(OSError):
            os.unlink(self.path)


class Preload(enum.Enum):
    """Whether child processes get the cmplog shim on LD_PRELOAD.

    NONE for an executable with the shim compiled in: its interceptors
    forward through dlsym(RTLD_NEXT) into a preloaded copy, and both copies
    count, so one memcmp reads as two.
    """

    SHIM = "shim"
    NONE = "none"


class RecordChannel(enum.Enum):
    """Where the shim writes CMP records.

    TEXT: hex lines on ``_CMPLOG_OUT`` (FIFO or file). SHM: binary operands
    in a shared table (adapters/cmplog_rec_shm.py); DIV/GEP stay on text.
    """

    TEXT = "text"
    SHM = "shm"


class DedupScope(enum.Enum):
    """Lifetime of the shim's record dedup table.

    DRAIN clears it at every drain (one drain = one exec's full set).
    CAMPAIGN keeps it, so a record is written once per campaign.
    """

    DRAIN = "drain"
    CAMPAIGN = "campaign"


class CmplogRecords(enum.Enum):
    """Whether the in-process shim emits CMP/DIV/GEP records.

    OFF on rounds whose records are never parsed (``__cmplog_pause``).
    """

    ON = 0
    OFF = 1


class CountsDrain(enum.Enum):
    """Whether ``collect_tokens`` also drains the comparison counters.

    SKIP when the caller already drained on the execution boundary: a second
    drain resets the per-exec vectors with nothing new to fill them.
    """

    DRAIN = 0
    SKIP = 1


def _never_stale() -> bool:
    """Drain scope: the shim already forgets at every drain."""
    return False


def _eviction_victims(pool: list, value: dict, excess: int) -> set[int]:
    """Indices of the *excess* entries smallest by ``(value, index)``.

    The order :meth:`CmplogCollector._evict_tokens` defines. Credit is a
    non-negative count (incremented on use, halved by ``_age_values``,
    which also drops entries that reach zero), so ``(0, i)`` sorts below
    every credited entry and the victims are simply the first *excess*
    zero-credit entries in pool order -- whenever there are that many.
    There nearly always are: credit is rare and the pool is mostly the
    zero-value mass, oldest first. Walking the pool from the front and
    stopping at the *excess*-th uncredited entry finds them without
    computing a key for the whole pool; the full sort is kept for the case
    where credited entries must go too.

    The sort it replaces ran on every drain once the pool was saturated --
    10,000 tokens and 5,000 pairs on FFmpeg, ~2/3 of a token collection.
    """
    get = value.get
    zero = (i for i, entry in enumerate(pool) if not get(entry, 0))
    victims = set(itertools.islice(zero, excess))
    if len(victims) == excess:
        return victims
    order = sorted(range(len(pool)), key=lambda i: (get(pool[i], 0), i))
    return set(order[:excess])


def _drop_indices(pool: list, victims: set[int]) -> list:
    """*pool* without the entries at *victims* (non-empty), order kept.

    Victims cluster at the front (oldest uncredited first), so only the
    head up to the last victim is filtered in Python; the tail is one C
    slice. The full comprehension walked 10,000 tokens per drain.
    """
    last = max(victims)
    head = [x for i, x in enumerate(pool[: last + 1]) if i not in victims]
    return head + pool[last + 1 :]


_SiteKey = tuple[str, int]


# Slot marker for a line that folds nothing (CND, malformed): not cached.
def _tail_lines(path: str, offset: int) -> tuple[list[str], int]:
    """Lines of *path* from byte *offset* (no newlines), and the new offset.

    Binary + latin-1, like the record log: the target writes these files, so
    they are not guaranteed to be UTF-8. One decode and one split per drain
    (22 us per 1000 lines; text-mode readlines 29 us).
    """
    with open(path, "rb") as fh:
        fh.seek(offset)
        lines = fh.read().decode("latin-1").split("\n")
        end = fh.tell()

    # "a\nb\n" splits to [a, b, ""]: the tail is not a line.
    if not lines[-1]:
        lines.pop()
    return lines, end


_NO_SLOT = -1
_I64_MAX = 2**63 - 1  # slot arrays are np.int64

# Pending last-fired drains before they are folded into a dict (bounds
# memory when collect_sites runs without a collect_counts reset).
_LAST_FIRED_CHUNKS_MAX = 64


class _SiteLines(dict):
    """Site line text -> slot; a miss parses the line (slow path)."""

    def __init__(self, parse: Callable[[str], int]) -> None:
        super().__init__()
        self._parse = parse

    def __missing__(self, line: str) -> int:
        return self._parse(line)


class _SiteCounters:
    """Per-site (callback, pc) fired / asserted totals, folded per drain.

    ~95% of site lines repeat verbatim. Each distinct ``CNS`` line gets a
    slot (site id, fired, asserted); a drain is one ``map`` over the line
    cache plus ``np.add.at`` into per-site totals:

        lines --map--> slots --gather--> (site, fired, asserted) --add.at--> totals

    ``last_asserted`` (read every exec) is kept as a dict; ``last_fired``
    (no hot-path reader) is built on read.
    """

    def __init__(self, on_drop: Callable[[str], None]) -> None:
        self._on_drop = on_drop
        self._lines = _SiteLines(self._parse)
        self._site_ids: dict[_SiteKey, int] = {}
        self._sites: list[_SiteKey] = []
        self._slot_site = np.zeros(1024, np.int64)
        self._slot_fired = np.zeros(1024, np.int64)
        self._slot_asserted = np.zeros(1024, np.int64)
        self._n_slots = 0
        self._fired = np.zeros(1024, np.int64)
        self._asserted = np.zeros(1024, np.int64)
        # Sites present in each total since its last reset: a reset
        # (``= {}``) empties the view, a seen site with zero fires stays in it.
        self._fired_seen = np.zeros(1024, np.bool_)
        self._asserted_seen = np.zeros(1024, np.bool_)
        self.last_asserted: dict[_SiteKey, int] = {}
        self._last_fired_base: dict[_SiteKey, int] = {}
        self._last_fired_chunks: list[tuple[np.ndarray, np.ndarray]] = []
        self._last_fired: dict[_SiteKey, int] | None = {}
        # SHM site-table slot -> site id (-1: not seen yet); see fold_slots.
        self._shm_slot_site = np.full(SITE_SLOTS, _NO_SLOT, np.int64)

    # ── fold ──────────────────────────────────────────────────────────
    def fold(self, lines: list[str]) -> None:
        """Add one drain's lines to the totals and the last-drain views."""
        if len(self._lines) >= SITE_LINE_CACHE_MAX:
            self._lines.clear()  # memory bound; sites and totals are kept
            self._n_slots = 0
        slots = np.fromiter(map(self._lines.__getitem__, lines), np.int64, len(lines))
        slots = slots[slots != _NO_SLOT]
        site = self._slot_site[slots]
        self._fold_arrays(site, self._slot_fired[slots], self._slot_asserted[slots])

    def fold_slots(
        self,
        slots: np.ndarray,
        fired: np.ndarray,
        asserted: np.ndarray,
        key_of: Callable[[int], _SiteKey],
    ) -> None:
        """Fold one SHM site-table drain (``CmpCounterShm.drain_sites``).

        Table slots keep their key for the segment's life, so the slot ->
        site id map is cached; only a first-seen slot calls *key_of*.
        """
        cache = self._shm_slot_site
        new = slots[cache[slots] < 0]
        for slot in new.tolist():
            cache[slot] = self._site_id(key_of(slot))
        self._fold_arrays(cache[slots], fired, asserted)

    def _fold_arrays(self, site: np.ndarray, fired: np.ndarray, asserted: np.ndarray) -> None:
        """Add per-site (fired, asserted) to the totals and last-drain views."""
        np.add.at(self._fired, site, fired)
        np.add.at(self._asserted, site, asserted)
        self._fired_seen[site] = True
        self._asserted_seen[site] = True

        self._last_fired_chunks.append((site, fired))
        self._last_fired = None
        if len(self._last_fired_chunks) > _LAST_FIRED_CHUNKS_MAX:
            self._last_fired_base = self.last_fired()
            self._last_fired_chunks = []
        self._add_last_asserted(site, asserted)

    def _add_last_asserted(self, site: np.ndarray, asserted: np.ndarray) -> None:
        hit = asserted > 0
        if not hit.any():
            return

        # Sum per distinct hit site, ascending id (the dense version's order),
        # sized by the hits: a zeroed len(sites) array per drain was 34% of fold.
        ids, inv = np.unique(site[hit], return_inverse=True)
        per_site = np.zeros(len(ids), np.int64)
        np.add.at(per_site, inv, asserted[hit])

        last = self.last_asserted
        keys = map(self._sites.__getitem__, ids.tolist())
        if not last:
            # collect_counts empties the view per drain: one C-level insert.
            last.update(zip(keys, per_site.tolist(), strict=True))
            return
        for key, n in zip(keys, per_site.tolist(), strict=True):
            last[key] = last.get(key, 0) + n

    def _parse(self, line: str) -> int:
        """``CNS <cb> <pc> <fired> <asserted>`` -> new slot; ``CND <n>`` is
        reported and, like anything else, folds nothing (not cached)."""
        parts = line.split()
        n = len(parts)
        if n != 5 or parts[0] != "CNS":
            if n == 2 and parts[0] == "CND":
                self._on_drop(parts[1])
            return _NO_SLOT
        try:
            key = (parts[1], int(parts[2], 16))
            fired, asserted = int(parts[3]), int(parts[4])
        except ValueError:
            return _NO_SLOT
        # The target writes this file: a count outside int64 cannot be stored.
        if not (-_I64_MAX <= fired <= _I64_MAX and -_I64_MAX <= asserted <= _I64_MAX):
            return _NO_SLOT

        slot = self._n_slots
        if slot >= len(self._slot_site):
            self._slot_site, self._slot_fired, self._slot_asserted = (
                _grown(a) for a in (self._slot_site, self._slot_fired, self._slot_asserted)
            )
        self._slot_site[slot] = self._site_id(key)
        self._slot_fired[slot] = fired
        self._slot_asserted[slot] = asserted
        self._n_slots = slot + 1
        dict.__setitem__(self._lines, line, slot)
        return slot

    def _site_id(self, key: _SiteKey) -> int:
        sid = self._site_ids.get(key)
        if sid is not None:
            return sid
        sid = len(self._sites)
        self._site_ids[key] = sid
        self._sites.append(key)
        if sid >= len(self._fired):
            self._fired, self._asserted = _grown(self._fired), _grown(self._asserted)
            self._fired_seen = _grown(self._fired_seen)
            self._asserted_seen = _grown(self._asserted_seen)
        return sid

    # ── views ─────────────────────────────────────────────────────────
    def fired_totals(self) -> dict[_SiteKey, int]:
        return self._totals(self._fired, self._fired_seen)

    def asserted_totals(self) -> dict[_SiteKey, int]:
        return self._totals(self._asserted, self._asserted_seen)

    def _totals(self, counts: np.ndarray, seen: np.ndarray) -> dict[_SiteKey, int]:
        """Sites seen since the last reset (zeros included) -> total."""
        ids = np.flatnonzero(seen[: len(self._sites)])
        return dict(
            zip(map(self._sites.__getitem__, ids.tolist()), counts[ids].tolist(), strict=True)
        )

    def set_fired(self, values: dict[_SiteKey, int]) -> None:
        """Replace the fired totals with *values* (``= {}`` resets them)."""
        ids = self._ids_of(values)  # may grow the arrays: fetch them after
        self._fired[:] = 0
        self._fired_seen[:] = False
        self._fired[ids] = list(values.values())
        self._fired_seen[ids] = True

    def set_asserted(self, values: dict[_SiteKey, int]) -> None:
        """Replace the asserted totals with *values* (``= {}`` resets them)."""
        ids = self._ids_of(values)
        self._asserted[:] = 0
        self._asserted_seen[:] = False
        self._asserted[ids] = list(values.values())
        self._asserted_seen[ids] = True

    def _ids_of(self, values: dict[_SiteKey, int]) -> np.ndarray:
        return np.array([self._site_id(k) for k in values], np.int64)

    def last_fired(self) -> dict[_SiteKey, int]:
        """Sites that fired since the last reset -> fires (built on read)."""
        if self._last_fired is not None:
            return self._last_fired
        last = dict(self._last_fired_base)
        sites = self._sites
        for site, fired in self._last_fired_chunks:
            hit = fired > 0
            for sid, n in zip(site[hit].tolist(), fired[hit].tolist(), strict=True):
                key = sites[sid]
                last[key] = last.get(key, 0) + n
        self._last_fired = last
        return last

    def last_fired_cached(self) -> bool:
        """Whether last_fired() is already built (for tests)."""
        return self._last_fired is not None

    def set_last_fired(self, values: dict[_SiteKey, int]) -> None:
        self._last_fired_base = dict(values)
        self._last_fired_chunks = []
        self._last_fired = None


def _grown(arr: np.ndarray) -> np.ndarray:
    """*arr* doubled, zero-filled."""
    return np.concatenate([arr, np.zeros_like(arr)])


def _record_knobs(site_cap: int, scope: DedupScope) -> dict[str, str]:
    """Shim env for the record knobs; defaults set nothing (shim stays as before)."""
    knobs: dict[str, str] = {}
    if site_cap > 0:
        knobs[_SITE_CAP_ENV] = str(site_cap)
    if scope is not DedupScope.DRAIN:
        knobs[_DEDUP_SCOPE_ENV] = scope.value
    return knobs


def _put_env(key: str, value: str) -> None:
    """Set *key* only when it differs: called per exec, values rarely change.

    Each ``os.environ`` assignment is a ``putenv``; comparing first is ~4x
    cheaper and still repairs a value changed elsewhere.
    """
    if os.environ.get(key) != value:
        os.environ[key] = value


def _flip_bytes(pair: tuple[bytes, bytes]) -> tuple[bytes, bytes]:
    """Both operands of an integer pair in the opposite byte order."""
    return pair[0][::-1], pair[1][::-1]


def _guest_tokens(conds: list[tuple], operand_pairs: list[tuple]) -> dict[bytes, None]:
    """Dictionary tokens of one batch, as a big-endian guest holds them in memory.

    The shim logs integers (records with a pc, DIV/GEP) by value, least
    significant byte first: ``0xCAFE1234`` is ``34 12 fe ca`` in the record,
    ``ca fe 12 34`` in the input. Libc operands are memory bytes already.
    """
    tokens: dict[bytes, None] = {}
    for op_a, op_b, _width, _result, pc in conds:
        step = 1 if pc is None else -1
        tokens[op_a[::step]] = None
        tokens[op_b[::step]] = None

    for value, _target in operand_pairs:
        tokens[value[::-1]] = None
    return tokens


class CmplogCollector:
    """Collect and process comparison tracing data from the cmplog shim.

    After each execution, reads the CMP log file, extracts operand pairs,
    and converts them into dictionary tokens for mutation.

    Args:
        max_tokens: Cap on unique operand tokens (default CMPLOG_TOKENS_MAX).
        max_pairs: Cap on unique operand pairs (default CMPLOG_PAIRS_MAX).
        compcov_level: 0 (default) leaves $__AFL_COMPCOV_LEVEL unset, so the
            shim's COMPCOV partial-match feedback never fires. 1 marks only
            comparisons against a compile-time constant; 2 marks all of
            them, including the Layer 1 libc interceptors (memcmp/strcmp/
            strncmp/bcmp and the wide-char variants). Unlike everything
            else this class owns, COMPCOV writes no log this collector
            reads back -- it folds straight into the target's own edge
            map -- so setting it changes what the target's coverage looks
            like without adding anything to drain() output. See the
            "COMPCOV" comment in afl_shim.c ahead of __afl_compcov_mark().
        prune_const: Sets $__AFL_CMP_PRUNE_CONST so the shim drops cmplog
            records of compares against a constant with < 2 bits set or
            < 2 bits clear (WingFuzz). Counters and COMPCOV are unaffected.
        site_cap: Sets $__AFL_CMPLOG_SITE_CAP: a trace-cmp site writes at
            most this many records per drain. <= 0 is off.
        dedup_scope: Sets $__AFL_CMPLOG_DEDUP_SCOPE (see DedupScope).
        record_channel: RecordChannel.SHM offers the shim a shared record
            table ($_CMPLOG_RECORDS_SHM); a shim that cannot attach keeps
            writing text, which is still read.
        record_call_sites: The target's trace-cmp call-site count; sizes the
            record table's site index (None: default size).
        preload: Preload.NONE keeps the shim off LD_PRELOAD (see Preload).
    """

    def __init__(
        self,
        max_tokens: int = 0,
        max_pairs: int = 0,
        workdir: str | None = None,
        site_counts: bool = False,
        fifo_sink: bool = False,
        fifo_max_buffered: int | None = None,
        debug: bool = False,
        compcov_level: int = 0,
        preload: Preload = Preload.SHIM,
        prune_const: bool = False,
        site_cap: int = 0,
        dedup_scope: DedupScope = DedupScope.DRAIN,
        record_channel: RecordChannel = RecordChannel.TEXT,
        record_call_sites: int | None = None,
        order: ByteOrder = ByteOrder.LITTLE,
    ):
        self._order = order  # the target's: how both segments store words
        self.log_path: str | None = None
        self.preload = preload
        # --cmplog-fifo-sink: _CMPLOG_OUT is a FIFO drained continuously by
        # a background thread (_FifoDrain) instead of a regular file read
        # with seek/truncate. See _FifoDrain's docstring for why.
        self.fifo_sink = bool(fifo_sink)
        # Maximum bytes buffered in the FIFO drain thread. None means 8 MB default.
        # 0 means unlimited (buffer grows until OOM).
        self.fifo_max_buffered = fifo_max_buffered
        # Gated per-drain read message; see CmplogCollector(debug=).
        self.debug = bool(debug)
        # Runtime-only toggle for the shim's COMPCOV layer; clamped the same
        # way __afl_cmplog_init() clamps $__AFL_COMPCOV_LEVEL so a caller
        # passing e.g. 5 doesn't silently disagree with what the shim does
        # with it.
        self.compcov_level = 0 if compcov_level < 0 else (2 if compcov_level > 2 else compcov_level)
        self.prune_const = bool(prune_const)
        self._knobs = _record_knobs(site_cap, dedup_scope)
        self._fifo: _FifoDrain | None = None
        # Releases _fifo if this collector is collected without stop().
        self._fifo_release: weakref.finalize | None = None
        # Trailing bytes from the last drain with no terminating '\n' yet
        # -- carried over so a line split across two drains isn't parsed
        # (and discarded) as two partial records.
        self._fifo_partial: bytes = b""
        # Set when a line outgrew _FIFO_PARTIAL_MAX: bytes through its
        # newline are dropped, so its tail is never parsed as a record.
        self._fifo_discard = False
        self.tokens: list[bytes] = []
        self._token_set: set[bytes] = set()
        # Operand pairs: (operand_a, operand_b) for input-to-state matching
        self.pairs: list[tuple[bytes, bytes]] = []
        # Ordered CondStmt list from the MOST RECENT drain only, in encounter
        # order, each record carrying its comparison PC. `pairs` above cannot
        # serve a consumer that needs either property: it is campaign-wide,
        # keeps a pair only the first time it is ever seen, is capped at
        # _MAX_PAIRS with eviction, and is drained on an interval once
        # saturated -- so its iteration order is first-sighting order across
        # many executions, not the order operands were compared in, and
        # repeated values are gone entirely. A generator drained at one call
        # site emits one value per query at one PC, so recovering its stream
        # needs exactly the order and the PC that `pairs` discards.
        # Replaced wholesale each drain, so it never grows unbounded.
        self.last_conds: list[CondStmt] = []
        # This drain's operand pairs (conds + operand records), encounter
        # order, deduplicated. Replaced each drain; read by --i2s-fixpoint.
        self.last_pairs: list[tuple[bytes, bytes]] = []
        # Occurrence count: how many times each pair has been observed across
        # runs. Higher counts = more reliable comparison signals. Pruned with
        # _pair_set at the eviction site, so it stays bounded by _max_pairs.
        self._pair_occurrence: dict[tuple[bytes, bytes], int] = {}
        # Raw CMP line -> parse, across drains (track_parser.CMP_PARSE_CACHE_MAX).
        self._cond_cache: dict[str, tuple | None] = {}
        self._pair_set: set[tuple[bytes, bytes]] = set()
        # Pairs discovered but not yet handed to the redqueen input-to-state
        # scan. A queue rather than a high-water index into self.pairs: that
        # list is rebuilt at the eviction site, so an index into it stops
        # meaning "everything below here was scanned" the first time the pool
        # saturates -- and since eviction pins len(pairs) at _max_pairs, the
        # index caught up to the length and the scan went permanently dead.
        # Pruned alongside _pair_set on eviction, and bounded by _max_pairs so
        # a consumer that never drains it (cmplog on, redqueen unreachable)
        # cannot grow it without limit.
        self._pending_redqueen: list[tuple[bytes, bytes]] = []
        # PC mapping: pair -> program counter (optional, from trace-mode shim)
        self._pair_pc: dict[tuple[bytes, bytes], int | None] = {}
        # (op_a, op_b) -> (result, width). The shim already emits the
        # comparison outcome (-1 a<b / 0 a==b / 1 a>b) and operand width;
        # both are needed to negate a branch predicate rather than merely
        # replay the operands that reached it.
        self._pair_cmp: dict[tuple[bytes, bytes], tuple[int, int]] = {}
        self._shim_path: str | None = None
        self._shim_handle = None
        # Pre-mutation values of the os.environ keys setup_env_for_run owns,
        # captured once so restore_env() can put them back. None = never set up.
        self._env_saved: dict[str, str | None] | None = None
        self.workdir: str | None = workdir  # dir for runtime log files
        # Value-density signal: how often each token/pair was present
        # when a coverage gain was detected. Higher = more valuable.
        self._token_value: dict[bytes, int] = {}
        self._pair_value: dict[tuple[bytes, bytes], int] = {}
        # Hash candidates: pairs that look like checksums/CRCs and should
        # be skipped by the I2S encoding engine to avoid wasted execs.
        self.hash_candidates: set[tuple[bytes, bytes]] = set()
        # Multi-run comparison history: input_hash -> set of observed pairs.
        # Used to detect which comparisons are consistently triggered by
        # which input variants (cross-referencing colored vs uncolored runs).
        self._run_history: dict[int, set[tuple[bytes, bytes]]] = {}
        # Gains observed since the last _age_values() pass.
        self._gains_since_age: int = 0
        self.evicted_token_count: int = 0  # total tokens evicted due to cap
        self.evicted_pair_count: int = 0  # total pairs evicted due to cap
        # Overridable caps (0 = use module default)
        self._max_tokens = max_tokens if max_tokens > 0 else CMPLOG_TOKENS_MAX
        self._max_pairs = max_pairs if max_pairs > 0 else CMPLOG_PAIRS_MAX

        # Campaign dedup: the shim drops records it already wrote, but the
        # pool evicts. Rescope once per pool turnover so evicted pairs can
        # come back. Decided here, once: drain scope is never stale.
        self._rescope_mark = 0
        campaign = dedup_scope is DedupScope.CAMPAIGN
        self.take_stale_scope = self._stale_campaign if campaign else _never_stale
        # File offset: only read new data since last collection.
        # Without this, collect_tokens re-reads the entire file (5M+ lines)
        # on every call, dominating runtime at 60%+ CPU.
        self._read_offset: int = 0
        # Per-callback comparison counters, fed by the shim's $_CMPLOG_COUNTS
        # sidecar. Keyed by callback name ("memcmp", "trace_const_cmp4", ...);
        # cumulative for the run, summed from the shim's per-dump deltas.
        self.counts_path: str | None = None
        self.cmp_fired: dict[str, int] = {}
        self.cmp_asserted: dict[str, int] = {}
        self._counts_offset: int = 0
        # What the most recent drain added, keyed the same way. Only useful
        # when the drain happens on an execution boundary -- see
        # collect_counts() -- in which case it is that execution's own
        # comparison vector rather than a slice of the run total.
        self.last_fired: dict[str, int] = {}
        self.last_asserted: dict[str, int] = {}
        # Fast and slow EWMAs of the per-execution fire count, per callback.
        # Fed only by drains that actually read something -- see
        # _update_rates.
        self.cmp_rate_fast: dict[str, float] = {}
        self.cmp_rate_slow: dict[str, float] = {}
        # Per-SITE counters, keyed (callback, pc). Off unless asked for:
        # the shim pays a hash and a probe per comparison for these, and
        # nothing here is worth that on a target nobody is investigating.
        self.site_counts_enabled = bool(site_counts)
        self.sites_path: str | None = None
        # site_fired / site_asserted and the per-drain last_site_fired /
        # last_site_asserted (parallel to last_asserted; only meaningful when
        # collect_sites runs on an execution boundary, via collect_counts)
        # are views over this; see _SiteCounters.
        self._sites = _SiteCounters(self._note_site_drops)
        self.site_dropped = 0
        # True once the shim's fixed-size site table has refused at least one
        # insertion.  The table never grows or evicts, so from that point the
        # per-site view is a subset rather than a census and consumers that
        # need completeness (the cmp-progress channel) must keep reading the
        # per-callback vector too.
        self.sites_saturated = False
        self._sites_offset: int = 0
        # Counters segment ($_CMPLOG_COUNTS_SHM); used once a shim marks it.
        self.counts_shm: CmpCounterShm | None = None
        # Record table (RecordChannel.SHM), created on first setup_env.
        self.record_channel = record_channel
        self.records_shm: CmpRecordShm | None = None
        self._record_sites = site_slots_for(record_call_sites)
        # Records the table refused, run totals: sum and by cause.
        self.records_dropped = 0
        self.records_drops = RecDrops(0, 0, 0, 0)

    def start(self) -> bool:
        """Compile the LD_PRELOAD comparison-logging shim.

        Built from afl_shim.c with ``-D__AFL_PRELOAD_ONLY``: the libc and
        trace-cmp layers only, no ``__afl_map_shm`` / ``__afl_map_reset`` /
        ``__sanitizer_cov_trace_pc_guard``. Emitting those was what let the
        old cmplog_shim.so win the global lookup ahead of an instrumented
        target and leave its ``__afl_area`` NULL.

        Only needed for targets that were not built with the shim compiled
        in; when it is compiled in, ``_detect_cmplog`` finds ``__cmplog_reset``
        and no preload happens.
        """
        from fuzzer_tool.adapters.shim_factory import _find_compiler

        shim_src = os.path.join(os.path.dirname(__file__), "..", "adapters", "afl_shim.c")
        if not os.path.exists(shim_src):
            log.warning("afl_shim.c not found at %s", shim_src)
            return False

        # Use disk-backed directory (avoid tmpfs-full failures)
        cmplog_dir = _get_cmplog_dir()
        # Sweep artifacts abandoned by runs that never reached stop(). This
        # is the same directory the shim cache prune below already walks.
        _cleanup_stale_cmplog_files()
        # Key the cached artifact on the source digest so any edit to
        # afl_shim.c forces a recompile instead of silently loading a
        # stale .so for the life of the machine.
        try:
            with open(shim_src, "rb") as _f:
                _digest = hashlib.sha256(_f.read()).hexdigest()[:16]
        except OSError as e:
            log.warning("Could not read cmplog shim source %s: %s", shim_src, e)
            return False
        out_path = os.path.join(cmplog_dir, f"fuzz_cmplog_shim.{_digest}.so")
        if os.path.exists(out_path):
            self._shim_path = out_path
            log.info("Cmplog shim cached: %s", out_path)
        else:
            try:
                compiler = _find_compiler()
                # Strip ASAN from subprocess env — libasan's LeakSanitizer
                # causes false-positive leak reports in the compiler itself.
                _env = os.environ.copy()
                _env.pop("ASAN_OPTIONS", None)
                _env.pop("LSAN_OPTIONS", None)
                _ld_preload = _env.get("LD_PRELOAD", "")
                if _ld_preload:
                    _parts = [p for p in _ld_preload.split(":") if "libasan" not in p]
                    _env["LD_PRELOAD"] = ":".join(_parts) if _parts else ""
                result = __import__("subprocess").run(
                    [
                        compiler,
                        "-shared",
                        "-fPIC",
                        "-O2",
                        "-D__AFL_PRELOAD_ONLY",
                        "-ldl",
                        "-o",
                        out_path,
                        shim_src,
                    ],
                    capture_output=True,
                    timeout=30,
                    env=_env,
                )
                if result.returncode == 0 and os.path.exists(out_path):
                    self._shim_path = out_path
                    log.info("Cmplog shim compiled: %s", out_path)
                else:
                    log.warning("Cmplog shim compilation failed: %s", result.stderr.decode()[:200])
            except Exception as e:
                log.warning("Cmplog shim compilation error: %s", e)

        # Reclaim superseded digests only once the current object exists, so
        # a failed compile never leaves the cache empty.
        if self._shim_path:
            _prune_stale_shims(cmplog_dir, os.path.basename(self._shim_path))

        return self._shim_path is not None

    def _sites_path_for(self, log_path: str) -> str:
        """Sidecar path for the per-site counters.

        Its own file rather than more lines in the counts sidecar: this one
        carries an entry per call site rather than per callback, so it is
        the larger and noisier of the two and gets its own size cap and its
        own read offset.
        """
        return log_path + ".sites"

    def _counts_path_for(self, log_path: str) -> str:
        """Sidecar path for the shim's per-callback comparison counters.

        A separate file from the record stream on purpose. ``collect_tokens``
        caps its read at 10k lines and truncates whatever it did not reach,
        and ``_rotate_cmplog`` discards the stream wholesale past the size
        cap -- a counter record riding along in it would be dropped silently
        and the totals would drift low precisely on the noisiest targets.
        """
        base, dot, _ext = log_path.rpartition(".")
        return (base if dot else log_path) + ".counts"

    def _ensure_log_path(self):
        """Pick ``log_path`` once and, in fifo_sink mode, create the FIFO
        and start its drain thread before returning.

        Creating the FIFO (and starting the reader) here rather than
        leaving it to whatever opens ``_CMPLOG_OUT`` first matters: the
        reader must exist before the target's shim constructor runs, or
        the shim's first (lazy-reopen-driven) open finds no reader and
        the record it was about to write is dropped rather than queued.
        """
        if self.log_path is not None:
            return
        log_dir = self.workdir or _get_cmplog_dir()
        os.makedirs(log_dir, exist_ok=True)
        if self.fifo_sink:
            # Create a FIFO directly for the cmplog sink
            self.log_path = os.path.join(log_dir, f"fuzz_cmplog_{uuid.uuid4().hex[:12]}.fifo")
            self._fifo = _FifoDrain(
                self.log_path, max_buffered=self.fifo_max_buffered, debug=self.debug
            )
            # The drain thread pins the drain, not this collector: a collector
            # dropped without stop() must still release its fds and thread.
            self._fifo_release = weakref.finalize(self, self._fifo.release)
            print(f"[*] Cmplog: open fifo file {self.log_path}")
        else:
            # For file sink, create a regular file
            local_id = uuid.uuid4().hex[:12]
            self.log_path = os.path.join(log_dir, f"fuzz_cmplog_{local_id}.cmplog")
            with contextlib.suppress(OSError), open(self.log_path, "w") as f:
                f.truncate(0)

    def setup_env(self, env: dict[str, str]) -> dict[str, str]:
        """Add cmplog env vars to the execution environment.

        Reuses (truncates) the existing log_path if one exists, or creates
        a fresh log file on first call. Adds _CMPLOG_OUT + LD_PRELOAD
        to *env*. Used for subprocess execution paths (fork+exec).

        Both the symbol-based shim and trace-cmp shim are prepended to
        LD_PRELOAD when available. They export different symbols and write
        to the same _CMPLOG_OUT file.

        Args:
            env: Current environment dict.

        Returns:
            Modified env with LD_PRELOAD and _CMPLOG_OUT set.
        """
        if not self._shim_path:
            return env

        self._ensure_log_path()
        if not self.fifo_sink and os.path.exists(self.log_path):
            # Truncate so the child writes fresh data from position 0.
            # Not applicable in fifo_sink mode: the pipe is continuously
            # drained by _FifoDrain, so there is never stale data sitting
            # in it to truncate away.
            with contextlib.suppress(OSError), open(self.log_path, "w") as f:
                f.truncate(0)
        self.counts_path = self._counts_path_for(self.log_path)
        if self.site_counts_enabled:
            self.sites_path = self._sites_path_for(self.log_path)
        env = dict(env)  # copy
        env["_CMPLOG_OUT"] = self.log_path
        env["_CMPLOG_COUNTS"] = self.counts_path
        shm_id = self._counts_shm_id()
        if shm_id:
            env[CMP_SHM_ENV] = shm_id
        if self.sites_path:
            env["_CMPLOG_SITE_COUNTS"] = self.sites_path
        if self.compcov_level:
            env["__AFL_COMPCOV_LEVEL"] = str(self.compcov_level)
        if self.prune_const:
            env[_PRUNE_CONST_ENV] = "1"
        env.update(self._knobs)
        rec_id = self._records_shm_id()
        if rec_id:
            env[CMPLOG_REC_ENV] = rec_id

        # Prepend the unified shim to LD_PRELOAD
        if self._shim_path and self.preload is Preload.SHIM:
            existing = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{self._shim_path}:{existing}" if existing else self._shim_path
            env["ASAN_OPTIONS"] = _asan_link_order_off(env.get("ASAN_OPTIONS"))

        return env

    def _records_shm_id(self) -> str | None:
        """Id of the record table (SHM channel), created on first use; None otherwise."""
        if self.record_channel is not RecordChannel.SHM:
            return None
        if self.records_shm is None:
            try:
                self.records_shm = CmpRecordShm(int_sites=self._record_sites, order=self._order)
            except OSError:
                log.warning("Cmplog: no record table segment; records stay on text")
                self.record_channel = RecordChannel.TEXT
                return None
        return self.records_shm.env_id

    def _drain_records(self) -> list[tuple]:
        """Cond tuples the shim wrote to the record table since the last drain."""
        shm = self.records_shm
        if shm is None or not shm.attached:
            return []
        conds = shm.drain()
        drops = shm.take_dropped()
        if any(drops):
            self.records_drops = RecDrops(*map(sum, zip(self.records_drops, drops, strict=True)))
            self.records_dropped += sum(drops)
        return conds

    def _counts_shm_id(self) -> str | None:
        """Id of the counters segment, created on first use; None if unavailable."""
        if self.counts_shm is None:
            try:
                self.counts_shm = CmpCounterShm(self._order)
            except OSError:
                log.debug("Cmplog: no counters segment; using text sidecars", exc_info=True)
                return None
        return self.counts_shm.env_id

    def setup_env_for_run(self):
        """Set _CMPLOG_OUT in the current process environment.

        Used by inprocess and persistent execution paths where the target
        runs inside the fuzzer process (or a long-lived child) and inherits
        os.environ rather than a per-call env dict.

        Reuses the current log_path if one exists; creates a new one on first call.
        The cmplog shim (whether LD_PRELOAD'd or compiled into the target .so)
        reads _CMPLOG_OUT at constructor time.

        The unified shim provides both libc interposition and compiler-IR
        callbacks. Placed before any ASAN library so coverage/tracecmp
        symbols resolve to the shim, not ASAN's built-in no-op stubs.

        The prior values are recorded on first call so ``restore_env()`` can
        put them back. Process-global LD_PRELOAD outlives the run that wanted
        it, and the shim conflicts with the ASAN runtime -- an unrestored
        preload turns every later subprocess exec into a run that finds
        nothing, with no error anywhere. See ``restore_env``.
        """
        self._ensure_log_path()

        # Snapshot once, before the first mutation. Re-snapshotting on a later
        # call would capture our own LD_PRELOAD and make restore a no-op --
        # and this is called before *every* execution, not once per run.
        if self._env_saved is None:
            self._env_saved = {
                k: os.environ.get(k)
                for k in (
                    "_CMPLOG_OUT",
                    "_CMPLOG_COUNTS",
                    "_CMPLOG_SITE_COUNTS",
                    CMP_SHM_ENV,
                    "LD_PRELOAD",
                    "ASAN_OPTIONS",
                    "__AFL_COMPCOV_LEVEL",
                    _PRUNE_CONST_ENV,
                    _SITE_CAP_ENV,
                    _DEDUP_SCOPE_ENV,
                    CMPLOG_REC_ENV,
                )
            }

        self.counts_path = self._counts_path_for(self.log_path)
        if self.site_counts_enabled:
            self.sites_path = self._sites_path_for(self.log_path)
        _put_env("_CMPLOG_OUT", self.log_path)
        _put_env("_CMPLOG_COUNTS", self.counts_path)
        shm_id = self._counts_shm_id()
        if shm_id:
            _put_env(CMP_SHM_ENV, shm_id)
        if self.sites_path:
            _put_env("_CMPLOG_SITE_COUNTS", self.sites_path)
        if self.compcov_level:
            _put_env("__AFL_COMPCOV_LEVEL", str(self.compcov_level))
        if self.prune_const:
            _put_env(_PRUNE_CONST_ENV, "1")
        for key, value in self._knobs.items():
            _put_env(key, value)
        rec_id = self._records_shm_id()
        if rec_id:
            _put_env(CMPLOG_REC_ENV, rec_id)

        if not self._shim_path or self.preload is Preload.NONE:
            return

        # Shim may already be preloaded by the caller; the option still applies.
        os.environ["ASAN_OPTIONS"] = _asan_link_order_off(os.environ.get("ASAN_OPTIONS"))
        if self._shim_path not in os.environ.get("LD_PRELOAD", ""):
            existing = os.environ.get("LD_PRELOAD", "")
            os.environ["LD_PRELOAD"] = (
                f"{self._shim_path}:{existing}" if existing else self._shim_path
            )

    def restore_env(self) -> None:
        """Undo ``setup_env_for_run``'s mutations of ``os.environ``.

        Restores ``_CMPLOG_OUT`` and ``LD_PRELOAD`` to whatever they were
        before the first ``setup_env_for_run`` call, deleting keys that were
        absent rather than leaving an empty string behind (the linker treats
        ``LD_PRELOAD=""`` and an unset LD_PRELOAD alike, but a bare
        ``os.environ`` comparison does not, and that is what test guards and
        ``_clean_env`` callers see).

        Idempotent, and a no-op if setup was never called.
        """
        if self._env_saved is None:
            return
        for key, prior in self._env_saved.items():
            if prior is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior
        self._env_saved = None

    def preload_shims(self) -> bool:
        """Load the unified cmplog shim into the current process via ctypes.

        Used in direct_lite mode where LD_PRELOAD can't affect ctypes.CDLL
        (the dynamic linker resolves LD_PRELOAD at process start). Loads the
        shim .so with RTLD_GLOBAL so the target .so can resolve undefined
        symbols (__sanitizer_cov_trace_cmp*, etc.) at CDLL time.

        Stores the loaded shim handle for later flush/reset calls.

        Returns:
            True if the shim was loaded successfully.
        """
        import ctypes

        self._shim_handles: list[ctypes.CDLL] = []
        if self._shim_path and os.path.exists(self._shim_path):
            try:
                handle = ctypes.CDLL(self._shim_path, mode=ctypes.RTLD_GLOBAL)
                self._shim_handles = [handle]
                return True
            except OSError:
                log.debug("Failed to preload shim: %s", self._shim_path)
        return False

    def flush_shims(self):
        """Flush the cmplog buffer to disk.

        Calls __tracecmp_flush on the loaded shim handle.
        The unified shim provides __tracecmp_flush (alias for flush_buffer +
        fflush) via the same .so as __cmplog_reset.
        """
        for handle in getattr(self, "_shim_handles", []):
            try:
                fn = getattr(handle, "__tracecmp_flush", None)
                if fn is not None:
                    fn()
            except (AttributeError, OSError):
                pass

    def reset_log(self):
        """Reset the cmplog log file after a direct_lite execution.

        When cmplog is compiled into the target .so, the shim keeps the
        file open in append mode across calls. The fuzzer calls this after
        reading tokens to truncate the file so the shim writes fresh data
        on the next call.

        If the .so exposes __cmplog_reset, calls it via ctypes to truncate
        the file from inside the .so. Otherwise falls back to truncating
        the file externally (works when the .so closes/reopens on each
        constructor, e.g. LD_PRELOAD in subprocess mode — harmless no-op
        for the per-call temp-file path).

        If the file exceeds CMPLOG_FILE_MAX_BYTES, hard-resets it via
        _rotate_cmplog, which truncates in place rather than truncating
        through the normal path below. The log path never changes.
        """
        if not self.log_path:
            return

        if self.fifo_sink:
            # No-op by design: the background drain thread already owns
            # and continuously empties the pipe, so there is no on-disk
            # backlog to truncate and no size cap to check against (see
            # _FifoDrain._MAX_BUFFERED for the analogous bound instead).
            return

        try:
            size = os.path.getsize(self.log_path)
        except OSError:
            size = 0

        if size > CMPLOG_FILE_MAX_BYTES:
            self._rotate_cmplog()
            return

        try:
            with open(self.log_path, "w") as f:
                f.truncate(0)
        except OSError:
            pass
        self._read_offset = 0

    def _rotate_cmplog(self):
        """Hard-reset the cmplog file when it exceeds the size cap.

        Truncates **in place**, keeping the same path. An earlier version
        created a fresh file and repointed _CMPLOG_OUT at it, which was wrong
        in two ways:

        1. The superseded file was never unlinked, so disk growth stayed
           unbounded -- an unbounded *number* of 100 MB files rather than one
           unbounded file. With the workdir under corpus_dir (93ce70b) they
           piled up inside the corpus.
        2. ``os.environ`` reaches a ctypes-loaded shim (setitem calls putenv)
           and any subprocess spawned afterwards, but *not* a target already
           exec'd with the old environment. A forkserver child would call
           getenv("_CMPLOG_OUT") on its lazy reopen, get the stale path, and
           carry on filling the very file rotation meant to retire -- while
           the collector read a new file that stayed empty.

        Keeping the path fixed removes both problems: nothing accumulates and
        there is no new value to propagate. The records are transient (already
        consumed by collect_tokens), so there is nothing worth preserving.

        Truncation is safe against a live writer because the shim opens with
        O_APPEND, so its next write lands at the new end-of-file rather than
        at a stale offset -- no sparse re-growth.
        """
        if not self.log_path:
            return

        # Preferred: let the shim truncate through its own fd, which also
        # resets its internal offset. Covers the compiled-in case where the
        # fd stays open across executions.
        reset_ok = False
        for handle in getattr(self, "_shim_handles", []):
            try:
                reset = getattr(handle, "__cmplog_reset", None)
                if reset is not None:
                    reset()
                    reset_ok = True
            except (AttributeError, OSError):
                pass

        # Fallback (and belt-and-braces after the shim reset): truncate
        # externally. Correct for LD_PRELOAD/subprocess shims, which reopen
        # per exec, and a harmless no-op when the shim already zeroed it.
        try:
            with open(self.log_path, "r+b") as f:
                f.truncate(0)
        except OSError:
            if not reset_ok:
                log.warning("Cmplog: could not truncate oversized log %s", self.log_path)
                return

        self._read_offset = 0
        log.info(
            "Cmplog: truncated %s after exceeding %d bytes",
            self.log_path,
            CMPLOG_FILE_MAX_BYTES,
        )

    def collect_tokens(
        self, counts: CountsDrain = CountsDrain.DRAIN, probe: bool = False
    ) -> list[bytes]:
        """Read new cmplog data and extract operand tokens and pairs.

        Reads from the current file position up to CMPLOG_MAX_LINES_PER_READ
        lines. The token/pair sets are deduplicated, so once the pool is
        saturated, additional reads yield diminishing returns. Capping the
        read prevents 740K+ line scans from dominating CPU (was 60%+).

        Anything past the cap is lost rather than left for the next call:
        the file is truncated on the way out and the caller resets the
        shim's own offset right after. Whatever the cap drops, it drops --
        which is the intended trade, but it does mean the cap must not also
        drop the lines it *did* read.

        Args:
            counts: SKIP when the caller drained the counters on the
                execution boundary (FuzzRound._execute); DRAIN otherwise.
            probe: a one-off inspection run (``Fuzzer._i2s_probe``): report
                this drain's pairs and tokens but leave the pool untouched
                (see ``_parse_lines``).

        Returns:
            List of unique byte sequences found in comparison operands.
            Also populates self.pairs with (operand_a, operand_b) tuples
            for input-to-state redqueen matching.
        """
        # Drained first, and outside the log-missing guard below: the
        # counters live on their own file and stay meaningful even when the
        # record stream is empty (a target whose comparisons all *pass*
        # writes no layer-1 records at all, yet is exactly the target whose
        # asserted counts you want to see).
        if counts is CountsDrain.DRAIN:
            self.collect_counts()
        # Early returns below mean "this drain saw nothing", not "same as last".
        self.last_pairs = []
        # Table records first: the text stream may be empty while they are not.
        table = self._drain_records()

        if self.fifo_sink:
            return self._collect_tokens_fifo(table, probe)

        if not self.log_path or not os.path.exists(self.log_path):
            log.debug("collect_tokens: log missing or empty path=%s", self.log_path)
            return self._parse_lines([], table, probe) if table else []

        try:
            if os.path.getsize(self.log_path) > CMPLOG_FILE_MAX_BYTES:
                self._rotate_cmplog()
        except OSError:
            pass

        # Bounded readline() loop rather than `for line in f` with a break.
        # Iterating a text-mode file fills a read-ahead buffer and disables
        # tell(), so abandoning the iterator mid-buffer -- which is exactly
        # what the cap does -- made the following tell() raise OSError
        # ("telling position disabled by next() call"). The handler below
        # then discarded new_lines, and the truncate at the end of this
        # method destroyed the records, so a drain carrying one line more
        # than the cap harvested *nothing at all* instead of the cap's worth.
        # readline() needs no tell(): the offset is the sum of what was read.
        # Binary + latin-1 to match _collect_tokens_fifo()'s decoding and to
        # keep the byte offset exact regardless of the ambient locale.
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self._read_offset)
                consumed = self._read_offset
                new_lines = []
                for _ in range(CMPLOG_MAX_LINES_PER_READ):
                    raw = f.readline()
                    if not raw:
                        break
                    consumed += len(raw)
                    new_lines.append(raw.decode("latin-1"))
                self._read_offset = consumed
        except OSError as e:
            log.debug("Failed to read cmplog file: %s", e)
            new_lines = []

        log.debug("collect_tokens: read %d new lines from %s", len(new_lines), self.log_path)

        new_tokens = self._parse_lines(new_lines, table, probe)

        with contextlib.suppress(OSError), open(self.log_path, "w") as f:
            f.truncate(0)
        self._read_offset = 0

        return new_tokens

    def _collect_tokens_fifo(self, table: list[tuple], probe: bool = False) -> list[bytes]:
        """FIFO-sink variant of collect_tokens.

        Drains the background thread's buffer instead of reading a file.
        No seek/truncate/rotate: the pipe is continuously emptied by
        _FifoDrain, so there is no on-disk backlog to manage.
        """
        data = self._fifo.drain() if self._fifo else b""

        # Finish dropping an overlong line: skip through its newline.
        if self._fifo_discard:
            nl = data.find(b"\n")
            if nl == -1:
                return self._parse_lines([], table, probe) if table else []
            self._fifo_discard = False
            data = data[nl + 1 :]

        last_nl = data.rfind(b"\n")
        if last_nl == -1:
            # Reassemble lines split across drain boundaries. The carried
            # partial holds no newline, so it only extends the first line.
            if len(self._fifo_partial) + len(data) > _FIFO_PARTIAL_MAX:
                self._fifo_partial = b""
                self._fifo_discard = True
            else:
                self._fifo_partial += data
            return self._parse_lines([], table, probe) if table else []

        # Carry the trailing partial line, under the same cap.
        head = self._fifo_partial
        self._fifo_partial = b""
        self._fifo_discard = len(data) - last_nl - 1 > _FIFO_PARTIAL_MAX
        if not self._fifo_discard:
            self._fifo_partial = data[last_nl + 1 :]

        # Same cap as the file path: the remainder is dropped, not deferred.
        # Cap before joining, so dropped lines are never copied.
        end = _lines_end(data, CMPLOG_MAX_LINES_PER_READ, last_nl + 1)
        new_lines = (head + data[:end]).decode("latin-1").splitlines()
        return self._parse_lines(new_lines, table, probe)

    def _parse_lines(
        self, new_lines: list[str], table: list[tuple] = (), probe: bool = False
    ) -> list[bytes]:
        """Shared line parser for both file and FIFO paths.

        *table*: cond tuples from the record table, merged after the text's.
        *probe*: report this batch's pairs and tokens, but change no pool
        state. A probe (``Fuzzer._i2s_probe``) runs the target on one seed
        plus one-byte mutants up to hundreds of times per search; its drains
        would otherwise drive pair eviction, occurrence counts and hash
        detection for data the regular collect rounds see anyway.
        """
        # Insertion-ordered rather than sets: the order these land in
        # self.tokens is the order eviction retires them in, and iterating a
        # set of bytes follows PYTHONHASHSEED. See _evict_tokens.
        tokens: dict[bytes, None] = {}
        new_pairs: list[tuple[bytes, bytes]] = []
        batch_pairs: dict[tuple[bytes, bytes], None] = {}
        # Built once here rather than re-parsed by the consumer:
        # The parse is the only thing that keeps encounter order and the PC
        # field, and this is the one place the raw lines exist. Plain tuples:
        # CondStmt objects are built only if last_conds is read.
        # A drain repeats each line many times (~200k lines, ~10k distinct
        # on FFmpeg). Both parsers dedupe downstream, so drop repeats once at
        # C level (order kept) instead of stripping and probing each copy.
        new_lines = list(dict.fromkeys(new_lines))
        cond_tuples = cond_tuples_from_cmplog_text(new_lines, cache=self._cond_cache)
        if table:
            cond_tuples = list(dict.fromkeys(cond_tuples + table))
        self._last_cond_tuples = cond_tuples
        self._last_conds = None
        self._ingest_conds(cond_tuples, tokens, new_pairs, batch_pairs, probe)

        operand_pairs = pairs_from_operand_records(new_lines)
        for pair in operand_pairs:
            if not probe and pair not in self._pair_set:
                self._pair_set.add(pair)
                new_pairs.append(pair)
            batch_pairs[pair] = None
            tokens[pair[0]] = None

        if self._order is ByteOrder.BIG:
            tokens = _guest_tokens(cond_tuples, operand_pairs)

        self.last_pairs = list(batch_pairs)
        if probe:
            # Inspect only: the pool, its eviction order and the redqueen
            # queue keep the state the regular collect rounds gave them.
            return [t for t in tokens if t not in self._token_set]

        occurrence = self._pair_occurrence
        count = occurrence.get
        for pair in batch_pairs:
            occurrence[pair] = count(pair, 0) + 1

        new_tokens = [t for t in tokens if t not in self._token_set]
        self._token_set.update(tokens)
        self.tokens.extend(new_tokens)
        self.pairs.extend(new_pairs)
        self._pending_redqueen.extend(new_pairs)
        if len(self._pending_redqueen) > self._max_pairs:
            # Drop from the front: the tail is the recent comparison
            # frontier, which is the half worth scanning.
            del self._pending_redqueen[: len(self._pending_redqueen) - self._max_pairs]

        self._evict_tokens()
        self._evict_pairs()
        self._after_batch(new_tokens, new_pairs)
        return new_tokens

    def _ingest_conds(
        self, conds, tokens: dict, new_pairs: list, batch_pairs: dict, probe: bool = False
    ) -> None:
        """Record each comparison's operand pair (+ PC / result) and tokens.

        *conds* are ``(op_a, op_b, width, result, pc)`` tuples. *probe* keeps
        the batch (pairs and tokens) but writes nothing into the pool maps.
        """
        pair_set = self._pair_set
        for op_a, op_b, width, result, pc in conds:
            pair = (op_a, op_b)
            if not probe and pair not in pair_set:
                pair_set.add(pair)
                new_pairs.append(pair)
                if pc is not None:
                    self._pair_pc[pair] = pc
                if result is not None and width is not None:
                    self._pair_cmp[pair] = (result, width)
            batch_pairs[pair] = None
            tokens[op_a] = None
            tokens[op_b] = None

    @property
    def last_conds(self) -> list[CondStmt]:
        """This drain's CondStmt list, built on first read (see _parse_lines)."""
        if self._last_conds is None:
            self._last_conds = conds_from_tuples(self._last_cond_tuples)
        return self._last_conds

    @last_conds.setter
    def last_conds(self, value: list[CondStmt]) -> None:
        self._last_conds = value
        self._last_cond_tuples = ()

    def _after_batch(self, new_tokens: list[bytes], new_pairs: list) -> None:
        """Log the batch and flag hash-like pairs that survived eviction."""
        if new_tokens:
            log.info(
                "Cmplog: found %d new tokens, %d new pairs (total: %d tokens, %d pairs)",
                len(new_tokens),
                len(new_pairs),
                len(self.tokens),
                len(self.pairs),
            )

        # Eviction above already ran: flag only pairs still held, or the
        # flag outlives its pair and hash_candidates grows without bound.
        held = [p for p in new_pairs if p in self._pair_set]
        if held:
            n_hash = self.detect_hash_candidates(held)
            if n_hash:
                log.info("Cmplog: flagged %d hash-like pairs (skipped by encoder)", n_hash)

    def _evict_tokens(self) -> None:
        """Trim the token pool back to its cap, oldest-and-least-valued first.

        Victims are chosen by ``(value, insertion index)`` ascending and
        survivors keep insertion order. Both halves of that matter:

        - The old pass scored over ``self._token_set`` and rebuilt
          ``self.tokens`` from it, so *which* entries were evicted and the
          order the survivors were handed to the mutators both followed
          ``PYTHONHASHSEED``. A fixed ``--seed`` did not reproduce, and
          ``-j N`` workers fed the identical record stream kept divergent
          pools. ``docs/refs/bug-classes.md`` already bans builtin ``hash()``
          for anything shared across processes; set iteration order is that
          hash.
        - Insertion index as the tiebreak makes the zero-value mass -- which
          is nearly all of it -- rotate FIFO instead of freezing. That is the
          behaviour a record stream wants: a comparison the target keeps
          executing is re-emitted on the next drain and comes straight back,
          so FIFO retains the hot comparisons on its own and ages out the
          ones that stopped firing.

        The old score divided value by operand length, which ranked a 2-byte
        operand above a 16-byte magic value at equal evidence -- backwards
        for input-to-state. Dropped.
        """
        excess = len(self.tokens) - self._max_tokens
        if excess <= 0:
            return
        victims = _eviction_victims(self.tokens, self._token_value, excess)
        tokens = self.tokens
        gone = [tokens[i] for i in victims]

        # Batched: set ops in C, one bound pop per map.
        self._token_set.difference_update(gone)
        drop = self._token_value.pop
        for t in gone:
            drop(t, None)
        self.evicted_token_count += len(gone)
        self.tokens = _drop_indices(tokens, victims)

    def _evict_pairs(self) -> None:
        """Trim the pair pool back to its cap. See _evict_tokens for why."""
        excess = len(self.pairs) - self._max_pairs
        if excess <= 0:
            return
        victims = _eviction_victims(self.pairs, self._pair_value, excess)
        pairs = self.pairs
        gone = [pairs[i] for i in victims]

        # Batched: set ops in C, one bound pop per map.
        self._pair_set.difference_update(gone)
        self.hash_candidates.difference_update(gone)
        # _pair_occurrence has to go with them. It is keyed by pair
        # and nothing else bounds it, so leaving it made the cap
        # cosmetic: measured at max_pairs=8 with 40 distinct pairs it
        # held all 40, and high_confidence_pairs() named 32 the
        # collector no longer holds.
        companions = (self._pair_value, self._pair_cmp, self._pair_occurrence, self._pair_pc)
        for drop in (m.pop for m in companions):
            for p in gone:
                drop(p, None)
        self.evicted_pair_count += len(gone)
        self.pairs = _drop_indices(pairs, victims)
        if self._pending_redqueen:
            # Same reasoning as the companion maps above: a queued pair the
            # collector no longer holds is an offer the scan would solve
            # against and then never be able to look up again.
            self._pending_redqueen = list(
                filter(self._pair_set.__contains__, self._pending_redqueen)
            )

    def collect_counts(self) -> tuple[dict[str, int], dict[str, int]]:
        """Fold the shim's per-callback counter deltas into the run totals.

        The shim writes ``CNT <name> <fired> <asserted>`` lines to
        ``$_CMPLOG_COUNTS`` at each sync point (per-iteration reset, flush,
        process exit, crash), zeroing its counters as it writes. Every line
        is therefore a *delta*, and summing them is correct in every
        execution mode without this side knowing anything about process
        lifetimes: a subprocess run contributes one dump per exec, a
        direct_lite run contributes many dumps from one long-lived process.

        Read from a saved offset rather than read-and-truncate: a subprocess
        target can dump between the read and the truncate, and those counts
        would vanish. Truncation happens only past the size cap, where the
        loss is bounded and explicit.

        Also records what *this* drain added, in ``last_fired`` /
        ``last_asserted``. Called on an execution boundary that is the
        executed input's own comparison vector; called on the token-
        collection schedule it is the sum over however many executions have
        happened since, which is a different and much less useful quantity.
        A drain that finds nothing clears both, so a stale vector is never
        read as the current execution's.

        Returns:
            ``(fired, asserted)`` for this drain only -- the same dicts as
            ``last_fired`` / ``last_asserted``.
        """
        self.last_fired = {}
        self.last_asserted = {}
        self.last_site_fired = {}
        self.last_site_asserted = {}
        shm = self.counts_shm
        if shm is not None and shm.attached:
            for name, fired, asserted in shm.drain_counts():
                self._add_count(name, fired, asserted)
            self._update_rates()
            self._collect_sites_shm(shm)
            return self.last_fired, self.last_asserted

        if not self.counts_path or not os.path.exists(self.counts_path):
            # Sites live in their own file and their own offset; drain them
            # even when the counts file is missing, or their totals go stale
            # for the rest of the run.
            self.collect_sites()
            return self.last_fired, self.last_asserted

        try:
            if os.path.getsize(self.counts_path) > CMPLOG_COUNTS_MAX_BYTES:
                # Same reasoning as _rotate_cmplog: truncate in place, keep
                # the path. The shim holds the fd with O_APPEND, so its next
                # write lands at the new end rather than re-growing a hole.
                with open(self.counts_path, "r+b") as fh:
                    fh.truncate(0)
                self._counts_offset = 0
                log.debug("Cmplog: truncated oversized counts file %s", self.counts_path)
                self.collect_sites()
                return self.last_fired, self.last_asserted
        except OSError:
            pass

        try:
            new_lines, self._counts_offset = _tail_lines(self.counts_path, self._counts_offset)
        except OSError as e:
            log.debug("Failed to read cmplog counts file: %s", e)
            return self.last_fired, self.last_asserted

        for line in new_lines:
            parts = line.split()
            if len(parts) != 4 or parts[0] != "CNT":
                continue
            try:
                fired = int(parts[2])
                asserted = int(parts[3])
            except ValueError:
                continue
            self._add_count(parts[1], fired, asserted)

        self._update_rates()
        self.collect_sites()
        return self.last_fired, self.last_asserted

    def _add_count(self, name: str, fired: int, asserted: int) -> None:
        """Fold one callback's delta into the totals and this drain's vector."""
        self.cmp_fired[name] = self.cmp_fired.get(name, 0) + fired
        self.cmp_asserted[name] = self.cmp_asserted.get(name, 0) + asserted
        if fired:
            self.last_fired[name] = self.last_fired.get(name, 0) + fired
        if asserted:
            self.last_asserted[name] = self.last_asserted.get(name, 0) + asserted

    def _collect_sites_shm(self, shm: CmpCounterShm) -> None:
        """``collect_sites`` for the SHM table: same totals, no text."""
        dropped = shm.take_dropped()
        if dropped:
            self._note_site_drops(str(dropped))
        if not self.site_counts_enabled:
            return
        slots, fired, asserted = shm.drain_sites()
        if slots.size:
            self._sites.fold_slots(slots, fired, asserted, shm.site_key)

    def collect_sites(self) -> None:
        """Fold the shim's per-site counter deltas into the run totals.

        Same delta contract as :meth:`collect_counts` -- ``CNS <callback>
        <pc-hex> <fired> <asserted>`` lines, zeroed by the shim as it writes
        them, so summation is correct in every execution mode without this
        side knowing anything about process lifetimes. ``CND <n>`` reports
        insertions the shim's fixed-size table refused; a nonzero count
        means the site figures below are a subset, not a census.

        Also records what *this* drain added in ``last_site_fired`` /
        ``last_site_asserted`` (cleared by :meth:`collect_counts` at the
        start of the drain).  The progress channel in services/fuzzer.py
        reads those so growth is measured per PC site, not per callback
        family -- folding sites into one family max was P0-3.

        Keyed by absolute program counter, which is only stable because the
        fuzzer disables ASLR for the target (personality(ADDR_NO_RANDOMIZE)
        in adapters/process.py). Without that the same site would land in a
        fresh slot on every execution and this would degenerate into a very
        expensive way to count executions.
        """
        if not self.sites_path or not os.path.exists(self.sites_path):
            return
        new_lines = self._read_site_lines()
        if new_lines is None:
            return

        # Runs on every execution over ~1000 lines on FFmpeg.
        self._sites.fold(new_lines)

    @property
    def site_fired(self) -> dict[tuple[str, int], int]:
        """(callback, pc) -> total fires (a snapshot)."""
        return self._sites.fired_totals()

    @site_fired.setter
    def site_fired(self, values: dict[tuple[str, int], int]) -> None:
        self._sites.set_fired(values)

    @property
    def site_asserted(self) -> dict[tuple[str, int], int]:
        """(callback, pc) -> total satisfied comparisons (a snapshot)."""
        return self._sites.asserted_totals()

    @site_asserted.setter
    def site_asserted(self, values: dict[tuple[str, int], int]) -> None:
        self._sites.set_asserted(values)

    @property
    def last_site_fired(self) -> Mapping[tuple[str, int], int]:
        """Fires per site since the last reset (built on read; read-only view)."""
        return MappingProxyType(self._sites.last_fired())

    @last_site_fired.setter
    def last_site_fired(self, values: dict[tuple[str, int], int]) -> None:
        self._sites.set_last_fired(values)

    @property
    def last_site_asserted(self) -> Mapping[tuple[str, int], int]:
        """Satisfied comparisons per site since the last reset (read-only view)."""
        return MappingProxyType(self._sites.last_asserted)

    @last_site_asserted.setter
    def last_site_asserted(self, values: dict[tuple[str, int], int]) -> None:
        self._sites.last_asserted = dict(values)

    def _read_site_lines(self) -> list[str] | None:
        """New lines of the sites file since the last drain; None when unread.

        An oversized file is truncated (and None returned) instead of read.
        """
        try:
            if os.path.getsize(self.sites_path) > CMPLOG_SITES_MAX_BYTES:
                with open(self.sites_path, "r+b") as fh:
                    fh.truncate(0)
                self._sites_offset = 0
                log.debug("Cmplog: truncated oversized sites file %s", self.sites_path)
                return None
        except OSError:
            pass

        try:
            new_lines, self._sites_offset = _tail_lines(self.sites_path, self._sites_offset)
        except OSError as e:
            log.debug("Failed to read cmplog sites file: %s", e)
            return None
        return new_lines

    def _note_site_drops(self, count: str) -> None:
        """Fold a ``CND <n>`` refused-insertion count; warn once on saturation."""
        with contextlib.suppress(ValueError):
            dropped = int(count)
            self.site_dropped += dropped
            if dropped:
                if not self.sites_saturated:
                    log.warning(
                        "Cmplog: per-site counter table is full "
                        "(%d insertion(s) refused); per-site figures "
                        "are a subset from here on",
                        self.site_dropped,
                    )
                self.sites_saturated = True

    def site_walls(
        self,
        min_fired: int = CMP_WALL_MIN_FIRED,
        max_assert_rate: float = CMP_WALL_MAX_ASSERT_RATE,
    ) -> dict[tuple[str, int], tuple[int, int]]:
        """Walls at call-site granularity: which comparison, not which family.

        Returns:
            ``{(callback, pc): (fired, asserted)}``, ordered by fire count.

        This is the question :meth:`comparison_walls` cannot answer. A
        target with one always-satisfied memcmp site and one never-satisfied
        site reports a 75% assert rate for the memcmp *family* and hides the
        wall completely; split by site, the two are simply two rows.

        No trend here. The per-callback EWMAs ride on the drain of a file
        with at most twenty-seven lines; carrying two floats per call site
        would be a different order of bookkeeping for a signal that has not
        been shown to be worth it at this granularity.
        """
        walls = {}
        for key, fired in self.site_fired.items():
            if fired < min_fired:
                continue
            asserted = self.site_asserted.get(key, 0)
            if asserted > fired * max_assert_rate:
                continue
            walls[key] = (fired, asserted)
        return dict(sorted(walls.items(), key=lambda kv: -kv[1][0]))

    def _update_rates(self) -> None:
        """Fold this drain's fire counts into the per-callback EWMAs.

        Only non-empty drains count. A drain that read nothing is either an
        execution that compared nothing or a redundant second drain of an
        already-drained boundary, and from here those two are
        indistinguishable -- so the rates are over *observed* executions
        rather than over every execution, and a redundant drain cannot pull
        every callback's rate toward zero.

        Callbacks absent from a non-empty drain do decay, and must: a
        comparison the campaign has stopped reaching is exactly the case
        the falling-trend reading exists to name, and it presents as
        absence, not as a zero.
        """
        if not self.last_fired:
            return
        for name in self.cmp_fired:
            observed = float(self.last_fired.get(name, 0))
            fast = self.cmp_rate_fast.get(name)
            slow = self.cmp_rate_slow.get(name)
            if fast is None:
                # Seed both from the first observation instead of from zero,
                # or every callback reads as "rising" for its first few
                # hundred drains purely from the EWMAs warming up.
                self.cmp_rate_fast[name] = observed
                self.cmp_rate_slow[name] = observed
                continue
            self.cmp_rate_fast[name] = fast + CMP_RATE_FAST_ALPHA * (observed - fast)
            self.cmp_rate_slow[name] = slow + CMP_RATE_SLOW_ALPHA * (observed - slow)

    def comparison_stats(self) -> dict[str, tuple[int, int]]:
        """Per-callback ``(fired, asserted)`` counts, cumulative for the run.

        ``fired`` is how many times the comparison callback was entered;
        ``asserted`` is how many of those had their predicate hold --
        operands equal for the cmp family, needle found for the search
        family, a non-empty span for strspn/strcspn, ``a == b`` for the
        trace-cmp callbacks, and a matched case for switch dispatch.

        Neither number is derivable from the record stream: the records
        carry no callback identity, the collector dedups away multiplicity,
        and satisfied layer-1 comparisons are never written at all (the
        record writer drops ``result == 0`` to keep solved comparisons out
        of the I2S pair pool).
        """
        return {
            name: (fired, self.cmp_asserted.get(name, 0))
            for name, fired in sorted(self.cmp_fired.items())
        }

    def total_comparisons(self) -> tuple[int, int]:
        """Run totals as ``(fired, asserted)`` across every callback."""
        return sum(self.cmp_fired.values()), sum(self.cmp_asserted.values())

    def layer_totals(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Totals split by instrumentation layer, as ``(layer1, layer2)``.

        Layer 1 is the libc interposition (``memcmp``, ``strstr``, ...) and
        sees real operands; layer 2 is the compiler's trace-cmp callbacks
        and sees whatever survived to IR. The ratio says what kind of target
        this is, and it is the only thing that does:

        * layer 2 alone means the comparisons were inlined, which is the
          regime where trace-cmp yields the degenerate ``(0, 1)`` pairs --
          the record stream is nearly worthless there even though it is
          large;
        * layer 1 alone means the parser goes through libc, so token
          extraction and the pair pool are worth the budget;
        * neither means the instrumentation is not reaching the target at
          all, which is otherwise entirely silent.

        Classified on the ``trace_`` prefix rather than a second copy of the
        callback list, so a new interceptor lands on the right side without
        anyone having to remember this function exists.
        """
        l1 = l2 = (0, 0)
        for name, fired in self.cmp_fired.items():
            asserted = self.cmp_asserted.get(name, 0)
            if name.startswith("trace_"):
                l2 = (l2[0] + fired, l2[1] + asserted)
            else:
                l1 = (l1[0] + fired, l1[1] + asserted)
        return l1, l2

    def fire_trend(self, name: str) -> str:
        """``"rising"``, ``"falling"`` or ``"flat"`` for one callback.

        ``"unknown"`` until both EWMAs exist. Compares the fast rate against
        the slow one rather than against an absolute figure: what the fire
        count is worth knowing about is its direction, and the absolute
        value varies by orders of magnitude between callbacks on the same
        target.
        """
        fast = self.cmp_rate_fast.get(name)
        slow = self.cmp_rate_slow.get(name)
        if fast is None or slow is None:
            return "unknown"
        if slow <= 0:
            return "rising" if fast > 0 else "flat"
        ratio = fast / slow
        if ratio > 1.0 + CMP_RATE_TREND_MARGIN:
            return "rising"
        if ratio < 1.0 - CMP_RATE_TREND_MARGIN:
            return "falling"
        return "flat"

    def comparison_walls(
        self,
        min_fired: int = CMP_WALL_MIN_FIRED,
        max_assert_rate: float = CMP_WALL_MAX_ASSERT_RATE,
    ) -> dict[str, tuple[int, int, str]]:
        """Callbacks the campaign reaches constantly and never passes.

        Args:
            min_fired: Evidence floor. A callback entered twice and
                satisfied never is an accident, not a wall.
            max_assert_rate: Above this the comparison is being passed often
                enough that whatever is failing is a minority of its call
                sites -- which callback granularity cannot separate anyway.

        Returns:
            ``{callback: (fired, asserted, trend)}`` for every wall, ordered
            by fire count descending.

        This is the question edge coverage cannot answer. A wall does not
        show up as a plateau, because the campaign is not stuck -- it is
        reaching the comparison over and over and failing it, which looks
        identical from the map to not reaching it at all.

        The honest limit is granularity: one bucket per callback, not per
        call site, so this says *which family* is the wall and never which
        comparison. Two memcmp sites are one bucket, and a target with one
        satisfied memcmp per execution and a million unsatisfied ones reads
        as an assert rate of 10^-6 rather than as two separate facts.
        """
        walls = {}
        for name, fired in self.cmp_fired.items():
            if fired < min_fired:
                continue
            asserted = self.cmp_asserted.get(name, 0)
            if asserted > fired * max_assert_rate:
                continue
            walls[name] = (fired, asserted, self.fire_trend(name))
        return dict(sorted(walls.items(), key=lambda kv: -kv[1][0]))

    def wall_summary(self) -> str:
        """One line naming the walls, or empty when there are none.

        Written for the stall reason string, where a stall with a rising
        fire count and a stall with a falling one are different animals and
        currently read identically.
        """
        walls = self.comparison_walls()
        if not walls:
            return ""
        parts = [
            f"{name} {fired:,}x {trend}" if trend != "unknown" else f"{name} {fired:,}x"
            for name, (fired, _asserted, trend) in list(walls.items())[:3]
        ]
        return "walls: " + ", ".join(parts)

    def detect_hash_candidates(self, pairs: list[tuple[bytes, bytes]]) -> int:
        """Identify pairs that look like checksum/CRC comparisons.

        Hash-like comparisons have long operands that share very few byte
        positions — they can't be cracked by I2S substitution and would
        waste execution time if fed to the encoding engine.

        Criteria (from Redqueen's ``cmp.py::could_be_hash()``):
        - Both operands >= ``_HASH_MIN_BYTES`` bytes.
        - Operands share <= ``_HASH_MAX_MATCH_BYTES`` byte positions
          (i.e. the values are fundamentally different, not an encoding
          transform of each other).

        Args:
            pairs: Newly collected operand pairs to screen.

        Returns:
            Number of pairs flagged as hash-like.
        """
        n = 0
        for op_a, op_b in pairs:
            width = len(op_a)
            if width < _HASH_MIN_BYTES or width != len(op_b):
                continue

            # Matching byte positions are the zero bytes of a ^ b
            # (to_bytes re-pads leading zeros): ~2.6x faster than a zip walk.
            diff = int.from_bytes(op_a, "big") ^ int.from_bytes(op_b, "big")
            matches = diff.to_bytes(width, "big").count(0)
            if matches <= _HASH_MAX_MATCH_BYTES:
                self.hash_candidates.add((op_a, op_b))
                n += 1
        return n

    def is_hash_candidate(self, op_a: bytes, op_b: bytes) -> bool:
        """Check if a pair has been flagged as hash-like."""
        return (op_a, op_b) in self.hash_candidates

    def high_confidence_pairs(self, min_occurrences: int = 2) -> list[tuple[bytes, bytes]]:
        """Return pairs observed in at least *min_occurrences* runs.

        High-confidence pairs are more likely to be genuine I2S candidates
        rather than one-off noise from edge-case execution paths.

        Iterates the pairs actually held rather than the occurrence map, so
        this cannot name an evicted pair even if some future companion map
        is forgotten at the eviction site -- which is how it came to return
        32 ghosts out of 40 with a cap of 8.
        """
        return [p for p in self._pair_set if self._pair_occurrence.get(p, 0) >= min_occurrences]

    def pair_confidence(self, op_a: bytes, op_b: bytes) -> int:
        """Return how many times a pair has been observed."""
        return self._pair_occurrence.get((op_a, op_b), 0)

    def pair_cmp(self, op_a: bytes, op_b: bytes) -> tuple[int, int] | None:
        """Observed ``(result, width)`` for a pair, or None if unrecorded.

        ``result`` is the shim's comparison outcome: -1 for a<b, 0 for a==b,
        1 for a>b. Negating it is what turns a recorded comparison into a
        solvable constraint for reaching the opposite branch.
        """
        return self._pair_cmp.get((op_a, op_b))

    def branch_records(self) -> list[tuple[bytes, bytes, int, int, int | None]]:
        """All pairs with a recorded outcome, as (a, b, result, width, pc)."""
        out = []
        for pair, (result, width) in self._pair_cmp.items():
            out.append((pair[0], pair[1], result, width, self._pair_pc.get(pair)))
        return out

    def pair_pc(self, op_a: bytes, op_b: bytes) -> int | None:
        """Return the program counter for a pair, if known (trace mode)."""
        return self._pair_pc.get((op_a, op_b))

    def pending_new_pairs(self) -> list[tuple[bytes, bytes]]:
        """Pairs discovered since the last ``consume_new_pairs()``.

        The redqueen input-to-state scan reads this instead of slicing
        ``self.pairs`` from a saved index. Returns a copy so the caller can
        iterate it while deciding how much of it to consume. The scan looks
        for literal bytes, so integers of a big-endian target come reversed.
        """
        if self._order is ByteOrder.BIG:
            return [_flip_bytes(p) if p in self._pair_pc else p for p in self._pending_redqueen]
        return list(self._pending_redqueen)

    def _pooled(self, pair: tuple[bytes, bytes]) -> tuple[bytes, bytes]:
        """The pool's by-value form of a *pair* the scan reported in guest order."""
        if pair in self._pair_set or pair[::-1] in self._pair_set:
            return pair
        return _flip_bytes(pair)

    def consume_new_pairs(self, count: int) -> None:
        """Retire the first ``count`` pending pairs.

        Split from ``pending_new_pairs`` so a scan that stops early -- the
        redqueen pass bails at its match cap -- leaves the unscanned tail
        queued instead of discarding it. The index this replaced was set to
        ``len(pairs)`` whether the loop finished or broke.
        """
        if count > 0:
            del self._pending_redqueen[:count]

    def mark_coverage_gain(
        self,
        pairs: Iterable[tuple[bytes, bytes]] = (),
        tokens: Iterable[bytes] = (),
    ) -> None:
        """Credit the entries a coverage gain is actually attributable to.

        ``pairs``/``tokens`` are the operands the gaining iteration used --
        the fuzzer passes the input-to-state matches it found in the input,
        which is the only per-entry evidence available without a second
        tracer. Credited entries outrank uncredited ones at the eviction
        site.

        This used to bump *every* resident token and pair on any new
        coverage, which cannot rank anything: the excess an eviction pass has
        to shed is exactly the batch that just arrived, every arrival starts
        at zero, so after the first gain the resident set was permanently
        immune and no new operand could ever enter the pool again. Measured
        on the old code: fill a 200-entry pool, one gain, stream 500 fresh
        pairs -- 1000 tokens evicted, zero new survivors, all 200 originals
        still resident. Across 300 randomised gain/drain interleavings the
        value term never once decided a victim.

        Credit is aged rather than permanent (see _age_values): an operand
        that helped once and then stopped appearing must eventually become
        evictable, or the pool ossifies again by a slower route.
        """
        if self._order is ByteOrder.BIG:
            pairs = [self._pooled(p) for p in pairs]
        for p in pairs:
            if p in self._pair_set:
                self._pair_value[p] = self._pair_value.get(p, 0) + 1
            elif (p[1], p[0]) in self._pair_set:
                # The scan reports pass-2 hits with the operands swapped.
                flipped = (p[1], p[0])
                self._pair_value[flipped] = self._pair_value.get(flipped, 0) + 1
        for t in tokens:
            if t in self._token_set:
                self._token_value[t] = self._token_value.get(t, 0) + 1

        self._gains_since_age += 1
        if self._gains_since_age >= CMPLOG_VALUE_AGE_GAINS:
            self._gains_since_age = 0
            self._age_values()

    def _age_values(self) -> None:
        """Halve accumulated credit, dropping entries that reach zero.

        Keeps credit a measure of *recent* usefulness. Without it an operand
        credited once early holds its rank against the whole rest of the
        campaign, which is the same ossification in slow motion.
        """
        self._token_value = {t: v // 2 for t, v in self._token_value.items() if v > 1}
        self._pair_value = {p: v // 2 for p, v in self._pair_value.items() if v > 1}

    def get_tokens(self) -> list[bytes]:
        """Get all collected tokens."""
        return self.tokens

    def _stale_campaign(self) -> bool:
        """True once ``max_pairs`` pairs were evicted since the last rescope.

        Marks the rescope. Example: max_pairs 5000, 12000 evicted -> True at
        5000 and 10000, False between.
        """
        if self.evicted_pair_count - self._rescope_mark < self._max_pairs:
            return False

        self._rescope_mark = self.evicted_pair_count
        return True

    def get_eviction_stats(self) -> tuple[int, int]:
        """Return (evicted_token_count, evicted_pair_count)."""
        return self.evicted_token_count, self.evicted_pair_count

    def stop(self):
        """Release run-scoped resources: the log file and the env mutations.

        The shim itself is cached in tempdir for reuse and is not removed.
        """
        self.restore_env()
        if self.counts_shm is not None:
            self.counts_shm.close()
            self.counts_shm = None
        if self.records_shm is not None:
            self.records_shm.close()
            self.records_shm = None
        if self.counts_path and os.path.exists(self.counts_path):
            with contextlib.suppress(OSError):
                os.unlink(self.counts_path)
        self.counts_path = None
        if self.sites_path and os.path.exists(self.sites_path):
            with contextlib.suppress(OSError):
                os.unlink(self.sites_path)
        self.sites_path = None
        # Stop the drain thread and close its fds; it also unlinks the FIFO.
        if self._fifo:
            if self._fifo_release is not None:
                self._fifo_release.detach()
            self._fifo.close()
            self._fifo = None
            self.log_path = None
        if self.log_path and os.path.exists(self.log_path):
            with contextlib.suppress(OSError):
                os.unlink(self.log_path)
            self.log_path = None
