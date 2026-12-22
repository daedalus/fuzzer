"""Corpus persistence, state management, and minimization.

Extracted from Fuzzer class (~lines 648-783, 1845-2231). Contains:
- load_corpus() — load corpus from disk
- init_seed_metadata() — initialize per-seed tracking
- seed_key() — hash a seed for tracking
- save_state() — persist fuzzer state for resume
- load_state() — restore fuzzer state
- save_crash() — save a crash with metadata
- save_to_corpus() — add a new seed to corpus

Signal name mapping for crash return codes.
"""

import functools
import hashlib
import logging
import math
import os
import shutil
import struct
from array import array
from enum import Enum
from pathlib import Path

import numpy as np

from fuzzer_tool.adapters import campaign_log, seed_zip
from fuzzer_tool.adapters.filesystem import (
    NO_REPRO_DIR,
    load_corpus,
    safe_subdir,
    save_crash,
    save_irreplaceable,
    save_timeout_seed,
    save_to_corpus,
    saved_crash_sigs,
)
from fuzzer_tool.core.byte_entropy import CumulativeByteEntropy
from fuzzer_tool.core.byte_sketch import SketchIndex
from fuzzer_tool.core.clock import clock_of
from fuzzer_tool.core.cost_ledger import seed_exec_us
from fuzzer_tool.core.edge_density import edges_per_bit
from fuzzer_tool.core.hashing import key16
from fuzzer_tool.core.inverse_lottery import inverse_lottery_victims
from fuzzer_tool.core.mdl_tiebreak import MdlTiebreak
from fuzzer_tool.core.mutations.custom_mutator import AflHook
from fuzzer_tool.core.novelty_confirm import stable_split
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.periodicity import estimate_record_size
from fuzzer_tool.core.pool_drift import PoolDrift
from fuzzer_tool.core.rate_distortion import RateDistortionCorpus
from fuzzer_tool.core.run_mode import Switch
from fuzzer_tool.core.running_stats import RunningMoments
from fuzzer_tool.core.set_cover import min_cover
from fuzzer_tool.core.size_bloat import seed_size_bloat
from fuzzer_tool.services.crash_explain import explain_static
from fuzzer_tool.services.operators import HAVOC_SUB_OPS

log = logging.getLogger(__name__)

# Subtrees of seeds/ a prune never moves files out of.
_PRUNED = "pruned"
_IRREPLACEABLE = "irreplaceable"
_CRASHING = "crashing"
_TIMEOUTS = "timeouts"

# Never in the in-memory corpus, so no kept set names them.
_PROTECTED = frozenset((_IRREPLACEABLE, _CRASHING, _TIMEOUTS))

# Extra UBSAN sites saved per crashing input beyond the first. Recover mode
# rarely hits more than a handful of real sites; the cap stops a target that
# echoes input-shaped "runtime error:" lines minting crash sets per exec.
_UBSAN_EXTRA_SITES_MAX = 8

# Weizz tag-map keys carried across --resume (see weizz_tags.attach_tags_to_meta).
_WEIZZ_TAG_KEYS = (
    "weizz_tags_rle",
    "weizz_tags_len",
    "weizz_tags_ntypes",
    "weizz_tags_dirty",
    "weizz_tags_inherited",
)

# AFL trim_case: chunks len/2 .. len/1024, never under 4 bytes (TRIM_MIN_BYTES).
# Budget caps a 64 KiB walk (~2k execs uncapped) per new-coverage seed.
_TRIM_START_DIV = 2
_TRIM_END_DIV = 1024
_TRIM_MIN_BYTES = 4
_TRIM_MAX_EXECS = 512
# Trim execs may total at most this share of fuzz execs (cumulative). Uncapped,
# FFmpeg 9.0.2 (~99% of cuts change the trace, 2.7 KB seeds) spent 512 execs
# per admission: 9,920 -> 65 fuzz execs in 90 s.
_TRIM_EXEC_SHARE = 0.25

#: seed_meta flag: --trim-sparse already tried this seed (persisted).
TRIM_TRIED = "trim_tried"

#: seed_meta: edges in the seed's own trace, from its admission or load
#: replay (persisted). --bloat-reward's parent density.
TRACE_EDGES = "trace_edges"

#: Seeds at or below this size are never trimmed (as on admission).
_TRIM_MIN_LEN = 16


class _Cut(Enum):
    """Outcome of one trim exec."""

    KEPT = "kept"  # trace unchanged: the cut replaces the walk's input
    CHANGED = "changed"  # trace differs, timeout or no trace: try the next cut
    CRASH = "crash"  # saved; the walk stops


def _live_seed_files(seeds_dir: Path):
    """``id_*`` files under *seeds_dir*, minus pruned/ and the protected trees.

    pruned/ is skipped as a tree: it outgrows the live corpus (3,202 vs ~120
    files on fuzzgoat) and its files are already where a prune puts them.
    irreplaceable/, crashing/ and timeouts/ seeds are never pruned.
    """
    for root, dirs, files in os.walk(seeds_dir):
        top = root == str(seeds_dir)
        dirs[:] = [d for d in dirs if d not in _PROTECTED and not (top and d == _PRUNED)]
        for name in files:
            if name.startswith("id_"):
                yield Path(root, name)


class PoissonAdmissionDecision(Enum):
    """Outcome of Poisson-disk admission check."""

    ADMIT = "admit"
    ADMIT_NEAR_DUP = "admit_near_dup"
    REJECT_NEAR_DUP = "reject_near_dup"


class PoissonDiskAdmission:
    """Proactive corpus diversity gate via MinHashLSH disk-exclusion.

    Bridges Bridson/Mitchell Poisson-disk sampling into the fuzzer's save_to_corpus
    path.  Instead of admitting everything and pruning near-duplicates reactively,
    we query MinHashLSH.find_similar() at admission time and reject seeds whose
    edge-signature is closer than the Jaccard radius to any already-admitted
    corpus member.

    Rare-edge safety valve: a seed is admitted even if it is Jaccard-similar when it
    contributes at least one edge not owned by any of its similar neighbors.  This
    prevents rare/frontier edge coverage from being discarded under redundancy pressure.
    """

    def __init__(self, fuzzer, min_jaccard: float = 0.25):
        self._fuzzer = fuzzer
        self._min_jaccard = min_jaccard

    def _minhash(self):
        return self._fuzzer._edge_tracker._minhash

    def _admitted_keys(self) -> set[str]:
        return self._fuzzer._admitted_keys

    def similar_admitted(self, seed_key: str) -> set[str]:
        """LSH-similar keys among admitted seeds — the near-dup cluster the
        MDL tie-break evicts from; the same query ``check()`` filters."""
        admitted = self._admitted_keys()
        return self._minhash().find_similar(seed_key, min_jaccard=self._min_jaccard) & admitted

    def check(self, data: bytes, seed_key: str) -> PoissonAdmissionDecision:
        """Determine whether *seed_key* may be admitted to the corpus.

        Must be called after the seed's edge signature has already been registered
        in the MinHashLSH index (record_edges runs before save_to_corpus in fuzz_one).
        The find_similar result is filtered against the admitted_keys set so the seed
        does not match itself.
        """
        similar_neighbors = self.similar_admitted(seed_key)
        if not similar_neighbors:
            # Disk empty — admit normally and track this seed's LSH occupancy.
            self.admit(seed_key)
            return PoissonAdmissionDecision.ADMIT

        # Step 2: Similar neighbors exist.  Check rare-edge safety valve:
        # admit if this seed owns any edge not already covered by neighbors.
        if self._has_unique_edges(seed_key, similar_neighbors):
            self.admit(seed_key)
            return PoissonAdmissionDecision.ADMIT_NEAR_DUP

        # No unique edges and within disk radius of admitted members → reject.
        return PoissonAdmissionDecision.REJECT_NEAR_DUP

    def admit(self, seed_key: str) -> None:
        """Record *seed_key* as an admitted cluster member (and its LSH occupancy)."""
        self._fuzzer._admitted_keys.add(seed_key)
        self._track_occupancy(seed_key, self._minhash())

    def _has_unique_edges(self, seed_key: str, neighbor_keys: set[str]) -> bool:
        """Return True if *seed_key* owns at least one edge no neighbor covers."""
        edge_tracker = self._fuzzer._edge_tracker
        seed_edges = edge_tracker.seed_edges.get(seed_key, set())
        if not seed_edges:
            return False
        neighbor_edges: set[int] = set()
        for nk in neighbor_keys:
            neighbor_edges.update(edge_tracker.seed_edges.get(nk, ()))  # EdgeSet: no rebind
        return bool(seed_edges - neighbor_edges)

    def _track_occupancy(self, seed_key: str, minhash) -> None:
        """Update LSH bucket occupancy for maximality detection."""
        sig = minhash.signatures.get(seed_key)
        if sig is None:
            return
        f = self._fuzzer
        for band_idx in range(minhash.num_bands):
            start = band_idx * minhash.band_size
            end = start + minhash.band_size

            band_bytes = struct.pack(f"<{end - start}Q", *sig[start:end])
            from fuzzer_tool.core.edge_tracker import crc32_ieee

            band_hash = crc32_ieee(band_bytes)
            bucket_key = (band_idx, band_hash)
            if bucket_key not in f._poisson_occupied_buckets:
                f._poisson_occupied_buckets.add(bucket_key)
                f._poisson_last_new_bucket_exec = f.exec_count

    def occupancy_ratio(self) -> float:
        """Fraction of admitted seeds that touch distinct LSH buckets (grid coverage)."""
        admitted = self._admitted_keys()
        if not admitted:
            return 0.0
        # Each admitted seed touches num_bands buckets.  Distinct bucket count /
        # (admitted_count * num_bands) is the bucket utilisation ratio.
        minhash = self._minhash()
        buckets_touched: set[tuple[int, int]] = set()
        for sk in admitted:
            sig = minhash.signatures.get(sk)
            if sig is None:
                continue

            for band_idx in range(minhash.num_bands):
                start = band_idx * minhash.band_size
                end = start + minhash.band_size
                band_bytes = struct.pack(f"<{end - start}Q", *sig[start:end])
                from fuzzer_tool.core.edge_tracker import crc32_ieee

                band_hash = crc32_ieee(band_bytes)
                buckets_touched.add((band_idx, band_hash))
        total_slots = len(admitted) * minhash.num_bands
        if total_slots == 0:
            return 0.0
        return len(buckets_touched) / total_slots


def _gdb_crash_replay(f, data: bytes, returncode: int) -> str:
    """Best-effort GDB crash replay text for the report sidecar; '' when unavailable.

    Runs the crashing input once under GDB (only when gdb is installed and the
    target is traceable) so the final crash report carries a real backtrace,
    registers, and fault address. Cost is ~1s on the rare crashing input.
    """
    from fuzzer_tool.core.analyzers.analyzer_trace import CrashTracer

    try:
        tracer = CrashTracer(f.target, timeout=max(5, int(getattr(f, "timeout", 5))))
        if not tracer._has_gdb:
            return ""
        return tracer.gdb_replay(data, returncode).sidecar_block()
    except Exception:
        log.debug("GDB crash replay failed", exc_info=True)
        return ""


# Extra seed_key memo entries allowed beyond 2x the corpus before a clear.
SEED_KEY_MEMO_SLACK = 1024

# Protected copies kept under corpus/seeds/crashing/ per crash signature.
# Every distinct crashing input used to be written there and marked
# irreplaceable, so a single easily-hit bug grew that directory without bound
# and no pruning path could reclaim it. Keeping a bounded sample per signature
# preserves the reason the directory exists -- triage material for each
# distinct crash -- without letting one signature own the disk.
CRASHING_SEEDS_PER_SIG = 64

SIGNAL_NAMES = {
    6: "SIGABRT",
    7: "SIGBUS",
    8: "SIGFPE",
    11: "SIGSEGV",
    13: "SIGPIPE",
    14: "SIGALRM",
    15: "SIGTERM",
}


def _label_fault(meta, runner) -> None:
    """Name a guard-page overread (``--input-placement guard``); sanitizer type wins."""
    label = getattr(runner, "_last_fault_label", "")
    if not label or meta.error_type:
        return
    meta.error_type = label
    meta.access_type = "READ"


def _returncode_to_signal(returncode: int) -> tuple[str | None, int | None]:
    """Map a subprocess return code to (signal_name, signal_number).

    Returns (None, None) for non-signal exit codes.
    Handles both WIFSIGNALED-style codes (-signum) and
    exit-with-signal codes (128+signum).
    """
    if returncode < 0:
        signum = -returncode
        if signum in SIGNAL_NAMES:
            return SIGNAL_NAMES[signum], signum
    elif returncode >= 128:
        signum = returncode - 128
        if signum in SIGNAL_NAMES:
            return SIGNAL_NAMES[signum], signum
    return None, None


def target_fingerprint(f) -> str | None:
    """Truncated SHA-256 of the target file, or None when it cannot be read.

    Cached on ``f._target_sha256`` in the same 16-hex form crash metadata
    already uses, so the binary is hashed once per session whichever caller
    asks first. "unknown" (what crash metadata stores for an unreadable
    target) is reported as None: unknown, not a value to compare.

    Covers the target file itself only. A target that loads separately built
    libraries is not fingerprinted through them.
    """
    cached = getattr(f, "_target_sha256", None)
    if cached is None:
        try:
            h = hashlib.sha256()
            with open(f.target, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            cached = h.hexdigest()[:16]
        except (OSError, TypeError, ValueError):
            cached = "unknown"
        f._target_sha256 = cached
    return None if cached == "unknown" else cached


def compare_target_fingerprint(saved: dict | None, current: dict) -> str:
    """``"match"``, ``"mismatch"`` or ``"unknown"`` for a resumed target.

    Unknown when either side lacks a hash (a state written before the hash
    joined the contract, or an unreadable target). Never an error: unlike
    the id-scheme keys, a different binary does not by itself prove the
    saved state is wrong, so the caller warns and declines to *trust* the
    saved novelty map instead of refusing the resume.
    """
    saved_hash = (saved or {}).get("target_sha256")
    cur_hash = current.get("target_sha256")
    if not saved_hash or not cur_hash:
        return "unknown"
    return "match" if saved_hash == cur_hash else "mismatch"


def current_coverage_contract(f) -> dict:
    """The coverage semantics this session runs under. Resume states are
    only valid when every part matches (edge ids change with k and with the
    shim's id scheme; node-channel state is meaningless without the bitmap)."""
    from fuzzer_tool.core.elf import detect_edge_id_scheme, detect_ngram_k, effective_ctx_bits

    return {
        "ngram_k": detect_ngram_k(f.target),
        "ctx_bits": effective_ctx_bits(f.target),
        "node_channel": getattr(f, "_katz_channel", None) is not None,
        "edge_ids": detect_edge_id_scheme(f.target),
        "target_sha256": target_fingerprint(f),
    }


def check_coverage_contract(saved: dict | None, current: dict) -> None:
    """Refuse resume on any contract mismatch. States written before
    contracts existed carry no section and resume freely."""
    if not saved:
        return
    for key in ("ngram_k", "node_channel"):
        if saved.get(key) != current.get(key):
            raise RuntimeError(
                f"coverage contract mismatch on {key!r}: "
                f"state={saved.get(key)!r} vs current={current.get(key)!r} — "
                "start a fresh corpus dir or rebuild the target to match the saved run"
            )
    # ctx_bits joined later still: a state without it resumes freely. Both
    # sides must be known -- None is an unreadable target or a shim with no
    # marker, which is not evidence of a different id space.
    saved_ctx, cur_ctx = saved.get("ctx_bits"), current.get("ctx_bits")
    if saved_ctx is not None and cur_ctx is not None and saved_ctx != cur_ctx:
        raise RuntimeError(
            f"coverage contract mismatch on 'ctx_bits': state={saved_ctx!r} vs "
            f"current={cur_ctx!r} — the call-stack context term changes every edge "
            "id (--ctx-sensitive / --no-ctx-sensitive, or a rebuild with a "
            "different __AFL_CTX_SENSITIVE); start a fresh corpus dir or rerun "
            "with the flag the saved run used"
        )
    # edge_ids joined the contract after the scheme change, so a contract
    # without it was written by a scheme-1 run (or by a scheme-2 build in the
    # short window before this key existed -- refusing that is the safe
    # error). An unreadable target reports None: unknown, not a mismatch.
    cur_ids = current.get("edge_ids")
    saved_ids = saved.get("edge_ids", 1)
    if cur_ids is not None and saved_ids is not None and saved_ids != cur_ids:
        raise RuntimeError(
            f"coverage contract mismatch on 'edge_ids': state={saved_ids!r} vs "
            f"current={cur_ids!r} — the target's shim assigns different edge ids "
            "than the one that wrote this state; start a fresh corpus dir (the "
            "seed files themselves are fine to re-import) or rebuild the target "
            "with the matching shim"
        )


def seed_key(data: bytes) -> str:
    """Content hash used as the persisted ``seed_meta`` key.

    Kept at module level because three call sites outside CorpusManager
    read persisted seed_meta -- cli/commands.py and services/tmin.py among
    them -- and they must agree on the key scheme. They previously did not:
    the entries were keyed by ``seed.hex()`` while the ``parent_key`` values
    stored inside them were already these hashes, so tmin's lineage walk
    looked up a 16-char hash in a map keyed by full seed content and could
    never resolve a chain for any seed longer than 8 bytes.
    """
    return key16(data)


def _retire_seed_file(corpus_dir: Path, h: str) -> bool:
    """Move the on-disk record for content hash *h* into the ``pruned/`` subtrees.

    Retire rather than unlink: ``rehydrate_by_hash()`` searches
    ``seeds/pruned/`` and ``deltas/pruned/``, so a child seed stored as a
    delta against this one can still be reconstructed afterwards. This is the
    same move ``auto_minimize_corpus()`` performs; that one walks every file
    against a kept-set, this one looks up a single hash.

    Returns True if something was moved.
    """
    if not corpus_dir:
        return False
    corpus_dir = Path(corpus_dir)
    moved = False

    full = corpus_dir / "seeds" / h[:2] / f"id_{h}"
    dest = safe_subdir(corpus_dir, "seeds", "pruned", h[:2]) if full.is_file() else None
    if dest is not None:
        shutil.move(str(full), str(dest / full.name))
        moved = True

    deltas_dir = corpus_dir / "deltas"
    for delta in (deltas_dir / f"delta_{h}.json", deltas_dir / h[:2] / f"delta_{h}.json"):
        if not delta.is_file():
            continue
        dest = safe_subdir(corpus_dir, "deltas", "pruned", h[:2])
        if dest is not None:
            shutil.move(str(delta), str(dest / delta.name))
            moved = True

    store = seed_zip.lookup(corpus_dir)
    if store is not None and store.retire(h):
        moved = True

    return moved


def _wire_lifetimes(f) -> None:
    """SHM: date each edge's last hit from the table's generation tags (one
    fold per 256 execs) instead of per-edge writes."""
    if getattr(f, "multi_targets", None):
        _wire_multi_lifetimes(f)
        return
    shm = getattr(f, "shm_cov", None)
    if shm is None:
        return
    f._edge_tracker.attach_generations(shm.read_generation, shm.entry_tags)
    shm.on_table_loss = f._edge_tracker.fold_tags


def _wire_multi_lifetimes(f) -> None:
    """One generation clock per target table, stamped for the target that ran.

    A target without its own table (shared-SHM fallback) mixes generations
    of several targets in one table: keep per-exec writes for the run.
    """
    tables = getattr(f, "_target_shm_covs", None) or {}
    if any(tables.get(t) is None for t in f.multi_targets):
        return
    tracker = f._edge_tracker
    for t in f.multi_targets:
        shm = tables[t]
        tracker.attach_generations(shm.read_generation, shm.entry_tags, key=t)
        shm.on_table_loss = functools.partial(tracker.fold_tags, key=t)
    tracker.follow_source(lambda: f.target)


class CorpusManager:
    """Manages corpus persistence, state, and minimization.

    Holds a reference to the Fuzzer instance for accessing shared state.

    - trim_new_coverage() — minimize inputs hitting new edges
    - edges_subset_of() — check edge coverage containment
    - auto_minimize_corpus() — hash dedup + subsumption pruning
    - deprioritize_near_duplicates() — merge near-identical seeds
    """

    # Variable edge ids of the seed being trimmed (--cov-retry); empty outside a trim.
    _trim_variable: frozenset[int] = frozenset()
    # Crash alerts (push, email); OFF during startup calibration.
    _alerts: Switch = Switch.ON

    def __init__(self, fuzzer):
        self.f = fuzzer
        # Edges any saved hang's trace hit (sorted); bounded by the map size.
        self._hang_edges = np.empty(0, dtype=np.uint32)
        # Corpus seed -> content key. Corpus seeds are long-lived bytes with
        # a cached hash, so a hit skips the xxh64 pass over the seed.
        self._key_memo: dict[bytes, str] = {}
        # Content key -> corpus seed (the _key_memo's reverse), built
        # lazily for the MDL tie-break's incumbent lookup; None after any
        # corpus mutation the sites below know about (append updates in
        # place, every wholesale reset drops it). Hard Rule 57 cache: the
        # length check in _seeds_by_key() is the revalidation safety net.
        self._seed_by_key: dict[str, bytes] | None = None
        self._seed_by_key_len: int = -1
        # Trim execs spent so far; bounded by _TRIM_EXEC_SHARE of fuzz execs.
        self._trim_execs = 0
        # Corpus byte sketches for crash -> nearest seed; each seed sketched once.
        self._sketch_index = SketchIndex()

    def _entropy_add(self, data: bytes) -> None:
        """Fold an admitted seed into the byte-entropy readout.

        Absent tracker (state from before it existed) stays absent.
        """
        tracker = getattr(self.f, "_corpus_entropy", None)
        if tracker is None:
            return

        tracker.add(data)

    def _entropy_remove(self, data: bytes) -> None:
        """Unfold a seed that left the corpus from the readout."""
        tracker = getattr(self.f, "_corpus_entropy", None)
        if tracker is None:
            return

        tracker.remove(data)

    def rebuild_entropy(self) -> None:
        """Refold the readout from ``f.corpus`` after a wholesale swap."""
        f = self.f
        if getattr(f, "_corpus_entropy", None) is None:
            return

        f._corpus_entropy = CumulativeByteEntropy()
        for seed in f.corpus:
            f._corpus_entropy.add(seed)

    def load_corpus(self):
        f = self.f
        # Fresh tracker each load: a resume/reload re-reads every seed from
        # disk, so the running totals are rebuilt from that same pass
        # rather than double-counting against whatever was accumulated in
        # a previous process.
        f._corpus_entropy = CumulativeByteEntropy()
        f.corpus, f.seen_hashes, f.irreplaceable_hashes = load_corpus(
            f.corpus_dir, entropy_tracker=f._corpus_entropy
        )
        # Ensure the irreplaceable/ directory exists inside seeds/ so seeds can be
        # promoted to irreplaceable without a late mkdir.
        (f.corpus_dir / "seeds" / "irreplaceable").mkdir(parents=True, exist_ok=True)
        # Same for crashing/: inputs observed to crash the target are stored
        # here and marked irreplaceable, so the dir must exist before the
        # first crash.
        (f.corpus_dir / "seeds" / "crashing").mkdir(parents=True, exist_ok=True)
        # Same for timeouts/: inputs that timed out are stored here and
        # marked irreplaceable, so the dir must exist before the first timeout.
        (f.corpus_dir / "seeds" / "timeouts").mkdir(parents=True, exist_ok=True)

    def init_seed_metadata(self):
        f = self.f
        now = clock_of(f).time()
        f.seed_meta: dict[bytes, dict] = {}
        for seed in f.corpus:
            f.seed_meta[seed] = {
                "fuzz_count": 0,
                "coverage_edges": 0,
                "momentum": 0.0,
                "edge_bitmap": bytearray(0),
                "redqueen_offsets": [],
                "added_at": now,
                "record_stride": estimate_record_size(seed),
                "seed_passed_det": False,
            }
        from fuzzer_tool.core.edge_tracker import EdgeTracker

        morris_mode = os.environ.get("AFL_MORRIS", "1") != "0"
        f._edge_tracker = EdgeTracker(map_size=f.map_size, morris_mode=morris_mode)
        _wire_lifetimes(f)
        f._corpus_size_history: array = array("I")
        f._seed_size_moments = RunningMoments(window=200)

        # Freeze the seed byte distribution after transforms/boost, before
        # any admission; status and report compare the live pool to it.
        f._pool_drift = None
        if getattr(f, "_use_pool_drift", False):
            f._pool_drift = PoolDrift()
            f._pool_drift.sync(f.corpus)

        if f.resume:
            self.load_state()

    def seed_key(self, data: bytes) -> str:
        """Content key of *data*; corpus seeds are memoized, mutants are not.

        Bounded at twice the corpus plus slack: seeds that left the corpus
        are dropped by clearing when the bound is hit.
        """
        if type(data) is not bytes:
            return seed_key(data)

        memo = self._key_memo
        key = memo.get(data)
        if key is not None:
            return key

        key = seed_key(data)
        meta = getattr(self.f, "seed_meta", None)
        if meta is None or data not in meta:
            return key

        if len(memo) >= 2 * len(meta) + SEED_KEY_MEMO_SLACK:
            memo.clear()
        memo[data] = key
        return key

    def save_state(self):
        f = self.f
        state = {
            "exec_count": f.exec_count,
            "clock_ticks": clock_of(f).ticks,
            "crash_count": f.crash_count,
            # getattr: crashes ignored by --crash-blacklist, absent from old
            # states and from partially-built stand-ins (see op_applicable).
            "crash_blacklist_hits": getattr(f, "crash_blacklist_hits", 0),
            "timeout_count": f.timeout_count,
            "crash_sigs": f.crash_sigs,
            "op_counts": f.op_counts,
            "op_success": f.op_success,
            # getattr, unlike the counters above it: save_state() is called
            # with partially-built stand-ins in several tests, and a new
            # required attribute here turns "this counter is new" into
            # "state cannot be saved at all".
            "op_applicable": getattr(f, "op_applicable", {}),
            "op_success_applicable": getattr(f, "op_success_applicable", {}),
            "op_edges": f.op_edges,
            # Havoc sub-mutation credit. Kept as plain lists (the state file
            # is a sanitized pickle, but array("d") would still pin the
            # branch count into the on-disk format); load_state re-pairs
            # them with HAVOC_SUB_OPS by name so adding a branch does not
            # silently shift every count by one slot.
            "havoc_subop_stats": {
                name: (f._operators._havoc_hits[i], f._operators._havoc_trials[i])
                for i, name in enumerate(HAVOC_SUB_OPS)
            },
            "corpus_size_history": list(f._corpus_size_history[-500:]),
            "checksum_learner": getattr(f, "checksum_learner", None)
            and f.checksum_learner.to_dict()
            or None,
            "prng_state_learner": getattr(f, "prng_state_learner", None)
            and f.prng_state_learner.to_dict()
            or None,
            "seed_meta": {},
            "crash_frames": f.crash_frames,
            "crash_min_sizes": f.crash_min_sizes,
            # The command that STARTED this session, not the one running now.
            # cmd_fuzz assigns f.invocation = current argv after the Fuzzer is
            # built (and therefore after load_state has run), so a resumed run
            # holds the --resume command in f.invocation and the original in
            # f.original_invocation. Preferring the latter keeps the first
            # command across a chain of resumes; falling back to the former
            # covers the first save, when no original has been restored yet.
            "invocation": getattr(f, "original_invocation", "") or getattr(f, "invocation", ""),
        }
        for seed, meta in f.seed_meta.items():
            # Keyed by the content hash, not by seed.hex().
            #
            # 289c85f skipped keys >= 256 chars to drop corrupted tracker
            # JSON that had been loaded as corpus seeds, on the stated
            # assumption that "seed keys should be hex hashes (< 256
            # chars)". They were not hashes: seed.hex() is the hex of the
            # seed's whole content, so the guard actually dropped every
            # seed larger than 128 bytes -- and with it the entire meta
            # entry, not just the suspect part. Measured on a live png
            # campaign: the corpus held seeds up to 2858 bytes while the
            # longest persisted key was 234 chars (117 bytes), and no key
            # >= 256 existed in the state at all. Across --resume that
            # lost fuzz_count, coverage_edges, added_at, momentum,
            # lineage_depth, redqueen offsets/matches and the cost ledger
            # for essentially every realistic seed.
            #
            # Hashing makes the assumption true instead of removing the
            # guard and re-admitting the bloat it was reaching for: keys
            # are now 16 chars regardless of seed size, which bounds the
            # state file far more tightly than the 128-byte cliff did.
            # It also makes these keys agree with the parent_key values
            # stored *inside* each entry, which are already seed_key()
            # hashes -- see the lineage walk in services/tmin.py.
            key = self.seed_key(seed)
            rm = meta.get("redqueen_matches", [])
            rm_ser = [[m[0], m[1].hex(), m[2].hex()] for m in rm]
            state["seed_meta"][key] = {
                "fuzz_count": meta["fuzz_count"],
                # The cost ledger. total_time was not persisted before, so a
                # resumed seed carried its restored fuzz_count against a zero
                # numerator and read as the cheapest seed in the corpus for
                # the rest of the campaign. cost_samples travels with it: the
                # two are only meaningful as a pair.
                "total_time": meta.get("total_time", 0.0),
                "cost_samples": meta.get("cost_samples", 0),
                "coverage_edges": meta["coverage_edges"],
                "momentum": meta.get("momentum", 0.0),
                "redqueen_offsets": meta["redqueen_offsets"],
                "redqueen_matches": rm_ser,
                "added_at": meta["added_at"],
                "lineage_depth": meta.get("lineage_depth", 0),
                "hamming_distance": meta.get("hamming_distance", -1),
                "child_count": meta.get("child_count", 0),
                "timed_out": meta.get("timed_out", False),
                "parent_key": meta.get("parent_key"),
                "parent_ops": meta.get("parent_ops", []),
                "parent_sites": meta.get("parent_sites", []),
                "new_edge_count": meta.get("new_edge_count", 0),
                "coverage_edges_baseline": meta.get("coverage_edges_baseline", 0),
                "record_stride": meta.get("record_stride", None),
                "c11": meta.get("c11", 0),
                TRIM_TRIED: meta.get(TRIM_TRIED, False),
                TRACE_EDGES: meta.get(TRACE_EDGES, 0),
            }
            # Weizz tags: only when collected, so untagged seeds stay unarmed.
            state["seed_meta"][key].update({k: meta[k] for k in _WEIZZ_TAG_KEYS if k in meta})
        # Seeds before state: state must never name seeds not yet on disk.
        seed_zip.flush_all()
        store = f._state_store
        store.set("corpus", state)
        store.set("edge_tracker", f._edge_tracker.to_dict())
        if f._use_elo and f._elo:
            store.set("elo", f._elo.to_dict())
        store.set("sensitivity", f._sensitivity.save())
        store.set("crash_mi", f._crash_mi.save())
        if hasattr(f, "_seed_quality"):
            store.set("seed_quality", f._seed_quality.state_dict())
        store.set("coverage_contract", current_coverage_contract(f))
        # The SHM novelty map (see ShmCoverage.export_novelty). Single-target
        # only: multi-target tables share or split novelty differently and
        # are rebuilt by their own calibration.
        export = getattr(getattr(f, "shm_cov", None), "export_novelty", None)
        if export is not None and not getattr(f, "multi_targets", None):
            novelty = export()
            if novelty is not None:
                store.set("shm_novelty", novelty)
        if getattr(f, "_katz_channel", None) is not None:
            store.set("katz", f._katz_channel.state_dict())
        # Coverage regime detector state (percolation phase classification)
        if hasattr(f, "_regime"):
            store.set("regime", f._regime.save())
        store.save()

    def resync_crash_sigs(self) -> None:
        """Add saved crashes' signatures as the current parser derives them,
        so a format change does not re-save every known bug once."""
        crashes_dir = getattr(self.f, "crashes_dir", None)
        if crashes_dir is None:
            return
        f = self.f
        for sig in saved_crash_sigs(Path(crashes_dir)):
            f.crash_sigs.setdefault(sig, 1)

    def load_state(self):
        f = self.f
        saved_contract = f._state_store.get("coverage_contract")
        current_contract = current_coverage_contract(f)
        check_coverage_contract(saved_contract, current_contract)
        f._resume_target_state = compare_target_fingerprint(saved_contract, current_contract)
        if f._resume_target_state == "mismatch":
            msg = (
                f"target changed since this state was saved "
                f"(sha256 {saved_contract.get('target_sha256')} -> "
                f"{current_contract.get('target_sha256')}): restored coverage, hit "
                "counts and seed metadata describe the old binary, and the saved SHM "
                "novelty map will not be used; seed calibration will rebuild it"
            )
            log.warning(msg)
            print(f"[!] Resume: {msg}")
        state = f._state_store.get("corpus")
        if not state:
            return
        f.exec_count = state.get("exec_count", 0)

        # Virtual time resumes where it stopped, or restored added_at stamps
        # read as future. Legacy states: one tick per exec is an upper bound.
        clock_of(f).resume(state.get("clock_ticks", f.exec_count))

        f._resume_baseline_exec = f.exec_count
        f._last_eps_count = f.exec_count
        f.crash_count = state.get("crash_count", 0)
        f.crash_blacklist_hits = state.get("crash_blacklist_hits", 0)
        f.timeout_count = state.get("timeout_count", 0)
        f.crash_sigs = state.get("crash_sigs", {})
        self.resync_crash_sigs()
        self.resync_no_repro()
        f.crash_frames = state.get("crash_frames", {})
        # Keyed by signature; states before that keyed it by stack hash.
        min_sizes = state.get("crash_min_sizes", {})
        f.crash_min_sizes = {s: n for s, n in min_sizes.items() if s in f.crash_sigs}
        f.op_counts = state.get("op_counts", {})
        f.op_success = state.get("op_success", {})
        # Absent in states written before applicability was tracked. Left
        # empty rather than backfilled from op_counts: the report treats
        # "no entry" as unknown and falls back to the raw count, which is
        # honest, whereas copying op_counts would assert every historic
        # selection was applicable.
        f.op_applicable = state.get("op_applicable", {})
        f.op_success_applicable = state.get("op_success_applicable", {})
        f.op_edges = state.get("op_edges", {})
        # Restored onto a DIFFERENT attribute than f.invocation, which
        # cmd_fuzz overwrites with the current argv immediately after the
        # Fuzzer is constructed. Writing f.invocation here would be clobbered
        # a moment later and the original lost again. Absent in states written
        # before this was persisted, hence the "" default.
        f.original_invocation = state.get("invocation", "")
        self._restore_havoc(state)
        f._operators._rebuild_havoc_table()
        f._corpus_size_history = array("I", state.get("corpus_size_history", []))
        self._restore_seed_meta(state)
        self._restore_subsystems(state)
        if f.resume:
            print(
                f"[*] Resumed: {f.exec_count} execs, {f.crash_count} crashes, {len(f.corpus)} seeds"
            )
        sq_data = f._state_store.get("seed_quality")
        if sq_data is not None and hasattr(f, "_seed_quality"):
            f._seed_quality.load_state_dict(sq_data)
        katz_data = f._state_store.get("katz")
        if katz_data is not None and getattr(f, "_katz_channel", None) is not None:
            f._katz_channel.load_state_dict(katz_data)
        log.info(
            "Fuzzer state loaded: execs=%d, crashes=%d, corpus=%d",
            f.exec_count,
            f.crash_count,
            len(f.corpus),
        )

    def _restore_havoc(self, state: dict) -> None:
        """Restore persisted havoc sub-op hit/trial counts (skip corrupt entries)."""
        f = self.f
        havoc_stats = state.get("havoc_subop_stats") or {}
        for i, name in enumerate(HAVOC_SUB_OPS):
            saved = havoc_stats.get(name)
            if not saved:
                continue
            hits, trials = saved
            # Trials must stay >= 1 or the ratio divides by zero; a corrupt
            # or hand-edited state file should degrade to the prior, not
            # crash the resume.
            if trials >= 1.0 and hits >= 0.0:
                f._operators._havoc_hits[i] = int(hits)
                f._operators._havoc_trials[i] = int(trials)

    def _restore_seed_meta(self, state: dict) -> None:
        """Merge persisted per-seed metadata into f.seed_meta for loaded seeds."""
        f = self.f
        saved_meta = state.get("seed_meta", {})
        for seed in f.corpus:
            # Hash key first, then the legacy seed.hex() key so state files
            # written before the change still restore. Old files only ever
            # held seeds under 128 bytes -- larger ones were dropped at save
            # time -- so the fallback recovers exactly what is there and
            # nothing is silently reinterpreted.
            key = self.seed_key(seed)
            if key not in saved_meta:
                legacy = seed.hex()
                key = legacy if legacy in saved_meta else key
            if key in saved_meta:
                sm = saved_meta[key]
                f.seed_meta[seed].update(
                    {
                        "fuzz_count": sm.get("fuzz_count", 0),
                        # A state file written before the ledger was persisted
                        # has neither key. Restoring 0/0 is correct: zero
                        # samples means "no measurement", which the readers
                        # substitute the corpus mean for, rather than the
                        # 1 microsecond floor that a zero numerator produced.
                        "total_time": sm.get("total_time", 0.0),
                        "cost_samples": sm.get("cost_samples", 0),
                        "coverage_edges": sm.get("coverage_edges", 0),
                        "momentum": sm.get("momentum", 0.0),
                        "redqueen_offsets": sm.get("redqueen_offsets", []),
                        "added_at": sm.get("added_at", f.seed_meta[seed]["added_at"]),
                        "lineage_depth": sm.get("lineage_depth", 0),
                        "hamming_distance": sm.get("hamming_distance", -1),
                        "child_count": sm.get("child_count", 0),
                        "timed_out": sm.get("timed_out", False),
                        "parent_key": sm.get("parent_key"),
                        "parent_ops": sm.get("parent_ops", []),
                        "parent_sites": sm.get("parent_sites", []),
                        "new_edge_count": sm.get("new_edge_count", 0),
                        "coverage_edges_baseline": sm.get("coverage_edges_baseline", 0),
                        "record_stride": sm.get("record_stride", None),
                        # --c11 locals; 0 = unmeasured (older state, flag off).
                        "c11": sm.get("c11", 0),
                        TRIM_TRIED: sm.get(TRIM_TRIED, False),
                        TRACE_EDGES: sm.get(TRACE_EDGES, 0),
                    }
                )
                f.seed_meta[seed].update({k: sm[k] for k in _WEIZZ_TAG_KEYS if k in sm})
                rm_ser = sm.get("redqueen_matches", [])
                if rm_ser:
                    f.seed_meta[seed]["redqueen_matches"] = [
                        (m[0], bytes.fromhex(m[1]), bytes.fromhex(m[2])) for m in rm_ser
                    ]

    def _restore_subsystems(self, state: dict) -> None:
        """Restore edge tracker, regime, checksum/PRNG learners and sensitivity."""
        f = self.f
        from fuzzer_tool.core.edge_tracker import EDGE_TRACKER_SECTION

        # Edge IDs are per build: a changed binary's would sit in
        # cumulative_edges with no holder. Calibration rebuilds the tracker.
        if getattr(f, "_resume_target_state", "unknown") != "mismatch":
            f._state_store.restore(EDGE_TRACKER_SECTION, f._edge_tracker)
        # Restore coverage regime detector state
        regime_data = f._state_store.get("regime")
        if regime_data is not None and hasattr(f, "_regime"):
            f._regime.load(regime_data)
        # Restore checksum learner state
        cl_data = state.get("checksum_learner")
        if cl_data and hasattr(f, "checksum_learner") and f.checksum_learner is not None:
            from fuzzer_tool.core.analyzers.analyzer_checksum_learner import ChecksumLearner

            f.checksum_learner = ChecksumLearner.from_dict(f, cl_data)
        # Restore PRNG state learner state
        prng_data = state.get("prng_state_learner")
        if prng_data and hasattr(f, "prng_state_learner") and f.prng_state_learner is not None:
            from fuzzer_tool.core.analyzers.analyzer_prng_state_learner import PRNGStateLearner

            f.prng_state_learner = PRNGStateLearner.from_dict(f, prng_data)
        sens_data = f._state_store.get("sensitivity")
        if sens_data is not None:
            f._sensitivity.load(sens_data)

    def save_crash(self, data: bytes, returncode: int, stderr: str) -> str | None:
        f = self.f
        from fuzzer_tool.adapters.filesystem import classify_crash
        from fuzzer_tool.core.crash_metadata import CrashMetadata

        fault_addr = getattr(f, "_last_fault_addr", None)
        # Drain on EVERY crash, not just novel ones: the sink is append-only,
        # so a skipped drain would hand the next crash this one's record.
        shim_sym = self._drain_sym()

        # Decide FIRST whether this crash is one we will keep. Enrichment below
        # (nearest-corpus search over the whole corpus, GDB replay, target
        # hashing) costs from tens of milliseconds to a second per call, and
        # save_crash() throws all of it away for a crash whose signature is
        # already on disk. Crashes are rare only until the first bug is found;
        # after that every mutation of the crashing seed lands here, so paying
        # triage cost per crashing execution collapses throughput exactly when
        # the fuzzer is producing results.
        verdict = classify_crash(
            data,
            returncode,
            stderr,
            f.crash_hashes,
            f.crash_sigs,
            fault_addr=fault_addr,
            crash_blocklist=f.crash_blocklist if f.crash_blocklist else None,
            crash_allowlist=f.crash_allowlist if f.crash_allowlist else None,
            crash_min_sizes=f.crash_min_sizes if f.save_smaller else None,
            crash_pcs=self._site_pcs(shim_sym),
        )

        # --crash-blacklist: a known-noise signature. Still a detected crash
        # (crash_count counted it upstream), but nothing below -- no triage
        # enrichment, no crashing seed, no dedup bookkeeping -- is worth paying
        # for it: it is ignored, not processed.
        if self._drop_blacklisted(verdict):
            f._last_crash_signature = None
            return False

        # Preserve the crashing input as corpus material: stored under
        # seeds/crashing/ and marked irreplaceable so no pruning path can drop
        # it. The writer dedups to a stat() for repeats of the same input, but
        # a signature that is trivially reachable produces a fresh input on
        # every execution, so the count is bounded per signature: a novel
        # crash is always preserved, and repeats stop once the signature has
        # CRASHING_SEEDS_PER_SIG samples on disk. Without the bound the
        # directory grows forever and, being irreplaceable, cannot be pruned.
        #
        # The budget is keyed by the signature this crash is COUNTED under,
        # which for a fuzzy match is the existing signature it folds into, not
        # its own: keying by verdict.signature would leave every fuzzy-matched
        # crash reading a count of zero and so exempt from the bound.
        counted_sig = verdict.matched_signature or verdict.signature
        self._keep_crashing_seed(data, verdict, counted_sig)

        self._record_frames(verdict)

        # --repro-gate: a novel crash must reproduce before it is saved.
        if verdict.novel and getattr(f, "repro_gate", 0) and not self._reproduces(data, verdict):
            self._save_no_repro(data, returncode, stderr, fault_addr)
            f._last_crash_signature = None
            return False

        meta: CrashMetadata | None = None
        if verdict.novel:
            meta = self._novel_crash_meta(data, returncode, fault_addr, shim_sym)

        # --log: a raise here can leave the signature counted with no files.
        try:
            result = save_crash(
                data,
                returncode,
                stderr,
                f.crashes_dir,
                f.crash_hashes,
                f.crash_sigs,
                metadata=meta,
                fault_addr=fault_addr,
                crash_blocklist=f.crash_blocklist if f.crash_blocklist else None,
                crash_allowlist=f.crash_allowlist if f.crash_allowlist else None,
                crash_min_sizes=f.crash_min_sizes if f.save_smaller else None,
                verdict=verdict,
            )
        except Exception:
            campaign_log.note_crash_error(verdict.signature)
            raise
        campaign_log.note_crash(verdict, counted_sig, result)
        self._save_later_ubsan_sites(data, returncode, stderr, fault_addr)
        # Novel crashes return a base name string; duplicates return False.
        #
        # Publish the signature this crash was counted under, and the base
        # name it was written as, for the replay scheduler. Both are already
        # known exactly here; the scheduler used to re-derive the key with
        # `crash_sigs.get(crash_name, crash_name)`, feeding a FILENAME into a
        # signature-keyed dict, so the lookup always missed and the fallback
        # made the filename itself the key (finding #22). _prune_crash_data()
        # pops _crash_replays by signature and so never matched either, and
        # the reproducibility report printed filenames where it labels
        # signatures.
        if result:
            f._last_crash_signature = counted_sig
            # getattr rather than a bare subscript, matching how this function
            # already reaches email_on_crash/_last_regs: several call sites
            # pass a partial fuzzer-like, and a crash write must not fail on a
            # bookkeeping map.
            crash_files = getattr(f, "_crash_files", None)
            if crash_files is not None:
                crash_files[counted_sig] = str(result)
            shrinker = getattr(f, "_crash_shrinker", None)
            if shrinker is not None:
                shrinker.enqueue(Path(f.crashes_dir) / f"{result}.bin", counted_sig)
            gdb_queue = getattr(f, "_crash_gdb", None)
            if gdb_queue is not None and meta is not None:
                gdb_queue.enqueue(meta, data, returncode, str(result))
        else:
            f._last_crash_signature = None
        # A smaller trigger of a known bug is no news; nor is a calibration crash.
        alert = result and not verdict.replaces and self._alerts is Switch.ON
        if alert and getattr(f, "email_on_crash", None) is not None:
            self._mail_crash(result, returncode, stderr)
        if alert and getattr(f, "_push", None) is not None:
            self._push_crash(result, returncode, stderr)
        return result

    def save_sand_crash(self, target: str, data: bytes, returncode: int, stderr: str) -> str | None:
        """Save a crash the sanitizer build *target* reports (--sand-target).

        No repro gate, GDB, shrink or core pass: those re-run the plain
        build, which exits clean or crashes elsewhere.
        """
        from fuzzer_tool.adapters.filesystem import classify_crash
        from fuzzer_tool.core.crash_metadata import CrashMetadata

        f = self.f
        # Own set: this input may also have a plain crash record to save.
        input_hashes: set[str] = set()
        verdict = classify_crash(
            data,
            returncode,
            stderr,
            input_hashes,
            f.crash_sigs,
            crash_blocklist=f.crash_blocklist or None,
            crash_allowlist=f.crash_allowlist or None,
        )
        if self._drop_blacklisted(verdict):
            return None

        meta = CrashMetadata()
        meta.target = target
        meta.exec_count = f.exec_count
        meta.corpus_size = len(f.corpus)
        meta.mutation_ops = list(f._last_ops_used)
        meta.elapsed = f._stats.format_elapsed()
        result = save_crash(
            data,
            returncode,
            stderr,
            f.crashes_dir,
            input_hashes,
            f.crash_sigs,
            metadata=meta,
            verdict=verdict,
        )
        campaign_log.note_crash(verdict, verdict.matched_signature or verdict.signature, result)
        if not result:
            return None

        f._crash_files[verdict.signature] = str(result)
        if self._alerts is Switch.ON:
            if f.email_on_crash is not None:
                self._mail_crash(result, returncode, stderr)
            if f._push is not None:
                self._push_crash(result, returncode, stderr)
        return result

    def _save_later_ubsan_sites(
        self, data: bytes, returncode: int, stderr: str, fault_addr: int | None
    ) -> None:
        """Save one record per further UBSAN site this input reported.

        The input-hash check would discard them (the input is already saved
        under the first site), so only the signature decides here.
        """
        from fuzzer_tool.adapters.filesystem import classify_crash, save_crash
        from fuzzer_tool.core.sanitizer import ubsan_report_tails

        f = self.f
        tails = ubsan_report_tails(stderr)[1 : 1 + _UBSAN_EXTRA_SITES_MAX]
        blocklist = f.crash_blocklist if f.crash_blocklist else None
        allowlist = f.crash_allowlist if f.crash_allowlist else None
        for tail in tails:
            verdict = classify_crash(
                data,
                returncode,
                tail,
                set(),
                f.crash_sigs,
                fault_addr=fault_addr,
                crash_blocklist=blocklist,
                crash_allowlist=allowlist,
            )
            if self._drop_blacklisted(verdict):
                continue
            if not verdict.novel:
                continue
            save_crash(
                data,
                returncode,
                tail,
                f.crashes_dir,
                f.crash_hashes,
                f.crash_sigs,
                fault_addr=fault_addr,
                crash_blocklist=blocklist,
                crash_allowlist=allowlist,
                verdict=verdict,
            )

    def _reproduces(self, data: bytes, verdict) -> bool:
        """True when one of ``repro_gate`` replays crashes as the same bug class.

        OneFuzz ``check_retry_count`` semantics: first match passes. Replays
        reset per-run crash state (regs, fault address) and append shim
        records; both are restored / drained so the novel crash keeps its own.
        """
        from fuzzer_tool.services.stats_reporter import ReplayOutcome, _replay_verdict

        f = self.f
        saved = (getattr(f, "_last_regs", None), getattr(f, "_last_fault_addr", None))
        sink = getattr(f, "_crash_sym_sink", None)
        try:
            for _ in range(f.repro_gate):
                rc, stderr = f._runner.run_target(data)
                if sink is not None:
                    sink.drain()
                if _replay_verdict(verdict.signature, rc, stderr) == ReplayOutcome.CRASHED:
                    return True
            return False
        finally:
            f._last_regs, f._last_fault_addr = saved

    def _save_no_repro(self, data: bytes, returncode: int, stderr: str, fault_addr) -> None:
        """Write a gate-failed crash to ``crashes/no_repro/``; own dedup maps, no alert."""
        f = self.f
        out = Path(f.crashes_dir) / NO_REPRO_DIR
        out.mkdir(parents=True, exist_ok=True)
        save_crash(
            data,
            returncode,
            stderr,
            out,
            f.no_repro_hashes,
            f.no_repro_sigs,
            fault_addr=fault_addr,
        )

    def resync_no_repro(self) -> None:
        """Restore no_repro signatures from their sidecars (``--resume``)."""
        crashes_dir = getattr(self.f, "crashes_dir", None)
        if crashes_dir is None:
            return
        for sig in saved_crash_sigs(Path(crashes_dir) / NO_REPRO_DIR):
            self.f.no_repro_sigs.setdefault(sig, 1)

    def _drain_sym(self):
        """This crash's shim record: the one crash_is_novel() took, else the sink's."""
        f = self.f
        sym = getattr(f, "_pending_crash_sym", None)
        if sym is not None:
            f._pending_crash_sym = None
            return sym

        sink = getattr(f, "_crash_sym_sink", None)
        return sink.drain() if sink is not None else None

    def crash_is_novel(self, data: bytes, returncode: int, stderr: str) -> bool:
        """Would save_crash() write this crash? Pure, but drains the shim record.

        The record is held for save_crash(): the sink is append-and-truncate,
        so a second drain would come back empty and lose the crash site.
        """
        from fuzzer_tool.adapters.filesystem import classify_crash

        f = self.f
        f._pending_crash_sym = self._drain_sym()
        verdict = classify_crash(
            data,
            returncode,
            stderr,
            f.crash_hashes,
            f.crash_sigs,
            fault_addr=getattr(f, "_last_fault_addr", None),
            crash_blocklist=f.crash_blocklist if f.crash_blocklist else None,
            crash_allowlist=f.crash_allowlist if f.crash_allowlist else None,
            crash_min_sizes=f.crash_min_sizes if f.save_smaller else None,
            crash_pcs=self._site_pcs(f._pending_crash_sym),
        )
        # A blacklisted crash earns nothing: it will not be saved.
        return verdict.novel and not self._is_blacklisted(verdict)

    def _site_pcs(self, sym) -> tuple[int, ...] | None:
        """Shim backtrace PCs, else ptrace's faulting ``rip``.

        The fault address is the data a wild pointer held; the instruction
        names the site (``signal:11@0x1d6``). Hardware faults only: a raised
        signal's ``rip`` is libc's ``kill``.
        """
        from fuzzer_tool.core.crash_symbols import crash_pcs

        pcs = crash_pcs(sym)
        if pcs or getattr(self.f, "_last_fault_addr", None) is None:
            return pcs
        rip = (getattr(self.f, "_last_regs", None) or {}).get("rip", 0)
        return (rip,) if rip else None

    def run_signature(self, returncode: int, stderr: str) -> str | None:
        """Signature of the run just made, as save_crash derives it; None
        when it did not crash (--crash-tmin-execs oracle)."""
        from fuzzer_tool.adapters.filesystem import crash_signature

        f = self.f
        sym = self._drain_sym()
        if not f._is_crash(returncode, stderr):
            return None
        fault = getattr(f, "_last_fault_addr", None)
        return crash_signature(stderr, returncode, fault, self._site_pcs(sym))

    def triage_skippable(self, data: bytes, returncode: int, stderr: str) -> bool:
        """True when a fault-address triage cannot change this crash's fate.

        A repeat input is dropped unread, and a sanitizer signature ignores
        the fault address, so a known one stays known. So does a signal
        signature keyed by the shim's crash site (``signal:11@0x234@0x500``):
        site PCs win over the fault address. Without a site a signal
        signature may still split on the address (``signal:11@0x0``).
        """
        from fuzzer_tool.adapters.filesystem import classify_crash
        from fuzzer_tool.core.crash_symbols import crash_pcs

        f = self.f
        # Peek, not drain: save_crash reads this record after the triage.
        pcs = crash_pcs(self._peek_sym())
        verdict = classify_crash(
            data,
            returncode,
            stderr,
            f.crash_hashes,
            f.crash_sigs,
            crash_blocklist=f.crash_blocklist if f.crash_blocklist else None,
            crash_allowlist=f.crash_allowlist if f.crash_allowlist else None,
            crash_min_sizes=f.crash_min_sizes if f.save_smaller else None,
            crash_pcs=pcs,
        )
        if verdict.duplicate_input or self._is_blacklisted(verdict):
            return True

        sanitizer = verdict.report is not None and verdict.report.is_valid()
        return (sanitizer or pcs is not None) and not verdict.novel

    def _peek_sym(self):
        """This crash's shim record without consuming it (see _drain_sym)."""
        f = self.f
        sym = getattr(f, "_pending_crash_sym", None)
        if sym is not None:
            return sym

        sink = getattr(f, "_crash_sym_sink", None)
        return sink.peek() if sink is not None else None

    def _record_frames(self, verdict) -> None:
        """Remember the first valid stack frames seen for each crash signature."""
        f = self.f
        report = verdict.report
        if report and report.is_valid() and verdict.signature not in f.crash_frames:
            f.crash_frames[verdict.signature] = report.frames

    def _is_blacklisted(self, verdict) -> bool:
        """Whether --crash-blacklist names this crash's signature.

        Checks the crash's own signature and the one it dedups into (fuzzy
        match): blacklisting a known bug silences its near variants, and a
        line copied from the crash summary (keyed by the counted signature)
        still matches.
        """
        blacklist = getattr(self.f, "crash_blacklist", None)
        if not blacklist:
            return False
        return verdict.signature in blacklist or (
            verdict.matched_signature is not None and verdict.matched_signature in blacklist
        )

    def _drop_blacklisted(self, verdict) -> bool:
        """Count and report a blacklisted crash; True when it is to be dropped."""
        if not self._is_blacklisted(verdict):
            return False
        f = self.f
        f.crash_blacklist_hits = getattr(f, "crash_blacklist_hits", 0) + 1
        log.debug("crash blacklisted: %s", verdict.matched_signature or verdict.signature)
        return True

    def _keep_crashing_seed(self, data: bytes, verdict, counted_sig: str) -> None:
        """Preserve the crashing input as irreplaceable corpus, bounded per signature."""
        f = self.f
        from fuzzer_tool.adapters.filesystem import save_crashing_seed

        if f.corpus_dir and (
            verdict.novel or f.crash_sigs.get(counted_sig, 0) < CRASHING_SEEDS_PER_SIG
        ):
            save_crashing_seed(data, f.corpus_dir, f.seen_hashes, f.irreplaceable_hashes)

    def _novel_crash_meta(self, data: bytes, returncode: int, fault_addr, shim_sym=None):
        """Build the CrashMetadata sidecar for a novel crash (enrichment is novel-only)."""
        f = self.f
        from fuzzer_tool.adapters.filesystem import hash_data
        from fuzzer_tool.core.crash_metadata import CrashMetadata, find_nearest_corpus

        meta = CrashMetadata()
        meta.exec_count = f.exec_count
        meta.corpus_size = len(f.corpus)
        meta.target = f.target
        meta.mutation_ops = list(f._last_ops_used)
        meta.parent_sites = [s for _, s in getattr(f, "_last_ops_with_sites", [])]
        meta.elapsed = f._stats.format_elapsed()

        if f.corpus:
            parent = f._last_parent_seed if hasattr(f, "_last_parent_seed") else None
            if parent:
                meta.parent_seed_hash = hash_data(parent)

        if not hasattr(f, "_target_sha256"):
            try:
                f._target_sha256 = hashlib.sha256(Path(f.target).read_bytes()).hexdigest()[:16]
            except Exception:
                f._target_sha256 = "unknown"
        meta.target_sha256 = f._target_sha256

        if getattr(f, "glibc_heap_severity", False):
            self._attach_glibc_version(meta)

        if f.corpus:
            label, sim, diffs, _ = find_nearest_corpus(data, f.corpus, index=self._sketch_index)
            meta.nearest_corpus_file = label
            meta.nearest_similarity = sim
            meta.diff_bytes = diffs

        if hasattr(f, "_last_regs") and (f.ptrace_cov or f._last_regs):
            meta.rip = f._last_regs.get("rip", 0)
            meta.rsp = f._last_regs.get("rsp", 0)
            meta.rbp = f._last_regs.get("rbp", 0)
        if fault_addr is not None:
            meta.fault_addr = f"0x{fault_addr:x}"

        # Shim-side symbolization (--crash-symbolize). Fills only what the
        # ptrace/sanitizer paths left empty. Best-effort: never loses the crash.
        if shim_sym is not None:
            try:
                from fuzzer_tool.core.crash_symbols import hydrate

                hydrate(meta, shim_sym)
            except Exception:
                log.warning("shim crash symbol hydration failed", exc_info=True)

        # Name the crashing input's fields and mark those changed against
        # the parent seed. Cheap (one alignment) and novel-only; the causal
        # search that says which field triggers the crash is a later step.
        # A bug here must not lose the crash, so it is logged, not raised.
        try:
            explain_static(
                meta,
                data,
                parent=getattr(f, "_last_parent_seed", None),
                parent_hash=meta.parent_seed_hash,
                crash_hashes=f.crash_hashes,
                corpus_dir=f.corpus_dir,
                corpus=f.corpus,
                nearest_label=meta.nearest_corpus_file,
            )
        except Exception:
            log.warning("crash field explanation failed", exc_info=True)

        # Which of those fields the crash needs (FIC replay, <= 64 execs, novel
        # crashes only). Opt-in; isolate_for_fuzzer swallows its own errors.
        if getattr(f, "isolate_crash_fields", False):
            from fuzzer_tool.services.crash_isolate import isolate_for_fuzzer

            isolate_for_fuzzer(f, meta, data, returncode)

        _label_fault(meta, getattr(f, "_inprocess_runner", None))

        if getattr(f, "scan_gadgets", False):
            self._attach_gadgets(meta)

        # Populate error_type from return code for subprocess/inprocess
        # mode where ptrace isn't available and sanitizer reports are absent.
        if not meta.error_type:
            sig_name, _sig_num = _returncode_to_signal(returncode)
            if sig_name is not None:
                meta.error_type = sig_name

        # Embed the GDB crash replay in the report sidecar (best-effort).
        # With a queue it runs beside the loop and lands after save_crash.
        if getattr(f, "_crash_gdb", None) is None:
            meta.gdb_replay = _gdb_crash_replay(f, data, returncode)
        return meta

    def _attach_gadgets(self, meta) -> None:
        """Record the target's ROP gadget inventory on *meta* (--rop-gadgets).

        The scan is identical for every crash on the same binary, so it is run
        once and cached on the fuzzer. Best-effort: a parse failure must never
        lose the crash.
        """
        f = self.f
        if not hasattr(f, "_gadget_report"):
            try:
                from fuzzer_tool.core.gadgets import scan_target

                f._gadget_report = scan_target(f.target)
            except Exception:
                log.warning("rop gadget scan failed", exc_info=True)
                f._gadget_report = None

        if f._gadget_report is not None:
            meta.gadgets = f._gadget_report.to_dict()

    def _attach_glibc_version(self, meta) -> None:
        """Record glibc heap-hardening context on *meta* (--glibc-heap-severity).

        Two glibcs (Phrack #73): the target's build-time minimum from its
        ``.gnu.version_r`` (context), and the **runtime host glibc** the crash
        reproduced on, which is the allocator that actually ran the target and
        the one the severity multiplier gates on. Both are process/binary
        constants, so each is read once and cached on the fuzzer. Best-effort:
        a failure leaves the fields empty (the multiplier then no-ops) and
        never loses the crash.
        """
        f = self.f
        if not hasattr(f, "_glibc_version"):
            try:
                from fuzzer_tool.core.elf import glibc_build_version

                f._glibc_version = glibc_build_version(f.target)
            except Exception:
                log.warning("glibc build-version detection failed", exc_info=True)
                f._glibc_version = ""

        if not hasattr(f, "_glibc_runtime"):
            try:
                from fuzzer_tool.core.glibc_version import detect, version_note

                runtime = detect()
                f._glibc_runtime = f"{runtime[0]}.{runtime[1]}" if runtime else ""
                f._glibc_exposure = version_note(runtime)
            except Exception:
                log.warning("glibc runtime detection failed", exc_info=True)
                f._glibc_runtime = f._glibc_exposure = ""

        meta.glibc_version = f._glibc_version
        meta.glibc_runtime = f._glibc_runtime
        meta.glibc_exposure = f._glibc_exposure

    def _mail_crash(self, result, returncode: int, stderr: str) -> None:
        """Send the crash e-mail; a mail failure never kills the campaign."""
        f = self.f
        try:
            from fuzzer_tool.services.sendmail import send_crash_email

            send_crash_email(
                f.email_on_crash,
                target=str(f.target),
                base_name=str(result),
                crashes_dir=f.crashes_dir,
                returncode=returncode,
                exec_count=getattr(f, "exec_count", 0),
                stderr=stderr or "",
            )
        except Exception as exc:  # never let mail failure kill the campaign
            print(f"[!] crash email failed: {exc}")

    def set_alerts(self, mode: Switch) -> None:
        """Gate crash push/email; crashes are saved either way."""
        self._alerts = mode

    def _push_crash(self, result, returncode: int, stderr: str) -> None:
        """Queue the crash push; never blocks, a spawn failure never kills the campaign."""
        f = self.f
        from fuzzer_tool.services.push import crash_message

        msg = crash_message(
            target=str(f.target),
            base_name=str(result),
            returncode=returncode,
            exec_count=getattr(f, "exec_count", 0),
            stderr=stderr or "",
        )
        try:
            f._push.notify(msg)
        except OSError as exc:
            print(f"[!] crash push failed: {exc}")

    def save_timeout(self, data: bytes) -> None:
        f = self.f
        if not self._hang_is_novel():
            f.hangs_deduped = getattr(f, "hangs_deduped", 0) + 1
            return
        save_timeout_seed(data, f.corpus_dir, f.seen_hashes, f.irreplaceable_hashes)

    def _hang_is_novel(self) -> bool:
        """The hang's (partial) trace hits an edge no saved hang hit.

        One loop fed other bytes is one hang (AFL's virgin-tmout rule). No
        SHM or an empty trace: True, input-hash dedup decides.
        """
        f = self.f
        shm = f._target_shm_covs.get(f.target) if f.multi_targets else f.shm_cov
        if shm is None:
            return True
        edges = shm.edge_id_array()
        if not edges.size:
            return True

        fresh = np.setdiff1d(edges, self._hang_edges, assume_unique=True)
        if not fresh.size:
            return False
        self._hang_edges = np.union1d(self._hang_edges, fresh).astype(np.uint32)
        return True

    def save_to_corpus(self, data: bytes, parent: bytes | None = None):
        f = self.f
        parent_depth = self._link_parent(parent)

        f._total_corpus_attempts += 1
        # Compute seed_key early: the Poisson-disk admission check (and the
        # downstream GA population block below) both need it, but the old
        # placement at line 800 was after the check that consumed it.
        seed_key = self.seed_key(data)
        # Set by the Poisson-disk gate below; applied only once seed_meta[data]
        # exists. The entry is created further down by a fresh dict literal,
        # so writing the flag at the gate would KeyError on a new seed (and,
        # for a re-admitted one, be clobbered by that literal anyway).
        is_near_duplicate = False
        delta_store = getattr(f, "_delta_store", None)
        if save_to_corpus(
            data,
            f.corpus_dir,
            f.seen_hashes,
            parent=parent,
            lineage_depth=parent_depth,
            delta_store=delta_store,
            parent_key=self.seed_key(parent) if delta_store and parent is not None else None,
        ):
            # Purely observational bookkeeping for CorpusFlux (P4-T6); must
            # never be able to break a save.
            f._corpus_flux.record_addition()
            # afl_custom_queue_new_entry: new seed, its parent (None for a root).
            plugin = getattr(f, "_afl_custom", None)
            if plugin is not None and plugin.has(AflHook.QUEUE_NEW_ENTRY):
                plugin.queue_new_entry(data, parent)
            # Mix the newly-admitted seed's bytes into the campaign's shared
            # RandPool. This is deliberately gated on save_to_corpus()'s own
            # novelty check (seen_hashes/bloom) above, not on the Poisson-disk
            # near-duplicate check below: "new bytes we hadn't stored before"
            # is the raw-entropy property we want, independent of whether a
            # fuzzy similarity heuristic later decides not to keep it around.
            # Determinism is preserved given a deterministic admission
            # sequence (--clock virtual, no --tcp-listen-port): for a fixed
            # --seed the admitted seeds are then a function of the run, so
            # this injection adds no variance of its own. Under --clock wall
            # or TCP ingestion admission itself varies, and so does this.
            f._rng.inject_entropy(data)
            if (
                # Under Elo arbitration the corpus-based seed strategies
                # (weighted/pareto/bayesian/boltzmann) read f.corpus; if QEA's
                # bypass froze it, those strategies starve on the initial seeds
                # and the run stalls.  Keep the bypass only for standalone QEA,
                # where the QEA population is the sole seed source.
                not f.qea or getattr(f, "_use_elo", False)
            ):
                # Poisson-disk admission check (proactive near-duplicate rejection).
                # Runs after the bloom/seen-hash novelty gate but before corpus
                # insertion and heavy bookkeeping.  This prevents redundant seeds
                # from entering the pipeline at all.
                decision = self._poisson_gate(data, seed_key)
                if decision == PoissonAdmissionDecision.REJECT_NEAR_DUP:
                    # Record that this seed was rejected for redundancy — but
                    # don't remove edges already tracked by record_edges; those
                    # are part of corpus coverage history.  Just skip corpus entry.
                    # MDL tie-break (--mdl-tiebreak): a coverage tie. Before
                    # rejecting, try the parsimony swap (icecuber's top-3
                    # rule: fit first, then fewest pieces).
                    if self._mdl_swap(data, seed_key):
                        is_near_duplicate = True
                    else:
                        return
                if decision == PoissonAdmissionDecision.ADMIT_NEAR_DUP:
                    is_near_duplicate = True

                f.corpus.append(data)
                # Reverse key map stays warm across admissions (O(1)).
                if self._seed_by_key is not None:
                    self._seed_by_key[seed_key] = data
                self._entropy_add(data)
            if f.ga:
                seed_key = self._ga_admit(data)
            f.seed_meta[data] = {
                "fuzz_count": 0,
                "coverage_edges": 0,  # will update below from edge tracker
                "momentum": 0.0,
                "edge_bitmap": bytearray(0),
                "redqueen_offsets": [],
                "added_at": clock_of(f).time(),
                "lineage_depth": parent_depth + 1 if parent else 0,
                "hamming_distance": f._last_hamming_distance,
                "record_stride": estimate_record_size(data),
                "input_size": len(data),
            }
            if is_near_duplicate:
                f.seed_meta[data]["_is_near_duplicate"] = True
            self._inherit_parent(data, parent)
            # Propagate actual coverage_edges from EdgeTracker — when called
            # from fuzz_one, the seed's edges were already recorded by
            # record_edges before save_to_corpus.  For a parentless insert
            # with no prior fuzz_one, edge_count stays 0, which is correct.
            edge_count = len(f._edge_tracker.seed_edges.get(seed_key, set()))
            if edge_count > 0:
                f.seed_meta[data]["coverage_edges"] = edge_count
            # Seed stability calibration (handover item D). Here rather than
            # in fuzz_one so the n_runs re-execution cost is a one-time
            # per-accepted-seed tax instead of a per-iteration one. Runs
            # after the seed is committed, so a seed is never rejected on
            # stability grounds -- unstable edges get masked, the seed stays.
            if getattr(f, "_calibrate_stability", 0):
                f._calibrate_seed_stability(data, n_runs=f._calibrate_stability)
            self._after_admit(data)
        else:
            f._duplicate_reject_count += 1

    def _link_parent(self, parent: bytes | None) -> int:
        """Bump the parent's child_count; return its lineage depth (0 if unknown)."""
        f = self.f
        parent_depth = 0
        if parent is not None:
            parent_meta = f.seed_meta.get(parent)
            if parent_meta is not None:
                parent_depth = parent_meta.get("lineage_depth", 0)
                parent_meta["child_count"] = parent_meta.get("child_count", 0) + 1
        return parent_depth

    def _poisson_gate(self, data: bytes, seed_key: str) -> PoissonAdmissionDecision | None:
        """Poisson-disk near-duplicate check; updates counters. None when disabled."""
        f = self.f
        if not getattr(f, "_use_poisson_disk_admission", False):
            return None

        # Lazy-init PoissonDiskAdmission on first use; the _edge_tracker
        # ._minhash reference is only valid after fuzzer construction completes.
        if f._poisson_admission is None:
            f._poisson_admission = PoissonDiskAdmission(f, f._poisson_disk_min_jaccard)
        decision = f._poisson_admission.check(data, seed_key)
        if decision == PoissonAdmissionDecision.REJECT_NEAR_DUP:
            f._duplicate_reject_count += 1
            f._poisson_reject_count += 1
            f._corpus_flux.record_rejection()
        elif decision == PoissonAdmissionDecision.ADMIT_NEAR_DUP:
            # Admit normally but flag as near-duplicate for deprioritized
            # weighting.  This preserves the seed's edges while signaling
            # it should be weighted lower in seed_key/population selection.
            f._poisson_near_dup_admit_count += 1
            # Drives deprioritize_near_duplicates(): under Poisson
            # admission that reactive scan only runs after 50 of
            # these, so without the increment it never runs.
            f._redundant_admission_count += 1
        return decision

    def _mdl_swap(self, data: bytes, seed_key: str) -> bool:
        """Parsimony swap for a coverage-tied newcomer (--mdl-tiebreak).

        The Poisson gate just proved the tie: *data*'s edges are all covered
        by its near-dup cluster. Under the flag, a newcomer that compresses
        strictly better than a cluster incumbent may take its place, but
        only when evicting that incumbent loses no edge — the same safety
        valve the gate applies to the newcomer, applied to the incumbent.
        Returns True when the caller should admit *data* as a near-dup.
        """
        f = self.f
        if not getattr(f, "_mdl_tiebreak", False):
            return False
        gate = getattr(f, "_poisson_admission", None)
        ppmd = getattr(f, "_ppmd", None)
        if gate is None or ppmd is None or not getattr(ppmd, "enabled", False):
            return False

        neighbors = gate.similar_admitted(seed_key)
        if not neighbors:
            return False

        edges = f._edge_tracker.seed_edges
        newcomer_edges = edges.get(seed_key, set())

        tiebreak = MdlTiebreak(ppmd)
        by_key = self._seeds_by_key()
        for nk in sorted(neighbors):
            incumbent = by_key.get(nk)
            if incumbent is None:
                continue
            # Safety valve, incumbent edition: the incumbent must not own
            # an edge the cluster minus itself (newcomer + other neighbors)
            # fails to cover — conservative: a sole edge covered by some
            # seed outside the cluster still blocks the swap.
            others = set(newcomer_edges)
            for ok in neighbors:
                if ok != nk:
                    others.update(edges.get(ok, ()))
            if set(edges.get(nk, ())) - others:
                continue
            if not tiebreak.prefers(data, incumbent):
                continue
            self._evict_incumbent(incumbent, nk)
            gate.admit(seed_key)  # the newcomer is now the cluster member similar_admitted() sees
            return True
        return False

    def _seeds_by_key(self) -> dict[str, bytes]:
        """Content key -> corpus seed map, rebuilt when the corpus length
        moved since the last build (the safety net; known mutations reset
        the cache outright)."""
        if self._seed_by_key is None or self._seed_by_key_len != len(self.f.corpus):
            self._seed_by_key = {self.seed_key(s): s for s in self.f.corpus}
            self._seed_by_key_len = len(self.f.corpus)
        return self._seed_by_key

    def _evict_incumbent(self, incumbent: bytes, key: str) -> None:
        """Drop one corpus seed: list, meta, file (to pruned/), caches."""
        f = self.f
        f.corpus.remove(incumbent)
        f.seed_meta.pop(incumbent, None)
        f._admitted_keys.discard(key)
        _retire_seed_file(f.corpus_dir, key)
        # Same cache resets _commit_minimize performs, minus the file walk.
        f._agg_cache_valid = False
        f._weight_cache = None
        f._cached_weights = {}
        f._overlap_density_cache = {}
        self._seed_by_key = None
        self.rebuild_entropy()
        f._pruned_count += 1
        f._corpus_flux.record_eviction(1)
        log.info("MDL tie-break: swapped in a better-compressing near-dup for %s", key[:8])

    def _ga_admit(self, data: bytes) -> str:
        """Add *data* to the GA population; return the GA seed key used."""
        f = self.f
        from fuzzer_tool.core.ga import Individual

        seed_key = key16(data)
        edge_count = len(f._edge_tracker.seed_edges.get(seed_key, set()))
        ind = Individual(
            data=data,
            edge_count=edge_count,
            generation=f.ga.generation,
            seed_key=seed_key,
        )
        f.ga.add_to_population(ind)
        return seed_key

    def _inherit_parent(self, data: bytes, parent: bytes | None) -> None:
        """Record the lineage edge and Weizz tags inherited from *parent*."""
        f = self.f
        # Lineage edge: parent key + the ops/sites that produced this seed.
        # Only recorded when a real parent exists (interesting/Metropolis
        # paths in fuzz_one). Every in-tree caller now passes one; the
        # parentless branch survives because `parent` is optional on the
        # public Fuzzer.save_to_corpus, so an embedder can still insert a
        # root. Gated on the flag so default runs stay byte-identical.
        if f._use_lineage and parent is not None:
            f.seed_meta[data].update(
                {
                    "parent_key": self.seed_key(parent),
                    "parent_ops": list(getattr(f, "_last_ops_used", [])),
                    "parent_sites": [s for _, s in getattr(f, "_last_ops_with_sites", [])],
                    "new_edge_count": getattr(f, "_last_new_edge_count", 0),
                    "coverage_edges_baseline": 0,
                }
            )
        # Weizz P5: derived-tag inheritance. Length-preserving children
        # reuse the parent StructureMap; length-changing ones inherit
        # a dirty map so P2/P3 skip until the next collector pass.
        if getattr(f, "weizz_tags", False) and parent is not None:
            try:
                from fuzzer_tool.core.weizz_tags import inherit_tags_from_parent

                parent_meta = f.seed_meta.get(parent)
                inherited = inherit_tags_from_parent(parent_meta, parent, data)
                if inherited:
                    f.seed_meta[data].update(inherited)
            except Exception:  # noqa: BLE001 — never block corpus save
                pass

    def _train_markov(self, data: bytes) -> None:
        # Fold the admitted input into the chain; --no-markov skips this.
        f = self.f
        f.markov.train(data)
        f.markov_trained = f.markov.is_trained()
        if f.markov.snapshot_and_check_plateau():
            log.info(
                "Markov plateau detected (JS=%.4f) — reducing generation rate",
                f.markov.last_js_divergence,
            )

    def _after_admit(self, data: bytes) -> None:
        """Post-admission bookkeeping: Markov, size stats, bloat and max_len tracking."""
        f = self.f
        if getattr(f, "_markov_switch", Switch.ON) is Switch.ON:
            self._train_markov(data)
        # --field-hmm: periodic refit; spans are decoded lazily per seed.
        hmm = getattr(f, "_field_hmm", None)
        if hmm is not None:
            hmm.on_admit(f.corpus, f.seed_meta)
        # Mutator feedback hook (e.g. wfc_reorder_learned's adjacency tables).
        REGISTRY.notify_new_coverage(data, getattr(f, "_last_new_edge_count", 0))
        # New-edges-per-seed histogram (core/novelty_hist.py).
        novelty = getattr(f, "_novelty_hist", None)
        if novelty is not None:
            novelty.add(getattr(f, "_last_new_edge_count", 0))
        f._corpus_size_history.append(len(data))
        # The contextual schedulers' corpus-size percentile feature reads
        # this; nothing fed it before, so its guard (count >= 5) never
        # passed and the feature was pinned at the neutral 0.5 for entire
        # runs -- a constant column in a 14-dimensional LinUCB context,
        # which is a second intercept direction rather than a no-op.
        log_size_moments = getattr(f, "_corpus_log_size_stats", None)
        if log_size_moments is not None:
            log_size_moments.update(math.log1p(len(data)))
        seed_moments = getattr(f, "_seed_size_moments", None)
        if seed_moments is not None:
            seed_moments.update(float(len(data)))
        # Bloat early-warning on the *location* of recent sizes (seeds
        # pinned at max_len, or the median doubling across the window).
        # It used to be seed-size skewness > 2, which reads the shape of
        # a heavy-tailed distribution rather than growth: it fired on
        # nearly every check of a stationary lognormal corpus and never
        # on real bloat, which piles sizes at the cap and skews left.
        # See core/size_bloat.py. Rate-limited to once per 500 execs.
        # --no-auto-minimize: no bloat check at all.
        bloat_check = getattr(f, "_auto_minimize", Switch.ON) is Switch.ON
        if bloat_check and f.exec_count - f._last_bloat_warn_exec >= 500:
            reason = seed_size_bloat(f._corpus_size_history, f.max_len)
            if reason is not None:
                f._last_bloat_warn_exec = f.exec_count
                log.warning("Corpus bloat warning: %s — minimizing", reason)
                f._defer_minimize()
        if len(f._corpus_size_history) > 1000:
            f._corpus_size_history = f._corpus_size_history[-500:]
        # Display-only (P2-4): the report reads the rule, nothing acts on it.
        if f._corpus_secretary:
            f._corpus_secretary.observe(f._stats.discovery_rate())
        if f.max_corpus > 0 and len(f.corpus) > f.max_corpus:
            f._defer_minimize()
        if len(f._corpus_size_history) >= 100:
            sorted_sizes = sorted(f._corpus_size_history)
            p90 = sorted_sizes[-len(sorted_sizes) // 10]
            # Track the p90 of recent seed sizes in both directions. This
            # was max(f.max_len, ...), a one-way ratchet: once a handful of
            # large seeds pushed p90 up, max_len never came back down, so
            # mutation kept producing larger seeds, which kept p90 up. That
            # is a positive feedback loop into exactly the bloat the
            # warning above (core/size_bloat.py) reports, and minimizing
            # the corpus could not undo it. The configured max_len is the floor.
            f.max_len = min(max(p90 * 2, f._max_len_floor), 65536)

    def _edge_snapshot(self) -> set[int] | None:
        """Edge ids of the last run from SHM or ptrace; None without coverage."""
        f = self.f
        if f.shm_cov:
            return f.shm_cov.get_edge_ids()
        if f.ptrace_cov:
            bm = bytes(f.ptrace_cov.edge_map)
            return {i for i, v in enumerate(bm) if v}
        return None

    def _stable_base(self, data: bytes, first: set[int]) -> tuple[set[int], frozenset[int]]:
        """``(stable, variable)`` edge ids of *data* from its run plus N reruns.

        N is ``--cov-retry``. A cut is then judged on the stable ids alone, so
        an id that flickers in the base run neither blocks a good cut nor
        makes a bad one look unchanged (Jackalope's stable-coverage minimizer).
        The reruns count against the trim budget. Falls back to the single
        run (*first*, no variable ids) when retry is off, the budget cannot
        pay for it, or a rerun crashes, times out or has no trace.

        Example: runs {1,7}, {1}, {1,7} -> ({1}, {7}).
        """
        f = self.f
        retries = getattr(f, "_cov_retry", 0)
        if retries < 1 or self._trim_budget() <= retries:
            return first, frozenset()

        runs = [first]
        for _ in range(retries):
            self._trim_execs += 1
            rc, stderr = f._runner.run_target(data)
            if rc in (-2, -1) or f._is_crash(rc, stderr):
                return first, frozenset()

            edges = self._edge_snapshot()
            if edges is None:
                return first, frozenset()
            runs.append(edges)

        stable, variable = stable_split(runs)
        return set(stable), variable

    def trim_new_coverage(self, data: bytes, parent: bytes) -> None:
        f = self.f
        from fuzzer_tool.adapters.filesystem import hash_data

        # Crashing/irreplaceable seeds are never trimmed: their exact bytes
        # reproduce the crash, and a halved input may not.
        if hash_data(data) in f.irreplaceable_hashes:
            return

        if len(data) <= 16:
            return

        current_edges = self._edge_snapshot()
        if current_edges is None:
            return

        # --cov-retry: compare cuts against the stable edges, not one run.
        current_edges, self._trim_variable = self._stable_base(data, current_edges)
        try:
            trimmed, trimmed_dist = self._trim_strategy()(data, current_edges)
        finally:
            self._trim_variable = frozenset()
        if trimmed is data:
            return

        seed_key = self.seed_key(data)
        orig_meta = f.seed_meta.get(data, {})
        if data in f.seed_meta:
            f.seed_meta.pop(data, None)
            f._agg_cache_valid = False  # corpus structure changed
        if data in f.corpus:
            idx = f.corpus.index(data)
            f.corpus[idx] = trimmed
            # Same-length swap: the length safety net cannot see it.
            self._seed_by_key = None
            self._entropy_remove(data)
            self._entropy_add(trimmed)
            # Persist the swap. The in-memory replacement alone lost the seed
            # outright (finding #27): the trimmed bytes were never written, and
            # auto_minimize_corpus() builds its kept-set from f.corpus, so the
            # ORIGINAL file -- whose hash is no longer in that set -- was moved
            # to pruned/ on the next minimize pass. After a resume the corpus
            # held neither. Persistence belongs inside the mutating function,
            # which is the rule this violated.
            #
            # parent=None on purpose: a delta would be encoded against the
            # original, which is being retired in the same breath.
            from fuzzer_tool.adapters.filesystem import save_to_corpus as _save_to_corpus

            _save_to_corpus(trimmed, f.corpus_dir, f.seen_hashes)
            # Retire, not unlink, so any child stored as a delta against the
            # original can still be rehydrated out of pruned/.
            _retire_seed_file(f.corpus_dir, hash_data(data))
            # hash_data(data) deliberately STAYS in seen_hashes. The original
            # was not lost, it was replaced by a smaller input covering the
            # same edges; re-admitting it later would undo the trim on every
            # regeneration.
            f.seed_meta[trimmed] = {
                "fuzz_count": 0,
                "coverage_edges": f._edge_tracker.get_seed_edge_count(seed_key),
                "momentum": 0.0,
                "edge_bitmap": bytearray(0),
                "redqueen_offsets": [],
                "added_at": clock_of(f).time(),
                "lineage_depth": orig_meta.get("lineage_depth", 0) + 1,
            }
            # Directed distance, as admission tags it: the trimmed run's own
            # measurement, else the original's (same trace, same blocks).
            if trimmed_dist is None:
                trimmed_dist = orig_meta.get("avg_distance")
            if trimmed_dist is not None:
                f.seed_meta[trimmed]["avg_distance"] = trimmed_dist
            # The trimmed seed inherits the original's lineage edge so the
            # crash-path chain stays intact across the trim point, with a
            # synthetic ("trim", cut_point) operation appended.
            if f._use_lineage:
                f.seed_meta[trimmed].update(
                    {
                        "parent_key": orig_meta.get("parent_key"),
                        "parent_ops": list(orig_meta.get("parent_ops", [])) + ["trim"],
                        "parent_sites": list(orig_meta.get("parent_sites", [])) + [len(trimmed)],
                        "new_edge_count": orig_meta.get("new_edge_count", 0),
                        "coverage_edges_baseline": orig_meta.get("coverage_edges_baseline", 0),
                    }
                )
            log.debug("Trimmed %d -> %d bytes", len(data), len(trimmed))

    def trim_sparsest(self) -> bool:
        """--trim-sparse: trim the least dense untried seed; True when one ran.

        Edges hit per bit orders the work: a sparse seed carries the most
        bytes the target ignores, so it is trimmed first. One probe exec
        loads its trace, then trim_new_coverage cuts against it. Shares the
        admission trim budget; each seed is tried once.
        """
        f = self.f
        if self._trim_budget() <= 0:
            return False

        seed = self._sparsest_untried()
        if seed is None:
            return False

        idx = f.corpus.index(seed)
        f.seed_meta.setdefault(seed, {})[TRIM_TRIED] = True
        rc, stderr = f._runner.run_target(seed)
        self._trim_execs += 1

        # Timeout or crash on replay: the seed is not trimmable as it stands.
        if rc in (-2, -1) or f._is_crash(rc, stderr):
            return True

        self.trim_new_coverage(seed, seed)
        f.seed_meta.setdefault(f.corpus[idx], {})[TRIM_TRIED] = True
        return True

    def _sparsest_untried(self) -> bytes | None:
        """Tracked, untried, trimmable seed with the fewest edges hit per bit."""
        f = self.f

        seed_edges = f._edge_tracker.seed_edges
        best, best_density = None, math.inf
        for seed in f.corpus:
            if len(seed) <= _TRIM_MIN_LEN or f.seed_meta.get(seed, {}).get(TRIM_TRIED):
                continue

            edges = seed_edges.get(self.seed_key(seed))
            if not edges:
                continue

            # Hash only a would-be winner: crash seeds are few, hashing is not.
            density = edges_per_bit(len(edges), len(seed))
            if density < best_density and self.seed_key(seed) not in f.irreplaceable_hashes:
                best, best_density = seed, density
        return best

    def _trim_strategy(self):
        """The plugin's trim trio when it serves one (AFL++ precedence), else trim_case."""
        plugin = getattr(self.f, "_afl_custom", None)
        if plugin is not None and plugin.has(AflHook.TRIM):
            return self._custom_trim
        return self._trim_walk

    def _custom_trim(self, seed: bytes, base_edges: set[int]) -> tuple[bytes, float | None]:
        """AFL++ custom trim: init_trim -> (trim, run, post_trim)* until done.

        A cut is kept when the trace is unchanged and it is no longer than the
        current input; post_trim returns the next step (< 0 aborts).
        """
        plugin = self.f._afl_custom
        steps = plugin.init_trim(seed)
        data, dist = seed, None
        step = execs = 0

        while 0 <= step < steps and execs < _TRIM_MAX_EXECS:
            cut = plugin.trim()
            if cut is None or len(cut) > len(data) or cut in self.f.seed_meta:
                step = plugin.post_trim(False)
                continue

            execs += 1
            outcome, cut_dist = self._try_cut(cut, seed, base_edges)
            if outcome is _Cut.CRASH:
                break
            kept = outcome is _Cut.KEPT
            if kept:
                data, dist = cut, cut_dist
            step = plugin.post_trim(kept)

        return data, dist

    def _trim_walk(self, seed: bytes, base_edges: set[int]) -> tuple[bytes, float | None]:
        """AFL ``trim_case``: cut chunks len/2 .. len/1024, keep trace-preserving cuts.

        Each round slides from ``pos = chunk``, so byte 0 is never cut; a kept
        cut retries the same ``pos``. Returns the shortest kept input (``seed``
        itself when none) and its run's distance.
        Example: HEAD + 56x + TAIL -> HEADTAIL (the middle goes in 16/8/4 B cuts).
        """
        n = len(seed)
        floor = max(n // _TRIM_END_DIV, _TRIM_MIN_BYTES)
        chunk = n // _TRIM_START_DIV
        data, dist = seed, None
        execs = 0
        budget = self._trim_budget()

        while chunk >= floor:
            pos = chunk
            while pos < len(data) and execs < budget:
                cut = data[:pos] + data[pos + chunk :]

                # Already a seed (e.g. the parent): swapping would clobber its
                # meta with ours, parent_key == own key -> lineage cycle.
                if cut in self.f.seed_meta:
                    pos += chunk
                    continue

                execs += 1
                self._trim_execs += 1
                outcome, cut_dist = self._try_cut(cut, seed, base_edges)
                if outcome is _Cut.CRASH:
                    return data, dist
                if outcome is _Cut.KEPT:
                    data, dist = cut, cut_dist
                    continue
                pos += chunk
            chunk //= 2

        return data, dist

    def _trim_budget(self) -> int:
        """Execs this walk may spend: per-walk cap, then the cumulative share.

        Example: 40 fuzz execs, share 0.25, 6 already spent -> 4.
        """
        share = int(self.f.exec_count * _TRIM_EXEC_SHARE) - self._trim_execs
        return min(_TRIM_MAX_EXECS, share)

    def _try_cut(self, cut: bytes, seed: bytes, base_edges: set[int]) -> tuple[_Cut, float | None]:
        """Run one trim candidate; returns its outcome and, when kept, its distance."""
        f = self.f
        rc, stderr = f._runner.run_target(cut)

        # The trim exec is a real exec: its crash is a crash (AFL++ 5.03c
        # `op:trim`). Checked before the timeout sentinels, as is_crash is.
        if f._is_crash(rc, stderr):
            self._save_trim_crash(cut, rc, stderr)
            return _Cut.CRASH, None

        if rc in (-2, -1):
            return _Cut.CHANGED, None
        dist = f._exec_distance()

        edges = self._edge_snapshot()
        if edges is None:
            return _Cut.CHANGED, None

        # AFL rule: keep the cut only if the trace is unchanged. A changed
        # trace may still be new coverage: admit it beside the original.
        # Variable ids (--cov-retry) are not part of the trace.
        probe = edges - self._trim_variable if self._trim_variable else edges
        if probe != base_edges:
            self._admit_trim_find(cut, seed)
            return _Cut.CHANGED, None

        return _Cut.KEPT, dist

    def _save_trim_crash(self, trimmed: bytes, rc: int, stderr: str) -> None:
        # Same bookkeeping as the seed-replay crash path in Fuzzer.run.
        f = self.f
        f.crash_count += 1
        f.save_crash(trimmed, rc, stderr)
        f._prune_crash_data()

    def _admit_trim_find(self, trimmed: bytes, parent: bytes) -> None:
        # SHM only: the trimmed run's trace is still in the map. Edges are
        # recorded before save_to_corpus, the order fuzz_one admits in.
        f = self.f
        shm = f.shm_cov
        if not shm:
            return

        has_new, edge_ids = shm.is_new_coverage_with_edges()
        has_new, edge_ids = f._confirm_new_coverage(trimmed, shm, has_new, edge_ids)
        if not has_new:
            return

        f._edge_tracker.record_edges(
            self.seed_key(trimmed), edge_ids, hit_counts=f._only_confirmed(shm.get_edge_counts())
        )
        f.save_to_corpus(trimmed, parent=parent)
        log.debug("Trim found new coverage: %d bytes admitted", len(trimmed))

    def _mds_select_optional(
        self, scored: list[tuple[float, bytes]], target_size: int, mandatory_count: int
    ) -> list[bytes]:
        """Value-weighted MDS local search over the optional (non-mandatory)
        seed pool, replacing flat top-K-by-score (see core/mds_local_search.py
        for the geometric framing). Falls back to top-K when there's nothing
        for the Jaccard-signature index to work with.
        """
        from fuzzer_tool.core.mds_local_search import disk_radius, local_search_mds

        budget = target_size - mandatory_count
        if budget <= 0 or not scored:
            return []

        minhash = self.f._edge_tracker._minhash
        score_by_key: dict[str, float] = {}
        seed_by_key: dict[str, bytes] = {}
        for score, seed in scored:
            sk = self.seed_key(seed)
            score_by_key[sk] = score
            seed_by_key[sk] = seed

        if not score_by_key:
            keep = min(budget, len(scored))
            return [s for _, s in scored[:keep]]

        smin, smax = min(score_by_key.values()), max(score_by_key.values())
        radius = {k: disk_radius(s, smin, smax) for k, s in score_by_key.items()}
        result = local_search_mds(
            keys=list(score_by_key),
            weight=score_by_key,
            radius=radius,
            jaccard_fn=minhash.approximate_jaccard,
            c=2,
            max_rounds=4,
        )

        picked = result.selected
        if len(picked) > budget:
            picked = sorted(picked, key=lambda k: score_by_key[k], reverse=True)[:budget]
        elif len(picked) < budget:
            # MDS under-filled the budget (radii left slack unused) -- top
            # off with the highest-scoring seeds not already selected,
            # same as the plain top-K path would for the remaining slots.
            picked_set = set(picked)
            leftover = [k for k in score_by_key if k not in picked_set]
            leftover.sort(key=lambda k: score_by_key[k], reverse=True)
            picked = picked + leftover[: budget - len(picked)]

        return [seed_by_key[k] for k in picked]

    def auto_minimize_corpus(self):
        f = self.f
        # GA feeds f.corpus/f.seed_meta the same as the default path (see
        # save_to_corpus: the `if f.ga:` block runs alongside, not instead
        # of, the corpus.append) -- GALifecycle's own population is a
        # separate list of Individuals keyed on seed bytes/seed_key, not on
        # f.corpus indices or f.seed_meta, so pruning f.corpus never touches
        # it. The old blanket `if f.ga: return` predates that and just
        # silently disabled --minimize-every-execs for every GA run.
        #
        # QEA is different only in standalone mode: save_to_corpus() skips
        # the corpus.append() there (QEA's own population is the sole seed
        # source), so f.corpus stays frozen at the initial seed set and
        # there's nothing live to minimize. Under `--elo all` (or any
        # _use_elo path), QEA's bypass is lifted and f.corpus grows and is
        # read by the corpus-based seed strategies -- same condition
        # save_to_corpus() itself uses to decide whether to append.
        if f.qea and not getattr(f, "_use_elo", False):
            return
        if not f.corpus:
            return

        # seed_key: memoized per corpus seed, same key as hash_data.
        seen: set[str] = set()
        unique: list[bytes] = []
        for seed in f.corpus:
            h = self.seed_key(seed)
            if h not in seen:
                seen.add(h)
                unique.append(seed)
        del seen  # free intermediate seed-hash set

        irreplaceable_seeds, fresh_seeds = self._set_aside(unique)
        stale_ratio = self._stale_ratio(unique)
        target_size = self._base_target(unique, stale_ratio)
        mandatory, target_size = self._cover_mandatory(unique, target_size)

        if self._over_budget(unique, target_size):
            unique = self._select_budget(unique, mandatory, target_size)

        # Save set-cover mandatory seeds to irreplaceable/ so they survive
        # future pruning cycles. Remove the original from seeds/ to avoid
        # duplicates on disk.
        if mandatory and f.corpus_dir:
            self._promote_mandatory(unique, mandatory)

        # Re-add fresh seeds that were set aside before minimization.
        # They haven't been fuzzed yet and need a chance to prove their value.
        if fresh_seeds:
            unique = fresh_seeds + unique

        # Re-add irreplaceable seeds that were set aside before minimization.
        # They are never pruned.
        if irreplaceable_seeds:
            unique = unique + irreplaceable_seeds

        self._prune_lineage(unique, fresh_seeds + irreplaceable_seeds, mandatory)

        self._recover_uncovered(unique, mandatory)

        # Bootstrap percolation post-pass: capture transitive redundancy that
        # single-pass greedy set-cover leaves behind. Disabled by default.
        if getattr(f, "_use_bootstrap", False) and len(unique) > 1:
            unique = self._bootstrap_pass(unique)

        removed = len(f.corpus) - len(unique)
        if removed > 0:
            self._commit_minimize(unique, removed, stale_ratio)

    def _over_budget(self, unique: list[bytes], target_size: int) -> bool:
        """True when *unique* exceeds the seed-count or byte budget."""
        f = self.f
        return len(unique) > target_size or (
            f.max_corpus_bytes > 0 and sum(len(s) for s in unique) > f.max_corpus_bytes
        )

    def _promote_mandatory(self, unique: list[bytes], mandatory: set[int]) -> None:
        """Promote every set-cover mandatory seed in *unique* to irreplaceable/."""
        for seed in unique:
            if id(seed) in mandatory:
                self._promote_seed(seed)

    def _bootstrap_pass(self, unique: list[bytes]) -> list[bytes]:
        """Bootstrap-percolation minimization of *unique* (transitive redundancy)."""
        f = self.f
        from fuzzer_tool.core.percolation import bootstrap_minimize_corpus

        unique, bootstrap_removed = bootstrap_minimize_corpus(
            unique, f._edge_tracker, k=getattr(f, "_bootstrap_k", 1)
        )
        if bootstrap_removed:
            log.info(
                "Bootstrap percolation removed %d seeds (transitive redundancy)",
                len(bootstrap_removed),
            )
        return unique

    def _set_aside(self, unique: list[bytes]) -> tuple[list[bytes], list[bytes]]:
        """Remove never-pruned seeds from *unique*: (irreplaceable, fresh)."""
        f = self.f

        # Irreplaceable seeds (loaded from corpus/seeds/irreplaceable/) are never pruned.
        # Separate them from the unique pool before minimization; re-add after.
        # Fresh seeds (fuzz_count == 0) have never been picked by the seed picker.
        # Exclude them from minimization — we don't know their value yet.
        # One pass, *unique* rewritten in place: a ``unique.remove`` per seed
        # was corpus^2 bytes compares (quadfix).
        hashes = f.irreplaceable_hashes
        seed_meta = f.seed_meta
        irreplaceable_seeds: list[bytes] = []
        fresh_seeds: list[bytes] = []
        rest: list[bytes] = []
        for seed in unique:
            if hashes and self.seed_key(seed) in hashes:
                irreplaceable_seeds.append(seed)
                continue

            meta = seed_meta.get(seed)
            if meta and meta["fuzz_count"] == 0:
                fresh_seeds.append(seed)
                continue

            rest.append(seed)

        unique[:] = rest
        return irreplaceable_seeds, fresh_seeds

    def _stale_ratio(self, unique: list[bytes]) -> float:
        """Fraction of seeds judged stale (heuristic, or Bayesian if higher)."""
        f = self.f
        stale_count = 0
        for seed in unique:
            meta = f.seed_meta.get(seed)
            if meta and meta["fuzz_count"] >= 50 and meta["coverage_edges"] == 0:
                stale_count += 1
        stale_ratio = stale_count / max(len(unique), 1)

        # Bayesian stale probability: P(stale | fuzz_count, 0_discoveries)
        # Uses Beta(1 + 0, 1 + fuzz_count) — the posterior probability that
        # a seed with `fuzz_count` attempts and 0 discoveries has discovery
        # probability below 0.01.
        #
        # Extreme-value asymptotics (docs/learnings/order-statistics-learnings.md):
        # n * min(U1..Un) → Exp(1) as n → ∞. If a seed's discovery probability
        # is the minimum of n independent tries, P(discovery < ε) ≈ 1 - exp(-n*ε).
        # For n = fuzz_count and ε = 0.01, this gives a simpler approximation:
        #   P(stale) ≈ 1 - exp(-fuzz_count * 0.01)
        # which matches the Beta CDF asymptotically and avoids the Beta integral.
        if not (f._use_bayesian and f._seed_quality):
            return stale_ratio

        bayesian_stale_count = 0
        for seed in unique:
            meta = f.seed_meta.get(seed)
            if not meta:
                continue
            fuzz = meta.get("fuzz_count", 0)
            if fuzz < 5:
                continue
            # P(discovery_prob < 0.01 | 0 discoveries in fuzz_count attempts)
            # = Beta.cdf(0.01, alpha=1, beta=1+fuzz_count)
            a, b = 1.0, 1.0 + fuzz
            # Mean of Beta = a/(a+b). If the posterior mean is below 0.01,
            # the seed is likely stale.
            if a / (a + b) < 0.01:
                bayesian_stale_count += 1
        bayesian_stale_ratio = bayesian_stale_count / max(len(unique), 1)
        # Use whichever stale ratio is higher (more conservative)
        return max(stale_ratio, bayesian_stale_ratio)

    def _base_target(self, unique: list[bytes], stale_ratio: float) -> int:
        """Corpus size budget: max_corpus or edge count, shrunk by staleness."""
        f = self.f
        if f.max_corpus > 0:
            target_size = f.max_corpus
        else:
            edges = 0
            if f.shm_cov:
                edges = f.shm_cov.cumulative_edges
            elif f.ptrace_cov:
                edges = f.ptrace_cov.cumulative_edges
            target_size = min(max(edges, 50), 5000)

        if stale_ratio > 0.3:
            if len(unique) > target_size:
                target_size = max(target_size, int(len(unique) * (1.0 - stale_ratio)))
            else:
                target_size = int(len(unique) * (1.0 - stale_ratio))
        return target_size

    def _cover_mandatory(self, unique: list[bytes], target_size: int) -> tuple[set[int], int]:
        """Greedy set-cover ids (by id(seed)) and the target size floored by them."""
        f = self.f
        # Greedy set-cover is O(n²) against the full seed list, so for large
        # corpora we first reduce the search space to one cheap candidate per
        # edge.  That bounds the inner loop by edge count rather than seed
        # count, while still preserving the actual minimal-cover result.
        et = f._edge_tracker
        all_edges = et.cumulative_edges if et and et.cumulative_edges else set()
        mandatory: set[int] = set()
        if all_edges and (et.seed_edges or et.evicted_sole):
            seed_edge_map: dict[int, set[int]] = {}
            for seed in unique:
                sk = self.seed_key(seed)
                # attributed_edges also answers for seeds the tracker evicted:
                # seed_edges alone is the bounded cache and covers only part
                # of the corpus, so a cover over it drops every seed holding
                # an edge the cache no longer remembers.
                s_edges = et.attributed_edges(sk)
                if s_edges:
                    seed_edge_map[id(seed)] = s_edges
            if seed_edge_map:
                mandatory = self._greedy_cover(unique, seed_edge_map)
                target_size = max(target_size, len(mandatory))
        elif all_edges or f.corpus:
            productive = sum(
                1 for seed in unique if f.seed_meta.get(seed, {}).get("coverage_edges", 0) > 0
            )
            if productive > 0:
                target_size = max(target_size, productive)
        return mandatory, target_size

    def _greedy_cover(self, unique: list[bytes], seed_edge_map: dict[int, set[int]]) -> set[int]:
        """Set cover over *seed_edge_map* (core/set_cover.py); returns chosen seed ids."""
        # Terminate against what these seeds can actually cover, not
        # against cumulative_edges. EdgeTracker._maybe_prune drops entries
        # from seed_edges past max_tracked_seeds (1,000 since 3be902df; it was
        # 200, then 200,000 for one commit -- see docs/TODO.md) without
        # removing their edges from cumulative_edges, so all_edges stays a
        # strict superset of anything the loop can reach. The caller passes
        # attributed_edges, which includes the eviction ledger, so the gap is
        # now only edges no corpus seed holds at all. Without that,
        # `covered != all_edges` was permanently
        # true: the loop never converged, always ran to best_gain == 0, and
        # selected every seed holding a unique edge — making `mandatory`,
        # and the target_size floor derived from it, meaningless.
        candidate_ids: set[int] = set(seed_edge_map.keys())
        if len(candidate_ids) > 5000:
            candidate_ids = self._cheap_candidates(unique, seed_edge_map)
        sizes = {id(seed): len(seed) for seed in unique}
        pool = {sid: seed_edge_map[sid] for sid in candidate_ids if sid in seed_edge_map}
        return set(min_cover(pool, sizes))

    def _cheap_candidates(
        self, unique: list[bytes], seed_edge_map: dict[int, set[int]]
    ) -> set[int]:
        """One lowest-cost (exec_us * size) seed id per edge, to bound set-cover."""
        f = self.f
        mean_us = f.mean_exec_time() * 1_000_000
        edge_to_seeds: dict[int, list[tuple[float, int]]] = {}
        for seed in unique:
            sid = id(seed)
            if sid not in seed_edge_map:
                continue
            meta = f.seed_meta.get(seed, {})
            exec_us = seed_exec_us(meta, mean_us)
            input_size = max(1, meta.get("input_size", 1))
            cost = exec_us * input_size
            for edge in seed_edge_map[sid]:
                edge_to_seeds.setdefault(edge, []).append((cost, sid))
        return {min(candidates)[1] for candidates in edge_to_seeds.values()}

    def _select_budget(
        self, unique: list[bytes], mandatory: set[int], target_size: int
    ) -> list[bytes]:
        """Keep mandatory seeds plus the best-scored optional ones within budget."""
        f = self.f
        # Split into mandatory (set-cover essential) and optional.
        mandatory_seeds = [s for s in unique if id(s) in mandatory]
        optional = [s for s in unique if id(s) not in mandatory]
        scored = [(self._minimize_score(seed), seed) for seed in optional]
        scored.sort(key=lambda x: x[0], reverse=True)
        if f.max_corpus_bytes > 0:
            # Knapsack: sort optional seeds by value/weight density
            # (value = coverage score, weight = seed byte size).
            # Greedy density-ordering is a well-known 2-approximation
            # for 0/1 knapsack.
            scored.sort(
                key=lambda x: x[0] / max(len(x[1]), 1),
                reverse=True,
            )
            selected = []
            total_bytes = sum(len(s) for s in mandatory_seeds)
            for _score, seed in scored:
                seed_bytes = len(seed)
                if total_bytes + seed_bytes <= f.max_corpus_bytes:
                    selected.append(seed)
                    total_bytes += seed_bytes
            return mandatory_seeds + selected
        if getattr(f, "_use_mds_select", False) and f._edge_tracker is not None:
            return mandatory_seeds + self._mds_select_optional(
                scored, target_size, len(mandatory_seeds)
            )
        if getattr(f, "_use_minimax_select", False):
            return mandatory_seeds + self._minimax_select_optional(
                scored, target_size - len(mandatory_seeds), mandatory_seeds
            )
        if getattr(f, "_use_inverse_lottery_select", False):
            return mandatory_seeds + self._inverse_lottery_select_optional(
                scored, target_size - len(mandatory_seeds)
            )
        # Count-budget: keep top-K by score (original behavior)
        budget = target_size - len(mandatory_seeds)
        keep = min(budget, len(scored))
        return mandatory_seeds + [s for _, s in scored[:keep]]

    def _inverse_lottery_select_optional(
        self, scored: list[tuple[float, bytes]], budget: int
    ) -> list[bytes]:
        """Keep *budget* optional seeds; evict the rest by inverse lottery.

        Victims are drawn with P ~ 1 / keep-score (core/inverse_lottery.py), so
        the lowest scores go first on average but a low-scoring seed can
        survive and a high-scoring one can, rarely, be culled. Survivors keep
        their score order. A non-positive budget evicts every optional seed.
        """
        budget = max(0, budget)
        victims = set(
            inverse_lottery_victims(
                [score for score, _ in scored], len(scored) - budget, self.f._rng
            )
        )
        return [seed for i, (_, seed) in enumerate(scored) if i not in victims]

    def _minimax_select_optional(
        self, scored: list[tuple[float, bytes]], budget: int, kept: list[bytes]
    ) -> list[bytes]:
        """Robust backups first, then top-K by score for the slots left."""
        ranked = [s for _, s in scored]
        picked = self.minimax_robust_admission(ranked, budget, kept)

        # Robustness stops once no seed lowers the worst single-seed loss;
        # the rest of the budget goes to the plain top-K order.
        taken = {id(s) for s in picked}
        rest = [s for s in ranked if id(s) not in taken]
        return picked + rest[: max(0, budget - len(picked))]

    def _minimize_score(self, seed: bytes) -> float:
        """Keep-score of an optional seed: edge score x Wasserstein x PPMD x QP."""
        f = self.f
        seed_key = self.seed_key(seed)
        meta = f.seed_meta.get(seed)
        fuzz = meta["fuzz_count"] if meta else 0
        discovered = meta["coverage_edges"] if meta else 0

        edge_score = self._edge_score(seed_key, fuzz, discovered)
        wasserstein_weight = f._edge_tracker.compute_wasserstein_weight(seed_key)

        # PPMD novelty: incompressible seeds are more diverse
        ppmd_bonus = 1.0
        if getattr(f, "_ppmd", None) and f._ppmd.enabled:
            ppmd_bonus = 1.0 + f._ppmd.compute_seed_novelty(seed) * 0.5

        # Quasiperiodicity novelty: seeds with no short internal
        # cover are structurally more diverse (see
        # core/quasiperiodicity.py) -- same shape as the PPMD bonus,
        # a different and independent redundancy signal.
        qp_bonus = 1.0
        if getattr(f, "_qp", None) and f._qp.enabled:
            qp_bonus = 1.0 + f._qp.compute_seed_novelty(seed) * 0.5

        return edge_score * wasserstein_weight * ppmd_bonus * qp_bonus

    def _edge_score(self, seed_key: str, fuzz: int, discovered: int) -> float:
        """Coverage score; Bayesian posterior mean when the seed has one."""
        f = self.f
        # Bayesian seed score: use the posterior mean from
        # BayesianSeedQuality when available.
        if f._use_bayesian and f._seed_quality and seed_key in f._seed_quality._alpha:
            mean = f._seed_quality.posterior_mean(seed_key)
            # Scale posterior mean to a useful range for scoring:
            # posterior mean ~ [0,1]. Multiply by discovered * 10
            # to get a score on a comparable scale to the heuristic.
            return mean * 10.0 + (discovered * 5.0 if discovered > 0 else 0.0)
        edge_score = discovered * 10
        if fuzz > 0 and discovered == 0:
            edge_score *= max(0.01, 1.0 / (1.0 + fuzz * 0.01))
        else:
            edge_score += 1.0 / max(fuzz, 1)
        return edge_score

    def _promote_seed(self, seed: bytes) -> None:
        """Move *seed* to irreplaceable/ and drop its seeds/ copy (no-op if already there)."""
        f = self.f
        from fuzzer_tool.adapters.filesystem import hash_data

        h = hash_data(seed)
        if h in f.irreplaceable_hashes:
            return
        save_irreplaceable(
            seed,
            f.corpus_dir,
            f.seen_hashes,
            f.irreplaceable_hashes,
        )
        # Remove the original from seeds/ to avoid duplicate
        seeds_sub = f.corpus_dir / "seeds" / h[:2] / f"id_{h}"
        if seeds_sub.exists():
            seeds_sub.unlink()

    def _prune_lineage(self, unique: list[bytes], kept: list[bytes], mandatory: set[int]) -> None:
        """Drop unproductive lineage subtrees from *unique*; reset the credit clock.

        A dropped seed whose subtree contributed < 1.0 structural edge-weight
        and gained no coverage since the last minimize is an unproductive
        branch — drop the whole subtree instead of just the low-scoring seed.
        Mandatory/fresh/irreplaceable (*kept*) seeds are protected. No-op
        without --lineage.
        """
        f = self.f
        if not (f._use_lineage and getattr(f, "_lineage", None) is not None):
            return

        key_to_seed = {self.seed_key(s): s for s in f.corpus}
        kept_keys = {self.seed_key(s) for s in unique}
        protected = {id(s) for s in kept}
        if mandatory:
            protected |= {id(s) for s in unique if id(s) in mandatory}

        _coverage_fn = self._coverage_reader(key_to_seed)

        # subtree_weight is a volume: a wide branch of one-edge children
        # clears the < 1.0 gate that a narrow branch of high-yield
        # children fails, so pruning was biased toward keeping the
        # spray. pagerank_credit divides each child's contribution by
        # its sibling count, which ranks branches by yield per mutation;
        # requiring both keeps a branch alive if either measure rates it.
        credit = f._lineage.pagerank_credit()
        credit_floor = self._credit_floor(credit)

        subtree_drops: set[str] = set()
        # Membership in *unique* is tested per subtree member; a list scan
        # there made pruning corpus x subtree. *unique* holds distinct seeds
        # (deduplicated by content key), so a set gives the same answers,
        # and dropping in one pass after the loop keeps the survivors' order.
        live: set[bytes] | None = None
        dropped: set[bytes] = set()
        for seed in f.corpus:
            sk = self.seed_key(seed)
            if sk in kept_keys or sk in subtree_drops:
                continue
            if (
                f._lineage.recent_credit(sk, _coverage_fn) == 0.0
                and f._lineage.subtree_weight(sk) < 1.0
                and credit.get(sk, 0.0) < credit_floor
            ):
                if live is None:
                    live = set(unique)
                self._drop_subtree(sk, live, dropped, key_to_seed, protected, subtree_drops)
        if dropped:
            unique[:] = [s for s in unique if s not in dropped]
        self._reset_credit_clock()

    @staticmethod
    def _credit_floor(credit: dict[str, float]) -> float:
        """1/n over nodes holding positive PageRank credit; 0.0 when none do.

        A share below 1/n of the distributed credit is below what an average
        productive node holds.
        """
        n_credited = sum(1 for v in credit.values() if v > 0.0)
        return (1.0 / n_credited) if n_credited else 0.0

    def _reset_credit_clock(self) -> None:
        """Record current coverage per seed so the next minimize measures the delta."""
        f = self.f
        for seed in f.corpus:
            meta = f.seed_meta.get(seed)
            if meta is not None:
                meta["coverage_edges_baseline"] = meta.get("coverage_edges", 0)

    def _coverage_reader(self, key_to_seed: dict):
        """Seed key -> (coverage_edges, coverage_edges_baseline); (0, 0) if unknown."""
        f = self.f

        def _coverage_fn(k: str) -> tuple[int, int]:
            seed = key_to_seed.get(k)
            if seed is None:
                return (0, 0)
            meta = f.seed_meta.get(seed, {})
            return (
                meta.get("coverage_edges", 0),
                meta.get("coverage_edges_baseline", 0),
            )

        return _coverage_fn

    def _drop_subtree(
        self,
        sk: str,
        live: set[bytes],
        dropped: set[bytes],
        key_to_seed: dict,
        protected: set[int],
        subtree_drops: set[str],
    ) -> None:
        """Move every unprotected seed of *sk*'s lineage subtree from *live* to *dropped*."""
        for k in self.f._lineage.subtree_keys(sk):
            s = key_to_seed.get(k)
            if s is not None and id(s) not in protected and s in live:
                live.discard(s)
                dropped.add(s)
            subtree_drops.add(k)

    def _recover_uncovered(self, unique: list[bytes], mandatory: set[int]) -> None:
        """Re-add seeds whose unique edges were dropped by scoring or lineage pruning."""
        f = self.f
        et = f._edge_tracker
        if not (et and et.cumulative_edges and unique):
            return

        kept_coverage: set[int] = set()
        for seed in unique:
            sk = self.seed_key(seed)
            kept_coverage.update(et.attributed_edges(sk))
        uncovered = et.cumulative_edges - kept_coverage
        if not uncovered:
            return

        recovered_count = 0
        recovered_edges: set[int] = set()
        # Set beside the list: a list scan per corpus seed was corpus^2.
        in_unique = set(unique)
        for seed in f.corpus:
            if seed in in_unique:
                continue
            sk = self.seed_key(seed)
            seed_edges = et.attributed_edges(sk)
            hit = seed_edges & uncovered
            if not hit:
                continue
            unique.append(seed)
            in_unique.add(seed)
            mandatory.add(id(seed))
            recovered_edges |= hit
            if f.corpus_dir:
                self._promote_seed(seed)
            # Mark seed as recovered so mutations are not skipped from it
            if getattr(f, "cuckoo_seed_filter", None) is not None:
                h = self.seed_key(seed)
                f._cuckoo_recovered.add(h)
            recovered_count += 1
        if recovered_count:
            log.warning(
                "Recovered %d seeds to cover %d uncovered edges after minimization",
                recovered_count,
                len(uncovered),
            )

        # Edges no corpus seed can answer for: attribution was lost before the
        # cover ran (a seed evicted while the tracker had no entry for it, or a
        # snapshot written before the ledger existed). Nothing here can recover
        # them, so say so instead of letting the drop pass as a clean minimize.
        still = uncovered - recovered_edges
        if still:
            log.warning(
                "Minimization left %d/%d edges with no known holder in the corpus",
                len(still),
                len(et.cumulative_edges),
            )

    def _commit_minimize(self, unique: list[bytes], removed: int, stale_ratio: float) -> None:
        """Move pruned files to pruned/ and swap f.corpus/f.seed_meta to *unique*."""
        f = self.f

        kept_set = {self.seed_key(s) for s in unique}
        self._prune_files(kept_set)
        del kept_set  # free kept hashes after file pruning

        # Add pruned seeds to the cuckoo seed filter if enabled
        if getattr(f, "cuckoo_seed_filter", None) is not None:
            kept_seeds = set(unique)  # a list scan per corpus seed was corpus^2
            for seed in f.corpus:
                if seed not in kept_seeds:
                    h = self.seed_key(seed)
                    f.cuckoo_seed_filter.add(h)
                    # Discard recovered exemption so re-pruned seeds are filtered again
                    f._cuckoo_recovered.discard(h)

        f.corpus = unique
        self._seed_by_key = None
        if f._edge_tracker is not None:
            # Seeds a cover dropped can never be picked again, so their ledger
            # entries answer for nothing; only keep what the corpus still holds.
            f._edge_tracker.forget_evicted(self.seed_key(seed) for seed in unique)
        self.rebuild_entropy()
        new_meta = {}
        for seed in unique:
            if seed in f.seed_meta:
                new_meta[seed] = f.seed_meta[seed]
        f.seed_meta = new_meta
        f._agg_cache_valid = False
        f._weight_cache = None
        f._cached_weights = {}
        f._overlap_density_cache = {}
        f._last_minimize_exec = f.exec_count
        f._pruned_count += removed
        f._corpus_flux.record_eviction(removed)
        log.info(
            "Auto-minimized corpus: %d -> %d seeds -> pruned/ (stale_ratio=%.1f)",
            len(f.corpus) + removed,
            len(f.corpus),
            stale_ratio,
        )

    def _prune_files(self, kept_set: set[str]) -> None:
        """Move seed and delta files whose hash is not in *kept_set* under pruned/."""
        f = self.f
        seeds_dir = f.corpus_dir / "seeds"
        deltas_dir = f.corpus_dir / "deltas"
        # Prune full seeds — seeds are stored in two-digit hash
        # subdirectories (seeds/ab/id_abc...), so walk recursively.
        for fh in _live_seed_files(seeds_dir):
            h = fh.name[3:]
            if h in kept_set:
                continue
            # None: seeds/, pruned/ or the shard is a symlink out of the corpus.
            sub = safe_subdir(f.corpus_dir, "seeds", "pruned", h[:2])
            if sub is not None:
                shutil.move(str(fh), str(sub / fh.name))
        # Zip-resident seeds: a member cannot move, so tombstone it.
        store = seed_zip.lookup(f.corpus_dir)
        for h in store.main_hashes() - kept_set if store is not None else ():
            store.retire(h)
        # Prune delta files
        if not deltas_dir.exists():
            return
        for fh in deltas_dir.iterdir():
            if not fh.is_file():
                continue
            if not (fh.suffix == ".json" and fh.name.startswith("delta_")):
                continue
            h = fh.name[6:-5]
            if h in kept_set:
                continue
            sub = safe_subdir(f.corpus_dir, "deltas", "pruned", h[:2])
            if sub is not None:
                shutil.move(str(fh), str(sub / fh.name))

    def minimax_robust_admission(
        self,
        candidate_seeds: list[bytes],
        budget: int | None = None,
        kept: list[bytes] | None = None,
    ) -> list[bytes]:
        """Pick up to *budget* candidates that minimize the max single-seed loss.

        *kept* seeds (set-cover mandatory) count toward robustness but are
        never returned: a candidate is worth a slot when it backs up the
        kept seed whose removal would lose the most edges.

        Args:
            candidate_seeds: Optional seeds to consider.
            budget: Maximum number of candidates to admit (default: all).
            kept: Seeds already kept (default: none).

        Returns:
            Admitted candidates, in selection order.
        """
        budget = len(candidate_seeds) if budget is None else budget
        kept = kept or []
        et = self.f._edge_tracker
        if budget <= 0 or not candidate_seeds or et is None:
            return []

        seed_edges: dict[str, set[int]] = {}
        key_to_seed: dict[str, bytes] = {}
        for seed in candidate_seeds + kept:
            sk = self.seed_key(seed)
            edges = et.seed_edges.get(sk)
            if edges:
                seed_edges[sk] = edges
                key_to_seed[sk] = seed

        kept_keys = [self.seed_key(s) for s in kept]
        rd = RateDistortionCorpus()
        picked = rd.minimax_robust_corpus_admission(seed_edges, budget, kept_keys)
        return [key_to_seed[k] for k in picked]

    def deprioritize_near_duplicates(self):
        f = self.f
        # Short-circuit: if Poisson-disk admission is active and hasn't seen
        # enough redundant admissions, skip the expensive O(N) scan entirely.
        # This turns the periodic scan into an amortized O(1) check.
        if getattr(f, "_use_poisson_disk_admission", False):
            if f._redundant_admission_count < 50:
                return
            f._redundant_admission_count = 0  # reset after scan

        if len(f.corpus) < 10:
            return

        near_dupes = f._edge_tracker.find_near_duplicate_seeds(max_hamming=0.05)
        if not near_dupes:
            return

        to_remove: set[bytes] = set()
        for key_a, key_b, _hdist in near_dupes:
            seed_a, seed_b = self._find_pair(key_a, key_b)
            if not seed_a or not seed_b:
                continue
            if seed_a in to_remove or seed_b in to_remove:
                continue

            meta_a = f.seed_meta.get(seed_a, {})
            meta_b = f.seed_meta.get(seed_b, {})
            edges_a = meta_a.get("coverage_edges", 0)
            edges_b = meta_b.get("coverage_edges", 0)

            if edges_a <= edges_b:
                to_remove.add(seed_a)
            else:
                to_remove.add(seed_b)

        if to_remove:
            self._evict_dupes(to_remove)

    def _find_pair(self, key_a: str, key_b: str) -> tuple[bytes | None, bytes | None]:
        """Corpus seeds whose keys are *key_a* / *key_b* (None when absent)."""
        seed_a = None
        seed_b = None
        for s in self.f.corpus:
            if self.seed_key(s) == key_a:
                seed_a = s
            elif self.seed_key(s) == key_b:
                seed_b = s
            if seed_a and seed_b:
                break
        return seed_a, seed_b

    def _evict_dupes(self, to_remove: set[bytes]) -> None:
        """Drop *to_remove* from corpus/meta/entropy and invalidate weight caches."""
        f = self.f
        f.corpus = [s for s in f.corpus if s not in to_remove]
        self._seed_by_key = None
        for s in to_remove:
            f.seed_meta.pop(s, None)
            self._entropy_remove(s)
        f._agg_cache_valid = False
        f._weight_cache = None
        f._cached_weights = {}
        f._overlap_density_cache = {}
        f._corpus_flux.record_eviction(len(to_remove))
        log.info(
            "Deprioritized %d near-duplicate seeds (Hamming <= 0.05 on edge bitmaps)",
            len(to_remove),
        )
