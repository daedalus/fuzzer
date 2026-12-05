"""Filesystem operations for corpus and crash management.

Supports delta-encoded corpus storage with periodic full snapshots:
- Mutations are typically small edits to a parent, so storing
  (parent_hash, patch) instead of full bytes saves disk and preserves
  lineage. Falls back to full storage when diff > 25% of input.
- Every SNAPSHOT_INTERVAL generations, writes a full snapshot instead
  of a delta. This caps worst-case reconstruction cost (like git's
  loose/packed object split) and prevents unbounded chain depth.
"""

import hashlib
import json
import logging
import os
import re
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from fuzzer_tool.adapters import seed_tar, seed_zip
from fuzzer_tool.adapters.libc_symbols import libc_symbol
from fuzzer_tool.adapters.process import signal_number
from fuzzer_tool.adapters.seed_zip import SeedTree
from fuzzer_tool.core.byte_entropy import CumulativeByteEntropy
from fuzzer_tool.core.crash_metadata import CrashMetadata
from fuzzer_tool.core.crash_symbols import sidecar_pcs
from fuzzer_tool.core.glibc_version import chunksize_from_region
from fuzzer_tool.core.hashing import key16
from fuzzer_tool.core.ltl import violation_signature
from fuzzer_tool.core.sanitizer import (
    SanitizerReport,
    glibc_severity,
    is_runtime_module,
    signal_exploitability,
)
from fuzzer_tool.core.similarity import crash_signature_similarity

SNAPSHOT_INTERVAL = 20

log = logging.getLogger(__name__)

# A seed key: key16() output. Anything else (e.g. "xx/../../x" from a delta
# or crash sidecar) would join into a path outside the corpus.
_SEED_HASH = re.compile(r"[0-9a-f]{16}")

# Characters kept in a filename built from target output (sanitizer
# signatures): "ubsan:x@../a.c:3:5" -> "ubsan:x@.._a.c:3:5".
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._@:+-]")


def safe_component(text: str) -> str:
    """*text* as one path component: no separators, never empty, ``.`` or ``..``."""
    name = _UNSAFE_NAME.sub("_", text)
    return name if name.strip(".") else "_"


def is_regular(path: Path) -> bool:
    """A regular file reached without a symlink: safe to copy out of a foreign dir."""
    return path.is_file() and not path.is_symlink()


def safe_subdir(root: Path, *parts: str) -> Path | None:
    """``root/parts`` created dir by dir; None if a component is a symlink.

    Prune targets (``seeds/pruned/<hh>``) live in a corpus that may come from
    elsewhere: a symlinked ``pruned`` would move seeds out of it.
    """
    cur = Path(root)
    for part in Path(*parts).parts:
        cur = cur / part
        if cur.is_symlink():
            log.warning("refusing symlinked corpus dir %s", cur)
            return None
        cur.mkdir(exist_ok=True)
    return cur


# Crash-sidecar artifacts are read-only on disk so a stray cleanup pass or
# corpus-minimizer sweep can't silently overwrite a discovered reproducer.
# The reproducer shell script keeps 0o755 so the user can run it directly.
_READONLY_FILE_MODE = 0o444
_REPRODUCER_MODE = 0o755
_READONLY_MODE = 0o444  # crash artifacts, see _chmod

# ── Memory bounds ────────────────────────────────────────────────────
SEEN_HASHES_MAX = 200_000  # max unique seed hashes retained


def _bound_seen_hashes(seen_hashes: set[str]) -> None:
    """Keep ``seen_hashes`` from growing without bound, without forgetting
    everything at once.

    The set is the only dedup authority for the save paths below. Wiping
    it entirely (the previous behaviour) re-admitted every previously-known
    hash on its next appearance, not a bounded fraction of them. See P1-3.

    Evicting only half keeps the memory bound (the set never exceeds
    ``SEEN_HASHES_MAX``) while leaving the retained half correctly
    deduplicated — only the evicted half is exposed to the one-time
    re-admission on its next appearance, not the whole set. ``set.pop()``
    has no notion of insertion order to prefer, so which half survives is
    arbitrary; that is unavoidable without tracking recency separately, and
    unrelated to why this bounds the damage.
    """
    if len(seen_hashes) > SEEN_HASHES_MAX:
        target = SEEN_HASHES_MAX // 2
        while len(seen_hashes) > target:
            seen_hashes.pop()


_NP_DELTA_MIN = 192  # compute_delta: numpy wins from ~140 B (bench in DEEP_DIVE)


def compute_delta(parent: bytes, child: bytes) -> list[list[int]] | None:
    """Compute a compact byte-level diff between parent and child.

    Returns a list of [offset, new_byte] pairs for bytes that differ,
    or None if the diff isn't worth storing (> 25% of child size, or
    different lengths).

    The delta format is deliberately simple: just positions and new values.
    Parent bytes at those positions are overwritten; everything else is
    inherited. This is cheaper than a full diff algorithm and works well
    for fuzzer mutations (bit flips, byte replacements, small insertions
    that happen to preserve length).
    """
    if len(parent) != len(child):
        return None

    # numpy past the crossover (~140 B measured); the loop is faster below it.
    if len(child) >= _NP_DELTA_MIN:
        a = np.frombuffer(parent, np.uint8)
        b = np.frombuffer(child, np.uint8)
        idx = np.flatnonzero(a != b)
        if len(idx) > len(child) // 4:
            return None
        return np.column_stack((idx, b[idx])).tolist()

    diff = []
    for i in range(len(parent)):
        if parent[i] != child[i]:
            diff.append([i, child[i]])

    # Not worth delta-encoding if diff covers > 25% of the input
    if len(diff) > len(child) // 4:
        return None

    return diff


def apply_delta(parent: bytes, diff: list[list[int]]) -> bytes:
    """Reconstruct child bytes from parent and delta.

    Args:
        parent: Full parent input bytes.
        diff: List of [offset, new_byte] pairs from compute_delta.

    Returns:
        Reconstructed child bytes.
    """
    child = bytearray(parent)
    for offset, new_byte in diff:
        child[offset] = new_byte
    return bytes(child)


def compute_delta_v2(parent: bytes, child: bytes) -> list[list] | None:
    """Compute a delta that handles length-changing mutations.

    Uses Levenshtein alignment to produce an edit script:
      [0, offset, byte]  -- substitution at offset
      [1, offset, byte]  -- insert byte before offset
      [2, offset, 0]     -- delete byte at offset

    Falls back to None if the edit script is > 25% of child size.
    This extends delta-encoding to splice, block_insert, block_delete,
    and any havoc chain that changes length.

    Args:
        parent: Original bytes.
        child: Mutated bytes.

    Returns:
        Edit script as list of [op, offset, byte_or_0], or None.
    """
    from fuzzer_tool.core.similarity import levenshtein_align

    # Edit distance >= length gap: past the cutoff below, skip the O(n*m) align.
    if parent and abs(len(parent) - len(child)) > len(child) // 2:
        return None

    script = levenshtein_align(parent, child)

    # Count non-match ops
    ops = [(op, pos, data) for op, pos, data in script if op != "match"]

    # Not worth delta-encoding if edits cover > 50% of child size.
    # v2 handles length-changing mutations which tend to have fewer edit ops
    # than the positional diff, so we use a more generous threshold.
    # Empty parent always gets delta-encoded (pure insertion).
    if parent and len(ops) > len(child) // 2:
        return None

    # Convert to compact format
    result = []
    for op, pos, data in ops:
        if op == "replace":
            result.append([0, pos, data[0]])
        elif op == "insert":
            result.append([1, pos, data[0]])
        elif op == "delete":
            result.append([2, pos, 0])

    return result


def apply_delta_v2(parent: bytes, diff: list[list]) -> bytes:
    """Reconstruct child from parent using v2 edit script.

    Args:
        parent: Full parent input bytes.
        diff: Edit script from compute_delta_v2.

    Returns:
        Reconstructed child bytes.
    """
    result = bytearray(parent)
    # Process in reverse order to keep offsets valid
    for op, offset, byte_val in reversed(diff):
        if op == 0:  # substitute
            if offset < len(result):
                result[offset] = byte_val
        elif op == 1:  # insert
            result[offset:offset] = bytes([byte_val])
        elif op == 2 and offset < len(result):  # delete
            del result[offset]
    return bytes(result)


# ── Canonical corpus layout ──────────────────────────────────────────
# save_to_corpus() writes full snapshots under seeds/<hh>/ and delta records
# under deltas/ — deltas is a *sibling* of seeds, not a child of it. Pruned
# entries are retained on disk for rehydration but are deliberately not loaded
# back into the live corpus.
#
# Full seeds are two-digit-sharded on both the write and read side. Delta
# records are NOT: save_to_corpus writes them flat as deltas/delta_<h>.json,
# while this module's reader historically looked only under deltas/<hh>/.
# Nothing round-tripped, so every delta was unrecoverable by hash. The reader
# now accepts both spellings -- see _delta_candidates.
_CORPUS_FULL_ROOTS = ("seeds",)  # recursively scanned; pruned/ skipped inside
_CORPUS_DELTA_ROOTS = ("deltas", "seeds")  # seeds/ kept for legacy layouts
_REHYDRATE_FULL_ROOTS = (
    "seeds",
    "seeds/pruned",
    "pruned/seeds",  # where `fuzzer-tool minimize` prunes a sharded corpus
    "seeds/irreplaceable",
    "seeds/crashing",
    "seeds/timeouts",
)
_REHYDRATE_DELTA_ROOTS = (
    "deltas",
    "deltas/pruned",
    "pruned/deltas",  # where `fuzzer-tool minimize` prunes a delta record
)

# Subtrees under seeds/ that carry a meaning beyond "a corpus entry", and so
# are opted into rather than scanned by default.
_SEED_SUBTREES = ("pruned", "crashing", "irreplaceable", "timeouts")

# Sidecars that share the corpus directory with seeds. Any consumer that
# lists the directory instead of walking seeds/ picks these up INSTEAD of
# the seeds -- state.pkl.gz is the only top-level regular file a live corpus
# dir holds, so a flat scan yields exactly the wrong thing and yields it
# silently. That defect was found in three separate modules (minimize,
# root_cause, and the since-retired parallel worker sync); discover_seed_files
# is the single place the layout is encoded, so a fourth consumer cannot
# reinvent it. The count stands even though one of the three is gone -- three
# independent rediscoveries is the evidence this walk needs one owner.
_SEED_SKIP_SUFFIXES = (".txt", ".log", ".json", ".gz", ".tmp")

# Seed archives beside seeds/: never seeds themselves in a flat corpus.
_SEED_ARCHIVES = frozenset((seed_zip.ZIP_NAME, seed_tar.TAR_NAME))


def discover_seed_files(
    corpus_dir: str | Path,
    include_pruned: bool = False,
    include_crashing: bool = False,
    include_irreplaceable: bool = True,
) -> list[Path]:
    """List full seed files under the canonical sharded layout.

    ``save_to_corpus`` writes ``seeds/<hh>/id_<hash>``. A caller that lists
    *corpus_dir* itself sees no seeds at all and picks up the sidecar files
    instead; accepting a directory that is ITSELF a seeds root keeps a
    directory of loose files working, which is what ``--corpus-dir`` pointed
    at a scratch folder means.

    Delta records are deliberately not returned: a delta names a parent hash
    and is not self-contained. Use :func:`rehydrate_by_hash` for those.

    Args:
        corpus_dir: Corpus directory, or a bare directory of seed files.
        include_pruned: Include ``seeds/pruned/``. Off by default — those
            entries were deliberately dropped from the live corpus.
        include_crashing: Include ``seeds/crashing/``. Off by default —
            these are known to crash the target.
        include_irreplaceable: Include ``seeds/irreplaceable/``. On by
            default: they are ordinary corpus entries that are merely
            exempt from pruning.

    Returns:
        Sorted list of seed file paths.
    """
    corpus_path = Path(corpus_dir)
    if not corpus_path.is_dir():
        return []

    excluded = set(_SEED_SUBTREES)
    if include_pruned:
        excluded.discard("pruned")
    if include_crashing:
        excluded.discard("crashing")
    if include_irreplaceable:
        excluded.discard("irreplaceable")

    seeds = corpus_path / "seeds"
    root = seeds if seeds.is_dir() else corpus_path

    # Archives sit beside seeds/: only a flat walk can reach them.
    flat = root == corpus_path

    def _usable(f: Path) -> bool:
        return (
            f.is_file()
            and not f.is_symlink()
            and f.suffix not in _SEED_SKIP_SUFFIXES
            and not (flat and f.name in _SEED_ARCHIVES and f.parent == corpus_path)
            and not (excluded & set(f.parts))
        )

    return sorted(f for f in root.rglob("*") if _usable(f))


def _delta_candidates(corpus_dir: Path, h: str):
    """Yield every on-disk spelling a delta record for *h* may take.

    Flat first, because that is what save_to_corpus actually writes and so is
    the overwhelmingly common case; the sharded form is checked second for
    corpora written by a version that sharded deltas. Accepting both is
    deliberate: it needs no migration and keeps old and new corpora readable
    by the same code. If the layout is ever normalized, delete the loser here
    and in save_to_corpus together.
    """
    for base in _REHYDRATE_DELTA_ROOTS:
        yield corpus_dir / base / f"delta_{h}.json"
        yield corpus_dir / base / h[:2] / f"delta_{h}.json"


def rehydrate_by_hash(h: str, corpus_dir: Path, _depth: int = 0) -> bytes | None:
    """Reconstruct seed bytes for a 16-hex content hash from disk.

    Checks full seed files (``seeds/``, ``seeds/pruned/``,
    ``seeds/irreplaceable/``) and delta records (``deltas/``,
    ``deltas/pruned/``), reconstructing delta chains recursively via
    ``apply_delta`` / ``apply_delta_v2``. Returns None when the hash is
    not present anywhere (or the delta chain is unresolvable/cyclic).

    Delta records are accepted both flat (``deltas/delta_<h>.json``, what
    save_to_corpus writes) and sharded (``deltas/<hh>/delta_<h>.json``).
    """
    if _depth > SNAPSHOT_INTERVAL + 2 or not _SEED_HASH.fullmatch(h):
        return None
    corpus_dir = Path(corpus_dir)
    for base in _REHYDRATE_FULL_ROOTS:
        full = corpus_dir / base / h[:2] / f"id_{h}"
        if full.is_file():
            return full.read_bytes()
    zipped = _zip_get(corpus_dir, h)
    if zipped is not None:
        return zipped
    for delta_file in _delta_candidates(corpus_dir, h):
        if not delta_file.is_file():
            continue
        try:
            rec = json.loads(delta_file.read_text())
            parent = rehydrate_by_hash(str(rec.get("parent", "")), corpus_dir, _depth + 1)
            diff = rec.get("diff")
            if parent is None or not isinstance(diff, list):
                continue
            data = _apply_rec(parent, diff, rec.get("v"))
            # A record that rebuilds to other bytes is corrupt: never hand it out as *h*.
            if hash_data(data) == h:
                return data
            log.warning("skipping delta %r: rebuilt bytes do not match its name", delta_file.name)
        except _BAD_DELTA as exc:
            log.warning("skipping corrupt delta %r: %s", delta_file.name, exc)
    return None


def _apply_rec(parent: bytes, diff: list, version: object) -> bytes:
    """Apply a v1 / v2 delta record's diff to *parent*."""
    if version == 2:
        return apply_delta_v2(parent, diff)
    return apply_delta(parent, diff)


def _zip_get(corpus_dir: Path, h: str) -> bytes | None:
    """*h* from seeds.zip under --zip-seed-corpus; content must match the name."""
    store = seed_zip.lookup(corpus_dir)
    if store is None:
        return None
    data = store.get(h)
    if data is None or hash_data(data) != h:
        return None
    return data


def hash_data(data: bytes) -> str:
    """Compute the persisted dedup key (16-hex XXH64, see core/hashing.py).

    For crash filenames where collision resistance matters, use hash_data_crypto().

    Args:
        data: Raw bytes to hash.

    Returns:
        16-character hex digest.
    """
    return key16(data)


def hash_data_crypto(data: bytes) -> str:
    """Compute SHA-256 hash for crash filenames (collision-resistant).

    Used where cryptographic hash properties matter (crash filenames,
    reproducibility). For corpus dedup, use hash_data() instead.
    """
    return hashlib.sha256(data).hexdigest()[:16]


def _is_full_seed(f: Path, base_real: Path) -> bool:
    """False for non-files, symlinks, entries escaping *base_real*, deltas."""
    if not f.is_file():
        return False
    # is_symlink catches a symlinked file; the resolve comparison also
    # catches a file reached through a symlinked *parent*. Both are
    # needed -- neither subsumes the other.
    if f.is_symlink():
        return False
    try:
        if f.resolve().parent != base_real:
            return False
    except OSError:
        return False
    return not (f.suffix == ".json" and f.name.startswith("delta_"))


def _read_full_file(f: Path, base_real: Path) -> tuple[str, bytes] | None:
    """Read one full corpus file, renaming it to ``id_{hash}``.

    Returns None for non-files, symlinks, entries escaping *base_real*, and
    delta records (loaded separately).
    """
    if not _is_full_seed(f, base_real):
        return None

    data = f.read_bytes()
    h = hash_data(data)

    # Normalize filename to id_{hash} so pruning can find it.
    expected = f"id_{h}"
    if f.name != expected and not f.name.startswith(expected + _SLOT_SEP):
        dest = free_slot(f.with_name(expected), data)
        if not dest.exists():
            f.rename(dest)
        else:
            f.unlink()  # same bytes already stored under dest
    return h, data


# key16 is XXH64 with a fixed seed: second preimages are forgeable, so a taken
# name does not prove equal bytes. A distinct input gets id_<h>~1, id_<h>~2, ...
_SLOT_SEP = "~"


def free_slot(dest: Path, data: bytes) -> Path:
    """*dest* or its first ``~n`` sibling that is free or already holds *data*.

    Example: ``id_ab`` taken by other bytes -> ``id_ab~1``; ``x.bin`` -> ``x~1.bin``.
    """
    slot, n = dest, 0
    while slot.exists() and slot.read_bytes() != data:
        n += 1
        slot = dest.with_name(f"{dest.stem}{_SLOT_SEP}{n}{dest.suffix}")
    return slot


def _absorb(
    entries,
    seen: set[str],
    entropy_tracker: CumulativeByteEntropy | None,
    corpus: list[bytes],
) -> None:
    """Append unseen ``(hash, data)`` entries to *corpus*, updating indexes."""
    for h, data in entries:
        if h in seen:
            continue
        seen.add(h)
        if entropy_tracker is not None:
            entropy_tracker.add(data)
        corpus.append(data)


# What a hand-edited, truncated or foreign delta record raises: bad JSON and
# bad UTF-8 (ValueError), wrong shapes (TypeError, AttributeError, KeyError,
# IndexError), unreadable file (OSError). One bad record must not stop a load.
_BAD_DELTA = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    RecursionError,  # json.loads on deeply nested input
)


def _resolve_deltas(
    full_files: dict[str, bytes], delta_files: list[tuple[str, Path]], corpus_dir: Path
) -> dict[str, bytes]:
    """Resolve delta chains against full files; returns hash -> bytes.

    Resolve in passes: each pass resolves deltas whose parent is already
    resolved. Caps at SNAPSHOT_INTERVAL passes since chains can't be deeper.
    """
    resolved: dict[str, bytes] = dict(full_files)
    remaining = dict(delta_files)
    for _ in range(SNAPSHOT_INTERVAL + 1):
        if not remaining:
            break
        still_remaining = {}
        for h, f in remaining.items():
            try:
                delta = json.loads(f.read_text())
                parent_hash = delta["parent"]
                if parent_hash not in resolved:
                    still_remaining[h] = f
                    continue
                data = _apply_rec(resolved[parent_hash], delta["diff"], delta.get("v", 1))
                if hash_data(data) == h:
                    resolved[h] = data
                else:
                    log.warning("skipping delta %r: rebuilt bytes do not match its name", f.name)
            except _BAD_DELTA as exc:
                log.warning("skipping corrupt delta %r: %s", f.name, exc)
        remaining = still_remaining

    # Parent outside the live roots (pruned/, crashing/...): rehydrate searches them.
    for h in remaining:
        data = rehydrate_by_hash(h, corpus_dir)
        if data is not None:
            resolved[h] = data
    return resolved


def load_corpus(
    corpus_dir: Path,
    add_default: bool = True,
    load_irreplaceable: bool = True,
    entropy_tracker: CumulativeByteEntropy | None = None,
) -> tuple[list[bytes], set[str], set[str]]:
    """Load an existing corpus from the canonical layout under corpus_dir.

    Handles both full files (id_*.*) and delta-encoded files (delta_*.json).
    Delta files are reconstructed from their parent chain. Irreplaceable
    seeds are loaded from corpus/seeds/irreplaceable/ and tracked separately so
    they can be excluded from corpus pruning.

    Only the roots in _CORPUS_FULL_ROOTS / _CORPUS_DELTA_ROOTS are scanned --
    not every subdirectory of corpus_dir, which would sweep up sibling state
    such as a cmplog workdir. pruned/ is skipped at every level: those entries
    stay on disk for rehydrate_by_hash() but are deliberately kept out of the
    live corpus.

    Args:
        corpus_dir: Path to corpus directory. seeds/ is scanned recursively
            for full files, and both deltas/ and seeds/ for delta records.
        add_default: If True and corpus is empty, add b"AAAAAAAA" as a
            synthetic default seed. Set False for commands that need to
            reflect the actual on-disk corpus state (e.g. sweep).
        load_irreplaceable: If True, seeds under corpus/seeds/irreplaceable/
            are tracked in the returned irreplaceable set and so excluded
            from corpus pruning. If False they are still loaded as ordinary
            corpus entries -- the flag controls tracking, not loading.
        entropy_tracker: Optional CumulativeByteEntropy to fold each seed's
            bytes into as it is read from disk (full files and resolved
            delta chains alike), so the caller can read a running
            whole-corpus Shannon entropy without a second pass over the
            corpus. The synthetic b"AAAAAAAA" default seed is not folded
            in -- it was never read from disk.

    Returns:
        Tuple of (corpus list, seen hashes set, irreplaceable hashes set).
    """
    corpus: list[bytes] = []
    seen: set[str] = set()
    irreplaceable_hashes: set[str] = set()

    if not corpus_dir.exists():
        if add_default:
            return [b"AAAAAAAA"], set(), set()
        return [], set(), set()

    # First pass: load all full files and build hash lookup for delta reconstruction
    full_files: dict[str, bytes] = {}
    delta_files: list[tuple[str, Path]] = []

    def _load_full_from_dir(base_dir: Path, mark_irreplaceable: bool = False) -> None:
        """Read full files from base_dir and its two-digit subdirectories.

        Skips delta_*.json files (handled separately) and pruned/ subdirectories.
        Normalizes filenames to id_{hash} if they don't already match, so that
        pruning (which globs for id_*) can find them.
        """
        # A symlinked dir resolves its own base_real, so _is_full_seed would
        # pass every file in the target and the rename below would clobber it.
        if not base_dir.exists() or base_dir.is_symlink():
            return
        # Invariant across the loop; resolving it per entry cost a second path
        # resolution on every corpus file at load time.
        base_real = base_dir.resolve()
        for f in base_dir.iterdir():
            entry = _read_full_file(f, base_real)
            if entry is None:
                continue
            h, data = entry
            full_files[h] = data
            if mark_irreplaceable:
                irreplaceable_hashes.add(h)
        for sub in base_dir.iterdir():
            if not sub.is_dir() or sub.is_symlink():
                continue
            if sub.name == "pruned":
                continue
            # Propagate mark_irreplaceable: if the subdirectory itself is
            # named "irreplaceable" or "crashing", mark its contents
            # regardless of the parent's mark_irreplaceable value. This
            # handles the corpus/seeds/irreplaceable/ and corpus/seeds/crashing/
            # layouts. Crashing seeds are inputs observed to crash the target;
            # like irreplaceable seeds they are excluded from every pruning
            # path.
            #
            # Gated on load_irreplaceable: this auto-detection used to fire
            # unconditionally, so callers passing load_irreplaceable=False
            # still got a populated irreplaceable set and their pruning was
            # silently a no-op on those entries. The seeds are still loaded
            # either way -- the flag only decides whether they are tracked.
            sub_mark = mark_irreplaceable or (
                load_irreplaceable and sub.name in ("irreplaceable", "crashing", "timeouts")
            )
            _load_full_from_dir(sub, mark_irreplaceable=sub_mark)

    def _collect_deltas_from_dir(base_dir: Path) -> None:
        """Recursively collect delta_*.json files from base_dir."""
        if not base_dir.is_dir():
            return
        for f in base_dir.iterdir():
            if f.is_file() and f.suffix == ".json" and f.name.startswith("delta_"):
                h = f.name[6:-5]
                delta_files.append((h, f))
            elif f.is_dir() and not f.is_symlink() and f.name != "pruned":
                _collect_deltas_from_dir(f)

    # Scan the canonical corpus layout only. Anything else under corpus_dir
    # (cmplog workdirs, scratch files) is not corpus data and must not be
    # loaded as seeds. rehydrate_by_hash() is the authority on where entries
    # live; if a root is added there it must be added here too, or a hash
    # that rehydrates individually will be missing from a bulk load.
    for rel in _CORPUS_FULL_ROOTS:
        base = corpus_dir / rel
        if base.is_dir():
            _load_full_from_dir(base, mark_irreplaceable=False)

    _load_full_from_zip(corpus_dir, full_files, irreplaceable_hashes, load_irreplaceable)
    _load_full_from_tar(corpus_dir, full_files, irreplaceable_hashes, load_irreplaceable)

    # Deltas live in corpus/deltas/, a *sibling* of seeds/ (see save_to_corpus),
    # so scanning seeds/ alone silently drops every delta-encoded entry.
    for rel in _CORPUS_DELTA_ROOTS:
        base = corpus_dir / rel
        if base.is_dir():
            _collect_deltas_from_dir(base)

    # Load full files
    _absorb(full_files.items(), seen, entropy_tracker, corpus)

    # Reconstruct delta chains via topological resolution.
    # Each delta depends on its parent; resolve in order from full snapshots.
    if delta_files:
        resolved = _resolve_deltas(full_files, delta_files, corpus_dir)
        chained = ((h, resolved[h]) for h, _ in delta_files if h in resolved)
        _absorb(chained, seen, entropy_tracker, corpus)

    if not corpus and add_default:
        corpus.append(b"AAAAAAAA")
    return corpus, seen, irreplaceable_hashes


def _load_full_from_zip(
    corpus_dir: Path,
    full_files: dict[str, bytes],
    irreplaceable_hashes: set[str],
    load_irreplaceable: bool,
) -> None:
    """Union seeds.zip into *full_files* (keyed by content, as files are)."""
    store = _seed_store(corpus_dir)
    if store is None:
        return

    for data, protected in store.live():
        h = hash_data(data)
        full_files.setdefault(h, data)
        if protected and load_irreplaceable:
            irreplaceable_hashes.add(h)


def _load_full_from_tar(
    corpus_dir: Path,
    full_files: dict[str, bytes],
    irreplaceable_hashes: set[str],
    load_irreplaceable: bool,
) -> None:
    """Union seeds.tar.gz into *full_files*; read-only, as a zip in mode off.

    Not a rehydrate_by_hash root: a gzip stream has no index, so a per-hash
    lookup would decompress the whole archive.
    """
    for data, protected in seed_tar.live(corpus_dir):
        h = hash_data(data)
        full_files.setdefault(h, data)
        if protected and load_irreplaceable:
            irreplaceable_hashes.add(h)


def _seed_store(corpus_dir: Path) -> "seed_zip.SeedZip | None":
    """The corpus seeds.zip store, or None when there is no archive."""
    store = seed_zip.lookup(corpus_dir)
    if store is not None:
        return store

    # Zip mode off: still read an existing seeds.zip, through an
    # unregistered store, so writes keep going to files and the archive
    # is never appended to.
    if not (corpus_dir / seed_zip.ZIP_NAME).is_file():
        return None
    return seed_zip.open_readonly(corpus_dir)


def iter_seed_batches(corpus_dir: Path, batch_size: int) -> Iterator[list[bytes]]:
    """Corpus seeds in lists of at most *batch_size*; read-only.

    Same roots as :func:`load_corpus` (seeds/, seeds.zip, deltas; pruned/
    skipped) minus its per-seed XXH64 key and ``id_`` rename, the cost on
    big corpora (pure-Python XXH64, ~150 us per 4 KiB). One batch in memory
    at a time; duplicates are kept. A delta whose parent sits in pruned/ is
    rebuilt here (``rehydrate_by_hash``) where load_corpus drops it.

    Raises:
        ValueError: if *batch_size* < 1.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    batch: list[bytes] = []
    for data in _iter_seeds(Path(corpus_dir)):
        batch.append(data)
        if len(batch) < batch_size:
            continue
        yield batch
        batch = []

    if batch:
        yield batch


def _iter_seeds(corpus_dir: Path) -> Iterator[bytes]:
    """Every live seed: loose full files, then seeds.zip, seeds.tar.gz, then deltas."""
    for rel in _CORPUS_FULL_ROOTS:
        yield from _iter_full_dir(corpus_dir / rel)

    store = _seed_store(corpus_dir)
    if store is not None:
        yield from (data for data, _ in store.live())
    yield from (data for data, _ in seed_tar.live(corpus_dir))

    yield from (data for _, data in iter_delta_seeds(corpus_dir))


def iter_delta_seeds(corpus_dir: Path) -> Iterator[tuple[str, bytes]]:
    """``(hash, full bytes)`` of every live delta record, pruned/ skipped; read-only.

    For readers that walk loose files and archives (discover_seed_files does
    not return deltas): without this a delta-stored seed is invisible to them.
    """
    corpus_dir = Path(corpus_dir)
    for h in _delta_hashes(corpus_dir):
        data = rehydrate_by_hash(h, corpus_dir)
        if data is not None:
            yield h, data


def live_delta_files(corpus_dir: Path) -> list[Path]:
    """Live ``delta_<h>.json`` record paths under ``deltas/``, pruned/ skipped, sorted."""
    root = Path(corpus_dir) / "deltas"
    if not root.is_dir() or root.is_symlink():
        return []
    return sorted(
        f
        for f in root.rglob("delta_*.json")
        if f.is_file() and not f.is_symlink() and "pruned" not in f.relative_to(root).parts
    )


def read_seed(path: Path) -> bytes:
    """Full seed bytes of *path*: a delta record is rehydrated, anything else read.

    Raises:
        OSError: a delta record that cannot be rebuilt (missing parent, corrupt).
    """
    if not (path.name.startswith("delta_") and path.suffix == ".json"):
        return path.read_bytes()
    root = next((p.parent for p in path.parents if p.name == "deltas"), None)
    h = path.name[len("delta_") : -len(".json")]
    data = rehydrate_by_hash(h, root) if root is not None else None
    if data is None:
        raise OSError(f"unresolvable delta record {path}")
    return data


def iter_archive_seeds(corpus_dir: Path) -> Iterator[bytes]:
    """Live, unprotected seeds in seeds.zip then seeds.tar.gz; read-only.

    The archive counterpart of :func:`discover_seed_files` with its default
    exclusions (pruned, crashing, irreplaceable, timeouts).
    """
    store = _seed_store(Path(corpus_dir))
    if store is not None:
        yield from (data for data, protected in store.live() if not protected)
    yield from (data for data, protected in seed_tar.live(corpus_dir) if not protected)


def count_archive_seeds(corpus_dir: Path) -> int | None:
    """Seeds :func:`iter_archive_seeds` yields, read from the zip index (nothing inflated).

    None when seeds.tar.gz exists: a gzip stream cannot be counted without
    decompressing it, so its total is unknown until it has been read.
    """
    if (Path(corpus_dir) / seed_tar.TAR_NAME).is_file():
        return None

    store = _seed_store(Path(corpus_dir))
    return store.unprotected_count() if store is not None else 0


def _iter_full_dir(base: Path) -> Iterator[bytes]:
    """Full seeds under *base* and its subdirectories, pruned/ skipped."""
    stack = [base] if base.is_dir() and not base.is_symlink() else []
    while stack:
        cur = stack.pop()
        real = cur.resolve()
        for f in cur.iterdir():
            if f.is_dir():
                if f.name != "pruned" and not f.is_symlink():
                    stack.append(f)
                continue
            if _is_full_seed(f, real):
                yield f.read_bytes()


def _delta_hashes(corpus_dir: Path) -> Iterator[str]:
    """Hashes of ``delta_<h>.json`` records under the delta roots, pruned/ skipped."""
    stack = [corpus_dir / rel for rel in _CORPUS_DELTA_ROOTS if (corpus_dir / rel).is_dir()]
    while stack:
        cur = stack.pop()
        for f in cur.iterdir():
            if f.is_dir():
                if f.name != "pruned":
                    stack.append(f)
                continue
            if f.suffix == ".json" and f.name.startswith("delta_"):
                yield f.name[len("delta_") : -len(".json")]


def _loose_has(dest: Path) -> bool:
    """A loose full seed, at its canonical path or where load normalises it."""
    return dest.is_file() or (dest.parent.parent / dest.name).is_file()


def _has_seed(store, tree: SeedTree, h: str, dest: Path) -> bool:
    return (store is not None and store.has(tree, h)) or _loose_has(dest)


def without_timeout_seeds(seeds: list[bytes], corpus_dir: Path | None) -> list[bytes]:
    """*seeds* minus those stored under ``seeds/timeouts/`` (loose or in seeds.zip).

    Timeout seeds are loaded into the live corpus as irreplaceable entries and
    each one runs to the full execution timeout, so a consumer that times
    "typical" runs (the startup raw-speed probe) must not sample them.
    """
    if corpus_dir is None:
        return seeds
    store = seed_zip.lookup(corpus_dir) or seed_zip.peek(corpus_dir)
    root = Path(corpus_dir) / "seeds" / SeedTree.TIMEOUTS
    if store is None and not root.is_dir():
        return seeds

    def _timed_out(data: bytes) -> bool:
        h = hash_data(data)
        return _has_seed(store, SeedTree.TIMEOUTS, h, root / h[:2] / f"id_{h}")

    return [d for d in seeds if not _timed_out(d)]


def _put_seed(corpus_dir: Path, tree: SeedTree, h: str, dest: Path, data: bytes) -> None:
    """Write a full seed unless the pool already holds it.

    seeds/ and seeds.zip are one pool, whichever mode is on: a live copy in
    either counts, so a seed is never duplicated across them. New seeds go to
    seeds.zip under --zip-seed-corpus, else to *dest*.
    """
    store = seed_zip.lookup(corpus_dir)
    if _loose_has(dest):
        return
    if store is not None:
        if not store.has(tree, h):
            store.put(tree, h, data)
        return
    held = seed_zip.peek(corpus_dir)  # mode off: an existing zip still counts
    if held is not None and held.has(tree, h):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


_V2_MAX_LEN = 512  # levenshtein_align is O(n*m): v2 deltas only for small inputs


class DeltaStore:
    """``--delta-corpus`` writer state (soksolv reverse/nodestore.go keyframes).

    Tracks delta hops from each entry this process stored to its full
    keyframe. A child is a delta only when its parent is a known entry less
    than ``SNAPSHOT_INTERVAL - 1`` hops deep; otherwise (and on the depth
    grid) it is a keyframe. An unknown parent -- a delta from an earlier
    run, a pruned seed, an index entry forgotten past the memory bound --
    forces a keyframe, so a chain never outgrows the interval::

        K - d - d - ... - d   K - d - ...      (K full, d delta, <= 19 hops)
    """

    def __init__(self, corpus_dir: Path) -> None:
        self._corpus_dir = Path(corpus_dir)
        self._hops: dict[str, int] = {}

    def encode(
        self, data: bytes, parent: bytes | None, depth: int, parent_key: str | None = None
    ) -> tuple[dict, int] | None:
        """``(record, hops)`` to store *data* as a delta, or None for a keyframe.

        *parent_key*: the caller's memoized ``hash_data(parent)``; hashing a
        32 KiB parent in pure Python costs ~1 ms per admission.
        """
        if parent is None or depth % SNAPSHOT_INTERVAL == 0:
            return None
        parent_hash = parent_key or hash_data(parent)
        hops = self._parent_hops(parent_hash)
        if hops is None or hops + 1 >= SNAPSHOT_INTERVAL:
            return None

        # v1 for same-length mutations, v2 for length-changing ones.
        diff = compute_delta(parent, data)
        version = 1
        if diff is None and len(data) <= _V2_MAX_LEN:
            diff, version = compute_delta_v2(parent, data), 2
        if diff is None:
            return None
        return {"parent": parent_hash, "diff": diff, "v": version}, hops + 1

    def note(self, h: str, hops: int) -> None:
        """Record that *h* is stored *hops* deltas from a keyframe; bounded."""
        self._hops[h] = hops
        if len(self._hops) <= SEEN_HASHES_MAX:
            return
        # Forget the oldest half: their children fall back to the disk check.
        for k in list(self._hops)[: SEEN_HASHES_MAX // 2]:
            del self._hops[k]

    def _parent_hops(self, h: str) -> int | None:
        hops = self._hops.get(h)
        if hops is not None:
            return hops
        store = seed_zip.lookup(self._corpus_dir) or seed_zip.peek(self._corpus_dir)
        dest = self._corpus_dir / "seeds" / h[:2] / f"id_{h}"
        return 0 if _has_seed(store, SeedTree.MAIN, h, dest) else None


def save_to_corpus(
    data: bytes,
    corpus_dir: Path,
    seen_hashes: set[str],
    parent: bytes | None = None,
    lineage_depth: int = 0,
    delta_store: DeltaStore | None = None,
    parent_key: str | None = None,
) -> bool:
    """Save input to corpus if not already seen.

    With a *delta_store* (``--delta-corpus``), a parent and a compact diff
    (< 25% of child size), stores a delta record instead of the full input;
    see :class:`DeltaStore` for the keyframe rule. Without one, full only.

    Args:
        data: Input bytes to save.
        corpus_dir: Path to corpus directory.
        seen_hashes: Set of already-seen hashes.
        parent: Parent input bytes (for delta encoding).
        lineage_depth: Parent's lineage depth; the child sits at +1.
        delta_store: ``--delta-corpus`` writer state; None stores full seeds.
        parent_key: ``hash_data(parent)`` when the caller has it memoized.

    Returns:
        True if saved (new), False if duplicate.
    """
    h = hash_data(data)
    if h in seen_hashes:
        return False
    seen_hashes.add(h)
    _bound_seen_hashes(seen_hashes)
    seeds_dir = corpus_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)
    deltas_dir = corpus_dir / "deltas"

    encoded = (
        delta_store.encode(data, parent, lineage_depth + 1, parent_key) if delta_store else None
    )
    if encoded is not None:
        delta, hops = encoded
        deltas_dir.mkdir(parents=True, exist_ok=True)
        delta_file = deltas_dir / f"delta_{h}.json"
        delta_file.write_text(json.dumps(delta, separators=(",", ":")))
        delta_store.note(h, hops)
        return True

    # Store seeds in two-digit hash subdirectories to avoid too many
    # files in a single directory.
    dest = seeds_dir / h[:2] / f"id_{h}"
    _put_seed(corpus_dir, SeedTree.MAIN, h, dest, data)
    if delta_store is not None:
        delta_store.note(h, 0)
    return True


def save_irreplaceable(
    data: bytes,
    corpus_dir: Path,
    seen_hashes: set[str],
    irreplaceable_hashes: set[str],
) -> bool:
    """Save input to corpus/seeds/irreplaceable/ and mark as irreplaceable.

    Irreplaceable seeds are never pruned by auto_minimize_corpus().
    Saved to corpus/seeds/irreplaceable/ using the same two-digit hash subdirectory layout.

    Args:
        data: Input bytes to save.
        corpus_dir: Path to corpus directory.
        seen_hashes: Set of already-seen hashes (updated with new hash).
        irreplaceable_hashes: Set of irreplaceable hashes (updated with new hash).

    Returns:
        True if saved (new), False if duplicate.
    """
    h = hash_data(data)
    if h in seen_hashes:
        return False
    seen_hashes.add(h)
    irreplaceable_hashes.add(h)
    _bound_seen_hashes(seen_hashes)

    dest = corpus_dir / "seeds" / "irreplaceable" / h[:2] / f"id_{h}"
    _put_seed(corpus_dir, SeedTree.IRREPLACEABLE, h, dest, data)
    return True


def save_crashing_seed(
    data: bytes,
    corpus_dir: Path,
    seen_hashes: set[str],
    irreplaceable_hashes: set[str],
) -> bool:
    """Save an input observed to crash the target under seeds/crashing/.

    Crashing inputs are corpus material: they are stored in
    ``corpus/seeds/crashing/`` and marked irreplaceable so no pruning path
    (auto_minimize_corpus, trim_new_coverage, minimize) can remove them.

    Unlike save_irreplaceable, a duplicate does NOT skip the write: if the
    input already lives in the corpus elsewhere it is still copied here and
    marked, so the on-disk invariant "every crashing input has a protected
    copy under seeds/crashing/" holds regardless of dedup state. The write is
    skipped only when both the hash is marked and the file already exists, so
    repeated crashes on the same input cost one stat() each.

    Args:
        data: Input bytes that crashed the target.
        corpus_dir: Path to corpus directory.
        seen_hashes: Set of already-seen hashes (updated with new hash).
        irreplaceable_hashes: Set of irreplaceable hashes (updated with hash).

    Returns:
        True if this input was new to seen_hashes, False if already known.
    """
    h = hash_data(data)
    dest = corpus_dir / "seeds" / "crashing" / h[:2] / f"id_{h}"
    store = seed_zip.lookup(corpus_dir)
    if h in irreplaceable_hashes and _has_seed(store, SeedTree.CRASHING, h, dest):
        return False

    is_new = h not in seen_hashes
    seen_hashes.add(h)
    irreplaceable_hashes.add(h)
    _bound_seen_hashes(seen_hashes)

    _put_seed(corpus_dir, SeedTree.CRASHING, h, dest, data)
    return is_new


def save_timeout_seed(
    data: bytes,
    corpus_dir: Path,
    seen_hashes: set[str],
    irreplaceable_hashes: set[str],
) -> bool:
    """Save an input that timed out under seeds/timeouts/ and mark irreplaceable.

    Mirrors save_crashing_seed(): timeout inputs are protected from pruning
    so they survive corpus minimization and can be triaged after the run.
    """
    h = hash_data(data)
    dest = corpus_dir / "seeds" / "timeouts" / h[:2] / f"id_{h}"
    store = seed_zip.lookup(corpus_dir)
    if h in irreplaceable_hashes and _has_seed(store, SeedTree.TIMEOUTS, h, dest):
        return False

    is_new = h not in seen_hashes
    seen_hashes.add(h)
    irreplaceable_hashes.add(h)
    _bound_seen_hashes(seen_hashes)

    _put_seed(corpus_dir, SeedTree.TIMEOUTS, h, dest, data)
    return is_new


class CrashVerdict(NamedTuple):
    """The dedup decision for one crashing execution, without side effects.

    Attributes:
        novel: True when this crash would be written to disk.
        input_hash: Content hash of the crashing input.
        signature: Crash signature derived from the sanitizer report, or
            from the signal (plus fault address when known).
        stack_hash: Stack hash from the sanitizer report, "" when absent.
        report: The parsed sanitizer report, or None.
        matched_signature: The already-known signature this crash folds
            into (itself for an exact signature repeat, another signature
            for a fuzzy match), or None.
        blocked: True when the stack hash is blocklisted and not allowlisted.
        duplicate_input: True when this exact input already crashed.
        replaces: True when *novel* only because the input is a smaller
            trigger of a known signature (``--save-smaller``).
    """

    novel: bool
    input_hash: str
    signature: str
    stack_hash: str
    report: SanitizerReport | None
    matched_signature: str | None
    blocked: bool
    duplicate_input: bool
    replaces: bool = False


def classify_crash(
    data: bytes,
    returncode: int,
    stderr: str,
    crash_hashes: set[str],
    crash_sigs: dict[str, int],
    fault_addr: int | None = None,
    crash_blocklist: set[str] | None = None,
    crash_allowlist: set[str] | None = None,
    crash_min_sizes: dict[str, int] | None = None,
    crash_pcs: tuple[int, ...] | None = None,
) -> CrashVerdict:
    """Classify a crash against what is already known, recording nothing.

    This is the dedup half of :func:`save_crash`, split out so a caller can
    learn whether a crash is new *before* paying for triage enrichment.
    Everything expensive about a crash (GDB replay, nearest-corpus search,
    reproducer generation) is worth doing only for a crash that will be
    written, and after the first bug is found the overwhelming majority of
    crashing executions are repeats of a signature already on disk.

    Pure: neither ``crash_hashes`` nor ``crash_sigs`` is mutated here.

    Args:
        data: Crashing input bytes.
        returncode: Process return code.
        stderr: Standard error output from the crashing run.
        crash_hashes: Set of already-seen crash input hashes.
        crash_sigs: Dict of signature -> count seen so far.
        fault_addr: Optional faulting address (si_addr) from the ptrace
            runner, folded into the fallback signature.
        crash_blocklist: Set of stack hashes to skip (known crashes).
        crash_allowlist: Set of stack hashes that override the blocklist.
        crash_min_sizes: Signature -> smallest saved trigger (``--save-smaller``);
            a smaller repeat is novel, with ``replaces`` set.
        crash_pcs: Crash-stack PCs from the shim's crash record (innermost
            first); name the site of a crash without a sanitizer report.

    Returns:
        A :class:`CrashVerdict` describing the decision and the derived
        signature material, so the caller need not re-parse the report.
    """
    h = hash_data(data)
    report = SanitizerReport.parse(stderr)
    sig = _signature(stderr, report, returncode, fault_addr, crash_pcs)
    stack_h = report.stack_hash() if report else ""

    if h in crash_hashes:
        return CrashVerdict(False, h, sig, stack_h, report, None, False, True)

    # Blocklist check: skip crashes with known stack or function hashes
    # unless allowlisted.
    if crash_blocklist and _is_blocked(report, stack_h, crash_blocklist, crash_allowlist):
        return CrashVerdict(False, h, sig, stack_h, report, None, True, False)

    # Deduplicate by signature: skip if this crash signature was already seen,
    # unless it is a smaller trigger to replace the saved one.
    if sig in crash_sigs:
        smaller = crash_min_sizes is not None and len(data) < crash_min_sizes.get(sig, len(data))
        return CrashVerdict(smaller, h, sig, stack_h, report, sig, False, False, smaller)

    # Fuzzy matching groups crashes at the same function with different
    # instruction offsets or inlined frames. Only sanitizer signatures are
    # fuzzy-matched: normalize_frame() strips 0x-addresses and numbers, which
    # is noise for ASAN sigs but IS the distinguishing signal for
    # address-bearing fallback sigs like "signal:11@0xdead0000". The same
    # holds for unsymbolized "module+0x11d6" frames.
    if report and report.is_valid() and "@" in sig and _UNSYMBOLIZED_MARK not in sig:
        existing_sig = _fuzzy_sig_match(sig, crash_sigs)
        if existing_sig is not None:
            return CrashVerdict(False, h, sig, stack_h, report, existing_sig, False, False)

    return CrashVerdict(True, h, sig, stack_h, report, None, False, False)


def _is_blocked(
    report: SanitizerReport | None,
    stack_h: str,
    blocklist: set[str],
    allowlist: set[str] | None,
) -> bool:
    """True when the stack hash or func_hash is listed and neither is allowed."""
    if not stack_h or report is None:
        return False

    fh = report.func_hash()
    if stack_h not in blocklist and not (fh and fh in blocklist):
        return False

    allow = allowlist or ()
    return stack_h not in allow and not (fh and fh in allow)


def crash_signature(
    stderr: str,
    returncode: int,
    fault_addr: int | None = None,
    crash_pcs: tuple[int, ...] | None = None,
) -> str:
    """Dedup signature of one crashing run, as :func:`classify_crash` derives it."""
    return _signature(stderr, SanitizerReport.parse(stderr), returncode, fault_addr, crash_pcs)


def _signature(
    stderr: str,
    report: SanitizerReport | None,
    returncode: int,
    fault_addr: int | None,
    crash_pcs: tuple[int, ...] | None = None,
) -> str:
    """LTL violation, else sanitizer signature, else ``signal:<n>[@...]``."""
    return violation_signature(stderr) or _crash_sig(report, returncode, fault_addr, crash_pcs)


# Crash-site signature: page offsets (ASLR-stable) of the first frames.
_SITE_FRAMES = 3
_PAGE_OFFSET_MASK = 0xFFF


def _crash_sig(
    report: SanitizerReport | None,
    returncode: int,
    fault_addr: int | None,
    crash_pcs: tuple[int, ...] | None = None,
) -> str:
    """Sanitizer signature, else ``signal:<n>`` plus crash site or fault address.

    Site: ``signal:11@0x1d6@0x250`` from the shim's crash-stack PCs; without
    them every SIGSEGV of a no-sanitizer target shared ``signal:11``.
    """
    if report and report.is_valid():
        return report.signature
    if crash_pcs:
        sites = "".join(f"@{pc & _PAGE_OFFSET_MASK:#05x}" for pc in crash_pcs[:_SITE_FRAMES])
        return f"signal:{signal_number(returncode)}{sites}"
    if fault_addr is not None:
        # Distinguish NULL-deref / wild-pointer / stack-overflow crashes that
        # all share the same signal number but fault at different addresses.
        return f"signal:{signal_number(returncode)}@{fault_addr:#x}"
    return f"signal:{signal_number(returncode)}"


def saved_crash_sigs(crashes_dir: Path) -> list[str]:
    """Signatures of the crashes saved in *crashes_dir*, by the current rules.

    Re-derived from each ``.json`` sidecar (stderr, return code, shim
    record): ``crash_sigs`` restored from an older state may use another
    format. Unreadable sidecars are logged and skipped.
    """
    if not crashes_dir.is_dir():
        return []

    # dict: O(1) membership, keeps first-seen order.
    seen: dict[str, None] = {}
    for path in sorted(crashes_dir.glob(CRASH_SIDECAR_GLOB)):
        sig = _sidecar_sig(path)
        if sig is not None:
            seen.setdefault(sig)
    return list(seen)


def _sidecar_sig(path: Path) -> str | None:
    """Signature of one ``.json`` sidecar; None when it cannot be read."""
    try:
        side = json.loads(path.read_text(errors="replace"))
        stderr, rc = side["raw_stderr"], side.get("returncode")
        shim = side.get("shim_symbol") or {}
        fault = str(side.get("fault_addr") or "")
        rip = (side.get("registers") or {}).get("rip") or 0
        if not isinstance(stderr, str) or not isinstance(shim, dict) or not isinstance(rip, int):
            raise TypeError("sidecar field types")
        report = SanitizerReport.parse(stderr)
        reported = report is not None and report.is_valid()
        if not isinstance(rc, int) and not reported:
            raise TypeError("no return code and no sanitizer report")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.warning("crash sidecar %s unreadable: %s", path.name, exc)
        return None

    # The report alone names a sanitizer crash; rc only shapes signal sigs.
    rc = rc if isinstance(rc, int) else 0
    fault_addr = int(fault, 16) if fault.startswith("0x") else None
    # As CorpusManager._site_pcs: rip only for a hardware fault.
    pcs = sidecar_pcs(shim) or ((rip,) if rip and fault_addr is not None else None)
    return _signature(stderr, report, rc, fault_addr, pcs)


# Unsymbolized sanitizer frame, e.g. "target+0x11d6" (core/sanitizer.py).
_UNSYMBOLIZED_MARK = "+0x"


def _fuzzy_sig_match(sig: str, crash_sigs: dict[str, int]) -> str | None:
    """First known signature at least 0.8-similar to *sig*, else None.

    Only within the same "sanitizer:error_type": frames dominate the string,
    so a UAF and an overflow in the same frames scored as one bug.
    """
    head = sig.split("@", 1)[0] + "@"
    for existing_sig in crash_sigs:
        if not existing_sig.startswith(head):
            continue
        if crash_signature_similarity(sig, existing_sig) >= 0.8:
            return existing_sig
        if _one_frame_apart(sig.split("@")[1:], existing_sig.split("@")[1:]):
            return existing_sig
    return None


def _one_frame_apart(a: list[str], b: list[str]) -> bool:
    """One stack is the other plus one (inlined) frame, up to truncation.

    ``[parse, parse_inl, read]`` vs ``[parse, read, decode]``: dropping
    ``parse_inl`` leaves a prefix of the other. Short signatures (3 frames)
    fall below the Levenshtein threshold for this.
    """
    if not a or not b or a[0] != b[0]:
        return False

    for longer, shorter in ((a, b), (b, a)):
        # The dropped frame lies inside the shorter span and keeps a caller:
        # neither a prefix nor a different last frame counts.
        for i in range(1, min(len(longer) - 1, len(shorter))):
            rest = longer[:i] + longer[i + 1 :]
            n = min(len(rest), len(shorter))
            if rest[:n] == shorter[:n]:
                return True
    return False


def save_crash(
    data: bytes,
    returncode: int,
    stderr: str,
    crashes_dir: Path,
    crash_hashes: set[str],
    crash_sigs: dict[str, int],
    metadata: CrashMetadata | None = None,
    crash_blocklist: set[str] | None = None,
    crash_allowlist: set[str] | None = None,
    crash_min_sizes: dict[str, int] | None = None,
    fault_addr: int | None = None,
    verdict: CrashVerdict | None = None,
    crash_pcs: tuple[int, ...] | None = None,
) -> bool:
    """Save crash input with enriched triage metadata.

    Deduplicates by crash signature. Generates:
    - .bin — crash input bytes
    - .txt — enriched sidecar with all context
    - .sh — self-contained reproducer script
    - .hex — hexdump of input

    Args:
        data: Crashing input bytes.
        returncode: Process return code.
        stderr: Standard error output.
        crashes_dir: Path to crashes directory.
        crash_hashes: Set of already-seen crash hashes.
        crash_sigs: Dict of signature -> count.
        metadata: Optional pre-built CrashMetadata from the fuzzer.
        crash_blocklist: Set of stack hashes to skip (known crashes).
        crash_allowlist: Set of stack hashes that override blocklist.
        crash_min_sizes: Dict of signature -> minimum trigger size.
        fault_addr: Optional faulting memory address (si_addr) captured by the
            ptrace runner; folded into the fallback signal signature so
            same-signal crashes at different addresses dedup separately.

    Returns:
        Base name of saved files (e.g. "crash_1234567890_abc12345_sig_signal6"),
        or False if duplicate or filtered.
    """
    # The caller may already have classified this crash (see classify_crash)
    # to decide whether triage enrichment was worth running; reuse its verdict
    # rather than re-parsing the sanitizer report a second time.
    v = (
        verdict
        if verdict is not None
        else classify_crash(
            data,
            returncode,
            stderr,
            crash_hashes,
            crash_sigs,
            fault_addr=fault_addr,
            crash_blocklist=crash_blocklist,
            crash_allowlist=crash_allowlist,
            crash_min_sizes=crash_min_sizes,
            crash_pcs=crash_pcs,
        )
    )
    h, sig, report = v.input_hash, v.signature, v.report

    if v.duplicate_input:
        return False
    if not v.novel:
        crash_hashes.add(h)
        counted = v.matched_signature or sig
        crash_sigs[counted] = crash_sigs.get(counted, 0) + 1
        return False

    crash_hashes.add(h)
    crash_sigs[sig] = crash_sigs.get(sig, 0) + 1

    # Build CrashMetadata if not provided
    if metadata is None:
        metadata = CrashMetadata()

    # A signature pruned from memory (_prune_crash_data) may still be on disk.
    # Only a full set counts: a kill mid-publish leaves a half set, which the
    # save below replaces (it is evicted once the new set is on disk).
    on_disk = _cluster_files(crashes_dir, metadata.build_cluster_id(sig))
    if not v.replaces and _has_full_set(on_disk):
        return False

    # Store raw stderr (contains ASAN file:line diagnostics)
    if not metadata.raw_stderr:
        metadata.raw_stderr = stderr

    metadata.build_cluster_id(sig)
    metadata.stack_hash = v.stack_hash
    metadata.func_hash = report.func_hash() if report else ""

    # Derive error short name for filename
    error_short, sanitizer_short = _crash_name_parts(report, returncode)

    # Fill timestamp if not set
    if not metadata.timestamp:
        metadata.timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if not metadata.fuzzer_pid:
        metadata.fuzzer_pid = os.getpid()

    ts = int(time.time())
    base_name = f"crash_{ts}_{metadata.cluster_id}_{sanitizer_short}_{error_short}"

    # Build every artifact before touching disk, then publish them together:
    # a failure part-way used to leave a .bin without its .json (or the reverse).
    _fill_report(metadata, report, returncode)
    metadata.build_hexdump(data)
    metadata.build_text_repr(data)
    artifacts = (
        (".bin", data, _READONLY_MODE),
        (".txt", metadata.format_sidecar().encode(), _READONLY_MODE),
        # Machine-readable companion of the .txt for dashboards / tools.
        (".json", json.dumps(metadata.to_dict(), indent=2, default=str).encode(), _READONLY_MODE),
        (
            ".sh",
            metadata.format_reproducer(data, metadata.target or "./target").encode(),
            _REPRODUCER_MODE,
        ),
        (
            ".hex",
            (metadata.input_hexdump + "\n\n" + metadata.input_text_repr + "\n").encode(),
            _READONLY_MODE,
        ),
    )
    try:
        _publish_crash(crashes_dir, base_name, artifacts)
    except BaseException:
        # Unsaved (ENOSPC): forget it, so the next sighting retries the write.
        crash_hashes.discard(h)
        crash_sigs[sig] -= 1
        if not crash_sigs[sig]:
            del crash_sigs[sig]
        raise

    # Smaller trigger of a known signature: drop the old files only once this
    # one is on disk, so a failed write (ENOSPC) keeps the old reproducer.
    # Also drops a half set left by a kill. A cluster with no other files is a no-op.
    _evict_crash(crashes_dir, metadata.cluster_id, keep=base_name)
    if crash_min_sizes is not None:
        crash_min_sizes[sig] = len(data)

    return base_name


def crash_saved(crashes_dir: Path, sig: str) -> bool:
    """Whether signature *sig* has a full crash set in *crashes_dir* (``--log`` exit audit)."""
    return _has_full_set(_cluster_files(crashes_dir, CrashMetadata().build_cluster_id(sig)))


def crash_exists(crashes_dir: Path, base_name: str) -> bool:
    """Whether the crash *base_name* is still saved (not evicted)."""
    return (crashes_dir / f"{base_name}.bin").exists()


def refresh_crash_report(crashes_dir: Path, base_name: str, metadata: CrashMetadata) -> bool:
    """Rewrite a saved crash's ``.txt`` / ``.json`` from *metadata*.

    For enrichment that lands after save_crash (the background GDB replay).
    False, and nothing written, when the crash is gone (evicted by a smaller
    trigger), so a late result cannot resurrect it.
    """
    if not crash_exists(crashes_dir, base_name):
        return False
    artifacts = (
        (".txt", metadata.format_sidecar().encode(), _READONLY_MODE),
        (".json", json.dumps(metadata.to_dict(), indent=2, default=str).encode(), _READONLY_MODE),
    )
    _publish_crash(crashes_dir, base_name, artifacts)
    return True


def _publish_crash(crashes_dir: Path, base_name: str, artifacts) -> None:
    """Write ``(ext, content, mode)`` artifacts to temps, then rename all into place.

    Temps are dot-files (``.<base>.<ext>.tmp``): no ``*.json`` / ``*.bin`` glob
    sees them, and they are removed if any write fails.
    """
    staged: list[tuple[Path, Path]] = []
    try:
        for ext, content, mode in artifacts:
            tmp = crashes_dir / f".{base_name}{ext}.tmp"
            tmp.write_bytes(content)
            _chmod(tmp, mode)
            staged.append((tmp, crashes_dir / f"{base_name}{ext}"))
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise

    # All or nothing: an existing artifact is set aside, restored if a later
    # rename fails, dropped once every rename landed.
    done: list[tuple[Path, Path | None]] = []
    try:
        for tmp, final in staged:
            done.append((final, _set_aside(final)))
            os.replace(tmp, final)
    except BaseException:
        _roll_back(done, staged)
        raise

    for _, bak in done:
        if bak is not None:
            bak.unlink(missing_ok=True)


def _set_aside(final: Path) -> Path | None:
    """Move *final* to ``.<name>.bak``; None when there is nothing to keep."""
    bak = final.with_name(f".{final.name}.bak")
    try:
        os.replace(final, bak)
    except FileNotFoundError:
        return None
    return bak


def _roll_back(done: list[tuple[Path, Path | None]], staged: list[tuple[Path, Path]]) -> None:
    """Undo a partial publish: restore set-aside artifacts, drop new ones and temps."""
    for final, bak in reversed(done):
        if bak is None:
            final.unlink(missing_ok=True)
            continue
        os.replace(bak, final)

    for tmp, _ in staged:
        tmp.unlink(missing_ok=True)


def record_repro(crash_input: Path, crashed: int, runs: int) -> bool:
    """Write a finished replay score into *crash_input*'s sidecars.

    ``.json`` gets ``repro`` (``flaky`` below 100%), ``.txt`` a
    ``repro_rate:`` line; both replaced atomically. A missing or unreadable
    ``.json`` is left as is. Returns True when written.
    """
    side_path = crash_input.with_suffix(".json")
    try:
        side = json.loads(side_path.read_text())
        text = crash_input.with_suffix(".txt").read_bytes()
    except (OSError, ValueError) as exc:
        log.warning("repro rate not recorded for %s: %s", crash_input.name, exc)
        return False
    if not isinstance(side, dict) or runs <= 0:
        return False

    flaky = crashed < runs
    side["repro"] = {"crashed": crashed, "runs": runs, "rate": crashed / runs, "flaky": flaky}
    line = f"repro_rate:    {crashed}/{runs}{' (flaky)' if flaky else ''}\n"
    artifacts = [
        (".json", json.dumps(side, indent=2, default=str).encode(), _READONLY_MODE),
        (".txt", text + line.encode(), _READONLY_MODE),
    ]
    _publish_crash(crash_input.parent, crash_input.stem, artifacts)
    return True


def save_min_crash(crash_input: Path, data: bytes) -> None:
    """Write a shrunk reproducer beside *crash_input* as ``<base>.min``."""
    _publish_crash(crash_input.parent, crash_input.stem, [(MIN_CRASH_EXT, data, _READONLY_MODE)])


# Shrunk reproducer of a saved crash (services/crash_shrink.py).
MIN_CRASH_EXT = ".min"

# Artifacts every save_crash() writes; a base with all of them is a full set.
_CRASH_SET = frozenset((".bin", ".txt", ".sh", ".hex", ".json"))

# Artifact extensions of a crash cluster (the .min is added later, optional).
_CRASH_EXTS = (*sorted(_CRASH_SET), MIN_CRASH_EXT)


# Novel crashes that failed --repro-gate, kept apart from crashes/.
NO_REPRO_DIR = "no_repro"

# Crash .json sidecars written by save_crash().
CRASH_SIDECAR_GLOB = "crash_*.json"


def _read_regular(path: Path) -> str:
    """Text of *path*; OSError unless it is a regular file.

    O_NONBLOCK: opening a FIFO for read would otherwise wait for a writer.
    fstat on the open fd, not stat on the name, so a swap cannot slip past.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, encoding="utf-8") as fh:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"not a regular file: {path}")
        return fh.read()


def iter_crash_sidecars(crashes_dir: Path) -> Iterator[dict[str, Any]]:
    """``.json`` sidecars written by save_crash, each with ``crash_input`` set.

    ``crash_input`` is the sibling ``.bin`` name. Corrupt, non-object or
    non-regular sidecars are logged and skipped; other ``*.json`` files are
    ignored. Lazy: one sidecar in memory at a time.
    """
    for f in sorted(Path(crashes_dir).glob(CRASH_SIDECAR_GLOB)):
        # RecursionError: deeply nested JSON from a hostile crash dir.
        try:
            side = json.loads(_read_regular(f))
        except (OSError, ValueError, RecursionError) as e:
            log.warning("Skipping unreadable crash sidecar %s: %s", f, e)
            continue
        if not isinstance(side, dict):
            log.warning("Skipping crash sidecar %s: not an object", f)
            continue

        side["crash_input"] = f.with_suffix(".bin").name
        yield side


def load_crash_sidecars(crashes_dir: Path) -> list[dict[str, Any]]:
    """All of iter_crash_sidecars() as a list."""
    return list(iter_crash_sidecars(crashes_dir))


def _cluster_files(crashes_dir: Path, cluster_id: str) -> list[Path]:
    """On-disk artifacts of signature cluster *cluster_id*.

    Names are ``crash_<ts>_<cluster_id>_<san>_<err>.<ext>`` (see save_crash).
    """
    return [
        f
        for f in crashes_dir.glob(f"crash_*_{cluster_id}_*")
        if f.suffix in _CRASH_EXTS and f.name.split("_")[2] == cluster_id
    ]


def _has_full_set(files: list[Path]) -> bool:
    """Whether some base name among *files* has every artifact of _CRASH_SET."""
    by_base: dict[str, set[str]] = {}
    for f in files:
        by_base.setdefault(f.stem, set()).add(f.suffix)
    return any(exts >= _CRASH_SET for exts in by_base.values())


def _evict_crash(crashes_dir: Path, cluster_id: str, keep: str) -> None:
    """Remove the on-disk files of signature cluster *cluster_id*, sparing base name *keep*."""
    for f in _cluster_files(crashes_dir, cluster_id):
        if f.stem == keep:
            continue
        f.unlink(missing_ok=True)


def _crash_name_parts(report: SanitizerReport | None, returncode: int) -> tuple[str, str]:
    """``(error_short, sanitizer_short)`` filename fragments."""
    if report and report.is_valid():
        error_short = safe_component(report.error_type.replace("-", "")[:20])
        sanitizer_short = report.sanitizer.replace("Sanitizer", "")[:4].lower()
        return error_short, sanitizer_short
    return f"signal{signal_number(returncode)}", "sig"


def _fill_report(metadata: CrashMetadata, report: SanitizerReport | None, returncode: int) -> None:
    """Copy parsed sanitizer fields into *metadata*; raw rc when no report."""
    if not report:
        metadata.returncode = returncode
        fault = metadata.fault_addr
        signo = signal_number(returncode)
        metadata.exploitability = shim_exploitability(
            signo, metadata.shim_symbol
        ) or signal_exploitability(
            signo,
            int(fault, 16) if fault.startswith("0x") else None,
            metadata.rip,
            metadata.rsp,
            metadata.raw_stderr,
        )
    else:
        metadata.sanitizer = report.sanitizer
        metadata.error_type = report.error_type
        metadata.fault_addr = report.fault_addr
        metadata.frames = report.frames
        metadata.access_type = report.access_type
        metadata.access_size = report.access_size
        metadata.shadow_info = report.shadow_info
        metadata.alloc_frames = report.alloc_frames
        metadata.dealloc_frames = report.dealloc_frames
        metadata.exploitability = report.exploitability

    # glibc heap-hardening regression multiplier (Phrack #73 "Poor Little
    # Chunks"): a heap-metadata-corruption crash is raised one tier when the
    # runtime host glibc has dropped the little-chunk fence. Gated on the
    # runtime glibc (the allocator that ran the target), not the build-time
    # minimum. No-op unless --glibc-heap-severity populated glibc_runtime.
    #
    # Size-exact when ASAN reported a region size ("N-byte region"):
    # chunksize_from_region recovers the glibc chunksize, so a chunk outside
    # the little-chunk class (or in a class this glibc hasn't exposed) is not
    # bumped just because *some* little-chunk class is exposed on this host.
    # Falls back to the size-unaware (whole-glibc) gate otherwise -- a crash
    # with no sanitizer report, or an ASAN report with no region line.
    chunk_size = (
        chunksize_from_region(report.region_size)
        if report is not None and report.region_size is not None
        else None
    )
    metadata.exploitability = glibc_severity(
        metadata.exploitability,
        metadata.sanitizer,
        metadata.error_type,
        metadata.raw_stderr,
        metadata.glibc_runtime,
        chunk_size,
    )


# libc entry points whose abort means heap corruption (glibc malloc checks).
_HEAP_FUNCS = frozenset((
    "free", "__libc_free", "cfree", "malloc", "__libc_malloc", "calloc", "__libc_calloc",
    "realloc", "__libc_realloc", "reallocarray", "memalign", "posix_memalign",
    "aligned_alloc", "malloc_trim",
))  # fmt: skip
_SIGABRT = 6
# afl_shim.c private heap (-D__AFL_PRIVATE_HEAP=1): __afl_ph_release ->
# __afl_ph_die raises SIGABRT on a double / invalid free.
_PRIVATE_HEAP_PREFIX = "__afl_ph_"


def shim_exploitability(signo: int, shim_symbol: dict) -> str | None:
    """HIGH for an abort inside the allocator the target called, from the
    shim record; None when the record says nothing.

    direct_lite: glibc's "free(): invalid pointer" goes to the fuzzer's own
    stderr, so signal_exploitability never sees it. The libc frame right
    above the first target frame is the call the target made.
    """
    frames = shim_symbol.get("frames") if signo == _SIGABRT else None
    if not isinstance(frames, list):
        return None

    mods = [str(fr.get("module") or "") if isinstance(fr, dict) else "" for fr in frames]
    first = next((i for i, m in enumerate(mods) if m and not is_runtime_module(m)), 0)
    if first == 0 or not mods[first - 1]:
        return None
    if str(frames[first].get("function") or "").startswith(_PRIVATE_HEAP_PREFIX):
        return "HIGH"

    entry = libc_symbol(mods[first - 1], int(frames[first - 1].get("offset") or 0))
    return "HIGH" if entry in _HEAP_FUNCS else None


def _chmod(path: Path, mode: int) -> None:
    """Set a crash artifact's mode; read-only for all but the reproducer.

    A discovered crash reproducer is the only authoritative record of a
    sanitizer hit; a corpus-minimize sweep or crash-dedup that mutates an
    existing artifact silently destroys it. Locking per-file is a stronger
    guarantee than a directory-mode bit because the sidecar set can be
    added to incrementally — the directory is the writable boundary, the
    files inside it are not.
    """
    try:
        path.chmod(mode)
    except OSError as e:
        log.debug("Could not chmod %s to %o: %s", path, mode, e)
