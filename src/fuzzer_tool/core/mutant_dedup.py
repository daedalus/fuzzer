"""Per-seed ring of already-rejected mutant outputs (pre-exec dedup).

The icecuber DAG-dedup port: his solver hashed every intermediate image and
skipped recomputing a duplicate; Larchenko dropped equivalent
representations producing identical results. The fuzzer twin hashes the
post-mutation buffer *before* the exec and re-rolls when those exact bytes
were already produced from the same base seed and already bought nothing::

    parent ─op1─>  bytes X   exec, no new coverage -> rejected, ringed
    parent ─op2─>  bytes X   ring hit -> re-roll, exec saved

Distinct from the exec bloom (``Fuzzer._exec_bloom``), which dedups
*executions* globally and is generational -- it resets once its capacity
absorbs, so an early rejected output re-executes after every reset. The
ring is per-parent, never resets, and catches the give-up path too. Distinct
from seed dedup (whole-corpus identity): the ring is per-parent scoping --
identical bytes from a different parent stay the bloom's business.

Keys are ``hash64`` (CRC32 | Adler32): a process-local table key, no
persistence contract. Cost ~2.6 us per 4 KiB against a ~1.5 ms exec, paid
only on the flag. Not persisted: a resumed run re-earns its rings.

Diagnostic only. Memory bounded (Hard Rule 54): ``MAX_PARENTS`` seeds'
rings, ``MAX_PER_PARENT`` rejected outputs each, FIFO within a parent, LRU
across parents.
"""

from __future__ import annotations

from collections import deque

from fuzzer_tool.core.hashing import hash64

#: Parent seeds whose rings are kept. The corpus can hold tens of thousands
#: of seeds but only the recently-fuzzed ones matter; LRU eviction below.
MAX_PARENTS = 64

#: Rejected outputs remembered per parent (FIFO). Enough to cover a
#: stall-recovery stretch on one seed without unbounded growth.
MAX_PER_PARENT = 256


class MutantDedup:
    """Ring of rejected mutant outputs, keyed by parent seed.

    ``note_reject(parent, mutant)`` after a round that bought nothing;
    ``is_repeat(parent, mutant)`` in the pre-exec dedup path.
    """

    def __init__(self, max_parents: int = MAX_PARENTS, max_per_parent: int = MAX_PER_PARENT):
        if max_parents <= 0 or max_per_parent <= 0:
            raise ValueError("max_parents and max_per_parent must be positive")
        self._max_parents = max_parents
        self._max_per_parent = max_per_parent
        # parent key -> FIFO deque of rejected-output keys; dict order is
        # LRU order (re-touched parents move to the end).
        self._rings: dict[int, deque[int]] = {}

    def note_reject(self, parent: bytes, mutant: bytes) -> None:
        """Record that *mutant* ran from *parent* and bought nothing."""
        pkey = hash64(parent)
        ring = self._rings.pop(pkey, None)
        if ring is None:
            if len(self._rings) >= self._max_parents:
                self._rings.pop(next(iter(self._rings)))
            ring = deque(maxlen=self._max_per_parent)
        # Insertion (re-)insertion at the end is the LRU touch; the deque's
        # maxlen keeps each ring FIFO-bounded on its own.
        self._rings[pkey] = ring
        ring.append(hash64(mutant))

    def is_repeat(self, parent: bytes, mutant: bytes) -> bool:
        """True when *mutant*'s bytes from *parent* were already rejected."""
        ring = self._rings.get(hash64(parent))
        return hash64(mutant) in ring if ring is not None else False

    def __len__(self) -> int:
        """Number of parents with a live ring (the memory-bound surface)."""
        return len(self._rings)
