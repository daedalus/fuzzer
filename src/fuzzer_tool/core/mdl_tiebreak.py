"""MDL parsimony tie-breaker for coverage-tied admissions.

Icecuber's top-3 rule port (survey handover_arc_solver_survey_2026-12-02.md
§4 P2): among candidates that tie on fit — here, a near-duplicate newcomer
whose edges are all already covered by its cluster — prefer the
representation with fewer pieces, measured as the PPMD compressed ratio
the corpus-compression analyzer already computes.

The tie-break is selection-directional only: it may swap a strictly
better-compressing newcomer in for the incumbent it duplicates, but only
when evicting that incumbent loses no edge (the Poisson gate's own safety
valve, applied to the incumbent). It never prunes beyond the swap and
never rejects anything the gate would have admitted — the analyzer's
novelty direction (poorly compressing = diverse) is untouched; parsimony
speaks only on exact coverage ties.
"""

from __future__ import annotations

from typing import Any


class MdlTiebreak:
    """Compressed-size preference between coverage-tied candidates.

    Args:
        compressor: ``CorpusCompressor`` instance (the PPMD oracle). Its
            digest-keyed LRU bounds the cost; the ratio is over the first
            64 KiB of each seed.
    """

    def __init__(self, compressor: Any) -> None:
        self._comp = compressor

    def prefers(self, candidate: bytes, incumbent: bytes) -> bool:
        """True when *candidate* compresses strictly better than
        *incumbent* — the corpus's compressed size would drop by holding
        the candidate instead of the incumbent."""
        if self._comp is None or not getattr(self._comp, "enabled", False):
            return False
        ratio = self._comp.compute_seed_ratio
        return bool(ratio(candidate) < ratio(incumbent))
