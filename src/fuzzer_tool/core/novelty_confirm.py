"""Decide which of an execution's "new" edges reproduce (handover F2).

An execution can report edge ids that no later execution of the same input
reproduces. On the default path (one persistent table, ASLR off) about 6.5%
of executions carry some, they make up 12-18% of the "new coverage"
successes, and they are most of the singleton edges. Every scheduler that
reads rarity or credits an operator for a discovery reads them.

The evidence that an id is real is that it fires again. :func:`confirm` takes
the original execution's edge set and one rerun and keeps the intersection.
It never adopts an id only the rerun saw: F2 also loses real ids on the first
run, but those are not novelty this execution demonstrated.

Pure: no I/O, no shared memory. The caller runs the rerun.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

# --cov-retry upper bound: each retry is one extra exec per new-coverage event.
COV_RETRY_MAX = 16


@dataclass(frozen=True)
class Confirmation:
    edge_ids: frozenset[int]  # original & every rerun
    phantoms: frozenset[int]  # original - reproduced
    has_new: bool  # novelty that survives confirmation
    variable: frozenset[int] = frozenset()  # union - intersection (Jackalope "variable")


def confirm(
    has_new: bool,
    new_ids: frozenset[int],
    old_bucket_novel: bool,
    edge_ids: Collection[int],
    rerun_ids: Collection[int],
    primer_ids: Collection[int] = (),
) -> Confirmation:
    """Confirm one execution's novelty against one rerun.

    ``new_ids`` are the ids the scan saw for the first time;
    ``old_bucket_novel`` says a previously seen edge reached a new hit-count
    bucket. Those are the only two things that make ``has_new`` true, so it
    survives when either a new id reproduced or the bucket event happened. A
    bucket event on an already-seen edge does not depend on a new id, which is
    why a phantom beside it must not withdraw it. With no new id the verdict is
    left as reported.

    ``primer_ids`` (Revizor's priming check) are the ids of the unchanged
    parent run right after the input. A new id the parent also hits came
    from state the input left behind, not from its bytes: never seen before,
    yet reached by bytes that never reached it. It is withdrawn like a phantom.
    """
    original = frozenset(edge_ids)
    primed = new_ids & frozenset(primer_ids)
    reproduced = (original & frozenset(rerun_ids)) - primed
    # No new id at all means the cause is not an id, so there is nothing to withdraw.
    still_new = has_new and (bool(new_ids & reproduced) or old_bucket_novel or not new_ids)
    return Confirmation(reproduced, original - reproduced, still_new)


def stable_split(runs: Sequence[Collection[int]]) -> tuple[frozenset[int], frozenset[int]]:
    """Split runs of one input into ``(stable, variable)`` edge ids.

    stable = in every run; variable = in some run but not all.
    Example: {1,2,3}, {1,2,4} -> ({1,2}, {3,4}).
    """
    sets = [frozenset(r) for r in runs]
    if not sets:
        return frozenset(), frozenset()

    stable = frozenset.intersection(*sets)
    return stable, frozenset().union(*sets) - stable


def confirm_runs(
    has_new: bool,
    new_ids: frozenset[int],
    old_bucket_novel: bool,
    edge_ids: Collection[int],
    reruns: Sequence[Collection[int]],
    primer_ids: Collection[int] = (),
) -> Confirmation:
    """:func:`confirm` against N reruns (Jackalope ``-coverage_retry``).

    An id is confirmed only when the original and every rerun hit it. Ids a
    rerun saw alone are reported in ``variable`` and never adopted. No reruns
    changes nothing; one rerun equals :func:`confirm`.
    """
    stable, variable = stable_split([edge_ids, *reruns])
    return replace(
        confirm(has_new, new_ids, old_bucket_novel, edge_ids, stable, primer_ids), variable=variable
    )
