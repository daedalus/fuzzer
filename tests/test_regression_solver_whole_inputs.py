"""Concolic / path-negate solutions were stored as parent patches that never fire.

``_concolic`` and ``_path_negate`` appended ``(0, mutant, solution)`` to the
parent's redqueen matches. Replay applies a match only where the parent copy
starts with ``needle``, i.e. the whole mutant, so a solution almost never ran.
A solution is a whole input solved for the mutant: it is now queued on
``Fuzzer._smt_candidates`` and run verbatim by ``mutate()``, like
``--i2s-fixpoint`` candidates.
"""

import collections
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fuzzer_tool.services.fuzz_round import SMT_QUEUE_MAX, FuzzRound
from fuzzer_tool.services.fuzzer import Fuzzer

PARENT = b"seed"
MUTANT = b"xxABxx"
SOLVED = b"SOLVED!"


def _round(concolic=None, negated=None) -> tuple[FuzzRound, SimpleNamespace]:
    solver = MagicMock(queries_failed=0, queries_solved=0, batch_solved=0)
    solver.mod_solving_mode = "concolic"
    solver.concolic_trace.has_entries.return_value = True
    solver.solve_concolic.return_value = concolic
    path_solver = MagicMock()
    path_solver.solve_first.return_value = negated
    f = SimpleNamespace(
        _smt_solver=solver,
        _path_solver=path_solver,
        _cmplog=MagicMock(),
        _smt_candidates=collections.deque(maxlen=SMT_QUEUE_MAX),
    )
    r = FuzzRound(f, PARENT)
    r._mutated = MUTANT
    return r, f


NEGATED = b"NEGATED"
_RECORDS = "fuzzer_tool.core.path_constraints.records_from_collector"


def test_regression_solutions_are_queued_not_matched():
    """Neither solution lands in the parent's matches; both are queued."""
    r, f = _round(concolic=SOLVED, negated=NEGATED)
    r._meta = {}
    r._collect_now = True

    with (
        patch.object(FuzzRound, "_redqueen_scan"),
        patch.object(FuzzRound, "_smt_sample"),
        patch.object(FuzzRound, "_prune_impossible"),
        patch(_RECORDS, return_value=[1]),
    ):
        r._find_matches()

    assert r._meta["redqueen_matches"] == []
    assert list(f._smt_candidates) == [SOLVED, NEGATED]
    assert r._smt_found is True


def test_no_new_input_queues_nothing():
    """Falsification: a solution equal to the mutant, or none, is not a candidate."""
    r, f = _round(concolic=MUTANT, negated=None)

    r._concolic()
    with patch(_RECORDS, return_value=[1]):
        r._path_negate()

    assert not f._smt_candidates
    assert r._smt_found is False


def test_queue_is_bounded():
    """Adversarial: a solver that answers every round cannot grow memory."""
    r, f = _round(concolic=SOLVED)
    for i in range(SMT_QUEUE_MAX + 5):
        r._f._smt_solver.solve_concolic.return_value = SOLVED + bytes([i])
        r._concolic()

    assert len(f._smt_candidates) == SMT_QUEUE_MAX
    assert f._smt_candidates[-1] == SOLVED + bytes([SMT_QUEUE_MAX + 4])


@pytest.fixture
def fuzzer():
    with tempfile.TemporaryDirectory(prefix="smt_candidates_") as tmp:
        with patch("os.access", return_value=True):
            f = Fuzzer(
                target="/bin/true",
                corpus_dir=str(Path(tmp) / "corpus"),
                crashes_dir=str(Path(tmp) / "crashes"),
                max_len=256,
                timeout=1,
            )
        yield f


def test_mutate_runs_candidate_verbatim_without_op_credit(fuzzer):
    fuzzer._smt_candidates.append(SOLVED)
    fuzzer._last_ops_used = ["stale_op"]

    assert fuzzer.mutate(b"any seed") == SOLVED
    assert fuzzer._last_ops_used == []
    assert not fuzzer._smt_candidates


def test_mutate_without_candidates_mutates(fuzzer):
    """Control: an empty queue leaves the normal mutation path in charge."""
    assert not fuzzer._smt_candidates
    fuzzer.mutate(b"any seed")
    assert not fuzzer._smt_candidates
