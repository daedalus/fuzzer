"""Redqueen matches carried the mutant's offsets but replay on the parent.

``_redqueen_scan`` found needles in ``self._mutated`` and stored
``(offset, needle, repl)`` in the parent's ``seed_meta``. ``_rq_replay_matches``
applies a match only where ``buf[off:end] == needle`` on a parent copy, so a
mutant offset rarely held: on fuzzgoat_read_tcg.so (5k execs, -s 1) 0 of 6815
stored needles sat at their offset in the parent, 240 in the mutant.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from fuzzer_tool.services.fuzz_round import FuzzRound

OPERAND = b"ABCD"
REPL = b"WXYZ"
PARENT = b"..ABCD...."
MUTANT = b"xxxx..ABCD...."  # 4 bytes inserted: the operand moved


def _scan(parent: bytes, mutant: bytes, taints=None) -> tuple[MagicMock, list]:
    f = MagicMock()
    f._cached_taints.return_value = taints
    f._cmplog.pending_new_pairs.return_value = [(OPERAND, REPL)]
    r = FuzzRound(f, parent)
    r._meta = {}
    r._mutated = mutant
    matches: list = []
    r._redqueen_scan(matches, set())
    return f, matches


def test_regression_redqueen_parent_offsets():
    """Offsets index the parent, where the match is replayed."""
    _, matches = _scan(PARENT, MUTANT)

    assert matches == [(PARENT.index(OPERAND), OPERAND, REPL)]
    off, needle, _ = matches[0]
    assert PARENT[off : off + len(needle)] == needle


def test_needle_only_in_mutant_is_not_stored():
    """Falsification: the parent lacks the needle, so no replay can apply it."""
    _, matches = _scan(b"..........", MUTANT)
    assert matches == []


def test_taints_are_the_parents():
    """Colorization taints are cached per seed: look them up by the parent."""
    f, _ = _scan(PARENT, MUTANT)
    f._cached_taints.assert_called_once_with(PARENT)


def test_parent_taint_drops_occurrence():
    """Adversarial: a taint over the parent's occurrence drops that match."""
    start = PARENT.index(OPERAND)
    taint = SimpleNamespace(start=start, end=start + len(OPERAND) - 1)
    _, matches = _scan(PARENT, MUTANT, [taint])
    assert matches == []


def test_smt_solution_offsets_index_the_parent():
    """The SMT pass scans with the same helper: parent offsets too."""
    f = MagicMock()
    f._cmplog.pairs = [(OPERAND, REPL)]
    f._cmplog.pair_pc.return_value = None
    f._smt_solver.queries_attempted = 0
    f._smt_solver.solve_cmplog_pair.return_value = {"solved_bytes": b"SOLV"}
    r = FuzzRound(f, PARENT)
    r._mutated = MUTANT
    matches: list = []

    r._smt_sample(matches, set())

    assert matches == [(PARENT.index(OPERAND), OPERAND, b"SOLV")]
