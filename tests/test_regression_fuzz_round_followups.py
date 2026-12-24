"""Regressions for bugs carried into FuzzRound from the old fuzz_one.

1. ``runner._lib.__cmplog_reset()`` / ``__tracecmp_flush()`` written inside a
   class body are name-mangled (``_FuzzRound__cmplog_reset``), so the shim
   call never ran and the swallowed AttributeError hid it.
2. ``_smt_sample`` reset ``_smt_found`` per sampled pair: a later unsolved
   pair erased an earlier hit, so ``smt_solver`` lost credit.
3. ``_find_matches`` ran the SMT/concolic/path-negation miners every round:
   on ffmpeg ``--hail-mary`` that is ~30% of samples (per-byte Z3 model
   build + ``_locate`` rescans) for a cmplog pool that only changes on
   collect rounds. Miners are gated on ``_collect_now`` like the learners.
"""

import collections
from types import SimpleNamespace
from unittest.mock import MagicMock

from fuzzer_tool.services.fuzz_round import FuzzRound
from fuzzer_tool.services.fuzzer import Fuzzer

_RESET = "__cmplog_reset"
_FLUSH = "__tracecmp_flush"


def _lib_with(*symbols: str) -> SimpleNamespace:
    """Stand-in CDLL exposing the unmangled shim symbols."""
    lib = SimpleNamespace()
    for name in symbols:
        setattr(lib, name, MagicMock(name=name))
    return lib


def _runner(lib, direct_lite: bool = True) -> SimpleNamespace:
    return SimpleNamespace(direct_lite=direct_lite, _lib=lib)


# ── 1. Name mangling ─────────────────────────────────────────────────


def _rewind(f, collected: bool) -> None:
    # The shim call lives on Fuzzer; bind it to the stand-in.
    f._rewind_cmplog_shim = lambda: Fuzzer._rewind_cmplog_shim(f)
    rnd = FuzzRound(f, b"seed")
    rnd._collect_now = collected
    rnd._rewind_shim()


def test_regression_rewind_shim_calls_cmplog_reset():
    lib = _lib_with(_RESET)
    f = SimpleNamespace(_inprocess_runner=_runner(lib))

    _rewind(f, collected=True)

    getattr(lib, _RESET).assert_called_once_with()


def test_rewind_shim_keeps_uncollected_records():
    """Adversarial: the shim truncates, so it must only run after Python read.

    collect_tokens() runs every 1/5/20 rounds; resetting on a skipped round
    would discard the records it has not read yet.
    """
    lib = _lib_with(_RESET)
    f = SimpleNamespace(_inprocess_runner=_runner(lib))

    _rewind(f, collected=False)

    getattr(lib, _RESET).assert_not_called()


def test_regression_reset_cmplog_calls_tracecmp_flush():
    lib = _lib_with(_FLUSH)
    f = SimpleNamespace(_cmplog=MagicMock(), _inprocess_runner=_runner(lib))

    Fuzzer._reset_cmplog(f)

    getattr(lib, _FLUSH).assert_called_once_with()


def test_rewind_shim_skips_without_direct_lite():
    """Falsification: subprocess mode must not touch the shim."""
    lib = _lib_with(_RESET)
    f = SimpleNamespace(_inprocess_runner=_runner(lib, direct_lite=False))

    _rewind(f, collected=True)

    getattr(lib, _RESET).assert_not_called()


def test_rewind_shim_tolerates_missing_symbol():
    """Adversarial: a target built without cmplog exports no reset symbol."""
    f = SimpleNamespace(_inprocess_runner=_runner(_lib_with()))

    _rewind(f, collected=True)  # must not raise


# ── 2. SMT hit survives later misses ─────────────────────────────────


class _NoShuffle:
    """Keeps the sample in pair order so the scripted solver lines up."""

    def shuffle(self, seq):
        return None


def _smt_round(mutated: bytes, pairs, results) -> FuzzRound:
    solver = MagicMock(queries_attempted=0, queries_solved=0)
    solver.solve_cmplog_pair.side_effect = list(results)
    cmplog = MagicMock(pairs=list(pairs))
    f = SimpleNamespace(_smt_solver=solver, _cmplog=cmplog, _rng=_NoShuffle())
    # The scan reads the parent (matches replay on it); the mutant equals it here.
    rnd = FuzzRound(f, mutated)
    rnd._mutated = mutated
    return rnd


def test_regression_smt_hit_survives_later_miss():
    hit = (b"AB", b"QQ")  # b"AB" occurs in the mutant
    miss = (b"CD", b"RR")
    solved = {"solved_bytes": b"ZZ"}
    rnd = _smt_round(b"xxABxx", [hit, miss], [solved, None])
    matches: list = []

    rnd._smt_sample(matches, set())

    assert rnd._smt_found is True
    assert matches == [(b"xxABxx".index(b"AB"), b"AB", b"ZZ")]


def test_smt_found_false_when_nothing_matches():
    """Falsification: no solved operand in the mutant → no credit."""
    rnd = _smt_round(b"xxxxxx", [(b"AB", b"QQ")], [{"solved_bytes": b"ZZ"}])
    matches: list = []

    rnd._smt_sample(matches, set())

    assert rnd._smt_found is False
    assert matches == []


def test_smt_scans_op_b_after_an_earlier_hit():
    """Adversarial: an earlier hit must not stop op_b being scanned later."""
    first = (b"AB", b"QQ")
    second = (b"NO", b"CD")  # only op_b occurs
    solved = {"solved_bytes": b"ZZ"}
    mutated = b"ABxxCD"
    rnd = _smt_round(mutated, [first, second], [solved, solved])
    matches: list = []

    rnd._smt_sample(matches, set())

    assert (mutated.index(b"CD"), b"CD", b"ZZ") in matches


# ── 3. Miners only on collect rounds ─────────────────────────────────


def _mining_round(collect_now: bool):
    solver = MagicMock(queries_attempted=0, queries_solved=0)
    solver.mod_solving_mode = "concolic"
    solver.concolic_trace.has_entries.return_value = True
    solver.solve_cmplog_pair.return_value = {"solved_bytes": b"ZZ"}
    solver.solve_concolic.return_value = b"SOLVED!"
    path_solver = MagicMock()
    path_solver.solve_first.return_value = b"NEGATED"
    cmplog = SimpleNamespace(
        pairs=[(b"AB", b"QQ")],
        pair_pc=lambda a, b: None,
        branch_records=lambda: [(b"AB", b"QQ", 1, 2, None)],
    )
    f = SimpleNamespace(
        _smt_solver=solver,
        _path_solver=path_solver,
        _cmplog=cmplog,
        _rng=_NoShuffle(),
        _cached_taints=lambda data: None,
        _smt_candidates=collections.deque(),
    )
    rnd = FuzzRound(f, b"seed")
    rnd._mutated = b"xxABxx"
    rnd._collect_now = collect_now
    return rnd, solver, path_solver


def test_miners_run_on_collect_round():
    """Control: on a collect round the gate must let every miner run."""
    rnd, solver, path_solver = _mining_round(collect_now=True)

    rnd._find_matches()

    solver.solve_cmplog_pair.assert_called()
    solver.solve_concolic.assert_called_once_with(b"xxABxx")
    path_solver.solve_first.assert_called_once()


def test_regression_miners_skip_non_collect_round():
    """Falsification: no new records arrive off collect rounds, so no Z3."""
    rnd, solver, path_solver = _mining_round(collect_now=False)

    rnd._find_matches()

    solver.solve_cmplog_pair.assert_not_called()
    solver.solve_concolic.assert_not_called()
    path_solver.solve_first.assert_not_called()


def test_miners_run_once_per_collect_cadence():
    """Adversarial: 20 skipped rounds then one collect runs miners once."""
    rnd, solver, path_solver = _mining_round(collect_now=False)

    for _ in range(20):
        rnd._find_matches()
    assert solver.solve_concolic.call_count == 0

    rnd._collect_now = True
    rnd._find_matches()

    assert solver.solve_concolic.call_count == 1
    assert path_solver.solve_first.call_count == 1
