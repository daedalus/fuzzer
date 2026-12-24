"""--impossible-prune wiring: CLI -> Fuzzer -> FuzzRound._find_matches -> state."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from fuzzer_tool.adapters.filesystem import hash_data
from fuzzer_tool.adapters.track_parser import conds_from_tuples
from fuzzer_tool.core.impossible import CandidateSieve, Cause, Verdict
from fuzzer_tool.services.fuzz_round import FuzzRound
from fuzzer_tool.services.fuzzer import Fuzzer
from tests import test_commands_extended

SEED = b"MAGI\x00\x00\x00\x00FLD1\x00\x00"
PIN = (b"MAGI", b"MAGI", 4, 0, None)
DOOMED = (0, b"MAGI", b"MAGX")  # rewrites the pinned header
FREE = (8, b"FLD1", b"FLD2")  # touches unpinned bytes


def _fuzzer(tmp: str, **kw) -> Fuzzer:
    with patch("os.access", return_value=True):
        return Fuzzer(
            target="/bin/true",
            corpus_dir=str(Path(tmp) / "corpus"),
            crashes_dir=str(Path(tmp) / "crashes"),
            max_len=256,
            timeout=1,
            **kw,
        )


@pytest.fixture
def fuzzer():
    with tempfile.TemporaryDirectory(prefix="impossible_") as tmp:
        yield _fuzzer(tmp, impossible_prune=True)


def _round(conds, mutated=SEED, matches=(DOOMED, FREE)) -> tuple[FuzzRound, list]:
    f = MagicMock()
    f._impossible = CandidateSieve(b"build")
    f._cmplog.last_conds = conds_from_tuples(conds)
    f._cached_taints.return_value = None
    r = FuzzRound(f, SEED)
    r._mutated = mutated
    return r, list(matches)


# ── FuzzRound ────────────────────────────────────────────────────────


def test_doomed_match_is_dropped_and_remembered():
    """Doomed waits as a suspect; once a witness confirms it, it is dropped."""
    target = (b"MAGI", b"MAGX", 4, -1, None)
    free = (b"FLD1", b"FLD2", 4, -1, None)
    r, matches = _round([PIN, target, free])

    r._prune_impossible(matches)
    assert matches == [DOOMED, FREE]

    sieve = r._f._impossible
    key, _, _ = sieve.next_suspect()
    sieve.settle(key, Verdict.CONFIRMED)
    r._prune_impossible(matches)

    assert matches == [FREE]
    assert not sieve.allows(hash_data(SEED), DOOMED)
    assert sieve.stats[Cause.DOOMED.value] == 1


def test_disproved_match_is_dropped():
    mutated = SEED[:8] + b"FLD2" + SEED[12:]
    r, matches = _round([(b"FLD1", b"FLD2", 4, -1, None)], mutated=mutated)

    r._prune_impossible(matches)

    assert matches == [DOOMED]
    assert r._f._impossible.stats[Cause.DISPROVED.value] == 1


def test_sieved_match_stays_out():
    """A match re-found later (SMT pass) is filtered without fresh evidence."""
    r, matches = _round([])
    r._f._impossible.eliminate(hash_data(SEED), FREE, Cause.DISPROVED)

    r._prune_impossible(matches)

    assert matches == [DOOMED]


def test_no_evidence_keeps_every_match():
    """Falsification: without a contradiction nothing is pruned."""
    r, matches = _round([(b"FLD1", b"FLD2", 4, -1, None)])
    r._prune_impossible(matches)
    assert matches == [DOOMED, FREE]


def test_round_without_sieve():
    r, matches = _round([PIN, (b"MAGI", b"MAGX", 4, -1, None)])
    r._f._impossible = None
    r._prune_impossible(matches)
    assert matches == [DOOMED, FREE]


@pytest.mark.parametrize("collect", [True, False])
def test_prunes_on_collect_rounds_only(collect):
    """Records are this exec's only on collect rounds (_gate_records)."""
    r, _ = _round([])
    r._meta = {"redqueen_matches": [DOOMED]}
    r._collect_now = collect
    r._f._cmplog.pending_new_pairs.return_value = []
    r._f._smt_solver = None
    r._f._path_solver = None
    with patch.object(FuzzRound, "_prune_impossible") as prune:
        r._find_matches()
    assert prune.called is collect


# ── Fuzzer ───────────────────────────────────────────────────────────


def test_fuzzer_builds_sieve_only_when_asked(fuzzer):
    assert isinstance(fuzzer._impossible, CandidateSieve)
    with tempfile.TemporaryDirectory(prefix="impossible_off_") as tmp:
        assert _fuzzer(tmp)._impossible is None


def test_no_cmplog_disables_sieve():
    with tempfile.TemporaryDirectory(prefix="impossible_nocmp_") as tmp:
        f = _fuzzer(tmp, impossible_prune=True, cmplog=False)
    assert f._impossible is None


def test_sieve_survives_resume():
    with tempfile.TemporaryDirectory(prefix="impossible_resume_") as tmp:
        f = _fuzzer(tmp, impossible_prune=True)
        f._impossible.eliminate("seed", FREE, Cause.DOOMED)
        f._save_learned()
        assert f._state_store.save()

        again = _fuzzer(tmp, impossible_prune=True, resume=True)
        assert not again._impossible.allows("seed", FREE)


@pytest.mark.parametrize("flag", [True, False])
def test_cli_flag_reaches_fuzzer(monkeypatch, tmp_path, flag):
    from fuzzer_tool.cli.commands import cmd_fuzz

    args = test_commands_extended.TestCmdFuzzConstruction()._make_default_args(tmp_path)
    args.impossible_prune = flag
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", fake)
    assert cmd_fuzz(args) == 0
    assert seen["impossible_prune"] is flag


def test_cli_parses_flag():
    from fuzzer_tool.cli.commands import _build_parser

    args = _build_parser().root.parse_args(["fuzz", "/bin/true", "--impossible-prune"])
    assert args.impossible_prune is True


def test_report_lines():
    from fuzzer_tool.services.report import _impossible_lines

    f = MagicMock()
    f._impossible = None
    assert _impossible_lines(f) == []

    f._impossible = CandidateSieve(b"build")
    f._impossible.eliminate("s", FREE, Cause.DOOMED)
    text = "\n".join(_impossible_lines(f))
    assert "Impossible prune" in text
    assert f"{Cause.DOOMED.value}=1" in text
