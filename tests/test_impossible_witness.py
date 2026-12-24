"""--impossible-prune witness probe: a doomed verdict is trusted only once a
run of the patched parent shows the target compare site silent."""

import inspect
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.adapters.filesystem import hash_data
from fuzzer_tool.adapters.track_parser import conds_from_tuples
from fuzzer_tool.core.impossible import (
    WITNESS_MAX,
    CandidateSieve,
    Cause,
    Verdict,
    patched,
    site,
    witness,
)
from fuzzer_tool.services.fuzz_round import FuzzRound
from fuzzer_tool.services.report import _impossible_lines

SEED = b"MAGI\x00\x00\x00\x00FLD1\x00\x00"
DOOMED = (0, b"MAGI", b"MAGX")
FREE = (8, b"FLD1", b"FLD2")
PC = 0x401000
PIN_PC = 0x400F00
EQ_PIN = (b"MAGI", b"MAGI", PIN_PC)  # an equal compare: equal results are logged
TARGET = (b"MAGI", b"MAGX", PC)  # (needle, program-side operand, site pc)


# ── patched ──────────────────────────────────────────────────────────


def test_patched_rewrites_the_needle():
    out = patched(SEED, DOOMED)
    assert out == b"MAGX" + SEED[4:]


def test_patched_clips_past_end():
    """Adversarial: a longer replacement drops bytes past the end (as _rq_overwrite)."""
    tail = len(SEED) - 2
    out = patched(SEED, (tail, SEED[tail:], b"ZZZZ"))
    assert len(out) == len(SEED)
    assert out[tail:] == b"ZZ"


# ── site ─────────────────────────────────────────────────────────────


def test_site_first_occurrence_either_orientation():
    conds = [(b"x1", b"x2", 1), (b"MAGX", b"MAGI", PC), (b"MAGI", b"MAGX", PC + 4)]
    assert site(conds, DOOMED) == (b"MAGI", b"MAGX", PC)


def test_site_without_compare_has_no_pc():
    assert site([(b"x1", b"x2", 1)], DOOMED) == (b"MAGI", b"MAGX", None)


# ── witness ──────────────────────────────────────────────────────────


def test_witness_site_fired_refutes():
    probe = [EQ_PIN, (b"MAGX", b"MAGX", PC)]
    assert witness(probe, TARGET) is Verdict.REFUTED


def test_regression_witness_unmoved_compare_is_not_refuted():
    """fuzzgoat_tcg: 30/30 'refutations' still compared needle with repl at the
    site. The patch stayed on the path but did not feed the compare: dead,
    not a working patch (measured 2026-12-24)."""
    probe = [EQ_PIN, (b"MAGI", b"MAGX", PC)]
    assert witness(probe, TARGET) is Verdict.UNMOVED


def test_witness_one_moved_firing_refutes():
    """Adversarial: a site firing twice, once unmoved and once moved, is alive."""
    probe = [EQ_PIN, (b"MAGX", b"MAGI", PC), (b"MAGX", b"MAGX", PC)]
    assert witness(probe, TARGET) is Verdict.REFUTED


def test_witness_site_silent_confirms():
    assert witness([EQ_PIN, (b"aa", b"bb", PC + 8)], TARGET) is Verdict.CONFIRMED


def test_witness_empty_log_is_unknown():
    """A short FIFO read is no evidence."""
    assert witness([], TARGET) is Verdict.UNKNOWN


def test_witness_without_equal_compares_is_unknown():
    """Adversarial: a log holding no equal compare cannot show the patch
    succeeding (the satisfied compare may go unlogged), so silence proves nothing."""
    assert witness([(b"aa", b"bb", PC + 8)], TARGET) is Verdict.UNKNOWN


def test_witness_without_pc_uses_operand():
    nopc = (b"MAGI", b"MAGX", None)
    assert witness([EQ_PIN, (b"zz", b"MAGX", None)], nopc) is Verdict.REFUTED
    assert witness([EQ_PIN, (b"MAGI", b"MAGX", None)], nopc) is Verdict.UNMOVED
    assert witness([EQ_PIN, (b"zz", b"yy", None)], nopc) is Verdict.CONFIRMED


def test_witness_pc_beats_operand():
    """Same constant at another site does not refute: the pc names the site."""
    probe = [EQ_PIN, (b"zz", b"MAGX", PC + 8)]
    assert witness(probe, TARGET) is Verdict.CONFIRMED


# ── CandidateSieve suspects ──────────────────────────────────────────


def _sieve_with_suspect() -> tuple[CandidateSieve, str]:
    sieve = CandidateSieve(b"build")
    seed = hash_data(SEED)
    sieve.suspect(seed, SEED, DOOMED, TARGET)
    return sieve, seed


def test_suspect_is_not_eliminated():
    sieve, seed = _sieve_with_suspect()
    assert sieve.allows(seed, DOOMED)
    assert sieve.stats[Cause.DOOMED.value] == 0


def test_confirmed_suspect_is_eliminated():
    sieve, seed = _sieve_with_suspect()
    key, parent, target = sieve.next_suspect()

    sieve.settle(key, Verdict.CONFIRMED)

    assert (key, parent, target) == ((seed, *DOOMED), SEED, TARGET)
    assert not sieve.allows(seed, DOOMED)
    assert sieve.stats[Cause.DOOMED.value] == 1
    assert sieve.witness[Verdict.CONFIRMED.value] == 1


def test_refuted_suspect_stays_and_is_not_requeued():
    """Falsification: a refuted verdict never prunes, and is not re-probed."""
    sieve, seed = _sieve_with_suspect()
    key, _, _ = sieve.next_suspect()

    sieve.settle(key, Verdict.REFUTED)
    sieve.suspect(seed, SEED, DOOMED, TARGET)

    assert sieve.allows(seed, DOOMED)
    assert sieve.next_suspect() is None
    assert sieve.witness[Verdict.REFUTED.value] == 1


def test_unmoved_suspect_is_disproved():
    sieve, seed = _sieve_with_suspect()
    key, _, _ = sieve.next_suspect()

    sieve.settle(key, Verdict.UNMOVED)

    assert not sieve.allows(seed, DOOMED)
    assert sieve.stats[Cause.DISPROVED.value] == 1
    assert sieve.stats[Cause.DOOMED.value] == 0
    assert sieve.witness[Verdict.UNMOVED.value] == 1


def test_unknown_suspect_can_be_requeued():
    sieve, seed = _sieve_with_suspect()
    key, _, _ = sieve.next_suspect()

    sieve.settle(key, Verdict.UNKNOWN)
    sieve.suspect(seed, SEED, DOOMED, TARGET)

    assert sieve.allows(seed, DOOMED)
    assert sieve.next_suspect()[0] == key


def test_suspects_dedup_and_skip_eliminated():
    sieve, seed = _sieve_with_suspect()
    sieve.suspect(seed, SEED, DOOMED, TARGET)
    sieve.eliminate(seed, FREE, Cause.DISPROVED)
    sieve.suspect(seed, SEED, FREE, (b"FLD1", b"FLD2", None))

    assert sieve.next_suspect()[0] == (seed, *DOOMED)
    assert sieve.next_suspect() is None


def test_suspects_are_bounded():
    sieve = CandidateSieve(b"build")
    for i in range(WITNESS_MAX + 5):
        sieve.suspect(str(i), SEED, DOOMED, TARGET)

    keys = []
    while (item := sieve.next_suspect()) is not None:
        keys.append(item[0][0])
    assert len(keys) == WITNESS_MAX
    assert keys[0] == "5"  # oldest dropped


# ── FuzzRound wiring ─────────────────────────────────────────────────


def _round(conds, mutated=SEED) -> tuple[FuzzRound, list]:
    f = MagicMock()
    f._impossible = CandidateSieve(b"build")
    f._cmplog.last_conds = conds_from_tuples(conds)
    f._cached_taints.return_value = None
    r = FuzzRound(f, SEED)
    r._mutated = mutated
    return r, [DOOMED, FREE]


def test_doomed_match_is_suspected_not_dropped():
    pin = (b"MAGI", b"MAGI", 4, 0, PIN_PC)
    target = (b"MAGI", b"MAGX", 4, -1, PC)
    r, matches = _round([pin, target])

    r._prune_impossible(matches)

    assert matches == [DOOMED, FREE]
    key, parent, tgt = r._f._impossible.next_suspect()
    assert key == (hash_data(SEED), *DOOMED)
    assert (parent, tgt) == (SEED, TARGET)


def _witness_round(probe_conds) -> FuzzRound:
    r, _ = _round([])
    r._f._impossible.suspect(hash_data(SEED), SEED, DOOMED, TARGET)
    pairs = [(c[0], c[1]) for c in probe_conds]
    r._f._i2s_probe.return_value = pairs
    r._f._cmplog.last_conds = conds_from_tuples(probe_conds)
    return r


def test_witness_confirms_and_prunes():
    r = _witness_round([(b"MAGI", b"MAGI", 4, 0, PIN_PC)])

    r._witness_doomed()

    r._f._i2s_probe.assert_called_once_with(patched(SEED, DOOMED))
    assert not r._f._impossible.allows(hash_data(SEED), DOOMED)


def test_witness_refutes_and_keeps():
    r = _witness_round([(b"MAGI", b"MAGI", 4, 0, PIN_PC), (b"MAGX", b"MAGX", 4, 0, PC)])

    r._witness_doomed()

    assert r._f._impossible.allows(hash_data(SEED), DOOMED)
    assert r._f._impossible.witness[Verdict.REFUTED.value] == 1


def test_witness_empty_probe_is_unknown():
    """Adversarial: an empty drain leaves last_conds stale; it must not be read."""
    r = _witness_round([])
    r._f._cmplog.last_conds = conds_from_tuples([(b"MAGI", b"MAGI", 4, 0, PIN_PC)])

    r._witness_doomed()

    assert r._f._impossible.allows(hash_data(SEED), DOOMED)
    assert r._f._impossible.witness[Verdict.UNKNOWN.value] == 1


@pytest.mark.parametrize("sieve", [None, CandidateSieve(b"build")])
def test_witness_idle_runs_nothing(sieve):
    """Off, or nothing suspected: no exec."""
    r, _ = _round([])
    r._f._impossible = sieve
    r._witness_doomed()
    r._f._i2s_probe.assert_not_called()


def test_witness_runs_before_execute():
    """The probe overwrites the coverage map: it must precede this round's exec."""
    src = inspect.getsource(FuzzRound._steps)
    assert src.index("self._witness_doomed()") < src.index("self._execute()")


def test_report_lists_witness_counts():
    f = MagicMock()
    f._impossible, _ = _sieve_with_suspect()
    key, _, _ = f._impossible.next_suspect()
    f._impossible.settle(key, Verdict.REFUTED)

    line = _impossible_lines(f)[1]

    assert "refuted=1" in line and "confirmed=0" in line
