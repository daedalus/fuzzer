"""``--cov-retry N``: stable-only corpus admission and stable-preserving trim.

Jackalope (``-coverage_retry``) reruns every new-coverage sample N times,
keeps the intersection ("stable") and reports the rest as "variable". Here
the original run plus N reruns must agree on an id before it counts, and
``--trim-new-coverage`` ignores the variable ids when it compares a cut's
trace with the seed's.
"""

from __future__ import annotations

import ast
import inspect
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from fuzzer_tool.adapters.filesystem import save_to_corpus
from fuzzer_tool.core.novelty_confirm import (
    COV_RETRY_MAX,
    Confirmation,
    confirm,
    confirm_runs,
    stable_split,
)
from fuzzer_tool.services.corpus_manager import CorpusManager


def _runs(has_new=True, new=(), old_bucket=False, orig=(), reruns=()):
    return confirm_runs(has_new, frozenset(new), old_bucket, orig, reruns)


class TestStableSplit:
    def test_intersection_and_variable(self):
        stable, variable = stable_split([{1, 2, 3}, {1, 2, 4}, {1, 2, 3}])
        assert stable == {1, 2}
        assert variable == {3, 4}

    def test_identical_runs_have_no_variable_ids(self):
        # A/A control (Hard Rule 46): a broken oracle would invent variance.
        stable, variable = stable_split([{1, 2}, {1, 2}, {1, 2}])
        assert stable == {1, 2} and variable == frozenset()

    def test_no_runs(self):
        assert stable_split([]) == (frozenset(), frozenset())

    def test_single_run_is_all_stable(self):
        assert stable_split([{5, 6}]) == ({5, 6}, frozenset())

    def test_empty_run_empties_the_stable_set(self):
        stable, variable = stable_split([{1, 2}, set(), {1}])
        assert stable == frozenset() and variable == {1, 2}


class TestConfirmRuns:
    def test_one_rerun_equals_confirm(self):
        # Control: N=1 must be the existing single-rerun gate.
        new, orig, rerun = frozenset({8, 9}), {1, 8, 9}, {1, 8}
        a = confirm_runs(True, new, False, orig, [rerun])
        b = confirm(True, new, False, orig, rerun)
        assert (a.edge_ids, a.phantoms, a.has_new) == (b.edge_ids, b.phantoms, b.has_new)

    def test_id_missing_from_one_of_three_reruns_is_withdrawn(self):
        c = _runs(new={9}, orig={1, 9}, reruns=[{1, 9}, {1}, {1, 9}])
        assert c.has_new is False
        assert c.phantoms == {9}
        assert c.edge_ids == {1}

    def test_id_in_every_run_is_confirmed(self):
        c = _runs(new={9}, orig={1, 9}, reruns=[{1, 9}, {1, 9}, {1, 9}])
        assert c.has_new is True and c.phantoms == frozenset()

    def test_last_rerun_alone_can_withdraw(self):
        c = _runs(new={9}, orig={9}, reruns=[{9}] * 4 + [set()])
        assert c.has_new is False and c.phantoms == {9}

    def test_variable_includes_ids_only_a_rerun_saw(self):
        c = _runs(new={9}, orig={1, 9}, reruns=[{1, 9, 5}, {1, 9}])
        assert c.variable == {5}
        assert 5 not in c.edge_ids  # never adopted

    def test_mixed_ids_keep_the_stable_one(self):
        c = _runs(new={8, 9}, orig={1, 8, 9}, reruns=[{1, 8, 9}, {1, 8}])
        assert c.has_new is True and c.phantoms == {9} and c.edge_ids == {1, 8}

    def test_bucket_novelty_survives_flaky_neighbour(self):
        c = _runs(new={9}, old_bucket=True, orig={1, 9}, reruns=[{1}, {1, 9}])
        assert c.has_new is True and c.phantoms == {9}

    def test_no_reruns_changes_nothing(self):
        c = _runs(new={9}, orig={1, 9}, reruns=[])
        assert c.has_new is True and c.phantoms == frozenset() and c.variable == frozenset()

    def test_result_is_a_confirmation(self):
        assert isinstance(_runs(orig={1}, reruns=[{1}]), Confirmation)

    @pytest.mark.parametrize(
        "orig,reruns",
        [
            ({1, 2, 3}, [{2, 3, 4}, {3}]),
            ({5}, [{5}, {5}]),
            (set(), [{1}, {1}]),
            ({1, 2}, [set(), {1, 2}]),
        ],
    )
    def test_partition_invariants(self, orig, reruns):
        c = _runs(new=set(orig), orig=orig, reruns=reruns)
        assert c.edge_ids | c.phantoms == frozenset(orig)
        assert c.edge_ids.isdisjoint(c.phantoms)
        assert all(c.edge_ids <= frozenset(r) for r in reruns)

    def test_large_sets(self):
        big = set(range(100_000))
        c = _runs(new={7}, orig=big, reruns=[big, big - {7}])
        assert c.has_new is False and c.phantoms == {7}


class _Shm:
    """Scripted runs: ``advance`` moves to the next, the last one repeats."""

    def __init__(self, runs, new=(), old_bucket=False):
        self._runs = list(runs)
        self._i = 0
        self.last_new_ids = frozenset(new)
        self.last_old_bucket_novel = old_bucket
        self.rejected: set[int] = set()
        self.reruns = 0

    def advance(self):
        self._i = min(self._i + 1, len(self._runs) - 1)
        self.reruns += 1

    def get_edge_ids(self):
        return set(self._runs[self._i])

    def reject_phantoms(self, ids):
        self.rejected |= set(ids)


def _fuzzer(**kw):
    from fuzzer_tool.services.fuzzer import Fuzzer

    tmp = tempfile.mkdtemp(prefix="covretry_")
    with patch("os.path.isfile", return_value=True), patch("os.access", return_value=True):
        return Fuzzer(
            target="/bin/true",
            corpus_dir=f"{tmp}/c",
            crashes_dir=f"{tmp}/x",
            max_len=64,
            timeout=1,
            mutations_per_input=2,
            **kw,
        )


def _wired(shm, **kw):
    f = _fuzzer(**kw)
    f.shm_cov = shm
    f._run_target = lambda data: (shm.advance(), (0, ""))[1]
    return f


class TestFuzzerGate:
    def test_off_by_default(self):
        shm = _Shm([{1, 9}, {1}], new={9})
        f = _wired(shm)
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (True, {1, 9})
        assert shm.reruns == 0

    def test_flaky_in_second_rerun_is_withdrawn(self):
        # One rerun (--confirm-novelty) would have confirmed id 9.
        shm = _Shm([{1, 9}, {1, 9}, {1}], new={9})
        f = _wired(shm, cov_retry=2)
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (False, {1})
        assert shm.rejected == {9} and shm.reruns == 2

    def test_single_retry_still_confirms_a_flaky_id(self):
        # Falsification: the same script under N=1 admits it, so N matters.
        shm = _Shm([{1, 9}, {1, 9}, {1}], new={9})
        f = _wired(shm, cov_retry=1)
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (True, {1, 9})
        assert shm.reruns == 1

    def test_stable_novelty_costs_exactly_n_reruns(self):
        shm = _Shm([{1, 9}] * 5, new={9})
        f = _wired(shm, cov_retry=3)
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (True, {1, 9})
        assert shm.reruns == 3 and f._confirm_stats["reruns"] == 3

    def test_stops_early_once_nothing_new_can_survive(self):
        shm = _Shm([{1, 9}, {1}, {1}, {1}, {1}], new={9})
        f = _wired(shm, cov_retry=4)
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (False, {1})
        assert shm.reruns == 1

    def test_bucket_only_novelty_runs_every_retry(self):
        shm = _Shm([{1}] * 4, old_bucket=True)
        f = _wired(shm, cov_retry=3)
        assert f._confirm_new_coverage(b"x", shm, True, {1}) == (True, {1})
        assert shm.reruns == 3

    def test_no_novelty_means_no_rerun(self):
        shm = _Shm([{1}, {1}])
        f = _wired(shm, cov_retry=3)
        assert f._confirm_new_coverage(b"x", shm, False, {1}) == (False, {1})
        assert shm.reruns == 0

    def test_rerun_that_raises_midway_keeps_what_was_measured(self):
        shm = _Shm([{1, 9}, {1}], new={9})
        f = _fuzzer(cov_retry=3)
        f.shm_cov = shm
        calls = []

        def run(data):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("cannot spawn")
            shm.advance()

        f._run_target = run
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (False, {1})

    def test_first_rerun_raising_leaves_the_verdict_alone(self):
        shm = _Shm([{1, 9}], new={9})
        f = _fuzzer(cov_retry=3)
        f.shm_cov = shm

        def boom(data):
            raise OSError("cannot spawn")

        f._run_target = boom
        assert f._confirm_new_coverage(b"x", shm, True, {1, 9}) == (True, {1, 9})
        assert shm.rejected == frozenset()

    def test_retry_count_is_capped(self):
        f = _fuzzer(cov_retry=10**9)
        assert f._cov_retry == COV_RETRY_MAX

    def test_negative_or_none_is_off(self):
        assert _fuzzer(cov_retry=-5)._cov_retry == 0
        assert _fuzzer(cov_retry=None)._cov_retry == 0

    def test_implies_the_gate(self):
        assert _fuzzer(cov_retry=2)._confirm_novelty is True
        assert _fuzzer()._confirm_novelty is False


class TestFlakyCounter:
    def test_variable_ids_are_counted(self):
        shm = _Shm([{1, 9}, {1, 9, 5}, {1}], new={9})
        f = _wired(shm, cov_retry=2)
        f._confirm_new_coverage(b"x", shm, True, {1, 9})
        assert f._flaky_ids == {9, 5}
        assert f._flaky_events == 1

    def test_clean_run_counts_nothing(self):
        shm = _Shm([{1, 9}] * 3, new={9})
        f = _wired(shm, cov_retry=2)
        f._confirm_new_coverage(b"x", shm, True, {1, 9})
        assert f._flaky_ids == set() and f._flaky_events == 0

    def test_distinct_id_set_is_bounded(self):
        from fuzzer_tool.services import fuzzer as fz

        shm = _Shm([{1}] * 3)
        f = _wired(shm, cov_retry=1)
        f._flaky_ids = set(range(fz.FLAKY_IDS_MAX))
        f._note_flaky(frozenset({10**6, 10**6 + 1}))
        assert len(f._flaky_ids) == fz.FLAKY_IDS_MAX
        assert f._flaky_events == 1

    def test_summary_line_reports_flaky(self, capsys):
        from types import SimpleNamespace

        from fuzzer_tool.services.stats import StatsReporter

        f = SimpleNamespace(
            _confirm_novelty=True,
            _confirm_stats={"reruns": 4, "withdrawn": 1, "phantom_ids": 2},
            _cov_retry=2,
            _flaky_ids={1, 2, 3},
            _flaky_events=2,
        )
        StatsReporter._print_summary_confirm(SimpleNamespace(), f)
        out = capsys.readouterr().out
        assert "3 flaky ids" in out and "2 events" in out

    def test_summary_without_retry_is_unchanged(self, capsys):
        from types import SimpleNamespace

        from fuzzer_tool.services.stats import StatsReporter

        f = SimpleNamespace(
            _confirm_novelty=True,
            _confirm_stats={"reruns": 1, "withdrawn": 0, "phantom_ids": 0},
        )
        StatsReporter._print_summary_confirm(SimpleNamespace(), f)
        assert "flaky" not in capsys.readouterr().out


# --- trim ------------------------------------------------------------------

CRASH_RC = -11
FUZZ_EXECS = 10**9
STABLE = frozenset({1})
FLAKY = 7
CHANGED = frozenset({2})


class _TShm:
    def __init__(self):
        self.edges = set(STABLE)

    def get_edge_ids(self):
        return set(self.edges)

    def is_new_coverage_with_edges(self):
        return False, set(self.edges)


class _TRunner:
    def __init__(self, shm, target):
        self._shm = shm
        self._target = target
        self.calls: list[bytes] = []

    def run_target(self, data):
        self.calls.append(data)
        rc, edges = self._target(data, len(self.calls))
        self._shm.edges = set(edges)
        return rc, ""


class _TFuzzer:
    def __init__(self, corpus_dir: Path, target, cov_retry: int):
        self.corpus_dir = corpus_dir
        self.corpus: list[bytes] = []
        self.seed_meta: dict[bytes, dict] = {}
        self.seen_hashes: set[str] = set()
        self.irreplaceable_hashes: set[str] = set()
        self.shm_cov = _TShm()
        self.ptrace_cov = None
        self._runner = _TRunner(self.shm_cov, target)
        self._edge_tracker = self
        self._agg_cache_valid = True
        self._use_lineage = False
        self.crash_count = 0
        self.crashes: list[bytes] = []
        self.exec_count = FUZZ_EXECS
        self._cov_retry = cov_retry

    def get_seed_edge_count(self, key):
        return 1

    def _is_crash(self, rc, stderr):
        return rc == CRASH_RC

    def save_crash(self, data, rc, stderr):
        self.crashes.append(data)

    def _prune_crash_data(self):
        return None

    def _confirm_new_coverage(self, data, shm, has_new, edge_ids):
        return has_new, edge_ids

    def _exec_distance(self):
        return None


def _trim(tmp_path, original: bytes, target, cov_retry: int) -> _TFuzzer:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "seeds").mkdir(parents=True)
    f = _TFuzzer(corpus_dir, target, cov_retry)
    save_to_corpus(original, f.corpus_dir, f.seen_hashes)
    f.corpus.append(original)
    f.seed_meta[original] = {"fuzz_count": 0, "lineage_depth": 0}
    # The mutant's own run is what is still in the map.
    f.shm_cov.edges = set(STABLE) | {FLAKY}
    CorpusManager(f).trim_new_coverage(original, original)
    return f


ORIGINAL = b"HEAD" + b"x" * 56 + b"TAIL"


def _flaky_head_tail(data, call):
    """HEAD/TAIL decide the stable edge; edge 7 fires on every other call."""
    ok = data.startswith(b"HEAD") and data.endswith(b"TAIL")
    edges = set(STABLE) if ok else set(CHANGED)
    if call % 2:
        edges.add(FLAKY)
    return 0, edges


class TestTrimStable:
    def test_flaky_base_run_blocks_trim_without_retry(self, tmp_path):
        # Control: the base snapshot carries edge 7 and the cuts hit it on
        # alternating calls, so equality against a single run is a coin flip
        # that rejects most good cuts. Retry off keeps the old behaviour.
        f = _trim(tmp_path, ORIGINAL, _flaky_head_tail, cov_retry=0)
        assert len(f.corpus[0]) > len(b"HEADTAIL")

    def test_retry_ignores_variable_ids_and_trims_fully(self, tmp_path):
        f = _trim(tmp_path, ORIGINAL, _flaky_head_tail, cov_retry=2)
        assert f.corpus == [b"HEADTAIL"]

    def test_missing_stable_edge_still_rejects_the_cut(self, tmp_path):
        original = b"Z" * 64
        f = _trim(
            tmp_path,
            original,
            lambda d, c: (0, set(STABLE) if d == original else set(CHANGED)),
            cov_retry=2,
        )
        assert f.corpus == [original]

    def test_extra_non_flaky_edge_is_a_changed_trace(self, tmp_path):
        original = b"A" * 64

        def target(d, c):
            return 0, set(STABLE) if d == original else set(STABLE) | {99}

        f = _trim(tmp_path, original, target, cov_retry=2)
        assert f.corpus == [original]

    def test_base_reruns_are_charged_to_the_trim_budget(self, tmp_path):
        f = _trim(tmp_path, b"Z" * 64, lambda d, c: (0, set(STABLE)), cov_retry=3)
        first_cut = f._runner.calls[3]
        assert first_cut != b"Z" * 64  # three base reruns, then cuts
        assert f._runner.calls[:3] == [b"Z" * 64] * 3

    def test_crashing_base_rerun_falls_back_to_the_single_run(self, tmp_path):
        original = ORIGINAL

        def target(d, c):
            if c == 1:
                return CRASH_RC, set(STABLE)
            return _flaky_head_tail(d, c)

        f = _trim(tmp_path, original, target, cov_retry=2)
        assert f.corpus  # no exception; seed still present

    def test_state_does_not_leak_between_trims(self, tmp_path):
        f = _trim(tmp_path, ORIGINAL, _flaky_head_tail, cov_retry=2)
        assert CorpusManager(f)._trim_variable == frozenset()


class TestWiring:
    def test_constructor_flag_defaults_off_and_is_not_last(self):
        from fuzzer_tool.services.fuzzer import Fuzzer

        params = inspect.signature(Fuzzer.__init__).parameters
        assert params["cov_retry"].default == 0
        assert list(params)[-1] == "cov_retry"  # appended, per the ctor convention

    def test_cli_passes_flag_to_the_fuzz_construction(self):
        from fuzzer_tool.cli import commands

        tree = ast.parse(inspect.getsource(commands.cmd_fuzz))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Fuzzer"
        ]
        assert calls and all("cov_retry" in {k.arg for k in c.keywords} for c in calls)

    def test_parser_declares_flag(self):
        from fuzzer_tool.cli import commands
        from tests.test_regression_cli_fuzzer_kwargs import _fuzz_parser_dests

        assert "cov_retry" in _fuzz_parser_dests(ast.parse(inspect.getsource(commands)))

    def test_fuzz_help_lists_flag(self):
        import subprocess
        import sys

        out = subprocess.run(
            [sys.executable, "-m", "fuzzer_tool", "fuzz", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr[-300:]
        assert "--cov-retry" in out.stdout
