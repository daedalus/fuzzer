"""formal/tla/CovRetry.tla: --cov-retry as a TLA+ model, bound to the real code.

The spec is hand-written (the code works on sets of edge ids, which the extractor
drops). Two things keep it honest:

* TLC checks the invariants, the two documented divergences (witness cfg), and three
  mutated specs that must each fail a named invariant.
* ``TestCodeMatchesSpec`` replays the spec's configuration space (3 edge ids; every
  stable set, first run, new ids, bucket flag, primer and rerun sequence for 1-2 reruns,
  a fixed sample for 3) through ``Fuzzer._rerun_ids``, ``confirm_runs`` and
  ``CorpusManager._try_cut`` and asserts the same properties.
"""

import itertools
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402

from fuzzer_tool.core.novelty_confirm import confirm_runs, stable_split  # noqa: E402
from fuzzer_tool.services.corpus_manager import CorpusManager, _Cut  # noqa: E402
from fuzzer_tool.services.fuzzer import Fuzzer  # noqa: E402
from tests.support import tla_live as live  # noqa: E402
from tests.support import tla_reach as reach  # noqa: E402

_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_IDS = (1, 2, 3)
_ALL = [frozenset(c) for r in range(4) for c in itertools.combinations(_IDS, r)]


# ── TLC ─────────────────────────────────────────────────────────────


def _tlc(tmp_path, *, cfg, nids, retry, spec=None):
    """Violated invariant names (empty: clean) of CovRetry.tla under *cfg* at these bounds."""
    text = spec if spec is not None else (_TLA / "CovRetry.tla").read_text()
    (tmp_path / "CovRetry.tla").write_text(text)
    body = (_TLA / cfg).read_text()
    body = re.sub(r"NIds = \d+", f"NIds = {nids}", body)
    body = re.sub(r"MaxRetry = \d+", f"MaxRetry = {retry}", body)
    (tmp_path / "run.cfg").write_text(body)
    res = tla_extract.run_spec(tmp_path, "CovRetry", _JAR, cfg="run.cfg", workers=4)
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
def test_spec_invariants_hold(tmp_path):
    assert _tlc(tmp_path, cfg="CovRetry.cfg", nids=3, retry=2) == set()


@needs_tlc
def test_documented_divergences_are_reachable(tmp_path):
    """Early exit returns the ids of fewer reruns; a good cut can hit an unseen flaky id."""
    assert _tlc(tmp_path, cfg="CovRetryWitness.cfg", nids=3, retry=2) == {
        "EarlyExitSameIds",
        "NoFalseReject",
    }


_REACH = reach.cfg_witnesses("CovRetryReach.cfg")


def test_reach_cfg_matches_spec():
    """Every Reach_* in the spec is checked, and the cfg names nothing else."""
    assert sorted(_REACH) == sorted(reach.spec_witnesses("CovRetry"))


@needs_tlc
@pytest.mark.parametrize("witness", _REACH)
def test_invariant_guard_is_reached(tmp_path, witness):
    """Each guarded invariant is entered in the case that matters: its witness ~(case)
    is violated at the claim's bounds (NIds 3, MaxRetry 2)."""
    assert reach.violated(tmp_path, "CovRetry", "CovRetryReach.cfg", witness, _JAR) == {witness}


# ── liveness: the reruns and the cut finish ────────────────────────


@needs_tlc
def test_terminates_under_fairness(tmp_path):
    assert live.check(tmp_path, "CovRetry", "CovRetryLive.cfg", _JAR) is live.Verdict.HOLDS


@needs_tlc
def test_terminates_needs_cut_fairness(tmp_path):
    """Falsification: fair on Rerun only, the cut may never run."""
    assert (
        live.check(tmp_path, "CovRetry", "CovRetryLiveWorkOnly.cfg", _JAR) is live.Verdict.VIOLATED
    )


@needs_tlc
def test_terminates_catches_retry_loop(tmp_path):
    """Adversarial: a cut that sends the input back to rerun loops forever under full fairness."""
    old = '/\\ phase\' = "done"\n       /\\ UNCHANGED <<stable, first, new, oldb, primed, n, runs>>'
    new = "/\\ phase' = \"rerun\" /\\ runs' = <<>>\n       /\\ UNCHANGED <<stable, first, new, oldb, primed, n>>"
    text = (_TLA / "CovRetry.tla").read_text()
    assert text.count(old) == 1, old
    mutant = text.replace(old, new)
    assert (
        live.check(tmp_path, "CovRetry", "CovRetryLive.cfg", _JAR, mutant) is live.Verdict.VIOLATED
    )


_MUTANTS = {
    # adopt an id any run saw, not only ids every run hit
    "Sound": ("Reproduced(k) == Inter(k) \\ primed", "Reproduced(k) == Unite(k) \\ primed"),
    # stop at the first id that died, even when a new id still survives
    "EarlyExitVerdict": (
        "Dead(k) == new # {} /\\ ~oldb /\\ new \\cap Inter(k) = {}",
        "Dead(k) == ~oldb /\\ Inter(k) # first",
    ),
    # judge a cut by its stable ids alone: ignores a foreign id the cut hit
    "NoBadAccept": (
        "Judged == (cr \\ Variable(n)) = Inter(n)",
        "Judged == Inter(n) \\subseteq cr",
    ),
}


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_MUTANTS))
def test_mutated_spec_fails_its_invariant(tmp_path, invariant):
    old, new = _MUTANTS[invariant]
    text = (_TLA / "CovRetry.tla").read_text()
    assert old in text
    mutant = text.replace(old, new)

    assert invariant in _tlc(tmp_path, cfg="CovRetry.cfg", nids=2, retry=2, spec=mutant)


# ── assumptions: each one is load-bearing ──────────────────────────


@needs_tlc
def test_assumption_runs_hit_stable_ids(tmp_path):
    """Falsification: drop "every run hits the stable ids" (Run) and KeepsStable fails.
    The spec relies on it; a target whose stable edges can go missing breaks the gate."""
    text = (_TLA / "CovRetry.tla").read_text()
    old = "Run == {r \\in SUBSET Ids : stable \\subseteq r}"
    assert text.count(old) == 1, old
    mutant = text.replace(old, "Run == SUBSET Ids")
    assert reach.violated(tmp_path, "CovRetry", "CovRetry.cfg", "KeepsStable", _JAR, mutant) == {
        "KeepsStable"
    }


# ── state count: the replay enumerates exactly the spec's space ─────


def _complete_rerun_states(tmp: Path, spec: str | None = None) -> int:
    """TLC states with phase = "rerun" and all n reruns done, at NIds 3, MaxRetry 2."""
    (tmp / "CovRetry.tla").write_text(spec or (_TLA / "CovRetry.tla").read_text())
    # Count only: no invariants, so a mutant that breaks one still explores every state.
    cfg = (_TLA / "CovRetry.cfg").read_text().replace("MaxRetry = 3", "MaxRetry = 2")
    (tmp / "CovRetry.cfg").write_text(re.sub(r"^INVARIANT .*\n", "", cfg, flags=re.M))
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(_JAR), "tlc2.TLC", "-deadlock", "-workers", "4",
        "-metadir", str(tmp / "states"), "-dump", str(tmp / "all"), "-config", "CovRetry.cfg", "CovRetry",
    ]  # fmt: skip
    log = subprocess.run(
        cmd, cwd=tmp, capture_output=True, text=True, timeout=600, check=False
    ).stdout
    assert tla_extract._DONE in log, log[-3000:]

    count = 0
    for state in (tmp / "all.dump").read_text().split("\nState ")[1:]:
        n = int(re.search(r"/\\ n = (\d+)", state).group(1))
        runs = re.search(r"/\\ runs = <<(.*?)>>", state, re.S).group(1)
        count += '/\\ phase = "rerun"' in state and runs.count("{") == n
    return count


@needs_tlc
def test_replay_space_matches_spec(tmp_path):
    """_configs claims every (stable, first, new, oldb, primed, runs) the spec allows:
    the spec's complete rerun states, counted by TLC, are exactly that many."""
    replay = sum(1 for n in (1, 2) for _ in _configs(n))
    assert _complete_rerun_states(tmp_path) == replay


@needs_tlc
def test_replay_space_count_sees_a_wider_init(tmp_path):
    """Adversarial: let first miss stable ids in Init and the counts no longer agree."""
    text = (_TLA / "CovRetry.tla").read_text()
    old = "/\\ first \\in Run"
    assert text.count(old) == 1, old
    mutant = text.replace(old, "/\\ first \\in SUBSET Ids")
    assert _complete_rerun_states(tmp_path, mutant) != sum(1 for n in (1, 2) for _ in _configs(n))


# ── real code, same space ───────────────────────────────────────────


def _inter(first, runs, k):
    return first.intersection(*runs[:k]) if k else first


def _unite(first, runs, k):
    return first.union(*runs[:k])


def _configs(n):
    """Every (stable, first, new, oldb, primed, runs) the spec's Init and Rerun allow."""
    for stable in _ALL:
        run = [r for r in _ALL if stable <= r]
        for first in run:
            for new in (s for s in _ALL if s <= first):
                for oldb in (False, True):
                    for primed in (s for s in _ALL if s <= new):
                        for runs in itertools.product(run, repeat=n):
                            yield stable, first, new, oldb, primed, runs


def _sample():
    for n in (1, 2):
        yield from _configs(n)
    every = list(_configs(3))
    yield from random.Random(20261128).sample(every, 20000)


class _Shm:
    def __init__(self):
        self.ids = frozenset()

    def get_edge_ids(self):
        return self.ids


def _rerun(first, new, oldb, runs):
    """``Fuzzer._rerun_ids`` over scripted runs: the reruns it kept."""
    shm, script = _Shm(), iter(runs)

    def run_target(_data):
        shm.ids = next(script)

    me = SimpleNamespace(_confirm_reruns=len(runs), _run_target=run_target)
    return Fuzzer._rerun_ids(me, b"x", shm, new, oldb, set(first))


def _exit_k(first, new, oldb, runs):
    for k in range(1, len(runs) + 1):
        if new and not oldb and not (new & _inter(first, runs, k)):
            return k
    return len(runs)


def _try_cut(cr, base, variable):
    seen = []
    f = SimpleNamespace(
        _runner=SimpleNamespace(run_target=lambda _d: (0, "")),
        _is_crash=lambda _rc, _err: False,
        _exec_distance=lambda: 0.0,
    )
    me = SimpleNamespace(
        f=f,
        _trim_variable=frozenset(variable),
        _edge_snapshot=lambda: set(cr),
        _admit_trim_find=lambda cut, seed: seen.append(cut),
    )
    outcome, _ = CorpusManager._try_cut(me, b"cut", b"seed", set(base))
    return outcome, seen


class TestCodeMatchesSpec:
    def test_gate_and_early_exit(self):
        checked = 0
        for stable, first, new, oldb, primed, runs in _sample():
            n = len(runs)
            kept = _rerun(first, new, oldb, runs)
            k = _exit_k(first, new, oldb, runs)
            ctx = (stable, first, new, oldb, primed, runs)

            assert [frozenset(r) for r in kept] == [frozenset(r) for r in runs[:k]], ctx

            part = confirm_runs(True, new, oldb, first, kept, primed)
            full = confirm_runs(True, new, oldb, first, runs, primed)
            want = _inter(first, runs, k) - primed
            # Spec: Reproduced / Variable / HasNew over the reruns that ran.
            assert part.edge_ids == want, ctx
            assert part.variable == _unite(first, runs, k) - _inter(first, runs, k), ctx
            # Sound, Monotone, KeepsStable, Partition.
            assert all(full.edge_ids <= first and full.edge_ids <= r for r in runs), ctx
            assert full.edge_ids <= part.edge_ids, ctx
            assert (stable - primed) <= full.edge_ids, ctx
            stab, var = stable_split([first, *runs])
            assert not (var & stab) and var | stab == _unite(first, runs, n), ctx
            # EarlyExitVerdict, EarlyExitRejects.
            assert part.has_new == full.has_new, ctx
            assert part.phantoms <= full.phantoms, ctx
            checked += 1

        assert checked == 16380 + 20000  # every config for 1-2 reruns, plus the sample

    def test_cut_judging(self):
        for _s, first, _n, _o, _p, runs in itertools.islice(_sample(), 0, None, 7):
            base = _inter(first, runs, len(runs))
            variable = _unite(first, runs, len(runs)) - base
            for cr in _ALL:
                outcome, admitted = _try_cut(cr, base, variable)
                judged = (cr - variable) == base
                ctx = (first, runs, cr)

                assert (outcome is _Cut.KEPT) == judged, ctx  # Judged
                if judged:  # NoBadAccept
                    assert base <= cr <= base | variable, ctx
                    assert not admitted, ctx
                else:
                    assert admitted == [b"cut"], ctx

    def test_witness_false_reject_exists(self):
        """NoFalseReject fails in the spec and in the code: a flaky id no base run showed."""
        first = frozenset({1})
        runs = (frozenset({1}), frozenset({1}))
        base = _inter(first, runs, 2)
        variable = _unite(first, runs, 2) - base

        outcome, _ = _try_cut(frozenset({1, 2}), base, variable)

        assert outcome is _Cut.CHANGED

    def test_witness_early_exit_returns_fewer_runs(self):
        """EarlyExitSameIds fails in the spec and in the code, with the same verdict.

        id 1 is new and dies in rerun 1, so the loop stops. Id 2 (old) would have died in
        rerun 2: the early exit still returns it, the full result does not.
        """
        first = frozenset({1, 2})
        runs = (frozenset({2}), frozenset())
        new = frozenset({1})

        kept = _rerun(first, new, False, runs)
        short = confirm_runs(True, new, False, first, kept)
        full = confirm_runs(True, new, False, first, runs)

        assert len(kept) == 1
        assert short.has_new is full.has_new is False
        assert short.edge_ids == {2}
        assert full.edge_ids == frozenset()
