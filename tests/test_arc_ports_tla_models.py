"""Hard Rule 64 companion tests for the ARC-solver-port TLA+ models.

Four models, all hand-written (pure-Python state, no C frontend — the
CovRetry.tla precedent) and all bound to the real code:

* ``MutantRing``  -- core/mutant_dedup.py (--mutant-dedup, survey P4)
* ``OpGenetic``   -- core/schedulers/op_genetic.py (--op-genetic, P1)
* ``MdlSwap``     -- core/mdl_tiebreak.py + CorpusManager._mdl_swap (P2)
* ``FormatGate``  -- analyzer_format_learner.py consistency gate + reseg
                     (--format-consistency-k / --format-reseg, P3/P6)

Two things keep each honest: TLC checks the invariants and mutated specs
that must fail a named invariant; a code replay asserts the same property
against the real implementation (no shell-out, no luck — Hard Rule 39/46).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.core.mutant_dedup import MutantDedup  # noqa: E402
from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402
from fuzzer_tool.core.schedulers.op_genetic import OpGeneticScheduler  # noqa: E402
from tests.support import tla_reach as reach  # noqa: E402

_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_MODELS = ("MutantRing", "OpGenetic", "MdlSwap", "FormatGate")


def _tlc(tmp: Path, model: str, spec: str | None = None) -> set[str]:
    """Violated invariant names of *model* (empty: clean); a run with no verdict fails."""
    (tmp / f"{model}.tla").write_text(
        spec if spec is not None else (_TLA / f"{model}.tla").read_text()
    )
    (tmp / f"{model}.cfg").write_text((_TLA / f"{model}.cfg").read_text())
    res = tla_extract.run_spec(tmp, model, _JAR)
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
@pytest.mark.parametrize("model", _MODELS)
def test_model_invariants_hold(tmp_path, model):
    assert _tlc(tmp_path, model) == set()


_REACH = reach.cfg_witnesses("FormatGateReach.cfg")


def test_reach_cfg_matches_spec():
    """Every Reach_* in FormatGate.tla is checked, and the cfg names nothing else."""
    assert sorted(_REACH) == sorted(reach.spec_witnesses("FormatGate"))


@needs_tlc
@pytest.mark.parametrize("witness", _REACH)
def test_formatgate_guard_is_reached(tmp_path, witness):
    """PromNeedsK and KillClears are entered: promotion happens (also after a kill),
    and the kill step is taken."""
    assert reach.violated(tmp_path, "FormatGate", "FormatGateReach.cfg", witness, _JAR) == {witness}


# ── mutated specs must fail named invariants ──────────────────────────

# (model, old, new, invariant): each mutant changes an action, never the invariant.
_MUTANTS = [
    # the ring keyed by output alone: another parent's rejection answers
    (
        "MutantRing",
        "/\\ lastA' = (o \\in ring[p])",
        "/\\ lastA' = (\\E q \\in Parents : o \\in ring[q])",
        "AnswerSound",
    ),
    # arming takes any plan, not the slot's own
    ("OpGenetic", "/\\ armed' = pop[i]", "/\\ armed' \\in Plans", "ArmSuffix"),
    # evolution may replace the elite slot
    (
        "OpGenetic",
        "/\\ \\A i \\in 1..N : fit[i] > fit[j] \\/ (fit[i] = fit[j] /\\ i >= j)",
        "/\\ TRUE",
        "TopKept",
    ),
    # the swap drops the safety valve: an edge-losing swap passes
    (
        "MdlSwap",
        "Swap == /\\ ~swapped /\\ ~rejected /\\ Better /\\ held \\subseteq newbie",
        "Swap == /\\ ~swapped /\\ ~rejected /\\ Better",
        "NoEdgeLost",
    ),
    # the swap ignores the compression oracle
    (
        "MdlSwap",
        "Swap == /\\ ~swapped /\\ ~rejected /\\ Better /\\ held \\subseteq newbie",
        "Swap == /\\ ~swapped /\\ ~rejected /\\ held \\subseteq newbie",
        "OnlyBetter",
    ),
    # the gate promotes on volume, not distinct seeds
    (
        "FormatGate",
        "IF Cardinality(sup) >= K /\\ prom = FALSE",
        "IF Cardinality(sup) >= 1 /\\ prom = FALSE",
        "PromNeedsK",
    ),
]


@needs_tlc
@pytest.mark.parametrize(("model", "old", "new", "invariant"), _MUTANTS)
def test_mutated_spec_fails_its_invariant(tmp_path, model, old, new, invariant):
    text = (_TLA / f"{model}.tla").read_text()
    assert old in text, old
    assert invariant in _tlc(tmp_path, model, spec=text.replace(old, new))


# ── real code, same properties ────────────────────────────────────────


def test_mutantring_code_replay():
    """AnswerSound + RingBound/ParentBound against MutantDedup itself."""
    d = MutantDedup(max_parents=2, max_per_parent=2)
    parents = [b"P1", b"P2"]
    outputs = [b"O1", b"O2"]
    # every (parent, output) pair: note then query before any eviction.
    for p in parents:
        for o in outputs:
            d.note_reject(p, o)
            # Liveness: the fresh note is visible to a same-parent query.
            assert d.is_repeat(p, o)
    # per-parent bound held (both outputs fit in 2).
    assert d.is_repeat(parents[0], outputs[1])
    assert len(d) <= 2  # ParentBound
    # Cross-parent scoping (AnswerSound's mutant): O2 rejected only under
    # P1 here must answer as a repeat under P1, and never under a parent
    # that never noted it (P2's O1 case is the same asymmetry).
    d2 = MutantDedup(max_parents=2, max_per_parent=2)
    d2.note_reject(parents[0], outputs[1])
    assert not d2.is_repeat(parents[1], outputs[1])


def test_opgenetic_code_replay():
    """PopBounded/ArmSuffix against OpGeneticScheduler itself."""
    s = OpGeneticScheduler(rng=RandPool(seed=7), pop_size=8, plan_max=4, elite=2)
    ops = ["a", "b", "c"]
    for _ in range(500):
        op = s.select_op(ops)
        assert op in ops
        s.record(op, True, weight=1.0)
    st = s.bandit_stats()
    assert len(st["population"]) == 8  # PopBounded
    for plan in st["population"]:
        assert 0 < len(plan) <= 4
        assert all(op in ops for op in plan)  # ArmSuffix: armed plans pop real ops


def test_mdlswap_code_replay():
    """NoEdgeLost/OnlyBetter against the tie-break helper itself."""
    from fuzzer_tool.core.mdl_tiebreak import MdlTiebreak

    class _Comp:
        enabled = True

        def __init__(self, ratios: dict):
            self._r = ratios

        def compute_seed_ratio(self, seed):
            return self._r[seed]

    inc, new = b"incumbent", b"newcomer"
    t = MdlTiebreak(_Comp({inc: 0.9, new: 0.5}))
    assert t.prefers(new, inc) is True  # OnlyBetter: strictly better
    t2 = MdlTiebreak(_Comp({inc: 0.5, new: 0.9}))
    assert t2.prefers(new, inc) is False
    t3 = MdlTiebreak(_Comp({inc: 0.5, new: 0.5}))
    assert t3.prefers(new, inc) is False  # a tie is not strictly better
    t4 = MdlTiebreak(None)
    assert t4.prefers(new, inc) is False  # no oracle: inert


def test_formatgate_code_replay():
    """PromNeedsK/KillClears against FormatCluster itself."""
    from fuzzer_tool.core.analyzers.analyzer_format_learner import (
        FormatCluster,
        TimelineEntry,
    )

    inp = b"MZ" + b"x" * 32

    def entry(seed: str, effect: bool):
        return TimelineEntry(
            input_hash=seed,
            mutation_op="bit_flip",
            mutation_offset=4,
            mutation_width=1,
            coverage_before=10,
            coverage_after=11 if effect else 10,
            new_edges={99} if effect else set(),
            lost_edges=set(),
        )

    c = FormatCluster(signature="s", z_score_threshold=100.0, consistency_k=2)
    c.record(entry("a", True), inp, 5000)
    c.record(entry("a", True), inp, 5000)  # same seed again: still pending
    assert c.hypotheses == []  # volume is not distinct support
    c.record(entry("b", True), inp, 5000)
    assert c._covering(4) is not None  # K distinct: promoted

    # KillClears on a pending span: a held-out no-effect kills it.
    c2 = FormatCluster(signature="s", z_score_threshold=100.0, consistency_k=2)
    c2.record(entry("a", True), inp, 5000)
    c2.record(entry("z", False), inp, 5000)
    assert c2.pending == {}
    assert c2.hypotheses == []
