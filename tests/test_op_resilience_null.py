"""Shuffled-family null for ``ShapleyAttribution.escape_resilience``.

Ported lesson from hiv_research Track 3b: class-level redundancy predicted
held-out pairs, but for triples it did no better than shuffled class labels.
Families earn their place only if real families give a resilience count
outside the null obtained by shuffling the class labels across operators.
The oracle replays the same seeded RandPool shuffle on a hand-built class
list and counts classes per edge with plain sets.
"""

import types

from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.shapley import ShapleyAttribution
from fuzzer_tool.services.report import _operator_resilience

SEED = 3
PERMS = 25

DUPES = {
    "a": set(range(10)),
    "b": set(range(10)),
    "c": set(range(10)),
    "d": set(range(100, 110)),
    "e": set(range(100, 110)),
    "f": {200},
}
# Sorted op order and the classes operator_families gives DUPES at 0.9:
# {a, b, c} and {d, e} are families; f is ungrouped and keeps its name.
_OPS = ["a", "b", "c", "d", "e", "f"]


def _attribution(edges: dict[str, set[int]]) -> ShapleyAttribution:
    sa = ShapleyAttribution()
    for op, es in edges.items():
        sa.record({op}, len(es), es)
    return sa


def _brute(edges: dict[str, set[int]], classes: list) -> int:
    holders: dict[int, set] = {}
    for op, cls in zip(_OPS, classes, strict=True):
        for e in edges[op]:
            holders.setdefault(e, set()).add(cls)
    return sum(1 for cs in holders.values() if len(cs) >= 2)


def _oracle(edges, base: list, perms: int, seed: int) -> list[int]:
    rng, classes, out = RandPool(seed), list(base), []
    for _ in range(perms):
        rng.shuffle(classes)
        out.append(_brute(edges, classes))
    return out


def _real_classes(sa: ShapleyAttribution) -> list:
    fam_of = {op: i for i, fam in enumerate(sa.operator_families()) for op in fam}
    return [fam_of.get(op, op) for op in _OPS]


def test_control_oracle_against_itself_and_observed():
    # Rule 46: the oracle replays identically, and on the unshuffled
    # classes it reproduces escape_resilience.
    sa = _attribution(DUPES)
    base = _real_classes(sa)
    assert _oracle(DUPES, base, PERMS, SEED) == _oracle(DUPES, base, PERMS, SEED)
    assert _brute(DUPES, base) == sa.escape_resilience()[0]


def test_null_matches_oracle():
    sa = _attribution(DUPES)
    expected = _oracle(DUPES, _real_classes(sa), PERMS, SEED)
    assert sa.resilience_null(PERMS, RandPool(SEED)) == expected


def test_falsification_real_families_sit_below_null():
    # Duplicates grouped: observed 0. Shuffling splits them across classes,
    # so some null draws must show resilience; a null stuck at 0 is broken.
    sa = _attribution(DUPES)
    assert sa.escape_resilience()[0] == 0
    assert max(sa.resilience_null(PERMS, RandPool(SEED))) > 0


def test_adversarial_degenerate():
    assert _attribution({}).resilience_null(PERMS, RandPool(SEED)) == []
    assert _attribution(DUPES).resilience_null(0, RandPool(SEED)) == []
    # One op: one class, nothing to shuffle into resilience.
    assert _attribution({"a": {1, 2}}).resilience_null(3, RandPool(SEED)) == [0, 0, 0]


def test_adversarial_overflow_edge_ids():
    big = 10**30
    sa = _attribution({"a": {big}, "b": {big}})
    assert sa.resilience_null(2, RandPool(SEED), threshold=1.01) == [1, 1]


def test_report_prints_null_line():
    sa = _attribution(DUPES)
    out = _operator_resilience(types.SimpleNamespace(_use_shapley=True, _shapley=sa))
    assert "shuffled-family null" in out


def test_max_work_caps_draws():
    sa = _attribution(DUPES)  # 51 edge-op pairs
    assert len(sa.resilience_null(PERMS, RandPool(SEED), max_work=51 * 4)) == 4
    assert sa.resilience_null(PERMS, RandPool(SEED), max_work=50) == []


def test_report_skips_null_over_budget(monkeypatch):
    import fuzzer_tool.services.report as R

    monkeypatch.setattr(R, "_RESILIENCE_NULL_WORK", 1)
    out = _operator_resilience(
        types.SimpleNamespace(_use_shapley=True, _shapley=_attribution(DUPES))
    )
    assert "null: skipped" in out
