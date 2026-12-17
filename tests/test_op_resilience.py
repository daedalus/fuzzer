"""Escape resilience of the operator set (ShapleyAttribution.escape_resilience)."""

import types

from fuzzer_tool.core.shapley import ShapleyAttribution
from fuzzer_tool.services.report import _operator_resilience


def _attribution(edges: dict[str, set[int]]) -> ShapleyAttribution:
    sa = ShapleyAttribution()
    for op, es in edges.items():
        sa.record({op}, len(es), es)
    return sa


DUPES = {
    "a": set(range(10)),
    "b": set(range(10)),
    "c": set(range(10)),
    "d": set(range(100, 110)),
    "e": set(range(100, 110)),
    "f": {200},
}


def test_empty_is_zero():
    assert _attribution({}).escape_resilience() == (0, 0)


def test_single_operator_is_all_fragile():
    assert _attribution({"a": {1, 2, 3}}).escape_resilience() == (0, 3)


def test_falsification_same_family_counts_once():
    """Three ops with identical edges are one family: no resilience."""
    assert _attribution(DUPES).escape_resilience() == (0, 21)


def test_control_no_grouping_every_op_is_its_own_class():
    """A/A control: at an unreachable threshold resilience is multi-op coverage."""
    assert _attribution(DUPES).escape_resilience(threshold=1.01) == (20, 21)


def test_mixed_family_and_singleton():
    sa = _attribution({"a": {1, 2}, "b": {1, 2}, "c": {2, 3}})
    # edge 1: family(a, b) only; edge 2: family(a, b) + c; edge 3: c only.
    assert sa.escape_resilience(threshold=0.9) == (1, 3)


def test_adversarial_disjoint_ops_never_resilient():
    assert _attribution({"a": {1, 2}, "b": {3, 4}}).escape_resilience() == (0, 4)


def test_adversarial_overflow_edge_ids():
    """Edge ids past int64 still count: the id array goes object dtype."""
    big = 10**30
    # threshold 1.01: no grouping, so the two ops are two classes.
    assert _attribution({"a": {big}, "b": {big}}).escape_resilience(threshold=1.01) == (1, 1)


def _fuzzer(sa: ShapleyAttribution, use: bool = True):
    return types.SimpleNamespace(_use_shapley=use, _shapley=sa)


def test_family_memo_invalidated_by_record():
    """A cached family list must not survive new edges."""
    sa = _attribution({"a": {1, 2}, "b": {1, 2}})
    assert sorted(map(sorted, sa.operator_families(threshold=0.9))) == [["a", "b"]]

    sa.record({"a"}, 1, {3})  # J(a, b) = 2/3 < 0.9 now
    assert sa.operator_families(threshold=0.9) == []


def test_report_renders_counts_and_fraction():
    out = _operator_resilience(_fuzzer(_attribution({"a": {1, 2}, "b": {1, 2}, "c": {2, 3}})))
    assert "1/3" in out and "33.3%" in out and "2 fragile" in out


def test_report_empty_without_shapley():
    assert _operator_resilience(_fuzzer(_attribution(DUPES), use=False)) == ""


def test_report_empty_when_nothing_covered():
    assert _operator_resilience(_fuzzer(_attribution({}))) == ""
