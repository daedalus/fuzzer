"""tla.Kind.INT: bounded counters in tools/tla_extract.py (compare, +/-, store, havoc, range)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402

from tests.support import tla_int_fixtures as fx  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _check(cls, tmp_path: Path, **bounds) -> tla_extract.CheckResult:
    model = tla_extract.extract(cls)
    return tla_extract.check(model, tmp_path, _JAR, tla_extract.Bounds(**bounds))


def test_int_field_emits_range_invariants_and_arithmetic():
    model = tla_extract.extract(fx.Balanced)
    assert {"IntNoUnderflow", "IntBound", "LockedIffClosed"} <= set(model.invariants)
    assert "IntNoUnderflow == w.s.d >= 0" in model.tla
    assert "IntBound == w.s.d <= IntMax" in model.tla
    assert "(w.s.d + 1)" in model.tla and "(w.s.d - 1)" in model.tla


@needs_tlc
def test_balanced_counter_holds(tmp_path):
    res = _check(fx.Balanced, tmp_path)
    assert res.completed and not res.violations, res.violations


@needs_tlc
def test_unsigned_underflow_is_found_only_without_the_guard(tmp_path):
    assert not _check(fx.Balanced, tmp_path / "ok").violations
    bad = _check(fx.UnguardedClose, tmp_path / "bad")
    assert "IntNoUnderflow" in bad.violations


@needs_tlc
def test_broken_property_is_found(tmp_path):
    assert "LockedIffClosed" in _check(fx.ForgetsUnlock, tmp_path).violations


@needs_tlc
def test_bound_too_small_is_reported_not_silently_clamped(tmp_path):
    assert "IntBound" in _check(fx.Unbounded, tmp_path / "small").violations
    # Control: the same machine with a bound that covers MaxCalls holds.
    big = _check(fx.Unbounded, tmp_path / "big", max_int=4, max_calls=4)
    assert big.completed and not big.violations, big.violations


@needs_tlc
def test_unmodeled_store_explores_every_value(tmp_path):
    res = _check(fx.Havoc, tmp_path)
    assert "NeverThree" in res.violations  # 3 == IntMax is reachable
    assert not _check(fx.Havoc, tmp_path / "small", max_int=2).violations


def test_int_in_a_thread_model_is_refused():
    with pytest.raises(tla_extract.ExtractError, match="thread models"):
        tla_extract.extract(fx.InThreadModel)
