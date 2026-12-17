"""TLA+ model of libc_mem's bounded malloc_trim, run from the real functions.

Controls: no deadline, no taint on timeout and no taint check must each fail
their invariant (non-vacuity).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_trim_bounded  # noqa: E402

from fuzzer_tool.adapters import libc_mem  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _violations(tmp: Path) -> set[str]:
    model = tla_extract.PY_MACHINES["trim_bounded"]()
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


@needs_tlc
def test_no_deadline_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(libc_mem, "_TRIM_TIMEOUT_S", None)

    assert _violations(tmp_path) == {"JoinBounded", "Returns"}


@needs_tlc
def test_no_taint_on_timeout_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(libc_mem, "mark_heap_tainted", lambda: None)

    assert {"OneOutstanding", "RunningTainted"} <= _violations(tmp_path)


@needs_tlc
def test_no_taint_check_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(libc_mem, "trim_heap", lambda: libc_mem._trim_bounded())

    assert "NoTrimAfterTaint" in _violations(tmp_path)


def test_explorer_restores_module():
    """Hygiene: exploration leaves libc_mem's globals as it found them."""
    before = (libc_mem.threading, libc_mem._malloc_trim, libc_mem.log, libc_mem._heap_tainted)

    tla_trim_bounded.explore()

    after = (libc_mem.threading, libc_mem._malloc_trim, libc_mem.log, libc_mem._heap_tainted)
    assert after == before


def test_every_outcome_reached():
    """Adversarial: hung, late and in-time workers, taint and timeout all occur."""
    seen, _ = tla_trim_bounded.explore()
    states = seen.values()

    assert any(s["hung"] for s in states)
    assert any(s["slow"] and s["pc"] == "idle" for s in states)
    assert any(s["tainted"] and s["calls"] == tla_trim_bounded.CALLS for s in states)
    assert tla_trim_bounded.check(seen) == []
