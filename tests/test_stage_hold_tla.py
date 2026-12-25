"""TLA+ model of ``--stage-execs`` holding, run from the real classes.

Controls: a hold that ignores the stage, the input or the dictionary's size
must each fail its invariant (non-vacuity).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_stage_hold  # noqa: E402

from fuzzer_tool.services import operators  # noqa: E402
from fuzzer_tool.services.seed_stage import StageHold  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _broken() -> set[str]:
    seen, _, _ = tla_stage_hold.explore()
    return {name for name, _ in tla_stage_hold.check(seen)}


@needs_tlc
def test_model_holds(tmp_path):
    model = tla_extract.PY_MACHINES["stage_hold"]()
    res = tla_extract.check(model, tmp_path, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    assert set(res.violations) == set()


def test_python_check_agrees():
    assert _broken() == set()


def test_ignoring_the_stage_fails(monkeypatch):
    def ops(self, data, build):
        if data is not self._data:
            self._ops, self._data = build(), data
        return self._ops.copy()

    monkeypatch.setattr(StageHold, "ops", ops)
    assert "OpsOfStage" in _broken()


def test_ignoring_the_input_fails(monkeypatch):
    def ops(self, data, build):
        if self._epoch != self._stage.epoch:
            self._ops, self._epoch = build(), self._stage.epoch
        return self._ops.copy()

    monkeypatch.setattr(StageHold, "ops", ops)
    assert "OpsOfStage" in _broken()


def test_never_holding_fails(monkeypatch):
    monkeypatch.setattr(StageHold, "ops", lambda self, data, build: build())
    assert _broken() == {"BuildOnce"}


def test_ignoring_the_pool_size_fails(monkeypatch):
    monkeypatch.setattr(
        StageHold, "draws_ok", lambda self, pool, left, need: left >= need and pool is self._pool
    )
    assert _broken() == {"DrawsFit"}


def test_every_path_reached():
    """Adversarial: full stages, evictions mid-stage, held and dropped draws occur."""
    seen, edges, _ = tla_stage_hold.explore()
    states = list(seen.values())
    assert any(s["age"] == tla_stage_hold.K - 1 for s in states)
    assert any(s["interloper"] and s["age"] for s in states)
    assert any(s["drawn"] for s in states)
    assert any(seen[a]["left"] and seen[b]["fresh"] for a in edges for b in edges[a])


def test_explorer_restores_module():
    before = operators._DICT_DRAW_ROUNDS
    tla_stage_hold.explore()
    assert before == operators._DICT_DRAW_ROUNDS
