"""Hard Rule 64: worker-exit hand-off (shim_guard) and glib_quiet_print models.

- ShimGuard models the claim latch: one landing per guarded call, the first
  claimant's code. ShimExitPreLatch (CAS on pending) must keep failing both:
  TLC's counterexample is the race test_regression_shim_545 forces in C.
- GlibQuietPrint: handler save / restore safety, and a liveness property
  (quieted ~> restored under fairness of unload).
- C drift: a plain access to __afl_exit_pending, or a dropped early return in
  quiet_print, is reported.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
import tla_extract  # noqa: E402
from targets import glib_quiet_print_model  # noqa: E402

from fuzzer_tool.adapters import afl_shim_model  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
RACE_CALLS = 5  # begin, worker_exit, exit_signal, worker_exit, exit_signal
_SHIM = _ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
_GLIB_H = _ROOT / "targets" / "glib_quiet_print.h"
_GLIB_MODEL = _ROOT / "targets" / "glib_quiet_print_model.py"


def _violated(cls: type, tmp: Path, calls: int = tla_extract.Bounds.max_calls) -> set[str]:
    model = tla_extract.extract(cls)
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds(max_calls=calls))
    assert res.completed, res.violations
    return set(res.violations)


def _mutant(tmp: Path, name: str, old: str, new: str) -> type:
    """GlibQuietPrint from a copy of its module with *old* replaced."""
    src = _GLIB_MODEL.read_text()
    assert src.count(old) == 1, old
    path = tmp / f"{name}.py"
    path.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.GlibQuietPrint


@pytest.fixture
def mutant(tmp_path):
    names: list[str] = []

    def make(name: str, old: str, new: str) -> type:
        names.append(name)
        return _mutant(tmp_path, name, old, new)

    yield make
    for n in names:
        sys.modules.pop(n, None)


# ── shim_guard: worker exit ─────────────────────────────────────────────


@needs_tlc
def test_regression_exit_tla(tmp_path):
    """The latch: every invariant and liveness property holds past the race depth."""
    model = tla_extract.extract(afl_shim_model.ShimGuard)
    assert {"OneLanding", "FirstClaimant"} <= set(model.invariants)
    assert {"ExitLands", "LandingPops"} <= set(model.properties)

    assert _violated(afl_shim_model.ShimGuard, tmp_path, RACE_CALLS) == set()


@needs_tlc
def test_regression_prelatch_tla(tmp_path):
    """Negative control: CAS on pending lands twice, the second code replaces the first."""
    got = _violated(afl_shim_model.ShimExitPreLatch, tmp_path, RACE_CALLS)

    assert got == {"OneLanding", "FirstClaimant"}


# ── glib_quiet_print ────────────────────────────────────────────────────


@needs_tlc
def test_glib_model_holds(tmp_path):
    model = tla_extract.extract(glib_quiet_print_model.GlibQuietPrint)
    assert "QuietEndsRestored" in model.properties

    assert _violated(glib_quiet_print_model.GlibQuietPrint, tmp_path) == set()


@needs_tlc
def test_glib_save_own_fails(tmp_path, mutant):
    """Falsification: a repeated quiet_print that re-saves saves our own no-op."""
    cls = mutant(
        "gqp_save_own",
        "        if self._quieted:\n            return\n        self._orig_p = p",
        "        self._orig_p = p",
    )

    assert "NeverSaveOwn" in _violated(cls, tmp_path)


@needs_tlc
def test_glib_no_fairness_fails(tmp_path, mutant):
    """Adversarial: without fairness on unload the liveness property must fail."""
    cls = mutant("gqp_no_fair", 'FAIR = ("unload",)', "FAIR = ()")

    assert _violated(cls, tmp_path) == {"QuietEndsRestored"}


@needs_tlc
def test_glib_stuck_quiet_fails(tmp_path, mutant):
    """Adversarial: a loud_print that never clears print_quieted breaks liveness only."""
    cls = mutant(
        "gqp_stuck",
        "        self._cur_e = self._saved_e\n        self._quieted = False",
        "        self._cur_e = self._saved_e",
    )

    assert _violated(cls, tmp_path) == {"QuietEndsRestored"}


def test_temporal_both_tlc_formats():
    """TLC >= 2026 names the property; older releases do not."""
    new = tla_extract._TEMPORAL_RE.search(
        "Error: Temporal property QuietEndsRestored was violated."
    )
    old = tla_extract._TEMPORAL_RE.search("Error: Temporal properties were violated.")

    assert new.group(1) == "QuietEndsRestored"
    assert old is not None and old.group(1) is None


# ── C drift ─────────────────────────────────────────────────────────────


def _drift(mod, path: Path) -> list[str]:
    c_frontend = pytest.importorskip("c_frontend")
    pytest.importorskip("tree_sitter_c")
    return mod.check_c(c_frontend.parse(path))


def test_shim_drift_clean():
    assert _drift(afl_shim_model, _SHIM) == []


def test_drift_flags_plain_pending(tmp_path):
    """Adversarial: one plain read of __afl_exit_pending is reported."""
    atomic = "__atomic_load_n(&__afl_exit_pending, __ATOMIC_ACQUIRE)"
    c = tmp_path / "afl_shim.c"
    c.write_text(_SHIM.read_text().replace(atomic, "__afl_exit_pending", 1))

    bad = _drift(afl_shim_model, c)

    assert any("non-atomic access to __afl_exit_pending" in b for b in bad), bad


def test_glib_drift_clean():
    assert _drift(glib_quiet_print_model, _GLIB_H) == []


def test_glib_drift_early_return(tmp_path):
    """Falsification: dropping quiet_print's early return is drift."""
    h = tmp_path / "glib_quiet_print.h"
    text = _GLIB_H.read_text()
    guard = "    if (print_quieted) return;"
    assert guard in text
    h.write_text(text.replace(guard, ""))

    assert any(b.startswith("quiet_print: order") for b in _drift(glib_quiet_print_model, h))
