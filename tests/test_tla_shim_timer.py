"""afl_shim.c guard timer model (adapters/afl_timer_model.py): mutants, C drift.

The unmodified model is the control and checks clean. Each mutant removes one
line the C relies on and must trip the invariant that line protects.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
import tla_extract  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_MODEL = _ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_timer_model.py"
_SRC = _MODEL.read_text()
_STDIO_IF = "        if self._stdio and self._sdeferred < 1:  # STDIO_DEFER_US / period"
_LIBC_IF = "        if self._rt and self._deferred < 1:  # LIBC_DEFER_TICKS"


def _load(path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod


def _violations(mod, out: Path) -> set[str]:
    res = tla_extract.check(tla_extract.extract(mod.ShimTimer), out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


@needs_tlc
def test_regression_shim_timer_model_holds(tmp_path, monkeypatch):
    """Control: the fixed handler checks clean (was NoLeakedLock)."""
    assert _violations(_load(_MODEL, monkeypatch), tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # The old handler: jump with a FILE lock held.
        ("no_stdio_check", _STDIO_IF, "        if False:", "NoLeakedLock"),
        # FILE lock deferral without a cap: a lock never released never times out.
        ("stdio_no_cap", _STDIO_IF, "        if self._stdio:", "StdioDeferBounded"),
        # Stdio residual not exempt: proves the jump at the stdio cap is reachable.
        (
            "stdio_cap_counted",
            "        if self._stdio and self._sdeferred < 1:\n            self._leaked",
            "        if self._stdio:\n            self._leaked",
            "NoLeakedLock",
        ),
        # No runtime deferral: jump inside a libc lock.
        ("no_libc_defer", _LIBC_IF, "        if False:", "NoLeakedLock"),
        # Unbounded runtime deferral: a hang inside libc never ends.
        ("libc_no_cap", _LIBC_IF, "        if self._rt:", "DeferBounded"),
    ],
)
def test_shim_timer_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"timer_mutant_{name}.py"
    path.write_text(_SRC.replace(old, new))
    found = _violations(_load(path, monkeypatch), tmp_path / name)
    assert invariant in found


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
def _drift(c_text: str, monkeypatch) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return _load(_MODEL, monkeypatch).check_c(c_frontend.parse(c_text))


def _c(monkeypatch) -> str:
    return (_ROOT / _load(_MODEL, monkeypatch).C_SOURCE).read_text()


_STDIO_CALL = "    if (__afl_stdio_defer()) return;\n"
_LIBC_CALL = "    if (__afl_libc_defer(__afl_sym_pc_of(uc))) return;\n"


def test_shim_timer_model_matches_c(monkeypatch):
    assert _drift(_c(monkeypatch), monkeypatch) == []


def test_regression_shim_jump_without_stdio_defer(monkeypatch):
    """The old handler: no FILE-lock deferral before the jump."""
    c = _c(monkeypatch)
    assert c.count(_STDIO_CALL) == 1
    found = _drift(c.replace(_STDIO_CALL, ""), monkeypatch)
    assert any("__afl_timeout_handler" in f for f in found)


def test_shim_stdio_check_after_libc_is_caught(monkeypatch):
    """The FILE-lock check must come first: a runtime pc must not skip it."""
    c = _c(monkeypatch)
    pair = _STDIO_CALL + _LIBC_CALL
    assert c.count(pair) == 1
    found = _drift(c.replace(pair, _LIBC_CALL + _STDIO_CALL), monkeypatch)
    assert any("order changed" in f for f in found)


def test_new_writer_of_tick_stdio_is_caught(monkeypatch):
    found = _drift(
        _c(monkeypatch) + "\nstatic void reset_stdio(void) { __afl_tick_stdio = 0; }\n",
        monkeypatch,
    )
    assert any("reset_stdio" in f for f in found)
