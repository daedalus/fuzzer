"""fuzz_loader.c direct timeout model (adapters/fuzz_loader_model.py): mutants, C drift.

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
_MODEL = _ROOT / "src" / "fuzzer_tool" / "adapters" / "fuzz_loader_model.py"
_SRC = _MODEL.read_text()


def _load(path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod


def _violations(mod, out: Path) -> set[str]:
    res = tla_extract.check(tla_extract.extract(mod.LoaderDirect), out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


@needs_tlc
def test_regression_loader_direct_model_holds(tmp_path, monkeypatch):
    """Control: the fixed handler checks clean (was NoLeakedLock)."""
    assert _violations(_load(_MODEL, monkeypatch), tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # The old handler: jump wherever the pc is.
        (
            "no_defer",
            "        if self._rt and not self._blocked and self._deferred < 1:  # LIBC_DEFER_TICKS",
            "        if False:",
            "NoLeakedLock",
        ),
        # Deferral that keeps the timer armed past the call.
        (
            "armed_after_jump",
            "        self._armed = False  # the one-shot timer fired and was not re-armed\n",
            "",
            "NoArmedIdle",
        ),
        # The old handler: jump with a FILE lock held.
        ("no_stdio_check", "        if self._stdio:\n", "        if False:\n", "NoLeakedLock"),
        # FILE lock deferral without a cap: a lock never released never times out.
        (
            "stdio_no_cap",
            "            if self._sdeferred < 1:  # STDIO_DEFER_TICKS",
            "            if True:",
            "StdioDeferBounded",
        ),
        # Residual not exempt: proves the jump at the cap is reachable in the bound.
        (
            "cap_counted",
            "        if self._lock and self._deferred < 1:",
            "        if self._lock:",
            "NoLeakedLock",
        ),
        # Unbounded deferral: a hang inside libc never ends.
        (
            "no_cap",
            "        if self._rt and not self._blocked and self._deferred < 1:  # LIBC_DEFER_TICKS",
            "        if self._rt and not self._blocked:",
            "DeferBounded",
        ),
    ],
)
def test_loader_direct_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"loader_mutant_{name}.py"
    path.write_text(_SRC.replace(old, new))
    found = _violations(_load(path, monkeypatch), tmp_path / name)
    assert invariant in found


@needs_tlc
def test_regression_loader_fast_syscall_jump(tmp_path, monkeypatch):
    """The old blocked_in_syscall: a pc on any syscall insn read as a parked wait.

    A tick just before ASAN's mmap under its region mutex then jumped.
    """
    old = "        if self._rt and not self._blocked and self._deferred < 1:  # LIBC_DEFER_TICKS"
    new = "        if self._rt and not (self._blocked or self._fast) and self._deferred < 1:"
    assert _SRC.count(old) == 1
    path = tmp_path / "loader_mutant_fast_syscall.py"
    path.write_text(_SRC.replace(old, new))
    assert "NoLeakedLock" in _violations(_load(path, monkeypatch), tmp_path / "fast")


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
def _drift(c_text: str, monkeypatch) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return _load(_MODEL, monkeypatch).check_c(c_frontend.parse(c_text))


def _c(monkeypatch) -> str:
    return (_ROOT / _load(_MODEL, monkeypatch).C_SOURCE).read_text()


def test_loader_direct_model_matches_c(monkeypatch):
    assert _drift(_c(monkeypatch), monkeypatch) == []


def test_regression_loader_jump_without_deferral(monkeypatch):
    """The old handler: siglongjmp with no runtime deferral."""
    c = _c(monkeypatch)
    old = "    long tick_us = defer_tick(uc);"
    assert c.count(old) == 1
    found = _drift(c.replace(old, "    long tick_us = 0;"), monkeypatch)
    assert any("timeout_handler" in f for f in found)


def test_regression_loader_stdio_check_after_runtime(monkeypatch):
    """The FILE-lock check must come first: a runtime pc must not skip it."""
    c = _c(monkeypatch)
    old = (
        "    if (holds_stdio_lock())\n"
        "        return ++stdio_deferred <= STDIO_DEFER_TICKS ? STDIO_TICK_US : 0;\n\n"
    )
    assert c.count(old) == 1
    moved = c.replace(old, "").replace(
        "    return ++libc_deferred <= LIBC_DEFER_TICKS ? FAST_TICK_US : 0;\n",
        old.replace("\n\n", "\n")
        + "    return ++libc_deferred <= LIBC_DEFER_TICKS ? FAST_TICK_US : 0;\n",
    )
    found = _drift(moved, monkeypatch)
    assert any("holds_stdio_lock" in f for f in found)


def test_new_writer_of_libc_deferred_is_caught(monkeypatch):
    found = _drift(
        _c(monkeypatch) + "\nstatic void reset_deferred(void) { libc_deferred = 0; }\n", monkeypatch
    )
    assert any("reset_deferred" in f for f in found)
