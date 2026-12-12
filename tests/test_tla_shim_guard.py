"""afl_shim.c guard-frame model (adapters/afl_shim_model.py): control + falsification.

Each mutant removes one line the C relies on and must trip the invariant that line
protects; the unmutated model must pass them all. Also pins the extractor fix for
``@tla.opaque(True, False)``: ``False`` used to render as the truthy string "False",
so the False branch was never explored (mutant ``no_hand_back`` passed).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters import afl_shim_model  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_SRC = Path(afl_shim_model.__file__).read_text()


def _check(cls, out: Path) -> tla_extract.CheckResult:
    return tla_extract.check(tla_extract.extract(cls), out, _JAR, tla_extract.Bounds())


def _mutant(tmp_path: Path, name: str, old: str, new: str, monkeypatch):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"shim_mutant_{name}.py"
    path.write_text(_SRC.replace(old, new))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod.ShimGuard


@needs_tlc
def test_shim_guard_model_holds(tmp_path):
    res = _check(afl_shim_model.ShimGuard, tmp_path)
    assert res.completed and not res.violations


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # __afl_crash_handler jumps without checking a frame exists: a dead-frame jump.
        (
            "no_frame_check",
            "if self._jmp and self._on_owner():",
            "if self._on_owner():",
            "NoUncaught",
        ),
        # The frame pointer is not cleared on the landing path: the next fault resumes a dead frame.
        (
            "jmp_kept",
            "        self._jmp = False\n        self._timed = False\n        self._in_entry",
            "        self._timed = False\n        self._in_entry",
            "NoDeadFrame",
        ),
        # A hand-back that is not recorded leaves the frame silently unguarded.
        ("no_hand_back", "        self._handed_back = True\n", "", "HandlersLiveInFrame"),
    ],
)
def test_shim_guard_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    res = _check(_mutant(tmp_path, name, old, new, monkeypatch), tmp_path / name)
    assert invariant in res.violations


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
_ROOT = Path(__file__).resolve().parent.parent
_C = (_ROOT / afl_shim_model.C_SOURCE).read_text()


def _drift(c_text: str) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return afl_shim_model.check_c(c_frontend.parse(c_text))


def test_shim_model_matches_c():
    assert _drift(_C) == []


@pytest.mark.parametrize(
    ("name", "old", "new", "needle"),
    [
        (
            "timed_not_cleared",
            "__afl_guard_timed = 0;\n        siglongjmp(*jb, sig);",
            "siglongjmp(*jb, sig);",
            "not cleared",
        ),
        (
            "no_owner_check",
            "if (jb && __afl_guard_mine()) {",
            "if (jb) {",
            "guarded by __afl_guard_mine",
        ),
        ("no_early_return", "if (!__afl_guard_mine()) return;", "if (0) return;", "owner check"),
        (
            "extra_frame_write",
            "    __afl_guard_jmp = prev;\n    __afl_guard_timed = prev_timed;\n    /* A crash or exit",
            "    __afl_guard_jmp = prev;\n    __afl_guard_jmp = prev;\n    __afl_guard_timed = prev_timed;\n    /* A crash or exit",
            "model assumes 3",
        ),
    ],
)
def test_c_drift_is_caught(name, old, new, needle):
    assert _C.count(old) == 1, name
    assert any(needle in f for f in _drift(_C.replace(old, new)))


def test_new_writer_of_the_frame_pointer_is_caught():
    found = _drift(_C + "\nvoid __afl_new_writer(void) { __afl_guard_jmp = NULL; }\n")
    assert any("__afl_new_writer" in f for f in found)
