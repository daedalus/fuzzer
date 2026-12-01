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


def _mutant(tmp_path: Path, name: str, old: str, new: str):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"shim_mutant_{name}.py"
    path.write_text(_SRC.replace(old, new))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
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
        ("no_frame_check", "if self._jmp and self._on_owner():", "if self._on_owner():", "NoUncaught"),
        # The frame pointer is not cleared on the landing path: the next fault resumes a dead frame.
        ("jmp_kept", "        self._jmp = False\n        self._timed = False\n        self._in_entry", "        self._timed = False\n        self._in_entry", "NoDeadFrame"),
        # A hand-back that is not recorded leaves the frame silently unguarded.
        ("no_hand_back", "        self._handed_back = True\n", "", "HandlersLiveInFrame"),
    ],
)
def test_shim_guard_mutants_are_caught(tmp_path, name, old, new, invariant):
    res = _check(_mutant(tmp_path, name, old, new), tmp_path / name)
    assert invariant in res.violations
