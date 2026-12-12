"""Hard Rule 64 model of the --save-core trigger (adapters/coredump.py: CoreDumpTrigger).

The model passes; each mutant puts back one bug the trigger has had (or the one TLC
found) and must trip the invariant that guards it.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters import coredump  # noqa: E402

_JAR = tla_extract.find_jar()
pytestmark = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_SRC = Path(coredump.__file__).read_text()


def _check(cls, out: Path):
    return tla_extract.check(tla_extract.extract(cls), out, _JAR, tla_extract.Bounds())


def _mutant(tmp: Path, name: str, old: str, new: str, monkeypatch):
    assert _SRC.count(old) == 1, old
    path = tmp / f"core_trigger_{name}.py"
    path.write_text(_SRC.replace(old, new))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod.CoreDumpTrigger


def test_trigger_model_holds(tmp_path):
    res = _check(coredump.CoreDumpTrigger, tmp_path)
    assert res.completed and not res.violations


@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # the dump hangs off the mutation path only: seed replay / calibration crashes dropped
        (
            "dump_in_one_path",
            "        if self._novel and self._enabled:\n            if self._armed:\n                self._dump()\n            else:\n                self._queued = True\n",
            "",
            "NoCrashWithoutAttempt",
        ),
        # a run that ends mid-calibration drops its queued crashes without a word
        (
            "drop_silently",
            "        self._ended = True\n        self._drop_deferred()\n",
            "        self._ended = True\n",
            "NoLostDeferred",
        ),
        # arming forgets the queue instead of dumping it
        (
            "arm_forgets_queue",
            "            self._novel = True\n            self._dump()\n",
            "            self._novel = True\n",
            "NoCrashWithoutAttempt",
        ),
        # a clean exit with empty stderr returns without a word (found by TLC)
        (
            "silent_clean_exit",
            "        else:  # timeout, exec failure or a clean exit (stderr may be empty: still say why)\n            self._told = True\n",
            "        elif self._choice():\n            self._told = True\n",
            "NoSilentSkip",
        ),
        # --save-core ignored
        (
            "ignores_flag",
            "if self._novel and self._enabled:",
            "if self._novel:",
            "NoDumpWhenDisabled",
        ),
        # a duplicate signature dumps again
        (
            "dump_for_known",
            "if self._novel and self._enabled:",
            "if self._enabled:",
            "NoDumpForKnownCrash",
        ),
    ],
)
def test_trigger_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    res = _check(_mutant(tmp_path, name, old, new, monkeypatch), tmp_path / name)
    assert invariant in res.violations
