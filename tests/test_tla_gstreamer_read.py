"""gstreamer_read.c ownership model (targets/gstreamer_read_model.py): mutants, C drift.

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
_MODEL = _ROOT / "targets" / "gstreamer_read_model.py"
_SRC = _MODEL.read_text()


def _load(path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod


def _violations(mod, out: Path) -> set[str]:
    m = tla_extract.extract(mod.GstreamerRead)
    res = tla_extract.check(m, out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


@needs_tlc
def test_regression_gstreamer_read_model_holds(tmp_path, monkeypatch):
    """Control: the fixed harness checks clean (was NoWedge)."""
    assert _violations(_load(_MODEL, monkeypatch), tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # The old harness: a jump inside a linked-in mutex wedged later calls.
        ("no_repair", "        if self._in_exec:\n            self._repair()\n", "", "NoWedge"),
        # Abandon never detected: the flag is not raised around the exec.
        ("no_mark", "        self._in_exec = True\n", "", "NoWedge"),
        # Leftover slots kept: release_owned touches a jumped call's objects.
        (
            "no_leftover_drop",
            "        if self._np > 0 or self._ns > 0:  # leftovers: drop the slots only\n"
            "            self._np = 0\n            self._ns = 0\n            self._stale = False\n",
            "",
            "NoTouchAbandoned",
        ),
        # Owned objects released before the demuxer: its dispose unlinks freed pads.
        (
            "demux_last",
            "        self._free_demux()\n        self._release_owned()\n",
            "        self._release_owned()\n        self._free_demux()\n",
            "NoUseAfterFree",
        ),
        # Ledger written after the lock: a jump between leaves it held, unrecorded.
        (
            "record_after_lock",
            "        self._rec = True  # held_push\n        self._step()\n"
            "        self._reg = True  # __real_g_mutex_lock\n",
            "        self._reg = True\n        self._step()\n        self._rec = True\n",
            "HeldRecorded",
        ),
        # Entry dropped before the unlock: same window on the way out.
        (
            "drop_before_unlock",
            "        self._reg = False  # __real_g_mutex_unlock\n        self._step()\n"
            "        self._rec = False  # held_drop\n",
            "        self._rec = False\n        self._step()\n        self._reg = False\n",
            "HeldRecorded",
        ),
        # Repair unlocks without trylock: a free ledger entry aborts in GLib.
        (
            "repair_no_trylock",
            "            self._reg = True  # __real_g_mutex_trylock: held either way\n",
            "",
            "NoStrayUnlock",
        ),
        # No sink cap: a many-track file grows the slot array.
        ("no_sink_cap", "        if self._ns >= 2:  # _MAX_S", "        if False:", "SlotsBounded"),
    ],
)
def test_gstreamer_read_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"gst_mutant_{name}.py"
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


def test_gstreamer_read_model_matches_c(monkeypatch):
    assert _drift(_c(monkeypatch), monkeypatch) == []


def test_regression_gstreamer_no_lock_repair(monkeypatch):
    """The old entry point: no repair of a lock a jumped exec held."""
    c = _c(monkeypatch)
    old = "    if (g_in_exec) repair_locks();\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, ""), monkeypatch)
    assert any("fuzz_gstreamer" in f for f in found)


def test_gstreamer_release_order_swap_is_caught(monkeypatch):
    """Sinks before parsers: a parser's dispose would unlink a freed sink."""
    c = _c(monkeypatch)
    old = "gst_object_unref(g_parser_els[i]);"
    assert c.count(old) == 1
    swapped = c.replace(old, "@P@").replace(
        "gst_object_unref(g_sinks[i]);", "gst_object_unref(g_parser_els[i]);"
    )
    found = _drift(swapped.replace("@P@", "gst_object_unref(g_sinks[i]);"), monkeypatch)
    assert any("release_owned" in f for f in found)


def test_gstreamer_record_after_lock_is_caught(monkeypatch):
    """held_push after the real lock: the model's record_after_lock mutant."""
    c = _c(monkeypatch)
    old = "    held_push(m);\n    __real_g_mutex_lock(m);\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, "    __real_g_mutex_lock(m);\n    held_push(m);\n"), monkeypatch)
    assert any("__wrap_g_mutex_lock" in f for f in found)


def test_regression_gstreamer_repair_without_trylock(monkeypatch):
    """repair_locks unlocking a free mutex: GLib aborts (false SIGABRT crash)."""
    c = _c(monkeypatch)
    old = "        __real_g_mutex_trylock(m);\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, ""), monkeypatch)
    assert any("repair_locks" in f for f in found)


def test_new_writer_of_in_exec_is_caught(monkeypatch):
    found = _drift(
        _c(monkeypatch) + "\nstatic void clear_exec(void) { g_in_exec = 0; }\n", monkeypatch
    )
    assert any("clear_exec" in f for f in found)
