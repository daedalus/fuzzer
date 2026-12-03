"""ffmpeg_read.c ownership model (targets/ffmpeg_read_model.py): findings, mutants, C drift.

The unmodified model is the control: it must report exactly the known findings.
Each mutant removes one line the C relies on and must trip the invariant that
line protects.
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
_MODEL = _ROOT / "targets" / "ffmpeg_read_model.py"
_SRC = _MODEL.read_text()


def _load(path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod


def _violations(mod, out: Path) -> set[str]:
    res = tla_extract.check(tla_extract.extract(mod.FfmpegRead), out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


def _mutant(tmp_path: Path, monkeypatch, name: str, old: str, new: str):
    assert _SRC.count(old) == 1, old
    path = tmp_path / f"ffmpeg_mutant_{name}.py"
    path.write_text(_SRC.replace(old, new))
    return _load(path, monkeypatch)


@needs_tlc
def test_regression_ffmpeg_read_model_holds(tmp_path, monkeypatch):
    """Control: the fixed design checks clean (was NoDoubleFree, NoFmtLeak)."""
    assert _violations(_load(_MODEL, monkeypatch), tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # Private heap without the forget: the next call frees reclaimed memory.
        (
            "no_forget",
            "        if not self._ph or not self._abandoned:\n            return",
            "        return",
            "NoUseAfterFree",
        ),
        # Watchdog armed under an in-process host: a jump leaves it ticking between calls.
        (
            "no_standdown",
            "        if not self._host_alarm:\n            self._wd_on = True",
            "        self._wd_on = True",
            "NoArmedIdle",
        ),
        # Without the entry cleanup a jumped call's decoder is overwritten.
        (
            "no_entry_cleanup",
            "        self._pkt_unref()\n        self._cleanup_decoders()\n        self._step()\n\n",
            "        self._pkt_unref()\n        self._step()\n\n",
            "SlotEmptyAtOpen",
        ),
        # Free before clear: a jump in between frees g_io_state again next call.
        (
            "io_free_first",
            "            self._io_ptr = False  # g_io_state = NULL\n            self._step()\n            self._free_io()  # av_free(io)",
            "            self._free_io()\n            self._step()\n            self._io_ptr = False",
            "NoDoubleFree",
        ),
        # No global owner for an opened context: a jump strands it.
        ("fmt_unowned", "        self._fmt_ptr = True  # g_fmt_ctx = fmt_ctx\n", "", "NoFmtLeak"),
        # No owner mid-open: a jump in the probe strands the half-built context.
        (
            "opening_unowned",
            "        self._open_ptr = True  # g_fmt_opening = fmt_ctx\n",
            "",
            "NoFmtLeak",
        ),
        # Reclaim ignores the whitelist sentinel: frees again inside FFmpeg's free.
        (
            "no_sentinel",
            "        if not self._wl:\n            return  # inside FFmpeg's free: leak, never re-free\n",
            "",
            "NoDoubleFree",
        ),
        # Private heap without forgetting g_fmt_opening: reads the reclaimed struct.
        (
            "opening_not_forgotten",
            "        self._open_ptr = False  # g_fmt_opening = NULL (forget)\n",
            "",
            "NoUseAfterFree",
        ),
    ],
)
def test_ffmpeg_read_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    assert invariant in _violations(_mutant(tmp_path, monkeypatch, name, old, new), tmp_path / name)


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
def _model(monkeypatch):
    return _load(_MODEL, monkeypatch)


def _drift(c_text: str, monkeypatch) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return _model(monkeypatch).check_c(c_frontend.parse(c_text))


def _c(monkeypatch) -> str:
    return (_ROOT / _model(monkeypatch).C_SOURCE).read_text()


def test_ffmpeg_read_model_matches_c(monkeypatch):
    assert _drift(_c(monkeypatch), monkeypatch) == []


def test_regression_ffmpeg_io_state_free_before_clear(monkeypatch):
    """Bug 1: av_free(g_io_state) before the NULL store double-frees after a jump."""
    c = _c(monkeypatch)
    old = "        FuzzIOState *io = g_io_state;\n        g_io_state = NULL;\n        av_free(io);"
    assert c.count(old) == 1
    found = _drift(
        c.replace(old, "        av_free(g_io_state);\n        g_io_state = NULL;"), monkeypatch
    )
    assert any("frees through g_io_state" in f for f in found)


def test_regression_ffmpeg_fmt_ctx_not_forgotten(monkeypatch):
    """Bug 2: the private-heap forget must drop g_fmt_ctx too."""
    c = _c(monkeypatch)
    old = "    g_fmt_ctx = NULL;\n    g_fmt_opening = NULL;\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, "    g_fmt_opening = NULL;\n"), monkeypatch)
    assert any("fuzz_forget_abandoned_state" in f for f in found)


def test_regression_ffmpeg_reclaim_without_sentinel(monkeypatch):
    """The mid-open reclaim must check protocol_whitelist before freeing."""
    c = _c(monkeypatch)
    old = "    if (!fmt->protocol_whitelist) return;\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, ""), monkeypatch)
    assert any("protocol_whitelist" in f for f in found)


def test_regression_ffmpeg_opening_not_forgotten(monkeypatch):
    """The private-heap forget must drop g_fmt_opening too."""
    c = _c(monkeypatch)
    old = "    g_fmt_opening = NULL;\n    g_open_opts = NULL;\n    memset(g_decs"
    assert c.count(old) == 1
    found = _drift(c.replace(old, "    g_open_opts = NULL;\n    memset(g_decs"), monkeypatch)
    assert any("fuzz_forget_abandoned_state" in f for f in found)


def test_new_owner_of_io_state_is_caught(monkeypatch):
    found = _drift(
        _c(monkeypatch) + "\nstatic void fuzz_new_owner(void) { g_io_state = NULL; }\n", monkeypatch
    )
    assert any("fuzz_new_owner" in f for f in found)
