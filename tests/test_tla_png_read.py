"""png_read.c ownership model (targets/png_read_model.py): mutants, C drift.

The unmodified model is the control and checks clean. Each mutant puts back
one bug the C had and must trip the invariant that guards it.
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
_MODEL = _ROOT / "targets" / "png_read_model.py"
_SRC = _MODEL.read_text()


def _load(path: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod


def _violations(mod, out: Path) -> set[str]:
    m = tla_extract.extract(mod.PngRead)
    res = tla_extract.check(m, out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


@needs_tlc
def test_regression_png_read_model_holds(tmp_path, monkeypatch):
    """Control: the fixed harness checks clean (was NoDoubleFree, FdBounded)."""
    assert _violations(_load(_MODEL, monkeypatch), tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "old", "new", "invariant"),
    [
        # The old order: free, then clear; a jump between leaves _row_ptr dangling.
        (
            "free_before_clear",
            "            self._rowp = False\n            self._step()  # a jump here leaks the row\n"
            "            self._free_blk()\n",
            "            self._free_blk()\n            self._step()\n            self._rowp = False\n",
            "NoDoubleFree",
        ),
        # The old source: tmpfile() opened per exec, closed only on return paths.
        (
            "tmpfile",
            '        """png_src over the caller\'s buffer: no FILE, no fd."""\n',
            "        self._fds += 1\n",
            "FdBounded",
        ),
    ],
)
def test_png_read_mutants_are_caught(tmp_path, monkeypatch, name, old, new, invariant):
    src = _SRC
    assert src.count(old) == 1, old
    src = src.replace(old, new)
    if name == "tmpfile":
        close = '        """Nothing to close."""\n'
        assert src.count(close) == 1
        src = src.replace(close, "        self._fds -= 1\n")
    path = tmp_path / f"png_mutant_{name}.py"
    path.write_text(src)
    assert invariant in _violations(_load(path, monkeypatch), tmp_path / name)


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
def _drift(c_text: str, monkeypatch) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return _load(_MODEL, monkeypatch).check_c(c_frontend.parse(c_text))


def _c(monkeypatch) -> str:
    return (_ROOT / _load(_MODEL, monkeypatch).C_SOURCE).read_text()


def test_png_read_model_matches_c(monkeypatch):
    assert _drift(_c(monkeypatch), monkeypatch) == []


def test_regression_png_read_free_before_clear(monkeypatch):
    """free_row freeing before the clear: the model's free_before_clear mutant."""
    c = _c(monkeypatch)
    old = "    _row_ptr = NULL;\n    free(row);\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, "    free(row);\n    _row_ptr = NULL;\n"), monkeypatch)
    assert any("free_row" in f for f in found)


def test_regression_png_read_tmpfile_back(monkeypatch):
    """A FILE source in fuzz_png again: the model's tmpfile mutant."""
    c = _c(monkeypatch)
    old = "    png_src src = {buf, size, 0};\n"
    assert c.count(old) == 1
    found = _drift(c.replace(old, old + "    FILE *f = tmpfile();\n"), monkeypatch)
    assert any("fuzz_png" in f for f in found)


def test_png_read_setjmp_after_first_call_is_caught(monkeypatch):
    """libpng erroring before the setjmp is armed would longjmp into a dead frame."""
    c = _c(monkeypatch)
    arm = "    if (setjmp(png_jmpbuf)) {"
    call = "    png_set_read_fn(png_ptr, &src, user_read_data);\n"
    assert c.count(arm) == 1 and c.count(call) == 1
    moved = c.replace(call, "").replace(arm, call + arm)
    found = _drift(moved, monkeypatch)
    assert any("fuzz_png" in f for f in found)
