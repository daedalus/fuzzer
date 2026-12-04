"""afl_shim.c cmplog operand-window model (adapters/afl_cmplog_model.py): mutants, C drift.

The unmodified model is the control and checks clean. Each mutant reverts one
decision the C relies on and must trip the invariant that decision protects;
``memrchr_clamped`` is the pre-fix C (tail window cut back to its head).
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters import afl_cmplog_model  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_SRC = Path(afl_cmplog_model.__file__).read_text()
_MEMRCHR = '        """memrchr found nothing'
_MEMCHR = '        """memchr found nothing'
_UNKNOWN = '        """A compare hook with operands'


def _load(tmp_path: Path, name: str, src: str, monkeypatch):
    path = tmp_path / f"cmplog_mutant_{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)  # dropped after the test
    spec.loader.exec_module(mod)
    return mod.ShimCmplog


def _violations(cls, out: Path) -> set[str]:
    res = tla_extract.check(tla_extract.extract(cls), out, _JAR, tla_extract.Bounds())
    assert res.completed
    return set(res.violations)


def _swap_call(entry_doc: str, old: str, new: str) -> str:
    """Swap the writer call inside the entry whose docstring starts with *entry_doc*."""
    i = _SRC.index(entry_doc)
    j = _SRC.index(old, i)
    return _SRC[:j] + new + _SRC[j + len(old) :]


@needs_tlc
def test_shim_cmplog_model_holds(tmp_path):
    assert _violations(afl_cmplog_model.ShimCmplog, tmp_path) == set()


@needs_tlc
@pytest.mark.parametrize(
    ("name", "entry", "old", "new", "invariant"),
    [
        # Pre-fix C: memrchr through the clamp keeps the head of its tail window.
        ("memrchr_clamped", _MEMRCHR, "self._bytes_read()", "self._bytes()", "AnchorKept"),
        # memchr through the clamp: a crossing head window is logged at half width.
        ("memchr_clamped", _MEMCHR, "self._bytes_read()", "self._bytes()", "FullWidth"),
        # Dropping the clamp for unknown-extent operands reads an unmapped page.
        ("unknown_unclamped", _UNKNOWN, "self._bytes()", "self._bytes_read()", "NoUnmappedRead"),
    ],
)
def test_shim_cmplog_mutants_are_caught(tmp_path, monkeypatch, name, entry, old, new, invariant):
    cls = _load(tmp_path, name, _swap_call(entry, old, new), monkeypatch)
    assert invariant in _violations(cls, tmp_path / name)


# ── C drift check (tools/c_frontend.py, tree-sitter-c) ──────────────
_C = (_ROOT / afl_cmplog_model.C_SOURCE).read_text()
_RCHR_CALL = "__afl_cmplog_bytes_read((const unsigned char *)s + (n - k), needle, k, -1);"


def _drift(c_text: str) -> list[str]:
    pytest.importorskip("tree_sitter_c")
    import c_frontend

    return afl_cmplog_model.check_c(c_frontend.parse(c_text))


def test_shim_cmplog_model_matches_c():
    assert _drift(_C) == []


@pytest.mark.parametrize(
    ("name", "old", "new", "needle"),
    [
        # The fix reverted: memrchr back on the clamped writer.
        (
            "memrchr_clamped",
            _RCHR_CALL,
            "__afl_cmplog_bytes((const unsigned char *)s + (n - k), needle, k, -1);",
            "memrchr",
        ),
        # memrchr logging its head window again (the original bug).
        ("memrchr_head", _RCHR_CALL, "__afl_cmplog_bytes_read(s, needle, k, -1);", "tail window"),
        # The clamped writer losing its page clamp.
        (
            "clamp_dropped",
            "size_t ka = __afl_readable_len(a, k), kb = __afl_readable_len(b, k);\n"
            "    __afl_cmplog_emit(",
            "size_t ka = k, kb = k;\n    __afl_cmplog_emit(",
            "__afl_cmplog_bytes: no page clamp",
        ),
    ],
)
def test_shim_cmplog_c_drift_is_caught(name, old, new, needle):
    assert _C.count(old) == 1, name
    assert any(needle in f for f in _drift(_C.replace(old, new)))


def test_adversarial_new_unclamped_caller_is_caught():
    """A hook outside the model taking the no-clamp path must be listed first."""
    extra = "\nvoid *__afl_new_hook(const void *s) { __afl_cmplog_bytes_read(s, s, 4, -1); return 0; }\n"
    assert any("__afl_new_hook" in f for f in _drift(_C + extra))
