"""C -> TLA+ -> TLC over integer state (tools/c_to_tla.py --spec wguard).

The write guard's nesting counters (``__afl_wguard_depth`` / ``__afl_wguard_tdepth``) and the
``siglongjmp`` landing that restores them are translated from afl_shim.c into tla.Kind.INT
fields. Each mutant edits the C text and must trip the invariant that guards that line; a
translation that silently dropped the counters would pass the unmutated C and miss all of them.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_c")
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
import c_to_tla  # noqa: E402
import tla_extract  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_C = (_ROOT / "src/fuzzer_tool/adapters/afl_shim.c").read_text()
_SPEC = c_to_tla.SHIM_WGUARD


def _generate(c_text: str, tmp: Path) -> str:
    c = tmp / "afl_shim.c"
    c.write_text(c_text)
    return c_to_tla.generate(c, _SPEC)


def _violations(c_text: str, tmp: Path) -> set[str]:
    py = tmp / "shim_wguard_c.py"
    py.write_text(_generate(c_text, tmp))
    model = tla_extract.extract(c_to_tla.load(py, _SPEC.name))
    res = tla_extract.check(model, tmp / "tla", _JAR, c_to_tla.tla_extract_bounds(_SPEC))
    assert res.completed
    return set(res.violations)


def _once(old: str, new: str) -> str:
    assert _C.count(old) == 1, (old, _C.count(old))
    return _C.replace(old, new, 1)


def test_translation_keeps_the_counters_and_the_atomics():
    src = _generate(_C, Path(__import__("tempfile").mkdtemp()))
    # open: the old value of the atomic fetch_add decides the unlock
    assert "_a0 = self._depth" in src and "self._depth = (self._depth + 1)" in src
    assert "if (_a0 == 0):" in src
    # close: sub_fetch is the new value
    assert "self._depth = (self._depth - 1)" in src and "if (self._depth == 0):" in src
    # land: the unsigned difference, the restore and the bulk subtract
    assert "lost = (self._tdepth - self._snap)" in src
    assert "self._tdepth = self._snap" in src and "self._depth = (self._depth - lost)" in src
    assert "self._writable = False" in src and "self._writable = True" in src


@needs_tlc
def test_write_guard_c_generates_a_model_that_holds(tmp_path):
    assert _violations(_C, tmp_path) == set()


_LAND_RELOCK = (
    "__atomic_sub_fetch(&__afl_wguard_depth, lost, __ATOMIC_ACQ_REL) == 0)\n"
    "        mprotect(__afl_wguard_base, __afl_wguard_len, PROT_READ);"
)


def _short_id(v) -> str:
    """The mutated C is no test id: it lands in PYTEST_CURRENT_TEST and java's exec fails (E2BIG)."""
    return v if len(str(v)) < 64 else "c"


@needs_tlc
@pytest.mark.parametrize(
    ("name", "mutated", "expected"),
    [
        # close forgets this thread's share
        ("close_keeps_tdepth", _once("    __afl_wguard_tdepth--;\n", ""), "DepthIsTdepth"),
        # landing forgets to put the thread's count back to the snapshot
        (
            "land_keeps_tdepth",
            _once("    __afl_wguard_tdepth = (uint32_t)snap;\n", ""),
            "DepthIsTdepth",
        ),
        # landing relocks with the wrong protection: the segment stays writable at depth 0
        (
            "land_relocks_writable",
            _once(_LAND_RELOCK, _LAND_RELOCK.replace("PROT_READ);", "PROT_READ | PROT_WRITE);")),
            "WritableIffOpen",
        ),
        # landing gives back one bracket instead of the lost ones
        (
            "land_subtracts_one",
            _once("&__afl_wguard_depth, lost,", "&__afl_wguard_depth, 1,"),
            "DepthIsTdepth",
        ),
        # last close compares against 1: the relock never happens at depth 0
        (
            "close_wrong_threshold",
            _once(
                "__atomic_sub_fetch(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 0",
                "__atomic_sub_fetch(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 1",
            ),
            "WritableIffOpen",
        ),
        # open tests the new value instead of the old: the 0 -> 1 unlock never fires
        (
            "open_tests_new_value",
            _once(
                "__atomic_fetch_add(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 0",
                "__atomic_add_fetch(&__afl_wguard_depth, 1, __ATOMIC_ACQ_REL) == 0",
            ),
            "WritableIffOpen",
        ),
    ],
    ids=_short_id,
)
def test_c_mutants_are_caught(tmp_path, name, mutated, expected):
    assert mutated != _C
    assert expected in _violations(mutated, tmp_path), name


def test_unsupported_integer_arithmetic_stops_instead_of_being_abstracted(tmp_path):
    """A counter the translator can not model exactly must not turn into a havoc."""
    mutated = _once(
        "uint32_t lost = __afl_wguard_tdepth - (uint32_t)snap;",
        "uint32_t lost = __afl_wguard_tdepth * (uint32_t)snap;",
    )
    with pytest.raises(SystemExit, match="cannot translate integer expression exactly"):
        _generate(mutated, tmp_path)


def test_unknown_mprotect_protection_stops(tmp_path):
    mutated = _once(_LAND_RELOCK, _LAND_RELOCK.replace("PROT_READ);", "PROT_NONE);"))
    with pytest.raises(SystemExit, match="not in the effect table"):
        _generate(mutated, tmp_path)
