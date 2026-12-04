"""C -> TLA+ -> TLC (tools/c_to_tla.py): the model is generated from afl_shim.c, so
editing the C must change what TLC finds. Each mutant breaks one guard in the C text."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_c")
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
import c_to_tla  # noqa: E402
import tla_extract  # noqa: E402

_JAR = tla_extract.find_jar()
pytestmark = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_C = (_ROOT / "src/fuzzer_tool/adapters/afl_shim.c").read_text()


def _violations(c_text: str, tmp: Path) -> set[str]:
    c = tmp / "afl_shim.c"
    c.write_text(c_text)
    py = tmp / "shim_guard_c.py"
    py.write_text(c_to_tla.generate(c))
    res = tla_extract.check(
        tla_extract.extract(c_to_tla.load(py)), tmp / "tla", _JAR, tla_extract.Bounds()
    )
    assert res.completed
    return set(res.violations)


def test_shim_c_generates_a_model_that_holds(tmp_path):
    assert _violations(_C, tmp_path) == set()


def test_regression_c_to_tla_end_jump_lands(tmp_path):
    """__afl_guard_run's own siglongjmp(jb, pend) after entry() (#536) lands in the
    live frame: the generated ``end`` must catch it like every event, not leak it."""
    import ast

    c = tmp_path / "afl_shim.c"
    c.write_text(_C)
    tree = ast.parse(c_to_tla.generate(c))
    end = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "end")

    # The whole body is the try: nothing runs (or raises) outside it.
    assert len(end.body) == 1 and isinstance(end.body[0], ast.Try), ast.unparse(end)
    body = end.body[0]
    assert any(isinstance(n, ast.Raise) for s in body.body for n in ast.walk(s)), ast.unparse(end)

    (handler,) = body.handlers
    assert "_Jump" in ast.unparse(handler.type)
    assert "self._land()" in ast.unparse(handler)


def _once(old: str, new: str, nth: int = 0) -> str:
    assert _C.count(old) > nth, old
    parts = _C.split(old)
    return old.join(parts[: nth + 1]) + new + old.join(parts[nth + 1 :])


def _short_id(v) -> str:
    """The mutated C is no test id: it lands in PYTEST_CURRENT_TEST and java's exec fails (E2BIG)."""
    return v if len(str(v)) < 64 else "c"


@pytest.mark.parametrize(
    ("name", "mutated", "expected"),
    [
        # crash handler jumps without checking a frame exists
        (
            "crash_no_frame_check",
            _once("if (jb && __afl_guard_mine()) {", "if (__afl_guard_mine()) {"),
            "NoJumpToDeadFrame",
        ),
        # worker exit signal jumps with no frame
        (
            "exit_no_frame_check",
            _once("if (!jb || !code) return;", "if (!code) return;"),
            "NoJumpToDeadFrame",
        ),
        # tick jumps with no frame and no timed call (dropping only `!jb` is an equivalent
        # mutant: __afl_guard_timed is set only while a frame is live, and TLC agrees)
        ("tick_no_guards", _once("if (!jb || !__afl_guard_timed ||", "if ("), "NoJumpToDeadFrame"),
        # the landing path forgets to pop the frame
        ("landing_keeps_frame", _once("__afl_guard_jmp = prev;", "", 1), "NoDeadFrame"),
    ],
    ids=_short_id,
)
def test_c_mutants_are_caught(tmp_path, name, mutated, expected):
    assert expected in _violations(mutated, tmp_path)
