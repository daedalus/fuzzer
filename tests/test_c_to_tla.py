"""C -> TLA+ -> TLC (tools/c_to_tla.py): the model is generated from afl_shim.c, so
editing the C must change what TLC finds. Each mutant breaks one guard in the C text."""

import ast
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


@needs_tlc
def test_shim_c_generates_a_model_that_holds(tmp_path):
    assert _violations(_C, tmp_path) == set()


def _end_problems(end: ast.FunctionDef) -> list[str]:
    """Why a generated ``end`` would leak a jump; empty when every jump lands.

    end must be one try, every raise in it ``raise _Jump(...)`` (at least one: the
    #536 pending jump), caught by a ``_Jump`` handler that calls ``self._land()``.
    """
    if len(end.body) != 1 or not isinstance(end.body[0], ast.Try):
        return ["body not wholly inside one try"]

    body = end.body[0]
    raises = [n for s in body.body for n in ast.walk(s) if isinstance(n, ast.Raise)]
    bad = []
    if not raises:
        bad.append("no raise inside the try")
    if any(not r.exc or "_Jump" not in ast.unparse(r.exc).split("(")[0] for r in raises):
        bad.append("raise other than _Jump")

    handlers = [h for h in body.handlers if h.type is not None and ast.unparse(h.type) == "_Jump"]
    if len(handlers) != 1 or "self._land()" not in ast.unparse(handlers[0]):
        bad.append("no _Jump handler that lands")
    return bad


def _end_of(src: str) -> ast.FunctionDef:
    return next(
        n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "end"
    )


def test_regression_c_to_tla_end_jump_lands(tmp_path):
    """__afl_guard_run's own siglongjmp(jb, pend) after entry() (#536) lands in the
    live frame: the generated ``end`` must catch it like every event, not leak it."""
    c = tmp_path / "afl_shim.c"
    c.write_text(_C)
    end = _end_of(c_to_tla.generate(c))
    assert _end_problems(end) == [], ast.unparse(end)


_GOOD_END = """
def end(self):
    try:
        if self._havoc():
            raise _Jump()
        self._in_entry = False
    except _Jump:
        self._land()
"""


@pytest.mark.parametrize(
    ("name", "old", "new", "problem"),
    [
        ("control", "", "", None),
        (
            "outside_try",
            "    try:\n        if",
            "    if True:\n        pass\n    try:\n        if",
            "body not wholly",
        ),
        ("other_raise", "raise _Jump()", "raise RuntimeError()", "raise other than _Jump"),
        ("no_raise", "raise _Jump()", "pass", "no raise"),
        ("no_land", "self._land()", "pass", "no _Jump handler"),
        ("wrong_handler", "except _Jump:", "except RuntimeError:", "no _Jump handler"),
    ],
)
def test_adversarial_end_check(name, old, new, problem):
    """The checker itself: the control passes, each broken end is flagged (Hard Rule 46)."""
    src = _GOOD_END.replace(old, new) if old else _GOOD_END
    found = _end_problems(_end_of(src))
    if problem is None:
        assert found == []
    else:
        assert any(problem in f for f in found), (name, found)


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
@needs_tlc
def test_c_mutants_are_caught(tmp_path, name, mutated, expected):
    assert expected in _violations(mutated, tmp_path)
