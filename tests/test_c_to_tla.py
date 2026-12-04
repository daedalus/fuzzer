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


# Deferred bodies: run only when called. A class body runs at definition.
_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
# Statements the generator emits inside end's try; anything else is a deviation.
_TRY_OK = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.If, ast.Expr, ast.Raise, ast.Pass)


def _raises(nodes: list[ast.AST]) -> list[ast.Raise]:
    """Raises under *nodes* that run as part of them: nested defs never do."""
    out, stack = [], list(nodes)
    while stack:
        n = stack.pop()
        if isinstance(n, _NESTED):
            continue
        if isinstance(n, ast.Raise):
            out.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return out


def _is_jump(node: ast.expr | None) -> bool:
    """Exactly ``_Jump`` or ``_Jump(...)``; ``_JumpOther`` is not a jump."""
    target = node.func if isinstance(node, ast.Call) else node
    return isinstance(target, ast.Name) and target.id == "_Jump"


def _is_land(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and ast.unparse(stmt.value) == "self._land()"


def _shape_problems(body: ast.Try) -> list[str]:
    """Deviations from the generated template: statements, causes, clauses."""
    bad = []
    stmts = [n for st in body.body for n in ast.walk(st) if isinstance(n, ast.stmt)]
    bad += [
        f"unexpected {type(n).__name__} in try body" for n in stmts if not isinstance(n, _TRY_OK)
    ]
    if any(isinstance(n, ast.Raise) and n.cause is not None for n in stmts):
        bad.append("raise with a cause")
    if body.orelse or body.finalbody:
        bad.append("else/finally clause")
    return bad


def _end_problems(end: ast.FunctionDef) -> list[str]:
    """Why a generated ``end`` would leak a jump; empty when every jump lands.

    Whitelist of the generator's template, not a blacklist of bad forms:

        try:
            <assignments, if, calls>   raise _Jump()   (at least once, no ``from``)
        except _Jump:
            self._land()                (the handler's only statement)

    Whether the raise is reachable is the TLC test's job
    (test_shim_c_generates_a_model_that_holds).
    """
    if len(end.body) != 1 or not isinstance(end.body[0], ast.Try):
        return ["body not wholly inside one try"]

    body = end.body[0]
    bad = _shape_problems(body)
    raises = _raises(body.body)
    if not raises:
        bad.append("no raise inside the try")
    if any(not _is_jump(r.exc) for r in raises):
        bad.append("raise other than _Jump")
    if _raises([*body.handlers, *body.orelse, *body.finalbody]):
        bad.append("raise outside the try body")

    # One handler, the bare name _Jump (``except _Jump():`` catches nothing),
    # landing as its only statement: no exit can skip the landing.
    handlers = body.handlers
    named = [h for h in handlers if isinstance(h.type, ast.Name) and h.type.id == "_Jump"]
    if len(named) != len(handlers):
        bad.append("handler other than _Jump")
    if len(named) != 1 or len(named[0].body) != 1 or not _is_land(named[0].body[0]):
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


@pytest.mark.parametrize(
    ("name", "old", "new", "problem"),
    [
        (
            "raise_in_handler",
            "self._land()",
            "self._land()\n        raise RuntimeError()",
            "raise outside the try body",
        ),
        (
            "raise_in_finally",
            "        self._land()\n",
            "        self._land()\n    finally:\n        raise RuntimeError()\n",
            "raise outside the try body",
        ),
        ("lookalike_raise", "raise _Jump()", "raise _JumpOther()", "raise other than _Jump"),
        (
            "shadowing_handler",
            "    except _Jump:",
            "    except Exception:\n        pass\n    except _Jump:",
            "handler other than _Jump",
        ),
        (
            "conditional_land",
            "        self._land()",
            "        if False:\n            self._land()",
            "no _Jump handler",
        ),
        (
            "nested_def_raise",
            "        if self._havoc():\n            raise _Jump()\n",
            "        def _f():\n            raise _Jump()\n",
            "no raise",
        ),
    ],
)
def test_adversarial_end_review(name, old, new, problem):
    """Review on #543: escaping raises, lookalikes, shadowing, conditional landing."""
    test_adversarial_end_check(name, old, new, problem)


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


@pytest.mark.parametrize(
    ("name", "old", "new", "problem"),
    [
        (
            "nested_handler",
            "        if self._havoc():\n            raise _Jump()\n",
            "        try:\n            raise _Jump()\n        except _Jump:\n            pass\n",
            "unexpected Try",
        ),
        (
            "early_return",
            "        self._land()",
            "        return\n        self._land()",
            "no _Jump handler",
        ),
        ("raise_from", "raise _Jump()", "raise _Jump() from 1", "raise with a cause"),
        ("call_handler", "except _Jump:", "except _Jump():", "no _Jump handler"),
        (
            "class_raise",
            "        self._in_entry = False\n",
            "        self._in_entry = False\n        class C:\n            raise RuntimeError()\n",
            "raise other than _Jump",
        ),
    ],
)
def test_regression_end_check_holes(name, old, new, problem):
    """Review on #544: checker holes closed by whitelisting the generated template."""
    test_adversarial_end_check(name, old, new, problem)
