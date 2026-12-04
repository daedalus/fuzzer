#!/usr/bin/env python3
"""Find test functions with identical bodies.

Identity = normalized AST of (params, decorators, body); docstrings and
comments are ignored, ``pass``-only stubs skipped. Largest groups first.

Cross-file groups may bind different module-level names (a per-file
``SCHED`` class, helper or ``FLAGS``): same text, different test. Check
the imports before merging.

Usage: tools/find_dup_tests.py [PATH ...]   (default: tests/)
"""

from __future__ import annotations

import ast
import sys
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = "tests"
TEST_GLOB = "test_*.py"
TEST_PREFIX = "test"
SELF = "self"

_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Hit:
    """One test function in a duplicate group."""

    path: Path
    owner: str  # enclosing class, "" at module level
    name: str
    line: int
    size: int  # body lines after the def


def _strip_doc(body: list[ast.stmt]) -> list[ast.stmt]:
    # Docstrings differ between copies; they are not behavior.
    first = body[0] if body else None
    is_doc = (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )
    return body[1:] if is_doc else body


def _params(fn: _FuncDef, method: bool) -> str:
    # Drop a method's leading ``self`` so it matches its module-level copy;
    # at module level ``self`` is an ordinary fixture.
    args = fn.args
    pos = args.args
    if method and pos and pos[0].arg == SELF:
        args = ast.arguments(**{**vars(args), "args": pos[1:]})
    return ast.dump(args)


def _uses_self(body: list[ast.stmt]) -> bool:
    return any(isinstance(n, ast.Name) and n.id == SELF for s in body for n in ast.walk(s))


def _key(fn: _FuncDef, owner: str = "") -> tuple | None:
    body = _strip_doc(fn.body)
    if not body or (len(body) == 1 and isinstance(body[0], ast.Pass)):
        return None

    decos = tuple(ast.dump(d) for d in fn.decorator_list)
    # `self.helper()` resolves per class: identical text, different test.
    receiver = owner if owner and _uses_self(body) else ""
    kind = type(fn).__name__  # async and sync tests run differently
    return (kind, receiver, _params(fn, bool(owner)), decos, tuple(ast.dump(s) for s in body))


def _test_off(node: ast.stmt) -> bool:
    """``__test__ = False`` in a class body (pytest's opt-out)."""
    if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
        return False
    named = any(isinstance(t, ast.Name) and t.id == "__test__" for t in node.targets)
    return named and node.value.value is False


def _collectable(cls: ast.ClassDef) -> bool:
    """pytest skips ``Test*`` classes with ``__init__`` or ``__test__ = False``."""
    if not cls.name.startswith("Test"):
        return False
    init = any(isinstance(n, _FuncDef) and n.name == "__init__" for n in cls.body)
    return not init and not any(_test_off(n) for n in cls.body)


def _collected(tree: ast.Module):
    """(owner, test function) pairs pytest collects: module-level tests and
    methods of collectable ``Test*`` classes (nested ones too), never
    anything inside a function."""
    stack: list[tuple[str, list[ast.stmt]]] = [("", tree.body)]
    while stack:
        owner, body = stack.pop()
        for node in body:
            if isinstance(node, ast.ClassDef) and _collectable(node):
                stack.append((node.name, node.body))
            elif isinstance(node, _FuncDef) and node.name.startswith(TEST_PREFIX):
                yield owner, node


def _scan(path: Path, groups: dict) -> None:
    # tokenize.open honours the encoding cookie (PEP 263).
    try:
        with tokenize.open(path) as fh:
            tree = ast.parse(fh.read(), filename=str(path))
    except (SyntaxError, UnicodeDecodeError) as exc:
        print(f"skip {path}: {exc}", file=sys.stderr)
        return

    for owner, fn in _collected(tree):
        key = _key(fn, owner)
        if key is None:
            continue

        size = (fn.end_lineno or fn.lineno) - fn.lineno
        groups[key].append(Hit(path, owner, fn.name, fn.lineno, size))


def find_dups(roots: list[Path]) -> list[list[Hit]]:
    """Return groups of 2+ identical tests under *roots*, largest first."""
    groups: dict[tuple, list[Hit]] = defaultdict(list)
    seen: set[Path] = set()  # overlapping roots: scan each file once
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob(TEST_GLOB))
        for path in files:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            _scan(path, groups)

    dups = [g for g in groups.values() if len(g) > 1]
    dups.sort(key=lambda g: (-g[0].size, str(g[0].path), g[0].line))
    return dups


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv] or [Path(DEFAULT_ROOT)]
    dups = find_dups(roots)

    for group in dups:
        print("---")
        for h in group:
            print(f"  {h.path}:{h.line} {h.owner}.{h.name} ({h.size} lines)")

    print(f"{len(dups)} groups", file=sys.stderr)
    return 1 if dups else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
