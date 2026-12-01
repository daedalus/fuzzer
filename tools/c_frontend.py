"""tree-sitter-c front end for src/fuzzer_tool/adapters/afl_shim.c.

tla_extract.py compiles Python; the shim is C. This module parses the C with
tree-sitter-c so a hand model (adapters/afl_shim_model.py) can be checked against
it for drift instead of trusted. It is not a C-to-TLA+ compiler.

    pip install tree-sitter tree-sitter-c

The shim cannot be parsed verbatim: attribute macros (``__AFL_NO_COV static void f``)
read as a type name and bury every definition in ERROR nodes (464 of them). So
``strip_annotation_macros`` blanks, with spaces (offsets and line numbers survive),
every object-like macro whose body is empty or only ``__attribute__((..))`` /
other such macros. What still fails to parse is top-level macro invocations
(``__AFL_DEF_OPEN(...)``), ``__attribute__`` after a declarator and ``musttail``;
``Parsed.errors_in`` says whether a given function is clean.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?![\w(])[ \t]*(.*?)\s*$", re.M)
_ATTR = re.compile(r"__attribute__\s*\(\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)\)")
_DIRECTIVE = re.compile(r"\s*#\s*(define|undef|ifdef|ifndef|if|elif|else|endif|include)")


def annotation_macros(src: str) -> set[str]:
    """Names whose every #define body is empty or only attributes / other such names."""
    bodies: dict[str, set[str]] = {}
    for m in _DEFINE.finditer(src):
        bodies.setdefault(m.group(1), set()).add(m.group(2))

    def only_annotations(body: str, known: set[str]) -> bool:
        rest = _ATTR.sub("", body).strip()
        return not re.search(r"[^\w\s]", rest) and all(t in known for t in re.findall(r"\w+", rest))

    known: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, bs in bodies.items():
            if name not in known and all(only_annotations(b, known) for b in bs):
                known.add(name)
                changed = True
    return known


def strip_annotation_macros(src: str) -> str:
    known = annotation_macros(src)
    if not known:
        return src
    pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(known))) + r")\b")
    blank = lambda m: " " * len(m.group(0))  # noqa: E731
    return "\n".join(
        line if _DIRECTIVE.match(line) else pat.sub(blank, line) for line in src.split("\n")
    )


@dataclass(frozen=True)
class Effect:
    kind: str  # "set" (assignment / ++ / --), "call"
    name: str
    line: int


@dataclass
class Parsed:
    src: bytes
    root: object
    functions: dict[str, list[object]] = field(default_factory=dict)

    def text(self, node) -> str:
        return self.src[node.start_byte : node.end_byte].decode("utf-8", "replace")

    def errors_in(self, node) -> int:
        n = 0
        stack = [node]
        while stack:
            cur = stack.pop()
            n += cur.type == "ERROR" or cur.is_missing
            stack.extend(cur.children)
        return n

    def effects(self, fn, vars_: set[str], calls: set[str]) -> list[Effect]:
        """Writes to *vars_* and calls of *calls* inside *fn*, in document order."""
        out: list[Effect] = []
        stack = [fn]
        while stack:
            n = stack.pop()
            stack.extend(reversed(n.children))
            line = n.start_point[0] + 1
            if n.type == "assignment_expression":
                lhs = n.child_by_field_name("left")
                if lhs is not None and lhs.type == "identifier" and self.text(lhs) in vars_:
                    out.append(Effect("set", self.text(lhs), line))
            elif n.type == "update_expression":
                arg = n.child_by_field_name("argument")
                if arg is not None and arg.type == "identifier" and self.text(arg) in vars_:
                    out.append(Effect("set", self.text(arg), line))
            elif n.type == "call_expression":
                f = n.child_by_field_name("function")
                if f is not None and f.type == "identifier" and self.text(f) in calls:
                    out.append(Effect("call", self.text(f), line))
        return out

    def guard_conditions(self, node) -> list[str]:
        """Text of every enclosing ``if`` condition, innermost first."""
        conds = []
        cur = node.parent
        while cur is not None:
            if cur.type == "if_statement":
                c = cur.child_by_field_name("condition")
                # only when node sits in the consequence, not in the condition itself
                if c is not None and not (c.start_byte <= node.start_byte < c.end_byte):
                    conds.append(self.text(c))
            cur = cur.parent
        return conds

    def calls_of(self, fn, name: str) -> list[object]:
        out = []
        stack = [fn]
        while stack:
            n = stack.pop()
            stack.extend(n.children)
            if n.type == "call_expression":
                f = n.child_by_field_name("function")
                if f is not None and f.type == "identifier" and self.text(f) == name:
                    out.append(n)
        return sorted(out, key=lambda n: n.start_byte)


def _declarator_name(decl) -> str | None:
    while decl is not None and decl.type != "identifier":
        nxt = decl.child_by_field_name("declarator")
        if nxt is None:
            nxt = next((c for c in decl.children if c.type in ("identifier", "function_declarator", "pointer_declarator", "parenthesized_declarator")), None)
        decl = nxt
    return decl


def parse(source: str | Path) -> Parsed:
    import tree_sitter_c as tsc
    from tree_sitter import Language, Parser

    text = Path(source).read_text() if isinstance(source, Path) or "\n" not in str(source) else source
    data = strip_annotation_macros(text).encode()
    tree = Parser(Language(tsc.language())).parse(data)
    p = Parsed(data, tree.root_node)
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "function_definition":
            ident = _declarator_name(n.child_by_field_name("declarator"))
            if ident is not None:
                p.functions.setdefault(p.text(ident), []).append(n)
            continue  # no nested definitions in C
        stack.extend(n.children)
    for defs in p.functions.values():
        defs.sort(key=lambda n: n.start_byte)
    return p
