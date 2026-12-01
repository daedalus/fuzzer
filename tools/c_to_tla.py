#!/usr/bin/env python3
"""C -> TLA+ -> TLC for afl_shim.c's guard frame.

    python tools/c_to_tla.py --check                 # parse C, generate model, run TLC
    python tools/c_to_tla.py --out DIR [--c FILE]    # keep the generated files

Pipeline (nothing hand-written between the C and TLC):

    afl_shim.c ─tree-sitter-c─> AST ─translate─> shim_guard_c.py (@tla.machine) ─tla_extract─> .tla/.cfg ─TLC

The translator is an abstraction, not a C compiler. SPEC says which C globals are
state (all become BOOL: pointer non-NULL / flag set), which calls are environment
choices, which are inlined, and where ``__afl_guard_run`` splits around ``entry(...)``.
Everything else is dropped or havoc'd:

    tracked global x         -> self._x
    NULL / 0 / &local        -> False / False / True
    !  &&  ||  ==0  !=0      -> not / and / or
    other expression         -> self._havoc()   (both outcomes explored)
    expression statement     -> dropped unless it assigns state or calls an inlined function
    if with empty arms       -> dropped (so is a local nobody reads)
    siglongjmp(*jb, ..)      -> raise _Jump()   (jb: a local copy of a tracked pointer)
    sigsetjmp landing        -> the else branch becomes ``_land``; ``entry(..)`` is the yield
                                point: begin / (signals, exit, tick) / end are separate entries,
                                so TLC checks the invariants while the frame is live
    for / while              -> ``if havoc:`` once; ``if (c) continue|break;`` guards the rest
    #if / #ifdef             -> evaluated over SPEC.defines (unknown names are 0)

Locals read in another part than the one that wrote them become fields.
"""

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT), str(Path(__file__).resolve().parent)]

import c_frontend  # noqa: E402


@dataclass
class Spec:
    state: dict[str, str]  # C global -> field name
    inline: set[str]  # C functions translated as methods and called as such
    jump_vars: set[str]  # locals whose `siglongjmp(*v, ..)` is a guard jump
    choice_calls: dict[str, str]  # C call -> opaque choice method
    ghost_on_call: dict[str, str]  # C call -> ghost field set True after it
    defines: dict[str, int] = field(default_factory=dict)
    run_fn: str = "__afl_guard_run"
    yield_call: str = "entry"
    # entry name -> (C function, requires)
    events: dict[str, tuple[str, str | None]] = field(default_factory=dict)


SHIM_GUARD = Spec(
    state={"__afl_guard_jmp": "_jmp", "__afl_guard_timed": "_timed", "__afl_handlers_live": "_live"},
    inline={
        "__afl_install_crash_handlers",
        "__afl_restore_crash_handlers",
        "__afl_take_crash_handlers",
        "__afl_crash_handler",
        "__afl_guard_escape",
        "__afl_exit_handler",
        "__afl_timeout_handler",
        "__afl_check_crash_handlers",
    },
    jump_vars={"jb"},
    choice_calls={"__afl_guard_mine": "_on_owner"},
    ghost_on_call={"__afl_restore_crash_handlers": "_handed_back"},
    defines={"__AFL_CRASH_SYM": 1, "__AFL_CMPLOG": 1},
    events={
        "crash": ("__afl_crash_handler", None),
        "exit_call": ("__afl_guard_escape", None),
        "exit_signal": ("__afl_exit_handler", None),
        "tick_signal": ("__afl_timeout_handler", None),
        "health_check": ("__afl_check_crash_handlers", "not self._in_entry"),
        "signals_claim": ("__afl_take_crash_handlers", "not self._in_entry"),
    },
)

_INVARIANTS = {
    "NoJumpToDeadFrame": "not self._dead_jump",
    "NoDeadFrame": "(not self._jmp) or self._in_entry",
    "UnwoundBetweenCalls": "self._in_entry or (not self._jmp and not self._timed)",
    "HandlersLiveInFrame": "(not self._in_entry) or self._live or self._handed_back",
}
_GHOSTS = ("_in_entry", "_handed_back", "_dead_jump")


# ── IR ──────────────────────────────────────────────────────────
@dataclass
class S:
    kind: str  # assign_field, assign_local, if, raise, return, call, ghost
    text: str = ""  # target (assign*), call text, ghost name
    expr: str = ""  # value / condition (with \x00local\x00 placeholders)
    reads: set[str] = field(default_factory=set)
    body: list["S"] = field(default_factory=list)
    orelse: list["S"] = field(default_factory=list)


def _norm(n: str) -> str:
    return "c_" + n.removeprefix("__afl_")


class Translator:
    def __init__(self, parsed: c_frontend.Parsed, spec: Spec):
        self.p = parsed
        self.sp = spec
        self.locals: set[str] = set()

    # ── expressions: (python text, locals read) ──
    def expr(self, n) -> tuple[str, set[str]]:
        t = n.type
        txt = self.p.text(n)
        if t == "parenthesized_expression":
            return self.expr(n.named_children[0])
        if t == "cast_expression":
            return self.expr(n.child_by_field_name("value"))
        if t == "identifier":
            if txt in self.sp.state:
                return f"self.{self.sp.state[txt]}", set()
            if txt in self.locals:
                return f"\x00{txt}\x00", {txt}
            return ("False", set()) if txt == "NULL" else ("self._havoc()", set())
        if t == "null":
            return "False", set()
        if t == "number_literal":
            digits = re.sub(r"[uUlL]+$", "", txt)
            try:
                return ("True" if int(digits, 0) else "False"), set()
            except ValueError:
                return "self._havoc()", set()
        if t == "unary_expression":
            op = self.p.text(n.child_by_field_name("operator"))
            if op == "!":
                e, r = self.expr(n.child_by_field_name("argument"))
                return f"(not {e})", r
        if t == "pointer_expression" and self.p.text(n.child_by_field_name("operator")) == "&":
            return "True", set()
        if t == "binary_expression":
            op = self.p.text(n.child_by_field_name("operator"))
            l, r = n.child_by_field_name("left"), n.child_by_field_name("right")
            if op in ("&&", "||"):
                (a, ra), (b, rb) = self.expr(l), self.expr(r)
                return f"({a} {'and' if op == '&&' else 'or'} {b})", ra | rb
            if op in ("==", "!=") and self.p.text(r) in ("0", "NULL"):
                a, ra = self.expr(l)
                return (f"(not {a})" if op == "==" else a), ra
        if t == "call_expression":
            f = n.child_by_field_name("function")
            name = self.p.text(f)
            if name in self.sp.choice_calls:
                return f"self.{self.sp.choice_calls[name]}()", set()
        return "self._havoc()", set()

    # ── statements ──
    def block(self, nodes, in_loop: bool = False) -> list[S]:
        out: list[S] = []
        items = list(nodes)
        for i, n in enumerate(items):
            if n.type == "if_statement" and in_loop and self._is_jump(n.child_by_field_name("consequence")) \
                    and n.child_by_field_name("alternative") is None:
                # `if (c) continue;` -> the rest of the body runs only when not c
                cond, reads = self.expr(n.child_by_field_name("condition"))
                rest = self.block(items[i + 1 :], in_loop)
                if rest:
                    out.append(S("if", expr=f"(not {cond})", reads=reads, body=rest))
                return out
            out += self.stmt(n, in_loop)
        return out

    @staticmethod
    def _is_jump(n) -> bool:
        while n is not None and n.type == "compound_statement" and len(n.named_children) == 1:
            n = n.named_children[0]
        return n is not None and n.type in ("continue_statement", "break_statement")

    def stmt(self, n, in_loop: bool) -> list[S]:
        t = n.type
        if t == "compound_statement":
            return self.block(self._members(n), in_loop)
        if t in ("preproc_if", "preproc_ifdef"):
            return self.block(self._preproc_members(n), in_loop)
        if t == "declaration":
            out = []
            for d in n.children_by_field_name("declarator"):
                if d.type != "init_declarator":
                    continue
                name = self._decl_name(d.child_by_field_name("declarator"))
                if name is None:
                    continue
                self.locals.add(name)
                e, r = self.expr(d.child_by_field_name("value"))
                out.append(S("assign_local", text=name, expr=e, reads=r))
            return out
        if t == "expression_statement" and n.named_children:
            return self.expr_stmt(n.named_children[0])
        if t == "if_statement":
            cond, reads = self.expr(n.child_by_field_name("condition"))
            body = self.stmt(n.child_by_field_name("consequence"), in_loop)
            alt = n.child_by_field_name("alternative")
            orelse = self.stmt(alt.named_children[0], in_loop) if alt is not None else []
            return [S("if", expr=cond, reads=reads, body=body, orelse=orelse)] if body or orelse else []
        if t in ("for_statement", "while_statement", "do_statement"):
            body_node = n.child_by_field_name("body")
            body = self.stmt(body_node, True) if body_node is not None else []
            return [S("if", expr="self._havoc()", body=body)] if body else []
        if t == "return_statement":
            return [S("return")]
        return []

    def expr_stmt(self, e) -> list[S]:
        if e.type == "assignment_expression":
            lhs = self.p.text(e.child_by_field_name("left"))
            op = self.p.text(e.child_by_field_name("operator"))
            val, reads = self.expr(e.child_by_field_name("right")) if op == "=" else ("self._havoc()", set())
            if lhs in self.sp.state:
                return [S("assign_field", text=self.sp.state[lhs], expr=val, reads=reads)]
            if lhs in self.locals:
                return [S("assign_local", text=lhs, expr=val, reads=reads)]
            return []
        if e.type == "call_expression":
            name = self.p.text(e.child_by_field_name("function"))
            if name == "siglongjmp":
                args = e.child_by_field_name("arguments").named_children
                first = self.p.text(args[0]).lstrip("*") if args else ""
                return [S("raise")] if first in self.sp.jump_vars else []
            if name in self.sp.inline:
                out = [S("call", text=_norm(name))]
                if name in self.sp.ghost_on_call:
                    out.append(S("ghost", text=self.sp.ghost_on_call[name]))
                return out
        return []

    def _members(self, n):
        return [c for c in n.children if c.type not in ("{", "}")]

    def _preproc_members(self, n) -> list:
        """Children of the taken branch of an #if / #ifdef (condition evaluated over defines)."""
        if n.type == "preproc_ifdef":
            name = self.p.text(n.child_by_field_name("name"))
            taken = bool(self.sp.defines.get(name)) ^ (self.p.text(n.children[0]) == "#ifndef")
        else:
            taken = self._eval_cond(n.child_by_field_name("condition"))
        skip = {"#if", "#ifdef", "#ifndef", "#endif", "identifier", "preproc_arg"}
        body = [
            c for c in n.children
            if c.type not in skip and c.type not in ("preproc_else", "preproc_elif", "preproc_elifdef")
            and c is not n.child_by_field_name("condition") and c is not n.child_by_field_name("name")
        ]
        alt = n.child_by_field_name("alternative")
        if taken:
            return body
        if alt is None:
            return []
        if alt.type == "preproc_else":
            return [c for c in alt.children if c.type != "#else"]
        return self._preproc_members(alt)

    def _eval_cond(self, c) -> bool:
        text = self.p.text(c)
        text = re.sub(r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(int(m.group(1) in self.sp.defines)), text)
        text = re.sub(r"[A-Za-z_]\w*", lambda m: str(self.sp.defines.get(m.group(0), 0)), text)
        text = text.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(text, {"__builtins__": {}}))  # noqa: S307  digits and operators only
        except Exception:
            return False

    @staticmethod
    def _decl_name(d) -> str | None:
        while d is not None and d.type != "identifier":
            nxt = d.child_by_field_name("declarator")
            d = nxt if nxt is not None else next((c for c in d.children if c.is_named), None)
        return None if d is None else d.text.decode()

    def func(self, name: str) -> list[S]:
        defs = self.p.functions.get(name)
        if not defs:
            raise SystemExit(f"[!] {name} not found in the C source")
        fn = defs[0]
        self.locals = set()
        return self.block(self._members(fn.child_by_field_name("body")))

    def split_run(self) -> tuple[list[S], list[S], list[S]]:
        """__afl_guard_run -> (begin, end, land) around ``entry(..)`` and the sigsetjmp else."""
        fn = self.p.functions[self.sp.run_fn][0]
        self.locals = set()
        members = self._flatten(self._members(fn.child_by_field_name("body")))
        pre, land, i = [], [], 0
        while i < len(members) and "sigsetjmp" not in self.p.text(members[i]):
            pre.append(members[i])
            i += 1
        setjmp = members[i]
        code = self._decl_name(setjmp.children_by_field_name("declarator")[0].child_by_field_name("declarator"))
        branch = members[i + 1]
        assert branch.type == "if_statement" and self.p.text(branch.child_by_field_name("condition")).replace(" ", "") == f"({code}==0)", "sigsetjmp pattern changed"
        before, after = self._split_at_call(self._members(branch.child_by_field_name("consequence")))
        tail = members[i + 2 :]
        self.locals.add(code)
        return self.block(pre) + self.block(before), self.block(after), self.block(tail)

    def _flatten(self, nodes) -> list:
        out = []
        for n in nodes:
            if n.type in ("preproc_if", "preproc_ifdef"):
                out += self._flatten(self._preproc_members(n))
            else:
                out.append(n)
        return out

    def _split_at_call(self, nodes):
        nodes = self._flatten(nodes)
        for i, n in enumerate(nodes):
            if self.sp.yield_call + "(" in self.p.text(n).split("\n")[0] and "rc" in self.p.text(n):
                return nodes[:i], nodes[i + 1 :]
        raise SystemExit(f"[!] no `{self.sp.yield_call}(..)` call in the guard run")


# ── emission ────────────────────────────────────────────────────
def _live_locals(parts: list[list[S]]) -> set[str]:
    live: set[str] = set()

    def walk(ss):
        for s in ss:
            yield s
            yield from walk(s.body)
            yield from walk(s.orelse)

    allstmts = [s for part in parts for s in walk(part)]
    changed = True
    while changed:
        changed = False
        for s in allstmts:
            if s.kind == "assign_local" and s.text not in live:
                continue
            if not s.reads <= live:
                live |= s.reads
                changed = True
    return live


def _drop_returns(ss: list[S]) -> list[S]:
    """In a split part of __afl_guard_run every return is the function's exit: the part ends."""
    for s in ss:
        s.body, s.orelse = _drop_returns(s.body), _drop_returns(s.orelse)
    return [s for s in ss if s.kind != "return"]


def _prune(ss: list[S], live: set[str]) -> list[S]:
    out = []
    for s in ss:
        if s.kind == "assign_local" and s.text not in live:
            continue
        if s.kind == "if":
            s.body, s.orelse = _prune(s.body, live), _prune(s.orelse, live)
            if not s.body and not s.orelse:
                continue
        out.append(s)
    return out


def _render(ss: list[S], ind: str, promoted: set[str]) -> list[str]:
    def sub(e: str) -> str:
        return re.sub(r"\x00(\w+)\x00", lambda m: f"self._{m.group(1)}" if m.group(1) in promoted else m.group(1), e)

    out: list[str] = []
    for s in ss:
        if s.kind == "assign_field":
            out.append(f"{ind}self.{s.text} = {sub(s.expr)}")
        elif s.kind == "assign_local":
            tgt = f"self._{s.text}" if s.text in promoted else s.text
            out.append(f"{ind}{tgt} = {sub(s.expr)}")
        elif s.kind == "if":
            out.append(f"{ind}if {sub(s.expr)}:")
            out += _render(s.body, ind + "    ", promoted) or [f"{ind}    pass"]
            if s.orelse:
                out.append(f"{ind}else:")
                out += _render(s.orelse, ind + "    ", promoted)
        elif s.kind == "raise":
            out.append(f"{ind}raise _Jump()")
        elif s.kind == "return":
            out.append(f"{ind}return")
        elif s.kind == "call":
            out.append(f"{ind}self.{s.text}()")
        elif s.kind == "ghost":
            out.append(f"{ind}self.{s.text} = True")
    return out or [f"{ind}pass"]


def _assigned(ss: list[S]) -> set[str]:
    out = set()
    for s in ss:
        if s.kind == "assign_local":
            out.add(s.text)
        out |= _assigned(s.body) | _assigned(s.orelse)
    return out


def _read(ss: list[S]) -> set[str]:
    out = set()
    for s in ss:
        out |= s.reads | _read(s.body) | _read(s.orelse)
    return out


def generate(c_path: Path, spec: Spec = SHIM_GUARD) -> str:
    parsed = c_frontend.parse(c_path)
    tr = Translator(parsed, spec)
    begin, end, land = (_drop_returns(p) for p in tr.split_run())
    methods = {_norm(n): tr.func(n) for n in sorted(spec.inline)}
    # liveness over every part, then prune and promote cross-part locals
    parts = [begin, end, land, *methods.values()]
    live = _live_locals(parts)
    begin, end, land = (_prune(p, live) for p in (begin, end, land))
    methods = {k: _prune(v, live) for k, v in methods.items()}
    promoted = (_assigned(begin) & (_read(end) | _read(land))) | (_assigned(end) & _read(land))
    fields = [*spec.state.values(), *_GHOSTS, *(f"_{p}" for p in sorted(promoted))]
    inv = ",\n".join(f"        {k!r}: {v!r}" for k, v in _INVARIANTS.items())
    st = ",\n".join(f'        "{f}": tla.Kind.BOOL' for f in fields)
    L = [
        '"""GENERATED by tools/c_to_tla.py from afl_shim.c: do not edit."""',
        "",
        "from fuzzer_tool.core import tla",
        "",
        "",
        "class _Jump(Exception):",
        '    """siglongjmp(*jb, ..)."""',
        "",
        "",
        f"@tla.machine(\n    state={{\n{st},\n    }},\n    invariants={{\n{inv},\n    }},\n    init=tla.Init.ASSUMED,\n)",
        "class ShimGuardC:",
        "    def __init__(self):",
        *[f"        self.{f} = False" for f in fields],
        "",
        "    @tla.opaque(True, False)",
        "    def _on_owner(self):",
        '        """__afl_guard_mine()."""',
        "",
        "    @tla.opaque(True, False)",
        "    def _havoc(self):",
        '        """A condition the translation does not model."""',
        "",
    ]
    for name, body in methods.items():
        L += [f"    def {name}(self):", *_render(body, "        ", promoted), ""]
    L += [
        "    def _land(self):",
        "        # the sigsetjmp landing (else branch of the `code == 0` test)",
        *_render(land, "        ", promoted),
        "        self._in_entry = False",
        "        self._handed_back = False",
        "",
        '    @tla.entry(tla.Phase.CALL, requires="not self._in_entry")',
        "    def begin(self):",
        "        # __afl_guard_run up to entry(..)",
        *_render(begin, "        ", promoted),
        "        self._in_entry = True",
        "        self._handed_back = False",
        "",
        '    @tla.entry(tla.Phase.CALL, requires="self._in_entry")',
        "    def end(self):",
        "        # entry(..) returned: the rest of the code == 0 branch",
        *_render(end, "        ", promoted),
        "        self._in_entry = False",
        "        self._handed_back = False",
        "",
    ]
    for ev, (cfn, req) in spec.events.items():
        dec = f'    @tla.entry(tla.Phase.CALL, requires="{req}")' if req else "    @tla.entry(tla.Phase.CALL)"
        L += [
            dec,
            f"    def {ev}(self):",
            f'        """{cfn}"""',
            "        try:",
            f"            self.{_norm(cfn)}()",
            "        except _Jump:",
            "            if self._in_entry:",
            "                self._land()",
            "            else:",
            "                self._dead_jump = True",
            "",
        ]
    src = "\n".join(L)
    _no_dead_code(src)
    return src


def _no_dead_code(src: str) -> None:
    import ast

    for node in ast.walk(ast.parse(src)):
        for attr in ("body", "orelse"):
            blk = getattr(node, attr, None)
            if isinstance(blk, list):
                for a, b in zip(blk, blk[1:]):
                    if isinstance(a, ast.Return | ast.Raise):
                        raise SystemExit(f"[!] generated code is unreachable after line {a.lineno}")
        if isinstance(node, ast.Name) and node.id in ("timeout_us", "si"):
            raise SystemExit(f"[!] untranslated C parameter {node.id}")


def load(py: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(py.stem, py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[py.stem] = mod
    spec.loader.exec_module(mod)
    return mod.ShimGuardC


def run(c_path: Path, out: Path, check: bool, bounds=None) -> int:
    import tla_extract

    out.mkdir(parents=True, exist_ok=True)
    py = out / "shim_guard_c.py"
    py.write_text(generate(c_path))
    print(f"[*] {c_path.name} -> {py}")
    model = tla_extract.extract(load(py))
    for h in model.havoc:
        print(f"[havoc] {h}")
    bounds = bounds or tla_extract.Bounds()
    if not check:
        tla_extract.write(model, out, bounds)
        print(f"[*] wrote {out}/{model.name}.tla")
        return 0
    return tla_extract._run_checks(model, out, bounds, tla_extract.Backend.TLC, None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--c", type=Path, default=_ROOT / "src/fuzzer_tool/adapters/afl_shim.c")
    ap.add_argument("--out", type=Path, default=Path.home() / "fuzzing" / "tla" / "shim_guard_c")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    return run(a.c, a.out, a.check)


if __name__ == "__main__":
    sys.exit(main())
