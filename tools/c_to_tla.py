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

Integer state (``Spec.ints``, tla.Kind.INT, event-only specs such as SHIM_WGUARD): a C integer
global is a bounded counter; comparisons, ``+``/``-``, ``++``/``--``/``+=``/``-=`` and ``return
<int>`` are translated exactly; ``__atomic_fetch_add / add_fetch / fetch_sub / sub_fetch`` on one
are hoisted into explicit statements before the comparison they sit in; an unsigned wrap shows up
as an out-of-range store (``IntNoUnderflow``). Anything else over an integer fails loudly
(SystemExit) rather than becoming a havoc: a silently abstracted counter checks nothing.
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
    # Integer state (event-only specs, see generate_events). Every int is a tla.Kind.INT field.
    ints: dict[str, str] = field(default_factory=dict)  # C integer global -> field name
    params: dict[str, str] = field(default_factory=dict)  # C parameter -> field holding it
    # call -> (argument index, argument text -> (bool field, value set after the call))
    effects: dict[str, tuple[int, dict[str, tuple[str, bool]]]] = field(default_factory=dict)
    name: str = "ShimGuardC"
    event_only: bool = False
    bools: tuple[str, ...] = ()
    int_fields: tuple[str, ...] = ()
    invariants: dict[str, str] = field(default_factory=dict)
    assume: dict[str, object] = field(default_factory=dict)
    snap_fn: str = ""  # C function whose return value the `enter` glue stores in `snap`
    end_events: tuple[
        str, ...
    ] = ()  # events that end the guarded call (glue: in_call off, restored recorded)


SHIM_GUARD = Spec(
    state={
        "__afl_guard_jmp": "_jmp",
        "__afl_guard_timed": "_timed",
        "__afl_handlers_live": "_live",
    },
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

SHIM_WGUARD = Spec(
    state={},
    inline=set(),
    jump_vars=set(),
    choice_calls={},
    ghost_on_call={},
    # __x86_64__ unset: only the MPROTECT guard path (the PKEY branches are PKRU register ops)
    defines={},
    ints={"__afl_wguard_depth": "_depth", "__afl_wguard_tdepth": "_tdepth"},
    params={"snap": "_snap"},
    effects={
        "mprotect": (
            2,
            {"PROT_READ | PROT_WRITE": ("_writable", True), "PROT_READ": ("_writable", False)},
        )
    },
    name="ShimWguardC",
    event_only=True,
    bools=("_writable", "_in_call", "_restored"),
    int_fields=("_depth", "_tdepth", "_snap"),
    # event -> (C function, caller-side requirement)
    events={
        "open": ("__afl_wguard_mp_open", None),
        # environment: a bracket closes only what its own thread opened since the call began
        "close": (
            "__afl_wguard_mp_close",
            "self._tdepth > 0 and (not self._in_call or self._tdepth > self._snap)",
        ),
        "land": ("__afl_wguard_land", "self._in_call"),
    },
    snap_fn="__afl_wguard_snap",
    end_events=("land",),
    invariants={
        # the segment is writable exactly while a bracket is open
        "WritableIffOpen": "self._writable == (self._depth > 0)",
        # one thread: the shared count is this thread's share
        "DepthIsTdepth": "self._depth == self._tdepth",
        # the call ended, by return or by siglongjmp: the brackets were back at their entry count
        "LandRestores": "self._restored",
    },
    assume={
        "_depth": 0,
        "_tdepth": 0,
        "_snap": 0,
        "_writable": False,
        "_in_call": False,
        "_restored": True,
    },
)

SPECS = {"guard": SHIM_GUARD, "wguard": SHIM_WGUARD}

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
        self.int_locals: set[str] = set()
        self.pre: list[S] = []  # statements an atomic read-modify-write hoists before its statement

    # ── integer context ──
    _CMP = {"==", "!=", "<", ">", "<=", ">="}
    # Any of these over an integer is integer-valued; only + and - are translated, so the rest
    # reach iexpr and stop the run instead of being abstracted away.
    _ARITH = {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"}
    _ATOMIC = {
        "__atomic_fetch_add": ("+", True),
        "__atomic_add_fetch": ("+", False),
        "__atomic_fetch_sub": ("-", True),
        "__atomic_sub_fetch": ("-", False),
    }

    def _int_name(self, txt: str) -> str | None:
        if txt in self.sp.ints:
            return f"self.{self.sp.ints[txt]}"
        if txt in self.sp.params:
            return f"self.{self.sp.params[txt]}"
        return None

    def _atomic_target(self, n) -> str | None:
        """The state variable an ``__atomic_*(&x, ..)`` call works on, else None."""
        f = n.child_by_field_name("function")
        if f is None or self.p.text(f) not in self._ATOMIC:
            return None
        args = n.child_by_field_name("arguments").named_children
        if not args or args[0].type != "pointer_expression":
            return None
        return self.p.text(args[0].child_by_field_name("argument"))

    def _is_int(self, n) -> bool:
        t = n.type
        if t in ("parenthesized_expression", "cast_expression"):
            inner = (
                n.named_children[0]
                if t == "parenthesized_expression"
                else n.child_by_field_name("value")
            )
            return self._is_int(inner)
        if t == "identifier":
            txt = self.p.text(n)
            return txt in self.sp.ints or txt in self.sp.params or txt in self.int_locals
        if t == "call_expression":
            target = self._atomic_target(n)
            return target is not None and target in self.sp.ints
        if (
            t == "binary_expression"
            and self.p.text(n.child_by_field_name("operator")) in self._ARITH
        ):
            return self._is_int(n.child_by_field_name("left")) or self._is_int(
                n.child_by_field_name("right")
            )
        return False

    def iexpr(self, n) -> tuple[str, set[str]]:
        """Integer-context translation; SystemExit when it can not be exact."""
        t, txt = n.type, self.p.text(n)
        if t == "parenthesized_expression":
            return self.iexpr(n.named_children[0])
        if t == "cast_expression":
            return self.iexpr(n.child_by_field_name("value"))
        if t == "number_literal":
            digits = re.sub(r"[uUlL]+$", "", txt)
            try:
                return str(int(digits, 0)), set()
            except ValueError:
                pass
        if t == "identifier":
            name = self._int_name(txt)
            if name is not None:
                return name, set()
            if txt in self.int_locals:
                return f"\x00{txt}\x00", {txt}
        if t == "binary_expression":
            op = self.p.text(n.child_by_field_name("operator"))
            if op in ("+", "-"):
                (a, ra), (b, rb) = (
                    self.iexpr(n.child_by_field_name("left")),
                    self.iexpr(n.child_by_field_name("right")),
                )
                return f"({a} {op} {b})", ra | rb
        if t == "call_expression":
            target = self._atomic_target(n)
            if target in self.sp.ints:
                op, old = self._ATOMIC[self.p.text(n.child_by_field_name("function"))]
                fld = f"self.{self.sp.ints[target]}"
                args = n.child_by_field_name("arguments").named_children
                amount, reads = self.iexpr(args[1])
                if old:  # returns the value before the update
                    tmp = f"_a{len(self.int_locals)}"
                    self.locals.add(tmp)
                    self.int_locals.add(tmp)
                    self.pre.append(S("assign_local", text=tmp, expr=fld))
                    self.pre.append(
                        S(
                            "assign_field",
                            text=self.sp.ints[target],
                            expr=f"({fld} {op} {amount})",
                            reads=reads,
                        )
                    )
                    return f"\x00{tmp}\x00", {tmp} | reads
                self.pre.append(
                    S(
                        "assign_field",
                        text=self.sp.ints[target],
                        expr=f"({fld} {op} {amount})",
                        reads=reads,
                    )
                )
                return fld, reads
        raise SystemExit(
            f"[!] cannot translate integer expression exactly: {txt!r} (line {n.start_point[0] + 1})"
        )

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
            iname = self._int_name(txt)
            if iname is not None:
                return iname, set()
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
            lhs, rhs = n.child_by_field_name("left"), n.child_by_field_name("right")
            if op in self._CMP and (self._is_int(lhs) or self._is_int(rhs)):
                (a, ra), (b, rb) = self.iexpr(lhs), self.iexpr(rhs)
                return f"({a} {op} {b})", ra | rb
            if op in ("&&", "||"):
                (a, ra), (b, rb) = self.expr(lhs), self.expr(rhs)
                return f"({a} {'and' if op == '&&' else 'or'} {b})", ra | rb
            if op in ("==", "!=") and self.p.text(rhs) in ("0", "NULL"):
                a, ra = self.expr(lhs)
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
            if (
                n.type == "if_statement"
                and in_loop
                and self._is_jump(n.child_by_field_name("consequence"))
                and n.child_by_field_name("alternative") is None
            ):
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
        saved, self.pre = self.pre, []
        out = self._stmt(n, in_loop)
        pre, self.pre = self.pre, saved
        return pre + out

    def _stmt(self, n, in_loop: bool) -> list[S]:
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
                value = d.child_by_field_name("value")
                if self._is_int(value):
                    e, r = self.iexpr(value)
                    self.int_locals.add(name)
                else:
                    e, r = self.expr(value)
                out.append(S("assign_local", text=name, expr=e, reads=r))
            return out
        if t == "expression_statement" and n.named_children:
            return self.expr_stmt(n.named_children[0])
        if t == "if_statement":
            cond, reads = self.expr(n.child_by_field_name("condition"))
            body = self.stmt(n.child_by_field_name("consequence"), in_loop)
            alt = n.child_by_field_name("alternative")
            orelse = self.stmt(alt.named_children[0], in_loop) if alt is not None else []
            return (
                [S("if", expr=cond, reads=reads, body=body, orelse=orelse)]
                if body or orelse
                else []
            )
        if t in ("for_statement", "while_statement", "do_statement"):
            body_node = n.child_by_field_name("body")
            body = self.stmt(body_node, True) if body_node is not None else []
            return [S("if", expr="self._havoc()", body=body)] if body else []
        if t == "return_statement":
            arg = n.named_children[0] if n.named_children else None
            if arg is not None and self._is_int(arg):
                e, r = self.iexpr(arg)
                return [S("return", expr=e, reads=r)]
            return [S("return")]
        return []

    def expr_stmt(self, e) -> list[S]:
        if e.type == "update_expression":
            arg = self.p.text(e.child_by_field_name("argument"))
            if arg in self.sp.ints:
                f = self.sp.ints[arg]
                sym = "+" if "++" in self.p.text(e) else "-"
                return [S("assign_field", text=f, expr=f"(self.{f} {sym} 1)")]
        if (
            e.type == "assignment_expression"
            and self.p.text(e.child_by_field_name("left")) in self.sp.ints
        ):
            lhs = self.p.text(e.child_by_field_name("left"))
            f, op = self.sp.ints[lhs], self.p.text(e.child_by_field_name("operator"))
            val, reads = self.iexpr(e.child_by_field_name("right"))
            if op in ("+=", "-="):
                val = f"(self.{f} {op[0]} {val})"
            elif op != "=":
                raise SystemExit(f"[!] unsupported integer assignment {op!r} to {lhs}")
            return [S("assign_field", text=f, expr=val, reads=reads)]
        if e.type == "assignment_expression":
            lhs = self.p.text(e.child_by_field_name("left"))
            op = self.p.text(e.child_by_field_name("operator"))
            val, reads = (
                self.expr(e.child_by_field_name("right")) if op == "=" else ("self._havoc()", set())
            )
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
            if name in self.sp.effects:
                idx, table = self.sp.effects[name]
                args = e.child_by_field_name("arguments").named_children
                key = " ".join(self.p.text(args[idx]).split())
                if key not in table:
                    raise SystemExit(f"[!] {name}: argument {key!r} is not in the effect table")
                fld, value = table[key]
                return [S("assign_field", text=fld, expr=str(value))]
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
            c
            for c in n.children
            if c.type not in skip
            and c.type not in ("preproc_else", "preproc_elif", "preproc_elifdef")
            and c is not n.child_by_field_name("condition")
            and c is not n.child_by_field_name("name")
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
        text = re.sub(
            r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(int(m.group(1) in self.sp.defines)), text
        )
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
        self.locals, self.int_locals, self.pre = set(), set(), []
        return self.block(self._members(fn.child_by_field_name("body")))

    def split_run(self) -> tuple[list[S], list[S], list[S]]:
        """__afl_guard_run -> (begin, end, land) around ``entry(..)`` and the sigsetjmp else."""
        fn = self.p.functions[self.sp.run_fn][0]
        self.locals = set()
        members = self._flatten(self._members(fn.child_by_field_name("body")))
        pre, i = [], 0
        while i < len(members) and "sigsetjmp" not in self.p.text(members[i]):
            pre.append(members[i])
            i += 1
        setjmp = members[i]
        code = self._decl_name(
            setjmp.children_by_field_name("declarator")[0].child_by_field_name("declarator")
        )
        branch = members[i + 1]
        assert (
            branch.type == "if_statement"
            and self.p.text(branch.child_by_field_name("condition")).replace(" ", "")
            == f"({code}==0)"
        ), "sigsetjmp pattern changed"
        before, after = self._split_at_call(
            self._members(branch.child_by_field_name("consequence"))
        )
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
        return re.sub(
            r"\x00(\w+)\x00",
            lambda m: f"self._{m.group(1)}" if m.group(1) in promoted else m.group(1),
            e,
        )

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
            out.append(f"{ind}return {sub(s.expr)}" if s.expr else f"{ind}return")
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
    return generate_events(c_path, spec) if spec.event_only else _generate_frame(c_path, spec)


def generate_events(c_path: Path, spec: Spec) -> str:
    """Event-only machine: each event runs one translated C function (integer state allowed).

    Glue that is not C: ``enter`` (store ``snap_fn()`` in ``snap``, call begins), ``leave`` (the
    call returns normally with its brackets paired) and, for ``end_events``, the call ending.
    """
    parsed = c_frontend.parse(c_path)
    tr = Translator(parsed, spec)
    fns = {_norm(c): tr.func(c) for c in [spec.snap_fn, *(c for c, _ in spec.events.values())]}
    st = ",\n".join(
        [
            *(f'        "{f}": tla.Kind.BOOL' for f in spec.bools),
            *(f'        "{f}": tla.Kind.INT' for f in spec.int_fields),
        ]
    )
    inv = ",\n".join(f"        {k!r}: {v!r}" for k, v in spec.invariants.items())
    L = [
        f'"""GENERATED by tools/c_to_tla.py from afl_shim.c ({spec.name}): do not edit."""',
        "",
        "from fuzzer_tool.core import tla",
        "",
        "",
        f"@tla.machine(\n    state={{\n{st},\n    }},\n    invariants={{\n{inv},\n    }},\n"
        f"    init=tla.Init.ASSUMED,\n    assume={spec.assume!r},\n)",
        f"class {spec.name}:",
        "    def __init__(self):",
        *[f"        self.{f} = False" for f in spec.bools],
        *[f"        self.{f} = 0" for f in spec.int_fields],
        "",
    ]
    for name, body in fns.items():
        L += [f"    def {name}(self):", *_render(body, "        ", set()), ""]
    L += [
        '    @tla.entry(tla.Phase.CALL, requires="not self._in_call")',
        "    def enter(self):",
        f'        """{spec.snap_fn}() at the entry of a guarded call"""',
        f"        self._snap = self.{_norm(spec.snap_fn)}()",
        "        self._in_call = True",
        "",
        '    @tla.entry(tla.Phase.CALL, requires="self._in_call and self._tdepth == self._snap")',
        "    def leave(self):",
        '        """the guarded call returns normally"""',
        "        self._in_call = False",
        "        self._restored = self._tdepth == self._snap",
        "",
    ]
    for ev, (cfn, req) in spec.events.items():
        dec = (
            f'    @tla.entry(tla.Phase.CALL, requires="{req}")'
            if req
            else "    @tla.entry(tla.Phase.CALL)"
        )
        L += [dec, f"    def {ev}(self):", f'        """{cfn}"""', f"        self.{_norm(cfn)}()"]
        if ev in spec.end_events:
            L += [
                "        self._in_call = False",
                "        self._restored = self._tdepth == self._snap",
            ]
        L.append("")
    src = "\n".join(L)
    _no_dead_code(src)
    return src


def _generate_frame(c_path: Path, spec: Spec = SHIM_GUARD) -> str:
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
        "        try:",
        *_render(end, "            ", promoted),
        "            self._in_entry = False",
        "            self._handed_back = False",
        "        except _Jump:",
        "            # siglongjmp(jb, ..) from the frame's own function: lands in the live frame",
        "            self._land()",
        "",
    ]
    for ev, (cfn, req) in spec.events.items():
        dec = (
            f'    @tla.entry(tla.Phase.CALL, requires="{req}")'
            if req
            else "    @tla.entry(tla.Phase.CALL)"
        )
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
                for a in blk[:-1]:
                    if isinstance(a, ast.Return | ast.Raise):
                        raise SystemExit(f"[!] generated code is unreachable after line {a.lineno}")
        if isinstance(node, ast.Name) and node.id in ("timeout_us", "si"):
            raise SystemExit(f"[!] untranslated C parameter {node.id}")


def load(py: Path, cls: str = "ShimGuardC"):
    import importlib.util

    spec = importlib.util.spec_from_file_location(py.stem, py)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[py.stem] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def run(c_path: Path, out: Path, check: bool, bounds=None, spec: Spec = SHIM_GUARD) -> int:
    import tla_extract

    out.mkdir(parents=True, exist_ok=True)
    py = out / ("shim_wguard_c.py" if spec.event_only else "shim_guard_c.py")
    py.write_text(generate(c_path, spec))
    print(f"[*] {c_path.name} -> {py}")
    model = tla_extract.extract(load(py, spec.name))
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
    ap.add_argument(
        "--out", type=Path, default=None, help="default: ~/fuzzing/formal/tla/shim_<spec>_c"
    )
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--spec",
        choices=sorted(SPECS),
        default="guard",
        help="guard: the guard frame (booleans); wguard: the write-guard brackets (integers)",
    )
    a = ap.parse_args(argv)
    spec = SPECS[a.spec]
    out = a.out or Path.home() / "fuzzing" / "formal" / "tla" / (
        "shim_guard_c" if a.spec == "guard" else "shim_wguard_c"
    )
    bounds = tla_extract_bounds(spec)
    return run(a.c, out, a.check, bounds, spec)


def tla_extract_bounds(spec: Spec):
    """IntMax must cover the deepest nesting MaxCalls events can build."""
    import tla_extract

    return tla_extract.Bounds(max_int=4) if spec.ints else tla_extract.Bounds()


if __name__ == "__main__":
    sys.exit(main())
