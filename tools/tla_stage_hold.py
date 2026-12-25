"""Explicit-state TLA+ model of ``--stage-execs``: SeedStage + StageHold.

Runs the real ``SeedStage``, ``StageHold`` and ``OperatorEngine._prefetch_dict``
(``tla_extract.py stage_hold``). One step is one exec, as in the main loop::

    environment ─► resume() or begin(seed, score) ─► ops(seed) ─► draw ─► consume
    none / evict / other input / dictionary shrinks, grows, is replaced

Every environment event is tried at every state, up to closure. Bounds are
shrunk so every path stays live: K = 3, two seeds, two draw rounds, and each
exec uses its whole index budget.

Not modeled: gate staleness inside a stage (by design, at most K - 1 execs),
the op-list contents, ``--dict-thompson`` (never holds draws).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from types import SimpleNamespace

from fuzzer_tool.services import operators as _ops
from fuzzer_tool.services.seed_stage import PERF_NEUTRAL, SeedStage, StageHold

K = 3
_ROUNDS = 2  # shrunk _DICT_DRAW_ROUNDS
_NEED = 64  # _prefetch_dict's floor: indices one round may use
_SEEDS = {"A": b"seed-a", "B": b"seed-b"}
_OTHER = b"other"
_SMALL, _LARGE = 1, 3  # dictionary sizes


class _Env(Enum):
    """What happens between two execs."""

    NONE = "none"
    EVICT = "evict"
    OTHER = "other"
    SHRINK = "shrink"
    GROW = "grow"
    REPLACE = "replace"


# (seed, score) the picker would return if this exec needs a pick.
_PICKS = (("A", PERF_NEUTRAL), ("B", PERF_NEUTRAL), ("A", 0.0))
_STEPS = tuple((env, pick) for env in _Env for pick in range(len(_PICKS)))


class _TopRng:
    """Always the largest index: the first to dangle when the dictionary shrinks."""

    def randint_list(self, _lo: int, hi: int, n: int) -> list[int]:
        return [hi] * n


class _World:
    """The real objects plus ghost variables."""

    def __init__(self) -> None:
        self.stage = SeedStage(K)
        self.hold = StageHold(self.stage)
        self.f = SimpleNamespace(_dict_scratch=[], _dict_scratch_idx=0)
        self.pool: list[bytes] = [b"t"] * _LARGE
        self.serial = 0  # ghost: stages begun
        self.age = 0  # execs of this stage before the current one
        self.fresh = False
        self.builds = 0  # op-list builds for the stage's seed in this stage
        self.interloper = False
        self.flags = dict.fromkeys(_FLAGS, False)

    def step(self, env: _Env, pick: int) -> None:
        self._disturb(env)
        live = {} if env is _Env.EVICT else dict.fromkeys(_SEEDS.values())
        seed = self.stage.resume(live)
        self.fresh = seed is None
        if seed is None:
            name, score = _PICKS[pick]
            seed = _SEEDS[name]
            self.stage.begin(seed, score)
            self.serial += 1
            self.age = self.builds = 0
            self.interloper = False
        else:
            self.age += 1

        if env is _Env.OTHER:
            self._ops(_OTHER)
            self.interloper = True
        self._ops(seed)
        self._draw()

    def _disturb(self, env: _Env) -> None:
        if env is _Env.SHRINK:
            del self.pool[_SMALL:]
        if env is _Env.GROW:
            self.pool.extend([b"t"] * (_LARGE - len(self.pool)))
        if env is _Env.REPLACE:
            self.pool = [b"t"] * _SMALL

    def _ops(self, data: bytes) -> None:
        """Ask for the op list; the list names the stage and input it was built for."""
        want = [str(self.serial), data.decode()]

        def build() -> list[str]:
            if data != _OTHER:
                self.builds += 1
            return want

        self.flags["stale"] |= self.hold.ops(data, build) != want
        self.flags["rebuilt"] |= self.builds > 1 and not self.interloper

    def _draw(self) -> None:
        """One round's draw, then the round uses its whole budget."""
        f = self.f
        ctx = SimpleNamespace(dictionary=self.pool, _rng=_TopRng())
        engine = SimpleNamespace(f=f, ctx=ctx, _stage_hold=self.hold)
        _ops.OperatorEngine._prefetch_dict(engine, 1)

        used = f._dict_scratch[f._dict_scratch_idx : f._dict_scratch_idx + _NEED]
        self.flags["short"] |= len(used) < _NEED
        self.flags["dangling"] |= max(used, default=0) >= len(self.pool)
        f._dict_scratch_idx += _NEED

    def state(self) -> dict:
        f = self.f
        seed = next((n for n, d in _SEEDS.items() if d == self.stage._seed), "none")
        return dict(
            seed=seed,
            left=self.stage._left,
            age=self.age,
            fresh=self.fresh,
            pool=len(self.pool),
            drawn=(len(f._dict_scratch) - f._dict_scratch_idx) // _NEED,
            top=max(f._dict_scratch, default=0),
            same_pool=self.hold._pool is self.pool,
            interloper=self.interloper,
            **self.flags,
        )


_FLAGS = ("stale", "rebuilt", "dangling", "short")


@contextmanager
def _patched() -> Iterator[None]:
    saved = _ops._DICT_DRAW_ROUNDS
    _ops._DICT_DRAW_ROUNDS = _ROUNDS
    try:
        yield
    finally:
        _ops._DICT_DRAW_ROUNDS = saved


def _replay(path: tuple) -> _World:
    world = _World()
    for env, pick in path:
        world.step(env, pick)
    return world


def _key(s: dict) -> tuple:
    return tuple(s.items())


def explore(cap: int = 5000) -> tuple[dict, dict, tuple]:
    """Reached abstract states, edges and the initial key, breadth first."""
    init = _World().state()
    seen: dict[tuple, dict] = {_key(init): init}
    edges: dict[tuple, set] = {}
    todo: list[tuple[tuple, tuple]] = [(_key(init), ())]
    with _patched():
        for key, path in todo:  # grows while walked: a FIFO queue
            edges[key] = set()
            for step in _STEPS:
                s = _replay((*path, step)).state()
                k = _key(s)
                edges[key].add(k)
                if k in seen:
                    continue
                seen[k] = s
                todo.append((k, (*path, step)))
            if len(seen) > cap:
                raise RuntimeError(f"state explosion > {cap}")
    return seen, edges, _key(init)


# ── invariants and emission ─────────────────────────────────────────

_INV: dict[str, tuple[str, str, object]] = {
    "OpsOfStage": (
        "the op list served was built in this stage, for this input",
        "~w.stale",
        lambda s: not s["stale"],
    ),
    "BuildOnce": (
        "one build per stage unless another input came between",
        "~w.rebuilt",
        lambda s: not s["rebuilt"],
    ),
    "DrawsFit": (
        "no index points past the current dictionary",
        "~w.dangling",
        lambda s: not s["dangling"],
    ),
    "DrawsEnough": ("every round has its index budget", "~w.short", lambda s: not s["short"]),
    "StageBounded": (
        "a stage serves at most K execs",
        "w.age + w.left < K",
        lambda s: s["age"] + s["left"] < K,
    ),
}
INVARIANTS = tuple(_INV)
PROPERTIES = ("Repicks",)


def check(seen: dict) -> list[tuple[str, tuple]]:
    """(invariant, state key) for every violation, in Python."""
    return [(n, k) for k, s in seen.items() for n, (_, _, ok) in _INV.items() if not ok(s)]


def _value(v: object) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    return f'"{v}"' if isinstance(v, str) else str(v)


def _literal(s: dict) -> str:
    return "[" + ", ".join(f"{k} |-> {_value(v)}" for k, v in s.items()) + "]"


def emit(seen: dict, edges: dict, init: tuple) -> tuple[str, str, list[str], list[str], list[str]]:
    """Explicit-state module with ``Spec`` (weak fairness) for ``Repicks``."""
    idx = {k: i for i, k in enumerate(seen)}
    out = [
        "---- MODULE StageHold ----",
        "EXTENDS Naturals",
        "",
        "CONSTANTS MaxProcs, MaxCalls, MaxQueue, IntMax",
        "",
        "VARIABLES w",
        "",
        f"K == {K}",
        "",
    ]
    for name, (doc, expr, _) in _INV.items():
        out += [f"\\* {doc}.", f"{name} == {expr}"]
    out += ["\\* no stage lasts forever: a pick always comes again.", "Repicks == []<>w.fresh", ""]
    out += [f"S{i} == {_literal(s)}" for i, s in enumerate(seen.values())]
    out += ["", f"Init == w = S{idx[init]}", "", "Next =="]
    out += [
        f"  \\/ /\\ w = S{idx[k]} /\\ w' = S{t}"
        for k in seen
        for t in sorted(idx[e] for e in edges[k])
    ]
    out += ["", "Spec == Init /\\ [][Next]_w /\\ WF_w(Next)", "", "===="]
    return "StageHold", "\n".join(out) + "\n", list(INVARIANTS), [], list(PROPERTIES)
