"""TLA+ model of RandPool's cursor/refill protocol, explored from the real class.

``tools/tla_extract.py rand_pool`` drives the real ``RandPool`` at a 4-word pool
(``tools/tla_rand_pool.py``) with a generator shim that tags every word with its
batch, seed lineage and gate verdict, then emits the reached graph for TLC.

Controls:

* each invariant fails on a planted bad ``Init`` state (non-vacuity);
* mutated ASTs of the real methods fail a named invariant, and an identity
  mutation (parse -> unparse -> parse) does not (Hard Rule 46);
* dropping any one lock fails an invariant under a single preemption;
* the token shim leaves control flow unchanged: a real-numpy replay walks the
  same abstract cursor states.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_rand_pool as trp  # noqa: E402

from fuzzer_tool.core import rand_pool  # noqa: E402
from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


# ── helpers ─────────────────────────────────────────────────────────


def _tlc(tmp: Path, model: tla_extract.Model, spec: str | None = None) -> set[str]:
    """Violated invariant names of *model* (empty: clean)."""
    tmp.mkdir(exist_ok=True)
    (tmp / f"{model.name}.tla").write_text(spec if spec is not None else model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    res = tla_extract.run_spec(tmp, model.name, _JAR)
    assert res.completed, res.violations
    return set(res.violations)


def _with_bad_init(model: tla_extract.Model, bad: str) -> str:
    """Append *bad* to the model's Init set."""
    line = re.search(r"^Init == w \\in \{.*\}$", model.tla, re.M)
    assert line is not None
    names = re.findall(r"S\d+", line.group(0))
    new = f"BAD == {bad}\n\nInit == w \\in {{{', '.join(names + ['BAD'])}}}"
    return model.tla.replace(line.group(0), new, 1)


def _violations_with(monkeypatch, name: str, transform) -> set[str]:
    """Invariants the explored graph breaks once ``RandPool.<name>`` is *transform*ed."""
    src = textwrap.dedent(inspect.getsource(getattr(RandPool, name)))
    node = transform(ast.parse(src).body[0])
    mod = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns: dict = {}
    exec(compile(mod, rand_pool.__file__, "exec"), rand_pool.__dict__, ns)  # noqa: S102
    monkeypatch.setattr(RandPool, name, ns[name])
    seen, _ = trp.explore()
    return {inv for inv, _ in trp.check(seen)}


class _Body(ast.NodeTransformer):
    """Rewrite every statement list with *edit*."""

    def __init__(self, edit):
        self.edit = edit

    def generic_visit(self, node):
        super().generic_visit(node)
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                setattr(node, attr, self.edit(stmts) or [ast.Pass()])
        return node


def _drop(text: str):
    """Drop every statement whose source is *text*."""
    return _Body(lambda ss: [s for s in ss if ast.unparse(s) != text]).visit


def _drop_loops(stmts):
    return [s for s in stmts if not isinstance(s, ast.While)]


def _replace(old: str, new: str):
    edit = lambda ss: [ast.parse(new).body[0] if ast.unparse(s) == old else s for s in ss]  # noqa: E731
    return _Body(edit).visit


def _identity(node):
    return ast.parse(ast.unparse(node)).body[0]


# ── model ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def pool_model() -> tla_extract.Model:
    return tla_extract._build_rand_pool()


def test_registered_as_py_machine():
    assert tla_extract.PY_MACHINES["rand_pool"] is tla_extract._build_rand_pool


def test_harness_restores_module():
    """The exploration patches nothing past its own extent."""
    before = (rand_pool._POOL_ENTRIES, rand_pool.np, rand_pool.threading, rand_pool._THREAD_CHECK)
    trp.explore()
    after = (rand_pool._POOL_ENTRIES, rand_pool.np, rand_pool.threading, rand_pool._THREAD_CHECK)
    assert after == before


def test_explored_graph_is_clean_and_reaches_every_phase():
    seen, edges = trp.explore()
    assert trp.check(seen) == []
    states = list(seen.values())
    # idx = 0 never shows between calls: every refill is followed by a draw.
    assert {s["idx"] for s in states} == set(range(1, trp.N + 1))
    assert any(not s["filled"] and s["idx"] == trp.N for s in states), "reseed / starvation"
    assert {s["owner"] for s in states} >= {"none", "t1", "t2"}
    assert any(s["used"] == frozenset(range(trp.N)) for s in states), "batch fully drained"
    assert all(edges[k] for k in seen), "every state has a successor"
    assert {s["safe"] for s in states} == {True, False}
    assert {s["owner"] for s in states if s["safe"]} == {"none"}, "a shared pool has no owner"


def test_exploration_is_deterministic():
    """Control: the oracle against itself."""
    assert trp.explore() == trp.explore()


def test_starvation_and_foreign_refill_raise():
    """Both expected RuntimeErrors are reached, so the gate and owner paths are live."""
    assert trp.raised_kinds() >= {"starvation", "thread"}


@needs_tlc
def test_rand_pool_invariants_hold(tmp_path, pool_model):
    assert _tlc(tmp_path, pool_model) == set()


def _bad(**fields) -> str:
    s = trp.initial()
    s.update(fields)
    return trp.literal(s)


_MUTANTS = {
    "CursorBound": lambda: _bad(idx=trp.N + 1),
    "UsedBehindCursor": lambda: _bad(idx=1, filled=True, fresh=True, used=frozenset({2})),
    "EmptyRefills": lambda: _bad(idx=0),
    "FreshBatch": lambda: _bad(filled=True, fresh=False),
    "NoStaleDraw": lambda: _bad(stale=True),
    "NoReuse": lambda: _bad(reused=True),
    "NoGateBypass": lambda: _bad(bypass=True),
    "ReaderContract": lambda: _bad(lie=True),
    "MirrorSync": lambda: _bad(desync=True),
    "OwnerRefills": lambda: _bad(foreign=True),
    "NoUncaught": lambda: _bad(crash=True),
    "NoClone": lambda: _bad(clone=True),
    "SharedServes": lambda: _bad(refused=True),
}


def test_every_invariant_has_a_mutant():
    assert set(_MUTANTS) == set(trp.INVARIANTS)


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_MUTANTS))
def test_mutant_fails_its_invariant(tmp_path, pool_model, invariant):
    spec = _with_bad_init(pool_model, _MUTANTS[invariant]())
    assert invariant in _tlc(tmp_path, pool_model, spec)


# ── AST mutations of the real code ──────────────────────────────────


@pytest.mark.parametrize("name", ["reseed", "inject_entropy", "randbytes", "_refill"])
def test_identity_mutation_is_clean(monkeypatch, name):
    """Control: the mutation harness alone reports nothing."""
    assert _violations_with(monkeypatch, name, _identity) == set()


@pytest.mark.parametrize("name", ["_reseed_locked", "_inject_locked", "__deepcopy__", "_draw"])
def test_identity_locked_bodies_clean(monkeypatch, name):
    """Control for the lock and preemption mutants."""
    assert _violations_with(monkeypatch, name, _identity) == set()


def test_reseed_keeping_cursor_serves_old_stream(monkeypatch):
    got = _violations_with(monkeypatch, "_reseed_locked", _drop("self._idx = _POOL_ENTRIES"))
    assert "NoStaleDraw" in got


def test_reseed_keeping_mirror_lies_to_readers(monkeypatch):
    got = _violations_with(monkeypatch, "_reseed_locked", _drop("self._pool_l = []"))
    assert {"ReaderContract", "FreshBatch"} <= got


def test_inject_keeping_cursor_serves_old_stream(monkeypatch):
    got = _violations_with(monkeypatch, "_inject_locked", _drop("self._idx = _POOL_ENTRIES"))
    assert "NoStaleDraw" in got


def test_regression_randbytes_rewind_replays_batch(monkeypatch):
    """The fixed randbytes bug: rewinding to 0 after a spent pool replayed it."""
    # The rewind statement lives in _randbytes_locked since the shared-pool
    # lock refactor (PR #567 review); the mutant is the same statement.
    fix = _replace("self._idx = _POOL_ENTRIES", "self._idx = 0")
    got = _violations_with(monkeypatch, "_randbytes_locked", fix)
    assert "NoReuse" in got


def test_refill_without_gate_serves_starved_batch(monkeypatch):
    got = _violations_with(monkeypatch, "_refill", _Body(_drop_loops).visit)
    assert got == {"NoGateBypass"}


def test_refill_without_word_mirror_crashes(monkeypatch):
    """No _pool_l copy: the first scalar draw indexes an empty mirror."""
    got = _violations_with(monkeypatch, "_refill", _drop("self._pool_l = self._pool.tolist()"))
    assert {"NoUncaught", "EmptyRefills"} <= got


def test_refill_without_byte_mirror_desyncs(monkeypatch):
    got = _violations_with(monkeypatch, "_refill", _drop("self._m256_l = self._m256.tolist()"))
    assert "MirrorSync" in got


def test_refill_without_owner_check_lets_threads_refill(monkeypatch):
    got = _violations_with(monkeypatch, "_refill", _drop("self._check_owner()"))
    assert got == {"OwnerRefills"}


def test_starved_retry_keeping_mirror_lies_to_readers(monkeypatch):
    got = _violations_with(monkeypatch, "_refill", _drop("self._pool_l = []"))
    assert "ReaderContract" in got


# ── preemption: one mutant per lock ─────────────────────────────────


def _unlocked(node):
    """Inline every ``with lock:`` body: the call runs unguarded."""

    def edit(stmts):
        return [t for s in stmts for t in (s.body if isinstance(s, ast.With) else [s])]

    return _Body(edit).visit(node)


@pytest.mark.parametrize(
    ("name", "invariant"),
    [
        ("reseed", "NoUncaught"),  # the 2026-12-21 bug: IndexError on the cleared mirror
        ("inject_entropy", "NoUncaught"),
        ("__deepcopy__", "NoClone"),  # torn copy
        ("_draw", "NoReuse"),
        ("_take", "NoReuse"),
        ("randbytes", "NoReuse"),
    ],
)
def test_regression_unlocked_call_races(monkeypatch, name, invariant):
    assert invariant in _violations_with(monkeypatch, name, _unlocked)


def test_regression_owner_check_refuses_shared_pool(monkeypatch):
    """The 2026-12-21 bug: ``python -X dev`` broke the pool built for sharing."""
    old = "if _THREAD_CHECK and self._shared_lock is None:\n    self._check_owner()"
    fix = _replace(old, "if _THREAD_CHECK:\n    self._check_owner()")
    assert "SharedServes" in _violations_with(monkeypatch, "_refill", fix)


def test_nested_lock_is_a_deadlock(monkeypatch):
    """Adversarial: a locked body calling a public method hangs a real Lock."""
    fix = _replace("self._pool_l = []", "self.reseed(seed)")
    assert "NoUncaught" in _violations_with(monkeypatch, "_reseed_locked", fix)


def test_races_block_and_overtake(monkeypatch):
    """Control: rivals both hit held locks and run between sections."""
    outcomes = set()
    next_at = trp._Race.next_at

    def spy(race):
        outcomes.add(race.blocked)
        return next_at(race)

    monkeypatch.setattr(trp._Race, "next_at", spy)
    trp.explore()
    assert outcomes == {True, False}


# ── real code replay ────────────────────────────────────────────────


def test_shim_preserves_control_flow():
    """Real numpy at N words walks the same cursor states as the token shim."""
    assert trp.replay(trp.FIXED_OPS, real=True) == trp.replay(trp.FIXED_OPS, real=False)


def test_replay_is_not_vacuous():
    """Adversarial: the replay oracle sees a cursor move and a refill."""
    states = trp.replay(trp.OPS, real=True)
    assert len({s[0] for s in states}) >= 3
    assert any(s[1] for s in states) and any(not s[1] for s in states)
