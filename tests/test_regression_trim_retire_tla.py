"""TLA+ model of corpus trim / retire / resume, derived from the real ASTs.

``tools/tla_extract.py trim_retire`` interprets ``trim_new_coverage`` ->
``save_to_corpus`` -> ``_put_seed`` -> ``_retire_seed_file`` and ``_prune_files``
over an abstract disk, with a kill before every disk op and a Resume that
reloads the live seeds. TLC checks the explored graph (finding #27).

Controls:

* each invariant fails on a planted bad ``Init`` state (non-vacuity);
* mutated ASTs of the real functions must fail a named invariant, and an
  identity mutation (parse -> unparse -> parse) must not (Hard Rule 46);
* ``TestRealCode`` binds the abstract disk to the real layout.
"""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters.filesystem import (  # noqa: E402
    hash_data,
    load_corpus,
    rehydrate_by_hash,
    save_to_corpus,
)
from fuzzer_tool.services import corpus_manager  # noqa: E402
from fuzzer_tool.services.corpus_manager import CorpusManager  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_TRIM = CorpusManager.trim_new_coverage
_RETIRE = corpus_manager._retire_seed_file


# ── helpers ─────────────────────────────────────────────────────────


def _tlc(tmp: Path, model: tla_extract.Model, spec: str | None = None) -> set[str]:
    """Violated invariant names of *model* (empty: clean)."""
    tmp.mkdir(exist_ok=True)
    (tmp / f"{model.name}.tla").write_text(spec if spec is not None else model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", str(_JAR), "tlc2.TLC", "-deadlock", "-continue",
         "-workers", "1", "-cleanup", "-metadir", str(tmp / "s"),
         "-config", f"{model.name}.cfg", model.name],
        cwd=tmp, capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    assert "Error: Parsing" not in out and "Fatal" not in out, out[-600:]
    return set(re.findall(r"Invariant (\w+) is violated", out))


def _with_bad_init(model: tla_extract.Model, bad: str) -> str:
    """Append *bad* to the model's Init set."""
    line = re.search(r"^Init == w \\in \{.*\}$", model.tla, re.M)
    assert line is not None
    names = re.findall(r"S\d+", line.group(0))
    new = f"BAD == {bad}\n\nInit == w \\in {{{', '.join(names + ['BAD'])}}}"
    return model.tla.replace(line.group(0), new, 1)


def _fn_node(fn) -> ast.FunctionDef:
    return ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]


def _violations_with(monkeypatch, fn, transform) -> set[str]:
    """Invariants the explored graph breaks once *fn*'s AST is *transform*ed."""
    node = transform(_fn_node(fn))
    ast.fix_missing_locations(node)
    monkeypatch.setitem(tla_extract._AST_CACHE, fn.__qualname__, node)
    seen, _ = tla_extract.explore_trim()
    return {name for name, _ in tla_extract._check_trim(seen)}


def _is_call(stmt: ast.stmt, name: str) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == name
    )


class _Body(ast.NodeTransformer):
    """Rewrite every statement list with *edit*."""

    def __init__(self, edit):
        self.edit = edit

    def generic_visit(self, node):
        super().generic_visit(node)
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                setattr(node, attr, self.edit(stmts))
        return node


def _drop(*names):
    return _Body(lambda ss: [s for s in ss if not any(_is_call(s, n) for n in names)]).visit


def _retire_first(stmts):
    """Move the retire call above the save call (the unsafe order)."""
    i = next((k for k, s in enumerate(stmts) if _is_call(s, "_save_to_corpus")), None)
    j = next((k for k, s in enumerate(stmts) if _is_call(s, "_retire_seed_file")), None)
    if i is None or j is None:
        return stmts
    out = list(stmts)
    out[i], out[j] = out[j], out[i]
    return out


def _unlink_not_move(stmts):
    """``shutil.move(full, pruned)`` -> ``full.unlink()``: unlink, not retire."""
    out = []
    for s in stmts:
        if _is_call(s, "shutil.move") and ast.unparse(s.value.args[0]) == "str(full)":
            s = ast.parse("full.unlink()").body[0]
        out.append(s)
    return out


def _forget_orig(stmts):
    """Drop the original's hash from the seen set right after the retire."""
    out = []
    for s in stmts:
        out.append(s)
        if _is_call(s, "_retire_seed_file"):
            out.append(ast.parse("f.seen_hashes.discard(hash_data(data))").body[0])
    return out


def _identity(node):
    return ast.parse(ast.unparse(node)).body[0]


# ── model ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def trim_model() -> tla_extract.Model:
    return tla_extract._build_trim_retire()


def test_registered_as_py_machine():
    assert tla_extract.PY_MACHINES["trim_retire"] is tla_extract._build_trim_retire


def test_explored_graph_is_clean_and_reaches_every_phase():
    seen, edges = tla_extract.explore_trim()
    assert tla_extract._check_trim(seen) == []
    states = list(seen.values())
    orig, trim = tla_extract._ORIG_LIVE, tla_extract._TRIM_LIVE
    # Kill between the trimmed write and the retire: both live on disk.
    assert any(not s["alive"] and {orig, trim} <= s["disk"] for s in states)
    # Completed trim: trimmed live, original under pruned/.
    assert any(
        s["alive"] and trim in s["disk"] and tla_extract._ORIG_PRUNED in s["disk"] for s in states
    )
    assert all(edges[k] for k in seen), "every state has a successor (Crash/Resume)"


def test_exploration_is_deterministic():
    """Control: the oracle against itself."""
    a = tla_extract.explore_trim()
    b = tla_extract.explore_trim()
    assert a == b


@needs_tlc
def test_trim_invariants_hold(tmp_path, trim_model):
    assert _tlc(tmp_path, trim_model) == set()


def _lost_seed():
    s = tla_extract._empty_trim()
    s["disk"] = frozenset({tla_extract._ORIG_PRUNED})
    return tla_extract._trim_literal(s)


def _unrecoverable():
    s = tla_extract._empty_trim()
    s["disk"] = frozenset({tla_extract._TRIM_LIVE})
    return tla_extract._trim_literal(s)


def _forgotten():
    s = tla_extract._empty_trim()
    s["hist"] = frozenset({tla_extract._ORIG, tla_extract._TRIM_H})
    s["seen"] = frozenset({tla_extract._TRIM_H})
    return tla_extract._trim_literal(s)


_MUTANTS = {
    "NoLostSeed": _lost_seed,
    "OrigRecoverable": _unrecoverable,
    "SeenKept": _forgotten,
}


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_MUTANTS))
def test_mutant_fails_its_invariant(tmp_path, trim_model, invariant):
    spec = _with_bad_init(trim_model, _MUTANTS[invariant]())
    assert invariant in _tlc(tmp_path, trim_model, spec)


# ── AST mutations of the real code ──────────────────────────────────


def test_identity_mutation_is_clean(monkeypatch):
    """Control: the mutation harness alone reports nothing."""
    assert _violations_with(monkeypatch, _TRIM, _identity) == set()
    assert _violations_with(monkeypatch, _RETIRE, _identity) == set()


def test_regression_memory_only_trim_loses_seed(monkeypatch):
    """Finding #27: no save, no retire -> the next minimize prunes the original."""
    got = _violations_with(monkeypatch, _TRIM, _drop("_save_to_corpus", "_retire_seed_file"))
    assert "NoLostSeed" in got


def test_retire_before_save_loses_seed_on_kill(monkeypatch):
    got = _violations_with(monkeypatch, _TRIM, _Body(_retire_first).visit)
    assert "NoLostSeed" in got
    assert "OrigRecoverable" not in got


def test_unlink_instead_of_retire_is_unrecoverable(monkeypatch):
    got = _violations_with(monkeypatch, _RETIRE, _Body(_unlink_not_move).visit)
    assert got == {"OrigRecoverable"}


def test_forgetting_orig_hash_breaks_seen(monkeypatch):
    got = _violations_with(monkeypatch, _TRIM, _Body(_forget_orig).visit)
    assert got == {"SeenKept"}


# ── real code replay ────────────────────────────────────────────────


class _Edges:
    def get_seed_edge_count(self, key):
        return 1


def _real_cm(corpus_dir: Path, seed: bytes, trimmed: bytes) -> CorpusManager:
    f = tla_extract._TrimFz(corpus_dir, [seed], {hash_data(seed)})
    f._edge_tracker = _Edges()
    cm = CorpusManager(f)
    cm._edge_snapshot = lambda: {1}
    cm._stable_base = lambda d, e: (e, frozenset())
    cm._trim_strategy = lambda: lambda d, e: (trimmed, None)
    return cm


def _disk(root: Path) -> frozenset[str]:
    """Real files as the model's ``c/...`` paths."""
    return frozenset("c/" + p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _abstract(path: str, h_of: dict[str, str]) -> str:
    parts = path.split("/")
    real = parts[-1][3:]
    parts[-1] = "id_" + h_of[real]
    parts[-2] = h_of[real][:2]
    return "/".join(parts)


def test_real_trim_matches_model_disk(tmp_path):
    root = tmp_path / "c"
    orig, trimmed = tla_extract._ORIG_BYTES, tla_extract._TRIM_BYTES
    save_to_corpus(orig, root, set())
    cm = _real_cm(root, orig, trimmed)
    cm.trim_new_coverage(orig, orig)

    h_of = {hash_data(orig): tla_extract._ORIG, hash_data(trimmed): tla_extract._TRIM_H}
    got = frozenset(_abstract(p, h_of) for p in _disk(root))
    model = tla_extract._run_trim(tla_extract._empty_trim(), -1)
    assert got == model["disk"]
    assert {hash_data(orig), hash_data(trimmed)} <= cm.f.seen_hashes


def test_real_resume_matches_model_live_set(tmp_path):
    """The model's Resume (``_live``) is what load_corpus returns."""
    root = tmp_path / "c"
    orig, trimmed = tla_extract._ORIG_BYTES, tla_extract._TRIM_BYTES
    save_to_corpus(orig, root, set())
    _real_cm(root, orig, trimmed).trim_new_coverage(orig, orig)

    corpus, seen, _ = load_corpus(root, add_default=False)
    h_of = {hash_data(orig): tla_extract._ORIG, hash_data(trimmed): tla_extract._TRIM_H}
    model = tla_extract._run_trim(tla_extract._empty_trim(), -1)
    assert {h_of[h] for h in seen} == set(tla_extract._live(model["disk"]))
    assert corpus == [trimmed]
    assert rehydrate_by_hash(hash_data(orig), root) == orig


def test_real_live_seed_files_matches_primitive(tmp_path):
    root = tmp_path / "c"
    for sub in ("ab", "pruned/ab", "irreplaceable/ab", "crashing/ab", "timeouts/ab"):
        d = root / "seeds" / sub
        d.mkdir(parents=True)
        (d / "id_x").write_bytes(b"x")
    real = {
        "c/" + p.relative_to(root).as_posix()
        for p in corpus_manager._live_seed_files(root / "seeds")
    }
    model = {p.full for p in tla_extract._live_files(_disk(root), "c/seeds")}
    assert real == model == {"c/seeds/ab/id_x"}
