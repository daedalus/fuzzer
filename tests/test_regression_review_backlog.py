"""Regressions for Sourcery review findings left open on merged PRs (#6-#340)."""

from __future__ import annotations

import random
from unittest.mock import MagicMock

import pytest

from fuzzer_tool.core.edge_tracker import MinHashLSH
from fuzzer_tool.core.ga import GALifecycle
from fuzzer_tool.core.grammar import Grammar, SubtreePopulation, TreeMutator
from fuzzer_tool.core.hashing import key16
from fuzzer_tool.core.qea import QEALifecycle
from fuzzer_tool.services.operators import OperatorEngine
from fuzzer_tool.services.te_position import get_te_weighted_position

from .support.operator_env import make_minimal_fuzzer
from .support.scripted_rng import ScriptedRng


# -- #7: a stale top-weight position must not hide valid ones ------------------
def test_regression_te_stale_top():
    byte_edges = {100: {1: 50}, 3: {1: 5}, 7: {2: 9}}
    assert get_te_weighted_position(byte_edges, input_length=10) == 7
    assert get_te_weighted_position({100: {1: 1}}, input_length=10) is None
    assert get_te_weighted_position(byte_edges, input_length=200) == 100  # control


# -- #143: band size 0 is a config error, not a ValueError deep in add() -------
def test_regression_lsh_bands():
    with pytest.raises(ValueError, match="num_perm"):
        MinHashLSH(num_perm=4, num_bands=8)
    MinHashLSH(num_perm=8, num_bands=8)  # control: one value per band


# -- #142: returned site snapshots are read-only -------------------------------
def test_regression_site_snap_ro(tmp_path):
    from fuzzer_tool.core.cmplog import CmplogCollector

    c = CmplogCollector(site_counts=True, workdir=str(tmp_path))
    c.last_site_fired = {("cb", 1): 2}
    c.last_site_asserted = {("cb", 1): 1}
    for snap in (c.last_site_fired, c.last_site_asserted):
        with pytest.raises(TypeError):
            snap[("cb", 1)] = 99
    assert c.last_site_fired == {("cb", 1): 2}
    assert c.last_site_asserted == {("cb", 1): 1}


# -- #340: promotion re-keys the individual ------------------------------------
def _tracker():
    et = MagicMock()
    et.cumulative_edges = set(range(8))
    et.seed_edges = {}
    et.compute_wasserstein_weight.return_value = 1.0
    return et


def test_regression_qea_seed_key():
    qea = QEALifecycle(pop_size=4, generation_size=10_000)
    et = _tracker()
    qea.initialize([b"aaaa", b"bbbb", b"cccc", b"dddd"], et)
    qea.pick_seed()
    parent = qea._last_parent
    qea.on_fuzz_result(b"x", True, parent.edge_count + 1, et)
    assert parent.seed_key == key16(parent.best_collapsed)


def _real_tracker(corpus, counts):
    et = MagicMock()
    et.seed_edges = {key16(d): set(range(n)) for d, n in zip(corpus, counts, strict=True)}
    et.cumulative_edges = set(range(max(counts)))
    et.compute_wasserstein_weight.return_value = 1.0
    return et


@pytest.mark.parametrize("cls", [GALifecycle, QEALifecycle])
def test_regression_resume_score(cls):
    corpus = [b"aaaa", b"bbbb", b"cccc"]
    life = cls(pop_size=3, generation_size=10_000)
    life.initialize(corpus, _real_tracker(corpus, [1, 1, 1]))
    saved = life.to_dict()

    resumed = cls(pop_size=3, generation_size=10_000)
    resumed.from_dict(saved)
    tracker = _real_tracker(corpus, [2, 5, 7])  # coverage moved on since the save
    resumed.rescore(tracker)
    got = sorted(i.edge_count for i in resumed.population)
    assert got == [2, 5, 7]


# -- #6: subtree donors follow the live corpus ----------------------------------
def _json_engine(corpus):
    g = Grammar()
    g.parse('root = {"key":"value"}')
    f = make_minimal_fuzzer(seed=0x5EED)
    f.grammar = g
    f.corpus = corpus
    return OperatorEngine(f)


def _donor_bytes(pop: SubtreePopulation) -> set[bytes]:
    return {n.serialize() for pool in pop._pools.values() for n in pool}


def test_regression_subtree_swap():
    corpus = [b'{"a":"OLD_ONE"}', b'{"b":"OLD_TWO"}']
    engine = _json_engine(corpus)
    buf = bytearray(b'{"key":"value"}')
    engine._op_grammar_tree_mutate(buf, 0, bytes(buf))
    assert any(b"OLD_ONE" in d for d in _donor_bytes(engine._subtree_population))  # control

    corpus[:] = [b'{"a":"NEW_ONE"}', b'{"b":"NEW_TWO"}']  # same length, new entries
    engine._op_grammar_tree_mutate(buf, 0, bytes(buf))
    donors = _donor_bytes(engine._subtree_population)
    assert any(b"NEW_ONE" in d for d in donors)
    assert not any(b"OLD_" in d for d in donors)


def test_regression_subtree_drop():
    corpus = [b'{"a":"KEEP"}', b'{"b":"GONE"}']
    engine = _json_engine(corpus)
    buf = bytearray(b'{"key":"value"}')
    engine._op_grammar_tree_mutate(buf, 0, bytes(buf))
    del corpus[1]
    engine._op_grammar_tree_mutate(buf, 0, bytes(buf))
    assert not any(b"GONE" in d for d in _donor_bytes(engine._subtree_population))


def test_regression_splice_donor():
    g = Grammar()
    g.parse('root = {"key":"value"}')
    tm = TreeMutator(g)
    tree = tm.parse(b'{"key":"value"}')
    pop = SubtreePopulation()
    pop.add(tm.parse(b'{"key":"value"}'), rng=random.Random(3))  # the input's own entry
    tm._rng = ScriptedRng(randints=[0] * 32)
    tm._tree_swap = lambda t, n: b"SWAPPED"  # the productive fallback
    assert tm._tree_splice(tm._clone_tree(tree), 4096, pop) == b"SWAPPED"


# -- #450: every distinct UBSAN site in one input gets a crash record ----------
_UBSAN_TWO = (
    "a.c:10:5: runtime error: signed integer overflow: 2147483647 + 1\n"
    "    #0 0x401111 in add_one a.c:10\n"
    "b.c:20:7: runtime error: shift exponent 40 is too large for 32-bit type 'int'\n"
    "    #0 0x402222 in shift b.c:20\n"
)


def test_regression_ubsan_sites(tmp_path, monkeypatch):
    from fuzzer_tool.services.corpus_manager import CorpusManager
    from tests.test_regression_crash_triage_cost import _Fuzzer

    f = _Fuzzer(tmp_path)
    cm = CorpusManager(f)
    monkeypatch.setattr(cm, "_novel_crash_meta", lambda *a, **k: None)
    assert cm.save_crash(b"input", 0, _UBSAN_TWO)
    assert len(f.crash_sigs) == 2
    assert {p.suffix for p in f.crashes_dir.iterdir()} >= {".bin"}

    # control: the same input again adds nothing
    before = dict(f.crash_sigs)
    cm.save_crash(b"input", 0, _UBSAN_TWO)
    assert f.crash_sigs.keys() == before.keys()


def test_single_ubsan_site(tmp_path, monkeypatch):
    from fuzzer_tool.services.corpus_manager import CorpusManager
    from tests.test_regression_crash_triage_cost import _Fuzzer

    f = _Fuzzer(tmp_path)
    cm = CorpusManager(f)
    monkeypatch.setattr(cm, "_novel_crash_meta", lambda *a, **k: None)
    one = _UBSAN_TWO.split("b.c")[0]
    assert cm.save_crash(b"input", 0, one + one)  # one site reported twice
    assert len(f.crash_sigs) == 1


# -- #450: services never import the CLI layer ---------------------------------
def test_regression_no_cli_import():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "fuzzer_tool"
    bad = []
    for layer in ("services", "core", "adapters"):
        for path in (root / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                mod = getattr(node, "module", None) if isinstance(node, ast.ImportFrom) else None
                if mod and mod.startswith("fuzzer_tool.cli"):
                    bad.append(f"{path.name}:{node.lineno}")
    assert bad == []


# -- #99: a newline-free FIFO stream cannot grow the carried partial forever ---
def test_regression_fifo_partial(tmp_path):
    from fuzzer_tool.core import cmplog

    c = cmplog.CmplogCollector(workdir=str(tmp_path))
    chunk = b"x" * (cmplog._FIFO_PARTIAL_MAX // 4 + 1)

    class _Fifo:
        def drain(self):
            return chunk

    c._fifo = _Fifo()
    for _ in range(8):
        c._collect_tokens_fifo([])
    assert len(c._fifo_partial) <= cmplog._FIFO_PARTIAL_MAX


# -- #451: truncation must not cut rows a SWAP reordered -----------------------
def test_regression_rpl_swap_cut():
    from fuzzer_tool.core.mutations.rpl import Op, mutate_rpl, parse_rpl
    from tests.test_rpl_mutator import _catalog, _rpl

    data = _rpl(["100 , 10 ; 20", "130 , 11 ; 21", "160 , 12 ; 22"])
    full = mutate_rpl(data, rng=ScriptedRng(randints=[Op.SWAP, 0, 1]))
    assert len(parse_rpl(full)[2]) == 3  # control: uncut swap keeps every row
    cut = _catalog(data) + 20  # inside the rows
    out = mutate_rpl(data, max_len=cut, rng=ScriptedRng(randints=[Op.SWAP, 0, 1]))
    assert out is None


# -- #461: progress elapsed time is monotonic ----------------------------------
def test_regression_progress_mono(monkeypatch, capsys):
    import time

    from fuzzer_tool.services import minimize

    start = time.monotonic() - 2.0
    monkeypatch.setattr(minimize.time, "time", lambda: 0.0)  # wall clock stepped back
    minimize._print_progress(10, 0, start, 5, 1024)
    out = capsys.readouterr().out
    rate = float(out.split()[3])
    assert rate > 0


# -- #295: saving a spectrum replaces the old file -----------------------------
def test_regression_spectrum_save(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import edge_hit_spectrum as ehs

    out = tmp_path / "spec.pkl"
    old, new = ehs.Spectrum(), ehs.Spectrum()
    old.add({1: 5, 2: 3})
    new.add({7: 9})
    old.save(out)
    assert ehs.Spectrum.load(out).totals().tolist() == old.totals().tolist()  # control
    new.save(out)
    got = ehs.Spectrum.load(out)
    assert got.ids().tolist() == new.ids().tolist()
    assert got.totals().tolist() == new.totals().tolist()


# -- #545 review: save uses a private temp file, never a fixed name -------------
def test_regression_spectrum_tmp(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import edge_hit_spectrum as ehs

    out = tmp_path / "spec.pkl"
    stray = tmp_path / "spec.pkl.tmp"  # someone else's file at the old fixed name
    stray.write_bytes(b"not ours")
    sp = ehs.Spectrum()
    sp.add({1: 5})
    sp.save(out)
    assert stray.read_bytes() == b"not ours"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.pkl", "spec.pkl.tmp"]

    # adversarial: a failed write leaves no temp behind and keeps the old file
    def boom(self, items):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ehs.EdgePickleWriter, "write", boom)
    with pytest.raises(OSError):
        ehs.Spectrum().save(out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.pkl", "spec.pkl.tmp"]
    assert ehs.Spectrum.load(out).totals().tolist() == [5]


# -- #293: a zero-load trial reports instead of dividing by zero ---------------
def test_regression_funnel_zero(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import sim_funnel_probe as sim

    from fuzzer_tool.core.rand_pool import RandPool

    stats = sim.run_trial(sim.Kind.LINEAR, 1024, 64, 0.1, 0.0, 10, RandPool(seed=1))
    assert stats.drop_rate == 0.0
