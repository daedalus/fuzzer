"""Minimize passes test membership in a set beside *unique*, not in the list.

``_prune_lineage``/``_drop_subtree``, ``_recover_uncovered`` and
``_commit_minimize`` each asked ``seed in unique`` on a ``list[bytes]`` once
per corpus seed (or per subtree member), so a minimize was corpus^2 bytes
compares (found by quadfix, docs/handover/handover_quadfix_port_2026-12-10.md
item 2). The rewrite keeps a set beside the list. The oracle is the list code
it replaced, copied below verbatim and run on the same inputs; the oracle is
first run against itself (Hard Rule 46).
"""

import random
import tempfile
from pathlib import Path

import pytest

from fuzzer_tool.core.edge_tracker import EdgeTracker
from fuzzer_tool.services.corpus_manager import CorpusManager, seed_key
from tests.test_corpus_minimization import MockFuzzer

# --- oracle: the list-membership code this change replaced -------------------


def _old_drop_subtree(cm, sk, unique, key_to_seed, protected, subtree_drops):
    for k in cm.f._lineage.subtree_keys(sk):
        s = key_to_seed.get(k)
        if s is not None and id(s) not in protected and s in unique:
            unique.remove(s)
        subtree_drops.add(k)


def _old_prune_lineage(cm, unique, kept, mandatory):
    f = cm.f
    if not (f._use_lineage and getattr(f, "_lineage", None) is not None):
        return
    key_to_seed = {cm.seed_key(s): s for s in f.corpus}
    kept_keys = {cm.seed_key(s) for s in unique}
    protected = {id(s) for s in kept}
    if mandatory:
        protected |= {id(s) for s in unique if id(s) in mandatory}
    _coverage_fn = cm._coverage_reader(key_to_seed)
    credit = f._lineage.pagerank_credit()
    credit_floor = cm._credit_floor(credit)
    subtree_drops: set[str] = set()
    for seed in f.corpus:
        sk = cm.seed_key(seed)
        if sk in kept_keys or sk in subtree_drops:
            continue
        if (
            f._lineage.recent_credit(sk, _coverage_fn) == 0.0
            and f._lineage.subtree_weight(sk) < 1.0
            and credit.get(sk, 0.0) < credit_floor
        ):
            _old_drop_subtree(cm, sk, unique, key_to_seed, protected, subtree_drops)
    cm._reset_credit_clock()


def _old_recover_uncovered(cm, unique, mandatory):
    """Body of the old loop; logging and file promotion left out (no corpus_dir effect)."""
    f = cm.f
    et = f._edge_tracker
    if not (et and et.cumulative_edges and unique):
        return
    kept_coverage: set[int] = set()
    for seed in unique:
        kept_coverage.update(et.attributed_edges(cm.seed_key(seed)))
    uncovered = et.cumulative_edges - kept_coverage
    if not uncovered:
        return
    for seed in f.corpus:
        if seed in unique:
            continue
        hit = et.attributed_edges(cm.seed_key(seed)) & uncovered
        if not hit:
            continue
        unique.append(seed)
        mandatory.add(id(seed))


def _old_cuckoo_adds(cm, unique):
    return [cm.seed_key(s) for s in cm.f.corpus if s not in unique]


# --- fixture -----------------------------------------------------------------


class _StubLineage:
    """Random forest over seed keys with fixed per-key credit answers."""

    def __init__(self, keys: list[str], rng: random.Random):
        self.children: dict[str, list[str]] = {k: [] for k in keys}
        for i, k in enumerate(keys[1:], start=1):
            if rng.random() < 0.8:
                self.children[keys[rng.randrange(i)]].append(k)
        self.zero = {k: rng.random() < 0.5 for k in keys}
        self.weight = {k: rng.random() * 2.0 for k in keys}
        self.credit = {k: (rng.random() if rng.random() < 0.3 else 0.0) for k in keys}

    def pagerank_credit(self):
        return dict(self.credit)

    def recent_credit(self, sk, _coverage_fn):
        return 0.0 if self.zero.get(sk, True) else 1.0

    def subtree_weight(self, sk):
        return self.weight.get(sk, 0.0)

    def subtree_keys(self, sk):
        out, stack = [], [sk]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(self.children.get(k, ()))
        return out


def _build(rng_seed: int, n: int = 120):
    """Corpus with duplicate bytes objects, a deduplicated *unique* subset, lineage and edges."""
    rng = random.Random(rng_seed)
    f = MockFuzzer(Path(tempfile.mkdtemp()))
    f.corpus_dir = None
    base = [
        f"s{rng_seed}_{i}_".encode() + bytes([rng.randrange(256)]) * rng.randrange(1, 40)
        for i in range(n)
    ]
    corpus = list(base)
    for _ in range(n // 6):  # equal content, distinct objects
        corpus.insert(rng.randrange(len(corpus) + 1), bytes(bytearray(rng.choice(base))))
    f.corpus = corpus
    f.seed_meta = {s: {"coverage_edges": rng.randrange(5)} for s in corpus}
    et = EdgeTracker()
    for s in base:
        et.record_edges(seed_key(s), {rng.randrange(3 * n) for _ in range(rng.randrange(1, 4))})
    f._edge_tracker = et
    f._use_lineage = True
    f._lineage = _StubLineage([seed_key(s) for s in base], rng)
    cm = CorpusManager(f)
    unique = [s for s in base if rng.random() < 0.6]
    kept = [s for s in unique if rng.random() < 0.1]
    mandatory = {id(s) for s in unique if rng.random() < 0.1}
    return cm, unique, kept, mandatory


def _run(prune, recover, rng_seed):
    cm, unique, kept, mandatory = _build(rng_seed)
    prune(cm, unique, kept, mandatory)
    after_prune = list(unique)
    recover(cm, unique, mandatory)
    return after_prune, list(unique), sorted(mandatory), cm


def _old(rng_seed):
    return _run(_old_prune_lineage, _old_recover_uncovered, rng_seed)


def _new(rng_seed):
    return _run(
        lambda cm, u, k, m: cm._prune_lineage(u, k, m),
        lambda cm, u, m: cm._recover_uncovered(u, m),
        rng_seed,
    )


SEEDS = range(40)


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_control_oracle_matches_itself(rng_seed):
    a, b = _old(rng_seed), _old(rng_seed)
    assert a[:2] == b[:2]  # same bytes, same order across two builds


@pytest.mark.parametrize("rng_seed", SEEDS)
def test_prune_and_recover_match_list_oracle(rng_seed):
    old_prune, old_final, _, _ = _old(rng_seed)
    new_prune, new_final, _, _ = _new(rng_seed)
    assert new_prune == old_prune
    assert new_final == old_final


def test_fixture_exercises_drops_and_recovery():
    """The comparison means nothing unless pruning drops and recovery re-adds."""
    dropped = recovered = 0
    for rng_seed in SEEDS:
        cm, unique, _, _ = _build(rng_seed)
        before = len(unique)
        after_prune, final, _, _ = _old(rng_seed)
        dropped += before - len(after_prune)
        recovered += len(final) - len(after_prune)
    assert dropped > 0 and recovered > 0


@pytest.mark.parametrize("rng_seed", SEEDS[:10])
def test_commit_cuckoo_adds_match_list_oracle(rng_seed):
    cm, unique, _, _ = _build(rng_seed)
    expected = _old_cuckoo_adds(cm, unique)
    added: list[str] = []
    cm.f.cuckoo_seed_filter = type("F", (), {"add": lambda self, h: added.append(h)})()
    cm.f._cuckoo_recovered = set()
    cm._prune_files = lambda kept: None  # disk walk; not under test
    cm.rebuild_entropy = lambda: None
    cm._commit_minimize(list(unique), len(cm.f.corpus) - len(unique), 0.0)
    assert added == expected
