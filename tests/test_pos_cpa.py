"""--pos-cpa: streaming byte->edge Pearson map (ChipWhisperer ``analyzer/cpa.py``).

Covers core/byte_edge_cpa.py (accumulators, hot offsets), the position arm
core/schedulers/pos_cpa.py, the FuzzRound feed and the Fuzzer wiring.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from fuzzer_tool.core.byte_edge_cpa import (
    MAX_EDGES,
    MAX_OFFSETS,
    MAX_SEEDS,
    MIN_OBS,
    ByteEdgeCpa,
)
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.core.schedulers.pos_base import Outcome, PositionScheduler
from fuzzer_tool.core.schedulers.pos_cpa import EPSILON, PositionCpaScheduler

SEED = bytes(range(32))
KEY = "k"
DRIVER = 5  # planted: this byte steers EDGE_A
EDGE_A, EDGE_B = 100, 200
NOISE_EDGE = 300
RUNS = 600


def _mutant(rng: RandPool, offsets) -> bytearray:
    """Seed copy with random values at *offsets* (a havoc-like mutant)."""
    m = bytearray(SEED)
    for o in offsets:
        m[o] = rng.randrange(256)
    return m


def _feed(cpa, rng, runs=RUNS, planted=True):
    """Mutants touch DRIVER and byte 9; EDGE_A = f(byte DRIVER) when planted."""
    rows = []
    for _ in range(runs):
        m = _mutant(rng, (DRIVER, 9))
        a = (m[DRIVER] >> 4) + 1 if planted else rng.randint(1, 16)
        b = rng.randint(1, 16)  # independent of every byte
        ids = np.array([EDGE_A, EDGE_B, NOISE_EDGE], dtype=np.int64)
        counts = np.array([a, b, 7], dtype=np.int64)  # NOISE_EDGE constant
        cpa.observe(KEY, SEED, bytes(m), ids, counts)
        rows.append((bytes(m), counts))
    return rows


# ── ByteEdgeCpa ───────────────────────────────────────────────────────


def test_planted_byte_is_hot():
    cpa = ByteEdgeCpa()
    _feed(cpa, RandPool(1))
    assert list(cpa.hot(KEY)) == [DRIVER]


def test_independent_edges_give_no_hot_byte():
    """Falsification: no byte steers any edge -> no offset is reported."""
    cpa = ByteEdgeCpa()
    _feed(cpa, RandPool(2), runs=2000, planted=False)
    assert list(cpa.hot(KEY)) == []


def test_too_few_observations_is_unknown():
    cpa = ByteEdgeCpa()
    _feed(cpa, RandPool(3), runs=MIN_OBS - 1)
    assert cpa.hot(KEY) is None
    assert cpa.hot("never-seen") is None


def test_rho_matches_corrcoef():
    """Exact integer sums give numpy's Pearson rho, byte DRIVER vs EDGE_A.

    Control first (Hard Rule 46): the reference against itself on a row
    permutation must agree, or the oracle is order-dependent.
    """
    cpa = ByteEdgeCpa()
    rows = _feed(cpa, RandPool(4))
    h = np.array([m[DRIVER] for m, _ in rows], dtype=float)
    t = np.array([c[0] for _, c in rows], dtype=float)
    ref = np.corrcoef(h, t)[0, 1]
    perm = np.argsort(t, kind="stable")
    assert np.corrcoef(h[perm], t[perm])[0, 1] == pytest.approx(ref, abs=1e-12)

    assert cpa.rho(KEY, DRIVER, EDGE_A) == pytest.approx(ref, abs=1e-9)


def test_late_edge_counts_earlier_runs_as_zero():
    """An edge first hit at run k: runs < k are implicit zero hits."""
    cpa = ByteEdgeCpa()
    rng = RandPool(5)
    hs, ts = [], []
    for i in range(200):
        m = _mutant(rng, (DRIVER,))
        late = i >= 50 and m[DRIVER] > 127
        ids = np.array([EDGE_A, EDGE_B] if late else [EDGE_A], dtype=np.int64)
        counts = np.array([1, 3] if late else [1], dtype=np.int64)
        cpa.observe(KEY, SEED, bytes(m), ids, counts)
        hs.append(m[DRIVER])
        ts.append(3 if late else 0)
    ref = np.corrcoef(np.array(hs, float), np.array(ts, float))[0, 1]
    assert cpa.rho(KEY, DRIVER, EDGE_B) == pytest.approx(ref, abs=1e-9)


def test_constant_byte_and_edge_are_finite_zero():
    """Adversarial: zero variance on either side must give 0, never NaN."""
    cpa = ByteEdgeCpa()
    _feed(cpa, RandPool(6))
    assert cpa.rho(KEY, 0, EDGE_A) == 0.0  # byte 0 never mutated
    assert cpa.rho(KEY, DRIVER, NOISE_EDGE) == 0.0  # count always 7


def test_odd_lengths_do_not_break():
    """Adversarial: empty, shorter and longer-than-cap mutants and seeds."""
    cpa = ByteEdgeCpa()
    ids = np.array([EDGE_A], dtype=np.int64)
    one = np.array([1], dtype=np.int64)
    long = bytes(MAX_OFFSETS * 3)
    for m in (b"", b"\x01", SEED[:3], long, SEED):
        cpa.observe(KEY, SEED, m, ids, one)
    cpa.observe("long", long, long, ids, one)
    cpa.observe("empty", b"", b"", np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert cpa.hot(KEY) is None  # below MIN_OBS, no crash


def test_edge_columns_are_bounded():
    """Adversarial: a flood of distinct edges stops at MAX_EDGES columns."""
    cpa = ByteEdgeCpa()
    ids = np.arange(MAX_EDGES * 3, dtype=np.int64)
    cpa.observe(KEY, SEED, SEED, ids, np.ones_like(ids))
    cpa.observe(KEY, SEED, SEED, ids[::-1].copy(), np.ones_like(ids))
    assert cpa.edges(KEY) == MAX_EDGES


def test_seeds_are_bounded_lru():
    cpa = ByteEdgeCpa()
    ids = np.array([EDGE_A], dtype=np.int64)
    one = np.array([1], dtype=np.int64)
    for i in range(MAX_SEEDS + 5):
        cpa.observe(f"s{i}", SEED, SEED, ids, one)
    assert len(cpa) == MAX_SEEDS
    assert cpa.edges("s0") == 0  # evicted
    assert cpa.edges(f"s{MAX_SEEDS + 4}") == 1


def test_ready_after_first_mature_seed():
    cpa = ByteEdgeCpa()
    assert not cpa.ready()
    _feed(cpa, RandPool(7), runs=MIN_OBS)
    assert cpa.ready()


# ── PositionCpaScheduler ──────────────────────────────────────────────

NO_ESCAPE = 0.99


class ScriptedRng:
    """Scripted random()/randint(); randint asserts its bounds."""

    def __init__(self, randoms=(), ints=()):
        self._randoms = list(randoms)
        self._ints = list(ints)

    def random(self):
        return self._randoms.pop(0) if self._randoms else NO_ESCAPE

    def randint(self, a, b):
        v = self._ints.pop(0) if self._ints else a
        assert a <= v <= b
        return v


def _sched(hot=(3, 17, 40), ready=True, rng=None):
    return PositionCpaScheduler(
        rng or ScriptedRng(), hot_of=lambda d: np.array(hot, dtype=np.int64), ready=lambda: ready
    )


def test_satisfies_protocol():
    assert isinstance(_sched(), PositionScheduler)
    assert _sched().name == "cpa"


def test_proposes_scripted_hot_offset():
    assert _sched(rng=ScriptedRng(ints=[2])).propose(SEED, 64) == 40


def test_clamps_to_shrunk_buffer():
    """Only offsets < buf_len are candidates: randint bound is the prefix."""
    assert _sched(rng=ScriptedRng(ints=[1])).propose(SEED, 18) == 17
    assert _sched().propose(SEED, 3) is None


def test_declines_without_evidence():
    assert (
        PositionCpaScheduler(ScriptedRng(), hot_of=lambda d: None, ready=lambda: True).propose(
            SEED, 64
        )
        is None
    )
    assert _sched(hot=()).propose(SEED, 64) is None
    assert _sched().propose(b"", 64) is None


def test_epsilon_escape():
    assert _sched(rng=ScriptedRng(randoms=[EPSILON / 2])).propose(SEED, 64) is None


def test_active_follows_ready():
    assert _sched(ready=True).active()
    assert not _sched(ready=False).active()


def test_record_is_noop():
    _sched().record(SEED, [3], Outcome.GAIN)


# ── FuzzRound feed ────────────────────────────────────────────────────


class _Shm:
    def get_edge_arrays(self):
        return np.array([EDGE_A], dtype=np.int64), np.array([2], dtype=np.int64)


class _Spy:
    def __init__(self):
        self.calls = []

    def observe(self, key, seed, mutant, ids, counts):
        self.calls.append((key, seed, mutant, list(ids), list(counts)))


def _round(cpa, crash=False, timeout=False, shm=True):
    from fuzzer_tool.services.fuzz_round import FuzzRound

    f = SimpleNamespace(
        _byte_cpa=cpa, _seed_key=lambda d: "key:" + d.hex(), _doppler_key=lambda k: k
    )
    r = FuzzRound(f, b"seed")
    r._mutated = b"mutant"
    r._is_crash, r._is_timeout = crash, timeout
    r._scanned_shm = _Shm() if shm else None
    return r


def test_round_feeds_mutant_under_parent_key():
    spy = _Spy()
    _round(spy)._observe_cpa()
    assert spy.calls == [("key:" + b"seed".hex(), b"seed", b"mutant", [EDGE_A], [2])]


@pytest.mark.parametrize("kw", [{"crash": True}, {"timeout": True}, {"shm": False}])
def test_round_skips_truncated_or_blind_runs(kw):
    """Falsification: truncated counts or no SHM must not enter the sums."""
    spy = _Spy()
    _round(spy, **kw)._observe_cpa()
    assert spy.calls == []


def test_round_off_is_noop():
    _round(None)._observe_cpa()


# ── Fuzzer wiring ─────────────────────────────────────────────────────


def _fz(tmp_path, **kw):
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus = tmp_path / "c"
    corpus.mkdir(exist_ok=True)
    (corpus / "a").write_bytes(b"seed")
    return Fuzzer(
        target="/bin/true",
        corpus_dir=str(corpus),
        crashes_dir=str(tmp_path / "k"),
        quiet_stats=True,
        **kw,
    )


def test_off_by_default(tmp_path):
    f = _fz(tmp_path, use_coverage=True)
    assert f._byte_cpa is None
    assert f._pos_cpa is None


def test_flag_arms_tracker_and_arm(tmp_path):
    f = _fz(tmp_path, use_coverage=True, pos_cpa=True, position_arena=True, elo="all")
    assert isinstance(f._byte_cpa, ByteEdgeCpa)
    assert isinstance(f._pos_cpa, PositionCpaScheduler)


def test_without_arena_pays_nothing(tmp_path, caplog):
    """Adversarial: no arena reads the map, so no per-exec sums are kept."""
    f = _fz(tmp_path, use_coverage=True, pos_cpa=True)
    assert f._byte_cpa is None
    assert f._pos_cpa is None
    assert "--pos-cpa" in caplog.text


def test_no_shm_refused_loudly(tmp_path, caplog):
    """Adversarial: no hit counts, no correlation; the flag must say so."""
    f = _fz(tmp_path, use_coverage=False, pos_cpa=True, position_arena=True, elo="all")
    assert f._byte_cpa is None
    assert f._pos_cpa is None
    assert "--pos-cpa" in caplog.text


def test_arena_fields_the_arm(tmp_path):
    from fuzzer_tool.services.position_arena import POSITION_STRATEGY_NAMES

    assert "cpa" in POSITION_STRATEGY_NAMES
    f = _fz(tmp_path, use_coverage=True, pos_cpa=True, position_arena=True, elo="all")
    arena = f._position_arena
    assert "cpa" not in arena.pool()  # no mature seed yet
    _feed(f._byte_cpa, RandPool(8), runs=MIN_OBS)
    assert "cpa" in arena.pool()


def test_arena_alone_does_not_build_it(tmp_path):
    """Unmeasured arm: --position-arena must not imply it (opt-in only)."""
    f = _fz(tmp_path, use_coverage=True, position_arena=True, elo="all")
    assert f._pos_cpa is None
