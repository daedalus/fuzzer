"""TLA+ model of crc_engine's engine cache, run from the real code on two threads.

Controls: no double-check, no eviction, an engine published before it is
built and unlocked merge levels must each fail their invariant (non-vacuity).
"""

import sys
import zlib
from enum import Enum
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_crc_cache  # noqa: E402
import tla_extract  # noqa: E402

from fuzzer_tool.core import crc_engine  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_CRC32_INIT = 0xFFFFFFFF


def _violations(tmp: Path) -> set[str]:
    model = tla_extract.PY_MACHINES["crc_cache"]()
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    return set(res.violations)


class _Break(Enum):
    RECHECK = "no double-check under the lock"
    EVICT = "no LRU eviction"
    EARLY = "engine published before it is built"


def _broken_get(brk: _Break):
    """``_EngineCache.get`` with one safeguard removed."""

    def get(self, key, nbytes, table):
        engine = self._engines.get(key)
        if engine is not None:
            return engine

        with self._lock:
            if brk is not _Break.RECHECK:
                engine = self._engines.get(key)
                if engine is not None:
                    return engine

            seen = self._seen.pop(key, 0) + nbytes
            if seen < crc_engine._BUILD_BYTES:
                self._seen[key] = seen
                if len(self._seen) > crc_engine._MAX_TRACKED:
                    self._seen.popitem(last=False)
                return None

            _poly, width, order = key
            if brk is _Break.EARLY:
                engine = crc_engine.CrcEngine.__new__(crc_engine.CrcEngine)
                self._engines[key] = engine
                engine.__init__(table, width, order)
            else:
                engine = crc_engine.CrcEngine(table, width, order)
                self._engines[key] = engine
            if brk is not _Break.EVICT and len(self._engines) > crc_engine._MAX_ENGINES:
                self._engines.popitem(last=False)
            return engine

    return get


def _unlocked_merge_levels(self, count):
    """Pre-fix ``_merge_levels``: grows the shared level list with no lock."""
    while len(self._levels) < count:
        tables = crc_engine._tables_from_basis(self._basis)
        self._levels.append(tables)
        self._basis = crc_engine._apply(tables, self._basis)
    return self._levels[:count]


def test_regression_crc_levels_race():
    """Two folds growing one engine's merge levels at once duplicated a level."""
    seen, _, _ = tla_crc_cache.explore()

    assert tla_crc_cache.check(seen) == []


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


@needs_tlc
def test_unlocked_levels_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(crc_engine.CrcEngine, "_merge_levels", _unlocked_merge_levels)

    assert _violations(tmp_path) == {"LevelsSound", "CrcCorrect"}


@needs_tlc
@pytest.mark.parametrize(
    ("brk", "inv"),
    [(_Break.RECHECK, "BuildOnce"), (_Break.EVICT, "Bounded"), (_Break.EARLY, "NoTorn")],
)
def test_broken_cache_fails(tmp_path, monkeypatch, brk, inv):
    monkeypatch.setattr(crc_engine._EngineCache, "get", _broken_get(brk))

    assert inv in _violations(tmp_path)


def test_identity_get_stays_clean(monkeypatch):
    """Control (Rule 46): the test's copy of get, unbroken, is clean too."""
    monkeypatch.setattr(crc_engine._EngineCache, "get", _broken_get(None))

    seen, _, _ = tla_crc_cache.explore()

    assert tla_crc_cache.check(seen) == []


def test_oracle_matches_zlib():
    """Control: the model's bitwise oracle is CRC-32 on model A."""
    data = tla_crc_cache._data(tla_crc_cache._BIG)
    reg = tla_crc_cache._bitwise(tla_crc_cache._A, _CRC32_INIT, data)

    assert reg ^ _CRC32_INIT == zlib.crc32(data)


def test_every_path_reached():
    """Adversarial: builds, evictions, cold counts and both level races occur."""
    seen, edges, inits = tla_crc_cache.explore()
    states = list(seen.values())

    assert len(inits) == len(tla_crc_cache.SCENARIOS)
    assert any(s["engines"] == ("B",) and s["scen"] == "evict" for s in states)
    assert any(s["nseen"] for s in states)
    assert any(s["pc"][0] == "tables" for s in states)
    assert any(s["pc"][1] == "tables" for s in states)
    assert all(s["pc"] == ("done", "done") for k, s in seen.items() if not edges[k])


def test_explorer_restores_module():
    """Hygiene: exploration leaves crc_engine's globals as it found them."""
    names = ("threading", "OrderedDict", "CrcEngine", "_tables_from_basis", "_CACHE")
    before = [getattr(crc_engine, n) for n in names]

    tla_crc_cache.explore()

    assert [getattr(crc_engine, n) for n in names] == before
