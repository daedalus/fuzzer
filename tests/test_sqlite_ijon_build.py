"""sqlite_read_ijon.so against the default sqlite_read_noasan.so (real builds).

Skipped unless both exist (tools/vendor_sqlite.sh, tools/build_targets.sh).
A .so cannot run standalone: a child process dlopens it (shim attaches from env).
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from fuzzer_tool.adapters.shm import ShmCoverage
from fuzzer_tool.core.elf import parse_sancov_guard_count
from tests.test_regression_shim_audit import _clean_env

BUILDS = Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))
NOASAN = BUILDS / "sqlite_read_noasan.so"
IJON = BUILDS / "sqlite_read_ijon.so"
SYNTH = 0x80000000
MAP_ENTRIES = 1 << 16
CHILD = (
    "import ctypes, sys; d = open(sys.argv[2], 'rb').read(); "
    "ctypes.CDLL(sys.argv[1]).fuzz_shm_run(d, len(d))"
)

pytestmark = pytest.mark.skipif(
    not (NOASAN.exists() and IJON.exists()), reason="sqlite noasan/ijon builds absent"
)


def _db(tmp_path: Path) -> Path:
    """A small real database: one table, one index, two typed rows."""
    p = tmp_path / "seed.db"
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE t(a INTEGER PRIMARY KEY, b TEXT, c BLOB)")
    db.execute("CREATE INDEX t_b ON t(b)")
    db.executemany("INSERT INTO t VALUES(?,?,?)", [(1, "one", b"\x01"), (2, "two", b"\x02\x02")])
    db.commit()
    db.close()
    return p


def _edges(so: Path, inp: Path) -> set[int]:
    shm = ShmCoverage(size=MAP_ENTRIES)
    try:
        env = _clean_env(
            __AFL_SHM_ID=shm.env_id, AFL_MAP_SIZE=str(MAP_ENTRIES), FUZZER_KEEP_ASLR="1"
        )
        cmd = [sys.executable, "-c", CHILD, str(so), str(inp)]
        r = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        return shm.get_edge_ids()
    finally:
        shm.cleanup()


def _synth(edges: set[int]) -> set[int]:
    return {e for e in edges if e & SYNTH}


def test_regression_db_header_state_reaches_ijon(tmp_path):
    """The page-size/encoding IJON_SET fires on a real database image."""
    assert _synth(_edges(IJON, _db(tmp_path)))


def test_falsify_default_build_has_no_ijon_edges(tmp_path):
    assert not _synth(_edges(NOASAN, _db(tmp_path)))


def test_adversarial_variant_is_deterministic(tmp_path):
    """Control first (Hard Rule 46): the default build against itself."""
    db = _db(tmp_path)
    assert _edges(NOASAN, db) == _edges(NOASAN, db)
    assert _edges(IJON, db) == _edges(IJON, db)


def test_same_guard_sites_as_default_build():
    """Annotations are calls into noinline shim helpers: no guard sites added."""
    assert parse_sancov_guard_count(str(IJON)) == parse_sancov_guard_count(str(NOASAN))
