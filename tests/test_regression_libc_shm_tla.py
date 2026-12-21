"""TLA+ model of libc_shm and its callers, run from the real code.

Each bug the model found has a direct regression test against a real (or no)
segment. Controls: a cleanup that skips rmid, one that never forgets its
handles, a misreporting wrapper, a read after detach and a runner that drops its attach
must each fail their invariant (non-vacuity).
"""

import ctypes
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_libc_shm  # noqa: E402

from fuzzer_tool.adapters import inprocess, libc_shm, shm  # noqa: E402
from fuzzer_tool.adapters import persistent_signal as ps  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
_MAP = 4096


def _violations(tmp: Path) -> set[str]:
    model = tla_extract.PY_MACHINES["libc_shm"]()
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    return set(res.violations)


def _py_violations() -> set[str]:
    seen, _ = tla_libc_shm.explore()
    return {n for n, _ in tla_libc_shm.check(seen)}


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


def test_explorer_is_deterministic():
    """A/A control (Hard Rule 46): two explorations of the same code agree."""
    assert tla_libc_shm.explore() == tla_libc_shm.explore()


@needs_tlc
def test_tlc_agrees_with_python(tmp_path, monkeypatch):
    """The emitted module and the Python predicates flag the same invariants."""
    monkeypatch.setattr(shm.ShmCoverage, "cleanup", _no_rmid)

    assert _violations(tmp_path) - {"Terminates"} == _py_violations()


def _no_rmid(self):
    if self._ptr is not None:
        libc_shm.shmdt(self._ptr)
        self._ptr = None


def _never_forgets(self):
    libc_shm.shmdt(self._ptr)
    libc_shm.shmctl_rmid(self.shm_id)


def test_no_rmid_fails(monkeypatch):
    monkeypatch.setattr(shm.ShmCoverage, "cleanup", _no_rmid)

    assert "NoLeak" in _py_violations()


def test_double_release_fails(monkeypatch):
    """cleanup() then __del__ with the handles kept: detach and rmid twice."""
    monkeypatch.setattr(shm.ShmCoverage, "cleanup", _never_forgets)

    assert {"NoDoubleDetach", "NoStaleRmid"} <= _py_violations()


def test_misreported_detach_fails(monkeypatch):
    """A shmdt wrapper that reports success whatever the call returned."""
    real = libc_shm.shmdt
    monkeypatch.setattr(libc_shm, "shmdt", lambda addr: real(addr) or True)

    assert "WrapperTruth" in _py_violations()


def _careless_read(shm_id, size=65536):
    """No None check, and the read after the detach."""
    ptr = libc_shm.shmat(int(shm_id))
    libc_shm.shmdt(ptr)
    return bytearray(ctypes.string_at(ptr, size))


def test_use_after_detach_fails(monkeypatch):
    monkeypatch.setattr(tla_libc_shm.minimize, "_read_shm_edges", _careless_read)

    assert "NoUseUnmapped" in _py_violations()


def test_dropped_attach_fails(monkeypatch):
    """A runner that forgets its attach instead of detaching it."""
    stop = inprocess.InProcessRunner.stop

    def forget(self):
        self._shm_ptr = None
        stop(self)

    monkeypatch.setattr(inprocess.InProcessRunner, "stop", forget)

    assert "NoZombie" in _py_violations()


def test_explorer_restores_modules():
    """Hygiene: exploration leaves every patched global as it found it."""
    seams = lambda: (  # noqa: E731
        libc_shm.libc,
        *(getattr(libc_shm, n) for n in ("shmget", "shmat", "shmdt", "shmctl_rmid")),
        ctypes.memset,
        ctypes.memmove,
        ctypes.string_at,
        shm._atexit_weak,
        ps.os,
        ps.tempfile,
        ps.log,
        inprocess.log,
    )
    before = seams()

    tla_libc_shm.explore()

    assert seams() == before


def test_regression_garbage_from_earlier_tests_not_modeled():
    """A segment dropped in a cycle before explore() must reach the real libc.

    Collected mid-run, its __del__ hit the scripted kernel: a false
    NoDoubleDetach / NoStaleRmid (CI, 3.14) and a leaked real segment.
    """
    probe = libc_shm.shmget(1)
    if probe is None:
        pytest.skip("SysV shared memory unavailable")
    libc_shm.shmctl_rmid(probe)
    cov = shm.ShmCoverage(64)
    cov.cycle = cov  # only the collector can free it
    seg = cov.shm_id
    del cov

    assert _py_violations() == set()
    assert libc_shm.shmat(seg) is None  # removed for real


def test_every_scenario_reached():
    """Adversarial: each caller runs, fails to build, and reaches its end."""
    seen, _ = tla_libc_shm.explore()
    states = list(seen.values())
    done = {s["scn"] for s in states if s["pc"] == "done"}

    assert set(tla_libc_shm.SCENARIOS) <= done
    assert any(s["pc"] == "init_failed" for s in states)
    assert any(s["zombie"] and s["pc"] != "done" for s in states)  # rmid before detach
    assert max(s["maps"] for s in states) >= 2  # owner and runner both attached


# ── regressions: one per counterexample ─────────────────────────────

_HALF_BUILT = [
    (shm.ShmCoverage, (64,)),
    (shm.DistanceTableShm, ({1: 1.0},)),
    (shm.NodeBitmapShm, (8,)),
    (shm.BlockBitmapShm, (8,)),
]


@pytest.mark.parametrize(("cls", "args"), _HALF_BUILT, ids=lambda v: getattr(v, "__name__", ""))
def test_regression_libc_shm_half_built_cleanup(cls, args, monkeypatch):
    """A failed shmget leaves an object whose __del__ -> cleanup() must not raise."""
    monkeypatch.setattr(libc_shm, "shmget", lambda size: None)
    obj = cls.__new__(cls)
    with pytest.raises(OSError):
        obj.__init__(*args)

    obj.cleanup()


def test_regression_libc_shm_half_built_dist_hits(monkeypatch):
    table = shm.DistanceTableShm({})  # no segment: capacity read only
    table.capacity = 2
    table.slot_keys = lambda: [0, 0]
    monkeypatch.setattr(libc_shm, "shmget", lambda size: None)
    obj = shm.DistHitsShm.__new__(shm.DistHitsShm)
    with pytest.raises(OSError):
        obj.__init__(table)

    obj.cleanup()


def _release(r: ps.PersistentRunner) -> None:
    """Hygiene: free whatever segment a failed start kept."""
    if r.shm_ptr:
        libc_shm.shmdt(r.shm_ptr)
    if r.shm_id is not None:
        libc_shm.shmctl_rmid(r.shm_id)
    if r._err is not None:
        r._err.close()


def _raise(*a, **k):
    raise OSError(24, "EMFILE")


@pytest.mark.parametrize("seam", [(os, "pipe"), (tempfile, "TemporaryFile")], ids=lambda s: s[1])
def test_regression_libc_shm_persistent_start_releases(seam, monkeypatch):
    """EMFILE after shmat: start() returns False and removes the segment."""
    probe = libc_shm.shmget(1)
    if probe is None:
        pytest.skip("SysV shared memory unavailable")
    libc_shm.shmctl_rmid(probe)
    r = ps.PersistentRunner("/bin/true", map_size=_MAP)
    monkeypatch.setattr(*seam, _raise)
    try:
        assert r.start() is False
        assert r.shm_id is None
        assert not r.shm_ptr
    finally:
        _release(r)


def test_regression_libc_shm_inprocess_stop_detaches(monkeypatch):
    """stop() detaches the runner's cached attach: the owner's rmid then frees it."""
    seg = libc_shm.shmget(shm.SHM_METADATA_SIZE + _MAP * shm.SIZEOF_ENTRY)
    if seg is None:
        pytest.skip("SysV shared memory unavailable")
    monkeypatch.setattr(inprocess.InProcessRunner, "_start", lambda self: None)
    r = inprocess.InProcessRunner(
        target="/bin/true", timeout=1, shm_size=_MAP, coverage_env_id=str(seg)
    )
    try:
        assert r.read_bitmap() is not None
        addr = r._shm_ptr

        r.stop()

        assert r._shm_ptr is None
        assert libc_shm.shmdt(addr) is False  # already detached
    finally:
        libc_shm.shmctl_rmid(seg)
