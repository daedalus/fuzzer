"""A PersistentLoader left down by a failed restart must come back (TLA+ ``tla_recover``).

``tools/tla_recover.py --machine persistent`` found 35 wedged states: after a restart whose
``start()`` returned False (``Popen`` raised EAGAIN, no READY), or whose rerun died again,
``_ready`` stayed False and every later ``run_one`` returned -2 for good. Nothing else calls
``start()`` between runs.
"""

import errno
import shutil
import subprocess

import pytest

from fuzzer_tool.adapters import persistent_subprocess as ps
from fuzzer_tool.adapters.persistent_subprocess import PersistentLoader

_FAILED = -2


@pytest.fixture
def loader(tmp_path):
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("no C compiler")
    src, out = tmp_path / "f.c", tmp_path / "f.so"
    src.write_text("int f(const unsigned char *d, unsigned long n) { return 0; }")
    r = subprocess.run([cc, "-shared", "-fPIC", "-o", str(out), str(src)], capture_output=True)
    if r.returncode != 0:
        pytest.skip(f"build failed: {r.stderr[:300]!r}")
    pl = PersistentLoader(str(out), "f", timeout=5.0)
    assert pl.start()
    yield pl
    pl.stop()


class _Spawns:
    """``subprocess.Popen`` stand-in: raises EAGAIN while ``fail`` is set, counts every call."""

    def __init__(self, real):
        self.real = real
        self.fail = False
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            raise OSError(errno.EAGAIN, "fork: resource temporarily unavailable")
        return self.real(*args, **kwargs)


@pytest.fixture
def spawns(monkeypatch):
    spy = _Spawns(subprocess.Popen)
    monkeypatch.setattr(ps.subprocess, "Popen", spy)
    return spy


def _kill_loader(pl: PersistentLoader) -> None:
    pl._proc.kill()
    pl._proc.wait()


def test_regression_failed_restart_is_revived(loader, spawns):
    """The loader dies, the restart cannot spawn; once spawning works the next exec runs."""
    _kill_loader(loader)
    spawns.fail = True

    assert loader.run_one(b"A")[0] == _FAILED
    assert not loader._ready

    spawns.fail = False
    loader._retry_after = 0.0  # the pacing window has its own test

    assert loader.run_one(b"A")[0] == 0
    assert loader._ready


def test_regression_revive_is_paced(loader, spawns):
    """A target that cannot start must not cost a start() (up to 30 s) on every exec."""
    _kill_loader(loader)
    spawns.fail = True
    loader.run_one(b"A")
    seen = spawns.calls

    for _ in range(20):
        assert loader.run_one(b"A")[0] == _FAILED

    assert spawns.calls - seen <= 1
    assert loader._retry_gap >= 2 * ps._RETRY_BASE_S


def test_regression_pacing_gap_is_capped(loader, spawns):
    _kill_loader(loader)
    spawns.fail = True
    loader.run_one(b"A")

    for _ in range(12):
        loader._retry_after = 0.0
        loader.run_one(b"A")

    assert loader._retry_gap == ps._RETRY_CAP_S


def test_regression_success_resets_pacing(loader, spawns):
    _kill_loader(loader)
    spawns.fail = True
    loader.run_one(b"A")
    loader._retry_after = 0.0
    loader.run_one(b"A")
    assert loader._retry_gap > ps._RETRY_BASE_S

    spawns.fail = False
    loader._retry_after = 0.0
    assert loader.run_one(b"A")[0] == 0

    assert loader._retry_gap == ps._RETRY_BASE_S


def test_regression_stopped_loader_stays_stopped(loader, spawns):
    """stop() is the caller closing the loader, not a failure to repair."""
    loader.stop()
    before = spawns.calls

    assert loader.run_one(b"A")[0] == _FAILED

    assert spawns.calls == before


def test_regression_unstarted_loader_is_not_started_by_run_one(tmp_path, spawns):
    pl = PersistentLoader(str(tmp_path / "missing.so"), "f", timeout=1.0)

    assert pl.run_one(b"A")[0] == _FAILED
    assert spawns.calls == 0


def test_regression_stop_after_failed_restart_closes(loader, spawns):
    """A loader a failed restart left down is closed by stop(): it is not revived afterwards."""
    _kill_loader(loader)
    spawns.fail = True
    loader.run_one(b"A")
    loader.stop()
    spawns.fail = False
    loader._retry_after = 0.0
    before = spawns.calls

    assert loader.run_one(b"A")[0] == _FAILED

    assert spawns.calls == before


def test_regression_start_after_stop_reopens(loader):
    """The resize path: stop() then start() hands the loader back to run_one."""
    loader.stop()
    assert loader.start()

    assert loader.run_one(b"A")[0] == 0


def test_regression_failed_start_after_stop_is_revived(loader, spawns):
    """The resize path with a failing start(): its result is ignored by the caller."""
    loader.stop()
    spawns.fail = True
    assert not loader.start()

    spawns.fail = False
    loader._retry_after = 0.0

    assert loader.run_one(b"A")[0] == 0
