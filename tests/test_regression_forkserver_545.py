"""Regressions: owed loader respawns that were never retried; unparsable TIMEOUT_OK.

Reuses the fake loader of test_regression_forkserver_tla_findings.
"""

import pytest

from fuzzer_tool.adapters import forkserver
from fuzzer_tool.adapters.forkserver import ForkserverRunner
from tests import test_regression_forkserver_tla_findings as _tla
from tests.test_regression_forkserver_tla_findings import _FAKE_RC, _gone, _slowerr

fake_loader = _tla.fake_loader  # shared fixture

_EAGAIN = 11
_TIMEOUT_S = 0.2
_RETUNE_S = 0.3
_BAD_ECHOES = (b"abc", b"nan", b"inf", b"-inf", b"1e999", b"")


def _fail_popen_once(monkeypatch) -> None:
    """Next Popen raises EAGAIN; later ones spawn normally."""
    real = forkserver.subprocess.Popen
    fails = [1]

    def flaky(*a, **k):
        if fails:
            fails.pop()
            raise OSError(_EAGAIN, "Resource temporarily unavailable")
        return real(*a, **k)

    monkeypatch.setattr(forkserver.subprocess, "Popen", flaky)


def _runner_gate(r: ForkserverRunner) -> bool:
    """runner.py routes an exec to run_one only while this holds."""
    return bool(r._ready)


def test_regression_timeout_owed(fake_loader, monkeypatch):
    """A loader killed on timeout whose respawn fails is respawned by the next run_one."""
    env, _pids = fake_loader
    r = ForkserverRunner("/fake/target", timeout=_TIMEOUT_S, env=env("ok"))
    try:
        assert r.start()
        r._reader.readline = lambda _deadline: None  # loader never answers RUN
        _fail_popen_once(monkeypatch)
        assert r.run_one(b"x") == (-1, "")
        assert r.run_one(b"y")[0] == _FAKE_RC
    finally:
        r.stop()


def test_regression_owed_gate(fake_loader, monkeypatch, tmp_path):
    """After a cut stderr payload the runner.py gate still reaches run_one, which respawns."""
    env, pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    try:
        assert r.start()
        r.run_one(b"x")
        assert _gone(pids()[0])
        assert _runner_gate(r)
        assert r.run_one(b"y")[0] == _FAKE_RC
    finally:
        r.stop()


def test_regression_owed_retune(fake_loader, monkeypatch, tmp_path):
    """A retune while a respawn is owed is declined and keeps the deadline."""
    env, _pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    try:
        assert r.start()
        r.run_one(b"x")
        before = r.timeout
        assert r.set_timeout(before * 2) is False
        assert r.timeout == before
    finally:
        r.stop()


def test_regression_stopped_gate(fake_loader, monkeypatch, tmp_path):
    """Adversarial: stop() with a respawn owed closes the gate and spawns nothing."""
    env, pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    assert r.start()
    r.run_one(b"x")
    r.stop()
    assert not _runner_gate(r)
    assert r.run_one(b"y") == (-2, "")
    assert len(pids()) == 1


@pytest.mark.parametrize("echo", _BAD_ECHOES)
def test_regression_bad_echo(fake_loader, echo):
    """TIMEOUT_OK with a non-finite or unparsable value respawns instead of raising."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", timeout=_TIMEOUT_S, env=env("ok"))
    try:
        assert r.start()
        first = pids()[0]
        r._reader.readline = lambda _deadline: b"TIMEOUT_OK " + echo + b"\n"
        assert r.set_timeout(_RETUNE_S) is False
        assert r.timeout == pytest.approx(_TIMEOUT_S)
        assert _gone(first)
        assert r.run_one(b"x")[0] == _FAKE_RC
    finally:
        r.stop()


def test_good_retune_echo_control(fake_loader):
    """Control: a finite TIMEOUT_OK echo is adopted on the same loader."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", timeout=_TIMEOUT_S, env=env("ok"))
    try:
        assert r.start()
        assert r.set_timeout(_RETUNE_S) is True
        assert r.timeout == pytest.approx(_RETUNE_S)
        assert len(pids()) == 1
    finally:
        r.stop()
