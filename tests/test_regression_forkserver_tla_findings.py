"""Regressions for the three violations `tools/tla_extract.py forkserver --check` found.

Each test drives ForkserverRunner against a fake loader script speaking the
fuzz_loader.c line protocol; FAKE_MODE picks its misbehaviour.
"""

import os
import sys
import textwrap
import threading
import time

import pytest

from fuzzer_tool.adapters import forkserver
from fuzzer_tool.adapters.forkserver import ForkserverRunner

_FAKE_RC = 7
_JOIN_GUARD_S = 10.0  # a hung start() fails the test instead of stalling pytest
_SLEEP_FOREVER_S = 60

_FAKE = textwrap.dedent(
    f"""\
    import os, sys, time
    mode = os.environ["FAKE_MODE"]
    with open(os.environ["FAKE_PIDFILE"], "a") as f:
        f.write(f"{{os.getpid()}}\\n")
    inp, out = sys.stdin.buffer, sys.stdout

    def say(line):
        out.write(line + "\\n")
        out.flush()

    line = inp.readline()
    while line.startswith(b"ARG "):
        line = inp.readline()
    if mode == "silent":
        time.sleep({_SLEEP_FOREVER_S})
    if mode == "child":  # a target child that outlives a failed handshake
        kid = os.fork()
        if kid == 0:
            time.sleep({_SLEEP_FOREVER_S})
            os._exit(0)
        with open(os.environ["FAKE_PIDFILE"], "a") as f:
            f.write(f"{{kid}}\\n")
        mode = "bogus"
    if mode == "bogus":
        say("BOGUS")
        time.sleep({_SLEEP_FOREVER_S})
    say("READY exec retune argv")
    while True:
        line = inp.readline()
        if not line or line.startswith(b"QUIT"):
            sys.exit(0)
        if line.startswith(b"RUN "):
            inp.read(int(line.split()[1]))
            once = os.environ.get("FAKE_ONCE", "")
            if mode == "slowerr" and not os.path.exists(once):
                open(once, "w").close()  # only the first loader stalls mid-payload
                out.write("RC {_FAKE_RC} 10\\nabcd")
                out.flush()
                time.sleep(float(os.environ["FAKE_LATE_S"]))
                out.write("efghij")
                out.flush()
                continue
            say("RC {_FAKE_RC} 0")
        if line.startswith(b"TIMEOUT "):
            if mode == "badretune":
                say("WHAT")
                continue
            if mode == "late":
                time.sleep(float(os.environ["FAKE_LATE_S"]))
            say("TIMEOUT_OK " + line.split()[1].decode())
    """
)


@pytest.fixture
def fake_loader(tmp_path, monkeypatch):
    """Point _ensure_compiled at the fake; yield (env factory, pid list)."""
    script = tmp_path / "fake_loader"
    script.write_text(f"#!{sys.executable}\n{_FAKE}")
    script.chmod(0o755)
    pidfile = tmp_path / "pids"
    monkeypatch.setattr(forkserver, "_ensure_compiled", lambda: str(script))

    def env(mode: str, **extra: str) -> dict[str, str]:
        return {"FAKE_MODE": mode, "FAKE_PIDFILE": str(pidfile), **extra}

    def pids() -> list[int]:
        return [int(p) for p in pidfile.read_text().split()] if pidfile.exists() else []

    yield env, pids

    for pid in pids():
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            continue


def _gone(pid: int) -> bool:
    """True once *pid* has exited and been reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _start_guarded(r: ForkserverRunner) -> bool | None:
    """start() in a thread; None if it is still blocked after the guard."""
    box: list[bool] = []
    t = threading.Thread(target=lambda: box.append(r.start()), daemon=True)
    t.start()
    t.join(_JOIN_GUARD_S)
    return box[0] if box else None


def test_regression_start_hang(fake_loader, monkeypatch):
    """NoHang: a loader that never sends READY must not block start() forever."""
    env, pids = fake_loader
    monkeypatch.setattr(forkserver, "_START_DEADLINE", 0.5)
    r = ForkserverRunner("/fake/target", env=env("silent"))
    try:
        assert _start_guarded(r) is False
        assert r._proc is None
        assert all(_gone(p) for p in pids())
    finally:
        r.stop()


def test_regression_start_leak(fake_loader):
    """LiveLoaderReady: a failed handshake must not leave the loader running."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("bogus"))
    try:
        assert _start_guarded(r) is False
        assert r._proc is None and not r._ready
        assert pids() and all(_gone(p) for p in pids())
    finally:
        r.stop()


def test_start_ok_control(fake_loader):
    """Control: a well-behaved loader starts and runs (the fake is not broken)."""
    env, _pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("ok"))
    try:
        assert _start_guarded(r) is True
        assert r.run_one(b"x")[0] == _FAKE_RC
    finally:
        r.stop()


def _late_runner(env, late_s: float, monkeypatch) -> ForkserverRunner:
    monkeypatch.setattr(forkserver, "_LOADER_GRACE", 0.1)
    return ForkserverRunner("/fake/target", timeout=0.2, env=env("late", FAKE_LATE_S=str(late_s)))


def test_retune_prompt_control(fake_loader, monkeypatch):
    """Control: a prompt TIMEOUT_OK keeps the same loader."""
    env, pids = fake_loader
    r = _late_runner(env, 0.0, monkeypatch)
    try:
        assert r.start()
        assert r.set_timeout(0.3) is True
        assert len(pids()) == 1
        assert r.run_one(b"x")[0] == _FAKE_RC
    finally:
        r.stop()


def test_regression_retune_desync(fake_loader, monkeypatch):
    """NoDesync: a late TIMEOUT_OK must not be read as the next RC header."""
    env, pids = fake_loader
    late_s = 0.8
    r = _late_runner(env, late_s, monkeypatch)
    try:
        assert r.start()
        assert r.set_timeout(0.3) is False
        time.sleep(late_s)  # the stale reply, if any, is now in the pipe
        assert r.run_one(b"x")[0] == _FAKE_RC
        assert _gone(pids()[0])
    finally:
        r.stop()


class _RecordingBackoff:
    """Backoff double: records failures, never sleeps."""

    def __init__(self):
        self.failures = []

    def started(self):
        return None

    def failed(self, how):
        self.failures.append(how)
        return 0.0


def test_regression_retune_backoff(fake_loader, monkeypatch):
    """The set_timeout() respawn is paced by --respawn-backoff like run_one's."""
    env, _pids = fake_loader
    r = _late_runner(env, 0.8, monkeypatch)
    backoff = _RecordingBackoff()
    try:
        assert r.start()
        r.attach_backoff(backoff)
        assert r.set_timeout(0.3) is False
        assert backoff.failures == [forkserver.Failure.DEATH]
    finally:
        r.stop()


def test_retune_backoff_control(fake_loader, monkeypatch):
    """Control: a prompt reply respawns nothing, so records no failure."""
    env, _pids = fake_loader
    r = _late_runner(env, 0.0, monkeypatch)
    backoff = _RecordingBackoff()
    try:
        assert r.start()
        r.attach_backoff(backoff)
        assert r.set_timeout(0.3) is True
        assert backoff.failures == []
    finally:
        r.stop()


def test_regression_respawn_eagain(fake_loader, monkeypatch):
    """NoUncaught: a respawn whose Popen raises reports -2 instead of escaping run_one."""
    env, _pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("ok"))
    try:
        assert r.start()
        r._proc.kill()
        r._proc.wait()

        def eagain(*_a, **_k):
            raise OSError(11, "Resource temporarily unavailable")

        monkeypatch.setattr(forkserver.subprocess, "Popen", eagain)
        assert r.run_one(b"x") == (-2, "")
    finally:
        r.stop()


def test_regression_stderr_short(fake_loader, monkeypatch, tmp_path):
    """NoDesync: a stderr payload cut by the deadline must not become the next header."""
    env, _pids = fake_loader
    late_s = 0.8
    monkeypatch.setattr(forkserver, "_LOADER_GRACE", 0.1)
    loader_env = env("slowerr", FAKE_LATE_S=str(late_s), FAKE_ONCE=str(tmp_path / "once"))
    r = ForkserverRunner("/fake/target", timeout=0.2, env=loader_env)
    try:
        assert r.start()
        assert r.run_one(b"x")[0] == _FAKE_RC
        time.sleep(late_s)  # the payload tail, if the loader was kept, is now in the pipe
        assert r.run_one(b"y")[0] == _FAKE_RC
    finally:
        r.stop()


# -- Sourcery review of PRs #500 / #502 ------------------------------------------


def test_regression_start_timeout_is_configurable(fake_loader):
    """A slow-but-valid target can get a longer (or shorter) READY deadline."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("silent"), start_timeout=0.3)
    try:
        t0 = time.monotonic()
        assert _start_guarded(r) is False
        assert time.monotonic() - t0 < _JOIN_GUARD_S / 2
        assert all(_gone(p) for p in pids())
    finally:
        r.stop()


def test_regression_handshake_read_error(fake_loader, monkeypatch):
    """An OSError reading READY abandons the loader instead of escaping start()."""
    env, pids = fake_loader

    def broken(self, deadline):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(forkserver.PipeReader, "readline", broken)
    r = ForkserverRunner("/fake/target", env=env("ok"))
    try:
        assert _start_guarded(r) is False
        assert r._proc is None  # abandoned (the loader may die before logging its pid)
        assert all(_gone(p) for p in pids())
    finally:
        r.stop()


def test_regression_failed_start_memfd(fake_loader):
    """stop() after a failed start still closes the runner's own memfd."""
    env, _pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("bogus"))
    assert _start_guarded(r) is False
    assert r._memfd is not None
    r.stop()
    assert r._memfd is None


def test_regression_failed_start_kills_children(fake_loader):
    """A failed start reaps the loader's process group, not just the loader."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", env=env("child"))
    try:
        assert _start_guarded(r) is False
        deadline = time.monotonic() + 5
        while len(pids()) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(pids()) >= 2
        while not all(_gone(p) for p in pids()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert all(_gone(p) for p in pids())
    finally:
        r.stop()


def test_regression_abandon_wait_bounded(fake_loader, monkeypatch):
    """_abandon() waits with a timeout: an unreapable loader cannot block forever."""
    env, _pids = fake_loader
    seen = []
    real_wait = forkserver.subprocess.Popen.wait

    def wait(self, timeout=None):
        seen.append(timeout)
        return real_wait(self, timeout)

    monkeypatch.setattr(forkserver.subprocess.Popen, "wait", wait)
    r = ForkserverRunner("/fake/target", env=env("bogus"))
    try:
        assert _start_guarded(r) is False
        assert seen and all(t is not None for t in seen)
    finally:
        r.stop()


def test_regression_unexpected_retune_reply(fake_loader):
    """A malformed TIMEOUT reply replaces the loader instead of keeping it ready."""
    env, pids = fake_loader
    r = ForkserverRunner("/fake/target", timeout=0.2, env=env("badretune"))
    try:
        assert r.start()
        first = pids()[0]
        assert r.set_timeout(0.3) is False
        assert _gone(first)
        assert r.run_one(b"x")[0] == _FAKE_RC
    finally:
        r.stop()


def _slowerr(env, tmp_path, monkeypatch, late_s=0.8):
    monkeypatch.setattr(forkserver, "_LOADER_GRACE", 0.1)
    loader_env = env("slowerr", FAKE_LATE_S=str(late_s), FAKE_ONCE=str(tmp_path / "once"))
    return ForkserverRunner("/fake/target", timeout=0.2, env=loader_env)


def test_regression_short_stderr_kept(fake_loader, monkeypatch, tmp_path):
    """The part of a cut stderr payload that arrived is returned, for crash parsing."""
    env, _pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    try:
        assert r.start()
        assert r.run_one(b"x") == (_FAKE_RC, "abcd")
    finally:
        r.stop()


def test_regression_respawn_deferred(fake_loader, monkeypatch, tmp_path):
    """No loader starts inside the call that cut short (its constructors would
    write coverage into this input's map); the next run_one starts one."""
    env, pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    try:
        assert r.start()
        r.run_one(b"x")
        assert len(pids()) == 1 and _gone(pids()[0])
        assert r.run_one(b"y")[0] == _FAKE_RC
        assert len(pids()) == 2
    finally:
        r.stop()


def test_regression_failed_respawn_retried(fake_loader, monkeypatch, tmp_path):
    """A respawn that fails once is retried by a later run_one, not left dead."""
    env, _pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    real = forkserver.subprocess.Popen
    fails = [1]

    def flaky(*a, **k):
        if fails:
            fails.pop()
            raise OSError(11, "Resource temporarily unavailable")
        return real(*a, **k)

    try:
        assert r.start()
        r.run_one(b"x")
        monkeypatch.setattr(forkserver.subprocess, "Popen", flaky)
        assert r.run_one(b"y") == (-2, "")
        assert r.run_one(b"z")[0] == _FAKE_RC
    finally:
        r.stop()


def test_regression_no_respawn_after_stop(fake_loader, monkeypatch, tmp_path):
    """After stop(), a pending respawn never starts a loader nobody tracks."""
    env, pids = fake_loader
    r = _slowerr(env, tmp_path, monkeypatch)
    assert r.start()
    r.run_one(b"x")
    r.stop()
    assert r.run_one(b"y") == (-2, "")
    assert len(pids()) == 1
