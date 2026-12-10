"""GDB crash replay runs beside the fuzz loop, not inside save_crash.

A novel crash used to block the loop for one gdb run (~2 s on fuzzgoat ASAN,
31% of fuzz_one over 10k execs). The report is written at once without the
GDB section; the queue polls gdb at maintenance ticks and rewrites the .txt
and .json when it exits.

A fake ``gdb`` on PATH prints a fixed crash and waits for a release file, so
"before" and "after" are observed deterministically, never by timing.
"""

from __future__ import annotations

import json
import os
import select
import stat
import subprocess
from pathlib import Path

import pytest

from fuzzer_tool.core.crash_metadata import CrashMetadata
from fuzzer_tool.services import corpus_manager as cm_service
from fuzzer_tool.services.corpus_manager import CorpusManager
from fuzzer_tool.services.crash_gdb import MAX_PENDING, CrashGdbQueue, TraceMode
from fuzzer_tool.services.fuzz_round import FuzzRound
from tests.test_crash_explain import ASAN_STDERR, _Fuzzer

GDB_MARK = "=== GDB crash replay ==="
FRAME = "#0  0x0000000000401136 in boom () at boom.c:3"
FAKE_GDB = """#!/bin/sh
echo run >> "{release}.runs"
sleep 60 &
echo $! > "{release}.child"
while [ ! -e "{release}" ]; do sleep 0.02; done
echo "Program received signal SIGSEGV, Segmentation fault."
echo "{frame}"
"""


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Install the fake gdb; touching the returned path lets it finish."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gate = tmp_path / "release"
    gdb = bindir / "gdb"
    gdb.write_text(FAKE_GDB.format(release=gate, frame=FRAME))
    gdb.chmod(gdb.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return gate


def _wired(tmp_path: Path, timeout: int = 10) -> tuple[_Fuzzer, CrashGdbQueue]:
    f = _Fuzzer(tmp_path, None)
    f._crash_gdb = CrashGdbQueue(f.target, f.crashes_dir, timeout)
    return f, f._crash_gdb


def _report(f: _Fuzzer, name: str) -> tuple[str, dict]:
    txt = (f.crashes_dir / f"{name}.txt").read_text()
    return txt, json.loads((f.crashes_dir / f"{name}.json").read_text())


def test_save_crash_returns_before_gdb_finishes(tmp_path, release):
    f, q = _wired(tmp_path)

    name = CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)

    txt, d = _report(f, name)
    assert GDB_MARK not in txt
    assert d["gdb_replay"] == ""
    assert q.pending == 1

    release.touch()
    q.close()

    txt, d = _report(f, name)
    assert GDB_MARK in txt and FRAME in txt
    assert FRAME in d["gdb_replay"]
    assert q.pending == 0


def test_tick_publishes_only_finished_jobs(tmp_path, release):
    f, q = _wired(tmp_path)
    name = CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)

    q.tick()
    assert GDB_MARK not in _report(f, name)[0]

    release.touch()
    q.close()
    assert GDB_MARK in _report(f, name)[0]


def test_falsify_without_queue_replay_stays_inline(tmp_path, release, monkeypatch):
    """No queue (partial fuzzer-likes): the old synchronous path still runs."""
    calls = []
    monkeypatch.setattr(cm_service, "_gdb_crash_replay", lambda f, d, rc: calls.append(rc) or "")
    f = _Fuzzer(tmp_path, None)

    CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)

    assert calls == [-11]


def test_adversarial_hung_gdb_is_killed(tmp_path, release):
    """Past the timeout gdb is killed; like the inline path, only the signal lands."""
    f, q = _wired(tmp_path, timeout=1)
    name = CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)

    q.close()  # release never touched: gdb hangs until the deadline

    txt, d = _report(f, name)
    assert FRAME not in txt
    assert "Signal: SIGSEGV" in d["gdb_replay"]
    assert q.pending == 0
    assert _exits(int(Path(f"{release}.child").read_text()), KILL_DEADLINE_S)


KILL_DEADLINE_S = 5.0
"""SIGKILL lands asynchronously; a loaded box (xdist) can lag past close()."""


def _exits(pid: int, deadline_s: float) -> bool:
    """True once *pid* exits (zombie counts), waiting at most *deadline_s*.

    A pidfd turns readable on exit, so this waits for the event, not a poll.
    """
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return True

    try:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        return bool(poller.poll(deadline_s * 1000))
    finally:
        os.close(fd)


def test_regression_exits_waits_for_late_kill():
    """A kill landing after the check started is still seen; a live pid is not."""
    proc = subprocess.Popen(["sleep", "60"])
    try:
        assert not _exits(proc.pid, 0.05)
        proc.kill()
        assert _exits(proc.pid, KILL_DEADLINE_S)
    finally:
        proc.kill()
        proc.wait()


def test_adversarial_evicted_crash_not_recreated(tmp_path, release):
    f, q = _wired(tmp_path)
    name = CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)
    for p in f.crashes_dir.glob(f"{name}.*"):
        p.unlink()

    release.touch()
    q.close()

    assert list(f.crashes_dir.glob(f"{name}.*")) == []


def test_queue_is_bounded(tmp_path, release):
    """Hard Rule 54: crashes past MAX_PENDING (live job included) are dropped."""
    f, q = _wired(tmp_path)
    for i in range(MAX_PENDING + 3):
        q.enqueue(CrashMetadata(), b"boom", -11, f"crash_{i}")

    assert q.pending == MAX_PENDING
    release.touch()
    q.close()
    assert q.pending == 0


def _runs(release: Path) -> int:
    return len(Path(f"{release}.runs").read_text().split())


def test_trace_report_reuses_the_sidecar_gdb_run(tmp_path, release):
    """--trace (default on) used to run gdb a second time, inline."""
    f, q = _wired(tmp_path)
    name = CorpusManager(f).save_crash(b"boom", -11, ASAN_STDERR)

    q.want_trace(b"boom", -11, name)
    release.touch()
    q.close()

    assert FRAME in (f.crashes_dir / f"{name}.trace").read_text()
    assert GDB_MARK in _report(f, name)[0]
    assert _runs(release) == 1


def test_trace_only_job_leaves_the_sidecar_alone(tmp_path, release):
    """A crash with no queued sidecar job (a smaller trigger) still gets its .trace."""
    f, q = _wired(tmp_path)
    q.enqueue(CrashMetadata(), b"other", -11, "crash_other")  # occupies the live slot
    (f.crashes_dir / "crash_x.bin").write_bytes(b"x")

    q.want_trace(b"x", -11, "crash_x")
    release.touch()
    q.close()

    assert FRAME in (f.crashes_dir / "crash_x.trace").read_text()
    assert not (f.crashes_dir / "crash_x.txt").exists()
    assert _runs(release) == 2


def test_trace_mode_is_an_enum():
    assert {m.name for m in TraceMode} == {"SIDECAR", "FULL"}


def test_round_hands_trace_to_the_queue():
    """Wiring: _on_crash defers the trace when the fuzzer has a queue."""
    import inspect

    src = inspect.getsource(FuzzRound._on_crash)
    assert "_crash_gdb" in src and "want_trace" in src


class _FakeReport:
    def __init__(self, base: str):
        self._base = base

    def sidecar_block(self) -> str:
        if self._base.startswith("bad"):
            raise ValueError("unparseable gdb output")
        return f"block {self._base}"


class _FakeJob:
    """A finished gdb run: poll() and wait() return its report at once."""

    def __init__(self, base: str):
        self._report = _FakeReport(base)

    def poll(self):
        return self._report

    def wait(self):
        return self._report


def _fake_queue(tmp_path, monkeypatch) -> tuple[CrashGdbQueue, list[str]]:
    q = CrashGdbQueue("t", tmp_path, timeout=5)
    published: list[str] = []
    monkeypatch.setattr(q, "_start", lambda job: _FakeJob(job.base))
    monkeypatch.setattr(q, "_publish_sidecar", lambda job, block: published.append(job.base))
    return q, published


def _meta() -> CrashMetadata:
    return CrashMetadata(target="t")


def test_regression_publish_error_does_not_escape_tick(tmp_path, monkeypatch):
    """A non-OSError from publishing escaped tick() into the fuzz loop and aborted the run."""
    q, published = _fake_queue(tmp_path, monkeypatch)
    q.enqueue(_meta(), b"a", -11, "bad_1")
    q.enqueue(_meta(), b"b", -11, "good_2")

    q.tick()  # publishes bad_1 (fails, logged), starts good_2
    q.tick()

    assert published == ["good_2"]
    assert q.pending == 0


def test_regression_publish_error_does_not_stop_close(tmp_path, monkeypatch):
    """Adversarial: close() must still finish every held job after one publish fails."""
    q, published = _fake_queue(tmp_path, monkeypatch)
    for base in ("bad_1", "good_2", "bad_3", "good_4"):
        q.enqueue(_meta(), b"x", -11, base)

    q.close()

    assert published == ["good_2", "good_4"]
    assert q.pending == 0


def test_regression_publish_failure_contained(tmp_path, release, monkeypatch):
    """A non-OSError from publishing escaped tick()/close() and stopped the drain (TLA+ NoUncaught)."""
    import fuzzer_tool.services.crash_gdb as crash_gdb

    def boom(*_a):
        raise ValueError("bad meta")

    monkeypatch.setattr(crash_gdb, "refresh_crash_report", boom)
    f, q = _wired(tmp_path)
    q.enqueue(CrashMetadata(), b"a", -11, "crash_a")
    q.enqueue(CrashMetadata(), b"b", -11, "crash_b")
    release.touch()

    q.close()

    assert q.pending == 0
    assert _runs(release) == 2
