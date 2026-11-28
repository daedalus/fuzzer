"""Regression: ``_FifoDrain`` fd lifecycle, found by its TLA+ model (fifo_drain).

- close() closed both fds after ``join(timeout=1.0)`` even with the drain thread
  still alive; its next select/read then hit a recycled fd number (NoFdUseAfterClose).
- A second close(), or a drain() after close(), touched the recycled numbers too.
- A failed os.open or Thread.start in __init__ leaked the FIFO and its fds (SetupCleanup).
"""

from __future__ import annotations

import errno
import os
import threading

import pytest

from fuzzer_tool.core import cmplog

_JOIN = 5.0  # generous: the thread exits within one 0.2 s select once released


def _fd_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


@pytest.fixture
def fifo(tmp_path):
    return str(tmp_path / "cmplog.fifo")


def test_regression_close_leaves_fds_to_live_reader(fifo, monkeypatch):
    """The thread cannot exit while we hold its lock: close() must not close its fds."""
    d = cmplog._FifoDrain(fifo)
    fds = (d._rfd, d._keepalive_wfd)
    thread = d._thread
    monkeypatch.setattr(thread, "join", lambda timeout=None: threading.Thread.join(thread, 0.05))

    with d._lock:
        d.close()
        assert thread.is_alive()
        assert all(map(_fd_open, fds))

    threading.Thread.join(thread, _JOIN)
    assert not thread.is_alive()
    assert not any(map(_fd_open, fds))
    assert (d._rfd, d._keepalive_wfd) == (-1, -1)


def test_regression_close_twice_spares_reused_fds(fifo):
    d = cmplog._FifoDrain(fifo)
    fds = (d._rfd, d._keepalive_wfd)
    null = os.open(os.devnull, os.O_RDONLY)  # before close(): not on a recycled number
    d.close()

    # Another component now owns the recycled numbers.
    try:
        for fd in fds:
            os.dup2(null, fd)
        d.close()
        assert all(map(_fd_open, fds))
    finally:
        for fd in (*fds, null):
            os.close(fd)


def test_regression_drain_after_close_reads_nothing(fifo):
    d = cmplog._FifoDrain(fifo)
    rfd = d._rfd
    r, w = os.pipe()  # before close(): not on the recycled number
    os.set_blocking(r, False)  # the bug's sweep reads until EAGAIN; never hang on it
    d.close()

    try:
        os.dup2(r, rfd)
        os.write(w, b"x")
        assert d.drain() == b""
        assert os.read(rfd, 1) == b"x"  # the new owner's byte was not stolen
    finally:
        for fd in (r, w, rfd):
            os.close(fd)


def _fail_second_open(monkeypatch, opened: list[int]) -> None:
    real = os.open

    def fake(path, flags, *args):
        if opened:
            raise OSError(errno.EMFILE, "Too many open files")
        opened.append(real(path, flags, *args))
        return opened[-1]

    monkeypatch.setattr(cmplog.os, "open", fake)


def _fail_start(monkeypatch, opened: list[int]) -> None:
    real = os.open

    def track(path, flags, *args):
        opened.append(real(path, flags, *args))
        return opened[-1]

    def start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(cmplog.os, "open", track)
    monkeypatch.setattr(cmplog.threading.Thread, "start", start)


@pytest.mark.parametrize(
    ("fail", "exc"), [(_fail_second_open, OSError), (_fail_start, RuntimeError)]
)
def test_regression_ctor_failure_cleans_up(fifo, monkeypatch, fail, exc):
    opened: list[int] = []
    fail(monkeypatch, opened)

    with pytest.raises(exc):
        cmplog._FifoDrain(fifo)

    monkeypatch.undo()
    leaked = [fd for fd in opened if _fd_open(fd)]
    for fd in leaked:  # hygiene when the bug is present
        os.close(fd)
    assert opened
    assert not leaked
    assert not os.path.exists(fifo)
