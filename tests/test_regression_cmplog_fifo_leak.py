"""Regression: cmplog FIFO drain leaks and the 1024-fd select() ceiling (CI 2026-12-03).

- A ``CmplogCollector`` dropped without ``stop()`` kept its ``_FifoDrain``
  alive through the daemon thread's bound ``_run``: 2 fds, a thread and the
  FIFO file per collector, forever. Tests that build a ``Fuzzer`` and never
  run it pushed CI past fd 1024.
- ``_FifoDrain._poll`` used ``select.select``, which raises ``ValueError`` for
  fd >= FD_SETSIZE (1024): the drain thread died and every record was lost.
"""

from __future__ import annotations

import errno
import gc
import os
import resource
import select

import pytest

from fuzzer_tool.adapters.fd_wait import wait_readable
from fuzzer_tool.core import cmplog

_JOIN = 5.0  # generous: the thread exits within one poll interval once stopped
_FD_SETSIZE = 1024  # glibc select() ceiling
_ALIVE_S = 0.5  # several poll intervals: a dead-on-arrival thread is gone by then
_PAYLOAD = b"CMP 1 2\n"


def _fd_open(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def _collector(tmp_path) -> cmplog.CmplogCollector:
    c = cmplog.CmplogCollector(workdir=str(tmp_path), fifo_sink=True)
    c._ensure_log_path()
    return c


def test_regression_dropped_collector_stops_fifo_drain(tmp_path):
    c = _collector(tmp_path)
    drain = c._fifo
    thread, path = drain._thread, drain.path
    fds = (drain._rfd, drain._keepalive_wfd)

    del c, drain
    gc.collect()
    thread.join(_JOIN)

    assert not thread.is_alive()
    assert not any(_fd_open(fd) for fd in fds)
    assert not os.path.exists(path)


def test_live_collector_keeps_drain_running(tmp_path):
    """Falsification: only the owner's death stops the drain, not gc alone."""
    c = _collector(tmp_path)
    gc.collect()

    assert c._fifo._thread.is_alive()
    assert all(_fd_open(fd) for fd in (c._fifo._rfd, c._fifo._keepalive_wfd))
    c.stop()


def test_stop_then_drop_is_quiet(tmp_path):
    """Adversarial: stop() then collection must not close the drain twice."""
    c = _collector(tmp_path)
    thread = c._fifo._thread
    c.stop()
    thread.join(_JOIN)

    del c
    gc.collect()
    assert not thread.is_alive()


@pytest.fixture
def high_fds():
    """Occupy the low fd numbers so the next fds land above FD_SETSIZE."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft <= _FD_SETSIZE + 64:
        pytest.skip(f"RLIMIT_NOFILE {soft} too low to cross FD_SETSIZE")

    hog = [os.open(os.devnull, os.O_RDONLY) for _ in range(_FD_SETSIZE + 8)]
    yield
    for fd in hog:
        os.close(fd)


def test_regression_drain_survives_fd_above_fd_setsize(tmp_path, high_fds):
    d = cmplog._FifoDrain(str(tmp_path / "high.fifo"))
    assert d._rfd >= _FD_SETSIZE  # premise: the select() ceiling is crossed

    d._thread.join(_ALIVE_S)
    assert d._thread.is_alive()

    wfd = os.open(d.path, os.O_WRONLY | os.O_NONBLOCK)
    os.write(wfd, _PAYLOAD)
    os.close(wfd)
    assert d.drain() == _PAYLOAD
    d.close()


class TestWaitReadable:
    """``wait_readable`` keeps select()'s single-fd contract past FD_SETSIZE."""

    def test_matches_select_below_fd_setsize(self):
        """Control: same answer as select() where select() still works."""
        r, w = os.pipe()
        try:
            assert wait_readable(r, 0) is bool(select.select([r], [], [], 0)[0])
            os.write(w, _PAYLOAD)
            assert wait_readable(r, 0) is bool(select.select([r], [], [], 0)[0])
        finally:
            os.close(r)
            os.close(w)

    def test_regression_readable_above_fd_setsize(self, high_fds):
        r, w = os.pipe()
        try:
            assert r >= _FD_SETSIZE
            assert wait_readable(r, 0) is False
            os.write(w, _PAYLOAD)
            assert wait_readable(r, 0) is True
        finally:
            os.close(r)
            os.close(w)

    def test_closed_fd_raises_ebadf(self):
        """Adversarial: a closed fd must raise like select(), not time out."""
        r, w = os.pipe()
        os.close(r)
        os.close(w)
        with pytest.raises(OSError) as e:
            wait_readable(r, 0)
        assert e.value.errno == errno.EBADF

    def test_negative_fd_raises_value_error(self):
        with pytest.raises(ValueError):
            wait_readable(-1, 0)
