"""_close_streams must free each pipe fd number exactly once.

It ran ``os.close(fd)`` and then ``stream.close()``, whose FileIO closed the
same number again. ``PersistentSubprocess.__del__`` reaches it from the GC at
any point, so another thread's ``pipe()`` could take the number between the
two closes and lose it to the second: CI saw ``EBADF`` in ``subprocess.run``
inside ``MutantSet.build``'s compile pool (base 94f27f1, test (3.11)).

The race is scripted, not waited for: after every real ``os.close`` the test
opens a pipe at once, as the other thread would, and checks that it survives.
"""

import os
import subprocess

from fuzzer_tool.adapters import persistent_subprocess as ps


def _proc() -> subprocess.Popen:
    return subprocess.Popen(
        ["cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )


def _alive(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def _ident(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return (st.st_dev, st.st_ino)


def _intact(fd: int, ident: tuple[int, int]) -> bool:
    """fd still names the pipe it was opened on (a reused number does not count)."""
    return _alive(fd) and _ident(fd) == ident


def _close_with_racing_pipes(monkeypatch, proc) -> list[tuple[int, tuple[int, int]]]:
    """Run _close_streams; after each os.close another 'thread' grabs a pipe."""
    victims: list[tuple[int, tuple[int, int]]] = []
    real_close = os.close

    def close_then_reuse(fd: int) -> None:
        real_close(fd)
        victims.extend((v, _ident(v)) for v in os.pipe())

    monkeypatch.setattr(ps.os, "close", close_then_reuse)
    proc.kill()
    proc.wait()
    ps._close_streams(proc)
    monkeypatch.undo()
    return victims


def _release(victims) -> list[int]:
    """Close the victims still intact; return the fd numbers that were not."""
    lost = [fd for fd, ident in victims if not _intact(fd, ident)]
    for fd, ident in victims:
        if _intact(fd, ident):
            os.close(fd)
    return lost


def test_control_racing_pipe_survives_a_single_close():
    """The oracle: one close of a number, then reuse, leaves the new pipe intact."""
    r, w = os.pipe()
    os.close(r)
    victims = [(v, _ident(v)) for v in os.pipe()]
    os.close(w)
    assert _release(victims) == []


def test_control_double_close_is_detected():
    """The oracle can fail: closing the number again kills the reusing pipe."""
    r, w = os.pipe()
    os.close(r)
    victims = [(v, _ident(v)) for v in os.pipe()]
    os.close(r)  # the stale second close
    os.close(w)
    assert _release(victims) == [r]


def test_regression_close_streams_never_closes_a_reused_fd(monkeypatch):
    victims = _close_with_racing_pipes(monkeypatch, _proc())
    assert _release(victims) == []


def test_close_streams_releases_every_pipe():
    """Falsification: the proc's pipe fds are all closed afterwards, none leaked."""
    proc = _proc()
    fds = [s.fileno() for s in (proc.stdin, proc.stdout, proc.stderr)]
    proc.kill()
    proc.wait()
    ps._close_streams(proc)
    assert not any(_alive(fd) for fd in fds)
    assert all(s.closed for s in (proc.stdin, proc.stdout, proc.stderr))


def test_close_streams_drops_buffered_stdin_quietly():
    """Adversarial: unflushed stdin to a dead loader closes without EPIPE."""
    proc = _proc()
    proc.stdin.write(b"QUIT\n")  # buffered, never flushed
    proc.kill()
    proc.wait()
    ps._close_streams(proc)
    assert proc.stdin.closed
