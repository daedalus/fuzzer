"""Single-fd readiness wait without select()'s FD_SETSIZE ceiling.

``select.select`` raises ``ValueError`` for any fd >= 1024, so a process with
many open files (a long test session, a fuzzer holding SHM and pipes) loses
every reader that waits with it. ``wait_readable`` keeps select()'s contract
for one fd on top of ``poll``; the TLA+ extractor models it as ``Select``.
"""

from __future__ import annotations

import errno
import os
import select


def wait_readable(fd: int, timeout_ms: int) -> bool:
    """Wait up to *timeout_ms* for *fd* to be readable, as ``select([fd], [], [], t)``.

    Raises ``ValueError`` for a negative fd and ``OSError(EBADF)`` for a closed
    one, like select(). Example: ``wait_readable(r, 200)`` -> False on timeout.
    """
    if fd < 0:
        raise ValueError(f"file descriptor cannot be a negative integer ({fd})")

    poller = select.poll()
    poller.register(fd, select.POLLIN)
    events = poller.poll(timeout_ms)

    # poll reports a closed fd as POLLNVAL; select raises EBADF.
    if events and events[0][1] & select.POLLNVAL:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))
    return bool(events)
