"""Wait for a process to exit, by event, with a deadline.

SIGKILL lands asynchronously: right after ``killpg`` returns, a descendant
can still show as running in /proc, longer on a loaded box (xdist, 2-vCPU
CI). A pidfd turns readable on exit, so this waits for the event instead of
sampling /proc once.
"""

from __future__ import annotations

import os
import select

KILL_DEADLINE_S = 5.0
"""How long a SIGKILLed process may take to be seen dead."""


def exits(pid: int, deadline_s: float = KILL_DEADLINE_S) -> bool:
    """True once *pid* exits (zombie counts), waiting at most *deadline_s*."""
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
