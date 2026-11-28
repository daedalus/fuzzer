"""The teardown snapshot must not wait on a lock, and must reap pre-setsid children.

``_kill_children`` runs as a signal handler on the main thread. Another thread
holding ``_TRACKED_PIDS_LOCK`` (or a non-reentrant lock) must not stall it.
"""

import subprocess
import threading

from fuzzer_tool.adapters import process as p


def test_regression_child_pids_does_not_take_the_lock():
    p._track(4243)
    held, release, result = threading.Event(), threading.Event(), []

    def holder():
        with p._TRACKED_PIDS_LOCK:
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    try:
        assert held.wait(5)
        w = threading.Thread(target=lambda: result.append(p._child_pids()))
        w.start()
        w.join(3)  # a lock-taking snapshot would block until release
        assert not w.is_alive(), "_child_pids blocked on the pid lock"
        assert 4243 in result[0]
    finally:
        release.set()
        t.join()
        p._untrack(4243)


def test_regression_is_live_direct_child():
    proc = subprocess.Popen(["sleep", "30"])
    try:
        assert p._is_live_direct_child(proc.pid) is True
        assert p._is_live_direct_child(1) is False  # init is not our child
    finally:
        proc.kill()
        proc.wait()
    assert p._is_live_direct_child(proc.pid) is False  # reaped
