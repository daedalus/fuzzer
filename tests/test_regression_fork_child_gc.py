"""Regression: the garbage collector ran in a forked child before its exec.

A full collection of a big heap takes over a second (every page is copied on
write) and runs the parent's finalizers. The ptrace start cap is 1 s, so the
exec was dropped as (-2, "exec timeout"); CI hit it in
test_regression_ptrace_stderr.py.
"""

from __future__ import annotations

import gc
import os
import platform
import time

import pytest

from fuzzer_tool.services.ptrace_coverage import PtraceCoverage
from fuzzer_tool.services.runner import _INITIAL_STOP_TIMEOUT, TargetRunner

_REAL_FORK = os.fork


class _Garbage:
    """A cycle whose finalizer, in a forked child, leaves a mark and stalls it."""

    def __init__(self, mark) -> None:
        self._cycle = self
        self._mark = str(mark)
        self._pid = os.getpid()

    def rearm(self) -> None:
        self._pid = -1

    def __del__(self) -> None:
        if self._pid != -1:
            return
        os.close(os.open(self._mark, os.O_CREAT | os.O_WRONLY))
        time.sleep(3 * _INITIAL_STOP_TIMEOUT)


@pytest.fixture
def collecting_fork(tmp_path, monkeypatch):
    """os.fork whose child holds garbage and collects on its next allocations."""
    mark = tmp_path / "finalizer_ran"

    def fork() -> int:
        pid = _REAL_FORK()
        if pid == 0:
            _Garbage(mark).rearm()
            gc.set_threshold(1)
        return pid

    monkeypatch.setattr(os, "fork", fork)
    return mark


def _script(tmp_path, body: str) -> str:
    path = tmp_path / "target.sh"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return str(path)


class _FakeFuzzer:
    def __init__(self, target: str):
        self.ptrace_cov = PtraceCoverage(target)
        self.target = target
        self.timeout = 5
        self._last_child_pid = None
        self._last_fault_addr = None
        self._last_regs = {}
        self._perf_counters = None


def test_control_fork_does_collect(collecting_fork):
    """Falsification: a plain child on this fork does run the finalizer."""
    pid = os.fork()
    if pid == 0:
        gc.collect()
        os._exit(0)
    os.waitpid(pid, 0)

    assert collecting_fork.exists()


@pytest.mark.skipif(platform.machine() != "x86_64", reason="ptrace runner is x86-64")
def test_regression_ptrace_child_no_gc(tmp_path, collecting_fork):
    runner = TargetRunner(_FakeFuzzer(_script(tmp_path, "exit 3")))

    assert runner._run_target_ptrace(b"data") == (3, "")
    assert not collecting_fork.exists()


@pytest.mark.skipif(platform.machine() != "x86_64", reason="ptrace runner is x86-64")
def test_parent_keeps_gc(tmp_path):
    """The switch is the child's: the fuzzer still collects."""
    TargetRunner(_FakeFuzzer(_script(tmp_path, "exit 0")))._run_target_ptrace(b"data")

    assert gc.isenabled()
