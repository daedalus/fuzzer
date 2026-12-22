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

import pytest

from fuzzer_tool.services.ptrace_coverage import PtraceCoverage
from fuzzer_tool.services.runner import TargetRunner

pytestmark = pytest.mark.skipif(platform.machine() != "x86_64", reason="ptrace runner is x86-64")

_REAL_EXECV = os.execv


@pytest.fixture
def gc_at_exec(tmp_path, monkeypatch):
    """File the forked child writes gc.isenabled() to, right before its exec.

    No collection is forced: in a full-suite worker one hangs the child on
    the finalizers it inherits (300 s timeout on CI).
    """
    mark = tmp_path / "gc_at_exec"

    def execv(path, argv):
        mark.write_text(str(gc.isenabled()))
        _REAL_EXECV(path, argv)

    monkeypatch.setattr(os, "execv", execv)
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


def _run(tmp_path) -> tuple[int, str]:
    return TargetRunner(_FakeFuzzer(_script(tmp_path, "exit 3")))._run_target_ptrace(b"data")


def test_regression_ptrace_child_no_gc(tmp_path, gc_at_exec):
    assert _run(tmp_path) == (3, "")
    assert gc_at_exec.read_text() == "False"


def test_control_child_inherits_gc(tmp_path, gc_at_exec, monkeypatch):
    """Falsification: without the switch, the child reaches exec with GC on."""
    monkeypatch.setattr(gc, "disable", lambda: None)

    _run(tmp_path)

    assert gc_at_exec.read_text() == "True"


def test_parent_keeps_gc(tmp_path):
    """The switch is the child's: the fuzzer still collects."""
    _run(tmp_path)

    assert gc.isenabled()
