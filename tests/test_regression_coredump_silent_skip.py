"""Regression: a --save-core dump that yields no core always says why.

TLC (tools/tla_extract.py coredump_trigger, NoSilentSkip) found the path: the child
replays the novel crash but exits without a signal and writes nothing to stderr, so
``_dump_crash_core`` returned without a word and ``crashes: N`` sat next to
``coredumps: 0`` with no hint (the very symptom the ``[!coredump]`` line exists for).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fuzzer_tool.adapters import coredump
from fuzzer_tool.services.fuzzer import Fuzzer


def _dump(monkeypatch, tmp_path, capsys, result) -> str:
    monkeypatch.setattr(coredump, "run_exec_no_guard", lambda **_: result)
    f = SimpleNamespace(crashes_dir=tmp_path, target="/bin/true", timeout=1, coredump_count=0)
    Fuzzer._dump_crash_core(f, b"seed", "crash_1_sig_signal11")
    assert f.coredump_count == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("stderr", ["", "   \n"])
def test_clean_exit_with_empty_stderr_still_prints_a_reason(monkeypatch, tmp_path, capsys, stderr):
    out = _dump(monkeypatch, tmp_path, capsys, (False, None, stderr))
    assert "[!coredump] no core for crash_1_sig_signal11.bin" in out
    assert "without a signal death" in out


def test_child_log_is_still_the_reason_when_there_is_one(monkeypatch, tmp_path, capsys):
    out = _dump(monkeypatch, tmp_path, capsys, (False, None, "timeout after 4s (target hung)\n"))
    assert "timeout after 4s (target hung)" in out
