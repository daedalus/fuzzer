"""Bench arms for the impossible-differential pruning A/B (`--impossible-prune`)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

from bench_paired import ARM_BASELINES, ARMS  # noqa: E402

from fuzzer_tool.cli import commands  # noqa: E402

_ARM = "impossible-prune"


def _parse(monkeypatch, flags: list[str]):
    """Run the real ``main()`` parser and return the Namespace it built."""
    captured: dict[str, object] = {}

    def _spy(args):
        captured["args"] = args
        return 0

    monkeypatch.setattr(commands, "cmd_fuzz", _spy)
    monkeypatch.setattr(sys, "argv", ["fuzzer-tool", "fuzz", "/bin/true", *flags])
    assert commands.main() == 0
    return captured["args"]


def test_arm_sets_impossible_prune(monkeypatch):
    assert ARM_BASELINES[_ARM] == "baseline"
    assert _parse(monkeypatch, ARMS[_ARM]).impossible_prune is True


def test_falsify_baseline_leaves_it_off(monkeypatch):
    assert _parse(monkeypatch, ARMS["baseline"]).impossible_prune is False


def test_adversarial_arm_is_one_flag():
    """Single-variable: the arm is its baseline plus exactly this flag."""
    assert ARMS[_ARM] == [*ARMS[ARM_BASELINES[_ARM]], "--impossible-prune"]
