"""Bench arms for the solver A/B: `--path-negation` and `--enable-smt-z3` (concolic)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

from bench_paired import ARM_BASELINES, ARMS  # noqa: E402

from fuzzer_tool.cli import commands  # noqa: E402

# arm -> (CLI flag, Namespace attribute it sets)
_ARMS = {
    "path-negation": ("--path-negation", "path_negation"),
    "smt-concolic": ("--enable-smt-z3", "enable_smt_z3"),
}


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


@pytest.mark.parametrize("arm", _ARMS)
def test_arm_sets_its_flag(monkeypatch, arm):
    _, attr = _ARMS[arm]
    assert ARM_BASELINES[arm] == "baseline"
    assert getattr(_parse(monkeypatch, ARMS[arm]), attr) is True


@pytest.mark.parametrize("arm", _ARMS)
def test_falsify_baseline_leaves_it_off(monkeypatch, arm):
    _, attr = _ARMS[arm]
    assert not getattr(_parse(monkeypatch, ARMS["baseline"]), attr)


@pytest.mark.parametrize("arm", _ARMS)
def test_adversarial_arm_is_one_flag(arm):
    """Single-variable: the arm is its baseline plus exactly its flag."""
    flag, _ = _ARMS[arm]
    assert ARMS[arm] == [*ARMS[ARM_BASELINES[arm]], flag]


def test_concolic_is_the_default_mode(monkeypatch):
    """smt-concolic tests concolic only while it is --mod-solving's default."""
    assert _parse(monkeypatch, ARMS["smt-concolic"]).mod_solving == "concolic"
