"""``bench_paired analyse --by-target``: target-stratified CMH line per arm.

The pooled Fisher row mixes targets; CMH over the same per-target tables
asks whether the arm beats the baseline *within* targets (AB_LEDGER
cluster rule). Expected tables are rebuilt by hand from W/L/T, not via
``compare``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

from bench_paired import _target_cmh, _target_results, cmd_analyse  # noqa: E402

from fuzzer_tool.core.exact_tests import cmh_test


def _rows(arm: str, target: str, edges: list[int]) -> list[dict]:
    return [
        {"arm": arm, "target": target, "seed": s, "rep": 0, "edges": e, "coverage_attached": True}
        for s, e in enumerate(edges)
    ]


def _table(wins: int, losses: int, ties: int) -> tuple[int, int, int, int]:
    # The Fisher row's table: [[wins, ties + losses], [losses, ties + wins]].
    return (wins, ties + losses, losses, ties + wins)


def test_control_identical_arm_is_null():
    # Rule 46: the baseline against a copy of itself is all ties: no evidence.
    base = _rows("base", "T1", [1, 2, 3]) + _rows("base", "T2", [4, 5, 6])
    copy = [dict(r, arm="A") for r in base]
    cmh = _target_cmh(_target_results(base, {"A": copy}, "edges"))
    assert cmh["A"].stat == 0.0
    assert cmh["A"].p == 1.0


def test_matches_hand_tables():
    # T1: A wins 6, loses 0, ties 2.  T2: A wins 1, loses 3, ties 4.
    base = _rows("base", "T1", [1] * 8) + _rows("base", "T2", [1] * 8)
    a = _rows("A", "T1", [2] * 6 + [1] * 2) + _rows("A", "T2", [2] + [0] * 3 + [1] * 4)
    cmh = _target_cmh(_target_results(base, {"A": a}, "edges"))
    expected = cmh_test([_table(6, 0, 2), _table(1, 3, 4)])
    assert cmh["A"] == expected
    assert cmh["A"].sign == 1


def test_falsification_opposite_targets_cancel():
    # A wins every cell on T1 and loses every cell on T2: no within-target
    # direction survives stratification.
    base = _rows("base", "T1", [1] * 8) + _rows("base", "T2", [1] * 8)
    a = _rows("A", "T1", [2] * 8) + _rows("A", "T2", [0] * 8)
    assert _target_cmh(_target_results(base, {"A": a}, "edges"))["A"].stat == 0.0


def test_adversarial_no_results():
    assert _target_cmh([]) == {}


def test_analyse_prints_cmh(tmp_path, capsys):
    paths = []
    for arm, r in {"base": _rows("base", "T1", [1] * 8), "A": _rows("A", "T1", [2] * 8)}.items():
        p = tmp_path / f"{arm}.json"
        p.write_text(json.dumps(r))
        paths.append(str(p))
    args = argparse.Namespace(
        files=paths, baseline="base", metric="edges", by_target=True, risk_matrix=False
    )

    assert cmd_analyse(args) == 0
    assert "CMH over targets" in capsys.readouterr().out
