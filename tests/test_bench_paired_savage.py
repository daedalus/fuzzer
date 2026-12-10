"""bench_paired ``analyse --regret savage``: Savage regret on edges, mixed minimax.

Regret per (target, seed) cell is ``1 - edges / best arm's edges``: scale-free
across targets and sensitive to the size of a gap, which head-to-head win
rate is not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

from bench_paired import (  # noqa: E402
    cmd_analyse,
    compute_risk_matrix,
    compute_savage_matrix,
    minimax_arm,
)


def _rows(arm: str, target: str, edges: list[int], rep: int = 0, ok: bool = True) -> list[dict]:
    return [
        {"arm": arm, "target": target, "seed": s, "rep": rep, "edges": e, "coverage_attached": ok}
        for s, e in enumerate(edges)
    ]


def _loaded() -> dict[str, list[dict]]:
    return {
        "B": _rows("B", "T1", [1, 1, 1]) + _rows("B", "T2", [9, 9, 1]),
        "A": _rows("A", "T1", [5, 5, 5]) + _rows("A", "T2", [1, 1, 5]),
    }


def test_savage_by_hand():
    risk = compute_savage_matrix(_loaded())

    assert risk["A"]["T1"] == 0.0
    assert risk["B"]["T1"] == pytest.approx(0.8)
    assert risk["A"]["T2"] == pytest.approx((8 / 9 + 8 / 9 + 0.0) / 3)
    assert risk["B"]["T2"] == pytest.approx(0.8 / 3)
    assert minimax_arm(risk)[0] == "A"


def test_savage_scale_free_across_targets():
    big = _loaded()
    big["B"] = _rows("B", "T1", [1, 1, 1]) + _rows("B", "T2", [9000, 9000, 1000])
    big["A"] = _rows("A", "T1", [5, 5, 5]) + _rows("A", "T2", [1000, 1000, 5000])

    got, want = compute_savage_matrix(big), compute_savage_matrix(_loaded())

    for arm in want:
        assert got[arm] == pytest.approx(want[arm])


def test_falsify_savage_sees_gap_size_h2h_does_not():
    near = {"A": _rows("A", "T", [100]), "B": _rows("B", "T", [99])}
    far = {"A": _rows("A", "T", [100]), "B": _rows("B", "T", [1])}

    assert compute_risk_matrix(near) == compute_risk_matrix(far)
    assert compute_savage_matrix(near)["B"]["T"] == pytest.approx(0.01)
    assert compute_savage_matrix(far)["B"]["T"] == pytest.approx(0.99)


def test_replicates_are_averaged():
    loaded = {
        "A": _rows("A", "T", [10], rep=0) + _rows("A", "T", [30], rep=1),
        "B": _rows("B", "T", [10], rep=0) + _rows("B", "T", [10], rep=1),
    }

    risk = compute_savage_matrix(loaded)

    assert risk["A"]["T"] == 0.0
    assert risk["B"]["T"] == pytest.approx(0.5)


def test_adversarial_missing_target_is_worst_case():
    loaded = _loaded()
    loaded["C"] = _rows("C", "T1", [9, 9, 9])

    risk = compute_savage_matrix(loaded)

    assert risk["C"]["T2"] == 1.0
    assert minimax_arm(risk)[0] != "C"


def test_adversarial_unattached_coverage_is_not_data():
    loaded = _loaded()
    loaded["B"] = _rows("B", "T1", [99, 99, 99], ok=False) + _rows("B", "T2", [9, 9, 1])

    risk = compute_savage_matrix(loaded)

    assert risk["B"]["T1"] == 1.0


def test_adversarial_zero_edges_and_empty():
    zero = {"A": _rows("A", "T", [0, 0]), "B": _rows("B", "T", [0, 0])}

    assert compute_savage_matrix(zero) == {"A": {"T": 0.0}, "B": {"T": 0.0}}
    assert compute_savage_matrix({}) == {}


def test_adversarial_single_arm_has_no_regret():
    assert compute_savage_matrix({"A": _rows("A", "T", [3, 4])}) == {"A": {"T": 0.0}}


def _args(paths, regret):
    return argparse.Namespace(
        files=paths, baseline="A", metric="edges", by_target=False, risk_matrix=True, regret=regret
    )


def _paths(tmp_path) -> list[str]:
    out = []
    for arm, rows in _loaded().items():
        p = tmp_path / f"{arm}.json"
        p.write_text(json.dumps(rows))
        out.append(str(p))
    return out


def test_analyse_savage_prints_mixture(tmp_path, capsys):
    assert cmd_analyse(_args(_paths(tmp_path), "savage")) == 0

    out = capsys.readouterr().out
    assert "minimax-robust arm: A" in out
    assert "mixed minimax:" in out


def test_analyse_h2h_prints_mixture(tmp_path, capsys):
    assert cmd_analyse(_args(_paths(tmp_path), "h2h")) == 0

    assert "mixed minimax:" in capsys.readouterr().out
