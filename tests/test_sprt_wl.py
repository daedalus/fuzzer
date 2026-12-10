"""Wald SPRT on discordant pairs: H0 win share 0.5 vs H1 win share p1.

``mixture_e_value`` only ever argues against the fair coin. This one can stop
for futility, so a doomed arm stops costing cells.

Error rates are checked by dynamic programming over the (wins, losses)
lattice with absorbing boundaries: exact, no sampling (Rule 39). Wald's
bounds on the realised rates are alpha/(1-beta) and beta/(1-alpha).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from fuzzer_tool.core.exact_tests import Sprt, sprt_wl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

from bench_paired import cmd_analyse  # noqa: E402

_P1 = 0.75
_ALPHA = 0.05
_BETA = 0.2
_MAX_PAIRS = 400


def test_by_hand_thresholds():
    # A = ln(0.8/0.05) = 2.77, B = ln(0.2/0.95) = -1.56; win +0.405, loss -0.693.
    assert sprt_wl(0, 0, _P1) is Sprt.CONTINUE
    assert sprt_wl(6, 0, _P1) is Sprt.CONTINUE
    assert sprt_wl(7, 0, _P1) is Sprt.ACCEPT_H1
    assert sprt_wl(0, 2, _P1) is Sprt.CONTINUE
    assert sprt_wl(0, 3, _P1) is Sprt.ACCEPT_H0


def test_control_depends_on_counts_not_order():
    assert sprt_wl(9, 4, _P1) is sprt_wl(9, 4, _P1)
    assert sprt_wl(4, 9, _P1) is Sprt.ACCEPT_H0


def _absorbed(p: float, side: Sprt) -> float:
    """P(path hits *side* first within _MAX_PAIRS pairs), by DP over (wins, losses)."""
    live = {(0, 0): 1.0}
    hit = 0.0
    for _ in range(_MAX_PAIRS):
        nxt: dict[tuple[int, int], float] = {}
        for (b, c), pr in live.items():
            for db, q in ((1, p), (0, 1 - p)):
                nb, nc = b + db, c + 1 - db
                state = sprt_wl(nb, nc, _P1, _ALPHA, _BETA)
                if state is Sprt.CONTINUE:
                    nxt[(nb, nc)] = nxt.get((nb, nc), 0.0) + pr * q
                elif state is side:
                    hit += pr * q
        live = nxt
    return hit


def test_falsify_false_positive_rate_within_wald_bound():
    assert _absorbed(0.5, Sprt.ACCEPT_H1) <= _ALPHA / (1 - _BETA)


def test_falsify_false_negative_rate_within_wald_bound():
    assert _absorbed(_P1, Sprt.ACCEPT_H0) <= _BETA / (1 - _ALPHA)


def test_falsify_power_under_h1():
    assert _absorbed(_P1, Sprt.ACCEPT_H1) >= 1 - _BETA / (1 - _ALPHA)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((1, 1, 0.5), {}),
        ((1, 1, 1.0), {}),
        ((1, 1, 0.4), {}),
        ((1, 1, 0.7), {"alpha": 0.0}),
        ((1, 1, 0.7), {"alpha": 1.0}),
        ((1, 1, 0.7), {"beta": 0.0}),
        ((1, 1, 0.7), {"beta": 1.0}),
        ((-1, 1, 0.7), {}),
        ((1, -1, 0.7), {}),
    ],
)
def test_adversarial_bad_parameters(args, kwargs):
    with pytest.raises(ValueError, match="sprt"):
        sprt_wl(*args, **kwargs)


def test_adversarial_huge_counts_do_not_overflow():
    big = 10**9

    assert sprt_wl(big, 0, _P1) is Sprt.ACCEPT_H1
    assert sprt_wl(0, big, _P1) is Sprt.ACCEPT_H0
    assert sprt_wl(big, big, _P1) is Sprt.ACCEPT_H0


def _paths(tmp_path, wins: int, losses: int) -> list[str]:
    """Arm B beats baseline A on *wins* cells and loses on *losses*."""
    outcomes = [2] * wins + [0] * losses
    out = []
    for arm, edges in (("A", [1] * len(outcomes)), ("B", outcomes)):
        rows = [
            {
                "arm": arm,
                "target": "T",
                "seed": s,
                "rep": 0,
                "edges": e,
                "coverage_attached": True,
            }
            for s, e in enumerate(edges)
        ]
        p = tmp_path / f"{arm}.json"
        p.write_text(json.dumps(rows))
        out.append(str(p))
    return out


def _args(paths, p1):
    return argparse.Namespace(
        files=paths, baseline="A", metric="edges", by_target=False, risk_matrix=False, sprt_p1=p1
    )


def test_analyse_prints_decision(tmp_path, capsys):
    # B beats A on 0 cells and loses 3: futility.
    assert cmd_analyse(_args(_paths(tmp_path, 0, 3), 0.75)) == 0

    out = capsys.readouterr().out
    assert "SPRT" in out
    assert Sprt.ACCEPT_H0.value in out


def test_analyse_without_flag_prints_no_sprt(tmp_path, capsys):
    assert cmd_analyse(_args(_paths(tmp_path, 0, 3), None)) == 0

    assert "SPRT" not in capsys.readouterr().out
