"""``bench_feature_attribution.attribution``: ranks computed once per feature.

Labels are what a permutation shuffles; the scores' ranks never change, so
each null AUC is a rank sum over the shuffled positives (ported from
hiv_research ``permutation_auc_p``). Behaviour must not move: the oracle is
the previous per-permutation ``rank_auc`` loop, copied verbatim, driven by
the same seeded RandPool. Half-integer rank sums are exact in float64, so
the comparison is exact equality.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

import bench_feature_attribution as B  # noqa: E402

from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402
from fuzzer_tool.core.rank_stats import rank_auc  # noqa: E402

_SEED = 7
_PERMS = 40


def _old(features, labels, perms, rng):
    """Pre-port loop: re-rank the scores on every permutation."""
    out = []
    shuffled = list(labels)
    for _name, column in features.items():
        observed = rank_auc(np.asarray(column), np.asarray(labels))
        null = []
        for _ in range(perms):
            rng.shuffle(shuffled)
            null.append(rank_auc(np.asarray(column), np.asarray(shuffled)))
        out.append((float(observed), B._perm_p(observed, null), null))
    return out


def _features(n: int) -> dict[str, list[float]]:
    # Ties on purpose: average ranks are where a shortcut would drift.
    return {
        "lin": [float(i) for i in range(n)],
        "ties": [float(i // 3) for i in range(n)],
        "flat": [1.0] * n,
    }


def _labels(n: int) -> list[int]:
    return [int(i % 3 == 0) for i in range(n)]


def test_control_old_against_itself():
    # Rule 46: two runs of the oracle on the same seed must agree.
    f, y = _features(12), _labels(12)
    a = _old(f, y, _PERMS, RandPool(_SEED))
    b = _old(f, y, _PERMS, RandPool(_SEED))
    assert [(o, p) for o, p, _ in a] == [(o, p) for o, p, _ in b]


@pytest.mark.parametrize("n", [5, 7, 8, 30])  # both RandPool.shuffle paths
def test_matches_old_loop_exactly(n):
    f, y = _features(n), _labels(n)
    old = _old(f, y, _PERMS, RandPool(_SEED))
    new = B.attribution(f, y, _PERMS, RandPool(_SEED))
    for (o, p, null), row in zip(old, new, strict=True):
        assert row.auc == o or (np.isnan(o) and np.isnan(row.auc))
        assert row.p == p
        assert row.null_median == float(np.median(null))


def test_adversarial_single_class_null_is_nan():
    rows = B.attribution({"x": [1.0, 2.0, 3.0]}, [1, 1, 1], 5, RandPool(_SEED))
    assert np.isnan(rows[0].auc)
    assert np.isnan(rows[0].null_median)


def test_adversarial_nan_score_raises():
    with pytest.raises(ValueError, match="NaN"):
        B.attribution({"x": [1.0, float("nan"), 3.0]}, [0, 1, 0], 5, RandPool(_SEED))


def test_null_aucs_is_rank_sum():
    # Falsification: a helper that ignores the shuffle would return the
    # observed AUC every time; a perfectly separated feature must not.
    null = B._null_aucs(np.arange(10.0), [0] * 5 + [1] * 5, 30, RandPool(_SEED))
    assert len(null) == 30
    assert min(null) < 1.0


def test_adversarial_chunk_boundaries(monkeypatch):
    # Blocks of 3 rows over 10 shuffles: full blocks plus a remainder.
    n = 12
    monkeypatch.setattr(B, "_NULL_CHUNK_CELLS", 3 * n)
    f, y = _features(n), _labels(n)
    old = _old(f, y, 10, RandPool(_SEED))
    new = B.attribution(f, y, 10, RandPool(_SEED))
    assert [row.p for row in new] == [p for _, p, _ in old]
    assert [row.null_median for row in new] == [float(np.median(null)) for _, _, null in old]
