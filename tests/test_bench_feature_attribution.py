"""tools/lib/bench_feature_attribution.py: AUC attribution, combinations, controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "lib"))

import bench_feature_attribution as B  # noqa: E402

from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402
from fuzzer_tool.core.state_store import StateStore  # noqa: E402

LABELS = [0, 1] * 5


def test_rank_pct_ties_and_bounds():
    assert B.rank_pct([10.0, 20.0, 20.0, 40.0]) == [0.25, 0.625, 0.625, 1.0]
    assert B.rank_pct([]) == []


def test_falsification_auc_keeps_direction():
    """A decreasing feature must score below chance: direction is not folded."""
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 1, 1])

    assert B.rank_auc(scores, labels) == 1.0
    assert B.rank_auc(-scores, labels) == 0.0


def test_attribution_planted_signal_and_bh():
    signal = [float(v) for v in LABELS]
    rows = B.attribution({"signal": signal, "constant": [1.0] * 10}, LABELS, 50, RandPool(0))
    by_name = {r.name: r for r in rows}

    assert by_name["signal"].auc == 1.0
    assert by_name["signal"].p == 1 / 51  # never p = 0
    assert by_name["constant"].auc == 0.5
    assert all(r.q >= r.p for r in rows)


def test_adversarial_constant_feature_is_chance():
    rows = B.attribution({"x": [7.0] * 10}, LABELS, 10, RandPool(0))

    assert rows[0].auc == 0.5


def test_adversarial_single_class_label_does_not_crash():
    rows = B.attribution({"x": [float(i) for i in range(6)]}, [1] * 6, 5, RandPool(0))

    assert rows[0].auc != rows[0].auc  # NaN: no negative class


def test_product_cancels_when_features_disagree():
    """The hiv_caccine lesson: multiplying correlated opposite signals cancels."""
    good = [float(v) for v in LABELS]
    bad = [1.0 - v for v in good]
    features = {"good": good, "bad": bad}

    product = B.product_auc(features, LABELS)
    additive = B.additive_auc(features, LABELS, {"good": 1, "bad": -1})

    assert additive == 1.0
    assert product < additive


def test_product_needs_two_features():
    assert B.product_auc({"only": [1.0, 2.0]}, LABELS[:2]) != B.product_auc(
        {"only": [1.0, 2.0]}, LABELS[:2]
    )  # NaN


META = {
    "a": {"fuzz_count": 10, "coverage_edges": 5, "momentum": 0.1, "added_at": 1.0, "flag": True},
    "b": {"fuzz_count": 4, "coverage_edges": 0, "momentum": 0.3, "added_at": 2.0},
    "c": {"fuzz_count": 8, "coverage_edges": 2, "momentum": 0.2, "added_at": 3.0},
}


def test_build_dataset_ratio_label_median_cut():
    data = B.build_dataset(META, per="fuzz_count")

    # efficiencies 0.5, 0.0, 0.25; median 0.25, strict >
    assert data.labels == [1, 0, 0]
    # label, denominator and the wall clock are never their own features
    assert set(data.features) == {"momentum"}


def test_build_dataset_min_fuzz_drops_unfuzzed_seeds():
    data = B.build_dataset(META, per=None, min_fuzz=5)

    assert len(data) == 2


def test_adversarial_missing_label_field():
    with pytest.raises(ValueError, match="label field"):
        B.build_dataset({"k": {"fuzz_count": 1}})


def test_control_passes_on_honest_rows_and_fails_on_a_broken_null():
    data = B.Dataset(features={"x": [float(i) for i in range(10)]}, labels=LABELS)
    rows = B.attribution(data.features, data.labels, 50, RandPool(0))

    assert B.control_failures(data, rows) == []
    assert B.control_failures(data, [B.Row("x", 1.0, 0.5, 0.9)]) != []
    assert B.control_failures(data, [B.Row("x", 0.3, 0.5, 0.5)]) != []


def test_load_seed_meta_roundtrip(tmp_path):
    store = StateStore(tmp_path)
    store.set("corpus", {"seed_meta": {"k": {"fuzz_count": 3}}})
    store.save()

    assert B.load_seed_meta(tmp_path) == {"k": {"fuzz_count": 3}}


def test_load_seed_meta_absent_is_empty(tmp_path):
    assert B.load_seed_meta(tmp_path) == {}


def test_main_end_to_end(tmp_path, capsys):
    meta = {
        f"s{i}": {"fuzz_count": 4, "coverage_edges": i % 2, "momentum": float(i)} for i in range(20)
    }
    store = StateStore(tmp_path)
    store.set("corpus", {"seed_meta": meta})
    store.save()
    out = tmp_path / "attr.csv"

    rc = B.main([str(tmp_path), "--perms", "20", "--out", str(out)])

    assert rc == 0
    text = capsys.readouterr().out
    assert "momentum" in text and "product" in text and "additive" in text
    assert "in-sample signs (one corpus)" in text
    assert out.read_text().startswith("corpus,kind,feature,auc,p,q")


def test_main_empty_corpus_fails(tmp_path):
    assert B.main([str(tmp_path)]) == 1
