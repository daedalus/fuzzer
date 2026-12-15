"""Content-space density model over seed bytes (``core/content_density.py``).

PCA over seed *content* (pad/truncate to L, /255, plus a length column), then
the standard PCA-monitoring pair: Hotelling T2 (in-model distance) and the
squared prediction error Q (off-model distance). Both are distances: 0 at the
corpus mean, larger is less typical.

Handover: ``docs/handover/handover_content_density_port_2026-12-14.md`` §5.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fuzzer_tool.core.content_density import (
    MAX_COMPONENTS,
    MAX_FIT,
    MIN_SEEDS,
    ContentDensity,
    Gate,
)

LENGTH = 32
HEADER = b"HDR"


class ListRng:
    """Scripted RandPool subset: ``sample`` takes the first k (deterministic)."""

    def __init__(self, picks=None):
        self._picks = list(picks or [])
        self.calls = []

    def sample(self, population, k):
        self.calls.append((len(population), k))
        if self._picks:
            return [population[i] for i in self._picks[:k]]
        return list(population[:k])


def _structured(n, start=0):
    """Inliers from one generator: fixed layout, two varying fields.

    ``start`` moves along the generator's stream, so ``_structured(n, 10_000)``
    is an exchangeable held-out draw, not the fit set again.
    """
    nxt = _lcg(start + 1)
    out = []
    for _ in range(n):
        varying = nxt() & 0xFF
        filler = bytes(nxt() & 0x0F for _ in range(LENGTH - len(HEADER) - 1))
        out.append(HEADER + bytes([varying]) + filler)
    return out


def _outlier():
    """Different generator: same length, unrelated bytes."""
    return _random_bytes(LENGTH, seed=7)


def _paired(n):
    """Inliers: two perfectly correlated varying bytes at offsets 0 and 1."""
    return [bytes([(i * 5) & 0xFF]) * 2 + b"\x00" * (LENGTH - 2) for i in range(n)]


def _broken_pair():
    """Same byte multiset as a paired inlier, correlation broken by rotation."""
    seed = _paired(20)[19]
    return seed[1:] + seed[:1]


def _random_bytes(n, seed):
    nxt = _lcg(seed)
    return bytes(nxt() & 0xFF for _ in range(n))


def _lcg(seed):
    x = (seed or 1) & 0xFFFFFFFF

    def nxt():
        nonlocal x
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        return x

    return nxt


def _shuffle(data, seed):
    nxt = _lcg(seed)
    out = bytearray(data)
    for i in range(len(out) - 1, 0, -1):
        j = nxt() % (i + 1)
        out[i], out[j] = out[j], out[i]
    return bytes(out)


@pytest.fixture
def fitted():
    model = ContentDensity()
    assert model.fit(_structured(48), ListRng())
    return model


class TestFit:
    def test_needs_min_seeds(self):
        model = ContentDensity()
        assert model.fit(_structured(MIN_SEEDS - 1), ListRng()) is False
        assert model.fitted is False
        assert model.score(b"anything") is None

    def test_fits_at_min_seeds(self):
        assert ContentDensity().fit(_structured(MIN_SEEDS), ListRng()) is True

    def test_components_bounded(self):
        model = ContentDensity()
        model.fit(_structured(64), ListRng())
        assert 1 <= model.n_components <= MAX_COMPONENTS

    def test_subsamples_above_max_fit(self):
        rng = ListRng()
        model = ContentDensity()
        assert model.fit(_structured(MAX_FIT + 500), rng)
        assert model.fit_size == MAX_FIT
        assert rng.calls == [(MAX_FIT + 500, MAX_FIT)]

    def test_no_subsample_at_limit(self):
        rng = ListRng()
        ContentDensity().fit(_structured(MAX_FIT), rng)
        assert rng.calls == []

    def test_all_identical_is_degenerate(self):
        assert ContentDensity().fit([b"\x00" * LENGTH] * 32, ListRng()) is False

    def test_all_0xff_is_degenerate(self):
        assert ContentDensity().fit([b"\xff" * LENGTH] * 32, ListRng()) is False

    def test_refit_replaces_previous_model(self):
        model = ContentDensity()
        model.fit(_structured(32), ListRng())
        before = model.score(_outlier()).distance
        assert model.fit(_structured(32), ListRng())
        assert model.score(_outlier()).distance == pytest.approx(before, rel=1e-9)


class TestScore:
    def test_scores_are_finite(self, fitted):
        for seed in (b"", b"\x00", b"\xff" * 10_000, bytes(range(256))):
            s = fitted.score(seed)
            assert s is not None
            assert math.isfinite(s.t2) and math.isfinite(s.q)
            assert math.isfinite(s.distance)

    def test_distance_is_t2_plus_q(self, fitted):
        s = fitted.score(_structured(1)[0])
        assert s.distance == pytest.approx(s.t2 + s.q)

    def test_distance_is_nonnegative(self, fitted):
        for seed in _structured(8) + [_outlier()]:
            assert fitted.score(seed).distance >= 0.0

    def test_planted_outlier_is_farthest(self, fitted):
        inliers = [fitted.score(s).distance for s in _structured(48)]
        assert fitted.score(_outlier()).distance > max(inliers)


class TestFalsification:
    def test_shuffling_destroys_separation(self):
        """Same byte multiset, broken correlation: separation must come from
        position, not histogram (Q is the off-subspace statistic). Shuffling
        every seed removes the positions."""
        inliers = _paired(48)
        outlier = _broken_pair()
        model = ContentDensity()
        assert model.fit(inliers, ListRng())
        gap_before = model.score(outlier).q - max(model.score(s).q for s in inliers)

        shuffled = [_shuffle(s, 1000 + i) for i, s in enumerate(inliers)]
        model = ContentDensity()
        assert model.fit(shuffled, ListRng())
        after = [model.score(s).q for s in shuffled]
        gap_after = model.score(_shuffle(outlier, 999)).q - max(after)
        assert gap_before > 0
        assert gap_after <= 0


class TestThresholds:
    def test_percentiles_are_monotone(self, fitted):
        t = fitted.thresholds()
        assert t[10] <= t[25] <= t[50]

    def test_matches_numpy_percentiles(self, fitted):
        scores = np.array([fitted.score(s).distance for s in _structured(48)])
        got = fitted.thresholds()
        for pct in (10, 25, 50):
            assert got[pct] == pytest.approx(float(np.percentile(scores, pct)))

    def test_unfitted_has_no_thresholds(self):
        assert ContentDensity().thresholds() == {}

    def test_typical_gate_rejects_outlier(self, fitted):
        typical = min(_structured(48), key=lambda s: fitted.score(s).distance)
        assert fitted.passes(typical, 50, Gate.TYPICAL)
        assert not fitted.passes(_outlier(), 50, Gate.TYPICAL)

    def test_novel_gate_keeps_outlier(self, fitted):
        typical = min(_structured(48), key=lambda s: fitted.score(s).distance)
        assert fitted.passes(_outlier(), 50, Gate.NOVEL)
        assert not fitted.passes(typical, 50, Gate.NOVEL)

    def test_gates_are_complements(self, fitted):
        for seed in _structured(10) + [_outlier()]:
            assert fitted.passes(seed, 25, Gate.TYPICAL) != fitted.passes(seed, 25, Gate.NOVEL)

    def test_unfitted_passes_everything(self):
        for gate in Gate:
            assert ContentDensity().passes(b"x", 50, gate)


class TestControl:
    """Hard Rule 46: the control must pass on identical inputs first."""

    def test_two_draws_agree(self):
        a = ContentDensity()
        b = ContentDensity()
        assert a.fit(_structured(64), ListRng())
        assert b.fit(_structured(64), ListRng())
        ta, tb = a.thresholds(), b.thresholds()
        for pct in (10, 25, 50):
            assert ta[pct] == pytest.approx(tb[pct], rel=1e-9)

    def test_held_out_inliers_fail_novel_at_nominal_rate(self):
        model = ContentDensity()
        assert model.fit(_structured(64), ListRng())
        held = _structured(100, start=10_000)
        for pct in (10, 50):
            kept = sum(model.passes(s, pct, Gate.NOVEL) for s in held) / len(held)
            assert abs(kept - (1 - pct / 100)) < 0.15, (pct, kept)


class TestAdversarial:
    def test_mixed_lengths_1_to_10k(self):
        seeds = [bytes([i & 0xFF]) * (1 + i * 100) for i in range(100)]
        model = ContentDensity()
        assert model.fit(seeds, ListRng())
        for seed in seeds[:10] + [b"", b"\x00" * 10_001]:
            s = model.score(seed)
            assert s is not None and math.isfinite(s.distance)

    def test_tiny_corpus_with_one_positive_component(self):
        """n - 1 < d: the Gram path; RIDGE keeps T2 finite on a ~0 eigenvalue."""
        model = ContentDensity()
        seeds = [b"\x00" * LENGTH] * (MIN_SEEDS - 1) + [b"\xff" * LENGTH]
        assert model.fit(seeds, ListRng())
        s = model.score(b"\x7f" * LENGTH)
        assert s is not None and math.isfinite(s.distance)

    def test_single_byte_seeds(self):
        model = ContentDensity()
        assert model.fit([bytes([i]) for i in range(32)], ListRng())
        assert model.score(b"").distance >= 0.0

    def test_all_zero_corpus_never_leaks_nonfinite(self):
        model = ContentDensity()
        fitted = model.fit([b"\x00" * LENGTH] * 32, ListRng())
        if fitted:
            assert math.isfinite(model.score(b"\x00" * LENGTH).distance)
        else:
            assert model.score(b"\x00" * LENGTH) is None

    def test_empty_corpus(self):
        assert ContentDensity().fit([], ListRng()) is False

    def test_thresholds_are_finite(self, fitted):
        assert all(math.isfinite(v) for v in fitted.thresholds().values())


class TestProjection:
    def test_project_shape_and_round_trip(self, fitted):
        z = fitted.project(_structured(6)[5])
        assert z is not None and z.shape == (fitted.n_components,)
        rebuilt = fitted.reconstruct(z)
        assert len(rebuilt) == fitted.feature_bytes
        assert isinstance(rebuilt, bytes)

    def test_batched_scores_match_scalar(self, fitted):
        seeds = _structured(20) + [_outlier(), b"", b"\xff" * 1000]
        batched = fitted.score_many(seeds)
        for seed, got in zip(seeds, batched, strict=True):
            want = fitted.score(seed)
            assert got.t2 == pytest.approx(want.t2, rel=1e-9)
            assert got.q == pytest.approx(want.q, rel=1e-9)

    def test_unfitted_projection_is_none(self):
        assert ContentDensity().project(b"x") is None
        assert ContentDensity().score_many([b"x"]) == []
