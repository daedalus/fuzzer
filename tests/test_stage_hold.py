"""``--stage-execs K``: the op list and dictionary draws are held for the stage.

One seed serves K execs, so the per-round setup that depends only on the seed
and slow-moving state is built once per stage (``services/seed_stage.py``).
"""

from __future__ import annotations

import pytest

from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.services.fuzzer import Fuzzer
from fuzzer_tool.services.seed_stage import PERF_NEUTRAL, SeedStage, StageHold

K = 4
A, B = b"seed-a-0123456789", b"seed-b-0123456789"
OPS = ["bit_flip", "havoc"]


class _Builds:
    """Counts op-list builds."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> list[str]:
        self.n += 1
        return [*OPS, str(self.n)]


@pytest.fixture
def stage() -> SeedStage:
    s = SeedStage(K)
    s.begin(A, PERF_NEUTRAL)
    return s


# ── StageHold ──────────────────────────────────────────────────────────


def test_one_build_per_stage(stage):
    hold, build = StageHold(stage), _Builds()
    assert [hold.ops(A, build) for _ in range(K)] == [[*OPS, "1"]] * K
    assert build.n == 1


def test_new_stage_rebuilds(stage):
    """Falsification: the same seed picked again is a new stage."""
    hold, build = StageHold(stage), _Builds()
    hold.ops(A, build)
    stage.begin(A, PERF_NEUTRAL)
    assert hold.ops(A, build)[-1] == "2"


def test_other_input_rebuilds(stage):
    """Adversarial: a caller mutating another input mid-stage gets its own ops."""
    hold, build = StageHold(stage), _Builds()
    hold.ops(A, build)
    assert hold.ops(B, build)[-1] == "2"
    assert hold.ops(A, build)[-1] == "3"


def test_caller_edits_do_not_leak(stage):
    hold, build = StageHold(stage), _Builds()
    hold.ops(A, build).clear()
    assert hold.ops(A, build) == [*OPS, "1"]


def test_draws_need_same_pool_and_enough_left(stage):
    hold, pool = StageHold(stage), [b"x", b"y"]
    assert not hold.draws_ok(pool, left=64, need=64)  # nothing drawn yet
    hold.drew(pool)
    assert hold.draws_ok(pool, left=64, need=64)
    assert not hold.draws_ok(pool, left=63, need=64)
    assert not hold.draws_ok(list(pool), left=64, need=64)
    pool.pop()  # indices drawn for two tokens
    assert not hold.draws_ok(pool, left=64, need=64)


# ── Wiring ─────────────────────────────────────────────────────────────


def _fuzzer(tmp_path, k: int) -> Fuzzer:
    corpus = tmp_path / f"corpus{k}"
    corpus.mkdir()
    (corpus / "s0").write_bytes(A)
    return Fuzzer(
        target="/bin/true",
        corpus_dir=str(corpus),
        crashes_dir=str(tmp_path / f"crashes{k}"),
        max_len=64,
        use_coverage=False,
        seed=7,
        stage_execs=k,
    )


def _count_builds(monkeypatch) -> list[bytes]:
    built: list[bytes] = []
    real = REGISTRY.available

    def counting(f, data, ctx=None):
        built.append(data)
        return real(f, data, ctx)

    monkeypatch.setattr(REGISTRY, "available", counting)
    return built


@pytest.mark.parametrize(("k", "builds"), [(1, K), (K, 1)])
def test_mutate_builds_ops_once_per_stage(tmp_path, monkeypatch, k, builds):
    """K=1 is the old path: one build per mutate()."""
    f = _fuzzer(tmp_path, k)
    f._stage.begin(A, PERF_NEUTRAL)
    built = _count_builds(monkeypatch)
    for _ in range(K):
        f.mutate(A)
    assert len(built) == builds


def test_dictionary_shrinks_mid_stage(tmp_path):
    """Adversarial: held indices never point past a dictionary that shrank."""
    f = _fuzzer(tmp_path, K)
    f.dictionary = [b"tok%d" % i for i in range(50)]
    f._stage.begin(A, PERF_NEUTRAL)
    f.mutate(A)
    del f.dictionary[1:]
    f.mutate(A)
    assert max(f._dict_scratch) == 0


def test_dictionary_drawn_once_across_rounds(tmp_path, monkeypatch):
    f = _fuzzer(tmp_path, K)
    f.dictionary = [b"tok%d" % i for i in range(50)]
    monkeypatch.setattr(f._operators, "build_ops", lambda *_a, **_k: ["bit_flip"])
    f._stage.begin(A, PERF_NEUTRAL)
    f.mutate(A)
    first = f._dict_scratch
    f.mutate(A)
    assert f._dict_scratch is first
