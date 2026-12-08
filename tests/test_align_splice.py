"""align_splice / align_xplant: homology-mapped cross-seed edits."""

import pytest

from fuzzer_tool.core.mutations import align_splice as mod
from fuzzer_tool.core.mutations.align_splice import AlignSpliceMutator, AlignXplantMutator
from fuzzer_tool.core.mutator_interface import MutationContext, MutatorBase
from fuzzer_tool.core.operator_registry import REGISTRY


def _lcg(seed: int, n: int) -> bytes:
    out = bytearray()
    x = seed
    for _ in range(n):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append((x >> 33) % 256)
    return bytes(out)


class _Seq:
    """Scripted rng: each randint pops the next value and checks its range."""

    def __init__(self, *vals: int):
        self.vals = list(vals)

    def randint(self, lo: int, hi: int) -> int:
        v = self.vals.pop(0)
        assert lo <= v <= hi
        return v


_P, _Q, _R, _R2, _INS = (_lcg(s, n) for s, n in ((11, 64), (12, 48), (13, 40), (14, 40), (15, 16)))
DATA = _P + _Q + _R
DONOR = _P + _INS + _Q + _R2


def _ctx(corpus, **kw):
    return MutationContext(max_len=kw.pop("max_len", 4096), corpus=corpus, **kw)


@pytest.fixture(autouse=True)
def _clean_cache():
    mod._CACHE.clear()
    yield
    mod._CACHE.clear()


# ── registration / availability ────────────────────────────────────────────


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_registered_structural(cls):
    m = cls()
    assert isinstance(m, MutatorBase)
    assert m.name in {x.name for x in REGISTRY.mutators()}
    assert REGISTRY.category_of(m.name) == "structural"


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_availability(cls):
    m = cls()
    assert m.is_available(_ctx([DATA, DONOR]), DATA)  # control
    assert not m.is_available(_ctx([DATA]), DATA)
    assert not m.is_available(_ctx([DATA, DONOR]), b"")


# ── align_splice ───────────────────────────────────────────────────────────


def test_splice_cut_lands_on_homologous_offset():
    # try 1 draws the input itself (skipped), try 2 the donor, then the point.
    out = AlignSpliceMutator().mutate(DATA, _Seq(0, 1, 70), context=_ctx([DATA, DONOR]))
    i, j = 69, 85
    assert out == DATA[:i] + DONOR[j:]
    assert j - i == len(_INS)
    # Falsifies "same as a positional splice": equal offsets give other bytes.
    assert out != DATA[:i] + DONOR[i:]


def test_splice_preserves_homologous_prefix_and_suffix():
    out = AlignSpliceMutator().mutate(DATA, _Seq(1, 70), context=_ctx([DATA, DONOR]))
    assert out.startswith(DATA[:69]) and out.endswith(DONOR[85:])


def test_splice_clamps_to_max_len():
    out = AlignSpliceMutator().mutate(DATA, _Seq(1, 0), max_len=100, context=_ctx([DATA, DONOR]))
    assert out is not None and len(out) <= 100


def test_splice_noop_cut_retries_next_donor():
    # Shared tail: the cut at the very end rebuilds the input, so it is declined.
    data, donor = _P + _Q, _P + _INS + _Q
    r_end = sum(n + 1 for _, _, n in mod._homology(data, donor).runs) - 1
    out = AlignSpliceMutator().mutate(data, _Seq(1, r_end, 1, 0), context=_ctx([data, donor]))
    assert out == donor


# ── align_xplant ───────────────────────────────────────────────────────────


def test_xplant_imports_the_donor_insert():
    # points (10, 10) and (84, 100): the transplanted span carries the INS.
    out = AlignXplantMutator().mutate(DATA, _Seq(1, 10, 85), context=_ctx([DATA, DONOR]))
    assert out == _P + _INS + _Q + _R


def test_xplant_orders_points():
    out = AlignXplantMutator().mutate(DATA, _Seq(1, 85, 10), context=_ctx([DATA, DONOR]))
    assert out == _P + _INS + _Q + _R


def test_xplant_same_point_declines():
    ctx = _ctx([DATA, DONOR])
    assert (
        AlignXplantMutator().mutate(
            DATA, _Seq(1, 10, 10, 1, 10, 10, 1, 10, 10, 1, 10, 10), context=ctx
        )
        is None
    )


# ── shared declines (adversarial) ──────────────────────────────────────────


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_declines_when_donors_equal_input(cls):
    out = cls().mutate(DATA, _Seq(0, 1, 0, 1), context=_ctx([DATA, DATA]))
    assert out is None


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_declines_on_unrelated_donor(cls):
    other = _lcg(99, 150)
    assert cls().mutate(DATA, _Seq(1, 1, 1, 1), context=_ctx([DATA, other])) is None


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_declines_on_empty_input_or_corpus(cls):
    assert cls().mutate(b"", _Seq(), context=_ctx([b"", DONOR])) is None
    assert cls().mutate(DATA, _Seq(), context=_ctx([DATA])) is None


@pytest.mark.parametrize("cls", [AlignSpliceMutator, AlignXplantMutator])
def test_degenerate_bytes_do_not_hang(cls):
    zeros, ones = b"\x00" * 3000, b"\xff" * 3000 + b"\x00"
    cls().mutate(zeros, _Seq(1, 1, 1, 1), context=_ctx([zeros, ones]))


def test_oversize_input_skips_alignment(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("aligned an oversize input")

    monkeypatch.setattr(mod, "_MAX_BYTES", 10)
    monkeypatch.setattr(mod, "align_global", boom)
    m = AlignSpliceMutator()
    assert not m.is_available(_ctx([DATA, DONOR]), DATA)
    assert m.mutate(DATA, _Seq(1, 1, 1, 1), context=_ctx([DATA, DONOR])) is None


# ── cache ──────────────────────────────────────────────────────────────────


def test_alignment_cached_per_pair(monkeypatch):
    calls = []
    real = mod.align_global
    monkeypatch.setattr(mod, "align_global", lambda *a, **k: calls.append(1) or real(*a, **k))
    m = AlignSpliceMutator()
    m.mutate(DATA, _Seq(1, 70), context=_ctx([DATA, DONOR]))
    m.mutate(DATA, _Seq(1, 3), context=_ctx([DATA, DONOR]))
    assert len(calls) == 1


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(mod, "_CACHE_MAX", 3)
    for k in range(10):
        mod._homology(DATA, DONOR + bytes([k]))
    assert len(mod._CACHE) == 3
