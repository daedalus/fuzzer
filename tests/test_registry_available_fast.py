"""available() hot-path caches: input-only text gate, same-object sniff, op-list memo.

In-run on fuzzgoat available() was ~8% of the run (40 us/call): it re-hashed
the same parent per call, ran a pure-input gate per call, and rebuilt the
390-slot mask + compress per call. Ops, order and RNG draws must be unchanged.
"""

from fuzzer_tool.core import operator_registry as reg
from fuzzer_tool.core.operator_registry import REGISTRY, Availability
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.operator_env import make_minimal_fuzzer as make_fuzzer

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40
_TEXT = b"int main(void) { return 0; }"
_BIN = bytes(range(256))
_C_OP = "c_source_mutate"


class _NoTrickle:
    """random() -> 0.99: the bootstrap trickle offers no unseen format."""

    def random(self):
        return 0.99


def _sequence(memo: bool, seed: int) -> list:
    """available() over repeated inputs; every cache dropped per call when off."""
    f = make_fuzzer(seed=seed)
    f._rng = RandPool(seed)
    inputs = [_TEXT] * 6 + [_PNG] * 5 + [_BIN] * 4 + [_TEXT] * 3
    out = []
    for i, data in enumerate(inputs):
        if not memo:
            f._format_memo = None
            REGISTRY._current_plan().sniffed.clear()
        if i == 9:
            f.dictionary = [b"tok"]  # a context gate flips mid-sequence
        out.append(REGISTRY.available(f, data))
    out.append(sorted(f._live_formats))
    return out


def test_text_gate_input_only():
    """Falsification: c_source_mutate's gate is cached per input, not per call."""
    plan = REGISTRY._current_plan()
    gate = reg._AVAILABLE[_C_OP]
    assert gate.availability is Availability.INPUT
    assert all(fn is not gate for fn, _slots in plan.predicates)

    f = make_fuzzer(seed=1)
    f._rng = _NoTrickle()
    assert _C_OP in REGISTRY.available(f, _TEXT)
    assert _C_OP not in REGISTRY.available(f, _BIN)


def test_same_object_skips_hash(monkeypatch):
    """Falsification: one parent object feeding many calls is hashed once."""
    calls = {"n": 0}
    real = reg.hash64

    def counting(data):
        calls["n"] += 1
        return real(data)

    monkeypatch.setattr(reg, "hash64", counting)
    plan = REGISTRY._current_plan()
    data = bytes(_TEXT)
    first = REGISTRY._matched(plan, data)
    for _ in range(5):
        assert REGISTRY._matched(plan, data) == first
    assert calls["n"] == 1


def test_bytearray_rehashed(monkeypatch):
    """Adversarial: a bytearray edited in place must not reuse its old sniff."""
    # Content-derived stand-in: the real sniffers reject bytearray slices.
    monkeypatch.setattr(reg, "_input_hits", lambda _plan, data: frozenset({-data[0]}))
    plan = REGISTRY._current_plan()
    monkeypatch.setattr(plan, "sniffed", {})
    buf = bytearray(_TEXT)
    assert REGISTRY._matched(plan, buf) == frozenset({-_TEXT[0]})
    buf[:] = _PNG
    assert REGISTRY._matched(plan, buf) == frozenset({-_PNG[0]})


def test_memo_matches_uncached():
    """Falsification: same ops, order and RNG stream as with every cache off."""
    for seed in range(4):
        want = _sequence(False, seed)
        assert _sequence(False, seed) == want  # control (Rule 46)
        assert _sequence(True, seed) == want


def test_op_list_memoized(monkeypatch):
    """Falsification: an unchanged state reuses the assembled op list."""
    calls = {"n": 0}
    real = reg.compress

    def counting(*a):
        calls["n"] += 1
        return real(*a)

    monkeypatch.setattr(reg, "compress", counting)
    f = make_fuzzer(seed=7)
    f._rng = _NoTrickle()
    REGISTRY.available(f, _TEXT)  # creates the memo table, uncached
    first = REGISTRY.available(f, _TEXT)  # fills the memo
    warm = calls["n"]
    for _ in range(5):
        assert REGISTRY.available(f, _TEXT) == first
    assert calls["n"] == warm


def test_returned_list_owned_by_caller():
    """Adversarial: editing a returned list cannot corrupt the next call."""
    f = make_fuzzer(seed=8)
    f._rng = _NoTrickle()
    first = REGISTRY.available(f, _TEXT)
    want = list(first)
    first.clear()
    first.append("bogus")
    assert REGISTRY.available(f, _TEXT) == want


def test_trickle_merge_order():
    """Adversarial: every unseen format trickled in lands at its registry slot."""

    class _AllTrickle:
        """random() -> 0.0: gap 0, so every pending format is offered."""

        def random(self):
            return 0.0

    f, g = make_fuzzer(seed=9), make_fuzzer(seed=9)
    f._rng = g._rng = _AllTrickle()
    REGISTRY.available(f, _TEXT)  # warm f's memo
    got = REGISTRY.available(f, _TEXT)
    g._format_memo = None
    want = REGISTRY.available(g, _TEXT)
    assert got == want
    order = {n: i for i, n in enumerate(REGISTRY.names())}
    assert [order[n] for n in got] == sorted(order[n] for n in got)


def test_unchanged_refresh_keeps_memos(monkeypatch):
    """Falsification: a steady refresh with equal results keeps the format memos."""
    calls = {"n": 0}
    real = REGISTRY._sniff_formats

    def counting(*a):
        calls["n"] += 1
        return real(*a)

    monkeypatch.setattr(REGISTRY, "_sniff_formats", counting)
    f = make_fuzzer(seed=10)
    f._rng = _NoTrickle()
    REGISTRY.available(f, _TEXT)  # creates the memo table, uncached
    REGISTRY.available(f, _TEXT)  # fills the memo
    warm = calls["n"]
    for _ in range(reg.PRED_REFRESH_CALLS * 3):
        REGISTRY.available(f, _TEXT)
    assert calls["n"] == warm


def test_changed_refresh_drops_memos():
    """Adversarial: a steady gate flipped between refreshes lands on the next one."""
    op = "regex_bomb"  # steady gate: enable_regex_bomb
    f = make_fuzzer(seed=11)
    f._rng = _NoTrickle()
    assert op not in REGISTRY.available(f, _TEXT)
    f.enable_regex_bomb = True
    for _ in range(reg.PRED_REFRESH_CALLS):
        REGISTRY.available(f, _TEXT)
    assert op in REGISTRY.available(f, _TEXT)
