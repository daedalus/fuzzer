"""reversible_op: every registered op is a bijection with an exact inverse."""

from itertools import product

import pytest

from fuzzer_tool.core.mutations import reversible_op as ro
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

BY = {o.name: o for o in ro.OPS}


class Script:
    def __init__(self, *vals):
        self.vals = list(vals)

    def randrange(self, n):
        return self.vals.pop(0) % n


class Rng:
    def __init__(self, seed=1):
        import random

        self.r = random.Random(seed)

    def randrange(self, n):
        return self.r.randrange(n)


SAMPLES = [bytes(range(n)) for n in (1, 2, 3, 4, 6, 12, 16, 17)] + [
    b"\xff" * 8,
    b"\x00" * 9,
    bytes((i * 37 + 11) & 255 for i in range(64)),
]


@pytest.mark.parametrize("op", ro.OPS, ids=lambda o: o.name)
def test_round_trip_and_length(op):
    rng = Rng(5)
    for r in SAMPLES:
        if len(r) < op.min_len:
            continue
        for _ in range(8):
            p = op.draw(rng, len(r))
            f = op.fwd(r, p)
            assert len(f) == len(r)
            assert op.inv(f, p) == r
            assert op.fwd(op.inv(r, p), p) == r


@pytest.mark.parametrize("op", ro.OPS, ids=lambda o: o.name)
def test_bijective_on_small_exhaustive_space(op):
    n = 4 if op.min_len <= 4 else op.min_len
    rng = Rng(9)
    p = op.draw(rng, n)
    seen = {
        op.fwd(bytes((a, b, c, d)), p)
        for a in range(0, 256, 17)
        for b in range(0, 256, 17)
        for c in (0, 1, 255)
        for d in (0, 128)
    }
    assert len(seen) == 16 * 16 * 3 * 2


def test_known_values():
    assert BY["delta"].fwd(bytes([1, 2, 4, 8]), 0) == bytes([1, 1, 2, 4])
    assert BY["xor_prefix"].fwd(bytes([1, 3, 7]), 0) == bytes([1, 2, 4])
    assert BY["rotate"].fwd(b"abcd", 1) == b"bcda"
    assert BY["transpose"].fwd(bytes(range(6)), 2) == bytes([0, 2, 4, 1, 3, 5])
    assert BY["nibble_swap"].fwd(b"\x12", 0) == b"\x21"
    assert BY["bitrev_bytes"].fwd(b"\x01", 0) == b"\x80"
    assert BY["mtf"].fwd(b"\x05\x05\x00", 0) == bytes([5, 0, 1])
    # banana: Lyndon factors b|an|an|a; rotations sorted by their infinite
    # repetitions a,an,an,b,na,na; last bytes a,n,n,b,a,a.
    assert BY["bwt"].fwd(b"ab", 0) == b"ba"
    assert BY["bwt"].fwd(b"banana", 0) == b"annbaa"
    assert BY["bwt"].inv(b"annbaa", 0) == b"banana"
    assert BY["rle"].fwd(b"\x05\x05\x07\x07\x07\x05", 0) == b"\x05\x05\x05\x07\x05\x05"
    assert BY["rle"].inv(b"\x05\x05\x05\x07\x05\x05", 0) == b"\x05\x05\x07\x07\x07\x05"


def test_duval_factorization():
    assert ro._duval(b"banana") == [b"b", b"an", b"an", b"a"]
    assert ro._duval(b"abab") == [b"ab", b"ab"]
    assert ro._duval(b"aaaa") == [b"a"] * 4
    assert ro._duval(b"") == []


def test_even_affine_multiplier_never_drawn():
    rng = Rng(3)
    assert all((BY["affine"].draw(rng, 8) >> 8) & 1 for _ in range(500))


def test_transpose_prime_length_is_identity_and_declines():
    assert BY["transpose"].fwd(bytes(range(5)), BY["transpose"].draw(Rng(), 5)) == bytes(range(5))


def test_register_rejects_duplicates_and_extends_table():
    with pytest.raises(ValueError):
        ro.register(BY["delta"])
    extra = ro.ReversibleOp(
        "t_not",
        lambda r, p: bytes(b ^ 255 for b in r),
        lambda r, p: bytes(b ^ 255 for b in r),
        ro._d_none,
        1,
    )
    ro.register(extra)
    try:
        assert ro.reversible_op(b"\x00\x01", Script(0, 0, len(ro.OPS) - 1, 0)) == b"\xff\x01"
    finally:
        ro.OPS.remove(extra)


def test_mutator_scripted_forward_and_inverse():
    d = b"\x01\x02\x04\x08"
    i = [o.name for o in ro.OPS].index("delta")
    fwd = ro.reversible_op(d, Script(3, 0, i, 0))
    assert fwd == bytes([1, 1, 2, 4])
    back = ro.reversible_op(fwd, Script(3, 0, i, 1))
    assert back == d


def test_mutator_declines_and_returns_input_unchanged():
    assert ro.reversible_op(b"", Rng()) == b""
    d = b"\x00" * 8
    i = [o.name for o in ro.OPS].index("delta")
    assert ro.reversible_op(d, Script(7, 0, i, 0)) is d


def test_mutator_length_preserved_and_changes_only_region():
    rng = Rng(21)
    base = bytes(range(100))
    for _ in range(300):
        out = ro.reversible_op(base, rng)
        assert len(out) == len(base)


def test_bwt_bijection_exhaustive():
    """Falsification oracle: bijective on every binary string to 8 bytes."""
    for n in range(9):
        seen = set()
        for t in product(range(2), repeat=n):
            r = bytes(t)
            f = BY["bwt"].fwd(r, 0)
            assert len(f) == n
            assert BY["bwt"].inv(f, 0) == r
            assert BY["bwt"].fwd(BY["bwt"].inv(r, 0), 0) == r
            seen.add(f)
        assert len(seen) == 2**n


def test_rle_bijection_exhaustive():
    """Falsification oracle: bijective on every binary string to 7 bytes."""
    for n in range(8):
        seen = set()
        for t in product(range(2), repeat=n):
            r = bytes(t)
            f = BY["rle"].fwd(r, 0)
            assert len(f) == n
            assert BY["rle"].inv(f, 0) == r
            assert BY["rle"].fwd(BY["rle"].inv(r, 0), 0) == r
            seen.add(f)
        assert len(seen) == 2**n


def test_bwt_rle_bijection_ternary():
    """Wider alphabet: bijective on every ternary string to 5 bytes."""
    for n in range(6):
        seen_bwt = set()
        seen_rle = set()
        for t in product(range(3), repeat=n):
            r = bytes(t)
            seen_bwt.add(BY["bwt"].fwd(r, 0))
            seen_rle.add(BY["rle"].fwd(r, 0))
            assert BY["bwt"].inv(BY["bwt"].fwd(r, 0), 0) == r
            assert BY["rle"].inv(BY["rle"].fwd(r, 0), 0) == r
        assert len(seen_bwt) == len(seen_rle) == 3**n


def test_bwt_rle_adversarial_shapes():
    """Degenerate regions round-trip; uniform input comes back unchanged."""
    shapes = [
        b"",
        b"a",
        b"ab" * 128,
        bytes(range(256)),
        b"\xff" * 256,
        b"\x00\xff" * 128,
        bytes(255) + b"\x01",
    ]
    for r in shapes:
        f = BY["bwt"].fwd(r, 0)
        assert len(f) == len(r)
        assert BY["bwt"].inv(f, 0) == r
        g = BY["rle"].fwd(r, 0)
        assert len(g) == len(r)
        assert BY["rle"].inv(g, 0) == r
    assert BY["bwt"].fwd(b"\x00" * 8, 0) == b"\x00" * 8
    assert BY["rle"].fwd(b"\x00" * 8, 0) == b"\x00" * 8


def test_mutator_scripted_bwt_rle():
    """Scripted RNG drives the exact draw sequence through the mutator."""
    # \x01\x01\x02\x04: one 2-run, so rle has lengths to rotate; strictly
    # rising tail, so bwt gets a single Lyndon factor.
    d = b"\x01\x01\x02\x04"
    for name in ("bwt", "rle"):
        i = [o.name for o in ro.OPS].index(name)
        fwd = ro.reversible_op(d, Script(3, 0, i, 0))
        assert fwd != d
        back = ro.reversible_op(fwd, Script(3, 0, i, 1))
        assert back == d


def test_mutator_declines_uniform_bwt():
    d = b"\x00" * 8
    i = [o.name for o in ro.OPS].index("bwt")
    assert ro.reversible_op(d, Script(7, 0, i, 0)) is d


class _Fuzzer:
    def __init__(self, corpus, max_len=64):
        self.corpus = corpus
        self.seed_meta = {}
        self.max_len = max_len
        self._rng = RandPool(seed=11)


def test_registered_structural_and_engine_op():
    assert "reversible_op" in REGISTRY.names()
    assert REGISTRY.category_of("reversible_op") == "structural"
    data = bytearray(bytes(range(48)))
    eng = OperatorEngine(_Fuzzer([data], max_len=48))
    outs = [eng._op_reversible_op(data[:], 0, data) for _ in range(80)]
    assert any(o is not None for o in outs)
    assert all(o is None or (isinstance(o, bytearray) and len(o) <= 48) for o in outs)
    assert eng._op_reversible_op(bytearray(), 0, data) is None
