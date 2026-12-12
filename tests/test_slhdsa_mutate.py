"""SLH-DSA (FIPS 205) signature mutator.

Layouts are derived here from FIPS 205 section 9 / table 2, not from the
module under test: SIG = R (n) | SIG_FORS (k (1 + a) n) | SIG_HT ((h + d len) n),
len = 2n + 3 (lg_w = 4).
"""

import hashlib
from types import SimpleNamespace

import pytest

from fuzzer_tool.core.crypto_consts import CryptoAlgo
from fuzzer_tool.core.mutations.slhdsa import slhdsa_sig_mutate, sniff_slhdsa_sig
from fuzzer_tool.core.operator_registry import REGISTRY, arm_crypto, format_gate_matches
from fuzzer_tool.core.rand_pool import RandPool
from tests.support.scripted_rng import ScriptedRng

MAX_LEN = 1 << 17

# FIPS 205 table 2: name -> (n, h, d, a, k, signature bytes).
TABLE2 = {
    "128s": (16, 63, 7, 12, 14, 7856),
    "128f": (16, 66, 22, 6, 33, 17088),
    "192s": (24, 63, 7, 14, 17, 16224),
    "192f": (24, 66, 22, 8, 33, 35664),
    "256s": (32, 64, 8, 14, 22, 29792),
    "256f": (32, 68, 17, 9, 35, 49856),
}
# Mode indices, module order.
REROLL_R, BLOCK_ZERO, BLOCK_DUP, LAYER_SWAP, FORS_SWAP, LEN_EDGE = range(6)
HDR = b"\x01v"  # harness prefix


def _layout(name):
    n, h, d, a, k, size = TABLE2[name]
    wots = (2 * n + 3) * n
    xmss = wots + (h // d) * n
    fors = k * (1 + a) * n
    assert n + fors + d * xmss == size
    return n, d, k, a, xmss, fors


def _sig(name):
    return hashlib.shake_256(name.encode()).digest(TABLE2[name][5])


def _run(data, choices=(), ints=(), blobs=(), max_len=MAX_LEN):
    rng = ScriptedRng(choice_idxs=list(choices), randints=list(ints), randbytes=list(blobs))
    return slhdsa_sig_mutate(data, rng, max_len)


# ── sniffer ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(TABLE2))
def test_sniffs_every_parameter_set(name):
    assert sniff_slhdsa_sig(_sig(name))
    assert sniff_slhdsa_sig(HDR + _sig(name))


def test_falsify_sniffer():
    sig = _sig("128s")
    assert not sniff_slhdsa_sig(bytes(len(sig)))  # right size, no entropy
    assert not sniff_slhdsa_sig(sig[:-1])  # between sizes
    assert not sniff_slhdsa_sig(b"h" * 65 + sig)  # header over 64 bytes


def test_adversarial_low_entropy_text_of_right_size():
    text = (b"the quick brown fox jumps over the lazy dog " * 200)[:7856]
    assert not sniff_slhdsa_sig(text)


# ── length-preserving modes ───────────────────────────────────────────


def test_reroll_r_replaces_only_r():
    data = HDR + _sig("192s")
    new_r = bytes(range(24))
    out = _run(data, [REROLL_R], blobs=[new_r])

    assert out == HDR + new_r + data[len(HDR) + 24 :]


def test_block_zero_and_dup_on_n_byte_blocks():
    sig = _sig("128s")
    n = 16
    out = _run(sig, [BLOCK_ZERO], [3])  # block 3 after R
    assert out == sig[: n + 3 * n] + bytes(n) + sig[n + 4 * n :]

    out = _run(sig, [BLOCK_DUP], [2, 5])  # block 2 over block 5
    want = bytearray(sig)
    want[n + 5 * n : n + 6 * n] = sig[n + 2 * n : n + 3 * n]
    assert out == bytes(want)


def test_block_dup_same_index_moves_destination():
    sig = _sig("128s")
    n = 16
    out = _run(sig, [BLOCK_DUP], [4, 4])
    assert out[n + 5 * n : n + 6 * n] == sig[n + 4 * n : n + 5 * n]


def test_layer_swap_exchanges_xmss_layers():
    sig = _sig("128s")
    n, d, k, a, xmss, fors = _layout("128s")
    ht = n + fors
    out = _run(sig, [LAYER_SWAP], [1, 4])  # layers 1 and 5 (4 skips 1)

    lay = lambda s, i: s[ht + i * xmss : ht + (i + 1) * xmss]  # noqa: E731
    assert lay(out, 1) == lay(sig, 5) and lay(out, 5) == lay(sig, 1)
    assert out[:ht] == sig[:ht]


def test_fors_swap_exchanges_trees():
    sig = _sig("128f")
    n, d, k, a, xmss, fors = _layout("128f")
    tree = (1 + a) * n
    out = _run(sig, [FORS_SWAP], [0, 0])  # trees 0 and 1

    t = lambda s, i: s[n + i * tree : n + (i + 1) * tree]  # noqa: E731
    assert t(out, 0) == t(sig, 1) and t(out, 1) == t(sig, 0)
    assert out[n + 2 * tree :] == sig[n + 2 * tree :]


# ── len_edge ──────────────────────────────────────────────────────────


def test_len_edge_off_by_one_and_cross_set():
    sig = _sig("128s")
    size, n = 7856, 16
    # Module order: size - n, size - 1, size + 1, size + n, then other sets' sizes with the same n.
    cands = [size - n, size - 1, size + 1, size + n, TABLE2["128f"][5]]
    for idx, want in enumerate(cands):
        out = _run(HDR + sig, [LEN_EDGE, idx])
        body = out[len(HDR) :]
        assert out[: len(HDR)] == HDR and len(body) == want
        assert body[: min(want, size)] == sig[: min(want, size)]
        assert body[size:] == bytes(max(0, want - size))


def test_adversarial_declines():
    assert _run(b"\x00" * 100) is None
    sig = _sig("128s")
    # Every growth candidate exceeds max_len; shrink candidates survive, so
    # the mode declines only when the cands list is empty (max_len below the
    # shortest shrink, i.e. below S - n).
    # max_len == len(sig): growth is filtered, shrink survives (candidate 0
    # is size - n). PR #571 review: the output never exceeds max_len.
    out = _run(sig, [LEN_EDGE, 0], max_len=len(sig))
    assert out is not None and len(out) <= len(sig)


def test_regression_len_edge_grows_under_cap():
    """PR #571 review: under a max_len below the smallest signature (the
    default 4 KiB), the mode used to decline unconditionally. Growth
    candidates within max_len now survive."""
    sig = _sig("128s")
    out = _run(sig, [LEN_EDGE, 3], max_len=len(sig) + 64)  # size + n fits
    assert out is not None and len(out) == len(sig) + 16


def test_fallback_largest_set_that_fits():
    """Armed, unsniffed (zero) input: the tail is read as the largest set that fits."""
    data = bytes(8000)
    out = _run(data, [REROLL_R], blobs=[b"\xaa" * 16])
    assert out[8000 - 7856 : 8000 - 7856 + 16] == b"\xaa" * 16


def test_real_rng_never_raises():
    rng = RandPool(seed=11)
    for data in (_sig("128s"), HDR + _sig("256f"), bytes(20000)):
        for _ in range(24):
            out = slhdsa_sig_mutate(data, rng, MAX_LEN)
            assert out is None or len(out) <= MAX_LEN


# ── wiring ────────────────────────────────────────────────────────────


def test_registered_with_sniffer_and_armed():
    op = "slhdsa_sig_mutate"
    assert REGISTRY.category_of(op) == "format"
    assert format_gate_matches(op, _sig("128s")) is True
    assert format_gate_matches(op, bytes(7856)) is False

    f = SimpleNamespace()
    arm_crypto(f, {CryptoAlgo.SLHDSA})
    assert op in f._live_formats


def test_handler_dispatch():
    from fuzzer_tool.services.operators import OperatorEngine
    from tests.test_regression_operator_registry import _MockFuzzer

    f = _MockFuzzer()
    f.max_len = MAX_LEN
    f._rng = ScriptedRng(choice_idxs=[BLOCK_ZERO], randints=[0])
    data = _sig("128s")

    out = REGISTRY.dispatch(OperatorEngine(f))["slhdsa_sig_mutate"](bytearray(data), 0, data)

    assert bytes(out[16:32]) == bytes(16)
