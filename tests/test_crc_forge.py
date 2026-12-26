"""CRC forging (core/crc_forge.py) and the crc_forge operator (--op-crc-forge).

zlib.crc32 is the oracle throughout: a forged buffer is right only when the
C library agrees.
"""

import zlib

import pytest

from fuzzer_tool.core import crc_forge as cf
from fuzzer_tool.core.operator_registry import _CATEGORIES, REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

TARGET = 0xDEADBEEF
TEXT = b"key=value; name=HELLO; path=/usr/lib; " * 8


def _bits(positions, width=8):
    return [8 * p + b for p in positions for b in range(width)]


@pytest.mark.parametrize("tail", [0, 1, 3, 4, 255, 65536, 1 << 20])
def test_unshift_inverts_zero_bytes(tail):
    # Linear part of appending *tail* zero bytes, taken from zlib itself.
    zeros = bytes(tail)
    for diff in (1, 0x80000000, TARGET):
        moved = zlib.crc32(zeros, diff) ^ zlib.crc32(zeros, 0)
        assert cf.unshift(moved, tail) == diff


@pytest.mark.parametrize("n", [16, 64, 1000, 70000])
def test_forge_hits_target(n):
    data = RandPool(seed=n).randbytes(n)
    out = cf.forge(data, TARGET, n // 2 - 4, 8, _bits(range(4)))
    assert zlib.crc32(out) == TARGET
    assert out[: n // 2 - 4] == data[: n // 2 - 4]
    assert out[n // 2 + 4 :] == data[n // 2 + 4 :]


def test_forge_touches_only_free_bits():
    free = _bits(range(0, 60, 3), width=3)
    out = cf.forge(TEXT, TARGET, 10, 64, free)
    assert zlib.crc32(out) == TARGET
    changed = {
        8 * i + b for i in range(64) for b in range(8) if (out[10 + i] ^ TEXT[10 + i]) >> b & 1
    }
    assert changed and changed <= set(free)


def test_falsification_too_few_free_bits():
    # 31 bits cannot reach all 2^32 values: pick a CRC outside their span.
    free = _bits(range(4))[:31]
    want = zlib.crc32(b"\x00\x00\x00\x80" + bytes(12))
    assert cf.forge(bytes(16), want, 0, 4, free) is None
    assert zlib.crc32(cf.forge(bytes(16), want, 0, 4, _bits(range(4)))) == want


def test_forge_already_there_is_identity():
    assert cf.forge(TEXT, zlib.crc32(TEXT), 0, 8, _bits(range(4))) == TEXT


@pytest.mark.parametrize("seed", range(20))
def test_mutant_keeps_parent_crc(seed):
    parent = RandPool(seed=seed).randbytes(300)
    out = cf.crc_forge(parent, parent, seed * 15, (), RandPool(seed=seed))
    assert out != parent
    assert len(out) == len(parent)
    assert zlib.crc32(out) == zlib.crc32(parent)


@pytest.mark.parametrize("seed", range(20))
def test_text_stays_printable(seed):
    out = cf.crc_forge(TEXT, TEXT, seed * 15, (), RandPool(seed=seed))
    assert out != TEXT
    assert all(0x20 <= c < 0x7F for c in out)
    assert zlib.crc32(out) == zlib.crc32(TEXT)


def test_repairs_earlier_edits_of_another_length():
    # Stacked mutations changed bytes and length: the parent's CRC still holds.
    buf = b"\xff" + TEXT[:100] + TEXT[150:]
    out = cf.crc_forge(buf, TEXT, 40, (), RandPool(seed=3))
    assert zlib.crc32(out) == zlib.crc32(TEXT)


@pytest.mark.parametrize("order", ["little", "big"])
@pytest.mark.parametrize("swap", [False, True])
def test_cmplog_constant_is_solved(order, swap):
    # if (crc32(input) == TARGET): cmplog logged (crc32(parent), TARGET).
    pair = (zlib.crc32(TEXT).to_bytes(4, order), TARGET.to_bytes(4, order))
    pairs = [(b"abcd", b"efgh"), (b"x", b"yy"), pair[::-1] if swap else pair]
    out = cf.crc_forge(TEXT, TEXT, 40, pairs, RandPool(seed=1))
    assert zlib.crc32(out) == TARGET


def test_adversarial_unrelated_pairs_are_ignored():
    pairs = [(b"\x00" * 4, b"\x01" * 4), (zlib.crc32(TEXT).to_bytes(8, "little"), bytes(8))]
    out = cf.crc_forge(TEXT, TEXT, 40, pairs, RandPool(seed=1))
    assert zlib.crc32(out) == zlib.crc32(TEXT)


@pytest.mark.parametrize("n", range(cf.MIN_LEN))
def test_adversarial_short_input_declined(n):
    assert cf.crc_forge(bytes(n), bytes(n), 0, (), RandPool(seed=1)) is None


@pytest.mark.parametrize("fill", [b"\x00", b"\xff", b"\x7f", b"~", b"A"])
@pytest.mark.parametrize("n", [cf.MIN_LEN, cf.MIN_LEN + 1, 63, 64, 65])
@pytest.mark.parametrize("at", [0, 10**6])
def test_adversarial_edges_right_or_declined(fill, n, at):
    parent = fill * n
    out = cf.crc_forge(parent, parent, at, (), RandPool(seed=n))
    assert out is None or (out != parent and zlib.crc32(out) == zlib.crc32(parent))


class _Fuzzer:
    def __init__(self, on: bool):
        self.op_crc_forge = on
        self.cmplog_pairs = []
        self._rng = RandPool(seed=1)
        self.max_len = 4096


def test_registered_and_gated_on_flag():
    assert "crc_forge" in _CATEGORIES["structural"]
    assert "crc_forge" not in REGISTRY.available(_Fuzzer(False), TEXT)
    assert "crc_forge" in REGISTRY.available(_Fuzzer(True), TEXT)
    assert "crc_forge" not in REGISTRY.available(_Fuzzer(True), b"short")


def test_flag_reaches_fuzzer(tmp_path):
    from fuzzer_tool.services.fuzzer import Fuzzer

    dirs = {k: str(tmp_path / k) for k in ("corpus_dir", "crashes_dir")}
    for path in dirs.values():
        (tmp_path / path).mkdir()
    fuzzer = Fuzzer(target="/bin/true", op_crc_forge=True, **dirs)
    assert "crc_forge" in REGISTRY.available(fuzzer, TEXT)


def test_handler_dispatches():
    dispatch = OperatorEngine(_Fuzzer(True)).build_dispatch()
    out = dispatch["crc_forge"](bytearray(TEXT), 40, TEXT)
    assert bytes(out) != TEXT
    assert zlib.crc32(bytes(out)) == zlib.crc32(TEXT)
