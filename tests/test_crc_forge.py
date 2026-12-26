"""CRC forging (core/crc_forge.py) and the crc_forge operator (--op-crc-forge).

CRC-32: zlib.crc32 is the oracle. Other models: a bit-by-bit reference written
here, itself checked against the published check values.
"""

import zlib

import pytest

from fuzzer_tool.core import crc32 as crc32_mod
from fuzzer_tool.core import crc_forge as cf
from fuzzer_tool.core import crc_models as cm
from fuzzer_tool.core.operator_registry import _CATEGORIES, REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

TARGET = 0xDEADBEEF
TEXT = b"key=value; name=HELLO; path=/usr/lib; " * 8


CHECK = b"123456789"
BY_NAME = pytest.mark.parametrize("model", cm.CATALOGUE, ids=lambda m: m.name)


def _rev(value, width):
    return sum((value >> i & 1) << (width - 1 - i) for i in range(width))


def _ref_crc(data, m):
    """Textbook bit-serial CRC."""
    reg, top = m.init, m.width - 1
    for byte in data:
        for i in range(8):
            bit = byte >> (i if m.refin else 7 - i) & 1
            feed = reg >> top & 1 ^ bit
            reg = (reg << 1 & (1 << m.width) - 1) ^ (m.poly if feed else 0)
    return (_rev(reg, m.width) if m.refout else reg) ^ m.xorout


@BY_NAME
def test_catalogue_matches_published_check(model):
    assert _ref_crc(CHECK, model) == model.check
    assert model.crc(CHECK) == model.check
    assert dict(cm.all_crcs(CHECK))[model] == model.check


@pytest.mark.parametrize("n", [0, 1, 2, 7, 8, 100, 1000])
def test_bulk_pass_matches_reference(n):
    data = RandPool(seed=n + 1).randbytes(n)
    assert dict(cm.all_crcs(data)) == {m: _ref_crc(data, m) for m in cm.CATALOGUE}


def test_catalogue_shape():
    widths = {m.width for m in cm.CATALOGUE}
    assert len(cm.CATALOGUE) >= 112 and {8, 16, 24, 32, 64} <= widths
    assert len(cm.BY_NAME) == len(cm.CATALOGUE)
    assert all(m.poly & 1 for m in cm.CATALOGUE)  # unshift needs x invertible


def test_large_input_falls_back_to_crc32():
    data = bytes(cm.SCAN_MAX + 1)
    assert cm.all_crcs(data) == ((cm.CRC32, zlib.crc32(data)),)


@BY_NAME
def test_unshift_inverts_shift(model):
    top = 1 << (model.width - 1)
    for nbytes in (0, 1, 5, 4096):
        assert model.unshift(model.shift(top | 1, nbytes), nbytes) == top | 1


@BY_NAME
def test_forge_every_model(model):
    data = RandPool(seed=model.width).randbytes(150)
    want = 0xA5A5A5A5A5A5A5A5 & ((1 << model.width) - 1)
    out = cf.forge(data, want, 40, 16, _bits(range(10)), model)
    assert _ref_crc(out, model) == want
    assert out[:40] == data[:40] and out[56:] == data[56:]


@pytest.mark.parametrize(
    "name", [m.name for m in cm.CATALOGUE if m.width in (16, 24, 32, 64) or m.width == 8]
)
def test_constant_of_any_model_is_solved(name):
    # cmplog logged (crc(parent), CONST) little-endian, as an integer compare does.
    model = cm.BY_NAME[name]
    size = {8: 1, 16: 2, 24: 4, 32: 4, 64: 8}[model.width]
    crc = _ref_crc(TEXT, model)
    const = crc ^ 0x5A
    pairs = [(crc.to_bytes(size, "little"), const.to_bytes(size, "little"))]
    outs = [cf.crc_forge(TEXT, TEXT, 40, pairs, RandPool(seed=s)) for s in range(40)]
    # Narrow hits are often chance, so they are only followed some of the time.
    assert any(out is not None and _ref_crc(out, model) == const for out in outs)


def test_16_bit_crc_in_promoted_operand():
    # uint16_t crc compared as int: a 4-byte operand.
    model = next(m for m in cm.CATALOGUE if m.name == "CRC-16/MODBUS")
    pair = (_ref_crc(TEXT, model).to_bytes(4, "little"), (0xBEEF).to_bytes(4, "little"))
    outs = [cf.crc_forge(TEXT, TEXT, 40, [pair], RandPool(seed=s)) for s in range(20)]
    assert any(_ref_crc(out, model) == 0xBEEF for out in outs if out)


def test_passed_check_names_the_crc_to_keep():
    # cmplog logged crc(parent) == crc(parent): keep that CRC, not CRC-32.
    model = next(m for m in cm.CATALOGUE if m.name == "CRC-32/ISCSI")
    seen = _ref_crc(TEXT, model).to_bytes(4, "little")
    for seed in range(10):
        out = cf.crc_forge(TEXT, TEXT, 40, [(seen, seen)], RandPool(seed=seed))
        assert out != TEXT and _ref_crc(out, model) == _ref_crc(TEXT, model)


@pytest.mark.parametrize("refin", [False, True])
def test_learned_model_is_used(refin):
    # CRC-32K2 (Koopman), not in the catalogue, as ChecksumLearner activates it.
    normal = 0x32583499
    crc32_mod.set_active_model(_rev(normal, 32) if refin else normal, reflect_in=refin)
    try:
        model = cm.from_active(crc32_mod.get_active_model())
        crc = crc32_mod.crc32(TEXT)
        assert _ref_crc(TEXT, model) == crc
        pair = (crc.to_bytes(4, "big"), TARGET.to_bytes(4, "big"))
        out = cf.crc_forge(TEXT, TEXT, 40, [pair], RandPool(seed=1))
        assert crc32_mod.crc32(out) == TARGET
    finally:
        crc32_mod.set_active_model(None)


def test_adversarial_even_polynomial_is_not_a_model():
    assert cm.from_active((0x04C11DB6, 32, 0, 0, False, False)) is None
    assert cm.from_active((None, 32, 0, 0, False, False)) is None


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


def _passed(parent):
    """cmplog evidence that the target checks CRC-32 and the parent passes."""
    crc = zlib.crc32(parent).to_bytes(4, "little")
    return [(crc, crc)]


@pytest.mark.parametrize("seed", range(20))
def test_without_evidence_some_catalogue_crc_is_kept(seed):
    out = cf.crc_forge(TEXT, TEXT, 40, (), RandPool(seed=seed))
    assert out != TEXT
    assert any(_ref_crc(out, m) == _ref_crc(TEXT, m) for m in cm.CATALOGUE if m.width >= 16)


@pytest.mark.parametrize("seed", range(20))
def test_mutant_keeps_parent_crc(seed):
    parent = RandPool(seed=seed).randbytes(300)
    out = cf.crc_forge(parent, parent, seed * 15, _passed(parent), RandPool(seed=seed))
    assert out != parent
    assert len(out) == len(parent)
    assert zlib.crc32(out) == zlib.crc32(parent)


@pytest.mark.parametrize("seed", range(20))
def test_text_stays_printable(seed):
    out = cf.crc_forge(TEXT, TEXT, seed * 15, _passed(TEXT), RandPool(seed=seed))
    assert out != TEXT
    assert all(0x20 <= c < 0x7F for c in out)
    assert zlib.crc32(out) == zlib.crc32(TEXT)


def test_repairs_earlier_edits_of_another_length():
    # Stacked mutations changed bytes and length: the parent's CRC still holds.
    buf = b"\xff" + TEXT[:100] + TEXT[150:]
    out = cf.crc_forge(buf, TEXT, 40, _passed(TEXT), RandPool(seed=3))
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
    # Swapped halves of the CRC and zeros name no model: nothing is solved for.
    crc = zlib.crc32(TEXT).to_bytes(4, "little")
    pairs = [(bytes(4), b"\x01" * 4), (crc[2:] + crc[:2] + b"\x01" * 4, bytes(8)), *_passed(TEXT)]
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
    out = cf.crc_forge(parent, parent, at, _passed(parent), RandPool(seed=n))
    assert out is None or (out != parent and zlib.crc32(out) == zlib.crc32(parent))


class _Fuzzer:
    def __init__(self, on: bool):
        self.op_crc_forge = on
        self.cmplog_pairs = _passed(TEXT)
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
