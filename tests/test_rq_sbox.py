"""Redqueen I2S through a target S-box: ``SboxEncoder`` (core/rq_encodings.py).

    input  x  --S[x]-->  b"MAGI"  ==  b"WXYZ"     (cmplog operands)
    search S^-1[b"MAGI"];  write S^-1[b"WXYZ"]

Tables come from the target (``sbox_integrity.byte_tables``). Expected bytes
use the FIPS 197 literals in ``tests/test_sbox_integrity.py``, not the module.
"""

from unittest.mock import patch

import pytest

from fuzzer_tool.core.rq_encodings import BUILTIN_ENCODERS, generate_mutations, set_sbox_encoders
from fuzzer_tool.core.sbox_integrity import byte_tables
from tests.test_sbox_integrity import AES, AES_INV, PRESENT, _build, _flip, _linked, _swap

_STR_A, _STR_B = b"MAGI", b"WXYZ"


def _sub(table: bytes, val: bytes) -> bytes:
    return bytes(table[b] for b in val)


@pytest.fixture(autouse=True)
def _disarm():
    """The encoder list is module state: disarm after every test."""
    yield
    set_sbox_encoders(())


def _apply(data: bytes, mutation) -> bytes:
    offsets, repls, _enc = mutation
    buf = bytearray(data)
    for off, chunk in zip(offsets, repls, strict=True):
        buf[off : off + len(chunk)] = chunk
    return bytes(buf)


def _hits(op_a, op_b, size, kind, data, name):
    return [m for m in generate_mutations(op_a, op_b, size, kind, data) if m[2].name() == name]


def _sbox_names() -> list[str]:
    return [e.name() for e in BUILTIN_ENCODERS if e.name().startswith("sbox_")]


# ── Encoder ────────────────────────────────────────────────────────────


# Control (Hard Rule 46): the inverse the encoder applies undoes the literal
# forward table on every byte, so the pattern search below is meaningful.
def test_control_encoder_inverts_literal_table():
    set_sbox_encoders((("aes", AES),))
    enc = next(e for e in BUILTIN_ENCODERS if e.name() == "sbox_aes")
    assert enc.encode(AES) == [bytes(range(256))]


def test_solves_substituted_string_compare():
    set_sbox_encoders((("aes", AES),))
    data = b"\x00" + _sub(AES_INV, _STR_A) + b"\x00"
    hits = _hits(_STR_A, _STR_B, 32, "STR", data, "sbox_aes")
    assert hits
    assert _apply(data, hits[0]) == b"\x00" + _sub(AES_INV, _STR_B) + b"\x00"


def test_solves_msb_first_integer_compare():
    # Bytes looked up then shifted in MSB-first: the operand is little-endian.
    set_sbox_encoders((("aes", AES),))
    a, b = 0x11223344, 0x55667788
    data = b"\xaa" + _sub(AES_INV, a.to_bytes(4, "big"))
    hits = _hits(a.to_bytes(4, "little"), b.to_bytes(4, "little"), 32, "CMP", data, "sbox_aes_r")
    assert hits
    assert _sub(AES_INV, b.to_bytes(4, "big")) in [m[1][0] for m in hits]


# Falsification: the operand sits in the input unsubstituted: no S-box hit.
def test_falsify_plain_input_no_hit():
    set_sbox_encoders((("aes", AES),))
    data = b"xx" + _STR_A + b"yy"
    names = {m[2].name() for m in generate_mutations(_STR_A, _STR_B, 32, "STR", data)}
    assert not {n for n in names if n.startswith("sbox_")}


def test_falsify_not_applicable():
    set_sbox_encoders((("aes", AES),))
    by = {e.name(): e for e in BUILTIN_ENCODERS}
    # One byte matches by accident; byte order is meaningless for a memcmp.
    assert not by["sbox_aes"].is_applicable(8, "CMP", b"A", b"B")
    assert not by["sbox_aes_r"].is_applicable(32, "STR", _STR_A, _STR_B)


# Adversarial: a corrupted table has values without a preimage; an operand
# holding one cannot come from the lookup, so the encoder yields nothing.
def test_adversarial_value_without_preimage():
    bad = _flip(AES, 0x10)  # S[0x10] := S[0x11]; old S[0x10] unreachable
    set_sbox_encoders((("aes@0x0", bad),))
    enc = next(e for e in BUILTIN_ENCODERS if e.name() == "sbox_aes@0x0")
    assert enc.encode(bytes([AES[0x10], AES[0x20]])) == []

    data = b"\x00" * 8 + bytes([0x10, 0x20])
    assert not _hits(bytes([AES[0x10], AES[0x20]]), _STR_B, 16, "STR", data, "sbox_aes@0x0")


# Adversarial: a duplicated value has two preimages; the lowest is written.
def test_adversarial_duplicate_value_first_preimage():
    bad = _flip(AES, 0x10)
    set_sbox_encoders((("aes@0x0", bad),))
    enc = next(e for e in BUILTIN_ENCODERS if e.name() == "sbox_aes@0x0")
    assert enc.encode(bytes([AES[0x11]] * 2)) == [bytes([0x10, 0x10])]


# ── Gate ───────────────────────────────────────────────────────────────


def test_arming_replaces_previous_tables():
    set_sbox_encoders((("aes", AES),))
    set_sbox_encoders((("aes", AES),))
    assert _sbox_names() == ["sbox_aes", "sbox_aes_r"]

    set_sbox_encoders((("aes_inv", AES_INV),))
    assert _sbox_names() == ["sbox_aes_inv", "sbox_aes_inv_r"]


# Falsification: disarmed, a substituted operand is not solved, even for a
# pair whose armed result was cached before.
def test_falsify_disarmed_no_hit():
    set_sbox_encoders((("aes", AES),))
    data = b"\x00" + _sub(AES_INV, _STR_A)
    assert _hits(_STR_A, _STR_B, 32, "STR", data, "sbox_aes")

    set_sbox_encoders(())
    assert not _sbox_names()
    assert not _hits(_STR_A, _STR_B, 32, "STR", data, "sbox_aes")


# ── Tables from the target ─────────────────────────────────────────────


def test_byte_tables_exact_copy(tmp_path):
    assert byte_tables(_build(tmp_path, AES)) == [("aes", AES)]


def test_byte_tables_keep_corrupted_copy_as_found(tmp_path):
    # The target looks up its own table, corruption included.
    bad = _swap(AES, 3, 9)
    tables = byte_tables(_build(tmp_path, bad))
    assert [t for _label, t in tables] == [bad]
    assert tables[0][0].startswith("aes@0x")


def test_byte_tables_dedupe_identical_copies(tmp_path):
    assert byte_tables(_build(tmp_path, AES, AES)) == [("aes", AES)]


def test_byte_tables_in_linked_library(tmp_path):
    target, _lib = _linked(tmp_path, AES_INV)
    assert ("aes_inv", AES_INV) in byte_tables(target)


# Falsification: 4-bit tables do not map bytes; plain binaries hold no table.
def test_falsify_no_byte_tables(tmp_path):
    assert byte_tables(_build(tmp_path, PRESENT, name="p")) == []
    assert byte_tables(_build(tmp_path, name="e")) == []


def test_missing_target_has_no_tables(tmp_path):
    assert byte_tables(str(tmp_path / "absent")) == []


# ── Wiring ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("flag", [False, True])
def test_fuzzer_flag_sets_encoders(tmp_path, flag):
    from fuzzer_tool.services.fuzzer import Fuzzer

    target = _build(tmp_path, AES)
    # Start from the opposite state: construction must override it.
    set_sbox_encoders(() if flag else (("aes_inv", AES_INV),))
    with patch("os.access", return_value=True):
        Fuzzer(
            target=target,
            corpus_dir=str(tmp_path / "corpus"),
            crashes_dir=str(tmp_path / "crashes"),
            cmplog=False,  # no FIFO left in ~/.cache
            rq_sbox=flag,
        )
    assert _sbox_names() == (["sbox_aes", "sbox_aes_r"] if flag else [])


def test_cli_flag(monkeypatch):
    from tests.test_lightweight_mode import _cli

    args, _ = _cli(monkeypatch, "--rq-sbox")
    assert args.rq_sbox is True


def test_not_in_hail_mary():
    from fuzzer_tool.cli import commands

    assert "rq_sbox" not in commands._HAIL_MARY_FLAGS
