"""Redqueen I2S through a guessed repeating XOR key: ``XorGuessEncoder`` (core/rq_encodings.py).

    input  x = plain ^ K, K: 2..40 bytes, unknown
    guess |K| and K from x alone (core/xor_period.py), decrypt: x ^ K
    find "MAGI" in x ^ K at o, write "WXYZ" ^ K[o mod |K| ...]

The lag stage (``--rq-xor-key``) needs |operand| >= |K| + 3: a 4-byte compare
under a 5..40-byte key is out of its reach. Expected bytes come from the
``_xor``/``_oracle`` helpers, not from the module.
"""

import pytest

from fuzzer_tool.core.rq_encodings import (
    XorGuessStage,
    XorKeyStage,
    generate_mutations,
    set_xor_guess_stage,
    set_xor_key_stage,
)
from tests.test_xor_period import _key, _records, _stream, _text, _xor

_INT_A, _INT_B = (0x41424344).to_bytes(4, "little"), (0x5A595857).to_bytes(4, "little")
_STR_A, _STR_B = b"MAGIC_OK", b"OPENSESA"
_OFF = 501


@pytest.fixture(autouse=True)
def _armed():
    """Arm for the test, disarm after: the stage is module state."""
    set_xor_guess_stage(XorGuessStage.ON)
    yield
    set_xor_guess_stage(XorGuessStage.OFF)


def _with(plain: bytes, off: int, field: bytes) -> bytes:
    return plain[:off] + field + plain[off + len(field) :]


def _apply(data: bytes, mutation) -> bytes:
    offsets, repls, _enc = mutation
    buf = bytearray(data)
    for off, chunk in zip(offsets, repls, strict=True):
        buf[off : off + len(chunk)] = chunk
    return bytes(buf)


def _hits(op_a, op_b, size, kind, data, prefix="xor_guess"):
    muts = generate_mutations(op_a, op_b, size, kind, data)
    return [m for m in muts if m[2].name().startswith(prefix)]


@pytest.mark.parametrize("p", [5, 16, 23, 40])
def test_solves_int_compare_under_long_key(p):
    key = _key(p)
    plain = _text(2048)
    data = _xor(_with(plain, _OFF, _INT_A), key)

    hits = _hits(_INT_A, _INT_B, 32, "CMP", data)
    want = _xor(_with(plain, _OFF, _INT_B), key)
    assert want in [_apply(data, m) for m in hits]


def test_lag_stage_misses_same_case():
    """Falsification of the gap: the lag stage alone cannot solve it."""
    set_xor_guess_stage(XorGuessStage.OFF)
    set_xor_key_stage(XorKeyStage.ON)
    try:
        data = _xor(_with(_text(2048), _OFF, _INT_A), _key(16))
        assert _hits(_INT_A, _INT_B, 32, "CMP", data, prefix="xor_") == []
    finally:
        set_xor_key_stage(XorKeyStage.OFF)


def test_solves_string_compare_binary_records():
    key = _key(7)
    plain = _records(2048)
    data = _xor(_with(plain, _OFF, _STR_A), key)

    hits = _hits(_STR_A, _STR_B, 64, "STR", data)
    want = _xor(_with(plain, _OFF, _STR_B), key)
    assert want in [_apply(data, m) for m in hits]


def test_reversed_int_operand():
    """Integer stored big-endian in the input: the reversed encoder writes op_b reversed."""
    key = _key(11)
    plain = _text(2048)
    data = _xor(_with(plain, _OFF, _INT_A[::-1]), key)

    hits = _hits(_INT_A, _INT_B, 32, "CMP", data)
    want = _xor(_with(plain, _OFF, _INT_B[::-1]), key)
    assert want in [_apply(data, m) for m in hits if m[2].name() == "xor_guess_r"]


def test_string_never_reversed():
    key = _key(11)
    data = _xor(_with(_text(2048), _OFF, _STR_A[::-1]), key)
    assert _hits(_STR_A, _STR_B, 64, "STR", data) == []


def test_unkeyed_input_left_to_plain():
    """Key 0: the plain encoder's job, not this stage's."""
    data = _with(_text(2048), _OFF, _INT_A)
    assert _hits(_INT_A, _INT_B, 32, "CMP", data) == []


def test_no_false_hits_on_noise():
    """Adversarial: 64 KiB of hash output, operand absent."""
    assert _hits(_INT_A, _INT_B, 32, "CMP", _stream(b"noise", 1 << 16)) == []


@pytest.mark.parametrize("data", [b"", b"\x00", _INT_A, b"\x00" * 4096])
def test_degenerate_inputs(data):
    assert _hits(_INT_A, _INT_B, 32, "CMP", data) == []


def test_short_operand_skipped():
    """2-byte compare: 2^-16 per offset is too many false hits on a 4 KiB input."""
    key = _key(9)
    data = _xor(_with(_text(4096), _OFF, b"\x12\x34"), key)
    assert _hits(b"\x12\x34", b"\x56\x78", 16, "CMP", data) == []


def test_bytearray_input():
    key = _key(16)
    plain = _text(2048)
    data = _xor(_with(plain, _OFF, _INT_A), key)

    hits = _hits(_INT_A, _INT_B, 32, "CMP", bytearray(data))
    assert _xor(_with(plain, _OFF, _INT_B), key) in [_apply(data, m) for m in hits]


def test_new_input_new_key():
    """Per-input cache: a second input with another key is guessed afresh."""
    plain = _text(2048)
    first = _xor(_with(plain, _OFF, _INT_A), _key(16))
    _hits(_INT_A, _INT_B, 32, "CMP", first)

    key = _key(23)
    second = _xor(_with(plain, _OFF, _INT_A), key)
    hits = _hits(_INT_A, _INT_B, 32, "CMP", second)
    assert _xor(_with(plain, _OFF, _INT_B), key) in [_apply(second, m) for m in hits]


def _oracle(op_a: bytes, data: bytes, key: bytes) -> set[int]:
    """Brute force: offsets where data ^ K holds op_a under a non-zero key window."""
    plain = _xor(data, key)
    n, p = len(op_a), len(key)
    found = set()
    for off in range(len(data) - n + 1):
        window = bytes(key[(off + i) % p] for i in range(n))
        if plain[off : off + n] == op_a and any(window):
            found.add(off)
    return found


def test_matches_brute_force_oracle():
    key = _key(13)
    plain = _with(_with(_text(3000), 100, _INT_A), 2001, _INT_A)  # two keyed copies
    data = bytearray(_xor(plain, key))
    data[700:704] = _INT_A  # unkeyed copy: decrypts to junk, excluded
    data = bytes(data)

    # Control (Hard Rule 46): the oracle finds the keyed copies, not the unkeyed one.
    expected = _oracle(_INT_A, data, key)
    assert {100, 2001} <= expected
    assert 700 not in expected

    hits = _hits(_INT_A, _INT_B, 32, "CMP", data)
    assert {m[0][0] for m in hits if m[2].name() == "xor_guess_p"} == expected


def test_disarmed_no_hit():
    set_xor_guess_stage(XorGuessStage.OFF)
    data = _xor(_with(_text(2048), _OFF, _INT_A), _key(16))
    assert _hits(_INT_A, _INT_B, 32, "CMP", data) == []


def test_cli_flag(monkeypatch):
    from tests.test_lightweight_mode import _cli

    args, _ = _cli(monkeypatch, "--rq-xor-guess")
    assert args.rq_xor_guess is True


def test_in_hail_mary():
    from fuzzer_tool.cli import commands

    assert "rq_xor_guess" in commands._HAIL_MARY_FLAGS


@pytest.mark.parametrize("flag", [False, True])
def test_fuzzer_flag_sets_stage(tmp_path, flag):
    from fuzzer_tool.core import rq_encodings
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus, crashes = tmp_path / "corpus", tmp_path / "crashes"
    corpus.mkdir()
    crashes.mkdir()
    # Start from the opposite state: construction must override it.
    set_xor_guess_stage(XorGuessStage.OFF if flag else XorGuessStage.ON)
    Fuzzer(target="/bin/true", corpus_dir=str(corpus), crashes_dir=str(crashes), rq_xor_guess=flag)
    armed = rq_encodings._guess_stage_fn is rq_encodings._xor_guess_mutations
    assert armed is flag
