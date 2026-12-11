"""Redqueen I2S through an LFSR scrambler keystream: ``LfsrKeyEncoder`` (core/rq_encodings.py).

    input  x = "MAGIC_OK" ^ S   (S: PRBS keystream, s_j = XOR s_{j-t})
    R(y)_j = y_j ^ XOR y_{j-t} annihilates S, so R(x) == R("MAGIC_OK")
    past the first ceil(L/8) bytes: search that in R(input),
    read S = chunk ^ "MAGIC_OK", write "OPENSESA" ^ S (S extended by the recurrence).

A repeating XOR key is the special case s_j = s_{j-8p} (``--rq-xor-key``).
Expected bytes come from ``_prbs``/``_oracle`` below, not from the module.
"""

import hashlib

import pytest

from fuzzer_tool.core.rq_encodings import LfsrKeyStage, generate_mutations, set_lfsr_key_stage

_STR_A, _STR_B = b"MAGIC_OK", b"OPENSESA"
_SEED = 0x5A5A5A5A

# ITU-T O.150 / IEEE 802.11 recurrences as lag sets: s_j = XOR s_{j-t}.
_PRBS7 = (6, 7)  # x^7 + x^6 + 1
_PRBS15 = (14, 15)  # x^15 + x^14 + 1 (DVB energy dispersal)
_WIFI = (4, 7)  # x^7 + x^4 + 1 (802.11 data scrambler)
_PRBS23 = (18, 23)  # x^23 + x^18 + 1
_NOT_IN_TABLE = (1, 3, 4, 13)  # x^13 + x^4 + x^3 + x + 1


@pytest.fixture(autouse=True)
def _armed():
    """Arm for the test, disarm after: the stage is module state."""
    set_lfsr_key_stage(LfsrKeyStage.ON)
    yield
    set_lfsr_key_stage(LfsrKeyStage.OFF)


def _bits_of(lags: tuple[int, ...], nbits: int) -> list[int]:
    """Reference Fibonacci LFSR: seed bits, then s_j = XOR s_{j-t}."""
    width = max(lags)
    s = [(_SEED >> i) & 1 for i in range(width)]
    while len(s) < nbits:
        bit = 0
        for t in lags:
            bit ^= s[-t]
        s.append(bit)
    return s[:nbits]


def _pack(bits: list[int], msb_first: bool) -> bytes:
    out = bytearray()
    for i in range(0, len(bits), 8):
        chunk = bits[i : i + 8] if msb_first else bits[i : i + 8][::-1]
        out.append(int("".join(map(str, chunk)), 2))
    return bytes(out)


def _prbs(lags: tuple[int, ...], n: int, msb_first: bool = True) -> bytes:
    """n keystream bytes."""
    return _pack(_bits_of(lags, 8 * n), msb_first)


def _xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def _scramble(plain: bytes, lags, msb_first: bool = True) -> bytes:
    return _xor(plain, _prbs(lags, len(plain), msb_first))


def _plain(n: int, tag: bytes = b"") -> bytes:
    """Deterministic filler (no RNG: Hard Rule 39)."""
    out = b""
    while len(out) < n:
        out += hashlib.sha256(tag + len(out).to_bytes(4, "big")).digest()
    return out[:n]


def _apply(data: bytes, mutation) -> bytes:
    offsets, repls, _enc = mutation
    buf = bytearray(data)
    for off, chunk in zip(offsets, repls, strict=True):
        buf[off : off + len(chunk)] = chunk
    return bytes(buf)


def _lfsr_hits(op_a, op_b, size, kind, data):
    muts = generate_mutations(op_a, op_b, size, kind, data)
    return [m for m in muts if m[2].name().startswith("lfsr_")]


def _with(plain: bytes, off: int, field: bytes) -> bytes:
    return plain[:off] + field + plain[off + len(field) :]


@pytest.mark.parametrize("lags", [_PRBS7, _PRBS15, _WIFI, _PRBS23])
@pytest.mark.parametrize("msb_first", [True, False])
def test_solves_scrambled_string_compare(lags, msb_first):
    # Falsification: the whole input is scrambled from offset 0; the field sits at
    # an odd offset, so its keystream is mid-sequence, not the seed.
    off = 37
    plain = _plain(96)
    data = _scramble(_with(plain, off, _STR_A), lags, msb_first)
    hits = _lfsr_hits(_STR_A, _STR_B, 64, "STR", data)

    want = _scramble(_with(plain, off, _STR_B), lags, msb_first)
    assert want in [_apply(data, m) for m in hits]


def test_longer_replacement_extends_keystream():
    """op_b longer than op_a: bytes past the matched chunk come from the recurrence."""
    off, op_b = 21, b"OPEN_SESAME_NOW!"
    plain = _plain(80)
    data = _scramble(_with(plain, off, _STR_A), _PRBS15)
    hits = _lfsr_hits(_STR_A, op_b, 64, "STR", data)

    ks = _prbs(_PRBS15, len(plain))
    assert _xor(op_b, ks[off : off + len(op_b)]) in [m[1][0] for m in hits]


@pytest.mark.parametrize("off", [0, 72])
def test_field_at_input_edges(off):
    """Adversarial: field at offset 0 (no bytes before it) and flush with the end."""
    plain = _plain(off + len(_STR_A))
    data = _scramble(_with(plain, off, _STR_A), _PRBS15)
    hits = _lfsr_hits(_STR_A, _STR_B, 64, "STR", data)
    assert {m[0][0] for m in hits} == {off}


def test_unknown_polynomial_no_hit():
    """Falsification: a keystream outside the table must not be 'solved'."""
    data = _scramble(_with(_plain(96), 37, _STR_A), _NOT_IN_TABLE)
    assert _lfsr_hits(_STR_A, _STR_B, 64, "STR", data) == []


def test_operand_satisfying_recurrence_rejected():
    """Adversarial: an operand that is itself a PRBS15 run has a zero residual and
    would match every PRBS15 run in the input."""
    op_a = _prbs(_PRBS15, 8)
    data = _prbs(_PRBS15, 64)
    hits = _lfsr_hits(op_a, _STR_B, 64, "STR", data)
    assert all(m[2].name() != "lfsr_prbs15_msb" for m in hits)


def test_plain_copy_left_to_plain_encoder():
    """Key 0 (unscrambled copy) is the plain encoder's job, not this stage's."""
    data = _plain(40) + _STR_A + _plain(40, b"t")
    assert _lfsr_hits(_STR_A, _STR_B, 64, "STR", data) == []


def test_no_false_hits_on_unrelated_data():
    """Adversarial: 64 KiB of hash output, operand absent: 4-byte residual gate."""
    data = _plain(1 << 16, b"noise")
    assert _lfsr_hits(_STR_A, _STR_B, 64, "STR", data) == []


def _oracle(op_a: bytes, data: bytes, lags: tuple[int, ...]) -> set[int]:
    """Brute force: offsets whose key chunk ^ op_a is non-zero and obeys the
    recurrence on every bit whose lags stay inside the chunk's whole bytes."""
    n, width = len(op_a), max(lags)
    first = -(-width // 8) * 8
    found = set()
    for off in range(len(data) - n + 1):
        key = _xor(data[off : off + n], op_a)
        if not any(key):
            continue
        bits = [(byte >> (7 - i)) & 1 for byte in key for i in range(8)]
        ok = all(bits[j] == _parity(bits[j - t] for t in lags) for j in range(first, 8 * n))
        if ok:
            found.add(off)
    return found


def _parity(bits) -> int:
    out = 0
    for b in bits:
        out ^= b
    return out


def test_matches_brute_force_oracle():
    op_a = b"\x11\x22\x33\x44\x55\x66\x77\x88"
    plain = _plain(120)
    plain = _with(plain, 9, op_a)  # scrambled copy
    data = bytearray(_scramble(plain, _PRBS15))
    data[60:68] = op_a  # plain copy: key 0, excluded
    data = bytes(data)

    # Control (Hard Rule 46): the oracle finds the scrambled copy, skips the plain one.
    expected = _oracle(op_a, data, _PRBS15)
    assert 9 in expected
    assert 60 not in expected

    hits = _lfsr_hits(op_a, b"\x99" * 8, 512, "STR", data)
    got = {m[0][0] for m in hits if m[2].name() == "lfsr_prbs15_msb"}
    assert got == expected


def test_disarmed_no_hit():
    set_lfsr_key_stage(LfsrKeyStage.OFF)
    data = _scramble(_with(_plain(96), 37, _STR_A), _PRBS15)
    assert _lfsr_hits(_STR_A, _STR_B, 64, "STR", data) == []


def test_cli_flag(monkeypatch):
    from tests.test_lightweight_mode import _cli

    args, _ = _cli(monkeypatch, "--rq-lfsr-key")
    assert args.rq_lfsr_key is True


def test_in_hail_mary():
    from fuzzer_tool.cli import commands

    assert "rq_lfsr_key" in commands._HAIL_MARY_FLAGS


@pytest.mark.parametrize("flag", [False, True])
def test_fuzzer_flag_sets_stage(tmp_path, flag):
    from fuzzer_tool.core import rq_encodings
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus, crashes = tmp_path / "corpus", tmp_path / "crashes"
    corpus.mkdir()
    crashes.mkdir()
    # Start from the opposite state: construction must override it.
    set_lfsr_key_stage(LfsrKeyStage.OFF if flag else LfsrKeyStage.ON)
    Fuzzer(target="/bin/true", corpus_dir=str(corpus), crashes_dir=str(crashes), rq_lfsr_key=flag)
    armed = rq_encodings._lfsr_stage_fn is rq_encodings._lfsr_key_mutations
    assert armed is flag


@pytest.mark.parametrize("lags", [_PRBS7, _PRBS15, _PRBS23, (3, 4, 5, 16), (17, 20)])
@pytest.mark.parametrize("msb_first", [True, False])
@pytest.mark.parametrize("m", [3, 8, 9, 40])
def test_extenders_match_reference(lags, msb_first, m):
    """Both keystream extenders continue an 8-byte prefix exactly like the reference LFSR."""
    from fuzzer_tool.core.rq_encodings import BitOrder, _lfsr_extend, _lfsr_extend_block

    order = BitOrder.MSB if msb_first else BitOrder.LSB
    want = _prbs(lags, max(m, 8), msb_first)[:m]
    prefix = want[:8] if m >= 8 else _prbs(lags, 8, msb_first)
    assert _lfsr_extend(prefix, lags, order, m) == want
    assert _lfsr_extend_block(prefix, lags, order, m) == want
