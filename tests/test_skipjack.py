"""Tests for the Skipjack block cipher (core/skipjack.py).

Expected values come from the published specification:
"SKIPJACK and KEA Algorithm Specifications", Version 2.0, 29 May 1998
(NIST/NSA), Annex A (Codebook Mode), and the F-table in section II.B.7.
"""

import random

import pytest

from fuzzer_tool.core.skipjack import (
    BLOCK_SIZE,
    F_TABLE,
    KEY_SIZE,
    ROUNDS,
    decrypt_block,
    encrypt_block,
    g,
    g_inv,
    skipjack_decrypt,
    skipjack_encrypt,
    skipjack_permute,
    skipjack_scramble,
    skipjack_unpermute,
)

# NIST specification Annex A: plaintext, cryptovariable -> ciphertext.
SPEC_KEY = bytes.fromhex("00998877665544332211")
SPEC_PLAINTEXT = bytes.fromhex("33221100ddccbbaa")
SPEC_CIPHERTEXT = bytes.fromhex("2587cae27a12d300")


# ── constants and F-table ───────────────────────────────────────────────


def test_parameters_match_the_spec():
    assert BLOCK_SIZE == 8
    assert KEY_SIZE == 10
    assert ROUNDS == 32


def test_f_table_is_a_byte_permutation():
    assert len(F_TABLE) == 256
    assert sorted(F_TABLE) == list(range(256))


def test_f_table_known_entries():
    # Spec section II.B.7: F(7a) = d6, plus the table's endpoints.
    assert F_TABLE[0x7A] == 0xD6
    assert F_TABLE[0x00] == 0xA3
    assert F_TABLE[0xFF] == 0x46


# ── G permutation ──────────────────────────────────────────────────────


def test_g_is_deterministic_and_key_sensitive():
    w = 0x3322
    assert g(w, 0, SPEC_KEY) == g(w, 0, SPEC_KEY)
    assert g(w, 0, SPEC_KEY) != g(w, 0, bytes(10))
    assert g(w, 0, SPEC_KEY) != g(w, 1, SPEC_KEY)


def test_g_matches_the_spec_worked_example():
    # Spec/blog worked example: G_0(3322) = 0baf with key 00998877665544332211.
    assert g(0x3322, 0, SPEC_KEY) == 0x0BAF


@pytest.mark.parametrize("step", [0, 1, 7, 8, 15, 16, 23, 24, 31])
def test_g_inv_inverts_g(step):
    rng = random.Random(step)
    for _ in range(20):
        w = rng.randrange(0x10000)
        assert g_inv(g(w, step, SPEC_KEY), step, SPEC_KEY) == w


@pytest.mark.parametrize(
    "key",
    ["80000000000000000000", "40000000000000000000", "20000000000000000000"],
)
def test_sp800_17_vectors_byte_reversed(key):
    # SP 800-17 prints key, plaintext and ciphertext as one big number, i.e.
    # every byte reversed relative to the specification's order.
    expected = {
        "80000000000000000000": "7a00e49441461f5a",
        "40000000000000000000": "a14ff8bcd1bc9ef9",
        "20000000000000000000": "d7e810385a42aaea",
    }[key]
    plaintext = bytes(BLOCK_SIZE)
    ciphertext = skipjack_encrypt(plaintext[::-1], bytes.fromhex(key)[::-1])
    assert ciphertext[::-1].hex() == expected


# ── encrypt / decrypt ──────────────────────────────────────────────────


def test_nist_codebook_vector():
    assert skipjack_encrypt(SPEC_PLAINTEXT, SPEC_KEY) == SPEC_CIPHERTEXT
    assert skipjack_decrypt(SPEC_CIPHERTEXT, SPEC_KEY) == SPEC_PLAINTEXT


def test_encrypt_block_key_first_matches_spec_order():
    assert encrypt_block(SPEC_KEY, SPEC_PLAINTEXT) == SPEC_CIPHERTEXT
    assert decrypt_block(SPEC_KEY, SPEC_CIPHERTEXT) == SPEC_PLAINTEXT


def test_encrypt_rejects_wrong_lengths():
    with pytest.raises(ValueError, match="block"):
        skipjack_encrypt(b"short", SPEC_KEY)
    with pytest.raises(ValueError, match="block"):
        skipjack_encrypt(b"\x00" * 9, SPEC_KEY)
    with pytest.raises(ValueError, match="key"):
        skipjack_encrypt(SPEC_PLAINTEXT, b"short")
    with pytest.raises(ValueError, match="key"):
        skipjack_encrypt(SPEC_PLAINTEXT, b"\x00" * 11)


def test_decrypt_rejects_wrong_lengths():
    with pytest.raises(ValueError, match="block"):
        skipjack_decrypt(b"short", SPEC_KEY)
    with pytest.raises(ValueError, match="key"):
        skipjack_decrypt(SPEC_CIPHERTEXT, b"short")


def test_encrypt_and_decrypt_accept_bytearray_and_memoryview():
    block = bytearray(SPEC_PLAINTEXT)
    key = bytearray(SPEC_KEY)
    ct = skipjack_encrypt(block, key)
    assert type(ct) is bytes
    assert ct == SPEC_CIPHERTEXT
    assert skipjack_decrypt(memoryview(ct), memoryview(key)) == SPEC_PLAINTEXT


def test_wrong_key_falsification():
    other_key = bytes(10)
    assert skipjack_encrypt(SPEC_PLAINTEXT, other_key) != SPEC_CIPHERTEXT
    assert skipjack_decrypt(SPEC_CIPHERTEXT, other_key) != SPEC_PLAINTEXT


def test_encryption_is_a_bijection_on_64_bit_blocks():
    key = SPEC_KEY
    ciphertexts = {skipjack_encrypt(i.to_bytes(BLOCK_SIZE, "big"), key) for i in range(64)}
    assert len(ciphertexts) == 64

    plaintexts = {skipjack_decrypt(ct, key) for ct in ciphertexts}
    assert plaintexts == {i.to_bytes(BLOCK_SIZE, "big") for i in range(64)}


def test_round_trip_property_random_keys_and_blocks():
    rng = random.Random(2001)
    for _ in range(100):
        block = rng.randbytes(BLOCK_SIZE)
        key = rng.randbytes(KEY_SIZE)
        enc = skipjack_encrypt(block, key)
        assert len(enc) == BLOCK_SIZE
        assert skipjack_decrypt(enc, key) == block


def test_adversarial_zero_and_max_inputs():
    for key in (bytes(KEY_SIZE), bytes([0xFF]) * KEY_SIZE):
        for block in (bytes(BLOCK_SIZE), bytes([0xFF]) * BLOCK_SIZE):
            enc = skipjack_encrypt(block, key)
            assert enc != block
            assert skipjack_decrypt(enc, key) == block


# ── multi-block permute / unpermute ────────────────────────────────────


def test_permute_unpermute_round_trip_exact_multiple():
    data = bytes(range(32))  # four 8-byte blocks
    permuted = skipjack_permute(data, SPEC_KEY)
    assert permuted != data
    assert len(permuted) == len(data)
    assert skipjack_unpermute(permuted, SPEC_KEY) == data


def test_permute_leaves_trailing_bytes_unchanged():
    data = bytes(range(21))  # two full blocks + 5 trailing bytes
    permuted = skipjack_permute(data, SPEC_KEY)
    assert permuted[16:] == data[16:]
    assert skipjack_unpermute(permuted, SPEC_KEY) == data


def test_permute_empty_and_sub_block_data():
    assert skipjack_permute(b"", SPEC_KEY) == b""
    assert skipjack_unpermute(b"", SPEC_KEY) == b""
    short = b"\x01\x02\x03"
    assert skipjack_permute(short, SPEC_KEY) == short
    assert skipjack_unpermute(short, SPEC_KEY) == short


def test_permute_validates_key_even_for_empty_data():
    with pytest.raises(ValueError, match="key"):
        skipjack_permute(b"", b"short")
    with pytest.raises(ValueError, match="key"):
        skipjack_unpermute(b"", b"short")


# ── skipjack_scramble (mutation-operator entry point) ───────────────────


def test_scramble_is_length_preserving():
    data = bytes(range(37))
    out = skipjack_scramble(data, rng=random.Random(0))
    assert len(out) == len(data)


def test_scramble_changes_full_block_data():
    data = bytes(range(16))
    out = skipjack_scramble(data, rng=random.Random(42))
    assert out != data


def test_scramble_short_data_returned_unchanged():
    data = b"\x01\x02\x03"
    assert skipjack_scramble(data, rng=random.Random(0)) == data
    assert skipjack_scramble(b"", rng=random.Random(0)) == b""


def test_scramble_deterministic_given_seeded_rng():
    data = bytes(range(24))
    out_a = skipjack_scramble(data, rng=random.Random(99))
    out_b = skipjack_scramble(data, rng=random.Random(99))
    assert out_a == out_b


def test_scramble_without_rng_falls_back_to_default_pool():
    data = bytes(range(8))
    out = skipjack_scramble(data)
    assert isinstance(out, bytes)
    assert len(out) == len(data)


def test_scramble_operator_is_registered_and_dispatched():
    from types import SimpleNamespace

    from fuzzer_tool.core.operator_registry import REGISTRY
    from fuzzer_tool.core.rand_pool import RandPool
    from fuzzer_tool.services.operators import OperatorEngine

    assert REGISTRY.category_of("skipjack_scramble") == "regularity"
    engine = OperatorEngine(SimpleNamespace(_rng=RandPool(seed=1), max_len=4096))
    data = bytes(range(32))
    out = engine._op_skipjack_scramble(bytearray(data), 0, data)
    assert out is not None
    assert len(out) == len(data)
