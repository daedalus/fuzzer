"""Repeating-XOR key size and key recovery: ``core/xor_period.py`` (cryptopals 1.6).

    c = plain ^ K (K repeats every p bytes)
    lag p cancels K: c[i] ^ c[i+p] == plain[i] ^ plain[i+p]  -> low Hamming distance
    column j = c[j::p] is plain shifted by one key byte    -> histogram alignment

Inputs are deterministic (sha256-driven, Hard Rule 39); keys come from ``_key``.
"""

import hashlib

import numpy as np
import pytest

from fuzzer_tool.core.xor_period import guess_period, recover_keys

_WORDS = (
    b"the of and to in is was that for it with as his on be at by had are but from or have "
    b"an they which one you were her all she there would their we him been has when who will "
    b"more no if out so said what up its about into than them can only other new some could "
    b"time these two may then do first any my now such like our over man me even most made"
).split()


def _stream(tag: bytes, n: int) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(tag + i.to_bytes(4, "big")).digest()
        i += 1
    return out[:n]


def _text(n: int, tag: bytes = b"t") -> bytes:
    """English-like words; no period of its own."""
    h = _stream(tag, n)
    out = bytearray()
    for i in range(0, len(h) - 1, 2):
        out += _WORDS[h[i] % len(_WORDS)] + (b". " if h[i + 1] < 20 else b" ")
        if len(out) >= n:
            break
    return bytes(out[:n])


def _records(n: int, tag: bytes = b"r") -> bytes:
    """12-byte binary records: small LE ints, mostly zero bytes."""
    h = _stream(tag, n)
    out = bytearray()
    i = 0
    while len(out) < n:
        out += (h[i] % 50).to_bytes(4, "little") + bytes(4) + (h[i + 1] * 7).to_bytes(4, "little")
        i += 2
    return bytes(out[:n])


def _key(p: int, tag: bytes = b"k") -> bytes:
    key = _stream(tag + bytes([p]), p)
    assert any(key)
    return key


def _xor(data: bytes, key: bytes) -> bytes:
    p = len(key)
    return bytes(b ^ key[i % p] for i, b in enumerate(data))


@pytest.mark.parametrize("p", [3, 5, 8, 13, 16, 23, 32, 40])
def test_text_period_and_key(p):
    key = _key(p)
    data = _xor(_text(4096), key)
    assert guess_period(data) == p
    assert key in recover_keys(data, p)


@pytest.mark.parametrize("p", [5, 7, 11, 13])
def test_records_steps_down_to_key_period(p):
    """Adversarial: plaintext with its own 12-byte period. Lags that are multiples of
    both p and 12 score lowest; the guess must step down to p itself."""
    key = _key(p)
    data = _xor(_records(4096), key)
    assert guess_period(data) == p
    assert key in recover_keys(data, p)


def test_two_byte_text_key_found_as_multiple():
    """Text, 2-byte key: lag 2 scores 0.84, above the step-down bar, so the guess is a
    multiple. Still a valid period: recovery returns the key repeated."""
    key = _key(2)
    data = _xor(_text(4096), key)
    g = guess_period(data)
    assert g % 2 == 0
    assert key * (g // 2) in recover_keys(data, g)


def test_multiple_of_period_still_decrypts():
    """A key of period p is also a key of period 2p: recovery there is the same key, doubled."""
    key = _key(8)
    data = _xor(_text(4096), key)
    assert key * 2 in recover_keys(data, 16)


@pytest.mark.parametrize("make", [_text, lambda n: _stream(b"noise", n)])
@pytest.mark.parametrize("n", [160, 4096, 1 << 16])
def test_unkeyed_input_no_period(make, n):
    """Falsification: plain text and random bytes carry no key period."""
    assert guess_period(make(n)) == 0


def test_single_byte_key_left_to_lag_stage():
    """Period 1 has no non-multiple lags to compare against: out of scope (``--rq-xor-key``)."""
    assert guess_period(_xor(_text(4096), b"\x5a")) == 0


@pytest.mark.parametrize("data", [b"", b"A", b"\x00" * 7, b"\x00" * 4096, b"\xab" * 4096])
def test_degenerate_inputs(data):
    """Adversarial: too short, or constant (every lag distance 0)."""
    assert guess_period(data) == 0


@pytest.mark.parametrize("n", range(8, 17))
def test_rows_shorter_than_a_word(n):
    """Adversarial: 8..16 bytes leave 0 or 8 bytes per lag row (popcount word):
    no error, and never a period other than the true one."""
    assert guess_period(_xor(bytes(range(n)), b"\x13\x37")) in (0, 2)


def test_recover_drops_zero_key():
    """Unkeyed records with 12-byte structure: the only key that explains them is 0."""
    assert all(any(k) for k in recover_keys(_records(4096), 12))


def test_recover_short_input():
    assert recover_keys(b"", 4) == ()
    assert recover_keys(b"abc", 4) == ()


def test_sample_cap_bounds_long_inputs():
    """1 MiB input: the estimate reads a bounded prefix and still finds the key."""
    key = _key(23)
    data = _xor(_text(1 << 20), key)
    assert guess_period(data) == 23
    assert key in recover_keys(data, 23)


def test_regression_walsh_matrix_signs():
    """uint8 popcount made 1 - 2 wrap to 255: the transform was not +-1, alignment failed."""
    from fuzzer_tool.core import xor_period

    w = xor_period._WALSH
    assert set(w.ravel().tolist()) == {-1.0, 1.0}
    assert (w @ w == 256 * np.eye(256)).all()
