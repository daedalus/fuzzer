"""Regression: ``_cobs_enc`` re-sliced the chunk tail every 254 bytes.

O(n^2 / 254) on zero-free spans: 2.3 s for 4 MB. Output must stay
byte-identical to the slicing encoder below.
"""

import time

import pytest

from fuzzer_tool.core.mutations.line_code import _cobs_enc

_BLOCK = 254  # data bytes per full COBS block (code 0xFF)


def _ref_cobs(data: bytes) -> bytes:
    """The pre-fix encoder, verbatim: the oracle."""
    out = bytearray()
    for chunk in data.split(b"\x00"):
        while len(chunk) >= _BLOCK:
            out += b"\xff" + chunk[:_BLOCK]
            chunk = chunk[_BLOCK:]
        out += bytes((len(chunk) + 1,)) + chunk
    return bytes(out)


_RUN = bytes(range(1, 256))  # 255 non-zero bytes

_CASES = {
    "empty": b"",
    "one_zero": b"\x00",
    "zeros": b"\x00" * 5,
    "short": b"ab\x00c",
    "block_minus_1": _RUN[: _BLOCK - 1],
    "block": _RUN[:_BLOCK],
    "block_plus_1": _RUN[: _BLOCK + 1],
    "two_blocks": (_RUN * 2)[: 2 * _BLOCK],
    "block_then_zero": _RUN[:_BLOCK] + b"\x00",
    "long_mixed": (_RUN * 9 + b"\x00") * 3 + _RUN[:7],
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_regression_cobs_enc_matches_reference(name):
    assert _cobs_enc(_CASES[name]) == _ref_cobs(_CASES[name])


def test_control_oracle_against_itself():
    """Hard Rule 46."""
    data = _CASES["long_mixed"]
    assert _ref_cobs(data) == _ref_cobs(data)


def _cpu_seconds(fn) -> float:
    """Min-of-3 CPU time of this thread."""
    best = float("inf")
    for _ in range(3):
        t = time.thread_time()
        fn()
        best = min(best, time.thread_time() - t)
    return best


def test_regression_cobs_enc_zero_free_4mb_is_fast():
    """Adversarial: one 4 MB zero-free chunk; the slicing loop took ~2.3 s."""
    data = b"\x01" * (4 << 20)
    assert _cpu_seconds(lambda: _cobs_enc(data)) < 0.3
