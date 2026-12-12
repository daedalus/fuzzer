"""Regression tests for the PR #565 Sourcery review findings.

Covers four of the five findings (the fifth, applicability-before-recovery,
is exercised by test_short_compares_skip_recovery here):

1. ``_InputKeys`` concurrency: data+keys published atomically, never
   cross-paired between two different inputs.
2. Instance-scoped stage arming: a second Fuzzer no longer re-arms or
   disarms the first one's guessed-key stage.
3. Content-keyed cache: a fresh ``bytes(buf)`` of equal content reuses the
   recovered keys instead of rerunning the ~0.5 ms recovery.
4. Short compares skip recovery entirely (no ~460 us paid for nothing).
5. ``recover_keys`` covers plaintexts whose most common byte is 0xFF
   (media stuffing / fill), not just 0x00 / 0x20.
"""

import threading

import pytest

from fuzzer_tool.core import rq_encodings
from fuzzer_tool.core.rq_encodings import (
    XorGuessStage,
    generate_mutations,
    set_xor_guess_stage,
)
from fuzzer_tool.core.xor_period import guess_period, recover_keys
from tests.test_rq_xor_guess import _INT_A, _INT_B, _OFF, _hits, _with
from tests.test_xor_period import _key, _text, _xor


def _keyed(plain: bytes, p: int) -> bytes:
    return _xor(_with(plain, _OFF, _INT_A), _key(p))


def test_regression_content_keyed_cache_reuses_recovery():
    """A fresh equal-content bytes object must not rerun key recovery."""
    calls = []
    real_recover = rq_encodings.recover_keys

    def counted(data, period):
        calls.append(1)
        return real_recover(data, period)

    rq_encodings.recover_keys = counted
    try:
        plain = _text(2048)
        first = bytearray(_keyed(plain, 16))
        second = bytes(first)  # different object, same content
        set_xor_guess_stage(XorGuessStage.ON)
        _hits(_INT_A, _INT_B, 32, "CMP", first)
        _hits(_INT_A, _INT_B, 32, "CMP", second)
    finally:
        rq_encodings.recover_keys = real_recover
        set_xor_guess_stage(XorGuessStage.OFF)
    assert sum(calls) == 1, f"recovery ran {sum(calls)} times for equal content"


def test_regression_keys_not_cross_paired_under_threads():
    """Concurrent lookups on different inputs never swap data and keys.

    The emitted mutations decrypt consistently with the input they were
    generated for: after applying a hit, ``out ^ K`` must equal the original
    plaintext at the operand offset. A cross-paired (data, key) breaks that.
    """
    from tests.test_rq_xor_guess import _apply

    plain = _text(4096)
    want = {}
    inputs = []
    for p in (16, 23):
        data = _keyed(plain, p)
        key = _key(p)
        want[data] = _xor(_with(plain, _OFF, _INT_B), key)
        inputs.append(data)

    cache = rq_encodings._input_keys
    cache._data, cache._keys = None, None
    set_xor_guess_stage(XorGuessStage.ON)
    bad = []
    try:
        lock = threading.Lock()

        def worker(data):
            hits = _hits(_INT_A, _INT_B, 32, "CMP", data)
            with lock:
                # Every emitted mutation must land on this input's key.
                if not hits:
                    bad.append((data, "no hits"))
                    return
                outs = [_apply(data, m) for m in hits]
                if want[data] not in outs:
                    bad.append((data, "mutation not the keyed edit"))

        threads = [threading.Thread(target=worker, args=(d,)) for d in inputs * 4]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        set_xor_guess_stage(XorGuessStage.OFF)
        cache._data, cache._keys = None, None
    assert not bad, bad


def test_regression_second_fuzzer_does_not_rearm_first(tmp_path):
    """Instance arming: constructing a second Fuzzer must not touch the
    first instance's rq_stages (PR #565 finding: shared module global)."""
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus, crashes = tmp_path / "c1", tmp_path / "x1"
    corpus.mkdir()
    crashes.mkdir()
    first = Fuzzer(
        target="/bin/true", corpus_dir=str(corpus), crashes_dir=str(crashes), rq_xor_guess=True
    )
    assert first.rq_stages[3] is rq_encodings._xor_guess_mutations

    corpus2, crashes2 = tmp_path / "c2", tmp_path / "x2"
    corpus2.mkdir()
    crashes2.mkdir()
    Fuzzer(
        target="/bin/true", corpus_dir=str(corpus2), crashes_dir=str(crashes2), rq_xor_guess=False
    )
    # The first instance's tuple is untouched even though the module global
    # now says OFF; generate_mutations(stages=first.rq_stages) still fires.
    assert first.rq_stages[3] is rq_encodings._xor_guess_mutations
    plain = _text(2048)
    data = _keyed(plain, 16)
    muts = generate_mutations(_INT_A, _INT_B, 32, "CMP", data, stages=first.rq_stages)
    hits = [m for m in muts if m[2].name().startswith("xor_guess")]
    assert hits, "instance stages did not fire after a second construction"


@pytest.mark.parametrize("data", [b"", b"\x00", _INT_A])
def test_regression_short_compares_skip_recovery(data):
    """Only sub-_GUESS_MIN_OPERAND compares: no recovery may run."""
    calls = []
    import fuzzer_tool.core.xor_period as xp

    real = rq_encodings.recover_keys

    def counted(d, period):
        calls.append(1)
        return real(d, period)

    xp.recover_keys = counted
    set_xor_guess_stage(XorGuessStage.ON)
    try:
        short = b"\x12\x34"  # 2 bytes: below every XorGuessEncoder minimum
        generate_mutations(short, b"\x56\x78", 16, "CMP", data)
    finally:
        xp.recover_keys = real
        set_xor_guess_stage(XorGuessStage.OFF)
    assert calls == [], "recovery ran although no encoder is applicable"


def test_regression_ff_mode_media_fill():
    """A plaintext of 0xFF runs (media stuffing) must recover its key.

    Falsification of the two-prior (0x00 / 0x20) review finding: before the
    third prior, such a plaintext never yielded the real key.
    """
    # Two of every three bytes are 0xFF: the most common plaintext byte,
    # like FF stuffing runs in JPEG/MPEG streams.
    plain = bytes(0xFF if i % 3 else b for i, b in enumerate(_text(4096)))
    data = _xor(_with(plain, _OFF, _INT_A), _key(16))
    period = guess_period(data)
    assert period == 16
    keys = recover_keys(data, period)
    want = _key(16)
    assert want in keys, f"0xFF-mode key not among {keys!r}"
