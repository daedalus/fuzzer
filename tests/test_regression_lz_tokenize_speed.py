"""Regression: ``_lz_tokenize`` scanned every window position per byte.

100 ms per call on 4 KB ffmpeg inputs (24 s of a 574 s profile). The hash
chain visits only positions sharing the first ``min_match`` bytes; output
must stay token-for-token identical to the naive greedy parse below.
"""

import time

import pytest

from fuzzer_tool.core.mutations.structured import _lz_tokenize

_MIN_MATCH = 3
_SHIFT_RATIO_MAX = 2.2  # geometric mean of fixed (~1) and shifting (~4.5)
_STALE_RATIO_MAX = 20.0  # geometric mean of fixed (~4.5) and stale walk (>= 93)


def _naive(block: bytearray, min_match: int, max_match: int, window: int = 32768) -> list[tuple]:
    """The pre-fix parser, verbatim but for the window parameter: the oracle."""
    tokens: list[tuple] = []
    i = 0
    while i < len(block):
        best_dist, best_len = 0, 0
        search_start = max(0, i - window)
        for j in range(search_start, i):
            match_len = 0
            while (
                match_len < max_match
                and i + match_len < len(block)
                and block[j + match_len] == block[i + match_len]
            ):
                match_len += 1
            if match_len > best_len:
                best_dist = i - j
                best_len = match_len
        if best_len >= min_match:
            tokens.append(("ref", best_dist, best_len))
            i += best_len
        else:
            tokens.append(("lit", block[i]))
            i += 1
    return tokens


def _lcg_bytes(n: int, seed: int, alphabet: int) -> bytearray:
    out = bytearray(n)
    x = seed
    for k in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[k] = (x >> 16) % alphabet
    return out


_CASES = {
    "low_entropy": _lcg_bytes(700, 1, 4),
    "text": bytearray(b"RIFF....WAVEfmt " * 20 + b"data" + bytes(range(64)) * 3),
    "all_zero": bytearray(300),
    "high_entropy": _lcg_bytes(500, 7, 256),
    "overlapping_run": bytearray(b"ab" + b"a" * 200 + b"abcabcabc" * 10),
    "tiny": bytearray(b"abcdefgh"),
}


@pytest.mark.parametrize("name", sorted(_CASES))
@pytest.mark.parametrize("max_match", [3, 4, 64])
def test_regression_lz_tokenize_matches_naive(name, max_match):
    block = _CASES[name]
    max_match = min(max_match, len(block) - 1)
    assert _lz_tokenize(bytearray(block), _MIN_MATCH, max_match) == _naive(
        bytearray(block), _MIN_MATCH, max_match
    )


def test_control_oracle_against_itself():
    """Hard Rule 46: the naive oracle must be window- and case-sensitive.

    Comparing the oracle with itself cannot fail; instead each axis that
    could break the oracle (window size, block content) must move the
    parse. A different window on the same block and the same window on a
    different block both have to change the output.
    """
    block = _CASES["low_entropy"]
    other = _CASES["high_entropy"]
    assert _naive(bytearray(block), _MIN_MATCH, 64) != _naive(
        bytearray(block), _MIN_MATCH, 64, window=_SMALL_WINDOW
    ), "oracle ignores its window parameter"
    assert _naive(bytearray(block), _MIN_MATCH, 64) != _naive(bytearray(other), _MIN_MATCH, 64), (
        "oracle ignores block content"
    )


def test_does_not_mutate_block():
    block = bytearray(_CASES["text"])
    before = bytes(block)
    _lz_tokenize(block, _MIN_MATCH, 64)
    assert bytes(block) == before


def _cpu_seconds(fn) -> float:
    """Min-of-3 CPU time of this thread: preemption under CI load does not count
    (wall clock read 56 ms for a ~4 ms parse)."""
    best = float("inf")
    for _ in range(3):
        t = time.thread_time()
        fn()
        best = min(best, time.thread_time() - t)
    return best


def _cpu_ratio(fn, control) -> float:
    """Min-of-5 CPU time of *fn* over *control*, samples interleaved.

    Back to back, one slow spell covered every sample of a side: healthy code
    read 2.40 on CI and 2.97 here under load (interleaved: 1.65 at most).
    """
    best = [float("inf")] * 2
    for _ in range(5):
        for side, call in enumerate((fn, control)):
            t = time.thread_time()
            call()
            best[side] = min(best[side], time.thread_time() - t)
    return best[0] / best[1]


def test_4k_block_is_fast():
    """Adversarial: the profiled size; naive took ~100 ms here (~4 ms now)."""
    block = _lcg_bytes(4096, 3, 16)
    assert _cpu_seconds(lambda: _lz_tokenize(block, _MIN_MATCH, 64)) < 0.05


_SMALL_WINDOW = 16  # lets a short block cross the window edge many times


@pytest.mark.parametrize("name", ["low_entropy", "all_zero", "overlapping_run", "text"])
def test_regression_lz_tokenize_window_edge_matches_naive(monkeypatch, name):
    """Chain entries leaving the window are skipped, not matched.

    Hard Rule 46: the windowed oracle is first verified against itself at
    the small window (a second independent run, here via the same
    parameterized call on a copy) so the comparison below cannot pass on a
    broken oracle.
    """
    import fuzzer_tool.core.mutations.structured as structured

    monkeypatch.setattr(structured, "_LZ_WINDOW", _SMALL_WINDOW)
    block = _CASES[name]

    # Control (Hard Rule 46): the oracle must be window-sensitive on this
    # block -- the small-window parse differs from the default-window one.
    # A control that could not fail would only prove _naive == _naive.
    small = _naive(bytearray(block), _MIN_MATCH, 8, window=_SMALL_WINDOW)
    wide = _naive(bytearray(block), _MIN_MATCH, 8)
    assert small != wide, "oracle ignores its window parameter"

    want = _naive(bytearray(block), _MIN_MATCH, 8, window=_SMALL_WINDOW)
    assert _lz_tokenize(bytearray(block), _MIN_MATCH, 8) == want


def test_regression_lz_tokenize_past_window_is_fast():
    """Adversarial: 128 KB of zeros walked every stale chain entry (~0.4 s).

    Bounded as a ratio to one window (32 KB, nothing stale): runner speed and
    the coverage tracer cancel. An absolute 0.1 s failed at 0.19 s on the CI
    job that runs under --cov. Measured: fixed 4-5, stale walk 93-258.
    """
    window = bytearray(32 << 10)
    past = bytearray(128 << 10)
    ratio = _cpu_ratio(
        lambda: _lz_tokenize(past, _MIN_MATCH, 258), lambda: _lz_tokenize(window, _MIN_MATCH, 258)
    )
    assert ratio < _STALE_RATIO_MAX


def test_regression_lz_short_match_stale_shift_is_fast():
    """Adversarial (PR #566 review): repeated key with short matches.

    `del chain[:k]` re-copied the surviving chain on every window advance;
    with max_match 8 the outer loop advances every ~8 bytes, so each step
    shifted the whole chain.

    Control: the same block and token count under a window nothing leaves, so
    healthy code reads ~1. A max_match 258 control did other work, and read
    2.40 and 2.64 on CI against a 2.2 bar. Measured: fixed 0.8-1.4, shifting
    chain 3.1-5.2 (one sample each, under load).
    """
    import fuzzer_tool.core.mutations.structured as structured

    window, stale = 256 << 10, 32 << 10
    block = bytearray(window + stale)  # all-zero: one chain, the tail expires entries

    def parse(size: int) -> None:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(structured, "_LZ_WINDOW", size)
            _lz_tokenize(block, _MIN_MATCH, 8)

    assert _cpu_ratio(lambda: parse(window), lambda: parse(window + stale)) < _SHIFT_RATIO_MAX
