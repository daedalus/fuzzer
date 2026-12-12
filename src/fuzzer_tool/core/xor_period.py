"""Repeating-XOR key size and key recovery from the ciphertext alone (cryptopals 1.6).

    c = plain ^ K, K repeats every p bytes

    size   lag p cancels K: c[i] ^ c[i+p] == plain[i] ^ plain[i+p]. Real plaintext
           (text, small ints) has low lag distance; across a key boundary the key
           difference randomizes it. Lag p scores well below the other lags.
    key    column j (c[j::p]) is the plaintext histogram shifted by K[j]. Columns
           are aligned to each other by XOR cross-correlation (Walsh-Hadamard),
           leaving one unknown byte: the plaintext's most common byte, prior'd
           over 0x00 / 0x20 / 0xFF (binary, text, media fill). All candidates
           are returned; the caller verifies.

The caller verifies a candidate (e.g. finds a cmplog operand in ``c ^ K``):
both functions only rank, they never prove.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_MAX_PERIOD = 40  # cryptopals KEYSIZE range
_MIN_BLOCKS = 4  # periods the input must span for lag statistics
_SAMPLE_MAX = 4096  # bytes read: bounds cost and memory on large inputs

# Lag-distance ratio to the median of non-multiple lags. Measured on 4 KiB:
# keyed text 0.58-0.84, keyed binary 0.24-0.51; unkeyed text >= 0.88, noise >= 0.91.
_ACCEPT_RATIO = 0.8
# Step-down bar for a divisor of the best lag: key 5 in 12-byte records scores
# best at 20 (cancels key and part of the record); lag 5 itself is ~0.45.
_DIVISOR_RATIO = 0.75

# Pass 1 aligns to column 0 by count correlation; later passes maximize each
# column's log-likelihood under the aligned aggregate. Exact keys, text, 4..40
# byte periods (4 seeds each): 512 B 53/156 -> 153/156 with 4 passes; flat after.
_ALIGN_PASSES = 4
_SMOOTH = 0.5  # add-one-half: log of an unseen byte stays finite
# Priors for the plaintext's most common byte. XOR renaming preserves the
# count multiset, so the aligned histogram cannot tell which prior is the
# real one; each prior yields one key candidate, verified by the caller.
# 0x00: binary/packed; 0x20: text; 0xFF: media stuffing (JPEG/MPEG), fill,
# inverted buses.
_PLAIN_MODES = (0x00, 0x20, 0xFF)

_WORD = 8  # bytes per uint64 popcount word
_EXCLUDED = np.iinfo(np.int64).max  # sorts after every real lag distance

_BYTES = np.arange(256)
_PARITY = np.bitwise_count(_BYTES[:, None] & _BYTES[None, :]).astype(np.int64) & 1
_WALSH = (1 - 2 * _PARITY).astype(np.float64)  # +-1; int64 first: uint8 1 - 2 wraps to 255
_XOR_IDX = _BYTES[None, :] ^ _BYTES[:, None]  # row s: u ^ s

# Row p-2, column q-1: lag q is not a multiple of period p.
_NON_MULTIPLE = (
    np.arange(1, _MAX_PERIOD + 1)[None, :] % np.arange(2, _MAX_PERIOD + 1)[:, None]
) != 0


def guess_period(data: bytes) -> int:
    """Most likely key period in 2..40, or 0 when no lag stands out."""
    top = min(_MAX_PERIOD, len(data) // _MIN_BLOCKS)
    if top < 2:
        return 0

    ratio = _lag_ratios(data[: _SAMPLE_MAX + top], top)
    best = int(np.argmin(ratio))
    if ratio[best] > _ACCEPT_RATIO:
        return 0

    # Index i is period i + 2; take the smallest divisor that also stands out.
    best += 2
    for q in range(2, best):
        if best % q == 0 and ratio[q - 2] <= _DIVISOR_RATIO:
            return q
    return best


def _lag_ratios(sample: bytes, top: int) -> np.ndarray:
    """Per period 2..top: lag distance over the median of non-multiple lags."""
    # Row q-1 = sample[q:q+m] ^ sample[:m]; m a multiple of 8 so each row
    # popcounts as uint64 words (6x faster than per byte on 4 KiB).
    arr = np.frombuffer(sample, np.uint8)
    m = (len(arr) - top) // _WORD * _WORD
    win = sliding_window_view(arr, m)[: top + 1]
    lagged = np.ascontiguousarray(win[1:] ^ win[0])
    dist = np.bitwise_count(lagged.view(np.uint64)).sum(axis=1, dtype=np.int64)  # lags 1..top

    # Median of the non-multiple lags per row: sort with excluded lags pushed last.
    mask = _NON_MULTIPLE[: top - 1, :top]
    ranked = np.sort(np.where(mask, dist, _EXCLUDED), axis=1)
    cnt = mask.sum(axis=1)  # >= 1: lag 1 is never a multiple
    rows = np.arange(top - 1)
    med = (ranked[rows, (cnt - 1) // 2] + ranked[rows, cnt // 2]) / 2

    # Constant input: 0 / 0. Never a period.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = dist[1:] / med
    return np.asarray(np.nan_to_num(ratio, nan=np.inf))


def recover_keys(data: bytes, period: int) -> tuple[bytes, ...]:
    """Candidate keys of length *period* (phase 0 = data[0]); all-zero keys dropped."""
    if period < 1:
        return ()
    rows = min(len(data), _SAMPLE_MAX + period) // period
    if rows == 0:
        return ()

    # Per-column byte histograms, one bincount: row j holds column j.
    cols = np.frombuffer(data, np.uint8, count=rows * period).reshape(rows, period)
    flat = (cols + 256 * np.arange(period)).ravel()
    hist = np.bincount(flat, minlength=256 * period).reshape(period, 256).astype(np.float64)

    # shift[j] = K[j] ^ F for one common frame F: argmax of the XOR
    # cross-correlation of column j with the reference.
    spec = hist @ _WALSH
    ref = spec[0]
    for _ in range(_ALIGN_PASSES):
        shift = np.argmax((spec * ref) @ _WALSH, axis=1)
        aligned = np.take_along_axis(hist, _XOR_IDX[shift], axis=1).sum(axis=0)
        ref = np.log(aligned + _SMOOTH) @ _WALSH

    # aligned is the histogram of plain ^ F: its mode is a plain mode ^ F.
    # Which plain mode is real cannot come from the distribution: XOR by any
    # other F' renames byte values and keeps the count multiset, so every
    # candidate concentrates equally (that symmetry is why the byte must be
    # a prior, not a measurement). Priors for the most common plaintext
    # byte: 0x00 binary/packed, 0x20 text, 0xFF media fill (JPEG/MPEG
    # stuffing) and inverted buses. Each prior yields one key candidate;
    # the caller verifies by finding op_a in c ^ K (docstring: rank, never
    # prove), so a wrong prior costs one fruitless find per pair.
    mode = int(np.argmax(aligned))
    keys = ((shift ^ mode ^ m).astype(np.uint8).tobytes() for m in _PLAIN_MODES)
    return tuple(k for k in keys if any(k))
