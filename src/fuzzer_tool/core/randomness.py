"""Statistical randomness battery for byte buffers and fuzzer telemetry.

Clean-room implementations of tests whose *algorithms* are published in
Marsaglia's DIEHARD (public domain, FSU) and NIST SP 800-22 (US Government
work).  No dieharder (GPL-2+) source was translated; only the algorithm
descriptions and the reference chi-square/rank distributions are used, so
this file is MIT-compatible with the rest of the tree.

Two consumers:

1.  ``profile_buffer`` — classify regions of a fuzz input as
    random/compressed, structured, or textual.  Mutating a high-entropy
    region is near-useless work: a byte flip inside a deflate stream or an
    AES block almost always produces a parse-error path already covered.
    The profile lets the operator scheduler skip or downweight those offsets.

2.  ``uniformity_report`` — dieharder's actual architecture: run a test many
    times, collect p-values, then KS-test the p-values against U(0,1).  Any
    fuzzer subsystem that claims a distribution (bandit arm selection is
    uniform, crash inter-arrivals are exponential, coverage discovery is
    Poisson) can be validated this way.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from fuzzer_tool.core.chi_squared import chi_squared_pvalue

__all__ = [
    "monobit",
    "block_frequency",
    "runs_test",
    "byte_chisq",
    "serial_test",
    "lmn_test",
    "gorilla_test",
    "binary_matrix_rank",
    "lagged_autocorrelation",
    "birthday_spacings",
    "kmer_occupancy",
    "cumulative_sums",
    "approximate_entropy",
    "non_overlapping_template_matching",
    "overlapping_template_matching",
    "maurers_universal",
    "compressed_ratio",
    "random_excursions",
    "random_excursions_variant",
    "ks_uniform",
    "kuiper_uniform",
    "fishers_method",
    "uniformity_report",
    "RegionProfile",
    "profile_buffer",
    "CorpusInvariants",
    "corpus_invariants",
    "invariant_mask",
    "permutation_test",
    "repeat_test",
    "shannon_entropy",
    "shannon_entropy_test",
]

_SQRT2 = math.sqrt(2.0)


# ── p-value plumbing ──────────────────────────────────────────────────


def _erfc(x: float) -> float:
    return math.erfc(x)


def _normal_two_sided(z: float) -> float:
    """Two-sided p-value for a standard normal deviate."""
    return _erfc(abs(z) / _SQRT2)


def chisq_sf(x2: float, dof: int) -> float:
    """P(chi^2_dof > x2).  Single source of truth is ``core.chi_squared``."""
    if dof <= 0:
        return 1.0
    return chi_squared_pvalue(x2, dof)


def _bits(data: bytes) -> np.ndarray:
    """Unpack to a uint8 array of 0/1, MSB-first per byte."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


# ── NIST SP 800-22 style tests ────────────────────────────────────────


def monobit(data: bytes) -> float:
    """Frequency (monobit) test.  p-value that #1s == #0s."""
    b = _bits(data)
    n = b.size
    if n < 100:
        return 1.0
    s = 2 * int(b.sum()) - n
    return _erfc(abs(s) / math.sqrt(2.0 * n))


def block_frequency(data: bytes, block_bits: int = 128) -> float:
    """Proportion of 1s within M-bit blocks is chi-square distributed."""
    b = _bits(data)
    n_blocks = b.size // block_bits
    if n_blocks < 2:
        return 1.0
    blocks = b[: n_blocks * block_bits].reshape(n_blocks, block_bits)
    pi = blocks.sum(axis=1) / block_bits
    x2 = 4.0 * block_bits * float(np.sum((pi - 0.5) ** 2))
    return chisq_sf(x2, n_blocks)


def cumulative_sums(data: bytes, mode: str = "forward") -> float:
    """NIST SP 800-22 2.13 cumulative sums (cusum) test.

    Walks the +-1 partial sums of the bit sequence and asks whether the
    largest excursion from zero is improbably far for a sequence this long.
    ``mode="backward"`` runs the identical statistic over the reversed
    sequence, per the NIST spec's two independent directions.
    """
    b = _bits(data)
    n = b.size
    if n < 100:
        return 1.0
    x = 2 * b.astype(np.int64) - 1
    if mode == "backward":
        x = x[::-1]
    s = np.cumsum(x)
    z = float(np.max(np.abs(s)))
    if z == 0.0:
        return 1.0
    sqrt_n = math.sqrt(n)

    def _phi(v: float) -> float:
        return 0.5 * (1.0 + math.erf(v / _SQRT2))

    total = 0.0
    start1 = int(math.floor((-n / z + 1) / 4))
    end1 = int(math.floor((n / z - 1) / 4))
    for k in range(start1, end1 + 1):
        total += _phi((4 * k + 1) * z / sqrt_n) - _phi((4 * k - 1) * z / sqrt_n)
    start2 = int(math.floor((-n / z - 3) / 4))
    end2 = end1
    for k in range(start2, end2 + 1):
        total -= _phi((4 * k + 3) * z / sqrt_n) - _phi((4 * k + 1) * z / sqrt_n)
    return max(0.0, min(1.0, 1.0 - total))


def approximate_entropy(data: bytes, m: int = 2) -> float:
    """NIST SP 800-22 2.12 approximate entropy.

    Compares the frequency of overlapping m-bit and (m+1)-bit patterns; a
    sequence with short-range linear or repetitive structure compresses that
    gap, which is exactly what ApEn measures (unlike ``serial_test``, which
    looks at m-bit frequency alone and can miss structure that only shows up
    across the m -> m+1 transition).
    """
    b = _bits(data)
    n = b.size
    if n < (1 << (m + 2)) or m < 1:
        return 1.0

    def _phi(width: int) -> float:
        ext = np.concatenate([b, b[: width - 1]]) if width > 1 else b
        idx = np.zeros(n, dtype=np.int64)
        for j in range(width):
            idx = (idx << 1) | ext[j : j + n].astype(np.int64)
        counts = np.bincount(idx, minlength=1 << width).astype(np.float64)
        counts = counts[counts > 0]
        freq = counts / n
        return float(np.sum(freq * np.log(freq)))

    apen = _phi(m) - _phi(m + 1)
    chi2 = 2.0 * n * (math.log(2.0) - apen)
    return chisq_sf(chi2, 1 << m)


def _template_positions(width: int) -> int:
    return width


def non_overlapping_template_matching(
    data: bytes,
    template: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0, 1),
    block_len: int | None = None,
) -> float:
    """NIST SP 800-22 2.7: non-overlapping occurrences of *template* per block.

    On a match the scan jumps past the whole template (non-overlapping);
    otherwise it advances one bit. *template* should be non-periodic (no
    proper suffix equals a prefix) -- the default 8 zeros + a 1 is one of
    NIST's own recommended m=9 templates and is aperiodic.

    The chi-square statistic below assumes each block's expected hit count
    ``mu = (block_len - m + 1) / 2**m`` is large enough for the per-block
    count to be approximately normal. The previous default,
    ``max(m * 8, 64)`` = 72 for m=9, gave ``mu`` ~= 0.125 -- almost every
    block sees 0 or 1 hits, the chi-square collapses, and the test returns
    p=1.0 unconditionally regardless of input (verified: constant across
    30 independent RandPool streams). ``block_len`` now defaults to the
    smallest size giving ``mu >= 2`` (NIST's own choice for the m=9 case:
    solving ``2 * 2**m + m - 1`` at m=9 gives exactly NIST's recommended
    M=1032), which restores real statistical power while still tracking
    *m* for other template lengths.
    """
    b = _bits(data)
    n = b.size
    m = len(template)
    block_len = block_len or (2 * (1 << m) + m - 1)
    n_blocks = n // block_len
    if n_blocks < 2:
        return 1.0
    tpl = np.array(template, dtype=np.uint8)
    counts = np.empty(n_blocks, dtype=np.int64)
    for j in range(n_blocks):
        block = b[j * block_len : (j + 1) * block_len]
        i = 0
        c = 0
        limit = block_len - m
        while i <= limit:
            if np.array_equal(block[i : i + m], tpl):
                c += 1
                i += m
            else:
                i += 1
        counts[j] = c
    mu = (block_len - m + 1) / (1 << m)
    var = block_len * (1.0 / (1 << m) - (2.0 * m - 1) / (1 << (2 * m)))
    if var <= 0:
        return 1.0
    chi2 = float(np.sum((counts - mu) ** 2) / var)
    return chisq_sf(chi2, n_blocks)


# Corrected pi values for the recommended (m=9, M=1032) parameterization
# (Hamano & Kaneko's correction of the original NIST SP 800-22 table; the
# original table's small inaccuracy is well documented and widely
# re-derived, most recently in the public comments on SP 800-22 Rev. 1a).
_OTM_PI = (0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865)
_OTM_M = 9
_OTM_BLOCK = 1032


def overlapping_template_matching(data: bytes) -> float:
    """NIST SP 800-22 2.8: overlapping occurrences of an all-ones 9-bit
    template per 1032-bit block, fixed at NIST's own recommended
    parameterization (the reference pi distribution is only tabulated there).
    """
    b = _bits(data)
    n = b.size
    n_blocks = n // _OTM_BLOCK
    if n_blocks < 1:
        return 1.0
    tpl_len = _OTM_M
    limit = _OTM_BLOCK - tpl_len
    v = np.zeros(6, dtype=np.int64)
    for j in range(n_blocks):
        block = b[j * _OTM_BLOCK : (j + 1) * _OTM_BLOCK]
        c = 0
        for i in range(limit + 1):
            if int(block[i : i + tpl_len].sum()) == tpl_len:
                c += 1
        v[min(c, 5)] += 1
    chi2 = 0.0
    for k in range(6):
        exp = n_blocks * _OTM_PI[k]
        chi2 += (v[k] - exp) ** 2 / exp
    return chisq_sf(chi2, 5)


@cache
def _maurer_reference(length: int) -> tuple[float, float]:
    """Expected value and variance of log2(A) for an idealized (Q -> inf)
    Maurer universal-test block, computed directly from the geometric
    distribution P(A=l) = p*(1-p)^(l-1), p=2^-length, rather than a
    transcribed constants table -- this closed form is given directly in
    the NIST spec and its derivations (e.g. Hong & Kadowaki 2103.10660).
    Summed to convergence rather than a fixed iteration count so it stays
    correct at any L instead of only the handful of values a table would
    cover.
    """
    p = 2.0**-length
    e1 = 0.0
    e2 = 0.0
    term_prob = p
    block_idx = 1
    while term_prob > 1e-18 or block_idx < 4:
        log2l = math.log2(block_idx)
        e1 += log2l * term_prob
        e2 += log2l * log2l * term_prob
        term_prob *= 1.0 - p
        block_idx += 1
        if block_idx > 5_000_000:  # pathological guard; never hit for L in normal use
            break
    return e1, e2 - e1 * e1


def maurers_universal(data: bytes, length: int = 6) -> float:
    """NIST SP 800-22 2.9 Maurer's universal statistical test.

    Detects compressibility more directly than entropy-style tests: it
    measures how far apart repeats of the same L-bit block are, which is
    short for anything an LZ-style or dictionary-based parser would also
    find short. *length* (the block width L) defaults small (6) so the
    Q+K block requirement stays reachable at the buffer sizes a single
    mutation region covers, rather than NIST's own recommended L (>=6 with
    K >= 1000*2^L, i.e. tens of KB minimum at L=6 alone).
    """
    b = _bits(data)
    n = b.size
    l_bits = length
    n_blocks = n // l_bits
    q = 10 * (1 << l_bits)
    if n_blocks < q + 2:
        return 1.0
    k_blocks = n_blocks - q
    weights = 1 << np.arange(l_bits - 1, -1, -1, dtype=np.int64)
    blocks = b[: n_blocks * l_bits].reshape(n_blocks, l_bits).astype(np.int64) @ weights
    last_seen = np.full(1 << l_bits, -1, dtype=np.int64)
    last_seen[blocks[:q]] = np.arange(q)
    total = 0.0
    for i in range(q, n_blocks):
        val = blocks[i]
        total += math.log2(i - last_seen[val])
        last_seen[val] = i
    fn = total / k_blocks
    expected, variance = _maurer_reference(l_bits)
    c = 0.7 - 0.8 / l_bits + (4.0 + 32.0 / l_bits) * k_blocks ** (-3.0 / l_bits) / 15.0
    sigma = c * math.sqrt(variance / k_blocks)
    if sigma <= 0:
        return 1.0
    return _erfc(abs((fn - expected) / (_SQRT2 * sigma)))


def compressed_ratio(data: bytes, level: int = 9) -> float:
    """Zlib compression ratio of *data*: ``len(zlib.compress(data, level)) / len(data)``.

    A direct, distribution-free measure of how much the buffer carries
    structure rather than noise. It is deliberately *not* a p-value: on a
    4 KiB sample of genuine randomness zlib always emits a stored block, so
    the null is a point mass at ~1.0027 (4096 + 2-byte header + 5-byte
    stored-block header + 4-byte adler32) with zero variance -- there is no
    distribution to KS-test against. Use it as a binary flag (ratio below a
    threshold) rather than a term in Fisher's method.

    A counter walk (0,1,2,...,255 repeated) compresses to ~0.08 while every
    marginal test passes; a lag-1 AR(1) stream at moderate correlation
    drops to ~0.96. Both are caught here and not by monobit/byte_chisq.
    """
    if not data:
        return 1.0
    return len(zlib.compress(data, level)) / len(data)


def _excursion_cycles(data: bytes) -> tuple[list[np.ndarray], int]:
    b = _bits(data)
    n = b.size
    if n < 100:
        return [], 0
    x = 2 * b.astype(np.int64) - 1
    s = np.concatenate([[0], np.cumsum(x), [0]])
    zero_idx = np.flatnonzero(s == 0)
    cycles = [s[zero_idx[i] + 1 : zero_idx[i + 1]] for i in range(len(zero_idx) - 1)]
    return cycles, len(cycles)


def random_excursions(data: bytes) -> float:
    """NIST SP 800-22 2.14: visits-per-cycle to states +-1..+-4 of the
    cumulative-sum random walk, one chi-square test per state, combined
    into a single p-value via Fisher's method (see module docstring on
    ``fishers_method`` for why that combination is valid here: independent
    p-values under the null).
    """
    cycles, j = _excursion_cycles(data)
    if j < 50:
        return 1.0
    pvals = []
    for state in (-4, -3, -2, -1, 1, 2, 3, 4):
        p_half = 1.0 / (2 * abs(state))
        pi = [1 - p_half] + [0.25 / (state * state) * (1 - p_half) ** (k - 1) for k in range(1, 5)]
        pi.append(p_half * (1 - p_half) ** 4)
        v = np.zeros(6, dtype=np.int64)
        for cyc in cycles:
            c = int(np.count_nonzero(cyc == state))
            v[min(c, 5)] += 1
        chi2 = 0.0
        for k in range(6):
            exp = j * pi[k]
            chi2 += (v[k] - exp) ** 2 / exp
        pvals.append(chisq_sf(chi2, 5))
    return fishers_method(pvals)


def random_excursions_variant(data: bytes) -> float:
    """NIST SP 800-22 2.15: total (not per-cycle) visits to states +-1..+-9
    of the same random walk as :func:`random_excursions`, each compared to
    its expected count via a normal approximation, combined with Fisher's
    method into one p-value.
    """
    cycles, j = _excursion_cycles(data)
    if j < 50:
        return 1.0
    walk = np.concatenate(cycles) if cycles else np.array([], dtype=np.int64)
    pvals = []
    for state in range(-9, 10):
        if state == 0:
            continue
        xi = int(np.count_nonzero(walk == state))
        denom = math.sqrt(2.0 * j * (4.0 * abs(state) - 2.0))
        pvals.append(_erfc(abs(xi - j) / denom))
    return fishers_method(pvals)


def runs_test(data: bytes) -> float:
    """Wald-Wolfowitz runs test on the bit sequence.

    Detects oscillation rate.  Fails hard on run-length-encoded or padded
    regions, which is exactly the signal we want for region classification.
    """
    b = _bits(data)
    n = b.size
    if n < 100:
        return 1.0
    pi = float(b.mean())
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return 0.0  # monobit already rejects; runs test undefined
    v = 1 + int(np.count_nonzero(b[1:] != b[:-1]))
    num = abs(v - 2.0 * n * pi * (1 - pi))
    den = 2.0 * math.sqrt(2.0 * n) * pi * (1 - pi)
    return _erfc(num / den)


def byte_chisq(data: bytes) -> float:
    """Pearson chi-square on the 256-bin byte histogram.

    dieharder's dab_bytedistrib, reduced to the single-stream case.
    """
    if len(data) < 256:
        return 1.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    exp = len(data) / 256.0
    x2 = float(np.sum((counts - exp) ** 2) / exp)
    return chisq_sf(x2, 255)


def serial_test(data: bytes, m: int = 8) -> float:
    """Overlapping m-bit pattern frequency (NIST serial / dieharder sts_serial).

    Picks up short-period structure that the byte histogram misses because it
    slides across byte boundaries.
    """
    b = _bits(data).astype(np.int64)
    n = b.size
    if n < (1 << m) * 5 or m < 2:
        return 1.0

    def window(mm: int) -> np.ndarray:
        """The mm-bit sliding window at every position, as an integer."""
        ext = np.concatenate([b, b[: mm - 1]]) if mm > 1 else b
        idx = np.zeros(n, dtype=np.int64)
        for k in range(mm):
            idx = (idx << 1) | ext[k : k + n]
        return idx

    def psi2_from(idx: np.ndarray, mm: int) -> float:
        if mm <= 0:
            return 0.0
        counts = np.bincount(idx, minlength=1 << mm)
        return float(counts @ counts) * (1 << mm) / n - n

    # The (m-1)-bit window is the m-bit window with its last bit dropped,
    # and the windows are built most-significant-bit first, so
    #
    #     idx_{m-1}[i] == idx_m[i] >> 1
    #
    # exactly -- wraparound included, since both wrap circularly over the
    # same n positions. Building the second window from scratch recomputed
    # m-1 shifts and a second concatenate for a value already in hand.
    idx_m = window(m)
    d1 = psi2_from(idx_m, m) - psi2_from(idx_m >> 1, m - 1)
    # NIST SP 800-22: nabla psi^2_m ~ chi^2(2^(m-1))
    return chisq_sf(d1, 1 << (m - 1))


def lmn_test(data: bytes, l: int = 4, m: int = 4, n: int = 4) -> float:  # noqa: E741
    """rgb_lmn: chi-square on gapped l-bit/skip-m/n-bit sliding windows.

    dieharder describes this as a "supertest" that subsumes bitdist (m=0)
    and serial_test (m=0, n=0): at every bit offset, take *l* bits, skip
    *m*, take *n* more, and concatenate into an (l+n)-bit integer. Under the
    null those integers are uniform over ``2**(l+n)`` values.

    The gap is the point. serial_test only ever looks at contiguous bits, so
    a format that interleaves two independent fields at a fixed bit stride
    (bit-plane data, packed flag/value pairs) can pass every contiguous test
    while failing this one the moment the gap lines up with the stride.

    Overlapping windows are not independent draws: a raw chi-square on their
    counts gave U-shaped null p-values (~2x the nominal rejection rate). The
    statistic is taken in the Walsh basis instead, where it is exact (see
    _lmn_weights).
    """
    if l < 1 or n < 0 or m < 0:
        return 1.0
    w = l + n
    if w < 1 or w > 20:
        return 1.0
    span = l + m + n
    b = _bits(data).astype(np.int64)
    total = b.size
    if total < (1 << w) * 5 or total < span:
        return 1.0
    ext = np.concatenate([b, b[: span - 1]]) if span > 1 else b
    idx = np.zeros(total, dtype=np.int64)
    for k in range(l):
        idx = (idx << 1) | ext[k : k + total]
    for k in range(l + m, span):
        idx = (idx << 1) | ext[k : k + total]
    counts = np.bincount(idx, minlength=1 << w)
    walsh = _fwht(counts.astype(np.float64))
    weights, df = _lmn_weights(l, m, n)
    x2 = float(walsh * walsh @ weights) / total
    return chisq_sf(x2, df)


def _fwht(a: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform: out[t] = sum_v a[v] * (-1)^popcount(v & t)."""
    a = a.copy()
    h = 1
    while h < a.size:
        pairs = a.reshape(-1, 2, h)
        lo, hi = pairs[:, 0, :].copy(), pairs[:, 1, :]
        pairs[:, 0, :] += hi
        pairs[:, 1, :] = lo - hi
        h *= 2
    return a


@cache
def _lmn_weights(l: int, m: int, n: int) -> tuple[np.ndarray, int]:  # noqa: E741
    """Per-Walsh-coefficient weights 1/mult(T) and the chi-square df.

    Window bit j sits at stream offset pos[j]. Coefficient T sums the parity
    of offsets P(T) over every circular position, so any translate P(T)+d
    that also fits the window gives the *same* sum. Each translation class
    is one N(0, n) variable, so weighting by 1/mult(T) counts it once:

        x2 = sum_T W_T^2 / (n * mult(T))  ~  chi2(#classes)

    Contiguous (m=0): #classes = 2^(w-1), NIST's nabla-psi^2 df.
    """
    w = l + n
    span = l + m + n
    pos = np.array([*range(l), *range(l + m, span)], dtype=np.int64)

    # Each T (MSB = window bit 0) as a bitmask over stream offsets.
    t = np.arange(1 << w, dtype=np.int64)
    bits = (t[:, None] >> (w - 1 - np.arange(w))) & 1
    offs = bits @ (np.int64(1) << pos)
    window = int((np.int64(1) << pos).sum())

    # mult(T): shifts d with (P(T) + d) still inside the window.
    mult = np.zeros(t.size, dtype=np.int64)
    for d in range(-(span - 1), span):
        moved = offs << d if d >= 0 else offs >> -d
        lost = 0 if d >= 0 else offs & ((1 << -d) - 1)
        mult += (lost == 0) & ((moved & ~window) == 0)

    weights = np.zeros(t.size)
    weights[1:] = 1.0 / mult[1:]
    return weights, round(weights.sum())


def gorilla_test(data: bytes, lag: int = 2) -> float:
    """Marsaglia-Tsang's "gorilla" monkey test: strided monobit at a fixed lag.

    The original decimates the RNG's real-valued stream at every *lag*-th
    call and Z-tests the running sum against its Gaussian null. The bit-level
    analogue for a byte buffer: pick out every *lag*-th bit and monobit-test
    that decimated stream. A format that stripes independent data across a
    fixed bit period -- one flag bit per pixel, one parity bit per word --
    shows up here even though the un-decimated stream monobits clean, because
    monobit only ever sees the *sum* over all positions and this test isolates
    one phase of a periodic structure.
    """
    if lag < 1:
        return 1.0
    b = _bits(data)
    strided = b[::lag]
    n = strided.size
    if n < 100:
        return 1.0
    s = 2 * int(strided.sum()) - n
    return _erfc(abs(s) / math.sqrt(2.0 * n))


# ── GF(2) binary matrix rank ──────────────────────────────────────────


def _rank_probabilities(rows: int, cols: int) -> dict[int, float]:
    """Exact P(rank = r) for a uniform random GF(2) matrix.

    p_r = 2^(r(rows+cols-r) - rows*cols)
          * prod_{i=0}^{r-1} (1-2^(i-cols))(1-2^(i-rows)) / (1-2^(i-r))
    """
    out: dict[int, float] = {}
    m = min(rows, cols)
    for r in range(m + 1):
        log_p = r * (rows + cols - r) - rows * cols
        prod = 1.0
        for i in range(r):
            prod *= (1.0 - 2.0 ** (i - cols)) * (1.0 - 2.0 ** (i - rows))
            prod /= 1.0 - 2.0 ** (i - r)
        out[r] = (2.0**log_p) * prod
    return out


def _batch_gf2_rank(mats: np.ndarray, cols: int) -> np.ndarray:
    """Vectorized GF(2) rank of K matrices given as (K, rows) bitmask rows.

    One numpy pass per column, so ``cols`` iterations regardless of K.
    """
    mats = mats.astype(np.uint64, copy=True)
    k, rows = mats.shape
    rank = np.zeros(k, dtype=np.int32)
    pivot = np.zeros(k, dtype=np.int64)
    ridx = np.arange(rows)[None, :]

    for col in range(cols):
        bit = np.uint64(1) << np.uint64(cols - 1 - col)
        valid = ((mats & bit) != 0) & (ridx >= pivot[:, None])
        active = valid.any(axis=1)
        if not active.any():
            continue
        sel = np.flatnonzero(active)
        first = np.argmax(valid[sel], axis=1)
        pr = pivot[sel]
        # swap pivot row with the first row holding the bit
        tmp = mats[sel, pr].copy()
        mats[sel, pr] = mats[sel, first]
        mats[sel, first] = tmp
        pivots = mats[sel, pr]
        elim = (mats[sel] & bit) != 0
        elim[np.arange(sel.size), pr] = False
        mats[sel] = np.where(elim, mats[sel] ^ pivots[:, None], mats[sel])
        pivot[sel] += 1
        rank[sel] += 1
    return rank


def binary_matrix_rank(data: bytes, rows: int = 32, cols: int = 32) -> float:
    """Rank of GF(2) submatrices vs. the exact rank distribution.

    This is the test that catches F2-linear structure — LFSRs, Mersenne
    Twister low bits, CRC tables, xorshift streams.  Nothing currently in the
    tree does this; ``berlekamp_massey.py`` measures linear complexity of a
    single sequence, which is the 1-D cousin.
    """
    assert cols <= 64
    bits_per = rows * cols
    n = (len(data) * 8) // bits_per
    if n < 30:
        return 1.0
    b = _bits(data)[: n * bits_per].reshape(n * rows, cols).astype(np.uint64)
    weights = np.uint64(1) << np.arange(cols - 1, -1, -1, dtype=np.uint64)
    mats = (b * weights).sum(axis=1).reshape(n, rows)

    ranks = _batch_gf2_rank(mats, cols)
    probs = _rank_probabilities(rows, cols)
    full = min(rows, cols)
    # standard 3-bin collapse: full, full-1, <= full-2
    obs = np.array(
        [
            int(np.count_nonzero(ranks == full)),
            int(np.count_nonzero(ranks == full - 1)),
            int(np.count_nonzero(ranks <= full - 2)),
        ],
        dtype=np.float64,
    )
    p_full = probs[full]
    p_m1 = probs[full - 1]
    exp = np.array([p_full, p_m1, 1.0 - p_full - p_m1]) * n
    exp = np.maximum(exp, 1e-12)
    x2 = float(np.sum((obs - exp) ** 2 / exp))
    return chisq_sf(x2, 2)


# ── correlation / spacing tests ───────────────────────────────────────


def lagged_autocorrelation(
    data: bytes, lags: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
) -> dict[int, float]:
    """Per-lag byte autocorrelation, as a normal-deviate p-value.

    dieharder's rgb_lagged_sums.  For a fuzz input, a strong p at lag L is a
    direct estimate of record stride — complementary to the FFT approach in
    ``periodicity.py`` and much cheaper for small L.
    """
    x = np.frombuffer(data, dtype=np.uint8).astype(np.float64)
    out: dict[int, float] = {}
    if x.size < 64:
        return {lag: 1.0 for lag in lags}
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    for lag in lags:
        if lag >= x.size:
            out[lag] = 1.0
            continue
        r = float(np.dot(xc[:-lag], xc[lag:])) / denom if denom > 0 else 0.0
        z = r * math.sqrt(x.size - lag)
        out[lag] = _normal_two_sided(z)
    return out


def birthday_spacings(data: bytes, word_bits: int = 24, n_points: int = 512) -> float:
    """Marsaglia's birthday-spacings test.

    Sorted samples, first differences, count of *repeated* spacings; that
    count is Poisson with lambda = n^3 / (4 * 2^word_bits).  Marsaglia's
    original parameters (24-bit words, 512 points) give lambda = 2.0, which
    is the regime where the Poisson tail actually discriminates -- with
    32-bit words lambda drops to 0.008 and the test is degenerate.

    Fuzzing relevance: offset/pointer tables inside a container format show
    an excess of repeated spacings, because records are equally sized.  A
    rejection here together with a rejection in the lag test is a reliable
    "this region is an index table" signal.
    """
    mask = (1 << word_bits) - 1
    avail = len(data) // 4
    if avail < n_points or n_points < 64:
        return 1.0
    words = (np.frombuffer(data[: avail * 4], dtype=np.uint32)[:n_points].astype(np.int64)) & mask
    spacings = np.diff(np.sort(words))
    spacings.sort()
    dup = int(np.count_nonzero(spacings[1:] == spacings[:-1]))
    lam = (n_points**3) / (4.0 * (2.0**word_bits))
    # two-sided Poisson tail with a mid-p correction: the duplicate count is
    # a small integer, so the plain tail is heavily discretized and its
    # p-values are not uniform under the null (verified empirically).
    cdf, term = 0.0, math.exp(-lam)
    for k in range(dup):
        cdf += term
        term *= lam / (k + 1)
    pmf = term  # P(X == dup)
    lower = cdf + 0.5 * pmf  # mid-p P(X <= dup)
    upper = 1.0 - cdf - 0.5 * pmf
    return max(0.0, min(1.0, 2.0 * min(lower, upper)))


def kmer_occupancy(data: bytes, tuple_bits: int | None = None) -> float:
    """OPSO-family occupancy test: how many w-bit tuples never appear.

    Occupancy only discriminates when the fill ratio lambda = n/cells is O(1):
    with lambda >> 1 every cell is hit and the statistic is identically zero,
    with lambda << 1 almost none are.  So the tuple width is chosen from the
    window size rather than fixed at a byte multiple -- this is why dieharder
    parameterises OPSO/OQSO/DNA by bit width (10/9/2 bits) instead of by byte
    count.

    Interpretation: a *deficit* of missing cells means a restricted alphabet
    (text, base64, an opcode stream); an *excess* means a repetitive or
    run-length-coded region.
    """
    bits = _bits(data)
    if bits.size < 4096:
        return 1.0
    if tuple_bits is None:
        # target lambda ~= 2  =>  cells ~= n/2
        n_avail = bits.size
        tuple_bits = int(round(math.log2(max(2.0, n_avail / 2.0))))
        tuple_bits = max(8, min(22, tuple_bits))
    cells = 1 << tuple_bits
    n = bits.size // tuple_bits  # non-overlapping tuples
    if n < 64:
        return 1.0
    tup = bits[: n * tuple_bits].reshape(n, tuple_bits).astype(np.int64)
    weights = 1 << np.arange(tuple_bits - 1, -1, -1, dtype=np.int64)
    idx = tup @ weights
    missing = cells - np.unique(idx).size

    lam = n / cells
    q = math.exp(-lam)
    mean = cells * q
    var = cells * q * (1.0 - (1.0 + lam) * q)
    if var <= 1e-9:
        return 1.0
    return _normal_two_sided((missing - mean) / math.sqrt(var))


# ── p-value aggregation (dieharder's real contribution) ───────────────


def _ks_exact_cdf(n: int, d: float) -> float:
    """Marsaglia exact P(D_n < d) — shared implementation in ``ks_pvalue``."""
    from fuzzer_tool.core.ks_pvalue import ks_exact_cdf

    return ks_exact_cdf(n, d)


def ks_uniform(pvalues: list[float] | np.ndarray, exact: bool = True) -> float:
    """One-sample KS test of p-values against U(0,1).  Returns a meta p-value."""
    p = np.sort(np.asarray(pvalues, dtype=np.float64))
    n = p.size
    if n < 3:
        return 1.0
    i = np.arange(1, n + 1)
    d_plus = float(np.max(i / n - p))
    d_minus = float(np.max(p - (i - 1) / n))
    d = max(d_plus, d_minus)
    if exact and n <= 140:
        return max(0.0, 1.0 - _ks_exact_cdf(n, d))
    from fuzzer_tool.core.ks_pvalue import kolmogorov_pvalue_one_sample

    return kolmogorov_pvalue_one_sample(d, n)


def kuiper_uniform(pvalues: list[float] | np.ndarray) -> float:
    """Kuiper's V — the rotation-invariant KS variant.

    MEASURED, NOT ASSUMED: ported on the theory that its tail sensitivity
    would beat KS on the alternatives a fuzzer actually sees.  It does not.
    Power at alpha=0.05 over 400 trials per alternative:

        alternative                 KS      Kuiper   Fisher
        two tiny outliers in 100    0.048   0.043    0.205
        tail-heavy p (x^1.35)       0.920   0.782    0.998
        cyclically shifted uniform  0.045   0.030    0.062

    Kuiper loses to plain KS everywhere, and Fisher wins everywhere.  Its
    genuine advantage is invariance under rotation of a *circular* variate
    with unknown phase, which is not the shape of any aggregation problem in
    this tree.  Use ``fishers_method`` with ``ks_uniform`` as a cross-check;
    this is kept only so the measurement is reproducible.
    """
    p = np.sort(np.asarray(pvalues, dtype=np.float64))
    n = p.size
    if n < 4:
        return 1.0
    i = np.arange(1, n + 1)
    v = float(np.max(i / n - p) + np.max(p - (i - 1) / n))
    en = math.sqrt(n)
    lam = (en + 0.155 + 0.24 / en) * v
    s = sum(
        (4.0 * j * j * lam * lam - 1.0) * math.exp(-2.0 * j * j * lam * lam) for j in range(1, 101)
    )
    return max(0.0, min(1.0, 2.0 * s))


def fishers_method(pvalues: list[float] | np.ndarray) -> float:
    """Fisher's combined probability test.  Sensitive to many small p's."""
    p = np.clip(np.asarray(pvalues, dtype=np.float64), 1e-300, 1.0)
    x2 = float(-2.0 * np.sum(np.log(p)))
    return chisq_sf(x2, 2 * p.size)


def uniformity_report(pvalues: list[float] | np.ndarray) -> dict[str, float]:
    """Aggregate a batch of p-values three ways.

    Fisher is the more powerful of the three on every alternative measured
    (see ``kuiper_uniform``); KS is the useful cross-check because it responds
    to a shifted bulk rather than to extreme individual values.  Disagreement
    is informative: Fisher small with KS large means a few extreme outliers on
    an otherwise uniform background.
    """
    return {
        "ks": ks_uniform(pvalues),
        "kuiper": kuiper_uniform(pvalues),
        "fisher": fishers_method(pvalues),
        "n": float(len(pvalues)),
    }


# ── region profiling for fuzz inputs ──────────────────────────────────


@dataclass
class RegionProfile:
    offset: int
    length: int
    label: str
    confidence: float
    pvalues: dict[str, float] = field(default_factory=dict)

    def mutation_weight(self) -> float:
        """Suggested multiplier on this region's byte-selection probability."""
        return {
            "incompressible": 0.15,  # deflate/encrypted: flips die at the CRC
            "tabular": 1.6,  # offsets/lengths: arithmetic ops pay off
            "textual": 1.3,  # dictionary + token ops pay off
            "repetitive": 0.6,  # padding / run-length filler
            "mixed": 1.0,
        }.get(self.label, 1.0)


def shannon_entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte of *data*."""
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    counts = counts[counts > 0] / len(data)
    return float(-np.sum(counts * np.log2(counts)))


def shannon_entropy_test(data: bytes) -> float:
    """Shannon entropy test for uniformity.

    Converts Shannon entropy to a chi-squared statistic using the
    relationship chi2 ≈ 2*n*ln(2)*(log2(N) - H), where N=256 is the
    alphabet size. Under the null of uniform byte distribution, the
    chi-squared statistic follows a chi^2(255) distribution.

    G overstates chi^2 at small cell counts (16/cell at 4 KiB rejected
    ~1.25% at alpha 0.01); Williams' q = 1 + (N+1)/(6n) corrects it.
    """
    n = len(data)
    if n < 256:
        return 1.0
    h = shannon_entropy(data)
    g = 2.0 * n * math.log(2.0) * (8.0 - h)
    q = 1.0 + 257.0 / (6.0 * n)
    return chisq_sf(g / q, 255)


# Per-test rejection level used by _classify.
_CLASSIFY_ALPHA = 0.01


def _window_stats(pv: dict, window: bytes) -> tuple[float, int, float, float]:
    """(entropy, distinct bytes, printable fraction, min lag p-value) for *window*."""
    h = shannon_entropy(window)
    uniq = len(set(window))
    printable = float(np.mean([32 <= b < 127 or b in (9, 10, 13) for b in window]))
    lag_min = min(pv["lag"].values()) if pv["lag"] else 1.0
    return h, uniq, printable, lag_min


def _tabular_score(
    pv: dict, core: list[float], n_reject: int, h: float, lag_min: float
) -> float | None:
    """Tabular confidence when lag/birthday or core-rejection evidence holds, else None."""
    alpha = _CLASSIFY_ALPHA
    if (lag_min < alpha and pv["birthday"] < 0.05) or (lag_min < alpha and h < 6.0):
        return 1.0 - lag_min
    if n_reject >= 3 and h < 7.5:
        return 1.0 - min(core)
    return None


def _classify(pv: dict, window: bytes) -> tuple[str, float]:
    """Label a window from the test battery plus two cheap summary stats.

    Deliberately ordered most-specific first.  ``birthday_spacings`` is used
    only as a corroborating signal, never alone -- its p-values are heavily
    discretized (see its docstring) so a lone rejection is not trustworthy.
    """
    alpha = _CLASSIFY_ALPHA
    core = [pv["monobit"], pv["runs"], pv["byte_chisq"], pv["serial"], pv["rank"]]
    n_reject = sum(1 for p in core if p < alpha)

    h, uniq, printable, lag_min = _window_stats(pv, window)

    if h < 1.5 or uniq <= 4:
        return "repetitive", 1.0 - h / 1.5
    if n_reject == 0 and h > 7.9 and pv["occupancy"] > alpha:
        return "incompressible", float(np.mean(core))
    if printable > 0.85 and h < 6.5:
        return "textual", printable
    tab = _tabular_score(pv, core, n_reject, h, lag_min)
    if tab is not None:
        return "tabular", tab
    return "mixed", 0.0


def profile_buffer(
    data: bytes, window: int = 4096, stride: int | None = None
) -> list[RegionProfile]:
    """Slide a battery over the input and label each window.

    Cost is roughly 1 ms per 4 KiB window; run it once when a seed is admitted
    to the corpus, cache on the corpus entry, and reuse for every mutation
    round against that seed.
    """
    stride = stride or window
    out: list[RegionProfile] = []
    for off in range(0, max(1, len(data) - window + 1), stride):
        w = data[off : off + window]
        if len(w) < 512:
            break
        pv = {
            "monobit": monobit(w),
            "runs": runs_test(w),
            "byte_chisq": byte_chisq(w),
            "serial": serial_test(w, m=8),
            "rank": binary_matrix_rank(w, 32, 32),
            "occupancy": kmer_occupancy(w),
            "birthday": birthday_spacings(w),
            "lag": lagged_autocorrelation(w),
        }
        label, conf = _classify(pv, w)
        flat = {k: v for k, v in pv.items() if k != "lag"}
        flat.update({f"lag{k}": v for k, v in pv["lag"].items()})
        out.append(RegionProfile(off, len(w), label, conf, flat))
    return out


# ── corpus invariants (rgb_persist, generalized) ──────────────────────


@dataclass
class CorpusInvariants:
    """Bits that never varied across a corpus, plus the caveats that go with it."""

    mask: bytes
    """Per-byte mask; a set bit is a bit that took the same value in every sample."""

    n_samples: int
    common_length: int

    @property
    def fixed_offsets(self) -> list[int]:
        """Offsets where all eight bits were invariant."""
        return [i for i, m in enumerate(self.mask) if m == 0xFF]

    @property
    def partial_offsets(self) -> list[tuple[int, int]]:
        """(offset, mask) where only some bits were invariant.

        These are the interesting ones -- a 0xf0 mask on a big-endian length
        field means the corpus never exercised values above 2^12.
        """
        return [(i, m) for i, m in enumerate(self.mask) if 0 < m < 0xFF]

    @property
    def locked_bit_ratio(self) -> float:
        if not self.mask:
            return 0.0
        # One popcount over the whole mask rather than one per byte: the
        # concatenation of the bytes has the same population count as the
        # sum of theirs, and int.bit_count() runs it word at a time.
        return int.from_bytes(self.mask, "big").bit_count() / (8.0 * len(self.mask))

    def is_structural(self, offset: int) -> bool:
        """Whether *offset* is fully locked.

        NOT a claim that the field is a format constant.  The mask reports what
        did not vary, and cannot distinguish a magic byte from a field the
        corpus simply never exercised.  Validated on 200 synthetic PNGs: all 16
        true header bytes were recovered, but so were the bit-depth byte and the
        high bytes of width/height, because no sample exceeded 4096 pixels.
        Treat as a mutation prior, never as ground truth.
        """
        return 0 <= offset < len(self.mask) and self.mask[offset] == 0xFF


def invariant_mask(samples: list[bytes] | tuple[bytes, ...], min_samples: int = 16) -> bytes:
    """Accumulate ``mask &= ~(first ^ current)`` over a corpus.

    dieharder's rgb_persist looks for stuck bits in an RNG's output; the same
    accumulation over corpus entries finds the bits a *format* never varies --
    magic numbers, version fields, reserved padding.  O(n) per sample, byte
    parallel, so it is cheap enough to recompute whenever the corpus grows.

    Returns an all-zero mask (claiming nothing) below ``min_samples``, because
    with few samples almost everything looks invariant.

    The mask spans the largest prefix that at least ``min_samples`` entries
    actually reach, and only those entries contribute. Truncating to the
    *shortest* entry instead (as this did originally) made the operator inert
    on any real corpus: fuzzing accumulates trimmed and minimized inputs, so a
    single short entry -- one byte, or an empty one -- collapsed the mask to
    nothing no matter how much structure the other thousand entries shared.
    Measured on a synthetic 40-entry corpus with a shared 16-byte header: 128
    invariant bits, dropping to 39 / 14 / 2 / 0 as one 8- / 4- / 1- / 0-byte
    entry was added. That is the whole of ``invariant_break``'s reported 0.0%
    success rate.

    A short entry is not evidence that a later offset varies -- it has no
    opinion about an offset it does not contain -- so excluding it from the
    positions it cannot speak to is also the more correct measurement.
    """
    if len(samples) < max(2, min_samples):
        n = min((len(s) for s in samples), default=0)
        return bytes(n)
    # Largest n for which at least min_samples entries have length >= n.
    lengths = sorted((len(s) for s in samples), reverse=True)
    n = lengths[min_samples - 1]
    if n == 0:
        return b""
    contributors = [s for s in samples if len(s) >= n]
    first = np.frombuffer(contributors[0][:n], dtype=np.uint8)
    mask = np.full(n, 0xFF, dtype=np.uint8)
    for s in contributors[1:]:
        mask &= ~(first ^ np.frombuffer(s[:n], dtype=np.uint8))
        if not mask.any():
            break
    return mask.tobytes()


def corpus_invariants(
    samples: list[bytes] | tuple[bytes, ...], min_samples: int = 16
) -> CorpusInvariants:
    """``invariant_mask`` plus the metadata needed to interpret it."""
    mask = invariant_mask(samples, min_samples)
    return CorpusInvariants(
        mask=mask,
        n_samples=len(samples),
        common_length=len(mask),
    )


# ── sequence diagnostics for scheduler output ─────────────────────────

_PERM_INDEX: dict[int, dict[tuple[int, ...], int]] = {}
_PERM_RADIX: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _perm_index(k: int) -> dict[tuple[int, ...], int]:
    if k not in _PERM_INDEX:
        from itertools import permutations

        _PERM_INDEX[k] = {p: i for i, p in enumerate(permutations(range(k)))}
    return _PERM_INDEX[k]


def _rank_rows(blocks: np.ndarray) -> np.ndarray:
    """Row-wise rank vectors: rank[i, j] is the rank of blocks[i, j].

    One argsort and a scatter, not two argsorts. ``argsort`` returns the
    *positions* in sorted order; the rank vector is its inverse
    permutation, and inverting a permutation is a scatter rather than a
    second sort.

    Kept as a named function rather than inlined because the difference
    between a rank vector and its inverse is invisible downstream:
    ``permutation_test`` histograms permutation *labels*, and the inverse
    map is a bijection on those labels, so substituting one for the other
    only relabels the histogram and leaves the chi-square identical. A
    test on the returned p-value therefore cannot tell them apart -- the
    property has to be asserted here, on this function.
    """
    order = np.argsort(blocks, axis=1)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(blocks.shape[1]), axis=1)
    return ranks


def _perm_radix_table(k: int) -> tuple[np.ndarray, np.ndarray]:
    """(powers, lookup) mapping a rank vector to its permutation index.

    A rank vector is a permutation of range(k), so every digit is below k
    and reading it as a base-k numeral is injective:

        key = sum_i rank_i * k^i

    That makes ``lookup[key]`` a perfect hash into the same ordering
    ``_perm_index`` assigns, at the cost of a k**k table -- 15625 entries
    at k=5, 46656 at k=6, both trivial and built once. The point is that
    the key is a dot product, so the whole (n, k) block of ranks converts
    in one vectorized pass instead of one tuple construction and one dict
    lookup per row.

    Non-permutation keys are unreachable from ``permutation_test`` (ranks
    always are permutations) and are left at -1 so a future misuse fails
    loudly on an index rather than silently scoring as row 0.
    """
    if k not in _PERM_RADIX:
        powers = k ** np.arange(k, dtype=np.int64)
        lookup = np.full(k**k, -1, dtype=np.int64)
        for perm, idx in _perm_index(k).items():
            lookup[int(np.dot(np.asarray(perm, dtype=np.int64), powers))] = idx
        _PERM_RADIX[k] = (powers, lookup)
    return _PERM_RADIX[k]


def permutation_test(draws, k: int = 5) -> float:
    """Chi-square over the k! orderings of non-overlapping k-tuples.

    A marginal frequency chi-square on scheduler output is blind to *sequence*:
    a stream that is perfectly uniform per-symbol but sorted within each block
    passes it with p=0.67 and fails this with p<1e-4.

    Two deliberate departures from dieharder's ``diehard_operm5``:

    * Non-overlapping tuples, so the counts are independent and a plain
      chi-square applies.  Overlapping tuples need the 120x120 covariance
      matrix inverse that makes operm5 famously fragile.
    * Tied blocks are discarded.  ``argsort`` resolves ties by index, which
      manufactures a systematic excess of specific permutations -- with a
      137-symbol alphabet roughly 7% of 5-blocks contain a tie, and keeping
      them makes *every* stream, including a known-good one, look structured.

    Consequence of the tie handling: this test sees ordering, not repetition.
    A scheduler that sticks on its previous choice is invisible here; use
    ``repeat_test`` for that.
    """
    d = np.asarray(draws)
    if k < 3 or k > 6:
        raise ValueError("k must be in 3..6")
    ncell = math.factorial(k)
    n = d.size // k
    if n < 10 * ncell:
        return 1.0
    blocks = d[: n * k].reshape(n, k)
    # One sort, reused for both halves of the tie test. The comparison
    # needs the sorted block twice but the sort itself only once.
    ordered = np.sort(blocks, axis=1)
    blocks = blocks[(ordered[:, 1:] != ordered[:, :-1]).all(axis=1)]
    if blocks.shape[0] < 10 * ncell:
        return 1.0
    ranks = _rank_rows(blocks)
    powers, lookup = _perm_radix_table(k)
    idx = lookup[ranks @ powers]
    counts = np.bincount(idx, minlength=ncell)
    exp = blocks.shape[0] / ncell
    x2 = float(np.sum((counts - exp) ** 2) / exp)
    return chisq_sf(x2, ncell - 1)


def repeat_test(draws, alphabet: int | None = None) -> float:
    """Adjacent-repeat count against Binomial(n-1, 1/alphabet).

    Covers the failure mode ``permutation_test`` structurally cannot see: a
    scheduler that repeats its previous arm more often than chance, whether
    from an EMA feedback loop, a caching bug, or a pool-refill boundary.
    Marginal frequencies stay uniform under stickiness, so neither the existing
    chi-square nor the permutation test fires.
    """
    d = np.asarray(draws)
    if d.size < 1000:
        return 1.0
    k = int(alphabet) if alphabet else int(d.max()) + 1
    if k < 2:
        return 1.0
    n = d.size - 1
    obs = int(np.count_nonzero(d[1:] == d[:-1]))
    p = 1.0 / k
    mean = n * p
    var = n * p * (1.0 - p)
    if var <= 0:
        return 1.0
    return _normal_two_sided((obs - mean) / math.sqrt(var))
