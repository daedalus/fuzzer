"""Mutation operators and dictionary handling."""

import itertools
from enum import Enum, IntEnum
from functools import cache

import numpy as np

from fuzzer_tool.core.reducer import ChunkPass, Oracle, Phase, Reducer, Verdict

# Container depth cap for recursive format parsers; deeper boxes stay opaque
# leaves, so hostile nesting cannot raise RecursionError and no bytes are lost.
MAX_NEST_DEPTH = 64


def _swap_pair(domain, rng, *, start=0):
    """Pick two distinct indices/elements to swap — the C(n,2) primitive
    duplicated across the per-format mutators (see handover
    ``docs/handover/handover_done_2026-09-06.md``,
    §2/§10a).

    Covers all three shapes found at the 13+ call sites:

    - ``_swap_pair(len(seq), rng)`` — plain ``range(len(seq))`` sample,
      the common case (10+ files).
    - ``_swap_pair(len(seq), rng, start=1)`` — offset range, e.g.
      ``sqlite._swap_pages`` keeps index 0 (the file header page) fixed.
    - ``_swap_pair(candidates, rng)`` — an explicit candidate sequence
      instead of a length, e.g. ``arm._word_swap`` swaps only over a
      pre-filtered subset of indices.

    Args:
        domain: an ``int`` (sampled as ``range(start, domain)``) or an
            explicit sequence of eligible indices/values to sample from
            (``start`` is ignored for a sequence domain).
        rng: a ``RandPool`` (or API-compatible test double)
            exposing ``.sample(population, k)``. The int-domain range is
            passed as a ``list``, not a bare ``range``: ``RandPool.sample``
            special-cases ``range`` deliberately (see its docstring), but
            ``ExhaustivePool.sample`` (``core/exhaustive_pool.py``) only
            recognizes ``list | tuple | bytes`` as a sequence population
            and silently misreads a bare ``range`` as the population
            *size* instead, raising ``TypeError`` deep inside `.sample()`
            the first time an int is compared against it. Wrapping in
            ``list(...)`` here is the same fix 10 of the original 13 call
            sites already applied inline (§2) — centralizing the helper
            must not regress the 3 that got away with a bare ``range``
            only because they hadn't been exercised under
            ``ExhaustivePool`` yet.
        start: for the int-domain case, the inclusive lower bound of the
            eligible range. Ignored when ``domain`` is a sequence.

    Returns:
        A tuple ``(i, j)`` of two distinct values drawn from the domain,
        or ``None`` if the effective domain has fewer than 2 elements.
    """
    if isinstance(domain, int):
        if domain - start < 2:
            return None
        i, j = rng.sample(list(range(start, domain)), 2)
        return i, j
    candidates = domain
    if len(candidates) < 2:
        return None
    i, j = rng.sample(candidates, 2)
    return i, j


@cache
def _non_identity_permutations(m: int) -> tuple[tuple[int, ...], ...]:
    """The ``m! - 1`` non-identity orderings of ``range(m)``, cached by m.

    Used by ``_swap_tuple``'s odd-m branch as a single ``rng.choice``
    draw instead of a rejection-sampling retry loop (see its docstring
    for why the retry form is unsafe under ``ExhaustivePool``).
    """
    identity = tuple(range(m))
    return tuple(p for p in itertools.permutations(identity) if p != identity)


def _swap_tuple(domain, rng, m, *, start=0, walk=None):
    """Pick ``m`` distinct indices/elements from ``domain`` and return a
    non-identity rearrangement of them — the C(n,2) ``_swap_pair``
    primitive generalized to C(n,m), per the combinatorics survey's
    §10a.1 "Recommended form, revised" (measured constraints carried
    into ``docs/handover/handover_done_2026-09-06.md`` §3; the fact that
    production call site is ``OperatorEngine._op_swap_bytes`` (P2-2)). §10a.1 was
    analysis and empirical validation only; this is the first
    implementation of what it recommends.

    ``m=2`` stays wired through ``_swap_pair`` as its own bandit arm per
    that recommendation — this helper is additive for callers that want
    ``m>2``, not a replacement for the 15 existing ``_swap_pair`` call
    sites or their tests.

    **Generator choice (the parity trap, §10a.1's empirical finding):**
    a pure rotation of the picked window costs O(m) draws instead of the
    full C(n,m)·!m enumeration, but an m-cycle is an *even* permutation
    whenever m is odd (any odd-length cycle is even — parity is
    ``(-1)**(m-1)``). A rotation-only generator over odd m can therefore
    never produce a transposition and stalls on A_n, half of S_n — this
    was empirically confirmed to recur at every odd m (not just m=3, the
    case originally named). So:

    - **even m:** rotate the picked window by one position. Cheap
      (O(m)) and safe — an even-length cycle is an *odd* permutation, so
      composing rotations from different windows/positions is not
      confined to A_n.
    - **odd m:** rotation is unsafe, so this falls back to the
      handover's named alternative — an explicit random non-identity
      permutation of the picked elements (the "arbitrary-permutation
      mode" that costs the ``!m`` factor). Implemented as a single
      ``rng.choice`` over the ``m! - 1`` non-identity orderings of
      ``range(m)`` rather than rejection-sampled reshuffles: a retry
      loop looks equivalent under plain sampling, but it is not safe
      under ``ExhaustivePool`` — enumeration must walk the branch where
      every retry keeps landing on the identity, which never
      terminates. A single bounded draw over a precomputed non-identity
      list has no such branch.

    Args:
        domain: same as ``_swap_pair`` — an ``int`` (sampled as
            ``range(start, domain)``) or an explicit sequence of
            eligible indices/values to sample from (``start`` is
            ignored for a sequence domain).
        rng: a ``RandPool`` (or API-compatible test double)
            exposing ``.sample(population, k)``.
        m: tuple size, must be ``>= 2``. Per the handover, m=2 should
            keep going through ``_swap_pair`` directly rather than here.
        start: for the int-domain case, the inclusive lower bound of the
            eligible range. Ignored when ``domain`` is a sequence.
        walk: optional ``TupleWalk``; int domains then draw ``picked`` from
            a non-repeating walk instead of ``rng.sample``. Ignored for
            sequence domains.

    Returns:
        A tuple ``(picked, permuted)`` of two ``m``-tuples holding the
        same multiset of values: ``picked`` is the ``m`` distinct values
        drawn from the domain, in draw order; ``permuted`` is a
        non-identity rearrangement of ``picked`` to assign back in that
        same order, i.e. the caller applies it as
        ``for pos, val in zip(picked, permuted): new[pos] = old[val]``.
        Returns ``None`` if ``m < 2`` or the effective domain has fewer
        than ``m`` elements.
    """
    if m < 2:
        return None
    if isinstance(domain, int):
        if domain - start < m:
            return None
        if walk is not None:
            drawn = walk.draw(domain - start, m, rng)
            picked = tuple(start + i for i in drawn)
        else:
            picked = tuple(rng.sample(list(range(start, domain)), m))
    else:
        candidates = domain
        if len(candidates) < m:
            return None
        picked = tuple(rng.sample(candidates, m))

    if m % 2 == 0:
        # Even-length cycle: an odd permutation, safe as a pure rotation.
        permuted = picked[1:] + picked[:1]
    else:
        # Odd-length cycle would be even (the parity trap) -- fall back
        # to an arbitrary non-identity permutation instead of a
        # rotation, via a single bounded draw (see
        # _non_identity_permutations' docstring for why not a retry loop).
        order = rng.choice(_non_identity_permutations(m))
        permuted = tuple(picked[k] for k in order)

    return picked, permuted


INTERESTING_8 = [
    -128,  # Overflow signed 8-bit when decremented
    -1,
    0,
    1,
    2,  # Power-of-2 ± 1 (from Radamsa)
    3,  # Power-of-2 ± 1 (from Radamsa)
    16,  # One-off with common buffer size
    32,  # One-off with common buffer size
    64,  # One-off with common buffer size
    100,  # One-off with common buffer size
    127,  # Overflow signed 8-bit when incremented
    129,  # Power-of-2 ± 1 (from Radamsa)
]

INTERESTING_16 = [
    -32768,  # Overflow signed 16-bit when decremented
    -129,  # Overflow signed 8-bit
    128,  # Overflow signed 8-bit
    255,  # Overflow unsigned 8-bit when incremented
    256,  # Overflow unsigned 8-bit
    257,  # Power-of-2 ± 1 (from Radamsa)
    512,  # One-off with common buffer size
    1000,  # One-off with common buffer size
    1024,  # One-off with common buffer size
    4096,  # One-off with common buffer size
    32767,  # Overflow signed 16-bit when incremented
    32769,  # Power-of-2 ± 1 (from Radamsa)
]

INTERESTING_32 = [
    -2147483648,  # Overflow signed 32-bit when decremented
    -100663046,  # Large negative number (endian-agnostic)
    -32769,  # Overflow signed 16-bit
    32768,  # Overflow signed 16-bit
    32769,  # Power-of-2 ± 1 (from Radamsa)
    65535,  # Overflow unsigned 16-bit when incremented
    65536,  # Overflow unsigned 16-bit
    65537,  # Power-of-2 ± 1 (from Radamsa)
    100663045,  # Large positive number (endian-agnostic)
    2139095040,  # Float infinity
    2147483647,  # Overflow signed 32-bit when incremented
    2147483649,  # Power-of-2 ± 1 (from Radamsa)
]

INTERESTING_UNSIGNED_8 = [
    0,
    1,
    2,
    3,
    4,
    5,  # Small values — trigger len < nlen underflows
    0xFE,
    0xFF,  # Near unsigned 8-bit max
]

INTERESTING_UNSIGNED_16 = [
    0,
    1,
    2,
    3,
    4,
    5,
    0xFFFE,
    0xFFFF,  # Unsigned 16-bit max
    0x7FFE,
    0x7FFF,  # Near signed 16-bit max
]

INTERESTING_UNSIGNED_32 = [
    0,
    1,
    2,
    3,
    4,
    5,
    0xFFFFFFFE,
    0xFFFFFFFF,  # Unsigned 32-bit max (SIZE_MAX on 32-bit)
    0x7FFFFFFE,
    0x7FFFFFFF,  # Near signed 32-bit max
    0x100,
    0x400,
    0x1000,  # Common buffer boundaries
]

LENGTH_BOUNDARIES = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    15,
    16,
    31,
    32,
    63,
    64,
    127,
    128,
    255,
    256,
    512,
    1024,
    4096,
]

# Data lengths near AVX2/SSE2 SIMD boundaries — exercises _mm256_loadu_si256
# overread guards and scalar fallback paths
SIMD_BOUNDARIES = [15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65]

# Regex backtracking bomb patterns — stress regcomp/regexec
REGEX_BOMBS = [
    "(a+)+",
    "(?:a|b?)*",
    "(?:x{1,}){1,}",
    "^(a+)+$",
    "((a){1,}){1,}",
    "(a|ab)+",
    "([a-zA-Z]+)*$",
    "(?:a{2,})+",
    "(a?){1,}a{1,}",
    "(?:xx|x)+",
]

ARITHMETIC_DELTAS = [1, 2, 4, 8, 16, 32, 64, 128]

ARITH_MAX = 35

# ---------------------------------------------------------------------------
# Length selection and corpus-literal helpers (ported from go-fuzz)
# ---------------------------------------------------------------------------


def choose_len(n: int, rng) -> int:
    """Choose a range length, preferring short ranges.

    Mirrors go-fuzz's chooseLen: 90% chance of 1-8, 9% of 1-32, 1% any.
    """
    x = rng.randint(0, 99)
    if x < 90:
        return rng.randint(1, min(8, n))
    if x < 99:
        return rng.randint(1, min(32, n))
    return rng.randint(1, n)


#: Byte classes for the corpus-literal scanner, indexed by byte value.
#: A table lookup replaces up to four chained range comparisons per byte
#: in what is otherwise a pure-Python scan over the whole corpus.
#:
#: These are flags, not an enum, because underscore belongs to two runs.
#: The original predicates were "letter or underscore" for the alpha run
#: and "printable and not (digit or letter)" for the symbol run, and 0x5F
#: satisfies both -- a symbol run continues through an underscore. Only
#: the run *start* is ordered, alpha before symbol, so a run beginning at
#: an underscore is an alpha run.
_LIT_DIGIT = 1
_LIT_ALPHA = 2
_LIT_SYMBOL = 4


def _build_literal_classes() -> bytes:
    table = bytearray(256)
    for b in range(256):
        flags = 0
        if 0x30 <= b <= 0x39:
            flags |= _LIT_DIGIT
        if (0x61 <= b <= 0x7A) or (0x41 <= b <= 0x5A) or b == 0x5F:
            flags |= _LIT_ALPHA
        if 0x20 <= b <= 0x7E and not (
            (0x30 <= b <= 0x39) or (0x61 <= b <= 0x7A) or (0x41 <= b <= 0x5A)
        ):
            flags |= _LIT_SYMBOL
        table[b] = flags
    return bytes(table)


_LIT_CLASS = _build_literal_classes()


class LiteralAccumulator:
    """Running set of literals seen across a corpus.

    Lets a caller feed only the seeds it has not scanned yet. The scan is
    linear in the bytes handed to it, but ``extract_corpus_literals`` was
    being called with the whole corpus every time the corpus grew, so the
    cost was quadratic in corpus size over a campaign: measured 47 ms per
    call, 30 calls and 1.4 s in a 4000-exec run on a 65-seed corpus, and
    that grows with both factors.
    """

    __slots__ = (
        "int_lits",
        "str_lits",
        "seen_int",
        "seen_str",
        "scanned",
        "_refs",
        "_base",
        "_last",
    )

    def __init__(self) -> None:
        self.int_lits: list[bytes] = []
        self.str_lits: list[bytes] = []
        self.seen_int: set[bytes] = set()
        self.seen_str: set[bytes] = set()
        #: Number of corpus entries already folded in, for callers that
        #: append to a list and want to feed only the tail.
        self.scanned: int = 0
        # id -> seed for every scanned seed still in the corpus; holding the
        # object keeps its id from being reused by a new seed.
        self._refs: dict[int, object] = {}
        self._base = 0  # literal count after the last full rebuild
        self._last: object = None  # corpus[scanned - 1] at the last sync

    def result(self) -> tuple[list[bytes], list[bytes]]:
        return self.int_lits, self.str_lits

    def sync(self, corpus: list) -> None:
        """Fold in every seed of *corpus* not yet scanned, tracked by identity.

        Growth scans the tail. A prune or rebind (minimization keeps the
        same seed objects) scans only unseen seeds instead of the whole
        corpus: GStreamer prunes ~1/s on 5,000 x 8 KB seeds. Literals of
        pruned seeds linger until the set doubles past its last rebuild,
        then one full rescan drops them, so memory stays bounded.
        """
        n, k = len(corpus), self.scanned
        if k <= n and (k == 0 or corpus[k - 1] is self._last):
            self._fold(corpus[k:])
            if k == 0:  # first scan is a full one
                self._base = len(self.int_lits) + len(self.str_lits)
        else:
            fresh = [s for s in corpus if id(s) not in self._refs]
            self._refs = {id(s): s for s in corpus}
            self._fold(fresh)
            self.scanned = n
            if len(self.int_lits) + len(self.str_lits) > 2 * self._base:
                self._rebuild(corpus)
        self._last = corpus[-1] if corpus else None

    def _fold(self, seeds: list) -> None:
        """Scan *seeds* and remember them; advances ``scanned`` by their count."""
        for raw in seeds:
            _scan_literals(bytes(raw), self)
            self._refs[id(raw)] = raw
        self.scanned += len(seeds)

    def _rebuild(self, corpus: list) -> None:
        """Drop every literal and rescan *corpus* from scratch."""
        for coll in (self.int_lits, self.str_lits, self.seen_int, self.seen_str):
            coll.clear()
        self._refs = {}
        self.scanned = 0
        self._fold(corpus)
        self._base = len(self.int_lits) + len(self.str_lits)


def _build_run_specs() -> tuple:
    """Per-byte run spec (class mask, min length, is_int), or None.

    Priority mirrors the scan: digit run, then alpha run, then symbol run
    ('_' is both alpha and symbol and starts an alpha run).
    """
    specs = []
    for flags in _LIT_CLASS:
        if flags & _LIT_DIGIT:
            specs.append((_LIT_DIGIT, 2, True))
        elif flags & _LIT_ALPHA:
            specs.append((_LIT_ALPHA, 3, False))
        elif flags & _LIT_SYMBOL:
            specs.append((_LIT_SYMBOL, 3, False))
        else:
            specs.append(None)
    return tuple(specs)


_RUN_SPECS = _build_run_specs()
# '-' + >=2 digits: an integer literal, always long enough to record
_NEG_INT_SPEC = (_LIT_DIGIT, 0, True)


def _scan_literals(raw: bytes, acc: LiteralAccumulator) -> None:
    """Fold one seed's int/str literal runs into *acc* (see extract_corpus_literals)."""
    classes = _LIT_CLASS
    n = len(raw)
    i = 0
    while i < n:
        # Integer literal: optional '-', then >=2 digits; digit runs and
        # the remaining classes come from the per-byte spec table.
        if (
            raw[i] == 45
            and i + 2 < n
            and classes[raw[i + 1]] & _LIT_DIGIT
            and classes[raw[i + 2]] & _LIT_DIGIT
        ):
            spec = _NEG_INT_SPEC
        else:
            spec = _RUN_SPECS[raw[i]]
            if spec is None:
                i += 1
                continue
        mask, min_len, is_int = spec
        j = i + 1
        while j < n and classes[raw[j]] & mask:
            j += 1
        if j - i >= min_len:
            lit = raw[i:j]
            seen, out = (acc.seen_int, acc.int_lits) if is_int else (acc.seen_str, acc.str_lits)
            if lit not in seen:
                seen.add(lit)
                out.append(lit)
        i = j


def extract_corpus_literals(
    corpus: list[bytes],
    accumulator: LiteralAccumulator | None = None,
) -> tuple[list[bytes], list[bytes]]:
    """Extract integer and string literals from the corpus.

    Returns (int_lits, str_lits) where int_lits are digit sequences of
    length >= 2 (optionally with leading '-') and str_lits are printable
    ASCII runs of length >= 3 that are not pure digits.

    Pass an *accumulator* to fold *corpus* into an existing result instead
    of starting from nothing; the same tuple is returned either way. This
    is how a caller avoids rescanning seeds it has already seen.
    """
    acc = accumulator if accumulator is not None else LiteralAccumulator()
    for raw in corpus:
        # Coerce to bytes. The annotation says list[bytes], but the live
        # corpus holds bytearray -- Fuzzer.corpus is bytearray from startup
        # onward -- and slicing a bytearray yields a bytearray, which is
        # unhashable. The `lit not in seen_int` membership test below then
        # raises TypeError on the very first literal found, so this function
        # never returned anything on a real corpus.
        _scan_literals(bytes(raw), acc)
    acc.scanned += len(corpus)
    return acc.int_lits, acc.str_lits


# First window compared byte by byte; past it, the window doubles.
_AFFIX_WORD = 8


def _prefix_len(a: bytes, b: bytes) -> int:
    """Length of the common prefix of *a* and *b*.

    Checks the first word byte by byte (cheap exit on early mismatch), then
    gallops with C-level slice compares (8, 16, 32, ... bytes) and binary
    searches the window holding the mismatch. bbtree's inline-key idea:
    each compare rules out a whole window, not one byte. 4096 B with 4000
    shared: 503 -> 9 us.
    """
    n = min(len(a), len(b))
    w = min(_AFFIX_WORD, n)
    i = 0
    while i < w and a[i] == b[i]:
        i += 1
    if i < w or w == n:
        return i

    lo, hi = w, 2 * w
    while hi < n and a[lo:hi] == b[lo:hi]:
        lo, hi = hi, 2 * hi

    # Mismatch lies in [lo, min(hi, n)): bisect it.
    hi = min(hi, n)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _suffix_len(a: bytes, b: bytes) -> int:
    """Length of the common suffix of *a* and *b*; mirror of `_prefix_len`."""
    la, lb = len(a), len(b)
    n = min(la, lb)
    w = min(_AFFIX_WORD, n)
    i = 0
    while i < w and a[la - 1 - i] == b[lb - 1 - i]:
        i += 1
    if i < w or w == n:
        return i

    lo, hi = w, 2 * w
    while hi < n and a[la - hi : la - lo] == b[lb - hi : lb - lo]:
        lo, hi = hi, 2 * hi

    hi = min(hi, n)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if a[la - mid : la - lo] == b[lb - mid : lb - lo]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def splice_common_prefix(a: bytes, b: bytes, rng) -> bytes:
    """Splice a donor into a base, aligned by common prefix/suffix.

    Ported from go-fuzz case 16.  Falls back to returning *a* when the
    differing middle is too small (< 4 bytes).
    """
    if len(a) < 4 or len(b) < 4:
        return a
    idx0 = _prefix_len(a, b)
    idx1 = _suffix_len(a, b)
    diff = min(len(a) - idx0 - idx1, len(b) - idx0 - idx1)
    if diff < 4:
        return a
    cut = idx0 + rng.randint(0, diff - 2) + 1
    n = rng.randint(0, min(diff - (cut - idx0), len(b) - idx0))
    return a[:cut] + b[idx0 : idx0 + n] + a[cut + n :]


# ---------------------------------------------------------------------------
# Security-sensitive strings (ported from honggfuzz mangle_SpecialStrings)
# ---------------------------------------------------------------------------

SPECIAL_STRINGS: list[bytes] = [
    # Format string attacks
    b"%s",
    b"%n",
    b"%x",
    b"%p",
    b"%9999999s",
    b"%08x",
    # SQL injection
    b"'",
    b'"',
    b"`",
    b"1=1",
    b"--",
    b"/*",
    b"*/",
    b" OR ",
    b" AND ",
    b"UNION SELECT",
    # Path traversal
    b"../",
    b"..\\",
    b"../../../../../../../../etc/passwd",
    b"boot.ini",
    b"/bin/sh",
    # XML/HTML injection
    b"<",
    b">",
    b"<script>",
    b"javascript:",
    b"CDATA",
    b"<!--",
    b"-->",
    # JSON / edge-case literals
    b"null",
    b"true",
    b"false",
    b"NaN",
    b"Infinity",
    b"undefined",
    b"{}",
    b"[]",
    # Command injection
    b"|",
    b";",
    b"`",
    b"$(",
    b"&&",
    b"||",
    # Terminators / control characters
    b"\n",
    b"\r\n",
    b"\x00",
    b"\xff",
]

# ---------------------------------------------------------------------------
# Magic / boundary values table (ported from honggfuzz mangle_Magic)
# Covers 1/2/4/8-byte widths, little-endian and big-endian.
# ---------------------------------------------------------------------------

# 1-byte magic values
_MAGIC_8 = [
    0x00,
    0x01,
    0x02,
    0x03,
    0x04,
    0x05,
    0x06,
    0x07,
    0x08,
    0x09,
    0x0A,
    0x0B,
    0x0C,
    0x0D,
    0x0E,
    0x0F,
    0x10,
    0x20,
    0x40,
    0x7E,
    0x7F,
    0x80,
    0x81,
    0xC0,
    0xFE,
    0xFF,
]

# 2-byte magic values (big-endian); LE variants generated automatically
_MAGIC_16_BE = [
    0x0001,
    0x0002,
    0x0003,
    0x0004,
    0x0005,
    0x0006,
    0x0007,
    0x0008,
    0x0009,
    0x000A,
    0x000B,
    0x000C,
    0x000D,
    0x000E,
    0x000F,
    0x0010,
    0x0020,
    0x0040,
    0x007E,
    0x007F,
    0x0080,
    0x0081,
    0x00C0,
    0x00FE,
    0x00FF,
    0x7EFF,
    0x7F00,
    0x7FFF,
    0x8000,
    0x8001,
    0xFEFE,
    0xFFFF,
]

# 4-byte magic values (big-endian)
_MAGIC_32_BE = [
    0x00000001,
    0x00000010,
    0x00000080,
    0x000000FF,
    0x00007F00,
    0x00007FFF,
    0x00008000,
    0x00008001,
    0x0000FFFE,
    0x0000FFFF,
    0x7FFFFFFE,
    0x7FFFFFFF,
    0x80000000,
    0x80000001,
    0xFFFFFFFE,
    0xFFFFFFFF,
]

# 8-byte magic values (big-endian)
_MAGIC_64_BE = [
    0x0000000000000001,
    0x0000000000000010,
    0x0000000000000080,
    0x00000000000000FF,
    0x000000007FFFFFFF,
    0x0000000080000000,
    0x0000000080000001,
    0x00000000FFFFFFFE,
    0x00000000FFFFFFFF,
    0x7FFFFFFFFFFFFFFE,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0x8000000000000001,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFFFFF,
]


def _build_magic_table() -> list[tuple[int, bytes]]:
    """Build the full magic values table as (width, packed_bytes) pairs.

    Each entry is packed in both LE and BE for random endianness selection.
    Returns a flat list suitable for random.choice().
    """
    table: list[tuple[int, bytes]] = []
    for val in _MAGIC_8:
        table.append((1, bytes([val])))
    for val in _MAGIC_16_BE:
        table.append((2, val.to_bytes(2, "little")))
        table.append((2, val.to_bytes(2, "big")))
    for val in _MAGIC_32_BE:
        table.append((4, val.to_bytes(4, "little")))
        table.append((4, val.to_bytes(4, "big")))
    for val in _MAGIC_64_BE:
        table.append((8, val.to_bytes(8, "little")))
        table.append((8, val.to_bytes(8, "big")))
    return table


MAGIC_TABLE = _build_magic_table()


def ascii_num_arithmetic(data: bytes, rng) -> bytes | None:
    """Find an existing ASCII digit sequence and apply arithmetic to it.

    Scans from a random offset for the first digit sequence, parses the
    integer, applies one of: +1, -1, *2, /2, NOT, random replace,
    +random, -random.  Returns None if no digit sequence is found.

    Ported from honggfuzz mangle_ASCIINumChange.
    """
    if not data:
        return None
    r = rng
    # Find a random digit sequence
    start = r.randint(0, len(data) - 1)
    # Scan forward from start, wrapping around
    idx = start
    for _ in range(len(data)):
        if data[idx : idx + 1].isdigit():
            # Find end of digit sequence
            end = idx + 1
            while end < len(data) and data[end : end + 1].isdigit():
                end += 1
            # Parse the number (limit to 20 digits to avoid overflow)
            seq_len = min(end - idx, 20)
            end = idx + seq_len
            old_val = int(data[idx:end])
            # Apply one of 8 operations
            op = r.randint(0, 7)
            if op == 0:  # +1
                new_val = old_val + 1
            elif op == 1:  # -1
                new_val = max(0, old_val - 1)
            elif op == 2:  # *2
                new_val = old_val * 2
            elif op == 3:  # /2
                new_val = old_val // 2
            elif op == 4:  # NOT (~val)
                new_val = ~old_val
            elif op == 5:  # random replace
                new_val = r.randint(0, 999999999)
            elif op == 6:  # +random
                new_val = old_val + r.randint(1, 256)
            else:  # -random
                new_val = max(0, old_val - r.randint(1, 256))
            new_str = str(new_val).encode("ascii")
            # Replace with proper inflate/deflate
            result = bytearray(data)
            if len(new_str) < seq_len:
                result[idx : idx + seq_len] = new_str + b"\x00" * (seq_len - len(new_str))
            elif len(new_str) > seq_len:
                result[idx:end] = new_str
            else:
                result[idx:end] = new_str
            return bytes(result)
        idx = (idx + 1) % len(data)
    return None


# ---------------------------------------------------------------------------
# Chunk shuffle (ported from honggfuzz mangle_ChunkShuffle)
# ---------------------------------------------------------------------------


def block_shuffle_variable(data: bytes, rng) -> bytes:
    """Shuffle variable-width blocks via order-statistics spacings trick.

    Divides the input into k random blocks (2 ≤ k ≤ 5) using cut points
    generated via the normalized-Exponential spacing trick (see
    docs/learnings/order-statistics-learnings.md). The cut points have the same joint
    distribution as sorted Uniform(0, len(data)) draws, but without
    needing a sort. Blocks are then randomly permuted.

    Unlike chunk_shuffle (fixed-width chunks), this operator produces
    variable-width blocks that can rearrange structural elements at
    any granularity — useful for formats where field widths vary.

    Args:
        data: Input bytes.

    Returns:
        Bytes with variable-width blocks rearranged.
    """
    if len(data) < 8:
        return data
    r = rng
    k = r.randint(2, 5)  # number of blocks
    n_cuts = k - 1

    # Spacings trick: n_cuts+1 i.i.d. Exponential(1) draws, normalized,
    # give the same joint law as the gaps between n_cuts sorted
    # Uniform(0,1) points — i.e. Dirichlet(1,...,1). Cumulative sums give
    # sorted cut points without an explicit sort.
    #
    # The sort it avoids is not what costs. Measured against
    # sorted(r.random() for _ in range(n_cuts)) this loses by 2.3-2.6x at
    # every size from k=1 to k=32 -- the Python cumsum is dearer than the
    # sort it removes. Kept as the operator's defining construction, and
    # because its draw sequence is part of what --seed reproduces.
    exps = [r.expovariate(1.0) for _ in range(n_cuts + 1)]
    s = sum(exps)
    n = len(data)
    cum = 0.0
    prev_cut = 0
    cuts: list[int] = []
    for i in range(n_cuts):
        cum += exps[i]
        pos = int(n * cum / s)

        # Integer collisions on short inputs would merge blocks; keep cuts
        # strictly increasing and leave room for the remaining ones so all
        # k blocks stay non-empty (e.g. n=8, raw 4,4,4,4 -> 4,5,6,7).
        pos = max(prev_cut + 1, min(pos, n - (n_cuts - i)))
        cuts.append(pos)
        prev_cut = pos

    # Build blocks from cut points
    blocks: list[bytes] = []
    prev = 0
    for c in cuts:
        blocks.append(data[prev:c])
        prev = c
    blocks.append(data[prev:])

    # Shuffle all blocks
    r.shuffle(blocks)
    return b"".join(blocks)


def chunk_shuffle(data: bytes, rng, stride: int | None = None) -> bytes:
    """Shuffle fixed-size chunks, preserving chunk boundaries.

    Divides the input into chunks of 1-4 bytes (chosen randomly), then
    swaps random chunk pairs.  Useful for binary formats with fixed-width
    fields where byte-level shuffling would break alignment.

    When ``stride`` is given (an inferred record size, e.g. from
    ``estimate_record_size``), chunks are stride-sized instead — this swaps
    whole records, which keeps record-internal field alignment intact while
    reordering records.

    Ported from honggfuzz mangle_ChunkShuffle.
    """
    if len(data) < 8:
        return data
    r = rng
    chunk_size = (
        stride
        if (stride is not None and stride >= 2 and len(data) // stride >= 2)
        else r.randint(1, 4)
    )
    num_chunks = len(data) // chunk_size
    if num_chunks < 2:
        return data
    result = bytearray(data)
    # Swap random chunk pairs
    n_swaps = r.randint(1, max(1, num_chunks // 2))
    for _ in range(n_swaps):
        i = r.randint(0, num_chunks - 1)
        j = r.randint(0, num_chunks - 1)
        if i != j:
            off_i = i * chunk_size
            off_j = j * chunk_size
            tmp = result[off_i : off_i + chunk_size]
            result[off_i : off_i + chunk_size] = result[off_j : off_j + chunk_size]
            result[off_j : off_j + chunk_size] = tmp
    return bytes(result)


# Compound dictionary separators (from honggfuzz mangle_DictionaryInsert)
DICT_COMPOUND_SEPARATORS: list[bytes] = [
    b"",
    b" ",
    b"\t",
    b"\n",
    b"\r\n",
    b",",
    b";",
    b":",
    b"=",
    b"&",
    b"|",
    b"(",
    b")",
    b".",
    b'"',
    b"'",
]

# Punctuation characters for punctuation_insert (from honggfuzz mangle_Punctuation)
PUNCTUATION_CHARS: list[int] = [
    0x21,
    0x22,
    0x23,
    0x24,
    0x25,
    0x26,
    0x27,
    0x28,  # ! " # $ % & ' (
    0x29,
    0x2A,
    0x2B,
    0x2C,
    0x2D,
    0x2E,
    0x2F,  # ) * + , - . /
    0x3A,
    0x3B,
    0x3C,
    0x3D,
    0x3E,
    0x3F,
    0x40,  # : ; < = > ? @
    0x5B,
    0x5C,
    0x5D,
    0x5E,
    0x5F,
    0x60,  # [ \ ] ^ _ `
    0x7B,
    0x7C,
    0x7D,
    0x7E,  # { | } ~
]

MUTATIONS = [
    "bit_flip",
    "byte_flip",
    "interesting_8",
    "interesting_16",
    "interesting_32",
    "arithmetic",
    "random_bytes",
    "block_insert",
    "block_delete",
    "block_duplicate",
    "splice",
    "havoc",
    "crossover",
    "length_grow",
    "length_shrink",
    "repeat_clone",
    "truncate",
    "length_boundary",
    "swap_regions",
    "swap_bytes",
    "endianness_swap",
    "type_replace",
    "ascii_num",
    "byte_shuffle",
    "byte_delete",
    "byte_insert",
    "insert_ascii_num",
    "transpose_16",
    "transpose_32",
    "transpose_64",
    "bit_transpose_8",
    "bit_transpose_16",
    "bit_transpose_32",
    "bit_transpose_64",
    "bit_swap_8",
    "bit_swap_16",
    "bit_swap_32",
    "bit_swap_64",
    "bit_offset_flip",
    "bit_offset_span",
    "bit_rotate",
    "bit_shift",
    "span_invert",
    "span_reverse",
    "span_relocate",
    "bit_repack",
    "simd_boundary",
    "regex_bomb",
    "clone_fixed",
    "overwrite_copy",
    "overwrite_fixed",
    "redqueen_xform",
    "fuse_this",
    "fuse_next",
    "fuse_old",
    "tree_mutate",
    "utf8_widen",
    "utf8_insert",
    "line_mutate",
    "skipdet_probe",
    "auto_extras",
    "tlv_mutate",
    "token_shuffle",
    "gradient_cmp",
    "special_strings",
    "magic_values",
    "ascii_num_arithmetic",
    "chunk_shuffle",
    "region_shuffle",
    "block_shuffle_variable",
    "dict_compound",
    "punctuation_insert",
    "splice_diff_located",
    "radamsa_num",
    "mtf",
    "bwt",
    "rle",
    "delta_encode",
    "delta_sigma",
    "bitcast_float",
    "bitcast_int32",
    "size_field_overflow",
    "bpe",
    "golomb",
    "endian_convert",
    "count_overflow",
    "zero_run_amplify",
    "zero_run_suppress",
    "type_promote",
    "length_miscalculate",
    "elias_gamma",
    "elias_delta",
    "simd_shuffle",
    "bit_interleave",
    "gray_code",
    "lz_dict_mutate",
    "huffman_tree_mutate",
    "cusum_bias_run",
    "apen_short_period",
    "template_saturate",
    "overlapping_template_flood",
    "maurer_dictionary_collapse",
    "excursion_square_wave",
]

# Format-aware mutations: structure-aware operators for specific file formats.
# Every scheduler (mc, mopt, replicator, elo) must register all of these.
FORMAT_MUTATIONS = [
    "png_chunk_mutate",
    "png_crc_fix",
    "jpeg_chunk_mutate",
    "jpeg_crc_fix",
    "bmp_chunk_mutate",
    "gzip_chunk_mutate",
    "zlib_chunk_mutate",
    "format_lock",
    "pgs_chunk_mutate",
    "isobmff_chunk_mutate",
    "nal_chunk_mutate",
    "protobuf_chunk_mutate",
    "gif_chunk_mutate",
    "webp_chunk_mutate",
    "webm_chunk_mutate",
    "zip_chunk_mutate",
    "x86_chunk_mutate",
    "arm_chunk_mutate",
]


def splice(a: bytes, b: bytes, rng) -> bytes:
    """Cross two inputs at random offsets to produce a structural hybrid.

    Takes the prefix of *a* up to a random cut point, then appends the
    suffix of *b* from a random cut point.  Returns *a* unchanged when
    either input is too short (< 2 bytes) to produce a meaningful splice.

    Args:
        a: First input.
        b: Second input.

    Returns:
        Spliced bytes combining prefix of *a* with suffix of *b*.
    """
    if len(a) < 2 or len(b) < 2:
        return a
    cut_a = rng.randint(1, len(a) - 1)
    cut_b = rng.randint(1, len(b) - 1)
    return a[:cut_a] + b[cut_b:]


def crossover(a: bytes, b: bytes, rng) -> bytes:
    """Two-point crossover: exchange a middle segment between two inputs.

    Picks two random cut points in *a* and replaces the segment between
    them with the corresponding segment from *b*.  Returns *a* unchanged
    when either input is too short (< 4 bytes).

    Args:
        a: First input (base).
        b: Second input (donor).

    Returns:
        Hybrid bytes with a middle segment swapped from *b*.
    """
    if len(a) < 4 or len(b) < 4:
        return a
    cut1 = rng.randint(1, len(a) - 3)
    cut2 = rng.randint(cut1 + 1, len(a) - 1)
    seg_len = cut2 - cut1
    b_start = rng.randint(0, max(0, len(b) - seg_len))
    result = bytearray(a)
    result[cut1:cut2] = b[b_start : b_start + seg_len]
    return bytes(result)


# P(conflicting bit -> 1) per level: 0 (AND), 1/4, 1/2, 3/4, 1 (OR).
_BIT_CROSS_LEVELS = 5
_BIT_CROSS_AND, _BIT_CROSS_QUARTER, _BIT_CROSS_HALF, _BIT_CROSS_3QUARTER = 0, 1, 2, 3


def _bit_cross_word(n: int, level: int, rng) -> int:
    """*n*-byte word whose bits are 1 with the probability of *level*."""
    if level == _BIT_CROSS_AND:
        return 0
    if level == _BIT_CROSS_LEVELS - 1:
        return (1 << (8 * n)) - 1
    word = int.from_bytes(rng.randbytes(n), "big")
    if level == _BIT_CROSS_HALF:
        return word
    other = int.from_bytes(rng.randbytes(n), "big")
    if level == _BIT_CROSS_QUARTER:
        return word & other
    return word | other


def bit_cross(a: bytes, b: bytes, rng) -> bytes:
    """Bit-level uniform crossover of two inputs over their conflict set.

    Bits where *a* and *b* agree are kept.  Each bit of ``D = a ^ b`` is
    set to 1 with probability p, p drawn from {0, 1/4, 1/2, 3/4, 1}:
    p=0 is ``a & b``, p=1 is ``a | b``.  Unlike either, intermediate p
    reaches the other points of the 2^|D| family.  Plain ``a ^ b`` is not
    used: it zeroes the shared bytes (magic, headers) and the parser
    rejects the child.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.
    Returns *a* unchanged when either input is empty or they are equal.

    Example (p=0 / p=1)::

        a=0b1100  b=0b1010  D=0b0110  ->  and=0b1000  or=0b1110

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    if len(b) < n:
        b = b + a[len(b) :]
    x = int.from_bytes(a, "big")
    diff = x ^ int.from_bytes(b[:n], "big")
    if diff == 0:
        return a
    # Random bits are only needed across the span of differing bytes.
    low = (diff & -diff).bit_length() - 1 >> 3
    span = (diff.bit_length() + 7 >> 3) - low
    word = _bit_cross_word(span, rng.randrange(_BIT_CROSS_LEVELS), rng) << (8 * low)
    return ((x & ~diff) | (diff & word)).to_bytes(n, "big")


# arith_mid: (byte width, numpy byte order) of the field the mean is taken over.
_ARITH_SHAPES = ((1, "|"), (2, ">"), (2, "<"), (4, ">"), (4, "<"))
# Weight of the donor, k/4 for k = 1..3 (k=2 is the midpoint).
_ARITH_QUARTERS = 3
_ARITH_DENOM_SHIFT = 2  # /4


def _arith_count(start: int, last: int, width: int, n: int) -> int:
    """Whole *width*-byte fields from *start* covering up to *last*, clipped to *n*.

    A partial tail field is dropped, so the count can be 0.
    """
    end = min(start + -(-(last - start) // width) * width, n)
    return (end - start) // width


def arith_mid(a: bytes, b: bytes, rng) -> bytes:
    """Weighted arithmetic mean of two inputs over their differing span.

    The span is read as consecutive 1/2/4-byte fields (BE or LE), the grid
    starting ``phase`` bytes before the first differing byte (phase drawn in
    [0, width)) so an integer at any offset can line up; each field becomes
    ``floor(((4-k)*a + k*b) / 4)``, k in {1, 2, 3}.  k=2 on bytes equals
    ``(a & b) + ((a ^ b) >> 1)``.  Equal fields are fixed points, so shared
    bytes (magic, headers) survive.  Halves the interval between the parents,
    so it bisects a comparison boundary (``x < K``) in log2|a-b| steps when the
    field width matches the integer.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.  When no
    whole field fits the span (diff inside a partial tail) it falls back to
    bytes.  Returns *a* unchanged when either input is empty or they are equal.

    Example (one byte, k=2)::

        a=0x00  b=0x64  ->  0x32

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    if len(b) < n:
        b = b + a[len(b) :]
    diff = np.flatnonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8, n))
    if diff.size == 0:
        return a
    first, last = int(diff[0]), int(diff[-1]) + 1
    width, order = _ARITH_SHAPES[rng.randrange(len(_ARITH_SHAPES))]
    k = rng.randrange(_ARITH_QUARTERS) + 1
    start = max(first - (rng.randrange(width) if width > 1 else 0), 0)
    count = _arith_count(start, last, width, n)
    if count == 0:
        width, order, start, count = 1, "|", first, last - first
    dt = np.dtype(f"{order}u{width}")
    # uint64 holds 4 * (2^32 - 1): no wrap for any field.
    fa = np.frombuffer(a, dt, count, start).astype(np.uint64)
    fb = np.frombuffer(b, dt, count, start).astype(np.uint64)
    mean = (fa * (4 - k) + fb * k) >> _ARITH_DENOM_SHIFT
    out = bytearray(a)
    out[start : start + count * width] = mean.astype(dt).tobytes()
    return bytes(out)


_U32_MAX = 0xFFFFFFFF  # largest 4-byte field; its square still fits uint64


def _isqrt_u64(n):
    """Exact ``floor(sqrt(n))`` per element for uint64 *n* with root <= 2**32 - 1.

    float64 sqrt is within 1 of the root, so one fix-up step each way is exact.
    """
    r = np.minimum(np.sqrt(n.astype(np.float64)), _U32_MAX).astype(np.uint64)
    r = np.where(r * r > n, r - 1, r)
    up = r + 1
    return np.where((up <= _U32_MAX) & (up * up <= n), up, r)


def geo_mid(a: bytes, b: bytes, rng) -> bytes:
    """Geometric mean of two inputs over their differing span.

    Same field grid as :func:`arith_mid` (1/2/4-byte fields, BE or LE, grid
    starting ``phase`` bytes before the first differing byte); each field
    becomes ``ceil(sqrt((x+1) * (y+1))) - 1``.  The +1 keeps 0 from absorbing
    (``isqrt(0 * y) = 0`` would return the parent); rounding up keeps a gap of
    2 reachable (floor maps x, x+2 back to x).  Halves the exponent, not
    the value: it bisects a boundary in log space, so a small ``K`` between
    0 and 2^32 takes ~log2(log2 K) steps where the arithmetic mean takes ~32.
    The child field lies in ``[min, max]``; equal fields are fixed points, so
    shared bytes (magic, headers) survive.  No weight is drawn: only 1/2 exists.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.  When no
    whole field fits the span it falls back to bytes.  Returns *a* unchanged
    when either input is empty or they are equal.

    Example (one byte)::

        a=0x03  b=0x23  ->  sqrt(4 * 36) - 1 = 0x0b

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    if len(b) < n:
        b = b + a[len(b) :]
    diff = np.flatnonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8, n))
    if diff.size == 0:
        return a
    first, last = int(diff[0]), int(diff[-1]) + 1
    width, order = _ARITH_SHAPES[rng.randrange(len(_ARITH_SHAPES))]
    start = max(first - (rng.randrange(width) if width > 1 else 0), 0)
    count = _arith_count(start, last, width, n)
    if count == 0:
        width, order, start, count = 1, "|", first, last - first
    dt = np.dtype(f"{order}u{width}")
    fa = np.frombuffer(a, dt, count, start).astype(np.uint64)
    fb = np.frombuffer(b, dt, count, start).astype(np.uint64)
    # (2^32)^2 wraps only when both fields are the maximum, i.e. equal: overridden.
    prod = (fa + 1) * (fb + 1)
    floor_root = _isqrt_u64(prod)
    # Round up: floor lands on the lower parent for a gap of 2 (x, x+2 -> x), ceil does not.
    root = floor_root + (floor_root * floor_root < prod) - 1
    out = bytearray(a)
    out[start : start + count * width] = np.where(fa == fb, fa, root).astype(dt).tobytes()
    return bytes(out)


# power_mid: kind drawn uniformly.
_POWER_HARMONIC = 0
_POWER_KINDS = 2  # harmonic, quadratic
# A child within this of floor((x + y) / 2) in every field repeats arith_mid's.
_POWER_NEAR = 1


def _harm_fields(fa, fb):
    """``ceil(2XY / (X+Y)) - 1`` per element (X = fa+1, Y = fb+1), exact in uint64.

    2XY overflows, so split XY = q*S + r (S = X+Y): 2XY/S = 2q + 2r/S with
    0 <= 2r < 2S, whose ceil is 0, 1 or 2.  Round up: floor maps (x, x+2) back
    to x.  XY wraps only for X = Y = 2^32 (equal fields, overridden by callers).
    """
    x, y = fa + 1, fb + 1
    s = x + y
    q, r = np.divmod(x * y, s)
    frac = (r > 0).astype(np.uint64) + (2 * r > s).astype(np.uint64)
    return 2 * q + frac - 1


def _quad_fields(fa, fb):
    """``floor(sqrt((X^2 + Y^2) / 2)) - 1`` per element (X = fa+1, Y = fb+1).

    X^2 + Y^2 reaches 2^65, so halve before adding: X^2 = 2*X*(X>>1) + X*(X&1).
    Round down: the quadratic mean lies above the arithmetic mean.  The sum
    wraps only for X = Y = 2^32 (equal fields, overridden by callers).
    """
    x, y = fa + 1, fb + 1
    half = x * (x >> 1) + y * (y >> 1) + ((x * (x & 1) + y * (y & 1)) >> 1)
    return _isqrt_u64(half) - 1


def power_mid(a: bytes, b: bytes, rng) -> bytes:
    """Harmonic or quadratic mean of two inputs over their differing span.

    Same field grid as :func:`arith_mid`; the kind is drawn per call.  With
    X = x+1, Y = y+1 (the +1 keeps 0 from absorbing) a field becomes
    ``ceil(2XY / (X+Y)) - 1`` (harmonic, below the arithmetic mean: it cuts
    close to the lower parent) or ``floor(sqrt((X^2+Y^2)/2)) - 1`` (quadratic,
    above it: close to the upper parent).  Equal fields are fixed points.

    For close parents every mean sits within 1 of ``floor((x+y)/2)``, so the
    child would repeat :func:`arith_mid`: then *a* is returned (declined).  The
    kinds only differ on parents of unlike magnitude.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.  When no
    whole field fits the span it falls back to bytes.  Returns *a* unchanged
    when either input is empty or they are equal.

    Example (one field, harmonic)::

        a=0  b=0xffffffff  ->  0x00000001      (quadratic: 0xb504f332)

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    if len(b) < n:
        b = b + a[len(b) :]
    diff = np.flatnonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8, n))
    if diff.size == 0:
        return a
    first, last = int(diff[0]), int(diff[-1]) + 1
    width, order = _ARITH_SHAPES[rng.randrange(len(_ARITH_SHAPES))]
    kind = rng.randrange(_POWER_KINDS)
    start = max(first - (rng.randrange(width) if width > 1 else 0), 0)
    count = _arith_count(start, last, width, n)
    if count == 0:
        width, order, start, count = 1, "|", first, last - first
    dt = np.dtype(f"{order}u{width}")
    fa = np.frombuffer(a, dt, count, start).astype(np.uint64)
    fb = np.frombuffer(b, dt, count, start).astype(np.uint64)
    mean = _harm_fields if kind == _POWER_HARMONIC else _quad_fields
    root = np.where(fa == fb, fa, mean(fa, fb))
    gap = np.abs(root.astype(np.int64) - ((fa + fb) >> 1).astype(np.int64))
    if gap.max() <= _POWER_NEAR:
        return a
    out = bytearray(a)
    out[start : start + count * width] = root.astype(dt).tobytes()
    return bytes(out)


def _padded(x: bytes, a: bytes) -> bytes:
    """*x* cut or extended with *a*'s own tail to ``len(a)``."""
    n = len(a)
    return x[:n] if len(x) >= n else x + a[len(x) :]


def _field_grid(n: int, differs, rng, choices: int = 0):
    """Field grid over the span of True entries of *differs*; None when none.

    Draws shape, then (when *choices*) one parameter in [0, choices), then the
    phase -- the same grid as :func:`arith_mid`.  Returns
    ``(dtype, width, start, count, param)``; no whole field fits -> bytes.
    """
    diff = np.flatnonzero(differs)
    if diff.size == 0:
        return None
    first, last = int(diff[0]), int(diff[-1]) + 1
    width, order = _ARITH_SHAPES[rng.randrange(len(_ARITH_SHAPES))]
    param = rng.randrange(choices) if choices else 0
    start = max(first - (rng.randrange(width) if width > 1 else 0), 0)
    count = _arith_count(start, last, width, n)
    if count == 0:
        width, order, start, count = 1, "|", first, last - first
    return np.dtype(f"{order}u{width}"), width, start, count, param


def _put_fields(a: bytes, dt, width: int, start: int, count: int, fields) -> bytes:
    out = bytearray(a)
    out[start : start + count * width] = fields.astype(dt).tobytes()
    return bytes(out)


# lineage_step: momentum multiplier t in {1, 2}.
_MOMENTUM_STEPS = 2


def lineage_step(c: bytes, p: bytes, rng) -> bytes:
    """Repeat a step: ``c + (c - p) * t`` per field, t in {1, 2}, saturating.

    *p* is the parent of *c*.  If going from *p* to *c* gained coverage, the
    same step again (t=1) or a doubled one (t=2) is tried without a feedback
    loop.  Fields are 1/2/4-byte (BE or LE) over the span where *c* and *p*
    differ (grid as :func:`arith_mid`); the result clips to ``[0, 2^(8w)-1]``
    instead of wrapping.  Equal fields are fixed points.

    Length is that of *c*; a short *p* is padded with *c*'s tail.  Returns *c*
    unchanged when either input is empty or they are equal.

    Example (one byte, t=2)::

        p=0x10  c=0x20  ->  0x40       (t=2, c=0xa0: 0xff, saturated)

    Args:
        c: Child (the base input).
        p: Its parent.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(c).
    """
    n = len(c)
    if n == 0 or not p:
        return c
    p = _padded(p, c)
    grid = _field_grid(
        n, np.frombuffer(c, np.uint8) != np.frombuffer(p, np.uint8), rng, _MOMENTUM_STEPS
    )
    if grid is None:
        return c
    dt, width, start, count, param = grid
    fc = np.frombuffer(c, dt, count, start).astype(np.int64)
    fp = np.frombuffer(p, dt, count, start).astype(np.int64)
    out = np.clip(fc + (fc - fp) * (param + 1), 0, (1 << (8 * width)) - 1)
    return _put_fields(c, dt, width, start, count, out)


# diff_evo: F = num / 2 for num in (1, 2, 4), i.e. F in {1/2, 1, 2}.
_DE_SCALES = (1, 2, 4)


def diff_evo(a: bytes, b: bytes, c: bytes, rng) -> bytes:
    """Differential evolution DE/rand/1: ``a + F * (b - c)`` per field.

    F is drawn from {1/2, 1, 2}.  Fields are 1/2/4-byte (BE or LE) over the
    span where *b* and *c* differ (grid as :func:`arith_mid`); the sum
    saturates to ``[0, 2^(8w)-1]``.  Where *b* equals *c* the difference is 0,
    so *a* survives there.  No lineage is needed, only three distinct seeds.

    Length is that of *a*; short *b*/*c* are padded with *a*'s tail.  Returns
    *a* unchanged when *b* equals *c* or any input is empty.

    Example (one byte, F=2)::

        a=0x10  b=0x30  c=0x20  ->  0x30

    Args:
        a: Base input.
        b: First difference donor.
        c: Second difference donor.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b or not c:
        return a
    b, c = _padded(b, a), _padded(c, a)
    grid = _field_grid(
        n, np.frombuffer(b, np.uint8) != np.frombuffer(c, np.uint8), rng, len(_DE_SCALES)
    )
    if grid is None:
        return a
    dt, width, start, count, param = grid
    fa, fb, fc = (np.frombuffer(x, dt, count, start).astype(np.int64) for x in (a, b, c))
    # Floor shift keeps F=1/2 exact on odd differences.
    out = np.clip(fa + (((fb - fc) * _DE_SCALES[param]) >> 1), 0, (1 << (8 * width)) - 1)
    return _put_fields(a, dt, width, start, count, out)


def bit_majority(a: bytes, b: bytes, c: bytes) -> bytes:
    """Bitwise majority of three inputs: ``(a&b) | (a&c) | (b&c)``.

    A bit survives when at least two parents have it, so header bytes shared
    by two seeds are kept and a bit unique to one parent is dropped.  Needs no
    randomness.  Length is that of *a*; short *b*/*c* are padded with *a*'s
    tail.  Returns *a* when it is empty.

    Example::

        a=0b1100  b=0b1010  c=0b0110  ->  0b1110

    Args:
        a: Base input.
        b: Second parent.
        c: Third parent.

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0:
        return a
    x, y, z = (np.frombuffer(v, np.uint8, n) for v in (a, _padded(b, a), _padded(c, a)))
    return ((x & y) | (x & z) | (y & z)).tobytes()


def field_median(a: bytes, b: bytes, c: bytes, rng) -> bytes:
    """Median of three inputs per 1/2/4-byte field (BE or LE).

    The grid covers the span where any two inputs differ (grid as
    :func:`arith_mid`).  The median is one of the three field values, so it
    never produces a value absent from every parent; fields where two parents
    agree take that value.  Length is that of *a*; short *b*/*c* are padded
    with *a*'s tail.  Returns *a* unchanged when all inputs agree.

    Example (one byte)::

        a=0x10  b=0x90  c=0x30  ->  0x30

    Args:
        a: Base input.
        b: Second parent.
        c: Third parent.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0:
        return a
    b, c = _padded(b, a), _padded(c, a)
    va, vb, vc = (np.frombuffer(v, np.uint8) for v in (a, b, c))
    grid = _field_grid(n, (va != vb) | (va != vc), rng)
    if grid is None:
        return a
    dt, width, start, count, _ = grid
    fa, fb, fc = (np.frombuffer(x, dt, count, start) for x in (a, b, c))
    med = np.maximum(np.minimum(fa, fb), np.minimum(np.maximum(fa, fb), fc))
    return _put_fields(a, dt, width, start, count, med)


# line_blend: child = a + t * (b - a), t = num / 8 for num in this tuple, i.e. t in
# [-1/2, 3/2] in eighths.  t=0 (a) and t=1 (b) are left out: those children are the
# parents, already executed.  arith_mid only reaches t in {1/4, 1/2, 3/4}.
_LINE_BLEND_NUMS = (-4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12)
_LINE_BLEND_SHIFT = 3  # /8


def line_blend(a: bytes, b: bytes, rng) -> bytes:
    """Extended line recombination: ``a + t * (b - a)`` per field, t in [-1/2, 3/2].

    One t (a multiple of 1/8, never 0 or 1) is drawn per call.  Fields are
    1/2/4-byte (BE or LE) over the span where *a* and *b* differ (grid as
    :func:`arith_mid`); the result is floored (shift, exact on negative gaps) and
    saturates to ``[0, 2^(8w)-1]``.  Unlike :func:`arith_mid`, t outside [0, 1]
    steps *past* either parent, so a boundary beyond both seeds is reachable.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.  Returns
    *a* unchanged when either input is empty or they are equal.

    Example (one byte, t = 3/2)::

        a=0x10  b=0x30  ->  0x40

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    b = _padded(b, a)
    grid = _field_grid(
        n, np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8), rng, len(_LINE_BLEND_NUMS)
    )
    if grid is None:
        return a
    dt, width, start, count, param = grid
    fa = np.frombuffer(a, dt, count, start).astype(np.int64)
    fb = np.frombuffer(b, dt, count, start).astype(np.int64)
    step = ((fb - fa) * _LINE_BLEND_NUMS[param]) >> _LINE_BLEND_SHIFT
    return _put_fields(a, dt, width, start, count, np.clip(fa + step, 0, (1 << (8 * width)) - 1))


def field_minmax(a: bytes, b: bytes, rng) -> bytes:
    """Per-field minimum or maximum of two inputs (kind drawn 50/50).

    Fields are 1/2/4-byte (BE or LE) over the span where *a* and *b* differ
    (grid as :func:`arith_mid`).  Each field takes the smaller (or larger)
    parent value, so the child mixes both parents and pushes every field to one
    end of the range the two seeds span; values are numeric, not bytewise.
    Equal fields are fixed points.

    Length is that of *a*; a short *b* is padded with *a*'s own tail.  Returns
    *a* unchanged when either input is empty or they are equal.

    Example (one byte)::

        a=0x10,0x90  b=0x20,0x40  ->  min 0x10,0x40   max 0x20,0x90

    Args:
        a: Base input.
        b: Donor input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b:
        return a
    b = _padded(b, a)
    grid = _field_grid(n, np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8), rng, 2)
    if grid is None:
        return a
    dt, width, start, count, param = grid
    fa = np.frombuffer(a, dt, count, start)
    fb = np.frombuffer(b, dt, count, start)
    return _put_fields(
        a, dt, width, start, count, np.maximum(fa, fb) if param else np.minimum(fa, fb)
    )


# nm_reflect: alpha = s / 2 for s in (1, 2, 4), i.e. contraction, reflection, expansion.
_NM_SCALES = (1, 2, 4)


def nm_reflect(a: bytes, b: bytes, c: bytes, rng) -> bytes:
    """Nelder-Mead step of *a* through the centroid of *b* and *c*, per field.

    With ``cen = (b + c) / 2`` a field becomes ``cen + alpha * (cen - a)``,
    alpha in {1/2, 1, 2} (contraction, reflection, expansion).  alpha = 1 is the
    parallelogram rule ``b + c - a``.  *a* plays the worst vertex, so it is the
    one that moves.  Fields are 1/2/4-byte (BE or LE) over the span where any
    input differs (grid as :func:`arith_mid`); results are floored and saturate
    to ``[0, 2^(8w)-1]``.  Where all three agree *a* survives.

    Length is that of *a*; short *b*/*c* are padded with *a*'s tail.  Returns
    *a* unchanged when all inputs agree or any is empty.

    Example (one byte, alpha = 1)::

        a=0x10  b=0x30  c=0x20  ->  0x40

    Args:
        a: Base input (the vertex that is moved).
        b: First anchor.
        c: Second anchor.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b or not c:
        return a
    b, c = _padded(b, a), _padded(c, a)
    va, vb, vc = (np.frombuffer(v, np.uint8) for v in (a, b, c))
    grid = _field_grid(n, (va != vb) | (va != vc), rng, len(_NM_SCALES))
    if grid is None:
        return a
    dt, width, start, count, param = grid
    fa, fb, fc = (np.frombuffer(x, dt, count, start).astype(np.int64) for x in (a, b, c))
    twice = fb + fc  # 2 * centroid, exact
    # cen + alpha*(cen - a) = (twice + s * (twice - 2a) / 2) / 2, both shifts floor.
    out = (twice + ((_NM_SCALES[param] * (twice - 2 * fa)) >> 1)) >> 1
    return _put_fields(a, dt, width, start, count, np.clip(out, 0, (1 << (8 * width)) - 1))


def opposition(a: bytes, b: bytes, c: bytes, rng) -> bytes:
    """Opposition-based step: mirror *a* inside the range the three inputs span.

    Per 1/2/4-byte field (BE or LE, grid as :func:`arith_mid` over where any
    input differs) ``lo + hi - a`` with ``lo = min(a, b, c)`` and
    ``hi = max(a, b, c)``.  A field at the low end goes to the high end and
    vice versa; the midpoint is a fixed point.  The result never leaves
    ``[lo, hi]``, so no saturation is needed.

    Length is that of *a*; short *b*/*c* are padded with *a*'s tail.  Returns
    *a* unchanged when all inputs agree or any is empty.

    Example (one byte)::

        a=0x10  b=0x30  c=0x20  ->  0x30

    Args:
        a: Base input.
        b: Second input.
        c: Third input.
        rng: Random source (``rand_pool``).

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not b or not c:
        return a
    b, c = _padded(b, a), _padded(c, a)
    va, vb, vc = (np.frombuffer(v, np.uint8) for v in (a, b, c))
    grid = _field_grid(n, (va != vb) | (va != vc), rng)
    if grid is None:
        return a
    dt, width, start, count, _ = grid
    fa, fb, fc = (np.frombuffer(x, dt, count, start).astype(np.int64) for x in (a, b, c))
    lo = np.minimum(np.minimum(fa, fb), fc)
    hi = np.maximum(np.maximum(fa, fb), fc)
    return _put_fields(a, dt, width, start, count, lo + hi - fa)


# Byte patterns for masked_merge: a bit set takes the base, a clear bit the donor.
# Each tuple repeats over the input; the first two are the nibble stripes.
_MERGE_MASKS = (
    (0xF0,),
    (0x0F,),
    (0xFF, 0x00),
    (0x00, 0xFF),
    (0xFF, 0xFF, 0x00, 0x00),
    (0x00, 0x00, 0xFF, 0xFF),
    (0xAA,),
    (0x55,),
    (0xCC,),
    (0x33,),
)


def masked_merge(a: bytes, b: bytes, rng) -> bytes:
    """Bitwise select between *a* and *b* through a repeating byte mask.

    ``(a & m) | (b & ~m)`` with ``m`` a periodic pattern drawn from
    :data:`_MERGE_MASKS` (nibble stripes, alternating bytes or byte pairs,
    bit stripes) rotated by a drawn phase.  A uniform-crossover cut finds
    byte boundaries only; this also splits inside a byte, so a flag word or
    a packed field takes some bits from each parent.

    Length is that of *a*; a short *b* is padded with *a*'s tail.  Returns
    *a* without drawing when either input is empty.

    Example (mask 0xF0)::

        a=ab cd  b=12 34  ->  a2 c4

    Args:
        a: Base input.
        b: Donor input.
        rng: Draw source with ``randrange``.

    Returns:
        Child with len == len(a).
    """
    if not a or not b:
        return a
    pattern = _MERGE_MASKS[rng.randrange(len(_MERGE_MASKS))]
    phase = rng.randrange(len(pattern))
    period = np.array(pattern[phase:] + pattern[:phase], np.uint8)
    n = len(a)
    mask = np.resize(period, n)
    va = np.frombuffer(a, np.uint8)
    vb = np.frombuffer(_padded(b, a), np.uint8)
    return ((va & mask) | (vb & ~mask)).tobytes()


def position_marginal(a: bytes, donors: list[bytes], rng) -> bytes:
    """Take each byte of a window from a uniformly drawn parent, per position.

    Parents are *a* and every donor, aligned at offset 0 and padded with *a*'s
    tail.  A window of drawn length and start is filled position by position:
    one parent index per byte, uniform over the parents, so the child's
    marginal at each offset is the parents' own value distribution there.
    Bytes outside the window are *a*'s.  Not a corpus-wide histogram: the
    marginal is over the parents handed in, not over every seed.

    Length is that of *a*.  Returns *a* without drawing when it is empty or
    there are no donors.

    Example (window 4 at 0, picks base/d1/d2/d1)::

        a=AAAA  d1=BBBB  d2=CCCC  ->  A B C B

    Args:
        a: Base input.
        donors: Other inputs.
        rng: Draw source with ``randrange``.

    Returns:
        Child with len == len(a).
    """
    n = len(a)
    if n == 0 or not donors:
        return a
    length = 1 + rng.randrange(n)
    start = rng.randrange(n - length + 1)
    end = start + length
    k = len(donors) + 1
    # One parent index per byte.  A pool-backed rng slices them in one C-level
    # operation (same one-word-per-draw, ``% k`` semantics as ``randrange``);
    # anything else keeps the scalar loop, so scripted draw sequences hold.
    bulk = getattr(rng, "randrange_list", None)
    pick = np.array(bulk(k, length) if bulk else [rng.randrange(k) for _ in range(length)])
    # Only the window is gathered: stacking whole parents copied (k * n) bytes
    # to read ``length`` of them.
    parents = np.stack(
        [np.frombuffer(a, np.uint8, length, start)]
        + [np.frombuffer(_padded(d, a), np.uint8, length, start) for d in donors]
    )
    out = bytearray(a)
    out[start:end] = parents[pick, np.arange(length)].tobytes()
    return bytes(out)


DICT_MUTATIONS = [
    "dict_insert",
    "dict_replace",
    "dict_overwrite",
    "dict_prepend",
    "dict_append",
    "checksum_repair",
    "token_dup",
]


def _decode_dict_escapes(token: str) -> bytes:
    """Decode AFL dictionary escapes in *token* (quotes already stripped).

    Single left-to-right pass rather than a regex sweep, because the escapes
    are not independent: ``\\\\x41`` is an escaped backslash followed by the
    literal text ``x41``, but a regex scanning for ``\\x[0-9a-f]{2}`` matches
    at offset 1 and yields a backslash followed by ``A``. Consuming ``\\\\``
    as one unit before looking for ``\\x`` is the only way to get that right.

    Recognised: ``\\xNN`` (hex byte), ``\\\\`` (backslash), ``\\"`` (quote).
    An unrecognised escape keeps its backslash literally, as AFL does --
    dictionaries in the wild carry things like ``\\1a`` that are not escapes
    at all, and dropping the backslash would silently alter the token.
    """
    out = bytearray()
    i = 0
    n = len(token)
    while i < n:
        if token[i] != "\\":
            # Copy the whole run up to the next backslash in one encode().
            j = token.find("\\", i)
            if j == -1:
                j = n
            out.extend(token[i:j].encode("utf-8"))
            i = j
            continue
        if i + 1 >= n:  # trailing lone backslash
            out.append(0x5C)
            break
        nxt = token[i + 1]
        if nxt == "x" and i + 3 < n and _IS_HEX(token[i + 2]) and _IS_HEX(token[i + 3]):
            out.append(int(token[i + 2 : i + 4], 16))
            i += 4
        elif nxt == "\\":
            out.append(0x5C)
            i += 2
        elif nxt == '"':
            out.append(0x22)
            i += 2
        else:
            out.append(0x5C)
            i += 1
    return bytes(out)


def _IS_HEX(c: str) -> bool:
    return c in "0123456789abcdefABCDEF"


def parse_dict_line(line: str) -> bytes | None:
    """Parse a single dictionary line.

    Handles the AFL dictionary format: an optional ``name`` (or ``name@level``)
    followed by ``=``, then the token itself enclosed in double quotes, with
    ``\\xNN`` / ``\\\\`` / ``\\"`` escapes inside it. A bare quoted token with
    no ``name=`` prefix is equally valid and is what most of the dictionaries
    under ``dictionaries/`` actually use.

    The enclosing quotes are DELIMITERS, not content. They were previously
    kept, so every token from a standard AFL dictionary carried a spurious
    0x22 on each end -- ``"IDAT"`` rather than ``IDAT`` -- and therefore
    matched nothing in the target. That affected 12,169 of the 18,311 tokens
    in the shipped dictionaries (66.5%). No test caught it because the
    existing ones only asserted the result was non-None `bytes`, never what
    the bytes were; the tests added alongside this fix assert values.

    The token is located by its quotes rather than by splitting on the first
    ``=``, which mangled any token containing one: ``"a=b"`` split into
    ``"a`` and ``b"`` and returned the latter.

    A line with NO quotes is taken to be a bare token in its entirety, and is
    NOT split on ``=``. AFL only ever puts an unquoted ``=`` between a name
    and its quoted value, so a line without quotes cannot be a name/value
    pair -- and the two shipped dictionaries that use the bare form
    (``ruby.dict``, ``rar.dict``, 5,770 lines between them) confirm it: every
    one is a token, 296 of which contain an ``=``. Splitting them turned
    ``!=`` into an empty token and ``==`` into ``=``.

    Args:
        line: Raw line from dictionary file.

    Returns:
        Parsed token bytes, or None if the line is empty, a comment, or
        carries no token (``NAME=""``) -- a zero-length token cannot
        contribute to a mutation, so it is dropped rather than stored.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    start = line.find('"')
    end = line.rfind('"')
    token = line[start + 1 : end] if (start != -1 and end > start) else line
    return _decode_dict_escapes(token) or None


def load_dictionary(path: str) -> list[bytes]:
    """Load tokens from a dictionary file.

    Args:
        path: Path to dictionary file.

    Returns:
        List of token byte sequences.

    Raises:
        FileNotFoundError: If dictionary file does not exist.
    """
    d = []
    with open(path, errors="replace") as f:
        for line in f:
            tok = parse_dict_line(line)
            if tok is not None:
                d.append(tok)
    return d


def minimize_bytes(data: bytes, interesting_fn, max_stages: int = 128) -> bytes:
    """Delta-debugging style minimizer: binary-search for the smallest input
    that still triggers the same behavior.

    Args:
        data: The original input to minimize.
        interesting_fn: Callable(bytes) -> bool, returns True if input is still interesting.
        max_stages: Maximum number of accepted reductions before stopping.

    Returns:
        Minimized input that still triggers the same behavior.
    """
    if not data or not interesting_fn(data):
        return data

    # C-Reduce pass manager: cursor kept on success, verdicts memoized.
    oracle = Oracle(lambda d: Verdict.PASS if interesting_fn(d) else Verdict.FAIL)
    return Reducer(oracle, [(Phase.MAIN, ChunkPass())], max_steps=max_stages).run(data)


def _divisor_sizes(n: int) -> list[int]:
    """Return reduction chunk sizes for delta-debugging, from large to small.

    Uses halving then 1/4, 1/8, ..., then individual bytes.
    """
    sizes = set()
    s = n // 2
    while s >= 1:
        sizes.add(s)
        s //= 2
    sizes.add(1)
    return sorted(sizes, reverse=True)


# ---------------------------------------------------------------------------
# Type-aware mutation (ported from AFL++ redqueen.c type_replace)
# ---------------------------------------------------------------------------


# Character class ranges: (start, end) inclusive
_CHAR_CLASSES = [
    (0x41, 0x46),  # A-F
    (0x61, 0x66),  # a-f
    (0x32, 0x39),  # 2-9
    (0x47, 0x5A),  # G-Z
    (0x67, 0x7A),  # g-z
    (0x21, 0x2A),  # ! to *
    (0x2C, 0x2E),  # , to .
    (0x3A, 0x40),  # : to @
    (0x5B, 0x60),  # [ to `
    (0x7B, 0x7E),  # { to ~
]

# Direct swaps within/between classes
_SWAP_MAP = {
    0x2B: 0x2F,  # + <-> /
    0x2F: 0x2B,
    0x20: 0x09,  # space <-> tab
    0x09: 0x20,
    0x0D: 0x0A,  # CR <-> LF
    0x0A: 0x0D,
    0x00: 0x01,  # NUL <-> SOH
    0x01: 0x00,
    0xFF: 0x00,
}


def _in_class(b: int) -> tuple[int, int] | None:
    """Return the character class range for a byte, or None."""
    for start, end in _CHAR_CLASSES:
        if start <= b <= end:
            return (start, end)
    return None


# Precomputed translate table: byte -> deterministic replacement within same class.
# Avoids per-byte Python branching in type_replace(). Each entry is a fixed
# but different value from the same character class.
_TYPE_REPLACE_TABLE = bytes.maketrans(b"", b"")  # identity as base
_TYPE_REPLACE_TBL = bytearray(256)
for _b in range(256):
    if _b in _SWAP_MAP:
        _TYPE_REPLACE_TBL[_b] = _SWAP_MAP[_b]
    elif 0x30 <= _b <= 0x39:
        _TYPE_REPLACE_TBL[_b] = 0x30 + (_b * 7 + 3) % 10
    elif 0x41 <= _b <= 0x5A:
        _TYPE_REPLACE_TBL[_b] = 0x41 + (_b * 13 + 5) % 26
    elif 0x61 <= _b <= 0x7A:
        _TYPE_REPLACE_TBL[_b] = 0x61 + (_b * 17 + 7) % 26
    elif _b < 32:
        _TYPE_REPLACE_TBL[_b] = _b ^ 0x1F
    else:
        _TYPE_REPLACE_TBL[_b] = _b ^ 0x7F
_TYPE_REPLACE_TABLE = bytes(_TYPE_REPLACE_TBL)


def type_replace_byte(b: int, rng) -> int:
    """Replace a byte with a different value from the same character class.

    Preserves the 'type' of the byte: hex digits stay hex, digits stay
    digits, uppercase stays uppercase, etc. This is useful for fuzzing
    text-based formats where structural tokens must remain valid.

    Ported from AFL++ redqueen.c type_replace.

    Args:
        b: Original byte value (0-255).

    Returns:
        A different byte value from the same character class.
    """
    # Direct swaps
    if b in _SWAP_MAP:
        return _SWAP_MAP[b]

    # Character class ranges
    cls = _in_class(b)
    if cls:
        start, end = cls
        size = end - start
        if size == 0:
            # Single-member class (like '0' or '1'), flip to the other
            if b == 0x30:
                return 0x31  # '0' -> '1'
            if b == 0x31:
                return 0x30  # '1' -> '0'
            return b ^ 0x01
        c = b
        while c == b:
            c = start + rng.randint(0, size)
        return c

    # Default: XOR to flip bits while staying in printable-ish range
    if b < 32:
        return b ^ 0x1F
    return b ^ 0x7F


def type_replace(data: bytes) -> bytes:
    """Replace all bytes with different values from the same character class.

    Uses a precomputed 256-byte translate table for O(n) processing
    with no per-byte Python branching.

    Args:
        data: Input bytes to mutate.

    Returns:
        Mutated bytes with each byte replaced within its class.
    """
    return data.translate(_TYPE_REPLACE_TABLE)


# ---------------------------------------------------------------------------
# Duplicate elimination helpers (ported from AFL++ afl-fuzz-one.c)
# ---------------------------------------------------------------------------


def could_be_bitflip(xor_val: int) -> bool:
    """Check if an XOR difference could be produced by a bitflip stage.

    Deterministic bitflip stages flip 1, 2, or 4 contiguous bits, or
    flip whole bytes (XOR 0xFF). If xor_val matches one of these patterns,
    a later arithmetic or interesting-value stage would produce a duplicate.

    Args:
        xor_val: XOR between old and new byte/word value.

    Returns:
        True if the difference is already covered by bitflip stages.
    """
    if not xor_val:
        return True

    # Find position of lowest set bit
    sh = 0
    v = xor_val
    while not (v & 1):
        sh += 1
        v >>= 1

    # 1-, 2-, and 4-bit patterns are covered anywhere
    if v in (1, 3, 15):
        return True

    # 8-, 16-, 32-bit patterns only at byte boundaries
    if sh & 7:
        return False

    return v in (0xFF, 0xFFFF, 0xFFFFFFFF)


def _word_arith(old_val: int, new_val: int, blen: int) -> bool:
    """One differing aligned word within +/-ARITH_MAX, LE or BE."""
    diffs = 0
    ov = nv = 0
    for i in range(blen // 2):
        a = (old_val >> (16 * i)) & 0xFFFF
        b = (new_val >> (16 * i)) & 0xFFFF
        if a != b:
            diffs += 1
            ov, nv = a, b
    if diffs != 1:
        return False

    # Little-endian check
    if ((ov - nv) & 0xFFFF) <= ARITH_MAX or ((nv - ov) & 0xFFFF) <= ARITH_MAX:
        return True
    # Big-endian check (byte-swap)
    ov_be = ((ov & 0xFF) << 8) | ((ov >> 8) & 0xFF)
    nv_be = ((nv & 0xFF) << 8) | ((nv >> 8) & 0xFF)
    return ((ov_be - nv_be) & 0xFFFF) <= ARITH_MAX or ((nv_be - ov_be) & 0xFFFF) <= ARITH_MAX


def could_be_arith(old_val: int, new_val: int, blen: int) -> bool:
    """Check if a value change could be produced by an arithmetic stage.

    Arithmetic stages add/subtract small values (1..ARITH_MAX) to individual
    bytes, words, or dwords. This checks if the old->new difference at any
    byte/word/dword boundary is within ARITH_MAX.

    Args:
        old_val: Original value (u32).
        new_val: New value (u32).
        blen: Byte length of the value (1, 2, or 4).

    Returns:
        True if the difference is already covered by arithmetic stages.
    """
    if old_val == new_val:
        return True

    # Check single-byte adjustments
    diffs = 0
    ov = nv = 0
    for i in range(blen):
        a = (old_val >> (8 * i)) & 0xFF
        b = (new_val >> (8 * i)) & 0xFF
        if a != b:
            diffs += 1
            ov, nv = a, b

    if diffs == 1 and (((ov - nv) & 0xFF) <= ARITH_MAX or ((nv - ov) & 0xFF) <= ARITH_MAX):
        return True

    if blen == 1:
        return False
    if _word_arith(old_val, new_val, blen):
        return True

    # Check dword adjustments
    if blen != 4:
        return False
    return ((old_val - new_val) & 0xFFFFFFFF) <= ARITH_MAX or (
        (new_val - old_val) & 0xFFFFFFFF
    ) <= ARITH_MAX


def _word_interest(old_val: int, new_val: int, blen: int) -> bool:
    """INTERESTING_16 word (BE too when blen > 2) at any byte offset gives new_val."""
    for i in range(blen - 1):
        for j in range(len(INTERESTING_16)):
            tval = (old_val & ~(0xFFFF << (8 * i))) | ((INTERESTING_16[j] & 0xFFFF) << (8 * i))
            if new_val == tval:
                return True
            if blen > 2:
                # Big-endian variant
                swapped = ((INTERESTING_16[j] & 0xFF) << 8) | ((INTERESTING_16[j] >> 8) & 0xFF)
                tval = (old_val & ~(0xFFFF << (8 * i))) | (swapped << (8 * i))
                if new_val == tval:
                    return True
    return False


def could_be_interest(old_val: int, new_val: int, blen: int, check_le: bool = True) -> bool:
    """Check if a value change could be produced by an interesting-value stage.

    Interesting-value stages replace bytes/words/dwords with specific
    boundary values (-128, 0, 1, 127, 255, 32767, etc.). This checks
    if old_val with one such replacement at any position yields new_val.

    Args:
        old_val: Original value (u32).
        new_val: New value (u32).
        blen: Byte length (1, 2, or 4).
        check_le: Also check LE word insertions before BE attempts.

    Returns:
        True if the difference is already covered by interesting-value stages.
    """
    if old_val == new_val:
        return True

    # Check single-byte insertions
    for i in range(blen):
        for j in range(len(INTERESTING_8)):
            tval = (old_val & ~(0xFF << (8 * i))) | ((INTERESTING_8[j] & 0xFF) << (8 * i))
            if new_val == tval:
                return True

    if blen == 2 and not check_le:
        return False

    # Check two-byte (word) insertions
    if _word_interest(old_val, new_val, blen):
        return True

    if blen == 4 and check_le:
        for j in range(len(INTERESTING_32)):
            if new_val == (INTERESTING_32[j] & 0xFFFFFFFF):
                return True

    return False


# ---------------------------------------------------------------------------
# Supplementary mutations (from AFL++ afl-mutations.h)
# ---------------------------------------------------------------------------


_BYTE_VALUES = 256


@cache
def redundant_byte_table() -> np.ndarray:
    """Flat ``[(old << 8) | new]`` table: True if deterministic stages cover old -> new.

    One-byte case of bitflip / arithmetic / interesting-value dedup, built
    from the scalar predicates so the two can never disagree. Lazy: ~150 ms.

        e.g. table[(0x10 << 8) | 0x11] -> True  (single bitflip)
    """
    table = np.zeros(_BYTE_VALUES * _BYTE_VALUES, dtype=bool)
    for old in range(_BYTE_VALUES):
        for new in range(_BYTE_VALUES):
            table[(old << 8) | new] = (
                old == new
                or could_be_bitflip(old ^ new)
                or could_be_arith(old, new, 1)
                or could_be_interest(old, new, 1)
            )
    return table


def _big_int_squared(rng, cap: int = (1 << 30) - 1) -> int:
    """Sample an int biased toward 0 with a heavy tail up to ``cap ** 2``.

    Same Beta(1/2, 1) shape as squaring a uniform draw (density ~1/(2*sqrt(y)),
    most mass near zero, occasional huge value), but applied to the
    continuous identity ``random() ** 2`` rather than an already-discretized
    int. Squaring an integer draw (``rng.randint(0, cap) ** 2``) only ever
    lands on perfect squares -- out of the ``cap ** 2`` integers in range,
    only the ``cap`` perfect squares are reachable, so a parser's
    overflow/boundary checks would almost never see an arbitrary large
    non-square value. Scaling a float draw keeps the density but is dense
    over the whole range.
    """
    return int(rng.random() ** 2 * cap * cap)


# Below this length the scalar byte loop wins; above it the numpy whole-buffer
# scan is ~2x and climbs to ~20x. Measured crossover is ~512B regardless of
# digit density (numpy's fixed ~15us frombuffer/flatnonzero overhead dominates
# small inputs). Word-at-a-time SWAR in pure Python loses to both -- bignum
# allocation per 8 bytes outweighs the trick, so numpy is the real "8 bytes at
# once" path here.
_DIGIT_SPANS_NP_MIN = 512


def _digit_spans_scalar(data: bytes) -> list[tuple[int, int]]:
    """[start, end) spans of ASCII digit runs of length >= 2 (per-byte loop)."""
    numbers: list[tuple[int, int]] = []
    start = -1
    n = len(data)
    for i, v in enumerate(data):
        digit = 0x30 <= v <= 0x39
        if digit:
            if start == -1:
                start = i
            continue

        if start != -1 and i - start > 1:
            numbers.append((start, i))
        start = -1

    if start != -1 and n - start > 1:
        numbers.append((start, n))
    return numbers


def _digit_spans_np(data: bytes) -> list[tuple[int, int]]:
    """[start, end) spans of ASCII digit runs of length >= 2 (numpy scan).

    Classifies every byte as a digit at once, then reads run edges off the
    first difference of the False-padded mask: +1 marks a run start, -1 a run
    end. Equivalent to the scalar loop; faster once len(data) >= the threshold.
    """
    n = len(data)
    arr = np.frombuffer(data, np.uint8)
    mask = (arr >= 0x30) & (arr <= 0x39)

    # Pad with False either side so a run touching an edge still yields a
    # +1/-1 pair; diff then pairs each start with its end.
    padded = np.empty(n + 2, np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = mask
    edges = np.diff(padded)

    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    keep = (ends - starts) > 1  # length >= 2, matching the scalar condition

    # starts/ends are balanced by the False padding, so strict pairing holds.
    return list(zip(starts[keep].tolist(), ends[keep].tolist(), strict=True))


def _digit_spans(data: bytes) -> list[tuple[int, int]]:
    """[start, end) spans of ASCII digit runs of length >= 2.

    Size-gated: scalar loop for small buffers, numpy scan for large ones.
    """
    if len(data) < _DIGIT_SPANS_NP_MIN:
        return _digit_spans_scalar(data)

    return _digit_spans_np(data)


# Decimal values at the signed and unsigned limits of 8/16/32/64-bit fields, plus
# 2**53 (first double that cannot count by one): where a parsed number overflows.
_INT_WIDTHS = (8, 16, 32, 64)
_DECIMAL_EDGES = tuple(
    sorted(
        {v for w in _INT_WIDTHS for v in (2 ** (w - 1) - 1, 2 ** (w - 1), 2**w - 1, 2**w)} | {2**53}
    )
)


def _random_num(rng) -> int:
    """Replacement value: small int, big int, big-int squared, negative big, or a width limit."""
    strategy = rng.randint(0, 4)
    if strategy == 4:
        return rng.choice(_DECIMAL_EDGES)
    if strategy == 0:
        return rng.randint(0, 999)
    if strategy == 1:
        return rng.randint(0, (1 << 30) - 1)
    if strategy == 2:
        return _big_int_squared(rng)
    return -rng.randint(0, (1 << 30) - 1)


def ascii_num_replace(data: bytes, rng) -> bytes:
    """Replace a whole multi-digit ASCII number with a random numeric value.

    Ported from go-fuzz case 15.  Finds runs of digits (optionally prefixed
    with '-') of length >= 2 and replaces the whole token with a random
    value chosen from: small int [0, 999], big int, big-int squared,
    negative big int, or a 8/16/32/64-bit limit (``_DECIMAL_EDGES``).  If the
    original token was negative, the replacement is also mostly negative.
    """
    if len(data) < 2:
        return data

    # Collect candidate number spans.
    numbers = _digit_spans(data)

    if not numbers:
        return data

    r = rng.choice(numbers)
    neg = data[r[0]] == 45
    raw = data[r[0] + 1 : r[1]] if neg else data[r[0] : r[1]]

    # Only replace when the span is all digits (no embedded '-' mid-token).
    if any(not (0x30 <= b <= 0x39) for b in raw):
        return data

    v = _random_num(rng)
    if neg:
        v = -v
    repl = str(v).encode("ascii")
    prefix = data[: r[0]]
    suffix = data[r[1] :]
    return prefix + repl + suffix


def insert_ascii_num(data: bytes, max_len: int = 65536, *, rng) -> bytes:
    """Insert an ASCII number string at a random position.

    Like ascii_num_replace but inserts rather than overwrites.
    Useful for fuzzing fields that accept numeric values.

    Args:
        data: Input bytes.
        max_len: Maximum output length.

    Returns:
        Bytes with an ASCII number inserted.
    """
    if len(data) >= max_len:
        return data

    idx = rng.randint(0, len(data))
    num = rng.randint(0, 99999)
    num_str = str(num).encode("ascii")
    result = data[:idx] + num_str + data[idx:]
    return result[:max_len]


def byte_shuffle(data: bytes, rng) -> bytes:
    """Shuffle a random subset of bytes in the input.

    Optimized: shuffle only a random portion instead of the entire buffer.

    Args:
        data: Input bytes.

    Returns:
        Partially shuffled bytes.
    """
    if len(data) <= 1:
        return data
    r = rng
    result = bytearray(data)
    # Shuffle only a random 20-50% subset
    n = max(2, len(result) // r.randint(2, 5))
    start = r.randint(0, max(0, len(result) - n))
    # bytearray slicing returns a *copy*, so shuffling result[start:start+n]
    # in place discarded the result and left `result` untouched (no-op).
    # Shuffle the copy, then assign it back into the buffer.
    sub = result[start : start + n]
    r.shuffle(sub)
    result[start : start + n] = sub
    return bytes(result)


def byte_delete(data: bytes, rng) -> bytes:
    """Delete a single random byte from the input.

    Args:
        data: Input bytes.

    Returns:
        Bytes with one byte removed, or original if too short.
    """
    if len(data) <= 1:
        return data

    idx = rng.randint(0, len(data) - 1)
    return data[:idx] + data[idx + 1 :]


def byte_insert(data: bytes, max_len: int = 65536, *, rng) -> bytes:
    """Insert a single random byte at a random position.

    Args:
        data: Input bytes.
        max_len: Maximum output length.

    Returns:
        Bytes with one random byte inserted.
    """
    if len(data) >= max_len:
        return data

    idx = rng.randint(0, len(data))
    val = rng.randint(0, 255)
    return data[:idx] + bytes([val]) + data[idx:]


#: Longest run ``tail_append`` adds; ``choose_len`` still favours 1-8.
_TAIL_APPEND_MAX = 32


def tail_append(data: bytes, max_len: int, *, rng) -> bytes:
    """Append random bytes at the end; the existing prefix is never touched.

    On a linear instruction input (one record per move or call) an insert
    in the middle changes the state every later record runs against, so
    most inserts are rejected. Appending leaves the executed prefix alone.

    Opt-in via ``--op-append`` (gated in the operator registry).

    Args:
        data: Input bytes.
        max_len: Maximum output length.
        rng: RNG.

    Returns:
        ``data`` plus 1..32 random bytes, or ``data`` when full.
    """
    room = max_len - len(data)
    if room <= 0:
        return data

    size = min(choose_len(min(_TAIL_APPEND_MAX, room), rng), room)
    return data + rng.randbytes(size)[:size]


class Mismatch(IntEnum):
    """How ``literal_mismatch`` breaks a literal after its kept prefix."""

    FLIP = 0  # byte k changed, length kept: "tr" + "x" + "e"
    CUT = 1  # input ends after k bytes: "tr" then EOF


def literal_mismatch(data: bytes, tokens, start: int, max_len: int, *, rng) -> bytes | None:
    """Keep a literal's first k bytes and break it at byte k.

    A parser matching ``true`` byte by byte (``*++p != 'r' || ...``) has one
    branch per byte. Whole-token inserts take only the matching sides; this
    takes the k-th mismatching one, or the length check when the input ends
    mid-literal.

    The literal is edited where it occurs at/after ``start`` (wrapping), or
    inserted at ``start`` when absent.

    Args:
        data: Input bytes.
        tokens: Literals (dictionary / cmplog tokens; str or bytes).
        start: Search start and insertion point (the planned site).
        max_len: Maximum output length.
        rng: RNG.

    Returns:
        Mutated bytes, or None when the token is shorter than 2 bytes.
    """
    tok = rng.choice(tokens)
    if isinstance(tok, str):
        tok = tok.encode()
    if len(tok) < 2:
        return None

    k = rng.randint(1, len(tok) - 1)
    mode = Mismatch(rng.randint(0, 1))
    start = min(max(start, 0), len(data))

    # First occurrence at/after start, else the first anywhere.
    pos = data.find(tok, start)
    if pos < 0:
        pos = data.find(tok)

    if mode is Mismatch.CUT:
        head = data[:pos] if pos >= 0 else data[:start]
        return (head + tok[:k])[:max_len]

    bad = tok[:k] + bytes([tok[k] ^ rng.randint(1, 255)]) + tok[k + 1 :]
    if pos >= 0:
        return data[:pos] + bad + data[pos + len(tok) :]
    return (data[:start] + bad + data[start:])[:max_len]


def splice_diff_located(a: bytes, b: bytes, rng) -> bytes:
    """Splice two inputs at optimal cut points found via diff locating.

    Unlike random splice, this finds the first and last differing bytes
    between a and b, then picks cut points only within that range.
    This produces more meaningful hybrids.

    Ported from AFL's locate_diffs + splice logic.

    Args:
        a: First input (base).
        b: Second input (donor).

    Returns:
        Spliced bytes, or a unchanged if inputs are too short or identical.
    """
    if len(a) < 2 or len(b) < 2:
        return a

    min_len = min(len(a), len(b))

    # Find first and last differing positions
    first_diff = -1
    last_diff = -1
    for i in range(min_len):
        if a[i] != b[i]:
            if first_diff == -1:
                first_diff = i
            last_diff = i

    if first_diff == -1:
        # Identical up to min_len — just do random splice
        cut_a = rng.randint(1, len(a) - 1)
        cut_b = rng.randint(1, len(b) - 1)
        return a[:cut_a] + b[cut_b:]

    # Pick cut points within the diff range
    cut_a = rng.randint(first_diff, last_diff)
    cut_b = rng.randint(first_diff, min(last_diff, len(b) - 1))

    return a[:cut_a] + b[cut_b:]


# ---------------------------------------------------------------------------
# Block transposition mutations
# ---------------------------------------------------------------------------


def transpose_bytes(data: bytes, width: int, rng) -> bytes:
    """Permute bytes within a randomly-selected aligned block of *width* bytes.

    For width=2: swaps the two bytes. For width=4 or 8: applies a random
    permutation of all bytes in the block. Preserves input length.

    Args:
        data: Input bytes.
        width: Block width in bytes (2, 4, or 8).

    Returns:
        Bytes with one block's bytes transposed.
    """
    if len(data) < width:
        return data
    max_start = len(data) - width
    start = (rng.randint(0, max_start) // width) * width
    result = bytearray(data)
    # Shuffle in-place on a memoryview slice
    mv = memoryview(result)[start : start + width]
    lst = list(mv)
    rng.shuffle(lst)
    for i, v in enumerate(lst):
        mv[i] = v
    return bytes(result)


def bit_transpose(data: bytes, width: int, rng) -> bytes:
    """Permute bits within a randomly-selected block of *width* bytes.

    Optimized: swaps random bit pairs instead of full shuffle.
    Uses struct.pack_into for in-place write (avoids extra copy).

    Args:
        data: Input bytes.
        width: Block width in bytes (1, 2, 4, or 8).

    Returns:
        Bytes with one block's bits transposed.
    """
    if len(data) < width:
        return data
    max_start = len(data) - width
    start = (rng.randint(0, max_start) // width) * width
    val = int.from_bytes(data[start : start + width], "little")
    total_bits = 8 * width
    # Swap 2-4 random bit pairs instead of full shuffle
    n_swaps = rng.randint(2, min(4, total_bits // 2))
    for _ in range(n_swaps):
        i = rng.randint(0, total_bits - 1)
        j = rng.randint(0, total_bits - 1)
        if i != j:
            bi = (val >> i) & 1
            bj = (val >> j) & 1
            if bi != bj:
                val ^= (1 << i) | (1 << j)
    result = bytearray(data)
    result[start : start + width] = val.to_bytes(width, "little")
    return bytes(result)


# ---------------------------------------------------------------------------
# Rotation / shift / inversion
#
# bit_transpose permutes bits inside a word and byte_flip inverts exactly one
# byte, so before these three the operator table could toggle bits and reorder
# them but could not *translate* them: nothing moved a packed bitfield off its
# alignment, nothing dropped bits off the end of a word, and nothing inverted a
# run that was not byte-aligned.
#
# All three take their word window little-endian, matching bit_transpose above
# and the LSB-first bit numbering that _op_bit_offset_flip uses (bit offset i
# is byte i >> 3, bit i & 7), so a bit offset means the same thing everywhere
# in this codebase.
#
# Note these use only randint/random/choice. That was originally forced: the
# module's default RNG was the stdlib `random` module, which has no
# weighted_choice, so non-uniform draws are spelled as repeated entries in a
# candidate tuple. The default is gone and every caller now supplies a
# RandPool, which does have weighted_choice -- but the spelling stays, because
# rewriting it would change how many values each operator pulls and move the
# output of every seeded run.
# ---------------------------------------------------------------------------

# bytes.translate runs in C, so span_invert's bulk middle section costs one
# pass rather than a Python-level XOR per byte.
_INVERT_TABLE = bytes(b ^ 0xFF for b in range(256))

# Retry budget for the two operators whose output can coincide with their
# input on degenerate windows (all-0x00, all-0xFF). Retrying a few starts
# costs microseconds and stops the operator from spending a scheduler
# selection slot on a guaranteed no-op -- the failure mode that hid in
# byte_shuffle until f4835f6.
_DEGENERATE_RETRIES = 4


def bit_swap(data: bytes, rng, width: int) -> bytes:
    """Swap two randomly selected bit positions within a *width*-byte window.

    Unlike bit_transpose which swaps 2-4 random bit pairs, this swaps exactly
    one pair of bits for more granular mutation control. Preserves popcount
    but changes bit field alignment.

    Args:
        data: Input bytes.
        rng: Optional RNG; defaults to the module-level `random`.
        width: Window size in bytes (1, 2, 4 or 8); caller ensures
            ``len(data) >= width``.

    Returns:
        Bytes with two bits swapped, or input unchanged if no swap occurred.
    """
    if not data:
        return data
    r = rng
    total_bits = 8 * width
    max_start = len(data) - width

    result = bytearray(data)
    for _ in range(_DEGENERATE_RETRIES):
        start = r.randint(0, max_start)
        val = int.from_bytes(data[start : start + width], "little")

        pos1 = r.randint(0, total_bits - 1)
        pos2 = r.randint(0, total_bits - 1)
        if pos1 == pos2:
            continue

        bit1 = (val >> pos1) & 1
        bit2 = (val >> pos2) & 1
        if bit1 != bit2:
            val ^= (1 << pos1) | (1 << pos2)
            result[start : start + width] = val.to_bytes(width, "little")
            return bytes(result)

    return bytes(result)


def bit_rotate(data: bytes, rng) -> bytes:
    """Cyclically rotate the bits of one word-sized window.

    Preserves popcount but shifts every field boundary inside the window,
    which is what breaks packed bitfield decoders and header flag parsing.

    Args:
        data: Input bytes.
        rng: Optional RNG; defaults to the module-level `random`.

    Returns:
        Bytes with one window rotated, or the input unchanged if every
        sampled window was rotation-invariant.
    """
    if not data:
        return data
    r = rng
    width = r.choice(tuple(w for w in (1, 1, 1, 2, 2, 4, 4, 8) if w <= len(data)))
    total_bits = 8 * width
    mask = (1 << total_bits) - 1
    # Sub-byte amounts are the distinctive capability here. A rotation by a
    # multiple of 8 is a cyclic *byte* shift, which swap_bytes and
    # endianness_swap already reach, so only take the full range sometimes.
    #
    # randint rather than random() < 0.75: the exhaustive pool intercepts
    # discrete draws but classifies a continuous one as un-enumerable, which
    # put this operator outside test_no_operator_exceeds_max_len's reach.
    if total_bits == 8 or r.randint(0, 3) < 3:
        amount = r.randint(1, 7)
    else:
        amount = r.randint(1, total_bits - 1)
    left = r.randint(0, 1) == 1
    max_start = len(data) - width
    result = bytearray(data)
    for _ in range(_DEGENERATE_RETRIES):
        start = r.randint(0, max_start)
        val = int.from_bytes(data[start : start + width], "little")
        if left:
            out = ((val << amount) | (val >> (total_bits - amount))) & mask
        else:
            out = ((val >> amount) | (val << (total_bits - amount))) & mask
        if out != val:
            result[start : start + width] = out.to_bytes(width, "little")
            break
    return bytes(result)


def bit_shift(data: bytes, rng) -> bytes:
    """Shift one word-sized window left or right, logically or arithmetically.

    Unlike bit_rotate this is lossy: bits fall off the end and the vacated
    positions are zero-filled (or sign-filled, for the arithmetic right
    shift). Good at length and index fields that get scaled before use.

    Args:
        data: Input bytes.
        rng: Optional RNG; defaults to the module-level `random`.

    Returns:
        Bytes with one window shifted, or the input unchanged if every
        sampled window was shift-invariant.
    """
    if not data:
        return data
    r = rng
    width = r.choice(tuple(w for w in (1, 1, 1, 2, 2, 4, 4, 8) if w <= len(data)))
    total_bits = 8 * width
    mask = (1 << total_bits) - 1
    # Small shifts keep most of the original value in play; a large shift just
    # zeroes the field, which random_bytes already covers.
    amount = min(r.choice((1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 12)), total_bits - 1)
    kind = r.choice(("shl", "shr", "sar"))
    max_start = len(data) - width
    result = bytearray(data)
    for _ in range(_DEGENERATE_RETRIES):
        start = r.randint(0, max_start)
        val = int.from_bytes(data[start : start + width], "little")
        if kind == "shl":
            out = (val << amount) & mask
        elif kind == "shr":
            out = val >> amount
        else:
            out = val >> amount
            if val >> (total_bits - 1):  # sign-propagate
                out |= (mask << (total_bits - amount)) & mask
        if out != val:
            result[start : start + width] = out.to_bytes(width, "little")
            break
    return bytes(result)


def span_invert(data: bytes, rng) -> bytes:
    """Invert a contiguous run of bits, which need not be byte-aligned.

    Generalises byte_flip, which can only invert a whole byte at a
    byte-aligned index. The span length is drawn from sub-byte runs up to the
    whole buffer, so this reaches both single-flag inversion inside a packed
    header and a full ``~buffer``.

    Args:
        data: Input bytes.
        rng: Optional RNG; defaults to the module-level `random`.

    Returns:
        Bytes with one bit run inverted. Always differs from the input --
        the XOR mask is non-zero by construction.
    """
    if not data:
        return data
    r = rng
    total_bits = 8 * len(data)
    span = min(
        r.choice((1, 2, 3, 4, 8, 8, 16, 16, 32, 32, 64, 128, 256, total_bits)),
        total_bits,
    )
    start = r.randint(0, total_bits - span)
    end = start + span - 1
    first, last = start >> 3, end >> 3
    result = bytearray(data)
    if first == last:
        lo, hi = start & 7, end & 7
        result[first] ^= ((1 << (hi - lo + 1)) - 1) << lo
        return bytes(result)
    result[first] ^= (0xFF << (start & 7)) & 0xFF
    result[last] ^= (1 << ((end & 7) + 1)) - 1
    if last > first + 1:
        result[first + 1 : last] = result[first + 1 : last].translate(_INVERT_TABLE)
    return bytes(result)


def span_reverse(data: bytes, rng) -> bytes:
    """Reverse a contiguous byte span (TSP 2-opt neighbourhood).

    A uniform shuffle of *k* bytes hits the exact reversal with probability
    ``1/k!``; this operator produces it in one step. Useful for endian-sensitive
    multi-byte fields and length-prefixed records.

    Opt-in via ``--op-span-reverse`` (gated in the operator registry).

    Args:
        data: Input bytes.
        rng: Optional RNG.

    Returns:
        Bytes with one contiguous span reversed. Length unchanged.
    """
    if len(data) < 2:
        return data
    r = rng
    # Prefer short-to-medium spans; long reverses are less realistic corruptions.
    max_span = min(len(data), r.choice((2, 2, 4, 4, 8, 8, 16, 16, 32, 64, len(data))))
    span = r.randint(2, max_span)
    start = r.randint(0, len(data) - span)
    end = start + span
    result = bytearray(data)
    result[start:end] = result[start:end][::-1]
    return bytes(result)


def span_relocate(data: bytes, rng) -> bytes:
    """Relocate a short contiguous span elsewhere, preserving length (Or-opt).

    Length-preserving move of a block. Distinct from the two-step composition
    ``block_delete`` + ``block_insert`` that the bandit must discover.

    Opt-in via ``--op-span-relocate`` (gated in the operator registry).

    Args:
        data: Input bytes.
        rng: Optional RNG.

    Returns:
        Bytes with one span moved. Length unchanged.
    """
    if len(data) < 3:
        return data
    r = rng
    span = r.randint(1, min(16, len(data) - 1))
    src = r.randint(0, len(data) - span)
    # Destination must leave room for the span and differ from src.
    dest = r.randint(0, len(data) - span)
    if dest == src:
        dest = (src + 1) % (len(data) - span + 1)
    chunk = data[src : src + span]
    # Remove then insert so length is preserved.
    without = data[:src] + data[src + span :]
    # `dest` is already drawn from [0, len(data) - span], which is exactly the
    # range of valid insertion indices into `without` -- so it needs no
    # adjustment. Shifting it left by `span` (as if it were a coordinate in the
    # original buffer) pulled every destination toward the front, and went
    # outright negative whenever span > src, on 5.1% of draws; Python then read
    # the negative index as an offset from the end and placed the span near the
    # tail. The result was still a permutation of the right length, so nothing
    # downstream complained, but the destination distribution was not uniform:
    # with a 64-byte buffer the first byte changed 768 times per 20k draws
    # against 362 for the last, where the two should be comparable.
    result = without[:dest] + chunk + without[dest:]
    return result


# Element widths for bit_repack, weighted toward the ones real formats use:
# 1/2/4/8/16 are PNG's sample depths and BMP's sub-byte bpp modes, 10/12 are
# the common camera-RAW and TIFF extended depths. 3/5/6 are included thinly
# because packed RGB modes (RGB565, RGB332) use them and they are the widths
# most likely to expose an off-by-one in a parser's bit accumulator.
_REPACK_WIDTHS = (1, 1, 2, 2, 3, 4, 4, 4, 5, 6, 8, 8, 8, 10, 12, 16)

# Span sizes in bytes. Capped at 64 so the per-element Python loop stays
# cheap: a 64-byte span at 1-bit elements is already 512 iterations.
_REPACK_SPANS = (2, 4, 4, 8, 8, 16, 16, 32, 64)


def _repack_bits(span: bytes, src_w: int, dst_w: int, msb_first: bool, scale: bool) -> bytes:
    """Re-emit *span*'s ``src_w``-bit elements as ``dst_w``-bit elements.

    Split out from bit_repack so the bit-order and padding semantics can be
    tested directly with fixed parameters. bit_repack itself only samples the
    parameters; everything that can be wrong about the packing is in here.

    Any sub-element tail (``len(span) * 8 % src_w`` bits) is carried through
    verbatim -- dropping it would make the operator lossy in a way that has
    nothing to do with the repack.
    """
    span_bits = len(span) * 8
    n_el = span_bits // src_w
    rem_bits = span_bits - n_el * src_w
    out_bits = n_el * dst_w + rem_bits
    out_len = (out_bits + 7) // 8
    order = "big" if msb_first else "little"
    src_mask = (1 << src_w) - 1
    dst_mask = (1 << dst_w) - 1
    val = int.from_bytes(span, order)

    out = 0
    for i in range(n_el):
        shift = span_bits - (i + 1) * src_w if msb_first else i * src_w
        v = (val >> shift) & src_mask
        w = (v * dst_mask // src_mask) if scale else (v & dst_mask)
        if msb_first:
            out = (out << dst_w) | w
        else:
            out |= w << (i * dst_w)

    if rem_bits:
        tail_mask = (1 << rem_bits) - 1
        if msb_first:
            out = (out << rem_bits) | (val & tail_mask)
        else:
            out |= ((val >> (n_el * src_w)) & tail_mask) << (n_el * dst_w)

    if msb_first:
        # Left-align so the stream starts at the top bit of the first byte,
        # where an MSB-first reader expects it. Without this the whole stream
        # sits right-aligned and every element reads shifted. The
        # little-endian case needs no padding: the spare high bits are
        # already past the end of the stream.
        out <<= out_len * 8 - out_bits

    return out.to_bytes(out_len, order)


def bit_repack(data: bytes, rng, max_len: int = 65536) -> bytes:
    """Reinterpret a span as k-bit elements and re-emit them at j-bit.

    Every other operator in the bit band transforms a *fixed* window: flip,
    rotate, shift and transpose all leave the element boundary grid where they
    found it. This moves the grid itself, which is the mutation that matters
    for any format carrying sub-byte packed samples -- PNG bit depths 1/2/4,
    BMP's 1/4bpp modes, GIF's LZW code stream, camera-RAW 10/12-bit.

    The source and destination widths are always different: the identity
    width pair is unsampleable rather than checked for afterwards, since a
    repack at the same width is work that looks like work from the outside --
    the failure mode that hid in byte_shuffle until f4835f6. That is a
    narrower guarantee than "the output always differs": a uniform span
    repacks to a uniform span, and when the width change happens to round to
    the same byte length the result coincides with the input. Measured at ~2%
    on an all-zero buffer, 0% on structured input.

    Bit order within the packed stream is drawn per call: PNG, BMP and TIFF
    pack samples MSB-first, while many bit-reader implementations and RAW
    variants pack LSB-first, and a parser is usually only correct for one.

    Values map across widths either by masking (truncate, or zero-extend when
    widening) or by proportional scaling (``v * dst_max // src_max``, which is
    what a real bit-depth conversion does). Masking is more likely to land on
    a boundary value; scaling is more likely to survive a validity check.

    Args:
        data: Input bytes.
        rng: Optional RNG; defaults to the module-level `random`.
        max_len: Maximum output length. Repacking changes length by roughly
            ``dst_w / src_w``, so this is a real constraint rather than a
            formality: 4-bit to 16-bit quadruples the span.

    Returns:
        Bytes with one span repacked, or the input unchanged when no sampled
        span fit inside *max_len*.
    """
    if len(data) < 2:
        return data
    r = rng
    src_w = r.choice(_REPACK_WIDTHS)
    # Draw the destination from the widths that are not the source, so the
    # identity case cannot be sampled at all.
    dst_w = r.choice(tuple(w for w in _REPACK_WIDTHS if w != src_w))
    msb_first = r.randint(0, 1) == 1
    scale = r.randint(0, 1) == 1

    # Widening blows the span up by dst_w/src_w, so a span that fits at 8->10
    # will not fit at 1->16. Sample a few rather than declining on the first
    # miss, which would make the operator quietly rarer on tight max_len.
    for _ in range(_DEGENERATE_RETRIES):
        span_len = min(r.choice(_REPACK_SPANS), len(data))
        span_bits = span_len * 8
        n_el = span_bits // src_w
        if n_el == 0:
            continue
        rem_bits = span_bits - n_el * src_w
        out_bits = n_el * dst_w + rem_bits
        out_len = (out_bits + 7) // 8
        if len(data) - span_len + out_len <= max_len:
            break
    else:
        return data

    start = r.randint(0, len(data) - span_len)
    repacked = _repack_bits(data[start : start + span_len], src_w, dst_w, msb_first, scale)
    result = data[:start] + repacked + data[start + span_len :]
    return bytes(result[:max_len])


# ---------------------------------------------------------------------------
# Radamsa-style number mutation (ported from radamsa/rad/shared.scm mutate-num)
# ---------------------------------------------------------------------------

# Interesting boundary numbers generated from powers of 2 ± 1 (Radamsa).
_RADAMSA_BOUNDARIES: list[int] = []
for _shift in (1, 7, 8, 15, 16, 31, 32):
    _x = 1 << _shift
    _RADAMSA_BOUNDARIES.append(_x - 1)
    _RADAMSA_BOUNDARIES.append(_x)
    _RADAMSA_BOUNDARIES.append(_x + 1)


def radamsa_mutate_num(val: int, rng) -> int:
    """Mutate a numeric value using Radamsa's mutate-num strategy.

    Randomly picks one of several transforms: increment, decrement,
    set to 0/1, replace with an interesting boundary, add/subtract an
    interesting boundary, or random scaling.

    Ported from radamsa/rad/shared.scm ``mutate-num``.
    """
    op = rng.randint(0, 9)
    if op == 0:
        return val + 1
    if op == 1:
        return val - 1
    if op in (2, 3):
        return 0 if op == 2 else 1
    if op in (4, 5, 6):
        return rng.choice(_RADAMSA_BOUNDARIES)
    if op == 7:
        return val + rng.choice(_RADAMSA_BOUNDARIES)
    if op == 8:
        return rng.choice(_RADAMSA_BOUNDARIES) - val
    # op == 9: random scaling
    n = rng.randint(1, 128)
    n = _log2_ceil(n)
    return val + n if rng.randint(0, 1) == 0 else val - n


def _log2_ceil(n: int) -> int:
    """Small helper: return ceil(log2(n)) for small n, clamped to 1+."""
    if n <= 1:
        return 1
    r = 0
    while (1 << r) < n:
        r += 1
    return r


# ---------------------------------------------------------------------------
# Funny Unicode sequences (ported from radamsa/rad/mutations.scm)
# Each entry is a raw byte sequence representing problematic Unicode.
# ---------------------------------------------------------------------------

_FUNNY_UNICODE: list[bytes] = [
    # Override / control characters
    b"\xe2\x80\xae",  # U+202E Right to Left Override
    b"\xe2\x80\xad",  # U+202D Left to Right Override
    b"\xe1\xa0\x8e",  # U+180E Mongolian Vowel Separator
    b"\xe2\x81\xa0",  # U+2060 Word Joiner
    # Reserved / non-characters
    b"\xef\xbb\xbe",  # U+FEFE reserved
    b"\xef\xbf\xbf",  # U+FFFF not a character
    b"\xe0\xbf\xad",  # U+0FED unassigned
    # Illegal surrogates
    b"\xed\xba\xad",  # U+DEAD illegal low surrogate
    b"\xed\xaa\xad",  # U+DAAD illegal high surrogate
    # Private use
    b"\xef\xa3\xbf",  # U+F8FF private use char (Apple)
    b"\xef\xbc\x8f",  # U+FF0F full width solidus
    # Mathematical
    b"\xf0\x9d\x9f\x96",  # U+1D7D6 MATHEMATICAL BOLD DIGIT EIGHT
    # IDNA deviant
    b"\xc3\x9f",  # U+00DF IDNA deviant
    # NFKC expansion bombs (expand dramatically under normalization)
    b"\xef\xb7\xba",  # U+FDFD expands by 11x (UTF-8) / 18x (UTF-16) NFKC
    b"\xce\x90",  # U+0390 expands 3x under NFD
    b"\xe1\xbe\x82",  # U+1F82 expands 4x under NFD
    b"\xef\xac\xac",  # U+FB2C expands 3x under NFC
    b"\xf0\x9d\x85\xa0",  # U+1D160 expands 3x under NFC
    # Out of range
    b"\xf4\x8f\xbf\xbe",  # illegal: beyond U+10FFFF
    # Boundary values
    b"\xef\xbf\xbf",  # U+FFFF
    b"\xf0\x90\x80\x80",  # U+10000
    # BOMs
    b"\xef\xbb\xbf",  # UTF-8 BOM
    b"\xfe\xff",  # UTF-16 BE BOM
    b"\xff\xfe",  # UTF-16 LE BOM
    # Mixed-endian nulls
    b"\x00\x00\xff\xff",  # ASCII null BE
    b"\xff\xff\x00\x00",  # ASCII null LE
    # Various magic bytes from Radamsa / Wikipedia
    b"\x2b\x2f\x76\x38",
    b"\x2b\x2f\x76\x39",
    b"\x2b\x2f\x76\x2b",
    b"\x2b\x2f\x76\x2f",
    b"\xf7\x64\x4c",
    b"\xdd\x73\x66\x73",
    b"\x0e\xfe\xff",
    b"\xfb\xee\x28",
    b"\xfb\xee\x28\xff",
    b"\x84\x31\x95\x33",
    # Whitespace confusables / specials
    b"\xc2\xa0",  # U+00A0 non-breaking space
    b"\xe1\x9a\x80",  # U+1680 Ogham space mark
    b"\xe1\xa0\x8e",  # U+180E Mongolian vowel separator
    b"\xe2\x80\x80",  # U+2000 en quad
    b"\xe2\x80\x8b",  # U+200B zero-width space
    b"\xe2\x80\x8c",  # U+200C zero-width non-joiner
    b"\xe2\x80\x8d",  # U+200D zero-width joiner
    b"\xef\xbb\xbf",  # U+FEFF zero-width no-break space (BOM)
    # Case mapping changes the length: a buffer sized from the input overflows
    b"\xc4\xb0",  # U+0130 lower: 2 -> 3 bytes (i + combining dot)
    b"\xc8\xba",  # U+023A lower: 2 -> 3 bytes
    b"\xc8\xbe",  # U+023E lower: 2 -> 3 bytes
    b"\xc5\x89",  # U+0149 upper: 2 -> 3 bytes
    b"\xc7\xb0",  # U+01F0 upper: 2 -> 3 bytes
    b"\xce\xb0",  # U+03B0 upper: 2 -> 6 bytes
    b"\xd6\x87",  # U+0587 upper: 2 -> 4 bytes
    b"\xef\xac\x81",  # U+FB01 upper: 1 -> 2 code points (FI)
    b"\xef\xac\x83",  # U+FB03 upper: 1 -> 3 code points (FFI)
    b"\xe1\xbe\x80",  # U+1F80 upper: 3 -> 5 bytes
    b"\xe1\xbe\xb3",  # U+1FB3 upper: 3 -> 4 bytes
    # Line breaks and bidi controls that line- and layout-aware code treats specially
    b"\xc2\x85",  # U+0085 NEL, C1 line break
    b"\xe2\x80\xa8",  # U+2028 line separator
    b"\xe2\x80\xa9",  # U+2029 paragraph separator
    b"\xe2\x80\x8e",  # U+200E left-to-right mark
    b"\xe2\x80\x8f",  # U+200F right-to-left mark
    b"\xe2\x81\xa6",  # U+2066 left-to-right isolate
    b"\xe2\x81\xa7",  # U+2067 right-to-left isolate
    b"\xe2\x81\xa8",  # U+2068 first strong isolate
    b"\xe2\x81\xa9",  # U+2069 pop directional isolate
    b"\xd8\x9c",  # U+061C Arabic letter mark
]


# ---------------------------------------------------------------------------
# LEB128 helpers
# ---------------------------------------------------------------------------


def encode_uleb128(value: int) -> bytes:
    """Encode an unsigned integer as ULEB128.

    Args:
        value: Non-negative integer to encode.

    Returns:
        ULEB128 byte sequence.
    """
    if value < 0:
        raise ValueError("ULEB128 encodes unsigned values only")
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def leb128_encode(data: bytes, rng, max_len: int = 65536) -> bytes:
    """Mutate an input by rewriting or inserting a ULEB128-encoded integer.

    Prefers mutating an existing candidate integer in-place: scans for a
    1-5 byte little-endian unsigned integer and rewrites it as ULEB128.
    Falls back to inserting a random small LEB128 value when no candidate
    is found. Returns the input unchanged on empty data or when the
    mutated result would exceed ``max_len``.

    Args:
        data: Input bytes.
        rng: Optional random source.
        max_len: Maximum output length.

    Returns:
        Mutated bytes, or the original bytes if no mutation was applied.
    """
    if not data:
        return data
    r = rng
    result = bytearray(data)

    # Candidate widths in bytes, smallest first.
    widths = [1, 2, 3, 4, 5]
    for width in widths:
        if len(result) < width:
            continue
        idx = r.randint(0, len(result) - width)
        value = int.from_bytes(result[idx : idx + width], "little")
        encoded = encode_uleb128(value)
        if not encoded:
            continue
        new_len = width - 1 + len(encoded)
        if len(result) - new_len + 1 > max_len:
            continue
        result[idx : idx + width - 1] = encoded + b"\x00" * (width - 1 - len(encoded))
        return bytes(result[:max_len])

    # Fallback: insert a random small LEB128 at a random position.
    value = r.randint(0, 255)
    encoded = encode_uleb128(value)
    if len(result) + len(encoded) > max_len:
        return data
    pos = r.randint(0, len(result))
    return result[:pos] + encoded + result[pos:max_len]


def encode_sleb128(value: int) -> bytes:
    """Encode a signed integer as SLEB128.

    Unlike ULEB128, the last byte's sign bit (0x40) determines whether the
    value's sign is already implied by the accumulated bits, so continuation
    depends on both the remaining magnitude *and* the sign of what's left --
    that's the part an unsigned-only mutator can never reach.

    Args:
        value: Integer to encode (may be negative).

    Returns:
        SLEB128 byte sequence.
    """
    out = bytearray()
    more = True
    while more:
        byte = value & 0x7F
        value >>= 7  # arithmetic shift: sign-extends negative values
        if (value == 0 and not (byte & 0x40)) or (value == -1 and (byte & 0x40)):
            more = False
        else:
            byte |= 0x80
        out.append(byte)
    return bytes(out)


def sleb128_encode(data: bytes, rng, max_len: int = 65536) -> bytes:
    """Mutate an input by rewriting or inserting an SLEB128-encoded integer.

    Signed counterpart to :func:`leb128_encode`. Scans for a 1-5 byte
    little-endian two's-complement candidate integer and rewrites it as
    SLEB128, replacing the full candidate width (unlike the unsigned
    sibling, which only overwrites ``width - 1`` bytes and leaves the
    candidate's last byte in place -- a pre-existing quirk, not repeated
    here). Falls back to inserting a random small signed LEB128 value when
    no candidate is found.

    Args:
        data: Input bytes.
        rng: Random source.
        max_len: Maximum output length.

    Returns:
        Mutated bytes, or the original bytes if no mutation was applied.
    """
    if not data:
        return data
    r = rng
    result = bytearray(data)

    widths = [1, 2, 3, 4, 5]
    for width in widths:
        if len(result) < width:
            continue
        idx = r.randint(0, len(result) - width)
        value = int.from_bytes(result[idx : idx + width], "little", signed=True)
        encoded = encode_sleb128(value)
        if not encoded:
            continue
        new_len = len(result) - width + len(encoded)
        if new_len > max_len:
            continue
        result[idx : idx + width] = encoded
        return bytes(result[:max_len])

    # Fallback: insert a random small signed LEB128 value at a random position.
    value = r.randint(-64, 63)
    encoded = encode_sleb128(value)
    if len(result) + len(encoded) > max_len:
        return data
    pos = r.randint(0, len(result))
    return bytes(result[:pos] + encoded + result[pos:])[:max_len]


# ---------------------------------------------------------------------------
# Versifier: text-structure learner/generator (ported from go-fuzz)
# ---------------------------------------------------------------------------


class _VerseNode:
    def Visit(self, f):
        pass

    def Generate(self, v, buf):
        pass


class _WsNode(_VerseNode):
    def __init__(self, samples):
        self._samples = list(dict.fromkeys(samples))  # first-seen order, not hash order

    def Generate(self, v, buf):
        if v._rng.random() != 0 and self._samples:
            buf += v._rng.choice(self._samples)
        else:
            for _ in range(v._rng.randint(0, 3)):
                buf += v._rng.choice([b" ", b"\t"])


class _AlphaNumNode(_VerseNode):
    def __init__(self, samples):
        self._samples = list(dict.fromkeys(samples))  # first-seen order, not hash order

    def Generate(self, v, buf):
        if v._rng.random() != 0 and self._samples:
            buf += v._rng.choice(self._samples)
        else:
            length = [v._rng.randint(0, 3), v._rng.randint(0, 19), v._rng.randint(0, 99)][
                v._rng.randint(0, 2)
            ]
            for _ in range(length):
                kind = v._rng.randint(0, 3)
                if kind == 0:
                    buf += b"_"
                elif kind == 1:
                    buf += bytes([0x30 + v._rng.randint(0, 9)])
                elif kind == 2:
                    buf += bytes([0x61 + v._rng.randint(0, 25)])
                else:
                    buf += bytes([0x41 + v._rng.randint(0, 25)])


class _NumNode(_VerseNode):
    def __init__(self, samples, hex=False):
        self._samples = list(dict.fromkeys(samples))  # first-seen order, not hash order
        self._hex = hex

    def Generate(self, v, buf):
        if v._rng.random() == 0 and self._samples:
            buf += v._rng.choice(self._samples)
            return
        base = [8, 10, 16][v._rng.randint(0, 2)]
        length = [v._rng.randint(0, 3), v._rng.randint(0, 15), v._rng.randint(0, 39)][
            v._rng.randint(0, 2)
        ]
        num = bytearray()
        for _ in range(length):
            if base == 8:
                num += bytes([0x30 + v._rng.randint(0, 7)])
            elif base == 10:
                num += bytes([0x30 + v._rng.randint(0, 9)])
            else:
                kind = v._rng.randint(0, 2)
                if kind == 0:
                    num += bytes([0x30 + v._rng.randint(0, 9)])
                elif kind == 1:
                    num += bytes([0x61 + v._rng.randint(0, 5)])
                else:
                    num += bytes([0x41 + v._rng.randint(0, 5)])
        if base == 8:
            buf += b"0" + num
        elif base == 16:
            buf += b"0x" + num
        else:
            buf += num
        if v._rng.random() == 0:
            buf += b"-"


class _ControlNode(_VerseNode):
    def __init__(self, ch):
        self._ch = bytes([ch])

    def Generate(self, v, buf):
        if v._rng.randint(0, 9) != 0:
            buf += self._ch
        else:
            for _ in range(10):
                b = v._rng.randint(0, 127)
                if 0x30 <= b <= 0x39 or 0x61 <= b <= 0x7A or 0x41 <= b <= 0x5A:
                    continue
                buf += bytes([b])
                break


_BRACKETS = {
    ord("<"): ord(">"),
    ord("["): ord("]"),
    ord("("): ord(")"),
    ord("{"): ord("}"),
    ord("'"): ord("'"),
    ord('"'): ord('"'),
    ord("`"): ord("`"),
}


class _BracketNode(_VerseNode):
    def __init__(self, open_ch, close_ch, inner):
        self._open = bytes([open_ch])
        self._close = bytes([close_ch])
        self._inner = inner

    def Generate(self, v, buf):
        if v._rng.randint(0, 9) != 0:
            buf += self._open
            self._inner.Generate(v, buf)
            buf += self._close
        else:
            brk = [b"<", b"[", b"(", b"{", b"'", b'"', b"`"]
            open_b = v._rng.choice(brk)
            close_b = bytes([_BRACKETS[open_b[0]]])
            if v._rng.randint(0, 4) == 0:
                close_b = bytes([_BRACKETS[v._rng.choice(brk)[0]]])
            buf += open_b
            self._inner.Generate(v, buf)
            buf += close_b


class _KeyValNode(_VerseNode):
    def __init__(self, key, value):
        self._key = key
        self._value = value

    def Generate(self, v, buf):
        self._key.Generate(v, buf)
        buf += bytes([0x3A if v._rng.randint(0, 1) == 0 else 0x3D])
        self._value.Generate(v, buf)


class _ListNode(_VerseNode):
    def __init__(self, delim, blocks):
        self._delim = bytes([delim])
        self._blocks = blocks

    def Generate(self, v, buf):
        blocks = list(self._blocks)
        if v._rng.randint(0, 4) == 0:
            blocks = []
            while v._rng.randint(0, 2) != 0:
                blocks.append(v._rng.choice(self._blocks))
        for i, b in enumerate(blocks):
            if i != 0:
                buf += self._delim
            b.Generate(v, buf)


class _LineNode(_VerseNode):
    def __init__(self, crlf, inner):
        self._crlf = crlf
        self._inner = inner

    def Generate(self, v, buf):
        self._inner.Generate(v, buf)
        if self._crlf:
            buf += b"\r\n"
        else:
            buf += b"\n"


class _BlockNode(_VerseNode):
    def __init__(self, nodes):
        self._nodes = nodes

    def Generate(self, v, buf):
        nodes = list(self._nodes)
        if v._rng.randint(0, 9) == 0:
            while len(nodes) > 0 and v._rng.randint(0, 1) == 0:
                idx = v._rng.randint(0, len(nodes) - 1)
                nodes = nodes[:idx] + nodes[idx + 1 :]
        if v._rng.randint(0, 9) == 0:
            while len(nodes) > 0 and v._rng.randint(0, 1) == 0:
                idx = v._rng.randint(0, len(nodes) - 1)
                nodes = nodes[:idx] + [None] + nodes[idx:]
        if v._rng.randint(0, 9) == 0:
            while len(nodes) > 0 and v._rng.randint(0, 1) == 0:
                idx1 = v._rng.randint(0, len(nodes) - 1)
                idx2 = v._rng.randint(0, len(nodes) - 1)
                nodes[idx1], nodes[idx2] = nodes[idx2], nodes[idx1]
        for n in nodes:
            if n is None:
                continue
            if v._rng.randint(0, 19) == 0:
                continue
            n.Generate(v, buf)


class Verse:
    def __init__(self, rng):
        self._blocks = []
        self._all_nodes = []
        self._rng = rng

    def add_block(self, block):
        self._blocks.append(block)

    def Rhyme(self):
        buf = bytearray()
        if not self._blocks:
            return buf
        block = self._blocks[self._rng.randint(0, len(self._blocks) - 1)]
        block.Generate(self, buf)
        return bytes(buf)


def _is_hex(s):
    if not s:
        return False
    for c in s:
        if 0x30 <= c <= 0x39 or 0x61 <= c <= 0x66 or 0x41 <= c <= 0x46:
            continue
        return False
    return True


def _is_dec(s):
    if not s:
        return False
    for c in s:
        if 0x30 <= c <= 0x39:
            continue
        return False
    return True


# Bytes 0x20-0x7E, deleted by translate() so only non-printables remain.
_PRINTABLE = bytes(range(0x20, 0x7F))


def _is_texty(data: bytes) -> bool:
    """>= 90% printable ASCII; counted in C (was a per-byte Python sum)."""
    printable = len(data) - len(data.translate(None, _PRINTABLE))
    return printable >= len(data) * 9 // 10


# AFL++ check_if_text_buf counts whitespace as text; _PRINTABLE does not.
_TEXTISH = _PRINTABLE + b"\t\n\r"


class InputMode(Enum):
    """Text/binary/mixed, as AFL++ splits its op tables (``input_mode``)."""

    TEXT = "text"  # >= 90% printable, the _is_texty bar
    MIXED = "mixed"  # 50-90%: text framing around binary fields
    BINARY = "binary"  # < 50%, or empty


def input_mode(data: bytes) -> InputMode:
    """Classify *data* by printable share. Example: an HTTP request is TEXT."""
    n = len(data)
    if not n:
        return InputMode.BINARY

    printable = n - len(bytes(data).translate(None, _TEXTISH))
    if printable >= n * 9 // 10:
        return InputMode.TEXT
    return InputMode.MIXED if 2 * printable >= n else InputMode.BINARY


def _build_verse(data, rng):
    # Same bytearray hazard as extract_corpus_literals: _tokenize slices
    # `data`, and downstream those slices land in sets and dict keys, which
    # raises TypeError for bytearray. Callers pass corpus entries directly.
    data = bytes(data)
    if not _is_texty(data):
        return None
    v = Verse(rng)
    nodes = _tokenize(data)
    nodes = _structure(nodes)
    v.add_block(_BlockNode(nodes))
    return v


# _tokenize byte classes / states: 0=control, 1=ws, 2=alpha, 3=num
_TOK_CLASS = bytes(
    2
    if (0x61 <= b <= 0x7A) or (0x41 <= b <= 0x5A) or b == 0x5F
    else 3
    if 0x30 <= b <= 0x39
    else 1
    if b in (0x20, 0x09)
    else 0
    for b in range(256)
)


def _tok_node(state, chunk):
    """Node for a finished run in *state* (1=ws, 2=alpha, 3=num)."""
    if state == 1:
        return _WsNode([chunk])
    if state == 2:
        return _AlphaNumNode([chunk])
    return _NumNode([chunk], hex=False)


def _tokenize(data):
    nodes = []
    i = 0
    state = 0  # 0=control, 1=ws, 2=alpha, 3=num
    start = 0
    while i < len(data):
        b = data[i]
        cls = _TOK_CLASS[b]
        if cls == 0:
            # Control byte: flush the open run, emit the byte itself
            if state:
                nodes.append(_tok_node(state, data[start:i]))
            state = 0
            nodes.append(_ControlNode(b))
        elif state == 2 and cls == 3:
            pass  # digit continues an alpha run
        elif state == 3 and cls == 2:
            state = 2  # letter turns a number run into an alpha run
        elif state != cls:
            if state:
                nodes.append(_tok_node(state, data[start:i]))
            start = i
            state = cls
        i += 1
    # A trailing whitespace run is dropped
    if state in (2, 3):
        nodes.append(_tok_node(state, data[start:]))
    return nodes


def _structure(nodes):
    nodes = _extract_numbers(nodes)
    nodes = _structure_brackets(nodes)
    nodes = _structure_keyvalue(nodes)
    nodes = _structure_lists(nodes)
    nodes = _structure_lines(nodes)
    return nodes


def _alnum_to_num(n):
    """Single-sample alnum that is hex (0x..) or exponent (NeM) -> _NumNode."""
    if not isinstance(n, _AlphaNumNode) or len(n._samples) != 1:
        return None
    v = n._samples[0]
    if len(v) >= 3 and v[0:2] == b"0x" and _is_hex(v[2:]):
        return _NumNode([v], hex=True)
    e = v.find(b"e")
    if e != -1 and _is_dec(v[:e]) and _is_dec(v[e + 1 :]):
        return _NumNode([v], hex=False)
    return None


def _is_neg_sign(nodes, i):
    """'-' before a number, unless it follows an exponent ('1e' '-' '5')."""
    n = nodes[i]
    if not (
        isinstance(n, _ControlNode)
        and n._ch == 45
        and i + 1 < len(nodes)
        and isinstance(nodes[i + 1], _NumNode)
    ):
        return False
    prev = nodes[i - 1] if i > 0 else None
    return (
        not isinstance(prev, _AlphaNumNode)
        or len(prev._samples[0]) <= 1
        or prev._samples[0][-1:] != b"e"
    )


def _extract_numbers(nodes):
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(nodes):
            num = _alnum_to_num(nodes[i])
            if num is not None:
                nodes[i] = num
                changed = True
            elif _is_neg_sign(nodes, i):
                num = nodes[i + 1]
                num._samples = [b"-" + num._samples[0]]
                nodes = nodes[:i] + nodes[i + 1 :]
                changed = True
            i += 1
    return nodes


def _structure_brackets(nodes):
    stk = []
    i = 0
    while i < len(nodes):
        n = nodes[i]
        if isinstance(n, _ControlNode) and n._ch in _BRACKETS:
            stk.append((n._ch, _BRACKETS[n._ch], i))
        elif isinstance(n, _ControlNode):
            close = n._ch
            for si in range(len(stk) - 1, -1, -1):
                if stk[si][1] == close:
                    open_ch, _, pos = stk[si]
                    inner = _BlockNode(nodes[pos + 1 : i])
                    nodes[pos] = _BracketNode(open_ch, stk[si][1], inner)
                    nodes = nodes[: pos + 1] + nodes[i + 1 :]
                    i = pos
                    stk = stk[:si]
                    break
        i += 1
    return nodes


def _structure_keyvalue(nodes):
    delims = {0x3A, 0x3D}
    for n in nodes:
        if isinstance(n, _BracketNode):
            n._inner = _BlockNode(_structure_keyvalue(n._inner._nodes))
    i = 0
    while i < len(nodes):
        n = nodes[i]
        if (
            isinstance(n, _ControlNode)
            and n._ch in delims
            and i > 0
            and i < len(nodes) - 1
            and isinstance(nodes[i - 1], _AlphaNumNode)
            and isinstance(nodes[i + 1], _AlphaNumNode)
        ):
            nodes[i] = _KeyValNode(nodes[i - 1], nodes[i + 1])
            nodes = nodes[: i - 1] + nodes[i:]
            i += 1
            continue
        i += 1
    return nodes


def _note_tokens(node, ch, tokens):
    """Add *node*'s control char (unless delimiter *ch*) or bracket pair."""
    if isinstance(node, _ControlNode) and node._ch != ch:
        tokens.add(node._ch)
    if isinstance(node, _BracketNode):
        tokens.add(node._open[0])
        tokens.add(node._close[0])


def _list_span(nodes, i, ch):
    """Widen (left, right) around delimiter i until both sides hold the same tokens."""
    left = i - 1
    right = i + 1
    left_tokens = set()
    right_tokens = set()
    while True:
        left_done = left < 0
        right_done = right >= len(nodes)
        if left_done and right_done:
            break
        if not left_done:
            _note_tokens(nodes[left], ch, left_tokens)
        if not right_done:
            _note_tokens(nodes[right], ch, right_tokens)
        if left_tokens == right_tokens:
            break
        left -= 1
        right += 1
    return left, right


def _split_blocks(nodes, left, right, ch):
    """Split nodes (left, right) on control char *ch* into _BlockNodes."""
    blocks = []
    j = left + 1
    while j < right:
        k = j
        while k < right and not (isinstance(nodes[k], _ControlNode) and nodes[k]._ch == ch):
            k += 1
        blocks.append(_BlockNode(nodes[j:k]))
        j = k + 1
    return blocks


def _structure_lists(nodes):
    delims = {0x2C, 0x3B}
    for n in nodes:
        if isinstance(n, _BracketNode):
            n._inner = _BlockNode(_structure_lists(n._inner._nodes))
    i = len(nodes) - 1
    while i >= 0:
        n = nodes[i]
        if isinstance(n, _ControlNode) and n._ch in delims:
            left, right = _list_span(nodes, i, n._ch)
            # Simple list: collect elements between matching delimiters
            blocks = _split_blocks(nodes, left, right, n._ch)
            if len(blocks) >= 2:
                nodes = nodes[: left + 1] + [_ListNode(n._ch, blocks)] + nodes[right:]
                i = left + 1
                continue
        i -= 1
    return nodes


def _structure_lines(nodes):
    res = []
    i = 0
    while i < len(nodes):
        if isinstance(nodes[i], _BracketNode):
            nodes[i]._inner = _BlockNode(_structure_lines(nodes[i]._inner._nodes))
            i += 1
            continue
        if isinstance(nodes[i], _ControlNode) and nodes[i]._ch == ord("\n"):
            crlf = (
                i > 0 and isinstance(nodes[i - 1], _ControlNode) and nodes[i - 1]._ch == ord("\r")
            )
            if crlf:
                res.append(_LineNode(True, _BlockNode(nodes[: i - 1])))
                nodes = nodes[i + 1 :]
            else:
                res.append(_LineNode(False, _BlockNode(nodes[:i])))
                nodes = nodes[i + 1 :]
            i = 0
            continue
        i += 1
    if nodes:
        res.extend(nodes)
    return res
