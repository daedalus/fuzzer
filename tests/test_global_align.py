"""Needleman-Wunsch-Gotoh global alignment (core/local_align.py, Mode.GLOBAL).

The numpy DP is checked against an independent scalar Gotoh written here,
and every CIGAR is replayed byte by byte against both inputs.
"""

import re

from fuzzer_tool.core.local_align import (
    GAP_EXTEND,
    GAP_OPEN,
    MATCH,
    MISMATCH,
    Fit,
    Mode,
    align,
    local_align,
)

_NEG = -(1 << 40)
_CIGAR = re.compile(r"(\d+)([MXID])")


def _gap(n: int) -> int:
    return GAP_OPEN + (n - 1) * GAP_EXTEND if n else 0


def _ref_score(a: bytes, b: bytes) -> int:
    """Scalar Gotoh global score: H (any), E (gap in a), F (gap in b)."""
    n, m = len(a), len(b)
    h = [[_NEG] * (m + 1) for _ in range(n + 1)]
    e = [[_NEG] * (m + 1) for _ in range(n + 1)]
    f = [[_NEG] * (m + 1) for _ in range(n + 1)]
    h[0][0] = 0
    for j in range(1, m + 1):
        e[0][j] = h[0][j] = _gap(j)
    for i in range(1, n + 1):
        f[i][0] = h[i][0] = _gap(i)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            e[i][j] = max(h[i][j - 1] + GAP_OPEN, e[i][j - 1] + GAP_EXTEND)
            f[i][j] = max(h[i - 1][j] + GAP_OPEN, f[i - 1][j] + GAP_EXTEND)
            sub = MATCH if a[i - 1] == b[j - 1] else MISMATCH
            h[i][j] = max(h[i - 1][j - 1] + sub, e[i][j], f[i][j])
    return h[n][m]


def _lcg(seed: int, n: int, alphabet: int) -> bytes:
    """Deterministic byte stream (no global RNG in tests)."""
    out = bytearray()
    x = seed
    for _ in range(n):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append((x >> 33) % alphabet)
    return bytes(out)


def _replay(a: bytes, b: bytes, al) -> int:
    """Walk the CIGAR over both inputs; return its recomputed score."""
    assert al.parent_span == (0, len(a)) and al.crash_span == (0, len(b))
    i = j = score = 0
    last = ""
    for count, op in _CIGAR.findall(al.cigar):
        for _ in range(int(count)):
            if op in "MX":
                assert (a[i] == b[j]) == (op == "M")
                score += MATCH if op == "M" else MISMATCH
                i, j = i + 1, j + 1
            else:
                score += GAP_EXTEND if op == last else GAP_OPEN
                i, j = (i + 1, j) if op == "D" else (i, j + 1)
            last = op
    assert (i, j) == (len(a), len(b))
    return score


def _pairs():
    for seed in range(400):
        alphabet = 2 + seed % 3
        yield (
            _lcg(seed, (seed * 7) % 25, alphabet),
            _lcg(seed + 5000, (seed * 11 + 3) % 25, alphabet),
        )


def test_matches_scalar_reference():
    # Control first (Hard Rule 46): the reference agrees with itself.
    for a, b in _pairs():
        assert _ref_score(a, b) == _ref_score(a, b)

    for a, b in _pairs():
        al = align(a, b, Mode.GLOBAL)
        assert al.fit is Fit.EXACT
        assert al.score == _ref_score(a, b)
        assert _replay(a, b, al) == al.score


def test_matches_reference_full_alphabet():
    for seed in range(12):
        a = _lcg(seed, 20 + seed, 256)
        b = a[: seed + 3] + _lcg(seed + 99, 5, 256) + a[seed + 9 :]
        al = align(a, b, Mode.GLOBAL)
        assert al.score == _ref_score(a, b)
        assert _replay(a, b, al) == al.score


def test_empty_sides():
    al = align(b"", b"abc", Mode.GLOBAL)
    assert (al.cigar, al.score) == ("3I", _gap(3))
    al = align(b"abc", b"", Mode.GLOBAL)
    assert (al.cigar, al.score) == ("3D", _gap(3))
    assert al.deletions == (0,)
    al = align(b"", b"", Mode.GLOBAL)
    assert (al.cigar, al.score, al.edits) == ("", 0, ())


def test_identical_no_edits():
    data = _lcg(1, 300, 256)
    al = align(data, data, Mode.GLOBAL)
    assert al.cigar == "300M"
    assert al.edits == () and al.deletions == ()


def test_insertion_keeps_tail_matched():
    parent = _lcg(3, 500, 256)
    crash = parent[:200] + b"\x00" * 8 + parent[200:]
    al = align(parent, crash, Mode.GLOBAL)
    assert al.cigar == "200M8I300M"
    assert al.edits == ((200, 208),)


def test_deletion_reported_as_crash_offset():
    parent = _lcg(4, 500, 256)
    crash = parent[:300] + parent[305:]
    al = align(parent, crash, Mode.GLOBAL)
    assert al.edits == () and al.deletions == (300,)


def test_indel_plus_substitution_in_one_core():
    parent = _lcg(5, 600, 256)
    crash = bytearray(parent[:100] + b"INSERTED" + parent[100:400] + parent[410:])
    crash[250] ^= 0x55
    al = align(parent, bytes(crash), Mode.GLOBAL)
    assert al.fit is Fit.EXACT
    assert al.edits == ((100, 108), (250, 251))
    assert al.deletions == (408,)
    assert _replay(parent, bytes(crash), al) == al.score


def test_global_spans_whole_inputs_local_does_not():
    """Falsifies 'global == local': a trailing parent-only tail is aligned."""
    core = _lcg(6, 200, 256)
    parent = core + b"\x01" * 50
    g = align(parent, core, Mode.GLOBAL)
    assert g.parent_span == (0, len(parent))
    assert g.deletions == (len(core),)
    assert local_align(parent, core).parent_span[1] < len(parent)


def test_over_cap_is_coarse_but_valid():
    a = _lcg(7, 300, 256)
    b = _lcg(8, 280, 256)
    al = align(a, b, Mode.GLOBAL, max_cells=1)
    assert al.fit is Fit.COARSE
    assert _replay(a, b, al) == al.score
    assert al.edits == ((0, len(b)),)


def test_coarse_keeps_matched_affixes():
    a = b"HEAD" + _lcg(9, 100, 256) + b"TAIL"
    b = b"HEAD" + _lcg(10, 90, 256) + b"TAIL"
    al = align(a, b, Mode.GLOBAL, max_cells=1)
    assert al.fit is Fit.COARSE
    assert al.cigar.startswith("4M") and al.cigar.endswith("4M")
    assert _replay(a, b, al) == al.score


def test_degenerate_bytes():
    for fill in (0x00, 0xFF):
        a = bytes([fill]) * 60
        b = bytes([fill]) * 45 + b"\x7f" + bytes([fill]) * 14
        al = align(a, b, Mode.GLOBAL)
        assert al.score == _ref_score(a, b)
        assert _replay(a, b, al) == al.score


def test_equal_length_all_different():
    a, b = b"\x00" * 40, b"\x01" * 40
    al = align(a, b, Mode.GLOBAL)
    assert al.score == _ref_score(a, b)
    assert _replay(a, b, al) == al.score
