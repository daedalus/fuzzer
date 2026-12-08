"""Anchored global alignment and the homology map (core/align_chain.py)."""

import re

from fuzzer_tool.core.align_chain import Homology, align_global
from fuzzer_tool.core.local_align import GAP_EXTEND, GAP_OPEN, MATCH, MISMATCH, Fit, Mode, align

_CIGAR = re.compile(r"(\d+)([MXID])")


def _lcg(seed: int, n: int, alphabet: int = 256) -> bytes:
    out = bytearray()
    x = seed
    for _ in range(n):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append((x >> 33) % alphabet)
    return bytes(out)


def _replay(a: bytes, b: bytes, al) -> int:
    assert al.parent_span == (0, len(a)) and al.crash_span == (0, len(b))
    i = j = score = 0
    last = ""
    for count, op in _CIGAR.findall(al.cigar):
        n = int(count)
        if op in "MX":
            assert all((a[i + k] == b[j + k]) == (op == "M") for k in range(n))
            score += n * (MATCH if op == "M" else MISMATCH)
            i, j = i + n, j + n
        else:
            score += GAP_OPEN + (n - 1) * GAP_EXTEND
            i, j = (i + n, j) if op == "D" else (i, j + n)
        last = op
    assert (i, j) == (len(a), len(b))
    assert last != "" or not (a or b)
    return score


class _Seq:
    """Scripted rng: each randint pops the next value and checks its range."""

    def __init__(self, *vals: int):
        self.vals = list(vals)

    def randint(self, lo: int, hi: int) -> int:
        v = self.vals.pop(0)
        assert lo <= v <= hi
        return v


# ── align_global ───────────────────────────────────────────────────────────


def test_small_inputs_equal_direct_dp():
    a = _lcg(1, 300)
    b = a[:100] + b"INS" + a[100:250] + a[260:]
    direct = align(a, b, Mode.GLOBAL)
    assert align_global(a, b).cigar == direct.cigar
    assert align_global(a, b).fit is Fit.EXACT


def test_anchored_large_indels():
    a = _lcg(2, 40_000)
    ins = _lcg(3, 30)
    b = a[:10_000] + ins + a[10_000:25_000] + a[25_100:]
    al = align_global(a, b, max_cells=1 << 16)
    assert al.fit is Fit.ANCHORED
    assert al.edits == ((10_000, 10_030),)
    assert al.deletions == (25_030,)
    assert _replay(a, b, al) == al.score


def test_anchored_with_substitutions_between_anchors():
    a = _lcg(4, 30_000)
    b = bytearray(a[:5_000] + _lcg(5, 12) + a[5_000:])
    for pos in (9_000, 9_001, 20_000):
        b[pos] ^= 0xA5
    al = align_global(a, bytes(b), max_cells=1 << 16)
    assert al.fit is Fit.ANCHORED
    assert _replay(a, bytes(b), al) == al.score
    # Flips are at offsets of b (after the insert).
    assert al.edits == ((5_000, 5_012), (9_000, 9_002), (20_000, 20_001))


def test_repeats_have_no_unique_anchor():
    """Adversarial: periodic data has no unique k-mer; must stay bounded and valid."""
    a = b"P" + b"AB" * 20_000 + b"Q"
    b = b"R" + b"AB" * 20_001 + b"S"
    al = align_global(a, b, max_cells=1 << 16)
    assert al.fit is Fit.COARSE
    assert _replay(a, b, al) == al.score


def test_unrelated_large_is_valid_and_bounded():
    a, b = _lcg(6, 20_000), _lcg(7, 20_000)
    al = align_global(a, b, max_cells=1 << 16)
    assert al.fit is Fit.COARSE
    assert _replay(a, b, al) == al.score


def test_swapped_blocks_not_colinear():
    x, y = _lcg(8, 5_000), _lcg(9, 5_000)
    al = align_global(x + y, y + x, max_cells=1 << 16)
    assert _replay(x + y, y + x, al) == al.score
    assert al.cigar.count("M") >= 1


def test_shorter_than_anchor_width():
    for a, b in ((b"", b""), (b"abc", b"abd"), (b"x", b"")):
        assert _replay(a, b, align_global(a, b)) == align(a, b, Mode.GLOBAL).score


# ── Homology ───────────────────────────────────────────────────────────────

_P, _Q, _R, _R2, _INS = (_lcg(s, n) for s, n in ((11, 64), (12, 48), (13, 40), (14, 40), (15, 16)))


def _hom() -> Homology:
    return Homology.of(align_global(_P + _Q + _R, _P + _INS + _Q + _R2))


def test_runs_and_shift():
    hom = _hom()
    assert hom.runs == ((0, 0, 64), (64, 80, 48))
    assert hom.to_b(10) == 10
    assert hom.to_b(70) == 86  # shifted by the 16-byte insert
    assert hom.to_b(64) == 80  # run boundary
    assert hom.to_b(112) == 128


def test_unmapped_positions():
    hom = _hom()
    assert hom.to_b(113) is None  # parent tail has no counterpart
    assert hom.to_b(-1) is None


def test_short_runs_dropped():
    a = b"abcd" + _lcg(16, 30) + b"wxyz"
    b = b"abcd" + _lcg(17, 30) + b"wxyz"
    assert Homology.of(align_global(a, b), min_run=5).runs == ()
    assert Homology.of(align_global(a, b), min_run=4).runs != ()


def test_pick_is_adjacent_to_a_match():
    """Every sampled cut sits next to an aligned equal byte pair."""
    a = _P + _Q + _R
    b = _P + _INS + _Q + _R2
    hom = _hom()
    total = sum(n + 1 for _, _, n in hom.runs)
    for r in range(total):
        i, j = hom.pick(_Seq(r))
        assert (i > 0 and j > 0 and a[i - 1] == b[j - 1]) or (
            i < len(a) and j < len(b) and a[i] == b[j]
        )


def test_pick_scripted_draw():
    hom = _hom()
    assert hom.pick(_Seq(0)) == (0, 0)
    assert hom.pick(_Seq(64)) == (64, 64)
    assert hom.pick(_Seq(65)) == (64, 80)
    assert hom.pick(_Seq(70)) == (69, 85)


def test_pick_empty_homology():
    hom = Homology.of(align_global(_lcg(18, 200), _lcg(19, 200)))
    assert hom.runs == ()
    assert hom.pick(_Seq()) is None
