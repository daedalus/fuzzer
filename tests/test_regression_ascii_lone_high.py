"""ASCII-validator ports from modulovalue.com/blog/vectorizing-ascii-decoding.

**1. ``utf8_widen`` candidate scan.** The operator listed ASCII positions with
a per-byte Python comprehension (2.8 ms at 64 KiB). ``bytes.isascii()`` is the
article's SWAR step in C, and numpy covers the mixed case. The change is only
legitimate if it is *draw-exact*: same RNG consumption, same output. The
original comprehension is kept below as the oracle, with a sensitivity control
(Hard Rule 46) that must FAIL.

**2. ``ascii_lone_high`` (new operator).** A SIMD ASCII validator has a scalar
head up to alignment, an unrolled block body and a scalar tail. Bugs sit where
a single non-ASCII byte lands relative to those regions. The load-bearing
falsification test is ``test_exactly_one_high_byte``: if the construction ever
writes zero or two high bytes, it is not a lone-high-byte probe.

**3. ``targets/ascii_validate_diff.c``.** Scalar oracle vs SWAR and 16-byte
vector validators at a fuzzed pointer offset. ``-DASCII_BUG=n`` plants a bug in
the head, body or tail path; the control (unmodified build passes ``exh``)
runs before any planted bug is allowed to prove the comparison can fail.

Determinism (Hard Rule 39): enumerated seeds, ``ScriptedRng`` for exact output.
"""

import shutil
import signal
import subprocess
from pathlib import Path

import pytest

import fuzzer_tool.core.mutations.structured as S
from fuzzer_tool.core.operator_categories import OPERATOR_CATEGORIES
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine

from .support.scripted_rng import ScriptedRng

HIGH = 0x80
SEEDS = (1, 2, 3, 7, 42, 99)
SIZES = (1, 2, 63, 255, 256, 257, 1000, 4096)


class _MockFuzzer:
    def __init__(self):
        self.dictionary = []
        self.markov_trained = False
        self.mc = None
        self.mc_cem = False
        self.grammar = None
        self._cmplog = None
        self.enable_regex_bomb = False
        self.enable_x86_mutator = False
        self.enable_arm_mutator = False
        self.seed_meta = {}
        self.corpus = []
        self.max_len = 1 << 20


def _dispatch(rng):
    fuzzer = _MockFuzzer()
    fuzzer._rng = rng
    return REGISTRY.dispatch(OperatorEngine(fuzzer))


def _high_count(data: bytes) -> int:
    return len(data) - len(data.translate(None, bytes(range(HIGH, 256))))


# ── utf8_widen ────────────────────────────────────────────────────────────


def _widen_oracle(buf: bytearray, rng, shift: int = 0) -> bytearray:
    """Original body: per-byte comprehension. ``shift`` is the control."""
    out = bytearray(buf)
    candidates = [i + shift for i, b in enumerate(out) if b < 0x80]
    if not candidates:
        return out
    idx = rng.choice(candidates)
    if idx >= len(out):
        return out
    b = out[idx]
    out[idx : idx + 1] = bytes([0xC0 | (b >> 6), 0x80 | (b & 0x3F)])
    return out


def _content(kind: str, n: int, seed: int) -> bytearray:
    raw = RandPool(seed=seed ^ 0x5EED).randbytes(n)
    if kind == "ascii":
        return bytearray(b & 0x7F for b in raw)
    if kind == "high":
        return bytearray(b | 0x80 for b in raw)
    return bytearray(raw)


class TestWidenDrawExact:
    @pytest.mark.parametrize("kind", ("ascii", "high", "mixed"))
    def test_matches_original(self, kind):
        for n in SIZES:
            for seed in SEEDS:
                buf = _content(kind, n, seed)
                want = _widen_oracle(buf, RandPool(seed=seed))
                # The handler mutates in place and returns None.
                work = bytearray(buf)
                _dispatch(RandPool(seed=seed))["utf8_widen"](work, 0, bytes(buf))
                assert work == want, (kind, n, seed)

    def test_control_oracle_can_fail(self):
        """Hard Rule 46: a shifted oracle must disagree somewhere."""
        diffs = 0
        for seed in SEEDS:
            buf = _content("ascii", 1000, seed)
            work = bytearray(buf)
            _dispatch(RandPool(seed=seed))["utf8_widen"](work, 0, bytes(buf))
            diffs += work != _widen_oracle(buf, RandPool(seed=seed), shift=1)
        assert diffs == len(SEEDS)

    def test_scripted_index_picks_nth_ascii_byte(self):
        buf = bytearray(b"\xff\x41\xff\x42")
        _dispatch(ScriptedRng(choice_idxs=[1]))["utf8_widen"](buf, 0, bytes(buf))
        # Second ASCII candidate is index 3 (0x42): 0xC1 0x82.
        assert buf == bytearray(b"\xff\x41\xff\xc1\x82")

    def test_all_high_declines(self):
        buf = bytearray(b"\x80\xff" * 300)
        before = bytes(buf)
        _dispatch(RandPool(seed=1))["utf8_widen"](buf, 0, before)
        assert bytes(buf) == before

    def test_empty_declines(self):
        buf = bytearray()
        _dispatch(RandPool(seed=1))["utf8_widen"](buf, 0, b"")
        assert buf == bytearray()


# ── ascii_lone_high ───────────────────────────────────────────────────────


class TestLoneHighRegistration:
    def test_registered_in_regularity_band(self):
        assert "ascii_lone_high" in REGISTRY.names()
        assert REGISTRY.category_of("ascii_lone_high") == "regularity"
        assert "ascii_lone_high" in OPERATOR_CATEGORIES["regularity"]

    def test_handler_preserves_length(self):
        data = bytes(range(256)) * 4
        out = _dispatch(RandPool(seed=3))["ascii_lone_high"](bytearray(data), 0, data)
        assert out is not None
        assert len(out) == len(data)

    def test_bytes_cover_cp1252_holes(self):
        """The five bytes Microsoft's cp1252 leaves unassigned must be reachable."""
        assert {0x81, 0x8D, 0x8F, 0x90, 0x9D} <= set(S._ALH_BYTES)
        assert {0x80, 0xFF} <= set(S._ALH_BYTES)


class TestLoneHighExact:
    """Draw order: site, block, position draw(s), byte."""

    def test_head_site(self):
        # site 0 = head; block idx 1 = 32; randint -> 5; byte idx 0 = 0x80.
        rng = ScriptedRng(choice_idxs=[0, 1, 0], randints=[5])
        out = S.ascii_lone_high(b"A" * 100, rng)
        assert out == b"A" * 5 + b"\x80" + b"A" * 94

    def test_tail_site(self):
        # site 2 = tail; block idx 0 = 16; randint -> 0 = last byte.
        rng = ScriptedRng(choice_idxs=[2, 0, 0], randints=[0])
        out = S.ascii_lone_high(b"A" * 100, rng)
        assert out == b"A" * 99 + b"\x80"

    def test_edge_site(self):
        # site 1 = edge; block idx 0 = 16; k=2; delta idx 0 = -1 -> 31.
        rng = ScriptedRng(choice_idxs=[1, 0, 0, 0], randints=[2])
        out = S.ascii_lone_high(b"A" * 100, rng)
        assert out[31] == 0x80
        assert _high_count(out) == 1

    def test_masks_existing_high_bytes(self):
        rng = ScriptedRng(choice_idxs=[0, 0, 0], randints=[0])
        out = S.ascii_lone_high(b"\xff" * 40, rng)
        assert out == b"\x80" + b"\x7f" * 39


class TestLoneHighProperties:
    def test_exactly_one_high_byte(self):
        """Falsification: never zero, never two."""
        for n in SIZES:
            for seed in SEEDS:
                data = bytes(_content("mixed", n, seed))
                out = S.ascii_lone_high(data, RandPool(seed=seed))
                assert len(out) == n
                assert _high_count(out) == 1, (n, seed)

    def test_planted_byte_is_from_the_set(self):
        for seed in SEEDS:
            out = S.ascii_lone_high(b"A" * 512, RandPool(seed=seed))
            (pos,) = [i for i, b in enumerate(out) if b >= HIGH]
            assert out[pos] in S._ALH_BYTES

    def test_position_lands_on_a_claimed_site(self):
        """Head < block, tail within block of the end, edge within 1 of a multiple."""
        n = 4096
        blocks = S._ALH_BLOCKS
        for seed in range(64):
            out = S.ascii_lone_high(b"A" * n, RandPool(seed=seed))
            (pos,) = [i for i, b in enumerate(out) if b >= HIGH]
            head = pos < max(blocks)
            tail = n - 1 - pos < max(blocks)
            edge = any(pos % blk in (blk - 1, 0, 1) for blk in blocks)
            assert head or tail or edge, (seed, pos)

    def test_every_site_is_reached(self):
        n = 4096
        seen = set()
        for seed in range(200):
            out = S.ascii_lone_high(b"A" * n, RandPool(seed=seed))
            (pos,) = [i for i, b in enumerate(out) if b >= HIGH]
            seen.add("head" if pos < 16 else "tail" if n - 1 - pos < 16 else "mid")
        assert seen == {"head", "tail", "mid"}


class TestLoneHighAdversarial:
    def test_empty_returned_unchanged(self):
        assert S.ascii_lone_high(b"", RandPool(seed=1)) == b""

    @pytest.mark.parametrize("n", (1, 2, 15, 16, 17))
    def test_tiny_inputs_stay_in_bounds(self, n):
        for seed in SEEDS:
            out = S.ascii_lone_high(b"\xff" * n, RandPool(seed=seed))
            assert len(out) == n
            assert _high_count(out) == 1

    def test_all_high_input_is_masked(self):
        out = S.ascii_lone_high(b"\xff" * 1000, RandPool(seed=5))
        assert _high_count(out) == 1


# ── ascii_validate_diff target ────────────────────────────────────────────

_SRC = Path(__file__).resolve().parents[1] / "targets" / "ascii_validate_diff.c"
_CC = shutil.which("clang") or shutil.which("gcc")
_NEEDS_CC = pytest.mark.skipif(not _CC, reason="needs a C compiler")
_OFFSETS = 64


def _build(out: Path, *extra: str) -> Path:
    cmd = [_CC, "-O1", "-g", *extra, "-o", str(out), str(_SRC)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"build failed: {r.stderr[:800]}")
    return out


def _run(exe: Path, *args: str, data: bytes | None = None):
    return subprocess.run([str(exe), *args], input=data, capture_output=True, timeout=120)


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("avd") / "good")


def _bad(tmp_path_factory, bug: int) -> Path:
    return _build(tmp_path_factory.mktemp(f"avd{bug}") / "bad", f"-DASCII_BUG={bug}")


def _case(offset: int, size: int, pos: int | None, val: int = HIGH) -> bytes:
    body = bytearray(b"A" * size)
    if pos is not None:
        body[pos] = val
    return bytes([offset]) + bytes(body)


@_NEEDS_CC
class TestAsciiValidateTarget:
    def test_control_exh_passes(self, good):
        """Hard Rule 46: the unmodified build agrees with the oracle everywhere."""
        r = _run(good, "exh")
        assert r.returncode == 0, r.stdout[-400:]

    def test_fuzz_entry_accepts_clean_and_lone_high(self, good):
        assert _run(good, data=_case(3, 300, None)).returncode == 0
        assert _run(good, data=_case(3, 300, 299)).returncode == 0

    def test_empty_input_is_clean(self, good):
        assert _run(good, data=b"").returncode == 0

    @pytest.mark.parametrize("bug", (1, 2, 3))
    def test_planted_bug_is_caught_by_exh(self, tmp_path_factory, bug):
        r = _run(_bad(tmp_path_factory, bug), "exh")
        assert r.returncode == 1, r.stdout[-400:]
        assert b"FAIL" in r.stdout

    def test_head_bug_needs_a_head_byte(self, tmp_path_factory):
        exe = _bad(tmp_path_factory, 1)
        # Misaligned start, high byte inside the head.
        r = _run(exe, data=_case(1, 300, 2))
        assert r.returncode == -signal.SIGABRT
        # Same bug, high byte far from the head: not triggered.
        assert _run(exe, data=_case(0, 300, 200)).returncode == 0

    def test_tail_bug_needs_a_tail_byte(self, tmp_path_factory):
        exe = _bad(tmp_path_factory, 3)
        assert _run(exe, data=_case(0, 300, 299)).returncode == -signal.SIGABRT
        assert _run(exe, data=_case(0, 300, 0)).returncode == 0
