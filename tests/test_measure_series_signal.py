"""``tools/measure_series_signal.py``: series fit, funnel counts, real shim records."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fuzzer_tool.core.rand_pool import RandPool
from tests.conftest import requires_clang

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "measure_series_signal.py"
_SPEC = importlib.util.spec_from_file_location("measure_series_signal", _TOOL)
mss = importlib.util.module_from_spec(_SPEC)
# Dataclasses and worker pickling look the module up by name.
sys.modules[_SPEC.name] = mss
_SPEC.loader.exec_module(mss)

_SHIM = _ROOT / "src/fuzzer_tool/adapters/afl_shim.c"

STRIDE = 12
FIELD = 4
RECORDS = 16
MUL = 0x01000193
ADD = 0x1234567


def _table(xs: list[int], width: int, order: str) -> bytes:
    """Records of STRIDE filler bytes with x at FIELD."""
    rng = RandPool(5)
    out = bytearray(rng.randbytes(STRIDE * len(xs)))
    for i, x in enumerate(xs):
        at = i * STRIDE + FIELD
        out[at : at + width] = x.to_bytes(width, order)
    return bytes(out)


def _xs(width: int, n: int = RECORDS, seed: int = 3) -> list[int]:
    rng = RandPool(seed)
    return [int.from_bytes(rng.randbytes(width), "little") for _ in range(n)]


def _fit(data: bytes, vals: list[int], width: int = 4):
    return mss.fit_series(mss.Fields(data), vals, width)


@pytest.mark.parametrize("order", ["little", "big"])
@pytest.mark.parametrize("width", [2, 4])
def test_fit_recovers_map(width, order):
    xs = _xs(width)
    fit = _fit(_table(xs, width, order), [(MUL * x + ADD) & 0xFFFFFFFF for x in xs])

    assert (fit.offset, fit.stride, fit.width) == (FIELD, STRIDE, width)
    assert (fit.a, fit.b, fit.hits) == (MUL, ADD, RECORDS)
    assert not fit.is_copy


def test_fit_even_differences():
    # Every dx even: a is only known mod 2^31, both lifts give the same v.
    xs = [2 * (x >> 1) for x in _xs(4)]
    vals = [(MUL * x + ADD) & 0xFFFFFFFF for x in xs]
    fit = _fit(_table(xs, 4, "little"), vals)

    assert [(fit.a * x + fit.b) & 0xFFFFFFFF for x in xs] == vals


def test_fit_prefers_small_slope():
    # Same even differences, v = 4096 - x: -1, not its lift 2^31 - 1.
    xs = [2 * (x >> 1) for x in _xs(2)]
    fit = _fit(_table(xs, 2, "big"), [(4096 - x) & 0xFFFFFFFF for x in xs])

    assert (fit.a, fit.b) == (0xFFFFFFFF, 4096)


def test_fit_skipped_records():
    xs = _xs(4)
    vals = [(MUL * x + ADD) & 0xFFFFFFFF for i, x in enumerate(xs) if i not in (7, 11)]

    assert _fit(_table(xs, 4, "little"), vals).hits == len(vals)


def test_fit_signed_field():
    xs = [0xFFFE, 5, 0x8001, 77, 0xFF00, 1234, 9]
    vals = [(x - 0x10000 if x >> 15 else x) & 0xFFFFFFFF for x in xs]
    fit = _fit(_table(xs, 2, "big"), vals)

    assert fit.is_copy
    assert fit.hits == len(xs)


def test_loop_counter_rejected():
    # Falsification: i = 0..15 fits any ramp in the input.
    assert _fit(bytes(range(200)), list(range(16))) is None


def test_foreign_series_rejected():
    # Adversarial: right shape, x * x is not affine.
    xs = _xs(4)

    assert _fit(_table(xs, 4, "little"), [x * x & 0xFFFFFFFF for x in xs]) is None


@pytest.mark.parametrize("data", [b"", b"\0", bytes(64)])
def test_degenerate_inputs(data):
    assert _fit(data, [5, 9, 1, 30, 2, 8]) is None


def test_short_series_rejected():
    xs = _xs(4, n=mss.MIN_VALS - 1)

    assert _fit(_table(xs, 4, "little"), xs) is None


def test_series_split_by_site_and_side():
    conds = [
        (b"\x05\0\0\0", b"\x09\0\0\0", 4, -1, 0x10),
        (b"\x05\0\0\0", b"\x08\0\0\0", 4, -1, 0x10),
        (b"\x07\0\0\0", b"\x08\0\0\0", 4, -1, 0x20),
        (b"abcd", b"efgh", 4, -1, None),
    ]

    got = mss.site_series(conds)

    # Consecutive repeats collapse; records without a PC are not trace-cmp.
    assert got[0x10, 4, 0] == [5]
    assert got[0x10, 4, 1] == [9, 8]
    assert got[0x20, 4, 0] == [7]
    assert None not in {pc for pc, _w, _s in got}


_TARGET_C = """
#include <stddef.h>
#include <stdint.h>
#include <string.h>
volatile int hit;
static uint32_t want[16];
int fuzz_shm_run(const unsigned char *b, size_t n) {
    #pragma clang loop unroll(disable) vectorize(disable)
    for (size_t i = 0; i < 16; i++) want[i] = (uint32_t)(i * i * 7919 + 3);
    #pragma clang loop unroll(disable) vectorize(disable)
    for (size_t i = 0; i < 16 && i * 12 + 12 <= n; i++) {
        uint32_t x;
        memcpy(&x, b + i * 12 + 4, 4);
        if (x * 0x01000193u + 0x1234567u == want[i]) hit++;
    }
    return 0;
}
"""


@requires_clang
def test_planted_gate_found_control_silent(tmp_path):
    """Positive control on real shim records; the shuffled control stays at 0."""
    src, so = tmp_path / "t.c", tmp_path / "t.so"
    src.write_text(_TARGET_C)
    cmd = ["clang", "-O2", "-shared", "-fPIC", "-D__AFL_CMPLOG=1", "-Wl,-Bsymbolic"]
    cmd += ["-fsanitize-coverage=trace-pc-guard,trace-cmp", "-include", str(_SHIM)]
    built = subprocess.run([*cmd, "-o", str(so), str(src), "-ldl"], capture_output=True, text=True)
    if built.returncode != 0:
        pytest.skip(f"target did not build: {built.stderr[-300:]}")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a").write_bytes(_table(_xs(4), 4, "little"))

    report = mss.measure(so, [corpus / "a"], jobs=1)

    assert report.failed == 0
    planted = [f for f in report.fits if f.arm is mss.Arm.REAL and not f.fit.is_copy]
    assert {(f.fit.a, f.fit.b, f.fit.hits) for f in planted} == {(MUL, ADD, RECORDS)}
    assert not [f for f in report.fits if f.arm is mss.Arm.SHUFFLED]
    shutil.rmtree(corpus)


def test_counts_by_run_length():
    fits = [
        mss.SiteFit(pc, "f", arm, mss.SeriesFit(3, 1, 0, 1, 1, "little", False, hits))
        for pc, arm, hits in [
            (1, mss.Arm.REAL, 5),
            (1, mss.Arm.REAL, 20),
            (2, mss.Arm.REAL, 9),
            (2, mss.Arm.SHUFFLED, 6),
        ]
    ]
    report = mss.Report(files=1, fits=fits)

    assert mss.tally(report, mss.Arm.REAL, "affine", 5) == (3, 2)
    assert mss.tally(report, mss.Arm.REAL, "affine", 8) == (2, 2)
    assert mss.tally(report, mss.Arm.SHUFFLED, "affine", 8) == (0, 0)
    assert mss.tally(report, mss.Arm.REAL, "copy", 5) == (0, 0)


def test_scan_counts_series_lengths():
    # Two sites: one long enough to test, one too short.
    xs = _xs(4, n=9)
    conds = [(x.to_bytes(4, "little"), bytes(4), 4, 1, 0x10) for x in xs]
    conds += [(x.to_bytes(4, "little"), bytes(4), 4, 1, 0x20) for x in xs[:3]]

    report = mss.scan(_table(xs, 4, "little"), conds, "f")

    assert report.sites == {0x10, 0x20}
    assert report.series == [(0x10, 9)]


def test_corpus_files_skip_state(tmp_path):
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds" / "a").write_bytes(b"x")
    (tmp_path / "seeds" / "empty").write_bytes(b"")
    (tmp_path / "state.pkl.gz").write_bytes(b"x")

    assert mss.corpus_files(tmp_path, 10) == [tmp_path / "seeds" / "a"]


def test_target_without_records_fails(tmp_path, monkeypatch, capsys):
    # A build without trace-cmp must not read as "no signal".
    (tmp_path / "a").write_bytes(b"x")
    monkeypatch.setattr(mss, "measure", lambda *_: mss.Report(files=1))
    monkeypatch.setattr(mss.sys, "argv", ["tool", "t.so", "-d", str(tmp_path)])

    assert mss.main() == 1
    assert "trace-cmp" in capsys.readouterr().err
