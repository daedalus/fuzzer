#!/usr/bin/env python3
"""Count compare sites whose operand series is one affine map of a strided input field.

A loop such as ``if (rec[i].x * K + C == want[i])`` logs one operand per
iteration at one site. If the whole series fits a single ``v = a*x + b``, every
record can be solved from that one execution, with no probes. This measures how
often real targets do that, before any solver is written::

    input  ..x0......x1......x2......x3......      offset o, stride s
    site        v0      v1      v2      v3          a*x_j + b  (mod 2^bits)

    (v1-v0)(x2-x1) == (v2-v1)(x1-x0)                free of a and b

Funnel per input: integer sites -> sites with >= MIN_VALS distinct values ->
minus constant-step series (loop counters fit any ramp) -> fits. ``copy`` fits
(a=1, b=0) are what Redqueen already patches; ``affine`` is the new yield.

Control: the same values shuffled against the same input. Fits there are chance,
so a real count near the shuffled count means no signal.

Bounds: strides 1..MAX_STRIDE, fields of 1/2/4/8 bytes, first MAX_VALS values.
Variable-length records are out of reach. Build the target with trace-cmp in the
library itself, no sanitizer (the .so is loaded with dlopen).

Usage::

    python tools/measure_series_signal.py TARGET.so -d CORPUS [--max-files 60]
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fuzzer_tool.adapters.track_parser import cond_tuples_from_cmplog_text  # noqa: E402
from fuzzer_tool.core.rand_pool import RandPool  # noqa: E402

# Two values fix (a, b); three more are evidence.
MIN_VALS = 5
MAX_VALS = 64
MAX_STRIDE = 64

# Values per cross-ratio window, and windows tried per series.
WINDOW = 4
MAX_WINDOWS = 4

# Records a target may skip between two logged values.
MAX_SKIP = 4

# Candidate offsets checked per (codec, stride); lifts tried when dx are even.
MAX_CANDIDATES = 32
MAX_LIFTS = 16

# Run lengths reported: 5-6 matches are common by chance, 12 are not.
HIT_BINS = (MIN_VALS, 8, 12, 24)

INT_WIDTHS = (1, 2, 4, 8)
EXEC_TIMEOUT_S = 10
SHUFFLE_SEED = 1
STATE_SUFFIXES = (".gz", ".pkl", ".json", ".log")

SiteKey = tuple[int, int, int]  # pc, operand width, side


class Arm(Enum):
    REAL = "real"
    SHUFFLED = "shuffled"


class Codec(NamedTuple):
    """How a field's bytes become an operand."""

    width: int
    order: str
    signed: bool


class SeriesFit(NamedTuple):
    a: int
    b: int
    offset: int
    stride: int
    width: int
    order: str
    signed: bool
    hits: int

    @property
    def is_copy(self) -> bool:
        return self.a == 1 and self.b == 0


class SiteFit(NamedTuple):
    pc: int
    file: str
    arm: Arm
    fit: SeriesFit


@dataclass
class Report:
    files: int = 0
    failed: int = 0
    sites: set[int] = field(default_factory=set)
    long_sites: set[int] = field(default_factory=set)
    varied_sites: set[int] = field(default_factory=set)
    series: list[tuple[int, int]] = field(default_factory=list)  # (pc, values)
    fits: list[SiteFit] = field(default_factory=list)

    def merge(self, other: Report) -> None:
        self.files += other.files
        self.failed += other.failed
        self.sites |= other.sites
        self.long_sites |= other.long_sites
        self.varied_sites |= other.varied_sites
        self.series += other.series
        self.fits += other.fits


# ── field reads ──────────────────────────────────────────────────────


def codecs(op_width: int) -> Iterator[Codec]:
    """Every field layout an operand of *op_width* bytes may be extended from."""
    for width in INT_WIDTHS:
        if width > op_width:
            return
        for order in ("little", "big") if width > 1 else ("little",):
            yield Codec(width, order, False)
            if width < op_width:
                yield Codec(width, order, True)


class Fields:
    """One input read as integers at every offset; words and differences cached."""

    def __init__(self, data: bytes):
        self._bytes = np.frombuffer(data, np.uint8)
        self._words: dict[Codec, np.ndarray] = {}
        self._diffs: dict[tuple[Codec, int], np.ndarray] = {}

    def words(self, codec: Codec) -> np.ndarray:
        got = self._words.get(codec)
        if got is None:
            got = self._words[codec] = self._read(codec)
        return got

    def _read(self, codec: Codec) -> np.ndarray:
        width = codec.width
        n = max(0, len(self._bytes) - width + 1)
        out = np.zeros(n, np.uint64)
        for i in range(width):
            shift = 8 * (i if codec.order == "little" else width - 1 - i)
            out |= self._bytes[i : i + n].astype(np.uint64) << np.uint64(shift)
        if not codec.signed:
            return out

        pad = np.uint64(64 - 8 * width)
        return ((out << pad).astype(np.int64) >> pad.astype(np.int64)).astype(np.uint64)

    def diffs(self, codec: Codec, stride: int) -> np.ndarray:
        """``x[o + stride] - x[o]`` for every offset o, mod 2^64."""
        key = (codec, stride)
        got = self._diffs.get(key)
        if got is None:
            x = self.words(codec)
            got = self._diffs[key] = x[stride:] - x[: max(0, len(x) - stride)]
        return got


# ── fit ──────────────────────────────────────────────────────────────


def _windows(vals: list[int], mask: int) -> list[int]:
    """Starts of up to MAX_WINDOWS value windows that are not constant-step."""
    starts = []
    for q in range(len(vals) - MIN_VALS + 1):
        steps = {(vals[q + i + 1] - vals[q + i]) & mask for i in range(WINDOW - 1)}
        if len(steps) > 1 and 0 not in steps:
            starts.append(q)
    return starts[:: max(1, -(-len(starts) // MAX_WINDOWS))]


def _offsets(fields: Fields, codec: Codec, stride: int, dv: list[int], mask: int) -> np.ndarray:
    """Offsets where WINDOW strided words keep the series' difference ratios."""
    d = fields.diffs(codec, stride)
    n = len(d) - (WINDOW - 2) * stride
    if n <= 0:
        return d[:0]

    m = np.uint64(mask)
    v = np.array(dv, np.uint64)
    # First ratio on every offset, the rest only where it held (~2x faster).
    at = np.flatnonzero(((v[0] * d[stride : stride + n] - v[1] * d[:n]) & m) == 0)
    at = at[(d[at] & m) != 0]
    for i in range(1, WINDOW - 2):
        lo, hi = d[at + i * stride], d[at + (i + 1) * stride]
        at = at[((v[i] * hi - v[i + 1] * lo) & m) == 0]
    return at[:MAX_CANDIDATES]


def _slopes(dx: list[int], dv: list[int], bits: int) -> list[int]:
    """Every ``a`` with ``a*dx == dv`` mod 2^bits, read off the least even dx.

    dx = 2^k * odd fixes a only mod 2^(bits-k); the 2^k lifts are listed.
    """
    lows = [(d & -d).bit_length() - 1 for d in dx if d]
    if not lows:
        return []
    k = min(lows)
    i = next(i for i, d in enumerate(dx) if d and (d & -d).bit_length() - 1 == k)
    if dv[i] & ((1 << k) - 1):
        return []

    mod = 1 << (bits - k)
    base = (dv[i] >> k) * pow(dx[i] >> k, -1, mod) % mod
    n = 1 << k
    # Smallest |a| first, as a signed value: of equal fits the plainest wins.
    half = min(n, MAX_LIFTS) // 2
    lifts = [base + j * mod for j in {*range(n - half, n), *range(half + 1)} if j < n]
    return sorted(lifts, key=lambda a: min(a, (1 << bits) - a))


def _run(col: list[int], vals: list[int], a: int, b: int, mask: int) -> int:
    """Values matched in order from the first record, up to MAX_SKIP skipped between two."""
    j = hits = 0
    for v in vals:
        stop = min(len(col), j + MAX_SKIP + 1)
        while j < stop and (a * col[j] + b) & mask != v:
            j += 1
        if j >= stop:
            break
        j += 1
        hits += 1
    return hits


def _fit_at(col: list[int], vals: list[int], bits: int) -> tuple[int, int, int] | None:
    """Best ``(hits, a, b)`` for one column of words."""
    mask = (1 << bits) - 1
    dx = [(col[i + 1] - col[i]) & mask for i in range(WINDOW - 1)]
    dv = [(vals[i + 1] - vals[i]) & mask for i in range(WINDOW - 1)]
    best = None
    for a in _slopes(dx, dv, bits):
        b = (vals[0] - a * col[0]) & mask
        hits = _run(col, vals, a, b, mask)
        # A run that cycles through few values is no evidence.
        if len(set(vals[:hits])) < MIN_VALS:
            continue
        if a and (best is None or hits > best[0]):
            best = (hits, a, b)
    return best


def fit_series(fields: Fields, vals: list[int], op_width: int) -> SeriesFit | None:
    """The affine map of one strided field matching the longest run of *vals*."""
    bits = 8 * op_width
    mask = (1 << bits) - 1
    vals = vals[:MAX_VALS]
    best: SeriesFit | None = None
    for q in _windows(vals, mask):
        tail = vals[q:]
        dv = [(tail[i + 1] - tail[i]) & mask for i in range(WINDOW - 1)]
        for codec in codecs(op_width):
            words = fields.words(codec)
            for stride in range(1, MAX_STRIDE + 1):
                for o in _offsets(fields, codec, stride, dv, mask).tolist():
                    span = len(tail) * (MAX_SKIP + 1) * stride
                    got = _fit_at(words[o : o + span : stride].tolist(), tail, bits)
                    if got and (best is None or got[0] > best.hits):
                        best = SeriesFit(got[1], got[2], o, stride, *codec, got[0])
        if best and best.hits == len(tail):
            break
    return best


# ── records ──────────────────────────────────────────────────────────


def site_series(conds: Iterable[tuple]) -> dict[SiteKey, list[int]]:
    """(pc, width, side) -> operand values in record order, repeats collapsed."""
    out: dict[SiteKey, list[int]] = defaultdict(list)
    for op_a, op_b, width, _result, pc in conds:
        if pc is None or width not in INT_WIDTHS:
            continue
        for side, op in enumerate((op_a, op_b)):
            vals = out[pc, width, side]
            v = int.from_bytes(op, "little")
            if not vals or vals[-1] != v:
                vals.append(v)
    return out


def scan(data: bytes, conds: Iterable[tuple], name: str) -> Report:
    """Funnel counts and fits of one execution."""
    report = Report(files=1)
    fields = Fields(data)
    rng = RandPool(SHUFFLE_SEED)
    memo: dict[tuple, dict[Arm, SeriesFit | None]] = {}

    for (pc, width, _side), vals in site_series(conds).items():
        report.sites.add(pc)
        if len(set(vals)) < MIN_VALS:
            continue
        report.long_sites.add(pc)
        if not _windows(vals[:MAX_VALS], (1 << 8 * width) - 1):
            continue
        report.varied_sites.add(pc)
        report.series.append((pc, min(len(vals), MAX_VALS)))

        key = (width, *vals[:MAX_VALS])
        if key not in memo:
            memo[key] = _both_arms(fields, vals[:MAX_VALS], width, rng)
        report.fits += [SiteFit(pc, name, arm, fit) for arm, fit in memo[key].items() if fit]
    return report


def _both_arms(
    fields: Fields, vals: list[int], width: int, rng: RandPool
) -> dict[Arm, SeriesFit | None]:
    mixed = list(vals)
    rng.shuffle(mixed)
    return {
        Arm.REAL: fit_series(fields, vals, width),
        Arm.SHUFFLED: fit_series(fields, mixed, width),
    }


# ── target runs ──────────────────────────────────────────────────────


def record(so: Path, out: Path, files: list[Path]) -> None:
    """Run each file through *so* in a forked child; write ``<out>/<i>.cmplog``.

    Runs in a process of its own (``--record``): dlopen brings in the shim's
    constructor and signal handlers, which must not reach the caller or its pool.
    A crashed or timed-out run leaves no log.
    """
    log = out / "run.cmplog"
    # Read by the shim's constructor, so set before dlopen.
    os.environ["_CMPLOG_OUT"] = str(log)
    lib = ctypes.CDLL(str(so))
    (out / "base").write_text(str(_load_base(so)))

    for i, path in enumerate(files):
        pid = os.fork()
        if pid == 0:
            _run_child(lib, path.read_bytes())
        if os.waitpid(pid, 0)[1] == 0:
            shutil.copyfile(log, out / f"{i}.cmplog")


def _run_child(lib: ctypes.CDLL, data: bytes) -> None:
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(EXEC_TIMEOUT_S)
    lib.__cmplog_reset()
    lib.fuzz_shm_run(data, ctypes.c_size_t(len(data)))
    lib.__tracecmp_flush()
    os._exit(0)


def _load_base(so: Path) -> int:
    real = os.path.realpath(so)
    with open("/proc/self/maps") as maps:
        return min(int(ln.split("-")[0], 16) for ln in maps if ln.rstrip().endswith(real))


def _scan_file(path: Path, log: Path, base: int) -> Report:
    """Fit one recorded run; pcs become offsets into the .so."""
    if not log.exists():
        return Report(files=1, failed=1)

    lines = dict.fromkeys(log.read_text(errors="replace").splitlines())
    conds = [
        (a, b, width, result, pc if pc is None else pc - base)
        for a, b, width, result, pc in cond_tuples_from_cmplog_text(lines)
    ]
    return scan(path.read_bytes(), conds, path.name)


def measure(so: Path, files: list[Path], jobs: int) -> Report:
    """Run every file through *so* and merge the per-input reports."""
    report = Report()
    with tempfile.TemporaryDirectory(prefix="series_") as tmp:
        out = Path(tmp)
        cmd = [sys.executable, __file__, str(so.resolve()), "--record", tmp, *map(str, files)]
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        subprocess.run(cmd, check=True, timeout=EXEC_TIMEOUT_S * (len(files) + 1), **quiet)

        base = int((out / "base").read_text())
        logs = [out / f"{i}.cmplog" for i in range(len(files))]
        with ProcessPoolExecutor(jobs) as pool:
            for part in pool.map(_scan_file, files, logs, [base] * len(files)):
                report.merge(part)
    return report


def corpus_files(corpus: Path, limit: int) -> list[Path]:
    """Up to *limit* non-empty inputs, spread evenly over the sorted corpus."""
    files = sorted(
        p
        for p in corpus.rglob("*")
        if p.is_file() and p.suffix not in STATE_SUFFIXES and p.stat().st_size
    )
    if len(files) <= limit:
        return files
    return [files[i * len(files) // limit] for i in range(limit)]


# ── output ───────────────────────────────────────────────────────────


def _symbols(so: Path, pcs: list[int]) -> dict[int, str]:
    """pc -> ``function file:line``; the raw offset if addr2line is missing."""
    if not pcs:
        return {}
    # pc is the return address: step back into the call.
    cmd = ["addr2line", "-f", "-s", "-e", str(so), *(hex(pc - 1) for pc in pcs)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[!] addr2line failed: {exc}", file=sys.stderr)
        return {pc: hex(pc) for pc in pcs}
    return {pc: f"{out[2 * i]} {out[2 * i + 1]}" for i, pc in enumerate(pcs)}


def _kind(fit: SeriesFit) -> str:
    return "copy" if fit.is_copy else "affine"


def tally(report: Report, arm: Arm, kind: str, min_hits: int) -> tuple[int, int]:
    """(series, distinct sites) fitted in *arm* with at least *min_hits* values."""
    pcs = [
        f.pc
        for f in report.fits
        if f.arm is arm and _kind(f.fit) == kind and f.fit.hits >= min_hits
    ]
    return len(pcs), len(set(pcs))


def _print_funnel(report: Report) -> None:
    print(f"inputs                  {report.files} ({report.failed} crashed or timed out)")
    print(f"integer compare sites   {len(report.sites)}")
    print(f"  >= {MIN_VALS} distinct values  {len(report.long_sites)}")
    print(f"  not constant-step     {len(report.varied_sites)}")
    print(f"series tested           {len(report.series)}")
    print(f"\nfits, series/sites by values matched\n{'':<20}", end="")
    print("".join(f"{f'>= {n}':>10}" for n in HIT_BINS))
    long = [[pc for pc, size in report.series if size >= n] for n in HIT_BINS]
    print(f"{'tested':<20}" + "".join(f"{f'{len(p)}/{len(set(p))}':>10}" for p in long))
    for kind in ("copy", "affine"):
        for arm in Arm:
            cells = ["{}/{}".format(*tally(report, arm, kind, n)) for n in HIT_BINS]
            print(f"{kind:<8}{arm.value:<12}" + "".join(f"{c:>10}" for c in cells))


def _print_sites(so: Path, report: Report, min_hits: int) -> None:
    """One line per site with a real fit of >= *min_hits*: series, chance count, best fit."""
    real: dict[int, list[SiteFit]] = defaultdict(list)
    for f in report.fits:
        if f.arm is Arm.REAL and f.fit.hits >= min_hits:
            real[f.pc].append(f)
    chance = Counter(f.pc for f in report.fits if f.arm is Arm.SHUFFLED and f.fit.hits >= min_hits)
    names = _symbols(so, list(real))

    print(f"\n{'real':>5} {'shuf':>5} {'hits':>5}  best fit")
    for pc, fits in sorted(real.items(), key=lambda kv: -len(kv[1])):
        best = max(fits, key=lambda f: f.fit.hits)
        x = best.fit
        layout = f"u{8 * x.width}{x.order[0]}e{' signed' if x.signed else ''}"
        print(
            f"{len(fits):>5} {chance[pc]:>5} {x.hits:>5}  {_kind(x)} a={x.a:#x} b={x.b:#x} "
            f"{layout} @{x.offset}+{x.stride}j  {names[pc]}  [{best.file}]"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("target", type=Path, help=".so with fuzz_shm_run and the cmplog shim")
    ap.add_argument("-d", "--corpus", type=Path, help="input directory")
    ap.add_argument("--max-files", type=int, default=60)
    ap.add_argument("--min-hits", type=int, default=8, help="shortest run listed per site")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--record", type=Path, nargs="+", metavar="PATH", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.record:
        record(args.target, args.record[0], args.record[1:])
        return 0

    if args.corpus is None:
        ap.error("-d/--corpus is required")
    files = corpus_files(args.corpus, args.max_files)
    if not files:
        print(f"[!] no inputs in {args.corpus}", file=sys.stderr)
        return 1

    report = measure(args.target, files, args.jobs)
    if not report.sites:
        print(
            f"[!] no integer compares logged: is {args.target.name} built with trace-cmp?",
            file=sys.stderr,
        )
        return 1

    print(f"target: {args.target.name}")
    _print_funnel(report)
    _print_sites(args.target, report, args.min_hits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
