"""SAND (Kong et al., ICSE '25): fuzz a plain build, sanitize only new patterns.

A sanitizer run costs 2-50x a plain one, and most inputs repeat a set of
edges already seen. The plain build runs every input; the sanitizer build
runs only inputs whose edge set (hit counts dropped) is new::

    plain exec ─┬─ clean ── edge ids seen? ──yes──> done
                │                └─no──┐
                └─ crash ── due? ──yes─┴─> sanitizer build ── new site? ──> crashes/

One plain crash (edge set + exit code) can hide several sanitizer bugs, so its
first repeats run too, then every power of two.

Each sanitizer build has its own forkservers and no link to the coverage map.
A bug on a clean run whose edge set was already seen is missed.
"""

import logging
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from enum import Enum

import numpy as np

from fuzzer_tool.adapters.forkserver import ForkserverRunner, mode_env
from fuzzer_tool.adapters.memfd_input import MemfdInput
from fuzzer_tool.adapters.process import RSS_LIMIT_ENV
from fuzzer_tool.adapters.sanitizer_env import (
    _MSAN_DEFAULTS,
    ASAN_RELEASE_TO_OS,
    ASAN_STRICT_DEFAULTS,
    asan_strict_enabled,
)
from fuzzer_tool.core.bloom import BloomFilter
from fuzzer_tool.core.elf import is_so_path

log = logging.getLogger(__name__)

# Distinct patterns remembered; the filter restarts when full (Hard Rule 54).
PATTERN_CAPACITY = 1 << 20
PATTERN_FPR = 1e-3

# Sanitizer deadline over the plain one: ASAN averages 3.6x (paper, §1).
TIMEOUT_FACTOR = 4.0

# Loader failures in a row before a pattern is given up as unrunnable.
MAX_FAILURES = 3

# Repeats of one plain crash that always run. dvcp: 28 of 30 (key, bug) pairs
# showed within the first 16 crashes of their key.
FIRST_CRASHES = 16

# Bounds (Hard Rule 54); a full table starts over.
MAX_CRASH_KEYS = 4096
MAX_SITES = 4096

INFRA_RC = -2  # ForkserverRunner: the loader failed, the input was not judged
_EXEC_FAILED_RC = 127  # fuzz_loader: execv failed
_PROBE_INPUT = b"\x00" * 64

# Fuzzer -> target channels. A sanitizer child must inherit none of them: it
# would write its edges and compare records over the plain run's.
_CHANNEL_PREFIXES = ("__AFL_", "_CMPLOG", "__LTL_")
# The RSS cap is RLIMIT_AS in the loader; sanitizer shadow memory exceeds it.
_CHANNEL_VARS = ("AFL_MAP_SIZE", "LD_PRELOAD", RSS_LIMIT_ENV)
_KEPT_VARS = ("__AFL_ABORT_CRASH",)

_SAN_MARKERS = (b"__asan_init", b"__msan_init", b"__tsan_init", b"__ubsan_handle")

_UBSAN_OPTS = ("halt_on_error=1", "print_stacktrace=1")
_ASAN_OPTS = (
    "detect_leaks=0",
    "detect_odr_violation=0",
    "abort_on_error=0",
    ASAN_RELEASE_TO_OS,
)

# "ERROR: AddressSanitizer: <kind>" and "#0 0x.. (/path/module+0x1f)": the
# module offset, unlike the address, is the same in every process.
_KIND_RE = re.compile(r"Sanitizer: ([\w-]+)")
_FRAME_RE = re.compile(r"#\d+ 0x[0-9a-f]+ .*?\(([^()\s]+\+0x[0-9a-f]+)\)")
_SITE_FRAMES = 5

SaveCrash = Callable[[str, bytes, int, str], None]


class Symbolize(Enum):
    """Whether a sanitizer child symbolizes its report (about 65 ms each)."""

    OFF = 0
    ON = 1


def crash_site(stderr: str) -> tuple[str, ...] | None:
    """Kind and top frames of an unsymbolized report; None without frames."""
    kind = _KIND_RE.search(stderr)
    frames = _FRAME_RE.findall(stderr)[:_SITE_FRAMES]
    if kind is None or not frames:
        return None
    return (kind[1], *frames)


def _with_defaults(current: str, defaults: tuple[str, ...]) -> str:
    """*current* plus each default whose key it does not set."""
    opts = [o for o in current.split(":") if o]
    keys = {o.split("=")[0] for o in opts}
    return ":".join(opts + [d for d in defaults if d.split("=")[0] not in keys])


def child_env(parent: Mapping[str, str], symbolize: Symbolize = Symbolize.ON) -> dict[str, str]:
    """*parent* without the fuzzer's channels, with sanitizer defaults filled in."""
    env = {
        k: v
        for k, v in parent.items()
        if k in _KEPT_VARS or not (k.startswith(_CHANNEL_PREFIXES) or k in _CHANNEL_VARS)
    }
    asan = _ASAN_OPTS + (ASAN_STRICT_DEFAULTS if asan_strict_enabled() else ())
    for var, defaults in (
        ("ASAN_OPTIONS", asan),
        ("UBSAN_OPTIONS", _UBSAN_OPTS),
        ("MSAN_OPTIONS", _MSAN_DEFAULTS),
    ):
        env[var] = _with_defaults(env.get(var, ""), defaults)
        if symbolize is Symbolize.OFF:
            env[var] += ":symbolize=0"  # last value wins
    return env


def is_sanitized(target: str) -> bool:
    """Whether *target* carries a sanitizer runtime; True when ``nm`` cannot tell."""
    known = False
    for flags in ([], ["-D"]):
        try:
            r = subprocess.run(["nm", *flags, target], capture_output=True, timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return True
        if any(m in r.stdout for m in _SAN_MARKERS):
            return True
        known = known or bool(r.stdout)
    return not known


class PatternFilter:
    """Bounded memory of the execution patterns already sanitized."""

    def __init__(self, capacity: int = PATTERN_CAPACITY):
        self._bloom = BloomFilter(capacity, PATTERN_FPR)

    @property
    def memory_bytes(self) -> int:
        return self._bloom.memory_bytes

    @staticmethod
    def key(edges: np.ndarray) -> int:
        """Digest of a sorted edge-id array (``ShmCoverage.edge_id_array``)."""
        return BloomFilter.digest_bytes(edges.tobytes())

    def seen(self, key: int) -> bool:
        return self._bloom.query_digest(key)

    def add(self, key: int) -> None:
        self._bloom.update_digest(key, reset_on_full=True)


class SandForwarder:
    """Run new-pattern and crashing inputs on each sanitizer build.

    Args:
        runners: Sanitizer build path -> started runner.
        is_crash: ``(returncode, stderr) -> bool``, the plain run's verdict.
        save: Called ``(target, data, returncode, stderr)`` per new crash site.
        reporters: Same builds with symbolizing on; re-run a new site's input
            for its report. Without one the first report is saved.
    """

    def __init__(
        self,
        runners: Mapping[str, ForkserverRunner],
        is_crash: Callable[[int, str], bool],
        save: SaveCrash,
        reporters: Mapping[str, ForkserverRunner] | None = None,
    ):
        self._runners = dict(runners)
        self._is_crash = is_crash
        self._save = save
        self._reporters = dict(reporters or {})
        self._patterns = PatternFilter()
        self._crash_counts: dict[tuple[int, int], int] = {}
        self._sites: set[tuple[str, ...]] = set()
        self._streak = 0  # failed checks in a row
        self.forwarded = 0
        self.crashes = 0
        self.failed = 0
        self.timeouts = 0

    def check(self, data: bytes, edges: np.ndarray) -> None:
        """Sanitize *data* if its edge set is new; no edges, no pattern."""
        if not edges.size:
            return
        key = self._patterns.key(edges)
        if self._patterns.seen(key):
            return

        judged = self._forward(data)
        self._streak = 0 if judged else self._streak + 1

        # Unjudged: the next input with this pattern gets another chance.
        if judged or self._streak >= MAX_FAILURES:
            self._patterns.add(key)

    def check_crash(self, data: bytes, edges: np.ndarray, returncode: int) -> None:
        """Sanitize an input that crashed the plain build, if its key is due."""
        key = (self._patterns.key(edges), returncode)
        if key not in self._crash_counts and len(self._crash_counts) >= MAX_CRASH_KEYS:
            self._crash_counts.clear()

        n = self._crash_counts[key] = self._crash_counts.get(key, 0) + 1
        if n <= FIRST_CRASHES or n.bit_count() == 1:
            self._forward(data)

    def _forward(self, data: bytes) -> bool:
        """Run every build; False when one of them did not judge *data*."""
        self.forwarded += 1
        # A list, not a generator: every build runs even after one failed.
        return all([self._run(t, r, data) for t, r in self._runners.items()])

    def _run(self, target: str, runner: ForkserverRunner, data: bytes) -> bool:
        """One sanitizer run; False when the loader failed to judge *data*."""
        rc, stderr = runner.run_one(data)
        if self._is_crash(rc, stderr):
            self.crashes += 1
            self._report(target, data, rc, stderr)
            return True

        self.timeouts += rc == -1
        self.failed += rc == INFRA_RC
        return rc != INFRA_RC

    def _report(self, target: str, data: bytes, rc: int, stderr: str) -> None:
        """Save a crash at a new site, with a symbolized report if it repeats."""
        site = crash_site(stderr)
        if site in self._sites:
            return
        if site is not None:
            if len(self._sites) >= MAX_SITES:
                self._sites.clear()
            self._sites.add(site)

        reporter = self._reporters.get(target)
        if reporter is not None:
            full_rc, full = reporter.run_one(data)
            if self._is_crash(full_rc, full):
                rc, stderr = full_rc, full
        self._save(target, data, rc, stderr)

    def summary(self) -> str:
        """``123 forwarded, 4 crashes`` plus timeouts/failures when any."""
        text = f"{self.forwarded} forwarded, {self.crashes} crashes"
        if self.timeouts:
            text += f", {self.timeouts} timeouts"
        if self.failed:
            text += f", {self.failed} failed runs"
        return text

    def stop(self) -> None:
        for runner in (*self._runners.values(), *self._reporters.values()):
            runner.stop()


def start_runner(
    target: str,
    timeout: float,
    argv: list[str] | None = None,
    input_file: MemfdInput | None = None,
    symbolize: Symbolize = Symbolize.OFF,
) -> ForkserverRunner:
    """Started forkserver for one sanitizer build.

    Raises:
        ValueError: *target* is a shared object or does not run.
    """
    if is_so_path(target):
        raise ValueError(f"--sand-target needs an executable, got {target}")
    if not is_sanitized(target):
        log.warning("--sand-target %s: no sanitizer runtime found", target)

    runner = ForkserverRunner(
        target,
        timeout=timeout * TIMEOUT_FACTOR,
        env=mode_env(target),
        argv=argv,
        input_file=input_file,
        base_env=child_env(os.environ, symbolize),
    )
    if not runner.start() or runner.run_one(_PROBE_INPUT)[0] in (INFRA_RC, _EXEC_FAILED_RC):
        runner.stop()
        raise ValueError(f"--sand-target does not run: {target}")
    return runner
