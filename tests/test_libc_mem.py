"""Heap trim on every status line (``adapters/libc_mem.py``)."""

import ctypes
import importlib
from unittest.mock import patch

import pytest

from fuzzer_tool.adapters import libc_mem
from fuzzer_tool.services.stats import StatsReporter
from tests.test_stats_reporter import _mock_fuzzer

_STATUS_TICKS = 3
# Above pymalloc's 512 B cutoff, below glibc's 128 KiB mmap threshold: these
# land on the malloc heap, and freeing them leaves pages trim can release.
_BLOCK = 4096
_BLOCKS = 16_384
_KB = 1 << 10
_MB = 1 << 20


def test_trim_heap_releases_on_glibc():
    """Falsification: freed heap blocks come back as a positive byte count."""
    blocks = [bytes(_BLOCK) for _ in range(_BLOCKS)]
    del blocks

    assert libc_mem.trim_heap() > 0


@pytest.mark.parametrize(
    ("freed", "shown"),
    [(3 * _MB, "trim: 3MB"), (512 * _KB, "trim: 512KB"), (0, "trim: 0KB")],
)
def test_trim_per_status_line(freed, shown):
    """Falsification: one trim per print_stats(), its result on the line."""
    reporter = StatsReporter(_mock_fuzzer())

    with (
        patch("builtins.print") as mock_print,
        patch.object(libc_mem, "trim_heap", return_value=freed) as mock_trim,
    ):
        for _ in range(_STATUS_TICKS):
            reporter.print_stats()

    assert mock_trim.call_count == _STATUS_TICKS
    assert f"| {shown} |" in mock_print.call_args_list[0][0][0]


def test_trim_heap_rss_growth_clamped():
    """Adversarial: RSS rising across the trim (another thread) is not a
    negative release."""
    with patch.object(libc_mem, "_rss_bytes", side_effect=[_MB, 2 * _MB]):
        assert libc_mem.trim_heap() == 0


class _NoTrimLibc:
    """A libc without ``malloc_trim`` (musl, macOS)."""


def test_trim_heap_without_symbol():
    """Adversarial: a libc lacking the symbol imports and trims as a no-op."""
    try:
        with patch.object(ctypes, "CDLL", return_value=_NoTrimLibc()):
            importlib.reload(libc_mem)
        assert libc_mem._malloc_trim is None
        assert libc_mem.trim_heap() == 0
    finally:
        importlib.reload(libc_mem)


def test_tainted_heap_skips_malloc_trim(monkeypatch):
    """After an in-process abort on the shared heap, malloc_trim would deadlock."""
    from fuzzer_tool.adapters import libc_mem

    calls = []
    monkeypatch.setattr(libc_mem, "_malloc_trim", lambda pad: calls.append(pad))
    monkeypatch.setattr(libc_mem, "_heap_tainted", False)
    libc_mem.trim_heap()
    assert calls == [0]
    libc_mem.mark_heap_tainted()
    assert libc_mem.heap_tainted()
    assert libc_mem.trim_heap() == 0
    assert calls == [0]


def test_trim_heap_gives_up_when_an_arena_lock_is_held(monkeypatch):
    """Adversarial: malloc_trim blocked on a lock held forever must not hang the host."""
    import threading

    from fuzzer_tool.adapters import libc_mem

    stuck = threading.Event()
    monkeypatch.setattr(libc_mem, "_malloc_trim", lambda pad: stuck.wait(30))
    monkeypatch.setattr(libc_mem, "_TRIM_TIMEOUT_S", 0.2)
    monkeypatch.setattr(libc_mem, "_heap_tainted", False)
    try:
        assert libc_mem.trim_heap() == 0
        assert libc_mem.heap_tainted()
    finally:
        stuck.set()


class _Usage:
    """``getrusage`` result carrying only ``ru_maxrss``."""

    def __init__(self, maxrss: int):
        self.ru_maxrss = maxrss


@pytest.fixture
def reload_for(monkeypatch):
    """Reload ``libc_mem`` as if on *platform*; restored after the test."""

    def load(platform: str):
        monkeypatch.setattr("sys.platform", platform)
        return importlib.reload(libc_mem)

    yield load
    monkeypatch.undo()
    importlib.reload(libc_mem)


def test_peak_rss_kb_linux_is_raw_kb(reload_for, monkeypatch):
    """Falsification: Linux ``ru_maxrss`` is already KB, passed through."""
    mem = reload_for("linux")
    monkeypatch.setattr(mem.resource, "getrusage", lambda _who: _Usage(3 * _KB))

    assert mem.peak_rss_kb() == 3 * _KB


def test_regression_peak_rss_kb_darwin_bytes(reload_for, monkeypatch):
    """Adversarial: macOS reports bytes; 3 MiB of bytes is 3072 KB, not 3 GB."""
    mem = reload_for("darwin")
    monkeypatch.setattr(mem.resource, "getrusage", lambda _who: _Usage(3 * _MB))

    assert mem.peak_rss_kb() == 3 * _KB


def test_regression_no_raw_ru_maxrss_in_src():
    """Every ``ru_maxrss`` read goes through ``peak_rss_kb``, the one unit fix."""
    import ast
    import pathlib

    src = pathlib.Path(libc_mem.__file__).parents[1]
    raw = []
    for path in src.rglob("*.py"):
        if path.name == "libc_mem.py":
            continue

        # Attribute reads only: docstrings naming ``ru_maxrss`` are not reads.
        tree = ast.parse(path.read_text())
        reads = (n for n in ast.walk(tree) if isinstance(n, ast.Attribute))
        if any(n.attr == "ru_maxrss" for n in reads):
            raw.append(str(path.relative_to(src)))
    assert raw == []


def test_regression_heap_taint_leak_a_marks():
    """First half: an in-process crash taints the heap and never untaints it."""
    libc_mem.mark_heap_tainted()
    assert libc_mem.heap_tainted()


def test_regression_heap_taint_leak_b_starts_clean():
    """Second half: the next test must not inherit the taint (trim_heap() -> 0 in CI)."""
    assert not libc_mem.heap_tainted()
