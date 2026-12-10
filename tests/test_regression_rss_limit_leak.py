"""Fuzzer(rss_limit_mb=N) exports the cap process-wide (sanitizer options,
spawn RLIMIT_AS). In the suite that leaked: every later ASAN target ran under
a 64 MB hard_rss_limit and aborted, so a clean baseline "reproduced" a crash
(test_isolate_fields_proto_target after test_hw_signals)."""

import os

from fuzzer_tool.adapters import process
from fuzzer_tool.services.fuzzer import Shadow, _export_rss_limit

_SAN_VARS = ("ASAN_OPTIONS", "MSAN_OPTIONS", "TSAN_OPTIONS")


def test_regression_rss_limit_leak_a_exports():
    """First half: the export itself (as Fuzzer.__init__ does it)."""
    _export_rss_limit(64, Shadow.NONE)

    assert "hard_rss_limit_mb=64" in os.environ["ASAN_OPTIONS"]
    assert process._rss_limit_bytes == 64 << 20


def test_regression_rss_limit_leak_b_starts_clean():
    """Second half: the next test must not inherit the cap."""
    assert all("hard_rss_limit_mb" not in os.environ.get(v, "") for v in _SAN_VARS)
    assert process._rss_limit_bytes == 0
