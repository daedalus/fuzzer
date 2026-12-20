"""``--asan-alloc-error``: ASAN allocator errors must not kill an in-process host.

ASAN reports allocator errors (``allocation-size-too-big``: ``malloc(-2)``)
as fatal whatever ``halt_on_error`` says, so one such input in a direct_lite
``.so`` exited the whole fuzzer with rc=1 (seen on ``dvcp_read_asan.so``).
A longjmp out of ``Die()`` is not a fix: ASAN's report lock and error slot
stay set and the next report kills the host anyway (measured).

Modes:
  die     current behaviour (default)
  null    ``allocator_may_return_null=1``: malloc returns NULL, no finding
  report  as null, plus ASAN's one-line warning becomes an
          ``allocation-size-too-big`` finding
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from fuzzer_tool.adapters.sanitizer_env import alloc_error_opts
from fuzzer_tool.cli import ldpreload_wrapper
from fuzzer_tool.cli.commands import _build_parser
from fuzzer_tool.core import sanitizer
from fuzzer_tool.core.sanitizer import AllocErrorMode, SanitizerReport, configure_alloc_error

WARNING = "==4242==WARNING: AddressSanitizer failed to allocate 0xfffffffffffffffe bytes\n"
MAY_RETURN_NULL = "allocator_may_return_null=1"
ALLOC_TOO_BIG = "allocation-size-too-big"


@pytest.fixture(autouse=True)
def _restore_mode():
    yield
    configure_alloc_error(AllocErrorMode.DIE)


class TestParser:
    def test_default_mode_is_die(self):
        ns = _build_parser().root.parse_args(["fuzz", "t.so"])
        assert ns.asan_alloc_error == AllocErrorMode.DIE.value

    @pytest.mark.parametrize("mode", list(AllocErrorMode))
    def test_every_mode_accepted(self, mode):
        ns = _build_parser().root.parse_args(["fuzz", "t.so", "--asan-alloc-error", mode.value])
        assert AllocErrorMode(ns.asan_alloc_error) is mode

    def test_unknown_mode_rejected(self, capsys):
        with pytest.raises(SystemExit):
            _build_parser().root.parse_args(["fuzz", "t.so", "--asan-alloc-error", "longjmp"])


class TestOptions:
    def test_die_adds_nothing(self):
        assert alloc_error_opts(AllocErrorMode.DIE) == ()

    @pytest.mark.parametrize("mode", [AllocErrorMode.NULL, AllocErrorMode.REPORT])
    def test_null_and_report_return_null(self, mode):
        assert alloc_error_opts(mode) == (MAY_RETURN_NULL,)


class TestWrapperArgv:
    """ASAN reads its options at process start: the wrapper must set them."""

    @pytest.mark.parametrize(
        "argv,mode",
        [
            (["fuzz", "t.so"], AllocErrorMode.DIE),
            (["fuzz", "t.so", "--asan-alloc-error", "null"], AllocErrorMode.NULL),
            (["fuzz", "t.so", "--asan-alloc-error=report"], AllocErrorMode.REPORT),
            # Adversarial: bad or missing value falls back; the CLI reports it.
            (["fuzz", "t.so", "--asan-alloc-error", "bogus"], AllocErrorMode.DIE),
            (["fuzz", "t.so", "--asan-alloc-error"], AllocErrorMode.DIE),
        ],
    )
    def test_mode_from_argv(self, argv, mode):
        assert ldpreload_wrapper._alloc_error_mode(argv) is mode

    def test_user_asan_options_win(self, monkeypatch):
        monkeypatch.setenv("ASAN_OPTIONS", "allocator_may_return_null=0")
        ldpreload_wrapper._merge_opts("ASAN_OPTIONS", alloc_error_opts(AllocErrorMode.NULL))
        assert os.environ["ASAN_OPTIONS"] == "allocator_may_return_null=0"


class TestReportParsing:
    @pytest.mark.parametrize("mode", [AllocErrorMode.DIE, AllocErrorMode.NULL])
    def test_warning_ignored_outside_report(self, mode):
        """Control: without REPORT the warning is not a finding."""
        configure_alloc_error(mode)
        assert SanitizerReport.parse(WARNING) is None

    def test_regression_warning_is_finding_in_report(self):
        configure_alloc_error(AllocErrorMode.REPORT)
        r = SanitizerReport.parse(WARNING)
        assert r is not None and r.is_valid()
        assert (r.sanitizer, r.error_type) == ("AddressSanitizer", ALLOC_TOO_BIG)
        assert r.exploitability == sanitizer.ASAN_EXPLOITABILITY[ALLOC_TOO_BIG]

    def test_real_report_wins(self):
        """A later full report (e.g. the NULL write) keeps its own type."""
        configure_alloc_error(AllocErrorMode.REPORT)
        full = WARNING + "==4242==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1\n"
        assert SanitizerReport.parse(full).error_type == "heap-buffer-overflow"

    def test_echo_mid_line_is_not_finding(self):
        """Adversarial: a target printing the phrase is not a report."""
        configure_alloc_error(AllocErrorMode.REPORT)
        echo = "log: WARNING: AddressSanitizer failed to allocate 0x10 bytes\n"
        assert SanitizerReport.parse(echo) is None


ALLOC_PROBE = r"""
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    char *volatile p = malloc((size_t)-2);
    printf("%d\n", p == NULL);
    return 0;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("alloc_probe")
    (d / "p.c").write_text(ALLOC_PROBE)
    exe = d / "p"
    cmd = ["gcc", "-fsanitize=address", "-O1", "-o", str(exe), str(d / "p.c")]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    return exe


@pytest.mark.skipif(not shutil.which("gcc"), reason="needs gcc (libasan)")
class TestRealRuntime:
    """The option string against the libasan the host preloads."""

    def _run(self, exe: Path, mode: AllocErrorMode) -> subprocess.CompletedProcess:
        opts = ":".join(("halt_on_error=0", *alloc_error_opts(mode)))
        env = {**os.environ, "ASAN_OPTIONS": opts}
        return subprocess.run([str(exe)], capture_output=True, text=True, timeout=15, env=env)

    def test_die_kills(self, probe):
        """Control: halt_on_error=0 alone does not stop the allocator Die()."""
        r = self._run(probe, AllocErrorMode.DIE)
        assert r.returncode != 0 and ALLOC_TOO_BIG in r.stderr

    def test_report_survives_and_is_found(self, probe):
        configure_alloc_error(AllocErrorMode.REPORT)
        r = self._run(probe, AllocErrorMode.REPORT)
        assert (r.returncode, r.stdout.strip()) == (0, "1")
        assert SanitizerReport.parse(r.stderr).error_type == ALLOC_TOO_BIG
