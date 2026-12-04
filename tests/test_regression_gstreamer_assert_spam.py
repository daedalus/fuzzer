"""Regression: GLib g_assert() spammed the campaign terminal.

``g_assertion_message`` writes ``**\\nERROR:...`` via ``g_printerr`` and
``Bail out! ERROR:...`` via ``g_print``, bypassing log handlers. The abort
still reaches the fuzzer as SIGABRT; only the text is dropped.
``targets/glib_quiet_print.h`` routes both to no-ops.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "targets"
SIGABRT = 6

# Modes: loud (no handlers), quiet (handlers, assert), print (handlers, plain g_print),
# restore (handlers installed then restored, plain g_print).
DRIVER = r"""
#include <glib.h>
#include <string.h>

#include "glib_quiet_print.h"

int main(int argc, char **argv)
{
    (void)argc;
    const char *mode = argv[1];
    if (strcmp(mode, "loud")) quiet_print();
    if (!strcmp(mode, "restore")) { quiet_print(); loud_print(); }
    if (!strcmp(mode, "print") || !strcmp(mode, "restore")) {
        g_print("out\n");
        g_printerr("err\n");
        return 0;
    }
    g_assert(argc < 0);
    return 0;
}
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Compile the driver against real GLib; return run(mode) -> CompletedProcess."""
    clang = shutil.which("clang")
    pkg = shutil.which("pkg-config")
    if not clang or not pkg:
        pytest.skip("clang/pkg-config not available")
    glib = subprocess.run([pkg, "--cflags", "--libs", "glib-2.0"], capture_output=True, text=True)
    if glib.returncode:
        pytest.skip("glib-2.0 dev files not available")

    d = tmp_path_factory.mktemp("gst_assert_spam")
    (d / "driver.c").write_text(DRIVER)
    exe = d / "driver"
    cmd = [clang, "-O0", "-I", str(TARGETS), "-o", str(exe), str(d / "driver.c")]
    built = subprocess.run([*cmd, *glib.stdout.split()], capture_output=True, text=True)
    assert built.returncode == 0, built.stderr

    def _run(mode: str) -> subprocess.CompletedProcess:
        # cwd: an aborting driver's core file lands in pytest's tmp tree
        return subprocess.run([str(exe), mode], capture_output=True, timeout=30, cwd=d)

    return _run


def test_control_assert_is_loud(run):
    """Control: without handlers the assert prints and aborts."""
    r = run("loud")
    assert r.returncode == -SIGABRT
    assert b"assertion failed" in r.stdout + r.stderr


def test_regression_gst_assert_spam(run):
    """Handlers installed: assert still aborts, prints nothing."""
    r = run("quiet")
    assert r.returncode == -SIGABRT
    assert r.stdout == b""
    assert r.stderr == b""


def test_plain_print_also_dropped(run):
    """Adversarial: direct g_print/g_printerr are dropped too, exit stays clean."""
    r = run("print")
    assert r.returncode == 0
    assert r.stdout == b""
    assert r.stderr == b""


def test_target_wires_quiet_print():
    """Falsification: the target calls quiet_print() inside the non-verbose gate."""
    src = (TARGETS / "gstreamer_read.c").read_text()
    gate = src.index('if (!g_getenv("FUZZ_GST_VERBOSE"))')
    block = src[gate : src.index("}", gate)]
    assert "quiet_print();" in block


def test_regression_host_print_restored(run):
    """loud_print() hands g_print/g_printerr back to the host (twice-installed too)."""
    r = run("restore")
    assert r.returncode == 0
    assert r.stdout == b"out\n"
    assert r.stderr == b"err\n"


def test_regression_assert_core_stays_in_tmp(run, tmp_path):
    """An aborting driver writes no core into the repository root."""
    before = {p.name for p in ROOT.iterdir() if p.name.startswith("core")}
    run("quiet")
    after = {p.name for p in ROOT.iterdir() if p.name.startswith("core")}
    assert after == before
