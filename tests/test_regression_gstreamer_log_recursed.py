"""Regression: a leaked GLib log depth sent every later g_log to stderr.

A guard siglongjmp out of g_logv skips its ``g_log_depth--``. From then on
every g_log on that thread is ``G_LOG_FLAG_RECURSION`` and GLib bypasses the
installed handlers for ``_g_log_fallback_handler``, which writes
``GStreamer-CRITICAL (recursed) **: ...`` to stderr for the rest of the run.
``targets/glib_log_depth.h`` finds the depth's pthread key and clears it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "targets"
RECURSED = b"(recursed)"

# Modes: noreset (leak, log), reset (leak, reset, log), clean (reset, log),
# late (leak before the key search, reset, log). Prints "handled=N".
DRIVER = r"""
#include <glib.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>
#include "glib_log_depth.h"

static sigjmp_buf jb;
static int handled;

static void escape(const gchar *d, GLogLevelFlags l, const gchar *m, gpointer u)
{
    (void)d; (void)l; (void)m; (void)u;
    siglongjmp(jb, 1);
}

static void count(const gchar *d, GLogLevelFlags l, const gchar *m, gpointer u)
{
    (void)d; (void)l; (void)m; (void)u;
    handled++;
}

/* As the target's keep_running: recursed CRITICALs stay non-fatal. */
static gboolean keep(const gchar *d, GLogLevelFlags l, const gchar *m, gpointer u)
{
    (void)d; (void)l; (void)m; (void)u;
    return FALSE;
}

static void leak(void)
{
    if (sigsetjmp(jb, 0) == 0) g_log("escape", G_LOG_LEVEL_CRITICAL, "x");
}

int main(int argc, char **argv)
{
    (void)argc;
    const char *mode = argv[1];
    g_log_set_handler("escape", G_LOG_LEVEL_CRITICAL, escape, NULL);
    g_log_set_handler("quiet", G_LOG_LEVEL_CRITICAL, count, NULL);
    g_test_log_set_fatal_handler(keep, NULL);

    if (!strcmp(mode, "late")) leak();
    log_depth_find();
    if (!strcmp(mode, "noreset") || !strcmp(mode, "reset")) leak();
    if (strcmp(mode, "noreset")) log_depth_reset();

    g_log("quiet", G_LOG_LEVEL_CRITICAL, "after");
    printf("handled=%d\n", handled);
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

    d = tmp_path_factory.mktemp("gst_log_recursed")
    (d / "driver.c").write_text(DRIVER)
    exe = d / "driver"
    cmd = [clang, "-O0", "-I", str(TARGETS), "-o", str(exe), str(d / "driver.c")]
    built = subprocess.run(
        [*cmd, *glib.stdout.split(), "-lpthread"], capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr

    def _run(mode: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(exe), mode], capture_output=True, timeout=30)

    return _run


def test_control_leak_reaches_fallback(run):
    """Control: without the reset the leaked depth prints a recursed message."""
    r = run("noreset")
    assert r.returncode == 0
    assert RECURSED in r.stderr
    assert b"handled=0" in r.stdout


def test_regression_gst_recursed_stderr(run):
    """Leaked depth + reset: the installed handler runs, stderr stays empty."""
    r = run("reset")
    assert r.returncode == 0
    assert RECURSED not in r.stderr
    assert b"handled=1" in r.stdout


def test_reset_without_leak_is_noop(run):
    """Falsification: a reset with a sane depth changes nothing."""
    r = run("clean")
    assert r.returncode == 0
    assert r.stderr == b""
    assert b"handled=1" in r.stdout


def test_leak_before_search_degrades(run):
    """Adversarial: depth already leaked at search time finds no key; reset is a no-op."""
    r = run("late")
    assert r.returncode == 0
    assert b"handled=0" in r.stdout
