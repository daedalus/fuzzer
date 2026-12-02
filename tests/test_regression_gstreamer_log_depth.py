"""Regression: a guard escape from g_logv made every later CRITICAL fatal.

The timeout guard siglongjmps out of an exec. Landing inside g_logv skips its
per-thread ``g_log_depth--``; every later g_log on that thread is flagged
``G_LOG_FLAG_RECURSION`` (in the default fatal mask) and aborts. subparse emits
a CRITICAL on each empty drain buffer (``gst_adapter_map: assertion 'size > 0'``),
so any subtitle input after one escape was a SIGABRT false positive.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BUILD_ROOT = Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))

SRT = b"1\n00:00:01,000 --> 00:00:02,000\nhello\n\n2\n00:00:03,000 --> 00:00:04,000\nworld\n\n"

# plain: one exec. leak: escape a g_log handler first (the guard's siglongjmp).
# error: G_LOG_LEVEL_ERROR after init.
DRIVER = r"""
#include <dlfcn.h>
#include <glib.h>
#include <setjmp.h>
#include <stdio.h>
#include <string.h>

static sigjmp_buf jb;

static void escape(const gchar *d, GLogLevelFlags l, const gchar *m, gpointer u)
{
    (void)d; (void)l; (void)m; (void)u;
    siglongjmp(jb, 1);
}

int main(int argc, char **argv)
{
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) return 2;
    int (*run)(const unsigned char *, size_t) =
        (int (*)(const unsigned char *, size_t))dlsym(h, "fuzz_shm_run");

    gchar *buf; gsize n;
    if (!g_file_get_contents(argv[2], &buf, &n, NULL)) return 2;

    if (!strcmp(argv[3], "leak")) {
        g_log_set_handler("probe", G_LOG_LEVEL_CRITICAL, escape, NULL);
        if (sigsetjmp(jb, 0) == 0) g_log("probe", G_LOG_LEVEL_CRITICAL, "x");
    }
    if (!strcmp(argv[3], "error")) g_log("probe", G_LOG_LEVEL_ERROR, "x");

    run((const unsigned char *)buf, n);
    return 0;
}
"""


def _target() -> Path:
    hits = sorted(BUILD_ROOT.glob("gstreamer_read_*_noasan.so"))
    if not hits:
        pytest.skip("gstreamer_read_*_noasan.so not built")
    return hits[-1]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Compile the dlopen driver; return run(mode) -> returncode."""
    clang = shutil.which("clang")
    pkg = shutil.which("pkg-config")
    if not clang or not pkg:
        pytest.skip("clang/pkg-config not available")
    so = _target()

    d = tmp_path_factory.mktemp("gst_log_depth")
    (d / "driver.c").write_text(DRIVER)
    (d / "in.srt").write_bytes(SRT)
    glib = subprocess.run([pkg, "--cflags", "--libs", "glib-2.0"], capture_output=True, text=True)
    if glib.returncode:
        pytest.skip("glib-2.0 dev files not available")

    exe = d / "driver"
    cmd = [clang, "-O0", "-o", str(exe), str(d / "driver.c"), *glib.stdout.split(), "-ldl"]
    built = subprocess.run(cmd, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr

    def _run(mode: str) -> int:
        args = [str(exe), str(so), str(d / "in.srt"), mode]
        return subprocess.run(args, capture_output=True, timeout=60).returncode

    return _run


def test_control_fresh_process_survives(run):
    """Control: without a leaked depth the subtitle input never aborted."""
    assert run("plain") == 0


def test_regression_gst_recursed_critical(run):
    """Adversarial: leaked g_log depth + subparse drain CRITICAL must not abort."""
    assert run("leak") == 0


def test_error_level_still_fatal(run):
    """Falsification: G_LOG_LEVEL_ERROR still aborts; only CRITICAL/WARNING are kept alive."""
    assert run("error") != 0
