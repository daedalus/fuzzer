"""Regression: a jumped gstreamer_read exec left a linked-in mutex held.

GStreamer is linked into the target, so its mutexes (the registry lock;
static ones such as gstinfo.c's funcptr lock, which wedged the vendored
1.28.9 build) are held by target code and the shim's runtime-span deferral
cannot protect them. A crash or timeout jump inside one left it held and
every later exec blocked. Fix: ``--wrap=g_mutex_*`` records them in a
ledger, and an exec that finds the previous one abandoned (``g_in_exec``
still set) unlocks it; GStreamer runs single-threaded in this harness, so a
held lock is the dead stack's.

The real target is built against system GStreamer with no plugins, and
``--wrap`` on typefind and g_mutex_*. Letters (each input is 8 bytes of the letter):
    J  take the registry lock, then SIGSEGV        (abandoned holding it)
    D  take a static mutex of linked-in code, SIGSEGV  (gstinfo.c's funcptr lock)
    T  as D, through g_mutex_trylock
    U  lock, real unlock, SIGSEGV before the ledger drop   (entry for a free mutex)
    C  SIGSEGV without the lock                    (abandoned, nothing held)
    Q  normal exec: typefind + factory lookups     (blocks on a leaked lock)
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.conftest import requires_clang

ROOT = Path(__file__).resolve().parents[1]
SHIM = ROOT / "src/fuzzer_tool/adapters/afl_shim.c"
TARGET = ROOT / "targets/gstreamer_read.c"
TIMEOUT_US = 2_000_000
HANG_S = 60
DONE = 0  # fuzz_gstreamer's return
CRASH = -signal.SIGSEGV
GUARD_TIMEOUT_RC = -1
LOCK_WRAPS = [f"-Wl,--wrap=g_mutex_{f}" for f in ("lock", "trylock", "unlock")]
_PLUGINS = [
    "typefindfunctions",
    "isomp4",
    "matroska",
    "wavparse",
    "avi",
    "flv",
    "subparse",
    "id3demux",
    "apetag",
    "auparse",
    "audioparsers",
    "videoparsersbad",
]

_WRAP = """
#include <gst/gst.h>
#include <gst/base/gsttypefindhelper.h>
#include <signal.h>
#include <string.h>
static GMutex dbg;  /* stands for gstinfo.c's static __dbg_functions_mutex */
void __real_g_mutex_unlock(GMutex *);
GstCaps *__real_gst_type_find_helper_for_data(GstObject *, const guint8 *, gsize,
                                              GstTypeFindProbability *);
GstCaps *__wrap_gst_type_find_helper_for_data(GstObject *o, const guint8 *d, gsize n,
                                              GstTypeFindProbability *p) {
    if (d[0] == 'J') GST_OBJECT_LOCK(gst_registry_get());
    if (d[0] == 'D' || d[0] == 'U') g_mutex_lock(&dbg);
    if (d[0] == 'U') __real_g_mutex_unlock(&dbg);
    if (d[0] == 'T' && !g_mutex_trylock(&dbg)) return NULL;
    if (d[0] && strchr("DTUJC", d[0])) raise(SIGSEGV);  /* the ctor warms up on 0s */
    g_mutex_lock(&dbg);
    g_mutex_unlock(&dbg);
    return __real_gst_type_find_helper_for_data(o, d, n, p);
}
"""

_HOST = """
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int (*entry_t)(const uint8_t *, size_t);
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { puts(dlerror()); return 90; }
    entry_t e = (entry_t)dlsym(h, "fuzz_shm_run");
    int (*gt)(entry_t, const uint8_t *, size_t, uint64_t) = dlsym(h, "__afl_guarded_call_timeout");
    for (const char *c = argv[3]; *c; c++) {
        uint8_t in[8];
        memset(in, *c, sizeof in);
        printf("%d\\n", gt(e, in, sizeof in, (uint64_t)atoll(argv[2])));
    }
    return 0;
}
"""

requires_gst = pytest.mark.skipif(
    shutil.which("pkg-config") is None
    or subprocess.run(["pkg-config", "--exists", "gstreamer-base-1.0"]).returncode != 0,
    reason="GStreamer dev files missing (libgstreamer-plugins-base1.0-dev)",
)


def _pkg(*args: str) -> list[str]:
    out = subprocess.run(
        ["pkg-config", *args, "gstreamer-base-1.0"], capture_output=True, text=True
    )
    return out.stdout.split()


def _cc(args: list[str]) -> None:
    r = subprocess.run(["clang", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


def _build(d: Path, target_text: str) -> Path:
    stubs = "".join(f"void gst_plugin_{p}_register(void) {{}}\n" for p in _PLUGINS)
    for name, text in (("wrap.c", _WRAP + stubs), ("host.c", _HOST), ("t.c", target_text)):
        (d / name).write_text(textwrap.dedent(text))
    _cc(["-O1", str(d / "host.c"), "-o", str(d / "host"), "-ldl"])
    _cc(["-O1", "-fPIC", "-c", str(d / "wrap.c"), "-o", str(d / "wrap.o"), *_pkg("--cflags")])
    _cc([
        "-O1", "-shared", "-fPIC", "-include", str(SHIM), f"-I{TARGET.parent}", str(d / "t.c"),
        str(d / "wrap.o"), "-o", str(d / "t.so"), "-Wl,--wrap=gst_type_find_helper_for_data",
        *LOCK_WRAPS,
        *_pkg("--cflags", "--libs"), "-ldl", "-lpthread", "-lrt",
    ])  # fmt: skip
    return d


@pytest.fixture(scope="module")
def build(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("gst_lock"), TARGET.read_text())


def _rcs(d: Path, letters: str) -> list[int]:
    cmd = [str(d / "host"), str(d / "t.so"), str(TIMEOUT_US), letters]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=HANG_S)
    assert r.returncode == 0, r.stdout + r.stderr[-500:]
    return [int(x) for x in r.stdout.split()]


@requires_clang
@requires_gst
def test_control_normal_execs(build):
    assert _rcs(build, "QQ") == [DONE] * 2


@requires_clang
@requires_gst
def test_regression_gstreamer_registry_lock_repair(build):
    """A crash holding the registry lock: the next exec unlocks it."""
    assert _rcs(build, "JQQ") == [CRASH, DONE, DONE]


@requires_clang
@requires_gst
def test_regression_gstreamer_static_mutex_repair(build):
    """A crash holding a static mutex of linked-in code: the next exec unlocks it."""
    assert _rcs(build, "DQQ") == [CRASH, DONE, DONE]


@requires_clang
@requires_gst
def test_static_mutex_repeated_and_trylock(build):
    """Adversarial: back-to-back abandons on one mutex, one taken by trylock."""
    assert _rcs(build, "DDTJQQ") == [CRASH] * 4 + [DONE] * 2


@requires_clang
@requires_gst
def test_regression_gstreamer_repair_free_mutex(build):
    """A jump between the real unlock and the ledger drop: repair must not unlock
    a free mutex (GLib aborts: a false SIGABRT crash on the next exec)."""
    assert _rcs(build, "UQ") == [CRASH, DONE]


@requires_clang
@requires_gst
def test_repair_after_unlocked_abandon_is_harmless(build):
    """Adversarial: an abandon holding nothing; repeated jumps holding it."""
    assert _rcs(build, "CQJJQQ") == [CRASH, DONE, CRASH, CRASH, DONE, DONE]


@requires_clang
@requires_gst
def test_registry_repair_removed_is_caught(tmp_path):
    """Falsification: without the repair the next exec blocks and times out."""
    text = TARGET.read_text()
    old = "    if (g_in_exec) repair_locks();\n"
    assert text.count(old) == 1
    d = _build(tmp_path, text.replace(old, ""))
    assert _rcs(d, "JQ") == [CRASH, GUARD_TIMEOUT_RC]
