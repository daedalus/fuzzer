"""Regression: a guard timeout jumped out of a shared library holding its lock.

``__afl_timeout_handler`` deferred only while the pc was in libc, libasan or
the vDSO. Any other shared library (GLib's signal / type / param-spec locks)
was target code: a jump inside its critical section left the lock held and
every later call blocked on it (gstreamer_read on system GStreamer: wedged
on GObject's param-spec pool mutex within 8 timed-out calls). Fix: every
shared object mapped at timer setup except the executable and the shim's
own object is a runtime span.

Host calls ``__afl_guarded_call_timeout`` once per argv letter:
    L  libspin: lock, spin 30 ms, unlock, return 7   (past a 5 ms budget)
    F  libspin: spin forever, no lock                (the cap must end it)
    S  spin forever in target code                   (no deferral: prompt)
    Q  libspin: lock, unlock, return 7               (wedges on a leak)
"""

from __future__ import annotations

import subprocess
import textwrap
import time
from pathlib import Path

import pytest

from tests.conftest import requires_clang

SHIM = Path(__file__).resolve().parents[1] / "src/fuzzer_tool/adapters/afl_shim.c"
TIMEOUT_US = 5000
HANG_S = 60
RETURNED = 7
GUARD_TIMEOUT_RC = -1
TARGET_HANG_MAX_S = 0.15  # budget x1.25 plus slack; the libc cap alone is ~205 ms

_LIB = """
#include <pthread.h>
#include <time.h>
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static long ms_since(const struct timespec *a) {
    struct timespec c;
    clock_gettime(CLOCK_MONOTONIC, &c);
    return (c.tv_sec - a->tv_sec) * 1000 + (c.tv_nsec - a->tv_nsec) / 1000000;
}
int spin_locked(int ms) {
    struct timespec a;
    clock_gettime(CLOCK_MONOTONIC, &a);
    pthread_mutex_lock(&mu);
    while (ms_since(&a) < ms) {}
    pthread_mutex_unlock(&mu);
    return 7;
}
int spin_free(void) { for (volatile int i = 0;; i++) {} }
int touch(void) { pthread_mutex_lock(&mu); pthread_mutex_unlock(&mu); return 7; }
"""

_SRC = """
#include <stdint.h>
#include <stddef.h>
int spin_locked(int ms);
int spin_free(void);
int touch(void);
int fuzz_test(const uint8_t *d, size_t n) {
    (void)n;
    switch (d[0]) {
    case 'L': return spin_locked(30);
    case 'F': return spin_free();
    case 'S': for (volatile int i = 0;; i++) {}
    }
    return touch();
}
"""

_HOST = """
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef int (*entry_t)(const uint8_t *, size_t);
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { puts(dlerror()); return 90; }
    entry_t e = (entry_t)dlsym(h, "fuzz_test");
    int (*gt)(entry_t, const uint8_t *, size_t, uint64_t) = dlsym(h, "__afl_guarded_call_timeout");
    for (const char *c = argv[3]; *c; c++)
        printf("%d\\n", gt(e, (const uint8_t *)c, 1, (uint64_t)atoll(argv[2])));
    return 0;
}
"""


def _cc(args: list[str]) -> None:
    r = subprocess.run(["clang", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1200:]


def _build(d: Path, shim_text: str) -> Path:
    for name, text in (("lib.c", _LIB), ("t.c", _SRC), ("host.c", _HOST), ("shim.c", shim_text)):
        (d / name).write_text(textwrap.dedent(text))
    _cc(["-O1", str(d / "host.c"), "-o", str(d / "host"), "-ldl"])
    _cc(["-O1", "-shared", "-fPIC", str(d / "lib.c"), "-o", str(d / "libspin.so"), "-lpthread"])
    _cc([
        "-O1", "-shared", "-fPIC", "-include", str(d / "shim.c"), str(d / "t.c"),
        "-o", str(d / "t.so"), f"-L{d}", "-lspin", f"-Wl,-rpath,{d}",
        "-ldl", "-lpthread", "-lrt",
    ])  # fmt: skip
    return d


@pytest.fixture(scope="module")
def build(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("shim_lib_lock"), SHIM.read_text())


def _rcs(d: Path, letters: str) -> list[int]:
    cmd = [str(d / "host"), str(d / "t.so"), str(TIMEOUT_US), letters]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=HANG_S)
    assert r.returncode == 0, r.stdout + r.stderr[-500:]
    return [int(x) for x in r.stdout.split()]


@requires_clang
def test_control_probe_alone(build):
    assert _rcs(build, "QQ") == [RETURNED] * 2


@requires_clang
def test_regression_shim_shared_lib_lock(build):
    """Lock held in a shared library past the budget: defer until it returns.

    L itself may report either: the budget did expire, so a deferred tick
    that lands after spin_locked returns (preempted in that window on a
    loaded CI runner) jumps from target code, lock already released. The
    leak shows on Q, which wedges if the jump happened inside the lock.
    """
    rc_l, rc_q = _rcs(build, "LQ")
    assert rc_l in (RETURNED, GUARD_TIMEOUT_RC)
    assert rc_q == RETURNED


@requires_clang
def test_shared_lib_hang_ends_at_cap(build):
    """Adversarial: a hang inside a shared library still times out."""
    assert _rcs(build, "FQ") == [GUARD_TIMEOUT_RC, RETURNED]


@requires_clang
def test_target_code_hang_not_deferred(build):
    """The shim's own object is target code: its hang ends at the budget."""
    t0 = time.monotonic()
    assert _rcs(build, "S") == [GUARD_TIMEOUT_RC]
    assert time.monotonic() - t0 < TARGET_HANG_MAX_S + 0.1  # process start


@requires_clang
def test_shared_lib_spans_removed_is_caught(tmp_path):
    """Falsification: without the shared-library spans the jump leaks the lock."""
    text = SHIM.read_text()
    old = "    __afl_map_lib_spans();\n"
    assert text.count(old) == 1
    d = _build(tmp_path, text.replace(old, ""))
    assert _rcs(d, "LQ") == [GUARD_TIMEOUT_RC] * 2
