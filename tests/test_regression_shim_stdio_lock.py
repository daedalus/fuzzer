"""Regression: a guard timeout leaked a stdio FILE lock held by the target.

``__afl_timeout_handler`` jumped wherever the pc was once the budget ran out
(or after ~100 ms parked in one syscall inside libc). A target holding a FILE
lock (flockfile, or a flush blocked in write) kept it held for good: the next
thread to use that FILE waited forever. Fix: the tick defers while the guarded
thread owns an open FILE's lock, up to ``__AFL_TIMEOUT_STDIO_DEFER_US``.

Host calls ``__afl_guarded_call_timeout`` once per argv letter:
    L  lock, spin in target code 30 ms, unlock, return 7   (past a 5 ms budget)
    S  lock, sleep-loop 300 ms inside libc, unlock, return 7
    K  lock, spin forever                                    (the cap must end it)
    T  a second thread writes to the FILE, joined             (wedges on a leak)
    Q  return 7
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.conftest import requires_clang

SHIM = Path(__file__).resolve().parents[1] / "src/fuzzer_tool/adapters/afl_shim.c"
TIMEOUT_US = 5000
HANG_S = 60
RETURNED = 7
GUARD_TIMEOUT_RC = -1

_SRC = """
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
static FILE *f;
static void *put(void *a) { fputc('x', (FILE *)a); fflush((FILE *)a); return 0; }
static long ms_since(const struct timespec *a) {
    struct timespec c;
    clock_gettime(CLOCK_MONOTONIC, &c);
    return (c.tv_sec - a->tv_sec) * 1000 + (c.tv_nsec - a->tv_nsec) / 1000000;
}
int fuzz_test(const uint8_t *d, size_t n) {
    (void)n;
    struct timespec a;
    if (!f) f = fopen("/dev/null", "w");
    clock_gettime(CLOCK_MONOTONIC, &a);
    switch (d[0]) {
    case 'L': flockfile(f); while (ms_since(&a) < 30) {} funlockfile(f); return 7;
    case 'S': flockfile(f); while (ms_since(&a) < 300) usleep(1000); funlockfile(f); return 7;
    case 'K': flockfile(f); for (volatile int i = 0;; i++) {}
    case 'T': { pthread_t t; pthread_create(&t, 0, put, f); pthread_join(t, 0); return 7; }
    }
    return 7;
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
    (d / "t.c").write_text(textwrap.dedent(_SRC))
    (d / "host.c").write_text(textwrap.dedent(_HOST))
    (d / "shim.c").write_text(shim_text)
    _cc(["-O1", str(d / "host.c"), "-o", str(d / "host"), "-ldl"])
    _cc([
        "-O1", "-shared", "-fPIC", "-include", str(d / "shim.c"), str(d / "t.c"),
        "-o", str(d / "t.so"), "-ldl", "-lpthread", "-lrt",
    ])  # fmt: skip
    return d


@pytest.fixture(scope="module")
def build(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("shim_stdio"), SHIM.read_text())


def _rcs(d: Path, letters: str) -> list[int]:
    cmd = [str(d / "host"), str(d / "t.so"), str(TIMEOUT_US), letters]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=HANG_S)
    assert r.returncode == 0, r.stdout + r.stderr[-500:]
    return [int(x) for x in r.stdout.split()]


@requires_clang
def test_control_writer_alone(build):
    assert _rcs(build, "TQ") == [RETURNED] * 2


@requires_clang
def test_regression_shim_stdio_lock_spin(build):
    """Lock held in target code past the budget: defer until unlocked, writer runs."""
    assert _rcs(build, "LT") == [RETURNED] * 2


@requires_clang
def test_regression_shim_stdio_lock_parked(build):
    """Lock held while parked in libc past ~100 ms: still no jump."""
    assert _rcs(build, "ST") == [RETURNED] * 2


@requires_clang
def test_stdio_lock_never_released_times_out(build):
    """Adversarial: a lock never released ends at the cap; the same thread goes on."""
    assert _rcs(build, "KQ") == [GUARD_TIMEOUT_RC, RETURNED]


@requires_clang
def test_stdio_check_removed_is_caught(tmp_path):
    """Falsification: without the FILE-lock deferral the jump leaks the lock."""
    text = SHIM.read_text()
    old = "    if (__afl_stdio_defer()) return;\n"
    assert text.count(old) == 1
    d = _build(tmp_path, text.replace(old, ""))
    assert _rcs(d, "LT") == [GUARD_TIMEOUT_RC] * 2
