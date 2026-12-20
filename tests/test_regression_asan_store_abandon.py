"""A recovered ASAN *write* report abandons the guarded call before the store lands.

In-process ASAN runs in recover mode (``halt_on_error=0``,
``-fsanitize-recover=address``): ``__asan_report_store*_noabort`` prints the
report and returns, and the bad store then executes. DVCP's
``buff4[size3] = 'c'`` wrote into ASAN's chunk headers that way, and a later
free died on ``CHECK failed: asan_allocator.cpp:239``, taking the fuzzer with
it (every seed, under 20k execs).

The shim now wraps the ``_noabort`` store reports in shared objects. It calls
the real report, which returns with ASAN's state clean, then sends SIGABRT to
the guard, so the store never runs. Reads still continue, and so does
everything outside a guarded call.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import pytest

from fuzzer_tool.adapters.sanitizer_env import _resolve_asan
from tests.conftest import requires_clang
from tests.test_regression_shim_audit import SHIM, _build, _clean_env
from tests.test_sanitizer_death_callback import requires_asan_rt

RECOVER = "-fsanitize-recover=address"
ABANDONED = -signal.SIGABRT

# d[0]: access kind. Code after the access sets `after`.
_TARGET = """
#include <stdint.h>
#include <stdlib.h>
int after;
int entry(const uint8_t *d, size_t n) {
    char *volatile p = malloc(16);
    after = 0;
    switch (d[0]) {
    case 'w': p[16] = 1; break;                            /* 1-byte store */
    case 'q': *(volatile uint64_t *)(p + 16) = 1; break;   /* 8-byte store */
    case 'r': { volatile char c = p[16]; (void)c; break; } /* read */
    }
    after = 1;
    free(p);
    return 0;
}
"""

# argv[2..]: one exec per arg; 'g' prefix = guarded, 'u' = direct call.
_HOST = """
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef int (*entry_t)(const uint8_t *, size_t);
typedef int (*guard_t)(entry_t, const uint8_t *, size_t);
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "%s\\n", dlerror()); return 2; }
    guard_t guard = (guard_t)dlsym(h, "__afl_guarded_call");
    entry_t entry = (entry_t)dlsym(h, "entry");
    int *after = (int *)dlsym(h, "after");
    for (int i = 2; i < argc; i++) {
        const uint8_t *in = (const uint8_t *)argv[i] + 1;
        int rc = argv[i][0] == 'g' ? guard(entry, in, 1) : entry(in, 1);
        printf("%d %d\\n", rc, *after);
        fflush(stdout);
    }
    return 0;
}
"""


def _host(tmp: Path, *san: str) -> Path:
    c = tmp / "host.c"
    c.write_text(_HOST)
    out = tmp / ("host_asan" if san else "host_plain")
    cmd = ["clang", "-O1", *san, str(c), "-o", str(out), "-ldl"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    return out


@pytest.fixture(scope="module")
def so(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("abandon"), _TARGET, RECOVER, shared=True, asan=True)


def _run(cmd: list[str], **env: str) -> tuple[list[tuple[int, int]], str]:
    # suppress_equal_pcs=0 as ldpreload_wrapper sets it: repeats must report.
    e = _clean_env(ASAN_OPTIONS="halt_on_error=0:detect_leaks=0:suppress_equal_pcs=0", **env)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=e)
    assert r.returncode == 0, r.stderr[-800:]
    rows = [tuple(int(x) for x in ln.split()) for ln in r.stdout.splitlines()]
    return rows, r.stderr


@pytest.fixture(scope="module")
def host(tmp_path_factory) -> Path:
    return _host(tmp_path_factory.mktemp("h"), "-fsanitize=address")


@requires_clang
@requires_asan_rt
class TestClangHost:
    @pytest.mark.parametrize("kind", ["w", "q"])
    def test_regression_guarded_store_abandoned(self, so, host, kind):
        rows, err = _run([str(host), str(so), "g" + kind])
        assert rows == [(ABANDONED, 0)], err[-800:]
        assert "heap-buffer-overflow" in err and "WRITE" in err

    def test_guarded_read_continues(self, so, host):
        """Control: a read cannot corrupt the heap; recover mode keeps going."""
        rows, err = _run([str(host), str(so), "gr"])
        assert rows == [(0, 1)]
        assert "READ" in err

    def test_unguarded_store_unchanged(self, so, host):
        """Outside a guarded call there is no frame to jump to."""
        rows, _ = _run([str(host), str(so), "uw"])
        assert rows == [(0, 1)]

    def test_next_exec_reports_normally(self, so, host):
        """Adversarial: no ASAN lock or error slot left set (the Die() longjmp trap)."""
        rows, err = _run([str(host), str(so), "gw", "gw", "gr", "g-"])
        assert rows == [(ABANDONED, 0), (ABANDONED, 0), (0, 1), (0, 1)]
        assert err.count("ERROR: AddressSanitizer") == 3
        assert "nested bug" not in err


@requires_clang
@pytest.mark.skipif(_resolve_asan() is None, reason="no libasan.so to preload")
def test_preloaded_libasan_host(so, tmp_path):
    """Production shape: an uninstrumented host (CPython) with libasan preloaded."""
    host = _host(tmp_path)
    rows, err = _run([str(host), str(so), "gw", "gr"], LD_PRELOAD=_resolve_asan())
    assert rows == [(ABANDONED, 0), (0, 1)], err[-800:]


@requires_clang
@requires_asan_rt
def test_executable_still_links(tmp_path):
    """The static runtime defines the report entries: no wrapper in executables."""
    src = _TARGET + 'int main(void) { return entry((const uint8_t *)"-", 1); }\n'
    exe = _build(tmp_path, src, RECOVER, asan=True)
    env = _clean_env(ASAN_OPTIONS="halt_on_error=0")
    assert subprocess.run([str(exe)], env=env, timeout=60).returncode == 0


def test_shim_wraps_every_store_width():
    text = SHIM.read_text()
    for w in ("1", "2", "4", "8", "16"):
        assert f"__AFL_STORE_WRAP({w})" in text
    assert "void __asan_report_store_n_noabort(" in text
    assert os.path.basename(SHIM) == "afl_shim.c"
