"""Regressions from the 2026-11-13 audit: fd leak on failed spawn, stderr on in-process timeout."""

import shutil
import subprocess
import sys

import pytest

from fuzzer_tool.adapters.inprocess import InProcessRunner

_SPAWN_FAILED_RC = -2
_TIMEOUT_RC = -1
_FAILED_SPAWNS = 20
_REPORT = "==1==ERROR: AddressSanitizer: heap-buffer-overflow"

# Prints a report, then overruns the deadline ('H'); stays silent and hangs ('S'); returns ('A').
_SRC = r"""
#include <stdio.h>
#include <time.h>
/* Spin, not usleep(): a shim loaded earlier in the process shortens sleeps. */
static void overrun(void) {
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    do clock_gettime(CLOCK_MONOTONIC, &t);
    while ((t.tv_sec - t0.tv_sec) * 1000 + (t.tv_nsec - t0.tv_nsec) / 1000000 < 600);
}
int f(const unsigned char *d, unsigned long n) {
    if (n && d[0] == 'A') return 0;
    if (n && d[0] == 'H') { fputs("@REPORT@\n", stderr); fflush(stderr); }
    overrun();
    return 0;
}
""".replace("@REPORT@", _REPORT)
_DEADLINE_S = 0.2


# Counted in a fresh interpreter: in a shared xdist worker a thread or a GC'd
# object left by an earlier test opened 2 fds mid-test (CI: 22 != 20).
_FD_PROBE = r"""
import os, sys
from fuzzer_tool.adapters import process
from fuzzer_tool.adapters.process import run_target_fast
process._rss_limit_bytes = 0  # a cap would route the spawn through sh
target, spawns, leak = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "leak"
if leak:  # control: a spawn that keeps one fd open each call
    _real = run_target_fast
    def run_target_fast(*a, **k):
        os.open(os.devnull, os.O_RDONLY)
        return _real(*a, **k)
run_target_fast("/bin/true", b"x", timeout=2)  # opens the cached input fd
before = len(os.listdir("/proc/self/fd"))
rcs = sorted({run_target_fast(target, b"x", timeout=2)[0] for _ in range(spawns)})
print(rcs, len(os.listdir("/proc/self/fd")) - before)
"""


def _spawn_fd_delta(target: str, leak: str = "") -> tuple[str, int]:
    """(sorted rcs, open fds after - before) of _FAILED_SPAWNS spawns, in a fresh process."""
    out = subprocess.run(
        [sys.executable, "-c", _FD_PROBE, target, str(_FAILED_SPAWNS), leak],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    return " ".join(out[:-1]), int(out[-1])


class TestFastSpawnFds:
    """``run_target_fast`` leaked stdin + stderr-write fds when ``posix_spawn`` raised."""

    def test_control_probe_sees_a_leak(self):
        """The probe can fail: one stray fd per spawn shows as _FAILED_SPAWNS."""
        assert _spawn_fd_delta("/bin/true", "leak") == ("[0]", _FAILED_SPAWNS)

    def test_regression_failed_spawn_leaks_no_fd(self):
        assert _spawn_fd_delta("/nonexistent/target") == (f"[{_SPAWN_FAILED_RC}]", 0)

    def test_successful_spawn_leaks_no_fd(self):
        """Falsification: the success path still closes everything and runs the target."""
        assert _spawn_fd_delta("/bin/true") == ("[0]", 0)


@pytest.fixture(scope="module")
def so(tmp_path_factory):
    cc = shutil.which("clang")
    if not cc:
        pytest.skip("no clang")
    d = tmp_path_factory.mktemp("inproc")
    src, out = d / "s.c", d / "s.so"
    src.write_text(_SRC)
    r = subprocess.run(
        [cc, "-shared", "-fPIC", "-o", str(out), str(src)], capture_output=True, text=True
    )
    if r.returncode != 0:
        pytest.skip(f"build failed: {r.stderr[:300]}")
    return str(out)


@pytest.fixture(
    params=[{"direct": True}, {"direct_lite": True, "capture_stderr": True}],
    ids=["direct", "direct_lite"],
)
def runner(so, request):
    r = InProcessRunner(so, "f", timeout=_DEADLINE_S, **request.param)
    yield r
    r.stop()


class TestInprocessTimeoutStderr:
    """A sanitizer report written before the deadline was replaced by "timeout"."""

    def test_regression_report_survives_timeout(self, runner):
        rc, err = runner.run_one(b"H")

        assert rc == _TIMEOUT_RC
        assert _REPORT in err

    def test_silent_hang_keeps_sentinel(self, runner):
        """Falsification: a target that wrote nothing is still a plain timeout.

        The text is "timeout" unless the host logged to fd 2 during the call
        (the one-time shared-heap warning), so only the report's absence is pinned.
        """
        rc, err = runner.run_one(b"S")

        assert rc == _TIMEOUT_RC
        assert err
        assert _REPORT not in err

    def test_report_does_not_leak_into_next_run(self, runner):
        """Adversarial: the timed-out run's stderr must not show up one exec later."""
        runner.run_one(b"H")

        assert runner.run_one(b"A") == (0, "")


class TestPersistentLoaderTempFiles:
    """Each hang restart left a ``fuzz_persist_*.py`` and a ``fuzz_child_*.pid`` in the temp dir."""

    _HANG_SRC = "int f(const unsigned char *d, unsigned long n) { if (n && d[0] == 'H') for (;;); return 0; }"
    _HANGS = 2

    @pytest.fixture
    def loader(self, tmp_path, monkeypatch):
        from fuzzer_tool.adapters.persistent_subprocess import PersistentLoader

        cc = shutil.which("clang")
        if not cc:
            pytest.skip("no clang")
        src, out = tmp_path / "h.c", tmp_path / "h.so"
        src.write_text(self._HANG_SRC)
        r = subprocess.run(
            [cc, "-shared", "-fPIC", "-o", str(out), str(src)], capture_output=True, text=True
        )
        if r.returncode != 0:
            pytest.skip(f"build failed: {r.stderr[:300]}")

        # Private temp dir: the count below sees this loader's files only.
        tmp = tmp_path / "tmp"
        tmp.mkdir()
        monkeypatch.setattr("tempfile.tempdir", str(tmp))
        pl = PersistentLoader(str(out), "f", timeout=0.5)
        yield pl, tmp
        pl.stop()

    @staticmethod
    def _files(tmp):
        return sorted(p.name.split("_")[1] for p in tmp.iterdir() if p.name.startswith("fuzz_"))

    def test_regression_hangs_do_not_accumulate_files(self, loader):
        pl, tmp = loader
        assert pl.start()
        for _ in range(self._HANGS):
            assert pl.run_one(b"H")[0] == _TIMEOUT_RC

        assert pl.run_one(b"A")[0] == 0
        # One live loader: at most one script and one pid file, whatever the hang count.
        files = self._files(tmp)
        assert "persist" in files
        assert len(files) == len(set(files))

    def test_regression_stop_removes_all(self, loader):
        pl, tmp = loader
        assert pl.start()
        pl.run_one(b"H")
        pl.stop()

        assert self._files(tmp) == []


class TestPersistentLoaderCollected:
    """The drain thread's bound-method target pinned the loader: ``__del__`` never ran."""

    def test_regression_unstopped_loader_is_collected(self, tmp_path):
        import gc
        import weakref

        from fuzzer_tool.adapters.persistent_subprocess import PersistentLoader

        cc = shutil.which("clang")
        if not cc:
            pytest.skip("no clang")
        src, out = tmp_path / "f.c", tmp_path / "f.so"
        src.write_text("int f(const unsigned char *d, unsigned long n) { return 0; }")
        r = subprocess.run(
            [cc, "-shared", "-fPIC", "-o", str(out), str(src)], capture_output=True, text=True
        )
        if r.returncode != 0:
            pytest.skip(f"build failed: {r.stderr[:300]}")

        loader = PersistentLoader(str(out), "f", timeout=1)
        assert loader.start()
        assert loader.run_one(b"A")[0] == 0
        proc, ref = loader._proc, weakref.ref(loader)

        del loader
        gc.collect()

        assert ref() is None
        assert proc.wait(timeout=5) is not None  # __del__ -> stop() ended the loader
