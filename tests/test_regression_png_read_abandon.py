"""Regression: an abandoned png_read exec (guard crash/timeout jump) leaked or double freed.

Two bugs, both reached when the shim's guard jumps out of ``fuzz_png``:
    - the input went through ``tmpfile()``: each jump leaked a FILE and its fd,
      so after RLIMIT_NOFILE jumps every exec returned 0 without parsing;
    - the row buffer was freed before ``_row_ptr`` was cleared: a jump between
      left it dangling and the next exec's libpng error path freed it again.

The real target is built against system libpng. Its ``free``, ``malloc``,
``png_read_info`` and ``png_read_row`` calls are redirected (``#define`` after
the ``-include``'d shim, so the shim's own calls are untouched) to test hooks
that shadow-check frees and raise SIGSEGV at exact points, keyed on width:
    CRASH_W     after png_read_info              (abandoned holding the input)
    FREE_W      right after the row is freed     (between free and clear)
    ROW_W       in the first png_read_row        (abandoned holding the row)
"""

from __future__ import annotations

import signal
import struct
import subprocess
import textwrap
import zlib
from pathlib import Path

import pytest

from tests.conftest import requires_clang

ROOT = Path(__file__).resolve().parents[1]
SHIM = ROOT / "src/fuzzer_tool/adapters/afl_shim.c"
TARGET = ROOT / "targets/png_read.c"
TIMEOUT_US = 2_000_000
HANG_S = 60
DONE = 0  # fuzz_png: parsed
PNG_ERR = 1  # fuzz_png: libpng error path
CRASH = -signal.SIGSEGV
DOUBLE_FREE = -signal.SIGABRT  # the shadow check's verdict
CRASH_W, FREE_W, ROW_W, OK_W = 13, 14, 15, 16
ABANDONS = 40
PNG_SIG = b"\x89PNG\r\n\x1a\n"
_REDIRECT = """
void t_free(void *);
void *t_malloc(size_t);
#define free t_free
#define malloc t_malloc
#define png_read_info t_read_info
#define png_read_row t_read_row
"""

_HOOKS = f"""
#include <png.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
#define SHADOW 64
int t_mallocs, t_frees;
static void *freed[SHADOW];
static int n_freed, crash_after_free, crash_in_row;

void *t_malloc(size_t n) {{
    void *p = malloc(n);
    for (int i = 0; i < SHADOW; i++) if (freed[i] == p) freed[i] = NULL;
    t_mallocs += p != NULL;
    return p;
}}

void t_free(void *p) {{
    if (!p) return;
    for (int i = 0; i < SHADOW; i++)
        if (freed[i] == p) {{ write(2, "double free\\n", 12); raise(SIGABRT); }}
    free(p);
    t_frees++;
    freed[n_freed++ % SHADOW] = p;
    if (crash_after_free) {{ crash_after_free = 0; raise(SIGSEGV); }}
}}

void t_read_info(png_structp p, png_infop i) {{
    png_read_info(p, i);
    png_uint_32 w = png_get_image_width(p, i);
    if (w == {CRASH_W}) raise(SIGSEGV);
    crash_after_free = w == {FREE_W};
    crash_in_row = w == {ROW_W};
}}

void t_read_row(png_structp p, png_bytep row, png_bytep dsp) {{
    if (crash_in_row) {{ crash_in_row = 0; raise(SIGSEGV); }}
    png_read_row(p, row, dsp);
}}
"""

_HOST = """
#include <dirent.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef int (*entry_t)(const uint8_t *, size_t);
static int fds(void) {
    int n = 0; DIR *d = opendir("/proc/self/fd"); struct dirent *e;
    while ((e = readdir(d))) n++;
    closedir(d);
    return n;
}
int main(int argc, char **argv) {
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { puts(dlerror()); return 90; }
    entry_t e = (entry_t)dlsym(h, "fuzz_shm_run");
    int (*gt)(entry_t, const uint8_t *, size_t, uint64_t) = dlsym(h, "__afl_guarded_call_timeout");
    int fd0 = fds();
    for (int i = 3; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        static uint8_t b[1 << 16];
        size_t n = fread(b, 1, sizeof b, f);
        fclose(f);
        printf("%d\\n", gt(e, b, n, (uint64_t)atoll(argv[2])));
    }
    printf("fds %d\\n", fds() - fd0);
    printf("mallocs %d frees %d\\n", *(int *)dlsym(h, "t_mallocs"), *(int *)dlsym(h, "t_frees"));
    return 0;
}
"""


def _chunk(kind: bytes, data: bytes, crc_xor: int = 0) -> bytes:
    crc = (zlib.crc32(kind + data) ^ crc_xor) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def _png(width: int, height: int = 2, bad_ihdr: bool = False) -> bytes:
    """8-bit grey; ``bad_ihdr`` breaks the IHDR CRC (libpng error path)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = b"".join(b"\0" + bytes(width) for _ in range(height))
    return (
        PNG_SIG
        + _chunk(b"IHDR", ihdr, crc_xor=1 if bad_ihdr else 0)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _cc(args: list[str]) -> None:
    r = subprocess.run(["clang", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


def _build(d: Path, target_text: str) -> Path:
    target = _REDIRECT + target_text
    for name, text in (("hooks.c", _HOOKS), ("host.c", _HOST), ("t.c", target)):
        (d / name).write_text(textwrap.dedent(text))
    _cc(["-O1", str(d / "host.c"), "-o", str(d / "host"), "-ldl"])
    _cc(["-O1", "-fPIC", "-c", str(d / "hooks.c"), "-o", str(d / "hooks.o")])
    _cc([
        "-O1", "-shared", "-fPIC", "-Werror=return-type", "-include", str(SHIM), str(d / "t.c"),
        str(d / "hooks.o"), "-o", str(d / "t.so"), "-lpng", "-lz", "-ldl", "-lpthread", "-lrt",
    ])  # fmt: skip
    for w in (CRASH_W, FREE_W, ROW_W, OK_W):
        (d / f"w{w}.png").write_bytes(_png(w))
    (d / "bad.png").write_bytes(_png(OK_W, bad_ihdr=True))
    return d


@pytest.fixture(scope="module")
def build(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("png_abandon"), TARGET.read_text())


def _run(d: Path, names: list[str]) -> tuple[list[int], int, int, int]:
    """Return codes, fd delta, target mallocs, target frees."""
    cmd = [str(d / "host"), str(d / "t.so"), str(TIMEOUT_US), *(str(d / n) for n in names)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=HANG_S)
    assert r.returncode == 0, r.stdout + r.stderr[-500:]
    *rcs, fd_line, mem_line = r.stdout.split("\n")[:-1]
    _, mallocs, _, frees = mem_line.split()
    return [int(x) for x in rcs], int(fd_line.split()[1]), int(mallocs), int(frees)


@requires_clang
def test_control_valid_and_error(build):
    rcs, fds, mallocs, frees = _run(build, [f"w{OK_W}.png", "bad.png", f"w{OK_W}.png"])
    assert rcs == [DONE, PNG_ERR, DONE]
    assert (fds, mallocs - frees) == (0, 0)


@requires_clang
def test_regression_png_read_fd_leak(build):
    """Each abandoned exec leaked a tmpfile FILE + fd."""
    rcs, fds, _, _ = _run(build, [f"w{CRASH_W}.png"] * ABANDONS + [f"w{OK_W}.png"])
    assert rcs == [CRASH] * ABANDONS + [DONE]
    assert fds == 0


@requires_clang
def test_regression_png_read_row_double_free(build):
    """A jump between free(row) and the clear: the next error path freed it again."""
    rcs, _, mallocs, frees = _run(build, [f"w{FREE_W}.png", "bad.png"])
    assert rcs == [CRASH, PNG_ERR]
    assert mallocs == frees


@requires_clang
def test_abandoned_row_freed_next_exec(build):
    """Adversarial: rows of abandoned execs are reclaimed, never freed twice."""
    names = [f"w{ROW_W}.png", "bad.png", f"w{ROW_W}.png", f"w{ROW_W}.png", f"w{OK_W}.png"]
    rcs, fds, mallocs, frees = _run(build, names)
    assert rcs == [CRASH, PNG_ERR, CRASH, CRASH, DONE]
    assert (fds, mallocs - frees) == (0, 0)


@requires_clang
def test_free_before_clear_is_caught(tmp_path):
    """Falsification: free_row freeing before the clear reopens the double free."""
    text = TARGET.read_text()
    old = "    _row_ptr = NULL;\n    free(row);\n"
    assert text.count(old) == 1
    d = _build(tmp_path, text.replace(old, "    free(row);\n    _row_ptr = NULL;\n"))
    assert _run(d, [f"w{FREE_W}.png", "bad.png"])[0] == [CRASH, DOUBLE_FREE]
