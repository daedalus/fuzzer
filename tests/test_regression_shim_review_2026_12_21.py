"""Shim review of 2026-12-21: four bugs in afl_shim.c / ijon.h.

1. strncmp-family cmplog records carried the bytes after the NUL.
2. ijon_disable_feedback() left the synthetic channels recording.
3. A SIMD probe that lost the claim race dropped the edge with slots free.
4. An IJON annotation in a file with a path over 100 characters added guards.
"""

from __future__ import annotations

import subprocess

import pytest

from fuzzer_tool.adapters.shm import ShmCoverage
from tests.conftest import requires_clang
from tests.test_regression_shim_audit import SHIM, _build, _clean_env
from tests.test_shim_simd_probe import Isa, _avx2_host

MAX_OPERAND = 64  # CMPLOG_MAX_OPERAND

# ── 1. strncmp / strncasecmp / wcsncmp stop at the NUL ────────────────

_STRN_SRC = r"""
#include <string.h>
#include <strings.h>
#include <wchar.h>
#include <stdlib.h>
#define CAP 96
static char a[CAP] __attribute__((aligned(4096))), b[CAP] __attribute__((aligned(4096)));
static wchar_t wa[CAP] __attribute__((aligned(4096))), wb[CAP] __attribute__((aligned(4096)));

/* argv: fn, string a, string b, n, calls. The tail after each NUL changes per call. */
int main(int argc, char **argv) {
    size_t n = strtoul(argv[4], NULL, 0);
    volatile int sink = 0;
    for (int i = 0; i < atoi(argv[5]); i++) {
        for (int j = 0; j < CAP; j++) {
            a[j] = (char)(1 + (i + j) % 100);
            b[j] = (char)(1 + (i * 3 + j) % 100);
            wa[j] = 1 + i + j;
            wb[j] = 2 + i * 3 + j;
        }
        for (size_t j = 0; j <= strlen(argv[2]); j++) wa[j] = a[j] = argv[2][j];
        for (size_t j = 0; j <= strlen(argv[3]); j++) wb[j] = b[j] = argv[3][j];
        switch (argv[1][0]) {
        case 'n': sink = strncmp(a, b, n); break;
        case 'c': sink = strncasecmp(a, b, n); break;
        case 'w': sink = wcsncmp(wa, wb, n); break;
        case 's': sink = strcmp(a, b); break;
        }
    }
    (void)sink;
    return 0;
}
"""


@pytest.fixture(scope="module")
def strn_exe(tmp_path_factory):
    return _build(
        tmp_path_factory.mktemp("strn"), _STRN_SRC, "-D__AFL_CMPLOG=1", "-fno-builtin"
    )  # fmt: skip


def _operands(exe, tmp_path, fn: str, a: str, b: str, n: int, calls: int) -> list[tuple]:
    """(operand a, operand b) of every record this program's compare logged."""
    log = tmp_path / "cmp.log"
    env = _clean_env(_CMPLOG_OUT=str(log))
    argv = [str(exe), fn, a, b, str(n), str(calls)]
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    recs = [ln.split() for ln in log.read_text().splitlines() if ln.startswith("CMP ")]
    return [(bytes.fromhex(p[1]), bytes.fromhex(p[2])) for p in recs]


def _wide(s: bytes) -> bytes:
    return b"".join(bytes([c, 0, 0, 0]) for c in s)


@requires_clang
@pytest.mark.parametrize("fn", ["strcmp", "ncmp", "casecmp", "wcsncmp"])
def test_regression_strncmp_logs_nothing_past_nul(strn_exe, tmp_path, fn):
    """Junk after the NUL made each call a distinct record. strcmp is the control."""
    want = (b"GET\0", b"PUT\0")
    if fn == "wcsncmp":
        want = (_wide(want[0]), _wide(want[1]))
    got = _operands(strn_exe, tmp_path, fn, "GET", "PUT", 16, calls=50)
    assert got == [want]


@requires_clang
@pytest.mark.parametrize("fn", ["ncmp", "casecmp", "wcsncmp"])
def test_falsify_strncmp_without_nul_keeps_n_bytes(strn_exe, tmp_path, fn):
    """No NUL inside n: the cut must not shorten the operand."""
    want = (b"GETX", b"PUTY")
    if fn == "wcsncmp":
        want = (_wide(want[0]), _wide(want[1]))
    assert _operands(strn_exe, tmp_path, fn, "GETXa", "PUTYb", 4, calls=1) == [want]


@requires_clang
@pytest.mark.parametrize("fn", ["ncmp", "wcsncmp"])
@pytest.mark.parametrize("nul_in", ["a", "b"])
@pytest.mark.parametrize("at", [0, 1, 2, 6, 7, 8, 9, 15, 16, 17])
def test_adversarial_strn_nul_around_word_edges(strn_exe, tmp_path, fn, nul_in, at):
    """The scan reads 8 bytes at a time: a NUL in either side, at every lane."""
    short, full = "x" * at, "y" * 20
    a, b = (short, full) if nul_in == "a" else (full, short)
    want = [(s.encode() + b"\0")[: at + 1] for s in (a, b)]
    if fn == "wcsncmp":
        want = [_wide(w)[:MAX_OPERAND] for w in want]
    got = _operands(strn_exe, tmp_path, fn, a, b, 20, calls=1)
    assert got == ([tuple(want)] if at else [])  # empty side: no record, as strcmp


@requires_clang
@pytest.mark.parametrize("fn", ["ncmp", "wcsncmp"])
@pytest.mark.parametrize("n", [3, 4, (1 << 64) - 1])
def test_adversarial_strncmp_n_at_nul_and_unbounded(strn_exe, tmp_path, fn, n):
    """n at the last byte, at the NUL, and SIZE_MAX."""
    want = [w[: min(n, 4)] for w in (b"GET\0", b"PUT\0")]
    if fn == "wcsncmp":
        want = [_wide(w) for w in want]
    assert _operands(strn_exe, tmp_path, fn, "GET", "PUT", n, calls=1) == [tuple(want)]


# ── 2. IJON_DISABLE silences every synthetic channel ─────────────────

_CHANNELS = ("compcov_int", "compcov_mem", "vp", "dataflow", "indir", "alloc")

_MUTE_SRC = r"""
#include <stdio.h>
static uint32_t vp_on = 1;
static int global = 5;
int main(int argc, char **argv);

static int used(void) {
    int n = 0;
    for (uint32_t i = 0; i < __afl_map_size; i++) n += __afl_area[i].edge_id != 0;
    return n;
}

__attribute__((noinline)) static void fire(int ch) {
    switch (ch) {
    case 0: __afl_compcov_level = 1; __afl_cmp_refresh();
            __sanitizer_cov_trace_const_cmp4(0x41424344, 0x40424344); break;
    case 1: __afl_on_memcmp("MAGIX", "MAGIC", 5, 1, (void *)main, __AFL_CMP_MEMCMP); break;
    case 2: __afl_vp_on = &vp_on; __afl_cmp_refresh();
            __sanitizer_cov_trace_cmp1(3, 9); break;
    case 3: __sanitizer_cov_load4(&global); break;
    case 4: __sanitizer_cov_trace_pc_indir((uintptr_t)main); break;
    case 5: __afl_alloc_exe = 1; __afl_alloc_ids[7] = 0x80001234u;
            __afl_alloc_hook(NULL, 100); break;
    }
}

int main(int argc, char **argv) {
    int ch = argv[1][0] - '0';
    if (ch == 1) __afl_compcov_level = 2;
    if (argv[2][0] == '1') ijon_disable_feedback();
    for (int i = 0; i < 2; i++) {        /* 2nd pass: after ENABLE, same run */
        int before = used();
        fire(ch);
        printf("%d ", used() - before);
        ijon_enable_feedback();
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def mute_exe(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("mute"), _MUTE_SRC, "-D__AFL_CMPLOG=1")


def _new_edges(exe, channel: str, disabled: int) -> list[int]:
    cov = ShmCoverage(size=1024)
    try:
        env = _clean_env(__AFL_SHM_ID=cov.env_id, AFL_MAP_SIZE="1024")
        cov.reset_edge_map()
        argv = [str(exe), str(_CHANNELS.index(channel)), str(disabled)]
        r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        return [int(x) for x in r.stdout.split()]
    finally:
        cov.cleanup()


@requires_clang
@pytest.mark.parametrize("channel", _CHANNELS)
def test_regression_ijon_disable_mutes_synthetic_edges(mute_exe, channel):
    on = _new_edges(mute_exe, channel, disabled=0)
    assert on[0] > 0 and on[1] == 0, "control: the channel records, once per id"
    # Muted, then enabled in the same run: the marks must still be available
    # (value profile dedups per run, so a muted mark must not count as seen).
    assert _new_edges(mute_exe, channel, disabled=1) == [0, on[0]]


# ── 3. A lost claim keeps probing ─────────────────────────────────────

# Runs just before every CAS: another thread takes the slot first.
_RACE_H = r"""
static void *race_at;
static unsigned long long race_entry;
static void race(void *p) {
    if (p != race_at) return;
    race_at = 0;
    *(volatile unsigned long long *)p = race_entry;
}
#define __atomic_compare_exchange_n(p, e, d, w, s, f) \
    (race((void *)(p)), __atomic_compare_exchange_n(p, e, d, w, s, f))
"""

_RACE_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#define EDGE 777u
/* argv: run length, winner's edge id. One line per raced slot: result, EDGE's slot. */
int main(int argc, char **argv) {
    uint32_t n = (uint32_t)atoi(argv[1]), winner = (uint32_t)atoi(argv[2]);
    for (uint32_t s = 0; s < n; s++) {
        struct __afl_entry area[64] = {{0, 0}};
        for (uint32_t i = 0; i < s; i++) area[i].edge_id = 100 + i;
        race_at = &area[s];
        race_entry = (1ull << 32) | winner;
        int r = __afl_probe_run(area, 0, n, EDGE, 0), at = -1;
        for (int i = 0; i < 64; i++) if (area[i].edge_id == EDGE) at = i;
        printf("%d %d\n", r, at);
    }
    return 0;
}
"""


@pytest.fixture(
    scope="module", params=[Isa.SCALAR, Isa.SSE2, Isa.AVX2], ids=["scalar", "sse2", "avx2"]
)
def race_exe(request, tmp_path_factory):
    if request.param is Isa.AVX2 and not _avx2_host():
        pytest.skip("host has no AVX2")
    mode, flags = request.param
    d = tmp_path_factory.mktemp(f"race{mode}")
    (d / "race.h").write_text(_RACE_H)
    return _build(d, _RACE_SRC, "-include", str(d / "race.h"), f"-D__AFL_PROBE_ISA={mode}", *flags)


def _race(exe, n: int, winner: int) -> list[tuple[int, int]]:
    argv = [str(exe), str(n), str(winner)]
    r = subprocess.run(argv, env=_clean_env(), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [tuple(map(int, ln.split())) for ln in r.stdout.splitlines()]


@requires_clang
@pytest.mark.parametrize("n", [1, 2, 9, 16, 17])
def test_regression_simd_lost_claim_keeps_probing(race_exe, n):
    """Loser takes the next slot; only a full run gives up. Scalar is the control."""
    want = [(1, s + 1) for s in range(n - 1)] + [(0, -1)]
    assert _race(race_exe, n, winner=555) == want


@requires_clang
def test_adversarial_lost_claim_to_same_edge(race_exe):
    """The winner stored this very edge: count it there, never twice."""
    assert _race(race_exe, 16, winner=777) == [(1, s) for s in range(16)]


# ── 4. ijon.h: the site hash never becomes guards ─────────────────────

_FOLDED, _LONGEST_FOLD, _TOO_LONG = 20, 100, 101


def _site_src(path_len: int, body: str) -> str:
    path = "p" * (path_len - 2) + ".c"
    return f'#include "ijon.h"\nvolatile unsigned sink;\n#line 7 "{path}"\n{body}\n'


@requires_clang
@pytest.mark.parametrize("opt", ["O0", "O1", "O2"])
@pytest.mark.parametrize("path_len", [_FOLDED, _LONGEST_FOLD, _TOO_LONG, 300])
def test_regression_ijon_site_long_path_adds_no_guards(tmp_path, opt, path_len):
    """clang folds the FNV loop up to 100 characters; past that it was inlined."""

    def guards(stmt: str) -> int:
        src = tmp_path / "t.c"
        src.write_text(_site_src(path_len, f"void f(unsigned a) {{ {stmt} }}"))
        cc = ["clang", f"-{opt}", "-S", "-o", "-", "-fsanitize-coverage=trace-pc-guard"]
        r = subprocess.run(
            [*cc, f"-I{SHIM.parent}", str(src)], capture_output=True, text=True, check=True
        )
        # Tail calls too: "callq f" and "jmp f".
        ops = [ln.split() for ln in r.stdout.splitlines()]
        return sum(o[-1].startswith("__sanitizer_cov_trace_pc_guard") and
                   o[0][:3] in ("cal", "jmp") and "init" not in o[-1]
                   for o in ops if len(o) == 2)  # fmt: skip

    base = guards("sink = a;")
    assert base == 1, "control: f() itself is instrumented"
    assert guards("IJON_SET(a);") == base


@requires_clang
@pytest.mark.parametrize("opt", ["-O0", "-O2"])
@pytest.mark.parametrize("path_len", [_FOLDED, _LONGEST_FOLD, _TOO_LONG])
def test_falsify_ijon_site_ids_are_fnv1a_at_any_length(tmp_path, opt, path_len):
    """Both variants give the documented hash, so ids do not move at the limit."""
    h = 2166136261
    for c in b"p" * (path_len - 2) + b".c":
        h = (h ^ c) * 16777619 & 0xFFFFFFFF
    want = h ^ (7 * 0x9E3779B1 & 0xFFFFFFFF)

    src, exe = tmp_path / "id.c", tmp_path / "id"
    src.write_text(
        "#include <stdio.h>\n"
        + _site_src(path_len, 'int main(void) { printf("%u", _IJON_SITE); return 0; }')
    )
    subprocess.run(["clang", opt, f"-I{SHIM.parent}", str(src), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30).stdout
    assert int(out) == want
