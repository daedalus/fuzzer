"""fuzz_loader's direct .so timeout must not jump out of libc.

``run_direct`` timed out by SIGALRM + siglongjmp at any instruction. Landing in
glibc's allocator (or a shared ASAN runtime) left its lock held, and the next
malloc, the loader's own included, waited forever.

    no shim   the SIGALRM handler defers while the pc is in libc / libasan / vDSO
              code; a blocking syscall (sleep, read) still jumps at once
    shim      run_direct calls ``__afl_guarded_call_timeout``, whose timer
              defers the same way and also turns a crash into -sig

The control is a target that returns at once (Hard Rule 46).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from fuzzer_tool.cli.ldpreload_wrapper import _resolve_asan

_ROOT = Path(__file__).resolve().parent.parent
_LOADER = _ROOT / "src" / "fuzzer_tool" / "adapters" / "fuzz_loader.c"
_SHIM = _ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
_ENTRY = "fuzz_test"
_REPLY_TIMEOUT = 10
_BUILD_TIMEOUT = 300
_RETURNED = 7
_TIMEOUT_RC = -1
_SIGSEGV_RC = -11
_CUT = _RETURNED + 1

pytestmark = pytest.mark.skipif(not shutil.which("clang"), reason="clang missing")

_BODIES = {
    "quick": f"return {_RETURNED};",
    # Re-arm the loader's timer to 1 ms, then sit in libc's memset: the tick
    # lands there. First touch of 16 MB (~10 ms) is far past 1 ms and far
    # under the ~205 ms deferral cap; 64 MB (~40 ms idle) crossed the cap on
    # a loaded 2-vCPU CI runner and jumped. Input "C" reports whether the
    # last fill reached the end of big (_RETURNED) or was cut (_CUT).
    "memset": (
        f"if (b[0] == 'C') return big[sizeof big - 1] == 1 ? {_RETURNED} : {_RETURNED + 1};"
        " struct itimerval t = {.it_value = {.tv_usec = 1000}}; setitimer(ITIMER_REAL, &t, 0);"
        f" memset(big, 1, sizeof big); return {_RETURNED};"
    ),
    # The same fill in the target's own code: nothing defers, the tick cuts it.
    "fill": (
        f"if (b[0] == 'C') return big[sizeof big - 1] == 1 ? {_RETURNED} : {_RETURNED + 1};"
        " struct itimerval t = {.it_value = {.tv_usec = 1000}}; setitimer(ITIMER_REAL, &t, 0);"
        " for (size_t i = 0; i < sizeof big; i++) ((volatile char *)big)[i] = 1;"
        f" return {_RETURNED};"
    ),
    # Blocked in a syscall: no lock held, so the timeout must still cut it.
    "sleep": f"usleep(300000); return {_RETURNED};",
    "spin": "for (volatile int i = 0;; i++) {} return 0;",
    "crash": "return *(volatile int *)0;",
    # Holds a stdio FILE lock across the deadline. "L": lock, sleep, unlock;
    # "K": lock and spin, never unlocking; "T": another thread writes to it
    # (blocks forever on a lock a jump leaked). Anything else returns.
    "stdio": (
        'if (!f) f = fopen("/dev/null", "w");'
        f" if (b[0] == 'L') {{ flockfile(f); usleep(100000); funlockfile(f); return {_RETURNED}; }}"
        " if (b[0] == 'K') { flockfile(f); for (volatile int i = 0;; i++) {} }"
        " if (b[0] == 'T') { pthread_t t; pthread_create(&t, 0, put, f); pthread_join(t, 0); }"
        f" return {_RETURNED};"
    ),
    # Fills one ASAN size class and frees it: refills and releases to the OS
    # run under that class's region mutex (tests/test_regression_timeout_in_asan_allocator.py).
    # Input "Q" churns once and returns.
    "churn": (
        f"if (n && b[0] == 'Q') {{ churn(); return {_RETURNED}; }} for (;;) churn(); return 0;"
    ),
}
_PRELUDE = (
    "#include <stddef.h>\n#include <stdlib.h>\n#include <string.h>\n#include <unistd.h>\n"
    "#include <sys/time.h>\nchar big[16 << 20];  /* exported: memset is no dead store */\n"
    "#include <stdio.h>\n#include <pthread.h>\nstatic FILE *f;\n"
    "static void *put(void *a) { fputc('x', (FILE *)a); fflush((FILE *)a); return 0; }\n"
    "enum { N = 4096 }; static void *p[N];\n"
    "static void churn(void) { for (int i = 0; i < N; i++) p[i] = malloc(1312);"
    " for (int i = 0; i < N; i++) free(p[i]); }\n"
)
_CHURN_RUNS = 200  # the shim's test: 50 hung 6 of 6 runs before its fix
_CHURN_TIMEOUT = "0.002"
_CHURN_REPLY_TIMEOUT = 120  # worst case ~205 ms of deferral per run
_TAIL_TIMEOUT = 5


def _target(tmp: Path, body: str, shim: bool, asan: bool = False) -> Path:
    src = tmp / f"{body}.c"
    src.write_text(
        _PRELUDE
        + f"int {_ENTRY}(const unsigned char *b, size_t n) {{ (void)b; (void)n; {_BODIES[body]} }}\n"
    )
    so = tmp / f"{body}{'_shim' if shim else ''}.so"
    cmd = ["clang", "-O1", "-shared", "-fPIC", "-o", str(so), str(src)]
    if asan:
        cmd += ["-O0", "-fno-builtin", "-fsanitize=address", "-lasan"]
    if shim:
        cmd += ["-include", str(_SHIM), "-ldl", "-lpthread", "-lrt"]
    subprocess.run(cmd, check=True, timeout=_BUILD_TIMEOUT)
    return so


@pytest.fixture(scope="module")
def loader(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("loader") / "fuzz_loader"
    subprocess.run(
        ["clang", "-O2", "-o", str(out), str(_LOADER), "-ldl"], check=True, timeout=_BUILD_TIMEOUT
    )
    return out


def _runs(
    loader: Path,
    so: Path,
    timeout: str,
    n: int,
    tail: bytes = b"",
    env: dict[str, str] | None = None,
    reply_timeout: float = _REPLY_TIMEOUT,
) -> list[str]:
    """INIT, *n* RUNs of growing length (each reallocates in the loader), then *tail*."""
    body = b"".join(f"RUN {i + 1}\n".encode() + b"A" * (i + 1) for i in range(n))
    if tail:
        # Generous deadline: only a held lock, not a slow run, times it out.
        body += f"TIMEOUT {_TAIL_TIMEOUT}\nRUN {len(tail)}\n".encode() + tail
    return _session(loader, so, timeout, body, env, reply_timeout)


def _send(loader: Path, so: Path, timeout: str, payloads: list[bytes]) -> list[int]:
    """One RUN per payload; the RC of each."""
    body = b"".join(f"RUN {len(p)}\n".encode() + p for p in payloads)
    return [_rc(r) for r in _session(loader, so, timeout, body, None, _REPLY_TIMEOUT)]


def _session(
    loader: Path,
    so: Path,
    timeout: str,
    body: bytes,
    env: dict[str, str] | None,
    reply_timeout: float,
) -> list[str]:
    """INIT, *body*, QUIT; the RC lines."""
    inp = so.parent / "in.bin"
    p = subprocess.Popen(
        [str(loader)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    script = f"INIT {so} {_ENTRY} {inp} {timeout}\n".encode() + body + b"QUIT\n"
    try:
        out, _ = p.communicate(script, timeout=reply_timeout)
    finally:
        p.kill()
        p.wait()
    return [ln for ln in out.decode().splitlines() if ln.startswith("RC ")]


def _rc(line: str) -> int:
    return int(line.split()[1])


@pytest.mark.parametrize("shim", [False, True], ids=["plain", "shim"])
def test_control_quick_target_returns(loader, tmp_path, shim):
    rcs = _runs(loader, _target(tmp_path, "quick", shim), "5", 3)
    assert [_rc(r) for r in rcs] == [_RETURNED] * 3


def test_control_fill_in_target_code_is_cut(loader, tmp_path):
    """Control for the probe: a fill the tick may cut reads back as cut."""
    so = _target(tmp_path, "fill", shim=False)
    assert _send(loader, so, "5", [b"A", b"C"]) == [_TIMEOUT_RC, _CUT]


def test_regression_fuzz_loader_defers_in_libc(loader, tmp_path):
    """A SIGALRM landing in libc code must not jump: memset runs to its end.

    The run's own RC is not the probe. The deadline has passed by the time
    memset returns, and the 50 us re-tick is still armed: a runner that
    preempts the target between memset's return and the loader's disarm
    lands the tick in target code, a legal jump (RC -1, 5 of 500 on one busy
    CPU). Whether memset finished is what the deferral guarantees."""
    so = _target(tmp_path, "memset", shim=False)
    first, check = _send(loader, so, "5", [b"A", b"C"])
    assert first in (_RETURNED, _TIMEOUT_RC)
    assert check == _RETURNED


# A tick that lands in the loader's own disarm: setitimer is libc code, so
# the deferral took it for the target in libc and re-armed 50 us past the
# disarm; the restored SIG_DFL then killed the loader with SIGALRM (3 of 400
# memset runs on one busy CPU). The interposer delivers that tick every time.
_LATE_TICK = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <sys/time.h>
typedef int (*setitimer_fn)(__itimer_which_t, const struct itimerval *, struct itimerval *);
int setitimer(__itimer_which_t which, const struct itimerval *nv, struct itimerval *ov) {
    static setitimer_fn real;
    if (!real) real = (setitimer_fn)dlsym(RTLD_NEXT, "setitimer");
    int r = real(which, nv, ov);
    if (which == ITIMER_REAL && nv && !nv->it_value.tv_sec && !nv->it_value.tv_usec)
        raise(SIGALRM);   /* delivered inside libc, after the disarm */
    return r;
}
"""
_LATE_TICK_RUNS = 3
_LATE_TICK_PAUSE = 0.005  # 100x the 50 us re-tick


def _late_tick_env(tmp: Path) -> dict[str, str]:
    src = tmp / "late_tick.c"
    src.write_text(_LATE_TICK)
    so = tmp / "late_tick.so"
    subprocess.run(
        ["clang", "-O1", "-shared", "-fPIC", "-o", str(so), str(src), "-ldl"],
        check=True,
        timeout=_BUILD_TIMEOUT,
    )
    return {**os.environ, "LD_PRELOAD": str(so)}


def _paced(loader: Path, so: Path, n: int, env: dict[str, str]) -> list[int]:
    """INIT, then *n* one-byte RUNs, each sent only after the last reply and a
    pause: the loader idles in read() between runs, as under a real driver,
    so a stray re-arm fires there instead of being replaced by the next arm."""
    p = subprocess.Popen(
        [str(loader)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    assert p.stdin and p.stdout
    rcs: list[int] = []
    try:
        # A dead loader is the finding: rcs keeps what it answered first.
        with contextlib.suppress(BrokenPipeError):
            p.stdin.write(f"INIT {so} {_ENTRY} {so.parent / 'in.bin'} 5\n".encode())
            for _ in range(n):
                p.stdin.write(b"RUN 1\nA")
                p.stdin.flush()
                for line in iter(p.stdout.readline, b""):
                    if line.startswith(b"RC "):
                        rcs.append(_rc(line.decode()))
                        break
                else:
                    break  # EOF: the loader died
                time.sleep(_LATE_TICK_PAUSE)
    finally:
        p.kill()
        p.wait()
        with contextlib.suppress(BrokenPipeError):
            p.stdin.close()
        p.stdout.close()
    return rcs


def test_control_paced_session_without_late_tick(loader, tmp_path):
    so = _target(tmp_path, "quick", shim=False)
    assert _paced(loader, so, _LATE_TICK_RUNS, dict(os.environ)) == [_RETURNED] * _LATE_TICK_RUNS


def test_regression_tick_in_disarm_does_not_kill_loader(loader, tmp_path):
    """A tick delivered in the loader's disarm, after the target returned, is spent."""
    so = _target(tmp_path, "quick", shim=False)
    rcs = _paced(loader, so, _LATE_TICK_RUNS, _late_tick_env(tmp_path))
    assert rcs == [_RETURNED] * _LATE_TICK_RUNS


def test_blocked_syscall_still_times_out(loader, tmp_path):
    """A sleep holds no lock: it is cut at the deadline, not woken by a deferral."""
    rcs = _runs(loader, _target(tmp_path, "sleep", shim=False), "0.02", 2)
    assert [_rc(r) for r in rcs] == [_TIMEOUT_RC] * 2


def test_plain_spin_still_times_out(loader, tmp_path):
    """Deferral must not cost the timeout: a hang in target code still ends."""
    rcs = _runs(loader, _target(tmp_path, "spin", shim=False), "0.02", 3)
    assert [_rc(r) for r in rcs] == [_TIMEOUT_RC] * 3


def _asan_env() -> dict[str, str]:
    rt = _resolve_asan()
    if rt is None:
        pytest.skip("libasan not installed")
    drop = ("__AFL_", "AFL_", "ASAN_OPTIONS", "LD_PRELOAD", "FUZZER_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env["LD_PRELOAD"] = str(rt)
    env["ASAN_OPTIONS"] = "detect_leaks=0:verify_asan_link_order=0"
    return env


def _churn(loader: Path, tmp: Path) -> list[int]:
    so = _target(tmp, "churn", shim=False, asan=True)
    rcs = _runs(
        loader,
        so,
        _CHURN_TIMEOUT,
        _CHURN_RUNS,
        tail=b"Q",
        env=_asan_env(),
        reply_timeout=_CHURN_REPLY_TIMEOUT,
    )
    return [_rc(r) for r in rcs]


def test_asan_allocator_timeouts_never_wedge(loader, tmp_path):
    """Adversarial: timeouts land in ASAN's allocator; malloc must still work after.

    A jump holding the region mutex does not hang the loader outright: the
    next run blocks on it and times out too. The final run churns once under a
    5 s deadline, so a wedged allocator shows as -1 instead of the return value.
    """
    assert _churn(loader, tmp_path) == [_TIMEOUT_RC] * _CHURN_RUNS + [_RETURNED]


def test_regression_fuzz_loader_stdio_lock_held(loader, tmp_path):
    """No jump while a FILE lock is held: another thread can still write to it."""
    so = _target(tmp_path, "stdio", shim=False)
    assert _send(loader, so, "0.02", [b"L", b"T"]) == [_RETURNED] * 2


def test_stdio_lock_held_forever_still_times_out(loader, tmp_path):
    """Adversarial: a lock never released is jumped out of after the stdio cap."""
    so = _target(tmp_path, "stdio", shim=False)
    assert _send(loader, so, "0.02", [b"K", b"Q"]) == [_TIMEOUT_RC, _RETURNED]


def test_regression_fuzz_loader_uses_shim_guard(loader, tmp_path):
    """With the shim a crash is reported, not fatal to the loader."""
    rcs = _runs(loader, _target(tmp_path, "crash", shim=True), "5", 2)
    assert [_rc(r) for r in rcs] == [_SIGSEGV_RC] * 2


def test_shim_spin_times_out_and_loader_survives(loader, tmp_path):
    rcs = _runs(loader, _target(tmp_path, "spin", shim=True), "0.02", 3)
    assert [_rc(r) for r in rcs] == [_TIMEOUT_RC] * 3


def _reverted_loader(tmp: Path, old: str, new: str) -> Path:
    c = _LOADER.read_text()
    assert c.count(old) == 1, old
    src = tmp / "fuzz_loader.c"
    src.write_text(c.replace(old, new))
    out = tmp / "fuzz_loader_reverted"
    subprocess.run(["clang", "-O2", "-o", str(out), str(src), "-ldl"], check=True)
    return out


def test_jump_without_deferral_is_caught(tmp_path):
    """Falsification: without the deferral the handler jumps out of memset."""
    loader = _reverted_loader(
        tmp_path,
        "long tick_us = defer_tick(uc);",
        "long tick_us = 0;",
    )
    so = _target(tmp_path, "memset", shim=False)
    assert _send(loader, so, "5", [b"A", b"C"]) == [_TIMEOUT_RC, _CUT]


def test_spent_tick_gate_removed_is_caught(tmp_path):
    """Falsification: without the in_target gate the late tick kills the loader."""
    loader = _reverted_loader(
        tmp_path,
        "    if (!in_target) return;",
        "",
    )
    so = _target(tmp_path, "quick", shim=False)
    rcs = _paced(loader, so, _LATE_TICK_RUNS, _late_tick_env(tmp_path))
    assert rcs == [_RETURNED]


def test_stdio_check_removed_is_caught(tmp_path):
    """Falsification: without the FILE-lock check the jump leaks it; the writer wedges."""
    loader = _reverted_loader(
        tmp_path,
        "    if (holds_stdio_lock())\n        return ++stdio_deferred",
        "    if (0)\n        return ++stdio_deferred",
    )
    so = _target(tmp_path, "stdio", shim=False)
    assert _send(loader, so, "0.02", [b"L", b"T"]) == [_TIMEOUT_RC] * 2


def test_unbound_guard_is_caught(tmp_path):
    """Falsification: without the shim guard a crash kills the loader (no reply)."""
    loader = _reverted_loader(
        tmp_path,
        '    target_guard = (guard_fn)dlsym(handle, "__afl_guarded_call_timeout");\n',
        "",
    )
    assert _runs(loader, _target(tmp_path, "crash", shim=True), "5", 1) == []


# Drives defer_tick with a forged context: pc on a real `syscall` instruction
# inside libc (glibc's syscall() wrapper), RAX = the pending syscall number.
# Prints one line per number: "<nr> <tick_us>" (0 = jump now).
_PROBE = r"""
#include <sys/syscall.h>
static long probe(long nr, long arg2) {
    const uint8_t *p = (const uint8_t *)&syscall;
    while (!(p[0] == 0x0f && p[1] == 0x05)) p++;   /* first syscall insn */
    ucontext_t uc = {0};
    uc.uc_mcontext.gregs[REG_RIP] = (greg_t)p;
    uc.uc_mcontext.gregs[REG_RAX] = nr;
    uc.uc_mcontext.gregs[REG_RSI] = arg2;   /* futex op / second argument */
    libc_deferred = 0;
    return defer_tick(&uc);
}
int main(void) {
    map_runtime_spans();
    long nrs[] = {SYS_mmap, SYS_munmap, SYS_madvise, SYS_futex, SYS_read, SYS_restart_syscall};
    /* SYS_futex twice: op 0 (FUTEX_WAIT, parks) and op 1 (FUTEX_WAKE, fast). */
    long ops[] = {0, 0, 0, 0, 1, 0, 0};
    for (unsigned i = 0; i < sizeof nrs / sizeof *nrs; i++)
        printf("%ld %ld\n", nrs[i], probe(nrs[i], ops[i]));
    printf("%ld %ld\n", SYS_futex, probe(SYS_futex, 1));
    return 0;
}
"""
_ALLOCATOR_NRS = ("SYS_mmap", "SYS_munmap", "SYS_madvise")  # issued under ASAN's region mutex
_BLOCKING_NRS = ("SYS_read", "SYS_restart_syscall")  # a parked wait: no lock
# futex is op-aware (PR #568 review): WAIT parks, WAKE is a fast call.
_FUTEX_WAIT_NR, _FUTEX_WAKE_NR = "SYS_futex_wait", "SYS_futex_wake"


def _probe_ticks(tmp: Path) -> dict[str, int]:
    """defer_tick's answer, per syscall name, with the pc on libc's syscall insn."""
    src = tmp / "probe.c"
    src.write_text(f'#define main loader_main\n#include "{_LOADER}"\n#undef main\n{_PROBE}')
    exe = tmp / "probe"
    subprocess.run(["clang", "-O0", "-o", str(exe), str(src), "-ldl"], check=True)
    out = subprocess.run(
        [str(exe)], capture_output=True, text=True, check=True, timeout=_REPLY_TIMEOUT
    )
    ticks = [int(ln.split()[1]) for ln in out.stdout.splitlines()]
    return dict(
        # _PROBE's print order: allocator, FUTEX_WAIT, blocking, FUTEX_WAKE last.
        zip(
            _ALLOCATOR_NRS + (_FUTEX_WAIT_NR,) + _BLOCKING_NRS + (_FUTEX_WAKE_NR,),
            ticks,
            strict=True,
        )
    )


@pytest.mark.skipif(os.uname().machine != "x86_64", reason="forges an x86_64 ucontext")
def test_regression_jump_before_mmap(tmp_path):
    """A tick landing just before ASAN's mmap/madvise must defer, not jump.

    The pc sits on the syscall instruction both when the kernel rewinds a
    blocked wait for restart and when the tick lands just before a fast
    syscall. Jumping there leaked ASAN's region mutex (2/40 wedged sessions
    of test_asan_allocator_timeouts_never_wedge, each after a jump on mmap).
    """
    ticks = _probe_ticks(tmp_path)

    # Control (Hard Rule 46): a restarted blocking wait still jumps at once.
    assert {nr: ticks[nr] for nr in _BLOCKING_NRS} == dict.fromkeys(_BLOCKING_NRS, 0)
    assert all(ticks[nr] > 0 for nr in _ALLOCATOR_NRS), ticks
    # Futex is op-aware: a parked FUTEX_WAIT jumps, a fast FUTEX_WAKE (the
    # probe's RSI distinguishes them) defers like the allocator calls.
    assert ticks[_FUTEX_WAIT_NR] == 0, ticks
    assert ticks[_FUTEX_WAKE_NR] > 0, ticks
