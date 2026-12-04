"""Regression: two workers' exit() raced through one guarded call.

The owner's exit handler cleared ``__afl_exit_pending`` and jumped to the
landing; until the landing restored ``__afl_guard_jmp`` a second worker's
exit() won the CAS from 0, signalled the owner, and the landing ran again
with the second code replacing the first.

Forced, not timed: the shim calls the harness's ``landing_hook`` at the top
of the landing (``-D__AFL_TEST_LANDING_HOOK``); on the first landing the hook
starts worker B, whose exit() falls inside the window.
"""

from __future__ import annotations

import pytest

from tests.conftest import requires_clang
from tests.test_regression_shim_audit import _build
from tests.test_regression_shim_second_pass import _run_driver

A_STATUS = 5
B_STATUS = 7
OK_LEN = 2

_SRC = """
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <pthread.h>

/* Pure spin bound (no libc: the exit handler defers inside libc). */
#define SPIN_MAX 4000000000ULL

static volatile int landings, b_done, race_on;

static void b_cleanup(void *a) { (void)a; __atomic_store_n(&b_done, 1, __ATOMIC_SEQ_CST); }

/* pthread_exit (the shim's end for a worker) runs the cleanup. */
static void *exit_b(void *a) {
    pthread_cleanup_push(b_cleanup, 0);
    exit((int)(intptr_t)a);
    pthread_cleanup_pop(0);
    return 0;
}

static void *exit_a(void *a) { exit((int)(intptr_t)a); return 0; }

/* First landing of a race call: B exits inside the window, wait for its end. */
void landing_hook(int code) {
    (void)code;
    landings++;
    if (!race_on || landings > 1) return;
    pthread_t t;
    pthread_create(&t, 0, exit_b, (void *)(intptr_t)@B@);
    for (unsigned long long i = 0; i < SPIN_MAX && !__atomic_load_n(&b_done, __ATOMIC_SEQ_CST); i++)
        __asm__ volatile("" ::: "memory");
}

static int run_a(size_t n) {
    landings = 0;
    b_done = 0;
    pthread_t t;
    pthread_create(&t, 0, exit_a, (void *)(intptr_t)n);
    pthread_join(t, 0);
    return 99;
}

int race_entry(const uint8_t *d, size_t n) { (void)d; race_on = 1; return run_a(n); }
int solo_entry(const uint8_t *d, size_t n) { (void)d; race_on = 0; return run_a(n); }
int ok_entry(const uint8_t *d, size_t n) { (void)d; return (int)n; }

/* Inner frame takes A's exit; then a worker exits in the outer frame. */
int nested_entry(const uint8_t *d, size_t n) {
    int rc = __afl_guarded_call(solo_entry, d, n);
    pthread_t t;
    pthread_create(&t, 0, exit_a, (void *)(intptr_t)(rc + @STEP@));
    pthread_join(t, 0);
    return 99;
}
int get_landings(void) { return landings; }
int get_b_done(void) { return b_done; }
""".replace("@B@", str(B_STATUS)).replace("@STEP@", str(B_STATUS - A_STATUS))


@pytest.fixture
def so(tmp_path):
    return _build(tmp_path, _SRC, "-D__AFL_TEST_LANDING_HOOK=landing_hook", "-pthread", shared=True)


def _calls(so, body: str) -> list[str]:
    r = _run_driver(so, body)
    assert r is not None, "host hung"
    assert r.returncode == 0, (r.returncode, r.stderr[-500:])
    return r.stdout.split()


@requires_clang
def test_regression_exit_race(so):
    """B exits in A's landing: one landing, A's status, B ended."""
    out = _calls(
        so,
        f'print(call("race_entry", b"x" * {A_STATUS}), lib.get_landings(), lib.get_b_done())',
    )

    assert out == [str(A_STATUS), "1", "1"]


@requires_clang
def test_single_exit_one_landing(so):
    """Falsification: no second worker, the hook sees exactly one landing."""
    out = _calls(so, f'print(call("solo_entry", b"x" * {A_STATUS}), lib.get_landings())')

    assert out == [str(A_STATUS), "1"]


@requires_clang
def test_latch_resets_next_call(so):
    """Adversarial: the race leaves nothing behind; later calls see their own result."""
    out = _calls(
        so,
        f'print(call("race_entry", b"x" * {A_STATUS}), call("ok_entry", b"x" * {OK_LEN}),'
        f' call("solo_entry", b"x" * {B_STATUS}))',
    )

    assert out == [str(A_STATUS), str(OK_LEN), str(B_STATUS)]


@requires_clang
def test_nested_frame_reopens(so):
    """Adversarial: a popped inner frame's claim does not swallow the outer's escape."""
    out = _calls(so, f'print(call("nested_entry", b"x" * {A_STATUS}))')

    assert out == [str(B_STATUS)]
