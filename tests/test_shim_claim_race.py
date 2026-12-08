"""Two threads claiming one empty table slot: the real C, replayed from the TLC trace.

``formal/tla/ShimTableRace.tla`` (Cas = FALSE) finds a schedule where an edge fired by
one thread vanishes with the drop counter at 0: both threads load the slot empty, then
both store. This replays that schedule in the compiled shim with gdb (both threads are
held at ``__afl_slot_claim`` entry, i.e. after each decided "empty" and before the
store) so it does not depend on the scheduler.

``__afl_slot_claim`` is a compare-and-swap against the entry the caller loaded (it was a
plain store, and this test was ``xfail(strict=True)``). ``test_stale_claim_*`` replays the
same lost-race schedule with no gdb and no threads: the claim is handed the stale
"empty" view a slower thread would hold.
"""

import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from fuzzer_tool.adapters.shm import _ENTRY_DTYPE, ShmCoverage
from tests.test_regression_shim_audit import SHIM, _clean_env
from tests.test_shim_map_slot import _home

SIZE = 4096
_CC = shutil.which("clang") or shutil.which("gcc")

_DRIVER = """
#include <pthread.h>
#include <stdlib.h>
static uint32_t ids[2]; static pthread_barrier_t bar;
static void *w(void *a) {
    pthread_barrier_wait(&bar);
    __afl_map_id_raw(ids[(long)a]);
    return NULL;
}
int main(int argc, char **argv) {
    ids[0] = (uint32_t)strtoul(argv[1], NULL, 10);
    ids[1] = (uint32_t)strtoul(argv[2], NULL, 10);
    pthread_barrier_init(&bar, NULL, 2);
    pthread_t th[2];
    for (long t = 0; t < 2; t++) pthread_create(&th[t], NULL, w, (void *)t);
    for (int t = 0; t < 2; t++) pthread_join(th[t], NULL);
    return 0;
}
"""

# Hold both threads at __afl_slot_claim entry, then let each store in turn.
_GDB = """
import gdb
gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set startup-with-shell off")
gdb.execute("break __afl_slot_claim")
gdb.execute("run")
ta = gdb.selected_thread()
assert gdb.selected_frame().name() == "__afl_slot_claim"
tb = [t for t in gdb.selected_inferior().threads() if t.num not in (1, ta.num)][0]
gdb.execute("set scheduler-locking on")
tb.switch()
gdb.execute("continue")
assert gdb.selected_frame().name() == "__afl_slot_claim"
print("REPLAYED")
ta.switch(); gdb.execute("finish")
tb.switch(); gdb.execute("finish")
gdb.execute("set scheduler-locking off")
gdb.execute("delete")
gdb.execute("continue")
"""


def _build(tmp: Path) -> Path:
    src, exe = tmp / "drv.c", tmp / "drv"
    src.write_text(textwrap.dedent(_DRIVER))
    r = subprocess.run(
        [_CC, "-O1", "-g", "-pthread", "-include", str(SHIM), str(src), "-o", str(exe), "-ldl"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return exe


def _two_edges_one_home() -> tuple[int, int]:
    by: dict[int, list[int]] = {}
    for eid in range(1, 100_000):
        by.setdefault(_home(eid, SIZE), []).append(eid)
    home = next(h for h in sorted(by) if len(by[h]) >= 2 and 0 < h < SIZE - 20)
    return by[home][0], by[home][1]


def _fire(exe: Path, gdb_script: Path | None, a: int, b: int) -> tuple[set[int], int, str]:
    cov = ShmCoverage(size=SIZE)
    try:
        env = _clean_env(__AFL_SHM_ID=cov.env_id, AFL_MAP_SIZE=str(SIZE))
        cov.reset_edge_map()
        cmd = [str(exe), str(a), str(b)]
        if gdb_script is not None:
            cmd = ["gdb", "-batch", "-x", str(gdb_script), "--args", *cmd]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        table = np.frombuffer(cov._map, dtype=_ENTRY_DTYPE, count=cov.num_entries)
        return {int(e) for e in table["edge_id"] if e}, cov.read_dropped_edges(), r.stdout
    finally:
        cov.cleanup()


_STALE = """
#include <stdio.h>
int main(void) {
    static struct __afl_entry area[8];
    struct __afl_entry s1 = {0, 0}, s2 = {0, 0}, s3 = {0, 0};   /* all loaded the slot empty */
    int r1 = __afl_slot_claim(area, 3, 111, 0, &s1);            /* first claimant wins */
    int r2 = __afl_slot_claim(area, 3, 222, 0, &s2);            /* stale view, other edge */
    int r3 = __afl_slot_claim(area, 3, 111, 0, &s3);            /* stale view, same edge */
    printf("%d %d %d %u %u %u %u\\n", r1, r2, r3, area[3].edge_id, area[3].count,
           s2.edge_id, s3.edge_id);
    return 0;
}
"""


def test_stale_claim_does_not_overwrite_and_reports_who_holds_the_slot(tmp_path):
    """Needs only a C compiler. A plain store would give ``1 1 1 222 ..`` (111 overwritten)."""
    if _CC is None:
        pytest.skip("needs a C compiler")
    src, exe = tmp_path / "stale.c", tmp_path / "stale"
    src.write_text(_STALE)
    r = subprocess.run(
        [_CC, "-O1", "-include", str(SHIM), str(src), "-o", str(exe), "-ldl", "-pthread"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30).stdout.split()
    # r1=1 (claimed), r2=0 (a different edge holds it), r3=-1 (this edge is already there);
    # the slot still holds edge 111 with count tag|1; each stale view now shows the winner.
    assert out == ["1", "0", "-1", "111", "1", "111", "111"], out


needs_tools = pytest.mark.skipif(
    _CC is None or shutil.which("gdb") is None, reason="needs a C compiler and gdb"
)


@needs_tools
def test_serial_control_keeps_both_edges(tmp_path):
    """Falsification of the harness: the same two edges, no interleaving, both land."""
    a, b = _two_edges_one_home()
    present, dropped, _ = _fire(_build(tmp_path), None, a, b)
    assert present == {a, b} and dropped == 0


@needs_tools
def test_concurrent_claim_of_one_slot_keeps_both_edges(tmp_path):
    a, b = _two_edges_one_home()
    gdb_script = tmp_path / "replay.py"
    gdb_script.write_text(_GDB)
    present, dropped, out = _fire(_build(tmp_path), gdb_script, a, b)
    assert "REPLAYED" in out, out[-600:]  # the schedule really happened; else not a result
    assert dropped == 0
    assert present == {a, b}, f"edge lost with no drop counted: table holds {sorted(present)}"
