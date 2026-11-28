"""Regression: cmplog SHM views outlived close() (TLC NoDanglingSeg).

``CmpRecordShm.close`` / ``CmpCounterShm.close`` ran the weakref.finalize
release (shmdt + IPC_RMID) but kept the numpy views and raw addresses over
the mapping. Any read after close touched unmapped memory: SIGSEGV, the
whole fuzzer gone. Each read now fails loudly with TypeError instead.

Each case runs in a child: before the fix the read kills it.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from fuzzer_tool.adapters import native_scan

_TIMEOUT_S = 30
_SRC = Path(__file__).resolve().parent.parent / "src"

# The read runs once before close (control: it must work) and once after.
_SCRIPT = textwrap.dedent(
    """
    from fuzzer_tool.adapters.cmp_shm import CmpCounterShm
    from fuzzer_tool.adapters.cmplog_rec_shm import CmpRecordShm

    shm = {ctor}
    {prep}
    read = lambda: {read}
    read()
    print("ok")
    shm.close()
    shm.close()  # idempotent
    try:
        read()
    except (TypeError, AttributeError):
        print("loud")
    """
)

_REC = "CmpRecordShm(int_sites=4096, rec_slots=16, byte_slots=16)"
_CNT = "CmpCounterShm()"
_NUMPY = "shm._native = None"

_CASES = {
    "rec_drain": (_REC, "", "shm.drain()"),
    "rec_attached": (_REC, "", "shm.attached"),
    "rec_dropped": (_REC, "", "shm.take_dropped()"),
    "cnt_counts": (_CNT, "", "shm.drain_counts()"),
    "cnt_sites": (_CNT, "", "shm.drain_sites()"),
    "cnt_counts_numpy": (_CNT, _NUMPY, "shm.drain_counts()"),
    "cnt_sites_numpy": (_CNT, _NUMPY, "shm.drain_sites()"),
    "cnt_key": (_CNT, "", "shm.site_key(0)"),
    "cnt_attached": (_CNT, "", "shm.attached"),
    "cnt_dropped": (_CNT, "", "shm.take_dropped()"),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_regression_cmp_shm_read_after_close(case):
    ctor, prep, read = _CASES[case]
    src = _SCRIPT.format(ctor=ctor, prep=prep, read=read)
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    res = subprocess.run(
        [sys.executable, "-c", src], capture_output=True, text=True, timeout=_TIMEOUT_S, env=env
    )
    assert res.stdout.split()[:1] == ["ok"], res.stderr[-500:]  # control: read while mapped
    assert res.returncode == 0, f"child died ({res.returncode}) after close"
    assert res.stdout.split() == ["ok", "loud"]


@pytest.mark.skipif(native_scan.load() is None, reason="native_scan not built")
def test_native_drain_case_runs_native():
    """The default counter cases take the C drains when the library is present."""
    from fuzzer_tool.adapters.cmp_shm import CmpCounterShm

    shm = CmpCounterShm()
    try:
        assert shm._native is not None
    finally:
        shm.close()
