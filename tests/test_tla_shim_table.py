"""afl_shim.c coverage-table model (tools/tla/ShimTable*.tla): TLC outcomes.

The unmutated model must pass; each negative control must still produce its named
counterexample, and the pre-fix plain-store claim must still lose an edge.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_JAR = Path(os.environ.get("TLA2TOOLS", Path.home() / "fuzzing/vendoring/tla/tla2tools.jar"))
_SCRIPT = Path(__file__).resolve().parent.parent / "tools/tla/run_shim_table.sh"

needs_tlc = pytest.mark.skipif(
    not _JAR.exists() or shutil.which("java") is None,
    reason="tla2tools.jar or java missing (tools/vendor_tla.sh)",
)


@needs_tlc
def test_shim_table_configs_behave_as_expected():
    r = subprocess.run(
        ["bash", str(_SCRIPT), str(_JAR)], capture_output=True, text=True, timeout=600
    )
    out = r.stdout
    assert r.returncode == 0, out + r.stderr[-800:]
    for line in (
        "ok   ShimTable_current (pass)",
        "ok   ShimTable_no_reclaim (negative control: stale slot not reclaimed)",
        "ok   ShimTable_no_wipe (negative control: no wipe on tag wrap)",
        "ok   ShimTableRace_cas (pass: CAS claim, the current code)",
        "ok   ShimTableRace_plain (negative control: pre-fix plain claim loses an edge)",
    ):
        assert line in out, out
