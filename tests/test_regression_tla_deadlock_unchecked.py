"""tools/tla_extract.py run_spec passes -deadlock: hand-written claim configs ran with
deadlock checking off, so a model stuck in a non-final state passed unreported.

Each claim config must also pass with the check on: an intended end state is an
explicit step in the spec, never a silent halt. ShimTable / ShimTableRace /
KillChildren already run with it on (formal/tla/run_*.sh).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402

_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_DEADLOCK = "Deadlock reached"
_CLAIMS = ["CrashPublish", "CovRetry", "FormatGate", "MdlSwap", "MutantRing", "OpGenetic"]


def _tlc_deadlock_on(tmp: Path, module: str, spec: str | None = None) -> str:
    """TLC log of <module>.cfg with deadlock checking on (no -deadlock flag)."""
    (tmp / f"{module}.tla").write_text(spec or (_TLA / f"{module}.tla").read_text())
    shutil.copy(_TLA / f"{module}.cfg", tmp / f"{module}.cfg")
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(_JAR), "tlc2.TLC",
        "-workers", "4", "-cleanup", "-metadir", str(tmp / "states"),
        "-config", f"{module}.cfg", module,
    ]  # fmt: skip
    return subprocess.run(
        cmd, cwd=tmp, capture_output=True, text=True, timeout=600, check=False
    ).stdout


@needs_tlc
@pytest.mark.parametrize("module", _CLAIMS)
def test_claim_passes_with_deadlock_check(tmp_path, module):
    log = _tlc_deadlock_on(tmp_path, module)
    assert tla_extract._DONE in log, log[-3000:]


@needs_tlc
def test_deadlock_check_sees_a_halt(tmp_path):
    """Adversarial: drop CovRetry's explicit done-stutter and the halt is reported."""
    text = (_TLA / "CovRetry.tla").read_text()
    old = 'Next == Rerun \\/ Cut \\/ (phase = "done" /\\ UNCHANGED vars)'
    assert text.count(old) == 1, old
    log = _tlc_deadlock_on(tmp_path, "CovRetry", text.replace(old, "Next == Rerun \\/ Cut"))
    assert _DEADLOCK in log, log[-3000:]
