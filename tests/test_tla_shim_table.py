"""afl_shim.c coverage-table model (formal/tla/ShimTable*.tla): TLC outcomes.

The unmutated model must pass; each negative control must still produce its named
counterexample, and the pre-fix plain-store claim must still lose an edge.
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from tests.support import tla_reach as reach  # noqa: E402

_JAR = tla_extract.find_jar()
_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_SCRIPT = _TLA / "run_shim_table.sh"

needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _run(script: Path) -> str:
    """Run an expected-outcome script; it must pass and leave the source tree untouched."""
    before = sorted(p.name for p in _TLA.iterdir())
    r = subprocess.run(
        ["bash", str(script), str(_JAR)], capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stdout + r.stderr[-800:]
    assert sorted(p.name for p in _TLA.iterdir()) == before
    return r.stdout


@needs_tlc
def test_shim_table_configs_behave_as_expected():
    out = _run(_SCRIPT)
    for line in (
        "ok   ShimTable_current (pass)",
        "ok   ShimTable_no_reclaim (negative control: stale slot not reclaimed)",
        "ok   ShimTable_no_wipe (negative control: no wipe on tag wrap)",
        "ok   ShimTableRace_cas (pass: CAS claim, the current code)",
        "ok   ShimTableRace_plain (negative control: pre-fix plain claim loses an edge)",
        "ok   ShimTableRace_giveup (negative control: SIMD probe drops an edge with slots free)",
    ):
        assert line in out, out


@needs_tlc
def test_kill_children_configs_behave_as_expected():
    out = _run(_TLA / "run_kill_children.sh")
    for line in (
        "ok   rlock_guard (pass)",
        "ok   plain_lockfree (pass)",
        "ok   plain_guard (negative control: old Lock deadlocks)",
        "ok   rlock_noguard (negative control: no own_pgid guard)",
        "ok   leak_gap (negative control: pre-setsid child skipped)",
    ):
        assert line in out, out


# ── reachability witnesses: no guarded invariant passes vacuously ───

_REACH_SPECS = {
    "ShimTable": "ShimTableReach.cfg",
    "ShimTableRace": "ShimTableRaceReach.cfg",
    "KillChildren": "KillChildrenReach.cfg",
}
_REACH = [(m, cfg, w) for m, cfg in _REACH_SPECS.items() for w in reach.cfg_witnesses(cfg)]


@pytest.mark.parametrize(("module", "cfg"), sorted(_REACH_SPECS.items()))
def test_reach_cfg_matches_spec(module, cfg):
    """Every Reach_* in the spec is checked, and the cfg names nothing else."""
    assert sorted(reach.cfg_witnesses(cfg)) == sorted(reach.spec_witnesses(module))


@needs_tlc
@pytest.mark.parametrize(("module", "cfg", "witness"), _REACH)
def test_invariant_guard_is_reached(tmp_path, module, cfg, witness):
    """Each guarded invariant is entered in the case that matters under the current
    code's constants: its witness ~(case) is violated."""
    assert reach.violated(tmp_path, module, cfg, witness, _JAR) == {witness}
