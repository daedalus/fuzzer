"""run_spec reports every violated invariant, not only the first per state.

TLC checks a state's invariants in cfg order and reports only the first one violated,
-continue included: an invariant violated only where an earlier one also is was lost.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import tla_extract  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

# x: 0 -> 1 -> 2. A fails at 1 and 2; B only at 2, where A fails first.
_SPEC = """---- MODULE Mask ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE x
A == x < 1
B == x < 2
Holds == x <= 2
Boom == x = 2 => 1 \\div 0 = 0
===="""


def _run(tmp: Path, invariants: str) -> tla_extract.CheckResult:
    (tmp / "Mask.tla").write_text(_SPEC)
    (tmp / "Mask.cfg").write_text(f"INIT Init\nNEXT Next\nINVARIANT {invariants}\n")
    return tla_extract.run_spec(tmp, "Mask", _JAR)


@needs_tlc
def test_regression_tla_invariant_masking(tmp_path):
    """B, violated only behind A, is reported; the passing invariant is not."""
    res = _run(tmp_path, "A B Holds")
    assert res.completed
    assert set(res.violations) == {"A", "B"}
    assert "x = 2" in res.violations["B"]
    assert res.states == 3


@needs_tlc
def test_masking_order_control(tmp_path):
    """Control: B listed first is reported by one run either way."""
    res = _run(tmp_path, "B A")
    assert res.completed and set(res.violations) == {"A", "B"}


@needs_tlc
def test_masked_eval_error_is_no_verdict(tmp_path):
    """Adversarial: an evaluation error hidden behind A is no verdict, not clean."""
    res = _run(tmp_path, "A Boom")
    assert not res.completed
    assert tla_extract._NO_VERDICT in res.violations
