"""TLA+ model ``CoredumpCrosscheck`` vs the real ``cross_verify_with_extracted``.

* The model's verdict table is replayed over every nondeterministic outcome
  and must equal the implementation's status (mocked gdb / scan).
* TLC must accept the model (needs ``tools/vendor_tla.sh``).
* Three mutated copies of the model must each fail a named invariant, so the
  invariants are not vacuous.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest

import fuzzer_tool.adapters.coredump as cd
from fuzzer_tool.adapters.coredump import CoredumpCrosscheck, CoreStatus

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))
import tla_extract  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_VERDICT = {
    "NO_CORE": CoreStatus.NO_CORE,
    "ERROR": CoreStatus.ERROR,
    "MATCHED": CoreStatus.MATCHED,
    "MISMATCH": CoreStatus.MISMATCH,
}


def _model_verdict(crashed, core, empty, gdb_ok, gdb_eq, scan) -> str:
    class M(CoredumpCrosscheck):
        def _crashed(self):
            return crashed

        def _core_produced(self):
            return core

        def _empty_input(self):
            return empty

        def _extraction_ok(self):
            return gdb_ok

        def _match(self):
            return gdb_eq

        def _scan_found(self):
            return scan

    m = M()
    m.enable_core_dumps()
    m.run_unguarded()
    m.extract_from_core()
    return m.cross_verify()


@pytest.mark.parametrize(
    "outcome",
    list(itertools.product([True, False], repeat=6)),
    ids=lambda o: "".join("TF"[not b] for b in o),
)
def test_model_verdict_equals_implementation(outcome, monkeypatch, tmp_path):
    crashed, core_flag, empty, gdb_ok, gdb_eq, scan = outcome
    # The implementation only has a core path when the child crashed and wrote one.
    has_core = crashed and core_flag
    core = tmp_path / "core.fake"
    core.write_bytes(b"x")
    saved = b"" if empty else b"SAVED"
    monkeypatch.setattr(
        cd,
        "_extract_from_core_gdb",
        lambda *a, **k: (saved if gdb_eq else b"OTHER") if gdb_ok else None,
    )
    monkeypatch.setattr(cd, "_extract_from_core_fallback", lambda *a, **k: saved if scan else None)

    status, _ = cd.cross_verify_with_extracted(core if has_core else None, Path("/dev/null"), saved)

    assert _VERDICT[_model_verdict(*outcome)] == status


# --- TLC ---------------------------------------------------------------------

_INVARIANTS = (
    "NoPrematureMatch",
    "CoreOrError",
    "CoreNeedsCrash",
    "MismatchNeedsGdb",
    "ErrorExcludesMatch",
)


def _check(module_dir: Path, spec: str, out: Path) -> str:
    r = subprocess.run(
        [sys.executable, str(_TOOLS / "tla_extract.py"), spec, "--check", "--out", str(out)],
        capture_output=True, text=True, timeout=240,
        env={**__import__("os").environ, "PYTHONPATH": f"{module_dir}:{__import__('os').environ.get('PYTHONPATH', '')}"},
    )  # fmt: skip
    return r.stdout + r.stderr


@needs_tlc
def test_tlc_accepts_model(tmp_path):
    out = _check(Path.cwd(), "coredump", tmp_path / "o")
    for inv in _INVARIANTS:
        assert f"ok   {inv}" in out, out[-2000:]
    assert "FAIL" not in out, out[-2000:]


_MUTANTS = {
    # gdb failed and the scan missed, yet the verdict is MATCHED.
    "NoPrematureMatch": (
        "                    if self.scan_found:\n                        self.match = True\n"
        "                    else:\n                        self.error = True\n",
        "                    self.match = True\n",
    ),
    # a core appears although the child did not die of a signal.
    "CoreNeedsCrash": (
        "        if self.crashed:\n            self.core_produced = self._core_produced()\n",
        "        self.core_produced = self._core_produced()\n",
    ),
    # gdb failure no longer routes to the scan: falls through to MISMATCH.
    "MismatchNeedsGdb": (
        "                    self.scan_found = self._scan_found()\n"
        "                    if self.scan_found:\n                        self.match = True\n"
        "                    else:\n                        self.error = True\n",
        "                    pass\n",
    ),
}


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_MUTANTS))
def test_mutated_model_fails_its_invariant(invariant, tmp_path):
    src = Path(cd.__file__).read_text()
    old, new = _MUTANTS[invariant]
    assert src.count(old) == 1, "mutation anchor drifted: update the test with the model"
    pkg = tmp_path / "mut"
    pkg.mkdir()
    (pkg / "coredump_mut.py").write_text(src.replace(old, new))

    out = _check(pkg, "coredump_mut:CoredumpCrosscheck", tmp_path / "o")

    assert f"FAIL {invariant}" in out, out[-2500:]
