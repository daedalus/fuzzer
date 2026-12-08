"""Reachability witnesses for hand-written TLA+ specs (formal/tla/*Reach.cfg).

An invariant of the form ``Guard => Claim`` passes trivially when ``Guard`` is never
entered. A witness ``Reach_X == ~(case)`` names a case inside the guard; TLC must
report it VIOLATED, which proves the case is reachable under the claim config.

Each witness gets its own TLC run: in one run TLC reports only the first violated
invariant of a state (cfg order), so a broad witness would mask a narrower one.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import tla_extract  # noqa: E402

TLA_DIR = Path(__file__).resolve().parents[2] / "formal" / "tla"
TLC_TIMEOUT = 600  # seconds, as tools/tla_extract.py


def cfg_witnesses(cfg: str) -> list[str]:
    """Names on the INVARIANT lines of *cfg* (a file under formal/tla)."""
    text = (TLA_DIR / cfg).read_text()
    return [n for line in re.findall(r"^INVARIANTS? (.*)$", text, re.M) for n in line.split()]


def spec_witnesses(module: str) -> list[str]:
    """``Reach_*`` definitions in formal/tla/<module>.tla."""
    return re.findall(r"^(Reach_\w+)\s*==", (TLA_DIR / f"{module}.tla").read_text(), re.M)


def violated(
    tmp: Path, module: str, cfg: str, witness: str, jar: Path, spec: str | None = None
) -> set[str]:
    """Violated invariants when *cfg* checks *witness* alone (on *spec*, a mutant, if
    given); a run with no verdict fails. Works for any invariant, not only Reach_*."""
    text = spec if spec is not None else (TLA_DIR / f"{module}.tla").read_text()
    (tmp / f"{module}.tla").write_text(text)
    text = re.sub(r"^INVARIANTS? .*\n", "", (TLA_DIR / cfg).read_text(), flags=re.M)
    (tmp / "One.cfg").write_text(f"{text.rstrip()}\nINVARIANT {witness}\n")

    # No -continue: a witness needs one violation, and -continue would print a trace
    # for every violating state (minutes for a guard most states enter).
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
        "-deadlock", "-workers", "4", "-cleanup", "-metadir", str(tmp / "states"),
        "-config", "One.cfg", module,
    ]  # fmt: skip
    proc = subprocess.run(
        cmd, cwd=tmp, capture_output=True, text=True, timeout=TLC_TIMEOUT, check=False
    )
    found = set(tla_extract._violations(proc.stdout))
    if found:
        return found

    # Not violated: only a clean finish is a verdict (a parse error is not).
    assert tla_extract._DONE in proc.stdout, (proc.stdout + proc.stderr)[-3000:]
    return set()
