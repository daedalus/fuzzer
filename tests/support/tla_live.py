"""Liveness checks for hand-written TLA+ specs (formal/tla/*Live*.cfg).

A ``*Live.cfg`` names a fair spec and a ``PROPERTY``; it must hold. Its paired
``*LiveWorkOnly.cfg`` keeps fairness on the working steps only and must fail: the
pair shows which fairness assumption the property rests on (God repo, Buddhism:
Samsara.cfg / Liberation.cfg).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import tla_extract  # noqa: E402

TLA_DIR = Path(__file__).resolve().parents[2] / "formal" / "tla"
TLC_TIMEOUT = 600  # seconds, as tools/tla_extract.py
# "Temporal property SaveEnds was violated." (one) / "Temporal properties were violated." (several)
_TEMPORAL_FAIL = re.compile(r"Temporal propert(?:y \w+ was|ies were) violated")


class Verdict(Enum):
    HOLDS = "holds"
    VIOLATED = "violated"


def check(tmp: Path, module: str, cfg: str, jar: Path, spec: str | None = None) -> Verdict:
    """Liveness verdict of *cfg* on formal/tla/<module>.tla (or *spec*); no verdict fails."""
    text = spec if spec is not None else (TLA_DIR / f"{module}.tla").read_text()
    (tmp / f"{module}.tla").write_text(text)
    shutil.copy(TLA_DIR / cfg, tmp / cfg)
    cmd = [
        "java", "-XX:+UseParallelGC", "-cp", str(jar), "tlc2.TLC",
        "-deadlock", "-workers", "4", "-cleanup", "-metadir", str(tmp / "states"),
        "-config", cfg, module,
    ]  # fmt: skip
    proc = subprocess.run(
        cmd, cwd=tmp, capture_output=True, text=True, timeout=TLC_TIMEOUT, check=False
    )
    log = proc.stdout

    # An invariant violation stops TLC before liveness is checked: not a verdict here.
    assert not tla_extract._violations(log), log[-3000:]
    if _TEMPORAL_FAIL.search(log):
        return Verdict.VIOLATED

    assert tla_extract._DONE in log, (log + proc.stderr)[-3000:]
    return Verdict.HOLDS
