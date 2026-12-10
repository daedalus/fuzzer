#!/usr/bin/env python3
"""Fail on new hidden linear work inside loops, found by quadfix.

quadfix (github.com/daedalus/quadfix) reports per-function "hidden costs":
calls inside a loop that each scan or shift a sequence, e.g.
``if seed in unique`` on a list. Only the high-signal kinds gate (list
membership, ``.remove/.index/.count/.insert``, ``.pop(i)``); slices and
whole-argument builtins are mostly fine and stay out.

Existing findings live in ``tools/quadfix_baseline.txt`` (one line per
occurrence, keyed by file, function and code, not line numbers). A run
fails only on findings the baseline does not hold. Accepted sites carry
``# quadfix false positive: REASON`` inside the function instead.

Usage:
  tools/quadfix_lint.py [FILE ...]        default: src/**/*.py
  tools/quadfix_lint.py --update-baseline rescan src/, rewrite the baseline

Exit: 0 clean, 1 new findings, 2 quadfix missing or failed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "quadfix_baseline.txt"
DEFAULT_GLOB = "src/**/*.py"
SEP = "\t"

EXIT_OK, EXIT_NEW, EXIT_ERROR = 0, 1, 2
QUADFIX_USAGE_ERROR = 2

# quadfix hidden-cost "why" strings that gate.
GATED = frozenset(
    {
        "membership test on a list scans it",
        ".pop(i) shifts every later element",
        ".insert() shifts every later element",
        ".remove() scans the sequence",
        ".index() scans the sequence",
        ".count() scans the sequence",
    }
)

Key = tuple[str, str, str]


@dataclass(frozen=True)
class Finding:
    """One gated hidden cost."""

    path: str  # relative to the scan root
    func: str
    code: str  # whitespace-collapsed
    line: int
    why: str

    @property
    def key(self) -> Key:
        return (self.path, self.func, self.code)

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.func}: `{self.code}` - {self.why}"


def collect(reports: list[dict], root: Path) -> list[Finding]:
    """Gated findings of unsuppressed functions, in report order."""
    out = []
    for rep in reports:
        path = Path(rep["file"]).resolve().relative_to(root.resolve()).as_posix()

        for fn in rep["functions"]:
            if fn.get("suppression"):
                continue

            for hc in fn["hidden_costs"]:
                if hc["why"] not in GATED:
                    continue
                code = " ".join(hc["code"].split())  # multi-line calls -> one line
                out.append(Finding(path, fn["name"], code, hc["line"], hc["why"]))
    return out


def new_findings(found: list[Finding], baseline: Counter[Key]) -> list[Finding]:
    """Findings beyond the baseline's count for their key, later lines first to go."""
    left = Counter(baseline)
    new = []
    for f in sorted(found, key=lambda f: f.line):
        if left[f.key] > 0:
            left[f.key] -= 1
            continue
        new.append(f)
    return new


def load_baseline(path: Path) -> Counter[Key]:
    if not path.exists():
        return Counter()
    rows = (line.split(SEP) for line in path.read_text().splitlines() if line)
    return Counter((p, fn, code) for p, fn, code in rows)


def save_baseline(path: Path, found: list[Finding]) -> None:
    lines = sorted(SEP.join(f.key) for f in found)
    path.write_text("".join(f"{line}\n" for line in lines))


def run_quadfix(files: list[str]) -> list[dict]:
    """quadfix --json over *files*; raises RuntimeError on a usage error."""
    cmd = [sys.executable, "-m", "quadfix", *files, "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == QUADFIX_USAGE_ERROR:
        raise RuntimeError(proc.stderr.strip() or "quadfix failed")

    data = json.loads(proc.stdout)
    return data if isinstance(data, list) else [data]


def _parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="*", help="files to check (default: src/**/*.py)")
    ap.add_argument(
        "--update-baseline", action="store_true", help="rescan src/ and rewrite the baseline"
    )
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--root", type=Path, default=ROOT, help="paths are keyed relative to this")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    if importlib.util.find_spec("quadfix") is None:
        print(
            "quadfix not installed: pip install 'quadfix @ git+https://github.com/daedalus/quadfix'",
            file=sys.stderr,
        )
        return EXIT_ERROR

    full = args.update_baseline or not args.files
    files = (
        [str(args.root / DEFAULT_GLOB)] if full else [f for f in args.files if f.endswith(".py")]
    )
    if not files:
        return EXIT_OK

    try:
        found = collect(run_quadfix(files), args.root)
    except RuntimeError as exc:
        print(f"quadfix: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.update_baseline:
        save_baseline(args.baseline, found)
        print(f"{len(found)} findings written to {args.baseline}")
        return EXIT_OK

    new = new_findings(found, load_baseline(args.baseline))
    for f in new:
        print(f)
    if new:
        print(
            f"\n{len(new)} new quadfix finding(s): use a set/dict/deque, or mark the function "
            "`# quadfix false positive: REASON`."
        )
    return EXIT_NEW if new else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
