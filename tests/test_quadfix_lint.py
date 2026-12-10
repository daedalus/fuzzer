"""tools/quadfix_lint.py: finding filter and baseline ratchet.

Reports are synthetic quadfix ``--json`` dicts; the end-to-end test runs the
real quadfix and skips without it.
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))

import quadfix_lint as ql  # noqa: E402

MEMBERSHIP = "membership test on a list scans it"
SLICE = "slice copies its elements"


def _fn(name, hidden, suppression=None):
    return {
        "name": name,
        "line": 1,
        "hidden_costs": hidden,
        "suppression": suppression,
        "hints": [],
    }


def _hc(code, why=MEMBERSHIP, line=5):
    return {"line": line, "code": code, "why": why}


def _report(path, *fns):
    return {"file": str(_ROOT / path), "functions": list(fns)}


# ── filter ────────────────────────────────────────────────────────────


def test_keeps_only_gated_kinds():
    rep = _report("src/a.py", _fn("f", [_hc("x in xs"), _hc("a[1:]", SLICE)]))
    found = ql.collect([rep], _ROOT)
    assert [f.key for f in found] == [("src/a.py", "f", "x in xs")]


def test_suppressed_function_is_skipped():
    rep = _report("src/a.py", _fn("f", [_hc("x in xs")], suppression="bounded by 8"))
    assert ql.collect([rep], _ROOT) == []


# ── ratchet ───────────────────────────────────────────────────────────


def test_new_finding_fails_against_empty_baseline():
    found = ql.collect([_report("src/a.py", _fn("f", [_hc("x in xs")]))], _ROOT)
    assert [f.key for f in ql.new_findings(found, Counter())] == [("src/a.py", "f", "x in xs")]


def test_baselined_finding_passes_after_line_moves():
    base = Counter({("src/a.py", "f", "x in xs"): 1})
    found = ql.collect([_report("src/a.py", _fn("f", [_hc("x in xs", line=99)]))], _ROOT)
    assert ql.new_findings(found, base) == []


def test_second_copy_of_baselined_code_is_new():
    # Adversarial: a key match must not hide a duplicate added later.
    base = Counter({("src/a.py", "f", "x in xs"): 1})
    rep = _report("src/a.py", _fn("f", [_hc("x in xs", line=5), _hc("x in xs", line=9)]))
    new = ql.new_findings(ql.collect([rep], _ROOT), base)
    assert [(f.key, f.line) for f in new] == [(("src/a.py", "f", "x in xs"), 9)]


def test_baseline_round_trip(tmp_path):
    found = ql.collect(
        [
            _report("src/b.py", _fn("g", [_hc("y in ys"), _hc("y in ys")])),
            _report("src/a.py", _fn("f", [_hc("x in xs")])),
        ],
        _ROOT,
    )
    path = tmp_path / "baseline.txt"
    ql.save_baseline(path, found)
    assert ql.load_baseline(path) == Counter(f.key for f in found)
    assert path.read_text().splitlines()[0].startswith("src/a.py")  # sorted: stable diffs


def test_baseline_entries_of_unscanned_files_are_ignored():
    # Pre-commit scans only staged files; others' entries are neither new nor stale.
    base = Counter({("src/other.py", "g", "y in ys"): 1})
    found = ql.collect([_report("src/a.py", _fn("f", []))], _ROOT)
    assert ql.new_findings(found, base) == []


# ── end to end ────────────────────────────────────────────────────────


def test_cli_flags_new_membership_only(tmp_path):
    pytest.importorskip("quadfix")
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text(
        "def f(keys, meta):\n"
        "    seen = []\n"
        "    for k in keys:\n"
        "        meta.pop(k, None)\n"
        "        if k not in seen:\n"
        "            seen.append(k)\n"
        "    return seen\n"
    )
    base = tmp_path / "baseline.txt"
    base.write_text("")
    cmd = [
        sys.executable,
        str(_ROOT / "tools/quadfix_lint.py"),
        "--root",
        str(tmp_path),
        "--baseline",
        str(base),
    ]

    run = subprocess.run([*cmd, str(src / "m.py")], capture_output=True, text=True, check=False)
    assert run.returncode == 1, run.stderr
    assert "k not in seen" in run.stdout and "meta.pop" not in run.stdout

    subprocess.run([*cmd, "--update-baseline"], check=True, capture_output=True)
    run = subprocess.run([*cmd, str(src / "m.py")], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout
