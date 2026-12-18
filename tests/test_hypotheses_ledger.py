"""docs/HYPOTHESES.csv stays well formed and its counts stay in sync.

Ported from hiv_research. AB_LEDGER records runs; this records claims and
their outcome, negatives included. The prose count once drifted there
because each doc was edited alone, so the count sentence is checked here.
"""

import csv
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs" / "HYPOTHESES.csv"
COUNT_DOC = ROOT / "docs" / "AB_LEDGER.md"

COLUMNS = ("hypothesis", "test", "conclusion", "notes", "kind", "stage")
KINDS = ("experiment", "literature")
CONCLUSIONS = ("proved", "disproved", "need more info")
# exploratory: test chosen after earlier results; confirmatory: fixed before
# the data; replicated: reproduced independently; na: literature lookup.
STAGES = ("exploratory", "confirmatory", "replicated", "na")


def check(text: str) -> list[str]:
    """One error per violation; a header-only ledger is valid."""
    reader = csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        return [f"header {reader.fieldnames} != {list(COLUMNS)}"]

    errors = []
    for i, row in enumerate(reader, 1):
        errors.extend(f"row {i}: empty {c}" for c in COLUMNS if not (row[c] or "").strip())
        for col, allowed in (("kind", KINDS), ("conclusion", CONCLUSIONS), ("stage", STAGES)):
            if row[col] and row[col] not in allowed:
                errors.append(f"row {i}: {col} {row[col]!r} not in {allowed}")

        # A lookup is not a test run here, and a test run is not "na".
        if row["kind"] == "literature" and row["stage"] != "na":
            errors.append(f"row {i}: literature row must have stage na")
        if row["kind"] == "experiment" and row["stage"] == "na":
            errors.append(f"row {i}: experiment row cannot have stage na")
    return errors


def count_sentence(text: str) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    by = {c: sum(1 for r in rows if r["conclusion"] == c) for c in CONCLUSIONS}
    return (
        f"{len(rows)} hypotheses ({by['proved']} proved, {by['disproved']} disproved, "
        f"{by['need more info']} need more info)"
    )


_HEADER = ",".join(COLUMNS) + "\n"
_GOOD = _HEADER + "h,t,proved,n,experiment,exploratory\n"


def test_control_good_row_passes():
    # Rule 46: the checker must accept a row it should accept.
    assert check(_GOOD) == []


def test_ledger_well_formed():
    assert check(LEDGER.read_text()) == []


def test_documented_count_matches_ledger():
    # Collapse markdown wrapping so line breaks do not matter.
    text = " ".join(COUNT_DOC.read_text().split())
    assert count_sentence(LEDGER.read_text()) in text


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("h,t,maybe,n,experiment,exploratory", "conclusion"),
        ("h,t,proved,n,anecdote,exploratory", "kind"),
        ("h,t,proved,n,experiment,na", "cannot have stage na"),
        ("h,t,proved,n,literature,exploratory", "must have stage na"),
        ("h,,proved,n,experiment,exploratory", "empty test"),
    ],
)
def test_falsification_bad_rows_rejected(row, error):
    errors = check(_HEADER + row + "\n")
    assert any(error in e for e in errors), errors


def test_adversarial_header_only_and_wrong_header():
    assert check(_HEADER) == []
    assert check("a,b\n1,2\n") != []
    assert count_sentence(_HEADER) == "0 hypotheses (0 proved, 0 disproved, 0 need more info)"
