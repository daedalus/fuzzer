"""Regression: a merge must not cancel the CI run of an earlier master commit.

All master pushes shared ``ci-refs/heads/master``, so frequent merges left no
master commit with a result. ``cancel-in-progress: false`` is not enough:
GitHub keeps one waiting run per group and cancels the others.
"""

import re
from pathlib import Path

CI = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"
SHARED_GROUP = "concurrency:\n  group: ci-${{ github.ref }}\n"


def _group(text: str, event: str, ref: str, sha: str) -> str:
    """Concurrency group of a run; knows ``github.ref`` and ``event == 'x' && a || b``."""
    m = re.search(r"^concurrency:\n  group: (.+)$", text, re.MULTILINE)
    assert m, "no concurrency group"
    ctx = {"github.ref": ref, "github.sha": sha}

    def value(expr: re.Match) -> str:
        body = expr.group(1).strip()
        cond = re.fullmatch(r"github\.event_name == '(\w+)' && (\S+) \|\| (\S+)", body)
        if cond is None:
            return ctx[body]
        return ctx[cond.group(2) if event == cond.group(1) else cond.group(3)]

    return re.sub(r"\$\{\{(.+?)\}\}", value, m.group(1))


def _master_groups(text: str) -> set[str]:
    return {_group(text, "push", "refs/heads/master", sha) for sha in ("a1", "b2")}


def test_regression_master_pushes_do_not_share_a_group():
    assert len(_master_groups(CI.read_text())) == 2


def test_pr_pushes_still_supersede():
    text = CI.read_text()
    ref = "refs/pull/1/merge"
    assert _group(text, "pull_request", ref, "a1") == _group(text, "pull_request", ref, "b2")
    assert "\n  cancel-in-progress: true\n" in text


def test_oracle_flags_the_shared_group():
    """Falsification: the old setting must fail the first check."""
    assert len(_master_groups(SHARED_GROUP)) == 1
