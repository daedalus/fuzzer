"""TLA+ model of the crash bisector's git worktree, run from the real code.

Controls: no cleanup, bisecting in the caller's checkout and the git-2.43-only
first-bad regex must each fail their property (non-vacuity). Regressions: the
counterexamples TLC found, replayed against real git.
"""

import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402
import tla_git_worktree  # noqa: E402

from fuzzer_tool.adapters import git_worktree  # noqa: E402
from fuzzer_tool.adapters.git_worktree import GitError, GitWorktree  # noqa: E402
from fuzzer_tool.services import crash_bisect  # noqa: E402
from fuzzer_tool.services.crash_bisect import CrashBisector  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")
SAFE = "#!/bin/sh\ncat >/dev/null\nexit 0\n"
SEGV = "#!/bin/sh\ncat >/dev/null\nkill -SEGV $$\n"
_PREFIX = "crash_bisect_"


def _violations(tmp: Path) -> set[str]:
    model = tla_extract.PY_MACHINES["git_worktree"]()
    res = tla_extract.check(model, tmp, _JAR, tla_extract.Bounds())
    assert res.completed, res.violations
    return set(res.violations)


# ── model ───────────────────────────────────────────────────────────


@needs_tlc
def test_invariants_hold(tmp_path):
    assert _violations(tmp_path) == set()


@needs_tlc
def test_control_no_cleanup_leaks(tmp_path, monkeypatch):
    monkeypatch.setattr(GitWorktree, "__exit__", lambda self, *a: None)

    assert "NoLeak" in _violations(tmp_path)


@needs_tlc
def test_control_bisect_in_caller_checkout(tmp_path, monkeypatch):
    real = GitWorktree._run
    monkeypatch.setattr(GitWorktree, "_run", lambda self, *a, cwd=None, check=True: real(self, *a))

    assert "CallerUntouched" in _violations(tmp_path)


@needs_tlc
def test_control_old_regex_never_ends(tmp_path, monkeypatch):
    """The pre-2.56 regex reads "first 'bad'" as CONTINUE: bisect marks forever."""
    old = git_worktree.re.compile(r"^([0-9a-f]{40}) is the first bad commit", git_worktree.re.M)
    monkeypatch.setattr(git_worktree, "_FIRST_BAD_RE", old)

    assert {"BoundedSteps", "Terminates"} <= _violations(tmp_path)


def test_explorer_restores_modules():
    """Hygiene: exploration leaves the patched module globals as it found them."""
    before = (git_worktree.subprocess, git_worktree.tempfile, git_worktree.shutil)
    probe = CrashBisector._probe

    tla_git_worktree.explore()

    assert (git_worktree.subprocess, git_worktree.tempfile, git_worktree.shutil) == before
    assert CrashBisector._probe is probe


def test_control_explore_matches_itself():
    """Control: two explorations agree, so state-set comparisons are meaningful."""
    assert tla_git_worktree.explore() == tla_git_worktree.explore()


def test_every_outcome_reached():
    """Adversarial: culprit, skipped-only, error and SIGINT in every phase all occur."""
    seen, _ = tla_git_worktree.explore()
    outcomes = {s["outcome"] for s in seen.values()}
    intr_steps = {s["steps"] for s in seen.values() if s["outcome"] == "intr"}

    assert {"culprit", "skipped", "error", "intr"} <= outcomes
    assert set(range(tla_git_worktree.MAX_STEPS)) <= intr_steps
    assert tla_git_worktree.check(seen) == []


# ── regressions (real git) ──────────────────────────────────────────


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.strip()


def _history(repo: Path, bodies: list[str], subject: str = "") -> list[str]:
    repo.mkdir()
    _git(repo, "init", "-q")
    shas = []
    for i, body in enumerate(bodies):
        (repo / f"c{i}.txt").write_text(str(i))
        tgt = repo / "target.sh"
        tgt.write_text(body)
        tgt.chmod(0o755)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", f"c{i} {subject}")
        shas.append(_git(repo, "rev-parse", "HEAD"))
    return shas


@pytest.fixture
def tmpdir_root(tmp_path, monkeypatch) -> Path:
    """mkdtemp lands under tmp_path: leaks are countable and cleaned with it."""
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def test_regression_failed_worktree_add_leaks_tempdir(tmp_path, tmpdir_root):
    """TLC NoLeak: `worktree add` fails (unborn HEAD); __exit__ never runs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")

    with pytest.raises(GitError), GitWorktree(str(repo)):
        pass

    assert list(tmpdir_root.glob(f"{_PREFIX}*")) == []


def test_regression_interrupt_in_remove_leaks(tmp_path, tmpdir_root, monkeypatch):
    """TLC NoLeak: SIGINT during `worktree remove` skipped rmtree and the retry."""
    repo = tmp_path / "repo"
    _history(repo, [SAFE])
    real = subprocess.run
    hits = []

    def run(cmd, *a, **kw):
        if cmd[1:3] == ["worktree", "remove"] and not hits:
            hits.append(cmd)
            raise KeyboardInterrupt
        return real(cmd, *a, **kw)

    with pytest.raises(KeyboardInterrupt), GitWorktree(str(repo)):
        shim = SimpleNamespace(run=run, CompletedProcess=subprocess.CompletedProcess)
        monkeypatch.setattr(git_worktree, "subprocess", shim)

    monkeypatch.undo()
    assert hits
    assert list(tmpdir_root.glob(f"{_PREFIX}*")) == []
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


def test_regression_exit_prunes_caller_worktrees(tmp_path):
    """TLC CallerUntouched: `worktree prune` dropped the caller's unmounted worktree."""
    repo = tmp_path / "repo"
    _history(repo, [SAFE])
    away = tmp_path / "usb"
    _git(repo, "worktree", "add", "-q", "--detach", str(away))
    away.rename(tmp_path / "unmounted")

    with GitWorktree(str(repo)):
        pass

    assert str(away) in _git(repo, "worktree", "list")


def test_regression_skip_phrase_in_subject(tmp_path):
    """TLC NoMisreport: git's skipped-only line inside a subject read as SKIPPED_OUT."""
    repo = tmp_path / "repo"
    shas = _history(repo, [SAFE, SAFE, SEGV, SEGV], tla_git_worktree._SKIP_LINE)
    crash = tmp_path / "crash.bin"
    crash.write_bytes(b"BOOM")
    bisector = crash_bisect.CrashBisector(str(repo), "target.sh", str(crash), "true", 5.0)

    assert bisector.run(good=shas[0], bad=shas[-1]).culprit == shas[2]
