"""Regression tests for tools/rewrite_master_authors.py."""

import os
import subprocess
from pathlib import Path

import pytest
from tools.rewrite_master_authors import (
    CLAUDE,
    DARIO,
    GROK,
    build_mapping,
    classify,
    rewrite,
    verify,
)


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def make_repo(path: Path) -> Path:
    path.mkdir()
    git(path, "init", "-q", "-b", "master")
    git(path, "config", "user.name", "Seed")
    git(path, "config", "user.email", "seed@example.com")
    return path


def commit(
    path: Path,
    index: int,
    author: tuple[str, str],
    message: str,
    committer: tuple[str, str] = ("Seed", "seed@example.com"),
) -> None:
    (path / "f.txt").write_text(f"line {index}\n", encoding="utf-8")
    git(path, "add", "f.txt")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": author[0],
        "GIT_AUTHOR_EMAIL": author[1],
        "GIT_COMMITTER_NAME": committer[0],
        "GIT_COMMITTER_EMAIL": committer[1],
    }
    result = subprocess.run(
        ["git", "-C", str(path), "commit", "-q", "-m", message],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def identities(repo: Path) -> list[tuple[str, str, str, str]]:
    log = git(repo, "log", "--reverse", "master", "--format=%an%x00%ae%x00%cn%x00%ce")
    return [tuple(line.split("\x00")) for line in log.splitlines()]  # type: ignore[misc]


@pytest.mark.parametrize(
    ("name", "email", "expected"),
    [
        ("grok", "grok@x.ai", GROK),
        ("Grok Agent", "agent@x.ai", GROK),
        ("claude", "claude@example.com", CLAUDE),
        ("daedalus", "claude@anthropic.com", CLAUDE),
        ("agent", "agent@local", CLAUDE),
        ("copilot-swe-agent[bot]", "198982749+Copilot@users.noreply.github.com", CLAUDE),
        ("Dario Clavijo", "clavijodario@gmail.com", DARIO),
        ("Darío Clavijo", "daedalus@users.noreply.github.com", DARIO),
        ("daedalus", "dclavijo@users.noreply.github.com", DARIO),
        ("Juan", "juan@daedalus.dev", DARIO),
        ("x", "x@x", DARIO),
    ],
)
def test_classify_allowed_identities(name: str, email: str, expected: tuple[str, str]) -> None:
    assert classify(name, email) == expected


def test_regression_rewrite_authors_and_trailers(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    commit(
        repo,
        0,
        ("grok", "grok@x.ai"),
        "grok work\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        committer=("Unknown", "unknown@example.com"),
    )
    commit(repo, 1, ("claude", "claude@example.com"), "claude work")
    commit(repo, 2, ("Juan", "juan@daedalus.dev"), "juan work")
    commit(repo, 3, ("Dario", "d@x"), "dario work")
    commit(repo, 4, ("agent", "agent@local"), "agent work\n\nCo-Authored-By: Darío")

    authors = tmp_path / "authors.txt"
    authors.write_text(
        "Author: grok <grok@x.ai>\n"
        "Author: claude <claude@example.com>\n"
        "Author: Juan <juan@daedalus.dev>\n"
        "Author: Dario <d@x>\n"
        "Author: agent <agent@local>\n"
        "    Co-Authored-By: Claude <noreply@anthropic.com>\n",
        encoding="utf-8",
    )
    mapping, coauthors = build_mapping(authors)
    assert coauthors == 1

    old_tip = git(repo, "rev-parse", "master")
    new_tip = rewrite(repo, mapping, "master")

    assert new_tip != old_tip
    # Falsification: Grok must stay Grok, not collapse into Claude.
    assert identities(repo) == [
        (GROK[0], GROK[1], GROK[0], GROK[1]),
        (CLAUDE[0], CLAUDE[1], CLAUDE[0], CLAUDE[1]),
        (DARIO[0], DARIO[1], DARIO[0], DARIO[1]),
        (DARIO[0], DARIO[1], DARIO[0], DARIO[1]),
        (CLAUDE[0], CLAUDE[1], CLAUDE[0], CLAUDE[1]),
    ]
    bodies = git(repo, "log", "master", "--format=%B")
    assert "co-authored-by" not in bodies.lower()
    verify(repo, "master", 5)


def test_adversarial_unknown_identity_and_mixed_case_trailer(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    commit(
        repo,
        0,
        ("O'Neil Agent", "oneil@example.com"),
        "subject\n\n  Co-Authored-By: Claude Opus 4.5\nco-AUTHORED-by: X <x@y>\nbody",
        committer=("Copilot", "copilot@example.com"),
    )

    authors = tmp_path / "authors.txt"
    authors.write_text("Author: Seed <seed@example.com>\n", encoding="utf-8")
    mapping, _ = build_mapping(authors)

    rewrite(repo, mapping, "master")

    assert identities(repo) == [(CLAUDE[0], CLAUDE[1], CLAUDE[0], CLAUDE[1])]
    bodies = git(repo, "log", "master", "--format=%B")
    assert "co-authored-by" not in bodies.lower()
    assert "body" in bodies


def test_verify_rejects_bad_identity(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    commit(repo, 0, ("stranger", "stranger@example.com"), "subject")

    with pytest.raises(RuntimeError, match="bad identity"):
        verify(repo, "master", 1)
