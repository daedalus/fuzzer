"""Bench set ``sqlite_ijon``: the SQLite target with IJON annotations.

The set exists to A/B the ``--ijon`` feedback arm, so it must point at the
``_ijon`` build (annotations compiled in), use the SQLite dictionary, and be
seeded from the sqlite_ijon corpus pack.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools" / "lib"))

from eval_set import SEED_DIRS, TARGET_SETS  # noqa: E402

_SET = "sqlite_ijon"


def test_targets_the_ijon_build():
    targets = [t for t, _ in TARGET_SETS[_SET]]
    assert targets
    assert all(t.endswith("sqlite_read_ijon.so") for t in targets)


def test_falsify_flags_are_sqlite_specific():
    (_, flags), *_ = TARGET_SETS[_SET]
    assert "dictionaries/sqlite.dict" in flags
    assert "wav.dict" not in flags and "json.dict" not in flags


def test_adversarial_target_is_produced_by_the_build():
    """A set pointing at a binary nobody builds would skip every cell."""
    build = (_ROOT / "tools" / "build_targets.sh").read_text()
    assert "build_sqlite_ijon()" in build
    assert "sqlite_read_ijon.so" in build


def test_seeded_from_the_sqlite_ijon_pack():
    (target, _), *_ = TARGET_SETS[_SET]
    pack = SEED_DIRS.get(target)
    assert pack is not None, "cells would start from an empty corpus"
    assert pack.name == "corpus_sqlite_ijon"


def test_replication_alias_shares_the_target():
    """sqlite_ijon_b is the same cells under another results file; the corpus
    and seeds are what must differ (Hard Rule 68), passed at run time."""
    assert TARGET_SETS["sqlite_ijon_b"] == TARGET_SETS["sqlite_ijon"]
