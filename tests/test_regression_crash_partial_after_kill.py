"""Regression: a half-published crash set counted as saved for good.

A SIGKILL mid-publish leaves some of a cluster's files on disk. After the restart
the same crash recurs; save_crash's "pruned from memory but on disk" check saw a
file of the cluster and returned False, so the set was never completed.
(CrashPublishWitness.cfg: KnownImpliesReproducer.)
"""

import pytest

from fuzzer_tool.adapters import filesystem as fs

_SEGV_RC = -11
_DATA = b"A" * 32
_SET = {".bin", ".txt", ".json", ".sh", ".hex"}


def _save(crashes_dir):
    return fs.save_crash(_DATA, _SEGV_RC, "", crashes_dir, set(), {}, crash_min_sizes={})


def _sets(crashes_dir) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for f in crashes_dir.glob("crash_*"):
        out.setdefault(f.stem, set()).add(f.suffix)
    return out


def _killed_mid_publish(crashes_dir, keep: set[str]) -> str:
    """A first save whose publish was cut off: only *keep* of its files landed."""
    base = _save(crashes_dir)
    for f in crashes_dir.glob(f"{base}.*"):
        if f.suffix not in keep:
            f.unlink()
    return base


@pytest.mark.parametrize("keep", [{".bin"}, {".bin", ".txt", ".json", ".sh"}, {".hex"}])
def test_regression_crash_partial_after_kill(tmp_path, monkeypatch, keep):
    """The recurring crash is published in full; the stale half set is gone."""
    old = _killed_mid_publish(tmp_path, keep)
    assert not fs.crash_saved(tmp_path, _sig(tmp_path, old))

    monkeypatch.setattr(fs.time, "time", lambda: int(old.split("_")[1]) + 1)
    new = _save(tmp_path)
    assert new and new != old
    assert _sets(tmp_path) == {new: _SET}
    assert fs.crash_saved(tmp_path, _sig(tmp_path, new))


def test_complete_set_still_deduped(tmp_path):
    """Falsification: a full set on disk (pruned from memory) is still not saved twice."""
    old = _save(tmp_path)
    assert _save(tmp_path) is False
    assert _sets(tmp_path) == {old: _SET}


def test_min_alone_is_not_a_set(tmp_path, monkeypatch):
    """Adversarial: a shrunk .min (optional extra) left alone does not count as saved."""
    old = _killed_mid_publish(tmp_path, set())
    (tmp_path / f"{old}{fs.MIN_CRASH_EXT}").write_bytes(b"A")

    monkeypatch.setattr(fs.time, "time", lambda: int(old.split("_")[1]) + 1)
    new = _save(tmp_path)
    assert new and _sets(tmp_path) == {new: _SET}


def _sig(crashes_dir, base: str) -> str:
    """The signature crash_saved hashes to this base's cluster id."""
    v = fs.classify_crash(_DATA, _SEGV_RC, "", set(), {})
    assert fs.CrashMetadata().build_cluster_id(v.signature) == base.split("_")[2]
    return v.signature
