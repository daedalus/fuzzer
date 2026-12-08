"""formal/tla/CrashPublish.tla: how one crash signature reaches disk.

TLC checks the claim config (Kill = FALSE) and the witness (Kill = TRUE: what a
SIGKILL mid-publish breaks); each behaviour flag flipped must fail a named
invariant. The replay drives the real save_crash through the same scenarios
(fresh save, smaller trigger under a new base, same-second collision) with a
fault at every write and rename, and checks the model's invariants on disk.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters import filesystem  # noqa: E402
from fuzzer_tool.adapters.filesystem import save_crash  # noqa: E402
from tests.support import tla_live as live  # noqa: E402
from tests.support import tla_reach as reach  # noqa: E402

_TLA = Path(__file__).resolve().parent.parent / "formal" / "tla"
_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

ASAN = "==1==ERROR: AddressSanitizer: heap-use-after-free on address 0x1\n    #0 0x401 in f\n"
EXTS = {".bin", ".txt", ".json", ".sh", ".hex"}
_READONLY = 0o444
_REPRO = 0o755
_T0 = 1_796_000_000


# ── TLC ─────────────────────────────────────────────────────────────


def _tlc(tmp: Path, cfg: str, spec: str | None = None) -> set[str]:
    """Violated invariant names under *cfg*; a run with no verdict fails."""
    (tmp / "CrashPublish.tla").write_text(spec or (_TLA / "CrashPublish.tla").read_text())
    shutil.copy(_TLA / cfg, tmp / cfg)
    res = tla_extract.run_spec(tmp, "CrashPublish", _JAR, cfg=cfg, workers=4)
    assert res.completed, res.violations
    return set(res.violations)


@needs_tlc
def test_claim_holds(tmp_path):
    assert _tlc(tmp_path, "CrashPublish.cfg") == set()


@needs_tlc
def test_kill_witness(tmp_path):
    """SIGKILL mid-publish: a reader can see a half set and dot-files survive.
    AtomicVisibility fails even without a kill (renames are not atomic as a group).
    KnownImpliesReproducer holds: a half set is not "on disk" (test below).
    FailureLeavesOld: a later failed save rolls back, but a .bak a kill left is still
    there (the NoLeftovers dot-files, reached since half sets are republished)."""
    assert _tlc(tmp_path, "CrashPublishWitness.cfg") == {
        "AtomicVisibility",
        "FailureLeavesOld",
        "NoLeftovers",
        "OneClusterOnDisk",
        "QuiescentCoherent",
        "QuiescentNoPartial",
    }


_REACH = reach.cfg_witnesses("CrashPublishReach.cfg")


def test_reach_cfg_matches_spec():
    """Every Reach_* in the spec is checked, and the cfg names nothing else."""
    assert sorted(_REACH) == sorted(reach.spec_witnesses("CrashPublish"))


@needs_tlc
@pytest.mark.parametrize("witness", _REACH)
def test_invariant_guard_is_reached(tmp_path, witness):
    """Under the claim (Kill = FALSE) each guarded invariant is entered in the case that
    matters: its witness ~(case) is violated."""
    assert reach.violated(tmp_path, "CrashPublish", "CrashPublishReach.cfg", witness, _JAR) == {
        witness
    }


@needs_tlc
def test_unreached_witness_is_not_reported(tmp_path):
    """Adversarial: a case no state enters (a negative save count) yields no violation,
    so the test above cannot pass for a witness whose case is never reached."""
    body = (_TLA / "CrashPublish.tla").read_text().rsplit("====", 1)[0]
    (tmp_path / "CrashPublish.tla").write_text(body + "Reach_Never == ~(saves < 0)\n====\n")
    (tmp_path / "One.cfg").write_text(
        re.sub(
            r"^INVARIANT .*$",
            "INVARIANT Reach_Never",
            (_TLA / "CrashPublishReach.cfg").read_text(),
            flags=re.M,
        )
    )
    res = tla_extract.run_spec(tmp_path, "CrashPublish", _JAR, cfg="One.cfg", workers=4)
    assert res.completed, res.violations
    assert set(res.violations) == set()


# ── liveness: every started save ends ──────────────────────────────


@needs_tlc
def test_save_ends_under_fairness(tmp_path):
    assert live.check(tmp_path, "CrashPublish", "CrashPublishLive.cfg", _JAR) is live.Verdict.HOLDS


@needs_tlc
def test_save_ends_needs_exit_fairness(tmp_path):
    """Falsification: fair on the working steps only, a save can stall before SetMin /
    Cleanup. SaveEnds rests on those exit steps being taken."""
    assert (
        live.check(tmp_path, "CrashPublish", "CrashPublishLiveWorkOnly.cfg", _JAR)
        is live.Verdict.VIOLATED
    )


@needs_tlc
def test_save_ends_catches_livelock(tmp_path):
    """Adversarial: an eviction that never unlinks loops forever even under full fairness."""
    text = (_TLA / "CrashPublish.tla").read_text()
    old = "THEN \\E s \\in E : (disk' = [disk EXCEPT ![s] = NONE])"
    assert text.count(old) == 1, old
    mutant = text.replace(old, "THEN \\E s \\in E : (disk' = disk)")
    assert (
        live.check(tmp_path, "CrashPublish", "CrashPublishLive.cfg", _JAR, mutant)
        is live.Verdict.VIOLATED
    )


_MUTANTS = [
    # write the finals directly: a failed write leaves a partial set
    ("StageFirst", "QuiescentNoPartial"),
    # evict the old cluster before publishing: a failed publish loses both
    ("PublishFirst", "FailureLeavesOld"),
    # keep the signature known after a failed save: no reproducer behind it
    ("MemRollback", "KnownImpliesReproducer"),
    # the eviction deletes the new base too
    ("EvictSparesKeep", "KnownImpliesReproducer"),
    # chmod after the rename: a writable artifact is visible
    ("ChmodBeforeRename", "ModesOK"),
    # rollback drops the set-aside file instead of restoring it
    ("RollbackRestores", "FailureLeavesOld"),
]


@needs_tlc
@pytest.mark.parametrize(("flag", "invariant"), _MUTANTS)
def test_flag_mutant_fails_its_invariant(tmp_path, flag, invariant):
    text = (_TLA / "CrashPublish.tla").read_text()
    old = f"{flag:<18}== TRUE"
    assert text.count(old) == 1, old
    assert invariant in _tlc(tmp_path, "CrashPublish.cfg", text.replace(old, f"{flag:<18}== FALSE"))


@needs_tlc
def test_regression_any_file_counts_as_saved(tmp_path):
    """Mutant: save_crash's on-disk check takes any file of the cluster. After a kill
    mid-publish the recurring crash is skipped and its set stays half written. Only a
    kill leaves a half set at rest, so the claim config cannot show it."""
    text = (_TLA / "CrashPublish.tla").read_text()
    old = f"{'FullSetCheck':<18}== TRUE"
    assert text.count(old) == 1, old
    mutant = text.replace(old, f"{'FullSetCheck':<18}== FALSE")
    (tmp_path / "w").mkdir()
    (tmp_path / "c").mkdir()
    assert "KnownImpliesReproducer" in _tlc(tmp_path / "w", "CrashPublishWitness.cfg", mutant)
    assert "KnownImpliesReproducer" not in _tlc(tmp_path / "c", "CrashPublish.cfg", mutant)


# ── assumptions: each one is load-bearing ──────────────────────────

_ROLLBACK_EXC = """RollbackExc ==
    /\\ pc = "rollback" /\\ j >= 1
    /\\ pc' = "cleanup"
    /\\ UNCHANGED <<disk, tmp, bak, tb, ver, k, d, j, rep, prevKnown, sigKnown, minSz, snap, saves, sz>>

"""


@needs_tlc
def test_assumption_rollback_never_fails(tmp_path):
    """Falsification: the model (and _Faults in the replay) assume a rollback rename
    cannot fail. Let it fail midway and FailureLeavesOld breaks: the assumption is
    load-bearing, so the code's guarantee holds only while rollback renames succeed."""
    text = (_TLA / "CrashPublish.tla").read_text()
    anchor, step = "Exhausted ==", "\\/ Rollback \\/ RollbackDone"
    assert text.count(anchor) == 1 and text.count(step) == 1
    mutant = text.replace(anchor, _ROLLBACK_EXC + anchor).replace(
        step, "\\/ Rollback \\/ RollbackExc \\/ RollbackDone"
    )
    got = reach.violated(
        tmp_path, "CrashPublish", "CrashPublish.cfg", "FailureLeavesOld", _JAR, mutant
    )
    assert got == {"FailureLeavesOld"}


# ── real code, same invariants ──────────────────────────────────────


class _Faults:
    """Count writes/renames under *root*; raise OSError at call *fail_at* (once).
    Rollback renames (from a .bak) never fail: the model's Rollback cannot."""

    def __init__(self, root: Path, fail_at: int | None):
        self.root, self.fail_at, self.n = str(root), fail_at, 0

    def _tick(self, path) -> None:
        if not str(path).startswith(self.root):
            return
        k, self.n = self.n, self.n + 1
        if k == self.fail_at:
            raise OSError("ENOSPC (injected)")

    def install(self, monkeypatch) -> None:
        real_write, real_replace = Path.write_bytes, os.replace

        def write_bytes(p, data):
            self._tick(p)
            return real_write(p, data)

        def replace(src, dst):
            if not str(src).endswith(".bak"):
                self._tick(src)
            return real_replace(src, dst)

        monkeypatch.setattr(Path, "write_bytes", write_bytes)
        monkeypatch.setattr(filesystem.os, "replace", replace)


def _disk(d: Path) -> dict[str, tuple[bytes, int]]:
    return {p.name: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode)) for p in d.iterdir()}


def _bases(d: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p in d.iterdir():
        if p.name.startswith("crash_"):
            out.setdefault(p.stem, set()).add(p.suffix)
    return out


def _invariants(d: Path, sigs: dict[str, int], failed: bool, before) -> list[str]:
    """The model's quiescent invariants over the real directory."""
    bad = []
    bases = _bases(d)
    if any(exts != EXTS for exts in bases.values()):
        bad.append("QuiescentNoPartial")
    for name, (_, mode) in _disk(d).items():
        if name.startswith("crash_") and mode != (_REPRO if name.endswith(".sh") else _READONLY):
            bad.append("ModesOK")
    if any(p.name.startswith(".") for p in d.iterdir()):
        bad.append("NoLeftovers")
    if failed and _disk(d) != before:
        bad.append("FailureLeavesOld")
    if sigs and not bases:
        bad.append("KnownImpliesReproducer")
    if not failed and len(bases) > 1:
        bad.append("OneClusterOnDisk")
    return bad


def _scenario(tmp: Path, monkeypatch, kind: str, fail_at: int | None):
    """Run one save; returns (violations, faultable ops counted, base names on disk)."""
    d = tmp / "crashes"
    d.mkdir(parents=True)
    sigs: dict[str, int] = {}
    mins: dict[str, int] = {}
    clock = iter([_T0, _T0 if kind == "collision" else _T0 + 5])
    monkeypatch.setattr(filesystem.time, "time", lambda: next(clock))
    if kind == "fresh":
        next(clock)
    else:
        assert save_crash(b"xxxx", 1, ASAN, d, set(), sigs, crash_min_sizes=mins)

    before, sigs_before = _disk(d), dict(sigs)
    faults = _Faults(d, fail_at)
    faults.install(monkeypatch)
    failed = False
    try:
        save_crash(
            b"x" if kind != "fresh" else b"xx", 1, ASAN, d, set(), sigs, crash_min_sizes=mins
        )
    except OSError:
        failed = True
        assert sigs == sigs_before  # MemRollback
    monkeypatch.undo()
    return _invariants(d, sigs, failed, before), faults.n, set(_bases(d))


def _base_at(tmp: Path, ts: int) -> str:
    """The one base on disk whose name carries timestamp *ts*."""
    names = {b for b in _bases(tmp / "crashes") if b.startswith(f"crash_{ts}_")}
    assert len(names) == 1, names
    return names.pop()


@pytest.mark.parametrize("kind", ["fresh", "smaller", "collision"])
def test_replay_fault_at_every_step(tmp_path, monkeypatch, kind):
    """Control first: no fault, clean; then a fault at each write/rename."""
    bad, ops, bases = _scenario(tmp_path / "none", monkeypatch, kind, None)
    assert bad == [] and ops >= len(EXTS) * 2
    # The save published (not a duplicate): one base, the new one unless it collided.
    assert bases == {_base_at(tmp_path / "none", _T0 if kind == "collision" else _T0 + 5)}

    for k in range(ops):
        bad, _, _ = _scenario(tmp_path / f"f{k}", monkeypatch, kind, k)
        assert bad == [], (kind, k, bad)


def test_replay_catches_broken_rollback(tmp_path, monkeypatch):
    """Adversarial: the replay oracle sees a rollback that restores nothing."""
    monkeypatch.setattr(filesystem, "_roll_back", lambda done, staged: None)
    last = len(EXTS) * 2 - 1  # the final rename: four already landed
    bad, _, _ = _scenario(tmp_path, monkeypatch, "smaller", last)
    assert "FailureLeavesOld" in bad
