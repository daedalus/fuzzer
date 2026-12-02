"""TLA+ models derived from the crash-publish / hang-dedup ASTs.

Two things keep them honest:

* ``tools/tla_extract.py crash_publish`` executes the real ``save_crash`` /
  ``_publish_crash`` / ``resync_crash_sigs`` ASTs over an abstract filesystem and
  emits an explicit-state module; TLC checks the invariants. A mutated ``Init``
  must fail each named invariant.
* ``TestRealCode`` replays the same properties against the real functions on a
  temp dir: a write/rename fault leaves no partial cluster, a replacement drops
  the old cluster, resume re-derives the saved signatures.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_extract  # noqa: E402

from fuzzer_tool.adapters import filesystem  # noqa: E402
from fuzzer_tool.services.corpus_manager import CorpusManager  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")

_READONLY = 0o444
_REPRO = 0o755


# ── TLC ─────────────────────────────────────────────────────────────


def _tlc(tmp: Path, model: tla_extract.Model, spec: str | None = None) -> set[str]:
    """Violated invariant names of *model* (empty: clean)."""
    tmp.mkdir(exist_ok=True)
    (tmp / f"{model.name}.tla").write_text(spec if spec is not None else model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    out = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", str(_JAR), "tlc2.TLC", "-deadlock", "-continue",
         "-workers", "1", "-cleanup", "-metadir", str(tmp / "s"),
         "-config", f"{model.name}.cfg", model.name],
        cwd=tmp, capture_output=True, text=True, check=False,
    ).stdout  # fmt: skip
    assert "Error: Parsing" not in out and "Fatal" not in out, out[-600:]
    return set(re.findall(r"Invariant (\w+) is violated", out))


@pytest.fixture(scope="module")
def crash_model() -> tla_extract.Model:
    return tla_extract._build_crash_publish()


@pytest.fixture(scope="module")
def hang_model() -> tla_extract.Model:
    return tla_extract._build_hang_dedup()


@needs_tlc
def test_crash_invariants_hold(tmp_path, crash_model):
    assert _tlc(tmp_path, crash_model) == set()


@needs_tlc
def test_hang_invariants_hold(tmp_path, hang_model):
    assert _tlc(tmp_path, hang_model) == set()


def _with_bad_init(model: tla_extract.Model, bad: str) -> str:
    """Append *bad* to the model's Init set (a non-vacuous invariant control)."""
    line = re.search(r"^Init == w \\in \{.*\}$", model.tla, re.M)
    assert line is not None
    names = re.findall(r"S\d+", line.group(0))
    new = f"BAD == {bad}\n\nInit == w \\in {{{', '.join(names + ['BAD'])}}}"
    return model.tla.replace(line.group(0), new, 1)


def _partial_cluster():
    s = tla_extract._empty_crash()
    s["files"] = frozenset({f"crashes/{tla_extract._base(1, 'sA')}.bin"})
    return tla_extract._crash_literal(s)


def _lost_reproducer():
    s = tla_extract._empty_crash()
    cl = tla_extract._cluster(0, "sA")
    s["files"] = cl
    s["ro"] = frozenset(f for f in cl if not f.endswith(".sh"))
    s["resynced"] = True
    return tla_extract._crash_literal(s)


def _resave():
    s = tla_extract._empty_crash()
    s["resave"] = True
    return tla_extract._crash_literal(s)


def _not_readonly():
    s = tla_extract._empty_crash()
    s["files"] = frozenset({f"crashes/{tla_extract._base(1, 'sA')}.bin"})
    return tla_extract._crash_literal(s)


def _dot_file():
    s = tla_extract._empty_crash()
    tmp = f"crashes/.{tla_extract._base(1, 'sA')}.bin.tmp"
    s["files"] = frozenset({tmp})
    s["ro"] = frozenset({tmp})
    return tla_extract._crash_literal(s)


def _dup_hang():
    s = tla_extract._empty_hang()
    s["saves"] = (("e1", 2),)
    return tla_extract._hang_literal(s)


def _dup_timeout():
    s = tla_extract._empty_hang()
    s["timeouts"] = (("hA", 2),)
    return tla_extract._hang_literal(s)


def _stale_hang():
    s = tla_extract._empty_hang()
    s["last_saved"] = True
    return tla_extract._hang_literal(s)


_CRASH_MUTANTS = {
    "NoPartialSet": _partial_cluster,
    "NoLostReproducer": _lost_reproducer,
    "NoResave": _resave,
    "FilesReadOnly": _not_readonly,
    "NoDotFiles": _dot_file,
}
_HANG_MUTANTS = {
    "NoDuplicateHang": _dup_hang,
    "NoTimeoutDup": _dup_timeout,
    "SavedHangFresh": _stale_hang,
}


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_CRASH_MUTANTS))
def test_crash_mutant_fails_its_invariant(tmp_path, crash_model, invariant):
    spec = _with_bad_init(crash_model, _CRASH_MUTANTS[invariant]())
    assert invariant in _tlc(tmp_path, crash_model, spec)


@needs_tlc
@pytest.mark.parametrize("invariant", sorted(_HANG_MUTANTS))
def test_hang_mutant_fails_its_invariant(tmp_path, hang_model, invariant):
    spec = _with_bad_init(hang_model, _HANG_MUTANTS[invariant]())
    assert invariant in _tlc(tmp_path, hang_model, spec)


# ── real code replay ────────────────────────────────────────────────


def _verdict(sig: str, h: str, *, replaces: bool = False) -> filesystem.CrashVerdict:
    return filesystem.CrashVerdict(
        True, h, sig, "", None, sig if replaces else None, False, False, replaces
    )


def _save(crashes: Path, data: bytes, sig: str, h: str, *, replaces=False):
    return filesystem.save_crash(
        data,
        -11,
        "stderr",
        crashes,
        set(),
        {},
        crash_min_sizes={},
        verdict=_verdict(sig, h, replaces=replaces),
    )


def test_real_publish_matches_model_artifacts(tmp_path):
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    base = _save(crashes, b"xxxxx", "sig1", "hA")

    names = {p.name for p in crashes.iterdir()}
    assert names == {f"{base}{e}" for e in tla_extract._EXTS}
    for p in crashes.iterdir():
        want = _REPRO if p.suffix == ".sh" else _READONLY
        assert p.stat().st_mode & 0o777 == want

    state = tla_extract._run_save(tla_extract._empty_crash(), "sA", "hA", "novel", -1)
    assert {f.rsplit(".", 1)[1] for f in state["files"]} == {
        e.lstrip(".") for e in tla_extract._EXTS
    }
    assert {f for f in state["files"] if not f.endswith(".sh")} <= state["ro"]


def test_real_write_fault_leaves_no_cluster(tmp_path, monkeypatch):
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    real = Path.write_bytes
    calls = {"n": 0}

    def flaky(self, data):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("injected")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    with pytest.raises(OSError):
        _save(crashes, b"xxxxx", "sig1", "hA")
    monkeypatch.undo()
    assert list(crashes.iterdir()) == []


def test_real_rename_fault_keeps_old_cluster(tmp_path, monkeypatch):
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    ts = iter([1000, 1001])
    monkeypatch.setattr(filesystem.time, "time", lambda: next(ts))
    old = _save(crashes, b"xxxxx", "sig1", "hA")
    before = {p.name for p in crashes.iterdir()}

    real = filesystem.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("injected")
        return real(src, dst)

    monkeypatch.setattr(filesystem.os, "replace", flaky)
    with pytest.raises(OSError):
        _save(crashes, b"yy", "sig1", "hB", replaces=True)
    monkeypatch.undo()

    assert {p.name for p in crashes.iterdir()} == before
    assert (crashes / f"{old}.bin").is_file()


def test_real_replacing_save_evicts_old_cluster(tmp_path, monkeypatch):
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    ts = iter([1000, 1001])
    monkeypatch.setattr(filesystem.time, "time", lambda: next(ts))
    old = _save(crashes, b"xxxxx", "sig1", "hA")
    new = _save(crashes, b"yy", "sig1", "hB", replaces=True)

    assert old != new
    remaining = {p.name for p in crashes.iterdir()}
    assert remaining == {f"{new}{e}" for e in tla_extract._EXTS}
    assert all(old not in n for n in remaining)


def test_real_resume_resyncs_saved_sig(tmp_path):
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    _save(crashes, b"xxxxx", "sig1", "hA")

    saved = filesystem.saved_crash_sigs(crashes)
    assert saved
    f = SimpleNamespace(crashes_dir=crashes, crash_sigs={})
    CorpusManager(f).resync_crash_sigs()
    assert f.crash_sigs == {s: 1 for s in saved}

    # The model's _sidecar_sig abstraction is the filename's sig field.
    state = tla_extract._run_resync(tla_extract._saved_crash("sA", resynced=False))
    assert dict(state["sigs"]) == {"sA": 1}
