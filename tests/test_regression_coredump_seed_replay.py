"""Regression: a novel crash dumps its core whatever pass found it.

Cores are armed only after seed calibration (RLIMIT_CORE untouched and no
core written while seeds calibrate). A crash found earlier, by the initial
seed replay or the calibration pass, is queued, not dropped, and dumped when
``_arm_core_dumps`` runs, so crash-on-load corpora still get their cores. The
dump hangs off the single choke point every crash path goes through:
``Fuzzer.save_crash``.
"""

from __future__ import annotations

from types import SimpleNamespace

from fuzzer_tool.services.fuzzer import Fuzzer

_CRASH_NAME = "crash_1796151697_6d28d0df_sig_signal11"


class _CorpusManager:
    def __init__(self, name: str | None):
        self.name = name
        self.calls: list[tuple[bytes, int, str]] = []

    def save_crash(self, data: bytes, returncode: int, stderr: str):
        self.calls.append((data, returncode, stderr))
        return self.name


def _fuzzer(name: str | None, *, save_core: bool, calibration_complete: bool) -> SimpleNamespace:
    f = SimpleNamespace(
        _corpus_manager=_CorpusManager(name),
        save_core=save_core,
        _core_armed=calibration_complete,
        _deferred_cores=[],
        dumped=[],
    )
    f._dump_crash_core = lambda seed, crash_file: f.dumped.append((seed, crash_file))
    return f


def _save(f: SimpleNamespace, data: bytes = b"\x00seed") -> str | None:
    return Fuzzer.save_crash(f, data, -11, "")


def test_novel_crash_dumps_core():
    f = _fuzzer(_CRASH_NAME, save_core=True, calibration_complete=True)
    assert _save(f) == _CRASH_NAME
    assert f.dumped == [(b"\x00seed", _CRASH_NAME)]


def test_no_core_dump_during_calibration_then_flushed_when_armed(monkeypatch):
    """Calibration crash: no dump, no RLIMIT_CORE; armed later it dumps once."""
    import fuzzer_tool.adapters.coredump as cd

    enabled: list[bool] = []
    monkeypatch.setattr(cd, "enable_core_dumps", lambda: enabled.append(True))
    f = _fuzzer(_CRASH_NAME, save_core=True, calibration_complete=False)
    assert _save(f) == _CRASH_NAME
    assert f.dumped == []
    assert enabled == []
    assert f._deferred_cores == [(b"\x00seed", _CRASH_NAME)]
    Fuzzer._arm_core_dumps(f)
    assert enabled == [True]
    assert f.dumped == [(b"\x00seed", _CRASH_NAME)]
    assert f._deferred_cores == []
    assert f._core_armed is True


def test_arm_without_save_core_never_enables(monkeypatch):
    import fuzzer_tool.adapters.coredump as cd

    enabled: list[bool] = []
    monkeypatch.setattr(cd, "enable_core_dumps", lambda: enabled.append(True))
    f = _fuzzer(_CRASH_NAME, save_core=False, calibration_complete=False)
    Fuzzer._arm_core_dumps(f)
    assert enabled == []
    assert f._core_armed is True


def test_no_dump_when_save_core_off():
    f = _fuzzer(_CRASH_NAME, save_core=False, calibration_complete=True)
    assert _save(f) == _CRASH_NAME
    assert f.dumped == []


def test_no_dump_for_duplicate_crash():
    """save_crash returns False for a known signature: nothing new to dump."""
    for name in (None, False, ""):
        f = _fuzzer(name, save_core=True, calibration_complete=True)
        assert _save(f) in (None, False, "")
        assert f.dumped == [], name


def test_regression_run_ended_before_arming_says_why(capsys):
    """A run that ends mid-calibration (Ctrl-C, an error) still names each queued
    crash and why it has no core (they were dropped silently); control: nothing
    queued, nothing printed."""
    f = _fuzzer(_CRASH_NAME, save_core=True, calibration_complete=False)
    Fuzzer._drop_deferred_cores(f)
    assert capsys.readouterr().out == ""

    assert _save(f) == _CRASH_NAME
    Fuzzer._drop_deferred_cores(f)
    out = capsys.readouterr().out
    assert "[!coredump]" in out and _CRASH_NAME in out
    assert f._deferred_cores == []
    assert f.dumped == []  # no target runs during shutdown
