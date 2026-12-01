"""Regression: a novel crash dumps its core whatever pass found it.

The initial seed replay and the calibration pass run before/outside the main
loop, so any gate on a "calibration finished" flag silently drops cores for
exactly the crash-on-load corpora ``--save-core`` exists to explain. The dump
must hang off the single choke point every crash path goes through:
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
        calibration_complete=calibration_complete,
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


def test_dumps_core_before_calibration_completes():
    """The initial seed replay runs with the flag still False; it must dump."""
    f = _fuzzer(_CRASH_NAME, save_core=True, calibration_complete=False)
    assert _save(f) == _CRASH_NAME
    assert f.dumped == [(b"\x00seed", _CRASH_NAME)]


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
