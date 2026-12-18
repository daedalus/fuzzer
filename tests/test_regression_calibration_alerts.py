"""Regression: startup calibration published crash alerts.

Seed replay, ``--calibrate`` and seed calibration run known corpus inputs;
a crashing seed sent a push (and email) per run. Alerts are muted until the
fuzz loop starts; crashes are still saved.
"""

from unittest.mock import MagicMock, patch

from fuzzer_tool.core.run_mode import Switch
from fuzzer_tool.services import corpus_manager as cm_service
from fuzzer_tool.services.corpus_manager import CorpusManager
from tests.test_push import ASAN_STDERR
from tests.test_regression_crash_triage_cost import _Fuzzer
from tests.test_regression_end_of_run_persistence import _make_fuzzer

_CRASH_TITLE = "[fuzzer-tool] crash "


def _manager(tmp_path, monkeypatch):
    monkeypatch.setattr(cm_service, "_gdb_crash_replay", lambda *a: "")
    f = _Fuzzer(tmp_path)
    f.email_on_crash = None
    f._push = MagicMock()
    return f, CorpusManager(f)


def test_regression_calibration_alerts_muted(tmp_path, monkeypatch):
    # Falsification: muted -> saved, not pushed; live again -> pushed.
    f, mgr = _manager(tmp_path, monkeypatch)

    mgr.set_alerts(Switch.OFF)
    assert mgr.save_crash(b"crash-a", -11, ASAN_STDERR)
    assert f._push.notify.call_count == 0

    mgr.set_alerts(Switch.ON)
    assert mgr.save_crash(b"crash-b", -6, "SUMMARY: AddressSanitizer: heap-use-after-free x")
    assert f._push.notify.call_count == 1


def test_regression_calibration_alerts_mail_muted(tmp_path, monkeypatch):
    # Email is the other publish path; it must be gated the same way.
    f, mgr = _manager(tmp_path, monkeypatch)
    f.email_on_crash = object()

    with patch.object(CorpusManager, "_mail_crash") as mail:
        mgr.set_alerts(Switch.OFF)
        mgr.save_crash(b"crash-a", -11, ASAN_STDERR)
    mail.assert_not_called()


def test_regression_calibration_alerts_run(tmp_path):
    # Adversarial: every seed crashes through run()'s whole startup.
    f = _make_fuzzer(tmp_path)
    f._push = MagicMock()
    seeds = set(f.corpus)  # loaded (padded) seed bytes

    def _run(data):
        return (-11, ASAN_STDERR) if data in seeds else (0, "")

    with patch.object(f, "_run_target", side_effect=_run):
        f.run(max_execs=3)

    assert f.crash_count >= 1
    # started/starting lifecycle pushes are expected; crash pushes are not.
    titles = [c.args[0].title for c in f._push.notify.call_args_list]
    assert titles, "lifecycle pushes missing: the mock no longer observes notify"
    assert not [t for t in titles if t.startswith(_CRASH_TITLE)], titles
    assert f._corpus_manager._alerts is Switch.ON
