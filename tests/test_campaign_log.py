"""--log FILE: crash-pipeline event log for post-mortem of a campaign.

Motivated by a run that showed ``crashes: 11275(4sigs) | coredumps: 3`` with
two crash clusters on disk: the stats line cannot say which signature lacks
files or why. The log records each verdict, save errors, core copies, and an
exit audit of in-memory signatures against the crashes dir.
"""

from __future__ import annotations

import logging
import types
from pathlib import Path

import pytest

from fuzzer_tool.adapters import campaign_log as clog
from fuzzer_tool.adapters.filesystem import crash_signature
from fuzzer_tool.cli.commands import _build_parser
from fuzzer_tool.core import crash_metadata as cm_mod
from fuzzer_tool.services import corpus_manager as cm_service
from fuzzer_tool.services.corpus_manager import CorpusManager

ASAN_STDERR = (
    "==1234==ERROR: AddressSanitizer: heap-buffer-overflow on address 0xdeadbeef\n"
    "    #0 0x4011a0 in parse_header /src/target.c:42\n"
    "    #1 0x401300 in main /src/target.c:99\n"
)
SIG = crash_signature(ASAN_STDERR, -11)


class _Fuzzer:
    """Minimal fuzzer surface read by CorpusManager.save_crash."""

    def __init__(self, tmp_path: Path):
        self.corpus_dir = tmp_path / "corpus"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.crashes_dir = tmp_path / "crashes"
        self.crashes_dir.mkdir(parents=True, exist_ok=True)
        self.corpus = [b"seed-a" * 10]
        self.seed_meta: dict = {}
        self.exec_count = 100
        self.target = "/bin/true"
        self._last_ops_used: list = []
        self._stats = types.SimpleNamespace(format_elapsed=lambda: "1s")
        self._last_regs = None
        self.ptrace_cov = None
        self._last_fault_addr = None
        self.crash_hashes: set[str] = set()
        self.crash_sigs: dict[str, int] = {}
        self.crash_frames: dict = {}
        self.crash_min_sizes: dict = {}
        self.save_smaller = False
        self.crash_blocklist: set = set()
        self.crash_allowlist: set = set()
        self.seen_hashes: set[str] = set()
        self.irreplaceable_hashes: set[str] = set()


@pytest.fixture
def no_enrich(monkeypatch):
    """Skip the nearest-corpus search and GDB replay: not under test."""
    monkeypatch.setattr(cm_mod, "find_nearest_corpus", lambda *a, **k: ("s", 0.5, [], ""))
    monkeypatch.setattr(cm_service, "_gdb_crash_replay", lambda *a: "")


@pytest.fixture
def log_file(tmp_path):
    """Open a campaign log; always closed so no handler leaks across tests."""
    path = tmp_path / "logs" / "campaign.log"
    log = clog.CampaignLog(path)
    log.open()
    yield path
    log.close()


def _text(path: Path) -> str:
    return path.read_text()


class TestCli:
    def test_fuzz_accepts_log(self):
        args = _build_parser().root.parse_args(["fuzz", "t", "--log", "/x/c.log"])
        assert args.log == "/x/c.log"

    def test_log_defaults_off(self):
        assert _build_parser().root.parse_args(["fuzz", "t"]).log is None


class TestCrashEvents:
    def test_novel_then_known(self, tmp_path, log_file, no_enrich):
        mgr = CorpusManager(_Fuzzer(tmp_path))
        name = mgr.save_crash(b"crash-1", -11, ASAN_STDERR)
        mgr.save_crash(b"crash-2", -11, ASAN_STDERR)

        lines = [ln for ln in _text(log_file).splitlines() if " crash " in ln]
        assert len(lines) == 2
        assert "novel" in lines[0] and str(name) in lines[0] and repr(SIG) in lines[0]
        assert "known" in lines[1] and repr(SIG) in lines[1]

    def test_save_error_logged_with_traceback(self, tmp_path, log_file, no_enrich, monkeypatch):
        def boom(*a, **k):
            raise OSError("disk gone")

        monkeypatch.setattr(cm_service, "save_crash", boom)
        with pytest.raises(OSError):
            CorpusManager(_Fuzzer(tmp_path)).save_crash(b"crash-1", -11, ASAN_STDERR)

        text = _text(log_file)
        assert "save_crash failed" in text and "Traceback" in text and "disk gone" in text


class TestCore:
    def test_overwrite_flagged(self, tmp_path, log_file):
        core = tmp_path / "c.core"
        clog.note_core("c", core)
        core.write_bytes(b"x")
        clog.note_core("c", core)

        lines = [ln for ln in _text(log_file).splitlines() if " core " in ln]
        assert "OVERWRITES" not in lines[0]
        assert "OVERWRITES" in lines[1]


class TestExitAudit:
    def test_missing_signature_flagged(self, tmp_path, log_file, no_enrich):
        f = _Fuzzer(tmp_path)
        CorpusManager(f).save_crash(b"crash-1", -11, ASAN_STDERR)
        f.crash_sigs["signal:6@0x0bb"] = 7

        clog.note_exit(f.crash_sigs, f.crashes_dir)

        text = _text(log_file)
        assert f"saved {SIG!r}" in text
        assert "MISSING 'signal:6@0x0bb' x7" in text
        assert "1 of 2 signatures have no files" in text


class TestStart:
    def test_dirs_recorded(self, tmp_path, log_file):
        clog.note_start("fuzzer-tool fuzz t", tmp_path / "c", tmp_path / "x", tmp_path / "s")
        text = _text(log_file)
        assert str(tmp_path / "x") in text and "fuzzer-tool fuzz t" in text


class TestFalsification:
    def test_no_log_when_not_opened(self, tmp_path, no_enrich):
        # Without --log the campaign logger has no file handler: nothing is written.
        CorpusManager(_Fuzzer(tmp_path)).save_crash(b"crash-1", -11, ASAN_STDERR)
        logger = logging.getLogger(clog.LOGGER)
        assert not [h for h in logger.handlers if type(h) is logging.FileHandler]
        assert not logger.isEnabledFor(logging.INFO)

    def test_close_detaches_handlers(self, tmp_path):
        log = clog.CampaignLog(tmp_path / "c.log")
        log.open()
        log.close()
        for name in (clog.LOGGER, clog.PACKAGE_LOGGER):
            hs = logging.getLogger(name).handlers
            assert not [h for h in hs if type(h) is logging.FileHandler]


class TestAdversarial:
    def test_hostile_signature_stays_one_line(self, tmp_path, log_file):
        clog.note_exit({"evil\nsig %s %d": 1}, tmp_path)
        bad = [ln for ln in _text(log_file).splitlines() if ln.startswith("sig %s")]
        assert not bad

    def test_package_warnings_captured_info_not(self, log_file):
        other = logging.getLogger("fuzzer_tool.services.some_module")
        other.warning("warn-line")
        other.info("info-line")
        text = _text(log_file)
        assert "warn-line" in text and "info-line" not in text

    def test_appends_across_opens(self, tmp_path):
        path = tmp_path / "c.log"
        for marker in ("first", "second"):
            log = clog.CampaignLog(path)
            log.open()
            clog.note_start(marker, tmp_path, tmp_path, tmp_path)
            log.close()
        text = path.read_text()
        assert "first" in text and "second" in text
