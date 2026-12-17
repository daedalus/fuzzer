"""Regression: --crash-blacklist ignores a known-noise crash signature.

A blacklisted crash is still detected and counted in ``crash_count``, but it
must not be triaged, deduped, enriched or saved: by the time the first bug is
found, most crashing executions are repeats of signatures nobody wants.
Matching is exact on the crash signature (or the one it dedups into), so a
near miss (a different crash site, a prefix) is not silently swallowed.
"""

import types
from pathlib import Path
from types import SimpleNamespace

from fuzzer_tool.cli.commands import (
    DEFAULT_CRASH_BLACKLIST,
    _crash_blacklist_path,
    _load_crash_blacklist,
)
from fuzzer_tool.core.crash_symbols import CrashSymbol, SymFrame
from fuzzer_tool.services.corpus_manager import CorpusManager

# Low 12 bits of each frame PC: ASLR-stable page offsets.
PCS = (0x1BB, 0x8CE, 0x42A)
SIG = "signal:6@0x1bb@0x8ce@0x42a"


def _shim() -> CrashSymbol:
    return CrashSymbol(signal=6, frames=[SymFrame(pc=pc) for pc in PCS])


ASAN_A = (
    "==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0xdeadbeef\n"
    "    #0 0x4011a0 in parse_header /src/t.c:42\n"
    "    #1 0x4011c0 in read /src/t.c:60\n"
    "    #2 0x401300 in main /src/t.c:99\n"
)
# One extra inlined frame: fuzzy-matches ASAN_A for dedup.
ASAN_B = (
    "==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0xdeadbeef\n"
    "    #0 0x4011a0 in parse_header /src/t.c:42\n"
    "    #1 0x4011b0 in read_inlined /src/t.c:50\n"
    "    #2 0x4011c0 in read /src/t.c:60\n"
    "    #3 0x401300 in main /src/t.c:99\n"
)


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
        self.crash_blacklist: set[str] = set()
        self.crash_blacklist_hits = 0
        self.seen_hashes: set[str] = set()
        self.irreplaceable_hashes: set[str] = set()
        self._pending_crash_sym = None


class TestLoader:
    def test_comments_blanks_and_summary_count(self, tmp_path):
        path = tmp_path / "blacklist.txt"
        path.write_text(f"# known noise\n\n{SIG} (72x)\n  \nsignal:5@0x35a\n")
        assert _load_crash_blacklist(str(path)) == {SIG, "signal:5@0x35a"}

    def test_missing_file_warns_and_disables(self, tmp_path, capsys):
        assert _load_crash_blacklist(str(tmp_path / "nope.txt")) is None
        assert "not found" in capsys.readouterr().out

    def test_no_path_is_none(self):
        assert _load_crash_blacklist(None) is None


class TestDefaultLookup:
    def test_corpus_default_is_used(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        default = corpus / DEFAULT_CRASH_BLACKLIST
        default.write_text(SIG + "\n")

        path = _crash_blacklist_path(SimpleNamespace(crash_blacklist=None), str(corpus))
        assert path == str(default)
        assert _load_crash_blacklist(path) == {SIG}

    def test_explicit_flag_wins_over_default(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / DEFAULT_CRASH_BLACKLIST).write_text(SIG + "\n")
        explicit = tmp_path / "explicit.txt"

        args = SimpleNamespace(crash_blacklist=str(explicit))
        assert _crash_blacklist_path(args, str(corpus)) == str(explicit)

    def test_no_default_file_is_none(self, tmp_path):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        assert _crash_blacklist_path(SimpleNamespace(crash_blacklist=None), str(corpus)) is None

    def test_directory_named_like_the_default_is_ignored(self, tmp_path):
        corpus = tmp_path / "corpus"
        (corpus / DEFAULT_CRASH_BLACKLIST).mkdir(parents=True)
        assert _crash_blacklist_path(SimpleNamespace(crash_blacklist=None), str(corpus)) is None


class TestWiring:
    def test_cli_flag_parses(self, tmp_path):
        from fuzzer_tool.cli.commands import _build_parser

        path = tmp_path / "blacklist.txt"
        ns = _build_parser().root.parse_args(["fuzz", "t", "--crash-blacklist", str(path)])
        assert ns.crash_blacklist == str(path)

    def test_fuzzer_holds_blacklist(self, tmp_path):
        from fuzzer_tool.services.fuzzer import Fuzzer

        f = Fuzzer(
            target="/bin/true",
            corpus_dir=str(tmp_path / "corpus"),
            crashes_dir=str(tmp_path / "crashes"),
            max_len=64,
            timeout=1,
            mutations_per_input=2,
            crash_blacklist={SIG},
        )
        assert f.crash_blacklist == {SIG}
        assert f.crash_blacklist_hits == 0

    def test_corpus_default_reaches_fuzzer(self, tmp_path, monkeypatch):
        from fuzzer_tool.cli import commands
        from tests import test_commands_extended

        args = test_commands_extended.TestCmdFuzzConstruction()._make_default_args(tmp_path)
        corpus = Path(args.corpus)
        corpus.mkdir(parents=True)
        (corpus / DEFAULT_CRASH_BLACKLIST).write_text(SIG + "\n")
        captured = {}

        def fake_fuzzer(**kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(run=lambda max_execs=0: 0)

        monkeypatch.setattr(commands, "Fuzzer", fake_fuzzer)
        assert commands.cmd_fuzz(args) == 0
        assert captured["crash_blacklist"] == {SIG}


class TestBlacklistedCrashIsIgnored:
    def test_matching_signature_is_not_saved_or_counted(self, tmp_path):
        f = _Fuzzer(tmp_path)
        f.crash_blacklist = {SIG}
        f._pending_crash_sym = _shim()
        mgr = CorpusManager(f)

        assert mgr.save_crash(b"crash-input", -6, "") is False
        assert f.crash_blacklist_hits == 1
        # Ignored, not processed: no signature bookkeeping, no files.
        assert f.crash_sigs == {}
        assert f.crash_hashes == set()
        assert list(f.crashes_dir.iterdir()) == []

    def test_non_matching_crash_is_still_saved(self, tmp_path):
        """Falsification: the ignore comes from the match, not the crash."""
        f = _Fuzzer(tmp_path)
        f.crash_blacklist = {"signal:6@0x999@0x888@0x777"}
        f._pending_crash_sym = _shim()
        mgr = CorpusManager(f)

        assert mgr.save_crash(b"crash-input", -6, "") is not False
        assert f.crash_blacklist_hits == 0
        assert f.crash_sigs[SIG] == 1

    def test_near_miss_is_not_blacklisted(self, tmp_path):
        """Adversarial: prefix, case, and a different site must not match."""
        f = _Fuzzer(tmp_path)
        f.crash_blacklist = {
            SIG.rsplit("@", 1)[0],  # prefix
            SIG.upper(),  # case
            SIG[:-1] + "b",  # one frame off
        }
        f._pending_crash_sym = _shim()
        mgr = CorpusManager(f)

        assert mgr.save_crash(b"crash-input", -6, "") is not False
        assert f.crash_blacklist_hits == 0

    def test_variant_matches_by_its_own_signature(self, tmp_path):
        """A fuzzy variant dedups into a known bug; blacklisting the variant
        line itself must still ignore it."""
        from fuzzer_tool.adapters.filesystem import crash_signature

        f = _Fuzzer(tmp_path)
        mgr = CorpusManager(f)
        assert mgr.save_crash(b"first", -11, ASAN_A)
        f.crash_blacklist = {crash_signature(ASAN_B, -11)}

        assert mgr.save_crash(b"variant", -11, ASAN_B) is False
        assert f.crash_blacklist_hits == 1

    def test_blacklist_suppresses_crash_reward(self, tmp_path):
        f = _Fuzzer(tmp_path)
        f.crash_blacklist = {SIG}
        f._pending_crash_sym = _shim()
        mgr = CorpusManager(f)

        assert mgr.crash_is_novel(b"crash-input", -6, "") is False
        # Pure: the shim record is held for save_crash, not consumed.
        assert f._pending_crash_sym is not None

    def test_blacklist_skips_triage(self, tmp_path):
        f = _Fuzzer(tmp_path)
        f.crash_blacklist = {SIG}
        f._pending_crash_sym = _shim()
        mgr = CorpusManager(f)

        assert mgr.triage_skippable(b"crash-input", -6, "") is True
