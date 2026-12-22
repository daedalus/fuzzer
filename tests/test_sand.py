"""SAND (--sand-target): new execution patterns are re-run on a sanitizer build.

plain exec ── edge set ── new? ──yes──> sanitizer build ── report? ──> save
                           └─no──> skip
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import test_commands_extended  # noqa: E402
from fuzzer_tool.adapters.forkserver import ForkserverRunner  # noqa: E402
from fuzzer_tool.services import sand  # noqa: E402
from fuzzer_tool.services.sand import PatternFilter, SandForwarder, child_env  # noqa: E402

SHIM = Path(__file__).resolve().parent.parent / "src/fuzzer_tool/adapters/afl_shim.c"

# 1-byte heap over-read on 'B...': silent on a plain build, no branch differs
# between "BA" and "BB".
_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    char buf[64];
    size_t n = fread(buf, 1, sizeof buf, stdin);
    if (n < 2) return 0;
    char *p = malloc(8);
    memset(p, 1, 8);
    volatile int i = 0;
    if (buf[0] == 'B') i = 8;
    int r = p[i] & 0;
    free(p);
    return r;
}
"""
CLEAN, BUG, BUG_TWIN = b"AA", b"BA", b"BB"


def _ids(*edges):
    return np.array(edges, dtype=np.uint32)


class _Runner:
    """Scripted sanitizer build."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.ran = []
        self.stopped = 0

    def run_one(self, data):
        self.ran.append(data)
        return self.replies.pop(0) if self.replies else (0, "")

    def stop(self):
        self.stopped += 1


def _forwarder(*runners, saved=None):
    sink = saved if saved is not None else []
    return SandForwarder(
        {f"san{i}": r for i, r in enumerate(runners)},
        is_crash=lambda rc, err: rc > 0,
        save=lambda *a: sink.append(a),
    )


# ── pattern filter ───────────────────────────────────────────────────────


def test_pattern_is_new_once():
    f = PatternFilter()
    key = f.key(_ids(1, 2, 3))
    assert not f.seen(key)
    f.add(key)
    assert f.seen(f.key(_ids(1, 2, 3)))
    assert not f.seen(f.key(_ids(1, 2)))


def test_empty_trace_is_never_forwarded():
    # No edges: the target died before main or is not instrumented.
    r = _Runner()
    _forwarder(r).check(b"a", _ids())
    assert r.ran == []


def test_filter_memory_is_bounded():
    f = PatternFilter(capacity=8)
    size = f.memory_bytes
    for i in range(100):
        f.add(f.key(_ids(i)))
    assert f.memory_bytes == size


# ── forwarding ───────────────────────────────────────────────────────────


def test_repeated_pattern_is_not_forwarded():
    # Falsification: without the gate both inputs would run.
    r = _Runner()
    fwd = _forwarder(r)
    fwd.check(b"a", _ids(1))
    fwd.check(b"b", _ids(1))
    assert r.ran == [b"a"]
    assert fwd.forwarded == 1


def test_crash_is_saved_with_its_target():
    saved = []
    fwd = _forwarder(_Runner((1, "report")), saved=saved)
    fwd.check(b"a", _ids(1))
    assert saved == [("san0", b"a", 1, "report")]
    assert fwd.crashes == 1


def test_every_sanitizer_build_runs():
    saved = []
    a, b = _Runner((1, "asan")), _Runner((86, "msan"))
    _forwarder(a, b, saved=saved).check(b"x", _ids(1))
    assert [s[0] for s in saved] == ["san0", "san1"]


def test_runner_failure_is_counted_and_retried():
    # -2: the sanitizer loader failed, so this pattern was never checked.
    r = _Runner((-2, ""), (0, ""))
    fwd = _forwarder(r)
    fwd.check(b"a", _ids(1))
    fwd.check(b"b", _ids(1))
    assert fwd.failed == 1
    assert r.ran == [b"a", b"b"]


def test_persistent_failure_does_not_retry_forever():
    # Adversarial: a pattern that always kills the loader costs a bounded number of runs.
    r = _Runner(*[(-2, "")] * 50)
    fwd = _forwarder(r)
    for _ in range(50):
        fwd.check(b"a", _ids(1))
    assert len(r.ran) <= sand.MAX_FAILURES + 1


def test_stop_stops_every_runner():
    a, b = _Runner(), _Runner()
    _forwarder(a, b).stop()
    assert (a.stopped, b.stopped) == (1, 1)


# ── plain crashes ────────────────────────────────────────────────────────


def _report(offset, kind="heap-buffer-overflow"):
    return f"==1==ERROR: AddressSanitizer: {kind} on\n    #0 0x55 (/b/t+{offset:#x})\n"


def test_plain_crash_is_forwarded_past_a_seen_pattern():
    # dvcp: bugs behind one plain SIGABRT share edges and exit code.
    r = _Runner((1, _report(1)), (1, _report(2)))
    saved = []
    fwd = _forwarder(r, saved=saved)
    fwd.check_crash(b"a", _ids(1), -6)
    fwd.check_crash(b"b", _ids(1), -6)
    assert [s[1] for s in saved] == [b"a", b"b"]


def test_repeated_plain_crash_backs_off():
    # Adversarial: one hot crash must not turn the run into all-ASAN.
    r = _Runner()
    fwd = _forwarder(r)
    n = 4 * sand.FIRST_CRASHES
    for _ in range(n):
        fwd.check_crash(b"a", _ids(1), -6)
    # The first ones, then each power of two up to n.
    assert len(r.ran) == sand.FIRST_CRASHES + 2


def test_exit_code_and_edges_are_separate_crash_keys():
    r = _Runner()
    fwd = _forwarder(r)
    for _ in range(sand.FIRST_CRASHES):
        fwd.check_crash(b"a", _ids(1), -6)
    fwd.check_crash(b"b", _ids(1), -11)
    fwd.check_crash(b"c", _ids(2), -6)
    assert r.ran[-2:] == [b"b", b"c"]


def test_crash_table_is_bounded(monkeypatch):
    monkeypatch.setattr(sand, "MAX_CRASH_KEYS", 4)
    fwd = _forwarder(_Runner())
    for i in range(20):
        fwd.check_crash(b"a", _ids(i), -6)
    assert len(fwd._crash_counts) <= 4


def test_known_site_is_neither_symbolized_nor_saved_again():
    # Falsification: without the site check the second report costs a symbolizer run.
    saved = []
    probe = _Runner((1, _report(1)), (1, _report(1)))
    full = _Runner((1, "symbolized"), (1, "symbolized"))
    fwd = SandForwarder(
        {"san": probe},
        is_crash=lambda rc, err: rc > 0,
        save=lambda *a: saved.append(a),
        reporters={"san": full},
    )
    fwd.check(b"a", _ids(1))
    fwd.check(b"b", _ids(2))
    assert saved == [("san", b"a", 1, "symbolized")]
    assert full.ran == [b"a"]
    assert fwd.crashes == 2


def test_unreproduced_report_keeps_the_probe_output():
    saved = []
    fwd = SandForwarder(
        {"san": _Runner((1, _report(1)))},
        is_crash=lambda rc, err: rc > 0,
        save=lambda *a: saved.append(a),
        reporters={"san": _Runner((0, ""))},
    )
    fwd.check(b"a", _ids(1))
    assert saved[0][3] == _report(1)


def test_report_without_frames_has_no_site():
    assert sand.crash_site("ERROR: AddressSanitizer: SEGV on unknown address") is None
    assert sand.crash_site(_report(1)) != sand.crash_site(_report(2))
    assert sand.crash_site(_report(1)) != sand.crash_site(_report(1, "SEGV"))


def test_probe_env_turns_symbolizing_off():
    env = child_env({"ASAN_OPTIONS": "symbolize=1"}, sand.Symbolize.OFF)
    # Sanitizers take the last value of a repeated option.
    assert env["ASAN_OPTIONS"].split(":")[-1] == "symbolize=0"


# ── child environment ────────────────────────────────────────────────────


def test_child_env_drops_fuzzer_channels():
    # Adversarial: an attached sanitizer child would write its edges into the live map.
    env = child_env(
        {
            "__AFL_SHM_ID": "7",
            "_CMPLOG_OUT": "/x",
            "AFL_MAP_SIZE": "8",
            "LD_PRELOAD": "/cmplog.so",
            "__FUZZ_RSS_LIMIT_MB": "512",
            "PATH": "/bin",
        }
    )
    for key in (
        "__AFL_SHM_ID",
        "_CMPLOG_OUT",
        "AFL_MAP_SIZE",
        "LD_PRELOAD",
        "__FUZZ_RSS_LIMIT_MB",
    ):
        assert key not in env
    assert env["PATH"] == "/bin"


def test_child_env_keeps_user_sanitizer_options():
    env = child_env({"ASAN_OPTIONS": "detect_leaks=1"})
    opts = env["ASAN_OPTIONS"].split(":")
    assert "detect_leaks=1" in opts
    assert "detect_leaks=0" not in opts


def test_respawn_ignores_later_environ_changes(monkeypatch):
    # A map resize exports a new id; a respawned sanitizer loader must not see it.
    seen = {}

    def popen(*a, env, **k):
        seen.update(env)
        raise OSError("stop here")

    monkeypatch.setattr("fuzzer_tool.adapters.forkserver.subprocess.Popen", popen)
    r = ForkserverRunner("/bin/true", env={"X": "1"}, base_env={"PATH": "/bin"})
    monkeypatch.setenv("__AFL_SHM_ID", "7")
    assert not r.start()
    assert "__AFL_SHM_ID" not in seen
    assert seen["X"] == "1"


# ── real builds ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    if shutil.which("clang") is None:
        pytest.skip("clang not installed")
    d = tmp_path_factory.mktemp("sand")
    src = d / "t.c"
    src.write_text(_SRC)
    lib = d / "plain"
    base = ["clang", "-O0", "-include", str(SHIM), str(src), "-ldl"]
    for out, flags in (
        (lib, ["-fsanitize-coverage=trace-pc-guard"]),
        (d / "san", ["-fsanitize=address"]),
    ):
        r = subprocess.run([*base, *flags, "-o", str(out)], capture_output=True, text=True)
        if r.returncode:
            pytest.skip(r.stderr[-300:])
    return str(lib), str(d / "san")


def _fuzzer(builds, tmp_path, seeds, **kw):
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus = tmp_path / "c"
    (corpus / "seeds").mkdir(parents=True)
    for i, s in enumerate(seeds):
        (corpus / "seeds" / f"s{i}").write_bytes(s)
    return Fuzzer(
        target=builds[0],
        corpus_dir=str(corpus),
        crashes_dir=str(tmp_path / "k"),
        sand_targets=[builds[1]],
        cmplog=False,
        use_coverage=True,
        **kw,
    )


def _saved(tmp_path):
    return sorted(p.read_bytes() for p in (tmp_path / "k").glob("crash_*.bin"))


def test_silent_overread_is_caught(builds, tmp_path):
    f = _fuzzer(builds, tmp_path, [CLEAN])
    try:
        for data in (CLEAN, BUG, BUG_TWIN):
            rc, err = f._run_target(data)
            # The control: the plain build sees nothing.
            assert not f._is_crash(rc, err)
            f._sand.check(data, f.shm_cov.edge_id_array())
        assert _saved(tmp_path) == [BUG]
        assert f._sand.forwarded == 2  # BUG_TWIN repeats BUG's pattern
        assert f.crash_count == 1
    finally:
        f._sand.stop()


def test_sanitizer_run_leaves_the_map_alone(builds, tmp_path):
    f = _fuzzer(builds, tmp_path, [CLEAN])
    try:
        f._run_target(BUG)
        before = f.shm_cov.edge_id_array()
        f._sand.check(BUG, before)
        assert np.array_equal(f.shm_cov.edge_id_array(), before)
    finally:
        f._sand.stop()


def test_reproducer_names_the_sanitizer_build(builds, tmp_path):
    f = _fuzzer(builds, tmp_path, [CLEAN])
    try:
        f._run_target(BUG)
        f._sand.check(BUG, f.shm_cov.edge_id_array())
        (script,) = (tmp_path / "k").glob("crash_*.sh")
        assert builds[1] in script.read_text()
    finally:
        f._sand.stop()


def test_one_input_keeps_both_crash_records(builds, tmp_path):
    # Dedup by input hash let the first of the two saves drop the other.
    f = _fuzzer(builds, tmp_path, [CLEAN])
    try:
        f.save_crash(BUG, -6, "")
        f._run_target(BUG)
        f._sand.check_crash(BUG, f.shm_cov.edge_id_array(), -6)
        assert _saved(tmp_path) == [BUG, BUG]
        (report,) = [t for p in (tmp_path / "k").glob("*.txt") if "heap" in (t := p.read_text())]
        assert "main" in report  # symbolized
    finally:
        f._sand.stop()


def test_initial_seed_is_checked(builds, tmp_path):
    f = _fuzzer(builds, tmp_path, [CLEAN, BUG])
    f.run(max_execs=1)
    assert BUG in _saved(tmp_path) or BUG_TWIN in _saved(tmp_path)


# ── wiring ───────────────────────────────────────────────────────────────


def _sand_round(crash, timeout):
    from fuzzer_tool.services.fuzz_round import FuzzRound

    f = MagicMock()
    r = FuzzRound(f, b"seed")
    r._mutated = b"new"
    r._scanned_shm = MagicMock()
    r._is_crash, r._is_timeout = crash, timeout
    r._sand_check()
    return f._sand


@pytest.mark.parametrize(
    ("crash", "timeout", "calls"), [(False, False, 1), (True, False, 0), (False, True, 0)]
)
def test_round_forwards_only_clean_runs(crash, timeout, calls):
    assert _sand_round(crash, timeout).check.call_count == calls


@pytest.mark.parametrize(
    ("crash", "timeout", "calls"), [(False, False, 0), (True, False, 1), (False, True, 0)]
)
def test_round_sends_crashes_apart(crash, timeout, calls):
    assert _sand_round(crash, timeout).check_crash.call_count == calls


def test_off_by_default(builds, tmp_path):
    from fuzzer_tool.services.fuzzer import Fuzzer

    (tmp_path / "c" / "seeds").mkdir(parents=True)
    (tmp_path / "c" / "seeds" / "s").write_bytes(b"x")
    f = Fuzzer(target=builds[0], corpus_dir=str(tmp_path / "c"), crashes_dir=str(tmp_path / "k"))
    assert f._sand is None


def test_shared_object_is_rejected(builds, tmp_path):
    so = tmp_path / "san.so"
    shutil.copy(builds[1], so)
    with pytest.raises(ValueError, match="executable"):
        _fuzzer((builds[0], str(so)), tmp_path, [CLEAN])


def test_no_coverage_map_is_rejected(builds, tmp_path):
    with pytest.raises(ValueError, match="coverage"):
        _fuzzer(builds, tmp_path, [CLEAN], no_shm=True)


def test_unstartable_build_is_rejected(builds, tmp_path):
    bad = tmp_path / "bad"
    bad.write_bytes(b"not an executable")
    os.chmod(bad, 0o755)
    with pytest.raises(ValueError, match="run"):
        _fuzzer((builds[0], str(bad)), tmp_path, [CLEAN])


@pytest.mark.parametrize("targets", [None, ["a", "b"]])
def test_cli_flag_reaches_fuzzer(monkeypatch, tmp_path, targets):
    from fuzzer_tool.cli.commands import cmd_fuzz

    args = test_commands_extended.TestCmdFuzzConstruction()._make_default_args(tmp_path)
    args.sand_target = targets
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("fuzzer_tool.cli.commands.Fuzzer", fake)
    monkeypatch.setattr("fuzzer_tool.cli.commands._validate_target", lambda t: None)
    assert cmd_fuzz(args) == 0
    assert seen["sand_targets"] == targets


@pytest.mark.parametrize("steps", ["_steps", "_lite_steps"])
def test_both_pipelines_check_after_the_scan(steps):
    # Before the scan the map is unread; after admission it may hold a re-run.
    from fuzzer_tool.services.fuzz_round import FuzzRound

    names = getattr(FuzzRound, steps).__code__.co_names
    scan = "_scan_coverage" if steps == "_steps" else "_lite_scan"
    assert names.index(scan) < names.index("_sand_check") < names.index("_note_path")
