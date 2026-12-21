"""TLA+ model of the shim crash record (``core/crash_symbols.py``), run from the real code.

Controls: the pre-fix behaviours (naive ``|`` split, peek-as-drain, close
without env restore) must each fail their invariant (non-vacuity).
Regressions: the counterexamples TLC found.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import tla_crash_symbols as tcs  # noqa: E402
import tla_extract  # noqa: E402
import tla_parsers  # noqa: E402

from fuzzer_tool.core import crash_symbols as cs  # noqa: E402

_JAR = tla_extract.find_jar()
needs_tlc = pytest.mark.skipif(_JAR is None, reason="tla2tools.jar missing (tools/vendor_tla.sh)")


def _violations(tmp: Path, states: list[dict]) -> set[str]:
    model = tla_extract.Model(*tla_parsers.emit(states, "CrashSymbols", tcs.INVARIANTS))
    (tmp / f"{model.name}.tla").write_text(model.tla)
    (tmp / f"{model.name}.cfg").write_text(model.cfg(tla_extract.Bounds()))
    res = tla_extract.run_spec(tmp, model.name, _JAR)
    assert res.completed, res.violations
    return set(res.violations)


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(cs.ENV_VAR, raising=False)


@pytest.fixture
def sink(tmp_path, no_env):
    s = cs.CrashSymbolSink(str(tmp_path / "sink.log"))
    yield s
    s.close()


@needs_tlc
def test_invariants_hold(tmp_path, no_env):
    assert _violations(tmp_path, tcs.explore()) == set()


@needs_tlc
def test_control_naive_split_fails(tmp_path, monkeypatch):
    def naive(pc, text):
        fn, path, line, module, off = (text.split("|") + [""] * 5)[:5]
        return cs.SymFrame(pc, fn, path, cs._int(line), module, cs._int(off, 16))

    monkeypatch.setattr(cs, "_parse_frame", naive)

    assert "RoundTrip" in _violations(tmp_path, tcs.explore_parse())


@needs_tlc
def test_control_peek_consumes_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(cs.CrashSymbolSink, "peek", cs.CrashSymbolSink.drain)

    assert "PeekKeeps" in _violations(tmp_path, tcs.explore_read())


@needs_tlc
def test_control_close_keeps_env_fails(tmp_path, monkeypatch, no_env):
    def unlink_only(self):  # close() before the fix
        if self._owned:
            Path(self.path).unlink(missing_ok=True)

    monkeypatch.setattr(cs.CrashSymbolSink, "close", unlink_only)

    bad = _violations(tmp_path, tcs.explore_life(3))

    assert {"EnvRestored", "FileGone"} <= bad


@needs_tlc
def test_control_close_no_relink_fails(tmp_path, monkeypatch, no_env):
    """close() without relinking: an out-of-order close exports a dead path."""

    class Empty(set):  # no sink ever registers
        def add(self, _):
            pass

    monkeypatch.setattr(cs.CrashSymbolSink, "_live", Empty())

    assert {"EnvRestored", "FileGone"} <= _violations(tmp_path, tcs.explore_chain())


def test_control_against_itself(no_env):
    """Oracle vs itself: a second exploration agrees, and every whole line round-trips."""
    first, again = tcs.explore(), tcs.explore()
    whole = [s for s in first if s["kind"] == "parse" and s["cls"] == "whole"]

    assert first == again
    assert whole and all(s["good"] for s in whole)


def test_every_family_is_modeled(no_env):
    assert {s["kind"] for s in tcs.explore()} == {"parse", "sidecar", "read", "life", "chain"}


def test_explore_leaves_env_and_files(tmp_path, monkeypatch):
    monkeypatch.setenv(cs.ENV_VAR, str(tmp_path / "outer.log"))
    # A private temp dir: other xdist workers create sinks in the shared one.
    private = tmp_path / "tmp"
    private.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private))

    tcs.explore_life(2)
    tcs.explore_chain()

    assert os.environ[cs.ENV_VAR] == str(tmp_path / "outer.log")
    assert list(private.iterdir()) == []


# ── Regressions: each a counterexample TLC reported ──

_NAMED = tcs.shim_line(tcs.RECORDS["named"])
_RAW = tcs.shim_line(tcs.RECORDS["raw"])


def test_regression_torn_tail_not_reported(sink):
    """A line without its '\\n' is a write cut short: never a crash."""
    Path(sink.path).write_bytes(_NAMED + _RAW[:17])

    assert sink.peek() == tcs.want(tcs.RECORDS["named"])

    Path(sink.path).write_bytes(_RAW[:-1])
    assert sink.drain() is None


@pytest.mark.parametrize("cut", [1, 4, 17, len(_RAW) - 1])
def test_regression_record_after_torn_write(sink, cut):
    """The next crash appends to the torn line; its own record survives."""
    Path(sink.path).write_bytes(_RAW[:cut] + _NAMED)

    assert sink.drain() == tcs.want(tcs.RECORDS["named"])


def test_regression_line_breaks_in_names(sink):
    """'\\r', '\\x0c', '\\x1c', U+0085 in a path are not line ends (str.splitlines)."""
    rec = tcs.RECORDS["hostile"]
    Path(sink.path).write_bytes(tcs.shim_line(rec))

    got = sink.peek()

    assert got is not None and [f.pc for f in got.frames] == [pc for pc, _ in rec.frames]


@pytest.mark.parametrize(
    "line",
    ["SYM 11 -0x1 0x0 0x1:-", "SYM 11 0x1 -0x10 0x1:-", "SYM 11 0x1 0x0 -0x5:-"],
)
def test_regression_signed_hex_rejected(line):
    """to_dict writes -1 as "0x-1", which int(s, 16) rejects (_sidecar_sig raised)."""
    assert cs.parse_line(line) is None


@pytest.mark.parametrize("fn", ["operator|", "operator||", "operator|="])
def test_regression_pipe_in_function_name(fn):
    line = f"SYM 11 0x10 0x0 0x10:{fn}|/a.cc|7|/bin/t|0x10"

    frame = cs.parse_line(line).frames[0]

    assert (frame.function, frame.file, frame.line, frame.module, frame.offset) == (
        fn,
        "/a.cc",
        7,
        "/bin/t",
        0x10,
    )


def test_regression_sidecar_pcs_without_frames():
    """A record with no frames keys on its pc live; --resume must agree."""
    sym = cs.parse_line("SYM 11 0x401136 0x0")

    assert cs.sidecar_pcs(sym.to_dict()) == cs.crash_pcs(sym) == (0x401136,)


@pytest.mark.parametrize("frames", [None, 0, 1.5])
def test_regression_sidecar_pcs_hostile_frames(frames):
    """Outside _sidecar_sig's try: a TypeError here aborted --resume."""
    assert cs.sidecar_pcs({"frames": frames}) is None


@pytest.mark.parametrize("before", [None, "/elsewhere.log"])
def test_regression_close_restores_env(monkeypatch, before):
    if before is None:
        monkeypatch.delenv(cs.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(cs.ENV_VAR, before)
    sink = cs.CrashSymbolSink()

    sink.enable()
    sink.enable()
    sink.close()

    assert os.environ.get(cs.ENV_VAR) == before


def test_regression_closed_sink_not_recreated(no_env):
    """After close() a crashing target must not write the unlinked file back."""
    sink = cs.CrashSymbolSink()
    sink.enable()
    sink.close()

    tcs._shim_append(_NAMED)

    exists = os.path.exists(sink.path)
    Path(sink.path).unlink(missing_ok=True)
    assert not exists
