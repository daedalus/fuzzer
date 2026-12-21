"""An owned crash-record file lives as long as its sink, not as long as the process.

``atexit.register(sink.close)`` pinned the sink: every dropped ``Fuzzer`` left
``fuzzer_crashsym_*.log`` in the temp dir until exit.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from fuzzer_tool.core import crash_symbols as cs


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    """A private temp dir and an unset $ENV_VAR."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv(cs.ENV_VAR, raising=False)
    return tmp_path


def _logs(root: Path) -> list[Path]:
    return list(root.glob("fuzzer_crashsym_*"))


def _fuzzer(root: Path):
    from fuzzer_tool.services.fuzzer import Fuzzer

    corpus = root / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / "seed").write_bytes(b"seed")
    return Fuzzer("/bin/true", str(corpus), str(root / "crashes"))


def test_regression_dropped_fuzzer_drops_log(tmp_root):
    f = _fuzzer(tmp_root)
    assert len(_logs(tmp_root)) == 1  # control: a live Fuzzer keeps its log

    del f
    gc.collect()

    assert _logs(tmp_root) == []


def test_live_fuzzer_log_removed_at_exit(tmp_path):
    """The weak hook still covers a Fuzzer alive at interpreter exit."""
    code = (
        "import sys, pathlib\n"
        "from fuzzer_tool.services.fuzzer import Fuzzer\n"
        "root = pathlib.Path(sys.argv[1]); (root / 'c').mkdir(); (root / 'c/s').write_bytes(b's')\n"
        "f = Fuzzer('/bin/true', str(root / 'c'), str(root / 'x'))\n"
        "sys.keep = f\n"
        "assert list(root.glob('fuzzer_crashsym_*'))\n"
    )
    env = {**os.environ, "TMPDIR": str(tmp_path)}

    subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, check=True, timeout=14)

    assert _logs(tmp_path) == []


def test_dropped_sink_hands_env_back(tmp_root):
    sink = cs.CrashSymbolSink()
    sink.enable()

    del sink
    gc.collect()

    assert cs.ENV_VAR not in os.environ
    assert _logs(tmp_root) == []


@pytest.mark.parametrize("before", [None, "/nonexistent/outer.log"])
def test_out_of_order_close_skips_dead_path(tmp_root, monkeypatch, before):
    """``f = Fuzzer(); f = Fuzzer()``: the first closes while the second is live."""
    if before is not None:
        monkeypatch.setenv(cs.ENV_VAR, before)
    first, mid, last = (cs.CrashSymbolSink() for _ in range(3))
    for sink in (first, mid, last):
        sink.enable()

    first.close()
    mid.close()
    assert os.environ[cs.ENV_VAR] == last.path

    last.close()
    assert os.environ.get(cs.ENV_VAR) == before  # not first.path / mid.path: both unlinked


def test_forked_child_keeps_parent_log(tmp_root):
    sink = cs.CrashSymbolSink()
    pid = os.fork()
    if pid == 0:
        sink.close()
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.path.exists(sink.path)

    sink.close()
    assert not os.path.exists(sink.path)


def test_del_survives_failed_init(tmp_root, monkeypatch):
    """mkstemp raising (full disk) leaves a half-built sink; __del__ must cope."""

    def full(*_a, **_k):
        raise OSError(28, "No space left on device")

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    monkeypatch.setattr(tempfile, "mkstemp", full)

    with pytest.raises(OSError):
        cs.CrashSymbolSink()
    gc.collect()

    assert unraisable == []
