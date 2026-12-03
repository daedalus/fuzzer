"""gstreamer_read_<ver>_ijon.so against the default _noasan.so (real builds).

Skipped unless both exist (tools/vendor_gstreamer.sh, tools/build_targets.sh --nosan).
A .so cannot run standalone: a child process dlopens it (shim attaches from env).
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from fuzzer_tool.adapters.shm import ShmCoverage
from fuzzer_tool.core.elf import parse_sancov_guard_count
from tests.test_regression_shim_audit import _clean_env

BUILDS = Path(os.environ.get("FUZZ_BUILD_ROOT", Path.home() / "fuzzing" / "builds"))
VERSION = os.environ.get("GSTREAMER_VERSION", "1.28.9")
NOASAN = BUILDS / f"gstreamer_read_{VERSION}_noasan.so"
IJON = BUILDS / f"gstreamer_read_{VERSION}_ijon.so"
SYNTH = 0x80000000
MAP_ENTRIES = 1 << 16
CHILD = (
    "import ctypes, sys; d = open(sys.argv[2], 'rb').read(); "
    "ctypes.CDLL(sys.argv[1]).fuzz_shm_run(d, len(d))"
)

pytestmark = pytest.mark.skipif(
    not (NOASAN.exists() and IJON.exists()), reason="gstreamer noasan/ijon builds absent"
)


def _wav(tmp_path: Path) -> Path:
    """Minimal PCM WAV: 64 frames, mono, 8 kHz (wavparse: static src pad)."""
    data = b"\x00\x01" * 64
    fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    p = tmp_path / "s.wav"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return p


def _edges(so: Path, inp: Path) -> set[int]:
    shm = ShmCoverage(size=MAP_ENTRIES)
    try:
        env = _clean_env(
            __AFL_SHM_ID=shm.env_id, AFL_MAP_SIZE=str(MAP_ENTRIES), FUZZER_KEEP_ASLR="1"
        )
        cmd = [sys.executable, "-c", CHILD, str(so), str(inp)]
        r = subprocess.run(cmd, env=env, capture_output=True, timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        return shm.get_edge_ids()
    finally:
        shm.cleanup()


def _synth(edges: set[int]) -> set[int]:
    return {e for e in edges if e & SYNTH}


def test_regression_static_pad_stream_key(tmp_path):
    """wavparse's caps come by event: the variant must still set a stream key."""
    assert _synth(_edges(IJON, _wav(tmp_path)))


def test_falsify_default_build_has_no_ijon_edges(tmp_path):
    assert not _synth(_edges(NOASAN, _wav(tmp_path)))


def test_adversarial_variant_is_deterministic(tmp_path):
    """Control first (Hard Rule 46): the default build against itself."""
    wav = _wav(tmp_path)
    assert _edges(NOASAN, wav) == _edges(NOASAN, wav)
    assert _edges(IJON, wav) == _edges(IJON, wav)


def test_same_guard_sites_as_default_build():
    """Helpers are __AFL_NO_COV noinline: no guard sites added."""
    assert parse_sancov_guard_count(str(IJON)) == parse_sancov_guard_count(str(NOASAN))
