"""Regression: tools/lib/ffmpeg_config.sh probes with the build's compiler and
link-tests libxml2 instead of trusting a pkg-config .pc file."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tools" / "lib" / "ffmpeg_config.sh"
VENDOR = ROOT / "tools" / "vendor_ffmpeg.sh"


def _flags(tmp_path: Path, cc_ok: bool, pc_ok: bool) -> str:
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    cc = b / "fakecc"
    cc.write_text(f"#!/bin/sh\ncat >/dev/null\nexit {0 if cc_ok else 1}\n")
    pc = b / "pkg-config"
    pc.write_text(f"#!/bin/sh\nexit {0 if pc_ok else 1}\n")
    for f in (cc, pc):
        f.chmod(0o755)
    r = subprocess.run(
        ["bash", "-c", f". {CONFIG}; ffmpeg_feature_flags"],
        capture_output=True,
        text=True,
        env={"PATH": f"{b}:/usr/bin:/bin", "FFMPEG_PROBE_CC": str(cc)},
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_regression_libxml2_needs_a_link(tmp_path):
    # a .pc file exists but nothing compiles against it: no --enable-libxml2
    assert "--enable-libxml2" not in _flags(tmp_path, cc_ok=False, pc_ok=True)


def test_libxml2_enabled_when_it_links(tmp_path):
    assert "--enable-libxml2" in _flags(tmp_path, cc_ok=True, pc_ok=True)  # control


def test_regression_vendor_probes_after_mode_compiler():
    # --fast builds with gcc: the probes must run after CC is chosen, with it
    src = VENDOR.read_text()
    probe = src.index("ffmpeg_feature_flags)")
    assert src.index('CC="gcc"') < probe
    assert "FFMPEG_PROBE_CC" in src[src.rindex("\n", 0, probe) : probe]
