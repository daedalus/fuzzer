"""Regression: tools/lib/bench_common.sh SHM cleanup and retry-count parsing."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "tools" / "lib" / "bench_common.sh"

_IPCS = """#!/bin/sh
cat <<'T'

------ Shared Memory Segments --------
key        shmid      owner      perms      bytes      nattch     status
0x00000000 11         foo        600        4096       0
0x00000000 22         foobar     600        4096       0
0x00000000 33         xfoo       600        4096       0
T
"""


def _bin(tmp_path: Path) -> Path:
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    for name, body in {
        "ipcs": _IPCS,
        "ipcrm": f'#!/bin/sh\necho "$2" >> {tmp_path}/removed\n',
        "whoami": "#!/bin/sh\necho foo\n",
    }.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b


def _bash(tmp_path: Path, script: str, **env: str) -> subprocess.CompletedProcess:
    path = f"{_bin(tmp_path)}:/usr/bin:/bin"
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail; source {COMMON}; {script}"],
        capture_output=True,
        text=True,
        env={"PATH": path, **env},
        cwd=tmp_path,
        timeout=30,
    )


def test_regression_shm_cleanup_owner_exact(tmp_path):
    r = _bash(tmp_path, "cleanup_shm")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "removed").read_text().split() == ["11"]  # not foobar's, not xfoo's


def test_regression_retries_normalized(tmp_path):
    for raw in ("foo", "0", "-2", ""):
        r = _bash(tmp_path, 'echo "$BENCH_MAX_RETRIES"', BENCH_MAX_RETRIES=raw)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "3", raw
    r = _bash(tmp_path, 'echo "$BENCH_MAX_RETRIES"', BENCH_MAX_RETRIES="5")
    assert r.stdout.strip() == "5"  # control: a valid value is kept
