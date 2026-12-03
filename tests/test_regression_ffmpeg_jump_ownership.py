"""ffmpeg_read.c survives a call abandoned by a jump (crash/timeout guard, fuzz_loader).

Found by the TLA+ model (targets/ffmpeg_read_model.py). A driver links the real
target against system FFmpeg with ``-Wl,--wrap`` and jumps at an exact harness
call site, then makes a normal call; ASAN judges:

    io       right after av_free(io state): freed before cleared -> double free
    decode   at avcodec_send_packet: a local fmt_ctx is stranded -> leak
    open     mid-probe inside avformat_open_input: half-built context -> leak

A jump mid-open still strands FFmpeg's own locals (probe buffer, options
copy); no harness can reach them, so ``_LSAN_SUPP`` exempts exactly those frames.

``none`` is the control (Hard Rule 46). Each falsification test reverts one fix
in the C text and must fail the same oracle.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import wave
from enum import Enum
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_TARGET = _ROOT / "targets" / "ffmpeg_read.c"
_SHIM = _ROOT / "src" / "fuzzer_tool" / "adapters" / "afl_shim.c"
_DRIVER = _ROOT / "tests" / "support" / "ffmpeg_jump_driver.c"
_LIBS = ("libavformat", "libavcodec", "libavutil")
_WRAPS = (
    "-Wl,--wrap=av_malloc,--wrap=av_free,--wrap=avcodec_send_packet,"
    "--wrap=avformat_open_input,--wrap=__asan_memcpy"
)
_RUN_TIMEOUT = 60
_BUILD_TIMEOUT = 300
_ASAN_FAIL = "ERROR: AddressSanitizer"
_LEAK_FAIL = "ERROR: LeakSanitizer"
_SAMPLE_RATE = 8000
_SAMPLES = 16000
# avformat_open_input's own locals: unreachable from the harness after a jump.
_LSAN_SUPP = "leak:av_probe_input_buffer2\nleak:av_opt_set_dict2\n"


class Jump(Enum):
    NONE = "none"
    IO = "io"
    DECODE = "decode"
    OPEN = "open"


def _pkg(flag: str) -> list[str]:
    out = subprocess.run(["pkg-config", flag, *_LIBS], capture_output=True, text=True, check=True)
    return out.stdout.split()


def _have_ffmpeg_dev() -> bool:
    if not shutil.which("clang") or not shutil.which("pkg-config"):
        return False
    return subprocess.run(["pkg-config", "--exists", *_LIBS]).returncode == 0


pytestmark = pytest.mark.skipif(
    not _have_ffmpeg_dev(), reason="clang or FFmpeg dev packages missing"
)


def _build(c_text: str, out: Path) -> Path:
    """Target object (shim included) + driver, linked with the wraps."""
    src = out / "ffmpeg_read.c"
    src.write_text(c_text)
    obj = out / "ffmpeg_read.o"
    exe = out / "jump"
    asan = ["-O1", "-g", "-fsanitize=address"]
    compile_target = [
        "clang",
        *asan,
        "-Dmain=target_main",
        "-include",
        str(_SHIM),
        "-c",
        "-o",
        str(obj),
        str(src),
    ]
    subprocess.run([*compile_target, *_pkg("--cflags")], check=True, timeout=_BUILD_TIMEOUT)
    link = ["clang", *asan, "-o", str(exe), str(_DRIVER), str(obj), *_pkg("--libs"), "-lm", _WRAPS]
    subprocess.run(link, check=True, timeout=_BUILD_TIMEOUT)
    return exe


def _wav(path: Path) -> Path:
    """Mono PCM: the target opens a decoder and reaches avcodec_send_packet."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_SAMPLE_RATE)
        w.writeframes(b"".join(struct.pack("<h", (i * 97) % 2000 - 1000) for i in range(_SAMPLES)))
    return path


def _run(exe: Path, seed: Path, jump: Jump) -> subprocess.CompletedProcess[str]:
    supp = exe.parent / "lsan.supp"
    supp.write_text(_LSAN_SUPP)
    env = {
        **os.environ,
        "FFMPEG_WATCHDOG_MS": "0",
        "ASAN_OPTIONS": "detect_leaks=1:fast_unwind_on_malloc=0",  # full stacks for supp
        "LSAN_OPTIONS": f"suppressions={supp}",
    }
    return subprocess.run(
        [str(exe), str(seed), jump.value],
        capture_output=True,
        text=True,
        env=env,
        timeout=_RUN_TIMEOUT,
    )


def _clean(res: subprocess.CompletedProcess[str]) -> bool:
    return res.returncode == 0 and _ASAN_FAIL not in res.stderr and _LEAK_FAIL not in res.stderr


@pytest.fixture(scope="module")
def fixed(tmp_path_factory) -> tuple[Path, Path]:
    out = tmp_path_factory.mktemp("ffmpeg_jump")
    return _build(_TARGET.read_text(), out), _wav(out / "tone.wav")


def _reverted(tmp_path: Path, old: str, new: str) -> Path:
    c = _TARGET.read_text()
    assert c.count(old) == 1, old
    return _build(c.replace(old, new), tmp_path)


def test_control_without_jump_is_clean(fixed):
    exe, seed = fixed
    res = _run(exe, seed, Jump.NONE)
    assert _clean(res), res.stderr[-2000:]
    assert "jumped=0" in res.stdout


@pytest.mark.parametrize("jump", [Jump.IO, Jump.DECODE, Jump.OPEN])
def test_regression_ffmpeg_jump_leaves_no_double_free_or_leak(fixed, jump):
    exe, seed = fixed
    res = _run(exe, seed, jump)
    assert "jumped=1" in res.stdout, "driver never reached the jump site"
    assert _clean(res), res.stderr[-2000:]


def test_free_before_clear_is_caught(fixed, tmp_path):
    """Falsification: the old order double-frees after a jump at the io free."""
    old = "        FuzzIOState *io = g_io_state;\n        g_io_state = NULL;\n        av_free(io);"
    exe = _reverted(tmp_path, old, "        av_free(g_io_state);\n        g_io_state = NULL;")
    res = _run(exe, fixed[1], Jump.IO)
    assert "double-free" in res.stderr


def test_unreclaimed_opening_ctx_is_caught(fixed, tmp_path):
    """Falsification: without the opening owner a jump mid-open leaks the context."""
    exe = _reverted(tmp_path, "    g_fmt_opening = fmt_ctx;\n", "")
    res = _run(exe, fixed[1], Jump.OPEN)
    assert _LEAK_FAIL in res.stderr


def test_unowned_fmt_ctx_is_caught(fixed, tmp_path):
    """Falsification: without the global owner a decode jump leaks the context."""
    exe = _reverted(tmp_path, "    if (open_rc >= 0) g_fmt_ctx = fmt_ctx;\n", "")
    res = _run(exe, fixed[1], Jump.DECODE)
    assert _LEAK_FAIL in res.stderr
