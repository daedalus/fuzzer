"""Sanitizer runtime and option defaults shared by the CLI wrapper and services.

Lives below both layers: ``cli/ldpreload_wrapper.py`` preloads runtimes with
these options, ``services/fuzzer.py`` applies them to in-process runs.
"""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fuzzer_tool.core.sanitizer import AllocErrorMode

# ASAN never returns freed memory to the OS by default. In-process, that
# pinned ~870 MB the Katz ICFG build had already freed (ffmpeg). 1000 ms
# costs no measurable exec/s; 0 ms costs ~3%.
ASAN_RELEASE_TO_OS = "allocator_release_to_os_interval_ms=1000"


def _resolve_asan() -> str | None:
    candidates = [
        "/usr/lib/x86_64-linux-gnu/libasan.so.8",
        "/usr/lib/x86_64-linux-gnu/libasan.so",
        "/usr/lib64/libasan.so.8",
        "/usr/lib64/libasan.so",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    import ctypes.util

    found = ctypes.util.find_library("asan")
    if found:
        return found
    return None


# Opt-in (FUZZER_ASAN_STRICT=1), not a default: the ASan allocator fills only the
# first 4 KiB of a fresh allocation, so an uninitialized read past 4 KiB sees
# zeros from the OS and goes unreported, and persistent-mode iterations leak
# heap contents into each other. Filling whole allocations fixes both, at a
# cost measured with gcc 13 libasan (malloc+free, per call): 1 KiB unchanged,
# 64 KiB 85 -> 325 us, 1 MiB 91 -> 2753 us, 16 MiB 756 -> 8425 us. Targets that
# allocate large buffers per input (ffmpeg) will slow down noticeably.
# detect_stack_use_after_return is pinned on: libasan from gcc 13 already
# defaults it on, older runtimes default it off, and it also needs a build with
# -fsanitize-address-use-after-return (runtime mode).
# 1 << 28 matches uninit_probe._ASAN_FILL_MAX, whose per-run options come later
# in ASAN_OPTIONS and therefore still win.
ASAN_STRICT_FILL_MAX = 1 << 28
ASAN_STRICT_DEFAULTS = (
    f"max_malloc_fill_size={ASAN_STRICT_FILL_MAX}",
    "detect_stack_use_after_return=1",
)


# --asan-alloc-error null/report: malloc(-2) returns NULL instead of Die().
ASAN_MAY_RETURN_NULL = "allocator_may_return_null=1"


def alloc_error_opts(mode: "AllocErrorMode") -> tuple[str, ...]:
    """ASAN_OPTIONS entries for *mode*; DIE keeps ASAN's default."""
    # Lazy: core/__init__ costs ~158 ms, paid by every wrapper start otherwise.
    from fuzzer_tool.core.sanitizer import AllocErrorMode

    return () if mode is AllocErrorMode.DIE else (ASAN_MAY_RETURN_NULL,)


def asan_strict_enabled() -> bool:
    """True when FUZZER_ASAN_STRICT=1 asks for the strict ASan option set."""
    return os.environ.get("FUZZER_ASAN_STRICT") == "1"


# Recover mode, as ASAN: in direct_lite a halting report's Die() left UBSAN's
# report lock held after the guard recovered it, and the next report killed
# the fuzzer ("nested bug in the same thread"). Reports reach the classifier
# via stderr. abort_on_error=1 keeps -fno-sanitize-recover sites a SIGABRT.
_UBSAN_DEFAULTS = ("halt_on_error=0", "abort_on_error=1", "print_stacktrace=1")
# MSan aborts via exit(), not abort(): a distinct exit code (OSS-Fuzz uses 86)
# separates a use-of-uninitialized-value report from a normal target exit.
_MSAN_DEFAULTS = ("exit_code=86", "symbolize=0")
