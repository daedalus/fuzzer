"""LD_PRELOAD wrapper entry point for sanitizer runtimes.

Detects target instrumentation (ASAN, UBSAN, MSAN) from the fuzz subcommand
arguments and preloads the corresponding runtime via LD_PRELOAD before
exec'ing the real fuzzer-tool via execvpe.

For ASAN: LD_PRELOAD at process start fixes the shadow address
computation (addr>>3 + BASE) so it matches the runtime mapping,
which fails when libasan is loaded mid-process via ctypes.

For UBSAN: LD_PRELOAD resolves the __ubsan_handle_* symbols that
targets compiled with -fsanitize=undefined leave as unresolved imports.
"""

import os
import subprocess
import sys
from typing import TYPE_CHECKING

from fuzzer_tool.adapters import sanitizer_env
from fuzzer_tool.adapters.sanitizer_env import (
    _MSAN_DEFAULTS,
    _UBSAN_DEFAULTS,
    ASAN_RELEASE_TO_OS,
    ASAN_STRICT_DEFAULTS,
    ASAN_STRICT_FILL_MAX,  # noqa: F401 - re-exported for callers of the wrapper
)

if TYPE_CHECKING:
    from fuzzer_tool.core.sanitizer import AllocErrorMode


def _has_undefined_symbol(target: str, name: bytes) -> bool:
    """True if *target* imports *name* as a strong undefined symbol.

    `nm -D` type codes: `U` = undefined (strong — the dynamic linker fails to
    load without a provider); `w` = weak undefined (resolvable-or-NULL, no
    runtime needed, e.g. `__ubsan_handle_cfi_bad_type`); any other type means
    the symbol is *defined* in the binary.
    """
    try:
        r = subprocess.run(["nm", "-D", target], capture_output=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if r.returncode != 0:
        return False
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or name not in parts[-1]:
            continue
        symtype = parts[0] if len(parts) == 2 else parts[1]
        if symtype == b"U":
            return True
    return False


def _detect_asan(target: str) -> bool:
    """Check if *target* has strong undefined __asan_init (ASAN-instrumented).

    Only strong undefined imports count.  Targets that link their own ASAN
    runtime (defined `__asan_init`, the common `-fsanitize=address` build)
    must not trigger a preload — LD_PRELOADing a second libasan on top breaks
    the child's AFL SHM coverage.  The fuzzer falls back to per-child
    LD_PRELOAD in in-process modes when no preload was set at process start.
    """
    return _has_undefined_symbol(target, b"__asan_init")


def _detect_ubsan(target: str) -> bool:
    """Check if *target* has strong undefined __ubsan_handle_* imports.

    Only strong undefined imports count.  Targets that define the handlers
    (link the runtime, the common clang case) or reference them weakly
    (e.g. `__ubsan_handle_cfi_bad_type`, resolvable-or-NULL) must not trigger
    a preload — preloading libasan and the UBSAN standalone together into the
    fuzzer process trips an ASAN init CHECK and hangs startup.
    """
    return _has_undefined_symbol(target, b"__ubsan_handle")


def _detect_msan(target: str) -> bool:
    """Check if *target* is MSan-instrumented (defines/imports __msan_init).

    No preload is needed: the MSan runtime is always linked into the target,
    so any `nm` hit (defined or undefined, static or dynamic) counts.
    """
    for flags in ([], ["-D"]):
        try:
            r = subprocess.run(["nm", *flags, target], capture_output=True, timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        if r.returncode == 0 and b"__msan_init" in r.stdout:
            return True
    return False


def _resolve_asan() -> str | None:
    return sanitizer_env._resolve_asan()


def _resolve_ubsan() -> str | None:
    """Find the UBSAN standalone runtime shared library."""
    try:
        r = subprocess.run(["clang", "-print-resource-dir"], capture_output=True, timeout=10)
        if r.returncode == 0:
            res_dir = r.stdout.decode().strip()
            so = os.path.join(res_dir, "lib", "linux", "libclang_rt.ubsan_standalone-x86_64.so")
            if os.path.exists(so):
                return so
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    for p in [
        "/usr/lib/llvm-19/lib/clang/19/lib/linux/libclang_rt.ubsan_standalone-x86_64.so",
        "/usr/lib/llvm-18/lib/clang/18/lib/linux/libclang_rt.ubsan_standalone-x86_64.so",
        "/usr/lib/llvm-17/lib/clang/17/lib/linux/libclang_rt.ubsan_standalone-x86_64.so",
    ]:
        if os.path.exists(p):
            return p
    return None


def _preload(soname: str, label: str) -> None:
    current = os.environ.get("LD_PRELOAD", "")
    parts = [p for p in current.split(":") if p] if current else []
    if not any(soname in p for p in parts):
        parts.insert(0, soname)
        os.environ["LD_PRELOAD"] = ":".join(parts)
        print(f"[*] Preloaded {label}: {soname}", file=sys.stdout)


# Sanitizer options appended unless the user already set the key.
_ASAN_DEFAULTS = (
    "halt_on_error=0",
    "abort_on_error=0",
    "verify_asan_link_order=0",
    "detect_leaks=0",
    "detect_odr_violation=0",
    # Recover mode reports each bug PC once per process by default; an
    # in-process run is one process, so repeats came back report-less.
    "suppress_equal_pcs=0",
    ASAN_RELEASE_TO_OS,
)


def asan_strict_enabled() -> bool:
    """True when FUZZER_ASAN_STRICT=1 asks for the strict ASan option set."""
    return sanitizer_env.asan_strict_enabled()


# Subcommands that load the target in-process: their runtime must be preloaded at start.
_PRELOAD_COMMANDS = ("fuzz", "replay", "tmin")


def _parsed_target(args: list[str]) -> str | None:
    """`target` as the real CLI parser assigns it; None when argv does not parse.

    Imports the full CLI (~270 ms), so only for options-first argv. Its usage
    error is muted: the exec'd command reports it.
    """
    import contextlib
    import io
    from typing import cast

    from fuzzer_tool.cli.commands import _build_parser

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ns = _build_parser().root.parse_args(args)
    except SystemExit:
        return None

    # replay/tmin: `target`; fuzz: `targets` (one or more, the first is loaded).
    targets = getattr(ns, "targets", None) or [getattr(ns, "target", None)]
    return cast("str | None", targets[0])


def _fuzz_target(args: list[str]) -> str | None:
    """Target path after `fuzz`/`replay`/`tmin` in argv (None when absent or invalid).

    `replay t.so c.bin -N 5`: the token after the command is the target.
    `replay --inprocess-direct -N 5 t.so c.bin`: option values look like
    positionals ("5", an ELF passed to -d), so the parser decides by role.
    """
    cmd = next((i for i, a in enumerate(args) if a in _PRELOAD_COMMANDS), None)
    if cmd is None or cmd + 1 >= len(args):
        return None

    first = args[cmd + 1]
    if not first.startswith("-"):
        return first
    return _parsed_target(args)


_ALLOC_ERROR_FLAG = "--asan-alloc-error"


def _alloc_error_value(args: list[str]) -> str | None:
    """Raw ``--asan-alloc-error`` value from argv (``X`` or ``=X`` form)."""
    for i, a in enumerate(args):
        if a.startswith(_ALLOC_ERROR_FLAG + "="):
            return a.split("=", 1)[1]
        if a == _ALLOC_ERROR_FLAG:
            return args[i + 1] if i + 1 < len(args) else None
    return None


def _alloc_error_mode(args: list[str]) -> "AllocErrorMode":
    """``--asan-alloc-error`` mode; DIE when absent or invalid (the CLI reports it)."""
    from fuzzer_tool.core.sanitizer import AllocErrorMode

    value = _alloc_error_value(args)
    try:
        return AllocErrorMode(value)
    except ValueError:
        return AllocErrorMode.DIE


def _merge_opts(var: str, defaults: tuple[str, ...]) -> None:
    """Append *defaults* to env *var* (colon list), keeping user-set keys."""
    cur = os.environ.get(var, "")
    opt_parts = [p for p in cur.split(":") if p] if cur else []
    seen = {p.split("=")[0] for p in opt_parts}
    for opt in defaults:
        key = opt.split("=")[0]
        if key not in seen:
            opt_parts.append(opt)
            seen.add(key)
    os.environ[var] = ":".join(opt_parts)


def main() -> None:
    # Pick the target path from the subcommand args.
    # Expected: fuzzer-tool fuzz <target> [options...]
    target = _fuzz_target(sys.argv[1:])

    if target and os.path.exists(target):
        if _detect_asan(target):
            libasan = _resolve_asan()
            if libasan:
                _preload(libasan, "libasan")
            _merge_opts(
                "ASAN_OPTIONS",
                _ASAN_DEFAULTS + (ASAN_STRICT_DEFAULTS if asan_strict_enabled() else ()),
            )
            # ASAN reads options at start, so the mode is applied before exec.
            # Gated on the raw flag: the enum import costs ~158 ms.
            if _alloc_error_value(sys.argv[1:]) is not None:
                mode = _alloc_error_mode(sys.argv[1:])
                _merge_opts("ASAN_OPTIONS", sanitizer_env.alloc_error_opts(mode))

        if _detect_ubsan(target):
            libubsan = _resolve_ubsan()
            if libubsan:
                _preload(libubsan, "libubsan")
            _merge_opts("UBSAN_OPTIONS", _UBSAN_DEFAULTS)

        if _detect_msan(target):
            _merge_opts("MSAN_OPTIONS", _MSAN_DEFAULTS)

    # Replace this process with the real fuzzer-tool via execvpe
    cmd = [sys.executable, "-m", "fuzzer_tool"] + sys.argv[1:]
    os.execvpe(sys.executable, cmd, os.environ)


if __name__ == "__main__":
    main()
