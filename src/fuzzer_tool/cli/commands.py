"""CLI commands for fuzzer-tool."""

import argparse
import builtins
import contextlib
import datetime
import glob
import itertools
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from enum import Enum
from pathlib import Path
from typing import NamedTuple

from fuzzer_tool.adapters.campaign_log import CampaignLog, note_exit, note_start
from fuzzer_tool.adapters.coredump import (
    CoreStatus,
    core_pattern_warning,
    cross_verify_with_extracted,
    enable_core_dumps,
    run_direct_no_guard,
    run_exec_no_guard,
)
from fuzzer_tool.core import z3_budget
from fuzzer_tool.core.analyzers.analyzer_distance import DistanceMetric
from fuzzer_tool.core.analyzers.analyzer_transfer_entropy import TECorrection
from fuzzer_tool.core.bloom import BloomFilter
from fuzzer_tool.core.byte_pca import Rotation
from fuzzer_tool.core.chaos import InertiaMode
from fuzzer_tool.core.clock import ClockMode
from fuzzer_tool.core.cmplog import DedupScope, RecordChannel
from fuzzer_tool.core.colorization import ColorMode
from fuzzer_tool.core.count_items import CountItems
from fuzzer_tool.core.count_min import PathCount
from fuzzer_tool.core.crash_graph import Linkage
from fuzzer_tool.core.dirichlet import AlphaMode
from fuzzer_tool.core.edge_clusters import CLUSTER_JACCARD
from fuzzer_tool.core.edge_density import edges_per_bit
from fuzzer_tool.core.field_spec import parse_regions
from fuzzer_tool.core.gravity import SpliceDonor
from fuzzer_tool.core.hashing import xxh64
from fuzzer_tool.core.mutations import load_dictionary
from fuzzer_tool.core.nb_gate import DEFAULT_EPS, DEFAULT_LIFT, GateMode
from fuzzer_tool.core.negative_bloom import NEG_BLOOM_BATCH, NegativeBloomError
from fuzzer_tool.core.novelty_confirm import COV_RETRY_MAX
from fuzzer_tool.core.one_fifth import DEFAULT_TARGET as ONE_FIFTH_TARGET
from fuzzer_tool.core.orbit_dedup import DEFAULT_PROBE_PERIOD
from fuzzer_tool.core.run_mode import (
    InputChannel,
    InputPlacement,
    RunMode,
    StateRestore,
    Switch,
)
from fuzzer_tool.core.sanitizer import (
    FUNC_HASH_TAG,
    STACK_HASH_TAG,
    STACK_HASH_VERSION,
    AllocErrorMode,
)
from fuzzer_tool.core.schedulers.op_consolidated_v1 import PriorMode
from fuzzer_tool.core.schedulers.seed_fess import FESS_RANDOM_EVERY, FessMode
from fuzzer_tool.core.schedulers.seed_frontier import DEFAULT_P_FRONTIER
from fuzzer_tool.core.schedulers.seed_good_turing import ESTIMATORS as GOOD_TURING_ESTIMATORS
from fuzzer_tool.core.schedulers.seed_good_turing import HORIZON as GOOD_TOULMIN_HORIZON
from fuzzer_tool.core.schedulers.seed_newest import DEFAULT_P_NEWEST
from fuzzer_tool.core.shim_health import WriteGuard
from fuzzer_tool.core.swarm import (
    DEFAULT_SEED_ROUNDS,
    DEFAULT_SWARM_PROB,
    SCOPE_ROUND,
    SWARM_SCOPES,
)
from fuzzer_tool.core.target_schedule import TargetSchedule
from fuzzer_tool.services.affine_mod import MAX_SEARCH_EXECS as AFFINE_MOD_EXECS
from fuzzer_tool.services.crash_cluster import CLUSTER_THRESHOLD, REDUCE_EXECS, WL_ITERS
from fuzzer_tool.services.fuzzer import MUTATIONS_DEFAULT, TCP_DEFAULT_HOST, Fuzzer
from fuzzer_tool.services.ijon_channel import DEFAULT_SCHEDULE_MAXMAP
from fuzzer_tool.services.ledger import LedgerSession
from fuzzer_tool.services.operators import StallMode
from fuzzer_tool.services.position_arena import POSITION_STRATEGY_NAMES, parse_arena_arms
from fuzzer_tool.services.registry_catalog import RegistryKind, categories, query
from fuzzer_tool.services.tcp_ingest import Admission, TcpMode
from fuzzer_tool.services.value_profile import ValueProfile

_original_print = builtins.print
_patched_print = builtins.print


def _enable_timestamp_print() -> None:
    """Monkey-patch builtins.print to prefix every message with a timestamp."""
    global _patched_print
    import logging as _logging

    def _timestamped_print(*args, **kwargs):
        ts = datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
        if args:
            first = args[0]
            if first.startswith("\n"):
                args = (ts + " " + first.lstrip("\n"),) + args[1:]
            else:
                args = (f"{ts} {first}",) + args[1:]
        else:
            args = (ts,)
        _original_print(*args, **kwargs)

    _patched_print = _timestamped_print
    builtins.print = _patched_print

    root = _logging.getLogger()
    if not any(isinstance(h, _logging.StreamHandler) for h in root.handlers):
        handler = _logging.StreamHandler()
        handler.setFormatter(
            _logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        root.addHandler(handler)


# Fresh-seed width (63 bits) and per-process call counter for resolve_seed.
_SEED_MASK = (1 << 63) - 1
_SEED_TICK = itertools.count()


def resolve_seed(seed: int | None) -> int:
    """Return *seed*, or a fresh random 63-bit seed when the user gave none.

    ``RandPool`` is deliberately deterministic (never reads OS entropy), so
    the diversity between campaigns has to be chosen here: a fixed default
    made every unseeded run replay the same mutation stream. The chosen
    value is printed in the startup banner (``[*] Seed: N``); ``-s N``
    replays it. Clock, pid and a call counter are hashed (XXH64) rather
    than read from OS entropy, which ``src/`` must never touch.
    """
    if seed is not None:
        return seed

    stamp = f"{time.time_ns()}:{os.getpid()}:{next(_SEED_TICK)}".encode()
    return xxh64(stamp) & _SEED_MASK


def _mail_config_from_args(args):
    """Build MailConfig from CLI, or None when --send-email-on-crash is unset."""
    to = getattr(args, "send_email_on_crash", None)
    if not to:
        return None
    from fuzzer_tool.services.sendmail import MailConfig

    return MailConfig.from_cli(
        to=to,
        smtp_server=getattr(args, "send_mail_smtp_server", None),
        auth=getattr(args, "send_mail_auth", None),
        require_tls=getattr(args, "send_mail_require_tls", False),
        from_addr=getattr(args, "send_email_from", None),
        subject=getattr(args, "send_email_subject", None),
    )


def _push_targets_from_args(args):
    """Push targets from --push-on-crash or $FUZZER_PUSH_URL; None when neither."""
    from fuzzer_tool.services.push import push_targets

    return push_targets(getattr(args, "push_on_crash", None)) or None


def _run_push_test(args) -> int:
    """--push-test: probe every push target, exit 0 all sent, 1 any failed, 2 bad config."""
    try:
        targets = _push_targets_from_args(args)
    except ValueError as exc:
        print(f"[!] push test: {exc}")
        return 2

    if not targets:
        print("[!] --push-test needs --push-on-crash URL or $FUZZER_PUSH_URL")
        return 2

    from fuzzer_tool.services.push import send_test_push

    names = getattr(args, "targets", None) or [""]
    failures = send_test_push(targets, target=str(names[0]))
    for failure in failures:
        print(f"[!] push test failed: {failure}")
    if failures:
        return 1

    print(f"[+] push test sent to {', '.join(t.label for t in targets)}")
    return 0


def _run_mail_test(args) -> int:
    """--send-mail-test: send one probe mail, exit 0 on delivery, 1 on failure."""
    try:
        config = _mail_config_from_args(args)
    except ValueError as exc:
        print(f"[!] mail test: {exc}")
        return 2

    if config is None:
        print("[!] --send-mail-test needs --send-email-on-crash EMAIL")
        return 2

    from fuzzer_tool.services.sendmail import send_test_email

    targets = getattr(args, "targets", None) or [""]
    try:
        send_test_email(config, target=str(targets[0]))
    except Exception as exc:  # report any transport error, then exit non-zero
        print(f"[!] mail test failed: {exc}")
        return 1

    print(f"[+] mail test sent to {config.to} via {config.smtp_server or 'sendmail'}")
    return 0


def _hw_perf_counter_list(text: str) -> list[str]:
    """``--hw-perf-counters`` value: comma list of known counter names."""
    from fuzzer_tool.adapters.perf_event import COUNTER_DEFS, counter_supported, resolve_counter

    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if resolve_counter(n) is None]
    if unknown or not names:
        known = ", ".join(sorted(COUNTER_DEFS))
        raise argparse.ArgumentTypeError(
            f"unknown counter(s) {unknown}; known: {known}; or rXXXX (hex raw PMU event, "
            "umask<<8|event, as in perf)"
        )
    wrong_cpu = [n for n in names if not counter_supported(n)]
    if wrong_cpu:
        raise argparse.ArgumentTypeError(f"counter(s) {wrong_cpu} are not valid on this CPU model")
    return names


def _load_hash_list(path: str | None) -> set[str] | None:
    """Load a file of hex stack hashes (one per line) into a set.

    Warns when the list is not tagged ``STACK_HASH_TAG``: entries of another
    stack-hash format match nothing.
    """
    if not path:
        return None
    try:
        lines = [line.strip() for line in Path(path).read_text().splitlines()]
    except FileNotFoundError:
        print(f"[!] Warning: hash list file not found: {path}")
        return None

    hashes = {line for line in lines if line and not line.startswith("#")}
    tags = [line for line in lines if line.startswith(_STACK_HASH_PREFIX)]
    if hashes and tags != [STACK_HASH_TAG] and FUNC_HASH_TAG not in lines:
        found = ", ".join(t.removeprefix(_STACK_HASH_PREFIX) for t in tags) or "untagged"
        print(
            f"[!] Warning: {path}: stack-hash format {found}, current "
            f"v{STACK_HASH_VERSION} ('{STACK_HASH_TAG}'); entries of another "
            "format match nothing: regenerate from crash sidecars (stack_hash)"
        )
    return hashes


_STACK_HASH_PREFIX = "# stack-hash "

# Trailing " (72x)" of a line copied from the crash summary; not part of the
# signature.
_CRASH_COUNT_SUFFIX = re.compile(r"\s+\(\d+x\)$")

# Picked up from the corpus directory when --crash-blacklist is not given.
DEFAULT_CRASH_BLACKLIST = "crash-blacklist.txt"


def _crash_blacklist_path(args, corpus_dir: str) -> str | None:
    """--crash-blacklist, else ``<corpus_dir>/crash-blacklist.txt`` if present."""
    explicit = getattr(args, "crash_blacklist", None)
    if explicit:
        return explicit
    default = Path(corpus_dir) / DEFAULT_CRASH_BLACKLIST
    return str(default) if default.is_file() else None


def _load_crash_blacklist(path: str | None) -> set[str] | None:
    """Crash signatures to ignore, one per line (``#`` comments allowed).

    A trailing summary count (``signal:6@0x0bb@0x8ce@0x42a (72x)``) is
    stripped, so a line pasted from the crash summary matches the signature it
    was printed for. Matching is exact on the dedup signature
    (``crash_signature`` in adapters/filesystem.py).
    """
    if not path:
        return None
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        print(f"[!] Warning: crash blacklist file not found: {path}")
        return None

    return {
        _CRASH_COUNT_SUFFIX.sub("", line.strip())
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    }


def _stack_ignore_file(path: str) -> list[str]:
    """Regexes for ``--stack-ignore``: one per line, ``#`` comments.

    Each is compiled here so a bad line fails at parse time as
    ``FILE:LINE: error``, not mid-run.
    """
    try:
        lines = Path(path).read_text().splitlines()
    except OSError as exc:
        raise argparse.ArgumentTypeError(f"{path}: {exc.strerror}") from exc

    patterns: list[str] = []
    for no, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            re.compile(line)
        except re.error as exc:
            raise argparse.ArgumentTypeError(f"{path}:{no}: {exc}") from exc
        patterns.append(line)
    return patterns


def _detect_asan(target: str) -> bool:
    """Detect if a binary is ASAN-instrumented by checking for __asan_init symbol."""
    for flags in [[], ["-D"]]:
        try:
            r = subprocess.run(["nm"] + flags + [target], capture_output=True, timeout=10)
            if r.returncode == 0 and (
                b"__asan_init" in r.stdout or b"__asan_register_globals" in r.stdout
            ):
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return False


def _detect_ubsan(target: str) -> bool:
    """Detect if a binary is UBSAN-instrumented by checking for __ubsan_handle_* symbols."""
    for flags in [[], ["-D"]]:
        try:
            r = subprocess.run(["nm"] + flags + [target], capture_output=True, timeout=10)
            if r.returncode == 0 and b"__ubsan_handle" in r.stdout:
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return False


def _detect_asan_static(target: str) -> bool:
    """Check if ASAN is statically linked (defined T/t, not U).

    Targets built with --whole-archive libasan.a have __asan_init
    and related symbols defined in the .so itself, not as unresolved
    references that need LD_PRELOAD.
    """
    for flags in [[], ["-D"]]:
        try:
            r = subprocess.run(["nm"] + flags + [target], capture_output=True, timeout=10)
            if r.returncode == 0:
                out = r.stdout.decode(errors="replace")
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) >= 3 and parts[-1] == "__asan_init":
                        # parts[0] = address, parts[1] = symbol type (T/t = defined, U = undefined)
                        sym_type = parts[1]
                        if sym_type in ("T", "t", "D", "d", "B", "b"):
                            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return False


def _open_campaign_log(fuzzer, path: str | None) -> CampaignLog | None:
    """Open ``--log`` and record where this run reads and writes; None when unset."""
    if not path:
        return None

    campaign = CampaignLog(path)
    campaign.open()
    store = getattr(fuzzer, "_state_store", None)
    note_start(
        getattr(fuzzer, "invocation", ""),
        fuzzer.corpus_dir,
        fuzzer.crashes_dir,
        store.path if store is not None else None,
    )
    return campaign


def _get_dirs(args, target):
    """Resolve corpus/crashes directories."""
    if hasattr(args, "targets") and len(args.targets) > 1:
        # Multi-target: require explicit --corpus, derive from first target name
        target_name = "multi_" + os.path.basename(os.path.abspath(args.targets[0]))
    else:
        target_name = os.path.basename(os.path.abspath(target))
    fuzz_dir = Path.home() / "fuzzing" / target_name
    corpus_dir = args.corpus or str(fuzz_dir / "corpus")
    crashes_dir = args.crashes or str(fuzz_dir / "crashes")
    return corpus_dir, crashes_dir


def _is_shared_object(target: str) -> bool:
    from fuzzer_tool.core.elf import is_so_path

    return is_so_path(target)


def _preload_asan(target: str) -> None:
    """Put libasan first in LD_PRELOAD for a dynamically ASAN-linked .so.

    A .so loaded into Python (or the loader child) needs the runtime ahead
    of every other library, else ASAN aborts with "does not come first".
    """
    if not _is_shared_object(target):
        return
    if _detect_asan_static(target):
        print("[*] ASAN statically linked — no LD_PRELOAD needed")
        return

    # Full path: ctypes.util.find_library may return a bare name.
    libasan = "/usr/lib/x86_64-linux-gnu/libasan.so.8"
    if not os.path.exists(libasan):
        import ctypes.util

        libasan = ctypes.util.find_library("asan") or libasan
    existing = os.environ.get("LD_PRELOAD", "")
    if libasan in existing:
        return

    os.environ["LD_PRELOAD"] = f"{libasan}:{existing}" if existing else libasan
    print(f"[*] LD_PRELOAD={libasan} (ASAN must load first for .so targets)")


def _asan_so_ready(target: str) -> None:
    """Preload libasan when *target* is a dynamically ASAN-linked .so.

    Every command that loads a .so (directly or in the loader child) needs
    it, else the child dies with "ASan runtime does not come first".
    """
    if _is_shared_object(target) and _detect_asan(target):
        _preload_asan(target)


def _so_exec(
    target: str,
    timeout: float,
    mode=None,
    func: str | None = None,
    restore: StateRestore = StateRestore.OFF,
):
    """Bind one-input execution of a .so target: ``data -> (rc, stderr)``.

    A .so cannot be exec'd: it dies with SIGSEGV on every input, so verify
    and replay once "confirmed" every crash file. It runs through the
    in-process loader child by default; ``mode`` (an ``ExecMode``) picks
    direct/direct_lite instead. ``func`` None probes the entry point.
    ``restore`` applies to direct modes only. Returns (run, stop).
    """
    run, stop, _reset = _so_runner(target, timeout, mode, func, restore)
    return run, stop


# Exported by afl_shim.c: direct modes contain crashes and hangs only through it.
_GUARD_SYMBOL = "__afl_guarded_call"

# One lock per loaded .so (by real path): one entry per distinct target.
_TARGET_LOCKS: dict[str, threading.Lock] = {}
_TARGET_LOCKS_GUARD = threading.Lock()


def _target_lock(target: str) -> threading.Lock:
    """The lock every runner of *target* shares; symlinks resolve to one."""
    key = os.path.realpath(target)
    with _TARGET_LOCKS_GUARD:
        return _TARGET_LOCKS.setdefault(key, threading.Lock())


# Spawn-only options and their argparse dests: an in-process run passes a buffer.
_SPAWN_ONLY = (("-F", "file_mode"), ("-A", "target_args"), ("-c", "coverage"))


def _warn_spawn_only(args) -> None:
    """Warn once for spawn-only options an in-process runner ignores."""
    used = [flag for flag, dest in _SPAWN_ONLY if getattr(args, dest, None)]
    if not used:
        return
    print(
        f"[!] {', '.join(used)} ignored: an in-process run passes the input as a buffer",
        file=sys.stderr,
    )


def _checked_mode(target: str, func: str, mode):
    """Check *target*'s exports before loading it; the mode to run *func* in.

    Raises AttributeError when *func* is not exported (the loader would fail
    in its child and read as "not reproduced"). A direct mode without the
    shim's guard falls back to the loader: an unguarded crash kills the host.
    Unreadable or non-ELF targets (no exports read) are passed through.
    """
    from fuzzer_tool.core.elf import exported_names
    from fuzzer_tool.services.minimize import ExecMode

    exports = exported_names(target)
    if not exports:
        return mode
    if func not in exports:
        raise AttributeError(f"{func}: not exported by {target}")

    if mode not in (ExecMode.DIRECT, ExecMode.DIRECT_LITE) or _GUARD_SYMBOL in exports:
        return mode
    print(
        f"[!] {target} lacks {_GUARD_SYMBOL} (no afl_shim): a crash or hang would "
        "take fuzzer-tool down, using the loader instead",
        file=sys.stderr,
    )
    return ExecMode.LOADER


def _so_runner(target, timeout, mode, func, restore):
    """``_so_exec`` plus ``reset``: load-time globals back, False when unavailable."""
    from fuzzer_tool.adapters.inprocess import InProcessRunner
    from fuzzer_tool.services.fuzzer import Fuzzer
    from fuzzer_tool.services.minimize import ExecMode

    _asan_so_ready(target)
    func = func or Fuzzer._probe_so_function(target)
    mode = _checked_mode(target, func, mode)
    runner = InProcessRunner(
        target=target,
        function_name=func,
        timeout=timeout,
        capture_stderr=True,
        direct=mode is ExecMode.DIRECT,
        direct_lite=mode is ExecMode.DIRECT_LITE,
        restore=restore,
    )

    # One call at a time per .so, across runners: direct runs share its globals.
    lock = _target_lock(target)

    def run(data: bytes):
        with lock:
            return runner.run_one(data)

    # The loader forks per call: already isolated.
    if mode not in (ExecMode.DIRECT, ExecMode.DIRECT_LITE):
        return run, runner.stop, _always_isolated

    def reset() -> bool:
        with lock:
            return runner.restore_globals()

    return run, runner.stop, reset


def _always_isolated() -> bool:
    """Reset of a runner whose calls share no state (spawn, loader fork)."""
    return True


def _validate_target(target):
    """Check target binary exists and is executable (a .so: readable, dlopen needs no x bit)."""
    if not os.path.isfile(target):
        print(f"[-] Target not found: {target}")
        sys.exit(1)
    if _is_shared_object(target):
        if not os.access(target, os.R_OK):
            print(f"[-] Target not readable: {target}")
            sys.exit(1)
        return
    if not os.access(target, os.X_OK):
        print(f"[-] Target not executable: {target}")
        sys.exit(1)


def _dir_exists(path: str, what: str) -> bool:
    """Whether *path* is a directory; prints the ``[-]`` line when it is not."""
    if os.path.isdir(path):
        return True
    print(f"[-] {what} directory not found: {path}", file=sys.stderr)
    return False


# cmd_fuzz exit code for a campaign cut short by an unexpected error.
_EXIT_ABORTED = 1


class ProfileMode(Enum):
    """``--profile-mode``: which profiler ``--profile-hotpath`` runs."""

    CPROFILE = "cprofile"  # deterministic; tottime/cumtime/ncalls + .prof dump
    SAMPLE = "sample"  # SIGPROF stack sampler; collapsed stacks, low overhead
    PERF = "perf"  # perf trampoline for an external `perf record` (Python >= 3.12)


class RankSort(Enum):
    """``rank --sort``: the score key seeds are ordered by, highest first."""

    SCORE = "score"  # composite interestingness
    DENSITY = "density"  # edges hit per bit of input


SAMPLE_TOP_SELF = 40
SAMPLE_TOP_TOTAL = 30


def _run_fuzzer(fuzzer, args):
    """Run the campaign, optionally under the ``--profile-mode`` profiler.

    Extracted from cmd_fuzz so the --log-json handle can be closed in a
    single finally, rather than duplicating cleanup down both the profiled
    and unprofiled arms.
    """
    if not getattr(args, "profile_hotpath", False):
        fuzzer.run(max_execs=getattr(args, "max_execs", 0))
        return

    mode = ProfileMode(getattr(args, "profile_mode", ProfileMode.CPROFILE.value))
    _PROFILERS[mode](fuzzer, args)


def _run_cprofile(fuzzer, args):
    """``--profile-mode cprofile``: three pstats tables plus a .prof dump."""
    import cProfile
    import pstats

    pr = cProfile.Profile()
    pr.enable()
    try:
        fuzzer.run(max_execs=getattr(args, "max_execs", 0))
    finally:
        pr.disable()
        stats = pstats.Stats(pr)
        builtins.print = _original_print
        print("\n" + "=" * 80)
        print(" TOP 60 BY TOTAL TIME (tottime) — self-time, no children")
        print("=" * 80)
        stats.sort_stats("tottime")
        stats.print_stats(60)
        print("\n" + "=" * 80)
        print(" TOP 40 BY CUMULATIVE TIME (cumtime) — self + callee time")
        print("=" * 80)
        stats.sort_stats("cumtime")
        stats.print_stats(40)
        print("\n" + "=" * 80)
        print(" TOP 30 BY CALL COUNT (ncalls)")
        print("=" * 80)
        stats.sort_stats("ncalls")
        stats.print_stats(30)
        profile_out = getattr(args, "profile_out", "/tmp/fuzzer_hotpath.prof")
        stats.dump_stats(profile_out)
        builtins.print = _patched_print
        print(f"[*] cProfile stats saved to {profile_out}")


def _run_sampled(fuzzer, args):
    """``--profile-mode sample``: self/inclusive sample tables plus collapsed stacks."""
    from fuzzer_tool.adapters.stack_sampler import StackSampler  # noqa: PLC0415

    sampler = StackSampler()
    sampler.start()
    try:
        fuzzer.run(max_execs=getattr(args, "max_execs", 0))
    finally:
        sampler.stop()
        builtins.print = _original_print
        n = sampler.samples
        _print_samples(
            f" TOP {SAMPLE_TOP_SELF} BY SELF SAMPLES", sampler.top_self(SAMPLE_TOP_SELF), n
        )
        _print_samples(
            f" TOP {SAMPLE_TOP_TOTAL} BY INCLUSIVE SAMPLES", sampler.top_total(SAMPLE_TOP_TOTAL), n
        )
        profile_out = getattr(args, "profile_out", "/tmp/fuzzer_hotpath.prof")
        sampler.write_collapsed(profile_out)
        builtins.print = _patched_print
        print(f"[*] {sampler.samples} samples; collapsed stacks saved to {profile_out}")


def _print_samples(title, rows, samples):
    """One sample table: count, share of all *samples*, frame."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    total = samples or 1
    for label, n in rows:
        print(f"{n:>8} {100 * n / total:>6.1f}%  {label}")


def _run_perf(fuzzer, args):
    """``--profile-mode perf``: expose Python frames to an external ``perf record``."""
    activate = getattr(sys, "activate_stack_trampoline", None)
    if activate is None:
        print("[-] --profile-mode perf needs Python >= 3.12 (sys.activate_stack_trampoline)")
        sys.exit(1)

    print(f"[*] perf trampoline on; record with: perf record -F 999 -g -p {os.getpid()}")
    activate("perf")
    try:
        fuzzer.run(max_execs=getattr(args, "max_execs", 0))
    finally:
        sys.deactivate_stack_trampoline()


_PROFILERS = {
    ProfileMode.CPROFILE: _run_cprofile,
    ProfileMode.SAMPLE: _run_sampled,
    ProfileMode.PERF: _run_perf,
}


def _parse_orbit_arg(spec):
    """``--orbit-dedup`` text -> OrbitSpec list, or None when unset."""
    if spec is None:
        return None
    from fuzzer_tool.core.orbit_dedup import parse_orbit_spec  # noqa: PLC0415

    return parse_orbit_spec(spec)


def cmd_fuzz(args):
    """Main fuzzing command."""
    # Mail config probe: no target is run.
    if getattr(args, "send_mail_test", False):
        return _run_mail_test(args)
    if getattr(args, "push_test", False):
        return _run_push_test(args)
    # Checked first: in round mode the flag would silently do nothing.
    if (
        getattr(args, "admit_all", False)
        and getattr(args, "tcp_mode", TcpMode.ROUND.value) != TcpMode.DIRECT.value
    ):
        print("[-] --admit-all needs --tcp-mode direct")
        sys.exit(1)

    # Applied before anything can spawn a child, so the setting is in force
    # for the whole run including early teardown.
    if getattr(args, "no_kill_children", False):
        from fuzzer_tool.services.fuzzer import set_kill_children_enabled

        set_kill_children_enabled(False)
        print("[*] Child process groups will NOT be killed on exit")

    # --save-core: RLIMIT_CORE is raised by Fuzzer._arm_core_dumps() once seed
    # calibration has finished, not here; calibration crashes are queued.
    if getattr(args, "save_core", False):
        print("[*] --save-core: OS core dumps will be enabled after seed calibration")

    # A1 — alignment cost limits. The Myers path itself is unconditional (it
    # fixes an OOM, not a benchmark); these only tune where it gives up.
    _diff_max_d = getattr(args, "diff_myers_max_d", 0) or 0
    _diff_max_bytes = getattr(args, "diff_myers_max_bytes", 128 * 1024 * 1024)
    if _diff_max_d or _diff_max_bytes != 128 * 1024 * 1024:
        from fuzzer_tool.core.similarity import configure_diff_limits

        configure_diff_limits(max_d=_diff_max_d, max_bytes=_diff_max_bytes)
        print(f"[*] diff limits: max_d={_diff_max_d or 'auto'}, max_bytes={_diff_max_bytes}")

    # A2 — crash clustering threshold. The pruning itself is exact and
    # therefore unconditional; only the threshold is tunable.
    _cc_threshold = getattr(args, "crash_cluster_threshold", 0.7)
    if _cc_threshold != 0.7:
        from fuzzer_tool.core.crash_metadata import configure_crash_cluster

        configure_crash_cluster(threshold=_cc_threshold)
        print(f"[*] crash clustering threshold: {_cc_threshold}")

    # Stack filter: bound before any crash is classified.
    _stack_ignore = getattr(args, "stack_ignore", None)
    if _stack_ignore:
        from fuzzer_tool.core.sanitizer import configure_stack_ignore

        configure_stack_ignore(_stack_ignore)
        print(f"[*] stack ignore: {len(_stack_ignore)} pattern(s)")

    # ASAN allocator errors: the runtime option is set by ldpreload_wrapper.
    _alloc_mode = AllocErrorMode(getattr(args, "asan_alloc_error", AllocErrorMode.DIE.value))
    if _alloc_mode is not AllocErrorMode.DIE:
        from fuzzer_tool.core.sanitizer import configure_alloc_error

        configure_alloc_error(_alloc_mode)
        print(f"[*] ASAN allocator errors: {_alloc_mode.value}")

    # Phase 1 / B1 — Floyd sampling.
    if getattr(args, "rand_floyd_sample", False):
        from fuzzer_tool.core.rand_pool import configure_rand_floyd

        configure_rand_floyd(True)
        print("[*] Floyd sampling enabled for RandPool.sample (k>=3)")

    # Normalize targets: support both old single-target and new multi-target
    import glob as _glob

    _NON_BINARY_EXT = {
        ".c",
        ".h",
        ".py",
        ".sh",
        ".md",
        ".txt",
        ".json",
        ".dict",
        ".gram",
        ".bak",
        ".bak2",
        ".log",
        ".csv",
        ".html",
        ".xml",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
        ".ini",
        ".conf",
        ".so",
        ".o",
        ".a",
        ".dylib",
        ".dll",
        ".class",
        ".jar",
    }

    if not hasattr(args, "targets") or args.targets is None:
        args.targets = [args.target]
    # Expand glob patterns (e.g. targets/fuzz_*)
    _GLOB_CHARS = set("*?[")
    expanded = []
    for t in args.targets:
        if any(c in t for c in _GLOB_CHARS):
            matches = _glob.glob(t)
            if matches:
                for m in sorted(matches):
                    ext = os.path.splitext(m)[1].lower()
                    if ext in _NON_BINARY_EXT:
                        continue
                    if not os.path.isfile(m):
                        continue
                    expanded.append(m)
        else:
            expanded.append(t)
    if not expanded:
        print("[-] No executable targets found from glob pattern")
        sys.exit(1)
    if getattr(args, "rs_nsym", None) is not None:
        from fuzzer_tool.core.mutations.rs_fix import check_params  # noqa: PLC0415

        try:
            check_params(args.rs_nsym, args.rs_block)
        except ValueError as e:
            print(f"[-] --rs-nsym/--rs-block: {e}")
            sys.exit(1)
    if getattr(args, "turbo_k", None) is not None:
        from fuzzer_tool.core.mutations.turbo_fix import (
            check_params as turbo_check,  # noqa: PLC0415
        )

        try:
            turbo_check(args.turbo_k, *args.turbo_qpp)
        except ValueError as e:
            print(f"[-] --turbo-k/--turbo-qpp: {e}")
            sys.exit(1)
    try:
        _parse_orbit_arg(getattr(args, "orbit_dedup", None))
    except ValueError as e:
        print(f"[-] --orbit-dedup: {e}")
        sys.exit(1)
    # Filter out non-executable files (source files, scripts, etc.)
    if not args.inprocess and not args.inprocess_direct:
        executable = [t for t in expanded if os.access(t, os.X_OK)]
        skipped = [t for t in expanded if not os.access(t, os.X_OK)]
        for s in skipped:
            print(f"[*] Skipping non-executable: {s}")
        if not executable:
            print("[-] No executable targets found")
            sys.exit(1)
        expanded = executable
    args.targets = expanded
    args.target = args.targets[0]
    corpus_dir, crashes_dir = _get_dirs(args, args.target)

    # Auto-detect ASAN instrumentation
    target_is_asan = _detect_asan(args.target)
    if target_is_asan:
        print(f"[*] ASAN detected in {args.target}")

        # For .so targets loaded via ctypes, ASAN must be first in library list.
        # Set LD_PRELOAD to ensure ASAN loads before Python's libraries.
        # Skip this if ASAN is statically linked (defined T/t symbol, not U).
        _preload_asan(args.target)

    # ASAN calls _exit() which kills inprocess-direct mode.
    # The verify_asan_link_order=0 shim and libasan are preloaded
    # via ctypes in fuzzer.py to make ASAN .so targets loadable
    # in direct mode.  ASAN-detected bugs may still abort the
    # process — the user accepts this tradeoff with --inprocess-direct.
    if target_is_asan and getattr(args, "inprocess_direct", False):
        print("[*] ASAN detected — will preload ASAN runtime for in-process mode")

    dictionary = []
    if args.dict:
        for dict_path in args.dict:
            # Expand globs
            paths = glob.glob(dict_path)
            if not paths:
                print(f"[-] Dictionary not found: {dict_path}")
                sys.exit(1)
            for p in paths:
                if not os.path.isfile(p):
                    print(f"[-] Dictionary not found: {p}")
                    sys.exit(1)
                tokens = load_dictionary(p)
                dictionary.extend(tokens)
                print(f"[*] Loaded {len(tokens)} tokens from {p}")
        # Deduplicate while preserving order
        seen = set()
        dictionary = [d for d in dictionary if not (d in seen or seen.add(d))]
        print(f"[*] Loaded {len(dictionary)} total tokens from {len(args.dict)} dictionary file(s)")

    # QEA and GA now run simultaneously when both are set — they share the
    # corpus and edge tracker but maintain independent populations, competing
    # for coverage discoveries and corpus slots.
    if getattr(args, "qea", False) and getattr(args, "ga", False):
        print("[*] --qea and --ga both set: both enabled (competing mode)")

    use_markov = args.markov or args.markov_gen

    # Auto-tune timeout if requested
    timeout = args.timeout
    if args.auto_timeout:
        tuned = _auto_tune_timeout(args.target, args.file_mode, args.target_args)
        if tuned is None:
            print(
                f"[*] Auto-timeout skipped: {args.target} is a shared object "
                f"(cannot be exec'd); keeping --timeout {timeout}s"
            )
        else:
            timeout = tuned
            print(f"[*] Auto-tuned timeout: {timeout:.2f}s")

    # Load grammar if specified
    grammar = None
    if args.grammar:
        from fuzzer_tool.core.grammar import load_grammar

        # Expand glob patterns in each grammar path
        grammar_paths = []
        for spec in args.grammar:
            if any(c in spec for c in "*?["):
                matches = glob.glob(spec)
                if not matches:
                    print(f"[-] No grammar files found matching pattern: {spec}")
                    sys.exit(1)
                grammar_paths.extend(matches)
                if len(matches) > 1:
                    print(f"[*] Multiple grammar files match {spec}, using: {', '.join(matches)}")
            else:
                grammar_paths.append(spec)

        # Load and merge all grammar files
        for i, path in enumerate(grammar_paths):
            g = load_grammar(path)
            if grammar is None:
                grammar = g
            else:
                grammar.merge(g)
            if i == 0:
                print(f"[*] Grammar loaded: {len(grammar.rules)} rules from {path}")
            else:
                print(f"[*] Merged grammar from {path} (total rules: {len(grammar.rules)})")
        grammar.boltzmann_mutate = args.grammar_boltzmann

    # Constraint-labelled FSM format (core/format_fsm.py): fsm_regen op.
    fsm = None
    if getattr(args, "fsm", None):
        fsm = _load_fsm_arg(args.fsm)
        if fsm is None:
            return 1

    # LTL property monitor (core/ltl.py): ltl_prefix op, violation crashes.
    ltl = None
    if getattr(args, "ltl", None):
        ltl = _load_ltl_arg(args.ltl)
        if ltl is None:
            return 1

    plot_graph_path = None
    coverage_log_arg = args.coverage_log
    if getattr(args, "plot_graph", None) is not None:
        plot_graph_path = (
            str(Path(corpus_dir) / "report.html") if args.plot_graph == "-" else args.plot_graph
        )
        if not coverage_log_arg:
            coverage_log_arg = str(Path(corpus_dir) / ".plot_graph_coverage_log.csv")

    # --elo all: enable every available meta-scheduler and seed scheduler so Elo
    # arbitrates them (previously only the operator meta-schedulers were enabled,
    # leaving the seed strategies listed-but-disabled with phantom matches)
    if getattr(args, "elo", None) == "all":
        args.mc_bandit = True
        args.mc_cem = True
        args.mopt = True
        args.replicator = True
        args.exp3 = True
        args.exp4 = True
        args.eps_greedy = True
        args.hierarchical_bandit = True
        args.gp_ucb = True
        args.bo_gp_ucb = True
        args.ducb = True
        args.ducb_gamma = None
        args.kl_ducb = True
        args.kl_ducb_gamma = 0.9999
        args.swucb = True
        args.swucb_window = None
        args.kl_swucb = True
        args.kl_swucb_window = 4000
        args.cucb = True
        args.cusum_ucb = True
        args.ducb_auto = True
        args.ms_ucb = True
        args.scale_ucb = True
        args.fewa = True
        args.fpl = True
        args.gradient = True
        args.whittle = True
        args.corral = True
        args.tsallis = True
        args.kalman_ts = True
        args.gamma_poisson = True
        args.ids = True
        args.phe = True
        args.exp3_ix = True
        args.regret_matching = True
        args.automaton = True
        args.ant_colony = True
        args.successive_elim = True
        args.las_vegas = True
        args.canary_scheduler = True
        args.consolidated_v1 = True
        args.consolidated_v2 = True
        args.moss = True
        args.bayes_ucb = True
        args.contextual = True
        args.c2ucb = True
        args.invasion = True
        args.garch = True
        args.continuum = True
        args.cma_es = True
        args.round_robin = True
        args.ga = True
        args.qea = True
        args.bayesian = True
        args.boltzmann = True
        args.ecofuzz = True
        args.markov_gen = True
        args.tang = True
        args.kruskal_count = True
        args.entropy_kl = True
        args.entropy_zscore = True
        # Softmax and TopK scheduler flags for --elo all
        args.softmax = True
        args.topk = True
        # Uniform / pair-cover schedulers
        args.op_uniform = True
        args.seed_uniform_scheduler = True
        args.seed_diverse_scheduler = True
        args.pos_uniform = True
        args.op_pair_cover = True
        # Mutation-side schedulers/features that are not Elo-arbitrated but are
        # part of the scheduling stack; flip them on so --elo all is the
        # everything-on switch (power schedule fast = classic AFL default)
        args.metropolis = True
        args.shapley = True
        args.mi_guided = True
        args.secretary = True
        args.wfc = True
        args.lineage = True
        args.mcts = True
        args.alphabeta = True
        args.schedule = "fast"

    # Negative-bloom filter: a pre-built corpus filter loaded once and
    # consulted in _is_repeat(). None when the flag is unset.
    negative_bloom = load_negative_bloom(getattr(args, "negative_bloom", None))

    differential = getattr(args, "differential", None)
    if differential is not None:
        _validate_target(differential)

    sand_targets = getattr(args, "sand_target", None)
    for sand_target in sand_targets or ():
        _validate_target(sand_target)

    if getattr(args, "no_l2l3_max_cap", False):
        os.environ["FUZZ_NO_L2L3_MAX_CAP"] = "1"
    fuzzer = Fuzzer(
        target=args.target,
        multi_targets=args.targets if len(args.targets) > 1 else None,
        corpus_dir=corpus_dir,
        crashes_dir=crashes_dir,
        max_len=args.max_len,
        timeout=timeout,
        mutations_per_input=args.mutations,
        use_coverage=args.coverage,
        deep_coverage=args.deep_coverage,
        max_bps=args.max_bps,
        dictionary=dictionary,
        # --input-alias needs the memfd input, i.e. -F.
        file_mode=args.file_mode or bool(getattr(args, "input_alias", None)),
        target_args=args.target_args,
        input_alias=getattr(args, "input_alias", None),
        markov_order=args.markov_order if use_markov else 0,
        markov_generate=args.markov_gen,
        markov=Switch.OFF if getattr(args, "no_markov", False) else Switch.ON,
        mc_bandit=args.mc_bandit,
        slopt=getattr(args, "slopt", False),
        one_fifth=getattr(args, "one_fifth", False),
        one_fifth_target=getattr(args, "one_fifth_target", ONE_FIFTH_TARGET),
        mc_cem=args.mc_cem,
        mc_cycle_detect=getattr(args, "mc_cycle_detect", False),
        mopt=getattr(args, "mopt", False),
        mopt_mc_stop_multiplier=getattr(args, "mopt_mc_stop_multiplier", None),
        swarm_inertia=InertiaMode(getattr(args, "swarm_inertia", InertiaMode.CONSTANT.value)),
        cmaes=getattr(args, "cma_es", False),
        cmaes_pop_size=getattr(args, "cmaes_pop_size", 8),
        cmaes_generation_size=getattr(args, "cmaes_generation_size", 200),
        cmaes_step_size=getattr(args, "cmaes_step_size", 0.3),
        cmaes_elite_frac=getattr(args, "cmaes_elite_frac", 0.5),
        targets=getattr(args, "target_functions", None),
        use_cfg_cache=not getattr(args, "no_cfg_cache", False),
        gate_bonus=getattr(args, "gate_bonus", 0.0),
        distance_metric=DistanceMetric(
            getattr(args, "distance_metric", DistanceMetric.HARMONIC.value)
        ),
        anneal_budget=getattr(args, "anneal_budget", 0),
        boltzmann=getattr(args, "boltzmann", False),
        tang=getattr(args, "tang", False),
        tang_rank=getattr(args, "tang_rank", 10),
        tang_refit_interval=getattr(args, "tang_refit_interval", 2000),
        tang_mode=getattr(args, "tang_mode", "tang"),
        ecofuzz=getattr(args, "ecofuzz", False),
        ecofuzz_mc_penalty_multiplier=getattr(args, "ecofuzz_mc_penalty_multiplier", None),
        metropolis=getattr(args, "metropolis", False),
        crash_explore=getattr(args, "crash_explore", False),
        novel_crash_reward=getattr(args, "novel_crash_reward", False),
        uninit_probe=getattr(args, "uninit_probe", False),
        i2s_fixpoint=getattr(args, "i2s_fixpoint", False),
        i2s_fixpoint_iters=getattr(args, "i2s_fixpoint_iters", 8),
        impossible_prune=getattr(args, "impossible_prune", False),
        affine_mod=getattr(args, "affine_mod", False),
        affine_mod_execs=getattr(args, "affine_mod_execs", AFFINE_MOD_EXECS),
        derived_cmp=getattr(args, "derived_cmp", False),
        save_core=getattr(args, "save_core", False),
        fox_newton=getattr(args, "fox_newton", False),
        mc_elite_frac=args.mc_elite_frac,
        mc_refit_interval=args.mc_refit_int,
        mc_decay_interval=getattr(args, "mc_decay_interval", 100),
        mc_arm_decay=getattr(args, "mc_arm_decay", 0.999),
        pairwise_blend=getattr(args, "pairwise_blend", 0.0),
        second_order_blend=getattr(args, "second_order_blend", 0.0),
        sharpe_kelly_blend=getattr(args, "sharpe_kelly_blend", 0.0),
        stats_file=args.stats_file,
        stats_interval=args.stats_interval,
        coverage_report=args.coverage_report,
        coverage_log=coverage_log_arg,
        stack_heartbeat=(
            str(Path(corpus_dir) / ".fuzz_stack.txt")
            if getattr(args, "stack_heartbeat", None) == "__auto__"
            else getattr(args, "stack_heartbeat", None)
        ),
        grammar=grammar,
        fsm=fsm,
        ltl=ltl,
        persistent=args.persistent,
        calibrate_stability=getattr(args, "calibrate_stability", 0),
        touched_scan=getattr(args, "touched_scan", None),
        shared_virgin=getattr(args, "shared_virgin", False),
        cmplog=not getattr(args, "no_cmplog", False),
        cmplog_max_tokens=getattr(args, "cmplog_max_tokens", 0),
        cmplog_max_pairs=getattr(args, "cmplog_max_pairs", 0),
        cmplog_workdir=getattr(args, "cmplog_workdir", None)
        or None,  # Will fall back to cachedir in CmplogCollector
        cmplog_fifo_sink=getattr(args, "cmplog_fifo_sink", True),
        cmplog_fifo_sink_size=getattr(args, "cmplog_fifo_sink_size", None),
        compcov_level=getattr(args, "compcov_level", 0),
        cmp_prune_const=getattr(args, "cmp_prune_const", False),
        cmplog_site_cap=getattr(args, "cmplog_site_cap", 0),
        cmplog_dedup_scope=getattr(args, "cmplog_dedup_scope", DedupScope.DRAIN),
        cmplog_records=getattr(args, "cmplog_records", RecordChannel.TEXT),
        max_corpus=args.max_corpus,
        max_corpus_bytes=getattr(args, "max_corpus_bytes", 0),
        minimize_every_execs=getattr(args, "minimize_every_execs", 0),
        auto_minimize=Switch.OFF if getattr(args, "no_auto_minimize", False) else Switch.ON,
        trim_new_coverage=Switch.ON if getattr(args, "trim_new_coverage", False) else Switch.OFF,
        prune_corpus_max_memory=getattr(args, "prune_corpus_on_max_memory", 80),
        bootstrap=getattr(args, "bootstrap", False),
        bootstrap_k=getattr(args, "bootstrap_k", 1),
        no_shm=args.no_shm,
        use_ptrace=args.ptrace,
        adaptive_havoc=not getattr(args, "no_adaptive_havoc", False),
        adaptive_timeout=getattr(args, "adaptive_timeout", False),
        resume=args.resume,
        trace_crashes=args.trace,
        run_mode=RunMode.LITE if getattr(args, "lightweight", False) else RunMode.FULL,
        learn_format=getattr(args, "learn_format", False),
        format_consistency_k=getattr(args, "format_consistency_k", 0),
        format_reseg=getattr(args, "format_reseg", False),
        corpus_ppmd=getattr(args, "corpus_ppmd", False),
        mdl_tiebreak=getattr(args, "mdl_tiebreak", False),
        corpus_quasiperiodicity=getattr(args, "corpus_quasiperiodicity", False),
        inprocess=args.inprocess,
        inprocess_direct=args.inprocess_direct,
        inprocess_func=args.inprocess_func,
        seed=resolve_seed(args.seed),
        clock=ClockMode(getattr(args, "clock", ClockMode.VIRTUAL.value)),
        shm_write_guard=WriteGuard[getattr(args, "shm_write_guard", "off").upper()],
        input_placement=InputPlacement(
            getattr(args, "input_placement", InputPlacement.EXACT.value)
        ),
        state_restore=StateRestore(getattr(args, "snapshot_restore", StateRestore.GLOBALS.value)),
        touched_atomic=getattr(args, "touched_atomic", None),
        ctx_sensitive=getattr(args, "ctx_sensitive", None),
        alloc_sizes=getattr(args, "alloc_sizes", False),
        extra_crash_codes=args.crash_codes,
        replay_n=args.replay_n,
        repro_gate=getattr(args, "repro_gate", 0),
        crash_tmin_execs=getattr(args, "crash_tmin_execs", 0),
        asan_target=getattr(args, "asan_target", None),
        ubsan_target=getattr(args, "ubsan_target", None),
        sand_targets=sand_targets,
        crash_blocklist=_load_hash_list(getattr(args, "crash_blocklist", None)),
        crash_allowlist=_load_hash_list(getattr(args, "crash_allowlist", None)),
        crash_blacklist=_load_crash_blacklist(_crash_blacklist_path(args, corpus_dir)),
        save_smaller=getattr(args, "save_smaller", False),
        honggfuzz=getattr(args, "honggfuzz", False),
        hw_perf=getattr(args, "hw_perf", False),
        ijon=getattr(args, "ijon", False),
        stack_depth_max=getattr(args, "stack_depth_max", False),
        pos_cpa=getattr(args, "pos_cpa", False),
        ijon_schedule_maxmap=getattr(args, "ijon_schedule_maxmap", DEFAULT_SCHEDULE_MAXMAP),
        c11=getattr(args, "c11", False),
        value_profile=ValueProfile(getattr(args, "value_profile", ValueProfile.OFF.value)),
        rq_add_key=getattr(args, "rq_add_key", False),
        rq_lfsr_key=getattr(args, "rq_lfsr_key", False),
        rq_xor_guess=getattr(args, "rq_xor_guess", False),
        rq_sbox=getattr(args, "rq_sbox", False),
        stall_mode=StallMode(getattr(args, "stall_mode", StallMode.RANDOM.value)),
        hw_perf_counters=getattr(args, "hw_perf_counters", None),
        hw_instr_limit=getattr(args, "hw_instr_limit", 0),
        intel_pt=getattr(args, "intel_pt", False),
        intel_pt_mode=getattr(args, "intel_pt_mode", "block"),
        lbr=getattr(args, "lbr", False),
        lbr_period=getattr(args, "lbr_period", 0),
        schedule_ablation=getattr(args, "schedule_ablation", None),
        schedule=getattr(args, "schedule", "base"),
        aflgo_cooling=getattr(args, "aflgo_cooling", "exp"),
        t_x_minutes=getattr(args, "t_x", 60.0),
        replicator=getattr(args, "replicator", False),
        replicator_mc_stop_multiplier=getattr(args, "replicator_mc_stop_multiplier", None),
        exp3=getattr(args, "exp3", False),
        exp4=getattr(args, "exp4", False),
        invasion=getattr(args, "invasion", False),
        round_robin=getattr(args, "round_robin", False),
        op_uniform=getattr(args, "op_uniform", False),
        canary_scheduler=getattr(args, "canary_scheduler", False),
        seed_canary_scheduler=getattr(args, "seed_canary_scheduler", False),
        seed_round_robin_scheduler=getattr(args, "seed_round_robin_scheduler", False),
        seed_uniform_scheduler=getattr(args, "seed_uniform_scheduler", False),
        seed_diverse_scheduler=getattr(args, "seed_diverse_scheduler", False),
        seed_drr_scheduler=getattr(args, "seed_drr_scheduler", False),
        seed_mlfq_scheduler=getattr(args, "seed_mlfq_scheduler", False),
        seed_stride_scheduler=getattr(args, "seed_stride_scheduler", False),
        seed_stride_cost=getattr(args, "seed_stride_cost", False),
        seed_lottery_scheduler=getattr(args, "seed_lottery_scheduler", False),
        seed_lottery_currency=getattr(args, "seed_lottery_currency", "off"),
        seed_lottery_transfer=getattr(args, "seed_lottery_transfer", 0.0),
        seed_eevdf_scheduler=getattr(args, "seed_eevdf_scheduler", False),
        seed_bfq_scheduler=getattr(args, "seed_bfq_scheduler", False),
        seed_sfq_scheduler=getattr(args, "seed_sfq_scheduler", False),
        seed_codel_scheduler=getattr(args, "seed_codel_scheduler", False),
        seed_aimd_scheduler=getattr(args, "seed_aimd_scheduler", False),
        seed_p2c_scheduler=getattr(args, "seed_p2c_scheduler", False),
        seed_branch_scheduler=getattr(args, "seed_branch_scheduler", False),
        seed_dpp_scheduler=getattr(args, "seed_dpp_scheduler", False),
        seed_gram_scheduler=getattr(args, "seed_gram_scheduler", False),
        seed_gram_mode=getattr(args, "seed_gram_mode", "peripheral"),
        seed_consolidated_scheduler=getattr(args, "seed_consolidated_scheduler", False),
        pos_consolidated=getattr(args, "pos_consolidated", False),
        pos_good_turing=getattr(args, "pos_good_turing", False),
        pos_saliency=getattr(args, "pos_saliency", False),
        pos_harmonic=getattr(args, "pos_harmonic", False),
        joint_liveness=getattr(args, "joint_liveness", False),
        byte_interaction=getattr(args, "byte_interaction", False),
        influence=getattr(args, "influence", False),
        cut_damage=getattr(args, "cut_damage", False),
        waypoints=getattr(args, "waypoints", False),
        prove_dead=getattr(args, "prove_dead", False),
        field_hmm=getattr(args, "field_hmm", False),
        field_hmm_states=getattr(args, "field_hmm_states", 8),
        stage_execs=getattr(args, "stage_execs", 1),
        prune_cost=getattr(args, "prune_cost", False),
        packed_edges=getattr(args, "packed_edges", False),
        saliency_targets=getattr(args, "saliency_targets", "gt"),
        pos_kadane=getattr(args, "pos_kadane", False),
        pos_emeans=getattr(args, "pos_emeans", False),
        pos_emeans_tau=getattr(args, "pos_emeans_tau", 0.0),
        pos_pca=getattr(args, "pos_pca", False),
        pos_pca_rotation=getattr(args, "pos_pca_rotation", Rotation.PCA.value),
        pos_learn=getattr(args, "pos_learn", False),
        pos_hotspot=getattr(args, "pos_hotspot", False),
        pos_mutable=getattr(args, "pos_mutable", None),
        seed_newest_scheduler=getattr(args, "seed_newest_scheduler", False),
        seed_fess_scheduler=getattr(args, "seed_fess_scheduler", False),
        fess_inherit=Switch.ON if getattr(args, "fess_inherit", False) else Switch.OFF,
        seed_fess_mode=FessMode(getattr(args, "seed_fess_mode", FessMode.LEAST_EFFORT.value)),
        fess_cell_novelty=Switch.ON if getattr(args, "fess_cell_novelty", False) else Switch.OFF,
        respawn_backoff=Switch.ON if getattr(args, "respawn_backoff", False) else Switch.OFF,
        advisors=getattr(args, "advisors", False),
        plateau_groups=getattr(args, "plateau_groups", False),
        elo_stale_bench=Switch.ON if getattr(args, "elo_stale_bench", False) else Switch.OFF,
        density_weight=Switch.ON if getattr(args, "density_weight", False) else Switch.OFF,
        prune_density=Switch.ON if getattr(args, "prune_density", False) else Switch.OFF,
        trim_sparse=Switch.ON if getattr(args, "trim_sparse", False) else Switch.OFF,
        bloat_reward=Switch.ON if getattr(args, "bloat_reward", False) else Switch.OFF,
        corpus_tokens=Switch.ON if getattr(args, "corpus_tokens", False) else Switch.OFF,
        frontier_bin=getattr(args, "frontier_bin", None),
        frontier_p=getattr(args, "frontier_p", DEFAULT_P_FRONTIER),
        seed_newest_p=getattr(args, "seed_newest_p", DEFAULT_P_NEWEST),
        lst_revisit=getattr(args, "lst_revisit", 0.0),
        burn_front=getattr(args, "burn_front", False),
        position_arena=getattr(args, "position_arena", False),
        pos_canary=getattr(args, "pos_canary", False),
        pos_round_robin=getattr(args, "pos_round_robin", False),
        pos_fibonacci=getattr(args, "pos_fibonacci", False),
        pos_kl_ducb=getattr(args, "pos_kl_ducb", False),
        pos_fractal=getattr(args, "pos_fractal", False),
        pos_cmplog=getattr(args, "pos_cmplog", False),
        pos_lineage=getattr(args, "pos_lineage", False),
        pos_context=getattr(args, "pos_context", False),
        pos_levy=getattr(args, "pos_levy", False),
        pos_arena_arms=getattr(args, "pos_arena_arms", None),
        pos_boundary=getattr(args, "pos_boundary", False),
        pos_effector=getattr(args, "pos_effector", False),
        pos_token=getattr(args, "pos_token", False),
        pos_chunk=getattr(args, "pos_chunk", False),
        pos_changed=getattr(args, "pos_changed", False),
        pos_rare_mask=getattr(args, "pos_rare_mask", False),
        pos_centroid=getattr(args, "pos_centroid", False),
        pos_finch=getattr(args, "pos_finch", False),
        garch=getattr(args, "garch", False),
        continuum=getattr(args, "continuum", False),
        pll=getattr(args, "pll", False),
        recurrence=getattr(args, "recurrence", False),
        path_freq=PathCount(getattr(args, "path_freq", PathCount.FUZZ.value)),
        exec_gate=GateMode(getattr(args, "exec_gate", GateMode.OFF.value)),
        exec_gate_lift=getattr(args, "exec_gate_lift", DEFAULT_LIFT),
        exec_gate_eps=getattr(args, "exec_gate_eps", DEFAULT_EPS),
        exp3_gamma=getattr(args, "exp3_gamma", 0.1),
        exp4_gamma=getattr(args, "exp4_gamma", 0.1),
        eps_greedy=getattr(args, "eps_greedy", False),
        eps_greedy_epsilon0=getattr(args, "eps_greedy_epsilon0", 1.0),
        eps_greedy_decay=getattr(args, "eps_greedy_decay", 0.9995),
        softmax=getattr(args, "softmax", False),
        softmax_tau=getattr(args, "softmax_tau", 1.0),
        use_topk=getattr(args, "topk", False),
        topk_k=getattr(args, "topk_k", 1),
        hierarchical_bandit=getattr(args, "hierarchical_bandit", False),
        gp_ucb=getattr(args, "gp_ucb", False),
        bo_gp_ucb=getattr(args, "bo_gp_ucb", False),
        ducb=getattr(args, "ducb", False),
        ducb_gamma=getattr(args, "ducb_gamma", None),
        swucb=getattr(args, "swucb", False),
        swucb_window=getattr(args, "swucb_window", None),
        cucb=getattr(args, "cucb", False),
        cucb_gamma=getattr(args, "cucb_gamma", 0.9995),
        cusum_ucb=getattr(args, "cusum_ucb", False),
        cusum_ucb_m=getattr(args, "cusum_ucb_m", 30),
        cusum_ucb_epsilon=getattr(args, "cusum_ucb_epsilon", 0.1),
        cusum_ucb_h=getattr(args, "cusum_ucb_h", 40.0),
        cusum_ucb_xi=getattr(args, "cusum_ucb_xi", 0.6),
        ducb_auto=getattr(args, "ducb_auto", False),
        ms_ucb=getattr(args, "ms_ucb", False),
        scale_ucb=getattr(args, "scale_ucb", False),
        fewa=getattr(args, "fewa", False),
        fewa_alpha=getattr(args, "fewa_alpha", 0.5),
        fewa_max_window=getattr(args, "fewa_max_window", 512),
        fpl=getattr(args, "fpl", False),
        fpl_epsilon=getattr(args, "fpl_epsilon", 1.0),
        gradient=getattr(args, "gradient", False),
        gradient_alpha=getattr(args, "gradient_alpha", 0.05),
        gradient_temperature=getattr(args, "gradient_temperature", 1.0),
        gradient_temp_decay=getattr(args, "gradient_temp_decay", 0.9995),
        gradient_min_temperature=getattr(args, "gradient_min_temperature", 0.05),
        gradient_floor=getattr(args, "gradient_floor", 0.05),
        reactive=getattr(args, "reactive", False),
        reactive_forget=getattr(args, "reactive_forget", 0.003),
        reactive_spike=getattr(args, "reactive_spike", 3.0),
        corral=getattr(args, "corral", False),
        corral_eta=getattr(args, "corral_eta", 0.6),
        tsallis=getattr(args, "tsallis", False),
        tsallis_eta=getattr(args, "tsallis_eta", 2.0),
        kalman_ts=getattr(args, "kalman_ts", False),
        kalman_ts_q0=getattr(args, "kalman_ts_q0", 1e-8),
        gamma_poisson=getattr(args, "gamma_poisson", False),
        gamma_poisson_discount=getattr(args, "gamma_poisson_discount", 0.9998),
        ids=getattr(args, "ids", False),
        ids_samples=getattr(args, "ids_samples", 128),
        phe=getattr(args, "phe", False),
        phe_a=getattr(args, "phe_a", 1.1),
        exp3_ix=getattr(args, "exp3_ix", False),
        exp3_ix_eta_scale=getattr(args, "exp3_ix_eta_scale", 1.0),
        regret_matching=getattr(args, "regret_matching", False),
        regret_matching_mix=getattr(args, "regret_matching_mix", 0.1),
        automaton=getattr(args, "automaton", False),
        automaton_rate=getattr(args, "automaton_rate", 0.03),
        ant_colony=getattr(args, "ant_colony", False),
        ant_colony_rho=getattr(args, "ant_colony_rho", 0.05),
        whittle=getattr(args, "whittle", False),
        whittle_n_states=getattr(args, "whittle_n_states", 5),
        whittle_gamma=getattr(args, "whittle_gamma", 0.95),
        whittle_passive_decay=getattr(args, "whittle_passive_decay", 0.0),
        whittle_floor=getattr(args, "whittle_floor", 0.05),
        whittle_recompute_batch=getattr(args, "whittle_recompute_batch", 25),
        kruskal_count=getattr(args, "kruskal_count", False),
        entropy_kl=getattr(args, "entropy_kl", False),
        entropy_zscore=getattr(args, "entropy_zscore", False),
        entropy_zscore_target=getattr(args, "entropy_zscore_target", 0.0),
        entropy_deviation=getattr(args, "entropy_deviation", False),
        entropy_gradient=getattr(args, "entropy_gradient", False),
        entropy_gradient_decay=getattr(args, "entropy_gradient_decay", 0.98),
        entropy_loo=getattr(args, "entropy_loo", False),
        content_novelty_seed=getattr(args, "content_novelty_seed", False),
        entropic_seed=getattr(args, "entropic_seed", False),
        good_turing_seed=getattr(args, "good_turing_seed", False),
        good_turing_prior=getattr(args, "good_turing_prior", 20.0),
        good_turing_estimator=getattr(args, "good_turing_estimator", "gt"),
        good_turing_horizon=getattr(args, "good_turing_horizon", GOOD_TOULMIN_HORIZON),
        pool_drift=getattr(args, "pool_drift", False),
        dict_thompson=getattr(args, "dict_thompson", False),
        seed_residual=getattr(args, "seed_residual", False),
        edge_clusters=getattr(args, "edge_clusters", False),
        cluster_jaccard=getattr(args, "cluster_jaccard", CLUSTER_JACCARD),
        confirm_novelty=getattr(args, "confirm_novelty", False),
        priming_check=getattr(args, "priming_check", False),
        cov_retry=getattr(args, "cov_retry", 0),
        antifuzz_evade=getattr(args, "antifuzz_evade", False),
        successive_elim=getattr(args, "successive_elim", False),
        successive_elim_delta=getattr(args, "successive_elim_delta", 0.1),
        successive_elim_min_pulls=getattr(args, "successive_elim_min_pulls", 3),
        successive_elim_reopen=getattr(args, "successive_elim_reopen", 0),
        las_vegas=getattr(args, "las_vegas", False),
        las_vegas_delta=getattr(args, "las_vegas_delta", 0.05),
        las_vegas_min_pulls=getattr(args, "las_vegas_min_pulls", 3),
        las_vegas_reopen=getattr(args, "las_vegas_reopen", 0),
        op_katz=getattr(args, "op_katz", False),
        op_katz_alpha_fraction=getattr(args, "op_katz_alpha_fraction", 0.85),
        op_kuramoto=getattr(args, "op_kuramoto", False),
        op_kuramoto_k=getattr(args, "op_kuramoto_k", 1.0),
        op_kuramoto_omega_scale=getattr(args, "op_kuramoto_omega_scale", 1.0),
        op_kuramoto_dt=getattr(args, "op_kuramoto_dt", 0.05),
        op_kuramoto_steps_per_batch=getattr(args, "op_kuramoto_steps_per_batch", 5),
        op_kuramoto_recompute_batch=getattr(args, "op_kuramoto_recompute_batch", 25),
        op_tang=getattr(args, "op_tang", False),
        op_tang_rank=getattr(args, "op_tang_rank", 10),
        op_tang_refit_interval=getattr(args, "op_tang_refit_interval", 2000),
        op_kruskal_count=getattr(args, "op_kruskal_count", False),
        op_firefly=getattr(args, "op_firefly", False),
        op_credit=getattr(args, "op_credit", False),
        op_tpe=getattr(args, "op_tpe", False),
        op_strata=getattr(args, "op_strata", False),
        op_stride=getattr(args, "op_stride", False),
        op_p2c=getattr(args, "op_p2c", False),
        op_hrrn=getattr(args, "op_hrrn", False),
        op_qlearn=getattr(args, "op_qlearn", False),
        op_tabu=getattr(args, "op_tabu", False),
        op_hill_climb=getattr(args, "op_hill_climb", False),
        op_pair_cover=getattr(args, "op_pair_cover", False),
        op_good_turing=getattr(args, "op_good_turing", False),
        op_genetic=getattr(args, "op_genetic", False),
        strata=getattr(args, "strata", False),
        shaped_reward=getattr(args, "shaped_reward", False),
        shaped_reward_floor=getattr(args, "shaped_reward_floor", 0.0),
        continuum_reward=getattr(args, "continuum_reward", False),
        continuum_reward_floor=getattr(args, "continuum_reward_floor", 0.0),
        consolidated_v1=getattr(args, "consolidated_v1", False),
        consolidated_v2=getattr(args, "consolidated_v2", False),
        consolidated_prior=PriorMode(getattr(args, "consolidated_prior", PriorMode.FIXED.value)),
        moss=getattr(args, "moss", False),
        moss_gamma=getattr(args, "moss_gamma", 1.0),
        bayes_ucb=getattr(args, "bayes_ucb", False),
        # kl_ducb/kl_swucb/markov_blend were once passed to the retired
        # run_parallel but not here, so in the default mode --kl-ducb,
        # --kl-swucb (and --elo all, which sets both) and --markov-blend
        # built nothing. This is now the only keyword list, but it can still
        # drift against the parser, which is what
        # test_regression_cli_fuzzer_kwargs checks: every fuzz flag naming a
        # Fuzzer parameter must appear in this call.
        kl_ducb=getattr(args, "kl_ducb", False),
        kl_ducb_gamma=getattr(args, "kl_ducb_gamma", 0.9999),
        kl_swucb=getattr(args, "kl_swucb", False),
        kl_swucb_window=getattr(args, "kl_swucb_window", 4000),
        markov_blend=getattr(args, "markov_blend", False),
        differential_target=differential,
        dirichlet_alpha=AlphaMode(getattr(args, "dirichlet_alpha", AlphaMode.FIXED.value)),
        splice_donor=SpliceDonor(getattr(args, "splice_donor", SpliceDonor.UNIFORM.value)),
        target_schedule=TargetSchedule(
            getattr(args, "target_schedule", TargetSchedule.WEIGHTED.value)
        ),
        target_arena=getattr(args, "target_arena", False),
        gp_length_scale=getattr(args, "gp_length_scale", 1.0),
        gp_beta=getattr(args, "gp_beta", 2.0),
        bo_gp_length_scale=getattr(args, "bo_gp_length_scale", 1.0),
        bo_gp_noise=getattr(args, "bo_gp_noise", 0.01),
        contextual=getattr(args, "contextual", False),
        contextual_alpha=getattr(args, "contextual_alpha", 1.0),
        contextual_lambda=getattr(args, "contextual_lambda", 1.0),
        c2ucb=getattr(args, "c2ucb", False),
        c2ucb_alpha=getattr(args, "c2ucb_alpha", 1.0),
        c2ucb_lambda=getattr(args, "c2ucb_lambda", 1.0),
        c2ucb_min_out_rounds=getattr(args, "c2ucb_min_out_rounds", 30.0),
        shapley=getattr(args, "shapley", False),
        bayesian=getattr(args, "bayesian", False),
        gittins=getattr(args, "gittins", False),
        gittins_gamma=getattr(args, "gittins_gamma", 0.99),
        mi_guided=getattr(args, "mi_guided", False),
        renyi_weight=getattr(args, "renyi_weight", False),
        transfer_entropy=getattr(args, "transfer_entropy", False),
        te_correction=TECorrection[getattr(args, "te_correction", "shuffle").upper()],
        occupation=getattr(args, "occupation", False),
        causal_sector=getattr(args, "causal_sector", False),
        elo=getattr(args, "elo", False),
        elo_time_credit=getattr(args, "elo_time_credit", False),
        lineage=getattr(args, "lineage", False),
        lineage_backtrack=getattr(args, "lineage_backtrack", False),
        lineage_exhaust=getattr(args, "lineage_exhaust", False),
        mds_select=getattr(args, "mds_select", False),
        minimax_select=getattr(args, "minimax_select", False),
        inverse_lottery_select=getattr(args, "inverse_lottery_select", False),
        op_minimax=getattr(args, "op_minimax", False),
        wall_order=getattr(args, "wall_order", False),
        secretary=getattr(args, "secretary", False),
        secretary_window=getattr(args, "secretary_window", 500),
        secretary_exploration=getattr(args, "secretary_exploration", 0.368),
        overlap_density=getattr(args, "overlap_density", False),
        overlap_density_mode=getattr(args, "overlap_mode", "modifier"),
        overlap_min_jaccard=getattr(args, "overlap_min_jaccard", 0.25),
        overlap_density_blend=getattr(args, "overlap_blend", 0.5),
        poisson_disk_admission=getattr(args, "poisson_disk_admission", False),
        poisson_disk_min_jaccard=getattr(args, "poisson_disk_min_jaccard", 0.25),
        fractal_diversity=getattr(args, "fractal_diversity", False),
        fractal_diversity_depth=getattr(args, "fractal_diversity_depth", 3),
        fractal_diversity_bonus=getattr(args, "fractal_diversity_bonus", 1.3),
        sensitivity=getattr(args, "sensitivity", False),
        region_profile=getattr(args, "region_profile", False),
        fluctuation=getattr(args, "fluctuation_theorems", False),
        deterministic=getattr(args, "deterministic", True),
        forkserver=getattr(args, "forkserver", True),
        ga=getattr(args, "ga", False),
        qea=getattr(args, "qea", False),
        wfc=getattr(args, "wfc", False),
        path_negation=getattr(args, "path_negation", False),
        mcts=getattr(args, "mcts", False),
        alphabeta=getattr(args, "alphabeta", False),
        ga_pop_size=getattr(args, "ga_pop_size", 200),
        ga_gen_size=getattr(args, "ga_gen_size", 500),
        ga_elite_frac=getattr(args, "ga_elite_frac", 0.1),
        ga_crossover_rate=getattr(args, "ga_crossover_rate", 0.7),
        ga_mutation_rate=getattr(args, "ga_mutation_rate", 0.3),
        ga_tournament_size=getattr(args, "ga_tournament_size", 3),
        ga_speciation_threshold=getattr(args, "ga_speciation_threshold", 0.3),
        qea_rotation_angle=getattr(args, "qea_rotation_angle", 0.05),
        qea_strong_bias=getattr(args, "qea_strong_bias", None),
        qea_elite_reset=getattr(args, "qea_elite_reset", 0),
        qea_correlation=getattr(args, "qea_correlation", False),
        qea_correlation_delta=getattr(args, "qea_correlation_delta", 0.02),
        qea_correlation_max=getattr(args, "qea_correlation_max", 2.0),
        qea_correlation_sweeps=getattr(args, "qea_correlation_sweeps", 3),
        qea_cooling=getattr(args, "qea_cooling", False),
        qea_cooling_decay=getattr(args, "qea_cooling_decay", 0.98),
        qea_cooling_min_angle=getattr(args, "qea_cooling_min_angle", 0.005),
        continue_until_crash=getattr(args, "continue_until_crash", False),
        isolate_crash_fields=getattr(args, "isolate_crash_fields", False),
        crash_symbolize=getattr(args, "crash_symbolize", False),
        scan_gadgets=getattr(args, "rop_gadgets", False),
        glibc_heap_severity=getattr(args, "glibc_heap_severity", False),
        abort_is_crash=getattr(args, "abort_is_crash", False),
        rss_limit_mb=getattr(args, "rss_limit_mb", 0),
        max_rss_mb=getattr(args, "max_rss_mb", 0),
        calibrate=getattr(args, "calibrate", 0),
        stall_threshold=getattr(args, "stall", 1000),
        stall_release_edges=getattr(args, "stall_release_edges", 1),
        temp_control=getattr(args, "temperature_control", False),
        temp_setpoint_fraction=getattr(args, "temperature_setpoint", 0.5),
        temp_reference_rate=getattr(args, "temperature_reference_rate", None),
        map_size=getattr(args, "map_size", 0),
        max_collision_risk=getattr(args, "max_collision_risk", 30),
        debug=getattr(args, "debug", False),
        enable_regex_bomb=getattr(args, "enable_regex_bomb_mutations", False),
        colorize=getattr(args, "colorize", False),
        colorize_max_execs=getattr(args, "colorize_max_execs", 512),
        colorize_mode=getattr(args, "colorize_mode", "bisect"),
        swap_walk=getattr(args, "swap_walk", False),
        weizz_tags=getattr(args, "weizz_tags", False),
        weizz_tags_max_len=getattr(args, "weizz_tags_max_len", 8192),
        validity_energy=getattr(args, "validity_energy", False),
        swarm=getattr(args, "swarm", False),
        swarm_prob=getattr(args, "swarm_prob", DEFAULT_SWARM_PROB),
        swarm_scope=getattr(args, "swarm_scope", SCOPE_ROUND),
        swarm_seed_rounds=getattr(args, "swarm_seed_rounds", DEFAULT_SEED_ROUNDS),
        formatfuzzer=getattr(args, "formatfuzzer", False),
        ff_bin_dir=getattr(args, "ff_bin_dir", None),
        ff_templates=getattr(args, "ff_templates", None),
        custom_mutator=getattr(args, "custom_mutator", None),
        custom_mutator_isolation=getattr(args, "custom_mutator_isolation", "guard"),
        custom_mutator_timeout_ms=getattr(args, "custom_mutator_timeout", 1000),
        afl_custom_mutator=getattr(args, "afl_custom_mutator", None),
        email_on_crash=_mail_config_from_args(args),
        push_on_crash=_push_targets_from_args(args),
        tcp_listen_port=getattr(args, "tcp_listen_port", None),
        tcp_listen_host=getattr(args, "tcp_listen_host", TCP_DEFAULT_HOST),
        tcp_mode=TcpMode(getattr(args, "tcp_mode", TcpMode.ROUND.value)),
        tcp_admission=Admission.ALL
        if getattr(args, "admit_all", False)
        else Admission.NEW_COVERAGE,
        enable_x86_mutator=getattr(args, "x86_mutate", False),
        enable_arm_mutator=getattr(args, "arm_mutate", False),
        refresh_profile=getattr(args, "refresh_profile", False),
        corpus_boost=getattr(args, "corpus_boost", 0),
        boost_mean=getattr(args, "boost_mean", None),
        boost_std=getattr(args, "boost_std", None),
        boost_pad=getattr(args, "boost_pad", "repeat"),
        seed_skip_size=getattr(args, "seed_skip_size", 0),
        seed_truncate_size=getattr(args, "seed_truncate_size", 0),
        seed_slide_size=getattr(args, "seed_slide_size", 0),
        seed_slide_max_seeds=getattr(args, "seed_slide_max_seeds", 0),
        resize_map_on_stall=getattr(args, "resize_map_on_stall", False),
        job_scheduler=getattr(args, "job_scheduler", False),
        reseed_on_stall=getattr(args, "reseed_on_stall", False),
        enable_smt_z3=getattr(args, "enable_smt_z3", False),
        mod_solving=getattr(args, "mod_solving", "heuristic"),
        smt_query_cap=getattr(args, "smt_query_cap", z3_budget.QUERY_MAX_MS),
        smt_round_budget=getattr(args, "smt_round_budget", z3_budget.ROUND_BUDGET_MS),
        chi2_operator_interval=getattr(args, "chi2_operator_interval", 0),
        # --profile-hotpath wraps run() in cProfile; the periodic stats
        # block prints from inside that window, so its own formatting and
        # I/O land in the profile it is meant to measure -- and interleave
        # with the pstats dump on the way out. Pinned False, so the
        # suppression this flag exists to do never happened.
        quiet_stats=getattr(args, "profile_hotpath", False),
        no_save_state=getattr(args, "no_save_state", False),
        dedup_execs=not getattr(args, "no_dedup_execs", False),
        mutant_dedup=getattr(args, "mutant_dedup", False),
        seed_calibration=not getattr(args, "no_calibration", False),
        exec_dedup_backend=getattr(args, "exec_dedup_backend", "bloom"),
        orbit_dedup=_parse_orbit_arg(getattr(args, "orbit_dedup", None)),
        orbit_probe=getattr(args, "orbit_probe", DEFAULT_PROBE_PERIOD),
        cuckoo_seed_filter=getattr(args, "cuckoo_seed_filter", False),
        perf_novelty=not getattr(args, "no_perf_novelty", False),
        reject_code=getattr(args, "reject_code", None),
        op_span_reverse=getattr(args, "op_span_reverse", False),
        op_afl_det=getattr(args, "op_afl_det", False),
        op_span_relocate=getattr(args, "op_span_relocate", False),
        op_append=getattr(args, "op_append", False),
        poly1305_key=getattr(args, "poly1305_key", None),
        poly1305_tag_at=getattr(args, "poly1305_tag_at", -16),
        rs_nsym=getattr(args, "rs_nsym", None),
        rs_block=getattr(args, "rs_block", 255),
        rs_fcr=getattr(args, "rs_fcr", 0),
        rs_poly=getattr(args, "rs_poly", 0x11D),
        ldpc_code=getattr(args, "ldpc_alist", None),
        turbo_k=getattr(args, "turbo_k", None),
        turbo_qpp=getattr(args, "turbo_qpp", (3, 10)),
        hlx_algo=getattr(args, "hlx_algo", None),
        hlx_key_len=getattr(args, "hlx_key_len", 16),
        hlx_digest_at=getattr(args, "hlx_digest_at", None),
        rhx_round=getattr(args, "rhx_round", 0),
        rhx_target_word=getattr(args, "rhx_target_word", None),
        rhx_digest_at=getattr(args, "rhx_digest_at", None),
        sha1_collide_bits=getattr(args, "sha1_collide_bits", None),
        op_line_code=getattr(args, "op_line_code", False),
        op_crc_forge=getattr(args, "op_crc_forge", False),
        rq_xor_key=getattr(args, "rq_xor_key", False),
        checksum_sites=getattr(args, "checksum_sites", False),
        merkle_sites=getattr(args, "merkle_sites", False),
        grimoire=getattr(args, "grimoire", False),
        grimoire_max_execs=getattr(args, "grimoire_max_execs", 512),
        zip_seed_corpus=getattr(args, "zip_seed_corpus", False),
        delta_corpus=getattr(args, "delta_corpus", False),
        zip_compact_ratio=getattr(args, "zip_compact_ratio", 0.0),
        negative_bloom=negative_bloom,
    )
    # shlex.join, not " ".join: this string is now persisted into state.json
    # and printed as the command that reproduces the run, so an argument
    # containing a space or a quote (a --target-args value, a corpus path)
    # has to survive being copy-pasted back into a shell.
    fuzzer.invocation = shlex.join(sys.argv)

    # --log-json: opened here rather than inside the Fuzzer so the handle's
    # lifetime is bounded by the try/finally below. "-" means stderr, which
    # keeps the stream separate from the human stats line on stdout so a
    # consumer can read either one cleanly.
    log_json_path = getattr(args, "log_json", None)
    if log_json_path == "-":
        fuzzer._log_json_fh = sys.stderr
    elif log_json_path:
        Path(log_json_path).parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered append: a campaign is usually killed rather than
        # exited, so records must already be on disk when that happens, and
        # a --resume run should extend the series rather than truncate it.
        # noqa SIM115: the handle deliberately outlives this statement; it
        # is owned by the try/finally below, which is the context manager.
        fuzzer._log_json_fh = open(log_json_path, "a", buffering=1)  # noqa: SIM115

    # --output-graph: a plain list, not a file handle, since the whole
    # point is one PNG rendered from the full history at teardown. Left
    # as None (the StatsReporter no-ops on None) when the flag is unset,
    # so campaigns that don't ask for a graph don't pay to keep one.
    output_graph_path = getattr(args, "output_graph", None)
    if output_graph_path:
        fuzzer._campaign_graph_history = []

    # --log: crash-pipeline events (adapters/campaign_log.py), closed below.
    campaign = _open_campaign_log(fuzzer, getattr(args, "log", None))

    try:
        _run_fuzzer(fuzzer, args)
    finally:
        if campaign is not None:
            note_exit(fuzzer.crash_sigs, fuzzer.crashes_dir)
            campaign.close()

        fh = getattr(fuzzer, "_log_json_fh", None)
        if fh is not None and fh is not sys.stderr:
            fh.close()
        fuzzer._log_json_fh = None

        if output_graph_path:
            from fuzzer_tool.core.campaign_graph import render_campaign_graph

            render_campaign_graph(
                fuzzer._campaign_graph_history,
                output_graph_path,
                target_label=", ".join(getattr(args, "targets", []) or []),
            )

    # `is True`: only a real abort flag counts, not a stand-in fuzzer's attribute.
    aborted = getattr(fuzzer, "aborted", False) is True

    # A truncated campaign is not a finished ledger row.
    if getattr(args, "ledger_preset", None) is not None and not aborted:
        _record_ledger(args, fuzzer)

    if getattr(args, "edge_hist", False):
        from fuzzer_tool.core.edge_hist import fuzz_hist

        print(fuzz_hist(fuzzer))

    if args.report is not None:
        from fuzzer_tool.services.report import generate_report

        report = generate_report(fuzzer, corpus_dir, crashes_dir)
        if args.report == "-":
            print(report)
        else:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(report)
            print(f"[*] Report saved to {args.report}")

    _fuzz_sarif(args, fuzzer, crashes_dir)

    if plot_graph_path is not None:
        from fuzzer_tool.core.plotting import generate_html_report

        written = generate_html_report(fuzzer, coverage_log_arg, plot_graph_path)
        print(f"[*] Plot graph saved to {written}")

    return _EXIT_ABORTED if aborted else 0


def _auto_tune_timeout(target, file_mode=False, target_args=None, runs=10):
    """Run the target N times on empty input and set timeout to 5x median.

    Returns None when the target is a shared object: it is exec'd by every
    probe below, and a .so has no entry point (e_entry 0), so each run would
    segfault on an NX fetch at its own base (error 0x15, logged by the
    kernel) and the "median" would be the time-to-crash, not target time.
    """
    import time as _time

    from fuzzer_tool.adapters.process import run_target_file, run_target_stdin
    from fuzzer_tool.core.elf import detect_elf_type, is_elf_executable

    if detect_elf_type(target) == 3 and not is_elf_executable(target):
        return None

    tmp_dir = Path("/tmp") / f"tune_{os.getpid()}"
    if file_mode:
        tmp_dir.mkdir(parents=True, exist_ok=True)

    times = []
    for _ in range(runs):
        start = _time.monotonic()
        if file_mode:
            run_target_file(target, b"\n", 30, str(tmp_dir), target_args or [])
        else:
            run_target_stdin(target, b"\n", 30)
        elapsed = _time.monotonic() - start
        times.append(elapsed)

    if tmp_dir.exists():
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)

    times.sort()
    median = times[len(times) // 2]
    return max(5 * median, 0.05)


def cmd_import(args):
    """Import corpus from AFL/libFuzzer/honggfuzz."""
    from fuzzer_tool.services.import_corpus import (
        build_autotoken_dictionary,
        import_from_afl,
        import_from_honggfuzz,
        import_from_libfuzzer,
        import_from_pcap,
        write_dictionary,
    )

    if not _dir_exists(args.source_dir, "Import source"):
        return 1

    if args.format == "afl":
        seeds, crashes = import_from_afl(args.source_dir, args.corpus, args.crashes)
        print(f"[+] Imported {seeds} seeds, {crashes} crashes from AFL output")
    elif args.format == "libfuzzer":
        imported = import_from_libfuzzer(args.source_dir, args.corpus)
        print(f"[+] Imported {imported} seeds from libFuzzer corpus")
    elif args.format == "honggfuzz":
        imported, _ = import_from_honggfuzz(args.source_dir, args.corpus, args.crashes)
        print(f"[+] Imported {imported} seeds from honggfuzz")
    elif args.format == "pcap":
        imported = import_from_pcap(args.source_dir, args.corpus, args.window, args.framing)
        print(f"[+] Imported {imported} seeds from packet captures")

    if getattr(args, "autotokens", None):
        tokens = build_autotoken_dictionary(args.corpus)
        write_dictionary(tokens, args.autotokens)
        print(f"[+] Wrote {len(tokens)} autotokens to {args.autotokens}")
    return 0


def _tmin_run(args):
    """Load the grammar (if any) and minimize; None when the crash does not reproduce."""
    grammar = None
    if args.grammar:
        from fuzzer_tool.core.grammar import load_grammar

        # Expand glob patterns in each grammar path
        grammar_paths = []
        for spec in args.grammar:
            if any(c in spec for c in "*?["):
                matches = glob.glob(spec)
                if not matches:
                    print(f"[-] No grammar files found matching pattern: {spec}")
                    sys.exit(1)
                grammar_paths.extend(matches)
            else:
                grammar_paths.append(spec)

        # Load and merge all grammar files
        for i, path in enumerate(grammar_paths):
            g = load_grammar(path)
            if grammar is None:
                grammar = g
            else:
                grammar.merge(g)
            if i == 0:
                print(
                    f"[*] Grammar loaded: {len(grammar.rules)} rules from {path} (tree-level shrinking enabled)"
                )
            else:
                print(f"[*] Merged grammar from {path} (total rules: {len(grammar.rules)})")

    try:
        backend = _tmin_backend(args)
    except (AttributeError, OSError) as e:
        print(f"[-] In-process runner failed for {args.inprocess_func}: {e}", file=sys.stderr)
        return None

    try:
        return _tmin_call(args, grammar, backend)
    finally:
        backend.stop()


class TminBackend(NamedTuple):
    """tmin's executors: ``run`` per candidate (None: spawn), ``verify`` for the result."""

    run: Callable[[bytes], tuple[int, str]] | None
    verify: Callable[[bytes], tuple[int, str]] | None
    stop: Callable[[], None]


def _tmin_backend(args) -> TminBackend:
    """Replay's backend for a .so; executables spawn per candidate.

    Direct modes with a snapshot restore still share libc and heap state
    between candidates, so the result is re-checked in a fresh process (the
    loader): a minimum that only crashes after earlier candidates is refused.
    """
    from fuzzer_tool.services.minimize import ExecMode

    mode = _replay_exec_mode(args)
    if mode is ExecMode.SPAWN:
        return TminBackend(None, None, lambda: None)

    # No --inprocess-func: probe the entry point, as fuzz does.
    _warn_spawn_only(args)
    restore = StateRestore(args.snapshot_restore)
    run, stop = _so_exec(args.target, args.timeout, mode, args.inprocess_func, restore)
    if mode is ExecMode.LOADER or restore is StateRestore.OFF:
        return TminBackend(run, None, stop)

    verify, stop_verify = _so_exec(args.target, args.timeout, ExecMode.LOADER, args.inprocess_func)
    return TminBackend(run, verify, lambda: (stop(), stop_verify()))


def _tmin_call(args, grammar, backend: TminBackend):
    """Call the tmin service with the CLI args and a bound executor."""
    from fuzzer_tool.core.reducer import Prefix
    from fuzzer_tool.services.tmin import tmin

    return tmin(
        target=args.target,
        crash_file=args.crash_file,
        timeout=args.timeout,
        file_mode=args.file_mode,
        target_args=args.target_args,
        use_coverage=args.coverage,
        max_stages=args.max_stages,
        grammar=grammar,
        lineage=getattr(args, "lineage", False),
        corpus_dir=getattr(args, "corpus_dir", None),
        also_dir=getattr(args, "also_interesting", None),
        prefix=Prefix.GALLOP if getattr(args, "gallop_prefix", False) else Prefix.KEEP,
        run=backend.run,
        verify=backend.verify,
    )


def cmd_tmin(args):
    """Crash minimizer subcommand."""
    _validate_target(args.target)

    # Without -O the minimized bytes own stdout: all progress, the grammar
    # loader's included, goes to stderr.
    with contextlib.redirect_stdout(sys.stdout if args.output else sys.stderr):
        minimized = _tmin_run(args)

    if minimized is None:
        return 1

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_bytes(minimized)
        print(f"[+] Saved to {args.output}")
    else:
        sys.stdout.buffer.write(minimized)
    return 0


def cmd_root_cause(args):
    """Root-cause byte diff subcommand: isolate the minimal edit from a
    non-crashing baseline that is responsible for the crash."""
    _validate_target(args.target)
    from fuzzer_tool.services.root_cause import root_cause

    result = root_cause(
        target=args.target,
        crash_file=args.crash_file,
        corpus_dir=getattr(args, "corpus_dir", None),
        baseline_file=getattr(args, "baseline", None),
        timeout=args.timeout,
        file_mode=args.file_mode,
        target_args=args.target_args,
        use_coverage=args.coverage,
        max_stages=args.max_stages,
        isolate_png_ihdr=getattr(args, "isolate_png_ihdr", False),
        isolate_fields=getattr(args, "isolate_fields", None),
    )

    if result is None:
        return 1

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(result["report"])
        print(f"[+] Report saved to {args.output}")
    return 0


def cmd_crash_cluster(args):
    """Igor root-cause crash clustering subcommand (E4)."""
    _validate_target(args.target)
    from fuzzer_tool.services.crash_cluster import crash_cluster

    channel = InputChannel.FILE if args.file_mode else InputChannel.STDIN
    crash_cluster(
        target=args.target,
        crashes_dir=args.crashes_dir,
        timeout=args.timeout,
        channel=channel,
        target_args=args.target_args,
        max_execs=args.reduce_execs,
        iters=args.wl_iters,
        threshold=args.threshold,
        seed=args.seed,
        linkage=Linkage(args.linkage),
    )
    return 0


def cmd_crash_bisect(args):
    """Bisect git history for the commit that introduces (or fixes) a crash."""
    from fuzzer_tool.services.crash_bisect import BisectMode, SigMatch, crash_bisect

    result = crash_bisect(
        repo=args.repo,
        good=args.good,
        bad=args.bad,
        target=args.target,
        crash_file=args.crash_file,
        build_cmd=args.build_cmd,
        timeout=args.timeout,
        file_mode=args.file_mode,
        target_args=args.target_args,
        mode=BisectMode.FIXED if args.fixed else BisectMode.INTRODUCED,
        match=SigMatch(args.match),
        build_timeout=args.build_timeout,
    )
    if result is None:
        return 1

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(result.report())
        print(f"[+] Report saved to {args.output}")
    return 0


def _load_fsm_arg(path: str):
    """Load an --fsm spec; print the error and return None if it is bad."""
    from fuzzer_tool.core.format_fsm import load_fsm

    try:
        fsm = load_fsm(path)
    except (OSError, ValueError) as e:
        print(f"[-] --fsm {path}: {e}")
        return None
    print(f"[*] FSM loaded: {len(fsm.edges)} transitions from {path}")
    return fsm


def _load_ltl_arg(path: str):
    """Load an --ltl automaton and open the event file the shim writes.

    Prints the error and returns None if the automaton is bad. The event
    file path goes into ``__LTL_EVENTS_OUT`` so every target process (and an
    in-process .so) inherits it.
    """
    import atexit
    import tempfile

    from fuzzer_tool.core.ltl import LtlChannel

    fd, events = tempfile.mkstemp(prefix="fuzzer_ltl_", suffix=".ev")
    os.close(fd)
    atexit.register(_unlink_quiet, events)
    try:
        ch = LtlChannel.from_file(path, events)
    except (OSError, ValueError) as e:
        print(f"[-] --ltl {path}: {e}")
        return None
    os.environ["__LTL_EVENTS_OUT"] = events
    print(f"[*] LTL automaton loaded from {path}; events -> {events}")
    return ch


def _unlink_quiet(path: str) -> None:
    if os.path.exists(path):
        os.unlink(path)


def _genseed_fsm(args) -> int:
    """genseed --fsm: messages from a constraint-labelled FSM (StateLifter §6.3)."""
    from fuzzer_tool.adapters.filesystem import hash_data
    from fuzzer_tool.core.rand_pool import RandPool
    from fuzzer_tool.services.import_corpus import _write_seed

    fsm = _load_fsm_arg(args.fsm)
    if fsm is None:
        return 1

    dest = Path(args.corpus)
    rng = RandPool(seed=args.seed)
    seen: set[str] = set()
    for _ in range(args.count):
        data = fsm.generate(rng, args.max_len)
        if not data:
            continue
        h = hash_data(data)
        if h in seen:
            continue
        seen.add(h)
        _write_seed(dest, data, h)

    if args.euler_seed:
        seen |= _write_euler_seeds(fsm, rng, dest, args.max_len)

    print(f"[+] Wrote {len(seen)} FSM seed(s) to {dest}/seeds/")
    return 0


def _write_euler_seeds(fsm, rng, dest: Path, max_len: int) -> set[str]:
    """--euler-seed: seeds walking every live FSM transition (core/euler_walk.py)."""
    from fuzzer_tool.adapters.filesystem import hash_data
    from fuzzer_tool.core.euler_walk import euler_seeds
    from fuzzer_tool.services.import_corpus import _write_seed

    try:
        seeds = euler_seeds(fsm, rng)
    except ValueError as e:
        print(f"[-] --euler-seed: {e}")
        return set()

    written: set[str] = set()
    for data in seeds:
        if len(data) > max_len:
            print(f"[!] --euler-seed: {len(data)}-byte walk > --max-len {max_len}; skipped")
            continue
        h = hash_data(data)
        written.add(h)
        _write_seed(dest, data, h)
    print(f"[*] Euler walk: {len(seeds)} message(s) cover every live transition")
    return written


def cmd_genseed(args):
    """Write from-scratch seeds for one or more formats into a corpus dir.

    Exposes fuzzer_tool.core.format_generators -- the 35 shipped
    `_generate_random_<fmt>`/MINIMAL_SEEDS builders -- as a corpus-writing
    CLI, independent of whether a live campaign's target_profiler would
    ever detect that format. Plumbing only: all generation logic lives in
    format_generators/minimal_seeds/the mutation modules.
    """
    from fuzzer_tool.adapters.filesystem import hash_data
    from fuzzer_tool.core.format_generators import FORMATS, generate
    from fuzzer_tool.core.rand_pool import RandPool
    from fuzzer_tool.services.import_corpus import _write_seed

    if args.fsm:
        return _genseed_fsm(args)

    fmts = list(FORMATS) if args.format == "all" else [args.format]
    unknown = [f for f in fmts if f not in FORMATS]
    if unknown:
        print(f"[-] Unknown format(s): {', '.join(unknown)}")
        print(f"[*] Available formats: {', '.join(FORMATS)}")
        return 1

    dest = Path(args.corpus)
    rng = RandPool(seed=args.seed)
    seen: set[str] = set()
    written = 0
    for fmt in fmts:
        for _ in range(args.count):
            data = generate(fmt, max_len=args.max_len, rng=rng)
            if not data:
                continue
            h = hash_data(data)
            if h in seen:
                continue
            seen.add(h)
            _write_seed(dest, data, h)
            written += 1

    print(f"[+] Wrote {written} generated seed(s) across {len(fmts)} format(s) to {dest}/seeds/")
    if written < len(fmts) * args.count:
        skipped = len(fmts) * args.count - written
        print(f"[*] Skipped {skipped} duplicate(s) (constant builders repeat under --count)")
    return 0


def _minimize_exec_mode(args, target):
    """Replay backend for ``minimize``; same flag mapping as ``fuzz``.

    An ELF executable cannot be dlopen'd, so it stays on spawn, as in fuzz.
    """
    from fuzzer_tool.core.elf import is_elf_executable
    from fuzzer_tool.services.minimize import ExecMode

    if not (args.inprocess or args.inprocess_direct):
        return ExecMode.SPAWN
    if is_elf_executable(target):
        print(f"[*] {target} is an executable: exec mode, not in-process")
        return ExecMode.SPAWN
    if args.inprocess and args.inprocess_direct:
        return ExecMode.DIRECT
    if args.inprocess_direct:
        return ExecMode.DIRECT_LITE
    return ExecMode.LOADER


def cmd_minimize(args):
    """Corpus minimization subcommand."""
    # A module:function target has no file to check.
    if not (args.inprocess and ":" in args.target):
        _validate_target(args.target)
        _asan_so_ready(args.target)
    from fuzzer_tool.core.rand_pool import RandPool
    from fuzzer_tool.services.minimize import PruneMode, minimize_corpus

    rng = RandPool(seed=args.seed) if getattr(args, "seed", None) is not None else None

    prune = PruneMode.SET_COVER
    if getattr(args, "rate_distortion", False):
        prune = PruneMode.RATE_DISTORTION
    if getattr(args, "minimax_robust", False):
        prune = PruneMode.MINIMAX_ROBUST

    edge_hist = Switch.ON if getattr(args, "edge_hist", False) else Switch.OFF
    if edge_hist is Switch.ON and not args.coverage:
        print("[!] --edge-hist needs -c/--coverage: no edge data without it", file=sys.stderr)

    edge_comp = Switch.ON if getattr(args, "edge_components", False) else Switch.OFF
    if edge_comp is Switch.ON and not args.coverage:
        print("[!] --edge-components needs -c/--coverage: no edge data without it", file=sys.stderr)

    seed_cut = getattr(args, "seed_cut", 0) or 0
    if seed_cut == 1 or seed_cut < 0:
        print("[!] --seed-cut needs K >= 2: ignored", file=sys.stderr)
        seed_cut = 0
    if seed_cut and not args.coverage:
        print("[!] --seed-cut needs -c/--coverage: no edge data without it", file=sys.stderr)

    seed_knn = getattr(args, "seed_knn", 0) or 0
    if seed_knn < 0:
        print("[!] --seed-knn needs K >= 1: ignored", file=sys.stderr)
        seed_knn = 0
    if seed_knn and not args.coverage:
        print("[!] --seed-knn needs -c/--coverage: no edge data without it", file=sys.stderr)

    hall = Switch.ON if getattr(args, "hall", False) else Switch.OFF
    if hall is Switch.ON and not args.coverage:
        print("[!] --hall needs -c/--coverage: no edge data without it", file=sys.stderr)

    count_mode = (
        CountItems(args.count_aware) if getattr(args, "count_aware", None) else CountItems.OFF
    )
    if count_mode is not CountItems.OFF and not args.coverage:
        print("[!] --count-aware needs -c/--coverage: no edge data without it", file=sys.stderr)

    if not _dir_exists(args.corpus, "Corpus"):
        return 1

    kept, removed = minimize_corpus(
        target=args.target,
        corpus_dir=args.corpus,
        timeout=args.timeout,
        file_mode=args.file_mode,
        target_args=args.target_args,
        use_coverage=args.coverage,
        output_dir=args.output,
        target_frac=getattr(args, "target_frac", 0.95),
        prune=prune,
        exec_mode=_minimize_exec_mode(args, args.target),
        inprocess_func=args.inprocess_func,
        max_seeds=getattr(args, "max_seeds", 0),
        batch_mode=getattr(args, "batch", False),
        rng=rng,
        edge_hist=edge_hist,
        edge_components=edge_comp,
        seed_cut=seed_cut,
        seed_knn=seed_knn,
        count_items=count_mode,
        hall=hall,
        max_seed_bytes=args.max_seed_bytes,
        exact_nodes=getattr(args, "exact_cover_nodes", 0),
    )

    if removed == 0:
        print("[*] Corpus already minimal")
    return 0


def cmd_full_cover(args):
    """Corpus minimized against the edge dump's full coverage."""
    from fuzzer_tool.services.full_cover import (
        ArchiveReadOnly,
        EmptyDump,
        IncompleteCover,
        UnreachableEdges,
        full_cover,
    )

    try:
        rep = full_cover(
            args.edges,
            args.corpus,
            output_dir=args.output,
            allow_unreachable=args.allow_unreachable,
        )
    except UnreachableEdges as e:
        print(f"[-] {e}", file=sys.stderr)
        if e.partial is not None:
            print(
                f"[+] Corpus reaches {e.partial.reachable_edges} union edges "
                f"of {e.partial.union_edges} in dump "
                f"({e.partial.unreachable_edges} unreachable, {e.partial.unmeasured} unmeasured)"
            )
        return 2
    except (IncompleteCover, ArchiveReadOnly, EmptyDump) as e:
        print(f"[-] {e}", file=sys.stderr)
        return 2

    print(
        f"[+] Kept {rep.kept}/{rep.on_disk} seeds covering "
        f"{rep.reachable_edges} union edges "
        f"of {rep.union_edges} in dump "
        f"({rep.unreachable_edges} unreachable, {rep.unmeasured} unmeasured)"
    )
    return 0


def cmd_edge_dump(args):
    """Replay a corpus and write each seed's edge ids; no pruning."""
    if not (args.inprocess and ":" in args.target):
        _validate_target(args.target)
        _asan_so_ready(args.target)
    import time

    from fuzzer_tool.services.edge_export import export_edges

    # Push targets parsed before replay: a bad URL costs no replay.
    try:
        targets = _finish_push_targets(args.push_on_finish)
    except ValueError as exc:
        print(f"[!] --push-on-finish: {exc}")
        return 2

    start = time.monotonic()
    n = export_edges(
        target=args.target,
        corpus_dir=args.corpus,
        out_paths=args.out,
        timeout=args.timeout,
        file_mode=args.file_mode,
        target_args=args.target_args,
        exec_mode=_minimize_exec_mode(args, args.target),
        inprocess_func=args.inprocess_func,
        max_seed_bytes=args.max_seed_bytes,
        max_seeds=args.max_seeds,
        ensure_format_ids=args.ensure_format_ids,
    )
    rc = 0 if n else 1

    if targets:
        _push_finish(targets, args, n, rc, time.monotonic() - start)
    return rc


def _finish_push_targets(urls: list[str] | None):
    """``--push-on-finish`` targets: None when absent; a bare flag reads $FUZZER_PUSH_URL."""
    if urls is None:
        return None
    from fuzzer_tool.services.push import PUSH_ENV, push_targets

    targets = push_targets([u for u in urls if u])
    if not targets:
        raise ValueError(f"no URL given and ${PUSH_ENV} is empty")
    return targets


def _push_finish(targets, args, seeds: int, rc: int, elapsed: float) -> None:
    """One push per target; a failed push is reported, never changes *rc*."""
    from fuzzer_tool.services import push

    msg = push.edge_dump_message(
        target=args.target,
        corpus=args.corpus,
        outputs=args.out,
        seeds=seeds,
        rc=rc,
        elapsed=elapsed,
    )
    for target in targets:
        try:
            push.send_push(target, msg)
        except push.PushError as exc:
            print(f"[!] push failed: {exc}")


# ── negative-bloom subcommand ─────────────────────────────────────────────────


def load_negative_bloom(path: str | Path | None) -> "BloomFilter | None":
    """Load a negative-bloom file for use in fuzzing.

    Returns ``None`` when *path* is ``None`` (flag unset).  Any unusable file
    (missing, truncated, corrupted, wrong version) prints ``[!]`` to stderr
    and raises :exc:`SystemExit`.
    """
    if path is None:
        return None
    from fuzzer_tool.core.negative_bloom import load as _load_nb

    try:
        return _load_nb(path)
    except NegativeBloomError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        sys.exit(1)


def cmd_negative_bloom(args) -> int:
    """Build a negative-bloom filter from a corpus directory.

    Reads every seed under ``args.corpus`` (without injecting the synthetic
    default seed), builds a BloomFilter sized 10x the corpus, writes it as a
    gzip'd pickle to ``args.out``, and prints ingest stats.  An existing
    ``args.out`` is loaded first and the seeds are added on top; an
    unreadable one is left untouched.  ``args.batch_size`` seeds are read
    at a time (0: whole corpus through ``load_corpus``).
    """
    from fuzzer_tool.core.negative_bloom import load, print_stats, save

    batch_size = getattr(args, "batch_size", NEG_BLOOM_BATCH)
    if batch_size < 0:
        print(f"[!] --batch-size must be >= 0, got {batch_size}", file=sys.stderr)
        return 1

    corpus_dir = Path(args.corpus)
    if not corpus_dir.exists():
        print(f"[!] corpus directory not found: {corpus_dir}", file=sys.stderr)
        return 1

    # Extend, never clobber: a bad file aborts before anything is written.
    out = Path(args.out)
    try:
        base = load(out) if out.exists() else None
    except NegativeBloomError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1

    try:
        bf = _ingest_seeds(corpus_dir, batch_size, base)
    except NegativeBloomError:
        print(f"[!] no seeds found in {corpus_dir}", file=sys.stderr)
        return 1

    save(out, bf)
    print_stats(bf)
    if bf.over_capacity:
        print(
            f"[!] {bf.n_added} seeds over capacity {bf.capacity}: FP rate rising", file=sys.stderr
        )
    return 0


def _ingest_seeds(corpus_dir: Path, batch_size: int, base: "BloomFilter | None") -> "BloomFilter":
    """Seeds of *corpus_dir* into *base* (or a new filter), batched unless 0."""
    from fuzzer_tool.adapters.filesystem import iter_seed_batches, load_corpus
    from fuzzer_tool.core.negative_bloom import build, build_batched

    if batch_size == 0:
        seeds, _, _ = load_corpus(corpus_dir, add_default=False)
        return build(seeds, base)

    def _progress(batches):
        done = 0
        for batch in batches:
            done += len(batch)
            print(f"\r  Read {done} seeds", end="", flush=True)
            yield batch
        print()

    return build_batched(_progress(iter_seed_batches(corpus_dir, batch_size)), base)


def _verify_exec(args, data):
    """Run one crash input against the ASAN target; returns (rc, stderr)."""
    from fuzzer_tool.adapters.process import run_target_file, run_target_stdin

    if not args.file_mode:
        returncode, stderr, _ = run_target_stdin(
            target=args.asan_target,
            data=data,
            timeout=args.timeout,
            env=os.environ.copy(),
        )
        return returncode, stderr

    tmp_dir = Path("/tmp") / f"verify_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        returncode, stderr, _pid = run_target_file(
            target=args.asan_target,
            data=data,
            timeout=args.timeout,
            tmp_dir=str(tmp_dir),
            target_args=getattr(args, "target_args", None) or [],
            env=os.environ.copy(),
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return returncode, stderr


def _verify_verdict(name, returncode, stderr) -> bool:
    """Print the verdict for one crash; True when the crash reproduced."""
    from fuzzer_tool.adapters.process import SIGNAL_CRASH_CODES, signal_number
    from fuzzer_tool.core.sanitizer import SanitizerReport

    report = SanitizerReport.parse(stderr)
    if report and report.is_valid():
        print(f"  [+] {name}: {report.sanitizer}:{report.error_type}")
        return True
    # Before the signal check: -1 is the timeout sentinel, not signal 1.
    # stderr may hold partial output, so rc alone decides.
    if returncode == -1:
        print(f"  [-] {name}: timeout (not a crash)")
        return False
    if returncode in SIGNAL_CRASH_CODES or returncode < 0:
        print(f"  [+] {name}: signal {signal_number(returncode)}")
        return True
    print(f"  [-] {name}: no crash (rc={returncode})")
    return False


def cmd_verify(args):
    """Re-run crashes with ASAN target to confirm memory bugs.

    Takes a crashes directory (from fast no-ASAN fuzzing) and an
    ASAN-instrumented target, re-runs each crash to confirm it's
    a real memory bug detected by the sanitizer.
    """
    _validate_target(args.asan_target)

    crashes_dir = Path(args.crashes_dir)
    if not crashes_dir.is_dir():
        print(f"[-] Crashes directory not found: {args.crashes_dir}", file=sys.stderr)
        return 1

    enable_core_dumps()  # best-effort; never raises

    # Only process *.bin crash inputs; exclude sidecars (.hex, .json, .txt, .sh, .trace) and .core dumps
    crash_files = sorted(crashes_dir.glob("*.bin"))
    # Deduplicate and filter to actual files; exclude .core dumps and our own
    # extracted sidecars (<stem>.core_extracted.bin) to avoid recursion.
    crash_files = [
        f
        for f in set(crash_files)
        if f.is_file() and f.suffix != ".core" and not f.name.endswith(".core_extracted.bin")
    ]
    if not crash_files:
        print(f"[-] No crash files found in {args.crashes_dir}")
        return 1

    print(f"[*] Verifying {len(crash_files)} crashes against {args.asan_target}")

    confirmed = 0
    failed = 0
    errors = 0

    # Decided once: a .so runs in the loader child, anything else is exec'd.
    run, stop = (lambda data: _verify_exec(args, data)), None
    is_so = _is_shared_object(args.asan_target)
    if is_so:
        try:
            run, stop = _so_exec(args.asan_target, args.timeout)
        except (AttributeError, OSError) as e:
            print(f"[-] In-process runner failed: {e}", file=sys.stderr)
            return 1

    try:
        for crash_file in crash_files:
            data = crash_file.read_bytes()
            if not data:
                continue

            try:
                returncode, stderr = run(data)
            except Exception as e:
                print(f"  [!] {crash_file.name}: execution error: {e}")
                errors += 1
                continue

            if _verify_verdict(crash_file.name, returncode, stderr):
                confirmed += 1
                # Coredump cross-check (add-only: never changes the verdict).
                # After a confirmed crash, run the input unguarded so a real
                # OS core is produced, cross-check the input extracted from it
                # against the on-disk .bin, and persist the core and extracted
                # input as sidecars. A .so runs through the ctypes child; an
                # executable is spawned directly (stdin or file mode).
                _coredump_check(args, crash_file, data, is_so)
            else:
                failed += 1

    finally:
        if stop is not None:
            stop()

    print(f"\n[*] Results: {confirmed} confirmed, {failed} not reproduced, {errors} errors")
    return 0 if confirmed > 0 else 1


def _coredump_check(args, crash_file: Path, data: bytes, is_so: bool = True) -> None:
    """Core-verify one confirmed crash and write the sidecars; never raises on I/O.

    The ``<stem>.core_extracted.bin`` sidecar is always written when extraction
    succeeds (it is input-sized). The full ``<stem>.core`` sidecar is skipped
    with ``--no-core-sidecar`` or when the core exceeds ``--core-sidecar-max-mb``.
    """
    if is_so:
        _, core_path, note = run_direct_no_guard(
            target=args.asan_target, data=data, func_name="fuzz_shm_run", timeout=args.timeout
        )
        binary = Path(sys.executable)  # the core's main executable is the ctypes child
    else:
        _, core_path, note = run_exec_no_guard(
            target=args.asan_target,
            data=data,
            file_mode=args.file_mode,
            target_args=getattr(args, "target_args", None),
            timeout=args.timeout,
        )
        binary = Path(args.asan_target)
    name = crash_file.name
    extracted_sidecar = Path(args.crashes_dir) / (crash_file.stem + ".core_extracted.bin")
    try:
        status, extracted = cross_verify_with_extracted(core_path, binary, data)
        crashes = Path(args.crashes_dir)
        try:
            if core_path is not None:
                _copy_core_sidecar(args, core_path, crashes / (crash_file.stem + ".core"), name)
            if extracted is not None:
                extracted_sidecar.write_bytes(extracted)
        except OSError as e:
            print(f"  [!coredump] {name}: could not write sidecar: {e}")
    finally:
        if core_path is not None:
            core_path.unlink(missing_ok=True)

    if status == CoreStatus.MATCHED:
        print(
            f"  [coredump] {name}: core matches .bin (extracted saved as {extracted_sidecar.name})"
        )
    elif status == CoreStatus.MISMATCH:
        print(
            f"  [!coredump] {name}: core input differs from .bin (extracted saved as {extracted_sidecar.name})"
        )
    elif status == CoreStatus.NO_CORE:
        last = note.strip().splitlines()[-1] if note.strip() else ""
        why = core_pattern_warning() or last or "state-dependent crash or rlimit restricted"
        print(f"  [-coredump] {name}: could not core-verify ({why})")
    else:
        print(f"  [?coredump] {name}: core extraction error")


def _copy_core_sidecar(args, core_path: Path, dest: Path, name: str) -> None:
    """Copy the core next to the crash unless disabled or over the size cap."""
    if getattr(args, "no_core_sidecar", False):
        return
    cap_mb = getattr(args, "core_sidecar_max_mb", 0) or 0
    size = core_path.stat().st_size
    if cap_mb > 0 and size > cap_mb * 1024 * 1024:
        print(
            f"  [coredump] {name}: core is {size / 1048576:.0f} MiB, over "
            f"--core-sidecar-max-mb {cap_mb:g}: .core sidecar skipped"
        )
        return
    shutil.copy2(core_path, dest)


def _replay_exec(args, data, env):
    """Run the crash input once (file or stdin mode); returns (rc, stderr)."""
    from fuzzer_tool.adapters.process import run_target_file, run_target_stdin

    tmp_dir = None
    try:
        if args.file_mode:
            tmp_dir = Path("/tmp") / f"replay_{os.getpid()}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            returncode, stderr, _pid = run_target_file(
                target=args.target,
                data=data,
                timeout=args.timeout,
                tmp_dir=str(tmp_dir),
                target_args=args.target_args or [],
                env=env,
            )
        else:
            returncode, stderr, _pid = run_target_stdin(
                target=args.target, data=data, timeout=args.timeout, env=env
            )
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return returncode, stderr


def _fuzz_sarif(args, fuzzer, crashes_dir: str) -> None:
    """``fuzz --sarif``: crashes plus the run's S-box integrity findings."""
    sarif = getattr(args, "sarif", None)
    if sarif is None:
        return

    from fuzzer_tool.services.sarif_export import export_sarif

    sbox = getattr(fuzzer, "sbox_findings", ())
    try:
        n = export_sarif(crashes_dir, sarif, getattr(args, "sarif_src_root", ""), sbox)
        print(f"[*] SARIF: {n} result(s) -> {sarif}")
    except ValueError as e:
        print(f"[-] {e}", file=sys.stderr)


def cmd_sarif(args):
    """Export a crashes directory as a SARIF log for code scanning."""
    from fuzzer_tool.services.sarif_export import export_sarif

    if not Path(args.crashes_dir).is_dir():
        print(f"[-] Crashes directory not found: {args.crashes_dir}", file=sys.stderr)
        return 1

    try:
        n = export_sarif(args.crashes_dir, args.output, args.src_root)
    except ValueError as e:
        print(f"[-] {e}", file=sys.stderr)
        return 1

    print(f"[*] SARIF: {n} result(s) -> {args.output}")
    return 0


def cmd_mutants_build(args):
    """Build (or reuse) a mutant set for the mutant-kill metric."""
    from fuzzer_tool.adapters.mutant_build import TargetSpec
    from fuzzer_tool.services.mutant_kill import ALL_SITES, KillSetError, build_kill_set

    spec = TargetSpec(Path(args.src), Path(args.wrapper), tuple(Path(d) for d in args.include))
    cap = ALL_SITES if args.cap is None else args.cap
    try:
        got = build_kill_set(spec, Path(args.out), cap, args.seed, args.jobs)
    except KillSetError as exc:
        print(f"[-] {exc}", file=sys.stderr)
        return 1

    print(
        f"[+] {got.mutants} mutants ({got.equivalent} equivalent, {got.failed} failed) in {args.out}"
    )
    return 0


def cmd_mutants_score(args):
    """Score a corpus by the mutants it kills (prints a key=value line)."""
    from fuzzer_tool.services.mutant_kill import (
        DEFAULT_TIMEOUT_MS,
        Confirm,
        KillScorer,
        KillSetError,
    )

    corpus = Path(args.corpus)
    if not corpus.is_dir():
        print(f"[-] Corpus directory not found: {corpus}", file=sys.stderr)
        return 1

    try:
        timeout_ms = DEFAULT_TIMEOUT_MS if args.timeout_ms is None else args.timeout_ms
        scorer = KillScorer.open(
            Path(args.kill_set), args.jobs, timeout_ms, Confirm[args.confirm.upper()]
        )
    except KillSetError as exc:
        print(f"[-] {exc}", file=sys.stderr)
        return 1

    r = scorer.score(corpus)
    print(
        f"kills={r.kills} mutants={scorer.mutant_count} hangs={r.hangs} flaky={r.flaky} "
        f"inputs={r.inputs} clean_inputs={r.clean_inputs}"
    )
    return 0


def _replay_exec_mode(args):
    """Backend for ``replay``: fuzz's flag mapping for a .so; anything else spawns.

    A .so cannot be exec'd, so it never spawns; a script or executable
    cannot be dlopen'd, so it always does.
    """
    from fuzzer_tool.services.minimize import ExecMode

    if not _is_shared_object(args.target):
        return ExecMode.SPAWN

    mode = _minimize_exec_mode(args, args.target)
    return ExecMode.LOADER if mode is ExecMode.SPAWN else mode


def _replay_runner(args):
    """Bind replay's backend once: ``data -> (rc, stderr)``. Returns (run, stop, reset)."""
    from fuzzer_tool.services.minimize import ExecMode

    mode = _replay_exec_mode(args)
    if mode is ExecMode.SPAWN:
        env = os.environ.copy()
        return (lambda data: _replay_exec(args, data, env)), (lambda: None), _always_isolated

    # No --inprocess-func: probe the entry point, as fuzz does.
    _warn_spawn_only(args)
    restore = StateRestore(args.snapshot_restore)
    return _so_runner(args.target, args.timeout, mode, args.inprocess_func, restore)


# Runner sentinels (not signals): -1 timeout, -2 infrastructure failure.
_RC_TIMEOUT = -1
_RC_RUNNER_ERROR = -2


def _replay_hit(returncode: int, stderr: str) -> bool:
    """Crash verdict of ``_print_replay``: sanitizer report, or a signal (not a sentinel)."""
    from fuzzer_tool.adapters.process import SIGNAL_CRASH_CODES
    from fuzzer_tool.core.sanitizer import SanitizerReport

    report = SanitizerReport.parse(stderr)
    if report and report.is_valid():
        return True
    if returncode in (_RC_TIMEOUT, _RC_RUNNER_ERROR):
        return False
    return returncode in SIGNAL_CRASH_CODES or returncode < 0


# Files fuzz writes beside each crash input (save_crash, GDB .trace, --save-core): never
# inputs. .min (shrunk reproducer) is an input.
_REPLAY_SKIP_SUFFIXES = frozenset((".json", ".txt", ".log", ".sh", ".hex", ".trace", ".core"))
# Seed extracted from a core: a copy of its crash input, skipped as verify does.
_CORE_SEED_SUFFIX = ".core_extracted.bin"


def _printable(text: str) -> str:
    """*text* with control characters escaped: a filename must not drive the terminal.

    Example: ``"a\\x1b[2J.bin"`` prints as ``a\\x1b[2J.bin``, not a screen clear.
    """
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _sorted_entries(path, on_error) -> list:
    """One directory's entries by name; [] after reporting an unlistable one."""
    try:
        with os.scandir(path) as it:
            return sorted(it, key=lambda e: e.name)
    except OSError as e:
        on_error(e)
        return []


def _replay_inputs(root: Path, on_error) -> Iterator[Path]:
    """Input files below *root*: depth first, names sorted per directory.

    Streams: holds one listing per open level, never every path. Unlistable
    directories go to *on_error* (``rglob`` drops them silently).

        root/          yields  a/x.bin, a/y.bin, b.bin
        ├── a/{y,x}.bin
        └── b.bin
    """
    levels = [iter(_sorted_entries(root, on_error))]
    while levels:
        entry = next(levels[-1], None)
        if entry is None:
            levels.pop()
            continue
        if entry.is_symlink():
            continue
        if entry.is_dir():
            levels.append(iter(_sorted_entries(entry.path, on_error)))
            continue

        path = Path(entry.path)
        if path.suffix in _REPLAY_SKIP_SUFFIXES or path.name.endswith(_CORE_SEED_SUFFIX):
            continue
        if entry.is_file():
            yield path


class _ReplayTally:
    """Counts over a dir replay: reproduced, unreadable, unlistable dirs."""

    def __init__(self):
        self.total = 0
        self.hits = 0
        self.unreadable = 0
        self.scan_errors = 0
        self._warned = False

    def scan_failed(self, err: OSError) -> None:
        self.scan_errors += 1
        print(f"[!] Cannot list {_printable(str(err))}", file=sys.stderr)

    def not_isolated(self) -> None:
        """Warn once: no globals snapshot, so earlier files can change later verdicts."""
        if self._warned:
            return
        self._warned = True
        print(
            "[!] Files not isolated: no globals snapshot; verdicts may depend on order",
            file=sys.stderr,
        )

    def summary(self) -> str:
        line = f"[*] {self.hits}/{self.total} files reproduced"
        if self.unreadable:
            line += f", {self.unreadable} unreadable"
        if self.scan_errors:
            dirs = "dir" if self.scan_errors == 1 else "dirs"
            line += f", scan incomplete ({self.scan_errors} {dirs})"
        return line


def cmd_replay(args):
    """Replay crash inputs (files, or every input in a dir) against the target, ``--repeat`` times."""
    _validate_target(args.target)

    # Validate every path before building the runner.
    crash_paths = [Path(p) for p in args.crash_file]
    for crash_path in crash_paths:
        if not _replay_path_ok(crash_path):
            return 1
    if args.repeat < 1:
        print(f"[-] -N/--repeat must be >= 1, got {args.repeat}", file=sys.stderr)
        return 1

    tally = _ReplayTally()
    # Tally line for dirs and multi-path globs; a lone file keeps the plain verdict.
    is_dir = len(crash_paths) > 1 or crash_paths[0].is_dir()
    inputs = itertools.chain.from_iterable(
        _replay_inputs(p, tally.scan_failed) if p.is_dir() else (p,) for p in crash_paths
    )
    first = next(inputs, None)
    if first is None:
        shown = " ".join(_printable(str(p)) for p in crash_paths)
        print(f"[-] No crash inputs in {shown}", file=sys.stderr)
        return 1

    try:
        run, stop, reset = _replay_runner(args)
    except (AttributeError, OSError) as e:
        print(f"[-] In-process runner failed for {args.inprocess_func}: {e}", file=sys.stderr)
        return 1

    # One runner for every file; each file starts from the load-time globals.
    try:
        for path in itertools.chain((first,), inputs):
            if not reset() and is_dir:
                tally.not_isolated()
            verdict = _replay_one(run, path, args)
            tally.total += 1
            tally.hits += verdict is _Verdict.HIT
            tally.unreadable += verdict is _Verdict.UNREADABLE
    finally:
        stop()

    if is_dir:
        print(tally.summary())
    return 0 if tally.hits else 1


def _replay_path_ok(crash_path: Path) -> bool:
    """False (reported) for a symlinked or missing crash path."""
    shown = _printable(str(crash_path))
    # Before exists(): it follows the link.
    if crash_path.is_symlink():
        print(f"[-] Crash path is a symlink: {shown}", file=sys.stderr)
        return False
    if not crash_path.exists():
        print(f"[-] Crash file not found: {shown}", file=sys.stderr)
        return False
    return True


class _Verdict(Enum):
    """One input's replay outcome."""

    HIT = "hit"
    MISS = "miss"
    UNREADABLE = "unreadable"


def _replay_one(
    run: Callable[[bytes], tuple[int, str]], path: Path, args: argparse.Namespace
) -> _Verdict:
    """Replay one input ``--repeat`` times on *run*."""
    shown = _printable(str(path))
    try:
        data = path.read_bytes()
    except OSError as e:
        print(f"[-] Cannot read {shown}: {e.strerror or e}", file=sys.stderr)
        return _Verdict.UNREADABLE
    print(f"[*] Replaying {len(data)} bytes from {shown}")

    # Direct modes keep in-process state across repeats.
    # Keep only the first hit (reported) and the last run (fallback): memory bounded.
    hits = 0
    first_hit = None
    for _ in range(args.repeat):
        last = run(data)
        if not _replay_hit(*last):
            continue
        hits += 1
        first_hit = first_hit or last

    status = _print_replay(*(first_hit or last), args.timeout)
    if args.repeat > 1:
        print(f"[*] Reproduced {hits}/{args.repeat}")
    return _Verdict.HIT if status == 0 else _Verdict.MISS


def _print_replay(returncode: int, stderr: str, timeout: float) -> int:
    """Print one replay's verdict; 0 when it crashed, else 1."""
    from fuzzer_tool.adapters.process import SIGNAL_CRASH_CODES, signal_number
    from fuzzer_tool.core.sanitizer import SanitizerReport

    report = SanitizerReport.parse(stderr)
    if returncode == _RC_TIMEOUT and not (report and report.is_valid()):
        print(f"[*] Target timed out after {timeout}s")
        return 1

    # The runner failed (not the target): no verdict.
    if returncode == _RC_RUNNER_ERROR and not (report and report.is_valid()):
        print(f"[-] Runner error: {stderr[:200]}")
        return 1

    if report and report.is_valid():
        print(f"[+] Crash reproduced: {report.sanitizer}:{report.error_type}")
        print(f"    Fault address: {report.fault_addr}")
        if report.frames:
            print("    Stack trace:")
            for i, frame in enumerate(report.frames[:8]):
                print(f"      #{i} {frame}")
        return 0

    if returncode in SIGNAL_CRASH_CODES or returncode < 0:
        print(f"[+] Crash reproduced: signal {signal_number(returncode)}")
        return 0

    print(f"[*] No crash detected (returncode={returncode})")
    if stderr.strip():
        print(f"    stderr: {stderr[:200]}")
    return 1


# probe-size defaults: repeat range, allowed failing execs, input memory cap.
PROBE_MAX_REPEAT = 1024
PROBE_FAILURES = 2
PROBE_MAX_BYTES = 256 << 20


def _probe_failed(returncode: int, stderr: str) -> bool:
    """Timeout, signal or sanitizer report — same verdicts as ``replay``."""
    from fuzzer_tool.adapters.process import SIGNAL_CRASH_CODES
    from fuzzer_tool.core.sanitizer import SanitizerReport

    if returncode < 0 or returncode in SIGNAL_CRASH_CODES:
        return True
    report = SanitizerReport.parse(stderr)
    return bool(report and report.is_valid())


def cmd_probe_size(args):
    """Find the seed repeat count at which the target first fails.

    Each failing exec costs a timeout or OOM, so the search is the egg-drop
    schedule (``core/egg_drop.py``): at most ``--failures`` failing execs,
    minimal worst-case exec count. Assumes failure is monotone in size.
    """
    _validate_target(args.target)
    if args.failures < 1 or args.max_repeat < 1:
        print("[-] --failures and --max-repeat must be >= 1", file=sys.stderr)
        return 1

    seed_path = Path(args.seed)
    if not seed_path.is_file():
        print(f"[-] Seed file not found: {args.seed}", file=sys.stderr)
        return 1
    seed = seed_path.read_bytes()
    if not seed:
        print("[-] Seed is empty: repeating it cannot grow the input", file=sys.stderr)
        return 1
    if len(seed) * args.max_repeat > PROBE_MAX_BYTES:
        print(f"[-] {len(seed)} x {args.max_repeat} exceeds {PROBE_MAX_BYTES} bytes")
        return 1

    from fuzzer_tool.core.egg_drop import find_threshold

    if _is_shared_object(args.target):
        try:
            run, stop = _so_exec(args.target, args.timeout)
        except (AttributeError, OSError) as e:
            print(f"[-] In-process runner failed: {e}", file=sys.stderr)
            return 1
    else:
        env = os.environ.copy()
        run, stop = (lambda data: _replay_exec(args, data, env)), (lambda: None)

    def fails(reps: int) -> bool:
        return _probe_failed(*run(seed * reps))

    try:
        res = find_threshold(fails, 1, args.max_repeat, args.failures)
    finally:
        stop()

    print(f"[*] {res.probes} execs, {res.failures} failing")
    if res.threshold is None:
        print(f"[*] no failure up to {args.max_repeat} repeats")
        return 1
    print(f"[+] threshold: {res.threshold} repeats ({res.threshold * len(seed)} bytes)")
    return 0


# Cost metrics. cpu (the child's CPU time from getrusage) covers the child's
# whole life and needs nothing, so auto uses it. The perf counters attach to
# the child after it has started: under load a short run is missed in part
# or almost whole (start-up read as 7 us instead of ~700 us), and the min of
# --repeat picks the most-truncated reading, so they are opt-in. Wall time
# is inflated by load on other cores.
TRIAGE_METRICS = ("cpu", "instructions", "task_clock", "wall")


def _child_cpu_us() -> int:
    """CPU time (user + sys, µs) of every reaped child so far."""
    import resource

    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((r.ru_utime + r.ru_stime) * 1e6)


def _parse_region(text: str) -> tuple[int, int]:
    """``A:B`` -> (A, B), the half-open byte span grown by ``--region``."""
    a, sep, b = text.partition(":")
    try:
        if not sep:
            raise ValueError
        start, end = int(a, 0), int(b, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected START:END, got {text!r}") from None
    if not 0 <= start < end:
        raise argparse.ArgumentTypeError(f"need 0 <= START < END, got {text!r}")
    return start, end


def _triage_runner(args):
    """``(cost_of, metric, stop)``: data -> cost, None when the run timed out or failed.

    A spawned target is measured by the ``--metric`` counter; ``auto`` is
    the child's CPU time (wall time if a probe run of *probe* reads 0). An
    in-process .so only by wall time, since its counters would include the
    loader.
    """
    from fuzzer_tool.adapters.process import run_target_file, run_target_stdin

    if _is_shared_object(args.target):
        if args.metric not in ("auto", "wall"):
            raise ValueError(f"--metric {args.metric}: a .so target runs in-process; use wall")
        run, stop = _so_exec(args.target, args.timeout)

        def cost_so(data: bytes) -> float | None:
            t = time.perf_counter()
            rc, err = run(data)
            wall = time.perf_counter() - t
            return None if _probe_failed(rc, err) else wall

        return cost_so, "wall", stop

    perf = None
    if args.metric in ("instructions", "task_clock"):
        from fuzzer_tool.adapters.perf_event import PerfCounters

        perf = PerfCounters([args.metric])
        if not perf.available:
            raise ValueError(f"--metric {args.metric}: perf_event_open is not available")

    env = os.environ.copy()
    tmp_dir = Path(tempfile.mkdtemp(prefix="triage_")) if args.file_mode else None

    def run_once(data: bytes) -> tuple[float | None, dict[str, int]]:
        cpu0 = _child_cpu_us()
        t = time.perf_counter()
        if tmp_dir is not None:
            rc, err, _pid = run_target_file(
                target=args.target,
                data=data,
                timeout=args.timeout,
                tmp_dir=str(tmp_dir),
                target_args=args.target_args or [],
                env=env,
                perf_counters=perf,
            )
        else:
            rc, err, _pid = run_target_stdin(
                target=args.target, data=data, timeout=args.timeout, env=env, perf_counters=perf
            )
        wall = time.perf_counter() - t
        counts = perf.read_and_reset() if perf is not None else {}
        # The spawn reaps its child before returning, so the delta is this run's.
        counts["cpu"] = _child_cpu_us() - cpu0
        if _probe_failed(rc, err):
            return None, counts
        return wall, counts

    def stop() -> None:
        if perf is not None:
            perf.close()
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    metric = args.metric
    if metric == "auto":
        _wall, counts = run_once(args.probe)
        metric = "cpu" if counts.get("cpu", 0) > 0 else "wall"

    def cost_of(data: bytes) -> float | None:
        wall, counts = run_once(data)
        if wall is None:
            return None
        return wall if metric == "wall" else float(counts.get(metric, 0))

    return cost_of, metric, stop


def cmd_triage(args):
    """Classify how a seed's execution cost grows with its size.

    Grows each seed along each shape (``core/growth_fit.py``), measures the
    cost at doubling sizes and prints the log-log slope: ~1 linear, ~2
    quadratic. A size that times out or fails makes that shape unknown.
    """
    import json

    from fuzzer_tool.core.growth_fit import grower, measure_growth

    _validate_target(args.target)
    if args.points < 2 or args.repeat < 1 or args.budget <= 0 or args.max_bytes < 1:
        print(
            "[-] need --points >= 2, --repeat >= 1, --budget > 0, --max-bytes >= 1",
            file=sys.stderr,
        )
        return 1
    shapes = list(dict.fromkeys(args.shape or ["whole", "run"]))
    if args.region is not None and "region" not in shapes:
        shapes.append("region")
    if "region" in shapes and args.region is None:
        print("[-] --shape region needs --region START:END", file=sys.stderr)
        return 1

    paths = [Path(p) for p in args.seeds]
    if not all(_replay_path_ok(p) for p in paths):
        return 1

    def scan_failed(err: OSError) -> None:
        print(f"[!] Cannot list {_printable(str(err))}", file=sys.stderr)

    inputs = [q for p in paths for q in (_replay_inputs(p, scan_failed) if p.is_dir() else (p,))]
    seeds = []
    for path in inputs:
        try:
            seeds.append((path, path.read_bytes()))
        except OSError as e:
            print(f"[!] Cannot read {_printable(str(path))}: {e}", file=sys.stderr)
    seeds = [(p, d) for p, d in seeds if d]
    if not seeds:
        print("[-] No non-empty seeds to triage", file=sys.stderr)
        return 1

    args.probe = seeds[0][1]
    try:
        cost_of, metric, stop = _triage_runner(args)
    except (ValueError, AttributeError, OSError) as e:
        print(f"[-] {e}", file=sys.stderr)
        return 1

    report = []
    try:
        for path, seed in seeds:
            shown = _printable(str(path))
            if not args.json:
                print(f"[*] {shown} ({len(seed)} B), cost = {metric}")
            for shape in shapes:
                g = grower(seed, shape, args.region)
                if g is None:
                    if not args.json:
                        print(f"    {shape:6} nothing to grow")
                    continue
                fit = measure_growth(
                    cost_of,
                    g,
                    points=args.points,
                    repeat=args.repeat,
                    budget_s=args.budget,
                    max_bytes=args.max_bytes,
                )
                report.append(
                    {
                        "seed": str(path),
                        "metric": metric,
                        "shape": fit.shape,
                        "span": [g.start, g.end],
                        "status": fit.status,
                        "slope": fit.slope,
                        "reason": fit.reason,
                        "sizes": list(fit.sizes),
                        "costs": list(fit.costs),
                        "fixed_cost": fit.fixed,
                        "local_slopes": list(fit.local_slopes),
                        "execs": fit.execs,
                    }
                )
                if not args.json:
                    print(f"    {shape:6} {fit.summary()}")
    finally:
        stop()

    if args.json:
        print(json.dumps(report, indent=2))
    return 0


def _rank_saved_meta(saved, corpus, now, seed_key_for):
    """Per-seed meta from saved state; zeroed entry for seeds not in it."""
    seed_meta = {}
    for seed in corpus:
        # Same key scheme as CorpusManager.save_state: content hash,
        # falling back to the legacy seed.hex() key for older states.
        key = seed_key_for(seed)
        if key not in saved:
            legacy = seed.hex()
            if legacy in saved:
                key = legacy
        if key in saved:
            sm = saved[key]
            seed_meta[seed] = {
                "fuzz_count": sm.get("fuzz_count", 0),
                "coverage_edges": sm.get("coverage_edges", 0),
                "added_at": sm.get("added_at", now),
            }
        else:
            seed_meta[seed] = {"fuzz_count": 0, "coverage_edges": 0, "added_at": now}
    return seed_meta


def _rank_preview(seed):
    """Text preview for printable seeds, hex otherwise; '...' when truncated."""
    raw = seed[:32]
    printable = sum(1 for b in raw if 32 <= b < 127)
    text = printable > len(raw) * 0.7
    pstr = raw.decode("ascii", errors="replace") if text else raw.hex()
    if len(seed) > 32:
        pstr += "..."
    return pstr


def _rank_dump(out, scored, n):
    """Write top-n seeds to `out` and to per-seed `out.<i>` files."""
    with open(out, "w") as f:
        for i, (_score, seed) in enumerate(scored[:n]):
            f.write(seed)
            print(f"  wrote seed #{i + 1} ({len(seed)} bytes) -> {out}.{i}")
    # Also write each seed to a separate file
    for i, (_score, seed) in enumerate(scored[:n]):
        seed_path = out.parent / f"{out.name}.{i}"
        seed_path.write_bytes(seed)
    print(f"[*] Dumped top {n} seeds to {out}.{0}..{n - 1}")


def cmd_compact_seeds(args):
    """Move pruned seeds out of seeds.zip into seeds/pruned/."""
    from fuzzer_tool.adapters.seed_zip import compact

    st = compact(args.corpus)
    print(
        f"[*] moved {st.moved} pruned seeds, dropped {st.dropped} members, "
        f"{st.bytes_before} -> {st.bytes_after} bytes"
    )
    return 0


def cmd_rank(args):
    """Rank corpus seeds by interestingness."""
    _validate_target(args.target)
    import math
    import time

    from fuzzer_tool.adapters.filesystem import load_corpus
    from fuzzer_tool.core.edge_tracker import EDGE_TRACKER_SECTION, EdgeTracker
    from fuzzer_tool.core.elf import estimate_map_size
    from fuzzer_tool.core.state_store import StateStore

    corpus_dir = Path(args.corpus)
    if not corpus_dir.is_dir():
        print(f"[-] Corpus not found: {corpus_dir}", file=sys.stderr)
        return 1

    store = StateStore(corpus_dir)
    store.load()

    # add_default=False: the synthetic AAAAAAAA seed is not part of the corpus.
    corpus, seen_hashes, irreplaceable_hashes = load_corpus(corpus_dir, add_default=False)
    if not corpus:
        print("[-] Empty corpus", file=sys.stderr)
        return 1

    map_size = estimate_map_size(args.target)
    et = EdgeTracker(map_size=map_size)
    store.restore(EDGE_TRACKER_SECTION, et)

    # Load seed metadata from state store
    from fuzzer_tool.services.corpus_manager import seed_key as seed_key_for

    seed_meta = {}
    now = time.time()
    state = store.get("corpus")
    if state:
        seed_meta = _rank_saved_meta(state.get("seed_meta", {}), corpus, now, seed_key_for)

    if not seed_meta:
        for seed in corpus:
            seed_meta[seed] = {"fuzz_count": 0, "coverage_edges": 0, "added_at": now}

    def score(seed):
        meta = seed_meta.get(seed, {})
        fuzz_count = max(meta.get("fuzz_count", 0), 1)
        coverage = meta.get("coverage_edges", 0)
        # The tracker's key scheme; sha256 here never matched a tracked seed.
        key = seed_key_for(seed)

        # Edge tracker signals (only if this seed is tracked)
        seed_edges = et.seed_edges.get(key, set())
        edge_count = len(seed_edges)
        rare = sum(1 for e in seed_edges if et._global_edge_hits.get(e, 0) <= 2)
        sub = et.compute_subsumption_weight(key) if seed_edges else 1.0
        prox = et.compute_coverage_proximity(key) if seed_edges else 0.0

        # Composite score:
        #   - coverage_edges (from state.json) is the primary signal:
        #     seeds that discovered more edges are more interesting
        #   - edge tracker signals (rarity, subsumption, proximity) add
        #     granularity when available
        #   - fuzz_count penalizes over-explored seeds
        #   - seed length penalizes very large inputs (harder to mutate)
        w = 1.0 + coverage * 2.0  # primary: edge discovery
        if edge_count > 0:
            w *= (1.0 + rare * 0.5) * sub * (0.5 + prox)
        w /= math.sqrt(fuzz_count)
        # Slight penalty for very large seeds (diminishing returns)
        w *= 1.0 / (1.0 + len(seed) / 4096.0)

        return {
            "score": w,
            "edges": edge_count or coverage,
            "rare": rare,
            "fuzz_count": fuzz_count,
            "coverage": coverage,
            "subsumption": sub,
            "proximity": prox,
            "density": edges_per_bit(edge_count, len(seed)),
        }

    scored = [(score(s), s) for s in corpus]
    sort_by = RankSort(getattr(args, "sort", RankSort.SCORE.value)).value
    scored.sort(key=lambda x: x[0][sort_by], reverse=True)

    n = min(args.top, len(scored))
    n_edges = (
        len(et.cumulative_edges) if hasattr(et.cumulative_edges, "__len__") else et.cumulative_edges
    )
    print(f"[*] Corpus: {len(corpus)} seeds, {len(et.seed_edges)} tracked, {n_edges} edges\n")
    print(
        f"{'#':>4}  {'Score':>7}  {'Edges':>5}  {'Rare':>4}  {'Fuzz':>5}  "
        f"{'Sub':>5}  {'Prox':>5}  {'E/bit':>7}  {'Hash':>16}  Preview"
    )
    print("-" * 104)

    for i, (s, seed) in enumerate(scored[:n]):
        h = seed_key_for(seed)
        pstr = _rank_preview(seed)
        print(
            f"{i + 1:>4}  {s['score']:>7.2f}  {s['edges']:>5}  {s['rare']:>4}  "
            f"{s['fuzz_count']:>5}  {s['subsumption']:>5.2f}  "
            f"{s['proximity']:>5.2f}  {s['density']:>7.4f}  {h}  {pstr}"
        )

    if args.dump:
        _rank_dump(Path(args.dump), scored, n)

    return 0


def cmd_ppmd(args):
    """Analyze corpus compressibility with PPMD and generate distribution graph."""
    import math
    from pathlib import Path

    from fuzzer_tool.adapters.filesystem import load_corpus
    from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

    corpus_dir = Path(args.corpus)
    if not corpus_dir.exists():
        print(f"Error: corpus directory {corpus_dir} not found")
        return 1

    # add_default=False: the synthetic AAAAAAAA seed is not part of the corpus.
    corpus, _, _ = load_corpus(corpus_dir, add_default=False)

    if not corpus:
        print(f"No seeds found in {corpus_dir}")
        return 1

    print(f"Corpus: {corpus_dir} ({len(corpus)} seeds)")
    cc = CorpusCompressor()

    # Compute ratios
    ratios = []
    sizes = []
    for seed in corpus:
        ratio = cc.compute_seed_ratio(seed)
        ratios.append(ratio)
        sizes.append(len(seed))

    ratios.sort()
    n = len(ratios)
    mean_r = sum(ratios) / n
    var_r = sum((r - mean_r) ** 2 for r in ratios) / n
    std_r = math.sqrt(var_r)

    print("\n--- PPMD Compression Statistics ---")
    print(f"  Seeds:           {n}")
    print(f"  Mean ratio:      {mean_r:.4f}")
    print(f"  Std deviation:   {std_r:.4f}")
    print(f"  Median ratio:    {ratios[n // 2]:.4f}")
    print(f"  Min ratio:       {ratios[0]:.4f} (most compressible)")
    print(f"  Max ratio:       {ratios[-1]:.4f} (most novel)")
    print(f"  Total raw:       {sum(sizes):,} bytes")
    print(
        f"  Total compressed:{sum(int(s * r) for s, r in zip(sizes, ratios, strict=False)):,} bytes"
    )
    print(
        f"  Corpus ratio:    {sum(int(s * r) for s, r in zip(sizes, ratios, strict=False)) / sum(sizes):.4f}"
    )

    # Top N most/least novel
    scored = list(enumerate(ratios))
    scored.sort(key=lambda x: x[1])
    top = min(args.top, n)
    print(f"\n  Top {top} most novel (highest ratio):")
    for i in range(max(0, n - top), n):
        idx, r = scored[i]
        print(f"    [{idx:4d}] ratio={r:.4f}  size={sizes[idx]}B")

    print(f"\n  Top {top} most redundant (lowest ratio):")
    for i in range(top):
        idx, r = scored[i]
        print(f"    [{idx:4d}] ratio={r:.4f}  size={sizes[idx]}B")

    # Generate graph
    if args.graph:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np

            fig, ax = plt.subplots(figsize=(10, 6))

            # Histogram of PPMD ratios
            ax.hist(
                ratios,
                bins=min(50, max(10, n // 5)),
                alpha=0.7,
                color="#2196F3",
                edgecolor="white",
                label="PPMD ratios",
            )

            # Normal distribution curve
            x = np.linspace(max(0, mean_r - 3 * std_r), min(1, mean_r + 3 * std_r), 200)
            if std_r > 0:
                y = np.exp(-0.5 * ((x - mean_r) / std_r) ** 2) / (std_r * math.sqrt(2 * math.pi))
                y_scaled = y * n * (ratios[-1] - ratios[0]) / min(50, max(10, n // 5))
                ax.plot(
                    x, y_scaled, "r-", linewidth=2, label=f"Normal (μ={mean_r:.3f}, σ={std_r:.3f})"
                )

            ax.set_xlabel("PPMD Compression Ratio", fontsize=12)
            ax.set_ylabel("Count", fontsize=12)
            ax.set_title(f"Corpus PPMD Compression Distribution ({n} seeds)", fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Add stats annotation
            stats_text = (
                f"Mean: {mean_r:.4f}\n"
                f"Std:  {std_r:.4f}\n"
                f"Min:  {ratios[0]:.4f}\n"
                f"Max:  {ratios[-1]:.4f}\n"
                f"Median: {ratios[n // 2]:.4f}"
            )
            ax.text(
                0.98,
                0.95,
                stats_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

            plt.tight_layout()
            plt.savefig(args.graph, dpi=150)
            print(f"\n  Graph saved to: {args.graph}")
        except ImportError:
            print("\n  Warning: matplotlib not installed, skipping graph generation")
        except Exception as e:
            print(f"\n  Error generating graph: {e}")

    return 0


def cmd_estimate(args):
    """Estimate executions to first crash."""
    from fuzzer_tool.core.analyzers.analyzer_crash_eta import (
        estimate_execs_to_first_crash,
        estimate_risky_density,
    )
    from fuzzer_tool.core.target_profiler import TargetProfiler
    from fuzzer_tool.services.fuzzer import Fuzzer

    print(f"Target: {args.target}")
    print(f"Corpus: {args.corpus}")
    print(f"Calibration: {args.calibrate} execs\n")

    # Static analysis
    print("Running static analysis...")
    profiler = TargetProfiler(args.target)
    profile = profiler.profile()
    rho = estimate_risky_density(profile)
    print(f"  Risky density (ρ): {rho:.4f}")
    print(f"  Functions analyzed: {len(profile.functions)}")
    print(f"  Error-related strings: {len(profile.rodata_strings)}\n")

    # Calibration pass
    print(f"Running calibration ({args.calibrate} execs)...")
    fuzzer = Fuzzer(
        target=args.target,
        corpus_dir=args.corpus,
        crashes_dir=args.corpus + "/crashes",
        timeout=5,
        calibrate=args.calibrate,
        cmplog=True,
        cmplog_fifo_sink=True,
    )
    fuzzer._run_calibration(args.calibrate)

    # Get stats
    gt = fuzzer._edge_tracker.good_turing_estimate()
    dr = fuzzer.discovery_rate()
    print(f"  Edges discovered: {gt['n']}")
    print(f"  Estimated total: {gt['n'] + gt['estimated_undiscovered']}")
    print(f"  Discovery rate: {dr:.1f} edges/1k execs")
    print(f"  GT confidence: {gt['confidence']}\n")

    # Estimate
    eta = estimate_execs_to_first_crash(profile, gt, dr, args.calibrate)
    print("=== Crash ETA Estimate ===")
    print(f"  Point estimate: {eta.point_est:,} execs")
    print(f"  Range: {eta.low:,} - {eta.high:,} execs")
    print(f"  Confidence: {eta.confidence}")
    print(f"  Reasoning: {eta.reasoning}")


def _probe_so_function_sw(target: str) -> str:
    """Probe a shared object for the best fuzz entry point (sweep)."""
    import subprocess as _sp

    try:
        r = _sp.run(["nm", "-D", target], capture_output=True, text=True, timeout=5)
        syms = r.stdout
    except OSError:
        syms = ""
    if "LLVMFuzzerTestOneInput" in syms:
        return "LLVMFuzzerTestOneInput"
    for line in syms.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1].startswith("fuzz_"):
            return parts[-1]
    return "LLVMFuzzerTestOneInput"


def _run_so_target(so_path: str, data: bytes, timeout: float) -> tuple[int, str, int]:
    """Execute a .so fuzz target in a subprocess via ctypes.

    Spawns a Python subprocess that loads the .so, calls the fuzz function,
    and exits with the return code. The subprocess provides crash isolation
    — target SIGSEGV/SIGABRT kills only the child, not the fuzzer.

    Returns (returncode, stderr, child_pid).
    """
    import subprocess as _sp
    import sys as _sys

    func_name = _probe_so_function_sw(so_path)

    _script = (
        "import ctypes,sys;"
        "d=sys.stdin.buffer.read();"
        "lib=ctypes.CDLL(sys.argv[1]);"
        "fn=getattr(lib,sys.argv[2]);"
        "fn.restype=ctypes.c_int;"
        "fn.argtypes=[ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t];"
        "buf=(ctypes.c_uint8*len(d))(*d);"
        "rc=fn(buf,len(buf));"
        "sys.exit(max(0,min(rc,125)))"
    )
    try:
        proc = _sp.Popen(
            [_sys.executable, "-c", _script, so_path, func_name],
            stdin=_sp.PIPE,
            stdout=_sp.DEVNULL,
            stderr=_sp.PIPE,
        )
        _stdout, stderr_b = proc.communicate(input=data, timeout=timeout)
        rc = proc.returncode or 0
        return rc, stderr_b.decode(errors="replace"), proc.pid
    except _sp.TimeoutExpired:
        proc.kill()
        proc.wait()
        return -1, "timeout", proc.pid
    except Exception as e:
        return -2, str(e), 0


def _sweep_exec(args, seed, target_is_so):
    """Run one seed via .so ctypes, file, or stdin mode; returns (rc, stderr)."""
    from fuzzer_tool.adapters.process import run_target_file, run_target_stdin

    if target_is_so:
        returncode, stderr, _ = _run_so_target(args.target, seed, timeout=args.timeout)
        return returncode, stderr

    if not args.file_mode:
        returncode, stderr, _ = run_target_stdin(
            target=args.target,
            data=seed,
            timeout=args.timeout,
            env=os.environ.copy(),
        )
        return returncode, stderr

    tmp_dir = Path("/tmp") / f"sweep_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        returncode, stderr, _ = run_target_file(
            target=args.target,
            data=seed,
            timeout=args.timeout,
            tmp_dir=str(tmp_dir),
            target_args=args.target_args or [],
            env=os.environ.copy(),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return returncode, stderr


# Crash markers in stderr for targets without a sanitizer report.
_SWEEP_CRASH_MARKERS = ("SIGSEGV", "SIGABRT", "Segmentation fault", "Aborted")


def _sweep_is_crash(report, returncode, stderr) -> bool:
    """Crash = valid sanitizer report, crash signal, negative rc, or stderr marker."""
    from fuzzer_tool.adapters.process import SIGNAL_CRASH_CODES

    if report and report.is_valid():
        return True
    if abs(returncode) in SIGNAL_CRASH_CODES or returncode < 0:
        return True
    return any(sig in stderr for sig in _SWEEP_CRASH_MARKERS)


def _sweep_crash_name(h: str, sig: str) -> str:
    """Crash filename; *sig* is target output (UBSAN ``@../a.c:3:5``), so flatten it."""
    from fuzzer_tool.adapters.filesystem import safe_component

    return f"crash_{h[:12]}_{safe_component(sig)}"


def cmd_registry(args) -> int:
    """List/query ops, analyzers or schedulers; exit 1 when nothing matches."""
    kind = RegistryKind(args.kind)
    if args.categories:
        for cat, n in categories(kind).items():
            print(f"{cat}\t{n}")
        return 0

    hits = query(kind, args.pattern, args.category)
    if not hits:
        print(f"no {kind.value} match", file=sys.stderr)
        return 1

    # Aligned columns: name, category[, key=value details].
    width = max(len(e.name) for e in hits)
    for e in hits:
        line = f"{e.name:<{width}}  {e.category}"
        if args.verbose and e.details:
            line += "  " + " ".join(f"{k}={v}" for k, v in e.details)
        print(line)
    return 0


def cmd_sweep(args):
    """Linearly scan corpus seeds for missed crashes.

    Loads every seed from the corpus, runs it against the target without
    mutations, scheduler, coverage tracking, or minification. Discovers
    seeds that happen to crash the target — inputs added to the corpus
    during fuzzing that triggered no coverage event but still crash.
    """
    _validate_target(args.target)

    # Detect .so target and switch to in-process ctypes execution
    target_is_so = args.target.lower().endswith((".so", ".dylib", ".dll"))

    corpus_dir = Path(args.corpus)
    if not corpus_dir.is_dir():
        print(f"[-] Corpus dir not found: {args.corpus}", file=sys.stderr)
        return 1

    from fuzzer_tool.adapters.filesystem import hash_data, load_corpus

    seeds, _, _ = load_corpus(corpus_dir, add_default=False)
    if not seeds:
        print("[-] No seeds found in corpus")
        return 0

    # Optionally limit the number of seeds to sweep
    max_seeds = getattr(args, "max_seeds", 0)
    if max_seeds > 0 and len(seeds) > max_seeds:
        seeds = seeds[:max_seeds]

    crashes_dir = Path(args.crashes) if args.crashes else corpus_dir / "crashes"
    crashes_dir.mkdir(parents=True, exist_ok=True)

    import time as _time

    from fuzzer_tool.core.sanitizer import SanitizerReport

    found = 0
    total = len(seeds)
    seeds.sort(key=lambda s: hash_data(s))
    _sweep_start = _time.monotonic()

    for i, seed in enumerate(seeds):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"\r[*] Sweeping seed {i + 1}/{total}...", end="", file=sys.stderr)
            sys.stderr.flush()

        try:
            returncode, stderr = _sweep_exec(args, seed, target_is_so)
        except Exception as e:
            print(f"\n  [!] Error on seed {i + 1}/{total}: {e}", file=sys.stderr)
            continue

        # Check for crash
        report = SanitizerReport.parse(stderr)
        if not _sweep_is_crash(report, returncode, stderr):
            continue

        found += 1
        h = hash_data(seed)
        sig = report.signature if report and report.is_valid() else f"signal{abs(returncode)}"
        crash_name = _sweep_crash_name(h, sig)
        crash_path = crashes_dir / crash_name
        if not crash_path.exists():
            crash_path.write_bytes(seed)
        print(f"\n  [+] Crash: rc={returncode}, hash={h[:12]} -> {crash_name}")

    _elapsed = _time.monotonic() - _sweep_start
    _eps = total / _elapsed if _elapsed > 0 else 0
    print(
        f"\n[*] Sweep complete: {total} seeds processed, {found} crashes found ({_eps:.0f} seeds/s)"
    )
    return 0


# store_true / BooleanOptionalAction dests that represent an opt-in feature,
# strategy, or diagnostic (i.e. "off by default, flipping it on only adds
# behavior"). --hail-mary force-enables every one of these that the user
# didn't already touch on the command line. Deliberately excluded: the
# "--no-*" opt-outs (forkserver, deterministic, shm, cfg-cache, adaptive-havoc,
# kill-children, dedup-execs, save-state, perf-novelty) since those are
# already on by default and this flag is additive, not destructive;
# --resume, since forcing it on would fail outright with no prior state;
# --refresh-profile and --profile-hotpath, since hail-mary is already slow
# and adding full profiling/cProfile overhead per iteration makes it
# untrackable rather than exploratory.
# Also excluded (not strategy gates): --debug (verbose noise), --edge-hist
# (display only),
# --arm-mutate/--x86-mutate (require cross-arch toolchain),
# --enable-regex-bomb-mutations (experimental),
# --send-mail-require-tls / --send-mail-test (email config).
# poisson_disk_admission was added by PR: poisson-disk admission gate.
# --no-cmplog is a store_true opt-OUT (dest no_cmplog), deliberately not in
# _HAIL_MARY_FLAGS: --hail-mary must not switch cmplog off.
# --lightweight is excluded too: it is the inverse preset and rejects --hail-mary.
# cmplog_fifo_sink was changed to --no-cmplog-fifo-sink (opt-out,
# default=True) in the same commit; added to _HAIL_MARY_FLAGS so the
# FIFO drain is force-enabled alongside the rest of the strategy set.
#
# mc_cycle_detect (--mc-cycle-detect) is intentionally excluded (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): it is a
# diagnostic on top of the MC scheduler, not a fuzzing strategy, and it
# recomputes the operator-transition stationary distribution on every
# stats tick when enabled -- real overhead that --hail-mary (already the
# heaviest preset) shouldn't add silently on everyone's behalf.
#
# pos_saliency (--pos-saliency) is now in _HAIL_MARY_FLAGS: it is a
# NEUZZ-style learned position arm (core/schedulers/pos_saliency.py) that
# refits a small numpy net on the corpus. It is still opt-in (not implied by
# --position-arena) and still unmeasured on a real target; the exclusion was
# lifted when the handover's #1/#3 wiring completed and the bench arm
# pos-arena-saliency was added, so a --hail-mary run now exercises it.
#
# pos_harmonic (--pos-harmonic) is in _HAIL_MARY_FLAGS too: a Fourier-density
# position arm over record phase (core/schedulers/pos_harmonic.py). Still
# opt-in (not implied by --position-arena) and unmeasured; it is fielded under
# --hail-mary because that preset trades throughput for edge novelty, and the
# arm declines (uniform fallback) on seeds with no detected record stride.
# Bench arm: pos-arena-harmonic.
#
# pos_kadane (--pos-kadane) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): the Kadane
# window arm has only a synthetic check, no paired run on a real target.
#
# pos_emeans (--pos-emeans) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): the e-means
# codebook arm has only a synthetic check, no paired run on a real target.
#
# pos_cpa (--pos-cpa) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): the byte->edge
# CPA arm has only synthetic planted-byte checks, no paired run on a real target.
#
# pos_pca (--pos-pca) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): the PCA group arm
# has only a synthetic planted-group check, no paired run on a real target.
#
# gittins (--gittins) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): a seed arm that
# reads the --bayesian posteriors and ranks them by Gittins index instead of a
# Thompson draw (core/gittins.py). Only synthetic checks so far; the gate is a
# real-campaign (alpha, beta) dump (docs/handover/handover_bandit_stopping_search_2026-09-02.md §2).
#
# trim_new_coverage (--trim-new-coverage) is excluded: an exec cost (up to 512
# execs per admission, ~98% of an FFmpeg run), not a search strategy.
#
# pos_learn (--pos-learn) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): LearnAFL's path
# mask has unit tests only. Bench arm: pos-arena-learn.
#
# pos_hotspot (--pos-hotspot) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): the soksolv
# hotspot arm has unit tests only.
#
# swarm (--swarm) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): per-round null on
# ffmpeg 9.1, seed mode LEAN+ underpowered (ledger #179).
#
# validity_energy (--validity-energy) is excluded as unmeasured (see
# tests/test_regression_hail_mary_gates.py::_EXCLUDED_OPT_IN): no A/B; needs
# --weizz-tags.
#
# joint_liveness (--joint-liveness) is excluded: it only has an effect together
# with --region-profile (the dead-region down-weight is the thing it revokes)
# and it is unmeasured -- the falsifier in docs/TODO.md (no dead->live flips on
# a real target) has not been run, so --hail-mary should not field it yet.
#
# seed_branch_scheduler (--seed-branch-scheduler) is excluded as unmeasured: unit
# tests only, no paired run (docs/AB_PENDING.md).
#
# prove_dead (--prove-dead) is excluded as unmeasured: unit tests only, no paired
# run (docs/AB_PENDING.md); inert without --target-functions.
#
# waypoints (--waypoints) is excluded as unmeasured: unit tests only, no paired run
# (docs/AB_PENDING.md); inert without --target-functions.
#
# cut_damage (--cut-damage) is excluded as unmeasured: unit tests only, no paired
# run (docs/AB_PENDING.md); inert without --seed-branch-scheduler.
#
# seed_gram_scheduler (--seed-gram-scheduler) is excluded as unmeasured: unit tests
# only, no paired run (docs/AB_PENDING.md).
#
# seed_lottery_scheduler (--seed-lottery-scheduler) is excluded as unmeasured: unit
# tests only, no paired run (docs/AB_PENDING.md). Its currency and transfer
# options are not boolean gates and take no part in the tuple.
#
# op_hrrn, op_qlearn, op_tabu, op_hill_climb, op_pair_cover (--op-hrrn ...) are excluded as
# unmeasured: unit tests only, no paired run (docs/AB_PENDING.md).
#
# seed_fess_scheduler (--seed-fess-scheduler), fess_inherit (--fess-inherit)
# and fess_cell_novelty (--fess-cell-novelty) are excluded as unmeasured: unit
# tests only, no paired run (docs/AB_PENDING.md). The last two are also inert
# without the FESS arm.
#
# respawn_backoff (--respawn-backoff) is excluded as unmeasured: unit tests
# only, no paired run (docs/AB_PENDING.md). A runtime guard, not a strategy.
#
# density_weight (--density-weight), prune_density (--prune-density) and
# trim_sparse (--trim-sparse) are excluded as unmeasured: unit tests only, no
# paired run (docs/AB_PENDING.md).
#
# bloat_reward (--bloat-reward) is excluded as unmeasured: unit tests only, no
# paired run (docs/AB_PENDING.md).
#
# corpus_tokens (--corpus-tokens) is excluded as unmeasured: unit tests only,
# no paired run.
#
# advisors (--advisors) is excluded as unmeasured: unit tests only, no paired
# run (docs/AB_PENDING.md).
#
# plateau_groups (--plateau-groups) is excluded as unmeasured: unit tests only,
# no paired run (docs/AB_PENDING.md). Inert without --seed-lottery-scheduler and
# a --seed-lottery-currency other than off.
#
# elo_stale_bench (--elo-stale-bench) is excluded as unmeasured: unit tests
# only, no paired run (docs/AB_PENDING.md).
#
# seed_stride_cost (--seed-stride-cost) and inverse_lottery_select
# (--inverse-lottery-select) are excluded as unmeasured: unit tests only, no
# paired run (docs/AB_PENDING.md). The first is also inert without the stride arm.
#
# byte_interaction (--byte-interaction) is excluded as unmeasured: only the
# synthetic AND/XOR checks in tests/test_byte_interaction.py, no paired run.
#
# field_hmm (--field-hmm) is excluded as unmeasured: unit tests only, no
# paired run (docs/AB_PENDING.md).
#
# lineage_exhaust (--lineage-exhaust) is excluded as unmeasured: unit tests
# only, no paired run (docs/AB_PENDING.md).
#
# rand_floyd_sample (--rand-floyd-sample) is excluded for a different
# reason: it is not a strategy at all, it is a second implementation of
# RandPool.sample for k>=3. It explores nothing --hail-mary is not already
# exploring, and switching it on moves the draw stream, so a --hail-mary
# run would stop being comparable to any other run of the same seed for no
# behavioural gain.
#
# shm_write_guard (--shm-write-guard) is excluded: a hardening knob, not a
# strategy, and its mprotect mode costs two syscalls per edge. It is a
# choices dest, so the True-flip loop never sees it; documented so it stays
# out if it ever grows a boolean form.
#
# te_correction (--te-correction) is excluded: an estimator choice for
# --transfer-entropy, not a strategy; analytic is the cheaper, more biased one.
#
# job_scheduler (--job-scheduler) is excluded because it changes
# maintenance-tick *cadence* (crash/sanitizer replays and gc.collect move
# from an i % 500 gate to the stats-interval cadence memory pruning
# already had -- see services/maintenance.py's module docstring), not a
# fuzzing strategy. --hail-mary means "try every plausible strategy", not
# "also change the timing of unrelated bookkeeping for everyone using it".
#
# gate_bonus (--gate-bonus) is excluded for two independent reasons, each
# sufficient on its own: (1) it is conditionally inert -- the discount only
# affects anything when directed mode is also active (--target-functions
# set), and --hail-mary does not set target functions, so force-enabling it
# would silently do nothing for a typical run, the same dependency already
# noted for --canary-scheduler/--elo; (2) it is explicitly unvalidated --
# see docs/handover/handover_dominator_gate_2026-09-15.md, "not yet
# A/B-measured against a real target" -- same rationale as excluding
# temperature_control. It is also a float dest (type=float, default 0.0),
# not store_true/BooleanOptionalAction, so today it is structurally outside
# what _HAIL_MARY_FLAGS's generic True-flip loop and
# tests/test_regression_hail_mary_gates.py's scanner even consider; this
# comment exists so the exclusion is a documented decision rather than an
# accident of argparse type that silently breaks if gate_bonus ever grows a
# boolean on/off form.
#
# distance_metric (--distance-metric) is excluded: a choice dest, inert
# without --target-functions, and unmeasured (gate_bonus's reasons 1 and 2).
#
# lst_revisit (--lst-revisit) is excluded: a float dest like gate_bonus,
# and unmeasured -- P3-3 step 6 still owes its replicated A/B.
#
# zip_seed_corpus (--zip-seed-corpus) is excluded: a storage layout, not a
# strategy. Force-enabling it would move the user's corpus writes into
# seeds.zip (a later run without the flag still reads it, but writes files).
#
# delta_corpus (--delta-corpus) is excluded for the same reason: a storage
# layout (children as delta records), not a strategy.
#
# mds_select (--mds-select) is excluded for the same reason as gate_bonus's
# second point: it is explicitly unvalidated. It swaps
# auto_minimize_corpus's top-K-by-score selection for a weighted Maximum
# Disjoint Set local search over Jaccard-signature space
# (core/mds_local_search.py); the score->radius mapping and the c/max_rounds
# search bounds are untuned defaults, not benchmarked against the plain
# top-K path it replaces. --hail-mary means "every plausible strategy", not
# "every strategy whose selection-quality tradeoff is still a guess".
#
# fpl, op_span_reverse and op_span_relocate were missing from the tuple
# below while every other scheduler (exp3 .. cusum_ucb, c2ucb) and every
# other operator gate (wfc, weizz_tags, formatfuzzer) was in it -- three
# omissions of the kind this list exists to prevent, caught by
# tests/test_regression_hail_mary_gates.py.
#
# one_fifth (--one-fifth) is excluded: it scales -M, which --slopt (in this
# tuple) replaces, so under --hail-mary it would be a silent no-op.
#
# continue_until_crash and file_mode (-F) are excluded: a stop condition and
# an input-delivery switch, not strategies. The first ended a --max-execs 1200
# run at its first crash (473 execs); -F passes the input as argv[1], so a
# stdin-only target never saw a mutant.
#
# shared_virgin (--shared-virgin) is excluded: a coverage-accounting mode that
# only means anything with --targets, not a strategy; under --hail-mary it
# would silently change what every other strategy is rewarded for.
#
# touched_scan (--touched-scan) is excluded: a coverage-read implementation,
# not a strategy, and measured slower at 8192-entry maps.
#
# touched_atomic (--touched-atomic / --no-touched-atomic) is excluded: a shim
# build knob, not a strategy; plain OR is unsafe for threaded targets.
#
# alloc_sizes (--alloc-sizes) is excluded: it adds edges, so --hail-mary
# would stop being comparable to any other run.
#
# ctx_sensitive (--ctx-sensitive / --no-ctx-sensitive) is excluded: it changes
# every edge id, so --hail-mary would stop being comparable to any other run.
#
# abort_is_crash (--abort-is-crash) is excluded: it redefines what a crash
# is (assertions), not a strategy.
#
# novel_crash_reward (--novel-crash-reward) is excluded until its A/B lands.
#
# impossible_prune (--impossible-prune) is excluded until its A/B lands: it
# drops redqueen patches on a heuristic (pins need not dominate).
#
# crash_explore (--crash-explore) is excluded: a mode switch (AFL -C), not a
# strategy. It zeroes has_new_coverage on every non-crashing round, so under
# --hail-mary nothing was admitted and the EdgeTracker froze.
#
# admit_all (--admit-all) is excluded: needs --tcp-mode direct, rejected otherwise.
#
# rq_sbox (--rq-sbox) is excluded until its A/B lands: +18% redqueen call cost
# for a compare shape (S[x] == c) not yet seen in a real target.
#
_HAIL_MARY_FLAGS = (
    "isolate_crash_fields",
    "crash_symbolize",
    "rop_gadgets",
    "glibc_heap_severity",
    "deep_coverage",
    "ptrace",
    "adaptive_timeout",
    "markov",
    "markov_gen",
    "markov_blend",
    "mc_bandit",
    # Minimax Phases 3-5: op_minimax drives mc_bandit above; minimax_select
    # acts in the hail-mary minimize cycle.
    "op_minimax",
    "wall_order",
    "minimax_select",
    "mc_cem",
    "mopt",
    "cma_es",
    "replicator",
    "shapley",
    "bayesian",
    "mi_guided",
    "renyi_weight",
    "transfer_entropy",
    "occupation",
    "causal_sector",
    "lineage",
    "lineage_backtrack",
    "exp3",
    "exp4",
    "slopt",
    "eps_greedy",
    "hierarchical_bandit",
    "gp_ucb",
    "bo_gp_ucb",
    "ducb",
    "kl_ducb",
    "swucb",
    "kl_swucb",
    "cucb",
    "cusum_ucb",
    "ducb_auto",
    "ms_ucb",
    "scale_ucb",
    "fewa",
    "fpl",
    "corral",
    "tsallis",
    "kalman_ts",
    "gamma_poisson",
    "ids",
    "phe",
    "exp3_ix",
    "regret_matching",
    "automaton",
    "ant_colony",
    "gradient",
    "reactive",
    "whittle",
    "successive_elim",
    "las_vegas",
    "canary_scheduler",
    "seed_canary_scheduler",
    "seed_round_robin_scheduler",
    "seed_uniform_scheduler",
    "seed_diverse_scheduler",
    "seed_drr_scheduler",
    "cuckoo_seed_filter",
    "mutant_dedup",
    "swap_walk",
    "seed_mlfq_scheduler",
    "seed_stride_scheduler",
    "seed_eevdf_scheduler",
    "seed_bfq_scheduler",
    "seed_sfq_scheduler",
    "seed_codel_scheduler",
    "seed_aimd_scheduler",
    "seed_p2c_scheduler",
    "seed_consolidated_scheduler",
    "softmax",
    "topk",
    "consolidated_v1",
    "consolidated_v2",
    "moss",
    "bayes_ucb",
    "contextual",
    "c2ucb",
    "invasion",
    "garch",
    "continuum",
    "overlap_density",
    "poisson_disk_admission",
    "secretary",
    "sensitivity",
    "region_profile",
    "ga",
    "round_robin",
    "op_uniform",
    "op_pair_cover",
    "qea",
    "mcts",
    "alphabeta",
    "fluctuation_theorems",
    "wfc",
    "path_negation",
    "enable_smt_z3",
    "qea_correlation",
    "qea_cooling",
    "boltzmann",
    "tang",
    "kruskal_count",
    "entropy_kl",
    "entropy_zscore",
    "entropy_deviation",
    "entropy_gradient",
    "entropy_loo",
    "entropic_seed",
    "good_turing_seed",
    "pool_drift",
    "dict_thompson",
    "seed_residual",
    "edge_clusters",
    "op_katz",
    "op_kuramoto",
    "op_tang",
    "op_kruskal_count",
    "op_firefly",
    "op_credit",
    "op_tpe",
    "op_strata",
    "op_stride",
    "op_p2c",
    "op_good_turing",
    "op_genetic",
    "strata",
    "pll",
    "recurrence",
    "confirm_novelty",
    "priming_check",
    "antifuzz_evade",
    "ecofuzz",
    "metropolis",
    "auto_timeout",
    "bootstrap",
    "learn_format",
    "corpus_ppmd",
    "corpus_quasiperiodicity",
    "persistent",
    "inprocess",
    "inprocess_direct",
    "save_smaller",
    "honggfuzz",
    "hw_perf",
    "ijon",
    "stack_depth_max",
    "c11",
    "intel_pt",
    "lbr",
    "colorize",
    "i2s_fixpoint",
    "affine_mod",
    "derived_cmp",
    "fox_newton",
    "weizz_tags",
    "formatfuzzer",
    "op_span_reverse",
    "op_span_relocate",
    "op_append",
    "op_line_code",
    "op_crc_forge",
    "rq_xor_key",
    "rq_add_key",
    "rq_lfsr_key",
    "rq_xor_guess",
    "checksum_sites",
    "merkle_sites",
    "grimoire",
    "op_afl_det",
    "grammar_boltzmann",
    "cmplog_fifo_sink",
    "reseed_on_stall",
    "fractal_diversity",
    "burn_front",
    "pos_canary",
    "pos_round_robin",
    "pos_uniform",
    "pos_fibonacci",
    "pos_kl_ducb",
    "pos_fractal",
    "pos_cmplog",
    "pos_lineage",
    "pos_context",
    "pos_levy",
    "pos_boundary",
    "pos_effector",
    "pos_token",
    "pos_chunk",
    "pos_changed",
    "pos_rare_mask",
    "pos_centroid",
    "pos_finch",
    "pos_consolidated",
    "pos_good_turing",
    "pos_saliency",
    "pos_harmonic",
    "position_arena",
    "target_arena",
)


def _positive_ms_arg(value: str) -> int:
    """argparse type: a whole number of milliseconds, at least 1."""
    try:
        ms = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number of ms: {value!r}") from None
    if ms < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 ms, got {ms}")
    return ms


def _non_negative_int_arg(value: str) -> int:
    """argparse type: a whole number, at least 0."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def _positive_int_arg(value: str) -> int:
    """argparse type: a whole number, at least 1."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


# Highest TCP port number (RFC 793: 16-bit field).
TCP_PORT_MAX = 65535


def _tcp_port_arg(value: str) -> int:
    """argparse type: a TCP port in 1..65535."""
    n = _positive_int_arg(value)
    if n > TCP_PORT_MAX:
        raise argparse.ArgumentTypeError(f"must be 1..{TCP_PORT_MAX}, got {n}")
    return n


# Upper bound of a percentage argument.
PERCENT_MAX = 100


def _percent_arg(value: str) -> int:
    """argparse type: a whole percent in 0..100."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if not 0 <= n <= PERCENT_MAX:
        raise argparse.ArgumentTypeError(f"must be 0..{PERCENT_MAX}, got {n}")
    return n


def _positive_float_arg(value: str) -> float:
    """argparse type: a finite number above 0."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not (math.isfinite(x) and x > 0):
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return x


def _pos_arena_arms_arg(value: str) -> tuple[str, ...]:
    """argparse ``type=`` for --pos-arena-arms; a bad name is a usage error."""
    try:
        return parse_arena_arms(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _pos_mutable_arg(value: str) -> str:
    """argparse ``type=`` for --pos-mutable; a bad spec is a usage error."""
    try:
        parse_regions(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


def _rhx_round(value: str) -> int:
    """argparse ``type=`` for --rhx-round; out of range is a usage error."""
    from fuzzer_tool.core.mutations.reverse_hash import DIRECT_WORDS  # noqa: PLC0415

    idx = int(value)
    if not 0 <= idx < DIRECT_WORDS:
        raise argparse.ArgumentTypeError(f"round must be in 0..{DIRECT_WORDS - 1}")
    return idx


def _rhx_target_word(value: str) -> int:
    """argparse ``type=`` for --rhx-target-word; hex or decimal, masked to 32 bits."""
    word = int(value, 0)
    if not 0 <= word <= 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("target word must fit in 32 bits")
    return word


def _sha1_bits(value: str) -> int:
    """argparse ``type=`` for --sha1-collide-bits; out of range is a usage error."""
    from fuzzer_tool.core.mutations.sha1_collide import MAX_BITS  # noqa: PLC0415

    bits = int(value)
    if not 1 <= bits <= MAX_BITS:
        raise argparse.ArgumentTypeError(f"bits must be in 1..{MAX_BITS}")
    return bits


def _poly1305_key(value: str) -> bytes:
    """argparse ``type=`` for --poly1305-key; a bad key is a usage error."""
    from fuzzer_tool.core.mutations.poly1305_fix import parse_key  # noqa: PLC0415

    try:
        return parse_key(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _rs_poly(value: str) -> int:
    """argparse ``type=`` for --rs-poly; a bad polynomial is a usage error."""
    from fuzzer_tool.core.mutations.rs_fix import parse_poly  # noqa: PLC0415

    try:
        return parse_poly(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _ldpc_alist(value: str):
    """argparse ``type=`` for --ldpc-alist: load and validate the parity-check matrix."""
    from fuzzer_tool.core.mutations.ldpc_fix import check_params, load_alist  # noqa: PLC0415

    try:
        code = load_alist(value)
        check_params(code)
    except (OSError, ValueError) as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return code


def _turbo_qpp(value: str) -> tuple[int, int]:
    """argparse ``type=`` for --turbo-qpp."""
    from fuzzer_tool.core.mutations.turbo_fix import parse_qpp  # noqa: PLC0415

    try:
        return parse_qpp(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _apply_hail_mary(args: argparse.Namespace, fuzz_parser: argparse.ArgumentParser) -> None:
    """Force-enable every opt-in fuzzing flag left at its default value."""
    for dest in _HAIL_MARY_FLAGS:
        if getattr(args, dest, None) == fuzz_parser.get_default(dest):
            setattr(args, dest, True)

    # --elo takes a value ('all' turns on every meta/seed/mutation scheduler
    # it arbitrates between), not a plain bool -- special-case it.
    if args.elo == fuzz_parser.get_default("elo"):
        args.elo = "all"

    # --anneal-budget stays 0: --elo all forces --metropolis, and a budget arms
    # it. Near T=1 it admitted ~37% of non-improving mutants (120 of 140
    # corpus writes in 1.5k execs); fuzzgoat, 6 paired seeds: median 78 edges
    # with 10000, 134.5 without. Boltzmann still runs, at fixed T=1.

    # --dirichlet-alpha takes a value, not a bool -- special-case it like --elo.
    if args.dirichlet_alpha == fuzz_parser.get_default("dirichlet_alpha"):
        args.dirichlet_alpha = AlphaMode.LEARNED.value

    # --splice-donor takes a value, not a bool -- same special case.
    if args.splice_donor == fuzz_parser.get_default("splice_donor"):
        args.splice_donor = SpliceDonor.GRAVITY.value

    # --minimize-every-execs takes an int (0=disabled), not a bool -- same
    # special-casing as --elo/--anneal-budget/--dirichlet-alpha above. It was
    # previously absent from both _HAIL_MARY_FLAGS and this block, so
    # --hail-mary silently left corpus minimization off even though it is a
    # real strategy ("try every plausible strategy" should include it). 5000
    # matches auto_minimize_corpus's own target_size ceiling (core/corpus_manager.py)
    # and the 1000-exec throttle other periodic corpus maintenance already uses.
    if args.minimize_every_execs == fuzz_parser.get_default("minimize_every_execs"):
        args.minimize_every_execs = 5000

    print(
        "[hail-mary] every left-at-default fuzzing option has been force-enabled; "
        "expect a slow, noisy, exploratory run."
    )


# --lightweight: dest -> off value, applied to dests the user did not pass.
_LIGHTWEIGHT_OFF: dict[str, object] = {
    "no_cmplog": True,
    "no_markov": True,
    "no_auto_minimize": True,
    "no_perf_novelty": True,
    "no_adaptive_havoc": True,
    "deterministic": False,
    "trace": False,
    "resize_map_on_stall": False,
}

# Default-on features --lightweight keeps: coverage plumbing, exec speed-ups
# (forkserver, dedup bloom), seed calibration, hygiene and resume.
# cmplog_fifo_sink is inert once cmplog is off.
_LIGHTWEIGHT_KEEP = frozenset(
    {
        "coverage",
        "no_shm",
        "no_cfg_cache",
        "no_kill_children",
        "forkserver",
        "cmplog_fifo_sink",
        "no_save_state",
        "no_dedup_execs",
        "no_calibration",
    }
)


def _apply_lightweight(args: argparse.Namespace, fuzz_parser: argparse.ArgumentParser) -> None:
    """--lightweight: switch off every ``_LIGHTWEIGHT_OFF`` dest left at default."""
    if args.hail_mary or args.elo:
        fuzz_parser.error("--lightweight excludes --hail-mary and --elo")

    explicit = _explicit_dests(fuzz_parser, _LIGHTWEIGHT_OFF)
    if args.markov or args.markov_gen:
        explicit.add("no_markov")  # asking for Markov keeps it

    for dest, off in _LIGHTWEIGHT_OFF.items():
        if dest not in explicit:
            setattr(args, dest, off)


def _explicit_dests(fuzz_parser: argparse.ArgumentParser, dests) -> set[str]:
    """The *dests* given on the ``fuzz`` command line, True-default ones included.

    argparse fills a default only into attributes the namespace lacks, so a
    sentinel that survives the re-parse means the flag was not passed.
    """
    unset = object()
    probe = argparse.Namespace(**dict.fromkeys(dests, unset))
    argv = sys.argv[sys.argv.index("fuzz") + 1 :]
    fuzz_parser.parse_known_args(argv, probe)
    return {d for d in dests if getattr(probe, d) is not unset}


# --preset-ledger ballot; mirrors tools/lib/bench.sh's arms. Order matters:
# untried presets run first, in this order.
_LEDGER_PRESETS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "enhanced": ("--elo", "--mc-bandit", "--mopt"),
    "optimal": (
        "--elo",
        "--mopt",
        "--replicator",
        "--markov",
        "--markov-gen",
        "--markov-order",
        "0,1,2,3",
    ),
    "qea": ("--qea",),
}


def _apply_preset_ledger(args: argparse.Namespace, fuzz_parser: argparse.ArgumentParser) -> None:
    """Pick this campaign's preset from the target's ledger; explicit flags win."""
    if len(args.targets) != 1:
        print("[ledger] --preset-ledger needs exactly one target; ignored")
        return

    target = args.targets[0]
    session = LedgerSession(target)
    name = session.choose(list(_LEDGER_PRESETS))

    # Same rule as --hail-mary: only options still at their default change.
    preset = fuzz_parser.parse_args([target, *_LEDGER_PRESETS[name]])
    for dest, value in vars(preset).items():
        default = fuzz_parser.get_default(dest)
        if value == default or getattr(args, dest, default) != default:
            continue
        setattr(args, dest, value)

    if args.stall == fuzz_parser.get_default("stall"):
        args.stall = session.stall_prior(args.stall)

    args.ledger_preset = name
    print(f"[ledger] preset={name} build={session.build} stall={args.stall}")


def _record_ledger(args: argparse.Namespace, fuzzer) -> None:
    """Record a finished fresh campaign; resumed ones inherit coverage, so skip."""
    if args.resume:
        print("[ledger] --resume campaign not recorded")
        return

    if not LedgerSession(args.targets[0]).finish(fuzzer, args.ledger_preset):
        print("[ledger] no SHM edge count; campaign not recorded")


class _Parsers(NamedTuple):
    """The root CLI parser and the ``fuzz`` subparser main() validates against."""

    root: argparse.ArgumentParser
    fuzz: argparse.ArgumentParser


def _build_parser() -> _Parsers:
    """Build the full CLI; also read by ldpreload_wrapper to find the target."""
    parser = argparse.ArgumentParser(
        prog="fuzzer-tool",
        description="Coverage-guided binary fuzzer with crash analysis tools",
    )
    parser.add_argument(
        "--print-timestamp",
        action="store_true",
        help="Prefix every stdout/stderr message with a wall-clock timestamp",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- fuzz (default) ---
    fuzz_parser = subparsers.add_parser("fuzz", help="Run coverage-guided fuzzing")
    fuzz_parser.add_argument("targets", nargs="+", help="Path(s) to target binary(ies)")
    fuzz_parser.add_argument(
        "--target-schedule",
        choices=[m.value for m in TargetSchedule],
        default=TargetSchedule.WEIGHTED.value,
        help="Multi-target: per-exec target pick. 'weighted' (1/edges draw after 100 execs), "
        "'round-robin' (exec i -> target i mod N), 'wrr'/'wfq' (deterministic fair shares), "
        "or 'phi' (gated first-passage / Φ schedule — Module 5; off unless chosen). "
        "Default: weighted.",
    )
    fuzz_parser.add_argument(
        "--target-arena",
        action="store_true",
        help="Multi-target: Elo arbitration (tgt_ keys) over every --target-schedule policy "
        "plus gale-shapley (stable match) and auction (max-weight match on Thompson yield "
        "draws), which pair seeds with targets per epoch and also pick the seed. Needs --elo. "
        "Overrides --target-schedule. Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "-d", "--corpus", default=None, help="Corpus directory (default: ~/fuzzing/<target>/corpus)"
    )
    fuzz_parser.add_argument(
        "-o",
        "--crashes",
        default=None,
        help="Crashes directory (default: ~/fuzzing/<target>/crashes)",
    )
    fuzz_parser.add_argument(
        "-m", "--max-len", type=_positive_int_arg, default=4096, help="Max input length"
    )
    fuzz_parser.add_argument(
        "-t", "--timeout", type=_positive_float_arg, default=1, help="Timeout in seconds"
    )
    fuzz_parser.add_argument(
        "--max-execs",
        type=int,
        default=0,
        help="Stop once this many target executions have run in this process "
        "(0=unlimited; --resume'd execs not counted; checked once per "
        "iteration, so it may overshoot by one mutation budget plus the "
        "initial seed pass)",
    )
    fuzz_parser.add_argument(
        "--continue-until-crash",
        action="store_true",
        help="Stop at the first crash",
    )
    fuzz_parser.add_argument(
        "--isolate-crash-fields",
        action="store_true",
        help="For each novel crash, replay the target (<= 64 execs) to isolate which "
        "recognised header fields (PNG, gzip, ...) the crash needs; recorded in the "
        "crash sidecar as failure_schema. Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--crash-symbolize",
        action="store_true",
        help="Have the target shim symbolize the faulting PC on a crash "
        "(__sanitizer_symbolize_pc; needs a sanitizer runtime in the target, "
        "otherwise the raw PC is recorded) and hydrate the crash sidecar "
        "(shim_symbol, and frames/rip/fault_addr when otherwise empty). "
        "Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--save-core",
        action="store_true",
        help="Enable OS core dumps for crashes found during this fuzz run "
        "(sets RLIMIT_CORE=unlimited and dumps <stem>.core beside each crash). "
        "Off unless set; --verify runs core dumps unconditionally.",
    )
    fuzz_parser.add_argument(
        "--rop-gadgets",
        action="store_true",
        help="For each novel crash, statically scan the target binary's executable "
        "sections (not just .text) for ROP/JOP gadgets (pop-reg, syscall, stack-pivot, "
        "call/jmp-reg dispatch, ...) on x86-64 and aarch64, plus a ret2libc inventory "
        "(PLT stubs / defined symbols); record inventory, per-section attribution and "
        "chain feasibility in the crash sidecar as `gadgets`. Scanned once per target; "
        "nothing is executed. Exploitability triage aid. Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--glibc-heap-severity",
        action="store_true",
        help="For a heap-metadata-corruption crash, raise its exploitability tier "
        "one step when the runtime host glibc has dropped a little-chunk fence "
        "(Phrack #73 'Poor Little Chunks': unsorted-bin checks for 0x90-0x3F0 at "
        "2.41, fastbin for 0x20-0x80 at 2.43). Records both the host glibc (the "
        "gate) and the target's build-time minimum in the crash sidecar "
        "(`glibc_runtime`/`glibc_version`), with a size-class exposure note. "
        "Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--rss-limit-mb",
        type=int,
        default=0,
        metavar="MB",
        help="Memory cap for spawned targets (0 = off). Plain targets: RLIMIT_AS, "
        "so an allocation past it fails. Sanitizer targets: hard_rss_limit_mb / "
        "malloc_limit_mb (report types rss-limit-exhausted / out-of-memory). "
        "In-process modes share the fuzzer's process and are not limited.",
    )
    fuzz_parser.add_argument(
        "--max-rss-mb",
        type=int,
        default=0,
        metavar="MB",
        help="Cap on the fuzzer's own RSS (0 = off), to avoid OOM kills. Past 85%% of "
        "MB: gc + malloc_trim, then a corpus prune. Still over MB: stop cleanly with "
        "state saved (--resume works). Covers in-process targets, which "
        "--rss-limit-mb cannot; spawned targets are not counted.",
    )
    fuzz_parser.add_argument(
        "--abort-is-crash",
        action="store_true",
        help="Make abort() in shim-compiled code a crash (SIGABRT) outside "
        "the in-process guard too. Inside it (in-process, persistent) abort() "
        "is always a recovered crash; outside, the shim writes a stderr "
        "marker and returns. Not enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--hail-mary",
        action="store_true",
        help="Kitchen-sink mode: flip on every optional scheduler, mutation "
        "strategy, and diagnostic flag at once (all bandits, GA/QEA/CMA-ES, "
        "Markov, lineage/MCTS, SMT/path-negation, honggfuzz/hw-perf, tracing, "
        "etc.). Explicit flags you also pass are left as you set them; only "
        "options still at their default get force-enabled. Very slow, very "
        "noisy, exploratory last resort -- not a normal run mode.",
    )
    fuzz_parser.add_argument(
        "--lightweight",
        action="store_true",
        help="Execs/s mode: edge coverage, crash detection and corpus admission "
        "only. Turns off cmplog, Markov, auto-minimize, tracing, perf novelty, "
        "adaptive havoc, the deterministic stage and every side signal, learner "
        "and operator credit in the round. Explicit flags win. Excludes "
        "--hail-mary and --elo.",
    )
    fuzz_parser.add_argument(
        "--preset-ledger",
        action="store_true",
        help="Pick a config preset per campaign by UCB1 over this target's past "
        "campaigns (~/fuzzing/<target>/ledger), and derive --stall from their "
        "longest broken silences. Explicit flags win. Fresh campaigns only are "
        "recorded (not --resume); score is cumulative SHM edges.",
    )
    fuzz_parser.set_defaults(ledger_preset=None)
    fuzz_parser.add_argument(
        "-M", "--mutations", type=int, default=MUTATIONS_DEFAULT, help="Mutations per input"
    )
    fuzz_parser.add_argument(
        "-c",
        "--coverage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Coverage-guided mode: AFL SHM edge bitmap drives corpus admission "
            "and scheduling (default: on). --no-coverage runs blind — crash "
            "detection still works, but the corpus will not grow. -c is "
            "accepted and is now a no-op."
        ),
    )
    fuzz_parser.add_argument(
        "--deep-coverage",
        action="store_true",
        help="Enable basic block discovery via x86-64 decoder",
    )
    fuzz_parser.add_argument(
        "--max-bps", type=int, default=50000, help="Max breakpoints for deep coverage"
    )
    fuzz_parser.add_argument(
        "--no-l2l3-max-cap",
        action="store_true",
        help="Disable the L2/L3 cache-tier cap on coverage map size; "
        "size may grow to AFL_MAP_SIZE_MAX (DRAM tier allowed)",
    )
    fuzz_parser.add_argument(
        "--no-shm",
        action="store_true",
        help="Skip AFL SHM coverage, use ptrace instead (for uninstrumented binaries)",
    )
    fuzz_parser.add_argument(
        "--shm-write-guard",
        choices=[m.name.lower() for m in WriteGuard],
        default=WriteGuard.OFF.name.lower(),
        help="Write-lock the shim's edge table so only instrumentation can write it; "
        "a stray store from the target faults (SIGSEGV). 'pkey': x86 protection "
        "keys, needs PKU, else falls back to off. 'mprotect': any host, two "
        "syscalls per edge (debug only). Default: off.",
    )
    fuzz_parser.add_argument(
        "--input-placement",
        choices=[m.value for m in InputPlacement],
        default=InputPlacement.EXACT.value,
        help="Direct in-process modes: 'guard' ends each input at a PROT_NONE page, so "
        "an overread faults (labelled guard-overread) without ASAN. Default: exact.",
    )
    fuzz_parser.add_argument(
        "--snapshot-restore",
        choices=[m.value for m in StateRestore],
        default=StateRestore.GLOBALS.value,
        help="Direct in-process modes: 'globals' restores the target .so's .data/.bss "
        "before each exec (wtf-style snapshot; heap not restored). Default: globals.",
    )
    fuzz_parser.add_argument(
        "--no-snapshot-restore",
        dest="snapshot_restore",
        action="store_const",
        const=StateRestore.OFF.value,
        help="Disable --snapshot-restore: target globals carry over between execs.",
    )
    fuzz_parser.add_argument(
        "--no-cfg-cache",
        action="store_true",
        help="Disable the on-disk CFG decode cache (~/.cache/fuzzer_cfgcache); "
        "directed-mode distance setup always decodes fresh",
    )
    fuzz_parser.add_argument(
        "--ptrace",
        action="store_true",
        help="Enable ptrace self-trace in the persistent loader for per-crash "
        "fault-address/register capture on .so targets (adds per-exec overhead; "
        "disabled by default)",
    )
    fuzz_parser.add_argument(
        "--no-adaptive-havoc",
        action="store_true",
        help="Draw havoc's 11 inline sub-mutations uniformly instead of weighting "
        "them by measured new-coverage rate (adaptive weighting is on by default)",
    )
    fuzz_parser.add_argument(
        "--adaptive-timeout",
        action="store_true",
        help="Retune --timeout during the run from the measured execution-time "
        "distribution (p99 + 1 sd) instead of holding the value fixed. Off by "
        "default: the suggestion is derived from one target's observed timings "
        "and is not a safe global",
    )
    fuzz_parser.add_argument("-D", "--dict", nargs="+", help="Dictionary file(s)")
    fuzz_parser.add_argument(
        "--corpus-tokens",
        action="store_true",
        help="Before the first exec, add substrings repeated across the corpus "
        "(suffix automaton, first 64 KiB) to the dictionary (core/suffix_automaton.py). "
        "Off; unmeasured.",
    )
    fuzz_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    fuzz_parser.add_argument(
        "--input-alias",
        metavar="PATH",
        default=None,
        help="Path the target opens by name (hardcoded); afl_shim.c's open/fopen/stat "
        "hooks serve the fuzz input there from memory. Implies -F.",
    )
    fuzz_parser.add_argument(
        "-A",
        "--target-args",
        nargs="*",
        help="Target arguments ({file} placeholder)",
    )
    fuzz_parser.add_argument("--markov", action="store_true", help="Enable Markov chain mutation")
    fuzz_parser.add_argument(
        "--no-markov",
        action="store_true",
        help="Never load or train the Markov chain (markov_bytes stays unarmed). "
        "Conflicts with --markov/--markov-gen. Set by --lightweight.",
    )
    fuzz_parser.add_argument(
        "--markov-gen", action="store_true", help="Enable Markov chain seed generation"
    )
    fuzz_parser.add_argument(
        "--markov-order",
        type=str,
        default="1",
        help="Markov chain order(s), comma-separated (e.g. '0,1,2' for ensemble)",
    )
    fuzz_parser.add_argument(
        "--markov-blend",
        action="store_true",
        help="Blend probability distributions across orders (slower but smoother)",
    )
    fuzz_parser.add_argument(
        "--dirichlet-alpha",
        choices=[m.value for m in AlphaMode],
        default=AlphaMode.FIXED.value,
        help="Markov smoothing / CEM byte α: 'fixed' (0.01 / add-1), 'learned' "
        "(Dirichlet-Multinomial MLE of the counts), or 'gated' (MLE kept only "
        "when its Fisher information pins it; core/fisher.py). Default: fixed.",
    )
    fuzz_parser.add_argument(
        "--splice-donor",
        choices=[m.value for m in SpliceDonor],
        default=SpliceDonor.UNIFORM.value,
        help="Splice-family donor pick: 'uniform' or 'gravity' (P ∝ M_i^α M_j^β / d^γ over "
        "MinHash edge complements; exponents fitted online by PPML). Default: uniform.",
    )
    fuzz_parser.add_argument(
        "--mc-bandit", action="store_true", help="Enable Thompson sampling bandit"
    )
    fuzz_parser.add_argument(
        "--pairwise-blend",
        type=float,
        default=0.0,
        help="Blend factor for pairwise operator transitions (0.0=pure Thompson, 1.0=pure pairwise)",
    )
    fuzz_parser.add_argument(
        "--second-order-blend",
        type=float,
        default=0.0,
        metavar="W",
        help="Blend factor for second-order operator transitions P(next | prev2, prev); "
        "backs off to --pairwise-blend when the context is unseen (0.0=off)",
    )
    fuzz_parser.add_argument(
        "--sharpe-kelly-blend",
        type=float,
        default=0.0,
        metavar="W",
        help="Blend weight for Sharpe/Kelly risk-adjusted operator selection "
        "(0.0=off, 1.0=pure Sharpe/Kelly). When > 0, per-operator reward "
        "moments are tracked and Thompson draws are blended with "
        "risk-normalized scores to down-weight high-variance lottery tickets.",
    )
    fuzz_parser.add_argument("--mc-cem", action="store_true", help="Enable cross-entropy method")
    fuzz_parser.add_argument(
        "--mc-cycle-detect",
        action="store_true",
        help="Opt in to Floyd cycle detection on the MC operator-transition "
        "stationary distribution (periodic-chain diagnosis). Off by default: "
        "costs extra computation on top of an already non-converged power "
        "iteration. Requires --mc-bandit or --mc-cem. Stats surface in the "
        "live stats line and the final report.",
    )
    fuzz_parser.add_argument(
        "--mopt",
        action="store_true",
        help="Enable MOpt PSO operator scheduling (alternative to bandit)",
    )
    fuzz_parser.add_argument(
        "--mopt-mc-stop-multiplier",
        type=float,
        default=None,
        help="Extra shrink for a MOpt particle's fitness when its marginal "
        "cost (execs spent per new discovery, between the last two PSO "
        "windows) exceeds this multiple of the population-average marginal "
        "cost. Unset by default -- --mopt alone is unaffected either way.",
    )
    fuzz_parser.add_argument(
        "--swarm-inertia",
        choices=[m.value for m in InertiaMode],
        default=InertiaMode.CONSTANT.value,
        help="MOpt inertia / firefly step per window: 'constant' or 'chaotic' "
        "(logistic map, core/chaos.py). Default: constant.",
    )
    fuzz_parser.add_argument(
        "--cma-es",
        action="store_true",
        help="Enable CMA-ES operator scheduling (covariance-adapted continuous optimization)",
    )
    fuzz_parser.add_argument(
        "--cmaes-pop-size",
        type=int,
        default=8,
        metavar="N",
        help="CMA-ES population size (default: 8)",
    )
    fuzz_parser.add_argument(
        "--cmaes-generation-size",
        type=int,
        default=200,
        metavar="N",
        help="CMA-ES evaluations per generation (default: 200)",
    )
    fuzz_parser.add_argument(
        "--cmaes-step-size",
        type=float,
        default=0.3,
        metavar="SIGMA",
        help="CMA-ES initial step size sigma (default: 0.3)",
    )
    fuzz_parser.add_argument(
        "--cmaes-elite-frac",
        type=float,
        default=0.5,
        metavar="FRAC",
        help="CMA-ES elite fraction mu/lambda (default: 0.5)",
    )
    fuzz_parser.add_argument(
        "--replicator",
        action="store_true",
        help="Enable replicator dynamics operator scheduling (evolutionary game theory)",
    )
    fuzz_parser.add_argument(
        "--replicator-mc-stop-multiplier",
        type=float,
        default=None,
        help="Extra shrink for an operator whose marginal cost (execs "
        "spent per new discovery, between the last two --replicator "
        "windows) exceeds this multiple of the population-average "
        "marginal cost, on top of the ordinary replicator update. Unset "
        "by default -- --replicator alone is unaffected either way.",
    )
    fuzz_parser.add_argument(
        "--shapley",
        action="store_true",
        help="Enable Shapley value operator attribution (fair credit distribution)",
    )
    fuzz_parser.add_argument(
        "--bayesian",
        action="store_true",
        help="Enable Bayesian methods: Thompson-sampled seed selection, hierarchical operator priors, Bayesian coverage growth model",
    )
    fuzz_parser.add_argument(
        "--gittins",
        action="store_true",
        help="Seed arm: pick the seed with the highest Gittins index of its "
        "Beta posterior (core/gittins.py); same posteriors as --bayesian, "
        "deterministic index instead of a Thompson draw. Unmeasured.",
    )
    fuzz_parser.add_argument(
        "--gittins-gamma",
        type=float,
        default=0.99,
        help="Discount for --gittins, in (0, 1); 1/(1-gamma) is the horizon "
        "in picks (0.99 ~ 100). Default 0.99.",
    )
    fuzz_parser.add_argument(
        "--mi-guided",
        action="store_true",
        help="Enable mutual information guided mutation (target high-MI byte positions)",
    )
    fuzz_parser.add_argument(
        "--renyi-weight",
        action="store_true",
        help="Enable Rényi entropy weighting in seed selection (boost cold-edge seeds)",
    )
    fuzz_parser.add_argument(
        "--transfer-entropy",
        action="store_true",
        help="Enable transfer entropy causal tracking (byte→edge influence detection)",
    )
    fuzz_parser.add_argument(
        "--te-correction",
        choices=[m.name.lower() for m in TECorrection],
        default=TECorrection.SHUFFLE.name.lower(),
        help="Transfer-entropy bias correction: 'shuffle' (surrogate floor, default) "
        "or 'analytic' (Panzeri-Treves, no shuffles; leaves spurious TE on sparse data).",
    )
    fuzz_parser.add_argument(
        "--occupation",
        action="store_true",
        help="Track finite-time edge-visit occupation as a longitudinal statistical "
        "support, distinct from EdgeTracker's horizontal hit frequencies",
    )
    fuzz_parser.add_argument(
        "--causal-sector",
        action="store_true",
        help="Maintain a directed transfer-entropy causal-sector graph (Time-Causal "
        "Structure analogue); requires --transfer-entropy to have a TE source",
    )
    fuzz_parser.add_argument(
        "--elo",
        nargs="?",
        const=True,
        default=False,
        metavar="all",
        help="Enable Elo scheduling: arbitrates between operator and seed strategies. "
        "Pass 'all' to also enable all available meta-schedulers (bandit, MOpt, "
        "replicator, EXP3, eps-greedy, hierarchical, GP-UCB), seed schedulers "
        "(GA, QEA, Bayesian, Markov, Boltzmann) and the mutation scheduling stack "
        "(Metropolis, Shapley, MI-guided, secretary, WFC, lineage, fast power schedule).",
    )
    fuzz_parser.add_argument(
        "--elo-time-credit",
        action="store_true",
        help="Judge Elo operator/seed strategy matches per second, not per round "
        "(autofz): a slow strategy must out-yield a fast one to draw. Needs --elo.",
    )
    fuzz_parser.add_argument(
        "--elo-stale-bench",
        action="store_true",
        help="Bench the Elo strategy with the most rounds since its last gain once it passes "
        "max(2000, 4x the pool median); revive it after 10000 rounds with a prior rating. "
        "Never benches the last armed strategy (soksolv; core/elo_stale_bench.py). Needs --elo. "
        "Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--lineage",
        action="store_true",
        help="Track a weighted mutation lineage tree (parent/ops/sites/new-edge weight "
        "per seed): branch-level pruning, causal crash-path replay in tmin, "
        "LCA-based diversity scoring",
    )
    fuzz_parser.add_argument(
        "--lineage-backtrack",
        action="store_true",
        help="Widen exploration by backing off exhausted lineage branches: "
        "seeds whose subtree has gained no edges are penalised by depth, "
        "shifting selection back toward shallow seeds with unexplored "
        "siblings (implies --lineage)",
    )
    fuzz_parser.add_argument(
        "--lineage-exhaust",
        action="store_true",
        help="Backtrack on incremental exhaustion (soksolv dead ends): a seed is dead "
        "once fuzzed --lineage-backtrack's min rounds without new coverage and every "
        "child is dead; new coverage revives its ancestors. Replaces the per-weight "
        "subtree DFS. Needs --lineage --lineage-backtrack.",
    )
    fuzz_parser.add_argument(
        "--mds-select",
        action="store_true",
        help="In auto_minimize_corpus, replace flat top-K-by-score selection with a "
        "value-weighted Maximum Disjoint Set local search over Jaccard-signature "
        "space: high-scoring seeds get a smaller exclusion radius (pack densely), "
        "low-scoring seeds get a larger one (need more clearance to keep a slot). "
        "Only affects the count-budget path, not --max-corpus-bytes.",
    )
    fuzz_parser.add_argument(
        "--minimax-select",
        action="store_true",
        help="In auto_minimize_corpus, fill the optional budget first with backups "
        "for the kept seeds whose removal would lose the most edges (minimax "
        "single-seed loss), then top-K by score. Count-budget path only.",
    )
    fuzz_parser.add_argument(
        "--inverse-lottery-select",
        action="store_true",
        help="In auto_minimize_corpus, evict the optional seeds over budget by an inverse "
        "lottery (P(victim) proportional to 1 / keep-score, without replacement) instead of "
        "always dropping the lowest scores. Count-budget path only.",
    )
    fuzz_parser.add_argument(
        "--op-minimax",
        action="store_true",
        help="The bandit (--mc-bandit) picks operators by alpha-beta lookahead over "
        "its Thompson draws instead of the single best draw",
    )
    fuzz_parser.add_argument(
        "--wall-order",
        action="store_true",
        help="condstmt_solve solves the next cmplog comparison in minimax wall "
        "order (widest taint first, conflicts searched by alpha-beta) instead "
        "of a random unsolved one",
    )
    fuzz_parser.add_argument(
        "--exp3", action="store_true", help="Enable EXP3 adversarial bandit operator scheduling"
    )
    fuzz_parser.add_argument(
        "--slopt",
        action="store_true",
        help=(
            "SLOPT: one operator per round, applied 2**t times, t in 1..7 learned "
            "per seed-size group and operator (Thompson sampling); replaces -M "
            "and perf-score stacking"
        ),
    )
    fuzz_parser.add_argument(
        "--one-fifth",
        action="store_true",
        help=(
            "1/5 success rule: scale the round's mutation count by its new-coverage "
            "rate (more when above --one-fifth-target, fewer below); no-op with --slopt"
        ),
    )
    fuzz_parser.add_argument(
        "--one-fifth-target",
        type=float,
        default=ONE_FIFTH_TARGET,
        help=f"Target new-coverage rate per round for --one-fifth (default: {ONE_FIFTH_TARGET})",
    )
    fuzz_parser.add_argument(
        "--invasion",
        action="store_true",
        help="Enable invasion percolation operator selection as an additional Elo-arbitrated "
        "strategy: always picks the operator with the lowest resistance (inverse observed "
        "success rate) from the MC bandit's stats. Requires --mc-bandit; has no effect "
        "without it.",
    )
    fuzz_parser.add_argument(
        "--garch",
        action="store_true",
        help="Model the conditional variance of the per-tick edge-discovery delta with an "
        "online GARCH(1,1). Emits a one-step volatility forecast on the stats line and can "
        "raise an otherwise-healthy tick to CRITICAL when clustering is statistically real.",
    )
    fuzz_parser.add_argument(
        "--pll",
        action="store_true",
        help="Track exec-time and discovery-rate periodicity online with a phase-locked "
        "loop; logs lock/unlock transitions against stall recovery. Diagnostic only "
        "(see core/analyzers/analyzer_pll.py).",
    )
    fuzz_parser.add_argument(
        "--recurrence",
        action="store_true",
        help="Recurrence analysis of the (seed, path) exec stream; a limit cycle "
        "without finds forces the saturation gate off "
        "(see core/analyzers/analyzer_recurrence.py).",
    )
    fuzz_parser.add_argument(
        "--path-freq",
        choices=[m.value for m in PathCount],
        default=PathCount.FUZZ.value,
        help="What power schedules read as n_fuzz: the seed's fuzz count (fuzz, default) "
        "or execs on its path in a fixed 512 KiB count-min sketch (cms, AFLFast).",
    )
    fuzz_parser.add_argument(
        "--exec-gate",
        choices=[m.value for m in GateMode],
        default=GateMode.OFF.value,
        help="Pre-exec mutant gate: nb re-rolls mutants a naive Bayes model over "
        "(op, position, seed size) scores unlikely to find coverage (see core/nb_gate.py).",
    )
    fuzz_parser.add_argument(
        "--exec-gate-lift",
        type=float,
        default=DEFAULT_LIFT,
        help="--exec-gate nb: skip below this multiple of the base novelty rate "
        f"(default {DEFAULT_LIFT}).",
    )
    fuzz_parser.add_argument(
        "--exec-gate-eps",
        type=float,
        default=DEFAULT_EPS,
        help="--exec-gate nb: probability of running a mutant the gate would skip "
        f"(default {DEFAULT_EPS}).",
    )
    fuzz_parser.add_argument(
        "--continuum",
        action="store_true",
        help="Steady continuum diagnostics over the coverage frontier (pressure, gradient, "
        "viscosity, graph Reynolds ratio). Records against the regime label and, with "
        "--mc-bandit, ranks invasion operators by predicted flux instead of raw resistance. "
        "Nothing is time-integrated.",
    )
    fuzz_parser.add_argument(
        "--round-robin",
        action="store_true",
        help="Enable round-robin operator scheduling (deterministic cycling through operators)",
    )
    fuzz_parser.add_argument(
        "--op-uniform",
        action="store_true",
        help="Enable the uniform operator scheduler: picks an operator uniformly at random, "
        "a signal-free baseline for the operator Elo tournament and the no-``--elo`` fallback chain.",
    )
    fuzz_parser.add_argument(
        "--canary-scheduler",
        action="store_true",
        help="Enable the canary operator scheduler: a deliberately worst-in-class scheduler "
        "that always picks the lowest posterior success-rate candidate. Meant to run "
        "alongside --elo as a floor for the meta-scheduler tournament -- if a real scheduler "
        "ranks at or below it, that is logged as needing inspection.",
    )
    fuzz_parser.add_argument(
        "--softmax",
        action="store_true",
        help="Enable softmax operator scheduling (temperature-based probabilistic selection)",
    )
    fuzz_parser.add_argument(
        "--softmax-tau",
        type=float,
        default=1.0,
        help="Temperature parameter for softmax scheduler (default: 1.0, higher = more uniform)",
    )
    fuzz_parser.add_argument(
        "--topk",
        action="store_true",
        help="Enable top-k operator scheduling (select uniformly from top-k by mean reward)",
    )
    fuzz_parser.add_argument(
        "--topk-k",
        type=int,
        default=1,
        help="Number of top arms to select from for top-k scheduler (default: 1)",
    )
    fuzz_parser.add_argument(
        "--seed-canary-scheduler",
        action="store_true",
        help="Enable the seed-arena canary: the seed-selection counterpart of "
        "--canary-scheduler, a deliberately worst-in-class strategy that always picks the "
        "corpus seed with the lowest posterior success-rate. Meant to run alongside --elo as "
        "a floor for the seed-strategy tournament -- if a real seed strategy ranks at or "
        "below it, that is logged as needing inspection.",
    )
    fuzz_parser.add_argument(
        "--seed-round-robin-scheduler",
        action="store_true",
        help="Enable the seed-arena round-robin scheduler: the seed-selection counterpart of "
        "--round-robin, deterministic cycling through the corpus in registration order. "
        "Unlike --seed-canary-scheduler this is a real strategy, not a floor, so it needs no "
        "--elo to run: it is also reachable directly whenever no arbiter picks a seed first.",
    )
    fuzz_parser.add_argument(
        "--seed-uniform-scheduler",
        action="store_true",
        help="Enable the uniform seed scheduler: picks a corpus seed uniformly at random, "
        "a signal-free baseline for the seed-arena Elo tournament and the no-``--elo`` fallback chain.",
    )
    fuzz_parser.add_argument(
        "--seed-diverse-scheduler",
        action="store_true",
        help="Enable the byte-diversity seed scheduler: picks the seed least recently touched by "
        "a byte-similar pick (4-gram MinHash LSH), cycling across seed families. Elo arm and "
        "no-``--elo`` fallback.",
    )
    fuzz_parser.add_argument(
        "--seed-drr-scheduler",
        "--seed-drr-scheduler",
        action="store_true",
        help="Enable the seed-arena deficit-round-robin scheduler: like "
        "--seed-round-robin-scheduler but every seed gets the same share of target "
        "*time* (visits are weighted by 1/exec cost, favored seeds by 2x), so a slow seed "
        "cannot eat the wall clock. Identical to round robin when exec cost is flat. "
        "Needs no --elo to run.",
    )
    fuzz_parser.add_argument(
        "--seed-mlfq-scheduler",
        action="store_true",
        help="Seed-arena arm 'mlfq': multi-level feedback queue: fresh seeds first, a seed demoted"
        " after a run of fruitless visits, periodic boost back to the top. Elo arm; also the "
        "no-elo pick when enabled (core/schedulers/seed_mlfq.py).",
    )
    fuzz_parser.add_argument(
        "--seed-stride-scheduler",
        action="store_true",
        help="Seed-arena arm 'stride': stride scheduling: deterministic proportional share, "
        "favored seeds 2x tickets. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_stride.py).",
    )
    fuzz_parser.add_argument(
        "--seed-stride-cost",
        action="store_true",
        help="With --seed-stride-scheduler: compensation tickets. The stride becomes cost / "
        "tickets (cost = mean exec time relative to the corpus mean), so equal tickets get "
        "equal target time instead of equal picks. No effect without the stride arm.",
    )
    fuzz_parser.add_argument(
        "--seed-lottery-scheduler",
        action="store_true",
        help="Seed-arena arm 'lottery': lottery scheduling (Waldspurger & Weihl 1994): a "
        "random draw over tickets = weight / cost (favored seeds 2x, slow seeds fewer), "
        "O(log n) per update via a Fenwick tree. Elo arm; also the no-elo pick when "
        "enabled (core/schedulers/seed_lottery.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-lottery-currency",
        choices=("off", "equal", "sqrt"),
        default="off",
        help="With --seed-lottery-scheduler: tickets are denominated per connected component "
        "of the seed Gram matrix. A pick draws a component first (equal backing, or "
        "sqrt of its size), then a seed inside it, so a large cluster of near-duplicates "
        "cannot take share from distinct code regions. 'off' is one flat pool.",
    )
    fuzz_parser.add_argument(
        "--seed-lottery-transfer",
        type=float,
        default=0.0,
        metavar="F",
        help="With --seed-lottery-scheduler: when a seed's fuzzing succeeds, add F x its reward "
        "to its lineage parent's ticket credit (capped, halves at each refresh). Needs "
        "--lineage; 0 (default) is off.",
    )
    fuzz_parser.add_argument(
        "--seed-eevdf-scheduler",
        action="store_true",
        help="Seed-arena arm 'eevdf': EEVDF (Linux >= 6.6): equal share of target time per seed; a"
        " seed ahead of the virtual clock waits. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_eevdf.py).",
    )
    fuzz_parser.add_argument(
        "--seed-bfq-scheduler",
        action="store_true",
        help="Seed-arena arm 'bfq': budget fair queueing: a seed keeps the service for a budget of"
        " picks, doubled when it finds coverage, halved when not. Elo arm; also the no-elo "
        "pick when enabled (core/schedulers/seed_bfq.py).",
    )
    fuzz_parser.add_argument(
        "--seed-sfq-scheduler",
        action="store_true",
        help="Seed-arena arm 'sfq': stochastic fair queueing: seeds hashed by lineage parent "
        "(--lineage) into buckets served round robin, so one parent's children share one "
        "slot. Elo arm; also the no-elo pick when enabled (core/schedulers/seed_sfq.py).",
    )
    fuzz_parser.add_argument(
        "--seed-codel-scheduler",
        action="store_true",
        help="Seed-arena arm 'codel': CoDel: round robin that skips stale seeds (long fruitless "
        "runs) on a sqrt control law; never removes them. Elo arm; also the no-elo pick when "
        "enabled (core/schedulers/seed_codel.py).",
    )
    fuzz_parser.add_argument(
        "--seed-aimd-scheduler",
        action="store_true",
        help="Seed-arena arm 'aimd': AIMD (TCP): per-seed window +1 on a find, halved after 8 "
        "fruitless visits; stride share by window. Elo arm; also the no-elo pick when enabled"
        " (core/schedulers/seed_aimd.py).",
    )
    fuzz_parser.add_argument(
        "--seed-branch-scheduler",
        action="store_true",
        help="Seed-arena arm 'branch': picks seeds near the least-tried open branches "
        "(covered block, never-covered successor), by line-graph hops over the Katz "
        "channel's ICFG; needs a trace-pc, undirected run. Elo arm "
        "(core/schedulers/seed_branch.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--cut-damage",
        action="store_true",
        help="With --seed-branch-scheduler: rank frontier branches by tail hits / (1 + "
        "blocks the head alone guards from main), articulation points of the undirected "
        "ICFG (core/articulation.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-p2c-scheduler",
        action="store_true",
        help="Seed-arena arm 'p2c': power of two choices: two uniform draws, higher posterior mean"
        " of finds wins. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_p2c.py).",
    )
    fuzz_parser.add_argument(
        "--seed-dpp-scheduler",
        action="store_true",
        help="Seed-arena arm 'dpp': determinantal point process over hashed edge sets; favours "
        "rare-edge seeds unlike the last 8 picks. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_dpp.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-gram-scheduler",
        action="store_true",
        help="Seed-arena arm 'gram': tickets from the top eigenvector of B = A Aᵀ over the "
        "core-stripped seed x edge incidence, computed matrix-free. Elo arm; also the no-elo "
        "pick when enabled (core/schedulers/seed_gram.py). Not in --hail-mary until it wins "
        "its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-gram-mode",
        choices=("peripheral", "central"),
        default="peripheral",
        help="With --seed-gram-scheduler: favour seeds off (peripheral) or inside (central) the "
        "dominant overlap mode.",
    )
    fuzz_parser.add_argument(
        "--seed-newest-scheduler",
        action="store_true",
        help="Seed-arena arm 'newest': Growing Tree mixture: the most recently added seed with "
        "probability --seed-newest-p, else a uniform seed (DFS-like corridors vs bushy). Elo arm; "
        "also the no-elo pick when enabled (core/schedulers/seed_newest.py). Not in --hail-mary "
        "until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--plateau-groups",
        action="store_true",
        help="Plateau groups (soksolv): a boring mutant taking another seed's exact path "
        "unions its parent with that seed (core/plateau.py). The groups replace connected "
        "components as --seed-lottery-scheduler's currency, so each plateau is backed "
        "once. Needs --seed-lottery-currency equal|sqrt. Not in --hail-mary until it wins "
        "its A/B.",
    )
    fuzz_parser.add_argument(
        "--advisors",
        action="store_true",
        help="Advisors (soksolv): on each seed stage, i2s / token / cond advisors each "
        "propose one move built from the seed's recorded cmplog data, run free of the "
        "stage's energy and deduped (services/advisors.py). Not in --hail-mary until it "
        "wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-fess-scheduler",
        action="store_true",
        help="Seed-arena arm 'fess': FESS feature-space search. Seeds map to a log2 grid of "
        "(edges, rare edges, lineage depth, size); the least-explored cell is fuzzed next, then "
        "its least-fuzzed seed. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_fess.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--seed-fess-mode",
        choices=tuple(m.value for m in FessMode),
        default=FessMode.LEAST_EFFORT.value,
        help="With --seed-fess-scheduler: cell schedule. least-effort: least-explored cell. "
        f"triple: every {FESS_RANDOM_EVERY}th pick a random occupied cell, else even picks the "
        "best cell (success rate over its seeds), odd picks round robin in creation order "
        "(soksolv selectMove / pickCell).",
    )
    fuzz_parser.add_argument(
        "--fess-cell-novelty",
        action="store_true",
        help="With --seed-fess-scheduler: per-cell scoped novelty. Each cell remembers the "
        "edges its execs reached (bounded); an exec bringing edges new to its cell, even if "
        "globally known, is credited, and picks prefer cells with recent in-cell novelty "
        "(soksolv scoped novelty). No effect without the FESS arm. Not in --hail-mary until "
        "it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--fess-inherit",
        action="store_true",
        help="With --seed-fess-scheduler: a child seed no better than its parent's cell (more "
        "edges, then rare edges, smaller size, shallower) competes in the parent's cell, and a "
        "cell occupied for the first time is picked next, once (soksolv project / "
        "NewCellJump). No effect without the FESS arm. Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--respawn-backoff",
        action="store_true",
        help="Pace restarts of a persistent/forkserver target that dies within 250 ms of "
        "starting: 20 ms doubling to 1 s per quick failure in a row; a longer run resets. "
        "16 in a row abort the run with a clear error (adapters/respawn_backoff.py). "
        "Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--frontier-bin",
        default=None,
        metavar="PATH",
        help="Seed-arena arm 'frontier': clang source-coverage build (<name>_cov from "
        "build_targets.sh --frontier). New seeds are measured in a worker thread; seeds "
        "executing rarely reached one-sided branch conditions are picked "
        "(core/schedulers/seed_frontier.py). Not in --hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--frontier-p",
        type=float,
        default=DEFAULT_P_FRONTIER,
        help="Share of seed picks the --frontier-bin arm serves; the rest go to the default "
        "picker, which also sees seeds the oracle has not measured yet.",
    )
    fuzz_parser.add_argument(
        "--seed-newest-p",
        type=float,
        default=DEFAULT_P_NEWEST,
        metavar="P",
        help="With --seed-newest-scheduler: probability of picking the newest seed, in [0, 1]. "
        "0 is uniform random, 1 is pure newest (locks onto the latest seed). Default %(default)s.",
    )
    fuzz_parser.add_argument(
        "--stage-execs",
        type=_positive_int_arg,
        default=1,
        metavar="K",
        help="AFL-style stage: one seed pick serves up to K execs, scaled by the seed's perf "
        "score, and shares the operator list and dictionary draws "
        "(services/seed_stage.py). 1 (default) picks every exec.",
    )
    fuzz_parser.add_argument(
        "--prune-cost",
        action="store_true",
        help="Edge-tracker eviction: among seeds losing equal unique coverage, drop the most "
        "expensive exec first instead of the oldest (core/edge_tracker.py EvictTie). Unmeasured.",
    )
    fuzz_parser.add_argument(
        "--prune-density",
        action="store_true",
        help="Edge-tracker eviction: among seeds losing equal unique coverage, drop the one "
        "hitting the fewest edges per bit first (core/edge_tracker.py EvictTie). Overrides "
        "--prune-cost. Unmeasured.",
    )
    fuzz_parser.add_argument(
        "--density-weight",
        action="store_true",
        help="Seed weight x 0.5..2 by rank of edges hit per bit of input (core/edge_density.py): "
        "dense seeds are picked more. Unmeasured.",
    )
    fuzz_parser.add_argument(
        "--packed-edges",
        action="store_true",
        help="Store surviving per-seed edge sets as sorted uint32 (core/edge_set.py EdgeSet): "
        "~10x less seed_edges memory on large targets (ffmpeg: 131 -> 13.5 MB). A/B pending.",
    )
    fuzz_parser.add_argument(
        "--seed-consolidated-scheduler",
        action="store_true",
        help="Seed-arena arm 'consolidated': the OS/network arms in one picker: p2c over lineage"
        " flows, posterior yield per cost (x favored weight), AIMD decay of stale seeds, "
        "round-robin sweep every 16th pick. Elo arm; also the no-elo pick when enabled "
        "(core/schedulers/seed_consolidated.py).",
    )
    fuzz_parser.add_argument(
        "--lst-revisit",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Bound seed revisit latency: once a seed has gone SECONDS without a pick "
        "(minus one round of its measured cost), it pre-empts every other seed "
        "strategy, least slack first. 0 (default) disables. Unmeasured; not in --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--burn-front",
        action="store_true",
        help="Enable the burn-front position scheduler: coverage gains heat the mutated "
        "byte offsets and their neighbours; proposals burn per-bin fuel so the front "
        "moves on. Implied by --position-arena, which always fields it as an arm; "
        "alone it is one more candidate in the uniform position pick.",
    )
    fuzz_parser.add_argument(
        "--pos-canary",
        action="store_true",
        help="Enable the position-arena canary: the position-selection counterpart of "
        "--canary-scheduler/--seed-canary-scheduler, a deliberately worst-in-class "
        "proposer that always targets the offset bin with the lowest posterior "
        "success-rate. Meant to run alongside --position-arena as a floor for the "
        "pos_ tournament -- if a real proposer ranks at or below it, that is logged "
        "as needing inspection. Implied by --position-arena, which always fields it.",
    )
    fuzz_parser.add_argument(
        "--pos-round-robin",
        action="store_true",
        help="Enable the position-arena round-robin scheduler: the position-selection "
        "counterpart of --round-robin/--seed-round-robin-scheduler, deterministic "
        "cycling through a seed's offset bins. Unlike --pos-canary this is a real "
        "strategy, not a floor, so it needs no --position-arena to run: it is also "
        "one more candidate in the uniform position pick, alongside burn-front. "
        "Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-uniform",
        action="store_true",
        help="Enable the uniform position scheduler: proposes offsets uniformly at random, "
        "the always-on baseline arm of the position-arena Elo tournament.",
    )
    fuzz_parser.add_argument(
        "--pos-fibonacci",
        action="store_true",
        help="Enable the golden-ratio position scheduler: --pos-round-robin's bins "
        "visited in Fibonacci-hashing order, no per-seed state. Also a candidate in "
        "the uniform position pick. Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-kl-ducb",
        action="store_true",
        help="Enable the position-arena KL-D-UCB scheduler: the position-selection "
        "counterpart of --kl-ducb, a discounted KL-UCB bandit treating a seed's offset "
        "bins as arms. A theoretically-grounded rival to --burn-front's heuristic for "
        "the same role. Implied by --position-arena, which always fields it as an arm.",
    )
    fuzz_parser.add_argument(
        "--pos-fractal",
        action="store_true",
        help="Enable the position-arena fractal scheduler: an adaptive-resolution binary "
        "tree over a seed's offsets that starts as one bin and splits only where "
        "coverage-gain heat concentrates, so large seeds are not capped at burn-front's "
        "fixed bin width. Implied by --position-arena, which always fields it as an arm.",
    )
    fuzz_parser.add_argument(
        "--pos-cmplog",
        action="store_true",
        help="Enable the position-arena cmplog scheduler: proposes offsets on redqueen "
        "comparison operands and Weizz-flagged spans (length, magic, checksum, "
        "input-to-state) for every operator, not just redqueen. Passive (learns "
        "nothing) and only joins the arena pool while --cmplog is live. Implied by "
        "--position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-lineage",
        action="store_true",
        help="Enable the position-arena lineage scheduler: proposes offsets near the "
        "mutation sites that produced the seed (parent_sites, with geometric jitter), "
        "a cold-start prior for the seed's own descendants. Passive (learns nothing) "
        "and only joins the arena pool while --lineage is on. Implied by "
        "--position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-context",
        action="store_true",
        help="Enable the position-arena context scheduler: learns which byte contexts "
        "(byte class, previous class, position decile) precede coverage gains, pooled "
        "across all seeds so a new seed starts warm. Implied by --position-arena, which "
        "always fields it as an arm.",
    )
    fuzz_parser.add_argument(
        "--pos-levy",
        action="store_true",
        help="Enable the position-arena Levy scheduler: one anchor per seed (the offset of "
        "its last gain) and a heavy-tailed jump around it, so most mutations stay within "
        "a few bytes of the last gain and a few land far away, with no fixed scale. The "
        "anchor is dropped after a run of misses. Implied by --position-arena, which "
        "always fields it as an arm.",
    )
    fuzz_parser.add_argument(
        "--pos-boundary",
        action="store_true",
        help="Enable the position-arena boundary scheduler: proposes offsets at "
        "content-derived field boundaries (byte-class changes, delimiter starts, "
        "entropy steps, run edges), a prior that works from a seed's first pick. "
        "Stateless (learns nothing from outcomes). Implied by --position-arena, "
        "which always fields it as an arm.",
    )
    fuzz_parser.add_argument(
        "--pos-effector",
        action="store_true",
        help="Enable the position-arena effector scheduler: proposes bytes the "
        "deterministic byteflip pass saw move the trace (needs --deterministic). "
        "Passive. Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-finch",
        action="store_true",
        help="Enable the position-arena finch scheduler: like --pos-effector but weights "
        "each byte by how many edges its byteflip moved, plus a per-seed bonus learned "
        "from gain rounds (needs --deterministic). Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-pca",
        action="store_true",
        help="Enable the position-arena PCA scheduler: groups bytes by which edges their "
        "byteflip moved (PCA, shared reject path dropped) and spreads proposals across the "
        "groups (core/schedulers/pos_pca.py; needs the deterministic stage). Opt-in: NOT implied by "
        "--position-arena or --hail-mary (unmeasured). Joins the arena pool when "
        "--position-arena is on.",
    )
    fuzz_parser.add_argument(
        "--pos-cpa",
        action="store_true",
        help="Enable the position-arena CPA scheduler: correlates each mutant byte with "
        "edge hit counts over a parent's executed mutants (ChipWhisperer CPA, "
        "core/byte_edge_cpa.py) and proposes bytes that steer an edge. Needs SHM "
        "coverage. Opt-in: NOT implied by --position-arena or --hail-mary (unmeasured).",
    )
    fuzz_parser.add_argument(
        "--pos-pca-rotation",
        choices=tuple(r.value for r in Rotation),
        default=Rotation.PCA.value,
        help="With --pos-pca: how byteflip traces become groups. pca = drop the leading "
        "component, argmax |score| (default); varimax = keep it, rank at the largest "
        "eigengap, varimax rotation, largest positive score names the group "
        "(offline win, ledger #187; unmeasured in-run).",
    )
    fuzz_parser.add_argument(
        "--pos-token",
        action="store_true",
        help="Enable the position-arena token scheduler: proposes bytes inside "
        "dictionary-token occurrences in the seed. Passive; joins the pool while the "
        "dictionary is non-empty. Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-chunk",
        action="store_true",
        help="Enable the position-arena chunk scheduler: proposes bytes around "
        "container chunk headers (PNG, RIFF, ISO-BMFF, ...) found by the format "
        "parsers. Passive. Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-changed",
        action="store_true",
        help="Enable the position-arena changed scheduler: pooled group testing on "
        "whether a round moved the execution trace, so inert bytes lose weight. "
        "Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-rare-mask",
        action="store_true",
        help="Enable the position-arena rare-mask scheduler (FairFuzz): favours bytes "
        "whose mutation keeps the seed's rarest edge hit. Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-centroid",
        action="store_true",
        help="Enable the position-arena centroid scheduler: favours bytes whose mutation "
        "reaches an edge-cluster member the seed lacks, in clusters whose medoid it holds "
        "(core/edge_clusters.py). Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-consolidated",
        action="store_true",
        help="Enable the position-arena consolidated scheduler: uniform, boundary, levy and "
        "per-seed bin candidates scored by cross-seed context x per-seed bin rates "
        "(core/schedulers/pos_consolidated.py). Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-good-turing",
        action="store_true",
        help="Enable the position-arena Good-Turing scheduler: draws a seed's offset bin by "
        "its Good-Turing discovery probability over edge identity "
        "(core/schedulers/pos_good_turing.py; --good-turing-prior sets the shrinkage). "
        "Implied by --position-arena.",
    )
    fuzz_parser.add_argument(
        "--pos-saliency",
        action="store_true",
        help="Enable the position-arena saliency scheduler: a small numpy net fitted corpus "
        "bytes -> edges, offsets drawn by the input gradient of rare-edge targets "
        "(NEUZZ-style; core/schedulers/pos_saliency.py). Opt-in: NOT implied by "
        "--position-arena or --hail-mary (unmeasured). Joins the arena pool when "
        "--position-arena is on.",
    )
    fuzz_parser.add_argument(
        "--pos-harmonic",
        action="store_true",
        help="Enable the position-arena harmonic scheduler: folds each seed's gain offsets "
        "onto its detected record stride and fits a Fourier-series density over record "
        "phase, so mutations favour the productive field(s) inside a record in every "
        "record. Declines on seeds with no detected stride. Opt-in: NOT implied by "
        "--position-arena; enabled by --hail-mary. Joins the arena pool when "
        "--position-arena is on (core/schedulers/pos_harmonic.py).",
    )
    fuzz_parser.add_argument(
        "--pos-kadane",
        action="store_true",
        help="Enable the position-arena Kadane scheduler: offsets drawn inside the "
        "contiguous run of bins holding the most gains above the seed's pooled gain "
        "rate (core/schedulers/pos_kadane.py). Opt-in: NOT implied by --position-arena "
        "or --hail-mary (unmeasured). Joins the arena pool when --position-arena is on.",
    )
    fuzz_parser.add_argument(
        "--pos-emeans",
        action="store_true",
        help="Enable the position-arena e-means scheduler: offsets drawn from an "
        "EMA-trained 1-D codebook of the offsets that gained (cosine-annealed step, "
        "arXiv:2611.09501; core/schedulers/pos_emeans.py). Opt-in: NOT implied by "
        "--position-arena or --hail-mary (unmeasured). Joins the arena pool when "
        "--position-arena is on.",
    )
    fuzz_parser.add_argument(
        "--pos-emeans-tau",
        type=float,
        default=0.0,
        metavar="TAU",
        help="Dead-slot revival threshold of --pos-emeans: every 5 updates, slots whose "
        "EMA mass is below TAU x the mean are refilled by splitting a mass-weighted donor "
        "(0 = off, the default; the e-means paper uses 0.1). No effect without --pos-emeans.",
    )
    fuzz_parser.add_argument(
        "--pos-learn",
        action="store_true",
        help="Enable the position-arena LearnAFL scheduler: a per-seed mask of bytes "
        "havoc changed without moving the path. Proposes frozen bytes while the mask "
        "changes, mutable ones (frozen restored) once stable; frozen runs feed the "
        "auto-dictionary (core/schedulers/pos_learn.py). Opt-in: NOT implied by "
        "--position-arena or --hail-mary (unmeasured).",
    )
    fuzz_parser.add_argument(
        "--pos-hotspot",
        action="store_true",
        help="Enable the position-arena hotspot scheduler: offsets ranked by how many "
        "unsolved cmplog comparisons their bytes block, hottest first; solved ones "
        "drop out (soksolv hotspot table; core/schedulers/pos_hotspot.py). Needs "
        "cmplog. Opt-in: NOT implied by --position-arena or --hail-mary (unmeasured).",
    )
    fuzz_parser.add_argument(
        "--pos-mutable",
        type=_pos_mutable_arg,
        default=None,
        metavar="SPEC",
        help="Position-arena arm over user-declared byte ranges (hodor bin_fields): "
        "SPEC = NAME@OFFSET:SIZE,... e.g. hdr@0:16,body@0x40:200. An Elo prior, not a "
        "filter. Needs --position-arena; NOT implied by it.",
    )
    fuzz_parser.add_argument(
        "--saliency-targets",
        choices=("gt", "support"),
        default="gt",
        help="With --pos-saliency: how the net's target edges are weighted. gt = Simple "
        "Good-Turing adjusted-count rarity (default); support = plain 1/support.",
    )
    fuzz_parser.add_argument(
        "--position-arena",
        action="store_true",
        help="Elo arbitration over position proposers (sensitivity, TE, phase, MI, "
        "crash-MI, region, burn-front, kl-ducb, canary, round-robin, fibonacci, fractal, context, levy, boundary, "
        "effector, token, chunk, changed, rare-mask, centroid, good-turing, consolidated) with "
        "uniform as the baseline arm, under pos_ keys. Needs --elo; a proposer rated at "
        "or below uniform (or, once running, the pos-canary floor) is logged. Implies "
        "--burn-front, --pos-kl-ducb, --pos-canary, --pos-round-robin, "
        "--pos-fibonacci, --pos-fractal, --pos-cmplog, --pos-lineage, --pos-context, "
        "--pos-levy, --pos-boundary, --pos-effector, --pos-finch, --pos-token, --pos-chunk, "
        "--pos-changed, --pos-rare-mask, --pos-centroid, --pos-good-turing and --pos-consolidated. "
        "Enabled by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--pos-arena-arms",
        type=_pos_arena_arms_arg,
        default=None,
        metavar="ARM[,ARM...]",
        help="Restrict --position-arena to these arms (comma-separated; uniform is always "
        "kept). An arm left out is neither proposed from nor credited, so "
        "'--pos-arena-arms uniform,fractal' is a paired A/B of fractal against uniform, and "
        "listing every arm but one is its leave-one-out ablation. Names: "
        + ", ".join(POSITION_STRATEGY_NAMES)
        + " (hyphens accepted). Default: every arm whose feature is on. "
        "Needs --position-arena and --elo; not touched by --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--exp3-gamma",
        type=float,
        default=0.1,
        help="EXP3 exploration rate in [0,1] (default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--exp4",
        action="store_true",
        help="Enable EXP4 expert-advice bandit over operator categories",
    )
    fuzz_parser.add_argument(
        "--exp4-gamma",
        type=float,
        default=0.1,
        help="EXP4 exploration rate in [0,1] (default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--eps-greedy",
        action="store_true",
        help="Enable epsilon-greedy operator scheduling with annealing",
    )
    fuzz_parser.add_argument(
        "--eps-greedy-epsilon0",
        type=float,
        default=1.0,
        help="Initial epsilon for epsilon-greedy (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--eps-greedy-decay",
        type=float,
        default=0.9995,
        help="Epsilon decay rate per pull (default: 0.9995)",
    )
    fuzz_parser.add_argument(
        "--hierarchical-bandit",
        action="store_true",
        help="Enable hierarchical bandit operator scheduling (category -> operator)",
    )
    fuzz_parser.add_argument(
        "--gp-ucb",
        action="store_true",
        help="Enable GP-UCB operator scheduling with kernel covariance",
    )
    fuzz_parser.add_argument(
        "--gp-length-scale",
        type=float,
        default=1.0,
        help="GP kernel RBF length scale (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--gp-beta",
        type=float,
        default=2.0,
        help="GP-UCB exploration parameter (default: 2.0)",
    )
    fuzz_parser.add_argument(
        "--bo-gp-ucb",
        action="store_true",
        help="Enable Bayesian Optimization GP-UCB with Expected Improvement",
    )
    fuzz_parser.add_argument(
        "--bo-gp-length-scale",
        type=float,
        default=1.0,
        help="BO-GP kernel RBF length scale (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--bo-gp-noise",
        type=float,
        default=0.01,
        help="BO-GP observation noise sigma (default: 0.01)",
    )
    fuzz_parser.add_argument(
        "--ducb",
        action="store_true",
        help=(
            "Enable discounted-UCB operator scheduling (Garivier & Moulines): "
            "exponentially discounted counts and rewards, so an operator whose "
            "yield collapses is re-tried instead of exploited forever"
        ),
    )
    fuzz_parser.add_argument(
        "--ducb-gamma",
        type=float,
        default=None,
        help=(
            "D-UCB discount per pull; effective memory is 1/(1-gamma) pulls "
            "and must stay well above the operator count (default: auto, "
            "memory = 68 pulls x candidate operators)"
        ),
    )
    fuzz_parser.add_argument(
        "--swucb",
        action="store_true",
        help=(
            "Enable sliding-window UCB operator scheduling (Garivier & "
            "Moulines): only the last --swucb-window pulls count"
        ),
    )
    fuzz_parser.add_argument(
        "--swucb-window",
        type=int,
        default=None,
        help="SW-UCB window length in pulls (default: auto, 27 pulls x candidate operators)",
    )
    fuzz_parser.add_argument(
        "--kl-ducb",
        action="store_true",
        help=(
            "Enable KL-UCB variant of discounted UCB operator scheduling: "
            "uses the Bernoulli KL upper bound as the confidence width "
            "instead of the Gaussian form"
        ),
    )
    fuzz_parser.add_argument(
        "--kl-ducb-gamma",
        type=float,
        default=0.9999,
        help="KL-D-UCB discount per pull; effective memory is 1/(1-gamma) pulls (default: 0.9999)",
    )
    fuzz_parser.add_argument(
        "--kl-swucb",
        action="store_true",
        help=(
            "Enable KL-UCB variant of sliding-window UCB operator scheduling: "
            "uses the Bernoulli KL upper bound as the confidence width "
            "instead of the Gaussian form"
        ),
    )
    fuzz_parser.add_argument(
        "--kl-swucb-window",
        type=int,
        default=4000,
        help="KL-SW-UCB window length in pulls (default: 4000)",
    )
    fuzz_parser.add_argument(
        "--cucb",
        action="store_true",
        help=(
            "Enable combinatorial UCB operator scheduling (Chen et al.): "
            "scores the round's whole operator stack as one superarm and "
            "recovers per-operator rates by inclusion contrast, instead of "
            "handing every operator in the stack the same shared outcome"
        ),
    )
    fuzz_parser.add_argument(
        "--cucb-gamma",
        type=float,
        default=0.9995,
        help="CUCB discount per mutation round (default: 0.9995)",
    )
    fuzz_parser.add_argument(
        "--cusum-ucb",
        action="store_true",
        help=(
            "Enable CUSUM-UCB operator scheduling (Liu, Lee & Shroff): "
            "detects abrupt reward shifts via a per-arm CUSUM test and "
            "resets all arms' statistics only when a change is actually "
            "detected, instead of forgetting continuously like D-UCB/SW-UCB"
        ),
    )
    fuzz_parser.add_argument(
        "--cusum-ucb-m",
        type=int,
        default=30,
        help="CUSUM-UCB warm-up pulls per arm before detection starts (default: 30)",
    )
    fuzz_parser.add_argument(
        "--cusum-ucb-epsilon",
        type=float,
        default=0.1,
        help="CUSUM-UCB minimum-detectable mean-shift margin (default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--cusum-ucb-h",
        type=float,
        default=40.0,
        help="CUSUM-UCB decision threshold; lower resets more eagerly (default: 40.0)",
    )
    fuzz_parser.add_argument(
        "--cusum-ucb-xi",
        type=float,
        default=0.6,
        help="CUSUM-UCB exploration constant inside the post-reset UCB width (default: 0.6)",
    )
    fuzz_parser.add_argument(
        "--ducb-auto",
        action="store_true",
        help="D-UCB with memory solved from measured noise and drift: W*=(s2/4d2)^(1/3)",
    )
    fuzz_parser.add_argument(
        "--ms-ucb",
        action="store_true",
        help="Multi-scale UCB: per-arm Lepski choice among 16/64/256-pull memories",
    )
    fuzz_parser.add_argument(
        "--scale-ucb",
        action="store_true",
        help="Two-level multi-scale UCB: mutation scale band (bit..structure), then operator",
    )
    fuzz_parser.add_argument(
        "--fewa",
        action="store_true",
        help=(
            "Enable FEWA operator scheduling (Seznec, Locatelli, Carpentier, "
            "Lazaric & Valko): windowed elimination for arms whose own yield "
            "rots with their own pull count, instead of an environment-wide "
            "shift like D-UCB/CUSUM-UCB"
        ),
    )
    fuzz_parser.add_argument(
        "--fewa-alpha",
        type=float,
        default=0.5,
        help="FEWA confidence-radius constant in B(h)=sqrt(alpha*log(t)/(2h)) (default: 0.5)",
    )
    fuzz_parser.add_argument(
        "--fewa-max-window",
        type=int,
        default=512,
        help="FEWA window-ladder ceiling and per-arm history length (default: 512)",
    )
    fuzz_parser.add_argument(
        "--fpl",
        action="store_true",
        help="Enable Follow Perturbed Leader operator scheduling",
    )
    fuzz_parser.add_argument(
        "--corral",
        action="store_true",
        help="Enable Corral (log-barrier OMD) operator scheduling: "
        "importance-weighted losses with per-arm learning rates. Elo-only, "
        "so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--corral-eta",
        type=float,
        default=0.6,
        help="Corral base learning rate. 0.6 is the measured joint optimum "
        "over 12 and 155 arms; above it the distribution locks onto a single "
        "arm at high arm counts (default: 0.6)",
    )
    fuzz_parser.add_argument(
        "--tsallis",
        action="store_true",
        help="Enable 1/2-Tsallis-INF operator scheduling: best-of-both-worlds "
        "FTRL over importance-weighted losses. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--tsallis-eta",
        type=float,
        default=2.0,
        help="Tsallis-INF learning-rate scale; round t uses eta/sqrt(t). "
        "4.0 locks onto a wrong arm on some seeds (default: 2.0)",
    )
    fuzz_parser.add_argument(
        "--kalman-ts",
        action="store_true",
        help="Enable Kalman-filter Thompson sampling: per-operator drifting "
        "yield with a learned drift rate. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--kalman-ts-q0",
        type=float,
        default=1e-8,
        help="Kalman-TS initial drift variance per round; larger re-explores "
        "neglected operators sooner (default: 1e-8)",
    )
    fuzz_parser.add_argument(
        "--gamma-poisson",
        action="store_true",
        help="Enable Gamma-Poisson Thompson sampling: discounted per-operator "
        "rate posteriors for rare yields. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--gamma-poisson-discount",
        type=float,
        default=0.9998,
        help="Gamma-Poisson evidence retention per round, in (0, 1]; memory "
        "~1/(1-discount) rounds (default: 0.9998)",
    )
    fuzz_parser.add_argument(
        "--ids",
        action="store_true",
        help="Enable Information-Directed Sampling: explores operators by what "
        "a pull teaches, not by P(optimal). Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--ids-samples",
        type=int,
        default=128,
        help="IDS posterior samples per policy solve (default: 128)",
    )
    fuzz_parser.add_argument(
        "--phe",
        action="store_true",
        help="Enable Perturbed-History Exploration: argmax of each operator's "
        "mean after adding Binomial pseudo-rewards. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--phe-a",
        type=float,
        default=1.1,
        help="PHE pseudo-pulls per real pull; regret bound needs > 1 (default: 1.1)",
    )
    fuzz_parser.add_argument(
        "--exp3-ix",
        action="store_true",
        help="Enable EXP3-IX: exponential weights with implicit exploration "
        "(loss / (p + gamma)). Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--exp3-ix-eta-scale",
        type=float,
        default=1.0,
        help="EXP3-IX multiplier on Neu's anytime rate; larger is worse at fuzzing yields "
        "(default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--regret-matching",
        action="store_true",
        help="Enable bandit regret matching+: play operators in proportion to "
        "positive clipped regret. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--regret-matching-mix",
        type=float,
        default=0.1,
        help="Regret matching uniform floor, 0 to below 0.5; under 0.05 it oscillates "
        "(default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--automaton",
        action="store_true",
        help="Enable a linear reward-inaction learning automaton over operators. "
        "Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--automaton-rate",
        type=float,
        default=0.03,
        help="L_R-I learning step, above 0 and at most 1 (default: 0.03)",
    )
    fuzz_parser.add_argument(
        "--ant-colony",
        action="store_true",
        help="Enable MAX-MIN ant colony scheduling: pheromone on operator -> "
        "operator transitions. Elo-only, so pair it with --elo",
    )
    fuzz_parser.add_argument(
        "--ant-colony-rho",
        type=float,
        default=0.05,
        help="Ant colony pheromone evaporation per record, in (0, 1) (default: 0.05)",
    )
    fuzz_parser.add_argument(
        "--fpl-epsilon",
        type=float,
        default=1.0,
        help="FPL perturbation scale; higher = more exploration (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--gradient",
        action="store_true",
        help=(
            "Enable gradient / softmax (Boltzmann) preference bandit for "
            "operators (experimental, off by default, Elo-only -- see "
            "core/schedulers/op_gradient.py for the empirical caveat before "
            "using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--gradient-alpha",
        type=float,
        default=0.05,
        help="Gradient bandit step size for preference updates (default: 0.05)",
    )
    fuzz_parser.add_argument(
        "--gradient-temperature",
        type=float,
        default=1.0,
        help="Initial softmax temperature; higher = more uniform (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--gradient-temp-decay",
        type=float,
        default=0.9995,
        help="Per-pull multiplicative temperature decay (default: 0.9995)",
    )
    fuzz_parser.add_argument(
        "--gradient-min-temperature",
        type=float,
        default=0.05,
        help=(
            "Floor on softmax temperature, NOT on any arm's selection "
            "probability -- see --gradient-floor for that (default: 0.05)"
        ),
    )
    fuzz_parser.add_argument(
        "--gradient-floor",
        type=float,
        default=0.05,
        help=(
            "Uniform probability floor mixed into the gradient bandit's "
            "softmax; without it the policy can collapse to zero residual "
            "exploration and be unable to recover from a regime switch "
            "(default: 0.05)"
        ),
    )
    fuzz_parser.add_argument(
        "--reactive",
        action="store_true",
        help=(
            "Enable the reactive gradient bandit: --gradient plus "
            "success-clocked forgetting and a reward spike guard "
            "(experimental, off by default, Elo-only -- see "
            "core/schedulers/op_reactive.py)"
        ),
    )
    fuzz_parser.add_argument(
        "--reactive-forget",
        type=float,
        default=0.003,
        help="Fraction of every preference dropped per success (default: 0.003)",
    )
    fuzz_parser.add_argument(
        "--reactive-spike",
        type=float,
        default=3.0,
        help="Reward cap as a multiple of the success-reward EMA; 0 disables (default: 3.0)",
    )
    fuzz_parser.add_argument(
        "--whittle",
        action="store_true",
        help=(
            "Enable Whittle-index restless-bandit scheduler for operators "
            "(experimental, off by default, Elo-only -- see "
            "core/schedulers/op_whittle.py for the restless-vs-rested caveat "
            "before using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--whittle-n-states",
        type=int,
        default=5,
        help="Discrete freshness levels per operator arm (default: 5)",
    )
    fuzz_parser.add_argument(
        "--whittle-gamma",
        type=float,
        default=0.95,
        help="Discount factor for the subsidized-MDP value iteration (default: 0.95)",
    )
    fuzz_parser.add_argument(
        "--whittle-passive-decay",
        type=float,
        default=0.0,
        help=(
            "Probability an idle operator drifts one freshness state toward "
            "fatigue per round it is not played -- the restless assumption. "
            "0.0 (default) means rested: only an arm's own pulls move its "
            "state, until the ablation-CSV operator column exists to "
            "measure the real answer"
        ),
    )
    fuzz_parser.add_argument(
        "--whittle-floor",
        type=float,
        default=0.05,
        help=(
            "Uniform-random selection probability mixed in independent of "
            "the index values, guarding against an arm getting stuck in a "
            "fatigued state from early noise and never being revisited "
            "(default: 0.05)"
        ),
    )
    fuzz_parser.add_argument(
        "--whittle-recompute-batch",
        type=int,
        default=25,
        help=(
            "Recompute an arm's Whittle index table only every this many "
            "record() calls against it; one recompute measures ~2.55 ms "
            "(default: 25, same batching idiom as --op-tang-refit-interval)"
        ),
    )
    fuzz_parser.add_argument(
        "--successive-elim",
        action="store_true",
        help="Enable successive-elimination / racing bandit for operators",
    )
    fuzz_parser.add_argument(
        "--successive-elim-delta",
        type=float,
        default=0.1,
        help="SE failure probability for Hoeffding bounds (default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--successive-elim-min-pulls",
        type=int,
        default=3,
        help="Minimum pulls before an arm is eligible for elimination (default: 3)",
    )
    fuzz_parser.add_argument(
        "--successive-elim-reopen",
        type=int,
        default=0,
        help="Re-admit eliminated arms every N pulls; 0 = never (default: 0)",
    )
    fuzz_parser.add_argument(
        "--las-vegas",
        action="store_true",
        default=False,
        help="Enable Las Vegas bandit scheduler with confidence-bound elimination",
    )
    fuzz_parser.add_argument(
        "--las-vegas-delta",
        type=float,
        default=0.05,
        help="Failure probability for Hoeffding bounds (default: 0.05 = 95%% confidence)",
    )
    fuzz_parser.add_argument(
        "--las-vegas-min-pulls",
        type=int,
        default=3,
        help="Minimum pulls before an arm is eligible for elimination (default: 3)",
    )
    fuzz_parser.add_argument(
        "--las-vegas-reopen",
        type=int,
        default=0,
        help="Re-admit eliminated arms every N pulls; 0 = never (default: 0)",
    )
    fuzz_parser.add_argument(
        "--op-katz",
        action="store_true",
        help=(
            "Enable Katz centrality over the operator discovery-transition "
            "graph (experimental, off by default -- see "
            "core/schedulers/op_katz.py for the empirical caveat before "
            "using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-katz-alpha-fraction",
        type=float,
        default=0.85,
        help=("Fraction of 1/spectral_radius(A) to use as Katz's alpha (default: 0.85)"),
    )
    fuzz_parser.add_argument(
        "--op-kuramoto",
        action="store_true",
        help=(
            "Enable Kuramoto phase-coherence bandit over the operator "
            "discovery-transition graph (experimental, off by default -- see "
            "core/schedulers/op_kuramoto.py for what is and isn't established "
            "empirically before using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-kuramoto-k",
        type=float,
        default=1.0,
        help="Kuramoto coupling strength K fed to the stepping ODE (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--op-kuramoto-omega-scale",
        type=float,
        default=1.0,
        help=(
            "Scales an operator's raw success rate into its natural frequency omega (default: 1.0)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-kuramoto-dt",
        type=float,
        default=0.05,
        help="Euler step size for the phase-advance ODE (default: 0.05)",
    )
    fuzz_parser.add_argument(
        "--op-kuramoto-steps-per-batch",
        type=int,
        default=5,
        help="Euler steps run per batched phase advance (default: 5)",
    )
    fuzz_parser.add_argument(
        "--op-kuramoto-recompute-batch",
        type=int,
        default=25,
        help=(
            "Advance phases only every this many record() calls, same "
            "batching idiom as --whittle-recompute-batch/--op-tang-refit-"
            "interval (default: 25)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-tang",
        action="store_true",
        help=(
            "Enable Tang's low-rank recommender over the operator x edge "
            "matrix (experimental, off by default -- see "
            "core/op_edge_tracker.py for the empirical caveat before "
            "using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-tang-rank",
        type=int,
        default=10,
        help="op_tang low-rank approximation rank (default: 10)",
    )
    fuzz_parser.add_argument(
        "--op-tang-refit-interval",
        type=int,
        default=2000,
        help="Executions between op_tang basis refits (default: 2000)",
    )
    fuzz_parser.add_argument(
        "--op-kruskal-count",
        action="store_true",
        help=(
            "Enable Kruskal-count coupling over the operator jump graph "
            "(experimental, off by default -- see "
            "core/schedulers/op_kruskal_count.py for the design and the "
            "same 'unproven arm' caveat op_katz/op_tang carry, before "
            "using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-firefly",
        action="store_true",
        help=(
            "Enable the Firefly Algorithm operator scheduler (FA-Fuzz, "
            "IEEE 2023, ieeexplore.ieee.org/document/10305545): fireflies "
            "-- candidate operator-probability distributions -- move "
            "toward brighter neighbours instead of MOpt's PSO "
            "velocity/inertia (experimental, off by default, Elo-only -- "
            "see core/schedulers/op_firefly.py for the design and the "
            "same 'unproven arm' caveat op_katz/op_tang/op_kruskal_count "
            "carry, before using this on a real campaign)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-tpe",
        action="store_true",
        help=(
            "Enable the categorical Tree-structured Parzen Estimator operator "
            "arm: picks the op maximising l/g, the density ratio between "
            "top-quantile and remaining outcomes (experimental, Elo-only -- "
            "see core/schedulers/op_tpe.py)"
        ),
    )
    fuzz_parser.add_argument(
        "--op-credit",
        action="store_true",
        help=(
            "Enable Thompson sampling over class-deduplicated operator credit: an "
            "operator that finds a 45-edge duplicate chain earns one unit, not 45 "
            "(experimental, off by default; leaves the Elo ballot while the edge-id "
            "stability gate is closed -- see core/schedulers/op_credit.py and the same "
            "'unproven arm' caveat op_tang carries)"
        ),
    )
    fuzz_parser.add_argument(
        "--shaped-reward",
        action="store_true",
        help=(
            "Scale EVERY scheduler's operator reward by the fraction of the round's "
            "new edges that are independent canonical classes: a 45-edge duplicate "
            "chain pays 1/45, not 45 (experimental, off by default; inert while the "
            "edge-id stability gate is closed and on rounds that found no edge -- "
            "see core/schedulers/op_credit.py::shaped_weight). Independent of "
            "--op-credit so the paired A/B moves one variable"
        ),
    )
    fuzz_parser.add_argument(
        "--shaped-reward-floor",
        type=float,
        default=0.0,
        metavar="F",
        help=(
            "Lower clamp on the --shaped-reward factor (default: 0.0, the faithful "
            "form). A long duplicate chain otherwise pays 1/n and a derived-only "
            "round pays 0, which all but deletes that round's reward for every arm; "
            "both are a design bet, so the clamp is a knob a paired run can move. "
            "1.0 disables the shaping without unwiring it"
        ),
    )
    fuzz_parser.add_argument(
        "--continuum-reward",
        action="store_true",
        help=(
            "Scale EVERY scheduler's operator reward by the mean continuum pressure "
            "(core/analyzers/analyzer_navier_stokes.py) of the edges co-hit alongside "
            "a discovery: a round that opens unvisited territory pays close to 1, one "
            "that fills a gap between well-owned edges pays close to 0 (experimental, "
            "off by default; leaves the reward alone on rounds with no discovery or no "
            "neighbourhood to price). Independent of --continuum (which re-ranks "
            "invasion operators instead) and of --shaped-reward/--op-credit (which "
            "price duplication, not location), so a paired run moves one variable"
        ),
    )
    fuzz_parser.add_argument(
        "--bloat-reward",
        action="store_true",
        help="Scale every scheduler's operator reward, on a discovery that grew the input, "
        "by child/parent edges per bit (capped 1, floored 0.1; core/edge_density.py): "
        "operators that add bytes but few edges earn less. Off; unmeasured.",
    )
    fuzz_parser.add_argument(
        "--continuum-reward-floor",
        type=float,
        default=0.0,
        metavar="F",
        help=(
            "Lower clamp on the --continuum-reward factor (default: 0.0, the "
            "faithful form). A discovery in fully-saturated territory otherwise pays "
            "0, which all but deletes that round's reward for every arm; the clamp "
            "is a knob a paired run can move. 1.0 disables the shaping without "
            "unwiring it"
        ),
    )
    fuzz_parser.add_argument(
        "--consolidated-v1",
        "--consolidated",
        action="store_true",
        help=(
            "Enable the consolidated_v1 operator scheduler: Thompson sampling with "
            "a category-shrunk prior and capped evidence. Takes precedence over "
            "every other operator scheduler but consolidated_v2 when Elo is off"
        ),
    )
    fuzz_parser.add_argument(
        "--consolidated-v2",
        action="store_true",
        help=(
            "Enable the consolidated_v2 operator scheduler: consolidated_v1 scored "
            "by an optimistic, tempered Thompson draw. Takes precedence over every "
            "other operator scheduler when Elo is off"
        ),
    )
    fuzz_parser.add_argument(
        "--consolidated-prior",
        choices=[m.value for m in PriorMode],
        default=PriorMode.FIXED.value,
        help=(
            "consolidated_v1/v2 category-prior strength: 'fixed' (4 pseudocounts) or "
            "'blup' (fitted per category from its operators' spread, 1-8). "
            "Default: fixed."
        ),
    )
    fuzz_parser.add_argument(
        "--moss",
        action="store_true",
        help=(
            "Enable MOSS: UCB whose exploration bonus ends at an operator's "
            "fair share of pulls; suited to many low-yield operators"
        ),
    )
    fuzz_parser.add_argument(
        "--moss-gamma",
        type=float,
        default=1.0,
        help="MOSS discount per pull; <1 forgets, for decaying yields (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--bayes-ucb",
        action="store_true",
        help=(
            "Enable Bayes-UCB: rank operators by a high quantile of their Beta "
            "posterior; deterministic, uses format-operator priors"
        ),
    )
    fuzz_parser.add_argument(
        "--contextual",
        action="store_true",
        help=(
            "Enable LinUCB contextual bandit operator scheduling "
            "(per-arm ridge regression over seed features: size, entropy, "
            "format, edge coverage, lineage depth, cmplog availability, "
            "corpus-size percentile, and per-op cost)"
        ),
    )
    fuzz_parser.add_argument(
        "--contextual-alpha",
        type=float,
        default=1.0,
        help="LinUCB exploration weight on the confidence bound (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--contextual-lambda",
        type=float,
        default=1.0,
        help="LinUCB ridge regularization strength (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--c2ucb",
        action="store_true",
        help=(
            "Enable C2UCB contextual combinatorial operator scheduling "
            "(Qin, Chen & Zhu): CUCB's superarm/semi-bandit credit "
            "assignment fused with LinUCB's per-arm seed context. Per-arm "
            "attribution is tracked automatically whenever this or any "
            "other attribution-consuming scheduler is enabled; without it "
            "credit falls back to a context-blind inclusion contrast (see "
            "op_c2ucb.py's module docstring, 'Context dilution')"
        ),
    )
    fuzz_parser.add_argument(
        "--c2ucb-alpha",
        type=float,
        default=1.0,
        help="C2UCB's inner LinUCB exploration weight (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--c2ucb-lambda",
        type=float,
        default=1.0,
        help="C2UCB's inner LinUCB ridge regularization strength (default: 1.0)",
    )
    fuzz_parser.add_argument(
        "--c2ucb-min-out-rounds",
        type=float,
        default=30.0,
        help=(
            "Minimum out-sample round mass before C2UCB's inclusion "
            "contrast is trusted over the global-mean fallback (default: 30.0)"
        ),
    )
    fuzz_parser.add_argument(
        "--overlap-density",
        action="store_true",
        default=False,
        help="Enable FMM-clustered pairwise overlap density in seed selection (boosts novel seeds, penalises redundant ones)",
    )
    fuzz_parser.add_argument(
        "--overlap-mode",
        choices=["modifier", "pareto4d"],
        default="modifier",
        help="How to integrate overlap density: 'modifier' (weight penalty) or 'pareto4d' (4th Pareto dimension) (default: modifier)",
    )
    fuzz_parser.add_argument(
        "--overlap-min-jaccard",
        type=float,
        default=0.25,
        help="Minimum Jaccard similarity for LSH clustering in overlap density (default: 0.25)",
    )
    fuzz_parser.add_argument(
        "--overlap-blend",
        type=float,
        default=0.5,
        help="Blend factor for overlap density weight modifier, 0-1 (default: 0.5)",
    )
    fuzz_parser.add_argument(
        "--poisson-disk-admission",
        action="store_true",
        default=False,
        help="Enable Poisson-disk admission (proactive corpus diversity gate via MinHash LSH)",
    )
    fuzz_parser.add_argument(
        "--poisson-disk-min-jaccard",
        type=float,
        default=0.25,
        help="Minimum Jaccard similarity threshold for Poisson-disk admission (default: 0.25)",
    )
    fuzz_parser.add_argument(
        "--fractal-diversity",
        action="store_true",
        default=False,
        help=(
            "Boost seeds sitting on a fractal Voronoi boundary in the "
            "corpus's content-hash space, as a diversity signal against "
            "mode collapse toward one region of the hash space"
        ),
    )
    fuzz_parser.add_argument(
        "--fractal-diversity-depth",
        type=int,
        default=3,
        help="Fractal layer depth for --fractal-diversity (default: 3)",
    )
    fuzz_parser.add_argument(
        "--fractal-diversity-bonus",
        type=float,
        default=1.3,
        help="Weight multiplier applied to boundary seeds under --fractal-diversity (default: 1.3)",
    )
    fuzz_parser.add_argument(
        "--job-scheduler",
        action="store_true",
        default=False,
        help=(
            "Route maintenance-tick housekeeping (memory pruning, crash/"
            "sanitizer replays, periodic GC) through a single precedence-"
            "aware queue (Lawler's algorithm over lateness) instead of "
            "three independent ad-hoc gates. Off by default: this changes "
            "maintenance-tick cadence (see services/maintenance.py), not "
            "just adds a strategy, so it is opt-in rather than folded into "
            "the existing gates silently."
        ),
    )
    fuzz_parser.add_argument(
        "--secretary",
        action="store_true",
        help="Track secretary-problem stopping ranks for seeds/operators/corpus "
        "(display only; does not reweight or minimize)",
    )
    fuzz_parser.add_argument(
        "--secretary-window",
        type=int,
        default=500,
        help="Sliding window size for secretary quality observations (default: 500)",
    )
    fuzz_parser.add_argument(
        "--secretary-exploration",
        type=float,
        default=0.368,
        help="Exploration fraction threshold for secretary stopping (default: 0.368 = 1/e)",
    )
    fuzz_parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Enable per-byte sensitivity analysis (Lyapunov exponent) for mutation targeting",
    )
    fuzz_parser.add_argument(
        "--influence",
        action="store_true",
        help=(
            "Window influence map: refill 8-byte windows, score the fraction of trace "
            "edges left undetermined (core/analyzers/analyzer_influence.py). Replaces the "
            "per-byte tracker; implies --sensitivity. Opt-in: unmeasured, NOT part of --hail-mary."
        ),
    )
    fuzz_parser.add_argument(
        "--region-profile",
        action="store_true",
        help=(
            "Enable statistical region profiling for mutation targeting "
            "(labels seed windows incompressible/tabular/textual/repetitive "
            "and weights byte selection accordingly)"
        ),
    )
    fuzz_parser.add_argument(
        "--joint-liveness",
        action="store_true",
        help=(
            "Probe pairs of coverage-dead regions together (one byte flipped in each) "
            "and restore the mutation weight of any pair that moves coverage jointly "
            "though neither does alone (core/joint_liveness.py). Only has an effect "
            "with --region-profile. Opt-in: unmeasured, NOT part of --hail-mary."
        ),
    )
    fuzz_parser.add_argument(
        "--byte-interaction",
        action="store_true",
        help=(
            "Second-order sensitivity: probe pairs of the hottest --sensitivity offsets, "
            "find bytes that only move coverage together, and mutate them jointly "
            "(coupled_pair op; core/analyzers/analyzer_interaction.py). Implies "
            "--sensitivity. Opt-in: unmeasured, NOT part of --hail-mary."
        ),
    )
    fuzz_parser.add_argument(
        "--field-hmm",
        action="store_true",
        help=(
            "Segment seeds into fields with a byte HMM decoded by Viterbi; the "
            "hmm_segment op havocs, splices, duplicates or deletes whole fields, and "
            "field starts join the position proposers (core/field_hmm.py). "
            "Opt-in: unmeasured, NOT part of --hail-mary."
        ),
    )
    fuzz_parser.add_argument(
        "--field-hmm-states",
        type=int,
        default=8,
        metavar="K",
        help="Hidden states of the --field-hmm model, 1..256 (default: 8).",
    )
    fuzz_parser.add_argument(
        "--chi2-operator-interval",
        type=int,
        default=0,
        metavar="N",
        help="Run chi-squared operator heterogeneity test every N iterations (0=disabled, default: 0)",
    )
    fuzz_parser.add_argument(
        "--ga",
        action="store_true",
        help="Enable genetic algorithm lifecycle mode",
    )
    fuzz_parser.add_argument(
        "--qea",
        action="store_true",
        help="Enable quantum-inspired evolutionary algorithm (QEA) encoding mode",
    )
    fuzz_parser.add_argument(
        "--mcts",
        action="store_true",
        help="Enable MCTS/UCT seed scheduling over the mutation lineage tree "
        "(implies --lineage; competes as an Elo-arbitrated seed strategy)",
    )
    fuzz_parser.add_argument(
        "--alphabeta",
        action="store_true",
        help="Enable Thompson-sampling descent seed scheduling over the mutation lineage tree "
        "(implies --lineage; competes as a distinct Elo-arbitrated seed strategy)",
    )
    fuzz_parser.add_argument(
        "--fluctuation-theorems",
        action="store_true",
        help="Enable Jarzynski/Crooks fluctuation-theorem diagnostics over mutation "
        "trajectories (speculative; opt-in diagnostics only by default)",
    )
    fuzz_parser.add_argument(
        "--wfc",
        action="store_true",
        help="Enable Wave Function Collapse structural generation (chunk reordering, pixel generation)",
    )
    fuzz_parser.add_argument(
        "--no-kill-children",
        action="store_true",
        help="Do not SIGKILL child process groups on exit. Use when the fuzzer "
        "is embedded, supervised, or run under a debugger; target processes may "
        "then outlive the fuzzer",
    )
    fuzz_parser.add_argument(
        "--path-negation",
        action="store_true",
        help="Concolic path-condition negation: solve for inputs that take the "
        "opposite side of a branch the run actually took (requires --cmplog and z3)",
    )
    fuzz_parser.add_argument(
        "--enable-smt-z3",
        action="store_true",
        help="Enable z3-based SMT solving: arithmetic constraint solving on cmplog pairs "
        "and computed-field repair for WFC output",
    )
    fuzz_parser.add_argument(
        "--mod-solving",
        choices=["heuristic", "trace", "concolic"],
        default="concolic",
        help="Modulo constraint solving mode (requires --enable-smt-z3). "
        "concolic: full constraint model with z3 solver (default); "
        "heuristic: try common divisors on (remainder, 0) pairs; "
        "trace: use PC-correlated DIV/IDIV from static analysis",
    )
    fuzz_parser.add_argument(
        "--smt-query-cap",
        type=_positive_ms_arg,
        default=z3_budget.QUERY_MAX_MS,
        metavar="MS",
        help=f"Longest single z3 query, ms (default: {z3_budget.QUERY_MAX_MS})",
    )
    fuzz_parser.add_argument(
        "--smt-round-budget",
        type=_positive_ms_arg,
        default=z3_budget.ROUND_BUDGET_MS,
        metavar="MS",
        help="z3 wall time all queries of one fuzz round share, ms "
        f"(default: {z3_budget.ROUND_BUDGET_MS})",
    )
    fuzz_parser.add_argument(
        "--ga-pop-size",
        type=int,
        default=200,
        help="GA population size (default: 200)",
    )
    fuzz_parser.add_argument(
        "--ga-gen-size",
        type=int,
        default=500,
        help="Fuzz iterations per GA generation (default: 500)",
    )
    fuzz_parser.add_argument(
        "--ga-elite-frac",
        type=float,
        default=0.1,
        help="GA elite fraction (default: 0.1)",
    )
    fuzz_parser.add_argument(
        "--qea-rotation-angle",
        type=float,
        default=0.05,
        help="QEA rotation gate magnitude; 0.0 disables amplitude feedback "
        "entirely (the zero-coupling endpoint) (default: 0.05)",
    )
    fuzz_parser.add_argument(
        "--qea-strong-bias",
        type=float,
        default=None,
        help="QEA amplitude bias toward a parent's committed bytes; 0.5 is "
        "no bias, i.e. uniform amplitudes (default: ALPHA_STRONG)",
    )
    fuzz_parser.add_argument(
        "--qea-elite-reset",
        type=int,
        default=0,
        metavar="N",
        help="Breed the full QEA population every N generations instead of "
        "carrying elites forward; 0 disables (default: 0)",
    )
    fuzz_parser.add_argument(
        "--qea-correlation",
        action="store_true",
        help="Enable intra-byte coupling: each QEA individual learns an 8x8 "
        "pairwise correlation matrix per byte (Hebbian-updated alongside the "
        "rotation gate) so collapse can bias toward bit combinations that "
        "worked together, not just individually-likely bits. Off by default "
        "-- existing amplitude-only behavior is unchanged either way.",
    )
    fuzz_parser.add_argument(
        "--qea-correlation-delta",
        type=float,
        default=0.02,
        help="Per-pair coupling learning rate when --qea-correlation is set (default: 0.02)",
    )
    fuzz_parser.add_argument(
        "--qea-correlation-max",
        type=float,
        default=2.0,
        help="Clip magnitude for a single coupling entry when "
        "--qea-correlation is set (default: 2.0)",
    )
    fuzz_parser.add_argument(
        "--qea-correlation-sweeps",
        type=int,
        default=3,
        help="Gibbs sweeps per correlated collapse when --qea-correlation "
        "is set; more sweeps mix closer to the joint distribution's "
        "stationary point at proportionally higher cost (default: 3)",
    )
    fuzz_parser.add_argument(
        "--qea-cooling",
        action="store_true",
        help="Enable algorithmic cooling: decay the rotation gate's step "
        "angle across generations instead of holding it constant, so "
        "search takes larger steps early and smaller ones as the "
        "population settles. Anchored to --qea-elite-reset's cycle -- Δθ "
        "resets to full strength at every elite reset -- so cooling and "
        "resets cooperate instead of one flattening the other; with "
        "--qea-elite-reset=0 the decay instead runs against the raw "
        "generation count for the rest of the session. Off by default -- "
        "existing constant-angle behavior is unchanged either way.",
    )
    fuzz_parser.add_argument(
        "--qea-cooling-decay",
        type=float,
        default=0.98,
        help="Per-generation multiplicative decay applied to the rotation "
        "angle when --qea-cooling is set (default: 0.98)",
    )
    fuzz_parser.add_argument(
        "--qea-cooling-min-angle",
        type=float,
        default=0.005,
        help="Floor (radians) the rotation angle never decays past when "
        "--qea-cooling is set (default: 0.005)",
    )
    fuzz_parser.add_argument(
        "--ga-crossover-rate",
        type=float,
        default=0.7,
        help="GA crossover probability (default: 0.7)",
    )
    fuzz_parser.add_argument(
        "--ga-mutation-rate",
        type=float,
        default=0.3,
        help="GA mutation probability (default: 0.3)",
    )
    fuzz_parser.add_argument(
        "--ga-tournament-size",
        type=int,
        default=3,
        help="GA tournament selection size (default: 3)",
    )
    fuzz_parser.add_argument(
        "--ga-speciation-threshold",
        type=float,
        default=0.3,
        help="MinHash Jaccard threshold for species grouping (default: 0.3)",
    )
    fuzz_parser.add_argument(
        "--target-functions",
        dest="target_functions",
        nargs="+",
        default=None,
        metavar="FUNC",
        help="Target functions for directed fuzzing — names, hex addresses, "
        "or file.c:line (via DWARF). Note: use --target-functions (not the "
        "positional 'targets' binary list).",
    )
    fuzz_parser.add_argument(
        "--prove-dead",
        action="store_true",
        help="With --target-functions: drop targets statically proven unreachable "
        "(no call/jump/address-reference path from entry, exports or address-taken "
        "functions; core/deadness.py). Unknown keeps the target. Not in --hail-mary "
        "until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--waypoints",
        action="store_true",
        help="With --target-functions: race the target's ICFG dominator chain from main; "
        "seeds are stratified by the deepest waypoint reached, the active stratum's energy "
        "doubles while the window's min distance sets records (core/waypoints.py). Not in "
        "--hail-mary until it wins its A/B.",
    )
    fuzz_parser.add_argument(
        "--gate-bonus",
        type=float,
        default=0.0,
        metavar="X",
        help="Directed mode only (requires --target-functions): discount "
        "the AFLGo harmonic-BFS distance of blocks that *dominate* a "
        "target block (mandatory control-flow gates — every path to the "
        "target crosses them, per core/dominators.py) by this fraction, "
        "in [0, 1]. 0.0 (default) reproduces exact prior BFS-only "
        "distances. Experimental — not yet A/B-validated against a real "
        "target; see docs/handover/handover_dominator_gate_2026-09-15.md. "
        "Not force-enabled by --hail-mary (inert without --target-functions, "
        "and unvalidated — see the comment above _HAIL_MARY_FLAGS).",
    )
    fuzz_parser.add_argument(
        "--distance-metric",
        choices=[m.value for m in DistanceMetric],
        default=DistanceMetric.HARMONIC.value,
        help="Directed mode only (requires --target-functions): in-function "
        "block fitness. 'harmonic' (default): AFLGo harmonic CFG distance. "
        "'reach-prob': SelectFuzz reaching probability (mean over successors), "
        "scored as -log2 P. 'likelihood': harmonic distance with edges "
        "weighted -log2(1/outdeg) bits (Dijkstra). Unmeasured; not in --hail-mary.",
    )
    fuzz_parser.add_argument(
        "--anneal-budget",
        type=int,
        default=0,
        metavar="N",
        help="Annealing budget in iterations (0=no annealing, default). "
        "Temperature decays linearly from 1.0 to 0.1 over N iterations.",
    )
    fuzz_parser.add_argument(
        "--boltzmann",
        action="store_true",
        default=False,
        help="Boltzmann seed selection: P(seed) ∝ exp(-E/T) with E=log(fuzz_count+1). "
        "Requires --anneal-budget > 0.",
    )
    fuzz_parser.add_argument(
        "--tang",
        action="store_true",
        default=False,
        help="Tang quantum-inspired low-rank seed scheduling (arXiv:1807.04271): adds a "
        "'tang' Elo seed arm scoring seeds by the l2 mass of their rank-k coverage row. "
        "OFF by default and measured to add nothing over total hit volume -- see "
        "docs/handover/handover_done_2026-09-06.md §14 before enabling.",
    )
    fuzz_parser.add_argument(
        "--tang-rank",
        type=int,
        default=10,
        help="Rank of the Tang low-rank approximation (default: 10).",
    )
    fuzz_parser.add_argument(
        "--tang-refit-interval",
        type=int,
        default=2000,
        help="Executions between Tang low-rank refits (default: 2000).",
    )
    fuzz_parser.add_argument(
        "--tang-mode",
        choices=("tang", "frontier", "residual"),
        default="tang",
        help="Tang seed score: 'tang' (paper), 'frontier' (inverted, anti-predictive), or "
        "'residual' (paper's score with the popularity direction v1 removed; "
        "docs/TODO.md r1_tang). Default: tang.",
    )
    fuzz_parser.add_argument(
        "--kruskal-count",
        action="store_true",
        default=False,
        help="Kruskal-count seed scheduling: adds a 'kruskal_count' Elo seed arm scoring "
        "seeds by how fast byte-driven walkers couple, then recombining the anchor with "
        "a donor along the coupled trajectory. OFF by default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--entropy-kl",
        action="store_true",
        default=False,
        help="Entropy-KL seed scheduling: adds an 'entropy_kl' Elo seed arm scoring seeds "
        "by the KL divergence of their byte distribution from the corpus's pooled one, so "
        "a seed carrying byte patterns the corpus barely has gets picked more. OFF by "
        "default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--entropy-zscore",
        action="store_true",
        default=False,
        help="Entropy z-score seed scheduling: adds an 'entropy_zscore' Elo seed arm "
        "weighting seeds by their byte entropy expressed as a z-score against the corpus's "
        "own mean and spread, self-calibrating instead of using SeedScorer's fixed 25/62/93 "
        "breakpoints. OFF by default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--entropy-zscore-target",
        type=float,
        default=0.0,
        help="Z-score the --entropy-zscore arm peaks at (default 0.0, seeds typical for "
        "this corpus). Positive chases the high-entropy tail, negative the sparse one.",
    )
    fuzz_parser.add_argument(
        "--entropic-seed",
        action="store_true",
        default=False,
        help="libFuzzer -entropic seed scheduling: adds an 'entropic' Elo seed arm "
        "(first in the fallback chain without --elo) weighting each seed by the "
        "smoothed entropy of the rare edges its mutants hit. Not --schedule entropic. "
        "OFF by default.",
    )
    fuzz_parser.add_argument(
        "--edge-clusters",
        action="store_true",
        default=False,
        help="Count edge rarity per incidence class (edges every seed hits together) "
        "instead of per edge, and boost seeds one branch from a rare class of a "
        "near-duplicate cluster. Applies to the seed picker's rare bonus, honggfuzz "
        "rare-edge energy and subsumption weight. OFF by default.",
    )
    fuzz_parser.add_argument(
        "--cluster-jaccard",
        type=float,
        default=CLUSTER_JACCARD,
        metavar="J",
        help="Edge-cluster threshold in (0, 1] for --edge-clusters and --pos-centroid: "
        "a class joins a cluster leader at Jaccard >= J. Higher -> more, tighter "
        f"clusters (more centroids, fewer gaps). Default {CLUSTER_JACCARD}.",
    )
    fuzz_parser.add_argument(
        "--good-turing-seed",
        action="store_true",
        default=False,
        help="Good-Turing seed scheduling: adds a 'good_turing' Elo seed arm (after "
        "'entropic' in the fallback chain without --elo) weighting each seed by the "
        "estimated probability its next mutant hits an edge none of its earlier mutants "
        "hit (Q1/T, shrunk toward the campaign rate). OFF by default.",
    )
    fuzz_parser.add_argument(
        "--good-turing-prior",
        type=float,
        default=20.0,
        help="Pseudo-executions pulling each --good-turing-seed estimate toward the "
        "campaign-wide rate (default 20).",
    )
    fuzz_parser.add_argument(
        "--good-turing-estimator",
        choices=GOOD_TURING_ESTIMATORS,
        default="gt",
        help="Estimator behind --good-turing-seed: gt = Q1/T missing mass (default), chao = "
        "Chao-Jost bias-corrected, gtoul = Good-Toulmin forecast of new edges per exec over "
        "the next --good-turing-horizon * T execs from Q1..Q8 (not a probability; "
        "discounts doubletons). See core/schedulers/seed_good_turing.py.",
    )
    fuzz_parser.add_argument(
        "--good-turing-horizon",
        type=float,
        default=GOOD_TOULMIN_HORIZON,
        help="Forecast span of --good-turing-estimator gtoul as a fraction of a seed's "
        "executions, above 0 and at most 1 (default 0.5; the series oscillates at 1).",
    )
    fuzz_parser.add_argument(
        "--entropy-deviation",
        action="store_true",
        default=False,
        help="Entropy-deviation seed scheduling: adds an 'entropy_deviation' Elo seed arm "
        "weighting seeds by how far their byte entropy deviates from the corpus mean "
        "(see docs/handover/handover_entropy_seed_schedulers_2026-09-19.md §1). OFF by "
        "default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--entropy-loo",
        action="store_true",
        default=False,
        help="Entropy leave-one-out seed scheduling: adds an 'entropy_loo' Elo seed arm "
        "weighting seeds by how much pooled corpus byte-entropy drops without them "
        "(docs/handover/handover_entropy_seed_schedulers_2026-09-19.md §5). OFF by "
        "default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--content-novelty-seed",
        action="store_true",
        default=False,
        help="Content-novelty seed scheduling: adds a 'content_novelty' Elo seed arm "
        "weighting seeds by PCA content-space distance (T2 + Q) rank "
        "(docs/handover/handover_content_density_port_2026-12-14.md). OFF by default; "
        "not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--dict-thompson",
        action="store_true",
        default=False,
        help="Pick dictionary tokens by Thompson sampling: one p ~ Dirichlet(1 + wins) "
        "per round, wins = rounds a token was in when coverage grew. OFF by default.",
    )
    fuzz_parser.add_argument(
        "--pool-drift",
        action="store_true",
        default=False,
        help="Diagnostic: corpus byte drift vs the seed set (dH, JS, novel mass, "
        "I(seed; byte)) in the status line and report. OFF by default.",
    )
    fuzz_parser.add_argument(
        "--entropy-gradient",
        action="store_true",
        default=False,
        help="Entropy-gradient seed scheduling: adds an 'entropy_gradient' Elo seed arm "
        "weighting seeds by an EWMA of how much pooled corpus byte-entropy their direct "
        "children have recently contributed (see "
        "docs/handover/handover_entropy_seed_schedulers_2026-09-19.md §4). OFF by "
        "default; not yet A/B validated.",
    )
    fuzz_parser.add_argument(
        "--entropy-gradient-decay",
        type=float,
        default=0.98,
        help="Per-admission multiplicative decay on the --entropy-gradient arm's stored "
        "credit (default 0.98). Lower values forget unproductive parents faster.",
    )
    fuzz_parser.add_argument(
        "--strata",
        action="store_true",
        default=False,
        help="Strata seed scheduling: adds a 'strata' Elo seed arm that Thompson-samples a "
        "rare edge family (id >> ctx bits) and picks a seed within it by edge rarity. Abstains "
        "on uninstrumented builds. OFF by default; not yet A/B validated -- see "
        "core/schedulers/seed_strata.py.",
    )
    fuzz_parser.add_argument(
        "--op-strata",
        action="store_true",
        default=False,
        help="Stratified Thompson operator arm over (op, edge family) cells, partially pooled "
        "per operator (experimental, Elo-only -- see core/schedulers/op_strata.py).",
    )
    fuzz_parser.add_argument(
        "--op-stride",
        action="store_true",
        default=False,
        help="Stride operator arm: deterministic share by posterior mean of success "
        "(experimental, Elo-only -- see core/schedulers/op_stride.py).",
    )
    fuzz_parser.add_argument(
        "--op-p2c",
        action="store_true",
        default=False,
        help="Power-of-two-choices operator arm: two uniform draws, higher posterior mean "
        "wins (experimental, Elo-only -- see core/schedulers/op_p2c.py).",
    )
    fuzz_parser.add_argument(
        "--op-hrrn",
        action="store_true",
        default=False,
        help="Highest-response-ratio-next operator arm: picks max 1 + wait x posterior mean, so low-yield operators age instead of starving (experimental, Elo-only -- see core/schedulers/op_hrrn.py).",
    )
    fuzz_parser.add_argument(
        "--op-qlearn",
        action="store_true",
        default=False,
        help="Q-learning operator arm: learns which operator pays after the last one (state = last op), epsilon-greedy (experimental, Elo-only -- see core/schedulers/op_qlearn.py).",
    )
    fuzz_parser.add_argument(
        "--op-tabu",
        action="store_true",
        default=False,
        help="Tabu-search operator arm: best posterior mean among operators not picked in the last few selections (experimental, Elo-only -- see core/schedulers/op_tabu.py).",
    )
    fuzz_parser.add_argument(
        "--op-hill-climb",
        action="store_true",
        default=False,
        help="Hill-climbing operator arm: holds one operator, moves to a random neighbour when its posterior mean is higher or on a random restart (experimental, Elo-only -- see core/schedulers/op_hill_climb.py).",
    )
    fuzz_parser.add_argument(
        "--op-pair-cover",
        action="store_true",
        default=False,
        help="Pair-coverage operator arm: tries every (previous op, next op) pair, then Thompson-samples the pair posterior shrunk toward the op's marginal (experimental, Elo-only -- see core/schedulers/op_pair_cover.py).",
    )
    fuzz_parser.add_argument(
        "--op-good-turing",
        action="store_true",
        default=False,
        help="Per-operator Good-Turing operator arm: picks by shrunk Q1/T, the chance an "
        "operator's next execution hits an edge none of its earlier ones hit; prior shared "
        "with --good-turing-prior (experimental, Elo-only -- see "
        "core/schedulers/op_good_turing.py).",
    )
    fuzz_parser.add_argument(
        "--op-genetic",
        action="store_true",
        default=False,
        help="Genetic operator arm: evolves short operator plans (population 64, top-4 "
        "elites, single-point crossover + point mutation; fitness = the plan's mean "
        "realized reward) instead of single ops (experimental, Elo-only -- see "
        "core/schedulers/op_genetic.py).",
    )
    fuzz_parser.add_argument(
        "--seed-residual",
        action="store_true",
        default=False,
        help="Residual seed scheduling: adds a 'residual' Elo seed arm scoring each seed by "
        "its incidence mass (sum of 1/owners over deduplicated edge classes) AFTER regressing "
        "out the rank of its total hits, so it ranks what hit volume does not explain. "
        "Abstains while the edge-id stability probe or the instrumentation check fails, and "
        "logs its own falsification (partial correlation against volume) at every refit. OFF "
        "by default; not yet A/B validated -- see core/schedulers/seed_residual.py.",
    )
    fuzz_parser.add_argument(
        "--confirm-novelty",
        action="store_true",
        default=False,
        help=(
            "Rerun an input once when it reports new coverage and keep only the edge ids that "
            "reproduce. An execution can report ids no later run of the same input reproduces "
            "(handover F2: ~6.5%% of executions, 12-18%% of 'new coverage' successes and most "
            "singleton edges on the default path), and every rarity-based scheduler and every "
            "operator reward reads them. Costs one extra execution per new-coverage event. OFF by "
            "default; not yet A/B validated -- see docs/handover/"
            "handover_strata_schedulers_2026-09-19.md and core/novelty_confirm.py."
        ),
    )
    fuzz_parser.add_argument(
        "--priming-check",
        action="store_true",
        default=False,
        help=(
            "Revizor priming check (implies --confirm-novelty): rerun the unchanged parent seed "
            "after a novel mutant; new edge ids the parent also hits came from leftover state, "
            "not the mutant's bytes, and are withdrawn. One extra execution per new-id event. "
            "OFF by default; not yet A/B validated -- see core/novelty_confirm.py."
        ),
    )
    fuzz_parser.add_argument(
        "--cov-retry",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Stable-only admission (Jackalope -coverage_retry; implies --confirm-novelty): rerun "
            f"an input N times (max {COV_RETRY_MAX}) when it reports new coverage and keep only the edge ids "
            "every run hit. Ids that flicker are withdrawn and counted as flaky. With "
            "--trim-new-coverage, cuts are compared on the stable ids, so a flickering edge in "
            "the base run no longer blocks a good cut. Costs N extra executions per "
            "new-coverage event (and N per trimmed seed). 0 = off (default); not yet A/B "
            "validated -- see core/novelty_confirm.py."
        ),
    )
    fuzz_parser.add_argument(
        "--antifuzz-evade",
        action="store_true",
        default=False,
        help=(
            "LD_PRELOAD a shim that neutralises AntiFuzz (USENIX Sec '19) hardening on "
            "binary-only targets: fakes the self-ptrace anti-debug check (§4.2) so the "
            "target does not exit under the fuzzer's own tracer, and drops sleep/usleep/"
            "nanosleep delays on malformed inputs (§4.3). Per-behaviour opt-out via "
            "ANTIFUZZ_EVADE_PTRACE=0 / ANTIFUZZ_EVADE_SLEEP=0. OFF by default."
        ),
    )
    fuzz_parser.add_argument(
        "--ecofuzz",
        action="store_true",
        default=False,
        help="EcoFuzz seed selection: energy = reward_prob / cost, where "
        "reward_prob=(coverage_edges+1)/(fuzz_count+2) and cost is the "
        "cost-ledger's effective_fuzz_count. Weighs new-edge reward against "
        "observed execution cost instead of Boltzmann's pure pick-count rarity.",
    )
    fuzz_parser.add_argument(
        "--ecofuzz-mc-penalty-multiplier",
        type=float,
        default=None,
        help="Extra shrink for a seed whose marginal cost (execs spent per "
        "new edge, between the last two --ecofuzz picks) exceeds this "
        "multiple of the population-average marginal cost, on top of the "
        "ordinary EcoFuzz energy. Unset by default -- --ecofuzz alone is "
        "unaffected either way.",
    )
    fuzz_parser.add_argument(
        "--metropolis",
        action="store_true",
        default=False,
        help="Metropolis corpus admission: accept non-improving inputs with P=exp(-ΔE/T). "
        "Requires --anneal-budget > 0.",
    )
    fuzz_parser.add_argument(
        "--crash-explore",
        action="store_true",
        default=False,
        help="Crash exploration (AFL -C): seed with crashing inputs; keep only "
        "mutants that still crash on a new path. Compare variants' fault addresses "
        "to judge exploitability.",
    )
    fuzz_parser.add_argument(
        "--novel-crash-reward",
        action="store_true",
        default=False,
        help="Only a crash that would be saved (a new signature) counts as an "
        "operator success and an Elo crash win; repeats of a known bug do not. "
        "Default: every crash counts. A/B pending (docs/AB_PENDING.md).",
    )
    fuzz_parser.add_argument(
        "--uninit-probe",
        action="store_true",
        default=False,
        help="Re-run each new corpus entry under two heap fill bytes (ASAN "
        "malloc_fill_byte + glibc MALLOC_PERTURB_); output that differs is an "
        "uninitialized-memory leak, saved as crashes/uninit_<hash>. 3 extra execs "
        "per admission; executables only.",
    )
    fuzz_parser.add_argument(
        "--i2s-fixpoint",
        action="store_true",
        default=False,
        help="Iterate input-to-state patching on each new corpus entry until the "
        "input is self-consistent (fixed point) or cycles; queue the fixed point "
        "or every cycle member. Solves chained/self-covering checksum and length "
        "fields one Redqueen patch cannot. Up to --i2s-fixpoint-iters execs per "
        "admission; needs cmplog.",
    )
    fuzz_parser.add_argument(
        "--i2s-fixpoint-iters",
        type=int,
        default=8,
        metavar="N",
        help="Probe budget per --i2s-fixpoint search (default: 8).",
    )
    fuzz_parser.add_argument(
        "--impossible-prune",
        action="store_true",
        default=False,
        help="Impossible-differential pruning of redqueen patches: drop a patch "
        "that rewrites bytes an earlier passed compare pinned (miss in the middle), "
        "or that was applied without moving its compare; remember both per seed. "
        "Needs cmplog.",
    )
    fuzz_parser.add_argument(
        "--affine-mod",
        action="store_true",
        default=False,
        help="Solve (a*x + b) %% m == t compares: on each new corpus entry, find the "
        "input field behind an unsatisfied compare whose operands are not in the "
        "input, fit a, b, m from unit-step probes, and queue the field values that "
        "satisfy it. Fails closed on maps that are not affine mod m. Up to "
        "--affine-mod-execs execs per admission; needs cmplog.",
    )
    fuzz_parser.add_argument(
        "--affine-mod-execs",
        type=int,
        default=AFFINE_MOD_EXECS,
        metavar="N",
        help=f"Probe budget per --affine-mod search (default: {AFFINE_MOD_EXECS}).",
    )
    fuzz_parser.add_argument(
        "--derived-cmp",
        action="store_true",
        default=False,
        help="--affine-mod plus operand maps Redqueen cannot patch: GF(2)-affine "
        "(parity, syndromes), GF(2) degree 2 (<= 16-bit fields), polynomial mod 2^k "
        "(x*x + 3*x), additive (byte sums, weighted checksums) and per-byte "
        "maps into string compares (strcmp(rot13(x), ...)). Screens 64 bytes; shares "
        "--affine-mod-execs; needs cmplog.",
    )
    fuzz_parser.add_argument(
        "--fox-newton",
        action="store_true",
        default=False,
        help="FOX secant step (fox_newton op): fit each integer compare's operand "
        "against the input field two logged runs changed, and write the field value "
        "that lands it on an unreached side of the constant. No extra execs; "
        "needs cmplog.",
    )
    fuzz_parser.add_argument(
        "--mc-elite-frac", type=float, default=0.1, help="CEM elite fraction (default: 0.1)"
    )
    fuzz_parser.add_argument(
        "--mc-refit-int", type=int, default=1000, help="CEM refit interval (default: 1000)"
    )
    fuzz_parser.add_argument(
        "--mc-decay-interval",
        type=int,
        default=100,
        help="Bandit decay interval: apply arm_decay every N calls (default: 100)",
    )
    fuzz_parser.add_argument(
        "--mc-arm-decay",
        type=float,
        default=0.999,
        help="Bandit evidence retention per decay tick, in (0, 1]; posteriors move "
        "toward their prior by this factor (default: 0.999)",
    )
    fuzz_parser.add_argument(
        "--stats-file", default=None, help="Save stats to JSON file periodically"
    )
    fuzz_parser.add_argument(
        "--stats-interval", type=int, default=1000, help="Stats dump interval (default: 1000)"
    )
    fuzz_parser.add_argument(
        "--stack-heartbeat",
        nargs="?",
        const="__auto__",
        metavar="FILE",
        default=None,
        help=(
            "Write the main-thread Python stack to FILE every few seconds "
            "(default: <corpus>/.fuzz_stack.txt). Since SIGKILL (kill -9) is "
            "uncatchable, the last stack file shows where the fuzzer was "
            "executing. A live trace is also available any time via "
            "`kill -USR1 <pid>`, and SIGTERM/SIGINT dump the stack by default."
        ),
    )
    fuzz_parser.add_argument(
        "--coverage-report",
        default=None,
        metavar="FILE",
        help="Dump edge coverage map to JSON file on exit",
    )
    fuzz_parser.add_argument(
        "--auto-timeout", action="store_true", help="Auto-tune timeout by probing target at startup"
    )
    # cmplog (comparison tracing via LD_PRELOAD memcmp/strcmp/memchr interception)
    # is always enabled by default; _detect_cmplog() identifies instrumented
    # targets reliably, so making the user remember the flag cost coverage for no
    # reason. --no-cmplog-fifo-sink disables the FIFO drain mode instead of
    # disabling cmplog entirely.
    fuzz_parser.add_argument(
        "--touched-scan",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Read each execution's live edges from the shim's touched-slot "
            "bitmap instead of walking the whole edge table. Pays off on "
            "large maps (measured: slower at 8192 entries, 2.4x at 65536, "
            "8x at 262144 for a sparse run); needs a target built with a "
            "shim that has the bitmap, else it silently scans the table as "
            "before. Costs one atomic OR per newly live edge in the target. "
            "Default: on from 65536 entries; this flag forces it on."
        ),
    )
    fuzz_parser.add_argument(
        "--no-touched-scan",
        dest="touched_scan",
        action="store_const",
        const=False,
        help="Always walk the edge table, even on large maps (see --touched-scan).",
    )
    fuzz_parser.add_argument(
        "--touched-atomic",
        dest="touched_atomic",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Set the touched-slot bitmap bit with an atomic OR once the target "
            "has a second thread (the shim's default; plain while single-threaded). Only matters with --calibrate-stability or "
            "--touched-scan, which allocate the bitmap; passed to the shim "
            "as __AFL_TOUCHED_ATOMIC=1 at attach."
        ),
    )
    fuzz_parser.add_argument(
        "--no-touched-atomic",
        dest="touched_atomic",
        action="store_const",
        const=False,
        default=None,
        help=(
            "Set the touched-slot bitmap bit with a plain OR even with threads. "
            "The default is already plain while single-threaded; this only "
            "helps without glibc's __libc_single_threaded (glibc < 2.32, musl). "
            "Unsafe for a threaded target: a threaded one can lose a bit, i.e. a false unstable edge or a "
            "missed edge in --touched-scan. Passed to the shim as "
            "__AFL_TOUCHED_ATOMIC=0 at attach."
        ),
    )
    fuzz_parser.add_argument(
        "--ctx-sensitive",
        dest="ctx_sensitive",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Use the shim's call-stack context term in edge ids, whatever the "
            "build's default: a target built with -D__AFL_CTX_SENSITIVE=0 "
            "switches to context hashing (8 bits unless built with another "
            "-D__AFL_CTX_BITS) but needs -fno-omit-frame-pointer to mean "
            "anything. Passed to the shim as __AFL_CTX_SENSITIVE=1."
        ),
    )
    fuzz_parser.add_argument(
        "--no-ctx-sensitive",
        dest="ctx_sensitive",
        action="store_const",
        const=False,
        default=None,
        help=(
            "Drop the call-stack context term for this run without rebuilding: "
            "edge ids become prev_loc ^ cur_loc and the per-edge frame walk is "
            "skipped (about 20%% of exec time on ffmpeg_read 9.0.2). Map sizing, "
            "ASLR handling and the resume contract follow. Corpus state written "
            "with context on will not resume under this flag. Passed to the shim "
            "as __AFL_CTX_SENSITIVE=0."
        ),
    )
    fuzz_parser.add_argument(
        "--alloc-sizes",
        action="store_true",
        help=(
            "Count each log2 allocation-size class as an edge, so an input that "
            "reaches a new allocation size is new coverage (MemLock-style). "
            "Needs a sanitizer allocator (ASAN/MSAN/TSAN build); inert otherwise. "
            "In-process, only the guarded target thread's allocations count. "
            "Passed to the shim as __AFL_ALLOC_SIZES=1."
        ),
    )
    fuzz_parser.add_argument(
        "--shared-virgin",
        action="store_true",
        help=(
            "Multi-target only: judge novelty against one virgin map shared by "
            "every target instead of one per target. An edge id (or hit-count "
            "bucket) seen through any target is then old for all, so coverage "
            "of code several harnesses share is rewarded once. Edge ids are "
            "salted per binary: for unrelated binaries this changes ~0.2-1%% "
            "of ids (chance collisions), and those collisions are masked "
            "across targets. Per-target edge counts, and so the scheduler "
            "weights, are unchanged. Default: one virgin map per target."
        ),
    )
    fuzz_parser.add_argument(
        "--calibrate-stability",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Re-run each newly accepted seed N times and mask edges that do "
            "not reproduce (nondeterministic: ASLR, time, uninitialized "
            "memory). 0 disables. Use 8: measured against a target with "
            "known-unstable edges, N=3 recovers the full unstable set only "
            "35%% of the time and misses it entirely 6%% of the time, while "
            "N=8 recovers it 87%% of the time. See "
            "docs/sweeps/synthetic_target_ground_truth_2026-08-19.md. "
            "Costs N extra executions per accepted seed."
        ),
    )
    fuzz_parser.add_argument(
        "--no-forkserver",
        dest="forkserver",
        action="store_false",
        default=True,
        help=(
            "Disable the C forkserver on the default execution path, falling back to "
            "posix_spawn per execution. On by default; the forkserver replaces a full "
            "ELF load + dynamic linker + libc init per exec with a fork from an "
            "already-loaded process."
        ),
    )
    fuzz_parser.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        default=True,
        help=(
            "Disable the AFL-style deterministic stage (bitflip/byte-flip/arithmetic/"
            "interesting-value sweep) for favored seeds before havoc. On by default; "
            "a full pass costs 8*len(seed) execs per favored seed."
        ),
    )
    fuzz_parser.add_argument(
        "--no-cmplog",
        dest="no_cmplog",
        action="store_true",
        help=(
            "Turn comparison tracing off for this run. Cmplog is on by default and every "
            "trace-cmp callback in the target then hashes, dedups and logs its operands "
            "(tens of ns each, millions per exec on a large target such as ffmpeg), so "
            "raw exec speed can be dominated by the hooks. With this flag no cmplog "
            "collector or FIFO is created and the hooks reduce to a cheap disabled check "
            "(about 5 ns each), but redqueen/input-to-state mutation, --pos-cmplog, "
            "--compcov-level, --cmp-prune-const and --enable-smt-z3 lose their data "
            "source. Use it to measure the hook cost or to fuzz targets where raw speed "
            "matters more than solving comparisons."
        ),
    )
    fuzz_parser.add_argument(
        "--cmplog",
        dest="no_cmplog",
        action="store_false",
        default=argparse.SUPPRESS,
        help=(
            "Explicitly turn comparison tracing on. It already is by default, so alone this "
            "changes nothing; it exists to override --no-cmplog (last one on the command line "
            "wins) and the cmplog-off that --lightweight applies. Under --lightweight only the "
            "collector is re-enabled: the LITE round still skips cmplog mining, so "
            "redqueen/input-to-state mutation stays idle there."
        ),
    )
    fuzz_parser.add_argument(
        "--cmplog-max-tokens",
        type=int,
        default=0,
        help="Max unique cmplog operand tokens (default 10000, 0=default)",
    )
    fuzz_parser.add_argument(
        "--cmplog-max-pairs",
        type=int,
        default=0,
        help="Max unique cmplog operand pairs (default 5000, 0=default)",
    )
    fuzz_parser.add_argument(
        "--cmplog-workdir",
        type=str,
        default=None,
        help="Directory for cmplog runtime log files (default ~/.cache/fuzzer_cmplog)",
    )
    fuzz_parser.add_argument(
        "--cmplog-fifo-sink-size",
        type=int,
        default=None,
        help="Maximum size in bytes of the FIFO buffer (default 8 MB). Set to 0 for unlimited.",
    )
    fuzz_parser.add_argument(
        "--cmplog-fifo-sink",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use a FIFO (named pipe) for cmplog output instead of a regular file. "
            "The FIFO is drained continuously by a background thread, so the cmplog "
            "shim never blocks on write and the collector never needs to truncate/rotate. "
            "Avoids the init-order bug where the shim's constructor runs before _CMPLOG_OUT "
            "is set, and the unbounded-file growth that comes with high-comparison targets. "
            "Per-drain read counts are logged only with --debug."
        ),
    )
    fuzz_parser.add_argument(
        "--compcov-level",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help=(
            "Fold byte-level comparison-progress feedback directly into the edge map "
            "(AFL++'s laf-intel/CompareCoverage technique, riding the same cmplog shim "
            "build). 0 (default): off. 1: constant/immediate comparisons only -- cheap, "
            "rarely fires. 2: all comparisons, including memcmp/strcmp/strncmp/bcmp and "
            "the wide-char variants -- costs more per comparison than plain edge coverage, "
            "so a target with wide, hot comparisons may want a bigger --map-size alongside "
            "it. Writes no log of its own; needs cmplog on (the default) to have a shim to "
            "ride."
        ),
    )
    fuzz_parser.add_argument(
        "--cmp-prune-const",
        action="store_true",
        help=(
            "WingFuzz compare filtering: drop cmplog records of compares against a constant "
            "with fewer than 2 bits set or 2 bits clear (0, 1, -1, 0x80, 0x7f, ...), which "
            "give input-to-state nothing to replace with. Counters and COMPCOV are unchanged. "
            "Off by default; needs cmplog."
        ),
    )
    fuzz_parser.add_argument(
        "--cmplog-site-cap",
        type=int,
        default=0,
        metavar="N",
        help=(
            "A trace-cmp site writes at most N cmplog records per drain (AFL++ keeps 32), "
            "so loop compares stop flooding the read window. 0 = off (default)."
        ),
    )
    fuzz_parser.add_argument(
        "--cmplog-dedup-scope",
        type=DedupScope,
        choices=list(DedupScope),
        default=DedupScope.DRAIN,
        metavar="{drain,campaign}",
        help=(
            "Lifetime of the shim's cmplog record dedup. drain (default): each drain holds "
            "one exec's full set. campaign: a record is written once per campaign, so "
            "input-invariant compares stop filling the window; per-input consumers see "
            "only new records (the I2S probe still gets a full set)."
        ),
    )
    fuzz_parser.add_argument(
        "--cmplog-records",
        type=RecordChannel,
        choices=list(RecordChannel),
        default=RecordChannel.TEXT,
        metavar="{text,shm}",
        help=(
            "Where the shim writes CMP records. text (default): hex lines on the cmplog "
            "FIFO/file. shm: binary operands in a shared table sized from the target's "
            "compare call sites (~7-31 MiB, fixed per run): no formatting, parsing or FIFO "
            "drops. DIV/GEP records stay on text. Targets built before this fall back to text."
        ),
    )
    fuzz_parser.add_argument(
        "--max-corpus",
        type=int,
        default=0,
        help="Auto-minimize corpus when it exceeds N entries (0=unlimited)",
    )
    fuzz_parser.add_argument(
        "--max-corpus-bytes",
        type=int,
        default=0,
        help="Auto-minimize corpus when total seed bytes exceeds N (0=unlimited)",
    )
    fuzz_parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Enable bootstrap percolation post-pass in corpus minimization "
        "(removes transitively-redundant seeds that single-pass set-cover leaves behind)",
    )
    fuzz_parser.add_argument(
        "--bootstrap-k",
        type=int,
        default=1,
        help="Minimum unique edges required to keep a seed during bootstrap percolation (default: 1)",
    )
    fuzz_parser.add_argument(
        "--corpus-boost",
        type=int,
        default=0,
        metavar="MAX_LEN",
        help="Resize corpus seed lengths to follow a normal distribution capped at MAX_LEN",
    )
    fuzz_parser.add_argument(
        "--boost-mean",
        type=float,
        default=None,
        help="Target mean for normal size distribution (default: corpus_boost/2)",
    )
    fuzz_parser.add_argument(
        "--boost-std",
        type=float,
        default=None,
        help="Target std for normal size distribution (default: corpus_boost/6)",
    )
    fuzz_parser.add_argument(
        "--boost-pad",
        choices=["repeat", "zero", "random"],
        default="repeat",
        help="Padding mode for short seeds: repeat (cycle self), zero (\\x00), random",
    )
    fuzz_parser.add_argument(
        "--seed-skip-size",
        type=int,
        default=0,
        help="Skip seeds larger than this size (0=disabled)",
    )
    fuzz_parser.add_argument(
        "--seed-truncate-size",
        type=int,
        default=0,
        help="Truncate seeds to this size (0=disabled)",
    )
    fuzz_parser.add_argument(
        "--seed-slide-size",
        type=int,
        default=0,
        help="Slide a window of this size over each seed, replacing the corpus with windows (0=disabled)",
    )
    fuzz_parser.add_argument(
        "--seed-slide-max-seeds",
        type=int,
        default=0,
        help="Cap the total number of seeds after sliding (0=unlimited)",
    )
    fuzz_parser.add_argument(
        "--minimize-every-execs",
        type=int,
        default=0,
        help="Fire corpus minimization every N executions (0=disabled)",
    )
    fuzz_parser.add_argument(
        "--no-auto-minimize",
        action="store_true",
        help="No trim of new-coverage inputs and no corpus-size prune "
        "(the memory-pressure prune stays). Set by --lightweight.",
    )
    fuzz_parser.add_argument(
        "--trim-new-coverage",
        action="store_true",
        help="Trim each new-coverage seed on admission (AFL trim_case walk, up to "
        "512 execs each). Off by default: on FFmpeg it took ~98%% of campaign time. "
        "--no-auto-minimize overrides it.",
    )
    fuzz_parser.add_argument(
        "--trim-sparse",
        action="store_true",
        help="Once per stats interval, trim the corpus seed hitting the fewest edges per bit "
        "(each seed once; shares the 25%% trim exec budget). --no-auto-minimize overrides it. "
        "Unmeasured.",
    )
    fuzz_parser.add_argument(
        "--prune-corpus-on-max-memory",
        type=int,
        default=80,
        help="Auto-prune corpus when RSS exceeds N%% of total RAM (0=disabled, default=80)",
    )
    fuzz_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from saved fuzzer state (corpus, stats, edge tracker)",
    )
    fuzz_parser.add_argument(
        "--log-json",
        metavar="FILE",
        default=None,
        help="Write one JSON object per stats interval to FILE ('-' for stderr) "
        "for machine-parseable output. Appends, so --resume extends the series.",
    )
    fuzz_parser.add_argument(
        "--log",
        metavar="FILE",
        default=None,
        help="Append a crash-pipeline event log to FILE for post-mortem: dirs, "
        "per-crash verdicts, save errors with tracebacks, core copies, warnings, "
        "and an exit audit of signatures missing from the crashes dir.",
    )
    fuzz_parser.add_argument(
        "--no-save-state",
        action="store_true",
        help="Do not persist fuzzer state at exit (no state.pkl.gz written)",
    )
    fuzz_parser.add_argument(
        "--no-dedup-execs",
        action="store_true",
        help="Do not filter already-executed mutants through the exec bloom filter",
    )
    fuzz_parser.add_argument(
        "--mutant-dedup",
        action="store_true",
        help=(
            "Per-seed ring of rejected mutant outputs: skip an execution when "
            "the exact same bytes were already produced from the same seed "
            "and bought no coverage (pre-exec dedup; core/mutant_dedup.py). "
            "Independent of --no-dedup-execs. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--orbit-dedup",
        metavar="SPEC",
        default=None,
        help=(
            "Declare input symmetries so equivalent mutants cost one exec: "
            "swap@OFF:SIZExCOUNT (commuting chunks), rot@OFF:SIZExCOUNT (ring "
            "buffer, any cyclic shift), endian@OFF:SIZE (byte-order "
            "agnostic field), comma-separated. Orbit size capped at 16. "
            "A wrong declaration drops real novelty. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--orbit-probe",
        type=int,
        metavar="N",
        default=DEFAULT_PROBE_PERIOD,
        help=(
            "With --orbit-dedup, execute 1 in N folded repeats against its orbit "
            "minimum and warn when coverage differs (wrong declaration). 0 = off."
        ),
    )
    fuzz_parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip the verbatim seed execution pass before the fuzz loop "
        "(saves startup time and RSS; seed coverage then comes only from mutants)",
    )
    fuzz_parser.add_argument(
        "--exec-dedup-backend",
        choices=["bloom", "cuckoo"],
        default="bloom",
        help=(
            "Which structure backs the exec-dedup gate. 'bloom' (default) is "
            "the historic BloomFilter with generational reset; 'cuckoo' swaps "
            "in a CuckooFilter (16-bit fingerprints, ~1e-4 realised false-positive "
            "rate at full load, transactional inserts). Both expose the same update_bytes "
            "contract, so the choice is opt-in and the default is unchanged."
        ),
    )
    fuzz_parser.add_argument(
        "--zip-compact-ratio",
        type=float,
        default=0.0,
        metavar="R",
        help=(
            "At startup, run `compact-seeds` on corpus/seeds.zip when pruned seeds "
            "outnumber live ones by more than R (e.g. 1.0): pruned seeds move to "
            "corpus/seeds/pruned/, nothing is deleted. 0 (default) = never"
        ),
    )
    fuzz_parser.add_argument(
        "--zip-seed-corpus",
        action="store_true",
        default=False,
        help=(
            "Write new seeds only to corpus/seeds.zip (deflate level 9, appended in "
            "blocks); read seeds from both corpus/seeds/ and seeds.zip. Deltas stay "
            "in corpus/deltas/. Without this flag an existing seeds.zip is still "
            "loaded (read-only); new seeds go to corpus/seeds/"
        ),
    )
    fuzz_parser.add_argument(
        "--delta-corpus",
        action="store_true",
        default=False,
        help="Store admitted children as delta records against their parent "
        "(corpus/deltas/), a full keyframe every 20 lineage hops (soksolv node store). "
        "Every corpus reader rebuilds full bytes; a run without the flag still reads them.",
    )
    fuzz_parser.add_argument(
        "--cuckoo-seed-filter",
        action="store_true",
        default=False,
        help=(
            "Track pruned seeds in a CuckooFilter so their mutations are "
            "skipped at dedup time. At startup, all seeds under corpus/seeds/pruned/ "
            "and corpus/deltas/pruned/ are loaded into the filter. The filter is sized "
            "to max(10 * corpus_size + persisted_pruned_count, 100_000). When a seed "
            "is pruned during minimization, its hash is added to the filter. When a "
            "pruned seed is recovered, it is tracked as an allow-list entry so it can "
            "be admitted again without being re-mutated -- the exemption is discarded "
            "if the seed is pruned again. In _dedup_mutate(), if a parent seed's hash "
            "is in the filter AND not in the exemption set, the mutation is skipped "
            "(original data returned). The filter persists across restarts; pruned seeds "
            "under corpus/seeds/pruned/ and corpus/deltas/pruned/ are reloaded on resume. "
            "Uses seed_key() as the key scheme. Disabled by default."
        ),
    )
    fuzz_parser.add_argument(
        "--negative-bloom",
        metavar="FILE",
        default=None,
        help="Path to a negative-bloom file (built by `fuzzer-tool negative-bloom`); "
        "mutants matching it are skipped at dedup time.",
    )
    fuzz_parser.add_argument(
        "--reject-code",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Exit code the harness uses to say it rejected the input "
            "(Zest validity channel: coverage reached on accepted inputs is "
            "tracked separately, and a valid input covering new valid ground "
            "is saved even when its total coverage is old)"
        ),
    )
    fuzz_parser.add_argument(
        "--no-perf-novelty",
        action="store_true",
        help=(
            "Do not treat a substantially increased per-edge hit count as novelty "
            "(disables PerfFuzz-style algorithmic-complexity discovery)"
        ),
    )
    fuzz_parser.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        default=True,
        help=(
            "Skip GDB backtrace + strace reports for crash inputs "
            "(default: on; --no-trace disables tracing)"
        ),
    )
    fuzz_parser.add_argument(
        "--learn-format",
        action="store_true",
        help="Enable format structure learner (schema-harness methodology)",
    )
    fuzz_parser.add_argument(
        "--format-consistency-k",
        type=int,
        default=0,
        metavar="K",
        help=(
            "With --learn-format: a field hypothesis is promoted only after "
            "support from K distinct seeds of the same format cluster, and one "
            "held-out contradiction kills the pending candidate (Larchenko's "
            "intersection filter; core/analyzers/analyzer_format_learner.py). "
            "0 = off (one observation promotes, as before)."
        ),
    )
    fuzz_parser.add_argument(
        "--format-reseg",
        action="store_true",
        help=(
            "With --learn-format: a failing backtest drops and re-derives the "
            "cluster's field segmentation from its surviving Timeline "
            "(Favole's parser/program co-evolution trigger). Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--corpus-ppmd",
        action="store_true",
        help="Enable PPMD-based corpus compression for seed novelty scoring",
    )
    fuzz_parser.add_argument(
        "--mdl-tiebreak",
        action="store_true",
        help=(
            "MDL parsimony tie-break for coverage-tied admissions: when a "
            "near-duplicate newcomer compresses strictly better (PPMD) than "
            "the incumbent it duplicates and no edge can be lost, swap the "
            "two. Needs --corpus-ppmd and --poisson-disk-admission. Off by "
            "default (core/mdl_tiebreak.py)."
        ),
    )
    fuzz_parser.add_argument(
        "--corpus-quasiperiodicity",
        action="store_true",
        help=(
            "Enable string-cover-based seed novelty scoring (shortest "
            "quasiperiod, complementary to --corpus-ppmd; unmeasured, "
            "opt-in pending an A/B run)"
        ),
    )
    fuzz_parser.add_argument(
        "--crash-codes",
        nargs="+",
        type=int,
        default=None,
        help="Additional exit codes to treat as crashes (e.g. --crash-codes 1 126)",
    )
    fuzz_parser.add_argument(
        "--coverage-log",
        default=None,
        metavar="FILE",
        help="Append (timestamp, edge_count) lines to file for coverage-over-time plots",
    )
    fuzz_parser.add_argument(
        "--report",
        default=None,
        nargs="?",
        const="-",
        metavar="FILE",
        help="Generate explainability report after run (default: stdout, or specify output file)",
    )
    fuzz_parser.add_argument(
        "--sarif",
        default=None,
        metavar="FILE",
        help="After the run, write the crashes as a SARIF 2.1.0 log (GitHub code scanning)",
    )
    fuzz_parser.add_argument(
        "--sarif-src-root",
        default="",
        metavar="DIR",
        help="Source root SARIF paths are made relative to (default: absolute file:// URIs)",
    )
    fuzz_parser.add_argument(
        "--edge-hist",
        action="store_true",
        help="After the run, print a histogram of seeds by edge count and the "
        "edges/seed ratio (tracked seeds only)",
    )
    fuzz_parser.add_argument(
        "--crash-tmin-execs",
        type=int,
        default=0,
        metavar="N",
        help="Shrink each novel crash at maintenance ticks, up to N runs; writes "
        "<crash>.min beside the .bin, signature pinned (default: 0 = off)",
    )
    fuzz_parser.add_argument(
        "--replay-n",
        type=int,
        default=0,
        metavar="N",
        help="Replay each crash N times for reproducibility scoring (default: 0 = off)",
    )
    fuzz_parser.add_argument(
        "--repro-gate",
        type=_non_negative_int_arg,
        default=0,
        metavar="N",
        help="Replay each novel crash up to N times before saving; none reproducing "
        "the bug class -> crashes/no_repro/, no alert (default: 0 = off)",
    )
    fuzz_parser.add_argument(
        "--asan-target",
        default=None,
        metavar="PATH",
        help="ASAN-instrumented target variant for sanitizer crash replay",
    )
    fuzz_parser.add_argument(
        "--ubsan-target",
        default=None,
        metavar="PATH",
        help="UBSAN-instrumented target variant for sanitizer crash replay",
    )
    fuzz_parser.add_argument(
        "--sand-target",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "SAND: fuzz the plain target, re-run crashes and new edge sets on this "
            "sanitizer build (executable; repeat for ASAN + MSAN)"
        ),
    )
    fuzz_parser.add_argument(
        "--crash-blocklist",
        default=None,
        metavar="FILE",
        help=(
            "File with stack hashes (one per line, sidecar 'stack_hash' or 'func_hash') "
            "to skip when saving crashes; header '# stack-hash v2' or '# func-hash v1' "
            "(other versions warn)"
        ),
    )
    fuzz_parser.add_argument(
        "--crash-blacklist",
        default=None,
        metavar="FILE",
        help=(
            "File with crash signatures (one per line) to ignore: a matching crash "
            "is still counted, but not triaged or saved. '#' comments and a "
            "trailing ' (Nx)' summary count are accepted. Default when omitted: "
            "<corpus>/crash-blacklist.txt if it exists"
        ),
    )
    fuzz_parser.add_argument(
        "--stack-ignore",
        type=_stack_ignore_file,
        default=None,
        metavar="FILE",
        help=(
            "Regexes (one per line) of extra frames to strip from crash signatures "
            "and func_hash, e.g. '^av_(free|malloc)' for project allocator wrappers"
        ),
    )
    fuzz_parser.add_argument(
        "--asan-alloc-error",
        choices=[m.value for m in AllocErrorMode],
        default=AllocErrorMode.DIE.value,
        help=(
            "ASAN allocator errors (malloc(-2)) are fatal even with halt_on_error=0 and "
            "end an in-process run. die: ASAN default; null: allocator_may_return_null=1, "
            "malloc returns NULL; report: as null, and ASAN's warning is recorded as an "
            "allocation-size-too-big crash"
        ),
    )
    fuzz_parser.add_argument(
        "--crash-allowlist",
        default=None,
        metavar="FILE",
        help="File with stack hashes that override the blocklist (always save these)",
    )
    fuzz_parser.add_argument(
        "--send-email-on-crash",
        default=None,
        metavar="EMAIL",
        help=(
            "Send a triage report email (with .bin/.txt/.sh/.hex attachments) "
            "to EMAIL whenever a *novel* crash is saved. Uses the system MTA "
            "(sendmail -t) unless --send-mail-smtp-server is set."
        ),
    )
    fuzz_parser.add_argument(
        "--send-email-from",
        default=None,
        metavar="EMAIL",
        help=(
            "From: address for --send-email-on-crash (default: auth user if it "
            "looks like an email, otherwise fuzzer-tool@<hostname>)"
        ),
    )
    fuzz_parser.add_argument(
        "--send-email-subject",
        default=None,
        metavar="TEXT",
        help=(
            "Subject line for --send-email-on-crash. Optional placeholders: "
            "{target}, {target_base}, {base_name}, {returncode}, {exec_count}. "
            "Default: [fuzzer-tool] crash {base_name} ({target_base})"
        ),
    )
    fuzz_parser.add_argument(
        "--send-mail-smtp-server",
        default=None,
        metavar="HOST[:PORT]",
        help=(
            "SMTP server for --send-email-on-crash (default port 25; use "
            "HOST:587 with --send-mail-require-tls for submission). When "
            "omitted, the system sendmail/MTA is used instead."
        ),
    )
    fuzz_parser.add_argument(
        "--send-mail-auth",
        default=None,
        metavar="USER:PASSWORD",
        help="SMTP AUTH credentials for --send-mail-smtp-server (USER:PASSWORD)",
    )
    fuzz_parser.add_argument(
        "--send-mail-require-tls",
        action="store_true",
        help=(
            "Require STARTTLS (or use implicit SSL on port 465) when talking "
            "to --send-mail-smtp-server"
        ),
    )
    fuzz_parser.add_argument(
        "--send-mail-test",
        action="store_true",
        help=(
            "Send one test email with the --send-email-on-crash settings and "
            "exit (0 sent, 1 failed); no fuzzing"
        ),
    )
    fuzz_parser.add_argument(
        "--push-on-crash",
        action="append",
        default=None,
        metavar="URL",
        help=(
            "Push an alert for every *novel* crash (repeatable). URL picks the "
            "service: https://ntfy.sh/TOPIC (ntfy), gotify://HOST/TOKEN, "
            "pushover://USER_KEY@APP_TOKEN, json+https://HOST/PATH (JSON "
            "webhook: Slack/Discord-compatible). Default: whitespace-separated "
            "URLs in $FUZZER_PUSH_URL. No crash bytes are sent; public ntfy "
            "topics are readable by anyone who knows the name."
        ),
    )
    fuzz_parser.add_argument(
        "--push-test",
        action="store_true",
        help=(
            "Send one test push to each --push-on-crash target and exit "
            "(0 sent, 1 failed, 2 bad config); no fuzzing"
        ),
    )
    fuzz_parser.add_argument(
        "--tcp-listen-port",
        type=_tcp_port_arg,
        default=None,
        metavar="PORT",
        help=(
            "Accept seeds over TCP: one connection = one seed (send, then close). "
            "Each runs verbatim through the exec/coverage/crash path; truncated to --max-len"
        ),
    )
    fuzz_parser.add_argument(
        "--tcp-mode",
        choices=[m.value for m in TcpMode],
        default=TcpMode.ROUND.value,
        help=(
            "round (default): one TCP seed per fuzz round, unmutated, with round bookkeeping; "
            "direct: every queued seed before each round, run as is, kept only on new coverage"
        ),
    )
    fuzz_parser.add_argument(
        "--admit-all",
        action="store_true",
        help=(
            "--tcp-mode direct: add every seed that runs cleanly to the corpus, "
            "new coverage or not (crashes/timeouts are still only saved as such)"
        ),
    )
    fuzz_parser.add_argument(
        "--tcp-listen-host",
        default=TCP_DEFAULT_HOST,
        metavar="HOST",
        help=f"Bind address for --tcp-listen-port (default {TCP_DEFAULT_HOST}; seeds run the target)",
    )
    fuzz_parser.add_argument(
        "--save-smaller",
        action="store_true",
        help="Replace crash triggers with smaller inputs for the same stack hash",
    )
    fuzz_parser.add_argument(
        "--honggfuzz",
        action="store_true",
        help="Enable honggfuzz power factors (novelty decay, freshness, fertility, density, entropy penalty, timeout penalty)",
    )
    fuzz_parser.add_argument(
        "--hw-perf",
        action="store_true",
        help="Enable performance counters via perf_event_open (instructions, cycles, "
        "branches, branch misses, L1D, CPU time, page faults, context switches). "
        "Software events only without a PMU. Requires CAP_PERFMON or root.",
    )
    fuzz_parser.add_argument(
        "--stack-depth-max",
        action="store_true",
        help="Keep inputs that recurse deeper than any before (honggfuzz stack-depth "
        "feedback). Needs AFL SHM coverage and a per-edge callback build.",
    )
    fuzz_parser.add_argument(
        "--ijon",
        action="store_true",
        help="IJON state feedback: keep inputs that raise an IJON_MAX/IJON_MIN "
        "annotated value (adapters/ijon.h). IJON_SET/IJON_INC work without it.",
    )
    fuzz_parser.add_argument(
        "--c11",
        action="store_true",
        help="AFL++ C11 seed weight (ICSE'26): favour seeds that enter functions with "
        "more locals (params + variables, from DWARF). Needs a target built with -g and "
        "--sancov=trace-pc-guard,pc-table; off during stall recovery.",
    )
    fuzz_parser.add_argument(
        "--value-profile",
        choices=[m.value for m in ValueProfile],
        default=ValueProfile.OFF.value,
        help="Comparison distance feedback (libFuzzer -use_value_profile, AFL++ -r): per "
        "trace-cmp site, popcount(a^b) and bitlen(|a-b|) become coverage, so an input "
        "getting closer is kept. off (default) | on | stall (switch on at the first stall, "
        "then keep on). Needs a --cmplog build; complements --compcov-level.",
    )
    fuzz_parser.add_argument(
        "--ijon-schedule-maxmap",
        type=_percent_arg,
        default=DEFAULT_SCHEDULE_MAXMAP,
        metavar="PCT",
        help="With --ijon: percent of seed picks left to the normal queue; the rest "
        "fuzz the best input of a random IJON_MAX slot (the paper's "
        f"IJON_SCHEDULE_MAXMAP; 0 = always max queue, 100 = never; default "
        f"{DEFAULT_SCHEDULE_MAXMAP}).",
    )
    fuzz_parser.add_argument(
        "--hw-perf-counters",
        type=_hw_perf_counter_list,
        default=None,
        metavar="NAME[,NAME...]",
        help="Counters to open instead of the --hw-perf defaults (implies --hw-perf), "
        "e.g. instructions,llc_read_miss,dtlb_read_miss,page_faults. Raw PMU events "
        "as rXXXX (hex umask<<8|event, like perf, e.g. r2008); Skylake-X presets "
        "skx_dtlb_load_stlb_hit, skx_stlb_miss_loads, skx_stlb_miss_stores.",
    )
    fuzz_parser.add_argument(
        "--hw-instr-limit",
        type=int,
        default=0,
        metavar="N",
        help="Treat a clean run of more than N instructions as a hang: a "
        "deterministic timeout (implies --hw-perf; needs a PMU). 0 = off.",
    )
    fuzz_parser.add_argument(
        "--intel-pt",
        action="store_true",
        help="Coverage from Intel PT hardware trace instead of instrumentation, "
        "for binaries that cannot be rebuilt. Requires an Intel CPU exposing the "
        "intel_pt PMU (most VMs do not); falls back with a warning when absent.",
    )
    fuzz_parser.add_argument(
        "--lbr",
        action="store_true",
        help="Coverage from sampled hardware branch records (AMD BRS/LbrExtV2, "
        "Intel LBR) for binaries that cannot be rebuilt. Sampled, so a missing "
        "edge means the period missed it, not that the input did not reach it.",
    )
    fuzz_parser.add_argument(
        "--lbr-period",
        type=int,
        default=0,
        metavar="N",
        help="Branch-instruction sampling period for --lbr. Lower sees more "
        "branches and costs more. 0 uses the module default.",
    )
    fuzz_parser.add_argument(
        "--intel-pt-mode",
        choices=["block", "edge"],
        default="block",
        help="PT map granularity. 'block' is one bit per traced IP "
        "(honggfuzz-equivalent); 'edge' folds in the predecessor, which records "
        "path fragments rather than CFG edges since PT targets are not adjacent "
        "basic blocks. Default: block",
    )
    fuzz_parser.add_argument(
        "--schedule-ablation",
        default=None,
        metavar="FILE",
        help="Log per-iteration scheduling signal contributions to CSV for backtesting",
    )
    fuzz_parser.add_argument(
        "--schedule",
        default="base",
        choices=(
            "base",
            "fast",
            "coe",
            "rare",
            "mopt",
            "lin",
            "quad",
            "go",
            "aflgo",
            "entropic",
            "doppler",
            "seek",
            "exploit",
            "fast_exp",
            "coe_exp",
        ),
        help="Power schedule: base|fast|coe|rare|mopt|lin|quad|go|aflgo|entropic|doppler|"
        "seek|exploit|fast_exp|coe_exp (fast_exp/coe_exp = the exact AFLFast CCS'16 "
        "formulas, min(2^s/f, 32) and cut-off 2^s; fast/coe are AFL++'s log2 buckets) "
        "(seek = base ignoring exec time; exploit = AFL's x32 constant) "
        "(aflgo = exact AFLGo distance annealing, see --t-x; "
        "entropic = libFuzzer -entropic, log-scaled rare-feature energy; "
        "doppler = power Doppler flow energy, SHM coverage only)",
    )
    fuzz_parser.add_argument(
        "--aflgo-cooling",
        default="exp",
        choices=("exp", "log", "lin", "quad"),
        help="Cooling schedule for the aflgo power factor (default: exp)",
    )
    fuzz_parser.add_argument(
        "--t-x",
        type=float,
        default=60.0,
        metavar="MINUTES",
        help="AFLGo time-to-exploitation in minutes; temperature cools to "
        "1/20 of its start over this window (default: 60)",
    )
    fuzz_parser.add_argument(
        "--differential",
        default=None,
        metavar="TARGET_B",
        help="Differential fuzzing: run each input through a second target and flag divergence",
    )
    fuzz_parser.add_argument(
        "-g",
        "--grammar",
        nargs="+",
        help="Grammar file(s) (built-in: json, http_request, elf) or path to .gram file",
    )
    fuzz_parser.add_argument(
        "--fsm",
        default=None,
        metavar="FILE",
        help="Constraint-labelled FSM spec (see core/format_fsm.py); enables the "
        "fsm_regen op: keep a random valid prefix of an input, regenerate a valid tail",
    )
    fuzz_parser.add_argument(
        "--ltl",
        default=None,
        metavar="HOA",
        help="LTL property monitor: HOA automaton of the NEGATED property "
        "(ltl2tgba -B -H; APs named eN or N = event ids). The target calls "
        "__fuzz_event(id) / __fuzz_event_at(id, offset). A violation is saved "
        "as a crash (ltl:trap | ltl:lasso); the ltl_prefix op keeps the shortest "
        "prefix that reached each automaton state and mutates the tail",
    )
    fuzz_parser.add_argument(
        "--grammar-boltzmann",
        action="store_true",
        help="Grammar.mutate()'s replacement-generation paths (extend/insert/"
        "replace_section) sample via Boltzmann sampling instead of plain "
        "recursive descent, correcting the depth bias documented in "
        "generate()'s docstring. Default off pending a measured A/B "
        "(see docs/handover/handover_generators_2026-09-20.md P2-2)",
    )
    fuzz_parser.add_argument(
        "--persistent",
        action="store_true",
        help="Use persistent mode for AFL-loop targets (no fork per iteration)",
    )
    fuzz_parser.add_argument(
        "--inprocess",
        action="store_true",
        help="Call target function in-process (C .so or Python module:function)",
    )
    fuzz_parser.add_argument(
        "--inprocess-direct",
        action="store_true",
        help="Direct ctypes.CDLL call — zero overhead, target must not SIGSEGV",
    )
    fuzz_parser.add_argument(
        "--inprocess-func",
        default="LLVMFuzzerTestOneInput",
        help="Function name for in-process mode (default: LLVMFuzzerTestOneInput)",
    )
    fuzz_parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        help="RNG seed; pass it to replay a run exactly (default: fresh random "
        "seed, printed in the banner)",
    )
    fuzz_parser.add_argument(
        "--clock",
        choices=[m.value for m in ClockMode],
        default=ClockMode.VIRTUAL.value,
        help="Decision clock: 'virtual' (1 ms per exec), which makes --seed runs "
        "replay exactly, or 'wall' (host time; rewards scaled by op cost). "
        "Timeouts stay on host time. Default: virtual.",
    )
    fuzz_parser.add_argument(
        "--plot-graph",
        nargs="?",
        const="-",
        default=None,
        metavar="FILE",
        help=(
            "Write a self-contained HTML report with SVG charts of edges, "
            "corpus size, exec rate, crashes, and operator success rates "
            "over the run (default: <corpus_dir>/report.html). Works "
            "standalone -- does not require --coverage-log to be set "
            "separately, an internal log is used automatically if needed."
        ),
    )
    fuzz_parser.add_argument(
        "--output-graph",
        default=None,
        metavar="FILE.png",
        help=(
            "Record every metric already printed on the periodic exec-status "
            "tick (throughput, corpus/edges, crashes/timeouts, memory) and "
            "render them as a multi-section PNG when the run ends. Off by "
            "default -- unlike --plot-graph's HTML/SVG report, which reads "
            "back a coverage-only CSV, this keeps the full per-tick history "
            "in memory for the run and needs matplotlib installed. Not "
            "included in --hail-mary: ask for it explicitly."
        ),
    )
    fuzz_parser.add_argument(
        "--calibrate",
        type=int,
        default=0,
        metavar="N",
        help="Run N calibration execs (seed replay + cheap mutations) to bootstrap "
        "coverage stats before the main fuzz loop (default: 0 = off)",
    )
    fuzz_parser.add_argument(
        "--stall-mode",
        choices=[m.value for m in StallMode],
        default=StallMode.RANDOM.value,
        help="Op choice once --stall triggers: random (default, uniform over every op) or "
        "exploit (AFL++ -P: only the precise bands -- redqueen, I2S, solvers, dictionary).",
    )
    fuzz_parser.add_argument(
        "--stall",
        type=int,
        default=1000,
        metavar="N",
        help="Detect stall after N execs without new edges and activate "
        "recovery mode with more aggressive mutations (default: 1000)",
    )
    fuzz_parser.add_argument(
        "--temperature-control",
        action="store_true",
        help="Close the loop on the seed-picker exploration temperature: a PI "
        "correction over an ADRC-style extended state observer of the "
        "discovery rate, added on top of the --anneal-budget clock schedule "
        "(which remains the feed-forward term). UNVALIDATED: the sign and "
        "magnitude of d(discovery rate)/d(temperature) have not been "
        "measured, and if that derivative is near zero the loop cannot work "
        "at all. Off by default for that reason.",
    )
    fuzz_parser.add_argument(
        "--temperature-setpoint",
        type=float,
        default=0.5,
        metavar="F",
        help="Discovery-rate setpoint for --temperature-control, as a "
        "fraction of the best rate the campaign has itself achieved "
        "(default: 0.5). Self-normalising across targets; use "
        "--temperature-reference-rate for an absolute target instead. Not "
        "1.0 -- asking a campaign to hold its own peak forever is a setpoint "
        "it can never meet, which saturates the output permanently.",
    )
    fuzz_parser.add_argument(
        "--temperature-reference-rate",
        type=float,
        default=None,
        metavar="R",
        help="Absolute edges-per-exec reference for --temperature-setpoint, "
        "replacing the campaign's running maximum (default: unset).",
    )
    fuzz_parser.add_argument(
        "--stall-release-edges",
        type=int,
        default=1,
        metavar="N",
        help="Edges of renewed discovery required to leave stall recovery "
        "(default: 1). The relay engages after --stall execs of silence but "
        "releases on evidence of discovery, so the hysteresis is asymmetric "
        "by the threshold: under bursty discovery a single arrival ends "
        "recovery and the next quiet stretch re-engages. Raising this cuts "
        "switching but raises the fraction of the campaign spent in recovery "
        "-- consult the relay amplitude in the end-of-run report before "
        "moving it (>1.0 means recovery is the more productive mode).",
    )
    fuzz_parser.add_argument(
        "--resize-map-on-stall",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resize the SHM coverage bitmap when stall recovery triggers, "
        "reducing hash collision risk and potentially exposing new edges. "
        "Uses birthday-bound (n^2/0.02) to compute the new size. "
        "(default: enabled; use --no-resize-map-on-stall to disable)",
    )
    fuzz_parser.add_argument(
        "--reseed-on-stall",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reseed the RNGs when stall recovery triggers, forcing the "
        "mutation stream to explore a different region of the input space "
        "(default: disabled)",
    )
    fuzz_parser.add_argument(
        "--map-size",
        type=int,
        default=0,
        metavar="N",
        help="Initial edge table size in entries, 8 bytes each "
        "(default: 0 = auto-size from the target's instrumentation)",
    )
    fuzz_parser.add_argument(
        "--max-collision-risk",
        type=int,
        default=30,
        metavar="N",
        help="Resize bitmap when collision risk exceeds N%% (default: 30)",
    )
    fuzz_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output (SHM attach, coverage tracing, etc.)",
    )
    fuzz_parser.add_argument(
        "--refresh-profile",
        action="store_true",
        help="Force re-analysis of target binary (skip cached profile)",
    )
    fuzz_parser.add_argument(
        "--profile-hotpath",
        action="store_true",
        help="Profile the fuzz run with cProfile (tottime/cumtime/ncalls tables + .prof dump)",
    )
    fuzz_parser.add_argument(
        "--profile-mode",
        choices=[m.value for m in ProfileMode],
        default=ProfileMode.CPROFILE.value,
        help=(
            "Profiler for --profile-hotpath: cprofile (deterministic, default), "
            "sample (SIGPROF stack sampler, collapsed stacks to --profile-out), "
            "perf (perf trampoline for an external `perf record`, Python >= 3.12)"
        ),
    )
    fuzz_parser.add_argument(
        "--profile-out",
        default="/tmp/fuzzer_hotpath.prof",
        metavar="PATH",
        help="Dump path for --profile-hotpath: .prof (cprofile) or collapsed stacks (sample)",
    )
    fuzz_parser.add_argument(
        "--colorize",
        action="store_true",
        help=(
            "Colorize seeds before redqueen matching (AFL++/Redqueen): replace every "
            "byte that does not change the execution path, so coincidental occurrences "
            "of a comparison operand stop counting as input-to-state matches. Costs "
            "executions; off by default"
        ),
    )
    fuzz_parser.add_argument(
        "--colorize-max-execs",
        type=int,
        default=512,
        metavar="N",
        help="Per-seed execution budget for --colorize (default: 512)",
    )
    fuzz_parser.add_argument(
        "--colorize-mode",
        choices=[m.value for m in ColorMode],
        default=ColorMode.BISECT.value,
        help=(
            "--colorize search: bisect (fewest execs) or pooled (group testing, "
            "non-adaptive; loses when many bytes are live). Default: bisect"
        ),
    )
    fuzz_parser.add_argument(
        "--swap-walk",
        action="store_true",
        help=(
            "Draw m>2 byte-swap tuples from a non-repeating walk over all ordered "
            "tuples instead of independent samples. Off by default (yield unmeasured)"
        ),
    )
    fuzz_parser.add_argument(
        "--weizz-tags",
        action="store_true",
        help=(
            "Build Weizz-style structure tags from cmplog (+ optional colorize) "
            "and enable field/chunk operators that consume them. Off by default; "
            "see docs/handover/handover_done_2026-09-06.md section 4"
        ),
    )
    fuzz_parser.add_argument(
        "--validity-energy",
        action="store_true",
        help=(
            "Graded validity energy (AFLSmart power schedule): scale each seed's "
            "energy by 1 + g * f, f = fraction of its bytes the --weizz-tags "
            "structure map explains (g = 1.0). Needs --weizz-tags; seeds without a "
            "map stay neutral. Off by default"
        ),
    )
    fuzz_parser.add_argument(
        "--swarm",
        action="store_true",
        help=(
            "Swarm testing (Csmith): each round draws from a random subset of the "
            "available operators instead of all of them, so bugs that need an "
            "operator absent are reachable. Off by default"
        ),
    )
    fuzz_parser.add_argument(
        "--swarm-prob",
        type=float,
        default=DEFAULT_SWARM_PROB,
        help="With --swarm: per-operator inclusion probability in (0, 1) (default %(default)s)",
    )
    fuzz_parser.add_argument(
        "--swarm-scope",
        choices=SWARM_SCOPES,
        default=SCOPE_ROUND,
        help="With --swarm: redraw the operator subset every round, or hold one "
        "per parent seed for --swarm-seed-rounds rounds (default %(default)s)",
    )
    fuzz_parser.add_argument(
        "--swarm-seed-rounds",
        type=int,
        default=DEFAULT_SEED_ROUNDS,
        help="With --swarm-scope seed: rounds a seed keeps its mask (default %(default)s)",
    )
    fuzz_parser.add_argument(
        "--weizz-tags-max-len",
        type=int,
        default=8192,
        metavar="N",
        help=(
            "Skip Weizz tag collection for seeds longer than N bytes "
            "(Weizz -L analogue; default: 8192)"
        ),
    )
    fuzz_parser.add_argument(
        "--formatfuzzer",
        action="store_true",
        help=(
            "Enable FormatFuzzer structural mutators (ff_png, ff_zip, …). "
            "Requires FormatFuzzer binaries on PATH or under --ff-bin-dir. "
            "See docs/handover/handover_done_2026-09-06.md section 4"
        ),
    )
    fuzz_parser.add_argument(
        "--ff-bin-dir",
        metavar="DIR",
        default=None,
        help=(
            "Directory containing FormatFuzzer executables, named "
            "<format>-fuzzer (default: $FORMATFUZZER_BIN or "
            "/usr/local/lib/formatfuzzer, then PATH)"
        ),
    )
    fuzz_parser.add_argument(
        "--ff-templates",
        metavar="LIST",
        default=None,
        help=(
            "Comma-separated FormatFuzzer templates to enable, using "
            "upstream's template names (default: png,zip,mp4,jpg)"
        ),
    )
    fuzz_parser.add_argument(
        "--custom-mutator",
        metavar="SO",
        default=None,
        help=(
            "Shared object exporting libFuzzer's LLVMFuzzerCustomMutator "
            "and/or LLVMFuzzerCustomCrossOver; each becomes an operator "
            "(custom_mutator, custom_crossover). The plugin may call "
            "LLVMFuzzerMutate, served by the fuzzer's own byte havoc. Runs "
            "in-process, so a crash in the plugin ends the fuzzer. Needs a "
            "C compiler on first use. See core/mutations/custom_mutator.py"
        ),
    )
    fuzz_parser.add_argument(
        "--afl-custom-mutator",
        metavar="PATH",
        default=None,
        help=(
            "AFL++ custom mutator: .so exporting afl_custom_* or .py module "
            "(AFL_PYTHON_MODULE hook names). fuzz/havoc_mutation become "
            "operators (afl_custom_fuzz, afl_custom_havoc); post_process, "
            "the trim trio, queue_get and queue_new_entry are wired in. "
            "Shares --custom-mutator-isolation/--custom-mutator-timeout"
        ),
    )
    fuzz_parser.add_argument(
        "--custom-mutator-isolation",
        choices=("guard", "none"),
        default="guard",
        help=(
            "guard (default): plugin calls run under a SIGSEGV/SIGBUS/SIGFPE/"
            "SIGILL/SIGABRT/SIGTRAP guard (sigsetjmp/siglongjmp on an alternate "
            "stack) and a timer; a faulting call is skipped and counted. none: "
            "call the plugin directly (a fault ends the fuzzer)."
        ),
    )
    fuzz_parser.add_argument(
        "--custom-mutator-timeout",
        type=int,
        default=1000,
        metavar="MS",
        help="Per-call wall-clock budget for a --custom-mutator call under the guard; 0 disables it (default: 1000).",
    )
    fuzz_parser.add_argument(
        "--enable-regex-bomb-mutations",
        action="store_true",
        help="Enable regex backtracking bomb mutations (ReDoS patterns that cause explosive memory usage)",
    )
    fuzz_parser.add_argument(
        "--x86-mutate",
        action="store_true",
        help="Enable x86 instruction-stream mutations (decode-and-mutate binary code)",
    )
    fuzz_parser.add_argument(
        "--arm-mutate",
        action="store_true",
        help="Enable ARM instruction-stream mutations (decode-and-mutate binary code)",
    )
    # --- Alignment cost limits (seventeen-source survey A1) ---
    # There is no --diff-myers on/off switch: the Myers path is unconditional
    # because the DP it replaces allocates a 4*n*m table, which is a latent OOM
    # on real crash sizes rather than a slow path. These tune the bail-out.
    fuzz_parser.add_argument(
        "--diff-myers-max-d",
        type=int,
        default=0,
        metavar="D",
        help="Myers 'Too Expensive' bail-out on edit distance D (0 = auto from length)",
    )
    fuzz_parser.add_argument(
        "--diff-myers-max-bytes",
        type=int,
        default=128 * 1024 * 1024,
        metavar="N",
        help=(
            "Byte budget for the numpy DP alignment table (default: 128 MiB). "
            "Above it, Myers runs instead; if Myers also bails, a coarse block "
            "diff is returned rather than allocating."
        ),
    )
    # --- Crash clustering (seventeen-source survey A2) ---
    # No --crash-cluster-lsh switch: the MinHash sparsifier it enabled dropped
    # ~80% of the pairs it should have merged (Jaccard bands under a
    # Levenshtein threshold). The exact length / multiset bounds that replaced
    # it give the same clusters as comparing every pair, so there is nothing to
    # opt into.
    fuzz_parser.add_argument(
        "--crash-cluster-threshold",
        type=float,
        default=0.7,
        metavar="T",
        help="Similarity threshold for crash clustering (default: 0.7)",
    )
    # --- Phase 1 / B1 ---
    fuzz_parser.add_argument(
        "--rand-floyd-sample",
        action="store_true",
        help=(
            "Opt-in Floyd sampling for RandPool.sample (k>=3). Exactly k "
            "draws from the pool stream, no numpy round-trip. k==1/k==2 "
            "fast paths unchanged so seeded runs stay identical when off."
        ),
    )
    # --- Phase 1 / C2 ---
    fuzz_parser.add_argument(
        "--op-span-reverse",
        action="store_true",
        help=(
            "Enable span_reverse mutation operator (TSP 2-opt: reverse a "
            "contiguous byte span). Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--op-append",
        action="store_true",
        help=(
            "Enable tail_append mutation operator (append random bytes at the "
            "end only; for linear instruction inputs). Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--poly1305-key",
        type=_poly1305_key,
        default=None,
        metavar="HEX",
        help=(
            "Enable poly1305_fix: mutate the message and rewrite a valid Poly1305 "
            "tag under this 32-byte one-time key (64 hex digits, r||s). Raw "
            "Poly1305 only, not the ChaCha20-Poly1305 AEAD framing."
        ),
    )
    fuzz_parser.add_argument(
        "--poly1305-tag-at",
        type=int,
        default=-16,
        metavar="N",
        help=(
            "Offset of the 16-byte Poly1305 tag; negative counts from the end "
            "(default -16). The message is every byte outside the tag."
        ),
    )
    fuzz_parser.add_argument(
        "--rs-nsym",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Enable rs_fix: treat the input as consecutive Reed-Solomon codewords "
            "(GF(256), systematic, data then N parity bytes), then edit data and "
            "re-encode, or corrupt symbols (correctable and not). N >= 2."
        ),
    )
    fuzz_parser.add_argument(
        "--rs-block",
        type=int,
        default=255,
        metavar="N",
        help="RS codeword length including parity, at most 255 (default 255; last block may be short).",
    )
    fuzz_parser.add_argument(
        "--rs-fcr",
        type=int,
        default=0,
        metavar="N",
        help="First consecutive root exponent of the RS generator (default 0, as QR/DataMatrix).",
    )
    fuzz_parser.add_argument(
        "--rs-poly",
        type=_rs_poly,
        default=0x11D,
        metavar="POLY",
        help="GF(256) field polynomial, must be primitive (default 0x11d).",
    )
    fuzz_parser.add_argument(
        "--ldpc-alist",
        type=_ldpc_alist,
        default=None,
        metavar="PATH",
        help=(
            "Enable ldpc_fix: MacKay alist parity-check matrix; input is back-to-back "
            "n-bit LDPC codewords (MSB-first). Repairs parity or injects correctable, "
            "check-cluster or single-check errors. n <= 8192."
        ),
    )
    fuzz_parser.add_argument(
        "--turbo-k",
        type=int,
        default=None,
        metavar="K",
        help=(
            "Enable turbo_fix: input is LTE turbo (PCCC, TS 36.212) codewords of 3K+12 "
            "bits, info block K (40..6144). Repairs parity or injects correctable, "
            "uncorrectable or tail errors."
        ),
    )
    fuzz_parser.add_argument(
        "--turbo-qpp",
        type=_turbo_qpp,
        default=(3, 10),
        metavar="F1,F2",
        help="QPP interleaver for --turbo-k (default 3,10, LTE K=40); must permute 0..K-1.",
    )
    fuzz_parser.add_argument(
        "--hlx-algo",
        choices=("md5", "sha1", "sha256", "auto"),
        default=None,
        help=(
            "Enable hash_len_ext: seeds are msg plus a valid H(key||msg) digest; "
            "append padding and a suffix and extend the digest (Merkle-Damgard "
            "length extension). Needs the key length (--hlx-key-len). 'auto' "
            "picks the hash whose constants the target binary carries."
        ),
    )
    fuzz_parser.add_argument(
        "--hlx-key-len",
        type=int,
        default=16,
        metavar="N",
        help="Secret length in bytes assumed by hash_len_ext (default 16).",
    )
    fuzz_parser.add_argument(
        "--hlx-digest-at",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Offset of the digest for hash_len_ext; negative counts from the end "
            "(default: the last digest-size bytes)."
        ),
    )
    fuzz_parser.add_argument(
        "--rhx-target-word",
        type=_rhx_target_word,
        default=None,
        metavar="W",
        help=(
            "Enable reverse_hash: solve the one SHA-256 schedule word (0..15, "
            "--rhx-round) that makes that round's output register equal W "
            "(hex or decimal), on seeds laid out as a <=55 byte message plus "
            "its SHA-256 digest. Closed-form, no SMT."
        ),
    )
    fuzz_parser.add_argument(
        "--rhx-round",
        type=_rhx_round,
        default=0,
        metavar="N",
        help="Schedule word reverse_hash solves for, 0..15 (default 0).",
    )
    fuzz_parser.add_argument(
        "--rhx-digest-at",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Offset of the digest for reverse_hash; negative counts from the "
            "end (default: the last 32 bytes). Must place the digest at the "
            "very end of the buffer."
        ),
    )
    fuzz_parser.add_argument(
        "--sha1-collide-bits",
        type=_sha1_bits,
        default=None,
        metavar="N",
        help=(
            "Enable sha1_collide: rewrite an 8-byte window so the mutant's SHA-1 "
            "top N bits (1..16) equal the seed's; hits truncated-hash keyed "
            "caches/tables. ~4*2^N hashes per call worst case."
        ),
    )
    fuzz_parser.add_argument(
        "--op-line-code",
        action="store_true",
        help=(
            "Enable line_code mutation operator (Manchester, BMC, NRZI, Gray, "
            "HDLC/USB bit stuffing, 4B5B, PPP/SLIP/COBS, FM/MFM, RLL(2,7), 8b/10b). "
            "Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--op-crc-forge",
        action="store_true",
        help=(
            "Enable crc_forge mutation operator: solve crc(input) == CONST seen by "
            "cmplog, else edit bytes and keep the seed's CRC. 112 published CRCs "
            "(3-64 bits) plus a learned polynomial. Text stays printable. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--rq-xor-key",
        action="store_true",
        help=(
            "Redqueen through an unknown repeating XOR key (1-8 bytes): input "
            "deobfuscated before a compare. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--rq-add-key",
        action="store_true",
        help=(
            "Redqueen through an unknown repeating additive key (1-8 bytes, mod 256): "
            "ROT-n, `c - '0'` decodes (AFL++ cmplog arith). Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--rq-lfsr-key",
        action="store_true",
        help=(
            "Redqueen through a scrambler keystream (PRBS7-31, 802.11, USB 3 LFSRs, "
            "both bit orders): input descrambled before a compare. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--rq-xor-guess",
        action="store_true",
        help=(
            "Redqueen through a repeating XOR key (2-40 bytes) guessed from the input "
            "itself: lag Hamming distance, then column frequencies. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--rq-sbox",
        action="store_true",
        help=(
            "Redqueen through the target's own byte S-boxes (AES, AES^-1, Skipjack F; "
            "corrupted copies too): S[x] == c solved as x = S^-1[c]. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--checksum-sites",
        action="store_true",
        help=(
            "Locate checksum fields (CRC-32, Adler-32, CRC-16, Fletcher-16, "
            "16-bit sum) on each seed and recompute them in every mutant "
            "(TaintScope-style repair). Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--merkle-sites",
        action="store_true",
        help=(
            "Locate Merkle links (SHA-256 / SHA-256d, optional RFC 6962 tags, "
            "odd node self-paired, body digests) on each seed and rebuild them "
            "in every mutant of the same length. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--grimoire",
        action="store_true",
        help=(
            "Grimoire: infer structure without a grammar. Each admitted seed is "
            "re-run once with spans removed; spans whose removal keeps the new "
            "coverage become gaps. Three operators recombine the remaining tokens "
            "across seeds (extend, recursive gap fill, token swap). Costs up to "
            "--grimoire-max-execs executions per seed. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--grimoire-max-execs",
        type=int,
        default=512,
        metavar="N",
        help="Per-seed execution budget for --grimoire (default: 512)",
    )
    fuzz_parser.add_argument(
        "--op-afl-det",
        action="store_true",
        help=(
            "Enable afl_det: AFL's deterministic sweep (bitflip 1/4/8/32, arith "
            "8/16/32, interest 8/16/32) as a bandit arm, one step per pick from a "
            "per-parent cursor. Off by default."
        ),
    )
    fuzz_parser.add_argument(
        "--op-span-relocate",
        action="store_true",
        help=(
            "Enable span_relocate mutation operator (Or-opt: length-preserving "
            "relocation of a short span). Off by default."
        ),
    )
    fuzz_parser.set_defaults(func=cmd_fuzz)

    # --- tmin ---
    tmin_parser = subparsers.add_parser("tmin", help="Minimize a crash to smallest reproducer")
    tmin_parser.add_argument("target", help="Path to target binary")
    tmin_parser.add_argument("crash_file", help="Path to crashing input file")
    tmin_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    tmin_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    tmin_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    tmin_parser.add_argument("-c", "--coverage", action="store_true", help="Enable SHM coverage")
    tmin_parser.add_argument(
        "--max-stages", type=int, default=128, help="Max reduction stages (default: 128)"
    )
    tmin_parser.add_argument(
        "-g",
        "--grammar",
        nargs="+",
        help="Grammar file(s) for tree-level shrinking (built-in: json, http_request, elf or .gram file)",
    )
    tmin_parser.add_argument(
        "-O", "--output", default=None, help="Output file for minimized input (default: stdout)"
    )
    tmin_parser.add_argument(
        "--lineage",
        action="store_true",
        help="Causal crash-path replay: walk the mutation lineage chain from the "
        "parent seed and rehydrate pruned intermediates by hash",
    )
    tmin_parser.add_argument(
        "--corpus-dir",
        default=None,
        help="Corpus directory for lineage rehydration of pruned intermediates",
    )
    tmin_parser.add_argument(
        "--also-interesting",
        default=None,
        metavar="DIR",
        help="Save other-signature crashes met during reduction here "
        "(default: the crash file's directory)",
    )
    tmin_parser.add_argument(
        "--gallop-prefix",
        action="store_true",
        help="Find the shortest crashing prefix first (gallop + bisect, O(log n) runs); "
        "pays off when the crash needs a short prefix of a long input",
    )
    tmin_parser.add_argument(
        "--inprocess", action="store_true", help="Run a .so through the in-process loader"
    )
    tmin_parser.add_argument(
        "--inprocess-direct",
        action="store_true",
        help="Direct ctypes call (alone: direct_lite; with --inprocess: direct)",
    )
    tmin_parser.add_argument(
        "--inprocess-func",
        default=None,
        help="Function name for in-process runs (default: probe the .so)",
    )
    tmin_parser.add_argument(
        "--snapshot-restore",
        choices=[m.value for m in StateRestore],
        default=StateRestore.GLOBALS.value,
        help="Direct modes: 'globals' restores .data/.bss before each candidate, so "
        "verdicts do not depend on run order. Default: globals.",
    )
    tmin_parser.add_argument(
        "--no-snapshot-restore",
        dest="snapshot_restore",
        action="store_const",
        const=StateRestore.OFF.value,
        help="Disable --snapshot-restore.",
    )
    tmin_parser.set_defaults(func=cmd_tmin)

    # --- root-cause ---
    rc_parser = subparsers.add_parser(
        "root-cause",
        help="Isolate the minimal byte diff from a non-crashing input that causes a crash",
    )
    rc_parser.add_argument("target", help="Path to target binary")
    rc_parser.add_argument("crash_file", help="Path to crashing input file")
    rc_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    rc_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    rc_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    rc_parser.add_argument("-c", "--coverage", action="store_true", help="Enable SHM coverage")
    rc_parser.add_argument(
        "-d",
        "--corpus-dir",
        default=None,
        help="Corpus directory to search for the nearest non-crashing seed",
    )
    rc_parser.add_argument(
        "-b",
        "--baseline",
        default=None,
        help="Explicit non-crashing input to diff against (skips corpus search)",
    )
    rc_parser.add_argument(
        "--max-stages", type=int, default=200, help="Max ddmin stages (default: 200)"
    )
    rc_parser.add_argument(
        "--isolate-png-ihdr",
        action="store_true",
        help="Also isolate which PNG IHDR fields (and values) cause the crash",
    )
    rc_parser.add_argument(
        "--isolate-fields",
        default=None,
        metavar="SPEC",
        help="Also isolate which fixed-offset fields cause the crash; "
        "SPEC = NAME@OFFSET:SIZE[be|le][=V|V...],... (see core/field_spec.py)",
    )
    rc_parser.add_argument(
        "-O", "--output", default=None, help="Save the root-cause report to a file"
    )
    rc_parser.set_defaults(func=cmd_root_cause)

    # --- crash-bisect ---
    cb_parser = subparsers.add_parser(
        "crash-bisect",
        help="Bisect git history for the commit that introduces (or fixes) a crash",
    )
    cb_parser.add_argument("repo", help="Path to the git repository")
    cb_parser.add_argument("crash_file", help="Path to crashing input file")
    cb_parser.add_argument("--good", required=True, help="Known-good revision (no crash)")
    cb_parser.add_argument("--bad", default="HEAD", help="Known-bad revision (default: HEAD)")
    cb_parser.add_argument(
        "--target", required=True, help="Target binary path, relative to the repo root"
    )
    cb_parser.add_argument(
        "--build-cmd", required=True, help="Shell command that builds the target at each commit"
    )
    cb_parser.add_argument("-t", "--timeout", type=float, default=1, help="Run timeout (s)")
    cb_parser.add_argument(
        "--build-timeout", type=float, default=1800, help="Build timeout per commit (s)"
    )
    cb_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    cb_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    cb_parser.add_argument(
        "--fixed",
        action="store_true",
        help="Find the commit that FIXED the crash (--good crashes, --bad does not)",
    )
    cb_parser.add_argument(
        "--match",
        choices=["class", "exact", "any"],
        default="class",
        help="Crash identity: sanitizer+error type (default), full stack signature, or any crash",
    )
    cb_parser.add_argument("-O", "--output", default=None, help="Save the report to a file")
    cb_parser.set_defaults(func=cmd_crash_bisect)

    # --- crash-cluster (E4, Igor) ---
    cc_parser = subparsers.add_parser(
        "crash-cluster", help="Cluster crashes by root cause (coverage reduction + WL kernel)"
    )
    cc_parser.add_argument("target", help="Path to target binary")
    cc_parser.add_argument("crashes_dir", help="Directory holding crash_*.bin")
    cc_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    cc_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    cc_parser.add_argument(
        "--reduce-execs",
        type=int,
        default=REDUCE_EXECS,
        help=f"Coverage-reduction execs per crash (default: {REDUCE_EXECS})",
    )
    cc_parser.add_argument(
        "--wl-iters", type=int, default=WL_ITERS, help=f"WL relabel rounds (default: {WL_ITERS})"
    )
    cc_parser.add_argument(
        "--threshold",
        type=float,
        default=CLUSTER_THRESHOLD,
        help=f"Kernel similarity to link two crashes (default: {CLUSTER_THRESHOLD})",
    )
    cc_parser.add_argument(
        "--linkage",
        choices=[m.value for m in Linkage],
        default=Linkage.THRESHOLD.value,
        help="threshold: single linkage at --threshold; spectral: eigengap k + k-means (Igor)",
    )
    cc_parser.add_argument("--seed", type=int, default=None, help="RNG seed for reduction")
    cc_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    cc_parser.set_defaults(func=cmd_crash_cluster)

    # --- minimize ---
    min_parser = subparsers.add_parser(
        "minimize", help="Minimize corpus by removing redundant inputs"
    )
    min_parser.add_argument("target", help="Path to target binary")
    min_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    min_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    min_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    min_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    min_parser.add_argument("-c", "--coverage", action="store_true", help="Enable SHM coverage")
    min_parser.add_argument(
        "-o", "--output", default=None, help="Output directory (default: overwrite in-place)"
    )
    min_parser.add_argument(
        "--rate-distortion",
        action="store_true",
        help="Use rate-distortion optimal pruning (preserves coverage diversity)",
    )
    min_parser.add_argument(
        "--minimax-robust",
        action="store_true",
        help="Set-cover to --target-frac, then add backups for the seeds whose "
        "removal would lose the most edges (minimax single-seed loss). "
        "Overrides --rate-distortion.",
    )
    min_parser.add_argument(
        "--target-frac",
        type=float,
        default=0.95,
        help="Target coverage fraction for rate-distortion (default: 0.95)",
    )
    min_parser.add_argument(
        "--inprocess",
        action="store_true",
        help="With -c: replay through the in-process subprocess loader (C .so or "
        "Python module:function), like fuzz",
    )
    min_parser.add_argument(
        "--inprocess-direct",
        action="store_true",
        help="With -c: replay by direct ctypes call (alone: direct_lite; with "
        "--inprocess: direct). Target must not SIGSEGV",
    )
    min_parser.add_argument(
        "--inprocess-func",
        default="LLVMFuzzerTestOneInput",
        help="Function name for in-process replay (default: LLVMFuzzerTestOneInput)",
    )
    min_parser.add_argument(
        "-n",
        "--max-seeds",
        type=int,
        default=0,
        help="Max seeds to process, drawn uniformly at random (0=all). Allows batch minification.",
    )
    min_parser.add_argument(
        "--batch",
        action="store_true",
        help="Batch mode: track processed seeds across runs, always keep survivors, process remaining seeds",
    )
    min_parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible seed selection (default: None -> fixed fallback 0x5EED_5EED)",
    )
    min_parser.add_argument(
        "--edge-hist",
        action="store_true",
        help="With -c: print histograms of seeds by edge count and the edges/seed "
        "ratio, for the replayed corpus and for the kept set",
    )
    min_parser.add_argument(
        "--edge-components",
        action="store_true",
        help="With -c: print connected components of the seed Gram matrix "
        "(seeds sharing an edge) after stripping edges held by >10%% of seeds",
    )
    min_parser.add_argument(
        "--seed-cut",
        type=int,
        default=0,
        metavar="K",
        help="With -c: split the seeds into K >= 2 groups so that seeds sharing edges land in "
        "different groups (max-K-cut of the overlap graph) and print the cut weight",
    )
    min_parser.add_argument(
        "--seed-knn",
        type=int,
        default=0,
        metavar="K",
        help="With -c: build the approximate K-nearest-neighbour graph of the seeds "
        "(MinHash + NN-descent, no NxN matrix) and print its recall and how its components "
        "compare with the exact ones",
    )
    min_parser.add_argument(
        "--hall",
        action="store_true",
        help="With -c: keep a distinct seed for every rare edge (<= 3 owners) on top of "
        "the cover (Hall matching), and report the edges no distinct seed can cover",
    )
    min_parser.add_argument(
        "--count-aware",
        choices=[m.value for m in CountItems if m is not CountItems.OFF],
        default=None,
        help="With -c: cover (edge, hit-count) items instead of bare edges, so seeds that "
        "differ only in how often an edge ran are kept. 'bucket' = AFL count buckets (what "
        "the virgin map treats as new coverage), 'thermo' = nested count >= 2^k levels "
        "(fewer seeds kept)",
    )
    min_parser.add_argument(
        "--max-seed-bytes",
        type=int,
        default=0,
        help="With -c: keep seeds larger than N bytes without replaying them (0=off). "
        "Bounds replay time on corpora with a few huge inputs",
    )
    min_parser.add_argument(
        "--exact-cover-nodes",
        type=int,
        default=0,
        help="Branch-and-bound node budget after greedy set cover (0=off, 20000 is the "
        "core/set_cover default). Never keeps more seeds than greedy",
    )
    min_parser.set_defaults(func=cmd_minimize)

    # --- full-cover ---
    fc_parser = subparsers.add_parser(
        "full-cover",
        help="Minimal corpus that still reaches every edge in an edge-dump pickle",
    )
    fc_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    fc_parser.add_argument(
        "-e", "--edges", required=True, help="edge-dump pickle: {seed_id: edge ids}"
    )
    fc_parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output directory (default: move redundant seeds to corpus/pruned/)",
    )
    fc_parser.add_argument(
        "--allow-unreachable",
        action="store_true",
        help="Cover the reachable edges when the dump holds edges no seed on disk reaches",
    )
    fc_parser.set_defaults(func=cmd_full_cover)

    # --- edge-dump ---
    ed_parser = subparsers.add_parser(
        "edge-dump", help="Replay corpus, pickle {seed_id: edge ids} per seed (no pruning)"
    )
    ed_parser.add_argument("target", help="Path to target binary")
    ed_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    ed_parser.add_argument(
        "-o",
        "--out",
        action="append",
        required=True,
        help="Output file, format by extension: .pkl (pickle) or .sqlite "
        "(edges(edge_id PK, n_seeds) + edge_seeds). Repeat for both",
    )
    ed_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    ed_parser.add_argument(
        "--ensure-format-ids",
        action="store_true",
        help="Rename every file being read to its final format: seeds/<hh>/id_<hash> (canonical layout)",
    )
    ed_parser.add_argument(
        "-c",
        "--coverage",
        action="store_true",
        help="Enable SHM coverage (always on: edges need it; minimize parity)",
    )
    ed_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    ed_parser.add_argument(
        "--inprocess", action="store_true", help="Replay through the in-process loader"
    )
    ed_parser.add_argument(
        "--inprocess-direct",
        action="store_true",
        help="Direct ctypes call (alone: direct_lite; with --inprocess: direct)",
    )
    ed_parser.add_argument(
        "--inprocess-func",
        default="LLVMFuzzerTestOneInput",
        help="Function name for in-process replay (default: LLVMFuzzerTestOneInput)",
    )
    ed_parser.add_argument(
        "--max-seed-bytes", type=int, default=0, help="Skip seeds larger than N bytes (0=off)"
    )
    ed_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    ed_parser.add_argument(
        "-n",
        "--max-seeds",
        type=int,
        default=0,
        help="Max new seeds to replay, in corpus order (0=all); seeds already in the "
        "outputs do not count, so reruns continue. Sets the progress total: a "
        "seeds.tar.gz corpus then shows an ETA",
    )
    ed_parser.add_argument(
        "--push-on-finish",
        action="append",
        nargs="?",
        const="",
        default=None,
        metavar="URL",
        help="Push a summary when the run ends (repeatable; same URL forms as "
        "--push-on-crash). Bare flag: URLs from $FUZZER_PUSH_URL",
    )
    ed_parser.set_defaults(func=cmd_edge_dump)

    # --- genseed ---
    genseed_parser = subparsers.add_parser(
        "genseed", help="Write from-scratch seeds for a format into a corpus dir"
    )
    genseed_parser.add_argument(
        "format",
        nargs="?",
        default="all",
        help="Format name (see core.format_generators.FORMATS), or 'all' (default)",
    )
    genseed_parser.add_argument(
        "-d", "--corpus", required=True, help="Destination corpus directory"
    )
    genseed_parser.add_argument(
        "-n", "--count", type=int, default=1, help="Seeds per format (default: 1)"
    )
    genseed_parser.add_argument(
        "--max-len", type=int, default=4096, help="Max seed length in bytes (default: 4096)"
    )
    genseed_parser.add_argument(
        "--seed", type=int, default=None, help="RNG seed for reproducible generation"
    )
    genseed_parser.add_argument(
        "--fsm",
        default=None,
        metavar="FILE",
        help="Generate from a constraint-labelled FSM spec instead of a format",
    )
    genseed_parser.add_argument(
        "--euler-seed",
        action="store_true",
        help="With --fsm: also write the fewest messages that walk every live "
        "transition (Chinese postman + Hierholzer; one when the FSM allows)",
    )
    genseed_parser.set_defaults(func=cmd_genseed)

    # --- replay ---
    replay_parser = subparsers.add_parser("replay", help="Replay a crash input against the target")
    replay_parser.add_argument("target", help="Path to target binary")
    replay_parser.add_argument(
        "crash_file",
        nargs="+",
        help="Crash input files or dirs: a dir replays every input below it "
        "(skips .json/.txt/.log)",
    )
    replay_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    replay_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    replay_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    replay_parser.add_argument(
        "--inprocess", action="store_true", help="Replay through the in-process loader"
    )
    replay_parser.add_argument(
        "--inprocess-direct",
        action="store_true",
        help="Direct ctypes call (alone: direct_lite; with --inprocess: direct)",
    )
    replay_parser.add_argument(
        "--inprocess-func",
        default=None,
        help="Function name for in-process replay (default: probe the .so)",
    )
    replay_parser.add_argument(
        "-N",
        "--repeat",
        type=int,
        default=1,
        help="Replay N times on one runner; prints the reproduction rate (default: 1)",
    )
    replay_parser.add_argument(
        "--snapshot-restore",
        choices=[m.value for m in StateRestore],
        default=StateRestore.OFF.value,
        help="Direct modes: 'globals' restores .data/.bss before each exec, as fuzz "
        "does by default. Default: off (repeats keep state).",
    )
    replay_parser.add_argument(
        "--no-snapshot-restore",
        dest="snapshot_restore",
        action="store_const",
        const=StateRestore.OFF.value,
        help="Disable --snapshot-restore.",
    )
    replay_parser.set_defaults(func=cmd_replay)

    # --- probe-size ---
    probe_parser = subparsers.add_parser(
        "probe-size",
        help="Find the seed repeat count where the target times out/crashes (egg-drop)",
    )
    probe_parser.add_argument("target", help="Path to target binary")
    probe_parser.add_argument("seed", help="Input file repeated to grow the input")
    probe_parser.add_argument(
        "--max-repeat",
        type=int,
        default=PROBE_MAX_REPEAT,
        help=f"Largest repeat count probed (default: {PROBE_MAX_REPEAT})",
    )
    probe_parser.add_argument(
        "-k",
        "--failures",
        type=int,
        default=PROBE_FAILURES,
        help=f"Failing execs (timeouts/OOMs) allowed (default: {PROBE_FAILURES})",
    )
    probe_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    probe_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    probe_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    probe_parser.set_defaults(func=cmd_probe_size)

    # --- triage ---
    triage_parser = subparsers.add_parser(
        "triage",
        help="Classify how a slow seed's cost grows with size (log-log slope: ~1 linear, ~2 quadratic)",
    )
    triage_parser.add_argument("target", help="Path to target binary or .so")
    triage_parser.add_argument(
        "seeds", nargs="+", help="Seed files or dirs (a dir triages every input below it)"
    )
    triage_parser.add_argument(
        "--shape",
        action="append",
        choices=["whole", "run", "region"],
        help="How to grow the seed; repeatable (default: whole and run). "
        "whole = repeat the input, run = extend its longest run of one byte, "
        "region = repeat --region",
    )
    triage_parser.add_argument(
        "--region",
        type=_parse_region,
        default=None,
        metavar="START:END",
        help="Byte span [START, END) to repeat (adds the region shape)",
    )
    triage_parser.add_argument(
        "--metric",
        choices=["auto", *TRIAGE_METRICS],
        default="auto",
        help="Cost per run: cpu (child CPU time, getrusage), instructions / task_clock "
        "(perf counters: attached after the child starts, so short runs undercount "
        "under load), wall; auto = cpu (default: auto)",
    )
    triage_parser.add_argument(
        "--points", type=int, default=4, help="Usable sizes to fit per shape (default: 4)"
    )
    triage_parser.add_argument(
        "--repeat", type=int, default=3, help="Runs per size, min taken (default: 3)"
    )
    triage_parser.add_argument(
        "--budget",
        type=float,
        default=60.0,
        help="Seconds per seed and shape; the ladder stops before crossing it (default: 60)",
    )
    triage_parser.add_argument(
        "--max-bytes",
        type=int,
        default=16 << 20,
        help="Largest grown input in bytes (default: 16 MiB)",
    )
    triage_parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=1,
        help="Per-run timeout in seconds; a timed-out size makes the shape unknown (default: 1)",
    )
    triage_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    triage_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    triage_parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    triage_parser.set_defaults(func=cmd_triage)

    # --- verify ---
    verify_parser = subparsers.add_parser(
        "verify", help="Re-run crashes with ASAN target to confirm memory bugs"
    )
    verify_parser.add_argument("asan_target", help="Path to ASAN-instrumented target binary")
    verify_parser.add_argument("crashes_dir", help="Directory containing crash input files")
    verify_parser.add_argument("-t", "--timeout", type=float, default=1, help="Timeout in seconds")
    verify_parser.add_argument(
        "-F", "--file-mode", action="store_true", help="Write input to temp file instead of stdin"
    )
    verify_parser.add_argument(
        "--no-core-sidecar",
        action="store_true",
        help="Do not keep the full <stem>.core next to each crash (extracted input is still kept)",
    )
    verify_parser.add_argument(
        "--core-sidecar-max-mb",
        type=float,
        default=256.0,
        help="Skip the .core sidecar when the core is larger than this many MiB (0 = no cap)",
    )
    verify_parser.set_defaults(func=cmd_verify)

    # --- mutants-build / mutants-score (docs/action_plan_mutant_kill_metric.md) ---
    mb_parser = subparsers.add_parser(
        "mutants-build", help="Build a mutant set for the mutant-kill metric"
    )
    mb_parser.add_argument("src", help="C source to mutate (e.g. fuzzgoatNoVulns.c)")
    mb_parser.add_argument(
        "--wrapper", required=True, help="Wrapper exposing fuzz_shm_run (targets/*_read.c)"
    )
    mb_parser.add_argument(
        "-o", "--out", required=True, help="Output directory (cached by build key)"
    )
    mb_parser.add_argument(
        "-I", "--include", action="append", default=[], help="Include directory (repeatable)"
    )
    mb_parser.add_argument(
        "--cap", type=_positive_int_arg, default=None, help="Max sites kept (default: all)"
    )
    mb_parser.add_argument("--seed", type=int, default=1, help="Site sampling seed (default: 1)")
    mb_parser.add_argument(
        "-j", "--jobs", type=_positive_int_arg, default=os.cpu_count() or 1, help="Parallel builds"
    )
    mb_parser.set_defaults(func=cmd_mutants_build)

    ms_parser = subparsers.add_parser(
        "mutants-score", help="Score a corpus by the mutants it kills"
    )
    ms_parser.add_argument("kill_set", help="Directory built by mutants-build")
    ms_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    ms_parser.add_argument(
        "-j", "--jobs", type=_positive_int_arg, default=os.cpu_count() or 1, help="Parallel mutants"
    )
    ms_parser.add_argument(
        "--timeout-ms",
        type=_positive_int_arg,
        default=None,
        help="Per-input timeout in ms (default: 1000)",
    )
    ms_parser.add_argument(
        "--confirm",
        choices=("rerun", "none"),
        default="rerun",
        help="Re-run each killing input alone before counting the kill (default: rerun)",
    )
    ms_parser.set_defaults(func=cmd_mutants_score)

    # --- sarif ---
    sarif_parser = subparsers.add_parser(
        "sarif", help="Export crashes as a SARIF 2.1.0 log (GitHub code scanning)"
    )
    sarif_parser.add_argument("crashes_dir", help="Directory of saved crashes (.json sidecars)")
    sarif_parser.add_argument(
        "-o", "--output", default="crashes.sarif", help="Output file (default: crashes.sarif)"
    )
    sarif_parser.add_argument(
        "--src-root",
        default="",
        metavar="DIR",
        help="Source root paths are made relative to (default: absolute file:// URIs)",
    )
    sarif_parser.set_defaults(func=cmd_sarif)

    # --- import ---
    from fuzzer_tool.services.import_corpus import PCAP_FRAMINGS, PCAP_WINDOW

    import_parser = subparsers.add_parser(
        "import", help="Import corpus from AFL/libFuzzer/honggfuzz/packet captures"
    )
    import_parser.add_argument("source_dir", help="Source directory")
    import_parser.add_argument("-d", "--corpus", required=True, help="Destination corpus directory")
    import_parser.add_argument(
        "-o", "--crashes", default=None, help="Destination crashes directory"
    )
    import_parser.add_argument(
        "--format",
        choices=["afl", "libfuzzer", "honggfuzz", "pcap"],
        default="afl",
        help="Source format (default: afl)",
    )
    import_parser.add_argument(
        "--window",
        type=int,
        default=PCAP_WINDOW,
        help=f"pcap: consecutive packets per seed (default: {PCAP_WINDOW})",
    )
    import_parser.add_argument(
        "--framing",
        choices=PCAP_FRAMINGS,
        default=PCAP_FRAMINGS[0],
        help=f"pcap: per-packet length prefix (default: {PCAP_FRAMINGS[0]})",
    )
    import_parser.add_argument(
        "--autotokens",
        default=None,
        metavar="FILE",
        help="Also tokenize the destination corpus into a whole-token "
        "AFL-format dictionary written to FILE",
    )
    import_parser.set_defaults(func=cmd_import)

    # --- rank ---
    rank_parser = subparsers.add_parser("rank", help="Rank corpus seeds by interestingness")
    rank_parser.add_argument("target", help="Path to target binary")
    rank_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    rank_parser.add_argument(
        "-n", "--top", type=int, default=10, help="Number of top seeds to show"
    )
    rank_parser.add_argument(
        "--dump",
        default=None,
        metavar="PREFIX",
        help="Dump top seeds to files named PREFIX.0, PREFIX.1, ...",
    )
    rank_parser.add_argument(
        "--sort",
        choices=[m.value for m in RankSort],
        default=RankSort.SCORE.value,
        help="score (default): composite interestingness | density: edges hit per bit, "
        "densest first (needs a prior run's edge_tracker state).",
    )
    rank_parser.set_defaults(func=cmd_rank)

    compact_parser = subparsers.add_parser(
        "compact-seeds",
        help="Move pruned seeds out of seeds.zip into seeds/pruned/ (corpus must be idle)",
    )
    compact_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    compact_parser.set_defaults(func=cmd_compact_seeds)

    # --- estimate ---
    est_parser = subparsers.add_parser(
        "estimate",
        help="Estimate executions to first crash",
    )
    est_parser.add_argument("target", help="Path to target binary")
    est_parser.add_argument("--corpus", required=True, help="Corpus directory")
    est_parser.add_argument(
        "--calibrate",
        type=int,
        default=1000,
        help="Number of calibration executions (default: 1000)",
    )
    est_parser.set_defaults(func=cmd_estimate)

    # --- sweep ---
    sweep_parser = subparsers.add_parser("sweep", help="Linearly scan corpus for missed crashes")
    sweep_parser.add_argument("target", help="Path to target binary")
    sweep_parser.add_argument("-d", "--corpus", required=True, help="Corpus directory")
    sweep_parser.add_argument("-o", "--crashes", default=None, help="Crashes output directory")
    sweep_parser.add_argument(
        "-t", "--timeout", type=float, default=1, help="Timeout per seed in seconds"
    )
    sweep_parser.add_argument(
        "-F",
        "--file-mode",
        action="store_true",
        help="Write input to temp file instead of stdin",
    )
    sweep_parser.add_argument(
        "-A",
        "--target-args",
        nargs=argparse.REMAINDER,
        help="Target arguments ({file} placeholder)",
    )
    sweep_parser.add_argument(
        "-n", "--max-seeds", type=int, default=0, help="Max seeds to sweep (0=all)"
    )
    sweep_parser.set_defaults(func=cmd_sweep)

    # --- ppmd ---
    ppmd_parser = subparsers.add_parser(
        "ppmd",
        help="Analyze corpus compressibility with PPMD",
    )
    ppmd_parser.add_argument(
        "-d",
        "--corpus",
        required=True,
        help="Corpus directory",
    )
    ppmd_parser.add_argument(
        "-g",
        "--graph",
        default=None,
        help="Output graph PNG file (e.g. graph.png)",
    )
    ppmd_parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Show top N most/least novel seeds (default: 10)",
    )
    ppmd_parser.set_defaults(func=cmd_ppmd)

    # --- negative-bloom ---
    neg_parser = subparsers.add_parser(
        "negative-bloom",
        help="Build a negative-bloom filter from a corpus directory.",
    )
    neg_parser.add_argument(
        "-d",
        "--corpus",
        required=True,
        help="Corpus directory",
    )
    neg_parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Output bloom file path (e.g. neg.pkl.gz); an existing file is extended",
    )
    neg_parser.add_argument(
        "--batch-size",
        type=int,
        default=NEG_BLOOM_BATCH,
        help=f"Seeds read per batch (default: {NEG_BLOOM_BATCH}); 0 loads the whole corpus at once",
    )
    neg_parser.set_defaults(func=cmd_negative_bloom)

    # --- registry ---
    reg_parser = subparsers.add_parser(
        "registry",
        help="List/query registered ops, analyzers and schedulers",
        description="Examples: registry ops 'png*' | registry schedulers -c seed "
        "| registry analyzers -v | registry ops --categories",
    )
    reg_parser.add_argument("kind", choices=[k.value for k in RegistryKind])
    reg_parser.add_argument("pattern", nargs="?", help="Name glob (*?[) or substring; '-' == '_'")
    reg_parser.add_argument("-c", "--category", help="Only this category/family")
    reg_parser.add_argument("-v", "--verbose", action="store_true", help="Show details")
    reg_parser.add_argument(
        "--categories", action="store_true", help="Print category counts instead"
    )
    reg_parser.set_defaults(func=cmd_registry)
    return _Parsers(parser, fuzz_parser)


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    parser, fuzz_parser = _build_parser()
    args = parser.parse_args()

    # Default to fuzz if no subcommand given
    if args.command is None:
        # Re-parse with fuzz defaults for backwards compatibility
        sys.argv.insert(1, "fuzz")
        args = parser.parse_args()

    if getattr(args, "print_timestamp", False):
        _enable_timestamp_print()

    if args.command == "fuzz" and getattr(args, "hail_mary", False):
        _apply_hail_mary(args, fuzz_parser)

    if args.command == "fuzz" and getattr(args, "lightweight", False):
        _apply_lightweight(args, fuzz_parser)

    if args.command == "fuzz" and args.no_markov and (args.markov or args.markov_gen):
        fuzz_parser.error("--no-markov conflicts with --markov/--markov-gen")

    if args.command == "fuzz" and getattr(args, "preset_ledger", False):
        _apply_preset_ledger(args, fuzz_parser)

    return args.func(args)
