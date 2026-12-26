"""Fuzzer orchestration: coordinates mutations, execution, and coverage."""

import atexit
import collections
import contextlib
import itertools
import logging
import math
import os
import pwd
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import weakref
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING

from fuzzer_tool.core.colorization import ColorMode
from fuzzer_tool.core.edge_clusters import CLUSTER_JACCARD
from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool, reseed_default_rand_pool
from fuzzer_tool.core.rss_guard import RssAction, RssGuard
from fuzzer_tool.core.tuple_walk import TupleWalk

if TYPE_CHECKING:
    from fuzzer_tool.services.corpus_manager import PoissonDiskAdmission as _PoissonDiskAdmission
from array import array
from pathlib import Path

try:
    import numpy as np  # noqa: F401

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False

from fuzzer_tool.adapters import libc_mem, process, seed_zip
from fuzzer_tool.adapters.filesystem import DeltaStore, without_timeout_seeds
from fuzzer_tool.adapters.memfd_input import ALIAS_ENV, INPUT_PATH_ENV, MemfdInput
from fuzzer_tool.adapters.process import (
    _child_pids,
    _is_live_direct_child,
    disable_aslr,
    reset_env_cache,
)
from fuzzer_tool.adapters.respawn_backoff import RespawnBackoff
from fuzzer_tool.adapters.sancov_tables import SANCOV_ENV, SancovTables
from fuzzer_tool.adapters.seed_zip import ZipMode
from fuzzer_tool.adapters.shm import (
    MAX_COUNT_GROWTH_FACTOR,
    TOUCHED_SCAN_MIN_ENTRIES,
    BlockBitmapShm,
    SharedVirgin,
    ShmCoverage,
    _cleanup_if_alive,
    unstable_slots,
)
from fuzzer_tool.adapters.tcp_seed import DEFAULT_HOST as TCP_DEFAULT_HOST
from fuzzer_tool.adapters.tcp_seed import TcpSeedInbox
from fuzzer_tool.core import z3_budget
from fuzzer_tool.core.analyzers.analyzer_distance import DistanceMetric
from fuzzer_tool.core.analyzers.analyzer_elo import POS_STRATEGY_PREFIX, strategy_display_name
from fuzzer_tool.core.analyzers.analyzer_recurrence import Novelty
from fuzzer_tool.core.analyzers.analyzer_transfer_entropy import TECorrection
from fuzzer_tool.core.bloom import BloomFilter
from fuzzer_tool.core.byte_edge_cpa import ByteEdgeCpa
from fuzzer_tool.core.byte_entropy import byte_entropy_pct
from fuzzer_tool.core.byte_pca import Rotation
from fuzzer_tool.core.cadence import due, phase_of
from fuzzer_tool.core.chaos import InertiaMode
from fuzzer_tool.core.clock import WALL_CLOCK, Clock, ClockMode, clock_of
from fuzzer_tool.core.cmplog import CmplogRecords, DedupScope, RecordChannel
from fuzzer_tool.core.cost_ledger import cost_samples, seed_exec_us
from fuzzer_tool.core.count_min import PathCount
from fuzzer_tool.core.coverage_noise import (
    NOISE_PROBE_VARIANTS,
    AdmissionMonitor,
    NoiseVerdict,
    classify_noise,
    tail_variants,
)
from fuzzer_tool.core.crash_cov import CrashCoverage
from fuzzer_tool.core.crash_explore import CrashExplorer
from fuzzer_tool.core.dirichlet import AlphaMode, DirichletPicker
from fuzzer_tool.core.edge_density import bloat_factor
from fuzzer_tool.core.edge_tracker import CALIBRATION_PRUNE_SLACK, EdgeStore, EvictTie
from fuzzer_tool.core.elf import (
    _ET_DYN,
    SHM_LAYOUT_CURRENT,
    ByteOrder,
    byte_order,
    detect_elf_type,
    detect_shm_layout,
    is_elf_executable,
    parse_sancov_guard_count,
)
from fuzzer_tool.core.elo_stale_bench import StaleBench
from fuzzer_tool.core.exec_timer import ExecTimer
from fuzzer_tool.core.fair_queue import SmoothWRR, WeightedFairQueue
from fuzzer_tool.core.format_seed_generator import FormatSeedGenerator
from fuzzer_tool.core.fox_newton import SecantLog
from fuzzer_tool.core.gravity import GravityModel, SpliceDonor
from fuzzer_tool.core.hashing import key16
from fuzzer_tool.core.impossible import CandidateSieve
from fuzzer_tool.core.markov import MARKOV_SECTION, MarkovChain, MarkovEnsemble
from fuzzer_tool.core.metropolis import accept_prob, path_energy
from fuzzer_tool.core.mi import MI_MAX_POSITIONS, MutualInformationTracker
from fuzzer_tool.core.multiple_testing import collect_and_correct
from fuzzer_tool.core.mutant_dedup import MutantDedup
from fuzzer_tool.core.nb_gate import (
    DEFAULT_EPS,
    DEFAULT_LIFT,
    GateMode,
    pos_bucket,
    size_bucket,
)
from fuzzer_tool.core.novelty_confirm import COV_RETRY_MAX, confirm_runs
from fuzzer_tool.core.novelty_hist import NoveltyHist
from fuzzer_tool.core.one_fifth import DEFAULT_TARGET as ONE_FIFTH_TARGET
from fuzzer_tool.core.one_fifth import OneFifthRule
from fuzzer_tool.core.operator_registry import REGISTRY
from fuzzer_tool.core.orbit_dedup import DEFAULT_PROBE_PERIOD, OrbitProbe, canonical
from fuzzer_tool.core.percolation import CoverageRegime
from fuzzer_tool.core.plateau import PlateauGroups
from fuzzer_tool.core.reject_stats import RejectStats
from fuzzer_tool.core.rng_health import quick_health_check, structure_check
from fuzzer_tool.core.run_mode import CrashReward, InputPlacement, RunMode, StateRestore, Switch
from fuzzer_tool.core.running_stats import RunningMoments
from fuzzer_tool.core.sanitizer import SanitizerReport
from fuzzer_tool.core.scaling_exponent import ScalingExponentDetector
from fuzzer_tool.core.schedulers import (
    AntColonyScheduler,
    AutoDUCBScheduler,
    BayesUCBScheduler,
    BOGPUCBScheduler,
    C2UCBScheduler,
    CanaryScheduler,
    CMAESScheduler,
    ConsolidatedV1Scheduler,
    ConsolidatedV2Scheduler,
    ContextualLinUCBScheduler,
    CorralScheduler,
    CUCBScheduler,
    CUSUM_UCBScheduler,
    DUCBScheduler,
    EpsilonGreedyScheduler,
    EXP3IXScheduler,
    Exp3Scheduler,
    Exp4Scheduler,
    FEWAScheduler,
    FPLScheduler,
    GammaPoissonScheduler,
    GPUCBScheduler,
    GradientBanditScheduler,
    HierarchicalBanditScheduler,
    IDSScheduler,
    KalmanTSScheduler,
    KL_DUCBScheduler,
    KL_SWUCBScheduler,
    LasVegasScheduler,
    LearningAutomatonScheduler,
    MonteCarloScheduler,
    MOptScheduler,
    MOSSScheduler,
    MultiScaleUCBScheduler,
    PHEScheduler,
    ReactiveGradientScheduler,
    RegretMatchingScheduler,
    ReplicatorScheduler,
    RoundRobinScheduler,
    ScaleUCBScheduler,
    SoftmaxScheduler,
    SuccessiveEliminationScheduler,
    SWUCBScheduler,
    TopKScheduler,
    TsallisINFScheduler,
    WhittleIndexScheduler,
)
from fuzzer_tool.core.schedulers.op_consolidated_v1 import PriorMode
from fuzzer_tool.core.schedulers.op_ducb import DUCB_PER_ARM
from fuzzer_tool.core.schedulers.op_hill_climb import OpHillClimbScheduler
from fuzzer_tool.core.schedulers.op_hrrn import OpHRRNScheduler
from fuzzer_tool.core.schedulers.op_p2c import OpP2CScheduler
from fuzzer_tool.core.schedulers.op_pair_cover import PairCoverScheduler
from fuzzer_tool.core.schedulers.op_qlearn import OpQLearnScheduler
from fuzzer_tool.core.schedulers.op_stride import OpStrideScheduler
from fuzzer_tool.core.schedulers.op_swucb import SWUCB_PER_ARM
from fuzzer_tool.core.schedulers.op_tabu import OpTabuScheduler
from fuzzer_tool.core.schedulers.pos_base import Outcome
from fuzzer_tool.core.schedulers.seed_aimd import SeedAIMDScheduler
from fuzzer_tool.core.schedulers.seed_bfq import SeedBFQScheduler
from fuzzer_tool.core.schedulers.seed_branch import FrontierRank
from fuzzer_tool.core.schedulers.seed_codel import SeedCoDelScheduler
from fuzzer_tool.core.schedulers.seed_consolidated import SeedConsolidatedScheduler
from fuzzer_tool.core.schedulers.seed_dpp import SeedDPPScheduler
from fuzzer_tool.core.schedulers.seed_eevdf import SeedEEVDFScheduler
from fuzzer_tool.core.schedulers.seed_fess import FessMode, SeedFessScheduler
from fuzzer_tool.core.schedulers.seed_frontier import DEFAULT_P_FRONTIER
from fuzzer_tool.core.schedulers.seed_gram import SeedGramScheduler
from fuzzer_tool.core.schedulers.seed_lottery import SeedLotteryScheduler
from fuzzer_tool.core.schedulers.seed_mlfq import SeedMLFQScheduler
from fuzzer_tool.core.schedulers.seed_newest import DEFAULT_P_NEWEST, SeedNewestScheduler
from fuzzer_tool.core.schedulers.seed_p2c import SeedP2CScheduler
from fuzzer_tool.core.schedulers.seed_sfq import SeedSFQScheduler
from fuzzer_tool.core.schedulers.seed_stride import SeedStrideScheduler
from fuzzer_tool.core.schedules import (
    ENTROPY_RANDOM_PCT,
    ENTROPY_SPARSE_PCT,
    SeedScorer,
    compute_mean_log_n_fuzz,
)
from fuzzer_tool.core.secretary import DEFAULT_EXPLORATION_FRAC, SecretaryStopping
from fuzzer_tool.core.seed_quality import BayesianSeedQuality
from fuzzer_tool.core.set_cover import quick_cover
from fuzzer_tool.core.shapley import ShapleyAttribution
from fuzzer_tool.core.shim_health import (
    SELF_TEST_INPUT,
    SHIM_HEALTH_PERIOD,
    SHIM_STDERR_TAG,
    Attach,
    ShimWatch,
    WriteGuard,
    export_alloc_sizes,
    export_ctx_sensitive,
    export_stack_depth,
    export_touched_atomic,
    export_wguard,
    self_test_issues,
)
from fuzzer_tool.core.skipdet import SkipDetector
from fuzzer_tool.core.slopt import SloptBatchBandit
from fuzzer_tool.core.stack_depth import StackMax
from fuzzer_tool.core.swarm import (
    DEFAULT_SEED_ROUNDS,
    DEFAULT_SWARM_PROB,
    SCOPE_ROUND,
    SWARM_SCOPES,
    check_prob,
)
from fuzzer_tool.core.target_schedule import TargetSchedule
from fuzzer_tool.core.validity import ValidityChannel, graded_validity_factor
from fuzzer_tool.core.waypoints import NO_STRATUM
from fuzzer_tool.core.weizz_tags import parsed_fraction_from_meta
from fuzzer_tool.services.advisors import AdvisorCtx, AdvisorStage, default_advisors
from fuzzer_tool.services.affine_mod import MAX_SEARCH_EXECS as AFFINE_MOD_EXECS
from fuzzer_tool.services.affine_mod import AffineMod, Families
from fuzzer_tool.services.c11_channel import C11Channel
from fuzzer_tool.services.corpus_manager import TRACE_EDGES, CorpusManager
from fuzzer_tool.services.crash_gdb import CrashGdbQueue
from fuzzer_tool.services.crash_shrink import CrashShrinker
from fuzzer_tool.services.favored_cover import favored_cover
from fuzzer_tool.services.fuzz_round import SMT_QUEUE_MAX, FuzzRound
from fuzzer_tool.services.i2s_fixpoint import I2SFixpoint
from fuzzer_tool.services.ijon_channel import DEFAULT_SCHEDULE_MAXMAP, IjonChannel
from fuzzer_tool.services.maintenance import MaintenanceJob, MaintenanceQueue
from fuzzer_tool.services.operators import _DELOCALISED_OPS, OperatorEngine, operator_strategy_pool
from fuzzer_tool.services.position_arena import POSITION_STRATEGY_NAMES, PositionArena
from fuzzer_tool.services.ptrace_coverage import (
    PtraceCoverage,
)
from fuzzer_tool.services.runner import TargetRunner
from fuzzer_tool.services.sand import SandForwarder, Symbolize, start_runner
from fuzzer_tool.services.seed_picker import SeedPicker
from fuzzer_tool.services.seed_stage import SeedStage
from fuzzer_tool.services.stats import StatsReporter
from fuzzer_tool.services.target_arena import TargetArena
from fuzzer_tool.services.tcp_ingest import Admission, TcpIngest, TcpMode
from fuzzer_tool.services.uninit_probe import UninitProbe
from fuzzer_tool.services.value_profile import ValueProfile, ValueProfileChannel

log = logging.getLogger(__name__)

_shutdown = False

# CEM α when nothing is fittable yet under --dirichlet-alpha learned (Laplace).
_CEM_ALPHA_FALLBACK = 1.0

# Strategy names pre-registered with the Elo tracker (single source of truth
# for the pre-registration loop and the meta-scheduler log line).
_OPERATOR_STRATEGY_NAMES = (
    "consolidated_v2",
    "consolidated_v1",
    "replicator",
    "bandit",
    "mopt",
    "cem",
    "exp3",
    "exp4",
    "eps_greedy",
    "softmax",
    "topk",
    "hierarchical",
    "gp_ucb",
    "bo_gp_ucb",
    "contextual",
    "cmaes",
    "ducb",
    "swucb",
    "kl_ducb",
    "kl_swucb",
    "cucb",
    "cusum_ucb",
    "ducb_auto",
    "ms_ucb",
    "scale_ucb",
    "fewa",
    "moss",
    "bayes_ucb",
    "c2ucb",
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
    "reactive",
    "invasion",
    "round_robin",
    "canary",
    "las_vegas",
)
_SEED_STRATEGY_NAMES = (
    "ga",
    "qea",
    "weighted",
    "pareto",
    "format",
    "bayesian",
    "markov",
    "boltzmann",
    "ecofuzz",
    "katz",
    "branch",
    "mcts",
    "alphabeta",
    "tang",
    "kruskal_count",
    "entropy_kl",
    "entropy_zscore",
    "entropy_deviation",
    "entropy_gradient",
    "entropy_loo",
    "content_novelty",
    "entropic",
    "good_turing",
    "residual",
    "strata",
    "round_robin",
    "drr",
    "diverse",
    "mlfq",
    "stride",
    "eevdf",
    "bfq",
    "sfq",
    "codel",
    "aimd",
    "p2c",
    "newest",
    "consolidated",
    "frontier",
    "dpp",
    "gram",
    "lottery",
    "fess",
    "gittins",
)


_kill_children_enabled = os.environ.get("FUZZER_DISABLE_KILL_CHILDREN", "") not in (
    "1",
    "true",
    "yes",
)

_environ_snapshot: dict[str, str] | None = None
"""os.environ as it stood before the first Fuzzer() in this process touched it.

Fuzzer.__init__ / run() write __AFL_DIST_SHM_ID, __AFL_SHM_ID, AFL_MAP_SIZE,
LD_PRELOAD (ASAN) and UBSAN_OPTIONS directly into the process environment,
because those keys have to be visible to subprocess.Popen()/os.exec* calls
made throughout the run. Only the cmplog shim's LD_PRELOAD edit was ever
restored (see the end of run()) -- the rest leaked into whatever ran next in
the same process: a second target in a multi-target session, a caller
embedding Fuzzer as a library, or the next test in a pytest run. Captured
once per process (not per Fuzzer instance) so a second Fuzzer() built while
the first is still mutating the environment doesn't re-baseline over those
mutations and adopt them as "original".
"""


def _snapshot_environ_once() -> None:
    global _environ_snapshot
    if _environ_snapshot is None:
        _environ_snapshot = dict(os.environ)


def _restore_environ() -> None:
    """Put os.environ back the way ``_snapshot_environ_once`` found it.

    Removes keys this process added and restores keys it changed. Safe to
    call more than once (idempotent) and safe to call from atexit (no
    exceptions escape).
    """
    global _environ_snapshot
    if _environ_snapshot is None:
        return
    with contextlib.suppress(Exception):
        for key in list(os.environ.keys()):
            if key not in _environ_snapshot:
                os.environ.pop(key, None)
        for key, value in _environ_snapshot.items():
            if os.environ.get(key) != value:
                os.environ[key] = value


"""Whether teardown SIGKILLs child process groups.

On by default: a fuzzer that exits leaving target processes behind will
exhaust the machine over a long campaign. It is switchable because the
teardown is destructive and not always wanted — when the fuzzer is embedded
in a larger process, driven by a supervisor that manages its own children,
or run under a debugger where killing the group would take the debugger with
it. The environment variable is read at import because the handlers install
at import; ``set_kill_children_enabled`` changes it afterwards, and the CLI
``--no-kill-children`` flag routes through that.
"""


def set_kill_children_enabled(enabled: bool) -> None:
    """Enable or disable the destructive part of teardown.

    Shutdown signalling still happens when disabled — only the SIGKILL of
    child process groups is suppressed, so the fuzzing loop still stops
    cleanly.
    """
    global _kill_children_enabled
    _kill_children_enabled = bool(enabled)


def _kill_children(sig=None, frame=None):
    global _shutdown
    _shutdown = True
    # SIGTERM/SIGINT are catchable: show where the fuzzer was executing
    # before tearing down children — a live answer to "what is it doing?".
    if sig is not None:
        try:
            import faulthandler

            faulthandler.dump_traceback()
        except Exception:
            pass
    if not _kill_children_enabled:
        return
    try:
        own_pgid = os.getpgrp()
    except OSError:
        own_pgid = None
    for pid in _child_pids():
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            pgid = os.getpgid(pid)
            # Children call os.setsid(), so a child's pgid is its own. If it
            # matches ours the pid was recorded before setsid ran, or the pid
            # has been reused — killing that group would SIGKILL the fuzzer
            # and everything sharing its group. A live direct child that has
            # not reached setsid yet is killed by pid alone (it would otherwise
            # outlive us); a reused pid is not our child, so it is left alone.
            if own_pgid is not None and pgid == own_pgid:
                if _is_live_direct_child(pid):
                    os.kill(pid, signal.SIGKILL)
                continue
            os.killpg(pgid, signal.SIGKILL)


def install_cleanup_handlers() -> bool:
    """Register teardown on atexit, SIGTERM and SIGINT.

    Returns False if the handlers could not be installed. ``signal.signal``
    only works on the main thread, so importing this module from a worker
    thread previously raised at import time; that is now reported rather
    than fatal.
    """
    atexit.register(_kill_children)
    atexit.register(_restore_environ)
    try:
        signal.signal(signal.SIGTERM, _kill_children)
        signal.signal(signal.SIGINT, _kill_children)
    except (ValueError, OSError):
        return False
    return True


install_cleanup_handlers()

# Native-fault diagnostics. faulthandler installs a *C-level* SIGSEGV/SIGBUS/
# SIGFPE/SIGABRT handler that dumps every thread's Python stack from signal
# context and then re-raises with the default action, so the process still
# dies with the right exit status and a core is still produced.
#
# This replaces a Python-level `signal.signal(SIGSEGV, _handle_sigsegv)` that
# printed a traceback and called sys.exit(1). That could not work and made
# real crashes harder to diagnose, in three ways:
#
#  * Python signal handlers do not run from signal context. The C shim sets a
#    flag and returns, and the flag is only checked between bytecodes -- but a
#    segfault is synchronous, so the faulting instruction re-executes
#    immediately and faults again before any Python runs.
#  * A fault raised inside a native extension (z3, numpy) or on a non-main
#    thread never reaches the main interpreter loop at all, so the handler
#    produced no output whatsoever.
#  * Owning the signal *suppressed* faulthandler, which does work. An
#    intermittent suite crash was silent for exactly this reason until
#    SIGSEGV was handed back -- see
#    docs/handover/handover_done_2026-09-06.md.
#
# Also registers SIGUSR1 for on-demand live traces: `kill -USR1 <fuzzer-pid>`
# dumps every thread's Python stack to stderr without killing the process.
# SIGKILL (kill -9) is uncatchable in-process -- for that, run with
# --stack-heartbeat, whose periodic main-thread stack file survives the kill.
#
# adapters/inprocess.py installs its own SIGSEGV handler around in-process
# target execution and restores it afterwards; that one is scoped to a call
# where a fault is an expected result rather than a bug, and is unaffected.
try:
    import faulthandler as _faulthandler

    if not _faulthandler.is_enabled():
        _faulthandler.enable()
    _faulthandler.register(signal.SIGUSR1)
except (AttributeError, OSError, ValueError):  # pragma: no cover - env-dependent
    pass


def _cleanup_tmp_dir(path: Path) -> None:
    """Remove temp directory on exit."""

    try:
        shutil.rmtree(path, ignore_errors=True)
    except Exception:
        log.debug("Failed to clean up %s", path, exc_info=True)


# ── Entropy rate tracking constants ─────────────────────────────────
# Execs between polls of the background GDB crash replay (a poll is one
# waitpid; a replay takes ~1-2 s, i.e. hundreds of execs).
CRASH_GDB_TICK_EXECS = 100
ENTROPY_HISTORY_MAX = 200  # max samples before trimming
ENTROPY_HISTORY_TRIM = 100  # keep this many after trim
ENTROPY_WINDOW = 4  # samples for rate-of-change computation
ENTROPY_FLAT_THRESHOLD = 0.001  # rate below which entropy is "flat"
# pos_centroid owns a cluster model when --edge-clusters is off: refit 4x the
# substrate cadence so a short run sees its gaps (fuzzgoat ~10 ms per refit).
POS_CLUSTERS_REFIT_EXECS = 500

# ── Adaptive timeout (--adaptive-timeout) ────────────────────────────────
# suggested_timeout() reads the empirical CDF, so it needs a settled one:
# below this many observations it is tracking the warm-up, not the target.
ADAPTIVE_TIMEOUT_MIN_SAMPLES = 200
# Relative change required before a retune is applied. Without a dead band
# the value chases its own tail -- every retune changes which inputs time
# out, which changes the distribution the next suggestion is drawn from.
ADAPTIVE_TIMEOUT_HYSTERESIS = 0.25
# Minimum execs between retunes, so a drifting target cannot turn this into
# a per-100-exec handshake with the loader.
ADAPTIVE_TIMEOUT_COOLDOWN_EXECS = 1_000
# Absolute floor. Below ~5ms the deadline is measuring scheduler noise; the
# loader clamps at 1ms independently (an all-zero itimer disarms).
ADAPTIVE_TIMEOUT_FLOOR = 0.005
# Ceiling, as a multiple of the timeout the caller asked for. Retuning is
# allowed to loosen -- a target slower than the default produces false
# timeouts, which is a correctness problem, not just a throughput one --
# but not without bound, or one pathological input drags the deadline up
# and every later hang costs that much wall clock.
ADAPTIVE_TIMEOUT_MAX_GROWTH = 10.0
# Min-cover stat: wait COVER_BUDGET x last solve time between solves (<= ~1/COVER_BUDGET overhead).
COVER_BUDGET = 50
# Block bitmap size when the target has no __sancov_guards section (.so builds,
# dlopen-only coverage): 512 KiB, ~4M guard sites.
BLOCK_BITMAP_DEFAULT_BITS = 1 << 22
MAX_CRASH_SIGS = 10_000  # max unique crash signatures before pruning old entries
# Crashing-input hashes kept (~109 B each). Forgetting is safe: a repeat input
# re-classifies to a known (or on-disk) signature and is not written again.
MAX_CRASH_HASHES = 200_000
KERNEL_CRASHES_MAX = 500  # max kernel-verified crashes retained
SEEN_HASHES_MAX = 200_000  # max unique seed hashes retained
EXEC_BLOOM_CAPACITY = 500_000  # executed-input filter capacity before generational wipe
EXEC_DEDUP_RETRIES = 3  # re-rolls of the mutation before executing a repeat anyway
RAW_PROBE_MIN = 10  # startup raw-speed probe: fewest target runs
RAW_PROBE_MAX = 100  # ... and most
# Operators stacked per input (-M). 1 beat 8 on clang-ASAN fuzzgoat (+94.5
# median edges, 19/20 seeds) and tied on png at 2.2x exec/s (DEEP_DIVE).
MUTATIONS_DEFAULT = 1
# Seed calibration prunes the edge tracker early once the per-seed edge sets
# hold this many (seed, edge) pairs (~100 bytes each), whatever the seed count.
CALIBRATION_EDGE_ENTRY_BUDGET = 40_000_000
CALIBRATION_PROGRESS_EVERY = 1000  # seeds between progress lines
RAW_PROBE_FALLBACK = b"\x00" * 64  # probe input when the corpus is empty
# Format seed generator: every FORMAT_SEED_EVERY_EXECS execs, queue up to
# FORMAT_SEED_BUDGET field-targeted variants of the last fuzzed seed.
FORMAT_SEED_EVERY_EXECS = 5_000
FORMAT_SEED_BUDGET = 32
ELO_MATCH_WINDOW_MAX = 1_000  # max Elo match history entries
META_STRATEGY_CHOICES_MAX = 1_000  # max meta-strategy choice history entries
# ── Structure-function detector ───────────────────────────────────────────
STRUCTURE_BUFFER_POW = 8  # 2^8 = 256 samples
STRUCTURE_MIN_SAMPLES = 8  # minimum before noise_type() returns a result

# ── Continuum diagnostics ─────────────────────────────────────────────
# Stats ticks between co-occurrence graph rebuilds, and pairs kept per
# rebuild. The rebuild is the only non-O(1) part of the continuum path.
CONTINUUM_GRAPH_TICKS = 10
CONTINUUM_GRAPH_PAIRS = 64
# ── Stall reseeding (--reseed-on-stall) ───────────────────────────────
# splitmix64 constants: the derived seed must decorrelate from `self.seed`
# even though it is a small additive offset away from it.  A bare
# `seed + count` would hand adjacent stalls near-identical Mersenne
# Twister states.
SEED_MIX_GAMMA = 0x9E3779B97F4A7C15  # odd, golden-ratio derived
SEED_MIX_A = 0xBF58476D1CE4E5B9
SEED_MIX_B = 0x94D049BB133111EB
SEED_MASK_64 = 0xFFFFFFFFFFFFFFFF
SEED_MASK_32 = 0xFFFFFFFF  # stall seeds are 32-bit
UNSEEDED_STALL_BASE = 0  # stall-seed base when the run has no --seed


def _current_rss_kb() -> int | None:
    """Return the process's *current* resident set size in KiB.

    ``/proc/self/statm`` field 2 is resident pages right now. Deliberately not
    ``getrusage().ru_maxrss``, which is the monotonic high-water mark: a
    threshold check against a peak can only ever latch on.

    Returns:
        Current RSS in KiB, or None if /proc is unavailable or unparseable.
    """
    try:
        with open("/proc/self/statm") as fh:
            resident_pages = int(fh.read().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return resident_pages * (os.sysconf("SC_PAGE_SIZE") // 1024)


# Symbols that mean the target can populate an edge bitmap: the shim's own
# (linked or preloaded) and clang's sancov callbacks.
# afl_custom_queue_get refusals in a row before a seed is fuzzed regardless.
_QUEUE_GET_MAX_SKIPS = 64
# Distinct flaky edge ids remembered for the --cov-retry summary; bounds memory.
FLAKY_IDS_MAX = 65536

_AFL_SYMS = ("__afl_area", "__afl_map_shm", "__sanitizer_cov")


def _target_order(targets: list[str]) -> ByteOrder:
    """Byte order shared by *targets*: cmplog and the aux segments have one each."""
    orders = {byte_order(t) for t in targets}
    if len(orders) > 1:
        raise RuntimeError("targets mix little- and big-endian; fuzz them in separate runs")
    return orders.pop()


def _big_endian_limits(target: str, c11: bool, persistent: bool, ltl) -> tuple[bool, bool]:
    """``(c11, persistent)`` for a big-endian target; raises on what cannot run at all."""
    if detect_elf_type(target) == _ET_DYN and not is_elf_executable(target):
        raise RuntimeError(f"{target} is a big-endian library; build it as an executable")
    if ltl is not None:
        raise RuntimeError("--ltl reads host-order events; not supported on a big-endian target")

    print("[*] Big-endian target: spawn per exec (needs qemu-user registered in binfmt_misc)")
    if c11 or persistent:
        print("[!] Big-endian target: --c11 and persistent mode disabled")
    return False, False


def afl_instrumentation_status(target_path: str) -> str:
    """Classify *target_path*'s edge instrumentation as present/absent/unknown.

    The third state is the point.  ``nm`` reports nothing at all for a
    stripped binary, so a plain boolean cannot tell "this target has no
    instrumentation" from "this target's symbol table was removed" — and a
    stripped, fully-instrumented target is a normal thing to be handed.
    Treating that as absent would fire the no-instrumentation warning on a
    run that is working perfectly, which is the fastest way to teach someone
    to ignore the warning.

    The rule, checked against every target shape in ``targets/``:

    - the static symbol table has entries and one of :data:`_AFL_SYMS` is
      among them (or among the dynamic ones)     -> ``"present"``
    - the static symbol table has entries and none match  -> ``"absent"``
    - the static symbol table is empty, or ``nm`` is unusable -> ``"unknown"``

    The dynamic table alone is not enough to rule instrumentation *out*:
    ``__afl_area`` lives in the static symtab, so a stripped target keeps
    thousands of dynamic symbols and none of the ones looked for here.

    Returns:
        One of ``"present"``, ``"absent"``, ``"unknown"``.
    """
    import subprocess

    def _nm(*flags: str) -> str | None:
        try:
            r = subprocess.run(
                ["nm", *flags, target_path],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout

    static = _nm()
    if static is None or not static.strip():
        # Stripped, or no nm on this box. Cannot distinguish; say so.
        return "unknown"
    dynamic = _nm("-D") or ""
    haystack = static + dynamic
    return "present" if any(s in haystack for s in _AFL_SYMS) else "absent"


def _detect_afl(target_path: str) -> bool:
    """True when *target_path* has AFL edge coverage instrumentation.

    Kept as the boolean face of :func:`afl_instrumentation_status` for the
    call sites that only need "should I print [AFL]".  Anything that decides
    whether to *warn* must use the tri-state instead — see the docstring
    there for why ``unknown`` must not collapse into ``False``.
    """
    return afl_instrumentation_status(target_path) == "present"


def _detect_distance(target_path: str) -> bool:
    """Check if a binary has the AFLGo distance channel compiled in.

    Only the shim under __AFL_DISTANCE_MODE defines __afl_dist_flush, so that
    symbol alone decides. The bare __sanitizer_cov_trace_pc symbol used to
    count too, but it is now defined in every build (gcc's trace-pc edge
    coverage needs it with the distance channel off), so it no longer says
    anything about distance.
    """
    import subprocess

    try:
        result = subprocess.run(
            ["nm", target_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "__afl_dist_flush" in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def _detect_cmplog(target_path: str) -> bool:
    """Check if a binary has cmplog or tracecmp built in.

    Recognizes either the symbol-based shim (__cmplog_reset) or the
    compiler-IR shim (__tracecmp_reset).
    """
    import subprocess

    cmplog_symbols = ("__cmplog_reset", "__tracecmp_reset")
    try:
        for flags in [[], ["-D"]]:
            result = subprocess.run(
                ["nm"] + flags + [target_path], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for sym in cmplog_symbols:
                    if sym in result.stdout:
                        return True
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False


def _detect_tracecmp_target(target_path: str) -> bool:
    """Check if a binary was compiled with -fsanitize-coverage=trace-cmp.

    Targets compiled with trace-cmp have undefined (U) references to
    __sanitizer_cov_trace_cmp{1,2,4,8} that must be resolved at runtime
    by tracecmp_shim.so or LD_PRELOAD.
    """
    import subprocess

    target_syms = ("__sanitizer_cov_trace_cmp1",)
    try:
        for flags in [[], ["-D"]]:
            result = subprocess.run(
                ["nm"] + flags + [target_path], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                for sym in target_syms:
                    if sym in result.stdout:
                        return True
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False


def _detect_asan(target_path: str) -> bool:
    """Detect if a binary is ASAN-instrumented by checking for __asan_init symbol."""
    import subprocess

    for flags in [[], ["-D"]]:
        try:
            r = subprocess.run(["nm"] + flags + [target_path], capture_output=True, timeout=10)
            if r.returncode == 0 and (
                b"__asan_init" in r.stdout or b"__asan_register_globals" in r.stdout
            ):
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return False


# Plain ASAN report entries; recover-mode sites call the *_noabort variants.
_ASAN_REPORT_PREFIXES = (b"__asan_report_load", b"__asan_report_store")
_NOABORT_SUFFIX = b"_noabort"


def _asan_fatal_in_process(target_path: str) -> bool:
    """True when *target_path* has ASAN checks that end the process on report.

    A strong import (`U`) of a plain report entry is a check site compiled
    without -fsanitize-recover=address; in a recover build those names stay
    weak (`w`). In-process (direct_lite) needs every check recoverable: a
    fatal one runs ASAN's Die() inside the fuzzer, and halt_on_error=0
    cannot stop it.
    """
    import subprocess

    try:
        r = subprocess.run(["nm", "-D", target_path], capture_output=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if r.returncode != 0:
        return False

    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or parts[0] != b"U":
            continue
        name = parts[1]
        if name.startswith(_ASAN_REPORT_PREFIXES) and not name.endswith(_NOABORT_SUFFIX):
            return True
    return False


class AbortMode(Enum):
    """What the shim's abort() override does (``--abort-is-crash``)."""

    RETURN = "return"  # marker + return: library assertions are not crashes
    CRASH = "crash"  # raise SIGABRT


# Read by afl_shim.c's __afl_shim_abort.
_ABORT_ENV = "__AFL_ABORT_CRASH"


def _export_abort_mode(mode: AbortMode) -> None:
    """Export *mode* to targets started from here on (env, inherited)."""
    if mode is AbortMode.CRASH:
        os.environ[_ABORT_ENV] = "1"
        return
    os.environ.pop(_ABORT_ENV, None)


class Shadow(Enum):
    """Whether the target reserves sanitizer shadow memory (ASAN/MSAN/TSAN)."""

    NONE = "none"
    RESERVED = "reserved"  # terabytes of address space: no RLIMIT_AS


# Runtime-init symbols of the shadow-reserving sanitizers.
_SHADOW_INIT_SYMBOLS = (b"__asan_init", b"__msan_init", b"__tsan_init")
# Option variables that take hard_rss_limit_mb / malloc_limit_mb.
_SANITIZER_OPTION_VARS = ("ASAN_OPTIONS", "MSAN_OPTIONS", "TSAN_OPTIONS")


def _shadow_of(target_path: str) -> Shadow:
    """RESERVED when ``nm`` finds an ASAN/MSAN/TSAN init symbol."""
    import subprocess

    for flags in ([], ["-D"]):
        try:
            r = subprocess.run(["nm", *flags, target_path], capture_output=True, timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and any(s in r.stdout for s in _SHADOW_INIT_SYMBOLS):
            return Shadow.RESERVED
    return Shadow.NONE


def _merge_sanitizer_opts(var: str, opts: tuple[str, ...]) -> None:
    """Add *opts* to ``$var`` (``a=1:b=2``), replacing keys already set."""
    keys = {o.split("=", 1)[0] for o in opts}
    kept = [o for o in os.environ.get(var, "").split(":") if o and o.split("=", 1)[0] not in keys]
    os.environ[var] = ":".join([*kept, *opts])


def _export_rss_limit(mb: int, shadow: Shadow) -> None:
    """--rss-limit-mb for spawned targets (0 = off).

    Sanitizer runtimes enforce it themselves (hard_rss_limit_mb kills the
    run with a report, malloc_limit_mb fails one allocation). Plain targets
    get RLIMIT_AS (process.set_rss_limit, fuzz_loader via the env var);
    never a shadow-reserving sanitizer target, whose startup would fail.
    """
    if mb <= 0:
        return
    opts = (f"hard_rss_limit_mb={mb}", f"malloc_limit_mb={mb}")
    for var in _SANITIZER_OPTION_VARS:
        _merge_sanitizer_opts(var, opts)
    if shadow is Shadow.RESERVED:
        return
    os.environ[process.RSS_LIMIT_ENV] = str(mb)
    process.set_rss_limit(mb)


class SymMode(Enum):
    """What the shim's crash record holds (``$__AFL_CRASH_SYM_OUT``)."""

    RAW = "raw"  # PCs only: names the crash site for dedup, no symbolizer cost
    SYMBOLIZE = "symbolize"  # --crash-symbolize: also function/file/line


# Read by afl_shim.c's __afl_sym_emit.
_SYM_RAW_ENV = "__AFL_CRASH_SYM_RAW"


def _export_sym_mode(mode: SymMode) -> None:
    """Export *mode* to targets started from here on (env, inherited)."""
    if mode is SymMode.RAW:
        os.environ[_SYM_RAW_ENV] = "1"
        return
    os.environ.pop(_SYM_RAW_ENV, None)


def _detect_ubsan(target_path: str) -> bool:
    """Detect if a binary is UBSAN-instrumented by checking for __ubsan_handle_* symbols."""
    import subprocess

    for flags in [[], ["-D"]]:
        try:
            r = subprocess.run(["nm"] + flags + [target_path], capture_output=True, timeout=10)
            if r.returncode == 0 and b"__ubsan_handle" in r.stdout:
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return False


# Attributes on Fuzzer whose scheduler may expose last_selection_probs().
# Every name here must be a real attribute -- asserted by
# tests/test_regression_fluctuation_probs.py. A name that is not silently
# disables the feature instead of failing, which is how W = L*log(L) shipped.
_SELECTION_PROB_SOURCES: tuple[str, ...] = ("_exp3",)

# Elo key of the position arena's deliberately-worst floor (pos_canary.py).
_POS_CANARY_KEY = "pos_canary"


def _pos_canary_live(f) -> bool:
    """Whether the position canary runs.

    Only PositionArena.select reaches the canary, and only with --elo
    (select_position excludes it on purpose); otherwise it never runs.
    """
    arena_live = (
        getattr(f, "_position_arena", None) is not None
        and getattr(f, "_use_elo", False)
        and getattr(f, "_elo", None)
    )
    arena = getattr(f, "_position_arena", None)
    allowed = arena.allows("canary") if hasattr(arena, "allows") else True
    return bool(getattr(f, "_pos_canary", None) is not None and arena_live and allowed)


def _active_position_schedulers(f) -> list[str]:
    """Position proposers whose feature is on right now (uniform excluded).

    Same gates as ``PositionArena._add_trackers`` and ``OperatorEngine.
    select_position``'s non-arena candidate list, so this reports
    accurately whether or not ``--position-arena`` itself is running --
    sensitivity/te/phase/mi/crash_mi/region/field all reach select_position
    directly, arena or not. A plain function, not a Fuzzer method, so the
    startup-banner tests' bare stand-in objects (see
    test_regression_enabled_features_*.py) don't need to define it: every
    field read here goes through ``getattr(f, ..., default)``.
    """
    names = []
    if getattr(f, "_use_sensitivity", False) and getattr(f, "_sensitivity", None):
        names.append("sensitivity")
    te_on = getattr(f, "_use_transfer_entropy", False) and getattr(f, "_te", None)
    if te_on:
        names.append("te")
        names.append("phase")
    if getattr(f, "_use_mi", False) and getattr(f, "_mi", None):
        names.append("mi")
    cm = getattr(f, "_crash_mi", None)
    if cm and cm.total_execs >= cm.min_observations:
        names.append("crash-mi")
    if getattr(f, "_use_region_profile", False):
        names.append("region")
    fl = getattr(f, "_format_learner", None)
    if fl and fl.clusters:
        names.append("field")
    if getattr(f, "_burn_front", None) is not None:
        names.append("burn-front")
    if getattr(f, "_pos_kl_ducb", None) is not None:
        names.append("kl-ducb")
    if getattr(f, "_pos_fractal", None) is not None:
        names.append("fractal")
    if getattr(f, "_pos_context", None) is not None:
        names.append("context")
    if getattr(f, "_pos_levy", None) is not None:
        names.append("levy")
    if getattr(f, "_pos_boundary", None) is not None:
        names.append("boundary")
    for arm in ("effector", "finch", "pca", "token", "chunk"):
        sched = getattr(f, f"_pos_{arm}", None)
        if sched is not None and sched.active():
            names.append(arm)
    if getattr(f, "_pos_changed", None) is not None:
        names.append("changed")
    if getattr(f, "_pos_rare_mask", None) is not None:
        names.append("rare-mask")
    if getattr(f, "_pos_centroid", None) is not None:
        names.append("centroid")
    if getattr(f, "_pos_good_turing", None) is not None:
        names.append("good-turing")
    if getattr(f, "_pos_saliency", None) is not None:
        names.append("saliency")
    if getattr(f, "_pos_harmonic", None) is not None:
        names.append("harmonic")
    if getattr(f, "_pos_kadane", None) is not None:
        names.append("kadane")
    if getattr(f, "_pos_emeans", None) is not None:
        names.append("emeans")
    if getattr(f, "_pos_learn", None) is not None:
        names.append("learn")
    if getattr(f, "_pos_consolidated", None) is not None:
        names.append("consolidated")
    if getattr(f, "_pos_mutable", None) is not None:
        names.append("mutable")
    if getattr(f, "_pos_cpa", None) is not None:
        names.append("cpa")
    if getattr(f, "_pos_cmplog", None) is not None and getattr(f, "_cmplog", None) is not None:
        names.append("cmplog")
    if getattr(f, "_pos_hotspot", None) is not None and getattr(f, "_cmplog", None) is not None:
        names.append("hotspot")
    if getattr(f, "_pos_lineage", None) is not None and getattr(f, "_use_lineage", False):
        names.append("lineage")
    if _pos_canary_live(f):
        names.append("canary")
    if getattr(f, "_pos_round_robin", None) is not None:
        names.append("round-robin")
    if getattr(f, "_pos_fibonacci", None) is not None:
        names.append("fibonacci")
    # --pos-arena-arms: an arm the arena dropped is not in play, so the banner
    # must not list it (names here use hyphens, the arena's use underscores).
    arena = getattr(f, "_position_arena", None)
    if arena is not None and hasattr(arena, "allows"):
        names = [n for n in names if arena.allows(n.replace("-", "_"))]
    return names


def _slide_windows(seed: bytes, win: int, out: list[bytes], cap: int | None) -> None:
    """Append *seed*'s *win*-byte sliding windows to *out*, up to *cap* total.

    Seeds no longer than *win* go in whole (e.g. win 4: b"abcdef" ->
    b"abcd", b"bcde", b"cdef"; b"ab" -> b"ab").
    """
    if len(seed) <= win:
        out.append(seed)
        return
    # bytes slicing is already a single C-level memcpy, so
    # there is nothing for memoryview to save here — it just
    # adds an extra allocation on the way to the same bytes.
    for i in range(len(seed) - win + 1):
        if cap is not None and len(out) >= cap:
            break
        out.append(seed[i : i + win])


def _repeat_runs(fuzzer, data: bytes, n_runs: int, sample, before=None):
    """Execute *data* ``n_runs`` times, ``sample(shm)`` after each one.

    ``before(shm)``, when given, runs ahead of each execution. Returns
    ``(samples, path_hashes, dropped)`` or None, on the same terms as
    ``Fuzzer._repeat_edge_sets``, which this is the loop of. Module-level
    because that method is borrowed unbound by tests that stand in for the
    fuzzer; a helper reached through ``self`` would not travel with it.
    """
    shm = fuzzer.shm_cov
    if shm is None or n_runs < 2:
        return None
    samples: list = []
    hashes: set[int] = set()
    dropped = 0
    shm.dropped_edges_delta()  # discard drops from before this measurement
    for _ in range(n_runs):
        if before is not None:
            before(shm)
        try:
            fuzzer._run_target(data)
        except Exception:
            return None
        samples.append(sample(shm))
        hashes.add(shm.read_path_hash())
        dropped += shm.dropped_edges_delta()
    if not samples:
        return None
    return samples, hashes, dropped


def resolve_touched_scan(requested: bool | None, map_size: int) -> bool:
    """Bitmap scan when asked, else when the map is large enough to pay off.

    The full table walk costs O(map) per exec (0.7 ms at 262,144 entries);
    the bitmap scan is measured faster from ``TOUCHED_SCAN_MIN_ENTRIES`` up
    and slower below. It falls back to the walk on its own when the shim
    has no bitmap, so auto-enabling is safe on old targets.
    """
    if requested is not None:
        return bool(requested)
    return map_size >= TOUCHED_SCAN_MIN_ENTRIES


def _orbit_skip(f, repeat: bool, folded: bool) -> bool:
    """Final repeat verdict; lets 1 in N folded repeats run as probes."""
    probe = getattr(f, "_orbit_probe", None)
    if probe is not None:
        f._orbit_probe_pending = False
        if repeat and folded and probe.due(getattr(f, "_orbit_probe_rng", None)):
            f._orbit_probe_pending = True
            return False
    f._orbit_folded += repeat and folded
    return repeat


def _build_identity(target: str) -> bytes:
    """GNU build id of *target*, else path + size + mtime: what a proof is about."""
    from fuzzer_tool.core.elf import build_id

    bid = build_id(target)
    if bid:
        return bid
    st = os.stat(target)
    return f"{os.path.abspath(target)}:{st.st_size}:{st.st_mtime_ns}".encode()


def _is_tcp_seed(f, mutated) -> bool:
    """True when *mutated* is the --tcp-listen-port seed popped this round.

    Module-level and getattr-based: stub fuzzers that borrow _dedup_mutate
    (tests) need no extra member.
    """
    pending = getattr(f, "_tcp_pending", None)
    return pending is not None and mutated is pending.data


class Fuzzer:
    # Decision clock; __init__ replaces it. Default for __new__-built test fuzzers.
    _clock: Clock = WALL_CLOCK
    # The target's byte order; __init__ reads it from the ELF header.
    _byte_order = ByteOrder.LITTLE
    # Round pipeline and switches; __init__ sets them per RunMode / Switch.
    _run_mode = RunMode.FULL
    _markov_switch = Switch.ON
    _auto_minimize = Switch.ON
    _trim_new_coverage_on = Switch.OFF
    _trim_sparse_on = Switch.OFF
    # Multi-target .so: target -> its in-process runner; __init__ fills it.
    _target_runners: MappingProxyType = MappingProxyType({})

    def _warn_no_coverage(self) -> None:
        """Warn that an in-process target is running without coverage.

        Emitted once per run. Without an SHM segment nothing populates the
        edge bitmap, so every coverage-guided subsystem downstream — seed
        scheduling, MI/TE/sensitivity position weighting, Elo/bandit operator
        scheduling, stall detection, corpus admission — runs on a
        constant-zero signal. The run looks fast and healthy while
        discovering nothing, so the failure is otherwise entirely silent.
        """
        if getattr(self, "_no_cov_warned", False):
            return
        self._no_cov_warned = True
        msg = (
            "No coverage enabled: running blind. Edge discovery, "
            "coverage-guided scheduling and corpus growth are all inactive. "
            "Pass -c/--coverage to enable the AFL SHM bitmap."
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _self_test_targets(self) -> list[str]:
        """Targets the startup shim self-test runs: coverage on, shim present."""
        if not self.use_coverage:
            return []
        targets = self.multi_targets or [self.target]
        return [t for t in targets if afl_instrumentation_status(t) == "present"]

    def _report_instrumentation(self) -> None:
        """Print the target's instrumentation state, and warn if it has none.

        Coverage is on by default, so the common failure is no longer "the
        user forgot -c" but "the target was never built with instrumentation".
        Both produce the same symptom — healthy throughput, an empty bitmap,
        a corpus that never grows — and until this warning existed only the
        first one was ever reported.
        """
        status = afl_instrumentation_status(self.target)
        if status == "present":
            print("[*] AFL instrumentation: detected")
            self._warn_no_compiler_coverage(self.target)
            self._check_shm_layout(self.target)
            self._warn_stale_shim(self.target)
        elif status == "absent":
            self._warn_uninstrumented([self.target])
        # "unknown" (stripped binary, or no nm): say nothing rather than
        # guess. A false alarm here trains people to ignore the real one.

    def _report_map_cache_residency(self) -> None:
        """Informational: the coverage map against the host cache hierarchy.

        Silent when the topology is unknown (non-Linux, a container without
        sysfs mounted) rather than guessing, and silent with no segment.

        Phrased as capacity, not speed, on purpose. "Fits L2" is the obvious
        thing to print here and the obvious reading of it is wrong: the edge
        table is a sparsely-touched hash table, so only the lines an
        execution actually reaches are ever resident and the size of the
        allocation does not determine that. Measured with the touched set
        held at 32 KiB and only the segment varied, 32 KiB to 32 MiB across
        two cache boundaries, per-fire cost went 5.36, 5.28, 5.18, 5.21,
        5.18, 5.25 ns -- no trend, the smallest segment fractionally
        slowest. Holding the segment at 8 MiB and varying distinct edges
        instead does move it, 5.18 ns at 512 distinct to 5.98 at 524,288.

        So the line quotes how many distinct edges stay resident per level,
        which is the quantity that actually moves, and leaves the operator
        to compare it against the edge count they are seeing.
        """
        if self.shm_cov is None:
            return
        from fuzzer_tool.core.cpu_cache import describe_map_residency

        line = describe_map_residency(self.shm_cov.shm_bytes, self.shm_cov.num_entries)
        if line:
            print(line)

    def _check_shm_layout(self, target: str) -> None:
        """Refuse a target built against an incompatible SHM layout.

        Fatal, unlike the uninstrumented warning, because there is no
        degraded-but-usable mode to fall back to. The layouts disagree about
        where the edge table starts and what the word at offset 4 means, so
        a stale target writes every entry at the wrong offset: the ids read
        back are halves of two adjacent entries spliced together, and our own
        edge_count header is read as an edge. That produces a
        plausible-looking stream of never-before-seen edges -- a corpus that
        grows on garbage, which is worse than a run reporting nothing.

        Only reached when the target is known to carry shim instrumentation,
        so an uninstrumented or stripped binary cannot trip it.
        """
        has_shm = getattr(self, "shm_cov", None) is not None or getattr(
            self, "_target_shm_covs", None
        )
        if not self.use_coverage or not has_shm:
            return

        found = detect_shm_layout(target)
        if found == SHM_LAYOUT_CURRENT:
            return
        raise RuntimeError(
            f"{target} was built against SHM layout {found}, this fuzzer speaks "
            f"layout {SHM_LAYOUT_CURRENT} — the two disagree about the segment "
            "layout, so coverage would be read from the wrong offsets rather than "
            "simply missing. Rebuild the target against the current "
            "adapters/afl_shim.c (tools/build_targets.sh), or run with "
            "--no-coverage to fuzz it blind."
        )

    def _warn_stale_shim(self, target: str) -> None:
        """Warn when the target's shim predates the scoped crash handler.

        Warn-only: coverage still works, but crash signals are misreported
        and an in-process host can die on SIGPIPE. Callers have already
        established that the shim is present.
        """
        from fuzzer_tool.core.shim_health import stale_shim_issues

        for msg in stale_shim_issues(target):
            log.warning(msg)
            print(f"[!] WARNING: {msg}")

    def _warn_uninstrumented(self, targets: list[str]) -> None:
        """Warn that coverage is on but the target(s) cannot report edges.

        Not fatal: crash and timeout detection still work, so a blind run
        against an uninstrumented binary is a legitimate thing to want. It
        just must not look like a coverage-guided one.
        """
        if not self.use_coverage or getattr(self, "_uninstrumented_warned", False):
            return
        if getattr(self, "ptrace_cov", None) is not None:
            # ptrace derives edges from breakpoints on the binary itself and
            # needs no build-time instrumentation, so the premise of this
            # warning does not hold. Caught by running --no-shm against an
            # uninstrumented target: coverage was working (5 breakpoints,
            # edges accumulating) while this told the user the bitmap would
            # stay empty and offered --no-coverage as the fix.
            return
        if getattr(self, "shm_cov", None) is None:
            # Not on the SHM path at all (in-process modes); those have their
            # own warning in _warn_no_coverage.
            return
        self._uninstrumented_warned = True
        which = targets[0] if len(targets) == 1 else f"{len(targets)} targets"
        msg = (
            f"No edge instrumentation found in {which}: the coverage bitmap "
            "will stay empty, so edge discovery, coverage-guided scheduling "
            "and corpus growth are all inactive. Rebuild with "
            "tools/build_targets.sh, or pass --no-coverage to run blind on "
            "purpose (crash detection is unaffected)."
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _warn_no_compiler_coverage(self, target: str) -> None:
        """Warn when the target carries the shim but no instrumented call sites.

        ``afl_instrumentation_status`` cannot catch this. It looks for
        ``__afl_area``/``__afl_map_shm``/``__sanitizer_cov``, all of which are
        the shim's own definitions, and the shim is ``-include``'d into every
        target -- so a binary the compiler never instrumented still reports
        "present" and this function's caller still prints "detected".

        Measured on a default ``tools/build_targets.sh`` run: 4 of 20
        binaries carried a guard section, all 20 were classified "present",
        and 300 execs against one of the other 16 in ``--inprocess-direct``
        reported ``shm: 2 max: 2 sat: 100%``, ``Edges discovered: 2``,
        ``Total richness: 2 - 2 (95% CI, Chao2)`` and
        ``P(new code next): 0.00%``. The two edges were the harness's own
        ``__afl_map_edge`` calls. Nothing in that output distinguishes it
        from a genuinely exhausted target.

        Warn-only, and deliberately narrow:

        - silent under ptrace, which sets breakpoints on the binary and needs
          no build-time instrumentation (the same carve-out
          ``_warn_uninstrumented`` makes, for the same reason)
        - silent with coverage off, since the premise does not hold
        - silent on ``"unknown"``: the bound symbols are static-only, so a
          stripped target cannot be judged here
        - hand-written ``__afl_map_edge`` calls still register, which is why
          the wording says "only those" rather than "no edges"

        The verdict is also recorded on ``self._coverage_trusted``, so a
        scheduler can decline to draw conclusions from per-edge statistics
        instead of confidently scoring the harness's own edges. Read it with
        ``getattr(f, "_coverage_trusted", True)``: the check runs only when
        the shim is detected at all, so the attribute may be absent.
        """
        from fuzzer_tool.core.scheduler_substrate import coverage_trust

        if getattr(self, "_no_scov_warned", False):
            return
        trusted, reason = coverage_trust(
            target,
            use_coverage=self.use_coverage,
            ptrace=getattr(self, "ptrace_cov", None) is not None or self.use_ptrace,
        )
        self._coverage_trusted = trusted
        content = getattr(self, "_content_novelty", None)
        if content is not None:
            content.set_trusted(trusted)
        if trusted:
            return
        self._no_scov_warned = True
        msg = f"{reason}. Rebuild with tools/build_targets.sh --clang-scov."
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _enable_shared_virgin(self) -> None:
        """Make novelty a union over the per-target coverage tables.

        Each target keeps its own SHM table (one target runs per exec, so
        nothing is summed within an exec) but they share one virgin store:
        an edge id or hit-count bucket seen through any target is old for
        all. Per-target ``cumulative_edges`` still counts what each target
        itself reaches, so the scheduler weights are unchanged. Edge ids are
        salted per binary, so ids only coincide across targets that load the
        same instrumented module (otherwise ~0.2-1% by chance).
        """
        if not self.multi_targets:
            print("[!] --shared-virgin needs multi-target mode; ignoring")
            return
        covs: list[ShmCoverage] = list(self._target_shm_covs.values())
        if self.shm_cov is not None and len(covs) < len(self.multi_targets):
            covs.append(self.shm_cov)  # targets that fell back to the shared SHM
        if len(covs) < 2:
            print("[!] --shared-virgin: fewer than two coverage tables; ignoring")
            return
        shared = SharedVirgin()
        for cov in covs:
            cov.share_virgin(shared)
        self._shared_virgin = shared
        print(f"[*] Shared virgin map across {len(covs)} coverage tables")

    def _warn_ctx_env_ignored(self, target) -> None:
        """Say so when __AFL_CTX_SENSITIVE is set but the target's shim predates it.

        Such a shim hashes context regardless, so the flag silently doing
        nothing would look exactly like it working.
        """
        from fuzzer_tool.core import elf

        if not target or os.environ.get(elf.CTX_SENSITIVE_ENV) not in ("0", "1"):
            return
        if elf.detect_ctx_env_capable(target) is False and elf.detect_ctx_bits(target):
            msg = (
                f"{elf.CTX_SENSITIVE_ENV}={os.environ[elf.CTX_SENSITIVE_ENV]} has no effect: "
                f"{os.path.basename(target)} was built against a shim that does not read it "
                "(no __afl_ctx_env_capable marker); rebuild with the current afl_shim.c"
            )
            log.warning(msg)
            print(f"[!] WARNING: {msg}")

    def _ensure_ctx_ids_are_exec_stable(self, targets: list[str]) -> None:
        """Put a context-sensitive target in base-relative mode if ASLR survived.

        ``afl_shim.c``'s ``__afl_get_caller_ctx`` hashes the return address
        of the frame above the edge. With ASLR on and
        ``__AFL_CTX_SENSITIVE=1`` that address moves in every process, so
        the same input reports a disjoint edge set every execution:
        measured on fuzzgoat, six runs of one input shared 2 ids out of a
        295-id union (Jaccard 0.007), and the union over 250 seeds inflated
        445 -> 1513, every phantom id owned by exactly one seed and so
        maximally "rare" to the seed picker. See F1 in docs/handover/
        handover_edge_id_axis_2026-09-18.md.

        The shim now resolves that address to a load-base-relative offset,
        which is exec-stable -- but it switches on ``FUZZER_KEEP_ASLR=1``,
        read in the *target* process, rather than on whether ASLR is
        actually on. Those two are not the same condition.
        ``disable_aslr()`` also returns False when ``personality()`` is
        refused -- seccomp, some container runtimes, a non-Linux host --
        and there the variable is unset, so the shim stays in raw mode
        while ASLR is on. That is the whole remaining gap, and the user
        cannot be expected to find it: the fix is to set a variable named
        for keeping ASLR, on a host that never disabled it in the first
        place.

        So set it here instead of telling them to. ``os.environ`` is what
        ``services/runner`` copies into every child, the value is only read
        by the shim (and by ``disable_aslr()``, which has already run and
        cached its answer), and for a target built before the shim grew
        relative mode it is simply ignored. Measured on a gcc build of the
        test driver, six executions of one input with ASLR on: raw mode
        gives a 76-id union with an empty intersection, relative mode gives
        22 ids reproduced exactly.

        A target built against a shim that predates relative mode ignores
        the variable, so setting it would fix nothing and say it had. That
        case is read off ``__afl_ctx_relative_capable`` and warned about by
        name instead, with the rebuild as the only escape. The measurement
        in :meth:`_report_edge_id_stability` still runs either way: a marker
        says what the binary can do, not what it did.
        """
        if self._aslr_disabled or not self.use_coverage:
            return
        if getattr(self, "shm_cov", None) is None and not self._target_shm_covs:
            # ptrace and the in-process modes do not go through the shim's
            # context hash, so the premise does not hold for them.
            return
        from fuzzer_tool.core.elf import detect_ctx_relative_capable, effective_ctx_bits

        capable, stale = [], []
        for t in targets:
            if not t:
                continue
            # None means "no marker, unknown shim", which is not evidence of
            # context sensitivity; only a positive width is.
            if not effective_ctx_bits(t):
                continue
            # None here is "could not read the symbol table", which is not
            # evidence that the shim is old -- leave those to the probe.
            (stale if detect_ctx_relative_capable(t) is False else capable).append(t)
        if stale:
            which = os.path.basename(stale[0]) if len(stale) == 1 else f"{len(stale)} targets"
            msg = (
                f"ASLR is enabled and {which} was built against a shim without "
                "base-relative caller context (no __afl_ctx_relative_capable "
                "marker): edge ids are hashed from a raw return address, so "
                "every execution of the same input reports a different edge "
                "set and coverage feedback is noise. Rebuild the target "
                "(tools/build_targets.sh), or build it with "
                "-D__AFL_CTX_SENSITIVE=0."
            )
            log.warning(msg)
            print(f"[!] WARNING: {msg}")
        if not capable or os.environ.get("FUZZER_KEEP_ASLR") == "1":
            return  # nothing to switch, or already switched by the user
        os.environ["FUZZER_KEEP_ASLR"] = "1"
        which = os.path.basename(capable[0]) if len(capable) == 1 else f"{len(capable)} targets"
        print(
            f"[*] ASLR survived startup and {which} is a context-sensitive build: "
            "setting FUZZER_KEEP_ASLR=1 for the target so the shim hashes "
            "load-base-relative return addresses. Without it every execution "
            "would report a different edge set."
        )

    def _report_rng_health(self) -> None:
        """Quick PRNG sanity check, printed once on the startup banner.

        Runs monobit + chi-squared smoke tests (see core/rng_health.py) on
        a small sample from ``self._rng``. Not fatal -- a suspect RNG is a
        warning, never a reason to abort a campaign that was otherwise
        ready to start -- but a genuinely broken stream (stuck seed,
        degenerate bit-generator) silently produces near-duplicate mutants
        for the whole run, which is a much more expensive way to find out.
        """
        try:
            result = quick_health_check(self._rng)
        except Exception as exc:  # noqa: BLE001 -- never let a smoke test sink startup
            log.warning("RNG health check errored: %s", exc)
            return
        if result.ok:
            print(f"[*] RNG health: {result.summary()}")
        else:
            msg = f"PRNG health check: {result.summary()}"
            log.warning(msg)
            print(f"[!] WARNING: {msg}")
        self._report_rng_structure(self.seed)

    def _report_rng_structure(self, seed: int | None) -> None:
        """Exact stream checks (``core/rng_health.structure_check``).

        Replay, lag repeats, byte lanes, seed binding, default-pool sharing:
        failures the byte battery cannot see. Draws from clones, so the
        campaign streams are untouched. Warns, never raises.
        """
        try:
            warnings = structure_check(self._rng, seed=seed, default_pool=get_default_rand_pool())
        except Exception as exc:  # noqa: BLE001 -- never let a smoke test sink startup
            log.warning("RNG structure check errored: %s", exc)
            return
        for w in warnings:
            msg = f"PRNG structure: {w}"
            log.warning(msg)
            print(f"[!] WARNING: {msg}")

    @staticmethod
    def _probe_so_function(target):
        """Probe a shared object for the best fuzz entry point.

        Uses nm -D to scan symbols without loading the library (avoids
        ASAN issues with ctypes.CDLL loading order).
        Falls back to fuzz_shm_run if nothing is found.
        """
        import subprocess

        try:
            result = subprocess.run(
                ["nm", "-D", target],
                capture_output=True,
                text=True,
                timeout=5,
            )
            symbols = result.stdout
        except (OSError, subprocess.TimeoutExpired):
            return "fuzz_shm_run"

        # Prefer the standard wrapper
        if "fuzz_shm_run" in symbols:
            return "fuzz_shm_run"

        # Scan for any fuzz_* symbol
        for line in symbols.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                name = parts[-1]
                if name.startswith("fuzz_"):
                    return name

        return "fuzz_shm_run"

    def __init__(
        self,
        target,
        corpus_dir,
        crashes_dir,
        max_len=4096,
        timeout=1,
        mutations_per_input=MUTATIONS_DEFAULT,
        use_coverage=False,
        deep_coverage=False,
        max_bps=50000,
        dictionary=None,
        file_mode=False,
        target_args=None,
        input_alias=None,
        markov_order=1,
        markov_generate=False,
        markov_blend=False,
        markov=Switch.ON,
        dirichlet_alpha=AlphaMode.FIXED,
        mc_bandit=False,
        mc_cem=False,
        mc_cycle_detect=False,
        mopt=False,
        mopt_mc_stop_multiplier=None,
        swarm_inertia=InertiaMode.CONSTANT,
        cmaes=False,
        cmaes_pop_size=8,
        cmaes_generation_size=200,
        cmaes_step_size=0.3,
        cmaes_elite_frac=0.5,
        targets=None,
        anneal_budget=0,
        boltzmann=False,
        tang=False,
        tang_rank=10,
        tang_refit_interval=2000,
        tang_mode="tang",
        ecofuzz=False,
        ecofuzz_mc_penalty_multiplier=None,
        metropolis=False,
        crash_explore=False,
        novel_crash_reward=False,
        uninit_probe=False,
        sand_targets=None,
        i2s_fixpoint=False,
        i2s_fixpoint_iters=8,
        impossible_prune=False,
        affine_mod=False,
        affine_mod_execs=AFFINE_MOD_EXECS,
        derived_cmp=False,
        fox_newton=False,
        mc_elite_frac=0.1,
        mc_refit_interval=1000,
        mc_decay_interval=100,
        mc_arm_decay=0.999,
        pairwise_blend=0.0,
        second_order_blend=0.0,
        stats_file=None,
        stats_interval=1000,
        coverage_report=None,
        coverage_log=None,
        stack_heartbeat=None,
        grammar=None,
        fsm=None,
        ltl=None,
        persistent=False,
        inprocess=False,
        inprocess_direct=False,
        inprocess_func="LLVMFuzzerTestOneInput",
        calibrate_stability=0,
        touched_scan=None,
        shared_virgin=False,
        # cmplog is always on by default; --no-cmplog-fifo-sink disables
        # the FIFO drain mode but not the comparison tracing itself.
        cmplog=True,
        cmplog_max_tokens=0,
        cmplog_max_pairs=0,
        cmplog_workdir=None,
        cmplog_fifo_sink=True,
        cmplog_fifo_sink_size=None,
        # COMPCOV: 0 (default) leaves the shim's partial-match edge-map
        # feedback off; 1 marks constant/immediate comparisons only; 2
        # marks all of them, including libc buffer compares. Off-by-default
        # like --hail-mary-gated flags below, but not itself gated by
        # --hail-mary: it costs nothing when unset, unlike e.g. temperature
        # control or continuum-reward, and the cost it does add at 1/2 is
        # visible immediately in throughput rather than needing an A/B.
        # Meaningless without cmplog itself (needs the same shim build);
        # __init__ warns and leaves it off if cmplog=False.
        compcov_level=0,
        # WingFuzz: drop cmplog records of compares against constants with
        # < 2 bits set or clear. Record filter only; needs cmplog.
        cmp_prune_const=False,
        # Shim record knobs (afl_shim.c): per-site cap per drain, dedup lifetime.
        cmplog_site_cap=0,
        cmplog_dedup_scope=DedupScope.DRAIN,
        # CMP records as text lines or in a shared binary table.
        cmplog_records=RecordChannel.TEXT,
        asan_target=None,
        ubsan_target=None,
        max_corpus=0,
        max_corpus_bytes=0,
        minimize_every_execs=0,
        auto_minimize=Switch.ON,
        prune_corpus_max_memory=80,
        no_shm=False,
        use_ptrace=False,
        adaptive_havoc=True,
        use_cfg_cache=True,
        # Opt-in control-dependence discount for directed-mode distance
        # (core/distance.py::TargetDistance). 0.0 (default) reproduces
        # exact prior BFS-only distances; see --gate-bonus help text.
        gate_bonus=0.0,
        # In-function block fitness for directed mode; see --distance-metric.
        distance_metric=DistanceMetric.HARMONIC,
        adaptive_timeout=False,
        resume=False,
        trace_crashes=True,
        run_mode=RunMode.FULL,
        learn_format=False,
        corpus_ppmd=False,
        corpus_quasiperiodicity=False,
        seed=42,
        extra_crash_codes=None,
        replay_n=0,
        repro_gate=0,
        crash_tmin_execs=0,
        crash_blocklist=None,
        crash_allowlist=None,
        save_smaller=False,
        save_core=False,
        honggfuzz=False,
        hw_perf=False,
        hw_perf_counters=None,
        hw_instr_limit=0,
        intel_pt=False,
        intel_pt_mode="block",
        lbr=False,
        lbr_period=0,
        schedule_ablation=None,
        schedule="base",
        aflgo_cooling="exp",
        t_x_minutes=60.0,
        differential_target=None,
        replicator=False,
        replicator_mc_stop_multiplier=None,
        shapley=False,
        bayesian=False,
        gittins=False,
        gittins_gamma=0.99,
        mi_guided=False,
        renyi_weight=False,
        transfer_entropy=False,
        occupation=False,
        causal_sector=False,
        secretary=False,
        secretary_window=500,
        secretary_exploration=None,
        elo=False,
        elo_time_credit=False,
        invasion=False,
        round_robin=False,
        op_uniform=False,
        canary_scheduler=False,
        garch=False,
        continuum=False,
        pll=False,
        recurrence=False,
        path_freq=PathCount.FUZZ,
        exec_gate=GateMode.OFF,
        exec_gate_lift=DEFAULT_LIFT,
        exec_gate_eps=DEFAULT_EPS,
        temp_control=False,
        temp_setpoint_fraction=0.5,
        temp_reference_rate=None,
        exp3=False,
        exp3_gamma=0.1,
        exp4=False,
        exp4_gamma=0.1,
        slopt=False,
        one_fifth=False,
        one_fifth_target=ONE_FIFTH_TARGET,
        eps_greedy=False,
        eps_greedy_epsilon0=1.0,
        eps_greedy_decay=0.9995,
        softmax=False,
        softmax_tau=1.0,
        use_topk=False,
        topk_k=1,
        hierarchical_bandit=False,
        gp_ucb=False,
        gp_length_scale=1.0,
        gp_beta=2.0,
        bo_gp_ucb=False,
        bo_gp_length_scale=1.0,
        bo_gp_noise=0.01,
        ducb=False,
        ducb_gamma=None,
        kl_ducb=False,
        kl_ducb_gamma=0.9999,
        swucb=False,
        swucb_window=None,
        kl_swucb=False,
        kl_swucb_window=4000,
        cucb=False,
        cucb_gamma=0.9995,
        cusum_ucb=False,
        cusum_ucb_m=30,
        cusum_ucb_epsilon=0.1,
        cusum_ucb_h=40.0,
        cusum_ucb_xi=0.6,
        ducb_auto=False,
        ms_ucb=False,
        scale_ucb=False,
        fewa=False,
        fewa_alpha=0.5,
        fewa_max_window=512,
        fpl=False,
        fpl_epsilon=1.0,
        gradient=False,
        gradient_alpha=0.05,
        gradient_temperature=1.0,
        gradient_temp_decay=0.9995,
        gradient_min_temperature=0.05,
        gradient_floor=0.05,
        reactive=False,
        reactive_forget=0.003,
        reactive_spike=3.0,
        corral=False,
        corral_eta=0.6,
        tsallis=False,
        tsallis_eta=2.0,
        kalman_ts=False,
        kalman_ts_q0=1e-8,
        gamma_poisson=False,
        gamma_poisson_discount=0.9998,
        ids=False,
        ids_samples=128,
        phe=False,
        phe_a=1.1,
        exp3_ix=False,
        exp3_ix_eta_scale=1.0,
        regret_matching=False,
        regret_matching_mix=0.1,
        automaton=False,
        automaton_rate=0.03,
        ant_colony=False,
        ant_colony_rho=0.05,
        whittle=False,
        whittle_n_states=5,
        whittle_gamma=0.95,
        whittle_passive_decay=0.0,
        whittle_floor=0.05,
        whittle_recompute_batch=25,
        op_katz=False,
        op_katz_alpha_fraction=0.85,
        op_kuramoto=False,
        op_kuramoto_k=1.0,
        op_kuramoto_omega_scale=1.0,
        op_kuramoto_dt=0.05,
        op_kuramoto_steps_per_batch=5,
        op_kuramoto_recompute_batch=25,
        op_tang=False,
        op_tang_rank=10,
        op_tang_refit_interval=2000,
        op_kruskal_count=False,
        op_firefly=False,
        op_credit=False,
        op_tpe=False,
        op_strata=False,
        shaped_reward=False,
        shaped_reward_floor=0.0,
        continuum_reward=False,
        continuum_reward_floor=0.0,
        consolidated=False,
        moss=False,
        moss_gamma=1.0,
        bayes_ucb=False,
        contextual=False,
        contextual_alpha=1.0,
        contextual_lambda=1.0,
        c2ucb=False,
        c2ucb_alpha=1.0,
        c2ucb_lambda=1.0,
        c2ucb_min_out_rounds=30.0,
        overlap_density=False,
        overlap_density_mode="modifier",
        overlap_min_jaccard=0.25,
        overlap_density_blend=0.5,
        fractal_diversity=False,
        fractal_diversity_depth=3,
        fractal_diversity_bonus=1.3,
        lineage=False,
        lineage_backtrack=False,
        lineage_exhaust=False,
        mds_select=False,
        minimax_select=False,
        inverse_lottery_select=False,
        op_minimax=False,
        wall_order=False,
        mcts=False,
        alphabeta=False,
        sensitivity=False,
        ga=False,
        qea=False,
        wfc=False,
        ga_pop_size=200,
        ga_gen_size=500,
        ga_elite_frac=0.1,
        ga_crossover_rate=0.7,
        ga_mutation_rate=0.3,
        ga_tournament_size=3,
        ga_speciation_threshold=0.3,
        qea_rotation_angle=0.05,
        qea_strong_bias=None,
        qea_elite_reset=0,
        qea_correlation=False,
        qea_correlation_delta=0.02,
        qea_correlation_max=2.0,
        qea_correlation_sweeps=3,
        qea_cooling=False,
        qea_cooling_decay=0.98,
        qea_cooling_min_angle=0.005,
        calibrate=0,
        stall_threshold=1000,
        stall_release_edges=1,
        resize_map_on_stall=True,
        reseed_on_stall=False,
        job_scheduler=False,
        map_size=0,
        max_collision_risk=30,
        continue_until_crash=False,
        isolate_crash_fields=False,
        crash_symbolize=False,
        scan_gadgets=False,
        glibc_heap_severity=False,
        abort_is_crash=False,
        rss_limit_mb=0,
        max_rss_mb=0,
        multi_targets=None,
        debug=False,
        enable_regex_bomb=False,
        colorize=False,
        colorize_max_execs=512,
        colorize_mode="bisect",
        swap_walk=False,
        enable_x86_mutator=False,
        enable_arm_mutator=False,
        enable_smt_z3=False,
        path_negation=False,
        mod_solving="concolic",
        smt_query_cap=z3_budget.QUERY_MAX_MS,
        smt_round_budget=z3_budget.ROUND_BUDGET_MS,
        corpus_boost=0,
        boost_mean=None,
        boost_std=None,
        boost_pad="repeat",
        refresh_profile=False,
        chi2_operator_interval=0,
        quiet_stats=False,
        no_save_state=False,
        dedup_execs=True,
        seed_calibration=True,
        # Exec-dedup backend.  "bloom" is the historic default (a
        # BloomFilter with generational reset); "cuckoo" swaps in a
        # CuckooFilter, which supports deletions and has a lower realised
        # FP rate per bit.  Both expose the same update_bytes(key,
        # reset_on_full) contract that _dedup_mutate drives, so the
        # branch lives in one place: here, at construction.
        exec_dedup_backend="bloom",
        orbit_dedup=None,
        orbit_probe=DEFAULT_PROBE_PERIOD,
        fluctuation=False,
        fluctuation_beta=1.0,
        fluctuation_window=1000,
        # Appended rather than grouped with the other mutation-targeting
        # flags: this signature is positional, so inserting a parameter
        # mid-list silently shifts every caller argument after it.
        region_profile=False,
        deterministic=True,
        forkserver=True,
        seed_skip_size=0,
        seed_truncate_size=0,
        seed_slide_size=0,
        seed_slide_max_seeds=0,
        perf_novelty=True,
        reject_code=None,
        sharpe_kelly_blend=0.0,
        bootstrap=False,
        bootstrap_k=1,
        # Weizz structure tags (P1 collector + P2 operators). Appended at the
        # end so positional callers of Fuzzer() are not shifted.
        weizz_tags=False,
        weizz_tags_max_len=8192,
        validity_energy=False,
        swarm=False,
        swarm_prob=DEFAULT_SWARM_PROB,
        swarm_scope=SCOPE_ROUND,
        swarm_seed_rounds=DEFAULT_SEED_ROUNDS,
        email_on_crash=None,
        # Poisson-disk admission (proactive corpus diversity via MinHash LSH).
        # Appended at the end so positional callers of Fuzzer() are not shifted.
        poisson_disk_admission=False,
        poisson_disk_min_jaccard=0.25,
        # TSP neighbourhood operators (Phase 1 / C2). Appended at the end.
        op_span_reverse=False,
        op_span_relocate=False,
        op_append=False,
        poly1305_key=None,
        poly1305_tag_at=-16,
        rs_nsym=None,
        rs_block=255,
        rs_fcr=0,
        rs_poly=0x11D,
        ldpc_code=None,
        turbo_k=None,
        turbo_qpp=(3, 10),
        hlx_algo=None,
        hlx_key_len=16,
        hlx_digest_at=None,
        rhx_round=0,
        rhx_target_word=None,
        rhx_digest_at=None,
        sha1_collide_bits=None,
        op_line_code=False,
        op_crc_forge=False,
        rq_xor_key=False,
        checksum_sites=False,
        merkle_sites=False,
        grimoire=False,
        grimoire_max_execs=512,
        # AFL deterministic sweep as an arbitrated arm (T1-1, core/mutations/afl_det.py)
        op_afl_det=False,
        # FormatFuzzer structural mutators (see handover_formatfuzzer_integration).
        formatfuzzer=False,
        ff_bin_dir=None,
        ff_templates=None,
        # libFuzzer-style custom mutator/crossover plugin (--custom-mutator SO).
        custom_mutator=None,
        custom_mutator_isolation="guard",
        custom_mutator_timeout_ms=1000,
        afl_custom_mutator=None,
        # Successive-elimination / racing bandit for operator scheduling.
        successive_elim=False,
        successive_elim_delta=0.1,
        successive_elim_min_pulls=3,
        successive_elim_reopen=0,
        # Las Vegas bandit: confidence-bound elimination with guaranteed convergence.
        las_vegas=False,
        las_vegas_delta=0.05,
        las_vegas_min_pulls=3,
        las_vegas_reopen=0,
        kruskal_count=False,
        # Byte-entropy seed arms (see handover_entropy_seed_schedulers).
        entropy_kl=False,
        entropy_zscore=False,
        entropy_zscore_target=0.0,
        entropy_deviation=False,
        entropy_gradient=False,
        entropy_gradient_decay=0.98,
        entropy_loo=False,
        # Content-space PCA density seed arm (core/schedulers/seed_content_novelty.py).
        content_novelty_seed=False,
        # libFuzzer -entropic seed arm (core/schedulers/seed_entropic.py).
        entropic_seed=False,
        # Good-Turing discovery-probability seed arm (core/schedulers/seed_good_turing.py).
        good_turing_seed=False,
        good_turing_prior=20.0,
        good_turing_estimator="gt",
        good_turing_horizon=0.5,
        seed_residual=False,
        edge_clusters=False,
        cluster_jaccard=CLUSTER_JACCARD,
        strata=False,
        pool_drift=False,
        dict_thompson=False,
        splice_donor=SpliceDonor.UNIFORM,
        # Seed arena's argmin floor (see core/schedulers/seed_canary.py).
        # The op_canary counterpart for the seed-selection Elo pool.
        confirm_novelty=False,
        priming_check=False,
        antifuzz_evade=False,
        seed_canary_scheduler=False,
        # Seed arena's deterministic baseline (see
        # core/schedulers/seed_round_robin.py). The seed_ counterpart of
        # --round-robin: reachable both as an Elo arm and, needing no
        # arbiter, directly in pick_seed()'s no-elo fallback chain --
        # the same standalone treatment round_robin already gets on the
        # operator side.
        seed_round_robin_scheduler=False,
        seed_uniform_scheduler=False,
        # Byte-diversity seed arm (core/schedulers/seed_diverse.py).
        seed_diverse_scheduler=False,
        # Least-slack revisit bound in seconds (P3-3 step 6); 0 disables.
        # See SeedPicker._pick_lst_seed.
        lst_revisit=0.0,
        # Position arena (see services/position_arena.py): Elo arbitrates the
        # position proposers, uniform included. Needs --elo. The arena always
        # fields the BurnFrontPositionScheduler arm; --burn-front alone adds
        # it as one more candidate in select_position's uniform pick.
        burn_front=False,
        position_arena=False,
        # Position arena's argmin floor (see core/schedulers/pos_canary.py).
        # The op_canary/seed_canary counterpart for the position-selection
        # Elo pool. --position-arena always fields it too, same as burn_front.
        pos_canary=False,
        # Position arena's deterministic baseline (see
        # core/schedulers/pos_round_robin.py). The pos_ counterpart of
        # --round-robin/--seed-round-robin-scheduler: reachable both as an
        # Elo arm and, needing no arbiter, directly in select_position's
        # non-arena candidate list alongside burn-front.
        pos_round_robin=False,
        # Golden-ratio sibling of pos_round_robin (see
        # core/schedulers/pos_fibonacci.py); same two reaches.
        pos_fibonacci=False,
        # Position arena's discounted-KL-UCB proposer: a theoretically-
        # grounded rival to burn-front's heuristic on the same axis (see
        # core/schedulers/pos_kl_ducb.py). The arena always fields it too,
        # same as burn_front, since it exists to be measured against it.
        pos_kl_ducb=False,
        # Position arena's adaptive-resolution proposer: a binary interval
        # tree that refines only where gain heat concentrates (see
        # core/schedulers/pos_fractal.py). The arena always fields it too.
        pos_fractal=False,
        # Position arena's comparison-operand proposer: redqueen offsets and
        # Weizz-flagged spans, for every operator (see
        # core/schedulers/pos_cmplog.py). Joins the pool only while cmplog is
        # live; the arena fields it whenever it is on.
        pos_cmplog=False,
        # Position arena's lineage proposer: the mutation sites that produced
        # a seed (``parent_sites``), with geometric jitter (see
        # core/schedulers/pos_lineage.py). Joins the pool only while lineage
        # tracking is on; the arena fields it whenever it is on.
        pos_lineage=False,
        # Position arena's byte-context proposer: cross-seed rates over
        # (byte class, previous class, decile) (see
        # core/schedulers/pos_context.py). The arena always fields it too.
        pos_context=False,
        # Position arena's heavy-tailed proposer: a Levy-flight jump around
        # the seed's last gain offset (see core/schedulers/pos_levy.py). The
        # arena always fields it too.
        pos_levy=False,
        # Arena arm subset (see PositionArena / --pos-arena-arms): None = every
        # arm whose feature is on; else only these names, uniform always kept.
        pos_arena_arms=None,
        # Position arena's boundary proposer: content-derived field boundaries
        # (class changes, delimiters, entropy steps, run edges; see
        # core/schedulers/pos_boundary.py). Stateless; the arena always fields
        # it too.
        pos_boundary=False,
        # Appended: positional signature (see region_profile above).
        target_schedule=TargetSchedule.WEIGHTED,
        # Cuckoo filter for pruned seed dedup (gated by --cuckoo-seed-filter).
        # Appended at end so positional callers are not shifted.
        cuckoo_seed_filter=False,
        # Seed-arena deficit round robin (core/schedulers/seed_drr.py): the
        # cost-aware sibling of seed_round_robin_scheduler -- equal share of
        # target time per seed instead of equal visits. Elo arm and no-elo
        # fallback, like round_robin.
        seed_drr_scheduler=False,
        # Elo over target schedulers + Gale-Shapley (services/target_arena.py).
        # Multi-target and --elo only. Appended: positional signature.
        target_arena=False,
        # Position-arena arms (core/schedulers/pos_<name>.py), appended so
        # positional callers are not shifted. The arena always fields them.
        pos_effector=False,
        pos_token=False,
        pos_chunk=False,
        pos_changed=False,
        pos_rare_mask=False,
        pos_centroid=False,
        pos_finch=False,
        # OS / network scheduler ports (core/schedulers/seed_<name>.py,
        # op_<name>.py). Seed arms: Elo arms and no-elo fallbacks, like drr.
        # Op arms: Elo-only. Appended: positional signature.
        seed_mlfq_scheduler=False,
        seed_stride_scheduler=False,
        seed_stride_cost=False,
        seed_lottery_scheduler=False,
        seed_lottery_currency="off",
        seed_lottery_transfer=0.0,
        seed_eevdf_scheduler=False,
        seed_bfq_scheduler=False,
        seed_sfq_scheduler=False,
        seed_codel_scheduler=False,
        seed_aimd_scheduler=False,
        seed_p2c_scheduler=False,
        op_stride=False,
        op_p2c=False,
        # Versioned consolidated schedulers; `consolidated` above is the
        # pre-v2 name of v1. Appended: positional signature.
        consolidated_v1=False,
        consolidated_v2=False,
        # Consolidated seed / position arms (core/schedulers/seed_consolidated.py,
        # pos_consolidated.py). Appended: positional signature.
        seed_consolidated_scheduler=False,
        pos_consolidated=False,
        clock=ClockMode.VIRTUAL,
        shm_write_guard=WriteGuard.OFF,
        touched_atomic=None,
        ctx_sensitive=None,
        # --zip-seed-corpus (adapters/seed_zip.py). Appended: positional signature.
        zip_seed_corpus=False,
        delta_corpus=False,
        # --zip-compact-ratio (seed_zip.compact_over). Appended: positional signature.
        zip_compact_ratio=0.0,
        # --op-good-turing (core/schedulers/op_good_turing.py), prior shared with
        # good_turing_prior. Appended: positional signature.
        op_good_turing=False,
        # --op-genetic (core/schedulers/op_genetic.py): GA over operator
        # plans, the de Miquel ARC port. Appended: positional signature.
        op_genetic=False,
        # Position-arena Good-Turing arm (core/schedulers/pos_good_turing.py).
        # Appended: positional signature.
        pos_good_turing=False,
        # Position-arena saliency arm (core/schedulers/pos_saliency.py): opt-in,
        # not implied by position_arena or --hail-mary. Appended: positional
        # signature.
        pos_saliency=False,
        # Target-edge weighting for the saliency net: "gt" (Simple Good-Turing rarity,
        # default) or "support" (plain 1/support). Appended: positional signature.
        saliency_targets="gt",
        # Position-arena Kadane arm (core/schedulers/pos_kadane.py): opt-in,
        # not implied by position_arena or --hail-mary. Appended: positional
        # signature.
        pos_kadane=False,
        # Seed-arena Growing Tree 'newest' arm (core/schedulers/seed_newest.py):
        # newest live seed with probability seed_newest_p, else uniform. Off by
        # default and out of --hail-mary until measured. Appended: positional
        # signature.
        seed_newest_scheduler=False,
        seed_newest_p=DEFAULT_P_NEWEST,
        # Position-arena harmonic arm (core/schedulers/pos_harmonic.py): opt-in,
        # not implied by position_arena; enabled by --hail-mary. Appended:
        # positional signature.
        pos_harmonic=False,
        # Joint (block) liveness probing of coverage-dead regions
        # (core/joint_liveness.py): opt-in, unmeasured, only has an effect
        # with region_profile. Appended: positional signature.
        joint_liveness=False,
        # Consolidated v1/v2 category-prior strength (--consolidated-prior):
        # FIXED or BLUP (core/blup.py). Appended: positional signature.
        consolidated_prior=PriorMode.FIXED,
        # Frontier-guided seed arm (core/schedulers/seed_frontier.py): path to a
        # clang source-coverage <name>_cov build (build_targets.sh --frontier).
        # Off by default and out of --hail-mary. Appended: positional signature.
        frontier_bin=None,
        # Share of picks the frontier arm serves (--frontier-p). Appended: positional signature.
        frontier_p=DEFAULT_P_FRONTIER,
        # Position-arena PCA arm (core/schedulers/pos_pca.py): opt-in, not implied
        # by position_arena or --hail-mary; needs --deterministic. Appended:
        # positional signature.
        pos_pca=False,
        # Negative bloom (core/negative_bloom.py): a pre-built filter of
        # known inputs; a mutant in it is skipped before execution. None
        # disables the mode. Appended: positional signature.
        negative_bloom=None,
        # Seed-arena DPP arm (core/schedulers/seed_dpp.py): favours seeds whose
        # coverage differs from the last few picks. Off by default; appended.
        seed_dpp_scheduler=False,
        # Second-order byte interaction (core/analyzers/analyzer_interaction.py):
        # opt-in, implies sensitivity (its first-order input). Appended.
        byte_interaction=False,
        # AFL-style stage (services/seed_stage.py): one pick serves up to this
        # many execs. 1 = one pick per exec (old loop). Appended.
        stage_execs=1,
        # Edge-tracker eviction ties by exec cost, not age (backlog D5).
        # Off by default; unmeasured. Appended.
        prune_cost=False,
        # Pack surviving per-seed edge sets into sorted uint32 (EdgeStore).
        # Off by default; A/B pending. Appended.
        packed_edges=False,
        # Novel-crash push targets (services/push.py); None disables. Appended.
        push_on_crash=None,
        # Direct in-process input placement (--input-placement). Appended.
        input_placement=InputPlacement.EXACT,
        state_restore=StateRestore.GLOBALS,
        # 'branch' seed arm over the Katz channel's ICFG (--seed-branch-scheduler). Appended.
        seed_branch_scheduler=False,
        # Viterbi field segmentation (core/field_hmm.py, --field-hmm). Appended.
        field_hmm=False,
        field_hmm_states=8,
        # TE bias correction (--te-correction); read by the transfer_entropy spec. Appended.
        te_correction=TECorrection.SHUFFLE,
        # Position-arena LearnAFL arm (core/schedulers/pos_learn.py): opt-in,
        # not implied by position_arena or --hail-mary. Appended.
        pos_learn=False,
        # Seed-arena Gram arm (core/schedulers/seed_gram.py): top eigenvector of
        # B = A Aᵀ, matrix-free. Off by default. Appended.
        seed_gram_scheduler=False,
        seed_gram_mode="peripheral",
        # --alloc-sizes: shim allocation-size edges (__AFL_ALLOC_SIZES). Appended.
        alloc_sizes=False,
        # Position-arena e-means arm (core/schedulers/pos_emeans.py): EMA codebook
        # of gain offsets. Opt-in, not implied by position_arena or --hail-mary.
        # Appended.
        pos_emeans=False,
        # Revival threshold tau of that arm (0 = off; the paper's value is 0.1).
        pos_emeans_tau=0.0,
        # Window influence tracker (core/analyzers/analyzer_influence.py):
        # replaces the per-byte tracker; implies sensitivity. Appended.
        influence=False,
        # --ijon: IJON max-map channel (services/ijon_channel.py). Appended.
        ijon=False,
        # --ijon-schedule-maxmap: percent of picks left to the normal queue.
        ijon_schedule_maxmap=DEFAULT_SCHEDULE_MAXMAP,
        # --c11: local-variable seed weight (services/c11_channel.py). Appended.
        c11=False,
        # --value-profile: comparison distance ids (services/value_profile.py). Appended.
        value_profile=ValueProfile.OFF,
        # --rq-add-key: redqueen through an additive key (core/rq_encodings.py). Appended.
        rq_add_key=False,
        # --stall-mode: op choice during stall recovery (services/operators.py). Appended.
        stall_mode=None,
        # --stack-depth-max: admit deeper recursion (core/stack_depth.py). Appended.
        stack_depth_max=False,
        # --pos-cpa: byte->edge CPA position arm (core/byte_edge_cpa.py).
        # Opt-in, out of --hail-mary. Appended.
        pos_cpa=False,
        # --trim-new-coverage: trim each new-coverage seed on admission. Appended.
        trim_new_coverage=Switch.OFF,
        # --seed-fess-scheduler: FESS feature-grid seed arm
        # (core/schedulers/seed_fess.py). Off, out of --hail-mary. Appended.
        seed_fess_scheduler=False,
        # --fess-inherit: FESS parent-cell inheritance + new-cell jump. Needs
        # the FESS arm. Off, out of --hail-mary. Appended.
        fess_inherit=Switch.OFF,
        # --seed-fess-mode: FESS cell schedule (least-effort / triple). Appended.
        seed_fess_mode=FessMode.LEAST_EFFORT,
        # --fess-cell-novelty: FESS per-cell scoped novelty. Needs the FESS
        # arm. Off, out of --hail-mary. Appended.
        fess_cell_novelty=Switch.OFF,
        # --respawn-backoff: pace restarts of a target that dies at once
        # (adapters/respawn_backoff.py). Off, out of --hail-mary. Appended.
        respawn_backoff=Switch.OFF,
        # Position-arena hotspot arm (core/schedulers/pos_hotspot.py): offsets
        # by unsolved-CondStmt count. Opt-in, not implied by position_arena or
        # --hail-mary. Appended.
        pos_hotspot=False,
        # 'branch' arm ranks frontier branches by cut damage (core/articulation.py,
        # --cut-damage); needs seed_branch_scheduler. Appended.
        cut_damage=False,
        # Waypoint race over the target's dominator chain (core/waypoints.py,
        # --waypoints); directed mode only. Appended.
        waypoints=False,
        # Drop statically proven-dead targets from directed mode (core/deadness.py,
        # --prove-dead). Appended.
        prove_dead=False,
        # --advisors: one free advised move per advisor per seed stage
        # (services/advisors.py). Off, out of --hail-mary. Appended.
        advisors=False,
        # --plateau-groups: union seeds whose boring mutants take each other's
        # path (core/plateau.py); lottery "group" signal. Off. Appended.
        plateau_groups=False,
        # --elo-stale-bench: bench stalest Elo strategies, revive fresh
        # (core/elo_stale_bench.py). Off, out of --hail-mary. Appended.
        elo_stale_bench=Switch.OFF,
        # --tcp-listen-port: each TCP message is a seed (adapters/tcp_seed.py);
        # None disables. Appended.
        tcp_listen_port=None,
        tcp_listen_host=TCP_DEFAULT_HOST,
        # --tcp-mode: round (one per fuzz round via mutate) or direct
        # (services/tcp_ingest.py: all queued, unmutated, admit on new coverage).
        tcp_mode=TcpMode.ROUND,
        # --admit-all: direct-mode seeds join the corpus without new coverage.
        tcp_admission=Admission.NEW_COVERAGE,
        # --density-weight: seed weight x 0.5..2 by edges-per-bit rank
        # (core/edge_density.py). Off, out of --hail-mary. Appended.
        density_weight=Switch.OFF,
        # --prune-density: tracker eviction tie by edges per bit (EvictTie).
        # Off, out of --hail-mary. Appended.
        prune_density=Switch.OFF,
        # --trim-sparse: trim the least dense untried seed once per stats
        # interval (CorpusManager.trim_sparsest). Off, out of --hail-mary. Appended.
        trim_sparse=Switch.OFF,
        # --bloat-reward: operator reward x child/parent edges per bit when a
        # discovery grew the input (core/edge_density.py). Off. Appended.
        bloat_reward=Switch.OFF,
        # --corpus-tokens: corpus-wide repeats -> dictionary before the first
        # exec (core/suffix_automaton.py). Off, out of --hail-mary. Appended.
        corpus_tokens=Switch.OFF,
        # --op-hrrn / --op-qlearn / --op-tabu / --op-hill-climb: classic
        # scheduling and search ports as operator arms. Off, Elo-only. Appended.
        op_hrrn=False,
        op_qlearn=False,
        op_tabu=False,
        op_hill_climb=False,
        # --pos-pca-rotation: how the pca arm turns byteflip traces into groups
        # ("pca" argmax, default; "varimax", core/byte_pca.py). Appended.
        pos_pca_rotation="pca",
        # --op-pair-cover: 2-way operator-sequence coverage arm. Off, Elo-only. Appended.
        op_pair_cover=False,
        # --cov-retry: rerun each new-coverage input N times, keep ids all runs hit
        # (Jackalope -coverage_retry; core/novelty_confirm.py). 0 off. Appended.
        cov_retry=0,
        # --mutant-dedup (core/mutant_dedup.py): pre-exec ring of rejected
        # mutant outputs per seed. Appended: positional signature.
        mutant_dedup=False,
        # --mdl-tiebreak (core/mdl_tiebreak.py): MDL parsimony tie-break for
        # coverage-tied admissions. Appended: positional signature.
        mdl_tiebreak=False,
        # --format-consistency-k / --format-reseg (analyzer_format_learner):
        # learner gate + re-segmentation, consumed by the analyzer registry's
        # format_learner activation. Appended: positional signature.
        format_consistency_k=0,
        format_reseg=False,
        # --pos-mutable SPEC: user-declared byte ranges as a position-arena
        # arm (core/schedulers/pos_mutable.py). None off. Appended.
        pos_mutable=None,
        # --rq-lfsr-key: redqueen through an LFSR scrambler keystream
        # (core/rq_encodings.py). Appended.
        rq_lfsr_key=False,
        # --rq-xor-guess: redqueen through a repeating XOR key guessed from
        # the input (core/xor_period.py). Appended.
        rq_xor_guess=False,
        # --crash-blacklist: crash signatures to ignore (services/
        # corpus_manager.save_crash). Appended: positional signature.
        crash_blacklist=None,
        # --rq-sbox: redqueen through the target's own byte S-boxes
        # (core/rq_encodings.py SboxEncoder). Appended.
        rq_sbox=False,
    ):
        # Decision clock (--clock). Built first: start_time, the WFQ clock and
        # several schedulers read it during construction.
        self._clock = Clock(clock)
        # Snapshot os.environ before anything below (or later in run()) can
        # write __AFL_DIST_SHM_ID / __AFL_SHM_ID / AFL_MAP_SIZE / LD_PRELOAD /
        # UBSAN_OPTIONS into it, so run() can hand the process environment
        # back afterwards. See _restore_environ()/finding #10.
        _snapshot_environ_once()
        # Opt-in edge-table write guard (--shm-write-guard); the shim reads
        # it at attach, so it must precede every target start.
        export_wguard(shm_write_guard)
        # Atomic vs plain touched-bit OR (--touched-atomic); read at attach too.
        export_touched_atomic(touched_atomic)
        # Context term on/off (--ctx-sensitive); the shim reads it at attach and
        # the sizing / ASLR / contract code below reads it via effective_ctx_bits.
        export_ctx_sensitive(ctx_sensitive)
        # Stack-depth sampling: --honggfuzz and --stack-depth-max read it; read at attach.
        export_stack_depth(honggfuzz or stack_depth_max)
        # Allocation-size edges (--alloc-sizes); read at attach.
        export_alloc_sizes(alloc_sizes)
        # In-process modes dlopen the target; an executable cannot be.
        # Run it in exec mode instead (--hail-mary forces in-process).
        if (inprocess or inprocess_direct) and is_elf_executable(target):
            print(f"[*] {target} is an executable: exec mode, not in-process")
            inprocess = inprocess_direct = False
        # Persistent mode execve()s the target. A shared object (ET_DYN, no
        # PT_INTERP, e_entry 0) cannot be exec'd: the kernel jumps to its
        # base (the non-executable ELF header) and the child dies with a
        # SEGV on an NX instruction fetch, logged by the kernel on every
        # attempt. --hail-mary forces persistent on, so drop it here.
        if persistent and detect_elf_type(target) == 3 and not is_elf_executable(target):
            print(
                f"[*] {target} is a shared object: persistent mode disabled (it cannot be exec'd)"
            )
            persistent = False
        self._byte_order = _target_order([target, *(multi_targets or ())])
        if self._byte_order is ByteOrder.BIG:
            c11, persistent = _big_endian_limits(target, c11, persistent, ltl)
        self.target = target
        self.debug = debug
        # Persistent-loader ptrace self-trace for fault-address/register
        # capture (PTRACE_TRACEME on every forked call). Off by default —
        # it adds per-exec overhead and can be blocked by yama ptrace_scope.
        # Crash triage (_run_triage_ptrace) still fires a one-off re-run on
        # each crash regardless of this flag; this only controls the
        # always-on per-iteration trace in the persistent loader.
        self.use_ptrace = use_ptrace
        self.input_placement = input_placement
        self.state_restore = state_restore
        # Weight havoc's 11 inline sub-mutations by their measured hit rate
        # instead of drawing them uniformly. On by default: the priors start
        # uniform, the per-draw cost is a bisect over 11 floats, and the
        # branch mix is otherwise the one part of the mutation stack that
        # ignores the feedback every layer above it collects. --no-adaptive-
        # havoc restores the flat `r[0] % 11` split for A/B runs.
        self._adaptive_havoc = adaptive_havoc
        self.refresh_profile = refresh_profile
        self.quiet_stats = quiet_stats
        # Multi-target support: list of target binaries to fuzz with shared corpus
        self.multi_targets = multi_targets  # None for single-target
        self._active_target_idx = 0  # round-robin index
        self._target_schedule = target_schedule
        self._rr_turn = 0  # ROUND_ROBIN: execs scheduled so far, so exec 0 -> target 0
        # WRR / WFQ target schedules (core/fair_queue.py). WFQ charges the wall
        # time between two selects to the target that ran; _fq_clock is the
        # test seam. Not persisted: the queues rebuild in a few iterations.
        self._target_wrr = SmoothWRR()
        self._target_wfq = WeightedFairQueue()
        # Gated Φ / first-passage schedule state (--target-schedule phi).
        # Profiles are optional: when empty, estimate_time_to_next_discovery
        # falls back to its regime prior. Callers may pre-seed via
        # set_phi_profile(target, profile) after an offline ICFG probe.
        self._phi_profiles: dict[str, dict[int, int]] = {}
        self._phi_c: float = 1.0
        self._fq_last_t: float | None = None
        self._fq_clock = self._clock.monotonic
        self._target_shm_covs = {}  # target_path -> ShmCoverage (per-target)
        self._target_profiles = {}  # target_path -> TargetProfile
        # Pin the address-space layout BEFORE anything spawns, dlopens, or
        # profiles a target. personality(ADDR_NO_RANDOMIZE) is inherited by
        # every child through fork and survives execve, so this one call
        # covers posix_spawn (which has no preexec_fn hook), Popen, the
        # in-process subprocess loader, and the forkserver.
        #
        # Required for correctness, not just reproducibility: afl_shim.c's
        # caller-context edge hashing derives edge_id from a runtime return
        # address, and _seen_edge_ids is compared across target processes.
        # With ASLR on, every exec of a CTX build reports a fresh edge set.
        # See adapters/process.disable_aslr.
        self._aslr_disabled = disable_aslr()

        # Record boot time at init — before any child processes are spawned.
        # Use -2s tolerance so crashes logged just before this read are included.
        try:
            with open("/proc/uptime") as f:
                self._run_boot_start = float(f.read().split()[0]) - 2.0
        except OSError:
            self._run_boot_start = 0.0
        self.corpus_dir = Path(corpus_dir)
        self.crashes_dir = Path(crashes_dir)
        self.resume = resume
        self.continue_until_crash = continue_until_crash
        self._calibrate = calibrate
        self._stall_threshold = stall_threshold
        self._resize_map_on_stall = resize_map_on_stall
        self._reseed_on_stall = reseed_on_stall
        self._max_collision_risk = max_collision_risk
        self._last_new_edge_exec = 0
        # Longest broken silence (execs between discoveries); --preset-ledger's stall prior.
        self._max_edge_gap = 0
        # Effective edges of the executions between discoveries, for the
        # stall reason (P2-1).  Sparse SHM path only; empty elsewhere.
        from fuzzer_tool.core.scheduler_substrate import ExecutionPerplexity

        self._exec_perplexity = ExecutionPerplexity()
        self._novel_input_count = 0  # execs where record_edges found ≥1 new edge
        self._stall_recovery_active = False
        self._stall_recovery_count = 0  # times recovery was activated
        # Drop-driven resize bookkeeping. The interval is in executions and
        # only rate-limits the check; the stats interval already gates how
        # often the surrounding block runs at all.
        self._drop_resize_interval = 1000
        self._drop_resize_checked_at = phase_of("fuzzer.drop_resize", self._drop_resize_interval)
        self._drop_cap_warned = False
        self._stall_recovery_execs = 0  # execs spent in recovery mode
        self._stall_reseed_count = 0  # times the RNG was reseeded on stall
        self._last_stall_seed = None  # seed applied by the most recent reseed
        # Relay telemetry (see _stall_relay_stats). The stall mechanism is a
        # relay: engage after `stall_threshold` execs of silence, release on
        # new coverage. Its period and amplitude are exactly what a relay
        # auto-tuning experiment measures, and the campaign runs the
        # experiment whether or not anyone reads it -- so read it.
        self._stall_release_edges = max(1, int(stall_release_edges))
        self._stall_edges_in_recovery = 0  # edges since the current engage
        self._stall_edges_active = 0  # cumulative edges found while engaged
        self._stall_engaged_at = None  # exec of the current/last engage
        self._stall_last_engage_exec = None  # exec of the PREVIOUS engage
        self._stall_cycles: collections.deque = collections.deque(maxlen=256)
        self._stall_cycle_edges = 0  # edges in the cycle being accumulated
        self._stall_cycle_execs = 0  # execs engaged in that cycle
        self._stall_release_reason = None
        self.extra_crash_codes = set(extra_crash_codes) if extra_crash_codes else set()
        self.max_len = max_len
        # Floor for the adaptive max_len in corpus_manager: that value
        # tracks the corpus size distribution and must be allowed to
        # fall again when the corpus shrinks, but never below what the
        # caller asked for.
        self._max_len_floor = max_len
        self.timeout = timeout
        # Adaptive timeout: retune self.timeout from the live
        # ExecutionTimeTracker rather than leaving it fixed at construction.
        # Opt-in, because suggested_timeout() is derived from one target's
        # observed distribution and is not a safe global -- the default
        # stays exactly where the caller put it.
        self._adaptive_timeout = adaptive_timeout
        self._timeout_initial = timeout
        # (exec_count, old, new) per applied retune; reported at the end.
        self._timeout_retunes: list[tuple[int, float, float]] = []
        self._last_timeout_retune_exec = 0
        self.mutations_per_input = mutations_per_input
        self.use_coverage = use_coverage
        self.dictionary = dictionary or []
        self.file_mode = file_mode
        # --input-alias: hardcoded path the shim swaps for the memfd input.
        self.input_alias = input_alias
        self.isolate_crash_fields = isolate_crash_fields
        # --rop-gadgets: on each novel crash, statically scan the target's
        # .text for ROP gadgets and record the inventory + syscall-chain
        # feasibility in the crash sidecar. Scanned once per target (cached on
        # the corpus manager). Static triage only -- nothing is executed.
        self.scan_gadgets = scan_gadgets
        # --glibc-heap-severity: read the target's build-time glibc from its
        # .gnu.version_r records and raise a heap-metadata-corruption crash one
        # exploitability tier on a hardening-regressed glibc (>= 2.41/2.43,
        # Phrack #73). Detected once per target (cached on the corpus manager).
        self.glibc_heap_severity = glibc_heap_severity
        # Shim crash record (PCs + backtrace per crash), always on: a signal
        # crash without a sanitizer report (plain target, or a fault the
        # shim's guard catches first) is named by its PCs. --crash-symbolize
        # also resolves names; otherwise PCs only, no symbolizer cost.
        # os.environ was snapshotted above, so _restore_environ() removes it.
        self.crash_symbolize = crash_symbolize
        _export_abort_mode(AbortMode.CRASH if abort_is_crash else AbortMode.RETURN)
        self._rss_limit_mb = rss_limit_mb
        if rss_limit_mb > 0:
            _export_rss_limit(rss_limit_mb, _shadow_of(target))
        # --max-rss-mb: cap on this process (in-process targets, caches).
        self._rss_guard = RssGuard(max_rss_mb) if max_rss_mb > 0 else None
        self._rss_stop = False
        _export_sym_mode(SymMode.SYMBOLIZE if crash_symbolize else SymMode.RAW)
        from fuzzer_tool.core.crash_symbols import CrashSymbolSink

        self._crash_sym_sink = CrashSymbolSink()
        self._crash_sym_sink.enable()
        # Fuzzers that never reach cleanup (tests, aborted setup) still drop the file.
        # Weak: a strong ref kept every dropped Fuzzer's file until exit.
        atexit.register(_cleanup_if_alive, weakref.WeakMethod(self._crash_sym_sink.close))
        self.target_args = target_args or []
        self.max_corpus = max_corpus
        self.max_corpus_bytes = max_corpus_bytes
        self.minimize_every_execs = minimize_every_execs
        # --no-auto-minimize: no trim on admission, no corpus-size prune.
        # The memory-pressure prune stays (bounded memory).
        self._auto_minimize = auto_minimize
        self._trim_new_coverage_on = trim_new_coverage
        self._trim_sparse_on = trim_sparse
        # --lightweight: FuzzRound.run picks the lean pipeline.
        self._run_mode = run_mode
        self.prune_corpus_max_memory = prune_corpus_max_memory
        self._last_corpus_prune_exec = 0
        self._last_bloat_warn_exec = 0
        # P3-3 step 4/6, gated behind --job-scheduler (excluded from
        # --hail-mary: this changes maintenance-tick *cadence*, not a
        # fuzzing strategy, and the change should be opted into
        # deliberately rather than force-enabled alongside everything
        # else). False (the default) keeps the original three independent
        # ad-hoc gates byte-for-byte -- see _legacy_memory_prune_tick and
        # the tick loop below. True replaces them with one MaintenanceQueue
        # (services/maintenance.py) that sequences due jobs via Lawler's
        # algorithm instead of running them in fixed program order, and
        # folds crash/sanitizer replays and gc.collect into the same
        # stats-interval cadence memory pruning already had (see
        # maintenance.py's module docstring for the cadence-change caveat
        # this implies for fast targets).
        self.job_scheduler = job_scheduler
        self._last_memory_prune_exec = 0  # legacy path only; queue owns its own bookkeeping
        self._maintenance = MaintenanceQueue(
            [
                MaintenanceJob("gc", interval_execs=500, action=self._gc_collect),
                MaintenanceJob(
                    "crash_replays",
                    interval_execs=500,
                    action=self._run_crash_replays,
                    active=lambda: self.replay_n > 0,
                ),
                MaintenanceJob(
                    "crash_gdb",
                    interval_execs=CRASH_GDB_TICK_EXECS,
                    action=self._run_crash_gdb,
                    active=lambda: self._crash_gdb.pending > 0,
                ),
                MaintenanceJob(
                    "crash_tmin",
                    interval_execs=500,
                    action=self._run_crash_tmin,
                    active=lambda: self._crash_shrinker is not None,
                ),
                MaintenanceJob(
                    "sanitizer_replays",
                    interval_execs=500,
                    action=self._run_sanitizer_replays,
                    active=lambda: bool(self.asan_target or self.ubsan_target),
                ),
                MaintenanceJob(
                    "memory_prune",
                    interval_execs=1000,
                    action=self._check_memory_and_prune,
                    active=lambda: self.prune_corpus_max_memory > 0,
                ),
            ]
        )
        self._minimize_pending = False
        # Set by run()'s broad handler when the loop dies on an unexpected
        # exception. State is still persisted; this only marks the run as
        # incomplete so the summary does not read like a clean stop.
        self._aborted_by_error = False
        self.coverage_report = Path(coverage_report) if coverage_report else None
        self.coverage_log = Path(coverage_log) if coverage_log else None
        if self.coverage_log:
            self.coverage_log.parent.mkdir(parents=True, exist_ok=True)
        self.grammar = grammar
        self.fsm = fsm
        self.ltl = ltl
        self.persistent = persistent
        self.enable_regex_bomb = enable_regex_bomb
        # Colorization (--colorize): off by default. Costs executions and
        # buys redqueen precision, so it needs a per-target A/B first.
        self.colorize = colorize
        self.colorize_max_execs = colorize_max_execs
        self.colorize_mode = ColorMode(colorize_mode)
        self._colorize_taint_cache: dict[int, object] = {}
        self._colorize_execs = 0
        # --swap-walk: non-repeating m>2 byte swaps. Off: yield unmeasured.
        self.swap_walk = TupleWalk() if swap_walk else None
        # Weizz structure tags (--weizz-tags): off by default. Passive
        # collector consumes existing cmplog pairs; field/chunk operators
        # only fire when a seed carries a StructureMap in seed_meta.
        self.weizz_tags = weizz_tags
        self.weizz_tags_max_len = weizz_tags_max_len
        self._weizz_tags_collected = 0
        # --validity-energy: AFLSmart graded validity multiplier on seed energy.
        # Reads the Weizz map, so it is inert (with a warning) without it.
        self.validity_energy = bool(validity_energy)
        if self.validity_energy and not self.weizz_tags:
            log.warning("--validity-energy needs --weizz-tags; ignoring it")
            self.validity_energy = False
        # --swarm: per-round random operator subset (Csmith swarm testing).
        self._swarm = bool(swarm)
        self._swarm_prob = check_prob(swarm_prob)
        if swarm_scope not in SWARM_SCOPES:
            raise ValueError(f"swarm_scope must be one of {SWARM_SCOPES}, got {swarm_scope!r}")
        self._swarm_scope = swarm_scope
        self._swarm_seed_rounds = swarm_seed_rounds
        self._swarm_masks = None  # SeedMasks, built on first use (needs the RNG)
        # FormatFuzzer structural mutators (--formatfuzzer): off by default.
        # Operators self-register on import; is_available gates on this flag
        # plus binary presence. Also enabled by --hail-mary.
        self.formatfuzzer = formatfuzzer
        self.ff_bin_dir = ff_bin_dir
        self.ff_templates = ff_templates
        if formatfuzzer:
            try:
                from fuzzer_tool.core.mutations.formatfuzzer import (
                    register_formatfuzzer_mutators,
                    report_availability,
                )

                templates = None
                if ff_templates:
                    templates = [t.strip() for t in ff_templates.split(",") if t.strip()]
                muts = register_formatfuzzer_mutators(templates=templates, bin_dir=ff_bin_dir)
                # Registration is silent by design (it runs on every import).
                # Say something here, or --formatfuzzer with nothing installed
                # yields operators that never fire and no message at all.
                report_availability(muts)
            except Exception as exc:  # noqa: BLE001
                import logging

                logging.getLogger(__name__).warning("FormatFuzzer registration failed: %s", exc)
        # --custom-mutator: explicit path, so a bad plugin raises rather than
        # warns (unlike the best-effort FormatFuzzer registration above).
        self.custom_mutator = custom_mutator
        if custom_mutator:
            from fuzzer_tool.core.mutations.custom_mutator import register_custom_mutator

            register_custom_mutator(
                custom_mutator,
                isolate=custom_mutator_isolation != "none",
                timeout_ms=custom_mutator_timeout_ms,
            )
        # --afl-custom-mutator: operators register here, before the engine is
        # built; post_process / queue_get bind after the runner (_bind_afl_hooks).
        self._afl_custom = None
        self._queue_skips = 0
        if afl_custom_mutator:
            from fuzzer_tool.core.mutations.custom_mutator import register_afl_custom_mutator

            self._afl_custom, _ = register_afl_custom_mutator(
                afl_custom_mutator,
                seed=seed,
                isolate=custom_mutator_isolation != "none",
                timeout_ms=custom_mutator_timeout_ms,
            )
        # TSP neighbourhood operators (Phase 1 / C2) — gated availability.
        self.op_span_reverse = op_span_reverse
        self.op_span_relocate = op_span_relocate
        self.op_append = op_append
        self.poly1305_key = poly1305_key
        self.poly1305_tag_at = poly1305_tag_at
        self.rs_nsym = rs_nsym
        self.rs_block = rs_block
        self.rs_fcr = rs_fcr
        self.rs_poly = rs_poly
        self.ldpc_code = ldpc_code
        self.turbo_k = turbo_k
        self.turbo_qpp = turbo_qpp
        self.hlx_algo = hlx_algo
        self.hlx_key_len = hlx_key_len
        self.hlx_digest_at = hlx_digest_at
        self.rhx_round = rhx_round
        self.rhx_target_word = rhx_target_word
        self.rhx_digest_at = rhx_digest_at
        self.sha1_collide_bits = sha1_collide_bits
        self.op_crc_forge = op_crc_forge
        self.op_line_code = op_line_code
        from fuzzer_tool.core.rq_encodings import LineEncoders, set_line_encoders  # noqa: PLC0415

        set_line_encoders(LineEncoders.ON if op_line_code else LineEncoders.OFF)
        from fuzzer_tool.core.rq_encodings import (  # noqa: PLC0415
            AddKeyStage,
            LfsrKeyStage,
            XorGuessStage,
            XorKeyStage,
            set_add_key_stage,
            set_lfsr_key_stage,
            set_xor_guess_stage,
            set_xor_key_stage,
        )

        # Per-instance keyed-stage binding: the module globals are shared, so
        # a second Fuzzer() used to re-arm (or disarm) the first one's stages
        # mid-campaign. The engine passes this tuple through
        # generate_mutations(stages=...); each entry is the stage function
        # armed by *this* construction (PR #565 review).
        self.rq_stages = (
            set_xor_key_stage(XorKeyStage.ON if rq_xor_key else XorKeyStage.OFF),
            set_add_key_stage(AddKeyStage.ON if rq_add_key else AddKeyStage.OFF),
            set_lfsr_key_stage(LfsrKeyStage.ON if rq_lfsr_key else LfsrKeyStage.OFF),
            set_xor_guess_stage(XorGuessStage.ON if rq_xor_guess else XorGuessStage.OFF),
        )
        self.checksum_sites = checksum_sites
        self.merkle_sites = merkle_sites
        self.grimoire = grimoire
        self.grimoire_max_execs = grimoire_max_execs
        self.op_afl_det = op_afl_det
        # MailConfig | None — novel-crash email notification (see services/sendmail.py)
        self.email_on_crash = email_on_crash
        self._push = None
        if push_on_crash:
            from fuzzer_tool.services.push import PushNotifier

            self._push = PushNotifier(push_on_crash)
        # Popped one per round by OperatorEngine.mutate(); closed by run().
        self._tcp_inbox = None
        if tcp_listen_port is not None:
            self._tcp_inbox = TcpSeedInbox(tcp_listen_port, tcp_listen_host, max_bytes=max_len)
            print(f"[*] TCP seed listener on {tcp_listen_host}:{self._tcp_inbox.port}")
        # Seed popped this round (TcpSeed) until FuzzRound reports it; seeds run.
        self._tcp_pending = None
        self._tcp_ran = 0
        # Ifs up: exactly one consumer per mode. round -> mutate() pops;
        # direct -> TcpIngest.drain() before each loop iteration.
        direct = self._tcp_inbox is not None and tcp_mode is TcpMode.DIRECT
        self._tcp_round_inbox = None if direct else self._tcp_inbox
        self._tcp_direct = TcpIngest(self, self._tcp_inbox, tcp_admission) if direct else None
        self.enable_x86_mutator = enable_x86_mutator
        self.enable_arm_mutator = enable_arm_mutator
        self.seed = seed
        # Fallback pool for code not handed an rng: seeded here, not the global `random`.
        reseed_default_rand_pool(seed)
        # ── Vectorized random number pool for mutation hotpath ────────
        # Generates random values in batches (one numpy C-level call per
        # batch) instead of per-call Python-level random() invocations.
        #
        # Built here rather than further down with the schedulers: every
        # scheduler that follows Hard Rule 16 takes it as its `rng`, and the
        # MCTS seed schedulers are constructed ~600 lines above where it used
        # to be assigned. It belongs next to the default-pool seed anyway -- the two
        # streams start together, the same invariant `_reseed_after_stall`
        # maintains. Nothing in src/ draws from the legacy global np.random.
        self._rng = RandPool(seed=seed)
        # GA lifecycle parameters
        self._ga_enabled = ga
        self._ga_pop_size = ga_pop_size
        self._ga_gen_size = ga_gen_size
        self._ga_elite_frac = ga_elite_frac
        self._ga_crossover_rate = ga_crossover_rate
        self._ga_mutation_rate = ga_mutation_rate
        self._ga_tournament_size = ga_tournament_size
        self._ga_speciation_threshold = ga_speciation_threshold
        # QEA coupling magnitudes, exposed so the zero endpoint is an arm.
        self._qea_rotation_angle = qea_rotation_angle
        self._qea_strong_bias = qea_strong_bias
        self._qea_elite_reset = qea_elite_reset
        self._qea_correlation = qea_correlation
        self._qea_correlation_delta = qea_correlation_delta
        self._qea_correlation_max = qea_correlation_max
        self._qea_correlation_sweeps = qea_correlation_sweeps
        self._qea_cooling = qea_cooling
        self._qea_cooling_decay = qea_cooling_decay
        self._qea_cooling_min_angle = qea_cooling_min_angle
        self.ga = None  # Initialized in run() when --ga is set

        # QEA lifecycle
        self._qea_enabled = qea
        self.qea = None  # Initialized in run() when --qea is set

        # Differential fuzzing
        self._diff_target = differential_target
        self._diff_tracker = None
        self._diff_divergences = 0

        # WFC structural generation mode
        self._wfc_enabled = wfc
        from fuzzer_tool.core.wfc_chunks import WFC_MUTATOR

        WFC_MUTATOR.use_wfc = wfc

        # Corpus byte drift vs seeds (core/pool_drift.py); read by init_seed_metadata
        self._use_pool_drift = pool_drift

        # Dictionary token Thompson sampling (core/dirichlet.py): drawn in
        # OperatorEngine.mutate, credited in fuzz_one on new coverage
        self._dict_picker = DirichletPicker(self._rng) if dict_thompson else None

        # Gravity-model splice donor (core/gravity.py): staged in
        # OperatorEngine._donor, credited in fuzz_one with the round's yield
        self._gravity = GravityModel() if splice_donor is SpliceDonor.GRAVITY else None

        # New edges per admitted seed (core/novelty_hist.py): fed in
        # CorpusManager._after_admit, printed in the run summary
        self._novelty_hist = NoveltyHist()

        # Crash-only virgin map (core/crash_cov.py): fed in FuzzRound's
        # crash exits, printed in the run summary
        self._crash_cov = CrashCoverage()

        # Corpus size boost: normal-distribution seed resizing
        self._corpus_boost = corpus_boost
        self._boost_mean = boost_mean
        self._boost_std = boost_std
        self._boost_pad = boost_pad

        # Seed preprocessing: skip/truncate/slide
        self._seed_skip_size = seed_skip_size
        self._seed_truncate_size = seed_truncate_size
        self._seed_slide_size = seed_slide_size
        self._seed_slide_max_seeds = seed_slide_max_seeds

        # Static analysis: profile target for string extraction, function
        # boundaries, input format hints, and call graph structure.
        # Run this BEFORE estimate_map_size so it can reuse the decoded data.
        from fuzzer_tool.core.target_profiler import TargetProfiler

        self._profile = TargetProfiler(target).profile_cached(refresh=self.refresh_profile)

        # Edge bitmap size: use provided value or auto-size from branch density.
        # Pass the profile to skip the redundant full-text disassembly when
        # the profile already has text_size and total_branches.
        if map_size > 0:
            self.map_size = map_size
        else:
            from fuzzer_tool.core.elf import estimate_map_size

            self.map_size = estimate_map_size(target, profile=self._profile)

        # Auto-populate dictionary from the target profile (strings, magic
        # bytes, disassembly constants, literal data-section words, parser
        # token tables). Channel order is stable so corpus discovery does not
        # depend on hash iteration order.
        self._merge_profile_dictionary()

        # Crypto tables in the target's data sections; resolves --hlx-algo auto.
        self._sniff_crypto()
        self._check_sboxes()
        self._arm_sbox_encoders(rq_sbox)

        # Cmplog: comparison tracing via LD_PRELOAD
        self._cmplog = None
        # The most recent execution's own comparison vector, refilled by the
        # drain in fuzz_one and empty whenever cmplog is off.
        self._last_cmp_fired: dict[str, int] = {}
        self._last_cmp_asserted: dict[str, int] = {}
        self._cmplog_skip_counter = 0  # adaptive cmplog collection skip
        self._cmplog_records_mode = CmplogRecords.ON  # shim record emission
        # Tri-state: None = auto-detect, True = forced on, False = forced off.
        # Auto-detect resolves here rather than at the direct_lite decision
        # further down, because that site only runs when self._cmplog is
        # already non-None -- i.e. it could refine how cmplog runs, never
        # whether it runs at all.
        # Seed stability calibration (handover item D). n_runs per accepted
        # seed; 0 disables. Opt-in: see _calibrate_seed_stability.
        self._calibrate_stability = int(calibrate_stability or 0)
        # Read live edges from the shim's touched-slot bitmap (ShmCoverage._scan_touched):
        # None (default) decides by map size, True/False force it.
        self._touched_scan = resolve_touched_scan(touched_scan, self.map_size)
        # F2: rerun an execution that reported new coverage and keep only what
        # reproduces. See _confirm_new_coverage.
        self._cov_retry = min(max(int(cov_retry or 0), 0), COV_RETRY_MAX)
        self._confirm_novelty = bool(confirm_novelty or priming_check or self._cov_retry)
        # Reruns per gate: --cov-retry N, else the single --confirm-novelty rerun.
        self._confirm_reruns = max(self._cov_retry, 1)
        # Ids that fired in some gate runs but not all; bounded by FLAKY_IDS_MAX.
        self._flaky_ids: set[int] = set()
        self._flaky_events = 0
        # Revizor priming check: rerun the parent after a novel mutant; new ids
        # it also hits are history-driven. See _primer_ids.
        self._priming_check = bool(priming_check)
        self._primed_ids = 0
        # AntiFuzz §4.2/§4.3: LD_PRELOAD shim faking self-ptrace + dropping delays.
        self._antifuzz_evade = bool(antifuzz_evade)
        self._confirmed_edges: frozenset[int] | None = None
        self._confirm_stats = {"reruns": 0, "withdrawn": 0, "phantom_ids": 0}
        self._unstable_edges: set[int] = set()
        self._stability_calibrations = 0
        self._cmplog_auto = True  # always auto-detect; no tri-state any more
        self._compcov_level = (
            0 if compcov_level < 0 else (2 if compcov_level > 2 else int(compcov_level))
        )
        if self._compcov_level and not cmplog:
            print("[!] --compcov-level requires cmplog; ignoring (cmplog is off)")
            self._compcov_level = 0
        if cmp_prune_const and not cmplog:
            print("[!] --cmp-prune-const requires cmplog; ignoring (cmplog is off)")
            cmp_prune_const = False
        # Cmplog is always on by default; detection runs unconditionally to
        # drive the confirmation message and decide whether to build the shim.
        # cmplog=False is accepted for programmatic callers that need it off.
        if cmplog:
            has_cmplog = _detect_cmplog(self.target)
            if has_cmplog:
                print("[*] Cmplog: target is instrumented, enabling comparison tracing")
            else:
                print(
                    "[!] Cmplog: target does not appear to be instrumented; "
                    "shim compilation will be attempted"
                )
            from fuzzer_tool.core.cmplog import CmplogCollector, Preload
            from fuzzer_tool.core.elf import trace_cmp_call_sites

            self._cmplog = CmplogCollector(
                max_tokens=cmplog_max_tokens,
                max_pairs=cmplog_max_pairs,
                workdir=cmplog_workdir,
                fifo_sink=cmplog_fifo_sink,
                fifo_max_buffered=cmplog_fifo_sink_size,
                debug=self.debug,
                # Per-PC-site counters feed _record_cmp_progress so growth is
                # measured per comparison site, not folded across a family
                # (P0-3).  The shim cost is one hash probe per comparison.
                site_counts=True,
                compcov_level=self._compcov_level,
                prune_const=cmp_prune_const,
                site_cap=cmplog_site_cap,
                dedup_scope=cmplog_dedup_scope,
                record_channel=cmplog_records,
                # Sizes the record table's site index; scanned only when used.
                record_call_sites=(
                    trace_cmp_call_sites(self.target)
                    if cmplog_records is RecordChannel.SHM
                    else None
                ),
                # A target with the shim compiled in already intercepts
                # libc; a preloaded copy would count every call twice.
                # A big-endian target cannot load the host-built shim either.
                preload=(
                    Preload.NONE
                    if has_cmplog or self._byte_order is ByteOrder.BIG
                    else Preload.SHIM
                ),
                order=self._byte_order,
            )
            if self._cmplog.start():
                from fuzzer_tool.core.elf import detect_cmplog_functions

                funcs = detect_cmplog_functions(self.target)
                funcs_str = ",".join(funcs)
                print(f"[*] Cmplog: comparison tracing enabled ({funcs_str})")
                from fuzzer_tool.core.rq_encodings import encoders_summary

                encoders = encoders_summary()
                print(
                    f"[*]   Redqueen encoders: {len(encoders)} ({', '.join(e['name'] for e in encoders)})"
                )
            else:
                print("[!] Cmplog: failed to compile shim, disabling")
                self._cmplog = None
        else:
            print("[*] Cmplog: disabled (--no-cmplog); trace-cmp hooks in the target log nothing")

        # --hail-mary force-enables every cmplog-fed feature, but without a
        # collector none of them can ever receive data. Disable them once
        # here instead of building Z3 solvers, probes and secant logs that
        # are then discarded -- and of spending colorize executions whose
        # taints only redqueen/weizz (both cmplog-only) would ever read.
        if self._cmplog is None:
            fed = [
                name
                for name, on in (
                    ("colorize", self.colorize),
                    ("weizz-tags", self.weizz_tags),
                    ("path-negation", path_negation),
                    ("enable-smt-z3", enable_smt_z3),
                    ("affine-mod", affine_mod),
                    ("i2s-fixpoint", i2s_fixpoint),
                    ("impossible-prune", impossible_prune),
                    ("fox-newton", fox_newton),
                )
                if on
            ]
            if fed:
                print(f"[!] --no-cmplog: disabling cmplog-fed features ({', '.join(fed)})")
            self.colorize = False
            self.weizz_tags = False
            self.validity_energy = False  # needs the weizz map
            path_negation = False
            enable_smt_z3 = False
            affine_mod = False
            derived_cmp = False
            i2s_fixpoint = False
            impossible_prune = False
            fox_newton = False

        # self.checksum_learner: constructed by analyzer_registry.wire_all()
        # below (swallow_errors=True there reproduces this analyzer's
        # original try/except-on-construction fail-open behaviour).

        # z3 wall-time limits (ms): per query, and shared per fuzz round.
        z3_budget.BUDGET.configure(smt_query_cap, smt_round_budget)

        # SMT solver: arithmetic constraint solving on cmplog pairs
        self._smt_solver = None
        self._enable_smt_z3 = enable_smt_z3

        # Concolic / path-negate solutions: whole inputs, popped by mutate().
        self._smt_candidates: collections.deque[bytes] = collections.deque(maxlen=SMT_QUEUE_MAX)

        # Path-condition negation. Independent of --enable-smt-z3: that flag
        # selects the modulo-solving strategy for cmplog pairs, whereas this
        # solves for inputs that flip a branch outright.
        self._path_solver = None
        if path_negation:
            from fuzzer_tool.core.path_constraints import PathConstraintSolver, _z3

            if _z3() is None:
                print("[!] Path negation requested but z3 is unavailable — disabled")
            else:
                self._path_solver = PathConstraintSolver()
                print("[*] Path negation: solving for branch-flipping inputs")

        self._mod_solving = mod_solving if enable_smt_z3 else "heuristic"
        if enable_smt_z3:
            from fuzzer_tool.core.smt_solver import Z3Solver

            self._smt_solver = Z3Solver(mod_solving_mode=mod_solving)
            if self._smt_solver._available:
                print(f"[*] SMT solver: modulo solving mode '{mod_solving}'")

                # Trace mode: pre-compute PC→divisor map from static analysis
                if mod_solving == "trace":
                    from fuzzer_tool.core.elf import extract_div_constants

                    div_targets = multi_targets or [target]
                    div_map: dict[int, int] = {}
                    weak_set: set[int] = set()
                    for t in div_targets:
                        try:
                            d, w = extract_div_constants(t)
                            div_map.update(d)
                            weak_set.update(w)
                        except Exception:
                            log.debug("Failed to extract DIV constants from %s", t)
                    if div_map or weak_set:
                        from fuzzer_tool.core.smt_solver import (
                            set_pc_divisor_map,
                            set_weak_mod_set,
                        )

                        set_pc_divisor_map(div_map)
                        set_weak_mod_set(weak_set)
                        print(
                            f"[*] SMT solver: loaded {len(div_map)} PC→divisor mappings"
                            f" + {len(weak_set)} weak modulus PCs"
                        )
                    else:
                        print("[!] SMT solver: no DIV/IDIV with known divisor in target(s)")
            else:
                print(
                    "[!] SMT solver: z3-solver not installed — install with: pip install z3-solver"
                )
                self._smt_solver = None

        # Gated on the *request* (enable_smt_z3), not on self._smt_solver.
        # It used to test `self._smt_solver is not None`, but the z3-missing
        # branch above has already set that to None -- so on a machine
        # without z3 this whole block was skipped and _enable_smt_z3 stayed
        # True, leaving the flag claiming an SMT path that has no solver
        # *and* no cmplog behind it. The two conditions are independent and
        # both have to clear the flag.
        if enable_smt_z3 and self._cmplog is None:
            print("[!] SMT solver: --enable-smt-z3 requires --cmplog; disabling SMT path")
            self._smt_solver = None
            self._enable_smt_z3 = False

        # A private temp dir in both modes (2026-11-24 review): the old
        # non-file branch pre-assigned a predictable /tmp/fuzzer_<pid>
        # path — dead for the file-mode-gated consumers, but one refactor
        # away from a fixed-name write, and every other temp path in the
        # tree is already mkstemp/mkdtemp.
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="fuzzer_"))
        atexit.register(_cleanup_tmp_dir, self._tmp_dir)
        self._input_file = None
        self._export_input_env()

        self.ptrace_cov: PtraceCoverage | None = None
        self.shm_cov: ShmCoverage | None = None
        self._forkserver = None
        if self.use_coverage:
            if no_shm:
                self._setup_ptrace(target, deep_coverage, max_bps)
            else:
                try:
                    self.shm_cov = ShmCoverage(
                        size=self.map_size,
                        touched_bitmap=self._calibrate_stability > 0,
                        touched_scan=self._touched_scan,
                        order=self._byte_order,
                    )
                    print(f"[*] Coverage: AFL SHM bitmap, id={self.shm_cov.env_id}")
                except OSError:
                    self._setup_ptrace(target, deep_coverage, max_bps, fallback_hint=True)

        # Per-target SHM for multi-target mode
        if self.multi_targets and self.use_coverage and not no_shm:
            for t in self.multi_targets:
                try:
                    self._target_shm_covs[t] = ShmCoverage(
                        size=self.map_size,
                        touched_bitmap=self._calibrate_stability > 0,
                        touched_scan=self._touched_scan,
                        order=self._byte_order,
                    )
                except OSError:
                    log.warning("Failed to create SHM for %s, using shared SHM", t)
            if self._target_shm_covs:
                print(f"[*] Multi-target: {len(self._target_shm_covs)} per-target SHM regions")

        # Block bitmap for the stats "blocks:" field. Single target only:
        # targets sharing os.environ would share one guard index space.
        self._block_bitmap: BlockBitmapShm | None = None
        self._sancov_tables: SancovTables | None = None
        if self.shm_cov and not self.multi_targets:
            self._block_bitmap = self._open_block_bitmap(target)
            self._sancov_tables = self._open_sancov_tables()

        # --c11: rides the block bitmap's guard marks and the pc-table dump.
        self._c11: C11Channel | None = self._open_c11(target) if c11 else None

        # --value-profile: exported before any target spawns.
        self._vp: ValueProfileChannel | None = self._open_vp(target, value_profile)

        # --ijon: max-map segment for IJON_MAX/MIN. Single target only, like
        # the block bitmap: targets sharing os.environ share one segment.
        self._ijon: IjonChannel | None = None
        if ijon and self.shm_cov and not self.multi_targets:
            self._ijon = self._open_ijon(target, ijon_schedule_maxmap)

        # --stack-depth-max: the depth comes from the SHM header; no SHM, no signal.
        self._stack_max: StackMax | None = None
        if stack_depth_max and self.shm_cov:
            self._stack_max = StackMax()
        elif stack_depth_max:
            print("[!] --stack-depth-max: needs AFL SHM coverage; disabled")

        # --shared-virgin: one novelty store across the per-target tables.
        self._shared_virgin: SharedVirgin | None = None
        if shared_virgin:
            self._enable_shared_virgin()

        # Here rather than beside the disable_aslr() call above: that runs
        # before self.use_coverage is assigned and before the coverage
        # backend is chosen, so acting there would touch --no-coverage and
        # --no-shm runs, neither of which reads a shim edge id. Still before
        # anything executes a target, which is what matters -- the variable
        # is read once per target process.
        self._ensure_ctx_ids_are_exec_stable(list(self.multi_targets or [self.target]))

        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.crashes_dir.mkdir(parents=True, exist_ok=True)
        # Always set, so a previous Fuzzer on this dir cannot leak its mode.
        # Close any store a previous Fuzzer left open: compaction needs the archive idle.
        seed_zip.configure(self.corpus_dir, ZipMode.OFF)
        seed_zip.compact_over(self.corpus_dir, zip_compact_ratio)
        if zip_seed_corpus:  # zip mode off never writes the archive
            seed_zip.uproot(self.corpus_dir)
        seed_zip.configure(self.corpus_dir, ZipMode.ON if zip_seed_corpus else ZipMode.OFF)
        # --delta-corpus: children stored as delta records (keyframes bound chains).
        self._delta_store = DeltaStore(self.corpus_dir) if delta_corpus else None

        # Single-file state store (replaces per-component JSON files).
        # Loaded eagerly so all components can fetch their section via get().
        from fuzzer_tool.core.state_store import StateStore

        self._state_store = StateStore(self.corpus_dir, enabled=not no_save_state)
        if self.resume:
            self._state_store.load()
        else:
            # Not merely "don't load": get() lazy-loads on first access, so
            # skipping load() here deferred the read instead of preventing it.
            self._state_store.start_empty()

        self._fluctuation_beta = fluctuation_beta
        self._fluctuation_window = fluctuation_window
        self._fluctuation_requested = fluctuation

        self.corpus: list[bytes] = []
        self.seen_hashes: set[str] = set()
        self.irreplaceable_hashes: set[str] = set()
        # Executed-input filter.  The mutation space is not uniform: stall
        # recovery, dictionary ops and the deterministic stages collapse onto
        # very short buffers, so the same mutant is handed to the target
        # hundreds of times.  A membership test costs ~1us against a ~1.5ms
        # exec, so re-rolling the mutation on a hit is close to free.
        # Generational: wiped once `capacity` inputs are absorbed, which keeps
        # the realised FP rate at 1e-3 over an unbounded exec stream.
        self._dedup_execs = dedup_execs
        self._seed_calibration = seed_calibration
        self._exec_dedup_backend = exec_dedup_backend
        if exec_dedup_backend == "cuckoo":
            from fuzzer_tool.core.cuckoo import CuckooFilter

            self._exec_bloom = CuckooFilter(capacity=EXEC_BLOOM_CAPACITY)
        elif exec_dedup_backend == "bloom":
            self._exec_bloom = BloomFilter(capacity=EXEC_BLOOM_CAPACITY, error_rate=1e-3)
        else:
            raise ValueError(
                f"unknown exec_dedup_backend {exec_dedup_backend!r}; expected 'bloom' or 'cuckoo'"
            )
        # Pruned seed filter: when --cuckoo-seed-filter is set, a
        # CuckooFilter tracks all pruned seeds so their mutations
        # are skipped in _dedup_mutate(). None when disabled.
        self.cuckoo_seed_filter: CuckooFilter | None = None
        self._cuckoo_recovered: set[str] = set()
        if cuckoo_seed_filter:
            from fuzzer_tool.core.cuckoo import CuckooFilter

        self._dedup_hits = 0
        self._dedup_gaveup = 0
        # Negative bloom: a pre-built filter of known inputs. A mutant
        # matching it is skipped before execution, independent of
        # --no-dedup-execs (the filter is the user's word, not the fuzzer's).
        self._neg_bloom = negative_bloom
        self._neg_bloom_hits = 0
        # --orbit-dedup: the exec filter hashes the orbit minimum, so inputs
        # the user declared equivalent cost one exec. _orbit_folded counts
        # repeats whose raw bytes differ from their orbit minimum (upper
        # bound on drops caused by the declaration).
        self._orbit_specs = list(orbit_dedup or [])
        self._orbit_folded = 0
        # Folded repeats executed anyway to catch a wrong declaration.
        self._orbit_probe = OrbitProbe(orbit_probe) if self._orbit_specs and orbit_probe else None
        self._orbit_probe_pending = False
        # Performance novelty (per-edge max hit count). Separate from the
        # coverage signal on purpose -- see ShmCoverage._update_max_counts.
        self._perf_novelty = perf_novelty
        self._perf_novelty_hits = 0
        # Zest validity channel: the harness reports parser rejection with
        # an exit code, and coverage reached on accepted inputs gets its own
        # map. Inert without --reject-code -- see core/validity.py.
        self._validity = ValidityChannel(reject_code)
        self._validity_admits = 0
        self._reject_stats = RejectStats()
        # --mutant-dedup: per-seed ring of rejected mutant outputs, checked
        # in _is_repeat before the exec bloom. None when disabled.
        self._mutant_dedup = MutantDedup() if mutant_dedup else None
        self._mutant_dedup_hits = 0
        # Comparison progress (per-callback max asserted count in a single
        # execution). The same shape as the per-edge maxima above, one
        # channel over: an input that satisfies more comparisons of some
        # family than any input before it got further into the parser, and
        # says so even when it flipped no branch the map had not already
        # seen. That is the regime the cmplog-band operators
        # (magic_byte_search, climb_hill, gradient_descent, condstmt_solve)
        # work in, and the only reward they had was the edge that arrives
        # once the comparison is fully solved -- so seven of eight correct
        # bytes paid exactly nothing.
        # Keyed by callback name and, when the shim's site counters are
        # available, by (callback, pc).  The two key spaces are disjoint.
        self._cmp_max_asserted: dict[str | tuple[str, int], int] = {}
        self._cmp_novelty_hits = 0
        self.crash_hashes: set[str] = set()
        self.crash_sigs: dict[str, int] = {}
        self.crash_frames: dict[str, list[str]] = {}  # sig -> frames for clustering
        self.hangs_deduped = 0  # timeouts whose trace hit no new hang edge
        # Crash-stop state captured by the ptrace runner (fault address from
        # PTRACE_GETSIGINFO, registers from PTRACE_GETREGS); consumed by
        # corpus_manager.save_crash for the sidecar + signature.
        self._last_fault_addr: int | None = None
        self._last_regs: dict[str, int] = {}
        # Lazy probe: whether ptrace crash triage (re-running direct_lite
        # crashes through the ptrace-attached loader) is usable here.
        self._triage_ok: bool | None = None
        self._init_shim_watch()
        # Target vs cycle wall time, drained per stats line.
        self._exec_timer = ExecTimer()
        self.exec_count = 0
        self.crash_count = 0
        self.coredump_count = 0
        self.save_core = save_core
        # --save-core is armed only after seed calibration: RLIMIT_CORE stays
        # untouched and no core is written while seeds are calibrated. Crashes
        # found meanwhile are queued and dumped once armed.
        self._core_armed = False
        self._deferred_cores: list[tuple[bytes, str]] = []
        self.timeout_count = 0
        self.start_time = self._clock.time()
        # Host-clock start for the status line; start_time may be virtual.
        self._wall_start = time.time()
        self.last_report: SanitizerReport | None = None
        self.op_counts: dict[str, int] = {}
        self.op_success: dict[str, int] = {}
        # Selections where the operator could actually have fired -- i.e.
        # its own format sniffer matched the input it was handed. Equal to
        # op_counts for every ungated operator; strictly smaller for a
        # sniffer-gated one on a corpus that does not contain its format.
        # This, not op_counts, is the honest denominator for a success rate
        # in that regime -- paired with op_success_applicable below, which
        # is the numerator over the same selections.
        self.op_applicable: dict[str, int] = {}
        self.op_success_applicable: dict[str, int] = {}
        self.op_edges: dict[str, int] = {}
        # RO/RD classification counts (Du orientation vs history-reversal
        # distinction, docs/handover/handover_RoRd.md Phase C1). Metadata
        # only -- never read back to gate operator selection. Keyed by
        # OrientationClass.value ("ro" / "rd" / "neutral").
        self._ro_rd_edge_counts: dict[str, float] = {"ro": 0.0, "rd": 0.0, "neutral": 0.0}
        self._peak_rss = libc_mem.peak_rss_kb()
        self._discovery_execs: array = array("Q")  # exec_count per discovery snapshot
        self._discovery_edges: array = array("Q")  # cumulative edges per snapshot
        self._discovery_timestamps: array = array("d")  # wall-clock timestamp per snapshot
        self._crash_rate_execs: array = array("Q")  # exec_count per crash-rate sample
        self._crash_rate_counts: array = array("Q")  # crash_count per sample
        self._duplicate_reject_count = 0
        self._total_corpus_attempts = 0
        # AntiFuzz §4.1 hash-keyed coverage: calibration probe + runtime alarm.
        self._coverage_noise = NoiseVerdict.UNMEASURED
        self._admission_monitor = AdmissionMonitor()
        self._pruned_count = 0
        self._exec_baseline = 0
        self._peak_eps = 0.0
        self._total_exec_time = 0.0
        self._replay_budget_ms: float = 0.2  # max 200ms per batch for crash replay
        self._crash_replays: dict[str, list[int]] = {}  # sig -> list of ReplayOutcome verdicts
        # sig -> crash base name on disk, so the replay scheduler can open the
        # right file instead of guessing at it by filename prefix (finding #22).
        self._crash_files: dict[str, str] = {}
        # Signature the most recent save_crash() counted its crash under, or
        # None when that crash was not written. Set by CorpusManager.save_crash.
        self._last_crash_signature: str | None = None
        self.replay_n: int = replay_n  # --replay-N: replay each crash N times
        # --repro-gate N: novel crashes replayed <= N times before saving;
        # failures land in crashes/no_repro/ under their own dedup maps.
        self.repro_gate: int = repro_gate
        self.no_repro_hashes: set[str] = set()
        self.no_repro_sigs: dict[str, int] = {}
        # --crash-tmin-execs: shrink novel crashes at maintenance ticks (None = off).
        # Lambdas: the runner and corpus manager are built later in __init__.
        self._crash_shrinker: CrashShrinker | None = None
        if crash_tmin_execs > 0:
            self._crash_shrinker = CrashShrinker(
                lambda d: self._runner.run_target(d),
                lambda rc, err: self._corpus_manager.run_signature(rc, err),
                max_execs=crash_tmin_execs,
            )
        # Novel-crash GDB replays run beside the loop (were ~2 s inline each).
        self._crash_gdb = CrashGdbQueue(target, self.crashes_dir, max(5, int(timeout or 0)))
        self.asan_target: str | None = asan_target  # --asan-target: ASAN-instrumented variant
        self.ubsan_target: str | None = ubsan_target  # --ubsan-target: UBSAN-instrumented variant
        self._crash_sanitizer_replays: dict[str, dict] = {}  # sig -> {data, asan, ubsan}
        self.crash_blocklist: set[str] = crash_blocklist or set()
        self.crash_allowlist: set[str] = crash_allowlist or set()
        # --crash-blacklist: signatures dropped before triage or saving. They
        # still count in crash_count (a crash was detected); hits tracks how
        # many were ignored.
        self.crash_blacklist: set[str] = crash_blacklist or set()
        self.crash_blacklist_hits = 0
        self.save_smaller: bool = save_smaller
        self.honggfuzz: bool = honggfuzz
        # A counter list or an instruction limit implies --hw-perf.
        self.hw_perf: bool = hw_perf or bool(hw_perf_counters) or hw_instr_limit > 0
        self._hw_instr_limit: int = hw_instr_limit
        self._hw_perf_counters: list[str] | None = hw_perf_counters
        self.intel_pt: bool = intel_pt
        self.intel_pt_mode: str = intel_pt_mode
        self.lbr: bool = lbr
        self.lbr_period: int = int(lbr_period or 0)
        self.crash_min_sizes: dict[str, int] = {}  # signature -> min trigger size
        # Honggfuzz power factor stats (for display)
        self._hf_novelty_boosts: int = 0
        self._hf_freshness_boosts: int = 0
        self._hf_fertility_boosts: int = 0
        self._hf_density_boosts: int = 0
        self._hf_entropy_penalties: int = 0
        self._hf_timeout_penalties: int = 0
        self._favored: set[str] = set()

        # Live min-cover stat (_refresh_cover); -1 = not computed yet.
        self._min_cover_size = -1
        self._cover_version = -1
        self._cover_cost = 0.0
        self._cover_at = 0.0

        # self._exec_time_tracker / self._exec_time_anomaly: constructed by
        # analyzer_registry.wire_all() below.

        self._last_child_pid: int | None = None

        self.stats_file = Path(stats_file) if stats_file else None
        self.stats_interval = stats_interval
        # Optional stack heartbeat: a daemon thread writes the main-thread
        # stack to this file every few seconds, so a SIGKILL (uncatchable)
        # still leaves the last executing location on disk.
        self._stack_heartbeat_path = Path(stack_heartbeat) if stack_heartbeat else None
        self._last_stats_exec = 0
        self._eps = 0.0
        # Kalman filter for denoised EPS tracking.
        # Uses 2D RobustKF to handle scheduling jitter / GC pauses / bursty
        # throughput.  The adaptive-R variant learns the actual measurement
        # noise online.  Filtered rate replaces the raw sliding-window in
        # dict pruning, stats-interval calc, etc.
        self._eps_kf = None  # lazy-initialized after first stats tick
        self._last_eps_count = 0  # exec_count at last EPS KF update
        self._last_eps_time = 0.0  # monotonic time at last EPS KF update
        # exec_count at the start of this process (0 for fresh runs, loaded
        # value for --resume).  EPS display and interval math subtract it so
        # resumed runs don't divide the cumulative count by fresh wall time.
        self._resume_baseline_exec = 0

        # Rolling avg-eps samples (one per stats tick). The first ticks often
        # show inflated EPS (bursty warm-up, startup time in the denominator),
        # so the stats line is held until the window fills and the effective
        # stats interval is driven by the window mean, not a single reading.
        self._eps_history: array = array("d")
        self._eps_history_max = 10  # stabilization window (in stats ticks)

        # Bayesian seed quality estimation
        self._seed_quality = BayesianSeedQuality(rng=self._rng)

        # Schedule ablation: per-iteration CSV log of signal contributions
        self._ablation_path = Path(schedule_ablation) if schedule_ablation else None
        self._ablation_file = None
        if self._ablation_path:
            self._ablation_path.parent.mkdir(parents=True, exist_ok=True)
            self._ablation_file = open(self._ablation_path, "w")  # noqa: SIM115
            self._ablation_file.write(
                "iter,seed_idx,seed_hash,fuzz_count,coverage_edges,age_s,"
                "temperature,base_w,burst,penalty,subsumption,diversity,"
                "spatial,mdl,final_w,new_coverage,new_crash,operator\n"
            )
            self._ablation_file.flush()

        # Support multiple markov orders via comma-separated list or single int
        if isinstance(markov_order, str):
            orders = [int(o.strip()) for o in markov_order.split(",")]
        elif isinstance(markov_order, list):
            orders = markov_order
        else:
            orders = [markov_order]
        # LEARNED: Markov smoothing and CEM α refit as Dirichlet MLEs (core/dirichlet.py)
        self._dirichlet_alpha = dirichlet_alpha
        if len(orders) > 1:
            self.markov = MarkovEnsemble(
                orders=orders, blend=markov_blend, rng=self._rng, alpha_mode=dirichlet_alpha
            )
        else:
            self.markov = MarkovChain(order=orders[0], rng=self._rng, alpha_mode=dirichlet_alpha)
        self.markov_generate = markov_generate
        self.markov_trained = False
        self._markov_switch = markov

        # ── Extracted modules ──────────────────────────────────────────
        self._operators = OperatorEngine(self)
        if stall_mode is not None:
            self._operators.bind_stall_mode(stall_mode)
        self._seed_picker = SeedPicker(self)
        self._runner = TargetRunner(self)
        self._stats = StatsReporter(self, rng=self._rng)
        self._corpus_manager = CorpusManager(self)
        if self._afl_custom is not None:
            self._bind_afl_hooks()
        self._poisson_admission = None  # lazy-init; created on first save_to_corpus()
        # PoissonDiskAdmission holds a reference to _edge_tracker._minhash,
        # which is only fully initialized after corpus init; lazily create it
        # on first admission check so the reference is valid.

        # Intel PT coverage (optional, uninstrumented binaries).  Built
        # before the counters so the banner order matches the flag order.
        self.pt_cov = None
        self._pt_session = None
        if self.intel_pt:
            self._setup_intel_pt()

        # Sampled branch-record coverage (AMD BRS/LbrExtV2, Intel LBR).
        self.branch_cov = None
        self._lbr_session = None
        if self.lbr:
            self._setup_lbr()

        # Hardware performance counters (optional, requires CAP_PERFMON)
        self._perf_counters = None
        self._last_perf_deltas: dict[str, int] = {}
        if self.hw_perf:
            from fuzzer_tool.adapters.perf_event import PerfCounters

            self._perf_counters = PerfCounters(counter_names=self._hw_perf_counters)
            if not self._perf_counters.available:
                log.warning("Hardware perf counters not available (needs CAP_PERFMON or root)")
                self._perf_counters = None
                self.hw_perf = False

        # Counter-driven signals; None/0 without counters (ifs up: the
        # per-exec sites test one attribute).
        self._hw_max = None
        self._fault_budget = None
        if self._perf_counters:
            from fuzzer_tool.core.hw_signals import DEFAULT_FAULT_BUDGET_MB, FaultBudget, HwMax

            self._hw_max = HwMax()
            self._fault_budget = FaultBudget(self._rss_limit_mb or DEFAULT_FAULT_BUDGET_MB)
        counts_instr = self._perf_counters is not None and self._perf_counters.has_pmu
        if self._hw_instr_limit and not counts_instr:
            print("[!] --hw-instr-limit: no instruction counter (no PMU); limit ignored")
            self._hw_instr_limit = 0

        # Doppler samples SHM hit counts only: without SHM it would score
        # nothing and silently act as 'base' while reported as enabled.
        if schedule == "doppler" and self.shm_cov is None:
            print("[!] Doppler schedule: needs AFL SHM coverage; falling back to 'base'")
            schedule = "base"

        # Seed-level energy multiplier: scales mutations_per_input per seed
        self._seed_scorer = SeedScorer(
            schedule=schedule or "base",
            aflgo_cooling=aflgo_cooling,
            t_x_minutes=t_x_minutes,
        )
        self._power_schedule = schedule
        self._last_perf_score = 100.0  # default multiplier (1x)
        # Power Doppler flow energy: fed per execution, read per pick.
        self._doppler = None
        if schedule == "doppler":
            from fuzzer_tool.core.power_doppler import PowerDoppler

            self._doppler = PowerDoppler()

        # Seed key: computed on demand from corpus manager.  Caching the
        # full bytes object as a dict key pinned every unique mutation in
        # memory between minimization passes, which is the primary cause of
        # the 10 GB RSS growth during long stalls.

        # Per-byte sensitivity tracker (Lyapunov exponent). Constructed here
        # (via the "early" analyzer_registry phase, before
        # _init_seed_metadata) so load_state (resume) can restore
        # sensitivity.json — it crashed with AttributeError otherwise.
        self._use_sensitivity = sensitivity or byte_interaction or influence
        self._use_byte_interaction = byte_interaction
        self._use_field_hmm = field_hmm
        self._field_hmm_states = field_hmm_states
        self._stage = SeedStage(stage_execs)
        if stage_execs > 1:
            self._operators.hold_stage(self._stage)
        from fuzzer_tool.core.analyzer_registry import REGISTRY as _ANALYZER_REGISTRY

        _ANALYZER_REGISTRY.wire_all(self, phase="early")
        if influence:
            from fuzzer_tool.core.analyzers.analyzer_influence import WindowInfluenceTracker

            self._sensitivity = WindowInfluenceTracker(
                max_seeds=50, max_bytes=self.max_len, sample_rate=0.02
            )

        # Statistical region profiling (randomness.profile_buffer): labels
        # each window of a seed incompressible / tabular / textual /
        # repetitive and weights byte selection accordingly, so mutation
        # effort moves off compressed payloads and onto offset and length
        # tables. Off by default -- the profile costs ~1 ms per 4 KiB, which
        # is only worth paying on structured targets, and it is cached per
        # seed in OperatorEngine rather than recomputed per mutation.
        self._use_region_profile = region_profile

        # Joint liveness (core/joint_liveness.py): pair probes over regions the
        # per-region estimators call dead, so a region that only matters in
        # combination regains its mutation weight. Down-weighting is a
        # --region-profile mechanism, so without it there is nothing to revoke.
        self._joint_liveness = None
        self._last_joint_probe = None
        if joint_liveness:
            from fuzzer_tool.core.joint_liveness import JointLiveness

            self._joint_liveness = JointLiveness(self._rng)
            if not region_profile:
                log.warning("--joint-liveness has no effect without --region-profile")
            log.info("Joint liveness probing enabled")

        # Weighted mutation lineage tree (parent/ops/sites/new-edge weight
        # per seed). Initialised early so the post-metadata rebuild can
        # consume it; rebuilt from persisted seed_meta after metadata init.
        self._use_lineage = lineage
        # Backtracking widens exploration: when a lineage branch stops
        # producing edges, its seeds are penalised geometrically by depth so
        # weight shifts back toward shallow seeds with unexplored siblings.
        # Implies --lineage (needs the tree to know what a branch is).
        self._use_lineage_backtrack = bool(lineage_backtrack and lineage)
        self._lineage_backtrack_decay = 0.7
        self._lineage_backtrack_min_fuzz = 8
        # --lineage-exhaust: backtrack reads an incremental exhausted flag
        # (soksolv dead-end propagation) instead of a subtree DFS per weight.
        self._lineage_exhaust = bool(lineage_exhaust and self._use_lineage_backtrack)
        # Weighted local-search Maximum Disjoint Set selection in
        # auto_minimize_corpus: replaces flat top-K-by-score with a
        # value-weighted packing over Jaccard-signature space (see
        # core/mds_local_search.py). Only affects the count-budget path
        # (max_corpus_bytes uses its own knapsack).
        self._use_mds_select = mds_select
        # Minimax Phases 3-5: --minimax-select (robust backups in
        # auto_minimize_corpus), --op-minimax (bandit lookahead),
        # --wall-order (condstmt_solve wall order).
        self._use_minimax_select = bool(minimax_select)
        # --inverse-lottery-select: auto_minimize_corpus evicts optional seeds
        # by an inverse lottery (P(victim) ~ 1/keep-score) instead of top-K.
        self._use_inverse_lottery_select = bool(inverse_lottery_select)
        self._use_op_minimax = bool(op_minimax)
        self._use_wall_order = bool(wall_order)
        # MCTS seed scheduling walks the lineage genealogy, so it is
        # meaningless without the tree; --mcts implies --lineage.
        self._use_mcts = bool(mcts)
        self._mcts = None
        if self._use_mcts and not lineage:
            lineage = True
            log.info("--mcts implies --lineage (MCTS schedules over the lineage tree)")

        # "alphabeta" arm: same lineage dependency, Thompson-sampling descent (not minimax).
        self._use_alphabeta = bool(alphabeta)
        self._alphabeta = None
        if self._use_alphabeta and not lineage:
            lineage = True
            log.info("--alphabeta implies --lineage (the arm schedules over the lineage tree)")

        self._lineage = None
        if lineage:
            from fuzzer_tool.core.lineage import LineageTree

            self._lineage = LineageTree()
            log.info("Mutation lineage tree enabled")

        if self._use_mcts and self._lineage is not None:
            from fuzzer_tool.core.schedulers.seed_mcts import MCTSSeedScheduler

            self._mcts = MCTSSeedScheduler(rng=self._rng)
            log.info("MCTS seed scheduling enabled")

        if self._use_alphabeta and self._lineage is not None:
            from fuzzer_tool.core.schedulers.seed_mcts import AlphaBetaMCTSSeedScheduler

            self._alphabeta = AlphaBetaMCTSSeedScheduler(rng=self._rng)
            log.info("Alpha-beta (Thompson descent) seed scheduling enabled")

        # K-Scheduler node channel: mutually exclusive with directed mode
        # (both upload __AFL_DIST_SHM_ID; evaluation campaigns are not
        # directed). Built before _load_corpus(): --resume checks the
        # node_channel contract and restores Katz state there.
        # --lightweight (RunMode.LITE) never builds it: the ICFG decode is
        # the dominant startup cost and LITE does no Katz scheduling.
        self._katz_channel = None
        if not targets and run_mode is not RunMode.LITE:
            try:
                from fuzzer_tool.services.katz_channel import KatzChannel

                # Host clock: the recompute budget meters real CPU cost, which
                # the virtual clock reads as 0 (rebuilt every 50 execs).
                ch = KatzChannel.build(target, use_cfg_cache=use_cfg_cache, debug=self.debug)
                if ch is not None and ch.upload():
                    self._katz_channel = ch
                    print(
                        f"[*] K-Scheduler node channel: {len(ch.node_of)} probe sites, "
                        f"{ch.n_nodes} ICFG nodes"
                    )
            except Exception as e:  # noqa: BLE001
                log.warning("Katz channel setup failed: %s", e)

        # The branch arm reads the Katz channel's ICFG and node masks.
        if seed_branch_scheduler and self._katz_channel is not None:
            self._katz_channel.enable_branch(
                FrontierRank.CUT_DAMAGE if cut_damage else FrontierRank.HITS
            )
        elif seed_branch_scheduler:
            log.warning(
                "--seed-branch-scheduler needs the Katz node channel (trace-pc, undirected)"
            )
        if cut_damage and not seed_branch_scheduler:
            log.warning("--cut-damage needs --seed-branch-scheduler; ignored")
        self._bind_katz(schedule or "base", elo, seed_branch_scheduler)

        self._load_corpus()
        loaded = self.corpus
        if corpus_tokens is Switch.ON:
            self._learn_corpus_tokens()

        # Load pruned seeds into cuckoo filter if enabled
        # Sized at 10x the corpus + persisted pruned entries; minimum 100_000.
        if self.cuckoo_seed_filter is None and cuckoo_seed_filter and self.corpus_dir is not None:
            from fuzzer_tool.core.cuckoo import CuckooFilter

            # Count persisted pruned entries for sizing.
            pruned_dir = self.corpus_dir / "seeds" / "pruned"
            pruned_count = 0
            if pruned_dir.exists():
                pruned_count = sum(
                    1 for fh in pruned_dir.rglob("id_*") if fh.is_file() and not fh.is_symlink()
                )
            # Also count pruned delta records.
            deltas_pruned_dir = self.corpus_dir / "deltas" / "pruned"
            if deltas_pruned_dir.exists():
                pruned_count += sum(
                    1
                    for fh in deltas_pruned_dir.rglob("delta_*.json")
                    if fh.is_file() and not fh.is_symlink()
                )
            store = seed_zip.lookup(self.corpus_dir)
            if store is not None:
                pruned_count += store.pruned_count()
            capacity = max(10 * len(self.corpus) + pruned_count, 100_000)
            self.cuckoo_seed_filter = CuckooFilter(capacity=capacity)
            self._load_pruned_seeds_into_cuckoo()

        self._apply_seed_transforms()
        if self._corpus_boost > 0 and self.corpus:
            self._boost_corpus_sizes()
        # Transforms/boost replace seeds in memory; refold the byte readout.
        if self.corpus is not loaded:
            self._corpus_manager.rebuild_entropy()
        self._init_seed_metadata()
        self._edge_tracker.evict_tie = EvictTie.COST if prune_cost else EvictTie.AGE
        if prune_density is Switch.ON:
            self._edge_tracker.evict_tie = EvictTie.DENSITY
        self._density_weight = density_weight
        self._edge_tracker.set_edge_store(EdgeStore.PACKED if packed_edges else EdgeStore.BUILTIN)

        # Rebuild the lineage tree from persisted seed_meta (single source
        # of truth; never re-derived from runs to avoid double-counting).
        if self._use_lineage and self._lineage is not None:
            self._lineage.rebuild_from_meta(self.seed_meta, self._seed_key)
        # Load persisted Markov state from state store; skip retrain if loaded.
        # --no-markov: neither, so markov_trained stays False and markov_bytes unarmed.
        markov_on = self._markov_switch is Switch.ON
        # A malformed section is dropped with a warning: retrain instead.
        loaded = markov_on and self._state_store.restore(MARKOV_SECTION, self.markov)
        if self.corpus and not loaded and markov_on:
            self.markov.train_corpus(self.corpus)
        self.markov_trained = self.markov.is_trained()

        # Seed aggregate cache: compute from initial seed_meta
        self._refresh_agg_cache()

        # SkipDet: initialize the skip detector for deterministic stage
        # gating. Default on to match already-shipped behavior; opt out
        # with --no-deterministic if the exec-budget cost (bitflip 1/1
        # alone is 8*len(seed) execs per favored seed) isn't wanted.
        self._skip_detector = (
            SkipDetector(map_size=getattr(self._edge_tracker, "map_size", 65536))
            if deterministic
            else None
        )
        self._det_execs: int = 0

        self.mc_bandit = mc_bandit
        if self._use_op_minimax and not mc_bandit:
            print("[!] --op-minimax needs --mc-bandit (it drives the bandit) — no effect")
        self._sharpe_kelly_blend = sharpe_kelly_blend
        # Bootstrap percolation corpus minimization
        self._use_bootstrap = bootstrap
        self._bootstrap_k = bootstrap_k
        self.mc_cem = mc_cem
        # Opt-in Floyd cycle detection on the MC operator-transition
        # stationary distribution (see MonteCarloScheduler.stationary_distribution).
        # Off by default -- costs extra computation on top of an already
        # non-converged power iteration. Only meaningful alongside mc_bandit
        # or mc_cem, since it's the transition chain those build that gets
        # checked.
        self.mc_cycle_detect = mc_cycle_detect
        self._use_mopt = mopt
        self.mc = (
            MonteCarloScheduler(
                elite_frac=mc_elite_frac,
                refit_interval=mc_refit_interval,
                pairwise_blend=pairwise_blend,
                second_order_blend=second_order_blend,
                decay_interval=mc_decay_interval,
                arm_decay=mc_arm_decay,
                cem_dirichlet_concentration=(
                    _CEM_ALPHA_FALLBACK
                    if dirichlet_alpha is AlphaMode.LEARNED or dirichlet_alpha is AlphaMode.GATED
                    else 0.0
                ),
                cem_alpha_gated=dirichlet_alpha is AlphaMode.GATED,
                rng=self._rng,
            )
            if (mc_bandit or mc_cem or mopt)
            else None
        )
        if self.mc is not None and sharpe_kelly_blend > 0:
            self.mc.set_sharpe_kelly_blend(sharpe_kelly_blend)
        self._mopt = None
        if mopt:
            self._mopt = MOptScheduler(
                n_particles=5,
                window_size=200,
                rng=self._rng,
                marginal_cost_stop_multiplier=mopt_mc_stop_multiplier,
                inertia=swarm_inertia,
            )
            if mopt_mc_stop_multiplier is not None:
                log.info(
                    "MOpt PSO scheduling enabled (5 particles, window=200, "
                    "mc_stop_multiplier=%.2f)",
                    mopt_mc_stop_multiplier,
                )
            else:
                log.info("MOpt PSO scheduling enabled (5 particles, window=200)")
        self._use_cmaes = cmaes
        self._cmaes = None
        if cmaes:
            self._cmaes = CMAESScheduler(
                # Without an explicit rng, CMAESScheduler now falls back to
                # the shared get_default_rand_pool() singleton (deterministic,
                # no OS entropy -- see core/rand_pool.py), but that fallback
                # is still a *different* stream from the campaign's own
                # self._rng, so a crash found under CMA-ES scheduling would
                # replay identically only if --seed also happened to match
                # the fallback's fixed constant. Passing self._rng explicitly
                # keeps CMA-ES on the one campaign-seeded stream, same as
                # every other scheduler since the Hard Rule 16 migration
                # (8312b15).
                rng=self._rng,
                pop_size=cmaes_pop_size,
                generation_size=cmaes_generation_size,
                step_size=cmaes_step_size,
                elite_frac=cmaes_elite_frac,
            )
            log.info(
                "CMA-ES scheduling enabled (pop=%d, gen=%d, sigma=%.3f)",
                cmaes_pop_size,
                cmaes_generation_size,
                cmaes_step_size,
            )
        self._use_replicator = replicator
        self._seed_strategy = None
        # Operator scheduler that made the last select_op choice (None when
        # the random fallback or stall recovery chose). Set in select_op.
        self._op_selector: str | None = None
        self._seed_strategy_pool: list[str] = []
        self._seed_strategies_used: set[str] = set()
        self._use_boltzmann = boltzmann
        self._tang = None
        if tang:
            from fuzzer_tool.core.schedulers.seed_tang import TangRecommendationScheduler

            self._tang = TangRecommendationScheduler(
                self._rng, rank=tang_rank, refit_interval=tang_refit_interval, mode=tang_mode
            )
        self._kruskal_count = None
        if kruskal_count:
            from fuzzer_tool.core.schedulers.seed_kruskal_count import KruskalCountSeedStrategy

            self._kruskal_count = KruskalCountSeedStrategy(self._rng, self._profile)
        # Byte-content entropy seed arms. Both score the corpus the picker
        # hands them and keep no target state, so they cost nothing when the
        # Elo pool does not select them.
        self._entropy_kl = None
        if entropy_kl:
            from fuzzer_tool.core.schedulers.seed_entropy_kl import EntropyKLSeedStrategy

            self._entropy_kl = EntropyKLSeedStrategy(self._rng)
        self._entropy_zscore = None
        if entropy_zscore:
            from fuzzer_tool.core.schedulers.seed_entropy_zscore import (
                EntropyZScoreSeedStrategy,
            )

            self._entropy_zscore = EntropyZScoreSeedStrategy(
                self._rng, target_z=entropy_zscore_target
            )
        self._entropy_deviation = None
        if entropy_deviation:
            from fuzzer_tool.core.schedulers.seed_entropy_deviation import (
                EntropyDeviationSeedStrategy,
            )

            self._entropy_deviation = EntropyDeviationSeedStrategy(self._rng)
        # Entropic: pick seeds by the entropy of their mutants' rare edges.
        self._entropic_seed = None
        if entropic_seed:
            from fuzzer_tool.core.schedulers.seed_entropic import EntropicSeedStrategy

            self._entropic_seed = EntropicSeedStrategy(self._rng)
        # Good-Turing: pick seeds by the missing mass of their own mutants.
        self._good_turing_seed = None
        if good_turing_seed:
            from fuzzer_tool.core.schedulers.seed_good_turing import GoodTuringSeedStrategy

            self._good_turing_seed = GoodTuringSeedStrategy(
                self._rng,
                prior_strength=good_turing_prior,
                estimator=good_turing_estimator,
                horizon=good_turing_horizon,
            )
        # Leave-one-out pooled-entropy arm (entropy §5, first step)
        self._entropy_loo = None
        if entropy_loo:
            from fuzzer_tool.core.schedulers.seed_entropy_loo import EntropyLOOSeedStrategy

            self._entropy_loo = EntropyLOOSeedStrategy(self._rng)
        # Content-novelty arm: PCA density over seed content (handover C1)
        self._content_novelty = None
        if content_novelty_seed:
            from fuzzer_tool.core.schedulers.seed_content_novelty import (
                ContentNoveltySeedStrategy,
            )

            self._content_novelty = ContentNoveltySeedStrategy(self._rng)
        # Unlike the three siblings above, this one has to observe every
        # corpus admission to assign credit (see the module docstring), not
        # just the ones where it happens to be picked -- so it costs a small
        # O(1) update per admission even when the Elo pool never selects it.
        self._entropy_gradient = None
        if entropy_gradient:
            from fuzzer_tool.core.schedulers.seed_entropy_gradient import (
                EntropyGradientSeedStrategy,
            )

            self._entropy_gradient = EntropyGradientSeedStrategy(
                self._rng, decay=entropy_gradient_decay
            )
        # Matrix arms (seed_residual + op_credit) share one canonical edge space,
        # one refit cadence and one preflight gate: see core/edge_matrix.py and
        # docs/handover/handover_edge_id_axis_2026-09-18.md (P3-3, P3-4). Both are
        # off by default and gated on a paired benchmark, not on this wiring.
        self._matrix_substrate = None
        self._seed_residual = None
        if seed_residual or op_credit or shaped_reward:
            from fuzzer_tool.core.edge_matrix import MatrixSubstrate

            self._matrix_substrate = MatrixSubstrate(
                target=getattr(self, "target", None),
                use_coverage=getattr(self, "use_coverage", True),
                ptrace=getattr(self, "ptrace_cov", None) is not None
                or bool(getattr(self, "use_ptrace", False)),
            )
        if seed_residual:
            from fuzzer_tool.core.schedulers.seed_residual import ResidualSeedScheduler

            self._seed_residual = ResidualSeedScheduler(
                self._rng, self._matrix_substrate, outcome_fn=self._seed_residual_outcomes
            )
            log.info("seed_residual enabled")
        # Rarity per incidence class + near-miss bonus (core/edge_clusters.py).
        # Off by default; gated on a paired benchmark.
        self._cluster_jaccard = cluster_jaccard
        self._edge_clusters = None
        if edge_clusters:
            from fuzzer_tool.core.edge_clusters import EdgeClusters

            self._edge_clusters = EdgeClusters(jaccard=cluster_jaccard)
            self._edge_tracker.attach_clusters(self._edge_clusters)
        # Strata arms (docs/handover/handover_strata_schedulers_2026-09-19.md
        # §3.2-3.4): one EdgeLedger of confirmed ids folded into families,
        # shared by the seed arm and the op arm. Off by default; unmeasured.
        self._edge_ledger = None
        self._seed_strata = None
        self._strata_bytes: dict[str, bytes] = {}
        self._strata_live_len = -1
        if strata or op_strata:
            self._build_strata(strata)
        # Seed-arena canary: deliberately worst-in-class seed scheduler, the
        # _pick_seed_elo counterpart of op_canary (see
        # core/schedulers/seed_canary.py). Only meaningful alongside --elo,
        # which is what ranks it against the rest of the seed-strategy pool.
        self._use_seed_canary = seed_canary_scheduler
        self._seed_canary = None
        if seed_canary_scheduler:
            from fuzzer_tool.core.schedulers.seed_canary import SeedCanaryScheduler

            self._seed_canary = SeedCanaryScheduler()
            log.info("Seed-canary scheduling enabled (deliberately worst-in-class)")
        # Seed-arena round robin: deterministic cycling over the corpus, the
        # _pick_seed_elo counterpart of op_round_robin (see
        # core/schedulers/seed_round_robin.py). Unlike seed_canary it needs
        # no arbiter, so it is also reachable directly from pick_seed()'s
        # no-elo fallback chain -- the same standalone treatment round_robin
        # already gets on the operator side.
        self._use_seed_round_robin = seed_round_robin_scheduler
        self._seed_round_robin = None
        if seed_round_robin_scheduler:
            from fuzzer_tool.core.schedulers.seed_round_robin import SeedRoundRobinScheduler

            self._seed_round_robin = SeedRoundRobinScheduler()
            log.info("Seed round-robin scheduling enabled")
        self._use_seed_uniform = seed_uniform_scheduler
        self._seed_uniform = None
        if seed_uniform_scheduler:
            from fuzzer_tool.core.schedulers.seed_uniform import SeedUniformScheduler

            self._seed_uniform = SeedUniformScheduler(rng=self._rng)
            log.info("Seed-uniform scheduling enabled")
        # Seed-arena byte diversity: cycles picks across byte-similarity
        # clusters (core/schedulers/seed_diverse.py); no arbiter needed.
        self._use_seed_diverse = seed_diverse_scheduler
        self._seed_diverse = None
        if seed_diverse_scheduler:
            from fuzzer_tool.core.schedulers.seed_diverse import SeedDiverseScheduler

            self._seed_diverse = SeedDiverseScheduler(rng=self._rng)
            log.info("Seed-diverse scheduling enabled")
        # Seed-arena deficit round robin (see core/schedulers/seed_drr.py).
        self._use_seed_drr = seed_drr_scheduler
        self._seed_drr = None
        if seed_drr_scheduler:
            from fuzzer_tool.core.schedulers.seed_drr import SeedDRRScheduler

            self._seed_drr = SeedDRRScheduler()
            log.info("Seed deficit-round-robin scheduling enabled")
        # Live subset fed by the outcome record site (_record_seed_floor_arms).
        self._seed_floor_arms = tuple(
            arm for arm in (self._seed_canary, self._seed_round_robin, self._seed_drr) if arm
        )
        # OS / network seed arms. _seed_os_arms is the live subset the
        # outcome record site feeds (_record_seed_os_arms).
        self._seed_mlfq = SeedMLFQScheduler() if seed_mlfq_scheduler else None
        self._seed_stride = (
            SeedStrideScheduler(cost_aware=bool(seed_stride_cost))
            if seed_stride_scheduler
            else None
        )
        self._seed_eevdf = SeedEEVDFScheduler() if seed_eevdf_scheduler else None
        self._seed_bfq = SeedBFQScheduler() if seed_bfq_scheduler else None
        self._seed_sfq = SeedSFQScheduler(rng=self._rng) if seed_sfq_scheduler else None
        self._seed_codel = SeedCoDelScheduler() if seed_codel_scheduler else None
        self._seed_aimd = SeedAIMDScheduler() if seed_aimd_scheduler else None
        self._seed_p2c = SeedP2CScheduler(rng=self._rng) if seed_p2c_scheduler else None
        self._seed_newest = (
            SeedNewestScheduler(rng=self._rng, p_newest=seed_newest_p)
            if seed_newest_scheduler
            else None
        )
        self._seed_consolidated = (
            SeedConsolidatedScheduler(rng=self._rng) if seed_consolidated_scheduler else None
        )
        self._seed_dpp = SeedDPPScheduler(rng=self._rng) if seed_dpp_scheduler else None
        self._seed_gram = (
            SeedGramScheduler(rng=self._rng, mode=seed_gram_mode) if seed_gram_scheduler else None
        )
        self._seed_lottery = (
            SeedLotteryScheduler(
                rng=self._rng,
                currency=seed_lottery_currency,
                transfer=seed_lottery_transfer,
            )
            if seed_lottery_scheduler
            else None
        )
        if fess_inherit is Switch.ON and not seed_fess_scheduler:
            log.warning("--fess-inherit has no effect without --seed-fess-scheduler")
            fess_inherit = Switch.OFF
        # Read by SeedPicker._fess_cells (parent-cell projection).
        self._fess_inherit = fess_inherit
        if fess_cell_novelty is Switch.ON and not seed_fess_scheduler:
            log.warning("--fess-cell-novelty has no effect without --seed-fess-scheduler")
            fess_cell_novelty = Switch.OFF
        self._seed_fess = (
            SeedFessScheduler(
                rng=self._rng,
                jump=fess_inherit,
                mode=seed_fess_mode,
                novelty=fess_cell_novelty,
                seed_edges=self._fess_seed_edges,
            )
            if seed_fess_scheduler
            else None
        )
        # Bound once (ifs up): FuzzRound._credit_seed feeds exec edges here.
        self._fess_observe = self._fess_note_edges if fess_cell_novelty is Switch.ON else None
        self._plateau = PlateauGroups() if plateau_groups else None
        self._frontier_oracle = None
        self._seed_frontier = None
        if frontier_bin:
            self._build_frontier(frontier_bin, frontier_p)
        self._seed_os_arms = tuple(
            arm
            for arm in (
                self._seed_consolidated,
                self._seed_mlfq,
                self._seed_stride,
                self._seed_eevdf,
                self._seed_bfq,
                self._seed_sfq,
                self._seed_codel,
                self._seed_aimd,
                self._seed_p2c,
                self._seed_newest,
                self._seed_frontier,
                self._seed_dpp,
                self._seed_gram,
                self._seed_lottery,
                self._seed_fess,
            )
            if arm is not None
        )
        # (parent, corpus list, slot, seed there): one membership test per pick.
        self._parent_memo: tuple[bytes, list[bytes], int, bytes] | None = None
        if self._seed_os_arms:
            log.info("OS/network seed arms enabled: %d", len(self._seed_os_arms))
        # LST override: no seed waits more than lst_revisit seconds between
        # picks (SeedPicker._pick_lst_seed); last_picked is stamped in _pick_seed.
        self._lst_revisit = max(0.0, float(lst_revisit))
        self._lst_next_check = 0.0
        # Position selection (core/schedulers/pos_*.py): burn-front proposer
        # and the Elo arena that arbitrates it against the other proposers.
        self._burn_front = None
        # The arena always fields burn-front: it is the one proposer that
        # exists only as a position scheduler, and the arena is where its
        # rating against uniform gets measured.
        if burn_front or position_arena:
            from fuzzer_tool.core.schedulers.pos_burn_front import BurnFrontPositionScheduler

            self._burn_front = BurnFrontPositionScheduler(self._rng)
            log.info("Burn-front position scheduling enabled")
        # Position-arena canary: deliberately worst-in-class position
        # proposer, the position-selection counterpart of op_canary/
        # seed_canary (see core/schedulers/pos_canary.py). The arena always
        # fields it too, same as burn_front, since it exists only to be
        # measured against the rest of the pos_ pool.
        self._pos_canary = None
        if pos_canary or position_arena:
            from fuzzer_tool.core.schedulers.pos_canary import PositionCanaryScheduler

            self._pos_canary = PositionCanaryScheduler()
            log.info("Position-canary scheduling enabled (deliberately worst-in-class)")
        # Position-arena round robin: deterministic cycling over a seed's
        # offset bins, the position-selection counterpart of op_round_robin/
        # seed_round_robin (see core/schedulers/pos_round_robin.py). Unlike
        # pos_canary it needs no arbiter, so it is also reachable directly
        # from select_position's non-arena candidate list alongside
        # burn-front.
        self._pos_round_robin = None
        if pos_round_robin or position_arena:
            from fuzzer_tool.core.schedulers.pos_round_robin import (
                PositionRoundRobinScheduler,
            )

            self._pos_round_robin = PositionRoundRobinScheduler()
            log.info("Position round-robin scheduling enabled")
        # Position-arena fibonacci: golden-ratio sweep with no per-seed
        # state (see core/schedulers/pos_fibonacci.py). Like round-robin it
        # is also a non-arena select_position candidate.
        self._pos_fibonacci = None
        if pos_fibonacci or position_arena:
            from fuzzer_tool.core.schedulers.pos_fibonacci import (
                PositionFibonacciScheduler,
            )

            self._pos_fibonacci = PositionFibonacciScheduler()
            log.info("Position fibonacci scheduling enabled")
        # Position-arena KL-D-UCB: discounted KL-UCB bandit over a seed's
        # offset bins, the position-selection counterpart of --kl-ducb
        # (see core/schedulers/pos_kl_ducb.py). Like burn_front it is a
        # real learning proposer meant to be measured, so --position-arena
        # always fields it too.
        self._pos_kl_ducb = None
        if pos_kl_ducb or position_arena:
            from fuzzer_tool.core.schedulers.pos_kl_ducb import PositionKLDUCBScheduler

            self._pos_kl_ducb = PositionKLDUCBScheduler(self._rng)
            log.info("Position KL-D-UCB scheduling enabled")
        # Position-arena fractal: adaptive-resolution tree, refines only
        # where gain heat justifies it (see core/schedulers/pos_fractal.py).
        self._pos_fractal = None
        if pos_fractal or position_arena:
            from fuzzer_tool.core.schedulers.pos_fractal import PositionFractalScheduler

            self._pos_fractal = PositionFractalScheduler(self._rng)
            log.info("Position fractal scheduling enabled")
        # Position-arena cmplog: redqueen offsets + Weizz-flagged spans as
        # targets for any operator (see core/schedulers/pos_cmplog.py).
        # Tracker-style: the arena gates it on cmplog being live.
        self._pos_cmplog = None
        if pos_cmplog or position_arena:
            from fuzzer_tool.core.schedulers.pos_cmplog import PositionCmplogScheduler

            self._pos_cmplog = PositionCmplogScheduler(
                self._rng,
                meta_of=lambda d: self.seed_meta.get(d),
                smap_of=self._operators._weizz_structure_map,
            )
            log.info("Position cmplog scheduling enabled")
            if pos_cmplog and not cmplog:
                log.warning(
                    "--pos-cmplog needs cmplog, which is off: the arm stays out of the pool"
                )
        # Position-arena hotspot: offsets ranked by how many unsolved CondStmts
        # they block (soksolv hotspot table). Opt-in only (unmeasured); gated
        # on cmplog like the cmplog arm, reads condstmt_solve's CondStmt cache.
        self._pos_hotspot = None
        if pos_hotspot:
            from fuzzer_tool.core.schedulers.pos_hotspot import PositionHotspotScheduler

            self._pos_hotspot = PositionHotspotScheduler(
                self._rng, conds_of=self._operators._get_cond_stmts
            )
            log.info("Position hotspot scheduling enabled")
        # Position-arena mutable: user-declared byte ranges (hodor bin_fields).
        # Needs a spec, so --position-arena never implies it.
        self._pos_mutable = None
        if pos_mutable:
            from fuzzer_tool.core.field_spec import parse_regions
            from fuzzer_tool.core.schedulers.pos_mutable import PositionMutableScheduler

            self._pos_mutable = PositionMutableScheduler(self._rng, parse_regions(pos_mutable))
            log.info("Position mutable scheduling enabled")
            if not position_arena:
                log.warning("--pos-mutable has no effect without --position-arena")
        # Position-arena lineage: the mutation sites that produced a seed, as
        # its own landing prior (see core/schedulers/pos_lineage.py).
        # Tracker-style: the arena gates it on --lineage, the only mode that
        # records ``parent_sites``.
        self._pos_lineage = None
        if pos_lineage or position_arena:
            from fuzzer_tool.core.schedulers.pos_lineage import PositionLineageScheduler

            self._pos_lineage = PositionLineageScheduler(
                self._rng,
                meta_of=lambda d: self.seed_meta.get(d),
                delocalised=_DELOCALISED_OPS,
            )
            log.info("Position lineage scheduling enabled")
            if pos_lineage and not lineage:
                log.warning(
                    "--pos-lineage needs --lineage, which is off: the arm stays out of the pool"
                )
        # Position-arena context: byte-context rates pooled across seeds
        # (see core/schedulers/pos_context.py). Off-policy extra, persisted.
        self._pos_context = None
        if pos_context or position_arena:
            from fuzzer_tool.core.schedulers.pos_context import PositionContextScheduler

            self._pos_context = PositionContextScheduler(self._rng)
            log.info("Position context scheduling enabled")
        # Position-arena Levy flight: one anchor per seed (its last gain),
        # heavy-tailed jumps around it (see core/schedulers/pos_levy.py).
        # Off-policy extra, persisted.
        self._pos_levy = None
        if pos_levy or position_arena:
            from fuzzer_tool.core.schedulers.pos_levy import PositionLevyScheduler

            self._pos_levy = PositionLevyScheduler(self._rng)
            log.info("Position levy scheduling enabled")
        # Position-arena boundary: content-only field-boundary prior, no
        # feedback and no persisted state (see core/schedulers/pos_boundary.py).
        self._pos_boundary = None
        if pos_boundary or position_arena:
            from fuzzer_tool.core.schedulers.pos_boundary import PositionBoundaryScheduler

            self._pos_boundary = PositionBoundaryScheduler(self._rng)
            log.info("Position boundary scheduling enabled")
        # Position-arena Good-Turing: per-offset-bin discovery probability over
        # edge identity (see core/schedulers/pos_good_turing.py). Off-policy
        # extra, fed every execution by FuzzRound; prior shared with
        # --good-turing-prior. Not persisted.
        self._pos_good_turing = None
        if pos_good_turing or position_arena:
            from fuzzer_tool.core.schedulers.pos_good_turing import (
                PositionGoodTuringScheduler,
            )

            self._pos_good_turing = PositionGoodTuringScheduler(
                self._rng, prior_strength=good_turing_prior
            )
            log.info("Position Good-Turing scheduling enabled")
        # Position-arena saliency: NEUZZ-style learned byte importance. Opt-in only
        # (unmeasured, fit cost): neither position_arena nor --hail-mary builds it.
        # Trains on the corpus + EdgeTracker.seed_edges. Off-policy extra, not persisted.
        self._pos_saliency = None
        self._saliency_trust: tuple[bool, str | None] = (True, None)
        if pos_saliency:
            from fuzzer_tool.core.schedulers.pos_saliency import (
                PositionSaliencyScheduler,
                gt_rarity_selector,
            )

            if saliency_targets not in ("gt", "support"):
                raise ValueError(
                    f"saliency_targets must be 'gt' or 'support', got {saliency_targets!r}"
                )
            from fuzzer_tool.core.scheduler_substrate import coverage_trust

            self._saliency_trust = coverage_trust(
                getattr(self, "target", None),
                use_coverage=getattr(self, "use_coverage", True),
                ptrace=getattr(self, "ptrace_cov", None) is not None
                or bool(getattr(self, "use_ptrace", False)),
            )
            self._pos_saliency = PositionSaliencyScheduler(
                self._rng,
                self._saliency_samples,
                target_selector=gt_rarity_selector if saliency_targets == "gt" else None,
                exec_count_fn=lambda: self.exec_count,
                trust_fn=self._saliency_trusted,
            )
            log.info("Position saliency scheduling enabled")
        # Position-arena harmonic: Fourier-series density over record phase,
        # fitted to gain offsets (see core/schedulers/pos_harmonic.py). Opt-in
        # only: position_arena does not build it (--hail-mary sets the flag). Off-policy
        # extra, persisted.
        self._pos_harmonic = None
        if pos_harmonic:
            from fuzzer_tool.core.schedulers.pos_harmonic import PositionHarmonicScheduler

            self._pos_harmonic = PositionHarmonicScheduler(self._rng)
            log.info("Position harmonic scheduling enabled")
        # Position-arena Kadane: offsets inside the maximum-excess-gain run of
        # bins. Opt-in only (unmeasured): neither position_arena nor --hail-mary
        # builds it. Needs no probe, only the rng. Off-policy extra, not persisted.
        self._pos_kadane = None
        if pos_kadane:
            from fuzzer_tool.core.schedulers.pos_kadane import PositionKadaneScheduler

            self._pos_kadane = PositionKadaneScheduler(self._rng)
            log.info("Position kadane scheduling enabled")
        # Position-arena e-means: offsets from an EMA-trained 1-D codebook of the
        # gain offsets (arXiv:2611.09501). Opt-in only (unmeasured): neither
        # position_arena nor --hail-mary builds it. Needs only the rng. Off-policy
        # extra, not persisted.
        self._pos_emeans = None
        if pos_emeans:
            from fuzzer_tool.core.schedulers.pos_emeans import PositionEMeansScheduler

            self._pos_emeans = PositionEMeansScheduler(self._rng, unused_threshold=pos_emeans_tau)
            log.info("Position emeans scheduling enabled")
        # Position-arena LearnAFL arm (core/schedulers/pos_learn.py): path mask
        # from kept-path rounds. Opt-in only (unmeasured). Off-policy extra,
        # not persisted; frozen runs feed the auto-dictionary.
        self._pos_learn = None
        if pos_learn:
            from fuzzer_tool.core.schedulers.pos_learn import PositionLearnScheduler

            self._pos_learn = PositionLearnScheduler(
                self._rng, moved=self._path_moved, emit_tokens=self._operators._add_auto_tokens
            )
            log.info("Position learn scheduling enabled")
        # Position-arena consolidated: the learning arms' features in one
        # proposer (see core/schedulers/pos_consolidated.py). Off-policy
        # extra, persisted.
        self._pos_consolidated = None
        if pos_consolidated or position_arena:
            from fuzzer_tool.core.schedulers.pos_consolidated import (
                PositionConsolidatedScheduler,
            )

            self._pos_consolidated = PositionConsolidatedScheduler(self._rng)
            log.info("Position consolidated scheduling enabled")
        try:
            self._pca_rotation = Rotation(pos_pca_rotation)
        except ValueError:
            raise ValueError(
                f"pos_pca_rotation must be one of {[r.value for r in Rotation]}, "
                f"got {pos_pca_rotation!r}"
            ) from None
        flags = {
            "effector": pos_effector,
            "token": pos_token,
            "chunk": pos_chunk,
            "changed": pos_changed,
            "rare_mask": pos_rare_mask,
            "centroid": pos_centroid,
            "finch": pos_finch,
            "pca": pos_pca,
            "cpa": pos_cpa,
        }
        # Unmeasured arms are built by their own flag only, never by the arena.
        opt_in_only = frozenset({"pca", "cpa"})
        self._build_new_pos_arms(
            frozenset(
                n for n, on in flags.items() if on or (position_arena and n not in opt_in_only)
            ),
            asked=frozenset(n for n, on in flags.items() if on),
        )
        self._use_position_arena = position_arena
        self._position_arena = None
        if pos_arena_arms is not None and not position_arena:
            log.warning("--pos-arena-arms has no effect without --position-arena")
        # --pos-cpa: only the arena reads the map; without it skip the per-exec sums.
        if pos_cpa and not position_arena:
            log.warning("--pos-cpa has no effect without --position-arena")
            self._byte_cpa = self._pos_cpa = None
        if position_arena:
            # The ctor parameter, not self._use_elo: that attribute is only
            # assigned ~500 lines further down, so reading it here raised
            # AttributeError and --position-arena could never construct.
            if not elo:
                log.warning("--position-arena has no effect without --elo")
            self._position_arena = PositionArena(
                self,
                region_fn=self._operators._region_weighted_position,
                burn_front=self._burn_front,
                kl_ducb=self._pos_kl_ducb,
                canary=self._pos_canary,
                round_robin=self._pos_round_robin,
                fibonacci=self._pos_fibonacci,
                fractal=self._pos_fractal,
                context=self._pos_context,
                levy=self._pos_levy,
                boundary=self._pos_boundary,
                effector=self._pos_effector,
                token=self._pos_token,
                chunk=self._pos_chunk,
                changed=self._pos_changed,
                rare_mask=self._pos_rare_mask,
                centroid=self._pos_centroid,
                consolidated=self._pos_consolidated,
                good_turing=self._pos_good_turing,
                saliency=self._pos_saliency,
                harmonic=self._pos_harmonic,
                kadane=self._pos_kadane,
                emeans=self._pos_emeans,
                learn=self._pos_learn,
                finch=self._pos_finch,
                pca=self._pos_pca,
                cpa=self._pos_cpa,
                cmplog=self._pos_cmplog,
                hotspot=self._pos_hotspot,
                mutable=self._pos_mutable,
                lineage=self._pos_lineage,
                arms=pos_arena_arms,
            )
            log.info("Position arena enabled (Elo over pos_ strategies)")
            if self._position_arena.enabled_arms is not None:
                log.info(
                    "Position arena restricted to: %s",
                    ", ".join(sorted(self._position_arena.enabled_arms)),
                )
        # Target arena: needs >1 target and Elo (the ctor flag; see above).
        self._target_arena = None
        if target_arena and not (multi_targets and elo):
            log.warning("--target-arena needs --elo and more than one target; ignored")
        elif target_arena:
            self._target_arena = TargetArena(self, clock=self._clock.monotonic)
            log.info("Target arena enabled (Elo over tgt_ strategies)")
        self._use_ecofuzz = ecofuzz
        self._ecofuzz_mc_penalty_multiplier = ecofuzz_mc_penalty_multiplier
        self._metropolis = metropolis
        # --crash-explore (AFL -C): keep only crashes on new crash paths.
        self._crash_explorer = CrashExplorer() if crash_explore else None
        # --novel-crash-reward: only crashes that would be saved pay operators.
        self._crash_reward = CrashReward.NOVEL if novel_crash_reward else CrashReward.ANY
        self._pending_crash_sym = None  # shim record held between novelty check and save
        # --uninit-probe: re-run admitted inputs under two heap fills.
        self._uninit_probe = self._build_uninit_probe() if uninit_probe else None
        # --i2s-fixpoint: iterate Redqueen on admitted inputs to self-consistency.
        self._i2s_fixpoint = (
            I2SFixpoint(self._i2s_probe, i2s_fixpoint_iters) if i2s_fixpoint else None
        )
        # --impossible-prune: per-seed sieve of dead redqueen patches, keyed
        # to this build so a rebuilt target never reuses old eliminations.
        self._impossible = None
        if impossible_prune:
            self._impossible = CandidateSieve(_build_identity(target))
            if self.resume:
                self._impossible.load_state_dict(self._state_store.get("impossible", {}))
        # --advisors: zero-cost proposals per stage, drained by mutate().
        self._advisors = AdvisorStage(default_advisors()) if advisors else None
        # --affine-mod: solve (a*x + b) % m == t compares on admitted inputs;
        # --derived-cmp adds GF(2), additive and byte-map operand maps.
        families = Families.DERIVED if derived_cmp else Families.MODULAR
        self._affine_mod = (
            AffineMod(self._i2s_probe, affine_mod_execs, families)
            if affine_mod or derived_cmp
            else None
        )
        # --fox-newton: per-site operand records for the zero-exec secant op.
        self._secant_log = SecantLog() if fox_newton else None
        self._op_dispatch = self._build_dispatch()
        self._replicator = None
        if replicator:
            self._replicator = ReplicatorScheduler(
                window_size=200,
                learning_rate=0.1,
                rng=self._rng,
                marginal_cost_stop_multiplier=replicator_mc_stop_multiplier,
            )
            if replicator_mc_stop_multiplier is not None:
                log.info(
                    "Replicator dynamics scheduling enabled (window=200, eta=0.1, "
                    "mc_stop_multiplier=%.2f)",
                    replicator_mc_stop_multiplier,
                )
            else:
                log.info("Replicator dynamics scheduling enabled (window=200, eta=0.1)")
        # EXP3 adversarial bandit
        self._use_exp3 = exp3
        self._exp3 = None
        if exp3:
            self._exp3 = Exp3Scheduler(gamma=exp3_gamma, rng=self._rng)
            log.info("EXP3 adversarial bandit enabled (gamma=%.2f)", exp3_gamma)
        # EXP4 expert-advice bandit over operator categories
        self._use_exp4 = exp4
        self._exp4 = None
        if exp4:
            self._exp4 = Exp4Scheduler(gamma=exp4_gamma, rng=self._rng)
            log.info("EXP4 expert-advice bandit enabled (gamma=%.2f)", exp4_gamma)
        # SLOPT (core/slopt.py): one operator per round, applied 2**t times,
        # t learned per (seed-size group, operator).
        self._use_slopt = slopt
        self._slopt = SloptBatchBandit(rng=self._rng) if slopt else None
        # (op, seed_len, exponent) drawn this round; None when no arm was
        # pulled (deterministic stage, SLOPT off).
        self._last_slopt_arm = None
        # 1/5 success rule (core/one_fifth.py): scales the round's mutation
        # count by its new-coverage rate. No-op under SLOPT, which ignores -M.
        self._one_fifth = OneFifthRule(target=one_fifth_target) if one_fifth else None
        # Epsilon-greedy with annealing
        self._use_eps_greedy = eps_greedy
        self._eps_greedy = None
        if eps_greedy:
            self._eps_greedy = EpsilonGreedyScheduler(
                epsilon_0=eps_greedy_epsilon0, decay=eps_greedy_decay, rng=self._rng
            )
            log.info(
                "Epsilon-greedy enabled (epsilon0=%.2f, decay=%.4f)",
                eps_greedy_epsilon0,
                eps_greedy_decay,
            )
        # Softmax and TopK schedulers
        self._use_softmax = softmax
        self._use_topk = use_topk
        self._softmax = None
        self._topk = None
        if softmax:
            self._softmax = SoftmaxScheduler(tau=softmax_tau, rng=self._rng)
            log.info(
                "Softmax scheduler enabled (tau=%.2f)",
                softmax_tau,
            )
        if use_topk:
            self._topk = TopKScheduler(k=topk_k, rng=self._rng)
            log.info("TopK scheduler enabled (k=%d)", topk_k)
        # Hierarchical bandit
        self._use_hierarchical = hierarchical_bandit
        self._hierarchical = None
        if hierarchical_bandit:
            self._hierarchical = HierarchicalBanditScheduler(rng=self._rng)
            log.info(
                "Hierarchical bandit enabled (%d categories)",
                len(HierarchicalBanditScheduler.CATEGORIES),
            )
        # GP-UCB bandit
        self._use_gp_ucb = gp_ucb
        self._gp_ucb = None
        if gp_ucb:
            self._gp_ucb = GPUCBScheduler(length_scale=gp_length_scale, beta=gp_beta)
            log.info("GP-UCB enabled (l=%.2f, beta=%.2f)", gp_length_scale, gp_beta)

        # BO-GP-UCB bandit (Expected Improvement version)
        self._use_bo_gp_ucb = bo_gp_ucb
        self._bo_gp_ucb = None
        if bo_gp_ucb:
            self._bo_gp_ucb = BOGPUCBScheduler(
                length_scale=bo_gp_length_scale,
                noise=bo_gp_noise,
                rng=self._rng,
            )
            log.info("BO-GP-UCB enabled (l=%.2f, noise=%.4f)", bo_gp_length_scale, bo_gp_noise)

        # Recency-weighted UCB pair (Garivier & Moulines). Both take the
        # shared RandPool per Hard Rule 16 so --seed reproduces the campaign.
        self._use_ducb = ducb
        self._ducb = None
        # None (default): horizon sized from the candidate count (per_arm x K).
        if ducb and ducb_gamma is None:
            self._ducb = DUCBScheduler(per_arm=DUCB_PER_ARM, rng=self._rng)
            log.info("D-UCB enabled (memory %.0f pulls x candidates)", DUCB_PER_ARM)
        elif ducb:
            self._ducb = DUCBScheduler(gamma=ducb_gamma, rng=self._rng)
            log.info("D-UCB enabled (gamma=%.5f)", ducb_gamma)

        self._use_swucb = swucb
        self._swucb = None
        if swucb and swucb_window is None:
            self._swucb = SWUCBScheduler(per_arm=SWUCB_PER_ARM, rng=self._rng)
            log.info("SW-UCB enabled (window %.0f pulls x candidates)", SWUCB_PER_ARM)
        elif swucb:
            self._swucb = SWUCBScheduler(window=swucb_window, rng=self._rng)
            log.info("SW-UCB enabled (window=%d)", swucb_window)

        # KL-UCB variants: same structure as D-UCB/SW-UCB but with
        # the Bernoulli KL upper bound as the confidence width,
        # unconditionally.
        self._use_kl_ducb = kl_ducb
        self._kl_ducb = None
        if kl_ducb:
            self._kl_ducb = KL_DUCBScheduler(gamma=kl_ducb_gamma, rng=self._rng)
            log.info("KL-D-UCB enabled (gamma=%.5f)", kl_ducb_gamma)

        self._use_kl_swucb = kl_swucb
        self._kl_swucb = None
        if kl_swucb:
            self._kl_swucb = KL_SWUCBScheduler(window=kl_swucb_window, rng=self._rng)
            log.info("KL-SW-UCB enabled (window=%d)", kl_swucb_window)

        # Combinatorial UCB: the only scheduler here that models the round's
        # operator stack as one superarm rather than N independent pulls.
        self._use_cucb = cucb
        self._cucb = None
        if cucb:
            self._cucb = CUCBScheduler(gamma=cucb_gamma, rng=self._rng)
            log.info("CUCB enabled (gamma=%.5f)", cucb_gamma)

        # CUSUM-UCB (Liu, Lee & Shroff 2018): change-point detection instead
        # of D-UCB/SW-UCB's continuous forgetting -- see op_cusum_ucb.py for why
        # both approaches earn a place here.
        self._use_cusum_ucb = cusum_ucb
        self._cusum_ucb = None
        if cusum_ucb:
            self._cusum_ucb = CUSUM_UCBScheduler(
                m=cusum_ucb_m,
                epsilon=cusum_ucb_epsilon,
                h=cusum_ucb_h,
                xi=cusum_ucb_xi,
                rng=self._rng,
            )
            log.info(
                "CUSUM-UCB enabled (m=%d, epsilon=%.3f, h=%.2f, xi=%.2f)",
                cusum_ucb_m,
                cusum_ucb_epsilon,
                cusum_ucb_h,
                cusum_ucb_xi,
            )

        # Uncertainty-principle trio: estimator memory trades noise against
        # lag. ducb_auto solves the memory, ms_ucb reads each arm at its own
        # resolution, scale_ucb learns the mutation scale before the operator.
        self._use_ducb_auto = ducb_auto
        self._ducb_auto = AutoDUCBScheduler(rng=self._rng) if ducb_auto else None
        self._use_ms_ucb = ms_ucb
        self._ms_ucb = MultiScaleUCBScheduler(rng=self._rng) if ms_ucb else None
        self._use_scale_ucb = scale_ucb
        self._scale_ucb = ScaleUCBScheduler(rng=self._rng) if scale_ucb else None

        # FEWA (Seznec et al. 2019): windowed elimination for arms whose own
        # yield rots with their own pull count, instead of an environment-wide
        # shift -- see op_fewa.py for how this differs from D-UCB/CUSUM-UCB.
        self._use_fewa = fewa
        self._fewa = None
        if fewa:
            self._fewa = FEWAScheduler(
                alpha=fewa_alpha,
                max_window=fewa_max_window,
                rng=self._rng,
            )
            log.info(
                "FEWA enabled (alpha=%.3f, max_window=%d)",
                fewa_alpha,
                fewa_max_window,
            )

        # Follow Perturbed Leader: perturb-and-select bandit with decaying
        # perturbation schedule for stochastic bandit convergence.
        self._use_fpl = fpl
        self._fpl = None
        if fpl:
            self._fpl = FPLScheduler(epsilon=fpl_epsilon, rng=self._rng)
            log.info("FPL enabled (epsilon=%.2f)", fpl_epsilon)

        # Gradient / softmax bandit (Boltzmann exploration). Preference
        # weights updated by the classic REINFORCE-style rule with optional
        # baseline and temperature annealing. Off by default and Elo-only
        # (see core/schedulers/op_gradient.py's module docstring): it is a
        # legitimate stationary control arm but has no non-stationary
        # forgetting mechanism, and the tuning that keeps it converging
        # reliably even in the stationary case (alpha, floor) was found by
        # testing, not derived -- same discipline as op_katz/op_tang below.
        self._use_gradient = gradient
        self._gradient = None
        if gradient:
            self._gradient = GradientBanditScheduler(
                alpha=gradient_alpha,
                temperature=gradient_temperature,
                temp_decay=gradient_temp_decay,
                min_temperature=gradient_min_temperature,
                floor=gradient_floor,
                rng=self._rng,
            )
            log.info(
                "Gradient bandit enabled (alpha=%.3f, temp=%.2f, decay=%.4f, floor=%.3f)",
                gradient_alpha,
                gradient_temperature,
                gradient_temp_decay,
                gradient_floor,
            )

        # Reactive gradient bandit: gradient's preference rule plus
        # success-clocked decay (forgetting) and a reward spike guard. Off by
        # default and Elo-only, like gradient. See core/schedulers/op_reactive.py.
        self._use_reactive = reactive
        self._reactive = None
        if reactive:
            self._reactive = ReactiveGradientScheduler(
                forget=reactive_forget,
                spike=reactive_spike,
                rng=self._rng,
            )
            log.info(
                "Reactive gradient bandit enabled (forget=%.4f, spike=%.1f)",
                reactive_forget,
                reactive_spike,
            )

        # Corral: log-barrier OMD over the operator arms with
        # importance-weighted losses. Off by default and Elo-only, for a
        # measured reason rather than by analogy -- see
        # core/schedulers/op_corral.py. On the stationary convergence harness it
        # is solid (best-arm tail share min 0.924 over 40 seeds, regret slope
        # max 0.563), but on DecayingBest its recovery is seed-fragile
        # (best_late share min 0.006, median 0.777 over 12 seeds): the
        # doubling trick raises a starved arm's learning rate without getting
        # it drawn again. That is the same profile that moved gradient back
        # out of the fallback chain, so it must not become a campaign's
        # silent selector without --elo.
        self._use_corral = corral
        self._corral = None
        if corral:
            self._corral = CorralScheduler(eta=corral_eta, rng=self._rng)
            log.info("Corral (log-barrier OMD) enabled (eta=%.2f)", corral_eta)

        # Tsallis-INF, Kalman-TS, IDS: non-UCB arms, Elo-only like corral
        # until measured on real targets (see their module docstrings).
        # Tsallis-INF is importance-weighted, so it is recorded on-policy.
        self._use_tsallis = tsallis
        self._tsallis = None
        if tsallis:
            self._tsallis = TsallisINFScheduler(eta=tsallis_eta, rng=self._rng)
            log.info("Tsallis-INF enabled (eta=%.2f)", tsallis_eta)
        self._use_kalman_ts = kalman_ts
        self._kalman_ts = None
        if kalman_ts:
            self._kalman_ts = KalmanTSScheduler(q0=kalman_ts_q0, rng=self._rng)
            log.info("Kalman-TS enabled (q0=%.1e)", kalman_ts_q0)
        # Gamma-Poisson: Kalman-TS's rare-yield counterpart, off-policy safe.
        self._use_gamma_poisson = gamma_poisson
        self._gamma_poisson = None
        if gamma_poisson:
            self._gamma_poisson = GammaPoissonScheduler(
                discount=gamma_poisson_discount, rng=self._rng
            )
            log.info("Gamma-Poisson enabled (discount=%.6f)", gamma_poisson_discount)
        self._use_ids = ids
        self._ids = None
        if ids:
            self._ids = IDSScheduler(samples=ids_samples, rng=self._rng)
            log.info("IDS enabled (samples=%d)", ids_samples)
        # PHE: perturbed-history exploration, Elo-only for the same reason.
        self._use_phe = phe
        self._phe = None
        if phe:
            self._phe = PHEScheduler(a=phe_a, rng=self._rng)
            log.info("PHE enabled (a=%.2f)", phe_a)
        # EXP3-IX, regret matching+, L_R-I automaton, ant colony: Elo-only for
        # the same reason; the first three are on-policy (see fuzz_round).
        self._use_exp3_ix = exp3_ix
        self._exp3_ix = None
        if exp3_ix:
            self._exp3_ix = EXP3IXScheduler(eta_scale=exp3_ix_eta_scale, rng=self._rng)
            log.info("EXP3-IX enabled (eta_scale=%.2f)", exp3_ix_eta_scale)
        self._use_regret_matching = regret_matching
        self._regret_matching = None
        if regret_matching:
            self._regret_matching = RegretMatchingScheduler(mix=regret_matching_mix, rng=self._rng)
            log.info("Regret matching+ enabled (mix=%.2f)", regret_matching_mix)
        self._use_automaton = automaton
        self._automaton = None
        if automaton:
            self._automaton = LearningAutomatonScheduler(rate=automaton_rate, rng=self._rng)
            log.info("L_R-I automaton enabled (rate=%.3f)", automaton_rate)
        self._use_ant_colony = ant_colony
        self._ant_colony = None
        if ant_colony:
            self._ant_colony = AntColonyScheduler(rho=ant_colony_rho, rng=self._rng)
            log.info("Ant colony enabled (rho=%.3f)", ant_colony_rho)

        # Whittle index (restless-bandit index policy). Off by default and
        # Elo-only (see core/schedulers/op_whittle.py's module docstring): the
        # passive_decay restless-drift assumption is an unmeasured guess
        # pending measurement via the ablation CSV's operator column
        # (docs/handover/handover_non_ucb_schedulers_2026-09-13.md §6), and
        # this has not been run against the convergence harness yet --
        # same discipline as op_katz/op_tang/gradient above.
        self._use_whittle = whittle
        self._whittle = None
        if whittle:
            self._whittle = WhittleIndexScheduler(
                n_states=whittle_n_states,
                gamma=whittle_gamma,
                passive_decay=whittle_passive_decay,
                floor=whittle_floor,
                recompute_batch=whittle_recompute_batch,
                rng=self._rng,
            )
            log.info(
                "Whittle index scheduler enabled (n_states=%d, gamma=%.2f, "
                "passive_decay=%.3f, floor=%.3f, recompute_batch=%d)",
                whittle_n_states,
                whittle_gamma,
                whittle_passive_decay,
                whittle_floor,
                whittle_recompute_batch,
            )

        # Successive elimination / racing: prune arms whose UCB falls
        # below the best LCB. Deterministic given the observation stream.
        self._use_successive_elim = successive_elim
        self._successive_elim = None
        if successive_elim:
            self._successive_elim = SuccessiveEliminationScheduler(
                delta=successive_elim_delta,
                min_pulls=successive_elim_min_pulls,
                reopen_interval=successive_elim_reopen,
                rng=self._rng,
            )
            log.info(
                "Successive elimination enabled (delta=%.3f, min_pulls=%d, reopen=%d)",
                successive_elim_delta,
                successive_elim_min_pulls,
                successive_elim_reopen,
            )

        # Las Vegas bandit: confidence-bound elimination with guaranteed convergence
        self._use_las_vegas = las_vegas
        self._las_vegas = None
        if las_vegas:
            self._las_vegas = LasVegasScheduler(
                delta=las_vegas_delta,
                min_pulls=las_vegas_min_pulls,
                reopen_interval=las_vegas_reopen,
                rng=self._rng,
            )
            log.info(
                "Las Vegas enabled (delta=%.3f, min_pulls=%d, reopen=%d)",
                las_vegas_delta,
                las_vegas_min_pulls,
                las_vegas_reopen,
            )

        # Katz centrality over the operator discovery-transition graph.
        # Off by default: see core/schedulers/op_katz.py's module docstring
        # for the empirical caveat before enabling this on a real campaign.
        self._use_op_katz = op_katz
        self._op_katz = None
        if op_katz:
            from fuzzer_tool.core.schedulers.op_katz import OpKatzScheduler

            self._op_katz = OpKatzScheduler(
                rng=self._rng,
                alpha_fraction=op_katz_alpha_fraction,
                # Badness-indexed exploration floor (P1 of
                # docs/action_plan_compositional_stability.md): when the
                # corpus is SUBCRITICAL (stalled), the floor rises toward
                # max_explore_floor instead of staying pinned at the
                # static default. See _current_scheduling_badness and
                # core/badness_floor.py.
                badness_fn=self._current_scheduling_badness,
            )
            log.info("op_katz enabled (alpha_fraction=%.2f)", op_katz_alpha_fraction)

        # Kuramoto phase-coherence bandit over the operator discovery-
        # transition graph. Off by default: same unproven-exploratory-arm
        # posture as op_katz/op_tang above -- see
        # core/schedulers/op_kuramoto.py's module docstring for what is and
        # isn't established empirically before enabling this on a real
        # campaign.
        self._use_op_kuramoto = op_kuramoto
        self._op_kuramoto = None
        if op_kuramoto:
            from fuzzer_tool.core.schedulers.op_kuramoto import OpKuramotoScheduler

            self._op_kuramoto = OpKuramotoScheduler(
                rng=self._rng,
                k=op_kuramoto_k,
                omega_scale=op_kuramoto_omega_scale,
                dt=op_kuramoto_dt,
                steps_per_batch=op_kuramoto_steps_per_batch,
                recompute_batch=op_kuramoto_recompute_batch,
                # Same badness-indexed floor as op_katz above.
                badness_fn=self._current_scheduling_badness,
            )
            log.info(
                "op_kuramoto enabled (k=%.2f, omega_scale=%.2f, dt=%.3f, "
                "steps_per_batch=%d, recompute_batch=%d)",
                op_kuramoto_k,
                op_kuramoto_omega_scale,
                op_kuramoto_dt,
                op_kuramoto_steps_per_batch,
                op_kuramoto_recompute_batch,
            )

        # Tang's low-rank recommender over the operator x edge matrix. Off
        # by default: see core/op_edge_tracker.py's module docstring for
        # the empirical caveat before enabling this on a real campaign.
        self._use_op_tang = op_tang
        self._op_tang = None
        if op_tang:
            from fuzzer_tool.core.schedulers.op_tang import OpTangScheduler

            self._op_tang = OpTangScheduler(
                rng=self._rng, rank=op_tang_rank, refit_interval=op_tang_refit_interval
            )
            log.info(
                "op_tang enabled (rank=%d, refit_interval=%d)",
                op_tang_rank,
                op_tang_refit_interval,
            )

        # Kruskal-count coupling over the operator jump graph. Off by
        # default: see core/schedulers/op_kruskal_count.py's module
        # docstring -- unproven exploratory arm, same posture as op_katz
        # and op_tang above.
        self._use_op_kruskal_count = op_kruskal_count
        self._op_kruskal_count = None
        if op_kruskal_count:
            from fuzzer_tool.core.schedulers.op_kruskal_count import (
                OpKruskalCountScheduler,
            )

            self._op_kruskal_count = OpKruskalCountScheduler(rng=self._rng)
            log.info("op_kruskal_count enabled")

        # Firefly Algorithm over operator probability distributions
        # (FA-Fuzz, IEEE 2023, document/10305545). Off by default: see
        # core/schedulers/op_firefly.py's module docstring -- unproven
        # exploratory arm, same posture as op_katz/op_tang/op_kruskal_count
        # above, and needs the particle-style attribution MOpt uses (see
        # the record() dispatch fan-out below), not the plain
        # record(op, success, weight) signature the schedulers above share.
        self._use_op_firefly = op_firefly
        self._op_firefly = None
        if op_firefly:
            from fuzzer_tool.core.schedulers.op_firefly import OpFireflyScheduler

            self._op_firefly = OpFireflyScheduler(rng=self._rng, inertia=swarm_inertia)
            log.info("op_firefly enabled (5 fireflies, window=200)")

        # Stratified Thompson over (op, family) cells (strata §3.4). Off by
        # default, Elo-only; see core/schedulers/op_strata.py.
        self._use_op_strata = op_strata
        self._op_strata = None
        if op_strata:
            from fuzzer_tool.core.schedulers.op_strata import OpStrataScheduler

            self._op_strata = OpStrataScheduler(rng=self._rng)
            log.info("op_strata enabled")

        # Stride (posterior-mean tickets) and power-of-two-choices operator
        # arms. Off by default, Elo-only; see core/schedulers/op_stride.py.
        self._use_op_stride = op_stride
        self._op_stride = OpStrideScheduler() if op_stride else None
        self._use_op_p2c = op_p2c
        self._op_p2c = OpP2CScheduler(rng=self._rng) if op_p2c else None

        # Classic ports: HRRN, Q-learning, tabu search, hill climbing. Off by
        # default, Elo-only; see core/schedulers/op_hrrn.py and siblings.
        self._use_op_hrrn = op_hrrn
        self._op_hrrn = OpHRRNScheduler() if op_hrrn else None
        self._use_op_qlearn = op_qlearn
        self._op_qlearn = OpQLearnScheduler(rng=self._rng) if op_qlearn else None
        self._use_op_tabu = op_tabu
        self._op_tabu = OpTabuScheduler() if op_tabu else None
        self._use_op_hill_climb = op_hill_climb
        self._op_hill_climb = OpHillClimbScheduler(rng=self._rng) if op_hill_climb else None
        # --op-pair-cover: 2-way operator-sequence coverage, then pair exploitation.
        self._use_op_pair_cover = op_pair_cover
        self._op_pair_cover = PairCoverScheduler(rng=self._rng) if op_pair_cover else None

        # Per-operator Good-Turing discovery probability. Off by default,
        # Elo-only; see core/schedulers/op_good_turing.py.
        self._use_op_good_turing = op_good_turing
        self._op_good_turing = None
        if op_good_turing:
            from fuzzer_tool.core.schedulers.op_good_turing import OpGoodTuringScheduler

            self._op_good_turing = OpGoodTuringScheduler(
                rng=self._rng, prior_strength=good_turing_prior
            )
            log.info("op_good_turing enabled")

        # GA over operator plans (de Miquel ARC port). Off by default,
        # Elo-only; see core/schedulers/op_genetic.py.
        self._use_op_genetic = op_genetic
        self._op_genetic = None
        if op_genetic:
            from fuzzer_tool.core.schedulers.op_genetic import OpGeneticScheduler

            self._op_genetic = OpGeneticScheduler(rng=self._rng)
            log.info("op_genetic enabled")

        # Categorical TPE (BO-3): l/g density ratio over operators. Off by
        # default, Elo-only; see core/schedulers/op_tpe.py.
        self._use_op_tpe = op_tpe
        self._op_tpe = None
        if op_tpe:
            from fuzzer_tool.core.schedulers.op_tpe import OpTPEScheduler

            self._op_tpe = OpTPEScheduler(rng=self._rng)
            log.info("op_tpe enabled")

        # Operator credit on canonical edge classes (P3-3): the reward is the
        # change, the selector is a stock Thompson. Off by default; leaves the
        # ballot while the preflight gate is closed. Same unproven-arm posture as
        # op_tang above.
        self._use_op_credit = op_credit
        self._op_credit = None
        if op_credit:
            from fuzzer_tool.core.schedulers.op_credit import OpCreditScheduler

            self._op_credit = OpCreditScheduler(self._rng, self._matrix_substrate)
            log.info("op_credit enabled")

        # Reward shaping on the same canonical classes, but for EVERY scheduler's
        # reward rather than for one arm's posterior: a round whose new edges are
        # one duplicate chain pays 1/n instead of n (F10). Independent of
        # --op-credit on purpose -- it is the cheapest single-variable A/B the
        # edge-id handover names, and mixing it with a selector change would make
        # the paired run answer two questions at once.
        self._shaped_reward = bool(shaped_reward)
        # Lower clamp on the factor (--shaped-reward-floor). 0.0 is the faithful
        # form; it is a knob because the two ways the factor collapses (a long
        # duplicate chain paying 1/n, a derived-only round paying 0 were `derived`
        # ever filled -- P1-2 says it is not) are a design bet the handover states
        # and nothing has measured.
        self._shaped_reward_floor = float(shaped_reward_floor)
        self._shaped_reward_rounds = 0
        self._shaped_reward_gated = 0
        self._shaped_reward_factor_sum = 0.0
        if shaped_reward:
            log.info("shaped_reward enabled (op_rewards scaled by class credit)")

        # Reward shaping from the continuum's pressure field: a discovery's
        # reward is scaled by how scarce the territory it landed in was
        # (mean pressure of the edges co-hit alongside it), rather than the
        # constant surprisal_weight every round gets today. Composes with
        # --shaped-reward (both are pure multiplicative factors on the same
        # op_rewards list) but is its own paired A/B question -- see
        # Fuzzer._continuum_reward_shape.
        self._continuum_reward = bool(continuum_reward)
        self._continuum_reward_floor = float(continuum_reward_floor)
        self._continuum_reward_rounds = 0
        self._continuum_reward_neutral = 0
        self._continuum_reward_factor_sum = 0.0
        if continuum_reward:
            log.info("continuum_reward enabled (op_rewards scaled by frontier pressure)")

        # --bloat-reward: a discovery that grew the input pays by how much
        # density it kept (Fuzzer._bloat_reward_shape). Composes like the two above.
        self._bloat_reward = bloat_reward
        self._bloat_reward_rounds = 0
        self._bloat_reward_neutral = 0
        self._bloat_reward_factor_sum = 0.0

        # Consolidated: flat Thompson with a category-shrunk prior and capped
        # evidence -- the single learner meant to replace the Elo portfolio
        # (see core/schedulers/op_consolidated_v1.py for the measurements).
        consolidated_v1 = consolidated_v1 or consolidated
        self._use_consolidated_v1 = consolidated_v1
        self._consolidated_v1 = None
        if consolidated_v1:
            self._consolidated_v1 = ConsolidatedV1Scheduler(
                rng=self._rng, prior_mode=consolidated_prior
            )
            log.info("Consolidated operator scheduler enabled")

        # Consolidated v2: v1 scored by an optimistic, tempered Thompson draw
        # (see core/schedulers/op_consolidated_v2.py for the measurements).
        self._use_consolidated_v2 = consolidated_v2
        self._consolidated_v2 = None
        if consolidated_v2:
            self._consolidated_v2 = ConsolidatedV2Scheduler(
                rng=self._rng, prior_mode=consolidated_prior
            )
            log.info("Consolidated v2 operator scheduler enabled")

        # MOSS: UCB whose exploration bonus ends at an arm's fair share t/K,
        # built for many low-yield operators (see core/schedulers/op_moss.py).
        self._use_moss = moss
        self._moss = None
        if moss:
            self._moss = MOSSScheduler(gamma=moss_gamma, rng=self._rng)
            log.info("MOSS enabled (gamma=%.5f)", moss_gamma)

        # Bayes-UCB: ranks operators by a high quantile of their Beta
        # posterior (core/schedulers/op_bayes_ucb.py). Deterministic, no rng.
        self._use_bayes_ucb = bayes_ucb
        self._bayes_ucb = BayesUCBScheduler() if bayes_ucb else None
        if bayes_ucb:
            log.info("Bayes-UCB enabled")

        # Round-robin: deterministic baseline. --seed should reproduce
        # exactly, so no RandPool is used here -- the cycling order is
        # the registration order, fully driven by operator init.
        self._use_round_robin = round_robin
        self._round_robin = None
        if round_robin:
            self._round_robin = RoundRobinScheduler()
            log.info("Round-robin operator scheduling enabled")

        self._use_uniform = op_uniform
        self._uniform = None
        if op_uniform:
            from fuzzer_tool.core.schedulers.op_uniform import UniformScheduler

            self._uniform = UniformScheduler(rng=self._rng)
            log.info("Uniform operator scheduling enabled")

        # Canary: deliberately worst-in-class operator scheduler. Fed the
        # same record(op, success, weight) signal as every real scheduler
        # in the pool, it always argmin-selects instead of argmax-selects
        # (see core/schedulers/op_canary.py). Only meaningful alongside --elo,
        # which is what actually ranks it against the rest of the pool.
        self._use_canary = canary_scheduler
        self._canary = None
        if canary_scheduler:
            self._canary = CanaryScheduler()
            log.info("Canary operator scheduling enabled (deliberately worst-in-class)")

        self._use_contextual = contextual
        self._contextual = None
        if contextual:
            from fuzzer_tool.services.operators import CONTEXT_DIM

            self._contextual = ContextualLinUCBScheduler(
                dim=CONTEXT_DIM, alpha=contextual_alpha, lambda_reg=contextual_lambda
            )
            log.info(
                "Contextual LinUCB enabled (dim=%d, alpha=%.2f, lambda=%.2f)",
                CONTEXT_DIM,
                contextual_alpha,
                contextual_lambda,
            )

        # C2UCB (Qin, Chen & Zhu 2014): CUCB's superarm/semi-bandit credit
        # assignment fused with LinUCB's per-arm context -- see op_c2ucb.py for
        # why neither half alone is enough, and for the documented context-
        # dilution limitation when _track_op_effect is off.
        self._use_c2ucb = c2ucb
        self._c2ucb = None
        if c2ucb:
            from fuzzer_tool.services.operators import CONTEXT_DIM

            self._c2ucb = C2UCBScheduler(
                dim=CONTEXT_DIM,
                alpha=c2ucb_alpha,
                lambda_reg=c2ucb_lambda,
                min_out_rounds=c2ucb_min_out_rounds,
            )
            log.info(
                "C2UCB enabled (dim=%d, alpha=%.2f, lambda=%.2f, min_out_rounds=%.1f)",
                CONTEXT_DIM,
                c2ucb_alpha,
                c2ucb_lambda,
                c2ucb_min_out_rounds,
            )
        # Running mean/stddev of log1p(seed size), updated in
        # corpus_manager.save_to_corpus(). Feeds the contextual scheduler's
        # "position in corpus size distribution" feature via the normal CDF
        # of that log axis, instead of sorting the whole corpus on every
        # mutation. On the *log* axis: seed sizes are right-skewed, so a
        # Gaussian percentile taken on raw bytes is wrong by ~0.12 on
        # average against the empirical percentile, and by ~0.001 here.
        # Distinct from corpus_manager's _seed_size_moments, which tracks
        # raw bytes precisely because its consumer (the bloat warning)
        # wants the raw right-tail skewness a log would flatten away.
        self._corpus_log_size_stats = RunningMoments()

        self._use_shapley = shapley
        self._shapley = ShapleyAttribution(n_samples=100, window_size=500) if shapley else None
        self._use_bayesian = bayesian
        if not 0.0 < gittins_gamma < 1.0:
            raise ValueError(f"gittins_gamma must be in (0, 1), got {gittins_gamma!r}")
        self._use_gittins = gittins
        self._gittins_gamma = gittins_gamma
        self._use_mi = mi_guided
        self._mi = (
            # Cap tracked positions: max_len auto-grows to 65536 and the MI
            # joint is positions x 256 byte values x MAX_EDGES_PER_CELL cells —
            # unbounded positions is a multi-GB memory blowup.
            MutualInformationTracker(
                max_positions=min(max_len, MI_MAX_POSITIONS), min_observations=50
            )
            if mi_guided
            else None
        )
        # Load persisted MI state from state store (resume-gated — an oversized
        # mi.json otherwise becomes a multi-GB object tree at every startup)
        if self._use_mi and self._mi and self.resume:
            mi_data = self._state_store.get("mi")
            if mi_data is not None:
                self._mi.from_dict(mi_data)
                log.info(
                    "MI tracker loaded from state store (%d positions)", self._mi.max_positions
                )

        self._use_renyi_weight = renyi_weight
        self._renyi_prev_hits: dict[int, int] | None = None  # last dump's hits; drift_half
        self._use_transfer_entropy = transfer_entropy
        self._te_correction = te_correction
        self._te_byte_edges: dict[int, dict[int, int]] = {}  # pos → {edge: count}
        self._te_causal_version = 0  # bumped per causal-map update; keys the phase-lock memo
        self._use_occupation = occupation
        self._use_causal_sector = causal_sector

        # Gating flags read by analyzer_registry specs below (elo, garch,
        # continuum, format_learner, corpus_compression, distance, trace all
        # look these up off self via `available(f)` rather than taking them
        # as factory arguments -- see the registry module docstring).
        self._use_elo = elo
        # Elo strategy matches judged per second (autofz port; FuzzRound times).
        self._elo_time_credit = elo_time_credit
        self._use_garch = garch
        self._use_continuum = continuum
        self._use_pll = pll
        self._use_recurrence = recurrence
        # --path-freq / --exec-gate: read by the analyzer registry's
        # path_freq / nb_gate specs.
        self._path_freq_mode = path_freq
        self._exec_gate_mode = exec_gate
        self._exec_gate_lift = exec_gate_lift
        self._exec_gate_eps = exec_gate_eps
        # Closed-loop temperature control (--temperature-control). Read by
        # the analyzer registry's temperature_control spec, which builds
        # self._temp_controller. Off by default: the sign and magnitude of
        # d(discovery rate)/d(temperature) are unmeasured, and if that
        # derivative is near zero the loop cannot work at all -- see
        # docs/handover/handover_control_theory_loops_2026-09-12.md §5.
        self._use_temp_control = temp_control
        self._temp_setpoint_fraction = temp_setpoint_fraction
        self._temp_reference_rate = temp_reference_rate
        self._learn_format_requested = learn_format
        # Learner gate/re-segmentation knobs (analyzer_registry reads them
        # when it builds the FormatLearner).
        self._format_consistency_k = format_consistency_k
        self._format_reseg = format_reseg
        self._corpus_ppmd_requested = corpus_ppmd
        # --mdl-tiebreak (core/mdl_tiebreak.py): parsimony tie-break for
        # coverage-tied admissions. Inert without --corpus-ppmd (the PPMD
        # oracle), and the mismatch is loudly warned about, not swallowed.
        self._mdl_tiebreak = mdl_tiebreak
        if mdl_tiebreak and not corpus_ppmd:
            log.warning("--mdl-tiebreak needs --corpus-ppmd (the PPMD oracle); it will be inert")
        self._corpus_quasiperiodicity_requested = corpus_quasiperiodicity
        self._distance_targets = targets
        self._use_cfg_cache = use_cfg_cache
        self._gate_bonus = gate_bonus
        self._distance_metric = distance_metric
        # --waypoints: the distance spec builds the race (analyzer_registry).
        self._waypoints_requested = bool(waypoints and targets)
        self._waypoints = None
        self._waypoint_bmp = None
        # --distance-metric likelihood: shim site counters (services/branch_counts.py).
        self._branch_counts = None
        if waypoints and not targets:
            log.warning("--waypoints needs --target-functions; ignored")
        # --prove-dead: verdict cache shared with the distance spec, keyed to
        # this build so a rebuilt target never reuses old proofs.
        self._dead_verdicts = None
        if prove_dead and targets:
            from fuzzer_tool.core.deadness import VerdictCache

            self._dead_verdicts = VerdictCache(_build_identity(target))
            if self.resume:
                self._dead_verdicts.load_state_dict(self._state_store.get("dead_verdicts", {}))
        elif prove_dead:
            log.warning("--prove-dead needs --target-functions; ignored")
        self._trace_crashes_requested = trace_crashes

        # Crash MI tracker, length-edge tracker, transfer entropy, occupation,
        # causal-sector, structure function, fluctuation tracking, execution-time
        # tracking, frameshift, the coverage-regime cluster (csd /
        # coverage_homogeneity / garch / continuum / coverage_regime), format
        # learner, corpus PPMD compression, Elo, directed-distance, crash
        # tracing, and the checksum learner are all constructed here in one
        # pass — see core/analyzer_registry.py, the single source of truth
        # for which analyzers exist and what gates each one.
        from fuzzer_tool.core.analyzer_registry import REGISTRY as _ANALYZER_REGISTRY

        _ANALYZER_REGISTRY.wire_all(self)
        if elo_stale_bench is Switch.ON and self._elo:
            self._elo.enable_stale_bench(StaleBench())

        # self._frameshift: constructed by analyzer_registry.wire_all() above.
        self._last_ops_used: list[str] = []
        # Subset of _last_ops_used that actually changed the buffer. Set by
        # OperatorEngine.mutate() when _track_op_effect is on; consumed by
        # _record_outcome() to keep no-op operators out of the winner set.
        self._last_ops_effective: set[str] = set()
        # Bitmask of havoc sub-mutations applied this round, set by
        # OperatorEngine._apply_single_mutation and consumed by
        # _record_outcome(). Havoc's inner loop has no visibility into the
        # coverage verdict at mutation time, so credit is deferred here the
        # same way it is for top-level operators.
        self._last_havoc_subops: int = 0
        self._last_ops_with_sites: list[tuple[str, int]] = []
        self._last_op_costs: dict[str, float] = {}
        # EMA of wall-clock seconds per call, per operator. Populated in
        # OperatorMixin.mutate(). Used to convert bandit rewards from
        # edges-per-selection to edges-per-unit-time so expensive operators
        # (gradient_descent, condstmt_solve, path_negate, crc_learn) don't
        # get rated on the same scale as bit_flip.
        self._op_time_ema: dict[str, float] = {}
        # Per-operator attempt and decline counts, campaign-cumulative (not
        # reset per round like _last_op_costs). A decline is an operator that
        # was selected and had nothing to work on: input did not parse, no
        # constraint solved, no candidate site. They used to fall through to
        # havoc under the declining operator's name, which made the
        # effectiveness signal credit them for havoc's work -- see
        # OperatorMixin._op_declined. The ratio is what `--stats` reports and
        # what tells you a format-aware operator is never actually reaching
        # its format.
        self._op_attempts: dict[str, int] = {}
        self._op_declines: dict[str, int] = {}
        self._last_new_edge_count = 0
        self._last_hamming_distance: int = -1
        self._last_mutation_offset: int = 0

        # self._csd / self._homogeneity / self._homogeneity_col_cumulative /
        # self._garch / self._continuum / self._continuum_adjacency /
        # self._continuum_graph_tick / self._regime: constructed by
        # analyzer_registry.wire_all() above (csd, coverage_homogeneity,
        # garch, continuum, coverage_regime specs, in that dependency order).

        # self._structure_fn / self._last_structure_edge_count: constructed by
        # analyzer_registry.wire_all() above, alongside crash_mi,
        # length_tracker, transfer_entropy, and fluctuation.

        # BH-corrected view across the dispersion/Ljung-Box tests that all
        # run on the same per-tick delta series -- see
        # core/multiple_testing.py. Display-only; populated each stats
        # tick, empty until the first one.
        self._last_dispersion_corrections: list = []

        # ── Running aggregate cache for seed metadata ──────────────────
        # Avoids O(n·m) recomputation of corpus-wide sums every iteration.
        # Updated by delta in fuzz_one() and invalidated when the corpus
        # structure changes (add/remove/replace seeds).
        self._cached_total_time: float = 0.0
        self._cached_total_fuzz: int = 0
        # Executions credited to _cached_total_time.  Not _cached_total_fuzz:
        # the initial seed replay in run() bumps fuzz_count without timing
        # anything, so the two diverge by the corpus size on every campaign.
        self._cached_cost_samples: int = 0
        self._cached_total_edges: int = 0
        self._cached_mean_log_n_fuzz: float = 0.0
        self._agg_cache_valid: bool = False

        # ── Dictionary scratch buffer (vectorized choice) ─────────────
        # Refilled in mutate() via one randint_list call; consumed by
        # dict-aware operators instead of calling random.choice(f.dictionary).
        self._dict_scratch: list[int] = []
        self._dict_scratch_idx = 0

        # FormatSeedGenerator: built on the first _refill_format_seeds when
        # format learning is active. Its queue is drained one seed per round
        # by OperatorEngine.mutate(); its stats feed the report.
        self._format_seed_generator: FormatSeedGenerator | None = None
        self._format_seed_queue: collections.deque[bytes] = collections.deque()
        self._format_seed_exec = 0

        # self._format_learner / self._ppmd: constructed by
        # analyzer_registry.wire_all() above (format_learner,
        # corpus_compression specs).

        # Per-operator buffer-change tracking costs one hash64 digest per
        # mutation (~3.4us at 64KiB, no copy). Only pay it when something
        # actually consumes the credit assignment.
        self._track_op_effect = bool(
            elo
            or (self.mc and self.mc_bandit)
            or self._mopt
            or self._replicator
            or self._exp3
            or self._exp4
            or self._eps_greedy
            or self._hierarchical
            or self._gp_ucb
            # bo_gp_ucb was missing here the same way: with only
            # --bo-gp-ucb enabled, _track_op_effect stayed False and
            # no-op operators were credited with the round's success.
            or self._bo_gp_ucb
            # _cmaes was absent here while its dispatch branch in
            # operators.py was live: with only --cma-es enabled,
            # _track_op_effect stayed False, `effective` stayed None, and
            # every no-op operator in the round was credited with the
            # round's success exactly like the operator that did the work.
            or self._cmaes
            or self._contextual
            or self._c2ucb
            or self._ducb
            or self._swucb
            # kl_ducb/kl_swucb were missing here the same way cmaes was:
            # with only --kl-ducb or --kl-swucb enabled, no-op operators
            # were credited with the round's success.
            or self._kl_ducb
            or self._corral
            or self._tsallis
            or self._kalman_ts
            or self._gamma_poisson
            or self._ids
            or self._phe
            or self._exp3_ix
            or self._regret_matching
            or self._automaton
            or self._ant_colony
            or self._kl_swucb
            or self._consolidated_v1
            or self._consolidated_v2
            or self._moss
            or self._las_vegas
            or self._bayes_ucb
            or self._cucb
            or self._cusum_ucb
            or self._ducb_auto
            or self._ms_ucb
            or self._scale_ucb
            or self._fewa
            or self._fpl
            or self._gradient
            or self._reactive
            or self._whittle
            or self._successive_elim
            or self._canary
            or self._softmax
            or self._topk
            or self._use_shapley
        )

        # self._elo (+ its decay/match-window state): constructed by
        # analyzer_registry.wire_all() above (elo spec). self._use_elo is
        # set earlier, alongside the registry's other gating flags.

        # Invasion percolation operator selection (percolation handover
        # Module 4): an additional Elo-arbitrated strategy, not a bandit
        # family of its own -- it reads f.mc's existing bandit_stats() as
        # its resistance signal rather than tracking separate arm state, so
        # it also requires f.mc/mc_bandit to be enabled.
        self._use_invasion = invasion
        if invasion and not (self.mc and self.mc_bandit):
            log.warning(
                "--invasion has no effect without --mc-bandit (invasion_select "
                "reads operator success/failure stats from the MC bandit tracker)"
            )

        if continuum and not (self.mc and self.mc_bandit):
            log.warning(
                "--continuum has no effect on operator ranking without --mc-bandit "
                "(the flux map is built from the MC bandit's success/failure stats); "
                "regime diagnostics still record"
            )

        # Chi-squared operator heterogeneity test interval
        self._chi2_operator_interval = chi2_operator_interval
        if chi2_operator_interval > 0:
            print(f"[*] Chi-squared operator test: every {chi2_operator_interval} execs")

        # Elo arbitrates between all available strategies when enabled
        self._meta_strategy: str | None = None
        # Per-exec cache: resolved once in mutate(), reused for all mutations
        self._meta_strategy_cached: str | None = None
        # Operator schedulers actually selected this run (for the convergence
        # report, which must show only used schedulers)
        self._meta_strategy_used: set[str] = set()
        if self._use_elo:
            log.info(
                "Meta-scheduler enabled: Elo arbitrating across %d operator and %d seed strategies",
                len(_OPERATOR_STRATEGY_NAMES),
                len(_SEED_STRATEGY_NAMES),
            )

        # Secretary-problem optimal stopping
        self._secretary = secretary
        self._secretary_window = secretary_window
        self._secretary_exploration = (
            secretary_exploration if secretary_exploration is not None else DEFAULT_EXPLORATION_FRAC
        )
        self._seed_secretary: dict[str, SecretaryStopping] = {}
        self._op_secretary: dict[str, SecretaryStopping] = {}
        self._corpus_secretary = (
            SecretaryStopping(
                window_size=secretary_window,
                exploration_frac=self._secretary_exploration,
                min_observations=30,
            )
            if secretary
            else None
        )

        # FMM-clustered pairwise overlap density
        self._use_overlap_density = overlap_density
        self._overlap_mode = overlap_density_mode
        self._overlap_min_jaccard = overlap_min_jaccard
        self._overlap_density_blend = overlap_density_blend
        self._overlap_density_cache: dict[str, float] = {}

        # Poisson-disk admission (proactive corpus diversity).
        # Bridges Bridson/Mitchell Poisson-disk sampling into the fuzzer's
        # corpus save path: query MinHashLSH.find_similar() at admission
        # time and reject seeds whose edge signature is closer than the
        # Jaccard radius to any already-admitted corpus member, with a
        # rare-edge safety valve so seeds contributing new edges are kept.
        self._use_poisson_disk_admission = poisson_disk_admission
        self._poisson_disk_min_jaccard = poisson_disk_min_jaccard
        self._admitted_keys: set[str] = set()
        self._redundant_admission_count = 0
        self._poisson_reject_count = 0
        self._poisson_near_dup_admit_count = 0
        self._poisson_admission: _PoissonDiskAdmission | None = None
        # Track distinct LSH buckets touched for maximality signal.
        self._poisson_occupied_buckets: set[tuple[int, int]] = set()
        self._poisson_last_new_bucket_exec = 0

        # Fractal Voronoi corpus-diversity bonus (see
        # core/fractal_partition.py; applied within one corpus)
        self._use_fractal_diversity = fractal_diversity
        self._fractal_diversity_depth = fractal_diversity_depth
        self._fractal_diversity_bonus = fractal_diversity_bonus

        # Entropy rate tracking: (exec_count, shannon_entropy) samples
        self._entropy_execs: array = array("Q")  # exec_count per entropy sample
        self._entropy_vals: array = array("d")  # shannon entropy per sample

        # self._distance / self._dist_table_shm: constructed by
        # analyzer_registry.wire_all() above (distance spec).
        # self._distance_targets is set earlier, alongside the registry's
        # other gating flags.
        self._anneal_progress = 0.0  # 0.0 = pure coverage, 1.0 = pure distance
        # Running min/max of observed per-seed distances (AFLGo queue
        # normalization); the no-data sentinel (20.0) is excluded.
        self._dist_min_observed: float | None = None
        self._dist_max_observed: float | None = None
        # Most recent avg_distance reading (either source below), sampled
        # once per stats tick into a ScalingExponentDetector to classify
        # whether directed scheduling is producing ballistic (directed),
        # diffusive (Brownian/no-better-than-random), or trapped progress.
        # See core/scaling_exponent.py (P3-T5 -- restored on request; the
        # handover's gating questions on this proposal are still open) and
        # docs/handover/handover_thermo_stochastic_concepts_2026-09-12.md.
        self._dist_last_value: float | None = None
        self._distance_trend = ScalingExponentDetector()

        # Simulated annealing temperature schedule
        self._anneal_budget = anneal_budget  # 0 = no annealing (temperature always 1.0)
        self._temperature = 1.0

        # self._tracer: constructed by analyzer_registry.wire_all() above
        # (trace spec). self._trace_crashes_requested is set earlier,
        # alongside the registry's other gating flags.

        def _register_arms(scheduler, priors=None):
            """Register all mutation arms on a scheduler (mc, mopt, replicator, elo).

            Args:
                scheduler: Scheduler exposing init_arm(name).
                priors: Optional dict of operator name -> (prior_alpha,
                    prior_beta) overrides. Only meaningful for the
                    Beta-Bernoulli Thompson-sampling scheduler; ignored for
                    schedulers whose init_arm() doesn't accept a prior.
            """
            priors = priors or {}

            def _init(op):
                prior = priors.get(op) if getattr(scheduler, "supports_priors", False) else None
                if prior is not None and len(prior) == 2:
                    scheduler.init_arm(op, *prior)
                else:
                    scheduler.init_arm(op)

            for op in REGISTRY.names():
                _init(op)

        from fuzzer_tool.core.target_profiler import format_operator_priors

        _format_priors = format_operator_priors(self._profile)

        if self.mc and self.mc_bandit:
            _register_arms(self.mc, _format_priors)
        if self._mopt:
            _register_arms(self._mopt)
        if self._op_firefly:
            _register_arms(self._op_firefly)
        if self._cmaes:
            _register_arms(self._cmaes)
        if self._replicator:
            _register_arms(self._replicator)
        if self._exp3:
            _register_arms(self._exp3)
        if self._exp4:
            _register_arms(self._exp4)
        if self._eps_greedy:
            _register_arms(self._eps_greedy)
        if self._hierarchical:
            _register_arms(self._hierarchical)
        if self._gp_ucb:
            _register_arms(self._gp_ucb)
        if self._bo_gp_ucb:
            _register_arms(self._bo_gp_ucb, _format_priors)
        if self._ducb:
            _register_arms(self._ducb)
        if self._swucb:
            _register_arms(self._swucb)
        if self._kl_ducb:
            _register_arms(self._kl_ducb)
        if self._kl_swucb:
            _register_arms(self._kl_swucb)
        if self._cucb:
            _register_arms(self._cucb)
        if self._cusum_ucb:
            _register_arms(self._cusum_ucb)
        if self._ducb_auto:
            _register_arms(self._ducb_auto)
        if self._ms_ucb:
            _register_arms(self._ms_ucb)
        if self._scale_ucb:
            _register_arms(self._scale_ucb)
        if self._fewa:
            _register_arms(self._fewa)
        if self._softmax:
            _register_arms(self._softmax)
        if self._topk:
            _register_arms(self._topk)
        if self._fpl:
            _register_arms(self._fpl)
        if self._corral:
            _register_arms(self._corral)
        if self._tsallis:
            _register_arms(self._tsallis)
        if self._kalman_ts:
            _register_arms(self._kalman_ts, _format_priors)
        if self._gamma_poisson:
            _register_arms(self._gamma_poisson, _format_priors)
        if self._ids:
            _register_arms(self._ids, _format_priors)
        if self._phe:
            _register_arms(self._phe, _format_priors)
        if self._exp3_ix:
            _register_arms(self._exp3_ix)
        if self._regret_matching:
            _register_arms(self._regret_matching)
        if self._automaton:
            _register_arms(self._automaton)
        if self._ant_colony:
            _register_arms(self._ant_colony, _format_priors)
        if self._gradient:
            _register_arms(self._gradient)
        if self._reactive:
            _register_arms(self._reactive)
        if self._whittle:
            _register_arms(self._whittle)
        if self._successive_elim:
            _register_arms(self._successive_elim)
        if self._las_vegas:
            _register_arms(self._las_vegas, _format_priors)
        if self._op_kuramoto:
            _register_arms(self._op_kuramoto)
        if self._consolidated_v1:
            _register_arms(self._consolidated_v1, _format_priors)
        if self._consolidated_v2:
            _register_arms(self._consolidated_v2, _format_priors)
        if self._moss:
            _register_arms(self._moss)
        if self._bayes_ucb:
            _register_arms(self._bayes_ucb, _format_priors)
        if self._contextual:
            _register_arms(self._contextual)
        if self._c2ucb:
            _register_arms(self._c2ucb)
        if self._round_robin:
            _register_arms(self._round_robin)
        if self._uniform:
            _register_arms(self._uniform)
        if self._canary:
            _register_arms(self._canary)
        if self._op_tpe:
            _register_arms(self._op_tpe, _format_priors)
        if self._op_strata:
            _register_arms(self._op_strata)
        if self._op_stride:
            _register_arms(self._op_stride)
        if self._op_p2c:
            _register_arms(self._op_p2c)
        if self._op_hrrn:
            _register_arms(self._op_hrrn)
        if self._op_qlearn:
            _register_arms(self._op_qlearn)
        if self._op_tabu:
            _register_arms(self._op_tabu)
        if self._op_hill_climb:
            _register_arms(self._op_hill_climb)
        if self._op_pair_cover:
            _register_arms(self._op_pair_cover)
        if self._op_good_turing:
            _register_arms(self._op_good_turing)
        if self._op_genetic:
            _register_arms(self._op_genetic)
        if self._elo:
            _register_arms(self._elo)
        del _format_priors  # free priors dict after arm registration

        self._persistent_runner = None
        if self.persistent:
            from fuzzer_tool.adapters.persistent_signal import PersistentRunner

            self._persistent_runner = PersistentRunner(
                target=self.target, timeout=self.timeout, perf_counters=self._perf_counters
            )
            if self._persistent_runner.start():
                print("[*] Persistent mode: target started")
            else:
                print("[!] Persistent mode: failed to start target, falling back to fork")
                self._persistent_runner = None
                # Keep the flag truthful: the startup banner and feature
                # summary key off self.persistent.
                self.persistent = False

        self._inprocess_runner = None
        # Detect ASAN and set LD_PRELOAD BEFORE probing/loading (ctypes.CDLL) for any
        # .so/.dylib/.dll target — needed by both the auto-detect path below and the
        # explicit --inprocess/--inprocess-direct path, or ASAN aborts on first call
        # with "ASan runtime does not come first" instead of running the target.
        target_is_asan = False
        target_is_ubsan = False
        # Multi-target: any sanitized .so needs the runtime preload and stderr
        # capture, not only target 0 (siblings inherit this runner's setup).
        san_targets = self.multi_targets or [self.target]
        if self.target.lower().endswith((".so", ".dylib", ".dll")):
            target_is_asan = any(_detect_asan(t) for t in san_targets)
            if target_is_asan:
                libasan = "/usr/lib/x86_64-linux-gnu/libasan.so.8"
                if not os.path.exists(libasan):
                    import ctypes.util

                    libasan = ctypes.util.find_library("asan") or libasan
                # Read original LD_PRELOAD from process-start environment
                # (/proc/self/environ), not os.environ which may have been
                # modified by commands.py's ASAN detection before we get here.
                _original_ld_preload = ""
                try:
                    with open("/proc/self/environ", "rb") as _f:
                        for _entry in _f.read().split(b"\0"):
                            if _entry.startswith(b"LD_PRELOAD="):
                                _original_ld_preload = _entry[len(b"LD_PRELOAD=") :].decode()
                                break
                except OSError:
                    _original_ld_preload = os.environ.get("LD_PRELOAD", "")
                _asan_was_preloaded = libasan in _original_ld_preload
                if not _asan_was_preloaded:
                    existing = os.environ.get("LD_PRELOAD", "")
                    os.environ["LD_PRELOAD"] = f"{libasan}:{existing}" if existing else libasan
            # Preload ASAN runtime via ctypes for in-process loading (both
            # auto-detect and --inprocess-direct paths). This loads the
            # verify_asan_link_order=0 shim so ASAN's "does not come first"
            # check is suppressed, then loads libasan via RTLD_GLOBAL so the
            # target .so's DT_NEEDED libasan.so.8 is satisfied at dlopen time.
            _asan_ctypes_loaded = False
            if target_is_asan and not _asan_was_preloaded:
                import ctypes as _ctypes
                import subprocess as _subprocess
                import tempfile as _tempfile

                from fuzzer_tool.adapters.shim_factory import _find_compiler

                _asan_opts_shim_src = (
                    b"const char *__asan_default_options() {  "
                    b'return "halt_on_error=0:abort_on_error=0:verify_asan_link_order=0";}'
                )
                _fd, _shim_path = _tempfile.mkstemp(suffix=".so", prefix="asan_opts_")
                os.close(_fd)
                try:
                    _compiler = _find_compiler()
                    # Strip ASAN from compiler subprocess (clang/gcc aren't
                    # built with ASAN; libasan's LeakSanitizer causes false
                    # leak reports that make the compiler exit non-zero).
                    _env = os.environ.copy()
                    _env.pop("ASAN_OPTIONS", None)
                    _env.pop("LSAN_OPTIONS", None)
                    _ld_preload = _env.get("LD_PRELOAD", "")
                    if _ld_preload:
                        _parts = [p for p in _ld_preload.split(":") if "libasan" not in p]
                        _env["LD_PRELOAD"] = ":".join(_parts) if _parts else ""
                    _r = _subprocess.run(
                        [_compiler, "-shared", "-fPIC", "-O2", "-o", _shim_path, "-xc", "-"],
                        input=_asan_opts_shim_src,
                        capture_output=True,
                        timeout=30,
                        env=_env,
                    )
                    if _r.returncode != 0:
                        raise OSError(f"compiler failed: {_r.stderr.decode(errors='replace')}")
                    _ctypes.CDLL(_shim_path, mode=_ctypes.RTLD_GLOBAL)
                    _ctypes.CDLL(libasan, mode=_ctypes.RTLD_GLOBAL)
                    _asan_ctypes_loaded = True
                    print(f"[*] ASAN preloaded for in-process: {libasan}")

                    # With halt_on_error=0 (set via __asan_default_options shim
                    # above), ASAN reports bugs to stderr but does not abort().
                    # The target function returns normally (rc=0) and stderr
                    # contains the full ASAN report. The existing crash detection
                    # pipeline (SanitizerReport.parse() in runner.py) detects
                    # the crash from captured stderr. No death callback is
                    # needed — ASAN only fires death callbacks in the fatal
                    # path (halt_on_error=1).
                except OSError as e:
                    print(f"[!] ASAN ctypes preload failed: {e}")
                finally:
                    with contextlib.suppress(OSError):
                        os.unlink(_shim_path)
            # UBSAN detection — set UBSAN_OPTIONS (recover mode, see
            # _UBSAN_DEFAULTS) for crash detection.  The UBSAN runtime was
            # already preloaded via LD_PRELOAD by ldpreload_wrapper.py.
            target_is_ubsan = any(_detect_ubsan(t) for t in san_targets)
            if target_is_ubsan:
                from fuzzer_tool.adapters.sanitizer_env import _UBSAN_DEFAULTS

                ubsan_opts = os.environ.get("UBSAN_OPTIONS", "")
                opt_parts = [p for p in ubsan_opts.split(":") if p] if ubsan_opts else []
                seen = {p.split("=")[0] for p in opt_parts}
                for opt in _UBSAN_DEFAULTS:
                    key = opt.split("=")[0]
                    if key not in seen:
                        opt_parts.append(opt)
                        seen.add(key)
                os.environ["UBSAN_OPTIONS"] = ":".join(opt_parts)
        # Auto-detect .so targets and use in-process mode
        if not inprocess and self.target.lower().endswith((".so", ".dylib", ".dll")):
            from fuzzer_tool.adapters.inprocess import InProcessRunner

            cov_env_id = self._cov_env_id()
            if not cov_env_id:
                # Without an SHM segment nothing populates the edge bitmap, so
                # every coverage-guided subsystem downstream (seed scheduling,
                # MI/TE/sensitivity position weighting, Elo/bandit operator
                # scheduling, stall detection, corpus admission) runs on a
                # constant-zero signal. That degrades silently — the run looks
                # healthy and fast while discovering nothing — so say so.
                self._warn_no_coverage()
            # Probe the shared object for a fuzz function name
            auto_func = self._probe_so_function(self.target)
            # Decide whether to use direct_lite (in-process ctypes) mode.
            # ASAN-instrumented .so targets need the ASAN runtime loaded
            # before the target. If LD_PRELOAD already contained libasan
            # at process start (external wrapper), it's already available.
            # Otherwise, load a tiny shim that exports __asan_default_options
            # (returning "verify_asan_link_order=0") before libasan.so, so
            # ASAN skips the post-startup first-load check. Safe for fuzzing:
            # ASAN only needs target-side bug detection, not Python-side.
            use_direct_lite = True  # NEVER EVER CHANGE THIS!!!
            # ASAN ctypes preloading was done above (before the branch). If it
            # failed, fall back to persistent mode where LD_PRELOAD handles it.
            # Even if ctypes preloading succeeds, ASAN detection does NOT work
            # in direct_lite mode when loaded mid-process: the compiled-in
            # shadow offset (0x7fff8000) doesn't match the runtime ASAN shadow
            # mapping for mid-process-loaded libasan (the ASAN heap is placed
            # at addresses whose shadow lands outside the mapped shadow region
            # on 48-bit systems). See docs/ASAN-LIMITATION.md §Layer 1.
            # Subprocess mode with LD_PRELOAD (set above at line 1027) is the
            # reliable path: ASAN initializes at process start in the child,
            # the shadow mapping is correct, and halt_on_error=0 (from the
            # ctypes-loaded shim) prevents ASAN from aborting the child.
            if target_is_asan and not _asan_was_preloaded:
                use_direct_lite = False
            # Cmplog: if the .so has cmplog compiled in, direct_lite works
            # because the shim is part of the .so itself. If the shim is
            # externally LD_PRELOAD'd, that also works. Otherwise we need
            # a process boundary (or preload the shim via ctypes).
            if self._cmplog is not None:
                has_cmplog = _detect_cmplog(self.target)
                has_tracecmp = _detect_tracecmp_target(self.target)
                if has_cmplog or has_tracecmp:
                    if has_cmplog:
                        print("[*] Cmplog: compiled into target .so (direct_lite compatible)")
                    else:
                        print(
                            "[*] Trace-cmp: compiled into target .so (direct_lite compatible, preloading shim)"
                        )
                else:
                    # Matches the artifact FILENAME, not the source file. The
                    # preload shim is still cached as
                    # fuzz_cmplog_shim.<digest>.so; it is built from
                    # afl_shim.c -D__AFL_PRELOAD_ONLY now that cmplog_shim.c
                    # is gone. tracecmp_shim is a name from an older split
                    # that external wrappers may still preload.
                    ld_preload = os.environ.get("LD_PRELOAD", "")
                    shim_in_preload = "cmplog_shim" in ld_preload or "tracecmp_shim" in ld_preload
                    if not shim_in_preload:
                        use_direct_lite = False
                    else:
                        print("[*] Cmplog: externally LD_PRELOAD'd (direct_lite compatible)")
            # Set _CMPLOG_OUT in os.environ so the cmplog constructor can
            # open the log file. Must happen regardless of execution mode:
            # direct_lite loads the .so in-process, persistent mode loads
            # it in a subprocess that inherits os.environ.
            if self._cmplog is not None:
                self._cmplog.setup_env_for_run()
                if use_direct_lite and getattr(self._cmplog, "preload", None) != Preload.NONE:
                    self._cmplog.preload_shims()
            self._inprocess_runner = InProcessRunner(
                target=self.target,
                function_name=auto_func,
                timeout=self.timeout,
                shm_size=self.map_size,
                direct_lite=use_direct_lite,
                coverage_env_id=cov_env_id,
                cov=bool(cov_env_id),
                debug=self.debug,
                capture_stderr=target_is_asan or target_is_ubsan,
                use_ptrace=self.use_ptrace,
                placement=self.input_placement,
                perf_counters=self._perf_counters,
                restore=self.state_restore,
                input_file=self._input_file,
            )
            if use_direct_lite and self._rss_limit_mb > 0:
                # The target shares this process: no per-target cap exists.
                print("[!] --rss-limit-mb is not enforced in direct_lite; use --persistent")
            if use_direct_lite and target_is_asan and _asan_fatal_in_process(self.target):
                # A plain ASAN check runs Die() inside this process: the first
                # report ends the run, silently (stderr is a capture pipe).
                print(
                    f"[!] {self.target}: ASAN built without -fsanitize-recover=address; "
                    "the first ASAN report will end this in-process run. "
                    "Rebuild with tools/build_targets.sh."
                )
            if use_direct_lite:
                mode = "direct_lite"
            elif self._inprocess_runner._persistent:
                mode = "persistent"
            else:
                mode = "subprocess loader"
            print(f"[*] Auto-detected .so target: in-process mode ({mode}) with {auto_func}")
        elif inprocess:
            from fuzzer_tool.adapters.inprocess import InProcessRunner

            cov_env_id = self._cov_env_id()
            if not cov_env_id:
                # Without an SHM segment nothing populates the edge bitmap, so
                # every coverage-guided subsystem downstream (seed scheduling,
                # MI/TE/sensitivity position weighting, Elo/bandit operator
                # scheduling, stall detection, corpus admission) runs on a
                # constant-zero signal. That degrades silently — the run looks
                # healthy and fast while discovering nothing — so say so.
                self._warn_no_coverage()
            # For .so targets, probe for the correct fuzz function name
            # when the user didn't explicitly specify one.
            func = inprocess_func
            if (
                self.target.lower().endswith((".so", ".dylib", ".dll"))
                and func == "LLVMFuzzerTestOneInput"
            ):
                func = self._probe_so_function(self.target)
            # ASAN ctypes preloading was done above (before the branch). If the
            # verify_asan_link_order=0 shim was loaded successfully, direct mode
            # works even for ASAN .so targets. The user explicitly requested
            # --inprocess-direct, so try direct regardless — ASAN-detected bugs
            # may abort the process, but that's the user's accepted tradeoff.
            direct_ok = inprocess_direct
            # Cmplog: mirror the auto-detect .so branch's env/shim setup
            # (see above). This branch is taken whenever --inprocess is
            # explicit -- including via --hail-mary, which force-enables
            # both --inprocess and --inprocess-direct. Without this block,
            # _CMPLOG_OUT never gets set before InProcessRunner loads the
            # target below, so a compiled-in cmplog shim has nowhere to
            # write and cmplog silently collects nothing even though
            # _detect_cmplog() reports the target as instrumented.
            if self._cmplog is not None:
                has_cmplog = _detect_cmplog(self.target)
                has_tracecmp = _detect_tracecmp_target(self.target)
                if has_cmplog or has_tracecmp:
                    if has_cmplog:
                        print("[*] Cmplog: compiled into target .so (direct_lite compatible)")
                    else:
                        print(
                            "[*] Trace-cmp: compiled into target .so "
                            "(direct_lite compatible, preloading shim)"
                        )
                elif direct_ok:
                    # Not compiled in -- direct ctypes mode needs either an
                    # externally LD_PRELOAD'd shim (LD_PRELOAD is fixed at
                    # process start, so it still applies to a ctypes-loaded
                    # .so) or falls back to the subprocess loader, which
                    # picks up the shim via preload_shims()/_CMPLOG_OUT
                    # like any other cmplog-off-by-default path.
                    ld_preload = os.environ.get("LD_PRELOAD", "")
                    shim_in_preload = "cmplog_shim" in ld_preload or "tracecmp_shim" in ld_preload
                    if not shim_in_preload:
                        direct_ok = False
                    else:
                        print("[*] Cmplog: externally LD_PRELOAD'd (direct_lite compatible)")
                # Must happen regardless of execution mode: direct ctypes
                # loads the .so in-process (needs the env var set before
                # CDLL below), subprocess loader inherits os.environ.
                self._cmplog.setup_env_for_run()
                if direct_ok and getattr(self._cmplog, "preload", None) != Preload.NONE:
                    self._cmplog.preload_shims()
            self._inprocess_runner = InProcessRunner(
                target=self.target,
                function_name=func,
                timeout=self.timeout,
                shm_size=self.map_size,
                direct=direct_ok,
                coverage_env_id=cov_env_id,
                cov=bool(cov_env_id),
                debug=self.debug,
                # Same as the auto-detect branch: without it the sanitizer
                # report never reaches is_crash.
                capture_stderr=target_is_asan or target_is_ubsan,
                use_ptrace=self.use_ptrace,
                placement=self.input_placement,
                perf_counters=self._perf_counters,
                restore=self.state_restore,
                input_file=self._input_file,
            )
            mode = "direct ctypes" if direct_ok else "subprocess loader"
            cov_note = f", SHM cov id={cov_env_id}" if cov_env_id else ""
            print(f"[*] In-process mode ({mode}{cov_note}): {self.target}::{func}")
            if self._inprocess_runner._persistent:
                print("[*] Persistent loader: enabled (1 process, many calls)")

        self._init_target_runners()

        # Before the forkserver: it snapshots LD_PRELOAD once at start.
        self._install_antifuzz_evade()

        if forkserver:
            self._setup_forkserver()

        self._respawn_backoff_on = respawn_backoff
        self._attach_backoff()

        # --sand-target: new execution patterns re-run on sanitizer builds.
        self._sand = self._build_sand(sand_targets) if sand_targets else None

    def _cov_env_id(self) -> str | None:
        """SHM id the in-process runner of ``self.target`` attaches to.

        Multi-target: the target's own map, the one the fuzzer reads.
        """
        shm = self.shm_cov
        if self.multi_targets:
            shm = self._target_shm_covs.get(self.target, shm)
        return shm.env_id if shm else None

    def _attach_backoff(self) -> None:
        """--respawn-backoff: one pacer per respawning runner, decided once."""
        if self._respawn_backoff_on is not Switch.ON:
            return

        inproc = tuple(self._target_runners.values()) or (self._inprocess_runner,)
        for runner in (self._persistent_runner, self._forkserver, *inproc):
            if runner is not None:
                runner.attach_backoff(RespawnBackoff())

    def _init_target_runners(self) -> None:
        """Multi-target .so: one in-process runner per target.

        A single runner ran target 0 on every exec; each target needs its
        own loaded .so attached to its own map.
        """
        base = self._inprocess_runner
        if base is None or len(self.multi_targets or ()) < 2:
            return

        probed = base.function_name == self._probe_so_function(self.target)
        runners = {self.target: base}
        for t in self.multi_targets:
            if t in runners:
                continue
            func = self._probe_so_function(t) if probed else base.function_name
            shm = self._target_shm_covs.get(t, self.shm_cov)
            runners[t] = base.sibling(t, func, shm.env_id if shm else None)
        self._target_runners = MappingProxyType(runners)
        base.claim_signals()  # the last .so loaded owns them

    def _set_target(self, target: str) -> None:
        """Make *target* active; its in-process runner follows it."""
        self.target = target
        runner = self._target_runners.get(target)
        if runner is None or runner is self._inprocess_runner:
            return

        # One process, one set of signal handlers: hand them over.
        self._inprocess_runner.release_signals()
        runner.claim_signals()
        self._inprocess_runner = runner

    def _install_antifuzz_evade(self) -> None:
        """Add the AntiFuzz-evasion preload to the target env (§4.2/§4.3).

        Placed after any ASAN runtime so ASAN keeps its required first slot.
        No-op unless --antifuzz-evade is set; best-effort if the shim cannot
        build.
        """
        if not self._antifuzz_evade:
            return

        # LD_PRELOAD only reaches processes spawned after this; the in-process
        # host (and its loader) already runs without it.
        if self._inprocess_runner is not None:
            print("[!] --antifuzz-evade: no effect in in-process mode; ignored")
            return

        from fuzzer_tool.adapters.evade_shim import evade_ld_preload

        updated = evade_ld_preload(os.environ.get("LD_PRELOAD", ""))
        if updated is None:
            print("[!] --antifuzz-evade: shim did not build; continuing without it")
            return

        os.environ["LD_PRELOAD"] = updated
        # _clean_env(None) caches os.environ; a pre-install snapshot would drop the shim.
        reset_env_cache()
        print("[*] AntiFuzz evasion: self-ptrace faked, input delays dropped (LD_PRELOAD)")

    def _export_input_env(self) -> None:
        """-F input in memory (wtf fshooks port); publish its path and alias.

        Every backend inherits os.environ: spawn copies it, the loader and
        in-process loads read it. Rolled back by ``_restore_environ()``.
        """
        if not self.file_mode:
            return
        self._input_file = MemfdInput()
        os.environ[INPUT_PATH_ENV] = self._input_file.path
        if self.input_alias:
            os.environ[ALIAS_ENV] = self.input_alias

    def _setup_forkserver(self) -> None:
        """Start the C fuzz_loader for the default (spawn-per-exec) path.

        Replaces `run_target_fast`'s posix_spawn + ELF load + dynamic linker
        + libc init per execution with a fork+exec from an already-loaded
        process. The loader is spawned holding __AFL_SHM_ID / AFL_MAP_SIZE,
        so its children attach to the fuzzer's own coverage segment through
        afl_shim.c's constructor — no bitmap is round-tripped.

        Only claims the exact set of runs `run_target_fast` handles today:
        every other mode either owns the child itself (in-process,
        persistent, ptrace) or needs per-execution setup the
        loader's environment is fixed against (cmplog's file sink truncates
        its log per run; the FIFO sink is run-invariant, and the shim zeroes
        its counters before forking; target_args without -F are ignored by
        the spawn path too; multi-target needs more than one binary).
        -F runs here too: the input is a memfd with one path for every exec,
        so the argv template (``{file}``) is fixed at exec.
        """
        if (
            self._inprocess_runner
            or self._persistent_runner
            or self.ptrace_cov
            or self.multi_targets
            or (self.target_args and not self.file_mode)
            or (self._cmplog and not self._cmplog.fifo_sink)
            or self._pt_session
            or self._lbr_session
        ):
            return

        from fuzzer_tool.adapters.forkserver import FILE_PLACEHOLDER, ForkserverRunner, mode_env

        # Persistent loop / deferred init, when the harness has the macros.
        env: dict[str, str] = mode_env(self.target)
        if self.use_coverage:
            env["AFL_MAP_SIZE"] = str(self.map_size)
        if self.shm_cov:
            env["__AFL_SHM_ID"] = self.shm_cov.env_id

        # Cmplog paths + shim preload go to the loader only. setup_env_for_run
        # would put the shim on os.environ, and every tool spawned before the
        # first exec (nm, clang) would then dump counts as the target's.
        if self._cmplog:
            env = self._cmplog.setup_env({**os.environ, **env})

        # -F: argv template, {file} -> the loader's memfd input path.
        argv = (self.target_args or [FILE_PLACEHOLDER]) if self.file_mode else None
        runner = ForkserverRunner(
            self.target,
            timeout=self.timeout,
            env=env,
            perf_counters=self._perf_counters,
            argv=argv,
            input_file=self._input_file,
        )
        if runner.start():
            self._forkserver = runner
            print(f"[*] Forkserver: fork+exec from a loaded process ({self.target})")
        else:
            log.warning("Forkserver unavailable, falling back to spawn-per-exec")

    def _setup_lbr(self) -> bool:
        """Build the sampled branch-record map and the session feeding it.

        Degrades like --intel-pt: no usable PMU leaves the configured
        backend untouched.  Unlike PT this opens on AMD and on Intel, since
        PERF_SAMPLE_BRANCH_STACK is vendor-neutral.
        """
        from fuzzer_tool.adapters.lbr_trace import DEFAULT_PERIOD, LbrSession
        from fuzzer_tool.core.branch_record import BranchCoverage

        cov = BranchCoverage()
        period = self.lbr_period or DEFAULT_PERIOD
        session = LbrSession(period=period, sink=cov)
        if not session.available:
            log.warning(
                "Branch-record sampling unavailable (no branch-stack event); "
                "coverage unchanged. Needs AMD Zen 3+ with BRS/LbrExtV2 or "
                "Intel LBR, and perf_event_paranoid low enough to sample."
            )
            self.lbr = False
            return False

        self.branch_cov = cov
        self._lbr_session = session
        # Sampled, so absence of an edge is a fact about the period, not the
        # input. Said out loud because the number looks like edge coverage.
        print(f"[*] Coverage: branch records (sampled, period={period})")
        return True

    def _setup_intel_pt(self) -> bool:
        """Build the PT coverage map and the AUX session that feeds it.

        Degrades instead of failing: a host without the PMU keeps whatever
        coverage backend was already configured, because --intel-pt is an
        additional source rather than a replacement for one.
        """
        from fuzzer_tool.adapters.pt_trace import PT_SYSFS_ROOT, PtTraceSession
        from fuzzer_tool.core.intel_pt import PtCoverage, PtMapMode

        mode = PtMapMode.EDGE if self.intel_pt_mode == "edge" else PtMapMode.BLOCK
        # Not self.map_size: that is derived from the target's instrumentation
        # via ELF symbol scanning, and a PT target has none.
        cov = PtCoverage(mode=mode)
        session = PtTraceSession(sink=cov)
        if not session.available:
            log.warning(
                "Intel PT unavailable (%s absent); coverage unchanged. "
                "PT needs an Intel CPU exposing the PMU, and most VMs do not.",
                PT_SYSFS_ROOT,
            )
            self.intel_pt = False
            return False

        self.pt_cov = cov
        self._pt_session = session
        print(f"[*] Coverage: Intel PT ({mode.value}), aux={session.aux_size >> 10} KiB")
        return True

    def _open_block_bitmap(self, target: str) -> BlockBitmapShm | None:
        """Export a guard-site bitmap sized 2x the ELF count (dlopen headroom)."""
        guards = parse_sancov_guard_count(target)
        bits = BLOCK_BITMAP_DEFAULT_BITS if guards is None else max(2 * guards, 8)
        try:
            bb = BlockBitmapShm(num_bits=bits, order=self._byte_order)
        except OSError as e:
            log.warning("Block bitmap disabled: %s", e)
            return None

        os.environ["__AFL_BLOCK_BITMAP_ID"] = bb.env_id
        return bb

    def _open_ijon(self, target: str, schedule_maxmap: int) -> IjonChannel | None:
        """Open the IJON channel; warn when the target's shim predates it."""
        from fuzzer_tool.core.elf import detect_ijon_capable

        if detect_ijon_capable(target) is False:
            print("[!] --ijon: target shim has no IJON runtime (ijon_max); rebuild it")
        return IjonChannel.open(schedule_maxmap, self._byte_order)

    def _open_c11(self, target: str) -> C11Channel | None:
        """Open the C11 channel; it needs the single-target block bitmap."""
        if self._block_bitmap is None or self._sancov_tables is None:
            print("[!] --c11: needs SHM coverage on a single target; disabled")
            return None
        return C11Channel.open(target, self._sancov_tables, self._block_bitmap.size_bytes * 8)

    def _open_vp(self, target: str, mode: ValueProfile) -> ValueProfileChannel | None:
        """Open the value-profile switch; warn when the shim cannot mark."""
        if mode is ValueProfile.OFF:
            return None
        from fuzzer_tool.core.elf import detect_vp_capable

        if detect_vp_capable(target) is False:
            print("[!] --value-profile: target shim has no value profile; rebuild with --cmplog")
        return ValueProfileChannel.open(mode, self._byte_order)

    def _vp_on_stall(self) -> None:
        """Stall engaged: --value-profile stall switches distance ids on."""
        if self._vp is not None:
            self._vp.on_stall()

    def _note_c11(self, seed: bytes) -> None:
        """Record the last exec's max locals on *seed* (--c11; 0 = unmeasured)."""
        c11 = getattr(self, "_c11", None)  # partial Fuzzers (tests) skip __init__
        if c11 is None:
            return
        meta = self.seed_meta.get(seed)
        if meta is not None:
            meta["c11"] = c11.measure(self.shm_cov.read_generation())

    def _open_sancov_tables(self) -> SancovTables:
        """Reserve the pc-table / control-flow dump path; the shim writes it."""
        tables = SancovTables()
        os.environ[SANCOV_ENV] = tables.path
        return tables

    def _setup_ptrace(self, target, deep_coverage, max_bps, fallback_hint=False):
        from fuzzer_tool.core.elf import detect_ngram_k

        cov = PtraceCoverage(
            target,
            deep_coverage=deep_coverage,
            max_bps=max_bps,
            ngram_k=detect_ngram_k(target),
        )
        if cov.bb_addrs:
            self.ptrace_cov = cov
            mode = "deep (pure decoder)" if cov.deep_coverage else "function-entry"
            print(f"[*] Coverage: {len(cov.bb_addrs)} breakpoints ({mode}), map={cov.map_size}")
        else:
            print(
                "[!] Coverage: no symbols found in ELF, "
                "coverage disabled (use -g to compile with symbols)"
            )
            if fallback_hint:
                print(
                    "[!] For closed-source binaries, use AFL++ QEMU mode: afl-qemu-trace ./target"
                )

    def _load_corpus(self):
        return self._corpus_manager.load_corpus()

    def _learn_corpus_tokens(self) -> None:
        """--corpus-tokens: repeats across the loaded corpus join the dictionary, zero execs."""
        from fuzzer_tool.core.suffix_automaton import corpus_tokens  # noqa: PLC0415

        before = len(self.dictionary)
        self._operators._add_auto_tokens(corpus_tokens(self.corpus))
        log.info("corpus-tokens: %d dictionary tokens", len(self.dictionary) - before)

    def _load_pruned_seeds_into_cuckoo(self):
        """Add all pruned seeds to the cuckoo filter at startup."""
        pruned_dir = self.corpus_dir / "seeds" / "pruned"
        count = 0
        files = pruned_dir.rglob("id_*") if pruned_dir.exists() else ()
        for fh in files:
            # Reject symlinks and paths escaping the pruned root.
            if not fh.is_file() or fh.is_symlink():
                continue
            # Use path components instead of string prefix to avoid sibling-prefix attacks.
            try:
                if not fh.is_relative_to(pruned_dir.resolve()):
                    continue
            except ValueError:
                continue
            try:
                data = fh.read_bytes()
                h = self._seed_key(data)
                self.cuckoo_seed_filter.add(h)
                count += 1
            except OSError:
                continue
        store = seed_zip.lookup(self.corpus_dir)
        for data in store.pruned() if store is not None else ():
            self.cuckoo_seed_filter.add(self._seed_key(data))
            count += 1
        if count:
            log.info("Loaded %d pruned seeds into cuckoo seed filter", count)

    def _init_seed_metadata(self):
        return self._corpus_manager.init_seed_metadata()

    def _build_strata(self, seed_arm: bool) -> None:
        """EdgeLedger at the target's ctx width; the seed arm if asked."""
        from fuzzer_tool.core import elf
        from fuzzer_tool.core.edge_ledger import EdgeLedger
        from fuzzer_tool.core.schedulers.seed_strata import Guard, StrataSeedScheduler

        target = getattr(self, "target", None)
        self._edge_ledger = EdgeLedger(elf.effective_ctx_bits(target) if target else None)
        self._warn_ctx_env_ignored(target)
        if not seed_arm:
            return

        guard = Guard(elf.sancov_guard_status(target)) if target else Guard.UNKNOWN
        self._seed_strata = StrataSeedScheduler(self._rng, self._edge_ledger, guard)
        log.info("strata enabled (guard %s, family shift %d)", guard.value, self._edge_ledger.shift)

    def _build_frontier(self, frontier_bin: str, frontier_p: float) -> None:
        """Oracle (worker thread, temp workdir) + the 'frontier' seed arm."""
        import tempfile

        from fuzzer_tool.adapters.frontier_cov import FrontierOracle
        from fuzzer_tool.core.schedulers.seed_frontier import FrontierSeedScheduler

        work = Path(tempfile.mkdtemp(prefix="fuzzer_frontier_"))
        self._frontier_oracle = FrontierOracle(Path(frontier_bin).expanduser(), work)
        self._seed_frontier = FrontierSeedScheduler(
            self._rng, self._frontier_oracle, p_frontier=frontier_p
        )
        log.info("frontier seed arm enabled (%s)", frontier_bin)

    def _frontier_observe(self, seed: bytes) -> None:
        """Queue a corpus seed for frontier measurement; no-op when off."""
        oracle = getattr(self, "_frontier_oracle", None)
        if oracle is not None:
            oracle.submit(self._seed_key(seed), seed)

    def _strata_observe(self, seed: bytes, edges) -> None:
        """Mirror one record_edges call into the ledger; credit the strata pick."""
        # getattr: __new__-built test fuzzers reach record_edges without __init__.
        led = getattr(self, "_edge_ledger", None)
        if led is None or not edges or isinstance(edges, bytes | bytearray):
            return

        key = self._seed_key(seed)
        self._strata_bytes[key] = seed
        nov = led.observe(key, frozenset(edges))
        if self._seed_strata is not None and nov.families:
            self._seed_strata.credit(nov.families, key)

    def _strata_set_stability(self, jaccard: float) -> None:
        """Edge id probe verdict -> ledger trust (F1: moving ids -> family resolution)."""
        from fuzzer_tool.core.edge_ledger import Trust

        if self._edge_ledger is not None:
            self._edge_ledger.set_trust(Trust.STABLE if jaccard == 1.0 else Trust.UNSTABLE)

    def _strata_stratum(self, seed: bytes) -> int | None:
        """op_strata's stratum: the strata arm's phi for its own pick, else the rarest family."""
        led = self._edge_ledger
        if led is None:
            return None

        key = self._seed_key(seed)
        arm = self._seed_strata
        if arm is not None and arm.last_phi is not None and arm.last_key == key:
            return arm.last_phi
        return led.rarest_family(key)

    def _save_strata(self) -> None:
        if self._edge_ledger is None:
            return
        state = {"ledger": self._edge_ledger.to_dict(), "bytes": dict(self._strata_bytes)}
        if self._seed_strata is not None:
            state["seed"] = self._seed_strata.to_dict()
        self._state_store.set("strata", state)

    def _save_learned(self) -> None:
        """Persist op_credit, burn-front, PLL, WFC, dict-thompson, gravity, novelty and crash coverage for ``--resume``."""
        from fuzzer_tool.core.wfc_chunks import WFC_MUTATOR

        if self._op_credit is not None:
            self._state_store.set("op_credit", self._op_credit.to_dict())
        if self._burn_front is not None:
            self._state_store.set("burn_front", self._burn_front.to_dict())
        if getattr(self, "_pos_fractal", None) is not None:
            self._state_store.set("pos_fractal", self._pos_fractal.to_dict())
        if getattr(self, "_pos_context", None) is not None:
            self._state_store.set("pos_context", self._pos_context.to_dict())
        if getattr(self, "_pos_levy", None) is not None:
            self._state_store.set("pos_levy", self._pos_levy.to_dict())
        if getattr(self, "_pos_harmonic", None) is not None:
            self._state_store.set("pos_harmonic", self._pos_harmonic.to_dict())
        if getattr(self, "_pos_consolidated", None) is not None:
            self._state_store.set("pos_consolidated", self._pos_consolidated.to_dict())
        pll = getattr(self, "_pll", None)
        if pll is not None:
            self._state_store.set("pll", pll.save())
        if getattr(self, "_path_freq", None) is not None:
            self._state_store.set("path_freq", self._path_freq.to_dict())
        if getattr(self, "_nb_gate", None) is not None:
            nb_state = {"gate": self._nb_gate.to_dict(), "ops": self._nb_ops.names()}
            self._state_store.set("nb_gate", nb_state)
        if self._wfc_enabled:
            self._state_store.set("wfc_tables", WFC_MUTATOR.store.to_dict())
        if self._dict_picker is not None:
            self._state_store.set("dict_picker", self._dict_picker.to_dict())
        if self._gravity is not None:
            self._state_store.set("gravity", self._gravity.state_dict())
        if self._waypoints is not None:
            self._state_store.set("waypoints", self._waypoints.state_dict())
        if self._dead_verdicts is not None:
            self._state_store.set("dead_verdicts", self._dead_verdicts.state_dict())
        if self._impossible is not None:
            self._state_store.set("impossible", self._impossible.state_dict())
        self._state_store.set("novelty_hist", self._novelty_hist.to_dict())
        self._state_store.set("crash_cov", self._crash_cov.to_dict())
        if self._ijon is not None:
            self._state_store.set("ijon", self._ijon.tracker.to_dict())
        if self._seed_fess is not None:
            self._state_store.set("seed_fess", self._seed_fess.to_dict())
        if self._plateau is not None:
            self._state_store.set("plateau", self._plateau.to_dict())
        if self._lineage_exhaust:
            self._state_store.set("lineage_exhaust", self._lineage.exhaust_state())

    def _load_learned(self) -> None:
        """Restore :meth:`_save_learned` state; fresh runs reset the shared WFC tables.

        PLL is restored at analyzer activation (``_activate_pll``).
        """
        from fuzzer_tool.core.wfc_chunks import WFC_MUTATOR, WfcChunkTableStore

        # WFC_MUTATOR is process-global: without the reset a second campaign
        # in one process would inherit the first one's tables.
        if not self.resume:
            WFC_MUTATOR.store = WfcChunkTableStore()
            return

        if self._op_credit is not None:
            self._op_credit.from_dict(self._state_store.get("op_credit", {}))
        if self._burn_front is not None:
            self._burn_front.from_dict(self._state_store.get("burn_front", {}))
        if getattr(self, "_pos_fractal", None) is not None:
            self._pos_fractal.from_dict(self._state_store.get("pos_fractal", {}))
        if getattr(self, "_pos_context", None) is not None:
            self._pos_context.from_dict(self._state_store.get("pos_context", {}))
        if getattr(self, "_pos_levy", None) is not None:
            self._pos_levy.from_dict(self._state_store.get("pos_levy", {}))
        if getattr(self, "_pos_harmonic", None) is not None:
            self._pos_harmonic.from_dict(self._state_store.get("pos_harmonic", {}))
        if getattr(self, "_pos_consolidated", None) is not None:
            self._pos_consolidated.from_dict(self._state_store.get("pos_consolidated", {}))
        if self._wfc_enabled:
            WFC_MUTATOR.store.from_dict(self._state_store.get("wfc_tables", {}))
        if self._dict_picker is not None:
            self._dict_picker.from_dict(self._state_store.get("dict_picker", {}))
        if self._gravity is not None:
            self._gravity.load_state_dict(self._state_store.get("gravity", {}))
        if self._waypoints is not None:
            self._waypoints.load_state_dict(self._state_store.get("waypoints", {}))
        self._novelty_hist.from_dict(self._state_store.get("novelty_hist", {}))
        self._crash_cov.from_dict(self._state_store.get("crash_cov", {}))
        if self._ijon is not None:
            by_key = {key16(s): s for s in self.corpus}
            self._ijon.tracker.from_dict(self._state_store.get("ijon", {}), by_key.get)
        if self._seed_fess is not None:
            self._seed_fess.from_dict(self._state_store.get("seed_fess", {}))
        if self._plateau is not None:
            self._plateau = PlateauGroups.from_dict(self._state_store.get("plateau", {}))
        if self._lineage_exhaust:
            self._lineage.load_exhaust(
                self._state_store.get("lineage_exhaust", {}), self._lineage_backtrack_min_fuzz
            )

    def _load_strata(self) -> None:
        """Restore ledger + seed arm on resume; malformed payloads start fresh."""
        from fuzzer_tool.core.edge_ledger import EdgeLedger
        from fuzzer_tool.core.schedulers.seed_strata import StrataSeedScheduler

        data = self._state_store.get("strata")
        if not self.resume or data is None:
            return
        try:
            ledger = EdgeLedger.from_dict(data["ledger"])
            arm = self._seed_strata
            if arm is not None and "seed" in data:
                arm = StrataSeedScheduler.from_dict(data["seed"], self._rng, ledger, arm._guard)
        except (KeyError, TypeError, ValueError) as e:
            log.warning("strata state unreadable, starting fresh: %s", e)
            return
        self._edge_ledger = ledger
        self._seed_strata = arm
        self._strata_bytes = dict(data.get("bytes", {}))
        print(
            f"[*] Strata: loaded ledger ({ledger.n_seeds} seeds, {len(ledger.frontier())} frontier)"
        )

    def _seed_residual_outcomes(self) -> dict[str, float]:
        """Seed key -> edges its descendants found: the falsification log's outcome.

        Read only by ``ResidualSeedScheduler.falsification`` at refit; never by the score.
        """
        return {
            self._seed_key(d): float(m.get("coverage_edges", 0)) for d, m in self.seed_meta.items()
        }

    def _record_seed_os_arms(self, parent: bytes, success: bool, weight: float) -> None:
        """Feed one corpus parent's outcome to every enabled OS / network seed arm.

        Parents outside the corpus (Markov-generated inputs, standalone-QEA
        collapses that live only in seed_meta) are skipped: they are never
        candidates, and each would leave a permanent ledger entry.

        Off-policy like the canary feed: every arm sees every parent, whichever
        strategy picked it, since MLFQ demotion, CoDel staleness and AIMD
        windows are properties of the seed, not of the picker.
        """
        if not self._seed_os_arms or not self._in_corpus(parent):
            return

        key = self._seed_key(parent)
        for arm in self._seed_os_arms:
            arm.record(key, success=success, weight=weight)

    def _record_lineage_exhaust(self, parent: bytes, novelty: Novelty) -> None:
        """Feed one round of *parent* to the lineage exhaustion counters (--lineage-exhaust)."""
        self._lineage.record_fuzz(self._seed_key(parent), novelty, self._lineage_backtrack_min_fuzz)

    def _record_seed_floor_arms(self, parent: bytes, success: bool, weight: float) -> None:
        """Feed one corpus parent's outcome to the canary / round-robin / DRR seed arms.

        Same guard as _record_seed_os_arms: a parent outside the corpus is
        never a candidate, and none of the three trims its ledger.
        """
        arms = self._seed_floor_arms
        if not arms or not self._in_corpus(parent):
            return

        key = self._seed_key(parent)
        for arm in arms:
            arm.record(key, success=success, weight=weight)

    def _fess_note_edges(self, parent: bytes, edges) -> None:
        """--fess-cell-novelty: this exec's edges to the FESS arm, before its record()."""
        if not self._in_corpus(parent):
            return
        self._seed_fess.observe_edges(self._seed_key(parent), edges)

    def _fess_seed_edges(self, key: str):
        """A seed's own edges (absorbed uncredited into its FESS cell)."""
        tracker = getattr(self, "_edge_tracker", None)
        return tracker.attributed_edges(key) if tracker is not None else ()

    def _in_corpus(self, parent: bytes) -> bool:
        """Live-corpus membership of *parent*, memoized across its executions.

        Checked against the seed picker's cached key map (rebuilt only on
        corpus change), not ``seed_meta``. A hit is memoized with the slot it
        sits in and re-validated by identity, O(1): an in-place replacement
        (trim) or a rebuilt list misses. A miss is never memoized, so a
        parent admitted mid-pick is seen.
        """
        corpus = self.corpus
        memo = self._parent_memo
        if memo is not None and memo[0] is parent and memo[1] is corpus:
            slot = memo[2]
            if slot < len(corpus) and corpus[slot] is memo[3]:
                return True

        key_to_seed, _ = self._seed_picker._corpus_keys()
        seed = key_to_seed.get(self._seed_key(parent))
        if seed is None:
            self._parent_memo = None
            return False

        slot = corpus.index(seed)
        self._parent_memo = (parent, corpus, slot, corpus[slot])
        return True

    def _saliency_trusted(self) -> bool:
        """The matrix arms' preflight gate, shared: unstable edge ids make every label noise.

        Uses the substrate's verdict when one exists (it is fed the F1 stability probe);
        otherwise the same ``coverage_trust`` decision, refreshed by the probe below.
        """
        sub = self._matrix_substrate
        return sub.trusted if sub is not None else self._saliency_trust[0]

    def _saliency_samples(self) -> list[tuple[bytes, set[int]]]:
        """(seed, its edges) for the newest corpus entries: the saliency net's training set."""
        edges_of = self._edge_tracker.seed_edges
        out = []
        for d in self.corpus[-1024:]:
            e = edges_of.get(self._seed_key(d))
            if e:
                out.append((d, e))
        return out

    def _seed_key(self, data: bytes) -> str:
        """Return content hash for *data*."""
        return self._corpus_manager.seed_key(data)

    def _doppler_key(self, seed_key: str) -> str:
        """Doppler frame key: SHM edge ids are per target, so namespace them.

        Multi-target: ``"a.bin\0<hash>"`` and ``"b.bin\0<hash>"`` are two
        frames; mixing them would merge unrelated edges sharing an id.
        """
        if not self.multi_targets:
            return seed_key
        return f"{self.target}\0{seed_key}"

    def _boost_corpus_sizes(self) -> None:
        """Resize each corpus seed to a target size drawn from N(boost_mean, boost_std),
        clamped to [1, corpus_boost]. Target sizes are shuffled to avoid ordering bias
        (e.g. all small seeds paired with small targets)."""
        if not self._corpus_boost:
            return
        n = len(self.corpus)
        if n == 0:
            return
        mean = self._boost_mean if self._boost_mean is not None else self._corpus_boost / 2.0
        std = self._boost_std if self._boost_std is not None else self._corpus_boost / 6.0
        std = max(std, 1.0)
        target_sizes = [
            max(1, min(int(self._rng.gauss(mean, std)), self._corpus_boost)) for _ in range(n)
        ]
        self._rng.shuffle(target_sizes)
        self.corpus = [
            self._resize_seed(s, t) for s, t in zip(self.corpus, target_sizes, strict=False)
        ]

    def _apply_seed_transforms(self) -> None:
        """Apply skip/truncate/slide transforms to the loaded corpus.

        If any transform flag is set, seeds are not used as-is. The order is:
        skip -> truncate -> slide. Sliding replaces each seed with a set of
        fixed-size windows.
        """
        if not self.corpus:
            return
        if not (self._seed_skip_size or self._seed_truncate_size or self._seed_slide_size):
            return

        original = list(self.corpus)
        transformed: list[bytes] = []
        # None means "uncapped" (0, or slide disabled) — every `cap is not
        # None` check below is then simply skipped.
        cap = (
            self._seed_slide_max_seeds
            if self._seed_slide_size and self._seed_slide_max_seeds
            else None
        )

        for seed in original:
            if cap is not None and len(transformed) >= cap:
                break
            if self._seed_skip_size and len(seed) > self._seed_skip_size:
                continue
            if self._seed_slide_size:
                _slide_windows(seed, max(1, self._seed_slide_size), transformed, cap)
                continue
            if self._seed_truncate_size and len(seed) > self._seed_truncate_size:
                seed = seed[: self._seed_truncate_size]
            transformed.append(seed)

        self.corpus = transformed

    def _resize_seed(self, seed: bytes, target_size: int) -> bytes:
        """Truncate or pad *seed* to *target_size* bytes.

        Padding modes (controlled by ``self._boost_pad``):
          * repeat — cycle the existing bytes (AFL-style, default)
          * zero   — zero-pad
          * random — fill with random bytes
        """
        if len(seed) == target_size:
            return seed
        if len(seed) > target_size:
            return seed[:target_size]
        need = target_size - len(seed)
        if self._boost_pad == "zero":
            return seed + b"\x00" * need
        if self._boost_pad == "random":
            return seed + bytes(self._rng.randrange(256) for _ in range(need))
        # "repeat" (default): AFL-style cyclic padding
        if len(seed) == 0:
            return b"\x00" * target_size
        repeats = (need // len(seed)) + 1
        return seed + (seed * repeats)[:need]

    def _save_state(self):
        return self._corpus_manager.save_state()

    def _load_state(self):
        return self._corpus_manager.load_state()

    def _selection_distribution(self) -> dict[str, float] | None:
        """Return the active scheduler's last normalised selection distribution.

        Returns None when the scheduler has none to give. That is the common
        case and not a failure: the UCB family selects by deterministic argmax,
        so there is no distribution to report, and a fabricated uniform one
        would make the work functional a function of trajectory length alone
        (W = L*log(L)) while still being labelled an entropy.

        A scheduler opts in by exposing ``last_selection_probs()`` returning a
        mapping over the operators it was offered, normalised to 1. ``exp3`` is
        the one that does today -- it already keeps that mixture for its own
        importance-weighted estimator.
        """
        for attr in _SELECTION_PROB_SOURCES:
            sched = getattr(self, attr, None)
            getter = getattr(sched, "last_selection_probs", None)
            if getter is None:
                continue
            try:
                probs = getter()
            except Exception:
                continue
            if not probs:
                continue
            total = sum(probs.values())
            if total <= 0 or not math.isfinite(total):
                continue
            # Normalise defensively: the identity needs a probability vector,
            # and a scheduler that drifts off 1.0 would bias the estimate
            # silently rather than loudly.
            return {k: v / total for k, v in probs.items()}
        return None

    def _record_fluctuation_observation(
        self, outcome: str, hit_edges: set[int] | None = None
    ) -> None:
        """Ingest the current round's operator trajectory into the fluctuation tracker.

        *hit_edges* defaults to the live edge set, read only when the tracker
        is on: built eagerly it cost a ~10k-id set per exec on FFmpeg.
        """
        f = self._fluctuation
        if f is None or not self._last_ops_used:
            return
        if hit_edges is None:
            hit_edges = self._get_current_edge_set()
        # `self._operators._available` used to be consulted here. It is not an
        # attribute of the operators service and never was, so the hasattr
        # guard always fell through to the trajectory itself, every step got
        # probability 1/L, and the recorded work was exactly L*log(L) -- a
        # function of the mutation-stack depth carrying no operator, scheduler
        # or coverage information. Measured on a live run: 5,697 samples, 7
        # distinct values, all n*log(n). See the thermo handover, P2-T4.
        dist = self._selection_distribution()
        ops = tuple(self._last_ops_used)
        if dist is None:
            probs = tuple(1.0 / max(len(ops), 1) for _ in ops)
            probs_are_true = False
        else:
            probs = tuple(dist.get(op, 0.0) for op in ops)
            # A missing operator means the distribution does not cover the
            # trajectory, so it is not the law the trajectory was drawn from.
            probs_are_true = all(p > 0.0 for p in probs)
        from fuzzer_tool.core.analyzers.analyzer_fluctuation import TrajectoryRecord

        record = TrajectoryRecord(
            ops=ops,
            probs=probs,
            outcome=outcome,
            hit_edges=frozenset(hit_edges),
            new_edges=self._last_new_edge_count,
            probs_are_true=probs_are_true,
        )
        f.observe(record)

    def _bind_katz(self, schedule: str, elo, branch_arm) -> None:
        """Bind Katz work to its consumers, once (Hard Rule 57).

        The channel stays built (resume contract, saved state), but a default
        run never reads Katz: per-exec observe() feeds only the katz power
        schedule and Elo's katz/branch seed arms; katz_energy only the
        schedule. Unconsumed, they were ~9% of fuzz_one on fuzzgoat. Bound
        before _load_corpus(), so consumers see the initial seeds too.
        """
        ch = self._katz_channel
        katz_schedule = schedule == "katz"
        fed = ch is not None and (katz_schedule or bool(elo) or bool(branch_arm))
        self._katz_feed = ch if fed else None
        self._katz_energy_of = ch.seed_energy if ch is not None and katz_schedule else None

    def _retain_katz(self) -> None:
        """Fold Katz masks of seeds no longer in the corpus into one union."""
        ch = self._katz_channel
        # Cheap gate: hash the corpus only when some mask has no live seed.
        if ch is None or ch.seed_masks <= len(self.corpus):
            return
        ch.retain({self._seed_key(d) for d in self.corpus})

    def _run_target(self, data: bytes):
        t0 = time.perf_counter_ns()
        result = self._runner.run_target(data)
        self._exec_timer.add_target(time.perf_counter_ns() - t0)
        if self._hw_instr_limit:
            result = self._instr_verdict(result)

        # Shim health, inlined: this runs on every execution. Empty stderr
        # short-circuits; counters are read once per SHIM_HEALTH_PERIOD.
        stderr = result[1]
        if stderr and isinstance(stderr, str) and SHIM_STDERR_TAG in stderr:
            self._warn_shim(self._shim_watch.stderr(stderr))
        self._shim_countdown -= 1
        if self._shim_countdown <= 0:
            self._shim_countdown = SHIM_HEALTH_PERIOD
            self._read_shim_counters()
        return result

    def _instr_verdict(self, result: tuple[int, str]) -> tuple[int, str]:
        """--hw-instr-limit: a clean run past the budget is a hang (rc -1).

        Deterministic, unlike wall time: the same input gets the same
        verdict on a loaded box. Crashes keep their rc.
        """
        rc, err = result
        if rc < 0 or self._last_perf_deltas.get("instructions", 0) <= self._hw_instr_limit:
            return result
        return -1, err

    def _init_shim_watch(self) -> None:
        """Per-run shim health state: issue dedup and the counter-read clock.

        The countdown replaces a per-exec ``cadence.due()`` call with one
        decrement, keeping the hot path at the cost of an int compare.
        """
        self._shim_watch = ShimWatch()
        # Last __afl_shim_health() snapshot; the stats line reuses it.
        self._shim_counters: tuple[int, ...] | None = None
        phase = phase_of("fuzzer.shim_health", SHIM_HEALTH_PERIOD)
        self._shim_countdown = (SHIM_HEALTH_PERIOD - phase) or SHIM_HEALTH_PERIOD

    def _read_shim_counters(self) -> None:
        """Warn on counters that turned bad (direct in-process mode only)."""
        runner = getattr(self, "_inprocess_runner", None)
        counters = runner.shim_health() if runner is not None else None
        if counters is None:
            return

        self._shim_counters = counters
        attach = Attach.EXPECTED if self.use_coverage else Attach.NOT_EXPECTED
        self._warn_shim(self._shim_watch.counters(counters, attach))

    def _warn_shim(self, issues: list[str]) -> None:
        for msg in issues:
            log.warning("shim health: %s", msg)
            print(f"[!] WARNING: shim health: {msg}")

    def _probe_raw_speed(self) -> float:
        """Target-only eps over evenly spaced corpus seeds.

        Real inputs, not a constant: ffmpeg rejects 64 zero bytes in
        0.15 ms (2,148 eps) but averages 2.13 ms (469 eps) on its corpus.
        """
        # seeds/timeouts/ entries run to the full timeout: sampling them
        # reports the timeout, not the target (2 eps on a 40%-timeouts corpus).
        corpus = without_timeout_seeds(self.corpus, self.corpus_dir)
        n = min(RAW_PROBE_MAX, max(RAW_PROBE_MIN, len(corpus) // 10 + 1))
        if corpus:
            step = max(1, len(corpus) // n)
            inputs = [corpus[i] for i in range(0, len(corpus), step)][:n]
        else:
            inputs = [RAW_PROBE_FALLBACK] * n

        t0 = time.perf_counter()
        for data in inputs:
            self._run_target(data)
        elapsed = time.perf_counter() - t0
        return len(inputs) / elapsed if elapsed > 0 else 0.0

    def _shim_self_test(self, targets: list[str]) -> None:
        """One execution per instrumented target before fuzzing.

        Catches what no static check can: a shim that attached nothing (bad
        segment, wrong size, foreign environment) in any execution mode.
        The stderr of the execution goes through _run_target's scan.
        """
        attach = Attach.EXPECTED if self.use_coverage else Attach.NOT_EXPECTED
        active = self.target
        failed = 0
        try:
            for t in targets:
                self._set_target(t)
                shm = (
                    self._target_shm_covs.get(t, self.shm_cov)
                    if self.multi_targets
                    else self.shm_cov
                )
                if shm is not None:
                    shm.reset_edge_map()
                self._run_target(SELF_TEST_INPUT)
                edges = len(shm.get_edge_ids()) if shm is not None else None
                issues = self_test_issues(t, edges, attach)
                failed += bool(issues)
                self._warn_shim(issues)
        finally:
            self._set_target(active)

        self._read_shim_counters()
        if targets and not failed:
            print(f"[*] Shim self-test: {len(targets)} target(s) OK")

    def _check_target_shims(self, targets: list[str]) -> None:
        """Static shim checks for each target of a multi-target run."""
        for t in targets:
            self._check_shm_layout(t)
            self._warn_stale_shim(t)

    def _check_differential(self, data: bytes):
        """Run data on differential target and track divergence.

        Both levels of the comparison run off one execution pair. The per-input
        verdict is logged; the observations behind it feed the statistical
        drift tracker.

        This used to call diff_run(), which returns only the verdict, and then
        record constants -- ``record(0, "", 0, "", ...)``. Both counters filled
        with the same single category, so KL(B || A) was 0 by construction and
        drift could never be detected. The comment claimed "diff_run already
        logs", which it does not; the verdict was dropped too.
        """
        if not self._diff_tracker or not self._diff_target:
            return
        from fuzzer_tool.services.differential import diff_run_detailed

        outcome = diff_run_detailed(self.target, self._diff_target, data)
        if outcome.diverged:
            log.warning("Differential divergence: %s", outcome.description)
            self._diff_divergences += 1

        was_drifting = self._diff_tracker.drift_detected
        self._diff_tracker.record(
            outcome.rc_a,
            outcome.stderr_a,
            outcome.rc_b,
            outcome.stderr_b,
            outcome.time_a,
            outcome.time_b,
        )
        # Report on the transition only. The tracker recomputes every 10 inputs
        # and stays latched once it trips, so logging on the flag itself would
        # emit the same line for the rest of the campaign.
        if self._diff_tracker.drift_detected and not was_drifting:
            log.warning(
                "Differential drift detected after %d inputs: %s",
                self._diff_tracker.total_inputs,
                self._diff_tracker.drift_description,
            )

    def _ptrace_handle_breakpoint(self, pid: int, libc, cov: PtraceCoverage, regs_buf):
        return self._runner._ptrace_handle_breakpoint(pid, libc, cov, regs_buf)

    def _run_target_ptrace(self, data: bytes):
        return self._runner._run_target_ptrace(data)

    def _is_interesting(self, returncode: int, stderr: str):
        return self._runner.is_interesting(returncode, stderr)

    def _is_crash(self, returncode: int, stderr: str):
        return self._runner.is_crash(returncode, stderr)

    def _confirm_hang(self, data: bytes):
        return self._runner.confirm_hang(data)

    def mutate(self, data: bytes):
        return self._operators.mutate(data)

    def _dedup_mutate(self, data: bytes) -> bytes:
        """Mutate *data*, re-rolling mutants the exec bloom has already seen.

        A hit means the mutant was almost certainly executed before, so the
        exec would buy no coverage and no bandit signal.  Re-rolling is close
        to free: ``mutate()`` costs ~2 orders of magnitude less than a target
        run.  After ``EXEC_DEDUP_RETRIES`` consecutive hits the last mutant is
        executed anyway, so a saturated filter degrades to the old behaviour
        rather than spinning.

        A bloom false positive (rate 1e-3) discards a genuinely novel mutant.
        That is harmless — it stays reachable on later iterations — and the
        filter never yields a false negative, so nothing already executed
        slips through as new.

        A mutant byte-identical to its parent is a repeat too: the parent
        already ran. Compared directly (exact, early-exit), not via the bloom.

        With --cuckoo-seed-filter, a mutant re-creating a pruned seed is a
        repeat (prevents re-discovery). A pruned *parent* is mutated
        normally: it is in the live corpus, so a later decision (recovery,
        re-admission) overrode the prune; returning it unmutated executed
        the parent verbatim.
        """
        mutated = self.mutate(data)
        for _ in range(EXEC_DEDUP_RETRIES):
            # A TCP seed is an explicit input: never re-rolled (that dropped it
            # unrun, and the re-roll popped the next one), even if a repeat.
            if _is_tcp_seed(self, mutated) or not self._is_repeat(mutated, data):
                return mutated
            self._dedup_hits += 1
            mutated = self.mutate(data)
        self._dedup_gaveup += 1
        if _is_tcp_seed(self, mutated):
            return mutated
        return self._avoid_pruned(mutated, data)

    def _gated_mutate(self, data: bytes) -> bytes:
        """--exec-gate nb: ``_dedup_mutate``, re-rolling mutants the gate scores dead.

        Bound over ``_dedup_mutate`` at activation. Same budget as the exec
        dedup: after ``EXEC_DEDUP_RETRIES`` skips the next mutant runs anyway.
        """
        gate = self._nb_gate
        for _ in range(EXEC_DEDUP_RETRIES):
            mutated = self._dedup_raw(data)
            feats = self._nb_feats = self._nb_features(data)
            if feats is None or gate.admit(feats):
                return mutated

        mutated = self._dedup_raw(data)
        self._nb_feats = self._nb_features(data)
        return mutated

    def _nb_features(self, data: bytes) -> tuple[int, int, int] | None:
        """(last op, position bucket, size bucket); None when no op drew the mutant."""
        ops = self._last_ops_used
        if not ops:
            return None
        size = len(data)
        return (
            self._nb_ops.of(ops[-1]),
            pos_bucket(self._last_mutation_offset, size),
            size_bucket(size),
        )

    def _unmutated_coverage(self, data: bytes) -> tuple[bool, list]:
        """(has new coverage, edge ids) of the run that just executed *data*.

        Confirmation rerun as in seed calibration. No SHM coverage: (False, []),
        so a target without the shim admits nothing in --tcp-mode direct.
        """
        if not self.use_coverage or not self.shm_cov:
            return False, []
        has_new, edge_ids = self.shm_cov.is_new_coverage_with_edges()
        return self._confirm_new_coverage(data, self.shm_cov, has_new, edge_ids)

    def _record_direct_edges(self, data: bytes, edge_ids) -> int:
        """Record an admitted --tcp-mode direct seed's edges; returns how many were new."""
        shm = self.shm_cov
        path_hash = shm.read_path_hash() or shm.compute_path_hash_from_edges(edge_ids)
        new = self._edge_tracker.record_edges(
            self._seed_key(data),
            edge_ids,
            target_name="",
            hit_counts=self._only_confirmed(shm.get_edge_counts()),
            stack_depth=shm.read_stack_depth(),
            path_hash=path_hash,
        )
        self._last_new_edge_count = len(new)
        return len(new)

    def _report_tcp_seeds(self) -> None:
        """Exit line: every received seed is ran, or still queued (unrun); drops counted."""
        inbox = self._tcp_inbox
        if inbox is None:
            return
        print(
            f"[*] TCP seeds: received {inbox.received}, ran {self._tcp_ran}, "
            f"dropped {inbox.dropped}, unrun {inbox.pending}"
        )

    def _avoid_pruned(self, mutated: bytes, data: bytes) -> bytes:
        """Replace a give-up mutant that is itself a pruned seed.

        The give-up path hands its last mutant to the target anyway,
        but the cuckoo filter keeps pruned seeds out of the exec
        stream and that promise outranks the bound: executing a pruned
        seed (the parent itself after a no-op round, or any other
        pruned key) re-discovers exactly what the filter tracks.

        A recovered seed is exempt (it is live again, so its own key
        is not a pruned seed any more) and so is every mutant the
        filter does not hold: there the give-up is just a wasted exec,
        which is the bound the re-roll budget documents.

        A negative-bloom member is moved off the same way: the filter
        is the user's list of inputs never to execute.
        """
        neg_bloom = getattr(self, "_neg_bloom", None)
        if neg_bloom is not None and neg_bloom.query_bytes(bytes(mutated)):
            return self._operators.force_change(mutated, data)

        if self.cuckoo_seed_filter is None:
            return mutated
        h = self._seed_key(mutated)
        if h in self._cuckoo_recovered or not self.cuckoo_seed_filter.contains(h):
            return mutated
        return self._operators.force_change(mutated, data)

    def _is_repeat(self, mutated, data: bytes) -> bool:
        """True when executing *mutated* would re-run a known input."""
        # Negative bloom: user-provided filter of known inputs. Checked
        # before anything else; independent of --no-dedup-execs.
        # Its digest is reused by a bloom exec filter: one SHA-256 per mutant.
        digest = None
        neg_bloom = getattr(self, "_neg_bloom", None)
        if neg_bloom is not None:
            digest = BloomFilter.digest_bytes(bytes(mutated))
            if neg_bloom.query_digest(digest):
                self._neg_bloom_hits += 1
                return True

        # Pruned seed: own opt-in, independent of --no-dedup-execs.
        if self.cuckoo_seed_filter is not None:
            h = self._seed_key(mutated)
            if self.cuckoo_seed_filter.contains(h) and h not in self._cuckoo_recovered:
                return True

        # Mutant ring (core/mutant_dedup.py): these exact bytes already ran
        # from this exact parent and bought nothing. Own opt-in, independent
        # of --no-dedup-execs (same posture as the two filters above).
        ring = getattr(self, "_mutant_dedup", None)
        if ring is not None and ring.is_repeat(data, bytes(mutated)):
            self._mutant_dedup_hits += 1
            return True

        if not self._dedup_execs:
            return False

        # Parent identity: exact; keeps the parent out of the bloom.
        if mutated == data:
            return True
        if not self._orbit_specs:
            if digest is not None and isinstance(self._exec_bloom, BloomFilter):
                return self._exec_bloom.update_digest(digest, reset_on_full=True)
            return self._exec_bloom.update_bytes(bytes(mutated), reset_on_full=True)

        # Orbit mode: same orbit as the parent, or as a past mutant, is a repeat.
        raw = bytes(mutated)
        key = canonical(raw, self._orbit_specs)
        if key == canonical(bytes(data), self._orbit_specs):
            return _orbit_skip(self, True, key != raw)
        seen = self._exec_bloom.update_bytes(key, reset_on_full=True)
        return _orbit_skip(self, seen, key != raw)

    def _seed_entropy_pct(self, seed: bytes, meta: dict | None) -> float:
        """Byte entropy of ``seed`` on the 0-100 scale, memoised in seed_meta.

        Entropy is a pure function of the seed bytes and seeds are immutable,
        so this is computed once per seed and cached alongside ``input_size``.
        Caching in ``seed_meta`` rather than a companion dict is deliberate:
        ``seed_meta`` is already rebuilt from survivors when the corpus is
        pruned (corpus_manager._maybe_prune), so the cache cannot outlive its
        seed. A separate seed-keyed map would need its own eviction and is
        exactly the shape that has leaked stale entries here before.
        """
        if meta is None:
            return byte_entropy_pct(seed)
        cached = meta.get("input_entropy")
        if cached is None:
            cached = byte_entropy_pct(seed)
            meta["input_entropy"] = cached
        return cached

    def _cost_adjusted_weight(self, op: str, base_weight: float) -> float:
        """Scale a bandit reward by the inverse of what the round cost.

        Converts "edges per selection" into an "edges per unit time"
        proxy. The unit of time is one iteration, and an iteration pays the
        target execution whichever operator ran, so the ratio is

            (t_exec + median_op_cost) / (t_exec + this_op_cost)

        with t_exec the median execution time. An operator costing the
        median is unaffected (1.0); an expensive one (gradient_descent,
        condstmt_solve, path_negate, crc_learn, ~ms-s) is penalized in
        proportion to how many ordinary iterations fit in its budget; a
        cheap one gains only the time it actually saves, which next to the
        execution is little.

        This used to be median_op_cost / this_op_cost, with t_exec left
        out. _op_time_ema times the operator call alone, so a 1us operator
        was paid 10x the reward of a 10us one for a difference of 9us
        against an execution of hundreds -- and since that ratio was
        clamped at 20, not 1, rewards reached 20 while every scheduler
        documents them as [0, 1]. The bounded scale is enforced where the
        per-op bandit rewards are built in fuzz_one; the Elo edge_counts
        caller wants proportions, not a bounded scale, and is unclamped.

        Falls back to the unscaled weight until at least a few operators
        have timing data, and clamps the ratio so a single outlier can't
        zero out the reward.
        """
        if base_weight <= 0.0 or len(self._op_time_ema) < 2:
            return base_weight
        cost = self._op_time_ema.get(op)
        if cost is None or cost <= 0.0:
            return base_weight
        costs = sorted(c for c in self._op_time_ema.values() if c > 0.0)
        if not costs:
            return base_weight
        median_cost = costs[len(costs) // 2]
        tracker = getattr(self, "_exec_time_tracker", None)
        t_exec = tracker.p50 if tracker is not None else 0.0
        ratio = (t_exec + median_cost) / (t_exec + cost)
        ratio = max(0.05, min(ratio, 20.0))
        return base_weight * ratio

    def _build_ops(self, data: bytes):
        return self._operators.build_ops(data)

    def _select_op(self, ops: list[str]):
        return self._operators.select_op(ops)

    def _select_position(self, buf: bytearray, data: bytes):
        return self._operators.select_position(buf, data)

    # ── Operator handlers ──────────────────────────────────────────────
    # Each handler: (buf, byte_idx, data) -> None (in-place) or bytes (replace buf)

    def _op_bit_flip(self, buf, byte_idx, _data):
        return self._operators._op_bit_flip(buf, byte_idx, _data)

    def _op_bit_offset_flip(self, buf, _byte_idx, _data):
        return self._operators._op_bit_offset_flip(buf, _byte_idx, _data)

    def _op_bit_offset_span(self, buf, _byte_idx, _data):
        return self._operators._op_bit_offset_span(buf, _byte_idx, _data)

    def _op_byte_flip(self, buf, byte_idx, _data):
        return self._operators._op_byte_flip(buf, byte_idx, _data)

    def _op_interesting_8(self, buf, byte_idx, _data):
        return self._operators._op_interesting_8(buf, byte_idx, _data)

    def _op_interesting_16(self, buf, _byte_idx, _data):
        return self._operators._op_interesting_16(buf, _byte_idx, _data)

    def _op_interesting_32(self, buf, _byte_idx, _data):
        return self._operators._op_interesting_32(buf, _byte_idx, _data)

    def _op_arithmetic(self, buf, _byte_idx, _data):
        return self._operators._op_arithmetic(buf, _byte_idx, _data)

    def _op_random_bytes(self, buf, _byte_idx, _data):
        return self._operators._op_random_bytes(buf, _byte_idx, _data)

    def _op_block_insert(self, buf, _byte_idx, _data):
        return self._operators._op_block_insert(buf, _byte_idx, _data)

    def _op_block_delete(self, buf, _byte_idx, _data):
        return self._operators._op_block_delete(buf, _byte_idx, _data)

    def _op_block_duplicate(self, buf, _byte_idx, _data):
        return self._operators._op_block_duplicate(buf, _byte_idx, _data)

    def _op_dict_insert(self, buf, _byte_idx, _data):
        return self._operators._op_dict_insert(buf, _byte_idx, _data)

    def _op_dict_replace(self, buf, _byte_idx, _data):
        return self._operators._op_dict_replace(buf, _byte_idx, _data)

    def _op_dict_overwrite(self, buf, _byte_idx, _data):
        return self._operators._op_dict_overwrite(buf, _byte_idx, _data)

    def _op_dict_prepend(self, buf, _byte_idx, _data):
        return self._operators._op_dict_prepend(buf, _byte_idx, _data)

    def _op_dict_append(self, buf, _byte_idx, _data):
        return self._operators._op_dict_append(buf, _byte_idx, _data)

    def _op_checksum_repair(self, buf, _byte_idx, _data):
        return self._operators._op_checksum_repair(buf, _byte_idx, _data)

    def _op_token_dup(self, buf, _byte_idx, _data):
        return self._operators._op_token_dup(buf, _byte_idx, _data)

    def _op_markov_bytes(self, buf, _byte_idx, _data):
        return self._operators._op_markov_bytes(buf, _byte_idx, _data)

    def _op_cem_bytes(self, buf, _byte_idx, _data):
        return self._operators._op_cem_bytes(buf, _byte_idx, _data)

    def _op_splice(self, buf, _byte_idx, data):
        return self._operators._op_splice(buf, _byte_idx, data)

    def _op_crossover(self, buf, _byte_idx, data):
        return self._operators._op_crossover(buf, _byte_idx, data)

    def _op_type_replace(self, buf, _byte_idx, _data):
        return self._operators._op_type_replace(buf, _byte_idx, _data)

    def _op_ascii_num(self, buf, _byte_idx, _data):
        return self._operators._op_ascii_num(buf, _byte_idx, _data)

    def _op_byte_shuffle(self, buf, _byte_idx, _data):
        return self._operators._op_byte_shuffle(buf, _byte_idx, _data)

    def _op_byte_delete(self, buf, _byte_idx, _data):
        return self._operators._op_byte_delete(buf, _byte_idx, _data)

    def _op_byte_insert(self, buf, _byte_idx, _data):
        return self._operators._op_byte_insert(buf, _byte_idx, _data)

    def _op_insert_ascii_num(self, buf, _byte_idx, _data):
        return self._operators._op_insert_ascii_num(buf, _byte_idx, _data)

    def _op_transpose_16(self, buf, _byte_idx, _data):
        return self._operators._op_transpose_16(buf, _byte_idx, _data)

    def _op_transpose_32(self, buf, _byte_idx, _data):
        return self._operators._op_transpose_32(buf, _byte_idx, _data)

    def _op_transpose_64(self, buf, _byte_idx, _data):
        return self._operators._op_transpose_64(buf, _byte_idx, _data)

    def _op_bit_transpose_8(self, buf, _byte_idx, _data):
        return self._operators._op_bit_transpose_8(buf, _byte_idx, _data)

    def _op_bit_transpose_16(self, buf, _byte_idx, _data):
        return self._operators._op_bit_transpose_16(buf, _byte_idx, _data)

    def _op_bit_transpose_32(self, buf, _byte_idx, _data):
        return self._operators._op_bit_transpose_32(buf, _byte_idx, _data)

    def _op_bit_transpose_64(self, buf, _byte_idx, _data):
        return self._operators._op_bit_transpose_64(buf, _byte_idx, _data)

    def _op_bit_swap_8(self, buf, _byte_idx, _data):
        return self._operators._op_bit_swap_8(buf, _byte_idx, _data)

    def _op_bit_swap_16(self, buf, _byte_idx, _data):
        return self._operators._op_bit_swap_16(buf, _byte_idx, _data)

    def _op_bit_swap_32(self, buf, _byte_idx, _data):
        return self._operators._op_bit_swap_32(buf, _byte_idx, _data)

    def _op_bit_swap_64(self, buf, _byte_idx, _data):
        return self._operators._op_bit_swap_64(buf, _byte_idx, _data)

    def _op_length_grow(self, buf, _byte_idx, _data):
        return self._operators._op_length_grow(buf, _byte_idx, _data)

    def _op_length_shrink(self, buf, _byte_idx, _data):
        return self._operators._op_length_shrink(buf, _byte_idx, _data)

    def _op_repeat_clone(self, buf, _byte_idx, _data):
        return self._operators._op_repeat_clone(buf, _byte_idx, _data)

    def _op_truncate(self, buf, _byte_idx, _data):
        return self._operators._op_truncate(buf, _byte_idx, _data)

    def _op_length_boundary(self, buf, _byte_idx, _data):
        return self._operators._op_length_boundary(buf, _byte_idx, _data)

    def _op_swap_regions(self, buf, _byte_idx, _data):
        return self._operators._op_swap_regions(buf, _byte_idx, _data)

    def _op_swap_bytes(self, buf, _byte_idx, _data):
        return self._operators._op_swap_bytes(buf, _byte_idx, _data)

    def _op_endianness_swap(self, buf, _byte_idx, _data):
        return self._operators._op_endianness_swap(buf, _byte_idx, _data)

    def _op_grammar_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_grammar_mutate(buf, _byte_idx, _data)

    def _op_grammar_tree_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_grammar_tree_mutate(buf, _byte_idx, _data)

    def _op_png_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_png_chunk_mutate(buf, _byte_idx, _data)

    def _op_jpeg_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_jpeg_chunk_mutate(buf, _byte_idx, _data)

    def _op_jpeg_crc_fix(self, buf, _byte_idx, _data):
        return self._operators._op_jpeg_crc_fix(buf, _byte_idx, _data)

    def _op_gzip_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_gzip_chunk_mutate(buf, _byte_idx, _data)

    def _op_bmp_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_bmp_chunk_mutate(buf, _byte_idx, _data)

    def _op_zlib_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_zlib_chunk_mutate(buf, _byte_idx, _data)

    def _op_png_crc_fix(self, buf, _byte_idx, _data):
        return self._operators._op_png_crc_fix(buf, _byte_idx, _data)

    def _op_magicyuv_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_magicyuv_chunk_mutate(buf, _byte_idx, _data)

    def _op_jpeg2000_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_jpeg2000_chunk_mutate(buf, _byte_idx, _data)

    def _op_av1_rtp_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_av1_rtp_chunk_mutate(buf, _byte_idx, _data)

    def _op_rasc_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_rasc_chunk_mutate(buf, _byte_idx, _data)

    def _op_ffconcat_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_ffconcat_chunk_mutate(buf, _byte_idx, _data)

    def _op_exif_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_exif_mutate(buf, _byte_idx, _data)

    def _op_tiff_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_tiff_chunk_mutate(buf, _byte_idx, _data)

    def _op_dvbsub_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_dvbsub_chunk_mutate(buf, _byte_idx, _data)

    def _op_cfhd_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_cfhd_chunk_mutate(buf, _byte_idx, _data)

    def _op_shorten_chunk_mutate(self, buf, _byte_idx, _data):
        return self._operators._op_shorten_chunk_mutate(buf, _byte_idx, _data)

    def _op_redqueen(self, buf, _byte_idx, data):
        return self._operators._op_redqueen(buf, _byte_idx, data)

    def _op_havoc(self, buf, _byte_idx, data):
        return self._operators._op_havoc(buf, _byte_idx, data)

    # ── Dispatch table: op name → handler method ───────────────────────
    def _build_dispatch(self):
        return self._operators.build_dispatch()

    def _havoc_mutate(self, buf: bytearray):
        return self._operators.havoc_mutate(buf)

    def _apply_single_mutation(self, buf: bytearray):
        return self._operators._apply_single_mutation(buf)

    def save_crash(self, data: bytes, returncode: int, stderr: str):
        """Save a crash and, for a novel signature, dump its core.

        Every crash path (seed replay, calibration, mutation, TCP ingest,
        trim) funnels through here, so a pass that runs outside the main loop
        cannot silently skip the dump.
        """
        crash_file = self._corpus_manager.save_crash(data, returncode, stderr)
        if crash_file and getattr(self, "save_core", False):
            if getattr(self, "_core_armed", True):
                self._dump_crash_core(data, crash_file)
            else:
                # Seed calibration still running: queue, dump once armed.
                self._deferred_cores.append((data, crash_file))
        return crash_file

    def _arm_core_dumps(self) -> None:
        """Enable OS core dumps and flush crashes queued during calibration."""
        if self._core_armed:
            return
        self._core_armed = True
        if not getattr(self, "save_core", False):
            return
        from fuzzer_tool.adapters.coredump import enable_core_dumps

        enable_core_dumps()
        print("[*] OS core dumps enabled (RLIMIT_CORE=unlimited)")
        queued, self._deferred_cores = self._deferred_cores, []
        for data, crash_file in queued:
            self._dump_crash_core(data, crash_file)

    def _drop_deferred_cores(self) -> None:
        """The run ended before arming (Ctrl-C or an error mid-calibration): say
        why each queued crash has no core. No target runs during shutdown."""
        queued, self._deferred_cores = self._deferred_cores, []
        for _data, crash_file in queued:
            print(
                f"[!coredump] no core for {crash_file}.bin: run ended before core dumps were armed"
            )

    def _prune_crash_data(self) -> None:
        """Trim crash structures when they exceed MAX_CRASH_SIGS.

        Keeps the most frequent crash signatures and evicts all data for
        the least frequent ones; on equal counts the newest stay (the oldest
        count-1 bugs are the least likely to recur). Leaves crash_hashes
        until they exceed MAX_CRASH_HASHES; an evicted signature that recurs
        is recognised on disk by save_crash.
        """
        if len(self.crash_hashes) > MAX_CRASH_HASHES:
            self.crash_hashes.clear()

        # --repro-gate maps: clearing only lets a flaky crash re-enter no_repro/.
        # getattr: partial fuzzer stand-ins in tests predate these maps.
        for nr, cap in (("no_repro_hashes", MAX_CRASH_HASHES), ("no_repro_sigs", MAX_CRASH_SIGS)):
            m = getattr(self, nr, None)
            if m is not None and len(m) > cap:
                m.clear()

        if len(self.crash_sigs) <= MAX_CRASH_SIGS:
            return
        # Keep top 75%: count descending, then newest first; insertion order kept.
        keep_count = max(MAX_CRASH_SIGS * 3 // 4, 1)
        age = {sig: i for i, sig in enumerate(self.crash_sigs)}
        ranked = sorted(self.crash_sigs, key=lambda s: (-self.crash_sigs[s], -age[s]))
        kept = set(ranked[:keep_count])
        evicted = set(self.crash_sigs) - kept
        self.crash_sigs = {sig: n for sig, n in self.crash_sigs.items() if sig in kept}
        # Evict associated data for dropped signatures
        for sig in evicted:
            self.crash_frames.pop(sig, None)
            self.crash_min_sizes.pop(sig, None)
            self._crash_replays.pop(sig, None)
            self._crash_files.pop(sig, None)

    def _dump_crash_core(self, seed: bytes, crash_file: str) -> None:
        """Run the crashing input unguarded in a child process to dump an OS core.

        Uses ``run_direct_no_guard`` / ``run_exec_no_guard`` which spawns a child
        that executes the target *without* ``__afl_guarded_call``. A crash kills
        the child and (when ``RLIMIT_CORE`` was enabled via ``enable_core_dumps()``)
        produces a core dump that we capture and store beside the crash file.
        """
        from fuzzer_tool.adapters.campaign_log import note_core
        from fuzzer_tool.adapters.coredump import run_direct_no_guard, run_exec_no_guard
        from fuzzer_tool.core.elf import is_so_path

        crashes_dir = self.crashes_dir if self.crashes_dir else Path(".")

        if is_so_path(self.target):
            _, core_path, note = run_direct_no_guard(
                target=self.target,
                data=seed,
                func_name="fuzz_shm_run",
                timeout=self.timeout,
            )
        else:
            _, core_path, note = run_exec_no_guard(
                target=self.target,
                data=seed,
                file_mode=getattr(self, "file_mode", False),
                target_args=getattr(self, "target_args", None),
                timeout=self.timeout,
            )
        if core_path is None:
            # A silent skip hides why --save-core produced nothing (child did
            # not crash, or the shim failed to attach): always say why, with the
            # child log when it wrote one (a clean exit leaves stderr empty).
            reason = (
                note.strip() if note and note.strip() else "child exited without a signal death"
            )
            print(f"[!coredump] no core for {crash_file}.bin: {reason}")
            return
        # crash_file is a base name string (e.g. "crash_12345_sig_signal11")
        # Save core next to the crash file (same stem, append .core)
        core_file = crashes_dir / f"{crash_file}.core"
        note_core(crash_file, core_file)
        try:
            shutil.copy2(core_path, core_file)
            self.coredump_count += 1
            print(f"[coredump] {crash_file}.bin -> {core_file.name}")
        except OSError as e:
            print(f"[!coredump] could not copy core for {crash_file}.bin: {e}")
        finally:
            # core_path is in a temp dir managed by the guard function; no
            # need to clean it up separately—the context manager already did.
            pass

    def save_to_corpus(self, data: bytes, parent: bytes | None = None):
        before = len(self.corpus)
        result = self._corpus_manager.save_to_corpus(data, parent)
        # Every admission path ends here: the frontier oracle sees each new seed.
        if len(self.corpus) > before:
            self._frontier_observe(data)
        return result

    def _trim_new_coverage(self, data: bytes, parent: bytes):
        return self._corpus_manager.trim_new_coverage(data, parent)

    def _auto_minimize_corpus(self):
        return self._corpus_manager.auto_minimize_corpus()

    def _snapshot_coverage(self) -> None:
        """Timeline point: execs, edges and corpus bytes (edges-per-bit trend)."""
        self._edge_tracker.record_coverage_snapshot(
            self.exec_count, corpus_bytes=sum(map(len, self.corpus))
        )

    def _maybe_trim_sparse(self) -> None:
        """--trim-sparse: one least-dense seed per stats interval; --no-auto-minimize wins."""
        if self._trim_sparse_on is not Switch.ON or self._auto_minimize is not Switch.ON:
            return
        self._corpus_manager.trim_sparsest()

    def _maybe_periodic_minimize(self, dedup: bool = False) -> None:
        """Fire --minimize-every-execs, exactly once per exec_count value.

        Previously this check was duplicated inline at only two of
        fuzz_one()'s four exit points (the has_new_coverage branch and the
        final "boring" branch), so the crash-return and the Metropolis-
        acceptance-return paths silently skipped it -- for that exec_count
        value, forever, not just for that call. --hail-mary force-enables
        both --metropolis and a 10000-exec --anneal-budget, which makes the
        Metropolis path common enough that minimization could go long
        stretches (or, on a target with a high crash rate, effectively
        never) without firing. Centralizing the check here and calling it
        from every exit point makes "every N execs" mean every N execs,
        independent of what kind of iteration landed on that count.

        ``dedup`` preserves the original behavior of also running
        _deprioritize_near_duplicates() specifically on the has_new_coverage
        path (freshly admitted content is when near-duplicate weighting is
        most worth recomputing); other exit points only minimize.
        """
        if (
            self.minimize_every_execs > 0
            and (self.exec_count - self._exec_baseline) % self.minimize_every_execs == 0
            and len(self.corpus) > 1
        ):
            self._auto_minimize_corpus()
            if dedup:
                self._deprioritize_near_duplicates()

    def _defer_minimize(self):
        """Schedule auto_minimize_corpus for the next main-loop iteration.
        This avoids pruning seeds that were just added but not yet fuzzed."""
        self._minimize_pending = True

    def _record_lineage_insert(self, child: bytes, parent: bytes | None, corpus_len_before: int):
        """Insert *child* into the lineage tree when it joined the corpus.

        Gated on the flag; no-op when the seed was rejected as a duplicate
        (corpus length unchanged) or under qea where seeds bypass f.corpus.
        Node weight = new coverage edges contributed by this iteration.
        """
        if not self._use_lineage or self._lineage is None:
            return
        if len(self.corpus) <= corpus_len_before:
            return
        ops = [op for op, _ in self._last_ops_with_sites]
        sites = [s for _, s in self._last_ops_with_sites]
        parent_key = self._seed_key(parent) if parent is not None else None
        self._lineage.insert(
            parent_key, self._seed_key(child), ops, sites, self._last_new_edge_count
        )

    def _record_entropy_gradient_credit(
        self, child: bytes, parent: bytes | None, corpus_len_before: int
    ):
        """Feed the entropy-gradient seed arm one admission event, if enabled.

        Unconditional on which seed strategy actually picked *parent* --
        this arm has to observe every admission to assign credit, not just
        the ones from rounds where Elo happened to pick it (see
        core/schedulers/seed_entropy_gradient.py). Gated the same way
        _record_lineage_insert is: a no-op when the seed was rejected as a
        duplicate (corpus length unchanged).
        """
        strategy = getattr(self, "_entropy_gradient", None)
        if strategy is None:
            return
        if len(self.corpus) <= corpus_len_before:
            return
        strategy.record_child(parent, child, self.corpus)

    def _write_ablation_row(self, has_new_coverage: bool, is_crash: bool) -> None:
        """Append one --schedule-ablation row: pick signals, outcome, op stack.

        ``operator`` is the round's op stack joined by ``+`` (e.g.
        ``bit_flip+havoc``), so reward vs own-pull-count is measurable.
        """
        ps = self._last_pick_signals
        self._ablation_file.write(
            f"{self.exec_count},{ps['seed_idx']},{ps['seed_hash']},"
            f"{ps['fuzz_count']},{ps['coverage_edges']},{ps['age_s']},"
            f"{ps['temperature']},{ps['base_w']},{ps['burst']},{ps['penalty']},"
            f"{ps['subsumption']},{ps['diversity']},{ps['spatial']},"
            f"{ps['mdl']},{ps['final_w']},"
            f"{1 if has_new_coverage else 0},{1 if is_crash else 0},"
            f"{'+'.join(self._last_ops_used)}\n"
        )
        if due(self.exec_count, 100, "fuzzer.ablation_flush"):
            self._ablation_file.flush()

    def _flush_pending_minimize(self):
        """Run deferred minimize if one is pending."""
        if self._minimize_pending:
            self._minimize_pending = False
            self._auto_minimize_corpus()

    def _deprioritize_near_duplicates(self):
        return self._corpus_manager.deprioritize_near_duplicates()

    def _gc_collect(self):
        """Periodic GC to return freed memory to OS.

        Gating (the old ``i % 500``) now lives in ``self._maintenance``
        (P3-3 step 4); this is just the action.
        """
        import gc

        gc.collect()

    def _legacy_memory_prune_tick(self):
        """Pre-P3-3 gating for ``_check_memory_and_prune``, byte-for-byte.

        Used only when ``self.job_scheduler`` is False (the default): the
        off-switch and the once-per-1000-execs throttle both used to live
        inside ``_check_memory_and_prune`` itself. They moved out to
        ``self._maintenance``'s ``active``/``interval_execs`` when
        ``--job-scheduler`` is on; this wrapper keeps the untouched
        original behavior available for everyone who hasn't opted in.
        """
        if self.prune_corpus_max_memory <= 0:
            return
        if self.exec_count - self._last_memory_prune_exec < 1000:
            return
        self._last_memory_prune_exec = self.exec_count
        self._check_memory_and_prune()

    def _check_memory_and_prune(self):
        """Check RSS against total RAM and prune corpus if threshold exceeded.

        Uses /proc/meminfo for total RAM and /proc/self/statm for current RSS.

        The "once per 1000 execs" throttle and the
        ``self.prune_corpus_max_memory <= 0`` off-switch used to live here as
        an internal early return; both now live in ``self._maintenance``
        (P3-3 step 4), which is the only place tracking "when did this last
        run" across all absorbed jobs.

        NOT ``getrusage(RUSAGE_SELF).ru_maxrss``, which this used to read: that
        is the high-water mark and never decreases, so a single transient spike
        past the threshold armed the pruner permanently and every later check
        re-pruned an already-small corpus while printing the stale peak as if it
        were current usage.
        """
        try:
            rss_kb = _current_rss_kb()
            if rss_kb is None:
                return
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                        break
                else:
                    return
        except (OSError, ValueError):
            return

        used_pct = (rss_kb / total_kb) * 100
        if used_pct >= self.prune_corpus_max_memory:
            before = len(self.corpus)
            log.warning(
                "Memory usage %.1f%% exceeds %d%% threshold — pruning corpus",
                used_pct,
                self.prune_corpus_max_memory,
            )
            self._auto_minimize_corpus()
            after = len(self.corpus)
            if after < before:
                print(
                    f"\n[*] MEMORY PRUNE: {before} → {after} seeds "
                    f"(RSS {rss_kb // 1024}MB / {total_kb // 1024}MB, {used_pct:.1f}%)"
                )

    def _rss_check(self):
        """Hold this process under --max-rss-mb; flag a clean stop if it can't.

        gc + malloc_trim first, a corpus prune only if that is not enough
        (rate limited by the guard). Over the cap after both: ``_rss_stop``
        ends the run loop so state persists instead of an OOM kill.
        """
        if self._rss_guard is None:
            return
        action = self._rss_guard.step(
            libc_mem.current_rss, self._rss_cheap, self._auto_minimize_corpus
        )
        if action is not RssAction.STOP:
            return
        self._rss_stop = True
        print(
            f"\n[!] RSS {libc_mem.current_rss() >> 20} MB is over --max-rss-mb after "
            "gc, malloc_trim and a corpus prune: stopping with state saved."
        )

    @staticmethod
    def _rss_cheap():
        import gc

        gc.collect()
        libc_mem.trim_heap()

    def _check_corpus_size_and_prune(self):
        """Auto-minimize corpus when it far exceeds the edge-derived target size.

        This runs independently of ``--minimize-every-execs`` so a large initial
        corpus does not stay bloated for the entire campaign. The trigger is
        throttled to avoid thrashing.
        """
        if self._auto_minimize is Switch.OFF:
            return
        if self.exec_count - self._last_corpus_prune_exec < 1000:
            return
        self._last_corpus_prune_exec = self.exec_count

        if len(self.corpus) <= 1:
            return

        if self.max_corpus > 0:
            target_size = self.max_corpus
        else:
            edges = 0
            if self.shm_cov:
                edges = self.shm_cov.cumulative_edges
            elif self.ptrace_cov:
                edges = self.ptrace_cov.cumulative_edges
            target_size = min(max(edges, 50), 5000)

        if len(self.corpus) > max(target_size * 2, 5000):
            before = len(self.corpus)
            self._auto_minimize_corpus()
            after = len(self.corpus)
            if after < before:
                print(f"\n[*] CORPUS PRUNE: {before} → {after} seeds (target_size={target_size})")

    def _inv_edge_weights(self) -> list[float]:
        """1/edges per target: least covered weighs most; no edges yet weighs 1."""
        weights = []
        for t in self.multi_targets:
            shm = self._target_shm_covs.get(t)
            edges = shm.cumulative_edges if shm else 0
            weights.append(1.0 / max(edges, 1))
        return weights

    def _pick_wfq_target(self) -> int:
        """WFQ pick. Charges the time since the last select to the target that ran.

        The charge is the whole iteration (seed pick + mutation + exec), so a
        target that is slow to run *or* slow to mutate for pays for it. Skipped
        on the first call: nothing has run yet. A clock that stepped back
        gives a non-positive cost, which the queue treats as neutral.
        """
        weights = dict(enumerate(self._inv_edge_weights()))
        now = self._fq_clock()
        if self._fq_last_t is not None:
            idx = self._active_target_idx
            self._target_wfq.charge(idx, now - self._fq_last_t, weights[idx])
        self._fq_last_t = now
        return self._target_wfq.pick(weights)

    def set_phi_profile(self, target: str, profile: dict[int, int]) -> None:
        """Seed or replace the Φ profile used by ``--target-schedule phi``.

        ``profile`` is ``{n: approx Φ(n)}`` from
        ``target_difficulty.estimate_isoperimetric_profile``. Empty / missing
        profiles are fine: the estimator falls back to its regime prior.
        Gated — only consulted when the schedule is PHI.
        """
        self._phi_profiles[target] = dict(profile)

    def _phi_tracker_for(self, target: str):
        """Minimal cumulative-edge view for one multi-target binary."""
        # Prefer per-target SHM edge count reconstructed as a set of ids when
        # the edge tracker has target-scoped cumulative edges; else approximate
        # with range(n) so len() matches the SHM counter.
        et = getattr(self, "_edge_tracker", None)
        if et is not None:
            tce = getattr(et, "target_cumulative_edges", None) or {}
            name = __import__("os").path.basename(target)
            if name in tce:
                return type("_T", (), {"cumulative_edges": tce[name]})()
            if target in tce:
                return type("_T", (), {"cumulative_edges": tce[target]})()
        shm = (getattr(self, "_target_shm_covs", None) or {}).get(target)
        n = int(getattr(shm, "cumulative_edges", 0) or 0) if shm is not None else 0
        return type("_T", (), {"cumulative_edges": set(range(n))})()

    def _phi_regime(self):
        """Current CoverageRegime if the detector is live, else CRITICAL."""
        from fuzzer_tool.core.percolation import CoverageRegime

        reg = getattr(self, "_regime", None)
        if reg is not None:
            r = getattr(reg, "regime", None)
            if isinstance(r, CoverageRegime):
                return r
            if isinstance(r, str):
                try:
                    return CoverageRegime(r)
                except ValueError:
                    pass
        return CoverageRegime.CRITICAL

    def _phi_weights(self) -> list[float]:
        """Per-target weights ∝ first-passage time-to-next-discovery.

        Higher estimate → more share (help lagging / harder targets), matching
        the spirit of ``_inv_edge_weights``. Gated behind TargetSchedule.PHI.
        """
        from fuzzer_tool.core.percolation import estimate_time_to_next_discovery

        regime = self._phi_regime()
        weights: list[float] = []
        for t in self.multi_targets:
            tracker = self._phi_tracker_for(t)
            profile = self._phi_profiles.get(t) or self._phi_profiles.get(
                __import__("os").path.basename(t)
            )
            est = estimate_time_to_next_discovery(
                tracker,
                operator_stats=None,
                coverage_regime=regime,
                phi_profile=profile,
                target_delta=1,
                c=self._phi_c,
            )
            weights.append(max(float(est), 1e-6))
        return weights

    def _select_next_target(self):
        """Select the next target for multi-target round-robin fuzzing."""
        if not self.multi_targets:
            return
        # --target-arena: Elo picks which scheduler chooses.
        arena = getattr(self, "_target_arena", None)
        if arena is not None:
            self._active_target_idx = arena.select()
            self._set_target(self.multi_targets[self._active_target_idx])
            return
        # Weighted round-robin: prefer targets with fewer total edges discovered.
        # --target-schedule round-robin skips it: every exec takes the next target.
        if self._target_schedule is TargetSchedule.ROUND_ROBIN:
            self._active_target_idx = self._rr_turn % len(self.multi_targets)
            self._rr_turn += 1
        elif self._target_schedule is TargetSchedule.WRR:
            weights = dict(enumerate(self._inv_edge_weights()))
            self._active_target_idx = self._target_wrr.pick(weights)
        elif self._target_schedule is TargetSchedule.WFQ:
            self._active_target_idx = self._pick_wfq_target()
        elif self._target_schedule is TargetSchedule.PHI:
            # Gated Φ / first-passage schedule (P2-1 + Module 5). Uses WRR
            # over phi-weights so the long-run share is deterministic.
            weights = dict(enumerate(self._phi_weights()))
            self._active_target_idx = self._target_wrr.pick(weights)
        elif len(self.multi_targets) > 1 and self.exec_count > 100:
            # Weight by inverse of cumulative edges (less-covered targets get more execs)
            weights = self._inv_edge_weights()
            total = sum(weights)
            r = self._rng.random() * total
            cumulative = 0.0
            for idx, w in enumerate(weights):
                cumulative += w
                if r <= cumulative:
                    self._active_target_idx = idx
                    break
        else:
            self._active_target_idx = (self._active_target_idx + 1) % len(self.multi_targets)
        self._set_target(self.multi_targets[self._active_target_idx])

    def _pick_seed(self):
        seed = self._seed_picker.pick_seed()

        # last_picked: revisit clock for the --lst-revisit override (P3-3 step 6)
        meta = self.seed_meta.get(seed)
        if meta is not None:
            meta["last_picked"] = clock_of(self).time()
        return seed

    def _pick_markov_seed(self):
        return self._seed_picker._pick_markov_seed()

    def _pick_pareto_only(self):
        return self._seed_picker._pick_pareto_only()

    def _format_aware_seed(self):
        return self._seed_picker._format_aware_seed()

    def _compute_weights(self, now: float):
        return self._seed_picker._compute_weights(now)

    @staticmethod
    def _pareto_front(scores: list[tuple[float, float, float]], window: int = 100):
        return SeedPicker._pareto_front(scores, window)

    def _pick_from_pareto_front(self, weights: list[float], now: float):
        return self._seed_picker._pick_from_pareto_front(weights, now)

    def _weighted_pick_seed(self):
        return self._seed_picker.weighted_pick_seed()

    def _refresh_agg_cache(self) -> None:
        """Recompute running aggregates from seed_meta."""
        self._cached_total_time = sum(m.get("total_time", 0.0) for m in self.seed_meta.values())
        self._cached_total_fuzz = sum(m.get("fuzz_count", 1) for m in self.seed_meta.values())
        self._cached_cost_samples = sum(cost_samples(m) for m in self.seed_meta.values())
        self._cached_total_edges = sum(m.get("coverage_edges", 0) for m in self.seed_meta.values())
        self._cached_mean_log_n_fuzz = compute_mean_log_n_fuzz(self._n_fuzz_values())
        self._agg_cache_valid = True

    def _path_n_fuzz(self, seed_key: str, fuzz_level: int) -> int:
        """AFLFast n_fuzz: execs on the seed's path (--path-freq cms), else fuzz_count."""
        paths = getattr(self, "_path_freq", None)
        if paths is None:
            return fuzz_level
        path_hash = self._edge_tracker.get_seed_path_hash(seed_key)
        return paths.count(path_hash) if path_hash else fuzz_level

    def _n_fuzz_values(self):
        """n_fuzz of every queue entry, for COE's mean log (one batch estimate)."""
        paths = getattr(self, "_path_freq", None)
        if paths is None:
            return [m.get("fuzz_count", 0) for m in self.seed_meta.values()]
        return paths.counts(self._edge_tracker.seed_path_hash.values()).tolist()

    def mean_exec_time(self) -> float:
        """Corpus-wide mean target time per execution, in seconds.

        Zero until something has been timed.  This is the stand-in the cost
        ledger uses for seeds it has no samples for — a resumed seed or one
        that has never been fuzzed is *unmeasured*, not free, and giving it
        the 1 microsecond floor made it beat every timed seed in the favored
        set (see core/cost_ledger.py).
        """
        if not self._agg_cache_valid:
            self._refresh_agg_cache()
        if self._cached_cost_samples <= 0:
            return 0.0
        return self._cached_total_time / self._cached_cost_samples

    def _cull_queue(self) -> None:
        """Compute AFL-style top_rated / favored minimal-set-cover.

        For each edge, pick the cheapest seed that covers it, then greedily
        build a favored set that covers all edges. Seeds in the favored set
        receive energy bonuses in FAST/COE schedules.
        """
        seed_edges = self._edge_tracker.seed_edges
        mean_us = self.mean_exec_time() * 1_000_000

        # seed_edges is keyed by hash, seed_meta by seed bytes: map back.
        # A key outside the corpus falls through and costs the mean.
        key_to_seed, _ = self._seed_picker._corpus_keys()
        costs = []
        for key in seed_edges:
            m = self.seed_meta.get(key_to_seed.get(key, key)) or {}
            costs.append(seed_exec_us(m, mean_us) * max(1, m.get("input_size", 1)))

        # Cover the rarest edges first: an edge reached by one seed forces that
        # seed into the favored set, while an edge reached by many is likely to
        # be picked up for free along the way. The edge id breaks ties so the
        # favored set is a function of the coverage data alone, not of
        # insertion history. Vectorized in services/favored_cover.py.
        vectors = self._seed_picker._edge_vectors
        sets = list(seed_edges.values())
        favored = favored_cover(
            list(seed_edges), sets, costs, vectors, self._edge_tracker.edge_owner_count
        )
        vectors.retain(sets)
        self._favored = favored

    def _refresh_cover(self, now: float) -> None:
        """Recompute the min-cover seed count when coverage changed.

        Skipped while the edge tracker's owner version is unchanged
        (plateaus cost nothing) and within COVER_BUDGET x last solve time
        of the previous solve, bounding overhead on large corpora.
        """
        et = self._edge_tracker
        if et.owner_version == self._cover_version:
            return
        if now - self._cover_at < COVER_BUDGET * self._cover_cost:
            return

        t0 = time.perf_counter()
        self._min_cover_size = len(quick_cover(et.seed_edges))
        self._cover_cost = time.perf_counter() - t0
        self._cover_version = et.owner_version
        self._cover_at = now

    def _maybe_retune_timeout(self) -> None:
        """Feed ``suggested_timeout()`` back into the live timeout.

        The tracker has always computed this; nothing ever consumed it, so
        the timeout stayed at whatever it was constructed with and the
        report printed a suggestion nobody acted on. Two things had to be
        true before it could be applied: fractional timeouts had to survive
        the loader handshake (c99bb27), and the forkserver had to be able to
        accept a new deadline without a re-handshake (the TIMEOUT command).

        The forkserver is updated *first* and the rest only follows if it
        succeeded. Every other consumer reads ``self.timeout`` per exec, so
        they cannot disagree with it; the loader is the one that is told
        once and then believed. Updating ``self.timeout`` on a loader that
        rejected the change would leave the reported deadline and the
        enforced deadline different -- which is the entire defect class the
        E2 timeout work was about, reintroduced from the other end.
        """
        if not self._adaptive_timeout:
            return
        tracker = self._exec_time_tracker
        if tracker.count < ADAPTIVE_TIMEOUT_MIN_SAMPLES:
            return
        if self.exec_count - self._last_timeout_retune_exec < ADAPTIVE_TIMEOUT_COOLDOWN_EXECS:
            return

        proposed = tracker.suggested_timeout()
        ceiling = self._timeout_initial * ADAPTIVE_TIMEOUT_MAX_GROWTH
        proposed = max(ADAPTIVE_TIMEOUT_FLOOR, min(proposed, ceiling))

        current = self.timeout
        if current > 0 and abs(proposed - current) / current < ADAPTIVE_TIMEOUT_HYSTERESIS:
            return

        if self._forkserver is not None and not self._forkserver.set_timeout(proposed):
            # No 'retune' capability (a stale loader binary), or the loader
            # did not answer. Either way the deadline it enforces is not
            # moving, so nothing else may move either. Disable rather than
            # retry every cooldown: the capability will not appear mid-run.
            log.warning(
                "Adaptive timeout: loader would not accept %.3fs; disabling retuning", proposed
            )
            self._adaptive_timeout = False
            return

        applied = self._forkserver.timeout if self._forkserver is not None else proposed
        for runner in (self._inprocess_runner, self._persistent_runner):
            if runner is not None:
                runner.timeout = applied

        self._timeout_retunes.append((self.exec_count, current, applied))
        self._last_timeout_retune_exec = self.exec_count
        self.timeout = applied
        log.info(
            "Adaptive timeout: %.3fs -> %.3fs at exec %d (p99=%.3fs, n=%d)",
            current,
            applied,
            self.exec_count,
            tracker.p99,
            tracker.count,
        )

    def _reset_cmplog(self):
        """Flush cmplog buffer to disk/FIFO before collecting tokens.

        In direct_lite mode with cmplog compiled into the target .so,
        the shim buffers CMP lines in a 256KB internal buffer. This flushes
        that buffer to disk/FIFO so collect_tokens() can read the data.

        Does NOT truncate the file — collect_tokens() handles truncation
        after reading. In fifo_sink mode the flush still happens (the shim
        buffer must be emptied into the pipe); only the file-truncate is
        skipped.
        """
        if self._cmplog is None:
            return

        # Flush tracecmp shim's internal buffer to disk
        self._cmplog.flush_shims()

        # Flush the target .so's compiled-in shim buffer
        runner = self._inprocess_runner
        if not (runner and runner.direct_lite and runner._lib):
            return
        # getattr, not `runner._lib.__tracecmp_flush`: inside a class body that
        # attribute is name-mangled to `_Fuzzer__tracecmp_flush` and never resolves.
        flush = getattr(runner._lib, "__tracecmp_flush", None)
        if flush is None:
            return
        try:
            flush()
        except OSError as e:
            log.debug("__tracecmp_flush failed: %s", e)

    def _record_cmp_progress(self, *vectors: dict) -> bool:
        """Fold one execution's asserted counts into the per-site maxima.

        Args:
            *vectors: One or more ``{key: satisfied count}`` maps for this
                execution.  ``{(callback, pc): count}`` from
                ``CmplogCollector.last_site_asserted`` is the fine-grained
                axis (P0-3): folding by callback family mixes progress at
                one comparison site with stagnation at another.
                ``{callback: count}`` is the coarse axis.  Both may be
                passed; str and tuple keys never collide, so the two
                high-water maps live side by side in one dict.  All empty
                whenever cmplog is off, which makes the whole channel inert
                rather than needing a flag of its own.

        Returns:
            True if some site's (or callback's) maximum grew enough to report.

        The high-water mark is updated on every increase; only increases
        past the growth threshold are *reported*. Separating the two is the
        point: a climb of one extra satisfied comparison per input would
        otherwise report on every step of the climb, and each report admits
        an input to the corpus.

        Every vector is walked before returning -- an early exit on the
        first report would leave the remaining maxima stale and turn the
        next execution's flat counts into a phantom climb.
        """
        reported = False
        for asserted in vectors:
            for key, count in asserted.items():
                prev = self._cmp_max_asserted.get(key, 0)
                if count <= prev:
                    continue
                if prev == 0 or count >= max(prev + 1, int(prev * MAX_COUNT_GROWTH_FACTOR)):
                    reported = True
                self._cmp_max_asserted[key] = count
        if reported:
            self._cmp_novelty_hits += 1
        return reported

    def _credit_reward_shape(self) -> float | None:
        """Scale factor for this round's shared operator reward, or None.

        None means "leave the reward alone", which is the answer in every case
        where the class partition cannot speak to this round:

        * ``--shaped-reward`` off, or no substrate built;
        * the round discovered no edges -- ``success`` is a disjunction (crash,
          interesting, slow, new max, cmp progress, new valid coverage), so most
          successful rounds have nothing to deduplicate and a factor of 0.0 here
          would silently delete every non-coverage reward in the fuzzer;
        * the preflight gate is closed (F1 per-process ids, F11 uninstrumented
          target), where every id is a singleton owned by one seed and the classes
          are noise. Counted separately so a bench run can tell "shaping was off"
          from "shaping was on and neutral".
        """
        if not self._shaped_reward or self._matrix_substrate is None:
            return None
        if not self._last_new_edge_ids:
            return None
        if not self._matrix_substrate.trusted:
            self._shaped_reward_gated += 1
            return None
        from fuzzer_tool.core.schedulers.op_credit import shaped_weight

        factor = shaped_weight(
            self._matrix_substrate, self._last_new_edge_ids, self._shaped_reward_floor
        )
        self._shaped_reward_rounds += 1
        self._shaped_reward_factor_sum += factor
        return factor

    def shaped_reward_stats(self) -> dict:
        """Did the shaping bite? Instrument for the paired A/B, not a decision."""
        n = self._shaped_reward_rounds
        return {
            "shaped_reward": self._shaped_reward,
            "shaped_reward_floor": self._shaped_reward_floor,
            "shaped_reward_rounds": n,
            "shaped_reward_gated_rounds": self._shaped_reward_gated,
            "shaped_reward_mean_factor": (self._shaped_reward_factor_sum / n) if n else None,
        }

    def _continuum_reward_shape(self) -> float | None:
        """Scale factor for this round's shared operator reward, or None.

        None means "leave the reward alone", same contract as
        ``_credit_reward_shape``, and for the same three reasons:

        * ``--continuum-reward`` off;
        * the round discovered no edges -- a factor here would zero every
          non-coverage reward (crash, hang, new max, cmp progress) the same
          way an unconditional class-shaping factor would;
        * the discovery has no neighbourhood to price -- no corpus seeds
          yet, or the trace is nothing but the new edges themselves.
          Counted apart (``_continuum_reward_neutral``) so a bench run can
          tell "off" from "on and the frontier had nothing to say".

        Independent of ``--shaped-reward``/``--op-credit``: both call sites
        multiply into the same ``op_rewards`` list (``_apply_reward_shape``
        composes), so combining them would move two variables in one paired
        run. This one prices *where* a discovery landed; that one prices
        *how duplicated* it was.
        """
        if not self._continuum_reward:
            return None
        if not self._last_new_edge_ids:
            return None
        if self._edge_tracker is None:
            return None

        from fuzzer_tool.core.analyzers.analyzer_navier_stokes import frontier_weight

        factor = frontier_weight(
            self._last_new_edge_ids,
            self._last_trace_edges,
            self._edge_tracker.edge_owner_count,
            len(self._edge_tracker.seed_edges),
            self._continuum_reward_floor,
        )
        if factor is None:
            self._continuum_reward_neutral += 1
            return None

        self._continuum_reward_rounds += 1
        self._continuum_reward_factor_sum += factor
        return factor

    def _bloat_reward_shape(self, parent: bytes, child: bytes) -> float | None:
        """--bloat-reward factor for this round, or None (leave the reward alone).

        Child trace edges per bit over the parent's, when a discovery grew the
        input: an operator that adds bytes but few edges earns less. Neutral
        (counted) when the child did not grow or the parent's trace is unknown.
        """
        if self._bloat_reward is not Switch.ON or not self._last_new_edge_ids:
            return None

        parent_edges = self.seed_meta.get(parent, {}).get(TRACE_EDGES, 0)
        child_edges = len(self._last_trace_edges)
        factor = bloat_factor((parent_edges, len(parent)), (child_edges, len(child)))
        if factor is None:
            self._bloat_reward_neutral += 1
            return None

        self._bloat_reward_rounds += 1
        self._bloat_reward_factor_sum += factor
        return factor

    def bloat_reward_stats(self) -> dict:
        """Did --bloat-reward bite? Instrument for the A/B, not a decision."""
        n = self._bloat_reward_rounds
        return {
            "bloat_reward": self._bloat_reward is Switch.ON,
            "bloat_reward_rounds": n,
            "bloat_reward_neutral_rounds": self._bloat_reward_neutral,
            "bloat_reward_mean_factor": self._bloat_reward_factor_sum / n if n else None,
        }

    def continuum_reward_stats(self) -> dict:
        """Did the shaping bite? Instrument for the paired A/B, not a decision."""
        n = self._continuum_reward_rounds
        return {
            "continuum_reward": self._continuum_reward,
            "continuum_reward_floor": self._continuum_reward_floor,
            "continuum_reward_rounds": n,
            "continuum_reward_neutral_rounds": self._continuum_reward_neutral,
            "continuum_reward_mean_factor": (
                (self._continuum_reward_factor_sum / n) if n else None
            ),
        }

    def _build_new_pos_arms(self, enabled: frozenset[str], asked: frozenset[str]) -> None:
        """Construct the effector/finch/pca/token/chunk/changed/rare_mask position arms.

        *enabled*: arms to build (their flag or ``--position-arena``); *asked*:
        arms whose own flag is on (only those warn about a missing
        prerequisite). The arena fields them (see services/position_arena.py).
        Probes are bound here so ``core`` never reaches into services or
        adapters.
        """
        from fuzzer_tool.core.schedulers.pos_centroid import PositionCentroidScheduler
        from fuzzer_tool.core.schedulers.pos_changed import PositionChangedScheduler
        from fuzzer_tool.core.schedulers.pos_chunk import PositionChunkScheduler
        from fuzzer_tool.core.schedulers.pos_cpa import PositionCpaScheduler
        from fuzzer_tool.core.schedulers.pos_effector import PositionEffectorScheduler
        from fuzzer_tool.core.schedulers.pos_finch import PositionFinchScheduler
        from fuzzer_tool.core.schedulers.pos_pca import PositionPCAScheduler
        from fuzzer_tool.core.schedulers.pos_rare_mask import PositionRareMaskScheduler
        from fuzzer_tool.core.schedulers.pos_token import PositionTokenScheduler

        ops = self._operators
        tracker = self._edge_tracker
        self._pos_effector = self._pos_token = self._pos_chunk = None
        self._pos_changed = self._pos_rare_mask = self._pos_finch = self._pos_pca = None
        self._pos_centroid = self._pos_clusters = None
        self._pos_cpa = self._byte_cpa = None

        # Byteflip-LIVE bytes from drained deterministic stages.
        if "effector" in enabled:
            self._pos_effector = PositionEffectorScheduler(
                self._rng, live_of=ops.effector_live, ready=ops.has_effector_maps
            )
            log.info("Position effector scheduling enabled")
            if "effector" in asked and not getattr(self, "_skip_detector", None):
                log.warning("--pos-effector needs --deterministic: the arm stays out of the pool")

        # Byteflip magnitudes from drained deterministic stages, plus gain bonus.
        if "finch" in enabled:
            self._pos_finch = PositionFinchScheduler(
                self._rng,
                heat_of=ops.effector_heat,
                ready=ops.has_effector_maps,
                key_of=self._seed_key,
            )
            log.info("Position finch scheduling enabled")
            if "finch" in asked and not getattr(self, "_skip_detector", None):
                log.warning("--pos-finch needs --deterministic: the arm stays out of the pool")

        # PCA behaviour groups of the byteflip traces (core/byte_pca.py). Opt-in
        # only: the engine sketches each LIVE flip's trace once this is on.
        if "pca" in enabled:
            self._pos_pca = PositionPCAScheduler(
                self._rng,
                groups_of=ops.effector_groups,
                ready=ops.has_effector_groups,
                key_of=self._seed_key,
            )
            ops.enable_pca_capture(self._pca_rotation)
            log.info("Position pca scheduling enabled (%s rotation)", self._pca_rotation.value)
            if "pca" in asked and not getattr(self, "_skip_detector", None):
                log.warning("--pos-pca needs --deterministic: the arm stays out of the pool")

        # Bytes correlated with edge hit counts over executed mutants
        # (core/byte_edge_cpa.py). Needs SHM hit counts.
        if "cpa" in enabled and self.shm_cov:
            self._byte_cpa = ByteEdgeCpa()
            cpa = self._byte_cpa
            self._pos_cpa = PositionCpaScheduler(
                self._rng,
                hot_of=lambda d: cpa.hot(self._doppler_key(self._seed_key(d))),
                ready=cpa.ready,
            )
            log.info("Position cpa scheduling enabled")
        elif "cpa" in enabled:
            log.warning("--pos-cpa needs AFL SHM coverage; disabled")

        # Dictionary-token occurrences; the list is re-read (it is replaced on prune).
        if "token" in enabled:
            self._pos_token = PositionTokenScheduler(self._rng, tokens_of=lambda: self.dictionary)
            log.info("Position token scheduling enabled")

        # Container chunk headers from the format parsers.
        if "chunk" in enabled:
            self._pos_chunk = PositionChunkScheduler(self._rng)
            log.info("Position chunk scheduling enabled")

        # Group testing on trace movement.
        if "changed" in enabled:
            self._pos_changed = PositionChangedScheduler(self._rng, moved=self._path_moved)
            log.info("Position changed scheduling enabled")

        # FairFuzz rare-branch mask.
        if "rare_mask" in enabled:
            self._pos_rare_mask = PositionRareMaskScheduler(
                self._rng,
                edges_of=lambda d: tracker.seed_edges.get(self._seed_key(d)),
                owner_count=tracker.edge_owner_count,
                hit=self._edge_hit,
            )
            log.info("Position rare-mask scheduling enabled")

        # Cluster centroids: reach the members a seed lacks. Shares the
        # --edge-clusters model when on; otherwise its own, so the arm does
        # not also switch rarity counting (single-variable A/B).
        if "centroid" in enabled:
            from fuzzer_tool.core.edge_clusters import EdgeClusters

            clusters = getattr(self, "_edge_clusters", None) or EdgeClusters(
                refit_interval=POS_CLUSTERS_REFIT_EXECS, jaccard=self._cluster_jaccard
            )
            self._pos_clusters = clusters
            self._pos_centroid = PositionCentroidScheduler(
                self._rng,
                gaps_of=lambda d: clusters.gaps(tracker.seed_edges.get(self._seed_key(d)) or ()),
                hit_any=self._edges_hit_any,
                version=lambda: clusters.version,
            )
            log.info("Position centroid scheduling enabled")

    def _path_moved(self, parent: bytes) -> bool | None:
        """Did this exec's trace differ from *parent*'s? None when unmeasurable.

        Same criterion as the effector map (see _note_det_effector): rolling
        path hash against the parent's recorded one.
        """
        shm = self.shm_cov
        if shm is None:
            return None

        baseline = self._edge_tracker.get_seed_path_hash(self._seed_key(parent))
        if baseline == 0:
            return None

        current = shm.read_path_hash()
        if current == 0:
            return None
        return current != baseline

    def _edge_hit(self, edge_id: int) -> bool | None:
        """Whether *edge_id* fired in this exec; None without SHM."""
        shm = self.shm_cov
        if shm is None:
            return None
        return shm.has_edge(edge_id)

    def _edges_hit_any(self, edges) -> bool | None:
        """Whether any of *edges* fired in this exec; None without SHM."""
        shm = self.shm_cov
        if shm is None:
            return None
        return any(shm.has_edge(e) for e in edges)

    def _note_det_effector(self) -> None:
        """Tell the operator engine whether the byteflip just run moved the trace.

        Silence is the safe answer: every branch that cannot establish both
        a baseline and a current trace hash returns without recording, which
        leaves the byte position UNKNOWN and keeps its full deterministic
        schedule. Only a positive "this byte was flipped and nothing moved"
        removes the 24 arithmetic and interesting-value mutants at that
        position.

        The baseline is the seed's own path hash from ``EdgeTracker``, which
        ``_calibrate_seed_baselines`` records by executing every starting
        seed verbatim in this process, and which later seeds get from the
        execution that discovered them. It is therefore same-process, which
        matters: ``__afl_get_caller_ctx`` hashes a raw return address, so
        under ``FUZZER_KEEP_ASLR=1`` edge ids -- and the rolling hash over
        them -- are not stable across processes. A stale baseline makes every
        byte look live, so the gate switches itself off rather than
        mis-skipping.
        """
        engine = self._operators
        seed_key = engine.pending_det_seed_key()
        if seed_key is None:
            return
        if self.shm_cov is None:
            return
        baseline = self._edge_tracker.get_seed_path_hash(seed_key)
        if baseline == 0:
            return
        current = self.shm_cov.read_path_hash()
        if current == 0:
            # Shim built without the rolling hash. The edge-set fallback used
            # elsewhere costs a full SHM scan, and the memo in shm._scan is
            # keyed partly on the path hash and bypassed when it is zero --
            # exactly this case -- so it would be a second real scan on every
            # byteflip. Not worth it to gate one pass; leave the map unfilled.
            return
        changed = current != baseline
        # Magnitude for the Finch arm: the per-exec distinct-edge count. The
        # header edge_count is cumulative across executions, so it cannot be
        # compared against a baseline. Optional: a coverage source without
        # the method leaves every live byte at magnitude 1.
        count = getattr(self.shm_cov, "active_edge_count", None)
        magnitude = engine.det_magnitude(seed_key, changed, count() if count else 0)
        edge_ids = None
        if changed and engine.wants_det_edges(seed_key):
            edge_ids = self.shm_cov.get_edge_arrays()[0]
        engine.note_deterministic_result(changed, current, magnitude, edge_ids)

    def _bind_afl_hooks(self) -> None:
        """Bind the plugin's per-exec hooks once (ifs up): no check per exec."""
        from fuzzer_tool.core.mutations.custom_mutator import AflHook

        plugin = self._afl_custom
        if plugin.has(AflHook.POST_PROCESS):
            self._runner.bind_post_process(plugin.post_process)
        if plugin.has(AflHook.QUEUE_GET):
            self._fuzz_ungated = self.fuzz_one
            self.fuzz_one = self._queue_gated

    def _queue_gated(self, data: bytes) -> bool:
        """fuzz_one behind ``afl_custom_queue_get``.

        A refusal skips the seed. After _QUEUE_GET_MAX_SKIPS refusals in a row
        the next seed runs anyway, so a plugin refusing everything cannot stall
        the loop (a skip executes nothing, so exec-count stop rules never fire).
        """
        if self._queue_skips < _QUEUE_GET_MAX_SKIPS and not self._afl_custom.queue_get(data):
            self._queue_skips += 1
            return False

        self._queue_skips = 0
        return self._fuzz_ungated(data)

    def _advise(self, seed: bytes) -> None:
        """--advisors: run each advisor's move for *seed*, off the stage's energy."""
        stage = self._advisors
        cmplog = self._cmplog
        ops = self._operators
        ctx = AdvisorCtx(
            seed_meta=self.seed_meta,
            dictionary=self.dictionary,
            conds=lambda: ops._get_cond_stmts().unsolved_view() if cmplog else (),
            fresh=stage.fresh,
            max_len=self.max_len,
        )

        # One round per move; mutate() pops it, so the round is a normal one.
        for name in stage.plan(seed, ctx):
            stage.credit(name, self.fuzz_one(seed))

    def fuzz_one(self, data: bytes) -> bool:
        # One FuzzRound per iteration: per-round flags cannot leak forward.
        mark = self._exec_timer.cycle_mark()
        t0 = time.perf_counter_ns()
        try:
            return FuzzRound(self, data).run()
        finally:
            self._exec_timer.add_cycle(time.perf_counter_ns() - t0, mark)

    def _record_discovery_snapshot(self):
        return self._stats.record_discovery_snapshot()

    def _run_calibration(self, max_execs: int = 1000):
        return self._stats.run_calibration(max_execs)

    def _repeat_edge_sets(self, data: bytes, n_runs: int):
        """Execute *data* ``n_runs`` times; return what each run reported.

        Returns ``(edge_sets, path_hashes, dropped)`` or None when no
        measurement could be taken (no SHM coverage, fewer than two runs, or
        an input that will not re-run). The caller decides what the numbers
        mean; this only collects them, so that the two consumers --
        :meth:`_calibrate_seed_stability`, which masks, and
        :meth:`_report_edge_id_stability`, which only reports -- cannot drift
        apart on how the measurement is taken.

        The drop counter is drained before the first run on purpose: it is
        cumulative for the segment, so without this one drop early in a
        campaign would poison every later measurement. What the accumulated
        total means afterwards is the caller's problem; both callers happen
        to treat any drop as invalidating, for the reason spelled out in
        :meth:`_calibrate_seed_stability`.
        """
        return _repeat_runs(self, data, n_runs, lambda shm: shm.get_edge_ids())

    def _confirm_new_coverage(
        self, data: bytes, shm, has_new: bool, edge_ids, *, skip=False, primer=None
    ):
        """Rerun *data* if it reported new coverage; keep what reproduces.

        One rerun (``--confirm-novelty``) or N (``--cov-retry``): an id counts
        only when the original and every rerun hit it (Jackalope's stable set).

        F2: an execution can report ids no later execution of the same input
        reproduces, and they were 12-18% of the "new coverage" successes on
        the default path (``edge_diagnostic.py phantom``). Nothing else catches
        them: ``_calibrate_seed_stability`` compares reruns with each other and
        the phantoms are only in the original run. Withdrawing them here, before
        ``record_edges``, the corpus and the reward fan-out read ``has_new``,
        means no consumer needs a purge API.

        Returns ``(has_new, edge_ids)`` after confirmation. Costs N executions
        per new-coverage event and nothing otherwise. A crash or timeout is
        never rerun (its ids are short, not phantom), a rerun that raises leaves
        the verdict alone, and the flag off is a pass-through.

        ``primer`` (``--priming-check``) is the parent seed. It runs between
        the original and the rerun, so the shm still holds *data*'s run when
        callers read counts afterwards. See :meth:`_primer_ids`.
        """
        self._confirmed_edges = None
        if not (self._confirm_novelty and has_new and shm is not None) or skip:
            return has_new, edge_ids
        new_ids = frozenset(shm.last_new_ids)
        old_bucket = bool(shm.last_old_bucket_novel)
        primer_ids = self._primer_ids(data, primer, new_ids, shm)
        reruns = self._rerun_ids(data, shm, new_ids, old_bucket, edge_ids)
        if not reruns:
            return has_new, edge_ids
        result = confirm_runs(has_new, new_ids, old_bucket, edge_ids, reruns, primer_ids)
        self._confirm_stats["reruns"] += len(reruns)
        self._note_flaky(result.variable)
        self._primed_ids += len(new_ids & primer_ids)
        if result.phantoms:
            shm.reject_phantoms(result.phantoms)
            self._confirm_stats["phantom_ids"] += len(result.phantoms)
        if has_new and not result.has_new:
            self._confirm_stats["withdrawn"] += 1
        self._confirmed_edges = result.edge_ids
        return result.has_new, set(result.edge_ids)

    def _rerun_ids(self, data: bytes, shm, new_ids, old_bucket, edge_ids) -> list:
        """Edge ids of up to ``_confirm_reruns`` reruns of *data*.

        Stops when a rerun raises (keeps the runs measured so far) or when no
        new id can survive any more: the verdict is then fixed, so further
        reruns would only cost execs. A bucket-only novelty has no id to lose
        and runs them all.
        """
        reruns: list = []
        alive = set(edge_ids)
        for _ in range(self._confirm_reruns):
            try:
                self._run_target(data)
            except Exception:
                break
            ids = shm.get_edge_ids()
            reruns.append(ids)
            alive &= ids
            if new_ids and not old_bucket and new_ids.isdisjoint(alive):
                break
        return reruns

    def _note_flaky(self, variable) -> None:
        """Count ids that fired in some gate runs but not all (--cov-retry)."""
        if not variable:
            return
        self._flaky_events += 1
        room = FLAKY_IDS_MAX - len(self._flaky_ids)
        if room > 0:
            self._flaky_ids.update(list(variable)[:room])

    def _primer_ids(self, data: bytes, primer, new_ids, shm) -> frozenset[int]:
        """Edge ids of *primer* run right after *data* (Revizor priming check).

        Empty when the check is off, nothing new is at stake, the primer is
        *data* itself (that is the plain rerun), or the run raised: no
        evidence never withdraws anything.
        """
        if not (self._priming_check and new_ids and primer) or primer == data:
            return frozenset()

        try:
            self._run_target(primer)
        except Exception:
            log.debug("priming run failed; confirming without it", exc_info=True)
            return frozenset()

        return frozenset(shm.get_edge_ids())

    def _only_confirmed(self, hit_counts):
        """Restrict per-edge counts to the ids the last confirmation kept."""
        keep = self._confirmed_edges
        if keep is None or hit_counts is None:
            return hit_counts
        return {e: c for e, c in hit_counts.items() if e in keep}

    def _unstable_from_bitmap(self, data: bytes, n_runs: int) -> set[int] | None:
        """Stability verdict from per-run touched-slot bitmaps.

        Same question as the edge-set path, answered without scanning the
        table: ``OR & ~AND`` over the runs' bitmaps names the slots that went
        live in some runs and not all, and one gather turns those into edge
        ids. Returns the verdict (empty set included), or None when slots
        cannot stand in for edges and the caller must measure by edge id.

        A slot is bound to one edge only while the table is not wiped. The
        generation tag is 8 bits and the table is wiped when it returns to
        0, so a run under tag 0 after the first may have placed an edge
        elsewhere than the run before it did; that reads as divergence with
        no nondeterminism behind it, and masking is permanent. Drops veto
        for the same reason as on the edge-set path.
        """
        shm = self.shm_cov
        measured = _repeat_runs(
            self,
            data,
            n_runs,
            lambda s: (s.touched_snapshot(), s.read_generation()),
            before=lambda s: s.touched_clear(),
        )
        if measured is None:
            return set()
        samples, hashes, dropped = measured
        if self._stability_veto(dropped, n_runs):
            return set()
        if any(gen == 0 for _, gen in samples[1:]):
            return None
        if len(hashes) == 1:
            return self._apply_unstable(set(), n_runs)
        diff = unstable_slots([snap for snap, _ in samples])
        if not diff.any():
            return self._apply_unstable(set(), n_runs)
        return self._apply_unstable({int(i) for i in shm.slot_edge_ids(diff)}, n_runs)

    def _calibrate_seed_stability(self, data: bytes, n_runs: int = 3) -> set[int]:
        """Re-run *data* and mask edges that don't reproduce.

        AFL-style per-seed stability calibration. An identical input run
        several times should produce an identical edge set; any edge that
        appears in some runs and not others is nondeterministic — ASLR-,
        time-, thread-, or uninitialized-memory-dependent. Left alone those
        edges read as an endless supply of new coverage and permanently
        absorb mutation energy, because every re-execution "discovers" them
        again.

        Returns the set of unstable edge ids found (already masked). Empty
        set means the seed was stable, calibration was disabled, or there
        was no SHM coverage to read.

        Deliberately *not* using ``read_path_hash()`` alone as the verdict.
        The hash is order- and multiplicity-sensitive, so it diverges when
        the same edges fire in a different order or a different number of
        times — which is the common case for a loop whose trip count depends
        on nothing but scheduling, and which is not what we want to mask.
        The hash is used only as a cheap screen: identical hashes across all
        runs means definitely stable, skip the set comparison entirely.
        Divergence sends us to the per-edge set-diff, which is what actually
        decides.

        Cost is ``n_runs`` extra executions per accepted seed. That is a
        real throughput tax on a corpus that accepts often, which is why
        this is opt-in via ``--calibrate-stability`` rather than on by
        default: no A/B against a real target has been run, and the repo's
        standing rule is that an unmeasured throughput change does not
        become the default.
        """
        shm = self.shm_cov
        if shm is not None and getattr(shm, "touched_supported", False):
            verdict = self._unstable_from_bitmap(data, n_runs)
            if verdict is not None:
                return verdict
            # None: slot identity is unsound for this measurement; measure again by edge id.
        measured = self._repeat_edge_sets(data, n_runs)
        if measured is None:
            # No SHM, too few runs, or a seed that will not re-run: none of
            # those tell us anything about stability, so leave it unmasked
            # rather than guessing.
            return set()
        edge_sets, hashes, dropped = measured

        if self._stability_veto(dropped, n_runs):
            return set()

        # Cheap screen: one distinct hash across every run means the same
        # edges fired the same number of times in the same order.
        if len(hashes) == 1:
            self._stability_calibrations += 1
            return set()

        stable = set.intersection(*edge_sets)
        seen = set.union(*edge_sets)
        return self._apply_unstable(seen - stable, n_runs)

    def _apply_unstable(self, unstable: set[int], n_runs: int) -> set[int]:
        """Count the calibration and mask *unstable*; shared by both verdict paths."""
        shm = self.shm_cov
        self._stability_calibrations += 1
        if not unstable:
            # Hashes diverged but the edge *sets* agree: ordering or trip
            # counts moved, not which code ran. Not an unstable-edge case.
            return set()

        newly = shm.mask_edges(unstable)
        self._unstable_edges |= unstable
        if newly:
            log.info(
                "Stability calibration: %d unstable edge(s) masked (%d total) after %d runs",
                newly,
                len(self._unstable_edges),
                n_runs,
            )
        return unstable

    def _stability_veto(self, dropped: int, n_runs: int) -> bool:
        """True when dropped edges make a set/slot divergence meaningless."""
        if dropped:
            # The verdict this function reaches is "these edges did not
            # reproduce, so they are nondeterministic", and masking is
            # permanent. A saturated table makes that inference invalid: an
            # edge whose probe window is full is discarded, and WHICH edge
            # loses the slot depends on arrival order against whatever the
            # previous execution left behind (reset_edge_map bumps a tag, it
            # does not clear the table). The same input, firing the same
            # edges in the same order, can therefore report different edge
            # sets across runs with no nondeterminism in the target at all.
            #
            # Measured on an 8192-entry table with a fixed 4000-guard
            # sequence and only the prior occupancy differing: three runs
            # shared 819 edges out of a 2,507-edge union. This function would
            # have masked the other 1,688 -- every one of them perfectly
            # reproducible -- and never unmasked them.
            #
            # Abstaining rather than masking a subset is the only available
            # answer: from the edge sets alone there is no way to tell which
            # divergences were drops. One drop is enough, because one drop is
            # one edge this run will never see; there is no threshold below
            # which the set diff becomes trustworthy again.
            self._stability_calibrations += 1
            log.info(
                "Stability calibration skipped: %d edge(s) dropped to a full map "
                "during %d runs — set divergence is not evidence of instability "
                "while coverage is being discarded",
                dropped,
                n_runs,
            )
            return True

        return False

    def discovery_rate(self):
        return self._stats.discovery_rate()

    def _run_crash_replays(self, budget_ms: float = 200):
        return self._stats.run_crash_replays(budget_ms)

    def _run_crash_tmin(self) -> None:
        self._crash_shrinker.tick()

    def _run_crash_gdb(self) -> None:
        self._crash_gdb.tick()

    def _run_sanitizer_replays(self, budget_ms: float = 200):
        """Replay crashes on ASAN/UBSAN targets for sanitizer reports.

        Runs in subprocess mode (fork+exec with LD_PRELOAD) because
        ASAN detection doesn't work in-process via ctypes/direct_lite.
        """
        t0 = time.monotonic()
        pending = [
            (sig, info)
            for sig, info in self._crash_sanitizer_replays.items()
            if info["asan"] is None or info["ubsan"] is None
        ]
        for sig, info in pending:
            if (time.monotonic() - t0) * 1000 > budget_ms:
                break

            data = info["data"]

            # Replay on ASAN target
            if self.asan_target and info["asan"] is None:
                info["asan"] = self._sanitizer_replay(self.asan_target, data, self._setup_asan_env)

            # Replay on UBSAN target
            if self.ubsan_target and info["ubsan"] is None:
                info["ubsan"] = self._sanitizer_replay(
                    self.ubsan_target, data, self._setup_ubsan_env
                )

            # Save reports when both are done (or one is done and the other is absent)
            if self._sanitizer_replay_done(info):
                self._save_sanitizer_reports(sig, info)

    def _sanitizer_replay(self, target, data: bytes, setup_env) -> dict:
        """Run *data* on one sanitizer build; the replay record for that build."""
        from fuzzer_tool.adapters.process import run_target_stdin
        from fuzzer_tool.core.sanitizer import SanitizerReport

        env = os.environ.copy()
        setup_env(env)
        try:
            rc, stderr, _ = run_target_stdin(target, data, self.timeout, env=env)
            report = SanitizerReport.parse(stderr)
            return {
                "rc": rc,
                "report": report.to_dict() if report and report.is_valid() else None,
                "stderr": stderr[:4096],
            }
        except Exception as e:
            return {"rc": -2, "error": str(e)}

    def _sanitizer_replay_done(self, info: dict) -> bool:
        """Both replays done, or the one configured sanitizer build is."""
        return bool(
            info["asan"] is not None
            and info["ubsan"] is not None
            or self.asan_target
            and info["asan"] is not None
            and not self.ubsan_target
            or self.ubsan_target
            and info["ubsan"] is not None
            and not self.asan_target
        )

    @staticmethod
    def _setup_asan_env(env: dict) -> None:
        """Set LD_PRELOAD and ASAN_OPTIONS for an ASAN-instrumented target."""
        from fuzzer_tool.adapters.sanitizer_env import (
            ASAN_RELEASE_TO_OS,
            ASAN_STRICT_DEFAULTS,
            _resolve_asan,
            asan_strict_enabled,
        )

        libasan = _resolve_asan()
        if libasan:
            ld_preload = env.get("LD_PRELOAD", "")
            parts = [p for p in ld_preload.split(":") if p] if ld_preload else []
            parts.insert(0, libasan)
            env["LD_PRELOAD"] = ":".join(parts)
        asan_opts = env.get("ASAN_OPTIONS", "")
        opt_parts = [p for p in asan_opts.split(":") if p] if asan_opts else []
        seen = {p.split("=")[0] for p in opt_parts}
        for opt in (
            "halt_on_error=0",
            "abort_on_error=0",
            "detect_leaks=0",
            "detect_odr_violation=0",
            ASAN_RELEASE_TO_OS,
            *(ASAN_STRICT_DEFAULTS if asan_strict_enabled() else ()),
        ):
            key = opt.split("=")[0]
            if key not in seen:
                opt_parts.append(opt)
                seen.add(key)
        env["ASAN_OPTIONS"] = ":".join(opt_parts)

    @staticmethod
    def _setup_ubsan_env(env: dict) -> None:
        """Set UBSAN_OPTIONS for an UBSAN-instrumented target."""
        ubsan_opts = env.get("UBSAN_OPTIONS", "")
        opt_parts = [p for p in ubsan_opts.split(":") if p] if ubsan_opts else []
        seen = {p.split("=")[0] for p in opt_parts}
        for opt in ("halt_on_error=1", "abort_on_error=1", "print_stacktrace=1"):
            key = opt.split("=")[0]
            if key not in seen:
                opt_parts.append(opt)
                seen.add(key)
        env["UBSAN_OPTIONS"] = ":".join(opt_parts)

    @staticmethod
    def _setup_msan_env(env: dict) -> None:
        """Set MSAN_OPTIONS for an MSan-instrumented target (OSS-Fuzz defaults)."""
        from fuzzer_tool.adapters.sanitizer_env import _MSAN_DEFAULTS

        msan_opts = env.get("MSAN_OPTIONS", "")
        opt_parts = [p for p in msan_opts.split(":") if p] if msan_opts else []
        seen = {p.split("=")[0] for p in opt_parts}
        opt_parts += [o for o in _MSAN_DEFAULTS if o.split("=")[0] not in seen]
        env["MSAN_OPTIONS"] = ":".join(opt_parts)

    def _save_sanitizer_reports(self, sig: str, info: dict) -> None:
        """Write ASAN/UBSAN reports as JSON alongside the crash file."""
        import json as _json

        report_path = self.crashes_dir / f"{sig[:16]}_sanitizer_report.json"
        try:
            existing = {}
            if report_path.exists():
                existing = _json.loads(report_path.read_text())
            existing.update(
                {
                    "asan_result": info.get("asan"),
                    "ubsan_result": info.get("ubsan"),
                }
            )
            report_path.write_text(_json.dumps(existing, indent=2))
        except Exception:
            log.warning("Failed to save sanitizer report for sig=%s", sig)

    def _print_run_summary(self):
        return self._stats.print_run_summary()

    def _dump_stats(self):
        return self._stats.dump_stats()

    def _dump_coverage_report(self):
        return self._stats.dump_coverage_report()

    def _append_coverage_log(self):
        return self._stats.append_coverage_log()

    def _update_te_causal_map(self):
        return self._stats.update_te_causal_map()

    def _update_causal_sector(self):
        return self._stats.update_causal_sector()

    def _get_te_weighted_position(self, input_length: int):
        return self._stats.get_te_weighted_position(input_length)

    def _get_phase_weighted_position(self, input_length: int, stride: int | None):
        return self._stats.get_phase_weighted_position(input_length, stride)

    def _colorize_seed(self, data: bytes):
        """Colorization taints for ``data``, or ``None`` when disabled.

        AFL++/Redqueen colorization replaces every byte it can while holding
        the execution path fixed. What survives is the set of bytes the
        target actually reads, and what gets replaced is a *taint region* --
        provably path-irrelevant.

        The redqueen match loop needs this because it accepts every literal
        occurrence of a comparison operand as an input-to-state candidate,
        filtered only by ``len(op_a) >= 2``. A two-byte operand hits a 4 KiB
        input roughly sixteen times by chance, each coincidence becomes an
        entry in a list capped at 50, and the operator then substitutes at a
        random one. Colorization is what tells the two apart.

        Off by default (``--colorize``). It costs real executions -- up to
        ``2 * len(data)``, bounded here to keep a large seed from stalling
        the loop -- and buys precision, not throughput, so the trade needs
        measuring per target before it becomes a default. Results are cached
        per seed; a seed is colorized at most once.

        Returns None when disabled, unavailable, or the budget was spent
        without a usable answer. Callers treat None as "no filtering",
        which is the pre-existing behaviour.
        """
        if not getattr(self, "colorize", False):
            return None
        if not data or self.shm_cov is None:
            return None

        cache = self._colorize_taint_cache
        key = hash(data)
        if key in cache:
            return cache[key]

        def exec_fn(candidate: bytes) -> int:
            """Path checksum for one execution. 0 means 'unknown'."""
            try:
                self._runner.run_target(candidate)
            except Exception:
                return 0
            path_hash = self.shm_cov.read_path_hash()
            if path_hash == 0:
                # Shim without the rolling hash: fall back to the edge set,
                # which is coarser (order- and multiplicity-insensitive) but
                # still separates different paths.
                edges = self._get_current_edge_set()
                path_hash = self.shm_cov.compute_path_hash_from_edges(edges) if edges else 0
            return path_hash

        try:
            from fuzzer_tool.core.colorization import colorize

            result = colorize(
                bytes(data),
                exec_fn,
                use_type_aware=True,
                max_execs=self._colorize_budget(data),
                rng=self._rng,
                mode=self.colorize_mode,
            )
        except Exception:
            log.debug("colorization failed for a seed; continuing unfiltered", exc_info=True)
            cache[key] = None
            return None

        self.exec_count += result.exec_count
        self._colorize_execs += result.exec_count
        taints = result.taints or None

        # Bounded cache: colorization is per-seed and the corpus grows.
        if len(cache) > 512:
            cache.clear()
        cache[key] = taints
        return taints

    def _colorize_budget(self, data: bytes) -> int:
        """Executions one colorization of *data* may spend."""
        return min(2 * len(data), self.colorize_max_execs)

    def _cached_taints(self, data: bytes):
        """Taints ``_colorize_seed`` already found for *data*; never executes."""
        return self._colorize_taint_cache.get(hash(bytes(data)))

    def _rewind_cmplog_shim(self) -> None:
        """Rewind the direct_lite shim's cmplog offset after a collect."""
        runner = self._inprocess_runner
        if not (runner and runner.direct_lite and runner._lib):
            return
        # getattr, not `runner._lib.__cmplog_reset`: inside a class body that
        # attribute is name-mangled to `_Fuzzer__cmplog_reset` and never resolves.
        reset = getattr(runner._lib, "__cmplog_reset", None)
        if reset is None:
            return
        try:
            reset()
        except OSError as e:
            log.debug("__cmplog_reset failed: %s", e)

    def _rescope_cmplog_shim(self) -> None:
        """Fresh shim dedup scope: campaign scope would hide this exec's repeats."""
        runner = self._inprocess_runner
        if not (runner and runner.direct_lite and runner._lib):
            return
        # getattr: name mangling, see _rewind_cmplog_shim.
        rescope = getattr(runner._lib, "__cmplog_rescope", None)
        if rescope is None:
            return

        rescope()

    def _cmplog_records(self, mode: CmplogRecords) -> None:
        """Switch the direct_lite shim's record emission; no-op on old builds."""
        if mode is self._cmplog_records_mode:
            return
        runner = self._inprocess_runner
        if not (runner and runner.direct_lite and runner._lib):
            return
        # getattr: name mangling, see _rewind_cmplog_shim.
        pause = getattr(runner._lib, "__cmplog_pause", None)
        if pause is None:
            return

        pause(mode.value)
        self._cmplog_records_mode = mode

    def _add_dict_tokens(self, tokens: list[bytes]) -> None:
        """Append unseen cmplog tokens to the dictionary."""
        if not hasattr(self, "_dict_set"):
            self._dict_set = set(self.dictionary)
            self._dict_eps_window = []
            self._dict_last_prune = 0
        for token in tokens:
            if token and token not in self._dict_set:
                self.dictionary.append(token)
                self._dict_set.add(token)

    def _i2s_probe(self, data: bytes) -> list[tuple[bytes, bytes]] | None:
        """Compare pairs from one cmplog run of *data*; None without cmplog.

        Drains first so records from earlier runs are not attributed to
        *data*. FIFO sink caveat: records the drain thread has not yet read
        land in the next drain, so a probe can come back short.
        """
        cmplog = self._cmplog
        if cmplog is None:
            return None

        # Drained tokens are marked known by cmplog; the dictionary must get
        # them. probe=True: report the pairs but leave the pool to the
        # regular collect rounds -- a search runs this up to hundreds of
        # times and its one-byte mutants are not fuzzer mutations.
        self._add_dict_tokens(cmplog.collect_tokens(probe=True))
        self._rewind_cmplog_shim()
        self._rescope_cmplog_shim()
        self._cmplog_records(CmplogRecords.ON)
        self._runner.run_target(data)
        self.exec_count += 1
        self._reset_cmplog()
        self._add_dict_tokens(cmplog.collect_tokens(probe=True))
        self._rewind_cmplog_shim()
        return list(cmplog.last_pairs)

    def _grimoire_run(self, data: bytes) -> set[int]:
        """Edge ids reached by one run of *data* (--grimoire probe)."""
        self._run_target(data)
        self.exec_count += 1
        return self._get_current_edge_set()

    def _maybe_collect_weizz_tags(self, data: bytes) -> None:
        """Passive Weizz structure-tag collection for one coverage-gaining seed.

        Once-per-lineage: if ``seed_meta`` already carries a non-dirty RLE
        map for this exact byte string, skip. Size-gated by
        ``weizz_tags_max_len``. Does not run the differential path (that
        stays available via ``get_deps`` for callers that need causality).
        """
        if not data or self._cmplog is None:
            return
        meta = self.seed_meta.get(data)
        if meta is not None:
            existing = meta.get("weizz_tags_rle")
            if existing and not meta.get("weizz_tags_dirty", False):
                return
        try:
            from fuzzer_tool.core.weizz_tags import (
                TagCollectorConfig,
                attach_tags_to_meta,
                collect_structure_map,
            )

            # Cached only: colorizing every admitted seed here cost up to
            # 2*len runs each; FuzzRound._colorize amortizes it instead.
            taints = self._cached_taints(data) if self.colorize else None
            smap = collect_structure_map(
                data,
                self._cmplog,
                colorization_result=taints,
                config=TagCollectorConfig(max_input_len=self.weizz_tags_max_len),
            )
            if smap is None or smap.ntypes == 0:
                return
            if meta is None:
                meta = {
                    "fuzz_count": 0,
                    "coverage_edges": 0,
                    "momentum": 0.0,
                    "edge_bitmap": bytearray(0),
                    "redqueen_offsets": [],
                    "added_at": clock_of(self).time(),
                    "record_stride": None,
                    "seed_passed_det": False,
                }
                self.seed_meta[data] = meta
            meta = attach_tags_to_meta(meta, smap)
            self._weizz_tags_collected += 1
        except Exception:  # noqa: BLE001 — never take down the fuzz loop
            log.debug("weizz tag collection failed", exc_info=True)

    def _metropolis_accept_p(self, parent: bytes, mutant_edges: set[int]) -> float:
        """Admission probability for a non-improving mutant of *parent*.

        ``ΔE = |P| / |M ∪ P|`` against the parent's recorded path (see
        core/metropolis.py). ``.get`` so an untracked parent is not inserted.
        """
        parent_edges = self._edge_tracker.seed_edges.get(self._seed_key(parent), set())
        delta_e = path_energy(mutant_edges, parent_edges)
        return accept_prob(delta_e, self._temperature)

    def _get_current_edge_set(self) -> set[int]:
        """Return the set of currently-active edge IDs.

        Works for sparse-entry SHM (edge_id from struct entries) and
        byte-bitmap ptrace coverage (non-zero byte positions).
        """
        return self._stats.get_current_edge_set()

    def _get_current_edge_array(self) -> "np.ndarray":
        """Currently-active edge ids as an array (see ``_get_current_edge_set``)."""
        return self._stats.get_current_edge_array()

    def _current_scheduling_badness(self) -> float:
        """Badness score in [0, 1] for badness-indexed scheduler floors.

        Reads the coverage-regime classifier already maintained by
        `_regime` (``core/analyzers/analyzer_coverage_regime.py`` --
        SUBCRITICAL/CRITICAL/SUPERCRITICAL) and maps it to a scalar via
        ``core.badness_floor.badness_from_regime``. No new signal: this
        only translates an existing one into a form ``OpKatzScheduler``'s
        (and, potentially, other schedulers') exploration floor can key
        off of. See docs/handover/handover_badness_indexed_floor_2026-09-21.md.

        `self._regime` may not exist yet the first time this is called
        (`_op_katz` is constructed earlier in `__init__` than
        `_regime`, and its own `badness_fn` is only invoked later, during
        `select_op` calls in the fuzzing loop, by which point `__init__`
        has finished -- the `getattr` default is defensive insurance
        against that ordering changing, not insurance this is expected to
        need at runtime).
        """
        from fuzzer_tool.core.badness_floor import badness_from_regime

        regime_detector = getattr(self, "_regime", None)
        regime = getattr(regime_detector, "regime", None)
        return badness_from_regime(regime)

    def _read_runtime_avg_distance(self) -> float | None:
        """Read the per-execution average distance from the SHM tail.

        Returns the unscaled average when the target reported valued
        blocks (dist_count > 0), else None (fall back to Python-side
        distance computation).
        """
        shm = (
            self._target_shm_covs.get(self.target, self.shm_cov)
            if self.multi_targets
            else self.shm_cov
        )
        if shm is None:
            return None
        try:
            dist_sum, dist_count = shm.read_distance_tail()
        except (AttributeError, OSError):
            return None
        if dist_count <= 0:
            return None
        return dist_sum / dist_count / 100.0

    def _block_distance(self) -> float | None:
        """Distance over the block addresses ptrace hit this exec.

        ptrace is the only Python-side channel with real block addresses;
        SHM/ptrace edge ids are hashes and never denote a block. None
        without ptrace or without a hit.
        """
        cov = self.ptrace_cov
        if self._distance is None or cov is None:
            return None

        blocks = cov.blocks_hit()
        if not blocks:
            return None
        return self._distance.seed_distance({(b, b) for b in blocks})

    def _exec_distance(self) -> float | None:
        """This exec's distance: SHM tail, else ptrace blocks, else None."""
        if self._distance is None:
            return None

        runtime_avg = self._read_runtime_avg_distance()
        if runtime_avg is not None:
            return runtime_avg
        return self._block_distance()

    def _tag_seed_distance(self, seed: bytes) -> None:
        """Calibration: tag a seed with its measured distance.

        aflgo/go rank by avg_distance, so seeds need it before their first
        mutant. A seed that already carries one keeps it.
        """
        if self._distance is None:
            return
        meta = self.seed_meta.get(seed)
        if meta is None or "avg_distance" in meta:
            return

        dist = self._exec_distance()
        if dist is not None:
            meta["avg_distance"] = dist
        if self._waypoints is not None:
            stratum = self._waypoints.stratum_of(self._waypoint_bmp.read_and_clear())
            meta["waypoint"] = stratum
            self._waypoints.admit(stratum)

    def _warn_no_dist_source(self) -> None:
        """Warn once: directed mode on, but nothing measures real blocks.

        Only the SHM distance tail (distance-instrumented build) and ptrace
        (breakpoints at block addresses) yield per-block distance; edge ids
        are hashes. Callers have ruled out the SHM tail.
        """
        if self._distance is None or self.ptrace_cov is not None:
            return
        if getattr(self, "_no_dist_warned", False):
            return

        self._no_dist_warned = True
        msg = (
            "--target-functions: target lacks the distance channel and coverage "
            "is not ptrace, so seed distance is never measured (aflgo/go schedules "
            "run without it). Build with tools/build_targets.sh --distance, or use --no-shm."
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _format_elapsed(self):
        return self._stats.format_elapsed()

    @property
    def aborted(self) -> bool:
        """Whether run() ended on an unexpected error rather than a stop."""
        return self._aborted_by_error

    def print_stats(self):
        return self._stats.print_stats()

    def _print_branch_density(self) -> None:
        """Static branch density: conditional branches per KB of .text."""
        from fuzzer_tool.core.elf import branch_density

        if not self.multi_targets:
            # From the cached profile: decoding .text is 66 s on ffmpeg.
            bd = self._profile.text_branch_density
            if bd is not None:
                print(f"[*] Branch density: {bd:.1f} cond branches/KB")
            return

        bd_total = 0
        bd_count = 0
        for t in self.multi_targets:
            bd = branch_density(t)
            if bd is not None:
                name = os.path.basename(t)
                print(f"[*] Branch density: {name} {bd:.1f} cond branches/KB")
                bd_total += bd
                bd_count += 1
        if bd_count > 1:
            print(f"[*] Branch density: avg {bd_total / bd_count:.1f} cond branches/KB")

    def _stats_tick_report(self) -> None:
        """Print the stats line, or under quiet_stats only sample eps.

        The eps window backs _stats_effective_interval; skipping the sample
        with the print left it empty and ran the tick on every exec.
        """
        if self.quiet_stats:
            self._stats.sample_eps()
            return

        self.print_stats()

    def _last_avg_eps(self) -> float:
        """Mean of the last `_eps_history_max` avg-eps samples.

        Returns 0 until the window is full, so callers fall back to a fixed
        interval instead of chasing the unstable first EPS readings.
        """
        if len(self._eps_history) < self._eps_history_max:
            return 0.0
        return sum(self._eps_history) / len(self._eps_history)

    def _stats_effective_interval(self) -> int:
        """Stats-tick spacing in execs.

        The first tick uses ~1 second of work (1x EPS) so the first [*] execs
        line appears promptly; subsequent ticks space at ~10 seconds of work
        using 10x the mean of the last 10 avg-eps samples rather than a single
        raw reading.  Before the window fills, the fixed stats interval is
        used (the first samples are too unstable to trust).
        """
        if not self._eps_history:
            elapsed = max(clock_of(self).time() - self.start_time, 1e-9)
            eps_now = (self.exec_count - self._resume_baseline_exec) / elapsed
            if eps_now <= 0:
                return self.stats_interval
            return max(1, int(eps_now))
        last_avg_eps = self._last_avg_eps()
        if last_avg_eps <= 0:
            return self.stats_interval
        return max(1, int(10 * last_avg_eps))

    def _continuum_graph(self) -> dict:
        """Frontier adjacency from edge co-occurrence, refreshed on a budget.

        ``edge_cooccurrence`` walks every seed's edge set to build its
        edge->seeds map, so it is O(sum of seed edge counts) per call --
        affordable occasionally, not every tick (Hard Rule 41).  The cached
        graph is reused in between; a stale graph only softens the pressure
        gradient, it cannot select an operator the caller did not offer.
        """
        self._continuum_graph_tick += 1
        stale = self._continuum_graph_tick % CONTINUUM_GRAPH_TICKS == 1
        if self._continuum_adjacency and not stale:
            return self._continuum_adjacency

        adjacency: dict[int, set[int]] = {}
        for edge_a, edge_b, _jaccard in self._edge_tracker.edge_cooccurrence(
            top_k=CONTINUUM_GRAPH_PAIRS
        ):
            adjacency.setdefault(edge_a, set()).add(edge_b)
            adjacency.setdefault(edge_b, set()).add(edge_a)

        self._continuum_adjacency = adjacency
        return adjacency

    def _observe_continuum(self, delta: int, hit_counts: dict) -> None:
        """Recompute the steady continuum fields for this tick."""
        if self._continuum is None:
            return

        stats = self.mc.bandit_stats() if (self.mc and self.mc_bandit) else {}
        wins = sum(s for s, _f in stats.values())
        losses = sum(f for _s, f in stats.values())
        total = wins + losses
        failure_rate = losses / total if total > 0 else 0.0

        self._continuum.observe(
            occupancy=hit_counts,
            adjacency=self._continuum_graph(),
            velocity=float(delta),
            failure_rate=failure_rate,
        )

    def _record_entropy_sample(self, sh):
        """Append a Shannon-entropy sample and trim history to a bounded size."""
        self._entropy_execs.append(self.exec_count)
        self._entropy_vals.append(sh)
        if len(self._entropy_execs) > ENTROPY_HISTORY_MAX:
            self._entropy_execs = self._entropy_execs[-ENTROPY_HISTORY_TRIM:]
            self._entropy_vals = self._entropy_vals[-ENTROPY_HISTORY_TRIM:]

    def _compute_entropy_flat(self):
        """Return whether the recent Shannon-entropy rate of change is flat.

        Returns True if entropy has been flat over the last N samples,
        False if it is still changing (redistribution, not stagnation),
        or None if there aren't enough samples yet to measure the rate.
        """
        if len(self._entropy_execs) < ENTROPY_WINDOW:
            return None
        recent_execs = self._entropy_execs[-ENTROPY_WINDOW:]
        recent_vals = self._entropy_vals[-ENTROPY_WINDOW:]
        dt = recent_execs[-1] - recent_execs[0]
        if dt <= 0:
            return None
        dS = abs(recent_vals[-1] - recent_vals[0])
        entropy_rate = dS / dt
        return entropy_rate < ENTROPY_FLAT_THRESHOLD

    def _derive_stall_seed(self) -> int:
        """Return the seed to apply for the current stall reseed.

        When the run was given a seed, the new seed is a pure function of
        ``(self.seed, self._stall_reseed_count)`` — not of the draw history,
        which varies with target execution timing — so a seeded run stays
        reproducible across the reseed. Without a seed the base is
        ``UNSEEDED_STALL_BASE``, never OS entropy: unseeded pools are fixed
        too, so an unseeded run stays reproducible.

        Returns:
            A seed in ``[0, 2**32)``.
        """
        base = UNSEEDED_STALL_BASE if self.seed is None else self.seed
        x = (base + self._stall_reseed_count * SEED_MIX_GAMMA) & SEED_MASK_64
        x = ((x ^ (x >> 30)) * SEED_MIX_A) & SEED_MASK_64
        x = ((x ^ (x >> 27)) * SEED_MIX_B) & SEED_MASK_64
        x ^= x >> 31
        return x & SEED_MASK_32

    def _reseed_after_stall(self) -> int:
        """Reseed every RNG the mutation hotpath draws from.

        A stall means the current mutation trajectory has stopped producing
        edges. Recovery already widens *what* is mutated; reseeding changes
        *which* stream those choices come from, so a resumed run does not
        replay the same exhausted sequence.

        Both streams are reseeded together, matching how ``__init__``
        seeds them: the default ``RandPool`` drives the fallback choices, and
        ``self._rng`` backs the mutation hotpath and every scheduler. Nothing
        draws from the legacy global ``np.random``. ``RandPool.reseed`` also drops
        the pre-fetched pool, which would otherwise keep dispensing
        old-stream values for another ``_POOL_ENTRIES`` draws.

        Returns:
            The seed that was applied.
        """
        self._stall_reseed_count += 1
        new_seed = self._derive_stall_seed()
        reseed_default_rand_pool(new_seed)
        if _HAS_NUMPY:
            self._rng.reseed(new_seed)
        self._last_stall_seed = new_seed
        print(f"[*] Reseeded RNG → {new_seed} (stall reseed #{self._stall_reseed_count})")
        self._report_rng_structure(new_seed)  # the new streams, before they run
        return new_seed

    def _stall_recovery_enter(self, reason: str, execs_since_edge: int) -> None:
        """Engage the stall relay and open a new telemetry cycle."""
        prev = self._stall_last_engage_exec
        self._stall_recovery_count += 1
        self._stall_recovery_active = True
        self._vp_on_stall()
        self._stall_engaged_at = self.exec_count
        self._stall_last_engage_exec = self.exec_count
        self._stall_edges_in_recovery = 0
        print(
            f"\n[*] STALL #{self._stall_recovery_count}: {reason} in "
            f"{execs_since_edge} execs, switching to random mode"
        )
        if prev is not None:
            # Engage-to-engage spacing is the relay period. Recorded on
            # engage rather than on release because a campaign that ends
            # mid-recovery would otherwise drop its last period silently.
            self._stall_cycles.append(
                {
                    "engage_exec": prev,
                    "period": self.exec_count - prev,
                    "edges_in_recovery": self._stall_cycle_edges,
                    "recovery_execs": self._stall_cycle_execs,
                }
            )
        self._stall_cycle_edges = 0
        self._stall_cycle_execs = 0

    def _stall_note_coverage(self, n_new: int) -> bool:
        """Credit ``n_new`` edges to the relay; return True if it released.

        Deliberately a method and not an inline block in the fuzz loop. The
        release condition is what ``--stall-release-edges`` tunes, so a test
        that mirrors it inline cannot detect the condition changing -- the
        first version of tests/test_regression_stall_relay.py did mirror it,
        and stripping the dwell from production left all 13 cases passing.

        The dwell is counted in EDGES, not execs: a burst of ``n`` arriving
        in one exec satisfies a dwell of ``n`` immediately, because the dwell
        asks for evidence of renewed discovery, not for elapsed time.
        """
        if not self._stall_recovery_active or n_new <= 0:
            return False
        self._stall_edges_active += n_new
        self._stall_edges_in_recovery += n_new
        if self._stall_edges_in_recovery < self._stall_release_edges:
            return False
        print(
            f"\n[*] RECOVERED: found {self._stall_edges_in_recovery} new edges "
            f"by exec {self.exec_count}, resuming normal mode"
        )
        self._stall_recovery_exit("new coverage")
        return True

    def _stall_recovery_exit(self, reason: str) -> None:
        """Release the stall relay. The single definition of the exit.

        Three call sites used to assign ``_stall_recovery_active = False``
        directly (new coverage, the SUPERCRITICAL regime clear, and the
        release dwell), which is how a release condition ends up with three
        slightly different meanings. Everything that must happen on release
        -- cycle accounting, dwell reset -- happens here or nowhere.
        """
        if not self._stall_recovery_active:
            return
        self._stall_recovery_active = False
        self._stall_cycle_edges = self._stall_edges_in_recovery
        if self._stall_engaged_at is not None:
            self._stall_cycle_execs = self.exec_count - self._stall_engaged_at
        self._stall_edges_in_recovery = 0
        self._stall_release_reason = reason

    def _stall_relay_stats(self) -> dict:
        """Relay period and amplitude, for tuning anything built on top.

        ``amplitude`` is the ratio of discovery rate while engaged to
        discovery rate while released -- the open question Tier 1.2 of the
        control-theory handover cannot answer without it, since adding
        release dwell trades switching frequency for duty cycle and which
        side of that trade is better depends entirely on whether recovery
        mode is more or less productive per exec than normal mode.

        A ratio above 1.0 says recovery earns its execs and more dwell is
        probably right; below 1.0 says the relay should be released sooner,
        not held longer. Returns ``None`` for fields with no data rather
        than 0.0: never-measured and measured-zero are different answers.
        """
        idle_execs = max(0, self.exec_count - self._stall_recovery_execs)
        total_edges = self._edge_tracker.get_cumulative_edge_count()
        idle_edges = max(0, total_edges - self._stall_edges_active)
        active_rate = (
            self._stall_edges_active / self._stall_recovery_execs
            if self._stall_recovery_execs > 0
            else None
        )
        idle_rate = idle_edges / idle_execs if idle_execs > 0 else None
        periods = [c["period"] for c in self._stall_cycles if c.get("period")]
        return {
            "cycles": len(self._stall_cycles),
            "engagements": self._stall_recovery_count,
            "release_edges": self._stall_release_edges,
            "period_mean": sum(periods) / len(periods) if periods else None,
            "period_min": min(periods) if periods else None,
            "period_max": max(periods) if periods else None,
            "duty": (self._stall_recovery_execs / self.exec_count if self.exec_count > 0 else None),
            "edges_active": self._stall_edges_active,
            "edges_idle": idle_edges,
            "rate_active": active_rate,
            "rate_idle": idle_rate,
            "amplitude": (
                active_rate / idle_rate
                if active_rate is not None and idle_rate not in (None, 0.0)
                else None
            ),
        }

    def _refill_format_seeds(self) -> None:
        """Queue field-targeted variants of the last fuzzed seed.

        Runs on the stats tick, at most every FORMAT_SEED_EVERY_EXECS execs
        and only once the previous batch is drained. mutate() hands out one
        per round, so each goes through the normal exec/coverage/save path.
        """
        learner = self._format_learner
        if learner is None or self._format_seed_queue:
            return
        if self.exec_count - self._format_seed_exec < FORMAT_SEED_EVERY_EXECS:
            return

        base = getattr(self, "_last_parent_seed", None)
        if not base or not learner.hypotheses:
            return
        self._format_seed_exec = self.exec_count

        # One generator for the whole run so its stats accumulate.
        gen = self._format_seed_generator
        if gen is None:
            gen = FormatSeedGenerator(learner.hypotheses, rng=self._rng)
            self._format_seed_generator = gen
        else:
            gen.set_fields(learner.hypotheses)

        limit = self.max_len
        for s in gen.generate(base, n_seeds=FORMAT_SEED_BUDGET):
            self._format_seed_queue.append(s.data[:limit] if limit > 0 else s.data)

    def _maybe_trigger_stall_recovery(self, execs_since_edge):
        """Activate stall recovery unless entropy shows active redistribution.

        Entropy rate confirmation: if entropy is still changing, this is
        redistribution among existing edges, not genuine stagnation, so
        recovery is skipped this round. If there aren't enough samples yet
        to measure the rate (`entropy_flat is None`), fall back to the
        no-new-edges signal alone.

        structure function confirmation: the noise type of the incremental edge
        discovery rate provides a leading indicator. White noise = normal
        exploration (skip stall). Flicker noise = correlated discoveries
        approaching saturation (reduce threshold). Random walk = integrated
        signal, likely genuine stall (bypass entropy gate).

        Dispersion index override: complements structure function by resolving
        a blind spot — a buffer dominated by zeros (genuine stall) and a
        buffer with rare bursts of discoveries (bursty exploration) both
        produce near-zero structure-function deviation, but dispersion index D tells
        them apart: D › 1.5 = bursty (override stall), D « 0.3 = stall.
        """
        entropy_flat = self._compute_entropy_flat()
        if entropy_flat is False:
            return False

        # Consult Structure-function detector for noise-type signal
        noise = self._structure_fn.noise_type()
        structure_slope = self._structure_fn.noise_slope()
        dispersion = self._structure_fn.dispersion()
        reason = self._stall_reason(entropy_flat, noise, structure_slope, dispersion)

        # Dispersion index override: a *significantly* overdispersed D
        # (chi-squared dispersion test, not a fixed cutoff — see
        # StructureFunctionDetector.is_overdispersed) means clusters of
        # discoveries with gaps — NOT a stall even if structure-function says stalled.
        if self._structure_fn.is_overdispersed():
            return False

        # Noise-type gating and threshold adjustment
        if noise == "active":
            # Random exploration is normal — don't stall even if entropy is flat
            return False
        if not self._stall_gate_open(noise, execs_since_edge, entropy_flat):
            return False

        # Check coverage growth model for saturation
        growth = self._edge_tracker.coverage_growth_model()
        if growth["confidence"] > 0.3 and growth["current_rate"] < 0.001:
            reason += " + near-saturation"

        # Check German tank efficiency for additional saturation signal
        gt = self._edge_tracker.german_tank_estimate()
        if gt["efficiency"] < 0.05:  # < 5% of estimated edge space discovered
            reason += " + efficient_german_tank"

        # Where the executions' hits went since coverage last grew, against
        # the window that ended in that discovery.  A fall with the raw edge
        # count flat is the collapse this reason had no equivalent of.
        reason += self._exec_perplexity.reason_suffix()

        self._stall_recovery_enter(reason, execs_since_edge)

        # Optionally reseed the RNGs so recovery explores a different
        # mutation stream rather than continuing the exhausted one.
        if self._reseed_on_stall:
            self._reseed_after_stall()

        # Optionally resize the coverage bitmap to reduce hash collision risk
        if self._resize_map_on_stall and self.shm_cov:
            self._stall_resize_map()
        return True

    def _stall_reason(self, entropy_flat, noise: str, structure_slope, dispersion) -> str:
        """Human-readable stall reason from the detector signals."""
        reason = "no new edges"
        if entropy_flat:
            reason += " + flat entropy"
        if noise != "unknown":
            reason += (
                f" + {noise} noise (slope={structure_slope:+.2f})"
                if structure_slope is not None
                else f" + {noise} noise"
            )
        if dispersion is not None:
            reason += f" + D={dispersion:.2f}"

        # What the edge signal cannot distinguish: a stall the campaign is
        # still driving into a comparison it never passes, versus a stall
        # where it stopped reaching that comparison at all. Both are "no new
        # edges for N execs"; the first wants budget on the wall, the second
        # wants the parent seeds back.
        if self._cmplog is not None:
            walls = self._cmplog.wall_summary()
            if walls:
                reason += f" + {walls}"

        return reason

    def _stall_gate_open(self, noise: str, execs_since_edge: int, entropy_flat) -> bool:
        """Noise-type threshold gate; False means not (yet) a stall."""
        effective_threshold = self._stall_threshold
        if noise == "fatiguing":
            # Pre-stall: discovery rate is trending down.
            # Halve the threshold to catch it earlier.
            effective_threshold = max(self._stall_threshold // 2, 100)
            if execs_since_edge < effective_threshold:
                return False

        if noise == "stalled":
            # Near-zero variance confirms genuine stall.
            # Bypass entropy gate and use minimal threshold.
            # Significantly underdispersed D (chi-squared test) further
            # confirms stall — use the most aggressive threshold.
            if self._structure_fn.is_underdispersed():
                effective_threshold = max(self._stall_threshold // 8, 25)
            else:
                effective_threshold = max(self._stall_threshold // 4, 50)

        # Without any detector signal (structure-function unknown + entropy unknown),
        # fall through to original behavior (trigger on no-new-edges alone).
        return not (noise not in ("fatiguing", "stalled", "unknown") and entropy_flat is None)

    def _stall_resize_map(self) -> None:
        """Grow the SHM coverage map on stall when the shim reports saturation."""
        # Ask the shim how many edges it had to throw away. Without this
        # the load factor is computed only from edges that survived, so
        # a saturated table looks under-full and never triggers a resize
        # — the exact case this recovery path exists for.
        dropped = self.shm_cov.read_dropped_edges()
        new_size = self._edge_tracker.recommended_map_size(dropped_edges=dropped)
        if dropped:
            pinned = " (shim counter pinned)" if self.shm_cov.drop_counter_saturated() else ""
            print(
                f"[!] Coverage map saturated: {dropped:,} edges dropped{pinned} — "
                f"coverage was lost, not merely delayed"
            )
        if new_size > self.shm_cov.size:
            current = self.shm_cov.size
            print(
                f"[*] Resizing SHM {current:,} → {new_size:,} entries "
                f"(stall-triggered, n={len(self._edge_tracker._global_edge_hits)}, "
                f"dropped={dropped:,})"
            )
            if not self.shm_cov.resize(new_size):
                return
            self.map_size = new_size
            # on_resize() sets map_size and clears only what a resize
            # actually invalidates — nothing, on the SHM path, since
            # edge IDs do not depend on map_size.
            self._edge_tracker.on_resize(new_size)
            # Drops recorded against the old table say nothing about the
            # new one; clearing keeps the next decision on fresh evidence.
            self.shm_cov.reset_dropped_edges()
            self._drop_resize_checked_at = self.exec_count
            os.environ["__AFL_SHM_ID"] = self.shm_cov.env_id
            os.environ["AFL_MAP_SIZE"] = str(new_size)
            if self._inprocess_runner:
                self._inprocess_runner.update_shm_after_resize(
                    self.shm_cov._ptr, new_size, self.shm_cov.env_id
                )
            if self._forkserver:
                self._forkserver.update_shm_after_resize(self.shm_cov.env_id, new_size)

    def _maybe_resize_on_drops(self) -> None:
        """Grow the map when the shim reports drops, without waiting for a stall.

        Drops were already consumed by ``_maybe_trigger_stall_recovery``, but
        only there -- and that path does not run until ``--stall`` executions
        have passed with no new edge (default 1,000), and only when
        ``--resize-map-on-stall`` is set. So the one honest saturation signal
        in the system was read late, conditionally, and (while it was a
        16-bit packed field) pinned: measured at 1,953 drops per execution it
        reached its 65,535 ceiling after 34 executions, meaning every value
        that consumer ever read on a saturating target was the ceiling.

        A drop is not a symptom awaiting confirmation. It is the fuzzer being
        told, by the only component that can know, that coverage it will
        never see has already been discarded. Waiting for a stall to act on
        it inverts cause and effect: the stall is downstream of the lost
        coverage.

        Cheap and rate-limited on purpose -- one word read and a decision
        that returns 0 in the common case. The rate limit also stops a fresh
        table from being re-proposed on consecutive ticks before it has
        produced any evidence of its own.
        """
        if not self._resize_map_on_stall or self.shm_cov is None:
            return
        if self.exec_count - self._drop_resize_checked_at < self._drop_resize_interval:
            return
        self._drop_resize_checked_at = self.exec_count
        dropped = self.shm_cov.read_dropped_edges()
        if not dropped:
            return
        new_size = self._edge_tracker.recommended_map_size(dropped_edges=dropped)
        if new_size <= self.shm_cov.size:
            # Already at the cap, or the recommendation does not beat the
            # current size. Say so once rather than silently doing nothing: a
            # run losing coverage it cannot size its way out of is something
            # the operator should know about, and the stall path was the only
            # other place this was ever reported.
            if not self._drop_cap_warned:
                self._drop_cap_warned = True
                print(
                    f"[!] Coverage map saturated at {self.shm_cov.size:,} entries: "
                    f"{dropped:,} edges dropped and no larger map available "
                    f"(AFL_MAP_SIZE_MAX) — consider lowering __AFL_CTX_BITS"
                )
            return
        print(
            f"[*] Resizing SHM {self.shm_cov.size:,} → {new_size:,} entries "
            f"(drop-triggered, dropped={dropped:,})"
        )
        if not self.shm_cov.resize(new_size):
            return
        self.map_size = new_size
        self._edge_tracker.on_resize(new_size)
        self.shm_cov.reset_dropped_edges()
        os.environ["__AFL_SHM_ID"] = self.shm_cov.env_id
        os.environ["AFL_MAP_SIZE"] = str(new_size)
        if self._inprocess_runner:
            self._inprocess_runner.update_shm_after_resize(
                self.shm_cov._ptr, new_size, self.shm_cov.env_id
            )
        if self._forkserver:
            self._forkserver.update_shm_after_resize(self.shm_cov.env_id, new_size)

    def _run_chi2_operator_test(self) -> None:
        """Chi-squared test: do operators have different success rates?

        Builds a 2×K contingency table (operators × success/failure) and
        tests the null hypothesis that all operators share the same success
        probability.  Results are logged at ``info`` when significant.
        """
        from fuzzer_tool.core.chi_squared import (
            chi_squared_independence,
            cramers_v,
            drop_sparse_rows,
        )

        ops = sorted(set(self.op_counts.keys()) | set(self.op_success.keys()))
        if len(ops) < 2:
            return

        table: list[list[float]] = []
        for op in ops:
            total = self.op_counts.get(op, 0)
            success = self.op_success.get(op, 0)
            if total < 1:
                continue
            table.append([float(success), float(total - success)])

        # Rarely-run operators have expected cells << 5; their chi2 terms are
        # noise (one 1-for-1 op at a 1% base rate alone adds ~100).
        table = drop_sparse_rows(table)
        if len(table) < 2:
            return
        if not any(row[1] > 0 for row in table):
            return

        try:
            chi2, p, dof = chi_squared_independence(table)
            n = sum(sum(r) for r in table)
            v = cramers_v(chi2, n, len(table), 2)

            if p < 0.05:
                log.info(
                    "χ² op heterogeneity: χ²=%.2f, p=%.4f, V=%.3f, "
                    "%d operators — significant (p<0.05)",
                    chi2,
                    p,
                    v,
                    len(table),
                )
            else:
                log.debug(
                    "χ² op heterogeneity: χ²=%.2f, p=%.4f, V=%.3f, %d operators — not significant",
                    chi2,
                    p,
                    v,
                    len(table),
                )
        except Exception as ex:
            log.debug("Chi-squared test failed: %s", ex)

    def _record_seed_strategy_matches(self, score: float, elapsed: float | None = None) -> None:
        """Record the active seed strategy's Elo match against every OTHER
        eligible strategy in the current pool. Only the strategies that were
        actually selectable at pick time participate, so never-enabled
        strategies do not accrue phantom matches.
        """
        if not (self._use_elo and self._elo and self._seed_strategy):
            return
        seed_strategies = getattr(self, "_seed_strategy_pool", [])
        if self._seed_strategy not in seed_strategies:
            return
        self._elo.record_strategy_matches(
            f"seed_{self._seed_strategy}",
            [f"seed_{other}" for other in seed_strategies if other != self._seed_strategy],
            score,
            elapsed,
        )

    def _settle_positions(self, outcome: Outcome, weight: float) -> None:
        """Close the round for position schedulers: burn-front credit and,
        with the arena on, the Elo matches. Delocalised operators have no
        true offset and are not credited (see _DELOCALISED_OPS).
        """
        arena = getattr(self, "_position_arena", None)
        front = getattr(self, "_burn_front", None)
        if arena is None and front is None:
            return

        sites = [s for op, s in self._last_ops_with_sites if op not in _DELOCALISED_OPS]
        if arena is None:
            front.record(self._last_parent_seed, sites, outcome, weight)
            return

        score = weight if outcome is Outcome.GAIN else 0.0
        arena.settle(self._last_parent_seed, sites, outcome, weight, score)

    def _settle_targets(self, success: bool, weight: float) -> None:
        """Close the target arena's round: the target that ran, with this outcome."""
        arena = getattr(self, "_target_arena", None)
        if arena is None:
            return
        outcome = Outcome.GAIN if success else Outcome.MISS
        arena.settle(self._last_parent_seed, self._active_target_idx, outcome, weight)

    def _record_operator_strategy_matches(self, score: float, elapsed: float | None = None) -> None:
        """Record the active operator scheduler's Elo match against every other
        enabled scheduler. Only schedulers actually selected this run
        participate (random_stall is never recorded), so enabled-but-unused
        schedulers do not accrue phantom matches.
        """
        if not (self._use_elo and self._elo and self._meta_strategy):
            return
        if self._meta_strategy not in self._meta_strategy_used:
            return
        # Same list select_op offered, from the same function: an opponent
        # list kept by hand here drifted from the selection side twice (cmaes,
        # then kl_ducb/kl_swucb in one direction and fpl in the other).
        all_strategies = operator_strategy_pool(self)
        self._elo.record_strategy_matches(
            self._meta_strategy,
            [other for other in all_strategies if other != self._meta_strategy],
            score,
            elapsed,
        )

    def _check_canary_inspection(self) -> None:
        """Warn when a real scheduler is credibly below the canary floor.

        Called on the same cadence as ``apply_decay`` (every
        ``_elo_decay_interval`` recorded rounds), not every round --
        canary and its rivals both need ``min_matches`` accumulated for
        ``strategies_below_canary`` to say anything, so checking more
        often just repeats the same "not enough data yet" empty result.
        """
        # Only flag operator (non-seed) strategies below the canary floor.
        # Seed strategies have their own separate seed-canary floor check below.
        flagged = self._elo.strategies_below_canary()
        for strategy, rate, floor_rate in flagged:
            log.warning(
                "Elo meta-scheduler: %r gain rate %.2f%%, credibly below the "
                "canary floor (%.2f%%) -- this scheduler needs inspection",
                strategy_display_name(strategy),
                100 * rate,
                100 * floor_rate,
            )
        # Position arena: uniform is the always-on baseline floor. A
        # proposer credibly below it is worse than picking offsets blindly.
        reported: set[str] = set()
        if getattr(self, "_position_arena", None) is not None:
            for strategy, rate, floor_rate in self._elo.strategies_below_canary("pos_uniform"):
                # The canary is built to lose; below uniform is its job.
                if strategy == _POS_CANARY_KEY:
                    continue
                reported.add(strategy)
                log.warning(
                    "Elo meta-scheduler: position strategy %r gain rate %.2f%%, "
                    "credibly below uniform (%.2f%%) -- this proposer needs inspection",
                    strategy_display_name(strategy),
                    100 * rate,
                    100 * floor_rate,
                )
        # Same check against the position arena's own deliberately-worst
        # floor (see core/schedulers/pos_canary.py), when it's running --
        # the pos_ counterpart of the operator/seed canary checks around
        # this one. Proposers already reported below uniform are skipped:
        # one warning per proposer per check.
        if _pos_canary_live(self):
            pos_flagged = self._elo.strategies_below_canary(_POS_CANARY_KEY)
            for strategy, rate, floor_rate in pos_flagged:
                if strategy in reported:
                    continue
                log.warning(
                    "Elo meta-scheduler: position strategy %r gain rate %.2f%%, "
                    "credibly below the pos-canary floor (%.2f%%) -- this proposer "
                    "needs inspection",
                    strategy_display_name(strategy),
                    100 * rate,
                    100 * floor_rate,
                )
        # Same check for the seed arena's own floor (see
        # core/schedulers/seed_canary.py) -- a separate tournament under
        # seed_-prefixed keys, so it needs its own canary_name.
        if getattr(self, "_use_seed_canary", False) and self._seed_canary:
            seed_flagged = self._elo.strategies_below_canary("seed_canary")
            for strategy, rate, floor_rate in seed_flagged:
                log.warning(
                    "Elo meta-scheduler: seed strategy %r gain rate %.2f%%, "
                    "credibly below the seed-canary floor (%.2f%%) -- this strategy "
                    "needs inspection",
                    strategy_display_name(strategy),
                    100 * rate,
                    100 * floor_rate,
                )

    def _seed_convergence_rows(self) -> list[tuple[str, float, float, int]]:
        """(name, rating, delta, matches) for every seed strategy actually used
        this run. Strategies that were never selected (only ever recorded as
        phantom opponents) are excluded from the convergence report. Sorted by
        rating descending, same convention as the bandit/mopt/replicator
        convergence tables above.
        """
        if not (self._use_elo and self._elo):
            return []
        rows = []
        for s in getattr(self, "_seed_strategies_used", set()):
            key = f"seed_{s}"
            count = self._elo._strategy_match_count.get(key, 0)
            if count > 0:
                rating = self._elo._strategy_mu.get(key, self._elo.initial_mu)
                rows.append((s, rating, rating - self._elo.initial_mu, count))
        return sorted(rows, key=lambda r: -r[1])

    def _position_convergence_rows(self) -> list[tuple[str, float, float, int]]:
        """(name, rating, delta, matches) for every pos_ strategy with matches."""
        if not (self._use_elo and self._elo and self._position_arena is not None):
            return []
        rows = []
        for s in POSITION_STRATEGY_NAMES:
            key = POS_STRATEGY_PREFIX + s
            count = self._elo._strategy_match_count.get(key, 0)
            if count > 0:
                rating = self._elo._strategy_mu.get(key, self._elo.initial_mu)
                rows.append((s, rating, rating - self._elo.initial_mu, count))
        return sorted(rows, key=lambda r: -r[1])

    def _operator_convergence_rows(self) -> list[tuple[str, float, float, int]]:
        """(name, rating, delta, matches) for every operator scheduler actually
        selected this run, plus ``canary`` whenever it is enabled and rated.
        Schedulers that were enabled but never selected are otherwise excluded
        from the convergence report.

        canary is a deliberate exception: it is designed (see
        ``core/schedulers/op_canary.py``) to be selected the *least* of any
        scheduler in the pool, so gating it on "was ever selected" the same
        way as real schedulers means it disappears from exactly the report
        that exists to show it as a floor. It still accrues a real rating and
        match count every round as the opponent side of
        ``record_strategy_match`` regardless of whether it was picked, so it
        is included here on rated-with-matches rather than
        ``_meta_strategy_used`` membership. Sorted by rating descending, same
        convention as the bandit/mopt/replicator convergence tables above.
        """
        if not (self._use_elo and self._elo):
            return []
        used = set(getattr(self, "_meta_strategy_used", set()))
        if getattr(self, "_use_canary", False) and self._canary:
            used.add("canary")
        rows = []
        for s in used:
            count = self._elo._strategy_match_count.get(s, 0)
            if count > 0:
                rating = self._elo._strategy_mu.get(s, self._elo.initial_mu)
                rows.append((s, rating, rating - self._elo.initial_mu, count))
        return sorted(rows, key=lambda r: -r[1])

    def _load_kruskal_count(self) -> None:
        """Restore Kruskal-count counters on resume; malformed payloads start fresh."""
        from fuzzer_tool.core.schedulers.seed_kruskal_count import KruskalCountSeedStrategy

        data = self._state_store.get("kruskal_count")
        if self.resume and data is not None:
            self._kruskal_count = KruskalCountSeedStrategy.from_dict(data, self._rng, self._profile)
            print(
                f"[*] Kruskal count: loaded state ({self._kruskal_count.stats()['scored']} scored)"
            )
        print("[*] Kruskal-count seed scheduling enabled")

    def _load_entropy_kl(self) -> None:
        """Restore entropy-KL counters on resume; malformed payloads start fresh."""
        from fuzzer_tool.core.schedulers.seed_entropy_kl import EntropyKLSeedStrategy

        data = self._state_store.get("entropy_kl")
        if self.resume and data is not None:
            self._entropy_kl = EntropyKLSeedStrategy.from_dict(data, self._rng)
        print("[*] Entropy-KL seed scheduling enabled")

    def _load_content_novelty(self) -> None:
        """Restore content-novelty counters; the model refits from the corpus."""
        from fuzzer_tool.core.schedulers.seed_content_novelty import (
            ContentNoveltySeedStrategy,
        )

        data = self._state_store.get("content_novelty")
        if self.resume and data is not None:
            trusted = getattr(self, "_coverage_trusted", True)
            self._content_novelty = ContentNoveltySeedStrategy.from_dict(
                data, self._rng, trusted=trusted
            )
        print("[*] Content-novelty seed scheduling enabled")

    def _load_entropy_zscore(self) -> None:
        """Restore entropy z-score counters on resume; the moments rebuild
        from the corpus on the first scoring pass (see the module docstring)."""
        from fuzzer_tool.core.schedulers.seed_entropy_zscore import EntropyZScoreSeedStrategy

        data = self._state_store.get("entropy_zscore")
        if self.resume and data is not None:
            self._entropy_zscore = EntropyZScoreSeedStrategy.from_dict(data, self._rng)
        print(
            "[*] Entropy z-score seed scheduling enabled "
            f"(target_z={self._entropy_zscore.stats()['target_z']:.2f})"
        )

    def _selected_schedulers_str(self) -> str:
        """One-line summary of the active scheduling stack (startup banner)."""
        parts = []
        if getattr(self, "_power_schedule", "base") != "base":
            parts.append(f"power={self._power_schedule}")

        ops = []
        if getattr(self, "_consolidated_v2", False):
            ops.append("consolidated_v2")
        if getattr(self, "_consolidated_v1", False):
            ops.append("consolidated_v1")
        if self.mc_bandit:
            ops.append("bandit")
        if self.mc_cem:
            ops.append("cem")
        if getattr(self, "_use_mopt", False):
            ops.append("mopt")
        if getattr(self, "_use_replicator", False):
            ops.append("replicator")
        if getattr(self, "_use_exp3", False):
            ops.append("exp3")
        if getattr(self, "_use_exp4", False) and self._exp4:
            ops.append("exp4")
        if getattr(self, "_eps_greedy", False):
            ops.append("eps_greedy")
        # Was _hierarchical_bandit, an attribute that has never existed --
        # the constructor stores _use_hierarchical -- so the banner silently
        # omitted the hierarchical bandit on every run it was enabled.
        if getattr(self, "_use_hierarchical", False):
            ops.append("hierarchical")
        if getattr(self, "_gp_ucb", False):
            ops.append("gp_ucb")
        if getattr(self, "_bo_gp_ucb", False):
            ops.append("bo_gp_ucb")
        if getattr(self, "_cmaes", False):
            ops.append("cmaes")
        if getattr(self, "_contextual", False):
            ops.append("contextual")
        if getattr(self, "_c2ucb", False):
            ops.append("c2ucb")
        if getattr(self, "_ducb", False):
            ops.append("ducb")
        if getattr(self, "_swucb", False):
            ops.append("swucb")
        if getattr(self, "_cucb", False):
            ops.append("cucb")
        if getattr(self, "_cusum_ucb", False):
            ops.append("cusum_ucb")
        for name in ("ducb_auto", "ms_ucb", "scale_ucb"):
            if getattr(self, f"_{name}", None):
                ops.append(name)
        if getattr(self, "_fewa", False):
            ops.append("fewa")
        if getattr(self, "_moss", False):
            ops.append("moss")
        if getattr(self, "_las_vegas", False):
            ops.append("las_vegas")
        if getattr(self, "_bayes_ucb", False):
            ops.append("bayes_ucb")
        if getattr(self, "_fpl", False):
            ops.append("fpl")
        # corral, tsallis, kalman_ts, gamma_poisson, ids, phe, exp3_ix, regret_matching,
        # automaton and ant_colony are deliberately absent from this banner
        # too, same reason,
        # see core/schedulers/op_corral.py.
        # gradient is deliberately absent from this banner, matching
        # op_katz/op_tang: it is Elo-only, see core/schedulers/op_gradient.py.
        # whittle is deliberately absent from this banner too, same
        # reason, see core/schedulers/op_whittle.py.
        if getattr(self, "_use_successive_elim", False) and self._successive_elim:
            ops.append("successive_elim")
        if getattr(self, "_use_invasion", False) and self.mc_bandit:
            ops.append("invasion")
        if getattr(self, "_use_round_robin", False) and self._round_robin:
            ops.append("round_robin")
        if getattr(self, "_use_canary", False) and self._canary:
            ops.append("canary")
        if getattr(self, "_use_shapley", False):
            ops.append("shapley")
        if ops:
            parts.append("ops=" + "+".join(ops))

        seeds = []
        if self.ga:
            seeds.append("ga")
        if self.qea:
            seeds.append("qea")
        if getattr(self, "_use_bayesian", False):
            seeds.append("bayesian")
        if getattr(self, "_use_gittins", False):
            seeds.append("gittins")
        if getattr(self, "_use_boltzmann", False):
            seeds.append("boltzmann")
        if getattr(self, "_use_ecofuzz", False):
            seeds.append("ecofuzz")
        if getattr(self, "_distance", None) is not None:
            seeds.append("aflgo")
        if getattr(self, "_kruskal_count", None) is not None:
            seeds.append("kruskal-count")
        if getattr(self, "_entropy_kl", None) is not None:
            seeds.append("entropy-kl")
        if getattr(self, "_entropy_zscore", None) is not None:
            seeds.append("entropy-zscore")
        # entropy_deviation was missing here too (same bug commit 18d2b051
        # fixed for _print_enabled_features's "Seed selection" group; this
        # sibling banner was not covered by that fix).
        if getattr(self, "_entropy_deviation", None) is not None:
            seeds.append("entropy-deviation")
        if getattr(self, "_entropic_seed", None) is not None:
            seeds.append("entropic")
        if getattr(self, "_good_turing_seed", None) is not None:
            seeds.append("good-turing")
        if getattr(self, "_entropy_gradient", None) is not None:
            seeds.append("entropy-gradient")
        if getattr(self, "_entropy_loo", None) is not None:
            seeds.append("entropy-loo")
        if getattr(self, "_content_novelty", None) is not None:
            seeds.append("content-novelty")
        if getattr(self, "_seed_residual", None) is not None:
            seeds.append("residual")
        if getattr(self, "_seed_strata", None) is not None:
            seeds.append("strata")
        if getattr(self, "_use_seed_canary", False) and self._seed_canary:
            seeds.append("canary")
        if getattr(self, "_use_seed_round_robin", False) and self._seed_round_robin:
            seeds.append("round-robin")
        if getattr(self, "_use_seed_diverse", False) and self._seed_diverse:
            seeds.append("diverse")
        if seeds:
            parts.append("seeds=" + "+".join(seeds))

        positions = _active_position_schedulers(self)
        if getattr(self, "_position_arena", None) is not None:
            positions.append("arena")
        if positions:
            parts.append("positions=" + "+".join(positions))

        if getattr(self, "_use_elo", False):
            parts.append("elo")
        if self.markov_generate:
            parts.append("markov-gen")

        return " | ".join(parts) if parts else "base"

    def _start_stack_heartbeat(self, interval: float = 3.0) -> None:
        """Daemon thread: periodically write the main-thread Python stack.

        SIGKILL cannot be handled in-process, so `kill -9` leaves nothing.
        This thread writes where the main thread is executing (only when the
        top frame moves) to a small file, giving the last known location
        after a hard kill.
        """
        if self._stack_heartbeat_path is None:
            return
        out = self._stack_heartbeat_path
        out.parent.mkdir(parents=True, exist_ok=True)

        def _beat() -> None:
            import traceback

            ident = threading.main_thread().ident
            last_key: tuple | None = None
            while True:
                time.sleep(interval)
                try:
                    frame = sys._current_frames().get(ident)
                    if frame is None:
                        continue
                    key = (frame.f_code.co_filename, frame.f_lineno)
                    if key == last_key:
                        continue
                    last_key = key
                    out.write_text(
                        "".join(traceback.format_stack(frame)[-8:])
                        + f"\n# heartbeat ts={time.time():.0f} execs={self.exec_count}\n"
                    )
                except Exception:
                    pass

        threading.Thread(target=_beat, daemon=True, name="stack-heartbeat").start()

    def _calibrate_seed_baselines(self) -> None:
        """Execute every corpus seed verbatim once, before the fuzz loop.

        fuzz_one() runs ONLY mutated input: _dedup_mutate() transforms even
        seed iterations, so the pristine bytes a corpus file contains are
        never executed. The tracker's edge universe is therefore built
        exclusively from mutants that happen to stay format-valid — for
        structured targets that is a tiny sliver of what the seeds really
        reach (observed on png_read.so: 11 valid PNGs produced shm=6 edges
        after 150 execs, while one direct execution of a single seed
        records ~330; the campaign then plateaus immediately and Good-
        Turing reads the starved universe as 100% saturated).

        This pass gives every seed one unmutated execution through the
        normal pipeline (_run_target + is_new_coverage_with_edges +
        record_edges), so scheduling, corpus admission, GT estimation and
        cmplog token collection all start from the coverage the seeds
        genuinely carry. Crashes/timeouts during calibration are counted,
        not fatal — a hostile corpus must not kill startup.
        """
        # Let the tracked-seed count overshoot its bound while calibrating, so
        # the prune pass runs once per CALIBRATION_PRUNE_SLACK-1 bounds of
        # insertions rather than every batch, without growing without limit.
        edge_tracker = getattr(self, "_edge_tracker", None)
        slack_was = getattr(edge_tracker, "_prune_slack", 1.0)
        if edge_tracker is not None:
            edge_tracker._prune_slack = CALIBRATION_PRUNE_SLACK
        # --no-calibration: skip the pass, its RSS and its per-seed executions.
        if (
            not self._seed_calibration
            or not self.use_coverage
            or not self.shm_cov
            or self.multi_targets
            or not self.corpus
        ):
            if edge_tracker is not None:
                edge_tracker._prune_slack = slack_was
            return
        if getattr(self, "resume", False) and self._prime_from_saved_novelty():
            if edge_tracker is not None:
                edge_tracker._prune_slack = slack_was
            return
        baseline_edges = 0
        redundant = 0
        entries = 0
        entries_limit = CALIBRATION_EDGE_ENTRY_BUDGET
        n_seeds = len(self.corpus)
        # Edges the restored tracker already holds, before the seeds run again.
        restored = (
            self._edge_tracker.get_cumulative_edge_count() if getattr(self, "resume", False) else 0
        )
        t0 = time.monotonic()
        # Widest seed seen, for the edge-id stability probe below: more edges
        # is more chances for a drifting id to show, at identical cost.
        probe_seed: bytes | None = None
        probe_width = 0
        self._edge_tracker.defer_counters(True)
        for done, seed in enumerate(list(self.corpus), 1):
            if done % CALIBRATION_PROGRESS_EVERY == 0:
                print(
                    f"[*] Seed calibration: {done}/{n_seeds} seeds, {redundant} redundant, "
                    f"{len(self._edge_tracker.seed_edges)} tracked "
                    f"({time.monotonic() - t0:.0f}s)"
                )
            returncode, stderr = self._run_target(seed)
            if self._is_crash(returncode, stderr):
                # The replay pass in run() already counted and saved this
                # seed's crash; counting it again reported 2 crashes for 1
                # execution. save_crash dedups by signature, so calling it
                # here only matters when a replay missed the crash.
                self.save_crash(seed, returncode, stderr)
                self._seed_crash_path()
                continue
            if returncode == -1:  # timeout sentinel
                self.timeout_count += 1
                self._corpus_manager.save_timeout(seed)
                continue
            self._tag_seed_distance(seed)
            has_new, edge_ids = self.shm_cov.is_new_coverage_with_edges()
            has_new, edge_ids = self._confirm_new_coverage(seed, self.shm_cov, has_new, edge_ids)
            if not edge_ids:
                continue
            # Own trace size: --bloat-reward's parent density for its mutants.
            # getattr: partial Fuzzers (tests) calibrate without seed_meta.
            meta = getattr(self, "seed_meta", {}).get(seed)
            if meta is not None:
                meta[TRACE_EDGES] = len(edge_ids)
            if len(edge_ids) > probe_width:
                probe_seed, probe_width = seed, len(edge_ids)
            self._strata_observe(seed, edge_ids)
            self._frontier_observe(seed)
            if self._edge_tracker.is_redundant(edge_ids):
                # Nothing new: it would be the first seed pruned, so keep only
                # its contribution to the global hit statistics.
                get_arrays = getattr(self.shm_cov, "get_edge_arrays", None)
                if get_arrays is not None and self._confirmed_edges is None:
                    # No confirmation rerun narrowed the set: the shm columns
                    # are exactly the edges, so skip the per-seed dict.
                    self._edge_tracker.absorb_redundant_arrays(*get_arrays())
                else:
                    hit_counts = self._only_confirmed(self.shm_cov.get_edge_counts())
                    self._edge_tracker.absorb_redundant(edge_ids, hit_counts)
                redundant += 1
                continue
            hit_counts = self._only_confirmed(self.shm_cov.get_edge_counts())
            stack_depth = self.shm_cov.read_stack_depth()
            path_hash = self.shm_cov.read_path_hash()
            if path_hash == 0:
                path_hash = self.shm_cov.compute_path_hash_from_edges(edge_ids)
            new = self._edge_tracker.record_edges(
                self._seed_key(seed),
                edge_ids,
                nbytes=len(seed),
                # "" skips seed_target_edges: a full per-seed duplicate that only
                # multi-target mode reads, and this pass never runs there.
                target_name="",
                hit_counts=hit_counts,
                stack_depth=stack_depth,
                path_hash=path_hash,
                hw_instructions=self._last_perf_deltas.get("instructions", 0),
                hw_branches=self._last_perf_deltas.get("branches", 0),
                hw_branch_misses=self._last_perf_deltas.get("branch_misses", 0),
            )
            baseline_edges += len(new)
            self._note_c11(seed)
            entries += len(edge_ids)
            if entries > entries_limit:
                # Bound RAM by edge entries, not seed count: wide seeds blow
                # past the seed-count slack long before it triggers.
                self._edge_tracker.prune_to_bound()
                entries = self._edge_tracker.tracked_edge_entries()
                entries_limit = max(CALIBRATION_EDGE_ENTRY_BUDGET, entries * 2)
        self._edge_tracker.defer_counters(False)
        if baseline_edges or len(self.corpus):
            print(
                f"[*] Seed calibration: {len(self.corpus)} seeds -> "
                f"{baseline_edges} baseline edges, {redundant} redundant "
                f"({time.monotonic() - t0:.2f}s)"
            )
        # Restore the normal bound and enforce it once.
        if edge_tracker is not None:
            edge_tracker._prune_slack = slack_was
            edge_tracker._maybe_prune()
        explorer = getattr(self, "_crash_explorer", None)
        if explorer is not None and not explorer.variants:
            print("[!] --crash-explore: no seed crashed; nothing to explore")
        self._report_resume_reach(restored)
        self._report_comparison_reach(len(self.corpus))
        self._report_edge_id_stability(probe_seed)
        self._report_coverage_noise(probe_seed)

    def _prime_from_saved_novelty(self) -> bool:
        """On --resume, load the saved SHM novelty map instead of re-running seeds.

        Returns True when the map was restored and the seed pass can be
        skipped; False leaves everything untouched and the caller runs the
        full pass.

        The pass does two jobs on resume. It refills the SHM virgin map,
        which is never persisted by the tracker (the fuzz loop's novelty
        signal comes from that map, so an empty one makes early mutants read
        as new coverage), and it feeds consumers that only learn from live
        executions. The first job is what the saved map replaces. The second
        cannot be replaced, so the pass still runs when any of those
        consumers is active: cmplog (tokens and operand pairs are not
        persisted), directed distance, the frontier oracle, crash
        exploration, or a strata ledger with no saved state.

        Only trusted when the saved contract's target hash matches the
        current binary; a mismatch (already warned about in load_state), a
        missing hash, or a payload that fails validation all fall back.
        """
        store = getattr(self, "_state_store", None)
        saved = store.get("shm_novelty") if store is not None else None
        if saved is None:
            return False
        state = getattr(self, "_resume_target_state", "unknown")
        if state != "match":
            if state == "unknown":
                print(
                    "[*] Resume: saved SHM novelty state not used, target hash "
                    "unavailable on one side; running full seed calibration"
                )
            return False
        if self._edge_tracker.get_cumulative_edge_count() == 0:
            return False
        needs = [
            name
            for name, active in (
                ("cmplog", getattr(self, "_cmplog", None) is not None),
                ("directed distance", getattr(self, "_distance", None) is not None),
                ("frontier oracle", getattr(self, "_frontier_oracle", None) is not None),
                ("crash exploration", getattr(self, "_crash_explorer", None) is not None),
                (
                    "strata ledger",
                    getattr(self, "_edge_ledger", None) is not None and store.get("strata") is None,
                ),
            )
            if active
        ]
        if needs:
            print(
                "[*] Resume: saved SHM novelty state not used, seed executions "
                f"still feed {', '.join(needs)}; running full seed calibration"
            )
            return False
        if not self.shm_cov.import_novelty(saved):
            print("[!] Resume: saved SHM novelty state is unusable; running full seed calibration")
            return False
        print(
            f"[*] Resume: restored SHM novelty map ({len(saved['seen'])} edge ids, "
            f"{saved['cumulative_edges']} counted); seed calibration skipped"
        )
        # The one thing the pass measured that no saved state carries: do ids
        # still reproduce across processes? Three runs of the widest known seed.
        meta = getattr(self, "seed_meta", {})
        probe_seed = max(
            self.corpus,
            key=lambda sd: meta.get(sd, {}).get("coverage_edges", 0),
            default=None,
        )
        self._report_edge_id_stability(probe_seed)
        self._report_coverage_noise(probe_seed)
        return True

    def _build_uninit_probe(self) -> UninitProbe:
        """Probe bound to this target's argv shape and crash directory."""
        if str(self.target).lower().endswith((".so", ".dylib", ".dll")):
            log.warning("--uninit-probe needs an executable target; probing is off")
        args = None
        if self.file_mode:
            # run_target_file passes the input path alone when args are empty.
            args = self.target_args or ["{file}"]
        return UninitProbe(self.target, self.timeout, self.crashes_dir, target_args=args)

    def _build_sand(self, targets: list[str]) -> SandForwarder:
        """Start two forkservers per sanitizer build: probe and symbolized report."""
        if self.multi_targets or not self.shm_cov:
            raise ValueError("--sand-target needs one target with an SHM coverage map")

        from fuzzer_tool.adapters.forkserver import FILE_PLACEHOLDER

        argv = (self.target_args or [FILE_PLACEHOLDER]) if self.file_mode else None
        runners, reporters = {}, {}
        try:
            for t in targets:
                runners[t] = start_runner(t, self.timeout, argv, self._input_file)
                reporters[t] = start_runner(t, self.timeout, argv, self._input_file, Symbolize.ON)
        except ValueError:
            for runner in (*runners.values(), *reporters.values()):
                runner.stop()
            raise
        print(f"[*] SAND: new execution patterns and crashes go to {', '.join(targets)}")
        return SandForwarder(runners, self._is_crash, self._save_sand_crash, reporters)

    def _save_sand_crash(self, target: str, data: bytes, returncode: int, stderr: str) -> None:
        self.crash_count += 1
        self._corpus_manager.save_sand_crash(target, data, returncode, stderr)
        self._prune_crash_data()

    def _seed_crash_path(self) -> None:
        """Crash exploration: a crashing seed's path is already explored."""
        explorer = getattr(self, "_crash_explorer", None)
        if explorer is None:
            return
        _, edge_ids = self.shm_cov.is_new_coverage_with_edges()
        explorer.observe(edge_ids)

    def _report_edge_id_stability(self, seed: bytes | None, n_runs: int = 3) -> None:
        """Say whether edge ids reproduce across processes.

        Every per-edge statistic the campaign computes assumes an edge id
        means the same thing in the next process as in this one. When it
        does not, nothing downstream reports a cause: the corpus grows on
        phantom ids, each owned by exactly one seed and therefore maximally
        rare to the seed picker, and the run looks like a target with
        endless new coverage. ``--calibrate-stability`` finds those edges
        one seed at a time and masks them without ever saying why, and it is
        opt-in; this is the whole question asked once, for three executions.

        The known cause is F1: a context-sensitive build whose caller
        context is hashed from an address that moves.
        :meth:`_ensure_ctx_ids_are_exec_stable` closes that by construction
        for any target built against the current shim, which is exactly why
        this still runs -- a target built against an older one ignores the
        variable and exports no symbol that says so, so the only way to
        know is to measure. Instability also has causes the id axis knows
        nothing about: threads, time, uninitialised memory.
        Calibration is where the question is cheap: the seeds have just run,
        so the table is warm and a probe measures the steady state rather
        than the first-execution regime, which is known to differ from it
        for reasons still unresolved (F2). Warn-only, three extra
        executions, no masking: this reports, it does not decide.
        """
        if seed is None or self.shm_cov is None:
            return
        measured = self._repeat_edge_sets(seed, n_runs)
        if measured is None:
            return
        edge_sets, _hashes, dropped = measured
        if dropped:
            # A saturated table discards edges by arrival order, so set
            # divergence is not evidence of id drift -- the same argument
            # that makes _calibrate_seed_stability abstain.
            print(
                f"[*] Edge id stability: not measured, {dropped} edge(s) dropped "
                "to a full map during the probe (raise --map-size)"
            )
            return
        union = set.union(*edge_sets)
        common = set.intersection(*edge_sets)
        if not union:
            return
        jaccard = len(common) / len(union)
        # The matrix arms' preflight gate reads this (F1): under per-process ids
        # every edge is a singleton owned by one seed, i.e. maximally rare.
        substrate = getattr(self, "_matrix_substrate", None)
        if substrate is not None:
            substrate.set_stability(jaccard)
        elif getattr(self, "_pos_saliency", None) is not None:
            from fuzzer_tool.core.scheduler_substrate import coverage_trust

            self._saliency_trust = coverage_trust(
                getattr(self, "target", None),
                use_coverage=getattr(self, "use_coverage", True),
                ptrace=getattr(self, "ptrace_cov", None) is not None
                or bool(getattr(self, "use_ptrace", False)),
                id_stability=jaccard,
            )
            if not self._saliency_trust[0]:
                log.warning("saliency arm abstaining: %s", self._saliency_trust[1])
        if getattr(self, "_edge_ledger", None) is not None:
            self._strata_set_stability(jaccard)
        if jaccard == 1.0:
            print(
                f"[*] Edge id stability: {len(union)} edge ids reproduced exactly "
                f"across {n_runs} executions of one seed"
            )
            return
        msg = (
            f"Edge id stability: {n_runs} executions of one unmutated seed agreed "
            f"on {len(common)} of {len(union)} edge ids (Jaccard {jaccard:.3f}) — "
            "the ids themselves are moving, so per-edge coverage feedback is "
            "measuring the instability rather than the target"
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")
        from fuzzer_tool.core.elf import detect_ctx_relative_capable, effective_ctx_bits

        ctx_bits = effective_ctx_bits(self.target) if self.target else None
        if ctx_bits and not self._aslr_disabled:
            # Relative mode is on by this point for any target that can
            # honour it (see _ensure_ctx_ids_are_exec_stable), so the marker
            # says which of the two remaining stories this is.
            capable = detect_ctx_relative_capable(self.target)
            requested = os.environ.get("FUZZER_KEEP_ASLR") == "1"
            if capable is False:
                print(
                    "[!]   Cause: this is a __AFL_CTX_SENSITIVE build "
                    f"(__AFL_CTX_BITS={ctx_bits}) with no "
                    "__afl_ctx_relative_capable marker, so it hashes a raw "
                    "return address, which is a different value in every "
                    "process while ASLR is on. Rebuild it against the "
                    "current adapters/afl_shim.c (tools/build_targets.sh), "
                    "or with -D__AFL_CTX_SENSITIVE=0."
                )
            elif not requested:
                # _ensure_ctx_ids_are_exec_stable should have set this before
                # anything executed. Reaching here in a real campaign means
                # that hook did not run or did not see this target.
                print(
                    "[!]   Cause: the shim can hash caller context "
                    "load-base-relative, but FUZZER_KEEP_ASLR is not set for "
                    "the target, so it is hashing raw return addresses under "
                    "live ASLR. Set it, or disable ASLR."
                )
            else:
                print(
                    "[!]   The target's shim can hash caller context "
                    "load-base-relative and FUZZER_KEEP_ASLR is set for it, "
                    "so the ids should be exec-stable and are not. This is "
                    "not the known F1 shape; look for thread scheduling, "
                    "time, or uninitialised memory in the target."
                )
        else:
            print(
                "[!]   ASLR and context hashing are not the cause here "
                "(the known one, F1, needs both). Look for thread scheduling, "
                "time, or uninitialised memory in the target; "
                "--calibrate-stability masks such edges per seed."
            )

    def _report_coverage_noise(self, seed: bytes | None) -> None:
        """Warn when coverage looks keyed on an input hash (AntiFuzz §4.1).

        Runs the seed twice and :data:`NOISE_PROBE_VARIANTS` one-byte tail
        variants once each. Warn-only: nothing separates fake edges from
        real ones once the corpus is flooded, so this reports, not masks.
        """
        if seed is None or self.shm_cov is None:
            return

        measured = self._repeat_edge_sets(seed, 2)
        if measured is None:
            return
        base_runs, _hashes, dropped = measured

        variant_sets: list[set[int]] = []
        for variant in tail_variants(seed, NOISE_PROBE_VARIANTS):
            self._run_target(variant)
            variant_sets.append(self.shm_cov.get_edge_ids())
            dropped += self.shm_cov.dropped_edges_delta()

        # A full map drops edges by arrival order: divergence means nothing.
        if dropped:
            return

        self._coverage_noise = classify_noise(base_runs, variant_sets)
        if self._coverage_noise is not NoiseVerdict.SUSPECTED:
            return

        msg = (
            f"Coverage noise: {NOISE_PROBE_VARIANTS} one-byte tail variants of a seed "
            "hit as many distinct edge sets — coverage looks input-hash-keyed "
            "(AntiFuzz-style fake edges); new-coverage feedback is unreliable"
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _check_admission_rate(self) -> None:
        """Warn once when corpus admissions approach one per execution."""
        execs, admits = self.exec_count, self._total_corpus_attempts
        if not self._admission_monitor.observe(execs, admits):
            return

        rate = self._admission_monitor.rate(execs, admits)
        msg = (
            f"Coverage noise: corpus admission on {rate:.0%} of executions — "
            "coverage is likely input-hash-keyed (AntiFuzz-style fake edges)"
        )
        log.warning(msg)
        print(f"[!] WARNING: {msg}")

    def _report_resume_reach(self, restored: int) -> None:
        """Say how much of the restored coverage the live seeds reproduce.

        ``--resume`` restores the tracker's cumulative edge set from state but
        rebuilds the SHM map by re-running the live seeds, so the summary's
        "Edges discovered" (SHM) reads lower than the tracker. The gap is
        mostly phantom edges, ids one run reported and no rerun of the same
        input does (core/novelty_confirm.py), plus anything only a pruned or
        mutated-away input reached. Both numbers are printed so the gap is
        visible at startup instead of reading as lost coverage.
        """
        if not restored or not self.shm_cov:
            return
        reproduced = min(getattr(self.shm_cov, "cumulative_edges", 0), restored)
        print(
            f"[*] Resume coverage: {restored} restored (tracker), "
            f"{reproduced} reproducible by live seeds ({100 * reproduced // restored}%)"
        )

    def _report_comparison_reach(self, n_execs: int) -> None:
        """Say whether the comparison instrumentation reached the target.

        "cmplog is on but doing nothing" is currently silent in every form
        it takes, and it takes several: an -O2 build without -fno-builtin
        (measured on cmplog_exercise.c: 20 call sites, 4 records), a preload
        that lost the symbol-lookup race to the executable's own weak sancov
        stubs, a target that never reaches its parser on the seeds it was
        given. All of them look identical from the outside -- the campaign
        runs, the token pool just stays empty -- and a user reads that as
        "this target has no interesting comparisons".

        The counters answer it directly, and calibration is where the
        question is cheap: every seed has just been executed exactly once,
        so the totals are over a known number of executions of unmutated
        input, before the fuzz loop can muddy them.

        Printed like the distance line, and warned about only in the case
        with no benign reading. Zero fires across a whole seed pass is that
        case: a target worth pointing a fuzzer at compares *something*.
        """
        if self._cmplog is None or n_execs <= 0:
            return
        self._reset_cmplog()
        self._cmplog.collect_counts()
        (l1_fired, _), (l2_fired, _) = self._cmplog.layer_totals()
        total = l1_fired + l2_fired
        if total == 0:
            print(
                "[!] Comparison instrumentation: no comparisons observed in "
                f"{n_execs} seed executions — cmplog is enabled but not "
                "reaching the target (check -fno-builtin-* on the target "
                "build, and that the shim is linked in rather than preloaded)"
            )
            return
        print(
            f"[*] Comparison instrumentation: {total} comparisons over "
            f"{n_execs} seed executions (libc {l1_fired}, trace-cmp {l2_fired})"
        )
        if l1_fired == 0:
            print(
                "[*]   Comparisons are inlined: the libc layer sees nothing, "
                "so trace-cmp records the post-expansion (0, 1) pairs rather "
                "than operands. Rebuild with -fno-builtin-memcmp "
                "(and -strcmp, -strncmp) to recover them."
            )

    def _sniff_crypto(self) -> None:
        """Detect hash/cipher constants once; arm hash_len_ext for ``--hlx-algo auto``.

        Runs before the dispatch table is built, so a resolved ``hlx_algo``
        gates ``hash_len_ext`` like an explicit flag. Example: a target with
        SHA-256's K table turns ``auto`` into ``sha256``. Detected algorithms
        also arm their format ops (ML-DSA zetas -> ``mldsa_sig_mutate``).
        """
        from fuzzer_tool.core.crypto_consts import (  # noqa: PLC0415
            HLX_AUTO,
            describe,
            resolve_hlx,
            sniff_target,
        )
        from fuzzer_tool.core.operator_registry import arm_crypto  # noqa: PLC0415

        self.crypto_algos = sniff_target(self.target)
        if self.crypto_algos:
            print(f"[*] Crypto constants: {describe(self.crypto_algos)}")
        arm_crypto(self, self.crypto_algos)

        if self.hlx_algo != HLX_AUTO:
            return
        self.hlx_algo = resolve_hlx(self.hlx_algo, self.crypto_algos)
        print(f"[*] --hlx-algo auto -> {self.hlx_algo or 'off (no MD5/SHA-1/SHA-256 tables)'}")

    def _arm_sbox_encoders(self, rq_sbox: bool) -> None:
        """--rq-sbox: one redqueen encoder per byte S-box the target holds.

        ``S[x] == "MAGI"`` is solved by writing ``S^-1["MAGI"]``. Off: disarms,
        so a second Fuzzer does not inherit the first one's tables.
        """
        from fuzzer_tool.core.rq_encodings import set_sbox_encoders  # noqa: PLC0415
        from fuzzer_tool.core.sbox_integrity import byte_tables  # noqa: PLC0415

        tables = byte_tables(self.target) if rq_sbox else []
        set_sbox_encoders(tables)
        if tables:
            print(f"[*] rq-sbox: {', '.join(label for label, _t in tables)}")

    def _check_sboxes(self) -> None:
        """Report near-copies of known S-boxes once at startup.

        A table a few entries off AES / PRESENT / Skipjack F breaks the
        cipher for every key; no exec can show it. Example line:
        ``[!] S-box integrity: aes at file offset 0x2010: entries [0x10] ...``.
        """
        from fuzzer_tool.core.sbox_integrity import check_target, describe  # noqa: PLC0415

        self.sbox_findings = check_target(self.target)
        for finding in self.sbox_findings:
            print(f"[!] S-box integrity: {describe(finding)}")

    def _merge_profile_dictionary(self) -> None:
        """Fold the target profile's token channels into ``self.dictionary``.

        Channel order is fixed so dictionary contents do not depend on hash
        iteration order. Strings and parser tokens may be single bytes; the
        constant channels (disassembly and literal data words) skip tokens
        shorter than 2 bytes -- single-byte values are too noisy.
        """
        profile = self._profile

        def merge(tokens, min_len=1, limit=None):
            for t in itertools.islice(tokens, limit):
                if len(t) >= min_len and t not in self.dictionary:
                    self.dictionary.append(t)

        merge((s.encode("utf-8", errors="replace") for s in profile.interesting_strings), limit=200)
        merge(profile.magic_bytes)
        merge(profile.extracted_constants, min_len=2)
        merge(profile.rodata_word_constants, min_len=2)
        merge(profile.parser_tokens)

    def _print_enabled_features(self) -> None:
        """Print every enabled feature, grouped by category."""
        groups: dict[str, list[str]] = {
            "Scheduling": [],
            "Seed selection": [],
            "Position selection": [],
            "Mutation": [],
            "Analysis": [],
            "Generation": [],
            "Execution": [],
            "Output": [],
        }

        sched_pol = getattr(self, "_power_schedule", "base")
        if sched_pol != "base":
            groups["Scheduling"].append(f"power-schedule={sched_pol}")

        ops = []
        if getattr(self, "_consolidated_v2", False):
            ops.append("consolidated_v2")
        if getattr(self, "_consolidated_v1", False):
            ops.append("consolidated_v1")
        if self.mc_bandit:
            ops.append("bandit")
        if self.mc_cem:
            ops.append("cem")
        if getattr(self, "_use_mopt", False):
            ops.append("mopt")
        if getattr(self, "_use_replicator", False):
            ops.append("replicator")
        if getattr(self, "_use_exp3", False):
            ops.append("exp3")
        if getattr(self, "_use_exp4", False) and self._exp4:
            ops.append("exp4")
        if getattr(self, "_eps_greedy", False):
            ops.append("eps-greedy")
        if getattr(self, "_use_hierarchical", False):
            ops.append("hierarchical")
        if getattr(self, "_gp_ucb", False):
            ops.append("gp-ucb")
        if getattr(self, "_bo_gp_ucb", False):
            ops.append("bo-gp-ucb")
        if getattr(self, "_ducb", False):
            ops.append("ducb")
        if getattr(self, "_swucb", False):
            ops.append("swucb")
        if getattr(self, "_cucb", False):
            ops.append("cucb")
        if getattr(self, "_cusum_ucb", False):
            ops.append("cusum_ucb")
        for name in ("ducb_auto", "ms_ucb", "scale_ucb"):
            if getattr(self, f"_{name}", None):
                ops.append(name)
        if getattr(self, "_fewa", False):
            ops.append("fewa")
        if getattr(self, "_moss", False):
            ops.append("moss")
        if getattr(self, "_las_vegas", False):
            ops.append("las_vegas")
        if getattr(self, "_bayes_ucb", False):
            ops.append("bayes_ucb")
        if getattr(self, "_fpl", False):
            ops.append("fpl")
        # corral, tsallis, kalman_ts, gamma_poisson, ids, phe, exp3_ix, regret_matching,
        # automaton and ant_colony are deliberately absent from this banner
        # too, same reason,
        # see core/schedulers/op_corral.py.
        # gradient is deliberately absent from this banner, matching
        # op_katz/op_tang: it is Elo-only, see core/schedulers/op_gradient.py.
        # whittle is deliberately absent from this banner too, same
        # reason, see core/schedulers/op_whittle.py.
        # op_kuramoto is the exception to the Elo-only-silent pattern above:
        # shown in the banner like every other scheduler, even though it is
        # still off by default / Elo-only / absent from _FALLBACK_PRECEDENCE
        # per its own module docstring (core/schedulers/op_kuramoto.py).
        if getattr(self, "_op_kuramoto", None) is not None:
            ops.append("op-kuramoto")
        if getattr(self, "_use_successive_elim", False) and self._successive_elim:
            ops.append("successive-elim")
        if getattr(self, "_use_contextual", False):
            ops.append("contextual")
        if getattr(self, "_use_c2ucb", False):
            ops.append("c2ucb")
        if getattr(self, "_use_invasion", False):
            ops.append("invasion")
        if getattr(self, "_use_shapley", False):
            ops.append("shapley")
        if getattr(self, "_use_round_robin", False):
            ops.append("round-robin")
        if getattr(self, "_use_canary", False):
            ops.append("canary")
        if getattr(self, "_cmaes", False):
            groups["Scheduling"].append("cma-es")
        # Not an arm, so not in `ops`: it rescales the reward every arm above
        # reads. That is exactly why it is announced rather than silent -- a
        # campaign whose rewards are being divided by class size and whose log
        # does not say so is the "a suite cannot detect a reverted feature"
        # failure this repo has already paid for once.
        if getattr(self, "_shaped_reward", False):
            floor = getattr(self, "_shaped_reward_floor", 0.0)
            groups["Scheduling"].append(
                "shaped-reward" if not floor else f"shaped-reward(floor={floor:g})"
            )
        if getattr(self, "_continuum_reward", False):
            floor = getattr(self, "_continuum_reward_floor", 0.0)
            groups["Scheduling"].append(
                "continuum-reward" if not floor else f"continuum-reward(floor={floor:g})"
            )
        if getattr(self, "_bloat_reward", Switch.OFF) is Switch.ON:
            groups["Scheduling"].append("bloat-reward")
        if ops:
            groups["Scheduling"].extend(ops)

        if getattr(self, "_use_elo", False):
            groups["Scheduling"].append("elo")

        if self.ga:
            groups["Seed selection"].append("ga")
        if self.qea:
            groups["Seed selection"].append("qea")
        if getattr(self, "_use_bayesian", False):
            groups["Seed selection"].append("bayesian")
        if getattr(self, "_use_gittins", False):
            groups["Seed selection"].append("gittins")
        if getattr(self, "_use_boltzmann", False):
            groups["Seed selection"].append("boltzmann")
        if getattr(self, "_use_ecofuzz", False):
            groups["Seed selection"].append("ecofuzz")
        if self.markov_generate:
            groups["Seed selection"].append("markov-gen")
        if getattr(self, "_use_mcts", False):
            groups["Seed selection"].append("mcts")
        if getattr(self, "_use_alphabeta", False):
            groups["Seed selection"].append("alphabeta")
        if getattr(self, "_distance", None) is not None:
            groups["Seed selection"].append("aflgo")
        if getattr(self, "_katz_channel", None) is not None:
            groups["Seed selection"].append("katz")
            if self._katz_channel._branch is not None:
                groups["Seed selection"].append("branch")
        if getattr(self, "_doppler", None) is not None:
            groups["Seed selection"].append("doppler")
        if getattr(self, "_tang", None) is not None:
            groups["Seed selection"].append("tang")
        if getattr(self, "_seed_frontier", None) is not None:
            groups["Seed selection"].append("frontier")
        if getattr(self, "_kruskal_count", None) is not None:
            groups["Seed selection"].append("kruskal-count")
        if getattr(self, "_entropy_kl", None) is not None:
            groups["Seed selection"].append("entropy-kl")
        if getattr(self, "_entropy_zscore", None) is not None:
            groups["Seed selection"].append("entropy-zscore")
        if getattr(self, "_entropy_deviation", None) is not None:
            groups["Seed selection"].append("entropy-deviation")
        if getattr(self, "_entropic_seed", None) is not None:
            groups["Seed selection"].append("entropic")
        if getattr(self, "_good_turing_seed", None) is not None:
            groups["Seed selection"].append("good-turing")
        if getattr(self, "_entropy_gradient", None) is not None:
            groups["Seed selection"].append("entropy-gradient")
        if getattr(self, "_entropy_loo", None) is not None:
            groups["Seed selection"].append("entropy-loo")
        if getattr(self, "_content_novelty", None) is not None:
            groups["Seed selection"].append("content-novelty")
        if getattr(self, "_seed_residual", None) is not None:
            groups["Seed selection"].append("residual")
        if getattr(self, "_seed_strata", None) is not None:
            groups["Seed selection"].append("strata")
        if getattr(self, "_use_seed_round_robin", False) and self._seed_round_robin:
            groups["Seed selection"].append("round-robin")
        if getattr(self, "_use_seed_diverse", False) and self._seed_diverse:
            groups["Seed selection"].append("diverse")
        groups["Position selection"].extend(_active_position_schedulers(self))
        if getattr(self, "_position_arena", None) is not None:
            groups["Position selection"].append("arena")

        if self.markov_trained:
            groups["Mutation"].append("markov")
        if getattr(self, "_adaptive_havoc", False):
            groups["Mutation"].append("adaptive-havoc")
        if getattr(self, "_dict_picker", None) is not None:
            groups["Mutation"].append("dict-thompson")
        if getattr(self, "_gravity", None) is not None:
            groups["Mutation"].append("splice-donor=gravity")
        if self.enable_x86_mutator:
            groups["Mutation"].append("x86-mutator")
        if self.enable_arm_mutator:
            groups["Mutation"].append("arm-mutator")
        if self.enable_regex_bomb:
            groups["Mutation"].append("regex-bomb")
        if self.weizz_tags:
            groups["Mutation"].append("weizz-tags")
        if getattr(self, "validity_energy", False):
            groups["Scheduling"].append("validity-energy")
        if getattr(self, "_swarm", False):
            groups["Mutation"].append("swarm")
        if self.colorize:
            groups["Mutation"].append("colorize")

        if getattr(self, "_use_mi", False):
            groups["Analysis"].append("mi-guided")
        if getattr(self, "_pool_drift", None) is not None:
            groups["Analysis"].append("pool-drift")
        if getattr(self, "_recurrence", None) is not None:
            groups["Analysis"].append("recurrence")
        if getattr(self, "_use_renyi_weight", False):
            groups["Analysis"].append("renyi")
        if getattr(self, "_use_transfer_entropy", False):
            groups["Analysis"].append("transfer-entropy")
        if getattr(self, "_use_occupation", False):
            groups["Analysis"].append("occupation")
        if getattr(self, "_causal_sector", None) is not None:
            groups["Analysis"].append("causal-sector")
        if getattr(self, "_use_sensitivity", False):
            groups["Analysis"].append("sensitivity")
        if getattr(self, "_use_lineage", False):
            groups["Analysis"].append("lineage")
        if getattr(self, "_use_lineage_backtrack", False):
            groups["Analysis"].append("lineage-backtrack")
        if getattr(self, "_lineage_exhaust", False):
            groups["Analysis"].append("lineage-exhaust")
        if getattr(self, "_use_overlap_density", False):
            groups["Analysis"].append("overlap-density")
        if getattr(self, "_use_region_profile", False):
            groups["Analysis"].append("region-profile")
        if getattr(self, "_joint_liveness", None) is not None:
            groups["Analysis"].append("joint-liveness")
        if getattr(self, "_calibrate", 0) > 0:
            groups["Analysis"].append(f"calibrate={self._calibrate}")
        if getattr(self, "_use_bootstrap", False):
            groups["Analysis"].append("bootstrap")

        if getattr(self, "_wfc_enabled", False):
            groups["Generation"].append("wfc")
        if getattr(self, "_corpus_boost", 0) > 0:
            groups["Generation"].append(f"corpus-boost={self._corpus_boost}")
        if getattr(self, "_dirichlet_alpha", AlphaMode.FIXED) is AlphaMode.LEARNED:
            groups["Generation"].append("dirichlet-alpha=learned")
        elif getattr(self, "_dirichlet_alpha", AlphaMode.FIXED) is AlphaMode.GATED:
            groups["Generation"].append("dirichlet-alpha=gated")

        if self.persistent:
            groups["Execution"].append("persistent")
        if self._inprocess_runner:
            groups["Execution"].append("inprocess")
        if self._adaptive_timeout:
            groups["Execution"].append("adaptive-timeout")
        if self.honggfuzz:
            groups["Execution"].append("honggfuzz")
        if self.hw_perf:
            groups["Execution"].append("hw-perf")
        if getattr(self, "_stack_max", None) is not None:
            groups["Execution"].append("stack-depth-max")
        if self.pt_cov:
            groups["Execution"].append("intel-pt")
        if self.branch_cov:
            groups["Execution"].append("lbr")
        if self._diff_target:
            groups["Execution"].append("differential")

        if self.debug:
            groups["Output"].append("debug")
        if self._tracer is not None:
            groups["Output"].append("trace-crashes")
        if self._format_learner is not None:
            groups["Output"].append("learn-format")

        print("[*] Enabled features:")
        for group, feats in groups.items():
            if feats:
                print(f"    {group}: {', '.join(feats)}")

    def run(self, iterations=0, max_execs=0):
        self._start_stack_heartbeat()
        if self._push is not None:
            from fuzzer_tool.services.push import started_message

            try:
                self._push.notify(
                    started_message(target=str(self.target), corpus=str(self.corpus_dir))
                )
            except OSError as exc:
                print(f"[!] start push failed: {exc}")
        if self.multi_targets:
            print(
                f"[*] Multi-target: {len(self.multi_targets)} targets, shared corpus, "
                f"schedule={'arena' if self._target_arena else self._target_schedule.value}"
            )
            uninstrumented = []
            shimmed = []
            for i, t in enumerate(self.multi_targets):
                status = afl_instrumentation_status(t)
                tag = {"present": " [AFL]", "absent": " [no-AFL]", "unknown": " [AFL?]"}[status]
                if status == "absent":
                    uninstrumented.append(t)
                if status == "present":
                    shimmed.append(t)
                dist = _detect_distance(t)
                if dist:
                    tag += " [DIST]"
                print(f"  [{i}] {t}{tag}")
            if uninstrumented:
                self._warn_uninstrumented(uninstrumented)
            self._check_target_shims(shimmed)
        else:
            print(f"[*] Target: {self.target}")
            self._report_instrumentation()
            if _detect_distance(self.target):
                print("[*] Distance instrumentation: detected")
                if self._distance is None:
                    print(
                        "[*]   Directed mode idle: pass --target-functions "
                        "(function, address, or file.c:line) to engage the "
                        "distance channel (dist: stats + aflgo schedule/elo arm)"
                    )
            else:
                self._warn_no_dist_source()
        from fuzzer_tool.core.elf import detect_ngram_k

        print(f"[*] Ngram: k={detect_ngram_k(self.target)}")
        if self._validity.enabled:
            print(f"[*] Validity channel: reject-code {self._validity.reject_code}")
        self._print_branch_density()
        print(f"[*] Edge bitmap: {self.map_size:,} entries (auto-sized)")
        self._report_map_cache_residency()
        print(f"[*] Corpus: {self.corpus_dir} ({len(self.corpus)} seeds)")
        print(f"[*] Crashes: {self.crashes_dir}")
        print(f"[*] Max input length: {self.max_len}")
        print(f"[*] Timeout: {self.timeout}s")
        if self.honggfuzz:
            print(
                "[*] Honggfuzz power factors: enabled (novelty, freshness, fertility, density, entropy, timeout)"
            )
        if self.hw_perf:
            if self._perf_counters:
                print(f"[*] HW perf counters: {', '.join(self._perf_counters.counter_names)}")
            else:
                print(
                    "[*] HW perf counters: requested but not available (needs CAP_PERFMON or root)"
                )
        print(f"[*] Seed: {self.seed}")
        self._report_rng_health()
        print(
            f"[*] Fuzzer PID: {os.getpid()} UID: {os.getuid()} GID: {os.getgid()} username: {pwd.getpwuid(os.getuid()).pw_name} hostname: {socket.gethostname()}"
        )
        # Target profile summary
        if self._profile.functions:
            profile_cache = Path(self.target).with_suffix(
                Path(self.target).suffix + ".profile_cache"
            )
            tag = " [cached]" if profile_cache.exists() and not self.refresh_profile else ""
            print(
                f"[*] Profile: {len(self._profile.functions)} functions, "
                f"{len(self._profile.hot_functions)} hot, "
                f"format={self._profile.format_signature or 'unknown'}{tag}"
            )
        if self.grammar:
            print(f"[*] Grammar: {len(self.grammar.rules)} rules")
        if self._calibrate > 0:
            print(f"[*] Calibration: {self._calibrate} execs before main loop")
        if self.persistent:
            print("[*] Persistent mode: enabled")
        if self._inprocess_runner:
            print("[*] In-process mode: enabled")
        if self.dictionary:
            print(f"[*] Dictionary: {len(self.dictionary)} tokens")
        if self.markov_trained:
            if hasattr(self.markov, "chains"):
                orders_str = ",".join(str(o) for o in self.markov.orders)
                total_ctx = sum(c._contexts_seen for c in self.markov.chains.values())
                print(f"[*] Markov ensemble: orders=[{orders_str}], total_contexts={total_ctx}")
            else:
                print(
                    f"[*] Markov chain: order={self.markov.order}, "
                    f"transitions={len(self.markov.transitions)}"
                )
        if self.markov_generate:
            print("[*] Markov generation: enabled (15% of seeds)")
        if self.mc:
            if self.mc_bandit:
                print(f"[*] MC bandit: Thompson sampling over {len(self.mc.arm_alpha)} arms")
            if self.mc_cem:
                print(
                    f"[*] MC CEM: elite_frac={self.mc.elite_frac}, "
                    f"refit_interval={self.mc.refit_interval}"
                )
        if self.stats_file:
            print(f"[*] Stats: {self.stats_file} every {self.stats_interval} iterations")
        if self.minimize_every_execs > 0:
            print(f"[*] Minimize: every {self.minimize_every_execs} execs")
        import datetime

        epoch_start = time.time()
        boot_start = time.monotonic()
        try:
            with open("/proc/uptime") as f:
                boot_start = float(f.read().split()[0])
        except OSError:
            pass
        print(
            f"[*] Epoch start: {epoch_start:.3f} ({datetime.datetime.fromtimestamp(epoch_start).isoformat()})"
        )
        print(f"[*] Boot ticks start: {boot_start:.3f}")

        self._shim_self_test(self._self_test_targets())

        # Quick raw-target-speed measurement before the main loop
        try:
            _raw_eps = self._probe_raw_speed()
            print(f"[*] Raw target speed: {_raw_eps:,.0f} eps (corpus seeds)")
        except Exception:
            pass

        i = 0
        try:
            # Calibration runs known seeds: save their crashes, don't alert.
            self._corpus_manager.set_alerts(Switch.OFF)

            # Run each seed as-is before mutating — catches crashes in the
            # initial corpus and gathers baseline coverage.
            for seed in list(self.corpus):
                returncode, stderr = self._run_target(seed)
                if self._diff_tracker:
                    self._check_differential(seed)
                self.exec_count += 1
                # Mark seed as having been executed (even though not via
                # fuzz_one's mutate path).  This ensures loaded seeds don't
                # all show fuzz_count=0 to auto_minimize_corpus.
                meta = self.seed_meta.get(seed)
                if meta is not None:
                    meta["fuzz_count"] += 1
                    self._cached_total_fuzz += 1
                if self._is_crash(returncode, stderr):
                    self.crash_count += 1
                    self.save_crash(seed, returncode, stderr)
                    self._prune_crash_data()
                    if self._sand is not None:
                        self._sand.check_crash(seed, self.shm_cov.edge_id_array(), returncode)
                elif self._sand is not None and returncode != -1:
                    self._sand.check(seed, self.shm_cov.edge_id_array())
            # Baseline exec_count after initial seed replay — used for
            # periodic minimization modulus so it fires at clean intervals
            # regardless of initial corpus size.
            _exec_baseline = self.exec_count
            self._exec_baseline = _exec_baseline

            # Calibration pass: bootstrap coverage stats before main loop
            if self._calibrate > 0:
                self._run_calibration(self._calibrate)

            # Initialize GA lifecycle if enabled
            if self._ga_enabled:
                from fuzzer_tool.core.ga import GALifecycle

                self.ga = GALifecycle(
                    pop_size=self._ga_pop_size,
                    elite_fraction=self._ga_elite_frac,
                    crossover_rate=self._ga_crossover_rate,
                    mutation_rate=self._ga_mutation_rate,
                    tournament_size=self._ga_tournament_size,
                    generation_size=self._ga_gen_size,
                    speciation_threshold=self._ga_speciation_threshold,
                    rng=self._rng,
                )
                self.ga.initialize(self.corpus, self._edge_tracker)
                # Restore and announce here, not inside the differential
                # block below: nesting it there meant `--ga --resume` without
                # a differential target silently restarted GA at generation 0,
                # while `--differential-target` without `--ga` reached the
                # banner with self.ga still None and died on .pop_size.
                ga_data = self._state_store.get("ga")
                if self.resume and ga_data is not None:
                    self.ga.from_dict(ga_data)
                    self.ga.rescore(self._edge_tracker)
                    print(f"[*] GA: loaded state from state store (gen={self.ga.generation})")
                print(
                    f"[*] GA: pop_size={self.ga.pop_size}, "
                    f"gen_size={self.ga.generation_size}, "
                    f"elite={self.ga.elite_fraction:.0%}, "
                    f"crossover={self.ga.crossover_rate:.0%}, "
                    f"mutation={self.ga.mutation_rate:.0%}"
                )

            # Initialize differential fuzzing if enabled
            if self._diff_target:
                from fuzzer_tool.services.differential import DifferentialTracker

                self._diff_tracker = DifferentialTracker()
                print(f"[*] Differential: comparing against {self._diff_target}")

            # Initialize QEA lifecycle if enabled
            if self._qea_enabled:
                from fuzzer_tool.core.qea import ALPHA_STRONG, QEALifecycle

                self.qea = QEALifecycle(
                    pop_size=self._ga_pop_size,
                    elite_fraction=self._ga_elite_frac,
                    generation_size=self._ga_gen_size,
                    tournament_size=self._ga_tournament_size,
                    speciation_threshold=self._ga_speciation_threshold,
                    rotation_angle=self._qea_rotation_angle,
                    strong_bias=(
                        ALPHA_STRONG if self._qea_strong_bias is None else self._qea_strong_bias
                    ),
                    elite_reset_every=self._qea_elite_reset,
                    use_correlation=self._qea_correlation,
                    correlation_delta=self._qea_correlation_delta,
                    correlation_max=self._qea_correlation_max,
                    correlation_sweeps=self._qea_correlation_sweeps,
                    use_cooling=self._qea_cooling,
                    cooling_decay=self._qea_cooling_decay,
                    cooling_min_angle=self._qea_cooling_min_angle,
                    rng=self._rng,
                )
                self.qea.initialize(self.corpus, self._edge_tracker)
                qea_data = self._state_store.get("qea")
                if self.resume and qea_data is not None:
                    self.qea.from_dict(qea_data)
                    self.qea.rescore(self._edge_tracker)
                    print(f"[*] QEA: loaded state from state store (gen={self.qea.generation})")
                print(
                    f"[*] QEA: pop_size={self.qea.pop_size}, "
                    f"gen_size={self.qea.generation_size}, "
                    f"rotation_angle={self.qea.rotation_angle}, "
                    f"mutation_prob={self.qea.mutation_prob}"
                    + (
                        f", correlation=on (delta={self.qea.correlation_delta}, "
                        f"max={self.qea.correlation_max}, sweeps={self.qea.correlation_sweeps})"
                        if self.qea.use_correlation
                        else ""
                    )
                )

            if self._cmaes:
                cmaes_data = self._state_store.get("cmaes")
                if self.resume and cmaes_data is not None:
                    self._cmaes.from_dict(cmaes_data)
                    print(
                        f"[*] CMA-ES: loaded state from state store "
                        f"(gen={self._cmaes.convergence_stats()['generation']})"
                    )
                stats = self._cmaes.convergence_stats()
                print(
                    f"[*] CMA-ES: pop={self._cmaes.pop_size}, "
                    f"gen={self._cmaes.generation_size}, "
                    f"sigma={stats['sigma']:.3f}, "
                    f"top={stats['top_op']}({stats['top_prob']:.1%})"
                )

            if self._mcts is not None:
                mcts_data = self._state_store.get("mcts")
                if self.resume and mcts_data is not None:
                    self._mcts.from_dict(mcts_data)
                    print(
                        "[*] MCTS: loaded state from state store "
                        f"(nodes={self._mcts.stats()['tracked_nodes']})"
                    )
                print(f"[*] MCTS seed scheduling: exploration={self._mcts.exploration:.3f}")

            if self._alphabeta is not None:
                ab_data = self._state_store.get("alphabeta")
                if self.resume and ab_data is not None:
                    self._alphabeta.from_dict(ab_data)
                    print(
                        "[*] AlphaBeta: loaded state from state store "
                        f"(nodes={self._alphabeta.stats()['tracked_nodes']})"
                    )
                print("[*] Alpha-beta seed scheduling: Thompson-sampling descent over lineage")

            if self._kruskal_count is not None:
                self._load_kruskal_count()

            if self._edge_ledger is not None:
                self._load_strata()

            if self._entropy_kl is not None:
                self._load_entropy_kl()

            if self._content_novelty is not None:
                self._load_content_novelty()

            if self._entropy_zscore is not None:
                self._load_entropy_zscore()

            self._load_learned()

            # Print WFC mode status
            if self._wfc_enabled:
                print("[*] WFC: enabled — structural chunk reordering and pixel generation active")

            self._calibrate_seed_baselines()
            self._corpus_manager.set_alerts(Switch.ON)
            self._arm_core_dumps()

            self._print_enabled_features()
            print("[*] Starting fuzzing...\n")
            if self._push is not None:
                from fuzzer_tool.services.push import starting_message

                try:
                    self._push.notify(
                        starting_message(
                            target=str(self.target),
                            corpus=str(self.corpus_dir),
                            seeds=len(self.corpus),
                        )
                    )
                except OSError as exc:
                    print(f"[!] starting push failed: {exc}")
            print("=" * 60)

            # Ifs up: bound once; getattr for __new__-built test fuzzers.
            tcp_direct = getattr(self, "_tcp_direct", None)
            while not _shutdown:
                # --tcp-mode direct: every queued TCP seed, unmutated, first.
                if tcp_direct is not None:
                    tcp_direct.drain()
                if iterations and i >= iterations:
                    break
                # Budget counts this process's execs, not ones restored by --resume.
                if max_execs and self.exec_count - self._resume_baseline_exec >= max_execs:
                    break
                if self.continue_until_crash and self.crash_count > 0:
                    break
                if self._rss_stop:
                    break
                # Cycle through targets in multi-target mode
                if self.multi_targets:
                    self._select_next_target()
                # Run any deferred minimization before picking the next seed.
                # This gives freshly-added seeds one full iteration to be selected.
                if self._minimize_pending:
                    self._flush_pending_minimize()
                # --stage-execs: reuse the stage's seed and score; else pick.
                staged = self._stage.resume(self.seed_meta)
                seed = staged if staged is not None else self._pick_seed()
                # Compute seed-level energy multiplier for mutation budget
                meta = self.seed_meta.get(seed)
                if staged is None and meta is not None and self._seed_scorer:
                    # Lazy recompute aggregate cache when corpus changed
                    if not self._agg_cache_valid:
                        self._refresh_agg_cache()
                    # Denominator is the number of timed executions, not
                    # fuzz_count: the seed replay above bumps fuzz_count with
                    # no time credited, and a resumed seed used to carry a
                    # restored count against a zero numerator.
                    avg_exec_us = max(1, int(self.mean_exec_time() * 1_000_000))
                    exec_us = max(1, int(seed_exec_us(meta, avg_exec_us)))
                    bitmap_size = meta.get("coverage_edges", 0)
                    avg_bitmap_size = max(
                        1,
                        int(self._cached_total_edges / max(1, len(self.seed_meta))),
                    )
                    depth = meta.get("lineage_depth", 0)
                    fuzz_level = meta.get("fuzz_count", 0)
                    seed_key = self._seed_key(seed)
                    n_fuzz = self._path_n_fuzz(seed_key, fuzz_level)

                    # Honggfuzz power factors (only when --honggfuzz enabled)
                    hf_kwargs: dict = {}
                    if self.honggfuzz:
                        new_edges = 0
                        if seed_key in self._edge_tracker.seed_edges:
                            seed_e = self._edge_tracker.seed_edges[seed_key]
                            others = set()
                            for sk, se in self._edge_tracker.seed_edges.items():
                                if sk != seed_key:
                                    others.update(se)
                            new_edges = len(seed_e - others)
                        time_added = meta.get("added_at", 0.0)
                        now = clock_of(self).time()
                        child_count = meta.get("child_count", 0)
                        select_count = fuzz_level
                        timed_out = meta.get("timed_out", False)
                        rare_edges = self._edge_tracker.rare_edge_count(seed_key)

                        # Track honggfuzz factor stats
                        if new_edges > 0 and now - time_added < 600:
                            self._hf_novelty_boosts += 1
                        if now - time_added < 60:
                            self._hf_freshness_boosts += 1
                        if child_count > 0:
                            self._hf_fertility_boosts += 1
                        if bitmap_size > 0 and len(seed) > 0:
                            density = (bitmap_size * 100) / len(seed)
                            if density > 50:
                                self._hf_density_boosts += 1
                        if timed_out:
                            self._hf_timeout_penalties += 1
                        input_entropy = self._seed_entropy_pct(seed, meta)
                        if input_entropy > ENTROPY_RANDOM_PCT or input_entropy < ENTROPY_SPARSE_PCT:
                            self._hf_entropy_penalties += 1

                        stack_depth = self._edge_tracker.get_seed_stack_depth(seed_key)
                        hf_kwargs = dict(
                            new_edges=new_edges,
                            time_added=time_added,
                            now=now,
                            input_size=len(seed),
                            input_entropy=input_entropy,
                            select_count=select_count,
                            child_count=child_count,
                            rare_edge_count=rare_edges,
                            timed_out=timed_out,
                            max_cov=max(1, self._edge_tracker.get_cumulative_edge_count()),
                            stack_depth=stack_depth,
                        )

                    self._last_perf_score = self._seed_scorer.score(
                        exec_us=exec_us,
                        avg_exec_us=avg_exec_us,
                        bitmap_size=bitmap_size,
                        avg_bitmap_size=avg_bitmap_size,
                        handicap=0,
                        depth=depth,
                        fuzz_level=fuzz_level,
                        n_fuzz=n_fuzz,
                        total_execs=max(1, self.exec_count),
                        mean_log_n_fuzz=self._cached_mean_log_n_fuzz,
                        favored=(seed_key in self._favored),
                        avg_distance=meta.get("avg_distance", -1.0) if self._distance else -1.0,
                        max_distance=(
                            self._dist_max_observed
                            if self._distance and self._dist_max_observed is not None
                            else (self._distance.max_distance if self._distance else 0.0)
                        ),
                        anneal_progress=self._anneal_progress,
                        min_distance=self._dist_min_observed or 0.0,
                        elapsed_sec=clock_of(self).time() - self.start_time,
                        t_x_minutes=self._seed_scorer.t_x_minutes,
                        katz_energy=(
                            self._katz_energy_of(seed_key)
                            if getattr(self, "_katz_energy_of", None) is not None
                            else 0.0
                        ),
                        doppler_energy=(
                            self._doppler.energy(self._doppler_key(seed_key))
                            if self._doppler is not None
                            else 0.0
                        ),
                        **hf_kwargs,
                        # The picked seed's own counts, not the last execution's.
                        **self._edge_tracker.seed_hw(seed_key),
                    )
                    if self._waypoints is not None:
                        self._last_perf_score = min(
                            self._last_perf_score
                            * self._waypoints.multiplier(meta.get("waypoint", NO_STRATUM)),
                            self._seed_scorer.max_mult * 100.0,
                        )
                    if self.validity_energy:
                        self._last_perf_score = min(
                            self._last_perf_score
                            * graded_validity_factor(parsed_fraction_from_meta(meta)),
                            self._seed_scorer.max_mult * 100.0,
                        )
                elif staged is None:
                    # Markov-generated or synthetic seed: reset to neutral multiplier
                    self._last_perf_score = 100.0
                if staged is None:
                    self._stage.begin(seed, self._last_perf_score)
                    if self._advisors is not None:
                        self._advise(seed)
                if self._diff_tracker:
                    self._check_differential(seed)
                # Deterministic-stage mutations are now drawn inline by
                # OperatorEngine.mutate() (see maybe_deterministic_mutation),
                # so they get the same execution/coverage/corpus-save path
                # as every other mutation instead of a separate blocking
                # loop that has to duplicate it.
                self.fuzz_one(seed)
                # Backpropagate this iteration's discovery up the MCTS path.
                # A no-op unless the mcts arm actually selected this seed —
                # update() ignores an empty path — so it stays correct when
                # Elo hands the pick to another strategy.
                if self._mcts is not None:
                    self._mcts.update(self._last_new_edge_count)
                if self._alphabeta is not None:
                    self._alphabeta.update(self._last_new_edge_count)
                i += 1
                effective_interval = self._stats_effective_interval()
                if self.exec_count - self._last_stats_exec >= effective_interval:
                    # Update favored set / top_rated cull queue every interval
                    if self._edge_tracker.seed_edges:
                        self._maybe_trim_sparse()
                        self._cull_queue()
                        self._refresh_cover(clock_of(self).time())
                    # Sample Shannon entropy for rate-of-change tracking
                    if self._edge_tracker._global_edge_hits:
                        sh = self._edge_tracker.shannon_entropy_global()
                        self._record_entropy_sample(sh)
                    # Feed incremental edge count to Structure-function detector
                    current_edges = self._edge_tracker.get_cumulative_edge_count()
                    delta = current_edges - self._last_structure_edge_count
                    self._structure_fn.update(delta)
                    if self._garch is not None:
                        self._garch.update(delta)
                    self._discovery_uniformity.update(delta)
                    verdict = self._discovery_uniformity.verdict()
                    if not verdict["homogeneous"] and verdict["n"] >= 32:
                        log.info(
                            "Discovery non-Poisson-dispersed: p=%.4f n=%d",
                            verdict["p"],
                            verdict["n"],
                        )
                    # Coverage-posterior calibration (core/analyzers/
                    # analyzer_coverage_posterior.py): score last tick's
                    # Chao2 discovery-probability forecast against this
                    # tick's realized discovery, and stash the verdict for
                    # the status line / final report. Read-only -- nothing
                    # schedules on it, same discipline as the dispersion
                    # corrections below.
                    gt = self._edge_tracker.good_turing_estimate()
                    self._coverage_posterior.tick(gt, delta > 0)
                    self._last_cov_post = self._coverage_posterior.verdict()
                    if self._last_cov_post["miscalibrated"]:
                        log.info(
                            "Coverage forecast %s: ece=%.3f bss=%s pairs=%d",
                            self._last_cov_post["verdict"],
                            self._last_cov_post["ece"],
                            self._last_cov_post["bss"],
                            self._last_cov_post["pairs"],
                        )
                    # Multiple-testing correction across the tests that run
                    # on this same `delta` series: structure_function's and
                    # discovery_uniformity's dispersion tests are the same
                    # statistic under different windowing, and garch's
                    # Ljung-Box test is a different null on the same input.
                    # Display-only -- see core/multiple_testing.py and
                    # docs/handover/handover_multiple_testing_2026-09-13.md
                    # for why this does not (yet) gate any decision.
                    self._last_dispersion_corrections = collect_and_correct(self)
                    self._last_structure_edge_count = current_edges
                    # Close this tick's corpus add/prune/reject bucket --
                    # additions and evictions are recorded as they happen in
                    # corpus_manager.py; tick() just closes the window. See
                    # core/corpus_flux.py and
                    # docs/handover/handover_thermo_stochastic_concepts_2026-09-12.md
                    # (P4-T6).
                    self._corpus_flux.tick()
                    # Feed the current AFLGo distance reading (if directed
                    # mode is active and at least one execution has produced
                    # one) to the scaling-exponent detector, once per tick.
                    if self._distance is not None and self._dist_last_value is not None:
                        self._distance_trend.update(self._dist_last_value)
                    # Feed per-column edge counts to CoverageHomogeneityDetector
                    if self.shm_cov and hasattr(self, "_homogeneity"):
                        log.debug("homogeneity: shm_cov present, observing col counts")
                        hit_counts = self.shm_cov.get_edge_counts()
                        n_cols = self._homogeneity.num_columns
                        col_totals_this_tick = [0] * n_cols
                        for edge_id, _count in hit_counts.items():
                            col_totals_this_tick[edge_id % n_cols] += 1
                        col_deltas = [
                            col_totals_this_tick[i] - self._homogeneity_col_cumulative[i]
                            for i in range(n_cols)
                        ]
                        self._homogeneity_col_cumulative = col_totals_this_tick
                        log.debug("homogeneity: col_deltas=%s", col_deltas)
                        self._homogeneity.observe(col_deltas)
                        try:
                            result = self._homogeneity.is_homogeneous()
                            log.debug("homogeneity: result=%s", result)
                            if not result["homogeneous"] and result["total_edges"] > 0:
                                log.info(
                                    "Coverage clustered: χ²=%.2f, p=%.4f, V=%.3f, edges=%d",
                                    result["chi2"],
                                    result["p_value"],
                                    result["cramers_v"],
                                    result["total_edges"],
                                )
                        except Exception as ex:
                            log.debug("Coverage homogeneity check failed: %s", ex)
                        self._observe_continuum(delta, hit_counts)
                    # Capture the homogeneity result for the regime detector.
                    # `result` is only defined inside the shm_cov branch above;
                    # fall back to None when the detector wasn't initialised
                    # or shm_cov isn't available.
                    homogeneity_result = (
                        result if (self.shm_cov and hasattr(self, "_homogeneity")) else None
                    )

                    # Record coverage snapshot for temporal analysis
                    self._snapshot_coverage()
                    self._maybe_resize_on_drops()
                    self._stats_tick_report()
                    self._append_coverage_log()
                    self._record_discovery_snapshot()
                    self._check_admission_rate()
                    # Feed the regime detector with all observed signals.
                    # The CriticalSlowingDown detector is already fed from
                    # _print_stats_dr_str (stats.py:583); we only read its
                    # state here.  The homogeneity detector is fed above.
                    execs_since_edge = self.exec_count - self._last_new_edge_exec
                    # F0 plateau: the streaming distinct-edge estimate has
                    # stopped growing.  Opt-in via the edge tracker's
                    # enable_f0 flag; None when the estimator is not wired,
                    # so observe() leaves classification unchanged.
                    f0_plateau = self._edge_tracker.f0_plateau()
                    self._regime.observe(
                        discovery_rate=self._stats.discovery_rate(),
                        structure_delta=delta,
                        homogeneity_result=homogeneity_result,
                        execs_since_edge=execs_since_edge,
                        exec_count=self.exec_count,
                        f0_plateau=f0_plateau,
                    )
                    # Regime-driven strategy adjustment
                    if self._regime.actionable:
                        regime = self._regime.regime
                        reason = self._regime.reason
                        log.info("REGIME: %s — %s", regime.value, reason)
                        if regime is CoverageRegime.SUBCRITICAL:
                            # Subcritical: escalate mutation diversity, force stall recovery
                            if not self._stall_recovery_active:
                                self._maybe_trigger_stall_recovery(execs_since_edge)
                            # Bump havoc energy if the operator engine exposes that knob
                            ops = getattr(self, "_operators", None)
                            if ops is not None and hasattr(ops, "_havoc_energy_scale"):
                                ops._havoc_energy_scale = min(
                                    getattr(ops, "_havoc_energy_scale", 1.0) * 1.5, 5.0
                                )
                        elif regime is CoverageRegime.CRITICAL:
                            # CSD: near a coverage jump — preserve current strategy
                            log.info("REGIME: critical — preserving strategy (%s)", reason)
                        elif regime is CoverageRegime.SUPERCRITICAL and self._stall_recovery_active:
                            # Healthy: clear any emergency state
                            self._stall_recovery_exit("supercritical regime")
                            log.info("REGIME: supercritical — clearing stall recovery")
                        self._regime.acknowledge()
                    # Stall detection: no new edges in threshold execs
                    if (
                        not self._stall_recovery_active
                        and execs_since_edge >= self._stall_threshold
                        and self.exec_count > 0
                    ):
                        self._maybe_trigger_stall_recovery(execs_since_edge)
                    # Corpus-size-based pruning: minimize when corpus is
                    # significantly larger than the edge-derived target size,
                    # even if --minimize-every-execs is not set.
                    self._check_corpus_size_and_prune()
                    self._refill_format_seeds()
                    if self.job_scheduler:
                        # P3-3 step 4: memory pruning, sanitizer/crash
                        # replays, and periodic GC as one precedence-aware
                        # queue instead of three independent ad-hoc gates.
                        self._maintenance.tick(self.exec_count)
                    else:
                        # Legacy path, byte-for-byte: independent gates,
                        # crash/sanitizer replays and gc.collect keyed off
                        # the raw iteration count rather than the stats
                        # interval.
                        self._legacy_memory_prune_tick()
                        if i % 500 == 0:
                            import gc

                            gc.collect()
                    self._last_stats_exec = self.exec_count
                    if self.stats_file:
                        self._dump_stats()
                        self._save_state()
                if not self.job_scheduler:
                    if i % 500 == 0 and self.replay_n > 0:
                        self._run_crash_replays()
                    if i % 500 == 0 and self._crash_shrinker is not None:
                        self._run_crash_tmin()
                    if i % CRASH_GDB_TICK_EXECS == 0 and self._crash_gdb.pending:
                        self._run_crash_gdb()
                    if i % 500 == 0 and (self.asan_target or self.ubsan_target):
                        self._run_sanitizer_replays()
        except (KeyboardInterrupt, SystemExit):
            pass
        except OSError:
            # ENOSPC / EMFILE mid-run is not a clean stop: the crash being
            # saved may be lost. Same handling as any other unexpected error.
            log.exception("Fuzzing aborted by OS error — persisting state before exit")
            self._aborted_by_error = True
        except Exception:
            # Everything below this try is end-of-run persistence: _dump_stats,
            # every _state_store.set, both _save_state, and the ablation fd
            # close. None of it is in a `finally`, so before this handler any
            # exception the loop did not name — a ValueError out of a scheduler,
            # a KeyError out of a mutator — propagated straight past all of it
            # and discarded the whole campaign: Markov model, Elo ratings,
            # crash-MI counters, GA/QEA/CMA-ES/MCTS generations. Hours of work
            # for a bug in one mutation. Catch broadly so the state lands, and
            # log the traceback so the underlying defect stays loud rather than
            # being swallowed (Hard Rule 20).
            log.exception("Fuzzing aborted by unexpected error — persisting state before exit")
            self._aborted_by_error = True

        self._drop_deferred_cores()
        # Final coverage snapshot for temporal analysis
        self._snapshot_coverage()
        self._dump_stats()
        self._dump_coverage_report()
        if self.markov.is_trained():
            self._state_store.set("markov", self.markov.to_dict())
        if self._field_hmm is not None:
            self._state_store.set("field_hmm", self._field_hmm.to_state())
        if self._use_mi and self._mi:
            self._state_store.set("mi", self._mi.to_dict())
        self._state_store.set("crash_mi", self._crash_mi.save())
        self._state_store.set("length_tracker", self._length_tracker.save())
        self._flush_pending_minimize()
        self._crash_gdb.close()
        if self.ga:
            self._state_store.set("ga", self.ga.to_dict())
            print(f"[*] GA: saved state (gen={self.ga.generation})")
        if self.qea:
            self._state_store.set("qea", self.qea.to_dict())
            print(f"[*] QEA: saved state (gen={self.qea.generation})")
        if self._cmaes:
            self._state_store.set("cmaes", self._cmaes.to_dict())
            print(f"[*] CMA-ES: saved state (gen={self._cmaes.generation})")
        if self._mcts is not None:
            # Drop stats for seeds minimization removed, so the persisted
            # state does not grow without bound across resumes.
            if self._lineage is not None:
                self._mcts.prune(set(self._lineage.nodes))
            self._state_store.set("mcts", self._mcts.to_dict())
            print(f"[*] MCTS: saved state ({self._mcts.stats()['tracked_nodes']} nodes)")
        if self._alphabeta is not None:
            if self._lineage is not None:
                self._alphabeta.prune(set(self._lineage.nodes))
            self._state_store.set("alphabeta", self._alphabeta.to_dict())
            print(f"[*] AlphaBeta: saved state ({self._alphabeta.stats()['tracked_nodes']} nodes)")
        if self._kruskal_count is not None:
            self._state_store.set("kruskal_count", self._kruskal_count.to_dict())
        self._save_strata()
        if self._entropy_kl is not None:
            self._state_store.set("entropy_kl", self._entropy_kl.to_dict())
        if self._content_novelty is not None:
            self._state_store.set("content_novelty", self._content_novelty.to_dict())
        if self._entropy_zscore is not None:
            self._state_store.set("entropy_zscore", self._entropy_zscore.to_dict())
        self._save_learned()
        if self._fluctuation is not None:
            self._state_store.set("fluctuation", self._fluctuation.snapshot())
            samples = sum(len(v) for v in self._fluctuation._states.values())
            print(f"[*] Fluctuation: saved state (samples={samples})")
        if self._garch is not None:
            self._state_store.set("garch", self._garch.save())
        if self._continuum is not None:
            self._state_store.set("continuum", self._continuum.save())
        self._state_store.set("corpus_flux", self._corpus_flux.save())
        if getattr(self, "_temp_controller", None) is not None:
            # The observer's disturbance state and the PI accumulator are
            # both histories, so a resume that drops them restarts the loop
            # cold on a campaign that is anything but. Persisted together or
            # not at all -- restoring the accumulator without the observer
            # would apply an integral built against a disturbance estimate
            # that no longer exists.
            self._state_store.set("temperature_control", self._temp_controller.to_dict())
        self._save_state()
        if self._cmplog is not None:
            # Releases this run's .cmplog/.counts/.sites files. Nothing else
            # called stop(), so every run left its trio behind under a fresh
            # uuid and the cache directory grew for the life of the machine.
            with contextlib.suppress(Exception):
                self._cmplog.stop()
        if self._sand is not None:
            self._sand.stop()
        if self._push is not None:
            # Lets alerts for crashes found just before stop still go out.
            self._push.close()
        if self._tcp_inbox is not None:
            # Frees the port; seeds still queued are not run (counted as unrun).
            self._tcp_inbox.close()
            self._report_tcp_seeds()
        if self._ablation_file:
            self._ablation_file.flush()
            self._ablation_file.close()
            self._ablation_file = None
            print(f"[*] Schedule ablation log: {self._ablation_path}")
        if not self.quiet_stats:
            self.print_stats()
        stop_word = "aborted by an unexpected error" if self._aborted_by_error else "stopped"
        print(
            f"\n\n[*] Fuzzing {stop_word}. {self.crash_count} crashes found "
            f"({len(self.crash_sigs)} unique signatures)."
        )
        if self._aborted_by_error:
            print("[!] State was persisted; see the log for the traceback.")
        if self.crash_sigs:
            print("[*] Crash signatures:")
            for sig, count in sorted(self.crash_sigs.items(), key=lambda x: -x[1]):
                print(f"    {sig} ({count}x)")
            print(f"\n[*] Crash files in: {self.crashes_dir}")
        # Show convergence stats for every active scheduler
        if self.mc and self.mc_bandit:
            print("\n[*] Bandit convergence (Thompson sampling):")
            for name, (a, b) in sorted(
                # bandit_stats() subtracts priors, so never-selected arms show
                # (0, 0) and are omitted below
                self.mc.bandit_stats().items(),
                key=lambda x: -(x[1][0] / max(x[1][0] + x[1][1], 1)),
            ):
                if a + b <= 0:
                    continue
                total = a + b
                pct = a / total * 100 if total else 0
                print(f"    {name:20s}: {a:.1f}/{b:.1f} ({pct:.0f}% success)")
        if self._mopt:
            print("\n[*] MOpt convergence (PSO):")
            for p in self._mopt.particle_stats()[:5]:
                print(
                    f"    {p['name']:<20s}: fitness={p['fitness']:.4f} "
                    f"top={p['top_op']}({p['top_prob']:.1%})"
                )
        if self._cmaes:
            print("\n[*] CMA-ES convergence:")
            stats = self._cmaes.convergence_stats()
            print(
                f"    generation={stats['generation']} sigma={stats['sigma']:.4f} "
                f"top={stats['top_op']}({stats['top_prob']:.1%}) "
                f"discoveries={stats['total_discoveries']}/{stats['total_execs']}"
            )
        if self._replicator:
            print("\n[*] Replicator convergence:")
            for s in self._replicator.operator_stats():
                if s["window_execs"] > 0:
                    rate = s["window_successes"] / s["window_execs"] * 100
                    print(
                        f"    {s['name']:<20s}: pop={s['population']:.4f} "
                        f"({s['window_successes']}/{s['window_execs']} = {rate:.0f}%)"
                    )
        # Seed strategy convergence (only strategies actually used this run)
        # Same table (and op_/seed_ display names) as the report's strategy
        # section; the rows functions only decide which strategies appear.
        from fuzzer_tool.services.report import strategy_table_lines

        seed_rows = self._seed_convergence_rows()
        if seed_rows:
            print("\n[*] Seed strategy convergence:")
            for line in strategy_table_lines(
                self._elo, [f"seed_{s}" for s, *_ in seed_rows], "    "
            ):
                print(line)
        pos_rows = self._position_convergence_rows()
        if pos_rows:
            print("\n[*] Position strategy convergence:")
            for line in strategy_table_lines(
                self._elo, [POS_STRATEGY_PREFIX + s for s, *_ in pos_rows], "    "
            ):
                print(line)
        # Operator strategy convergence (only schedulers actually selected)
        op_rows = self._operator_convergence_rows()
        if op_rows:
            print("\n[*] Operator strategy convergence:")
            for line in strategy_table_lines(self._elo, [s for s, *_ in op_rows], "    "):
                print(line)
        self._print_run_summary()
        epoch_end = time.time()
        boot_end = time.monotonic()
        try:
            with open("/proc/uptime") as f:
                boot_end = float(f.read().split()[0])
        except OSError:
            pass
        print(
            f"\n[*] Epoch end: {epoch_end:.3f} ({datetime.datetime.fromtimestamp(epoch_end).isoformat()})"
        )
        print(f"[*] Boot ticks end: {boot_end:.3f}")
        print()  # blank line before next epoch or shell prompt
        # Hand os.environ back the way we found it. setup_env_for_run() puts
        # the cmplog shim on the process-global LD_PRELOAD, and that shim
        # conflicts with the ASAN runtime, so anything exec'd after this run
        # -- the next epoch in a multi-target session, a replay, a caller
        # embedding Fuzzer -- would silently find no crashes.
        if self._cmplog is not None:
            self._cmplog.restore_env()
        if getattr(self, "_crash_sym_sink", None) is not None:
            self._crash_sym_sink.close()
        # cmplog's restore_env() above only ever undid its own LD_PRELOAD
        # edit. __AFL_DIST_SHM_ID, __AFL_SHM_ID, AFL_MAP_SIZE, the ASAN
        # LD_PRELOAD injection and UBSAN_OPTIONS were never restored, so
        # they leaked into whatever ran next in this process -- see
        # finding #10. _restore_environ() puts back everything this Fuzzer
        # (or an earlier one in the same process) changed.
        _restore_environ()
