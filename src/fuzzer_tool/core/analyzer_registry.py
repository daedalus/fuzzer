"""Analyzer dispatcher: single source of truth for pluggable analysis components.

Mirrors ``core.operator_registry`` (the mutation-operator dispatcher) but for
the fuzzer's detector/estimator components -- transfer entropy, crash-outcome
mutual information, length/edge correlation, work-functional fluctuation
tracking, structure-function stall detection, and so on. Historically each of
these was wired ad hoc, inline in ``Fuzzer.__init__``: a local ``from
fuzzer_tool.core.<x> import <Y>`` import, construction, an optional
state-store restore, and an optional log line, repeated with slightly
different shape at each of ~20 call sites. That made "does this analyzer get
constructed, and under what condition" a question you could only answer by
reading the whole constructor.

Every analyzer is now registered here exactly once as an :class:`AnalyzerSpec`:

- ``available(fuzzer)``  -- reads the gating flag already set on *fuzzer*
  (mirrors ``OperatorSpec.available``'s ``getattr(f, "enable_x", False)``
  style). ``None`` means always available.
- ``activate(fuzzer)``   -- constructs the analyzer, restores any saved
  state-store data, and does its one-time log/print. Called only when
  ``available`` passes.
- ``deactivate(fuzzer)`` -- sets the "off" defaults (usually ``None``).
  Called when ``available`` fails. Optional; defaults to a no-op, for
  analyzers that have no gating flag and are always constructed.

``REGISTRY.wire_all(fuzzer)`` runs every registered spec in registration
order and returns ``{name: activated_bool}`` for introspection/testing.
Call it once from ``Fuzzer.__init__``, after ``self._state_store`` and
``self.max_len`` are set (both are read by multiple factories) and after
each analyzer's own gating-flag attribute has been assigned.

Adding an analyzer means one ``REGISTRY.register(...)`` call here -- nothing
else. Fuzzer.__init__ should not import an analyzer module directly; if it
does, that analyzer belongs in this registry instead.

Migration status: complete. All ~20 analyzer/detector components previously
wired inline in Fuzzer.__init__ are registered here -- fluctuation,
transfer_entropy, crash_mi, length_tracker, structure_function, sensitivity,
execution_time, exec_time_anomaly, frameshift, format_learner,
corpus_compression, elo, distance, trace, checksum_learner, csd,
coverage_homogeneity, garch, continuum, coverage_regime. The one deliberate
exception is `kalman` (core.kalman.RobustKF): its usage is embedded in
something else's construction (an unconditional filter-smoothing usage in
services/stats.py), not a standalone analyzer with its own gating flag, so there's no good single
migration site. Two later, non-migration additions follow the same pattern:
`occupation` (core.analyzers.analyzer_occupation.LongitudinalRarity, finite-time edge-count
occupation) and `causal_sector` (core.analyzers.analyzer_causal_sector.CausalSectorGraph,
soft-requires `transfer_entropy`) -- see
docs/handover/handover_RoRd.md. A third, `discovery_uniformity`
(core.analyzers.analyzer_discovery_uniformity.DiscoveryUniformityDetector), is the
nonparametric member of the regime_detection family: a rolling Poisson
index-of-dispersion test of per-tick discovery counts, sitting next
to `garch`/`structure_function`/`csd` without sharing any of their parametric noise-model
assumptions. A fourth, `kuramoto_sync`
(core.analyzers.analyzer_kuramoto_sync.KuramotoSyncMonitor), soft-requires the
`op_kuramoto` scheduler (`available` reads `f._op_kuramoto`, set earlier in
`Fuzzer.__init__` than this registry's main-phase `wire_all()` call) and
reuses `CriticalSlowingDown` unmodified against the Kuramoto order
parameter instead of the discovery rate -- see
docs/handover/handover_kuramoto_sync_monitor_2026-09-21.md.
A fifth, `coverage_posterior`
(core.analyzers.analyzer_coverage_posterior.CoveragePosteriorMonitor), is
the reliability calibration of the Chao2 discovery-probability forecast
(AlexNot-style posterior + out-of-model share) -- see
docs/handover/handover_coverage_posterior_2026-12-02.md.
construction site to migrate. See
docs/handover/handover_analyzer_registry_2026-09-07.md for the full
per-component history and verification notes.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fuzzer_tool.core.cadence import phase_of
from fuzzer_tool.core.count_min import PathCount
from fuzzer_tool.core.nb_gate import GateMode

log = logging.getLogger(__name__)

# The fuzzer instance is passed around duck-typed (mirrors operator_registry's
# `available: Callable[[object, bytes], bool]` predicates): analyzers reach
# into whatever attributes they need (``_state_store``, ``max_len``, their own
# gating flag, ...), so ``Any`` is the honest annotation here, not a laxness
# shortcut -- a narrower type would either be `object` (too narrow to use) or
# a `Fuzzer` import that would make this module depend on the very class that
# depends on it.
FuzzerLike = Any


@dataclass(frozen=True)
class AnalyzerSpec:
    """Static registration metadata for one analyzer component."""

    name: str
    category: str
    activate: Callable[[FuzzerLike], None]
    available: Callable[[FuzzerLike], bool] | None = None
    deactivate: Callable[[FuzzerLike], None] | None = None
    # "main" (default) is the single wire_all() call near the top of
    # Fuzzer.__init__. "early" is for the rare analyzer with a real ordering
    # constraint on something later in __init__ (currently just
    # `sensitivity`, which must exist before _init_seed_metadata() so resume
    # can restore sensitivity.json) -- wired from its own earlier call.
    phase: str = "main"
    # True only for analyzers whose original inline construction was itself
    # wrapped in try/except (currently just `checksum_learner`). wire_all()
    # catches and logs instead of propagating, exactly reproducing that
    # analyzer's original fail-open behaviour -- this is NOT a general
    # error-swallowing switch; every other analyzer still fails Fuzzer()
    # the way its inline predecessor would have.
    swallow_errors: bool = False


class AnalyzerRegistry:
    """Registry/dispatcher of analyzer components (single source of truth)."""

    def __init__(self) -> None:
        self._specs: dict[str, AnalyzerSpec] = {}

    def register(self, spec: AnalyzerSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate analyzer registration: {spec.name!r}")
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        """All registered analyzer names, in registration order."""
        return list(self._specs)

    def specs(self) -> list[AnalyzerSpec]:
        """All registered specs, in registration order."""
        return list(self._specs.values())

    def categories(self) -> dict[str, set[str]]:
        cats: dict[str, set[str]] = {}
        for spec in self._specs.values():
            cats.setdefault(spec.category, set()).add(spec.name)
        return cats

    def wire_all(self, fuzzer: FuzzerLike, phase: str = "main") -> dict[str, bool]:
        """Construct every available *phase*-matching analyzer, in order.

        Returns ``{name: True}`` for each analyzer that was activated and
        ``{name: False}`` for each that was left at its off-default --
        useful for tests and for a one-line startup summary. Construction
        errors propagate (a broken analyzer fails ``Fuzzer()`` the same way
        its inline predecessor would have) unless the spec sets
        ``swallow_errors=True``, in which case they're logged and treated
        as "not activated" instead.
        """
        activated: dict[str, bool] = {}
        for name, spec in self._specs.items():
            if spec.phase != phase:
                continue
            is_available = spec.available(fuzzer) if spec.available is not None else True
            if is_available and spec.swallow_errors:
                try:
                    spec.activate(fuzzer)
                except Exception as exc:  # noqa: BLE001 - mirrors the original inline try/except
                    log.debug("%s init failed: %s", name, exc)
                    is_available = False
                    if spec.deactivate is not None:
                        spec.deactivate(fuzzer)
            elif is_available:
                spec.activate(fuzzer)
            elif spec.deactivate is not None:
                spec.deactivate(fuzzer)
            activated[name] = is_available
        return activated


REGISTRY = AnalyzerRegistry()


def _activate_fluctuation(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_fluctuation import WorkFunctional

    f._fluctuation = WorkFunctional(beta=f._fluctuation_beta, window=f._fluctuation_window)
    data = f._state_store.get("fluctuation")
    if data is not None:
        f._fluctuation.restore(data)
        print(
            f"[*] Fluctuation tracker loaded (beta={f._fluctuation_beta}, "
            f"samples={sum(len(v) for v in f._fluctuation._states.values())})"
        )


def _deactivate_fluctuation(f: FuzzerLike) -> None:
    f._fluctuation = None


REGISTRY.register(
    AnalyzerSpec(
        name="fluctuation",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_fluctuation_requested", False)),
        activate=_activate_fluctuation,
        deactivate=_deactivate_fluctuation,
    )
)


def _activate_transfer_entropy(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_transfer_entropy import TECorrection, TransferEntropy

    mode = getattr(f, "_te_correction", TECorrection.SHUFFLE)
    f._te = TransferEntropy(history_length=1, correction=mode)
    f._te_input_history = []
    f._te_edge_history = []
    f._te_history_max = 500
    f._te_obs = 0  # observations ever recorded; drives the refresh cadence
    log.info("Transfer entropy tracking enabled")


def _deactivate_transfer_entropy(f: FuzzerLike) -> None:
    f._te = None


REGISTRY.register(
    AnalyzerSpec(
        name="transfer_entropy",
        category="mutual_information",
        available=lambda f: bool(getattr(f, "_use_transfer_entropy", False)),
        activate=_activate_transfer_entropy,
        deactivate=_deactivate_transfer_entropy,
    )
)


def _activate_occupation(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_occupation import LongitudinalRarity

    f._occupation_rarity = LongitudinalRarity()
    f._last_occupation = None
    f._occupation_max_edges = 256
    log.info("Occupation tracking enabled")


def _deactivate_occupation(f: FuzzerLike) -> None:
    f._occupation_rarity = None
    f._last_occupation = None


REGISTRY.register(
    AnalyzerSpec(
        name="occupation",
        category="coverage",
        available=lambda f: bool(getattr(f, "_use_occupation", False)),
        activate=_activate_occupation,
        deactivate=_deactivate_occupation,
    )
)


def _activate_causal_sector(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_causal_sector import CausalSectorGraph

    f._causal_sector = CausalSectorGraph()
    log.info("Causal-sector graph enabled")


def _deactivate_causal_sector(f: FuzzerLike) -> None:
    f._causal_sector = None


# Registered after transfer_entropy so that within one wire_all() pass, when
# both flags are on, f._te already exists by the time this activate() runs
# (same registration-order dependency pattern as the coverage_regime cluster
# below). `available` soft-requires transfer_entropy: a causal-sector graph
# with no TE source to feed it would just sit empty.
REGISTRY.register(
    AnalyzerSpec(
        name="causal_sector",
        category="mutual_information",
        available=lambda f: (
            bool(getattr(f, "_use_causal_sector", False))
            and bool(getattr(f, "_use_transfer_entropy", False))
        ),
        activate=_activate_causal_sector,
        deactivate=_deactivate_causal_sector,
    )
)


def _activate_crash_mi(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_crash_eta import CrashMITracker

    f._crash_mi = CrashMITracker(max_positions=f.max_len, min_observations=20)
    crash_mi_data = f._state_store.get("crash_mi")
    if crash_mi_data is not None:
        f._crash_mi.load(crash_mi_data)
        log.info(
            "Crash MI tracker loaded: %d execs, %d crashes",
            f._crash_mi.total_execs,
            f._crash_mi.total_crashes,
        )


REGISTRY.register(
    AnalyzerSpec(
        name="crash_mi",
        category="mutual_information",
        activate=_activate_crash_mi,
    )
)


def _activate_length_tracker(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_length_mi import LengthEdgeTracker

    # core.analyzers.analyzer_length_mi is on the mypy strictness-exemption ratchet list
    # (untyped legacy module); ignore the resulting no-untyped-call here
    # rather than exempting this module too.
    f._length_tracker = LengthEdgeTracker()  # type: ignore[no-untyped-call]
    lt_data = f._state_store.get("length_tracker")
    if lt_data is not None:
        f._length_tracker.load(lt_data)
        log.info("Length-edge tracker loaded: %d execs", f._length_tracker.total_execs)


REGISTRY.register(
    AnalyzerSpec(
        name="length_tracker",
        category="mutual_information",
        activate=_activate_length_tracker,
    )
)


def _activate_structure_function(f: FuzzerLike) -> None:
    # Local import of the fuzzer module (not a top-level import) to avoid
    # the circular import that a top-level one would create: services.fuzzer
    # imports this registry module at load time.
    from fuzzer_tool.core.analyzers.analyzer_structure_function import StructureFunctionDetector
    from fuzzer_tool.services import fuzzer as _fuzzer_mod

    f._structure_fn = StructureFunctionDetector(
        max_buffer_pow=_fuzzer_mod.STRUCTURE_BUFFER_POW,
        min_samples=_fuzzer_mod.STRUCTURE_MIN_SAMPLES,
    )
    f._last_structure_edge_count = 0


REGISTRY.register(
    AnalyzerSpec(
        name="structure_function",
        category="regime_detection",
        activate=_activate_structure_function,
    )
)


def _activate_discovery_uniformity(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_discovery_uniformity import DiscoveryUniformityDetector

    f._discovery_uniformity = DiscoveryUniformityDetector()


REGISTRY.register(
    AnalyzerSpec(
        name="discovery_uniformity",
        category="regime_detection",
        activate=_activate_discovery_uniformity,
    )
)


def _activate_coverage_posterior(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_coverage_posterior import CoveragePosteriorMonitor

    f._coverage_posterior = CoveragePosteriorMonitor()
    # Latest verdict for the status line, populated by the stats tick
    # (same stash pattern as _last_dispersion_corrections).
    f._last_cov_post = None


REGISTRY.register(
    AnalyzerSpec(
        name="coverage_posterior",
        category="coverage",
        activate=_activate_coverage_posterior,
    )
)


def _activate_corpus_flux(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_corpus_flux import CorpusFlux

    f._corpus_flux = CorpusFlux()
    data = f._state_store.get("corpus_flux")
    if data is not None:
        f._corpus_flux.load(data)


REGISTRY.register(
    AnalyzerSpec(
        name="corpus_flux",
        category="regime_detection",
        activate=_activate_corpus_flux,
    )
)


def _activate_sensitivity(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_sensitivity import ByteSensitivityTracker

    f._sensitivity = ByteSensitivityTracker(max_seeds=50, max_bytes=f.max_len, sample_rate=0.02)


REGISTRY.register(
    AnalyzerSpec(
        name="sensitivity",
        category="mutation_feedback",
        activate=_activate_sensitivity,
        # Constructed before Fuzzer._init_seed_metadata() so a resumed run
        # can restore sensitivity.json -- it raised AttributeError
        # otherwise. Its own usage is separately gated at call time by the
        # `_use_sensitivity` flag (set directly in __init__, not through
        # this registry); construction itself is unconditional.
        phase="early",
    )
)


def _activate_byte_interaction(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_interaction import ByteInteractionTracker

    f._byte_interaction = ByteInteractionTracker(rng=f._rng)


def _deactivate_byte_interaction(f: FuzzerLike) -> None:
    f._byte_interaction = None


REGISTRY.register(
    AnalyzerSpec(
        name="byte_interaction",
        category="mutation_feedback",
        activate=_activate_byte_interaction,
        available=lambda f: bool(getattr(f, "_use_byte_interaction", False)),
        deactivate=_deactivate_byte_interaction,
    )
)


def _activate_field_hmm(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_field_hmm import FieldHmmAnalyzer

    # Saved model first; a missing or different-K one is refit on the corpus.
    f._field_hmm = FieldHmmAnalyzer(n_states=f._field_hmm_states, rng=f._rng)
    saved = f._state_store.get("field_hmm")
    if saved is not None and f._field_hmm.load_state(saved):
        return
    if saved is not None:
        log.warning("field_hmm: saved model does not fit %d states; refitting", f._field_hmm_states)
    f._field_hmm.fit_corpus(f.corpus, f.seed_meta)


def _deactivate_field_hmm(f: FuzzerLike) -> None:
    f._field_hmm = None


REGISTRY.register(
    AnalyzerSpec(
        name="field_hmm",
        category="mutation_feedback",
        activate=_activate_field_hmm,
        available=lambda f: bool(getattr(f, "_use_field_hmm", False)),
        deactivate=_deactivate_field_hmm,
    )
)


def _activate_execution_time(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_execution_time import ExecutionTimeTracker

    f._exec_time_tracker = ExecutionTimeTracker()


REGISTRY.register(
    AnalyzerSpec(
        name="execution_time",
        category="timing",
        activate=_activate_execution_time,
    )
)


def _activate_exec_time_anomaly(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_exec_time_anomaly import ExecTimeCalibrator

    f._exec_time_anomaly = ExecTimeCalibrator()


REGISTRY.register(
    AnalyzerSpec(
        name="exec_time_anomaly",
        category="timing",
        activate=_activate_exec_time_anomaly,
    )
)


def _activate_frameshift(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_frameshift import FrameShift

    f._frameshift = FrameShift(max_relations=64)


REGISTRY.register(
    AnalyzerSpec(
        name="frameshift",
        category="structural",
        activate=_activate_frameshift,
    )
)


def _activate_format_learner(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_format_learner import FormatLearner

    # Shared RandPool (Hard Rule 16): weighted_position() samples through
    # it so --seed reproduces a campaign that hits the field arm.
    # --format-consistency-k / --format-reseg thread the Larchenko gate and
    # Favole's re-segmentation trigger (survey P3/P6).
    f._format_learner = FormatLearner(
        max_timeline=10000,
        rng=f._rng,
        consistency_k=getattr(f, "_format_consistency_k", 0),
        reseg_enabled=getattr(f, "_format_reseg", False),
    )


def _deactivate_format_learner(f: FuzzerLike) -> None:
    f._format_learner = None


REGISTRY.register(
    AnalyzerSpec(
        name="format_learner",
        category="structural",
        available=lambda f: bool(getattr(f, "_learn_format_requested", False)),
        activate=_activate_format_learner,
        deactivate=_deactivate_format_learner,
    )
)


def _activate_corpus_compression(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_corpus_compression import CorpusCompressor

    f._ppmd = CorpusCompressor()


def _deactivate_corpus_compression(f: FuzzerLike) -> None:
    f._ppmd = None


REGISTRY.register(
    AnalyzerSpec(
        name="corpus_compression",
        category="structural",
        available=lambda f: bool(getattr(f, "_corpus_ppmd_requested", False)),
        activate=_activate_corpus_compression,
        deactivate=_deactivate_corpus_compression,
    )
)


def _activate_quasiperiodicity(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_quasiperiodicity import QuasiperiodicityAnalyzer

    f._qp = QuasiperiodicityAnalyzer()


def _deactivate_quasiperiodicity(f: FuzzerLike) -> None:
    f._qp = None


REGISTRY.register(
    AnalyzerSpec(
        name="quasiperiodicity",
        category="structural",
        # Opt-in like corpus_compression, pending an A/B run (see
        # docs/handover/handover_oeis_port_candidates_2026-09-12.md, C2) --
        # this is a new, unmeasured novelty signal and should not change
        # scheduling weights for anyone until it has one, same policy as
        # --tang and --continuum (handover_done_2026-09-06.md §14).
        available=lambda f: bool(getattr(f, "_corpus_quasiperiodicity_requested", False)),
        activate=_activate_quasiperiodicity,
        deactivate=_deactivate_quasiperiodicity,
    )
)


def _activate_elo(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_elo import BayesianEloTracker

    # Local import: services.fuzzer defines _OPERATOR_STRATEGY_NAMES /
    # _SEED_STRATEGY_NAMES and imports this registry module at load time.
    from fuzzer_tool.services import fuzzer as _fuzzer_mod
    from fuzzer_tool.services.position_arena import POSITION_STRATEGY_NAMES

    f._elo = BayesianEloTracker(
        initial_mu=1500,
        initial_sigma=350,
        beta=200,
        tau=5.0,
        min_matches=10,
    )
    log.info("Elo rating system enabled (k=16, decay=0.99)")
    f._elo_decay_interval = 100
    # Start part-way through the first period so the first decay does not land
    # on the same round as the other 100-period sites (see core/cadence.py).
    f._elo_decay_counter = phase_of("elo.decay", f._elo_decay_interval)
    f._elo_match_window = []
    elo_data = f._state_store.get("elo")
    if elo_data is not None:
        f._elo.from_dict(elo_data)
        log.info("Elo tracker loaded from state store (%d operators)", len(f._elo.mu))

    # Pre-register all strategy names so Elo can arbitrate immediately
    # (without this, select_strategy requires min_matches before considering
    # a strategy).
    for s in _fuzzer_mod._OPERATOR_STRATEGY_NAMES:
        f._elo._strategy_mu.setdefault(s, f._elo.initial_mu)
        f._elo._strategy_sigma_sq.setdefault(s, f._elo.initial_sigma**2)
        f._elo._strategy_match_count.setdefault(s, 0)
    for s in _fuzzer_mod._SEED_STRATEGY_NAMES:
        key = f"seed_{s}"
        f._elo._strategy_mu.setdefault(key, f._elo.initial_mu)
        f._elo._strategy_sigma_sq.setdefault(key, f._elo.initial_sigma**2)
        f._elo._strategy_match_count.setdefault(key, 0)
    for s in POSITION_STRATEGY_NAMES:
        key = f"pos_{s}"
        f._elo._strategy_mu.setdefault(key, f._elo.initial_mu)
        f._elo._strategy_sigma_sq.setdefault(key, f._elo.initial_sigma**2)
        f._elo._strategy_match_count.setdefault(key, 0)


def _deactivate_elo(f: FuzzerLike) -> None:
    f._elo = None


REGISTRY.register(
    AnalyzerSpec(
        name="elo",
        category="scheduling",
        available=lambda f: bool(getattr(f, "_use_elo", False)),
        activate=_activate_elo,
        deactivate=_deactivate_elo,
    )
)


def _activate_distance(f: FuzzerLike) -> None:
    import os

    from fuzzer_tool.core.analyzers.analyzer_distance import DistanceMetric, TargetDistance
    from fuzzer_tool.core.run_mode import Switch

    f._distance = TargetDistance(
        f.target,
        f._distance_targets,
        use_cfg_cache=f._use_cfg_cache,
        debug=f.debug,
        gate_bonus=getattr(f, "_gate_bonus", 0.0),
        metric=getattr(f, "_distance_metric", DistanceMetric.HARMONIC),
        prove_dead=Switch.ON if getattr(f, "_dead_verdicts", None) is not None else Switch.OFF,
        verdicts=getattr(f, "_dead_verdicts", None),
    )
    f._dist_table_shm = None
    f._branch_counts = None
    if f._distance.load():
        for addr in sorted(f._distance.dead_targets):
            print(f"[!] --prove-dead: target {addr:#x} is statically unreachable; dropped")
        print(
            f"[*] Directed mode: {len(f._distance.target_addrs)} target(s), "
            f"{len(f._distance.functions)} functions mapped"
        )
        if f._distance._bb_value:
            try:
                from fuzzer_tool.adapters.shm import DistanceTableShm

                # Keys are trace-pc call-site addresses relative to the
                # object base (__sancov_pcs); the shim looks up
                # pc - dladdr_base.
                table = f._distance.pc_distance_table()
                if not table:
                    base = f._distance._base_addr or 0
                    table = {
                        bb_start - base: dist for bb_start, dist in f._distance._bb_value.items()
                    }
                plan = _plan_waypoints(f)
                node_of = plan.node_of if plan is not None else None
                if plan is not None:
                    table = {**plan.dist, **table}
                f._dist_table_shm = DistanceTableShm(table, node_of)
                if f._dist_table_shm.shm_id >= 0:
                    os.environ["__AFL_DIST_SHM_ID"] = f._dist_table_shm.env_id
                    print(
                        f"[*] AFLGo distance table: {len(table)} sites "
                        "uploaded (SHM-tail channel active)"
                    )
                    if plan is not None:
                        _attach_waypoints(f, plan)
                    _attach_branch_counts(f)
            except OSError as e:
                log.warning("Distance table upload failed: %s", e)
    else:
        print("[!] Directed mode: failed to load target distances, falling back to coverage")
        f._distance = None


def _plan_waypoints(f: FuzzerLike):
    """--waypoints: dominator stages to probe keys; None when off or unresolved."""
    if not getattr(f, "_waypoints_requested", False):
        return None
    from fuzzer_tool.core.waypoints import plan_waypoints

    plan = plan_waypoints(f._distance)
    if plan is None:
        log.warning("--waypoints: no waypoint resolved to a probe site; off")
    return plan


def _attach_waypoints(f: FuzzerLike, plan) -> None:
    """Waypoint race + its node bitmap (one bit per stage)."""
    import os

    from fuzzer_tool.adapters.shm import NodeBitmapShm
    from fuzzer_tool.core.waypoints import WaypointRace

    try:
        f._waypoint_bmp = NodeBitmapShm(num_nodes=plan.n_stages)
    except OSError as e:
        log.warning("--waypoints: node bitmap upload failed: %s", e)
        return
    os.environ["__AFL_NODE_BITMAP_ID"] = f._waypoint_bmp.env_id
    f._waypoints = WaypointRace(plan.n_stages)
    print(f"[*] Waypoints: {plan.n_stages} stages, {len(plan.node_of)} probe sites")


def _attach_branch_counts(f: FuzzerLike) -> None:
    """--distance-metric likelihood: per-slot hit counters re-weight p(v|u)."""
    import os

    from fuzzer_tool.adapters.shm import DistHitsShm
    from fuzzer_tool.core.analyzers.analyzer_distance import DistanceMetric
    from fuzzer_tool.services.branch_counts import BranchCounts

    if getattr(f, "_distance_metric", None) is not DistanceMetric.LIKELIHOOD:
        return
    try:
        hits = DistHitsShm(f._dist_table_shm)
    except OSError as e:
        log.warning("likelihood: site counter upload failed: %s", e)
        return
    os.environ["__AFL_DIST_HITS_ID"] = hits.env_id
    f._branch_counts = BranchCounts(f._distance, f._dist_table_shm, hits)
    print("[*] Likelihood metric: observed branch counts on")


def _deactivate_distance(f: FuzzerLike) -> None:
    f._distance = None
    f._dist_table_shm = None
    f._branch_counts = None
    f._waypoints = None
    f._waypoint_bmp = None


REGISTRY.register(
    AnalyzerSpec(
        name="distance",
        category="directed_fuzzing",
        available=lambda f: bool(getattr(f, "_distance_targets", None)),
        activate=_activate_distance,
        deactivate=_deactivate_distance,
    )
)


def _activate_trace(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_trace import CrashTracer

    f._tracer = CrashTracer(f.target)


def _deactivate_trace(f: FuzzerLike) -> None:
    f._tracer = None


REGISTRY.register(
    AnalyzerSpec(
        name="trace",
        category="crash_triage",
        available=lambda f: bool(getattr(f, "_trace_crashes_requested", False)),
        activate=_activate_trace,
        deactivate=_deactivate_trace,
    )
)


def _activate_checksum_learner(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_checksum_learner import ChecksumLearner

    f.checksum_learner = ChecksumLearner(f)


def _deactivate_checksum_learner(f: FuzzerLike) -> None:
    f.checksum_learner = None


REGISTRY.register(
    AnalyzerSpec(
        name="checksum_learner",
        category="format_recovery",
        activate=_activate_checksum_learner,
        deactivate=_deactivate_checksum_learner,
        # The only analyzer whose original inline construction was itself
        # wrapped in try/except: recovers unknown linear checksum
        # polynomials via Berlekamp-Massey/GCD, which can fail on inputs
        # that don't fit that model. That was never meant to fail Fuzzer().
        swallow_errors=True,
    )
)


def _activate_checksum_sites(f: FuzzerLike) -> None:
    from fuzzer_tool.core.checksum_sites import SiteBook

    f._cksum_sites = SiteBook()


def _deactivate_checksum_sites(f: FuzzerLike) -> None:
    f._cksum_sites = None


REGISTRY.register(
    AnalyzerSpec(
        name="checksum_sites",
        category="format_recovery",
        activate=_activate_checksum_sites,
        deactivate=_deactivate_checksum_sites,
        available=lambda f: bool(getattr(f, "checksum_sites", False)),
    )
)


def _activate_merkle_sites(f: FuzzerLike) -> None:
    from fuzzer_tool.core.merkle_sites import MerkleBook

    f._merkle_sites = MerkleBook()


def _deactivate_merkle_sites(f: FuzzerLike) -> None:
    f._merkle_sites = None


REGISTRY.register(
    AnalyzerSpec(
        name="merkle_sites",
        category="format_recovery",
        activate=_activate_merkle_sites,
        deactivate=_deactivate_merkle_sites,
        available=lambda f: bool(getattr(f, "merkle_sites", False)),
    )
)


def _activate_grimoire(f: FuzzerLike) -> None:
    from fuzzer_tool.services.grimoire import GrimoireStage

    f._grimoire = GrimoireStage(f._grimoire_run, f.grimoire_max_execs, f.max_len)


def _deactivate_grimoire(f: FuzzerLike) -> None:
    f._grimoire = None


REGISTRY.register(
    AnalyzerSpec(
        name="grimoire",
        category="format_recovery",
        activate=_activate_grimoire,
        deactivate=_deactivate_grimoire,
        available=lambda f: bool(getattr(f, "grimoire", False)),
    )
)


def _activate_prng_state_learner(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_prng_state_learner import PRNGStateLearner

    f.prng_state_learner = PRNGStateLearner(f)


def _deactivate_prng_state_learner(f: FuzzerLike) -> None:
    f.prng_state_learner = None


REGISTRY.register(
    AnalyzerSpec(
        name="prng_state_learner",
        category="format_recovery",
        activate=_activate_prng_state_learner,
        deactivate=_deactivate_prng_state_learner,
        # Recovery is a GF(2) elimination that can fail to verify on
        # candidates that were never really a taus88-family stream (see
        # PRNGStateLearner docstring) -- same fail-open rationale as
        # checksum_learner above, and for the same reason: this must never
        # be what takes Fuzzer() down.
        swallow_errors=True,
    )
)


def _activate_csd(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_critical_slowing import CriticalSlowingDown

    f._csd = CriticalSlowingDown(window_size=50, rise_threshold=1.5, min_observations=20)


REGISTRY.register(
    AnalyzerSpec(
        name="csd",
        category="regime_detection",
        activate=_activate_csd,
    )
)


def _activate_coverage_homogeneity(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_critical_slowing import CoverageHomogeneityDetector

    num_cols = max(1, f.map_size // 8192)
    f._homogeneity = CoverageHomogeneityDetector(
        num_columns=num_cols,
        window_size=10,
        homogeneity_p_threshold=0.01,
    )
    f._homogeneity_col_cumulative = [0] * num_cols


REGISTRY.register(
    AnalyzerSpec(
        name="coverage_homogeneity",
        category="regime_detection",
        activate=_activate_coverage_homogeneity,
    )
)


def _activate_garch(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_garch import OnlineGarch11

    f._garch = OnlineGarch11()
    f._garch.load(f._state_store.get("garch") or {})


def _deactivate_garch(f: FuzzerLike) -> None:
    f._garch = None


REGISTRY.register(
    AnalyzerSpec(
        name="garch",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_use_garch", False)),
        activate=_activate_garch,
        deactivate=_deactivate_garch,
    )
)


def _activate_temperature_control(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_temperature_control import TemperatureController

    saved = f._state_store.get("temperature_control") or {}
    if saved:
        f._temp_controller = TemperatureController.from_dict(saved)
    else:
        f._temp_controller = TemperatureController(
            setpoint_fraction=getattr(f, "_temp_setpoint_fraction", 0.5),
            reference_rate=getattr(f, "_temp_reference_rate", None),
        )
    print(
        "[*] Temperature control: closed loop on discovery rate "
        f"(setpoint {f._temp_controller.setpoint_fraction:.0%} of reference, "
        f"period {f._temp_controller.period_execs:,} execs)"
    )


def _deactivate_temperature_control(f: FuzzerLike) -> None:
    f._temp_controller = None


REGISTRY.register(
    AnalyzerSpec(
        name="temperature_control",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_use_temp_control", False)),
        activate=_activate_temperature_control,
        deactivate=_deactivate_temperature_control,
    )
)


def _activate_continuum(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_navier_stokes import ContinuumField

    f._continuum = ContinuumField()
    f._continuum_adjacency = {}
    f._continuum_graph_tick = 0


def _deactivate_continuum(f: FuzzerLike) -> None:
    f._continuum = None
    f._continuum_adjacency = {}
    f._continuum_graph_tick = 0


REGISTRY.register(
    AnalyzerSpec(
        name="continuum",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_use_continuum", False)),
        activate=_activate_continuum,
        deactivate=_deactivate_continuum,
    )
)


def _activate_coverage_regime(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_coverage_regime import CoverageRegimeDetector

    # Composite: depends on csd / coverage_homogeneity / garch / continuum
    # having already run. Registration order guarantees that within one
    # wire_all() pass -- see the four specs directly above.
    f._regime = CoverageRegimeDetector(
        csd=f._csd,
        homogeneity=f._homogeneity,
        stall_threshold=f._stall_threshold,
        garch=f._garch,
        continuum=f._continuum,
    )


REGISTRY.register(
    AnalyzerSpec(
        name="coverage_regime",
        category="regime_detection",
        activate=_activate_coverage_regime,
    )
)


def _activate_kuramoto_sync(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_kuramoto_sync import KuramotoSyncMonitor

    f._kuramoto_sync = KuramotoSyncMonitor(window_size=50, rise_threshold=1.5, min_observations=20)


def _deactivate_kuramoto_sync(f: FuzzerLike) -> None:
    f._kuramoto_sync = None


# Soft-requires `op_kuramoto` (a scheduler, not itself analyzer-registry
# managed -- constructed inline in Fuzzer.__init__ before this registry's
# main-phase wire_all() call runs, same ordering `causal_sector` relies on
# for `_te` above). A sync monitor with no OpKuramotoScheduler to sample
# would just sit empty, same rationale as causal_sector's soft-require.
REGISTRY.register(
    AnalyzerSpec(
        name="kuramoto_sync",
        category="regime_detection",
        available=lambda f: getattr(f, "_op_kuramoto", None) is not None,
        activate=_activate_kuramoto_sync,
        deactivate=_deactivate_kuramoto_sync,
    )
)


def _activate_pll(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_pll import PLLMonitor

    f._pll = PLLMonitor()
    f._pll.load(f._state_store.get("pll"))
    f._pll_disc_idx = 0


def _deactivate_pll(f: FuzzerLike) -> None:
    f._pll = None


# Read-only PLL observation layer over exec-time and discovery-rate series
# (docs/handover/handover_pll_2026-09-22.md step 1). --pll only: the per-exec
# push is the one hot-path cost, so it stays off by default.
REGISTRY.register(
    AnalyzerSpec(
        name="pll",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_use_pll", False)),
        activate=_activate_pll,
        deactivate=_deactivate_pll,
    )
)


def _activate_recurrence(f: FuzzerLike) -> None:
    from fuzzer_tool.core.analyzers.analyzer_recurrence import RecurrenceMonitor

    f._recurrence = RecurrenceMonitor()


def _deactivate_recurrence(f: FuzzerLike) -> None:
    f._recurrence = None


# Limit-cycle detector over the (seed, path) exec stream. --recurrence only:
# one ring write per exec plus a 0.4 ms RQA every 256 execs.
REGISTRY.register(
    AnalyzerSpec(
        name="recurrence",
        category="regime_detection",
        available=lambda f: bool(getattr(f, "_use_recurrence", False)),
        activate=_activate_recurrence,
        deactivate=_deactivate_recurrence,
    )
)


def _activate_path_freq(f: FuzzerLike) -> None:
    from fuzzer_tool.core.count_min import CountMin, PathFreq

    saved = f._state_store.get("path_freq")
    f._path_freq = PathFreq.from_dict(saved) if saved else PathFreq(CountMin())


def _deactivate_path_freq(f: FuzzerLike) -> None:
    f._path_freq = None


# AFLFast n_fuzz as execs per path, in a fixed 512 KiB count-min sketch.
# --path-freq cms only: one buffered append per exec.
REGISTRY.register(
    AnalyzerSpec(
        name="path_freq",
        category="scheduling",
        available=lambda f: getattr(f, "_path_freq_mode", None) is PathCount.CMS,
        activate=_activate_path_freq,
        deactivate=_deactivate_path_freq,
    )
)


def _activate_nb_gate(f: FuzzerLike) -> None:
    from fuzzer_tool.core.nb_gate import CARDS, NBGate, OpIds

    saved = f._state_store.get("nb_gate")
    if saved:
        f._nb_gate = NBGate.from_dict(saved["gate"], f._rng)
        f._nb_ops = OpIds.from_names(saved["ops"])
    else:
        f._nb_gate = NBGate(CARDS, f._rng)
        f._nb_ops = OpIds()
    # Flags win over the saved thresholds; the counts carry over.
    f._nb_gate.retune(f._exec_gate_lift, f._exec_gate_eps)
    f._nb_feats = None
    # Ifs up: bind the gated re-roll once; off, _dedup_mutate stays the
    # plain class method and the exec loop pays nothing.
    f._dedup_raw = f._dedup_mutate
    f._dedup_mutate = f._gated_mutate


def _deactivate_nb_gate(f: FuzzerLike) -> None:
    f._nb_gate = None


# Naive Bayes pre-exec gate: re-rolls mutants unlikely to find coverage.
# --exec-gate nb only.
REGISTRY.register(
    AnalyzerSpec(
        name="nb_gate",
        category="scheduling",
        available=lambda f: getattr(f, "_exec_gate_mode", None) is GateMode.NB,
        activate=_activate_nb_gate,
        deactivate=_deactivate_nb_gate,
    )
)
