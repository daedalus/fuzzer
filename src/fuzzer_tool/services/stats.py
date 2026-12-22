"""Statistics, reporting, and coverage logging.

Extracted from Fuzzer class (~lines 3101-3613, 3435-3508). Contains:
- _print_run_summary() — session-level summary at exit
- _dump_stats() — JSON stats file writer
- _dump_coverage_report() — coverage report writer
- _append_coverage_log() — CSV coverage log appender
- _format_elapsed() — human-readable elapsed time
- print_stats() — live stats line
- _record_discovery_snapshot() — edge discovery recording
- _run_calibration() — bootstrap coverage before main loop
- discovery_rate() — edges per 1k execs
- _run_crash_replays() — crash reproducibility checking
- _update_te_causal_map() — transfer entropy updates
- _get_te_weighted_position() — TE-based mutation position
- _get_phase_weighted_position() — TE map extrapolated across record phase
- _get_current_edge_bitmap() — read current coverage bitmap
"""

import contextlib
import json
import logging
import math
import os
import time

import numpy as np

from fuzzer_tool.adapters import libc_mem
from fuzzer_tool.core.analyzers.analyzer_elo import (
    Arena,
    seed_strategy_display_name,
    strategy_arena,
    strategy_display_name,
)
from fuzzer_tool.core.circular_stats import PhaseConcentration
from fuzzer_tool.core.clock import clock_of
from fuzzer_tool.core.cost_ledger import effective_fuzz_count
from fuzzer_tool.core.edge_clusters import fit_tracker
from fuzzer_tool.core.edge_density import BITS_PER_BYTE, edges_per_bit
from fuzzer_tool.core.edge_stats import CurveShape
from fuzzer_tool.core.exec_timer import ExecTimer
from fuzzer_tool.core.kalman import RobustKF
from fuzzer_tool.core.lineage import LineageTree
from fuzzer_tool.core.novelty_hist import BUCKET_LABELS
from fuzzer_tool.core.pool_drift import PoolDrift
from fuzzer_tool.core.rand_pool import RandPool, get_default_rand_pool
from fuzzer_tool.core.scheduler_substrate import EdgeCanonicalizer
from fuzzer_tool.core.shim_health import cmplog_loss
from fuzzer_tool.core.zipf import TailLaw
from fuzzer_tool.services.stats_reporter import (
    discovery_rate as _discovery_rate,
)
from fuzzer_tool.services.stats_reporter import (
    format_elapsed as _format_elapsed_fn,
)
from fuzzer_tool.services.stats_reporter import (
    record_discovery_snapshot as _record_discovery_snapshot_fn,
)
from fuzzer_tool.services.stats_reporter import repro_rate
from fuzzer_tool.services.stats_reporter import (
    run_crash_replays as _run_crash_replays_fn,
)
from fuzzer_tool.services.te_position import (
    draw_phase_position,
    edge_sets_to_flow,
    get_te_weighted_position,
    phase_lock,
    update_te_causal_map,
)

log = logging.getLogger(__name__)

# New-edge counts the summary forecasts an ETA for (coupon-collector tail).
ETA_TARGETS = (1, 10)


def _arena_leaders(ranking: list) -> str:
    """``top_op=..(r) top_seed=..(r)[ top_pos=..(r)][ top_tgt=..(r)]`` from a strategy ranking."""
    op_ranking = [p for p in ranking if strategy_arena(p[0]) is Arena.OPERATOR]
    seed_ranking = [p for p in ranking if strategy_arena(p[0]) is Arena.SEED]
    pos_ranking = [p for p in ranking if strategy_arena(p[0]) is Arena.POSITION]
    tgt_ranking = [p for p in ranking if strategy_arena(p[0]) is Arena.TARGET]
    top_op = strategy_display_name(op_ranking[0][0]) if op_ranking else "?"
    top_op_rating = op_ranking[0][1] if op_ranking else 0
    top_seed = seed_ranking[0][0] if seed_ranking else "?"
    top_seed_rating = seed_ranking[0][1] if seed_ranking else 0
    out = f"top_op={top_op}({top_op_rating:.0f}) top_seed={top_seed}({top_seed_rating:.0f})"
    if pos_ranking:
        out += f" top_pos={pos_ranking[0][0]}({pos_ranking[0][1]:.0f})"
    if tgt_ranking:
        out += f" top_tgt={tgt_ranking[0][0]}({tgt_ranking[0][1]:.0f})"
    return out


def _elo_status_str(f) -> str:
    """Compact live-stats field for the Elo meta-scheduler; empty when off.

    Strategy names carry the op_/seed_ prefix of their core/schedulers/
    module (core.analyzers.analyzer_elo.strategy_display_name).
    """
    elo_str = ""
    if getattr(f, "_use_elo", False) and getattr(f, "_elo", None):
        try:
            elo = f._elo
            # Display names only: the Elo keys stay bare (op) / seed_ (seed).
            meta_key = getattr(f, "_meta_strategy", None)
            meta = strategy_display_name(meta_key) if meta_key else "—"
            seed_key = getattr(f, "_seed_strategy", None)
            seed = seed_strategy_display_name(seed_key) if seed_key else "?"
            # op-mutator and seed schedulers are separate Elo arenas
            # (disjoint keyspaces, never matched against each other —
            # see Fuzzer._record_operator_strategy_matches vs.
            # _record_seed_strategy_matches vs. PositionArena.settle), so "top" must report one
            # leader per arena rather than a single mixed ranking that
            # would silently hide which arena it came from.
            ranking = elo.get_strategy_ranking()
            elo_str = f" | elo: meta={meta} seed={seed} " + _arena_leaders(ranking)
        except (AttributeError, TypeError):
            pass
    return elo_str


def _recurrence_str(f) -> str:
    """Limit-cycle verdict (--recurrence).

    Example: `` | rqa: trapped p=7 det=0.99`` -- the exec stream repeats
    every 7 execs without finds.
    """
    from fuzzer_tool.core.analyzers.analyzer_recurrence import RecurrenceMonitor

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    rec = getattr(f, "_recurrence", None)
    if not isinstance(rec, RecurrenceMonitor):
        return ""

    r = rec.reading()
    if r is None:
        return f" | rqa: {rec.verdict.value}"
    return f" | rqa: {rec.verdict.value} p={r.period} det={r.det:.2f}"


def _one_fifth_str(f) -> str:
    """Mutation-count multiplier and lifetime hit rate (--one-fifth).

    Example: `` | 1/5: x0.42 hit=3.1%`` -- rounds find coverage below
    target, so each stacks 0.42 x -M operators.
    """
    from fuzzer_tool.core.one_fifth import OneFifthRule

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    rule = getattr(f, "_one_fifth", None)
    if not isinstance(rule, OneFifthRule):
        return ""

    s = rule.stats()
    rate = s["one_fifth_hits"] / max(1, s["one_fifth_rounds"])
    return f" | 1/5: x{s['one_fifth_scale']:.2f} hit={rate:.1%}"


def _pll_str(f) -> str:
    """Feed new discovery deltas, flush the PLL monitor, format lock state.

    Example: `` | pll: t:20.1L d:-`` -- exec-time period 20.1 locked,
    discovery series not yet bootstrapped.
    """
    from fuzzer_tool.core.analyzers.analyzer_pll import PLLMonitor, Series, Stall

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    pll = getattr(f, "_pll", None)
    if not isinstance(pll, PLLMonitor):
        return ""

    # Discovery deltas since the last tick; snapshot 0 has no predecessor.
    edges = f._discovery_edges
    n = len(edges)
    for i in range(max(f._pll_disc_idx, 1), n):
        pll.push(Series.DISCOVERY, float(edges[i] - edges[i - 1]))
    f._pll_disc_idx = n

    stall = Stall.YES if f._stall_recovery_active else Stall.NO
    pll.flush(f.exec_count, stall)

    parts = []
    for series, tag in ((Series.EXEC_TIME, "t"), (Series.DISCOVERY, "d")):
        st = pll.state(series)
        parts.append(
            f"{tag}:-" if st is None else f"{tag}:{st.period:.1f}{'L' if st.locked else 'u'}"
        )
    return " | pll: " + " ".join(parts)


def _frontier_str(f) -> str:
    """Compact live-stats field for the frontier oracle; empty when off."""
    oracle = getattr(f, "_frontier_oracle", None)
    if oracle is None:
        return ""
    st = oracle.stats()
    return (
        f" | frontier: open={st['frontier']} closed={st['closed']} "
        f"seeds={st['seeds']} queue={st['pending']}"
    )


def _strata_str(f) -> str:
    """Compact live-stats field for the strata arms; empty when off."""
    from fuzzer_tool.core.edge_ledger import EdgeLedger
    from fuzzer_tool.core.schedulers.seed_strata import StrataSeedScheduler

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    led = getattr(f, "_edge_ledger", None)
    if not isinstance(led, EdgeLedger):
        return ""
    out = f" | strata: front={len(led.frontier())}"
    arm = getattr(f, "_seed_strata", None)
    if isinstance(arm, StrataSeedScheduler):
        st = arm.stats()
        out += f" hit={st['hits']}/{st['picks']}"
    return out


def _kruskal_str(f) -> str:
    """Compact live-stats field for the Kruskal-count arm; empty when off."""
    from fuzzer_tool.core.schedulers.seed_kruskal_count import KruskalCountSeedStrategy

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    kc = getattr(f, "_kruskal_count", None)
    if not isinstance(kc, KruskalCountSeedStrategy):
        return ""
    st = kc.stats()
    return f" | kruskal: scored={st['scored']} gen={st['generated']}"


def _entropy_seed_str(f) -> str:
    """Compact live-stats field for the byte-entropy seed arms; empty when off."""
    from fuzzer_tool.core.schedulers.seed_content_novelty import ContentNoveltySeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropic import EntropicSeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropy_deviation import EntropyDeviationSeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropy_gradient import EntropyGradientSeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropy_kl import EntropyKLSeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropy_loo import EntropyLOOSeedStrategy
    from fuzzer_tool.core.schedulers.seed_entropy_zscore import EntropyZScoreSeedStrategy
    from fuzzer_tool.core.schedulers.seed_good_turing import GoodTuringSeedStrategy

    # isinstance, not None-check: report/stats consumers pass MagicMock fuzzers.
    out = ""
    kl = getattr(f, "_entropy_kl", None)
    if isinstance(kl, EntropyKLSeedStrategy):
        out += f" | ent-kl: mean={kl.stats()['mean_kl']:.2f}"

    z = getattr(f, "_entropy_zscore", None)
    if isinstance(z, EntropyZScoreSeedStrategy):
        st = z.stats()
        out += f" | ent-z: mu={st['mean_entropy']:.1f} sd={st['stddev_entropy']:.1f}"

    dev = getattr(f, "_entropy_deviation", None)
    if isinstance(dev, EntropyDeviationSeedStrategy):
        out += f" | ent-dev: mu={dev.stats()['mean_entropy']:.1f}"

    grad = getattr(f, "_entropy_gradient", None)
    if isinstance(grad, EntropyGradientSeedStrategy):
        out += f" | ent-grad: mean={grad.stats()['mean_credit']:.3f}"

    loo = getattr(f, "_entropy_loo", None)
    if isinstance(loo, EntropyLOOSeedStrategy):
        out += f" | ent-loo: mean={loo.stats()['mean_loo']:.3f}"

    ent = getattr(f, "_entropic_seed", None)
    if isinstance(ent, EntropicSeedStrategy):
        st = ent.stats()
        out += f" | entropic: rare={st['rare']} picks={st['selected']}"

    gt = getattr(f, "_good_turing_seed", None)
    if isinstance(gt, GoodTuringSeedStrategy):
        st = gt.stats()
        label = "rate" if st["estimator"] == "gtoul" else "m0"
        out += f" | good-turing: {label}={st['residual_risk']:.3f} q1={st['q1']} picks={st['selected']}"

    cn = getattr(f, "_content_novelty", None)
    if isinstance(cn, ContentNoveltySeedStrategy):
        st = cn.stats()
        fit = f"n={st['seeds']} k={st['components']}" if st["fitted"] else "unfitted"
        out += f" | content-nov: {fit} picks={st['selected']}"
    return out


def _scheduler_stats(f, stats: dict) -> None:
    """Bandit / CEM / replicator / Shapley / MI entries for dump_stats()."""
    if f.mc and f.mc_bandit:
        stats["bandit_stats"] = {
            k: {"successes": v[0], "failures": v[1]} for k, v in f.mc.bandit_stats().items()
        }
    if f.mc and f.mc_cem:
        stats["cem_elite_size"] = len(f.mc.elite_set)
        stats["cem_fitted"] = f.mc.cem_fitted
    if f._use_replicator and f._replicator:
        stats["replicator"] = {
            "distribution": f._replicator.population_distribution(),
            "converged": f._replicator.is_converged(),
            "dominant": f._replicator.dominant_operator(),
        }
    if f._use_shapley and f._shapley:
        sv = f._shapley.shapley_values()
        stats["shapley"] = {k: round(v, 4) for k, v in sv.items()}
    if f._use_mi and f._mi:
        stats["mi"] = {
            "observations": f._mi.total_observations,
            "top_positions": [
                {"pos": p, "mi_bits": round(v, 4)}
                for p, v in f._mi.top_positions(k=5, input_length=f.max_len)
            ],
        }


# Strict JSON has no Infinity: dump_stats writes D = inf (disjoint supports) as this.
_INF_JSON = "inf"

# Rényi order of the dump-to-dump drift: finite unless supports are disjoint.
_DRIFT_ALPHA = 0.5


def _renyi_drift(f, edge_hits: dict) -> float | str | None:
    """D_1/2(hits now || hits at the previous dump), bits; None on the first.

    Swaps in the new snapshot (one dict, replaced per dump: bounded).
    """
    from fuzzer_tool.core.renyi import renyi_divergence

    prev, f._renyi_prev_hits = f._renyi_prev_hits, edge_hits
    if not prev:
        return None

    drift = renyi_divergence(edge_hits, prev, _DRIFT_ALPHA)
    return _INF_JSON if math.isinf(drift) else round(drift, 4)


def _renyi_stats(f, stats: dict) -> None:
    """Rényi coverage-spectrum entry for dump_stats() (--renyi-weight)."""
    if f._use_renyi_weight:
        edge_hits = (
            dict(f._edge_tracker._global_edge_hits)
            if hasattr(f._edge_tracker, "_global_edge_hits")
            else {}
        )
        if edge_hits:
            from fuzzer_tool.core.renyi import CoverageSpectrumAnalyzer, RenyiEntropy

            renyi = RenyiEntropy()
            spectrum = CoverageSpectrumAnalyzer()
            analysis = spectrum.analyze(edge_hits)
            stats["renyi"] = {
                "uniformity": round(renyi.coverage_uniformity(list(edge_hits.values())), 4),
                "min_entropy": round(renyi.min_entropy(list(edge_hits.values())), 4),
                "dominance_ratio": round(analysis["dominance_ratio"], 4),
                "hot_edge_fraction": round(analysis["hot_edge_fraction"], 4),
                "spectrum": {
                    k: round(v, 4)
                    for k, v in renyi.entropy_spectrum(list(edge_hits.values())).items()
                },
            }
            drift = _renyi_drift(f, edge_hits)
            if drift is not None:
                stats["renyi"]["drift_half"] = drift


def _zipf_stats(f, stats: dict) -> None:
    """Zipf tail and Heaps fit entry for dump_stats()."""
    fit = f._edge_tracker.zipf_estimate()
    if fit.law is TailLaw.INSUFFICIENT:
        return

    entry = {
        "law": fit.law.value,
        "alpha": round(fit.alpha, 4),
        "xmin": fit.xmin,
        "tail_frac": round(fit.tail_frac, 4),
        "ks": round(fit.ks, 4),
        "vuong": round(fit.vuong, 2),
    }
    # s = 1/(alpha - 1) is only an exponent when the tail is a power law.
    if fit.law is TailLaw.POWER_LAW:
        entry["s"] = round(fit.s, 4)
    heaps = f._edge_tracker.heaps_estimate()
    if heaps is not None:
        entry["heaps_beta"] = round(heaps.beta, 4)
        entry["heaps_r2"] = round(heaps.r2, 4)
    stats["zipf"] = entry


def _differential_stats(f, stats: dict) -> None:
    """Differential KL drift entry for dump_stats()."""
    # Nothing outside differential.py read drift_detected, last_kl_* or
    # get_report(), so even a correct KL had no consumer. Surface it.
    diff_tracker = getattr(f, "_diff_tracker", None)
    if diff_tracker is not None:
        report = diff_tracker.get_report()
        stats["differential"] = {
            "target": f._diff_target,
            "inputs_compared": report["total_inputs"],
            "divergences": getattr(f, "_diff_divergences", 0),
            "drift_detected": report["drift_detected"],
            "kl_returncode": round(report["kl_returncode"], 4),
            "kl_signature": round(report["kl_signature"], 4),
            "returncode_dist_a": report["returncode_dist_a"],
            "returncode_dist_b": report["returncode_dist_b"],
        }
        if report["drift_detected"]:
            stats["differential"]["drift_description"] = report["drift_description"]


def _format_count(n: int) -> str:
    """Abbreviate a count for the single-line live stats display.

    Comparison counters reach the billions on a target that memcmps in a
    loop, and the stats line has no room for the digits.
    """
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}k"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n / 1_000_000_000:.1f}G"


# A seed that has consumed this many average-cost executions without finding an
# edge is reported as stale. Carried over verbatim from the `fuzz_count >= 50`
# criterion this replaced so the two agree on a target with uniform execution
# cost; the number itself was never calibrated and is not calibrated here.
STALE_SEED_EXEC_EQUIVALENTS = 50


def _maxrss_kb() -> int:
    """Kernel peak RSS of this process, KB."""
    return libc_mem.peak_rss_kb()


def _fmt_kb(kb: int) -> str:
    """``424MB``, or ``300KB`` below one MB."""
    return f"{kb // 1024}MB" if kb >= 1024 else f"{kb}KB"


def _fmt_ms(ms: float | None) -> str:
    """``0.50ms``, or ``-`` for an empty window."""
    return "-" if ms is None else f"{ms:.2f}ms"


class StatsReporter:
    """Manages statistics collection and reporting.

    Holds a reference to the Fuzzer instance for accessing shared state.
    """

    def __init__(self, fuzzer, rng: RandPool | None = None):
        self.f = fuzzer
        self._rng = rng if rng is not None else get_default_rand_pool()
        # Memo for the record phase lock: the causal map changes on the TE
        # observation cadence, the position is drawn every mutation.
        self._phase_lock_key: tuple[int, int | None] | None = None
        self._phase_lock: PhaseConcentration | None = None

    def record_discovery_snapshot(self):
        f = self.f
        _record_discovery_snapshot_fn(
            f.exec_count,
            f.shm_cov,
            f.ptrace_cov,
            (f._discovery_execs, f._discovery_edges, f._discovery_timestamps),
        )

    def run_calibration(self, max_execs: int = 1000) -> None:
        from fuzzer_tool.core.mutations import byte_insert

        f = self.f
        print(f"[*] Calibration: running {max_execs} execs to bootstrap coverage stats...")
        if not f.corpus:
            print("[*] Calibration: no seeds found, skipping")
            return

        exec_count = 0
        report_interval = max(100, max_execs // 10)
        seeds = list(f.corpus)

        for seed in seeds:
            if exec_count >= max_execs:
                break
            f._runner.run_target(seed)
            f.exec_count += 1
            exec_count += 1
            edge_set = self.get_current_edge_set()
            if edge_set:
                f._edge_tracker.record_edges(f._seed_key(seed), edge_set)

        while exec_count < max_execs:
            seed = self._rng.choice(seeds)
            if self._rng.randint(0, 1) == 0:
                mutated = bytearray(seed)
                if mutated:
                    mutated[self._rng.randint(0, len(mutated) - 1)] ^= 1 << self._rng.randint(0, 7)
                mutated = bytes(mutated)
            else:
                mutated = byte_insert(seed, rng=self._rng)
            f._runner.run_target(mutated)
            f.exec_count += 1
            exec_count += 1
            edge_set = self.get_current_edge_set()
            if edge_set:
                f._edge_tracker.record_edges(f._seed_key(mutated), edge_set)
            if exec_count % report_interval == 0:
                edges = len(f._edge_tracker._global_edge_hits)
                print(
                    f"\r[*] Calibration: {exec_count}/{max_execs} execs, {edges} edges discovered",
                    end="",
                    flush=True,
                )

        self.record_discovery_snapshot()
        edges = len(f._edge_tracker._global_edge_hits)
        gt = f._edge_tracker.good_turing_estimate()
        dr = self.discovery_rate()
        print(
            f"\r[*] Calibration done: {exec_count} execs, {edges} edges discovered, "
            f"GT confidence={gt['confidence']}, discovery_rate={dr:.1f}/1k execs   "
        )

        if f.corpus and not f._frameshift.relations:
            seed0 = f.corpus[0]

            def _exec_fn(data: bytes) -> int:
                f._runner.run_target(data)
                return len(self.get_current_edge_set())

            n_rels = f._frameshift.discover_relations(
                seed0, _exec_fn, max_relations=8, max_execs=200
            )
            if n_rels > 0:
                print(f"[*] FrameShift: discovered {n_rels} length-field relations")

        from fuzzer_tool.core.analyzers.analyzer_crash_eta import estimate_execs_to_first_crash

        eta = estimate_execs_to_first_crash(f._profile, gt, dr, exec_count, f._crash_mi)
        print(
            f"[*] ETA to first crash: ~{eta.edges_to_crash:,} risky edges, "
            f"~{eta.point_est:,} execs "
            f"(range: {eta.low:,} - {eta.high:,}, confidence: {eta.confidence})"
        )

    def discovery_rate(self) -> float:
        return _discovery_rate(
            (self.f._discovery_execs, self.f._discovery_edges, self.f._discovery_timestamps)
        )

    def run_crash_replays(self, budget_ms: float = 200):
        f = self.f
        _run_crash_replays_fn(
            f.crashes_dir,
            f.target,
            f.timeout,
            f._crash_replays,
            f.replay_n,
            f._seed_key,
            budget_ms,
            getattr(f, "_crash_files", None),
            run_fn=f._runner.run_target,
        )

    def _print_temperature_control(self, f) -> None:
        """State of the closed temperature loop, when it is running.

        ``disturbance`` is the ESO's lumped estimate of everything moving
        the discovery rate that is not the knob. Reading it next to the raw
        rate is the point: if the compensated rate tracks the setpoint while
        the raw rate does not, the loop is working as intended and the
        campaign is fighting the target, not the controller.

        ``saturated`` matters more than it looks. A correction pinned at a
        rail for most of a campaign means the knob has no authority over the
        process variable, which is the kill criterion for this whole loop
        rather than a tuning problem.
        """
        ctl = getattr(f, "_temp_controller", None)
        if ctl is None:
            return
        st = ctl.stats()

        def _fmt(v, spec=".5f"):
            return "n/a" if v is None else format(v, spec)

        print(f"  Temp control:      {st['ticks']} ticks", end="")
        if not st["active"]:
            print(" (warming up, no correction applied)")
            return
        print(f", correction {st['correction']:+.3f}{' [SATURATED]' if st['saturated'] else ''}")
        print(
            f"  Temp rate:         raw {_fmt(st['rate'])} edges/exec, "
            f"compensated {_fmt(st['compensated'])}, "
            f"disturbance {_fmt(st['disturbance'])}"
        )
        print(
            f"  Temp setpoint:     {_fmt(st['setpoint'])} "
            f"({ctl.setpoint_fraction:.0%} of {_fmt(st['reference'])}), "
            f"integral {st['integral']:+.3f}"
        )

    def _print_stall_relay(self, f) -> None:
        """Relay period and amplitude for the stall recovery mechanism.

        Stall recovery is a relay -- bang-bang between normal and random
        mode -- and this is the measurement a relay auto-tuning experiment
        exists to take. The campaign already runs the experiment; printing
        it is the whole cost of having the data.

        ``Amplitude`` is the one number that settles whether
        ``--stall-release-edges`` should move: it is the ratio of edges per
        exec while engaged to edges per exec while released. Above 1.0,
        recovery is the more productive mode and holding it longer is
        defensible; below 1.0, the relay should release sooner, not later.
        Fields with no data print as n/a rather than 0.0 -- never-measured
        and measured-zero are different answers, the same convention the
        Mutation Effectiveness table uses for RateA.
        """
        st = f._stall_relay_stats()

        def _fmt(v, spec=".3f"):
            return "n/a" if v is None else format(v, spec)

        print(f"  Relay dwell:       {st['release_edges']} edge(s) to release")
        if st["period_mean"] is not None:
            print(
                f"  Relay period:      {st['period_mean']:,.0f} execs mean "
                f"(min {st['period_min']:,}, max {st['period_max']:,}, "
                f"n={st['cycles']})"
            )
        else:
            print(f"  Relay period:      n/a (n={st['cycles']} complete cycles)")
        print(
            f"  Relay rates:       engaged {_fmt(st['rate_active'], '.5f')} "
            f"edges/exec ({st['edges_active']:,} edges), "
            f"released {_fmt(st['rate_idle'], '.5f')} ({st['edges_idle']:,})"
        )
        amp = st["amplitude"]
        if amp is None:
            print("  Relay amplitude:   n/a")
        else:
            verdict = "recovery more productive" if amp > 1.0 else "recovery less productive"
            print(f"  Relay amplitude:   {amp:.3f}x ({verdict})")

    def _print_summary_coverage(self, f) -> None:
        """Print coverage-related summary lines."""
        shm_edges = f.shm_cov._peak_cumulative_edges if f.shm_cov else 0
        et_edges = f._edge_tracker.get_cumulative_edge_count()
        edges = shm_edges if shm_edges else et_edges
        if f.ptrace_cov:
            edges = f.ptrace_cov.cumulative_edges
        density = f._edge_tracker.bitmap_density() * 100
        collision_risk = f._edge_tracker.birthday_collision_risk() * 100
        if shm_edges and et_edges and shm_edges != et_edges:
            print(f"  Edges discovered:  {shm_edges} (SHM unique positions)")
            print(f"  ET positions:      {et_edges} (includes stale positions after resize)")
        else:
            print(f"  Edges discovered:  {edges}")

        # Coverage per bit of corpus input: size-normalized corpus yield.
        nbytes = sum(map(len, f.corpus))
        print(
            f"  Edges per bit:     {edges_per_bit(edges, nbytes):.4f} "
            f"({nbytes * BITS_PER_BYTE:,} corpus bits)"
        )
        trend = f._edge_tracker.density_trend()
        if trend is not None:
            print(
                f"  Edges/bit trend:   {trend.first:.4f} -> {trend.last:.4f} "
                f"(edges {trend.edge_growth:+.0%}): {trend.verdict.value}"
            )
        print(f"  Load factor:       {density:.2f}%")
        print(f"  Collision risk:    {collision_risk:.2f}% (zero for sparse entries)")
        rec = f._edge_tracker.recommended_map_size()
        if rec:
            print(f"  Recommended map:   {rec:,} entries (current: {f.map_size:,})")

        gt = f._edge_tracker.good_turing_estimate()
        if gt["n"] > 0:
            print(f"  Est. remaining:    {gt['estimated_undiscovered']} edges")
            print(
                f"  Total richness:    {gt.get('ci_low', 0):.0f} - "
                f"{gt.get('ci_high', 0):.0f} (95% CI, Chao2)"
            )
            print(f"  Saturation:        {gt['saturation']:.1%} ({gt['confidence']} confidence)")
            print(f"  P(new code next):  {gt.get('discovery_probability', 0.0):.2%}")

        growth = f._edge_tracker.coverage_growth_model()
        if growth["confidence"] > 0.1:
            print(f"  Growth rate:       {growth['current_rate']:.4f} edges/exec")
            print(f"  Projected total:   {growth['projected_total']} edges")
            if growth["time_to_plateau"] > 0:
                print(f"  Plateau in:        ~{growth['time_to_plateau']:,} execs")

        # Bayesian coverage model (richer output when available)
        bayes = f._edge_tracker.bayesian_coverage_growth_model()
        if "p_stalled" in bayes and bayes["p_stalled"] is not None:
            print(
                f"  Bayesian — P(stalled): {bayes['p_stalled']:.1%} "
                f"P(growth): {1 - bayes['p_stalled']:.1%}"
                f" {'[STALLED]' if bayes['p_stalled'] > 0.5 else ''}"
            )
        self._print_summary_zipf(f)
        self._print_summary_eta(f)
        self._print_summary_edge_stats(f)
        self._print_summary_confirm(f)

    def _print_summary_zipf(self, f) -> None:
        """Print the Zipf tail and Heaps growth lines."""
        fit = f._edge_tracker.zipf_estimate()
        if fit.law is TailLaw.POWER_LAW:
            print(f"  Zipf tail:         s={fit.s:.2f} (alpha={fit.alpha:.2f}, {fit.law.value})")
        elif fit.law is TailLaw.NOT_POWER_LAW:
            print(f"  Zipf tail:         {fit.law.value} (alpha={fit.alpha:.2f}, KS={fit.ks:.3f})")

        heaps = f._edge_tracker.heaps_estimate()
        if heaps is not None:
            print(
                f"  Heaps:             beta={heaps.beta:.2f}, 2x execs -> +{heaps.doubling_gain:.1%} edges"
            )

    def _print_summary_eta(self, f) -> None:
        """Coupon-collector ETA: execs until the next k new edges (Good-Turing arm only)."""
        from fuzzer_tool.core.schedulers.seed_good_turing import GoodTuringSeedStrategy

        gt = getattr(f, "_good_turing_seed", None)
        if not isinstance(gt, GoodTuringSeedStrategy):
            return

        for k in ETA_TARGETS:
            noun = "edge" if k == 1 else "edges"
            eta = gt.execs_to_edges(k)
            when = f"~{eta:,.0f} execs" if eta is not None else f"> {gt.eta_window():,.0f} execs"
            print(f"  Next {k} new {noun}: {when}")

    def _print_summary_edge_stats(self, f) -> None:
        """Hit concentration, plateau, rarefied half corpus, seed resample."""
        et = f._edge_tracker
        prof = et.hit_profile()
        if prof is None:
            return
        share = " / ".join(f"top{k} {v:.0%}" for k, v in prof.top_share.items())
        print(f"  Hit share:         {share} (median {prof.quantiles[50]:.0f} hits)")

        # A faster tail is a breakthrough, not worth a line.
        pl = et.coverage_plateau()
        if pl is not None and pl.shape is not CurveShape.SPEEDUP:
            label = f"{pl.shape.value}:"
            print(
                f"  {label:<19}from exec {pl.exec_at:,}: {pl.head_rate:.2f} -> "
                f"{pl.tail_rate:.2f} edges/kexec (+{pl.tail_edges} since)"
            )

        # Half the seeds already holding ~all edges means the corpus is saturated.
        m = len(et.seed_edges)
        full = et.rarefied_edges(m)
        if m >= 2 and full > 0:
            half = et.rarefied_edges(m // 2)
            print(
                f"  Half corpus:       {half / full:.0%} of edges ({m // 2} of {m} seeds, rarefied)"
            )

        ci = et.seed_robustness(f._rng)
        if ci is not None:
            print(
                f"  Seed resample:     {ci[0] * 100:.0f}-{ci[1]:.0%} of edges survive (95% CI, bootstrap)"
            )

    def _print_summary_gravity(self, f) -> None:
        """Fitted gravity exponents: γ ≈ 0 means distance carries no signal."""
        gravity = getattr(f, "_gravity", None)
        if gravity is None:
            return
        st = gravity.summary()
        print(
            f"  Gravity splice:    alpha={st['alpha']:.2f} beta={st['beta']:.2f} "
            f"gamma={st['gamma']:.2f} ({st['observations']} obs, {st['positives']} hits, "
            f"{st['refits']} refits)"
        )

    def _print_summary_novelty(self, f) -> None:
        """New edges per admitted seed, e.g. ``1:48 (48%)``; mostly ``1`` = single-feature finds."""
        hist = getattr(f, "_novelty_hist", None)
        if hist is None or hist.total() == 0:
            return
        parts = [
            f"{label}:{c} ({share:.0%})"
            for label, c, share in zip(BUCKET_LABELS, hist.counts(), hist.shares(), strict=True)
        ]
        print(f"  New edges/seed:    {' '.join(parts)}")

    def _print_summary_crash_cov(self, f) -> None:
        """Crashes that hit edges no earlier crash hit; sig-dup ones hint at merged bugs."""
        cov = getattr(f, "_crash_cov", None)
        if cov is None:
            return
        st = cov.summary()
        if st["crashes"] == 0:
            return
        print(
            f"  Crash coverage:    {st['crashes']} crashes, {st['cov_new']} hit new crash "
            f"edges ({st['sig_dup_cov_new']} sig-dup), {st['edges']} edges"
        )

    def _print_summary_confirm(self, f) -> None:
        """Say what --confirm-novelty did: reruns paid, successes it withdrew."""
        if not getattr(f, "_confirm_novelty", False):
            return
        st = f._confirm_stats
        print(
            f"  Novelty confirm:   {st['reruns']} reruns, {st['withdrawn']} successes "
            f"withdrawn, {st['phantom_ids']} phantom ids rejected"
        )
        if getattr(f, "_priming_check", False):
            print(f"  Priming check:     {f._primed_ids} primed ids rejected")
        if getattr(f, "_cov_retry", 0):
            print(
                f"  Cov retry (N={f._cov_retry}): {len(f._flaky_ids)} flaky ids "
                f"in {f._flaky_events} events"
            )

    def _print_lineage_shape(self, f) -> None:
        """Print the lineage topology fingerprint (corridor-heavy = newest-like).

        Uses the live tree under --lineage, else a throwaway one rebuilt from
        ``seed_meta`` parent pointers, so any run has a fingerprint. Silent
        when no seed has a parent: every node a root says nothing.
        """
        tree = getattr(f, "_lineage", None)
        if tree is None:
            seed_key = getattr(f, "_seed_key", None)
            if seed_key is None:
                return
            tree = LineageTree()
            tree.rebuild_from_meta(f.seed_meta, seed_key)

        if len(tree.roots()) >= len(tree):
            return

        shape = tree.shape()
        print(
            f"  Lineage shape:     leaf {shape.leaf_frac:.2f}, corridor "
            f"{shape.corridor_frac:.2f}, max depth {shape.max_depth}, "
            f"mean chain {shape.mean_chain:.1f}"
        )

    def _print_summary_seeds(self, f) -> None:
        """Print seed-related summary lines."""
        if not f.seed_meta:
            return
        depths = [m.get("lineage_depth", 0) for m in f.seed_meta.values()]
        if depths:
            print(f"  Max lineage depth: {max(depths)}")
            print(f"  Avg lineage depth: {sum(depths) / len(depths):.1f}")
        self._print_lineage_shape(f)

        edges_per_seed = [m.get("coverage_edges", 0) for m in f.seed_meta.values()]
        productive = sum(1 for e in edges_per_seed if e > 0)
        # Futility is a question about budget spent, not about how many times a
        # seed happened to be picked. `fuzz_count >= 50` declared a 200 ms seed
        # and a 0.2 ms seed equally exhausted; measured against png_read, the
        # seeds it flagged had burned between 6.9 ms and 116.9 ms of target
        # time for the same verdict. effective_fuzz_count converts the cost
        # ledger back into executions at the corpus mean rate, so the 50 keeps
        # its meaning and the criterion collapses to the old one exactly when
        # per-execution cost does not vary (see core/cost_ledger.py).
        mean_exec = f.mean_exec_time()
        stale = sum(
            1
            for m in f.seed_meta.values()
            if effective_fuzz_count(m, mean_exec) >= STALE_SEED_EXEC_EQUIVALENTS
            and m.get("coverage_edges", 0) == 0
        )
        total_seeds = len(f.seed_meta)
        print(f"  Productive seeds:  {productive}/{total_seeds} discovered edges")
        print(
            f"  Stale seeds:       {stale}/{total_seeds} "
            f"({STALE_SEED_EXEC_EQUIVALENTS}+ avg-cost execs, 0 edges)"
        )

        self._print_summary_classification(f)

    def _print_summary_classification(self, f) -> None:
        """Print seed classification and redundancy."""
        classifications = f._edge_tracker.classify_seeds()
        keystone = sum(1 for c in classifications.values() if c["classification"] == "keystone")
        parasitic = sum(1 for c in classifications.values() if c["classification"] == "parasitic")
        if keystone > 0 or parasitic > 0:
            print(f"  Keystone seeds:    {keystone} (cover unique edges)")
            print(f"  Parasitic seeds:   {parasitic} (fully subsumed)")
        redundant = f._edge_tracker.find_redundant_seeds()
        if redundant:
            print(f"  Dominated seeds:   {len(redundant)} (removable)")

    #: Nonzero (seed, edge) cells above which the class scan is skipped. The
    #: fingerprint refit is linear in them: ~75 ms at this bound, what the old
    #: dense scan cost at its 2e6-cell bound.
    EDGE_CLASS_NNZ_BUDGET = 500_000

    def _print_summary_edge_classes(self, f) -> None:
        """Report edges no input has told apart.

        Two edges with an identical count profile carry the same information
        in this corpus. Measured on fuzzgoat: 120 of 412 edges are exact
        copies of another, 79 of them context tags of one base edge that
        never once differed, largest class 45. That multiplicity distorts
        every rarity and novelty weight, which is why it is worth seeing --
        but the weights are deliberately left alone here, because changing
        them changes scheduling decisions and is gated on a paired benchmark.
        """
        tracker = f._edge_tracker
        seeds = getattr(tracker, "seed_hit_counts", None)
        if not seeds:
            return
        if sum(len(hc) for hc in seeds.values()) > self.EDGE_CLASS_NNZ_BUDGET:
            return
        canon = EdgeCanonicalizer()
        canon.refit(seeds)
        stats = canon.stats()
        if stats["duplicate_edges"] <= 0:
            return
        print(
            f"  Edge classes:      {stats['classes']} profiles for "
            f"{stats['edges']} edges ({stats['duplicate_edges']} duplicates, "
            f"largest class {stats['largest_class']})"
        )

    def _print_summary_edge_clusters(self, f) -> None:
        """Incidence classes and clusters: what per-edge rarity over-counts."""
        clusters = fit_tracker(f._edge_tracker)
        if clusters is None:
            return
        st = clusters.stats()
        print(
            f"  Edge clusters:     {st['classes']} classes, {st['clusters']} clusters for "
            f"{st['edges']} edges ({st['singleton_edges']} singleton edges in "
            f"{st['singleton_classes']} classes)"
        )

    def _print_summary_rarity(self, f) -> None:
        """Print edge rarity summary lines."""
        rarity = f._edge_tracker.edge_rarity_stats()
        if rarity["total"] <= 0:
            return
        print(
            f"  Edge rarity:       {rarity['singleton']} singleton / {rarity['cold']} cold / {rarity['warm']} warm / {rarity['hot']} hot"
        )
        print(f"  Avg seeds/edge:    {rarity['avg_seeds_per_edge']:.1f}")
        effective = f._edge_tracker.effective_edges()
        if effective > 0:
            total_edges = len(f._edge_tracker._global_edge_hits)
            print(
                f"  Effective edges:   {effective:.0f} of {total_edges} "
                f"({effective / total_edges:.0%} of the edges carry the admitted inputs' hits)"
            )
        self._print_summary_edge_classes(f)
        self._print_summary_edge_clusters(f)
        uniqueness = f._edge_tracker.seed_uniqueness()
        if uniqueness:
            irreplaceable = sum(1 for v in uniqueness.values() if v > 0)
            print(f"  Irreplaceable:     {irreplaceable} seeds cover singleton edges")
        cooccur = f._edge_tracker.edge_cooccurrence(top_k=3)
        if cooccur:
            pairs_str = ", ".join(f"e{a}↔e{b}({j:.0%})" for a, b, j in cooccur)
            print(f"  Edge co-occurrence:{pairs_str}")

    def print_run_summary(self):
        f = self.f
        elapsed = clock_of(f).time() - f.start_time
        eps = f.exec_count / elapsed if elapsed > 0 else 0
        print(f"\n{'=' * 60}")
        print("  RUN SUMMARY")
        print(f"{'=' * 60}")
        print(f"  Duration:          {elapsed:.0f}s")
        print(f"  Executions:        {f.exec_count:,}")
        print(f"  Avg eps:           {eps:.1f}")
        print(f"  Peak eps:          {f._peak_eps:.1f}")
        bl_hits = getattr(f, "crash_blacklist_hits", 0)
        bl = f", {bl_hits} blacklisted" if isinstance(bl_hits, int) and bl_hits else ""
        print(f"  Crashes:           {f.crash_count} ({len(f.crash_sigs)} unique signatures{bl})")
        sand = getattr(f, "_sand", None)
        if sand is not None:
            print(f"  SAND:              {sand.summary()}")
        print(f"  Corpus:            {len(f.corpus)} entries")
        print(f"  Seeds added:       {f._total_corpus_attempts}")
        print(f"  Duplicates rejected: {f._duplicate_reject_count}")
        if f._pruned_count > 0:
            print(f"  Seeds pruned:      {f._pruned_count}")
        hits = getattr(f, "_dedup_hits", 0)
        gaveup = getattr(f, "_dedup_gaveup", 0)
        if hits or gaveup:
            print(f"  Exec dedup:        {hits} re-rolls, {gaveup} gave up")
        ring_hits = getattr(f, "_mutant_dedup_hits", 0)
        if ring_hits:
            print(f"  Mutant dedup:      {ring_hits} execs skipped")
        folded = getattr(f, "_orbit_folded", 0)
        if folded:
            print(f"  Orbit dedup:       {folded} folded repeats (upper bound on drops)")
        probe = getattr(f, "_orbit_probe", None)
        if probe is not None and probe.probes:
            print(
                f"  Orbit probe:       {probe.probes} probes, "
                f"{probe.diffs} differ, {probe.flaky} flaky"
            )
        neg_hits = getattr(f, "_neg_bloom_hits", 0)
        if neg_hits:
            print(f"  Negative bloom:    {neg_hits} mutants skipped")
        flux = getattr(f, "_corpus_flux", None)
        if flux is not None and flux.total_additions + flux.total_evictions > 0:
            turnover = flux.turnover()
            turnover_str = f"{turnover:.2f}" if turnover is not None else "n/a"
            print(
                f"  Corpus flux:       +{flux.total_additions}/-{flux.total_evictions} "
                f"lifetime, turnover={turnover_str}"
            )
        if f._stall_recovery_count > 0:
            print(f"  Recovery entries:  {f._stall_recovery_count}")
            print(
                f"  Recovery execs:    {f._stall_recovery_execs:,} ({f._stall_recovery_execs / max(1, f.exec_count) * 100:.1f}%)"
            )
            self._print_stall_relay(f)
        self._print_temperature_control(f)
        if getattr(f, "_use_poisson_disk_admission", False):
            print(
                f"  Poisson rejects:   {getattr(f, '_poisson_reject_count', 0)} "
                f"(near-dup admitted: {getattr(f, '_poisson_near_dup_admit_count', 0)})"
            )
            print(
                f"  Poisson occupied buckets: {len(getattr(f, '_poisson_occupied_buckets', set()) or ())}"
            )
        self._print_summary_coverage(f)
        self._print_summary_seeds(f)
        self._print_summary_novelty(f)
        self._print_summary_crash_cov(f)
        self._print_summary_rarity(f)
        self._print_summary_gravity(f)

    def dump_stats(self):
        f = self.f
        if not f.stats_file:
            return
        elapsed = clock_of(f).time() - f.start_time
        eps = f.exec_count / elapsed if elapsed > 0 else 0
        stats = {
            "timestamp": time.time(),
            "exec_count": f.exec_count,
            "crash_count": f.crash_count,
            "timeout_count": f.timeout_count,
            "corpus_size": len(f.corpus),
            "effective_edges": f._edge_tracker.effective_edges(),
            "unique_crash_sigs": len(f.crash_sigs),
            "eps": round(eps, 1),
            "elapsed_sec": round(elapsed, 1),
            "peak_rss_kb": f._peak_rss,
            "op_counts": dict(f.op_counts),
            "op_success": dict(f.op_success),
            "op_applicable": dict(getattr(f, "op_applicable", None) or {}),
            "op_success_applicable": dict(getattr(f, "op_success_applicable", None) or {}),
        }
        _scheduler_stats(f, stats)
        _renyi_stats(f, stats)
        _zipf_stats(f, stats)
        _differential_stats(f, stats)
        if f._use_transfer_entropy:
            stats["transfer_entropy"] = {
                "history_len": len(f._te_input_history),
                "causal_positions": len(f._te_byte_edges),
            }
        try:
            f.stats_file.parent.mkdir(parents=True, exist_ok=True)
            f.stats_file.write_text(json.dumps(stats, indent=2))
        except OSError:
            log.debug("Failed to write stats to %s", f.stats_file, exc_info=True)

    def dump_coverage_report(self):
        f = self.f
        if not f.coverage_report:
            return
        edge_map = None
        if f.shm_cov:
            cumulative = f.shm_cov.cumulative_edges
            edge_map_len = f.shm_cov.size
            hit_edges = []
        elif f.ptrace_cov:
            edge_map = f.ptrace_cov.edge_map
            cumulative = 0
            hit_edges = []
        if edge_map is None and not f.shm_cov:
            print("[!] No coverage data available for report")
            return

        if f.shm_cov:
            report = {
                "map_size": edge_map_len,
                "cumulative_edges": cumulative,
                "hit_edges": hit_edges,
                "coverage_pct": round(cumulative / edge_map_len * 100, 4) if edge_map_len else 0,
                "exec_count": f.exec_count,
                "corpus_size": len(f.corpus),
            }
            f.coverage_report.parent.mkdir(parents=True, exist_ok=True)
            f.coverage_report.write_text(json.dumps(report, indent=2))
            print(
                f"\n[*] Coverage report: {f.coverage_report} "
                f"({cumulative}/{edge_map_len} edges, {report['coverage_pct']}%)"
            )
        else:
            for i, val in enumerate(edge_map):
                if val:
                    hit_edges.append(i)
                    cumulative += 1

            report = {
                "map_size": len(edge_map),
                "cumulative_edges": cumulative,
                "hit_edges": hit_edges,
                "coverage_pct": round(cumulative / len(edge_map) * 100, 4),
                "exec_count": f.exec_count,
                "corpus_size": len(f.corpus),
            }
            f.coverage_report.parent.mkdir(parents=True, exist_ok=True)
            f.coverage_report.write_text(json.dumps(report, indent=2))
            print(
                f"\n[*] Coverage report: {f.coverage_report} "
                f"({cumulative}/{len(edge_map)} edges, {report['coverage_pct']}%)"
            )

    def append_coverage_log(self):
        f = self.f
        if not f.coverage_log:
            return
        cumulative = 0
        if f.shm_cov:
            cumulative = f.shm_cov.cumulative_edges
        elif f.ptrace_cov:
            cumulative = f.ptrace_cov.cumulative_edges
        elif hasattr(f, "_edge_tracker"):
            cumulative = f._edge_tracker.get_cumulative_edge_count()
        elapsed = clock_of(f).time() - f.start_time
        line = (
            f"{elapsed:.1f},{f.exec_count},{cumulative},{len(f.corpus)},"
            f"{f.crash_count},{f._novel_input_count}\n"
        )
        with open(f.coverage_log, "a") as fh:
            fh.write(line)

    def update_te_causal_map(self):
        f = self.f
        update_te_causal_map(
            f._te,
            f._te_input_history,
            f._te_edge_history,
            f.map_size,
            f._te_byte_edges,
        )
        f._te_causal_version += 1

    def update_causal_sector(self):
        """Feed the causal-sector graph from the TE edge history (Phase B2).

        Reuses TE's own observation cadence -- called alongside
        ``update_te_causal_map`` -- rather than recomputing full pairwise
        transfer entropy every iteration.
        """
        f = self.f
        flow = edge_sets_to_flow(f._te, f._te_edge_history)
        if flow:
            f._causal_sector.observe_flow(flow)

    def get_te_weighted_position(self, input_length: int) -> int | None:
        return get_te_weighted_position(self.f._te_byte_edges, input_length)

    def get_phase_weighted_position(self, input_length: int, stride: int | None) -> int | None:
        f = self.f
        key = (f._te_causal_version, stride)
        if key != self._phase_lock_key:
            self._phase_lock_key = key
            self._phase_lock = phase_lock(f._te_byte_edges, stride)

        return draw_phase_position(self._phase_lock, input_length, f._rng)

    def get_current_edge_set(self) -> set[int]:
        """Return the set of currently-active edge IDs.

        Works for both sparse-entry SHM and byte-bitmap ptrace coverage.
        """
        f = self.f
        if f.multi_targets:
            active_shm = f._target_shm_covs.get(f.target)
            if active_shm:
                return active_shm.get_edge_ids()
        if f.shm_cov:
            return f.shm_cov.get_edge_ids()
        if f.ptrace_cov:
            arr = bytes(f.ptrace_cov.edge_map)
            return {i for i, v in enumerate(arr) if v}
        return set()

    def get_current_edge_array(self) -> np.ndarray:
        """Array twin of :meth:`get_current_edge_set` (no Python set built)."""
        f = self.f
        shm_cov = f.shm_cov
        if f.multi_targets:
            shm_cov = f._target_shm_covs.get(f.target) or shm_cov
        if shm_cov:
            return shm_cov.edge_id_array()
        if f.ptrace_cov:
            return np.flatnonzero(np.frombuffer(bytes(f.ptrace_cov.edge_map), dtype=np.uint8))
        return np.empty(0, dtype=np.uint32)

    def format_elapsed(self) -> str:
        return _format_elapsed_fn(self.f.start_time, clock_of(self.f).time())

    def _print_stats_cov_str(self, f) -> str:
        """Format coverage string."""
        if f.multi_targets and f._target_shm_covs:
            parts = [
                f"{os.path.basename(t)}:{shm.cumulative_edges}"
                for t, shm in f._target_shm_covs.items()
            ]
            return " | targets: " + " ".join(parts)
        if f.shm_cov:
            dropped = int(f.shm_cov.read_dropped_edges())
            shm_edges = f.shm_cov.cumulative_edges
            gt = f._edge_tracker.good_turing_estimate()
            max_edges = gt["n"] + gt["estimated_undiscovered"]
            sat = gt["saturation"] * 100 if max_edges > 0 else 0
            blocks = self._blocks_str(f)
            if dropped > 0:
                return (
                    f" | shm: {shm_edges} max: {max_edges} sat: {sat:.0f}% drop: {dropped}{blocks}"
                )
            else:
                return f" | shm: {shm_edges} max: {max_edges} sat: {sat:.0f}%{blocks}"
        if f.ptrace_cov:
            s = f" | edges: {f.ptrace_cov.cumulative_edges} hits: {f.ptrace_cov.total_bp_hits}"
            if f.ptrace_cov.deep_coverage:
                s += f" bps:{len(f.ptrace_cov.original_bytes)}"
            return s
        return ""

    @staticmethod
    def _blocks_str(f) -> str:
        """Guard sites hit over guard sites instrumented; "" without guards."""
        bb = f._block_bitmap
        if bb is None:
            return ""

        total = bb.total()
        if not total:
            return ""

        # pc-table builds: function entries are guard sites too.
        s = f" blocks: {bb.covered()}/{total}"
        tables = f._sancov_tables
        entries = tables.entry_indices() if tables is not None else None
        if entries is not None and entries.size:
            s += f" funcs: {bb.covered_at(entries)}/{entries.size}"
        return s

    def _print_stats_density_str(self, f) -> str:
        """Format map density string with optional collision-induced resize."""
        density = f._edge_tracker.bitmap_density() * 100
        collision_risk = f._edge_tracker.birthday_collision_risk() * 100
        s = f" | map: {density:.1f}%"
        if collision_risk > 10:
            s += f" (collision: {collision_risk:.0f}%)"
            if collision_risk > f._max_collision_risk and f.shm_cov:
                s += self._maybe_resize_bitmap(f, collision_risk)
        return s

    def _maybe_resize_bitmap(self, f, collision_risk: float) -> str:
        """Resize bitmap when collision risk exceeds threshold."""
        current = f.shm_cov.size
        new_size = min(1048576, current * 2)
        if new_size <= current:
            return ""
        print(
            f"\n[*] Collision risk {collision_risk:.0f}% — resizing bitmap {current:,} → {new_size:,} bytes"
        )
        if not f.shm_cov.resize(new_size):
            return ""
        f.map_size = new_size
        f._edge_tracker.on_resize(new_size)
        os.environ["__AFL_SHM_ID"] = f.shm_cov.env_id
        os.environ["AFL_MAP_SIZE"] = str(new_size)
        if f._inprocess_runner:
            f._inprocess_runner.update_shm_after_resize(f.shm_cov._ptr, new_size, f.shm_cov.env_id)
        if f._forkserver:
            f._forkserver.update_shm_after_resize(f.shm_cov.env_id, new_size)
        return f" | map: {f._edge_tracker.bitmap_density() * 100:.1f}% (collision: {collision_risk:.0f}%)"

    def _print_stats_smt_str(self, f) -> str:
        """Format SMT solver string."""
        try:
            solver = object.__getattribute__(f, "_smt_solver")
        except AttributeError:
            return ""
        if solver is None:
            return ""
        s = solver
        if not hasattr(s, "queries_attempted"):
            return " | smt: enabled"
        try:
            batch_attempted = int(s.batch_attempted)
            batch_solved = int(s.batch_solved)
            queries_attempted = int(s.queries_attempted)
            queries_solved = int(s.queries_solved)
            cache_hits = int(s.cache_hits)
        except (TypeError, ValueError):
            return " | smt: enabled"
        inc_pct = batch_solved / max(batch_attempted, 1) * 100
        tot_pct = queries_solved / max(queries_attempted, 1) * 100
        cache_str = f" ch:{cache_hits}" if cache_hits else ""
        return (
            f" | smt: {batch_solved}/{batch_attempted} ({inc_pct:.0f}%) "
            f"tot: {queries_solved}/{queries_attempted} ({tot_pct:.0f}%)"
            f"{cache_str}"
        )

    def _print_stats_dr_str(self, f) -> str:
        """Format discovery rate string with CSD detection."""
        dr = self.discovery_rate()
        s = f" | rate: {dr:.1f} ed/kexec" if f.exec_count > 100 else ""
        if f.exec_count > 100:
            f._csd.observe(dr)
            detected, csd_reason = f._csd.is_approaching_transition()
            if detected:
                s += f" [CSD: {csd_reason}]"
        return s

    @staticmethod
    def _is_number(value) -> bool:
        return isinstance(value, int | float) and not isinstance(value, bool)

    def _print_stats_garch_str(self, f) -> str:
        """Format the GARCH volatility forecast, when the model is enabled."""
        g = getattr(f, "_garch", None)
        if g is None:
            return ""

        # Type-check rather than None-check: print_stats runs against
        # whatever is on the fuzzer, and a stand-in that answers every
        # attribute (a test double, a partially restored object) returns a
        # non-None non-number here and takes down the whole stats line.
        forecast = g.forecast()
        persistence = getattr(g, "persistence", None)
        if not self._is_number(forecast) or not self._is_number(persistence):
            return ""

        flag = " clust" if g.clustering is True else ""
        return f" | vol: {forecast:.2f} (p={persistence:.2f}){flag}"

    def _print_stats_dispersion_corrections_str(self, f) -> str:
        """Format BH-corrected significance across the dispersion/Ljung-Box
        tests sharing the tick's delta series, when any are still
        significant after correction. Silent otherwise, including when the
        field is absent (older resumed state) or empty (nothing computed
        yet, or nothing rejected) -- this is a rare-alarm readout, not a
        steady-state stats line. See core/multiple_testing.py.
        """
        corrections = getattr(f, "_last_dispersion_corrections", None)
        if not corrections:
            return ""

        rejected = [c for c in corrections if getattr(c, "rejected", False)]
        if not rejected:
            return ""

        parts = ", ".join(f"{c.name}(q={c.adjusted:.3f})" for c in rejected)
        return f" | disp-corrected: {parts}"

    def _print_stats_fim_str(self, f) -> str:
        """Fisher gate readout for the Markov/CEM α (GATED mode only).

        Reads ``f.mc.alpha_gate_stats()`` (CEM) — the scheduler is the only
        live gate consumer in the status path. Silent in fixed/learned mode
        and before the first gated refit; shows the gate reason, J and the
        CI width once a gated CEM refit has run, so a kept-prior campaign
        can be told apart from an accepted-MLE one on the status line.
        Read-only; nothing schedules on it.
        """
        mc = getattr(f, "mc", None)
        stats_fn = getattr(mc, "alpha_gate_stats", None)
        if not callable(stats_fn):
            return ""
        d = stats_fn()
        if not isinstance(d, dict) or d.get("mode") != "gated":
            return ""
        s = f" | fim: {d.get('reason', '?')}"
        info = d.get("information")
        if self._is_number(info):
            s += f" J={info:.1f}"
        lo, hi = d.get("ci", (None, None))
        if self._is_number(lo) and self._is_number(hi):
            s += f" ci=[{lo:.3g},{hi:.3g}]"
        return s

    def _print_stats_cov_posterior_str(self, f) -> str:
        """Coverage-posterior calibration alarm (Chao2 forecast vs realized).

        Renders the verdict the stats tick stashed in ``f._last_cov_post``
        (same stash pattern as ``_last_dispersion_corrections``): a rare-alarm
        readout, silent while calibrated or while pairs are still
        accumulating -- see core/analyzers/analyzer_coverage_posterior.py.
        Read-only; nothing schedules on it.
        """
        cal = getattr(f, "_last_cov_post", None)
        # Type-check rather than None-check, same reason
        # _print_stats_garch_str does: print_stats runs against whatever is
        # on the fuzzer, and an unconfigured test stand-in answers every
        # attribute with another Mock rather than raising.
        if not isinstance(cal, dict) or cal.get("miscalibrated") is not True:
            return ""
        ece = cal.get("ece")
        if not self._is_number(ece):
            return ""
        s = f" | cov-post: ece={ece:.3f}"
        bss = cal.get("bss")
        if self._is_number(bss):
            s += f" bss={bss:+.3f}"
        oom = cal.get("out_of_model")
        if self._is_number(oom):
            s += f" oom={oom:.1%}"
        s += f" [MISCAL: {cal.get('verdict', '?')}]"
        return s

    def _print_stats_seed_energy_gini_str(self, f) -> str:
        """Gini coefficient of ``fuzz_count`` across the live corpus.

        A single, scale-free readout of how concentrated the campaign's
        execution budget is across seeds -- complementary to the per-seed
        ``select_count > 100`` diminishing-returns penalty already applied
        in ``core/schedules.py``'s honggfuzz factors, which softens one
        seed's energy but never reports how skewed the corpus as a whole
        has become. See core/gini.py. Needs at least 2 seeds to be
        meaningful; silent below that (startup, tiny corpora).
        """
        seed_meta = getattr(f, "seed_meta", None)
        if not seed_meta or len(seed_meta) < 2:
            return ""
        from fuzzer_tool.core.gini import gini as _gini

        g = _gini(m.get("fuzz_count", 0) for m in seed_meta.values())
        if g is None:
            return ""
        return f" | seed-gini: {g:.2f}"

    def _print_stats_drift_str(self, f) -> str:
        """Byte drift of the live corpus from its seed set (core/pool_drift.py).

        dH > 0: pool drifting toward noise; dH < 0: concentrating.
        js: how far it moved, in [0, 1] bits.
        """
        drift = getattr(f, "_pool_drift", None)
        if not isinstance(drift, PoolDrift):
            return ""
        drift.sync(f.corpus)
        r = drift.reading()
        if r is None:
            return ""
        return f" | drift: dH={r.delta_bits:+.2f} js={r.js_bits:.3f}"

    def _print_stats_op_gini_str(self, f) -> str:
        """Gini coefficient of per-operator selection attempts.

        Detects scheduler mode-collapse onto one mutation operator --
        complementary to the Elo/Thompson-sampling operator arenas (which
        report *which* operator is favored) rather than *how concentrated*
        selection has become across the whole operator pool. See
        core/gini.py. Needs at least 2 operators with a recorded attempt to
        be meaningful.
        """
        attempts = getattr(f, "_op_attempts", None)
        if not attempts or len(attempts) < 2:
            return ""
        from fuzzer_tool.core.gini import gini as _gini

        g = _gini(attempts.values())
        if g is None:
            return ""
        return f" | op-gini: {g:.2f}"

    def _print_stats_seed_overhead_str(self, f) -> str:
        """Peak RSS divided by the live corpus size, in MB/seed.

        Pure diagnostic readout of per-seed memory overhead -- nothing in
        the scheduler or scoring path reads it, same status as seed-gini
        and op-gini above. Needs at least one corpus seed to be meaningful
        (avoids a division by zero during startup, before any seed has
        been loaded).
        """
        rss_kb = getattr(f, "_peak_rss", None)
        corpus = getattr(f, "corpus", None)
        if not rss_kb or not corpus:
            return ""
        n = len(corpus)
        if n <= 0:
            return ""
        mb_per_seed = (rss_kb / 1024.0) / n
        return f" | seed-ovh: {mb_per_seed:.2f}MB/seed"

    def _print_stats_continuum_str(self, f) -> str:
        """Format the steady continuum diagnostics, when the field exists."""
        field = getattr(f, "_continuum", None)
        diag = getattr(field, "diagnostics", None)
        re_value = getattr(diag, "reynolds", None)
        gradient = getattr(diag, "pressure_gradient", None)
        if not self._is_number(re_value) or not self._is_number(gradient):
            return ""

        return f" | Re: {re_value:.2f} gp: {gradient:.2f}"

    def _print_stats_kuramoto_sync_str(self, f) -> str:
        """Format Kuramoto order-parameter synchronization diagnostics,
        when `op_kuramoto` is enabled. Samples
        `OpKuramotoScheduler.diagnostics()` into `f._kuramoto_sync`'s
        rolling window and reports critical slowing down in the order
        parameter r(t) the same way `_print_stats_dr_str` reports it for
        the discovery-rate series -- see
        core/analyzers/analyzer_kuramoto_sync.py. Read-only: this never
        feeds back into `select_op`.
        """
        op_kuramoto = getattr(f, "_op_kuramoto", None)
        monitor = getattr(f, "_kuramoto_sync", None)
        if op_kuramoto is None or monitor is None:
            return ""
        # Type-check rather than None-check, same reason
        # _print_stats_garch_str does: print_stats runs against whatever is
        # on the fuzzer, and an unconfigured test stand-in answers every
        # attribute/method with another Mock rather than raising.
        diagnostics_fn = getattr(op_kuramoto, "diagnostics", None)
        if not callable(diagnostics_fn):
            return ""
        diag = diagnostics_fn()
        if not isinstance(diag, dict):
            return ""
        n_arms = diag.get("n_arms", 0)
        if not self._is_number(n_arms) or n_arms < 2:
            return ""
        monitor.observe(diag)
        detected, reason = monitor.status()
        kc = monitor.last_critical_coupling
        kc_str = f"{kc:.2f}" if kc != float("inf") else "inf"
        s = f" | sync: r={monitor.last_r:.2f} Kc={kc_str}"
        if detected:
            s += f" [SYNC: {reason}]"
        return s

    def _update_eps(self, f) -> tuple[float, float]:
        """Raw + Kalman-filtered EPS and the avg-eps window; returns (elapsed, eps)."""
        elapsed = clock_of(f).time() - f.start_time
        base = getattr(f, "_resume_baseline_exec", 0)
        eps = (f.exec_count - base) / elapsed if elapsed > 0 else 0
        f._eps = eps

        # Feed per-interval EPS into the Kalman filter for denoising.
        # Using a 2D model (value + derivative) so that predict() scales
        # process noise by dt/dt²/dt³ — important because stats-interval
        # duration varies across the campaign.
        interval_count = f.exec_count - f._last_eps_count
        interval_elapsed = elapsed - f._last_eps_time
        interval_rate = interval_count / interval_elapsed if interval_elapsed > 0 else 0

        if f._eps_kf is None:
            f._eps_kf = RobustKF(
                dim=2,
                process_noise=max(interval_rate * 0.01, 1.0),
                measurement_noise=max(interval_rate * 0.5, 10.0),
                adaptive_r_gain=0.02,
                huber_threshold=3.0,
            )
            # Seed the filter so it doesn't start from an arbitrary
            # initial state on the first report interval.
            f._eps_kf.update(interval_rate)

        f._last_eps_count = f.exec_count
        f._last_eps_time = elapsed
        f._eps_kf.predict(dt=max(interval_elapsed, 0.5))
        f._eps_kf.update(interval_rate)
        f._eps_filtered = f._eps_kf.estimate
        f._eps_uncertainty = f._eps_kf.uncertainty

        # Rolling avg-eps window: one sample per tick, backing the
        # stabilized interval in _stats_effective_interval() (first tick
        # prints at 1x, subsequent at 10x the window mean).
        f._eps_history.append(eps)
        if len(f._eps_history) > f._eps_history_max:
            del f._eps_history[: -f._eps_history_max]
        return elapsed, eps

    def _wall_eps(self, f) -> tuple[float, float]:
        """Host-clock (elapsed, eps) for display; decisions keep ``_update_eps``."""
        # Partial fuzzers (mocks, ``__new__``-built) carry no wall stamp.
        start = getattr(f, "_wall_start", None)
        if not isinstance(start, float):
            start = f.start_time
        elapsed = time.time() - start
        base = getattr(f, "_resume_baseline_exec", 0)
        eps = (f.exec_count - base) / elapsed if elapsed > 0 else 0
        return elapsed, eps

    def _print_stats_cmplog_str(self, f) -> str:
        """Cmplog token/pair counts, evictions and comparison totals."""
        cmplog_str = ""
        if f._cmplog is not None:
            cmplog_str = f" | cmplog: {len(f._cmplog.tokens)}t {len(f._cmplog.pairs)}p"
            # Include eviction statistics
            ev_t, ev_p = f._cmplog.get_eviction_stats()
            if ev_t or ev_p:
                cmplog_str += f" evicted:{ev_t}t{ev_p}p"
            fired, asserted = f._cmplog.total_comparisons()
            if fired:
                cmplog_str += f" {_format_count(fired)}c/{_format_count(asserted)}a"
            # Records the shared table refused (--cmplog-records shm).
            rdrop = getattr(f._cmplog, "records_dropped", 0)
            if rdrop:
                s, h, r, b = (_format_count(n) for n in f._cmplog.records_drops)
                cmplog_str += f" rdrop:{_format_count(rdrop)}(s{s}/h{h}/r{r}/b{b})"

            # Shim record loss, from the periodic health read (direct mode only).
            shim = getattr(f, "_shim_counters", None)
            if shim is not None:
                dropped, failed = cmplog_loss(shim)
                cmplog_str += f" drop:{_format_count(dropped)} wfail:{_format_count(failed)}"
        return cmplog_str

    def _print_stats_dist_str(self, f) -> str:
        """AFLGo directed-distance tail avg + observed min/max."""
        # AFLGo directed-distance stats (live tail average + observed
        # min/max over the run).  Present only in directed mode.
        dist_str = ""
        if getattr(f, "_distance", None) is not None:
            try:
                dist_parts = []
                tail_avg = None
                shm = (
                    f._target_shm_covs.get(f.target, f.shm_cov)
                    if getattr(f, "multi_targets", False)
                    else f.shm_cov
                )
                if shm is not None:
                    d_sum, d_count = shm.read_distance_tail()
                    if d_count > 0:
                        tail_avg = d_sum / d_count / 100.0
                if tail_avg is not None:
                    dist_parts.append(f"avg:{tail_avg:.1f}")
                if getattr(f, "_dist_min_observed", None) is not None:
                    dist_parts.append(f"min:{f._dist_min_observed:.1f}")
                if getattr(f, "_dist_max_observed", None) is not None:
                    dist_parts.append(f"max:{f._dist_max_observed:.1f}")
                if not dist_parts:
                    dist_parts.append("no-data")
                dist_str = " | dist: " + " ".join(dist_parts)
            except (AttributeError, OSError):
                pass
        return dist_str

    def _print_stats_mc_str(self, f) -> str:
        """Monte Carlo bandit/CEM flags and optional Floyd cycle check."""
        mc_str = ""
        if f.mc:
            parts = [
                p
                for p, cond in [("bandit", f.mc_bandit), (f"cem:{len(f.mc.elite_set)}", f.mc_cem)]
                if cond
            ]
            # Opt-in Floyd cycle detection (--mc-cycle-detect). Recomputing
            # the stationary distribution here is what actually drives the
            # check -- it's otherwise dead weight, since nothing else in
            # the main loop calls stationary_distribution(). Only run it
            # once the transition chain has enough data to be meaningful,
            # and only on requested ticks (this is not free: it's a power
            # iteration plus, if that fails to converge, up to 20*max_iter
            # extra Floyd steps).
            if getattr(f, "mc_cycle_detect", False) and f.mc.transition_total:
                try:
                    _, cycle_diag = f.mc.stationary_distribution(
                        return_diagnostics=True, detect_cycles=True
                    )
                    if cycle_diag.cycle_checked:
                        if cycle_diag.periodic:
                            parts.append(f"cyc:period={cycle_diag.period}")
                        else:
                            parts.append("cyc:none")
                except (ValueError, ZeroDivisionError, ArithmeticError):
                    pass
            if parts:
                mc_str = " | mc: " + "+".join(parts)
        return mc_str

    def _print_stats_mem_strs(self, f) -> tuple[str, str]:
        """Peak and live RSS, heap trim (trims the heap: side effect)."""
        # Return freed malloc pages each status tick (glibc keeps them mapped).
        freed_kb = libc_mem.trim_heap() >> 10
        trim_str = f" | trim: {freed_kb >> 10}MB" if freed_kb >= 1024 else f" | trim: {freed_kb}KB"

        # Peak never falls (load/exit spikes); live is after the trim.
        # _peak_rss refreshes per 100 execs: take the kernel's peak here too.
        live_kb = libc_mem.current_rss() >> 10
        f._peak_rss = max(f._peak_rss, _maxrss_kb())
        rss_str = f" | rss: {_fmt_kb(f._peak_rss)} | live: {_fmt_kb(live_kb)}"
        return rss_str, trim_str

    def _print_stats_ops_str(self, f) -> str:
        """Last three distinct operators used."""
        ops_str = ""
        if f._last_ops_used:
            recent = list(dict.fromkeys(reversed(f._last_ops_used)))[:3]
            ops_str = " | ops: " + " ".join(recent)
        return ops_str

    def _print_stats_div_str(self, f) -> str:
        """Corpus diversity and mean Jaccard."""
        div_str = (
            f" | div: {f._edge_tracker.compute_corpus_diversity():.0f}"
            if len(f._edge_tracker.seed_hit_counts) >= 2
            else ""
        )
        jac_str = (
            f" | jac: {f._edge_tracker.compute_average_jaccard():.2f}"
            if len(f._edge_tracker.seed_hit_counts) >= 2
            else ""
        )
        return div_str + jac_str

    def _print_stats_repro_str(self, f) -> str:
        """Mean crash reproducibility over fully replayed crashes."""
        repro_str = ""
        if f._crash_replays:
            done = [v for v in f._crash_replays.values() if len(v) >= f.replay_n]
            if done:
                avg_repro = sum(repro_rate(replays) for replays in done) / len(done) * 100
                repro_str = f" | repro: {avg_repro:.0f}%"
        return repro_str

    def _print_stats_calib_str(self, f) -> str:
        """Bandit Brier score and exec-time CRPS."""
        brier_str = (
            f" | brier: {f.mc.brier_score():.3f}"
            if f.mc and f.mc_bandit and f.mc.brier_score() > 0
            else ""
        )
        crps_str = (
            f" | crps: {f._exec_time_tracker.mean_crps():.4f}"
            if f._exec_time_tracker.count > 20
            else ""
        )
        return brier_str + crps_str

    def _print_stats_ent_str(self, f) -> str:
        """Edge-hit entropy/Simpson/Gini and corpus byte entropy."""
        ent_str = simp_str = edge_gini_str = ""
        if f._edge_tracker._global_edge_hits:
            ent_str = f" | ent: {f._edge_tracker.shannon_entropy_global():.2f}"
            simp_str = f" | simp: {f._edge_tracker.simpson_diversity_global():.2f}"
            edge_gini_str = f" | edge-gini: {f._edge_tracker.gini_edge_global():.2f}"

        # Cumulative Shannon entropy of the on-disk corpus's byte content
        # (distinct from ent_str above, which is entropy over *edge-hit*
        # counts, not seed bytes). Read from the running tracker fed by
        # load_corpus() -- O(1) here, no corpus rescan on every tick.
        byte_ent_str = ""
        corpus_entropy = getattr(f, "_corpus_entropy", None)
        if corpus_entropy is not None and len(corpus_entropy) > 0:
            byte_ent_str = f" | byte-ent: {corpus_entropy.bits():.2f}"
        return ent_str + simp_str + edge_gini_str + byte_ent_str

    def _print_stats_rate_str(self, f) -> str:
        """Edge-entropy dS/dt over the last 10 samples."""
        rate_str = ""
        if hasattr(f, "_entropy_execs") and len(f._entropy_execs) >= 2:
            recent = list(zip(f._entropy_execs[-10:], f._entropy_vals[-10:], strict=True))
            if len(recent) >= 2:
                dt = recent[-1][0] - recent[0][0]
                if dt > 0:
                    dS = recent[-1][1] - recent[0][1]
                    rate_str = f" | dS/dt: {dS / dt:+.4f}"
        return rate_str

    def _print_stats_fmt_str(self, f) -> str:
        """Format-learner classified/total fields."""
        fmt_str = ""
        fl = getattr(f, "_format_learner", None)
        if fl and fl.hypotheses:
            classified = sum(1 for h in fl.hypotheses if h.field_type != "unknown")
            fmt_str = f" | fmt: {classified}/{len(fl.hypotheses)} fields v{fl.format_model_version}"
        return fmt_str

    def _print_stats_timer_str(self, f) -> str:
        """Avg ms per target exec and per fuzz cycle since the last line."""
        timer = getattr(f, "_exec_timer", None)
        if not isinstance(timer, ExecTimer):
            return ""
        tgt, cyc, diff = timer.drain()

        # Lifetime, drained first: weighted per cycle, exact ns totals.
        avg_diff = timer.lifetime()[2]
        return f" | tgt: {_fmt_ms(tgt)} cyc: {_fmt_ms(cyc)} diff: {_fmt_ms(diff)} avg_diff: {_fmt_ms(avg_diff)}"

    def _print_stats_perf_str(self, f) -> str:
        """Hardware perf counters."""
        perf_str = ""
        perf_counters = getattr(f, "_perf_counters", None)
        if perf_counters and perf_counters._read_count > 0:
            stats = perf_counters.stats
            # No PMU: the sw: field reports; zeros here would only mislead.
            if stats["total_instructions"] + stats["total_branches"] <= 0:
                return ""
            perf_str = (
                f" | perf: {stats['total_instructions']:,}i "
                f"{stats['total_branches']:,}b "
                f"{stats['total_branch_misses']:,}bm "
                f"{stats['branch_miss_rate'] * 100:.2f}% "
                f"ipb:{stats['ipb']:.2f}"
            )
            # Real IPC needs the cycles counter, which VMs often lack: omit
            # it then rather than print ipc:0.00.
            if stats["total_cpu_cycles"] > 0:
                perf_str += f" ipc:{stats['ipc']:.2f}"
            stall = stats["total_stalled_cycles_frontend"] + stats["total_stalled_cycles_backend"]
            if stall > 0:
                perf_str += (
                    f" stall:{stats['stall_frontend_rate'] * 100:.0f}%f"
                    f"/{stats['stall_backend_rate'] * 100:.0f}%b"
                )
        return perf_str

    def _print_stats_d1_str(self, f) -> str:
        """L1D read accesses, read misses and the miss rate."""
        perf_counters = getattr(f, "_perf_counters", None)
        if not perf_counters or perf_counters._read_count <= 0:
            return ""
        stats = perf_counters.stats
        # No accesses counted: the events did not open (many VMs have no
        # HW cache events), so a 0r 0m 0.00% field would only mislead.
        if stats["total_l1d_read_access"] <= 0:
            return ""
        return (
            f" | d1: {stats['total_l1d_read_access']:,}r "
            f"{stats['total_l1d_read_miss']:,}m "
            f"{stats['l1d_miss_rate'] * 100:.2f}%"
        )

    def _print_stats_sw_str(self, f) -> str:
        """Software events: target CPU time, minor page faults, switches."""
        perf_counters = getattr(f, "_perf_counters", None)
        if not perf_counters or perf_counters._read_count <= 0:
            return ""
        s = perf_counters.stats
        cpu_ns = s["total_task_clock"]
        faults = s["total_page_faults"]
        switches = s["total_context_switches"]
        if cpu_ns + faults + switches <= 0:
            return ""
        return f" | sw: {cpu_ns / 1e6:.1f}ms {faults:,}pf {switches:,}cs"

    def _print_stats_cache_str(self, f) -> str:
        """LLC read accesses/misses and TLB read misses (data, instruction)."""
        perf_counters = getattr(f, "_perf_counters", None)
        if not perf_counters or perf_counters._read_count <= 0:
            return ""
        s = perf_counters.stats
        llc_r, llc_m = s["total_llc_read_access"], s["total_llc_read_miss"]
        dtlb, itlb = s["total_dtlb_read_miss"], s["total_itlb_read_miss"]
        # Skylake-X STLB presets (--hw-perf-counters skx_*): dTLB misses the
        # next-page prefetcher turned into STLB hits vs. full STLB misses.
        stlb_h = s.get("total_skx_dtlb_load_stlb_hit", 0)
        stlb_m = s.get("total_skx_stlb_miss_loads", 0)
        # Not opened (no PMU, or not requested): print nothing, not zeros.
        if llc_r + llc_m + dtlb + itlb + stlb_h + stlb_m <= 0:
            return ""
        rate = llc_m / llc_r * 100 if llc_r else 0.0
        out = f" | llc: {llc_r:,}r {llc_m:,}m {rate:.2f}% tlb: {dtlb:,}d {itlb:,}i"
        if stlb_h + stlb_m > 0:
            out += f" stlb: {stlb_h:,}h {stlb_m:,}m"
        return out

    def _print_stats_pt_str(self, f) -> str:
        """Intel PT block/trace/lost bytes."""
        pt_str = ""
        pt_cov = getattr(f, "pt_cov", None)
        pt_session = getattr(f, "_pt_session", None)
        if pt_cov and pt_session and pt_session.reads > 0:
            pt = pt_cov.stats | pt_session.stats
            # lost_bytes is the one number worth watching live: a ring that
            # keeps overflowing means the map is missing blocks, and the fix
            # is a bigger AUX ring, not a longer campaign.
            pt_str = (
                f" | pt: {pt['pt_map_entries']:,}blk "
                f"{pt['pt_trace_bytes'] >> 10:,}KiB "
                f"lost:{pt['pt_trace_lost_bytes'] >> 10:,}KiB"
            )
        return pt_str

    def _print_stats_lbr_str(self, f) -> str:
        """LBR sampled edges."""
        lbr_str = ""
        branch_cov = getattr(f, "branch_cov", None)
        lbr_session = getattr(f, "_lbr_session", None)
        if branch_cov and lbr_session and lbr_session.reads > 0:
            br = branch_cov.stats | lbr_session.stats
            # "sampled" is in the label on purpose: the edge count is a lower
            # bound, and a reader who forgets that will misread a plateau.
            lbr_str = (
                f" | lbr(sampled): {br['br_map_entries']:,}e "
                f"{br['br_samples']:,}s lost:{br['br_lost_records']:,}"
            )
        return lbr_str

    def _print_stats_qea_str(self, f) -> str:
        """QEA generation/population."""
        qea_str = ""
        qea = getattr(f, "qea", None)
        if qea:
            with contextlib.suppress(AttributeError, TypeError):
                qea_str = (
                    f" | qea: gen={qea.generation} pop={len(qea.population)}"
                    f" spc={qea.species_count} fit={qea.best_fitness:.2f}"
                )
        return qea_str

    def _print_stats_mi_str(self, f) -> str:
        """Mutual-information observations/positions."""
        mi_str = ""
        mi = getattr(f, "_mi", None)
        if mi:
            with contextlib.suppress(AttributeError, TypeError):
                mi_str = f" | mi: obs={mi.total_observations} pos={len(mi.position_counts)}"
        return mi_str

    def _print_stats_hf_str(self, f) -> str:
        """Honggfuzz-style boost/penalty counters."""
        hf_str = ""
        if getattr(f, "honggfuzz", False):
            total_hf = (
                f._hf_novelty_boosts
                + f._hf_freshness_boosts
                + f._hf_fertility_boosts
                + f._hf_density_boosts
                + f._hf_entropy_penalties
                + f._hf_timeout_penalties
            )
            if total_hf > 0:
                parts = []
                if f._hf_novelty_boosts:
                    parts.append(f"nov:{f._hf_novelty_boosts}")
                if f._hf_freshness_boosts:
                    parts.append(f"frsh:{f._hf_freshness_boosts}")
                if f._hf_fertility_boosts:
                    parts.append(f"frt:{f._hf_fertility_boosts}")
                if f._hf_density_boosts:
                    parts.append(f"dns:{f._hf_density_boosts}")
                if f._hf_entropy_penalties:
                    parts.append(f"ent:{f._hf_entropy_penalties}")
                if f._hf_timeout_penalties:
                    parts.append(f"tmo:{f._hf_timeout_penalties}")
                hf_str = " | hf: " + " ".join(parts)
        return hf_str

    def _print_stats_ga_str(self, f) -> str:
        """GA generation/population."""
        ga_str = ""
        ga = getattr(f, "ga", None)
        if ga:
            with contextlib.suppress(AttributeError, TypeError):
                ga_str = (
                    f" | ga: gen={ga.generation} pop={len(ga.population)}"
                    f" spc={ga.species_count} fit={ga.best_fitness:.2f}"
                )
        return ga_str

    def _print_stats_sens_str(self, f) -> str:
        """Sensitivity-analysed seed count."""
        sens_str = ""
        sens = getattr(f, "_sensitivity", None)
        if sens:
            try:
                analyzed = len(getattr(sens, "_analyzed", set()))
                if analyzed > 0:
                    sens_str = f" | sens: {analyzed} seeds"
            except (AttributeError, TypeError):
                pass

        # --byte-interaction: seeds with coupled pairs / seeds analyzed.
        inter = getattr(f, "_byte_interaction", None)
        if inter is not None and inter.tracked():
            sens_str += f" | pairs: {inter.coupled()}/{inter.tracked()} seeds"
        return sens_str

    def _print_stats_te_str(self, f) -> str:
        """Transfer-entropy causal edges."""
        te_str = ""
        if getattr(f, "_use_transfer_entropy", False) and getattr(f, "_te", None):
            try:
                causal = len(f._te_byte_edges)
                if causal > 0:
                    te_str = f" | te: {causal} edges"
            except (AttributeError, TypeError):
                pass
        return te_str

    def _print_stats_sec_str(self, f) -> str:
        """Secretary-problem tracking count."""
        sec_str = ""
        if getattr(f, "_secretary", False):
            try:
                n_total = len(getattr(f, "_seed_secretary", {})) + len(
                    getattr(f, "_op_secretary", {})
                )
                if n_total > 0:
                    sec_str = f" | sec: {n_total} tracking"
            except (AttributeError, TypeError):
                pass
        return sec_str

    def _print_stats_shap_str(self, f) -> str:
        """Shapley-valued operator count."""
        shap_str = ""
        if getattr(f, "_use_shapley", False) and getattr(f, "_shapley", None):
            try:
                n_ops = len(f._shapley.shapley_values())
                if n_ops > 0:
                    shap_str = f" | shap: {n_ops} ops"
            except (AttributeError, TypeError):
                pass
        return shap_str

    def _print_stats_fs_str(self, f) -> str:
        """Frameshift relation count."""
        fs_str = ""
        fs = getattr(f, "_frameshift", None)
        if fs:
            try:
                n_rel = len(fs.relations)
                if n_rel > 0:
                    fs_str = f" | fs: {n_rel} rel"
            except (AttributeError, TypeError):
                pass
        return fs_str

    def _print_stats_misc_str(self, f) -> str:
        """Pruned / duplicate-reject counts."""
        misc_str = ""
        try:
            parts = []
            if f._pruned_count > 0:
                parts.append(f"pruned:{f._pruned_count}")
            if f._duplicate_reject_count > 0:
                parts.append(f"dup:{f._duplicate_reject_count}")
            if parts:
                misc_str = " | " + " ".join(parts)
        except (AttributeError, TypeError):
            pass
        return misc_str

    def _print_stats_poisson_str(self, f) -> str:
        """Poisson-disk admit/reject counts."""
        # Poisson-disk admission: surface admit/reject counts in the live line.
        poisson_str = ""
        if getattr(f, "_use_poisson_disk_admission", False):
            try:
                rej = getattr(f, "_poisson_reject_count", 0)
                near = getattr(f, "_poisson_near_dup_admit_count", 0)
                n_admitted = len(getattr(f, "_admitted_keys", set()) or ())
                n_buckets = len(getattr(f, "_poisson_occupied_buckets", set()) or ())
                poisson_str = f" | poisson: {n_admitted} ad rej:{rej} near:{near} bk:{n_buckets}"
            except (AttributeError, TypeError):
                pass
        return poisson_str

    def _print_stats_bayes_str(self, f) -> str:
        """Bayesian seed-quality counts."""
        bayes_str = ""
        if getattr(f, "_use_bayesian", False) and getattr(f, "_seed_quality", None):
            try:
                n_seeds = f._seed_quality.n_seeds
                n_obs = f._seed_quality.total_observations
                if n_seeds > 0:
                    bayes_str = f" | bayes: {n_seeds} seeds {n_obs} obs"
            except (AttributeError, TypeError):
                pass
        return bayes_str

    def _print_stats_markov_ctx(self, f) -> str:
        """Markov contexts seen (`` ctx:N``)."""
        markov_extra = ""
        if f.markov_trained:
            try:
                if hasattr(f.markov, "chains"):
                    ctx = sum(c._contexts_seen for c in f.markov.chains.values())
                    markov_extra = f" ctx:{ctx}"
                elif hasattr(f.markov, "_contexts_seen"):
                    markov_extra = f" ctx:{f.markov._contexts_seen}"
            except (AttributeError, TypeError):
                pass
        return markov_extra

    def _print_stats_rep_str(self, f) -> str:
        """Replicator dominant operator."""
        rep_str = ""
        if getattr(f, "_use_replicator", False) and getattr(f, "_replicator", None):
            try:
                dom = f._replicator.dominant_operator()
                dist = f._replicator.population_distribution()
                if dist:
                    rep_str = f" | rep: dom={dom} ops={len(dist)}"
            except (AttributeError, TypeError):
                pass
        return rep_str

    def _print_stats_mopt_str(self, f) -> str:
        """MOpt particle count."""
        mopt_str = ""
        if getattr(f, "_use_mopt", False) and getattr(f, "_mopt", None):
            try:
                n_particles = len(f._mopt.particles)
                mopt_str = f" | mopt: {n_particles}p"
            except (AttributeError, TypeError):
                pass
        return mopt_str

    def _print_stats_tail_str(self, f) -> str:
        """Fluctuation, coverage-growth and P(stall) suffix."""
        line = ""
        fluc_str = ""
        if getattr(f, "_fluctuation", None) is not None:
            try:
                stats = f._fluctuation.stats(f._fluctuation._last_state_key)
                parts = [f"W={stats.get('last_work', 0):.2f}", f"n={stats.get('samples', 0)}"]
                if stats.get("renyi_entropy") is not None:
                    # Labelled by what it is: the Renyi entropy of order 1+beta
                    # of the operator-path distribution, not a free energy.
                    order = 1.0 + getattr(f._fluctuation, "beta", 1.0)
                    parts.append(f"H{order:.3g}={stats['renyi_entropy']:.2f}")
                elif stats.get("unpooled"):
                    # The active scheduler cannot report a selection
                    # distribution, so there is no path law to take an entropy
                    # of. Say so rather than print a number.
                    parts.append(f"unpooled={stats['unpooled']}")
                fluc_str = " | fluc: " + " ".join(parts)
            except (AttributeError, TypeError):
                pass
        if fluc_str:
            line += fluc_str
        growth = f._edge_tracker.coverage_growth_model()
        if growth["confidence"] > 0.1:
            line += f" | gr: {growth['current_rate']:.3f}e/x proj: {growth['projected_total']} plateau: ~{growth['time_to_plateau']:,}"
        gt = growth.get("german_tank")
        if gt and gt > 0 and growth.get("german_tank_efficiency", 1) < 0.5:
            line += f" | gt: {gt:.0f} (eff={growth['german_tank_efficiency']:.1%})"
        # Bayesian stall probability when available
        bayes = f._edge_tracker.bayesian_coverage_growth_model()
        if bayes.get("p_stalled") is not None and bayes["p_stalled"] > 0.3:
            line += f" | P(stall): {bayes['p_stalled']:.0%}"
        return line

    def sample_eps(self) -> None:
        """Update the eps estimates and window without printing."""
        self._update_eps(self.f)

    def print_stats(self):
        f = self.f
        elapsed, eps = self._update_eps(f)
        wall_elapsed, wall_eps = self._wall_eps(f)

        dict_str = f" | dict: {len(f.dictionary)}" if f.dictionary else ""
        markov_str = " | markov: trained" if f.markov_trained else ""
        markov_str += "+gen" if f.markov_generate else ""

        cmplog_str = self._print_stats_cmplog_str(f)
        smt_str = self._print_stats_smt_str(f)

        cov_str = self._print_stats_cov_str(f)
        ph_str = f" | ph: 0x{f.shm_cov.read_path_hash():x}" if f.shm_cov else ""

        dist_str = self._print_stats_dist_str(f)
        mc_str = self._print_stats_mc_str(f)
        sig_str = f"({len(f.crash_sigs)}sigs)" if f.crash_sigs else ""
        bl_hits = getattr(f, "crash_blacklist_hits", 0)
        bl_str = f" | blacklisted: {bl_hits}" if isinstance(bl_hits, int) and bl_hits else ""
        coredump_str = f" | coredumps: {f.coredump_count}" if getattr(f, "save_core", False) else ""
        timeout_pct = f.timeout_count / f.exec_count * 100 if f.exec_count else 0
        timeout_str = f" | timeouts: {f.timeout_count} ({timeout_pct:.1f}%)"
        rss_str, trim_str = self._print_stats_mem_strs(f)
        seed_ovh_str = self._print_stats_seed_overhead_str(f)

        ops_str = self._print_stats_ops_str(f)
        div_str = self._print_stats_div_str(f)
        dr_str = (
            self._print_stats_dr_str(f)
            + self._print_stats_garch_str(f)
            + self._print_stats_dispersion_corrections_str(f)
            + self._print_stats_cov_posterior_str(f)
            + self._print_stats_fim_str(f)
            + self._print_stats_continuum_str(f)
            + self._print_stats_kuramoto_sync_str(f)
            + self._print_stats_seed_energy_gini_str(f)
            + self._print_stats_op_gini_str(f)
        )

        density_str = self._print_stats_density_str(f)

        repro_str = self._print_stats_repro_str(f)
        calib_str = self._print_stats_calib_str(f)
        ent_str = self._print_stats_ent_str(f)
        rate_str = self._print_stats_rate_str(f)
        fmt_str = self._print_stats_fmt_str(f)
        perf_str = (
            self._print_stats_perf_str(f)
            + self._print_stats_d1_str(f)
            + self._print_stats_cache_str(f)
            + self._print_stats_sw_str(f)
        )
        pt_str = self._print_stats_pt_str(f)
        lbr_str = self._print_stats_lbr_str(f)
        qea_str = self._print_stats_qea_str(f)
        mi_str = self._print_stats_mi_str(f)
        kc_str = (
            _kruskal_str(f)
            + _entropy_seed_str(f)
            + _strata_str(f)
            + _frontier_str(f)
            + _pll_str(f)
            + _recurrence_str(f)
            + _one_fifth_str(f)
        )

        elo_str = _elo_status_str(f)

        hf_str = self._print_stats_hf_str(f)
        ga_str = self._print_stats_ga_str(f)
        sens_str = self._print_stats_sens_str(f)
        te_str = self._print_stats_te_str(f)
        sec_str = self._print_stats_sec_str(f)
        shap_str = self._print_stats_shap_str(f)
        fs_str = self._print_stats_fs_str(f)
        misc_str = self._print_stats_misc_str(f)
        poisson_str = self._print_stats_poisson_str(f)
        bayes_str = self._print_stats_bayes_str(f)
        markov_extra = self._print_stats_markov_ctx(f)
        if markov_extra:
            markov_str += markov_extra

        rep_str = self._print_stats_rep_str(f)
        mopt_str = self._print_stats_mopt_str(f)
        line = "-" * 60
        line += "\n"
        line += (
            f"[*] execs: {f.exec_count} | corpus: {len(f.corpus)} | "
            f"crashes: {f.crash_count}{sig_str}{bl_str}{timeout_str}{coredump_str} | eps: {wall_eps:.0f}"
            f"{self._print_stats_timer_str(f)} | "
            f"time: {wall_elapsed:.0f}s{rss_str}{seed_ovh_str}{trim_str}{dict_str}{markov_str}{cmplog_str}"
            f"{smt_str}{cov_str}{ph_str}{dist_str}{mc_str}{qea_str}{ga_str}{mi_str}{kc_str}{elo_str}"
            f"{sens_str}{te_str}{sec_str}{shap_str}{fs_str}{rep_str}{mopt_str}"
            f"{bayes_str}{misc_str}"
            f"{poisson_str}"
            f"{div_str}{dr_str}{density_str}{repro_str}{calib_str}"
            f"{ent_str}{self._print_stats_drift_str(f)}"
            f"{rate_str}{fmt_str}{perf_str}{pt_str}{lbr_str}"
            f"{hf_str}{ops_str}"
        )
        line += self._print_stats_tail_str(f)
        print(line, flush=True)
        self._print_stats_supplementary()
        self._emit_json_stats(elapsed, eps)
        self._record_graph_snapshot(elapsed, eps)

    def _record_graph_snapshot(self, elapsed: float, eps: float) -> None:
        """Append one row to f._campaign_graph_history, if --output-graph is on.

        Fires on the same cadence as the human status line and the
        --log-json record (every print_stats() tick), but stays in memory
        rather than hitting disk, since the whole point is a single PNG
        rendered at the end of the run. Only active when cmd_fuzz has set
        _campaign_graph_history to a list (i.e. --output-graph was passed);
        otherwise this is a no-op so campaigns that don't ask for a graph
        don't pay for one. Any failure is swallowed -- telemetry must not
        be able to kill a campaign that is otherwise making progress.
        """
        history = getattr(self.f, "_campaign_graph_history", None)
        if history is None:
            return
        f = self.f
        try:
            history.append(
                {
                    "elapsed": elapsed,
                    "execs": f.exec_count,
                    "eps": eps,
                    "eps_filtered": round(getattr(f, "_eps_filtered", 0.0) or 0.0, 2),
                    "corpus": len(f.corpus),
                    "crashes": f.crash_count,
                    "crash_sigs": len(f.crash_sigs or {}),
                    "timeouts": f.timeout_count,
                    "peak_rss_kb": getattr(f, "_peak_rss", 0),
                    "edges": (
                        int(getattr(f.shm_cov, "cumulative_edges", 0))
                        if f.shm_cov is not None
                        else None
                    ),
                    "novel_inputs": getattr(f, "_novel_input_count", 0),
                }
            )
        except Exception:  # pragma: no cover - telemetry must never abort a run
            log.debug("failed to record campaign graph snapshot", exc_info=True)

    def _supp_counts(self, f, parts: list[str]) -> None:
        """Pruning / dedup / stall-recovery / corpus-size / replay fragments."""
        # Pruning / dedup / stall recovery / corpus size / replay stats.
        # All of these read fuzzer attributes that may not exist on a
        # mock fuzzer or a freshly constructed one; wrap them so a missing
        # attribute silently drops the stat rather than crashing the tick.
        try:
            if f._pruned_count > 0:
                parts.append(f"pruned:{f._pruned_count}")
            if f._duplicate_reject_count > 0:
                parts.append(f"dup:{f._duplicate_reject_count}")
            if f._stall_recovery_count > 0:
                parts.append(f"stall-rec:{f._stall_recovery_count}")

            self._supp_corpus(f, parts)
        except (AttributeError, TypeError):
            pass

    def _supp_corpus(self, f, parts: list[str]) -> None:
        """Corpus size, mean seed length and crash reproducibility; may raise."""
        corpus_bytes = sum(len(s) for s in f.corpus)
        if corpus_bytes > 1024 * 1024:
            parts.append(f"corpus-mb:{corpus_bytes // (1024 * 1024)}")
        elif corpus_bytes > 1024:
            parts.append(f"corpus-kb:{corpus_bytes // 1024}")

        if f.corpus:
            avg_len = corpus_bytes // len(f.corpus)
            parts.append(f"avg-len:{avg_len}")

        # Seeds needed to cover every edge (quick_cover upper bound).
        cover = getattr(f, "_min_cover_size", -1)
        if cover >= 0:
            parts.append(f"min-cover:{cover}")

        if f._crash_replays:
            done = [v for v in f._crash_replays.values() if len(v) >= f.replay_n]
            if done:
                avg_repro = sum(repro_rate(replays) for replays in done) / len(done) * 100
                parts.append(f"repro:{avg_repro:.0f}%")

    def _supp_cmaes(self, f, parts: list[str]) -> None:
        """CMA-ES generation and sigma."""
        # CMA-ES
        if getattr(f, "_cmaes", None):
            try:
                stats = f._cmaes.convergence_stats()
                parts.append(f"cmaes:gen={stats['generation']} sigma={stats['sigma']:.3f}")
            except (AttributeError, TypeError):
                pass

    def _supp_sensitivity(self, f, parts: list[str]) -> None:
        """Sensitivity-analysed seed count."""
        # Sensitivity detailed
        sens = getattr(f, "_sensitivity", None)
        if sens:
            try:
                analyzed = len(getattr(sens, "_analyzed", set()))
                if analyzed > 0:
                    parts.append(f"sens:{analyzed}s")
            except (AttributeError, TypeError):
                pass

    def _supp_distance(self, f, parts: list[str]) -> None:
        """AFLGo tail distance and distance-trend verdict."""
        # AFLGo distance
        if getattr(f, "_distance", None) is not None:
            try:
                shm = (
                    f._target_shm_covs.get(f.target, f.shm_cov)
                    if getattr(f, "multi_targets", False)
                    else f.shm_cov
                )
                if shm is not None:
                    d_sum, d_count = shm.read_distance_tail()
                    if d_count > 0:
                        tail_avg = d_sum / d_count / 100.0
                        parts.append(f"dist:{tail_avg:.1f}")
            except (AttributeError, OSError):
                pass
            trend = getattr(f, "_distance_trend", None)
            if trend is not None:
                try:
                    tv = trend.verdict()
                    if isinstance(tv, dict) and tv.get("state") not in (
                        "insufficient_data",
                        "undefined",
                    ):
                        parts.append(f"trend:{tv['state']}(a={tv['alpha']:.2f})")
                except (AttributeError, TypeError):
                    pass

    def _supp_flux(self, f, parts: list[str]) -> None:
        """Corpus add/prune/reject flux."""
        # Corpus add/prune/reject flux -- distinguishes a stalled campaign
        # (no churn) from dynamic equilibrium (balanced churn, flat net
        # size). See core/corpus_flux.py.
        flux = getattr(f, "_corpus_flux", None)
        if flux is not None:
            try:
                if flux.ticks > 0:
                    gross = flux.gross()
                    net = flux.net()
                    turnover = flux.turnover()
                    turnover_str = f"{turnover:.2f}" if turnover is not None else "n/a"
                    z = flux.z_score()
                    z_str = (
                        f"{z:+.2f}{'*' if flux.is_significant_drift() else ''}"
                        if z is not None
                        else "n/a"
                    )
                    parts.append(f"flux:gross={gross},net={net},turnover={turnover_str},z={z_str}")
            except (AttributeError, TypeError):
                pass

    def _supp_occupation(self, f, parts: list[str]) -> None:
        """Finite-time occupation support/entropy."""
        # Finite-time occupation (Du, Sec. 3): last run's support size /
        # entropy plus the number of histories folded into longitudinal
        # rarity so far. Purely descriptive -- never gates selection.
        occ = getattr(f, "_last_occupation", None)
        if occ:
            try:
                from fuzzer_tool.core.analyzers.analyzer_occupation import OccupationMeasure

                measure = OccupationMeasure.from_counts(occ)
                rarity = getattr(f, "_occupation_rarity", None)
                n_hist = rarity.n_histories if rarity is not None else 0
                parts.append(
                    f"occ:supp={measure.support_size()} "
                    f"H={measure.shannon_entropy():.2f} n={n_hist}"
                )
            except (AttributeError, TypeError, ValueError):
                pass

    def _supp_sector(self, f, parts: list[str]) -> None:
        """Causal-sector graph node/edge counts."""
        # Causal-sector graph (Time-Causal Structure analogue): node/edge
        # counts and the stability gate later RO soft-weighting will read.
        sector = getattr(f, "_causal_sector", None)
        if sector is not None:
            try:
                snap = sector.snapshot()
                parts.append(
                    f"sector:n={snap.n_nodes} e={snap.n_edges} stable={'y' if snap.stable else 'n'}"
                )
            except (AttributeError, TypeError):
                pass

    def _supp_ro_rd(self, f, parts: list[str]) -> None:
        """RO vs RD applied-operator edge attribution."""
        # RO vs RD applied-operator edge attribution (classification only,
        # docs/handover/handover_RoRd.md Phase C1). Never read back to gate
        # operator selection.
        ro_rd = getattr(f, "_ro_rd_edge_counts", None)
        if ro_rd and (ro_rd.get("ro", 0.0) or ro_rd.get("rd", 0.0)):
            parts.append(f"ro:{ro_rd.get('ro', 0.0):.0f} rd:{ro_rd.get('rd', 0.0):.0f}")

    def _print_stats_supplementary(self) -> None:
        """Print a second line of supplementary stats that don't fit on the main line."""
        f = self.f
        parts = []

        # Each helper appends its fragments; a missing attribute drops only that one.
        self._supp_counts(f, parts)
        self._supp_cmaes(f, parts)
        self._supp_sensitivity(f, parts)
        self._supp_distance(f, parts)
        self._supp_flux(f, parts)
        self._supp_occupation(f, parts)
        self._supp_sector(f, parts)
        self._supp_ro_rd(f, parts)

        if parts:
            print("    " + " | ".join(parts), flush=True)

    def _emit_json_stats(self, elapsed: float, eps: float) -> None:
        """Write one JSON object per stats tick, if --log-json is on.

        Deliberately built from the fuzzer's own attributes rather than by
        parsing ``line``: the human line is assembled from ~30 conditional
        fragments whose presence depends on which strategies are enabled,
        so scraping it is exactly the fragility this flag exists to remove.

        Written to its own stream, never stdout-mixed with the human line,
        so a consumer can read the file as strict JSON Lines. Any failure
        here is swallowed -- telemetry must not be able to kill a campaign
        that is otherwise making progress.
        """
        fh = getattr(self.f, "_log_json_fh", None)
        if fh is None:
            return
        f = self.f
        try:
            rec = {
                "ts": time.time(),
                "elapsed": round(elapsed, 3),
                "execs": f.exec_count,
                "eps": round(eps, 2),
                "eps_filtered": round(getattr(f, "_eps_filtered", 0.0) or 0.0, 2),
                "corpus": len(f.corpus),
                "crashes": f.crash_count,
                "crash_sigs": len(f.crash_sigs or {}),
                "timeouts": f.timeout_count,
                "peak_rss_kb": getattr(f, "_peak_rss", 0),
                "dict_tokens": len(f.dictionary) if f.dictionary else 0,
            }
            if f.shm_cov is not None:
                rec["edges"] = int(getattr(f.shm_cov, "cumulative_edges", 0))
                rec["dropped_edges"] = int(f.shm_cov.read_dropped_edges())
            rec["novel_inputs"] = getattr(f, "_novel_input_count", 0)
            rec["min_cover"] = getattr(f, "_min_cover_size", -1)
            if f._cmplog is not None:
                rec["cmplog_tokens"] = len(f._cmplog.tokens)
                rec["cmplog_pairs"] = len(f._cmplog.pairs)
                fired, asserted = f._cmplog.total_comparisons()
                rec["cmplog_cmp_fired"] = fired
                rec["cmplog_cmp_asserted"] = asserted
            branch_cov = getattr(f, "branch_cov", None)
            if branch_cov is not None:
                rec.update(branch_cov.stats)
                lbr_session = getattr(f, "_lbr_session", None)
                if lbr_session is not None:
                    rec.update(lbr_session.stats)
            pt_cov = getattr(f, "pt_cov", None)
            if pt_cov is not None:
                rec.update(pt_cov.stats)
                pt_session = getattr(f, "_pt_session", None)
                if pt_session is not None:
                    rec.update(pt_session.stats)
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()
        except Exception:  # pragma: no cover - telemetry must never abort a run
            log.debug("failed to emit JSON stats record", exc_info=True)
