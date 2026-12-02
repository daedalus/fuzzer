"""Regression tests pinning select_op() fallback precedence (Elo off).

With Elo arbitration disabled, operators.select_op() falls back to a fixed
chain (operators.py:1632–1656): replicator → mopt → bandit → exp3 →
eps_greedy → hierarchical → gp_ucb → cmaes → contextual → c2ucb → ducb →
swucb → kl_ducb → kl_swucb → cucb → cusum_ucb → round_robin → random.
These tests pin that contract
so future scheduler additions/removals cannot silently change which
scheduler wins, and document that cem and invasion are reachable only via
Elo (see tests/test_invasion_elo_integration.py for invasion's own ballot
and dispatch coverage).

kl_ducb/kl_swucb/round_robin were real, reachable branches in that chain
but were missing from both ``_FALLBACK_PRECEDENCE`` and ``_FakeFuzzer``'s
attribute set: every test in this file crashed with ``AttributeError`` on
``f._use_kl_ducb`` the moment ``select_op`` walked past the ``swucb``
branch, regardless of which scheduler the test was actually exercising.
Restored alongside adding ``cusum_ucb``.
"""

from types import SimpleNamespace

import pytest

from fuzzer_tool.core.analyzers.analyzer_elo import BayesianEloTracker
from fuzzer_tool.core.rand_pool import RandPool
from fuzzer_tool.services.operators import OperatorEngine
from fuzzer_tool.services.report import _elo_ratings

# Fallback precedence, highest first. "random" is the terminal fallback (the
# chain's else-branch, represented by _rng.choice, not a scheduler).
_FALLBACK_PRECEDENCE = [
    "consolidated_v2",
    "consolidated_v1",
    "replicator",
    "mopt",
    "bandit",
    "exp3",
    "exp4",
    "eps_greedy",
    "hierarchical",
    "gp_ucb",
    "bo_gp_ucb",
    "cmaes",
    "contextual",
    "c2ucb",
    "ducb",
    "swucb",
    "kl_ducb",
    "kl_swucb",
    "cucb",
    "cusum_ucb",
    "ducb_auto",
    "ms_ucb",
    "scale_ucb",
    "moss",
    "bayes_ucb",
    "fpl",
    "successive_elim",
    "las_vegas",
    "round_robin",
    # Uniform random operator scheduler: signal-free baseline, same posture as
    # round_robin (real strategy, not a floor; reachable without --elo).
    # Pinned by test_regression_scheduler_fallback_precedence.
    "uniform",
]


class _FakeMC:
    """Stand-in for the MonteCarloScheduler: carries cem_fitted and a
    recording select_op (bandit dispatch calls f.mc.select_op)."""

    def __init__(self, cem_fitted: bool = False):
        self.cem_fitted = cem_fitted
        self.calls = 0

    def select_op(self, ops: list[str], prev_op=None) -> str:
        self.calls += 1
        return "op_bandit"


class _RecordingScheduler:
    """Fake scheduler that records consultations and returns a marker op."""

    def __init__(self, name: str):
        self.name = name
        self.calls = 0

    def select_op(self, ops: list[str]) -> str:
        self.calls += 1
        return f"op_{self.name}"


class _RecordingMopt(_RecordingScheduler):
    """MOpt's select_op returns (op, particle_id) — the chain unpacks it."""

    def select_op(self, ops: list[str]) -> tuple[str, int]:
        self.calls += 1
        return "op_mopt", 7


class _RecordingContextual(_RecordingScheduler):
    """LinUCB's select_op takes a second (context) argument — either a
    shared vector or a per-arm callable; the chain always passes a
    callable (OperatorEngine._context_vector)."""

    def select_op(self, ops: list[str], context) -> str:
        self.calls += 1
        assert callable(context), "contextual dispatch must pass a per-arm context callable"
        return "op_contextual"


class _RecordingC2UCB(_RecordingScheduler):
    """C2UCB's select_op has the same (ops, context) shape as LinUCB's —
    see op_c2ucb.py's module docstring: it delegates selection to an internal
    ContextualLinUCBScheduler entirely unchanged."""

    def select_op(self, ops: list[str], context) -> str:
        self.calls += 1
        assert callable(context), "c2ucb dispatch must pass a per-arm context callable"
        return "op_c2ucb"


class _FakeFuzzer:
    """Minimal fuzzer stand-in exposing exactly the attrs select_op() reads."""

    _SCHEDULER_ATTRS = {
        "consolidated_v2": ("_use_consolidated_v2", "_consolidated_v2"),
        "consolidated_v1": ("_use_consolidated_v1", "_consolidated_v1"),
        "replicator": ("_use_replicator", "_replicator"),
        "mopt": ("_use_mopt", "_mopt"),
        "exp3": ("_use_exp3", "_exp3"),
        "eps_greedy": ("_use_eps_greedy", "_eps_greedy"),
        "hierarchical": ("_use_hierarchical", "_hierarchical"),
        "gp_ucb": ("_use_gp_ucb", "_gp_ucb"),
        "bo_gp_ucb": ("_use_bo_gp_ucb", "_bo_gp_ucb"),
        "cmaes": ("_use_cmaes", "_cmaes"),
        "contextual": ("_use_contextual", "_contextual"),
        "c2ucb": ("_use_c2ucb", "_c2ucb"),
        "ducb": ("_use_ducb", "_ducb"),
        "swucb": ("_use_swucb", "_swucb"),
        "kl_ducb": ("_use_kl_ducb", "_kl_ducb"),
        "kl_swucb": ("_use_kl_swucb", "_kl_swucb"),
        "cucb": ("_use_cucb", "_cucb"),
        "cusum_ucb": ("_use_cusum_ucb", "_cusum_ucb"),
        "ducb_auto": ("_use_ducb_auto", "_ducb_auto"),
        "ms_ucb": ("_use_ms_ucb", "_ms_ucb"),
        "scale_ucb": ("_use_scale_ucb", "_scale_ucb"),
        "moss": ("_use_moss", "_moss"),
        "bayes_ucb": ("_use_bayes_ucb", "_bayes_ucb"),
        "fpl": ("_use_fpl", "_fpl"),
        "exp4": ("_use_exp4", "_exp4"),
        "successive_elim": ("_use_successive_elim", "_successive_elim"),
        "las_vegas": ("_use_las_vegas", "_las_vegas"),
        "round_robin": ("_use_round_robin", "_round_robin"),
        "uniform": ("_use_uniform", "_uniform"),
        # canary, op_katz, op_kuramoto, op_tang, gradient, whittle, corral,
        # tsallis, kalman_ts, gamma_poisson, ids, phe, exp3_ix, regret_matching, automaton,
        # ant_colony are deliberately absent from _FALLBACK_PRECEDENCE (see
        # operators.py) -- they still need entries here so
        # operator_strategy_pool()'s attribute read doesn't crash, but
        # `enable(...)` for them is never exercised by the precedence tests.
        "canary": ("_use_canary", "_canary"),
        "op_katz": ("_use_op_katz", "_op_katz"),
        "op_kuramoto": ("_use_op_kuramoto", "_op_kuramoto"),
        "op_tang": ("_use_op_tang", "_op_tang"),
        "op_kruskal_count": ("_use_op_kruskal_count", "_op_kruskal_count"),
        "op_firefly": ("_use_op_firefly", "_op_firefly"),
        "op_credit": ("_use_op_credit", "_op_credit"),
        "op_tpe": ("_use_op_tpe", "_op_tpe"),
        "op_strata": ("_use_op_strata", "_op_strata"),
        "op_stride": ("_use_op_stride", "_op_stride"),
        "op_p2c": ("_use_op_p2c", "_op_p2c"),
        "op_hrrn": ("_use_op_hrrn", "_op_hrrn"),
        "op_qlearn": ("_use_op_qlearn", "_op_qlearn"),
        "op_tabu": ("_use_op_tabu", "_op_tabu"),
        "op_hill_climb": ("_use_op_hill_climb", "_op_hill_climb"),
        "op_pair_cover": ("_use_op_pair_cover", "_op_pair_cover"),
        "op_good_turing": ("_use_op_good_turing", "_op_good_turing"),
        "op_genetic": ("_use_op_genetic", "_op_genetic"),
        "corral": ("_use_corral", "_corral"),
        "tsallis": ("_use_tsallis", "_tsallis"),
        "kalman_ts": ("_use_kalman_ts", "_kalman_ts"),
        "gamma_poisson": ("_use_gamma_poisson", "_gamma_poisson"),
        "ids": ("_use_ids", "_ids"),
        "phe": ("_use_phe", "_phe"),
        "exp3_ix": ("_use_exp3_ix", "_exp3_ix"),
        "regret_matching": ("_use_regret_matching", "_regret_matching"),
        "automaton": ("_use_automaton", "_automaton"),
        "ant_colony": ("_use_ant_colony", "_ant_colony"),
        "gradient": ("_use_gradient", "_gradient"),
        "reactive": ("_use_reactive", "_reactive"),
        "whittle": ("_use_whittle", "_whittle"),
        "fewa": ("_use_fewa", "_fewa"),
        "softmax": ("_use_softmax", "_softmax"),
        "topk": ("_use_topk", "_topk"),
    }

    def __init__(self):
        self._stall_recovery_active = False
        self._use_elo = False
        self._elo = None
        self._last_mopt_particles: list = []
        self._prev_bandit_op = None
        self._meta_strategy = None
        self._meta_strategy_cached = None
        self._meta_strategy_used: set[str] = set()
        self._rng = RandPool()
        self.mc = _FakeMC()
        self.mc_bandit = False
        self.mc_cem = False
        self._op_time_ema: dict = {}
        # invasion has no scheduler object of its own (unlike everything in
        # _SCHEDULER_ATTRS) -- it reads f.mc.bandit_stats() directly, gated
        # on _use_invasion and mc_bandit alone.
        self._use_invasion = False
        for flag, attr in self._SCHEDULER_ATTRS.values():
            setattr(self, flag, False)
            setattr(self, attr, None)

    def enable(self, name: str) -> _RecordingScheduler | _FakeMC:
        """Enable scheduler *name* and return a recording fake for it."""
        if name == "bandit":
            self.mc_bandit = True
            self.mc = _FakeMC()
            return self.mc
        fake: _RecordingScheduler
        if name == "mopt":
            fake = _RecordingMopt(name)
        elif name == "contextual":
            fake = _RecordingContextual(name)
        elif name == "c2ucb":
            fake = _RecordingC2UCB(name)
        else:
            fake = _RecordingScheduler(name)
        flag, attr = self._SCHEDULER_ATTRS[name]
        setattr(self, flag, True)
        setattr(self, attr, fake)
        return fake


class _RecordingRandPool:
    """Records random-fallback choices (RandPool uses __slots__, so it can't
    be monkeypatched in place)."""

    def __init__(self):
        self.choices: list[str] = []

    def choice(self, seq):
        self.choices.append("random")
        return seq[0]


class TestFallbackPrecedence:
    def test_highest_priority_enabled_wins(self):
        """Every scheduler enabled → only the first in precedence is consulted."""
        f = _FakeFuzzer()
        fakes = {name: f.enable(name) for name in _FALLBACK_PRECEDENCE}
        op = OperatorEngine(f).select_op(["bit_flip", "byte_flip"])
        first = _FALLBACK_PRECEDENCE[0]
        assert op == f"op_{first}"
        assert fakes[first].calls == 1
        for name, fake in fakes.items():
            if name != first:
                assert fake.calls == 0, f"{name} consulted despite {first} enabled"

    def test_v2_absent_falls_to_v1(self):
        """consolidated_v2 leads; without it consolidated_v1 selects."""
        f = _FakeFuzzer()
        fakes = {name: f.enable(name) for name in _FALLBACK_PRECEDENCE if name != "consolidated_v2"}
        assert OperatorEngine(f).select_op(["bit_flip", "byte_flip"]) == "op_consolidated_v1"
        assert fakes["consolidated_v1"].calls == 1
        assert fakes["replicator"].calls == 0

    def test_everything_but_consolidated_falls_to_replicator(self):
        """The pre-consolidated order is unchanged underneath it."""
        f = _FakeFuzzer()
        consolidated = ("consolidated_v1", "consolidated_v2")
        fakes = {name: f.enable(name) for name in _FALLBACK_PRECEDENCE if name not in consolidated}
        assert OperatorEngine(f).select_op(["bit_flip", "byte_flip"]) == "op_replicator"
        assert fakes["replicator"].calls == 1

    @pytest.mark.parametrize(
        ("enabled", "expected"),
        [
            (["replicator"], "replicator"),
            (["mopt"], "mopt"),
            (["bandit"], "bandit"),
            (["exp3"], "exp3"),
            (["eps_greedy"], "eps_greedy"),
            (["hierarchical"], "hierarchical"),
            (["gp_ucb"], "gp_ucb"),
            (["bo_gp_ucb"], "bo_gp_ucb"),
            (["contextual"], "contextual"),
            (["c2ucb"], "c2ucb"),
            # Prefix-off subsets: the first enabled in precedence order wins.
            (["gp_ucb", "exp3"], "exp3"),
            (["contextual", "gp_ucb"], "gp_ucb"),
            (["contextual", "exp3"], "exp3"),
            (["c2ucb", "contextual"], "contextual"),
            (["c2ucb", "gp_ucb"], "gp_ucb"),
            (["hierarchical", "bandit"], "bandit"),
            (["mopt", "replicator", "eps_greedy"], "replicator"),
            (
                [
                    "contextual",
                    "gp_ucb",
                    "hierarchical",
                    "eps_greedy",
                    "exp3",
                    "bandit",
                    "mopt",
                    "replicator",
                ],
                "replicator",
            ),
        ],
    )
    def test_precedence_order(self, enabled, expected):
        f = _FakeFuzzer()
        fakes = {name: f.enable(name) for name in enabled}
        op = OperatorEngine(f).select_op(["bit_flip"])
        assert op == f"op_{expected}"
        assert fakes[expected].calls == 1
        for name, fake in fakes.items():
            if name != expected:
                assert fake.calls == 0, f"{name} consulted before {expected}"

    def test_cem_alone_without_elo_falls_to_random(self):
        """cem is reachable only via Elo — with Elo off it must not be
        consulted and selection falls through to the random terminal."""
        f = _FakeFuzzer()
        f.mc_cem = True
        f.mc = _FakeMC(cem_fitted=True)
        pool = _RecordingRandPool()
        f._rng = pool
        op = OperatorEngine(f).select_op(["bit_flip", "byte_flip"])
        assert op == "bit_flip"
        assert f.mc.calls == 0, "cem consulted without Elo"
        assert pool.choices == ["random"]

    def test_mopt_particle_appended(self):
        """MOpt's (op, particle_id) tuple must be unpacked and the particle
        appended to _last_mopt_particles."""
        f = _FakeFuzzer()
        f.enable("mopt")
        op = OperatorEngine(f).select_op(["bit_flip"])
        assert op == "op_mopt"
        assert f._last_mopt_particles == [7]

    def test_module_precedence_is_the_one_pinned_here(self):
        """select_op resolves the no-Elo scheduler from
        operators._FALLBACK_PRECEDENCE (it used to be a second copy of the
        dispatch chain); this file's list is the pin, so they must agree."""
        from fuzzer_tool.services.operators import _FALLBACK_PRECEDENCE as module_order

        assert list(module_order) == _FALLBACK_PRECEDENCE


class TestOpSelector:
    """``f._op_selector`` names the scheduler that actually chose, in both
    modes, so the reward fan-out can tell a scheduler's own draws from
    another's."""

    def test_without_elo_names_the_precedence_winner(self):
        f = _FakeFuzzer()
        f.enable("exp3")
        f.enable("gp_ucb")
        OperatorEngine(f).select_op(["bit_flip"])
        assert f._op_selector == "exp3"

    def test_with_elo_names_the_elected_strategy(self):
        f = _FakeFuzzer()
        f.enable("exp3")
        f.enable("gp_ucb")
        f._use_elo = True
        f._elo = SimpleNamespace(select_strategy=lambda available: "gp_ucb")
        OperatorEngine(f).select_op(["bit_flip"])
        assert f._op_selector == "gp_ucb"

    def test_random_fallback_and_stall_name_nobody(self):
        f = _FakeFuzzer()
        f._op_selector = "exp3"
        OperatorEngine(f).select_op(["bit_flip"])
        assert f._op_selector is None
        f.enable("exp3")
        f._stall_recovery_active = True
        OperatorEngine(f).select_op(["bit_flip"])
        assert f._op_selector is None


class TestReportGroupSeparation:
    def test_ranking_report_separates_operator_and_seed_groups(self):
        """The strategy-ranking report must split plain-key operator
        strategies from seed_*-keyed seed strategies into separate blocks —
        operator strategy names must never appear in the seed block and vice
        versa (they are disjoint Elo keyspaces, not one group)."""
        elo = BayesianEloTracker(min_matches=1)
        # Operator-level match so the operator ranking section is non-empty.
        elo.record_round(["bit_flip", "byte_flip"], {"bit_flip"})
        # Strategy-level matches: one plain pair, one seed_*-keyed pair.
        elo.record_strategy_match("replicator", "bandit", 1.0)
        elo.record_strategy_match("seed_ga", "seed_pareto", 1.0)

        f = _FakeFuzzer()
        f._use_elo = True
        f._elo = elo
        f.mc = None  # skip the bandit-comparison section

        report = _elo_ratings(f)
        assert "Meta-scheduler operator strategies (Elo):" in report
        assert "Seed strategies (Elo):" in report
        op_block, seed_block = report.split("Seed strategies (Elo):")
        assert "replicator" in op_block and "bandit" in op_block
        assert "seed_ga" not in op_block and "seed_pareto" not in op_block
        assert "seed_ga" in seed_block and "seed_pareto" in seed_block
        assert "replicator" not in seed_block and "bandit" not in seed_block
