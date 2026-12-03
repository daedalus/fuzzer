"""Operator-selection schedulers (bandit algorithms) and seed-selection schedulers."""

from fuzzer_tool.core.schedulers.op_ant_colony import AntColonyScheduler
from fuzzer_tool.core.schedulers.op_automaton import LearningAutomatonScheduler
from fuzzer_tool.core.schedulers.op_bayes_ucb import BayesUCBScheduler
from fuzzer_tool.core.schedulers.op_bo_gp_ucb import BOGPUCBScheduler
from fuzzer_tool.core.schedulers.op_c2ucb import C2UCBScheduler
from fuzzer_tool.core.schedulers.op_canary import CanaryScheduler
from fuzzer_tool.core.schedulers.op_cmaes import CMAESScheduler
from fuzzer_tool.core.schedulers.op_consolidated import ConsolidatedScheduler
from fuzzer_tool.core.schedulers.op_consolidated_v1 import ConsolidatedV1Scheduler
from fuzzer_tool.core.schedulers.op_consolidated_v2 import ConsolidatedV2Scheduler
from fuzzer_tool.core.schedulers.op_contextual import ContextualLinUCBScheduler
from fuzzer_tool.core.schedulers.op_corral import CorralScheduler
from fuzzer_tool.core.schedulers.op_cucb import CUCBScheduler
from fuzzer_tool.core.schedulers.op_cusum_ucb import CUSUM_UCBScheduler
from fuzzer_tool.core.schedulers.op_ducb import DUCBScheduler
from fuzzer_tool.core.schedulers.op_ducb_auto import AutoDUCBScheduler
from fuzzer_tool.core.schedulers.op_epsilon_greedy import EpsilonGreedyScheduler
from fuzzer_tool.core.schedulers.op_exp3 import Exp3Scheduler
from fuzzer_tool.core.schedulers.op_exp3_ix import EXP3IXScheduler
from fuzzer_tool.core.schedulers.op_exp4 import Exp4Scheduler
from fuzzer_tool.core.schedulers.op_fewa import FEWAScheduler
from fuzzer_tool.core.schedulers.op_fpl import FPLScheduler
from fuzzer_tool.core.schedulers.op_gamma_poisson import GammaPoissonScheduler
from fuzzer_tool.core.schedulers.op_gp_ucb import GPUCBScheduler
from fuzzer_tool.core.schedulers.op_gradient import GradientBanditScheduler
from fuzzer_tool.core.schedulers.op_hierarchical import HierarchicalBanditScheduler
from fuzzer_tool.core.schedulers.op_ids import IDSScheduler
from fuzzer_tool.core.schedulers.op_kalman_ts import KalmanTSScheduler
from fuzzer_tool.core.schedulers.op_kl_ducb import KL_DUCBScheduler
from fuzzer_tool.core.schedulers.op_kl_swucb import KL_SWUCBScheduler
from fuzzer_tool.core.schedulers.op_las_vegas import LasVegasScheduler
from fuzzer_tool.core.schedulers.op_monte_carlo import MonteCarloScheduler
from fuzzer_tool.core.schedulers.op_mopt import MOptScheduler
from fuzzer_tool.core.schedulers.op_moss import MOSSScheduler
from fuzzer_tool.core.schedulers.op_ms_ucb import MultiScaleUCBScheduler
from fuzzer_tool.core.schedulers.op_phe import PHEScheduler
from fuzzer_tool.core.schedulers.op_reactive import ReactiveGradientScheduler
from fuzzer_tool.core.schedulers.op_regret_matching import RegretMatchingScheduler
from fuzzer_tool.core.schedulers.op_replicator import ReplicatorScheduler
from fuzzer_tool.core.schedulers.op_round_robin import RoundRobinScheduler
from fuzzer_tool.core.schedulers.op_scale_ucb import ScaleUCBScheduler
from fuzzer_tool.core.schedulers.op_softmax import SoftmaxScheduler
from fuzzer_tool.core.schedulers.op_successive_elim import SuccessiveEliminationScheduler
from fuzzer_tool.core.schedulers.op_swucb import SWUCBScheduler
from fuzzer_tool.core.schedulers.op_topk import TopKScheduler
from fuzzer_tool.core.schedulers.op_tsallis import TsallisINFScheduler
from fuzzer_tool.core.schedulers.op_uniform import UniformScheduler
from fuzzer_tool.core.schedulers.op_whittle import WhittleIndexScheduler
from fuzzer_tool.core.schedulers.seed_canary import SeedCanaryScheduler
from fuzzer_tool.core.schedulers.seed_diverse import SeedDiverseScheduler
from fuzzer_tool.core.schedulers.seed_kruskal_count import KruskalCountSeedStrategy
from fuzzer_tool.core.schedulers.seed_mcts import AlphaBetaMCTSSeedScheduler, MCTSSeedScheduler
from fuzzer_tool.core.schedulers.seed_round_robin import SeedRoundRobinScheduler
from fuzzer_tool.core.schedulers.seed_tang import TangRecommendationScheduler
from fuzzer_tool.core.schedulers.seed_uniform import SeedUniformScheduler

__all__ = [
    "CorralScheduler",
    "TsallisINFScheduler",
    "KalmanTSScheduler",
    "GammaPoissonScheduler",
    "IDSScheduler",
    "PHEScheduler",
    "AntColonyScheduler",
    "LearningAutomatonScheduler",
    "RegretMatchingScheduler",
    "EXP3IXScheduler",
    "WhittleIndexScheduler",
    "FPLScheduler",
    "CMAESScheduler",
    "ConsolidatedScheduler",
    "ConsolidatedV1Scheduler",
    "ConsolidatedV2Scheduler",
    "C2UCBScheduler",
    "MonteCarloScheduler",
    "MOptScheduler",
    "MOSSScheduler",
    "BayesUCBScheduler",
    "ReplicatorScheduler",
    "Exp3Scheduler",
    "Exp4Scheduler",
    "EpsilonGreedyScheduler",
    "GradientBanditScheduler",
    "ReactiveGradientScheduler",
    "HierarchicalBanditScheduler",
    "LasVegasScheduler",
    "BOGPUCBScheduler",
    "GPUCBScheduler",
    "MCTSSeedScheduler",
    "AlphaBetaMCTSSeedScheduler",
    "ContextualLinUCBScheduler",
    "CUCBScheduler",
    "CUSUM_UCBScheduler",
    "FEWAScheduler",
    "DUCBScheduler",
    "SWUCBScheduler",
    "KL_DUCBScheduler",
    "KL_SWUCBScheduler",
    "AutoDUCBScheduler",
    "MultiScaleUCBScheduler",
    "ScaleUCBScheduler",
    "RoundRobinScheduler",
    "CanaryScheduler",
    "SuccessiveEliminationScheduler",
    "SoftmaxScheduler",
    "TopKScheduler",
    "TangRecommendationScheduler",
    "SeedCanaryScheduler",
    "SeedRoundRobinScheduler",
    "KruskalCountSeedStrategy",
    "UniformScheduler",
    "SeedUniformScheduler",
    "SeedDiverseScheduler",
]
