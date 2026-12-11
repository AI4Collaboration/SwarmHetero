"""Self-contained benchmark evaluators & SwarmHetero adapters for ADRS, AlphaEvolve, AlgoTune, and ALE-Bench."""

from swarm_diversity.benchmarks.adrs import ADRS_4_TASKS, ADRSAdapter, ensure_adrs_cache, evaluate_adrs
from swarm_diversity.benchmarks.alebench import ALEBenchAdapter, ALEEvaluator, load_ale_problem
from swarm_diversity.benchmarks.algotune import AlgoTuneAdapter, evaluate_solver, load_algotune_task, verify_cython_toolchain
from swarm_diversity.benchmarks.alphaevolve import ALPHAEVOLVE_16_TASKS, AlphaEvolveAdapter, evaluate_alphaevolve

__all__ = [
    "ADRS_4_TASKS", "ADRSAdapter", "ensure_adrs_cache", "evaluate_adrs",
    "ALEBenchAdapter", "ALEEvaluator", "load_ale_problem",
    "AlgoTuneAdapter", "evaluate_solver", "load_algotune_task", "verify_cython_toolchain",
    "ALPHAEVOLVE_16_TASKS", "AlphaEvolveAdapter", "evaluate_alphaevolve",
]
