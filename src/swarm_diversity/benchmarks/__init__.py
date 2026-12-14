"""Self-contained benchmark evaluators & SwarmHetero adapters for ADRS, AlphaEvolve, AlgoTune, and ALE-Bench."""

from importlib import import_module

from swarm_diversity.config import ADRS_4_TASKS, ALPHAEVOLVE_16_TASKS

_EXPORTS = {
    "adrs": ("ADRSAdapter", "ensure_adrs_cache", "evaluate_adrs"),
    "alebench": ("ALEBenchAdapter", "ALEEvaluator", "load_ale_problem"),
    "algotune": ("AlgoTuneAdapter", "evaluate_solver", "load_algotune_task", "verify_cython_toolchain"),
    "alphaevolve": ("AlphaEvolveAdapter", "evaluate_alphaevolve"),
}
__all__ = ["ADRS_4_TASKS", "ALPHAEVOLVE_16_TASKS", *(name for names in _EXPORTS.values() for name in names)]


def __getattr__(name: str):
    """Do not initialize other benchmarks' pools when importing a single evaluator."""
    for module, exports in _EXPORTS.items():
        if name in exports:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)
