"""SwarmHetero v1.0: Self-Organizing Heterogeneous Swarming across Open-Weight LLM Families."""

from swarm_diversity.config import ALL_CONDITIONS, CONDITIONS_BY_ID, MODELS, SUITE_ID_MAP
from swarm_diversity.protocol import BudgetExceededError, FatalAuthError, LLMResponse

__all__ = [
    "ALL_CONDITIONS",
    "BudgetExceededError",
    "CONDITIONS_BY_ID",
    "FatalAuthError",
    "LLMResponse",
    "MODELS",
    "OpenAICompatibleClient",
    "OpenRouterClient",
    "SUITE_ID_MAP",
    "run_swarm",
]


def __getattr__(name: str):
    """Preserve the public API without importing NumPy or HTTPX for a preview."""
    if name == "run_swarm":
        from swarm_diversity.swarm import run_swarm
        return run_swarm
    if name in ("OpenAICompatibleClient", "OpenRouterClient"):
        from swarm_diversity import client
        return getattr(client, name)
    raise AttributeError(name)
