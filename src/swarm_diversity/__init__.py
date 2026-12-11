"""SwarmHetero v1.0: Self-Organizing Heterogeneous Swarming across Open-Weight LLM Families."""

from swarm_diversity.client import (
    BudgetExceededError,
    FatalAuthError,
    LLMResponse,
    OpenAICompatibleClient,
    OpenRouterClient,
)
from swarm_diversity.config import ALL_CONDITIONS, CONDITIONS_BY_ID, MODELS, SUITE_ID_MAP
from swarm_diversity.swarm import run_swarm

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
