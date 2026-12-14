"""Shared request settings and checkpoint schema. No HTTP transport is needed to plan a study."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

from swarm_diversity.config import MODELS

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class LLMResponse:
    model_short_id: str
    openrouter_id: str
    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    estimated_usd: float
    latency_s: float
    provider: str
    error: str = ""
    reasoning_effort: str | None = None
    usage_estimated: bool = False
    cached_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetExceededError(RuntimeError):
    pass


class FatalAuthError(RuntimeError):
    """Raised on HTTP 401/403 so runners fail fast without writing zero-score records."""


class RequestRejectedError(RuntimeError):
    """Do not retry unsupported model settings as if they were transport errors."""


def resolve_chat_completions_url(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    return f"{raw}/chat/completions" if re.search(r"/v\d+$", raw) else f"{raw}/v1/chat/completions"


def resolve_model_id(short_id: str) -> str:
    raw = os.environ.get("SWARM_MODELS_JSON", "").strip()
    if raw:
        try:
            m = json.loads(raw)
            if isinstance(m, dict) and str(m.get(short_id, "")).strip():
                return str(m[short_id]).strip()
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid SWARM_MODELS_JSON") from exc
    return os.environ.get(f"SWARM_MODEL_{short_id.upper()}", "").strip() or MODELS[short_id].openrouter_id
