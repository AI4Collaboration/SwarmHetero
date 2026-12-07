"""Async OpenRouter client strictly enforcing the DeepSeek / Kimi / GLM OSS whitelist."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from swarm_diversity.config import DEFAULT_KEY_FILE, MODELS, ModelSpec

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_openrouter_api_key() -> str:
    key_file = os.environ.get("OPENROUTER_API_KEY_FILE")
    if key_file and Path(key_file).exists():
        return Path(key_file).read_text(encoding="utf-8").strip()
    env_key = os.environ.get("OPENROUTER_API_KEY")
    if env_key:
        return env_key.strip()
    if DEFAULT_KEY_FILE.exists():
        return DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        "OpenRouter API key not found. Set OPENROUTER_API_KEY_FILE or OPENROUTER_API_KEY."
    )


class BudgetExceededError(RuntimeError):
    pass


class OpenRouterClient:
    """Concurrent OpenRouter client with retries, strict model allowlist, and USD budget guard."""

    def __init__(
        self,
        max_concurrency: int = 12,
        max_usd: float = 35.0,
        timeout_s: float = 150.0,
    ) -> None:
        self._api_key = load_openrouter_api_key()
        self._sem = asyncio.Semaphore(max_concurrency)
        self._max_usd = max_usd
        self._spent_usd = 0.0
        self._total_calls = 0
        self._lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=20.0),
            limits=httpx.Limits(max_connections=max_concurrency + 8, max_keepalive_connections=max_concurrency),
        )

    @property
    def spent_usd(self) -> float:
        return self._spent_usd

    @property
    def total_calls(self) -> int:
        return self._total_calls

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        model_short_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_retries: int = 4,
        reasoning_override: dict | None = None,
        max_tokens_override: int | None = None,
    ) -> LLMResponse:
        if model_short_id not in MODELS:
            raise ValueError(
                f"Disallowed model '{model_short_id}'. Strictly allowed: {sorted(MODELS.keys())}"
            )
        spec: ModelSpec = MODELS[model_short_id]

        async with self._lock:
            if self._spent_usd >= self._max_usd:
                raise BudgetExceededError(
                    f"Budget cap reached: ${self._spent_usd:.2f} >= ${self._max_usd:.2f}"
                )

        temp = spec.temperature if temperature is None else temperature
        if reasoning_override is not None:
            reasoning_cfg = dict(reasoning_override)
        else:
            reasoning_cfg = dict(spec.reasoning) if spec.reasoning else None
        max_toks = spec.max_tokens if max_tokens_override is None else max_tokens_override

        last_err = ""
        for attempt in range(max_retries):
            payload: dict[str, Any] = {
                "model": spec.openrouter_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_toks,
                "temperature": temp,
            }
            if reasoning_cfg is not None:
                payload["reasoning"] = reasoning_cfg

            t0 = time.perf_counter()
            try:
                async with self._sem:
                    resp = await self._client.post(
                        OPENROUTER_URL,
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                            "X-Title": "swarm-diversity-algotune",
                        },
                    )
                dt = time.perf_counter() - t0

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                    await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                    continue

                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    return LLMResponse(
                        model_short_id=spec.short_id,
                        openrouter_id=spec.openrouter_id,
                        content="",
                        reasoning="",
                        finish_reason="http_error",
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        estimated_usd=0.0,
                        latency_s=dt,
                        provider="",
                        error=last_err,
                    )

                data = resp.json()
                choice = data["choices"][0]
                msg = choice.get("message", {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or ""
                finish = choice.get("finish_reason") or ""
                usage = data.get("usage", {}) or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                rtok = int(
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                )
                est_usd = (ptok * spec.input_usd_per_m + ctok * spec.output_usd_per_m) / 1e6
                provider = str(data.get("provider") or "")

                async with self._lock:
                    self._spent_usd += est_usd
                    self._total_calls += 1

                # Guard against rare reasoning-token exhaustion returning empty content
                if not content.strip() and finish == "length" and attempt + 1 < max_retries:
                    last_err = "Empty content due to reasoning length exhaustion; retrying with minimal effort"
                    if (reasoning_cfg or {}).get("enabled", True):
                        reasoning_cfg = {"effort": "minimal"}
                    continue

                return LLMResponse(
                    model_short_id=spec.short_id,
                    openrouter_id=spec.openrouter_id,
                    content=content,
                    reasoning=reasoning,
                    finish_reason=finish,
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    reasoning_tokens=rtok,
                    estimated_usd=est_usd,
                    latency_s=dt,
                    provider=provider,
                )
            except (httpx.TimeoutException, httpx.TransportError, KeyError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(2.0 * (2**attempt), 16.0))

        return LLMResponse(
            model_short_id=spec.short_id,
            openrouter_id=spec.openrouter_id,
            content="",
            reasoning="",
            finish_reason="error",
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            estimated_usd=0.0,
            latency_s=0.0,
            provider="",
            error=last_err,
        )
