"""Async OpenRouter client strictly enforcing the DeepSeek / Kimi / GLM OSS whitelist."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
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
    env_key = os.environ.get("OPENROUTER_API_KEY")
    if env_key:
        return env_key.strip()
    key_file = os.environ.get("OPENROUTER_API_KEY_FILE")
    if key_file and Path(key_file).exists():
        return Path(key_file).read_text(encoding="utf-8").strip()
    home_key = Path.home() / ".config/openrouter/key"
    if home_key.exists():
        return home_key.read_text(encoding="utf-8").strip()
    if DEFAULT_KEY_FILE.exists():
        return DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        "OpenRouter API key not found. Set OPENROUTER_API_KEY or OPENROUTER_API_KEY_FILE."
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
        # Per-model concurrency caps prevent bursting past OpenRouter's 10M TPM reservation bucket
        self._model_sems: dict[str, asyncio.Semaphore] = {
            "glm": asyncio.Semaphore(min(max_concurrency, 14)),
            "deepseek": asyncio.Semaphore(min(max_concurrency, 28)),
            "kimi": asyncio.Semaphore(min(max_concurrency, 40)),
            "nemotron": asyncio.Semaphore(min(max_concurrency, 48)),
        }
        # Smooth dispatch stagger + non-blocking local/tmpfs 429 cooldown (zero synchronous FUSE I/O on event loop!)
        self._stagger_s: dict[str, float] = {"glm": 0.45, "deepseek": 0.15, "kimi": 0.10, "nemotron": 0.05}
        self._dispatch_locks: dict[str, asyncio.Lock] = {k: asyncio.Lock() for k in self._stagger_s}
        self._last_dispatch: dict[str, float] = {k: 0.0 for k in self._stagger_s}
        self._local_rl_until: dict[str, float] = {}
        self._rl_dir = Path("/tmp/swarm_rl_state")
        self._rl_dir.mkdir(parents=True, exist_ok=True)
        self._max_usd = max_usd
        self._spent_usd = 0.0
        self._total_calls = 0
        self._rl_waits = 0
        self._err_retries = 0
        self._lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=75.0, write=30.0, pool=30.0),
            limits=httpx.Limits(max_connections=max_concurrency + 16, max_keepalive_connections=max_concurrency),
        )
        self._max_total_s = max(float(timeout_s), 1080.0)

    def _shared_cooldown_remaining(self, model_key: str) -> float:
        now = time.time()
        rem = max(0.0, self._local_rl_until.get(model_key, 0.0) - now)
        p = self._rl_dir / f".rl_until_{model_key}"
        try:
            if p.exists():
                until = float(p.read_text(encoding="utf-8").strip())
                rem = max(rem, until - now)
        except Exception:
            pass
        return min(rem, 30.0)

    def _broadcast_cooldown(self, model_key: str, wait_s: float) -> None:
        until = time.time() + min(wait_s, 25.0)
        self._local_rl_until[model_key] = max(self._local_rl_until.get(model_key, 0.0), until)
        p = self._rl_dir / f".rl_until_{model_key}"
        tmp = self._rl_dir / f".rl_until_{model_key}.{os.getpid()}.tmp"
        try:
            tmp.write_text(f"{until:.3f}", encoding="utf-8")
            os.replace(tmp, p)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def stats(self) -> dict[str, Any]:
        return {
            "ok_calls": self._total_calls,
            "rl_429_waits": self._rl_waits,
            "err_retries": self._err_retries,
            "spent_usd": round(self._spent_usd, 3),
        }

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
        model_sem = self._model_sems.get(spec.short_id, self._sem)
        err_attempts = 0
        rate_limit_attempts = 0
        max_err_attempts = max(max_retries, 4)
        max_rl_attempts = 18

        while err_attempts < max_err_attempts and rate_limit_attempts < max_rl_attempts:
            payload: dict[str, Any] = {
                "model": spec.openrouter_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_toks,
                "temperature": temp,
                "stream": True,
            }
            if reasoning_cfg is not None:
                payload["reasoning"] = reasoning_cfg

            t0 = time.perf_counter()
            try:
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                finish = ""
                provider = ""
                usage: dict[str, Any] = {}
                stream_err = ""

                # Honor cross-VM shared 429 cooldown + smooth per-model dispatch stagger
                cd = self._shared_cooldown_remaining(spec.short_id)
                if cd > 0.05:
                    await asyncio.sleep(cd + random.uniform(0.1, 0.8))
                dlock = self._dispatch_locks.get(spec.short_id)
                if dlock is not None:
                    async with dlock:
                        now = time.perf_counter()
                        gap = self._stagger_s.get(spec.short_id, 0.05) - (now - self._last_dispatch.get(spec.short_id, 0.0))
                        if gap > 0:
                            await asyncio.sleep(gap)
                        self._last_dispatch[spec.short_id] = time.perf_counter()

                async with self._sem, model_sem:
                    t0 = time.perf_counter()
                    async with self._client.stream(
                        "POST",
                        OPENROUTER_URL,
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                            "X-Title": "swarm-diversity-algotune",
                        },
                    ) as resp:
                        if resp.status_code == 429:
                            body = (await resp.aread()).decode("utf-8", errors="ignore")
                            last_err = f"HTTP 429: {body[:240]}"
                            rate_limit_attempts += 1
                            self._rl_waits += 1
                            ra_hdr = resp.headers.get("retry-after") or ""
                            m_ra = re.search(r"retry\s+after\s+(\d+(?:\.\d+)?)\s*s", body, flags=re.I)
                            base_wait = float(ra_hdr) if ra_hdr.replace(".", "", 1).isdigit() else (
                                float(m_ra.group(1)) if m_ra else min(2.0 * (1.5 ** rate_limit_attempts), 30.0)
                            )
                            self._broadcast_cooldown(spec.short_id, base_wait + 0.5)
                            await asyncio.sleep(min(base_wait, 30.0) + random.uniform(0.5, 3.0))
                            continue

                        if resp.status_code in (500, 502, 503, 504):
                            body = (await resp.aread()).decode("utf-8", errors="ignore")
                            last_err = f"HTTP {resp.status_code}: {body[:240]}"
                            err_attempts += 1
                            self._err_retries += 1
                            await asyncio.sleep(min(2.0 * (2**err_attempts), 20.0) + random.uniform(0.2, 1.5))
                            continue

                        if resp.status_code != 200:
                            body = (await resp.aread()).decode("utf-8", errors="ignore")
                            last_err = f"HTTP {resp.status_code}: {body[:300]}"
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
                                latency_s=time.perf_counter() - t0,
                                provider="",
                                error=last_err,
                            )

                        async for line in resp.aiter_lines():
                            if time.perf_counter() - t0 > self._max_total_s:
                                raise httpx.ReadTimeout(f"Exceeded max stream duration {self._max_total_s:.0f}s")
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data: "):
                                continue
                            raw_data = line[6:].strip()
                            if raw_data == "[DONE]":
                                break
                            chunk = json.loads(raw_data)
                            if "error" in chunk and chunk["error"]:
                                stream_err = str(chunk["error"])[:240]
                                break
                            if chunk.get("provider"):
                                provider = str(chunk["provider"])
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            for ch in chunk.get("choices") or ():
                                if ch.get("finish_reason"):
                                    finish = str(ch["finish_reason"])
                                delta = ch.get("delta") or {}
                                if delta.get("content"):
                                    content_parts.append(delta["content"])
                                if delta.get("reasoning"):
                                    reasoning_parts.append(delta["reasoning"])

                dt = time.perf_counter() - t0
                if stream_err:
                    last_err = f"Stream error: {stream_err}"
                    if "429" in stream_err or "rate limit" in stream_err.lower():
                        rate_limit_attempts += 1
                        await asyncio.sleep(3.0 + random.uniform(0.5, 3.0))
                    else:
                        err_attempts += 1
                        await asyncio.sleep(min(2.0 * (2**err_attempts), 16.0))
                    continue

                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                rtok = int(
                    (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                )
                est_usd = (ptok * spec.input_usd_per_m + ctok * spec.output_usd_per_m) / 1e6

                async with self._lock:
                    self._spent_usd += est_usd
                    self._total_calls += 1

                # Model-agnostic transport integrity guard: retry empty-content drops (finish != length)
                # or upstream stripped payloads (keeps reasoning effort strictly at uniform effort=high)
                non_reason_toks = max(0, ctok - rtok)
                if err_attempts + 1 < max_err_attempts:
                    if not content.strip() and finish != "length":
                        last_err = f"Empty content (finish={finish}, ctok={ctok}, rtok={rtok}); retrying"
                        err_attempts += 1
                        await asyncio.sleep(1.5 * err_attempts)
                        continue
                    if non_reason_toks >= 800 and len(content) < 600 and "```" not in content:
                        last_err = f"Truncated/stripped upstream content (len={len(content)} vs {non_reason_toks} toks); retrying"
                        err_attempts += 1
                        await asyncio.sleep(1.5 * err_attempts)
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
                err_attempts += 1
                if isinstance(exc, httpx.TimeoutException) and (time.perf_counter() - t0) > 400.0 and err_attempts >= 2:
                    break
                await asyncio.sleep(min(2.0 * (2**err_attempts), 16.0) + random.uniform(0.2, 1.5))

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
