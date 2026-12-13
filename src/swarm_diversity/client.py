"""OpenAI-compatible client with one concurrency and spending limit per launch."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import msgspec

from swarm_diversity.config import DEFAULT_KEY_FILE, MODELS, ModelSpec

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_RE_RETRY_AFTER = re.compile(r"retry\s+after\s+(\d+(?:\.\d+)?)\s*s", flags=re.I)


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


def _reported_cache_tokens(usage: dict[str, Any], prompt_tokens: int) -> int | None:
    """Missing cache telemetry is not a measured miss. Ignore malformed optional fields."""
    details = usage.get("prompt_tokens_details")
    value = details.get("cached_tokens") if isinstance(details, dict) else None
    if value is None:
        value = usage.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) < 20:
        value = int(value)
    if type(value) is int and prompt_tokens > 0 and 0 <= value <= prompt_tokens:
        return value
    return None


def resolve_chat_completions_url(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    return f"{raw}/chat/completions" if re.search(r"/v\d+$", raw) else f"{raw}/v1/chat/completions"


def resolve_models_url(chat_url: str) -> str:
    return (chat_url[: -len("/chat/completions")] if chat_url.endswith("/chat/completions") else chat_url.rstrip("/")) + "/models"


def is_local_endpoint(url: str) -> bool:
    return urlsplit(url).hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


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


def load_api_key(chat_url: str | None = None) -> str:
    target = chat_url or resolve_chat_completions_url()
    router = urlsplit(target).hostname == "openrouter.ai"
    names = ("OPENAI_API_KEY", "OPENROUTER_API_KEY") if router else ("OPENAI_API_KEY",)
    for k in names:
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    for k in names:
        if value := os.environ.get(f"{k}_FILE", "").strip():
            return Path(value).read_text(encoding="utf-8").strip()
    if is_local_endpoint(target):
        return "EMPTY"
    if router:
        for p in (Path.home() / ".config/openrouter/key", DEFAULT_KEY_FILE):
            if p.is_file():
                return p.read_text(encoding="utf-8").strip()
    raise RuntimeError("API key not found. Set OPENAI_API_KEY (or OPENROUTER_API_KEY) and optional OPENAI_BASE_URL.")


class _AdaptiveLimiter:
    """AIMD concurrency controller: halves on 429, ramps +1 after 4 consecutive 200 OKs."""

    def __init__(self, max_limit: int, min_limit: int = 2) -> None:
        self.max_limit = max(1, int(max_limit))
        self.min_limit = max(1, min(int(min_limit), self.max_limit))
        self.current_limit = self.max_limit
        self._in_flight = 0
        self._ok_streak = 0
        self._cond = asyncio.Condition()

    async def acquire(self) -> None:
        async with self._cond:
            while self._in_flight >= self.current_limit:
                try:
                    await self._cond.wait()
                except asyncio.CancelledError:
                    # Pass on a wakeup if this waiter left before claiming its slot.
                    self._cond.notify()
                    raise
            self._in_flight += 1

    async def release(self) -> None:
        async with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight < self.current_limit:
                self._cond.notify()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, *exc):
        await self.release()

    async def on_success(self) -> None:
        async with self._cond:
            if self.current_limit < self.max_limit:
                self._ok_streak += 1
                if self._ok_streak >= 4:
                    self._ok_streak = 0
                    self.current_limit = min(self.max_limit, self.current_limit + 1)
                    self._cond.notify()

    async def on_rate_limit(self) -> None:
        async with self._cond:
            self._ok_streak = 0
            self.current_limit = max(self.min_limit, self.current_limit // 2)


class OpenRouterClient:
    """Universal OpenAI-compatible async client with AIMD concurrency and full auto-retry."""

    def __init__(
        self,
        max_concurrency: int | None = None,
        max_usd: float = 1200.0,
        timeout_s: float = 1200.0,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        max_calls: int | None = None,
        max_output_tokens: int | None = None,
        keep_reasoning: bool = True,
    ) -> None:
        self.chat_url = resolve_chat_completions_url(base_url)
        self.is_openrouter = urlsplit(self.chat_url).hostname == "openrouter.ai"
        if not math.isfinite(max_usd) or max_usd < 0 or (max_calls is not None and max_calls < 0):
            raise ValueError("Invalid budget")
        if max_output_tokens is not None and max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        self.max_calls = max_calls
        self.max_output_tokens = max_output_tokens
        self.keep_reasoning = keep_reasoning
        self._attempts = 0
        self._reserved = 0.0
        self._in_progress = 0
        self._tokens = 0
        self._prompt_tokens = 0
        self._cache_observed_tokens = 0
        self._cached_tokens = 0
        self._unknown_usage = 0
        self._abort: RuntimeError | None = None
        self._api_key = (api_key or load_api_key(self.chat_url)).strip()
        eff = max(1, int(max_concurrency if max_concurrency is not None else os.environ.get("SWARM_MAX_CONCURRENCY", "96")))
        self.max_concurrency = eff
        self._global_limiter = _AdaptiveLimiter(eff, min_limit=min(4, eff))

        unlimited = (not self.is_openrouter) or os.environ.get("SWARM_UNLIMITED_CONCURRENCY", "0") == "1"
        per_m = os.environ.get("SWARM_PER_MODEL_CONCURRENCY", "").strip()
        or_caps = {"glm": 12, "deepseek": 36, "kimi": 48, "nemotron": 64}
        self._model_limiters: dict[str, _AdaptiveLimiter] = {}
        for m in MODELS:
            em = os.environ.get(f"SWARM_CONCURRENCY_{m.upper()}", "").strip()
            cap = min(eff, max(1, int(em))) if em.isdigit() else (min(eff, max(1, int(per_m))) if per_m.isdigit() else (eff if unlimited else min(eff, or_caps.get(m, eff))))
            self._model_limiters[m] = _AdaptiveLimiter(cap, min_limit=min(2, cap))

        self._stagger_s = ({"glm": 0.40, "deepseek": 0.10, "kimi": 0.08, "nemotron": 0.05} if (self.is_openrouter and not unlimited) else {})
        self._dispatch_locks = {k: asyncio.Lock() for k in MODELS}
        self._last_dispatch: dict[str, float] = {}
        self._rl_until: dict[str, float] = {}
        self._rl_ts: dict[str, float] = {}
        self._rl_dir = Path("/tmp/swarm_rl_state")
        self._rl_dir.mkdir(parents=True, exist_ok=True)
        self._strip_stream_opts = False
        self._disable_stream = os.environ.get("SWARM_DISABLE_STREAMING", "0") == "1"
        self._max_usd, self._spent_usd, self._total_calls, self._rl_waits, self._err_retries = float(max_usd), 0.0, 0, 0, 0
        self._max_total_s = float(timeout_s)
        self._budget = asyncio.Condition()
        try:
            import h2  # noqa: F401
            use_h2 = True
        except ImportError:
            use_h2 = False
        self._client = httpx.AsyncClient(
            http2=use_h2,
            timeout=httpx.Timeout(connect=20.0, read=180.0, write=45.0, pool=60.0),
            limits=httpx.Limits(max_connections=max(eff * 2, 64), max_keepalive_connections=max(eff, 32), keepalive_expiry=120.0),
        )

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._api_key and self._api_key.upper() != "EMPTY":
            h["Authorization"] = f"Bearer {self._api_key}"
        if self.is_openrouter:
            h["X-Title"] = "swarm-hetero-v1"
        return h

    def stats(self) -> dict[str, Any]:
        observed = self._cache_observed_tokens
        hit_pct = round(100.0 * self._cached_tokens / observed, 1) if observed else None
        return {
            "attempts": self._attempts, "calls": self._total_calls, "usd": round(self._spent_usd, 6),
            "reported_tokens": self._tokens, "cached_tokens": self._cached_tokens, "cache_hit_pct": hit_pct,
            "prompt_tokens": self._prompt_tokens, "cache_observed_tokens": observed,
            "unknown_usage": self._unknown_usage, "rl_429": self._rl_waits, "retries": self._err_retries,
            "active_limit": self._global_limiter.current_limit,
        }

    async def preflight_check(self) -> None:
        try:
            r = await self._client.get(resolve_models_url(self.chat_url), headers=self._headers(), timeout=15.0)
            if r.status_code in (401, 403):
                raise FatalAuthError(f"Preflight auth failed (HTTP {r.status_code})")
        except FatalAuthError:
            raise
        except httpx.TransportError as exc:
            raise RuntimeError("Cannot reach API during preflight") from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    def _cooldown(self, m: str, set_wait: float | None = None) -> float:
        p = self._rl_dir / f".rl_until_{m}"
        now = time.time()
        if set_wait is not None:
            until = now + min(set_wait, 25.0)
            self._rl_until[m] = max(self._rl_until.get(m, 0.0), until)
            try:
                tmp = p.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(f"{until:.3f}", encoding="utf-8")
                os.replace(tmp, p)
            except Exception:
                pass
            return 0.0
        if now - self._rl_ts.get(m, 0.0) >= 0.5:
            self._rl_ts[m] = now
            try:
                if p.exists():
                    self._rl_until[m] = max(self._rl_until.get(m, 0.0), float(p.read_text(encoding="utf-8").strip()))
            except Exception:
                pass
        return min(max(0.0, self._rl_until.get(m, 0.0) - now), 30.0)

    def _retry_after(self, resp: httpx.Response, body: str, attempt: int) -> float:
        for h in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
            v = (resp.headers.get(h) or "").strip().rstrip("sS")
            if v.replace(".", "", 1).isdigit():
                return min(float(v), 45.0)
        m = _RE_RETRY_AFTER.search(body)
        return min(float(m.group(1)), 45.0) if m else min(1.5 * (1.45 ** attempt), 35.0)

    def _reasoning_cfg(self, spec: ModelSpec, override: dict | None, model_id: str) -> dict | None:
        eff = os.environ.get("SWARM_REASONING_EFFORT", "").strip().lower()
        if eff in ("off", "none", "false", "0"):
            return None
        if eff in ("low", "medium", "high"):
            return {"effort": eff}
        if eff:
            raise ValueError("SWARM_REASONING_EFFORT must be high, medium, low or off")
        return dict(override) if override is not None else (dict(spec.reasoning) if spec.reasoning else None)

    async def _send_once(self, payload: dict[str, Any], use_stream: bool, t0: float) -> tuple[int, httpx.Response, str, str, str, str, dict[str, Any], str]:
        if use_stream:
            async with self._client.stream("POST", self.chat_url, json=payload, headers=self._headers()) as resp:
                if resp.status_code != 200:
                    return resp.status_code, resp, (await resp.aread()).decode("utf-8", errors="ignore"), "", "", "", {}, ""
                c_parts, r_parts, finish, provider, usage, serr = [], [], "", "", {}, ""
                # _request enforces the whole-stream deadline via wait_for.
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:]
                    try:
                        ch = msgspec.json.decode(raw)
                    except msgspec.DecodeError:
                        if raw.strip() == "[DONE]":
                            break
                        continue
                    if not isinstance(ch, dict):
                        continue
                    if ch.get("error"):
                        serr = str(ch["error"])[:240]
                        break
                    provider = str(ch.get("provider") or provider)
                    usage = ch.get("usage") or usage
                    for item in ch.get("choices") or ():
                        finish = str(item.get("finish_reason") or finish)
                        d = item.get("delta") or {}
                        if d.get("content"):
                            c_parts.append(d["content"])
                        if self.keep_reasoning and (d.get("reasoning") or d.get("reasoning_content")):
                            r_parts.append(d.get("reasoning") or d.get("reasoning_content"))
                if not finish and not serr:
                    serr = "Stream closed without a finish reason"
                return 200, resp, serr, "".join(c_parts), "".join(r_parts), finish, usage, provider
        resp = await self._client.post(self.chat_url, json=payload, headers=self._headers())
        if resp.status_code != 200:
            return resp.status_code, resp, resp.text, "", "", "", {}, ""
        data = resp.json()
        if data.get("error"):
            return 200, resp, str(data["error"])[:240], "", "", "", data.get("usage") or {}, ""
        ch0 = (data.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or "") if self.keep_reasoning else ""
        return 200, resp, "", str(msg.get("content") or ""), reasoning, str(ch0.get("finish_reason") or ""), data.get("usage") or {}, str(data.get("provider") or "")

    async def _request(self, spec: ModelSpec, payload: dict[str, Any]):
        """Reserve before *each* POST, including retries. Never divide a cap across workers.

        The USD guard uses configured prices, UTF-8 byte length plus chat overhead
        and the maximum reply length. It cannot guarantee third-party billing.
        """
        prompt_bound = 64 + sum(len(m["content"].encode()) for m in payload["messages"])
        reserve = (prompt_bound * spec.input_usd_per_m + payload["max_tokens"] * spec.output_usd_per_m) / 1e6
        async with self._budget:
            while True:
                if not self._abort:
                    if self.max_calls is not None and self._attempts >= self.max_calls:
                        self._abort = BudgetExceededError(f"POST limit reached ({self.max_calls})")
                    elif self._spent_usd + reserve > self._max_usd:
                        self._abort = BudgetExceededError(f"Insufficient estimated USD for next request (${reserve:.4f})")
                if self._abort and not self._in_progress:
                    raise self._abort
                if not self._abort and self._spent_usd + self._reserved + reserve <= self._max_usd:
                    break
                # Let already-paid requests finish and save their replies before stopping.
                await self._budget.wait()
            self._reserved += reserve
            self._attempts += 1
            self._in_progress += 1

        charge = reserve  # Timeout, cancellation or missing usage: assume the full reservation.
        try:
            started = time.perf_counter()
            result = await asyncio.wait_for(
                self._send_once(payload, payload["stream"], started), timeout=self._max_total_s
            )
            status, _, body, _, _, _, usage, _ = result
            pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
            cached = _reported_cache_tokens(usage, pt)
            estimated = pt <= 0 or ct <= 0
            if 400 <= status < 500:
                charge = 0.0
            elif not estimated:
                self._tokens += pt + ct
                self._prompt_tokens += pt
                if cached is not None:
                    self._cache_observed_tokens += pt
                    self._cached_tokens += cached
                charge = (pt * spec.input_usd_per_m + ct * spec.output_usd_per_m) / 1e6
            else:
                self._unknown_usage += 1
            if status in (401, 403):
                self._abort = FatalAuthError(f"HTTP {status}: authentication or account access denied")
                raise self._abort
            if status == 200 and not body:
                self._total_calls += 1
            return result, charge, estimated, time.perf_counter() - started
        finally:
            async with self._budget:
                self._in_progress -= 1
                self._reserved = max(0.0, self._reserved - reserve) if self._in_progress else 0.0
                self._spent_usd += charge
                self._budget.notify_all()

    async def complete(
        self,
        model_short_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_retries: int = 3,
        reasoning_override: dict | None = None,
        max_tokens_override: int | None = None,
    ) -> LLMResponse:
        spec = MODELS[model_short_id]
        model_id = resolve_model_id(model_short_id)
        mlim = self._model_limiters[spec.short_id]
        err_n, rl_n, max_err, last_err = 0, 0, max(1, int(max_retries) + 1), ""
        use_stream = not self._disable_stream
        output_limit = min(spec.max_tokens, self.max_output_tokens or spec.max_tokens,
                           max_tokens_override or spec.max_tokens)

        while err_n < max_err and rl_n < 32:
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                "max_tokens": output_limit,
                "temperature": spec.temperature if temperature is None else temperature,
                "stream": use_stream,
            }
            if use_stream and not self._strip_stream_opts:
                payload["stream_options"] = {"include_usage": True}
            rcfg = self._reasoning_cfg(spec, reasoning_override, model_id)
            if rcfg is not None:
                payload["reasoning"] = rcfg

            t0 = time.perf_counter()
            try:
                cd = self._cooldown(spec.short_id)
                if cd > 0.05:
                    await asyncio.sleep(cd + random.uniform(0.1, 0.8))
                stag = self._stagger_s.get(spec.short_id, 0.0)
                if stag > 0.0:
                    async with self._dispatch_locks[spec.short_id]:
                        gap = stag - (time.perf_counter() - self._last_dispatch.get(spec.short_id, 0.0))
                        if gap > 0:
                            await asyncio.sleep(gap)
                        self._last_dispatch[spec.short_id] = time.perf_counter()

                async with mlim, self._global_limiter:
                    result, usd, estimated, latency = await self._request(spec, payload)
                status, resp, body, content, reasoning, finish, usage, provider = result
                if status == 429 or (status == 200 and body and ("429" in body or "rate limit" in body.lower())):
                    last_err, rl_n, self._rl_waits = f"HTTP 429: {body[:240]}", rl_n + 1, self._rl_waits + 1
                    await self._global_limiter.on_rate_limit()
                    await mlim.on_rate_limit()
                    w = self._retry_after(resp, body, rl_n) if status == 429 else 3.0
                    self._cooldown(spec.short_id, w + 0.5)
                    if rl_n == 32 or max_retries <= 0:
                        break
                    await asyncio.sleep(w + random.uniform(0.4, 2.5))
                    continue
                if status == 400:
                    low = body.lower()
                    if "stream_options" in payload and "stream_options" in low:
                        self._strip_stream_opts = True; err_n += 1; continue
                    if "stream" in low and use_stream:
                        use_stream = False; self._disable_stream = True; err_n += 1; continue
                    raise RequestRejectedError(f"{model_id}: HTTP 400; check model and requested decoding parameters")
                if status in (408, 409, 500, 502, 503, 504) or (520 <= status <= 529) or (status == 200 and body):
                    last_err, err_n, self._err_retries = f"HTTP {status}: {body[:240]}", err_n + 1, self._err_retries + 1
                    if err_n == max_err:
                        break
                    await asyncio.sleep(min(1.5 * (2 ** min(err_n, 5)), 45.0) + random.uniform(0.2, 2.0))
                    continue
                if status != 200:
                    raise RequestRejectedError(f"{model_id}: HTTP {status}")

                ptok, ctok = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                # Chat-only contributions are valid. Do not retry based on size,
                # formatting or verifier outcome: it changes the sampling budget.
                if not content.strip() and finish != "length":
                    last_err = f"Empty content (finish={finish})"
                    err_n += 1
                    if err_n < max_err:
                        self._err_retries += 1
                        await asyncio.sleep(min(1.5 * err_n, 12.0))
                    continue

                await self._global_limiter.on_success()
                await mlim.on_success()
                return LLMResponse(spec.short_id, model_id, content, reasoning, finish, ptok, ctok, rtok,
                                   usd, latency, provider, reasoning_effort=(rcfg or {}).get("effort"),
                                   usage_estimated=estimated, cached_tokens=_reported_cache_tokens(usage, ptok))
            except (asyncio.TimeoutError, httpx.TransportError, KeyError, ValueError) as exc:
                last_err, err_n, self._err_retries = f"{type(exc).__name__}: {exc}", err_n + 1, self._err_retries + 1
                if err_n >= max_err or (isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException))
                                         and (time.perf_counter() - t0) > 600.0 and err_n >= 3):
                    break
                await asyncio.sleep(min(1.5 * (2 ** min(err_n, 5)), 35.0) + random.uniform(0.2, 2.0))

        return LLMResponse(spec.short_id, model_id, "", "", "error", 0, 0, 0, 0.0, 0.0, "", last_err)


OpenAICompatibleClient = OpenRouterClient
