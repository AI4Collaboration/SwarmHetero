"""Self-organizing blackboard swarm runner for ADRS Systems (4T) and AlphaEvolve Maths (16T)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

_OPENENDED_EVAL_CACHE: dict[tuple[str, str, bool, str], tuple[bool, float, float, float, str]] = {}

from swarm_diversity.adrs.evaluator import ADRS_SPECS, evaluate_adrs
from swarm_diversity.alphaevolve.evaluator import AE_SPECS, evaluate_alphaevolve
from swarm_diversity.blackboard import (
    INDEPENDENT_PROTOCOL_ADDON,
    SWARM_PROTOCOL_ADDON,
    compute_emergent_swarm_metrics,
    parse_swarm_metadata,
    render_blackboard,
)
from swarm_diversity.config import ConditionSpec
from swarm_diversity.metrics import extract_ast_features
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient


_BASE_SYSTEM = {
    "adrs": (
        "You are an autonomous distributed systems and database researcher solving an open-ended ADRS systems optimization problem. "
        "Optimize for both verified dev performance and strong generalization across unseen workloads/traces."
    ),
    "alphaevolve": (
        "You are an autonomous mathematician and scientific computing researcher solving an open-ended AlphaEvolve mathematical construction problem. "
        "Your `def construct(...)` function runs with up to ~5s wall-clock budget (use `time.perf_counter()` guards so you never timeout), "
        "must strictly satisfy every mathematical constraint, and must generalize cleanly to larger dimensions `n` (never hardcode coordinates for a single `n`)."
    ),
}


@dataclass
class SwarmStep:
    round_idx: int
    agent_idx: int
    model_short_id: str
    action: str
    parent_agents: list[int]
    raw_parents: str
    board_note: str
    code: str
    dev_valid: bool
    dev_score: float
    dev_elapsed_s: float
    error: str
    summary_line: str
    estimated_usd: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    finish_reason: str
    provider: str


@dataclass
class SwarmRunRecord:
    benchmark: str
    task_name: str
    domain: str
    condition_id: str
    k_families: int
    swarm_size: int
    mode: str
    roster: list[str]
    rounds: int
    total_calls: int
    total_usd: float
    wall_time_s: float
    best_dev_valid: bool
    best_dev_score: float
    sealed_valid: bool
    sealed_score: float
    best_agent_idx: int
    best_round_idx: int
    best_model: str
    best_code: str
    emergent: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_python(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return max(blocks, key=len).strip() if blocks else ""


async def run_single_openended_experiment(
    client: OpenRouterClient,
    benchmark: Literal["adrs", "alphaevolve"],
    task_name: str,
    cond: ConditionSpec,
    eval_sem: asyncio.Semaphore | None = None,
) -> SwarmRunRecord:
    t0 = time.perf_counter()
    spec = ADRS_SPECS[task_name] if benchmark == "adrs" else AE_SPECS[task_name]
    n_agents = len(cond.roster)
    temps = cond.get_temperatures()

    all_steps: list[SwarmStep] = []
    board_entries: list[dict[str, Any]] = []
    own_entries: list[list[dict[str, Any]]] = [[] for _ in range(n_agents)]
    global_best: SwarmStep | None = None
    loop = asyncio.get_running_loop()

    async def _eval(code: str, eval_sealed: bool = False) -> tuple[bool, float, float, float, str]:
        if not code.strip():
            return False, 0.0, 0.0, 0.0, "No code submitted (coordinate_only)"
        ck = (benchmark, task_name, eval_sealed, hashlib.sha256(code.encode("utf-8")).hexdigest()[:24])
        cached = _OPENENDED_EVAL_CACHE.get(ck)
        if cached is not None:
            return cached

        def _do() -> Any:
            if benchmark == "adrs":
                r = evaluate_adrs(task_name, code, eval_sealed=eval_sealed)
                return r.valid, r.dev_score, r.test_score, r.dev_elapsed_s, r.error
            r = evaluate_alphaevolve(task_name, code, eval_sealed=eval_sealed)
            return r.valid, r.dev_score, r.ood_score, r.dev_elapsed_s, r.error

        if eval_sem is not None:
            async with eval_sem:
                out = await loop.run_in_executor(None, _do)
        else:
            out = await loop.run_in_executor(None, _do)
        if len(_OPENENDED_EVAL_CACHE) < 4096:
            _OPENENDED_EVAL_CACHE[ck] = out
        return out

    for round_idx in range(1, cond.rounds + 1):
        jobs = []
        for a_idx in range(n_agents):
            if cond.mode == "blackboard":
                sys_p = _BASE_SYSTEM[benchmark] + SWARM_PROTOCOL_ADDON.format(
                    agent_idx=a_idx, n_agents=n_agents, max_idx=n_agents - 1, total_rounds=cond.rounds
                )
                board_view = render_blackboard(
                    board_entries, agent_idx=a_idx, score_key="dev_score", valid_key="dev_valid",
                    code_lang="python",
                    max_top_solutions=min(n_agents, 6),
                    max_recent_notes=max(12, 2 * n_agents),
                    max_code_chars=24000,
                )
            else:
                sys_p = _BASE_SYSTEM[benchmark] + INDEPENDENT_PROTOCOL_ADDON.format(total_rounds=cond.rounds)
                board_view = render_blackboard(
                    own_entries[a_idx], agent_idx=a_idx, score_key="dev_score", valid_key="dev_valid",
                    code_lang="python", max_top_solutions=2, max_recent_notes=12, max_code_chars=24000,
                )
            usr_p = (
                f"{spec.prompt_spec}\n\n{board_view}\n\n"
                f"Round {round_idx}/{cond.rounds} — Agent {a_idx}: Make your contribution now."
            )
            jobs.append(client.complete(cond.roster[a_idx], sys_p, usr_p, temperature=temps[a_idx], max_retries=3))

        resps: list[LLMResponse] = await asyncio.gather(*jobs)

        eval_jobs = []
        parsed_list = []
        for a_idx, resp in enumerate(resps):
            code = _extract_python(resp.content)
            meta = parse_swarm_metadata(resp.content, has_code=bool(code))
            parsed_list.append((a_idx, code, meta, resp))
            eval_jobs.append(_eval(code, eval_sealed=False))

        evals = await asyncio.gather(*eval_jobs)
        for (a_idx, code, meta, resp), (val, dsc, _, ddt, err) in zip(parsed_list, evals):
            step = SwarmStep(
                round_idx=round_idx,
                agent_idx=a_idx,
                model_short_id=cond.roster[a_idx],
                action=meta.action,
                parent_agents=meta.parent_agents,
                raw_parents=meta.raw_parents,
                board_note=meta.board_note,
                code=code,
                dev_valid=val,
                dev_score=dsc if (val and math.isfinite(dsc)) else 0.0,
                dev_elapsed_s=ddt,
                error=resp.error or err,
                summary_line=f"dt={ddt:.2f}s" if val else "",
                estimated_usd=resp.estimated_usd,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                latency_s=resp.latency_s,
                finish_reason=resp.finish_reason,
                provider=resp.provider,
            )
            all_steps.append(step)
            sdict = asdict(step)
            board_entries.append(sdict)
            own_entries[a_idx].append(sdict)
            if step.dev_valid and (global_best is None or step.dev_score > global_best.dev_score):
                global_best = step

    sealed_valid, sealed_score = False, 0.0
    if global_best is not None and global_best.dev_valid and global_best.code:
        sv, _, ssc, _, _ = await _eval(global_best.code, eval_sealed=True)
        sealed_valid = sv
        sealed_score = ssc if (sv and math.isfinite(ssc)) else 0.0

    step_dicts = [asdict(s) for s in all_steps]
    emergent = compute_emergent_swarm_metrics(
        roster=cond.roster,
        steps=step_dicts,
        code_feat_fn=extract_ast_features,
        valid_key="dev_valid",
        best_step=asdict(global_best) if global_best else None,
    )

    return SwarmRunRecord(
        benchmark=benchmark,
        task_name=task_name,
        domain=spec.domain,
        condition_id=cond.condition_id,
        k_families=cond.k_families,
        swarm_size=cond.swarm_size,
        mode=cond.mode,
        roster=list(cond.roster),
        rounds=cond.rounds,
        total_calls=len(all_steps),
        total_usd=sum(s.estimated_usd for s in all_steps),
        wall_time_s=time.perf_counter() - t0,
        best_dev_valid=bool(global_best and global_best.dev_valid),
        best_dev_score=global_best.dev_score if global_best else 0.0,
        sealed_valid=sealed_valid,
        sealed_score=sealed_score,
        best_agent_idx=global_best.agent_idx if global_best else -1,
        best_round_idx=global_best.round_idx if global_best else -1,
        best_model=global_best.model_short_id if global_best else "",
        best_code=global_best.code if global_best else "",
        emergent=emergent,
        steps=step_dicts,
    )
