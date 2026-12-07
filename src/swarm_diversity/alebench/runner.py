"""Unified 12-call swarm runner for ALE-Bench (C++20) across all collaboration topologies."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from swarm_diversity.alebench.data import ALEProblem, load_ale_problem
from swarm_diversity.alebench.evaluator import ALEEvalResult, ALEEvaluator, extract_cpp_code
from swarm_diversity.alebench.profiles import (
    ALE_DISCUSS_SYSTEM,
    ALE_REBUTTAL_SYSTEM,
    ALEProfile,
    get_ale_profiles,
)
from swarm_diversity.config import ConditionSpec
from swarm_diversity.metrics import (
    effective_channel_count,
    extract_text_features,
    shannon_entropy_bits,
)
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient


@dataclass
class ALEStepRecord:
    round_idx: int
    agent_idx: int
    model_short_id: str
    role_id: str
    step_type: str  # "code" | "critique" | "rebuttal"
    strategy_text: str
    code: str
    compiled: bool
    pub_all_ac: bool
    pub_ac_count: int
    pub_n_cases: int
    pub_overall_score: int
    pub_mean_ac_score: float
    pub_mean_elapsed_s: float
    pub_max_elapsed_s: float
    error: str
    probe_text: str
    estimated_usd: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    finish_reason: str
    provider: str


@dataclass
class ALERunRecord:
    benchmark: str
    problem_id: str
    is_lite: bool
    problem_type: str
    score_type: str
    condition_id: str
    weight_level: str
    harness_level: str
    topology: str
    roster: list[str]
    rounds: int
    total_calls: int
    total_usd: float
    wall_time_s: float
    best_pub_ac: int
    best_pub_n: int
    best_pub_score: int
    best_pub_mean_ac: float
    best_agent_idx: int
    best_round_idx: int
    best_model: str
    best_code: str
    priv_compiled: bool
    priv_all_ac: bool
    priv_ac_count: int
    priv_n_cases: int
    priv_overall_score: int
    priv_rank: int
    priv_performance: int  # Official AtCoder Human Elo Performance Rating
    priv_human_pct: float  # % of human contestants beaten
    priv_norm_top1: float  # score / human #1 score
    priv_p10_ratio: float  # worst-decile robustness
    priv_mean_elapsed_s: float
    diversity: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_cpp_features(code: str) -> Counter[str]:
    """Structural C++20 feature bag for label-free Effective Channel Count K*."""
    feats: Counter[str] = Counter()
    if not code.strip():
        return feats
    keywords = [
        "for", "while", "if", "else", "switch", "struct", "class", "template",
        "vector", "array", "priority_queue", "queue", "deque", "set", "unordered_set",
        "map", "unordered_map", "bitset", "pair", "tuple", "sort", "nth_element",
        "mt19937", "xorshift", "exp", "log", "sqrt", "chrono", "steady_clock",
        "dp", "beam", "anneal", "temp", "delta", "bfs", "dfs", "dijkstra", "flow",
        "greedy", "swap", "reverse", "shuffle", "flush", "inline", "constexpr",
    ]
    low = code.lower()
    for kw in keywords:
        cnt = len(re.findall(rf"\b{re.escape(kw)}\b", low))
        if cnt:
            feats[f"KW:{kw}"] += min(cnt, 20)
    # Tokenize identifiers/calls for structural richness
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code)
    for a, b in zip(toks[:400], toks[1:400]):
        feats[f"BG:{a}->{b}"] += 1
    return feats


def _extract_strategy(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"STRATEGY\s*:\s*(.*?)(?:```|$)", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()[:500]
    return text.split("```")[0].strip()[:400]


def _pub_rank_key(step: ALEStepRecord, score_type: str) -> tuple[int, int, float]:
    """Higher tuple is strictly better on public_lite (prioritizes AC count, then objective direction)."""
    if not step.compiled or step.pub_ac_count <= 0:
        return (0, 0, -1e18)
    all_ac_flag = 1 if step.pub_all_ac else 0
    if score_type == "minimize":
        # Lower positive score is better
        obj = -step.pub_mean_ac_score if step.pub_mean_ac_score > 0 else -1e18
    else:
        obj = step.pub_mean_ac_score
    return (all_ac_flag, step.pub_ac_count, obj)


def _is_better_pub(cand: ALEStepRecord, inc: ALEStepRecord | None, score_type: str) -> bool:
    if not cand.compiled or cand.pub_ac_count <= 0:
        return False
    if inc is None or not inc.compiled or inc.pub_ac_count <= 0:
        return True
    return _pub_rank_key(cand, score_type) > _pub_rank_key(inc, score_type)


def _fmt_step_brief(s: ALEStepRecord, score_type: str, max_code_chars: int = 2600) -> str:
    if not s.compiled:
        status = f"COMPILE_ERROR: {s.error[:180]}"
    else:
        status = (
            f"AC={s.pub_ac_count}/{s.pub_n_cases} | mean_AC_score={s.pub_mean_ac_score:.1f} ({score_type}) "
            f"| max_t={s.pub_max_elapsed_s*1000:.0f}ms"
        )
    parts = [
        f"[Round {s.round_idx} | Agent {s.agent_idx} ({s.role_id}) | {status}]",
        f"Strategy: {s.strategy_text[:280]}",
        f"```cpp\n{s.code[:max_code_chars]}\n```",
    ]
    if s.probe_text:
        parts.append(s.probe_text[:650])
    return "\n".join(parts)


def _build_problem_header(prob: ALEProblem) -> str:
    stmt = prob.statement_en
    if len(stmt) > 6500:
        stmt = stmt[:6500] + "\n...[statement truncated for context budget]..."
    parts = [
        f"=== ALE-Bench Problem: {prob.problem_id} — {prob.title} ===",
        f"Type: {prob.problem_type.upper()} | Objective: {prob.score_type.upper()} score | Time Limit: {prob.time_limit:.1f}s | Memory Limit: {prob.memory_limit // (1024*1024)} MiB",
        "",
        stmt,
    ]
    if prob.example_input:
        parts.append(f"\n--- Example Input (prefix) ---\n{prob.example_input[:600]}")
    if prob.example_output:
        parts.append(f"\n--- Example Output (prefix) ---\n{prob.example_output[:400]}")
    return "\n".join(parts)


def _build_code_prompt(
    problem_header: str,
    input_probe: str,
    profile: ALEProfile,
    prob: ALEProblem,
    round_idx: int,
    own_history: list[ALEStepRecord],
    peer_steps: list[ALEStepRecord],
    discussion_notes: list[str],
    shared_best: ALEStepRecord | None,
) -> str:
    parts = [problem_header]
    if profile.diagnostic_tool == "input_structure_probe" and input_probe:
        parts.append("\n" + input_probe)

    if own_history:
        parts.append("\n=== YOUR PREVIOUS ATTEMPT ===")
        parts.append(_fmt_step_brief(own_history[-1], prob.score_type, max_code_chars=2600))

    if shared_best is not None:
        parts.append("\n=== CURRENT GLOBAL BEST C++20 SOLUTION (improve on this!) ===")
        parts.append(_fmt_step_brief(shared_best, prob.score_type, max_code_chars=3200))

    if peer_steps:
        parts.append("\n=== PEER ENGINEERS' BEST CANDIDATES ===")
        for ps in peer_steps:
            parts.append(_fmt_step_brief(ps, prob.score_type, max_code_chars=2200))

    if discussion_notes:
        parts.append("\n=== MULTI-ENGINEER PEER REVIEW / CONSENSUS BLUEPRINT ===")
        for i, note in enumerate(discussion_notes):
            parts.append(f"--- Peer Review {i} ---\n{note[:1100]}")

    parts.append(
        f"\nRound {round_idx}: Write an improved, self-contained C++20 solution optimizing the {prob.score_type.upper()} objective "
        f"with 100% AC reliability and strict chrono time control (<= {0.88 * prob.time_limit:.2f}s). "
        "Include `STRATEGY:` followed by ONE complete ```cpp code block."
    )
    return "\n".join(parts)


# Calibrated non-truncating reasoning/token overrides for ALE-Bench C++20 prompts
_ALE_CALL_OVERRIDES: dict[str, tuple[dict, int]] = {
    "deepseek": ({"enabled": False}, 16384),
    "kimi": ({"max_tokens": 4096}, 16384),
    "glm": ({"effort": "minimal"}, 16384),
}


def _ale_complete(
    client: OpenRouterClient,
    model_id: str,
    sys_p: str,
    usr_p: str,
    temperature: float,
) -> Any:
    rcfg, mt = _ALE_CALL_OVERRIDES[model_id]
    return client.complete(
        model_id,
        sys_p,
        usr_p,
        temperature=temperature,
        max_retries=2,
        reasoning_override=rcfg,
        max_tokens_override=mt,
    )


async def run_single_ale_experiment(
    client: OpenRouterClient,
    problem_id: str,
    cond: ConditionSpec,
    prob: ALEProblem | None = None,
    pub_eval_sem: asyncio.Semaphore | None = None,
    priv_eval_sem: asyncio.Semaphore | None = None,
) -> ALERunRecord:
    t0 = time.perf_counter()
    p = prob if prob is not None else load_ale_problem(problem_id)
    ev = ALEEvaluator(p, n_cores=4)
    profiles = get_ale_profiles(cond.harness_level)
    prob_header = _build_problem_header(p)
    input_probe = ev.build_input_structure_probe()

    all_steps: list[ALEStepRecord] = []
    own_histories: list[list[ALEStepRecord]] = [[], [], []]
    agent_best: list[ALEStepRecord | None] = [None, None, None]
    global_best: ALEStepRecord | None = None
    critique_notes: list[str] = []
    rebuttal_notes: list[str] = []

    loop = asyncio.get_running_loop()

    async def _eval_pub(code: str, probe_mode: str) -> ALEEvalResult:
        if pub_eval_sem is not None:
            async with pub_eval_sem:
                return await loop.run_in_executor(None, lambda: ev.evaluate_public(code, probe_mode=probe_mode))
        return await loop.run_in_executor(None, lambda: ev.evaluate_public(code, probe_mode=probe_mode))

    async def _eval_priv(code: str) -> ALEEvalResult:
        if priv_eval_sem is not None:
            async with priv_eval_sem:
                return await loop.run_in_executor(None, lambda: ev.evaluate_private(code))
        return await loop.run_in_executor(None, lambda: ev.evaluate_private(code))

    async def _run_code_round(round_idx: int, mode: str) -> None:
        nonlocal global_best
        prompts = []
        for a_idx in range(3):
            prof = profiles[a_idx]
            peers: list[ALEStepRecord] = []
            s_best: ALEStepRecord | None = None
            notes: list[str] = []
            if mode == "island_crossover" and round_idx >= 3:
                peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
            elif mode == "shared_pool" and round_idx >= 2:
                s_best = global_best
            elif mode == "discuss_post":
                peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
                notes = critique_notes
            elif mode == "debate_post":
                peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
                notes = rebuttal_notes

            uprompt = _build_code_prompt(
                problem_header=prob_header,
                input_probe=input_probe,
                profile=prof,
                prob=p,
                round_idx=round_idx,
                own_history=own_histories[a_idx],
                peer_steps=peers,
                discussion_notes=notes,
                shared_best=s_best,
            )
            prompts.append((a_idx, cond.roster[a_idx], prof.system_prompt, uprompt, cond.temperatures[a_idx]))

        resps: list[LLMResponse] = await asyncio.gather(
            *[_ale_complete(client, mid, sys_p, usr_p, t) for (_, mid, sys_p, usr_p, t) in prompts]
        )

        eval_jobs = []
        parsed = []
        for (a_idx, mid, _, _, _), resp in zip(prompts, resps):
            code = extract_cpp_code(resp.content)
            strat = _extract_strategy(resp.content)
            pmode = profiles[a_idx].diagnostic_tool if profiles[a_idx].diagnostic_tool in ("timing_budget_probe", "seed_forensics_probe") else ""
            parsed.append((a_idx, code, strat, resp))
            eval_jobs.append(_eval_pub(code, pmode))

        evals: list[ALEEvalResult] = await asyncio.gather(*eval_jobs)
        for (a_idx, code, strat, resp), res in zip(parsed, evals):
            err_msg = res.compile_error or resp.error
            if not err_msg and res.compiled and not res.all_ac:
                bad_c = [c for c in res.cases if not c.ac]
                if bad_c:
                    err_msg = f"{bad_c[0].verdict}: {bad_c[0].message}"
            rec = ALEStepRecord(
                round_idx=round_idx,
                agent_idx=a_idx,
                model_short_id=cond.roster[a_idx],
                role_id=profiles[a_idx].role_id,
                step_type="code",
                strategy_text=strat,
                code=code,
                compiled=res.compiled,
                pub_all_ac=res.all_ac,
                pub_ac_count=res.ac_count,
                pub_n_cases=res.n_cases,
                pub_overall_score=res.overall_score,
                pub_mean_ac_score=res.mean_ac_score,
                pub_mean_elapsed_s=res.mean_elapsed_s,
                pub_max_elapsed_s=res.max_elapsed_s,
                error=err_msg[:260],
                probe_text=res.probe_text,
                estimated_usd=resp.estimated_usd,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                latency_s=resp.latency_s,
                finish_reason=resp.finish_reason,
                provider=resp.provider,
            )
            all_steps.append(rec)
            own_histories[a_idx].append(rec)
            if _is_better_pub(rec, agent_best[a_idx], p.score_type):
                agent_best[a_idx] = rec
            if _is_better_pub(rec, global_best, p.score_type):
                global_best = rec

    async def _run_talk_round(round_idx: int, step_type: str) -> list[str]:
        sys_p = ALE_DISCUSS_SYSTEM if step_type == "critique" else ALE_REBUTTAL_SYSTEM
        latest_by_agent = {}
        for s in all_steps:
            if s.step_type == "code":
                latest_by_agent[s.agent_idx] = s
        jobs = []
        for a_idx in range(3):
            prof = profiles[a_idx]
            parts = [prob_header]
            if prof.diagnostic_tool == "input_structure_probe":
                parts.append("\n" + input_probe)
            parts.append("\n=== ALL ENGINEERS' ROUND-1 CANDIDATES & PUBLIC DIAGNOSTICS ===")
            for j in range(3):
                if j in latest_by_agent:
                    parts.append(_fmt_step_brief(latest_by_agent[j], p.score_type, max_code_chars=2200))
            if step_type == "rebuttal" and critique_notes:
                parts.append("\n=== ROUND-1 PEER CRITIQUES ===")
                for j, cn in enumerate(critique_notes):
                    parts.append(f"--- Engineer {j} ({profiles[j].role_name}) Critique ---\n{cn[:1000]}")
            parts.append(f"\nYour role: {prof.role_name}. Write your structured {step_type} now.")
            jobs.append(_ale_complete(client, cond.roster[a_idx], sys_p, "\n".join(parts), cond.temperatures[a_idx]))

        resps: list[LLMResponse] = await asyncio.gather(*jobs)
        notes_out: list[str] = []
        for a_idx, resp in enumerate(resps):
            txt = (resp.content or "").strip()
            notes_out.append(txt)
            all_steps.append(
                ALEStepRecord(
                    round_idx=round_idx,
                    agent_idx=a_idx,
                    model_short_id=cond.roster[a_idx],
                    role_id=profiles[a_idx].role_id,
                    step_type=step_type,
                    strategy_text=txt[:500],
                    code="",
                    compiled=False,
                    pub_all_ac=False,
                    pub_ac_count=0,
                    pub_n_cases=len(p.pub_case_files),
                    pub_overall_score=0,
                    pub_mean_ac_score=0.0,
                    pub_mean_elapsed_s=0.0,
                    pub_max_elapsed_s=0.0,
                    error=resp.error,
                    probe_text="",
                    estimated_usd=resp.estimated_usd,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    reasoning_tokens=resp.reasoning_tokens,
                    latency_s=resp.latency_s,
                    finish_reason=resp.finish_reason,
                    provider=resp.provider,
                )
            )
        return notes_out

    # Execute strictly 12 LLM calls matching topology
    if cond.topology == "isolated":
        for r in range(1, cond.rounds + 1):
            await _run_code_round(r, "isolated")
    elif cond.topology == "island_crossover":
        for r in range(1, cond.rounds + 1):
            await _run_code_round(r, "island_crossover")
    elif cond.topology == "shared_pool":
        for r in range(1, cond.rounds + 1):
            await _run_code_round(r, "shared_pool")
    elif cond.topology == "discuss_critique":
        await _run_code_round(1, "isolated")
        critique_notes = await _run_talk_round(2, "critique")
        await _run_code_round(3, "discuss_post")
        await _run_code_round(4, "discuss_post")
    elif cond.topology == "debate_2round":
        await _run_code_round(1, "isolated")
        critique_notes = await _run_talk_round(2, "critique")
        rebuttal_notes = await _run_talk_round(3, "rebuttal")
        await _run_code_round(4, "debate_post")
    else:
        raise ValueError(f"Unsupported topology for ALE-Bench runner: {cond.topology}")

    # Official sealed private_lite evaluation ONCE on the public-selected champion
    if global_best is not None and global_best.code:
        priv = await _eval_priv(global_best.code)
    else:
        last_r = p.standings.n_humans
        priv = ALEEvalResult(
            compiled=False, all_ac=False, ac_count=0, n_cases=len(p.priv_case_files),
            overall_score=0, mean_ac_score=0.0, mean_elapsed_s=0.0, max_elapsed_s=0.0,
            private_rank=last_r, private_performance=p.rank_perf.get_performance(last_r),
            private_human_pct=0.0, private_norm_top1=0.0, private_p10_ratio=0.0,
        )

    code_steps = [s for s in all_steps if s.step_type == "code"]
    valid_codes = [s.code for s in code_steps if s.compiled and s.pub_ac_count > 0 and s.code]
    invalid_codes = [s.code for s in code_steps if (not s.compiled or s.pub_ac_count == 0) and s.code]
    all_codes = [s.code for s in code_steps if s.code]
    all_strats = [s.strategy_text for s in code_steps if s.strategy_text]

    div_metrics = {
        "weight_entropy_bits": shannon_entropy_bits(cond.roster),
        "k_star_ast_all": effective_channel_count([extract_cpp_features(c) for c in all_codes])[0],
        "k_star_ast_valid": effective_channel_count([extract_cpp_features(c) for c in valid_codes])[0],
        "k_star_ast_invalid": effective_channel_count([extract_cpp_features(c) for c in invalid_codes])[0],
        "k_star_strategy": effective_channel_count([extract_text_features(t) for t in all_strats])[0],
        "valid_code_rate": len(valid_codes) / max(len(code_steps), 1),
        "n_code_steps": len(code_steps),
        "n_talk_steps": len(all_steps) - len(code_steps),
    }

    return ALERunRecord(
        benchmark="ale_bench",
        problem_id=problem_id,
        is_lite=p.is_lite,
        problem_type=p.problem_type,
        score_type=p.score_type,
        condition_id=cond.condition_id,
        weight_level=cond.weight_level,
        harness_level=cond.harness_level,
        topology=cond.topology,
        roster=list(cond.roster),
        rounds=cond.rounds,
        total_calls=len(all_steps),
        total_usd=sum(s.estimated_usd for s in all_steps),
        wall_time_s=time.perf_counter() - t0,
        best_pub_ac=global_best.pub_ac_count if global_best else 0,
        best_pub_n=len(p.pub_case_files),
        best_pub_score=global_best.pub_overall_score if global_best else 0,
        best_pub_mean_ac=global_best.pub_mean_ac_score if global_best else 0.0,
        best_agent_idx=global_best.agent_idx if global_best else -1,
        best_round_idx=global_best.round_idx if global_best else -1,
        best_model=global_best.model_short_id if global_best else "",
        best_code=global_best.code if global_best else "",
        priv_compiled=priv.compiled,
        priv_all_ac=priv.all_ac,
        priv_ac_count=priv.ac_count,
        priv_n_cases=priv.n_cases,
        priv_overall_score=priv.overall_score,
        priv_rank=int(priv.private_rank or p.standings.n_humans),
        priv_performance=int(priv.private_performance or 0),
        priv_human_pct=float(priv.private_human_pct),
        priv_norm_top1=float(priv.private_norm_top1),
        priv_p10_ratio=float(priv.private_p10_ratio),
        priv_mean_elapsed_s=float(priv.mean_elapsed_s),
        diversity=div_metrics,
        steps=[asdict(s) for s in all_steps],
    )
