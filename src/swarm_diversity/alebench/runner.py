"""Self-organizing blackboard swarm runner for ALE-Bench (C++20, 25 fastest tasks, uniform reasoning=high)."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from swarm_diversity.alebench.data import ALEProblem, load_ale_problem
from swarm_diversity.alebench.evaluator import ALEEvalResult, ALEEvaluator, extract_cpp_code
from swarm_diversity.blackboard import (
    INDEPENDENT_PROTOCOL_ADDON,
    SWARM_PROTOCOL_ADDON,
    compute_emergent_swarm_metrics,
    parse_swarm_metadata,
    render_blackboard,
)
from swarm_diversity.config import ConditionSpec
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient


_ALE_SYSTEM = """You are an autonomous AtCoder Heuristic Contest (AHC) algorithm engineer solving an NP-hard optimization problem in C++20.
Hard requirements:
1. Submit ONE complete, self-contained ```cpp``` block (compiled with `g++ -O2 -std=gnu++20 -march=native`, standard STL headers only).
2. For REACTIVE problems, flush stdout (`std::cout << std::flush;`) after EVERY query/turn.
3. Respect ALL constraints and finish strictly before the time limit using `std::chrono::steady_clock` (<= 88% of TL so you never TLE on unseen private seeds)."""


@dataclass
class ALEStepRecord:
    round_idx: int
    agent_idx: int
    model_short_id: str
    action: str
    parent_agents: list[int]
    raw_parents: str
    board_note: str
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
    summary_line: str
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
    k_families: int
    swarm_size: int
    mode: str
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
    priv_performance: int
    priv_human_pct: float
    priv_norm_top1: float
    priv_p10_ratio: float
    priv_mean_elapsed_s: float
    emergent: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_cpp_features(code: str) -> Counter[str]:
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
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", code)
    for a, b in zip(toks[:400], toks[1:400]):
        feats[f"BG:{a}->{b}"] += 1
    return feats


def _pub_rank_key(step: ALEStepRecord, score_type: str) -> tuple[int, int, float]:
    if not step.compiled or step.pub_ac_count <= 0:
        return (0, 0, -1e18)
    all_ac_flag = 1 if step.pub_all_ac else 0
    obj = (-step.pub_mean_ac_score if step.pub_mean_ac_score > 0 else -1e18) if score_type == "minimize" else step.pub_mean_ac_score
    return (all_ac_flag, step.pub_ac_count, obj)


def _is_better_pub(cand: ALEStepRecord, inc: ALEStepRecord | None, score_type: str) -> bool:
    if not cand.compiled or cand.pub_ac_count <= 0:
        return False
    if inc is None or not inc.compiled or inc.pub_ac_count <= 0:
        return True
    return _pub_rank_key(cand, score_type) > _pub_rank_key(inc, score_type)


def _build_problem_header(prob: ALEProblem) -> str:
    stmt = prob.statement_en[:6500] + ("\n...[truncated]..." if len(prob.statement_en) > 6500 else "")
    parts = [
        f"=== ALE-Bench Problem: {prob.problem_id} — {prob.title} ===",
        f"Type: {prob.problem_type.upper()} | Objective: {prob.score_type.upper()} | TL: {prob.time_limit:.1f}s | ML: {prob.memory_limit // (1024*1024)} MiB",
        "",
        stmt,
    ]
    if prob.example_input:
        parts.append(f"\n--- Example Input ---\n{prob.example_input[:550]}")
    if prob.example_output:
        parts.append(f"\n--- Example Output ---\n{prob.example_output[:350]}")
    return "\n".join(parts)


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
    n_agents = len(cond.roster)
    temps = cond.get_temperatures()
    prob_header = _build_problem_header(p)

    all_steps: list[ALEStepRecord] = []
    board_entries: list[dict[str, Any]] = []
    own_entries: list[list[dict[str, Any]]] = [[] for _ in range(n_agents)]
    global_best: ALEStepRecord | None = None
    loop = asyncio.get_running_loop()

    async def _eval_pub(code: str) -> ALEEvalResult:
        if not code.strip():
            return ALEEvalResult(False, False, 0, len(p.pub_case_files), 0, 0.0, 0.0, 0.0, compile_error="No code (coordinate_only)")
        if pub_eval_sem is not None:
            async with pub_eval_sem:
                return await loop.run_in_executor(None, lambda: ev.evaluate_public(code))
        return await loop.run_in_executor(None, lambda: ev.evaluate_public(code))

    async def _eval_priv(code: str) -> ALEEvalResult:
        if priv_eval_sem is not None:
            async with priv_eval_sem:
                return await loop.run_in_executor(None, lambda: ev.evaluate_private(code))
        return await loop.run_in_executor(None, lambda: ev.evaluate_private(code))

    higher_better = (p.score_type != "minimize")

    def _ale_board_rank(e: dict[str, Any]) -> tuple[int, int, float]:
        sc = float(e.get("pub_mean_ac_score", 0.0))
        obj = (-sc if sc > 0 else -1e18) if p.score_type == "minimize" else sc
        return (1 if e.get("pub_all_ac") else 0, int(e.get("pub_ac_count", 0)), obj)

    for round_idx in range(1, cond.rounds + 1):
        jobs = []
        for a_idx in range(n_agents):
            if cond.mode == "blackboard":
                sys_p = _ALE_SYSTEM + SWARM_PROTOCOL_ADDON.format(
                    agent_idx=a_idx, n_agents=n_agents, max_idx=n_agents - 1, total_rounds=cond.rounds
                )
                board_view = render_blackboard(
                    board_entries, agent_idx=a_idx, score_key="pub_mean_ac_score", valid_key="pub_has_ac",
                    code_lang="cpp",
                    max_top_solutions=min(n_agents, 6),
                    max_recent_notes=max(12, 2 * n_agents),
                    max_code_chars=24000,
                    higher_is_better=higher_better,
                    rank_key_fn=_ale_board_rank,
                )
            else:
                sys_p = _ALE_SYSTEM + INDEPENDENT_PROTOCOL_ADDON.format(total_rounds=cond.rounds)
                board_view = render_blackboard(
                    own_entries[a_idx], agent_idx=a_idx, score_key="pub_mean_ac_score", valid_key="pub_has_ac",
                    code_lang="cpp",
                    max_top_solutions=2,
                    max_recent_notes=12 if n_agents == 1 else 6,
                    max_code_chars=24000,
                    higher_is_better=higher_better,
                    rank_key_fn=_ale_board_rank,
                )
                if n_agents == 1 and own_entries[a_idx]:
                    last_e = own_entries[a_idx][-1]
                    board_view += (
                        f"\n\n--- Your Immediately Preceding Turn (Round {last_e['round_idx']}) ---\n"
                        f"Status: {'AC' if last_e.get('pub_all_ac') else 'PARTIAL/FAIL'} | "
                        f"pub_mean_score={last_e.get('pub_mean_ac_score', 0):.5g} | "
                        f"{last_e.get('summary_line', '')}"
                        + (f" | error={last_e.get('error', '')[:200]}" if last_e.get("error") else "")
                    )
            usr_p = f"{prob_header}\n\n{board_view}\n\nRound {round_idx}/{cond.rounds} — Agent {a_idx}: Make your contribution now (<= {0.88 * p.time_limit:.2f}s)."
            jobs.append(client.complete(cond.roster[a_idx], sys_p, usr_p, temperature=temps[a_idx], max_retries=3))

        resps: list[LLMResponse] = await asyncio.gather(*jobs)
        eval_jobs = []
        parsed = []
        for a_idx, resp in enumerate(resps):
            code = extract_cpp_code(resp.content) if "```" in (resp.content or "") or "#include" in (resp.content or "") else ""
            meta = parse_swarm_metadata(resp.content, has_code=bool(code))
            parsed.append((a_idx, code, meta, resp))
            eval_jobs.append(_eval_pub(code))

        evals: list[ALEEvalResult] = await asyncio.gather(*eval_jobs)
        for (a_idx, code, meta, resp), res in zip(parsed, evals):
            err_msg = resp.error or res.compile_error
            if not err_msg and res.compiled and not res.all_ac:
                bad_c = [c for c in res.cases if not c.ac]
                if bad_c:
                    err_msg = f"{bad_c[0].verdict}: {bad_c[0].message}"
            rec = ALEStepRecord(
                round_idx=round_idx,
                agent_idx=a_idx,
                model_short_id=cond.roster[a_idx],
                action=meta.action,
                parent_agents=meta.parent_agents,
                raw_parents=meta.raw_parents,
                board_note=meta.board_note,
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
                summary_line=f"AC={res.ac_count}/{res.n_cases}, max_t={res.max_elapsed_s*1000:.0f}ms ({p.score_type})",
                estimated_usd=resp.estimated_usd,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                latency_s=resp.latency_s,
                finish_reason=resp.finish_reason,
                provider=resp.provider,
            )
            all_steps.append(rec)
            sdict = asdict(rec)
            sdict["pub_has_ac"] = bool(rec.compiled and rec.pub_ac_count > 0)
            board_entries.append(sdict)
            own_entries[a_idx].append(sdict)
            if _is_better_pub(rec, global_best, p.score_type):
                global_best = rec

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

    step_dicts = [{**asdict(s), "pub_has_ac": bool(s.compiled and s.pub_ac_count > 0)} for s in all_steps]
    emergent = compute_emergent_swarm_metrics(
        roster=cond.roster,
        steps=step_dicts,
        code_feat_fn=extract_cpp_features,
        valid_key="pub_has_ac",
        best_step=({**asdict(global_best), "pub_has_ac": True} if global_best else None),
    )

    return ALERunRecord(
        benchmark="ale_bench",
        problem_id=problem_id,
        is_lite=p.is_lite,
        problem_type=p.problem_type,
        score_type=p.score_type,
        condition_id=cond.condition_id,
        k_families=cond.k_families,
        swarm_size=cond.swarm_size,
        mode=cond.mode,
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
        emergent=emergent,
        steps=step_dicts,
    )
