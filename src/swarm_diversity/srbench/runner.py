"""Unified 12-call swarm runner for SRBench + LLM-SR across all collaboration topologies."""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from swarm_diversity.config import ConditionSpec
from swarm_diversity.metrics import (
    effective_channel_count,
    extract_ast_features,
    extract_text_features,
    shannon_entropy_bits,
)
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient
from swarm_diversity.srbench.data import SRDataset, load_sr_dataset
from swarm_diversity.srbench.evaluator import (
    SREvalResult,
    SREvaluator,
    extract_python_code,
)
from swarm_diversity.srbench.profiles import (
    SR_DISCUSS_SYSTEM,
    SR_REBUTTAL_SYSTEM,
    SRProfile,
    get_sr_profiles,
)


@dataclass
class SRStepRecord:
    round_idx: int
    agent_idx: int
    model_short_id: str
    role_id: str
    step_type: str  # "code" | "critique" | "rebuttal"
    strategy_text: str
    code: str
    train_valid: bool
    train_nmse: float | None
    train_r2: float | None
    train_skill: float
    ast_ops: int
    n_params_used: int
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
class SRRunRecord:
    benchmark: str
    task_name: str
    stratum: str
    domain: str
    condition_id: str
    weight_level: str
    harness_level: str
    topology: str
    roster: list[str]
    rounds: int
    total_calls: int
    total_usd: float
    wall_time_s: float
    linear_id_nmse: float
    linear_ood_nmse: float
    best_train_nmse: float | None
    best_train_skill: float
    best_agent_idx: int
    best_round_idx: int
    best_model: str
    best_code: str
    best_valid_id: bool
    id_nmse: float | None
    id_r2: float | None
    id_skill: float
    id_acc01: float
    best_valid_ood: bool
    ood_nmse: float | None
    ood_r2: float | None
    ood_skill: float
    ood_acc01: float
    diversity: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_strategy(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"STRATEGY\s*:\s*(.*?)(?:```|$)", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()[:500]
    pre = text.split("```")[0].strip()
    return pre[:400] if pre else ""


def _fmt_step_brief(s: SRStepRecord, max_code_chars: int = 900) -> str:
    if s.train_valid and s.train_nmse is not None:
        status = (
            f"VALID | train_NMSE={s.train_nmse:.4e} | R^2={s.train_r2:+.4f} "
            f"| skill={s.train_skill:.2f} | params={s.n_params_used} | ops={s.ast_ops}"
        )
    else:
        status = f"INVALID ({s.error[:140]})"
    parts = [
        f"[Round {s.round_idx} | Agent {s.agent_idx} ({s.role_id}) | {status}]",
        f"Strategy: {s.strategy_text[:240]}",
        f"```python\n{s.code[:max_code_chars]}\n```",
    ]
    if s.probe_text:
        parts.append(s.probe_text[:650])
    return "\n".join(parts)


def _is_better(cand: SRStepRecord, incumbent: SRStepRecord | None) -> bool:
    if not cand.train_valid or cand.train_nmse is None or not math.isfinite(cand.train_nmse):
        return False
    if incumbent is None or not incumbent.train_valid or incumbent.train_nmse is None:
        return True
    return cand.train_nmse < incumbent.train_nmse


def _build_code_prompt(
    dataset_summary: str,
    asymptotic_probe: str,
    profile: SRProfile,
    round_idx: int,
    own_history: list[SRStepRecord],
    peer_steps: list[SRStepRecord],
    discussion_notes: list[str],
    shared_best: SRStepRecord | None,
) -> str:
    parts = [dataset_summary]
    if profile.diagnostic_tool == "asymptotic_probe" and asymptotic_probe:
        parts.append("\n" + asymptotic_probe)

    if own_history:
        parts.append("\n=== YOUR PREVIOUS ATTEMPTS (most recent last) ===")
        for s in own_history[-2:]:
            parts.append(_fmt_step_brief(s, max_code_chars=750))

    if shared_best is not None:
        parts.append("\n=== CURRENT GLOBAL BEST EQUATION (improve on this!) ===")
        parts.append(_fmt_step_brief(shared_best, max_code_chars=1000))

    if peer_steps:
        parts.append("\n=== PEER SCIENTISTS' BEST CANDIDATES ===")
        for ps in peer_steps:
            parts.append(_fmt_step_brief(ps, max_code_chars=800))

    if discussion_notes:
        parts.append("\n=== MULTI-SCIENTIST PEER REVIEW / CONSENSUS BLUEPRINT ===")
        for i, note in enumerate(discussion_notes):
            parts.append(f"--- Peer Review {i} ---\n{note[:1100]}")

    parts.append(
        f"\nRound {round_idx}: Synthesize an improved, compact, numerically safe `def equation(X, params)` "
        "that minimizes train NMSE AND extrapolates smoothly outside the training range. "
        "Include `STRATEGY:` followed by ONE ```python code block."
    )
    return "\n".join(parts)


async def run_single_sr_experiment(
    client: OpenRouterClient,
    task_name: str,
    cond: ConditionSpec,
    dataset: SRDataset | None = None,
) -> SRRunRecord:
    t0 = time.perf_counter()
    ds = dataset if dataset is not None else load_sr_dataset(task_name)
    ev = SREvaluator(ds, timeout_s=12.0)

    try:
        profiles = get_sr_profiles(cond.harness_level)
        dataset_summary = ev.build_dataset_summary()
        asymptotic_probe = ev.build_asymptotic_probe()

        all_steps: list[SRStepRecord] = []
        own_histories: list[list[SRStepRecord]] = [[], [], []]
        agent_best: list[SRStepRecord | None] = [None, None, None]
        global_best: SRStepRecord | None = None
        critique_notes: list[str] = []
        rebuttal_notes: list[str] = []

        loop = asyncio.get_running_loop()

        async def _eval_in_thread(code: str, probe_mode: str, eval_sealed: bool = False) -> SREvalResult:
            return await loop.run_in_executor(None, lambda: ev.evaluate(code, eval_sealed=eval_sealed, probe_mode=probe_mode))

        async def _run_code_round(round_idx: int, mode: str) -> None:
            nonlocal global_best
            prompts: list[tuple[int, str, str, str, float]] = []
            for a_idx in range(3):
                prof = profiles[a_idx]
                model_id = cond.roster[a_idx]
                temp = cond.temperatures[a_idx]
                peers: list[SRStepRecord] = []
                s_best: SRStepRecord | None = None
                notes: list[str] = []

                if mode == "isolated":
                    pass
                elif mode == "island_crossover":
                    if round_idx >= 3:
                        peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
                elif mode == "shared_pool":
                    if round_idx >= 2:
                        s_best = global_best
                elif mode == "discuss_post":
                    peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
                    notes = critique_notes
                elif mode == "debate_post":
                    peers = [agent_best[j] for j in range(3) if j != a_idx and agent_best[j] is not None]  # type: ignore[misc]
                    notes = rebuttal_notes

                uprompt = _build_code_prompt(
                    dataset_summary=dataset_summary,
                    asymptotic_probe=asymptotic_probe,
                    profile=prof,
                    round_idx=round_idx,
                    own_history=own_histories[a_idx],
                    peer_steps=peers,
                    discussion_notes=notes,
                    shared_best=s_best,
                )
                prompts.append((a_idx, model_id, prof.system_prompt, uprompt, temp))

            resps: list[LLMResponse] = await asyncio.gather(
                *[
                    client.complete(mid, sys_p, usr_p, temperature=t)
                    for (_, mid, sys_p, usr_p, t) in prompts
                ]
            )

            eval_jobs = []
            parsed: list[tuple[int, str, str, LLMResponse]] = []
            for (a_idx, mid, _, _, _), resp in zip(prompts, resps):
                code = extract_python_code(resp.content)
                strat = _extract_strategy(resp.content)
                pmode = profiles[a_idx].diagnostic_tool if profiles[a_idx].diagnostic_tool in ("residual_probe", "extrapolation_audit") else ""
                parsed.append((a_idx, code, strat, resp))
                eval_jobs.append(_eval_in_thread(code, pmode, eval_sealed=False))

            evals: list[SREvalResult] = await asyncio.gather(*eval_jobs)
            for (a_idx, code, strat, resp), res in zip(parsed, evals):
                rec = SRStepRecord(
                    round_idx=round_idx,
                    agent_idx=a_idx,
                    model_short_id=cond.roster[a_idx],
                    role_id=profiles[a_idx].role_id,
                    step_type="code",
                    strategy_text=strat,
                    code=code,
                    train_valid=res.valid,
                    train_nmse=res.train_nmse,
                    train_r2=res.train_r2,
                    train_skill=res.train_skill,
                    ast_ops=res.ast_ops,
                    n_params_used=res.n_params_used,
                    error=res.error or resp.error,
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
                if _is_better(rec, agent_best[a_idx]):
                    agent_best[a_idx] = rec
                if _is_better(rec, global_best):
                    global_best = rec

        async def _run_talk_round(round_idx: int, step_type: str) -> list[str]:
            sys_p = SR_DISCUSS_SYSTEM if step_type == "critique" else SR_REBUTTAL_SYSTEM
            r1_steps = [s for s in all_steps if s.step_type == "code"]
            latest_by_agent = {}
            for s in r1_steps:
                latest_by_agent[s.agent_idx] = s

            jobs = []
            for a_idx in range(3):
                prof = profiles[a_idx]
                parts = [dataset_summary]
                if prof.diagnostic_tool == "asymptotic_probe":
                    parts.append("\n" + asymptotic_probe)
                parts.append("\n=== ALL SCIENTISTS' ROUND-1 CANDIDATES & DIAGNOSTICS ===")
                for j in range(3):
                    if j in latest_by_agent:
                        parts.append(_fmt_step_brief(latest_by_agent[j], max_code_chars=850))
                if step_type == "rebuttal" and critique_notes:
                    parts.append("\n=== ROUND-1 PEER CRITIQUES TO SYNTHESIZE / REBUT ===")
                    for j, cn in enumerate(critique_notes):
                        parts.append(f"--- Agent {j} ({profiles[j].role_name}) Critique ---\n{cn[:1000]}")
                parts.append(f"\nYour perspective: {prof.role_name}. Provide your structured {step_type} now.")
                jobs.append(
                    client.complete(
                        cond.roster[a_idx],
                        sys_p,
                        "\n".join(parts),
                        temperature=cond.temperatures[a_idx],
                    )
                )

            resps: list[LLMResponse] = await asyncio.gather(*jobs)
            notes_out: list[str] = []
            for a_idx, resp in enumerate(resps):
                txt = (resp.content or "").strip()
                notes_out.append(txt)
                all_steps.append(
                    SRStepRecord(
                        round_idx=round_idx,
                        agent_idx=a_idx,
                        model_short_id=cond.roster[a_idx],
                        role_id=profiles[a_idx].role_id,
                        step_type=step_type,
                        strategy_text=txt[:500],
                        code="",
                        train_valid=False,
                        train_nmse=None,
                        train_r2=None,
                        train_skill=0.0,
                        ast_ops=0,
                        n_params_used=0,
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

        # Execute strictly 12 LLM calls across 4 rounds matching topology exactly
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
            raise ValueError(f"Unsupported topology for SRBench runner: {cond.topology}")

        # Sealed evaluation ONCE on the train-selected champion (zero test/OOD leakage!)
        id_nmse = id_r2 = ood_nmse = ood_r2 = None
        id_skill = id_acc01 = ood_skill = ood_acc01 = 0.0
        valid_id = valid_ood = False
        if global_best is not None and global_best.code:
            sealed = await _eval_in_thread(global_best.code, "", eval_sealed=True)
            if sealed.valid:
                id_nmse, id_r2 = sealed.id_nmse, sealed.id_r2
                id_skill, id_acc01 = sealed.id_skill, sealed.id_acc01
                ood_nmse, ood_r2 = sealed.ood_nmse, sealed.ood_r2
                ood_skill, ood_acc01 = sealed.ood_skill, sealed.ood_acc01
                valid_id = id_nmse is not None and math.isfinite(id_nmse)
                valid_ood = ood_nmse is not None and math.isfinite(ood_nmse)

        # Diversity metrics strictly over code steps
        code_steps = [s for s in all_steps if s.step_type == "code"]
        valid_codes = [s.code for s in code_steps if s.train_valid and s.code]
        invalid_codes = [s.code for s in code_steps if (not s.train_valid) and s.code]
        all_codes = [s.code for s in code_steps if s.code]
        all_strats = [s.strategy_text for s in code_steps if s.strategy_text]

        div_metrics = {
            "weight_entropy_bits": shannon_entropy_bits(cond.roster),
            "k_star_ast_all": effective_channel_count([extract_ast_features(c) for c in all_codes])[0],
            "k_star_ast_valid": effective_channel_count([extract_ast_features(c) for c in valid_codes])[0],
            "k_star_ast_invalid": effective_channel_count([extract_ast_features(c) for c in invalid_codes])[0],
            "k_star_strategy": effective_channel_count([extract_text_features(t) for t in all_strats])[0],
            "valid_code_rate": len(valid_codes) / max(len(code_steps), 1),
            "n_code_steps": len(code_steps),
            "n_talk_steps": len(all_steps) - len(code_steps),
        }

        return SRRunRecord(
            benchmark="srbench_llmsr",
            task_name=task_name,
            stratum=ds.spec.stratum,
            domain=ds.spec.domain,
            condition_id=cond.condition_id,
            weight_level=cond.weight_level,
            harness_level=cond.harness_level,
            topology=cond.topology,
            roster=list(cond.roster),
            rounds=cond.rounds,
            total_calls=len(all_steps),
            total_usd=sum(s.estimated_usd for s in all_steps),
            wall_time_s=time.perf_counter() - t0,
            linear_id_nmse=ds.linear_id_nmse,
            linear_ood_nmse=ds.linear_ood_nmse,
            best_train_nmse=global_best.train_nmse if global_best else None,
            best_train_skill=global_best.train_skill if global_best else 0.0,
            best_agent_idx=global_best.agent_idx if global_best else -1,
            best_round_idx=global_best.round_idx if global_best else -1,
            best_model=global_best.model_short_id if global_best else "",
            best_code=global_best.code if global_best else "",
            best_valid_id=valid_id,
            id_nmse=id_nmse,
            id_r2=id_r2,
            id_skill=id_skill,
            id_acc01=id_acc01,
            best_valid_ood=valid_ood,
            ood_nmse=ood_nmse,
            ood_r2=ood_r2,
            ood_skill=ood_skill,
            ood_acc01=ood_acc01,
            diversity=div_metrics,
            steps=[asdict(s) for s in all_steps],
        )
    finally:
        ev.close()
