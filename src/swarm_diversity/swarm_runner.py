"""Progressive-diversity LLM swarm runner with strict 12-call budget matching across 6 topologies.

Supported collaboration mechanisms (all strictly 12 LLM calls per task):
- isolated         : 12 code / 0 talk  (zero communication; parallel Best-of-N control)
- shared_pool      : 12 code / 0 talk  (monotonic global-best code relay)
- island_crossover : 12 code / 0 talk  (R1-2 isolated islands -> R3-4 cross-island code exchange)
- discuss_critique :  9 code / 3 talk  (R1 code -> R2 3-agent critique discussion -> R3-4 fused code)
- debate_2round    :  6 code / 6 talk  (R1 code -> R2 critique -> R3 rebuttal/consensus -> R4 code)
- role_pipeline    : 12 sequential code+brief stages (4 cycles x [Architect -> Kernel -> Auditor])
"""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from swarm_diversity.config import (
    MODELS,
    RESULTS_DIR,
    TASKS_BY_NAME,
    ConditionSpec,
)
from swarm_diversity.diversity_profiles import (
    BASE_SYSTEM_PROMPT,
    DISCUSSION_SYSTEM_PROMPT,
    REBUTTAL_SYSTEM_PROMPT,
    AgentProfile,
    get_agent_profiles,
)
from swarm_diversity.evaluator import (
    EvalResult,
    build_or_load_dataset_cache,
    evaluate_solver,
    get_task_prompt_context,
)
from swarm_diversity.metrics import (
    classify_paradigm_tags,
    compute_swarm_diversity_metrics,
    shannon_entropy_bits,
)
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient


def parse_llm_code_response(text: str) -> tuple[str, str, str]:
    """Extract (strategy_note, cython_code, python_code) robustly from LLM response."""
    if not text:
        return "", "", ""

    cython_matches = re.findall(
        r"```[ \t]*(?:cython|pyx)\b[^\n]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cython_code = max((b.strip() for b in cython_matches), key=len, default="")

    py_matches = re.findall(
        r"```[ \t]*(?:python3?|py)\b[^\n]*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if py_matches:
        solver_blocks = [b.strip() for b in py_matches if "class Solver" in b]
        python_code = solver_blocks[-1] if solver_blocks else max((b.strip() for b in py_matches), key=len)
    else:
        any_blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
        solver_blocks = [b.strip() for b in any_blocks if "class Solver" in b]
        if solver_blocks:
            python_code = solver_blocks[-1]
        elif "class Solver" in text:
            idx = text.find("import ")
            if idx == -1 or idx > text.find("class Solver"):
                idx = text.find("class Solver")
            python_code = text[idx:].replace("```python", "").replace("```", "").strip()
        else:
            python_code = ""

    # Only compile cython_code if solver actually imports _fast_ext
    if cython_code and "_fast_ext" not in python_code:
        cython_code = ""

    first_fence = text.find("```")
    strategy_note = (text[:first_fence] if first_fence != -1 else text[:600]).strip()
    strategy_note = strategy_note[:800]
    return strategy_note, cython_code, python_code


@dataclass
class StepRecord:
    round_idx: int
    agent_idx: int
    model_short_id: str
    openrouter_id: str
    role_name: str
    strategy_note: str
    solver_code: str
    cython_code: str
    paradigm_tags: list[str]
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    estimated_usd: float
    llm_latency_s: float
    finish_reason: str
    llm_error: str
    dev_valid: bool
    dev_speedup: float
    dev_mercy_speedup: float
    dev_pass_count: int
    dev_total: int
    dev_mean_cand_ms: float
    dev_mean_ref_ms: float
    compile_ok: bool
    eval_error_type: str
    eval_error_msg: str
    eval_wall_s: float
    profile_report: str = ""
    scaling_report: str = ""
    stress_report: str = ""
    received_peer_context: bool = False
    is_new_global_best: bool = False
    is_new_island_best: bool = False
    step_type: str = "code"  # "code" | "discussion"
    discussion_text: str = ""


def _format_code_snippet(step: StepRecord, max_chars: int = 5500) -> str:
    parts = []
    if step.cython_code:
        parts.append(f"```cython\n{step.cython_code[:max_chars // 2]}\n```")
    parts.append(f"```python\n{step.solver_code[:max_chars]}\n```")
    return "\n".join(parts)


def _format_step_feedback(step: StepRecord, profile: AgentProfile, include_all_tools: bool = False) -> str:
    lines = [
        f"- Status: {'VALID (passed all dev tests)' if step.dev_valid else f'INVALID ({step.eval_error_type}, {step.dev_pass_count}/{step.dev_total} passed)'}",
        f"- Dev Speedup: {step.dev_speedup:.2f}x (candidate {step.dev_mean_cand_ms:.2f}ms vs ref {step.dev_mean_ref_ms:.2f}ms)"
        if step.dev_valid
        else f"- Error Detail:\n{step.eval_error_msg[:900]}",
    ]
    if (include_all_tools or profile.enable_profile_tool) and step.profile_report:
        lines.append(f"- [Tool: cProfile Top Hotspots]\n{step.profile_report[:900]}")
    if (include_all_tools or profile.enable_scaling_tool) and step.scaling_report:
        lines.append(f"- [Tool: Asymptotic Scaling Probe]\n{step.scaling_report[:700]}")
    if (include_all_tools or profile.enable_stress_tool) and step.stress_report:
        lines.append(f"- [Tool: Per-Instance Diagnostics]\n{step.stress_report[:700]}")
    return "\n".join(lines)


def _task_header(task_ctx: dict[str, str], ref_limit: int = 5500) -> list[str]:
    return [
        f"# AlgoTune Task: `{task_ctx['task_name']}` ({task_ctx['category']})",
        f"## Problem Description\n{task_ctx['description'][:3200]}",
        f"## Reference Implementation & Verifier (DO NOT weaken verifier accuracy)\n```python\n{task_ctx['reference_code'][:ref_limit]}\n```",
    ]


def build_agent_user_prompt(
    task_ctx: dict[str, str],
    condition: ConditionSpec,
    profile: AgentProfile,
    round_idx: int,
    own_history: list[StepRecord],
    own_best: StepRecord | None,
    global_best: StepRecord | None,
    peer_elites: list[StepRecord],
) -> tuple[str, bool]:
    """Construct round user prompt for isolated / shared_pool / island_crossover topologies."""
    sections = _task_header(task_ctx)
    received_peer = False

    if round_idx == 0:
        sections.append(
            f"## Round 1/{condition.rounds} Objective\n"
            f"{profile.round_guidance}\n"
            "Design and output a complete, fast, strictly correct `Solver` class."
        )
    else:
        last = own_history[-1]
        sections.append(
            f"## Your Previous Attempt (Round {last.round_idx + 1})\n"
            f"Strategy: {last.strategy_note[:300]}\n"
            f"{_format_step_feedback(last, profile)}"
        )

        if condition.topology == "isolated":
            if own_best is not None:
                sections.append(
                    f"## Your Best Verified Solver So Far ({own_best.dev_speedup:.2f}x on dev)\n"
                    f"{_format_code_snippet(own_best)}"
                )
            sections.append(
                f"## Round {round_idx + 1}/{condition.rounds} Objective\n"
                f"{profile.round_guidance}\n"
                "Improve upon your best verified solver (or fix errors if none valid yet) to achieve a strictly higher speedup."
            )

        elif condition.topology == "shared_pool":
            if global_best is not None:
                received_peer = global_best.agent_idx != profile.slot_idx
                sections.append(
                    f"## Shared Global Best Solver ({global_best.dev_speedup:.2f}x on dev, by Agent {global_best.agent_idx + 1})\n"
                    f"Strategy: {global_best.strategy_note[:300]}\n"
                    f"{_format_code_snippet(global_best)}"
                )
            elif own_best is not None:
                sections.append(
                    f"## Current Best Verified Solver ({own_best.dev_speedup:.2f}x on dev)\n"
                    f"{_format_code_snippet(own_best)}"
                )
            sections.append(
                f"## Round {round_idx + 1}/{condition.rounds} Objective (Shared-State Refinement)\n"
                f"{profile.round_guidance}\n"
                "Directly modify and push the Shared Global Best solver even faster while keeping 100% correctness."
            )

        elif condition.topology == "island_crossover":
            if own_best is not None:
                sections.append(
                    f"## Your Island's Best Verified Solver ({own_best.dev_speedup:.2f}x on dev)\n"
                    f"Strategy: {own_best.strategy_note[:300]}\n"
                    f"{_format_code_snippet(own_best, max_chars=4200)}"
                )
            if round_idx >= 2 and peer_elites:
                received_peer = True
                peer_blocks = []
                for pe in peer_elites:
                    peer_blocks.append(
                        f"### Peer Island Agent {pe.agent_idx + 1} "
                        f"(Dev Speedup: {pe.dev_speedup:.2f}x | Paradigms: {', '.join(pe.paradigm_tags)})\n"
                        f"Idea: {pe.strategy_note[:320]}\n"
                        f"{_format_code_snippet(pe, max_chars=3600)}"
                    )
                sections.append(
                    "## Cross-Island Elite Exchange (Verifier-Gated Crossover Available)\n"
                    "Other parallel islands explored distinct strategies below. You may either:\n"
                    "(a) SYNTHESIZE / CROSSOVER the strongest algorithmic idea from a peer island with your own specialty "
                    "(e.g., combining a peer's better mathematical/algorithmic formulation with your compiled kernel or backend), OR\n"
                    "(b) Push your own island further if your paradigm has higher ceiling.\n\n"
                    + "\n\n".join(peer_blocks)
                )
            sections.append(
                f"## Round {round_idx + 1}/{condition.rounds} Objective\n"
                f"{profile.round_guidance}\n"
                "Produce a strictly faster, 100%-correct solver."
            )

    return "\n\n".join(sections), received_peer


def build_discussion_turn1_prompt(
    task_ctx: dict[str, str],
    profile: AgentProfile,
    r1_steps: list[StepRecord],
) -> str:
    """Round 2 (Discussion Turn 1): all 3 agents critique all 3 Round-1 implementations."""
    sections = _task_header(task_ctx, ref_limit=4200)
    cand_blocks = []
    for st in r1_steps:
        tag = "YOU" if st.agent_idx == profile.slot_idx else f"Peer Agent {st.agent_idx + 1}"
        cand_blocks.append(
            f"### Candidate {st.agent_idx + 1} ({tag}, Role: {st.role_name}, Paradigms: {', '.join(st.paradigm_tags)})\n"
            f"Strategy: {st.strategy_note[:320]}\n"
            f"{_format_step_feedback(st, profile, include_all_tools=True)}\n"
            f"{_format_code_snippet(st, max_chars=3200)}"
        )
    sections.append("## Round 1 Candidate Solvers & Empirical Benchmark Results\n\n" + "\n\n".join(cand_blocks))
    sections.append(
        "## Your Review Task (Discussion Turn 1 — No Full Code Yet)\n"
        f"Perspective: {profile.round_guidance}\n"
        "Critically compare ALL THREE candidates above, diagnose why each is slow or failing, "
        "and propose the strongest fused architecture + edge-case safety guardrails for the upcoming coding round."
    )
    return "\n\n".join(sections)


def build_rebuttal_turn2_prompt(
    task_ctx: dict[str, str],
    profile: AgentProfile,
    r1_steps: list[StepRecord],
    turn1_discussions: list[StepRecord],
    global_best: StepRecord | None,
) -> str:
    """Round 3 of debate_2round: agents read Turn-1 critiques, challenge flaws, and converge on a spec."""
    sections = _task_header(task_ctx, ref_limit=3600)
    summary_lines = [
        f"- Agent {st.agent_idx + 1} ({st.role_name}): "
        + (f"VALID {st.dev_speedup:.2f}x ({', '.join(st.paradigm_tags)})" if st.dev_valid else f"INVALID ({st.eval_error_type})")
        for st in r1_steps
    ]
    sections.append("## Round 1 Scoreboard\n" + "\n".join(summary_lines))
    if global_best is not None:
        sections.append(
            f"## Current Best Verified Code ({global_best.dev_speedup:.2f}x, Agent {global_best.agent_idx + 1})\n"
            f"{_format_code_snippet(global_best, max_chars=3500)}"
        )

    crit_blocks = []
    for d in turn1_discussions:
        who = "YOUR Turn-1 Critique" if d.agent_idx == profile.slot_idx else f"Peer Agent {d.agent_idx + 1} Critique"
        crit_blocks.append(f"### {who} ({d.role_name})\n{d.discussion_text[:1800]}")
    sections.append("## Turn-1 Peer Critiques\n\n" + "\n\n".join(crit_blocks))
    sections.append(
        "## Your Task (Discussion Turn 2 — Rebuttal & Consensus Checklist, No Full Code Yet)\n"
        f"Perspective: {profile.round_guidance}\n"
        "Challenge any flawed assumptions or unseen-size/OOD bugs in the Turn-1 proposals, resolve strategy conflicts, "
        "and produce a crisp, actionable implementation checklist for the final coding round."
    )
    return "\n\n".join(sections)


def build_post_discussion_code_prompt(
    task_ctx: dict[str, str],
    profile: AgentProfile,
    round_idx: int,
    total_rounds: int,
    discussion_records: list[StepRecord],
    global_best: StepRecord | None,
    own_last_code: StepRecord | None,
    rebuttal_records: list[StepRecord] | None = None,
) -> str:
    """Coding round informed by the multi-agent critique/debate transcript."""
    sections = _task_header(task_ctx, ref_limit=4500)
    if global_best is not None:
        sections.append(
            f"## Current Best Verified Solver ({global_best.dev_speedup:.2f}x on dev, by Agent {global_best.agent_idx + 1})\n"
            f"{_format_step_feedback(global_best, profile, include_all_tools=(profile.enable_profile_tool or profile.enable_scaling_tool or profile.enable_stress_tool))}\n"
            f"{_format_code_snippet(global_best, max_chars=4200)}"
        )
    if own_last_code is not None and (global_best is None or own_last_code is not global_best):
        sections.append(
            f"## Your Last Code Attempt (Round {own_last_code.round_idx + 1})\n"
            f"{_format_step_feedback(own_last_code, profile)}"
        )

    if rebuttal_records:
        blocks = [
            f"### Agent {d.agent_idx + 1} Consensus Spec ({d.role_name})\n{d.discussion_text[:1500]}"
            for d in rebuttal_records
        ]
        sections.append("## Multi-Agent Debate Consensus (After 2 Rounds of Critique & Rebuttal)\n\n" + "\n\n".join(blocks))
    else:
        blocks = [
            f"### Agent {d.agent_idx + 1} Critique & Blueprint ({d.role_name})\n{d.discussion_text[:1500]}"
            for d in discussion_records
        ]
        sections.append("## Team Technical Critique & Synthesis Transcript\n\n" + "\n\n".join(blocks))

    sections.append(
        f"## Round {round_idx + 1}/{total_rounds} Implementation Objective\n"
        f"{profile.round_guidance}\n"
        "Implement the strongest fused, 100%-correct, OOD-safe solver incorporating the team's discussion and critiques."
    )
    return "\n\n".join(sections)


def build_pipeline_stage_prompt(
    task_ctx: dict[str, str],
    profile: AgentProfile,
    cycle_idx: int,
    total_cycles: int,
    stage_idx: int,
    global_best: StepRecord | None,
    prev_stage_step: StepRecord | None,
    recent_handoffs: list[StepRecord],
) -> str:
    """Sequential Architect -> Kernel Compiler -> Boundary Auditor pipeline prompt."""
    sections = _task_header(task_ctx, ref_limit=4800)

    if recent_handoffs:
        log_lines = []
        for h in recent_handoffs[-4:]:
            status = f"VALID {h.dev_speedup:.2f}x" if h.dev_valid else f"INVALID ({h.eval_error_type})"
            log_lines.append(
                f"- Cycle {h.round_idx + 1} Stage {h.agent_idx + 1} ({h.role_name}): {status} | Handoff: {h.strategy_note[:260]}"
            )
        sections.append("## Recent Pipeline Handoff Log\n" + "\n".join(log_lines))

    if global_best is not None:
        sections.append(
            f"## Current Pipeline Champion ({global_best.dev_speedup:.2f}x on dev, from Cycle {global_best.round_idx + 1} {global_best.role_name})\n"
            f"{_format_step_feedback(global_best, profile)}\n"
            f"{_format_code_snippet(global_best, max_chars=4800)}"
        )

    if prev_stage_step is not None and (global_best is None or prev_stage_step is not global_best):
        sections.append(
            f"## Immediately Preceding Stage Output ({prev_stage_step.role_name})\n"
            f"Handoff note: {prev_stage_step.strategy_note[:360]}\n"
            f"{_format_step_feedback(prev_stage_step, profile)}\n"
            + (_format_code_snippet(prev_stage_step, max_chars=3000) if prev_stage_step.solver_code else "")
        )

    sections.append(
        f"## Cycle {cycle_idx + 1}/{total_cycles} — Stage {stage_idx + 1}/3 ({profile.role_name})\n"
        f"{profile.round_guidance}\n"
        "Output a concise handoff strategy note (including guidance for the next pipeline stage) followed by a complete, verified `Solver`."
    )
    return "\n\n".join(sections)


class SwarmRunner:
    """Executes matched-budget (12 LLM calls/task) swarm experiments with serialized pinned-CPU evaluation."""

    def __init__(
        self,
        client: OpenRouterClient,
        run_dir: Path,
        cpu_core: int = 0,
        dev_repeats: int = 3,
        test_repeats: int = 4,
        ood_repeats: int = 3,
        boundary_gate: bool = False,
        cache_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cpu_core = cpu_core
        self.dev_repeats = dev_repeats
        self.test_repeats = test_repeats
        self.ood_repeats = ood_repeats
        self.boundary_gate = boundary_gate
        self.cache_dir = cache_dir or (RESULTS_DIR / "cache")
        self._eval_lock = asyncio.Lock()

    async def _eval_serialized(self, **kwargs: Any) -> EvalResult:
        """Strictly ONE benchmark runs at a time on pinned CPU core for noise-free timing."""
        async with self._eval_lock:
            return await asyncio.to_thread(
                evaluate_solver,
                core_id=self.cpu_core,
                cache_dir=self.cache_dir,
                **kwargs,
            )

    async def _call_code_with_guard(
        self,
        model_short_id: str,
        sys_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> LLMResponse:
        r = await self.client.complete(
            model_short_id=model_short_id,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        _, _, py_code = parse_llm_code_response(r.content)
        if not py_code.strip() and not r.error:
            r2 = await self.client.complete(
                model_short_id=model_short_id,
                system_prompt=sys_prompt,
                user_prompt=user_prompt
                + "\n\nIMPORTANT: Your response MUST include a complete ```python``` code block defining `class Solver:` with `def solve(self, problem):`.",
                temperature=temperature,
            )
            r2.prompt_tokens += r.prompt_tokens
            r2.completion_tokens += r.completion_tokens
            r2.reasoning_tokens += r.reasoning_tokens
            r2.estimated_usd += r.estimated_usd
            r2.latency_s += r.latency_s
            return r2
        return r

    async def _evaluate_code_step(
        self,
        task_name: str,
        condition: ConditionSpec,
        profile: AgentProfile,
        round_idx: int,
        agent_idx: int,
        resp: LLMResponse,
        received_peer: bool,
        force_all_tools: bool = False,
        override_tools: tuple[bool, bool, bool] | None = None,
    ) -> StepRecord:
        task_spec = TASKS_BY_NAME[task_name]
        strategy_note, cython_code, solver_code = parse_llm_code_response(resp.content)
        paradigm_tags = list(classify_paradigm_tags(solver_code, cython_code))

        if not solver_code.strip():
            ev = EvalResult(
                valid=False,
                speedup=0.0,
                mercy_speedup=1.0,
                pass_count=0,
                total_count=task_spec.n_dev,
                mean_cand_ms=0.0,
                mean_ref_ms=0.0,
                compile_ok=False,
                error_type="no_code_extracted",
                error_msg=resp.error or f"No Python code block found (finish={resp.finish_reason})",
            )
        else:
            if override_tools is not None:
                en_prof, en_scale, en_stress = override_tools
            else:
                en_prof = force_all_tools or profile.enable_profile_tool
                en_scale = force_all_tools or profile.enable_scaling_tool
                en_stress = force_all_tools or profile.enable_stress_tool
            ev = await self._eval_serialized(
                task_name=task_name,
                solver_code=solver_code,
                cython_code=cython_code,
                split="dev",
                repeats=self.dev_repeats,
                timeout_s=45.0,
                enable_profile=en_prof,
                enable_scaling=en_scale,
                enable_stress=en_stress,
                boundary_gate=self.boundary_gate,
            )

        return StepRecord(
            round_idx=round_idx,
            agent_idx=agent_idx,
            model_short_id=condition.roster[agent_idx],
            openrouter_id=MODELS[condition.roster[agent_idx]].openrouter_id,
            role_name=profile.role_name,
            strategy_note=strategy_note,
            solver_code=solver_code,
            cython_code=cython_code,
            paradigm_tags=paradigm_tags,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            estimated_usd=resp.estimated_usd,
            llm_latency_s=resp.latency_s,
            finish_reason=resp.finish_reason,
            llm_error=resp.error,
            dev_valid=ev.valid,
            dev_speedup=ev.speedup,
            dev_mercy_speedup=ev.mercy_speedup,
            dev_pass_count=ev.pass_count,
            dev_total=ev.total_count,
            dev_mean_cand_ms=ev.mean_cand_ms,
            dev_mean_ref_ms=ev.mean_ref_ms,
            compile_ok=ev.compile_ok,
            eval_error_type=ev.error_type,
            eval_error_msg=ev.error_msg,
            eval_wall_s=ev.eval_wall_s,
            profile_report=ev.profile_report,
            scaling_report=ev.scaling_report,
            stress_report=ev.stress_report,
            received_peer_context=received_peer,
            step_type="code",
        )

    def _make_discussion_step(
        self,
        condition: ConditionSpec,
        profile: AgentProfile,
        round_idx: int,
        agent_idx: int,
        resp: LLMResponse,
    ) -> StepRecord:
        text = (resp.content or "").strip()
        return StepRecord(
            round_idx=round_idx,
            agent_idx=agent_idx,
            model_short_id=condition.roster[agent_idx],
            openrouter_id=MODELS[condition.roster[agent_idx]].openrouter_id,
            role_name=profile.role_name,
            strategy_note=text[:500],
            solver_code="",
            cython_code="",
            paradigm_tags=["discussion"],
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            estimated_usd=resp.estimated_usd,
            llm_latency_s=resp.latency_s,
            finish_reason=resp.finish_reason,
            llm_error=resp.error,
            dev_valid=False,
            dev_speedup=0.0,
            dev_mercy_speedup=1.0,
            dev_pass_count=0,
            dev_total=0,
            dev_mean_cand_ms=0.0,
            dev_mean_ref_ms=0.0,
            compile_ok=True,
            eval_error_type="discussion_turn",
            eval_error_msg="",
            eval_wall_s=0.0,
            received_peer_context=True,
            step_type="discussion",
            discussion_text=text[:3000],
        )

    async def run_condition_task(
        self,
        condition: ConditionSpec,
        task_name: str,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        task_spec = TASKS_BY_NAME[task_name]
        async with self._eval_lock:
            await asyncio.to_thread(
                build_or_load_dataset_cache, task_spec, self.cache_dir, self.cpu_core
            )

        task_ctx = get_task_prompt_context(task_name)
        profiles = get_agent_profiles(condition.harness_level, condition.topology)
        n_agents = len(condition.roster)
        assert n_agents == len(profiles) == 3

        all_steps: list[StepRecord] = []
        own_histories: list[list[StepRecord]] = [[] for _ in range(n_agents)]
        island_bests: list[StepRecord | None] = [None for _ in range(n_agents)]
        global_best: StepRecord | None = None

        def _update_bests(step: StepRecord) -> None:
            nonlocal global_best
            if step.step_type != "code" or not step.dev_valid:
                return
            a_idx = step.agent_idx
            if island_bests[a_idx] is None or step.dev_speedup > island_bests[a_idx].dev_speedup:
                island_bests[a_idx] = step
                step.is_new_island_best = True
            if global_best is None or step.dev_speedup > global_best.dev_speedup:
                global_best = step
                step.is_new_global_best = True

        # --- Branch A: Original 3 parallel code-only topologies ---
        if condition.topology in ("isolated", "shared_pool", "island_crossover"):
            for round_idx in range(condition.rounds):
                round_prompts: list[tuple[str, str, bool]] = []
                for a_idx in range(n_agents):
                    prof = profiles[a_idx]
                    sys_prompt = BASE_SYSTEM_PROMPT + prof.system_addon
                    peer_elites = [
                        island_bests[j]
                        for j in range(n_agents)
                        if j != a_idx and island_bests[j] is not None
                    ]
                    user_prompt, rec_peer = build_agent_user_prompt(
                        task_ctx=task_ctx,
                        condition=condition,
                        profile=prof,
                        round_idx=round_idx,
                        own_history=own_histories[a_idx],
                        own_best=island_bests[a_idx],
                        global_best=global_best,
                        peer_elites=peer_elites,
                    )
                    round_prompts.append((sys_prompt, user_prompt, rec_peer))

                llm_responses = await asyncio.gather(
                    *[
                        self._call_code_with_guard(
                            condition.roster[a_idx],
                            round_prompts[a_idx][0],
                            round_prompts[a_idx][1],
                            condition.temperatures[a_idx],
                        )
                        for a_idx in range(n_agents)
                    ]
                )

                for a_idx, resp in enumerate(llm_responses):
                    step = await self._evaluate_code_step(
                        task_name, condition, profiles[a_idx], round_idx, a_idx, resp, round_prompts[a_idx][2]
                    )
                    _update_bests(step)
                    own_histories[a_idx].append(step)
                    all_steps.append(step)

        # --- Branch B: Real Cross-Model Discussion / Debate Topologies (strictly 12 LLM calls!) ---
        elif condition.topology in ("discuss_critique", "debate_2round"):
            # Round 0: Independent parallel coding (3 calls, 3 evals)
            r0_prompts = []
            for a_idx in range(n_agents):
                prof = profiles[a_idx]
                sys_p = BASE_SYSTEM_PROMPT + prof.system_addon
                usr_p, _ = build_agent_user_prompt(
                    task_ctx, condition, prof, 0, [], None, None, []
                )
                r0_prompts.append((sys_p, usr_p))
            r0_resps = await asyncio.gather(
                *[
                    self._call_code_with_guard(
                        condition.roster[a_idx], r0_prompts[a_idx][0], r0_prompts[a_idx][1], condition.temperatures[a_idx]
                    )
                    for a_idx in range(n_agents)
                ]
            )
            r0_steps: list[StepRecord] = []
            for a_idx, resp in enumerate(r0_resps):
                step = await self._evaluate_code_step(
                    task_name, condition, profiles[a_idx], 0, a_idx, resp, received_peer=False
                )
                _update_bests(step)
                own_histories[a_idx].append(step)
                all_steps.append(step)
                r0_steps.append(step)

            # Round 1: Cross-model Critique & Synthesis Discussion Turn 1 (3 talk calls, 0 evals)
            d1_resps = await asyncio.gather(
                *[
                    self.client.complete(
                        model_short_id=condition.roster[a_idx],
                        system_prompt=DISCUSSION_SYSTEM_PROMPT + profiles[a_idx].system_addon,
                        user_prompt=build_discussion_turn1_prompt(task_ctx, profiles[a_idx], r0_steps),
                        temperature=condition.temperatures[a_idx],
                    )
                    for a_idx in range(n_agents)
                ]
            )
            d1_steps: list[StepRecord] = []
            for a_idx, resp in enumerate(d1_resps):
                st = self._make_discussion_step(condition, profiles[a_idx], 1, a_idx, resp)
                own_histories[a_idx].append(st)
                all_steps.append(st)
                d1_steps.append(st)

            if condition.topology == "discuss_critique":
                # Round 2 (Code): Implement fused solvers informed by Turn-1 critiques (3 calls, 3 evals)
                r2_resps = await asyncio.gather(
                    *[
                        self._call_code_with_guard(
                            condition.roster[a_idx],
                            BASE_SYSTEM_PROMPT + profiles[a_idx].system_addon,
                            build_post_discussion_code_prompt(
                                task_ctx, profiles[a_idx], 2, 4, d1_steps, global_best, r0_steps[a_idx]
                            ),
                            condition.temperatures[a_idx],
                        )
                        for a_idx in range(n_agents)
                    ]
                )
                r2_steps: list[StepRecord] = []
                for a_idx, resp in enumerate(r2_resps):
                    step = await self._evaluate_code_step(
                        task_name, condition, profiles[a_idx], 2, a_idx, resp, received_peer=True
                    )
                    _update_bests(step)
                    own_histories[a_idx].append(step)
                    all_steps.append(step)
                    r2_steps.append(step)

                # Round 3 (Code): Final polish on post-discussion champion (3 calls, 3 evals)
                r3_resps = await asyncio.gather(
                    *[
                        self._call_code_with_guard(
                            condition.roster[a_idx],
                            BASE_SYSTEM_PROMPT + profiles[a_idx].system_addon,
                            build_post_discussion_code_prompt(
                                task_ctx, profiles[a_idx], 3, 4, d1_steps, global_best, r2_steps[a_idx]
                            ),
                            condition.temperatures[a_idx],
                        )
                        for a_idx in range(n_agents)
                    ]
                )
                for a_idx, resp in enumerate(r3_resps):
                    step = await self._evaluate_code_step(
                        task_name, condition, profiles[a_idx], 3, a_idx, resp, received_peer=True
                    )
                    _update_bests(step)
                    own_histories[a_idx].append(step)
                    all_steps.append(step)

            else:  # debate_2round
                # Round 2: Rebuttal & Consensus Discussion Turn 2 (3 talk calls, 0 evals)
                d2_resps = await asyncio.gather(
                    *[
                        self.client.complete(
                            model_short_id=condition.roster[a_idx],
                            system_prompt=REBUTTAL_SYSTEM_PROMPT + profiles[a_idx].system_addon,
                            user_prompt=build_rebuttal_turn2_prompt(
                                task_ctx, profiles[a_idx], r0_steps, d1_steps, global_best
                            ),
                            temperature=condition.temperatures[a_idx],
                        )
                        for a_idx in range(n_agents)
                    ]
                )
                d2_steps: list[StepRecord] = []
                for a_idx, resp in enumerate(d2_resps):
                    st = self._make_discussion_step(condition, profiles[a_idx], 2, a_idx, resp)
                    own_histories[a_idx].append(st)
                    all_steps.append(st)
                    d2_steps.append(st)

                # Round 3: Final Consensus Implementation (3 code calls, 3 evals)
                r3_resps = await asyncio.gather(
                    *[
                        self._call_code_with_guard(
                            condition.roster[a_idx],
                            BASE_SYSTEM_PROMPT + profiles[a_idx].system_addon,
                            build_post_discussion_code_prompt(
                                task_ctx,
                                profiles[a_idx],
                                3,
                                4,
                                d1_steps,
                                global_best,
                                r0_steps[a_idx],
                                rebuttal_records=d2_steps,
                            ),
                            condition.temperatures[a_idx],
                        )
                        for a_idx in range(n_agents)
                    ]
                )
                for a_idx, resp in enumerate(r3_resps):
                    step = await self._evaluate_code_step(
                        task_name, condition, profiles[a_idx], 3, a_idx, resp, received_peer=True
                    )
                    _update_bests(step)
                    own_histories[a_idx].append(step)
                    all_steps.append(step)

        # --- Branch C: Explicit Sequential Role-Handoff Pipeline (4 cycles x 3 sequential stages = 12 calls) ---
        elif condition.topology == "role_pipeline":
            prev_stage_step: StepRecord | None = None
            for cycle_idx in range(condition.rounds):
                for stage_idx in range(n_agents):
                    prof = profiles[stage_idx]
                    sys_prompt = BASE_SYSTEM_PROMPT + prof.system_addon
                    user_prompt = build_pipeline_stage_prompt(
                        task_ctx=task_ctx,
                        profile=prof,
                        cycle_idx=cycle_idx,
                        total_cycles=condition.rounds,
                        stage_idx=stage_idx,
                        global_best=global_best,
                        prev_stage_step=prev_stage_step,
                        recent_handoffs=all_steps,
                    )
                    resp = await self._call_code_with_guard(
                        condition.roster[stage_idx],
                        sys_prompt,
                        user_prompt,
                        condition.temperatures[stage_idx],
                    )
                    rec_peer = prev_stage_step is not None
                    # Run ONLY the diagnostic tool needed by the NEXT pipeline stage:
                    # Stage 0 (Architect) -> profile for Stage 1 (Kernel)
                    # Stage 1 (Kernel)    -> stress diagnostics for Stage 2 (Auditor)
                    # Stage 2 (Auditor)   -> scaling probe for next cycle's Stage 0 (Architect)
                    next_stage_tools = (stage_idx == 0, stage_idx == 2, stage_idx == 1)
                    step = await self._evaluate_code_step(
                        task_name,
                        condition,
                        prof,
                        cycle_idx,
                        stage_idx,
                        resp,
                        received_peer=rec_peer,
                        override_tools=next_stage_tools,
                    )
                    _update_bests(step)
                    own_histories[stage_idx].append(step)
                    all_steps.append(step)
                    prev_stage_step = step
        else:
            raise ValueError(f"Unknown topology: {condition.topology}")

        assert len(all_steps) == condition.rounds * n_agents, (
            f"Budget mismatch: expected {condition.rounds * n_agents}, got {len(all_steps)}"
        )

        # Post-hoc SEALED evaluation of dev-selected global best on unseen test & OOD-scale splits
        if global_best is not None and global_best.dev_speedup > 1.0:
            test_ev = await self._eval_serialized(
                task_name=task_name,
                solver_code=global_best.solver_code,
                cython_code=global_best.cython_code,
                split="test",
                repeats=self.test_repeats,
                timeout_s=60.0,
            )
            ood_ev = await self._eval_serialized(
                task_name=task_name,
                solver_code=global_best.solver_code,
                cython_code=global_best.cython_code,
                split="ood",
                repeats=self.ood_repeats,
                timeout_s=90.0,
            )
        else:
            test_ev = EvalResult(
                valid=False, speedup=0.0, mercy_speedup=1.0,
                pass_count=0, total_count=task_spec.n_test,
                mean_cand_ms=0.0, mean_ref_ms=0.0, error_type="no_dev_improvement",
            )
            ood_ev = EvalResult(
                valid=False, speedup=0.0, mercy_speedup=1.0,
                pass_count=0, total_count=task_spec.n_ood_eval,
                mean_cand_ms=0.0, mean_ref_ms=0.0, error_type="no_dev_improvement",
            )

        step_dicts = [asdict(s) for s in all_steps]
        div_metrics = compute_swarm_diversity_metrics(step_dicts)

        round_best_dev: list[float] = []
        running_best = 1.0
        for r in range(condition.rounds):
            for s in all_steps:
                if s.round_idx == r and s.step_type == "code" and s.dev_valid and s.dev_speedup > running_best:
                    running_best = s.dev_speedup
            round_best_dev.append(running_best)

        total_usd = sum(s.estimated_usd for s in all_steps)
        total_ptok = sum(s.prompt_tokens for s in all_steps)
        total_ctok = sum(s.completion_tokens for s in all_steps)
        total_rtok = sum(s.reasoning_tokens for s in all_steps)

        return {
            "condition_id": condition.condition_id,
            "weight_level": condition.weight_level,
            "weight_entropy_bits": shannon_entropy_bits(condition.roster),
            "roster": list(condition.roster),
            "harness_level": condition.harness_level,
            "topology": condition.topology,
            "group_tag": condition.group_tag,
            "task_name": task_name,
            "task_category": task_spec.category,
            "n_base": task_spec.n_base,
            "n_ood": task_spec.n_ood,
            "rounds": condition.rounds,
            "total_calls": len(all_steps),
            "code_calls": sum(1 for s in all_steps if s.step_type == "code"),
            "discussion_calls": sum(1 for s in all_steps if s.step_type == "discussion"),
            "best_dev_speedup": global_best.dev_mercy_speedup if global_best else 1.0,
            "best_dev_raw_speedup": global_best.dev_speedup if global_best else 0.0,
            "best_dev_agent_idx": global_best.agent_idx if global_best else -1,
            "best_dev_model": global_best.model_short_id if global_best else "",
            "best_dev_role": global_best.role_name if global_best else "",
            "best_dev_round": global_best.round_idx if global_best else -1,
            "best_dev_received_peer": global_best.received_peer_context if global_best else False,
            "best_dev_paradigms": global_best.paradigm_tags if global_best else [],
            "round_best_dev": round_best_dev,
            "test_valid": test_ev.valid,
            "test_speedup": test_ev.mercy_speedup,
            "test_raw_speedup": test_ev.speedup,
            "test_pass_count": test_ev.pass_count,
            "test_total": test_ev.total_count,
            "test_error_type": test_ev.error_type,
            "ood_valid": ood_ev.valid,
            "ood_speedup": ood_ev.mercy_speedup,
            "ood_raw_speedup": ood_ev.speedup,
            "ood_pass_count": ood_ev.pass_count,
            "ood_total": ood_ev.total_count,
            "ood_error_type": ood_ev.error_type,
            "dev_to_test_retention": (
                (test_ev.mercy_speedup / global_best.dev_mercy_speedup)
                if (global_best and global_best.dev_mercy_speedup > 0)
                else 1.0
            ),
            "test_to_ood_ratio": (
                (ood_ev.mercy_speedup / test_ev.mercy_speedup)
                if test_ev.mercy_speedup > 0
                else 1.0
            ),
            "diversity": div_metrics,
            "island_best_dev_speedups": [
                (ib.dev_mercy_speedup if ib else 1.0) for ib in island_bests
            ],
            "total_usd": total_usd,
            "total_prompt_tokens": total_ptok,
            "total_completion_tokens": total_ctok,
            "total_reasoning_tokens": total_rtok,
            "wall_s": time.perf_counter() - t_start,
            "steps": step_dicts,
        }


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if jsonl_path.exists():
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    elif jsonl_path.with_suffix(".jsonl.gz").exists():
        with gzip.open(jsonl_path.with_suffix(".jsonl.gz"), "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        return done
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            done.add((rec["condition_id"], rec["task_name"]))
        except Exception:
            continue
    return done


def append_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
