"""Self-organizing blackboard swarm runner for AlgoTune (55 fast tasks, single-core pinned Cython/Numba)."""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from swarm_diversity.blackboard import (
    INDEPENDENT_PROTOCOL_ADDON,
    SWARM_PROTOCOL_ADDON,
    compute_emergent_swarm_metrics,
    parse_swarm_metadata,
    render_blackboard,
)
from swarm_diversity.config import ConditionSpec, RESULTS_DIR, TASKS_BY_NAME
from swarm_diversity.evaluator import (
    EvalResult,
    build_or_load_dataset_cache,
    evaluate_solver,
    get_task_prompt_context,
    precompile_cython,
)
from swarm_diversity.metrics import extract_ast_features
from swarm_diversity.openrouter_client import LLMResponse, OpenRouterClient


_ALGOTUNE_SYSTEM = """You are an autonomous algorithm and high-performance scientific computing researcher competing on AlgoTune.
Produce a Python class `Solver` with method `solve(self, problem)` that:
1. Passes the exact task verifier `is_solution(problem, output)` for ALL valid inputs (including unseen test instances and 2x larger OOD inputs). Never hardcode or overfit.
2. Maximizes single-CPU-core wall-clock speedup over the reference `solve`.

Installed libraries: `numpy`, `scipy`, `numba`, `cython`, `networkx`, `scikit-learn`, `cvxpy`, `ecos`, `highspy`, `ortools`, `pysat`, standard library.
Optional Cython extension: include a ```cython``` block BEFORE your ```python``` block; it compiles automatically as `_fast_ext` (`-O3 -march=native -ffast-math`; add `# distutils: language = c++` or `libcpp` for C++17), and `solver.py` can `import _fast_ext` (compile time and `__init__` excluded from runtime)."""


@dataclass
class AlgoStep:
    round_idx: int
    agent_idx: int
    model_short_id: str
    action: str
    parent_agents: list[int]
    raw_parents: str
    board_note: str
    code: str
    cython_code: str
    dev_valid: bool
    dev_speedup: float
    error: str
    summary_line: str
    estimated_usd: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    finish_reason: str
    provider: str


def extract_python_and_cython(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    cy_blocks = re.findall(r"```(?:cython|pyx)\s*\n(.*?)```", text, flags=re.S | re.I)
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.S | re.I)
    cy = max(cy_blocks, key=len).strip() if cy_blocks else ""
    py = ""
    if py_blocks:
        for b in reversed(py_blocks):
            if "class Solver" in b:
                py = b.strip()
                break
        if not py:
            py = max(py_blocks, key=len).strip()
    return py, cy


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    opener = gzip.open if jsonl_path.suffix == ".gz" else open
    with opener(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    d = json.loads(line)
                    done.add((d["condition_id"], d["task_name"]))
                except Exception:
                    pass
    return done


def append_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class SwarmRunner:
    """Self-organizing blackboard AlgoTune runner with single-core serialized timing lock."""

    def __init__(
        self,
        client: OpenRouterClient,
        run_dir: Path,
        cpu_core: int = 0,
        dev_repeats: int = 2,
        test_repeats: int = 3,
        ood_repeats: int = 2,
    ) -> None:
        self.client = client
        self.run_dir = run_dir
        self.cache_dir = RESULTS_DIR / "cache"
        self.cpu_core = cpu_core
        self.dev_repeats = dev_repeats
        self.test_repeats = test_repeats
        self.ood_repeats = ood_repeats
        self._eval_lock = asyncio.Lock()

    async def run_condition_task(self, cond: ConditionSpec, task_name: str) -> dict[str, Any]:
        t_start = time.perf_counter()
        task_spec = TASKS_BY_NAME[task_name]
        async with self._eval_lock:
            await asyncio.to_thread(build_or_load_dataset_cache, task_spec, self.cache_dir, self.cpu_core)

        task_ctx = get_task_prompt_context(task_name)
        task_header = (
            f"## AlgoTune Task: `{task_name}` ({task_spec.category})\n"
            f"### Problem Description\n{task_ctx['description'][:2600]}\n\n"
            f"### Reference Implementation (`solve`)\n```python\n{task_ctx['reference_code'][:4000]}\n```"
        )
        n_agents = len(cond.roster)
        temps = cond.get_temperatures()

        all_steps: list[AlgoStep] = []
        board_entries: list[dict[str, Any]] = []
        own_entries: list[list[dict[str, Any]]] = [[] for _ in range(n_agents)]
        global_best: AlgoStep | None = None

        for round_idx in range(1, cond.rounds + 1):
            jobs = []
            for a_idx in range(n_agents):
                if cond.mode == "blackboard":
                    sys_p = _ALGOTUNE_SYSTEM + SWARM_PROTOCOL_ADDON.format(
                        agent_idx=a_idx, n_agents=n_agents, max_idx=n_agents - 1, total_rounds=cond.rounds
                    )
                    board_view = render_blackboard(
                        board_entries, agent_idx=a_idx, score_key="dev_speedup", valid_key="dev_valid",
                        code_lang="python",
                        max_top_solutions=min(n_agents, 6),
                        max_recent_notes=max(12, 2 * n_agents),
                        max_code_chars=24000,
                    )
                else:
                    sys_p = _ALGOTUNE_SYSTEM + INDEPENDENT_PROTOCOL_ADDON.format(total_rounds=cond.rounds)
                    board_view = render_blackboard(
                        own_entries[a_idx], agent_idx=a_idx, score_key="dev_speedup", valid_key="dev_valid",
                        code_lang="python", max_top_solutions=2, max_recent_notes=12, max_code_chars=24000,
                    )
                usr_p = f"{task_header}\n\n{board_view}\n\nRound {round_idx}/{cond.rounds} — Agent {a_idx}: Make your contribution now."
                jobs.append(self.client.complete(cond.roster[a_idx], sys_p, usr_p, temperature=temps[a_idx], max_retries=3))

            resps: list[LLMResponse] = await asyncio.gather(*jobs)

            for a_idx, resp in enumerate(resps):
                py_code, cy_code = extract_python_and_cython(resp.content)
                meta = parse_swarm_metadata(resp.content, has_code=bool(py_code))
                if py_code:
                    # Precompile Cython outside single-core timing lock (uses content-addressed .so cache!)
                    cy_ok, cy_so, cy_err = await asyncio.to_thread(precompile_cython, cy_code)
                    if not cy_ok:
                        valid, sp, err, sline = False, 1.0, cy_err, ""
                    else:
                        async with self._eval_lock:
                            ev: EvalResult = await asyncio.to_thread(
                                evaluate_solver,
                                task_name=task_name,
                                solver_code=py_code,
                                cython_code="" if cy_so else cy_code,
                                split="dev",
                                repeats=self.dev_repeats,
                                core_id=self.cpu_core,
                                cache_dir=self.cache_dir,
                                precompiled_so=cy_so,
                            )
                        valid = bool(ev.valid)
                        sp = float(ev.speedup) if (valid and math.isfinite(ev.speedup)) else 1.0
                        err = resp.error or ev.error_msg
                        sline = f"cython={'yes' if cy_code else 'no'}" if valid else ""
                else:
                    valid, sp, err, sline = False, 1.0, resp.error or "No code (coordinate_only)", ""

                step = AlgoStep(
                    round_idx=round_idx,
                    agent_idx=a_idx,
                    model_short_id=cond.roster[a_idx],
                    action=meta.action,
                    parent_agents=meta.parent_agents,
                    raw_parents=meta.raw_parents,
                    board_note=meta.board_note,
                    code=py_code,
                    cython_code=cy_code,
                    dev_valid=valid,
                    dev_speedup=sp,
                    error=err[:260],
                    summary_line=sline,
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
                if step.dev_valid and (global_best is None or step.dev_speedup > global_best.dev_speedup):
                    global_best = step

        # Sealed Test & Sealed OOD evaluation ONCE on dev-selected champion
        test_valid, test_speedup = False, 1.0
        ood_valid, ood_speedup = False, 1.0
        if global_best is not None and global_best.dev_valid and global_best.code:
            _, cy_so_best, _ = await asyncio.to_thread(precompile_cython, global_best.cython_code)
            async with self._eval_lock:
                ev_t: EvalResult = await asyncio.to_thread(
                    evaluate_solver,
                    task_name=task_name,
                    solver_code=global_best.code,
                    cython_code="" if cy_so_best else global_best.cython_code,
                    split="test",
                    repeats=self.test_repeats,
                    core_id=self.cpu_core,
                    cache_dir=self.cache_dir,
                    precompiled_so=cy_so_best,
                )
                ev_o: EvalResult = await asyncio.to_thread(
                    evaluate_solver,
                    task_name=task_name,
                    solver_code=global_best.code,
                    cython_code="" if cy_so_best else global_best.cython_code,
                    split="ood",
                    repeats=self.ood_repeats,
                    core_id=self.cpu_core,
                    cache_dir=self.cache_dir,
                    precompiled_so=cy_so_best,
                )
            test_valid = bool(ev_t.valid)
            test_speedup = float(ev_t.speedup) if test_valid else 1.0
            ood_valid = bool(ev_o.valid)
            ood_speedup = float(ev_o.speedup) if ood_valid else 1.0

        step_dicts = [asdict(s) for s in all_steps]
        emergent = compute_emergent_swarm_metrics(
            roster=cond.roster,
            steps=step_dicts,
            code_feat_fn=extract_ast_features,
            valid_key="dev_valid",
            best_step=asdict(global_best) if global_best else None,
        )

        return {
            "benchmark": "algotune",
            "task_name": task_name,
            "category": task_spec.category,
            "condition_id": cond.condition_id,
            "k_families": cond.k_families,
            "swarm_size": cond.swarm_size,
            "mode": cond.mode,
            "roster": list(cond.roster),
            "rounds": cond.rounds,
            "total_calls": len(all_steps),
            "total_usd": sum(s.estimated_usd for s in all_steps),
            "wall_time_s": time.perf_counter() - t_start,
            "best_dev_valid": bool(global_best and global_best.dev_valid),
            "best_dev_speedup": global_best.dev_speedup if global_best else 1.0,
            "best_valid_test": test_valid,
            "test_speedup": test_speedup,
            "best_valid_ood": ood_valid,
            "ood_speedup": ood_speedup,
            "best_agent_idx": global_best.agent_idx if global_best else -1,
            "best_round_idx": global_best.round_idx if global_best else -1,
            "best_model": global_best.model_short_id if global_best else "",
            "emergent": emergent,
            "steps": step_dicts,
        }
