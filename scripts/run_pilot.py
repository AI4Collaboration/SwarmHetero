#!/usr/bin/env python3
"""Reproducible CLI runner for progressive OSS LLM swarm diversification on AlgoTune."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analyze import run_analysis
from swarm_diversity.config import (
    ALL_30_TASKS,
    ALL_CONDITIONS,
    AXIS_B_NEW_IDS,
    CONDITIONS_BY_ID,
    EXTENDED_20_TASKS,
    PHASE1_MECH_CONDITIONS,
    PILOT_CONDITIONS,
    PILOT_TASKS,
    RESULTS_DIR,
    SCALE30_CORE_CONDITIONS,
    TASKS_BY_NAME,
)
from swarm_diversity.evaluator import build_or_load_dataset_cache
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient
from swarm_diversity.swarm_runner import SwarmRunner, append_record, load_completed_keys


def seed_jsonl_if_needed(seed_from: str | None, dest_jsonl: Path) -> int:
    if not seed_from:
        return 0
    src = Path(seed_from)
    if not src.exists():
        raise FileNotFoundError(f"Seed file not found: {src}")
    existing = load_completed_keys(dest_jsonl)
    if src.suffix == ".gz":
        with gzip.open(src, "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        lines = src.read_text(encoding="utf-8").splitlines()
    added = 0
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["condition_id"], rec["task_name"])
        if key not in existing:
            append_record(dest_jsonl, rec)
            existing.add(key)
            added += 1
    return added


async def main_async(args: argparse.Namespace) -> None:
    run_dir = RESULTS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "runs.jsonl"

    seeded = seed_jsonl_if_needed(args.seed_from, jsonl_path)
    if seeded:
        print(f"Seeded {seeded} existing verified records from {args.seed_from} -> {jsonl_path}", flush=True)

    if args.conditions:
        conditions = [CONDITIONS_BY_ID[c] for c in args.conditions]
    elif args.suite == "pilot":
        conditions = list(PILOT_CONDITIONS)
    elif args.suite == "phase1":
        conditions = list(PHASE1_MECH_CONDITIONS)
    elif args.suite == "scale30":
        conditions = list(SCALE30_CORE_CONDITIONS)
    elif args.suite == "prompt_div":
        conditions = [CONDITIONS_BY_ID[c] for c in AXIS_B_NEW_IDS]
    else:
        conditions = list(ALL_CONDITIONS)

    if args.tasks:
        tasks = [TASKS_BY_NAME[t] for t in args.tasks]
    elif args.task_suite == "pilot10":
        tasks = list(PILOT_TASKS)
    elif args.task_suite == "new20":
        tasks = list(EXTENDED_20_TASKS)
    else:
        tasks = list(ALL_30_TASKS)

    print(f"=== Experiment Run: {args.run_name} (suite={args.suite}) ===", flush=True)
    print(f"Conditions ({len(conditions)}): {[c.condition_id for c in conditions]}", flush=True)
    print(f"Tasks ({len(tasks)}): {[t.name for t in tasks]}", flush=True)
    print(f"Target jobs: {len(conditions) * len(tasks)} | Budget cap: ${args.max_usd:.2f}", flush=True)

    t_cache = time.perf_counter()
    for t in tasks:
        p = build_or_load_dataset_cache(t, core_id=args.cpu_core)
        print(f"  [cache ready] {t.name:28s} (n={t.n_base}, ood={t.n_ood}) -> {p.name}", flush=True)
    print(f"Dataset caches ready in {time.perf_counter() - t_cache:.1f}s\n", flush=True)

    done = load_completed_keys(jsonl_path)
    if args.skip_from:
        sp = Path(args.skip_from)
        opener = gzip.open if sp.suffix == ".gz" else open
        with opener(sp, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add((rec["condition_id"], rec["task_name"]))
    pending = [
        (cond, t.name)
        for cond in conditions
        for t in tasks
        if (cond.condition_id, t.name) not in done
    ]
    print(f"Already completed: {len(done)} | Pending: {len(pending)}", flush=True)
    if not pending:
        report = run_analysis(run_dir)
        print(f"All jobs already complete! Updated report: {report}", flush=True)
        return

    client = OpenRouterClient(
        max_concurrency=args.max_llm_concurrency,
        max_usd=args.max_usd,
        timeout_s=160.0,
    )
    runner = SwarmRunner(
        client=client,
        run_dir=run_dir,
        cpu_core=args.cpu_core,
        dev_repeats=args.dev_repeats,
        test_repeats=args.test_repeats,
        ood_repeats=args.ood_repeats,
        boundary_gate=args.boundary_gate,
    )

    job_sem = asyncio.Semaphore(args.job_concurrency)
    write_lock = asyncio.Lock()
    completed_cnt = 0
    total_pending = len(pending)
    t0 = time.perf_counter()

    async def _run_one(cond, task_name: str) -> None:
        nonlocal completed_cnt
        async with job_sem:
            try:
                rec = await runner.run_condition_task(cond, task_name)
            except BudgetExceededError as exc:
                print(f"[BUDGET STOP] {cond.condition_id} | {task_name}: {exc}", flush=True)
                return
            except Exception as exc:
                print(f"[JOB ERROR] {cond.condition_id} | {task_name}: {type(exc).__name__}: {exc}", flush=True)
                return
            async with write_lock:
                append_record(jsonl_path, rec)
                completed_cnt += 1
                elapsed = time.perf_counter() - t0
                print(
                    f"[{completed_cnt:3d}/{total_pending:3d}] {cond.condition_id:28s} | {task_name:26s} | "
                    f"dev={rec['best_dev_speedup']:7.2f}x test={rec['test_speedup']:7.2f}x ood={rec['ood_speedup']:7.2f}x | "
                    f"K*v={rec['diversity']['k_star_ast_valid']:.2f} H={rec['diversity']['paradigm_entropy_bits']:.2f} | "
                    f"${rec['total_usd']:.3f} (cum ${client.spent_usd:.2f}, {elapsed/60:.1f}m)",
                    flush=True,
                )

    try:
        await asyncio.gather(*[_run_one(c, tn) for c, tn in pending])
    finally:
        await client.aclose()

    report = run_analysis(run_dir)
    print(f"\n=== DONE in {(time.perf_counter() - t0)/60:.1f} min | Total USD: ${client.spent_usd:.2f} ===", flush=True)
    print(f"Report written to: {report}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run progressive OSS LLM swarm diversification experiments on AlgoTune.")
    p.add_argument("--run-name", default="mech_v2", help="Subdirectory under results/")
    p.add_argument("--suite", choices=["pilot", "phase1", "scale30", "prompt_div", "all"], default="all", help="Condition suite to run")
    p.add_argument("--task-suite", choices=["pilot10", "new20", "all30"], default="pilot10", help="Task suite to run")
    p.add_argument("--seed-from", default=None, help="Optional prior runs.jsonl(.gz) to seed completed jobs")
    p.add_argument("--skip-from", default=None, help="Optional prior runs.jsonl(.gz) whose completed jobs are skipped without copying")
    p.add_argument("--conditions", nargs="*", default=None, help="Explicit condition IDs (overrides --suite)")
    p.add_argument("--tasks", nargs="*", default=None, help="Subset of task names (default: all 10)")
    p.add_argument("--max-usd", type=float, default=100.0, help="Hard USD spend cap")
    p.add_argument("--max-llm-concurrency", type=int, default=40, help="Max concurrent OpenRouter requests")
    p.add_argument("--job-concurrency", type=int, default=20, help="Max concurrent (condition, task) orchestrators")
    p.add_argument("--cpu-core", type=int, default=0, help="Pinned CPU core ID for serialized timing")
    p.add_argument("--dev-repeats", type=int, default=3, help="Timed repeats per dev instance")
    p.add_argument("--test-repeats", type=int, default=4, help="Timed repeats per sealed test instance")
    p.add_argument("--ood-repeats", type=int, default=3, help="Timed repeats per sealed OOD instance")
    p.add_argument("--boundary-gate", action="store_true", help="Require passing multi-size dev boundary gate (n_small, n_mid)")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
