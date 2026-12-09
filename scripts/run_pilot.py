#!/usr/bin/env python3
"""Resumable parallel runner for AlgoTune (55 fast tasks) under Self-Organizing Blackboard Swarming."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.config import (
    ALGOTUNE_55_TASKS,
    ALGOTUNE_SCALE12_NAMES,
    CONDITIONS_BY_ID,
    RESULTS_DIR,
    SWARM_N4_CONDITIONS,
    SWARM_N4_FREE_CONDITIONS,
    SWARM_N16_CONDITIONS,
    TASKS_BY_NAME,
    V3_N3_CONDITIONS,
    V3_N6_CONDITIONS,
    V3_N12_CONDITIONS,
    V3_N18_CONDITIONS,
    V3_SCALE_CONDITIONS,
)
from swarm_diversity.evaluator import build_or_load_dataset_cache
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient
from swarm_diversity.swarm_runner import SwarmRunner, append_record, load_completed_keys


async def main_async(args: argparse.Namespace) -> None:
    run_dir = RESULTS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = open(run_dir / ".runner.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[AlgoTune Swarm] {args.run_name} is already running in another process; exiting cleanly.", flush=True)
        sys.exit(1)
    jsonl_path = run_dir / "runs.jsonl"

    _suite_map = {
        "n4": SWARM_N4_CONDITIONS, "swarm11": SWARM_N4_FREE_CONDITIONS, "n16": SWARM_N16_CONDITIONS,
        "v3_n3": V3_N3_CONDITIONS, "v3_n6": V3_N6_CONDITIONS, "v3_n12": V3_N12_CONDITIONS,
        "v3_n18": V3_N18_CONDITIONS, "v3_scale": V3_SCALE_CONDITIONS,
    }
    if args.conditions:
        conditions = [CONDITIONS_BY_ID[c] for c in args.conditions]
    else:
        conditions = list(_suite_map[args.suite])

    if args.tasks:
        tasks = [TASKS_BY_NAME[t] for t in args.tasks]
    elif args.task_suite == "scale12":
        tasks = [TASKS_BY_NAME[t] for t in ALGOTUNE_SCALE12_NAMES]
    else:
        tasks = list(ALGOTUNE_55_TASKS)

    print(f"=== AlgoTune Swarm ({args.suite}): {args.run_name} ({len(tasks)} tasks x {len(conditions)} conds) ===", flush=True)
    t_cache = time.perf_counter()
    for t in tasks:
        build_or_load_dataset_cache(t, core_id=args.cpu_core)
    print(f"Dataset caches ready for {len(tasks)} tasks in {time.perf_counter() - t_cache:.1f}s", flush=True)

    done = load_completed_keys(jsonl_path)
    pending = [(cond, t.name) for t in tasks for cond in conditions if (cond.condition_id, t.name) not in done]
    total_jobs = len(tasks) * len(conditions)
    print(f"Total={total_jobs} | Done={len(done)} | Remaining={len(pending)}", flush=True)

    if pending:
        client = OpenRouterClient(max_concurrency=args.max_llm_concurrency, max_usd=args.max_usd, timeout_s=480.0)
        runner = SwarmRunner(
            client=client, run_dir=run_dir, cpu_core=args.cpu_core,
            dev_repeats=args.dev_repeats, test_repeats=args.test_repeats, ood_repeats=args.ood_repeats,
        )
        job_sem = asyncio.Semaphore(args.job_concurrency)
        write_lock = asyncio.Lock()
        completed_cnt = 0
        t0 = time.perf_counter()

        async def _run_one(cond, task_name: str) -> None:
            nonlocal completed_cnt
            async with job_sem:
                try:
                    rec = await runner.run_condition_task(cond, task_name)
                except BudgetExceededError:
                    return
                except Exception as exc:
                    print(f"[JOB ERROR] {cond.condition_id} | {task_name}: {type(exc).__name__}: {exc}", flush=True)
                    return
                async with write_lock:
                    append_record(jsonl_path, rec)
                    completed_cnt += 1
                    el = time.perf_counter() - t0
                    eta_m = (len(pending) - completed_cnt) / max(completed_cnt / max(el, 1.0), 1e-6) / 60.0
                    em = rec["emergent"]
                    print(
                        f"  [{len(done)+completed_cnt:3d}/{total_jobs}] {cond.condition_id:16s} | {task_name:26s} | "
                        f"dev={rec['best_dev_speedup']:7.2f}x test={rec['test_speedup']:7.2f}x ood={rec['ood_speedup']:7.2f}x | "
                        f"K*v={em['k_star_ast_valid']:.2f} xfam={100*em['r2plus_cross_family_ref_rate']:.0f}% | ${rec['total_usd']:.2f} (ETA={eta_m:.1f}m)",
                        flush=True,
                    )

        try:
            await asyncio.gather(*[_run_one(c, tn) for c, tn in pending])
        finally:
            await client.aclose()

    if jsonl_path.exists():
        gz_path = run_dir / "runs.jsonl.gz"
        with open(jsonl_path, "rb") as fi, gzip.open(gz_path, "wb", compresslevel=6) as fo:
            fo.write(fi.read())
        print(f"[AlgoTune Swarm] Saved compressed -> {gz_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Self-Organizing Blackboard Swarming on AlgoTune.")
    p.add_argument("--run-name", default="algotune_swarm")
    p.add_argument("--suite", choices=["n4", "swarm11", "n16", "v3_n3", "v3_n6", "v3_n12", "v3_n18", "v3_scale"], default="v3_n3")
    p.add_argument("--task-suite", choices=["scale12", "all55"], default="all55")
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--max-usd", type=float, default=1800.0)
    p.add_argument("--max-llm-concurrency", type=int, default=64)
    p.add_argument("--job-concurrency", type=int, default=24)
    p.add_argument("--cpu-core", type=int, default=0)
    p.add_argument("--dev-repeats", type=int, default=2)
    p.add_argument("--test-repeats", type=int, default=3)
    p.add_argument("--ood-repeats", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
