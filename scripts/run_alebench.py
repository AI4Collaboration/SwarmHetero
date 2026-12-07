#!/usr/bin/env python3
"""Resumable parallel experiment runner for Benchmark 3: ALE-Bench (Official LITE-10 + Extended-6 = 16 tasks)."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.alebench.analyze_ale import analyze_alebench
from swarm_diversity.alebench.data import ALE_16_TASKS, ALE_LITE_10, load_ale_problem
from swarm_diversity.alebench.runner import run_single_ale_experiment
from swarm_diversity.config import AXIS_B_NEW_IDS, CONDITIONS_BY_ID, SCALE30_CORE_IDS
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient


def load_completed(runs_file: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not runs_file.exists():
        return done
    with open(runs_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                done.add((d["condition_id"], d["problem_id"]))
            except Exception:
                continue
    return done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/alebench_v1"))
    ap.add_argument("--suite", choices=["core", "prompt_div"], default="core")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--lite-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--run-workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, default=80.0)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_file = out_dir / "runs.jsonl"

    if args.conditions:
        cond_ids = args.conditions
    elif args.suite == "prompt_div":
        cond_ids = list(AXIS_B_NEW_IDS)
    else:
        cond_ids = list(SCALE30_CORE_IDS)
    if args.tasks:
        task_ids = args.tasks
    elif args.lite_only:
        task_ids = list(ALE_LITE_10)
    else:
        task_ids = list(ALE_16_TASKS)

    print(f"[ALE-Bench] Loading & pre-generating public/private_lite cases for {len(task_ids)} tasks...", flush=True)
    probs = {}
    for pid in task_ids:
        probs[pid] = load_ale_problem(pid)
        p = probs[pid]
        print(
            f"  ready {pid:8s} ({p.problem_type:8s}, {p.score_type:8s}, TL={p.time_limit}s, "
            f"pub={len(p.pub_case_files)}, priv={len(p.priv_case_files)}, humans={p.standings.n_humans})",
            flush=True,
        )

    done = load_completed(runs_file)
    jobs = [(cid, pid) for pid in task_ids for cid in cond_ids if (cid, pid) not in done]
    total_jobs = len(cond_ids) * len(task_ids)
    print(
        f"[ALE-Bench] Total={total_jobs}, already_done={len(done)}, remaining={len(jobs)}, "
        f"concurrency={args.concurrency}, workers={args.run_workers}, max_usd=${args.max_usd:.2f}",
        flush=True,
    )

    if jobs:
        client = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd, timeout_s=180.0)
        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.run_workers)
        # Core-level isolation is enforced by _CORE_QUEUE; allow 4 concurrent evals to eliminate Wave-2 idle cores
        cpu_eval_sem = asyncio.Semaphore(4)
        completed_now = 0
        t_start = time.perf_counter()

        async def _worker(cid: str, pid: str) -> None:
            nonlocal completed_now
            async with sem:
                cond = CONDITIONS_BY_ID[cid]
                try:
                    rec = await run_single_ale_experiment(
                        client, pid, cond, prob=probs[pid],
                        pub_eval_sem=cpu_eval_sem, priv_eval_sem=cpu_eval_sem,
                    )
                except BudgetExceededError:
                    print(f"  [BUDGET] Stopping at ${client.spent_usd:.2f}", flush=True)
                    raise
                async with write_lock:
                    with open(runs_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec.to_dict()) + "\n")
                    completed_now += 1
                    el = time.perf_counter() - t_start
                    rate = completed_now / max(el, 1.0)
                    eta_m = (len(jobs) - completed_now) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [{len(done) + completed_now:3d}/{total_jobs}] {cid:26s} | {pid:8s} "
                        f"| pub={rec.best_pub_ac}/{rec.best_pub_n} | priv_AC={rec.priv_ac_count}/{rec.priv_n_cases} "
                        f"| Elo={rec.priv_performance:4d} ({rec.priv_human_pct:5.1f}%ile) "
                        f"| ${rec.total_usd:.3f} (cum=${client.spent_usd:.2f}) | ETA={eta_m:.1f}m",
                        flush=True,
                    )

        try:
            await asyncio.gather(*[_worker(cid, pid) for cid, pid in jobs])
        finally:
            await client.aclose()

    gz_path = out_dir / "runs.jsonl.gz"
    if runs_file.exists():
        with open(runs_file, "rb") as fi, gzip.open(gz_path, "wb", compresslevel=6) as fo:
            fo.write(fi.read())
        analyze_alebench(runs_file, out_dir)
        print(f"[ALE-Bench] Analysis complete -> {out_dir / 'alebench_report.md'}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
