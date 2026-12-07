#!/usr/bin/env python3
"""Resumable parallel experiment runner for Benchmark 2: SRBench + LLM-SR (24 tasks x 16 core conditions)."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.config import AXIS_B_NEW_IDS, CONDITIONS_BY_ID, SCALE30_CORE_IDS
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient
from swarm_diversity.srbench.analyze_sr import analyze_srbench
from swarm_diversity.srbench.data import SRBENCH_24_TASKS, load_sr_dataset
from swarm_diversity.srbench.runner import run_single_sr_experiment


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
                done.add((d["condition_id"], d["task_name"]))
            except Exception:
                continue
    return done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/srbench_v1"))
    ap.add_argument("--suite", choices=["core", "prompt_div"], default="core")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--concurrency", type=int, default=14)
    ap.add_argument("--run-workers", type=int, default=6)
    ap.add_argument("--max-usd", type=float, default=65.0)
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
    task_names = args.tasks if args.tasks else [t.name for t in SRBENCH_24_TASKS]

    print(f"[SRBench+LLM-SR] Pre-loading {len(task_names)} datasets...", flush=True)
    datasets = {t: load_sr_dataset(t) for t in task_names}
    print(f"[SRBench+LLM-SR] Loaded {len(datasets)} datasets cleanly.", flush=True)

    done = load_completed(runs_file)
    jobs = [(cid, t) for t in task_names for cid in cond_ids if (cid, t) not in done]
    total_jobs = len(cond_ids) * len(task_names)
    print(
        f"[SRBench+LLM-SR] Total={total_jobs}, already_done={len(done)}, remaining={len(jobs)}, "
        f"concurrency={args.concurrency}, workers={args.run_workers}, max_usd=${args.max_usd:.2f}",
        flush=True,
    )

    if jobs:
        client = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd, timeout_s=150.0)
        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.run_workers)
        completed_now = 0
        t_start = time.perf_counter()

        async def _worker(cid: str, tname: str) -> None:
            nonlocal completed_now
            async with sem:
                cond = CONDITIONS_BY_ID[cid]
                try:
                    rec = await run_single_sr_experiment(client, tname, cond, dataset=datasets[tname])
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
                        f"  [{len(done) + completed_now:3d}/{total_jobs}] {cid:26s} | {tname:20s} "
                        f"| ID_skill={rec.id_skill:.2f} (R2={rec.id_r2 if rec.id_r2 is not None else -1:+.3f}) "
                        f"| OOD_skill={rec.ood_skill:.2f} (R2={rec.ood_r2 if rec.ood_r2 is not None else -1:+.3f}) "
                        f"| ${rec.total_usd:.3f} (cum=${client.spent_usd:.2f}) | ETA={eta_m:.1f}m",
                        flush=True,
                    )

        try:
            await asyncio.gather(*[_worker(cid, tname) for cid, tname in jobs])
        finally:
            await client.aclose()

    # Compress runs.jsonl -> runs.jsonl.gz for clean git storage and run analysis
    gz_path = out_dir / "runs.jsonl.gz"
    if runs_file.exists():
        with open(runs_file, "rb") as fi, gzip.open(gz_path, "wb", compresslevel=6) as fo:
            fo.write(fi.read())
        analyze_srbench(runs_file, out_dir)
        print(f"[SRBench+LLM-SR] Analysis complete -> {out_dir / 'srbench_report.md'}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
