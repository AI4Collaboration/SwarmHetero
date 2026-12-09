#!/usr/bin/env python3
"""Resumable parallel runner for ALE-Bench (25 fastest AHC tasks) under Self-Organizing Blackboard Swarming."""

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

from swarm_diversity.alebench.data import load_ale_problem
from swarm_diversity.alebench.runner import run_single_ale_experiment
from swarm_diversity.config import (
    ALE_25_FAST_TASKS,
    ALE_SCALE8_TASKS,
    CONDITIONS_BY_ID,
    SWARM_N4_FREE_IDS,
    SWARM_N4_IDS,
    SWARM_N16_IDS,
    V3_N3_IDS,
    V3_N6_IDS,
    V3_N12_IDS,
    V3_N18_IDS,
    V3_SCALE_IDS,
)
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient


def load_completed(runs_file: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not runs_file.exists():
        return done
    with open(runs_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    d = json.loads(line)
                    done.add((d["condition_id"], d["problem_id"]))
                except Exception:
                    continue
    return done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/alebench_swarm"))
    ap.add_argument("--suite", choices=["n4", "swarm11", "n16", "v3_n3", "v3_n6", "v3_n12", "v3_n18", "v3_scale"], default="v3_n3")
    ap.add_argument("--task-suite", choices=["scale8", "fast25"], default="fast25")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--run-workers", type=int, default=20)
    ap.add_argument("--max-usd", type=float, default=1800.0)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = open(out_dir / ".runner.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[ALE-Bench Swarm] {out_dir} is already running in another process; exiting cleanly.", flush=True)
        sys.exit(1)
    runs_file = out_dir / "runs.jsonl"

    _suite_map = {
        "n4": SWARM_N4_IDS, "swarm11": SWARM_N4_FREE_IDS, "n16": SWARM_N16_IDS,
        "v3_n3": V3_N3_IDS, "v3_n6": V3_N6_IDS, "v3_n12": V3_N12_IDS, "v3_n18": V3_N18_IDS, "v3_scale": V3_SCALE_IDS,
    }
    cond_ids = args.conditions or list(_suite_map[args.suite])
    if args.tasks:
        task_ids = args.tasks
    elif args.task_suite == "scale8":
        task_ids = list(ALE_SCALE8_TASKS)
    else:
        task_ids = list(ALE_25_FAST_TASKS)

    print(f"[ALE-Bench Swarm ({args.suite})] Loading & compiling Rust judges for {len(task_ids)} AHC tasks...", flush=True)
    probs = {pid: load_ale_problem(pid) for pid in task_ids}
    for pid, p in probs.items():
        print(f"  ready {pid:8s} ({p.problem_type:8s}, {p.score_type:8s}, TL={p.time_limit}s, priv={len(p.priv_case_files)})", flush=True)

    done = load_completed(runs_file)
    jobs = [(cid, pid) for pid in task_ids for cid in cond_ids if (cid, pid) not in done]
    total_jobs = len(cond_ids) * len(task_ids)
    print(f"[ALE-Bench Swarm] Total={total_jobs}, done={len(done)}, remaining={len(jobs)}", flush=True)

    if jobs:
        client = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd, timeout_s=480.0)
        write_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.run_workers)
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
                    return
                async with write_lock:
                    with open(runs_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec.to_dict()) + "\n")
                    completed_now += 1
                    el = time.perf_counter() - t_start
                    eta_m = (len(jobs) - completed_now) / max(completed_now / max(el, 1.0), 1e-6) / 60.0
                    em = rec.emergent
                    print(
                        f"  [{len(done)+completed_now:3d}/{total_jobs}] {cid:16s} | {pid:8s} | pub={rec.best_pub_ac}/{rec.best_pub_n} "
                        f"| priv={rec.priv_ac_count}/{rec.priv_n_cases} | Elo={rec.priv_performance:4d} ({rec.priv_human_pct:5.1f}%ile) "
                        f"| K*v={em['k_star_ast_valid']:.2f} xfam={100*em['r2plus_cross_family_ref_rate']:.0f}% | ${rec.total_usd:.2f} (ETA={eta_m:.1f}m)",
                        flush=True,
                    )

        try:
            await asyncio.gather(*[_worker(cid, pid) for cid, pid in jobs])
        finally:
            await client.aclose()

    if runs_file.exists():
        gz_path = out_dir / "runs.jsonl.gz"
        with open(runs_file, "rb") as fi, gzip.open(gz_path, "wb", compresslevel=6) as fo:
            fo.write(fi.read())
        print(f"[ALE-Bench Swarm] Saved compressed -> {gz_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
