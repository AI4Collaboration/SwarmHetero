#!/usr/bin/env python3
"""Resumable parallel runner for AlphaEvolve Maths (16 tasks) under Self-Organizing Blackboard Swarming."""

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

from swarm_diversity.alphaevolve.evaluator import ALPHAEVOLVE_16_TASKS
from swarm_diversity.config import (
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
from swarm_diversity.openended_runner import run_single_openended_experiment
from swarm_diversity.openrouter_client import BudgetExceededError, OpenRouterClient


def load_completed(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    d = json.loads(line)
                    done.add((d["condition_id"], d["task_name"]))
                except Exception:
                    pass
    return done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/alphaevolve_swarm"))
    ap.add_argument("--suite", choices=["n4", "swarm11", "n16", "v3_n3", "v3_n6", "v3_n12", "v3_n18", "v3_scale"], default="v3_n3")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--run-workers", type=int, default=24)
    ap.add_argument("--max-usd", type=float, default=1200.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock_fp = open(args.out_dir / ".runner.lock", "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[AlphaEvolve Swarm] {args.out_dir} is already running in another process; exiting cleanly.", flush=True)
        sys.exit(1)
    runs_file = args.out_dir / "runs.jsonl"
    _suite_map = {
        "n4": SWARM_N4_IDS, "swarm11": SWARM_N4_FREE_IDS, "n16": SWARM_N16_IDS,
        "v3_n3": V3_N3_IDS, "v3_n6": V3_N6_IDS, "v3_n12": V3_N12_IDS, "v3_n18": V3_N18_IDS, "v3_scale": V3_SCALE_IDS,
    }
    cond_ids = args.conditions or list(_suite_map[args.suite])
    task_names = args.tasks or list(ALPHAEVOLVE_16_TASKS)

    done_all = load_completed(runs_file)
    cond_set, task_set = set(cond_ids), set(task_names)
    done = {k for k in done_all if k[0] in cond_set and k[1] in task_set}
    jobs = [(cid, t) for t in task_names for cid in cond_ids if (cid, t) not in done]
    total = len(cond_ids) * len(task_names)
    print(f"[AlphaEvolve Swarm ({args.suite})] Total={total}, done={len(done)}, remaining={len(jobs)}", flush=True)

    if jobs:
        client = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd, timeout_s=480.0)
        sem = asyncio.Semaphore(args.run_workers)
        eval_sem = asyncio.Semaphore(4)
        wlock = asyncio.Lock()
        done_now = 0
        t0 = time.perf_counter()

        async def _w(cid: str, tname: str) -> None:
            nonlocal done_now
            async with sem:
                try:
                    rec = await run_single_openended_experiment(client, "alphaevolve", tname, CONDITIONS_BY_ID[cid], eval_sem=eval_sem)
                except BudgetExceededError:
                    return
                async with wlock:
                    with open(runs_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec.to_dict()) + "\n")
                    done_now += 1
                    el = time.perf_counter() - t0
                    eta = (len(jobs) - done_now) / max(done_now / max(el, 1.0), 1e-6) / 60.0
                    em = rec.emergent
                    print(
                        f"  [{len(done)+done_now:3d}/{total}] {cid:16s} | {tname:26s} | dev={rec.best_dev_score:8.4f} | ood={rec.sealed_score:8.4f} "
                        f"| K*v={em['k_star_ast_valid']:.2f} xfam={100*em['r2plus_cross_family_ref_rate']:.0f}% | ${rec.total_usd:.2f} (ETA={eta:.1f}m)",
                        flush=True,
                    )

        try:
            await asyncio.gather(*[_w(c, t) for c, t in jobs])
        finally:
            await client.aclose()

    if runs_file.exists():
        gz = args.out_dir / "runs.jsonl.gz"
        with open(runs_file, "rb") as fi, gzip.open(gz, "wb", compresslevel=6) as fo:
            fo.write(fi.read())
        print(f"[AlphaEvolve Swarm] Saved compressed -> {gz}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
