#!/usr/bin/env python3
"""Repair any completed N=4 runs heavily impacted by upstream HTTP 429/transport errors at gentle concurrency."""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.alebench.data import load_ale_problem
from swarm_diversity.alebench.runner import run_single_ale_experiment
from swarm_diversity.config import CONDITIONS_BY_ID, REPO_ROOT, SWARM_N4_FREE_IDS
from swarm_diversity.openended_runner import run_single_openended_experiment
from swarm_diversity.openrouter_client import OpenRouterClient
from swarm_diversity.swarm_runner import SwarmRunner


def _is_heavily_errored(r: dict) -> bool:
    if r.get("total_usd", 0.0) == 0.0:
        return True
    ne = sum(
        1 for s in r.get("steps", [])
        if s.get("finish_reason") in ("error", "http_error")
        or (s.get("completion_tokens", 0) == 0 and s.get("estimated_usd", 0.0) == 0.0)
    )
    return ne >= len(r.get("steps", [])) // 2


def _load_gz(path: Path) -> list[dict]:
    return [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8") if l.strip()]


def _save_gz(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp.gz")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


async def repair_benchmark(name: str, tkey: str, client: OpenRouterClient, workers: int = 5) -> int:
    gz = REPO_ROOT / f"results/{name}/runs.jsonl.gz"
    rows = _load_gz(gz)
    by_key = {(r["condition_id"], r[tkey]): r for r in rows}
    targets = sorted(
        (r["condition_id"], r[tkey])
        for r in rows
        if r["condition_id"] in SWARM_N4_FREE_IDS and _is_heavily_errored(r)
    )
    print(f"[Repair {name}] Found {len(targets)} heavily rate-limited runs to re-run gently (w={workers})", flush=True)
    if not targets:
        return 0

    sem = asyncio.Semaphore(workers)
    eval_sem = asyncio.Semaphore(3)
    lock = asyncio.Lock()
    done = 0
    t0 = time.perf_counter()

    runner = SwarmRunner(client=client, run_dir=gz.parent, cpu_core=0, dev_repeats=2, test_repeats=3, ood_repeats=2) if name == "algotune_swarm" else None
    probs = {t: load_ale_problem(t) for _, t in targets} if name == "alebench_swarm" else {}

    async def _one(cid: str, task: str) -> None:
        nonlocal done
        async with sem:
            cond = CONDITIONS_BY_ID[cid]
            if name == "alphaevolve_swarm":
                rec = (await run_single_openended_experiment(client, "alphaevolve", task, cond, eval_sem=eval_sem)).to_dict()
            elif name == "algotune_swarm":
                assert runner is not None
                rec = await runner.run_condition_task(cond, task)
            elif name == "alebench_swarm":
                rec = (await run_single_ale_experiment(client, task, cond, prob=probs[task], pub_eval_sem=eval_sem, priv_eval_sem=eval_sem)).to_dict()
            else:
                return
            async with lock:
                old = by_key[(cid, task)]
                old_ne = sum(1 for s in old["steps"] if s.get("finish_reason") in ("error", "http_error") or (s.get("completion_tokens", 0) == 0 and s.get("estimated_usd", 0) == 0))
                new_ne = sum(1 for s in rec["steps"] if s.get("finish_reason") in ("error", "http_error") or (s.get("completion_tokens", 0) == 0 and s.get("estimated_usd", 0) == 0))
                if new_ne < old_ne or rec.get("total_usd", 0.0) > old.get("total_usd", 0.0):
                    by_key[(cid, task)] = rec
                    _save_gz(gz, [by_key[k] for k in sorted(by_key.keys())])
                done += 1
                print(f"  [{name} {done:2d}/{len(targets)}] {cid:12s} | {task:26s} | err_steps {old_ne}->{new_ne} | ${rec.get('total_usd',0):.2f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    await asyncio.gather(*[_one(c, t) for c, t in targets])
    return len(targets)


async def main() -> None:
    client = OpenRouterClient(max_concurrency=32, max_usd=200.0, timeout_s=1080.0)
    try:
        await asyncio.gather(
            repair_benchmark("algotune_swarm", "task_name", client, workers=5),
            repair_benchmark("alphaevolve_swarm", "task_name", client, workers=6),
            repair_benchmark("alebench_swarm", "problem_id", client, workers=5),
        )
    finally:
        await client.aclose()
    print("=== ALL RATE-LIMITED RUN REPAIRS COMPLETE ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
