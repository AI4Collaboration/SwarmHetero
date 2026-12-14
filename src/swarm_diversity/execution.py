"""Live execution only. Previews and local archive operations never load this module."""

from __future__ import annotations

import asyncio
import math
import os
import sys
from collections import OrderedDict

from swarm_diversity.client import OpenRouterClient
from swarm_diversity.config import CONDITIONS_BY_ID, TASKS_BY_NAME
from swarm_diversity.plan import Plan, consolidate, ordered_jobs
from swarm_diversity.progress import RunJournal
from swarm_diversity.swarm import run_swarm


class Evaluators:
    """Reuse prepared datasets, timers and evaluation locks between conditions."""

    def __init__(self, args):
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        self.locks = [asyncio.Lock() for _ in range(min(n, args.cores or 8))]
        self.offset = args.cpu_core
        self.parallel = asyncio.Semaphore(min(n, 16))
        self.dev_cache = OrderedDict()
        self.prepared = {}

    async def adapter(self, bm, task):
        key = bm, task
        if key not in self.prepared:
            self.prepared[key] = asyncio.create_task(self._prepare(bm, task))
        return await self.prepared[key]

    async def _prepare(self, bm, task):
        if bm == "alphaevolve":
            from swarm_diversity.benchmarks.alphaevolve import AlphaEvolveAdapter
            return AlphaEvolveAdapter(task, self.parallel)
        if bm == "adrs":
            from swarm_diversity.benchmarks.adrs import ADRSAdapter, check_adrs_dependencies, ensure_adrs_cache
            check_adrs_dependencies(task)
            if bm not in self.prepared:
                self.prepared[bm] = asyncio.create_task(asyncio.to_thread(ensure_adrs_cache))
            await self.prepared[bm]
            return ADRSAdapter(task, self.parallel)
        if bm == "alebench":
            from swarm_diversity.benchmarks.alebench import ALEBenchAdapter, load_ale_problem
            async with self.parallel:
                problem = await asyncio.to_thread(load_ale_problem, task)
            return ALEBenchAdapter(problem, self.parallel)

        from swarm_diversity.benchmarks.algotune import AlgoTuneAdapter, build_or_load_dataset_cache
        index = list(TASKS_BY_NAME).index(task) % len(self.locks)
        core = self.offset + index
        lock = self.locks[index]
        async with lock:
            await asyncio.to_thread(build_or_load_dataset_cache, TASKS_BY_NAME[task], core_id=core)
        return AlgoTuneAdapter(task, lock, self.dev_cache, cpu_core=core)


async def run_all_plans(plans: list[Plan], client, evaluators, args, protocol):
    """Run pending work across studies with one shared worker and API budget."""
    active_plans = [p for p in plans if p.pending]
    if not active_plans:
        return

    # Pre-warm static datasets/problem files across pending benchmarks in parallel.
    prewarm_pairs = sorted({
        (p.study.benchmark, t)
        for p in active_plans
        if p.study.benchmark in ("adrs", "alebench")
        for t, _ in p.pending
    })
    if prewarm_pairs:
        await asyncio.gather(*(evaluators.adapter(bm, t) for bm, t in prewarm_pairs))

    interleaved = ordered_jobs(active_plans)
    total_pending = len(interleaved)
    jobs = iter(interleaved)
    min_width = min(CONDITIONS_BY_ID[c].swarm_size for _, _, c in interleaved)
    max_width = max(CONDITIONS_BY_ID[c].swarm_size for _, _, c in interleaved)
    # Oversubscribe worker slots slightly relative to concurrency/width so runs in
    # local CPU evaluation never leave LLM API slots idle (hard-gated by client limiters).
    target = max(1, math.ceil(args.concurrency / max(min_width, 1)))
    if max_width == min_width and args.concurrency > max_width:
        target = math.ceil(args.concurrency * 1.25 / max_width)
    workers = min(total_pending, args.run_workers, target)
    completed = 0

    async def worker():
        nonlocal completed
        for p, task, cid in jobs:
            bm = p.study.benchmark
            cond = p.study.condition(task, cid)
            journal = RunJournal(p.directory, task, cond, protocol)
            adapter = await evaluators.adapter(bm, task)
            try:
                record = await run_swarm(
                    client, cond, adapter, journal=journal,
                    compact=args.context == "compact", transport_retries=args.slot_retries,
                )
            except Exception as exc:
                print(f"[STOP] {bm} {task} {cid}: {type(exc).__name__}", file=sys.stderr)
                raise
            record["repeat_id"] = args.repeat_id
            journal.finish(record)
            completed += 1
            print(f"[{completed}/{total_pending}] {p.directory.name}:{task} {cid} | {client.stats()}", flush=True)

    active = [asyncio.create_task(worker()) for _ in range(workers)]
    try:
        await asyncio.gather(*active)
    finally:
        for job in active:
            job.cancel()
        await asyncio.gather(*active, return_exceptions=True)


async def execute(plans: list[Plan], args, protocol):
    """All waves share exactly one HTTP client and its admission limits."""
    if any(p.pending and p.study.benchmark == "algotune" for p in plans):
        from swarm_diversity.benchmarks.algotune import verify_cython_toolchain
        ok, message = verify_cython_toolchain()
        if not ok:
            raise RuntimeError(message)
    client = OpenRouterClient(
        max_concurrency=args.concurrency, max_usd=args.max_usd if args.max_usd is not None else 2000.0,
        max_calls=args.max_calls, max_output_tokens=args.max_output_tokens, keep_reasoning=False,
    )
    header = None
    try:
        if not args.skip_preflight and any(p.calls for p in plans):
            await client.preflight_check()
        # Overlap the one-off compiler setup with preparation and generation.
        if (sum(p.calls for p in plans if p.study.benchmark == "alebench") >= 12
                and os.environ.get("SWARM_DISABLE_PCH") != "1"):
            from swarm_diversity.benchmarks.alebench import prepare_cpp_header
            header = asyncio.create_task(asyncio.to_thread(prepare_cpp_header))
        evaluators = Evaluators(args)
        await run_all_plans(plans, client, evaluators, args, protocol)
        for p in plans:
            if (p.directory / ".records").is_dir():
                consolidate(p.directory, p.study.task_key)
    finally:
        print(f"Launch totals: {client.stats()}", flush=True)
        await client.aclose()
        if header is not None:
            await header
