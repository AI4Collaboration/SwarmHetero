#!/usr/bin/env python3
"""Preview by default. Only --execute can send model requests."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.benchmarks import (
    ADRSAdapter, ALEBenchAdapter, AlgoTuneAdapter, AlphaEvolveAdapter,
    ensure_adrs_cache, load_ale_problem, verify_cython_toolchain,
)
from swarm_diversity.benchmarks.alebench import prepare_cpp_header
from swarm_diversity.benchmarks.algotune import build_or_load_dataset_cache
from swarm_diversity.client import BudgetExceededError, FatalAuthError, OpenRouterClient, RequestRejectedError
from swarm_diversity.config import CONDITIONS_BY_ID, REPO_ROOT, RESULTS_DIR, SUITE_ID_MAP, TASKS_BY_NAME
from swarm_diversity.plan import (
    FOCUSED, PRIMARY_FOCUSED_BENCHMARKS, SCALE, TASKS, Plan, Study, consolidate, plan, protocol_id, studies,
)
from swarm_diversity.progress import RunJournal
from swarm_diversity.swarm import acquire_runner_lock, run_swarm


def select(args) -> list[Study]:
    if not args.benchmark:
        default_bms = PRIMARY_FOCUSED_BENCHMARKS if args.preset in FOCUSED else TASKS
        return studies(args.preset, args.benchmarks or default_bms, args.tasks)
    bm = args.benchmark
    if args.task_suite and args.task_suite not in {
        "algotune": ("scale12", "all55"), "alebench": ("scale8", "fast25")
    }.get(bm, ()):
        raise ValueError("Task suite does not match benchmark")
    default = SCALE if args.task_suite in ("scale8", "scale12") else TASKS
    tasks = list(dict.fromkeys(args.tasks or default[bm]))
    if unknown := set(tasks) - set(TASKS[bm]):
        raise ValueError(f"Unknown tasks for {bm}: {sorted(unknown)}")
    suite = args.suite or "v3_n3"
    conditions = list(dict.fromkeys(args.conditions or SUITE_ID_MAP[suite]))
    return [Study(bm, suite, f"{bm}_{suite}", tasks, conditions)]


def preview(plans: list[Plan], dry_run: bool) -> int:
    label = "DRY-RUN" if dry_run else "EXECUTE"
    total = 0
    calls = 0
    for p in plans:
        print(f"[{label}] {p.directory.name}: {len(p.pending)} pending runs, {p.calls:,} calls, "
              f"{p.saved} checkpointed slots, {p.flagged} flagged runs")
        total += len(p.pending)
        calls += p.calls
    print(f"[{label} TOTAL REMAINING] {total} runs | {calls:,} LLM calls before retries")
    return total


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
            return AlphaEvolveAdapter(task, self.parallel)
        if bm == "adrs":
            if bm not in self.prepared:
                self.prepared[bm] = asyncio.create_task(asyncio.to_thread(ensure_adrs_cache))
            await self.prepared[bm]
            return ADRSAdapter(task, self.parallel)
        if bm == "alebench":
            async with self.parallel:
                problem = await asyncio.to_thread(load_ale_problem, task)
            return ALEBenchAdapter(problem, self.parallel)

        index = list(TASKS_BY_NAME).index(task) % len(self.locks)
        core = self.offset + index
        lock = self.locks[index]
        async with lock:
            await asyncio.to_thread(build_or_load_dataset_cache, TASKS_BY_NAME[task], core_id=core)
        return AlgoTuneAdapter(task, lock, self.dev_cache, cpu_core=core)


def ordered_jobs(plans: list[Plan]) -> list[tuple[Plan, str, str]]:
    """Alternate families instead of dispatching an entire single-model arm at once."""
    queues = []
    for p in plans:
        # Each task's different treatments can reuse the prepared evaluator. Cycle
        # through rosters before starting more treatments of the same roster.
        repeats = Counter()
        priority = {}
        for i, cid in enumerate(p.study.conditions):
            condition = CONDITIONS_BY_ID[cid]
            roster = tuple(sorted(condition.roster))
            priority[cid] = (-condition.rounds * condition.swarm_size, repeats[roster], i)
            repeats[roster] += 1
        grouped = defaultdict(list)
        for task, cid in p.pending:
            grouped[task].append(cid)
        queues.append([[(p, task, cid) for cid in sorted(grouped[task], key=priority.get)]
                       for task in sorted(grouped)])
    # Interleave by task across studies. The client still gates every POST.
    return [job for row in zip_longest(*queues) for group in row if group for job in group]


async def run_all_plans(plans: list[Plan], client, evaluators, args, protocol):
    """Run pending work across studies with one shared worker and API budget."""
    active_plans = [p for p in plans if p.pending]
    if not active_plans:
        return

    # Pre-warm static datasets/problem files across pending benchmarks in parallel.
    # Uses evaluators.adapter() directly so unit-test mocks stay respected.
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


async def run_batch(p: Plan, client, evaluators, args, protocol):
    await run_all_plans([p], client, evaluators, args, protocol)


async def execute(plans: list[Plan], args, protocol):
    """All waves share exactly one HTTP client and its admission limits."""
    if any(p.pending and p.study.benchmark == "algotune" for p in plans):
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


def dispatch(args):
    root = args.results_dir or REPO_ROOT / "runs" / f"r{args.repeat_id}"
    if args.merge:
        if root.resolve() == RESULTS_DIR.resolve():
            raise ValueError("Published archives are read-only; merge a separate results root")
        datasets = studies("all", TASKS) + studies("three_axis", TASKS)
        for directory, key in dict.fromkeys((root / s.name, s.task_key) for s in datasets):
            if not directory.exists() and not any(root.glob(directory.name + "_c*")) and not (
                directory.name == "v3_openended_n18" and any(root.glob("v3_*_n18"))
            ):
                continue
            with acquire_runner_lock(directory, "merge"):
                print(f"{directory}: {consolidate(directory, key)} records")
        return

    chosen = select(args)
    protocol = protocol_id(args.context, args.max_output_tokens, args.repeat_id)
    legacy = not (args.benchmark or args.results_dir or args.repeat_id or args.preset in FOCUSED)
    targets = [(s, args.out_dir or root / s.name) for s in chosen]
    if any(directory.resolve().is_relative_to(RESULTS_DIR.resolve()) for _, directory in targets):
        raise ValueError("Choose a run directory outside the published results/ archive")
    print(f"Protocol {protocol[:12]} | board={args.context} | output={args.out_dir or root}")
    with ExitStack() as locks:
        if args.execute:
            for directory in sorted({directory for _, directory in targets}):
                locks.enter_context(acquire_runner_lock(directory, "run"))
        plans = [plan(s, d, protocol, archive=legacy, repair=args.repair) for s, d in targets]
        pending = preview(plans, not args.execute)
        if not args.execute:
            return
        if pending:
            asyncio.run(execute(plans, args, protocol))
        else:
            # A stop between committing a result and packing the archive
            # requires only local I/O, even on a host with no API credentials.
            for p in plans:
                if (p.directory / ".records").is_dir():
                    consolidate(p.directory, p.study.task_key)
    if args.preset in FOCUSED:
        from swarm_diversity.analysis import run_three_axis
        print(json.dumps(run_three_axis(root), indent=2))


def verify_repo() -> None:
    files = ("README.md", "docs/GUIDE.md", "results/v3_analysis/v3_report.md",
             "results/v3_analysis/v3_iso_report.md", ".cursor/Dockerfile",
             ".cursor/environment.json", "scripts/setup_env.sh", "pyproject.toml")
    for rel in files:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise ValueError(f"Missing file: {rel}")
        if path.suffix == ".md":
            for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", path.read_text()):
                target = link.strip().split("#")[0]
                if target and not target.startswith(("http://", "https://", "mailto:")):
                    if not (path.parent / target).exists():
                        raise ValueError(f"Broken link in {rel}: {target}")
    if "$schema" in json.loads((REPO_ROOT / ".cursor/environment.json").read_text()):
        raise ValueError(".cursor/environment.json must not include $schema")
    print("Local document links and environment files verified.")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Read-only preview (default)")
    action.add_argument("--execute", action="store_true", help="Send paid requests; requires an explicit cap")
    action.add_argument("--merge", action="store_true", help="Consolidate local shards only")
    action.add_argument("--verify", action="store_true")
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--preset", choices=sorted(FOCUSED | {"smoke", "wave2", "core", "scaling", "iso", "all"}))
    target.add_argument("--benchmark", choices=TASKS)
    ap.add_argument("--benchmarks", nargs="+", choices=TASKS)
    ap.add_argument("--suite", choices=sorted(SUITE_ID_MAP))
    ap.add_argument("--task-suite", choices=["all55", "scale12", "fast25", "scale8"])
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS_BY_ID)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--out-dir", type=Path, help="Direct benchmark output directory")
    ap.add_argument("--results-dir", type=Path, help="Separate results root (ignore published coverage)")
    ap.add_argument("--repeat-id", type=int, default=0)
    ap.add_argument("--context", choices=["compact", "full"], default="compact")
    ap.add_argument("--concurrency", type=int, default=os.environ.get("SWARM_MAX_CONCURRENCY", "96"))
    ap.add_argument("--run-workers", type=int, default=32)
    ap.add_argument("--slot-retries", "--max-run-retries", type=int, default=0,
                    help="Extra attempts on exhausted transport failures, never replay whole runs")
    ap.add_argument("--cpu-core", type=int, default=0)
    ap.add_argument("--cores", type=int)
    ap.add_argument("--max-usd", type=float, help="Estimated launch spending limit, not a provider billing guarantee")
    ap.add_argument("--max-calls", type=int, help="Hard cap on completion POSTs, including retries")
    ap.add_argument("--max-output-tokens", type=int, help="Per-reply ceiling including reasoning")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--repair", action="store_true", help="Also schedule flagged archive runs")
    args = ap.parse_args(argv)
    if args.execute and args.max_usd is None and args.max_calls is None:
        ap.error("Supply --max-usd or --max-calls with --execute")
    if args.execute and not (args.benchmark or args.preset):
        ap.error("Choose a benchmark or preset explicitly before executing")
    if args.benchmark and args.benchmarks:
        ap.error("--benchmarks is for presets only")
    if args.out_dir and args.results_dir:
        ap.error("Choose --out-dir or --results-dir")
    if not args.benchmark and any((args.conditions, args.suite, args.out_dir, args.task_suite)):
        ap.error("--suite, --conditions, --task-suite and --out-dir require --benchmark")
    if any(v is not None and v <= 0 for v in (args.max_output_tokens, args.cores, args.run_workers, args.concurrency)):
        ap.error("Token, core, worker and concurrency limits must be positive")
    if args.max_usd is not None and (not math.isfinite(args.max_usd) or args.max_usd < 0):
        ap.error("Invalid --max-usd")
    if min(args.slot_retries, args.cpu_core, args.repeat_id, args.max_calls or 0) < 0:
        ap.error("Retry, core index, repeat ID and call budget cannot be negative")
    if not args.benchmark:
        args.preset = args.preset or "screen"
    return args


def main():
    args = parse_args()
    try:
        if args.verify:
            verify_repo()
        else:
            dispatch(args)
    except (BudgetExceededError, FatalAuthError, RequestRejectedError, ValueError) as exc:
        sys.exit(f"Stopped: {exc}")


if __name__ == "__main__":
    main()
