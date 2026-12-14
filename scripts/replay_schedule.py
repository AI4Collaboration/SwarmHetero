#!/usr/bin/env python3
"""Compare launch orders at fixed historical per-call latency. No API or evaluator."""

from collections import Counter, deque
import heapq
from itertools import count, zip_longest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarm_diversity.archive import iter_jsonl_records
from swarm_diversity.config import RESULTS_DIR
from swarm_diversity.plan import PRIMARY_FOCUSED_BENCHMARKS, Plan, ordered_jobs, studies


def inputs():
    plans, traces = [], {}
    for study in studies("iso", PRIMARY_FOCUSED_BENCHMARKS):
        if study.suite != "v3_n3_r16":
            continue
        directory = RESULTS_DIR / study.name
        for record in iter_jsonl_records(directory / "runs.jsonl.gz"):
            steps = record["steps"]
            assert len(steps) == 48
            traces[record[study.task_key], record["condition_id"]] = [
                [(s["model_short_id"], s["latency_s"]) for s in steps[i:i + 3]]
                for i in range(0, len(steps), 3)
            ]
        pending = [(t, c) for t in study.tasks for c in study.conditions if (t, c) in traces]
        plans.append(Plan(study, directory, pending, 48 * len(pending), 0, 0))
    if not traces:
        raise RuntimeError("Missing N=3 R=16 histories")
    return plans, traces


def old_order(plans):
    # The previous run_all_plans sorted by condition, then task within each study.
    queues = [sorted(p.pending, key=lambda tc: (p.study.conditions.index(tc[1]), tc[0])) for p in plans]
    return [item for row in zip_longest(*queues) for item in row if item]


def replay(order, traces, workers, caps):
    """FIFO per family, one barrier per round, no local costs, retries or rate changes."""
    waiting = {model: deque() for model in caps}
    busy, outstanding = Counter(), Counter()
    events, serial = [], count()
    jobs = iter(order)

    def enqueue(job, idx):
        for model, delay in traces[job][idx]:
            waiting[model].append((job, idx, delay))
            outstanding[job] += 1

    for _ in range(min(len(order), workers)):
        enqueue(next(jobs), 0)
    clock = 0.0
    while True:
        for model, queue in waiting.items():
            while queue and busy[model] < caps[model]:
                job, idx, delay = queue.popleft()
                busy[model] += 1
                heapq.heappush(events, (clock + delay, next(serial), model, job, idx))
        if not events:
            return clock
        clock, _, model, job, idx = heapq.heappop(events)
        busy[model] -= 1
        outstanding[job] -= 1
        if not outstanding[job]:
            if idx + 1 < len(traces[job]):
                enqueue(job, idx + 1)
            elif (following := next(jobs, None)) is not None:
                enqueue(following, 0)


if __name__ == "__main__":
    plans, traces = inputs()
    previous = old_order(plans)
    current = [(task, cid) for _, task, cid in ordered_jobs(plans)]
    assert sorted(previous) == sorted(current) == sorted(traces)
    print(f"{len(current)} runs, {48 * len(current)} slots; simulated wall time, generation only")
    for workers in (8, 16, 32):
        caps = {"deepseek": 36, "kimi": 48, "glm": 12}
        old = replay(previous, traces, workers, caps)
        new = replay(current, traces, workers, caps)
        print(f"{workers} workers: {old:.1f}s -> {new:.1f}s ({1 - new / old:.1%} less)")
