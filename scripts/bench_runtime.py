#!/usr/bin/env python3
"""Offline performance checks. Never execute archived code or contact a model."""

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def elapsed(fn):
    started = time.perf_counter()
    value = fn()
    return (time.perf_counter() - started) * 1000, value


def archives():
    from swarm_diversity import analysis, plan
    from swarm_diversity.config import RESULTS_DIR

    paths = sorted(RESULTS_DIR.glob("v3_*/runs.jsonl.gz"))
    if not paths:
        raise RuntimeError("No V3 archives found")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        studies = plan.studies("all", plan.TASKS)

        def preview():
            return [plan.plan(s, root / s.name, "offline", archive=True) for s in studies]

        def scan():
            return [r for path in paths for r in analysis._iter_runs(path)]

        cold, plans = elapsed(preview)
        after_plan, rows = elapsed(scan)
        warm, again = elapsed(preview)
        assert plans == again
        # Use a real archive for a full decode -> merge -> encode -> reopen.
        src = RESULTS_DIR / "v3_iso_ae_n3r16" / "runs.jsonl.gz"
        dest = root / "pack"
        dest.mkdir()
        shutil.copyfile(src, dest / src.name)
        pack, count = elapsed(lambda: plan.consolidate(dest, "task_name"))
        read, summaries = elapsed(lambda: analysis._load_run_summaries(dest / src.name))
        with gzip.open(src) as a, gzip.open(dest / src.name) as b:
            key = lambda r: (r["condition_id"], r["task_name"])
            assert sorted(map(json.loads, a), key=key) == list(map(json.loads, b))
        assert len(summaries) == count
        payload = json.dumps(rows, sort_keys=True).encode()
        return dict(files=len(paths), runs=len(rows), summary_sha256=hashlib.sha256(payload).hexdigest(),
                    pending_calls=sum(p.calls for p in plans), cold_plan_ms=cold, warm_plan_ms=warm,
                    scan_after_plan_ms=after_plan, merge_ms=pack, merged_bytes=(dest / src.name).stat().st_size,
                    read_after_merge_ms=read)


def cpp(reps):
    from swarm_diversity.benchmarks import alebench as ale

    source = """#include <bits/stdc++.h>
int main() {
    std::vector<int> v{3, 5, 2, 4, 1};
    std::sort(v.begin(), v.end());
    std::cout << v.back() + OFFSET << '\\n';
}
"""
    with tempfile.TemporaryDirectory() as tmp, patch.multiple(
        ale, BIN_CACHE_DIR=Path(tmp), PUB_CACHE_DIR=Path(tmp), PRIV_CACHE_DIR=Path(tmp)
    ):
        evaluator = ale.ALEEvaluator(None)  # No problem data or judge needed to compile.
        setup, ready = elapsed(getattr(ale, "prepare_cpp_header", lambda: False))
        times = []
        for i in range(reps):
            code = source.replace("OFFSET", str(i))
            ms, (exe, err) = elapsed(lambda: evaluator._compile_cached(code))
            if err or exe is None:
                raise RuntimeError(err)
            assert subprocess.check_output([exe], timeout=2, env=ale.candidate_env()) == f"{5 + i}\n".encode()
            times.append(ms)
        return dict(header_ready=ready, setup_ms=setup, unique_builds=reps,
                    compile_median_ms=statistics.median(times), total_with_setup_ms=setup + sum(times))


def metrics():
    from swarm_diversity.config import RESULTS_DIR
    from swarm_diversity.swarm import compute_emergent_swarm_metrics, extract_cpp_features, iter_jsonl_records

    runs = list(iter_jsonl_records(RESULTS_DIR / "v3_iso_ale_n3r16" / "runs.jsonl.gz"))

    def measure():
        out = []
        for run in runs:
            best = next((s for s in run["steps"] if s["agent_idx"] == run["best_agent_idx"]
                         and s["round_idx"] == run["best_round_idx"]), None)
            out.append(compute_emergent_swarm_metrics(run["roster"], run["steps"], extract_cpp_features,
                                                       "pub_has_ac", best))
        return out

    ms, values = elapsed(measure)
    return dict(runs=len(values), cold_ms=ms,
                metrics_sha256=hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest())


async def stream():
    import httpx
    from swarm_diversity.client import OpenRouterClient

    def event(obj):
        return ("data: " + json.dumps(obj) + "\n\n").encode()

    n = 32768
    data = event({"id": "example", "model": "test", "provider": "fake", "choices": [
        {"index": 0, "delta": {"reasoning_content": "the"}, "finish_reason": None}]}) * n
    data += event({"choices": [{"delta": {"content": "end"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": n + 1}}) + b"data: [DONE]\n\n"
    client = OpenRouterClient(base_url="http://localhost", api_key="EMPTY", keep_reasoning=False)
    await client.aclose()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=data))
    times = []
    async with httpx.AsyncClient(transport=transport) as client._client:
        for _ in range(6):
            started = time.perf_counter()
            response = await client._send_once({}, True, started)
            times.append((time.perf_counter() - started) * 1000)
            assert response[3:6] == ("end", "", "stop")
    return dict(reasoning_events=n, median_ms=statistics.median(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Local checkout to measure")
    parser.add_argument("--cpp", type=int, default=0, help="Also compile this many distinct small C++ programs")
    parser.add_argument("--metrics", action="store_true", help="Recompute ALE 3x16 code and note metrics")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve() / "src"))
    with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, {
        "SWARM_PLAN_CACHE": cache, "SWARM_ANALYSIS_CACHE": cache, "SWARM_DISABLE_DISK_CACHE": "0",
    }):
        output = {"archives": archives(), "mock_stream": asyncio.run(stream())}
        if args.metrics:
            output["metrics"] = metrics()
        if args.cpp > 0:
            output["cpp"] = cpp(args.cpp)
        print(json.dumps(output, indent=2))
