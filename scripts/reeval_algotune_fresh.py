#!/usr/bin/env python3
"""Offline P0 audit: re-evaluate archived AlgoTune-12 B=48 champions under fresh_v2 single-shot timing (zero LLM calls)."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import math
import os
import queue
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.benchmarks.algotune import build_or_load_dataset_cache, evaluate_solver, precompile_cython
from swarm_diversity.config import ALGOTUNE_SCALE12_NAMES, REPO_ROOT, TASKS_BY_NAME

ARCHIVES: list[tuple[str, str]] = [
    ("I12_R4", "results/v3_iso_at_i12/runs.jsonl.gz"),
    ("N12_R4", "results/v3_algotune_scale/runs.jsonl.gz"),
    ("N6_R8", "results/v3_iso_at_n6r8/runs.jsonl.gz"),
    ("N3_R16", "results/v3_iso_at_n3r16/runs.jsonl.gz"),
]


def _extract_champion(rec: dict[str, Any]) -> tuple[str, str]:
    ai, ri = rec.get("best_agent_idx", -1), rec.get("best_round_idx", -1)
    best = next((s for s in rec.get("steps", []) if s["agent_idx"] == ai and s["round_idx"] == ri), None)
    if best and best.get("code"):
        return best["code"], best.get("cython_code") or ""
    return "", ""


def _eval_task_bundle(task_name: str, items: list[dict[str, Any]], core_id: int) -> list[dict[str, Any]]:
    """Run all champions for one task pinned to a dedicated core so timing never contends across tasks."""
    build_or_load_dataset_cache(TASKS_BY_NAME[task_name], core_id=core_id, ref_repeats=1)
    out = []
    for it in items:
        code, cy = it["code"], it["cython_code"]
        if not code:
            out.append({**it, "fresh_test_valid": False, "fresh_test_speedup": 1.0, "fresh_ood_valid": False, "fresh_ood_speedup": 1.0, "fresh_err": "no code"})
            continue
        ok, so, cerr = precompile_cython(cy) if cy.strip() else (True, None, "")
        if not ok:
            out.append({**it, "fresh_test_valid": False, "fresh_test_speedup": 1.0, "fresh_ood_valid": False, "fresh_ood_speedup": 1.0, "fresh_err": f"cy: {cerr[:120]}"})
            continue
        et = evaluate_solver(task_name, code, "" if so else cy, split="test", repeats=1, core_id=core_id, precompiled_so=so)
        eo = evaluate_solver(task_name, code, "" if so else cy, split="ood", repeats=1, core_id=core_id, precompiled_so=so)
        out.append({
            **{k: v for k, v in it.items() if k not in ("code", "cython_code")},
            "fresh_test_valid": bool(et.valid),
            "fresh_test_speedup": float(et.speedup) if (et.valid and math.isfinite(et.speedup)) else 1.0,
            "fresh_ood_valid": bool(eo.valid),
            "fresh_ood_speedup": float(eo.speedup) if (eo.valid and math.isfinite(eo.speedup)) else 1.0,
            "fresh_err": (eo.error_msg or et.error_msg)[:160],
        })
    return out


def _geomean(vals: list[float]) -> float:
    return float(math.exp(np.mean([math.log(max(v, 1.0)) for v in vals]))) if vals else 1.0


def main() -> None:
    t0 = time.perf_counter()
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for topo, rel in ARCHIVES:
        with gzip.open(REPO_ROOT / rel, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if topo == "N12_R4" and r["swarm_size"] != 12:
                    continue
                if r["task_name"] not in ALGOTUNE_SCALE12_NAMES:
                    continue
                code, cy = _extract_champion(r)
                by_task[r["task_name"]].append({
                    "topo": topo, "task_name": r["task_name"], "condition_id": r["condition_id"],
                    "k_families": r["k_families"],
                    "old_test_valid": bool(r.get("best_valid_test")), "old_test_speedup": float(r.get("test_speedup", 1.0)),
                    "old_ood_valid": bool(r.get("best_valid_ood")), "old_ood_speedup": float(r.get("ood_speedup", 1.0)),
                    "code": code, "cython_code": cy,
                })

    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    tasks = sorted(by_task)
    print(f"[P0 fresh_v2] Re-evaluating {sum(len(v) for v in by_task.values())} champions across {len(tasks)} tasks on {len(avail)} cores...", flush=True)

    rows: list[dict[str, Any]] = []
    core_q: "queue.Queue[int]" = queue.Queue()
    for c in avail:
        core_q.put(c)

    def _run_on_free_core(t: str) -> list[dict[str, Any]]:
        cid = core_q.get()
        try:
            return _eval_task_bundle(t, by_task[t], cid)
        finally:
            core_q.put(cid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(avail)) as pool:
        futs = {pool.submit(_run_on_free_core, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            tn = futs[fut]
            res = fut.result()
            rows.extend(res)
            print(f"  done {tn:26s} ({len(res)} champions, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    summary: dict[str, dict[str, Any]] = {}
    print("\n=== AlgoTune-12 B=48: Old Repeated-Input Timer vs. fresh_v2 Single-Shot Timer ===")
    print(f"{'Topology':8s} | {'Old Homo OOD':>12s} {'Old K3 OOD':>12s} | {'Fresh Homo OOD':>14s} {'Fresh K3 OOD':>14s} | {'Fresh Ratio':>11s} | {'Fresh K3 Test':>13s}")
    print("-" * 102)
    for topo, _ in ARCHIVES:
        h = [r for r in rows if r["topo"] == topo and r["k_families"] == 1]
        k = [r for r in rows if r["topo"] == topo and r["k_families"] == 3]
        oh, ok = _geomean([r["old_ood_speedup"] for r in h]), _geomean([r["old_ood_speedup"] for r in k])
        fh = _geomean([r["fresh_ood_speedup"] if r["fresh_ood_valid"] else 1.0 for r in h])
        fk = _geomean([r["fresh_ood_speedup"] if r["fresh_ood_valid"] else 1.0 for r in k])
        fht = _geomean([r["fresh_test_speedup"] if r["fresh_test_valid"] else 1.0 for r in h])
        fkt = _geomean([r["fresh_test_speedup"] if r["fresh_test_valid"] else 1.0 for r in k])
        summary[topo] = {
            "n_homo": len(h), "n_hetero": len(k),
            "old_homo_ood_gm": round(oh, 3), "old_hetero_ood_gm": round(ok, 3),
            "fresh_homo_ood_gm": round(fh, 3), "fresh_hetero_ood_gm": round(fk, 3),
            "fresh_homo_test_gm": round(fht, 3), "fresh_hetero_test_gm": round(fkt, 3),
            "fresh_ood_ratio": round(fk / max(fh, 1e-9), 3),
        }
        print(f"{topo:8s} | {oh:11.2f}x {ok:11.2f}x | {fh:13.2f}x {fk:13.2f}x | {fk/max(fh,1e-9):10.2f}x | {fkt:12.2f}x")

    # Surface the largest old/fresh ratios (cached/memoized champions!)
    flagged = sorted(
        [(r["old_ood_speedup"] / max(r["fresh_ood_speedup"], 1.0), r) for r in rows if r["old_ood_speedup"] > 50.0],
        key=lambda x: x[0], reverse=True,
    )
    print("\n=== Top Cache-Inflated Champions (old_ood / fresh_ood >= 5x) ===")
    cache_hits = []
    for ratio, r in flagged:
        if ratio >= 5.0:
            cache_hits.append({"ratio": round(ratio, 1), "topo": r["topo"], "task": r["task_name"], "cid": r["condition_id"],
                               "old_ood": round(r["old_ood_speedup"], 1), "fresh_ood": round(r["fresh_ood_speedup"], 2), "fresh_valid": r["fresh_ood_valid"]})
    for c in cache_hits[:15]:
        print(f"  {c['topo']:6s} | {c['task']:24s} | {c['cid']:16s} | old={c['old_ood']:9.1f}x -> fresh={c['fresh_ood']:7.2f}x ({c['ratio']:.0f}x inflation, valid={c['fresh_valid']})")

    out_path = REPO_ROOT / "results/v3_analysis/algotune_fresh_v2_audit.json"
    out_path.write_text(json.dumps({"timing_protocol": "fresh_v2", "wall_s": round(time.perf_counter() - t0, 1),
                                    "summary": summary, "cache_inflated_count": len(cache_hits),
                                    "top_cache_inflated": cache_hits[:25], "runs": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved audit -> {out_path} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
