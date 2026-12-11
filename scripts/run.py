#!/usr/bin/env python3
"""Unified CLI for SwarmHetero: run benchmarks, presets (smoke/three_axis/wave2/core/scaling/iso/all), merge & verify."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.benchmarks import (
    ADRS_4_TASKS, ADRSAdapter, ALEBenchAdapter, ALPHAEVOLVE_16_TASKS, AlgoTuneAdapter, AlphaEvolveAdapter,
    ensure_adrs_cache, load_ale_problem, verify_cython_toolchain,
)
from swarm_diversity.benchmarks.algotune import build_or_load_dataset_cache
from swarm_diversity.client import BudgetExceededError, FatalAuthError, OpenRouterClient, resolve_chat_completions_url, resolve_model_id
from swarm_diversity.config import (
    ALE_25_FAST_TASKS, ALE_SCALE8_TASKS, ALGOTUNE_55_TASKS, ALGOTUNE_SCALE12_NAMES,
    CONDITIONS_BY_ID, REPO_ROOT, RESULTS_DIR, SUITE_ID_MAP, TASKS_BY_NAME,
)
from swarm_diversity.swarm import (
    acquire_runner_lock, compress_run_dir_deterministic, count_transport_errors,
    iter_jsonl_records, load_completed_keys, run_swarm, write_deterministic_gz,
)


def _resolve_tasks(bm: str, tasks: list[str] | None, task_suite: str) -> list[str]:
    if tasks:
        return list(tasks)
    if bm == "adrs":
        return list(ADRS_4_TASKS)
    if bm == "alphaevolve":
        return list(ALPHAEVOLVE_16_TASKS)
    if bm == "algotune":
        return list(ALGOTUNE_SCALE12_NAMES if task_suite == "scale12" else [t.name for t in ALGOTUNE_55_TASKS])
    return list(ALE_SCALE8_TASKS if task_suite == "scale8" else ALE_25_FAST_TASKS)


async def run_benchmark(args: argparse.Namespace) -> None:
    bm: str = args.benchmark
    out_dir = Path(args.out_dir) if args.out_dir else (RESULTS_DIR / f"{bm}_{args.suite}")
    tkey = "problem_id" if bm == "alebench" else "task_name"
    lock = acquire_runner_lock(out_dir, bm)
    cond_ids = args.conditions or list(SUITE_ID_MAP[args.suite])
    tasks = _resolve_tasks(bm, args.tasks, args.task_suite)

    probs = {}
    if bm == "adrs":
        ensure_adrs_cache()
    elif bm == "algotune":
        for tn in tasks:
            build_or_load_dataset_cache(TASKS_BY_NAME[tn], core_id=args.cpu_core)
    elif bm == "alebench":
        probs = {pid: load_ale_problem(pid) for pid in tasks}

    done = {k for k in load_completed_keys(out_dir, tkey) if k[0] in set(cond_ids) and k[1] in set(tasks)}
    jobs = [(cid, t) for t in tasks for cid in cond_ids if (cid, t) not in done]
    total = len(tasks) * len(cond_ids)
    max_n = max((CONDITIONS_BY_ID[c].swarm_size for c in cond_ids), default=3)
    eff_workers = min(args.run_workers, max(4, args.concurrency // max(1, max_n)))
    print(f"[{bm} | {args.suite}] total={total} done={len(done)} remaining={len(jobs)} workers={eff_workers}", flush=True)

    fatal_err: str | None = None
    if jobs:
        client = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd, timeout_s=1200.0)
        if not args.skip_preflight:
            await client.preflight_check()
        sem = asyncio.Semaphore(eff_workers)
        eval_sem = asyncio.Semaphore(max(4, min(16, os.cpu_count() or 4)))
        eval_lock, wlock = asyncio.Lock(), asyncio.Lock()
        abort_ev = asyncio.Event()
        dev_cache: OrderedDict = OrderedDict()
        done_now, t0 = 0, time.perf_counter()

        async def _worker(cid: str, tid: str) -> None:
            nonlocal done_now, fatal_err
            if abort_ev.is_set():
                return
            async with sem:
                if abort_ev.is_set():
                    return
                cond = CONDITIONS_BY_ID[cid]
                adapter = (
                    ADRSAdapter(tid, eval_sem) if bm == "adrs"
                    else AlphaEvolveAdapter(tid, eval_sem) if bm == "alphaevolve"
                    else AlgoTuneAdapter(tid, eval_lock, dev_cache, cpu_core=args.cpu_core) if bm == "algotune"
                    else ALEBenchAdapter(probs[tid], eval_sem)
                )
                best_rec, best_err = None, 10**9
                for _ in range(max(1, args.max_run_retries + 1)):
                    if abort_ev.is_set():
                        return
                    try:
                        rec = await run_swarm(client, cond, adapter)
                    except (BudgetExceededError, FatalAuthError) as exc:
                        fatal_err = f"{type(exc).__name__}: {exc}"
                        abort_ev.set()
                        print(f"[{bm} ABORT] {fatal_err}", flush=True)
                        return
                    except Exception as exc:
                        print(f"[JOB ERROR] {cid} | {tid}: {type(exc).__name__}: {exc}", flush=True)
                        return
                    ne = count_transport_errors(rec)
                    if ne < best_err:
                        best_err, best_rec = ne, rec
                    if ne < max(1, len(rec.get("steps", [])) // 4):
                        break
                assert best_rec is not None
                async with wlock:
                    with open(out_dir / "runs.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(best_rec) + "\n")
                    done_now += 1
                    el = time.perf_counter() - t0
                    eta = (len(jobs) - done_now) / max(done_now / max(el, 1.0), 1e-6) / 60.0
                    sc = float(best_rec.get("priv_performance") if bm == "alebench" else (best_rec.get("ood_speedup") if bm == "algotune" else best_rec.get("sealed_score", 0.0)))
                    print(f"  [{len(done)+done_now:3d}/{total}] {cid:20s} | {tid:24s} | out={sc:8.2f} | err={best_err} | ${best_rec['total_usd']:.2f} (ETA={eta:.1f}m)", flush=True)

        try:
            await asyncio.gather(*[_worker(c, t) for c, t in jobs])
            print(f"[{bm}] Client stats: {client.stats()}", flush=True)
        finally:
            await client.aclose()

    if gz := compress_run_dir_deterministic(out_dir, tkey):
        print(f"[{bm}] Compressed -> {gz}", flush=True)
    lock.close()
    if fatal_err:
        sys.exit(2)


def _remaining_counts(bm: str, suite: str, out_rel: str, tasks: list[str], conds: list[str] | None = None) -> tuple[int, int, int]:
    """Return (done, total, remaining_llm_calls) purely from local archives without making API calls."""
    tkey = "problem_id" if bm == "alebench" else "task_name"
    cids = conds or list(SUITE_ID_MAP[suite])
    done_keys: set[tuple[str, str]] = set()
    for d in [REPO_ROOT / out_rel, *REPO_ROOT.glob(f"{out_rel}_c*")]:
        done_keys |= load_completed_keys(d, tkey)
    tset, cset = set(tasks), set(cids)
    matched = {(c, t) for c, t in done_keys if c in cset and t in tset}
    rem_calls = sum(CONDITIONS_BY_ID[c].swarm_size * CONDITIONS_BY_ID[c].rounds for c in cids for t in tasks if (c, t) not in matched)
    return len(matched), len(tasks) * len(cids), rem_calls


async def run_preset(args: argparse.Namespace) -> None:
    py, bms = sys.executable, set(args.benchmarks)
    n_cores = args.cores or (os.cpu_count() or 4)
    has_ts, at_cores = shutil.which("taskset") is not None, max(1, min(n_cores, 8))
    pc = max(16, args.concurrency // max(1, min(len(bms), 4)))
    pin = lambda c, cmd: (["taskset", "-c", str(c)] + cmd) if has_ts else cmd
    base = lambda bm, suite, out, extra=(): [py, "scripts/run.py", "--benchmark", bm, "--suite", suite, "--out-dir", out, "--concurrency", str(pc), "--max-usd", str(args.max_usd), "--skip-preflight", *extra]
    at_sh = lambda suite, out, tlist: [pin(i, base("algotune", suite, f"{out}_c{i}" if len(tlist) > 1 and at_cores > 1 else out, ["--cpu-core", str(i), "--tasks", *tlist[i::at_cores]])) for i in range(min(at_cores, len(tlist)))]

    waves: list[tuple[str, list[list[str]], list[tuple[str, str, str, list[str], list[str] | None]]]] = []
    if args.preset == "smoke":
        sm = [("adrs", "adrs_cant_be_late", "results/smoke_adrs"), ("alphaevolve", "ae_erdos_minimum_overlap", "results/smoke_ae"),
              ("algotune", "graph_coloring_assign", "results/smoke_at"), ("alebench", "ahc002", "results/smoke_ale")]
        cmds, meta = [], []
        for bm, t, out in sm:
            if bm in bms:
                c = base(bm, "v3_n3", out, ["--tasks", t, "--conditions", "V3_N3_K1_DDD", "V3_N3_K3_DKG"])
                cmds.append(pin(0, c) if bm == "algotune" else c)
                meta.append((bm, "v3_n3", out, [t], ["V3_N3_K1_DDD", "V3_N3_K3_DKG"]))
        waves.append(("Smoke (4 Benchmarks)", cmds, meta))

    if args.preset == "three_axis":
        for sid, tag, label in [("v3_n3r16_decode", "decode", "Decoding Hetero T=(0.1,0.4,0.9)"),
                                ("v3_n3r16_prompt_p1", "prompt_p1", "2x2 Weight x Epistemic Prompt P1")]:
            cmds, meta = [], []
            if "algotune" in bms:
                cmds.extend(at_sh(sid, f"results/v3_three_axis_at_{tag}", list(ALGOTUNE_SCALE12_NAMES)))
                meta.append(("algotune", sid, f"results/v3_three_axis_at_{tag}", list(ALGOTUNE_SCALE12_NAMES), None))
            if "alebench" in bms:
                cmds.append(base("alebench", sid, f"results/v3_three_axis_ale_{tag}", ["--task-suite", "scale8"]))
                meta.append(("alebench", sid, f"results/v3_three_axis_ale_{tag}", list(ALE_SCALE8_TASKS), None))
            waves.append((f"Three-Axis Slice (N=3xR=16): {label}", cmds, meta))

    if args.preset in ("wave2", "iso", "all"):
        iso_list = (
            [("v3_i12_r4", "i12"), ("v3_n24_r2", "n24r2"), ("v3_n48_r1", "n48r1"), ("v3_s1_r48", "s1r48")]
            if args.preset == "wave2"
            else [("v3_i12_r4", "i12"), ("v3_n6_r8", "n6r8"), ("v3_n3_r16", "n3r16"), ("v3_n24_r2", "n24r2"), ("v3_n48_r1", "n48r1"), ("v3_s1_r48", "s1r48")]
        )
        for sid, tag in iso_list:
            cmds, meta = [], []
            for bm, sh, ts, extra in [
                ("adrs", "adrs", list(ADRS_4_TASKS), ()), ("alphaevolve", "ae", list(ALPHAEVOLVE_16_TASKS), ()),
                ("alebench", "ale", list(ALE_SCALE8_TASKS), ("--task-suite", "scale8")), ("algotune", "at", list(ALGOTUNE_SCALE12_NAMES), ()),
            ]:
                if bm not in bms:
                    continue
                out = f"results/v3_iso_{sh}_{tag}"
                done_n, tot_n, _ = _remaining_counts(bm, sid, out, ts)
                if done_n == tot_n:
                    continue
                cmds.extend(at_sh(sid, out, ts) if bm == "algotune" else [base(bm, sid, out, extra)])
                meta.append((bm, sid, out, ts, None))
            if cmds:
                waves.append((f"Iso-Budget B=48: {sid}", cmds, meta))

    if args.preset in ("core", "all"):
        cmds, meta = [], []
        for bm, out, ts, extra in [
            ("adrs", "results/v3_adrs_n3", list(ADRS_4_TASKS), ()), ("alphaevolve", "results/v3_alphaevolve_n3", list(ALPHAEVOLVE_16_TASKS), ()),
            ("alebench", "results/v3_alebench_n3", list(ALE_25_FAST_TASKS), ("--task-suite", "fast25")), ("algotune", "results/v3_algotune_n3", [t.name for t in ALGOTUNE_55_TASKS], ()),
        ]:
            if bm in bms:
                cmds.extend(at_sh("v3_n3", out, ts) if bm == "algotune" else [base(bm, "v3_n3", out, extra)])
                meta.append((bm, "v3_n3", out, ts, None))
        waves.append(("V3 Core Progressive Heterogeneity K=1->3 (100T)", cmds, meta))

    if args.preset in ("scaling", "all"):
        cmds, meta = [], []
        for bm, sid, out, ts, extra in [
            ("adrs", "v3_scale", "results/v3_adrs_scale", list(ADRS_4_TASKS), ()), ("adrs", "v3_n18", "results/v3_adrs_n18", list(ADRS_4_TASKS), ()),
            ("alphaevolve", "v3_scale", "results/v3_alphaevolve_scale", list(ALPHAEVOLVE_16_TASKS), ()), ("alphaevolve", "v3_n18", "results/v3_alphaevolve_n18", list(ALPHAEVOLVE_16_TASKS), ()),
            ("alebench", "v3_scale", "results/v3_alebench_scale", list(ALE_SCALE8_TASKS), ("--task-suite", "scale8")), ("algotune", "v3_scale", "results/v3_algotune_scale", list(ALGOTUNE_SCALE12_NAMES), ()),
        ]:
            if bm in bms:
                cmds.extend(at_sh(sid, out, ts) if bm == "algotune" else [base(bm, sid, out, extra)])
                meta.append((bm, sid, out, ts, None))
        waves.append(("Multi-Point Scaling N=6,12,18", cmds, meta))

    print(f"=== SwarmHetero Orchestrator | preset={args.preset} | {resolve_chat_completions_url()} ===", flush=True)
    print(f"  Models (D/K/G): {resolve_model_id('deepseek')} | {resolve_model_id('kimi')} | {resolve_model_id('glm')}", flush=True)
    if "algotune" in bms:
        ok, info = verify_cython_toolchain()
        print(f"  AlgoTune C++  : {'OK' if ok else 'WARN'} ({info})", flush=True)

    if args.dry_run:
        grand_rem_runs = grand_rem_calls = 0
        for title, cmds, meta in waves:
            print(f"\n[DRY-RUN] {title} ({len(cmds)} workers):")
            for bm, sid, out, ts, cids in meta:
                d, tot, rc = _remaining_counts(bm, sid, out, ts, cids)
                grand_rem_runs += (tot - d); grand_rem_calls += rc
                print(f"  - {bm:11s} {sid:18s}: {d:3d}/{tot:3d} done -> {tot-d:3d} remaining runs ({rc:,} LLM calls) -> {out}")
        print(f"\n[DRY-RUN TOTAL REMAINING] {grand_rem_runs} runs | {grand_rem_calls:,} LLM calls")
        return

    if not args.skip_preflight:
        cl = OpenRouterClient(max_concurrency=args.concurrency, max_usd=args.max_usd)
        try: await cl.preflight_check()
        finally: await cl.aclose()
    for title, cmds, _ in waves:
        if not cmds:
            continue
        print(f"\n=== {title} ({len(cmds)} workers) ===", flush=True)
        procs = [await asyncio.create_subprocess_exec(*c, cwd=str(REPO_ROOT)) for c in cmds]
        rcs = await asyncio.gather(*(p.wait() for p in procs))
        if any(rc == 2 for rc in rcs):
            print("[ABORT] Fatal auth or budget stop signaled by worker; halting remaining waves.", flush=True)
            sys.exit(2)
    if args.preset != "smoke":
        merge_all_shards()
        subprocess.run([py, "-m", "swarm_diversity.analysis", "all"], cwd=str(REPO_ROOT), check=False)


def merge_all_shards() -> None:
    """Merge core-sharded runs into canonical deterministic runs.jsonl.gz and audit V3/Iso/Three-Axis coverage."""
    bm_info = [("adrs", "task_name", ADRS_4_TASKS, ADRS_4_TASKS), ("alphaevolve", "task_name", ALPHAEVOLVE_16_TASKS, ALPHAEVOLVE_16_TASKS),
               ("algotune", "task_name", [t.name for t in ALGOTUNE_55_TASKS], ALGOTUNE_SCALE12_NAMES), ("alebench", "problem_id", ALE_25_FAST_TASKS, ALE_SCALE8_TASKS)]
    specs = (
        [(f"v3_{bm}_n3", tk, tfull, SUITE_ID_MAP["v3_n3"]) for bm, tk, tfull, _ in bm_info]
        + [(f"v3_{bm}_scale", tk, tsc, SUITE_ID_MAP["v3_scale"]) for bm, tk, _, tsc in bm_info]
        + [("v3_openended_n18", "task_name", list(ADRS_4_TASKS) + list(ALPHAEVOLVE_16_TASKS), SUITE_ID_MAP["v3_n18"])]
        + [(f"v3_iso_{sh}_{tag}", tk, tsc, SUITE_ID_MAP[sid])
           for sid, tag in [("v3_i12_r4", "i12"), ("v3_n6_r8", "n6r8"), ("v3_n3_r16", "n3r16"), ("v3_n24_r2", "n24r2"), ("v3_n48_r1", "n48r1"), ("v3_s1_r48", "s1r48")]
           for sh, (_, tk, _, tsc) in zip(("adrs", "ae", "at", "ale"), bm_info)]
        + [(f"v3_three_axis_{sh}_{tag}", tk, ts, SUITE_ID_MAP[sid])
           for sid, tag in [("v3_n3r16_decode", "decode"), ("v3_n3r16_prompt_p1", "prompt_p1")]
           for sh, tk, ts in [("at", "task_name", ALGOTUNE_SCALE12_NAMES), ("ale", "problem_id", ALE_SCALE8_TASKS)]]
    )
    tot_d = tot_e = 0
    for rel, tk, tasks, cids in specs:
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        srcs = [REPO_ROOT / f"results/{rel}/runs.jsonl.gz", REPO_ROOT / f"results/{rel}/runs.jsonl"] + [p for d in REPO_ROOT.glob(f"results/{rel}_c*") for p in (d / "runs.jsonl.gz", d / "runs.jsonl")]
        for s in srcs:
            for r in iter_jsonl_records(s):
                k = (r.get("condition_id"), r.get(tk))
                if k[0] in set(cids) and k[1] in set(tasks) and (k not in dedup or count_transport_errors(r) < count_transport_errors(dedup[k])):
                    dedup[k] = r
        if dedup:
            write_deterministic_gz(REPO_ROOT / f"results/{rel}/runs.jsonl.gz", (dedup[k] for k in sorted(dedup)))
            print(f"  {rel:28s}: {len(dedup):4d}/{len(tasks)*len(cids):4d}")
        tot_d += len(dedup); tot_e += len(tasks) * len(cids)
    print(f"TOTAL VERIFIED RUNS: {tot_d}/{tot_e}")


def verify_repo() -> None:
    errs: list[str] = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for rel in ("README.md", "docs/GUIDE.md", "results/v3_analysis/v3_report.md", "results/v3_analysis/v3_iso_report.md"):
        p = REPO_ROOT / rel
        if not p.exists():
            errs.append(f"Missing doc: {rel}"); continue
        for m in link_re.finditer(p.read_text(encoding="utf-8")):
            tgt = m.group(1).strip().split("#")[0]
            if tgt and not tgt.startswith(("http://", "https://", "mailto:")) and not (p.parent / tgt).resolve().exists():
                errs.append(f"Broken link in {rel}: {tgt}")
    for rel in (".cursor/Dockerfile", ".cursor/environment.json", "scripts/setup_env.sh", "pyproject.toml"):
        if not (REPO_ROOT / rel).exists():
            errs.append(f"Missing env config: {rel}")
    if (REPO_ROOT / ".cursor/environment.json").exists() and "$schema" in json.loads((REPO_ROOT / ".cursor/environment.json").read_text()):
        errs.append(".cursor/environment.json must not include $schema")
    if errs:
        print("INTEGRITY CHECK FAILED:\n  - " + "\n  - ".join(errs)); sys.exit(1)
    print("ALL LINKS, ASSETS, ENV CONFIGS, AND REPO INTEGRITY CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="SwarmHetero unified runner, orchestrator, shard merger, and integrity verifier.")
    ap.add_argument("--preset", choices=["smoke", "three_axis", "wave2", "core", "scaling", "iso", "all"], default=None)
    ap.add_argument("--benchmark", choices=["adrs", "alphaevolve", "algotune", "alebench"], default=None)
    ap.add_argument("--benchmarks", nargs="+", choices=["adrs", "alphaevolve", "algotune", "alebench"], default=["adrs", "alphaevolve", "algotune", "alebench"])
    ap.add_argument("--suite", choices=sorted(SUITE_ID_MAP), default="v3_n3")
    ap.add_argument("--task-suite", choices=["all55", "scale12", "fast25", "scale8"], default="all55")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("SWARM_MAX_CONCURRENCY", "96")))
    ap.add_argument("--run-workers", type=int, default=32)
    ap.add_argument("--max-run-retries", type=int, default=2)
    ap.add_argument("--cpu-core", type=int, default=0)
    ap.add_argument("--cores", type=int, default=None)
    ap.add_argument("--max-usd", type=float, default=2000.0)
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify_repo()
    elif args.merge:
        merge_all_shards()
    elif args.benchmark:
        asyncio.run(run_benchmark(args))
    else:
        args.preset = args.preset or "all"
        asyncio.run(run_preset(args))


if __name__ == "__main__":
    main()
