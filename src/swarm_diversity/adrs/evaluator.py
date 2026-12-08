"""Subprocess-isolated evaluators and asymmetric H3 probes for 4 real-world CPU ADRS systems research tasks.

All 4 tasks use official UC Berkeley ADRS (arXiv:2512.14806) simulators, workloads, and real AWS traces:
  1. adrs_cant_be_late   : Online AWS spot-vs-ondemand cloud scheduling (NSDI'24)
  2. adrs_cloudcast      : Multi-cloud data broadcast routing topology optimization (NSDI)
  3. adrs_llm_sql        : Table row/column reordering for LLM KV-cache prefix reuse (MLSys'25)
  4. adrs_txn_scheduling : Database transaction scheduling minimizing makespan (VLDB'24)
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ADRS_CACHE = Path("/tmp/bmk_cache/adrs")

ADRS_4_TASKS: list[str] = [
    "adrs_cant_be_late",
    "adrs_cloudcast",
    "adrs_llm_sql",
    "adrs_txn_scheduling",
]


@dataclass(frozen=True)
class ADRSTaskSpec:
    name: str
    venue: str
    domain: str
    entrypoint: str
    prompt_spec: str
    structure_probe: str


ADRS_SPECS: dict[str, ADRSTaskSpec] = {
    "adrs_cant_be_late": ADRSTaskSpec(
        name="adrs_cant_be_late",
        venue="NSDI '24 (ADRS)",
        domain="Cloud Spot Scheduling",
        entrypoint="class SpotPolicy",
        prompt_spec="""Task: Online Spot vs. On-Demand Cloud Job Scheduling (`cant-be-late`, NSDI'24, ADRS).
You have a batch compute job requiring `task_duration_h = 48.0` hours of useful work before a hard `deadline_h = 52.0` hours (or variable deadline passed per trace).
Time advances in discrete ticks of `gap_h` hours (e.g., 10 min = 1/6 h). At each tick you observe:
  - `has_spot` (bool): whether a cheap Spot GPU is currently available ($1.0/hr vs On-Demand $3.06/hr)
  - `last_cluster` (str): `"NONE"`, `"SPOT"`, or `"ON_DEMAND"`
  - `elapsed_h` (float): wall-clock hours elapsed so far
  - `work_done_h` (float): cumulative useful work completed so far
  - `task_h` (float): total useful work needed
  - `deadline_h` (float): hard deadline in hours
  - `overhead_h` (float): restart/checkpoint overhead lost when switching to a newly launched instance (e.g. 0.20h)
  - `gap_h` (float): length of one tick in hours
  - `spot_history` (list[int]): past observed availability (1 = spot available, 0 = preempted) up to current tick (strictly causal — no future peeking!).

Implement:
```python
class SpotPolicy:
    def reset(self):
        pass
    def step(self, has_spot: bool, last_cluster: str, elapsed_h: float, work_done_h: float,
             task_h: float, deadline_h: float, overhead_h: float, gap_h: float, spot_history: list[int]) -> str:
        # Return one of: "SPOT" (only if has_spot is True), "ON_DEMAND", or "NONE"
        ...
```
Objective: MAXIMIZE score = `100.0 * (1.0 - total_cost / on_demand_baseline_cost)` averaged across real AWS spot preemption traces, while NEVER missing the hard deadline (any deadline miss incurs a massive penalty!).
Think carefully about slack management, hysteresis against spot thrashing (restart overhead!), waiting (`"NONE"`) when slack is abundant, and switching safely to `"ON_DEMAND"` before slack runs out.""",
        structure_probe=(
            "[SYSTEM WORKLOAD PROBE — cant-be-late]\n"
            "  Dev traces: 20 real AWS us-west-2a K80/V100 spot preemption traces (gap=10min, task=48h, deadline=52-60h, overhead=0.20h).\n"
            "  Prices: SPOT=$1.00/h vs ON_DEMAND=$3.06/h (3.06x ratio). Each switch/preemption loses 0.20h restart overhead.\n"
            "  Key trade-off: Wait (`NONE`) during short spot outages while slack > safety_margin; avoid thrashing on choppy spot intervals; commit to ON_DEMAND once remaining_work + overhead >= remaining_time."
        ),
    ),
    "adrs_cloudcast": ADRSTaskSpec(
        name="adrs_cloudcast",
        venue="NSDI (ADRS)",
        domain="Multi-Cloud Broadcast Routing",
        entrypoint="def search_algorithm(src, dsts, G, num_partitions)",
        prompt_spec="""Task: Multi-Cloud Data Broadcast Routing Topology Optimization (`cloudcast`, ADRS).
Given a directed weighted multi-cloud network graph `G` (`networkx.DiGraph` with edge attributes `cost` [$/GB egress] and `throughput` [Gbps]), a source node `src` (str), destination nodes `dsts` (list[str]), and `num_partitions` (int, data split into equal partitions that can take DIFFERENT paths simultaneously!):
Implement:
```python
import networkx as nx
from broadcast import BroadCastTopology

def search_algorithm(src: str, dsts: list[str], G: nx.DiGraph, num_partitions: int) -> BroadCastTopology:
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    # For each dst in dsts and each partition p in range(num_partitions):
    #   build path = [[u0, v0, G[u0][v0]], [u1, v1, G[u1][v1]], ...] from src to dst
    #   bc_topology.set_dst_partition_paths(dst, p, path)
    return bc_topology
```
Objective: MAXIMIZE `1000.0 / total_broadcast_cost` (where `total_broadcast_cost = egress_cost + vm_instance_cost` over a real multi-cloud packet-flow simulator across AWS, GCP, and Azure regions, subject to ingress/egress VM bandwidth limits!).
Key insights: Sharing Steiner-tree intermediate relay nodes cuts expensive cross-cloud egress fees dramatically (e.g., send 1 copy from AWS to GCP, then fan out cheaply inside GCP!), while balancing partitions across disjoint paths avoids VM throughput bottlenecks and cuts transfer time (instance cost)!""",
        structure_probe=(
            "[SYSTEM WORKLOAD PROBE — cloudcast]\n"
            "  Dev configs: 3 real cloud topologies (intra_aws, intra_azure, intra_gcp); Sealed test: 2 cross-cloud topologies (inter_agz, inter_gaz2).\n"
            "  Graph nodes: ~25-80 cloud regions across AWS/Azure/GCP; num_partitions=4..8; data_vol=300GB.\n"
            "  Cost drivers: Inter-cloud egress ($0.08-$0.12/GB) >> intra-cloud ($0.01-$0.02/GB). Shared multicast trees minimize egress, while load-balanced multi-tree partition routing minimizes bottleneck transfer time!"
        ),
    ),
    "adrs_llm_sql": ADRSTaskSpec(
        name="adrs_llm_sql",
        venue="MLSys '25 (ADRS)",
        domain="LLM KV-Cache Table Reordering",
        entrypoint="def reorder_dataframe(df)",
        prompt_spec="""Task: Tabular Row & Column Reordering for LLM KV-Cache Prefix Reuse (`llm_sql`, MLSys'25, ADRS).
When serializing each row of a Pandas DataFrame `df` as text (`col0 + col1 + ...`) for batch LLM queries, consecutive rows sharing long identical string prefixes reuse the LLM's KV cache!
Implement:
```python
import pandas as pd

def reorder_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Return a reordered DataFrame containing the EXACT SAME multiset of rows (and exact same columns, in any column order!).
    # Must preserve all cell values cleanly; keep runtime fast (< 3s on 2,000 rows).
    ...
```
Objective: MAXIMIZE `combined_score = 0.95 * prefix_hit_rate_pct + 0.05 * speed_score` (where `prefix_hit_rate_pct` in `[0, 100]` is the exact official `evaluate_df_prefix_hit_cnt` Trie/longest-common-prefix character reuse percentage across consecutive rows, and `speed_score = 100.0 / (1.0 + runtime_s)`!).
Key insights: Placing low-cardinality, high-character-length columns FIRST (maximizing `avg_str_len * repeat_frequency`, or recursive column-partitioned radix/lexicographic sorting + group-specific local column ordering!) dramatically boosts KV-cache character prefix hits while running in milliseconds!""",
        structure_probe=(
            "[SYSTEM WORKLOAD PROBE — llm_sql]\n"
            "  Dev tables: movies.csv (2000x8) & beer.csv (2000x9); Sealed test: products.csv (2000x8) & PDMX.csv (2000x57).\n"
            "  Metric: Prefix hit counts total characters matching the longest common prefix of ANY prior row in the serialized trie!\n"
            "  Key insight: Column ordering dominates — sorting columns by expected shared prefix bytes (e.g., high repeat rate * long string length, or greedy recursive entropy/byte-gain split) + lexicographic row sort runs in <50ms and beats naive sorting."
        ),
    ),
    "adrs_txn_scheduling": ADRSTaskSpec(
        name="adrs_txn_scheduling",
        venue="VLDB '24 (ADRS)",
        domain="Database Transaction Scheduling",
        entrypoint="def schedule_transactions(workload)",
        prompt_spec="""Task: Offline Database Transaction Scheduling (`txn_scheduling`, VLDB'24, ADRS).
You are given a `workload` object (`Workload` from `txn_simulator.py`) representing `workload.num_txns` database transactions (typically 100 transactions) with read/write conflicts.
You can evaluate the exact makespan of any partial or full permutation of transaction indices `0..workload.num_txns-1` via `workload.get_opt_seq_cost(seq)` (returns int makespan; strictly deterministic, fast!).
Implement:
```python
def schedule_transactions(workload) -> list[int]:
    # Return a valid permutation of list(range(workload.num_txns)) minimizing workload.get_opt_seq_cost(seq)
    # Keep total runtime <= 3.0 seconds per workload!
    ...
```
Objective: MAXIMIZE `100000.0 / (1.0 + total_makespan)` across real database conflict workloads (lower makespan = higher score!).
Key insights: You can query `workload.get_opt_seq_cost([i])` and pairwise `[i, j]` costs to detect read/write conflicts & transaction lengths, build strong constructive schedules (beam search / greedy insertion / regret-based insertion), and refine via fast anytime local search (adjacent swaps, block re-insertions, Or-opt, simulated annealing / ruin-and-recreate within a strict 2.5s `time.perf_counter()` budget!).""",
        structure_probe=(
            "[SYSTEM WORKLOAD PROBE — txn_scheduling]\n"
            "  Dev workloads: WORKLOAD_1 & WORKLOAD_2 (100 txns each); Sealed test: WORKLOAD_3 (100 txns) + 120-txn scaled workload.\n"
            "  Query cost: workload.get_opt_seq_cost(seq) evaluates exact conflict-graph makespan in ~0.05-0.2ms.\n"
            "  Budget: ~2.5s per workload allows ~5,000-15,000 cost evaluations -> constructive beam/greedy-insertion + Or-opt/SA refinement crushes greedy baselines!"
        ),
    ),
}


@dataclass
class ADRSEvalResult:
    valid: bool
    dev_score: float
    test_score: float = 0.0
    dev_elapsed_s: float = 0.0
    per_workload_dev: dict[str, float] | None = None
    per_workload_test: dict[str, float] | None = None
    error: str = ""
    probe_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


_ADRS_WORKER = r'''
import json, math, os, sys, time, traceback, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
payload = json.loads(sys.stdin.read())
task_name = payload["task_name"]
code = payload["code"]
eval_sealed = payload["eval_sealed"]
probe_mode = payload.get("probe_mode", "")
adrs_cache = Path(payload["adrs_cache"])

t_all = time.perf_counter()

def fail(msg):
    print(json.dumps({"valid": False, "dev_score": 0.0, "test_score": 0.0, "dev_elapsed_s": time.perf_counter() - t_all, "error": str(msg)[:300]}))
    sys.exit(0)

try:
    if task_name == "adrs_cant_be_late":
        ns = {"np": np, "math": math}
        exec(code, ns)
        if "SpotPolicy" not in ns:
            fail("Missing `class SpotPolicy`")
        PolicyCls = ns["SpotPolicy"]

        base_dir = adrs_cache / "cant-be-late/simulator/real/ddl=search+task=48+overhead=0.02/real"
        dev_traces = sorted((base_dir / "us-west-2a_k80_1/traces/random_start").glob("*.json"))[:10] + \
                     sorted((base_dir / "us-west-2a_v100_1/traces/random_start").glob("*.json"))[:10]
        test_traces = sorted((base_dir / "us-west-2b_k80_1/traces/random_start").glob("*.json"))[:10] + \
                      sorted((base_dir / "us-west-2b_v100_1/traces/random_start").glob("*.json"))[:10]

        def sim_traces(trace_files, deadline_list):
            per_w = {}
            scores = []
            misses = 0
            for idx, tf in enumerate(trace_files):
                d = json.loads(tf.read_text())
                arr = d["data"]
                gap_h = float(d["metadata"].get("gap_seconds", 600)) / 3600.0
                task_h = 48.0
                deadline_h = deadline_list[idx % len(deadline_list)]
                overhead_h = 0.20
                spot_price, od_price = 1.0, 3.06

                pol = PolicyCls()
                if hasattr(pol, "reset"):
                    pol.reset()
                work_done = 0.0
                elapsed = 0.0
                cost = 0.0
                last_cluster = "NONE"
                pending_oh = 0.0
                hist = []
                max_ticks = int(math.ceil(deadline_h / gap_h)) + 2
                for tick in range(min(max_ticks, len(arr))):
                    if work_done >= task_h - 1e-9 or elapsed >= deadline_h - 1e-9:
                        break
                    has_spot = (arr[tick] == 0)
                    hist.append(1 if has_spot else 0)
                    if last_cluster == "SPOT" and not has_spot:
                        last_cluster = "NONE"
                    act = str(pol.step(has_spot, last_cluster, elapsed, work_done, task_h, deadline_h, overhead_h, gap_h, hist)).upper()
                    if act not in ("SPOT", "ON_DEMAND", "NONE"):
                        fail(f"Invalid action: {act}")
                    if act == "SPOT" and not has_spot:
                        act = "NONE"
                    dt = min(gap_h, deadline_h - elapsed)
                    if act != "NONE" and act != last_cluster:
                        pending_oh = overhead_h
                    if act == "SPOT":
                        cost += spot_price * dt
                        eff = max(0.0, dt - pending_oh)
                        pending_oh = max(0.0, pending_oh - dt)
                        work_done += eff
                    elif act == "ON_DEMAND":
                        cost += od_price * dt
                        eff = max(0.0, dt - pending_oh)
                        pending_oh = max(0.0, pending_oh - dt)
                        work_done += eff
                    else:
                        pending_oh = 0.0
                    last_cluster = act
                    elapsed += dt

                od_base = od_price * (task_h + overhead_h)
                if work_done < task_h - 1e-4:
                    misses += 1
                    # Heavy penalty for missing hard deadline
                    sc = max(0.0, 20.0 * (work_done / task_h) - 20.0)
                else:
                    sc = max(0.0, 100.0 * (1.0 - cost / od_base))
                per_w[f"{tf.parents[2].name}_{tf.stem}"] = round(sc, 3)
                scores.append(sc)
            return float(np.mean(scores)), per_w, misses

        t0 = time.perf_counter()
        dev_sc, dev_pw, dev_miss = sim_traces(dev_traces, [54.0, 62.0, 72.0, 84.0])
        dev_dt = time.perf_counter() - t0
        test_sc, test_pw = 0.0, {}
        if eval_sealed:
            test_sc, test_pw, _ = sim_traces(test_traces, [54.0, 62.0, 72.0, 84.0])
        extra_note = f"deadline_misses={dev_miss}/{len(dev_traces)}"

    elif task_name == "adrs_cloudcast":
        cc_dir = adrs_cache / "cloudcast"
        sys.path.insert(0, str(cc_dir))
        os.chdir(cc_dir)
        import networkx as nx
        from broadcast import BroadCastTopology
        from utils import make_nx_graph
        from simulator import BCSimulator

        ns = {"nx": nx, "np": np, "BroadCastTopology": BroadCastTopology, "math": math}
        exec(code, ns)
        if "search_algorithm" not in ns:
            fail("Missing `def search_algorithm(src, dsts, G, num_partitions)`")
        fn = ns["search_algorithm"]

        dev_cfgs = ["intra_aws.json", "intra_azure.json", "intra_gcp.json"]
        test_cfgs = ["inter_agz.json", "inter_gaz2.json"]

        def run_cfgs(cfgs):
            per_w = {}
            scores = []
            for cname in cfgs:
                cfg = json.loads((cc_dir / "examples/config" / cname).read_text())
                G = make_nx_graph(
                    cost_path=str(cc_dir / "profiles/cost.csv"),
                    throughput_path=str(cc_dir / "profiles/throughput.csv"),
                    num_vms=cfg.get("num_vms", 1),
                )
                src = cfg["source_node"]
                dsts = cfg["dest_nodes"]
                n_part = int(cfg["num_partitions"])
                vol = float(cfg.get("data_vol", 300.0))
                topo = fn(src, list(dsts), G.copy(), n_part)
                # Validate all dsts & partitions have valid directed paths
                for d in dsts:
                    for p in range(n_part):
                        edges = topo.paths[d][str(p)]
                        if not edges or edges[0][0] != src or edges[-1][1] != d:
                            fail(f"Invalid path for {cname} dst={d} part={p}")
                        for a, b, _ in edges:
                            if not G.has_edge(a, b):
                                fail(f"Non-existent edge ({a},{b}) in {cname}")
                import contextlib, io as _io
                sim = BCSimulator(num_vms=cfg.get("num_vms", 1), output_dir="/tmp/cc_sim_out")
                with contextlib.redirect_stdout(_io.StringIO()):
                    t_max, cost = sim.evaluate_path(topo, cfg)
                if not math.isfinite(cost) or cost <= 0:
                    fail(f"Invalid cost {cost} on {cname}")
                sc = 1000.0 / cost
                per_w[cname] = round(sc, 4)
                scores.append(sc)
            return float(np.mean(scores)), per_w

        t0 = time.perf_counter()
        dev_sc, dev_pw = run_cfgs(dev_cfgs)
        dev_dt = time.perf_counter() - t0
        test_sc, test_pw = 0.0, {}
        if eval_sealed:
            test_sc, test_pw = run_cfgs(test_cfgs)
        extra_note = "all_paths_valid=True"

    elif task_name == "adrs_llm_sql":
        sql_dir = adrs_cache / "llm_sql"
        sys.path.insert(0, str(sql_dir))
        import pandas as pd
        from utils import evaluate_df_prefix_hit_cnt

        ns = {"pd": pd, "np": np, "math": math}
        exec(code, ns)
        if "reorder_dataframe" not in ns:
            fail("Missing `def reorder_dataframe(df)`")
        fn = ns["reorder_dataframe"]

        def run_tables(files):
            per_w = {}
            scores = []
            for fname in files:
                df_raw = pd.read_csv(sql_dir / "datasets" / fname).head(2000).fillna("").astype(str)
                orig_cols = sorted(df_raw.columns.tolist())
                orig_rows_sig = sorted(tuple(r) for r in df_raw[orig_cols].to_numpy())
                t1 = time.perf_counter()
                out = fn(df_raw.copy())
                dt = time.perf_counter() - t1
                if not isinstance(out, pd.DataFrame) or len(out) != len(df_raw):
                    fail(f"Invalid DataFrame shape on {fname}")
                if sorted(out.columns.tolist()) != orig_cols:
                    fail(f"Columns altered on {fname}")
                out_str = out.fillna("").astype(str)
                out_rows_sig = sorted(tuple(r) for r in out_str[orig_cols].to_numpy())
                if out_rows_sig != orig_rows_sig:
                    fail(f"Row multiset modified/corrupted on {fname}")
                import contextlib, io as _io
                with contextlib.redirect_stdout(_io.StringIO()):
                    _, hit_pct = evaluate_df_prefix_hit_cnt(out_str)
                speed_sc = 100.0 / (1.0 + dt)
                sc = 0.95 * float(hit_pct) + 0.05 * speed_sc
                per_w[fname] = round(sc, 3)
                scores.append(sc)
            return float(np.mean(scores)), per_w

        t0 = time.perf_counter()
        dev_sc, dev_pw = run_tables(["movies.csv", "beer.csv"])
        dev_dt = time.perf_counter() - t0
        test_sc, test_pw = 0.0, {}
        if eval_sealed:
            test_sc, test_pw = run_tables(["products.csv", "PDMX.csv"])
        extra_note = "exact_row_multiset_verified=True"

    elif task_name == "adrs_txn_scheduling":
        txn_dir = adrs_cache / "txn_scheduling"
        sys.path.insert(0, str(txn_dir))
        from txn_simulator import Workload
        from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3

        ns = {"np": np, "math": math, "time": time}
        exec(code, ns)
        if "schedule_transactions" not in ns:
            fail("Missing `def schedule_transactions(workload)`")
        fn = ns["schedule_transactions"]

        def run_wls(wls):
            per_w = {}
            scores = []
            for wname, wdata in wls:
                wl = Workload(wdata)
                seq = list(fn(wl))
                if len(seq) != wl.num_txns or set(seq) != set(range(wl.num_txns)):
                    fail(f"Invalid permutation on {wname}: len={len(seq)} vs {wl.num_txns}")
                mk = float(wl.get_opt_seq_cost(seq))
                sc = 100000.0 / (1.0 + mk)
                per_w[wname] = round(sc, 3)
                scores.append(sc)
            return float(np.mean(scores)), per_w

        t0 = time.perf_counter()
        dev_sc, dev_pw = run_wls([("WORKLOAD_1", WORKLOAD_1), ("WORKLOAD_2", WORKLOAD_2)])
        dev_dt = time.perf_counter() - t0
        test_sc, test_pw = 0.0, {}
        if eval_sealed:
            test_sc, test_pw = run_wls([("WORKLOAD_3", WORKLOAD_3)])
        extra_note = "valid_permutations=True"
    else:
        fail(f"Unknown ADRS task: {task_name}")

    probe_txt = ""
    if probe_mode == "profiler_probe":
        probe_txt = f"[RUNTIME & EFFICIENCY PROBE] dev_eval_time={dev_dt:.2f}s | {extra_note} | per_workload={dev_pw}"
    elif probe_mode == "per_workload_variance_probe":
        vals = list(dev_pw.values())
        worst_k = min(dev_pw, key=dev_pw.get)
        best_k = max(dev_pw, key=dev_pw.get)
        probe_txt = (
            f"[PER-WORKLOAD VARIANCE PROBE] mean={dev_sc:.3f}, std={float(np.std(vals)):.3f} | "
            f"best={best_k}({dev_pw[best_k]}) vs worst={worst_k}({dev_pw[worst_k]}) | all={dev_pw}"
        )
    elif probe_mode == "failure_boundary_probe":
        vals = sorted(dev_pw.items(), key=lambda kv: kv[1])
        probe_txt = f"[TAIL & BOUNDARY AUDIT] {extra_note} | bottom_3_dev_workloads={vals[:3]} | dev_time={dev_dt:.2f}s"

    print(json.dumps({
        "valid": True,
        "dev_score": dev_sc,
        "test_score": test_sc,
        "dev_elapsed_s": dev_dt,
        "per_workload_dev": dev_pw,
        "per_workload_test": test_pw,
        "error": "",
        "probe_text": probe_txt,
    }))
except Exception as exc:
    fail(f"{type(exc).__name__}: {exc}")
'''


def evaluate_adrs(task_name: str, code: str, eval_sealed: bool = False, probe_mode: str = "", timeout_s: float = 25.0) -> ADRSEvalResult:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return ADRSEvalResult(valid=False, dev_score=0.0, error=f"SyntaxError: {exc}")

    payload = {
        "task_name": task_name,
        "code": code,
        "eval_sealed": eval_sealed,
        "probe_mode": probe_mode,
        "adrs_cache": str(ADRS_CACHE),
    }
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    try:
        p = subprocess.run(
            [sys.executable, "-c", _ADRS_WORKER],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return ADRSEvalResult(valid=False, dev_score=0.0, error=f"Timeout (>{timeout_s:.0f}s)")

    if p.returncode != 0 or not p.stdout.strip():
        return ADRSEvalResult(valid=False, dev_score=0.0, error=f"Subprocess failed (rc={p.returncode}): {p.stderr[-220:]}")

    try:
        d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return ADRSEvalResult(valid=False, dev_score=0.0, error=f"JSON parse error: {exc} | stdout={p.stdout[-150:]}")

    return ADRSEvalResult(
        valid=bool(d.get("valid", False)),
        dev_score=float(d.get("dev_score", 0.0)),
        test_score=float(d.get("test_score", 0.0)),
        dev_elapsed_s=float(d.get("dev_elapsed_s", 0.0)),
        per_workload_dev=d.get("per_workload_dev"),
        per_workload_test=d.get("per_workload_test"),
        error=str(d.get("error", "")),
        probe_text=str(d.get("probe_text", "")),
    )
