"""UC Berkeley ADRS Systems benchmark (4 real-trace cloud/DB tasks, auto-provisioned) & SwarmAdapter."""

from __future__ import annotations

import ast
import asyncio
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from swarm_diversity.swarm import (
    OpenEndedAdapter,
    SINGLE_THREAD_BLAS_ENV,
    run_subprocess_pgrp,
)

ADRS_CACHE = Path(os.environ.get("SWARM_ADRS_CACHE", "/tmp/bmk_cache/adrs"))
ADRS_UPSTREAM_REPO = "https://github.com/lynnliu030/ADRS.git"
ADRS_4_TASKS: list[str] = ["adrs_cant_be_late", "adrs_cloudcast", "adrs_llm_sql", "adrs_txn_scheduling"]

_ADRS_SYSTEM = (
    "You are an autonomous distributed systems and database researcher solving an open-ended ADRS systems optimization problem. "
    "Optimize for both verified dev performance and strong generalization across unseen workloads/traces."
)


def ensure_adrs_cache() -> Path:
    req = [ADRS_CACHE / "cant-be-late/simulator/real", ADRS_CACHE / "cloudcast/broadcast.py", ADRS_CACHE / "llm_sql/utils.py", ADRS_CACHE / "txn_scheduling/txn_simulator.py"]
    if all(p.exists() for p in req):
        return ADRS_CACHE
    ADRS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(ADRS_CACHE.parent / ".adrs_provision.lock", "w", encoding="utf-8") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
        if all(p.exists() for p in req):
            return ADRS_CACHE
        tmp = Path(tempfile.mkdtemp(prefix="adrs_fetch_", dir=str(ADRS_CACHE.parent)))
        try:
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", ADRS_UPSTREAM_REPO, str(tmp)], check=True, capture_output=True, text=True, timeout=180)
            subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "openevolve/examples/ADRS/cant-be-late", "openevolve/examples/ADRS/cloudcast", "openevolve/examples/ADRS/llm_sql", "openevolve/examples/ADRS/txn_scheduling"], check=True, capture_output=True, text=True, timeout=180)
            ADRS_CACHE.mkdir(parents=True, exist_ok=True)
            for sub in ("cant-be-late", "cloudcast", "llm_sql", "txn_scheduling"):
                dst = ADRS_CACHE / sub
                if not dst.exists() and (tmp / "openevolve/examples/ADRS" / sub).exists():
                    shutil.copytree(tmp / "openevolve/examples/ADRS" / sub, dst)
            tgz = ADRS_CACHE / "cant-be-late/simulator/real_traces.tar.gz"
            if tgz.exists() and not (ADRS_CACHE / "cant-be-late/simulator/real").exists():
                with tarfile.open(tgz, "r:gz") as tf:
                    tf.extractall(path=tgz.parent)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return ADRS_CACHE


@dataclass(frozen=True)
class ADRSTaskSpec:
    name: str
    domain: str
    entrypoint: str
    prompt_spec: str


ADRS_SPECS: dict[str, ADRSTaskSpec] = {
    "adrs_cant_be_late": ADRSTaskSpec(
        "adrs_cant_be_late", "Cloud Spot Scheduling", "class SpotPolicy",
        """Task: Online Spot vs. On-Demand Cloud Job Scheduling (`cant-be-late`, NSDI'24, ADRS).
You have a batch compute job requiring `task_duration_h = 48.0` hours of useful work before a hard `deadline_h` (e.g. 54–84h).
At each tick of `gap_h` hours you observe `has_spot`, `last_cluster` ("NONE"/"SPOT"/"ON_DEMAND"), `elapsed_h`, `work_done_h`, `task_h`, `deadline_h`, `overhead_h` (0.20h switch restart overhead), `gap_h`, and causal `spot_history: list[int]`.
Implement:
```python
class SpotPolicy:
    def reset(self): pass
    def step(self, has_spot: bool, last_cluster: str, elapsed_h: float, work_done_h: float,
             task_h: float, deadline_h: float, overhead_h: float, gap_h: float, spot_history: list[int]) -> str:
        # Return "SPOT" (only if has_spot), "ON_DEMAND", or "NONE"
        ...
```
Objective: MAXIMIZE `100.0 * (1.0 - total_cost / on_demand_baseline_cost)` ($1.0/hr Spot vs $3.06/hr On-Demand) across real AWS traces while NEVER missing the hard deadline.""",
    ),
    "adrs_cloudcast": ADRSTaskSpec(
        "adrs_cloudcast", "Multi-Cloud Broadcast Routing", "def search_algorithm",
        """Task: Multi-Cloud Data Broadcast Routing Topology Optimization (`cloudcast`, ADRS).
Given directed weighted multi-cloud graph `G` (`nx.DiGraph` with edge attributes `cost` and `throughput`), `src`, `dsts`, and `num_partitions`:
```python
import networkx as nx
from broadcast import BroadCastTopology
def search_algorithm(src: str, dsts: list[str], G: nx.DiGraph, num_partitions: int) -> BroadCastTopology:
    bc_topology = BroadCastTopology(src, dsts, num_partitions)
    # bc_topology.set_dst_partition_paths(dst, p, [[u0, v0, G[u0][v0]], ...])
    return bc_topology
```
Objective: MAXIMIZE `1000.0 / total_broadcast_cost` (`egress_cost + vm_instance_cost`) over the multi-cloud packet-flow simulator.""",
    ),
    "adrs_llm_sql": ADRSTaskSpec(
        "adrs_llm_sql", "LLM KV-Cache Table Reordering", "def reorder_dataframe",
        """Task: Tabular Row & Column Reordering for LLM KV-Cache Prefix Reuse (`llm_sql`, MLSys'25, ADRS).
Implement `def reorder_dataframe(df: pd.DataFrame) -> pd.DataFrame:` returning a reordered DataFrame with the EXACT SAME multiset of rows and exact same columns (in any column order) in <3s on 2,000 rows.
Objective: MAXIMIZE `0.95 * prefix_hit_rate_pct + 0.05 * (100.0 / (1.0 + runtime_s))`.""",
    ),
    "adrs_txn_scheduling": ADRSTaskSpec(
        "adrs_txn_scheduling", "Database Transaction Scheduling", "def schedule_transactions",
        """Task: Offline Database Transaction Scheduling (`txn_scheduling`, VLDB'24, ADRS).
Given `workload` (`workload.num_txns`, deterministic `workload.get_opt_seq_cost(seq)`):
Implement `def schedule_transactions(workload) -> list[int]:` returning a valid permutation of `range(workload.num_txns)` in <= 3.0s per workload.
Objective: MAXIMIZE `100000.0 / (1.0 + total_makespan)`.""",
    ),
}


@dataclass
class ADRSEvalResult:
    valid: bool
    dev_score: float
    test_score: float = 0.0
    dev_elapsed_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WORKER = r'''
import contextlib, io, json, math, os, shutil, sys, tempfile, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
pl = json.loads(sys.stdin.read())
tname, code, eval_s, root = pl["task_name"], pl["code"], pl["eval_sealed"], Path(pl["adrs_cache"])
t_all = time.perf_counter()
def fail(m): print(json.dumps({"valid": False, "dev_score": 0.0, "test_score": 0.0, "dev_elapsed_s": time.perf_counter()-t_all, "error": str(m)[:300]})); sys.exit(0)
try:
    if tname == "adrs_cant_be_late":
        ns = {"np": np, "math": math}; exec(code, ns); Cls = ns["SpotPolicy"]
        bd = root / "cant-be-late/simulator/real/ddl=search+task=48+overhead=0.02/real"
        dev_f = sorted((bd / "us-west-2a_k80_1/traces/random_start").glob("*.json"))[:10] + sorted((bd / "us-west-2a_v100_1/traces/random_start").glob("*.json"))[:10]
        tst_f = sorted((bd / "us-west-2b_k80_1/traces/random_start").glob("*.json"))[:10] + sorted((bd / "us-west-2b_v100_1/traces/random_start").glob("*.json"))[:10]
        def sim(fs):
            scs = []
            for idx, tf in enumerate(fs):
                d = json.loads(tf.read_text()); arr = d["data"]; gap = float(d["metadata"].get("gap_seconds", 600))/3600.0
                th, dh, oh = 48.0, [54.0, 62.0, 72.0, 84.0][idx % 4], 0.20
                pol = Cls(); getattr(pol, "reset", lambda: None)()
                wd = el = cost = poh = 0.0; lc, hist = "NONE", []
                for tk in range(min(int(math.ceil(dh/gap))+2, len(arr))):
                    if wd >= th - 1e-9 or el >= dh - 1e-9: break
                    hs = arr[tk] == 0; hist.append(int(hs))
                    if lc == "SPOT" and not hs: lc = "NONE"
                    act = str(pol.step(hs, lc, el, wd, th, dh, oh, gap, hist)).upper()
                    if act not in ("SPOT", "ON_DEMAND", "NONE"): fail(f"Invalid action: {act}")
                    if act == "SPOT" and not hs: act = "NONE"
                    dt = min(gap, dh - el)
                    if act != "NONE" and act != lc: poh = oh
                    if act in ("SPOT", "ON_DEMAND"):
                        cost += (1.0 if act == "SPOT" else 3.06) * dt
                        wd += max(0.0, dt - poh); poh = max(0.0, poh - dt)
                    else: poh = 0.0
                    lc = act; el += dt
                od = 3.06 * (th + oh)
                scs.append(max(0.0, 20.0*(wd/th)-20.0) if wd < th - 1e-4 else max(0.0, 100.0*(1.0 - cost/od)))
            return float(np.mean(scs))
        t0 = time.perf_counter(); dev_sc = sim(dev_f); dev_dt = time.perf_counter() - t0
        test_sc = sim(tst_f) if eval_s else 0.0
    elif tname == "adrs_cloudcast":
        cd = root / "cloudcast"; sys.path.insert(0, str(cd)); os.chdir(cd)
        import networkx as nx
        from broadcast import BroadCastTopology
        from utils import make_nx_graph
        from simulator import BCSimulator
        ns = {"nx": nx, "np": np, "BroadCastTopology": BroadCastTopology, "math": math}; exec(code, ns); fn = ns["search_algorithm"]
        def run_c(cfgs):
            scs = []
            for cn in cfgs:
                cfg = json.loads((cd / "examples/config" / cn).read_text())
                G = make_nx_graph(str(cd/"profiles/cost.csv"), str(cd/"profiles/throughput.csv"), num_vms=cfg.get("num_vms", 1))
                topo = fn(cfg["source_node"], list(cfg["dest_nodes"]), G.copy(), int(cfg["num_partitions"]))
                for d in cfg["dest_nodes"]:
                    for p in range(int(cfg["num_partitions"])):
                        es = topo.paths[d][str(p)]
                        if not es or es[0][0] != cfg["source_node"] or es[-1][1] != d or any(not G.has_edge(a, b) for a, b, _ in es): fail(f"Invalid path in {cn}")
                cc_tmp = tempfile.mkdtemp(prefix="cc_sim_")
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        _, cost = BCSimulator(num_vms=cfg.get("num_vms", 1), output_dir=cc_tmp).evaluate_path(topo, cfg)
                finally:
                    shutil.rmtree(cc_tmp, ignore_errors=True)
                if not math.isfinite(cost) or cost <= 0: fail(f"Invalid cost {cost}")
                scs.append(1000.0 / cost)
            return float(np.mean(scs))
        t0 = time.perf_counter(); dev_sc = run_c(["intra_aws.json", "intra_azure.json", "intra_gcp.json"]); dev_dt = time.perf_counter() - t0
        test_sc = run_c(["inter_agz.json", "inter_gaz2.json"]) if eval_s else 0.0
    elif tname == "adrs_llm_sql":
        sd = root / "llm_sql"; sys.path.insert(0, str(sd))
        import pandas as pd
        from utils import evaluate_df_prefix_hit_cnt
        ns = {"pd": pd, "np": np, "math": math}; exec(code, ns); fn = ns["reorder_dataframe"]
        def run_t(fs):
            scs = []
            for fnm in fs:
                raw = pd.read_csv(sd / "datasets" / fnm).head(2000).fillna("").astype(str); cols = sorted(raw.columns.tolist())
                t1 = time.perf_counter(); out = fn(raw.copy()); dt = time.perf_counter() - t1
                if not isinstance(out, pd.DataFrame) or len(out) != len(raw) or sorted(out.columns.tolist()) != cols: fail(f"Invalid DF on {fnm}")
                os_ = out.fillna("").astype(str)
                if sorted(tuple(r) for r in os_[cols].to_numpy()) != sorted(tuple(r) for r in raw[cols].to_numpy()): fail(f"Row multiset mismatch on {fnm}")
                with contextlib.redirect_stdout(io.StringIO()): _, hit = evaluate_df_prefix_hit_cnt(os_)
                scs.append(0.95 * float(hit) + 0.05 * (100.0 / (1.0 + dt)))
            return float(np.mean(scs))
        t0 = time.perf_counter(); dev_sc = run_t(["movies.csv", "beer.csv"]); dev_dt = time.perf_counter() - t0
        test_sc = run_t(["products.csv", "PDMX.csv"]) if eval_s else 0.0
    elif tname == "adrs_txn_scheduling":
        td = root / "txn_scheduling"; sys.path.insert(0, str(td))
        from txn_simulator import Workload
        from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3
        ns = {"np": np, "math": math, "time": time}; exec(code, ns); fn = ns["schedule_transactions"]
        def run_w(wls):
            scs = []
            for wn, wd in wls:
                wl = Workload(wd); seq = list(fn(wl))
                if len(seq) != wl.num_txns or set(seq) != set(range(wl.num_txns)): fail(f"Invalid perm on {wn}")
                scs.append(100000.0 / (1.0 + float(wl.get_opt_seq_cost(seq))))
            return float(np.mean(scs))
        t0 = time.perf_counter(); dev_sc = run_w([("W1", WORKLOAD_1), ("W2", WORKLOAD_2)]); dev_dt = time.perf_counter() - t0
        test_sc = run_w([("W3", WORKLOAD_3)]) if eval_s else 0.0
    else:
        fail(f"Unknown ADRS task: {tname}")
    print(json.dumps({"valid": True, "dev_score": dev_sc, "test_score": test_sc, "dev_elapsed_s": dev_dt, "error": ""}))
except Exception as exc:
    fail(f"{type(exc).__name__}: {exc}")
'''


def evaluate_adrs(task_name: str, code: str, eval_sealed: bool = False, timeout_s: float = 25.0) -> ADRSEvalResult:
    ensure_adrs_cache()
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return ADRSEvalResult(False, 0.0, error=f"SyntaxError: {exc}")
    to, rc, out, err = run_subprocess_pgrp(
        [sys.executable, "-c", _WORKER],
        input_text=json.dumps({"task_name": task_name, "code": code, "eval_sealed": eval_sealed, "adrs_cache": str(ADRS_CACHE)}),
        timeout=timeout_s, env={**os.environ, **SINGLE_THREAD_BLAS_ENV},
    )
    if to:
        return ADRSEvalResult(False, 0.0, error=f"Timeout (>{timeout_s:.0f}s)")
    if rc != 0 or not out.strip():
        return ADRSEvalResult(False, 0.0, error=f"Subprocess failed (rc={rc}): {err[-220:]}")
    try:
        d = json.loads(out.strip().splitlines()[-1])
        return ADRSEvalResult(bool(d.get("valid")), float(d.get("dev_score", 0.0)), float(d.get("test_score", 0.0)), float(d.get("dev_elapsed_s", 0.0)), str(d.get("error", "")))
    except Exception as exc:
        return ADRSEvalResult(False, 0.0, error=f"JSON parse error: {exc}")


def ADRSAdapter(task_name: str, eval_sem: asyncio.Semaphore | None = None) -> OpenEndedAdapter:
    spec = ADRS_SPECS[task_name]
    def _fn(tn: str, code: str, sealed: bool) -> tuple[bool, float, float, float, str]:
        r = evaluate_adrs(tn, code, eval_sealed=sealed)
        return r.valid, r.dev_score, r.test_score, r.dev_elapsed_s, r.error
    return OpenEndedAdapter("adrs", task_name, spec.domain, spec.prompt_spec, _ADRS_SYSTEM, spec.entrypoint, _fn, eval_sem)
