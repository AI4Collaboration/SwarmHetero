#!/usr/bin/env python3
"""Deep mechanistic inspection of pilot_v1 runs: complementarity, crossover, correlations, and audits."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analyze import load_runs, run_analysis, summarize_condition
from swarm_diversity.config import CONDITIONS_BY_ID, PILOT_CONDITIONS, PILOT_TASKS
from swarm_diversity.metrics import geometric_mean, harmonic_mean


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/pilot_v1")
    report_path = run_analysis(run_dir)
    records = load_runs(run_dir / "runs.jsonl")
    by_cond = defaultdict(dict)
    for r in records:
        by_cond[r["condition_id"]][r["task_name"]] = r

    all_cids = [c.condition_id for c in PILOT_CONDITIONS if c.condition_id in by_cond]
    tasks = [t.name for t in PILOT_TASKS if all(t.name in by_cond[cid] for cid in all_cids)]
    print(f"Loaded {len(records)} records across {len(all_cids)} conditions and {len(tasks)} common tasks.\n")

    # 1. Cross-model complementarity on W0 homogeneous baselines
    homo_cids = ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"]
    if all(c in by_cond for c in homo_cids):
        print("=== 1. Cross-Model Complementarity (W0 Homogeneous Baselines, Sealed Test) ===")
        wins = Counter()
        oracle_test = []
        oracle_ood = []
        for t in tasks:
            vals = {c: by_cond[c][t]["test_speedup"] for c in homo_cids}
            o_vals = {c: by_cond[c][t]["ood_speedup"] for c in homo_cids}
            best_c = max(vals, key=vals.get)
            wins[best_c] += 1
            oracle_test.append(max(vals.values()))
            oracle_ood.append(max(o_vals.values()))
            print(
                f"  {t:28s} | D={vals['W0_D_H0_island']:7.2f}x | K={vals['W0_K_H0_island']:7.2f}x | "
                f"G={vals['W0_G_H0_island']:7.2f}x | best={best_c.split('_')[1]}"
            )
        print(f"  Per-model wins: {dict(wins)}")
        print(f"  3-model Homogeneous Oracle-Max (3x budget ceiling): Test HM={harmonic_mean(oracle_test):.2f}x, Test GM={geometric_mean(oracle_test):.2f}x, OOD HM={harmonic_mean(oracle_ood):.2f}x\n")

    # 2. Per-task comparison of key ladder conditions
    key_cids = [
        "W0_D_H0_island",
        "W0_K_H0_island",
        "W0_G_H0_island",
        "W2_DKG_H0_island",
        "W0_G_H1_persona_island",
        "W0_G_H2_skills_island",
        "W0_G_H3_harness_island",
        "W0_D_H3_harness_island",
        "W2_DKG_H3_island",
        "W2_DKG_H3_isolated",
        "W2_DKG_H3_shared",
    ]
    key_cids = [c for c in key_cids if c in by_cond]
    print("=== 2. Per-Task Sealed Test Speedups (Key Conditions) ===")
    header = f"{'Task':26s} | " + " | ".join(f"{c[:12]:>12s}" for c in key_cids)
    print(header)
    print("-" * len(header))
    for t in tasks:
        vals = [f"{by_cond[c][t]['test_speedup']:11.2f}x" for c in key_cids]
        print(f"{t:26s} | " + " | ".join(vals))
    print()

    # 3. Realized Diversity vs Performance Correlations across all condition-task pairs (within-task centered)
    df_rows = []
    for r in records:
        if r["task_name"] not in tasks:
            continue
        df_rows.append({
            "condition_id": r["condition_id"],
            "task_name": r["task_name"],
            "log_test": math.log(max(r["test_speedup"], 1.0)),
            "log_ood": math.log(max(r["ood_speedup"], 1.0)),
            "k_valid": r["diversity"]["k_star_ast_valid"],
            "k_invalid": r["diversity"]["k_star_ast_invalid"],
            "k_all": r["diversity"]["k_star_ast_all"],
            "k_idea": r["diversity"]["k_star_idea_all"],
            "h_par": r["diversity"]["paradigm_entropy_bits"],
            "valid_rate": r["diversity"]["valid_rate"],
            "weight_ent": r["weight_entropy_bits"],
            "best_round": r["best_dev_round"],
            "peer_win": int(r["best_dev_received_peer"]),
        })
    df = pd.DataFrame(df_rows)
    # Within-task z-scored log test speedup (removes task difficulty variance)
    df["log_test_centered"] = df["log_test"] - df.groupby("task_name")["log_test"].transform("mean")
    df["log_ood_centered"] = df["log_ood"] - df.groupby("task_name")["log_ood"].transform("mean")

    print("=== 3. Within-Task Diversity-Performance Correlations (N={} runs) ===".format(len(df)))
    for col in ["k_valid", "k_invalid", "k_all", "k_idea", "h_par", "valid_rate", "weight_ent"]:
        r_t, p_t = stats.spearmanr(df[col], df["log_test_centered"])
        r_o, p_o = stats.spearmanr(df[col], df["log_ood_centered"])
        print(f"  {col:12s} vs centered log_test: rho={r_t:+.3f} (p={p_t:.4f}) | vs centered log_ood: rho={r_o:+.3f} (p={p_o:.4f})")
    print()

    # 4. Round-by-round progression & crossover attribution
    print("=== 4. Round-by-Round Dev Progression (GeoMean across tasks) & Peer-Exchange Win Rate ===")
    for cid in all_cids:
        recs = [by_cond[cid][t] for t in tasks]
        r_gms = [geometric_mean([r["round_best_dev"][i] for r in recs]) for i in range(4)]
        r34_wins = sum(1 for r in recs if r["best_dev_round"] >= 2)
        peer_wins = sum(1 for r in recs if r["best_dev_received_peer"])
        # Check how often round 3-4 strictly improved over round 2
        late_gain = sum(1 for r in recs if r["round_best_dev"][3] > r["round_best_dev"][1] * 1.05)
        print(
            f"  {cid:24s} | R1={r_gms[0]:6.2f}x -> R2={r_gms[1]:6.2f}x -> R3={r_gms[2]:6.2f}x -> R4={r_gms[3]:6.2f}x | "
            f"R3-4 win={r34_wins:2d}/{len(tasks)} | >5% late jump={late_gain:2d}/{len(tasks)} | peer_win={peer_wins:2d}/{len(tasks)}"
        )
    print()

    # 5. Model contribution inside mixed swarms (W2)
    for cid in ["W2_DKG_H0_island", "W2_DKG_H3_island", "W2_DKG_H3_isolated", "W2_DKG_H3_shared"]:
        if cid not in by_cond:
            continue
        winners = Counter(by_cond[cid][t]["best_dev_model"] for t in tasks)
        roles = Counter(by_cond[cid][t]["best_dev_role"] for t in tasks)
        print(f"  [{cid}] Winner models: {dict(winners)} | Winner roles: {dict(roles)}")

    # 6. Check failure / error modes & OOD generalization breakdown
    print("\n=== 6. Error Mode & Cython/Numba Adoption Summary ===")
    for cid in all_cids:
        recs = [by_cond[cid][t] for t in tasks]
        steps = [s for r in recs for s in r["steps"]]
        n_tot = len(steps)
        n_val = sum(1 for s in steps if s["dev_valid"])
        n_cy = sum(1 for s in steps if len(s.get("cython_code", "")) > 0)
        n_cy_ok = sum(1 for s in steps if len(s.get("cython_code", "")) > 0 and s["dev_valid"])
        n_nb = sum(1 for s in steps if "numba_jit" in s.get("paradigm_tags", []) and s["dev_valid"])
        errs = Counter(s["eval_error_type"] for s in steps if not s["dev_valid"])
        top_err = errs.most_common(2)
        print(
            f"  {cid:24s} | valid={n_val:3d}/{n_tot:3d} ({100*n_val/n_tot:4.1f}%) | "
            f"cython={n_cy_ok:2d}/{n_cy:2d} | numba_ok={n_nb:2d} | top_errs={top_err}"
        )

    print(f"\nUpdated report: {report_path}")


if __name__ == "__main__":
    main()
