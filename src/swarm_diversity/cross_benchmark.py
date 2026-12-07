"""Unified cross-benchmark meta-analysis & publication figures across AlgoTune, SRBench+LLM-SR, and ALE-Bench."""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, wilcoxon

from swarm_diversity.config import REPO_ROOT, SCALE30_CORE_IDS
from swarm_diversity.metrics import shannon_entropy_bits


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    runs = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def _paired_stats(a: list[float], b: list[float], n_boot: int = 5000) -> dict[str, Any]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diffs = va - vb
    mean_d = float(np.mean(diffs))
    rng = np.random.default_rng(202501)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    ties = len(diffs) - wins - losses
    nz = diffs[np.abs(diffs) > 1e-9]
    pval = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    return {
        "n": len(diffs),
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "delta": mean_d,
        "ci95": [lo, hi],
        "wilcoxon_p": pval,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _extract_benchmark_matrix(
    name: str,
    runs_path: Path,
    task_key: str,
    primary_fn: Any,
    ood_fn: Any,
    crash_fn: Any,
) -> dict[str, Any]:
    """Load deduplicated runs and normalize per-task z-scores for pooled meta-analysis."""
    raw = _load_jsonl(runs_path)
    dedup = {}
    for r in raw:
        cid = r["condition_id"]
        if cid in SCALE30_CORE_IDS:
            dedup[(cid, r[task_key])] = r
    runs = list(dedup.values())

    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_task_prim: dict[str, list[float]] = defaultdict(list)
    by_task_ood: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        t = r[task_key]
        cid = r["condition_id"]
        by_cond[cid][t] = r
        by_task_prim[t].append(float(primary_fn(r)))
        by_task_ood[t].append(float(ood_fn(r)))

    # Keep only tasks present across all 16 core conditions
    tasks = sorted(t for t in by_task_prim if all(t in by_cond[c] for c in SCALE30_CORE_IDS))
    t_prim_mu = {t: float(np.mean([primary_fn(by_cond[c][t]) for c in SCALE30_CORE_IDS])) for t in tasks}
    t_prim_sd = {t: max(float(np.std([primary_fn(by_cond[c][t]) for c in SCALE30_CORE_IDS])), 1e-6) for t in tasks}
    t_ood_mu = {t: float(np.mean([ood_fn(by_cond[c][t]) for c in SCALE30_CORE_IDS])) for t in tasks}
    t_ood_sd = {t: max(float(np.std([ood_fn(by_cond[c][t]) for c in SCALE30_CORE_IDS])), 1e-6) for t in tasks}

    z_prim: dict[str, dict[str, float]] = defaultdict(dict)
    z_ood: dict[str, dict[str, float]] = defaultdict(dict)
    raw_prim: dict[str, dict[str, float]] = defaultdict(dict)
    raw_ood: dict[str, dict[str, float]] = defaultdict(dict)
    crashes_by_cond: dict[str, tuple[int, int]] = {}

    for c in SCALE30_CORE_IDS:
        nc, nd = 0, 0
        for t in tasks:
            r = by_cond[c][t]
            pv = float(primary_fn(r))
            ov = float(ood_fn(r))
            raw_prim[c][t] = pv
            raw_ood[c][t] = ov
            z_prim[c][t] = (pv - t_prim_mu[t]) / t_prim_sd[t]
            z_ood[c][t] = (ov - t_ood_mu[t]) / t_ood_sd[t]
            c_hit, c_elig = crash_fn(r)
            nc += int(c_hit)
            nd += int(c_elig)
        crashes_by_cond[c] = (nc, nd)

    # Mechanistic correlations (within-task z-scored)
    corrs = {}
    for feat in ("weight_entropy_bits", "k_star_ast_valid", "k_star_ast_invalid", "k_star_ast_all"):
        xs, yp, yo = [], [], []
        for c in SCALE30_CORE_IDS:
            for t in tasks:
                r = by_cond[c][t]
                div = r.get("diversity", {})
                if feat == "weight_entropy_bits":
                    xv = shannon_entropy_bits(r.get("roster", []))
                else:
                    xv = float(div.get(feat, 0.0))
                xs.append(xv)
                yp.append(z_prim[c][t])
                yo.append(z_ood[c][t])
        rp, pp = spearmanr(xs, yp)
        ro, po = spearmanr(xs, yo)
        corrs[feat] = {
            "prim_rho": float(rp) if math.isfinite(rp) else 0.0,
            "prim_p": float(pp) if math.isfinite(pp) else 1.0,
            "ood_rho": float(ro) if math.isfinite(ro) else 0.0,
            "ood_p": float(po) if math.isfinite(po) else 1.0,
        }

    return {
        "name": name,
        "n_tasks": len(tasks),
        "tasks": tasks,
        "raw_prim": raw_prim,
        "raw_ood": raw_ood,
        "z_prim": z_prim,
        "z_ood": z_ood,
        "crashes": crashes_by_cond,
        "corrs": corrs,
        "total_usd": sum(float(by_cond[c][t].get("total_usd", 0.0)) for c in SCALE30_CORE_IDS for t in tasks),
    }


def _find_runs(d: Path) -> Path:
    if (d / "runs.jsonl").exists():
        return d / "runs.jsonl"
    if (d / "runs.jsonl.gz").exists():
        return d / "runs.jsonl.gz"
    raise FileNotFoundError(f"No runs.jsonl[.gz] in {d}")


def run_cross_benchmark_synthesis(
    algotune_dir: Path = REPO_ROOT / "results/scale30_v3",
    srbench_dir: Path = REPO_ROOT / "results/srbench_v1",
    alebench_dir: Path = REPO_ROOT / "results/alebench_v1",
    out_dir: Path = REPO_ROOT / "results/cross_benchmark",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    b1 = _extract_benchmark_matrix(
        name="AlgoTune (30 Tasks)",
        runs_path=_find_runs(algotune_dir),
        task_key="task_name",
        primary_fn=lambda r: math.log(max(float(r.get("test_speedup", 1.0)), 1e-6)),
        ood_fn=lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6)),
        crash_fn=lambda r: (
            float(r.get("best_dev_speedup", 1.0)) >= 2.0 and not bool(r.get("best_valid_ood", True)),
            float(r.get("best_dev_speedup", 1.0)) >= 2.0,
        ),
    )
    b2 = _extract_benchmark_matrix(
        name="SRBench+LLM-SR (24 Tasks)",
        runs_path=_find_runs(srbench_dir),
        task_key="task_name",
        primary_fn=lambda r: float(r.get("id_skill", 0.0)),
        ood_fn=lambda r: float(r.get("ood_skill", 0.0)),
        crash_fn=lambda r: (
            float(r.get("best_train_skill", 0.0)) >= 1.0 and (r.get("ood_nmse") is None or float(r.get("ood_nmse")) >= 1.0),
            float(r.get("best_train_skill", 0.0)) >= 1.0,
        ),
    )
    b3 = _extract_benchmark_matrix(
        name="ALE-Bench LITE (10 Tasks)",
        runs_path=_find_runs(alebench_dir),
        task_key="problem_id",
        primary_fn=lambda r: float(r.get("priv_performance", 0.0)),
        ood_fn=lambda r: float(r.get("priv_performance", 0.0)),  # private_lite IS sealed unseen generalization
        crash_fn=lambda r: (
            int(r.get("best_pub_ac", 0)) == int(r.get("best_pub_n", 5)) and int(r.get("priv_overall_score", 0)) == 0,
            int(r.get("best_pub_ac", 0)) == int(r.get("best_pub_n", 5)),
        ),
    )
    bms = [b1, b2, b3]

    w0_cids = ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"]
    w1_cids = ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island"]

    def get_z_vec(bm: dict[str, Any], cid: str, use_ood: bool) -> list[float]:
        mat = bm["z_ood"] if use_ood else bm["z_prim"]
        if cid == "__W0_BAL__":
            return [float(np.mean([mat[c][t] for c in w0_cids])) for t in bm["tasks"]]
        if cid == "__W1_BAL__":
            return [float(np.mean([mat[c][t] for c in w1_cids])) for t in bm["tasks"]]
        return [float(mat[cid][t]) for t in bm["tasks"]]

    hypotheses = [
        ("Pillar 1a: W1_bal vs W0_bal (Weights Diversity)", "__W1_BAL__", "__W0_BAL__"),
        ("Pillar 1b: W2_DKG vs W0_bal (3-Family Weights)", "W2_DKG_H0_island", "__W0_BAL__"),
        ("Pillar 2a: H1_persona vs H0 (GLM Decorative)", "W0_G_H1_persona_island", "W0_G_H0_island"),
        ("Pillar 2b: H2_skills vs H1_persona (GLM Skills)", "W0_G_H2_skills_island", "W0_G_H1_persona_island"),
        ("Pillar 2c: H2_skills vs H0 (DeepSeek Skills)", "W0_D_H2_skills_island", "W0_D_H0_island"),
        ("Pillar 3a: H0_discuss vs H0_isolated (Naive Talk)", "W2_DKG_H0_discuss", "W2_DKG_H0_isolated"),
        ("Pillar 3b: H3_discuss vs H0_discuss (Harness x Talk)", "W2_DKG_H3_discuss", "W2_DKG_H0_discuss"),
        ("Pillar 3c: H3_discuss vs H3_debate2 (25% vs 50% Talk)", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2"),
        ("Pillar 3d: H3_discuss vs W0_bal (Full 2D Gain)", "W2_DKG_H3_discuss", "__W0_BAL__"),
    ]

    meta_results: dict[str, Any] = {"benchmarks": {}, "pooled_primary": {}, "pooled_ood": {}}
    for bm in bms:
        meta_results["benchmarks"][bm["name"]] = {
            "n_tasks": bm["n_tasks"],
            "total_usd": bm["total_usd"],
            "corrs": bm["corrs"],
            "primary_hypotheses": {},
            "ood_hypotheses": {},
        }

    for hname, ca, cb in hypotheses:
        pool_a_p, pool_b_p = [], []
        pool_a_o, pool_b_o = [], []
        for bm in bms:
            ap, bp = get_z_vec(bm, ca, False), get_z_vec(bm, cb, False)
            ao, bo = get_z_vec(bm, ca, True), get_z_vec(bm, cb, True)
            meta_results["benchmarks"][bm["name"]]["primary_hypotheses"][hname] = _paired_stats(ap, bp)
            meta_results["benchmarks"][bm["name"]]["ood_hypotheses"][hname] = _paired_stats(ao, bo)
            pool_a_p.extend(ap)
            pool_b_p.extend(bp)
            pool_a_o.extend(ao)
            pool_b_o.extend(bo)
        meta_results["pooled_primary"][hname] = _paired_stats(pool_a_p, pool_b_p)
        meta_results["pooled_ood"][hname] = _paired_stats(pool_a_o, pool_b_o)

    # Pooled condition rankings across all tasks (within-task z-score)
    pooled_cond_rows = []
    for cid in SCALE30_CORE_IDS:
        zp_all, zo_all = [], []
        bm_z = {}
        crash_n, crash_d = 0, 0
        cond_usd = 0.0
        for bm in bms:
            zp = get_z_vec(bm, cid, False)
            zo = get_z_vec(bm, cid, True)
            zp_all.extend(zp)
            zo_all.extend(zo)
            bm_z[bm["name"]] = (float(np.mean(zp)), float(np.mean(zo)))
            cn, cd = bm["crashes"][cid]
            crash_n += cn
            crash_d += cd
        pooled_cond_rows.append({
            "condition_id": cid,
            "pooled_z_primary": float(np.mean(zp_all)),
            "pooled_z_ood": float(np.mean(zo_all)),
            "algotune_z_test": bm_z[b1["name"]][0],
            "algotune_z_ood": bm_z[b1["name"]][1],
            "srbench_z_id": bm_z[b2["name"]][0],
            "srbench_z_ood": bm_z[b2["name"]][1],
            "alebench_z_elo": bm_z[b3["name"]][0],
            "total_crashes": crash_n,
            "total_eligible": crash_d,
        })
    pooled_cond_rows.sort(key=lambda r: r["pooled_z_primary"], reverse=True)
    meta_results["pooled_conditions"] = pooled_cond_rows

    (out_dir / "cross_benchmark_meta.json").write_text(json.dumps(meta_results, indent=2))
    with open(out_dir / "table_cross_benchmark_conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled_cond_rows[0].keys()))
        w.writeheader()
        w.writerows(pooled_cond_rows)

    # Generate markdown report
    total_tasks = sum(bm["n_tasks"] for bm in bms)
    md = [
        f"# Unified 3-Benchmark Meta-Analysis (N = {total_tasks} Tasks x 16 Core Conditions = {total_tasks*16} Matched Runs)",
        "",
        "Benchmarks:",
        f"1. **AlgoTune** (NeurIPS 2025 D&B): {b1['n_tasks']} scientific/CS speedup tasks (Python/Cython, Sealed ID + Larger-Scale OOD)",
        f"2. **SRBench + LLM-SR** (NeurIPS 2021 D&B + ICLR 2025 Oral): {b2['n_tasks']} scientific equation discovery tasks (BFGS, Sealed ID + Extrapolation OOD)",
        f"3. **ALE-Bench LITE** (NeurIPS 2025 D&B, Sakana AI & AtCoder): {b3['n_tasks']} official LITE NP-hard heuristic tasks (C++20, Official Human Elo on 2,200 Sealed Private Seeds)",
        "",
        f"## Pooled Cross-Benchmark Ranking (Within-Task Standardized z-Score across All {total_tasks} Tasks)",
        "",
        "| Rank | Condition | Pooled Primary z | Pooled OOD/Sealed z | AlgoTune (Test / OOD z) | SRBench (ID / OOD z) | ALE-Bench (Elo z) | Sealed Crashes |",
        "|---:|---|---:|---:|---|---|---:|---:|",
    ]
    for rank_i, row in enumerate(pooled_cond_rows, 1):
        md.append(
            f"| {rank_i} | `{row['condition_id']}` | **{row['pooled_z_primary']:+.3f}** | {row['pooled_z_ood']:+.3f} "
            f"| {row['algotune_z_test']:+.2f} / {row['algotune_z_ood']:+.2f} "
            f"| {row['srbench_z_id']:+.2f} / {row['srbench_z_ood']:+.2f} "
            f"| {row['alebench_z_elo']:+.2f} | {row['total_crashes']}/{row['total_eligible']} |"
        )

    md.extend(["", f"## Cross-Benchmark Hypothesis Replication — Primary Metric (Pooled N = {total_tasks} Tasks)", ""])
    md.append(f"| Hypothesis | AlgoTune Test Δz (p) | SRBench ID Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N={total_tasks} Primary Δz [95% CI] (Wilcoxon p)** |")
    md.append("|---|---|---|---|---|")
    for hname, _, _ in hypotheses:
        s1 = meta_results["benchmarks"][b1["name"]]["primary_hypotheses"][hname]
        s2 = meta_results["benchmarks"][b2["name"]]["primary_hypotheses"][hname]
        s3 = meta_results["benchmarks"][b3["name"]]["primary_hypotheses"][hname]
        sp = meta_results["pooled_primary"][hname]
        md.append(
            f"| {hname} | {s1['delta']:+.2f} (p={s1['wilcoxon_p']:.3f}) "
            f"| {s2['delta']:+.2f} (p={s2['wilcoxon_p']:.3f}) "
            f"| {s3['delta']:+.2f} (p={s3['wilcoxon_p']:.3f}) "
            f"| **{sp['delta']:+.3f} [{sp['ci95'][0]:+.2f}, {sp['ci95'][1]:+.2f}] (p={sp['wilcoxon_p']:.4g})** |"
        )

    md.extend(["", f"## Cross-Benchmark Hypothesis Replication — OOD / Sealed Generalization (Pooled N = {total_tasks} Tasks)", ""])
    md.append(f"| Hypothesis | AlgoTune OOD Δz (p) | SRBench OOD Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N={total_tasks} OOD Δz [95% CI] (Wilcoxon p)** |")
    md.append("|---|---|---|---|---|")
    for hname, _, _ in hypotheses:
        s1 = meta_results["benchmarks"][b1["name"]]["ood_hypotheses"][hname]
        s2 = meta_results["benchmarks"][b2["name"]]["ood_hypotheses"][hname]
        s3 = meta_results["benchmarks"][b3["name"]]["ood_hypotheses"][hname]
        sp = meta_results["pooled_ood"][hname]
        md.append(
            f"| {hname} | {s1['delta']:+.2f} (p={s1['wilcoxon_p']:.3f}) "
            f"| {s2['delta']:+.2f} (p={s2['wilcoxon_p']:.3f}) "
            f"| {s3['delta']:+.2f} (p={s3['wilcoxon_p']:.3f}) "
            f"| **{sp['delta']:+.3f} [{sp['ci95'][0]:+.2f}, {sp['ci95'][1]:+.2f}] (p={sp['wilcoxon_p']:.4g})** |"
        )

    md.extend(["", "## Cross-Benchmark Mechanistic Correlations (Within-Task Standardized Primary | OOD)", ""])
    for feat in ("weight_entropy_bits", "k_star_ast_valid", "k_star_ast_invalid", "k_star_ast_all"):
        parts = [
            f"{bm['name']}: Prim ρ={bm['corrs'][feat]['prim_rho']:+.3f} (p={bm['corrs'][feat]['prim_p']:.3g}), "
            f"OOD ρ={bm['corrs'][feat]['ood_rho']:+.3f} (p={bm['corrs'][feat]['ood_p']:.3g})"
            for bm in bms
        ]
        md.append(f"- `{feat}`: " + " | ".join(parts))

    (out_dir / "cross_benchmark_report.md").write_text("\n".join(md) + "\n")

    # Figure 1: 3x3 Replication Grid across all 3 benchmarks
    try:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11.5), dpi=190)
        bm_colors = ["#2563eb", "#059669", "#7c3aed"]
        for row_i, bm in enumerate(bms):
            col = bm_colors[row_i]
            # Col 0: Weights Diversity Ladder W0 -> W1 -> W2 (OOD/Sealed z)
            w_vals = [
                float(np.mean(get_z_vec(bm, "__W0_BAL__", True))),
                float(np.mean(get_z_vec(bm, "__W1_BAL__", True))),
                float(np.mean(get_z_vec(bm, "W2_DKG_H0_island", True))),
            ]
            axes[row_i, 0].bar(["W0\n(1 fam)", "W1\n(2 fam)", "W2\n(3 fam)"], w_vals, color=["#94a3b8", "#60a5fa", col], alpha=0.9)
            axes[row_i, 0].axhline(0, color="#475569", lw=0.8, ls="--")
            axes[row_i, 0].set_ylabel(f"{bm['name']}\nMean z-score", fontsize=9, fontweight="bold")
            if row_i == 0:
                axes[row_i, 0].set_title("Pillar 1: Weights Diversity (H0)", fontsize=10, fontweight="bold")
            axes[row_i, 0].grid(axis="y", alpha=0.25)

            # Col 1: H0 vs H1_persona vs H2_skills (GLM + DeepSeek)
            h_cids = ["W0_G_H0_island", "W0_G_H1_persona_island", "W0_G_H2_skills_island", "W0_D_H0_island", "W0_D_H2_skills_island"]
            h_lbls = ["G\nH0", "G\nH1\nPers", "G\nH2\nSkill", "D\nH0", "D\nH2\nSkill"]
            h_vals = [float(np.mean(get_z_vec(bm, c, True))) for c in h_cids]
            axes[row_i, 1].bar(h_lbls, h_vals, color=["#94a3b8", "#f87171", col, "#cbd5e1", col], alpha=0.9)
            axes[row_i, 1].axhline(0, color="#475569", lw=0.8, ls="--")
            if row_i == 0:
                axes[row_i, 1].set_title("Pillar 2: Persona (H1) vs Skills (H2)", fontsize=10, fontweight="bold")
            axes[row_i, 1].grid(axis="y", alpha=0.25)

            # Col 2: Centerpiece Harness x Collaboration Spectrum on W2 DKG
            c_cids = ["W2_DKG_H0_isolated", "W2_DKG_H0_discuss", "W2_DKG_H3_isolated", "W2_DKG_H3_shared", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2"]
            c_lbls = ["H0\nIsol", "H0\nDisc", "H3\nIsol", "H3\nShar", "H3\nDisc", "H3\nDeb2"]
            c_vals = [float(np.mean(get_z_vec(bm, c, True))) for c in c_cids]
            c_cols = ["#94a3b8", "#ef4444", "#60a5fa", "#38bdf8", "#16a34a", "#f59e0b"]
            axes[row_i, 2].bar(c_lbls, c_vals, color=c_cols, alpha=0.92)
            axes[row_i, 2].axhline(0, color="#475569", lw=0.8, ls="--")
            if row_i == 0:
                axes[row_i, 2].set_title("Pillar 3: Harness × Collaboration (W2)", fontsize=10, fontweight="bold")
            axes[row_i, 2].grid(axis="y", alpha=0.25)

        fig.suptitle(f"Cross-Benchmark Replication across 3 Mainstream Benchmarks (N = {total_tasks} Tasks, Sealed OOD/Private z-Score)", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_cross1_replication_grid.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 2: Pooled 70-Task Meta-Analysis Forest Plot
        fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=190)
        y_pos = np.arange(len(hypotheses))
        deltas = [meta_results["pooled_ood"][h[0]]["delta"] for h in hypotheses]
        los = [meta_results["pooled_ood"][h[0]]["delta"] - meta_results["pooled_ood"][h[0]]["ci95"][0] for h in hypotheses]
        his = [meta_results["pooled_ood"][h[0]]["ci95"][1] - meta_results["pooled_ood"][h[0]]["delta"] for h in hypotheses]
        pvals = [meta_results["pooled_ood"][h[0]]["wilcoxon_p"] for h in hypotheses]
        cols = ["#16a34a" if d > 0 and p < 0.05 else ("#dc2626" if d < 0 and p < 0.05 else "#64748b") for d, p in zip(deltas, pvals)]
        ax.axvline(0, color="#334155", lw=1.0, ls="--")
        ax.errorbar(deltas, y_pos, xerr=[los, his], fmt="o", color="#0f172a", ecolor="#64748b", elinewidth=2, capsize=4, zorder=3)
        ax.scatter(deltas, y_pos, c=cols, s=75, zorder=4)
        for i, (d, p) in enumerate(zip(deltas, pvals)):
            ax.text(d + his[i] + 0.03, i, f"Δz={d:+.2f} (p={p:.3g})", va="center", fontsize=8.5, fontweight="bold", color=cols[i])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([h[0] for h in hypotheses], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(f"Pooled Within-Task Paired Δz (95% Bootstrap CI, N = {total_tasks} Tasks across 3 Benchmarks)")
        ax.set_title("Cross-Benchmark Meta-Analysis: Sealed OOD & Private Generalization Effect Sizes", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlim(min(d - lo for d, lo in zip(deltas, los)) - 0.15, max(d + hi for d, hi in zip(deltas, his)) + 0.55)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_cross2_meta_forest.png", bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass

    return meta_results


if __name__ == "__main__":
    run_cross_benchmark_synthesis()
