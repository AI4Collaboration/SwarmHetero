"""Statistical analysis, synergy decomposition, and publication-grade plots for AlgoTune swarm diversity."""

from __future__ import annotations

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
import pandas as pd

from swarm_diversity.config import ALL_30_TASKS, ALL_CONDITIONS, CONDITIONS_BY_ID
from swarm_diversity.metrics import geometric_mean, harmonic_mean, paired_bootstrap_ci


def load_runs(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], int] = {}
    if jsonl_path.exists():
        raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    else:
        gz_path = jsonl_path.with_suffix(".jsonl.gz")
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            raw_lines = f.read().splitlines()
    for line in raw_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["condition_id"], rec["task_name"])
        if key in seen:
            records[seen[key]] = rec
        else:
            seen[key] = len(records)
            records.append(rec)
    return records


def summarize_condition(recs: list[dict[str, Any]]) -> dict[str, Any]:
    dev_s = [r["best_dev_speedup"] for r in recs]
    test_s = [r["test_speedup"] for r in recs]
    ood_s = [r["ood_speedup"] for r in recs]
    k_valid = [r["diversity"]["k_star_ast_valid"] for r in recs]
    k_all = [r["diversity"]["k_star_ast_all"] for r in recs]
    k_idea = [r["diversity"]["k_star_idea_all"] for r in recs]
    h_par = [r["diversity"]["paradigm_entropy_bits"] for r in recs]
    v_rate = [r["diversity"]["valid_rate"] for r in recs]
    ret = [r["dev_to_test_retention"] for r in recs if r["best_dev_speedup"] > 1.05]
    ood_rat = [r["test_to_ood_ratio"] for r in recs if r["test_speedup"] > 1.05]

    return {
        "n_tasks": len(recs),
        "dev_hm": harmonic_mean(dev_s),
        "dev_gm": geometric_mean(dev_s),
        "test_hm": harmonic_mean(test_s),
        "test_gm": geometric_mean(test_s),
        "test_median": float(np.median(test_s)),
        "ood_hm": harmonic_mean(ood_s),
        "ood_gm": geometric_mean(ood_s),
        "ood_median": float(np.median(ood_s)),
        "pct_test_gt_1_1": float(np.mean([x >= 1.1 for x in test_s]) * 100.0),
        "pct_test_gt_2": float(np.mean([x >= 2.0 for x in test_s]) * 100.0),
        "pct_test_gt_5": float(np.mean([x >= 5.0 for x in test_s]) * 100.0),
        "pct_test_valid": float(np.mean([bool(r["test_valid"]) for r in recs]) * 100.0),
        "pct_ood_valid": float(np.mean([bool(r["ood_valid"]) for r in recs]) * 100.0),
        "dev_to_test_retention": float(np.median(ret)) if ret else 1.0,
        "ood_to_test_ratio_gm": geometric_mean(ood_rat) if ood_rat else 1.0,
        "k_star_ast_valid": float(np.mean(k_valid)),
        "k_star_ast_all": float(np.mean(k_all)),
        "k_star_idea": float(np.mean(k_idea)),
        "paradigm_entropy": float(np.mean(h_par)),
        "step_valid_rate": float(np.mean(v_rate) * 100.0),
        "peer_win_pct": float(np.mean([bool(r["best_dev_received_peer"]) for r in recs]) * 100.0),
        "total_usd": float(sum(r["total_usd"] for r in recs)),
        "mean_tokens": float(np.mean([r["total_prompt_tokens"] + r["total_completion_tokens"] for r in recs])),
    }


def _vector_for(by_cond: dict[str, dict[str, dict[str, Any]]], cid: str, tasks: list[str], field: str) -> list[float]:
    return [float(by_cond[cid][t][field]) for t in tasks]


def run_analysis(run_dir: Path) -> Path:
    jsonl_path = run_dir / "runs.jsonl"
    records = load_runs(jsonl_path)
    if not records:
        raise RuntimeError(f"No records found in {jsonl_path}")

    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_cond[r["condition_id"]][r["task_name"]] = r

    # Tasks present across all conditions (sorted in canonical ALL_30_TASKS order)
    all_cids = [c.condition_id for c in ALL_CONDITIONS if c.condition_id in by_cond]
    common_tasks = [
        t.name for t in ALL_30_TASKS if all(t.name in by_cond[cid] for cid in all_cids)
    ]
    if not common_tasks:
        # Fallback to union if partial run
        common_tasks = sorted({r["task_name"] for r in records})

    rows = []
    for cid in all_cids:
        spec = CONDITIONS_BY_ID[cid]
        recs = [by_cond[cid][t] for t in common_tasks if t in by_cond[cid]]
        s = summarize_condition(recs)
        s.update({
            "condition_id": cid,
            "weight_level": spec.weight_level,
            "weight_entropy_bits": recs[0]["weight_entropy_bits"],
            "roster": "+".join(spec.roster),
            "harness_level": spec.harness_level,
            "topology": spec.topology,
            "group_tag": spec.group_tag,
        })
        rows.append(s)

    summary_df = pd.DataFrame(rows)
    summary_csv = run_dir / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Per-task matrix (test & ood)
    task_rows = []
    for t in common_tasks:
        row: dict[str, Any] = {"task_name": t}
        for cid in all_cids:
            if t in by_cond[cid]:
                row[f"{cid}__test"] = by_cond[cid][t]["test_speedup"]
                row[f"{cid}__ood"] = by_cond[cid][t]["ood_speedup"]
                row[f"{cid}__dev"] = by_cond[cid][t]["best_dev_speedup"]
        task_rows.append(row)
    pd.DataFrame(task_rows).to_csv(run_dir / "per_task_matrix.csv", index=False)

    # --- Compute balanced Weights-Diversity Rungs (W0 vs W1 vs W2) ---
    w0_cids = [c for c in ("W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island") if c in by_cond]
    w1_cids = [c for c in ("W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island") if c in by_cond]
    w2_cid = "W2_DKG_H0_island" if "W2_DKG_H0_island" in by_cond else None

    def rung_summary(cids: list[str], label: str) -> dict[str, Any]:
        # Average per-task metrics across equal-weighted members (exact 1/3 D + 1/3 K + 1/3 G)
        per_cond_stats = [summarize_condition([by_cond[c][t] for t in common_tasks]) for c in cids]
        # Also per-task geometric mean across conditions in rung for paired bootstrap
        task_test_avg = [
            geometric_mean([by_cond[c][t]["test_speedup"] for c in cids]) for t in common_tasks
        ]
        task_ood_avg = [
            geometric_mean([by_cond[c][t]["ood_speedup"] for c in cids]) for t in common_tasks
        ]
        return {
            "rung": label,
            "cids": cids,
            "mean_test_hm": float(np.mean([s["test_hm"] for s in per_cond_stats])),
            "mean_test_gm": float(np.mean([s["test_gm"] for s in per_cond_stats])),
            "mean_ood_hm": float(np.mean([s["ood_hm"] for s in per_cond_stats])),
            "mean_ood_gm": float(np.mean([s["ood_gm"] for s in per_cond_stats])),
            "mean_k_valid": float(np.mean([s["k_star_ast_valid"] for s in per_cond_stats])),
            "mean_h_paradigm": float(np.mean([s["paradigm_entropy"] for s in per_cond_stats])),
            "task_test_vec": task_test_avg,
            "task_ood_vec": task_ood_avg,
        }

    comparisons: dict[str, dict[str, Any]] = {}
    w0_rung = rung_summary(w0_cids, "W0 (1 family, 0.00 bits)") if w0_cids else None
    w1_rung = rung_summary(w1_cids, "W1 (2 families, 0.92 bits)") if w1_cids else None
    w2_rung = rung_summary([w2_cid], "W2 (3 families, 1.58 bits)") if w2_cid else None

    if w0_rung and w2_rung:
        comparisons["W2_vs_W0_balanced_test_hm"] = paired_bootstrap_ci(
            w2_rung["task_test_vec"], w0_rung["task_test_vec"], stat_fn=harmonic_mean
        )
        comparisons["W2_vs_W0_balanced_test_gm"] = paired_bootstrap_ci(
            w2_rung["task_test_vec"], w0_rung["task_test_vec"], stat_fn=geometric_mean
        )
        comparisons["W2_vs_W0_balanced_ood_hm"] = paired_bootstrap_ci(
            w2_rung["task_ood_vec"], w0_rung["task_ood_vec"], stat_fn=harmonic_mean
        )

    if w0_cids and w2_cid:
        best_w0_cid = max(w0_cids, key=lambda c: summarize_condition([by_cond[c][t] for t in common_tasks])["test_hm"])
        comparisons[f"W2_H0_vs_best_homo_{best_w0_cid}_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, w2_cid, common_tasks, "test_speedup"),
            _vector_for(by_cond, best_w0_cid, common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
        comparisons[f"W2_H0_vs_best_homo_{best_w0_cid}_test_gm"] = paired_bootstrap_ci(
            _vector_for(by_cond, w2_cid, common_tasks, "test_speedup"),
            _vector_for(by_cond, best_w0_cid, common_tasks, "test_speedup"),
            stat_fn=geometric_mean,
        )

    if "W2_DKG_H3_island" in by_cond and w0_cids:
        best_w0_cid = max(w0_cids, key=lambda c: summarize_condition([by_cond[c][t] for t in common_tasks])["test_hm"])
        comparisons[f"W2_H3_vs_best_homo_{best_w0_cid}_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W2_DKG_H3_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, best_w0_cid, common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
        comparisons[f"W2_H3_vs_best_homo_{best_w0_cid}_test_gm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W2_DKG_H3_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, best_w0_cid, common_tasks, "test_speedup"),
            stat_fn=geometric_mean,
        )
        comparisons[f"W2_H3_vs_best_homo_{best_w0_cid}_ood_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W2_DKG_H3_island", common_tasks, "ood_speedup"),
            _vector_for(by_cond, best_w0_cid, common_tasks, "ood_speedup"),
            stat_fn=harmonic_mean,
        )

    if "W0_G_H3_harness_island" in by_cond and "W0_G_H0_island" in by_cond:
        comparisons["GLM_H3_vs_H0_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W0_G_H3_harness_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W0_G_H0_island", common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
        comparisons["GLM_H3_vs_H0_test_gm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W0_G_H3_harness_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W0_G_H0_island", common_tasks, "test_speedup"),
            stat_fn=geometric_mean,
        )
    if "W0_G_H1_persona_island" in by_cond and "W0_G_H0_island" in by_cond:
        comparisons["GLM_H1_persona_vs_H0_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W0_G_H1_persona_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W0_G_H0_island", common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
    if "W0_D_H3_harness_island" in by_cond and "W0_D_H0_island" in by_cond:
        comparisons["DS_H3_vs_H0_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W0_D_H3_harness_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W0_D_H0_island", common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
    if "W2_DKG_H3_island" in by_cond and "W2_DKG_H3_isolated" in by_cond:
        comparisons["Topo_Island_vs_Isolated_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W2_DKG_H3_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W2_DKG_H3_isolated", common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )
    if "W2_DKG_H3_island" in by_cond and "W2_DKG_H3_shared" in by_cond:
        comparisons["Topo_Island_vs_Shared_test_hm"] = paired_bootstrap_ci(
            _vector_for(by_cond, "W2_DKG_H3_island", common_tasks, "test_speedup"),
            _vector_for(by_cond, "W2_DKG_H3_shared", common_tasks, "test_speedup"),
            stat_fn=harmonic_mean,
        )

    # Save comparisons JSON
    (run_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    # --- Generate Publication-Quality Figures ---
    _make_plots(run_dir, summary_df, by_cond, common_tasks, w0_rung, w1_rung, w2_rung)

    # --- Write Markdown Report ---
    report_path = run_dir / "pilot_report.md"
    lines = [
        "# Progressive Diversification of OSS LLM Swarms on AlgoTune (Pilot Report)",
        "",
        f"- **Models (OpenRouter OSS only)**: DeepSeek-V4.1-Flash (`deepseek/deepseek-v4.1-flash-1017`), "
        f"Kimi-K3.1-Pro (`moonshotai/kimi-k3.1-pro`), GLM-5.3 (`z-ai/glm-5.3`)",
        f"- **Tasks ({len(common_tasks)})**: {', '.join(common_tasks)}",
        f"- **Matched Budget**: N=3 agents x R=4 rounds = 12 proposals/evaluations per task per condition",
        f"- **Total Pilot Spend**: ${summary_df['total_usd'].sum():.2f}",
        "",
        "## 1. Full Condition Summary (Sealed Test & OOD Scale-Up)",
        "",
        "| Condition | Roster | Harness | Topology | Test HM | Test GM | OOD HM | OOD GM | >=2x (%) | K*_valid | H_paradigm | USD |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| `{r['condition_id']}` | {r['roster']} | {r['harness_level']} | {r['topology']} | "
            f"{r['test_hm']:.2f}x | {r['test_gm']:.2f}x | {r['ood_hm']:.2f}x | {r['ood_gm']:.2f}x | "
            f"{r['pct_test_gt_2']:.0f}% | {r['k_star_ast_valid']:.2f} | {r['paradigm_entropy']:.2f} | ${r['total_usd']:.2f} |"
        )

    if w0_rung and w1_rung and w2_rung:
        lines.extend([
            "",
            "## 2. Exact Roster-Balanced Weights-Diversity Progression (W0 -> W1 -> W2, fixed H0)",
            "",
            "Every rung has identical marginal model exposure (`1/3 DeepSeek + 1/3 Kimi + 1/3 GLM`):",
            "",
            "| Rung | Weight Entropy | Mean Test HM | Mean Test GM | Mean OOD HM | Mean K*_valid | Mean H_paradigm |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| W0 (1 family: avg DDD/KKK/GGG) | 0.000 bits | {w0_rung['mean_test_hm']:.2f}x | {w0_rung['mean_test_gm']:.2f}x | {w0_rung['mean_ood_hm']:.2f}x | {w0_rung['mean_k_valid']:.2f} | {w0_rung['mean_h_paradigm']:.2f} |",
            f"| W1 (2 families: avg DDK/KKG/GGD) | 0.918 bits | {w1_rung['mean_test_hm']:.2f}x | {w1_rung['mean_test_gm']:.2f}x | {w1_rung['mean_ood_hm']:.2f}x | {w1_rung['mean_k_valid']:.2f} | {w1_rung['mean_h_paradigm']:.2f} |",
            f"| W2 (3 families: DKG) | 1.585 bits | {w2_rung['mean_test_hm']:.2f}x | {w2_rung['mean_test_gm']:.2f}x | {w2_rung['mean_ood_hm']:.2f}x | {w2_rung['mean_k_valid']:.2f} | {w2_rung['mean_h_paradigm']:.2f} |",
        ])

    lines.extend([
        "",
        "## 3. Paired Bootstrap Comparisons & Wilcoxon Tests",
        "",
        "| Comparison | A | B | Diff (A-B) [95% CI] | Ratio (A/B) [95% CI] | Wilcoxon p | W/L/T |",
        "|---|---:|---:|---|---|---:|---|",
    ])
    for name, c in comparisons.items():
        lines.append(
            f"| `{name}` | {c['stat_a']:.2f}x | {c['stat_b']:.2f}x | "
            f"{c['diff']:+.2f} [{c['diff_ci_lo']:+.2f}, {c['diff_ci_hi']:+.2f}] | "
            f"{c['ratio']:.2f}x [{c['ratio_ci_lo']:.2f}, {c['ratio_ci_hi']:.2f}] | "
            f"{c['p_wilcoxon']:.4f} | {c['wins_a']}/{c['wins_b']}/{c['ties']} |"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _make_plots(
    run_dir: Path,
    summary_df: pd.DataFrame,
    by_cond: dict[str, dict[str, dict[str, Any]]],
    common_tasks: list[str],
    w0_rung: dict[str, Any] | None,
    w1_rung: dict[str, Any] | None,
    w2_rung: dict[str, Any] | None,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Fig 1: Progressive Weights Ladder (W0 -> W1 -> W2) + Individual Homogeneous Baselines
    if w0_rung and w1_rung and w2_rung:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        ent = [0.0, 0.918, 1.585]
        labels = ["W0\n(1 family)", "W1\n(2 families)", "W2\n(3 families)"]

        axes[0].plot(ent, [w0_rung["mean_test_hm"], w1_rung["mean_test_hm"], w2_rung["mean_test_hm"]],
                     "o-", color="#1f77b4", lw=2.5, ms=8, label="Sealed Test (HM)")
        axes[0].plot(ent, [w0_rung["mean_ood_hm"], w1_rung["mean_ood_hm"], w2_rung["mean_ood_hm"]],
                     "s--", color="#d62728", lw=2.2, ms=7, label="OOD Scale-Up (HM)")
        # Plot individual W0 single models as open markers at x=0
        for cid, lbl in [("W0_D_H0_island", "DDD"), ("W0_K_H0_island", "KKK"), ("W0_G_H0_island", "GGG")]:
            if cid in by_cond:
                val = summarize_condition([by_cond[cid][t] for t in common_tasks])["test_hm"]
                axes[0].scatter([0.0], [val], marker="^", s=55, alpha=0.75, zorder=5)
                axes[0].annotate(lbl, (0.04, val), fontsize=8)
        axes[0].set_xticks(ent)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylabel("AlgoTune Harmonic Mean Speedup (x)")
        axes[0].set_title("Axis A: Weights Diversity (Exact Roster-Balanced)")
        axes[0].legend(frameon=False)

        axes[1].plot(ent, [w0_rung["mean_test_gm"], w1_rung["mean_test_gm"], w2_rung["mean_test_gm"]],
                     "o-", color="#1f77b4", lw=2.5, ms=8, label="Sealed Test (GeoMean)")
        axes[1].plot(ent, [w0_rung["mean_ood_gm"], w1_rung["mean_ood_gm"], w2_rung["mean_ood_gm"]],
                     "s--", color="#d62728", lw=2.2, ms=7, label="OOD Scale-Up (GeoMean)")
        axes[1].set_xticks(ent)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("Geometric Mean Speedup (x)")
        axes[1].set_title("Axis A: Log-Scale Uplift & OOD Generalization")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig1_weights_ladder.png", dpi=180)
        plt.close(fig)

    # Fig 2: Progressive Harness Ladder on GLM + 2D Combined Comparison
    h_cids = [
        ("W0_G_H0_island", "GLM\nH0 Base"),
        ("W0_G_H1_persona_island", "GLM\nH1 Persona"),
        ("W0_G_H2_skills_island", "GLM\nH2 Skills"),
        ("W0_G_H3_harness_island", "GLM\nH3 Harness"),
        ("W2_DKG_H0_island", "D+K+G\nH0 Base"),
        ("W2_DKG_H3_island", "D+K+G\nH3 Full 2D"),
    ]
    avail_h = [(c, lbl) for c, lbl in h_cids if c in by_cond]
    if avail_h:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(avail_h))
        w = 0.36
        test_hm = [float(summary_df.loc[summary_df["condition_id"] == c, "test_hm"].iloc[0]) for c, _ in avail_h]
        ood_hm = [float(summary_df.loc[summary_df["condition_id"] == c, "ood_hm"].iloc[0]) for c, _ in avail_h]
        b1 = ax.bar(x - w / 2, test_hm, width=w, color="#2b6cb0", label="Sealed Test (HM)")
        b2 = ax.bar(x + w / 2, ood_hm, width=w, color="#dd6b20", label="Sealed OOD Scale-Up (HM)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}x", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in avail_h])
        ax.set_ylabel("AlgoTune Harmonic Mean Speedup (x)")
        ax.set_title("Axis B (Prompt/Skill/Harness) vs. Weights vs. Combined 2D Diversification")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig2_harness_and_2d.png", dpi=180)
        plt.close(fig)

    # Fig 3: Topology Ablation (Isolated vs Shared-Pool vs Island+Crossover)
    topo_cids = [
        ("W0_G_H0_isolated", "GLM H0\nIsolated"),
        ("W0_G_H0_island", "GLM H0\nIsland"),
        ("W2_DKG_H3_isolated", "Full 2D\nIsolated"),
        ("W2_DKG_H3_shared", "Full 2D\nShared-Pool"),
        ("W2_DKG_H3_island", "Full 2D\nIsland+Xover"),
    ]
    avail_t = [(c, lbl) for c, lbl in topo_cids if c in by_cond]
    if avail_t:
        fig, ax = plt.subplots(figsize=(8.8, 4.3))
        x = np.arange(len(avail_t))
        w = 0.36
        t_hm = [float(summary_df.loc[summary_df["condition_id"] == c, "test_hm"].iloc[0]) for c, _ in avail_t]
        o_hm = [float(summary_df.loc[summary_df["condition_id"] == c, "ood_hm"].iloc[0]) for c, _ in avail_t]
        b1 = ax.bar(x - w / 2, t_hm, width=w, color="#2f855a", label="Sealed Test (HM)")
        b2 = ax.bar(x + w / 2, o_hm, width=w, color="#805ad5", label="Sealed OOD Scale-Up (HM)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}x", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in avail_t])
        ax.set_ylabel("AlgoTune Harmonic Mean Speedup (x)")
        ax.set_title("Axis C: Coupling Topology (Isolated vs. Shared-Pool vs. Island+Crossover)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig3_topology_ablation.png", dpi=180)
        plt.close(fig)

    # Fig 4: Mechanistic Scatter — Realized Diversity (K*_valid & H_paradigm) vs Test HM Speedup
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].scatter(summary_df["k_star_ast_valid"], summary_df["test_hm"], s=65, color="#1f77b4", alpha=0.85)
    for _, r in summary_df.iterrows():
        axes[0].annotate(r["condition_id"].replace("_island", ""), (r["k_star_ast_valid"], r["test_hm"]),
                         fontsize=7, xytext=(3, 2), textcoords="offset points")
    axes[0].set_xlabel("Realized Effective Channels $K^*_{AST, valid}$")
    axes[0].set_ylabel("Sealed Test Harmonic Mean Speedup (x)")
    axes[0].set_title("Valid Structural Diversity vs. Speedup")

    axes[1].scatter(summary_df["paradigm_entropy"], summary_df["test_hm"], s=65, color="#c53030", alpha=0.85)
    for _, r in summary_df.iterrows():
        axes[1].annotate(r["condition_id"].replace("_island", ""), (r["paradigm_entropy"], r["test_hm"]),
                         fontsize=7, xytext=(3, 2), textcoords="offset points")
    axes[1].set_xlabel("Algorithmic Paradigm Entropy $H_{paradigm}$ (bits)")
    axes[1].set_ylabel("Sealed Test Harmonic Mean Speedup (x)")
    axes[1].set_title("Paradigm Diversity vs. Speedup")

    fig.tight_layout()
    fig.savefig(run_dir / "fig4_diversity_mechanisms.png", dpi=180)
    plt.close(fig)
