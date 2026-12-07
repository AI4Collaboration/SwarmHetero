"""Statistical analysis & figure generation for Benchmark 3 (ALE-Bench: Official LITE-10 & Extended-16)."""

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

from swarm_diversity.alebench.data import ALE_LITE_10
from swarm_diversity.config import SCALE30_CORE_IDS


def load_ale_runs(runs_path: Path) -> list[dict[str, Any]]:
    runs = []
    opener = gzip.open if str(runs_path).endswith(".gz") else open
    with opener(runs_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    dedup = {}
    for r in runs:
        dedup[(r["condition_id"], r["problem_id"])] = r
    return list(dedup.values())


def paired_diff_stats(a: list[float], b: list[float], n_boot: int = 5000) -> dict[str, Any]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diffs = va - vb
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(202501)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    ties = len(diffs) - wins - losses
    nz = diffs[np.abs(diffs) > 1e-9]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    return {
        "n": len(diffs),
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "delta": mean_diff,
        "ci95": [ci_lo, ci_hi],
        "wilcoxon_p": p_val,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _analyze_subset(runs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    tasks_set = set()
    for r in runs:
        by_cond[r["condition_id"]][r["problem_id"]] = r
        tasks_set.add(r["problem_id"])
    tasks = sorted(tasks_set)

    ordered_cids = [c for c in SCALE30_CORE_IDS if c in by_cond]
    for c in sorted(by_cond.keys()):
        if c not in ordered_cids:
            ordered_cids.append(c)

    summary = []
    for cid in ordered_cids:
        tmap = by_cond[cid]
        rs = [tmap[t] for t in tasks if t in tmap]
        perfs = [float(r["priv_performance"]) for r in rs]
        pcts = [float(r["priv_human_pct"]) for r in rs]
        norms = [float(r["priv_norm_top1"]) for r in rs]
        ac_rates = [float(r["priv_ac_count"]) / max(float(r["priv_n_cases"]), 1.0) for r in rs]
        p10s = [float(r["priv_p10_ratio"]) for r in rs]
        # Generalization crash: all_ac on public (5/5) but 0 overall private score
        pub_full = sum(1 for r in rs if r["best_pub_ac"] == r["best_pub_n"])
        priv_crash = sum(1 for r in rs if r["best_pub_ac"] == r["best_pub_n"] and r["priv_overall_score"] == 0)
        summary.append({
            "condition_id": cid,
            "subset": label,
            "n_tasks": len(rs),
            "weight_level": rs[0]["weight_level"],
            "harness_level": rs[0]["harness_level"],
            "topology": rs[0]["topology"],
            "mean_elo_perf": float(np.mean(perfs)),
            "med_elo_perf": float(np.median(perfs)),
            "mean_human_pct": float(np.mean(pcts)),
            "mean_norm_top1": float(np.mean(norms)),
            "mean_priv_ac_rate": float(np.mean(ac_rates)),
            "mean_p10_robust": float(np.mean(p10s)),
            "pub5_to_priv_crashes": priv_crash,
            "pub5_n": pub_full,
            "k_star_valid": float(np.mean([r["diversity"].get("k_star_ast_valid", 0.0) for r in rs])),
            "total_usd": float(sum(float(r["total_usd"]) for r in rs)),
        })

    def vec(cid: str, key: str) -> list[float]:
        return [float(by_cond[cid][t][key]) for t in tasks]

    def bal_vec(cids: list[str], key: str) -> list[float]:
        vs = [vec(c, key) for c in cids if c in by_cond and len(by_cond[c]) == len(tasks)]
        return [float(np.mean([v[i] for v in vs])) for i in range(len(tasks))]

    comps: dict[str, Any] = {}
    w0_cids = ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"]
    w1_cids = ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island"]
    if all(c in by_cond and len(by_cond[c]) == len(tasks) for c in w0_cids + w1_cids + ["W2_DKG_H0_island"]):
        for metric in ("priv_performance", "priv_human_pct", "priv_norm_top1"):
            comps[f"W1_bal_vs_W0_bal__{metric}"] = paired_diff_stats(bal_vec(w1_cids, metric), bal_vec(w0_cids, metric))
            comps[f"W2_vs_W0_bal__{metric}"] = paired_diff_stats(vec("W2_DKG_H0_island", metric), bal_vec(w0_cids, metric))

    pairs = [
        ("H1_persona_vs_H0_GLM", "W0_G_H1_persona_island", "W0_G_H0_island"),
        ("H2_skills_vs_H0_GLM", "W0_G_H2_skills_island", "W0_G_H0_island"),
        ("H2_skills_vs_H1_GLM", "W0_G_H2_skills_island", "W0_G_H1_persona_island"),
        ("H2_skills_vs_H0_DS", "W0_D_H2_skills_island", "W0_D_H0_island"),
        ("H0_discuss_vs_H0_isolated", "W2_DKG_H0_discuss", "W2_DKG_H0_isolated"),
        ("H3_discuss_vs_H0_discuss", "W2_DKG_H3_discuss", "W2_DKG_H0_discuss"),
        ("H3_discuss_vs_H3_isolated", "W2_DKG_H3_discuss", "W2_DKG_H3_isolated"),
        ("H3_discuss_vs_H3_shared", "W2_DKG_H3_discuss", "W2_DKG_H3_shared"),
        ("H3_discuss_vs_H3_debate2", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2"),
        ("H3_isolated_vs_H0_isolated", "W2_DKG_H3_isolated", "W2_DKG_H0_isolated"),
        ("H3_discuss_vs_W0_bal", "W2_DKG_H3_discuss", "__W0_BAL__"),
    ]
    for plabel, ca, cb in pairs:
        if ca not in by_cond or len(by_cond[ca]) != len(tasks):
            continue
        if cb != "__W0_BAL__" and (cb not in by_cond or len(by_cond[cb]) != len(tasks)):
            continue
        for metric in ("priv_performance", "priv_human_pct", "priv_norm_top1"):
            va = vec(ca, metric)
            vb = bal_vec(w0_cids, metric) if cb == "__W0_BAL__" else vec(cb, metric)
            comps[f"{plabel}__{metric}"] = paired_diff_stats(va, vb)

    # Within-task centered correlations
    task_perf_m = defaultdict(list)
    for r in runs:
        task_perf_m[r["problem_id"]].append(float(r["priv_performance"]))
    tm = {t: float(np.mean(v)) for t, v in task_perf_m.items()}
    corrs = {}
    for feat in ("weight_entropy_bits", "k_star_ast_valid", "k_star_ast_invalid", "k_star_ast_all", "k_star_strategy"):
        xs = [float(r["diversity"].get(feat, 0.0)) for r in runs]
        ys = [float(r["priv_performance"]) - tm[r["problem_id"]] for r in runs]
        rho, pv = spearmanr(xs, ys)
        corrs[feat] = {
            "elo_rho": float(rho) if math.isfinite(rho) else 0.0,
            "elo_p": float(pv) if math.isfinite(pv) else 1.0,
        }
    return {"tasks": tasks, "summary": summary, "comparisons": comps, "correlations": corrs}


def analyze_alebench(runs_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_ale_runs(runs_path)
    full_res = _analyze_subset(runs, "ALE-Bench-All")
    lite_runs = [r for r in runs if r["problem_id"] in ALE_LITE_10]
    lite_res = _analyze_subset(lite_runs, "ALE-Bench-LITE-10") if lite_runs else None

    if full_res["summary"]:
        with open(out_dir / "summary_alebench.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(full_res["summary"][0].keys()))
            w.writeheader()
            w.writerows(full_res["summary"])
    if lite_res and lite_res["summary"]:
        with open(out_dir / "summary_alebench_lite10.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lite_res["summary"][0].keys()))
            w.writeheader()
            w.writerows(lite_res["summary"])

    payload = {"full": full_res, "lite10": lite_res}
    (out_dir / "stats_alebench.json").write_text(json.dumps(payload, indent=2))

    md = [
        f"# Benchmark 3: ALE-Bench ({len(full_res['tasks'])} Tasks x {len(full_res['summary'])} Conditions = {len(runs)} Runs)",
        "",
        "## Full Suite (Official AtCoder Human Elo Performance on Sealed `private_lite` Seeds)",
        "",
        "| Condition | W | H | Topology | Mean Elo Perf | Med Elo | Human %ile | Norm Top-1 | Priv AC | Tail p10/Med | Pub5->Priv Crash | K*_val | USD |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in full_res["summary"]:
        md.append(
            f"| `{row['condition_id']}` | {row['weight_level']} | {row['harness_level']} | {row['topology']} "
            f"| {row['mean_elo_perf']:.0f} | {row['med_elo_perf']:.0f} | {row['mean_human_pct']:.1f}% | {row['mean_norm_top1']:.3f} "
            f"| {100*row['mean_priv_ac_rate']:.1f}% | {row['mean_p10_robust']:.2f} "
            f"| {row['pub5_to_priv_crashes']}/{row['pub5_n']} | {row['k_star_valid']:.2f} | ${row['total_usd']:.2f} |"
        )
    if lite_res and len(full_res["tasks"]) > len(lite_res["tasks"]):
        md.extend([
            "",
            "## Official ALE-Bench LITE-10 Leaderboard Subset",
            "",
            "| Condition | Mean Elo Perf (LITE-10) | Human %ile | Norm Top-1 | Priv AC |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in lite_res["summary"]:
            md.append(
                f"| `{row['condition_id']}` | {row['mean_elo_perf']:.0f} | {row['mean_human_pct']:.1f}% "
                f"| {row['mean_norm_top1']:.3f} | {100*row['mean_priv_ac_rate']:.1f}% |"
            )

    md.extend(["", "## Key Paired Comparisons (Official Human Elo Performance)", ""])
    for k, v in full_res["comparisons"].items():
        if k.endswith("__priv_performance"):
            md.append(
                f"- **{k}**: A={v['mean_a']:.1f} vs B={v['mean_b']:.1f}, Δ={v['delta']:+.1f} Elo "
                f"95% CI [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}], Wilcoxon p={v['wilcoxon_p']:.4f} "
                f"(W/L/T={v['wins']}/{v['losses']}/{v['ties']})"
            )
    md.extend(["", "## Mechanistic Correlations (Within-Task Centered Elo)", ""])
    for feat, cv in full_res["correlations"].items():
        md.append(f"- `{feat}`: Elo ρ={cv['elo_rho']:+.3f} (p={cv['elo_p']:.4g})")
    (out_dir / "alebench_report.md").write_text("\n".join(md) + "\n")

    try:
        rows = full_res["summary"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
        labels = [r["condition_id"].replace("_island", "").replace("W2_DKG_", "W2_") for r in rows]
        y_pos = np.arange(len(labels))
        axes[0].barh(y_pos, [r["mean_elo_perf"] for r in rows], color="#7c3aed", alpha=0.88)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Mean Official AtCoder Human Elo Performance")
        axes[0].set_title(f"ALE-Bench ({len(full_res['tasks'])} Tasks): Sealed Private Elo Rating")
        axes[0].grid(axis="x", alpha=0.3)

        axes[1].barh(y_pos, [r["mean_human_pct"] for r in rows], color="#ea580c", alpha=0.88)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels, fontsize=8)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Mean Human Contestant Percentile Beaten (%)")
        axes[1].set_title(f"ALE-Bench ({len(full_res['tasks'])} Tasks): Human Rank Percentile")
        axes[1].grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_alebench_main.png", bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass

    return payload
