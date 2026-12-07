"""Statistical analysis & figure generation for Benchmark 2 (SRBench + LLM-SR, 24 tasks)."""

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

from swarm_diversity.config import SCALE30_CORE_IDS


def load_sr_runs(runs_path: Path) -> list[dict[str, Any]]:
    runs = []
    opener = gzip.open if str(runs_path).endswith(".gz") else open
    with opener(runs_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    # Deduplicate by (condition_id, task_name), keeping latest
    dedup = {}
    for r in runs:
        dedup[(r["condition_id"], r["task_name"])] = r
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


def _bounded_r2(r2: float | None) -> float:
    if r2 is None or not math.isfinite(r2):
        return 0.0
    return float(max(0.0, min(1.0, r2)))


def _capped_nmse(nmse: float | None) -> float:
    if nmse is None or not math.isfinite(nmse) or nmse < 0:
        return 1.0
    return float(min(1.0, nmse))


def analyze_srbench(runs_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_sr_runs(runs_path)
    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    tasks_set = set()
    for r in runs:
        by_cond[r["condition_id"]][r["task_name"]] = r
        tasks_set.add(r["task_name"])
    tasks = sorted(tasks_set)

    ordered_cids = [c for c in SCALE30_CORE_IDS if c in by_cond]
    for c in sorted(by_cond.keys()):
        if c not in ordered_cids:
            ordered_cids.append(c)

    summary_rows = []
    for cid in ordered_cids:
        tmap = by_cond[cid]
        rs = [tmap[t] for t in tasks if t in tmap]
        id_skills = [float(r["id_skill"]) for r in rs]
        ood_skills = [float(r["ood_skill"]) for r in rs]
        id_r2s = [_bounded_r2(r["id_r2"]) for r in rs]
        ood_r2s = [_bounded_r2(r["ood_r2"]) for r in rs]
        id_nmses = [_capped_nmse(r["id_nmse"]) for r in rs]
        ood_nmses = [_capped_nmse(r["ood_nmse"]) for r in rs]
        id_acc01 = [float(r.get("id_acc01", 0.0)) for r in rs]
        ood_acc01 = [float(r.get("ood_acc01", 0.0)) for r in rs]
        # Exact / near-exact discovery rate (NMSE < 0.01 -> R^2 > 0.99)
        id_solve01 = float(np.mean([1.0 if (r["id_nmse"] is not None and r["id_nmse"] <= 0.01) else 0.0 for r in rs]))
        ood_solve01 = float(np.mean([1.0 if (r["ood_nmse"] is not None and r["ood_nmse"] <= 0.01) else 0.0 for r in rs]))
        # Extrapolation crash rate: good on train (train_skill >= 1.0 -> R^2 >= 0.90) but blew up on OOD (ood_nmse >= 1.0 or NaN)
        n_good_tr = sum(1 for r in rs if float(r["best_train_skill"]) >= 1.0)
        n_ood_crash = sum(
            1 for r in rs
            if float(r["best_train_skill"]) >= 1.0 and (r["ood_nmse"] is None or not math.isfinite(r["ood_nmse"]) or r["ood_nmse"] >= 1.0)
        )
        usd = float(sum(float(r["total_usd"]) for r in rs))
        k_val = float(np.mean([r["diversity"].get("k_star_ast_valid", 0.0) for r in rs]))
        summary_rows.append({
            "condition_id": cid,
            "n_tasks": len(rs),
            "weight_level": rs[0]["weight_level"],
            "harness_level": rs[0]["harness_level"],
            "topology": rs[0]["topology"],
            "id_skill_mean": float(np.mean(id_skills)),
            "id_skill_med": float(np.median(id_skills)),
            "ood_skill_mean": float(np.mean(ood_skills)),
            "ood_skill_med": float(np.median(ood_skills)),
            "id_r2_mean": float(np.mean(id_r2s)),
            "ood_r2_mean": float(np.mean(ood_r2s)),
            "id_nmse_geom": float(np.exp(np.mean(np.log(np.maximum(id_nmses, 1e-12))))),
            "ood_nmse_geom": float(np.exp(np.mean(np.log(np.maximum(ood_nmses, 1e-12))))),
            "id_acc01": float(np.mean(id_acc01)),
            "ood_acc01": float(np.mean(ood_acc01)),
            "id_r2_ge_99": id_solve01,
            "ood_r2_ge_99": ood_solve01,
            "ood_crashes": n_ood_crash,
            "good_train_n": n_good_tr,
            "k_star_valid": k_val,
            "total_usd": usd,
        })

    with open(out_dir / "summary_srbench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Roster-balanced paired comparisons on ID skill, OOD skill, ID R^2, OOD R^2
    def vec(cid: str, key: str) -> list[float]:
        if key.endswith("_r2"):
            return [_bounded_r2(by_cond[cid][t][key]) for t in tasks]
        return [float(by_cond[cid][t][key]) for t in tasks]

    def bal_vec(cids: list[str], key: str) -> list[float]:
        vs = [vec(c, key) for c in cids if c in by_cond and len(by_cond[c]) == len(tasks)]
        return [float(np.mean([v[i] for v in vs])) for i in range(len(tasks))]

    comps: dict[str, Any] = {}
    w0_cids = ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"]
    w1_cids = ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island"]
    if all(c in by_cond and len(by_cond[c]) == len(tasks) for c in w0_cids + w1_cids + ["W2_DKG_H0_island"]):
        for metric in ("id_skill", "ood_skill", "id_r2", "ood_r2"):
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
    for label, ca, cb in pairs:
        if ca not in by_cond or len(by_cond[ca]) != len(tasks):
            continue
        if cb != "__W0_BAL__" and (cb not in by_cond or len(by_cond[cb]) != len(tasks)):
            continue
        for metric in ("id_skill", "ood_skill", "id_r2", "ood_r2"):
            va = vec(ca, metric)
            vb = bal_vec(w0_cids, metric) if cb == "__W0_BAL__" else vec(cb, metric)
            comps[f"{label}__{metric}"] = paired_diff_stats(va, vb)

    # Within-task centered correlations across all runs
    task_id_mean = defaultdict(list)
    task_ood_mean = defaultdict(list)
    for r in runs:
        task_id_mean[r["task_name"]].append(float(r["id_skill"]))
        task_ood_mean[r["task_name"]].append(float(r["ood_skill"]))
    tid_m = {t: float(np.mean(v)) for t, v in task_id_mean.items()}
    tood_m = {t: float(np.mean(v)) for t, v in task_ood_mean.items()}
    corrs = {}
    for feat in ("weight_entropy_bits", "k_star_ast_valid", "k_star_ast_invalid", "k_star_ast_all", "k_star_strategy"):
        xs = [float(r["diversity"].get(feat, 0.0)) for r in runs]
        y_id = [float(r["id_skill"]) - tid_m[r["task_name"]] for r in runs]
        y_ood = [float(r["ood_skill"]) - tood_m[r["task_name"]] for r in runs]
        r_id, p_id = spearmanr(xs, y_id)
        r_ood, p_ood = spearmanr(xs, y_ood)
        corrs[feat] = {
            "id_rho": float(r_id) if math.isfinite(r_id) else 0.0,
            "id_p": float(p_id) if math.isfinite(p_id) else 1.0,
            "ood_rho": float(r_ood) if math.isfinite(r_ood) else 0.0,
            "ood_p": float(p_ood) if math.isfinite(p_ood) else 1.0,
        }

    (out_dir / "stats_srbench.json").write_text(json.dumps({"comparisons": comps, "correlations": corrs}, indent=2))

    # Write clean markdown report
    md = [
        f"# Benchmark 2: SRBench + LLM-SR ({len(tasks)} Tasks x {len(ordered_cids)} Conditions = {len(runs)} Runs)",
        "",
        "| Condition | W | H | Topology | ID Skill (log10 1/NMSE) | OOD Skill | ID R² | OOD R² | ID R²≥0.99 | OOD R²≥0.99 | OOD Crash | K*_valid | USD |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md.append(
            f"| `{row['condition_id']}` | {row['weight_level']} | {row['harness_level']} | {row['topology']} "
            f"| {row['id_skill_mean']:.2f} | {row['ood_skill_mean']:.2f} | {row['id_r2_mean']:.3f} | {row['ood_r2_mean']:.3f} "
            f"| {100*row['id_r2_ge_99']:.0f}% | {100*row['ood_r2_ge_99']:.0f}% "
            f"| {row['ood_crashes']}/{row['good_train_n']} | {row['k_star_valid']:.2f} | ${row['total_usd']:.2f} |"
        )
    md.extend(["", "## Key Paired Comparisons (OOD Skill & ID Skill)", ""])
    for k, v in comps.items():
        if k.endswith("__id_skill") or k.endswith("__ood_skill"):
            md.append(
                f"- **{k}**: A={v['mean_a']:.3f} vs B={v['mean_b']:.3f}, Δ={v['delta']:+.3f} "
                f"95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}], Wilcoxon p={v['wilcoxon_p']:.4f} "
                f"(W/L/T={v['wins']}/{v['losses']}/{v['ties']})"
            )
    md.extend(["", "## Mechanistic Correlations (Within-Task Centered)", ""])
    for feat, cv in corrs.items():
        md.append(f"- `{feat}`: ID ρ={cv['id_rho']:+.3f} (p={cv['id_p']:.4g}) | OOD ρ={cv['ood_rho']:+.3f} (p={cv['ood_p']:.4g})")
    (out_dir / "srbench_report.md").write_text("\n".join(md) + "\n")

    # Quick 2-panel summary figure
    try:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
        labels = [r["condition_id"].replace("_island", "").replace("W2_DKG_", "W2_") for r in summary_rows]
        y_pos = np.arange(len(labels))
        axes[0].barh(y_pos, [r["id_skill_mean"] for r in summary_rows], color="#2563eb", alpha=0.85)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Mean Sealed ID Skill: log10(1/NMSE)")
        axes[0].set_title(f"SRBench + LLM-SR ({len(tasks)} Tasks): Sealed ID")
        axes[0].grid(axis="x", alpha=0.3)

        axes[1].barh(y_pos, [r["ood_skill_mean"] for r in summary_rows], color="#059669", alpha=0.85)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels, fontsize=8)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Mean Sealed OOD Extrapolation Skill: log10(1/NMSE)")
        axes[1].set_title(f"SRBench + LLM-SR ({len(tasks)} Tasks): Sealed OOD Extrapolation")
        axes[1].grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_srbench_main.png", bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass

    return {"summary": summary_rows, "comparisons": comps, "correlations": corrs}
