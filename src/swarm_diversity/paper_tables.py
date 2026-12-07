"""Generate publication-ready unified tables, statistical tests, and figures across 30-task & 45-condition studies."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_diversity.analyze import load_runs, summarize_condition
from swarm_diversity.config import (
    ALL_30_TASKS,
    ALL_CONDITIONS,
    CONDITIONS_BY_ID,
    PILOT_TASKS,
    SCALE30_CORE_IDS,
    TASKS_BY_NAME,
)
from swarm_diversity.metrics import geometric_mean, harmonic_mean, paired_bootstrap_ci


def _vec(by_c: dict[str, dict[str, Any]], cid: str, tasks: list[str], field: str = "test_speedup") -> list[float]:
    return [float(by_c[cid][t][field]) for t in tasks]


def _bal_vec(by_c: dict[str, dict[str, Any]], cids: list[str], tasks: list[str], field: str = "test_speedup") -> list[float]:
    return [geometric_mean([float(by_c[c][t][field]) for c in cids]) for t in tasks]


def build_paper_package(scale30_dir: Path, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (scale30_dir / "paper_package")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_runs(scale30_dir / "runs.jsonl")
    by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_c[r["condition_id"]][r["task_name"]] = r

    # 30-task core set
    core_cids = [c for c in SCALE30_CORE_IDS if c in by_c]
    tasks30 = [t.name for t in ALL_30_TASKS if all(t.name in by_c[cid] for cid in core_cids)]

    # 10-task full 45-condition set
    all45_cids = [c.condition_id for c in ALL_CONDITIONS if c.condition_id in by_c]
    tasks10 = [t.name for t in PILOT_TASKS if all(t.name in by_c[cid] for cid in all45_cids)]

    # --- 1. Main 30-Task Summary Table ---
    rows30 = []
    for cid in core_cids:
        spec = CONDITIONS_BY_ID[cid]
        recs = [by_c[cid][t] for t in tasks30]
        s = summarize_condition(recs)
        s.update({
            "condition_id": cid,
            "weight_level": spec.weight_level,
            "roster": "+".join(spec.roster),
            "harness_level": spec.harness_level,
            "topology": spec.topology,
            "code_calls": int(np.mean([r.get("code_calls", 12) for r in recs])),
            "discussion_calls": int(np.mean([r.get("discussion_calls", 0) for r in recs])),
        })
        rows30.append(s)
    df30 = pd.DataFrame(rows30)
    df30.to_csv(out_dir / "table1_scale30_summary.csv", index=False)

    # --- 2. 30-Task Per-Task Speedup Matrix ---
    tmat = []
    for t in tasks30:
        row: dict[str, Any] = {"task_name": t, "category": TASKS_BY_NAME[t].category}
        for cid in core_cids:
            row[f"{cid}__test"] = by_c[cid][t]["test_speedup"]
            row[f"{cid}__ood"] = by_c[cid][t]["ood_speedup"]
        tmat.append(row)
    pd.DataFrame(tmat).to_csv(out_dir / "table_per_task_30.csv", index=False)

    # --- 3. 30-Task Statistical Tests (High-Power n=30!) ---
    stats30: dict[str, Any] = {}
    def add_stat(name: str, a: list[float], b: list[float], fn=harmonic_mean):
        stats30[name] = paired_bootstrap_ci(a, b, stat_fn=fn)

    w0_ids = ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"]
    w1_ids = ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island"]
    if all(c in by_c for c in w0_ids + w1_ids + ["W2_DKG_H0_island"]):
        w0_t = _bal_vec(by_c, w0_ids, tasks30, "test_speedup")
        w1_t = _bal_vec(by_c, w1_ids, tasks30, "test_speedup")
        w2_t = _vec(by_c, "W2_DKG_H0_island", tasks30, "test_speedup")
        w0_o = _bal_vec(by_c, w0_ids, tasks30, "ood_speedup")
        w1_o = _bal_vec(by_c, w1_ids, tasks30, "ood_speedup")
        w2_o = _vec(by_c, "W2_DKG_H0_island", tasks30, "ood_speedup")

        add_stat("30T_W1_vs_W0_bal_test_hm", w1_t, w0_t, harmonic_mean)
        add_stat("30T_W1_vs_W0_bal_test_gm", w1_t, w0_t, geometric_mean)
        add_stat("30T_W1_vs_W0_bal_ood_hm", w1_o, w0_o, harmonic_mean)
        add_stat("30T_W1_vs_W0_bal_ood_gm", w1_o, w0_o, geometric_mean)
        add_stat("30T_W2_vs_W0_bal_test_hm", w2_t, w0_t, harmonic_mean)
        add_stat("30T_W2_vs_W0_bal_test_gm", w2_t, w0_t, geometric_mean)
        add_stat("30T_W2_vs_W0_bal_ood_gm", w2_o, w0_o, geometric_mean)

        best_w0 = max(w0_ids, key=lambda c: summarize_condition([by_c[c][t] for t in tasks30])["test_hm"])
        for cand in ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island", "W2_DKG_H3_shared", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2", "W2_DKG_H3_isolated"]:
            if cand in by_c:
                add_stat(f"30T_{cand}_vs_bestW0_{best_w0}_test_hm", _vec(by_c, cand, tasks30), _vec(by_c, best_w0, tasks30), harmonic_mean)
                add_stat(f"30T_{cand}_vs_bestW0_{best_w0}_test_gm", _vec(by_c, cand, tasks30), _vec(by_c, best_w0, tasks30), geometric_mean)
                add_stat(f"30T_{cand}_vs_W0bal_test_gm", _vec(by_c, cand, tasks30), w0_t, geometric_mean)
                add_stat(f"30T_{cand}_vs_W0bal_ood_gm", _vec(by_c, cand, tasks30, "ood_speedup"), w0_o, geometric_mean)

    # Axis B: Persona vs Skills on GLM + DeepSeek (30 tasks!)
    for a, b, tag in [
        ("W0_G_H1_persona_island", "W0_G_H0_island", "30T_GLM_H1_vs_H0"),
        ("W0_G_H2_skills_island", "W0_G_H0_island", "30T_GLM_H2_vs_H0"),
        ("W0_G_H2_skills_island", "W0_G_H1_persona_island", "30T_GLM_H2_vs_H1"),
        ("W0_D_H2_skills_island", "W0_D_H0_island", "30T_DS_H2_vs_H0"),
    ]:
        if a in by_c and b in by_c:
            add_stat(f"{tag}_test_hm", _vec(by_c, a, tasks30), _vec(by_c, b, tasks30), harmonic_mean)
            add_stat(f"{tag}_test_gm", _vec(by_c, a, tasks30), _vec(by_c, b, tasks30), geometric_mean)
            add_stat(f"{tag}_ood_hm", _vec(by_c, a, tasks30, "ood_speedup"), _vec(by_c, b, tasks30, "ood_speedup"), harmonic_mean)
            add_stat(f"{tag}_ood_gm", _vec(by_c, a, tasks30, "ood_speedup"), _vec(by_c, b, tasks30, "ood_speedup"), geometric_mean)

    # Axis C: Harness x Collaboration Inversion (30 tasks!)
    for a, b, tag in [
        ("W2_DKG_H0_discuss", "W2_DKG_H0_isolated", "30T_H0_Discuss_vs_Isolated"),
        ("W2_DKG_H3_discuss", "W2_DKG_H0_discuss", "30T_Discuss_H3_vs_H0"),
        ("W2_DKG_H3_shared", "W2_DKG_H3_isolated", "30T_H3_Shared_vs_Isolated"),
        ("W2_DKG_H3_discuss", "W2_DKG_H3_isolated", "30T_H3_Discuss_vs_Isolated"),
        ("W2_DKG_H3_debate2", "W2_DKG_H3_isolated", "30T_H3_Debate2_vs_Isolated"),
        ("W2_DKG_H3_shared", "W2_DKG_H3_discuss", "30T_H3_Shared_vs_Discuss"),
        ("W2_DKG_H3_shared", "W2_DKG_H3_debate2", "30T_H3_Shared_vs_Debate2"),
    ]:
        if a in by_c and b in by_c:
            add_stat(f"{tag}_test_hm", _vec(by_c, a, tasks30), _vec(by_c, b, tasks30), harmonic_mean)
            add_stat(f"{tag}_test_gm", _vec(by_c, a, tasks30), _vec(by_c, b, tasks30), geometric_mean)
            add_stat(f"{tag}_ood_hm", _vec(by_c, a, tasks30, "ood_speedup"), _vec(by_c, b, tasks30, "ood_speedup"), harmonic_mean)
            add_stat(f"{tag}_ood_gm", _vec(by_c, a, tasks30, "ood_speedup"), _vec(by_c, b, tasks30, "ood_speedup"), geometric_mean)

    (out_dir / "stats_30tasks.json").write_text(json.dumps(stats30, indent=2), encoding="utf-8")

    # --- 4. Domain-Stratified Breakdown (30 tasks) ---
    by_dom: dict[str, list[str]] = defaultdict(list)
    for t in tasks30:
        by_dom[TASKS_BY_NAME[t].category].append(t)

    dom_rows = []
    for dom, dtasks in sorted(by_dom.items()):
        row = {"domain": dom, "n_tasks": len(dtasks)}
        for cid in ["W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island", "W0_G_H2_skills_island", "W2_DKG_H0_isolated", "W2_DKG_H0_discuss", "W2_DKG_H3_shared", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2"]:
            if cid in by_c:
                row[f"{cid}_gm"] = geometric_mean([by_c[cid][t]["test_speedup"] for t in dtasks])
        dom_rows.append(row)
    dom_df = pd.DataFrame(dom_rows)
    dom_df.to_csv(out_dir / "domain_breakdown_30.csv", index=False)

    # --- 5. Within-Task Diversity-Performance Correlations across all 480 (30-task) runs ---
    corr_rows = []
    for cid in core_cids:
        for t in tasks30:
            r = by_c[cid][t]
            corr_rows.append({
                "cid": cid,
                "task": t,
                "log_test": math.log(max(r["test_speedup"], 1.0)),
                "log_ood": math.log(max(r["ood_speedup"], 1.0)),
                "k_valid": r["diversity"]["k_star_ast_valid"],
                "k_invalid": r["diversity"]["k_star_ast_invalid"],
                "k_all": r["diversity"]["k_star_ast_all"],
                "h_par": r["diversity"]["paradigm_entropy_bits"],
                "weight_ent": r["weight_entropy_bits"],
                "valid_rate": r["diversity"]["valid_rate"],
            })
    cdf = pd.DataFrame(corr_rows)
    cdf["log_test_c"] = cdf["log_test"] - cdf.groupby("task")["log_test"].transform("mean")
    cdf["log_ood_c"] = cdf["log_ood"] - cdf.groupby("task")["log_ood"].transform("mean")

    corr_summary = {}
    for col in ["weight_ent", "k_valid", "k_invalid", "k_all", "h_par", "valid_rate"]:
        rt, pt = stats.spearmanr(cdf[col], cdf["log_test_c"])
        ro, po = stats.spearmanr(cdf[col], cdf["log_ood_c"])
        corr_summary[col] = {"rho_test": float(rt), "p_test": float(pt), "rho_ood": float(ro), "p_ood": float(po)}
    (out_dir / "correlations_30tasks.json").write_text(json.dumps(corr_summary, indent=2), encoding="utf-8")

    # --- 6. Generate Publication Figures ---
    _make_paper_figures(out_dir, df30, by_c, tasks30)

    # --- 7. Write Unified Paper Report ---
    lines = [
        "# Unified Paper Results: Progressive Diversification & Collaboration Mechanisms in OSS LLM Swarms on AlgoTune",
        "",
        f"- **30-Task Main Benchmark**: {len(core_cids)} core conditions x {len(tasks30)} stratified AlgoTune tasks across {len(by_dom)} domains = **{len(core_cids) * len(tasks30)} runs** (zero random seeds; power from task breadth)",
        f"- **45-Condition Mechanism Deep-Dive**: {len(all45_cids)} conditions x {len(tasks10)} tasks = **{len(all45_cids) * len(tasks10)} runs**",
        f"- **Total Unique Runs Logged**: {len(records)} ({len(records) * 12:,} LLM calls, strictly DeepSeek-V4.1-Flash / Kimi-K3.1-Pro / GLM-5.3)",
        "",
        "## Table 1: 30-Task Main Results (Matched 12-Call Budget, Sealed Test & OOD Scale-Up)",
        "",
        "| Condition | Roster | Harness | Topology | Code/Talk | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | H_par | USD (30T) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df30.iterrows():
        lines.append(
            f"| `{r['condition_id']}` | {r['roster']} | {r['harness_level']} | {r['topology']} | {r['code_calls']}/{r['discussion_calls']} | "
            f"**{r['test_hm']:.2f}x** | {r['test_gm']:.2f}x | **{r['ood_hm']:.2f}x** | {r['ood_gm']:.2f}x | "
            f"{r['pct_test_gt_2']:.0f}% | {r['k_star_ast_valid']:.2f} | {r['paradigm_entropy']:.2f} | ${r['total_usd']:.2f} |"
        )

    lines.extend([
        "",
        "## Table 2: High-Power 30-Task Paired Bootstrap & Wilcoxon Tests",
        "",
        "| Comparison | A | B | Ratio A/B [95% CI] | Wilcoxon p | W/L/T |",
        "|---|---:|---:|---|---:|---|",
    ])
    for name, c in stats30.items():
        lines.append(
            f"| `{name}` | {c['stat_a']:.2f}x | {c['stat_b']:.2f}x | "
            f"{c['ratio']:.2f}x [{c['ratio_ci_lo']:.2f}, {c['ratio_ci_hi']:.2f}] | "
            f"{c['p_wilcoxon']:.4f} | {c['wins_a']}/{c['wins_b']}/{c['ties']} |"
        )

    lines.extend([
        "",
        "## Table 3: Within-Task Realized Diversity Correlations (N={} runs across 30 tasks)".format(len(cdf)),
        "",
        "| Metric | Spearman rho (Centered Log Test) | p (Test) | Spearman rho (Centered Log OOD) | p (OOD) |",
        "|---|---:|---:|---:|---:|",
    ])
    for col, v in corr_summary.items():
        lines.append(f"| `{col}` | {v['rho_test']:+.3f} | {v['p_test']:.4f} | {v['rho_ood']:+.3f} | {v['p_ood']:.4f} |")

    report_path = out_dir / "paper_results_summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _make_paper_figures(out_dir: Path, df30: pd.DataFrame, by_c: dict, tasks30: list[str]) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    def g(cid: str, col: str) -> float:
        sub = df30[df30["condition_id"] == cid]
        return float(sub[col].iloc[0]) if not sub.empty else 0.0

    # Fig P1: 30-Task Main Bar Comparison (Weights vs Skills vs Harness x Interaction Inversion)
    order = [
        ("W0_D_H0_island", "DDD\nH0"),
        ("W0_G_H0_island", "GGG\nH0"),
        ("W0_K_H0_island", "KKK\nH0"),
        ("W1_GGD_H0_island", "GGD\nH0"),
        ("W1_DDK_H0_island", "DDK\nH0"),
        ("W1_KKG_H0_island", "KKG\nH0"),
        ("W0_G_H1_persona_island", "GGG\nH1 Pers"),
        ("W0_G_H2_skills_island", "GGG\nH2 Skill"),
        ("W0_D_H2_skills_island", "DDD\nH2 Skill"),
        ("W2_DKG_H0_isolated", "DKG H0\nIso"),
        ("W2_DKG_H0_discuss", "DKG H0\nDisc"),
        ("W2_DKG_H3_isolated", "DKG H3\nIso"),
        ("W2_DKG_H3_shared", "DKG H3\nShared"),
        ("W2_DKG_H3_discuss", "DKG H3\nDisc"),
        ("W2_DKG_H3_debate2", "DKG H3\nDebate2"),
    ]
    avail = [(c, l) for c, l in order if c in set(df30["condition_id"])]
    if avail:
        fig, axes = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True)
        x = np.arange(len(avail))
        w = 0.38
        axes[0].bar(x - w / 2, [g(c, "test_hm") for c, _ in avail], width=w, color="#2b6cb0", label="Sealed Test (HM)")
        axes[0].bar(x + w / 2, [g(c, "ood_hm") for c, _ in avail], width=w, color="#dd6b20", label="Sealed OOD Scale-Up (HM)")
        axes[0].set_ylabel("Harmonic Mean Speedup (x)")
        axes[0].set_title(f"Main Results Across {len(tasks30)} Stratified AlgoTune Tasks (Matched 12-Call Budget)")
        axes[0].legend(frameon=False)

        axes[1].bar(x - w / 2, [g(c, "test_gm") for c, _ in avail], width=w, color="#2f855a", label="Sealed Test (GeoMean)")
        axes[1].bar(x + w / 2, [g(c, "ood_gm") for c, _ in avail], width=w, color="#805ad5", label="Sealed OOD Scale-Up (GeoMean)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([l for _, l in avail], fontsize=8.5)
        axes[1].set_ylabel("Geometric Mean Speedup (x)")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_paper1_30tasks_main.png", dpi=200)
        plt.close(fig)

    # Fig P2: Cost-Performance Pareto Frontier (30 tasks)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    colors = {"H0_base": "#4a5568", "H1_persona": "#a0aec0", "H2_skills": "#2f855a", "H3_harness": "#2b6cb0"}
    for _, r in df30.iterrows():
        c = colors.get(r["harness_level"], "#1f77b4")
        ax.scatter(r["total_usd"], r["test_hm"], s=85, color=c, alpha=0.9)
        ax.annotate(r["condition_id"].replace("_island", ""), (r["total_usd"], r["test_hm"]),
                    fontsize=7.5, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel(f"Total API Cost Across {len(tasks30)} Tasks (USD)")
    ax.set_ylabel("Sealed Test Harmonic Mean Speedup (x)")
    ax.set_title("Cost-Capability Pareto Frontier (DeepSeek / Kimi / GLM OSS Swarms)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_paper2_pareto_30tasks.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/scale30_v3")
    p = build_paper_package(sdir)
    print(f"Wrote paper package summary: {p}")
