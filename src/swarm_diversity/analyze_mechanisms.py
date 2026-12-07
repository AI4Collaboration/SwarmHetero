"""Comprehensive 45-condition analysis for Phase 1 Mechanism Deep-Dive (mech_v2).

Decomposes:
1. 6-Mechanism Collaboration Spectrum (isolated, island, shared_pool, discuss_critique, debate_2round, role_pipeline)
2. Talk-vs-Code Compute Allocation Curve (12/0 vs 9/3 vs 6/6) under H0 and H3
3. W1 (2-family) Pure Coverage vs. Real Collaboration (isolated vs island vs shared vs discuss)
4. Role-Model Alignment Ablation (Aligned [D->K->G] vs Swapped [K->G->D] vs Homo [G/D])
5. H2_skills Replication Across All 3 OSS Families (DeepSeek, Kimi, GLM)
6. Qualitative extraction of verified cross-model critique/debate breakthroughs
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_diversity.analyze import load_runs, summarize_condition
from swarm_diversity.config import ALL_30_TASKS, ALL_CONDITIONS, CONDITIONS_BY_ID
from swarm_diversity.metrics import geometric_mean, harmonic_mean, paired_bootstrap_ci


def _vec(by_c: dict[str, dict[str, Any]], cid: str, tasks: list[str], field: str = "test_speedup") -> list[float]:
    return [float(by_c[cid][t][field]) for t in tasks]


def _balanced_rung_vec(by_c: dict[str, dict[str, Any]], cids: list[str], tasks: list[str], field: str = "test_speedup") -> list[float]:
    return [geometric_mean([float(by_c[c][t][field]) for c in cids]) for t in tasks]


def analyze_mechanisms(run_dir: Path) -> Path:
    records = load_runs(run_dir / "runs.jsonl")
    by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_c[r["condition_id"]][r["task_name"]] = r

    present_cids = [c.condition_id for c in ALL_CONDITIONS if c.condition_id in by_c]
    tasks = [t.name for t in ALL_30_TASKS if all(t.name in by_c[cid] for cid in present_cids)]
    if not tasks:
        tasks = [t.name for t in ALL_30_TASKS if any(t.name in by_c[cid] for cid in present_cids)]

    # Full condition summary table
    rows = []
    for cid in present_cids:
        spec = CONDITIONS_BY_ID[cid]
        recs = [by_c[cid][t] for t in tasks if t in by_c[cid]]
        if not recs:
            continue
        s = summarize_condition(recs)
        s.update({
            "condition_id": cid,
            "weight_level": spec.weight_level,
            "roster": "+".join(spec.roster),
            "harness_level": spec.harness_level,
            "topology": spec.topology,
            "group_tag": spec.group_tag,
            "code_calls": int(np.mean([r.get("code_calls", 12) for r in recs])),
            "discussion_calls": int(np.mean([r.get("discussion_calls", 0) for r in recs])),
        })
        rows.append(s)
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "summary_all.csv", index=False)

    # Helper to safely fetch condition stats
    def get_s(cid: str) -> dict[str, Any] | None:
        if cid not in by_c or not all(t in by_c[cid] for t in tasks):
            return None
        return summarize_condition([by_c[cid][t] for t in tasks])

    # --- Block 1: Roster-Balanced Weights x Mechanism Matrix (H0_base) ---
    w_mech_rows = []
    for topo in ("isolated", "island_crossover", "shared_pool", "discuss_critique", "debate_2round"):
        suffix = {
            "isolated": "isolated",
            "island_crossover": "island",
            "shared_pool": "shared",
            "discuss_critique": "discuss",
            "debate_2round": "debate2",
        }[topo]
        for wlbl, cids in [
            ("W0 (1-fam avg)", [f"W0_D_H0_{suffix}", f"W0_K_H0_{suffix}", f"W0_G_H0_{suffix}"]),
            ("W1 (2-fam avg)", [f"W1_DDK_H0_{suffix}", f"W1_KKG_H0_{suffix}", f"W1_GGD_H0_{suffix}"]),
            ("W2 (3-fam DKG)", [f"W2_DKG_H0_{suffix}"]),
        ]:
            avail = [c for c in cids if get_s(c) is not None]
            if len(avail) == len(cids):
                stats_list = [get_s(c) for c in avail]
                w_mech_rows.append({
                    "topology": topo,
                    "weight_rung": wlbl,
                    "test_hm": float(np.mean([x["test_hm"] for x in stats_list])),
                    "test_gm": float(np.mean([x["test_gm"] for x in stats_list])),
                    "ood_hm": float(np.mean([x["ood_hm"] for x in stats_list])),
                    "ood_gm": float(np.mean([x["ood_gm"] for x in stats_list])),
                    "k_valid": float(np.mean([x["k_star_ast_valid"] for x in stats_list])),
                    "usd": float(np.mean([x["total_usd"] for x in stats_list])),
                })
    w_mech_df = pd.DataFrame(w_mech_rows)
    w_mech_df.to_csv(run_dir / "weights_x_mechanism.csv", index=False)

    # --- Key Statistical Comparisons ---
    comps: dict[str, dict[str, Any]] = {}
    def add_comp(name: str, a: list[float], b: list[float], fn=harmonic_mean):
        comps[name] = paired_bootstrap_ci(a, b, stat_fn=fn)

    # W1 mechanism comparisons (exact roster balanced)
    for topo_a, suf_a in [("island", "island"), ("shared", "shared"), ("discuss", "discuss")]:
        c_a = [f"W1_DDK_H0_{suf_a}", f"W1_KKG_H0_{suf_a}", f"W1_GGD_H0_{suf_a}"]
        c_iso = ["W1_DDK_H0_isolated", "W1_KKG_H0_isolated", "W1_GGD_H0_isolated"]
        if all(get_s(c) for c in c_a + c_iso):
            add_comp(f"W1_{topo_a}_vs_W1_isolated_test_hm", _balanced_rung_vec(by_c, c_a, tasks), _balanced_rung_vec(by_c, c_iso, tasks), harmonic_mean)
            add_comp(f"W1_{topo_a}_vs_W1_isolated_test_gm", _balanced_rung_vec(by_c, c_a, tasks), _balanced_rung_vec(by_c, c_iso, tasks), geometric_mean)

    # W1 vs W0 under SAME topology (isolated & shared & island)
    for suf in ("isolated", "island", "shared"):
        w0c = [f"W0_D_H0_{suf}", f"W0_K_H0_{suf}", f"W0_G_H0_{suf}"]
        w1c = [f"W1_DDK_H0_{suf}", f"W1_KKG_H0_{suf}", f"W1_GGD_H0_{suf}"]
        w2c = [f"W2_DKG_H0_{suf}"]
        if all(get_s(c) for c in w0c + w1c):
            add_comp(f"W1_vs_W0_{suf}_test_hm", _balanced_rung_vec(by_c, w1c, tasks), _balanced_rung_vec(by_c, w0c, tasks), harmonic_mean)
            add_comp(f"W1_vs_W0_{suf}_test_gm", _balanced_rung_vec(by_c, w1c, tasks), _balanced_rung_vec(by_c, w0c, tasks), geometric_mean)
        if all(get_s(c) for c in w0c + w2c):
            add_comp(f"W2_vs_W0_{suf}_test_hm", _vec(by_c, w2c[0], tasks), _balanced_rung_vec(by_c, w0c, tasks), harmonic_mean)
            add_comp(f"W2_vs_W0_{suf}_test_gm", _vec(by_c, w2c[0], tasks), _balanced_rung_vec(by_c, w0c, tasks), geometric_mean)

    # W2 H0 & H3 mechanism pairs
    for htag in ("H0", "H3"):
        for a_suf, b_suf in [
            ("shared", "isolated"),
            ("discuss", "isolated"),
            ("discuss", "shared"),
            ("debate2", "discuss"),
            ("debate2", "shared"),
        ]:
            ca, cb = f"W2_DKG_{htag}_{a_suf}", f"W2_DKG_{htag}_{b_suf}"
            if get_s(ca) and get_s(cb):
                add_comp(f"W2_{htag}_{a_suf}_vs_{b_suf}_test_hm", _vec(by_c, ca, tasks), _vec(by_c, cb, tasks), harmonic_mean)
                add_comp(f"W2_{htag}_{a_suf}_vs_{b_suf}_test_gm", _vec(by_c, ca, tasks), _vec(by_c, cb, tasks), geometric_mean)

    # Pipeline alignment ablations
    for other in ("W2_DKG_H3_pipeline_swapped", "W0_G_H3_pipeline", "W0_D_H3_pipeline", "W2_DKG_H3_shared", "W2_DKG_H3_isolated"):
        if get_s("W2_DKG_H3_pipeline_aligned") and get_s(other):
            add_comp(f"PipeAligned_vs_{other}_test_hm", _vec(by_c, "W2_DKG_H3_pipeline_aligned", tasks), _vec(by_c, other, tasks), harmonic_mean)
            add_comp(f"PipeAligned_vs_{other}_test_gm", _vec(by_c, "W2_DKG_H3_pipeline_aligned", tasks), _vec(by_c, other, tasks), geometric_mean)

    # H2_skills replication across all 3 models
    for m in ("D", "K", "G"):
        c_h2, c_h0 = f"W0_{m}_H2_skills_island", f"W0_{m}_H0_island"
        if get_s(c_h2) and get_s(c_h0):
            add_comp(f"H2_vs_H0_{m}_test_hm", _vec(by_c, c_h2, tasks), _vec(by_c, c_h0, tasks), harmonic_mean)
            add_comp(f"H2_vs_H0_{m}_test_gm", _vec(by_c, c_h2, tasks), _vec(by_c, c_h0, tasks), geometric_mean)
            add_comp(f"H2_vs_H0_{m}_ood_hm", _vec(by_c, c_h2, tasks, "ood_speedup"), _vec(by_c, c_h0, tasks, "ood_speedup"), harmonic_mean)

    (run_dir / "mech_comparisons.json").write_text(json.dumps(comps, indent=2), encoding="utf-8")

    # --- Plots ---
    _make_mechanism_plots(run_dir, df, w_mech_df, get_s)

    # --- Qualitative Discussion Audit ---
    disc_highlights = []
    for cid in ("W2_DKG_H0_discuss", "W2_DKG_H3_discuss", "W2_DKG_H0_debate2", "W2_DKG_H3_debate2", "W1_DDK_H0_discuss", "W1_KKG_H0_discuss", "W1_GGD_H0_discuss"):
        if cid not in by_c:
            continue
        for t in tasks:
            r = by_c[cid].get(t)
            if not r:
                continue
            r1_best = max((s["dev_speedup"] for s in r["steps"] if s["round_idx"] == 0 and s["dev_valid"]), default=1.0)
            post_best = max((s["dev_speedup"] for s in r["steps"] if s["round_idx"] >= 2 and s["step_type"] == "code" and s["dev_valid"]), default=1.0)
            if r["test_valid"] and post_best > max(r1_best * 1.5, 5.0):
                disc_highlights.append({
                    "condition": cid,
                    "task": t,
                    "r1_dev": r1_best,
                    "post_dev": post_best,
                    "test": r["test_speedup"],
                    "ood": r["ood_speedup"],
                    "winner_model": r["best_dev_model"],
                    "winner_note": next((s["strategy_note"] for s in r["steps"] if s["is_new_global_best"] and s["round_idx"] >= 2), "")[:260],
                })

    # --- Markdown Report ---
    lines = [
        "# Phase 1 Mechanism Deep-Dive Report (45 Conditions x 10 AlgoTune Tasks)",
        "",
        f"- **Completed Runs**: {len(records)} | **Conditions**: {len(present_cids)} | **Tasks**: {len(tasks)}",
        f"- **Matched Budget**: Strictly 12 LLM calls per task across ALL mechanisms (including discussion/debate turns)",
        f"- **Total Cumulative Spend (all 45 conditions)**: ${df['total_usd'].sum():.2f}",
        "",
        "## 1. Weights x Collaboration Mechanism Matrix (Exact Roster-Balanced, H0_base)",
        "",
        "| Topology | Code/Talk | Weight Rung | Mean Test HM | Mean Test GM | Mean OOD HM | Mean OOD GM | K*_valid | Avg USD |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    ct_map = {
        "isolated": "12 / 0",
        "island_crossover": "12 / 0",
        "shared_pool": "12 / 0",
        "discuss_critique": "9 / 3",
        "debate_2round": "6 / 6",
    }
    for _, r in w_mech_df.iterrows():
        lines.append(
            f"| `{r['topology']}` | {ct_map[r['topology']]} | {r['weight_rung']} | "
            f"**{r['test_hm']:.2f}x** | {r['test_gm']:.2f}x | {r['ood_hm']:.2f}x | {r['ood_gm']:.2f}x | "
            f"{r['k_valid']:.2f} | ${r['usd']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. Full 6-Mechanism Spectrum on 3-Family Swarms (DKG) & Pipeline Alignment Ablation",
        "",
        "| Condition | Roster | Harness | Topology | Code/Talk | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | USD |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    spotlight = [
        "W2_DKG_H0_isolated", "W2_DKG_H0_island", "W2_DKG_H0_shared", "W2_DKG_H0_discuss", "W2_DKG_H0_debate2",
        "W2_DKG_H3_isolated", "W2_DKG_H3_island", "W2_DKG_H3_shared", "W2_DKG_H3_discuss", "W2_DKG_H3_debate2",
        "W2_DKG_H3_pipeline_aligned", "W2_DKG_H3_pipeline_swapped", "W0_G_H3_pipeline", "W0_D_H3_pipeline",
        "W0_G_H3_shared", "W0_D_H3_shared", "W0_G_H3_discuss", "W0_D_H3_discuss",
    ]
    for cid in spotlight:
        sub = df[df["condition_id"] == cid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        lines.append(
            f"| `{cid}` | {r['roster']} | {r['harness_level']} | {r['topology']} | {r['code_calls']}/{r['discussion_calls']} | "
            f"**{r['test_hm']:.2f}x** | {r['test_gm']:.2f}x | {r['ood_hm']:.2f}x | {r['ood_gm']:.2f}x | "
            f"{r['pct_test_gt_2']:.0f}% | {r['k_star_ast_valid']:.2f} | ${r['total_usd']:.2f} |"
        )

    lines.extend([
        "",
        "## 3. Functional Skills (H2) Cross-Backbone Replication (DeepSeek / Kimi / GLM)",
        "",
        "| Condition | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cid in [
        "W0_D_H0_island", "W0_D_H2_skills_island", "W0_D_H3_harness_island",
        "W0_K_H0_island", "W0_K_H2_skills_island",
        "W0_G_H0_island", "W0_G_H1_persona_island", "W0_G_H2_skills_island", "W0_G_H3_harness_island",
    ]:
        sub = df[df["condition_id"] == cid]
        if sub.empty:
            continue
        r = sub.iloc[0]
        lines.append(
            f"| `{cid}` | **{r['test_hm']:.2f}x** | {r['test_gm']:.2f}x | {r['ood_hm']:.2f}x | {r['ood_gm']:.2f}x | "
            f"{r['pct_test_gt_2']:.0f}% | {r['k_star_ast_valid']:.2f} | ${r['total_usd']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Paired Bootstrap & Wilcoxon Comparisons",
        "",
        "| Comparison | A | B | Ratio A/B [95% CI] | Wilcoxon p | W/L/T |",
        "|---|---:|---:|---|---:|---|",
    ])
    for name, c in comps.items():
        lines.append(
            f"| `{name}` | {c['stat_a']:.2f}x | {c['stat_b']:.2f}x | "
            f"{c['ratio']:.2f}x [{c['ratio_ci_lo']:.2f}, {c['ratio_ci_hi']:.2f}] | "
            f"{c['p_wilcoxon']:.4f} | {c['wins_a']}/{c['wins_b']}/{c['ties']} |"
        )

    if disc_highlights:
        lines.extend(["", "## 5. Post-Discussion Breakthrough Highlights (>1.5x jump after critique/debate)", ""])
        for h in sorted(disc_highlights, key=lambda x: x["post_dev"] / max(x["r1_dev"], 1.0), reverse=True)[:12]:
            lines.append(
                f"- **{h['condition']} | `{h['task']}`**: R1 `{h['r1_dev']:.1f}x` -> Post-Discussion `{h['post_dev']:.1f}x` "
                f"(Sealed Test `{h['test']:.1f}x`, OOD `{h['ood']:.1f}x`, winner `{h['winner_model']}`): {h['winner_note']}"
            )

    out_path = run_dir / "mechanism_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _make_mechanism_plots(run_dir: Path, df: pd.DataFrame, w_mech_df: pd.DataFrame, get_s) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Plot 1: Full 6-Mechanism Spectrum on W2 (H0 vs H3)
    mechs = [
        ("isolated", "Isolated\n(12c/0t)"),
        ("island", "Island\n(12c/0t)"),
        ("shared", "Shared-Pool\n(12c/0t)"),
        ("discuss", "1-Rd Critique\n(9c/3t)"),
        ("debate2", "2-Rd Debate\n(6c/6t)"),
        ("pipeline_aligned", "Pipeline\nD->K->G"),
    ]
    h0_hm, h3_hm, h0_ood, h3_ood = [], [], [], []
    valid_labels = []
    for suf, lbl in mechs:
        s3 = get_s(f"W2_DKG_H3_{suf}")
        s0 = get_s(f"W2_DKG_H0_{suf}")
        if s3 is None and s0 is None:
            continue
        valid_labels.append(lbl)
        h0_hm.append(s0["test_hm"] if s0 else np.nan)
        h3_hm.append(s3["test_hm"] if s3 else np.nan)
        h0_ood.append(s0["ood_hm"] if s0 else np.nan)
        h3_ood.append(s3["ood_hm"] if s3 else np.nan)

    if valid_labels:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        x = np.arange(len(valid_labels))
        w = 0.36
        axes[0].bar(x - w / 2, np.nan_to_num(h0_hm, nan=0.0), width=w, color="#4a5568", label="W2 DKG + H0_base")
        axes[0].bar(x + w / 2, np.nan_to_num(h3_hm, nan=0.0), width=w, color="#2b6cb0", label="W2 DKG + H3_harness")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(valid_labels, fontsize=8.5)
        axes[0].set_ylabel("Sealed Test Harmonic Mean Speedup (x)")
        axes[0].set_title("6-Mechanism Spectrum on 3-Family Swarms (Sealed Test)")
        axes[0].legend(frameon=False)

        axes[1].bar(x - w / 2, np.nan_to_num(h0_ood, nan=0.0), width=w, color="#718096", label="W2 DKG + H0_base")
        axes[1].bar(x + w / 2, np.nan_to_num(h3_ood, nan=0.0), width=w, color="#dd6b20", label="W2 DKG + H3_harness")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(valid_labels, fontsize=8.5)
        axes[1].set_ylabel("Sealed OOD Scale-Up Harmonic Mean (x)")
        axes[1].set_title("6-Mechanism Spectrum on 3-Family Swarms (OOD Scale-Up)")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig_mech_spectrum.png", dpi=180)
        plt.close(fig)

    # Plot 2: Pipeline Alignment Ablation
    pipe_items = [
        ("W0_G_H3_pipeline", "Homo GLM\nPipeline"),
        ("W0_D_H3_pipeline", "Homo DeepSeek\nPipeline"),
        ("W2_DKG_H3_pipeline_swapped", "Swapped 3-Fam\nK->G->D"),
        ("W2_DKG_H3_pipeline_aligned", "Aligned 3-Fam\nD->K->G"),
        ("W2_DKG_H3_shared", "3-Fam H3\nShared-Pool"),
    ]
    avail_p = [(c, l, get_s(c)) for c, l in pipe_items if get_s(c) is not None]
    if avail_p:
        fig, ax = plt.subplots(figsize=(9, 4.3))
        x = np.arange(len(avail_p))
        w = 0.36
        b1 = ax.bar(x - w / 2, [s["test_hm"] for _, _, s in avail_p], width=w, color="#2f855a", label="Sealed Test HM")
        b2 = ax.bar(x + w / 2, [s["ood_hm"] for _, _, s in avail_p], width=w, color="#805ad5", label="Sealed OOD HM")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}x", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l, _ in avail_p])
        ax.set_ylabel("Harmonic Mean Speedup (x)")
        ax.set_title("Role-Model Alignment in Sequential Pipeline (Architect -> Kernel -> Auditor)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig_pipeline_alignment.png", dpi=180)
        plt.close(fig)

    # Plot 3: W1 Mechanism Breakdown (Pure Coverage vs Collaboration)
    if not w_mech_df.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        topos = [t for t in ("isolated", "island_crossover", "shared_pool", "discuss_critique") if t in set(w_mech_df["topology"])]
        x = np.arange(len(topos))
        w = 0.25
        for idx, (wlbl, col) in enumerate([("W0 (1-fam avg)", "#718096"), ("W1 (2-fam avg)", "#2b6cb0"), ("W2 (3-fam DKG)", "#dd6b20")]):
            vals = []
            for t in topos:
                sub = w_mech_df[(w_mech_df["topology"] == t) & (w_mech_df["weight_rung"] == wlbl)]
                vals.append(float(sub["test_hm"].iloc[0]) if not sub.empty else 0.0)
            ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=wlbl)
        ax.set_xticks(x)
        ax.set_xticklabels(topos)
        ax.set_ylabel("Sealed Test Harmonic Mean Speedup (x)")
        ax.set_title("Weights Diversity x Collaboration Topology (Exact Roster-Balanced, H0)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(run_dir / "fig_w1_w2_mechanisms.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    rdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/mech_v2")
    out = analyze_mechanisms(rdir)
    print(f"Wrote mechanism report: {out}")
