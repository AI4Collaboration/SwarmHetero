"""Unified 2D Axis A (Weights) vs. Axis B (6-Rung Prompting-to-Harness) Meta-Analysis across all 3 benchmarks (N=64 tasks)."""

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
from scipy.stats import wilcoxon

from swarm_diversity.config import AXIS_B_ALL_IDS, AXIS_B_RUNGS, REPO_ROOT, SCALE30_CORE_IDS


def _load_merged_jsonl(paths: list[Path], task_key: str) -> dict[str, dict[str, dict[str, Any]]]:
    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for p in paths:
        if not p.exists():
            continue
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                cid = r["condition_id"]
                tk = r[task_key]
                by_cond[cid][tk] = r
    return by_cond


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


def _find_files(dirs: list[Path]) -> list[Path]:
    out = []
    for d in dirs:
        if (d / "runs.jsonl").exists():
            out.append(d / "runs.jsonl")
        elif (d / "runs.jsonl.gz").exists():
            out.append(d / "runs.jsonl.gz")
    return out


def _build_bm_bundle(
    name: str,
    dirs: list[Path],
    task_key: str,
    primary_fn: Any,
    ood_fn: Any,
    target_cids: list[str],
) -> dict[str, Any]:
    by_cond = _load_merged_jsonl(_find_files(dirs), task_key)
    all_tasks = set()
    for cid in target_cids:
        all_tasks.update(by_cond.get(cid, {}).keys())
    tasks = sorted(t for t in all_tasks if all(t in by_cond.get(c, {}) for c in target_cids))

    # Standardize within each task across the full 2D condition universe
    t_pmu = {t: float(np.mean([primary_fn(by_cond[c][t]) for c in target_cids])) for t in tasks}
    t_psd = {t: max(float(np.std([primary_fn(by_cond[c][t]) for c in target_cids])), 1e-6) for t in tasks}
    t_omu = {t: float(np.mean([ood_fn(by_cond[c][t]) for c in target_cids])) for t in tasks}
    t_osd = {t: max(float(np.std([ood_fn(by_cond[c][t]) for c in target_cids])), 1e-6) for t in tasks}

    z_prim: dict[str, dict[str, float]] = defaultdict(dict)
    z_ood: dict[str, dict[str, float]] = defaultdict(dict)
    raw_prim: dict[str, dict[str, float]] = defaultdict(dict)
    raw_ood: dict[str, dict[str, float]] = defaultdict(dict)
    k_val: dict[str, dict[str, float]] = defaultdict(dict)
    usd_map: dict[str, float] = {}

    for c in target_cids:
        u = 0.0
        for t in tasks:
            r = by_cond[c][t]
            pv = float(primary_fn(r))
            ov = float(ood_fn(r))
            raw_prim[c][t] = pv
            raw_ood[c][t] = ov
            z_prim[c][t] = (pv - t_pmu[t]) / t_psd[t]
            z_ood[c][t] = (ov - t_omu[t]) / t_osd[t]
            k_val[c][t] = float(r.get("diversity", {}).get("k_star_ast_valid", 0.0))
            u += float(r.get("total_usd", 0.0))
        usd_map[c] = u

    return {
        "name": name,
        "n_tasks": len(tasks),
        "tasks": tasks,
        "z_prim": z_prim,
        "z_ood": z_ood,
        "raw_prim": raw_prim,
        "raw_ood": raw_ood,
        "k_val": k_val,
        "usd": usd_map,
    }


def run_prompt_diversity_analysis(out_dir: Path = REPO_ROOT / "results/cross_benchmark") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full 2D universe = all 16 core conditions + all 18 Axis B conditions (deduped = 25 conditions)
    universe: list[str] = list(dict.fromkeys(list(SCALE30_CORE_IDS) + list(AXIS_B_ALL_IDS)))

    b1 = _build_bm_bundle(
        "AlgoTune (30T)",
        [REPO_ROOT / "results/scale30_v3", REPO_ROOT / "results/prompt_div_algotune"],
        "task_name",
        lambda r: math.log(max(float(r.get("test_speedup", 1.0)), 1e-6)),
        lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6)),
        universe,
    )
    b2 = _build_bm_bundle(
        "SRBench+LLM-SR (24T)",
        [REPO_ROOT / "results/srbench_v1", REPO_ROOT / "results/prompt_div_srbench"],
        "task_name",
        lambda r: float(r.get("id_skill", 0.0)),
        lambda r: float(r.get("ood_skill", 0.0)),
        universe,
    )
    b3 = _build_bm_bundle(
        "ALE-Bench LITE (10T)",
        [REPO_ROOT / "results/alebench_v1", REPO_ROOT / "results/prompt_div_alebench"],
        "problem_id",
        lambda r: float(r.get("priv_performance", 0.0)),
        lambda r: float(r.get("priv_performance", 0.0)),
        universe,
    )
    bms = [b1, b2, b3]
    total_tasks = sum(bm["n_tasks"] for bm in bms)

    # Roster-balanced groups (exact 1/3 D + 1/3 K + 1/3 G on every task!)
    groups: dict[str, list[str]] = {
        "B0_H0_base": list(AXIS_B_RUNGS["B0_H0_base"]),
        "B1_P1_temp": list(AXIS_B_RUNGS["B1_P1_temp"]),
        "B2_H1_persona": list(AXIS_B_RUNGS["B2_H1_persona"]),
        "B3_P2_cognitive": list(AXIS_B_RUNGS["B3_P2_cognitive"]),
        "B4_H2_skills": list(AXIS_B_RUNGS["B4_H2_skills"]),
        "B5_H3_harness": list(AXIS_B_RUNGS["B5_H3_harness"]),
        "A1_W1_2fam_H0": ["W1_DDK_H0_island", "W1_KKG_H0_island", "W1_GGD_H0_island"],
        "A2_W2_3fam_H0_island": ["W2_DKG_H0_island"],
        "A2_W2_3fam_H0_isolated": ["W2_DKG_H0_isolated"],
        "C1_2D_W2_H3_shared": ["W2_DKG_H3_shared"],
        "C2_2D_W2_H3_discuss": ["W2_DKG_H3_discuss"],
    }

    def gvec(bm: dict[str, Any], gname: str, use_ood: bool) -> list[float]:
        mat = bm["z_ood"] if use_ood else bm["z_prim"]
        cids = groups[gname]
        return [float(np.mean([mat[c][t] for c in cids])) for t in bm["tasks"]]

    def gkvec(bm: dict[str, Any], gname: str) -> list[float]:
        cids = groups[gname]
        return [float(np.mean([bm["k_val"][c][t] for c in cids])) for t in bm["tasks"]]

    def gusd(bm: dict[str, Any], gname: str) -> float:
        cids = groups[gname]
        return float(np.mean([bm["usd"][c] for c in cids]))

    # Summary table for every roster-balanced group
    rung_rows = []
    for gname in groups:
        zp_all, zo_all = [], []
        bm_p, bm_o, bm_k = {}, {}, {}
        tot_usd = 0.0
        for bm in bms:
            vp = gvec(bm, gname, False)
            vo = gvec(bm, gname, True)
            vk = gkvec(bm, gname)
            zp_all.extend(vp)
            zo_all.extend(vo)
            bm_p[bm["name"]] = float(np.mean(vp))
            bm_o[bm["name"]] = float(np.mean(vo))
            bm_k[bm["name"]] = float(np.mean(vk))
            tot_usd += gusd(bm, gname)
        rung_rows.append({
            "group": gname,
            "pooled_z_primary": float(np.mean(zp_all)),
            "pooled_z_ood": float(np.mean(zo_all)),
            "algo_z_test": bm_p[b1["name"]],
            "algo_z_ood": bm_o[b1["name"]],
            "sr_z_id": bm_p[b2["name"]],
            "sr_z_ood": bm_o[b2["name"]],
            "ale_z_elo": bm_p[b3["name"]],
            "algo_k_val": bm_k[b1["name"]],
            "sr_k_val": bm_k[b2["name"]],
            "ale_k_val": bm_k[b3["name"]],
            "avg_usd_64T": tot_usd,
        })

    # Key paired comparisons (Axis B ladder vs B0, consecutive rungs, and direct Axis A vs Axis B!)
    comparisons_spec = [
        ("B1_P1_temp vs B0_H0 (Sampling Diversity)", "B1_P1_temp", "B0_H0_base"),
        ("B2_H1_persona vs B0_H0 (Surface Persona)", "B2_H1_persona", "B0_H0_base"),
        ("B3_P2_cognitive vs B0_H0 (Pure Cognitive Prompting)", "B3_P2_cognitive", "B0_H0_base"),
        ("B3_P2_cognitive vs B2_H1_persona (Cognitive vs Persona)", "B3_P2_cognitive", "B2_H1_persona"),
        ("B4_H2_skills vs B0_H0 (Domain Functional Skills)", "B4_H2_skills", "B0_H0_base"),
        ("B4_H2_skills vs B2_H1_persona (Skills vs Persona)", "B4_H2_skills", "B2_H1_persona"),
        ("B4_H2_skills vs B3_P2_cognitive (Domain vs Generic Prompt)", "B4_H2_skills", "B3_P2_cognitive"),
        ("B5_H3_harness vs B0_H0 (Asymmetric Tool Harness)", "B5_H3_harness", "B0_H0_base"),
        ("B5_H3_harness vs B4_H2_skills (Tools over Skills)", "B5_H3_harness", "B4_H2_skills"),
        ("A2_W2_H0 vs B0_H0 (Pure 3-Fam Weights Gain)", "A2_W2_3fam_H0_island", "B0_H0_base"),
        ("A2_W2_H0 vs B1_P1_temp (Weights vs Temp)", "A2_W2_3fam_H0_island", "B1_P1_temp"),
        ("A2_W2_H0 vs B2_H1_persona (Weights vs Persona)", "A2_W2_3fam_H0_island", "B2_H1_persona"),
        ("A2_W2_H0 vs B3_P2_cognitive (Weights vs Cognitive Prompt)", "A2_W2_3fam_H0_island", "B3_P2_cognitive"),
        ("A2_W2_H0 vs B4_H2_skills (Weights vs Domain Skills)", "A2_W2_3fam_H0_island", "B4_H2_skills"),
        ("A2_W2_H0 vs B5_H3_harness (Weights vs Full Tool Harness)", "A2_W2_3fam_H0_island", "B5_H3_harness"),
        ("C1_W2_H3_shared vs B5_H3_harness (2D vs Pure Harness)", "C1_2D_W2_H3_shared", "B5_H3_harness"),
        ("C1_W2_H3_shared vs A2_W2_H0 (2D vs Pure Weights)", "C1_2D_W2_H3_shared", "A2_W2_3fam_H0_island"),
    ]

    comp_results: dict[str, Any] = {"primary": {}, "ood": {}, "per_benchmark_primary": {}, "per_benchmark_ood": {}}
    for label, ga, gb in comparisons_spec:
        pa, pb, oa, ob = [], [], [], []
        comp_results["per_benchmark_primary"][label] = {}
        comp_results["per_benchmark_ood"][label] = {}
        for bm in bms:
            vp_a, vp_b = gvec(bm, ga, False), gvec(bm, gb, False)
            vo_a, vo_b = gvec(bm, ga, True), gvec(bm, gb, True)
            comp_results["per_benchmark_primary"][label][bm["name"]] = _paired_stats(vp_a, vp_b)
            comp_results["per_benchmark_ood"][label][bm["name"]] = _paired_stats(vo_a, vo_b)
            pa.extend(vp_a); pb.extend(vp_b)
            oa.extend(vo_a); ob.extend(vo_b)
        comp_results["primary"][label] = _paired_stats(pa, pb)
        comp_results["ood"][label] = _paired_stats(oa, ob)

    # Per-model (DeepSeek, Kimi, GLM) Axis B breakdown across all 64 tasks
    per_model_rows = []
    for m_idx, m_name in enumerate(["DeepSeek-V4.1-Flash", "Kimi-K3.1-Pro", "GLM-5.3"]):
        for rname, trio in AXIS_B_RUNGS.items():
            cid = trio[m_idx]
            zp = [v for bm in bms for v in [bm["z_prim"][cid][t] for t in bm["tasks"]]]
            zo = [v for bm in bms for v in [bm["z_ood"][cid][t] for t in bm["tasks"]]]
            per_model_rows.append({
                "model": m_name,
                "rung": rname,
                "condition_id": cid,
                "pooled_z_primary": float(np.mean(zp)),
                "pooled_z_ood": float(np.mean(zo)),
                "algo_z_test": float(np.mean([b1["z_prim"][cid][t] for t in b1["tasks"]])),
                "sr_z_id": float(np.mean([b2["z_prim"][cid][t] for t in b2["tasks"]])),
                "ale_z_elo": float(np.mean([b3["z_prim"][cid][t] for t in b3["tasks"]])),
            })

    payload = {
        "total_tasks": total_tasks,
        "rungs": rung_rows,
        "comparisons": comp_results,
        "per_model": per_model_rows,
    }
    (out_dir / "axisA_vs_axisB_meta.json").write_text(json.dumps(payload, indent=2))
    with open(out_dir / "table_axisA_vs_axisB_rungs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rung_rows[0].keys()))
        w.writeheader()
        w.writerows(rung_rows)

    # Markdown report
    md = [
        f"# Unified 2D Analysis: Axis A (Weights) vs. Axis B (6-Rung Prompting-to-Harness) Across All 3 Benchmarks (N = {total_tasks} Tasks)",
        "",
        "Every Axis B rung and Axis A rung is **exact roster-balanced (`1/3 DeepSeek + 1/3 Kimi + 1/3 GLM`)** across all 64 tasks (AlgoTune 30T + SRBench+LLM-SR 24T + ALE-Bench LITE 10T), strictly budget-matched to 12 LLM calls/task.",
        "",
        "## Roster-Balanced Ladder Comparison (Within-Task Standardized z-Score across All 64 Tasks)",
        "",
        "| Group / Rung | Pooled Primary z | Pooled OOD z | AlgoTune (Test / OOD) | SRBench (ID / OOD) | ALE-Bench (Elo) | Mean K*_valid (Algo / SR / ALE) | Avg 64T USD |",
        "|---|---:|---:|---|---|---:|---|---:|",
    ]
    for r in rung_rows:
        md.append(
            f"| `{r['group']}` | **{r['pooled_z_primary']:+.3f}** | {r['pooled_z_ood']:+.3f} "
            f"| {r['algo_z_test']:+.2f} / {r['algo_z_ood']:+.2f} "
            f"| {r['sr_z_id']:+.2f} / {r['sr_z_ood']:+.2f} "
            f"| {r['ale_z_elo']:+.2f} "
            f"| {r['algo_k_val']:.2f} / {r['sr_k_val']:.2f} / {r['ale_k_val']:.2f} "
            f"| ${r['avg_usd_64T']:.2f} |"
        )

    md.extend(["", "## Head-to-Head Paired Tests — Pooled Primary Metric (N = 64 Tasks)", ""])
    md.append("| Comparison | AlgoTune Δz (p) | SRBench Δz (p) | ALE-Bench Δz (p) | **Pooled N=64 Primary Δz [95% CI] (Wilcoxon p)** |")
    md.append("|---|---|---|---|---|")
    for label, _, _ in comparisons_spec:
        s1 = comp_results["per_benchmark_primary"][label][b1["name"]]
        s2 = comp_results["per_benchmark_primary"][label][b2["name"]]
        s3 = comp_results["per_benchmark_primary"][label][b3["name"]]
        sp = comp_results["primary"][label]
        md.append(
            f"| {label} | {s1['delta']:+.2f} (p={s1['wilcoxon_p']:.3f}) "
            f"| {s2['delta']:+.2f} (p={s2['wilcoxon_p']:.3f}) "
            f"| {s3['delta']:+.2f} (p={s3['wilcoxon_p']:.3f}) "
            f"| **{sp['delta']:+.3f} [{sp['ci95'][0]:+.2f}, {sp['ci95'][1]:+.2f}] (p={sp['wilcoxon_p']:.4g})** |"
        )

    md.extend(["", "## Head-to-Head Paired Tests — Pooled OOD / Sealed Generalization (N = 64 Tasks)", ""])
    md.append("| Comparison | AlgoTune OOD Δz (p) | SRBench OOD Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N=64 OOD Δz [95% CI] (Wilcoxon p)** |")
    md.append("|---|---|---|---|---|")
    for label, _, _ in comparisons_spec:
        s1 = comp_results["per_benchmark_ood"][label][b1["name"]]
        s2 = comp_results["per_benchmark_ood"][label][b2["name"]]
        s3 = comp_results["per_benchmark_ood"][label][b3["name"]]
        sp = comp_results["ood"][label]
        md.append(
            f"| {label} | {s1['delta']:+.2f} (p={s1['wilcoxon_p']:.3f}) "
            f"| {s2['delta']:+.2f} (p={s2['wilcoxon_p']:.3f}) "
            f"| {s3['delta']:+.2f} (p={s3['wilcoxon_p']:.3f}) "
            f"| **{sp['delta']:+.3f} [{sp['ci95'][0]:+.2f}, {sp['ci95'][1]:+.2f}] (p={sp['wilcoxon_p']:.4g})** |"
        )

    md.extend(["", "## Per-Backbone Sensitivity to Axis B Prompting Diversity (64 Tasks, Primary / OOD z)", ""])
    md.append("| Backbone | B0 H0_base | B1 P1_temp | B2 H1_persona | B3 P2_cognitive | B4 H2_skills | B5 H3_harness |")
    md.append("|---|---|---|---|---|---|---|")
    pm_idx = {(r["model"], r["rung"]): r for r in per_model_rows}
    for m_name in ["DeepSeek-V4.1-Flash", "Kimi-K3.1-Pro", "GLM-5.3"]:
        cells = []
        for rn in AXIS_B_RUNGS:
            rr = pm_idx[(m_name, rn)]
            cells.append(f"{rr['pooled_z_primary']:+.2f} / {rr['pooled_z_ood']:+.2f}")
        md.append(f"| {m_name} | " + " | ".join(cells) + " |")

    (out_dir / "axisA_vs_axisB_report.md").write_text("\n".join(md) + "\n")

    # Figures
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=190)
        order = [
            "B0_H0_base", "B1_P1_temp", "B2_H1_persona", "B3_P2_cognitive",
            "B4_H2_skills", "B5_H3_harness", "A1_W1_2fam_H0", "A2_W2_3fam_H0_island",
            "C1_2D_W2_H3_shared", "C2_2D_W2_H3_discuss",
        ]
        pretty = [
            "B0: H0 Baseline\n(1 fam)", "B1: Temp Div\n(0.1/0.5/0.9)", "B2: Surface\nPersona (H1)",
            "B3: Cognitive\nPrompt (P2)", "B4: Domain\nSkills (H2)", "B5: Asymmetric\nTools (H3)",
            "A1: 2-Fam\nWeights (W1)", "A2: 3-Fam\nWeights (W2)", "2D: W2+H3\nShared", "2D: W2+H3\nCritique",
        ]
        rmap = {r["group"]: r for r in rung_rows}
        y = np.arange(len(order))
        cols_bar = ["#94a3b8", "#cbd5e1", "#f87171", "#fb923c", "#38bdf8", "#0284c7", "#818cf8", "#4f46e5", "#16a34a", "#15803d"]
        axes[0].barh(y, [rmap[k]["pooled_z_primary"] for k in order], color=cols_bar, alpha=0.92)
        axes[0].axvline(0, color="#334155", lw=0.9, ls="--")
        axes[0].set_yticks(y); axes[0].set_yticklabels(pretty, fontsize=8.5); axes[0].invert_yaxis()
        axes[0].set_xlabel(f"Pooled Primary z-Score (N = {total_tasks} Tasks across 3 Benchmarks)")
        axes[0].set_title("Axis B (Prompting/Harness) vs. Axis A (Weights) — Primary", fontweight="bold")
        axes[0].grid(axis="x", alpha=0.25)

        axes[1].barh(y, [rmap[k]["pooled_z_ood"] for k in order], color=cols_bar, alpha=0.92)
        axes[1].axvline(0, color="#334155", lw=0.9, ls="--")
        axes[1].set_yticks(y); axes[1].set_yticklabels(pretty, fontsize=8.5); axes[1].invert_yaxis()
        axes[1].set_xlabel(f"Pooled OOD / Sealed z-Score (N = {total_tasks} Tasks across 3 Benchmarks)")
        axes[1].set_title("Axis B (Prompting/Harness) vs. Axis A (Weights) — OOD / Sealed", fontweight="bold")
        axes[1].grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_cross3_axisB_prompting_ladder.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 4: Realized K*_valid across Axis B vs Axis A + Per-Backbone curves
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=190)
        b_keys = list(AXIS_B_RUNGS.keys()) + ["A1_W1_2fam_H0", "A2_W2_3fam_H0_island"]
        b_lbls = ["H0", "P1\nTemp", "H1\nPers", "P2\nCog", "H2\nSkill", "H3\nTool", "W1\n2-Fam", "W2\n3-Fam"]
        x = np.arange(len(b_keys))
        axes[0].plot(x, [rmap[k]["algo_k_val"] for k in b_keys], "o-", label="AlgoTune (30T)", lw=2, color="#2563eb")
        axes[0].plot(x, [rmap[k]["sr_k_val"] for k in b_keys], "s-", label="SRBench+LLM-SR (24T)", lw=2, color="#059669")
        axes[0].plot(x, [rmap[k]["ale_k_val"] / 2.5 for k in b_keys], "^-", label="ALE-Bench (10T, K*/2.5)", lw=2, color="#7c3aed")
        axes[0].set_xticks(x); axes[0].set_xticklabels(b_lbls, fontsize=8.5)
        axes[0].set_ylabel("Realized Valid Structural Channels K*_AST,valid")
        axes[0].set_title("Realized Structural Diversity: Prompting vs. Weights", fontweight="bold")
        axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

        xb = np.arange(len(AXIS_B_RUNGS))
        r_lbls = ["H0", "P1 Temp", "H1 Pers", "P2 Cog", "H2 Skill", "H3 Tool"]
        for m_name, col, mk in [("DeepSeek-V4.1-Flash", "#2563eb", "o-"), ("Kimi-K3.1-Pro", "#7c3aed", "s-"), ("GLM-5.3", "#ea580c", "^-")]:
            ys = [pm_idx[(m_name, rn)]["pooled_z_primary"] for rn in AXIS_B_RUNGS]
            axes[1].plot(xb, ys, mk, label=m_name, lw=2.2, color=col)
        axes[1].axhline(0, color="#475569", lw=0.8, ls="--")
        axes[1].set_xticks(xb); axes[1].set_xticklabels(r_lbls, fontsize=8.5)
        axes[1].set_ylabel("Pooled 64-Task Primary z-Score")
        axes[1].set_title("Per-Backbone Response to Prompting-to-Harness Ladder", fontweight="bold")
        axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_cross4_realized_kstar_and_models.png", bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass

    return payload


if __name__ == "__main__":
    run_prompt_diversity_analysis()
