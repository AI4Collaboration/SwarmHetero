"""Unified V3 Full-Harness Meta-Analysis (Equal-Strength D/K/G, K=1->2->3 across 100T, Scaling N=3->6->12->18)."""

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

from swarm_diversity.config import (
    REPO_ROOT,
    V3_N3_IDS,
    V3_N6_IDS,
    V3_N12_IDS,
    V3_N18_IDS,
)


def _load_gz(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _paired_stats(a: list[float], b: list[float], n_boot: int = 5000) -> dict[str, Any]:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diffs = va - vb
    rng = np.random.default_rng(202603)
    boots = diffs[rng.integers(0, len(diffs), size=(n_boot, len(diffs)))].mean(axis=1)
    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    nz = diffs[np.abs(diffs) > 1e-9]
    pval = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    return {
        "n": len(diffs),
        "delta": float(np.mean(diffs)),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "p": pval,
        "wins": wins,
        "losses": losses,
        "ties": len(diffs) - wins - losses,
    }


def _extract(name: str, files: list[Path], tkey: str, prim_fn: Any, ood_fn: Any, cids: list[str]) -> dict[str, Any]:
    by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    all_t: set[str] = set()
    for p in files:
        for r in _load_gz(p):
            c = r.get("condition_id")
            if c in cids:
                by_c[c][r[tkey]] = r
                all_t.add(r[tkey])
    tasks = sorted(t for t in all_t if all(t in by_c[c] for c in cids))
    if not tasks:
        return {"name": name, "n_tasks": 0, "tasks": []}

    z_p, z_o, n100_o, rank_o = defaultdict(dict), defaultdict(dict), defaultdict(dict), defaultdict(dict)
    em_agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    raw_o: dict[str, list[float]] = defaultdict(list)

    for t in tasks:
        pvals = {c: float(prim_fn(by_c[c][t])) for c in cids}
        ovals = {c: float(ood_fn(by_c[c][t])) for c in cids}
        pmu, psd = float(np.mean(list(pvals.values()))), max(float(np.std(list(pvals.values()))), 1e-6)
        omu, osd = float(np.mean(list(ovals.values()))), max(float(np.std(list(ovals.values()))), 1e-6)
        lo, hi = min(ovals.values()), max(ovals.values())
        span = (hi - lo) if (hi > lo) else 1.0
        sv = sorted(ovals.values(), reverse=True)
        for c in cids:
            z_p[c][t] = (pvals[c] - pmu) / psd
            z_o[c][t] = (ovals[c] - omu) / osd
            n100_o[c][t] = 100.0 * (ovals[c] - lo) / span
            rank_o[c][t] = 1.0 + float(np.mean([i for i, v in enumerate(sv) if abs(v - ovals[c]) < 1e-9]))
            raw_o[c].append(ovals[c])
            em = by_c[c][t].get("emergent", {})
            for k in (
                "k_star_ast_valid", "k_valid_r1", "k_valid_r2", "k_valid_r3", "k_valid_r4",
                "r2plus_ast_fork_peer_rate", "r2plus_ast_cross_family_fork_rate", "r2plus_ast_hybrid_rate",
            ):
                em_agg[c][k].append(float(em.get(k, 0.0)))
            em_agg[c]["champ_xfam"].append(1.0 if em.get("champion_cross_family_ast") else 0.0)

    return {
        "name": name, "n_tasks": len(tasks), "tasks": tasks,
        "z_p": z_p, "z_o": z_o, "n100_o": n100_o, "rank_o": rank_o, "raw_o": raw_o,
        "em": {c: {k: float(np.mean(vs)) for k, vs in d.items()} for c, d in em_agg.items()},
    }


def run_v3_meta_analysis(out_dir: Path = REPO_ROOT / "results/v3_analysis") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bm_specs = [
        ("ADRS Systems", REPO_ROOT / "results/v3_adrs_n3/runs.jsonl.gz", "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlphaEvolve Maths", REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl.gz", "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlgoTune", REPO_ROOT / "results/v3_algotune_n3/runs.jsonl.gz", "task_name",
         lambda r: math.log(max(float(r.get("test_speedup", 1.0)), 1e-6)),
         lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6))),
        ("ALE-Bench", REPO_ROOT / "results/v3_alebench_n3/runs.jsonl.gz", "problem_id",
         lambda r: float(r.get("priv_performance", 0.0)), lambda r: float(r.get("priv_performance", 0.0))),
    ]
    bms = [bm for bm in (_extract(n, [p], tk, pf, of, V3_N3_IDS) for n, p, tk, pf, of in bm_specs) if bm["n_tasks"] > 0]
    total_t = sum(b["n_tasks"] for b in bms)

    groups = {
        "K=1_Homo_0.00b": ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG"],
        "K=2_2Fam_0.92b": ["V3_N3_K2_DDK", "V3_N3_K2_KKG", "V3_N3_K2_GGD"],
        "K=3_Full_1.58b": ["V3_N3_K3_DKG"],
    }

    def gvec(bm: dict[str, Any], g: str, metric: str) -> list[float]:
        mat = bm[metric]
        cids = groups[g] if g in groups else [g]
        return [float(np.mean([mat[c][t] for c in cids])) for t in bm["tasks"]]

    rows = []
    for gn, cids in groups.items():
        n100, rnk, zo, zp = [], [], [], []
        bm_n100 = {}
        kv, xfam, cxfam = [], [], []
        for bm in bms:
            v100 = gvec(bm, gn, "n100_o")
            n100.extend(v100)
            bm_n100[bm["name"]] = float(np.mean(v100))
            rnk.extend(gvec(bm, gn, "rank_o"))
            zo.extend(gvec(bm, gn, "z_o"))
            zp.extend(gvec(bm, gn, "z_p"))
            kv.append(float(np.mean([bm["em"][c]["k_star_ast_valid"] for c in cids])))
            xfam.append(float(np.mean([bm["em"][c]["r2plus_ast_cross_family_fork_rate"] for c in cids])))
            cxfam.append(float(np.mean([bm["em"][c]["champ_xfam"] for c in cids])))
        rows.append({
            "group": gn,
            "score_0_100": float(np.mean(n100)),
            "mean_rank": float(np.mean(rnk)),
            "ood_z": float(np.mean(zo)),
            "prim_z": float(np.mean(zp)),
            **{f"{bm['name']}_0_100": bm_n100[bm["name"]] for bm in bms},
            "k_valid": float(np.mean(kv)),
            "xfam_fork_pct": 100.0 * float(np.mean(xfam)),
            "champ_xfam_pct": 100.0 * float(np.mean(cxfam)),
        })

    hyps = [
        ("K=2 vs K=1 (0.92b vs 0.00b)", "K=2_2Fam_0.92b", "K=1_Homo_0.00b"),
        ("K=3 vs K=1 (1.58b vs 0.00b)", "K=3_Full_1.58b", "K=1_Homo_0.00b"),
        ("K=3 vs K=2 (1.58b vs 0.92b)", "K=3_Full_1.58b", "K=2_2Fam_0.92b"),
        ("K=3 vs 3xDeepSeek", "V3_N3_K3_DKG", "V3_N3_K1_DDD"),
        ("K=3 vs 3xKimi", "V3_N3_K3_DKG", "V3_N3_K1_KKK"),
        ("K=3 vs 3xGLM", "V3_N3_K3_DKG", "V3_N3_K1_GGG"),
    ]
    tests_n100, tests_z = {}, {}
    for lbl, ga, gb in hyps:
        a100 = [v for bm in bms for v in gvec(bm, ga, "n100_o")]
        b100 = [v for bm in bms for v in gvec(bm, gb, "n100_o")]
        az = [v for bm in bms for v in gvec(bm, ga, "z_o")]
        bz = [v for bm in bms for v in gvec(bm, gb, "z_o")]
        tests_n100[lbl] = _paired_stats(a100, b100)
        tests_z[lbl] = _paired_stats(az, bz)

    # Multi-point Swarm Scaling Law: N = 3 -> 6 -> 12 (40T) and N = 3 -> 6 -> 12 -> 18 (20T)
    scale_cids_3_6_12 = ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG", "V3_N3_K3_DKG"] + list(V3_N6_IDS) + list(V3_N12_IDS)
    scale_specs = [
        ("ADRS", [REPO_ROOT / "results/v3_adrs_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_adrs_scale/runs.jsonl.gz"], "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlphaEvolve", [REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_alphaevolve_scale/runs.jsonl.gz"], "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlgoTune", [REPO_ROOT / "results/v3_algotune_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_algotune_scale/runs.jsonl.gz"], "task_name",
         lambda r: math.log(max(float(r.get("test_speedup", 1.0)), 1e-6)),
         lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6))),
        ("ALE-Bench", [REPO_ROOT / "results/v3_alebench_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_alebench_scale/runs.jsonl.gz"], "problem_id",
         lambda r: float(r.get("priv_performance", 0.0)), lambda r: float(r.get("priv_performance", 0.0))),
    ]
    sbms = [bm for bm in (_extract(n, ps, tk, pf, of, scale_cids_3_6_12) for n, ps, tk, pf, of in scale_specs) if bm["n_tasks"] > 0]
    scale_out = None
    if sbms:
        sg = {
            "N3_Homo": ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG"],
            "N3_Hetero": ["V3_N3_K3_DKG"],
            "N6_Homo": ["V3_N6_K1_D6", "V3_N6_K1_K6", "V3_N6_K1_G6"],
            "N6_Hetero": ["V3_N6_K3_DKG2"],
            "N12_Homo": ["V3_N12_K1_D12", "V3_N12_K1_K12", "V3_N12_K1_G12"],
            "N12_Hetero": ["V3_N12_K3_DKG4"],
        }
        svec = lambda k, m: [float(np.mean([b[m][c][t] for c in sg[k]])) for b in sbms for t in b["tasks"]]
        scale_out = {
            "n_tasks": sum(b["n_tasks"] for b in sbms),
            "means": {k: {"score_0_100": float(np.mean(svec(k, "n100_o"))), "ood_z": float(np.mean(svec(k, "z_o")))} for k in sg},
            "tests_0_100": {
                "N3_Het_vs_N6_Hom": _paired_stats(svec("N3_Hetero", "n100_o"), svec("N6_Homo", "n100_o")),
                "N3_Het_vs_N12_Hom": _paired_stats(svec("N3_Hetero", "n100_o"), svec("N12_Homo", "n100_o")),
                "N6_Het_vs_N6_Hom": _paired_stats(svec("N6_Hetero", "n100_o"), svec("N6_Homo", "n100_o")),
                "N12_Het_vs_N12_Hom": _paired_stats(svec("N12_Hetero", "n100_o"), svec("N12_Homo", "n100_o")),
                "N12_Het_vs_N3_Het": _paired_stats(svec("N12_Hetero", "n100_o"), svec("N3_Hetero", "n100_o")),
            },
        }

    # Ultra-scale N=18 (ADRS + AlphaEvolve = 20T)
    cids_18 = scale_cids_3_6_12 + list(V3_N18_IDS)
    ultra_specs = [
        ("ADRS", [REPO_ROOT / "results/v3_adrs_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_adrs_scale/runs.jsonl.gz", REPO_ROOT / "results/v3_openended_n18/runs.jsonl.gz"],
         "task_name", lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlphaEvolve", [REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl.gz", REPO_ROOT / "results/v3_alphaevolve_scale/runs.jsonl.gz", REPO_ROOT / "results/v3_openended_n18/runs.jsonl.gz"],
         "task_name", lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
    ]
    ubms = [bm for bm in (_extract(n, ps, tk, pf, of, cids_18) for n, ps, tk, pf, of in ultra_specs) if bm["n_tasks"] > 0]
    ultra_out = None
    if ubms:
        ug = {
            "N3_Homo": ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG"], "N3_Hetero": ["V3_N3_K3_DKG"],
            "N6_Homo": ["V3_N6_K1_D6", "V3_N6_K1_K6", "V3_N6_K1_G6"], "N6_Hetero": ["V3_N6_K3_DKG2"],
            "N12_Homo": ["V3_N12_K1_D12", "V3_N12_K1_K12", "V3_N12_K1_G12"], "N12_Hetero": ["V3_N12_K3_DKG4"],
            "N18_Homo": ["V3_N18_K1_D18", "V3_N18_K1_K18", "V3_N18_K1_G18"], "N18_Hetero": ["V3_N18_K3_DKG6"],
        }
        uvec = lambda k, m: [float(np.mean([b[m][c][t] for c in ug[k]])) for b in ubms for t in b["tasks"]]
        ultra_out = {
            "n_tasks": sum(b["n_tasks"] for b in ubms),
            "means": {k: {"score_0_100": float(np.mean(uvec(k, "n100_o"))), "ood_z": float(np.mean(uvec(k, "z_o")))} for k in ug},
            "N18_Het_vs_N18_Hom": _paired_stats(uvec("N18_Hetero", "n100_o"), uvec("N18_Homo", "n100_o")),
            "N3_Het_vs_N18_Hom": _paired_stats(uvec("N3_Hetero", "n100_o"), uvec("N18_Homo", "n100_o")),
        }

    meta = {
        "total_tasks": total_t,
        "benchmarks": [{"name": b["name"], "n_tasks": b["n_tasks"]} for b in bms],
        "groups": rows,
        "tests_0_100": tests_n100,
        "tests_z": tests_z,
        "scaling_3_6_12": scale_out,
        "ultra_3_6_12_18": ultra_out,
    }
    (out_dir / "v3_meta.json").write_text(json.dumps(meta, indent=2))
    if rows:
        with open(out_dir / "v3_ladder.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    md = [
        f"# SwarmHetero V3: Full-Harness Equal-Strength OSS Swarming (D/K/G, N={total_t} Tasks)",
        "",
        "| Group | 0-100 Score | Mean Rank (1-7) | OOD z | " + " | ".join(f"{b['name']} (0-100)" for b in bms) + " | K*_valid | Cross-Fam Fork | Champ Cross-Fam |",
        "|---|---:|---:|---:|" + "---:|" * len(bms) + "---:|---:|---:|",
    ]
    for r in rows:
        bc = " | ".join(f"{r[b['name']+'_0_100']:.1f}" for b in bms)
        md.append(f"| `{r['group']}` | **{r['score_0_100']:.1f}** | {r['mean_rank']:.2f} | {r['ood_z']:+.3f} | {bc} | {r['k_valid']:.2f} | {r['xfam_fork_pct']:.1f}% | {r['champ_xfam_pct']:.1f}% |")
    md.extend(["", "## Paired Hypothesis Tests (0-100 Score & z-Score)", ""])
    for lbl, _, _ in hyps:
        s100, sz = tests_n100[lbl], tests_z[lbl]
        md.append(f"- **{lbl}**: 0-100 Δ = {s100['delta']:+.2f} [{s100['ci95'][0]:+.1f}, {s100['ci95'][1]:+.1f}] ({s100['wins']}W-{s100['losses']}L, p={s100['p']:.4g}) | z Δ = {sz['delta']:+.3f} (p={sz['p']:.4g})")
    if scale_out:
        md.extend(["", f"## Multi-Point Swarm Scaling Law: N = 3 -> 6 -> 12 (N = {scale_out['n_tasks']} Tasks)", ""])
        for k, v in scale_out["means"].items():
            md.append(f"- `{k}`: 0-100 = **{v['score_0_100']:.1f}** | OOD z = {v['ood_z']:+.3f}")
        for k, s in scale_out["tests_0_100"].items():
            md.append(f"- **{k}**: Δ(0-100) = {s['delta']:+.2f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}] ({s['wins']}W-{s['losses']}L, p={s['p']:.4g})")
    if ultra_out:
        md.extend(["", f"## Ultra-Scale N = 3 -> 6 -> 12 -> 18 (N = {ultra_out['n_tasks']} Tasks)", ""])
        for k, v in ultra_out["means"].items():
            md.append(f"- `{k}`: 0-100 = **{v['score_0_100']:.1f}** | OOD z = {v['ood_z']:+.3f}")
    (out_dir / "v3_report.md").write_text("\n".join(md) + "\n")

    # Figures
    try:
        if rows:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=190)
            xs = np.arange(len(rows))
            axes[0].bar(xs, [r["score_0_100"] for r in rows], width=0.52, color=["#ef4444", "#f59e0b", "#16a34a"])
            axes[0].set_xticks(xs); axes[0].set_xticklabels(["K=1 Homo\n(0.00b)", "K=2 2-Fam\n(0.92b)", "K=3 Full DKG\n(1.58b)"])
            axes[0].set_ylabel(f"Mean 0-100 Normalized OOD Score (N={total_t} Tasks)")
            axes[0].set_title("V3 Full-Harness Progressive Heterogeneity (D/K/G)", fontweight="bold")
            axes[0].grid(axis="y", alpha=0.25)

            if scale_out:
                ns = [3, 6, 12]
                hom = [scale_out["means"][f"N{n}_Homo"]["score_0_100"] for n in ns]
                het = [scale_out["means"][f"N{n}_Hetero"]["score_0_100"] for n in ns]
                axes[1].plot(ns, hom, "o--", lw=2.3, color="#ef4444", label="Homogeneous (K=1)")
                axes[1].plot(ns, het, "s-", lw=2.5, color="#16a34a", label="Heterogeneous (K=3 D+K+G)")
                axes[1].set_xticks(ns)
                axes[1].set_xlabel("Swarm Size N (4 rounds = 4N calls)")
                axes[1].set_ylabel(f"Mean 0-100 OOD Score (N={scale_out['n_tasks']} Tasks)")
                axes[1].set_title("Swarm-Size Scaling Law: Diversity vs. Copies", fontweight="bold")
                axes[1].legend(); axes[1].grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(out_dir / "fig_v3_main.png", bbox_inches="tight")
            plt.close(fig)
    except Exception:
        pass
    return meta


if __name__ == "__main__":
    run_v3_meta_analysis()
