"""Unified 4-Benchmark Meta-Analysis for Self-Organizing SwarmHetero (K=1->2->3->4, Swarm vs Indep, N=4->16)."""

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

from swarm_diversity.config import REPO_ROOT, SWARM_N4_FREE_IDS, SWARM_N4_IDS, SWARM_N16_IDS
from swarm_diversity.metrics import shannon_entropy_bits


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _find_runs(d: Path) -> Path | None:
    for fn in ("runs.jsonl.gz", "runs.jsonl"):
        if (d / fn).exists():
            return d / fn
    return None


def _paired_stats(a: list[float], b: list[float], n_boot: int = 5000) -> dict[str, Any]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    diffs = va - vb
    mean_d = float(np.mean(diffs))
    rng = np.random.default_rng(202601)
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


def _extract_bm(
    name: str,
    dirs: list[Path],
    task_key: str,
    primary_fn: Any,
    ood_fn: Any,
    target_cids: list[str],
) -> dict[str, Any]:
    by_cond: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    all_t = set()
    for d in dirs:
        p = _find_runs(d)
        if p is None:
            continue
        for r in _load_jsonl(p):
            cid = r["condition_id"]
            if cid in target_cids:
                by_cond[cid][r[task_key]] = r
                all_t.add(r[task_key])
    tasks = sorted(t for t in all_t if all(t in by_cond[c] for c in target_cids))
    if not tasks:
        return {"name": name, "n_tasks": 0, "tasks": []}

    t_pmu = {t: float(np.mean([primary_fn(by_cond[c][t]) for c in target_cids])) for t in tasks}
    t_psd = {t: max(float(np.std([primary_fn(by_cond[c][t]) for c in target_cids])), 1e-6) for t in tasks}
    t_omu = {t: float(np.mean([ood_fn(by_cond[c][t]) for c in target_cids])) for t in tasks}
    t_osd = {t: max(float(np.std([ood_fn(by_cond[c][t]) for c in target_cids])), 1e-6) for t in tasks}

    z_p, z_o = defaultdict(dict), defaultdict(dict)
    em_agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    usd_map = {}
    for c in target_cids:
        u = 0.0
        for t in tasks:
            r = by_cond[c][t]
            z_p[c][t] = (float(primary_fn(r)) - t_pmu[t]) / t_psd[t]
            z_o[c][t] = (float(ood_fn(r)) - t_omu[t]) / t_osd[t]
            u += float(r.get("total_usd", 0.0))
            em = r.get("emergent", {})
            for k in (
                "k_star_ast_valid", "k_star_ast_invalid", "k_valid_r1", "k_valid_r2", "k_valid_r3",
                "r2plus_peer_mention_rate", "r2plus_cross_family_ref_rate",
                "r2plus_ast_fork_peer_rate", "r2plus_ast_cross_family_fork_rate",
                "r2plus_ast_hybrid_rate", "mean_note_words",
            ):
                em_agg[c][k].append(float(em.get(k, 0.0)))
            em_agg[c]["champ_from_peer_ast"].append(1.0 if em.get("champion_from_peer_ast") else 0.0)
            em_agg[c]["champ_cross_family_ast"].append(1.0 if em.get("champion_cross_family_ast") else 0.0)
        usd_map[c] = u

    # Mechanistic correlations (within-task standardized)
    corrs = {}
    for feat in ("weight_entropy_bits", "k_star_ast_valid", "k_star_ast_invalid", "k_star_ast_all", "r2plus_ast_hybrid_rate"):
        xs, yp, yo = [], [], []
        for c in target_cids:
            for t in tasks:
                r = by_cond[c][t]
                xv = shannon_entropy_bits(r.get("roster", [])) if feat == "weight_entropy_bits" else float(r.get("emergent", {}).get(feat, 0.0))
                xs.append(xv); yp.append(z_p[c][t]); yo.append(z_o[c][t])
        if len(set(xs)) < 2 or len(set(yp)) < 2:
            rp, pp = 0.0, 1.0
        else:
            rp, pp = spearmanr(xs, yp)
        if len(set(xs)) < 2 or len(set(yo)) < 2:
            ro, po = 0.0, 1.0
        else:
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
        "z_p": z_p,
        "z_o": z_o,
        "em": {c: {k: float(np.mean(vs)) for k, vs in d.items()} for c, d in em_agg.items()},
        "usd": usd_map,
        "corrs": corrs,
    }


def run_swarm_meta_analysis(out_dir: Path = REPO_ROOT / "results/cross_benchmark") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bm_specs = [
        ("ADRS Systems", [REPO_ROOT / "results/adrs_swarm"], "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlphaEvolve Maths", [REPO_ROOT / "results/alphaevolve_swarm"], "task_name",
         lambda r: float(r.get("best_dev_score", 0.0)), lambda r: float(r.get("sealed_score", 0.0))),
        ("AlgoTune", [REPO_ROOT / "results/algotune_swarm"], "task_name",
         lambda r: math.log(max(float(r.get("test_speedup", 1.0)), 1e-6)),
         lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6))),
        ("ALE-Bench", [REPO_ROOT / "results/alebench_swarm"], "problem_id",
         lambda r: float(r.get("priv_performance", 0.0)), lambda r: float(r.get("priv_performance", 0.0))),
    ]
    # Primary 100-task matrix uses the 11 pure Free Self-Organizing Swarming conditions (K=1->2->3->4)
    bms = [bm for bm in (_extract_bm(n, ds, tk, pf, of, SWARM_N4_FREE_IDS) for n, ds, tk, pf, of in bm_specs) if bm["n_tasks"] > 0]
    total_tasks = sum(bm["n_tasks"] for bm in bms)

    # Best-of-N (Independent) vs Free Swarming subset (tasks that also ran I4_* controls, e.g., ADRS + AlphaEvolve = 20T)
    indep_bms = [bm for bm in (_extract_bm(n, ds, tk, pf, of, SWARM_N4_IDS) for n, ds, tk, pf, of in bm_specs) if bm["n_tasks"] > 0]

    groups = {
        "Swarm_K1_0.0b": ["S4_K1_DDDD", "S4_K1_KKKK", "S4_K1_GGGG", "S4_K1_NNNN"],
        "Swarm_K2_1.0b": ["S4_K2_DDKK", "S4_K2_GGNN"],
        "Swarm_K3_1.5b": ["S4_K3_DDKG", "S4_K3_KKGN", "S4_K3_GGND", "S4_K3_NNDK"],
        "Swarm_K4_2.0b": ["S4_K4_DKGN"],
    }

    def gvec(bm: dict[str, Any], g: str, ood: bool) -> list[float]:
        mat = bm["z_o"] if ood else bm["z_p"]
        cids = groups[g] if g in groups else [g]
        return [float(np.mean([mat[c][t] for c in cids])) for t in bm["tasks"]]

    group_rows = []
    for gname, cids in groups.items():
        zp, zo = [], []
        k1, k2, k3, kv, fork_r, hyb_r, xfam_r = [], [], [], [], [], [], []
        bm_o = {}
        for bm in bms:
            vp, vo = gvec(bm, gname, False), gvec(bm, gname, True)
            zp.extend(vp); zo.extend(vo)
            bm_o[bm["name"]] = float(np.mean(vo))
            k1.append(float(np.mean([bm["em"][c]["k_valid_r1"] for c in cids])))
            k2.append(float(np.mean([bm["em"][c]["k_valid_r2"] for c in cids])))
            k3.append(float(np.mean([bm["em"][c]["k_valid_r3"] for c in cids])))
            kv.append(float(np.mean([bm["em"][c]["k_star_ast_valid"] for c in cids])))
            fork_r.append(float(np.mean([bm["em"][c]["r2plus_ast_fork_peer_rate"] for c in cids])))
            hyb_r.append(float(np.mean([bm["em"][c]["r2plus_ast_hybrid_rate"] for c in cids])))
            xfam_r.append(float(np.mean([bm["em"][c]["r2plus_ast_cross_family_fork_rate"] for c in cids])))
        group_rows.append({
            "group": gname,
            "pooled_z_primary": float(np.mean(zp)),
            "pooled_z_ood": float(np.mean(zo)),
            **{f"{bm['name']}_ood": bm_o[bm["name"]] for bm in bms},
            "k_valid": float(np.mean(kv)),
            "k_r1": float(np.mean(k1)),
            "k_r2": float(np.mean(k2)),
            "k_r3": float(np.mean(k3)),
            "ast_fork_rate": float(np.mean(fork_r)),
            "ast_xfam_fork_rate": float(np.mean(xfam_r)),
            "ast_hybrid_rate": float(np.mean(hyb_r)),
        })

    hyps = [
        ("K=2 vs K=1 Free Swarming (1.0b vs 0.0b)", "Swarm_K2_1.0b", "Swarm_K1_0.0b"),
        ("K=3 vs K=1 Free Swarming (1.5b vs 0.0b)", "Swarm_K3_1.5b", "Swarm_K1_0.0b"),
        ("K=4 vs K=1 Free Swarming (2.0b vs 0.0b)", "Swarm_K4_2.0b", "Swarm_K1_0.0b"),
        ("K=4 vs K=2 Free Swarming (2.0b vs 1.0b)", "Swarm_K4_2.0b", "Swarm_K2_1.0b"),
        ("K=4 vs K=3 Free Swarming (2.0b vs 1.5b)", "Swarm_K4_2.0b", "Swarm_K3_1.5b"),
    ]
    comp_p, comp_o, per_bm_o = {}, {}, {}
    for label, ga, gb in hyps:
        pa, pb, oa, ob = [], [], [], []
        per_bm_o[label] = {}
        for bm in bms:
            vp_a, vp_b = gvec(bm, ga, False), gvec(bm, gb, False)
            vo_a, vo_b = gvec(bm, ga, True), gvec(bm, gb, True)
            per_bm_o[label][bm["name"]] = _paired_stats(vo_a, vo_b)
            pa.extend(vp_a); pb.extend(vp_b)
            oa.extend(vo_a); ob.extend(vo_b)
        comp_p[label] = _paired_stats(pa, pb)
        comp_o[label] = _paired_stats(oa, ob)

    indep_summary = None
    if indep_bms:
        ig = {
            "Swarm_K1": ["S4_K1_DDDD", "S4_K1_KKKK", "S4_K1_GGGG", "S4_K1_NNNN"],
            "Swarm_K4": ["S4_K4_DKGN"],
            "Indep_K1": ["I4_K1_DDDD", "I4_K1_KKKK", "I4_K1_GGGG", "I4_K1_NNNN"],
            "Indep_K4": ["I4_K4_DKGN"],
        }
        def ivec(g: str, ood: bool) -> list[float]:
            return [float(np.mean([(b["z_o"] if ood else b["z_p"])[c][t] for c in ig[g]])) for b in indep_bms for t in b["tasks"]]
        indep_summary = {
            "n_tasks": sum(b["n_tasks"] for b in indep_bms),
            "Swarm_K1_vs_Indep_K1_ood": _paired_stats(ivec("Swarm_K1", True), ivec("Indep_K1", True)),
            "Swarm_K4_vs_Indep_K4_ood": _paired_stats(ivec("Swarm_K4", True), ivec("Indep_K4", True)),
            "Swarm_K4_vs_Indep_K1_ood": _paired_stats(ivec("Swarm_K4", True), ivec("Indep_K1", True)),
            "Indep_K4_vs_Indep_K1_ood": _paired_stats(ivec("Indep_K4", True), ivec("Indep_K1", True)),
        }

    # Check N=4 vs N=16 Scaling if N=16 runs exist!
    scaling_cids = ["S4_K1_DDDD", "S4_K1_KKKK", "S4_K1_GGGG", "S4_K1_NNNN", "S4_K4_DKGN"] + list(SWARM_N16_IDS)
    scale_bms = []
    for n, ds, tk, pf, of in bm_specs:
        sdir = None
        for suf in ("_n16", "_scale16"):
            cand = Path(str(ds[0]).replace("_swarm", suf))
            if _find_runs(cand) is not None:
                sdir = cand
                break
        if sdir is not None:
            sbm = _extract_bm(n, [ds[0], sdir], tk, pf, of, scaling_cids)
            if sbm["n_tasks"] > 0:
                scale_bms.append(sbm)

    scale_summary = None
    if scale_bms:
        s_tasks = sum(b["n_tasks"] for b in scale_bms)
        sgroups = {
            "N4_Homo_K1": ["S4_K1_DDDD", "S4_K1_KKKK", "S4_K1_GGGG", "S4_K1_NNNN"],
            "N4_Hetero_K4": ["S4_K4_DKGN"],
            "N16_Homo_K1": ["S16_K1_D16", "S16_K1_K16", "S16_K1_G16", "S16_K1_N16"],
            "N16_Hetero_K4": ["S16_K4_DKGN4"],
        }
        s_means = {}
        for sg, scids in sgroups.items():
            vp = [float(np.mean([b["z_p"][c][t] for c in scids])) for b in scale_bms for t in b["tasks"]]
            vo = [float(np.mean([b["z_o"][c][t] for c in scids])) for b in scale_bms for t in b["tasks"]]
            s_means[sg] = {"prim_z": float(np.mean(vp)), "ood_z": float(np.mean(vo))}
        n4_het_o = [b["z_o"]["S4_K4_DKGN"][t] for b in scale_bms for t in b["tasks"]]
        n16_hom_o = [float(np.mean([b["z_o"][c][t] for c in sgroups["N16_Homo_K1"]])) for b in scale_bms for t in b["tasks"]]
        n16_het_o = [b["z_o"]["S16_K4_DKGN4"][t] for b in scale_bms for t in b["tasks"]]
        scale_summary = {
            "n_tasks": s_tasks,
            "means": s_means,
            "N4_Hetero_vs_N16_Homo_ood": _paired_stats(n4_het_o, n16_hom_o),
            "N16_Hetero_vs_N16_Homo_ood": _paired_stats(n16_het_o, n16_hom_o),
            "N16_Hetero_vs_N4_Hetero_ood": _paired_stats(n16_het_o, n4_het_o),
        }

    # Individual K=1 model family leaderboard vs K=4 Hetero
    solo_cids = ["S4_K1_DDDD", "S4_K1_KKKK", "S4_K1_GGGG", "S4_K1_NNNN"]
    solo_stats = {}
    for cid in solo_cids:
        vp = [bm["z_p"][cid][t] for bm in bms for t in bm["tasks"]]
        vo = [bm["z_o"][cid][t] for bm in bms for t in bm["tasks"]]
        solo_stats[cid] = {
            "prim_z": float(np.mean(vp)),
            "ood_z": float(np.mean(vo)),
            "per_bm_ood": {bm["name"]: float(np.mean([bm["z_o"][cid][t] for t in bm["tasks"]])) for bm in bms},
            "usd": float(sum(bm["usd"][cid] for bm in bms)),
        }
    best_solo_cid = max(solo_cids, key=lambda c: solo_stats[c]["ood_z"])
    k4_vs_best_solo_ood = _paired_stats(
        [bm["z_o"]["S4_K4_DKGN"][t] for bm in bms for t in bm["tasks"]],
        [bm["z_o"][best_solo_cid][t] for bm in bms for t in bm["tasks"]],
    )

    meta = {
        "total_tasks": total_tasks,
        "benchmarks": [{k: bm[k] for k in ("name", "n_tasks", "corrs")} for bm in bms],
        "groups": group_rows,
        "solo_families": solo_stats,
        "best_solo_family": best_solo_cid,
        "k4_vs_best_solo_ood": k4_vs_best_solo_ood,
        "pooled_primary": comp_p,
        "pooled_ood": comp_o,
        "per_bm_ood": per_bm_o,
        "indep_control": indep_summary,
        "scaling_n4_n16": scale_summary,
    }
    (out_dir / "swarm_meta.json").write_text(json.dumps(meta, indent=2))
    with open(out_dir / "table_swarm_ladder.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)

    md = [
        f"# SwarmHetero: Self-Organizing Swarming Across Progressive Heterogeneity (K=1→2→3→4, N={total_tasks} Open-Ended Tasks)",
        "",
        "Zero predefined roles, zero predefined org charts, all 4 OSS families (`DeepSeek`, `Kimi`, `GLM`, `Nemotron`) at uniform `reasoning=high`, exact `1/4` marginal balance at every level.",
        "",
        "## Progressive Heterogeneity & Emergent Dynamics (Within-Task Standardized z-Score)",
        "",
        "| Group | Primary z | Sealed/OOD z | " + " | ".join(f"{bm['name']} OOD" for bm in bms) + " | K*_valid (R1→R2→R3) | AST Fork Peer | AST Cross-Fam | AST Hybrid |",
        "|---|---:|---:|" + "---:|" * len(bms) + "---|---:|---:|---:|",
    ]
    for r in group_rows:
        bcells = " | ".join(f"{r[bm['name']+'_ood']:+.2f}" for bm in bms)
        md.append(
            f"| `{r['group']}` | {r['pooled_z_primary']:+.3f} | **{r['pooled_z_ood']:+.3f}** | {bcells} "
            f"| {r['k_valid']:.2f} ({r['k_r1']:.2f}→{r['k_r2']:.2f}→{r['k_r3']:.2f}) "
            f"| {100*r['ast_fork_rate']:.0f}% | {100*r['ast_xfam_fork_rate']:.0f}% | {100*r['ast_hybrid_rate']:.0f}% |"
        )
    md.extend(["", f"## Paired Hypothesis Tests (N = {total_tasks} Tasks)", ""])
    md.append("| Hypothesis | " + " | ".join(f"{bm['name']} OOD Δz" for bm in bms) + " | **Pooled OOD Δz [95% CI] (p)** | **Pooled Primary Δz (p)** |")
    md.append("|---|" + "---|" * len(bms) + "---|---|")
    for label, _, _ in hyps:
        bstr = " | ".join(f"{per_bm_o[label][bm['name']]['delta']:+.2f} (p={per_bm_o[label][bm['name']]['wilcoxon_p']:.3f})" for bm in bms)
        so, sp = comp_o[label], comp_p[label]
        md.append(f"| {label} | {bstr} | **{so['delta']:+.3f} [{so['ci95'][0]:+.2f}, {so['ci95'][1]:+.2f}] (p={so['wilcoxon_p']:.4g})** | {sp['delta']:+.3f} (p={sp['wilcoxon_p']:.4g}) |")

    md.extend(["", f"## Individual Homogeneous K=1 Families vs. K=4 Full Hetero (N = {total_tasks} Tasks)", ""])
    md.append("| Condition | Primary z | Sealed/OOD z | " + " | ".join(f"{bm['name']} OOD" for bm in bms) + " | Total USD |")
    md.append("|---|---:|---:|" + "---:|" * len(bms) + "---:|")
    for cid in solo_cids:
        st = solo_stats[cid]
        bcells = " | ".join(f"{st['per_bm_ood'][bm['name']]:+.2f}" for bm in bms)
        md.append(f"| `{cid}` | {st['prim_z']:+.3f} | {st['ood_z']:+.3f} | {bcells} | ${st['usd']:.2f} |")
    k4_usd = sum(bm["usd"]["S4_K4_DKGN"] for bm in bms)
    k4_row = next(r for r in group_rows if r["group"] == "Swarm_K4_2.0b")
    k4_bcells = " | ".join(f"{k4_row[bm['name']+'_ood']:+.2f}" for bm in bms)
    md.append(f"| **`S4_K4_DKGN`** | **{k4_row['pooled_z_primary']:+.3f}** | **{k4_row['pooled_z_ood']:+.3f}** | {k4_bcells} | ${k4_usd:.2f} |")
    md.append(
        f"\n- **K=4 vs. Best Single Family (`{best_solo_cid}`) OOD**: "
        f"Δz = {k4_vs_best_solo_ood['delta']:+.3f} [{k4_vs_best_solo_ood['ci95'][0]:+.2f}, {k4_vs_best_solo_ood['ci95'][1]:+.2f}], "
        f"p = {k4_vs_best_solo_ood['wilcoxon_p']:.4g} ({k4_vs_best_solo_ood['wins']}W-{k4_vs_best_solo_ood['losses']}L-{k4_vs_best_solo_ood['ties']}T)"
    )

    if indep_summary:
        md.extend(["", f"## Free Swarming vs. No-Board Best-of-N Control (N = {indep_summary['n_tasks']} Fast Open-Ended Tasks)", ""])
        for k in ("Swarm_K1_vs_Indep_K1_ood", "Swarm_K4_vs_Indep_K4_ood", "Swarm_K4_vs_Indep_K1_ood", "Indep_K4_vs_Indep_K1_ood"):
            s = indep_summary[k]
            md.append(f"- **{k}**: Δz = {s['delta']:+.3f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}], p = {s['wilcoxon_p']:.4g} ({s['wins']}W-{s['losses']}L-{s['ties']}T)")

    if scale_summary:
        md.extend(["", f"## Swarm-Size Scaling: N = 4 vs. N = 16 (N = {scale_summary['n_tasks']} Tasks)", ""])
        for k, v in scale_summary["means"].items():
            md.append(f"- `{k}`: Primary z = {v['prim_z']:+.3f} | Sealed/OOD z = {v['ood_z']:+.3f}")
        for k in ("N4_Hetero_vs_N16_Homo_ood", "N16_Hetero_vs_N16_Homo_ood", "N16_Hetero_vs_N4_Hetero_ood"):
            s = scale_summary[k]
            md.append(f"- **{k}**: Δz = {s['delta']:+.3f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}], p = {s['wilcoxon_p']:.4g}")

    (out_dir / "swarm_report.md").write_text("\n".join(md) + "\n")

    # Figures
    try:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=190)
        gmap = {r["group"]: r for r in group_rows}
        ks = ["Swarm_K1_0.0b", "Swarm_K2_1.0b", "Swarm_K3_1.5b", "Swarm_K4_2.0b"]
        xl = ["K=1\n(0.0b)", "K=2\n(1.0b)", "K=3\n(1.5b)", "K=4\n(2.0b)"]
        x = np.arange(4)
        axes[0].plot(x, [gmap[k]["pooled_z_primary"] for k in ks], "o-", lw=2.4, color="#2563eb", label="Free Swarm (Primary)")
        axes[0].plot(x, [gmap[k]["pooled_z_ood"] for k in ks], "s-", lw=2.4, color="#16a34a", label="Free Swarm (Sealed/OOD)")
        axes[0].axhline(0, color="#475569", lw=0.8, ls=":")
        axes[0].set_xticks(x); axes[0].set_xticklabels(xl)
        axes[0].set_ylabel(f"Pooled z-Score (N={total_tasks} Tasks)")
        axes[0].set_title("Progressive Heterogeneity in Free Swarming", fontweight="bold")
        axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

        # Panel 2: Round-by-round herding vs differentiation K*(R1->R3)
        rx = [1, 2, 3]
        for k, lbl, col in [("Swarm_K1_0.0b", "K=1 Homo Swarm", "#ef4444"), ("Swarm_K2_1.0b", "K=2 Swarm", "#f59e0b"), ("Swarm_K3_1.5b", "K=3 Swarm", "#3b82f6"), ("Swarm_K4_2.0b", "K=4 Full Hetero", "#16a34a")]:
            axes[1].plot(rx, [gmap[k]["k_r1"], gmap[k]["k_r2"], gmap[k]["k_r3"]], "o-", lw=2.2, color=col, label=lbl)
        axes[1].set_xticks(rx); axes[1].set_xticklabels(["Round 1", "Round 2", "Round 3"])
        axes[1].set_ylabel("Realized Valid Channels K*_AST,valid")
        axes[1].set_title("Emergent Herding vs. Sustained Exploration", fontweight="bold")
        axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

        # Panel 3: Emergent AST Hybridization & Cross-Family Forking
        axes[2].bar(x - 0.18, [100 * gmap[k]["ast_hybrid_rate"] for k in ks], width=0.35, color="#7c3aed", label="Emergent AST Hybrid %")
        axes[2].bar(x + 0.18, [100 * gmap[k]["ast_xfam_fork_rate"] for k in ks], width=0.35, color="#0ea5e9", label="Cross-Family Fork %")
        axes[2].set_xticks(x); axes[2].set_xticklabels(xl)
        axes[2].set_ylabel("Fraction of Round 2-3 Valid Steps (%)")
        axes[2].set_title("Emergent Self-Organization Telemetry", fontweight="bold")
        axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(out_dir / "fig_swarm_main.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 2: Per-Benchmark Breakdown + N=4->16 Swarm-Size Scaling
        n_panels = 2 if scale_summary else 1
        fig2, ax2 = plt.subplots(1, n_panels, figsize=(7.5 * n_panels, 4.8), dpi=190)
        if n_panels == 1:
            ax2 = [ax2]
        bm_names = [f"{bm['name']}\n(N={bm['n_tasks']})" for bm in bms]
        bx = np.arange(len(bms))
        w = 0.19
        cols = ["#ef4444", "#f59e0b", "#3b82f6", "#16a34a"]
        lbls = ["K=1 (0.0b)", "K=2 (1.0b)", "K=3 (1.5b)", "K=4 (2.0b)"]
        for idx_k, (gk, col, lbl) in enumerate(zip(ks, cols, lbls)):
            vals = [gmap[gk][f"{bm['name']}_ood"] for bm in bms]
            ax2[0].bar(bx + (idx_k - 1.5) * w, vals, width=w, color=col, label=lbl)
        ax2[0].axhline(0, color="#475569", lw=0.8, ls=":")
        ax2[0].set_xticks(bx); ax2[0].set_xticklabels(bm_names, fontsize=9)
        ax2[0].set_ylabel("Mean Sealed / OOD z-Score")
        ax2[0].set_title("Per-Benchmark Progressive Heterogeneity (OOD)", fontweight="bold")
        ax2[0].legend(fontsize=8, ncol=2); ax2[0].grid(axis="y", alpha=0.25)

        if scale_summary:
            sm = scale_summary["means"]
            s_keys = ["N4_Homo_K1", "N4_Hetero_K4", "N16_Homo_K1", "N16_Hetero_K4"]
            s_lbls = ["N=4\nHomo (K=1)", "N=4\nHetero (K=4)", "N=16\nHomo (K=1)", "N=16\nHetero (K=4)"]
            s_cols = ["#fca5a5", "#4ade80", "#dc2626", "#15803d"]
            sx = np.arange(4)
            ax2[1].bar(sx, [sm[k]["ood_z"] for k in s_keys], width=0.55, color=s_cols)
            ax2[1].axhline(0, color="#475569", lw=0.8, ls=":")
            ax2[1].set_xticks(sx); ax2[1].set_xticklabels(s_lbls, fontsize=9)
            ax2[1].set_ylabel(f"Mean Sealed / OOD z-Score (N={scale_summary['n_tasks']} Tasks)")
            ax2[1].set_title("Swarm-Size Scaling: Diversity vs. 4x More Copies", fontweight="bold")
            ax2[1].grid(axis="y", alpha=0.25)

        fig2.tight_layout()
        fig2.savefig(out_dir / "fig_swarm_benchmarks_and_scaling.png", bbox_inches="tight")
        plt.close(fig2)
    except Exception:
        pass
    return meta


if __name__ == "__main__":
    run_swarm_meta_analysis()
