"""Unified statistical meta-analysis for SwarmHetero: V3 100T ladder, N=3->18 scaling, Iso-Budget B=48, Causal 2x2, Forensics, & V2 archive."""

from __future__ import annotations

import csv
import gzip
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
from scipy.stats import wilcoxon

from swarm_diversity.config import REPO_ROOT, SUITE_ID_MAP

_OOD_FN = {
    "ADRS": ("task_name", lambda r: float(r.get("sealed_score", 0.0))),
    "AlphaEvolve": ("task_name", lambda r: float(r.get("sealed_score", 0.0))),
    "AlgoTune": ("task_name", lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1.0))),
    "ALE-Bench": ("problem_id", lambda r: float(r.get("priv_performance", 0.0))),
}


def load_gz(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def paired_stats(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 202603) -> dict[str, Any]:
    if not a or len(a) != len(b):
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "p": 1.0, "wins": 0, "losses": 0, "ties": 0}
    d = np.asarray(a, float) - np.asarray(b, float)
    boots = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    w, l = int(np.sum(d > 1e-6)), int(np.sum(d < -1e-6))
    nz = d[np.abs(d) > 1e-9]
    return {
        "n": len(d), "delta": float(np.mean(d)),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "p": float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0,
        "wins": w, "losses": l, "ties": len(d) - w - l,
    }


def _extract(name: str, files: list[Path], tkey: str, ood_fn: Any, cids: list[str]) -> dict[str, Any]:
    by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for p in files:
        for r in load_gz(p):
            if r.get("condition_id") in cids:
                by_c[r["condition_id"]][r[tkey]] = r
    tasks = sorted(set.intersection(*(set(by_c[c]) for c in cids))) if all(by_c[c] for c in cids) else []
    if not tasks:
        return {"name": name, "n_tasks": 0, "tasks": []}
    n100, z, rnk = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    em_agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in tasks:
        ov = {c: float(ood_fn(by_c[c][t])) for c in cids}
        mu, sd = float(np.mean(list(ov.values()))), max(float(np.std(list(ov.values()))), 1e-6)
        lo, hi = min(ov.values()), max(ov.values())
        span = (hi - lo) if hi > lo else 1.0
        sv = sorted(ov.values(), reverse=True)
        for c in cids:
            n100[c][t] = 100.0 * (ov[c] - lo) / span
            z[c][t] = (ov[c] - mu) / sd
            rnk[c][t] = 1.0 + float(np.mean([i for i, v in enumerate(sv) if abs(v - ov[c]) < 1e-9]))
            em = by_c[c][t].get("emergent", {})
            for k in ("k_star_ast_valid", "k_valid_r1", "k_valid_r2", "k_valid_r3", "k_valid_r4", "r2plus_ast_fork_peer_rate", "r2plus_ast_cross_family_fork_rate", "r2plus_ast_hybrid_rate"):
                em_agg[c][k].append(float(em.get(k, 0.0)))
            em_agg[c]["champ_xfam"].append(float(bool(em.get("champion_cross_family_ast"))))
    return {"name": name, "n_tasks": len(tasks), "tasks": tasks, "n100": n100, "z": z, "rnk": rnk,
            "em": {c: {k: float(np.mean(vs)) for k, vs in d.items()} for c, d in em_agg.items()}, "by_c": by_c}


def run_v3(out_dir: Path = REPO_ROOT / "results/v3_analysis") -> dict[str, Any]:
    """V3 100-task K=1->2->3 progressive heterogeneity + N=3->6->12->18 scaling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n3_files = {"ADRS": "results/v3_adrs_n3/runs.jsonl.gz", "AlphaEvolve": "results/v3_alphaevolve_n3/runs.jsonl.gz",
                "AlgoTune": "results/v3_algotune_n3/runs.jsonl.gz", "ALE-Bench": "results/v3_alebench_n3/runs.jsonl.gz"}
    n3_ood = {**_OOD_FN, "AlgoTune": ("task_name", lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6)))}
    bms = [b for b in (_extract(n, [REPO_ROOT / p], *n3_ood[n], SUITE_ID_MAP["v3_n3"]) for n, p in n3_files.items()) if b["n_tasks"]]
    tot = sum(b["n_tasks"] for b in bms)
    grps = {"K=1_Homo_0.00b": ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG"],
            "K=2_2Fam_0.92b": ["V3_N3_K2_DDK", "V3_N3_K2_KKG", "V3_N3_K2_GGD"], "K=3_Full_1.58b": ["V3_N3_K3_DKG"]}
    gvec = lambda bm, g, m: [float(np.mean([bm[m][c][t] for c in (grps[g] if g in grps else [g])])) for t in bm["tasks"]]
    rows = [{
        "group": gn, "score_0_100": float(np.mean([v for b in bms for v in gvec(b, gn, "n100")])),
        "mean_rank": float(np.mean([v for b in bms for v in gvec(b, gn, "rnk")])),
        "ood_z": float(np.mean([v for b in bms for v in gvec(b, gn, "z")])),
        **{f"{b['name']}_0_100": float(np.mean(gvec(b, gn, "n100"))) for b in bms},
        "k_valid": float(np.mean([b["em"][c]["k_star_ast_valid"] for b in bms for c in cs])),
        "xfam_fork_pct": 100.0 * float(np.mean([b["em"][c]["r2plus_ast_cross_family_fork_rate"] for b in bms for c in cs])),
        "champ_xfam_pct": 100.0 * float(np.mean([b["em"][c]["champ_xfam"] for b in bms for c in cs])),
    } for gn, cs in grps.items()]

    hyps = [("K=2 vs K=1", "K=2_2Fam_0.92b", "K=1_Homo_0.00b"), ("K=3 vs K=1", "K=3_Full_1.58b", "K=1_Homo_0.00b"),
            ("K=3 vs K=2", "K=3_Full_1.58b", "K=2_2Fam_0.92b"), ("K=3 vs 3xDeepSeek", "V3_N3_K3_DKG", "V3_N3_K1_DDD"),
            ("K=3 vs 3xKimi", "V3_N3_K3_DKG", "V3_N3_K1_KKK"), ("K=3 vs 3xGLM", "V3_N3_K3_DKG", "V3_N3_K1_GGG")]
    tests = {lbl: paired_stats([v for b in bms for v in gvec(b, a, "n100")], [v for b in bms for v in gvec(b, b2, "n100")]) for lbl, a, b2 in hyps}

    sc_cids = ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG", "V3_N3_K3_DKG"] + SUITE_ID_MAP["v3_scale"]
    sc_files = {"ADRS": ["results/v3_adrs_n3/runs.jsonl.gz", "results/v3_adrs_scale/runs.jsonl.gz"],
                "AlphaEvolve": ["results/v3_alphaevolve_n3/runs.jsonl.gz", "results/v3_alphaevolve_scale/runs.jsonl.gz"],
                "AlgoTune": ["results/v3_algotune_n3/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz"],
                "ALE-Bench": ["results/v3_alebench_n3/runs.jsonl.gz", "results/v3_alebench_scale/runs.jsonl.gz"]}
    sbms = [b for b in (_extract(n, [REPO_ROOT / p for p in ps], *n3_ood[n], sc_cids) for n, ps in sc_files.items()) if b["n_tasks"]]
    sg = {"N3_Homo": ["V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG"], "N3_Hetero": ["V3_N3_K3_DKG"],
          "N6_Homo": ["V3_N6_K1_D6", "V3_N6_K1_K6", "V3_N6_K1_G6"], "N6_Hetero": ["V3_N6_K3_DKG2"],
          "N12_Homo": ["V3_N12_K1_D12", "V3_N12_K1_K12", "V3_N12_K1_G12"], "N12_Hetero": ["V3_N12_K3_DKG4"]}
    sv = lambda k: [float(np.mean([b["n100"][c][t] for c in sg[k]])) for b in sbms for t in b["tasks"]]
    scale_out = {"n_tasks": sum(b["n_tasks"] for b in sbms), "means": {k: {"score_0_100": float(np.mean(sv(k)))} for k in sg},
                 "tests_0_100": {"N12_Het_vs_N12_Hom": paired_stats(sv("N12_Hetero"), sv("N12_Homo")), "N6_Het_vs_N6_Hom": paired_stats(sv("N6_Hetero"), sv("N6_Homo"))}} if sbms else None

    c18 = sc_cids + SUITE_ID_MAP["v3_n18"]
    ubms = [b for b in (_extract(n, [REPO_ROOT / p for p in sc_files[n] + ["results/v3_openended_n18/runs.jsonl.gz"]], *_OOD_FN[n], c18) for n in ("ADRS", "AlphaEvolve")) if b["n_tasks"]]
    ug = {**sg, "N18_Homo": ["V3_N18_K1_D18", "V3_N18_K1_K18", "V3_N18_K1_G18"], "N18_Hetero": ["V3_N18_K3_DKG6"]}
    uv = lambda k: [float(np.mean([b["n100"][c][t] for c in ug[k]])) for b in ubms for t in b["tasks"]]
    ultra_out = {"n_tasks": sum(b["n_tasks"] for b in ubms), "means": {k: {"score_0_100": float(np.mean(uv(k)))} for k in ug}} if ubms else None

    meta = {"total_tasks": tot, "groups": rows, "tests_0_100": tests, "scaling_3_6_12": scale_out, "ultra_3_6_12_18": ultra_out}
    (out_dir / "v3_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if rows:
        with open(out_dir / "v3_ladder.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        md = [f"# SwarmHetero V3: Full-Harness Equal-Strength OSS Swarming (N={tot} Tasks)", "",
              "| Group | 0-100 Score | Mean Rank | K*_valid | Cross-Fam Fork | Champ Cross-Fam |", "|---|---:|---:|---:|---:|---:|"]
        md += [f"| `{r['group']}` | **{r['score_0_100']:.1f}** | {r['mean_rank']:.2f} | {r['k_valid']:.2f} | {r['xfam_fork_pct']:.1f}% | {r['champ_xfam_pct']:.1f}% |" for r in rows]
        md += ["", "## Paired Tests (0-100 Score)", ""] + [f"- **{k}**: Δ={s['delta']:+.2f} [{s['ci95'][0]:+.1f}, {s['ci95'][1]:+.1f}] ({s['wins']}W-{s['losses']}L, p={s['p']:.4g})" for k, s in tests.items()]
        (out_dir / "v3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        try:
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), dpi=190)
            ax[0].bar(range(len(rows)), [r["score_0_100"] for r in rows], width=0.52, color=["#ef4444", "#f59e0b", "#16a34a"])
            ax[0].set_xticks(range(len(rows))); ax[0].set_xticklabels(["K=1 Homo\n(0.00b)", "K=2 2-Fam\n(0.92b)", "K=3 Full DKG\n(1.58b)"])
            ax[0].set_ylabel(f"Mean 0-100 OOD Score (N={tot})"); ax[0].set_title("Progressive Heterogeneity (D/K/G)", fontweight="bold"); ax[0].grid(axis="y", alpha=0.25)
            if scale_out:
                ns = [3, 6, 12]
                ax[1].plot(ns, [scale_out["means"][f"N{n}_Homo"]["score_0_100"] for n in ns], "o--", lw=2.3, color="#ef4444", label="Homogeneous (K=1)")
                ax[1].plot(ns, [scale_out["means"][f"N{n}_Hetero"]["score_0_100"] for n in ns], "s-", lw=2.5, color="#16a34a", label="Heterogeneous (K=3)")
                ax[1].set_xticks(ns); ax[1].set_xlabel("Swarm Size N"); ax[1].set_ylabel("Mean 0-100 OOD Score"); ax[1].set_title("Swarm-Size Scaling Law", fontweight="bold"); ax[1].legend(); ax[1].grid(alpha=0.25)
            fig.tight_layout(); fig.savefig(out_dir / "fig_v3_main.png", bbox_inches="tight"); plt.close(fig)
        except Exception:
            pass
    return meta


def run_iso(out_dir: Path = REPO_ROOT / "results/v3_analysis") -> dict[str, Any]:
    """Iso-Budget B=48 (N x R = 48) optimality curve, Causal 2x2 DiD, and Wave 2 boundary probes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    topos = {
        "N48_R1": ("N=48×R=1", 48, 1, SUITE_ID_MAP["v3_n48_r1"]), "N24_R2": ("N=24×R=2", 24, 2, SUITE_ID_MAP["v3_n24_r2"]),
        "I12_R4": ("I=12×R=4", 12, 4, SUITE_ID_MAP["v3_i12_r4"]), "N12_R4": ("N=12×R=4", 12, 4, SUITE_ID_MAP["v3_n12"]),
        "N6_R8": ("N=6×R=8", 6, 8, SUITE_ID_MAP["v3_n6_r8"]), "N3_R16": ("N=3×R=16", 3, 16, SUITE_ID_MAP["v3_n3_r16"]),
        "S1_R48": ("N=1×R=48", 1, 48, SUITE_ID_MAP["v3_s1_r48"]),
    }
    tag_map = {"N48_R1": "n48r1", "N24_R2": "n24r2", "I12_R4": "i12", "N6_R8": "n6r8", "N3_R16": "n3r16", "S1_R48": "s1r48"}
    bm_prefix = {"ADRS": ("adrs", "v3_adrs_scale"), "AlphaEvolve": ("ae", "v3_alphaevolve_scale"),
                 "AlgoTune": ("at", "v3_algotune_scale"), "ALE-Bench": ("ale", "v3_alebench_scale")}

    def _load(bm: str, tk: str) -> dict[str, dict[str, dict[str, Any]]]:
        tkey, _ = _OOD_FN[bm]
        p = REPO_ROOT / ("results/" + (bm_prefix[bm][1] if tk == "N12_R4" else f"v3_iso_{bm_prefix[bm][0]}_{tag_map[tk]}") + "/runs.jsonl.gz")
        cids = topos[tk][3]
        by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in load_gz(p):
            if r.get("condition_id") in cids:
                by_c[r["condition_id"]][r[tkey]] = r
        if not all(by_c[c] for c in cids):
            return {}
        ts = sorted(set.intersection(*(set(by_c[c]) for c in cids)))
        return {c: {t: by_c[c][t] for t in ts} for c in cids} if ts else {}

    loaded = {b: {tk: _load(b, tk) for tk in topos} for b in bm_prefix}

    def _native(bm: str, tk: str, by_c: dict[str, dict[str, dict[str, Any]]], ts: list[str]) -> dict[str, float]:
        hc, kc = topos[tk][3][:3], topos[tk][3][3]
        hr, kr = [by_c[c][t] for c in hc for t in ts], [by_c[kc][t] for t in ts]
        if bm == "AlgoTune":
            gm = lambda rs, k: float(math.exp(np.mean([math.log(max(float(r.get(k, 1.0)), 1.0)) for r in rs])))
            return {"n_tasks": len(ts), "homo_test_gm": gm(hr, "test_speedup"), "hetero_test_gm": gm(kr, "test_speedup"),
                    "homo_ood_gm": gm(hr, "ood_speedup"), "hetero_ood_gm": gm(kr, "ood_speedup")}
        if bm == "ALE-Bench":
            return {"n_tasks": len(ts), "homo_elo": float(np.mean([r.get("priv_performance", 0.0) for r in hr])),
                    "hetero_elo": float(np.mean([r.get("priv_performance", 0.0) for r in kr]))}
        return {"n_tasks": len(ts), "homo_sealed": float(np.mean([r.get("sealed_score", 0.0) for r in hr])),
                "hetero_sealed": float(np.mean([r.get("sealed_score", 0.0) for r in kr]))}

    def _pool(tks: list[str]) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, dict[str, float]]]]:
        vecs: dict[str, dict[str, list[float]]] = {tk: {"homo": [], "hetero": []} for tk in tks}
        nat: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        for bm in bm_prefix:
            if not all(loaded[bm][tk] for tk in tks):
                continue
            ts = sorted(set.intersection(*(set(next(iter(loaded[bm][tk].values()))) for tk in tks)))
            sfn = _OOD_FN[bm][1]
            for t in ts:
                vs = [sfn(loaded[bm][tk][c][t]) for tk in tks for c in topos[tk][3]]
                lo, hi = min(vs), max(vs); sp = (hi - lo) if hi > lo else 1.0
                for tk in tks:
                    hc, kc = topos[tk][3][:3], topos[tk][3][3]
                    vecs[tk]["homo"].append(float(np.mean([100.0 * (sfn(loaded[bm][tk][c][t]) - lo) / sp for c in hc])))
                    vecs[tk]["hetero"].append(100.0 * (sfn(loaded[bm][tk][kc][t]) - lo) / sp)
            for tk in tks:
                nat[bm][tk] = _native(bm, tk, loaded[bm][tk], ts)
        return vecs, dict(nat)

    p_topos = ["N12_R4", "N6_R8", "N3_R16"]
    p_vecs, p_nat = _pool(p_topos)
    p_rows = [{
        "key": tk, "label": topos[tk][0], "N": topos[tk][1], "R": topos[tk][2], "n_tasks": len(p_vecs[tk]["homo"]),
        "homo_0_100": float(np.mean(p_vecs[tk]["homo"])), "hetero_0_100": float(np.mean(p_vecs[tk]["hetero"])),
        **paired_stats(p_vecs[tk]["hetero"], p_vecs[tk]["homo"], seed=202604),
    } for tk in p_topos]

    did_vecs, did_nat = _pool(["I12_R4", "N12_R4"])
    hi, hs, ki, ks = did_vecs["I12_R4"]["homo"], did_vecs["N12_R4"]["homo"], did_vecs["I12_R4"]["hetero"], did_vecs["N12_R4"]["hetero"]
    causal = {
        "n_tasks": len(hi), "homo_indep": float(np.mean(hi)) if hi else 0.0, "homo_swarm": float(np.mean(hs)) if hs else 0.0,
        "hetero_indep": float(np.mean(ki)) if ki else 0.0, "hetero_swarm": float(np.mean(ks)) if ks else 0.0,
        "comm_effect_homo": paired_stats(hs, hi, seed=202604), "comm_effect_hetero": paired_stats(ks, ki, seed=202604),
        "did_interaction": paired_stats([a - b for a, b in zip(ks, ki)], [a - b for a, b in zip(hs, hi)], seed=202604),
        "native": did_nat,
    }
    probes = {bm: {tk: {"native": _native(bm, tk, loaded[bm][tk], sorted(next(iter(loaded[bm][tk].values()))))}
                   for tk in ("N48_R1", "N24_R2", "S1_R48") if loaded[bm][tk]} for bm in bm_prefix}

    meta = {"primary_40t": p_rows, "primary_native": p_nat, "causal_2x2": causal, "boundary_probes": probes}
    (out_dir / "v3_iso_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    md = ["# SwarmHetero V3 Iso-Budget B=48 & Causal 2×2 Report", "",
          "| Topology | Tasks | Homo (0-100) | **Hetero (0-100)** | Δ [95% CI] | p |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| `{r['label']}` | {r['n_tasks']} | {r['homo_0_100']:.1f} | **{r['hetero_0_100']:.1f}** | {r['delta']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] | `{r['p']:.3g}` |" for r in p_rows]
    md += ["", f"- **Causal 2×2 (`n={causal['n_tasks']}`)**: Homo comm `{causal['comm_effect_homo']['delta']:+.1f}` (p=`{causal['comm_effect_homo']['p']:.3g}`) vs Hetero comm **`{causal['comm_effect_hetero']['delta']:+.1f}`** (p=`{causal['comm_effect_hetero']['p']:.3g}`), DiD **`{causal['did_interaction']['delta']:+.1f}`**"]
    (out_dir / "v3_iso_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    try:
        fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=190)
        xs = np.arange(len(p_rows))
        ax[0].plot(xs, [r["homo_0_100"] for r in p_rows], "o--", lw=2.4, color="#ef4444", label="Homo K=1")
        ax[0].plot(xs, [r["hetero_0_100"] for r in p_rows], "s-", lw=2.8, color="#16a34a", label="Hetero K=3")
        ax[0].set_xticks(xs); ax[0].set_xticklabels([r["label"] for r in p_rows]); ax[0].set_title("A. Iso-Budget B=48 (40T)", fontweight="bold"); ax[0].legend(); ax[0].grid(alpha=0.25)
        at_pts = [(tk, (probes["AlgoTune"].get(tk) or {}).get("native") or p_nat.get("AlgoTune", {}).get(tk)) for tk in ("N48_R1", "N24_R2", "N12_R4", "N6_R8", "N3_R16")]
        at_pts = [(k, v) for k, v in at_pts if v]
        if at_pts:
            x2 = np.arange(len(at_pts))
            ax[1].plot(x2, [v["homo_ood_gm"] for _, v in at_pts], "o--", lw=2.3, color="#ef4444", label="Homo OOD")
            ax[1].plot(x2, [v["hetero_ood_gm"] for _, v in at_pts], "s-", lw=2.7, color="#16a34a", label="Hetero OOD")
            ax[1].set_xticks(x2); ax[1].set_xticklabels([topos[k][0] for k, _ in at_pts], fontsize=8); ax[1].set_title("B. AlgoTune R=1->16", fontweight="bold"); ax[1].legend(); ax[1].grid(alpha=0.25)
        if "AlgoTune" in did_nat:
            a = did_nat["AlgoTune"]; bx = np.array([0, 1])
            ax[2].bar(bx - 0.17, [a["I12_R4"]["homo_ood_gm"], a["I12_R4"]["hetero_ood_gm"]], width=0.34, color="#94a3b8", label="No-Board Indep")
            ax[2].bar(bx + 0.17, [a["N12_R4"]["homo_ood_gm"], a["N12_R4"]["hetero_ood_gm"]], width=0.34, color=["#ef4444", "#16a34a"], label="Free Blackboard")
            ax[2].set_xticks(bx); ax[2].set_xticklabels(["Homo K=1", "Hetero K=3"]); ax[2].set_title("C. Causal 2×2 (AlgoTune-12)", fontweight="bold"); ax[2].legend(); ax[2].grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(out_dir / "fig_v3_iso_optimality.png", bbox_inches="tight"); plt.close(fig)
    except Exception:
        pass
    return meta


def run_forensics() -> None:
    """Print OOD/Dev retention, emergent role specialization, and round-by-round K* dynamics."""
    at_sc = load_gz(REPO_ROOT / "results/v3_algotune_scale/runs.jsonl.gz")
    print("=== AlgoTune-12 OOD/Dev Retention (N=6 vs N=12) ===")
    for cid in SUITE_ID_MAP["v3_scale"]:
        sub = [r for r in at_sc if r["condition_id"] == cid]
        if sub:
            gm = lambda k: math.exp(np.mean([math.log(max(float(r[k]), 1.0)) for r in sub]))
            d, t, o = gm("best_dev_speedup"), gm("test_speedup"), gm("ood_speedup")
            print(f"  {cid:15s}: Dev={d:6.1f}x Test={t:6.1f}x OOD={o:6.1f}x (OOD/Dev={o/d:.2f}) valid_ood={sum(bool(r['best_valid_ood']) for r in sub)}/12")
    print("\n=== Emergent Role Specialization in K=3 Swarms (AlgoTune) ===")
    at_k3 = [r for fn in ("results/v3_algotune_n3/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz") for r in load_gz(REPO_ROOT / fn) if r["condition_id"] in {"V3_N3_K3_DKG", "V3_N6_K3_DKG2", "V3_N12_K3_DKG4"}]
    r1, win = Counter(), Counter()
    for r in at_k3:
        win[r.get("best_model", "?")] += 1
        r1s = [s for s in r["steps"] if s["round_idx"] == 1 and s.get("dev_valid")]
        if r1s:
            r1[max(r1s, key=lambda x: x["dev_speedup"])["model_short_id"]] += 1
    for m in ("deepseek", "kimi", "glm"):
        print(f"  {m:9s}: R1_leader={100*r1[m]/max(len(at_k3),1):5.1f}% | Final_Winner={100*win[m]/max(len(at_k3),1):5.1f}%")


def run_three_axis() -> dict[str, Any]:
    """Analyze completed N=3xR=16 three-axis controls (decoding + marginally balanced 2x2 weight x P1 prompt)."""
    out: dict[str, Any] = {}
    for label, files, groups in [
        ("decoding_at", ["results/v3_iso_at_n3r16/runs.jsonl.gz", "results/v3_three_axis_at_decode/runs.jsonl.gz"], {
            "T_0.1": ["V3_N3R16_K1_D3_T01", "V3_N3R16_K1_K3_T01", "V3_N3R16_K1_G3_T01"],
            "T_0.4": ["V3_N3R16_K1_D3", "V3_N3R16_K1_K3", "V3_N3R16_K1_G3"],
            "T_0.9": ["V3_N3R16_K1_D3_T09", "V3_N3R16_K1_K3_T09", "V3_N3R16_K1_G3_T09"],
            "T_DIV": ["V3_N3R16_K1_D3_TDIV", "V3_N3R16_K1_K3_TDIV", "V3_N3R16_K1_G3_TDIV"],
            "W_K3": ["V3_N3R16_K3_DKG"],
        }),
        ("prompt_p1_at", ["results/v3_three_axis_at_prompt_p1/runs.jsonl.gz"], {
            "Kw1_Kp1": ["V3_N3R16_K1_D3_P1_EXP", "V3_N3R16_K1_K3_P1_OPT", "V3_N3R16_K1_G3_P1_AUD"],
            "Kw1_Kp3": ["V3_N3R16_K1_D3_P1_HET", "V3_N3R16_K1_K3_P1_HET", "V3_N3R16_K1_G3_P1_HET"],
            "Kw3_Kp1": ["V3_N3R16_K3_DKG_P1_EXP", "V3_N3R16_K3_DKG_P1_OPT", "V3_N3R16_K3_DKG_P1_AUD"],
            "Kw3_Kp3": ["V3_N3R16_K3_DKG_P1_HET"],
        }),
    ]:
        recs = [r for rel in files for r in load_gz(REPO_ROOT / rel)]
        by_c = defaultdict(list)
        for r in recs:
            by_c[r.get("condition_id")].append(r)
        summary = {}
        for g, cids in groups.items():
            sub = [r for c in cids for r in by_c[c]]
            if not sub:
                continue
            d_gm = math.exp(np.mean([math.log(max(float(r.get("best_dev_speedup", 1.0)), 1.0)) for r in sub]))
            o_gm = math.exp(np.mean([math.log(max(float(r.get("ood_speedup", 1.0)), 1.0)) for r in sub]))
            rhos = [float(r["emergent"].get("rho_persist", 0.0)) for r in sub if "emergent" in r]
            summary[g] = {"n": len(sub), "ood_gm": round(o_gm, 2), "ood_dev_ret": round(o_gm / max(d_gm, 1e-6), 2), "rho_persist": round(float(np.mean(rhos)) if rhos else 0.0, 3)}
        out[label] = summary
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("v3", "all"):
        m = run_v3()
        print(f"[v3] N={m['total_tasks']} tasks | " + " | ".join(f"{r['group']}={r['score_0_100']:.1f}" for r in m["groups"]))
    if mode in ("iso", "all"):
        m = run_iso()
        print("[iso] " + " | ".join(f"{r['label']}: H={r['homo_0_100']:.1f} vs K3={r['hetero_0_100']:.1f} (p={r['p']:.3g})" for r in m["primary_40t"]))
    if mode in ("forensics", "all"):
        run_forensics()
    if mode in ("three_axis", "all"):
        ta = run_three_axis()
        print("[three_axis]", json.dumps(ta))
