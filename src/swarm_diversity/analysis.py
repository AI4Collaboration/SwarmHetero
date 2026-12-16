"""Paired analyses for the new study and separate historical V3 summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from swarm_diversity.archive import (
    iter_jsonl_records, load_summaries as _load_run_summaries, preload_summaries as _preload_summaries,
)
from swarm_diversity.config import (
    ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, ALPHAEVOLVE_16_TASKS, CONDITIONS_BY_ID, REPO_ROOT, SUITE_ID_MAP,
)
from swarm_diversity.plan import AXES, DECOMP_AXES

_OOD_FN = {
    "ADRS": ("task_name", lambda r: float(r.get("sealed_score", 0.0))),
    "AlphaEvolve": ("task_name", lambda r: float(r.get("sealed_score", 0.0))),
    "AlgoTune": ("task_name", lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1.0))),
    "ALE-Bench": ("problem_id", lambda r: float(r.get("priv_performance", 0.0))),
}


def _iter_runs(path: Path) -> Iterator[dict[str, Any]]:
    """Yield run summaries with code and turn traces stripped."""
    yield from _load_run_summaries(path)


def load_gz(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl_records(path))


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
        for r in _iter_runs(p):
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


def run_v3(out_dir: Path = REPO_ROOT / "runs/reports") -> dict[str, Any]:
    """V3 100-task K=1->2->3 progressive heterogeneity + N=3->6->12->18 scaling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n3_files = {"ADRS": "results/v3_adrs_n3/runs.jsonl.gz", "AlphaEvolve": "results/v3_alphaevolve_n3/runs.jsonl.gz",
                "AlgoTune": "results/v3_algotune_n3/runs.jsonl.gz", "ALE-Bench": "results/v3_alebench_n3/runs.jsonl.gz"}
    sc_files = {"ADRS": ["results/v3_adrs_n3/runs.jsonl.gz", "results/v3_adrs_scale/runs.jsonl.gz"],
                "AlphaEvolve": ["results/v3_alphaevolve_n3/runs.jsonl.gz", "results/v3_alphaevolve_scale/runs.jsonl.gz"],
                "AlgoTune": ["results/v3_algotune_n3/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz"],
                "ALE-Bench": ["results/v3_alebench_n3/runs.jsonl.gz", "results/v3_alebench_scale/runs.jsonl.gz"]}
    _preload_summaries([
        *(REPO_ROOT / p for p in n3_files.values()),
        *(REPO_ROOT / p for ps in sc_files.values() for p in ps),
        REPO_ROOT / "results/v3_openended_n18/runs.jsonl.gz",
    ])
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
        if find_spec("matplotlib") is None:
            return meta
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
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
        except Exception as exc:
            warnings.warn(f"Could not render the historical V3 figure: {exc}")
    return meta


_ISO_TOPOS = {
    "N48_R1": ("N=48×R=1", 48, 1, SUITE_ID_MAP["v3_n48_r1"]),
    "N24_R2": ("N=24×R=2", 24, 2, SUITE_ID_MAP["v3_n24_r2"]),
    "I12_R4": ("I=12×R=4", 12, 4, SUITE_ID_MAP["v3_i12_r4"]),
    "N12_R4": ("N=12×R=4", 12, 4, SUITE_ID_MAP["v3_n12"]),
    "N6_R8": ("N=6×R=8", 6, 8, SUITE_ID_MAP["v3_n6_r8"]),
    "N3_R16": ("N=3×R=16", 3, 16, SUITE_ID_MAP["v3_n3_r16"]),
    "S1_R48": ("N=1×R=48", 1, 48, SUITE_ID_MAP["v3_s1_r48"]),
}


def _apply_timing_audit(blocks: dict, audit: dict) -> None:
    """Replace only held-out timings in the local ISO comparison, never cached source records."""
    if audit.get("timing_protocol") != "fresh_v2":
        raise ValueError("Expected the fresh_v2 AlgoTune audit")
    expected = {(topo, cid, task) for topo in blocks
                for cid in _ISO_TOPOS[topo][3] for task in ALGOTUNE_SCALE12_NAMES}
    available = {(topo, cid, task) for topo, teams in blocks.items()
                 for cid, tasks in teams.items() for task in tasks}
    if expected != available:
        raise ValueError("Archived AlgoTune winners do not match the audit task and team roster")
    for row in audit["runs"]:
        topo, cid, task = row["topo"], row["condition_id"], row["task_name"]
        key = topo, cid, task
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate audit entry: {key}")
        expected.remove(key)
        record = blocks[topo][cid][task].copy()
        for split in ("test", "ood"):
            speed, valid = f"{split}_speedup", f"best_valid_{split}"
            if record[speed] != row[f"old_{speed}"] or record[valid] != row[f"old_{split}_valid"]:
                raise ValueError(f"Audit does not match the archived {split} result: {key}")
            ok, value = row[f"fresh_{split}_valid"], row[f"fresh_{speed}"]
            if not isinstance(ok, bool) or (ok and not (math.isfinite(value) and value > 0)):
                raise ValueError(f"Invalid audited {split} result: {key}")
            record[valid], record[speed] = ok, value if ok else 1.0
        blocks[topo][cid][task] = record
    if expected:
        raise ValueError(f"Incomplete AlgoTune audit: {len(expected)} missing entries")


def _iso_metrics(*, audited: bool = False) -> dict[str, Any]:
    """Use the same matched tasks and normalization for original and re-timed winners."""
    topos = _ISO_TOPOS
    tag_map = {"N48_R1": "n48r1", "N24_R2": "n24r2", "I12_R4": "i12", "N6_R8": "n6r8", "N3_R16": "n3r16", "S1_R48": "s1r48"}
    bm_prefix = {"ADRS": ("adrs", "v3_adrs_scale"), "AlphaEvolve": ("ae", "v3_alphaevolve_scale"),
                 "AlgoTune": ("at", "v3_algotune_scale"), "ALE-Bench": ("ale", "v3_alebench_scale")}
    p_topos = ["N12_R4", "N6_R8", "N3_R16"]
    # Boundary probes were not re-timed. Never mix them into an audited run.
    selected = [*p_topos, "I12_R4"] if audited else list(topos)

    def _load(bm: str, tk: str) -> dict[str, dict[str, dict[str, Any]]]:
        tkey, _ = _OOD_FN[bm]
        p = REPO_ROOT / ("results/" + (bm_prefix[bm][1] if tk == "N12_R4" else f"v3_iso_{bm_prefix[bm][0]}_{tag_map[tk]}") + "/runs.jsonl.gz")
        cids = topos[tk][3]
        by_c: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in _iter_runs(p):
            if r.get("condition_id") in cids:
                if audited and r[tkey] in by_c[r["condition_id"]]:
                    raise ValueError(f"Duplicate archived result in {p}: {r[tkey]}/{r['condition_id']}")
                by_c[r["condition_id"]][r[tkey]] = r
        if not all(by_c[c] for c in cids):
            return {}
        ts = sorted(set.intersection(*(set(by_c[c]) for c in cids)))
        return {c: {t: by_c[c][t] for t in ts} for c in cids} if ts else {}

    _preload_summaries([
        REPO_ROOT / ("results/" + (bm_prefix[bm][1] if tk == "N12_R4" else f"v3_iso_{bm_prefix[bm][0]}_{tag_map[tk]}") + "/runs.jsonl.gz")
        for bm in bm_prefix for tk in selected
    ])
    loaded = {b: {tk: _load(b, tk) for tk in selected} for b in bm_prefix}
    if audited:
        path = REPO_ROOT / "results/v3_analysis/algotune_fresh_v2_audit.json"
        _apply_timing_audit(loaded["AlgoTune"], json.loads(path.read_bytes()))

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

    p_vecs, p_nat = _pool(p_topos)
    if audited and len(p_vecs["N3_R16"]["homo"]) != 40:
        raise ValueError("The audited comparison requires all 40 matched tasks")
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
    if audited:
        # The follow-up was chosen using historical *native* scores, not the
        # normalized 40-task outcome or any new prompt/temperature observations.
        fixed, mixed = topos["N3_R16"][3][:3], topos["N3_R16"][3][3]
        selection = {}
        for bm in ("AlphaEvolve", "ALE-Bench"):
            teams = loaded[bm]["N3_R16"]
            score = _OOD_FN[bm][1]
            selection[bm] = _contrast(
                {t: score(row) for t, row in teams[mixed].items()},
                {t: fmean(score(teams[c][t]) for c in fixed) for t in teams[mixed]},
            )
        return {"algotune_timing": "fresh_v2", "primary_40t": p_rows, "primary_native": p_nat,
                "causal_2x2": causal, "selection_native_n3r16": selection}
    probes = {bm: {tk: {"native": _native(bm, tk, loaded[bm][tk], sorted(next(iter(loaded[bm][tk].values()))))}
                   for tk in ("N48_R1", "N24_R2", "S1_R48") if loaded[bm][tk]} for bm in bm_prefix}
    return {"primary_40t": p_rows, "primary_native": p_nat, "causal_2x2": causal, "boundary_probes": probes}


def run_iso(out_dir: Path = REPO_ROOT / "runs/reports") -> dict[str, Any]:
    """Reproduce the historical 48-call comparison with the original timings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _iso_metrics()
    p_rows, p_nat = meta["primary_40t"], meta["primary_native"]
    causal, probes = meta["causal_2x2"], meta["boundary_probes"]
    did_nat = causal["native"]
    (out_dir / "v3_iso_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    md = ["# SwarmHetero V3: 48-call allocation and communication contrasts", "",
          "| Topology | Tasks | Homo (0-100) | **Hetero (0-100)** | Δ [95% CI] | p |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| `{r['label']}` | {r['n_tasks']} | {r['homo_0_100']:.1f} | **{r['hetero_0_100']:.1f}** | {r['delta']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] | `{r['p']:.3g}` |" for r in p_rows]
    interaction = causal["did_interaction"]
    md += ["", f"- **Communication comparison (`n={causal['n_tasks']}`)**: "
           f"one family `{causal['comm_effect_homo']['delta']:+.1f}` vs. "
           f"three families `{causal['comm_effect_hetero']['delta']:+.1f}`; "
           f"interaction `{interaction['delta']:+.1f}` "
           f"(95% CI [{interaction['ci95'][0]:+.1f}, {interaction['ci95'][1]:+.1f}], p={interaction['p']:.3g})."]
    (out_dir / "v3_iso_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if find_spec("matplotlib") is None:
        return meta
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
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
            ax[1].set_xticks(x2); ax[1].set_xticklabels([_ISO_TOPOS[k][0] for k, _ in at_pts], fontsize=8); ax[1].set_title("B. AlgoTune R=1->16", fontweight="bold"); ax[1].legend(); ax[1].grid(alpha=0.25)
        if "AlgoTune" in did_nat:
            a = did_nat["AlgoTune"]; bx = np.array([0, 1])
            ax[2].bar(bx - 0.17, [a["I12_R4"]["homo_ood_gm"], a["I12_R4"]["hetero_ood_gm"]], width=0.34, color="#94a3b8", label="No-Board Indep")
            ax[2].bar(bx + 0.17, [a["N12_R4"]["homo_ood_gm"], a["N12_R4"]["hetero_ood_gm"]], width=0.34, color=["#ef4444", "#16a34a"], label="Free Blackboard")
            ax[2].set_xticks(bx); ax[2].set_xticklabels(["Homo K=1", "Hetero K=3"]); ax[2].set_title("C. Communication (AlgoTune-12)", fontweight="bold"); ax[2].legend(); ax[2].grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(out_dir / "fig_v3_iso_optimality.png", bbox_inches="tight"); plt.close(fig)
    except Exception as exc:
        warnings.warn(f"Could not render the historical 48-call figure: {exc}")
    return meta


def run_forensics() -> None:
    """Print OOD/Dev retention, emergent role specialization, and round-by-round K* dynamics."""
    at_sc = list(_iter_runs(REPO_ROOT / "results/v3_algotune_scale/runs.jsonl.gz"))
    print("=== AlgoTune-12 OOD/Dev Retention (N=6 vs N=12) ===")
    for cid in SUITE_ID_MAP["v3_scale"]:
        sub = [r for r in at_sc if r["condition_id"] == cid]
        if sub:
            gm = lambda k: math.exp(np.mean([math.log(max(float(r[k]), 1.0)) for r in sub]))
            d, t, o = gm("best_dev_speedup"), gm("test_speedup"), gm("ood_speedup")
            print(f"  {cid:15s}: Dev={d:6.1f}x Test={t:6.1f}x OOD={o:6.1f}x (OOD/Dev={o/d:.2f}) valid_ood={sum(bool(r['best_valid_ood']) for r in sub)}/12")
    print("\n=== Emergent Role Specialization in K=3 Swarms (AlgoTune) ===")
    at_k3 = (r for fn in ("results/v3_algotune_n3/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz")
             for r in iter_jsonl_records(REPO_ROOT / fn) if r["condition_id"] in {"V3_N3_K3_DKG", "V3_N6_K3_DKG2", "V3_N12_K3_DKG4"})
    r1, win = Counter(), Counter()
    for r in at_k3:
        win[r.get("best_model", "?")] += 1
        r1s = [s for s in r["steps"] if s["round_idx"] == 1 and s.get("dev_valid")]
        if r1s:
            r1[max(r1s, key=lambda x: x["dev_speedup"])["model_short_id"]] += 1
    n = max(sum(win.values()), 1)
    for m in ("deepseek", "kimi", "glm"):
        print(f"  {m:9s}: R1_leader={100*r1[m]/n:5.1f}% | Final_Winner={100*win[m]/n:5.1f}%")


_TaskValues = dict[str, float]


def _axis_score(tag: str, row: dict[str, Any]) -> float | None:
    if tag == "ale":
        elo = row.get("priv_performance")
        return float(elo) if elo is not None and math.isfinite(elo) else None
    if tag == "ae":
        if row.get("sealed_valid") is False:
            return 0.0
        sc = row.get("sealed_score")
        if row.get("sealed_valid") is True and sc is not None and math.isfinite(sc):
            return float(sc)
        return None
    # As in the historical ISO comparison, fall back to the 1x reference
    # for invalid *and* slower programs. An invalid answer cannot beat a valid one.
    if row.get("best_valid_ood") is False:
        return 0.0
    speed = row.get("ood_speedup")
    if row.get("best_valid_ood") is True and speed is not None and math.isfinite(speed) and speed > 0:
        return math.log(max(1.0, speed))
    return None


def _persistence(em: dict[str, Any]) -> float | None:
    rho = em.get("rho_persist")
    if rho is None:
        first, last = em.get("k_valid_r1"), em.get("k_valid_r16")
        if first is None or not math.isfinite(first) or first <= 0 or last is None:
            return None
        rho = last / first
    return float(rho) if math.isfinite(rho) else None


def _difference(a: _TaskValues, b: _TaskValues) -> _TaskValues:
    return {t: a[t] - b[t] for t in a.keys() & b.keys()}


def _contrast(a: _TaskValues, b: _TaskValues) -> dict[str, Any]:
    tasks = sorted(a.keys() & b.keys())
    if not tasks:
        return {"status": "TBD", "n": 0, "tasks": [], "delta": None}
    x, y = [a[t] for t in tasks], [b[t] for t in tasks]
    stats = paired_stats(x, y)
    if len(tasks) < 2:
        stats["ci95"] = None
    if sum(abs(u - v) > 1e-9 for u, v in zip(x, y)) < 5:
        stats["p"] = None  # paired_stats skips Wilcoxon for fewer than five nonzero pairs.
    return {"tasks": tasks, "left_mean": fmean(x), "right_mean": fmean(y), **stats}


def _axis_benchmark(root: Path, tag: str, task_key: str, tasks: list[str]) -> dict[str, Any]:
    scores: dict[str, _TaskValues] = defaultdict(dict)
    persistence: dict[str, _TaskValues] = defaultdict(dict)
    groups: dict[str, set[str]] = {}
    protocols = set()
    coverage = {}
    for source, suite in AXES.items():
        ids = set(SUITE_ID_MAP[suite])
        for cid in ids:
            groups.setdefault(CONDITIONS_BY_ID[cid].group_tag, set()).add(cid)
        path = root / f"v3_three_axis_{tag}_{source}" / "runs.jsonl.gz"
        used = excluded = invalid = 0
        for row in _load_run_summaries(path):
            cid, task = row.get("condition_id"), row.get(task_key)
            if (cid not in ids or task not in tasks or row.get("total_calls") != 48
                    or row.get("rounds") != 16 or row.get("swarm_size") != 3
                    or row.get("mode") != CONDITIONS_BY_ID[cid].mode
                    or (row.get("_has_steps") and row.get("_run_status") != "complete")):
                excluded += 1
                continue
            score = _axis_score(tag, row)
            if score is None:
                excluded += 1
                continue
            if cid in scores[task]:
                raise ValueError(f"Duplicate task/condition in {path}: {task}/{cid}")
            protocols.add(row.get("protocol"))
            if len(protocols) > 1:
                raise ValueError(f"Cannot compare mixed protocols in {root} for {tag}")
            scores[task][cid] = score
            used += 1
            invalid += row.get("best_valid_ood") is False
            if (rho := _persistence(row.get("emergent") or {})) is not None:
                persistence[task][cid] = rho
        coverage[source] = {
            "runs": used, "expected_runs": len(ids) * len(tasks), "excluded": excluded,
            "complete_tasks": sorted(t for t, cells in scores.items() if ids <= cells.keys()),
            **({"invalid_ood": invalid} if tag == "at" else {}),
        }

    def means(ids: set[str], data: dict[str, _TaskValues] = scores) -> _TaskValues:
        return {t: fmean(cells[c] for c in ids) for t, cells in data.items() if ids <= cells.keys()}

    # All model/posture and model/temperature combinations receive equal weight within a task.
    neutral = groups["v3_n3r16_k1"]
    arms = {
        "weight": (groups["v3_n3r16_k3"], neutral),
        "prompt": (groups["v3_n3r16_kw1_kp3"], groups["v3_n3r16_kw1_kp1"]),
        "decoding": (groups["v3_n3r16_tdiv"], groups["v3_n3r16_t01"] | neutral | groups["v3_n3r16_t09"]),
    }
    gains, deltas = {}, {}
    for axis, (varied, fixed) in arms.items():
        a, b = means(varied), means(fixed)
        deltas[axis] = _difference(a, b)
        gains[axis] = _contrast(a, b)
        gains[axis]["rho_persist"] = _contrast(means(varied, persistence), means(fixed, persistence))

    # Intersect *task-level* gains, never subtract two estimates from different task populations.
    dkg_prompt = _difference(means(groups["v3_n3r16_kw3_kp3"]), means(groups["v3_n3r16_kw3_kp1"]))
    independent = means(groups["v3_i3r16_k3"]), means(groups["v3_i3r16_k1"])
    # The practical substitution question is a direct score comparison.
    # Balanced improvements over each intervention's own baseline are distinct.
    varied = {axis: means(ids) for axis, (ids, _) in arms.items()}
    neutral_means = means(neutral)
    common = set.intersection(*(set(v) for v in varied.values()), set(neutral_means))
    recipes = {axis: {t: v[t] for t in common} for axis, v in varied.items()}
    combo_means = means(groups["v3_n3r16_combo"])
    # Recovery ratio Δ_a / Δ_weight on matched tasks; undefined when Δ_weight <= 0.
    recovery = {}
    for axis in ("prompt", "decoding"):
        shared = sorted(deltas["weight"].keys() & deltas[axis].keys())
        if not shared:
            recovery[axis] = {"status": "TBD", "n": 0, "ratio": None}
        else:
            dw = fmean(deltas["weight"][t] for t in shared)
            da = fmean(deltas[axis][t] for t in shared)
            recovery[axis] = {"n": len(shared), "delta_axis": da, "delta_weight": dw,
                              "ratio": (da / dw) if dw > 1e-9 else None}
    metric_lbl = {"at": "ln(max(1, ood_speedup)), invalid=1x", "ale": "private Elo", "ae": "sealed OOD score"}[tag]
    return {
        "metric": metric_lbl,
        "direct_comparisons": {
            f"family_vs_{axis}": _contrast(recipes["weight"], recipes[axis])
            for axis in ("prompt", "decoding")
        } | {
            "family_vs_combined": _contrast(varied["weight"], combo_means),
            "combined_vs_neutral": _contrast(combo_means, neutral_means),
        },
        "recovery_rate": recovery,
        "complete_focus_tasks": sorted(set.intersection(*(set(d) for d in deltas.values()))),
        "coverage": coverage, "gains": gains,
        "weight_minus_prompt": _contrast(deltas["weight"], deltas["prompt"]),
        "weight_minus_decoding": _contrast(deltas["weight"], deltas["decoding"]),
        "weight_x_prompt_did": _contrast(dkg_prompt, deltas["prompt"]),
        "independent_weight": _contrast(*independent),
        "weight_x_board_did": _contrast(deltas["weight"], _difference(*independent)),
    }


def run_three_axis(results_dir: Path = REPO_ROOT / "runs/r0") -> dict[str, Any]:
    """Paired N=3 × R=16 contrasts using only the fresh harness (never historical iso runs).

    Each gain is varied (left) minus balanced fixed (right), averaged over complete tasks.
    Positive weight-minus-alternative gaps favor cross-family diversity.
    """
    return {
        "AlphaEvolve": _axis_benchmark(results_dir, "ae", "task_name", ALPHAEVOLVE_16_TASKS),
        "ALE-Bench": _axis_benchmark(results_dir, "ale", "problem_id", ALE_SCALE8_TASKS),
        "AlgoTune": _axis_benchmark(results_dir, "at", "task_name", ALGOTUNE_SCALE12_NAMES),
    }


def _agent_dev_key(tag: str, entry: dict[str, Any]) -> tuple:
    if not entry.get("dev_valid"):
        return (0, 0, -1e18) if tag == "ale" else (0, -1e18)
    if tag == "ale":
        rank = entry.get("dev_rank")
        if isinstance(rank, (list, tuple)) and len(rank) == 3:
            return (int(rank[0]), int(rank[1]), float(rank[2]))
        return (0, 0, -1e18)
    sc = entry.get("dev_score")
    return (1, float(sc)) if sc is not None and math.isfinite(sc) else (0, -1e18)


def _agent_ood_val(tag: str, entry: dict[str, Any]) -> float | None:
    sc = entry.get("ood_score")
    if sc is None or not math.isfinite(sc):
        return None
    if tag == "ale":
        return float(sc)
    if tag == "ae":
        return float(sc) if entry.get("ood_valid") else 0.0
    if not entry.get("ood_valid") or sc <= 0:
        return 0.0
    return math.log(max(1.0, float(sc)))


def _decomp_benchmark(root: Path, tag: str, task_key: str, tasks: list[str]) -> dict[str, Any]:
    room_scores: dict[str, _TaskValues] = defaultdict(dict)
    agents_by_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    protocols = set()
    coverage = {}
    for source, suite in DECOMP_AXES.items():
        ids = set(SUITE_ID_MAP[suite])
        path = root / f"v3_three_axis_{tag}_{source}" / "runs.jsonl.gz"
        used = excluded = 0
        for row in _load_run_summaries(path):
            cid, task = row.get("condition_id"), row.get(task_key)
            if (cid not in ids or task not in tasks or row.get("total_calls") != 48
                    or row.get("rounds") != 16 or row.get("swarm_size") != 3
                    or row.get("mode") != CONDITIONS_BY_ID[cid].mode
                    or (row.get("_has_steps") and row.get("_run_status") != "complete")):
                excluded += 1
                continue
            score = _axis_score(tag, row)
            if score is None:
                excluded += 1
                continue
            if cid in room_scores[task]:
                raise ValueError(f"Duplicate task/condition in {path}: {task}/{cid}")
            protocols.add(row.get("protocol"))
            if len(protocols) > 1:
                raise ValueError(f"Cannot compare mixed protocols in {root} for {tag}")
            room_scores[task][cid] = score
            pa = row.get("per_agent_ood")
            if isinstance(pa, list) and len(pa) == 3 and all(_agent_ood_val(tag, e) is not None for e in pa):
                agents_by_task[task][cid] = pa
            used += 1
        coverage[source] = {"runs": used, "excluded": excluded}

    t0_cids = ("V3_I3R16_K1_D3", "V3_I3R16_K1_K3", "V3_I3R16_K1_G3")
    t1_cids = ("V3_N3R16_K1_D3", "V3_N3R16_K1_K3", "V3_N3R16_K1_G3")
    t2_cids = ("V3_N3R16_K3_DKG", "V3_N3R16_K3_DKG_REP1", "V3_N3R16_K3_DKG_REP2")
    fam_t0 = {"deepseek": t0_cids[0], "kimi": t0_cids[1], "glm": t0_cids[2]}
    fam_t1 = {"deepseek": t1_cids[0], "kimi": t1_cids[1], "glm": t1_cids[2]}

    c1: _TaskValues = {}
    c2: _TaskValues = {}
    c3: _TaskValues = {}
    c4: _TaskValues = {}
    p0: _TaskValues = {}
    p1: _TaskValues = {}
    p2: _TaskValues = {}
    t2_reps: dict[str, int] = {}
    t2_fam: dict[str, _TaskValues] = {f: {} for f in fam_t0}
    t1_fam: dict[str, _TaskValues] = {f: {} for f in fam_t1}
    t0_fam: dict[str, _TaskValues] = {f: {} for f in fam_t0}

    def _pool_best(entries: list[dict[str, Any]]) -> float:
        winner = max(entries, key=lambda e: _agent_dev_key(tag, e))
        val = _agent_ood_val(tag, winner)
        assert val is not None
        return val

    for task in tasks:
        rs = room_scores.get(task, {})
        ag = agents_by_task.get(task, {})
        if set(t0_cids) <= rs.keys():
            c1[task] = fmean(rs[c] for c in t0_cids)
        if set(t0_cids) <= ag.keys():
            d_a, k_a, g_a = ag[t0_cids[0]], ag[t0_cids[1]], ag[t0_cids[2]]
            c2[task] = fmean(_pool_best([x, y, z]) for x, y, z in product(d_a, k_a, g_a))
            p0[task] = _pool_best(d_a + k_a + g_a)
            for fam, cid in fam_t0.items():
                t0_fam[fam][task] = fmean(_agent_ood_val(tag, e) for e in ag[cid])  # type: ignore[arg-type]
        if set(t1_cids) <= rs.keys():
            c3[task] = fmean(rs[c] for c in t1_cids)
        for fam, cid in fam_t1.items():
            if cid in rs:
                t1_fam[fam][task] = rs[cid]
        if set(t1_cids) <= ag.keys():
            p1[task] = _pool_best([e for c in t1_cids for e in ag[c]])
        avail_t2 = [c for c in t2_cids if c in rs]
        if avail_t2:
            c4[task] = fmean(rs[c] for c in avail_t2)
            t2_reps[task] = len(avail_t2)
        avail_t2_ag = [c for c in t2_cids if c in ag]
        if avail_t2_ag:
            for fam in fam_t0:
                vals = [_agent_ood_val(tag, e) for c in avail_t2_ag for e in ag[c] if e.get("model") == fam]
                if vals:
                    t2_fam[fam][task] = fmean(vals)  # type: ignore[arg-type]
        if set(t2_cids) <= ag.keys():
            p2[task] = _pool_best([e for c in t2_cids for e in ag[c]])

    metric_lbl = {"at": "ln(max(1, ood_speedup)), invalid=1x", "ale": "private Elo", "ae": "sealed OOD score"}[tag]
    return {
        "metric": metric_lbl,
        "coverage": coverage,
        "t2_replicates_per_task": t2_reps,
        "room_48call_2x2": {
            "pure_selection_c2_minus_c1": _contrast(c2, c1),
            "intra_family_comm_c3_minus_c1": _contrast(c3, c1),
            "cross_family_comm_c4_minus_c2": _contrast(c4, c2),
            "total_swarm_gap_c4_minus_c3": _contrast(c4, c3),
            "did_interaction": _contrast(_difference(c4, c2), _difference(c3, c1)),
        },
        "pool_144call_9agent": {
            "cross_vs_intra_comm_p2_minus_p1": _contrast(p2, p1),
            "intra_comm_p1_minus_p0": _contrast(p1, p0),
            "cross_comm_p2_minus_p0": _contrast(p2, p0),
        },
        "per_family_48call_lift": {
            fam: {
                "vs_t1_room_winner": _contrast(t2_fam[fam], t1_fam[fam]),
                "vs_t0_solo_agent": _contrast(t2_fam[fam], t0_fam[fam]),
            }
            for fam in ("deepseek", "kimi", "glm")
        },
    }


def run_decomp(results_dir: Path = REPO_ROOT / "runs/r0") -> dict[str, Any]:
    """9-agent (3D+3K+3G) selection-vs-communication decomposition at 48-call and 144-call budgets."""
    return {
        "AlphaEvolve": _decomp_benchmark(results_dir, "ae", "task_name", ALPHAEVOLVE_16_TASKS),
        "ALE-Bench": _decomp_benchmark(results_dir, "ale", "problem_id", ALE_SCALE8_TASKS),
        "AlgoTune": _decomp_benchmark(results_dir, "at", "task_name", ALGOTUNE_SCALE12_NAMES),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="three_axis",
                        choices=("three_axis", "decomp", "v3", "iso", "iso_audited", "forensics", "all"))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "runs/r0",
                        help="Input root for fresh three-axis or decomp comparisons only")
    args = parser.parse_args()
    mode = args.mode
    if mode in ("v3", "all"):
        m = run_v3()
        print(f"[v3] N={m['total_tasks']} tasks | " + " | ".join(f"{r['group']}={r['score_0_100']:.1f}" for r in m["groups"]))
    if mode in ("iso", "all"):
        m = run_iso()
        print("[iso] " + " | ".join(f"{r['label']}: H={r['homo_0_100']:.1f} vs K3={r['hetero_0_100']:.1f} (p={r['p']:.3g})" for r in m["primary_40t"]))
    if mode == "iso_audited":
        print(json.dumps(_iso_metrics(audited=True), indent=2, allow_nan=False))
    if mode in ("forensics", "all"):
        run_forensics()
    if mode == "decomp":
        print(json.dumps(run_decomp(args.results_dir), indent=2, allow_nan=False))
    if mode in ("three_axis", "all"):
        ta = run_three_axis(args.results_dir)
        print(json.dumps(ta, indent=2, allow_nan=False))
