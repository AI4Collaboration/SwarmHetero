#!/usr/bin/env python3
"""Zero-API offline mechanistic analysis across all 1,695 archived V3 runs (54,240 steps)."""

from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.config import REPO_ROOT
from swarm_diversity.swarm import count_transport_errors


def _load(rel: str) -> list[dict[str, Any]]:
    p = REPO_ROOT / rel
    if not p.exists():
        return []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _w_p(diffs: list[float]) -> float | None:
    arr = np.asarray(diffs, float)
    nz = arr[np.abs(arr) > 1e-9]
    return float(wilcoxon(nz).pvalue) if len(nz) >= 5 else None


def _step_valid(bm: str, s: dict[str, Any]) -> bool:
    return bool(s.get("pub_has_ac")) if bm == "ale_bench" else bool(s.get("dev_valid"))


def _step_score(bm: str, rec: dict[str, Any], s: dict[str, Any]) -> float:
    if bm == "ale_bench":
        sc = float(s.get("pub_mean_ac_score", 0.0))
        return -sc if rec.get("score_type") == "minimize" else sc
    if bm == "algotune":
        return math.log(max(1.0, float(s.get("dev_speedup", 1.0))))
    return float(s.get("dev_score", 0.0))


def analyze_explore_converge() -> dict[str, Any]:
    """Track round-by-round diversity K*(r) and normalized cumulative dev score at N=3, R=16 (40 tasks)."""
    files = [
        ("adrs", "results/v3_iso_adrs_n3r16/runs.jsonl.gz", "task_name"),
        ("alphaevolve", "results/v3_iso_ae_n3r16/runs.jsonl.gz", "task_name"),
        ("algotune", "results/v3_iso_at_n3r16/runs.jsonl.gz", "task_name"),
        ("ale_bench", "results/v3_iso_ale_n3r16/runs.jsonl.gz", "problem_id"),
    ]
    k_traj = {1: defaultdict(list), 3: defaultdict(list)}
    score_traj = {1: defaultdict(list), 3: defaultdict(list)}
    all_fail_round = {1: [], 3: []}
    baton_passes = []
    n_tasks = 0

    for bm, rel, tkey in files:
        by_t: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in _load(rel):
            by_t[r[tkey]][r["condition_id"]] = r
        for t, conds in sorted(by_t.items()):
            if len(conds) != 4:
                continue
            n_tasks += 1
            # Diversity trajectory & all-fail rounds & baton passes
            for cid, r in conds.items():
                kf = r["k_families"]
                em = r.get("emergent") or {}
                for rnd in range(1, 17):
                    v = em.get(f"k_valid_r{rnd}")
                    if v is not None:
                        k_traj[kf][rnd].append(float(v))
                # Round-level simultaneous failure rate
                by_r = defaultdict(list)
                for s in r["steps"]:
                    by_r[int(s["round_idx"])].append(s)
                fails = sum(1 for rnd in range(1, 17) if by_r[rnd] and not any(_step_valid(bm, s) for s in by_r[rnd]))
                all_fail_round[kf].append(fails / 16.0)
                # Track how often the running champion changes model family in K=3
                if kf == 3:
                    best_val, best_fam, switches = None, None, 0
                    for rnd in range(1, 17):
                        for s in by_r[rnd]:
                            if not _step_valid(bm, s):
                                continue
                            sc = _step_score(bm, r, s)
                            if best_val is None or sc > best_val + 1e-12:
                                if best_fam is not None and s["model_short_id"] != best_fam:
                                    switches += 1
                                best_val, best_fam = sc, s["model_short_id"]
                    baton_passes.append(switches)

            # Cumulative dev score normalized 0-100 across all 4 conditions x 16 rounds per task
            cum: dict[str, list[float]] = {}
            for cid, r in conds.items():
                by_r = defaultdict(list)
                for s in r["steps"]:
                    by_r[int(s["round_idx"])].append(s)
                best_sc = None
                seq = []
                for rnd in range(1, 17):
                    for s in by_r[rnd]:
                        if _step_valid(bm, s):
                            sc = _step_score(bm, r, s)
                            best_sc = sc if best_sc is None else max(best_sc, sc)
                    seq.append(best_sc)
                cum[cid] = seq
            finite = [v for seq in cum.values() for v in seq if v is not None]
            if not finite:
                continue
            lo, hi = min(finite), max(finite)
            span = (hi - lo) if hi > lo else 1.0
            for rnd in range(1, 17):
                h_vals = [100.0 * ((cum[c][rnd - 1] if cum[c][rnd - 1] is not None else lo) - lo) / span for c in conds if "_K1_" in c]
                k_val = next(100.0 * ((cum[c][rnd - 1] if cum[c][rnd - 1] is not None else lo) - lo) / span for c in conds if "_K3_" in c)
                score_traj[1][rnd].append(float(np.mean(h_vals)))
                score_traj[3][rnd].append(float(k_val))

    return {
        "n_tasks": n_tasks,
        "rounds": {
            str(r): {
                "k_valid_homo": round(float(np.mean(k_traj[1][r])), 3),
                "k_valid_hetero": round(float(np.mean(k_traj[3][r])), 3),
                "dev_0_100_homo": round(float(np.mean(score_traj[1][r])), 2),
                "dev_0_100_hetero": round(float(np.mean(score_traj[3][r])), 2),
                "dev_delta": round(float(np.mean(score_traj[3][r]) - np.mean(score_traj[1][r])), 2),
                "dev_p": _w_p([a - b for a, b in zip(score_traj[3][r], score_traj[1][r])]),
            }
            for r in range(1, 17)
        },
        "all_fail_round_rate": {
            "homo": round(float(np.mean(all_fail_round[1])), 4),
            "hetero": round(float(np.mean(all_fail_round[3])), 4),
            "p": _w_p([h - k for h, k in zip([np.mean(all_fail_round[1][3 * i:3 * i + 3]) for i in range(n_tasks)], all_fail_round[3])]),
        },
        "k3_family_lead_changes": {
            "mean_switches": round(float(np.mean(baton_passes)), 2),
            "median_switches": float(np.median(baton_passes)),
            "pct_runs_with_switch": round(100.0 * sum(x >= 1 for x in baton_passes) / max(len(baton_passes), 1), 1),
        },
    }


def analyze_negative_control_and_specialization() -> dict[str, Any]:
    """Compare blackboard vs no-board AST similarity (excess reuse) and cross-benchmark specialization."""
    # 1. Excess cross-family reuse above no-board negative control (N=12, R=4, K=3)
    pairs = [
        ("adrs", "results/v3_iso_adrs_i12/runs.jsonl.gz", "results/v3_adrs_scale/runs.jsonl.gz", "task_name"),
        ("alphaevolve", "results/v3_iso_ae_i12/runs.jsonl.gz", "results/v3_alphaevolve_scale/runs.jsonl.gz", "task_name"),
        ("algotune", "results/v3_iso_at_i12/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz", "task_name"),
        ("ale_bench", "results/v3_iso_ale_i12/runs.jsonl.gz", "results/v3_alebench_scale/runs.jsonl.gz", "problem_id"),
    ]
    ind_fork, brd_fork, ind_champ, brd_champ = [], [], [], []
    for _, fi, fb, tk in pairs:
        di = {r[tk]: r for r in _load(fi) if r["condition_id"] == "V3_I12_K3_DKG4"}
        db = {r[tk]: r for r in _load(fb) if r["condition_id"] == "V3_N12_K3_DKG4"}
        for t in sorted(di.keys() & db.keys()):
            ind_fork.append(float(di[t]["emergent"].get("r2plus_ast_cross_family_fork_rate", 0.0)))
            brd_fork.append(float(db[t]["emergent"].get("r2plus_ast_cross_family_fork_rate", 0.0)))
            ind_champ.append(float(bool(di[t]["emergent"].get("champion_cross_family_ast"))))
            brd_champ.append(float(bool(db[t]["emergent"].get("champion_cross_family_ast"))))

    # 2. Spontaneous specialization across ALL 4 benchmarks in K=3 runs (N=3, 6, 12, N3xR16)
    bm_files = {
        "adrs": ("task_name", ["results/v3_adrs_n3/runs.jsonl.gz", "results/v3_adrs_scale/runs.jsonl.gz", "results/v3_iso_adrs_n3r16/runs.jsonl.gz"]),
        "alphaevolve": ("task_name", ["results/v3_alphaevolve_n3/runs.jsonl.gz", "results/v3_alphaevolve_scale/runs.jsonl.gz", "results/v3_iso_ae_n3r16/runs.jsonl.gz"]),
        "algotune": ("task_name", ["results/v3_algotune_n3/runs.jsonl.gz", "results/v3_algotune_scale/runs.jsonl.gz", "results/v3_iso_at_n3r16/runs.jsonl.gz"]),
        "ale_bench": ("problem_id", ["results/v3_alebench_n3/runs.jsonl.gz", "results/v3_alebench_scale/runs.jsonl.gz", "results/v3_iso_ale_n3r16/runs.jsonl.gz"]),
    }
    spec = {}
    for bm, (_, fs) in bm_files.items():
        runs = [r for fn in fs for r in _load(fn) if r["k_families"] == 3 and r["mode"] == "blackboard"]
        r1_c, fin_c = Counter(), Counter()
        for r in runs:
            if r.get("best_model"):
                fin_c[r["best_model"]] += 1
            r1s = [s for s in r["steps"] if s["round_idx"] == 1 and _step_valid(bm, s)]
            if r1s:
                top1 = max(r1s, key=lambda s: _step_score(bm, r, s))
                r1_c[top1["model_short_id"]] += 1
        n_r1, n_fin = max(sum(r1_c.values()), 1), max(sum(fin_c.values()), 1)
        spec[bm] = {
            "n_runs": len(runs),
            "r1_leader_pct": {m: round(100.0 * r1_c[m] / n_r1, 1) for m in ("deepseek", "kimi", "glm")},
            "final_winner_pct": {m: round(100.0 * fin_c[m] / n_fin, 1) for m in ("deepseek", "kimi", "glm")},
        }

    # 3. Error complementarity across solo models (100 tasks N=3, R=4): task-level pairwise correlation of 0-100 scores
    n3_files = [
        ("adrs", "results/v3_adrs_n3/runs.jsonl.gz", "task_name", lambda r: float(r.get("sealed_score", 0.0))),
        ("alphaevolve", "results/v3_alphaevolve_n3/runs.jsonl.gz", "task_name", lambda r: float(r.get("sealed_score", 0.0))),
        ("algotune", "results/v3_algotune_n3/runs.jsonl.gz", "task_name", lambda r: math.log(max(float(r.get("ood_speedup", 1.0)), 1e-6))),
        ("ale_bench", "results/v3_alebench_n3/runs.jsonl.gz", "problem_id", lambda r: float(r.get("priv_performance", 0.0))),
    ]
    solo_scores: dict[str, list[float]] = {c: [] for c in ("V3_N3_K1_DDD", "V3_N3_K1_KKK", "V3_N3_K1_GGG")}
    cond_usd: dict[str, float] = Counter()
    cond_n100: dict[str, list[float]] = defaultdict(list)
    clean_deltas: list[float] = []
    for _, rel, tk, sfn in n3_files:
        by_t: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in _load(rel):
            by_t[r[tk]][r["condition_id"]] = r
        for t, d in sorted(by_t.items()):
            if len(d) != 7:
                continue
            ov = {c: sfn(r) for c, r in d.items()}
            lo, hi = min(ov.values()), max(ov.values()); sp = (hi - lo) if hi > lo else 1.0
            n100 = {c: 100.0 * (v - lo) / sp for c, v in ov.items()}
            for c, r in d.items():
                cond_usd[c] += float(r.get("total_usd", 0.0))
                cond_n100[c].append(n100[c])
            for c in solo_scores:
                solo_scores[c].append(n100[c])
            # Clean-run sensitivity (max transport error rate < 25% across all 7 cells)
            if all(count_transport_errors(r) < len(r["steps"]) / 4 for r in d.values()):
                clean_deltas.append(n100["V3_N3_K3_DKG"] - statistics.mean(n100[c] for c in solo_scores))

    corrs = {}
    for a, b in [("V3_N3_K1_DDD", "V3_N3_K1_KKK"), ("V3_N3_K1_DDD", "V3_N3_K1_GGG"), ("V3_N3_K1_KKK", "V3_N3_K1_GGG")]:
        corrs[f"{a[-3:]}_{b[-3:]}"] = round(float(np.corrcoef(solo_scores[a], solo_scores[b])[0, 1]), 3)

    cost_frontier = {
        c: {"score_0_100": round(float(np.mean(cond_n100[c])), 2), "total_usd_100t": round(cond_usd[c], 2)}
        for c in sorted(cond_n100, key=lambda x: np.mean(cond_n100[x]), reverse=True)
    }

    return {
        "negative_control_n12": {
            "n_paired_tasks": len(ind_fork),
            "no_board_xfam_fork_pct": round(100.0 * float(np.mean(ind_fork)), 1),
            "blackboard_xfam_fork_pct": round(100.0 * float(np.mean(brd_fork)), 1),
            "excess_xfam_fork_pp": round(100.0 * float(np.mean(brd_fork) - np.mean(ind_fork)), 1),
            "fork_p": _w_p([b - i for b, i in zip(brd_fork, ind_fork)]),
            "no_board_champ_xfam_pct": round(100.0 * float(np.mean(ind_champ)), 1),
            "blackboard_champ_xfam_pct": round(100.0 * float(np.mean(brd_champ)), 1),
        },
        "specialization_by_benchmark": spec,
        "solo_task_score_correlations_100t": corrs,
        "clean_run_sensitivity_100t": {
            "n_clean_tasks": len(clean_deltas),
            "k3_minus_k1_delta": round(float(np.mean(clean_deltas)), 2),
            "p": _w_p(clean_deltas),
        },
        "cost_frontier_100t": cost_frontier,
    }


def main() -> None:
    out = {
        "explore_converge_n3r16": analyze_explore_converge(),
        **analyze_negative_control_and_specialization(),
    }
    p = REPO_ROOT / "results/v3_analysis/mechanisms_v3.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
