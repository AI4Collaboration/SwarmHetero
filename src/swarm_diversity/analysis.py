"""Paired analyses for the three-axis substitution and 9-agent decomposition studies."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from swarm_diversity.archive import load_summaries as _load_run_summaries
from swarm_diversity.config import (
    ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, ALPHAEVOLVE_16_TASKS, CONDITIONS_BY_ID, REPO_ROOT, SUITE_ID_MAP,
)
from swarm_diversity.plan import AXES, DECOMP_AXES

_TaskValues = dict[str, float]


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
        stats["p"] = None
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

    dkg_prompt = _difference(means(groups["v3_n3r16_kw3_kp3"]), means(groups["v3_n3r16_kw3_kp1"]))
    independent = means(groups["v3_i3r16_k3"]), means(groups["v3_i3r16_k1"])
    varied = {axis: means(ids) for axis, (ids, _) in arms.items()}
    neutral_means = means(neutral)
    common = set.intersection(*(set(v) for v in varied.values()), set(neutral_means))
    recipes = {axis: {t: v[t] for t in common} for axis, v in varied.items()}
    combo_means = means(groups["v3_n3r16_combo"])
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
    """Paired N=3 x R=16 contrasts comparing family, prompt, and temperature diversity."""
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

    c1, c2, c3, c4, p0, p1, p2 = {}, {}, {}, {}, {}, {}, {}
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
    parser.add_argument("mode", nargs="?", default="decomp", choices=("decomp", "three_axis"))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "runs/r0")
    args = parser.parse_args()
    out = run_decomp(args.results_dir) if args.mode == "decomp" else run_three_axis(args.results_dir)
    print(json.dumps(out, indent=2, allow_nan=False))
