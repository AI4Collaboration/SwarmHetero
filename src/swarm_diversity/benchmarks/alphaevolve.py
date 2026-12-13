"""AlphaEvolve Maths benchmark (16 unsolved mathematical construction verifiers) & SwarmAdapter."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any

from swarm_diversity.fork_eval import DiskEvalCache, ForkWorkerPool
from swarm_diversity.swarm import (
    OpenEndedAdapter,
    candidate_env,
    run_subprocess_pgrp,
)

_AE_POOL = ForkWorkerPool(max_total_servers=16)
_AE_CACHE = DiskEvalCache("alphaevolve")

ALPHAEVOLVE_16_TASKS: list[str] = [
    "ae_circle_packing_square", "ae_circle_packing_rectangle", "ae_heilbronn_triangle", "ae_heilbronn_convex",
    "ae_erdos_minimum_overlap", "ae_first_autocorr", "ae_second_autocorr", "ae_third_autocorr",
    "ae_hexagon_packing", "ae_max_min_ratio_2d", "ae_max_min_ratio_3d", "ae_sums_and_differences",
    "ae_uncertainty_hermite", "ae_kissing_9d", "ae_cap_set_f3_6", "ae_extremal_girth5",
]

_AE_SYSTEM = (
    "You are an autonomous mathematician and scientific computing researcher solving an open-ended AlphaEvolve mathematical construction problem. "
    "Your `def construct(...)` function runs with up to ~5s wall-clock budget (use `time.perf_counter()` guards so you never timeout), "
    "must strictly satisfy every mathematical constraint, and must generalize cleanly to larger dimensions `n` (never hardcode coordinates for a single `n`)."
)


@dataclass(frozen=True)
class AETaskSpec:
    name: str
    domain: str
    dev_n: int
    ood_n: int
    prompt_spec: str


AE_SPECS: dict[str, AETaskSpec] = {
    s.name: s for s in [
        AETaskSpec("ae_circle_packing_square", "Packing Geometry", 26, 32,
                   "Circle Packing in a Unit Square. Implement `def construct(n: int = 26, seed: int = 0) -> np.ndarray:` returning `(n, 3)` `(x_i, y_i, r_i)` non-overlapping circles strictly inside `[0,1]^2`. MAXIMIZE `sum(r_i)` (dev `n=26`, sealed OOD `n=32`, ~5s budget)."),
        AETaskSpec("ae_circle_packing_rectangle", "Packing Geometry", 21, 27,
                   "Circle Packing in a Rectangle of Perimeter 4. Implement `def construct(n: int = 21, seed: int = 0) -> tuple[float, float, np.ndarray]:` returning `(W, H, circles)` with `W,H > 0, W+H <= 2.0` and `(n, 3)` non-overlapping circles inside `[0,W]x[0,H]`. MAXIMIZE `sum(r_i)` (dev `n=21`, OOD `n=27`)."),
        AETaskSpec("ae_heilbronn_triangle", "Discrete Geometry", 11, 14,
                   "Heilbronn Triangle Problem. Place `n` points inside unit-area equilateral triangle `(0,0)-(a,0)-(a/2,a*sqrt(3)/2)` (`a=sqrt(4/sqrt(3))`). Implement `def construct(n: int = 11, seed: int = 0) -> np.ndarray:` `(n, 2)` MAXIMIZING minimum triangle area over all triples (dev `n=11`, OOD `n=14`)."),
        AETaskSpec("ae_heilbronn_convex", "Discrete Geometry", 13, 16,
                   "Heilbronn Problem for Convex Regions. Implement `def construct(n: int = 13, seed: int = 0) -> np.ndarray:` `(n, 2)` MAXIMIZING `min_triangle_area / convex_hull_area` (dev `n=13`, OOD `n=16`)."),
        AETaskSpec("ae_erdos_minimum_overlap", "Additive Combinatorics", 120, 200,
                   "Erdos Minimum Overlap. Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` length-`n` float64 `h` with `0 <= h <= 1` and `mean(h) == 0.5`. MAXIMIZE `1.0 / C5` where `C5 = max(2 * np.correlate(h, 1-h, mode='full') / n)` (dev `n=120`, OOD `n=200`)."),
        AETaskSpec("ae_first_autocorr", "Harmonic Analysis", 120, 200,
                   "First Autocorrelation Inequality. Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` non-negative length-`n` `f` (`sum(f)>0`). MAXIMIZE `1.0 / C1` where `C1 = 2*n*max(convolve(f,f)) / sum(f)^2` (dev `n=120`, OOD `n=200`)."),
        AETaskSpec("ae_second_autocorr", "Harmonic Analysis", 120, 200,
                   "Second Autocorrelation Inequality. Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` non-negative `f`. Let `g = convolve(f,f)`; MAXIMIZE `C2 = ||g||_2^2 / (||g||_1 * ||g||_inf)` using exact piecewise-linear integral (dev `n=120`, OOD `n=200`)."),
        AETaskSpec("ae_third_autocorr", "Harmonic Analysis", 120, 200,
                   "Third Autocorrelation Inequality (Signed). Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` signed `f` (`sum(f) != 0`). MAXIMIZE `1.0 / C3` where `C3 = 2*n*max(|convolve(f,f)|) / sum(f)^2` (dev `n=120`, OOD `n=200`)."),
        AETaskSpec("ae_hexagon_packing", "Packing Geometry", 11, 14,
                   "Hexagon Packing. Implement `def construct(n: int = 11, seed: int = 0) -> np.ndarray:` `(n, 3)` `(x_i, y_i, angle_deg_i)` of non-overlapping unit-side regular hexagons. MAXIMIZE `10.0 / R` where `R` is minimal enclosing outer regular hexagon side (dev `n=11`, OOD `n=14`)."),
        AETaskSpec("ae_max_min_ratio_2d", "Metric Geometry", 16, 22,
                   "Minimum Max/Min Pairwise Distance Ratio in 2D. Implement `def construct(n: int = 16, seed: int = 0) -> np.ndarray:` `(n, 2)` MAXIMIZING `min_dist / max_dist` (dev `n=16`, OOD `n=22`)."),
        AETaskSpec("ae_max_min_ratio_3d", "Metric Geometry", 14, 20,
                   "Minimum Max/Min Pairwise Distance Ratio in 3D. Implement `def construct(n: int = 14, seed: int = 0) -> np.ndarray:` `(n, 3)` MAXIMIZING `min_dist / max_dist` (dev `n=14`, OOD `n=20`)."),
        AETaskSpec("ae_sums_and_differences", "Additive Combinatorics", 120, 200,
                   "Ruzsa Sums-and-Differences Exponent c6. Implement `def construct(max_val: int = 120, seed: int = 0) -> list[int]:` non-negative ints containing 0 with `max <= max_val` (`|U|>=2`). MAXIMIZE `1 + log(|U-U|/|U+U|) / log(2*max(U)+1)` (dev `120`, OOD `200`)."),
        AETaskSpec("ae_uncertainty_hermite", "Fourier Analysis", 5, 7,
                   "Bourgain-Clozel-Kahane Uncertainty Principle via Hermite Functions. Implement `def construct(k_terms: int = 5, seed: int = 0) -> list[float]:` `[c_0..c_{k-1}]` for `P(t) = sum c_j H_{4j}(t)` with `P(0) <= 0`, `c_{k-1} > 0`, non-negative past largest positive root `t_last`. MAXIMIZE `1.0 / (t_last^2 / (2*pi))` (dev `k=5`, OOD `k=7`)."),
        AETaskSpec("ae_kissing_9d", "Sphere Packing", 9, 10,
                   "High-Dimensional Kissing Number. Implement `def construct(dim: int = 9, seed: int = 0) -> np.ndarray:` `(M, dim)` nonzero vectors whose unit normalizations satisfy `u_i . u_j <= 0.5 + 1e-7`. MAXIMIZE `M + 0.01 * margin` (dev `dim=9`, OOD `dim=10`)."),
        AETaskSpec("ae_cap_set_f3_6", "Extremal Combinatorics", 6, 7,
                   "Cap Set in F_3^n. Implement `def construct(n: int = 6, seed: int = 0) -> np.ndarray:` `(M, n)` in `{0,1,2}` with distinct rows and no 3-term AP `(a+b+c)%3 == 0`. MAXIMIZE `M` (dev `n=6`, OOD `n=7`)."),
        AETaskSpec("ae_extremal_girth5", "Extremal Graph Theory", 40, 56,
                   "Extremal Girth-5 Graph. Implement `def construct(n: int = 40, seed: int = 0) -> list[tuple[int, int]]:` simple graph on `0..n-1` with zero C3 triangles and zero C4 4-cycles. MAXIMIZE `|E|` (dev `n=40`, OOD `n=56`)."),
    ]
}


@dataclass
class AEEvalResult:
    valid: bool
    dev_score: float
    ood_score: float = 0.0
    dev_elapsed_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_AE_ENGINE = r'''
import inspect, math, time, warnings
import numpy as np
from numpy.polynomial import hermite as nph
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
warnings.filterwarnings("ignore")

_TRIPLE_IDX = {}
_HEX_BA = np.arange(6, dtype=np.float64) * (math.pi / 3.0)
_HEX_TH = np.radians(np.linspace(0.0, 60.0, 121))[:, None] + np.arange(3, dtype=np.float64)[None, :] * (math.pi / 3.0)
_HEX_NORM_T = np.stack([np.cos(_HEX_TH), np.sin(_HEX_TH)], axis=-1).reshape(-1, 2).T.copy()

def _triple_indices(n):
    pair = _TRIPLE_IDX.get(n)
    if pair is None:
        tri = [(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]
        arr = np.asarray(tri, dtype=np.intp)
        pair = (arr[:, 0], arr[:, 1], arr[:, 2])
        _TRIPLE_IDX[n] = pair
    return pair

def _verify(tn, out, n):
    if tn == "ae_circle_packing_square":
        a = np.asarray(out, float)
        if a.shape != (n, 3) or not np.all(np.isfinite(a)) or np.any(a[:,2] < -1e-9): raise ValueError("Bad shape/r")
        x, y, r = a[:,0], a[:,1], np.maximum(a[:,2], 0.0)
        if max(float(np.max(r-x)), float(np.max(x+r-1)), float(np.max(r-y)), float(np.max(y+r-1))) > 1e-7: raise ValueError("Boundary")
        d = np.hypot(x[:,None]-x[None,:], y[:,None]-y[None,:]); np.fill_diagonal(d, 1e9)
        if float(np.max(r[:,None]+r[None,:]-d)) > 1e-7: raise ValueError("Overlap")
        return float(np.sum(r))
    if tn == "ae_circle_packing_rectangle":
        W, H, arr = out; W, H, a = float(W), float(H), np.asarray(arr, float)
        if W <= 0 or H <= 0 or W+H > 2.0+1e-7 or a.shape != (n, 3) or not np.all(np.isfinite(a)) or np.any(a[:,2] < -1e-9): raise ValueError("Bad rect/circles")
        x, y, r = a[:,0], a[:,1], np.maximum(a[:,2], 0.0)
        if max(float(np.max(r-x)), float(np.max(x+r-W)), float(np.max(r-y)), float(np.max(y+r-H))) > 1e-7: raise ValueError("Boundary")
        d = np.hypot(x[:,None]-x[None,:], y[:,None]-y[None,:]); np.fill_diagonal(d, 1e9)
        if float(np.max(r[:,None]+r[None,:]-d)) > 1e-7: raise ValueError("Overlap")
        return float(np.sum(r))
    if tn in ("ae_heilbronn_triangle", "ae_heilbronn_convex"):
        p = np.asarray(out, float)
        if p.shape != (n, 2) or not np.all(np.isfinite(p)): raise ValueError("Bad pts")
        x, y = p[:,0], p[:,1]
        if tn == "ae_heilbronn_triangle":
            a = math.sqrt(4.0/math.sqrt(3.0))
            if np.any(y < -1e-7) or np.any(y-math.sqrt(3)*x > 1e-7) or np.any(y+math.sqrt(3)*(x-a) > 1e-7): raise ValueError("Outside tri")
            denom = 1.0
        else:
            denom = float(ConvexHull(p).volume)
            if denom <= 1e-12: raise ValueError("Degenerate hull")
        ii, jj, kk = _triple_indices(n)
        ma = float(np.min(0.5 * np.abs((x[jj] - x[ii]) * (y[kk] - y[ii]) - (x[kk] - x[ii]) * (y[jj] - y[ii]))))
        return float(ma / denom)
    if tn == "ae_erdos_minimum_overlap":
        h = np.asarray(out, float).reshape(-1)
        if len(h) != n or not np.all(np.isfinite(h)) or np.any(h < -1e-7) or np.any(h > 1+1e-7): raise ValueError("Bad h")
        h = np.clip(h, 0.0, 1.0)
        if abs(float(np.mean(h)) - 0.5) > 1e-5: raise ValueError("mean != 0.5")
        return float(1.0 / max(float(np.max(2.0 * np.correlate(h, 1.0 - h, mode="full") / n)), 1e-9))
    if tn in ("ae_first_autocorr", "ae_second_autocorr", "ae_third_autocorr"):
        f = np.asarray(out, float).reshape(-1)
        if len(f) != n or not np.all(np.isfinite(f)): raise ValueError("Bad f")
        if tn == "ae_third_autocorr":
            if abs(float(np.sum(f))) <= 1e-12: raise ValueError("Zero sum")
            return float(1.0 / max(2.0*n*float(np.max(np.abs(np.convolve(f, f, mode="full")))) / (float(np.sum(f))**2), 1e-9))
        if np.any(f < -1e-9) or float(np.sum(f)) <= 1e-12: raise ValueError("Neg/zero f")
        f = np.maximum(f, 0.0); g = np.convolve(f, f, mode="full")
        if tn == "ae_first_autocorr": return float(1.0 / max(2.0*n*float(np.max(g)) / (float(np.sum(f))**2), 1e-9))
        gp = np.concatenate(([0.0], g, [0.0]))
        l2 = float(np.sum(gp[:-1]**2 + gp[:-1]*gp[1:] + gp[1:]**2)) / (3.0*n)
        return float(l2 / max((float(np.sum(g))/n) * float(np.max(g)), 1e-18))
    if tn == "ae_hexagon_packing":
        a = np.asarray(out, float)
        if a.shape != (n, 3) or not np.all(np.isfinite(a)): raise ValueError("Bad hex")
        ang = _HEX_BA[None, :] + np.radians(a[:, 2:3])
        hs = np.stack([a[:, 0:1] + np.cos(ang), a[:, 1:2] + np.sin(ang)], axis=-1)
        # Precompute 3 edge unit normals per hexagon for SAT overlap check.
        e = hs[:, 1:4, :] - hs[:, 0:3, :]
        nms = np.stack([-e[:, :, 1], e[:, :, 0]], axis=-1)
        nms /= np.maximum(np.linalg.norm(nms, axis=-1, keepdims=True), 1e-12)
        dx = a[:, 0:1] - a[None, :, 0]
        dy = a[:, 1:2] - a[None, :, 1]
        close_i, close_j = np.where(np.triu(dx * dx + dy * dy < (2.0 - 1e-7) ** 2, k=1))
        for i, j in zip(close_i.tolist(), close_j.tolist()):
            h1, h2 = hs[i], hs[j]
            axes = np.vstack((nms[i], nms[j])).T
            p1, p2 = h1 @ axes, h2 @ axes
            if not np.any((p1.max(axis=0) <= p2.min(axis=0) + 1e-7) | (p2.max(axis=0) <= p1.min(axis=0) + 1e-7)):
                raise ValueError("Hex overlap")
        av = hs.reshape(-1, 2)
        proj = (av @ _HEX_NORM_T).reshape(-1, 121, 3)
        pmax, pmin = proj.max(axis=0), proj.min(axis=0)
        A = np.maximum.reduce([
            (pmax[:, 0] - pmin[:, 0]) * 0.5,
            (pmax[:, 1] - pmin[:, 1]) * 0.5,
            (pmax[:, 2] - pmin[:, 2]) * 0.5,
            (pmax[:, 0] + pmax[:, 2] - pmin[:, 1]) / 3.0,
            (pmax[:, 1] - pmin[:, 0] - pmin[:, 2]) / 3.0,
        ])
        bestR = float(A.min()) * (2.0 / math.sqrt(3.0))
        return float(10.0 / max(bestR, 1e-9))
    if tn in ("ae_max_min_ratio_2d", "ae_max_min_ratio_3d"):
        dim = 2 if tn.endswith("2d") else 3; p = np.asarray(out, float)
        if p.shape != (n, dim) or not np.all(np.isfinite(p)): raise ValueError("Bad pts")
        d = pdist(p); dmin, dmax = float(d.min()), float(d.max())
        if dmin <= 1e-12: raise ValueError("Coincident")
        return float(dmin / dmax)
    if tn == "ae_sums_and_differences":
        u = sorted({int(x) for x in out})
        if len(u) < 2 or u[0] < 0 or 0 not in u or u[-1] > n: raise ValueError("Bad U")
        ua = np.asarray(u, dtype=np.int64)
        n_diff = int(np.unique(ua[:, None] - ua[None, :]).size)
        n_sum = int(np.unique(ua[:, None] + ua[None, :]).size)
        return float(max(0.0, 1.0 + math.log(n_diff / n_sum) / math.log(2.0 * u[-1] + 1.0)))
    if tn == "ae_uncertainty_hermite":
        cs = [float(x) for x in out]
        if len(cs) != n or not all(math.isfinite(x) for x in cs) or cs[-1] <= 1e-12: raise ValueError("Bad coeffs")
        hc = np.zeros(4*(n-1)+1); hc[::4] = cs
        if float(nph.hermval(0.0, hc)) > 1e-9: raise ValueError("P(0) > 0")
        pos = sorted(float(r.real) for r in nph.hermroots(hc) if abs(r.imag) < 1e-7 and r.real > 1e-7)
        if not pos or float(np.min(nph.hermval(np.linspace(pos[-1]+1e-4, pos[-1]+10.0, 2000), hc))) < -1e-7: raise ValueError("Root check fail")
        return float(1.0 / max((pos[-1]**2)/(2.0*math.pi), 1e-9))
    if tn == "ae_kissing_9d":
        a = np.asarray(out, float)
        if a.ndim != 2 or a.shape[1] != n or len(a) < 1 or not np.all(np.isfinite(a)): raise ValueError("Bad kissing")
        nrm = np.linalg.norm(a, axis=1, keepdims=True)
        if np.any(nrm <= 1e-12): raise ValueError("Zero vec")
        u = a / nrm; g = u @ u.T; np.fill_diagonal(g, -1.0); mip = float(g.max())
        if mip > 0.5 + 1e-6: raise ValueError(f"ip {mip} > 0.5")
        return float(len(u) + 0.01 * max(0.0, 0.5 - mip))
    if tn == "ae_cap_set_f3_6":
        a = np.asarray(out, np.int64)
        if a.ndim != 2 or a.shape[1] != n or len(a) < 1 or np.any((a < 0) | (a > 2)): raise ValueError("Bad cap set")
        m = len(a)
        if n <= 12:
            pw = 3 ** np.arange(n, dtype=np.int64)
            codes = a @ pw
            if np.unique(codes).size != m: raise ValueError("Duplicates")
            if m >= 3:
                present = np.zeros(3 ** n, dtype=np.bool_)
                present[codes] = True
                iu, ju = np.triu_indices(m, k=1)
                third = (-(a[iu] + a[ju])) % 3
                if bool(present[third @ pw].any()): raise ValueError("3-AP violation")
            return float(m)
        rows = [tuple(int(x) for x in r) for r in a]; rs = set(rows)
        if len(rs) != len(rows): raise ValueError("Duplicates")
        for i in range(len(rows)):
            for j in range(i+1, len(rows)):
                if tuple((-(rows[i][k]+rows[j][k]))%3 for k in range(n)) in rs: raise ValueError("3-AP violation")
        return float(len(rows))
    if tn == "ae_extremal_girth5":
        masks, edges = [0] * n, set()
        for e in out:
            u, v = int(e[0]), int(e[1])
            if u == v or not (0 <= u < n and 0 <= v < n): raise ValueError("Bad edge")
            if u > v: u, v = v, u
            if (u, v) not in edges:
                edges.add((u, v))
                masks[u] |= 1 << v
                masks[v] |= 1 << u
        for u, v in edges:
            if masks[u] & masks[v]: raise ValueError("C3")
        for u in range(n):
            mu = masks[u]
            if not mu: continue
            for v in range(u + 1, n):
                if (mu & masks[v]).bit_count() >= 2: raise ValueError("C4")
        return float(len(edges))
    raise ValueError(f"Unknown task {tn}")

def init_server(args):
    return {}

def handle_request(pl, ctx):
    tn, code, dn, on, ev_s = pl["task_name"], pl["code"], int(pl["dev_n"]), int(pl["ood_n"]), bool(pl["eval_sealed"])
    t_all = time.perf_counter()
    ns = {"np": np, "numpy": np, "math": math, "time": time}
    try:
        exec(code, ns); fn = ns["construct"]
    except Exception as e:
        return {"valid": False, "dev_score": 0.0, "ood_score": 0.0, "dev_elapsed_s": time.perf_counter()-t_all, "error": f"ExecError: {type(e).__name__}: {e}"[:300]}
    k = len(inspect.signature(fn).parameters)
    def run_fn(n, seed):
        return fn(n, seed) if k >= 2 else (fn(n) if k == 1 else fn())
    try:
        t0 = time.perf_counter(); dev_sc = _verify(tn, run_fn(dn, 42), dn); dt = time.perf_counter() - t0
        ood_sc = _verify(tn, run_fn(on, 2026), on) if ev_s else 0.0
        return {"valid": True, "dev_score": dev_sc, "ood_score": ood_sc, "dev_elapsed_s": dt, "error": ""}
    except Exception as exc:
        return {"valid": False, "dev_score": 0.0, "ood_score": 0.0, "dev_elapsed_s": time.perf_counter()-t_all, "error": f"{type(exc).__name__}: {exc}"[:300]}
'''

_WORKER = _AE_ENGINE + r'''
import json, sys
print(json.dumps(handle_request(json.loads(sys.stdin.read()), {})))
'''


def evaluate_alphaevolve(task_name: str, code: str, eval_sealed: bool = False, timeout_s: float = 12.0) -> AEEvalResult:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return AEEvalResult(False, 0.0, error=f"SyntaxError: {exc}")
    sp = AE_SPECS[task_name]
    ckey = f"v3:{task_name}:{sp.dev_n}:{sp.ood_n}:{timeout_s}:{int(eval_sealed)}:{code}"
    if (cached := _AE_CACHE.get(ckey)) is not None:
        return AEEvalResult(bool(cached.get("valid")), float(cached.get("dev_score", 0.0)),
                            float(cached.get("ood_score", 0.0)), float(cached.get("dev_elapsed_s", 0.0)),
                            str(cached.get("error", "")))
    eff_t = timeout_s * (2.0 if eval_sealed else 1.0)
    payload = {"task_name": task_name, "code": code, "dev_n": sp.dev_n, "ood_n": sp.ood_n, "eval_sealed": eval_sealed}
    if ForkWorkerPool.enabled():
        resp = _AE_POOL.evaluate(("alphaevolve",), _AE_ENGINE, {}, payload, timeout=eff_t)
        if resp.get("timeout"):
            return AEEvalResult(False, 0.0, error=f"Timeout (>{eff_t:.0f}s)")
        if not resp.get("ok"):
            return AEEvalResult(False, 0.0, error=str(resp.get("error", "Worker failed"))[-220:])
        d = resp["result"]
    else:
        to, rc, out, err = run_subprocess_pgrp(
            [sys.executable, "-c", _WORKER],
            input_text=json.dumps(payload),
            timeout=eff_t, env=candidate_env(),
        )
        if to:
            return AEEvalResult(False, 0.0, error=f"Timeout (>{eff_t:.0f}s)")
        if rc != 0 or not out.strip():
            return AEEvalResult(False, 0.0, error=f"Subprocess failed (rc={rc}): {err[-220:]}")
        try:
            d = json.loads(out.strip().splitlines()[-1])
        except Exception as exc:
            return AEEvalResult(False, 0.0, error=f"JSON parse error: {exc}")
    if d.get("valid"):
        _AE_CACHE.put(ckey, d)
    return AEEvalResult(bool(d.get("valid")), float(d.get("dev_score", 0.0)), float(d.get("ood_score", 0.0)),
                        float(d.get("dev_elapsed_s", 0.0)), str(d.get("error", "")))


def AlphaEvolveAdapter(task_name: str, eval_sem: asyncio.Semaphore | None = None) -> OpenEndedAdapter:
    spec = AE_SPECS[task_name]
    def _fn(tn: str, code: str, sealed: bool) -> tuple[bool, float, float, float, str]:
        r = evaluate_alphaevolve(tn, code, eval_sealed=sealed)
        return r.valid, r.dev_score, r.ood_score, r.dev_elapsed_s, r.error
    return OpenEndedAdapter("alphaevolve", task_name, spec.domain, spec.prompt_spec, _AE_SYSTEM, "def construct", _fn, eval_sem)
