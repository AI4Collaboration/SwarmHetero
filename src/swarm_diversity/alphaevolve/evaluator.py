"""Subprocess-isolated exact mathematical verifiers for 16 unsolved open-ended AlphaEvolve Maths problems.

Every problem is sourced directly from google-deepmind/alphaevolve/maths/ (Apache-2.0, arXiv:2506.13131).
Candidates synthesize a Python search/construction algorithm `def construct(seed: int = 0)` (run with a 6.0s wall budget)
that returns a mathematical construction verified for exact constraint feasibility and scored continuously (higher = better).
Sealed OOD/generalization evaluation re-runs the winning algorithm on a fresh sealed RNG seed (and harder dimension where applicable).
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

ALPHAEVOLVE_16_TASKS: list[str] = [
    "ae_circle_packing_square",
    "ae_circle_packing_rectangle",
    "ae_heilbronn_triangle",
    "ae_heilbronn_convex",
    "ae_erdos_minimum_overlap",
    "ae_first_autocorr",
    "ae_second_autocorr",
    "ae_third_autocorr",
    "ae_hexagon_packing",
    "ae_max_min_ratio_2d",
    "ae_max_min_ratio_3d",
    "ae_sums_and_differences",
    "ae_uncertainty_hermite",
    "ae_kissing_9d",
    "ae_cap_set_f3_6",
    "ae_extremal_girth5",
]


@dataclass(frozen=True)
class AETaskSpec:
    name: str
    domain: str
    dev_n: int
    ood_n: int
    prompt_spec: str
    structure_probe: str


AE_SPECS: dict[str, AETaskSpec] = {
    "ae_circle_packing_square": AETaskSpec(
        "ae_circle_packing_square", "Packing Geometry", 26, 32,
        """Problem: Circle Packing in a Unit Square (AlphaEvolve Maths).
Implement `def construct(n: int = 26, seed: int = 0) -> np.ndarray:` returning an `(n, 3)` float64 array of `(x_i, y_i, r_i)` for `n` non-overlapping circles strictly inside `[0, 1]^2`:
  - `r_i >= 0`, `r_i <= x_i <= 1 - r_i`, `r_i <= y_i <= 1 - r_i`
  - `sqrt((x_i - x_j)^2 + (y_i - y_j)^2) >= r_i + r_j - 1e-9` for all `i != j`.
Objective: MAXIMIZE `sum(r_i)` (exact verifier checks zero overlap & containment; SOTA for n=26 is ~2.63598).
Your algorithm will be tested on dev `n=26` and sealed OOD `n=32`, so write a general optimization algorithm (e.g. LP-optimal radii given centers + SLSQP / simulated annealing / basin-hopping / hexagonal perturbation within ~5s) rather than hardcoding `n=26`!""",
        "[MATH STRUCTURE PROBE] Unit square packing: Given fixed centers, optimal radii form a Linear Program (scipy.optimize.linprog)! Alternating center optimization (SLSQP/L-BFGS/SA) with exact LP radii optimization rapidly approaches 2.63+ for n=26.",
    ),
    "ae_circle_packing_rectangle": AETaskSpec(
        "ae_circle_packing_rectangle", "Packing Geometry", 21, 27,
        """Problem: Circle Packing in a Rectangle of Perimeter 4 (AlphaEvolve Maths).
Implement `def construct(n: int = 21, seed: int = 0) -> tuple[float, float, np.ndarray]:` returning `(W, H, circles)` where `W > 0, H > 0, W + H <= 2.0 + 1e-9` (perimeter <= 4) and `circles` is `(n, 3)` `(x_i, y_i, r_i)` non-overlapping strictly inside `[0, W] x [0, H]`.
Objective: MAXIMIZE `sum(r_i)` (DeepMind AlphaEvolve SOTA for n=21 is ~2.36583). Must generalize to arbitrary `n` (evaluated on dev `n=21` and sealed OOD `n=27`) within ~5s.""",
        "[MATH STRUCTURE PROBE] Aspect ratio W/H (with W+H=2) is a free continuous variable! Jointly optimizing W and circle centers + LP/SLSQP radii outperforms square containers.",
    ),
    "ae_heilbronn_triangle": AETaskSpec(
        "ae_heilbronn_triangle", "Discrete Geometry", 11, 14,
        """Problem: Heilbronn Triangle Problem (AlphaEvolve Maths).
Place `n` points inside the equilateral triangle of area 1 with vertices `(0, 0)`, `(a, 0)`, `(a/2, a*sqrt(3)/2)` where `a = sqrt(4 / sqrt(3))`.
Implement `def construct(n: int = 11, seed: int = 0) -> np.ndarray:` returning `(n, 2)` float64 points inside the triangle.
Objective: MAXIMIZE the MINIMUM area among all `C(n, 3)` triangles formed by triples of points (DeepMind SOTA for n=11 is ~0.036529). Must generalize to dev `n=11` and sealed OOD `n=14` within ~5s.""",
        "[MATH STRUCTURE PROBE] Non-smooth max-min objective over C(n,3) triples: Smooth log-sum-exp / softmin surrogate gradient descent + exact LP/Nelder-Mead/SA polishing on the tightest triples drives huge gains.",
    ),
    "ae_heilbronn_convex": AETaskSpec(
        "ae_heilbronn_convex", "Discrete Geometry", 13, 16,
        """Problem: Heilbronn Problem for Convex Regions (AlphaEvolve Maths).
Implement `def construct(n: int = 13, seed: int = 0) -> np.ndarray:` returning `(n, 2)` float64 points in the plane (with non-degenerate convex hull area `A_hull > 0`).
Objective: MAXIMIZE `min_triangle_area / convex_hull_area` across all `C(n, 3)` triples (scale/affine-invariant! DeepMind SOTA for n=13 is ~0.030936). Evaluated on dev `n=13` and sealed OOD `n=16` within ~5s.""",
        "[MATH STRUCTURE PROBE] Because score = min_tri_area / hull_area is affine-invariant, regular polygon boundary + interior concentric rings perturbed via softmin L-BFGS + exact worst-triple coordinate ascent work exceptionally well.",
    ),
    "ae_erdos_minimum_overlap": AETaskSpec(
        "ae_erdos_minimum_overlap", "Additive Combinatorics", 120, 200,
        """Problem: Erdős Minimum Overlap Problem (AlphaEvolve Maths).
Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` returning a 1D float64 step-function array `h` of length `n` with `0 <= h[i] <= 1` and `mean(h) == 0.5` (verifier enforces `|mean(h)-0.5| <= 1e-6`, `0 <= h <= 1`).
The overlap constant is `C5 = max_k (1/n) * sum_i h[i] * (1 - h[i+k])` (exact cross-correlation via `np.correlate(h, 1 - h, mode='full') / n`).
Objective: MAXIMIZE `1.0 / C5` (i.e., MINIMIZE `C5`; trivial flat 0.5 gives C5=0.50 -> score=2.0; DeepMind AlphaEvolve SOTA C5=0.380924 -> score=2.6252). Evaluated on dev `n=120` and sealed OOD `n=200` within ~5s.""",
        "[MATH STRUCTURE PROBE] C5 is max of cross-correlation h * (1-h) over all shifts! Smooth p-norm / softmax surrogate gradient optimization (with projection onto [0,1] & sum=n/2) or LP/Frank-Wolfe drives C5 below 0.385.",
    ),
    "ae_first_autocorr": AETaskSpec(
        "ae_first_autocorr", "Harmonic Analysis", 120, 200,
        """Problem: First Autocorrelation Inequality (AlphaEvolve Maths).
Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` returning a non-negative 1D float64 array `f` of length `n` (`f >= 0`, `sum(f) > 0`).
Let `conv = np.convolve(f, f, mode='full')`. The first autocorrelation constant is `C1 = 2 * n * max(conv) / (sum(f) ** 2)`.
Objective: MAXIMIZE `1.0 / C1` (i.e., MINIMIZE `C1`; uniform gives C1=2.0 -> score=0.50; DeepMind AlphaEvolve SOTA C1=1.5031 -> score=0.6653). Evaluated on dev `n=120` and sealed OOD `n=200` within ~5s.""",
        "[MATH STRUCTURE PROBE] C1 = 2n * ||f*f||_inf / ||f||_1^2 is non-convex! Multi-scale coarse-to-fine optimization + smooth p-norm (p=20..100) gradient descent + symmetric/asymmetric peak-splitting perturbations push C1 near 1.50.",
    ),
    "ae_second_autocorr": AETaskSpec(
        "ae_second_autocorr", "Harmonic Analysis", 120, 200,
        """Problem: Second Autocorrelation Inequality (AlphaEvolve Maths).
Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` returning a non-negative 1D float64 array `f` of length `n` (`f >= 0`, `sum(f) > 0`).
Let `g = np.convolve(f, f, mode='full')`. With step-function exact piecewise-linear integral `||g||_2^2 = (1 / (3*n)) * sum(g_i^2 + g_i*g_{i+1} + g_{i+1}^2)` (with 0 endpoints), `||g||_1 = (1/n) * sum(g)`, and `||g||_inf = max(g)`:
Objective: MAXIMIZE `C2 = ||g||_2^2 / (||g||_1 * ||g||_inf)` (DeepMind AlphaEvolve SOTA ~0.8962). Evaluated on dev `n=120` and sealed OOD `n=200` within ~5s.""",
        "[MATH STRUCTURE PROBE] C2 rewards flat-top autoconvolution g=f*f! Analytic gradients via FFT convolution + L-BFGS-B on log/squared non-negative parameterization + multi-start coarse-to-fine lifting push C2 toward 0.90+.",
    ),
    "ae_third_autocorr": AETaskSpec(
        "ae_third_autocorr", "Harmonic Analysis", 120, 200,
        """Problem: Third Autocorrelation Inequality (Signed Step Function, AlphaEvolve Maths).
Implement `def construct(n: int = 120, seed: int = 0) -> np.ndarray:` returning a SIGNED 1D float64 array `f` of length `n` (`sum(f) != 0`).
Let `conv = np.convolve(f, f, mode='full')`. The third autocorrelation constant is `C3 = 2 * n * max(abs(conv)) / (sum(f) ** 2)`.
Objective: MAXIMIZE `1.0 / C3` (i.e., MINIMIZE `C3`; uniform gives C3=2.0 -> score=0.50; DeepMind SOTA C3=1.4556 -> score=0.6870). Evaluated on dev `n=120` and sealed OOD `n=200` within ~5s.""",
        "[MATH STRUCTURE PROBE] Signed f allows negative cancellation lobes that flatten |f*f| below the non-negative C1 barrier! Analytic smooth log-sum-exp over |f*f| + L-BFGS + coarse-to-fine upsampling excels.",
    ),
    "ae_hexagon_packing": AETaskSpec(
        "ae_hexagon_packing", "Packing Geometry", 11, 14,
        """Problem: Packing Unit Regular Hexagons Inside a Regular Hexagon (AlphaEvolve Maths).
Implement `def construct(n: int = 11, seed: int = 0) -> np.ndarray:` returning an `(n, 3)` float64 array of `(x_i, y_i, angle_deg_i)` specifying centers and rotation angles (in degrees) of `n` non-overlapping unit-side regular hexagons (circumradius = 1, side = 1).
Verifier checks strict non-overlap using exact Separating Axis Theorem (SAT) and computes the minimum outer regular hexagon side length `R` containing all `n` hexagons (optimizing outer hexagon rotation/center).
Objective: MAXIMIZE `10.0 / R` (i.e. MINIMIZE `R`; DeepMind AlphaEvolve SOTA for n=11 is R=3.93009 -> score=2.5445). Evaluated on dev `n=11` and sealed OOD `n=14` within ~5s.""",
        "[MATH STRUCTURE PROBE] Non-axis-aligned rotations break lattice bottlenecks! Penalty-based continuous optimization of (x, y, theta) with smooth SAT overlap repulsion + exact binary-search/shrinking outer R works strongly.",
    ),
    "ae_max_min_ratio_2d": AETaskSpec(
        "ae_max_min_ratio_2d", "Metric Geometry", 16, 22,
        """Problem: Minimum Max/Min Pairwise Distance Ratio in 2D (AlphaEvolve Maths).
Implement `def construct(n: int = 16, seed: int = 0) -> np.ndarray:` returning `(n, 2)` distinct float64 points in R^2.
Objective: MAXIMIZE `min_pairwise_dist / max_pairwise_dist` (equivalent to minimizing max/min ratio `D_max / D_min`; DeepMind SOTA for n=16 is ratio ~3.588 -> score=0.2787). Evaluated on dev `n=16` and sealed OOD `n=22` within ~5s.""",
        "[MATH STRUCTURE PROBE] Hexagonal/triangular lattice patches + smooth log-sum-exp max/min gradient refinement + exact active-pair coordinate optimization beat random initializations dramatically.",
    ),
    "ae_max_min_ratio_3d": AETaskSpec(
        "ae_max_min_ratio_3d", "Metric Geometry", 14, 20,
        """Problem: Minimum Max/Min Pairwise Distance Ratio in 3D (AlphaEvolve Maths).
Implement `def construct(n: int = 14, seed: int = 0) -> np.ndarray:` returning `(n, 3)` distinct float64 points in R^3.
Objective: MAXIMIZE `min_pairwise_dist / max_pairwise_dist` (minimizing max/min ratio in 3D). Evaluated on dev `n=14` and sealed OOD `n=20` within ~5s.""",
        "[MATH STRUCTURE PROBE] FCC/HCP/icosahedral shells + smooth p-norm min/max distance L-BFGS-B + basin hopping find near-optimal 3D spherical clusters.",
    ),
    "ae_sums_and_differences": AETaskSpec(
        "ae_sums_and_differences", "Additive Combinatorics", 120, 200,
        """Problem: Ruzsa Sums-and-Differences Exponent c6 (AlphaEvolve Maths).
Implement `def construct(max_val: int = 120, seed: int = 0) -> list[int]:` returning a non-empty list of non-negative integers `U` with `0 in U` and `max(U) <= max_val` (`|U| >= 2`).
Let `U + U = {a + b : a, b in U}` and `U - U = {a - b : a, b in U}`.
Objective: MAXIMIZE `c6 = 1.0 + math.log(len(U - U) / len(U + U)) / math.log(2 * max(U) + 1)` (DeepMind AlphaEvolve SOTA > 1.158 on larger ranges!). Evaluated on dev `max_val=120` and sealed OOD `max_val=200` within ~5s.""",
        "[MATH STRUCTURE PROBE] MSTD (more sums than differences) vs MDTS (here we want |U-U| >> |U+U|!): Bitset/FFT fast evaluation of |U+U| and |U-U| enables 50,000+ SA/tabu flip moves/sec!",
    ),
    "ae_uncertainty_hermite": AETaskSpec(
        "ae_uncertainty_hermite", "Fourier Analysis", 5, 7,
        """Problem: Bourgain-Clozel-Kahane Fourier Uncertainty Principle via Hermite Functions (AlphaEvolve Maths).
Implement `def construct(k_terms: int = 5, seed: int = 0) -> list[float]:` returning `k_terms` real coefficients `[c_0, c_1, ..., c_{k-1}]` defining the radial eigenfunction `f(x) = P(x) * exp(-pi * x^2)` where `P(x) = sum_{j=0}^{k-1} c_j * H_{4j}(sqrt(2*pi) * x)` (physicists' Hermite polynomials `H_{4j}`, which are +1 eigenfunctions of the Fourier transform!).
Constraints: `P(0) <= 1e-12` (actually normalized so `P(0) <= 0`), leading term `c_{k-1} > 0`, and `r` is the largest positive root of `P(x)` such that `P(x) >= 0` for all `x >= r` (verified via exact polynomial root-finding `np.polynomial.hermite.hermroots`!).
Objective: MAXIMIZE `1.0 / (r^2)` (i.e. MINIMIZE the uncertainty bound `r^2`; exact BCK bound is `r^2 / (2*pi)` — smaller `r` is better!). Evaluated on dev `k_terms=5` and sealed OOD `k_terms=7` within ~5s.""",
        "[MATH STRUCTURE PROBE] Setting double-roots of P(x) inside (0, r) with P(0)=0 determines coefficients via Vandermonde/LP! Optimizing double-root positions drives the last root r^2 sharply downward.",
    ),
    "ae_kissing_9d": AETaskSpec(
        "ae_kissing_9d", "Sphere Packing", 9, 10,
        """Problem: High-Dimensional Kissing Number Construction (AlphaEvolve Maths).
Implement `def construct(dim: int = 9, seed: int = 0) -> np.ndarray:` returning an `(M, dim)` float64 array of nonzero vectors in `R^dim` such that after unit-normalizing each row `u_i = v_i / ||v_i||`, ALL pairwise inner products satisfy `u_i . u_j <= 0.5 + 1e-7` for all `i != j` (equivalently pairwise Euclidean distance `>= 1`).
Objective: MAXIMIZE `M + 0.01 * margin` where `M` is the verified number of valid kissing spheres (known records: d=9 is 306, d=10 is 500; greedy/random gets ~80-150). Evaluated on dev `dim=9` and sealed OOD `dim=10` within ~5s.""",
        "[MATH STRUCTURE PROBE] Root lattices (D_n, E_8+layers, Leech/Barnes-Wall/codeword shells using binary codes of weight 4/6 with +-1 entries) + greedy clique/independent-set augmentation + continuous relaxation find 200-300+ spheres in seconds!",
    ),
    "ae_cap_set_f3_6": AETaskSpec(
        "ae_cap_set_f3_6", "Extremal Combinatorics", 6, 7,
        """Problem: Cap Set in F_3^n (No 3-Term Arithmetic Progressions, AlphaEvolve Maths / FunSearch).
Implement `def construct(n: int = 6, seed: int = 0) -> np.ndarray:` returning an `(M, n)` integer array with entries in `{0, 1, 2}` such that all rows are distinct and NO three distinct rows `a, b, c` satisfy `(a + b + c) % 3 == 0` elementwise.
Objective: MAXIMIZE `M = |S|` (exact maximum for n=6 is 112; n=7 is 236; naive greedy gets ~65-80). Evaluated on dev `n=6` and sealed OOD `n=7` within ~5s.""",
        "[MATH STRUCTURE PROBE] Priority-function greedy construction (FunSearch-style symmetry-invariant weight functions over vector weight/support) + swap/local-search + product-cap-set lifting hits 100-112 for n=6 and 200+ for n=7!",
    ),
    "ae_extremal_girth5": AETaskSpec(
        "ae_extremal_girth5", "Extremal Graph Theory", 40, 56,
        """Problem: Extremal Girth-5 Graph (No C3 Triangles and No C4 4-Cycles, AlphaEvolve Maths).
Implement `def construct(n: int = 40, seed: int = 0) -> list[tuple[int, int]]:` returning a list of undirected edges `(u, v)` (`0 <= u < v < n`) forming a simple graph with **girth >= 5** (zero triangles `A^3[i,i]=0` and zero 4-cycles, i.e., every pair of distinct vertices shares at most 1 common neighbor!).
Objective: MAXIMIZE `|E|` (number of edges; Reiman bound ~0.5*n*sqrt(n); for n=40 record is ~119 edges, for n=56 record is ~196; naive greedy gets ~85). Evaluated on dev `n=40` and sealed OOD `n=56` within ~5s.""",
        "[MATH STRUCTURE PROBE] Fast bitmask / common-neighbor incremental tracking allows 100k+ edge-swap / 2-opt / ruin-and-recreate SA moves/sec, plus algebraic incidence-graph (projective plane polarity / Hoffman-Singleton subgraph) initializers!",
    ),
}


@dataclass
class AEEvalResult:
    valid: bool
    dev_score: float
    ood_score: float = 0.0
    dev_elapsed_s: float = 0.0
    error: str = ""
    probe_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if "def construct" in b:
                return b.strip()
        return max(blocks, key=len).strip()
    return text.strip()


_AE_WORKER = r'''
import inspect, json, math, sys, time, warnings
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from numpy.polynomial import hermite as nph

warnings.filterwarnings("ignore")
payload = json.loads(sys.stdin.read())
task_name = payload["task_name"]
code = payload["code"]
dev_n = int(payload["dev_n"])
ood_n = int(payload["ood_n"])
eval_sealed = bool(payload["eval_sealed"])
probe_mode = payload.get("probe_mode", "")

t_all = time.perf_counter()

def fail(msg):
    print(json.dumps({"valid": False, "dev_score": 0.0, "ood_score": 0.0, "dev_elapsed_s": time.perf_counter() - t_all, "error": str(msg)[:300]}))
    sys.exit(0)

ns = {"np": np, "numpy": np, "math": math, "time": time}
try:
    exec(code, ns)
    fn = ns["construct"]
except Exception as e:
    fail(f"ExecError: {type(e).__name__}: {e}")

def call_construct(n_val, seed):
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    if len(params) >= 2:
        return fn(n_val, seed)
    elif len(params) == 1:
        return fn(n_val)
    return fn()

def verify_and_score(tname, out, n_val):
    tight_info = ""
    if tname == "ae_circle_packing_square":
        arr = np.asarray(out, dtype=np.float64)
        if arr.shape != (n_val, 3) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected ({n_val},3) finite array, got {arr.shape}")
        x, y, r = arr[:, 0], arr[:, 1], arr[:, 2]
        if np.any(r < -1e-9):
            raise ValueError("Negative radius")
        r = np.maximum(r, 0.0)
        b_viol = max(float(np.max(r - x)), float(np.max(x + r - 1.0)), float(np.max(r - y)), float(np.max(y + r - 1.0)))
        if b_viol > 1e-7:
            raise ValueError(f"Boundary violation {b_viol:.2e}")
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist = np.sqrt(dx * dx + dy * dy)
        rsum = r[:, None] + r[None, :]
        np.fill_diagonal(dist, 1e9)
        ov = float(np.max(rsum - dist))
        if ov > 1e-7:
            raise ValueError(f"Circle overlap {ov:.2e}")
        min_gap = float(np.min(dist - rsum))
        tight_info = f"min_pair_gap={min_gap:.2e}, max_r={r.max():.4f}, min_r={r.min():.4f}"
        return float(np.sum(r)), tight_info

    elif tname == "ae_circle_packing_rectangle":
        W, H, arr = out
        W, H = float(W), float(H)
        arr = np.asarray(arr, dtype=np.float64)
        if W <= 0 or H <= 0 or W + H > 2.0 + 1e-7:
            raise ValueError(f"Invalid rectangle W={W}, H={H} (W+H must <= 2.0)")
        if arr.shape != (n_val, 3) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected ({n_val},3), got {arr.shape}")
        x, y, r = arr[:, 0], arr[:, 1], np.maximum(arr[:, 2], 0.0)
        if np.any(arr[:, 2] < -1e-9):
            raise ValueError("Negative radius")
        b_viol = max(float(np.max(r - x)), float(np.max(x + r - W)), float(np.max(r - y)), float(np.max(y + r - H)))
        if b_viol > 1e-7:
            raise ValueError(f"Boundary violation {b_viol:.2e}")
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist = np.sqrt(dx * dx + dy * dy)
        np.fill_diagonal(dist, 1e9)
        ov = float(np.max((r[:, None] + r[None, :]) - dist))
        if ov > 1e-7:
            raise ValueError(f"Circle overlap {ov:.2e}")
        tight_info = f"W={W:.4f}, H={H:.4f}, max_r={r.max():.4f}, min_r={r.min():.4f}"
        return float(np.sum(r)), tight_info

    elif tname == "ae_heilbronn_triangle":
        pts = np.asarray(out, dtype=np.float64)
        if pts.shape != (n_val, 2) or not np.all(np.isfinite(pts)):
            raise ValueError(f"Expected ({n_val},2), got {pts.shape}")
        a = math.sqrt(4.0 / math.sqrt(3.0))
        h = a * math.sqrt(3.0) / 2.0
        # Inside triangle (0,0)-(a,0)-(a/2,h)
        x, y = pts[:, 0], pts[:, 1]
        if np.any(y < -1e-7) or np.any(y - math.sqrt(3.0) * x > 1e-7) or np.any(y + math.sqrt(3.0) * (x - a) > 1e-7):
            raise ValueError("Point outside unit-area equilateral triangle")
        min_a = float("inf")
        worst_t = None
        for i in range(n_val):
            for j in range(i + 1, n_val):
                for k in range(j + 1, n_val):
                    area = 0.5 * abs((x[j]-x[i])*(y[k]-y[i]) - (x[k]-x[i])*(y[j]-y[i]))
                    if area < min_a:
                        min_a = area
                        worst_t = (i, j, k)
        tight_info = f"worst_triple={worst_t}, min_area={min_a:.6f}"
        return float(min_a), tight_info

    elif tname == "ae_heilbronn_convex":
        pts = np.asarray(out, dtype=np.float64)
        if pts.shape != (n_val, 2) or not np.all(np.isfinite(pts)):
            raise ValueError(f"Expected ({n_val},2), got {pts.shape}")
        hull_area = float(ConvexHull(pts).volume)  # in 2D, scipy ConvexHull.volume is area!
        if hull_area <= 1e-12:
            raise ValueError("Degenerate convex hull")
        x, y = pts[:, 0], pts[:, 1]
        min_a = float("inf")
        for i in range(n_val):
            for j in range(i + 1, n_val):
                for k in range(j + 1, n_val):
                    area = 0.5 * abs((x[j]-x[i])*(y[k]-y[i]) - (x[k]-x[i])*(y[j]-y[i]))
                    if area < min_a:
                        min_a = area
        sc = min_a / hull_area
        tight_info = f"hull_area={hull_area:.4f}, min_tri={min_a:.6f}, norm_score={sc:.6f}"
        return float(sc), tight_info

    elif tname == "ae_erdos_minimum_overlap":
        h = np.asarray(out, dtype=np.float64).reshape(-1)
        if len(h) != n_val or not np.all(np.isfinite(h)):
            raise ValueError(f"Expected 1D length {n_val}")
        if np.any(h < -1e-7) or np.any(h > 1.0 + 1e-7):
            raise ValueError("h values outside [0, 1]")
        h = np.clip(h, 0.0, 1.0)
        if abs(float(np.mean(h)) - 0.5) > 1e-5:
            raise ValueError(f"mean(h)={np.mean(h):.6f} != 0.5")
        corr = 2.0 * np.correlate(h, 1.0 - h, mode="full") / float(n_val)
        c5 = float(np.max(corr))
        tight_info = f"C5={c5:.6f}, argmax_shift={int(np.argmax(corr))-n_val+1}"
        return float(1.0 / max(c5, 1e-9)), tight_info

    elif tname == "ae_first_autocorr":
        f = np.asarray(out, dtype=np.float64).reshape(-1)
        if len(f) != n_val or not np.all(np.isfinite(f)) or np.any(f < -1e-9) or float(np.sum(f)) <= 1e-12:
            raise ValueError("Invalid non-negative array")
        f = np.maximum(f, 0.0)
        conv = np.convolve(f, f, mode="full")
        c1 = 2.0 * n_val * float(np.max(conv)) / (float(np.sum(f)) ** 2)
        tight_info = f"C1={c1:.6f}, peak_idx={int(np.argmax(conv))}"
        return float(1.0 / max(c1, 1e-9)), tight_info

    elif tname == "ae_second_autocorr":
        f = np.asarray(out, dtype=np.float64).reshape(-1)
        if len(f) != n_val or not np.all(np.isfinite(f)) or np.any(f < -1e-9) or float(np.sum(f)) <= 1e-12:
            raise ValueError("Invalid non-negative array")
        f = np.maximum(f, 0.0)
        g = np.convolve(f, f, mode="full")
        gp = np.concatenate(([0.0], g, [0.0]))
        l2_sq = float(np.sum(gp[:-1]**2 + gp[:-1]*gp[1:] + gp[1:]**2)) / (3.0 * n_val)
        l1 = float(np.sum(g)) / float(n_val)
        linf = float(np.max(g))
        c2 = l2_sq / max(l1 * linf, 1e-18)
        tight_info = f"C2={c2:.6f}"
        return float(c2), tight_info

    elif tname == "ae_third_autocorr":
        f = np.asarray(out, dtype=np.float64).reshape(-1)
        if len(f) != n_val or not np.all(np.isfinite(f)) or abs(float(np.sum(f))) <= 1e-12:
            raise ValueError("Invalid signed array or zero sum")
        conv = np.convolve(f, f, mode="full")
        c3 = 2.0 * n_val * float(np.max(np.abs(conv))) / (float(np.sum(f)) ** 2)
        tight_info = f"C3={c3:.6f}, neg_frac={float(np.mean(f<0)):.2f}"
        return float(1.0 / max(c3, 1e-9)), tight_info

    elif tname == "ae_hexagon_packing":
        arr = np.asarray(out, dtype=np.float64)
        if arr.shape != (n_val, 3) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected ({n_val},3) array of (x,y,angle_deg)")
        # Build vertices of each unit-side regular hexagon (circumradius = 1)
        base_ang = np.arange(6) * (math.pi / 3.0)
        hexes = []
        for i in range(n_val):
            cx, cy, deg = arr[i]
            th = math.radians(deg)
            vx = cx + np.cos(base_ang + th)
            vy = cy + np.sin(base_ang + th)
            hexes.append(np.stack([vx, vy], axis=1))
        # Exact SAT overlap check between all pairs
        def hex_overlap(h1, h2):
            for h in (h1, h2):
                for k in range(3):  # 3 unique edge normals for a regular hexagon
                    edge = h[(k + 1) % 6] - h[k]
                    norm = np.array([-edge[1], edge[0]])
                    nrm = float(np.linalg.norm(norm))
                    if nrm < 1e-12: continue
                    norm /= nrm
                    p1 = h1 @ norm
                    p2 = h2 @ norm
                    if float(np.max(p1)) <= float(np.min(p2)) + 1e-7 or float(np.max(p2)) <= float(np.min(p1)) + 1e-7:
                        return False
            return True
        for i in range(n_val):
            for j in range(i + 1, n_val):
                if float(np.hypot(arr[i,0]-arr[j,0], arr[i,1]-arr[j,1])) < 2.0 - 1e-7:
                    if hex_overlap(hexes[i], hexes[j]):
                        raise ValueError(f"Hexagons {i} and {j} overlap")
        all_v = np.vstack(hexes)
        # Minimum enclosing regular hexagon side R across 30-degree sweep of outer orientations
        best_R = float("inf")
        for deg_out in np.linspace(0.0, 60.0, 121):
            th = math.radians(deg_out)
            # 3 pairs of opposite edges have normals at th + {0, 60, 120} deg; half-width = R * sqrt(3)/2
            spans = []
            for k in range(3):
                ang = th + k * (math.pi / 3.0)
                proj = all_v[:, 0] * math.cos(ang) + all_v[:, 1] * math.sin(ang)
                spans.append(float(np.max(proj) - np.min(proj)))
            # For regular hexagon of side R, distance between parallel sides is sqrt(3)*R -> R = max_span / sqrt(3)
            # Also check exact 3-slab intersection feasibility: min_k + max_k consistency
            R_cand = max(spans) / math.sqrt(3.0)
            # Exact check: center c minimizes max_k |c.n_k - mid_k| + span_k/2; for 3 normals n0+n2=n1,
            # minimal enclosing regular hexagon has exact closed-form side length:
            a0 = th
            n0 = np.array([math.cos(a0), math.sin(a0)])
            n1 = np.array([math.cos(a0 + math.pi/3), math.sin(a0 + math.pi/3)])
            n2 = np.array([math.cos(a0 + 2*math.pi/3), math.sin(a0 + 2*math.pi/3)])
            p0, p1, p2 = all_v @ n0, all_v @ n1, all_v @ n2
            # Since n1 = n0 + n2, a regular hexagon centered at c with apothem A satisfies
            # c.n0 in [max(p0)-A, min(p0)+A], c.n2 in [max(p2)-A, min(p2)+A], c.n0+c.n2 in [max(p1)-A, min(p1)+A]
            # Feasibility requires: max(p0)+max(p2)-2A <= min(p1)+A  AND  max(p1)-A <= min(p0)+min(p2)+2A
            A = max(
                (float(np.max(p0)) - float(np.min(p0))) / 2.0,
                (float(np.max(p1)) - float(np.min(p1))) / 2.0,
                (float(np.max(p2)) - float(np.min(p2))) / 2.0,
                (float(np.max(p0)) + float(np.max(p2)) - float(np.min(p1))) / 3.0,
                (float(np.max(p1)) - float(np.min(p0)) - float(np.min(p2))) / 3.0,
            )
            R_exact = A * 2.0 / math.sqrt(3.0)
            if R_exact < best_R:
                best_R = R_exact
        tight_info = f"outer_R={best_R:.5f}"
        return float(10.0 / max(best_R, 1e-9)), tight_info

    elif tname in ("ae_max_min_ratio_2d", "ae_max_min_ratio_3d"):
        dim = 2 if tname.endswith("2d") else 3
        pts = np.asarray(out, dtype=np.float64)
        if pts.shape != (n_val, dim) or not np.all(np.isfinite(pts)):
            raise ValueError(f"Expected ({n_val},{dim}), got {pts.shape}")
        dists = pdist(pts)
        dmin, dmax = float(np.min(dists)), float(np.max(dists))
        if dmin <= 1e-12 or dmax <= 1e-12:
            raise ValueError("Coincident points")
        tight_info = f"ratio={dmax/dmin:.5f}, dmin={dmin:.4f}, dmax={dmax:.4f}"
        return float(dmin / dmax), tight_info

    elif tname == "ae_sums_and_differences":
        u = sorted(set(int(x) for x in out))
        if len(u) < 2 or u[0] < 0 or 0 not in u or u[-1] > n_val:
            raise ValueError(f"Need >=2 non-negative ints containing 0 with max <= {n_val}")
        sums = {a + b for a in u for b in u}
        diffs = {a - b for a in u for b in u}
        c6 = 1.0 + math.log(len(diffs) / len(sums)) / math.log(2.0 * u[-1] + 1.0)
        tight_info = f"|U|={len(u)}, |U+U|={len(sums)}, |U-U|={len(diffs)}, max={u[-1]}, c6={c6:.5f}"
        return float(max(0.0, c6)), tight_info

    elif tname == "ae_uncertainty_hermite":
        cs = [float(x) for x in out]
        if len(cs) != n_val or not all(math.isfinite(x) for x in cs):
            raise ValueError(f"Expected {n_val} finite coefficients")
        if cs[-1] <= 1e-12:
            raise ValueError("Leading Hermite coefficient c_{k-1} must be > 0")
        # Build Hermite polynomial in t = sqrt(2*pi)*x: sum c_j H_{4j}(t)
        h_coeffs = np.zeros(4 * (n_val - 1) + 1, dtype=np.float64)
        for j, cj in enumerate(cs):
            h_coeffs[4 * j] = cj
        p0 = float(nph.hermval(0.0, h_coeffs))
        if p0 > 1e-9:
            raise ValueError(f"P(0)={p0:.3e} must be <= 0")
        roots = nph.hermroots(h_coeffs)
        real_pos = sorted([float(rt.real) for rt in roots if abs(rt.imag) < 1e-7 and rt.real > 1e-7])
        if not real_pos:
            raise ValueError("No positive real root found")
        t_last = real_pos[-1]
        # Verify strictly non-negative for all t > t_last
        grid = np.linspace(t_last + 1e-4, t_last + 10.0, 2000)
        if float(np.min(nph.hermval(grid, h_coeffs))) < -1e-7:
            raise ValueError("Polynomial turns negative past last root")
        r_sq = (t_last * t_last) / (2.0 * math.pi)
        tight_info = f"r^2={r_sq:.6f}, P(0)={p0:.2e}, n_pos_roots={len(real_pos)}"
        return float(1.0 / max(r_sq, 1e-9)), tight_info

    elif tname == "ae_kissing_9d":
        arr = np.asarray(out, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != n_val or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected (M,{n_val}) array")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Zero vector in kissing set")
        u = arr / norms
        gram = u @ u.T
        np.fill_diagonal(gram, -1.0)
        max_ip = float(np.max(gram))
        if max_ip > 0.5 + 1e-6:
            raise ValueError(f"Max inner product {max_ip:.6f} > 0.5")
        margin = max(0.0, 0.5 - max_ip)
        tight_info = f"M={len(u)}, max_inner_prod={max_ip:.6f}"
        return float(len(u) + 0.01 * margin), tight_info

    elif tname == "ae_cap_set_f3_6":
        arr = np.asarray(out, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != n_val or arr.shape[0] < 1:
            raise ValueError(f"Expected (M,{n_val}) integer array")
        if np.any((arr < 0) | (arr > 2)):
            raise ValueError("Entries must be in {0,1,2}")
        rows = [tuple(int(x) for x in r) for r in arr]
        if len(set(rows)) != len(rows):
            raise ValueError("Duplicate vectors in cap set")
        row_set = set(rows)
        m = len(rows)
        # Verify zero 3-term APs: for distinct a, b, -(a+b) mod 3 cannot be in set (unless == a or b, impossible since a!=b)
        for i in range(m):
            a = rows[i]
            for j in range(i + 1, m):
                b = rows[j]
                c = tuple((-(a[k] + b[k])) % 3 for k in range(n_val))
                if c in row_set:
                    raise ValueError(f"3-AP violation: {a}, {b}, {c}")
        tight_info = f"|S|={m} in F_3^{n_val}"
        return float(m), tight_info

    elif tname == "ae_extremal_girth5":
        adj = [set() for _ in range(n_val)]
        edges = set()
        for e in out:
            u, v = int(e[0]), int(e[1])
            if u == v or not (0 <= u < n_val and 0 <= v < n_val):
                raise ValueError(f"Invalid edge ({u},{v})")
            if u > v: u, v = v, u
            if (u, v) in edges: continue
            edges.add((u, v))
            adj[u].add(v); adj[v].add(u)
        # Check zero C3 (no edge between neighbors) and zero C4 (any two vertices share <=1 neighbor)
        for u in range(n_val):
            nu = adj[u]
            for v in nu:
                if nu & adj[v]:
                    raise ValueError(f"Triangle (C3) containing edge ({u},{v})")
        for u in range(n_val):
            nu = adj[u]
            for v in range(u + 1, n_val):
                if len(nu & adj[v]) >= 2:
                    raise ValueError(f"4-cycle (C4) between vertices {u} and {v}")
        degs = [len(a) for a in adj]
        tight_info = f"|E|={len(edges)}, min_deg={min(degs)}, max_deg={max(degs)}"
        return float(len(edges)), tight_info
    else:
        raise ValueError(f"Unknown task {tname}")

try:
    t0 = time.perf_counter()
    dev_out = call_construct(dev_n, 42)
    dev_dt = time.perf_counter() - t0
    dev_sc, tight_info = verify_and_score(task_name, dev_out, dev_n)
    ood_sc = 0.0
    if eval_sealed:
        ood_out = call_construct(ood_n, 2026)
        ood_sc, _ = verify_and_score(task_name, ood_out, ood_n)

    probe_txt = ""
    if probe_mode == "runtime_budget_probe":
        rem = max(0.0, 6.0 - dev_dt)
        probe_txt = f"[SEARCH BUDGET PROBE] dev_runtime={dev_dt:.2f}s / 6.0s budget (unused={100*rem/6.0:.0f}%). " + (
            "Large unused compute budget! Add multistart basin-hopping / SA / L-BFGS iterations inside construct() up to ~4.5s!"
            if dev_dt < 2.5 else "Good compute utilization; focus on faster vectorized/exact inner updates."
        )
    elif probe_mode == "tight_constraint_probe":
        probe_txt = f"[TIGHT CONSTRAINT & GEOMETRY PROBE] dev_score={dev_sc:.6f} | {tight_info}"
    elif probe_mode == "stability_repro_probe":
        try:
            out2 = call_construct(dev_n, 123)
            sc2, _ = verify_and_score(task_name, out2, dev_n)
            probe_txt = f"[MULTI-SEED STABILITY PROBE] seed42={dev_sc:.6f}, seed123={sc2:.6f}, delta={sc2-dev_sc:+.6f} (checks algorithmic robustness vs lucky seed)."
        except Exception as e2:
            probe_txt = f"[MULTI-SEED STABILITY PROBE] FAILED on alternate dev seed=123: {e2}"

    print(json.dumps({"valid": True, "dev_score": dev_sc, "ood_score": ood_sc, "dev_elapsed_s": dev_dt, "error": "", "probe_text": probe_txt}))
except Exception as exc:
    fail(f"{type(exc).__name__}: {exc}")
'''


def evaluate_alphaevolve(task_name: str, code: str, eval_sealed: bool = False, probe_mode: str = "", timeout_s: float = 12.0) -> AEEvalResult:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return AEEvalResult(valid=False, dev_score=0.0, error=f"SyntaxError: {exc}")

    spec = AE_SPECS[task_name]
    payload = {
        "task_name": task_name,
        "code": code,
        "dev_n": spec.dev_n,
        "ood_n": spec.ood_n,
        "eval_sealed": eval_sealed,
        "probe_mode": probe_mode,
    }
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    try:
        p = subprocess.run(
            [sys.executable, "-c", _AE_WORKER],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_s if not eval_sealed else timeout_s * 2.0,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return AEEvalResult(valid=False, dev_score=0.0, error=f"Timeout (>{timeout_s:.0f}s)")

    if p.returncode != 0 or not p.stdout.strip():
        return AEEvalResult(valid=False, dev_score=0.0, error=f"Subprocess failed (rc={p.returncode}): {p.stderr[-220:]}")

    try:
        d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return AEEvalResult(valid=False, dev_score=0.0, error=f"JSON parse error: {exc}")

    return AEEvalResult(
        valid=bool(d.get("valid", False)),
        dev_score=float(d.get("dev_score", 0.0)),
        ood_score=float(d.get("ood_score", 0.0)),
        dev_elapsed_s=float(d.get("dev_elapsed_s", 0.0)),
        error=str(d.get("error", "")),
        probe_text=str(d.get("probe_text", "")),
    )
