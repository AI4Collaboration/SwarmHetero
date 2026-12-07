"""Quantitative capability, generalization, and realized diversity metrics.

Implements:
- AlgoTune harmonic mean speedup (Smith 1988; Eeckhout 2024; Press et al. 2025)
  and geometric mean log-speedup.
- Label-free Effective Channel Count K* = 2^{H(rho)} (Yang et al., 2026, arXiv:2602.03794)
  over both AST structural embeddings and strategy-text TF-IDF embeddings,
  decomposed into valid (K*_valid) and invalid (K*_invalid) trajectories.
- Algorithmic paradigm fingerprint entropy H_paradigm.
- Paired bootstrap 95% CIs and Wilcoxon signed-rank significance tests.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy import stats


def harmonic_mean(values: Sequence[float]) -> float:
    vals = [max(float(v), 1e-9) for v in values]
    if not vals:
        return 1.0
    return float(len(vals) / sum(1.0 / v for v in vals))


def geometric_mean(values: Sequence[float]) -> float:
    vals = [max(float(v), 1e-9) for v in values]
    if not vals:
        return 1.0
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))


def shannon_entropy_bits(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    h = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            h -= p * math.log2(p)
    return float(h)


def extract_ast_features(code: str, cython_code: str = "") -> Counter[str]:
    """Structural AST + API-call feature bag robust to cosmetic variable renaming."""
    feats: Counter[str] = Counter()
    if code.strip():
        try:
            tree = ast.parse(code)
            node_types: list[str] = []
            for node in ast.walk(tree):
                ntype = type(node).__name__
                node_types.append(ntype)
                feats[f"NODE:{ntype}"] += 1
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        feats[f"IMP:{alias.name.split('.')[0]}"] += 3
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").split(".")[0]
                    if mod:
                        feats[f"IMP:{mod}"] += 3
                    for alias in node.names:
                        feats[f"SYM:{mod}.{alias.name}"] += 2
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        feats[f"CALL:.{node.func.attr}"] += 2
                    elif isinstance(node.func, ast.Name):
                        feats[f"CALL:{node.func.id}"] += 2
                elif isinstance(node, ast.Attribute):
                    feats[f"ATTR:{node.attr}"] += 1
            # Parent-child structural edges (captures control-flow structure)
            for parent in ast.walk(tree):
                p_name = type(parent).__name__
                for child in ast.iter_child_nodes(parent):
                    feats[f"EDGE:{p_name}->{type(child).__name__}"] += 1
        except SyntaxError:
            # Fallback to token bigrams if code failed syntax parse
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)
            for t in toks[:300]:
                feats[f"TOK:{t}"] += 1

    if cython_code.strip():
        feats["CYTHON:USED"] += 5
        for kw in ("cdef", "cpdef", "nogil", "libcpp", "vector", "unordered_map", "int64_t", "uint64_t", "double*", "malloc", "memcpy", "prange"):
            cnt = len(re.findall(rf"\b{re.escape(kw)}\b", cython_code))
            if cnt:
                feats[f"CYKW:{kw}"] += cnt * 2
    return feats


def extract_text_features(text: str) -> Counter[str]:
    """Word + bigram bag for strategy/rationale diversity."""
    toks = re.findall(r"[a-z][a-z0-9_]{1,}", text.lower())
    stop = {"the", "and", "for", "with", "that", "this", "from", "will", "into", "using", "use", "code", "solver", "solve", "problem", "python"}
    toks = [t for t in toks if t not in stop]
    feats: Counter[str] = Counter(toks)
    for a, b in zip(toks, toks[1:]):
        feats[f"{a}_{b}"] += 1
    return feats


def effective_channel_count(feature_bags: Sequence[Counter[str]]) -> tuple[float, float]:
    """Compute K* = 2^{H(rho)} (Yang et al., 2026) and mean pairwise cosine similarity.

    Returns (K_star, mean_pairwise_cosine).
    """
    n = len(feature_bags)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 1.0, 1.0

    # TF-IDF weighted normalized matrix M (n x d)
    df: Counter[str] = Counter()
    for bag in feature_bags:
        for k in bag.keys():
            df[k] += 1
    vocab = sorted(df.keys())
    if not vocab:
        return 1.0, 1.0
    idx = {k: i for i, k in enumerate(vocab)}
    M = np.zeros((n, len(vocab)), dtype=np.float64)
    for r, bag in enumerate(feature_bags):
        for k, v in bag.items():
            # Smooth sublinear TF * smooth IDF
            tf = 1.0 + math.log(max(v, 1))
            idf = 1.0 + math.log((1.0 + n) / (1.0 + df[k]))
            M[r, idx[k]] = tf * idf
        norm = np.linalg.norm(M[r])
        if norm > 1e-12:
            M[r] /= norm
        else:
            M[r, 0] = 1.0

    G = M @ M.T
    G = 0.5 * (G + G.T)
    tr = float(np.trace(G))
    if tr <= 1e-12:
        return 1.0, 1.0

    rho = G / tr
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = np.clip(eigvals, 0.0, 1.0)
    eigvals = eigvals[eigvals > 1e-12]
    H_bits = float(-np.sum(eigvals * np.log2(eigvals)))
    k_star = float(2.0 ** H_bits)

    # Mean pairwise off-diagonal cosine similarity
    off_diag = (np.sum(G) - tr) / (n * (n - 1))
    return k_star, float(off_diag)


def classify_paradigm_tags(code: str, cython_code: str = "") -> tuple[str, ...]:
    """Identify high-level optimization paradigms used in a candidate solver."""
    tags: list[str] = []
    full = code + "\n" + cython_code
    if cython_code.strip() or "cython" in code.lower() or "_fast_ext" in code:
        tags.append("cython_native")
    if "numba" in code or "@njit" in code or "@jit" in code:
        tags.append("numba_jit")
    if "ctypes" in code or "gcc" in code or "g++" in code:
        tags.append("ctypes_c")
    if "highspy" in code or "HiGHS" in code:
        tags.append("highs_solver")
    if "ortools" in code or "cp_model" in code:
        tags.append("ortools")
    if "pysat" in code:
        tags.append("pysat")
    if "cvxpy" in code:
        tags.append("cvxpy")
    if "scipy.sparse" in code or "csgraph" in code:
        tags.append("scipy_sparse")
    if any(k in code for k in ("solve_discrete_are", "solve_continuous_are", "scipy.linalg", "cholesky", "eigh", "svd", "eigsh", "linprog", "milp")):
        tags.append("scipy_linalg_opt")
    if "scipy.integrate" in code or "solve_ivp" in code:
        tags.append("scipy_ode")
    if "networkx" in code:
        tags.append("networkx")
    if any(k in full.lower() for k in ("bitmask", "bitset", "1 <<", "<< ", "bit_count", "dsatur", "tomita", "bron_kerbosch", "weisfeiler", "tarjan", "khachiyan", "frank_wolfe", "wolfe", "rosenbrock", "radau", "bdf", "newton", "bisect", "branch")):
        tags.append("custom_algo")
    if not tags:
        tags.append("numpy_python")
    return tuple(sorted(set(tags)))


def compute_swarm_diversity_metrics(steps: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute realized diversity metrics over a swarm's trajectory steps on a task.

    For topologies with natural-language discussion turns (`step_type == 'discussion'`),
    AST/code diversity and valid_rate are computed strictly over code-submission steps,
    while idea diversity covers all turns (code + discussion).
    """
    code_steps = [s for s in steps if s.get("step_type", "code") == "code"]
    all_ast = [extract_ast_features(s.get("solver_code", ""), s.get("cython_code", "")) for s in code_steps]
    valid_ast = [
        extract_ast_features(s.get("solver_code", ""), s.get("cython_code", ""))
        for s in code_steps
        if s.get("dev_valid")
    ]
    invalid_ast = [
        extract_ast_features(s.get("solver_code", ""), s.get("cython_code", ""))
        for s in code_steps
        if not s.get("dev_valid")
    ]
    all_idea = [
        extract_text_features(
            s.get("discussion_text", "")
            + " "
            + s.get("strategy_note", "")
            + " "
            + s.get("solver_code", "")[:400]
        )
        for s in steps
    ]

    k_ast_all, cos_ast_all = effective_channel_count(all_ast)
    k_ast_valid, cos_ast_valid = effective_channel_count(valid_ast) if valid_ast else (0.0, 0.0)
    k_ast_invalid, _ = effective_channel_count(invalid_ast) if invalid_ast else (0.0, 0.0)
    k_idea_all, cos_idea_all = effective_channel_count(all_idea)

    paradigm_profiles = [
        "+".join(classify_paradigm_tags(s.get("solver_code", ""), s.get("cython_code", "")))
        for s in code_steps
        if s.get("dev_valid")
    ]
    h_paradigm = shannon_entropy_bits(paradigm_profiles)
    n_unique_paradigms = len(set(paradigm_profiles))

    return {
        "k_star_ast_all": k_ast_all,
        "k_star_ast_valid": k_ast_valid,
        "k_star_ast_invalid": k_ast_invalid,
        "k_star_valid_ratio": (k_ast_valid / max(k_ast_invalid, 1.0)) if k_ast_valid > 0 else 0.0,
        "mean_cos_ast_all": cos_ast_all,
        "mean_cos_ast_valid": cos_ast_valid,
        "k_star_idea_all": k_idea_all,
        "mean_cos_idea_all": cos_idea_all,
        "paradigm_entropy_bits": h_paradigm,
        "unique_valid_paradigms": float(n_unique_paradigms),
        "valid_rate": float(len(valid_ast) / max(len(code_steps), 1)),
        "code_steps": float(len(code_steps)),
        "discussion_steps": float(len(steps) - len(code_steps)),
    }


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    stat_fn=harmonic_mean,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for stat_fn(a) - stat_fn(b) and ratio stat_fn(a) / stat_fn(b)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert len(arr_a) == len(arr_b) and len(arr_a) > 0
    n = len(arr_a)
    rng = np.random.default_rng(seed)

    obs_a = stat_fn(arr_a)
    obs_b = stat_fn(arr_b)
    obs_diff = obs_a - obs_b
    obs_ratio = obs_a / max(obs_b, 1e-9)

    diffs = np.empty(n_boot, dtype=np.float64)
    ratios = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sa = stat_fn(arr_a[idx])
        sb = stat_fn(arr_b[idx])
        diffs[i] = sa - sb
        ratios[i] = sa / max(sb, 1e-9)

    # Wilcoxon on log-speedups (symmetric multiplicative scale)
    log_diff = np.log(np.maximum(arr_a, 1e-9)) - np.log(np.maximum(arr_b, 1e-9))
    if np.allclose(log_diff, 0.0):
        p_wilcoxon = 1.0
    else:
        try:
            _, p_wilcoxon = stats.wilcoxon(log_diff, alternative="two-sided", zero_method="wilcox")
            p_wilcoxon = float(p_wilcoxon)
        except Exception:
            p_wilcoxon = 1.0

    return {
        "stat_a": float(obs_a),
        "stat_b": float(obs_b),
        "diff": float(obs_diff),
        "diff_ci_lo": float(np.percentile(diffs, 2.5)),
        "diff_ci_hi": float(np.percentile(diffs, 97.5)),
        "ratio": float(obs_ratio),
        "ratio_ci_lo": float(np.percentile(ratios, 2.5)),
        "ratio_ci_hi": float(np.percentile(ratios, 97.5)),
        "p_wilcoxon": p_wilcoxon,
        "wins_a": int(np.sum(arr_a > arr_b * 1.02)),
        "wins_b": int(np.sum(arr_b > arr_a * 1.02)),
        "ties": int(n - np.sum(arr_a > arr_b * 1.02) - np.sum(arr_b > arr_a * 1.02)),
    }
