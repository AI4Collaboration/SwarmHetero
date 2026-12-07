"""Subprocess-isolated BFGS equation evaluator and asymmetric H3 scientific diagnostic probes."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from swarm_diversity.srbench.data import SRDataset

MAX_NPARAMS = 10

_FORBIDDEN_IMPORTS = {
    "sklearn", "scikit_learn", "torch", "tensorflow", "xgboost", "lightgbm",
    "catboost", "scipy.interpolate", "os", "sys", "subprocess", "pathlib",
    "pickle", "socket", "urllib", "http", "requests",
}


@dataclass
class SREvalResult:
    valid: bool
    train_nmse: float | None
    train_r2: float | None
    train_skill: float  # log10(1 / clip(nmse, 1e-12, 1.0)); 0.0 for invalid/worse-than-mean
    id_nmse: float | None = None
    id_r2: float | None = None
    id_skill: float = 0.0
    id_acc01: float = 0.0
    ood_nmse: float | None = None
    ood_r2: float | None = None
    ood_skill: float = 0.0
    ood_acc01: float = 0.0
    n_params_used: int = 0
    ast_ops: int = 0
    fitted_params: list[float] | None = None
    error: str = ""
    probe_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def nmse_to_skill(nmse: float | None) -> float:
    """Continuous log-scale skill score: log10(1 / clip(NMSE, 1e-12, 1.0)).

    0.0 = mean baseline (NMSE >= 1.0) or invalid;
    1.0 = NMSE 0.10 (R^2 = 0.90);
    2.0 = NMSE 0.01 (R^2 = 0.99);
    4.0 = NMSE 1e-4;
    6.0 = NMSE 1e-6 (near-exact scientific law recovery).
    """
    if nmse is None or not math.isfinite(nmse) or nmse >= 1.0:
        return 0.0
    return float(math.log10(1.0 / max(nmse, 1e-12)))


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if "def equation" in b:
                return b.strip()
        return max(blocks, key=len).strip()
    if "def equation" in text:
        idx = text.find("def equation")
        return text[idx:].strip()
    return text.strip()


def check_equation_safety(code: str) -> tuple[bool, int, str]:
    """Ensure candidate is a pure symbolic NumPy math function (no ML black-boxes or I/O)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, 0, f"SyntaxError: {exc}"

    has_eq = False
    op_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "equation":
            has_eq = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name in _FORBIDDEN_IMPORTS or root in _FORBIDDEN_IMPORTS:
                    return False, 0, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod in _FORBIDDEN_IMPORTS or root in _FORBIDDEN_IMPORTS:
                return False, 0, f"Forbidden import from: {mod}"
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call)):
            op_count += 1
        elif isinstance(node, ast.Name) and node.id in {"open", "eval", "exec", "__import__"}:
            return False, 0, f"Forbidden builtin: {node.id}"

    if not has_eq:
        return False, 0, "Missing `def equation(...)` function definition"
    if op_count > 120:
        return False, op_count, f"Equation too complex ({op_count} AST ops > 120 parsimony limit)"
    return True, op_count, ""


_WORKER_SCRIPT = r'''
import inspect, json, math, sys, warnings
import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

payload = json.loads(sys.stdin.read())
code = payload["code"]
data_path = payload["data_path"]
eval_sealed = payload["eval_sealed"]
probe_mode = payload.get("probe_mode", "")
max_nparams = int(payload.get("max_nparams", 10))

npz = np.load(data_path)
X_train = npz["X_train"]
y_train = npz["y_train"]
X_id = npz["X_id"]
y_id = npz["y_id"]
X_ood = npz["X_ood"]
y_ood = npz["y_ood"]
feat_names = payload["feature_names"]

ns = {"np": np, "numpy": np, "math": math}
try:
    exec(code, ns)
    fn = ns["equation"]
except Exception as e:
    print(json.dumps({"valid": False, "error": f"ExecError: {type(e).__name__}: {str(e)[:200]}"}))
    sys.exit(0)

# Support both `def equation(X, params)` and `def equation(x0, x1, ..., params)`
sig = inspect.signature(fn)
n_args = len([p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
D = X_train.shape[1]

def call_eq(X_mat, params):
    if n_args == 2:
        out = fn(X_mat, params)
    elif n_args == D + 1:
        cols = [X_mat[:, j] for j in range(D)]
        out = fn(*cols, params)
    else:
        try:
            out = fn(X_mat, params)
        except TypeError:
            cols = [X_mat[:, j] for j in range(D)]
            out = fn(*cols, params)
    arr = np.asarray(out, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(len(X_mat), float(arr), dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape[0] != len(X_mat):
        raise ValueError(f"Output shape {arr.shape} != ({len(X_mat)},)")
    return arr

def fit_params(X_fit, y_fit):
    y_var = float(np.var(y_fit)) + 1e-12
    def loss_fn(p):
        try:
            yp = call_eq(X_fit, p)
            if not np.all(np.isfinite(yp)):
                return 1e18
            diff = yp - y_fit
            mse = float(np.mean(diff * diff))
            if not math.isfinite(mse):
                return 1e18
            return mse
        except Exception:
            return 1e18

    # Official LLM-SR start [1.0]*10 + secondary small-scale start for stability
    starts = [
        np.ones(max_nparams, dtype=np.float64),
        np.linspace(0.5, -0.5, max_nparams, dtype=np.float64),
    ]
    best_p = None
    best_loss = float("inf")
    # Quick probe to check valid output
    try:
        test_y = call_eq(X_fit, starts[0])
        if not np.all(np.isfinite(test_y)):
            test_y = call_eq(X_fit, starts[1])
            if not np.all(np.isfinite(test_y)):
                return None, float("inf"), "Non-finite initial output"
    except Exception as e:
        return None, float("inf"), f"RuntimeError: {type(e).__name__}: {str(e)[:200]}"

    for s in starts:
        for meth in ("BFGS", "L-BFGS-B"):
            try:
                res = minimize(loss_fn, s, method=meth, options={"maxiter": 200})
                if math.isfinite(res.fun) and res.fun < best_loss:
                    yp = call_eq(X_fit, res.x)
                    if np.all(np.isfinite(yp)):
                        best_loss = float(res.fun)
                        best_p = np.asarray(res.x, dtype=np.float64)
                if best_loss / y_var < 1e-8:
                    break
            except Exception:
                continue
        if best_loss / y_var < 1e-8:
            break
    if best_p is None:
        return None, float("inf"), "Optimization diverged (NaN/Inf)"
    return best_p, best_loss, ""

best_p, best_loss, err = fit_params(X_train, y_train)
if best_p is None:
    print(json.dumps({"valid": False, "error": err}))
    sys.exit(0)

def compute_metrics(X_ev, y_ev, p):
    try:
        yp = call_eq(X_ev, p)
        if not np.all(np.isfinite(yp)):
            return {"nmse": None, "r2": None, "acc01": 0.0}
        var = float(np.var(y_ev))
        mse = float(np.mean((y_ev - yp) ** 2))
        nmse = mse / var if var > 1e-18 else mse
        if not math.isfinite(nmse):
            return {"nmse": None, "r2": None, "acc01": 0.0}
        r2 = 1.0 - nmse
        rel = np.abs(yp - y_ev) / np.maximum(np.abs(y_ev), 1e-8)
        acc01 = float(np.mean(rel <= 0.10))
        return {"nmse": float(nmse), "r2": float(r2), "acc01": acc01}
    except Exception:
        return {"nmse": None, "r2": None, "acc01": 0.0}

tr_m = compute_metrics(X_train, y_train, best_p)
if tr_m["nmse"] is None:
    print(json.dumps({"valid": False, "error": "Non-finite train metrics"}))
    sys.exit(0)

# Estimate number of active parameters by checking sensitivity to small perturbation
n_used = 0
base_pred = call_eq(X_train, best_p)
for k in range(max_nparams):
    p2 = best_p.copy()
    p2[k] += 1e-3
    try:
        if float(np.max(np.abs(call_eq(X_train, p2) - base_pred))) > 1e-12:
            n_used += 1
    except Exception:
        n_used += 1

probe_text = ""
if probe_mode == "residual_probe":
    resid = y_train - base_pred
    r_std = float(np.std(resid)) + 1e-12
    lines = [f"[RESIDUAL CORRELATION PROBE on train | resid_std={r_std:.4g}, max_abs_resid={float(np.max(np.abs(resid))):.4g}]"]
    cands = []
    for j in range(D):
        xj = X_train[:, j]
        nm = feat_names[j]
        for label, vec in [
            (nm, xj),
            (f"{nm}^2", xj * xj),
            (f"1/(|{nm}|+1)", 1.0 / (np.abs(xj) + 1.0)),
            (f"sin({nm})", np.sin(xj)),
            (f"cos({nm})", np.cos(xj)),
            (f"log(|{nm}|+1)", np.log(np.abs(xj) + 1.0)),
            (f"exp(-|{nm}|)", np.exp(-np.clip(np.abs(xj), 0, 20))),
        ]:
            v_std = float(np.std(vec))
            if v_std > 1e-12 and np.all(np.isfinite(vec)):
                corr = float(np.corrcoef(resid, vec)[0, 1])
                if math.isfinite(corr):
                    cands.append((abs(corr), corr, label))
    # Pairwise products (up to first 6 features)
    d_pair = min(D, 6)
    for i in range(d_pair):
        for j in range(i + 1, d_pair):
            vec = X_train[:, i] * X_train[:, j]
            if float(np.std(vec)) > 1e-12:
                corr = float(np.corrcoef(resid, vec)[0, 1])
                if math.isfinite(corr):
                    cands.append((abs(corr), corr, f"{feat_names[i]}*{feat_names[j]}"))
    cands.sort(reverse=True)
    lines.append("Top basis functions correlated with remaining error (y - y_hat):")
    for _, corr, label in cands[:8]:
        lines.append(f"  corr(resid, {label:18s}) = {corr:+.3f}")
    # Worst-error regions
    worst_idx = np.argsort(np.abs(resid))[-3:][::-1]
    lines.append("Worst 3 train residual points:")
    for wi in worst_idx:
        xv = ", ".join(f"{feat_names[j]}={X_train[wi, j]:.3g}" for j in range(min(D, 5)))
        lines.append(f"  ({xv}) -> y={y_train[wi]:.4g}, y_hat={base_pred[wi]:.4g}, err={resid[wi]:+.4g}")
    probe_text = "\n".join(lines)

elif probe_mode == "extrapolation_audit":
    # Internal train core-vs-tail audit (ZERO leakage from id_test or ood_test!)
    med = np.median(X_train, axis=0)
    sc = np.std(X_train, axis=0) + 1e-8
    rad = np.linalg.norm((X_train - med) / sc, axis=1)
    order = np.argsort(rad)
    n_tail = max(12, int(round(0.20 * len(y_train))))
    core_idx, tail_idx = order[:-n_tail], order[-n_tail:]
    p_core, _, err_c = fit_params(X_train[core_idx], y_train[core_idx])
    lines = ["[INTERNAL BOUNDARY-EXTRAPOLATION & CONDITIONING AUDIT (train core 80% -> train outer shell 20%)]"]
    if p_core is not None:
        m_core = compute_metrics(X_train[core_idx], y_train[core_idx], p_core)
        m_tail = compute_metrics(X_train[tail_idx], y_train[tail_idx], p_core)
        c_nmse = m_core["nmse"]
        t_nmse = m_tail["nmse"]
        ratio = (t_nmse / max(c_nmse, 1e-12)) if (c_nmse is not None and t_nmse is not None) else float("inf")
        lines.append(f"  core_80%_NMSE = {c_nmse:.4e} | outer_20%_shell_NMSE = {t_nmse if t_nmse is not None else 'NaN'}")
        lines.append(f"  boundary_drift_ratio (outer/core) = {ratio:.2f}x  (ideal <= 2.0x; >5x signals overfitting/extrapolation blowup!)")
    else:
        lines.append(f"  core_80% refit failed: {err_c}")
    # Check 1.5x extrapolated synthetic grid stability (strictly from train min/max)
    lo = np.min(X_train, axis=0)
    hi = np.max(X_train, axis=0)
    span = hi - lo
    X_syn = np.vstack([lo - 0.25 * span, hi + 0.25 * span, lo - 0.5 * span, hi + 0.5 * span])
    try:
        y_syn = call_eq(X_syn, best_p)
        ok_syn = bool(np.all(np.isfinite(y_syn)))
        y_scale = float(np.max(np.abs(y_train))) + 1e-8
        max_ratio = float(np.max(np.abs(y_syn)) / y_scale) if ok_syn else float("inf")
        lines.append(f"  1.5x_range_stability: finite={ok_syn}, max|y_extrap|/max|y_train|={max_ratio:.2f}x")
    except Exception as e:
        lines.append(f"  1.5x_range_stability: FAILED ({type(e).__name__}: {e})")
    lines.append(f"  active_params={n_used}/{max_nparams}, max|param|={float(np.max(np.abs(best_p[:max(n_used,1)]))):.4g}")
    probe_text = "\n".join(lines)

out = {
    "valid": True,
    "train_nmse": tr_m["nmse"],
    "train_r2": tr_m["r2"],
    "n_params_used": n_used,
    "fitted_params": [round(float(v), 6) for v in best_p],
    "probe_text": probe_text,
}
if eval_sealed:
    id_m = compute_metrics(X_id, y_id, best_p)
    ood_m = compute_metrics(X_ood, y_ood, best_p)
    out["id_nmse"] = id_m["nmse"]
    out["id_r2"] = id_m["r2"]
    out["id_acc01"] = id_m["acc01"]
    out["ood_nmse"] = ood_m["nmse"]
    out["ood_r2"] = ood_m["r2"]
    out["ood_acc01"] = ood_m["acc01"]
print(json.dumps(out))
'''


class SREvaluator:
    """Thread-safe subprocess evaluator for a single SRBench / LLM-SR dataset."""

    def __init__(self, ds: SRDataset, timeout_s: float = 12.0) -> None:
        self.ds = ds
        self.timeout_s = timeout_s
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"sr_{ds.spec.name}_")
        self._data_path = Path(self._tmpdir.name) / "data.npz"
        np.savez(
            self._data_path,
            X_train=ds.X_train,
            y_train=ds.y_train,
            X_id=ds.X_id,
            y_id=ds.y_id,
            X_ood=ds.X_ood,
            y_ood=ds.y_ood,
        )

    def close(self) -> None:
        self._tmpdir.cleanup()

    def build_dataset_summary(self) -> str:
        """Standard H0 dataset summary computed strictly on train."""
        X, y = self.ds.X_train, self.ds.y_train
        lines = [
            f"Task: {self.ds.spec.name} ({self.ds.spec.domain})",
            f"Description: {self.ds.spec.description}",
            f"Target variable: `{self.ds.target_name}` (n_train={len(y)}, min={y.min():.4g}, median={np.median(y):.4g}, max={y.max():.4g}, std={y.std():.4g})",
            f"Input features (D={X.shape[1]}): {self.ds.feature_names}",
        ]
        for j, nm in enumerate(self.ds.feature_names):
            col = X[:, j]
            lines.append(
                f"  - X[:, {j}] `{nm}`: min={col.min():.4g}, median={np.median(col):.4g}, max={col.max():.4g}, std={col.std():.4g}"
            )
        lines.append("Sample train observations (first 6 rows):")
        for i in range(min(6, len(y))):
            fv = ", ".join(f"{self.ds.feature_names[j]}={X[i, j]:.4g}" for j in range(X.shape[1]))
            lines.append(f"  ({fv}) -> {self.ds.target_name}={y[i]:.5g}")
        return "\n".join(lines)

    def build_asymptotic_probe(self) -> str:
        """H3 Agent 0 diagnostic tool: monotonicity, log-log elasticity, curvature & oscillation probe on train."""
        from scipy.stats import spearmanr

        X, y = self.ds.X_train, self.ds.y_train
        lines = ["[ASYMPTOTIC, MONOTONICITY & SCALING PROBE on train]"]
        for j, nm in enumerate(self.ds.feature_names):
            col = X[:, j]
            rho, _ = spearmanr(col, y)
            rho = 0.0 if not math.isfinite(rho) else float(rho)
            # Quartile mean y trend to detect U-shape / saturation / oscillation
            qs = np.quantile(col, [0.0, 0.25, 0.5, 0.75, 1.0])
            q_means = []
            for k in range(4):
                mask = (col >= qs[k]) & (col <= qs[k + 1] if k == 3 else col < qs[k + 1])
                q_means.append(float(np.mean(y[mask])) if np.any(mask) else float("nan"))
            # Log-log elasticity if positive
            elast_str = "n/a"
            pos = (col > 1e-8) & (y > 1e-8)
            if int(np.sum(pos)) >= 20:
                lx, ly = np.log(col[pos]), np.log(y[pos])
                if float(np.std(lx)) > 1e-8:
                    slope = float(np.polyfit(lx, ly, 1)[0])
                    elast_str = f"{slope:+.2f}"
            qm_str = " -> ".join(f"{v:.3g}" for v in q_means)
            lines.append(
                f"  {nm:16s}: spearman={rho:+.3f} | log-log_slope={elast_str:6s} | quartile_mean(y)=[{qm_str}]"
            )
        # Check target symmetry / sign
        n_pos = int(np.sum(y > 0))
        n_neg = int(np.sum(y < 0))
        lines.append(f"  target sign breakdown: positive={n_pos}, negative={n_neg}, skew_ratio={float(np.mean(y))/(float(np.std(y))+1e-12):+.2f}")
        return "\n".join(lines)

    def evaluate(
        self,
        code: str,
        eval_sealed: bool = False,
        probe_mode: str = "",
    ) -> SREvalResult:
        ok, ops, err = check_equation_safety(code)
        if not ok:
            return SREvalResult(valid=False, train_nmse=None, train_r2=None, train_skill=0.0, ast_ops=ops, error=err)

        payload = {
            "code": code,
            "data_path": str(self._data_path),
            "eval_sealed": eval_sealed,
            "probe_mode": probe_mode,
            "max_nparams": MAX_NPARAMS,
            "feature_names": self.ds.feature_names,
        }
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _WORKER_SCRIPT],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return SREvalResult(
                valid=False, train_nmse=None, train_r2=None, train_skill=0.0, ast_ops=ops,
                error=f"Timeout ({self.timeout_s:.1f}s) during BFGS parameter fitting",
            )

        if proc.returncode != 0 or not proc.stdout.strip():
            return SREvalResult(
                valid=False, train_nmse=None, train_r2=None, train_skill=0.0, ast_ops=ops,
                error=f"Subprocess failed (rc={proc.returncode}): {proc.stderr[-220:]}",
            )

        try:
            d = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            return SREvalResult(
                valid=False, train_nmse=None, train_r2=None, train_skill=0.0, ast_ops=ops,
                error=f"JSON parse error: {exc}",
            )

        if not d.get("valid"):
            return SREvalResult(
                valid=False, train_nmse=None, train_r2=None, train_skill=0.0, ast_ops=ops,
                error=str(d.get("error", "Invalid equation")),
            )

        tr_nmse = d.get("train_nmse")
        id_nmse = d.get("id_nmse")
        ood_nmse = d.get("ood_nmse")
        return SREvalResult(
            valid=True,
            train_nmse=tr_nmse,
            train_r2=d.get("train_r2"),
            train_skill=nmse_to_skill(tr_nmse),
            id_nmse=id_nmse,
            id_r2=d.get("id_r2"),
            id_skill=nmse_to_skill(id_nmse) if eval_sealed else 0.0,
            id_acc01=float(d.get("id_acc01", 0.0)),
            ood_nmse=ood_nmse,
            ood_r2=d.get("ood_r2"),
            ood_skill=nmse_to_skill(ood_nmse) if eval_sealed else 0.0,
            ood_acc01=float(d.get("ood_acc01", 0.0)),
            n_params_used=int(d.get("n_params_used", 0)),
            ast_ops=ops,
            fitted_params=d.get("fitted_params"),
            probe_text=str(d.get("probe_text", "")),
        )
