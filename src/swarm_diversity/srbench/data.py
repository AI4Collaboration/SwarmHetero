"""Dataset loader for the 24-task SRBench (NeurIPS 2021 D&B) + LLM-SR (ICLR 2025 Oral) suite.

Every task provides:
  - train: fitting & dev verification split
  - id_test: sealed in-distribution test split
  - ood_test: sealed out-of-distribution extrapolation split
"""

from __future__ import annotations

import gzip
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.linear_model import Ridge

CACHE_DIR = Path("/tmp/bmk_cache/srbench_llmsr")
LLMSR_LOCAL_CLONE = Path("/tmp/bmk_inspect/llm-sr-repo/data")
LLMSR_RAW_BASE = "https://raw.githubusercontent.com/deep-symbolic-mathematics/LLM-SR/main/data"
PMLB_RAW_BASE = "https://github.com/EpistasisLab/pmlb/raw/master/datasets"


@dataclass(frozen=True)
class SRTaskSpec:
    name: str
    stratum: Literal["LLM-SR (ICLR'25)", "SRBench Strogatz ODE", "SRBench Feynman Physics", "SRBench Real-World"]
    source: Literal["llmsr", "pmlb"]
    dataset_key: str
    domain: str
    anonymize_features: bool
    description: str


# 24 stratified high-headroom scientific equation discovery tasks (zero trivially-linear tasks).
SRBENCH_24_TASKS: list[SRTaskSpec] = [
    # --- Stratum 1: Official LLM-SR (ICLR 2025 Oral) — exact official train / test_id / test_ood ---
    SRTaskSpec(
        "llmsr_oscillator1", "LLM-SR (ICLR'25)", "llmsr", "oscillator1", "Nonlinear Physics", False,
        "Discover the acceleration law a = f(x, v) of a nonlinear damped driven mechanical oscillator from position x and velocity v."
    ),
    SRTaskSpec(
        "llmsr_oscillator2", "LLM-SR (ICLR'25)", "llmsr", "oscillator2", "Nonlinear Physics", False,
        "Discover the acceleration law a = f(x, v) of a second nonlinear damped mechanical oscillator from position x and velocity v."
    ),
    SRTaskSpec(
        "llmsr_bactgrow", "LLM-SR (ICLR'25)", "llmsr", "bactgrow", "Systems Biology", False,
        "Discover the bacterial population growth rate db/dt = f(b, s, temp, pH) from biomass b, substrate s, temperature, and pH."
    ),
    SRTaskSpec(
        "llmsr_stressstrain", "LLM-SR (ICLR'25)", "llmsr", "stressstrain", "Materials Science", False,
        "Discover the material constitutive stress-strain law stress = f(strain, temp) across temperature regimes."
    ),
    # --- Stratum 2: Official SRBench Strogatz Nonlinear Dynamical System ODEs (anonymized x0, x1) ---
    SRTaskSpec(
        "strogatz_barmag1", "SRBench Strogatz ODE", "pmlb", "strogatz_barmag1", "Nonlinear Dynamics", True,
        "Discover the nonlinear dynamical system rate law y = f(x0, x1) from state observations of a coupled physical system."
    ),
    SRTaskSpec(
        "strogatz_barmag2", "SRBench Strogatz ODE", "pmlb", "strogatz_barmag2", "Nonlinear Dynamics", True,
        "Discover the second coupled nonlinear dynamical rate law y = f(x0, x1) from state observations."
    ),
    SRTaskSpec(
        "strogatz_glider1", "SRBench Strogatz ODE", "pmlb", "strogatz_glider1", "Aerodynamics ODE", True,
        "Discover the nonlinear aerodynamic state derivative y = f(x0, x1) from trajectory observations."
    ),
    SRTaskSpec(
        "strogatz_glider2", "SRBench Strogatz ODE", "pmlb", "strogatz_glider2", "Aerodynamics ODE", True,
        "Discover the second nonlinear aerodynamic state derivative y = f(x0, x1) from trajectory observations."
    ),
    SRTaskSpec(
        "strogatz_lv1", "SRBench Strogatz ODE", "pmlb", "strogatz_lv1", "Ecological ODE", True,
        "Discover the nonlinear ecological population derivative y = f(x0, x1) from phase-space samples."
    ),
    SRTaskSpec(
        "strogatz_lv2", "SRBench Strogatz ODE", "pmlb", "strogatz_lv2", "Ecological ODE", True,
        "Discover the second nonlinear ecological population derivative y = f(x0, x1) from phase-space samples."
    ),
    SRTaskSpec(
        "strogatz_predprey1", "SRBench Strogatz ODE", "pmlb", "strogatz_predprey1", "Ecological ODE", True,
        "Discover the nonlinear interacting-species derivative y = f(x0, x1) from state observations."
    ),
    SRTaskSpec(
        "strogatz_vdp1", "SRBench Strogatz ODE", "pmlb", "strogatz_vdp1", "Relaxation Oscillator", True,
        "Discover the nonlinear relaxation-oscillator rate law y = f(x0, x1) from phase-space observations."
    ),
    # --- Stratum 3: Official SRBench Hard Feynman Physics Laws (anonymized x0..xd to prevent lookup) ---
    SRTaskSpec(
        "feynman_I_37_4", "SRBench Feynman Physics", "pmlb", "feynman_I_37_4", "Wave Physics", True,
        "Discover the exact physical law y = f(x0, x1, x2) governing an experimental physics dataset (anonymized variables)."
    ),
    SRTaskSpec(
        "feynman_III_17_37", "SRBench Feynman Physics", "pmlb", "feynman_III_17_37", "Quantum Physics", True,
        "Discover the exact physical law y = f(x0, x1, x2) governing a quantum/wave experimental dataset (anonymized variables)."
    ),
    SRTaskSpec(
        "feynman_I_29_16", "SRBench Feynman Physics", "pmlb", "feynman_I_29_16", "Wave Superposition", True,
        "Discover the exact physical law y = f(x0, x1, x2, x3) governing a 4-variable physical system (anonymized variables)."
    ),
    SRTaskSpec(
        "feynman_I_6_2b", "SRBench Feynman Physics", "pmlb", "feynman_I_6_2b", "Statistical Physics", True,
        "Discover the exact physical law y = f(x0, x1, x2) governing a statistical distribution dataset (anonymized variables)."
    ),
    SRTaskSpec(
        "feynman_I_40_1", "SRBench Feynman Physics", "pmlb", "feynman_I_40_1", "Thermodynamics", True,
        "Discover the exact physical law y = f(x0..x5) governing a 6-variable thermodynamic system (anonymized variables)."
    ),
    SRTaskSpec(
        "feynman_II_11_27", "SRBench Feynman Physics", "pmlb", "feynman_II_11_27", "Electromagnetism", True,
        "Discover the exact physical law y = f(x0, x1, x2, x3) governing an electromagnetic dielectric system (anonymized variables)."
    ),
    # --- Stratum 4: Official SRBench Real-World Black-Box Scientific Regression ---
    SRTaskSpec(
        "522_pm10", "SRBench Real-World", "pmlb", "522_pm10", "Atmospheric Science", False,
        "Discover a compact nonlinear scientific model predicting atmospheric PM10 particulate concentration from traffic and meteorological variables."
    ),
    SRTaskSpec(
        "547_no2", "SRBench Real-World", "pmlb", "547_no2", "Atmospheric Chemistry", False,
        "Discover a compact nonlinear scientific model predicting atmospheric NO2 pollution concentration from traffic and meteorological variables."
    ),
    SRTaskSpec(
        "210_cloud", "SRBench Real-World", "pmlb", "210_cloud", "Meteorology", False,
        "Discover a compact nonlinear empirical law predicting rainfall from cloud-seeding and atmospheric measurements."
    ),
    SRTaskSpec(
        "230_machine_cpu", "SRBench Real-World", "pmlb", "230_machine_cpu", "Computer Systems", False,
        "Discover a compact nonlinear performance law predicting relative CPU throughput from hardware architectural parameters."
    ),
    SRTaskSpec(
        "1028_SWD", "SRBench Real-World", "pmlb", "1028_SWD", "Applied Science", False,
        "Discover a compact nonlinear multi-factor scientific model from 10 continuous empirical predictors."
    ),
    SRTaskSpec(
        "529_pollen", "SRBench Real-World", "pmlb", "529_pollen", "Biometrics", False,
        "Discover a compact nonlinear scientific model predicting biological grain measurements from 4 geometric features."
    ),
]

SRTASKS_BY_NAME: dict[str, SRTaskSpec] = {t.name: t for t in SRBENCH_24_TASKS}


@dataclass
class SRDataset:
    spec: SRTaskSpec
    feature_names: list[str]
    target_name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_id: np.ndarray
    y_id: np.ndarray
    X_ood: np.ndarray
    y_ood: np.ndarray
    linear_id_nmse: float
    linear_ood_nmse: float


def _download_bytes(url: str, cache_path: Path) -> bytes:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=30).read()
    cache_path.write_bytes(raw)
    return raw


def _load_llmsr_csv(dataset_key: str, split: str) -> tuple[list[str], np.ndarray]:
    local_p = LLMSR_LOCAL_CLONE / dataset_key / f"{split}.csv"
    if local_p.exists():
        text = local_p.read_text(encoding="utf-8")
    else:
        url = f"{LLMSR_RAW_BASE}/{dataset_key}/{split}.csv"
        cache_p = CACHE_DIR / "llmsr" / dataset_key / f"{split}.csv"
        text = _download_bytes(url, cache_p).decode("utf-8")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split(",")]
    arr = np.loadtxt(lines[1:], delimiter=",", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return hdr, arr


def _load_pmlb(dataset_key: str) -> tuple[list[str], np.ndarray]:
    cache_p = CACHE_DIR / "pmlb" / f"{dataset_key}.tsv.gz"
    url = f"{PMLB_RAW_BASE}/{dataset_key}/{dataset_key}.tsv.gz"
    raw = _download_bytes(url, cache_p)
    lines = [l for l in gzip.decompress(raw).decode("utf-8").splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    arr = np.loadtxt(lines[1:], delimiter="\t", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return hdr, arr


def _nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    var = float(np.var(y_true))
    if var <= 1e-18:
        return 1.0
    return float(np.mean((y_true - y_pred) ** 2) / var)


def load_sr_dataset(name: str, max_train_rows: int = 800) -> SRDataset:
    spec = SRTASKS_BY_NAME[name]
    rng = np.random.default_rng(202501 + sum(ord(c) for c in name))

    if spec.source == "llmsr":
        hdr, tr = _load_llmsr_csv(spec.dataset_key, "train")
        _, te_id = _load_llmsr_csv(spec.dataset_key, "test_id")
        _, te_ood = _load_llmsr_csv(spec.dataset_key, "test_ood")
        feature_names = hdr[:-1]
        target_name = hdr[-1]
        if len(tr) > max_train_rows:
            idx = np.sort(rng.choice(len(tr), max_train_rows, replace=False))
            tr = tr[idx]
        X_train, y_train = tr[:, :-1], tr[:, -1]
        X_id, y_id = te_id[:, :-1], te_id[:, -1]
        X_ood, y_ood = te_ood[:, :-1], te_ood[:, -1]
    else:
        hdr, arr = _load_pmlb(spec.dataset_key)
        ti = hdr.index("target")
        raw_feats = [h for i, h in enumerate(hdr) if i != ti]
        X = np.delete(arr, ti, axis=1)
        y = arr[:, ti]
        # Cap total rows deterministically to 1,200 so BFGS stays fast across large PMLB tables
        if len(y) > 1200:
            idx = np.sort(rng.choice(len(y), 1200, replace=False))
            X, y = X[idx], y[idx]
        # Deterministic OOD split: outer 20% by standardized L2 distance from feature median
        med = np.median(X, axis=0)
        scale = np.std(X, axis=0) + 1e-8
        rad = np.linalg.norm((X - med) / scale, axis=1)
        order = np.argsort(rad)
        n_ood = max(20, int(round(0.20 * len(y))))
        ood_idx = order[-n_ood:]
        in_idx = order[:-n_ood].copy()
        rng.shuffle(in_idx)
        n_id = max(20, int(round(0.25 * len(in_idx))))  # 20% of total = ID test, 60% = train
        id_idx = in_idx[:n_id]
        tr_idx = in_idx[n_id:]
        X_train, y_train = X[tr_idx], y[tr_idx]
        X_id, y_id = X[id_idx], y[id_idx]
        X_ood, y_ood = X[ood_idx], y[ood_idx]
        if spec.anonymize_features:
            feature_names = [f"x{i}" for i in range(X.shape[1])]
            target_name = "y"
        else:
            feature_names = [f.replace("-", "_").replace(" ", "_") for f in raw_feats]
            target_name = "target"

    ridge = Ridge(alpha=1e-3).fit(X_train, y_train)
    lin_id = _nmse(y_id, ridge.predict(X_id))
    lin_ood = _nmse(y_ood, ridge.predict(X_ood))

    return SRDataset(
        spec=spec,
        feature_names=feature_names,
        target_name=target_name,
        X_train=np.ascontiguousarray(X_train, dtype=np.float64),
        y_train=np.ascontiguousarray(y_train, dtype=np.float64),
        X_id=np.ascontiguousarray(X_id, dtype=np.float64),
        y_id=np.ascontiguousarray(y_id, dtype=np.float64),
        X_ood=np.ascontiguousarray(X_ood, dtype=np.float64),
        y_ood=np.ascontiguousarray(y_ood, dtype=np.float64),
        linear_id_nmse=lin_id,
        linear_ood_nmse=lin_ood,
    )
