"""SwarmHetero configuration: three-family roster, active focus tasks, and N=3 x R=16 suites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
ALGOTUNE_TASKS_DIR = REPO_ROOT / "algotune_tasks"
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_KEY_FILE = Path("/cursor/stores/user/secrets/openrouter.key")
SwarmMode = Literal["blackboard", "independent"]


@dataclass(frozen=True)
class ModelSpec:
    short_id: str
    family: Literal["deepseek", "kimi", "glm"]
    openrouter_id: str
    display_name: str
    input_usd_per_m: float
    output_usd_per_m: float
    max_tokens: int = 65536
    temperature: float = 0.4
    reasoning: dict | None = None


# Uniform 65,536 max_tokens matches Kimi and eliminates 128k runaway 'length' loops (0% valid AC in POC).
MODELS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec("deepseek", "deepseek", "deepseek/deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash", 0.30, 1.20, 65536, 0.4, {"effort": "high"}),
    "kimi": ModelSpec("kimi", "kimi", "moonshotai/kimi-k3.1-pro", "Kimi-K3.1-Pro", 2.00, 10.00, 65536, 0.4, {"effort": "high"}),
    "glm": ModelSpec("glm", "glm", "z-ai/glm-5.3-flash", "GLM-5.3-Flash", 0.15, 0.50, 65536, 0.4, {"effort": "high"}),
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    category: str
    n_base: int
    n_ood: int
    n_dev: int = 5
    n_test: int = 10
    n_ood_eval: int = 5
    dev_seed_start: int = 1000
    test_seed_start: int = 2000
    ood_seed_start: int = 3000


_ALGOTUNE_SPEC_TABLE: tuple[tuple[str, str, int, int], ...] = (
    ("graph_coloring_assign", "Discrete Opt", 24, 34),
    ("multi_dim_knapsack", "Discrete Opt", 60, 90),
    ("minimum_volume_ellipsoid", "Convex Opt", 18, 30),
    ("sparse_pca", "Convex/ML", 350, 700),
    ("ode_stiff_robertson", "ODE/PDE", 30, 100),
    ("set_cover", "Discrete Opt", 45, 62),
    ("communicability", "Graphs", 350, 595),
    ("convolve2d_full_fill", "Signal Proc", 5, 7),
    ("cholesky_factorization", "Matrix Ops", 600, 1020),
    ("max_flow_min_cost", "Graphs", 30, 51),
    ("lasso", "Convex/ML", 150, 255),
    ("qp", "Convex Opt", 120, 204),
)
ALGOTUNE_12_TASKS: list[TaskSpec] = [TaskSpec(*row) for row in _ALGOTUNE_SPEC_TABLE]
ALGOTUNE_SCALE12_NAMES: list[str] = [t.name for t in ALGOTUNE_12_TASKS]
TASKS_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in ALGOTUNE_12_TASKS}

ADRS_4_TASKS: list[str] = ["adrs_cant_be_late", "adrs_cloudcast", "adrs_llm_sql", "adrs_txn_scheduling"]

ALPHAEVOLVE_16_TASKS: list[str] = [
    "ae_circle_packing_square", "ae_circle_packing_rectangle", "ae_heilbronn_triangle", "ae_heilbronn_convex",
    "ae_erdos_minimum_overlap", "ae_first_autocorr", "ae_second_autocorr", "ae_third_autocorr",
    "ae_hexagon_packing", "ae_max_min_ratio_2d", "ae_max_min_ratio_3d", "ae_sums_and_differences",
    "ae_uncertainty_hermite", "ae_kissing_9d", "ae_cap_set_f3_6", "ae_extremal_girth5",
]

ALE_SCALE8_TASKS: list[str] = ["ahc002", "ahc006", "ahc009", "ahc010", "ahc004", "ahc005", "ahc007", "ahc012"]


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    k_families: int
    swarm_size: int
    roster: tuple[str, ...]
    mode: SwarmMode
    rounds: int = 16
    group_tag: str = ""
    temperatures: tuple[float, ...] = ()
    prompt_postures: tuple[str, ...] = ()

    def get_temperatures(self) -> tuple[float, ...]:
        return self.temperatures or (0.4,) * len(self.roster)

    def get_prompt_postures(self) -> tuple[str, ...]:
        return self.prompt_postures or ("",) * len(self.roster)

    def model_for(self, round_idx: int, agent_idx: int) -> str:
        return self.roster[agent_idx]


PROMPT_POSTURES: dict[str, str] = {
    "explore": "\n\n=== COGNITIVE POSTURE ===\nPrioritize exploring fundamentally distinct algorithmic paradigms and mathematical formulations rather than incremental tweaks.",
    "optimize": "\n\n=== COGNITIVE POSTURE ===\nPrioritize deep engineering, constant-factor optimization, and tight low-level refinement of the strongest verified ideas.",
    "audit": "\n\n=== COGNITIVE POSTURE ===\nPrioritize stress-testing edge cases, pruning fragile dev-only shortcuts, and verifying clean out-of-distribution generalization.",
}
_P1_TRIO = ("explore", "optimize", "audit")
_F = {"D": "deepseek", "K": "kimi", "G": "glm"}


def _dkg_quad(prefix: str, n: int, rounds: int, mode: SwarmMode, tag: str) -> list[ConditionSpec]:
    m = n // 3
    suf = str(m) if m > 1 else ""
    return [
        ConditionSpec(f"{prefix}_K1_D{n}", 1, n, ("deepseek",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K1_K{n}", 1, n, ("kimi",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K1_G{n}", 1, n, ("glm",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K3_DKG{suf}", 3, n, ("deepseek", "kimi", "glm") * m, mode, rounds, f"{tag}_k3"),
    ]


V3_SMOKE_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N3_K1_DDD", 1, 3, ("deepseek", "deepseek", "deepseek"), "blackboard", 4, "v3_smoke"),
    ConditionSpec("V3_N3_K3_DKG", 3, 3, ("deepseek", "kimi", "glm"), "blackboard", 4, "v3_smoke"),
]
V3_N3_R16_CONDITIONS = _dkg_quad("V3_N3R16", 3, 16, "blackboard", "v3_n3r16")
V3_N3R16_DKG_REP_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N3R16_K3_DKG_REP1", 3, 3, ("kimi", "glm", "deepseek"), "blackboard", 16, "v3_n3r16_k3_rep"),
    ConditionSpec("V3_N3R16_K3_DKG_REP2", 3, 3, ("glm", "deepseek", "kimi"), "blackboard", 16, "v3_n3r16_k3_rep"),
]
V3_I3_R16_CONDITIONS = _dkg_quad("V3_I3R16", 3, 16, "independent", "v3_i3r16")

V3_N3R16_DECODE_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3R16_K1_{k}3_TDIV", 1, 3, (_F[k],) * 3, "blackboard", 16, "v3_n3r16_tdiv", temperatures=(0.1, 0.4, 0.9))
    for k in ("D", "K", "G")
] + [
    ConditionSpec(f"V3_N3R16_K1_{k}3_T{tag}", 1, 3, (_F[k],) * 3, "blackboard", 16, f"v3_n3r16_t{tag}", temperatures=(t,) * 3)
    for k in ("D", "K", "G") for tag, t in (("01", 0.1), ("09", 0.9))
]

V3_N3R16_PROMPT_P1_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3R16_K1_{k}3_P1_{p[:3].upper()}", 1, 3, (_F[k],) * 3, "blackboard", 16, "v3_n3r16_kw1_kp1", prompt_postures=(p,) * 3)
    for k in ("D", "K", "G") for p in _P1_TRIO
] + [
    ConditionSpec(f"V3_N3R16_K1_{k}3_P1_HET", 1, 3, (_F[k],) * 3, "blackboard", 16, "v3_n3r16_kw1_kp3", prompt_postures=_P1_TRIO)
    for k in ("D", "K", "G")
] + [
    ConditionSpec(f"V3_N3R16_K3_DKG_P1_{p[:3].upper()}", 3, 3, ("deepseek", "kimi", "glm"), "blackboard", 16, "v3_n3r16_kw3_kp1", prompt_postures=(p,) * 3)
    for p in _P1_TRIO
] + [
    ConditionSpec(f"V3_N3R16_K3_DKG_P1_HET{suffix}", 3, 3, ("deepseek", "kimi", "glm"), "blackboard", 16,
                  "v3_n3r16_kw3_kp3", prompt_postures=_P1_TRIO[i:] + _P1_TRIO[:i])
    for i, suffix in enumerate(("", "_ROT1", "_ROT2"))
]

V3_N3R16_COMBINED_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3R16_K1_{k}3_COMBO", 1, 3, (_F[k],) * 3, "blackboard", 16,
                  "v3_n3r16_combo", temperatures=(0.9, 0.4, 0.1), prompt_postures=_P1_TRIO)
    for k in ("D", "K", "G")
]

_SUITES: dict[str, list[ConditionSpec]] = {
    "smoke": V3_SMOKE_CONDITIONS,
    "v3_n3_r16": V3_N3_R16_CONDITIONS,
    "v3_n3r16_dkg_reps": V3_N3R16_DKG_REP_CONDITIONS,
    "v3_i3_r16": V3_I3_R16_CONDITIONS,
    "v3_n3r16_decode": V3_N3R16_DECODE_CONDITIONS,
    "v3_n3r16_prompt_p1": V3_N3R16_PROMPT_P1_CONDITIONS,
    "v3_n3r16_combined": V3_N3R16_COMBINED_CONDITIONS,
}
SUITE_ID_MAP: dict[str, list[str]] = {k: [c.condition_id for c in v] for k, v in _SUITES.items()}
ALL_CONDITIONS: list[ConditionSpec] = [c for suite in _SUITES.values() for c in suite]
CONDITIONS_BY_ID: dict[str, ConditionSpec] = {c.condition_id: c for c in ALL_CONDITIONS}
