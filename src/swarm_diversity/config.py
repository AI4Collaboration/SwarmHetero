"""SwarmHetero configuration: models, 100 benchmark tasks, and parametric balanced condition rosters."""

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
    family: Literal["deepseek", "kimi", "glm", "nemotron"]
    openrouter_id: str
    display_name: str
    input_usd_per_m: float
    output_usd_per_m: float
    max_tokens: int = 65536
    temperature: float = 0.4
    reasoning: dict | None = None


MODELS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec("deepseek", "deepseek", "deepseek/deepseek-v4.1-flash-1017", "DeepSeek-V4.1-Flash", 0.30, 1.20, 131072, 0.4, {"effort": "high"}),
    "kimi": ModelSpec("kimi", "kimi", "moonshotai/kimi-k3.1-pro", "Kimi-K3.1-Pro", 2.00, 10.00, 65536, 0.4, {"effort": "high"}),
    "glm": ModelSpec("glm", "glm", "z-ai/glm-5.3-flash", "GLM-5.3-Flash", 0.15, 0.50, 128000, 0.4, {"effort": "high"}),
    "nemotron": ModelSpec("nemotron", "nemotron", "nvidia/nemotron-3-ultra-550b-a55b", "Nemotron-3-Ultra-550B", 0.50, 2.15, 32768, 0.4, {"effort": "high"}),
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
    ("graph_coloring_assign", "Discrete Opt", 24, 34), ("multi_dim_knapsack", "Discrete Opt", 60, 90),
    ("max_clique_cpsat", "Discrete Opt", 14, 20), ("graph_isomorphism", "Graphs", 180, 320),
    ("articulation_points", "Graphs", 600, 1200), ("minimum_volume_ellipsoid", "Convex Opt", 18, 30),
    ("cvar_projection", "Convex Opt", 10, 16), ("sparse_pca", "Convex/ML", 350, 700),
    ("ode_stiff_robertson", "ODE/PDE", 30, 100), ("feedback_controller_design", "Control/SDP", 10, 16),
    ("psd_cone_projection", "Matrix Ops", 350, 595), ("randomized_svd", "Matrix Ops", 500, 850),
    ("generalized_eigenvalues_real", "Matrix Ops", 500, 850), ("chebyshev_center", "Convex Opt", 120, 204),
    ("water_filling", "Convex Opt", 500, 850), ("power_control", "Convex Opt", 30, 51),
    ("robust_linear_program", "Convex Opt", 5, 9), ("set_cover", "Discrete Opt", 45, 62),
    ("max_independent_set_cpsat", "Discrete Opt", 14, 19), ("communicability", "Graphs", 350, 595),
    ("edge_expansion", "Graphs", 3000, 5100), ("minimum_spanning_tree", "Graphs", 200, 340),
    ("convolve2d_full_fill", "Signal Proc", 5, 7), ("correlate2d_full_fill", "Signal Proc", 5, 7),
    ("ode_brusselator", "ODE/PDE", 80, 150), ("ode_hodgkinhuxley", "ODE/PDE", 8, 16),
    ("pde_burgers1d", "ODE/PDE", 8, 14), ("wasserstein_dist", "Statistics", 12000, 24000),
    ("polynomial_real", "Numerical", 350, 595), ("kalman_filter", "Control/SDP", 10, 18),
    ("cholesky_factorization", "Matrix Ops", 600, 1020), ("qr_factorization", "Matrix Ops", 350, 595),
    ("svd", "Matrix Ops", 200, 340), ("eigenvectors_real", "Matrix Ops", 350, 595),
    ("eigenvalues_real", "Matrix Ops", 250, 425), ("matrix_exponential", "Matrix Ops", 200, 340),
    ("procrustes", "Matrix Ops", 300, 510), ("fft_cmplx_scipy_fftpack", "Signal Proc", 512, 870),
    ("dct_type_I_scipy_fftpack", "Signal Proc", 512, 870), ("firls", "Signal Proc", 500, 850),
    ("upfirdn1d", "Signal Proc", 100, 170), ("rotate_2d", "Signal Proc", 400, 680),
    ("dijkstra_from_indices", "Graphs", 1000, 1700), ("pagerank", "Graphs", 1000, 1700),
    ("max_flow_min_cost", "Graphs", 30, 51), ("graph_laplacian", "Graphs", 1200, 2040),
    ("min_weight_assignment", "Discrete Opt", 350, 595), ("tsp", "Discrete Opt", 12, 20),
    ("voronoi_diagram", "Geometry", 1000, 1700), ("lasso", "Convex/ML", 150, 255),
    ("group_lasso", "Convex/ML", 30, 51), ("qp", "Convex Opt", 120, 204),
    ("lp_box", "Convex Opt", 120, 204), ("markowitz", "Convex Opt", 120, 204),
    ("ode_lorenz96_nonchaotic", "ODE/PDE", 30, 51),
)
ALGOTUNE_55_TASKS: list[TaskSpec] = [TaskSpec(*row) for row in _ALGOTUNE_SPEC_TABLE]
ALGOTUNE_SCALE12_NAMES: list[str] = [
    "graph_coloring_assign", "multi_dim_knapsack", "minimum_volume_ellipsoid", "sparse_pca",
    "ode_stiff_robertson", "set_cover", "communicability", "convolve2d_full_fill",
    "cholesky_factorization", "max_flow_min_cost", "lasso", "qp",
]
TASKS_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in ALGOTUNE_55_TASKS}

ADRS_4_TASKS: list[str] = ["adrs_cant_be_late", "adrs_cloudcast", "adrs_llm_sql", "adrs_txn_scheduling"]

ALPHAEVOLVE_16_TASKS: list[str] = [
    "ae_circle_packing_square", "ae_circle_packing_rectangle", "ae_heilbronn_triangle", "ae_heilbronn_convex",
    "ae_erdos_minimum_overlap", "ae_first_autocorr", "ae_second_autocorr", "ae_third_autocorr",
    "ae_hexagon_packing", "ae_max_min_ratio_2d", "ae_max_min_ratio_3d", "ae_sums_and_differences",
    "ae_uncertainty_hermite", "ae_kissing_9d", "ae_cap_set_f3_6", "ae_extremal_girth5",
]

ALE_25_FAST_TASKS: list[str] = [
    "ahc002", "ahc006", "ahc009", "ahc010", "ahc004", "ahc005", "ahc007", "ahc012", "ahc021",
    "ahc024", "ahc026", "ahc028", "ahc032", "ahc034", "ahc039", "ahc041", "ahc042", "ahc044",
    "ahc046", "ahc015", "ahc027", "ahc001", "ahc003", "ahc008", "ahc020",
]
ALE_SCALE8_TASKS: list[str] = ALE_25_FAST_TASKS[:8]


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    k_families: int
    swarm_size: int
    roster: tuple[str, ...]
    mode: SwarmMode
    rounds: int = 4
    group_tag: str = ""
    temperatures: tuple[float, ...] = ()
    round_roster: tuple[str, ...] = ()
    prompt_postures: tuple[str, ...] = ()

    def get_temperatures(self) -> tuple[float, ...]:
        return self.temperatures or (0.4,) * len(self.roster)

    def get_prompt_postures(self) -> tuple[str, ...]:
        return self.prompt_postures or ("",) * len(self.roster)

    def model_for(self, round_idx: int, agent_idx: int) -> str:
        if self.round_roster:
            return self.round_roster[(round_idx - 1 + agent_idx) % len(self.round_roster)]
        return self.roster[agent_idx]


# Non-spoiler P1 epistemic-posture prefixes (zero roles, zero workflows, zero task hints) for fair K_p=1 vs K_p=3 controls
PROMPT_POSTURES: dict[str, str] = {
    "explore": "\n\n=== COGNITIVE POSTURE ===\nPrioritize exploring fundamentally distinct algorithmic paradigms and mathematical formulations rather than incremental tweaks.",
    "optimize": "\n\n=== COGNITIVE POSTURE ===\nPrioritize deep engineering, constant-factor optimization, and tight low-level refinement of the strongest verified ideas.",
    "audit": "\n\n=== COGNITIVE POSTURE ===\nPrioritize stress-testing edge cases, pruning fragile dev-only shortcuts, and verifying clean out-of-distribution generalization.",
}
_P1_TRIO = ("explore", "optimize", "audit")


_F = {"D": "deepseek", "K": "kimi", "G": "glm", "N": "nemotron"}


def _dkg_quad(prefix: str, n: int, rounds: int, mode: SwarmMode, tag: str) -> list[ConditionSpec]:
    m = n // 3
    suf = str(m) if m > 1 else ""
    return [
        ConditionSpec(f"{prefix}_K1_D{n}", 1, n, ("deepseek",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K1_K{n}", 1, n, ("kimi",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K1_G{n}", 1, n, ("glm",) * n, mode, rounds, f"{tag}_k1"),
        ConditionSpec(f"{prefix}_K3_DKG{suf}", 3, n, ("deepseek", "kimi", "glm") * m, mode, rounds, f"{tag}_k3"),
    ]


# V3 balanced three-family suites (exact 1/3 D + 1/3 K + 1/3 G balance)
V3_N3_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3_K{len(set(c))}_{c}", len(set(c)), 3, tuple(_F[x] for x in c), "blackboard", 4, f"v3_n3_k{len(set(c))}")
    for c in ("DDD", "KKK", "GGG", "DDK", "KKG", "GGD", "DKG")
]
V3_N6_CONDITIONS = _dkg_quad("V3_N6", 6, 4, "blackboard", "v3_n6")
V3_N12_CONDITIONS = _dkg_quad("V3_N12", 12, 4, "blackboard", "v3_n12")
V3_N18_CONDITIONS = _dkg_quad("V3_N18", 18, 4, "blackboard", "v3_n18")
V3_SCALE_CONDITIONS = V3_N6_CONDITIONS + V3_N12_CONDITIONS
V3_I12_R4_CONDITIONS = _dkg_quad("V3_I12", 12, 4, "independent", "v3_i12")
V3_N6_R8_CONDITIONS = _dkg_quad("V3_N6R8", 6, 8, "blackboard", "v3_n6r8")
V3_N3_R16_CONDITIONS = _dkg_quad("V3_N3R16", 3, 16, "blackboard", "v3_n3r16")
V3_N3R16_DKG_REP_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N3R16_K3_DKG_REP1", 3, 3, ("kimi", "glm", "deepseek"), "blackboard", 16, "v3_n3r16_k3_rep"),
    ConditionSpec("V3_N3R16_K3_DKG_REP2", 3, 3, ("glm", "deepseek", "kimi"), "blackboard", 16, "v3_n3r16_k3_rep"),
]
V3_I3_R16_CONDITIONS = _dkg_quad("V3_I3R16", 3, 16, "independent", "v3_i3r16")
V3_N24_R2_CONDITIONS = _dkg_quad("V3_N24R2", 24, 2, "blackboard", "v3_n24r2")
V3_N48_R1_CONDITIONS = _dkg_quad("V3_N48R1", 48, 1, "independent", "v3_n48r1")
V3_S1_R48_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_S1R48_K1_D", 1, 1, ("deepseek",), "independent", 48, "v3_s1r48_k1"),
    ConditionSpec("V3_S1R48_K1_K", 1, 1, ("kimi",), "independent", 48, "v3_s1r48_k1"),
    ConditionSpec("V3_S1R48_K1_G", 1, 1, ("glm",), "independent", 48, "v3_s1r48_k1"),
    ConditionSpec("V3_S1R48_K3_ROT", 3, 1, ("deepseek",), "blackboard", 48, "v3_s1r48_k3", round_roster=("deepseek", "kimi", "glm")),
]

# N=3 x R=16: use a fresh neutral v3_n3_r16 block for both the weight contrast and fixed T=0.4.
V3_N3R16_DECODE_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3R16_K1_{k}3_TDIV", 1, 3, (_F[k],) * 3, "blackboard", 16, "v3_n3r16_tdiv", temperatures=(0.1, 0.4, 0.9))
    for k in ("D", "K", "G")
] + [
    ConditionSpec(f"V3_N3R16_K1_{k}3_T{tag}", 1, 3, (_F[k],) * 3, "blackboard", 16, f"v3_n3r16_t{tag}", temperatures=(t,) * 3)
    for k in ("D", "K", "G") for tag, t in (("01", 0.1), ("09", 0.9))
]
# Cross family and posture in every cell, cycling varied DKG assignments to balance each model's exposure.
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
# Optional combined Prompt + Decoding ceiling on single-family teams (1 run per family, rotated by task index).
V3_N3R16_COMBINED_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"V3_N3R16_K1_{k}3_COMBO", 1, 3, (_F[k],) * 3, "blackboard", 16,
                  "v3_n3r16_combo", temperatures=(0.9, 0.4, 0.1), prompt_postures=_P1_TRIO)
    for k in ("D", "K", "G")
]

# Legacy V2 4-Family Archive Suites (kept for reproducing results/*_swarm & results/*_n16)
SWARM_N4_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"S4_K{len(set(c))}_{c}", len(set(c)), 4, tuple(_F[x] for x in c), "blackboard", 3, f"swarm_k{len(set(c))}")
    for c in ("DDDD", "KKKK", "GGGG", "NNNN", "DDKK", "GGNN", "DDKG", "KKGN", "GGND", "NNDK", "DKGN")
] + [
    ConditionSpec(f"I4_K{len(set(c))}_{c}", len(set(c)), 4, tuple(_F[x] for x in c), "independent", 3, f"indep_k{len(set(c))}")
    for c in ("DDDD", "KKKK", "GGGG", "NNNN", "DKGN")
]
SWARM_N16_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec(f"S16_K1_{k}16", 1, 16, (_F[k],) * 16, "blackboard", 3, "scale16_k1") for k in ("D", "K", "G", "N")
] + [ConditionSpec("S16_K4_DKGN4", 4, 16, ("deepseek", "kimi", "glm", "nemotron") * 4, "blackboard", 3, "scale16_k4")]
SEQUENTIAL_ABLATION_CONDITIONS = [ConditionSpec("S1_R12_K", 1, 1, ("kimi",), "independent", 12, "seq_1x12")]

_SUITES: dict[str, list[ConditionSpec]] = {
    "n4": SWARM_N4_CONDITIONS,
    "swarm11": [c for c in SWARM_N4_CONDITIONS if c.mode == "blackboard"],
    "n16": SWARM_N16_CONDITIONS,
    "v3_n3": V3_N3_CONDITIONS,
    "v3_n6": V3_N6_CONDITIONS,
    "v3_n12": V3_N12_CONDITIONS,
    "v3_n18": V3_N18_CONDITIONS,
    "v3_scale": V3_SCALE_CONDITIONS,
    "v3_i12_r4": V3_I12_R4_CONDITIONS,
    "v3_n6_r8": V3_N6_R8_CONDITIONS,
    "v3_n3_r16": V3_N3_R16_CONDITIONS,
    "v3_n3r16_dkg_reps": V3_N3R16_DKG_REP_CONDITIONS,
    "v3_i3_r16": V3_I3_R16_CONDITIONS,
    "v3_n24_r2": V3_N24_R2_CONDITIONS,
    "v3_n48_r1": V3_N48_R1_CONDITIONS,
    "v3_s1_r48": V3_S1_R48_CONDITIONS,
    "v3_n3r16_decode": V3_N3R16_DECODE_CONDITIONS,
    "v3_n3r16_prompt_p1": V3_N3R16_PROMPT_P1_CONDITIONS,
    "v3_n3r16_combined": V3_N3R16_COMBINED_CONDITIONS,
}
SUITE_ID_MAP: dict[str, list[str]] = {k: [c.condition_id for c in v] for k, v in _SUITES.items()}
ALL_CONDITIONS: list[ConditionSpec] = (
    SWARM_N4_CONDITIONS + SWARM_N16_CONDITIONS + SEQUENTIAL_ABLATION_CONDITIONS
    + V3_N3_CONDITIONS + V3_N6_CONDITIONS + V3_N12_CONDITIONS + V3_N18_CONDITIONS
    + V3_I12_R4_CONDITIONS + V3_N6_R8_CONDITIONS + V3_N3_R16_CONDITIONS + V3_N3R16_DKG_REP_CONDITIONS + V3_I3_R16_CONDITIONS
    + V3_N48_R1_CONDITIONS + V3_N24_R2_CONDITIONS + V3_S1_R48_CONDITIONS
    + V3_N3R16_DECODE_CONDITIONS + V3_N3R16_PROMPT_P1_CONDITIONS + V3_N3R16_COMBINED_CONDITIONS
)
CONDITIONS_BY_ID: dict[str, ConditionSpec] = {c.condition_id: c for c in ALL_CONDITIONS}
