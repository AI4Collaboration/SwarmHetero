"""SwarmHetero Configuration: True Self-Organizing Blackboard Swarming across 4 OSS Families @ reasoning=high.

Zero predefined roles, zero predefined org charts, zero forced talk/code schedules.
Progressive weights heterogeneity K = 1 -> 2 -> 3 -> 4 (0.00 -> 1.00 -> 1.50 -> 2.00 bits) with exact
marginal model balance (1/4 DeepSeek + 1/4 Kimi + 1/4 GLM + 1/4 Nemotron) at every level,
plus No-Board Independent controls and N = 4 -> 16 swarm-size scaling across 100 open-ended tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
ALGOTUNE_TASKS_DIR = REPO_ROOT / "algotune_tasks"
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_KEY_FILE = Path("/cursor/stores/user/secrets/openrouter.key")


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


# 4 open-weight OSS families, ALL running at uniform reasoning={"effort": "high"} (zero handicapping).
MODELS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        short_id="deepseek",
        family="deepseek",
        openrouter_id="deepseek/deepseek-v4.1-flash-1017",
        display_name="DeepSeek-V4.1-Flash",
        input_usd_per_m=0.02,
        output_usd_per_m=0.20,
        max_tokens=114688,
        temperature=0.4,
        reasoning={"effort": "high"},
    ),
    "kimi": ModelSpec(
        short_id="kimi",
        family="kimi",
        openrouter_id="moonshotai/kimi-k3.1-pro",
        display_name="Kimi-K3.1-Pro",
        input_usd_per_m=0.25,
        output_usd_per_m=8.10,
        max_tokens=65536,
        temperature=0.4,
        reasoning={"effort": "high"},
    ),
    "glm": ModelSpec(
        short_id="glm",
        family="glm",
        openrouter_id="z-ai/glm-5.3-flash",
        display_name="GLM-5.3-Flash",
        input_usd_per_m=0.04,
        output_usd_per_m=0.40,
        max_tokens=128000,
        temperature=0.4,
        reasoning={"effort": "high"},
    ),
    "nemotron": ModelSpec(
        short_id="nemotron",
        family="nemotron",
        openrouter_id="nvidia/nemotron-3-ultra-550b-a55b",
        display_name="Nemotron-3-Ultra-550B",
        input_usd_per_m=0.50,
        output_usd_per_m=2.15,
        max_tokens=32768,
        temperature=0.4,
        reasoning={"effort": "high"},
    ),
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


# 55 fast, stratified official AlgoTune tasks across 12 scientific/CS domains (0% saturated).
ALGOTUNE_55_TASKS: list[TaskSpec] = [
    TaskSpec("graph_coloring_assign", "Discrete Opt", n_base=24, n_ood=34),
    TaskSpec("multi_dim_knapsack", "Discrete Opt", n_base=60, n_ood=90),
    TaskSpec("max_clique_cpsat", "Discrete Opt", n_base=14, n_ood=20),
    TaskSpec("graph_isomorphism", "Graphs", n_base=180, n_ood=320),
    TaskSpec("articulation_points", "Graphs", n_base=600, n_ood=1200),
    TaskSpec("minimum_volume_ellipsoid", "Convex Opt", n_base=18, n_ood=30),
    TaskSpec("cvar_projection", "Convex Opt", n_base=10, n_ood=16),
    TaskSpec("sparse_pca", "Convex/ML", n_base=350, n_ood=700),
    TaskSpec("ode_stiff_robertson", "ODE/PDE", n_base=30, n_ood=100),
    TaskSpec("feedback_controller_design", "Control/SDP", n_base=10, n_ood=16),
    TaskSpec("psd_cone_projection", "Matrix Ops", n_base=350, n_ood=595),
    TaskSpec("randomized_svd", "Matrix Ops", n_base=500, n_ood=850),
    TaskSpec("generalized_eigenvalues_real", "Matrix Ops", n_base=500, n_ood=850),
    TaskSpec("chebyshev_center", "Convex Opt", n_base=120, n_ood=204),
    TaskSpec("water_filling", "Convex Opt", n_base=500, n_ood=850),
    TaskSpec("power_control", "Convex Opt", n_base=30, n_ood=51),
    TaskSpec("robust_linear_program", "Convex Opt", n_base=5, n_ood=9),
    TaskSpec("set_cover", "Discrete Opt", n_base=45, n_ood=62),
    TaskSpec("max_independent_set_cpsat", "Discrete Opt", n_base=14, n_ood=19),
    TaskSpec("communicability", "Graphs", n_base=350, n_ood=595),
    TaskSpec("edge_expansion", "Graphs", n_base=3000, n_ood=5100),
    TaskSpec("minimum_spanning_tree", "Graphs", n_base=200, n_ood=340),
    TaskSpec("convolve2d_full_fill", "Signal Proc", n_base=5, n_ood=7),
    TaskSpec("correlate2d_full_fill", "Signal Proc", n_base=5, n_ood=7),
    TaskSpec("ode_brusselator", "ODE/PDE", n_base=80, n_ood=150),
    TaskSpec("ode_hodgkinhuxley", "ODE/PDE", n_base=8, n_ood=16),
    TaskSpec("pde_burgers1d", "ODE/PDE", n_base=8, n_ood=14),
    TaskSpec("wasserstein_dist", "Statistics", n_base=12000, n_ood=24000),
    TaskSpec("polynomial_real", "Numerical", n_base=350, n_ood=595),
    TaskSpec("kalman_filter", "Control/SDP", n_base=10, n_ood=18),
    TaskSpec("cholesky_factorization", "Matrix Ops", n_base=600, n_ood=1020),
    TaskSpec("qr_factorization", "Matrix Ops", n_base=350, n_ood=595),
    TaskSpec("svd", "Matrix Ops", n_base=200, n_ood=340),
    TaskSpec("eigenvectors_real", "Matrix Ops", n_base=350, n_ood=595),
    TaskSpec("eigenvalues_real", "Matrix Ops", n_base=250, n_ood=425),
    TaskSpec("matrix_exponential", "Matrix Ops", n_base=200, n_ood=340),
    TaskSpec("procrustes", "Matrix Ops", n_base=300, n_ood=510),
    TaskSpec("fft_cmplx_scipy_fftpack", "Signal Proc", n_base=512, n_ood=870),
    TaskSpec("dct_type_I_scipy_fftpack", "Signal Proc", n_base=512, n_ood=870),
    TaskSpec("firls", "Signal Proc", n_base=500, n_ood=850),
    TaskSpec("upfirdn1d", "Signal Proc", n_base=100, n_ood=170),
    TaskSpec("rotate_2d", "Signal Proc", n_base=400, n_ood=680),
    TaskSpec("dijkstra_from_indices", "Graphs", n_base=1000, n_ood=1700),
    TaskSpec("pagerank", "Graphs", n_base=1000, n_ood=1700),
    TaskSpec("max_flow_min_cost", "Graphs", n_base=30, n_ood=51),
    TaskSpec("graph_laplacian", "Graphs", n_base=1200, n_ood=2040),
    TaskSpec("min_weight_assignment", "Discrete Opt", n_base=350, n_ood=595),
    TaskSpec("tsp", "Discrete Opt", n_base=12, n_ood=20),
    TaskSpec("voronoi_diagram", "Geometry", n_base=1000, n_ood=1700),
    TaskSpec("lasso", "Convex/ML", n_base=150, n_ood=255),
    TaskSpec("group_lasso", "Convex/ML", n_base=30, n_ood=51),
    TaskSpec("qp", "Convex Opt", n_base=120, n_ood=204),
    TaskSpec("lp_box", "Convex Opt", n_base=120, n_ood=204),
    TaskSpec("markowitz", "Convex Opt", n_base=120, n_ood=204),
    TaskSpec("ode_lorenz96_nonchaotic", "ODE/PDE", n_base=30, n_ood=51),
]

ALGOTUNE_SCALE12_NAMES: list[str] = [
    "graph_coloring_assign", "multi_dim_knapsack", "minimum_volume_ellipsoid", "sparse_pca",
    "ode_stiff_robertson", "set_cover", "communicability", "convolve2d_full_fill",
    "cholesky_factorization", "max_flow_min_cost", "lasso", "qp",
]
TASKS_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in ALGOTUNE_55_TASKS}

# 25 fastest official ALE-Bench problems (TL=2-3s, 100-200 private_lite seeds; 0% saturated).
ALE_25_FAST_TASKS: list[str] = [
    "ahc002", "ahc006", "ahc009", "ahc010", "ahc004",
    "ahc005", "ahc007", "ahc012", "ahc021", "ahc024",
    "ahc026", "ahc028", "ahc032", "ahc034", "ahc039",
    "ahc041", "ahc042", "ahc044", "ahc046", "ahc015",
    "ahc027", "ahc001", "ahc003", "ahc008", "ahc020",
]
ALE_SCALE8_TASKS: list[str] = ALE_25_FAST_TASKS[:8]

SwarmMode = Literal["blackboard", "independent"]


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    k_families: int  # 1, 2, 3, or 4 distinct OSS model families
    swarm_size: int  # 4 or 16 agents
    roster: tuple[str, ...]
    mode: SwarmMode  # "blackboard" (free self-organizing swarm) | "independent" (no-board control)
    rounds: int = 3
    group_tag: str = ""
    description: str = ""
    temperatures: tuple[float, ...] = ()

    def get_temperatures(self) -> tuple[float, ...]:
        return self.temperatures if self.temperatures else (0.4,) * len(self.roster)


# 16 clean N=4 conditions (3 rounds x 4 agents = 12 LLM calls/task, ZERO predefined roles/org):
#   - 11 Free Self-Organizing Blackboard Swarming conditions across K = 1 -> 2 -> 3 -> 4 (0.00 -> 1.00 -> 1.50 -> 2.00 bits)
#   - 5 No-Board Independent controls (K=1 & K=4) isolating emergent swarming gain vs independent Best-of-N
SWARM_N4_CONDITIONS: list[ConditionSpec] = [
    # --- K = 1 (0.00 bits): Homogeneous Self-Organizing Swarm ---
    ConditionSpec("S4_K1_DDDD", 1, 4, ("deepseek", "deepseek", "deepseek", "deepseek"), "blackboard", 3, "swarm_k1", "Free blackboard swarm: DeepSeek x4 (1 family, 0.00b)"),
    ConditionSpec("S4_K1_KKKK", 1, 4, ("kimi", "kimi", "kimi", "kimi"), "blackboard", 3, "swarm_k1", "Free blackboard swarm: Kimi x4 (1 family, 0.00b)"),
    ConditionSpec("S4_K1_GGGG", 1, 4, ("glm", "glm", "glm", "glm"), "blackboard", 3, "swarm_k1", "Free blackboard swarm: GLM x4 (1 family, 0.00b)"),
    ConditionSpec("S4_K1_NNNN", 1, 4, ("nemotron", "nemotron", "nemotron", "nemotron"), "blackboard", 3, "swarm_k1", "Free blackboard swarm: Nemotron x4 (1 family, 0.00b)"),
    # --- K = 2 (1.00 bit): 2-Family Self-Organizing Swarm (exact 1/4 marginal balance) ---
    ConditionSpec("S4_K2_DDKK", 2, 4, ("deepseek", "deepseek", "kimi", "kimi"), "blackboard", 3, "swarm_k2", "Free blackboard swarm: D+D+K+K (2 families, 1.00b)"),
    ConditionSpec("S4_K2_GGNN", 2, 4, ("glm", "glm", "nemotron", "nemotron"), "blackboard", 3, "swarm_k2", "Free blackboard swarm: G+G+N+N (2 families, 1.00b)"),
    # --- K = 3 (1.50 bits): 3-Family Self-Organizing Swarm (exact 1/4 marginal balance across 4 cyclic rosters) ---
    ConditionSpec("S4_K3_DDKG", 3, 4, ("deepseek", "deepseek", "kimi", "glm"), "blackboard", 3, "swarm_k3", "Free blackboard swarm: D+D+K+G (3 families, 1.50b)"),
    ConditionSpec("S4_K3_KKGN", 3, 4, ("kimi", "kimi", "glm", "nemotron"), "blackboard", 3, "swarm_k3", "Free blackboard swarm: K+K+G+N (3 families, 1.50b)"),
    ConditionSpec("S4_K3_GGND", 3, 4, ("glm", "glm", "nemotron", "deepseek"), "blackboard", 3, "swarm_k3", "Free blackboard swarm: G+G+N+D (3 families, 1.50b)"),
    ConditionSpec("S4_K3_NNDK", 3, 4, ("nemotron", "nemotron", "deepseek", "kimi"), "blackboard", 3, "swarm_k3", "Free blackboard swarm: N+N+D+K (3 families, 1.50b)"),
    # --- K = 4 (2.00 bits): Full 4-Family Self-Organizing Swarm ---
    ConditionSpec("S4_K4_DKGN", 4, 4, ("deepseek", "kimi", "glm", "nemotron"), "blackboard", 3, "swarm_k4", "Free blackboard swarm: D+K+G+N (4 families, 2.00b)"),
    # --- No-Board Independent Controls (zero inter-agent interaction; isolates Swarming vs Best-of-N) ---
    ConditionSpec("I4_K1_DDDD", 1, 4, ("deepseek", "deepseek", "deepseek", "deepseek"), "independent", 3, "indep_k1", "Independent no-board control: DeepSeek x4"),
    ConditionSpec("I4_K1_KKKK", 1, 4, ("kimi", "kimi", "kimi", "kimi"), "independent", 3, "indep_k1", "Independent no-board control: Kimi x4"),
    ConditionSpec("I4_K1_GGGG", 1, 4, ("glm", "glm", "glm", "glm"), "independent", 3, "indep_k1", "Independent no-board control: GLM x4"),
    ConditionSpec("I4_K1_NNNN", 1, 4, ("nemotron", "nemotron", "nemotron", "nemotron"), "independent", 3, "indep_k1", "Independent no-board control: Nemotron x4"),
    ConditionSpec("I4_K4_DKGN", 4, 4, ("deepseek", "kimi", "glm", "nemotron"), "independent", 3, "indep_k4", "Independent no-board control: D+K+G+N"),
]

# N = 16 Large-Scale Self-Organizing Swarming (16 agents x 3 rounds = 48 calls/task, exact 1/4 marginal balance)
SWARM_N16_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("S16_K1_D16", 1, 16, ("deepseek",) * 16, "blackboard", 3, "scale16_k1", "Free N=16 blackboard swarm: DeepSeek x16 (1 family)"),
    ConditionSpec("S16_K1_K16", 1, 16, ("kimi",) * 16, "blackboard", 3, "scale16_k1", "Free N=16 blackboard swarm: Kimi x16 (1 family)"),
    ConditionSpec("S16_K1_G16", 1, 16, ("glm",) * 16, "blackboard", 3, "scale16_k1", "Free N=16 blackboard swarm: GLM x16 (1 family)"),
    ConditionSpec("S16_K1_N16", 1, 16, ("nemotron",) * 16, "blackboard", 3, "scale16_k1", "Free N=16 blackboard swarm: Nemotron x16 (1 family)"),
    ConditionSpec("S16_K4_DKGN4", 4, 16, ("deepseek", "kimi", "glm", "nemotron") * 4, "blackboard", 3, "scale16_k4", "Free N=16 blackboard swarm: 4D+4K+4G+4N (4 families)"),
]

# Depth-vs-Breadth sequential self-revision ablation (1 agent x 12 sequential turns = strictly 12 calls)
SEQUENTIAL_ABLATION_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("S1_R12_K", 1, 1, ("kimi",), "independent", 12, "seq_1x12", "Single Kimi-K3.1-Pro x 12 sequential self-revision turns (12 calls)"),
]

# V3 Full-Harness Equal-Strength 3-OSS-Family Swarming (DeepSeek + Kimi + GLM, ZERO Nemotron, uniform reasoning=high):
#   - Progressive heterogeneity at N = 3 x 4 rounds = 12 calls (exact 1/3 D + 1/3 K + 1/3 G balance at K=1, K=2, K=3!)
#   - Multi-point Swarm-Size Scaling Law at N = 3 -> 6 -> 12 -> 18 (all x 4 rounds, exact 1/3 D + 1/3 K + 1/3 G balance!)
V3_N3_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N3_K1_DDD", 1, 3, ("deepseek", "deepseek", "deepseek"), "blackboard", 4, "v3_n3_k1", "V3 full-harness N=3 K=1: DeepSeek x3 (0.00b)"),
    ConditionSpec("V3_N3_K1_KKK", 1, 3, ("kimi", "kimi", "kimi"), "blackboard", 4, "v3_n3_k1", "V3 full-harness N=3 K=1: Kimi x3 (0.00b)"),
    ConditionSpec("V3_N3_K1_GGG", 1, 3, ("glm", "glm", "glm"), "blackboard", 4, "v3_n3_k1", "V3 full-harness N=3 K=1: GLM x3 (0.00b)"),
    ConditionSpec("V3_N3_K2_DDK", 2, 3, ("deepseek", "deepseek", "kimi"), "blackboard", 4, "v3_n3_k2", "V3 full-harness N=3 K=2: D+D+K (0.92b)"),
    ConditionSpec("V3_N3_K2_KKG", 2, 3, ("kimi", "kimi", "glm"), "blackboard", 4, "v3_n3_k2", "V3 full-harness N=3 K=2: K+K+G (0.92b)"),
    ConditionSpec("V3_N3_K2_GGD", 2, 3, ("glm", "glm", "deepseek"), "blackboard", 4, "v3_n3_k2", "V3 full-harness N=3 K=2: G+G+D (0.92b)"),
    ConditionSpec("V3_N3_K3_DKG", 3, 3, ("deepseek", "kimi", "glm"), "blackboard", 4, "v3_n3_k3", "V3 full-harness N=3 K=3: D+K+G (1.58b)"),
]

V3_N6_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N6_K1_D6", 1, 6, ("deepseek",) * 6, "blackboard", 4, "v3_n6_k1", "V3 full-harness N=6 K=1: DeepSeek x6"),
    ConditionSpec("V3_N6_K1_K6", 1, 6, ("kimi",) * 6, "blackboard", 4, "v3_n6_k1", "V3 full-harness N=6 K=1: Kimi x6"),
    ConditionSpec("V3_N6_K1_G6", 1, 6, ("glm",) * 6, "blackboard", 4, "v3_n6_k1", "V3 full-harness N=6 K=1: GLM x6"),
    ConditionSpec("V3_N6_K3_DKG2", 3, 6, ("deepseek", "kimi", "glm") * 2, "blackboard", 4, "v3_n6_k3", "V3 full-harness N=6 K=3: 2D+2K+2G"),
]

V3_N12_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N12_K1_D12", 1, 12, ("deepseek",) * 12, "blackboard", 4, "v3_n12_k1", "V3 full-harness N=12 K=1: DeepSeek x12"),
    ConditionSpec("V3_N12_K1_K12", 1, 12, ("kimi",) * 12, "blackboard", 4, "v3_n12_k1", "V3 full-harness N=12 K=1: Kimi x12"),
    ConditionSpec("V3_N12_K1_G12", 1, 12, ("glm",) * 12, "blackboard", 4, "v3_n12_k1", "V3 full-harness N=12 K=1: GLM x12"),
    ConditionSpec("V3_N12_K3_DKG4", 3, 12, ("deepseek", "kimi", "glm") * 4, "blackboard", 4, "v3_n12_k3", "V3 full-harness N=12 K=3: 4D+4K+4G"),
]

V3_N18_CONDITIONS: list[ConditionSpec] = [
    ConditionSpec("V3_N18_K1_D18", 1, 18, ("deepseek",) * 18, "blackboard", 4, "v3_n18_k1", "V3 full-harness N=18 K=1: DeepSeek x18"),
    ConditionSpec("V3_N18_K1_K18", 1, 18, ("kimi",) * 18, "blackboard", 4, "v3_n18_k1", "V3 full-harness N=18 K=1: Kimi x18"),
    ConditionSpec("V3_N18_K1_G18", 1, 18, ("glm",) * 18, "blackboard", 4, "v3_n18_k1", "V3 full-harness N=18 K=1: GLM x18"),
    ConditionSpec("V3_N18_K3_DKG6", 3, 18, ("deepseek", "kimi", "glm") * 6, "blackboard", 4, "v3_n18_k3", "V3 full-harness N=18 K=3: 6D+6K+6G"),
]

V3_SCALE_CONDITIONS: list[ConditionSpec] = list(V3_N6_CONDITIONS) + list(V3_N12_CONDITIONS)

ALL_CONDITIONS: list[ConditionSpec] = (
    list(SWARM_N4_CONDITIONS)
    + list(SWARM_N16_CONDITIONS)
    + list(SEQUENTIAL_ABLATION_CONDITIONS)
    + list(V3_N3_CONDITIONS)
    + list(V3_N6_CONDITIONS)
    + list(V3_N12_CONDITIONS)
    + list(V3_N18_CONDITIONS)
)
CONDITIONS_BY_ID: dict[str, ConditionSpec] = {c.condition_id: c for c in ALL_CONDITIONS}
SWARM_N4_IDS: list[str] = [c.condition_id for c in SWARM_N4_CONDITIONS]
SWARM_N4_FREE_CONDITIONS: list[ConditionSpec] = [c for c in SWARM_N4_CONDITIONS if c.mode == "blackboard"]
SWARM_N4_FREE_IDS: list[str] = [c.condition_id for c in SWARM_N4_FREE_CONDITIONS]
SWARM_N16_IDS: list[str] = [c.condition_id for c in SWARM_N16_CONDITIONS]
V3_N3_IDS: list[str] = [c.condition_id for c in V3_N3_CONDITIONS]
V3_N6_IDS: list[str] = [c.condition_id for c in V3_N6_CONDITIONS]
V3_N12_IDS: list[str] = [c.condition_id for c in V3_N12_CONDITIONS]
V3_N18_IDS: list[str] = [c.condition_id for c in V3_N18_CONDITIONS]
V3_SCALE_IDS: list[str] = [c.condition_id for c in V3_SCALE_CONDITIONS]
