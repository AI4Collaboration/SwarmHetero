"""Experiment configurations: strictly DeepSeek, Kimi, and GLM OSS models via OpenRouter."""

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
    family: Literal["deepseek", "kimi", "glm"]
    openrouter_id: str
    display_name: str
    input_usd_per_m: float
    output_usd_per_m: float
    max_tokens: int = 16384
    temperature: float = 0.4
    reasoning: dict | None = None


# Strictly restricted to the 3 OSS families (DeepSeek, Kimi, GLM) verified callable on OpenRouter.
MODELS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        short_id="deepseek",
        family="deepseek",
        openrouter_id="deepseek/deepseek-v4.1-flash-1017",
        display_name="DeepSeek-V4.1-Flash",
        input_usd_per_m=0.02,
        output_usd_per_m=0.20,
        max_tokens=36000,
        temperature=0.4,
        reasoning={"effort": "low"},
    ),
    "kimi": ModelSpec(
        short_id="kimi",
        family="kimi",
        openrouter_id="moonshotai/kimi-k3.1-pro",
        display_name="Kimi-K3.1-Pro",
        input_usd_per_m=0.25,
        output_usd_per_m=8.80,
        max_tokens=16384,
        temperature=0.4,
        reasoning={"effort": "medium"},
    ),
    "glm": ModelSpec(
        short_id="glm",
        family="glm",
        openrouter_id="z-ai/glm-5.3",
        display_name="GLM-5.3",
        input_usd_per_m=0.07,
        output_usd_per_m=1.40,
        max_tokens=32768,
        temperature=0.4,
        reasoning={"effort": "low"},
    ),
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    category: str
    n_base: int
    n_ood: int
    n_dev: int = 6
    n_test: int = 12
    n_ood_eval: int = 6
    dev_seed_start: int = 1000
    test_seed_start: int = 2000
    ood_seed_start: int = 3000


# 10 stratified challenging AlgoTune tasks spanning 6 domains (Pilot / Mechanism Deep-Dive suite).
PILOT_TASKS: list[TaskSpec] = [
    TaskSpec("graph_coloring_assign", "Discrete Opt", n_base=24, n_ood=34),
    TaskSpec("multi_dim_knapsack", "Discrete Opt", n_base=60, n_ood=90),
    TaskSpec("max_clique_cpsat", "Discrete Opt", n_base=14, n_ood=20),
    TaskSpec("graph_isomorphism", "Graphs", n_base=180, n_ood=320),
    TaskSpec("articulation_points", "Graphs", n_base=600, n_ood=1200),
    TaskSpec("minimum_volume_ellipsoid", "Convex Opt", n_base=18, n_ood=30),
    TaskSpec("cvar_projection", "Convex Opt", n_base=10, n_ood=16),
    TaskSpec("sparse_pca", "Convex/ML", n_base=350, n_ood=700),
    TaskSpec("ode_stiff_robertson", "Stiff ODE", n_base=30, n_ood=100),
    TaskSpec("feedback_controller_design", "Control/SDP", n_base=10, n_ood=16),
]

# 20 additional stratified AlgoTune tasks covering Matrix Ops, Convex Opt, Discrete Opt,
# Graphs, Signal Processing, ODE/PDE, Statistics/Numerical, and Control (30 tasks total).
EXTENDED_20_TASKS: list[TaskSpec] = [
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
]

ALL_30_TASKS: list[TaskSpec] = PILOT_TASKS + EXTENDED_20_TASKS
TASKS_BY_NAME: dict[str, TaskSpec] = {t.name: t for t in ALL_30_TASKS}

HarnessLevel = Literal["H0_base", "H1_persona", "P2_cognitive", "H2_skills", "H3_harness"]
TopologyType = Literal[
    "isolated",
    "shared_pool",
    "island_crossover",
    "discuss_critique",
    "debate_2round",
    "role_pipeline",
]


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    weight_level: str  # W0, W1, W2
    roster: tuple[str, str, str]  # 3 agent model short_ids (for role_pipeline: [Architect, Kernel, Auditor])
    harness_level: HarnessLevel
    topology: TopologyType
    rounds: int = 4
    group_tag: str = ""
    description: str = ""
    temperatures: tuple[float, float, float] = (0.4, 0.4, 0.4)


# Original 15 pilot conditions (completed in results/pilot_v1).
PILOT_CONDITIONS: list[ConditionSpec] = [
    # --- Axis A: Progressive Weights Diversity (fixed H0_base, island_crossover) ---
    ConditionSpec(
        "W0_D_H0_island", "W0", ("deepseek", "deepseek", "deepseek"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="Homogeneous DeepSeek (1 family, H0 base)"
    ),
    ConditionSpec(
        "W0_K_H0_island", "W0", ("kimi", "kimi", "kimi"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="Homogeneous Kimi (1 family, H0 base)"
    ),
    ConditionSpec(
        "W0_G_H0_island", "W0", ("glm", "glm", "glm"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="Homogeneous GLM (1 family, H0 base)"
    ),
    ConditionSpec(
        "W1_DDK_H0_island", "W1", ("deepseek", "deepseek", "kimi"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="2-family mix D+D+K (H0 base, island)"
    ),
    ConditionSpec(
        "W1_KKG_H0_island", "W1", ("kimi", "kimi", "glm"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="2-family mix K+K+G (H0 base, island)"
    ),
    ConditionSpec(
        "W1_GGD_H0_island", "W1", ("glm", "glm", "deepseek"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="2-family mix G+G+D (H0 base, island)"
    ),
    ConditionSpec(
        "W2_DKG_H0_island", "W2", ("deepseek", "kimi", "glm"), "H0_base", "island_crossover",
        group_tag="weights_ladder", description="3-family full weights diversity D+K+G (H0 base, island)"
    ),
    # --- Axis B: Progressive Prompt/Skill/Harness/Tool Diversity (fixed single model GLM-5.3) ---
    ConditionSpec(
        "W0_G_H1_persona_island", "W0", ("glm", "glm", "glm"), "H1_persona", "island_crossover",
        group_tag="harness_ladder_glm", description="Homogeneous GLM + surface persona diversity (H1)"
    ),
    ConditionSpec(
        "W0_G_H2_skills_island", "W0", ("glm", "glm", "glm"), "H2_skills", "island_crossover",
        group_tag="harness_ladder_glm", description="Homogeneous GLM + functional algorithmic skills (H2)"
    ),
    ConditionSpec(
        "W0_G_H3_harness_island", "W0", ("glm", "glm", "glm"), "H3_harness", "island_crossover",
        group_tag="harness_ladder_glm", description="Homogeneous GLM + skills + asymmetric tools & workflows (H3)"
    ),
    # --- Replication of H0 -> H3 on DeepSeek ---
    ConditionSpec(
        "W0_D_H3_harness_island", "W0", ("deepseek", "deepseek", "deepseek"), "H3_harness", "island_crossover",
        group_tag="harness_replication_ds", description="Homogeneous DeepSeek + full H3 harness diversity"
    ),
    # --- Combined 2D Full Diversity + Initial Topology Controls ---
    ConditionSpec(
        "W2_DKG_H3_island", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "island_crossover",
        group_tag="full_2d_and_topology", description="Full 2D diversity: 3 families + H3 (island+crossover)"
    ),
    ConditionSpec(
        "W2_DKG_H3_isolated", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "isolated",
        group_tag="full_2d_and_topology", description="Full 2D diversity under Isolated Parallel (no communication)"
    ),
    ConditionSpec(
        "W2_DKG_H3_shared", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "shared_pool",
        group_tag="full_2d_and_topology", description="Full 2D diversity under Verifier-Gated Shared-Pool Relay"
    ),
    ConditionSpec(
        "W0_G_H0_isolated", "W0", ("glm", "glm", "glm"), "H0_base", "isolated",
        group_tag="full_2d_and_topology", description="Homogeneous GLM H0 under Isolated Parallel control"
    ),
]

# Phase 1 Mechanism Deep-Dive: 30 new conditions completing ALL W0/W1/W2 x 6-mechanism cells (strictly 12 calls/task).
PHASE1_MECH_CONDITIONS: list[ConditionSpec] = [
    # --- Complete W0 Isolated & Shared-Pool Controls (H0_base) ---
    ConditionSpec(
        "W0_D_H0_isolated", "W0", ("deepseek", "deepseek", "deepseek"), "H0_base", "isolated",
        group_tag="w0_mech_controls", description="Homogeneous DeepSeek H0 Isolated Parallel"
    ),
    ConditionSpec(
        "W0_K_H0_isolated", "W0", ("kimi", "kimi", "kimi"), "H0_base", "isolated",
        group_tag="w0_mech_controls", description="Homogeneous Kimi H0 Isolated Parallel"
    ),
    ConditionSpec(
        "W0_D_H0_shared", "W0", ("deepseek", "deepseek", "deepseek"), "H0_base", "shared_pool",
        group_tag="w0_mech_controls", description="Homogeneous DeepSeek H0 Shared-Pool Relay"
    ),
    ConditionSpec(
        "W0_K_H0_shared", "W0", ("kimi", "kimi", "kimi"), "H0_base", "shared_pool",
        group_tag="w0_mech_controls", description="Homogeneous Kimi H0 Shared-Pool Relay"
    ),
    ConditionSpec(
        "W0_G_H0_shared", "W0", ("glm", "glm", "glm"), "H0_base", "shared_pool",
        group_tag="w0_mech_controls", description="Homogeneous GLM H0 Shared-Pool Relay"
    ),
    # --- Complete H2_skills replication across ALL 3 OSS models ---
    ConditionSpec(
        "W0_D_H2_skills_island", "W0", ("deepseek", "deepseek", "deepseek"), "H2_skills", "island_crossover",
        group_tag="harness_replication", description="Homogeneous DeepSeek + H2 functional algorithmic skills"
    ),
    ConditionSpec(
        "W0_K_H2_skills_island", "W0", ("kimi", "kimi", "kimi"), "H2_skills", "island_crossover",
        group_tag="harness_replication", description="Homogeneous Kimi + H2 functional algorithmic skills"
    ),
    # --- Complete W1 (2-family) Mechanism Controls: Isolated vs Shared-Pool vs Discuss-Critique ---
    ConditionSpec(
        "W1_DDK_H0_isolated", "W1", ("deepseek", "deepseek", "kimi"), "H0_base", "isolated",
        group_tag="w1_mechanisms", description="2-family D+D+K Isolated Parallel (zero communication)"
    ),
    ConditionSpec(
        "W1_KKG_H0_isolated", "W1", ("kimi", "kimi", "glm"), "H0_base", "isolated",
        group_tag="w1_mechanisms", description="2-family K+K+G Isolated Parallel (zero communication)"
    ),
    ConditionSpec(
        "W1_GGD_H0_isolated", "W1", ("glm", "glm", "deepseek"), "H0_base", "isolated",
        group_tag="w1_mechanisms", description="2-family G+G+D Isolated Parallel (zero communication)"
    ),
    ConditionSpec(
        "W1_DDK_H0_shared", "W1", ("deepseek", "deepseek", "kimi"), "H0_base", "shared_pool",
        group_tag="w1_mechanisms", description="2-family D+D+K Shared-Pool Code Relay"
    ),
    ConditionSpec(
        "W1_KKG_H0_shared", "W1", ("kimi", "kimi", "glm"), "H0_base", "shared_pool",
        group_tag="w1_mechanisms", description="2-family K+K+G Shared-Pool Code Relay"
    ),
    ConditionSpec(
        "W1_GGD_H0_shared", "W1", ("glm", "glm", "deepseek"), "H0_base", "shared_pool",
        group_tag="w1_mechanisms", description="2-family G+G+D Shared-Pool Code Relay"
    ),
    ConditionSpec(
        "W1_DDK_H0_discuss", "W1", ("deepseek", "deepseek", "kimi"), "H0_base", "discuss_critique",
        group_tag="w1_mechanisms", description="2-family D+D+K 1-Round Cross-Model Critique -> Code (9 code / 3 talk)"
    ),
    ConditionSpec(
        "W1_KKG_H0_discuss", "W1", ("kimi", "kimi", "glm"), "H0_base", "discuss_critique",
        group_tag="w1_mechanisms", description="2-family K+K+G 1-Round Cross-Model Critique -> Code (9 code / 3 talk)"
    ),
    ConditionSpec(
        "W1_GGD_H0_discuss", "W1", ("glm", "glm", "deepseek"), "H0_base", "discuss_critique",
        group_tag="w1_mechanisms", description="2-family G+G+D 1-Round Cross-Model Critique -> Code (9 code / 3 talk)"
    ),
    # --- Complete W2 (3-family DKG) 6-Mechanism Spectrum under H0_base ---
    ConditionSpec(
        "W2_DKG_H0_isolated", "W2", ("deepseek", "kimi", "glm"), "H0_base", "isolated",
        group_tag="w2_h0_mechanisms", description="3-family D+K+G H0 Isolated Parallel (12 code / 0 talk)"
    ),
    ConditionSpec(
        "W2_DKG_H0_shared", "W2", ("deepseek", "kimi", "glm"), "H0_base", "shared_pool",
        group_tag="w2_h0_mechanisms", description="3-family D+K+G H0 Shared-Pool Relay (12 code / 0 talk)"
    ),
    ConditionSpec(
        "W2_DKG_H0_discuss", "W2", ("deepseek", "kimi", "glm"), "H0_base", "discuss_critique",
        group_tag="w2_h0_mechanisms", description="3-family D+K+G H0 1-Round Critique Discussion (9 code / 3 talk)"
    ),
    ConditionSpec(
        "W2_DKG_H0_debate2", "W2", ("deepseek", "kimi", "glm"), "H0_base", "debate_2round",
        group_tag="w2_h0_mechanisms", description="3-family D+K+G H0 2-Round Debate & Rebuttal (6 code / 6 talk)"
    ),
    # --- Complete W2 (3-family DKG) Full-2D Mechanism Spectrum under H3_harness + Pipelines ---
    ConditionSpec(
        "W2_DKG_H3_discuss", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "discuss_critique",
        group_tag="w2_h3_mechanisms", description="Full 2D D+K+G H3 1-Round Critique Discussion (9 code / 3 talk)"
    ),
    ConditionSpec(
        "W2_DKG_H3_debate2", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "debate_2round",
        group_tag="w2_h3_mechanisms", description="Full 2D D+K+G H3 2-Round Debate & Rebuttal (6 code / 6 talk)"
    ),
    ConditionSpec(
        "W2_DKG_H3_pipeline_aligned", "W2", ("deepseek", "kimi", "glm"), "H3_harness", "role_pipeline",
        group_tag="pipeline_ablation", description="Role-Aligned Sequential Pipeline: Architect[D] -> Kernel[K] -> Auditor[G]"
    ),
    ConditionSpec(
        "W2_DKG_H3_pipeline_swapped", "W2", ("kimi", "glm", "deepseek"), "H3_harness", "role_pipeline",
        group_tag="pipeline_ablation", description="Role-Mismatched Pipeline Control: Architect[K] -> Kernel[G] -> Auditor[D]"
    ),
    # --- Homogeneous H3 Controls for Shared-Pool, Discuss-Critique, and Role-Pipeline ---
    ConditionSpec(
        "W0_G_H3_shared", "W0", ("glm", "glm", "glm"), "H3_harness", "shared_pool",
        group_tag="w0_h3_controls", description="Homogeneous GLM H3 Shared-Pool Relay control"
    ),
    ConditionSpec(
        "W0_D_H3_shared", "W0", ("deepseek", "deepseek", "deepseek"), "H3_harness", "shared_pool",
        group_tag="w0_h3_controls", description="Homogeneous DeepSeek H3 Shared-Pool Relay control"
    ),
    ConditionSpec(
        "W0_G_H3_discuss", "W0", ("glm", "glm", "glm"), "H3_harness", "discuss_critique",
        group_tag="w0_h3_controls", description="Homogeneous GLM H3 1-Round Critique Discussion control"
    ),
    ConditionSpec(
        "W0_D_H3_discuss", "W0", ("deepseek", "deepseek", "deepseek"), "H3_harness", "discuss_critique",
        group_tag="w0_h3_controls", description="Homogeneous DeepSeek H3 1-Round Critique Discussion control"
    ),
    ConditionSpec(
        "W0_G_H3_pipeline", "W0", ("glm", "glm", "glm"), "H3_harness", "role_pipeline",
        group_tag="pipeline_ablation", description="Homogeneous GLM executing Architect -> Kernel -> Auditor pipeline"
    ),
    ConditionSpec(
        "W0_D_H3_pipeline", "W0", ("deepseek", "deepseek", "deepseek"), "H3_harness", "role_pipeline",
        group_tag="pipeline_ablation", description="Homogeneous DeepSeek executing Architect -> Kernel -> Auditor pipeline"
    ),
]

# Phase 4 Prompting-to-Harness Diversity Ladder (exact roster-balanced 1/3 D + 1/3 K + 1/3 G across 6 rungs):
# B0: H0_base -> B1: P1_temp (sampling) -> B2: H1_persona (surface) -> B3: P2_cognitive (divergent strategy)
# -> B4: H2_skills (domain skills) -> B5: H3_harness (asymmetric diagnostic tools)
PROMPT_DIV_CONDITIONS: list[ConditionSpec] = [
    # B1: Sampling / Temperature Diversity (identical H0_base prompt, T = 0.1 / 0.5 / 0.9)
    ConditionSpec(
        "W0_D_P1_temp_island", "W0", ("deepseek", "deepseek", "deepseek"), "H0_base", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous DeepSeek + temperature diversity (0.1/0.5/0.9)",
        temperatures=(0.1, 0.5, 0.9),
    ),
    ConditionSpec(
        "W0_K_P1_temp_island", "W0", ("kimi", "kimi", "kimi"), "H0_base", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous Kimi + temperature diversity (0.1/0.5/0.9)",
        temperatures=(0.1, 0.5, 0.9),
    ),
    ConditionSpec(
        "W0_G_P1_temp_island", "W0", ("glm", "glm", "glm"), "H0_base", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous GLM + temperature diversity (0.1/0.5/0.9)",
        temperatures=(0.1, 0.5, 0.9),
    ),
    # B2: Complete H1_persona across DeepSeek & Kimi (GLM already completed)
    ConditionSpec(
        "W0_D_H1_persona_island", "W0", ("deepseek", "deepseek", "deepseek"), "H1_persona", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous DeepSeek + surface persona diversity (H1)",
    ),
    ConditionSpec(
        "W0_K_H1_persona_island", "W0", ("kimi", "kimi", "kimi"), "H1_persona", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous Kimi + surface persona diversity (H1)",
    ),
    # B3: Pure Domain-General Cognitive / Anti-Consensus Prompting Diversity (zero domain skills, zero extra tools)
    ConditionSpec(
        "W0_D_P2_cognitive_island", "W0", ("deepseek", "deepseek", "deepseek"), "P2_cognitive", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous DeepSeek + divergent cognitive-strategy prompting (P2)",
    ),
    ConditionSpec(
        "W0_K_P2_cognitive_island", "W0", ("kimi", "kimi", "kimi"), "P2_cognitive", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous Kimi + divergent cognitive-strategy prompting (P2)",
    ),
    ConditionSpec(
        "W0_G_P2_cognitive_island", "W0", ("glm", "glm", "glm"), "P2_cognitive", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous GLM + divergent cognitive-strategy prompting (P2)",
    ),
    # B5: Complete H3_harness on Kimi (DeepSeek & GLM already defined in PILOT_CONDITIONS)
    ConditionSpec(
        "W0_K_H3_harness_island", "W0", ("kimi", "kimi", "kimi"), "H3_harness", "island_crossover",
        group_tag="prompt_div_ladder", description="Homogeneous Kimi + full H3 asymmetric diagnostic harness",
    ),
]

ALL_CONDITIONS: list[ConditionSpec] = PILOT_CONDITIONS + PHASE1_MECH_CONDITIONS + PROMPT_DIV_CONDITIONS
CONDITIONS_BY_ID: dict[str, ConditionSpec] = {c.condition_id: c for c in ALL_CONDITIONS}

# Full 6-rung x 3-model = 18-condition roster-balanced Axis B Prompting-to-Harness ladder
AXIS_B_RUNGS: dict[str, tuple[str, str, str]] = {
    "B0_H0_base": ("W0_D_H0_island", "W0_K_H0_island", "W0_G_H0_island"),
    "B1_P1_temp": ("W0_D_P1_temp_island", "W0_K_P1_temp_island", "W0_G_P1_temp_island"),
    "B2_H1_persona": ("W0_D_H1_persona_island", "W0_K_H1_persona_island", "W0_G_H1_persona_island"),
    "B3_P2_cognitive": ("W0_D_P2_cognitive_island", "W0_K_P2_cognitive_island", "W0_G_P2_cognitive_island"),
    "B4_H2_skills": ("W0_D_H2_skills_island", "W0_K_H2_skills_island", "W0_G_H2_skills_island"),
    "B5_H3_harness": ("W0_D_H3_harness_island", "W0_K_H3_harness_island", "W0_G_H3_harness_island"),
}
AXIS_B_ALL_IDS: list[str] = [cid for trio in AXIS_B_RUNGS.values() for cid in trio]
AXIS_B_NEW_IDS: list[str] = [
    "W0_D_P1_temp_island", "W0_K_P1_temp_island", "W0_G_P1_temp_island",
    "W0_D_H1_persona_island", "W0_K_H1_persona_island",
    "W0_D_P2_cognitive_island", "W0_K_P2_cognitive_island", "W0_G_P2_cognitive_island",
    "W0_K_H2_skills_island",
    "W0_D_H3_harness_island", "W0_K_H3_harness_island", "W0_G_H3_harness_island",
]

# Core 16 paper conditions scaled across all 30 stratified AlgoTune tasks (480 runs, zero random seeds).
SCALE30_CORE_IDS: list[str] = [
    # Axis A: Exact roster-balanced W0 -> W1 -> W2 (H0_base, island_crossover)
    "W0_D_H0_island",
    "W0_K_H0_island",
    "W0_G_H0_island",
    "W1_DDK_H0_island",
    "W1_KKG_H0_island",
    "W1_GGD_H0_island",
    "W2_DKG_H0_island",
    # Axis B: Decorative Persona (H1) vs Functional Skills (H2) on single models
    "W0_G_H1_persona_island",
    "W0_G_H2_skills_island",
    "W0_D_H2_skills_island",
    # Axis C: Headline Harness x Collaboration Inversion (H0 vs H3 across Isolated/Shared/Discuss/Debate2)
    "W2_DKG_H0_isolated",
    "W2_DKG_H0_discuss",
    "W2_DKG_H3_isolated",
    "W2_DKG_H3_shared",
    "W2_DKG_H3_discuss",
    "W2_DKG_H3_debate2",
]
SCALE30_CORE_CONDITIONS: list[ConditionSpec] = [CONDITIONS_BY_ID[cid] for cid in SCALE30_CORE_IDS]
