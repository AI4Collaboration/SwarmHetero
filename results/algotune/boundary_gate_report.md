# Progressive Diversification of OSS LLM Swarms on AlgoTune (Pilot Report)

- **Models (OpenRouter OSS only)**: DeepSeek-V4.1-Flash (`deepseek/deepseek-v4.1-flash-1017`), Kimi-K3.1-Pro (`moonshotai/kimi-k3.1-pro`), GLM-5.3 (`z-ai/glm-5.3`)
- **Tasks (10)**: graph_coloring_assign, multi_dim_knapsack, max_clique_cpsat, graph_isomorphism, articulation_points, minimum_volume_ellipsoid, cvar_projection, sparse_pca, ode_stiff_robertson, feedback_controller_design
- **Matched Budget**: N=3 agents x R=4 rounds = 12 proposals/evaluations per task per condition
- **Total Pilot Spend**: $0.99

## 1. Full Condition Summary (Sealed Test & OOD Scale-Up)

| Condition | Roster | Harness | Topology | Test HM | Test GM | OOD HM | OOD GM | >=2x (%) | K*_valid | H_paradigm | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_G_H3_harness_island` | glm+glm+glm | H3_harness | island_crossover | 6.50x | 28.27x | 5.63x | 31.31x | 90% | 2.26 | 1.16 | $0.99 |

## 3. Paired Bootstrap Comparisons & Wilcoxon Tests

| Comparison | A | B | Diff (A-B) [95% CI] | Ratio (A/B) [95% CI] | Wilcoxon p | W/L/T |
|---|---:|---:|---|---|---:|---|
