# Progressive Diversification of OSS LLM Swarms on AlgoTune (Pilot Report)

- **Models (OpenRouter OSS only)**: DeepSeek-V4.1-Flash (`deepseek/deepseek-v4.1-flash-1017`), Kimi-K3.1-Pro (`moonshotai/kimi-k3.1-pro`), GLM-5.3 (`z-ai/glm-5.3`)
- **Tasks (20)**: psd_cone_projection, randomized_svd, generalized_eigenvalues_real, chebyshev_center, water_filling, power_control, robust_linear_program, set_cover, max_independent_set_cpsat, communicability, edge_expansion, minimum_spanning_tree, convolve2d_full_fill, correlate2d_full_fill, ode_brusselator, ode_hodgkinhuxley, pde_burgers1d, wasserstein_dist, polynomial_real, kalman_filter
- **Matched Budget**: N=3 agents x R=4 rounds = 12 proposals/evaluations per task per condition
- **Total Pilot Spend**: $49.90

## 1. Full Condition Summary (Sealed Test & OOD Scale-Up)

| Condition | Roster | Harness | Topology | Test HM | Test GM | OOD HM | OOD GM | >=2x (%) | K*_valid | H_paradigm | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_G_H3_harness_island` | glm+glm+glm | H3_harness | island_crossover | 4.21x | 18.37x | 4.15x | 18.23x | 85% | 2.26 | 1.01 | $1.06 |
| `W0_D_H3_harness_island` | deepseek+deepseek+deepseek | H3_harness | island_crossover | 8.00x | 75.09x | 8.39x | 84.77x | 95% | 2.49 | 1.06 | $0.93 |
| `W0_K_H2_skills_island` | kimi+kimi+kimi | H2_skills | island_crossover | 6.20x | 48.65x | 6.04x | 48.89x | 90% | 2.09 | 1.09 | $9.12 |
| `W0_D_P1_temp_island` | deepseek+deepseek+deepseek | H0_base | island_crossover | 13.58x | 65.49x | 13.34x | 64.91x | 100% | 2.57 | 1.10 | $0.95 |
| `W0_K_P1_temp_island` | kimi+kimi+kimi | H0_base | island_crossover | 6.08x | 49.52x | 5.73x | 46.34x | 90% | 1.91 | 0.71 | $8.57 |
| `W0_G_P1_temp_island` | glm+glm+glm | H0_base | island_crossover | 4.16x | 20.90x | 4.27x | 22.65x | 85% | 2.04 | 0.76 | $1.01 |
| `W0_D_H1_persona_island` | deepseek+deepseek+deepseek | H1_persona | island_crossover | 6.53x | 65.74x | 9.51x | 93.47x | 90% | 2.39 | 1.03 | $1.00 |
| `W0_K_H1_persona_island` | kimi+kimi+kimi | H1_persona | island_crossover | 3.62x | 28.66x | 3.55x | 26.23x | 80% | 1.94 | 0.71 | $7.33 |
| `W0_D_P2_cognitive_island` | deepseek+deepseek+deepseek | P2_cognitive | island_crossover | 7.85x | 40.71x | 6.33x | 33.60x | 95% | 2.36 | 1.07 | $1.01 |
| `W0_K_P2_cognitive_island` | kimi+kimi+kimi | P2_cognitive | island_crossover | 5.71x | 45.04x | 5.31x | 43.58x | 90% | 2.17 | 0.86 | $8.81 |
| `W0_G_P2_cognitive_island` | glm+glm+glm | P2_cognitive | island_crossover | 3.94x | 16.79x | 3.72x | 16.23x | 85% | 2.21 | 0.87 | $1.50 |
| `W0_K_H3_harness_island` | kimi+kimi+kimi | H3_harness | island_crossover | 4.45x | 34.36x | 5.60x | 48.13x | 85% | 1.89 | 0.92 | $8.61 |

## 3. Paired Bootstrap Comparisons & Wilcoxon Tests

| Comparison | A | B | Diff (A-B) [95% CI] | Ratio (A/B) [95% CI] | Wilcoxon p | W/L/T |
|---|---:|---:|---|---|---:|---|
