# Unified Paper Results: Progressive Diversification & Collaboration Mechanisms in OSS LLM Swarms on AlgoTune

- **30-Task Main Benchmark**: 16 core conditions x 30 stratified AlgoTune tasks across 11 domains = **480 runs** (zero random seeds; power from task breadth)
- **45-Condition Mechanism Deep-Dive**: 45 conditions x 10 tasks = **450 runs**
- **Total Unique Runs Logged**: 770 (9,240 LLM calls, strictly DeepSeek-V4.1-Flash / Kimi-K3.1-Pro / GLM-5.3)

## Table 1: 30-Task Main Results (Matched 12-Call Budget, Sealed Test & OOD Scale-Up)

| Condition | Roster | Harness | Topology | Code/Talk | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | H_par | USD (30T) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H0_island` | deepseek+deepseek+deepseek | H0_base | island_crossover | 12/0 | **5.48x** | 45.94x | **4.50x** | 32.47x | 87% | 2.21 | 0.94 | $1.50 |
| `W0_K_H0_island` | kimi+kimi+kimi | H0_base | island_crossover | 12/0 | **5.43x** | 31.99x | **6.67x** | 39.60x | 90% | 1.92 | 0.72 | $14.59 |
| `W0_G_H0_island` | glm+glm+glm | H0_base | island_crossover | 12/0 | **4.15x** | 14.16x | **3.95x** | 14.77x | 87% | 2.01 | 0.81 | $2.00 |
| `W1_DDK_H0_island` | deepseek+deepseek+kimi | H0_base | island_crossover | 12/0 | **6.96x** | 53.78x | **6.29x** | 49.52x | 90% | 2.39 | 1.13 | $5.86 |
| `W1_KKG_H0_island` | kimi+kimi+glm | H0_base | island_crossover | 12/0 | **6.95x** | 47.99x | **6.30x** | 40.34x | 93% | 2.17 | 1.01 | $10.40 |
| `W1_GGD_H0_island` | glm+glm+deepseek | H0_base | island_crossover | 12/0 | **5.35x** | 30.23x | **6.32x** | 34.32x | 90% | 2.31 | 1.16 | $1.63 |
| `W2_DKG_H0_island` | deepseek+kimi+glm | H0_base | island_crossover | 12/0 | **7.22x** | 39.43x | **5.58x** | 31.82x | 93% | 2.46 | 1.09 | $6.26 |
| `W0_G_H1_persona_island` | glm+glm+glm | H1_persona | island_crossover | 12/0 | **3.95x** | 17.99x | **3.53x** | 17.05x | 83% | 2.29 | 1.08 | $1.88 |
| `W0_G_H2_skills_island` | glm+glm+glm | H2_skills | island_crossover | 12/0 | **5.15x** | 25.88x | **4.35x** | 23.15x | 90% | 2.28 | 1.17 | $2.24 |
| `W0_D_H2_skills_island` | deepseek+deepseek+deepseek | H2_skills | island_crossover | 12/0 | **8.58x** | 49.41x | **5.34x** | 36.52x | 93% | 2.50 | 1.23 | $1.74 |
| `W2_DKG_H0_isolated` | deepseek+kimi+glm | H0_base | isolated | 12/0 | **6.47x** | 47.84x | **5.22x** | 38.18x | 90% | 2.58 | 1.23 | $6.43 |
| `W2_DKG_H0_discuss` | deepseek+kimi+glm | H0_base | discuss_critique | 9/3 | **5.01x** | 28.47x | **4.81x** | 30.71x | 87% | 2.08 | 0.94 | $5.52 |
| `W2_DKG_H3_isolated` | deepseek+kimi+glm | H3_harness | isolated | 12/0 | **6.30x** | 57.32x | **5.49x** | 54.96x | 90% | 2.55 | 1.32 | $5.83 |
| `W2_DKG_H3_shared` | deepseek+kimi+glm | H3_harness | shared_pool | 12/0 | **5.94x** | 42.03x | **4.83x** | 33.87x | 90% | 2.31 | 1.11 | $6.07 |
| `W2_DKG_H3_discuss` | deepseek+kimi+glm | H3_harness | discuss_critique | 9/3 | **8.39x** | 52.49x | **7.91x** | 54.99x | 97% | 2.24 | 1.21 | $5.04 |
| `W2_DKG_H3_debate2` | deepseek+kimi+glm | H3_harness | debate_2round | 6/6 | **6.52x** | 33.75x | **6.24x** | 32.50x | 93% | 1.95 | 0.96 | $3.48 |

## Table 2: High-Power 30-Task Paired Bootstrap & Wilcoxon Tests

| Comparison | A | B | Ratio A/B [95% CI] | Wilcoxon p | W/L/T |
|---|---:|---:|---|---:|---|
| `30T_W1_vs_W0_bal_test_hm` | 10.64x | 6.99x | 1.52x [1.03, 2.34] | 0.0006 | 22/5/3 |
| `30T_W1_vs_W0_bal_test_gm` | 42.73x | 27.51x | 1.55x [1.15, 2.13] | 0.0006 | 22/5/3 |
| `30T_W1_vs_W0_bal_ood_hm` | 9.99x | 7.08x | 1.41x [0.97, 2.24] | 0.0071 | 19/9/2 |
| `30T_W1_vs_W0_bal_ood_gm` | 40.93x | 26.68x | 1.53x [1.22, 1.97] | 0.0071 | 19/9/2 |
| `30T_W2_vs_W0_bal_test_hm` | 7.22x | 6.99x | 1.03x [0.58, 2.18] | 0.0473 | 19/10/1 |
| `30T_W2_vs_W0_bal_test_gm` | 39.43x | 27.51x | 1.43x [0.96, 2.15] | 0.0473 | 19/10/1 |
| `30T_W2_vs_W0_bal_ood_gm` | 31.82x | 26.68x | 1.19x [0.68, 2.11] | 0.5561 | 15/15/0 |
| `30T_W1_DDK_H0_island_vs_bestW0_W0_D_H0_island_test_hm` | 6.96x | 5.48x | 1.27x [0.63, 2.64] | 0.2301 | 18/10/2 |
| `30T_W1_DDK_H0_island_vs_bestW0_W0_D_H0_island_test_gm` | 53.78x | 45.94x | 1.17x [0.59, 2.19] | 0.2301 | 18/10/2 |
| `30T_W1_DDK_H0_island_vs_W0bal_test_gm` | 53.78x | 27.51x | 1.96x [1.17, 3.26] | 0.0036 | 23/6/1 |
| `30T_W1_DDK_H0_island_vs_W0bal_ood_gm` | 49.52x | 26.68x | 1.86x [1.11, 3.11] | 0.0118 | 20/8/2 |
| `30T_W1_KKG_H0_island_vs_bestW0_W0_D_H0_island_test_hm` | 6.95x | 5.48x | 1.27x [0.63, 2.52] | 0.9741 | 13/13/4 |
| `30T_W1_KKG_H0_island_vs_bestW0_W0_D_H0_island_test_gm` | 47.99x | 45.94x | 1.04x [0.61, 1.77] | 0.9741 | 13/13/4 |
| `30T_W1_KKG_H0_island_vs_W0bal_test_gm` | 47.99x | 27.51x | 1.74x [1.22, 2.52] | 0.0058 | 21/8/1 |
| `30T_W1_KKG_H0_island_vs_W0bal_ood_gm` | 40.34x | 26.68x | 1.51x [1.06, 2.11] | 0.0238 | 20/9/1 |
| `30T_W1_GGD_H0_island_vs_bestW0_W0_D_H0_island_test_hm` | 5.35x | 5.48x | 0.98x [0.41, 2.29] | 0.0208 | 6/21/3 |
| `30T_W1_GGD_H0_island_vs_bestW0_W0_D_H0_island_test_gm` | 30.23x | 45.94x | 0.66x [0.31, 1.37] | 0.0208 | 6/21/3 |
| `30T_W1_GGD_H0_island_vs_W0bal_test_gm` | 30.23x | 27.51x | 1.10x [0.62, 1.98] | 0.8712 | 13/15/2 |
| `30T_W1_GGD_H0_island_vs_W0bal_ood_gm` | 34.32x | 26.68x | 1.29x [0.77, 2.26] | 0.5425 | 15/15/0 |
| `30T_W2_DKG_H3_shared_vs_bestW0_W0_D_H0_island_test_hm` | 5.94x | 5.48x | 1.08x [0.49, 2.30] | 0.5096 | 16/11/3 |
| `30T_W2_DKG_H3_shared_vs_bestW0_W0_D_H0_island_test_gm` | 42.03x | 45.94x | 0.91x [0.44, 1.81] | 0.5096 | 16/11/3 |
| `30T_W2_DKG_H3_shared_vs_W0bal_test_gm` | 42.03x | 27.51x | 1.53x [0.93, 2.42] | 0.0179 | 23/6/1 |
| `30T_W2_DKG_H3_shared_vs_W0bal_ood_gm` | 33.87x | 26.68x | 1.27x [0.67, 2.35] | 0.0896 | 22/7/1 |
| `30T_W2_DKG_H3_discuss_vs_bestW0_W0_D_H0_island_test_hm` | 8.39x | 5.48x | 1.53x [0.95, 2.69] | 0.9053 | 15/14/1 |
| `30T_W2_DKG_H3_discuss_vs_bestW0_W0_D_H0_island_test_gm` | 52.49x | 45.94x | 1.14x [0.66, 2.14] | 0.9053 | 15/14/1 |
| `30T_W2_DKG_H3_discuss_vs_W0bal_test_gm` | 52.49x | 27.51x | 1.91x [1.24, 3.17] | 0.0150 | 19/10/1 |
| `30T_W2_DKG_H3_discuss_vs_W0bal_ood_gm` | 54.99x | 26.68x | 2.06x [1.42, 3.06] | 0.0010 | 21/7/2 |
| `30T_W2_DKG_H3_debate2_vs_bestW0_W0_D_H0_island_test_hm` | 6.52x | 5.48x | 1.19x [0.59, 2.24] | 0.0645 | 7/20/3 |
| `30T_W2_DKG_H3_debate2_vs_bestW0_W0_D_H0_island_test_gm` | 33.75x | 45.94x | 0.73x [0.41, 1.32] | 0.0645 | 7/20/3 |
| `30T_W2_DKG_H3_debate2_vs_W0bal_test_gm` | 33.75x | 27.51x | 1.23x [0.85, 1.80] | 0.3581 | 16/13/1 |
| `30T_W2_DKG_H3_debate2_vs_W0bal_ood_gm` | 32.50x | 26.68x | 1.22x [0.84, 1.77] | 0.4427 | 15/13/2 |
| `30T_W2_DKG_H3_isolated_vs_bestW0_W0_D_H0_island_test_hm` | 6.30x | 5.48x | 1.15x [0.65, 2.32] | 0.9818 | 12/15/3 |
| `30T_W2_DKG_H3_isolated_vs_bestW0_W0_D_H0_island_test_gm` | 57.32x | 45.94x | 1.25x [0.70, 2.38] | 0.9818 | 12/15/3 |
| `30T_W2_DKG_H3_isolated_vs_W0bal_test_gm` | 57.32x | 27.51x | 2.08x [1.17, 3.72] | 0.0238 | 17/10/3 |
| `30T_W2_DKG_H3_isolated_vs_W0bal_ood_gm` | 54.96x | 26.68x | 2.06x [1.16, 3.68] | 0.0238 | 18/9/3 |
| `30T_GLM_H1_vs_H0_test_hm` | 3.95x | 4.15x | 0.95x [0.59, 1.57] | 0.7213 | 13/11/6 |
| `30T_GLM_H1_vs_H0_test_gm` | 17.99x | 14.16x | 1.27x [0.69, 2.45] | 0.7213 | 13/11/6 |
| `30T_GLM_H1_vs_H0_ood_hm` | 3.53x | 3.95x | 0.89x [0.55, 1.47] | 0.8372 | 11/12/7 |
| `30T_GLM_H1_vs_H0_ood_gm` | 17.05x | 14.77x | 1.15x [0.64, 2.24] | 0.8372 | 11/12/7 |
| `30T_GLM_H2_vs_H0_test_hm` | 5.15x | 4.15x | 1.24x [0.78, 2.12] | 0.0504 | 14/6/10 |
| `30T_GLM_H2_vs_H0_test_gm` | 25.88x | 14.16x | 1.83x [1.02, 3.47] | 0.0504 | 14/6/10 |
| `30T_GLM_H2_vs_H0_ood_hm` | 4.35x | 3.95x | 1.10x [0.65, 1.91] | 0.3469 | 12/11/7 |
| `30T_GLM_H2_vs_H0_ood_gm` | 23.15x | 14.77x | 1.57x [0.81, 3.19] | 0.3469 | 12/11/7 |
| `30T_GLM_H2_vs_H1_test_hm` | 5.15x | 3.95x | 1.30x [0.97, 1.94] | 0.0221 | 18/8/4 |
| `30T_GLM_H2_vs_H1_test_gm` | 25.88x | 17.99x | 1.44x [1.00, 2.02] | 0.0221 | 18/8/4 |
| `30T_GLM_H2_vs_H1_ood_hm` | 4.35x | 3.53x | 1.23x [0.78, 2.00] | 0.0577 | 17/9/4 |
| `30T_GLM_H2_vs_H1_ood_gm` | 23.15x | 17.05x | 1.36x [0.90, 1.96] | 0.0577 | 17/9/4 |
| `30T_DS_H2_vs_H0_test_hm` | 8.58x | 5.48x | 1.57x [0.65, 3.79] | 0.7457 | 12/14/4 |
| `30T_DS_H2_vs_H0_test_gm` | 49.41x | 45.94x | 1.08x [0.52, 2.36] | 0.7457 | 12/14/4 |
| `30T_DS_H2_vs_H0_ood_hm` | 5.34x | 4.50x | 1.19x [0.60, 2.58] | 0.5963 | 11/16/3 |
| `30T_DS_H2_vs_H0_ood_gm` | 36.52x | 32.47x | 1.12x [0.52, 2.59] | 0.5963 | 11/16/3 |
| `30T_H0_Discuss_vs_Isolated_test_hm` | 5.01x | 6.47x | 0.77x [0.40, 1.48] | 0.0141 | 8/20/2 |
| `30T_H0_Discuss_vs_Isolated_test_gm` | 28.47x | 47.84x | 0.60x [0.30, 1.21] | 0.0141 | 8/20/2 |
| `30T_H0_Discuss_vs_Isolated_ood_hm` | 4.81x | 5.22x | 0.92x [0.44, 1.92] | 0.0677 | 10/18/2 |
| `30T_H0_Discuss_vs_Isolated_ood_gm` | 30.71x | 38.18x | 0.80x [0.38, 1.82] | 0.0677 | 10/18/2 |
| `30T_Discuss_H3_vs_H0_test_hm` | 8.39x | 5.01x | 1.68x [1.01, 3.07] | 0.0332 | 16/11/3 |
| `30T_Discuss_H3_vs_H0_test_gm` | 52.49x | 28.47x | 1.84x [1.18, 3.19] | 0.0332 | 16/11/3 |
| `30T_Discuss_H3_vs_H0_ood_hm` | 7.91x | 4.81x | 1.64x [0.97, 3.09] | 0.2218 | 14/11/5 |
| `30T_Discuss_H3_vs_H0_ood_gm` | 54.99x | 30.71x | 1.79x [1.09, 3.27] | 0.2218 | 14/11/5 |
| `30T_H3_Shared_vs_Isolated_test_hm` | 5.94x | 6.30x | 0.94x [0.38, 2.18] | 0.9225 | 17/11/2 |
| `30T_H3_Shared_vs_Isolated_test_gm` | 42.03x | 57.32x | 0.73x [0.33, 1.60] | 0.9225 | 17/11/2 |
| `30T_H3_Shared_vs_Isolated_ood_hm` | 4.83x | 5.49x | 0.88x [0.36, 1.92] | 0.7704 | 16/10/4 |
| `30T_H3_Shared_vs_Isolated_ood_gm` | 33.87x | 54.96x | 0.62x [0.24, 1.57] | 0.7704 | 16/10/4 |
| `30T_H3_Discuss_vs_Isolated_test_hm` | 8.39x | 6.30x | 1.33x [0.75, 2.51] | 0.6576 | 12/15/3 |
| `30T_H3_Discuss_vs_Isolated_test_gm` | 52.49x | 57.32x | 0.92x [0.55, 1.55] | 0.6576 | 12/15/3 |
| `30T_H3_Discuss_vs_Isolated_ood_hm` | 7.91x | 5.49x | 1.44x [0.82, 2.57] | 0.7869 | 11/17/2 |
| `30T_H3_Discuss_vs_Isolated_ood_gm` | 54.99x | 54.96x | 1.00x [0.59, 1.74] | 0.7869 | 11/17/2 |
| `30T_H3_Debate2_vs_Isolated_test_hm` | 6.52x | 6.30x | 1.04x [0.47, 2.09] | 0.0026 | 5/22/3 |
| `30T_H3_Debate2_vs_Isolated_test_gm` | 33.75x | 57.32x | 0.59x [0.32, 1.12] | 0.0026 | 5/22/3 |
| `30T_H3_Debate2_vs_Isolated_ood_hm` | 6.24x | 5.49x | 1.14x [0.53, 2.22] | 0.0150 | 6/21/3 |
| `30T_H3_Debate2_vs_Isolated_ood_gm` | 32.50x | 54.96x | 0.59x [0.31, 1.18] | 0.0150 | 6/21/3 |
| `30T_H3_Shared_vs_Discuss_test_hm` | 5.94x | 8.39x | 0.71x [0.34, 1.24] | 0.3147 | 17/9/4 |
| `30T_H3_Shared_vs_Discuss_test_gm` | 42.03x | 52.49x | 0.80x [0.40, 1.41] | 0.3147 | 17/9/4 |
| `30T_H3_Shared_vs_Discuss_ood_hm` | 4.83x | 7.91x | 0.61x [0.30, 1.15] | 0.4427 | 17/11/2 |
| `30T_H3_Shared_vs_Discuss_ood_gm` | 33.87x | 54.99x | 0.62x [0.27, 1.22] | 0.4427 | 17/11/2 |
| `30T_H3_Shared_vs_Debate2_test_hm` | 5.94x | 6.52x | 0.91x [0.56, 1.28] | 0.0014 | 23/3/4 |
| `30T_H3_Shared_vs_Debate2_test_gm` | 42.03x | 33.75x | 1.25x [0.71, 1.97] | 0.0014 | 23/3/4 |
| `30T_H3_Shared_vs_Debate2_ood_hm` | 4.83x | 6.24x | 0.77x [0.43, 1.21] | 0.0118 | 22/6/2 |
| `30T_H3_Shared_vs_Debate2_ood_gm` | 33.87x | 32.50x | 1.04x [0.53, 1.82] | 0.0118 | 22/6/2 |

## Table 3: Within-Task Realized Diversity Correlations (N=480 runs across 30 tasks)

| Metric | Spearman rho (Centered Log Test) | p (Test) | Spearman rho (Centered Log OOD) | p (OOD) |
|---|---:|---:|---:|---:|
| `weight_ent` | +0.176 | 0.0001 | +0.162 | 0.0004 |
| `k_valid` | +0.194 | 0.0000 | +0.149 | 0.0011 |
| `k_invalid` | -0.072 | 0.1139 | -0.080 | 0.0784 |
| `k_all` | +0.008 | 0.8669 | -0.045 | 0.3257 |
| `h_par` | +0.099 | 0.0298 | +0.059 | 0.1934 |
| `valid_rate` | +0.113 | 0.0135 | +0.115 | 0.0119 |
