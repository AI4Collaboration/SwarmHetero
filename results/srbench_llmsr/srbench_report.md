# Benchmark 2: SRBench + LLM-SR (24 Tasks x 16 Conditions = 384 Runs)

| Condition | W | H | Topology | ID Skill (log10 1/NMSE) | OOD Skill | ID R² | OOD R² | ID R²≥0.99 | OOD R²≥0.99 | OOD Crash | K*_valid | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H0_island` | W0 | H0_base | island_crossover | 7.00 | 6.14 | 0.873 | 0.745 | 62% | 50% | 1/17 | 1.61 | $0.50 |
| `W0_K_H0_island` | W0 | H0_base | island_crossover | 7.04 | 6.57 | 0.883 | 0.856 | 71% | 62% | 0/18 | 1.46 | $4.13 |
| `W0_G_H0_island` | W0 | H0_base | island_crossover | 6.31 | 5.92 | 0.846 | 0.803 | 67% | 50% | 1/17 | 1.58 | $0.84 |
| `W1_DDK_H0_island` | W1 | H0_base | island_crossover | 7.15 | 6.75 | 0.885 | 0.839 | 67% | 58% | 0/18 | 1.67 | $1.68 |
| `W1_KKG_H0_island` | W1 | H0_base | island_crossover | 7.24 | 6.78 | 0.877 | 0.827 | 71% | 58% | 0/18 | 1.64 | $3.00 |
| `W1_GGD_H0_island` | W1 | H0_base | island_crossover | 6.28 | 6.01 | 0.837 | 0.764 | 58% | 50% | 1/17 | 1.72 | $0.86 |
| `W2_DKG_H0_island` | W2 | H0_base | island_crossover | 7.47 | 7.19 | 0.884 | 0.835 | 67% | 58% | 0/18 | 1.82 | $2.05 |
| `W0_G_H1_persona_island` | W0 | H1_persona | island_crossover | 5.89 | 5.24 | 0.839 | 0.705 | 62% | 46% | 2/17 | 1.56 | $0.91 |
| `W0_G_H2_skills_island` | W0 | H2_skills | island_crossover | 5.78 | 5.26 | 0.826 | 0.789 | 62% | 46% | 0/16 | 1.64 | $1.07 |
| `W0_D_H2_skills_island` | W0 | H2_skills | island_crossover | 6.92 | 6.70 | 0.873 | 0.798 | 58% | 54% | 1/17 | 1.63 | $0.51 |
| `W2_DKG_H0_isolated` | W2 | H0_base | isolated | 7.06 | 6.71 | 0.882 | 0.850 | 67% | 54% | 0/18 | 1.82 | $2.14 |
| `W2_DKG_H0_discuss` | W2 | H0_base | discuss_critique | 6.74 | 6.39 | 0.878 | 0.765 | 62% | 54% | 1/17 | 1.63 | $1.57 |
| `W2_DKG_H3_isolated` | W2 | H3_harness | isolated | 7.20 | 6.83 | 0.887 | 0.848 | 67% | 58% | 0/18 | 1.93 | $1.74 |
| `W2_DKG_H3_shared` | W2 | H3_harness | shared_pool | 7.07 | 6.54 | 0.891 | 0.836 | 71% | 62% | 0/18 | 1.68 | $1.60 |
| `W2_DKG_H3_discuss` | W2 | H3_harness | discuss_critique | 6.84 | 6.33 | 0.890 | 0.797 | 67% | 54% | 1/18 | 1.64 | $1.82 |
| `W2_DKG_H3_debate2` | W2 | H3_harness | debate_2round | 6.90 | 6.44 | 0.885 | 0.851 | 67% | 58% | 0/18 | 1.60 | $1.67 |

## Key Paired Comparisons (OOD Skill & ID Skill)

- **W1_bal_vs_W0_bal__id_skill**: A=6.887 vs B=6.781, Δ=+0.106 95% CI [-0.198, +0.458], Wilcoxon p=0.4874 (W/L/T=12/5/7)
- **W2_vs_W0_bal__id_skill**: A=7.468 vs B=6.781, Δ=+0.687 95% CI [+0.137, +1.564], Wilcoxon p=0.0046 (W/L/T=14/3/7)
- **W1_bal_vs_W0_bal__ood_skill**: A=6.513 vs B=6.210, Δ=+0.303 95% CI [-0.027, +0.706], Wilcoxon p=0.2462 (W/L/T=11/7/6)
- **W2_vs_W0_bal__ood_skill**: A=7.192 vs B=6.210, Δ=+0.982 95% CI [+0.173, +2.177], Wilcoxon p=0.0182 (W/L/T=13/5/6)
- **H1_persona_vs_H0_GLM__id_skill**: A=5.891 vs B=6.310, Δ=-0.419 95% CI [-1.730, +0.838], Wilcoxon p=0.7467 (W/L/T=10/7/7)
- **H1_persona_vs_H0_GLM__ood_skill**: A=5.243 vs B=5.920, Δ=-0.677 95% CI [-2.151, +0.767], Wilcoxon p=0.0076 (W/L/T=2/14/8)
- **H2_skills_vs_H0_GLM__id_skill**: A=5.776 vs B=6.310, Δ=-0.533 95% CI [-1.683, +0.145], Wilcoxon p=0.9323 (W/L/T=8/10/6)
- **H2_skills_vs_H0_GLM__ood_skill**: A=5.260 vs B=5.920, Δ=-0.660 95% CI [-1.906, +0.146], Wilcoxon p=0.8650 (W/L/T=8/10/6)
- **H2_skills_vs_H1_GLM__id_skill**: A=5.776 vs B=5.891, Δ=-0.115 95% CI [-1.631, +1.324], Wilcoxon p=0.6777 (W/L/T=9/8/7)
- **H2_skills_vs_H1_GLM__ood_skill**: A=5.260 vs B=5.243, Δ=+0.017 95% CI [-1.626, +1.671], Wilcoxon p=0.4683 (W/L/T=12/6/6)
- **H2_skills_vs_H0_DS__id_skill**: A=6.920 vs B=6.997, Δ=-0.077 95% CI [-0.220, +0.058], Wilcoxon p=0.3575 (W/L/T=6/8/10)
- **H2_skills_vs_H0_DS__ood_skill**: A=6.704 vs B=6.137, Δ=+0.566 95% CI [+0.022, +1.557], Wilcoxon p=0.0785 (W/L/T=10/4/10)
- **H0_discuss_vs_H0_isolated__id_skill**: A=6.745 vs B=7.057, Δ=-0.312 95% CI [-0.683, +0.001], Wilcoxon p=0.0887 (W/L/T=6/10/8)
- **H0_discuss_vs_H0_isolated__ood_skill**: A=6.392 vs B=6.714, Δ=-0.322 95% CI [-0.684, -0.037], Wilcoxon p=0.0797 (W/L/T=6/10/8)
- **H3_discuss_vs_H0_discuss__id_skill**: A=6.843 vs B=6.745, Δ=+0.098 95% CI [-0.466, +0.662], Wilcoxon p=0.6112 (W/L/T=9/8/7)
- **H3_discuss_vs_H0_discuss__ood_skill**: A=6.327 vs B=6.392, Δ=-0.065 95% CI [-0.788, +0.462], Wilcoxon p=0.7615 (W/L/T=8/7/9)
- **H3_discuss_vs_H3_isolated__id_skill**: A=6.843 vs B=7.198, Δ=-0.355 95% CI [-0.898, -0.005], Wilcoxon p=0.2769 (W/L/T=6/9/9)
- **H3_discuss_vs_H3_isolated__ood_skill**: A=6.327 vs B=6.833, Δ=-0.506 95% CI [-1.323, -0.017], Wilcoxon p=0.1531 (W/L/T=5/9/10)
- **H3_discuss_vs_H3_shared__id_skill**: A=6.843 vs B=7.065, Δ=-0.223 95% CI [-0.448, -0.024], Wilcoxon p=0.1688 (W/L/T=5/10/9)
- **H3_discuss_vs_H3_shared__ood_skill**: A=6.327 vs B=6.541, Δ=-0.214 95% CI [-0.407, -0.055], Wilcoxon p=0.0302 (W/L/T=4/11/9)
- **H3_discuss_vs_H3_debate2__id_skill**: A=6.843 vs B=6.901, Δ=-0.058 95% CI [-0.834, +0.623], Wilcoxon p=0.4637 (W/L/T=10/6/8)
- **H3_discuss_vs_H3_debate2__ood_skill**: A=6.327 vs B=6.444, Δ=-0.117 95% CI [-1.038, +0.729], Wilcoxon p=0.7820 (W/L/T=8/8/8)
- **H3_isolated_vs_H0_isolated__id_skill**: A=7.198 vs B=7.057, Δ=+0.141 95% CI [-0.202, +0.513], Wilcoxon p=0.3591 (W/L/T=10/5/9)
- **H3_isolated_vs_H0_isolated__ood_skill**: A=6.833 vs B=6.714, Δ=+0.119 95% CI [-0.126, +0.379], Wilcoxon p=0.3591 (W/L/T=9/6/9)
- **H3_discuss_vs_W0_bal__id_skill**: A=6.843 vs B=6.781, Δ=+0.061 95% CI [-0.692, +0.695], Wilcoxon p=0.3060 (W/L/T=12/5/7)
- **H3_discuss_vs_W0_bal__ood_skill**: A=6.327 vs B=6.210, Δ=+0.117 95% CI [-0.919, +1.040], Wilcoxon p=0.7019 (W/L/T=7/11/6)

## Mechanistic Correlations (Within-Task Centered)

- `weight_entropy_bits`: ID ρ=+0.146 (p=0.004053) | OOD ρ=+0.131 (p=0.009929)
- `k_star_ast_valid`: ID ρ=-0.084 (p=0.09874) | OOD ρ=-0.157 (p=0.001986)
- `k_star_ast_invalid`: ID ρ=+0.007 (p=0.894) | OOD ρ=-0.022 (p=0.6659)
- `k_star_ast_all`: ID ρ=-0.085 (p=0.0948) | OOD ρ=-0.161 (p=0.001512)
- `k_star_strategy`: ID ρ=+0.100 (p=0.04931) | OOD ρ=-0.032 (p=0.5328)
