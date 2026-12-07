# Benchmark 2: SRBench + LLM-SR (24 Tasks x 12 Conditions = 288 Runs)

| Condition | W | H | Topology | ID Skill (log10 1/NMSE) | OOD Skill | ID R² | OOD R² | ID R²≥0.99 | OOD R²≥0.99 | OOD Crash | K*_valid | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H1_persona_island` | W0 | H1_persona | island_crossover | 7.02 | 6.72 | 0.882 | 0.864 | 67% | 54% | 0/18 | 1.62 | $0.52 |
| `W0_D_H3_harness_island` | W0 | H3_harness | island_crossover | 7.14 | 6.72 | 0.883 | 0.791 | 67% | 58% | 1/18 | 1.69 | $0.51 |
| `W0_D_P1_temp_island` | W0 | H0_base | island_crossover | 7.33 | 7.06 | 0.883 | 0.826 | 67% | 58% | 0/18 | 1.64 | $0.54 |
| `W0_D_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 6.97 | 6.66 | 0.880 | 0.806 | 67% | 54% | 0/18 | 1.63 | $0.49 |
| `W0_G_H3_harness_island` | W0 | H3_harness | island_crossover | 6.35 | 5.86 | 0.845 | 0.802 | 58% | 54% | 0/17 | 1.66 | $0.86 |
| `W0_G_P1_temp_island` | W0 | H0_base | island_crossover | 5.71 | 5.04 | 0.841 | 0.807 | 62% | 50% | 1/18 | 1.64 | $1.08 |
| `W0_G_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 5.80 | 5.24 | 0.830 | 0.754 | 58% | 50% | 1/17 | 1.61 | $0.86 |
| `W0_K_H1_persona_island` | W0 | H1_persona | island_crossover | 7.33 | 6.92 | 0.885 | 0.864 | 71% | 62% | 0/18 | 1.52 | $4.53 |
| `W0_K_H2_skills_island` | W0 | H2_skills | island_crossover | 7.74 | 7.40 | 0.882 | 0.848 | 71% | 67% | 0/18 | 1.42 | $3.92 |
| `W0_K_H3_harness_island` | W0 | H3_harness | island_crossover | 7.69 | 7.42 | 0.884 | 0.856 | 71% | 67% | 0/18 | 1.52 | $3.85 |
| `W0_K_P1_temp_island` | W0 | H0_base | island_crossover | 7.59 | 7.31 | 0.881 | 0.861 | 71% | 67% | 0/18 | 1.42 | $3.89 |
| `W0_K_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 7.50 | 7.19 | 0.886 | 0.845 | 71% | 62% | 0/18 | 1.53 | $4.49 |

## Key Paired Comparisons (OOD Skill & ID Skill)


## Mechanistic Correlations (Within-Task Centered)

- `weight_entropy_bits`: ID ρ=+0.000 (p=1) | OOD ρ=+0.000 (p=1)
- `k_star_ast_valid`: ID ρ=-0.139 (p=0.01841) | OOD ρ=-0.178 (p=0.002425)
- `k_star_ast_invalid`: ID ρ=-0.116 (p=0.04956) | OOD ρ=-0.137 (p=0.01999)
- `k_star_ast_all`: ID ρ=-0.164 (p=0.005293) | OOD ρ=-0.201 (p=0.0005894)
- `k_star_strategy`: ID ρ=-0.223 (p=0.0001322) | OOD ρ=-0.272 (p=2.805e-06)
