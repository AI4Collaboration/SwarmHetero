# Benchmark 3: ALE-Bench (10 Tasks x 12 Conditions = 120 Runs)

## Full Suite (Official AtCoder Human Elo Performance on Sealed `private_lite` Seeds)

| Condition | W | H | Topology | Mean Elo Perf | Med Elo | Human %ile | Norm Top-1 | Priv AC | Tail p10/Med | Pub5->Priv Crash | K*_val | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H1_persona_island` | W0 | H1_persona | island_crossover | 963 | 1096 | 33.8% | 0.332 | 80.9% | 0.59 | 0/8 | 5.85 | $0.07 |
| `W0_D_H3_harness_island` | W0 | H3_harness | island_crossover | 1010 | 1070 | 33.7% | 0.320 | 89.2% | 0.61 | 0/9 | 6.09 | $0.09 |
| `W0_D_P1_temp_island` | W0 | H0_base | island_crossover | 984 | 1119 | 35.1% | 0.302 | 79.8% | 0.52 | 0/8 | 5.72 | $0.09 |
| `W0_D_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 908 | 748 | 28.0% | 0.387 | 99.3% | 0.62 | 0/10 | 5.93 | $0.09 |
| `W0_G_H3_harness_island` | W0 | H3_harness | island_crossover | 1319 | 1322 | 54.2% | 0.572 | 90.0% | 0.67 | 0/9 | 5.25 | $1.54 |
| `W0_G_P1_temp_island` | W0 | H0_base | island_crossover | 1230 | 1252 | 49.8% | 0.465 | 99.9% | 0.58 | 1/10 | 4.20 | $1.58 |
| `W0_G_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 1368 | 1396 | 57.7% | 0.570 | 90.0% | 0.63 | 0/9 | 4.80 | $1.71 |
| `W0_K_H1_persona_island` | W0 | H1_persona | island_crossover | 1413 | 1390 | 57.1% | 0.508 | 99.7% | 0.58 | 1/10 | 7.03 | $9.49 |
| `W0_K_H2_skills_island` | W0 | H2_skills | island_crossover | 1620 | 1639 | 69.7% | 0.625 | 100.0% | 0.62 | 0/10 | 6.53 | $9.48 |
| `W0_K_H3_harness_island` | W0 | H3_harness | island_crossover | 1598 | 1564 | 68.8% | 0.615 | 100.0% | 0.68 | 0/10 | 5.77 | $9.36 |
| `W0_K_P1_temp_island` | W0 | H0_base | island_crossover | 1553 | 1598 | 66.1% | 0.552 | 95.2% | 0.70 | 1/10 | 6.77 | $8.86 |
| `W0_K_P2_cognitive_island` | W0 | P2_cognitive | island_crossover | 1770 | 1724 | 76.3% | 0.661 | 100.0% | 0.69 | 0/10 | 6.96 | $9.13 |

## Key Paired Comparisons (Official Human Elo Performance)


## Mechanistic Correlations (Within-Task Centered Elo)

- `weight_entropy_bits`: Elo ρ=+0.000 (p=1)
- `k_star_ast_valid`: Elo ρ=+0.163 (p=0.07506)
- `k_star_ast_invalid`: Elo ρ=-0.130 (p=0.1577)
- `k_star_ast_all`: Elo ρ=-0.139 (p=0.1299)
- `k_star_strategy`: Elo ρ=+0.291 (p=0.001281)
