# Benchmark 3: ALE-Bench (10 Tasks x 16 Conditions = 160 Runs)

## Full Suite (Official AtCoder Human Elo Performance on Sealed `private_lite` Seeds)

| Condition | W | H | Topology | Mean Elo Perf | Med Elo | Human %ile | Norm Top-1 | Priv AC | Tail p10/Med | Pub5->Priv Crash | K*_val | USD |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H0_island` | W0 | H0_base | island_crossover | 904 | 1070 | 32.9% | 0.332 | 73.8% | 0.48 | 1/8 | 4.65 | $0.07 |
| `W0_K_H0_island` | W0 | H0_base | island_crossover | 1707 | 1490 | 68.9% | 0.626 | 100.0% | 0.62 | 0/10 | 6.86 | $9.09 |
| `W0_G_H0_island` | W0 | H0_base | island_crossover | 1280 | 1292 | 51.8% | 0.532 | 90.0% | 0.58 | 0/9 | 4.38 | $1.58 |
| `W1_DDK_H0_island` | W1 | H0_base | island_crossover | 1325 | 1240 | 52.7% | 0.479 | 96.5% | 0.66 | 1/10 | 5.54 | $3.10 |
| `W1_KKG_H0_island` | W1 | H0_base | island_crossover | 1141 | 1210 | 46.4% | 0.425 | 97.8% | 0.58 | 2/10 | 5.47 | $6.88 |
| `W1_GGD_H0_island` | W1 | H0_base | island_crossover | 1055 | 1150 | 37.2% | 0.405 | 89.8% | 0.58 | 0/8 | 4.46 | $1.19 |
| `W2_DKG_H0_island` | W2 | H0_base | island_crossover | 1603 | 1496 | 69.1% | 0.631 | 100.0% | 0.68 | 0/10 | 6.06 | $3.77 |
| `W0_G_H1_persona_island` | W0 | H1_persona | island_crossover | 1295 | 1452 | 53.7% | 0.552 | 99.4% | 0.69 | 0/10 | 5.51 | $1.27 |
| `W0_G_H2_skills_island` | W0 | H2_skills | island_crossover | 1200 | 1181 | 46.2% | 0.526 | 89.8% | 0.62 | 0/9 | 5.17 | $1.69 |
| `W0_D_H2_skills_island` | W0 | H2_skills | island_crossover | 1003 | 1044 | 33.2% | 0.330 | 89.0% | 0.49 | 0/8 | 5.01 | $0.06 |
| `W2_DKG_H0_isolated` | W2 | H0_base | isolated | 1459 | 1414 | 61.2% | 0.546 | 100.0% | 0.66 | 0/10 | 4.87 | $3.50 |
| `W2_DKG_H0_discuss` | W2 | H0_base | discuss_critique | 1384 | 1325 | 59.1% | 0.505 | 90.0% | 0.55 | 0/9 | 4.44 | $2.72 |
| `W2_DKG_H3_isolated` | W2 | H3_harness | isolated | 1362 | 1246 | 54.6% | 0.541 | 100.0% | 0.64 | 0/10 | 5.79 | $3.88 |
| `W2_DKG_H3_shared` | W2 | H3_harness | shared_pool | 1426 | 1316 | 57.0% | 0.514 | 100.0% | 0.67 | 0/10 | 4.85 | $4.18 |
| `W2_DKG_H3_discuss` | W2 | H3_harness | discuss_critique | 1296 | 1296 | 54.0% | 0.515 | 98.1% | 0.64 | 0/9 | 3.79 | $2.94 |
| `W2_DKG_H3_debate2` | W2 | H3_harness | debate_2round | 1470 | 1236 | 55.5% | 0.544 | 99.2% | 0.63 | 0/9 | 3.25 | $2.18 |

## Key Paired Comparisons (Official Human Elo Performance)

- **W1_bal_vs_W0_bal__priv_performance**: A=1173.5 vs B=1297.3, Δ=-123.8 Elo 95% CI [-566.0, +180.0], Wilcoxon p=1.0000 (W/L/T=6/4/0)
- **W2_vs_W0_bal__priv_performance**: A=1603.2 vs B=1297.3, Δ=+305.9 Elo 95% CI [+127.9, +475.5], Wilcoxon p=0.0195 (W/L/T=9/1/0)
- **H1_persona_vs_H0_GLM__priv_performance**: A=1295.3 vs B=1280.3, Δ=+15.0 Elo 95% CI [-171.3, +214.7], Wilcoxon p=1.0000 (W/L/T=5/4/1)
- **H2_skills_vs_H0_GLM__priv_performance**: A=1200.2 vs B=1280.3, Δ=-80.1 Elo 95% CI [-205.7, +36.3], Wilcoxon p=0.3125 (W/L/T=3/5/2)
- **H2_skills_vs_H1_GLM__priv_performance**: A=1200.2 vs B=1295.3, Δ=-95.1 Elo 95% CI [-327.7, +102.4], Wilcoxon p=0.3594 (W/L/T=2/7/1)
- **H2_skills_vs_H0_DS__priv_performance**: A=1003.1 vs B=904.4, Δ=+98.7 Elo 95% CI [-191.6, +440.9], Wilcoxon p=0.7344 (W/L/T=3/6/1)
- **H0_discuss_vs_H0_isolated__priv_performance**: A=1384.1 vs B=1459.0, Δ=-74.9 Elo 95% CI [-389.1, +153.5], Wilcoxon p=1.0000 (W/L/T=4/6/0)
- **H3_discuss_vs_H0_discuss__priv_performance**: A=1295.9 vs B=1384.1, Δ=-88.2 Elo 95% CI [-571.8, +327.3], Wilcoxon p=0.6523 (W/L/T=4/5/1)
- **H3_discuss_vs_H3_isolated__priv_performance**: A=1295.9 vs B=1362.5, Δ=-66.6 Elo 95% CI [-569.0, +332.4], Wilcoxon p=0.7344 (W/L/T=3/6/1)
- **H3_discuss_vs_H3_shared__priv_performance**: A=1295.9 vs B=1426.1, Δ=-130.2 Elo 95% CI [-610.9, +234.1], Wilcoxon p=0.9805 (W/L/T=5/5/0)
- **H3_discuss_vs_H3_debate2__priv_performance**: A=1295.9 vs B=1470.4, Δ=-174.5 Elo 95% CI [-739.5, +286.3], Wilcoxon p=0.9102 (W/L/T=5/4/1)
- **H3_isolated_vs_H0_isolated__priv_performance**: A=1362.5 vs B=1459.0, Δ=-96.5 Elo 95% CI [-421.1, +169.2], Wilcoxon p=0.6250 (W/L/T=4/6/0)
- **H3_discuss_vs_W0_bal__priv_performance**: A=1295.9 vs B=1297.3, Δ=-1.4 Elo 95% CI [-497.7, +380.7], Wilcoxon p=0.5566 (W/L/T=6/4/0)

## Mechanistic Correlations (Within-Task Centered Elo)

- `weight_entropy_bits`: Elo ρ=+0.267 (p=0.0006446)
- `k_star_ast_valid`: Elo ρ=+0.055 (p=0.4932)
- `k_star_ast_invalid`: Elo ρ=+0.024 (p=0.7624)
- `k_star_ast_all`: Elo ρ=+0.011 (p=0.8909)
- `k_star_strategy`: Elo ρ=+0.017 (p=0.8324)
