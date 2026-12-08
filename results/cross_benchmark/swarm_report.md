# SwarmHetero: Self-Organizing Swarming Across Progressive Heterogeneity (K=1→2→3→4, N=100 Open-Ended Tasks)

Zero predefined roles, zero predefined org charts, all 4 OSS families (`DeepSeek`, `Kimi`, `GLM`, `Nemotron`) at uniform `reasoning=high`, exact `1/4` marginal balance at every level.

## Progressive Heterogeneity & Emergent Dynamics (Within-Task Standardized z-Score)

| Group | Primary z | Sealed/OOD z | ADRS Systems OOD | AlphaEvolve Maths OOD | AlgoTune OOD | ALE-Bench OOD | K*_valid (R1→R2→R3) | AST Fork Peer | AST Cross-Fam | AST Hybrid |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `Swarm_K1_0.0b` | -0.227 | **-0.226** | -0.24 | -0.34 | -0.23 | -0.15 | 3.67 (1.87→1.73→1.64) | 67% | 0% | 86% |
| `Swarm_K2_1.0b` | +0.030 | **+0.015** | -0.01 | +0.04 | -0.02 | +0.09 | 3.72 (1.94→1.73→1.67) | 58% | 26% | 85% |
| `Swarm_K3_1.5b` | +0.172 | **+0.171** | +0.04 | +0.24 | +0.18 | +0.12 | 3.78 (1.99→1.73→1.67) | 52% | 38% | 87% |
| `Swarm_K4_2.0b` | +0.158 | **+0.188** | +0.83 | +0.32 | +0.21 | -0.05 | 4.00 (2.07→1.89→1.78) | 48% | 48% | 87% |

## Paired Hypothesis Tests (N = 100 Tasks)

| Hypothesis | ADRS Systems OOD Δz | AlphaEvolve Maths OOD Δz | AlgoTune OOD Δz | ALE-Bench OOD Δz | **Pooled OOD Δz [95% CI] (p)** | **Pooled Primary Δz (p)** |
|---|---|---|---|---|---|---|
| K=2 vs K=1 Free Swarming (1.0b vs 0.0b) | +0.22 (p=1.000) | +0.39 (p=0.058) | +0.20 (p=0.065) | +0.24 (p=0.052) | **+0.242 [+0.10, +0.39] (p=0.001128)** | +0.256 (p=0.001101) |
| K=3 vs K=1 Free Swarming (1.5b vs 0.0b) | +0.27 (p=1.000) | +0.59 (p=0.004) | +0.41 (p=0.000) | +0.27 (p=0.063) | **+0.397 [+0.27, +0.53] (p=1.95e-07)** | +0.399 (p=1.646e-07) |
| K=4 vs K=1 Free Swarming (2.0b vs 0.0b) | +1.06 (p=1.000) | +0.67 (p=0.003) | +0.43 (p=0.001) | +0.10 (p=0.339) | **+0.415 [+0.21, +0.60] (p=8.619e-06)** | +0.385 (p=4.221e-05) |
| K=4 vs K=2 Free Swarming (2.0b vs 1.0b) | +0.84 (p=1.000) | +0.28 (p=0.252) | +0.23 (p=0.070) | -0.13 (p=0.895) | **+0.173 [-0.03, +0.37] (p=0.04589)** | +0.128 (p=0.101) |
| K=4 vs K=3 Free Swarming (2.0b vs 1.5b) | +0.79 (p=1.000) | +0.08 (p=0.389) | +0.02 (p=0.552) | -0.16 (p=0.491) | **+0.017 [-0.19, +0.21] (p=0.5185)** | -0.014 (p=0.5865) |

## Individual Homogeneous K=1 Families vs. K=4 Full Hetero (N = 100 Tasks)

| Condition | Primary z | Sealed/OOD z | ADRS Systems OOD | AlphaEvolve Maths OOD | AlgoTune OOD | ALE-Bench OOD | Total USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S4_K1_DDDD` | +0.163 | +0.139 | -0.07 | +0.33 | +0.08 | +0.18 | $9.82 |
| `S4_K1_KKKK` | +0.275 | +0.190 | +0.18 | +0.31 | -0.05 | +0.65 | $97.01 |
| `S4_K1_GGGG` | +0.004 | +0.007 | -0.11 | -0.39 | +0.24 | -0.24 | $14.68 |
| `S4_K1_NNNN` | -1.349 | -1.240 | -0.95 | -1.63 | -1.17 | -1.19 | $24.23 |
| **`S4_K4_DKGN`** | **+0.158** | **+0.188** | +0.83 | +0.32 | +0.21 | -0.05 | $36.89 |

- **K=4 vs. Best Single Family (`S4_K1_KKKK`) OOD**: Δz = -0.002 [-0.24, +0.24], p = 0.6719 (42W-48L-10T)

## Free Swarming vs. No-Board Best-of-N Control (N = 4 Fast Open-Ended Tasks)

- **Swarm_K1_vs_Indep_K1_ood**: Δz = -0.673 [-1.10, -0.36], p = 1 (0W-4L-0T)
- **Swarm_K4_vs_Indep_K4_ood**: Δz = +0.628 [-0.07, +1.87], p = 1 (3W-1L-0T)
- **Swarm_K4_vs_Indep_K1_ood**: Δz = +0.372 [-0.26, +0.82], p = 1 (3W-1L-0T)
- **Indep_K4_vs_Indep_K1_ood**: Δz = -0.256 [-1.34, +0.77], p = 1 (2W-2L-0T)

## Swarm-Size Scaling: N = 4 vs. N = 16 (N = 40 Tasks)

- `N4_Homo_K1`: Primary z = -0.324 | Sealed/OOD z = -0.240
- `N4_Hetero_K4`: Primary z = +0.032 | Sealed/OOD z = +0.219
- `N16_Homo_K1`: Primary z = +0.148 | Sealed/OOD z = +0.035
- `N16_Hetero_K4`: Primary z = +0.674 | Sealed/OOD z = +0.602
- **N4_Hetero_vs_N16_Homo_ood**: Δz = +0.185 [-0.08, +0.44], p = 0.1744
- **N16_Hetero_vs_N16_Homo_ood**: Δz = +0.567 [+0.20, +0.89], p = 0.0001498
- **N16_Hetero_vs_N4_Hetero_ood**: Δz = +0.382 [+0.01, +0.75], p = 0.03562
