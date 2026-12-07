# Unified 3-Benchmark Meta-Analysis (N = 64 Tasks x 16 Core Conditions = 1024 Matched Runs)

Benchmarks:
1. **AlgoTune** (NeurIPS 2025 D&B): 30 scientific/CS speedup tasks (Python/Cython, Sealed ID + Larger-Scale OOD)
2. **SRBench + LLM-SR** (NeurIPS 2021 D&B + ICLR 2025 Oral): 24 scientific equation discovery tasks (BFGS, Sealed ID + Extrapolation OOD)
3. **ALE-Bench LITE** (NeurIPS 2025 D&B, Sakana AI & AtCoder): 10 official LITE NP-hard heuristic tasks (C++20, Official Human Elo on 2,200 Sealed Private Seeds)

## Pooled Cross-Benchmark Ranking (Within-Task Standardized z-Score across All 64 Tasks)

| Rank | Condition | Pooled Primary z | Pooled OOD/Sealed z | AlgoTune (Test / OOD z) | SRBench (ID / OOD z) | ALE-Bench (Elo z) | Sealed Crashes |
|---:|---|---:|---:|---|---|---:|---:|
| 1 | `W2_DKG_H3_shared` | **+0.372** | +0.188 | +0.34 / +0.21 | +0.45 / +0.13 | +0.28 | 0/56 |
| 2 | `W2_DKG_H0_island` | **+0.349** | +0.265 | +0.21 / +0.06 | +0.39 / +0.35 | +0.68 | 0/56 |
| 3 | `W1_DDK_H0_island` | **+0.347** | +0.274 | +0.50 / +0.36 | +0.23 / +0.22 | +0.15 | 1/57 |
| 4 | `W2_DKG_H0_isolated` | **+0.294** | +0.288 | +0.44 / +0.32 | +0.05 / +0.18 | +0.44 | 0/56 |
| 5 | `W2_DKG_H3_isolated` | **+0.252** | +0.117 | +0.33 / +0.25 | +0.23 / -0.03 | +0.08 | 0/55 |
| 6 | `W0_K_H0_island` | **+0.220** | +0.355 | +0.03 / +0.25 | +0.17 / +0.26 | +0.91 | 0/56 |
| 7 | `W2_DKG_H3_discuss` | **+0.174** | +0.124 | +0.18 / +0.27 | +0.18 / -0.06 | +0.13 | 1/56 |
| 8 | `W1_KKG_H0_island` | **+0.137** | +0.131 | +0.23 / +0.18 | +0.16 / +0.21 | -0.18 | 2/56 |
| 9 | `W2_DKG_H0_discuss` | **-0.022** | +0.039 | -0.13 / +0.01 | -0.01 / -0.02 | +0.26 | 1/52 |
| 10 | `W0_D_H2_skills_island` | **-0.082** | -0.072 | +0.31 / +0.07 | -0.16 / +0.17 | -1.06 | 1/53 |
| 11 | `W2_DKG_H3_debate2` | **-0.088** | -0.139 | -0.22 / -0.19 | -0.02 / -0.20 | +0.15 | 0/55 |
| 12 | `W0_D_H0_island` | **-0.145** | -0.159 | +0.31 / +0.12 | -0.33 / -0.13 | -1.08 | 2/52 |
| 13 | `W1_GGD_H0_island` | **-0.216** | -0.136 | -0.20 / -0.08 | -0.15 / -0.09 | -0.42 | 1/53 |
| 14 | `W0_G_H2_skills_island` | **-0.426** | -0.421 | -0.48 / -0.35 | -0.41 / -0.56 | -0.30 | 0/52 |
| 15 | `W0_G_H1_persona_island` | **-0.566** | -0.534 | -0.87 / -0.72 | -0.50 / -0.60 | +0.17 | 2/52 |
| 16 | `W0_G_H0_island` | **-0.601** | -0.318 | -0.98 / -0.75 | -0.29 / +0.18 | -0.21 | 1/52 |

## Cross-Benchmark Hypothesis Replication — Primary Metric (Pooled N = 64 Tasks)

| Hypothesis | AlgoTune Test Δz (p) | SRBench ID Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N=64 Primary Δz [95% CI] (Wilcoxon p)** |
|---|---|---|---|---|
| Pillar 1a: W1_bal vs W0_bal (Weights Diversity) | +0.39 (p=0.002) | +0.23 (p=0.132) | -0.03 (p=0.695) | **+0.265 [+0.07, +0.46] (p=0.002777)** |
| Pillar 1b: W2_DKG vs W0_bal (3-Family Weights) | +0.42 (p=0.029) | +0.54 (p=0.002) | +0.80 (p=0.027) | **+0.524 [+0.30, +0.76] (p=7.229e-05)** |
| Pillar 2a: H1_persona vs H0 (GLM Decorative) | +0.11 (p=0.686) | -0.20 (p=0.678) | +0.38 (p=0.652) | **+0.035 [-0.27, +0.34] (p=0.8538)** |
| Pillar 2b: H2_skills vs H1_persona (GLM Skills) | +0.38 (p=0.045) | +0.09 (p=0.678) | -0.47 (p=0.203) | **+0.141 [-0.18, +0.44] (p=0.2242)** |
| Pillar 2c: H2_skills vs H0 (DeepSeek Skills) | -0.01 (p=0.746) | +0.17 (p=0.808) | +0.02 (p=0.734) | **+0.063 [-0.24, +0.38] (p=0.6936)** |
| Pillar 3a: H0_discuss vs H0_isolated (Naive Talk) | -0.57 (p=0.014) | -0.06 (p=0.231) | -0.18 (p=0.846) | **-0.316 [-0.59, -0.06] (p=0.01035)** |
| Pillar 3b: H3_discuss vs H0_discuss (Harness x Talk) | +0.31 (p=0.056) | +0.19 (p=0.517) | -0.13 (p=0.652) | **+0.196 [-0.04, +0.43] (p=0.1232)** |
| Pillar 3c: H3_discuss vs H3_debate2 (25% vs 50% Talk) | +0.40 (p=0.029) | +0.20 (p=0.464) | -0.02 (p=1.000) | **+0.261 [-0.01, +0.51] (p=0.03238)** |
| Pillar 3d: H3_discuss vs W0_bal (Full 2D Gain) | +0.40 (p=0.041) | +0.33 (p=0.057) | +0.26 (p=0.557) | **+0.349 [+0.10, +0.61] (p=0.006283)** |

## Cross-Benchmark Hypothesis Replication — OOD / Sealed Generalization (Pooled N = 64 Tasks)

| Hypothesis | AlgoTune OOD Δz (p) | SRBench OOD Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N=64 OOD Δz [95% CI] (Wilcoxon p)** |
|---|---|---|---|---|
| Pillar 1a: W1_bal vs W0_bal (Weights Diversity) | +0.28 (p=0.025) | +0.01 (p=0.766) | -0.03 (p=0.695) | **+0.130 [-0.04, +0.29] (p=0.05151)** |
| Pillar 1b: W2_DKG vs W0_bal (3-Family Weights) | +0.19 (p=0.382) | +0.24 (p=0.196) | +0.80 (p=0.027) | **+0.306 [+0.06, +0.57] (p=0.02762)** |
| Pillar 2a: H1_persona vs H0 (GLM Decorative) | +0.03 (p=0.848) | -0.78 (p=0.006) | +0.38 (p=0.652) | **-0.217 [-0.54, +0.11] (p=0.06231)** |
| Pillar 2b: H2_skills vs H1_persona (GLM Skills) | +0.37 (p=0.052) | +0.04 (p=0.640) | -0.47 (p=0.203) | **+0.113 [-0.21, +0.43] (p=0.2167)** |
| Pillar 2c: H2_skills vs H0 (DeepSeek Skills) | -0.05 (p=0.701) | +0.29 (p=0.078) | +0.02 (p=0.734) | **+0.088 [-0.24, +0.43] (p=0.8128)** |
| Pillar 3a: H0_discuss vs H0_isolated (Naive Talk) | -0.31 (p=0.092) | -0.20 (p=0.190) | -0.18 (p=0.846) | **-0.249 [-0.55, +0.04] (p=0.03605)** |
| Pillar 3b: H3_discuss vs H0_discuss (Harness x Talk) | +0.26 (p=0.304) | -0.04 (p=0.804) | -0.13 (p=0.652) | **+0.086 [-0.15, +0.32] (p=0.6169)** |
| Pillar 3c: H3_discuss vs H3_debate2 (25% vs 50% Talk) | +0.46 (p=0.027) | +0.14 (p=0.860) | -0.02 (p=1.000) | **+0.264 [-0.02, +0.54] (p=0.1083)** |
| Pillar 3d: H3_discuss vs W0_bal (Full 2D Gain) | +0.40 (p=0.024) | -0.16 (p=0.417) | +0.26 (p=0.557) | **+0.165 [-0.08, +0.41] (p=0.1493)** |

## Cross-Benchmark Mechanistic Correlations (Within-Task Standardized Primary | OOD)

- `weight_entropy_bits`: AlgoTune (30 Tasks): Prim ρ=+0.187 (p=3.76e-05), OOD ρ=+0.163 (p=0.000329) | SRBench+LLM-SR (24 Tasks): Prim ρ=+0.153 (p=0.00259), OOD ρ=+0.069 (p=0.178) | ALE-Bench LITE (10 Tasks): Prim ρ=+0.274 (p=0.000456), OOD ρ=+0.274 (p=0.000456)
- `k_star_ast_valid`: AlgoTune (30 Tasks): Prim ρ=+0.195 (p=1.72e-05), OOD ρ=+0.154 (p=0.000708) | SRBench+LLM-SR (24 Tasks): Prim ρ=-0.017 (p=0.747), OOD ρ=-0.111 (p=0.0293) | ALE-Bench LITE (10 Tasks): Prim ρ=+0.103 (p=0.196), OOD ρ=+0.103 (p=0.196)
- `k_star_ast_invalid`: AlgoTune (30 Tasks): Prim ρ=-0.038 (p=0.403), OOD ρ=-0.041 (p=0.37) | SRBench+LLM-SR (24 Tasks): Prim ρ=-0.016 (p=0.761), OOD ρ=-0.029 (p=0.576) | ALE-Bench LITE (10 Tasks): Prim ρ=-0.035 (p=0.664), OOD ρ=-0.035 (p=0.664)
- `k_star_ast_all`: AlgoTune (30 Tasks): Prim ρ=+0.063 (p=0.169), OOD ρ=+0.017 (p=0.71) | SRBench+LLM-SR (24 Tasks): Prim ρ=-0.021 (p=0.677), OOD ρ=-0.114 (p=0.0252) | ALE-Bench LITE (10 Tasks): Prim ρ=+0.020 (p=0.8), OOD ρ=+0.020 (p=0.8)
