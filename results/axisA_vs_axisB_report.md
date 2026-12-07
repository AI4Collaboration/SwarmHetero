# Unified 2D Analysis: Axis A (Weights) vs. Axis B (6-Rung Prompting-to-Harness) Across All 3 Benchmarks (N = 64 Tasks)

Every Axis B rung and Axis A rung is **exact roster-balanced (`1/3 DeepSeek + 1/3 Kimi + 1/3 GLM`)** across all 64 tasks (AlgoTune 30T + SRBench+LLM-SR 24T + ALE-Bench LITE 10T), strictly budget-matched to 12 LLM calls/task.

## Roster-Balanced Ladder Comparison (Within-Task Standardized z-Score across All 64 Tasks)

| Group / Rung | Pooled Primary z | Pooled OOD z | AlgoTune (Test / OOD) | SRBench (ID / OOD) | ALE-Bench (Elo) | Mean K*_valid (Algo / SR / ALE) | Avg 64T USD |
|---|---:|---:|---|---|---:|---|---:|
| `B0_H0_base` | **-0.156** | -0.078 | -0.21 / -0.21 | -0.11 / +0.09 | -0.10 | 2.05 / 1.55 / 5.30 | $11.44 |
| `B1_P1_temp` | **-0.008** | -0.008 | +0.01 / +0.03 | -0.00 / -0.02 | -0.07 | 2.15 / 1.57 / 5.56 | $11.59 |
| `B2_H1_persona` | **-0.145** | -0.146 | -0.21 / -0.24 | -0.08 / -0.04 | -0.11 | 2.21 / 1.57 / 6.13 | $10.97 |
| `B3_P2_cognitive` | **-0.110** | -0.075 | -0.04 / -0.03 | -0.28 / -0.19 | +0.07 | 2.20 / 1.59 / 5.90 | $12.20 |
| `B4_H2_skills` | **+0.014** | -0.036 | +0.11 / +0.03 | -0.04 / -0.07 | -0.14 | 2.28 / 1.56 / 5.57 | $12.10 |
| `B5_H3_harness` | **+0.047** | +0.128 | +0.04 / +0.21 | +0.10 / +0.09 | -0.05 | 2.20 / 1.62 / 5.70 | $11.55 |
| `A1_W1_2fam_H0` | **+0.045** | +0.037 | +0.12 / +0.08 | +0.05 / +0.08 | -0.19 | 2.29 / 1.68 / 5.16 | $11.54 |
| `A2_W2_3fam_H0_island` | **+0.289** | +0.210 | +0.13 / -0.00 | +0.33 / +0.28 | +0.67 | 2.46 / 1.82 / 6.06 | $12.09 |
| `A2_W2_3fam_H0_isolated` | **+0.187** | +0.171 | +0.25 / +0.12 | +0.04 / +0.16 | +0.35 | 2.58 / 1.82 / 4.87 | $12.08 |
| `C1_2D_W2_H3_shared` | **+0.305** | +0.138 | +0.27 / +0.15 | +0.38 / +0.09 | +0.21 | 2.31 / 1.68 / 4.85 | $11.84 |
| `C2_2D_W2_H3_discuss` | **+0.105** | +0.038 | +0.08 / +0.15 | +0.17 / -0.10 | +0.04 | 2.24 / 1.64 / 3.79 | $9.79 |

## Head-to-Head Paired Tests — Pooled Primary Metric (N = 64 Tasks)

| Comparison | AlgoTune Δz (p) | SRBench Δz (p) | ALE-Bench Δz (p) | **Pooled N=64 Primary Δz [95% CI] (Wilcoxon p)** |
|---|---|---|---|---|
| B1_P1_temp vs B0_H0 (Sampling Diversity) | +0.22 (p=0.064) | +0.11 (p=0.548) | +0.02 (p=0.922) | **+0.147 [-0.00, +0.30] (p=0.08541)** |
| B2_H1_persona vs B0_H0 (Surface Persona) | +0.01 (p=0.935) | +0.03 (p=0.953) | -0.01 (p=0.922) | **+0.011 [-0.18, +0.20] (p=0.8741)** |
| B3_P2_cognitive vs B0_H0 (Pure Cognitive Prompting) | +0.18 (p=0.205) | -0.17 (p=0.245) | +0.16 (p=0.275) | **+0.046 [-0.12, +0.21] (p=0.5315)** |
| B3_P2_cognitive vs B2_H1_persona (Cognitive vs Persona) | +0.17 (p=0.280) | -0.19 (p=0.349) | +0.18 (p=0.232) | **+0.035 [-0.15, +0.21] (p=0.5412)** |
| B4_H2_skills vs B0_H0 (Domain Functional Skills) | +0.32 (p=0.015) | +0.07 (p=0.523) | -0.05 (p=0.846) | **+0.169 [-0.01, +0.35] (p=0.03555)** |
| B4_H2_skills vs B2_H1_persona (Skills vs Persona) | +0.32 (p=0.031) | +0.04 (p=0.798) | -0.03 (p=1.000) | **+0.158 [-0.03, +0.34] (p=0.08256)** |
| B4_H2_skills vs B3_P2_cognitive (Domain vs Generic Prompt) | +0.15 (p=0.221) | +0.23 (p=0.261) | -0.21 (p=0.027) | **+0.123 [-0.04, +0.28] (p=0.2632)** |
| B5_H3_harness vs B0_H0 (Asymmetric Tool Harness) | +0.25 (p=0.124) | +0.21 (p=0.284) | +0.05 (p=0.695) | **+0.203 [+0.01, +0.40] (p=0.05436)** |
| B5_H3_harness vs B4_H2_skills (Tools over Skills) | -0.07 (p=0.440) | +0.14 (p=0.671) | +0.09 (p=0.492) | **+0.033 [-0.13, +0.21] (p=0.9414)** |
| A2_W2_H0 vs B0_H0 (Pure 3-Fam Weights Gain) | +0.34 (p=0.047) | +0.44 (p=0.001) | +0.77 (p=0.020) | **+0.444 [+0.25, +0.64] (p=7.473e-05)** |
| A2_W2_H0 vs B1_P1_temp (Weights vs Temp) | +0.12 (p=0.262) | +0.33 (p=0.008) | +0.74 (p=0.014) | **+0.297 [+0.11, +0.48] (p=0.001239)** |
| A2_W2_H0 vs B2_H1_persona (Weights vs Persona) | +0.34 (p=0.036) | +0.41 (p=0.008) | +0.78 (p=0.014) | **+0.433 [+0.20, +0.64] (p=8.951e-05)** |
| A2_W2_H0 vs B3_P2_cognitive (Weights vs Cognitive Prompt) | +0.17 (p=0.339) | +0.60 (p=0.000) | +0.60 (p=0.037) | **+0.398 [+0.19, +0.60] (p=0.000377)** |
| A2_W2_H0 vs B4_H2_skills (Weights vs Domain Skills) | +0.02 (p=0.808) | +0.37 (p=0.034) | +0.81 (p=0.010) | **+0.275 [+0.06, +0.49] (p=0.009179)** |
| A2_W2_H0 vs B5_H3_harness (Weights vs Full Tool Harness) | +0.09 (p=0.598) | +0.23 (p=0.181) | +0.72 (p=0.004) | **+0.242 [+0.03, +0.45] (p=0.02215)** |
| C1_W2_H3_shared vs B5_H3_harness (2D vs Pure Harness) | +0.23 (p=0.105) | +0.29 (p=0.089) | +0.26 (p=0.557) | **+0.258 [+0.05, +0.46] (p=0.01113)** |
| C1_W2_H3_shared vs A2_W2_H0 (2D vs Pure Weights) | +0.14 (p=0.262) | +0.06 (p=0.524) | -0.46 (p=0.322) | **+0.016 [-0.24, +0.28] (p=0.5976)** |

## Head-to-Head Paired Tests — Pooled OOD / Sealed Generalization (N = 64 Tasks)

| Comparison | AlgoTune OOD Δz (p) | SRBench OOD Δz (p) | ALE-Bench Elo Δz (p) | **Pooled N=64 OOD Δz [95% CI] (Wilcoxon p)** |
|---|---|---|---|---|
| B1_P1_temp vs B0_H0 (Sampling Diversity) | +0.23 (p=0.064) | -0.11 (p=0.293) | +0.02 (p=0.922) | **+0.069 [-0.09, +0.24] (p=0.5163)** |
| B2_H1_persona vs B0_H0 (Surface Persona) | -0.04 (p=0.626) | -0.13 (p=0.231) | -0.01 (p=0.922) | **-0.068 [-0.24, +0.10] (p=0.233)** |
| B3_P2_cognitive vs B0_H0 (Pure Cognitive Prompting) | +0.18 (p=0.213) | -0.28 (p=0.070) | +0.16 (p=0.275) | **+0.003 [-0.18, +0.17] (p=0.8482)** |
| B3_P2_cognitive vs B2_H1_persona (Cognitive vs Persona) | +0.21 (p=0.105) | -0.15 (p=0.275) | +0.18 (p=0.232) | **+0.071 [-0.09, +0.23] (p=0.2906)** |
| B4_H2_skills vs B0_H0 (Domain Functional Skills) | +0.23 (p=0.109) | -0.16 (p=0.595) | -0.05 (p=0.846) | **+0.041 [-0.14, +0.22] (p=0.4922)** |
| B4_H2_skills vs B2_H1_persona (Skills vs Persona) | +0.27 (p=0.031) | -0.03 (p=0.841) | -0.03 (p=1.000) | **+0.109 [-0.06, +0.28] (p=0.145)** |
| B4_H2_skills vs B3_P2_cognitive (Domain vs Generic Prompt) | +0.06 (p=0.612) | +0.12 (p=0.522) | -0.21 (p=0.027) | **+0.039 [-0.12, +0.20] (p=0.7183)** |
| B5_H3_harness vs B0_H0 (Asymmetric Tool Harness) | +0.42 (p=0.014) | +0.00 (p=0.891) | +0.05 (p=0.695) | **+0.205 [+0.01, +0.40] (p=0.03934)** |
| B5_H3_harness vs B4_H2_skills (Tools over Skills) | +0.19 (p=0.096) | +0.17 (p=0.580) | +0.09 (p=0.492) | **+0.164 [-0.00, +0.34] (p=0.05436)** |
| A2_W2_H0 vs B0_H0 (Pure 3-Fam Weights Gain) | +0.21 (p=0.393) | +0.19 (p=0.154) | +0.77 (p=0.020) | **+0.287 [+0.07, +0.52] (p=0.02126)** |
| A2_W2_H0 vs B1_P1_temp (Weights vs Temp) | -0.03 (p=0.984) | +0.30 (p=0.030) | +0.74 (p=0.014) | **+0.218 [-0.02, +0.44] (p=0.02126)** |
| A2_W2_H0 vs B2_H1_persona (Weights vs Persona) | +0.24 (p=0.253) | +0.32 (p=0.066) | +0.78 (p=0.014) | **+0.355 [+0.12, +0.59] (p=0.002869)** |
| A2_W2_H0 vs B3_P2_cognitive (Weights vs Cognitive Prompt) | +0.03 (p=0.792) | +0.47 (p=0.011) | +0.60 (p=0.037) | **+0.284 [+0.05, +0.51] (p=0.009359)** |
| A2_W2_H0 vs B4_H2_skills (Weights vs Domain Skills) | -0.03 (p=0.935) | +0.35 (p=0.108) | +0.81 (p=0.010) | **+0.246 [-0.00, +0.48] (p=0.03623)** |
| A2_W2_H0 vs B5_H3_harness (Weights vs Full Tool Harness) | -0.21 (p=0.280) | +0.19 (p=0.225) | +0.72 (p=0.004) | **+0.082 [-0.18, +0.34] (p=0.3344)** |
| C1_W2_H3_shared vs B5_H3_harness (2D vs Pure Harness) | -0.06 (p=0.984) | -0.01 (p=0.900) | +0.26 (p=0.557) | **+0.010 [-0.20, +0.22] (p=0.6596)** |
| C1_W2_H3_shared vs A2_W2_H0 (2D vs Pure Weights) | +0.15 (p=0.262) | -0.19 (p=0.502) | -0.46 (p=0.322) | **-0.072 [-0.34, +0.21] (p=0.8195)** |

## Per-Backbone Sensitivity to Axis B Prompting Diversity (64 Tasks, Primary / OOD z)

| Backbone | B0 H0_base | B1 P1_temp | B2 H1_persona | B3 P2_cognitive | B4 H2_skills | B5 H3_harness |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | -0.11 / -0.19 | +0.09 / +0.04 | -0.03 / +0.06 | -0.14 / -0.16 | -0.08 / -0.10 | +0.18 / +0.19 |
| Kimi-K3.1-Pro | +0.20 / +0.30 | +0.37 / +0.37 | +0.13 / +0.03 | +0.46 / +0.47 | +0.54 / +0.44 | +0.34 / +0.45 |
| GLM-5.3 | -0.56 / -0.34 | -0.49 / -0.44 | -0.54 / -0.52 | -0.65 / -0.54 | -0.42 / -0.45 | -0.37 / -0.26 |
