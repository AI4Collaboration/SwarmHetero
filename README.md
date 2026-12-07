# SwarmHetero: (How Much) Does Heterogeneity Matter in Swarm Scaling?

A controlled empirical study (**2,072 verified runs / 24,864 OpenRouter LLM calls**, zero random seeds) comparing **(A) Progressive Weights-Based Heterogeneity** (`W0 → W1 → W2` across strictly 3 OSS model families: DeepSeek, Kimi, GLM) against **(B) a symmetric 6-rung Prompting-to-Harness Diversity Ladder** (`H0 Base → P1 Temperature → H1 Surface Persona → P2 Cognitive/Anti-Consensus Prompting → H2 Domain Skills → H3 Asymmetric Diagnostic Tools`), and testing how both interact with **(C) 6 Inter-Agent Collaboration Mechanisms** across **three mainstream peer-reviewed open-ended benchmarks (64 tasks total)**.

---

## Benchmarks & Protocol (Strictly Matched 12 LLM Calls / Task, Zero Random Seeds)

| # | Benchmark | Venue & Citation | Paradigm & Verifier | Tasks | Sealed Eval & OOD | Runs |
|---|---|---|---|:---:|---|---:|
| **1** | **[AlgoTune](https://github.com/oripress/AlgoTune)** | Press et al., **NeurIPS 2025 D&B** ([arXiv:2507.15887](https://arxiv.org/abs/2507.15887)) | Exact scientific/CS speedup (Python/NumPy/SciPy/Numba + `-O3` Cython, pinned single CPU core) | **30** (11 domains) | Dev (6) → Sealed Test (12) → **Sealed OOD Larger-Scale (6)** | **1,120** |
| **2** | **[SRBench](https://github.com/cavalab/srbench) + [LLM-SR](https://github.com/deep-symbolic-mathematics/LLM-SR)** | La Cava et al., **NeurIPS 2021 D&B** ([arXiv:2107.14351](https://arxiv.org/abs/2107.14351), via [PMLB](https://github.com/EpistasisLab/pmlb)); Shojaee et al., **ICLR 2025 Oral** ([arXiv:2404.18400](https://arxiv.org/abs/2404.18400)) | Open-ended scientific equation discovery (NumPy + SciPy BFGS: 4 LLM-SR + 8 Strogatz ODE + 6 Feynman + 6 Real-World) | **24** (4 strata) | Train → Sealed ID Test → **Official Extrapolation OOD** | **672** |
| **3** | **[ALE-Bench LITE](https://github.com/SakanaAI/ALE-Bench)** | Imajuku et al. (Sakana AI & AtCoder), **NeurIPS 2025 D&B** ([arXiv:2506.09050](https://arxiv.org/abs/2506.09050), [HF Dataset](https://huggingface.co/datasets/SakanaAI/ALE-Bench)) | NP-hard heuristic algorithm engineering (C++20 `g++ -O2` + native official Rust `gen`/`tester`/`vis` judges) | **10** (official LITE) | `public_lite` (5) → **All 2,200 Sealed `private_lite` Cases** (Official Human Elo) | **280** |

**Models (OpenRouter, strictly 3 OSS families):** `deepseek/deepseek-v4.1-flash-1017` (`D`), `moonshotai/kimi-k3.1-pro` (`K`), `z-ai/glm-5.3` (`G`). Realized structural diversity is measured via label-free Effective Channel Count \(K^* = 2^{H(\rho)}\) (Yang et al., 2026, [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)), decomposed into valid (\(K^*_{\text{AST, valid}}\)) vs. invalid (\(K^*_{\text{AST, invalid}}\)) code trajectories.

---

## Executive Summary: Six Core Findings

### 1. Pure 3-Family Weights Diversity (`W2 + H0`) Significantly Beats Every Single Prompting & Harness Rung (`B1–B5`) on the Exact Same `1/3 D + 1/3 K + 1/3 G` Budget

![Axis B Prompting-to-Harness Ladder vs. Axis A Weights Diversity across 64 Tasks](figures/fig_cross3_axisB_prompting_ladder.png)

Comparing pure 3-family weights diversity (`A2: W2_DKG_H0_island`, zero prompt engineering, `$12.09` across 64 tasks) directly against every roster-balanced homogeneous Axis B rung (`1/3 D + 1/3 K + 1/3 G`, `$10.97–$12.20`):

| Head-to-Head Comparison (Exact `1/3 D + 1/3 K + 1/3 G`, N = 64 Tasks) | AlgoTune (30T) | SRBench (24T) | ALE-Bench (10T) | **Pooled Primary Δz [95% CI] (Wilcoxon p)** | **Pooled OOD Δz (p)** |
|---|---:|---:|---:|---:|---:|
| **`W2 Weights` vs. `B0: H0 Baseline`** | +0.34 (p=0.047) | +0.44 (p=0.001) | +0.77 (p=0.020) | **+0.444 [+0.25, +0.64] (p = 7.5×10⁻⁵)** | **+0.287 (p = 0.021)** |
| **`W2 Weights` vs. `B1: P1_temp` (`0.1/0.5/0.9`)** | +0.12 (p=0.262) | +0.33 (p=0.008) | +0.74 (p=0.014) | **+0.297 [+0.11, +0.48] (p = 0.0012)** | **+0.218 (p = 0.021)** |
| **`W2 Weights` vs. `B2: H1_persona` (Surface Persona)** | +0.34 (p=0.036) | +0.41 (p=0.008) | +0.78 (p=0.014) | **+0.433 [+0.20, +0.64] (p = 9.0×10⁻⁵)** | **+0.355 (p = 0.0029)** |
| **`W2 Weights` vs. `B3: P2_cognitive` (Cognitive Prompt)** | +0.17 (p=0.339) | +0.60 (p=0.0003) | +0.60 (p=0.037) | **+0.398 [+0.19, +0.60] (p = 0.00038)** | **+0.284 (p = 0.0094)** |
| **`W2 Weights` vs. `B4: H2_skills` (Domain Skills)** | +0.02 (p=0.808) | +0.37 (p=0.034) | +0.81 (p=0.010) | **+0.275 [+0.06, +0.49] (p = 0.0092)** | **+0.246 (p = 0.036)** |
| **`W2 Weights` vs. `B5: H3_harness` (Asymmetric Tools)** | +0.09 (p=0.598) | +0.23 (p=0.181) | +0.72 (p=0.004) | **+0.242 [+0.03, +0.45] (p = 0.022)** | +0.082 (p = 0.334) |

- Weight entropy correlates significantly positively with performance on **3/3 benchmarks**: AlgoTune (\(\rho = +0.187, p = 3.8\times 10^{-5}\)), SRBench+LLM-SR (\(\rho = +0.153, p = 0.0026\)), and ALE-Bench LITE (\(\rho = +0.274, p = 0.00046\)).
- On **ALE-Bench LITE**, `W2_DKG_H0_island` reaches **1603 Elo (+306 Elo vs. `W0`, 9W/1L, \(p=0.0195\))**, outperforming homogeneous flagship Kimi on Human Percentile (`69.1% vs. 68.9%`) and Normalized Top-1 (`0.631 vs. 0.626`) at **2.4× lower USD cost (`$3.77 vs. $9.09`)**.

### 2. The 6-Rung Prompting-to-Harness Hierarchy, Realized `K*` Ceiling & Capability-Gated Prompting Law

![Realized K* Structural Diversity Ceiling and Per-Backbone Capability-Gated Prompting Response](figures/fig_cross4_realized_kstar_and_models.png)

- **Empirical Axis B ordering (64 tasks, roster-balanced):** `H1_persona` (`-0.145`, exact zero vs. `H0` `-0.156`, \(p = 0.874\), hurts OOD `-0.146`) < `P2_cognitive` (`-0.110`, \(p = 0.532\)) < `P1_temp` (`-0.008`, \(p = 0.085\)) < `H2_skills` (`+0.014`, **significant Primary gain vs. `H0`, \(p = 0.0356\)**) < `H3_harness` (`+0.047`, **only homogeneous rung achieving significant OOD gain vs. `H0`: \(\Delta z = +0.205, p = 0.0393\)**).
- **Structural Diversity Ceiling:** Prompting a single model saturates realized valid structural channels (`AlgoTune K*_valid`: `2.05 → 2.28`; `SRBench`: `1.55 → 1.62`), whereas combining distinct pretraining/RL weights (`W2`) breaks past that ceiling (`2.46–2.58` / `1.82`).
- **Capability-Gated Prompting Law:** Prompting diversity strongly amplifies the strongest backbone while failing on weaker backbones (64-task Primary / OOD z-score):

| Backbone | `B0 H0_base` | `B1 P1_temp` | `B2 H1_persona` | `B3 P2_cognitive` | `B4 H2_skills` | `B5 H3_harness` |
|---|---:|---:|---:|---:|---:|---:|
| **Kimi-K3.1-Pro** | +0.20 / +0.30 | +0.37 / +0.37 | +0.13 / +0.03 | **+0.46 / +0.47** | **+0.54 / +0.44** | +0.34 / +0.45 |
| **DeepSeek-V4.1-Flash** | -0.11 / -0.19 | +0.09 / +0.04 | -0.03 / +0.06 | -0.14 / -0.16 | -0.08 / -0.10 | **+0.18 / +0.19** |
| **GLM-5.3** | -0.56 / -0.34 | -0.49 / -0.44 | -0.54 / -0.52 | -0.65 / -0.54 | -0.42 / -0.45 | **-0.37 / -0.26** |

### 3. Naive Inter-Agent Discussion Without Asymmetric Tools (`H0_discuss`) Hurts Universally (3/3 Benchmarks)

- Replacing 25% of code calls with ungrounded discussion (`W2_DKG_H0_discuss` vs. `W2_DKG_H0_isolated`) degrades **all three benchmarks** (`AlgoTune p = 0.0141`, `SRBench -0.20 OOD`, `ALE-Bench -75 Elo`): **Pooled Primary \(\Delta z = -0.316\) (\(p = 0.0104\))**, **Pooled OOD \(\Delta z = -0.249\) (\(p = 0.0361\))**.

### 4. Collaboration Domain-Boundary Law: Code-Level Coupling vs. Diagnostic-Grounded Discussion

![Cross-Benchmark 3x3 Replication Grid across AlgoTune, SRBench+LLM-SR, and ALE-Bench LITE](figures/fig_cross1_replication_grid.png)

- **Universal #1 Collaboration Design:** Verifier-gated heterogeneous code coupling (**`W2_DKG_H3_shared`: #1 Pooled Primary z `+0.305`**, significantly beating homogeneous `B5_H3` at \(p = 0.0111\); **`W2_DKG_H0_island`: #2 `+0.289`**; both `0/56` sealed crashes) preserves all 12/12 executable code draws while exchanging verified artifacts across diverse weights.
- **Asymmetric-Tool Grounded Discussion (`W2_DKG_H3_discuss`, 9 code / 3 talk):** Significantly beats 50%-talk debate (`H3_debate2`, **Pooled Primary \(\Delta z = +0.261, p = 0.0324\)**) and **dominates OOD generalization in diagnostic-rich continuous engineering**: AlgoTune (**+68% Test HM `5.01x → 8.39x`, #1 OOD HM `7.91x`, #1 OOD GM `54.99x`, 97% ≥2x, 0/29 crashes**), LLM-SR ICLR'25 (**+56% ID, +134% OOD `0.64 → 1.50`**), and SRBench Real-World (**#1 ID \(R^2 = 0.570\)**). Conversely, on noiseless exact-law discovery (`Strogatz`/`Feynman`) and short-contest C++ (`ALE-Bench`), preserving 12/12 code shots dominates.
- **Role-Model Pipeline Alignment (AlgoTune 45-condition deep-dive):** Matching OSS model priors to sequential stages (`Architect[D] → Kernel[K] → Auditor[G]`: `7.84x` HM / `51.14x` GM) beats swapped assignment (`K → G → D`: `4.66x` / `30.81x`) by **+68%**.

### 5. Mechanistic Diversity Law & Generalization Guardrails

![Pooled 64-Task Meta-Analysis Forest Plot](figures/fig_cross2_meta_forest.png)

- **Invalid structural diversity \(K^*_{\text{AST, invalid}}\)** correlates negatively with OOD/Sealed generalization on **3/3 benchmarks** (`-0.041`, `-0.029`, `-0.035`); naive total \(K^*_{\text{all}}\) has zero positive signal.
- **Valid structural diversity \(K^*_{\text{AST, valid}}\)** positively drives open-ended optimization (`AlgoTune +0.195, p = 1.7×10⁻⁵`; `ALE-Bench +0.103`) while collapsing on exact-law symbolic discovery (`SRBench -0.111`) because exact-law runs converge onto the unique ground-truth AST (`1.55` vs. `1.77`).
- **Over-Optimization Defenses:** (i) Cross-model critique eliminates dev→test and dev→OOD crashes on AlgoTune (`0/83`); (ii) Multi-size dev boundary gating eliminates GLM `H3` crashes (`2/10 → 0/10`) and doubles Sealed Test HM (`3.13x → 6.50x`).

---

## Roster-Balanced 2D Master Summary (N = 64 Tasks, Standardized z-Score)

| Axis / Rung | Mechanism | Pooled Primary z | Pooled OOD z | AlgoTune (Test / OOD) | SRBench (ID / OOD) | ALE-Bench (Elo) | `K*_valid` (Algo/SR/ALE) | Avg 64T USD |
|---|---|---:|---:|---|---|---:|---|---:|
| `B0: H0_base` | Homogeneous baseline (`T=0.4`) | -0.156 | -0.078 | -0.21 / -0.21 | -0.11 / +0.09 | -0.10 | 2.05 / 1.55 / 5.30 | $11.44 |
| `B1: P1_temp` | Sampling diversity (`T=0.1/0.5/0.9`) | -0.008 | -0.008 | +0.01 / +0.03 | -0.00 / -0.02 | -0.07 | 2.15 / 1.57 / 5.56 | $11.59 |
| `B2: H1_persona` | Surface persona prompting | -0.145 | -0.146 | -0.21 / -0.24 | -0.08 / -0.04 | -0.11 | 2.21 / 1.57 / 6.13 | $10.97 |
| `B3: P2_cognitive` | Divergent cognitive-strategy prompting | -0.110 | -0.075 | -0.04 / -0.03 | -0.28 / -0.19 | +0.07 | 2.20 / 1.59 / 5.90 | $12.20 |
| `B4: H2_skills` | Domain-specialized functional skills | +0.014 | -0.036 | +0.11 / +0.03 | -0.04 / -0.07 | -0.14 | 2.28 / 1.56 / 5.57 | $12.10 |
| `B5: H3_harness` | Skills + asymmetric diagnostic tools | +0.047 | +0.128 | +0.04 / **+0.21** | +0.10 / +0.09 | -0.05 | 2.20 / 1.62 / 5.70 | $11.55 |
| `A1: W1_2fam` | 2-family weights (`DDK/KKG/GGD`, `H0`) | +0.045 | +0.037 | +0.12 / +0.08 | +0.05 / +0.08 | -0.19 | 2.29 / 1.68 / 5.16 | $11.54 |
| **`A2: W2_3fam_island`** | **3-family weights (`DKG`, `H0` island)** | **+0.289** | **+0.210** | +0.13 / -0.00 | **+0.33 / +0.28** | **+0.67** | **2.46 / 1.82 / 6.06** | $12.09 |
| `A2: W2_3fam_isolated` | 3-family weights (`DKG`, `H0` isolated) | +0.187 | +0.171 | +0.25 / +0.12 | +0.04 / +0.16 | +0.35 | **2.58 / 1.82** / 4.87 | $12.08 |
| **`C1: 2D W2+H3 Shared`** | **Full 2D (`DKG` + `H3` shared relay)** | **+0.305** | +0.138 | **+0.27** / +0.15 | **+0.38** / +0.09 | +0.21 | 2.31 / 1.68 / 4.85 | $11.84 |
| `C2: 2D W2+H3 Critique` | Full 2D (`DKG` + `H3` 1-rd critique) | +0.105 | +0.038 | +0.08 / +0.15 | +0.17 / -0.10 | +0.04 | 2.24 / 1.64 / 3.79 | **$9.79** |

---

## Included Artifacts

- **2D Axis A vs. Axis B Meta-Analysis:** [`results/axisA_vs_axisB_report.md`](results/axisA_vs_axisB_report.md), [`results/axisA_vs_axisB_meta.json`](results/axisA_vs_axisB_meta.json), [`results/table_axisA_vs_axisB_rungs.csv`](results/table_axisA_vs_axisB_rungs.csv)
- **3-Benchmark Core Meta-Analysis:** [`results/cross_benchmark_report.md`](results/cross_benchmark_report.md), [`results/cross_benchmark_meta.json`](results/cross_benchmark_meta.json), [`results/table_cross_benchmark_conditions.csv`](results/table_cross_benchmark_conditions.csv)
- **Per-Benchmark Reports & Tables:**
  - AlgoTune (30T + 45-condition deep-dive): [`results/paper_results_summary.md`](results/paper_results_summary.md), [`results/table1_scale30_summary.csv`](results/table1_scale30_summary.csv), [`results/mechanism_report.md`](results/mechanism_report.md), [`figures/fig_paper1_30tasks_main.png`](figures/fig_paper1_30tasks_main.png), [`figures/fig_paper2_pareto_30tasks.png`](figures/fig_paper2_pareto_30tasks.png)
  - SRBench + LLM-SR (24T): [`results/srbench_report.md`](results/srbench_report.md), [`results/summary_srbench.csv`](results/summary_srbench.csv)
  - ALE-Bench LITE (10T): [`results/alebench_report.md`](results/alebench_report.md), [`results/summary_alebench_lite10.csv`](results/summary_alebench_lite10.csv)
