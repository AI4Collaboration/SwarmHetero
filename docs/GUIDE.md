# Reader's Guide: Experimental Design, Naming Conventions & Metrics

This guide explains every shorthand label, condition ID, metric, and folder used across the **SwarmHetero** codebase and result tables so you can read any CSV, JSON, or report without guesswork.

---

## 1. Core Experimental Setup (Constant Across Every Run)

Every single experiment in this repository follows the same controlled protocol:
- **Swarm size & budget:** **3 agents × 4 rounds = 12 total LLM calls per task**. When agents spend a round talking (critique or debate), those talk turns come *out of* the same 12-call budget (so compute is strictly matched).
- **Models (3 open-weight families via OpenRouter):**
  - `D` = `deepseek/deepseek-v4.1-flash-1017` (DeepSeek-V4.1-Flash)
  - `K` = `moonshotai/kimi-k3.1-pro` (Kimi-K3.1-Pro)
  - `G` = `z-ai/glm-5.3` (GLM-5.3)
- **Zero random-seed repetition:** Statistical power comes from **64 distinct tasks across 3 mainstream benchmarks** (30 AlgoTune + 24 SRBench/LLM-SR + 10 ALE-Bench LITE) paired with within-task Wilcoxon signed-rank tests and 5,000-resample paired bootstrap 95% confidence intervals.
- **Exact roster balance (`1/3 D + 1/3 K + 1/3 G`):** Whenever we compare a multi-model swarm (`W1` or `W2`) against single-model swarms (`W0`) or against any prompting rung (`B0`–`B5`), every compared group uses the **exact same 1/3 DeepSeek + 1/3 Kimi + 1/3 GLM compute mixture** (and roughly the same ~$11–$12 total USD spend across all 64 tasks). That way, heterogeneity gains can never be confounded by simply using a stronger backbone more often.

---

## 2. How to Read Condition IDs

Condition IDs follow the pattern `<Weights>_<Roster>_<PromptOrHarness>_<Topology>`.

### Axis A — Model Weight Heterogeneity (`W0 → W1 → W2`)
| Code | Meaning | Rosters Included | Weight Entropy |
|---|---|---|---:|
| `W0` | **Homogeneous** (1 model family) | `D` (`D+D+D`), `K` (`K+K+K`), `G` (`G+G+G`) | 0.00 bits |
| `W1` | **2-Family Mix** (2 model families) | `DDK`, `KKG`, `GGD` (averaged for exact `1/3 D + 1/3 K + 1/3 G` balance) | 0.92 bits |
| `W2` | **3-Family Mix** (all 3 model families) | `DKG` (`DeepSeek + Kimi + GLM`) | 1.58 bits |

### Axis B — 6-Rung Prompting-to-Harness Diversity Ladder (`B0 → B5`)
All 6 rungs are run on **each** homogeneous backbone (`D`, `K`, `G`) under `island_crossover` and averaged `1/3 D + 1/3 K + 1/3 G`:

| Rung | Code in CSVs | Plain-English Description |
|---|---|---|
| **B0** | `H0_base` | **Baseline:** Identical standard prompt for all 3 agents, identical temperature `T = 0.4`. |
| **B1** | `P1_temp` | **Temperature Diversity:** Identical `H0_base` prompt, diverse sampling temperatures `T = (0.1, 0.5, 0.9)`. |
| **B2** | `H1_persona` | **Surface Personas:** Stylistic identity labels (*Scholar / Bold Hacker / Zen Minimalist* or domain equivalents), no methodological guidance. |
| **B3** | `P2_cognitive` | **Pure Cognitive-Strategy Prompting:** Three domain-general reasoning strategies (*First-Principles Structural Decomposer* / *Contrarian Anti-Consensus Explorer* / *Systematic Adversarial Stress-Tester*), zero domain hints and zero extra tools. |
| **B4** | `H2_skills` | **Domain Functional Skills:** Three benchmark-specific specialist engineering/scientific roles (e.g., Algorithmic Reformulator / Low-Level Cython-Numba Compiler / Edge-Case Stabilizer), zero extra tools. |
| **B5** | `H3_harness` | **Asymmetric Diagnostic Tool Harness:** `H2_skills` plus **distinct programmatic diagnostic probes per agent** computed strictly on dev/train data (e.g., Scaling Probe / `cProfile` Hotspots / Per-Instance Diagnostics on AlgoTune; Monotonicity Probe / Residual Basis Correlation / Core-vs-Tail Drift Audit on SRBench; Input Scale Probe / Timing Headroom / Worst-Seed Judge Forensics on ALE-Bench). |

### Axis C — Collaboration Topologies (All Strictly 12 Calls / Task)
| Code | Calls (Code / Talk) | How the 3 Agents Interact |
|---|:---:|---|
| `isolated` | 12 / 0 | Zero communication; 3 independent 4-round trajectories, best dev candidate selected at the end. |
| `island` (`island_crossover`) | 12 / 0 | Rounds 1–2 isolated; Rounds 3–4 each agent sees peers' best verified code for cross-pollination. |
| `shared` (`shared_pool`) | 12 / 0 | Round 1 parallel; Rounds 2–4 all agents refine the single verifier-gated global-best code. |
| `discuss` (`discuss_critique`) | 9 / 3 | Round 1 code → Round 2 structured cross-agent critique & fusion blueprint (no code) → Rounds 3–4 fused code. |
| `debate2` (`debate_2round`) | 6 / 6 | Round 1 code → Round 2 critique → Round 3 rebuttal & consensus → Round 4 final code. |
| `role_pipeline` | 12 sequential | 4 cycles of sequential handoff (`Architect → Kernel Compiler → Boundary Auditor`), tested with model-aligned (`D→K→G`), swapped (`K→G→D`), and homogeneous (`D→D→D`, `G→G→G`) assignments (AlgoTune 45-condition deep-dive). |

---

## 3. Metrics Reference

- **AlgoTune (30 tasks):**
  - **Test / OOD Speedup (HM & GM):** Official harmonic mean (HM, standard AlgoTune metric; penalizes regressions heavily) and geometric mean (GM) speedup over reference `solve()` across 12 unseen test instances and 6 unseen larger-scale OOD instances (`1.5×–3×` larger inputs), measured on a single pinned CPU core (`OMP_NUM_THREADS=1`).
- **SRBench + LLM-SR (24 tasks):**
  - **Skill Score = \(\log_{10}(1 / \text{clip}(\text{NMSE}, 10^{-12}, 1.0))\):** Higher is better (`0.0` = mean predictor baseline, `1.0` = 90% variance explained / \(R^2=0.90\), `2.0` = 99% / \(R^2=0.99\), `12.0` = exact analytical law recovery). Evaluated separately on sealed in-distribution (`id_test`) and sealed extrapolation (`ood_test`) regimes after BFGS parameter fitting (`MAX_NPARAMS=10`).
- **ALE-Bench LITE (10 official tasks):**
  - **AtCoder Human Elo Performance Rating & Human Percentile:** Computed via the exact official AtCoder `Standings`, `RelativeResults`, and `RankPerformanceMap` formulas from `SakanaAI/ALE-Bench` across all **2,200 official sealed `private_lite` seeds** per condition (`g++ -O2 -std=gnu++20` + official compiled Rust judges).
- **Cross-Benchmark Pooled z-Score (`N = 64` tasks):**
  - Because the 3 benchmarks use different native scales (`log(speedup)`, `log10(1/NMSE)`, `AtCoder Elo`), each task's scores are standardized to mean `0` and standard deviation `1` across the evaluated condition universe before pooling. Positive `z` = above average on that task; `Δz` = paired within-task difference across all 64 tasks.
- **Effective Channel Count \(K^* = 2^{H(\rho)}\) (Yang et al., 2026):**
  - Label-free spectral diversity of candidate code ASTs (Python AST for AlgoTune/SRBench; C++20 structural features for ALE-Bench), decomposed into **`K*_valid`** (valid passing solutions only) vs. **`K*_invalid`** (failing solutions only).
