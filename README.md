# SwarmHetero: (How Much) Does Heterogeneity Matter in Swarm Scaling?

> **TL;DR (64 tasks across 3 top-venue open-ended benchmarks, 2,072 verified runs, zero random seeds):**
> 1. **Mixing distinct model weights beats every single prompting, sampling, skill, and tool-diversity strategy on the exact same budget.** Combining 3 open-weight families (`DeepSeek + Kimi + GLM`) with zero prompt engineering statistically significantly outperforms homogeneous swarms equipped with temperature sweeps (`p = 0.0012`), surface personas (`p = 9.0×10⁻⁵`), divergent cognitive prompts (`p = 0.0004`), domain skills (`p = 0.0092`), and even asymmetric diagnostic tools (`p = 0.022`).
> 2. **Prompting diversity is capability-gated and hits a single-model diversity ceiling.** Strong models (`Kimi-K3.1-Pro`) gain substantially from cognitive and skill prompting (`+0.34 z`), whereas weaker backbones (`GLM-5.3`) cannot prompt their way into missing capabilities; decorative personas (`H1`) yield exact zero on average (`p = 0.87`) and hurt OOD generalization even on the strongest model.
> 3. **Naive inter-agent discussion hurts universally (3/3 benchmarks, `p = 0.010`).** Under a fixed 12-call budget, verifier-gated code sharing across heterogeneous models is the most reliable universal collaboration mode (`#1` overall, `0/56` sealed crashes), while structured 1-round critique (`9 code + 3 talk`) shines specifically when grounded in asymmetric diagnostic tools on diagnostic-rich engineering tasks (AlgoTune `#1` OOD `7.91x`, LLM-SR `+134%` OOD).

---

## Quick Orientation: How the Study Is Structured

Every experiment runs a **3-agent swarm for 4 rounds = strictly 12 LLM calls per task** (all discussion turns count toward the 12 calls) using **3 open-weight OSS model families** via OpenRouter: **DeepSeek-V4.1-Flash**, **Kimi-K3.1-Pro**, and **GLM-5.3**.

To ensure fair comparisons where stronger models never skew averages, every rung on Axis A and Axis B is **roster-balanced (`1/3 DeepSeek + 1/3 Kimi + 1/3 GLM`)** at an identical **~$11–$12 total cost** across all 64 tasks:

- **Axis A — Model Weight Heterogeneity:** Homogeneous 1-family (`W0`) → 2-family mix (`W1`) → 3-family mix (`W2`), all using the plain baseline prompt (`H0`).
- **Axis B — 6-Rung Prompting-to-Harness Diversity Ladder** (on homogeneous models):
  `Baseline (H0)` → `Temperature Spread (0.1/0.5/0.9)` → `Surface Personas` → `Cognitive / Anti-Consensus Prompts` → `Domain Functional Skills` → `Asymmetric Diagnostic Tools (H3)`.
- **Axis C — 6 Collaboration Topologies** (strictly 12 calls):
  `Isolated (12/0)` · `Island Crossover (12/0)` · `Shared-Pool Relay (12/0)` · `1-Round Critique (9/3)` · `2-Round Debate (6/6)` · `Sequential Role Pipeline (12 sequential)`.

*(New to the condition IDs or metrics? Read [`docs/GUIDE.md`](docs/GUIDE.md) for a 2-minute plain-English decoder.)*

---

## Three Mainstream Open-Ended Benchmarks (64 Tasks Total)

| # | Benchmark | Venue | Task & Verifier | Tasks | Sealed Test & OOD Evaluation | Total Runs |
|---|---|---|---|:---:|---|---:|
| **1** | **[AlgoTune](https://github.com/oripress/AlgoTune)** | **NeurIPS 2025 D&B** ([arXiv:2507.15887](https://arxiv.org/abs/2507.15887)) | Exact scientific/CS speedup (Python/NumPy/SciPy/Numba + `-O3` Cython, pinned single CPU core) | **30** (11 domains) | Dev (6) → Sealed Test (12) → **Larger-Scale OOD (6)** | **1,120** |
| **2** | **[SRBench](https://github.com/cavalab/srbench) + [LLM-SR](https://github.com/deep-symbolic-mathematics/LLM-SR)** | **NeurIPS 2021 D&B** ([arXiv:2107.14351](https://arxiv.org/abs/2107.14351), [PMLB](https://github.com/EpistasisLab/pmlb)) + **ICLR 2025 Oral** ([arXiv:2404.18400](https://arxiv.org/abs/2404.18400)) | Scientific equation discovery via NumPy + SciPy BFGS (4 LLM-SR, 8 Strogatz ODEs, 6 Feynman, 6 Real-World) | **24** (4 strata) | Train → Sealed ID Test → **Extrapolation OOD** | **672** |
| **3** | **[ALE-Bench LITE](https://github.com/SakanaAI/ALE-Bench)** | **NeurIPS 2025 D&B** ([arXiv:2506.09050](https://arxiv.org/abs/2506.09050), [HF Dataset](https://huggingface.co/datasets/SakanaAI/ALE-Bench)) | NP-hard combinatorial heuristics (C++20 `g++ -O2` + native official AtCoder Rust judges) | **10** (official LITE) | `public_lite` (5) → **2,200 Sealed `private_lite` Seeds** (Official Human Elo) | **280** |

Realized structural diversity is measured via label-free Effective Channel Count \(K^* = 2^{H(\rho)}\) (Yang et al., 2026, [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)), decomposed into valid (\(K^*_{\text{AST, valid}}\)) vs. invalid (\(K^*_{\text{AST, invalid}}\)) code trajectories.

---

## Main Results

### 1. Head-to-Head: Weights Heterogeneity vs. Every Prompting & Tool Rung (N = 64 Tasks)

![Axis B Prompting-to-Harness Ladder vs. Axis A Weights Diversity](figures/fig_cross3_axisB_prompting_ladder.png)

Every row below uses the **exact same `1/3 DeepSeek + 1/3 Kimi + 1/3 GLM` budget (~$11–$12 / 64 tasks)** and reports within-task standardized z-scores across all 64 tasks:

| Strategy (Roster-Balanced `1/3 D + 1/3 K + 1/3 G`) | Code ID | Primary z (64T) | OOD z (64T) | AlgoTune (Test / OOD) | SRBench (ID / OOD) | ALE-Bench (Elo) | Valid Channels `K*` (Algo / SR / ALE) | 64T Cost |
|---|---|---:|---:|---|---|---:|---|---:|
| Homogeneous Baseline (`T=0.4`) | `B0_H0_base` | -0.156 | -0.078 | -0.21 / -0.21 | -0.11 / +0.09 | -0.10 | 2.05 / 1.55 / 5.30 | $11.44 |
| Surface Personas (stylistic roles) | `B2_H1_persona` | -0.145 | -0.146 | -0.21 / -0.24 | -0.08 / -0.04 | -0.11 | 2.21 / 1.57 / 6.13 | $10.97 |
| Divergent Cognitive Prompts (domain-general) | `B3_P2_cognitive` | -0.110 | -0.075 | -0.04 / -0.03 | -0.28 / -0.19 | +0.07 | 2.20 / 1.59 / 5.90 | $12.20 |
| Temperature Spread (`0.1 / 0.5 / 0.9`) | `B1_P1_temp` | -0.008 | -0.008 | +0.01 / +0.03 | -0.00 / -0.02 | -0.07 | 2.15 / 1.57 / 5.56 | $11.59 |
| Domain Functional Skills | `B4_H2_skills` | +0.014 | -0.036 | +0.11 / +0.03 | -0.04 / -0.07 | -0.14 | 2.28 / 1.56 / 5.57 | $12.10 |
| Skills + Asymmetric Diagnostic Tools | `B5_H3_harness` | +0.047 | +0.128 | +0.04 / **+0.21** | +0.10 / +0.09 | -0.05 | 2.20 / 1.62 / 5.70 | $11.55 |
| 2-Family Weights Mix (`H0` baseline prompt) | `A1_W1_2fam_H0` | +0.045 | +0.037 | +0.12 / +0.08 | +0.05 / +0.08 | -0.19 | 2.29 / 1.68 / 5.16 | $11.54 |
| **3-Family Weights Mix (`H0`, Island)** | `A2_W2_3fam_H0_island` | **+0.289** | **+0.210** | +0.13 / -0.00 | **+0.33 / +0.28** | **+0.67** | **2.46 / 1.82 / 6.06** | $12.09 |
| **2D Combined: 3-Family + Tools (Shared Code)** | `C1_2D_W2_H3_shared` | **+0.305** | +0.138 | **+0.27** / +0.15 | **+0.38** / +0.09 | +0.21 | 2.31 / 1.68 / 4.85 | $11.84 |
| 2D Combined: 3-Family + Tools (1-Rd Critique) | `C2_2D_W2_H3_discuss` | +0.105 | +0.038 | +0.08 / +0.15 | +0.17 / -0.10 | +0.04 | 2.24 / 1.64 / 3.79 | **$9.79** |

**Paired Significance Summary (`N = 64` tasks, Wilcoxon signed-rank):**
- **3-Family Weights (`A2`) vs. Homogeneous Baseline (`B0`):** Primary `Δz = +0.444` (`p = 7.5×10⁻⁵`), OOD `Δz = +0.287` (`p = 0.021`) — **individually significant on all 3 benchmarks** (AlgoTune `p = 0.047`, SRBench `p = 0.001`, ALE-Bench `+306 Elo`, `p = 0.020`).
- **3-Family Weights (`A2`) vs. Every Axis B Rung:** Beats Temperature (`p = 0.0012`), Personas (`p = 9.0×10⁻⁵`), Cognitive Prompting (`p = 0.00038`), Domain Skills (`p = 0.0092`), and Full Tool Harness (`p = 0.022`).
- **Within Homogeneous Swarms (Axis B alone):** Personas give zero gain (`+0.011 z, p = 0.874`); Domain Skills significantly lift Primary (`+0.169 z, p = 0.036`); **only Asymmetric Diagnostic Tools (`H3`) significantly boost homogeneous OOD generalization (`+0.205 z, p = 0.039`)**.

---

### 2. Why Weights Beat Prompting: Structural `K*` Ceiling & Capability-Gated Prompting

![Realized K* Diversity Ceiling and Per-Backbone Response](figures/fig_cross4_realized_kstar_and_models.png)

1. **Single-Model Diversity Ceiling:** Varying temperature, personas, prompts, skills, or tools on one model caps valid structural channels at `K* ≤ 2.28` (AlgoTune) and `1.62` (SRBench), whereas mixing distinct model weights jumps directly to `2.46–2.58` and `1.82`. Weight entropy correlates positively on **3/3 benchmarks** (`AlgoTune +0.187`, `SRBench +0.153`, `ALE-Bench +0.274`, all `p ≤ 0.0026`).
2. **Capability-Gated Prompting:** Prompting diversity strongly lifts the flagship model (`Kimi-K3.1-Pro`) while failing on weaker backbones (64-task Primary / OOD z):

| Model Backbone (64T Cost) | Baseline (`H0`) | Temp (`P1`) | Persona (`H1`) | Cognitive (`P2`) | Domain Skills (`H2`) | Asymmetric Tools (`H3`) |
|---|---:|---:|---:|---:|---:|---:|
| **Kimi-K3.1-Pro** (`$27.8`) | +0.20 / +0.30 | +0.37 / +0.37 | +0.13 / +0.03 | **+0.46 / +0.47** | **+0.54 / +0.44** | +0.34 / +0.45 |
| **DeepSeek-V4.1-Flash** (`$2.1`) | -0.11 / -0.19 | +0.09 / +0.04 | -0.03 / +0.06 | -0.14 / -0.16 | -0.08 / -0.10 | **+0.18 / +0.19** |
| **GLM-5.3** (`$4.4`) | -0.56 / -0.34 | -0.49 / -0.44 | -0.54 / -0.52 | -0.65 / -0.54 | -0.42 / -0.45 | **-0.37 / -0.26** |

---

### 3. How Agents Should Collaborate & Generalization Guardrails

![Cross-Benchmark 3x3 Replication Grid](figures/fig_cross1_replication_grid.png)

- **Naive Discussion (`H0_discuss`) Hurts Universally:** Replacing 3 of 12 code shots with ungrounded chat degrades **3/3 benchmarks** (Pooled Primary `Δz = -0.316, p = 0.0104`; OOD `Δz = -0.249, p = 0.0361`).
- **Verifier-Gated Heterogeneous Code Sharing (`W2_DKG_H3_shared` / `W2_DKG_H0_island`) Wins Universally:** Preserves all 12/12 executable code shots while cross-pollinating verified solutions across weights (`#1` and `#2` overall Primary z, `0/56` sealed crashes, <45% of pure Kimi's cost).
- **When Discussion Wins (Domain Boundary Law):** Adding asymmetric diagnostic tools (`H3`) beats 50%-talk debate (`p = 0.0324`) and turns 1-round critique (`9 code / 3 talk`) into the OOD champion on **diagnostic-rich continuous engineering** — **AlgoTune** (`+68% Test HM 5.01x → 8.39x`, `#1` OOD `7.91x`, `97% ≥ 2x`, `0/29` crashes), **LLM-SR ICLR'25** (`+134% OOD 0.64 → 1.50`), and **SRBench Real-World** (`#1` ID `R² = 0.570`). On noiseless exact-law discovery (`Strogatz`/`Feynman`) and short-contest C++ (`ALE-Bench`), 12-code coupling dominates.
- **Role-Model Pipeline Alignment & Over-Optimization Safety:** On AlgoTune's 45-condition deep-dive, aligning OSS models to sequential stages (`DeepSeek Architect → Kimi Compiler → GLM Auditor`: `7.84x` HM) beats swapped assignment (`4.66x`) by **+68%**. Invalid structural diversity `K*_invalid` is negative on **3/3 benchmarks**, and adding a multi-size dev boundary gate cuts GLM `H3` dev→test crashes from `2/10 → 0/10` (`3.13x → 6.50x` Test HM).

---

## Repository Structure

```text
SwarmHetero/
├── README.md                     # Start here: TL;DR, headline findings & reproduction
├── docs/GUIDE.md                 # Plain-English decoder for condition IDs, metrics & axes
├── figures/                      # All 6 publication PNGs (see figures/README.md)
├── results/                      # Cleanly organized tables, reports & JSON stats
│   ├── README.md                 # Index of every report and table
│   ├── cross_benchmark/          # Unified 64-task 2D Axis A vs. Axis B meta-analysis
│   ├── algotune/                 # AlgoTune (30T + 45-cond mechanism + boundary gate)
│   ├── srbench_llmsr/            # SRBench + LLM-SR (24T core + Axis B prompting)
│   └── alebench_lite/            # Official ALE-Bench LITE (10T core + Axis B prompting)
├── src/swarm_diversity/          # Full runnable codebase (AlgoTune, srbench/, alebench/, meta-analysis)
├── scripts/                      # CLI runners (run_pilot.py, run_srbench.py, run_alebench.py)
├── tests/                        # Unit tests covering all 3 benchmark adapters & metrics
├── algotune_tasks/               # 30 vendored official AlgoTune tasks (with ALGOTUNE_LICENSE)
└── pyproject.toml                # Package metadata & full 3-benchmark dependencies
```

| If you want to... | Open this file / directory |
|---|---|
| Understand all condition IDs, metrics, and experiment design | [`docs/GUIDE.md`](docs/GUIDE.md) |
| Read the complete 2D Weights vs. 6-Rung Prompting meta-analysis | [`results/cross_benchmark/axisA_vs_axisB_report.md`](results/cross_benchmark/axisA_vs_axisB_report.md) |
| Read the 16-condition core cross-benchmark meta-analysis | [`results/cross_benchmark/cross_benchmark_report.md`](results/cross_benchmark/cross_benchmark_report.md) |
| Browse all figures with captions | [`figures/README.md`](figures/README.md) |
| Browse per-benchmark reports and CSV tables | [`results/README.md`](results/README.md) |

---

## Quick Reproduction

```bash
# 1. Install environment
uv venv .venv && uv pip install --python .venv/bin/python -e .

# 2. Verify all unit tests (evaluators, Cython, Rust standings math, 6 topologies, K* metrics)
PYTHONPATH=src .venv/bin/python tests/test_evaluator_and_metrics.py
PYTHONPATH=src .venv/bin/python tests/test_multibench.py

# 3. Re-run live LLM experiments via OpenRouter
export OPENROUTER_API_KEY="your-key-here"
PYTHONPATH=src .venv/bin/python scripts/run_pilot.py --run-name algotune_repro --suite scale30 --task-suite all30
PYTHONPATH=src .venv/bin/python scripts/run_srbench.py --out-dir results/srbench_repro
PYTHONPATH=src .venv/bin/python scripts/run_alebench.py --out-dir results/alebench_repro --lite-only
```

## References

- Press et al. (2025). *AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs?* NeurIPS 2025 Datasets & Benchmarks. [arXiv:2507.15887](https://arxiv.org/abs/2507.15887)
- La Cava et al. (2021). *Contemporary Symbolic Regression Methods and their Relative Performance (SRBench).* NeurIPS 2021 Datasets & Benchmarks. [arXiv:2107.14351](https://arxiv.org/abs/2107.14351)
- Shojaee et al. (2025). *LLM-SR: Scientific Equation Discovery via Programming with Large Language Models.* ICLR 2025 Oral. [arXiv:2404.18400](https://arxiv.org/abs/2404.18400)
- Imajuku et al. (2025). *ALE-Bench: A Benchmark for Long-Horizon Objective-Driven Algorithm Engineering.* NeurIPS 2025 Datasets & Benchmarks. [arXiv:2506.09050](https://arxiv.org/abs/2506.09050)
- Yang et al. (2026). *Understanding Agent Scaling in LLM-Based Multi-Agent Systems via Diversity.* [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)
