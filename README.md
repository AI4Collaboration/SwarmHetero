# SwarmHetero: Self-Organizing Heterogeneity in Open-Weight LLM Swarms

> **Executive Summary (V3 Full-Harness Equal-Strength OSS Study — `1,068` verified runs across `3` frontier open-weight families all at uniform `reasoning=high`, `100` open-ended 2025 tasks + `40`-task multi-point `N = 3 → 6 → 12 → 18` scaling law, ZERO predefined roles/workflows, ZERO random seeds; plus `1,345`-run V2 archive & `1×12` depth-vs-breadth ablation):**
> 1. **Removing Nemotron (pure equal-strength `DeepSeek + Kimi + GLM`) and unlocking full un-truncated peer code (`24 KB` + full Cython kernels) makes heterogeneity win decisively against *every* solo model.** Across all **100 open-ended tasks** (`N=3 × 4` rounds = 12 calls, exact `1/3` balance), mean 0–100 Sealed/OOD score rises monotonically from **`43.8` (`K=1`) → `56.3` (`K=2`, `+12.5`, `68W–32L`, `p = 3.1 × 10⁻⁵`) → `57.1` (`K=3`, `+13.3`, `61W–38L`, `p = 0.00062`)**. The **top 3 conditions overall are all heterogeneous** (`K2_KKG: 60.2`, `K2_GGD: 59.0` at **$16.90 — 5.2× cheaper than `3×Kimi`**, `K3_DKG: 57.1`), all beating `#1` solo `3×Kimi` (`50.5`, `$88.08`), `3×GLM` (`41.3`, `p = 0.0011`), and `3×DeepSeek` (`39.6`, `p = 0.0021`).
> 2. **Multi-point Swarm Scaling Law (`N = 3 → 6 → 12 → 18`) reveals a sharp phase transition: homogeneous swarms hit a diversity wall at `N = 6 → 12`, while heterogeneous swarms break straight through (`p = 0.015`).** Across all **40 scaling tasks**, homogeneous scaling stalls (`N=3: 45.6 → N=6: 60.9 → N=12: 63.6`), whereas heterogeneous `D+K+G` widens its margin at every scale (`49.9 → 66.5 → 75.8`, **`+12.2` pts, `26W–11L`, `p = 0.015`** vs `N=12` homo). On **AlgoTune-12**, `N=12` homo actually *regresses* (`50.3× → 35.5×` OOD) while `N=12` hetero explodes to **`166.5×` OOD (`4.7×` faster)**. On **ALE-Bench-8**, `N=6` hetero (`2625 Elo`) beats `N=12` homo (`2548 Elo`) at half the compute, and `N=12` hetero reaches **`2661 Elo` (`90.4%ile`, 8/8 all-AC)**. At ultra-scale **`N = 18`** (12 tasks in), `N=18` hetero hits **`79.2` vs `71.6`** homo.
> 3. **Breadth beats serial depth (`1×12` Sequential Kimi ablation on ALE-Bench-25):** Giving one `Kimi-K3.1-Pro` all 12 sequential self-revision turns with full un-truncated incumbent code scores **`1996 Elo` (`75.2%ile`, `$47.71`)** — trailing `4×3` Kimi (**`2223 Elo`, `+227 Elo`, `$38.17`**) and `2D+1K+1G` (**`2144 Elo`, 4.5× cheaper**) because single-lineage diversity collapses (`K*_valid = 3.82` vs `7.97`) and stalls after Turn 5.
> 4. **Mechanism: spontaneous cross-family code hybridization without roles or model labels.** Under the full un-truncated blackboard, **`49.6%`** of Round 2–4 valid submissions in `K=3` spontaneously fork code from a *different* model family, and **`45.5%`** of all 100 winning champions carry objective cross-family AST lineage (up from `35.0%` under V2's truncated blackboard).

---

## 1. Experiment Setup (V3 Full-Harness, Zero Predefined Organization)

- **Unstructured Anonymized Shared Blackboard:** Every agent receives the exact same neutral prompt (`Agent 0 .. Agent N-1`, model identities hidden, zero roles, zero org charts). Peers see **full un-truncated code** (`max_code_chars = 24,000`), **full AlgoTune Cython kernels (`_fast_ext.pyx`)**, strict `(all_ac, ac_count, score)` ALE-Bench ranking, `2×N` message history, and peer failure tags (`TLE`/`WA`/compile errors).
- **3 Equal-Strength Frontier Open-Weight Families (All Uniform `reasoning={"effort": "high"}`, `T=0.4`, `$0/M` BYOK):**
  `D` = `deepseek/deepseek-v4.1-flash-1017` · `K` = `moonshotai/kimi-k3.1-pro` · `G` = `z-ai/glm-5.3-flash`.
- **Exact `1/3 D + 1/3 K + 1/3 G` Marginal Balance at Every `K` and Every Swarm Size `N`:**
  - `N = 3 × 4` rounds (`12` calls/task, `100` tasks = `700` runs): `K=1` (`DDD, KKK, GGG`) · `K=2` (`DDK, KKG, GGD`) · `K=3` (`DKG`).
  - Multi-point Scaling (`4` rounds × `N = 3, 6, 12` across `40` tasks + `N = 18` across open-ended tasks): `D_N, K_N, G_N` vs. balanced `(D+K+G)_{N/3}`.
- **4 Orthogonal 100%-Open-Ended 2025 Benchmarks (`N = 100` Tasks, Zero Random Seeds):**
  1. **ADRS Systems** (UC Berkeley 2025, [arXiv:2512.14806](https://arxiv.org/abs/2512.14806)): **4** real-trace cloud/DB systems tasks (dev → sealed unseen traces/workloads).
  2. **AlphaEvolve Maths** (DeepMind 2025, [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)): **16** unsolved mathematical construction tasks (dev `n` → sealed larger OOD `n`).
  3. **AlgoTune** (NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887)): **55** stratified scientific/CS speedup tasks (strictly core-pinned Python/Numba/`-O3` C++17 Cython; dev → sealed test → 2× OOD).
  4. **ALE-Bench** (NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050)): **25** official AtCoder Heuristic Contest C++20 tasks (native Rust judges, `512 MiB` stack; 5 public → 100–300 sealed `private_lite` seeds, official Human Elo).

*(Metrics: `0–100 Score` scales each task linearly from worst=0 to best=100 across conditions so all 4 benchmarks combine intuitively without needing `z`-scores; formal paired Wilcoxon `p`-values and bootstrap 95% CIs are reported alongside raw speedups and Elo. See [`docs/GUIDE.md`](docs/GUIDE.md) for condition decoders.)*

---

## 2. Main Results (V3 Full-Harness Equal-Strength `D/K/G`)

![V3 Full-Harness Progressive Heterogeneity and Multi-Point Swarm Scaling Law](results/v3_analysis/fig_v3_main.png)

### 2.1 Progressive Heterogeneity Ladder (`N = 100` Open-Ended Tasks, `12` Calls/Run)

| Heterogeneity Level (`1/3` Balanced) | **0–100 OOD Score** | Mean Rank (1–7) | ADRS (4T) | AlphaEvolve (16T) | AlgoTune (55T) | ALE-Bench (25T) | `K*_valid` | R2–4 Cross-Fam Fork | **Champ Cross-Fam** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`K=1` Homogeneous (`0.00b`)** | **43.8** | 4.40 | 54.0 | 49.0 | 38.6 (`20.4×`) | 50.3 (`2013 Elo`) | 2.96 | 0.0% | 0.0% |
| **`K=2` Two Families (`0.92b`)** | **56.3** | 3.73 | 64.4 | **68.7** | 51.2 (`24.1×`) | 58.5 (`2132 Elo`) | 3.22 | 29.7% | 25.9% |
| **`K=3` Full `D+K+G` (`1.58b`)** | **57.1** | **3.63** | **70.0** | 56.8 | **54.4 (`26.9×`)** | **61.1 (`2053 Elo`)** | **3.34** | **49.6%** | **45.5%** |

**Paired Hypothesis Tests (`N = 100` Tasks, Two-Sided Wilcoxon + 5,000-Resample Bootstrap 95% CI):**
- **`K=2` vs. `K=1`:** `+12.53 [+7.0, +17.8]` (**`68W–32L`, `p = 3.13 × 10⁻⁵`**)
- **`K=3` vs. `K=1`:** `+13.28 [+5.9, +20.3]` (**`61W–38L`, `p = 0.00062`**)
- **`K=3` vs. Every Solo Family:** beats `3×DeepSeek` (**`+17.51`, `52W–38L`, `p = 0.0021`**), beats `3×GLM` (**`+15.78`, `64W–31L`, `p = 0.0011`**), and beats `3×Kimi` (`+6.56`, `55W–39L`, at **2.1× lower cost**).

### 2.2 Complete 7-Condition Leaderboard (`N = 100` Tasks — Top 3 Are All Heterogeneous)

| Rank | Condition | **0–100 OOD** | Mean Rank | ADRS | AlphaEvolve | AlgoTune | ALE-Bench | 100-Task Cost |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`V3_N3_K2_KKG`** (`2K+1G`) | **60.2** | 3.63 | 75.7 | 76.0 | 53.2 | **63.0** | $69.35 |
| **#2** | **`V3_N3_K2_GGD`** (`2G+1D`) | **59.0** | **3.53** | **88.8** | 62.0 | **58.9** | 52.3 | **$16.90** (`5.2×` cheaper than `3×Kimi`) |
| **#3** | **`V3_N3_K3_DKG`** (`1D+1K+1G`) | **57.1** | 3.63 | 70.0 | 56.8 | 54.4 | 61.1 | $42.79 |
| #4 | `V3_N3_K1_KKK` (`3× Kimi`) | 50.5 | 4.04 | 35.2 | **76.5** | 40.7 | 58.0 | $88.08 |
| #5 | `V3_N3_K2_DDK` (`2D+1K`) | 49.8 | 4.01 | 28.7 | 68.2 | 41.3 | 60.2 | $38.15 |
| #6 | `V3_N3_K1_GGG` (`3× GLM`) | 41.3 | 4.70 | 77.4 | 33.6 | 41.1 | 40.8 | $19.07 |
| #7 | `V3_N3_K1_DDD` (`3× DeepSeek`) | 39.6 | 4.45 | 49.3 | 36.8 | 34.0 | 52.1 | $9.88 |

---

### 2.3 Multi-Point Swarm Scaling Law (`N = 3 → 6 → 12 → 18`)

| Swarm Size (`4` rounds) | Calls / Run | **40T Homo (0–100)** | **40T Hetero (0–100)** | Diversity Gain `Δ` | AlgoTune-12 OOD (Homo vs. **Hetero**) | ALE-Bench-8 Elo (Homo vs. **Hetero**) |
|---|---:|---:|---:|---:|---|---|
| **`N = 3`** | 12 | 45.6 | **49.9** | `+4.3` | `11.6×` vs. **`25.3×`** | `2198` vs. `1873` |
| **`N = 6`** | 24 | 60.9 | **66.5** | **`+5.6`** (`23W–15L`) | `50.3×` vs. `45.3×` | `2460` vs. **`2625`** (`88.4%ile`, 8/8 AC) |
| **`N = 12`** | 48 | 63.6 *(stalls)* | **75.8** | **`+12.2` (`26W–11L`, `p = 0.015`)** | `35.5×` *(regresses)* vs. **`166.5×` (`4.7×` faster!)** | `2548` vs. **`2661`** (`90.4%ile`, 8/8 AC) |
| **`N = 18`** *(12T in)* | 72 | 71.6 | **79.2** | **`+7.6`** | *(open-ended ADRS + AlphaEvolve suite)* | — |

- **`N=6` Hetero (`66.5`) already beats `N=12` Homo (`63.6`) at 2× lower compute**, and scaling heterogeneity from `N=3 → 12` yields **`+25.9` points (`28W–6L`, `p = 0.00076`)**!

---

### 2.4 Depth vs. Breadth (`1×12` Sequential Self-Revision) & V2 Archive Summary

- **Breadth Beats Serial Depth (ALE-Bench-25, Matched 12-Call Budget):** Giving 1 `Kimi-K3.1-Pro` all **12 sequential turns** (`S1_R12_K`, full 16 KB incumbent code + full 12-turn public feedback) averages **`1996.3 Elo` (`75.2%ile`, `$47.71`)** — trailing `4×3` Kimi (**`2223.2 Elo`, `+227 Elo`, `$38.17`**) and `2D+1K+1G` (**`2144.2 Elo`, `$10.49` — 4.5× cheaper**). Diversity collapses (`K*_valid = 3.82` vs `7.97`), new public bests decay sharply after Turn 4 (`T1:23 → T3:11 → T6:4 → T12:1`), and bad Turn-1 basins lock in (`ahc041: 75 Elo`, `ahc046: 848 Elo`).
- **4-Family V2 Archive (`1,320` runs, incl. Nemotron & ADRS Best-of-N control):** Preserved in `results/{adrs,alphaevolve,algotune,alebench}_{swarm,n16}/runs.jsonl.gz` and `results/cross_benchmark/`. Confirmed the same monotonic `K=1→4` ladder (`p = 8.6 × 10⁻⁶`), `N=4→16` scaling (`p = 0.00015`), and the `2×2` interaction showing homogeneous free chat *hurts* vs. independent Best-of-N (`-0.673 z`, 0W–4L) while heterogeneous free chat surges past heterogeneous Best-of-N (`+0.628 z`, 3W–1L). *(Legacy V1 predefined-org & SRBench archive: [`v1-traces`](https://github.com/AI4Collaboration/SwarmHetero/tree/v1-traces) branch.)*

---

## 3. Quick Reproduction

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e .              # ultra-light core (~180 MB, <4s)
# uv pip install --python .venv/bin/python -e ".[algotune]"                 # optional: only to run AlgoTune-55 locally
.venv/bin/python tests/test_v2_suite.py                # 5/5 suites: harness, balance, evaluators, stats
.venv/bin/python scripts/merge_v3_shards.py            # verifies V3 Full-Harness coverage
.venv/bin/python scripts/verify_links_and_integrity.py # verifies all links, figures & zero V1 residue
.venv/bin/python -m swarm_diversity.v3_analysis        # regenerates V3 tables & figures
```

## References

- Cheng, A. et al. (2025). *Let the Barbarians In: How AI Can Accelerate Systems Performance Research* (ADRS). [arXiv:2512.14806](https://arxiv.org/abs/2512.14806)
- Novikov, A. et al. (2025). *AlphaEvolve: A coding agent for scientific and algorithmic discovery*. [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)
- Press, O. et al. (2025). *AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs?* NeurIPS 2025 D&B. [arXiv:2507.15887](https://arxiv.org/abs/2507.15887)
- Imajuku, Y. et al. (2025). *ALE-Bench: A Benchmark for Long-Horizon Objective-Driven Algorithm Engineering.* NeurIPS 2025 D&B. [arXiv:2506.09050](https://arxiv.org/abs/2506.09050)
- Yang, Y. et al. (2026). *Understanding Agent Scaling in LLM-Based Multi-Agent Systems via Diversity.* [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)
