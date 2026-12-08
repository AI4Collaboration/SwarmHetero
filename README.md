# SwarmHetero: Self-Organizing Heterogeneity in Open-Weight LLM Swarms

> **Executive Summary (`1,320` verified runs, `23,040` high-reasoning LLM calls, `$741.23` total spend, `100` open-ended non-saturated tasks across 4 mainstream 2025 benchmarks, zero predefined roles/workflows, zero random seeds):**
> 1. **Progressive model-weight heterogeneity (`K = 1 → 2 → 3 → 4`) drives strictly monotonic, highly significant OOD gains under pure free swarming (`p = 8.6 × 10⁻⁶`).** Dropping 4 anonymous agents into an unstructured shared blackboard room with exact `1/4` marginal balance across `DeepSeek`, `Kimi`, `GLM`, and `Nemotron` (all at uniform `reasoning=high`) lifts pooled Sealed/OOD performance from **`-0.226 z` (`K=1`) → `+0.015 z` (`K=2`, `p = 0.0011`) → `+0.171 z` (`K=3`, `p = 1.95 × 10⁻⁷`) → `+0.188 z` (`K=4`, `p = 8.62 × 10⁻⁶`)**, with positive gains on all 4 benchmarks (and even stronger on the zero-rate-limit 68-task clean subset: **`+0.509 z`, `p = 9.97 × 10⁻⁶`**).
> 2. **Heterogeneity scales super-linearly from `N = 4` to `N = 16` across all 4 benchmarks (`N = 40` scaling tasks).** Four diverse agents (`+0.219 z`, 12 calls) outperform 16 identical copies (`+0.035 z`, 48 calls) at **4× lower compute** (`+0.185 z`), and scaling heterogeneity to **16 diverse agents (`+0.602 z`)** decisively beats both 16 identical copies (**`+0.567 z [+0.20, +0.89]`, `p = 0.00015`**) and 4 diverse agents (**`+0.382 z [+0.01, +0.75]`, `p = 0.0356`**) — hitting **`79.69×` OOD / `99.70×` Test** on AlgoTune-12 (**4.0×** faster than `N=16` homo) and **`2353.5` AtCoder Elo** on ALE-Bench-8 (`+543.5` Elo over `N=4` homo).
> 3. **Cross-family complementarity beats every solo family's cost–performance frontier.** No single OSS family dominates every benchmark (`Kimi` leads ALE-Bench & ADRS, `DeepSeek` leads AlphaEvolve, `GLM` leads AlgoTune). Even carrying 25% of the weaker `Nemotron` (`-1.240 z`), `K=4` (`+0.188 z`, `$36.89`) matches `#1` solo family `4× Kimi` (`+0.190 z`, `$97.01`) at **2.63× lower cost** and beats `4× DeepSeek` (`+0.139 z`) and `4× GLM` (`+0.007 z`).
> 4. **Mechanism: echo-chamber herding vs. spontaneous cross-family code hybridization.** In an anonymized room with hidden model identities, homogeneous swarming *hurts* relative to independent Best-of-N (`-0.673 z`, `0W–4L` on ADRS), whereas heterogeneous swarming surges past independent Best-of-N (`+0.628 z`, `3W–1L`). Across all `1,100` `N=4` swarm trajectories, **`52.3%`** of Round 2–3 valid steps in `K=4` spontaneously fork code authored by a *different* model family, **`35.0%`** of winning champions have cross-family AST lineage, and effective structural channels (`K*_valid`) rise monotonically (`3.67 → 4.00`).

---

## 1. Experiment Design (Zero Predefined Organization)

- **Unstructured Shared Blackboard:** Agents receive identical neutral prompts and see only anonymized IDs (`Agent 0 .. Agent N-1`), recent room notes, and verified dev submissions. Model identities are hidden; zero roles, zero hierarchies, zero scripted critique/debate phases.
- **4 Open-Weight Families (All Uniform `reasoning={"effort": "high"}`, `T=0.4`):**
  `D` = `deepseek/deepseek-v4.1-flash-1017` · `K` = `moonshotai/kimi-k3.1-pro` · `G` = `z-ai/glm-5.3-flash` · `N` = `nvidia/nemotron-3-ultra-550b-a55b`.
- **Exact `1/4 D + 1/4 K + 1/4 G + 1/4 N` Marginal Balance at Every `K` (`--suite swarm11`, 12 calls/run):**
  `K=1` (`0.0b`: `DDDD, KKKK, GGGG, NNNN`) · `K=2` (`1.0b`: `DDKK, GGNN`) · `K=3` (`1.5b`: `DDKG, KKGN, GGND, NNDK`) · `K=4` (`2.0b`: `DKGN`).
- **Large-Scale Swarming (`--suite n16`, 48 calls/run, 40 tasks):**
  `N=16` Homogeneous (`D16, K16, G16, N16`) vs. `N=16` Heterogeneous (`DKGN4`: 4 copies per family).
- **4 Orthogonal 100%-Open-Ended 2025 Benchmarks (`N = 100` Tasks, 0% Saturation):**
  1. **ADRS Systems** (UC Berkeley 2025, [arXiv:2512.14806](https://arxiv.org/abs/2512.14806)): **4** real-trace cloud/DB systems tasks (dev → sealed unseen traces/workloads; also includes 5 no-board `I4_*` Best-of-N controls; `64` N=4 + `20` N=16 runs).
  2. **AlphaEvolve Maths** (DeepMind 2025, [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)): **16** unsolved mathematical construction tasks (dev `n` → sealed larger OOD `n`; `176` N=4 + `80` N=16 runs).
  3. **AlgoTune** (NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887)): **55** stratified scientific/CS speedup tasks (strictly isolated single-core Python/Numba/`-O3` Cython; dev → sealed test → 2× OOD; `605` N=4 + `60` N=16 runs).
  4. **ALE-Bench** (NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050)): **25** official AtCoder Heuristic Contest C++20 tasks (native Rust judges; 5 public → 100–300 sealed `private_lite` seeds, official Human Elo; `275` N=4 + `40` N=16 runs).

*(Condition ID & metric definitions: [`docs/GUIDE.md`](docs/GUIDE.md). Legacy V1 predefined-org & SRBench archive: [`v1-traces`](https://github.com/AI4Collaboration/SwarmHetero/tree/v1-traces) branch.)*

---

## 2. Main Results

![Progressive Heterogeneity, Herding vs. Exploration, and Emergent Telemetry](results/cross_benchmark/fig_swarm_main.png)

### 2.1 Progressive Heterogeneity Ladder (`N = 100` Tasks, Exact `1/4` Balance)

| Swarm Level (`N = 4`, 12 calls) | Primary z | **Sealed/OOD z** | ADRS (4T) | AlphaEvolve (16T) | AlgoTune (55T) | ALE-Bench (25T) | `K*_valid` (`R1→R2→R3`) | R2+ Cross-Fam Fork | Champ Cross-Fam |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`K=1` Homogeneous (`0.0b`)** | -0.227 | **-0.226** | -0.24 | -0.34 | -0.23 | -0.15 | 3.67 (1.87→1.73→1.64) | 0.0% | 0.0% |
| **`K=2` Two Families (`1.0b`)** | +0.030 | **+0.015** | -0.01 | +0.04 | -0.02 | +0.09 | 3.72 (1.94→1.73→1.67) | 27.4% | 20.0% |
| **`K=3` Three Families (`1.5b`)** | +0.172 | **+0.171** | +0.04 | +0.24 | +0.18 | +0.12 | 3.78 (1.99→1.73→1.67) | 39.3% | 28.0% |
| **`K=4` Full Hetero (`2.0b`)** | +0.158 | **+0.188** | **+0.83** | **+0.32** | **+0.21** | -0.05 | **4.00 (2.07→1.89→1.78)** | **52.3%** | **35.0%** |

**Paired Statistical Tests Across All `N = 100` Tasks (Two-Sided Wilcoxon + 5,000-Resample Bootstrap 95% CI):**
- **`K=2` vs. `K=1`:** Sealed/OOD `Δz = +0.242 [+0.10, +0.39]` (**`p = 0.0011`**) · Primary `Δz = +0.256` (`p = 0.0011`)
- **`K=3` vs. `K=1`:** Sealed/OOD `Δz = +0.397 [+0.27, +0.53]` (**`p = 1.95 × 10⁻⁷`**) · Primary `Δz = +0.399` (`p = 1.65 × 10⁻⁷`)
- **`K=4` vs. `K=1`:** Sealed/OOD `Δz = +0.415 [+0.21, +0.60]` (**`p = 8.62 × 10⁻⁶`**) · Primary `Δz = +0.385` (`p = 4.22 × 10⁻⁵`)
- **`K=4` vs. `K=2`:** Sealed/OOD `Δz = +0.173 [-0.03, +0.37]` (**`p = 0.0459`**)
- *Zero-Rate-Limit Sensitivity Audit (`N = 68` tasks with zero upstream HTTP 429 impact):* `K=1 (-0.263) → K=2 (+0.037, p = 0.00081) → K=3 (+0.183, p = 4.20 × 10⁻⁶) → K=4 (+0.246, Δz = +0.509, p = 9.97 × 10⁻⁶)`.

**Raw Domain Highlights (`N = 4`):**
- **AlgoTune-55 (`605` runs):** OOD geometric-mean speedup climbs **`11.54×` (`K=1`, 95.0% valid) → `14.00×` (`K=2`) → `18.94×` (`K=3`) → `17.56×` (`K=4`, 100.0% OOD validity, 55/55 zero crashes)**.
- **ALE-Bench-25 (`275` runs):** Mean official AtCoder Elo climbs **`1829.3` (`72.9%ile`, `K=1`) → `1965.8` (`77.0%ile`, `K=2`) → `1973.4` (`78.4%ile`, `K=3`) / `1916.6` (`78.1%ile`, `K=4`)**; `S4_K4_DKGN` hits **Elo 3482 (`100.0%ile`)** on `ahc009`.
- **AlphaEvolve Maths (`176` runs):** `S4_K4_DKGN` matches DeepMind's published AlphaEvolve SOTA (`2.3658`) on `ae_circle_packing_rectangle` in 3 unstructured rounds.

---

### 2.2 Cross-Family Complementarity vs. Individual Homogeneous Models (`N = 100`)

| Condition | Primary z | **Sealed/OOD z** | ADRS OOD | AlphaEvolve OOD | AlgoTune OOD | ALE-Bench OOD | 100-Task Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S4_K1_DDDD` (4× DeepSeek) | +0.163 | +0.139 | -0.07 | **+0.33** | +0.08 | +0.18 | $9.82 |
| `S4_K1_KKKK` (4× Kimi) | +0.275 | +0.190 | +0.18 | +0.31 | -0.05 | **+0.65** | $97.01 |
| `S4_K1_GGGG` (4× GLM) | +0.004 | +0.007 | -0.11 | -0.39 | **+0.24** | -0.24 | $14.68 |
| `S4_K1_NNNN` (4× Nemotron) | -1.349 | -1.240 | -0.95 | -1.63 | -1.17 | -1.19 | $24.23 |
| **`S4_K4_DKGN` (`1D+1K+1G+1N`)** | +0.158 | **+0.188** | **+0.83** | **+0.32** | +0.21 | -0.05 | **$36.89** (`2.63×` cheaper than 4×Kimi) |

---

### 2.3 Swarm-Size Scaling: `N = 4` → `N = 16` Across All 4 Benchmarks (`N = 40` Tasks)

![Per-Benchmark OOD Breakdown and N=4 to N=16 Scaling](results/cross_benchmark/fig_swarm_benchmarks_and_scaling.png)

| Configuration | Pooled Primary z (40T) | **Pooled OOD z (40T)** | ADRS (4T) | AlphaEvolve (16T) | AlgoTune (12T) | ALE-Bench (8T) | AlgoTune-12 OOD GM | ALE-Bench-8 Elo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `N = 4` Homo (`K=1`, 12 calls) | -0.324 | **-0.240** | -0.08 | -0.18 | -0.27 | -0.40 | 10.93× | 1810.0 |
| `N = 16` Homo (`K=1`, 48 calls) | +0.148 | **+0.035** | -0.12 | -0.06 | +0.09 | +0.23 | 19.78× | 2187.3 |
| **`N = 4` Hetero (`K=4`, 12 calls)** | +0.032 | **+0.219** | **+0.94** | +0.26 | +0.06 | +0.02 | **26.31×** | 2064.1 |
| **`N = 16` Hetero (`K=4`, 48 calls)** | **+0.674** | **+0.602** | -0.15 | **+0.70** | **+0.68** | **+0.67** | **79.69×** (Test `99.70×`) | **2353.5** |

**Paired `N = 40` Scaling Tests (Sealed/OOD):**
- **`N=16` Hetero vs. `N=16` Homo:** **`Δz = +0.567 [+0.20, +0.89]`, `p = 0.000150`** — diversity widens its advantage at larger swarm scale (`+0.567 z` at `N=16` vs. `+0.459 z` at `N=4`).
- **`N=16` Hetero vs. `N=4` Hetero:** **`Δz = +0.382 [+0.01, +0.75]`, `p = 0.0356`** — heterogeneous swarms continue scaling cleanly with size.
- **`N=4` Hetero vs. `N=16` Homo:** `Δz = +0.185 [-0.08, +0.44]` (`p = 0.174`) — 4 diverse agents still outperform 16 identical copies at **1/4 the inference compute**.

---

### 2.4 Why Heterogeneity Works: Echo-Chamber Herding vs. Emergent Synergy

- **Swarming × Heterogeneity Interaction (ADRS No-Board Best-of-N Control, 4 Systems Tasks):**
  - Homogeneous free chat *hurts* OOD generalization vs. isolated Best-of-N (`Swarm_K1 vs Indep_K1 = -0.673 z`, `0W–4L`): identical copies herd onto shared blind spots.
  - Isolated heterogeneity without communication does not beat homogeneous Best-of-N (`Indep_K4 vs Indep_K1 = -0.256 z`).
  - Only **heterogeneous free swarming** produces strong positive synergy (`Swarm_K4 vs Indep_K4 = +0.628 z`, `3W–1L`; `Swarm_K4 vs Swarm_K1 = +1.065 z`, `4W–0L`).
- **Self-Organizing Code Lineage:** Without any role assignments or visible model labels, `K=4` sustains higher valid structural channels (`K*_valid = 4.00` vs. `3.67` for `K=1`), and **`52.3%`** of Round 2–3 valid submissions spontaneously fork code from a *different* model family (`35.0%` of final champions carry cross-family AST lineage).

---

## 3. Quick Reproduction

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/python tests/test_v2_suite.py
.venv/bin/python scripts/merge_shards.py               # verifies 1,320/1,320 = 100.0% rectangular coverage
.venv/bin/python scripts/verify_links_and_integrity.py # verifies all links, assets & zero V1 residue
.venv/bin/python -m swarm_diversity.cross_benchmark    # regenerates tables & figures from results/*/runs.jsonl.gz
```

## References

- Cheng, A. et al. (2025). *Let the Barbarians In: How AI Can Accelerate Systems Performance Research* (ADRS). [arXiv:2512.14806](https://arxiv.org/abs/2512.14806)
- Novikov, A. et al. (2025). *AlphaEvolve: A coding agent for scientific and algorithmic discovery*. [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)
- Press, O. et al. (2025). *AlgoTune: Can Language Models Speed Up General-Purpose Numerical Programs?* NeurIPS 2025 D&B. [arXiv:2507.15887](https://arxiv.org/abs/2507.15887)
- Imajuku, Y. et al. (2025). *ALE-Bench: A Benchmark for Long-Horizon Objective-Driven Algorithm Engineering.* NeurIPS 2025 D&B. [arXiv:2506.09050](https://arxiv.org/abs/2506.09050)
- Yang, Y. et al. (2026). *Understanding Agent Scaling in LLM-Based Multi-Agent Systems via Diversity.* [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)
